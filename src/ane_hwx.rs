//! Pure-Rust H16/H17 dense linear (`conv1x1`) HWX compiler for Linux `accel/ane`.
//!
//! Compiles dense `[M, K] -> [M, N]` linear projections (`Y = X W^T + b`, lowered
//! to 1x1 dense convolutions `[1, K, 1, M] -> [1, N, 1, M]`) directly into
//! Mach-O `.hwx` containers accepted by `drivers/accel/ane/ane_h16_hwx.c` and
//! [`crate::ane::build_sections_from_hwx`], with no external toolchain.
//!
//! Supports FP16, native signed INT8, and native signed INT4 weights with
//! per-tensor or per-channel FP16 scales and optional FP16 bias, automatically
//! splitting wide `N` across multiple NE tasks when single-task channel coverage
//! or 64 KiB per-group kernel chunk limits are exceeded.

use anyhow::{Result, anyhow, bail, ensure};
use half::f16;

use crate::ane::{DRM_ANE_CHIP_H16, DRM_ANE_CHIP_H17};

/// Container, alignment, and task-stream bounds enforced by the Linux `accel/ane`
/// ABI v3 validator (`aurora-silicon/linux`: `drivers/accel/ane/ane_h16_hwx.c`,
/// `ane_h16_tasks.c`, and `ane_h16_program.c`), plus clean-room conservative
/// tiling bounds for single-stage conv1x1 emission:
///
/// Hardware DMA cache-line alignment in bytes for surface row strides and kernel chunks.
pub const DMA_LINE_BYTES: usize = 64;
/// Hardware page / segment VM alignment (16 KiB, `ane_h16_hwx.c`).
pub const PAGE_SIZE: usize = 0x4000;
/// Maximum HWX container file size accepted by `ane_h16_hwx.c` (257 MiB).
pub const MAX_HWX_BYTES: usize = 0x1010_0000;
/// Maximum single segment VM size enforced by `ane_h16_hwx.c` (256 MiB).
const MAX_SEGMENT_VM_BYTES: usize = 0x1000_0000;
/// Maximum total non-guard VM size across segments enforced by `ane_h16_hwx.c` (512 MiB).
const MAX_NON_GUARD_VM_BYTES: usize = 0x2000_0000;
/// Maximum `__TEXT,__text` task stream size enforced by `ane_h16_hwx.c` (384 KiB).
const MAX_TEXT_BYTES: usize = 0x60000;
/// Size of `__TEXT,__const` (16 KiB of zero bytes, `ane_h16_hwx.c`).
const TEXT_CONST_BYTES: usize = 0x4000;
/// Conservative on-chip L2 SRAM tiling budget (2 MiB) used by this emitter to
/// keep generated single-stage conv1x1 input/output tiles within SRAM without
/// spilling; hardware-observed policy bound, not a kernel ABI limit.
const L2_CAPACITY_BYTES: usize = 0x20_0000;
/// Maximum byte length of one NE group's kernel chunk (64 KiB, `ane_h16_tasks.c`).
const MAX_KERNEL_CHUNK_BYTES: usize = 0x10000;
/// Maximum number of output-split tasks (8-bit stage index field, 1..=255).
const MAX_SPLIT_TASKS: usize = 255;

const HWX_MAGIC: u32 = 0xbeefface;
const HWX_CPU_TYPE: u32 = 0x80;
const HWX_FILE_TYPE: u32 = 2;
const HWX_HEADER_FLAGS: u32 = 0x200000;

const LC_SYMTAB: u32 = 2;
const LC_DESCRIPTOR: u32 = 4;
const LC_IDENT: u32 = 8;
const LC_SEGMENT_64: u32 = 0x19;
const LC_BUF_REF: u32 = 0x40;

const DESC_SUBTYPE_TENSOR: u32 = 3;
const DESC_SUBTYPE_PROGRAM: u32 = 4;
const PROG_DESC_LINEAR_SIZE: usize = 0x8a0;
const BAR_TABLE_OFFSET_SLOT6: usize = 0x70;

const FP16_ONE_BITS: u32 = 0x3c00;
const MAX_QUANT_SCALE_PEXP: usize = 30;
const MAX_QUANT_BIAS_SHIFT: usize = 15;

const WKIND_INT8: u32 = 1;
const WKIND_INT4: u32 = 5;

/// Canonical 16-byte signed 4-bit two's-complement decode table for `int4`.
const INT4_DECODE_TABLE: [u8; 16] =
    [0, 1, 2, 3, 4, 5, 6, 7, 248, 249, 250, 251, 252, 253, 254, 255];

/// Supported ANE hardware generations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AneTarget {
    H16,
    H17,
}

#[derive(Clone, Copy, Debug)]
struct TargetProfile {
    name: &'static str,
    cpu_subtype: u32,
    default_prologue: u32,
    require_tight_end: bool,
    fvmlib_use_span_size: bool,
    task_header4_base: u32,
    task_header4_edge_bits: u32,
    target_cfg: u32,
    ne_cfg: u32,
    res_dep_code: u32,
    direct_mode_uses_fat: bool,
    conv1x1_cout_shift_bonus: usize,
    replicate_kernel_chunk_slots: bool,
}

impl TargetProfile {
    fn direct_threshold(&self, fat: usize, sh_max: usize) -> usize {
        let base = if self.direct_mode_uses_fat { 128usize << fat } else { 128usize };
        base >> sh_max
    }

    fn conv1x1_max_cout(&self, f: usize, ocg: usize) -> usize {
        1usize << (f + ocg + self.conv1x1_cout_shift_bonus)
    }
}

impl AneTarget {
    /// Resolves an `AneTarget` from `DRM_IOCTL_ANE_GET_CAPS.chip_family`.
    pub fn from_chip_family(chip_family: u32) -> Result<Self> {
        match chip_family {
            DRM_ANE_CHIP_H16 => Ok(Self::H16),
            DRM_ANE_CHIP_H17 => Ok(Self::H17),
            other => {
                bail!("unsupported ANE chip family H{other} (expected H16 or H17)")
            }
        }
    }

    pub fn chip_family(self) -> u32 {
        match self {
            Self::H16 => DRM_ANE_CHIP_H16,
            Self::H17 => DRM_ANE_CHIP_H17,
        }
    }

    pub fn cpu_subtype(self) -> u32 {
        self.profile().cpu_subtype
    }

    /// Per-architecture HWX container and NE task-descriptor constants matching
    /// the Linux `accel/ane` ABI v3 validator (`ane_h16_hwx.c` / `ane_h16_tasks.c`
    /// for `cpu_subtype`, prologue mode, and descriptor layout) and clean-room
    /// hardware-verified H16/H17 task-header/NE configuration encodings.
    fn profile(self) -> TargetProfile {
        match self {
            Self::H16 => TargetProfile {
                name: "h16",
                cpu_subtype: 7,
                default_prologue: 1,
                require_tight_end: true,
                fvmlib_use_span_size: false,
                task_header4_base: 0x00ff_f820,
                task_header4_edge_bits: 0x0000_0040,
                target_cfg: 0x0010_0000,
                ne_cfg: 0x0000_0082,
                res_dep_code: 0x31,
                direct_mode_uses_fat: false,
                conv1x1_cout_shift_bonus: 0,
                replicate_kernel_chunk_slots: true,
            },
            Self::H17 => TargetProfile {
                name: "h17",
                cpu_subtype: 9,
                default_prologue: 0,
                require_tight_end: false,
                fvmlib_use_span_size: true,
                task_header4_base: 0x00ff_f800,
                task_header4_edge_bits: 0x0000_0060,
                target_cfg: 0x0020_0000,
                ne_cfg: 0x1000_0082,
                res_dep_code: 0x21,
                direct_mode_uses_fat: true,
                conv1x1_cout_shift_bonus: 1,
                replicate_kernel_chunk_slots: false,
            },
        }
    }
}

/// Weight numeric format encoded into the compiled HWX kernel section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearQuant {
    Fp16,
    Int8,
    Int4,
}

impl LinearQuant {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::Int4 => "int4",
        }
    }
}

/// Compiled linear layer artifact ready to load via [`crate::ane::AneH16Program::load`].
#[derive(Clone, Debug)]
pub struct CompiledLinear {
    pub target: AneTarget,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub quant: LinearQuant,
    pub slices: Vec<usize>,
    pub has_bias: bool,
    pub direct: bool,
    pub l2_use_bytes: usize,
    pub kernel_bytes: usize,
    pub in_surface_bytes: usize,
    pub out_surface_bytes: usize,
    pub hwx: Vec<u8>,
}

// ---------------------------------------------------------------------------
// Surface layout helpers: row-major [M, C] <-> ANE [1, C, 1, M] (64B row stride)
// ---------------------------------------------------------------------------

const fn align_up(n: usize, align: usize) -> usize {
    let rem = n % align;
    if rem == 0 { n } else { n + (align - rem) }
}

const fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

fn ceil_log2(n: usize) -> usize {
    if n <= 1 { 0 } else { (usize::BITS - (n - 1).leading_zeros()) as usize }
}

/// Byte stride between adjacent channels of an FP16 `[1, C, 1, M]` ANE surface.
pub const fn surface_row_stride(m: usize) -> usize {
    align_up(2 * m, DMA_LINE_BYTES)
}

/// Active payload span in bytes of an FP16 `[1, C, 1, M]` ANE surface.
pub const fn surface_span_bytes(channels: usize, m: usize) -> usize {
    channels * surface_row_stride(m)
}

/// 16 KiB-rounded allocation size in bytes of an FP16 `[1, C, 1, M]` ANE surface.
pub const fn surface_alloc_bytes(channels: usize, m: usize) -> usize {
    align_up(surface_span_bytes(channels, m), PAGE_SIZE)
}

/// Packs row-major `[M, C]` IEEE-754 FP16 elements (`u16` bits) into ANE's
/// 64-byte row-strided `[1, C, 1, M]` surface layout, zero-filling stride and
/// page padding bytes.
pub fn pack_fp16_surface(
    src_row_major: &[u16],
    m: usize,
    channels: usize,
    dst: &mut [u8],
) -> Result<()> {
    let expected_elems = m
        .checked_mul(channels)
        .ok_or_else(|| anyhow!("surface element count overflow ({m} x {channels})"))?;
    ensure!(
        src_row_major.len() == expected_elems,
        "pack_fp16_surface: src len {} != M*C ({expected_elems})",
        src_row_major.len()
    );
    let row_stride = surface_row_stride(m);
    let span = channels
        .checked_mul(row_stride)
        .ok_or_else(|| anyhow!("surface span overflow"))?;
    ensure!(
        dst.len() >= span,
        "pack_fp16_surface: dst len {} < surface span {span}",
        dst.len()
    );
    dst.fill(0);
    for c in 0..channels {
        let base = c * row_stride;
        for row in 0..m {
            let bits = src_row_major[row * channels + c].to_le_bytes();
            dst[base + 2 * row] = bits[0];
            dst[base + 2 * row + 1] = bits[1];
        }
    }
    Ok(())
}

/// Unpacks ANE's 64-byte row-strided `[1, C, 1, M]` FP16 surface layout into
/// row-major `[M, C]` IEEE-754 FP16 elements (`u16` bits).
pub fn unpack_fp16_surface(
    src: &[u8],
    m: usize,
    channels: usize,
    dst_row_major: &mut [u16],
) -> Result<()> {
    let expected_elems = m
        .checked_mul(channels)
        .ok_or_else(|| anyhow!("surface element count overflow ({m} x {channels})"))?;
    ensure!(
        dst_row_major.len() == expected_elems,
        "unpack_fp16_surface: dst len {} != M*C ({expected_elems})",
        dst_row_major.len()
    );
    let row_stride = surface_row_stride(m);
    let span = channels
        .checked_mul(row_stride)
        .ok_or_else(|| anyhow!("surface span overflow"))?;
    ensure!(
        src.len() >= span,
        "unpack_fp16_surface: src len {} < surface span {span}",
        src.len()
    );
    for c in 0..channels {
        let base = c * row_stride;
        for row in 0..m {
            let lo = src[base + 2 * row];
            let hi = src[base + 2 * row + 1];
            dst_row_major[row * channels + c] = u16::from_le_bytes([lo, hi]);
        }
    }
    Ok(())
}

/// Symmetric per-channel absmax quantization of row-major `[N, K]` f32 weights to signed INT8.
pub fn quantize_weights_per_channel_int8(
    weights_f32: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<i8>, Vec<f32>)> {
    quantize_weights_per_channel(weights_f32, n, k, 127)
}

/// Symmetric per-channel absmax quantization of row-major `[N, K]` f32 weights to signed INT4 (`[-7, 7]`).
pub fn quantize_weights_per_channel_int4(
    weights_f32: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<i8>, Vec<f32>)> {
    quantize_weights_per_channel(weights_f32, n, k, 7)
}

fn quantize_weights_per_channel(
    weights_f32: &[f32],
    n: usize,
    k: usize,
    qmax: i32,
) -> Result<(Vec<i8>, Vec<f32>)> {
    let total = n
        .checked_mul(k)
        .ok_or_else(|| anyhow!("weight element count overflow ({n} x {k})"))?;
    ensure!(
        weights_f32.len() == total,
        "weight f32 len {} != N*K ({total})",
        weights_f32.len()
    );
    let mut codes = vec![0i8; total];
    let mut scales = vec![0.0f32; n];
    for o in 0..n {
        let row = &weights_f32[o * k..(o + 1) * k];
        let mut amax = 0.0f32;
        for &v in row {
            ensure!(v.is_finite(), "weight[{o}] contains non-finite value {v}");
            amax = amax.max(v.abs());
        }
        let scale = if amax > 0.0 { amax / (qmax as f32) } else { 1.0 / (qmax as f32) };
        scales[o] = scale;
        let inv = 1.0 / scale;
        let dst = &mut codes[o * k..(o + 1) * k];
        for i in 0..k {
            let q = (row[i] * inv).round().clamp(-(qmax as f32), qmax as f32) as i32;
            dst[i] = q as i8;
        }
    }
    Ok((codes, scales))
}

// ---------------------------------------------------------------------------
// Hardware register addresses and constants (1x1 dense NE conv)
// ---------------------------------------------------------------------------

const REG_WIN: usize = 0x0004;
const REG_HIN: usize = 0x0008;
const REG_CIN: usize = 0x000c;
const REG_WOUT: usize = 0x0014;
const REG_HOUT: usize = 0x0018;
const REG_COUT: usize = 0x001c;
const REG_CONV_CFG: usize = 0x0028;
const REG_TH: usize = 0x0034;
const REG_NE_COMMON: usize = 0x003c;
const REG_NE_TILE: usize = 0x0040;
const REG_TARGET_CFG: usize = 0x004c;

const REG_SRC1_CFG: usize = 0x4104;
const REG_SRC2_CFG: usize = 0x4108;
const REG_SRC1_BASE: usize = 0x4110;
const REG_SRC1_CHAN_STRIDE: usize = 0x4114;
const REG_SRC1_ROW_STRIDE: usize = 0x4118;
const REG_SRC1_ROW_BYTES_A: usize = 0x411c;
const REG_SRC1_ROW_BYTES_B: usize = 0x4120;
const REG_RES_CFG: usize = 0x4148;
const REG_RES_BASE: usize = 0x414c;
const REG_RES_CHAN_STRIDE: usize = 0x4150;
const REG_RES_ROW_STRIDE: usize = 0x4154;
const REG_RES_ROW_BYTES_A: usize = 0x4158;
const REG_RES_ROW_BYTES_B: usize = 0x415c;

const REG_NE_CFG: usize = 0x4900;
const REG_NE_OP: usize = 0x4904;
const REG_SCALAR_BIAS: usize = 0x490c;
const REG_NE_SCALE: usize = 0x4910;

const REG_SRC1_DEP: usize = 0x4d00;
const REG_SRC1_DMA_CFG: usize = 0x4d08;
const REG_SRC1_BASE_LO: usize = 0x4d10;
const REG_SRC1_DMA_ROW_STRIDE: usize = 0x4d18;
const REG_SRC1_DMA_PLANE_STRIDE: usize = 0x4d1c;
const REG_SRC1_FMT: usize = 0x4d68;

const REG_RES_DEP: usize = 0x5100;
const REG_RES_BASE_LO: usize = 0x5108;
const REG_RES_DMA_ROW_STRIDE: usize = 0x5110;
const REG_RES_DMA_PLANE_STRIDE: usize = 0x5114;
const REG_RES_FMT: usize = 0x5138;

const REG_KERNEL_STAGE: usize = 0x5500;
const REG_KERNEL_BASE_LO: usize = 0x5510;
const fn reg_chunk_slot(s: usize) -> usize {
    0x5520 + 4 * s
}
const fn reg_chunk_offset(s: usize) -> usize {
    0x5560 + 4 * s
}
const fn reg_chunk_size(s: usize) -> usize {
    0x55a0 + 4 * s
}

const REG_OUT0: usize = 0x5900;
const REG_OUT1: usize = 0x5904;
const REG_OUT2: usize = 0x5908;
const REG_OUT3: usize = 0x5918;
const REG_OUT4: usize = 0x5928;
const REG_OUT5: usize = 0x592c;

const PORT_MODE_DMA: u32 = 2;
const CFG_WAIT_NE4: u32 = 1 << 4;
const CFG_WAIT_NE5: u32 = 1 << 5;
const CFG_DMA_FLAG: u32 = 1 << 6;
const CFG_WAIT_PE20: u32 = 1 << 20;
const CFG_WAIT_PE22: u32 = 1 << 22;
const CFG_FIRST_TASK_MASK: u32 =
    CFG_WAIT_NE4 | CFG_WAIT_NE5 | CFG_WAIT_PE20 | CFG_WAIT_PE22;

const SRC2_CFG_VALUE: u32 = CFG_FIRST_TASK_MASK | (1 << 8);
const SRC1_DMA_CFG_VALUE: u32 = 0x0000_00ce;
const SRC_FMT_WORD_P1: u32 = (1 << 24) | 0x002031;
const RES_FMT_WORD_P1: u32 = (1 << 24) | 0x302031;
const SRC_DEP_CODE_DMA: u32 = 0x21;

const OUT0_VALUE: u32 = 0x0000_0012;
const OUT1_VALUE: u32 = 0x00a0_00a0;
const OUT2_FORM_VALUE: u32 = 0xe0;
const OUT3_VALUE: u32 = 0x0000_0000;
const OUT4_VALUE: u32 = 0x007f_0000;
const OUT5_VALUE: u32 = 0x2001_0701;

const BAR_SLOT_CONFIG_ZERO: u8 = 4;
const BAR_SLOT_INPUT: u8 = 6;
const BAR_SLOT_OUTPUT: u8 = 7;
const BAR_SLOT_KERNEL: u8 = 8;

const ALLOWED_REG_BLOCKS: [(usize, usize); 9] = [
    (0x0000, 0x005c),
    (0x4100, 0x41a4),
    (0x44d0, 0x44d4),
    (0x4500, 0x453c),
    (0x4900, 0x4930),
    (0x4d00, 0x4e44),
    (0x5100, 0x5154),
    (0x5500, 0x5620),
    (0x5900, 0x5930),
];

fn is_allowed_reg_word(word_idx: usize) -> bool {
    let addr = word_idx * 4;
    ALLOWED_REG_BLOCKS.iter().any(|&(lo, hi)| addr >= lo && addr < hi)
}

// ---------------------------------------------------------------------------
// 1x1 dense tiling geometry and deterministic tile chooser
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Conv1x1Shape {
    h: usize,
    w: usize,
    cin: usize,
    cout: usize,
}

#[derive(Clone, Copy, Debug)]
struct Tiling {
    log_ne: usize,
    f: usize,
    fat: usize,
    ocg: usize,
    sh_pref: usize,
    sh_max: usize,
    tile_height: usize,
}

impl Tiling {
    fn wu(self) -> usize {
        self.log_ne - self.f - self.fat
    }

    fn strip_width(self) -> usize {
        (128usize << self.fat) >> self.sh_pref
    }
}

/// Output channel blocks `(o0, count)` assigned to NE group `g` (`0 <= g < 2^f`).
fn group_output_blocks(
    cout: usize,
    f: usize,
    ocg: usize,
    g: usize,
) -> Vec<(usize, usize)> {
    let groups = 1usize << f;
    let blk = 1usize << ocg;
    let round = groups * blk;
    let full = cout / round;
    let rem = cout % round;
    let mut blocks = Vec::with_capacity(full + usize::from(rem > 0));
    for r in 0..full {
        blocks.push((r * round + g * blk, blk));
    }
    if rem > 0 {
        let base = rem / groups;
        let extra = rem % groups;
        let last_size = base + usize::from(g < extra);
        let last_start = g * base + g.min(extra);
        if last_size > 0 {
            blocks.push((full * round + last_start, last_size));
        }
    }
    blocks
}

fn src_px_1x1(sh: Conv1x1Shape, t: Tiling) -> usize {
    align_up(sh.w, 8).min(t.strip_width().max(32))
}

fn chs_bytes_1x1(sh: Conv1x1Shape, t: Tiling) -> usize {
    2 * src_px_1x1(sh, t)
}

fn dchs_bytes_1x1(sh: Conv1x1Shape, t: Tiling) -> usize {
    2 * align_up(sh.w, 8).min(t.strip_width().max(32))
}

fn src_row_stride_1x1(sh: Conv1x1Shape, t: Tiling) -> usize {
    sh.cin * chs_bytes_1x1(sh, t)
}

fn res_row_stride_1x1(sh: Conv1x1Shape, t: Tiling) -> usize {
    sh.cout * dchs_bytes_1x1(sh, t)
}

fn is_direct_1x1(target: AneTarget, sh: Conv1x1Shape, t: Tiling) -> bool {
    target.profile().direct_threshold(t.fat, t.sh_max) >= sh.w.min(32)
}

fn src_l2_bytes_1x1(sh: Conv1x1Shape, t: Tiling) -> usize {
    t.tile_height.min(sh.h) * src_row_stride_1x1(sh, t)
}

fn res_base_bytes_1x1(sh: Conv1x1Shape, t: Tiling) -> usize {
    align_up(src_l2_bytes_1x1(sh, t), DMA_LINE_BYTES)
}

fn res_l2_bytes_1x1(target: AneTarget, sh: Conv1x1Shape, t: Tiling) -> usize {
    if is_direct_1x1(target, sh, t) {
        (1usize << (t.f + t.ocg + t.fat)) * 512
    } else {
        t.tile_height.min(sh.h) * res_row_stride_1x1(sh, t)
    }
}

fn l2_use_bytes_1x1(target: AneTarget, sh: Conv1x1Shape, t: Tiling) -> usize {
    res_base_bytes_1x1(sh, t) + res_l2_bytes_1x1(target, sh, t)
}

fn first_div(wd: usize, base: usize) -> usize {
    for i in 0..6 {
        let d = base >> i;
        if d > 0 && wd.is_multiple_of(d) {
            return i;
        }
    }
    6
}

fn cover(w_aligned: usize, strip_w: usize, base: usize) -> usize {
    if strip_w == 0 || w_aligned == 0 {
        6
    } else if w_aligned <= strip_w {
        4.min(first_div(w_aligned, base))
    } else {
        let full_div = first_div(strip_w, base);
        let rem = w_aligned % strip_w;
        let mx = if rem == 0 { full_div } else { full_div.max(first_div(rem, base)) };
        4.min(mx)
    }
}

fn cover_min(w: usize, strip_w: usize, fat: usize) -> usize {
    let wu_base = 128usize << fat;
    let c8 = cover(align_up(w, 8), strip_w, wu_base);
    let c16 = cover(align_up(w, 16), strip_w, wu_base);
    let c32 = cover(align_up(w, 32), strip_w, wu_base);
    let c64 = cover(align_up(w, 64), strip_w, wu_base);
    c8.min(c16).min(c32.min(c64))
}

fn validate_conv1x1_shape(sh: Conv1x1Shape) -> Result<()> {
    ensure!((1..=65535).contains(&sh.h), "invalid H={}: must be in 1..=65535", sh.h);
    ensure!((1..=65535).contains(&sh.w), "invalid M/W={}: must be in 1..=65535", sh.w);
    ensure!(
        sh.cin >= 1 && sh.cin <= u32::MAX as usize,
        "invalid K/Cin={}: must be in 1..=u32::MAX",
        sh.cin
    );
    ensure!(
        sh.cout >= 1 && sh.cout <= u32::MAX as usize,
        "invalid N/Cout={}: must be in 1..=u32::MAX",
        sh.cout
    );
    Ok(())
}

fn choose_conv1x1_ocg(target: AneTarget, cout: usize, f: usize) -> Option<usize> {
    let prof = target.profile();
    let need = ceil_div(cout, 1usize << f);
    let ocg1 = ceil_log2(need);
    if ocg1 <= 4 {
        Some(ocg1)
    } else if cout <= prof.conv1x1_max_cout(f, 4) {
        Some(4)
    } else {
        None
    }
}

fn max_tile_height_1x1(target: AneTarget, sh: Conv1x1Shape, probe: Tiling) -> usize {
    let src_row = src_row_stride_1x1(sh, probe);
    let direct = is_direct_1x1(target, sh, probe);
    let th_bound = if direct {
        let res_bytes = (1usize << (probe.f + probe.ocg + probe.fat)) * 512;
        if res_bytes >= L2_CAPACITY_BYTES || src_row == 0 {
            0
        } else {
            sh.h.min((L2_CAPACITY_BYTES - res_bytes) / src_row)
        }
    } else {
        let per_row = src_row + res_row_stride_1x1(sh, probe);
        L2_CAPACITY_BYTES.checked_div(per_row).map_or(0, |q| sh.h.min(q))
    };
    for dec in 0..4 {
        if th_bound > dec {
            let th = th_bound - dec;
            if th >= 1 {
                let cand = Tiling { tile_height: th, ..probe };
                if l2_use_bytes_1x1(target, sh, cand) <= L2_CAPACITY_BYTES {
                    return th;
                }
            }
        }
    }
    0
}

#[derive(Clone, Copy, Debug)]
enum ChunkSizing {
    Fp16 { bias_in_kernel: bool },
    Quant { w_kind: u32, w_width: usize, per_lane_scale: bool, bias_in_kernel: bool },
}

fn packed_byte_count(width: usize, count: usize) -> usize {
    (count * width).div_ceil(8)
}

fn quant_table_bytes(w_kind: u32) -> usize {
    if w_kind == WKIND_INT4 { DMA_LINE_BYTES } else { 0 }
}

fn group_chunk_bytes_1x1(
    sh: Conv1x1Shape,
    t: Tiling,
    g: usize,
    sizing: ChunkSizing,
) -> usize {
    let blocks = group_output_blocks(sh.cout, t.f, t.ocg, g);
    if blocks.is_empty() {
        return 0;
    }
    match sizing {
        ChunkSizing::Fp16 { bias_in_kernel } => {
            let words_per_out = sh.cin + usize::from(bias_in_kernel);
            let group_outs: usize = blocks.iter().map(|&(_, n)| n).sum();
            align_up(2 * group_outs * words_per_out, DMA_LINE_BYTES)
        }
        ChunkSizing::Quant { w_kind, w_width, per_lane_scale, bias_in_kernel } => {
            let mut body = quant_table_bytes(w_kind);
            for &(_, n) in &blocks {
                if per_lane_scale {
                    body += 2 * n;
                }
                if bias_in_kernel {
                    body += 2 * n;
                }
                body += packed_byte_count(w_width, sh.cin * n);
            }
            align_up(body, DMA_LINE_BYTES)
        }
    }
}

fn validate_tiling_1x1(
    target: AneTarget,
    sh: Conv1x1Shape,
    t: Tiling,
    sizing: ChunkSizing,
) -> Result<()> {
    validate_conv1x1_shape(sh)?;
    ensure!(t.log_ne <= 4, "log_ne {} > 4", t.log_ne);
    ensure!(t.fat <= 1, "fat {} > 1", t.fat);
    ensure!(t.f + t.fat <= t.log_ne, "f + fat > log_ne");
    ensure!(t.wu() <= 3, "WU {} > 3", t.wu());
    ensure!(t.ocg <= 4, "ocg {} > 4", t.ocg);
    let max_cout = target.profile().conv1x1_max_cout(t.f, t.ocg);
    ensure!(
        sh.cout <= max_cout,
        "Cout {} exceeds {} coverage {max_cout}",
        sh.cout,
        target.profile().name
    );
    let strip_w = t.strip_width();
    ensure!((8..=256).contains(&strip_w), "strip width {strip_w} outside 8..=256");
    ensure!(t.sh_pref <= t.sh_max && t.sh_max <= 4, "invalid shift bounds");
    ensure!(t.tile_height >= 1 && t.tile_height <= sh.h, "invalid tileHeight");
    let max_f = 4.min(ceil_log2(sh.cout));
    ensure!(t.f <= max_f, "f {} > max_f {max_f}", t.f);
    ensure!(cover_min(sh.w, strip_w, t.fat) <= t.sh_max, "coverMin exceeds shMax");
    let l2 = l2_use_bytes_1x1(target, sh, t);
    ensure!(l2 <= L2_CAPACITY_BYTES, "L2 footprint {l2} > {L2_CAPACITY_BYTES}");
    let groups = 1usize << t.f;
    for g in 0..groups {
        let sz = group_chunk_bytes_1x1(sh, t, g, sizing);
        ensure!(sz <= MAX_KERNEL_CHUNK_BYTES, "group {g} chunk {sz}B exceeds 64 KiB");
    }
    Ok(())
}

fn choose_tiling_1x1(
    target: AneTarget,
    sh: Conv1x1Shape,
    sizing: ChunkSizing,
) -> Result<Tiling> {
    validate_conv1x1_shape(sh)?;
    let max_f = 4.min(ceil_log2(sh.cout));
    for log_ne in (0..=4).rev() {
        for fat in 0..=1 {
            for f in (0..=max_f).rev() {
                if f + fat > log_ne || (log_ne - f - fat) > 3 {
                    continue;
                }
                let Some(ocg) = choose_conv1x1_ocg(target, sh.cout, f) else {
                    continue;
                };
                for sh_pref in 0..=4 {
                    let strip_w = (128usize << fat) >> sh_pref;
                    if !(8..=256).contains(&strip_w) {
                        continue;
                    }
                    let c_min = cover_min(sh.w, strip_w, fat);
                    let sh_max_start = sh_pref.max(c_min);
                    if sh_max_start > 4 {
                        continue;
                    }
                    for sh_max in sh_max_start..=4 {
                        let probe = Tiling {
                            log_ne,
                            f,
                            fat,
                            ocg,
                            sh_pref,
                            sh_max,
                            tile_height: 1,
                        };
                        let max_th = max_tile_height_1x1(target, sh, probe);
                        if max_th >= 1 {
                            let cand = Tiling { tile_height: max_th, ..probe };
                            if validate_tiling_1x1(target, sh, cand, sizing).is_ok() {
                                return Ok(cand);
                            }
                        }
                    }
                }
            }
        }
    }
    bail!(
        "no legal {} tiling found for 1x1 dense shape (H={}, W={}, Cin={}, Cout={})",
        target.profile().name,
        sh.h,
        sh.w,
        sh.cin,
        sh.cout
    )
}

fn choose_output_slices<F>(
    target: AneTarget,
    h: usize,
    w: usize,
    cin: usize,
    cout: usize,
    mut sizing_for_dc: F,
) -> Result<Vec<usize>>
where
    F: FnMut(usize) -> ChunkSizing,
{
    let full = Conv1x1Shape { h, w, cin, cout };
    validate_conv1x1_shape(full)?;
    let mut can_fit = |dc: usize| -> bool {
        let sh = Conv1x1Shape { h, w, cin, cout: dc };
        choose_tiling_1x1(target, sh, sizing_for_dc(dc)).is_ok()
    };

    if can_fit(cout) {
        return Ok(vec![cout]);
    }

    let max_single = (cout - 1).min(target.profile().conv1x1_max_cout(4, 4));
    ensure!(
        max_single > 0,
        "no legal {} output-channel split for ({h}x{w}, {cin}->{cout})",
        target.profile().name
    );

    for align_step in [32usize, 16, 8, 1] {
        let top = (max_single / align_step) * align_step;
        let count = top / align_step;
        for i in 0..count {
            let s = top - i * align_step;
            if s == 0 || s >= cout {
                continue;
            }
            let num_slices = ceil_div(cout, s);
            if num_slices > MAX_SPLIT_TASKS {
                continue;
            }
            let rem = cout % s;
            if can_fit(s) && (rem == 0 || can_fit(rem)) {
                let mut slices = vec![s; cout / s];
                if rem > 0 {
                    slices.push(rem);
                }
                return Ok(slices);
            }
        }
    }

    bail!(
        "no legal {} output-channel split for ({h}x{w}, {cin}->{cout})",
        target.profile().name
    )
}

// ---------------------------------------------------------------------------
// Kernel chunk packers (FP16 and quantized INT8 / INT4)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct KernelChunkSlot {
    slot: usize,
    offset: usize,
    size: usize,
}

struct PackedFp16Kernel {
    bytes: Vec<u8>,
    slots: Vec<KernelChunkSlot>,
    bias_in_kernel: bool,
    scalar_bias_bits: u16,
}

fn pack_fp16_kernel(
    target: AneTarget,
    sh: Conv1x1Shape,
    tiling: Tiling,
    weights: &[u16],
    bias: Option<&[u16]>,
) -> Result<PackedFp16Kernel> {
    let expected_w =
        sh.cout.checked_mul(sh.cin).ok_or_else(|| anyhow!("weight size overflow"))?;
    ensure!(
        weights.len() == expected_w,
        "weights len {} != expected {expected_w} (N={} * K={})",
        weights.len(),
        sh.cout,
        sh.cin
    );
    if let Some(b) = bias {
        ensure!(b.len() == sh.cout, "bias len {} != N={}", b.len(), sh.cout);
    }

    let scalar_bias_mode = sh.cout == 1;
    let bias_in_kernel = bias.is_some() && !scalar_bias_mode;
    let scalar_bias_bits = if scalar_bias_mode {
        bias.and_then(|b| b.first().copied()).unwrap_or(0)
    } else {
        0
    };

    validate_tiling_1x1(target, sh, tiling, ChunkSizing::Fp16 { bias_in_kernel })?;

    let groups = 1usize << tiling.f;
    let rep = (1usize << tiling.log_ne) >> tiling.f;
    ensure!(rep > 0 && groups * rep <= 16, "invalid chunk replication geometry");

    let mut slot_chunks: Vec<(usize, Vec<u8>)> = Vec::with_capacity(16);
    let mut total_bytes = 0usize;

    for g in 0..groups {
        let blocks = group_output_blocks(sh.cout, tiling.f, tiling.ocg, g);
        if blocks.is_empty() {
            continue;
        }
        let est =
            group_chunk_bytes_1x1(sh, tiling, g, ChunkSizing::Fp16 { bias_in_kernel });
        let mut chunk = Vec::with_capacity(est);
        for &(o0, n) in &blocks {
            if bias_in_kernel && let Some(b) = bias {
                for k in 0..n {
                    chunk.extend_from_slice(&b[o0 + k].to_le_bytes());
                }
            }
            for ci in 0..sh.cin {
                for k in 0..n {
                    let o = o0 + k;
                    chunk.extend_from_slice(&weights[o * sh.cin + ci].to_le_bytes());
                }
            }
        }
        let padded = align_up(chunk.len(), DMA_LINE_BYTES);
        chunk.resize(padded, 0);
        ensure!(
            chunk.len() <= MAX_KERNEL_CHUNK_BYTES,
            "FP16 kernel group {g} chunk {}B exceeds 64 KiB",
            chunk.len()
        );
        if target.profile().replicate_kernel_chunk_slots {
            for j in 0..rep {
                let s = g * rep + j;
                ensure!(s < 16, "chunk slot {s} >= 16");
                total_bytes += chunk.len();
                slot_chunks.push((s, chunk.clone()));
            }
        } else {
            let s = g * rep;
            ensure!(s < 16, "chunk slot {s} >= 16");
            total_bytes += chunk.len();
            slot_chunks.push((s, chunk));
        }
    }
    ensure!(!slot_chunks.is_empty() && total_bytes > 0, "empty packed kernel");

    let mut bytes = Vec::with_capacity(total_bytes);
    let mut slots = Vec::with_capacity(slot_chunks.len());
    for (s, chunk) in slot_chunks {
        let offset = bytes.len();
        let size = chunk.len();
        bytes.extend_from_slice(&chunk);
        slots.push(KernelChunkSlot { slot: s, offset, size });
    }

    Ok(PackedFp16Kernel { bytes, slots, bias_in_kernel, scalar_bias_bits })
}

#[derive(Clone, Copy, Debug)]
struct QuantFormatSpec {
    w_kind: u32,
    w_width: usize,
}

impl QuantFormatSpec {
    const INT8: Self = Self { w_kind: WKIND_INT8, w_width: 8 };
    const INT4: Self = Self { w_kind: WKIND_INT4, w_width: 4 };
}

struct PackedQuantKernel {
    bytes: Vec<u8>,
    slots: Vec<KernelChunkSlot>,
    fmt: QuantFormatSpec,
    per_lane_scale: bool,
    bias_in_kernel: bool,
    tensor_scale_fp16: u16,
    scale_pexp: usize,
    bias_shift: usize,
}

fn f16_is_finite(h: u16) -> bool {
    (h & 0x7c00) != 0x7c00
}

fn float_to_f16_canonical_zero(v: f64) -> u16 {
    let h = f16::from_f64(v).to_bits();
    if h == 0x8000 { 0x0000 } else { h }
}

fn f16_to_f64(h: u16) -> f64 {
    f64::from(f16::from_bits(h).to_f32())
}

fn ldexp_f64(x: f64, e: i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    x * 2.0f64.powi(e)
}

fn compute_pexp(scales: &[f32]) -> usize {
    let Some(&first) = scales.first() else {
        return 0;
    };
    let mut min_scale = f64::from(first);
    for &s in &scales[1..] {
        let sf = f64::from(s);
        if sf < min_scale {
            min_scale = sf;
        }
    }
    let threshold = ldexp_f64(1.0, -16);
    for e in 0..=MAX_QUANT_SCALE_PEXP {
        if ldexp_f64(min_scale, e as i32) >= threshold {
            return e;
        }
    }
    MAX_QUANT_SCALE_PEXP
}

fn compute_bias_shift(eff_scales: &[f64], biases: &[f64]) -> usize {
    if biases.is_empty() || eff_scales.is_empty() {
        return 0;
    }
    let mut max_ratio = 0.0f64;
    for (o, &b) in biases.iter().enumerate() {
        let s = if eff_scales.len() == 1 { eff_scales[0] } else { eff_scales[o] };
        if s > 0.0 {
            let r = (b / s).abs();
            if r > max_ratio {
                max_ratio = r;
            }
        }
    }
    for shift in 0..=MAX_QUANT_BIAS_SHIFT {
        if ldexp_f64(max_ratio, -(shift as i32)) < 32768.0 {
            return shift;
        }
    }
    MAX_QUANT_BIAS_SHIFT
}

fn pack_quant_kernel(
    target: AneTarget,
    sh: Conv1x1Shape,
    tiling: Tiling,
    fmt: QuantFormatSpec,
    codes: &[i8],
    scales: &[f32],
    bias: Option<&[u16]>,
) -> Result<PackedQuantKernel> {
    let expected_codes = sh
        .cout
        .checked_mul(sh.cin)
        .ok_or_else(|| anyhow!("quant code count overflow"))?;
    ensure!(
        codes.len() == expected_codes,
        "quant codes len {} != expected {expected_codes}",
        codes.len()
    );
    ensure!(
        scales.len() == 1 || scales.len() == sh.cout,
        "quant scales len {} must be 1 or N={}",
        scales.len(),
        sh.cout
    );
    for (i, &s) in scales.iter().enumerate() {
        ensure!(
            s.is_finite() && s > 0.0,
            "quant scale[{i}]={s} must be finite and strictly positive"
        );
    }
    if fmt.w_width == 4 {
        for (i, &c) in codes.iter().enumerate() {
            ensure!(
                (-8..=7).contains(&c),
                "int4 code[{i}]={c} outside signed [-8, 7] range"
            );
        }
    }
    if let Some(b) = bias {
        ensure!(b.len() == sh.cout, "bias len {} != N={}", b.len(), sh.cout);
    }

    let per_lane_scale = scales.len() > 1 && sh.cout > 1;
    let bias_in_kernel = bias.is_some();
    let sizing = ChunkSizing::Quant {
        w_kind: fmt.w_kind,
        w_width: fmt.w_width,
        per_lane_scale,
        bias_in_kernel,
    };
    validate_tiling_1x1(target, sh, tiling, sizing)?;

    let scale_pexp = compute_pexp(scales);
    let mut stored_scales = Vec::with_capacity(sh.cout);
    let mut eff_scales = Vec::with_capacity(sh.cout);
    for o in 0..sh.cout {
        let raw_s = f64::from(if scales.len() == 1 { scales[0] } else { scales[o] });
        let h = float_to_f16_canonical_zero(ldexp_f64(raw_s, scale_pexp as i32));
        ensure!(
            f16_is_finite(h) && h != 0 && (h & 0x8000) == 0,
            "quant scale[{o}]={raw_s} with pexp={scale_pexp} is not finite positive fp16 ({h:#x})"
        );
        stored_scales.push(h);
        eff_scales.push(ldexp_f64(f16_to_f64(h), -(scale_pexp as i32)));
    }
    let tensor_scale_fp16 = if per_lane_scale { 0 } else { stored_scales[0] };

    let (bias_shift, folded_biases) = match bias {
        None => (0usize, Vec::new()),
        Some(b) => {
            let mut b_f64 = Vec::with_capacity(sh.cout);
            for (o, &h) in b.iter().enumerate() {
                ensure!(f16_is_finite(h), "bias[{o}] ({h:#x}) is not finite fp16");
                b_f64.push(f16_to_f64(h));
            }
            let b_shift = compute_bias_shift(&eff_scales, &b_f64);
            let mut folded = Vec::with_capacity(sh.cout);
            for o in 0..sh.cout {
                let ratio = b_f64[o] / eff_scales[o];
                let h =
                    float_to_f16_canonical_zero(ldexp_f64(ratio, -(b_shift as i32)));
                ensure!(f16_is_finite(h), "folded bias[{o}] overflows finite fp16");
                folded.push(h);
            }
            (b_shift, folded)
        }
    };

    let groups = 1usize << tiling.f;
    let rep = (1usize << tiling.log_ne) >> tiling.f;
    ensure!(rep > 0 && groups * rep <= 16, "invalid chunk replication geometry");

    let mut slot_chunks: Vec<(usize, Vec<u8>)> = Vec::with_capacity(16);
    let mut total_bytes = 0usize;

    for g in 0..groups {
        let blocks = group_output_blocks(sh.cout, tiling.f, tiling.ocg, g);
        if blocks.is_empty() {
            continue;
        }
        let est = group_chunk_bytes_1x1(sh, tiling, g, sizing);
        let mut chunk = Vec::with_capacity(est);
        if fmt.w_kind == WKIND_INT4 {
            chunk.extend_from_slice(&INT4_DECODE_TABLE);
            chunk.resize(DMA_LINE_BYTES, 0);
        }
        for &(o0, n) in &blocks {
            if per_lane_scale {
                for k in 0..n {
                    chunk.extend_from_slice(&stored_scales[o0 + k].to_le_bytes());
                }
            }
            if bias_in_kernel {
                for k in 0..n {
                    chunk.extend_from_slice(&folded_biases[o0 + k].to_le_bytes());
                }
            }
            if fmt.w_width == 8 {
                for ci in 0..sh.cin {
                    for k in 0..n {
                        let o = o0 + k;
                        chunk.push(codes[o * sh.cin + ci] as u8);
                    }
                }
            } else {
                // LSB-first 4-bit nibble packing over `(ci, k)` lane-fastest order.
                let mut have_lo = false;
                let mut lo_nib = 0u8;
                for ci in 0..sh.cin {
                    for k in 0..n {
                        let o = o0 + k;
                        let nib = (codes[o * sh.cin + ci] as u8) & 0x0f;
                        if !have_lo {
                            lo_nib = nib;
                            have_lo = true;
                        } else {
                            chunk.push(lo_nib | (nib << 4));
                            have_lo = false;
                        }
                    }
                }
                if have_lo {
                    chunk.push(lo_nib);
                }
            }
        }
        let padded = align_up(chunk.len(), DMA_LINE_BYTES);
        chunk.resize(padded, 0);
        ensure!(
            chunk.len() <= MAX_KERNEL_CHUNK_BYTES,
            "quant kernel group {g} chunk {}B exceeds 64 KiB",
            chunk.len()
        );
        if target.profile().replicate_kernel_chunk_slots {
            for j in 0..rep {
                let s = g * rep + j;
                ensure!(s < 16, "chunk slot {s} >= 16");
                total_bytes += chunk.len();
                slot_chunks.push((s, chunk.clone()));
            }
        } else {
            let s = g * rep;
            ensure!(s < 16, "chunk slot {s} >= 16");
            total_bytes += chunk.len();
            slot_chunks.push((s, chunk));
        }
    }
    ensure!(!slot_chunks.is_empty() && total_bytes > 0, "empty packed quant kernel");

    let mut bytes = Vec::with_capacity(total_bytes);
    let mut slots = Vec::with_capacity(slot_chunks.len());
    for (s, chunk) in slot_chunks {
        let offset = bytes.len();
        let size = chunk.len();
        bytes.extend_from_slice(&chunk);
        slots.push(KernelChunkSlot { slot: s, offset, size });
    }

    Ok(PackedQuantKernel {
        bytes,
        slots,
        fmt,
        per_lane_scale,
        bias_in_kernel,
        tensor_scale_fp16,
        scale_pexp,
        bias_shift,
    })
}

// ---------------------------------------------------------------------------
// Task register lowering and task stream encoding
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct RegWrite {
    byte_addr: usize,
    value: u32,
}

#[derive(Clone, Debug)]
struct BarRegWrite {
    base_byte_addr: usize,
    bar_slot: u8,
    values: Vec<u32>,
}

#[derive(Clone, Debug)]
enum RegRecord {
    Sequential { base_word: u16, bar_slot: Option<u8>, values: Vec<u32> },
    Bitmask { base_word: u16, mask: u16, values: Vec<u32> },
}

struct TaskDesc {
    task_id: usize,
    log_ne: usize,
    is_first: bool,
    is_last: bool,
    plain_writes: Vec<RegWrite>,
    bar_writes: Vec<BarRegWrite>,
    /// `(bar_rec_index, payload_word_index)` entries needing a `__KERN_0` relocation.
    kernel_relocs: Vec<(usize, usize)>,
}

fn u32_checked(n: usize, label: &str) -> Result<u32> {
    u32::try_from(n).map_err(|_| anyhow!("{label}: value {n} overflows u32"))
}

fn pack_plain_writes(writes: &[RegWrite]) -> Result<Vec<RegRecord>> {
    for w in writes {
        ensure!(w.byte_addr.is_multiple_of(4), "unaligned reg addr {:#x}", w.byte_addr);
        let word = w.byte_addr / 4;
        ensure!(word <= 0x7fff, "reg word {word:#x} exceeds 15 bits");
        ensure!(
            is_allowed_reg_word(word),
            "reg addr {:#x} outside allowed blocks",
            w.byte_addr
        );
    }
    let mut sorted = writes.to_vec();
    sorted.sort_by_key(|w| w.byte_addr);
    for pair in sorted.windows(2) {
        ensure!(
            pair[0].byte_addr != pair[1].byte_addr,
            "duplicate register write at {:#x}",
            pair[0].byte_addr
        );
    }

    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < sorted.len() {
        let base_word = sorted[idx].byte_addr / 4;
        let mut seq_len = 1usize;
        while idx + seq_len < sorted.len() && seq_len < 64 {
            if sorted[idx + seq_len].byte_addr / 4 == base_word + seq_len {
                seq_len += 1;
            } else {
                break;
            }
        }
        let mut bm_len = 1usize;
        while idx + bm_len < sorted.len() {
            if sorted[idx + bm_len].byte_addr / 4 <= base_word + 16 {
                bm_len += 1;
            } else {
                break;
            }
        }
        if bm_len > seq_len {
            let mut mask = 0u16;
            let mut vals = Vec::with_capacity(bm_len);
            vals.push(sorted[idx].value);
            for k in 1..bm_len {
                let w = sorted[idx + k].byte_addr / 4;
                mask |= 1u16 << (w - base_word - 1);
                vals.push(sorted[idx + k].value);
            }
            out.push(RegRecord::Bitmask {
                base_word: base_word as u16,
                mask,
                values: vals,
            });
            idx += bm_len;
        } else {
            let vals = sorted[idx..idx + seq_len].iter().map(|w| w.value).collect();
            out.push(RegRecord::Sequential {
                base_word: base_word as u16,
                bar_slot: None,
                values: vals,
            });
            idx += seq_len;
        }
    }
    Ok(out)
}

fn encode_reg_record(rec: &RegRecord) -> Result<(u32, &[u32])> {
    match rec {
        RegRecord::Sequential { base_word, bar_slot, values } => {
            ensure!(*base_word <= 0x7fff, "sequential base exceeds 15 bits");
            ensure!(
                !values.is_empty() && values.len() <= 64,
                "sequential value count {} outside 1..=64",
                values.len()
            );
            for i in 0..values.len() {
                ensure!(
                    is_allowed_reg_word(usize::from(*base_word) + i),
                    "sequential reg word out of allowed blocks"
                );
            }
            let bar_bits = match bar_slot {
                None => 0u32,
                Some(slot) => {
                    ensure!(*slot <= 63, "BAR slot {slot} > 63");
                    (1u32 << 29) | (u32::from(*slot) << 23)
                }
            };
            let count_field = (((values.len() - 1) as u32) & 0x3f) << 15;
            let hdr = bar_bits | count_field | u32::from(*base_word);
            Ok((hdr, values.as_slice()))
        }
        RegRecord::Bitmask { base_word, mask, values } => {
            ensure!(*base_word <= 0x7fff, "bitmask base exceeds 15 bits");
            let expected = 1 + mask.count_ones() as usize;
            ensure!(values.len() == expected, "bitmask count mismatch");
            ensure!(
                is_allowed_reg_word(usize::from(*base_word)),
                "bitmask base out of allowed blocks"
            );
            for bit in 0..16 {
                if ((mask >> bit) & 1) == 1 {
                    ensure!(
                        is_allowed_reg_word(usize::from(*base_word) + bit + 1),
                        "bitmask target out of allowed blocks"
                    );
                }
            }
            let hdr = (1u32 << 31) | (u32::from(*mask) << 15) | u32::from(*base_word);
            Ok((hdr, values.as_slice()))
        }
    }
}

fn encode_task_header(
    target: AneTarget,
    task_id: usize,
    total_words: usize,
    log_ne: usize,
    is_first: bool,
    is_last: bool,
) -> Result<[u32; 9]> {
    ensure!(task_id <= 0xffff, "taskId {task_id} > 0xffff");
    ensure!(log_ne <= 4, "logNE {log_ne} > 4");
    ensure!(
        (9..=0x7ff).contains(&total_words),
        "task total words {total_words} outside 9..=0x7ff"
    );
    let prof = target.profile();
    let w0 = (task_id as u32) | (((total_words as u32) & 0x7ff) << 16);
    let w2 = (if is_first { 0x68 } else { 0 }) | (if is_last { 1 << 26 } else { 0 });
    let w4 = prof.task_header4_base
        | (if is_first { 0x8 } else { 0 })
        | (if is_first || is_last { prof.task_header4_edge_bits } else { 0 });
    let ene = (log_ne + 1) as u32;
    let w8 = 1 | (if is_last { 8 } else { 0 }) | (ene << 16);
    Ok([w0, 0, w2, 0, w4, 0, 0, 0, w8])
}

struct EncodedTaskStream {
    bytes: Vec<u8>,
    task_count: u32,
    record_count: u32,
    reloc_offsets: Vec<u32>,
}

fn encode_tasks(target: AneTarget, tasks: &[TaskDesc]) -> Result<EncodedTaskStream> {
    ensure!(!tasks.is_empty(), "program must contain at least 1 task");
    let prof = target.profile();
    let mut out = Vec::with_capacity(16 + tasks.len() * 256);
    out.extend_from_slice(&prof.default_prologue.to_le_bytes());
    out.resize(16, 0);

    let mut total_records = 0usize;
    let mut total_record_limit = 0usize;
    let mut reloc_offsets = Vec::with_capacity(tasks.len());

    for (ti, td) in tasks.iter().enumerate() {
        let mut bar_addrs = Vec::new();
        let mut bar_recs = Vec::with_capacity(td.bar_writes.len());
        for br in &td.bar_writes {
            ensure!(br.base_byte_addr.is_multiple_of(4), "unaligned BAR reg addr");
            ensure!(!br.values.is_empty() && br.values.len() <= 64, "invalid BAR len");
            let base_word = br.base_byte_addr / 4;
            ensure!(base_word <= 0x7fff, "BAR base word exceeds 15 bits");
            for i in 0..br.values.len() {
                let addr = br.base_byte_addr + 4 * i;
                ensure!(!bar_addrs.contains(&addr), "duplicate BAR addr {addr:#x}");
                bar_addrs.push(addr);
            }
            bar_recs.push(RegRecord::Sequential {
                base_word: base_word as u16,
                bar_slot: Some(br.bar_slot),
                values: br.values.clone(),
            });
        }
        for pw in &td.plain_writes {
            ensure!(
                !bar_addrs.contains(&pw.byte_addr),
                "register {:#x} written by both plain and BAR records",
                pw.byte_addr
            );
        }
        let plain_recs = pack_plain_writes(&td.plain_writes)?;
        let plain_count = plain_recs.len();
        let mut all_recs = plain_recs;
        all_recs.extend(bar_recs);

        let rec_words: usize = all_recs
            .iter()
            .map(|r| match r {
                RegRecord::Sequential { values, .. }
                | RegRecord::Bitmask { values, .. } => 1 + values.len(),
            })
            .sum();
        let total_words = 9 + rec_words;
        let hdr = encode_task_header(
            target,
            td.task_id,
            total_words,
            td.log_ne,
            td.is_first,
            td.is_last,
        )?;
        for w in hdr {
            out.extend_from_slice(&w.to_le_bytes());
        }

        let rec_start = out.len();
        for (ri, rec) in all_recs.iter().enumerate() {
            let (rec_hdr, vals) = encode_reg_record(rec)?;
            out.extend_from_slice(&rec_hdr.to_le_bytes());
            for (pi, &v) in vals.iter().enumerate() {
                let payload_off = out.len();
                for &(bar_idx, word_idx) in &td.kernel_relocs {
                    if ri == plain_count + bar_idx && pi == word_idx {
                        reloc_offsets
                            .push(u32_checked(payload_off, "reloc patchOffset")?);
                    }
                }
                out.extend_from_slice(&v.to_le_bytes());
            }
            total_records += 1;
        }
        let task_end = out.len();
        total_record_limit += (task_end - rec_start) / 8;

        let is_last_task = ti + 1 == tasks.len();
        if !is_last_task {
            let padded = align_up(out.len(), 16);
            out.resize(padded, 0);
        } else if prof.require_tight_end {
            debug_assert_eq!(out.len(), task_end);
        }
    }

    ensure!(
        out.len() >= 16 && out.len() <= MAX_TEXT_BYTES && out.len().is_multiple_of(4),
        "encoded task stream size {} outside valid bounds",
        out.len()
    );
    ensure!(
        total_records >= 1 && total_records <= total_record_limit,
        "task stream record count {total_records} outside 1..={total_record_limit}"
    );
    let expected_relocs: usize = tasks.iter().map(|t| t.kernel_relocs.len()).sum();
    ensure!(
        reloc_offsets.len() == expected_relocs,
        "resolved {} relocations != expected {expected_relocs}",
        reloc_offsets.len()
    );

    Ok(EncodedTaskStream {
        bytes: out,
        task_count: u32_checked(tasks.len(), "task_count")?,
        record_count: u32_checked(total_records, "record_count")?,
        reloc_offsets,
    })
}

fn encode_conv_cfg_1x1() -> u32 {
    // kw=1, kh=1, sx=1, sy=1, pl=0, pt=0, hx=1, vy=1
    1 | (1 << 6) | (1 << 13) | (1 << 15) | (1 << 28) | (1 << 30)
}

fn encode_ne_common(t: Tiling) -> u32 {
    ((t.sh_pref as u32) << 8)
        | ((t.sh_pref as u32) << 12)
        | ((t.sh_max as u32) << 16)
        | ((t.f as u32) << 19)
}

fn encode_ne_tile(t: Tiling) -> u32 {
    (t.ocg as u32) | ((t.fat as u32) << 3) | ((t.wu() as u32) << 4)
}

fn encode_src1_cfg(is_first: bool, wait_ne5: bool) -> u32 {
    PORT_MODE_DMA
        | CFG_DMA_FLAG
        | (1 << 8)
        | if is_first { CFG_FIRST_TASK_MASK } else { 0 }
        | if wait_ne5 { CFG_WAIT_NE5 } else { 0 }
}

fn encode_res_cfg(is_first: bool, direct: bool) -> u32 {
    PORT_MODE_DMA
        | (u32::from(direct) << 3)
        | CFG_DMA_FLAG
        | (1 << 8)
        | if is_first { CFG_FIRST_TASK_MASK } else { 0 }
}

fn encode_chunk_slot(enable: bool, task_id: u32) -> u32 {
    u32::from(enable) | (1 << 5) | (task_id << 16)
}

fn encode_kernel_stage(is_last: bool, stage: u32) -> u32 {
    (1 << 6) | (u32::from(is_last) << 7) | (1 << 9) | (stage << 16)
}

#[allow(clippy::too_many_arguments)]
fn lower_linear_task_fp16(
    target: AneTarget,
    sh: Conv1x1Shape,
    tiling: Tiling,
    packed: &PackedFp16Kernel,
    task_id: usize,
    total_tasks: usize,
    kern_base_off: usize,
    out_off: usize,
    wait_ne5: bool,
) -> Result<TaskDesc> {
    let is_first = task_id == 0;
    let is_last = task_id + 1 == total_tasks;
    let direct = is_direct_1x1(target, sh, tiling);
    let chs = chs_bytes_1x1(sh, tiling);
    let dchs = dchs_bytes_1x1(sh, tiling);
    let src_row = src_row_stride_1x1(sh, tiling);
    let res_row = res_row_stride_1x1(sh, tiling);
    let res_base = res_base_bytes_1x1(sh, tiling);
    let row_stride = align_up(2 * sh.w, DMA_LINE_BYTES);
    let plane_stride = sh.h * row_stride;

    let prof = target.profile();
    let tid = u32_checked(task_id, "taskId")?;
    let w_ne_op = 0x0010_3c00 | (u32::from(packed.bias_in_kernel) << 4);

    let mut plain = vec![
        RegWrite { byte_addr: REG_WIN, value: u32_checked(sh.w, "Win")? },
        RegWrite { byte_addr: REG_HIN, value: u32_checked(sh.h, "Hin")? },
        RegWrite { byte_addr: REG_CIN, value: u32_checked(sh.cin, "Cin")? },
        RegWrite { byte_addr: REG_WOUT, value: u32_checked(sh.w, "Wout")? },
        RegWrite { byte_addr: REG_HOUT, value: u32_checked(sh.h, "Hout")? },
        RegWrite { byte_addr: REG_COUT, value: u32_checked(sh.cout, "Cout")? },
        RegWrite { byte_addr: REG_CONV_CFG, value: encode_conv_cfg_1x1() },
        RegWrite { byte_addr: REG_TH, value: u32_checked(tiling.tile_height, "TH")? },
        RegWrite { byte_addr: REG_NE_COMMON, value: encode_ne_common(tiling) },
        RegWrite { byte_addr: REG_NE_TILE, value: encode_ne_tile(tiling) },
        RegWrite { byte_addr: REG_TARGET_CFG, value: prof.target_cfg },
        RegWrite {
            byte_addr: REG_SRC1_CFG,
            value: encode_src1_cfg(is_first, wait_ne5),
        },
        RegWrite { byte_addr: REG_SRC1_BASE, value: 0 },
        RegWrite {
            byte_addr: REG_SRC1_CHAN_STRIDE,
            value: u32_checked(chs, "src1ChanStride")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_ROW_STRIDE,
            value: u32_checked(src_row, "src1RowStride")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_ROW_BYTES_A,
            value: u32_checked(sh.cin * chs, "src1RowBytesA")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_ROW_BYTES_B,
            value: u32_checked(sh.cin * chs, "src1RowBytesB")?,
        },
        RegWrite { byte_addr: REG_RES_CFG, value: encode_res_cfg(is_first, direct) },
        RegWrite { byte_addr: REG_RES_BASE, value: u32_checked(res_base, "resBase")? },
        RegWrite { byte_addr: REG_NE_CFG, value: prof.ne_cfg },
        RegWrite { byte_addr: REG_NE_OP, value: w_ne_op },
        RegWrite { byte_addr: REG_NE_SCALE, value: FP16_ONE_BITS },
        RegWrite { byte_addr: REG_SRC1_DMA_CFG, value: SRC1_DMA_CFG_VALUE },
        RegWrite {
            byte_addr: REG_SRC1_DMA_ROW_STRIDE,
            value: u32_checked(row_stride, "src1DmaRowStride")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_DMA_PLANE_STRIDE,
            value: u32_checked(plane_stride, "src1DmaPlaneStride")?,
        },
        RegWrite { byte_addr: REG_SRC1_FMT, value: SRC_FMT_WORD_P1 },
        RegWrite {
            byte_addr: REG_RES_DMA_ROW_STRIDE,
            value: u32_checked(row_stride, "resDmaRowStride")?,
        },
        RegWrite {
            byte_addr: REG_RES_DMA_PLANE_STRIDE,
            value: u32_checked(plane_stride, "resDmaPlaneStride")?,
        },
        RegWrite { byte_addr: REG_RES_FMT, value: RES_FMT_WORD_P1 },
        RegWrite {
            byte_addr: REG_KERNEL_STAGE,
            value: encode_kernel_stage(is_last, u32_checked(task_id + 1, "stage")?),
        },
    ];

    if is_first {
        plain.push(RegWrite { byte_addr: REG_SRC2_CFG, value: SRC2_CFG_VALUE });
    }
    if !direct {
        let res_row_bytes = u32_checked(sh.cout * dchs, "resRowBytes")?;
        plain.push(RegWrite {
            byte_addr: REG_RES_CHAN_STRIDE,
            value: u32_checked(dchs, "resChanStride")?,
        });
        plain.push(RegWrite {
            byte_addr: REG_RES_ROW_STRIDE,
            value: u32_checked(res_row, "resRowStride")?,
        });
        plain.push(RegWrite { byte_addr: REG_RES_ROW_BYTES_A, value: res_row_bytes });
        plain.push(RegWrite { byte_addr: REG_RES_ROW_BYTES_B, value: res_row_bytes });
    }
    if sh.cout == 1 {
        plain.push(RegWrite {
            byte_addr: REG_SCALAR_BIAS,
            value: u32::from(packed.scalar_bias_bits),
        });
    }

    let slot_on = encode_chunk_slot(true, tid);
    let slot_off = encode_chunk_slot(false, tid);
    for s in 0..16 {
        if let Some(cs) = packed.slots.iter().find(|cs| cs.slot == s) {
            plain.push(RegWrite { byte_addr: reg_chunk_slot(s), value: slot_on });
            plain.push(RegWrite {
                byte_addr: reg_chunk_offset(s),
                value: u32_checked(cs.offset, "chunkOffset")?,
            });
            plain.push(RegWrite {
                byte_addr: reg_chunk_size(s),
                value: u32_checked(cs.size, "chunkSize")?,
            });
        } else if !is_first {
            plain.push(RegWrite { byte_addr: reg_chunk_slot(s), value: slot_off });
        }
    }

    if is_last {
        plain.push(RegWrite { byte_addr: REG_OUT0, value: OUT0_VALUE });
        plain.push(RegWrite { byte_addr: REG_OUT1, value: OUT1_VALUE });
        plain.push(RegWrite {
            byte_addr: REG_OUT2,
            value: OUT2_FORM_VALUE | (tid << 16),
        });
        plain.push(RegWrite { byte_addr: REG_OUT3, value: OUT3_VALUE });
        plain.push(RegWrite { byte_addr: REG_OUT4, value: OUT4_VALUE });
        plain.push(RegWrite { byte_addr: REG_OUT5, value: OUT5_VALUE });
    }

    let w_src1_dep = SRC_DEP_CODE_DMA | (tid << 16);
    let w_res_dep = prof.res_dep_code | (tid << 16) | (u32::from(direct) << 24);
    let bar_writes = vec![
        BarRegWrite {
            base_byte_addr: REG_KERNEL_BASE_LO,
            bar_slot: BAR_SLOT_KERNEL,
            values: vec![u32_checked(kern_base_off, "kernelBaseLo")?, 0],
        },
        BarRegWrite {
            base_byte_addr: REG_SRC1_BASE_LO,
            bar_slot: BAR_SLOT_INPUT,
            values: vec![0, 0],
        },
        BarRegWrite {
            base_byte_addr: REG_RES_BASE_LO,
            bar_slot: BAR_SLOT_OUTPUT,
            values: vec![u32_checked(out_off, "resBaseLo")?, 0],
        },
        BarRegWrite {
            base_byte_addr: REG_SRC1_DEP,
            bar_slot: BAR_SLOT_CONFIG_ZERO,
            values: vec![w_src1_dep],
        },
        BarRegWrite {
            base_byte_addr: REG_RES_DEP,
            bar_slot: BAR_SLOT_CONFIG_ZERO,
            values: vec![w_res_dep],
        },
    ];

    Ok(TaskDesc {
        task_id,
        log_ne: tiling.log_ne,
        is_first,
        is_last,
        plain_writes: plain,
        bar_writes,
        kernel_relocs: vec![(0, 0)],
    })
}

#[allow(clippy::too_many_arguments)]
fn lower_linear_task_quant(
    target: AneTarget,
    sh: Conv1x1Shape,
    tiling: Tiling,
    packed: &PackedQuantKernel,
    task_id: usize,
    total_tasks: usize,
    kern_base_off: usize,
    out_off: usize,
    wait_ne5: bool,
) -> Result<TaskDesc> {
    let is_first = task_id == 0;
    let is_last = task_id + 1 == total_tasks;
    let direct = is_direct_1x1(target, sh, tiling);
    let chs = chs_bytes_1x1(sh, tiling);
    let dchs = dchs_bytes_1x1(sh, tiling);
    let src_row = src_row_stride_1x1(sh, tiling);
    let res_row = res_row_stride_1x1(sh, tiling);
    let res_base = res_base_bytes_1x1(sh, tiling);
    let row_stride = align_up(2 * sh.w, DMA_LINE_BYTES);
    let plane_stride = sh.h * row_stride;

    let prof = target.profile();
    let tid = u32_checked(task_id, "taskId")?;
    let h17_flag = u32::from(target == AneTarget::H17);
    let w_ne_cfg = (packed.fmt.w_kind & 0xf)
        | (((packed.fmt.w_width as u32) & 0xf) << 4)
        | (h17_flag << 28);
    let w_ne_op = (u32::from(packed.bias_in_kernel) << 4)
        | (u32::from(packed.per_lane_scale) << 14)
        | (1 << 20);
    let w_ne_scale = u32::from(packed.tensor_scale_fp16)
        | (u32_checked(packed.scale_pexp, "scalePexp")? << 16);
    let w_scalar_bias = u32_checked(packed.bias_shift, "biasShift")? << 16;

    let mut plain = vec![
        RegWrite { byte_addr: REG_WIN, value: u32_checked(sh.w, "Win")? },
        RegWrite { byte_addr: REG_HIN, value: u32_checked(sh.h, "Hin")? },
        RegWrite { byte_addr: REG_CIN, value: u32_checked(sh.cin, "Cin")? },
        RegWrite { byte_addr: REG_WOUT, value: u32_checked(sh.w, "Wout")? },
        RegWrite { byte_addr: REG_HOUT, value: u32_checked(sh.h, "Hout")? },
        RegWrite { byte_addr: REG_COUT, value: u32_checked(sh.cout, "Cout")? },
        RegWrite { byte_addr: REG_CONV_CFG, value: encode_conv_cfg_1x1() },
        RegWrite { byte_addr: REG_TH, value: u32_checked(tiling.tile_height, "TH")? },
        RegWrite { byte_addr: REG_NE_COMMON, value: encode_ne_common(tiling) },
        RegWrite { byte_addr: REG_NE_TILE, value: encode_ne_tile(tiling) },
        RegWrite { byte_addr: REG_TARGET_CFG, value: prof.target_cfg },
        RegWrite {
            byte_addr: REG_SRC1_CFG,
            value: encode_src1_cfg(is_first, wait_ne5),
        },
        RegWrite { byte_addr: REG_SRC1_BASE, value: 0 },
        RegWrite {
            byte_addr: REG_SRC1_CHAN_STRIDE,
            value: u32_checked(chs, "src1ChanStride")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_ROW_STRIDE,
            value: u32_checked(src_row, "src1RowStride")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_ROW_BYTES_A,
            value: u32_checked(sh.cin * chs, "src1RowBytesA")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_ROW_BYTES_B,
            value: u32_checked(sh.cin * chs, "src1RowBytesB")?,
        },
        RegWrite { byte_addr: REG_RES_CFG, value: encode_res_cfg(is_first, direct) },
        RegWrite { byte_addr: REG_RES_BASE, value: u32_checked(res_base, "resBase")? },
        RegWrite { byte_addr: REG_NE_CFG, value: w_ne_cfg },
        RegWrite { byte_addr: REG_NE_OP, value: w_ne_op },
        RegWrite { byte_addr: REG_SCALAR_BIAS, value: w_scalar_bias },
        RegWrite { byte_addr: REG_NE_SCALE, value: w_ne_scale },
        RegWrite { byte_addr: REG_SRC1_DMA_CFG, value: SRC1_DMA_CFG_VALUE },
        RegWrite {
            byte_addr: REG_SRC1_DMA_ROW_STRIDE,
            value: u32_checked(row_stride, "src1DmaRowStride")?,
        },
        RegWrite {
            byte_addr: REG_SRC1_DMA_PLANE_STRIDE,
            value: u32_checked(plane_stride, "src1DmaPlaneStride")?,
        },
        RegWrite { byte_addr: REG_SRC1_FMT, value: SRC_FMT_WORD_P1 },
        RegWrite {
            byte_addr: REG_RES_DMA_ROW_STRIDE,
            value: u32_checked(row_stride, "resDmaRowStride")?,
        },
        RegWrite {
            byte_addr: REG_RES_DMA_PLANE_STRIDE,
            value: u32_checked(plane_stride, "resDmaPlaneStride")?,
        },
        RegWrite { byte_addr: REG_RES_FMT, value: RES_FMT_WORD_P1 },
        RegWrite {
            byte_addr: REG_KERNEL_STAGE,
            value: encode_kernel_stage(is_last, u32_checked(task_id + 1, "stage")?),
        },
    ];

    if is_first {
        plain.push(RegWrite { byte_addr: REG_SRC2_CFG, value: SRC2_CFG_VALUE });
    }
    if !direct {
        let res_row_bytes = u32_checked(sh.cout * dchs, "resRowBytes")?;
        plain.push(RegWrite {
            byte_addr: REG_RES_CHAN_STRIDE,
            value: u32_checked(dchs, "resChanStride")?,
        });
        plain.push(RegWrite {
            byte_addr: REG_RES_ROW_STRIDE,
            value: u32_checked(res_row, "resRowStride")?,
        });
        plain.push(RegWrite { byte_addr: REG_RES_ROW_BYTES_A, value: res_row_bytes });
        plain.push(RegWrite { byte_addr: REG_RES_ROW_BYTES_B, value: res_row_bytes });
    }

    let slot_on = encode_chunk_slot(true, tid);
    let slot_off = encode_chunk_slot(false, tid);
    for s in 0..16 {
        if let Some(cs) = packed.slots.iter().find(|cs| cs.slot == s) {
            plain.push(RegWrite { byte_addr: reg_chunk_slot(s), value: slot_on });
            plain.push(RegWrite {
                byte_addr: reg_chunk_offset(s),
                value: u32_checked(cs.offset, "chunkOffset")?,
            });
            plain.push(RegWrite {
                byte_addr: reg_chunk_size(s),
                value: u32_checked(cs.size, "chunkSize")?,
            });
        } else if !is_first {
            plain.push(RegWrite { byte_addr: reg_chunk_slot(s), value: slot_off });
        }
    }

    if is_last {
        plain.push(RegWrite { byte_addr: REG_OUT0, value: OUT0_VALUE });
        plain.push(RegWrite { byte_addr: REG_OUT1, value: OUT1_VALUE });
        plain.push(RegWrite {
            byte_addr: REG_OUT2,
            value: OUT2_FORM_VALUE | (tid << 16),
        });
        plain.push(RegWrite { byte_addr: REG_OUT3, value: OUT3_VALUE });
        plain.push(RegWrite { byte_addr: REG_OUT4, value: OUT4_VALUE });
        plain.push(RegWrite { byte_addr: REG_OUT5, value: OUT5_VALUE });
    }

    let w_src1_dep = SRC_DEP_CODE_DMA | (tid << 16);
    let w_res_dep = prof.res_dep_code | (tid << 16) | (u32::from(direct) << 24);
    let bar_writes = vec![
        BarRegWrite {
            base_byte_addr: REG_KERNEL_BASE_LO,
            bar_slot: BAR_SLOT_KERNEL,
            values: vec![u32_checked(kern_base_off, "kernelBaseLo")?, 0],
        },
        BarRegWrite {
            base_byte_addr: REG_SRC1_BASE_LO,
            bar_slot: BAR_SLOT_INPUT,
            values: vec![0, 0],
        },
        BarRegWrite {
            base_byte_addr: REG_RES_BASE_LO,
            bar_slot: BAR_SLOT_OUTPUT,
            values: vec![u32_checked(out_off, "resBaseLo")?, 0],
        },
        BarRegWrite {
            base_byte_addr: REG_SRC1_DEP,
            bar_slot: BAR_SLOT_CONFIG_ZERO,
            values: vec![w_src1_dep],
        },
        BarRegWrite {
            base_byte_addr: REG_RES_DEP,
            bar_slot: BAR_SLOT_CONFIG_ZERO,
            values: vec![w_res_dep],
        },
    ];

    Ok(TaskDesc {
        task_id,
        log_ne: tiling.log_ne,
        is_first,
        is_last,
        plain_writes: plain,
        bar_writes,
        kernel_relocs: vec![(0, 0)],
    })
}

// ---------------------------------------------------------------------------
// Mach-O HWX container emitter
// ---------------------------------------------------------------------------

struct SurfaceSpec {
    short_name: &'static str,
    symbol_name: &'static str,
    direction: u32,
    channels: u32,
    height: u32,
    width: u32,
    row_stride: u64,
    plane_stride: u64,
    batch_stride: u64,
    section_size: u64,
    alloc_size: u64,
}

fn make_fp16_surface(
    target: AneTarget,
    short_name: &'static str,
    symbol_name: &'static str,
    direction: u32,
    channels: usize,
    height: usize,
    width: usize,
) -> Result<SurfaceSpec> {
    let row_stride = align_up(2 * width, DMA_LINE_BYTES);
    let plane_stride = height
        .checked_mul(row_stride)
        .ok_or_else(|| anyhow!("surface planeStride overflow"))?;
    let batch_stride = channels
        .checked_mul(plane_stride)
        .ok_or_else(|| anyhow!("surface batchStride overflow"))?;
    let alloc = align_up(batch_stride, PAGE_SIZE);
    ensure!(
        alloc > 0 && alloc <= MAX_SEGMENT_VM_BYTES,
        "surface '{short_name}' allocation {alloc} exceeds 256 MiB"
    );
    let sect_size =
        if target.profile().fvmlib_use_span_size { batch_stride } else { alloc };
    Ok(SurfaceSpec {
        short_name,
        symbol_name,
        direction,
        channels: u32_checked(channels, "surface channels")?,
        height: u32_checked(height, "surface height")?,
        width: u32_checked(width, "surface width")?,
        row_stride: row_stride as u64,
        plane_stride: plane_stride as u64,
        batch_stride: batch_stride as u64,
        section_size: sect_size as u64,
        alloc_size: alloc as u64,
    })
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn push_fixed_ascii(out: &mut Vec<u8>, s: &str, width: usize) -> Result<()> {
    let bytes = s.as_bytes();
    ensure!(bytes.len() < width, "string '{s}' exceeds fixed width {width}");
    out.extend_from_slice(bytes);
    out.resize(out.len() + width - bytes.len(), 0);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_segment_header(
    out: &mut Vec<u8>,
    seg_name: &str,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    prot: u32,
    nsects: u32,
    flags: u32,
) -> Result<()> {
    let cmdsize = 72u32 + nsects * 80;
    push_u32(out, LC_SEGMENT_64);
    push_u32(out, cmdsize);
    push_fixed_ascii(out, seg_name, 16)?;
    push_u64(out, vmaddr);
    push_u64(out, vmsize);
    push_u64(out, fileoff);
    push_u64(out, filesize);
    push_u32(out, prot);
    push_u32(out, prot);
    push_u32(out, nsects);
    push_u32(out, flags);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_section_header(
    out: &mut Vec<u8>,
    sect_name: &str,
    seg_name: &str,
    addr: u64,
    size: u64,
    offset: u32,
    align: u32,
    reloff: u32,
    nreloc: u32,
    flags: u32,
) -> Result<()> {
    push_fixed_ascii(out, sect_name, 16)?;
    push_fixed_ascii(out, seg_name, 16)?;
    push_u64(out, addr);
    push_u64(out, size);
    push_u32(out, offset);
    push_u32(out, align);
    push_u32(out, reloff);
    push_u32(out, nreloc);
    push_u32(out, flags);
    out.resize(out.len() + 12, 0);
    Ok(())
}

fn build_buffer_ref(addr: u64, short_name: &str) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(32);
    push_u32(&mut buf, LC_BUF_REF);
    push_u32(&mut buf, 32);
    push_u64(&mut buf, 0x18);
    push_u64(&mut buf, addr);
    push_fixed_ascii(&mut buf, short_name, 8)?;
    Ok(buf)
}

fn build_tensor_descriptor(s: &SurfaceSpec) -> Result<Vec<u8>> {
    let sym = s.symbol_name.as_bytes();
    let short = s.short_name.as_bytes();
    ensure!(!sym.is_empty() && sym.len() <= 255, "invalid symbol_name len");
    ensure!(!short.is_empty() && short.len() <= 7, "invalid short_name len");
    let short_off = 0xd3d + sym.len() + 1;
    let cmdsize = align_up(short_off + short.len() + 1, 8).max(0xd48);
    ensure!(cmdsize <= 0x4000, "tensor descriptor cmdsize exceeds 16 KiB");

    let mut buf = vec![0u8; cmdsize];
    put_u32(&mut buf, 0x00, LC_DESCRIPTOR);
    put_u32(&mut buf, 0x04, cmdsize as u32);
    put_u32(&mut buf, 0x08, DESC_SUBTYPE_TENSOR);
    put_u32(&mut buf, 0x0c, 0x34a);
    put_u32(&mut buf, 0x10, 3);
    put_u32(&mut buf, 0x14, s.direction);
    put_u32(&mut buf, 0x18, 0xd38);
    put_u32(&mut buf, 0x20, 0xd3d);
    put_u32(&mut buf, 0x24, 5); // fp16
    put_u32(&mut buf, 0x28, 1); // N = 1
    put_u32(&mut buf, 0x2c, s.channels);
    put_u32(&mut buf, 0x30, s.height);
    put_u32(&mut buf, 0x34, s.width);
    put_u32(&mut buf, 0x38, 1);
    put_u64(&mut buf, 0x50, s.batch_stride);
    put_u64(&mut buf, 0x58, s.plane_stride);
    put_u64(&mut buf, 0x60, s.row_stride);
    put_u64(&mut buf, 0x68, 2); // element size = 2 bytes (fp16)
    put_u64(&mut buf, 0x70, s.batch_stride);
    put_u32(&mut buf, 0x78, 1);
    put_u32(&mut buf, 0x7c, short_off as u32);
    put_u64(&mut buf, 0x80, s.batch_stride);
    buf[0xd38..0xd3c].copy_from_slice(b"main");
    buf[0xd3d..0xd3d + sym.len()].copy_from_slice(sym);
    buf[short_off..short_off + short.len()].copy_from_slice(short);
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
fn build_program_descriptor(
    text_addr: u64,
    const_addr: u64,
    surface_addrs: &[u64; 2],
    kernel_addr: u64,
    text_words: u32,
    task_count: u32,
    record_count: u32,
    work_hint: u32,
) -> Vec<u8> {
    let mut buf = vec![0u8; PROG_DESC_LINEAR_SIZE];
    put_u32(&mut buf, 0x00, LC_DESCRIPTOR);
    put_u32(&mut buf, 0x04, PROG_DESC_LINEAR_SIZE as u32);
    put_u32(&mut buf, 0x08, DESC_SUBTYPE_PROGRAM);
    put_u32(&mut buf, 0x0c, 0x222);
    put_u64(&mut buf, 0x10, text_addr);
    put_u64(&mut buf, 0x20, const_addr);

    // BAR slots 6, 7, 8 at +0x70, +0x80, +0x90
    put_u64(&mut buf, BAR_TABLE_OFFSET_SLOT6, surface_addrs[0]);
    put_u64(&mut buf, BAR_TABLE_OFFSET_SLOT6 + 16, surface_addrs[1]);
    put_u64(&mut buf, BAR_TABLE_OFFSET_SLOT6 + 32, kernel_addr);

    put_u64(&mut buf, 0x810, text_addr);
    put_u32(&mut buf, 0x820, 4);
    put_u32(&mut buf, 0x824, text_words);
    put_u32(&mut buf, 0x830, task_count);
    put_u32(&mut buf, 0x838, u32::MAX);
    put_u32(&mut buf, 0x83c, u32::MAX);
    put_u32(&mut buf, 0x844, 0xffff);
    put_u32(&mut buf, 0x848, 0x898);
    put_u32(&mut buf, 0x860, record_count);
    put_u32(&mut buf, 0x868, 4); // trailer_bar
    put_u32(&mut buf, 0x870, 2); // trailer record count (perf + work_hint)
    put_u32(&mut buf, 0x878, 7);
    put_u32(&mut buf, 0x87c, 8);
    put_u32(&mut buf, 0x880, 0x461c_4000); // 10000.0f
    put_u32(&mut buf, 0x888, 9);
    put_u32(&mut buf, 0x88c, 8);
    put_u32(&mut buf, 0x890, work_hint);
    buf[0x898..0x89c].copy_from_slice(b"main");
    buf
}

fn build_ident_command(ident: &str) -> Result<Vec<u8>> {
    let bytes = ident.as_bytes();
    let cmdsize = align_up(8 + bytes.len() + 1, 8);
    ensure!(cmdsize > 8 && cmdsize <= 4096, "invalid LC_IDENT size");
    let mut buf = vec![0u8; cmdsize];
    put_u32(&mut buf, 0, LC_IDENT);
    put_u32(&mut buf, 4, cmdsize as u32);
    buf[8..8 + bytes.len()].copy_from_slice(bytes);
    Ok(buf)
}

fn emit_hwx(
    target: AneTarget,
    surfaces: &[SurfaceSpec; 2],
    kernel_bytes: &[u8],
    tasks: &[TaskDesc],
) -> Result<Vec<u8>> {
    ensure!(
        !kernel_bytes.is_empty() && kernel_bytes.len() <= MAX_SEGMENT_VM_BYTES,
        "kernel size {} outside 1..=256 MiB",
        kernel_bytes.len()
    );
    let enc_text = encode_tasks(target, tasks)?;

    // VM layout: __PAGEZERO (0..0x4000), __TEXT, __KERN_0, __FVMLIB x, __FVMLIB y.
    let mut vm_cursor = PAGE_SIZE as u64;
    let text_vm_addr = vm_cursor;
    let const_rel_off = align_up(enc_text.bytes.len(), DMA_LINE_BYTES);
    let text_file_size = const_rel_off + TEXT_CONST_BYTES;
    let text_vm_size = align_up(text_file_size, PAGE_SIZE);
    ensure!(text_vm_size <= MAX_SEGMENT_VM_BYTES, "__TEXT vmsize exceeds 256 MiB");
    let const_vm_addr = text_vm_addr + const_rel_off as u64;
    vm_cursor += text_vm_size as u64;

    let kern_vm_addr = vm_cursor;
    let kern_ordinal = 3u32; // sections: 1=__text, 2=__const, 3=__kern_0
    let kern_vm_size = align_up(kernel_bytes.len(), PAGE_SIZE);
    ensure!(kern_vm_size <= MAX_SEGMENT_VM_BYTES, "__KERN_0 vmsize exceeds 256 MiB");
    vm_cursor += kern_vm_size as u64;

    let in_vm_addr = vm_cursor;
    vm_cursor += surfaces[0].alloc_size;
    let out_vm_addr = vm_cursor;
    let surf_vm_addrs = [in_vm_addr, out_vm_addr];
    let surf_ordinals = [4u8, 5u8];

    let total_surf_vm = (surfaces[0].alloc_size + surfaces[1].alloc_size) as usize;
    let non_guard_vm = text_vm_size + kern_vm_size + total_surf_vm;
    ensure!(
        non_guard_vm <= MAX_NON_GUARD_VM_BYTES,
        "total non-guard VM size {non_guard_vm} exceeds 512 MiB"
    );

    let work_hint = total_surf_vm.min(u32::MAX as usize) as u32;
    let prog_desc = build_program_descriptor(
        text_vm_addr,
        const_vm_addr,
        &surf_vm_addrs,
        kern_vm_addr,
        (enc_text.bytes.len() / 4) as u32,
        enc_text.task_count,
        enc_text.record_count,
        work_hint,
    );
    let buf_refs = [
        build_buffer_ref(surf_vm_addrs[0], surfaces[0].short_name)?,
        build_buffer_ref(surf_vm_addrs[1], surfaces[1].short_name)?,
    ];
    let tensor_descs = [
        build_tensor_descriptor(&surfaces[0])?,
        build_tensor_descriptor(&surfaces[1])?,
    ];
    let ident_cmd = build_ident_command("lily")?;

    // 5 segments: __PAGEZERO (0 sects), __TEXT (2), __KERN_0 (1), __FVMLIB x (1), __FVMLIB y (1)
    let seg_cmd_bytes = 72 + (72 + 2 * 80) + (72 + 80) + 2 * (72 + 80);
    let symtab_cmd_bytes = 24;
    let sizeofcmds = seg_cmd_bytes
        + symtab_cmd_bytes
        + buf_refs[0].len()
        + buf_refs[1].len()
        + tensor_descs[0].len()
        + tensor_descs[1].len()
        + prog_desc.len()
        + ident_cmd.len();
    let ncmds: u32 = 5 + 1 + 2 + 2 + 1 + 1;

    let header_end = 32 + sizeofcmds;
    let text_file_off = align_up(header_end, PAGE_SIZE);
    let text_file_end = text_file_off + text_file_size;
    let kern_file_off = align_up(text_file_end, PAGE_SIZE);
    let after_kern = kern_file_off + kernel_bytes.len();
    let rel_base = align_up(after_kern, 8);
    let reloff = if enc_text.reloc_offsets.is_empty() { 0 } else { rel_base };
    let after_rel = rel_base + enc_text.reloc_offsets.len() * 8;

    let mut strtab = vec![0u8];
    let mut sym_entries = Vec::with_capacity(2 * 16);
    for i in 0..2 {
        let strx = u32_checked(strtab.len(), "strx")?;
        strtab.extend_from_slice(surfaces[i].short_name.as_bytes());
        strtab.push(0);
        push_u32(&mut sym_entries, strx);
        sym_entries.push(0x0f);
        sym_entries.push(surf_ordinals[i]);
        sym_entries.extend_from_slice(&0u16.to_le_bytes());
        push_u64(&mut sym_entries, surf_vm_addrs[i]);
    }
    let symoff = after_rel;
    let stroff = symoff + sym_entries.len();
    let total_file_size = stroff + strtab.len();
    ensure!(
        total_file_size <= MAX_HWX_BYTES,
        "emitted HWX size {total_file_size} exceeds maximum {MAX_HWX_BYTES}"
    );

    let mut out = Vec::with_capacity(total_file_size);
    push_u32(&mut out, HWX_MAGIC);
    push_u32(&mut out, HWX_CPU_TYPE);
    push_u32(&mut out, target.cpu_subtype());
    push_u32(&mut out, HWX_FILE_TYPE);
    push_u32(&mut out, ncmds);
    push_u32(&mut out, u32_checked(sizeofcmds, "sizeofcmds")?);
    push_u32(&mut out, HWX_HEADER_FLAGS);
    push_u32(&mut out, 0);

    // 1. __PAGEZERO
    push_segment_header(&mut out, "__PAGEZERO", 0, PAGE_SIZE as u64, 0, 0, 0, 0, 4)?;

    // 2. __TEXT
    let text_sect_flags = if enc_text.reloc_offsets.is_empty() { 0x28 } else { 0x128 };
    push_segment_header(
        &mut out,
        "__TEXT",
        text_vm_addr,
        text_vm_size as u64,
        text_file_off as u64,
        text_file_size as u64,
        5,
        2,
        0,
    )?;
    push_section_header(
        &mut out,
        "__text",
        "__TEXT",
        text_vm_addr,
        enc_text.bytes.len() as u64,
        u32_checked(text_file_off, "text_file_off")?,
        4,
        u32_checked(reloff, "reloff")?,
        u32_checked(enc_text.reloc_offsets.len(), "nreloc")?,
        text_sect_flags,
    )?;
    push_section_header(
        &mut out,
        "__const",
        "__TEXT",
        const_vm_addr,
        TEXT_CONST_BYTES as u64,
        u32_checked(text_file_off + const_rel_off, "const_file_off")?,
        6,
        0,
        0,
        0x26,
    )?;

    // 3. __KERN_0
    push_segment_header(
        &mut out,
        "__KERN_0",
        kern_vm_addr,
        kern_vm_size as u64,
        kern_file_off as u64,
        kernel_bytes.len() as u64,
        1,
        1,
        4,
    )?;
    push_section_header(
        &mut out,
        "__kern_0",
        "__KERN_0",
        kern_vm_addr,
        kernel_bytes.len() as u64,
        u32_checked(kern_file_off, "kern_file_off")?,
        6,
        0,
        0,
        0x26,
    )?;

    // 4. __FVMLIB surfaces
    for i in 0..2 {
        let s = &surfaces[i];
        let (sect_name, sect_flags) =
            if s.direction == 1 { ("__const", 0x21) } else { ("__data", 0x23) };
        push_segment_header(
            &mut out,
            "__FVMLIB",
            surf_vm_addrs[i],
            s.alloc_size,
            0,
            0,
            s.direction,
            1,
            6,
        )?;
        push_section_header(
            &mut out,
            sect_name,
            "__FVMLIB",
            surf_vm_addrs[i],
            s.section_size,
            0,
            14,
            0,
            0,
            sect_flags,
        )?;
    }

    // 5. LC_SYMTAB
    push_u32(&mut out, LC_SYMTAB);
    push_u32(&mut out, 24);
    push_u32(&mut out, u32_checked(symoff, "symoff")?);
    push_u32(&mut out, 2);
    push_u32(&mut out, u32_checked(stroff, "stroff")?);
    push_u32(&mut out, u32_checked(strtab.len(), "strsize")?);

    // 6. Buffer refs, tensor descriptors, program descriptor, ident
    for br in &buf_refs {
        out.extend_from_slice(br);
    }
    for td in &tensor_descs {
        out.extend_from_slice(td);
    }
    out.extend_from_slice(&prog_desc);
    out.extend_from_slice(&ident_cmd);
    ensure!(out.len() == header_end, "internal HWX header length mismatch");

    // File payloads
    out.resize(text_file_off, 0);
    out.extend_from_slice(&enc_text.bytes);
    out.resize(text_file_off + text_file_size, 0);

    out.resize(kern_file_off, 0);
    out.extend_from_slice(kernel_bytes);

    if !enc_text.reloc_offsets.is_empty() {
        out.resize(reloff, 0);
        let reloc_info = (7u32 << 24) | (kern_ordinal & 0x00ff_ffff);
        for &patch in &enc_text.reloc_offsets {
            push_u32(&mut out, patch);
            push_u32(&mut out, reloc_info);
        }
    }

    out.resize(symoff, 0);
    out.extend_from_slice(&sym_entries);
    out.extend_from_slice(&strtab);
    ensure!(out.len() == total_file_size, "internal HWX file length mismatch");

    Ok(out)
}

// ---------------------------------------------------------------------------
// Public entry points: FP16, INT8, and INT4 dense linear compilers
// ---------------------------------------------------------------------------

/// Compiles a dense FP16 linear projection `Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])`
/// into an H16 or H17 `.hwx` container.
///
/// `weights_f16` holds `N * K` IEEE-754 FP16 values in `[N, K]` row-major order.
pub fn compile_linear_fp16(
    target_chip: u32,
    m: usize,
    k: usize,
    n: usize,
    weights_f16: &[u16],
    bias_f16: Option<&[u16]>,
) -> Result<CompiledLinear> {
    let target = AneTarget::from_chip_family(target_chip)?;
    let full = Conv1x1Shape { h: 1, w: m, cin: k, cout: n };
    validate_conv1x1_shape(full)?;
    let expected_w = n.checked_mul(k).ok_or_else(|| anyhow!("N*K overflow"))?;
    ensure!(
        weights_f16.len() == expected_w,
        "weights_f16 len {} != N*K ({expected_w})",
        weights_f16.len()
    );
    if let Some(b) = bias_f16 {
        ensure!(b.len() == n, "bias_f16 len {} != N ({n})", b.len());
    }

    let has_bias = bias_f16.is_some();
    let slices = choose_output_slices(target, 1, m, k, n, |dc| ChunkSizing::Fp16 {
        bias_in_kernel: has_bias && dc > 1,
    })?;

    let out_plane_stride = surface_row_stride(m);
    let mut packed_slices = Vec::with_capacity(slices.len());
    let mut task_descs = Vec::with_capacity(slices.len());
    let mut prev_res_ranges: Vec<(usize, usize)> = Vec::with_capacity(slices.len());
    let mut peak_l2 = 0usize;
    let mut all_direct = true;
    let mut total_kern_bytes = 0usize;
    let mut c0 = 0usize;

    for (i, &dc) in slices.iter().enumerate() {
        let sh_i = Conv1x1Shape { h: 1, w: m, cin: k, cout: dc };
        let w_slice = &weights_f16[c0 * k..(c0 + dc) * k];
        let b_slice = bias_f16.map(|b| &b[c0..c0 + dc]);
        let sizing = ChunkSizing::Fp16 { bias_in_kernel: has_bias && dc > 1 };
        let t_i = choose_tiling_1x1(target, sh_i, sizing)?;
        let packed_i = pack_fp16_kernel(target, sh_i, t_i, w_slice, b_slice)?;

        let kern_off = align_up(total_kern_bytes, DMA_LINE_BYTES);
        total_kern_bytes = kern_off + packed_i.bytes.len();

        let src_end = src_l2_bytes_1x1(sh_i, t_i);
        let res_lo = res_base_bytes_1x1(sh_i, t_i);
        let res_hi = res_lo + res_l2_bytes_1x1(target, sh_i, t_i);
        peak_l2 = peak_l2.max(res_hi);
        if !is_direct_1x1(target, sh_i, t_i) {
            all_direct = false;
        }
        let haz = i > 0
            && prev_res_ranges.iter().any(|&(r_lo, r_hi)| r_lo < src_end && r_hi > 0);
        prev_res_ranges.push((res_lo, res_hi));

        let out_off = c0 * out_plane_stride;
        let td = lower_linear_task_fp16(
            target,
            sh_i,
            t_i,
            &packed_i,
            i,
            slices.len(),
            kern_off,
            out_off,
            haz,
        )?;
        packed_slices.push((kern_off, packed_i.bytes));
        task_descs.push(td);
        c0 += dc;
    }

    let mut kern_buf = vec![0u8; total_kern_bytes];
    for (kern_off, bytes) in packed_slices {
        kern_buf[kern_off..kern_off + bytes.len()].copy_from_slice(&bytes);
    }

    let in_surf = make_fp16_surface(target, "x", "input_x", 1, k, 1, m)?;
    let out_surf = make_fp16_surface(target, "y", "output_y", 2, n, 1, m)?;
    let in_surface_bytes = in_surf.alloc_size as usize;
    let out_surface_bytes = out_surf.alloc_size as usize;
    let hwx = emit_hwx(target, &[in_surf, out_surf], &kern_buf, &task_descs)?;

    Ok(CompiledLinear {
        target,
        m,
        k,
        n,
        quant: LinearQuant::Fp16,
        slices,
        has_bias,
        direct: all_direct,
        l2_use_bytes: peak_l2,
        kernel_bytes: kern_buf.len(),
        in_surface_bytes,
        out_surface_bytes,
        hwx,
    })
}

/// Compiles a native signed INT8 dense linear projection with per-tensor (`scales.len() == 1`)
/// or per-channel (`scales.len() == n`) positive scales and optional FP16 bias.
pub fn compile_linear_int8(
    target_chip: u32,
    m: usize,
    k: usize,
    n: usize,
    codes: &[i8],
    scales: &[f32],
    bias_f16: Option<&[u16]>,
) -> Result<CompiledLinear> {
    compile_linear_quant(
        target_chip,
        m,
        k,
        n,
        LinearQuant::Int8,
        QuantFormatSpec::INT8,
        codes,
        scales,
        bias_f16,
    )
}

/// Compiles a native signed INT4 (`codes[i] in -8..=7`) dense linear projection with
/// per-tensor (`scales.len() == 1`) or per-channel (`scales.len() == n`) positive scales
/// and optional FP16 bias.
pub fn compile_linear_int4(
    target_chip: u32,
    m: usize,
    k: usize,
    n: usize,
    codes: &[i8],
    scales: &[f32],
    bias_f16: Option<&[u16]>,
) -> Result<CompiledLinear> {
    compile_linear_quant(
        target_chip,
        m,
        k,
        n,
        LinearQuant::Int4,
        QuantFormatSpec::INT4,
        codes,
        scales,
        bias_f16,
    )
}

#[allow(clippy::too_many_arguments)]
fn compile_linear_quant(
    target_chip: u32,
    m: usize,
    k: usize,
    n: usize,
    quant: LinearQuant,
    fmt: QuantFormatSpec,
    codes: &[i8],
    scales: &[f32],
    bias_f16: Option<&[u16]>,
) -> Result<CompiledLinear> {
    let target = AneTarget::from_chip_family(target_chip)?;
    let full = Conv1x1Shape { h: 1, w: m, cin: k, cout: n };
    validate_conv1x1_shape(full)?;
    let expected_codes = n.checked_mul(k).ok_or_else(|| anyhow!("N*K overflow"))?;
    ensure!(
        codes.len() == expected_codes,
        "quant codes len {} != N*K ({expected_codes})",
        codes.len()
    );
    ensure!(
        scales.len() == 1 || scales.len() == n,
        "quant scales len {} must be 1 or N ({n})",
        scales.len()
    );
    if let Some(b) = bias_f16 {
        ensure!(b.len() == n, "bias_f16 len {} != N ({n})", b.len());
    }

    let has_bias = bias_f16.is_some();
    let per_channel_scales = scales.len() > 1;
    let slices = choose_output_slices(target, 1, m, k, n, |dc| ChunkSizing::Quant {
        w_kind: fmt.w_kind,
        w_width: fmt.w_width,
        per_lane_scale: per_channel_scales && dc > 1,
        bias_in_kernel: has_bias,
    })?;

    let out_plane_stride = surface_row_stride(m);
    let mut packed_slices = Vec::with_capacity(slices.len());
    let mut task_descs = Vec::with_capacity(slices.len());
    let mut prev_res_ranges: Vec<(usize, usize)> = Vec::with_capacity(slices.len());
    let mut peak_l2 = 0usize;
    let mut all_direct = true;
    let mut total_kern_bytes = 0usize;
    let mut c0 = 0usize;

    for (i, &dc) in slices.iter().enumerate() {
        let sh_i = Conv1x1Shape { h: 1, w: m, cin: k, cout: dc };
        let c_slice = &codes[c0 * k..(c0 + dc) * k];
        let s_slice = if per_channel_scales { &scales[c0..c0 + dc] } else { scales };
        let b_slice = bias_f16.map(|b| &b[c0..c0 + dc]);
        let sizing = ChunkSizing::Quant {
            w_kind: fmt.w_kind,
            w_width: fmt.w_width,
            per_lane_scale: per_channel_scales && dc > 1,
            bias_in_kernel: has_bias,
        };
        let t_i = choose_tiling_1x1(target, sh_i, sizing)?;
        let packed_i =
            pack_quant_kernel(target, sh_i, t_i, fmt, c_slice, s_slice, b_slice)?;

        let kern_off = align_up(total_kern_bytes, DMA_LINE_BYTES);
        total_kern_bytes = kern_off + packed_i.bytes.len();

        let src_end = src_l2_bytes_1x1(sh_i, t_i);
        let res_lo = res_base_bytes_1x1(sh_i, t_i);
        let res_hi = res_lo + res_l2_bytes_1x1(target, sh_i, t_i);
        peak_l2 = peak_l2.max(res_hi);
        if !is_direct_1x1(target, sh_i, t_i) {
            all_direct = false;
        }
        let haz = i > 0
            && prev_res_ranges.iter().any(|&(r_lo, r_hi)| r_lo < src_end && r_hi > 0);
        prev_res_ranges.push((res_lo, res_hi));

        let out_off = c0 * out_plane_stride;
        let td = lower_linear_task_quant(
            target,
            sh_i,
            t_i,
            &packed_i,
            i,
            slices.len(),
            kern_off,
            out_off,
            haz,
        )?;
        packed_slices.push((kern_off, packed_i.bytes));
        task_descs.push(td);
        c0 += dc;
    }

    let mut kern_buf = vec![0u8; total_kern_bytes];
    for (kern_off, bytes) in packed_slices {
        kern_buf[kern_off..kern_off + bytes.len()].copy_from_slice(&bytes);
    }

    let in_surf = make_fp16_surface(target, "x", "input_x", 1, k, 1, m)?;
    let out_surf = make_fp16_surface(target, "y", "output_y", 2, n, 1, m)?;
    let in_surface_bytes = in_surf.alloc_size as usize;
    let out_surface_bytes = out_surf.alloc_size as usize;
    let hwx = emit_hwx(target, &[in_surf, out_surf], &kern_buf, &task_descs)?;

    Ok(CompiledLinear {
        target,
        m,
        k,
        n,
        quant,
        slices,
        has_bias,
        direct: all_direct,
        l2_use_bytes: peak_l2,
        kernel_bytes: kern_buf.len(),
        in_surface_bytes,
        out_surface_bytes,
        hwx,
    })
}

#[cfg(test)]
#[path = "../tests/unit/ane_hwx.rs"]
mod tests;
