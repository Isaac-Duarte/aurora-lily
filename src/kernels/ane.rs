//! Zero-copy Borealis <-> ANE surface layout conversion and activation kernels
//! (`vulkan/ane_interop.comp`).

use anyhow::{Result, ensure};

use crate::kernels::u32_bytes;
use crate::metal::{ComputePass, GpuBuffer, Grid, MetalContext, MslVersion};
use crate::tensor::{DType, Tensor};

/// GLSL only (`src/kernels/vulkan/ane_interop.comp`).
const SOURCE: &str = "";

/// Packs row-major F32 `src` (`[m, channels]`) into an imported ANE FP16 surface
/// `dst` (`[1, channels, 1, chunk_m]` with `row_stride_bytes`-aligned channel rows).
pub fn pack_f32_to_f16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &Tensor,
    dst: &GpuBuffer,
    m: usize,
    channels: usize,
    row_stride_bytes: usize,
) -> Result<()> {
    ensure!(m > 0 && channels > 0, "ane_pack_f32_to_f16 empty shape [{m}, {channels}]");
    ensure!(
        src.dtype() == DType::F32,
        "ane_pack_f32_to_f16 expects F32 src, got {:?}",
        src.dtype()
    );
    ensure!(
        src.numel() >= m * channels,
        "ane_pack_f32_to_f16 src too small: {} < {}",
        src.numel(),
        m * channels
    );
    ensure!(
        row_stride_bytes.is_multiple_of(2)
            && row_stride_bytes >= 2 * m
            && dst.length() >= channels * row_stride_bytes,
        "ane_pack_f32_to_f16 dst surface too small (len {}, need {} x {})",
        dst.length(),
        channels,
        row_stride_bytes
    );
    let row_stride_u16 = row_stride_bytes / 2;
    let pipeline = ctx.pipeline("ane_pack_f32_to_f16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[src.binding(), (dst, 0)],
        &[&u32_bytes(m), &u32_bytes(channels), &u32_bytes(row_stride_u16)],
        Grid::Threadgroups {
            groups: (channels.div_ceil(16), m.div_ceil(16), 1),
            threadgroup: (16, 16, 1),
        },
    )
}

/// Computes `dst[c, r] = fp16(silu(gate[c, r]) * up[up_ch_offset + c, r])`
/// directly between imported ANE FP16 surfaces with zero transpose.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_f16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    gate: &GpuBuffer,
    gate_stride_bytes: usize,
    up: &GpuBuffer,
    up_stride_bytes: usize,
    up_ch_offset: usize,
    dst: &GpuBuffer,
    dst_stride_bytes: usize,
    m: usize,
    ff: usize,
) -> Result<()> {
    ensure!(m > 0 && ff > 0, "ane_swiglu_f16 empty shape [{m}, {ff}]");
    ensure!(
        gate_stride_bytes.is_multiple_of(2)
            && up_stride_bytes.is_multiple_of(2)
            && dst_stride_bytes.is_multiple_of(2)
            && gate_stride_bytes >= 2 * m
            && up_stride_bytes >= 2 * m
            && dst_stride_bytes >= 2 * m,
        "ane_swiglu_f16 invalid row strides"
    );
    ensure!(
        gate.length() >= ff * gate_stride_bytes
            && up.length() >= (up_ch_offset + ff) * up_stride_bytes
            && dst.length() >= ff * dst_stride_bytes,
        "ane_swiglu_f16 surface buffer too small"
    );
    let pipeline = ctx.pipeline("ane_swiglu_f16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[(gate, 0), (up, 0), (dst, 0)],
        &[
            &u32_bytes(gate_stride_bytes / 2),
            &u32_bytes(up_stride_bytes / 2),
            &u32_bytes(up_ch_offset),
            &u32_bytes(dst_stride_bytes / 2),
        ],
        Grid::Threads { grid: (m, ff, 1), threadgroup: (32, 8, 1) },
    )
}

/// Computes `dst[c, r] = fp16(gelu_erf(src[c, r]))` directly between imported
/// ANE FP16 surfaces with zero transpose.
#[allow(clippy::too_many_arguments)]
pub fn gelu_erf_f16(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &GpuBuffer,
    src_stride_bytes: usize,
    dst: &GpuBuffer,
    dst_stride_bytes: usize,
    m: usize,
    channels: usize,
) -> Result<()> {
    ensure!(m > 0 && channels > 0, "ane_gelu_erf_f16 empty shape [{m}, {channels}]");
    ensure!(
        src_stride_bytes.is_multiple_of(2)
            && dst_stride_bytes.is_multiple_of(2)
            && src_stride_bytes >= 2 * m
            && dst_stride_bytes >= 2 * m,
        "ane_gelu_erf_f16 invalid row strides"
    );
    ensure!(
        src.length() >= channels * src_stride_bytes
            && dst.length() >= channels * dst_stride_bytes,
        "ane_gelu_erf_f16 surface buffer too small"
    );
    let pipeline = ctx.pipeline("ane_gelu_erf_f16", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[(src, 0), (dst, 0)],
        &[&u32_bytes(src_stride_bytes / 2), &u32_bytes(dst_stride_bytes / 2)],
        Grid::Threads { grid: (m, channels, 1), threadgroup: (32, 8, 1) },
    )
}

/// Unpacks channels `ch_offset..ch_offset + out_channels` from an imported ANE
/// FP16 surface `src` (`[1, total_c, 1, chunk_m]`) into row-major F32 `dst`
/// (`[m, out_channels]`).
#[allow(clippy::too_many_arguments)]
pub fn unpack_f16_to_f32(
    ctx: &MetalContext,
    pass: &ComputePass<'_>,
    src: &GpuBuffer,
    src_stride_bytes: usize,
    ch_offset: usize,
    dst: &Tensor,
    m: usize,
    out_channels: usize,
) -> Result<()> {
    ensure!(
        m > 0 && out_channels > 0,
        "ane_unpack_f16_to_f32 empty shape [{m}, {out_channels}]"
    );
    ensure!(
        dst.dtype() == DType::F32,
        "ane_unpack_f16_to_f32 expects F32 dst, got {:?}",
        dst.dtype()
    );
    ensure!(
        dst.numel() >= m * out_channels,
        "ane_unpack_f16_to_f32 dst too small: {} < {}",
        dst.numel(),
        m * out_channels
    );
    ensure!(
        src_stride_bytes.is_multiple_of(2)
            && src_stride_bytes >= 2 * m
            && src.length() >= (ch_offset + out_channels) * src_stride_bytes,
        "ane_unpack_f16_to_f32 src surface too small (len {}, need {} x {})",
        src.length(),
        ch_offset + out_channels,
        src_stride_bytes
    );
    let src_stride_u16 = src_stride_bytes / 2;
    let pipeline = ctx.pipeline("ane_unpack_f16_to_f32", SOURCE, MslVersion::V3_1)?;
    pass.dispatch_at(
        &pipeline,
        &[(src, 0), dst.binding()],
        &[
            &u32_bytes(m),
            &u32_bytes(out_channels),
            &u32_bytes(src_stride_u16),
            &u32_bytes(ch_offset),
        ],
        Grid::Threadgroups {
            groups: (m.div_ceil(16), out_channels.div_ceil(16), 1),
            threadgroup: (16, 16, 1),
        },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/kernels/ane.rs"]
mod tests;
