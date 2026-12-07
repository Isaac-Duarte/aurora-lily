// Conversions qsa.comp needs that common.glsl does not have. Include after
// common.glsl.
//
// `qsa_bf16_bits` and `qsa_round_bf16` stay pure integer RNE (with NaN
// quieting) so non-matrix QSA fallback kernels (`qsa_prep_q_bf16`,
// `qsa_block_keys_bf16`, M-RoPE variants) never emit OpCapability
// BFloat16TypeKHR. The Borealis-layout matrix attention helpers below use
// `bf16_native()` + `pack32()`.
uint qsa_bf16_bits(float f) {
    uint u = floatBitsToUint(f);
    uint r = u + 0x7FFFu + ((u >> 16) & 1u);
    // The carry could run through the sign of an all-ones NaN.
    return (u & 0x7FFFFFFFu) > 0x7F800000u ? u | 0x00400000u : r;
}
bfloat16_t qsa_bf16(float f) { return bf16_native(f); }
bf16vec4 qsa_bf16(vec4 f) { return bf16_native(f); }
// Four bfloats as the two words they are in memory (a `bf16vec4` through a
// 2-byte aligned reference is four 16-bit accesses).
uvec2 qsa_bf16_words(vec4 f) {
    bf16vec4 h = bf16_native(f);
    return uvec2(pack32(bfloat16BitsToUintEXT(h.xy)), pack32(bfloat16BitsToUintEXT(h.zw)));
}
bf16vec4 qsa_bf16_of_words(uvec2 w) {
    return uintBitsToBFloat16EXT(u16vec4(unpack16(w.x), unpack16(w.y)));
}
// float(bfloat(f)): f at bfloat precision (integer-only, no BFloat16TypeKHR).
float qsa_round_bf16(float f) {
    return uintBitsToFloat(qsa_bf16_bits(f) & 0xFFFF0000u);
}
bf16vec4 qsa_bf16_finite(vec4 f) { return bf16_native(f); }
