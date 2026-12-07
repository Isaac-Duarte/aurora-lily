// Conversions qsa.comp needs that common.glsl does not have. Include after
// common.glsl. Native bfloat16_t(f) rounds to nearest even on Borealis.
bfloat16_t qsa_bf16(float f) { return bfloat16_t(f); }
bf16vec4 qsa_bf16(vec4 f) { return bf16vec4(f); }
// Four bfloats as the two words they are in memory (a `bf16vec4` through a
// 2-byte aligned reference is four 16-bit accesses).
uvec2 qsa_bf16_words(vec4 f) {
    bf16vec4 h = bf16vec4(f);
    return uvec2(pack32(bfloat16BitsToUintEXT(h.xy)), pack32(bfloat16BitsToUintEXT(h.zw)));
}
bf16vec4 qsa_bf16_of_words(uvec2 w) {
    return uintBitsToBFloat16EXT(u16vec4(unpack16(w.x), unpack16(w.y)));
}
// float(bfloat(f)): f at bfloat precision.
float qsa_round_bf16(float f) { return float(bfloat16_t(f)); }
bf16vec4 qsa_bf16_finite(vec4 f) { return bf16vec4(f); }
