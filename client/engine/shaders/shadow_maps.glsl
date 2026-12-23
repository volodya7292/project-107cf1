// Lookups in the shadow maps. Needs `info` and `shadowMaps`.

/// Part of a cascade, from its border inwards (in uv), over which the next cascade fades in
#define SHADOW_CASCADE_BLEND 0.08

/// How much of the direct light (`info.light_dir`) reaches `pos`: 0 in shadow, 1 lit, between at the
/// edges. `normal` faces the light: the lookups move off the surface, so it does not shadow itself. It is
/// zero for a point that is not on a surface.
float directLightVisibility(vec3 pos, vec3 normal) {
    // Each cascade fades into the next one at its border, the last one into full light
    float visibility = 0.0;
    float remaining = 1.0;
    for (int i = 0; i < SHADOW_CASCADES && remaining > 0.0; i++) {
        float texel = info.shadow_texel_sizes[i];
        vec3 p = pos + normal * (1.5 * texel) + info.light_dir.xyz * texel;
        mat4 toShadow = info.shadow_cascades[i];
        vec4 clip = toShadow * vec4(p, 1.0);
        // The viewport flips y
        vec2 uv = vec2(clip.x, -clip.y) * 0.5 + 0.5;
        vec2 border = min(uv, 1.0 - uv);
        float inside = min(border.x, border.y);
        if (inside <= 0.01 || clip.z <= 0.0) {
            continue;
        }

        // Part of the four texels around the point that lets the light through. Gathered as (0, 1),
        // (1, 1), (1, 0), (0, 0); reversed depth: larger is nearer to the light
        vec4 lit = step(textureGather(shadowMaps[i], uv, 0), vec4(clip.z));
        vec2 s = fract(uv * vec2(textureSize(shadowMaps[i], 0)) - 0.5);
        float weight = smoothstep(0.01, SHADOW_CASCADE_BLEND, inside);
        visibility += remaining * weight * mix(mix(lit.w, lit.z, s.x), mix(lit.x, lit.y, s.x), s.y);
        remaining *= 1.0 - weight;
    }
    // Outside of all cascades
    return visibility + remaining;
}
