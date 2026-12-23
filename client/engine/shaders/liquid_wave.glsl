// Waves of liquid surfaces, shared by the vertex stage (gentle swell) and the pixel stage
// (organic, direction-free ripples without diagonal striping or grid moire).
// Depends only on world position and time, so neighbouring blocks and clusters line up.

#include "noise.glsl"

// How much slower light is in liquids than in air.
#define LIQUID_REFRACTION 1.33

// Position on the liquid's surface that the waves are made for. `p` is relative to the rendered
// origin; blocks begin at whole numbers.
vec2 liquidWavePos(vec3 p, ivec4 originBlock, vec4 originOffset) {
    return p.xz + originOffset.xz + vec2(originBlock.xz & 1023);
}

// Direction towards the light inside of the liquid: its surface bends the light downwards.
vec3 lightDirInLiquid(vec3 toLight) {
    return -refract(-toLight, vec3(0.0, 1.0, 0.0), 1.0 / LIQUID_REFRACTION);
}

// Long, gentle swells (direction * wave number, amplitude in blocks, angular speed).
// Wavelengths stay >= 8 blocks so 1x1 block quads never facet visibly.
const int LIQUID_GEOMETRY_WAVES = 4;
const vec4 LIQUID_WAVES[LIQUID_GEOMETRY_WAVES] = vec4[LIQUID_GEOMETRY_WAVES](
    vec4(0.48, 0.24, 0.020, 0.78),
    vec4(-0.34, 0.56, 0.016, 1.02),
    vec4(0.22, -0.44, 0.015, 0.58),
    vec4(-0.62, -0.28, 0.011, 1.24)
);

// Gentle swell height at world XZ `p` (used by vertex displacement and as the base for shading).
float liquidWaveHeight(vec2 p, float time, int count) {
    // Slow domain drift softly curves the wave fronts
    p += 0.45 * vec2(sin(0.19 * p.y + 0.30 * time), sin(0.17 * p.x - 0.26 * time));

    float height = 0.0;
    for (int i = 0; i < count; i++) {
        vec4 wave = LIQUID_WAVES[i];
        height += wave.z * sin(dot(wave.xy, p) + wave.w * time);
    }
    return height;
}

// Slope of the swell of `liquidWaveHeight` at `p`: the surface without its ripples.
vec2 liquidSwellSlope(vec2 p, float time, float dist) {
    vec2 drift = vec2(0.19 * p.y + 0.30 * time, 0.17 * p.x - 0.26 * time);
    vec2 bent = p + 0.45 * sin(drift);
    vec2 slope = vec2(0.0);
    for (int i = 0; i < LIQUID_GEOMETRY_WAVES; i++) {
        vec4 wave = LIQUID_WAVES[i];
        slope += wave.xy * (wave.z * cos(dot(wave.xy, bent) + wave.w * time));
    }
    vec2 bend = 0.45 * vec2(0.19, 0.17) * cos(drift);
    // Fade long sine swells smoothly at far grazing angles so distant water stays silky, not banded
    float weight = 1.0 - 0.82 * smoothstep(28.0, 110.0, dist);
    return weight * (slope + slope.yx * bend.yx);
}

// Distance from which on the small round ripples are gone.
#define LIQUID_FINE_RIPPLES_END 38.0

// Slope of organic ripples without a direction, from counter-drifting octaves of noise. Avoids the
// zebra stripes and the far moire of fine sine grids, with crisp, lively ripples up close.
vec2 liquidRippleSlope(vec2 p, float time, float dist) {
    float detailWeight = 1.0 - smoothstep(18.0, 82.0, dist);
    if (detailWeight <= 0.001) {
        return vec2(0.0);
    }
    // Medium swells, and ripples turned against them
    const mat2 TURN_2 = mat2(0.80, -0.60, 0.60, 0.80);
    vec2 slope = simplexPerlin2DDeriv(p * 0.34 + vec2(0.18, 0.11) * time).yz * (0.34 * 0.017);
    slope += simplexPerlin2DDeriv(TURN_2 * (p * 0.72) + vec2(-0.22, 0.17) * time).yz * TURN_2 * (0.72 * 0.0095);
    slope *= detailWeight;

    // Small round ripples close up, faded out before aliasing starts
    float fineWeight = 1.0 - smoothstep(8.0, LIQUID_FINE_RIPPLES_END, dist);
    if (fineWeight > 0.001) {
        const mat2 TURN_3 = mat2(0.45, 0.89, -0.89, 0.45);
        const mat2 TURN_4 = mat2(-0.28, 0.96, -0.96, -0.28);
        slope += simplexPerlin2DDeriv(TURN_3 * (p * 1.52) + vec2(0.29, -0.24) * time).yz * TURN_3
            * (1.52 * 0.0075 * fineWeight);
        slope += simplexPerlin2DDeriv(TURN_4 * (p * 2.7) + vec2(-0.34, -0.27) * time).yz * TURN_4
            * (2.7 * 0.0030 * fineWeight);
    }
    return slope;
}

// Slope of the surface at `p`, for its normal.
vec2 liquidWaveSlope(vec2 p, float time, float dist) {
    return liquidSwellSlope(p, time, dist) + liquidRippleSlope(p, time, dist);
}

// Tone of the small waves, as a change of brightness: dark troughs that blend into crests with a
// light top on the highest ones.
float liquidCrest(vec2 p, float time, float dist) {
    float weight = 1.0 - smoothstep(14.0, 44.0, dist);
    if (weight <= 0.0) {
        return 0.0;
    }
    // They are longer than wide, and bend with the slow drift
    float drift = simplexPerlin2D(p * 0.30 + vec2(0.06, -0.05) * time);
    float broad = simplexPerlin2D(p * vec2(0.95, 1.75) + drift * vec2(0.4, 1.0) + vec2(0.10, 0.16) * time);
    float small = simplexPerlin2D(p * vec2(2.10, 3.90) - drift * vec2(0.5, 1.3) + vec2(-0.16, 0.13) * time);
    float height = broad * 0.6 + small * 0.55;
    float tone = mix(-0.10, 0.05, smoothstep(-0.65, 0.40, height)) + 0.15 * smoothstep(0.25, 0.75, height);
    return tone * weight;
}

// Color of foam: off-white, so that it does not glare.
const vec3 LIQUID_FOAM_COLOR = vec3(0.56, 0.68, 0.68);

// How much foam lies at `p`. `shore` is 1 on the shore and 0 one block away from it. A narrow seam
// goes out and back slowly, brightest at its rim, and a broken line runs ahead of it.
float liquidFoam(vec2 p, float shore, float time, float dist) {
    if (shore <= 0.0) {
        return 0.0;
    }
    float away = 1.0 - shore;
    float shape = simplexPerlin2D(p * 0.8 + vec2(0.06, -0.05) * time);
    float detail = simplexPerlin2D(p * 2.6 - vec2(0.10, 0.08) * time);
    float reach = 0.13 + 0.05 * sin(0.7 * time + 2.5 * shape) + 0.08 * shape + 0.05 * detail;
    float inside = reach - away;
    float seam = smoothstep(0.0, 0.05, inside) * mix(0.80, 0.38, smoothstep(0.03, 0.17, inside));
    float ahead = (1.0 - smoothstep(0.01, 0.045, abs(inside + 0.17 + 0.05 * shape)))
        * smoothstep(0.0, 0.3, detail + shape * 0.5);
    return max(seam, ahead * 0.35) * (1.0 - 0.6 * smoothstep(40.0, 110.0, dist));
}
