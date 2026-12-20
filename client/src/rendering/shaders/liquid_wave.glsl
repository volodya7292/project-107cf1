// Waves of liquid surfaces, shared by the vertex stage (gentle swell) and the pixel stage
// (organic, direction-free ripples without diagonal striping or grid moire).
// Depends only on world position and time, so neighbouring blocks and clusters line up.

#include "../../../engine/shaders/noise.glsl"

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

// Organic, isotropic ripple field built from three counter-drifting simplex noise octaves.
// Avoids the diagonal zebra striping and far-field moire of high-frequency sine grids while
// keeping crisp, lively micro-ripples up close.
float liquidRippleHeight(vec2 p, float time, float dist) {
    float detailWeight = 1.0 - smoothstep(18.0, 82.0, dist);
    if (detailWeight <= 0.001) {
        return 0.0;
    }
    // Octave 1: medium organic swells
    vec2 p1 = p * 0.34 + vec2(0.18 * time, 0.11 * time);
    float n1 = simplexPerlin2D(p1);
    // Octave 2: rotated counter-drifting ripples
    vec2 p2 = mat2(0.80, -0.60, 0.60, 0.80) * (p * 0.72) + vec2(-0.22 * time, 0.17 * time);
    float n2 = simplexPerlin2D(p2);
    float h = (n1 * 0.017 + n2 * 0.0095) * detailWeight;

    // Octave 3: fine close-up micro-ripples, faded out before aliasing starts
    float fineWeight = 1.0 - smoothstep(8.0, 38.0, dist);
    if (fineWeight > 0.001) {
        vec2 p3 = mat2(0.45, 0.89, -0.89, 0.45) * (p * 1.52) + vec2(0.29 * time, -0.24 * time);
        h += simplexPerlin2D(p3) * 0.0048 * fineWeight;
    }
    return h;
}

// Combined surface height for pixel shading, with distance-attenuated detail ripples.
float liquidSurfaceHeight(vec2 p, float time, float dist) {
    // Fade long sine swells smoothly at far grazing angles so distant water stays silky, not banded
    float swellWeight = 1.0 - 0.82 * smoothstep(28.0, 110.0, dist);
    return liquidWaveHeight(p, time, LIQUID_GEOMETRY_WAVES) * swellWeight
        + liquidRippleHeight(p, time, dist);
}

// Smooth surface slope at `p` for per-pixel water normals.
vec2 liquidWaveSlope(vec2 p, float time, float dist) {
    const float STEP = 0.06;
    float center = liquidSurfaceHeight(p, time, dist);
    return vec2(
        liquidSurfaceHeight(p + vec2(STEP, 0.0), time, dist) - center,
        liquidSurfaceHeight(p + vec2(0.0, STEP), time, dist) - center
    ) / STEP;
}
