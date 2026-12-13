// Waves of liquid surfaces, shared by the vertex stage (displacement) and the pixel stage (shading).
// Depends only on the world position and time, so neighbouring blocks and clusters line up.

// (direction * wave number, amplitude in blocks, angular speed), from long to short.
// Directions, lengths and speeds are unrelated so the pattern never visibly repeats.
const int LIQUID_WAVE_COUNT = 8;
const vec4 LIQUID_WAVES[LIQUID_WAVE_COUNT] = vec4[LIQUID_WAVE_COUNT](
    vec4(0.95, 0.45, 0.026, 1.05),
    vec4(-0.60, 1.25, 0.017, 1.55),
    vec4(0.30, -0.75, 0.022, 0.70),
    vec4(-1.35, -0.55, 0.012, 1.90),
    vec4(2.30, 1.10, 0.0060, 2.60),
    vec4(-1.70, 2.60, 0.0050, 3.10),
    vec4(3.40, -1.90, 0.0035, 3.70),
    vec4(-2.90, -3.30, 0.0030, 4.30)
);

// Liquid surfaces are one quad per block: only waves longer than about four blocks move the
// geometry. The shorter ones are added in shading.
const int LIQUID_GEOMETRY_WAVES = 4;

// Height offset of the surface at world position `p` (XZ) from the first `count` waves.
float liquidWaveHeight(vec2 p, float time, int count) {
    // Slowly drifting distortion of the domain bends the wave fronts
    p += 0.7 * vec2(sin(0.31 * p.y + 0.40 * time), sin(0.27 * p.x - 0.33 * time));

    float height = 0.0;
    for (int i = 0; i < count; i++) {
        vec4 wave = LIQUID_WAVES[i];
        // Each wave's phase is disturbed by the height so far, which breaks up regular crests
        height += wave.z * sin(dot(wave.xy, p) + wave.w * time + 6.0 * height);
    }
    return height;
}

// Slope of the full wave surface at `p`.
vec2 liquidWaveSlope(vec2 p, float time) {
    const float STEP = 0.04;
    float center = liquidWaveHeight(p, time, LIQUID_WAVE_COUNT);
    return vec2(
        liquidWaveHeight(p + vec2(STEP, 0.0), time, LIQUID_WAVE_COUNT) - center,
        liquidWaveHeight(p + vec2(0.0, STEP), time, LIQUID_WAVE_COUNT) - center
    ) / STEP;
}
