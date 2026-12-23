// Wind that moves leaves and plants. Gusts travel over the land as waves, so whatever stands close
// together leans together, each a moment after its neighbour upwind. Depends only on world position
// and time.
//
// Positions wrap around at 1024 blocks, so every wave repeats a whole number of times in them.
const float WIND_WAVE = 6.28318531 / 1024.0;

// Direction the wind blows to (X, Z)
const vec2 WIND_DIR = vec2(0.8, 0.6);

// Waves of the gusts: repeats per 1024 blocks along X and Z, radians per second, share of the lean.
// All move about 5 blocks per second.
const vec4 WIND_GUST = vec4(9.0, 7.0, 0.35, 0.0); // ~90 blocks long: how strong the others are here
const vec4 WIND_WAVES[3] = vec4[3](
    vec4(29.0, 22.0, 1.12, 0.34), // ~28 blocks
    vec4(70.0, 37.0, 2.35, 0.20), // ~13 blocks
    vec4(170.0, 235.0, 4.10, 0.07) // ~3.5 blocks: neighbours are not quite in step
);

// How far plants lean at a height of one block, and leaves, in blocks
const float PLANT_LEAN = 0.10;
const float LEAF_LEAN = 0.05;

float windWave(vec2 p, vec4 wave, float time) {
    return sin(dot(p, wave.xy) * WIND_WAVE - wave.z * time);
}

// How far things lean downwind at `p` (X and Z), about -0.2..1: always a little, more in gusts.
float windLean(vec2 p, float time) {
    float gust = 0.7 + 0.3 * windWave(p, WIND_GUST, time);
    float lean = 0.39;
    for (int i = 0; i < 3; i++) {
        lean += WIND_WAVES[i].w * windWave(p, WIND_WAVES[i], time);
    }
    return lean * gust;
}

// Offset of a plant's vertex `height` blocks above its root. The root stays, the tips lean most.
vec3 plantSway(vec3 p, float height, float time) {
    float lean = windLean(p.xz, time) * PLANT_LEAN * height * sqrt(height);
    // Bent, not stretched: the tip comes down a little
    float sink = 0.5 * lean * lean / max(height, 0.1);
    return vec3(WIND_DIR.x * lean, -sink, WIND_DIR.y * lean);
}

// Offset of a leaf's vertex: the lean of the plants around it plus a quick flutter that differs per
// vertex, so loose quads bend instead of sliding. At most 0.1 blocks.
vec3 leafSway(vec3 p, float time) {
    float lean = windLean(p.xz, time);
    vec3 flutter = vec3(
        sin(1.9 * time + dot(p.zy, vec2(212.0, 114.0)) * WIND_WAVE),
        sin(2.3 * time + dot(p.xz, vec2(179.0, 147.0)) * WIND_WAVE),
        sin(1.6 * time + dot(p.xy, vec2(244.0, 98.0)) * WIND_WAVE)
    );
    return vec3(WIND_DIR.x, 0.0, WIND_DIR.y) * (lean * LEAF_LEAN)
        + flutter * vec3(0.03, 0.015, 0.03) * (0.4 + 0.6 * clamp(lean, 0.0, 1.0));
}
