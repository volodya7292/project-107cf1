// A layer of clouds high above the world, moved by the wind. The sky shows it, and it shadows the
// direct light on the terrain. Needs `common.glsl`.

/// Size of the largest cloud features, in blocks. CLOUD_PERIOD is a multiple of it.
#define CLOUD_CELL 512.0
#define CLOUD_OCTAVES 5
/// How much light the thickest clouds let through.
#define CLOUD_MIN_TRANSMITTANCE 0.06

/// Position in the world of `relPos` (relative to the origin of the rendered coordinates). X and Z
/// wrap around at CLOUD_PERIOD and Y is relative to the origin's block, so they stay precise anywhere
/// in the world. The clouds are at `originOffset.w` in Y.
vec3 cloudWorldPos(vec3 relPos, ivec4 originBlock, vec4 originOffset) {
    ivec2 wrapped = originBlock.xz & (CLOUD_PERIOD - 1);
    return vec3(float(wrapped.x), 0.0, float(wrapped.y)) + (originOffset.xyz + relPos);
}

float cloudHash(ivec2 cell, int period) {
    uvec2 c = uvec2(cell & (period - 1));
    uint h = c.x * 0x8da6b343u ^ c.y * 0xd8163841u;
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    h ^= h >> 15;
    return float(h & 0xffffu) / 65535.0;
}

/// Smooth value noise in 0..1 that repeats every `period` cells.
float cloudNoise(vec2 p, int period) {
    ivec2 i = ivec2(floor(p));
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = cloudHash(i, period);
    float b = cloudHash(i + ivec2(1, 0), period);
    float c = cloudHash(i + ivec2(0, 1), period);
    float d = cloudHash(i + ivec2(1, 1), period);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

/// How dense the clouds are above `worldXZ` (from `cloudWorldPos`), 0..1. `octaves` of detail:
/// fewer where the clouds are far away and small on screen.
float cloudDensity(vec2 worldXZ, vec4 clouds, int octaves) {
    float cover = clouds.x;
    if (cover <= 0.001) {
        return 0.0;
    }
    vec2 p = (worldXZ + clouds.zw) / CLOUD_CELL;
    int period = int(CLOUD_PERIOD / CLOUD_CELL);
    float sum = 0.0;
    float amplitude = 0.5;
    float total = 0.0;
    for (int o = 0; o < CLOUD_OCTAVES; o++) {
        if (o >= octaves) {
            break;
        }
        sum += cloudNoise(p, period) * amplitude;
        total += amplitude;
        // Shifted per octave, so the cells of the octaves do not line up. Scaled by whole numbers
        // only: the pattern still repeats every CLOUD_PERIOD blocks.
        p = p * 2.0 + vec2(17.31, 9.17);
        period *= 2;
        amplitude *= 0.5;
    }
    // The missing octaves are their mean
    const float FULL = 1.0 - exp2(-float(CLOUD_OCTAVES));
    float n = (sum + (FULL - total) * 0.5) / FULL;
    // More cover lowers the threshold the noise has to pass: about `cover` of the sky gets clouds,
    // and near full cover they close to a deck
    float threshold = 0.66 - 0.36 * cover - 0.5 * smoothstep(0.85, 1.0, cover);
    return smoothstep(threshold, threshold + 0.22, n);
}

/// How much of the direct light reaching `relPos` from `toLight` the clouds let through.
float cloudShadow(vec3 relPos, vec3 toLight, ivec4 originBlock, vec4 originOffset, vec4 clouds) {
    if (clouds.x <= 0.001) {
        return 1.0;
    }
    vec3 p = cloudWorldPos(relPos, originBlock, originOffset);
    float t = max(originOffset.w - p.y, 0.0) / max(toLight.y, 0.05);
    float density = cloudDensity(p.xz + toLight.xz * t, clouds, 3);
    return mix(1.0, CLOUD_MIN_TRANSMITTANCE, density);
}
