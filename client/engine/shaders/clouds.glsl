// Clouds high above the world, moved by the wind: puffy cumulus clouds, and a flat deck that closes
// the sky when it is overcast. The sky shows them, and they shadow the direct light on the terrain.
// Needs `common.glsl`.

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

/// Two layers of cumulus clouds, each with at most one cloud per cell, which stays inside its cell:
/// few big ones in wide cells, and many small ones. Horizontal cell sizes in blocks; CLOUD_PERIOD is
/// a multiple of them.
#define CUMULUS_LAYERS 2
const float CUMULUS_CELLS[CUMULUS_LAYERS] = float[](512.0, 128.0);
/// Highest top of the clouds of each layer above the cloud base, in blocks
const float CUMULUS_MAX_TOPS[CUMULUS_LAYERS] = float[](140.0, 45.0);
/// Height of the clouds relative to their puffs' layout: they are squashed to be wider than high
#define CUMULUS_FLATNESS 0.5
/// Big puffs of a cumulus cloud
#define CUMULUS_PUFFS 7
/// Small puffs on each big one, for the lumpy surface
#define CUMULUS_SUBPUFFS 3
/// Height of the flat deck above the cloud base: the bases of the cumulus clouds hang below it
#define CLOUD_DECK_HEIGHT 15.0

/// A cumulus cloud: a smooth union of spheres with a flat base. Its spheres are in `cumulusSpheres`.
struct Cumulus {
    vec3 boxMin;
    vec3 boxMax;
    vec2 center;
    float radius;
    float base;
    /// How high the top puffs reach
    float tower;
    /// How much the cloud is stretched along its long axis
    float stretch;
    uint seed;
};

/// The spheres (center, radius) of the cumulus cloud at hand: its big puffs, then its small ones.
/// Global, so that the functions do not copy them with each call.
vec4 cumulusSpheres[CUMULUS_PUFFS * (1 + CUMULUS_SUBPUFFS)];

uvec4 cloudHash4(uvec4 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    v ^= v >> 16u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    return v;
}

/// Four random numbers in 0..1 for `seed`, different for each `salt`.
vec4 cloudRandom(uvec2 seed, uint salt) {
    return vec4(cloudHash4(uvec4(seed, salt, seed.x ^ (seed.y << 11u))) >> 8u) / 16777215.0;
}

/// Part of the clouds the flat deck covers: it closes in when the sky is almost overcast.
float cloudDeck(vec4 clouds) {
    return smoothstep(0.55, 0.95, clouds.x);
}

/// Where the clouds gather, 0..1 at `xz` (in the wind-moved space): fields of clouds with open sky
/// between them. The more cover, the more of the sky the fields take.
float cloudFields(vec2 xz, vec4 clouds) {
    float n = 0.65 * cloudNoise(xz / 2048.0, int(CLOUD_PERIOD / 2048.0))
        + 0.35 * cloudNoise(xz / 1024.0 + 37.0, int(CLOUD_PERIOD / 1024.0));
    // The noise has a spread of about 0.15 around 0.5: this threshold leaves about `fields` of it above
    float fields = min(clouds.x * 0.9 + 0.05, 1.0);
    float threshold = 0.72 - 0.42 * fields;
    return smoothstep(threshold - 0.06, threshold + 0.1, n);
}

/// The cumulus cloud of `cell` of `layer` (in cells of the layer, in the wind-moved space), if it
/// has one: its size and box. `cumulusPuffs` adds its shape. `base` is the height of the cloud bases.
bool cumulusOfCell(int layer, ivec2 cell, vec4 clouds, float base, out Cumulus c) {
    float cellSize = CUMULUS_CELLS[layer];
    int period = int(CLOUD_PERIOD / cellSize);
    uvec2 seed = uvec2(cell & (period - 1));
    vec4 r0 = cloudRandom(seed, uint(layer) * 8u);
    bool big = layer == 0;
    // Most cells in the fields have a small cloud, a few have a big one
    float maxChance = big ? 0.35 + 0.3 * clouds.x : 0.7;
    if (r0.x >= maxChance) {
        return false;
    }
    float field = cloudFields((vec2(cell) + 0.5) * cellSize, clouds);
    float inField = big ? smoothstep(0.3, 1.0, field) : field;
    // While the cover rises, new clouds grow out of nothing instead of appearing at once
    float grow = smoothstep(0.0, 0.15, inField * maxChance - r0.x);
    if (grow <= 0.0) {
        return false;
    }
    vec4 r1 = cloudRandom(seed, uint(layer) * 8u + 1u);

    // Mostly small clouds; bigger ones inside the fields than at their edges
    float R = big ? mix(50.0, 90.0, r0.y) : mix(12.0, 24.0, r0.y * r0.y);
    R *= mix(0.4, 1.0, grow) * mix(0.6, 1.0, inField);
    // Flat and wide or high: rain and storm clouds tower higher
    // Big clouds always tower
    c.tower = (1.0 + 1.2 * clouds.y) * (big ? mix(0.8, 1.6, r1.y) : mix(0.45, 1.35, r1.y));
    c.stretch = mix(0.85, 1.5, r1.z);
    float halfWidth = (0.8 + 0.6 * c.stretch) * R;
    c.center = (vec2(cell) + 0.5) * cellSize + (r0.zw - 0.5) * max(cellSize - 2.0 * halfWidth - 4.0, 0.0);
    c.base = base + (r1.x - 0.5) * 6.0;
    c.radius = R;
    c.seed = (seed.x * uint(period) + seed.y) * 2u + uint(layer);
    c.boxMin = vec3(c.center.x - halfWidth, c.base, c.center.y - halfWidth);
    c.boxMax = vec3(c.center.x + halfWidth, c.base + (1.3 + 0.45 * c.tower) * R * CUMULUS_FLATNESS, c.center.y + halfWidth);
    return true;
}

void cumulusSubPuffs(inout Cumulus c);

/// The puffs of cumulus `c`; the small ones only with `subPuffs`.
void cumulusPuffs(inout Cumulus c, bool subPuffs) {
    uvec2 seed = uvec2(c.seed, 0x5bd1u);
    vec4 r1 = cloudRandom(seed, 1u);
    vec4 r2 = cloudRandom(seed, 2u);
    float R = c.radius;
    float b = c.base;
    vec2 center = c.center;

    float angle = r1.y * 2.0 * M_PI;
    vec2 ax = vec2(cos(angle), sin(angle));
    vec2 side = vec2(-ax.y, ax.x);
    float along = 0.58 * c.stretch;
    // A wide body with lower puffs around it, the ones across turned a little, and one or two on top
    cumulusSpheres[0] = vec4(center.x, b + 0.42 * R, center.y, 0.62 * R * mix(0.9, 1.1, r1.z));
    vec2 p1 = center + ax * along * R;
    cumulusSpheres[1] = vec4(p1.x, b + 0.28 * R, p1.y, 0.44 * R * mix(0.85, 1.15, r1.w));
    vec2 p2 = center - ax * along * 0.95 * R;
    cumulusSpheres[2] = vec4(p2.x, b + 0.25 * R, p2.y, 0.40 * R * mix(0.85, 1.15, r2.x));
    vec2 p3 = center + (side + ax * (r2.z - 0.3)) * 0.42 * R;
    cumulusSpheres[3] = vec4(p3.x, b + 0.30 * R, p3.y, 0.38 * R * mix(0.85, 1.15, r2.y));
    vec2 p4 = center - (side + ax * (r2.w - 0.3)) * 0.40 * R;
    cumulusSpheres[4] = vec4(p4.x, b + 0.28 * R, p4.y, 0.36 * R * mix(0.85, 1.15, r2.z));
    // High towers get bigger top puffs, so they stay joined to the body
    float topSize = 0.3 + 0.12 * min(c.tower, 1.0) + 0.06 * max(c.tower - 1.0, 0.0);
    vec2 p5 = center + ax * (r2.w - 0.5) * 0.3 * R;
    cumulusSpheres[5] = vec4(p5.x, b + (0.55 + 0.4 * c.tower) * R, p5.y, topSize * R);
    vec2 p6 = center + ax * 0.28 * c.stretch * R + side * (r2.x - 0.5) * 0.3 * R;
    cumulusSpheres[6] = vec4(p6.x, b + (0.45 + 0.25 * c.tower) * R, p6.y, 0.86 * topSize * R);

    if (subPuffs) {
        cumulusSubPuffs(c);
    }
}

/// The small puffs of cumulus `c`, after `cumulusPuffs`: they bulge out of the upper half of each big one.
void cumulusSubPuffs(inout Cumulus c) {
    uvec2 seed = uvec2(c.seed, 0x5bd1u);
    for (int i = 0; i < CUMULUS_PUFFS; i++) {
        vec4 r = cloudRandom(seed, 3u + uint(i));
        vec4 puff = cumulusSpheres[i];
        for (int j = 0; j < CUMULUS_SUBPUFFS; j++) {
            float azimuth = (r.x + float(j) / float(CUMULUS_SUBPUFFS)) * 2.0 * M_PI + r.y * float(j);
            float elevation = mix(0.25, 1.1, fract(r.z + float(j) * 0.618));
            vec3 dir = vec3(cos(azimuth) * cos(elevation), sin(elevation), sin(azimuth) * cos(elevation));
            float size = mix(0.36, 0.52, fract(r.w + float(j) * 0.381));
            cumulusSpheres[CUMULUS_PUFFS + i * CUMULUS_SUBPUFFS + j] = vec4(puff.xyz + dir * (0.72 * puff.w), size * puff.w);
        }
    }
}

/// Smooth minimum of `a` and `b`, rounded over a width of `k`.
float cloudSmoothMin(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

/// Smooth value noise in 0..1.
float cloudNoise3(vec3 p) {
    ivec3 i = ivec3(floor(p));
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n[8];
    for (int k = 0; k < 8; k++) {
        uvec3 corner = uvec3(i + ivec3(k & 1, (k >> 1) & 1, k >> 2));
        n[k] = float(cloudHash4(uvec4(corner, 0x9e37u)).x >> 8u) / 16777215.0;
    }
    return mix(
        mix(mix(n[0], n[1], u.x), mix(n[2], n[3], u.x), u.y),
        mix(mix(n[4], n[5], u.x), mix(n[6], n[7], u.x), u.y),
        u.z
    );
}

/// Levels of detail of a cumulus surface: its big puffs; with the small puffs (they reach at most
/// CUMULUS_PUFF_REACH radii beyond the big ones); with the small bulges on top, for shading
#define CUMULUS_SHAPE 0
#define CUMULUS_PUFFED 1
#define CUMULUS_BULGED 2
#define CUMULUS_PUFF_REACH 0.2

/// Signed distance from `p` to the surface of cumulus `c` at `level` of detail, negative inside,
/// in blocks of the unsquashed layout: in the world, the clouds are CUMULUS_FLATNESS as high, so
/// upwards the distance is up to that much shorter. The small puffs must have been made by
/// `cumulusSubPuffs`.
float cumulusDistance(vec3 p, Cumulus c, int level) {
    p.y = c.base + (p.y - c.base) / CUMULUS_FLATNESS;
    float R = c.radius;
    float k = 0.22 * R;
    float d = 1e9;
    for (int i = 0; i < CUMULUS_PUFFS; i++) {
        d = cloudSmoothMin(d, length(p - cumulusSpheres[i].xyz) - cumulusSpheres[i].w, k);
    }
    if (level >= CUMULUS_PUFFED) {
        // Small puffs reach at most 0.28 of their big one's radius beyond it: far from it, they cannot matter
        float kSmall = 0.1 * R;
        for (int i = 0; i < CUMULUS_PUFFS; i++) {
            vec4 puff = cumulusSpheres[i];
            if (length(p - puff.xyz) - 1.28 * puff.w < d + kSmall) {
                for (int j = 0; j < CUMULUS_SUBPUFFS; j++) {
                    vec4 sub = cumulusSpheres[CUMULUS_PUFFS + i * CUMULUS_SUBPUFFS + j];
                    d = cloudSmoothMin(d, length(p - sub.xyz) - sub.w, kSmall);
                }
            }
        }
    }
    if (level >= CUMULUS_BULGED) {
        float near = smoothstep(0.2 * R, 0.08 * R, d);
        if (near > 0.0) {
            vec3 q = (p - cumulusSpheres[0].xyz) / (0.16 * R) + float(c.seed & 255u);
            d -= near * 0.05 * R * (cloudNoise3(q) - 0.4);
        }
    }
    // Flat base with a rounded edge
    return -cloudSmoothMin(-d, p.y - c.base, 0.5 * k);
}

/// How much of the direct light reaching `relPos` from `toLight` the clouds let through.
float cloudShadow(vec3 relPos, vec3 toLight, ivec4 originBlock, vec4 originOffset, vec4 clouds) {
    if (clouds.x <= 0.001 || toLight.y <= 0.02) {
        return 1.0;
    }
    vec3 p = cloudWorldPos(relPos, originBlock, originOffset);
    float base = originOffset.w;

    // The deck
    float deck = cloudDeck(clouds);
    float tDeck = max(base + CLOUD_DECK_HEIGHT - p.y, 0.0) / toLight.y;
    float deckDensity = deck * cloudDensity(p.xz + toLight.xz * tDeck, clouds, 3);

    // The cumulus clouds where the light ray crosses their thick lower parts
    float shade = 0.0;
    for (int layer = 0; layer < CUMULUS_LAYERS; layer++) {
        float tMid = (base + 6.0 - p.y) / toLight.y;
        if (tMid <= 0.0) {
            break;
        }
        vec3 q = p + toLight * tMid;
        q.xz += clouds.zw;
        Cumulus c;
        if (cumulusOfCell(layer, ivec2(floor(q.xz / CUMULUS_CELLS[layer])), clouds, base, c)) {
            cumulusPuffs(c, false);
            q = p + toLight * ((c.base + 0.35 * CUMULUS_FLATNESS * c.radius - p.y) / toLight.y);
            q.xz += clouds.zw;
            float d = cumulusDistance(q, c, CUMULUS_SHAPE);
            shade = max(shade, smoothstep(0.15 * c.radius, -0.3 * c.radius, d));
        }
    }
    float density = 1.0 - (1.0 - deckDensity) * (1.0 - shade);
    return mix(1.0, CLOUD_MIN_TRANSMITTANCE, density);
}
