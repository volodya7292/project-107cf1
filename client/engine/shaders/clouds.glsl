// Clouds high above the world, moved by the wind: billowing cumulus clouds, towers of them far away
// at the horizon, and a flat deck that closes the sky when it is overcast. The sky shows them, and they shadow the direct light on the terrain.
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
/// few towering ones in wide cells, seen far away at the horizon, and many low, wide ones, which
/// also pass over the camera. Horizontal cell sizes in blocks; CLOUD_PERIOD is a multiple of them.
#define CUMULUS_LAYERS 2
const float CUMULUS_CELLS[CUMULUS_LAYERS] = float[](2048.0, 512.0);
/// Highest top of the clouds of each layer above the cloud base, in blocks
const float CUMULUS_MAX_TOPS[CUMULUS_LAYERS] = float[](1050.0, 340.0);
/// Height above the cloud base at which the clouds of each layer shadow the ground
const float CUMULUS_SHADOW_HEIGHTS[CUMULUS_LAYERS] = float[](100.0, 35.0);
/// How much more of the sky the fields of the low clouds take than those of the towers
#define CUMULUS_LOW_FIELDS 0.3
/// Big puffs of a cumulus cloud: a wide body of five, a tower of three and a turret of two
#define CUMULUS_PUFFS 10
/// Height of the flat deck above the cloud base: the bases of the cumulus clouds hang below it
#define CLOUD_DECK_HEIGHT 15.0

/// A cumulus cloud: a heap of spheres with a flat base. Its spheres are in `cumulusSpheres`.
struct Cumulus {
    vec3 boxMin;
    vec3 boxMax;
    vec2 center;
    float radius;
    float base;
    /// How high the tower reaches, relative to the radius
    float tower;
    /// How much the cloud is stretched along its long axis
    float stretch;
    uint seed;
};

/// The spheres (center, radius) of the cumulus cloud at hand. Global, so that the functions do
/// not copy them with each call.
vec4 cumulusSpheres[CUMULUS_PUFFS];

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
/// between them. The more cover, the more of the sky the fields take; `wider`: how much more of it
/// than the cover alone gives.
float cloudFields(vec2 xz, vec4 clouds, float wider) {
    float n = cloudNoise(xz / 4096.0, int(CLOUD_PERIOD / 4096.0));
    // The noise has a spread of about 0.2 around 0.5: this threshold leaves about `fields` of it above
    float fields = min(clouds.x * 0.9 + 0.2 + wider, 1.0);
    float threshold = 0.8 - 0.6 * fields;
    return smoothstep(threshold - 0.08, threshold + 0.12, n);
}

/// The cumulus cloud of `cell` of `layer` (in cells of the layer, in the wind-moved space), if it
/// has one: its size and box. `cumulusPuffs` adds its shape. `base` is the height of the cloud bases.
bool cumulusOfCell(int layer, ivec2 cell, vec4 clouds, float base, out Cumulus c) {
    float cellSize = CUMULUS_CELLS[layer];
    int period = int(CLOUD_PERIOD / cellSize);
    uvec2 seed = uvec2(cell & (period - 1));
    bool big = layer == 0;
    // The cells without a cloud are the most: they are told with little work
    float chance = cloudHash(cell + layer * 7919, period);
    float maxChance = big ? 0.6 + 0.3 * clouds.x : 0.85;
    if (chance >= maxChance) {
        return false;
    }
    // The low clouds also drift in the open sky around the fields of the towers
    float field = cloudFields((vec2(cell) + 0.5) * cellSize, clouds, big ? 0.0 : CUMULUS_LOW_FIELDS);
    // While the cover rises, new clouds grow out of nothing instead of appearing at once
    float grow = smoothstep(0.0, 0.15, field * maxChance - chance);
    if (grow <= 0.0) {
        return false;
    }
    vec4 r0 = cloudRandom(seed, uint(layer) * 8u);
    vec4 r1 = cloudRandom(seed, uint(layer) * 8u + 1u);

    // Bigger clouds inside the fields than at their edges
    float R = big ? mix(210.0, 380.0, r0.y) : mix(70.0, 160.0, r0.y);
    R *= mix(0.4, 1.0, grow) * mix(0.6, 1.0, field);
    // Flat heaps or high towers; rain and storm clouds tower higher
    c.tower = min((1.0 + 0.4 * clouds.y) * (big ? mix(0.7, 1.3, r1.y) : mix(0.2, 0.7, r1.y)), 1.5);
    c.stretch = mix(0.85, 1.3, r1.z);
    float halfWidth = (0.75 + 0.6 * c.stretch) * R;
    c.center = (vec2(cell) + 0.5) * cellSize + (r0.zw - 0.5) * max(cellSize - 2.0 * halfWidth - 4.0, 0.0);
    c.base = base + (r1.x - 0.5) * (big ? 30.0 : 12.0);
    c.radius = R;
    c.seed = (seed.x * uint(period) + seed.y) * 2u + uint(layer);
    c.boxMin = vec3(c.center.x - halfWidth, c.base, c.center.y - halfWidth);
    c.boxMax = vec3(c.center.x + halfWidth, c.base + (0.75 + 1.3 * c.tower) * R, c.center.y + halfWidth);
    return true;
}

/// The big puffs of cumulus `c`.
void cumulusPuffs(Cumulus c) {
    uvec2 seed = uvec2(c.seed, 0x5bd1u);
    vec4 r1 = cloudRandom(seed, 1u);
    vec4 r2 = cloudRandom(seed, 2u);
    vec4 r3 = cloudRandom(seed, 3u);
    float R = c.radius;
    float b = c.base;
    float t = c.tower;
    vec2 center = c.center;

    float angle = r1.y * 2.0 * M_PI;
    vec2 ax = vec2(cos(angle), sin(angle));
    vec2 side = vec2(-ax.y, ax.x);
    float along = 0.6 * c.stretch;
    // A wide body with lower puffs around it, the ones across turned a little
    cumulusSpheres[0] = vec4(center.x, b + 0.34 * R, center.y, 0.58 * R * mix(0.9, 1.1, r1.z));
    vec2 p1 = center + ax * along * R;
    cumulusSpheres[1] = vec4(p1.x, b + 0.24 * R, p1.y, 0.42 * R * mix(0.85, 1.15, r1.w));
    vec2 p2 = center - ax * along * 0.95 * R;
    cumulusSpheres[2] = vec4(p2.x, b + 0.22 * R, p2.y, 0.40 * R * mix(0.85, 1.15, r2.x));
    vec2 p3 = center + (side + ax * (r2.z - 0.3)) * 0.45 * R;
    cumulusSpheres[3] = vec4(p3.x, b + 0.26 * R, p3.y, 0.38 * R * mix(0.85, 1.15, r2.y));
    vec2 p4 = center - (side + ax * (r2.w - 0.3)) * 0.42 * R;
    cumulusSpheres[4] = vec4(p4.x, b + 0.24 * R, p4.y, 0.36 * R * mix(0.85, 1.15, r2.z));
    // The tower: puffs piled up, smaller towards the top, leaning to one side
    vec2 lean = (ax * (r3.x - 0.5) + side * (r3.y - 0.5)) * 0.6 * R;
    vec2 p5 = center + lean * 0.3;
    cumulusSpheres[5] = vec4(p5.x, b + (0.25 + 0.5 * t) * R, p5.y, 0.50 * R);
    vec2 p6 = center + lean * 0.65;
    cumulusSpheres[6] = vec4(p6.x, b + (0.25 + 0.9 * t) * R, p6.y, 0.42 * R);
    vec2 p7 = center + lean;
    cumulusSpheres[7] = vec4(p7.x, b + (0.25 + 1.3 * t) * R, p7.y, 0.33 * R);
    // A lower turret beside it
    vec2 p8 = center + (ax * (r3.z < 0.5 ? 0.5 : -0.5) * c.stretch + side * (r3.w - 0.5) * 0.5) * R;
    cumulusSpheres[8] = vec4(p8.x, b + (0.2 + 0.45 * t) * R, p8.y, 0.40 * R);
    vec2 p9 = center + (p8 - center) * 1.15;
    cumulusSpheres[9] = vec4(p9.x, b + (0.2 + 0.8 * t) * R, p9.y, 0.30 * R);
}

/// Smooth minimum of `a` and `b`, rounded over a width of `k`.
float cloudSmoothMin(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

/// Round domes of different heights with creases between them: one in each unit cell at a random
/// place. Laid on a surface, they are the billows of a cumulus cloud. `.w`: height, 0..1;
/// `.xyz`: its gradient.
vec4 cloudBillow(vec3 q) {
    // The eight cells whose centers are nearest
    ivec3 i = ivec3(floor(q - 0.5));
    vec4 best = vec4(0.0);
    for (int k = 0; k < 8; k++) {
        ivec3 cell = i + ivec3(k & 1, (k >> 1) & 1, k >> 2);
        vec4 r = vec4(cloudHash4(uvec4(uvec3(cell), 0x9e37u)) >> 8u) / 16777215.0;
        // No dome reaches beyond these eight cells: at most 0.25 off the center, 0.75 wide
        vec3 v = q - (vec3(cell) + 0.5 + (r.xyz - 0.5) * 0.5);
        float top = mix(0.55, 1.0, r.w);
        float height = top * (1.0 - dot(v, v) / 0.5625);
        if (height > best.w) {
            best = vec4(v * (-2.0 * top / 0.5625), height);
        }
    }
    return best;
}

/// Signed distance from `p` to the big puffs of cumulus `c`, rounded into each other, negative
/// inside. The puffs must have been made by `cumulusPuffs`.
float cumulusDistance(vec3 p, Cumulus c) {
    float k = 0.2 * c.radius;
    float d = 1e9;
    for (int i = 0; i < CUMULUS_PUFFS; i++) {
        d = cloudSmoothMin(d, length(p - cumulusSpheres[i].xyz) - cumulusSpheres[i].w, k);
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
        float tMid = (base + CUMULUS_SHADOW_HEIGHTS[layer] - p.y) / toLight.y;
        if (tMid <= 0.0) {
            continue;
        }
        vec3 q = p + toLight * tMid;
        q.xz += clouds.zw;
        Cumulus c;
        if (cumulusOfCell(layer, ivec2(floor(q.xz / CUMULUS_CELLS[layer])), clouds, base, c)) {
            cumulusPuffs(c);
            q = p + toLight * ((c.base + 0.3 * c.radius - p.y) / toLight.y);
            q.xz += clouds.zw;
            float d = cumulusDistance(q, c);
            shade = max(shade, smoothstep(0.15 * c.radius, -0.3 * c.radius, d));
        }
    }
    float density = 1.0 - (1.0 - deckDensity) * (1.0 - shade);
    return mix(1.0, CLOUD_MIN_TRANSMITTANCE, density);
}
