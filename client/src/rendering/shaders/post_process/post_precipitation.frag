#version 450
#extension GL_GOOGLE_include_directive : require
#include "../../../../engine/shaders/sky.glsl"
#include "../shared_constants.h"

// Rain and snow around the camera. The drops fall in columns, one per block column; the pixel's
// ray visits the columns it passes, near to far, and blends the drops it meets. Drops stop at the
// top of each column, so none fall under roofs or into caves.

layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outColor;

layout(binding = 0) uniform sampler2D previousComposition;
layout(binding = 1) uniform sampler2D backPosition;
layout(binding = 2) uniform sampler2D backDepth;

layout(binding = 3, scalar) uniform FrameInfoBlock {
    FrameInfo info;
};

layout(binding = 4, scalar) uniform PrecipitationBlock {
    /// .x: rain, .y: snow, 0..1
    vec4 amounts;
    /// How far the wind carries the drops sideways per block they fall: .xy rain, .zw snow (X, Z)
    vec4 drift;
    /// .x, .y: how far rain and snow have fallen (wrapping around), .z: phase of the snow's sway
    vec4 fall;
    /// .xy: world X and Z of the first column of `heights`, .z: world Y the heights are relative to
    ivec4 grid;
    /// Two signed 16-bit heights per element, the lower half first, row by row along X: the
    /// precipitation falls down to this height in the column, PRECIPITATION_OPEN where nothing stops it
    uint heights[PRECIPITATION_GRID * PRECIPITATION_GRID / 2];
};

/// Horizontal distance from the camera the drops are drawn to, in blocks.
#define RANGE 18.0
#define MAX_CELLS 40

#define RAIN_STREAK 0.75
#define RAIN_WIDTH 0.012
#define RAIN_ALPHA 0.32

#define SNOW_RADIUS 0.04
#define SNOW_SWAY 0.3
#define SNOW_ALPHA 0.9
/// Half the width of the arms of a crystal, relative to its radius.
#define CRYSTAL_WIDTH 0.06
/// Part of its disc a crystal covers: far away, where its arms get thinner than a pixel, the flake
/// becomes a dot of the same brightness.
#define CRYSTAL_AREA 0.4

uvec4 pcg4d(uvec4 v) {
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

vec4 random4(ivec2 column, uint salt) {
    return vec4(pcg4d(uvec4(uvec2(column), salt, 0x51a3u)) >> 8u) / 16777216.0;
}

float segmentDistance(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a;
    vec2 ba = b - a;
    return length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0));
}

/// Distance from `p` to a snow crystal of radius 1 around the origin: six arms with side branches
/// and a small hexagonal plate in the middle. `variant` (0..1) varies the branches.
float crystalDistance(vec2 p, float variant) {
    // Folded into half of an arm: the arm along +X, the next arm at 60 degrees
    const float SECTOR = M_PI / 3.0;
    float angle = abs(mod(atan(p.y, p.x) + SECTOR * 0.5, SECTOR) - SECTOR * 0.5);
    vec2 q = length(p) * vec2(cos(angle), sin(angle));

    float d = segmentDistance(q, vec2(0.0), vec2(1.0, 0.0));
    // Side branches, parallel to the neighbouring arms
    const vec2 BRANCH = vec2(0.5, 0.8660254);
    float first = mix(0.3, 0.5, variant);
    float second = mix(0.6, 0.78, fract(variant * 7.31));
    d = min(d, segmentDistance(q, vec2(first, 0.0), vec2(first, 0.0) + BRANCH * mix(0.38, 0.22, variant)));
    d = min(d, segmentDistance(q, vec2(second, 0.0), vec2(second, 0.0) + BRANCH * 0.17));
    // The plate: its corners on the arms
    float plate = mix(0.14, 0.3, fract(variant * 3.7));
    d = min(d, max(dot(q, vec2(0.8660254, 0.5)) - plate * 0.8660254, 0.0));
    return d;
}

/// Height the precipitation falls down to in the world column `block`, relative to grid.z.
int columnTop(ivec2 block) {
    ivec2 i = block - grid.xy;
    if (any(lessThan(i, ivec2(0))) || any(greaterThanEqual(i, ivec2(PRECIPITATION_GRID)))) {
        return PRECIPITATION_OPEN;
    }
    uint index = uint(i.y * PRECIPITATION_GRID + i.x);
    uint word = heights[index >> 1u];
    return int(word << (16u * (1u - (index & 1u)))) >> 16;
}

void main() {
    vec4 color = texture(previousComposition, inUV);
    outColor = color;

    float rain = amounts.x;
    float snow = amounts.y;
    if (rain < 0.005 && snow < 0.005) {
        return;
    }
    bool isSnow = snow > rain;
    float amount = max(rain, snow);

    vec2 frameSize = vec2(info.frame_size);
    ray_t ray = primary_ray_inv(frameSize, inUV * frameSize, info.camera.pos.xyz, info.camera.fovy, info.camera.viewInverse);
    vec3 dir = ray.direction;

    // Distance to the scene along the ray (reversed depth, 0 is the sky)
    float depth = texture(backDepth, inUV).r;
    float sceneDist = 1e6;
    if (depth > 0.0) {
        float ct = tan(info.camera.fovy * 0.5);
        vec2 screenPos = (inUV * 2.0 - 1.0) * vec2(ct * (frameSize.x / frameSize.y), -ct);
        sceneDist = info.camera.z_near / depth * length(vec3(screenPos, -1.0));
    }

    // Local coordinates: the rendered coordinates moved to the origin's block, so that
    // `info.origin_block + local` is the position in the world
    vec3 origin = info.camera.pos.xyz + info.origin_offset.xyz;
    // The wind shears the columns about heights that are multiples of 1024: small enough to stay
    // precise, and the columns only jump where the camera crosses one of them
    float worldY0 = float(info.origin_block.y & 1023);
    float gridY = float(info.origin_block.y - grid.z);

    // Sheared space: drops carried by the wind fall straight down in it, x' = x + drift * y
    vec2 drifting = isSnow ? drift.zw : drift.xy;
    vec3 o = vec3(origin.xz + drifting * (origin.y + worldY0), origin.y).xzy;
    vec3 d = vec3(dir.xz + drifting * dir.y, dir.y).xzy;

    float tMax = min(sceneDist, min(RANGE / max(length(d.xz), 1e-3), 3.0 * RANGE));
    float tMin = 0.15;
    float pixelAngle = 2.0 * tan(info.camera.fovy * 0.5) / frameSize.y;

    // Crystals face the camera: the plane across the ray
    vec3 across = cross(dir, vec3(0.0, 1.0, 0.0));
    across = dot(across, across) > 1e-6 ? normalize(across) : vec3(1.0, 0.0, 0.0);
    vec3 acrossUp = cross(across, dir);

    float spacing = isSnow ? SNOW_SPACING : RAIN_SPACING;
    float fallen = isSnow ? fall.y : fall.x;

    // Light of the drops: the sky light, and for snow the direct light through the clouds
    vec3 dropColor;
    if (isSnow) {
        float cloudsDim = mix(1.0, 0.1, smoothstep(0.3, 1.0, info.clouds.x));
        vec3 direct = info.light_color.rgb * max(info.light_dir.y, 0.0) * 0.6 * cloudsDim;
        dropColor = 0.9 * (info.ambient_color.rgb * 1.1 + direct);
    } else {
        dropColor = info.ambient_color.rgb * 1.5 + info.light_color.rgb * 0.1;
    }

    // Walk the columns along the ray (2D DDA in sheared XZ)
    vec2 p = o.xz + d.xz * tMin;
    ivec2 cell = ivec2(floor(p));
    vec2 dxz = d.xz;
    ivec2 stepDir = ivec2(sign(dxz));
    vec2 invD = 1.0 / max(abs(dxz), vec2(1e-6));
    vec2 nextBoundary = (vec2(cell) + max(vec2(stepDir), vec2(0.0)) - p) * sign(dxz);
    vec2 tNext = tMin + max(nextBoundary, 0.0) * invD;
    float dxz2 = max(dot(dxz, dxz), 1e-6);

    float coverage = 0.0;
    for (int i = 0; i < MAX_CELLS; i++) {
        ivec2 worldCell = info.origin_block.xz + cell;
        vec4 r = random4(worldCell, isSnow ? 2u : 1u);
        // Fewer columns rain in light rain
        if (r.x < 0.35 + 0.65 * amount) {
            vec2 column = vec2(cell) + 0.1 + 0.8 * r.yz;
            // Closest approach of the ray to the column
            float t = dot(column - o.xz, dxz) / dxz2;
            if (t > tMin && t < tMax) {
                float y = o.y + d.y * t;
                // Index of the drop at or below `y` and its height
                float along = (y + fallen) / spacing - r.w;
                float k = floor(along);
                uint kIndex = uint(int(k) & (PRECIPITATION_PHASE_WRAP - 1));
                vec4 rk = random4(worldCell, kIndex * 4u + (isSnow ? 7u : 3u));
                float footprint = t * pixelAngle;

                if (isSnow) {
                    // The flakes below and above `y`
                    for (int f = 0; f < 2; f++) {
                        float kf = k + float(f);
                        vec4 rf = f == 0 ? rk : random4(worldCell, uint(int(kf) & (PRECIPITATION_PHASE_WRAP - 1)) * 4u + 7u);
                        if (rf.x >= amount) {
                            continue;
                        }
                        float flakeY = (kf + r.w) * spacing - fallen + (rf.y - 0.5) * 0.6 * spacing;
                        float sway = fall.z + rf.z * 6.2832;
                        // Whole multiples of the phase only: it wraps around at 2 pi
                        vec2 flakeXZ = column + SNOW_SWAY * vec2(sin(sway), cos(2.0 * sway + 1.3));
                        // Unsheared, as the ray is
                        vec3 flake = vec3(flakeXZ - drifting * (flakeY + worldY0), flakeY).xzy;
                        vec3 toFlake = flake - origin;
                        float along3 = dot(toFlake, dir);
                        if (along3 < tMin || along3 > tMax) {
                            continue;
                        }
                        vec3 offset = dir * along3 - toFlake;
                        float dist = length(offset);
                        float radius = SNOW_RADIUS * (0.7 + 0.6 * rf.w);
                        float spread = max(radius, along3 * pixelAngle * 0.7);
                        if (dist >= spread) {
                            continue;
                        }
                        if (flake.y + gridY <= float(columnTop(info.origin_block.xz + ivec2(floor(flake.xz))))) {
                            continue;
                        }
                        // Pixel size in units of the crystal's radius
                        float pixel = along3 * pixelAngle / radius;
                        float a = CRYSTAL_AREA * (radius * radius) / (spread * spread)
                            * (1.0 - smoothstep(spread * 0.5, spread, dist));
                        if (pixel < 0.45) {
                            // Turned at random, some of them spinning while they fall
                            float variant = fract(rf.y * 13.7 + rf.w * 7.1);
                            float turn = rf.z * 6.2832 + fall.z * (floor(rf.y * 3.0) - 1.0);
                            vec2 q = vec2(dot(offset, across), dot(offset, acrossUp)) / radius;
                            q = mat2(cos(turn), sin(turn), -sin(turn), cos(turn)) * q;
                            float crystal = clamp((CRYSTAL_WIDTH - crystalDistance(q, variant)) / pixel + 0.5, 0.0, 1.0);
                            a = mix(crystal, a, smoothstep(0.15, 0.45, pixel));
                        }
                        a *= SNOW_ALPHA;
                        coverage += a * (1.0 - coverage);
                    }
                } else if (rk.x < amount) {
                    float dist = length(o.xz + dxz * t - column);
                    float above = along - k; // 0..1 of the spacing above the drop's head
                    float headY = y - above * spacing;
                    float streak = above * spacing / RAIN_STREAK;
                    vec2 headXZ = column - drifting * (headY + worldY0);
                    bool sheltered = headY + gridY <= float(columnTop(info.origin_block.xz + ivec2(floor(headXZ))));
                    if (streak < 1.0 && !sheltered) {
                        float width = max(RAIN_WIDTH, footprint * 0.7);
                        // Brightest at the head, fading along the tail
                        float a = RAIN_ALPHA * (RAIN_WIDTH / width) * (1.0 - streak)
                            * (1.0 - smoothstep(width * 0.5, width, dist));
                        coverage += a * (1.0 - coverage);
                    }
                }
            }
        }
        if (coverage > 0.97) {
            break;
        }

        // Next column along the ray
        if (tNext.x < tNext.y) {
            if (tNext.x > tMax) break;
            cell.x += stepDir.x;
            tNext.x += invD.x;
        } else {
            if (tNext.y > tMax) break;
            cell.y += stepDir.y;
            tNext.y += invD.y;
        }
    }

    outColor = vec4(mix(color.rgb, dropColor, coverage), color.a);
}
