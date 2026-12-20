#version 450
#extension GL_GOOGLE_include_directive : require
#include "../../../../engine/shaders/sky.glsl"

// The clouds of the frame, for `post_sky.frag` to lay over the sky and the scene. Drawn at a part of
// the frame's size (CLOUD_RESOLUTION_DIVISOR).

layout(location = 0) in vec2 inUV;

/// The clouds along the pixel's ray, premultiplied
layout(location = 0) out vec4 outClouds;
/// Distance to the first of them, or CLOUD_NO_DISTANCE
layout(location = 1) out float outDistance;

layout(binding = 0) uniform sampler2D previousComposition;
layout(binding = 1) uniform sampler2D backPositionImage;
layout(binding = 2) uniform sampler2D backDepthImage;

layout(binding = 3, scalar) uniform FrameInfoBlock {
    FrameInfo info;
};

#include "../../../../engine/shaders/clouds.glsl"
#include "../shared_constants.h"

/// A cumulus cloud of the table. Positions are relative to the table's origin, heights to the cloud base.
struct CloudEntry {
    /// .w: radius of the cloud
    vec4 boxMin;
    vec4 boxMax;
    /// Origin of the cloud's billows
    vec4 billowOrigin;
    /// Center and radius
    vec4 spheres[CLOUD_TABLE_SPHERES];
};

#define CLOUD_TABLE_CELLS (CLOUD_TABLE_SIZE_0 * CLOUD_TABLE_SIZE_0 + CLOUD_TABLE_SIZE_1 * CLOUD_TABLE_SIZE_1)

/// The cumulus clouds around the camera, the same as `cumulusOfCell` and `cumulusPuffs` give: the
/// client lays them out once per frame (`rendering/clouds.rs`), so no pixel has to.
layout(binding = 4, scalar) uniform CloudTableBlock {
    /// .xy: X and Z of the table's origin in the wind-moved space of the clouds
    ivec4 tableOrigin;
    /// For each layer and each sector of directions around the camera (`cloudSector`), where its
    /// clouds are: .xy: least and greatest height per horizontal distance, .zw: least and greatest
    /// horizontal distance. Elsewhere, there is no need to look for clouds.
    vec4 tableSectors[CUMULUS_LAYERS * CLOUD_TABLE_SECTORS];
    /// For each cell of the layers, row by row along X: index of its cloud + 1, or 0
    uint tableCells[CLOUD_TABLE_CELLS];
    CloudEntry tableClouds[CLOUD_TABLE_CLOUDS];
};

/// The sector of `tableSectors` the horizontal direction `dir` is in. Without an arc tangent: the
/// sectors are not equally wide, which does not matter.
int cloudSector(vec2 dir) {
    float u = dir.x / max(abs(dir.x) + abs(dir.y), 1e-9);
    float turn = dir.y >= 0.0 ? 1.0 - u : 3.0 + u;
    return int(turn * (float(CLOUD_TABLE_SECTORS) / 4.0)) & (CLOUD_TABLE_SECTORS - 1);
}

const int CLOUD_TABLE_SIZES[CUMULUS_LAYERS] = int[](CLOUD_TABLE_SIZE_0, CLOUD_TABLE_SIZE_1);
const int CLOUD_TABLE_FIRSTS[CUMULUS_LAYERS] = int[](CLOUD_TABLE_FIRST_0, CLOUD_TABLE_FIRST_1);
const int CLOUD_TABLE_STARTS[CUMULUS_LAYERS] = int[](0, CLOUD_TABLE_SIZE_0 * CLOUD_TABLE_SIZE_0);

const float CUMULUS_MAX_DISTS[CUMULUS_LAYERS] = float[](float(CUMULUS_MAX_DIST_0), float(CUMULUS_MAX_DIST_1));
/// Distance up to which the deck is drawn, in blocks: it fades out before it
#define CLOUD_DECK_MAX_DIST 4000.0
/// Most cumulus cells a ray passes in a layer
#define CUMULUS_MAX_CELLS 20
/// How much faster than the haze hides the clouds' colors it dissolves them into the sky
#define CLOUD_HAZE_FADE 2.5
/// Depth of the haze from which it has dissolved the clouds to less than a hundredth
#define CLOUD_HAZE_HIDDEN (4.6 / CLOUD_HAZE_FADE)
/// Clouds smaller than this many pixels (in radius) fade out
#define CUMULUS_MIN_PIXELS 3.0
/// Height above the flat bases up to which the direct light fades out, in radii
#define CUMULUS_BASE_EDGE 0.3
/// Radius of the rounded edge between the flat bases and the puffs, in radii
#define CUMULUS_BASE_ROUNDING 0.12
/// Most steps along a ray through the part of the puffs that is cut away at that edge
#define CUMULUS_ROUNDING_STEPS 8
/// The billows on the puffs bulge at most this many radii out of them
#define CUMULUS_BILLOW_REACH 0.14

/// How much the grain brightens the clouds at most
#define CLOUD_GRAIN 0.1

float cloudGrainAt(vec3 p, float size) {
    ivec3 cell = ivec3(floor(p / size));
    return float(cloudHash4(uvec4(uvec3(cell), 0x6a09u)).x >> 8u) / 16777215.0;
}

/// Bright grain on the clouds at `p` (in the wind-moved space, so it drifts with them), 0..1.
/// The grains are about two pixels large (`pixelSize` in blocks): two sizes blend, so the grain
/// neither flickers in the distance nor grows in steps.
float cloudGrain(vec3 p, float pixelSize) {
    float level = log2(2.0 * pixelSize);
    float coarse = floor(level);
    return mix(cloudGrainAt(p, exp2(coarse)), cloudGrainAt(p, exp2(coarse + 1.0)), level - coarse);
}

/// The flat deck along `rayDir` from `camWorld` (see `cloudWorldPos`) between `tMin` and `tMax`, premultiplied.
/// `pixelAngle` is the angle a pixel covers. `tDeck`: where the ray meets the deck.
vec4 cloudDeckLayer(vec3 camWorld, vec3 rayDir, float tMin, float tMax, float pixelAngle, out float tDeck) {
    tDeck = tMax;
    float deck = cloudDeck(info.clouds);
    if (deck <= 0.0 || abs(rayDir.y) < 1e-4) {
        return vec4(0.0);
    }
    float t = (info.origin_offset.w + CLOUD_DECK_HEIGHT - camWorld.y) / rayDir.y;
    if (t <= tMin || t >= tMax) {
        return vec4(0.0);
    }
    tDeck = t;
    vec2 p = camWorld.xz + rayDir.xz * t;

    // Detail smaller than a few pixels flickers: leave out the octaves that small. A pixel covers
    // more of the layer where it is seen at a grazing angle.
    float pixelSize = t * pixelAngle / max(abs(rayDir.y), 0.02);
    int octaves = clamp(int(log2(CLOUD_CELL / (pixelSize * 4.0))) + 1, 1, CLOUD_OCTAVES);
    // Nor the detail the haze hides
    float through = hazeTransmittance(info.haze, rayDir.y, t);
    octaves = min(octaves, 1 + int(through * 16.0));
    float density = cloudDensity(p, info.clouds, octaves) * deck;
    if (density <= 0.0) {
        return vec4(0.0);
    }

    // Lit through the deck: less where it is thick towards the light. From above, it is lit directly.
    vec3 toLight = info.light_dir.xyz;
    vec2 towards = toLight.xz / max(length(toLight.xz), 1e-3);
    float direct = smoothstep(0.05, 0.15, through) * max(toLight.y + 0.1, 0.0);
    if (direct > 0.0 && rayDir.y > 0.0) {
        float towardsLight = cloudDensity(p + towards * 80.0, info.clouds, min(octaves, 3)) * deck;
        direct *= exp(-1.6 * (0.4 * density + towardsLight));
    }

    vec3 color = info.cloud_light.rgb * (1.15 - 0.35 * density)
        + info.light_color.rgb * (info.cloud_light.a * 0.9 * direct);
    // Rain clouds are grey and storm clouds dark, most where they are thick
    color *= 1.0 - 0.7 * info.clouds.y * density;
    vec3 grainPos = vec3(p.x, camWorld.y + rayDir.y * t, p.y) + vec3(info.clouds.z, 0.0, info.clouds.w);
    color *= 1.0 + CLOUD_GRAIN * cloudGrain(grainPos, t * pixelAngle / max(abs(rayDir.y), 0.02));
    color = mix(info.horizon_color.rgb, color, through);

    float alpha = density * smoothstep(0.0, 0.04, abs(rayDir.y))
        * (1.0 - smoothstep(0.5, 1.0, t / CLOUD_DECK_MAX_DIST));
    return vec4(color * alpha, alpha);
}

/// Distance from `p` to cloud `index` of the table with the edges between its puffs and its flat
/// base rounded off with the radius `rounding`. `normal`: of the surface nearest to `p`.
float cumulusRounded(uint index, vec3 p, float rounding, out vec3 normal) {
    float base = tableClouds[index].boxMin.y;
    float nearest = 1e30;
    for (int i = 0; i < CLOUD_TABLE_SPHERES; i++) {
        vec4 s = tableClouds[index].spheres[i];
        vec3 toP = p - s.xyz;
        float len = length(toP);
        // Inside the sphere and above the base: both negative
        vec2 inside = vec2(len - s.w, base - p.y) + rounding;
        vec2 outside = max(inside, vec2(0.0));
        float d = length(outside) + min(max(inside.x, inside.y), 0.0) - rounding;
        if (d < nearest) {
            nearest = d;
            vec2 weights = outside.x + outside.y > 0.0 ? outside : vec2(inside.x > inside.y, inside.x <= inside.y);
            normal = weights.x * toP / max(len, 1e-4) + weights.y * vec3(0.0, -1.0, 0.0);
        }
    }
    normal = normalize(normal);
    return nearest;
}

/// How much of the direct light reaches `p` on cloud `index` of the table past its other spheres, softly.
float cumulusSunlit(uint index, vec3 p, vec3 toLight) {
    float lit = 1.0;
    for (int i = 0; i < CLOUD_TABLE_SPHERES; i++) {
        vec4 s = tableClouds[index].spheres[i];
        vec3 oc = s.xyz - p;
        float tc = dot(oc, toLight);
        if (tc > 0.0) {
            float d = sqrt(max(dot(oc, oc) - tc * tc, 0.0));
            lit = min(lit, smoothstep(0.55 * s.w, s.w, d));
        }
    }
    return lit;
}

/// Painted look: white where the light falls, light blue-grey shade lit by the sky, darker creases
/// between the puffs and flat bases, and a bright lining at the edges facing the sun.
/// `n`: normal at `p` on cloud `index` of the table; `crease`: 0 in a crease, 1 away from them.
vec3 shadeCumulus(uint index, vec3 p, vec3 n, vec3 rayDir, float crease) {
    vec3 toLight = info.light_dir.xyz;
    vec3 directLight = info.light_color.rgb * info.cloud_light.a;
    float deck = cloudDeck(info.clouds);
    float base = tableClouds[index].boxMin.y;
    float top = tableClouds[index].boxMax.y;
    float R = tableClouds[index].boxMin.w;

    // A soft, wide terminator, as in painted clouds
    float diffuse = smoothstep(-0.35, 0.8, dot(n, toLight));
    float lit = cumulusSunlit(index, p, toLight) * smoothstep(-0.05, 0.1, toLight.y) * (1.0 - 0.8 * deck);
    // The base is in the shade of the cloud, and the flanks pass over into it
    lit *= smoothstep(0.0, CUMULUS_BASE_EDGE * R, p.y - base);

    // Sky light from above, more of it on the high parts; the shade leans to blue, which sets off
    // the white. Light scattered inside the cloud keeps the shade bright.
    float up = n.y * 0.5 + 0.5;
    float height = clamp((p.y - base) / (top - base), 0.0, 1.0);
    vec3 shade = info.cloud_light.rgb * vec3(0.86, 1.0, 1.1) * (mix(0.8, 1.15, up) * mix(0.8, 1.0, sqrt(height)))
        + directLight * (0.15 * lit);

    vec3 color = shade * mix(0.7, 1.0, crease) + directLight * (1.4 * diffuse * lit * mix(0.85, 1.0, crease));

    // Thin edges glow when the sun is behind them
    float sunward = pow(max(dot(rayDir, toLight), 0.0), 6.0);
    float rim = pow(1.0 - abs(dot(n, rayDir)), 3.0);
    color += directLight * rim * (0.04 + 1.5 * sunward) * lit;

    // Rain clouds are grey and storm clouds dark, most at their bases
    color *= 1.0 - info.clouds.y * mix(0.75, 0.45, smoothstep(base, base + R, p.y));
    return color;
}

/// The cumulus clouds of `layer` along `rayDir` from `o` (in the table: relative to its origin and
/// to the cloud base) between `tMin` and `tMax`, premultiplied, front to back. `tFirst`: where the
/// ray meets the first of them.
vec4 cumulusClouds(int layer, vec3 o, vec3 rayDir, float tMin, float tMax, float pixelAngle, out float tFirst) {
    tFirst = tMax;
    vec4 acc = vec4(0.0);
    float top = CUMULUS_MAX_TOPS[layer];
    float bottom = -20.0;
    float cellSize = CUMULUS_CELLS[layer];
    float maxDist = CUMULUS_MAX_DISTS[layer];

    // The part of the ray within the height of the clouds
    float t0 = tMin;
    float t1 = min(tMax, maxDist);
    if (abs(rayDir.y) > 1e-5) {
        float ta = (bottom - o.y) / rayDir.y;
        float tb = (top - o.y) / rayDir.y;
        t0 = max(min(ta, tb), t0);
        t1 = min(max(ta, tb), t1);
    } else if (o.y < bottom || o.y > top) {
        return acc;
    }
    // Most rays pass no cloud: the table tells where the clouds are in the ray's direction
    vec2 dir = rayDir.xz;
    float flatLength = max(length(dir), 1e-6);
    vec4 sector = tableSectors[layer * CLOUD_TABLE_SECTORS + cloudSector(dir)];
    if (rayDir.y < sector.x * flatLength || rayDir.y > sector.y * flatLength) {
        return acc;
    }
    t0 = max(t0, sector.z / flatLength);
    t1 = min(t1, sector.w / flatLength);
    if (t0 >= t1) {
        return acc;
    }

    // Through the cells along the ray: each cloud lies within its cell, so they come front to back
    vec2 start = o.xz + dir * t0;
    ivec2 cell = ivec2(floor(start / cellSize));
    ivec2 cellStep = ivec2(dir.x >= 0.0 ? 1 : -1, dir.y >= 0.0 ? 1 : -1);
    vec2 invDir = 1.0 / max(abs(dir), vec2(1e-6));
    vec2 tDelta = cellSize * invDir;
    vec2 boundary = (vec2(cell) + max(vec2(cellStep), vec2(0.0))) * cellSize;
    vec2 tNext = t0 + abs(boundary - start) * invDir;
    vec3 inv = 1.0 / rayDir;
    int size = CLOUD_TABLE_SIZES[layer];

    for (int i = 0; i < CUMULUS_MAX_CELLS; i++) {
        ivec2 slot = cell - CLOUD_TABLE_FIRSTS[layer];
        uint index = 0u;
        if (all(greaterThanEqual(slot, ivec2(0))) && all(lessThan(slot, ivec2(size)))) {
            index = tableCells[CLOUD_TABLE_STARTS[layer] + slot.y * size + slot.x];
        }
        if (index != 0u) {
            index--;
            // The part of the ray in the cloud's box
            vec4 boxMin = tableClouds[index].boxMin;
            vec3 ta = (boxMin.xyz - o) * inv;
            vec3 tb = (tableClouds[index].boxMax.xyz - o) * inv;
            vec3 tLow = min(ta, tb);
            vec3 tHigh = max(ta, tb);
            float tEnter = max(max(max(tLow.x, tLow.y), tLow.z), t0);
            float tExit = min(min(min(tHigh.x, tHigh.y), tHigh.z), t1);
            // The haze has dissolved this cloud and all behind it
            if (tEnter < tExit && hazeDepth(info.haze, rayDir.y, tEnter) > CLOUD_HAZE_HIDDEN) {
                break;
            }

            // How large the cloud is on screen, in pixels: smaller ones would only flicker
            float R = boxMin.w;
            float sizePixels = R / (max(tEnter, 1.0) * pixelAngle);
            if (tEnter < tExit && sizePixels > CUMULUS_MIN_PIXELS) {
                // The first sphere the ray enters above the base and the one behind it, or the
                // sphere it passes closest
                float tHit = 1e30;
                float tSecond = 1e30;
                int first = 0;
                int second = 0;
                float miss = 1e30;
                float tMiss = tEnter;
                int nearest = 0;
                for (int s = 0; s < CLOUD_TABLE_SPHERES; s++) {
                    vec4 sphere = tableClouds[index].spheres[s];
                    vec3 oc = sphere.xyz - o;
                    float tc = dot(oc, rayDir);
                    float h2 = sphere.w * sphere.w - (dot(oc, oc) - tc * tc);
                    float h = sqrt(max(h2, 0.0));
                    float enter = max(tc - h, tEnter);
                    if (h2 > 0.0 && enter < min(tc + h, tExit)) {
                        if (enter < tHit) {
                            tSecond = tHit;
                            second = first;
                            tHit = enter;
                            first = s;
                        } else if (enter < tSecond) {
                            tSecond = enter;
                            second = s;
                        }
                    } else {
                        float tNear = clamp(tc, tEnter, tExit);
                        float m = length(oc - rayDir * tNear) - sphere.w;
                        if (m < miss) {
                            miss = m;
                            tMiss = tNear;
                            nearest = s;
                        }
                    }
                }

                // The point on the surface the ray meets, or passes closest
                vec3 normal;
                float crease = 1.0;
                bool hit = tHit < 1e30;
                if (hit) {
                    vec4 sphere = tableClouds[index].spheres[first];
                    vec3 p = o + rayDir * tHit;
                    bool onBase = tHit <= tEnter;
                    normal = onBase ? vec3(0.0, -1.0, 0.0) : (p - sphere.xyz) / sphere.w;
                    // A sphere the ray enters just behind rounds the normal off towards its own,
                    // and darkens the crease between them
                    float w = onBase ? 0.0 : exp(-(tSecond - tHit) / (0.05 * R));
                    if (w > 0.01) {
                        sphere = tableClouds[index].spheres[second];
                        normal = normalize(normal + w * (o + rayDir * tSecond - sphere.xyz) / sphere.w);
                        crease = 1.0 - w;
                    }
                    miss = 0.0;

                    // Near the base, the edge between it and the puffs is rounded off: the ray goes
                    // on through the part of the puffs that is cut away there
                    float rounding = CUMULUS_BASE_ROUNDING * R;
                    if (p.y - boxMin.y < 2.0 * rounding) {
                        vec3 rounded;
                        float d = cumulusRounded(index, p, rounding, rounded);
                        if (d > 0.002 * R) {
                            float t = tHit;
                            miss = d;
                            for (int step = 0; step < CUMULUS_ROUNDING_STEPS && d > 0.002 * R && t < tExit; step++) {
                                t += d;
                                d = cumulusRounded(index, o + rayDir * t, rounding, rounded);
                                if (d < miss) {
                                    miss = d;
                                    tHit = t;
                                }
                            }
                            hit = d <= 0.002 * R;
                            miss = hit ? 0.0 : miss;
                            crease = 1.0;
                        }
                        // The normal of the rounded surface, also beside the edge: it changes
                        // without a step there
                        normal = rounded;
                    }
                } else {
                    tHit = tMiss;
                    normal = normalize(o + rayDir * tMiss - tableClouds[index].spheres[nearest].xyz);
                }
                vec3 pHit = o + rayDir * tHit - normal * miss;

                // Billows on the puffs: domes that bulge out of the outline and are shaded as bumps.
                // Billows of a few pixels would only flicker.
                float bulge = 0.0;
                if (sizePixels > 20.0 && miss < CUMULUS_BILLOW_REACH * R) {
                    vec3 q = (pHit - tableClouds[index].billowOrigin.xyz) / R;
                    vec4 billow = cloudBillow(q / 0.36);
                    vec3 slope = billow.xyz * (0.1 / 0.36);
                    bulge = 0.1 * billow.w;
                    float inCrease = smoothstep(0.0, 0.45, billow.w);
                    if (sizePixels > 70.0) {
                        // Turned, so the cells of the octaves do not line up
                        billow = cloudBillow(q.zxy / 0.13);
                        slope += billow.yzx * (0.032 / 0.13);
                        bulge += 0.032 * billow.w;
                        inCrease *= mix(0.6, 1.0, smoothstep(0.0, 0.45, billow.w));
                    }
                    normal = normalize(normal - (slope - normal * dot(slope, normal)));
                    crease *= mix(0.35, 1.0, inCrease);
                }
                // A soft edge of a pixel or two where the ray passes by
                float alpha = hit
                    ? 1.0
                    : smoothstep(max(0.012 * R, 1.5 * tHit * pixelAngle), 0.0, miss - bulge * R);
                // Faded out before the farthest clouds drawn, and while they shrink to a few pixels
                alpha *= 1.0 - smoothstep(0.75, 1.0, tHit / maxDist);
                alpha *= smoothstep(CUMULUS_MIN_PIXELS, 2.0 * CUMULUS_MIN_PIXELS, R / (tHit * pixelAngle));
                if (alpha > 0.0) {
                    vec3 color = shadeCumulus(index, pHit, normal, rayDir, crease);
                    color *= 1.0 + CLOUD_GRAIN * cloudGrain(pHit, tHit * pixelAngle);
                    // In the haze. `cloudsAlongRay` dissolves the clouds in it, all of a ray at once
                    color = mix(info.horizon_color.rgb, color, hazeTransmittance(info.haze, rayDir.y, tHit));
                    if (acc.a == 0.0) {
                        tFirst = tHit;
                    }
                    acc += (1.0 - acc.a) * vec4(color * alpha, alpha);
                    if (acc.a > 0.98) {
                        break;
                    }
                }
            }
        }

        float tCellEnd = min(tNext.x, tNext.y);
        if (tCellEnd >= t1) {
            break;
        }
        if (tNext.x < tNext.y) {
            cell.x += cellStep.x;
            tNext.x += tDelta.x;
        } else {
            cell.y += cellStep.y;
            tNext.y += tDelta.y;
        }
    }
    return acc;
}

/// All clouds along `rayDir` from `camWorld` between `tMin` and `tMax`, premultiplied.
/// `tFirst`: where the ray meets the first of them.
vec4 cloudsAlongRay(vec3 camWorld, vec3 rayDir, float tMin, float tMax, float pixelAngle, out float tFirst) {
    tFirst = tMax;
    if (info.clouds.x <= 0.001) {
        return vec4(0.0);
    }
    // In the table: the clouds drift with the wind, and the table wraps around like the clouds
    vec3 o = camWorld;
    o.xz = mod(o.xz + info.clouds.zw - vec2(tableOrigin.xy) + 0.5 * float(CLOUD_PERIOD), float(CLOUD_PERIOD))
        - 0.5 * float(CLOUD_PERIOD);
    o.y -= info.origin_offset.w;

    // The cumulus layers, the nearer one over the other
    float tCumulus = tMax;
    vec4 cumulus = vec4(0.0);
    vec4 farther = vec4(0.0);
    for (int layer = 0; layer < CUMULUS_LAYERS; layer++) {
        float start;
        vec4 clouds = cumulusClouds(layer, o, rayDir, tMin, tMax, pixelAngle, start);
        bool nearer = start < tCumulus;
        farther = nearer ? cumulus : clouds;
        cumulus = nearer ? clouds : cumulus;
        tCumulus = min(tCumulus, start);
        cumulus += (1.0 - cumulus.a) * farther;
    }
    // The haze dissolves them: far clouds low above the horizon disappear like the terrain in its
    // fog, instead of standing out white behind it. All clouds of the ray dissolve as much as the
    // first: a cloud hides the ones behind it, as long as it is seen itself.
    cumulus *= exp(-CLOUD_HAZE_FADE * hazeDepth(info.haze, rayDir.y, tCumulus));

    float tDeck;
    vec4 deck = cloudDeckLayer(camWorld, rayDir, tMin, min(tMax, CLOUD_DECK_MAX_DIST), pixelAngle, tDeck);
    tFirst = min(tCumulus, tDeck);
    return tCumulus < tDeck ? cumulus + (1.0 - cumulus.a) * deck : deck + (1.0 - deck.a) * cumulus;
}

void main() {
    vec2 frameSize = vec2(info.frame_size);
    ray_t viewRay = primary_ray_inv(
        frameSize,
        inUV * frameSize,
        info.camera.pos.xyz,
        info.camera.fovy,
        info.camera.viewInverse
    );
    vec3 rayDir = viewRay.direction;
    float pixelAngle = float(CLOUD_RESOLUTION_DIVISOR) * 2.0 * tan(info.camera.fovy * 0.5) / frameSize.y;

    // Where the scene hides all of the ray behind it, there is no need to look for clouds there:
    // where all frame pixels around this one have the scene (reversed depth, 0 is the sky), and it
    // is not so deep in the fog that the clouds behind it show through
    float tMax = 1e9;
    vec4 depths = textureGather(backDepthImage, inUV, 0);
    vec4 alphas = textureGather(previousComposition, inUV, 3);
    float farthest = min(min(depths.x, depths.y), min(depths.z, depths.w));
    float clearest = min(min(alphas.x, alphas.y), min(alphas.z, alphas.w));
    if (farthest > 0.0 && clearest > 1.0 - CLOUD_BEHIND_FOG) {
        float ct = tan(info.camera.fovy * 0.5);
        vec2 screenPos = (inUV * 2.0 - 1.0) * vec2(ct * (frameSize.x / frameSize.y), -ct);
        // A little farther: the frame's pixels are beside this one's ray
        tMax = 1.05 * info.camera.z_near / farthest * length(vec3(screenPos, -1.0));
    }

    vec3 camWorld = cloudWorldPos(info.camera.pos.xyz, info.origin_block, info.origin_offset);
    float tFirst;
    outClouds = cloudsAlongRay(camWorld, rayDir, 0.0, tMax, pixelAngle, tFirst);
    outDistance = outClouds.a > 0.0 ? tFirst : CLOUD_NO_DISTANCE;
}
