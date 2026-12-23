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
#include "liquid_sight.glsl"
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
/// How much faster than the haze hides the clouds' colors it dissolves them into the sky (used in `post_sky.frag`)
#define CLOUD_HAZE_FADE 2.5
/// Haze depth below which clouds stay fully opaque before dissolving into the distant sky
#define CLOUD_HAZE_FADE_START 0.35
/// Depth of the haze from which it has dissolved the clouds to less than a hundredth
#define CLOUD_HAZE_HIDDEN (CLOUD_HAZE_FADE_START + 4.6 / CLOUD_HAZE_FADE)
/// Clouds smaller than this many pixels (in radius) fade out
#define CUMULUS_MIN_PIXELS 3.0
/// Height above the flat bases up to which the direct light fades out, in radii
#define CUMULUS_BASE_EDGE 0.3
/// Radius of the rounded edge between the flat bases and the puffs, in radii
#define CUMULUS_BASE_ROUNDING 0.12
/// Most sphere-tracing steps through the billowed shell of a cumulus cloud
#define CUMULUS_MARCH_STEPS 48
/// Binary refinement steps once the ray enters the displaced cumulus surface
#define CUMULUS_REFINE_STEPS 4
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

/// Signed distance from `p` to cloud `index` of the table with the edges between its puffs and
/// its flat base rounded off with the radius `rounding`.
float cumulusBaseDistance(uint index, vec3 p, float rounding) {
    float nearestSphere = 1e30;
    for (int i = 0; i < CLOUD_TABLE_SPHERES; i++) {
        vec4 s = tableClouds[index].spheres[i];
        nearestSphere = min(nearestSphere, length(p - s.xyz) - s.w);
    }
    vec2 inside = vec2(nearestSphere, tableClouds[index].boxMin.y - p.y) + rounding;
    vec2 outside = max(inside, vec2(0.0));
    return length(outside) + min(max(inside.x, inside.y), 0.0) - rounding;
}

/// Outward normal and puff-crease factor at `p` on the rounded base shape of cloud `index`.
void cumulusBaseNormalAndCrease(uint index, vec3 p, float rounding, out vec3 normal, out float crease) {
    float base = tableClouds[index].boxMin.y;
    float R = tableClouds[index].boxMin.w;
    float d1 = 1e30;
    float d2 = 1e30;
    vec3 n1 = vec3(0.0, 1.0, 0.0);
    vec3 n2 = vec3(0.0, 1.0, 0.0);
    for (int i = 0; i < CLOUD_TABLE_SPHERES; i++) {
        vec4 s = tableClouds[index].spheres[i];
        vec3 toP = p - s.xyz;
        float len = length(toP);
        // Inside the sphere and above the base: both negative
        vec2 inside = vec2(len - s.w, base - p.y) + rounding;
        vec2 outside = max(inside, vec2(0.0));
        float d = length(outside) + min(max(inside.x, inside.y), 0.0) - rounding;
        if (d < d2) {
            vec2 weights = outside.x + outside.y > 0.0
                ? outside
                : vec2(inside.x > inside.y, inside.x <= inside.y);
            vec3 n = normalize(weights.x * toP / max(len, 1e-4) + weights.y * vec3(0.0, -1.0, 0.0));
            if (d < d1) {
                d2 = d1;
                n2 = n1;
                d1 = d;
                n1 = n;
            } else {
                d2 = d;
                n2 = n;
            }
        }
    }
    // Smooth the normal and darken the crease where two puffs meet, away from the flat base
    float baseMask = smoothstep(0.0, rounding, p.y - base);
    float w = baseMask * exp(-max(d2 - d1, 0.0) / (0.04 * R));
    normal = normalize(n1 + w * n2);
    crease = 1.0 - 0.85 * w;
}

/// Outward billow displacement (in blocks) at `p` on cloud `index`. Tapers smoothly to zero at
/// the flat condensation base so the base stays flat within the cloud's box.
float cumulusBillowDisp(uint index, vec3 p, float R, float base, float sizePixels) {
    float baseFade = smoothstep(0.0, 0.25 * R, p.y - base);
    if (baseFade <= 0.0) {
        return 0.0;
    }
    vec3 q = (p - tableClouds[index].billowOrigin.xyz) / R;
    float bulge = 0.1 * cloudBillow(q / 0.36).w;
    if (sizePixels > 70.0) {
        bulge += 0.032 * cloudBillow(q.zxy / 0.13).w;
    }
    return bulge * baseFade * R;
}

/// Direct light reaching `p` on cloud `index` past its other spheres (`lit`), and minimum
/// normalized optical thickness through the cloud's spheres along `toLight` or `rayDir` (`tau`,
/// in cloud radii) for backlighting and silver lining.
void cumulusLightPath(uint index, vec3 p, vec3 toLight, vec3 rayDir, out float lit, out float tau) {
    float R = tableClouds[index].boxMin.w;
    lit = 1.0;
    float depthLight = 0.0;
    float depthView = 0.0;
    for (int i = 0; i < CLOUD_TABLE_SPHERES; i++) {
        vec4 s = tableClouds[index].spheres[i];
        vec3 oc = s.xyz - p;
        float oc2 = dot(oc, oc);

        float tc = dot(oc, toLight);
        float d2 = oc2 - tc * tc;
        if (tc > 0.0) {
            float d = sqrt(max(d2, 0.0));
            lit = min(lit, smoothstep(0.55 * s.w, s.w, d));
        }
        float h2 = s.w * s.w - d2;
        if (h2 > 0.0) {
            float h = sqrt(h2);
            depthLight += max(tc + h, 0.0) - max(tc - h, 0.0);
        }

        float tv = dot(oc, rayDir);
        float hv2 = s.w * s.w - (oc2 - tv * tv);
        if (hv2 > 0.0) {
            float hv = sqrt(hv2);
            depthView += max(tv + hv, 0.0) - max(tv - hv, 0.0);
        }
    }
    tau = min(depthLight, depthView) / R;
}

/// Painted look: white where the light falls, light blue-grey shade lit by the sky, darker creases
/// between the puffs and flat bases, and a bright silver lining at thin backlit edges.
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
    float sunVisibility = smoothstep(-0.05, 0.1, toLight.y) * (1.0 - 0.8 * deck);
    float sunlit;
    float tau;
    cumulusLightPath(index, p, toLight, rayDir, sunlit, tau);
    float lit = sunlit * sunVisibility;
    // The base is in the shade of the cloud, and the flanks pass over into it
    lit *= smoothstep(0.0, CUMULUS_BASE_EDGE * R, p.y - base);

    // Thin silhouette edges transmit forward-scattered sunlight even when the cloud body itself
    // is backlit; thick cores directly in front of the sun read deeper in contrast.
    float thinEdge = exp(-3.8 * tau);
    float sunCos = max(dot(rayDir, toLight), 0.0);
    float backlit = pow(sunCos, 4.0) * sunVisibility;

    // Sky light from above, more of it on the high parts; the shade leans to blue, which sets off
    // the white. Light scattered inside the cloud keeps the shade bright.
    float up = n.y * 0.5 + 0.5;
    float height = clamp((p.y - base) / (top - base), 0.0, 1.0);
    vec3 shade = info.cloud_light.rgb * vec3(0.86, 1.0, 1.1) * (mix(0.8, 1.15, up) * mix(0.8, 1.0, sqrt(height)))
        + directLight * (0.15 * lit);
    shade *= 1.0 - 0.25 * (1.0 - thinEdge) * backlit;

    vec3 color = shade * mix(0.7, 1.0, crease) + directLight * (1.4 * diffuse * lit * mix(0.85, 1.0, crease));

    // Silver lining: forward scattering through thin outer cloud edges facing the sun, plus a
    // subtle sunlit rim elsewhere
    float forward = 0.55 * pow(sunCos, 6.0) + 2.8 * pow(sunCos, 24.0);
    float rim = pow(1.0 - abs(dot(n, rayDir)), 2.0);
    color += directLight * (
        thinEdge * forward * mix(0.35, 1.0, rim) * sunVisibility
        + 0.04 * rim * lit
    );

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
                bool hasBillows = sizePixels > 20.0;
                float reach = hasBillows ? CUMULUS_BILLOW_REACH * R : 0.0;
                float aaPad = max(0.008 * R, 2.0 * tEnter * pixelAngle);

                // Tight ray interval across the inflated spheres (including billow reach + AA edge)
                float tStart = 1e30;
                float tEnd = -1e30;
                for (int s = 0; s < CLOUD_TABLE_SPHERES; s++) {
                    vec4 sphere = tableClouds[index].spheres[s];
                    float rad = sphere.w + reach + aaPad;
                    vec3 oc = sphere.xyz - o;
                    float tc = dot(oc, rayDir);
                    float h2 = rad * rad - (dot(oc, oc) - tc * tc);
                    if (h2 > 0.0) {
                        float h = sqrt(h2);
                        float enter = max(tc - h, tEnter);
                        float exit = min(tc + h, tExit);
                        if (enter < exit) {
                            tStart = min(tStart, enter);
                            tEnd = max(tEnd, exit);
                        }
                    }
                }

                if (tStart < tEnd) {
                    float rounding = CUMULUS_BASE_ROUNDING * R;
                    float stepFactor = sizePixels > 70.0 ? 0.48 : (hasBillows ? 0.58 : 1.0);
                    float t = tStart;
                    float tPrev = tStart;
                    float minF = 1e30;
                    float tBest = tStart;
                    bool hit = false;

                    // Sphere-trace the actual 3D surface F(p) = dBase(p) - bulge(p) = 0
                    for (int step = 0; step < CUMULUS_MARCH_STEPS && t <= tEnd; step++) {
                        float minStep = max(0.003 * R, 0.6 * t * pixelAngle);
                        vec3 p = o + rayDir * t;
                        float dBase = cumulusBaseDistance(index, p, rounding);
                        if (hasBillows && dBase > reach + minStep) {
                            // Outside the billow shell: skip straight into it without touching minF
                            tPrev = t;
                            t += max(dBase - reach, 2.0 * minStep);
                            continue;
                        }
                        float disp = hasBillows ? cumulusBillowDisp(index, p, R, boxMin.y, sizePixels) : 0.0;
                        float f = dBase - disp;
                        if (f <= 0.0) {
                            hit = true;
                            // Refine the sign change to sub-pixel precision
                            if (step > 0 && t > tPrev) {
                                float lo = tPrev;
                                float hi = t;
                                for (int r = 0; r < CUMULUS_REFINE_STEPS; r++) {
                                    float mid = 0.5 * (lo + hi);
                                    vec3 pm = o + rayDir * mid;
                                    float fm = cumulusBaseDistance(index, pm, rounding)
                                        - (hasBillows ? cumulusBillowDisp(index, pm, R, boxMin.y, sizePixels) : 0.0);
                                    if (fm <= 0.0) {
                                        hi = mid;
                                    } else {
                                        lo = mid;
                                    }
                                }
                                tBest = 0.5 * (lo + hi);
                            } else {
                                tBest = t;
                            }
                            minF = 0.0;
                            break;
                        }
                        if (f < minF) {
                            minF = f;
                            tBest = t;
                        }
                        tPrev = t;
                        t += max(f * stepFactor, minStep);
                    }

                    float aaWidth = max(0.004 * R, 1.5 * tBest * pixelAngle);
                    float alpha = hit ? 1.0 : smoothstep(aaWidth, 0.0, minF);
                    // Faded out before the farthest clouds drawn, and while they shrink to a few pixels
                    alpha *= 1.0 - smoothstep(0.75, 1.0, tBest / maxDist);
                    alpha *= smoothstep(CUMULUS_MIN_PIXELS, 2.0 * CUMULUS_MIN_PIXELS, R / (tBest * pixelAngle));
                    if (alpha > 0.0) {
                        vec3 pHit = o + rayDir * tBest;
                        vec3 normal;
                        float crease;
                        cumulusBaseNormalAndCrease(index, pHit, rounding, normal, crease);

                        // Billow surface shading (bumps and creases) on the actual 3D surface
                        if (hasBillows) {
                            vec3 q = (pHit - tableClouds[index].billowOrigin.xyz) / R;
                            vec4 billow = cloudBillow(q / 0.36);
                            vec3 slope = billow.xyz * (0.1 / 0.36);
                            float inCrease = smoothstep(0.0, 0.45, billow.w);
                            if (sizePixels > 70.0) {
                                // Turned, so the cells of the octaves do not line up
                                billow = cloudBillow(q.zxy / 0.13);
                                slope += billow.yzx * (0.032 / 0.13);
                                inCrease *= mix(0.6, 1.0, smoothstep(0.0, 0.45, billow.w));
                            }
                            normal = normalize(normal - (slope - normal * dot(slope, normal)));
                            crease *= mix(0.35, 1.0, inCrease);
                        }

                        vec3 color = shadeCumulus(index, pHit, normal, rayDir, crease);
                        color *= 1.0 + CLOUD_GRAIN * cloudGrain(pHit, tBest * pixelAngle);
                        // In the haze: `post_sky.frag` dissolves far hazy clouds after sun occlusion
                        color = mix(info.horizon_color.rgb, color, hazeTransmittance(info.haze, rayDir.y, tBest));
                        if (acc.a == 0.0) {
                            tFirst = tBest;
                        }
                        acc += (1.0 - acc.a) * vec4(color * alpha, alpha);
                        if (acc.a > 0.98) {
                            break;
                        }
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
    // Keep the clouds' true opacity here; `post_sky.frag` uses it to occlude the sun, moon and
    // god rays before dissolving far hazy clouds into the horizon sky.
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
    if (info.camera_liquid.x > 0.0 && skyClearness(clearest) <= 0.0) {
        // The surface of the liquid mirrors what is in it
        outClouds = vec4(0.0);
        outDistance = CLOUD_NO_DISTANCE;
        return;
    }
    if (farthest > 0.0 && clearest > 1.0 - CLOUD_BEHIND_FOG) {
        float ct = tan(info.camera.fovy * 0.5);
        vec2 screenPos = (inUV * 2.0 - 1.0) * vec2(ct * (frameSize.x / frameSize.y), -ct);
        // A little farther: the frame's pixels are beside this one's ray
        tMax = 1.05 * info.camera.z_near / farthest * length(vec3(screenPos, -1.0));
    }

    vec3 camWorld = cloudWorldPos(info.camera.pos.xyz, info.origin_block, info.origin_offset);
    float tFirst;
    if (info.camera_liquid.x > 0.0) {
        rayDir = skyDirection(info, rayDir);
        pixelAngle *= SKY_BLUR;
    }
    outClouds = cloudsAlongRay(camWorld, rayDir, 0.0, tMax, pixelAngle, tFirst);
    outDistance = outClouds.a > 0.0 ? tFirst : CLOUD_NO_DISTANCE;
}
