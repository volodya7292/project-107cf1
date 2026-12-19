#version 450
#extension GL_GOOGLE_include_directive : require
#include "../../../../engine/shaders/sky.glsl"

layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outAlbedo;

layout(binding = 0) uniform sampler2D previousComposition;
layout(binding = 1) uniform sampler2D backPositionImage;
layout(binding = 2) uniform sampler2D backDepthImage;

layout(binding = 3, scalar) uniform FrameInfoBlock {
    FrameInfo info;
};

#include "../../../../engine/shaders/clouds.glsl"

/// Elevation (radians) of the cloud base above a distant lightning strike.
#define BOLT_TOP 0.3

/// Distance up to which clouds are drawn, in blocks: they fade out before it, so the far ones do
/// not crowd into a band of specks at the horizon.
#define CLOUD_MAX_DIST 1000.0
/// Fog amount of the scene from which the clouds behind it show through: only the nearly invisible
/// scene at the end of the view distance fades into the sky with the clouds
#define CLOUD_BEHIND_FOG 0.9
/// Most cumulus cells a ray passes, in the layer with the smallest cells
#define CUMULUS_MAX_CELLS 36
/// Most tracing steps for one cloud, and for all clouds of a layer along a ray
#define CUMULUS_MAX_STEPS 28
#define CUMULUS_STEP_BUDGET 64
/// Clouds smaller than this many pixels (in radius) fade out; above CUMULUS_DETAIL_PIXELS, their
/// small puffs and bulges are drawn
#define CUMULUS_MIN_PIXELS 3.0
#define CUMULUS_DETAIL_PIXELS 20.0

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
    float density = cloudDensity(p, info.clouds, octaves) * deck;
    if (density <= 0.0) {
        return vec4(0.0);
    }

    // Lit through the deck: less where it is thick towards the light. From above, it is lit directly.
    vec3 toLight = info.light_dir.xyz;
    vec2 towards = toLight.xz / max(length(toLight.xz), 1e-3);
    float towardsLight = cloudDensity(p + towards * 80.0, info.clouds, min(octaves, 3)) * deck;
    float direct = rayDir.y > 0.0 ? exp(-1.6 * (0.4 * density + towardsLight)) : 1.0;
    direct *= max(toLight.y + 0.1, 0.0);

    vec3 color = info.cloud_light.rgb * (1.15 - 0.35 * density)
        + info.light_color.rgb * (info.cloud_light.a * 0.9 * direct);
    // Rain clouds are grey and storm clouds dark, most where they are thick
    color *= 1.0 - 0.7 * info.clouds.y * density;
    vec3 grainPos = vec3(p.x, camWorld.y + rayDir.y * t, p.y) + vec3(info.clouds.z, 0.0, info.clouds.w);
    color *= 1.0 + CLOUD_GRAIN * cloudGrain(grainPos, t * pixelAngle / max(abs(rayDir.y), 0.02));
    color = mix(info.horizon_color.rgb, color, hazeTransmittance(info.haze, rayDir.y, t));

    float alpha = density * smoothstep(0.0, 0.04, abs(rayDir.y))
        * (1.0 - smoothstep(0.5, 1.0, t / CLOUD_MAX_DIST));
    return vec4(color * alpha, alpha);
}

/// Normal of cumulus `c` at `p`: the gradient of its field, from four samples.
vec3 cumulusNormal(vec3 p, Cumulus c, int level) {
    float e = 0.03 * c.radius;
    const vec2 k = vec2(1.0, -1.0);
    return normalize(
        k.xyy * cumulusDistance(p + k.xyy * e, c, level)
        + k.yyx * cumulusDistance(p + k.yyx * e, c, level)
        + k.yxy * cumulusDistance(p + k.yxy * e, c, level)
        + k.xxx * cumulusDistance(p + k.xxx * e, c, level)
    );
}

/// Painted look: bright tops in the light, blue-grey sides lit by the sky, darker flat bases, and a
/// bright lining at the edges facing the sun.
vec3 shadeCumulus(vec3 p, vec3 rayDir, Cumulus c, int level) {
    vec3 n = cumulusNormal(p, c, level);
    vec3 toLight = info.light_dir.xyz;
    vec3 directLight = info.light_color.rgb * info.cloud_light.a;
    float R = c.radius;
    float deck = cloudDeck(info.clouds);

    // A soft, wide terminator, as in painted clouds
    float diffuse = clamp((dot(n, toLight) + 0.5) / 1.5, 0.0, 1.0);
    diffuse *= diffuse;
    // Puffs between this point and the light shade it
    float behind = smoothstep(0.0, -0.3 * R, cumulusDistance(p + toLight * (0.35 * R), c, CUMULUS_SHAPE))
        + smoothstep(0.0, -0.3 * R, cumulusDistance(p + toLight * (0.8 * R), c, CUMULUS_SHAPE));
    float lit = (1.0 - 0.4 * behind) * smoothstep(-0.05, 0.1, toLight.y) * (1.0 - 0.8 * deck);

    // Creases between the puffs get less sky light
    float creaseDist = 0.15 * R;
    float crease = clamp(cumulusDistance(p + n * creaseDist, c, level) / creaseDist, 0.0, 1.0);
    float skyVisible = mix(0.5, 1.0, crease);
    // Sky light from above; the sides and the base away from it are a darker, bluer grey, which
    // sets off the bright tops
    float up = n.y * 0.5 + 0.5;
    vec3 shadeTint = mix(vec3(0.82, 0.9, 1.08), vec3(1.0), up);
    vec3 skyLight = info.cloud_light.rgb * mix(0.5, 1.25, up) * shadeTint;
    float baseShade = mix(0.6, 1.0, smoothstep(c.base, c.base + 0.8 * CUMULUS_FLATNESS * R, p.y));

    vec3 color = skyLight * skyVisible * baseShade + directLight * diffuse * lit * 1.15;

    // Thin edges glow when the sun is behind them
    float sunward = pow(max(dot(rayDir, toLight), 0.0), 6.0);
    float rim = pow(1.0 - abs(dot(n, rayDir)), 3.0);
    color += directLight * rim * (0.25 + 1.5 * sunward) * lit;

    // Rain clouds are grey and storm clouds dark, most at their bases
    color *= 1.0 - info.clouds.y * mix(0.75, 0.45, smoothstep(c.base, c.base + CUMULUS_FLATNESS * R, p.y));
    return color;
}

/// The cumulus clouds of `layer` along `rayDir` from `ro` between `tMin` and `tMax`, premultiplied,
/// front to back. `tFirst`: where the ray meets the first of them.
vec4 cumulusClouds(int layer, vec3 ro, vec3 rayDir, float tMin, float tMax, float pixelAngle, out float tFirst) {
    tFirst = tMax;
    vec4 acc = vec4(0.0);
    float base = info.origin_offset.w;
    float top = base + CUMULUS_MAX_TOPS[layer];
    float cellSize = CUMULUS_CELLS[layer];

    // The part of the ray within the height of the clouds
    float t0 = tMin;
    float t1 = tMax;
    if (abs(rayDir.y) > 1e-5) {
        float ta = (base - 8.0 - ro.y) / rayDir.y;
        float tb = (top - ro.y) / rayDir.y;
        t0 = max(min(ta, tb), tMin);
        t1 = min(max(ta, tb), tMax);
    } else if (ro.y < base - 8.0 || ro.y > top) {
        return acc;
    }
    if (t0 >= t1) {
        return acc;
    }

    // The clouds drift with the wind
    vec3 o = ro;
    o.xz += info.clouds.zw;

    // Through the cells along the ray: each cloud lies within its cell, so they come front to back
    vec2 dir = rayDir.xz;
    vec2 start = o.xz + dir * t0;
    ivec2 cell = ivec2(floor(start / cellSize));
    ivec2 cellStep = ivec2(dir.x >= 0.0 ? 1 : -1, dir.y >= 0.0 ? 1 : -1);
    vec2 invDir = 1.0 / max(abs(dir), vec2(1e-6));
    vec2 tDelta = cellSize * invDir;
    vec2 boundary = (vec2(cell) + max(vec2(cellStep), vec2(0.0))) * cellSize;
    vec2 tNext = t0 + abs(boundary - start) * invDir;

    // Distances in the unsquashed layout of the clouds, divided by this, are safe steps along the ray
    float stretch = length(vec3(rayDir.x, rayDir.y / CUMULUS_FLATNESS, rayDir.z));

    int steps = 0;
    for (int i = 0; i < CUMULUS_MAX_CELLS; i++) {
        Cumulus c;
        if (cumulusOfCell(layer, cell, info.clouds, base, c)) {
            // The part of the ray in the cloud's box
            vec3 inv = 1.0 / rayDir;
            vec3 ta = (c.boxMin - o) * inv;
            vec3 tb = (c.boxMax - o) * inv;
            vec3 tLow = min(ta, tb);
            vec3 tHigh = max(ta, tb);
            float tEnter = max(max(max(tLow.x, tLow.y), tLow.z), t0);
            float tExit = min(min(min(tHigh.x, tHigh.y), tHigh.z), t1);

            // How large the cloud is on screen, in pixels: smaller ones would only flicker, and
            // the small puffs only matter on large ones
            float sizePixels = c.radius / (max(tEnter, 1.0) * pixelAngle);
            if (tEnter < tExit && sizePixels > CUMULUS_MIN_PIXELS) {
                bool detail = sizePixels > CUMULUS_DETAIL_PIXELS;
                cumulusPuffs(c, false);
                float R = c.radius;
                // Sphere tracing; the closest pass gives the soft edge where the ray misses. Far from
                // the cloud, its big puffs alone bound the distance to its small puffs.
                float t = tEnter;
                float minDist = 1e9;
                float tClosest = t;
                bool hit = false;
                bool puffed = false;
                for (int s = 0; s < CUMULUS_MAX_STEPS && steps < CUMULUS_STEP_BUDGET; s++) {
                    steps++;
                    vec3 p = o + rayDir * t;
                    float d = cumulusDistance(p, c, CUMULUS_SHAPE) / stretch;
                    float advance = 0.9 * d;
                    if (detail) {
                        if (d > 0.45 * R) {
                            advance = d - CUMULUS_PUFF_REACH * R / stretch;
                        } else {
                            if (!puffed) {
                                puffed = true;
                                cumulusSubPuffs(c);
                            }
                            d = cumulusDistance(p, c, CUMULUS_PUFFED) / stretch;
                            advance = 0.85 * d;
                        }
                    }
                    float pixel = t * pixelAngle;
                    if (d < minDist) {
                        minDist = d;
                        tClosest = t;
                    }
                    if (d < max(0.5 * pixel, 0.004 * R)) {
                        hit = true;
                        break;
                    }
                    // Rays grazing the surface would crawl along it in tiny steps
                    t += max(advance, max(0.5 * pixel, 0.025 * R));
                    if (t > tExit) {
                        break;
                    }
                }
                float tHit = hit ? t : tClosest;
                float fringe = max(0.06 * R, 1.5 * tHit * pixelAngle);
                float alpha = hit ? 1.0 : smoothstep(fringe, 0.0, minDist);
                // Faded out before the farthest clouds drawn, and while they shrink to a few pixels
                alpha *= 1.0 - smoothstep(0.5, 1.0, tHit / CLOUD_MAX_DIST);
                alpha *= smoothstep(CUMULUS_MIN_PIXELS, 2.0 * CUMULUS_MIN_PIXELS, R / (tHit * pixelAngle));
                if (alpha > 0.0) {
                    vec3 pHit = o + rayDir * tHit;
                    if (detail && !puffed) {
                        cumulusSubPuffs(c);
                    }
                    vec3 color = shadeCumulus(pHit, rayDir, c, detail ? CUMULUS_BULGED : CUMULUS_SHAPE);
                    color *= 1.0 + CLOUD_GRAIN * cloudGrain(pHit, tHit * pixelAngle);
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
        if (steps >= CUMULUS_STEP_BUDGET) {
            break;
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
    if (info.clouds.x <= 0.001 || tMin >= CLOUD_MAX_DIST) {
        return vec4(0.0);
    }
    tMax = min(tMax, CLOUD_MAX_DIST);
    // The layers, put over each other in the order the ray meets them
    vec4 layers[CUMULUS_LAYERS + 1];
    float starts[CUMULUS_LAYERS + 1];
    for (int layer = 0; layer < CUMULUS_LAYERS; layer++) {
        layers[layer] = cumulusClouds(layer, camWorld, rayDir, tMin, tMax, pixelAngle, starts[layer]);
    }
    layers[CUMULUS_LAYERS] = cloudDeckLayer(camWorld, rayDir, tMin, tMax, pixelAngle, starts[CUMULUS_LAYERS]);
    for (int i = 0; i <= CUMULUS_LAYERS; i++) {
        tFirst = min(tFirst, starts[i]);
    }
    vec4 result = vec4(0.0);
    for (int i = 0; i <= CUMULUS_LAYERS; i++) {
        int nearest = 0;
        for (int j = 1; j <= CUMULUS_LAYERS; j++) {
            if (starts[j] < starts[nearest]) {
                nearest = j;
            }
        }
        result += (1.0 - result.a) * layers[nearest];
        starts[nearest] = 1e30;
    }
    return result;
}

float boltNoise(float x) {
    float i = floor(x);
    float a = fract(sin(i * 127.1) * 43758.5453);
    float b = fract(sin((i + 1.0) * 127.1) * 43758.5453);
    // Linear: the bolt zigzags
    return mix(a, b, fract(x)) * 2.0 - 1.0;
}

/// A lightning bolt from the clouds down to the horizon, seen along `rayDir`.
vec3 lightningBolt(vec3 rayDir, float pixelAngle) {
    float brightness = info.lightning.w;
    float elevation = asin(clamp(rayDir.y, -1.0, 1.0));
    if (brightness <= 0.0 || elevation < -0.02 || elevation > BOLT_TOP) {
        return vec3(0.0);
    }
    float seed = info.lightning.z;
    float u = elevation / BOLT_TOP;
    float jag = 0.0;
    float amplitude = 0.03;
    float frequency = 5.0;
    for (int i = 0; i < 4; i++) {
        jag += boltNoise(u * frequency + seed * 37.0 + float(i) * 11.3) * amplitude;
        amplitude *= 0.5;
        frequency *= 2.3;
    }
    float azimuth = atan(rayDir.z, rayDir.x);
    float offset = azimuth - (info.lightning.y + jag);
    offset = mod(offset + M_PI, 2.0 * M_PI) - M_PI;
    float d = abs(offset) * cos(elevation);

    float width = max(0.0012, pixelAngle * 0.7);
    float core = exp(-(d * d) / (width * width));
    float glow = exp(-d / 0.03) * 0.12;
    float fade = smoothstep(BOLT_TOP, BOLT_TOP - 0.04, elevation);
    return vec3(0.85, 0.9, 1.0) * (core * 20.0 + glow * 2.0) * brightness * fade;
}

void main() {
    vec4 backAlbedo = texture(previousComposition, inUV);
    float backDepth = texture(backDepthImage, inUV).r;

    vec2 frameSize = vec2(info.frame_size);
    ray_t viewRay = primary_ray_inv(
        frameSize,
        inUV * frameSize,
        info.camera.pos.xyz,
        info.camera.fovy,
        info.camera.viewInverse
    );
    vec3 rayDir = viewRay.direction;
    float pixelAngle = 2.0 * tan(info.camera.fovy * 0.5) / frameSize.y;

    // Distance to the scene along the ray (reversed depth, 0 is the sky)
    float sceneDist = 1e9;
    if (backDepth > 0.0) {
        float ct = tan(info.camera.fovy * 0.5);
        vec2 screenPos = (inUV * 2.0 - 1.0) * vec2(ct * (frameSize.x / frameSize.y), -ct);
        sceneDist = info.camera.z_near / backDepth * length(vec3(screenPos, -1.0));
    }

    // Clouds in front of the scene, or of the sky
    vec3 camWorld = cloudWorldPos(info.camera.pos.xyz, info.origin_block, info.origin_offset);
    float tCloud;
    vec4 cloud = cloudsAlongRay(camWorld, rayDir, 0.0, sceneDist, pixelAngle, tCloud);

    // The fog lets the scene fade into the sky without the clouds behind it, so the scene hides
    // them. Only where the scene disappears at the end of the view distance, they show through:
    // there, the sky around the scene has them.
    vec4 cloudBehind = vec4(0.0);
    float behindVisibility = backDepth > 0.0 ? smoothstep(CLOUD_BEHIND_FOG, 1.0, 1.0 - backAlbedo.a) : 0.0;
    if (behindVisibility > 0.0) {
        float tBehind;
        cloudBehind = behindVisibility
            * cloudsAlongRay(camWorld, rayDir, sceneDist, CLOUD_MAX_DIST, pixelAngle, tBehind);
    }

    vec3 skyColor = vec3(0.0);
    if (backAlbedo.a < 0.9999) {
        // info.main_light_dir points FROM sun TOWARD ground (see sky.glsl: get_incident_light(ray, -sun_dir))
        vec3 sunDir = normalize(-info.main_light_dir.xyz);
        float sunCos = max(dot(rayDir, sunDir), 0.0);

        // Atmospheric horizon color, also the color of the fog; it follows the time of day
        vec3 horizonColor = info.horizon_color.rgb;
        // Clouds in front of the sky are part of it; in front of the scene, they cover it below
        vec4 skyCloud = backDepth > 0.0 ? cloudBehind : cloud;

        if (rayDir.y >= 0.0) {
            vec3 skyCol = calculateSkyFromRay(
                info.camera.pos.xyz,
                rayDir,
                info.main_light_dir.xyz
            );
            skyCol = clamp(skyCol, vec3(0.0), vec3(15.0)) + info.night_sky.rgb;

            // Solid geometry in front of the sun blocks the direct solar disc while still receiving
            // atmospheric fog; once fully behind fog (backAlbedo.a == 0), the sky is unobscured.
            float sunOcclusion = backDepth > 0.0 ? clamp(backAlbedo.a * 4.0, 0.0, 1.0) : 0.0;

            // Crisp warm sun disc and soft solar corona
            float aboveHorizon = smoothstep(0.0, 0.04, rayDir.y);
            float sunDisc = smoothstep(0.9992, 0.99975, sunCos) * (1.0 - sunOcclusion);
            float safeSunCos = max(sunCos, 1e-4);
            float sunInnerHalo = pow(safeSunCos, 96.0) * 0.65 * (1.0 - sunOcclusion * 0.7);
            float sunOuterGlow = pow(safeSunCos, 10.0) * 0.18;
            vec3 sunContribution = (
                sunDisc * vec3(10.0, 8.8, 6.8)
                + sunInnerHalo * vec3(1.0, 0.92, 0.75)
                + sunOuterGlow * vec3(1.0, 0.85, 0.62)
            ) * aboveHorizon * info.sun_tint.rgb;
            skyCol += sunContribution;

            // The moon, opposite of the sun
            float moonCos = dot(rayDir, -sunDir);
            float moonDisc = smoothstep(0.99955, 0.9998, moonCos) * (1.0 - sunOcclusion);
            float moonGlow = pow(max(moonCos, 1e-4), 64.0) * 0.08;
            skyCol += (moonDisc * vec3(1.6, 1.7, 1.9) + moonGlow * vec3(0.5, 0.6, 0.9)) * aboveHorizon * info.night_sky.a;

            // The haze, all of it along rays to the sky: thickest towards the horizon
            float skyHaze = 1.0 - hazeTransmittanceToSky(info.haze, rayDir.y);
            skyCol = mix(skyCol, horizonColor, skyHaze);

            // Clouds in front of the sky, the sun and the moon (in the haze up to them), and
            // lightning below them
            skyCol = skyCol * (1.0 - skyCloud.a) + skyCloud.rgb;
            skyColor = skyCol + lightningBolt(rayDir, pixelAngle) * (1.0 - skyHaze);
        } else {
            // Atmospheric mist below the horizon: continuous with `horizonColor` at rayDir.y = 0
            // and gently deeper downwards so distant fogged valleys blend seamlessly into the sky.
            float groundT = smoothstep(0.0, 1.0, clamp(-rayDir.y * 1.6, 0.0, 1.0));
            vec3 lowerMist = horizonColor * vec3(0.62, 0.65, 0.69);
            skyColor = mix(horizonColor, lowerMist, groundT);
            // Seen from above, the clouds lie over the mist, in the haze up to them
            skyColor = skyColor * (1.0 - skyCloud.a) + skyCloud.rgb;
        }
    }

    // Composite premultiplied scene (already in the haze and the edge fog of g_buffer_merge) over
    // sky: at `fog == 1.0` (`backAlbedo == 0`), distant geometry becomes bit-for-bit identical to sky.
    vec3 mainColor = skyColor * (1.0 - backAlbedo.a) + backAlbedo.rgb;

    // Clouds between the camera and the scene, in the haze up to them as in front of the sky
    float frontAlpha = 0.0;
    if (backDepth > 0.0) {
        frontAlpha = cloud.a;
        mainColor = mainColor * (1.0 - frontAlpha) + cloud.rgb;
    }

    // Alpha: how much of the pixel is open sky, for the sun rays
    float skyCovered = backDepth > 0.0 ? cloudBehind.a : cloud.a;
    outAlbedo = vec4(mainColor, (1.0 - backAlbedo.a) * (1.0 - skyCovered) * (1.0 - frontAlpha));
}
