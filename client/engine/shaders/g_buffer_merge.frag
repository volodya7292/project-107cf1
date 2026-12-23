#version 450
#extension GL_GOOGLE_include_directive : require
#include "g_buffer.glsl"

layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outMainColor;

/// Of `liquid_reflections.frag`
layout(binding = 10) uniform sampler2D liquidReflections;

/// Y of the normal of the solid surface at `pixel`.
float solidFacing(ivec2 pixel) {
    return sphericalAnglesToNormal(texelFetch(gNormal, pixel, 0).xy).y;
}

/// Through more blocks of liquid than this, the ground can hardly be seen.
#define CLEAR_LIQUID 12.0

/// Depth of the liquid with its surface at `surfaceY` around the point `bed` on its ground. The mean
/// of a few places, so the steps of the ground do not show as hard edges.
float smoothLiquidDepth(vec3 bed, float surfaceY) {
    const vec2 AROUND[8] = vec2[8](
        vec2(0.45, 0.0), vec2(-0.45, 0.0), vec2(0.0, 0.45), vec2(0.0, -0.45),
        vec2(0.65, 0.65), vec2(-0.65, 0.65), vec2(0.65, -0.65), vec2(-0.65, -0.65)
    );
    float depth = max(surfaceY - bed.y, 0.0);
    float sum = depth;
    for (int i = 0; i < 8; i++) {
        vec3 pixel = pixelOf(bed + vec3(AROUND[i].x, 0.0, AROUND[i].y));
        ivec2 coord = ivec2(pixel.xy);
        bool known = isInFrame(pixel.xy) && texelFetch(gDepth, coord, 0).r > 0.0;
        // Not what is far in front of or behind that place
        sum += known ? clamp(surfaceY - texelFetch(gPosition, coord, 0).y, depth - 2.0, depth + 2.0) : depth;
    }
    return max(sum / 9.0, 0.0);
}

/// Two random numbers in 0..1 for `cell`.
vec2 causticRandom(ivec2 cell) {
    uvec2 c = uvec2(cell);
    uint h = c.x * 0x8da6b343u ^ c.y * 0xd8163841u;
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    h ^= h >> 15;
    return vec2(h & 0xffffu, h >> 16) / 65535.0;
}

/// Net of light that the waves throw on the ground, 0..1: the borders between moving cells. They are
/// curved, and the light comes and goes along them, or they would look like cracks.
float causticNet(vec2 p, float time) {
    p += 0.13 * simplexPerlin2DDeriv(p * 0.6 + vec2(0.12, -0.10) * time).yz;
    p += 0.035 * simplexPerlin2DDeriv(p * 1.9 + vec2(-0.16, 0.14) * time).yz;
    float gathered = smoothstep(-0.55, 0.65, simplexPerlin2D(p * 0.8 + vec2(0.17, -0.13) * time));
    ivec2 cell = ivec2(floor(p));
    float nearest = 9.0;
    float second = 9.0;
    for (int i = 0; i < 9; i++) {
        ivec2 c = cell + ivec2(i % 3, i / 3) - 1;
        vec2 random = causticRandom(c);
        vec2 away = vec2(c) + 0.5 + 0.38 * sin(6.2831853 * random + time * (0.5 + 0.4 * random.yx)) - p;
        float d = dot(away, away);
        second = min(second, max(d, nearest));
        nearest = min(nearest, d);
    }
    nearest = sqrt(nearest);
    second = sqrt(second);
    float line = 1.0 - smoothstep(0.0, 0.16, second - nearest);
    return line * line * gathered;
}

/// How much of the direct light arrives at `pos` in a liquid with its surface at `surfaceY`, relative
/// to calm liquid. `dist`: distance of the camera, `facing`: how much of the surface there faces up.
float causticLight(vec3 pos, float facing, float surfaceY, float dist) {
    float depth = surfaceY - pos.y;
    float strength = smoothstep(0.1, 0.6, depth) * (1.0 - smoothstep(4.0, 14.0, depth))
        * (1.0 - smoothstep(16.0, 40.0, dist));
    // Stretched over walls, the net is only stripes
    strength *= mix(0.2, 1.0, max(facing, 0.0));
    if (strength <= 0.0 || info.light_dir.y <= 0.02) {
        return 1.0;
    }
    // Where the light came through the surface
    vec3 toLight = lightDirInLiquid(info.light_dir.xyz);
    vec3 entry = pos + toLight * (depth / toLight.y);
    vec2 net = liquidWavePos(entry, info.origin_block, info.origin_offset);
    // From above, the surface covers a part of the light
    float gain = info.camera_liquid.x > 0.0 ? 0.65 : 1.1;
    return 1.0 + (causticNet(net * 1.1, info.time) * gain - 0.05) * strength;
}

/// The reflection at `pixel` in `liquid_reflections.frag`, smooth between its larger pixels: a mean of
/// `width` x `width` of them. Its alpha is `NO_LIQUID` if none of them shows a liquid.
vec4 smoothReflection(vec2 pixel, int width) {
    vec2 place = pixel / float(REFLECTION_DIVISOR) - 0.5;
    ivec2 first = ivec2(round(place)) - width / 2;
    ivec2 last = textureSize(liquidReflections, 0) - 1;
    vec4 sum = vec4(0.0);
    float total = 0.0;
    for (int i = 0; i < width * width; i++) {
        ivec2 texel = first + ivec2(i % width, i / width);
        vec4 reflection = texelFetch(liquidReflections, clamp(texel, ivec2(0), last), 0);
        if (reflection.a == NO_LIQUID) {
            continue;
        }
        // A smooth bell that ends where the next pixels would begin to count
        vec2 away = (vec2(texel) - place) / (0.5 * float(width));
        vec2 bell = max(1.0 - away * away, 0.0);
        float weight = bell.x * bell.x * bell.y * bell.y;
        sum += vec4(reflection.rgb * reflection.a, reflection.a) * weight;
        total += weight;
    }
    if (total <= 0.0) {
        return vec4(0.0, 0.0, 0.0, NO_LIQUID);
    }
    // Single rays that slip through the leaves of a tree leave no holes
    return vec4(sum.rgb / max(sum.a, 1e-5), min(1.5 * sum.a / total, 1.0));
}

/// About how far behind the surface the things are that it reflects, in blocks. The further, the
/// more the waves shift them.
#define REFLECTED_DISTANCE 10.0

/// The normal with which `liquid` reflects. Mostly the swell: the ripples would tear reflections
/// into pieces, and further away into lines.
vec3 liquidMirrorNormal(LiquidPoint liquid) {
    vec2 wavePos = liquidWavePos(liquid.pos, info.origin_block, info.origin_offset);
    vec2 swell = liquidSwellSlope(wavePos, info.time, liquid.dist);
    float ripples = mix(0.35, 0.0, smoothstep(8.0, 40.0, liquid.dist));
    return liquidNormal(mix(swell, liquid.slope, ripples));
}

/// What the liquid at `pixel` reflects of the scene, bent by its waves. `dist`: distance of the camera.
vec4 wavyReflection(vec2 pixel, vec3 rayDir, vec3 mirrorNormal, float dist) {
    // The pixel at which a flat mirror shows what the wave reflects here
    vec3 dir = liquidReflectedDir(rayDir, mirrorNormal);
    vec2 bent = pixelOf(info.camera.pos.xyz + vec3(dir.x, -dir.y, dir.z) * 100.0).xy;
    vec2 shift = (bent - pixel) * (REFLECTED_DISTANCE / (REFLECTED_DISTANCE + dist));
    // Less where that is not on the liquid
    for (int i = 0; i < 3; i++) {
        vec4 reflection = smoothReflection(pixel + shift, 3);
        if (reflection.a != NO_LIQUID) {
            return reflection;
        }
        shift *= 0.4;
    }
    return vec4(0.0);
}

/// The surface of a liquid seen from inside of it: a window to the sky above, and around it a mirror
/// of what is in the liquid. `color`: the light that comes through the surface.
vec4 surfaceFromBelow(vec3 color, vec4 scene, float window) {
    vec3 mirror = mix(color * 0.7, scene.rgb * vec3(0.55, 0.85, 0.90), scene.a * 0.6);
    return vec4(mix(mirror, color * 1.3, window), mix(0.97, 0.35, window));
}

void main() {
    ivec2 coord = ivec2(gl_FragCoord.xy);
    uint coordIdx = info.frame_size.x * coord.y + coord.x;
    uint depthSliceSize = info.frame_size.x * info.frame_size.y;

    float fogStart = info.fog_distance.x;
    float fogEnd = info.fog_distance.y;
    bool fogged = fogEnd > 0.0;

    // Its length turns depths into distances along it, and its height change sets how much haze it
    // passes, which thins upwards
    PixelRay ray = pixelRay(coord);
    vec3 hazeColor = info.horizon_color.rgb;

    // The closest translucent layer. If it is the surface of a liquid, the ground below it is seen
    // through its waves, and the depth of the liquid sets how much of it.
    uint firstDepth = depthsArray[coordIdx];
    vec4 firstColor = firstDepth == FARTHEST_DEPTH_UINT ? vec4(0.0) : imageLoad(translucencyColorsArray, ivec3(coord, 0));
    bool isLiquid = firstColor.a >= LIQUID_SURFACE_ALPHA;
    bool fromBelow = isLiquid && unpackLiquidSurface(firstColor.a).from_below;
    LiquidPoint liquid;
    vec3 mirrorNormal;
    vec4 reflectedScene = vec4(0.0);
    float liquidPath = 0.0;
    // 1 where the ground is right behind the surface, as at the shore, and less the further it is
    float shore = 0.0;
    float sunlight = 1.0;
    ivec2 solidCoord = coord;
    if (isLiquid) {
        liquid = liquidPoint(ray, uintBitsToFloat(firstDepth));
        mirrorNormal = liquidMirrorNormal(liquid);
        // From below, the waves are already in it
        vec2 pixel = gl_FragCoord.xy;
        reflectedScene = fromBelow ? max(smoothReflection(pixel, 5), 0.0)
            : wavyReflection(pixel, ray.dir, mirrorNormal, liquid.dist);

        if (texelFetch(gDepth, coord, 0).r > 0.0) {
            vec3 bed = texelFetch(gPosition, coord, 0).xyz;
            float below = min(abs(liquid.pos.y - bed.y), 2.0);
            vec3 bent = pixelOf(bed - vec3(liquid.slope.x, 0.0, liquid.slope.y) * (0.5 * below));
            ivec2 bentCoord = ivec2(bent.xy);
            // Not something on this side of the surface
            if (isInFrame(bent.xy) && texelFetch(gDepth, bentCoord, 0).r > 0.0
                && (texelFetch(gPosition, bentCoord, 0).y > liquid.pos.y) == fromBelow) {
                solidCoord = bentCoord;
            }
        }
    }

    vec4 emission = texelFetch(gEmissive, solidCoord, 0);
    float solidDepth = texelFetch(gDepth, solidCoord, 0).r;
    float solidDist = surfaceDistance(solidDepth, ray.len);
    if (isLiquid && !fromBelow && solidDepth > 0.0) {
        vec3 bed = texelFetch(gPosition, solidCoord, 0).xyz;
        float depth = max(liquid.pos.y - bed.y, 0.0);
        // Along the line of sight
        liquidPath = max(solidDist - liquid.dist, 0.0);
        // Wider far away, where a few blocks are only a few pixels
        shore = exp(-liquidPath / min(2.0 + 0.2 * liquid.dist, 8.0));
        if (liquidPath < CLEAR_LIQUID) {
            float smoothDepth = smoothLiquidDepth(bed, liquid.pos.y);
            float smoothing = clamp(smoothDepth / max(depth, 0.1), 0.0, 2.0);
            liquidPath *= mix(smoothing, 1.0, smoothstep(0.7 * CLEAR_LIQUID, CLEAR_LIQUID, liquidPath));
        }
        sunlight = causticLight(bed, solidFacing(solidCoord), liquid.pos.y, solidDist);
    } else if (info.camera_liquid.x > 0.0 && solidDepth > 0.0) {
        vec3 pos = texelFetch(gPosition, solidCoord, 0).xyz;
        float surfaceY = info.camera.pos.y + info.camera_liquid.x;
        sunlight = causticLight(pos, solidFacing(solidCoord), surfaceY, solidDist);
    }
    vec4 solidColor = solidLight(solidCoord, sunlight);

    vec3 transpPremul = vec3(0.0);
    float transpVisAlpha = 0.0;
    float transpAlpha = 0.0;
    float lastOitDepth = 0.0;

    // Collect translucency front-to-back in premultiplied form, each layer in the haze and the fog
    // at its distance, so `post_sky.frag` fills the fogged remainder with exact sky color.
    // Each used layer is reset here for the next frame, which replaces clearing both arrays every frame.
    for (uint i = 0; i < OIT_N_CLOSEST_LAYERS; i++) {
        uint depthIdx = coordIdx + i * depthSliceSize;
        uint rawDepth = depthsArray[depthIdx];
        if (rawDepth == FARTHEST_DEPTH_UINT) {
            // The following layers do not contain any colors, stop the loop
            break;
        }
        lastOitDepth = uintBitsToFloat(rawDepth);
        float dist = surfaceDistance(lastOitDepth, ray.len);
        float vis = fogVisibility(dist, fogStart, fogEnd);
        float haze = fogged ? hazeTransmittance(info.haze, ray.dir.y, dist) : 1.0;
        vec4 nextColor = imageLoad(translucencyColorsArray, ivec3(coord, i));

        if (nextColor.a >= LIQUID_SURFACE_ALPHA) {
            LiquidSurface surface = unpackLiquidSurface(nextColor.a);
            float foam = surface.foam;
            nextColor.a = 0.94;
            if (i == 0 && fromBelow) {
                nextColor = surfaceFromBelow(nextColor.rgb, reflectedScene, liquidWindow(ray.dir, liquid.normal));
            } else if (i == 0) {
                float fresnel = liquidFresnel(mirrorNormal, -ray.dir) * (1.0 - foam);
                if (solidDepth > 0.0) {
                    // Clear turquoise in the shallows, calm blue in the depth
                    nextColor.a = mix(0.10, 0.94, 1.0 - exp(-liquidPath * 0.34));
                    vec3 shallow = nextColor.rgb * vec3(1.10, 1.24, 1.08);
                    nextColor.rgb = mix(shallow, nextColor.rgb, max(smoothstep(0.3, 3.2, liquidPath), foam));
                    nextColor.a = max(nextColor.a, foam);
                    // At the shore, the color of the liquid takes the place of reflections, which come
                    // in softly from there. At a flat angle it hides the ground; from above, where
                    // there would be little reflection, the shallows stay clear
                    nextColor.a = max(nextColor.a, min(3.0 * fresnel, 1.0) * shore);
                    fresnel *= 1.0 - shore;
                }

                float open = smoothstep(0.02, 0.2, surface.openness);
                vec3 dir = liquidReflectedDir(ray.dir, mirrorNormal);
                vec3 reflection = reflectedSky(info, dir) * max(surface.openness, 0.08) * open;
                reflection = mix(reflection, reflectedScene.rgb, reflectedScene.a);
                float share = fresnel * max(open, reflectedScene.a);
                // The reflection lies on the surface, also where the liquid itself is clear
                float alpha = share + nextColor.a * (1.0 - share);
                nextColor.rgb = (reflection * share + nextColor.rgb * nextColor.a * (1.0 - share)) / alpha;
                nextColor.a = alpha;
            }
            nextColor.a *= surface.presenceOpacity;
        }

        float weight = nextColor.a * (1.0 - transpAlpha);
        transpPremul += mix(hazeColor, nextColor.rgb, haze) * (weight * vis);
        transpVisAlpha += weight * vis;
        transpAlpha += weight;

        depthsArray[depthIdx] = FARTHEST_DEPTH_UINT;
        imageStore(translucencyColorsArray, ivec3(coord, i), vec4(0));
    }

    float effectiveDepth = solidDepth > 0.0 ? solidDepth : lastOitDepth;
    float effectiveSolidDist = surfaceDistance(effectiveDepth, ray.len);
    float solidVis = fogVisibility(effectiveSolidDist, fogStart, fogEnd);
    if (solidDepth > 0.0) {
        // Surfaces that are only partly there
        solidVis *= texelFetch(gPosition, solidCoord, 0).w;
    }
    float solidHaze = fogged ? hazeTransmittance(info.haze, ray.dir.y, effectiveSolidDist) : 1.0;

    // Liquid absorbs the light on its way to the bed and back, red first
    vec3 bedRgb = solidColor.rgb * exp(-liquidPath * vec3(0.46, 0.21, 0.12));

    // Combine solid albedo with un-clamped HDR emission, in the haze and the fog
    vec3 solidPremul = (bedRgb * solidColor.a + emission.rgb) * solidHaze
        + hazeColor * (solidColor.a * (1.0 - solidHaze));
    solidPremul *= solidVis;

    // Composite translucency over solid (premultiplied output; `1 - mainColor.a` is sky + fog)
    float solidRemain = 1.0 - transpAlpha;
    vec4 mainColor;
    mainColor.rgb = transpPremul + solidPremul * solidRemain;
    mainColor.a = transpVisAlpha + (solidColor.a * solidVis) * solidRemain;

    outMainColor = mainColor;
}
