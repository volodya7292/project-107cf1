#version 450
#extension GL_GOOGLE_include_directive : require
#include "g_buffer.glsl"

// What the surfaces of liquids reflect of the scene on screen, at a lower resolution than the frame.
// From above it is the clean image in a flat mirror; `g_buffer_merge.frag` bends it with the waves.

/// .rgb: color, .a: how much of the sky it covers, or `NO_LIQUID`
layout(location = 0) out vec4 outReflection;

/// Share of the screen's width past its left and right edge in which reflections continue with what
/// is at the edge.
#define REFLECTION_BESIDE 0.3

/// Sine of the angles between the view and the surface from which on reflections fade out, and at which
/// they are gone (5 and 15 degrees). There, near the camera, the surface turns the view by 30
/// degrees or more: what it reflects is often not on screen.
#define REFLECTION_FADE_BEGIN 0.09
#define REFLECTION_FADE_END 0.26

/// Whether something is known about the scene at the pixel of a reflected ray (see `pixelOf`).
bool isReflectable(vec3 pixel) {
    vec2 size = vec2(info.frame_size);
    return pixel.z > info.camera.z_near && pixel.y >= 0.0 && pixel.y < size.y
        && abs(pixel.x - 0.5 * size.x) < (0.5 + REFLECTION_BESIDE) * size.x;
}

ivec2 reflectedCoord(vec2 pixel) {
    return ivec2(clamp(pixel.x, 0.0, float(info.frame_size.x) - 1.0), pixel.y);
}

/// How far the scene at the pixel of `pos` is in front of it, in view depth; negative where it is
/// behind `pos` or the sky.
float coveredBy(vec3 pos, out vec3 pixel) {
    pixel = pixelOf(pos);
    if (!isReflectable(pixel)) {
        return -1.0;
    }
    float depth = texelFetch(gDepth, reflectedCoord(pixel.xy), 0).r;
    return depth > 0.0 ? pixel.z - info.camera.z_near / depth : -1.0;
}

/// Color of the scene at `pixel` as a liquid reflects it, and how much of the sky it covers: it
/// fades out where the screen ends.
vec4 reflectedPixel(vec2 pixel) {
    ivec2 coord = reflectedCoord(pixel);
    vec4 position = texelFetch(gPosition, coord, 0);
    vec3 color = solidLight(coord, 1.0).rgb + texelFetch(gEmissive, coord, 0).rgb;
    vec3 toHit = position.xyz - info.camera.pos.xyz;
    float dist = length(toHit);
    if (info.fog_distance.y > 0.0) {
        color = mix(info.horizon_color.rgb, color, hazeTransmittance(info.haze, toHit.y / dist, dist));
    }
    vec2 place = pixel / vec2(info.frame_size);
    float beside = max(abs(place.x - 0.5) - 0.5, 0.0) / REFLECTION_BESIDE;
    float fade = (1.0 - smoothstep(0.0, 1.0, beside)) * smoothstep(0.0, 0.10, min(place.y, 1.0 - place.y));
    return vec4(color, fade * position.w * fogVisibility(dist, info.fog_distance.x, info.fog_distance.y));
}

/// What a liquid at `origin` reflects of the scene on screen in the direction `dir`, like
/// `reflectedPixel`; alpha 0 if it is only the sky. What the ray passes behind may be thick or thin:
/// if the ray hits nothing else, it is taken to be `thickness` blocks thick.
vec4 reflectedScene(vec3 origin, vec3 dir, float thickness) {
    const int STEPS = 40;
    vec2 passed = vec2(-1.0);
    float before = 0.0;
    float t = 0.15;
    vec3 pixel;
    for (int i = 0; i < STEPS; i++) {
        float covered = coveredBy(origin + dir * t, pixel);
        if (!isReflectable(pixel)) {
            break;
        }
        float stepLength = t - before;
        if (covered > 0.0 && covered < 0.5 + 1.5 * stepLength) {
            float near = before;
            float far = t;
            vec3 hit = pixel;
            for (int k = 0; k < 6; k++) {
                float middle = (near + far) * 0.5;
                float there = coveredBy(origin + dir * middle, pixel);
                if (there > 0.0) {
                    far = middle;
                    covered = there;
                    hit = pixel;
                } else {
                    near = middle;
                }
            }
            if (covered < 0.4 + 0.05 * t) {
                return reflectedPixel(hit.xy);
            }
        }
        if (covered > 0.0 && covered < thickness && passed.x < 0.0) {
            passed = pixel.xy;
        }
        before = t;
        t += max(0.2, t * 0.15);
    }
    return passed.x < 0.0 ? vec4(0.0) : reflectedPixel(passed);
}

void main() {
    // The one in the middle of those that this one stands for
    ivec2 pixel = ivec2(gl_FragCoord.xy) * REFLECTION_DIVISOR + REFLECTION_DIVISOR / 2;
    pixel = min(pixel, ivec2(info.frame_size) - 1);
    outReflection = vec4(0.0, 0.0, 0.0, NO_LIQUID);

    uint depth = depthsArray[info.frame_size.x * pixel.y + pixel.x];
    if (depth == FARTHEST_DEPTH_UINT) {
        return;
    }
    float alpha = imageLoad(translucencyColorsArray, ivec3(pixel, 0)).a;
    if (alpha < LIQUID_SURFACE_ALPHA) {
        return;
    }
    outReflection = vec4(0.0);

    PixelRay ray = pixelRay(pixel);
    LiquidPoint liquid = liquidPoint(ray, uintBitsToFloat(depth));
    vec2 wavePos = liquidWavePos(liquid.pos, info.origin_block, info.origin_offset);
    if (unpackLiquidSurface(alpha).from_below) {
        if (liquidWindow(ray.dir, liquid.normal) < 1.0) {
            // Only the broad waves, as for the sky (`liquid_sight.glsl`)
            float farDist = max(liquid.dist, LIQUID_FINE_RIPPLES_END);
            vec3 dir = reflect(ray.dir, -liquidNormal(liquidWaveSlope(wavePos, info.time, farDist)));
            dir = normalize(vec3(dir.x, min(dir.y, -0.02), dir.z));
            outReflection = reflectedScene(liquid.pos - vec3(0.0, 0.05, 0.0), dir, 3.0);
        }
        return;
    }
    // Without the waves: they would send the rays of neighbouring pixels to different places
    const vec3 FLAT = vec3(0.0, 1.0, 0.0);
    float visible = 1.0 - smoothstep(REFLECTION_FADE_BEGIN, REFLECTION_FADE_END, -ray.dir.y);
    if (visible > 0.0) {
        vec3 dir = liquidReflectedDir(ray.dir, FLAT);
        // As thick as the crown of a tree: better than holes in the reflection of a forest
        outReflection = reflectedScene(liquid.pos + vec3(0.0, 0.05, 0.0), dir, 10.0);
        outReflection.a *= visible;
    }
}
