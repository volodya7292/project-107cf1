#version 450
#extension GL_GOOGLE_include_directive : require
#include "../../../../engine/shaders/common.glsl"

// Sun rays: the bright sky around the sun, blurred along the lines towards the sun. Where trees,
// mountains or clouds hide parts of it, the light falls through the gaps in rays.

layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outColor;

/// The scene over the sky; alpha: how much of each pixel is sky (`post_sky.frag`).
layout(binding = 0) uniform sampler2D previousComposition;
// Bound to every post process
layout(binding = 1) uniform sampler2D backPosition;
layout(binding = 2) uniform sampler2D backDepth;

layout(binding = 3, scalar) uniform FrameInfoBlock {
    FrameInfo info;
};

#define SAMPLES 48
/// Part of the way to the sun the samples cover.
#define REACH 0.92
/// Light lost per sample: gentle enough that gaps near a hidden sun carry full crepuscular rays.
#define DECAY 0.98
/// Direct sun-disc threshold above the ambient sky.
#define THRESHOLD 1.15
#define STRENGTH 0.46

/// Screen position (like `inUV`) of the direction `dir`; .z: in front of the camera (> 0).
vec3 screenPosOfDirection(vec3 dir) {
    vec3 v = mat3(info.camera.view) * dir;
    float ct = tan(info.camera.fovy * 0.5);
    float aspect = float(info.frame_size.x) / float(info.frame_size.y);
    // `primary_ray_inv` of `sky.glsl` backwards
    vec2 screenPos = v.xy / max(-v.z, 1e-4);
    vec2 clip = screenPos / vec2(ct * aspect, -ct);
    return vec3(clip * 0.5 + 0.5, -v.z);
}

void main() {
    vec4 color = texture(previousComposition, inUV);
    outColor = color;

    vec3 toSun = -info.main_light_dir.xyz;
    vec3 sun = screenPosOfDirection(toSun);
    // Faded out while the sun is behind the camera, far outside the screen or below the horizon
    vec2 outside = max(abs(sun.xy - 0.5) - 0.5, 0.0);
    float visible = smoothstep(0.0, 0.25, sun.z) * (1.0 - smoothstep(0.0, 0.55, length(outside)))
        * smoothstep(-0.02, 0.06, toSun.y);
    if (visible <= 0.0) {
        return;
    }

    float aspect = float(info.frame_size.x) / float(info.frame_size.y);
    vec2 aspectScale = vec2(aspect, 1.0);
    // Smooth radial envelope so rays never clip abruptly near the screen edges
    float pixelDist = length((inUV - sun.xy) * aspectScale);
    float radialFade = exp(-pixelDist * 1.15);

    vec2 step = (sun.xy - inUV) * (REACH / float(SAMPLES));
    // Per pixel offset of the samples: no bands, a fine grain instead
    float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    vec2 uv = inUV + step * jitter;

    // Warm sun-colored corona scattered by open sky around the sun: even when mountains or trees
    // hide the solar disc itself, open sky along ridges and gaps emits crisp crepuscular rays.
    vec3 coronaColor = info.sun_tint.rgb * vec3(1.0, 0.92, 0.76);

    vec3 rays = vec3(0.0);
    float weight = 1.0;
    for (int i = 0; i < SAMPLES; i++) {
        uv += step;
        vec2 sampleUV = clamp(uv, vec2(0.0), vec2(1.0));
        vec4 s = texture(previousComposition, sampleUV);
        // Only open sky (`s.a`) contributes: mountains, trees and clouds cast ray shadows
        if (s.a > 0.001) {
            float r = length((sampleUV - sun.xy) * aspectScale);
            float corona = exp(-r * 4.5) * 0.65 + exp(-r * 13.5) * 1.35;
            vec3 directSun = max(s.rgb - THRESHOLD, vec3(0.0)) * 0.35;
            rays += (coronaColor * corona + directSun) * (s.a * weight);
        }
        weight *= DECAY;
    }
    rays *= STRENGTH * visible * radialFade / float(SAMPLES);
    outColor = vec4(color.rgb + rays, color.a);
}
