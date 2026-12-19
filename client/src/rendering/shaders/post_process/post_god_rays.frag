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

#define SAMPLES 40
/// Part of the way to the sun the samples cover.
#define REACH 0.85
/// Light lost per sample: rays fade with the distance from the sun.
#define DECAY 0.965
/// Only sky brighter than this shines through: the sun and the glow around it.
#define THRESHOLD 1.2
#define STRENGTH 0.5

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
    float visible = smoothstep(0.0, 0.25, sun.z) * (1.0 - smoothstep(0.0, 0.4, length(outside)))
        * smoothstep(-0.02, 0.06, toSun.y);
    if (visible <= 0.0) {
        return;
    }

    vec2 step = (sun.xy - inUV) * (REACH / float(SAMPLES));
    // Per pixel offset of the samples: no bands, a fine grain instead
    float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    vec2 uv = inUV + step * jitter;

    vec3 rays = vec3(0.0);
    float weight = 1.0;
    for (int i = 0; i < SAMPLES; i++) {
        uv += step;
        vec4 s = texture(previousComposition, clamp(uv, vec2(0.0), vec2(1.0)));
        vec3 bright = max(s.rgb - THRESHOLD, vec3(0.0)) * s.a;
        rays += bright * weight;
        weight *= DECAY;
    }
    rays *= STRENGTH * visible / float(SAMPLES);
    outColor = vec4(color.rgb + rays, color.a);
}
