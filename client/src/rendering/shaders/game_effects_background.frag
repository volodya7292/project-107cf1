#version 450
#extension GL_GOOGLE_include_directive : require

#define ENGINE_PIXEL_SHADER
#define ENGINE_PIXEL_SHADER_UI
#include "ui.glsl"
#include "../../../engine/shaders/object3d.glsl"

layout(set = SET_PER_OBJECT, binding = BINDING_OBJECT_INFO, scalar) uniform ObjectData {
    mat4 model;
    Rect clip_rect;
    float opacity;
    float corner_radius;
    // ------------------
    vec4 filter_color;
    float pain_factor;
    bool vision_obstructed;
};

layout(location = 0) in Input {
    vec2 texCoord;
} vs_in;

const vec3 PAIN_COLOR_SRGB = vec3(0.68, 0.10, 0.10);

void main() {
    vec2 normScreenCoord = gl_FragCoord.xy / vec2(info.frame_size);
    if (isOutsideCropRegion(normScreenCoord, clip_rect, corner_radius, info.frame_size / info.scale_factor)) {
        discard;
    }

    float radial = length(normScreenCoord - vec2(0.5));
    float vignette = smoothstep(0.28, 0.78, radial);
    float pulse = 1.0 + 0.14 * sin(info.time * (3.5 + 3.0 * pain_factor)) * smoothstep(0.3, 0.9, pain_factor);
    float painAlpha = clamp(vignette * pain_factor * 0.72 * pulse, 0.0, 0.75);

    vec4 finalColor = filter_color;
    finalColor.rgb = mix(finalColor.rgb, srgb_to_linear(PAIN_COLOR_SRGB), painAlpha * (1.0 - filter_color.a * 0.75));
    finalColor.a = max(finalColor.a, painAlpha);

    if (vision_obstructed) {
        finalColor = vec4(0.0, 0.0, 0.0, 1.0);
    }

    finalColor.a *= opacity;

    writeOutput(finalColor);
}
