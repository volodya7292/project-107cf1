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
    vec4 color;
};

void main() {
    vec2 normScreenCoord = gl_FragCoord.xy / vec2(info.frame_size);
    float edgeAlpha = 1.0;
    if (corner_radius > 0.0) {
        float sd = roundedRectSDF(normScreenCoord, clip_rect, corner_radius, info.frame_size / info.scale_factor);
        float aa = max(fwidth(sd), 0.01);
        if (sd > 1.0 + aa) {
            discard;
        }
        edgeAlpha = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, sd);
    } else if (isOutsideCropRegion(normScreenCoord, clip_rect, 0.0, info.frame_size / info.scale_factor)) {
        discard;
    }

    vec4 finalColor = vec4(color.rgb, color.a * edgeAlpha * opacity);

    writeOutput(finalColor);
}
