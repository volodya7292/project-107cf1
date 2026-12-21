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
    // ------------
    float health_factor;
    float satiety_factor;
};

layout(location = 0) in Input {
    vec2 texCoord;
} vs_in;

const vec3 HEALTH_COLOR_SRGB = vec3(0.84, 0.16, 0.18);
const vec3 SATIETY_COLOR_SRGB = vec3(0.92, 0.68, 0.16);
const vec3 EMPTY_RING_COLOR_SRGB = vec3(0.18, 0.20, 0.22);
const vec3 INNER_BG_COLOR_SRGB = vec3(0.05, 0.06, 0.08);

void main() {
    vec2 normScreenCoord = gl_FragCoord.xy / vec2(info.frame_size);
    if (isOutsideCropRegion(normScreenCoord, clip_rect, corner_radius, info.frame_size / info.scale_factor)) {
        discard;
    }

    vec2 normCoord = vec2(vs_in.texCoord.x, 1.0 - vs_in.texCoord.y);
    float dist = length(normCoord * 2.0 - 1.0);
    float dDist = fwidth(dist);

    float innerCutoutVis = extractIsosurface(dist, dDist, 0.86);
    float outerCutoutVis = 1.0 - extractIsosurface(dist, dDist, 1.0);
    float ringVis = innerCutoutVis * outerCutoutVis;
    float innerBgVis = (1.0 - innerCutoutVis) * outerCutoutVis;

    float wave = 0.012 * sin(normCoord.x * 18.0 + info.time * 2.2);
    float health_level = clamp(0.5 * health_factor + wave * step(0.01, health_factor), 0.0, 1.0);
    float satiety_level = clamp(health_level + 0.5 * satiety_factor, 0.0, 1.0);

    float dY = max(fwidth(normCoord.y), 0.003);
    float isHealth = 1.0 - smoothstep(health_level - dY, health_level + dY, normCoord.y);
    float isSatiety = (1.0 - isHealth) * (1.0 - smoothstep(satiety_level - dY, satiety_level + dY, normCoord.y));

    vec3 ringColor = srgb_to_linear(EMPTY_RING_COLOR_SRGB);
    ringColor = mix(ringColor, srgb_to_linear(SATIETY_COLOR_SRGB), isSatiety);
    ringColor = mix(ringColor, srgb_to_linear(HEALTH_COLOR_SRGB), isHealth);

    vec3 innerColor = mix(srgb_to_linear(INNER_BG_COLOR_SRGB), ringColor * 0.35, 0.28);
    float innerAlpha = 0.48 * innerBgVis;
    float ringAlpha = 0.96 * ringVis;
    float totalAlpha = clamp(innerAlpha + ringAlpha, 0.0, 1.0);
    vec3 color = mix(innerColor, ringColor, ringAlpha / max(totalAlpha, 0.0001));

    vec4 finalColor = vec4(color, totalAlpha * opacity);

    writeOutput(finalColor);
}
