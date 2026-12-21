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
    float p50_ms;
    float p95_ms;
    float p99_ms;
    float max_ms;
    uint sample_count;
    uint packed_samples[32];
};

layout(location = 0) in Input {
    vec2 texCoord;
} vs_in;

const vec3 BG_COLOR_SRGB = vec3(0.05, 0.06, 0.09);
const vec3 BORDER_COLOR_SRGB = vec3(0.24, 0.28, 0.34);
const vec3 GRID_60_COLOR_SRGB = vec3(0.50, 0.56, 0.64);
const vec3 GRID_120_COLOR_SRGB = vec3(0.32, 0.38, 0.45);

const vec3 COL_FAST_SRGB = vec3(0.20, 0.82, 0.42);   // <= 8.33 ms (120+ FPS)
const vec3 COL_GOOD_SRGB = vec3(0.76, 0.86, 0.24);   // 16.67 ms (60 FPS)
const vec3 COL_WARN_SRGB = vec3(0.96, 0.54, 0.16);   // 33.33 ms (30 FPS)
const vec3 COL_SLOW_SRGB = vec3(0.92, 0.20, 0.24);   // > 33.33 ms

const vec3 COL_P50_SRGB = vec3(0.26, 0.84, 0.96);    // Cyan
const vec3 COL_P95_SRGB = vec3(0.98, 0.72, 0.18);    // Amber
const vec3 COL_P99_SRGB = vec3(0.98, 0.28, 0.38);    // Coral-Red

float readSampleNorm(uint idx) {
    uint word = packed_samples[idx >> 2u];
    uint shift = (idx & 3u) * 8u;
    uint byteVal = (word >> shift) & 0xFFu;
    return float(byteVal) / 255.0;
}

vec3 frametimeColor(float ms) {
    vec3 colFast = srgb_to_linear(COL_FAST_SRGB);
    vec3 colGood = srgb_to_linear(COL_GOOD_SRGB);
    vec3 colWarn = srgb_to_linear(COL_WARN_SRGB);
    vec3 colSlow = srgb_to_linear(COL_SLOW_SRGB);
    if (ms <= 8.333) {
        return colFast;
    } else if (ms <= 16.667) {
        float t = (ms - 8.333) / 8.334;
        return mix(colFast, colGood, t);
    } else if (ms <= 33.333) {
        float t = (ms - 16.667) / 16.666;
        return mix(colGood, colWarn, t);
    } else {
        float t = clamp((ms - 33.333) / 16.667, 0.0, 1.0);
        return mix(colWarn, colSlow, t);
    }
}

float hLineMask(float y, float targetY, float halfWidth, float aa) {
    float d = abs(y - targetY);
    return 1.0 - smoothstep(halfWidth - aa, halfWidth + aa, d);
}

void main() {
    vec2 normScreenCoord = gl_FragCoord.xy / vec2(info.frame_size);
    float sd = roundedRectSDF(normScreenCoord, clip_rect, corner_radius, info.frame_size / info.scale_factor);
    if (sd > 1.0) {
        discard;
    }

    vec2 uv = vec2(vs_in.texCoord.x, 1.0 - vs_in.texCoord.y);
    float pxY = max(fwidth(uv.y), 0.005);
    float pxX = max(fwidth(uv.x), 0.002);
    float safeMaxMs = max(max_ms, 1.0);

    vec3 color = srgb_to_linear(BG_COLOR_SRGB);
    float alpha = 0.88;

    // Subtle dashed FPS reference lines (120 FPS = 8.333ms, 60 FPS = 16.667ms)
    float dash = step(0.42, fract(uv.x * 28.0));
    float y120 = 8.3333 / safeMaxMs;
    if (y120 > 0.02 && y120 < 0.98) {
        float m120 = hLineMask(uv.y, y120, pxY * 0.65, pxY * 0.6) * dash * 0.38;
        color = mix(color, srgb_to_linear(GRID_120_COLOR_SRGB), m120);
    }
    float y60 = 16.6667 / safeMaxMs;
    if (y60 > 0.02 && y60 < 0.98) {
        float m60 = hLineMask(uv.y, y60, pxY * 0.75, pxY * 0.6) * dash * 0.55;
        color = mix(color, srgb_to_linear(GRID_60_COLOR_SRGB), m60);
    }

    // 128 frametime bars (oldest left -> newest right)
    uint count = min(sample_count, 128u);
    if (count > 0u) {
        float samplePos = uv.x * 128.0;
        uint slot = clamp(uint(floor(samplePos)), 0u, 127u);
        uint startSlot = 128u - count;

        if (slot >= startSlot) {
            uint sampleIdx = slot - startSlot;
            float normH = readSampleNorm(sampleIdx);
            float sampleMs = normH * safeMaxMs;
            vec3 barColor = frametimeColor(sampleMs);

            // Subtle gap between bars when wide enough
            float inBarX = fract(samplePos);
            float barXMask = smoothstep(0.0, 0.14, inBarX) * (1.0 - smoothstep(0.86, 1.0, inBarX));
            float barFill = 1.0 - smoothstep(normH - pxY, normH + pxY, uv.y);

            // Bright top cap + softer vertical gradient inside bar
            float heightGrad = mix(0.32, 0.78, clamp(uv.y / max(normH, 0.001), 0.0, 1.0));
            float topCap = hLineMask(uv.y, normH, pxY * 1.15, pxY * 0.7);

            float fillWeight = barFill * heightGrad * mix(0.65, 1.0, barXMask);
            color = mix(color, barColor, fillWeight);
            color = mix(color, barColor * 1.25, topCap * 0.9);
        }
    }

    // Percentile horizontal overlay lines: p50 (cyan), p95 (amber), p99 (coral-red)
    if (count > 0u) {
        float y50 = clamp(p50_ms / safeMaxMs, 0.0, 1.0);
        float y95 = clamp(p95_ms / safeMaxMs, 0.0, 1.0);
        float y99 = clamp(p99_ms / safeMaxMs, 0.0, 1.0);

        float m50 = hLineMask(uv.y, y50, pxY * 0.95, pxY * 0.65);
        float m95 = hLineMask(uv.y, y95, pxY * 0.95, pxY * 0.65);
        float m99 = hLineMask(uv.y, y99, pxY * 1.05, pxY * 0.65);

        color = mix(color, srgb_to_linear(COL_P50_SRGB), m50 * 0.92);
        color = mix(color, srgb_to_linear(COL_P95_SRGB), m95 * 0.92);
        color = mix(color, srgb_to_linear(COL_P99_SRGB), m99 * 0.95);
    }

    // Crisp subtle inner border
    float borderX = step(uv.x, pxX * 1.4) + step(1.0 - pxX * 1.4, uv.x);
    float borderY = step(uv.y, pxY * 1.4) + step(1.0 - pxY * 1.4, uv.y);
    float border = clamp(borderX + borderY, 0.0, 1.0);
    color = mix(color, srgb_to_linear(BORDER_COLOR_SRGB), border * 0.75);

    float edgeAlpha = smoothstep(0.0, 0.5, 1.0 - sd);
    writeOutput(vec4(color, alpha * edgeAlpha * opacity));
}
