#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(binding = 0) uniform sampler2D mainTexture;
layout(binding = 1) uniform sampler2D overlayTexture;
layout(binding = 2) uniform sampler2D bloomTexture;

layout(location = 0) in vec2 texCoord;

layout(location = 0) out vec3 outColor;

// Narkowicz 2015 ACES Filmic tone mapping curve
vec3 tonemap_aces(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 normalize_balance(vec3 v) {
    float max_comp = max(v.r, max(v.g, v.b));
    float max_norm = max(1.0, max_comp);
    return v / max_norm;
}

void main() {
    // The output and the UI overlay have the surface size; the scene may be rendered smaller.
    // Bilinear upscaling of the scene (1:1 at full scale: texCoord hits texel centers), overlay fetched 1:1.
    vec3 mainColor = max(texture(mainTexture, texCoord).rgb, vec3(0.0));
    vec4 overlayColor = texelFetch(overlayTexture, ivec2(gl_FragCoord.xy), 0);
    vec3 bloomRaw = max(texture(bloomTexture, texCoord).rgb, vec3(0.0));

    // Bloom pyramid accumulates 5 mip levels additively; normalize and soft-threshold
    // so bright HDR sources (sun, emissive glow blocks, bright sky) bloom without fogging darks
    vec3 bloomNorm = bloomRaw * (1.0 / 5.0);
    float bloomLum = luminance(bloomNorm);
    const float threshold = 0.65;
    const float knee = 0.35;
    float soft = clamp(bloomLum - threshold + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee + 1e-5);
    float contrib = max(bloomLum - threshold, soft) / max(bloomLum, 1e-4);
    vec3 bloomFiltered = bloomNorm * contrib;

    // Blend HDR bloom before ACES filmic tonemapping
    const float bloomStrength = 0.22;
    const float exposure = 1.05;
    vec3 hdrColor = mainColor + bloomFiltered * bloomStrength;
    vec3 main_tonemapped = tonemap_aces(hdrColor * exposure);

    // Keep UI overlay crisp and color-accurate on top of the tonemapped scene
    vec3 overlay_normalized = normalize_balance(overlayColor.rgb);
    outColor = mix(main_tonemapped, overlay_normalized, clamp(overlayColor.a, 0.0, 1.0));
}
