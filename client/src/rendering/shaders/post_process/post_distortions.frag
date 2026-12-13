#version 450
#extension GL_GOOGLE_include_directive : require
#include "../../../../engine/shaders/common.glsl"

layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outAlbedo;

layout(binding = 0) uniform sampler2D previousComposition;
layout(binding = 1) uniform sampler2D backPosition;
layout(binding = 2) uniform sampler2D backDepth;

layout(binding = 3, scalar) uniform FrameInfoBlock {
    FrameInfo info;
};

layout(binding = 4, scalar) uniform CustomFrameInfoBlock {
    bool enabled;
};

void main() {
    vec2 normScreenCoord = gl_FragCoord.xy / vec2(info.frame_size);
    vec2 clipScreenCoord = normScreenCoord * 2.0 - 1.0;
    vec4 mainColor = vec4(0.0);

    if (enabled) {
        vec3 waterDeepColor = SRGB2LIN(vec3(0.03, 0.22, 0.34));

        float edgeDist = max(abs(clipScreenCoord.x), abs(clipScreenCoord.y));
        float edge2 = edgeDist * edgeDist;
        float smoothFactor = 1.0 - edge2 * edge2;

        // Organic dual-wave UV refraction distortion
        float t = info.time;
        vec2 wave1 = vec2(
            sin(clipScreenCoord.y * 7.5 + t * 2.1 + clipScreenCoord.x * 2.0),
            cos(clipScreenCoord.x * 6.5 + t * 1.8 - clipScreenCoord.y * 2.0)
        ) * 0.0032;
        vec2 wave2 = vec2(
            sin(clipScreenCoord.y * 15.0 - t * 3.1 + 1.7),
            sin(clipScreenCoord.x * 13.5 + t * 2.7 + 4.3)
        ) * 0.0014;

        vec2 distortedUV = clamp(inUV + (wave1 + wave2) * smoothFactor, vec2(0.001), vec2(0.999));
        vec4 backAlbedo = texture(previousComposition, distortedUV);
        float depthVal = texture(backDepth, distortedUV).r;

        // Reversed infinite perspective: near = 1.0, far/sky = 0.0, linearDist = z_near / depth
        float linearDist = (depthVal < 0.0001) ? 45.0 : min(info.camera.z_near / depthVal, 45.0);

        // Beer-Lambert wavelength absorption (red attenuates fastest) + exponential water fog
        vec3 transmittance = exp(-linearDist * vec3(0.14, 0.055, 0.038));
        float fog = 1.0 - exp(-linearDist * 0.065);

        vec3 color = backAlbedo.rgb * mix(vec3(1.0), transmittance, 0.75);
        color = mix(color, waterDeepColor, 0.14 + 0.86 * fog);

        // Subtle underwater peripheral vignette
        float radial = length(clipScreenCoord * vec2(0.85, 1.0));
        float vignette = 1.0 - smoothstep(0.55, 1.45, radial) * 0.32;

        mainColor = vec4(color * vignette, backAlbedo.a);
    } else {
        mainColor = texture(previousComposition, inUV);
    }

    outAlbedo = mainColor;
}
