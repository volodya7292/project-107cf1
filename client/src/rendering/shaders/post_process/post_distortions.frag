#version 450
#extension GL_GOOGLE_include_directive : require
#include "../../../../engine/shaders/common.glsl"
#include "liquid_sight.glsl"

// What the camera sees from inside of a liquid (`FrameInfo.camera_liquid`).

layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outAlbedo;

layout(binding = 0) uniform sampler2D previousComposition;
layout(binding = 1) uniform sampler2D backPosition;
layout(binding = 2) uniform sampler2D backDepth;

layout(binding = 3, scalar) uniform FrameInfoBlock {
    FrameInfo info;
};

/// Of `post_liquid_shafts.frag`
layout(binding = 5) uniform sampler2D lightShafts;

void main() {
    vec2 normScreenCoord = gl_FragCoord.xy / vec2(info.frame_size);
    vec2 clipScreenCoord = normScreenCoord * 2.0 - 1.0;

    // Match the cozy turquoise-blue surface water tone and adapt naturally to time of day
    float dayLight = clamp(
        dot(info.ambient_color.rgb + info.light_color.rgb * 0.35, vec3(0.2126, 0.7152, 0.0722)),
        0.12,
        1.15
    );
    vec3 waterDeepColor = srgb_to_linear(vec3(0.07, 0.34, 0.44)) * dayLight;

    float edgeDist = max(abs(clipScreenCoord.x), abs(clipScreenCoord.y));
    float edge2 = edgeDist * edgeDist;
    float smoothFactor = 1.0 - edge2 * edge2;

    // Gentle dual-wave UV refraction distortion
    float t = info.time;
    vec2 wave1 = vec2(
        sin(clipScreenCoord.y * 6.5 + t * 1.9 + clipScreenCoord.x * 1.8),
        cos(clipScreenCoord.x * 5.8 + t * 1.6 - clipScreenCoord.y * 1.8)
    ) * 0.0024;
    vec2 wave2 = vec2(
        sin(clipScreenCoord.y * 12.5 - t * 2.6 + 1.7),
        sin(clipScreenCoord.x * 11.5 + t * 2.3 + 4.3)
    ) * 0.0010;

    vec2 distortedUV = clamp(inUV + (wave1 + wave2) * smoothFactor, vec2(0.001), vec2(0.999));
    vec4 backAlbedo = texture(previousComposition, distortedUV);
    LiquidSight sight = liquidSight(info, distortedUV, texture(backDepth, distortedUV).r);
    float dist = sight.dist;

    // Beer-Lambert wavelength absorption (aligned with surface water) + soft underwater fog
    vec3 transmittance = exp(-dist * vec3(0.13, 0.048, 0.030));
    float fog = max(1.0 - exp(-dist * 0.052), smoothstep(0.4 * MAX_DIST, MAX_DIST, dist));

    // Lighter towards the surface
    waterDeepColor *= mix(0.85, 1.7, smoothstep(-0.4, 0.9, sight.rayDir.y));

    vec3 color = backAlbedo.rgb * mix(vec3(1.0), transmittance, 0.72);
    color = mix(color, waterDeepColor, 0.09 + 0.91 * fog);
    color += info.light_color.rgb * vec3(0.45, 0.85, 0.90)
        * (0.13 * blurred3x3(lightShafts, distortedUV).r);

    // Soft underwater peripheral vignette
    float radial = length(clipScreenCoord * vec2(0.85, 1.0));
    float vignette = 1.0 - smoothstep(0.60, 1.48, radial) * 0.22;

    outAlbedo = vec4(color * vignette, backAlbedo.a);
}
