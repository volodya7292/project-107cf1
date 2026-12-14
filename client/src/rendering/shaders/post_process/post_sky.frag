#version 450
#extension GL_GOOGLE_include_directive : require
#include "../../../../engine/shaders/sky.glsl"

layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outAlbedo;

layout(binding = 0) uniform sampler2D previousComposition;
layout(binding = 1) uniform sampler2D backPositionImage;
layout(binding = 2) uniform sampler2D backDepthImage;

layout(binding = 3, scalar) uniform FrameInfoBlock {
    FrameInfo info;
};

void main() {
    vec4 backAlbedo = texture(previousComposition, inUV);
    float backDepth = texture(backDepthImage, inUV).r;

    vec3 skyColor = vec3(0.0);
    if (backAlbedo.a < 0.9999) {
        vec2 frameSize = vec2(info.frame_size);
        ray_t viewRay = primary_ray_inv(
            frameSize,
            inUV * frameSize,
            info.camera.pos.xyz,
            info.camera.fovy,
            info.camera.viewInverse
        );
        vec3 rayDir = viewRay.direction;

        // info.main_light_dir points FROM sun TOWARD ground (see sky.glsl: get_incident_light(ray, -sun_dir))
        vec3 sunDir = normalize(-info.main_light_dir.xyz);
        float sunCos = max(dot(rayDir, sunDir), 0.0);

        // Neutral atmospheric horizon color
        vec3 horizonColor = vec3(0.42, 0.54, 0.70);

        if (rayDir.y >= 0.0) {
            vec3 skyCol = calculateSkyFromRay(
                info.camera.pos.xyz,
                rayDir,
                info.main_light_dir.xyz
            );
            skyCol = clamp(skyCol, vec3(0.0), vec3(15.0));

            // Solid geometry in front of the sun blocks the direct solar disc while still receiving
            // atmospheric fog; once fully behind fog (backAlbedo.a == 0), the sky is unobscured.
            float sunOcclusion = backDepth > 0.0 ? clamp(backAlbedo.a * 4.0, 0.0, 1.0) : 0.0;

            // Crisp warm sun disc and soft solar corona
            float aboveHorizon = smoothstep(0.0, 0.04, rayDir.y);
            float sunDisc = smoothstep(0.9992, 0.99975, sunCos) * (1.0 - sunOcclusion);
            float safeSunCos = max(sunCos, 1e-4);
            float sunInnerHalo = pow(safeSunCos, 96.0) * 0.65 * (1.0 - sunOcclusion * 0.7);
            float sunOuterGlow = pow(safeSunCos, 10.0) * 0.18;
            vec3 sunContribution = (
                sunDisc * vec3(10.0, 8.8, 6.8)
                + sunInnerHalo * vec3(1.0, 0.92, 0.75)
                + sunOuterGlow * vec3(1.0, 0.85, 0.62)
            ) * aboveHorizon;
            skyCol += sunContribution;

            // Smooth atmospheric horizon haze
            float horizonHaze = (1.0 - smoothstep(0.0, 0.18, rayDir.y)) * 0.85 + exp(-rayDir.y * 9.0) * 0.15;
            skyColor = mix(skyCol, horizonColor, clamp(horizonHaze, 0.0, 1.0));
        } else {
            // Atmospheric mist below the horizon: continuous with `horizonColor` at rayDir.y = 0
            // and gently deeper downwards so distant fogged valleys blend seamlessly into the sky.
            float groundT = smoothstep(0.0, 1.0, clamp(-rayDir.y * 1.6, 0.0, 1.0));
            vec3 lowerMist = vec3(0.26, 0.35, 0.48);
            skyColor = mix(horizonColor, lowerMist, groundT);
        }
    }

    // Composite premultiplied scene (already attenuated by distance fog in g_buffer_merge) over sky:
    // at `fog == 1.0` (`backAlbedo == 0`), distant geometry becomes bit-for-bit identical to sky.
    vec3 mainColor = skyColor * (1.0 - backAlbedo.a) + backAlbedo.rgb;

    outAlbedo = vec4(mainColor, 1.0);
}
