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

    vec3 mainColor = vec3(0.0);
    if (backDepth < 0.0001) {
        vec2 frameSize = vec2(info.frame_size);
        ray_t viewRay = primary_ray(frameSize, inUV * frameSize, info.camera.pos.xyz, info.camera.fovy, info.camera.view);
        vec3 rayDir = normalize(viewRay.direction);

        // info.main_light_dir points FROM sun TOWARD ground (see sky.glsl: get_incident_light(ray, -sun_dir))
        vec3 sunDir = normalize(-info.main_light_dir.xyz);
        float sunCos = max(dot(rayDir, sunDir), 0.0);

        // Neutral atmospheric horizon color matching cluster.frag distance fog
        vec3 horizonColor = vec3(0.42, 0.54, 0.70);

        if (rayDir.y >= 0.0) {
            vec3 skyCol = calculateSky(
                inUV,
                frameSize,
                info.camera.pos.xyz,
                info.camera.dir.xyz,
                info.camera.fovy,
                info.camera.view,
                info.main_light_dir.xyz
            );
            skyCol = clamp(skyCol, vec3(0.0), vec3(15.0));

            // Crisp warm sun disc and soft solar corona
            float aboveHorizon = smoothstep(0.0, 0.04, rayDir.y);
            float sunDisc = smoothstep(0.9992, 0.99975, sunCos);
            float safeSunCos = max(sunCos, 1e-4);
            float sunInnerHalo = pow(safeSunCos, 96.0) * 0.65;
            float sunOuterGlow = pow(safeSunCos, 10.0) * 0.18;
            vec3 sunContribution = (
                sunDisc * vec3(10.0, 8.8, 6.8)
                + sunInnerHalo * vec3(1.0, 0.92, 0.75)
                + sunOuterGlow * vec3(1.0, 0.85, 0.62)
            ) * aboveHorizon;
            skyCol += sunContribution;

            // Smooth atmospheric horizon haze matching distant terrain fog
            float horizonHaze = (1.0 - smoothstep(0.0, 0.18, rayDir.y)) * 0.85 + exp(-rayDir.y * 9.0) * 0.15;
            mainColor = mix(skyCol, horizonColor, clamp(horizonHaze, 0.0, 1.0));
        } else {
            // Smooth dark ground gradient below the horizon so distant unloaded gaps never glare
            float groundT = smoothstep(0.0, 1.0, clamp(-rayDir.y * 3.5, 0.0, 1.0));
            vec3 groundDark = vec3(0.05, 0.07, 0.10);
            mainColor = mix(horizonColor, groundDark, groundT);
        }
    }

    // Composite premultiplied scene (solid + OIT translucency + HDR emission) over sky
    mainColor = mainColor * (1.0 - backAlbedo.a) + backAlbedo.rgb;

    outAlbedo = vec4(mainColor, 1.0);
}
