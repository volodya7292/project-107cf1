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

#include "liquid_sight.glsl"
#include "../shared_constants.h"

/// The clouds of `post_clouds.frag`, smaller than the frame: premultiplied, and the distance to
/// the first cloud along the ray, or CLOUD_NO_DISTANCE
layout(binding = 5) uniform sampler2D cloudImage;
layout(binding = 6) uniform sampler2D cloudDistanceImage;

/// Elevation (radians) of the cloud base above a distant lightning strike.
#define BOLT_TOP 0.3

/// Saturation of the sky at the zenith relative to the scattered light
#define SKY_SATURATION 1.35
/// Matches `post_clouds.frag`: distant hazy clouds dissolve into the horizon sky without letting
/// the sun or moon shine through opaque clouds
#define CLOUD_HAZE_FADE 2.5
#define CLOUD_HAZE_FADE_START 0.35

/// The sky along the upward `rayDir`: a gradient from the horizon, which differs towards the sun
/// and away from it, to the zenith. The colors come from the scattering model on the CPU.
vec3 skyGradient(vec3 rayDir, vec3 sunDir) {
    // Most of the change is low above the horizon, as in the scattered sky
    float horizon = 0.1 * (1.0 - rayDir.y) / (rayDir.y + 0.1);
    float sunward = dot(rayDir.xz, sunDir.xz) / max(length(rayDir.xz) * length(sunDir.xz), 1e-4);
    vec3 horizonColor = mix(info.sky_horizon_away.rgb, info.sky_horizon_sun.rgb, smoothstep(-0.6, 1.0, sunward));
    // Half in the hue of the haze below it: the scattered light alone is a pale green there
    vec3 hazeHue = info.horizon_color.rgb * (luminance(horizonColor) / max(luminance(info.horizon_color.rgb), 1e-4));
    horizonColor = mix(horizonColor, hazeHue, 0.5);
    // A deeper blue at the zenith than the scattering gives, which sets off the white clouds
    vec3 zenith = info.sky_zenith.rgb;
    zenith = max(mix(vec3(luminance(zenith)), zenith, SKY_SATURATION), vec3(0.0));
    return mix(zenith, horizonColor, horizon);
}

float boltNoise(float x) {
    float i = floor(x);
    float a = fract(sin(i * 127.1) * 43758.5453);
    float b = fract(sin((i + 1.0) * 127.1) * 43758.5453);
    // Linear: the bolt zigzags
    return mix(a, b, fract(x)) * 2.0 - 1.0;
}

/// A lightning bolt from the clouds down to the horizon, seen along `rayDir`.
vec3 lightningBolt(vec3 rayDir, float pixelAngle) {
    float brightness = info.lightning.w;
    float elevation = asin(clamp(rayDir.y, -1.0, 1.0));
    if (brightness <= 0.0 || elevation < -0.02 || elevation > BOLT_TOP) {
        return vec3(0.0);
    }
    float seed = info.lightning.z;
    float u = elevation / BOLT_TOP;
    float jag = 0.0;
    float amplitude = 0.03;
    float frequency = 5.0;
    for (int i = 0; i < 4; i++) {
        jag += boltNoise(u * frequency + seed * 37.0 + float(i) * 11.3) * amplitude;
        amplitude *= 0.5;
        frequency *= 2.3;
    }
    float azimuth = atan(rayDir.z, rayDir.x);
    float offset = azimuth - (info.lightning.y + jag);
    offset = mod(offset + M_PI, 2.0 * M_PI) - M_PI;
    float d = abs(offset) * cos(elevation);

    float width = max(0.0012, pixelAngle * 0.7);
    float core = exp(-(d * d) / (width * width));
    float glow = exp(-d / 0.03) * 0.12;
    float fade = smoothstep(BOLT_TOP, BOLT_TOP - 0.04, elevation);
    return vec3(0.85, 0.9, 1.0) * (core * 20.0 + glow * 2.0) * brightness * fade;
}
void main() {
    vec4 backAlbedo = texture(previousComposition, inUV);
    float backDepth = texture(backDepthImage, inUV).r;

    vec2 frameSize = vec2(info.frame_size);
    ray_t viewRay = primary_ray_inv(
        frameSize,
        inUV * frameSize,
        info.camera.pos.xyz,
        info.camera.fovy,
        info.camera.viewInverse
    );
    vec3 rayDir = viewRay.direction;
    float pixelAngle = 2.0 * tan(info.camera.fovy * 0.5) / frameSize.y;

    // Distance to the scene along the ray (reversed depth, 0 is the sky)
    float sceneDist = 1e9;
    if (backDepth > 0.0) {
        float ct = tan(info.camera.fovy * 0.5);
        vec2 screenPos = (inUV * 2.0 - 1.0) * vec2(ct * (frameSize.x / frameSize.y), -ct);
        sceneDist = info.camera.z_near / backDepth * length(vec3(screenPos, -1.0));
    }

    // The clouds along the ray, scaled up, and the nearest of the pixels they are blended from:
    // they are in front of the scene, or all behind it
    vec4 clouds = texture(cloudImage, inUV);
    float clearness = 1.0;
    if (info.camera_liquid.x > 0.0) {
        clearness = skyClearness(backAlbedo.a);
        if (clearness > 0.0) {
            rayDir = skyDirection(info, rayDir);
            clouds = blurred3x3(cloudImage, inUV) * clearness;
        } else {
            clouds = vec4(0.0);
        }
    }
    vec4 cloudDists = textureGather(cloudDistanceImage, inUV, 0);
    float tCloud = min(min(cloudDists.x, cloudDists.y), min(cloudDists.z, cloudDists.w));
    bool behindScene = backDepth > 0.0 && tCloud >= sceneDist;

    // Clouds in front of the scene, or of the sky
    vec4 cloud = behindScene ? vec4(0.0) : clouds;

    // The fog lets the scene fade into the sky without the clouds behind it, so the scene hides
    // them. Only where the scene disappears at the end of the view distance, they show through:
    // there, the sky around the scene has them.
    float behindVisibility = smoothstep(CLOUD_BEHIND_FOG, 1.0, 1.0 - backAlbedo.a);
    vec4 cloudBehind = behindScene ? behindVisibility * clouds : vec4(0.0);

    vec3 skyColor = vec3(0.0);
    if (backAlbedo.a < 0.9999) {
        // info.main_light_dir points FROM sun TOWARD ground (see sky.glsl: get_incident_light(ray, -sun_dir))
        vec3 sunDir = normalize(-info.main_light_dir.xyz);
        float sunCos = max(dot(rayDir, sunDir), 0.0);

        // Atmospheric horizon color, also the color of the fog; it follows the time of day
        vec3 horizonColor = info.horizon_color.rgb;
        // Clouds in front of the sky are part of it; in front of the scene, they cover it below
        vec4 skyCloud = backDepth > 0.0 ? cloudBehind : cloud;

        if (rayDir.y >= 0.0) {
            vec3 skyCol = skyGradient(rayDir, sunDir) + info.night_sky.rgb;

            // Solid geometry and clouds in front of the sun block the direct solar disc while still
            // receiving atmospheric fog; once fully behind fog (backAlbedo.a == 0), the sky is unobscured.
            float terrainOcclusion = backDepth > 0.0 ? clamp(backAlbedo.a * 4.0, 0.0, 1.0) : 0.0;
            float sunOcclusion = clamp(terrainOcclusion + skyCloud.a + 1.0 - clearness, 0.0, 1.0);

            // Crisp warm sun disc, blurred by the waves of a liquid, and soft solar corona
            float aboveHorizon = smoothstep(0.0, 0.04, rayDir.y);
            float sunDisc = info.camera_liquid.x > 0.0
                ? pow(smoothstep(0.9975, 0.99985, sunCos), 4.0)
                : smoothstep(0.9992, 0.99975, sunCos);
            sunDisc *= 1.0 - sunOcclusion;
            float safeSunCos = max(sunCos, 1e-4);
            float sunInnerHalo = pow(safeSunCos, 96.0) * 0.65 * (1.0 - sunOcclusion * 0.7);
            float sunOuterGlow = pow(safeSunCos, 10.0) * 0.18;
            vec3 sunContribution = (
                sunDisc * vec3(10.0, 8.8, 6.8)
                + sunInnerHalo * vec3(1.0, 0.92, 0.75)
                + sunOuterGlow * vec3(1.0, 0.85, 0.62)
            ) * aboveHorizon * info.sun_tint.rgb;
            skyCol += sunContribution;

            // The moon, opposite of the sun
            float moonCos = dot(rayDir, -sunDir);
            float moonDisc = smoothstep(0.99955, 0.9998, moonCos) * (1.0 - sunOcclusion);
            float moonGlow = pow(max(moonCos, 1e-4), 64.0) * 0.08;
            skyCol += (moonDisc * vec3(1.6, 1.7, 1.9) + moonGlow * vec3(0.5, 0.6, 0.9)) * aboveHorizon * info.night_sky.a;

            // The haze, all of it along rays to the sky: thickest towards the horizon
            float skyHaze = 1.0 - hazeTransmittanceToSky(info.haze, rayDir.y);
            skyCol = mix(skyCol, horizonColor, skyHaze);

            // Clouds in front of the sky, the sun and the moon (in the haze up to them), and
            // lightning below them. Far clouds low above the horizon dissolve into the sky haze
            // after occluding the sun and moon discs above.
            float cloudHaze = tCloud < CLOUD_NO_DISTANCE ? hazeDepth(info.haze, rayDir.y, tCloud) : 0.0;
            float cloudVisibility = exp(-max(cloudHaze - CLOUD_HAZE_FADE_START, 0.0) * CLOUD_HAZE_FADE);
            vec4 visibleCloud = skyCloud * cloudVisibility;
            skyCol = skyCol * (1.0 - visibleCloud.a) + visibleCloud.rgb;
            skyColor = skyCol + lightningBolt(rayDir, pixelAngle) * (1.0 - skyHaze);
        } else {
            // Atmospheric mist below the horizon: continuous with `horizonColor` at rayDir.y = 0
            // and gently deeper downwards so distant fogged valleys blend seamlessly into the sky.
            float groundT = smoothstep(0.0, 1.0, clamp(-rayDir.y * 1.6, 0.0, 1.0));
            vec3 lowerMist = horizonColor * vec3(0.62, 0.65, 0.69);
            skyColor = mix(horizonColor, lowerMist, groundT);
            // Seen from above, the clouds lie over the mist, in the haze up to them
            skyColor = skyColor * (1.0 - skyCloud.a) + skyCloud.rgb;
        }
    }

    // Composite premultiplied scene (already in the haze and the edge fog of g_buffer_merge) over
    // sky: at `fog == 1.0` (`backAlbedo == 0`), distant geometry becomes bit-for-bit identical to sky.
    vec3 mainColor = skyColor * (1.0 - backAlbedo.a) + backAlbedo.rgb;

    // Clouds between the camera and the scene, in the haze up to them as in front of the sky
    float frontAlpha = 0.0;
    if (backDepth > 0.0) {
        frontAlpha = cloud.a;
        mainColor = mainColor * (1.0 - frontAlpha) + cloud.rgb;
    }

    // Alpha: how much of the pixel is open sky, for the sun rays
    float skyCovered = backDepth > 0.0 ? cloudBehind.a : cloud.a;
    outAlbedo = vec4(mainColor, (1.0 - backAlbedo.a) * (1.0 - skyCovered) * (1.0 - frontAlpha));
}
