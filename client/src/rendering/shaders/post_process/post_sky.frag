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

#include "../../../../engine/shaders/clouds.glsl"

/// Elevation (radians) of the cloud base above a distant lightning strike.
#define BOLT_TOP 0.3

/// The clouds seen along `rayDir` from `camWorld` (see `cloudWorldPos`), premultiplied.
/// `pixelAngle` is the angle a pixel covers.
vec4 cloudLayer(vec3 camWorld, vec3 rayDir, float pixelAngle) {
    if (info.clouds.x <= 0.001 || rayDir.y <= 0.0) {
        return vec4(0.0);
    }
    float t = (info.origin_offset.w - camWorld.y) / rayDir.y;
    if (t <= 0.0) {
        return vec4(0.0);
    }
    vec2 p = camWorld.xz + rayDir.xz * t;

    // Detail smaller than a few pixels flickers: leave out the octaves that small. A pixel covers
    // more of the layer where it is seen at a grazing angle.
    float pixelSize = t * pixelAngle / max(rayDir.y, 0.02);
    int octaves = clamp(int(log2(CLOUD_CELL / (pixelSize * 4.0))) + 1, 1, CLOUD_OCTAVES);
    float density = cloudDensity(p, info.clouds, octaves);
    if (density <= 0.0) {
        return vec4(0.0);
    }

    // Lit through the cloud: less where it is thick towards the light
    vec3 toLight = info.light_dir.xyz;
    vec2 towards = toLight.xz / max(length(toLight.xz), 1e-3);
    float towardsLight = cloudDensity(p + towards * 80.0, info.clouds, min(octaves, 3));
    float direct = exp(-1.6 * (0.4 * density + towardsLight)) * max(toLight.y + 0.1, 0.0);
    // Light scattered forward glows at the thin edges around the sun
    float lining = pow(max(dot(rayDir, toLight), 0.0), 8.0) * (1.0 - density) * 1.5;

    vec3 color = info.ambient_color.rgb * (1.15 - 0.35 * density)
        + info.light_color.rgb * (0.9 * direct + lining);
    // Rain clouds are grey and storm clouds dark, most where they are thick
    color *= 1.0 - 0.7 * info.clouds.y * density;

    float alpha = density * smoothstep(0.0, 0.04, rayDir.y);
    return vec4(color * alpha, alpha);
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

        // Atmospheric horizon color, also the color of the fog; it follows the time of day
        vec3 horizonColor = info.horizon_color.rgb;

        if (rayDir.y >= 0.0) {
            vec3 skyCol = calculateSkyFromRay(
                info.camera.pos.xyz,
                rayDir,
                info.main_light_dir.xyz
            );
            skyCol = clamp(skyCol, vec3(0.0), vec3(15.0)) + info.night_sky.rgb;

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
            ) * aboveHorizon * info.sun_tint.rgb;
            skyCol += sunContribution;

            // The moon, opposite of the sun
            float moonCos = dot(rayDir, -sunDir);
            float moonDisc = smoothstep(0.99955, 0.9998, moonCos) * (1.0 - sunOcclusion);
            float moonGlow = pow(max(moonCos, 1e-4), 64.0) * 0.08;
            skyCol += (moonDisc * vec3(1.6, 1.7, 1.9) + moonGlow * vec3(0.5, 0.6, 0.9)) * aboveHorizon * info.night_sky.a;

            // Clouds in front of the sky, the sun and the moon, and lightning below them
            float pixelAngle = 2.0 * tan(info.camera.fovy * 0.5) / frameSize.y;
            vec3 camWorld = cloudWorldPos(info.camera.pos.xyz, info.origin_block, info.origin_offset);
            vec4 cloud = cloudLayer(camWorld, rayDir, pixelAngle);
            skyCol = skyCol * (1.0 - cloud.a) + cloud.rgb;
            skyCol += lightningBolt(rayDir, pixelAngle);

            // Smooth atmospheric horizon haze
            float horizonHaze = (1.0 - smoothstep(0.0, 0.18, rayDir.y)) * 0.85 + exp(-rayDir.y * 9.0) * 0.15;
            skyColor = mix(skyCol, horizonColor, clamp(horizonHaze, 0.0, 1.0));
        } else {
            // Atmospheric mist below the horizon: continuous with `horizonColor` at rayDir.y = 0
            // and gently deeper downwards so distant fogged valleys blend seamlessly into the sky.
            float groundT = smoothstep(0.0, 1.0, clamp(-rayDir.y * 1.6, 0.0, 1.0));
            vec3 lowerMist = horizonColor * vec3(0.62, 0.65, 0.69);
            skyColor = mix(horizonColor, lowerMist, groundT);
        }
    }

    // Composite premultiplied scene (already attenuated by distance fog in g_buffer_merge) over sky:
    // at `fog == 1.0` (`backAlbedo == 0`), distant geometry becomes bit-for-bit identical to sky.
    vec3 mainColor = skyColor * (1.0 - backAlbedo.a) + backAlbedo.rgb;

    // Alpha: how much of the pixel is sky, for the sun rays
    outAlbedo = vec4(mainColor, 1.0 - backAlbedo.a);
}
