#version 450
#extension GL_GOOGLE_include_directive : require
#include "sky.glsl"

layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outMainColor;

layout(binding = 0) uniform sampler2D gPosition;
layout(binding = 1) uniform sampler2D gAlbedo;
layout(binding = 2) uniform sampler2D gSpecular;
layout(binding = 3) uniform sampler2D gEmissive;
layout(binding = 4) uniform sampler2D gNormal;
layout(binding = 5) uniform sampler2D gDepth;

layout(binding = 6, scalar) uniform FrameInfoBlock {
    FrameInfo info;
};

layout(binding = 7, std430) buffer TranslucentDepthsArray {
    uint depthsArray[];
};
layout(binding = 8, rgba8) uniform image2DArray translucencyColorsArray;

/// Distance along the pixel's ray to a surface of reversed depth `ndcDepth` (0 is the sky).
/// `rayLen`: length of the ray per unit of view depth.
float surfaceDistance(float ndcDepth, float rayLen) {
    return ndcDepth > 0.0 ? info.camera.z_near / ndcDepth * rayLen : 1e9;
}

/// How much of a surface `dist` blocks away is left by the fog that hides the edge of the loaded
/// world: the rest of it is the sky, put behind it by `post_sky.frag`.
float fogVisibility(float dist, float fogStart, float fogEnd) {
    if (fogEnd <= 0.0) {
        return 1.0;
    }
    return 1.0 - smoothstep(fogStart, fogEnd, dist);
}

void main() {
    ivec2 coord = ivec2(gl_FragCoord.xy);
    uint coordIdx = info.frame_size.x * coord.y + coord.x;
    uint depthSliceSize = info.frame_size.x * info.frame_size.y;

    float fogStart = info.fog_distance.x;
    float fogEnd = info.fog_distance.y;
    bool fogged = fogEnd > 0.0;

    // The pixel's ray: its length per unit of view depth turns z_near / ndc_z into the distance
    // along it, and its height change sets how much haze it passes, which thins upwards
    vec2 frameSize = vec2(info.frame_size);
    float ct = tan(info.camera.fovy * 0.5);
    vec2 clipCoord = gl_FragCoord.xy / frameSize * 2.0 - 1.0;
    vec3 viewRay = vec3(clipCoord * vec2(ct * (frameSize.x / frameSize.y), -ct), -1.0);
    float rayLen = length(viewRay);
    float rayDirY = (mat3(info.camera.viewInverse) * viewRay).y / rayLen;
    vec3 hazeColor = info.horizon_color.rgb;

    vec3 transpPremul = vec3(0.0);
    float transpVisAlpha = 0.0;
    float transpAlpha = 0.0;
    float lastOitDepth = 0.0;

    // Collect translucency front-to-back in premultiplied form, each layer in the haze and the fog
    // at its distance, so `post_sky.frag` fills the fogged remainder with exact sky color.
    // Each used layer is reset here for the next frame, which replaces clearing both arrays every frame.
    for (uint i = 0; i < OIT_N_CLOSEST_LAYERS; i++) {
        uint depthIdx = coordIdx + i * depthSliceSize;
        uint rawDepth = depthsArray[depthIdx];
        if (rawDepth == FARTHEST_DEPTH_UINT) {
            // The following layers do not contain any colors, stop the loop
            break;
        }
        lastOitDepth = uintBitsToFloat(rawDepth);
        float dist = surfaceDistance(lastOitDepth, rayLen);
        float vis = fogVisibility(dist, fogStart, fogEnd);
        float haze = fogged ? hazeTransmittance(info.haze, rayDirY, dist) : 1.0;
        vec4 nextColor = imageLoad(translucencyColorsArray, ivec3(coord, i));
        float weight = nextColor.a * (1.0 - transpAlpha);
        transpPremul += mix(hazeColor, nextColor.rgb, haze) * (weight * vis);
        transpVisAlpha += weight * vis;
        transpAlpha += weight;

        depthsArray[depthIdx] = FARTHEST_DEPTH_UINT;
        imageStore(translucencyColorsArray, ivec3(coord, i), vec4(0));
    }

    vec4 solidColor = texture(gAlbedo, inUV);
    vec4 emission = texture(gEmissive, inUV);
    float solidDepth = texture(gDepth, inUV).r;
    float effectiveDepth = solidDepth > 0.0 ? solidDepth : lastOitDepth;
    float solidDist = surfaceDistance(effectiveDepth, rayLen);
    float solidVis = fogVisibility(solidDist, fogStart, fogEnd);
    float solidHaze = fogged ? hazeTransmittance(info.haze, rayDirY, solidDist) : 1.0;

    // Combine solid albedo with un-clamped HDR emission, in the haze and the fog
    vec3 solidPremul = (solidColor.rgb * solidColor.a + emission.rgb) * solidHaze
        + hazeColor * (solidColor.a * (1.0 - solidHaze));
    solidPremul *= solidVis;

    // Composite translucency over solid (premultiplied output; `1 - mainColor.a` is sky + fog)
    float solidRemain = 1.0 - transpAlpha;
    vec4 mainColor;
    mainColor.rgb = transpPremul + solidPremul * solidRemain;
    mainColor.a = transpVisAlpha + (solidColor.a * solidVis) * solidRemain;

    outMainColor = mainColor;
}
