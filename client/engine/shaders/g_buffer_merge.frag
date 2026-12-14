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

// layout(binding = 9) uniform sampler2D mainShadowMap;

// layout(binding = 10, scalar) uniform MainShadowInfoBlock {
//     mat4 lightView;
//     mat4 lightProjView;
//     vec4 lightDir;
// } mainShadowInfo;


// float calc_shadow(vec3 worldPos, vec3 normal) {

//     vec4 worldPosLightClipSpace = mainShadowInfo.lightProjView * vec4(worldPos, 1);
//     worldPosLightClipSpace = shadowClipPosMapping(worldPosLightClipSpace);
//     worldPosLightClipSpace.y = -worldPosLightClipSpace.y;

//     vec3 worldPosLightNDC = worldPosLightClipSpace.xyz / worldPosLightClipSpace.w;
//     vec2 worldPosLightNorm = worldPosLightNDC.xy * 0.5 + 0.5;
//     float depthAtWorldPos = worldPosLightNDC.z;

//     float shadowFactor = 0;
//     float pfcRange = 4;
//     uint samples = 8;

//     uint texId = floatBitsToUint(worldPos.x) ^ floatBitsToUint(worldPos.y) ^ floatBitsToUint(worldPos.z);
//     ivec2 texSize = textureSize(mainShadowMap, 0).xy;
//     vec2 texelSize = 1.0 / texSize;

//     vec4 normalOffset = mainShadowInfo.lightView * vec4(normal, 0);
//     normalOffset.y = -normalOffset.y;

//     for (int i = 0; i < samples; i++) {
//     	vec2 jitter = r2_seq_2d(texId + i) * 2.0 - 1.0;
//     	jitter += normalOffset.xy;
//     	jitter *= pfcRange;

//     	vec2 offset = texelSize * jitter;
//         float shadowMapDepth = texture(mainShadowMap, worldPosLightNorm.xy + offset).r;

//         float bias = 0.0001;// max(0.5 * (1.0 - dot(normal, -mainShadowInfo.lightDir.xyz)), 0.001);

//         float shadow = float((depthAtWorldPos + bias) > shadowMapDepth);
//         shadowFactor += shadow;
//     }

//     shadowFactor /= samples;

//     return shadowFactor;
// }

void main() {
    ivec2 coord = ivec2(gl_FragCoord.xy);
    uint coordIdx = info.frame_size.x * coord.y + coord.x;
    uint depthSliceSize = info.frame_size.x * info.frame_size.y;

    vec3 transpPremul = vec3(0.0);
    float transpAlpha = 0.0;

    // Collect translucency front-to-back in premultiplied form. Each used layer is reset here
    // for the next frame, which replaces clearing both arrays every frame.
    for (uint i = 0; i < OIT_N_CLOSEST_LAYERS; i++) {
        uint depthIdx = coordIdx + i * depthSliceSize;
        if (depthsArray[depthIdx] == FARTHEST_DEPTH_UINT) {
            // The following layers do not contain any colors, stop the loop
            break;
        }
        vec4 nextColor = imageLoad(translucencyColorsArray, ivec3(coord, i));
        float remain = 1.0 - transpAlpha;
        transpPremul += nextColor.rgb * (nextColor.a * remain);
        transpAlpha += nextColor.a * remain;

        depthsArray[depthIdx] = FARTHEST_DEPTH_UINT;
        imageStore(translucencyColorsArray, ivec3(coord, i), vec4(0));
    }

    vec4 solidColor = texture(gAlbedo, inUV);
    vec4 emission = texture(gEmissive, inUV);

    // Combine solid albedo with un-clamped HDR emission before overlaying translucency
    vec3 solidPremul = solidColor.rgb * solidColor.a + emission.rgb;

    // Composite translucency over solid (premultiplied output for downstream sky pass)
    vec4 mainColor;
    mainColor.rgb = transpPremul + solidPremul * (1.0 - transpAlpha);
    mainColor.a = transpAlpha + solidColor.a * (1.0 - transpAlpha);

    outMainColor = mainColor;
}
