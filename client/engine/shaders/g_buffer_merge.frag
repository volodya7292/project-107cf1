#version 450
#extension GL_GOOGLE_include_directive : require
#include "sky.glsl"
#include "noise.glsl"
#include "clouds.glsl"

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
layout(binding = 8, rgba16f) uniform image2DArray translucencyColorsArray;
layout(binding = 9) uniform sampler2D gShadowMask;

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

    vec4 solidColor = texture(gAlbedo, inUV);
    vec4 emission = texture(gEmissive, inUV);
    float solidDepth = texture(gDepth, inUV).r;
    float solidDist = solidDepth > 0.0 ? surfaceDistance(solidDepth, rayLen) : 1e9;

    if (solidDepth > 0.0) {
        vec3 solidDirect = texture(gSpecular, inUV).rgb;
        if (any(greaterThan(solidDirect, vec3(0.0)))) {
            vec3 solidPos = texture(gPosition, inUV).xyz;
            float shadowVis = texture(gShadowMask, inUV).r;
            float cloudVis = cloudShadow(
                solidPos,
                info.light_dir.xyz,
                info.origin_block,
                info.origin_offset,
                info.clouds
            );
            solidColor.rgb += solidDirect * (shadowVis * cloudVis);
        }
    }

    vec3 transpPremul = vec3(0.0);
    float transpVisAlpha = 0.0;
    float transpAlpha = 0.0;
    float lastOitDepth = 0.0;
    bool hasTransp = false;

    // Depth-based water shading when looking down onto a solid bed through translucent water:
    // shallow water stays crystal-clear & turquoise with a soft wavy shore edge, while deeper
    // water absorbs red/green light smoothly so blocky seabed steps dissolve naturally.
    bool lookingIntoWater = false;
    float waterDepth = 0.0;
    vec3 waterTransmittance = vec3(1.0);
    float causticBoost = 0.0;
    float shoreSoft = 0.0;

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

        if (!hasTransp) {
            hasTransp = true;
            if (solidDepth > 0.0 && solidDist > dist) {
                lookingIntoWater = true;
                float rawPath = solidDist - dist;
                vec3 solidPos = texture(gPosition, inUV).xyz;
                vec2 bedXZ = solidPos.xz + vec2(info.origin_block.xz & 1023);
                // Organic shore modulation breaks up straight voxel shore edges
                float edgeNoise = simplexPerlin2D(bedXZ * 0.52 + vec2(info.time * 0.22, -info.time * 0.16));
                waterDepth = max(rawPath + edgeNoise * 0.22 * smoothstep(0.0, 0.5, rawPath), 0.0);

                // Smooth shallow-to-deep opacity: clear turquoise near sand, rich calm blue in depth
                float depthMix = 1.0 - exp(-waterDepth * 0.36);
                nextColor.a = mix(0.14, 0.94, depthMix);

                // Warm turquoise tint in shallows transitioning to deep water color
                vec3 shallowTint = nextColor.rgb * vec3(1.10, 1.24, 1.08);
                nextColor.rgb = mix(shallowTint, nextColor.rgb, smoothstep(0.3, 3.2, waterDepth));

                // Soft, subtle shore shimmer along the shallow water edge
                float foamWave = simplexPerlin2D(bedXZ * 0.85 - vec2(info.time * 0.28, info.time * 0.19));
                float edgeBand = (1.0 - smoothstep(0.04, 0.36 + foamWave * 0.10, rawPath))
                    * smoothstep(0.0, 0.06, rawPath);
                shoreSoft = edgeBand * 0.18 * (1.0 - smoothstep(20.0, 65.0, dist));
                vec3 shoreCol = mix(info.horizon_color.rgb, vec3(0.95, 0.98, 1.0), 0.35);
                nextColor.rgb = mix(nextColor.rgb, shoreCol, shoreSoft);
                nextColor.a = max(nextColor.a, shoreSoft * 1.4);

                // Beer-Lambert light absorption on the submerged seabed (red fades first)
                waterTransmittance = exp(-waterDepth * vec3(0.46, 0.21, 0.12));

                // Gentle sunlit caustics on shallow sand/gravel
                float causticRange = smoothstep(0.12, 0.65, rawPath)
                    * (1.0 - smoothstep(2.0, 4.6, rawPath))
                    * (1.0 - smoothstep(16.0, 55.0, solidDist));
                if (causticRange > 0.001) {
                    float c1 = simplexPerlin2D(bedXZ * 0.72 + vec2(info.time * 0.28, -info.time * 0.18));
                    float c2 = simplexPerlin2D(bedXZ * 0.95 + vec2(-info.time * 0.20, info.time * 0.25));
                    float pattern = smoothstep(0.18, 0.75, 1.0 - abs(c1 + c2 * 0.7));
                    causticBoost = pattern * causticRange * 0.16;
                }
            } else if (solidDepth == 0.0 && rayDirY < 0.0) {
                // Deep distant water beyond loaded seabed
                nextColor.a = max(nextColor.a, 0.90);
            }
        }

        float weight = nextColor.a * (1.0 - transpAlpha);
        transpPremul += mix(hazeColor, nextColor.rgb, haze) * (weight * vis);
        transpVisAlpha += weight * vis;
        transpAlpha += weight;

        depthsArray[depthIdx] = FARTHEST_DEPTH_UINT;
        imageStore(translucencyColorsArray, ivec3(coord, i), vec4(0));
    }

    float effectiveDepth = solidDepth > 0.0 ? solidDepth : lastOitDepth;
    float effectiveSolidDist = surfaceDistance(effectiveDepth, rayLen);
    float solidVis = fogVisibility(effectiveSolidDist, fogStart, fogEnd);
    float solidHaze = fogged ? hazeTransmittance(info.haze, rayDirY, effectiveSolidDist) : 1.0;

    // Apply underwater depth absorption & soft caustics to the submerged bed
    vec3 bedRgb = solidColor.rgb;
    if (lookingIntoWater) {
        bedRgb = bedRgb * waterTransmittance * (1.0 + causticBoost);
    }

    // Combine solid albedo with un-clamped HDR emission, in the haze and the fog
    vec3 solidPremul = (bedRgb * solidColor.a + emission.rgb) * solidHaze
        + hazeColor * (solidColor.a * (1.0 - solidHaze));
    solidPremul *= solidVis;

    // Composite translucency over solid (premultiplied output; `1 - mainColor.a` is sky + fog)
    float solidRemain = 1.0 - transpAlpha;
    vec4 mainColor;
    mainColor.rgb = transpPremul + solidPremul * solidRemain;
    mainColor.a = transpVisAlpha + (solidColor.a * solidVis) * solidRemain;

    outMainColor = mainColor;
}
