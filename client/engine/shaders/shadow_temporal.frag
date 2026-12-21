#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "temporal.glsl"

layout(location = 0) in vec2 inUV;

// .r: shadow visibility, .g: history length
layout(location = 0) out vec2 outShadowHistory;

layout(binding = 0) uniform sampler2D gPosition;
layout(binding = 1) uniform sampler2D gNormal;
layout(binding = 2) uniform sampler2D gDepth;
layout(binding = 3) uniform sampler2D gDirect;
layout(binding = 4) uniform sampler2D prevDepth;
layout(binding = 5) uniform sampler2D prevNormal;
layout(binding = 6) uniform sampler2D shadowHistoryPrev;
layout(binding = 7) uniform sampler2D shadowMaps[SHADOW_CASCADES];

layout(binding = 8, scalar) uniform FrameInfoBlock {
    FrameInfo info;
};

#define GOLDEN_ANGLE 2.39996323
#define BLOCKER_SAMPLES 8
#define PCF_SAMPLES 12
#define SUN_PENUMBRA_SCALE 0.018
#define SHADOW_CASCADE_BLEND 0.08
#define MAX_HISTORY 10.0

float sampleCascadePCSS(
    int cascade,
    vec3 uvDepth,
    vec2 depthSlope,
    float texel,
    float depthRange,
    float angleOffset
) {
    vec2 mapSize = vec2(textureSize(shadowMaps[cascade], 0));
    float uvPerBlock = 1.0 / (texel * mapSize.x);

    float searchUV = min(0.45, 7.0 * texel) * uvPerBlock;
    float blockerSum = 0.0;
    float blockers = 0.0;
    for (int k = 0; k < BLOCKER_SAMPLES; k++) {
        float r = sqrt((float(k) + 0.5) / float(BLOCKER_SAMPLES)) * searchUV;
        float theta = float(k) * GOLDEN_ANGLE + angleOffset;
        vec2 off = vec2(cos(theta), sin(theta)) * r;
        float sampleDepth = texture(shadowMaps[cascade], uvDepth.xy + off).r;
        float receiver = uvDepth.z + dot(depthSlope, off);
        if (sampleDepth > receiver) {
            blockerSum += sampleDepth;
            blockers += 1.0;
        }
    }
    if (blockers <= 0.0) {
        return 1.0;
    }

    float avgBlocker = blockerSum / blockers;
    float blockerDist = max(avgBlocker - uvDepth.z, 0.0) * depthRange;
    float penumbraBlocks = clamp(
        blockerDist * SUN_PENUMBRA_SCALE,
        1.5 * texel,
        min(0.55, 8.0 * texel)
    );
    float filterUV = penumbraBlocks * uvPerBlock;

    float lit = 0.0;
    for (int k = 0; k < PCF_SAMPLES; k++) {
        float r = sqrt((float(k) + 0.5) / float(PCF_SAMPLES)) * filterUV;
        float theta = float(k) * GOLDEN_ANGLE + angleOffset + 1.0472;
        vec2 off = vec2(cos(theta), sin(theta)) * r;
        float sampleDepth = texture(shadowMaps[cascade], uvDepth.xy + off).r;
        float receiver = uvDepth.z + dot(depthSlope, off);
        lit += step(sampleDepth, receiver);
    }
    return lit / float(PCF_SAMPLES);
}

float evaluateDirectShadow(vec3 pos, vec3 normal, bool isFoliage, float angleOffset) {
    vec3 toLight = info.light_dir.xyz;
    vec3 helper = abs(normal.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(normal, helper));
    vec3 bitangent = cross(normal, tangent);

    float visibility = 0.0;
    float remaining = 1.0;
    for (int i = 0; i < SHADOW_CASCADES && remaining > 0.0; i++) {
        float texel = info.shadow_texel_sizes[i];
        vec3 p = isFoliage
            ? pos + normal * (1.2 * texel) + toLight * (2.5 * texel)
            : pos + normal * (1.5 * texel) + toLight * texel;
        mat4 toShadow = info.shadow_cascades[i];
        vec4 clip = toShadow * vec4(p, 1.0);
        vec2 uv = vec2(clip.x, -clip.y) * 0.5 + 0.5;
        vec2 border = min(uv, 1.0 - uv);
        float inside = min(border.x, border.y);
        if (inside <= 0.01 || clip.z <= 0.0) {
            continue;
        }

        vec2 depthSlope = vec2(0.0);
        if (!isFoliage) {
            vec3 du = (toShadow * vec4(tangent, 0.0)).xyz * vec3(0.5, -0.5, 1.0);
            vec3 dv = (toShadow * vec4(bitangent, 0.0)).xyz * vec3(0.5, -0.5, 1.0);
            float uvPerBlock = 1.0 / (texel * float(textureSize(shadowMaps[i], 0).x));
            float minDet = 0.1 * uvPerBlock * uvPerBlock;
            float det = du.x * dv.y - dv.x * du.y;
            det = det >= 0.0 ? max(det, minDet) : min(det, -minDet);
            depthSlope = vec2(du.z * dv.y - dv.z * du.y, dv.z * du.x - du.z * dv.x) / det;
        }

        float depthRange = 1.0 / max(length(vec3(toShadow[0][2], toShadow[1][2], toShadow[2][2])), 1e-6);
        float weight = smoothstep(0.01, SHADOW_CASCADE_BLEND, inside);
        visibility += remaining * weight * sampleCascadePCSS(
            i,
            vec3(uv, clip.z),
            depthSlope,
            texel,
            depthRange,
            angleOffset
        );
        remaining *= 1.0 - weight;
    }
    return visibility + remaining;
}

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float depth = texelFetch(gDepth, pixel, 0).r;
    vec4 direct = texelFetch(gDirect, pixel, 0);

    if (depth <= 0.0 || all(lessThanEqual(direct.rgb, vec3(0.0)))) {
        outShadowHistory = vec2(1.0, 1.0);
        return;
    }

    vec3 worldPos = texelFetch(gPosition, pixel, 0).xyz;
    vec3 normal = sphericalAnglesToNormal(texelFetch(gNormal, pixel, 0).xy);
    bool isFoliage = direct.a > 0.5;
    vec3 shadowNormal = dot(normal, info.light_dir.xyz) >= 0.0 ? normal : -normal;

    float angleOffset = temporalNoise(gl_FragCoord.xy, info.temporal_frame.x) * (2.0 * M_PI);
    float currentVis = evaluateDirectShadow(worldPos, shadowNormal, isFoliage, angleOffset);

    float outVis = currentVis;
    float outLen = 1.0;

    if (info.temporal_reproj.w > 0.5) {
        vec4 reproj = temporalReproject(worldPos, info);
        if (
            reproj.w > 0.0
            && all(greaterThanEqual(reproj.xy, vec2(0.0)))
            && all(lessThan(reproj.xy, vec2(1.0)))
        ) {
            vec2 frameSize = vec2(info.frame_size);
            ivec2 maxPixel = ivec2(info.frame_size) - ivec2(1);
            vec2 prevCoord = reproj.xy * frameSize - 0.5;
            ivec2 base = ivec2(floor(prevCoord));
            vec2 frac = prevCoord - vec2(base);
            float expectedLin = temporalLinearDepth(reproj.z, info.camera.z_near);

            float sumVis = 0.0;
            float sumLen = 0.0;
            float sumW = 0.0;
            for (int dy = 0; dy <= 1; dy++) {
                float wy = dy == 0 ? (1.0 - frac.y) : frac.y;
                for (int dx = 0; dx <= 1; dx++) {
                    float wx = dx == 0 ? (1.0 - frac.x) : frac.x;
                    ivec2 p = clamp(base + ivec2(dx, dy), ivec2(0), maxPixel);
                    float pd = texelFetch(prevDepth, p, 0).r;
                    vec3 pn = sphericalAnglesToNormal(texelFetch(prevNormal, p, 0).xy);
                    float w = wx * wy * temporalHistoryWeight(expectedLin, normal, pd, pn, info.camera.z_near);
                    if (w > 0.0) {
                        vec2 h = texelFetch(shadowHistoryPrev, p, 0).rg;
                        sumVis += h.r * w;
                        sumLen += h.g * w;
                        sumW += w;
                    }
                }
            }

            if (sumW > 0.01) {
                float histVis = sumVis / sumW;
                float histLen = min(sumLen / sumW + 1.0, MAX_HISTORY);
                float fastChange = smoothstep(0.18, 0.55, abs(currentVis - histVis));
                float alpha = mix(max(1.0 / histLen, 0.12), 0.45, fastChange);
                outVis = mix(histVis, currentVis, alpha);
                outLen = mix(histLen, 2.0, fastChange);
            }
        }
    }

    outShadowHistory = vec2(outVis, outLen);
}
