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
/// Few lookups at places that turn from frame to frame: the history adds them up to a soft edge.
#define SHADOW_SAMPLES 4
/// Lookups where there is no history
#define FIRST_SHADOW_SAMPLES 16
/// How far around the point they are, in texels of the shadow map
#define SHADOW_SAMPLE_RADIUS 2.5
#define SHADOW_CASCADE_BLEND 0.08
#define MAX_HISTORY 10.0
/// The history of a point away from soft edges is wrong if it differs by more than this. At the rim of
/// a soft edge, the lookups can miss it: there the history differs less.
#define CASTER_CHANGE 0.25

/// A shadow at a point. `certain`: everything around the point is lit, or nothing is.
struct Shadow {
    float visibility;
    bool certain;
};

/// The light that arrives at `uvDepth` in `cascade`. `depthSlope`: change of the surface's depth per uv.
Shadow sampleCascade(int cascade, vec3 uvDepth, vec2 depthSlope, float angleOffset, int samples) {
    // Of the texels that `textureGather` returns, from the first one of the four
    const vec2 GATHERED[4] = vec2[4](vec2(0.0, 1.0), vec2(1.0, 1.0), vec2(1.0, 0.0), vec2(0.0, 0.0));
    vec2 size = vec2(textureSize(shadowMaps[cascade], 0));
    float visibility = 0.0;
    float litTexels = 0.0;
    for (int k = 0; k < samples; k++) {
        float r = sqrt((float(k) + 0.5) / float(samples)) * SHADOW_SAMPLE_RADIUS;
        float theta = float(k) * GOLDEN_ANGLE + angleOffset;
        vec2 place = uvDepth.xy * size + vec2(cos(theta), sin(theta)) * r - 0.5;
        vec2 first = floor(place);
        vec2 part = place - first;

        vec4 surface;
        for (int i = 0; i < 4; i++) {
            surface[i] = uvDepth.z + dot(depthSlope, (first + GATHERED[i] + 0.5) / size - uvDepth.xy);
        }
        // In the middle of the four texels, it can not round to others
        vec4 lit = step(textureGather(shadowMaps[cascade], (first + 1.0) / size, 0), surface);
        visibility += mix(mix(lit.w, lit.z, part.x), mix(lit.x, lit.y, part.x), part.y);
        litTexels += dot(lit, vec4(1.0));
    }
    return Shadow(visibility / float(samples), litTexels == 0.0 || litTexels == 4.0 * float(samples));
}

Shadow evaluateDirectShadow(vec3 pos, vec3 normal, bool isFoliage, float angleOffset, int samples) {
    vec3 toLight = info.light_dir.xyz;
    vec3 helper = abs(normal.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(normal, helper));
    vec3 bitangent = cross(normal, tangent);

    Shadow shadow = Shadow(0.0, true);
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

        float weight = smoothstep(0.01, SHADOW_CASCADE_BLEND, inside);
        Shadow inCascade = sampleCascade(i, vec3(uv, clip.z), depthSlope, angleOffset, samples);
        shadow.visibility += remaining * weight * inCascade.visibility;
        shadow.certain = shadow.certain && inCascade.certain;
        remaining *= 1.0 - weight;
    }
    shadow.visibility += remaining;
    return shadow;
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

    // The shadow of the last frames there, if they show the same place
    float histVis = 0.0;
    float histLen = 0.0;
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
                histVis = sumVis / sumW;
                histLen = sumLen / sumW;
            }
        }
    }

    float angleOffset = temporalNoise(gl_FragCoord.xy, info.temporal_frame.x) * (2.0 * M_PI);
    if (histLen < 1.0) {
        Shadow first = evaluateDirectShadow(worldPos, shadowNormal, isFoliage, angleOffset, FIRST_SHADOW_SAMPLES);
        outShadowHistory = vec2(first.visibility, float(FIRST_SHADOW_SAMPLES / SHADOW_SAMPLES));
        return;
    }
    Shadow current = evaluateDirectShadow(worldPos, shadowNormal, isFoliage, angleOffset, SHADOW_SAMPLES);
    float change = abs(current.visibility - histVis);
    if (current.certain && change > CASTER_CHANGE) {
        // No soft edge is near that could explain the difference: a caster has come or gone
        outShadowHistory = vec2(current.visibility, 1.0);
        return;
    }
    histLen = min(histLen + 1.0, MAX_HISTORY);
    // More than the lookups at a soft edge differ from frame to frame
    float fastChange = smoothstep(0.55, 0.95, change);
    float alpha = mix(max(1.0 / histLen, 0.12), 0.45, fastChange);
    outShadowHistory = vec2(mix(histVis, current.visibility, alpha), mix(histLen, 2.0, fastChange));
}
