// Shared temporal reprojection and noise helpers (needs `common.glsl`).

float temporalNoise(vec2 pixel, uint frameIndex) {
    vec2 p = pixel + 5.588238 * float(frameIndex & 63u);
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

float temporalLinearDepth(float ndcDepth, float zNear) {
    return ndcDepth > 0.0 ? zNear / ndcDepth : 1e9;
}

/// `.xy`: previous UV, `.z`: previous reversed-Z depth, `.w`: clip W.
vec4 temporalReproject(vec3 worldPos, FrameInfo info) {
    vec3 prevPos = worldPos + info.temporal_reproj.xyz;
    vec4 clip = info.prev_proj_view * vec4(prevPos, 1.0);
    float invW = 1.0 / max(clip.w, 1e-6);
    vec2 uv = vec2(clip.x, -clip.y) * invW * 0.5 + 0.5;
    return vec4(uv, clip.z * invW, clip.w);
}

float temporalHistoryWeight(
    float expectedLinearDepth,
    vec3 normal,
    float prevDepth,
    vec3 prevNormal,
    float zNear
) {
    if (prevDepth <= 0.0) {
        return 0.0;
    }
    float historyLinearDepth = temporalLinearDepth(prevDepth, zNear);
    float relDepthDiff = abs(expectedLinearDepth - historyLinearDepth) / max(expectedLinearDepth, 1.0);
    float depthWeight = 1.0 - smoothstep(0.015, 0.04, relDepthDiff);
    float normalWeight = smoothstep(0.80, 0.95, dot(normal, prevNormal));
    return depthWeight * normalWeight;
}
