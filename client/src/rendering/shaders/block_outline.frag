#version 450
#extension GL_GOOGLE_include_directive : require

#define ENGINE_PIXEL_SHADER
#define ENGINE_PIXEL_SHADER_WORLD_OVERLAY
#include "../../../engine/shaders/object3d.glsl"

layout(location = 0) in Output {
    flat vec3 edge_a;
    flat vec3 edge_b;
    flat float half_width;
} vs_in;

const float DEPTH_TOLERANCE = 0.003;
// Allows the outer half of a line in an inner corner to sit on the adjacent sloping wall
// without clipping, while cutting off separate foreground occluders cleanly at their edge.
const float FRAG_DEPTH_TOLERANCE = 0.02;
const float DEPTH_FADE = 0.005;
const float OUTLINE_ALPHA = 0.7;
const vec3 OUTLINE_COLOR = vec3(0.04, 0.04, 0.05);

void main() {
    // Capsule SDF in pixel space; reversed-Z ndc.z is affine in screen-space t, so `center.z`
    // is the exact perspective-correct depth on the 3D edge.
    vec2 ab = vs_in.edge_b.xy - vs_in.edge_a.xy;
    float len2 = dot(ab, ab);
    float t = len2 > 1e-6 ? clamp(dot(gl_FragCoord.xy - vs_in.edge_a.xy, ab) / len2, 0.0, 1.0) : 0.0;
    vec3 center = mix(vs_in.edge_a, vs_in.edge_b, t);

    float distPx = length(gl_FragCoord.xy - center.xy);
    float coverage = clamp(vs_in.half_width + 0.5 - distPx, 0.0, 1.0);
    if (coverage <= 0.0) {
        discard;
    }

    vec2 invFrameSize = 1.0 / vec2(info.frame_size);

    // Sample the 2x2 neighborhood on the centerline and pick the farthest non-background texel:
    // keeps full line width in inner corners, while ignoring sky/far background behind a
    // foreground silhouette so hidden edges never leak along foreground borders.
    vec4 depths = textureGather(sceneDepth, center.xy * invFrameSize, 0);
    float maxZ = max(max(depths.x, depths.y), max(depths.z, depths.w));
    if (maxZ > center.z) {
        float minBlockZ = center.z * 0.9;
        vec4 candidateZ = vec4(
            depths.x < minBlockZ ? maxZ : depths.x,
            depths.y < minBlockZ ? maxZ : depths.y,
            depths.z < minBlockZ ? maxZ : depths.z,
            depths.w < minBlockZ ? maxZ : depths.w
        );
        float sceneZ = min(min(candidateZ.x, candidateZ.y), min(candidateZ.z, candidateZ.w));
        float relBehind = 1.0 - center.z / sceneZ;
        coverage *= 1.0 - smoothstep(DEPTH_TOLERANCE, DEPTH_TOLERANCE + DEPTH_FADE, relBehind);
    }

    // Clip line width and capsule caps where this fragment itself lands on a foreground occluder
    float fragZ = textureLod(sceneDepth, gl_FragCoord.xy * invFrameSize, 0.0).r;
    if (fragZ > center.z) {
        float fragBehind = 1.0 - center.z / fragZ;
        coverage *= 1.0 - smoothstep(FRAG_DEPTH_TOLERANCE, FRAG_DEPTH_TOLERANCE + DEPTH_FADE, fragBehind);
    }

    if (coverage <= 0.0) {
        discard;
    }

    // Premultiplied RGB paired with BlendOp::MAX keeps color and opacity uniform at corners
    float alpha = coverage * OUTLINE_ALPHA;
    writeOutput(vec4(OUTLINE_COLOR * alpha, alpha));
}
