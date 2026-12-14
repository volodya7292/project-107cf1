#version 450
#extension GL_GOOGLE_include_directive : require
#define ENGINE_VERTEX_SHADER
#include "../../../engine/shaders/object3d.glsl"

// Each edge of the box is a quad that the vertex shader widens on screen, so lines keep the
// same width in pixels at every distance

layout(location = 0) in vec3 inPosition;
// The edge's other end
layout(location = 1) in vec3 inOther;
// -1 or 1: the side of the edge this vertex moves to
layout(location = 2) in float inSide;
// Sum of the outward normals of the two faces next to the edge
layout(location = 3) in vec3 inOutward;

layout(set = SET_GENERAL_PER_FRAME, binding = BINDING_FRAME_INFO, scalar) uniform FrameData {
    FrameInfo info;
};
layout(set = SET_PER_OBJECT, binding = BINDING_OBJECT_INFO) uniform ObjectData {
    mat4 model;
};

layout(location = 0) out Output {
    // Screen-space endpoints (xy in pixels, z in reversed-Z NDC) of the clipped 3D edge
    flat vec3 edge_a;
    flat vec3 edge_b;
    flat float half_width;
} vs_out;

// Line width relative to frame height (~3.5 px at 1080p) and 1 px anti-aliasing fringe
const float LINE_WIDTH = 0.0032;
const float FRINGE = 1.0;
const float NEAR_W = 1e-3;

void main() {
    vec3 camPos = info.camera.pos.xyz;
    vec3 world = (model * vec4(inPosition, 1.0)).xyz;
    vec3 worldOther = (model * vec4(inOther, 1.0)).xyz;

    vec4 clip = info.camera.proj_view * vec4(world, 1.0);
    vec4 clipOther = info.camera.proj_view * vec4(worldOther, 1.0);

    // Hide the box's own back edges: those where both adjacent faces turn away from the camera
    vec3 localCam = (inverse(model) * vec4(camPos, 1.0)).xyz;
    vec3 facing = (localCam - inPosition) * inOutward;
    bool backEdge = max(facing.x, max(facing.y, facing.z)) <= 0.0;

    // Clip slightly past z_near so perspective division stays valid and ndc.z stays within [0, 1]
    float nearW = max(NEAR_W, info.camera.z_near * 1.001);
    if (backEdge || (clip.w < nearW && clipOther.w < nearW)) {
        gl_Position = vec4(2.0, 2.0, 0.5, 1.0);
        vs_out.edge_a = vec3(0.0);
        vs_out.edge_b = vec3(0.0);
        vs_out.half_width = 0.0;
        return;
    }
    if (clip.w < nearW) {
        clip = mix(clipOther, clip, (clipOther.w - nearW) / (clipOther.w - clip.w));
    } else if (clipOther.w < nearW) {
        clipOther = mix(clip, clipOther, (clip.w - nearW) / (clip.w - clipOther.w));
    }

    vec2 frameSize = vec2(info.frame_size);
    vec3 ndc = clip.xyz / clip.w;
    vec3 ndcOther = clipOther.xyz / clipOther.w;
    vec2 screen = ndc.xy * frameSize;
    vec2 screenOther = ndcOther.xy * frameSize;
    vec2 delta = screen - screenOther;
    vec2 dir = dot(delta, delta) > 1e-8 ? normalize(delta) : vec2(1.0, 0.0);
    vec2 normal = vec2(-dir.y, dir.x);

    // Negated viewport height flips ndc.y relative to gl_FragCoord.y
    vec2 pixelA = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * frameSize;
    vec2 pixelB = vec2(ndcOther.x * 0.5 + 0.5, 0.5 - ndcOther.y * 0.5) * frameSize;

    // Extend sideways and past both ends to enclose the rounded capsule caps and AA fringe
    float halfWidth = 0.5 * LINE_WIDTH * frameSize.y;
    float reach = halfWidth + FRINGE;
    vec2 offsetPixels = (normal * inSide + dir) * reach;
    clip.xy += offsetPixels * 2.0 / frameSize * clip.w;

    vs_out.edge_a = vec3(pixelA, ndc.z);
    vs_out.edge_b = vec3(pixelB, ndcOther.z);
    vs_out.half_width = halfWidth;
    writeOutput(clip);
}
