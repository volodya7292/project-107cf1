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
    vec3 world_pos;
    // Distance from the middle of the line and half the line width, in pixels
    noperspective vec2 edge;
} vs_out;

// Line width relative to the frame height (about 2 pixels at 1080p)
const float LINE_WIDTH = 0.0019;
// Extra pixels on each side where the line fades out (anti-aliasing)
const float FRINGE = 1.0;
const float NEAR_W = 1e-3;

void main() {
    vec3 camPos = info.camera.pos.xyz;
    vec3 world = (model * vec4(inPosition, 1.0)).xyz;
    vec3 worldOther = (model * vec4(inOther, 1.0)).xyz;

    vec4 clip = info.camera.proj_view * vec4(world, 1.0);
    vec4 clipOther = info.camera.proj_view * vec4(worldOther, 1.0);

    // Nothing hides the lines, so the box hides its own back edges: those where both faces
    // next to the edge turn away from the camera
    vec3 localCam = (inverse(model) * vec4(camPos, 1.0)).xyz;
    vec3 facing = (localCam - inPosition) * inOutward;
    bool backEdge = max(facing.x, max(facing.y, facing.z)) <= 0.0;

    // Cut the edge at the camera plane, so the direction on screen stays valid
    if (backEdge || (clip.w < NEAR_W && clipOther.w < NEAR_W)) {
        // Hidden, or entirely behind the camera: outside the clip volume
        gl_Position = vec4(2.0, 2.0, 0.5, 1.0);
        vs_out.world_pos = world;
        vs_out.edge = vec2(0.0);
        return;
    }
    if (clip.w < NEAR_W) {
        clip = mix(clipOther, clip, (clipOther.w - NEAR_W) / (clipOther.w - clip.w));
    } else if (clipOther.w < NEAR_W) {
        clipOther = mix(clip, clipOther, (clip.w - NEAR_W) / (clip.w - clipOther.w));
    }

    vec2 frameSize = vec2(info.frame_size);
    vec2 screen = clip.xy / clip.w * frameSize;
    vec2 screenOther = clipOther.xy / clipOther.w * frameSize;
    vec2 delta = screen - screenOther;
    vec2 dir = dot(delta, delta) > 1e-8 ? normalize(delta) : vec2(1.0, 0.0);
    vec2 normal = vec2(-dir.y, dir.x);

    // Half a line width and the fringe sideways and past the end, so lines meet at the corners
    float halfWidth = 0.5 * LINE_WIDTH * frameSize.y;
    float reach = halfWidth + FRINGE;
    vec2 offsetPixels = (normal * inSide + dir) * reach;
    clip.xy += offsetPixels * 2.0 / frameSize * clip.w;

    vs_out.world_pos = world;
    vs_out.edge = vec2(inSide * reach, halfWidth);
    writeOutput(clip);
}
