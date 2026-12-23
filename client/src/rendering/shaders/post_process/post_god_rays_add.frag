#version 450
#extension GL_GOOGLE_include_directive : require
#include "../../../../engine/shaders/common.glsl"

// Adds the sun rays of `post_god_rays.frag` to the frame.

layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outColor;

layout(binding = 0) uniform sampler2D previousComposition;
layout(binding = 5) uniform sampler2D rays;

void main() {
    vec4 color = texture(previousComposition, inUV);
    outColor = vec4(color.rgb + blurred3x3(rays, inUV).rgb, color.a);
}
