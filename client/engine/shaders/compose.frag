#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D source;

layout(push_constant) uniform PushConstants {
    uint encode_srgb;
};

void main() {
    vec4 color = texture(source, inUV);
    if (encode_srgb != 0u) {
        color.rgb = linear_to_srgb(clamp(color.rgb, vec3(0.0), vec3(1.0)));
    }
    outColor = color;
}
