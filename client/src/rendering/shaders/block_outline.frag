#version 450
#extension GL_GOOGLE_include_directive : require

#define ENGINE_PIXEL_SHADER
// Drawn in the overlay pass, over the finished image
#define ENGINE_PIXEL_SHADER_UI
#include "../../../engine/shaders/object3d.glsl"

layout(location = 0) in Output {
    vec3 world_pos;
    noperspective vec2 edge;
} vs_in;

void main() {
    // Pixel coverage of the line: opaque in the middle, fading over one pixel at the sides.
    // The opaque middle keeps the corners, where lines overlap, from getting darker.
    float coverage = clamp(vs_in.edge.y + 0.5 - abs(vs_in.edge.x), 0.0, 1.0);
    if (coverage <= 0.0) {
        discard;
    }
    writeOutput(vec4(0.04, 0.04, 0.05, coverage));
}
