#version 450
#extension GL_GOOGLE_include_directive : require

#include "../../../engine/shaders/text_char_frag_template.glsl"

void main() {
    float opacity, sd;
    calculateCharShading(0.5, opacity, sd);

    // Text is visible from both sides: orient the normal towards the camera
    vec3 normal = normalize(vs_in.worldNormal);
    if (dot(normal, info.camera.pos.xyz - vs_in.worldPos) < 0.0) {
        normal = -normal;
    }

    writeOutput(
        vs_in.worldPos,
        1.0,
        vec4(vs_in.color.rgb, vs_in.color.a * opacity),
        vec4(0.0),
        vec3(0.0),
        normal
    );
}
