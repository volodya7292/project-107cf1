#version 450
#extension GL_GOOGLE_include_directive : require
#define ENGINE_VERTEX_SHADER
#include "../../../engine/shaders/object3d.glsl"
#include "liquid_wave.glsl"
#include "shared_constants.h"

layout(location = 0) in uvec4 inPack1;
layout(location = 1) in uint inPack2;

layout(set = SET_GENERAL_PER_FRAME, binding = BINDING_FRAME_INFO, scalar) uniform FrameData {
    FrameInfo info;
};
layout(set = SET_PER_OBJECT, binding = BINDING_OBJECT_INFO) uniform ObjectData {
    mat4 model;
};

layout(location = 0) out Output {
    vec2 tex_uv;
    vec3 local_pos;
    vec3 world_pos;
    vec3 surface_normal;
    uint material_id;
    float ao;
    vec2 ao_quad_uv;
    uint ao_corners;
    vec3 light;
    vec3 sky_light;
} vs_out;

// Offset of a vertex moving in the wind: slow gusts travelling over the land plus a quick flutter
// that differs per vertex, so loose quads bend instead of sliding. At most 0.1 blocks.
vec3 windSway(vec3 p, float time) {
    float gust = 0.5 + 0.5 * sin(0.11 * p.x + 0.07 * p.z + 0.6 * time);
    vec3 flutter = vec3(
        sin(1.9 * time + 1.3 * p.z + 0.7 * p.y),
        sin(2.3 * time + 1.1 * p.x + 0.9 * p.z),
        sin(1.6 * time + 1.5 * p.x + 0.6 * p.y)
    );
    vec3 lean = vec3(0.6, 0.0, 0.35) * sin(0.9 * time + 0.25 * p.x + 0.2 * p.z);
    return (lean * 0.05 + flutter * vec3(0.03, 0.015, 0.03)) * (0.35 + 0.65 * gust);
}

vec3 decodeLight(uint rawLight) {
    return vec3(
        float((rawLight >> 10) & 0x1Fu),
        float((rawLight >> 5) & 0x1Fu),
        float(rawLight & 0x1Fu)
    ) / 32.0;
}

void main() {
    vec3 inPosition = vec3(uvec3((inPack1[0] >> 16) & 0xffffu, (inPack1[0]) & 0xffffu, (inPack1[1] >> 16) & 0xffffu));
    inPosition = inPosition / float(POSITION_STEPS_PER_BLOCK) - float(POSITION_MARGIN);
    vec3 inNormal = vec3(uvec3((inPack1[1] >> 8) & 0xffu, inPack1[1] & 0xffu, (inPack1[2] >> 24) & 0xffu));
    inNormal = inNormal / 254.0 * 2.0 - 1.0;
    vec2 inTexUV = vec2(uvec2((inPack1[3] >> 16) & 0xffffu, inPack1[3] & 0xffffu));
    inTexUV = inTexUV / float(TEX_UV_STEPS_PER_UNIT);
    uint inAO = (inPack1[2] >> 16) & 0xffu;
    uint inMaterialId = inPack1[2] & ((1u << MATERIAL_ID_BITS) - 1u);
    uint inAOMode = (inPack1[2] >> MATERIAL_ID_BITS) & 7u;

    // Light levels use 15 bits each; bit 15 marks vertices of waving liquid surfaces
    bool inWaving = ((inPack2 >> 15) & 1u) != 0u;
    uint inLighting = inPack2 & 0x7fffu;
    // Bit 31 marks vertices that move in the wind
    bool inSwaying = (inPack2 >> 31) != 0u;
    uint inSkyLighting = (inPack2 >> 16) & 0x7fffu;

    vec3 light = decodeLight(inLighting);
    vec3 skyLight = decodeLight(inSkyLighting);

    vec4 world_pos = (model * vec4(inPosition.xyz, 1));
    if (inWaving) {
        vec2 wavePos = world_pos.xz + vec2(info.origin_block.xz & 1023);
        world_pos.y += liquidWaveHeight(wavePos, info.time, LIQUID_GEOMETRY_WAVES);
    }
    if (inSwaying) {
        world_pos.xyz += windSway(world_pos.xyz, info.time);
    }

    vs_out.tex_uv = inTexUV;
    vs_out.local_pos = inPosition.xyz;
    vs_out.world_pos = world_pos.xyz;
    vs_out.surface_normal = inNormal;
    vs_out.material_id = inMaterialId;
    if ((inAOMode & 1u) != 0u) {
        // AO levels of the 4 quad corners, blended in the pixel shader; bit 8 marks them
        vs_out.ao = 1.0;
        vs_out.ao_corners = inAO | 0x100u;
        vs_out.ao_quad_uv = vec2(float(inAOMode >> 1 & 1u), float(inAOMode >> 2));
    } else {
        vs_out.ao = float(inAO) / 255.0;
        vs_out.ao_corners = 0u;
        vs_out.ao_quad_uv = vec2(0.0);
    }
    vs_out.light = light;
    vs_out.sky_light = skyLight;

    writeOutput(info.camera.proj_view * world_pos);
}
