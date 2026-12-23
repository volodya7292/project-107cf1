#version 450
#extension GL_GOOGLE_include_directive : require
#define ENGINE_VERTEX_SHADER
#include "../../../engine/shaders/object3d.glsl"
#include "../../../engine/shaders/liquid_wave.glsl"
#include "wind.glsl"
#include "shared_constants.h"

layout(location = 0) in uvec4 inPack1;
layout(location = 1) in uint inPack2;

layout(set = SET_GENERAL_PER_FRAME, binding = BINDING_FRAME_INFO, scalar) uniform FrameData {
    FrameInfo info;
};
layout(set = SET_PER_OBJECT, binding = BINDING_OBJECT_INFO) uniform ObjectData {
    mat4 model;
    float presenceOpacity;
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
    float presenceOpacity;
} vs_out;

// How much closer overlays are to the camera in the depth buffer, relative to their distance: far
// more than the rounding of depths and far less than any distance between surfaces.
#define OVERLAY_DEPTH_BIAS (1.0 / 16384.0)

vec3 decodeLight(uint rawLight) {
    return vec3(
        float((rawLight >> 10) & 0x1Fu),
        float((rawLight >> 5) & 0x1Fu),
        float(rawLight & 0x1Fu)
    ) / 32.0;
}

void main() {
    vs_out.presenceOpacity = presenceOpacity;

    vec3 inPosition = vec3(uvec3((inPack1[0] >> 16) & 0xffffu, (inPack1[0]) & 0xffffu, (inPack1[1] >> 16) & 0xffffu));
    inPosition = inPosition / float(POSITION_STEPS_PER_BLOCK) - float(POSITION_MARGIN);
    vec3 inNormal = vec3(uvec3((inPack1[1] >> 8) & 0xffu, inPack1[1] & 0xffu, (inPack1[2] >> 24) & 0xffu));
    inNormal = inNormal / 254.0 * 2.0 - 1.0;
    bool inOverlay = (inPack1[3] >> 31) != 0u;
    vec2 inTexUV = vec2(uvec2((inPack1[3] >> 16) & 0x7fffu, inPack1[3] & 0xffffu));
    inTexUV = inTexUV / float(TEX_UV_STEPS_PER_UNIT);
    uint inAO = (inPack1[2] >> 16) & 0xffu;
    uint inMaterialId = inPack1[2] & ((1u << MATERIAL_ID_BITS) - 1u);
    uint inAOPlace = (inPack1[2] >> MATERIAL_ID_BITS) & 15u;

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
        vec2 wavePos = liquidWavePos(world_pos.xyz, info.origin_block, info.origin_offset);
        // Down from the level of the block: the crests do not get above the shore. Where the liquid is
        // shallow, the waves are lower, so that they do not sink into the ground
        float level = inPosition.y - ceil(inPosition.y) + 1.0;
        world_pos.y += level * (liquidWaveHeight(wavePos, info.time, LIQUID_GEOMETRY_WAVES) - LIQUID_SWELL_HEIGHT);
    }
    if (inSwaying) {
        vec3 windPos = world_pos.xyz + info.origin_offset.xyz + vec3(info.origin_block.xyz & 1023);
        world_pos.xyz += inAOPlace == AO_PLACE_HEIGHT
            ? plantSway(windPos, float(inAO) / 255.0 * float(PLANT_HEIGHT_RANGE), info.time)
            : leafSway(windPos, info.time);
    }

    vs_out.tex_uv = inTexUV;
    vs_out.local_pos = inPosition.xyz;
    vs_out.world_pos = world_pos.xyz;
    vs_out.surface_normal = inNormal;
    vs_out.material_id = inMaterialId;
    if (inAOPlace != 0u && inAOPlace != AO_PLACE_HEIGHT) {
        // AO levels of the 4 face corners, blended in the pixel shader; bit 8 marks them
        vs_out.ao = 1.0;
        vs_out.ao_corners = inAO | 0x100u;
        vs_out.ao_quad_uv = vec2(float((inAOPlace - 1u) % 3u), float((inAOPlace - 1u) / 3u)) * 0.5;
    } else {
        vs_out.ao = float(inAO) / 255.0;
        vs_out.ao_corners = 0u;
        vs_out.ao_quad_uv = vec2(0.0);
    }
    vs_out.light = light;
    vs_out.sky_light = skyLight;

    mat4 projView = info.camera.proj_view;
    vec4 clipPos = projView * world_pos;
    // Only the depth of an overlay moves towards the camera: lifted off the quad below, it would
    // leave a gap at its edges. Shadow maps (orthographic) need no order.
    if (inOverlay && isPerspective(projView)) {
        clipPos.z *= 1.0 + OVERLAY_DEPTH_BIAS;
    }
    writeOutput(clipPos);
}
