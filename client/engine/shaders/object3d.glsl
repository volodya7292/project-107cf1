#include "common.glsl"

#ifdef ENGINE_PIXEL_SHADER

#ifndef RENDER_GBUFFER_TRANSPARENCY
#define RENDER_GBUFFER_TRANSPARENCY 0
#endif

#ifndef RENDER_DEPTH_ONLY
#define RENDER_DEPTH_ONLY 0
#endif

#ifndef RENDER_CLOSEST_DEPTHS
#define RENDER_CLOSEST_DEPTHS 0
#endif

#if defined(ENGINE_PIXEL_SHADER_UI) || defined(ENGINE_PIXEL_SHADER_WORLD_OVERLAY)
#define ENGINE_PIXEL_SHADER_OVERLAY_OUTPUT 1
#else
#define ENGINE_PIXEL_SHADER_OVERLAY_OUTPUT 0
#endif

#if ENGINE_PIXEL_SHADER_OVERLAY_OUTPUT
#if RENDER_DEPTH_ONLY == 0
layout(location = 0) out vec4 outAlbedo;
#endif
#else
#if RENDER_DEPTH_ONLY == 0 || RENDER_CLOSEST_DEPTHS == 1 || defined(ENGINE_PIXEL_SHADER_OPAQUE)
// This helps filtering solids particularly in RENDER_CLOSEST_DEPTHS stage
// Must not be enabled at solid depths stage to be able to use `discard`, unless the shader
// defines ENGINE_PIXEL_SHADER_OPAQUE: it never removes fragments.
layout(early_fragment_tests) in;
#endif
#if RENDER_DEPTH_ONLY == 0
#if RENDER_GBUFFER_TRANSPARENCY == 1
layout(location = 0) out vec4 outAlbedo;
#else
layout(location = 0) out vec4 outPosition;
layout(location = 1) out vec4 outAlbedo;
layout(location = 2) out vec4 outSpecular;
layout(location = 3) out vec4 outEmission;
layout(location = 4) out vec4 outNormal;
#endif
#endif // RENDER_DEPTH_ONLY == 0
#endif

#if RENDER_CLOSEST_DEPTHS == 1
layout (input_attachment_index = 0, set = SET_GENERAL_PER_FRAME, binding = BINDING_SOLID_DEPTHS) uniform subpassInput inputSolidDepth;
#endif

layout(set = SET_GENERAL_PER_FRAME, binding = BINDING_FRAME_INFO, scalar) uniform FrameData {
    FrameInfo info;
};
layout(set = SET_GENERAL_PER_FRAME, binding = BINDING_MATERIAL_BUFFER, scalar) readonly buffer Materials {
    Material materials[];
};
layout(set = SET_GENERAL_PER_FRAME, binding = BINDING_ALBEDO_ATLAS) uniform sampler2D albedoAtlas;
layout(set = SET_GENERAL_PER_FRAME, binding = BINDING_SPECULAR_ATLAS) uniform sampler2D specularAtlas;
layout(set = SET_GENERAL_PER_FRAME, binding = BINDING_NORMAL_ATLAS) uniform sampler2D normalAtlas;

#ifdef ENGINE_PIXEL_SHADER_WORLD_OVERLAY
layout(set = SET_GENERAL_PER_FRAME, binding = BINDING_SCENE_DEPTH) uniform sampler2D sceneDepth;
#endif

#if !ENGINE_PIXEL_SHADER_OVERLAY_OUTPUT
layout(set = SET_GENERAL_PER_FRAME, binding = BINDING_TRANSPARENCY_DEPTHS, std430) coherent buffer TranslucentDepthsArray {
    uint depthsArray[];
};
layout(set = SET_GENERAL_PER_FRAME, binding = BINDING_TRANSPARENCY_COLORS, rgba16f) uniform image2DArray translucencyColorsArray;
#endif

#if !ENGINE_PIXEL_SHADER_OVERLAY_OUTPUT && RENDER_DEPTH_ONLY == 0
layout(set = SET_GENERAL_PER_FRAME, binding = BINDING_SHADOW_MAPS) uniform sampler2D shadowMaps[SHADOW_CASCADES];

/// Every texel near the lookup counts, with a weight that falls
/// smoothly with its distance. The weights follow the lookup continuously, and a texel that flips while
/// the light moves changes the result only by its small weight.
/// Weights at 0, 1, 2, ... texels from the lookup, linear in between; the kernel is
/// 2 * SHADOW_FILTER_RADIUS + 1 texels wide.
#define SHADOW_FILTER_RADIUS 2
#if SHADOW_FILTER_RADIUS == 2
const float SHADOW_FILTER_WEIGHTS[SHADOW_FILTER_RADIUS + 2] = float[](4.0, 3.0, 1.0, 0.0);
#define SHADOW_FILTER_SUM 12.0
#else
const float SHADOW_FILTER_WEIGHTS[SHADOW_FILTER_RADIUS + 2] = float[](16.0, 12.0, 5.0, 1.0, 0.0);
#define SHADOW_FILTER_SUM 52.0
#endif
#define SHADOW_FILTER_TEXELS (2 * SHADOW_FILTER_RADIUS + 2)
/// Part of a cascade, from its border inwards (in uv), over which the next cascade fades in
#define SHADOW_CASCADE_BLEND 0.08

/// Filter weight of the texel `k` texels after the one at or before the lookup, which is `s` texels after it
float shadowFilterWeight(int k, float s) {
    return k >= 1 ? mix(SHADOW_FILTER_WEIGHTS[k - 1], SHADOW_FILTER_WEIGHTS[k], 1.0 - s)
                  : mix(SHADOW_FILTER_WEIGHTS[-k], SHADOW_FILTER_WEIGHTS[1 - k], s);
}

/// Filtered fraction of the light reaching `p` (shadow map uv and depth) in cascade `cascade`.
/// `depthSlope` is the change of the receiver's depth per uv: each texel is compared with the depth
/// the receiving surface has under it, so wide kernels do not shadow sloped surfaces themselves.
float shadowFiltered(int cascade, vec3 p, vec2 depthSlope) {
    vec2 size = vec2(textureSize(shadowMaps[cascade], 0));
    // Texel coordinates with the texel centers on whole numbers
    vec2 t = p.xy * size - 0.5;
    vec2 base = floor(t);
    vec2 s = t - base;

    float wx[SHADOW_FILTER_TEXELS];
    float wy[SHADOW_FILTER_TEXELS];
    for (int k = 0; k < SHADOW_FILTER_TEXELS; k++) {
        wx[k] = shadowFilterWeight(k - SHADOW_FILTER_RADIUS, s.x);
        wy[k] = shadowFilterWeight(k - SHADOW_FILTER_RADIUS, s.y);
    }
    vec2 depthStep = depthSlope / size;

    float lit = 0.0;
    for (int j = 0; j < SHADOW_FILTER_TEXELS; j += 2) {
        for (int i = 0; i < SHADOW_FILTER_TEXELS; i += 2) {
            // Texels (i, j) to (i + 1, j + 1), gathered at the corner they share
            vec2 texel = base + vec2(i - SHADOW_FILTER_RADIUS, j - SHADOW_FILTER_RADIUS);
            vec4 depths = textureGather(shadowMaps[cascade], (texel + 1.0) / size, 0);
            // Gathered as (i, j + 1), (i + 1, j + 1), (i + 1, j), (i, j)
            float receiver = p.z + dot(depthStep, texel - t);
            vec4 receivers = receiver + vec4(depthStep.y, depthStep.x + depthStep.y, depthStep.x, 0.0);
            vec4 weights = vec4(wx[i] * wy[j + 1], wx[i + 1] * wy[j + 1], wx[i + 1] * wy[j], wx[i] * wy[j]);
            // Reversed depth: larger is nearer to the light
            lit += dot(weights, step(depths, receivers));
        }
    }
    return lit / (SHADOW_FILTER_SUM * SHADOW_FILTER_SUM);
}

/// How much of the direct light (`info.light_dir`) reaches `pos`: 0 in shadow, 1 lit, between at
/// the soft edges. `normal` faces the light: the lookups move off the surface, so it does not shadow itself.
float directLightVisibility(vec3 pos, vec3 normal) {
    vec3 helper = abs(normal.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(normal, helper));
    vec3 bitangent = cross(normal, tangent);

    // Each cascade fades into the next one at its border, the last one into full light
    float visibility = 0.0;
    float remaining = 1.0;
    for (int i = 0; i < SHADOW_CASCADES && remaining > 0.0; i++) {
        float texel = info.shadow_texel_sizes[i];
        vec3 p = pos + normal * (1.5 * texel) + info.light_dir.xyz * texel;
        mat4 toShadow = info.shadow_cascades[i];
        vec4 clip = toShadow * vec4(p, 1.0);
        // The viewport flips y
        vec2 uv = vec2(clip.x, -clip.y) * 0.5 + 0.5;
        vec2 border = min(uv, 1.0 - uv);
        float inside = min(border.x, border.y);
        if (inside <= 0.01 || clip.z <= 0.0) {
            continue;
        }

        // Shadow map offsets (uv, depth) of one block along the surface, and from them the change
        // of the surface's depth per uv. Surfaces almost along the light get a limited slope:
        // they receive almost no light anyway.
        vec3 du = (toShadow * vec4(tangent, 0.0)).xyz * vec3(0.5, -0.5, 1.0);
        vec3 dv = (toShadow * vec4(bitangent, 0.0)).xyz * vec3(0.5, -0.5, 1.0);
        float uvPerBlock = 1.0 / (texel * float(textureSize(shadowMaps[i], 0).x));
        float minDet = 0.1 * uvPerBlock * uvPerBlock;
        float det = du.x * dv.y - dv.x * du.y;
        det = det >= 0.0 ? max(det, minDet) : min(det, -minDet);
        vec2 depthSlope = vec2(du.z * dv.y - dv.z * du.y, dv.z * du.x - du.z * dv.x) / det;

        float weight = smoothstep(0.01, SHADOW_CASCADE_BLEND, inside);
        visibility += remaining * weight * shadowFiltered(i, vec3(uv, clip.z), depthSlope);
        remaining *= 1.0 - weight;
    }
    // Outside of all cascades
    return visibility + remaining;
}
#else
float directLightVisibility(vec3 pos, vec3 normal) {
    return 1.0;
}
#endif

/// tile_width: with of single tile in pixels
/// tex_coord: regular texture coordinates
vec4 textureAtlas(in sampler2D atlas, uint tile_width, vec2 tex_coord, uint tile_index) {
    ivec2 atlas_size = textureSize(atlas, 0);
    float max_mip_level = max(log2(float(tile_width)), 3) - 2; // account for BC block size (4x4)
    uint size_in_tiles = atlas_size.x / tile_width;
    float tile_width_norm = 1.0 / size_in_tiles;
    float pixel_size = 1.0 / tile_width;
    vec2 tile_offset = vec2(tile_index % size_in_tiles, tile_index / size_in_tiles);

    // Calculate LOD
    vec2 tex_coord_pixels = tex_coord * tile_width;
    vec2 dx = dFdx(tex_coord_pixels);
    vec2 dy = dFdy(tex_coord_pixels);
    float d = max(dot(dx, dx), dot(dy, dy));
    float lod = clamp(0.5 * log2(d), 0, max_mip_level);

    // Calculate texture coordinates
    float pixel_offset = pixel_size * pow(2.0, lod);

    tex_coord = fract(tex_coord); // repeat pattern
    tex_coord = clamp(tex_coord, pixel_offset, 1.0 - pixel_offset); // remove bleeding
    tex_coord = (tile_offset + tex_coord) * tile_width_norm;  // adjust to proper tile position

    return textureLod(atlas, tex_coord, lod);
}

#if ENGINE_PIXEL_SHADER_OVERLAY_OUTPUT
void writeOutput(vec4 albedo) {
#if RENDER_DEPTH_ONLY == 0
    outAlbedo = albedo;
#endif
}
#else
#if RENDER_DEPTH_ONLY == 0
void writeOutputAlbedo(vec4 albedo) {
    if (!bool(RENDER_GBUFFER_TRANSPARENCY) || albedo.a < ALPHA_BIAS) {
        // Do not render translucency, this is solid colors pass
        outAlbedo = albedo;
        return;
    }

    uint currDepth = floatBitsToUint(gl_FragCoord.z);
    ivec2 coord = ivec2(gl_FragCoord.xy);
    uint coordIdx = info.frame_size.x * coord.y + coord.x;
    uint sliceSize = info.frame_size.x * info.frame_size.y;
    uint lastLayerIdx = OIT_N_CLOSEST_LAYERS - 1;

    // note: z is reversed
    if (currDepth < depthsArray[coordIdx + lastLayerIdx * sliceSize]) {
        // The fragment falls behind closest depths => perform tail-blending
        outAlbedo = albedo;
        return;
    }

    uint start = 0;
    uint end = lastLayerIdx;

    // Binary search: find suitable layer index based on closest depth
    while (start < end) {
        uint mid = (start + end) / 2;
        uint depth = depthsArray[coordIdx + mid * sliceSize];
        if (currDepth >= depth) {
            end = mid;
        } else {
            start = mid + 1;
        }
    }

    // Store only into occupied layers: g_buffer_merge.frag reads and resets exactly those,
    // so the colors array never needs a full clear. Empty layers are never read anyway.
    // Note: this causes false positive error from vulkan synchronizaton validation
    if (depthsArray[coordIdx + start * sliceSize] != FARTHEST_DEPTH_UINT) {
        imageStore(translucencyColorsArray, ivec3(coord, start), albedo);
    }
    outAlbedo = vec4(0);
}
#else
void writeOutputAlbedo(vec4 albedo) {}
#endif

#if RENDER_CLOSEST_DEPTHS == 1
void writeClosestDepths() {
    // Prevent Z-fighting. Note: using reversed-Z
    {
        float solidDepth = subpassLoad(inputSolidDepth).r;
        solidDepth = linearize_depth(solidDepth, info.camera.z_near);
        float fragDepth = linearize_depth(gl_FragCoord.z, info.camera.z_near);

        // Do not render transparency where depth is uncertain
        if (fragDepth < solidDepth - 0.001 * solidDepth) {
            return;
        }
    }

    ivec2 coord = ivec2(gl_FragCoord.xy);
    uint currDepth = floatBitsToUint(gl_FragCoord.z);
    uint coordIdx = info.frame_size.x * coord.y + coord.x;
    uint sliceSize = info.frame_size.x * info.frame_size.y;

    // Early transparency depth test (check farthest layer)
    uint lastLayerIdx = OIT_N_CLOSEST_LAYERS - 1;
    uint lastDepth = depthsArray[coordIdx + lastLayerIdx * sliceSize];
    if (currDepth < lastDepth) {
        return;
    }

    // Find OIT_N_CLOSEST_LAYERS closest depths and append new depths if possible
    for (uint i = 0; i < OIT_N_CLOSEST_LAYERS; i++) {
        uint prev = atomicMax(depthsArray[coordIdx + i * sliceSize], currDepth);
        if (prev == FARTHEST_DEPTH_UINT || prev == currDepth) {
            break;
        }
        currDepth = min(prev, currDepth);
    }
}
#else
void writeClosestDepths() {}
#endif

void writeOutput(vec3 position, vec4 albedo, vec4 specular, vec3 emission, vec3 normal) {
#if RENDER_DEPTH_ONLY == 0
#if RENDER_GBUFFER_TRANSPARENCY == 0
    outPosition = vec4(position, 1.0);
    outSpecular = specular;
    outEmission = vec4(emission, 1.0);
    outNormal = vec4(normalToSphericalAngles(normal), 0.0, 0.0);
#endif
    writeOutputAlbedo(albedo);
#endif

    writeClosestDepths();
}
#endif
#endif // ENGINE_PIXEL_SHADER

#ifdef ENGINE_VERTEX_SHADER

//layout(set = SET_GENERAL_PER_FRAME, binding = BINDING_FRAME_INFO, scalar) uniform FrameData {
//    FrameInfo info;
//};
//layout(set = SET_PER_OBJECT, binding = BINDING_OBJECT_INFO) uniform ObjectData {
//    mat4 model;
//};
//
//struct VertexOuts {
//    vec2 tex_uv;
//    vec3 local_pos;
//    vec3 world_pos;
//    vec3 world_pos_from_main_light;
//    vec3 surface_normal;
//    uint material_id;
//};
//
//
//


void writeOutput(vec4 position) {
    // if (PASS_TYPE == PASS_TYPE_DEPTH_MAIN_SHADOW_MAP) {
    //     gl_Position = shadowClipPosMapping(position);
    // } else {
    gl_Position = position;
    // }
}
#endif // ENGINE_VERTEX_SHADER
