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
layout(set = SET_GENERAL_PER_FRAME, binding = BINDING_TRANSPARENCY_COLORS, rgba8) uniform image2DArray translucencyColorsArray;
#endif

#if !ENGINE_PIXEL_SHADER_OVERLAY_OUTPUT && RENDER_DEPTH_ONLY == 0
layout(set = SET_GENERAL_PER_FRAME, binding = BINDING_SHADOW_MAPS) uniform sampler2D shadowMaps[SHADOW_CASCADES];

/// Softness of shadow edges: an occluder this many blocks away from the receiving surface gives an edge
/// with a radius of this many blocks. Shadows are sharp where objects touch the surface.
#define SHADOW_SPREAD 0.03
/// Largest radius of a shadow edge, in blocks. Wider edges would show the single lookups as bands.
#define SHADOW_MAX_RADIUS 0.3
/// Smallest radius of a shadow edge, in shadow map texels. A texel of the map flips at once when the
/// moving light carries an edge over it; spread over this many texels, each flip changes the light
/// only a little, so edges move smoothly instead of a texel at a time.
#define SHADOW_MIN_TEXELS 2.0

/// Points spread evenly over the unit disc (a golden-angle spiral). The lookups that find the
/// occluders and the lookups of the soft edge use the same points: where the first find nothing or
/// only occluders, the second cannot find anything else, so no border shows inside the soft edge.
#define SHADOW_TAP_COUNT 12
const vec2 SHADOW_TAPS[SHADOW_TAP_COUNT] = vec2[](
    vec2(0.204, 0.000), vec2(-0.261, 0.239), vec2(0.040, -0.455), vec2(0.329, 0.429),
    vec2(-0.603, -0.107), vec2(0.571, -0.363), vec2(-0.191, 0.711), vec2(-0.364, -0.702),
    vec2(0.791, 0.289), vec2(-0.822, 0.339), vec2(0.396, -0.847), vec2(0.293, 0.934)
);

/// Bilinear weights of the 4 texels that `textureGather` returns for `uv` of shadow map `cascade`.
/// Weighted results change smoothly while the shadow map moves with the light.
vec4 shadowGatherWeights(int cascade, vec2 uv) {
    vec2 f = fract(uv * vec2(textureSize(shadowMaps[cascade], 0)) - 0.5);
    // (0, 1), (1, 1), (1, 0), (0, 0) of the 4 texels
    return vec4((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));
}

/// Fraction of the 4 texels around `p.xy` of shadow map `cascade` that do not occlude depth `p.z`,
/// blended like bilinear filtering. Reversed depth: larger is nearer to the light.
float shadowMapLit(int cascade, vec3 p) {
    vec4 occluders = textureGather(shadowMaps[cascade], p.xy, 0);
    return dot(shadowGatherWeights(cascade, p.xy), step(occluders, vec4(p.z)));
}

/// How much of the direct light (`info.light_dir`) reaches `pos`: 0 in shadow, 1 lit, between at
/// the soft edges. `normal` faces the light: the lookups move off the surface, so it does not shadow itself.
float directLightVisibility(vec3 pos, vec3 normal) {
    // The lookups spread over the receiving surface: on it, the edge has the same width at any angle
    // of the light, and the surface cannot shadow itself
    vec3 helper = abs(normal.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(normal, helper));
    vec3 bitangent = cross(normal, tangent);

    for (int i = 0; i < SHADOW_CASCADES; i++) {
        float texel = info.shadow_texel_sizes[i];
        vec3 p = pos + normal * (1.5 * texel) + info.light_dir.xyz * texel;
        mat4 toShadow = info.shadow_cascades[i];
        vec4 clip = toShadow * vec4(p, 1.0);
        // The viewport flips y
        vec2 uv = vec2(clip.x, -clip.y) * 0.5 + 0.5;
        if (all(greaterThan(uv, vec2(0.01))) && all(lessThan(uv, vec2(0.99))) && clip.z > 0.0) {
            // Shadow map offsets of one block along the surface
            vec3 du = (toShadow * vec4(tangent, 0.0)).xyz * vec3(0.5, -0.5, 1.0);
            vec3 dv = (toShadow * vec4(bitangent, 0.0)).xyz * vec3(0.5, -0.5, 1.0);
            vec3 center = vec3(uv, clip.z);
            float depthPerBlock = abs((toShadow * vec4(info.light_dir.xyz, 0.0)).z);
            float minRadius = SHADOW_MIN_TEXELS * texel;
            float maxRadius = max(SHADOW_MAX_RADIUS, minRadius);

            // The widest edge: how much of it is occluded, and the mean distance of the occluders
            float occluders = 0.0;
            float occluderDepth = 0.0;
            for (int t = 0; t < SHADOW_TAP_COUNT; t++) {
                vec2 o = SHADOW_TAPS[t] * maxRadius;
                vec3 q = center + du * o.x + dv * o.y;
                vec4 depths = textureGather(shadowMaps[i], q.xy, 0);
                vec4 occludes = shadowGatherWeights(i, q.xy) * vec4(greaterThan(depths, vec4(q.z)));
                occluders += dot(occludes, vec4(1.0));
                occluderDepth += dot(occludes, depths - q.z);
            }
            if (occluders < 1e-4) {
                return 1.0;
            }
            if (occluders > float(SHADOW_TAP_COUNT) - 1e-4) {
                return 0.0;
            }
            float occluderDist = occluderDepth / (occluders * depthPerBlock);
            float radius = clamp(occluderDist * SHADOW_SPREAD, minRadius, maxRadius);
            if (radius > 0.999 * maxRadius) {
                // The lookups above are the ones of this edge
                return 1.0 - occluders / float(SHADOW_TAP_COUNT);
            }

            float lit = 0.0;
            for (int t = 0; t < SHADOW_TAP_COUNT; t++) {
                lit += shadowMapLit(i, center + (du * SHADOW_TAPS[t].x + dv * SHADOW_TAPS[t].y) * radius);
            }
            return lit / float(SHADOW_TAP_COUNT);
        }
    }
    // Outside of all cascades
    return 1.0;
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