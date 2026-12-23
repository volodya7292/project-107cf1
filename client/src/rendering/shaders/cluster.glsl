// Pixel shader of cluster quads, included by `cluster_opaque.frag` and `cluster_cutout.frag`.
// CLUSTER_CUTOUT: remove the fragments in the holes of cutout materials.

#define FN_TEXTURE_ATLAS
#define ENGINE_PIXEL_SHADER
#include "../../../engine/shaders/object3d.glsl"
#include "../../../engine/shaders/clouds.glsl"
#include "../../../engine/shaders/liquid_wave.glsl"
#include "shared_constants.h"

layout(location = 0) in Output {
    vec2 tex_uv;
    vec3 local_pos;
    vec3 world_pos;
    vec3 surface_normal;
    flat uint material_id;
    float ao;
    vec2 ao_quad_uv;
    flat uint ao_corners;
    vec3 light;
    vec3 sky_light;
    flat float presenceOpacity;
} vs_in;

vec2 triplan_coord2;

// Ambient occlusion in 0..1. Block faces blend the levels of their 4 corners over the whole quad
// with smooth weights: corners fade out softly, and neither the diagonal of the quad nor the
// borders between blocks show as creases. Other quads use their per-vertex value.
float ambientOcclusion(vec2 quadUV) {
    if (vs_in.ao_corners == 0u) {
        return vs_in.ao;
    }
    uint c = vs_in.ao_corners;
    vec4 levels = vec4(uvec4(c, c >> 2, c >> 4, c >> 6) & 3u) / 3.0;
    vec2 f = smoothstep(0.0, 1.0, clamp(quadUV, 0.0, 1.0));
    return mix(mix(levels.x, levels.y, f.x), mix(levels.z, levels.w, f.x), f.y);
}

// Ambient occlusion of a plant by the ground and its own stems, from the height above its root in
// blocks. Soft: plants stand in the ground, not in a hole.
float rootOcclusion(float height) {
    return mix(0.48, 1.0, smoothstep(0.0, 0.6, height));
}

// Quads of plants that are seen almost edge-on would show as thin needles, so the parts that turn
// away further than this (sine of the angle to the line of sight) are left out.
#define PLANT_EDGE_ON 0.14

bool isEdgeOn(vec3 pos, vec3 viewRayDir) {
    // Shadows do not depend on where the camera is
    vec3 sight = isPerspective(info.camera.proj_view) ? viewRayDir : info.light_dir.xyz;
    vec3 across = cross(dFdx(pos), dFdy(pos));
    return abs(dot(across, sight)) < PLANT_EDGE_ON * length(across);
}

// Direct light on leaves: soft like on a cloud, and some of it reaches around to the far side.
float leafLight(float NdotL) {
    return pow(max(NdotL + 0.45, 0.0) / 1.45, 1.25);
}

vec3 hash33(vec3 p) {
    p = vec3(
        dot(p, vec3(127.1, 311.7, 74.7)),
        dot(p, vec3(269.5, 183.3, 246.1)),
        dot(p, vec3(113.5, 271.9, 124.6))
    );
    return fract(sin(p) * 43758.5453123);
}

struct InterpNodes2 {
    vec2 seeds;
    vec2 weights;
};

InterpNodes2 GetNoiseInterpNodes(float smoothNoise) {
    vec2 globalPhases = vec2(smoothNoise * 0.5) + vec2(0.5, 0.0);
    vec2 phases = fract(globalPhases);
    vec2 seeds = floor(globalPhases) * 2.0 + vec2(0.0, 1.0);
    vec2 weights = min(phases, vec2(1.0) - phases) * 2.0;
    return InterpNodes2(seeds, weights);
}

vec4 GetTextureSample(in sampler2D samp, uint tile_width, vec2 pos, uint texId, float freq, float seed) {
    vec3 hash = hash33(vec3(seed, 0.0, 0.0));
    float ang = hash.x * 2.0 * M_PI;
    mat2 rotation = mat2(cos(ang), sin(ang), -sin(ang), cos(ang));

    vec2 uv = rotation * pos * freq + hash.yz;
    return textureAtlas(samp, tile_width, uv, texId);
}

// 2D Random
float random(in vec2 st) {
    return fract(sin(dot(st.xy, vec2(12.9898, 78.233))) * 43758.5453123);
}

float noise(in vec2 st) {
    vec2 i = floor(st);
    vec2 f = fract(st);

    float a = random(i);
    float b = random(i + vec2(1.0, 0.0));
    float c = random(i + vec2(0.0, 1.0));
    float d = random(i + vec2(1.0, 1.0));

    vec2 u = f * f * (3.0 - 2.0 * f);

    return mix(a, b, u.x)
        + (c - a) * u.y * (1.0 - u.x)
        + (d - b) * u.x * u.y;
}

vec4 textureNoTile(in sampler2D samp, uint tile_width, vec2 uv, uint texId) {
    float smoothNoise = noise(uv);

    const uint layersCount = 5;
    InterpNodes2 interpNodes = GetNoiseInterpNodes(smoothNoise * float(layersCount));
    vec4 col = vec4(0.0);
    for (int i = 0; i < 2; i++) {
        float weight = interpNodes.weights[i];
        col += GetTextureSample(samp, tile_width, uv, texId, 1.0, interpNodes.seeds[i]) * weight;
    }
    return col;
}

// Moves `pos` along the surface to the center of its pixel-art texel; `grid` is the number of texels
// per unit of `uv`. Uses screen-space derivatives: call it in uniform control flow.
vec3 texelCenter(vec3 pos, vec2 uv, float grid) {
    vec3 dpdx = dFdx(pos);
    vec3 dpdy = dFdy(pos);
    vec2 duvdx = dFdx(uv);
    vec2 duvdy = dFdy(uv);
    float det = duvdx.x * duvdy.y - duvdx.y * duvdy.x;
    if (grid <= 0.0 || abs(det) < 1e-14) {
        return pos;
    }
    vec3 dpdu = (dpdx * duvdy.y - dpdy * duvdx.y) / det;
    vec3 dpdv = (dpdy * duvdx.x - dpdx * duvdy.x) / det;
    vec2 duv = (floor(uv * grid) + 0.5) / grid - uv;
    return pos + dpdu * duv.x + dpdv * duv.y;
}

// Glints of single texels, like snow crystals: each texel is a tiny mirror and flashes where it
// reflects the light into the eye. The mirrors lean up to 60 degrees away from `N` on block faces,
// most of them less: glints are dense around the reflection of the light and thin out away from
// it, and some are brighter than others. `texelId` is the same for the whole texel.
float sparkle(vec3 texelId, vec3 N, vec3 toLight, vec3 toEye) {
    vec3 rnd = hash33(texelId);
    // An offset of up to `s` along each axis leans the mirror by up to atan(sqrt(2) * s / (1 - s))
    vec3 facet = normalize(N + (rnd * 2.0 - 1.0) * 0.55);
    float glint = pow(max(dot(facet, normalize(toLight + toEye)), 0.0), 900.0);
    // Half of the texels are crystals, some brighter than others
    float pick = fract(rnd.x * 13.7 + rnd.y * 7.3);
    float brightness = step(0.5, pick) * mix(0.4, 1.6, (pick - 0.5) / 0.5);
    return glint * brightness;
}

void sample_material(uint id, vec2 coord, float dist, out SampledMaterial sampled_mat) {
    Material mat = materials[id];

    sampled_mat.diffuse = vec4(0.0);
    sampled_mat.specular = vec4(0.0);
    sampled_mat.emission = mat.emission.rgb;
    sampled_mat.normal = vs_in.surface_normal;

    // Diffuse: use 2-tap anti-tiling close up, single fast atlas lookup at far distances
    if (mat.diffuse_tex_id == uint(-1)) {
        sampled_mat.diffuse = mat.diffuse;
    } else if ((mat.flags & MATERIAL_FLAG_UV_MAPPED) != 0u) {
        // Pixel art and sprites: no anti-tiling. Quads that show the texture once must not wrap to its
        // other side at their edges in `textureAtlas`; those longer than it (branches) repeat it
        vec2 inside = mix(clamp(coord, 0.0, 0.99999), coord, greaterThan(coord, vec2(1.0 + 1.0 / 256.0)));
        sampled_mat.diffuse = textureAtlas(albedoAtlas, info.tex_atlas_info.x, inside, mat.diffuse_tex_id);
    } else if (dist < 42.0) {
        sampled_mat.diffuse = textureNoTile(albedoAtlas, info.tex_atlas_info.x, triplan_coord2, mat.diffuse_tex_id);
    } else {
        sampled_mat.diffuse = textureAtlas(albedoAtlas, info.tex_atlas_info.x, triplan_coord2, mat.diffuse_tex_id);
    }

    // Specular
    if (mat.specular_tex_id == uint(-1)) {
        sampled_mat.specular = mat.specular;
    } else {
        sampled_mat.specular = textureAtlas(specularAtlas, info.tex_atlas_info.x, coord, mat.specular_tex_id);
    }

    // Normal
    if (mat.normal_tex_id != uint(-1)) {
        vec3 normal = textureAtlas(normalAtlas, info.tex_atlas_info.x, coord, mat.normal_tex_id).xyz * 2.0 - 1.0;
        sampled_mat.normal = normalize(vs_in.surface_normal + normal * 0.25);
    }
}

void main() {
    // Quads drawn without back-face culling are lit on the side that faces the viewer, except for
    // plants and leaves: from both sides, plants are lit like the ground and leaves like their crown
    uint flags = materials[vs_in.material_id].flags;
    bool rooted = (flags & MATERIAL_FLAG_ROOTED) != 0u;
    bool foliage = (flags & MATERIAL_FLAG_THIN) != 0u;
    vec3 surfaceNormal = gl_FrontFacing || foliage ? vs_in.surface_normal : -vs_in.surface_normal;
    vec3 N = normalize(surfaceNormal);
    vec3 toFrag = vs_in.world_pos - info.camera.pos.xyz;
    float dist = length(toFrag);
    vec3 viewRayDir = toFrag / max(dist, 1e-4);

    // Continuous triplanar UV in cluster-local space so hardware dFdx/dFdy mipmaps & anisotropy stay artifact-free
    triplan_coord2 = vs_in.surface_normal.z * vs_in.local_pos.xy
                   + vs_in.surface_normal.y * vs_in.local_pos.xz
                   + vs_in.surface_normal.x * vs_in.local_pos.yz;

    SampledMaterial mat;
    sample_material(vs_in.material_id, vs_in.tex_uv, dist, mat);

    // Pixel-art texel for the sparkle; before the discard below, as it uses derivatives.
    // Texel centers lie on odd multiples of half a texel and faces on even ones: stable when rounded
    float pixelGrid = materials[vs_in.material_id].pixel_grid;
    vec3 texelId = round(texelCenter(vs_in.local_pos, vs_in.tex_uv, pixelGrid) * (2.0 * pixelGrid));

    // Uses derivatives too
    bool edgeOn = rooted && isEdgeOn(vs_in.world_pos, viewRayDir);

#if defined(CLUSTER_CUTOUT) && RENDER_GBUFFER_TRANSPARENCY == 0 && RENDER_CLOSEST_DEPTHS == 0
    // Cutout (foliage, plants). The solid depth pass discards too, so holes show what is behind.
    if ((flags & MATERIAL_FLAG_CUTOUT) != 0u) {
        if (mat.diffuse.a < CUTOUT_ALPHA_THRESHOLD || edgeOn) {
            discard;
        }
        mat.diffuse.a = 1.0;
    }
#endif

    // Liquid surfaces: a smooth swell with small ripples on it, and foam at the shore
    bool waving = (flags & MATERIAL_FLAG_WAVES) != 0u && N.y > 0.5;
    bool fromBelow = waving && dot(viewRayDir, N) > 0.0;
    float crest = 0.0;
    float foam = 0.0;
    if (waving) {
        vec2 wavePos = liquidWavePos(vs_in.world_pos, info.origin_block, info.origin_offset);
        crest = liquidCrest(wavePos, info.time, dist);
        float shore = 1.0 - ambientOcclusion(vs_in.ao_quad_uv);
        foam = liquidFoam(wavePos, shore, info.time, dist);
        vec2 slope = liquidWaveSlope(wavePos, info.time, dist);
        N = normalize(vec3(-slope.x, 1.0, -slope.y));
    }

    vec3 toLight = info.light_dir.xyz;
    float NdotL = dot(N, toLight);
    float lambert = foliage && !rooted ? leafLight(NdotL) : max(NdotL, 0.0);

    // Smooth voxel ambient occlusion for rich corner/crevice depth without crushing darks
    // (liquid surfaces hold their distance from the shore instead)
    float openness = waving ? 1.0
        : rooted ? rootOcclusion(vs_in.ao * float(PLANT_HEIGHT_RANGE)) : ambientOcclusion(vs_in.ao_quad_uv);
    float ao = mix(0.45, 1.0, pow(clamp(openness, 1e-4, 1.0), 1.2));

    // Direct light of the sun or moon. Closed caves get none, also where no shadow cascade reaches.
    float skyLevel = dot(vs_in.sky_light, vec3(0.2126, 0.7152, 0.0722));
    float open = smoothstep(0.02, 0.2, skyLevel);

    // Sky light comes mostly from above; its color follows the sky (blue by day, violet at dusk)
    float skyFacing = N.y >= 0.0 ? mix(0.8, 1.0, N.y) : mix(0.8, 0.55, -N.y);
    vec3 ambient = info.ambient_color.rgb * vs_in.sky_light * skyFacing * ao;

    // Warm local block/torch lighting
    vec3 blockLight = vs_in.light * vec3(1.08, 0.92, 0.72) * ao;

    // Subtle cave ambient floor so unlit caves retain readable silhouettes
    vec3 caveFloor = vec3(0.035, 0.04, 0.05) * mix(0.85, 1.0, N.y * 0.5 + 0.5);

    // Real HDR material emission (attenuated by distance fog in the post-process merge pass)
    vec3 emission = mat.emission * (0.35 + 0.65 * mat.diffuse.rgb);

#if RENDER_GBUFFER_TRANSPARENCY == 0
    vec3 diffuse = mat.diffuse.rgb * (max(ambient, caveFloor) + blockLight);
    vec3 directUnshadowed = mat.diffuse.rgb * (info.light_color.rgb * (lambert * open) * mix(1.0, ao, 0.4));

    if ((flags & MATERIAL_FLAG_SPARKLE) != 0u && NdotL > 0.0 && dist < 28.0) {
        float glint = sparkle(texelId, N, toLight, -viewRayDir) * open * (1.0 - smoothstep(14.0, 28.0, dist));
        directUnshadowed += info.light_color.rgb * glint * 2.0;
    }

    vec4 outAlbedo = vec4(max(diffuse, 0.0), mat.diffuse.a);
    vec4 outDirect = vec4(max(directUnshadowed, 0.0), foliage ? 1.0 : 0.0);
    writeOutput(vs_in.world_pos, vs_in.presenceOpacity, outAlbedo, outDirect, emission, N);
#else
    float lit = 0.0;
    if (lambert > 0.0 && open > 0.0) {
        lit = directLightVisibility(vs_in.world_pos, NdotL >= 0.0 ? N : -N);
        if (lit > 0.0) {
            lit *= cloudShadow(vs_in.world_pos, toLight, info.origin_block, info.origin_offset, info.clouds);
        }
    }
    vec3 direct = info.light_color.rgb * (lambert * lit * open) * mix(1.0, ao, 0.4);
    vec3 totalLight = max(direct + ambient, caveFloor) + blockLight;
    vec3 diffuse = mat.diffuse.rgb * totalLight;

    if (fromBelow) {
        // The light shines through the waves, which scatter the view of the sun
        vec3 through = normalize(viewRayDir + 1.6 * vec3(N.x, 0.0, N.z));
        float toSun = max(dot(through, toLight), 0.0);
        diffuse = mix(diffuse * (1.4 + 2.5 * crest), LIQUID_FOAM_COLOR * totalLight, 0.4 * foam);
        diffuse += info.light_color.rgb * (pow(toSun, 20.0) * 0.25 + pow(toSun, 240.0) * 1.5) * lit * open;
        foam = 0.0;
    } else if (waving) {
        // Crests are a little lighter than troughs, and the sun shimmers on them
        diffuse *= 1.0 + crest;
        float specDot = max(dot(reflect(viewRayDir, N), toLight), 0.0);
        float softGlint = pow(specDot, 36.0) * 0.20;
        float crispGlint = pow(specDot, 160.0) * 0.45 * (1.0 - smoothstep(25.0, 95.0, dist));
        diffuse += info.light_color.rgb * (softGlint + crispGlint) * lit * open;
        diffuse = mix(diffuse, LIQUID_FOAM_COLOR * totalLight, foam);
    } else if (mat.diffuse.a < 0.99) {
        vec3 sky = reflectedSky(info, reflect(viewRayDir, N)) * max(vs_in.sky_light, vec3(0.08));
        diffuse = mix(diffuse, sky, liquidFresnel(N, -viewRayDir) * open);
    }

    float alpha = waving ? packLiquidSurface(LiquidSurface(skyLevel, foam, vs_in.presenceOpacity, fromBelow))
        : mat.diffuse.a * vs_in.presenceOpacity;
    vec4 outAlbedo = vec4(max(diffuse, 0.0), alpha);
    writeOutput(vs_in.world_pos, vs_in.presenceOpacity, outAlbedo, mat.specular, emission, N);
#endif
}
