// Pixel shader of cluster quads, included by `cluster_opaque.frag` and `cluster_cutout.frag`.
// CLUSTER_CUTOUT: remove the fragments in the holes of cutout materials.

#define FN_TEXTURE_ATLAS
#define ENGINE_PIXEL_SHADER
#include "../../../engine/shaders/object3d.glsl"
#include "liquid_wave.glsl"

layout(location = 0) in Output {
    vec2 tex_uv;
    vec3 local_pos;
    vec3 world_pos;
    vec3 surface_normal;
    flat uint material_id;
    float ao;
    vec3 light;
    vec3 sky_light;
} vs_in;

vec2 triplan_coord2;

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
        // Pixel art and sprites: one texture per quad, no anti-tiling. Its UVs lie within 0..1, and the
        // edges of the quad must not wrap to the other side of the texture in `textureAtlas`
        vec2 inside = clamp(coord, 0.0, 0.99999);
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
    // Quads drawn without back-face culling are lit on the side that faces the viewer
    vec3 surfaceNormal = gl_FrontFacing ? vs_in.surface_normal : -vs_in.surface_normal;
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

#if defined(CLUSTER_CUTOUT) && RENDER_GBUFFER_TRANSPARENCY == 0 && RENDER_CLOSEST_DEPTHS == 0
    // Cutout (foliage, plants). The solid depth pass discards too, so holes show what is behind.
    if ((materials[vs_in.material_id].flags & MATERIAL_FLAG_CUTOUT) != 0u) {
        if (mat.diffuse.a < CUTOUT_ALPHA_THRESHOLD) {
            discard;
        }
        mat.diffuse.a = 1.0;
    }
#endif

    // Liquid surfaces: shade with the slope of the same waves that move the vertices
    bool waving = (materials[vs_in.material_id].flags & MATERIAL_FLAG_WAVES) != 0u && N.y > 0.5;
    float waveHeight = 0.0;
    if (waving) {
        waveHeight = liquidWaveHeight(vs_in.world_pos.xz, info.time, LIQUID_WAVE_COUNT);
        vec2 slope = liquidWaveSlope(vs_in.world_pos.xz, info.time);
        // The per-pixel slope is smoother than the one-quad-per-block geometry and includes
        // the short waves the geometry cannot show
        N = normalize(vec3(-slope.x, 1.0, -slope.y));
    }

    // Direction-independent voxel lighting (symmetric on walls, no directional light leaks without shadow maps)
    float hemi = N.y * 0.5 + 0.5;
    float skyFaceShade = mix(0.72, 1.0, hemi);
    vec3 skyContribution = vs_in.sky_light * skyFaceShade;

    // Warm local block/torch lighting
    vec3 blockLight = vs_in.light * vec3(1.08, 0.92, 0.72);

    // Subtle cave ambient floor so unlit caves retain readable silhouettes
    vec3 caveFloor = vec3(0.035, 0.04, 0.05) * mix(0.85, 1.0, hemi);

    vec3 totalLight = max(skyContribution, caveFloor) + blockLight;

    // Smooth voxel ambient occlusion for rich corner/crevice depth without crushing darks
    float ao = mix(0.45, 1.0, pow(clamp(vs_in.ao, 1e-4, 1.0), 1.2));
    vec3 diffuse = mat.diffuse.rgb * totalLight * ao;

    if (waving) {
        // Crests are a little lighter than troughs, and catch a glint of the sky
        diffuse *= 1.0 + 2.2 * waveHeight;
        vec3 skyDir = normalize(vec3(0.35, 0.8, 0.45));
        float glint = pow(max(dot(reflect(viewRayDir, N), skyDir), 0.0), 48.0);
        diffuse += vec3(0.9, 0.95, 1.0) * glint * 0.35 * vs_in.sky_light;
    }

    // Subtle symmetric sky Fresnel on translucent surfaces (water)
    if (mat.diffuse.a < 0.99) {
        vec3 viewDir = -viewRayDir;
        float oneMinusNdv = clamp(1.0 - max(dot(N, viewDir), 0.0), 0.0, 1.0);
        float f2 = oneMinusNdv * oneMinusNdv;
        float fresnel = f2 * f2;
        diffuse += vec3(0.35, 0.52, 0.68) * fresnel * 0.25 * vs_in.sky_light;
    }

    vec4 outAlbedo = vec4(clamp(diffuse, 0.0, 1.0), mat.diffuse.a);

    // Real HDR material emission (attenuated by distance fog in the post-process merge pass)
    vec3 emission = mat.emission * (0.35 + 0.65 * mat.diffuse.rgb);

    writeOutput(vs_in.world_pos, outAlbedo, mat.specular, emission, N);
}
