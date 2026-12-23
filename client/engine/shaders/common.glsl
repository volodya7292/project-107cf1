#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_scalar_block_layout : require

#include "engine_ids.h"

#define ALPHA_BIAS 4.0 / 255.0

#define M_PI 3.1415927f
#define SQRT_2 1.4142136f
#define FLT_MAX 3.402823466e+38f

// Mirrors `MATERIAL_FLAG_*` of the engine
#define MATERIAL_FLAG_UV_MAPPED 1u
#define MATERIAL_FLAG_CUTOUT 2u
#define MATERIAL_FLAG_WAVES 4u
#define MATERIAL_FLAG_SPARKLE 8u
#define MATERIAL_FLAG_THIN 16u
#define MATERIAL_FLAG_ROOTED 32u

struct Material {
    uint diffuse_tex_id;
    uint specular_tex_id;
    uint normal_tex_id;
    uint flags;
    // if texture_id == -1 then the parameters below are used
    vec4 diffuse; // .a - opacity/translucency
    vec4 specular; // .a - roughness
    vec4 emission;
    // Pixel-art texels per unit of the texture coordinates; the light is constant over each texel. 0: smooth.
    float pixel_grid;
};

struct SampledMaterial {
    vec4 diffuse; // .a - opacity/translucency
    vec4 specular; // .a - roughtness
    vec3 emission;
    vec3 normal;
};

struct Vertex {
    vec3 pos;
    vec3 tex_coord; // .z - material id
    vec3 normal;
    vec3 tangent;
};

struct Camera {
    vec4 pos;
    vec4 dir;
    mat4 proj;
    mat4 view;
    mat4 viewInverse;
    mat4 proj_view;
    float z_near;
    float fovy;
};

struct FrameInfo {
    Camera camera;
    vec4 main_light_dir;
    uvec4 tex_atlas_info; // .x: tile size in pixels
    uvec2 frame_size;
    uvec2 surface_size;
    float scale_factor;
    float time;
    vec2 fog_distance; // .x: fog start, .y: fog end (<= 0 disables fog)
    vec4 light_dir; // .xyz: towards the direct light, the sun by day and the moon by night
    vec4 light_color;
    vec4 ambient_color; // sky light on an upward face under the open sky
    vec4 horizon_color; // fog and haze
    vec4 sun_tint; // the sun disc relative to noon
    vec4 night_sky; // .rgb: added to the scattered sky, .a: visibility of the moon
    mat4 shadow_cascades[SHADOW_CASCADES]; // world to shadow map clip space
    vec4 shadow_texel_sizes; // size of a shadow map texel per cascade, in blocks
    // The origin of the rendered coordinates in the world: the block it is in and its position in it
    ivec4 origin_block;
    vec4 origin_offset; // .w: height of the clouds above `origin_block`
    vec4 clouds; // .x: cover, .y: darkness, .zw: wind offset in blocks (wraps at CLOUD_PERIOD)
    vec4 lightning; // .x: flash, .y: azimuth of the bolt, .z: seed of the bolt, .w: brightness of the bolt
    vec4 cloud_light; // .rgb: sky light on the clouds, .a: share of the direct light they get
    vec4 haze; // .x: density at the camera per block, .y: how fast it thins upwards per block
    // The scattered sky at the zenith, and low above the horizon towards the sun and away from it
    vec4 sky_zenith;
    vec4 sky_horizon_sun;
    vec4 sky_horizon_away;
    // Shared temporal reprojection state
    mat4 prev_proj_view; // previous frame's camera.proj_view
    vec4 temporal_reproj; // .xyz: current pivot - previous pivot, .w: 1.0 if history is valid
    uvec4 temporal_frame; // .x: monotonic frame counter
};

/// Optical depth of the haze along a ray from the camera over `dist` blocks; `dirY` is the Y of the
/// normalized ray direction. The haze is densest low and thins upwards (see `FrameInfo.haze`).
float hazeDepth(vec4 haze, float dirY, float dist) {
    // Change of height along the ray, in units of the thinning height
    float x = max(dirY * dist * haze.y, -30.0);
    float f = abs(x) < 1e-3 ? 1.0 - 0.5 * x : (1.0 - exp(-x)) / x;
    return haze.x * dist * f;
}

/// How much of the light from `dist` blocks away along a ray gets through the haze.
float hazeTransmittance(vec4 haze, float dirY, float dist) {
    return exp(-hazeDepth(haze, dirY, dist));
}

/// How much of the light of the sky gets through the haze: none at and below the horizon.
float hazeTransmittanceToSky(vec4 haze, float dirY) {
    return dirY > 0.0 ? exp(-haze.x / (haze.y * dirY)) : 0.0;
}

vec2 normalToSphericalAngles(vec3 normal) {
    normal = normalize(normal);

    float theta = acos(normal.z);
    float phi = atan(normal.y, normal.x);
    return vec2(theta, phi);
}

vec3 sphericalAnglesToNormal(vec2 angles) {
    return vec3(
        sin(angles.x) * cos(angles.y),
        sin(angles.x) * sin(angles.y),
        cos(angles.x)
    );
}

/// Whether `projView` looks from a point, like the camera, and not along one direction, like a shadow map.
bool isPerspective(mat4 projView) {
    return any(notEqual(vec3(projView[0][3], projView[1][3], projView[2][3]), vec3(0.0)));
}

vec4 shadowClipPosMapping(vec4 pos) {
    float maxDepth = 256;
    vec2 worldPos = pos.xy * maxDepth;

    float stepX = 64;
    float maxX = stepX * log2(1 + maxDepth);

    pos.xy = sign(pos.xy) * (stepX * log2(1 + abs(worldPos)) / maxX);

    return pos;
}

// For projection with infinite far-plane and depth in range (0;1)
float linearize_depth(float d, float z_near) {
    return z_near / (1.0 - d);
}

// R2 low discrepancy sequence
// ----------------------------------------------------------------------------------------
float r2_seq_1d(uint n) {
    return fract(0.5 + 0.618033988749 * float(n));
}

vec2 r2_seq_2d(uint n) {
    return fract(0.5 + vec2(0.754877666246, 0.569840290998) * float(n % 1024));
}

vec3 r2_seq_3d(uint n) {
    return fract(0.5 + vec3(0.819172513396, 0.671043606703, 0.549700477901) * float(n));
}
// ----------------------------------------------------------------------------------------

void calc_trilinear_unit_coeffs(vec3 p, out float v[8]) {
    vec3 np = 1.0 - p;
    vec4 xy = vec4(np.x, p.x, np.x, p.x) * vec4(np.y, np.y, p.y, p.y);
    vec4 xyz0 = xy * np.z;
    vec4 xyz1 = xy * p.z;

    // v[0] = xyz0[0];
    // v[1] = xyz0[1];
    // v[2] = xyz0[2];
    // v[3] = xyz0[3];
    // v[4] = xyz1[0];
    // v[5] = xyz1[1];
    // v[6] = xyz1[2];
    // v[7] = xyz1[3];

    v[0] = xyz0[0];
    v[1] = xyz1[0];
    v[2] = xyz0[2];
    v[3] = xyz1[2];
    v[4] = xyz0[1];
    v[5] = xyz1[1];
    v[6] = xyz0[3];
    v[7] = xyz1[3];
}



// Exact IEC 61966-2-1 sRGB <-> linear transfer functions
vec3 srgb_to_linear(vec3 srgb) {
    vec3 c = max(srgb, vec3(0.0));
    bvec3 cutoff = lessThanEqual(c, vec3(0.04045));
    vec3 low = c / 12.92;
    vec3 high = pow((c + 0.055) / 1.055, vec3(2.4));
    return mix(high, low, cutoff);
}

vec3 linear_to_srgb(vec3 linear) {
    vec3 c = max(linear, vec3(0.0));
    bvec3 cutoff = lessThanEqual(c, vec3(0.0031308));
    vec3 low = c * 12.92;
    vec3 high = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(high, low, cutoff);
}

// Accepts signed distance field value `v` and its pixel-delta `dV` (such as fwidth).
// Result: `v` < isoValue => 0, `v` >= isoValue => 1.
// Makes the transition between 0 and 1 smooth at the pixel level (antialised).
float extractIsosurface(float v, float dV, float isoValue) {
    return smoothstep(isoValue - dV, isoValue + dV, v);
}

float luminance(vec3 v) {
    return dot(v, vec3(0.2126f, 0.7152f, 0.0722f));
}

vec3 change_luminance(vec3 c_in, float l_out) {
    float l_in = luminance(c_in);
    return c_in * (l_out / max(l_in, 0.001));
}

vec3 adjust_luminance(vec3 c_in, float l_delta) {
    float l_in = luminance(c_in);
    return change_luminance(c_in, clamp(l_in + l_delta, 0, 1));
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(1.0 - clamp(cosTheta, 0, 1), 5.0);
}
