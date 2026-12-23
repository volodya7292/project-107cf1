// The drawn scene and what is computed from it, for the passes that put it together.
#include "sky.glsl"
#include "liquid_wave.glsl"
#include "clouds.glsl"

layout(binding = 0) uniform sampler2D gPosition;
layout(binding = 1) uniform sampler2D gAlbedo;
layout(binding = 2) uniform sampler2D gSpecular;
layout(binding = 3) uniform sampler2D gEmissive;
layout(binding = 4) uniform sampler2D gNormal;
layout(binding = 5) uniform sampler2D gDepth;

layout(binding = 6, scalar) uniform FrameInfoBlock {
    FrameInfo info;
};

layout(binding = 7, std430) buffer TranslucentDepthsArray {
    uint depthsArray[];
};
layout(binding = 8, rgba16f) uniform image2DArray translucencyColorsArray;
layout(binding = 9) uniform sampler2D gShadowMask;

/// Distance along the pixel's ray to a surface of reversed depth `ndcDepth` (0 is the sky).
/// `rayLen`: length of the ray per unit of view depth.
float surfaceDistance(float ndcDepth, float rayLen) {
    return ndcDepth > 0.0 ? info.camera.z_near / ndcDepth * rayLen : 1e9;
}

/// How much of a surface `dist` blocks away is left by the fog that hides the edge of the loaded
/// world: the rest of it is the sky, put behind it by `post_sky.frag`.
float fogVisibility(float dist, float fogStart, float fogEnd) {
    if (fogEnd <= 0.0) {
        return 1.0;
    }
    return 1.0 - smoothstep(fogStart, fogEnd, dist);
}

/// Pixel that shows `pos` (relative to the rendered origin), and its view depth in `z`. Pixels
/// outside of the frame are negative or too large.
vec3 pixelOf(vec3 pos) {
    vec4 clip = info.camera.proj_view * vec4(pos, 1.0);
    vec2 uv = vec2(clip.x, -clip.y) / max(clip.w, 1e-4) * 0.5 + 0.5;
    return vec3(uv * vec2(info.frame_size), clip.w);
}

bool isInFrame(vec2 pixel) {
    return all(greaterThanEqual(pixel, vec2(0.0))) && all(lessThan(pixel, vec2(info.frame_size)));
}

/// The ray through the middle of a pixel of the frame.
struct PixelRay {
    vec3 dir;
    /// Its length per unit of view depth
    float len;
};

PixelRay pixelRay(ivec2 pixel) {
    vec2 size = vec2(info.frame_size);
    float ct = tan(info.camera.fovy * 0.5);
    vec2 clip = (vec2(pixel) + 0.5) / size * 2.0 - 1.0;
    vec3 viewRay = vec3(clip * vec2(ct * (size.x / size.y), -ct), -1.0);
    float len = length(viewRay);
    return PixelRay(mat3(info.camera.viewInverse) * viewRay / len, len);
}

/// Lit color of the solid surface at `pixel` without its emission. `sunlight` scales its direct light.
vec4 solidLight(ivec2 pixel, float sunlight) {
    vec4 color = texelFetch(gAlbedo, pixel, 0);
    vec3 direct = texelFetch(gSpecular, pixel, 0).rgb;
    if (any(greaterThan(direct, vec3(0.0)))) {
        vec3 pos = texelFetch(gPosition, pixel, 0).xyz;
        float visibility = texelFetch(gShadowMask, pixel, 0).r
            * cloudShadow(pos, info.light_dir.xyz, info.origin_block, info.origin_offset, info.clouds);
        color.rgb += direct * (visibility * sunlight);
    }
    return color;
}

/// The surface of a liquid where a pixel shows it.
struct LiquidPoint {
    float dist;
    vec3 pos;
    vec2 slope;
    vec3 normal;
};

vec3 liquidNormal(vec2 slope) {
    return normalize(vec3(-slope.x, 1.0, -slope.y));
}

LiquidPoint liquidPoint(PixelRay ray, float ndcDepth) {
    LiquidPoint p;
    p.dist = surfaceDistance(ndcDepth, ray.len);
    p.pos = info.camera.pos.xyz + ray.dir * p.dist;
    vec2 wavePos = liquidWavePos(p.pos, info.origin_block, info.origin_offset);
    p.slope = liquidWaveSlope(wavePos, info.time, p.dist);
    p.normal = liquidNormal(p.slope);
    return p;
}

/// Direction in which a liquid seen from above reflects the ray `rayDir`. Bent as much as the light,
/// what it reflects would fall apart.
vec3 liquidReflectedDir(vec3 rayDir, vec3 normal) {
    vec3 calm = normalize(vec3(normal.x * 0.45, 1.0, normal.z * 0.45));
    vec3 dir = reflect(rayDir, calm);
    return normalize(vec3(dir.x, max(dir.y, 0.02), dir.z));
}

/// How much of the sky the surface of a liquid lets through to an eye inside of it; the rest of it is
/// a mirror. The waves are flat, but bend the edge of this window a lot.
float liquidWindow(vec3 rayDir, vec3 normal) {
    vec3 wavy = normalize(vec3(normal.x * 2.5, normal.y, normal.z * 2.5));
    return smoothstep(0.54, 0.78, dot(rayDir, wavy));
}

/// Pixels of the frame per pixel of `liquid_reflections.frag`, along each axis
#define REFLECTION_DIVISOR 3
/// Its alpha at pixels that show no surface of a liquid
#define NO_LIQUID -1.0
