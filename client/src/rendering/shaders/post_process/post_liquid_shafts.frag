#version 450
#extension GL_GOOGLE_include_directive : require
#include "../../../../engine/shaders/common.glsl"
#include "liquid_sight.glsl"

// Sunlight in the liquid that the camera is in. Drawn at a part of the frame's size, for
// `post_distortions.frag` to add to the frame.

layout(location = 0) in vec2 inUV;

layout(location = 0) out vec4 outShafts;

layout(binding = 2) uniform sampler2D backDepth;

layout(binding = 3, scalar) uniform FrameInfoBlock {
    FrameInfo info;
};

layout(binding = 7) uniform sampler2D shadowMaps[SHADOW_CASCADES];

#include "../../../../engine/shaders/shadow_maps.glsl"

/// Sunlight that the waves gather into shafts, along `dist` blocks of the ray `rayDir`.
float lightShafts(vec3 rayDir, float dist) {
    if (info.light_dir.y <= 0.02) {
        return 0.0;
    }
    const int STEPS = 12;
    float stepLength = min(dist, 24.0) / float(STEPS);
    // Per pixel offset of the steps: no bands, but a grain that the blur evens out
    float jitter = interleavedNoise(gl_FragCoord.xy);
    vec3 toLight = lightDirInLiquid(info.light_dir.xyz);
    float sum = 0.0;
    for (int i = 0; i < STEPS; i++) {
        float t = (float(i) + jitter) * stepLength;
        vec3 pos = info.camera.pos.xyz + rayDir * t;
        float depth = max(info.camera_liquid.x - rayDir.y * t, 0.0);
        vec3 entry = pos + toLight * (depth / toLight.y);
        vec2 p = liquidWavePos(entry, info.origin_block, info.origin_offset);
        float beam = simplexPerlin2D(p * 0.42 + vec2(0.11, -0.08) * info.time)
            + 0.4 * simplexPerlin2D(p * 1.1 - vec2(0.15, 0.12) * info.time);
        float light = smoothstep(0.15, 0.95, beam) * exp(-0.10 * t - 0.24 * depth);
        if (light > 0.0) {
            sum += light * directLightVisibility(pos, vec3(0.0));
        }
    }
    // Brightest towards the sun
    float towards = max(dot(rayDir, toLight), 0.0);
    return sum * stepLength * (0.25 + 0.75 * towards * towards * towards);
}

void main() {
    LiquidSight sight = liquidSight(info, inUV, texture(backDepth, inUV).r);
    outShafts = vec4(lightShafts(sight.rayDir, sight.dist), 0.0, 0.0, 0.0);
}
