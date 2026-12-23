#include "../../../../engine/shaders/liquid_wave.glsl"

/// Farther away, everything has the color of the liquid.
#define MAX_DIST 45.0

/// What a pixel shows from inside of a liquid.
struct LiquidSight {
    vec3 rayDir;
    /// Way through the liquid: to the scene or to the surface
    float dist;
};

/// `depth`: reversed depth of the scene at `uv`, 0 is the sky.
LiquidSight liquidSight(FrameInfo info, vec2 uv, float depth) {
    vec2 screenPos = (uv * 2.0 - 1.0) * vec2(float(info.frame_size.x) / float(info.frame_size.y), -1.0);
    vec3 viewRay = vec3(screenPos * tan(info.camera.fovy * 0.5), -1.0);
    vec3 rayDir = mat3(info.camera.viewInverse) * normalize(viewRay);
    float dist = depth > 0.0 ? min(info.camera.z_near / depth * length(viewRay), MAX_DIST) : MAX_DIST;
    if (rayDir.y > 0.0) {
        dist = min(dist, info.camera_liquid.x / rayDir.y);
    }
    return LiquidSight(rayDir, dist);
}

/// How much the waves bend the sky, per slope of the surface. The waves are flat: bent only as much
/// as the light, the sky would look as if there was no liquid.
#define SKY_BEND 1.5
/// How much softer the clouds are behind the surface: small waves blur what is above them
#define SKY_BLUR 8.0

/// Direction in which the sky is seen along `rayDir`: from inside of a liquid, the waves bend what is
/// above it.
vec3 skyDirection(FrameInfo info, vec3 rayDir) {
    if (info.camera_liquid.x <= 0.0 || rayDir.y <= 0.0) {
        return rayDir;
    }
    float dist = info.camera_liquid.x / rayDir.y;
    vec3 surface = info.camera.pos.xyz + rayDir * dist;
    // Smooth, and only the broad waves: the small ones would tear what is above to shreds
    vec2 wavePos = liquidWavePos(surface, info.origin_block, info.origin_offset);
    rayDir.xz += SKY_BEND * liquidWaveSlope(wavePos, info.time, max(dist, LIQUID_FINE_RIPPLES_END));
    return normalize(rayDir);
}

/// How clear the sky is behind the surface of a liquid that has the opacity `alpha` from inside of
/// it: 0 where the surface is a mirror (see `surfaceFromBelow` in `g_buffer_merge.frag`).
float skyClearness(float alpha) {
    return 1.0 - smoothstep(0.45, 0.9, alpha);
}
