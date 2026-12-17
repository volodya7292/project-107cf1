#version 450
#extension GL_GOOGLE_include_directive : require

// No fragment is removed, so depth tests run before the shader also in the depth pass
#define ENGINE_PIXEL_SHADER_OPAQUE
#include "cluster.glsl"
