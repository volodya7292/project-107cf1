// Fixed-point layout of packed cluster vertices. Included by `cluster.vert`; build.rs turns it into
// Rust constants (`rendering::vertex_packing`). Whole numbers only: bindgen reads `1.0` as f64.

/// Packed positions cover the cluster plus this margin (in blocks) on every side, so block models
/// may reach outside their block. Equals `MAX_MODEL_OVERHANG`.
#define POSITION_MARGIN 1
/// Packed positions are fixed-point with a power-of-two step, so the borders of neighbouring
/// clusters decode to the same points and leave no gaps.
#define POSITION_STEPS_PER_BLOCK 2048
/// Texture coordinates are fixed-point too, so texel borders and the texture edges stay exact.
/// They cover `0..32`.
#define TEX_UV_STEPS_PER_UNIT 2048
