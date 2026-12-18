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
/// The material id takes the low bits of its 16-bit field. The bit above it says that the AO byte
/// holds the AO levels (2 bits each) of all 4 corners of the vertex's quad, so the pixel shader can
/// blend them over the whole quad; the 2 bits above that are the vertex's corner (bit 0: along the
/// first edge, bit 1: along the second). Otherwise the AO byte is the vertex's own AO.
#define MATERIAL_ID_BITS 13
