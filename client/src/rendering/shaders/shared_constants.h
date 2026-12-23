// Constants shared by the shaders and the client: build.rs turns this file into Rust constants
// (`rendering::shader_constants`).

// --- Fixed-point layout of packed cluster vertices (`cluster.vert`, `rendering/vertex_packing.rs`).
// Whole numbers only: bindgen reads `1.0` as f64.

/// Packed positions cover the cluster plus this margin (in blocks) on every side, so block models
/// may reach outside their block. Equals `MAX_MODEL_OVERHANG`.
#define POSITION_MARGIN 1
/// Packed positions are fixed-point with a power-of-two step, so the borders of neighbouring
/// clusters decode to the same points and leave no gaps.
#define POSITION_STEPS_PER_BLOCK 2048
/// Texture coordinates are fixed-point too, so texel borders and the texture edges stay exact.
/// They cover `0..16`; the highest bit of the first one marks vertices of overlays, which lie in the
/// plane of another quad and are drawn over it.
#define TEX_UV_STEPS_PER_UNIT 2048
/// The material id takes the low bits of its 16-bit field, enough for the renderer's 4096 materials.
/// The 4 bits above it are 0 if the AO byte is the vertex's own AO. Otherwise the AO byte holds the
/// AO levels (2 bits each) of the 4 corners of a face, which the pixel shader blends over the whole
/// face, and the bits are 1 + u + 3 * v: the vertex's place on the face, in halves of its edges.
#define MATERIAL_ID_BITS 12
/// These 4 bits mark plants: the AO byte is instead the height above their root, from 0 to
/// `PLANT_HEIGHT_RANGE` blocks, which equals `MAX_PLANT_HEIGHT`.
#define AO_PLACE_HEIGHT 15
#define PLANT_HEIGHT_RANGE 2

// --- Precipitation (`post_precipitation.frag`, `rendering/precipitation.rs`).

/// Columns of the height map along X and Z; the camera's column is in the middle.
#define PRECIPITATION_GRID 64
/// A column height for: nothing stops the precipitation.
#define PRECIPITATION_OPEN -32768
/// Vertical distance between the drops (flakes) of a column, in blocks.
#define RAIN_SPACING 4.0
#define SNOW_SPACING 2.5
/// The fall distances passed to the shader wrap around at this many spacings.
#define PRECIPITATION_PHASE_WRAP 1024

// --- The table of the cumulus clouds around the camera, which the client fills each frame
// (`post_clouds.frag`, `post_sky.frag`, `rendering/clouds.rs`).

/// Cells of the table along X and Z for each cumulus layer, and the first of them relative to the
/// table's origin cell. The layers reach as far as they are drawn.
#define CLOUD_TABLE_SIZE_0 9
#define CLOUD_TABLE_FIRST_0 -4
#define CLOUD_TABLE_SIZE_1 18
#define CLOUD_TABLE_FIRST_1 -7
/// Distance up to which the clouds of each cumulus layer are drawn, in blocks: they fade out before
/// it. The towers are seen far away, already pale in the haze.
#define CUMULUS_MAX_DIST_0 7000
#define CUMULUS_MAX_DIST_1 3200
/// Most clouds in the table: more than there are within these distances.
#define CLOUD_TABLE_CLOUDS 192
/// The clouds are drawn at the frame's size divided by this along each axis, which is that many
/// times less work squared: they are soft enough to be scaled up.
#define CLOUD_RESOLUTION_DIVISOR 2
/// Directions around the camera for which the table tells where clouds are. A power of two.
#define CLOUD_TABLE_SECTORS 64
/// Spheres of a cloud (CUMULUS_PUFFS).
#define CLOUD_TABLE_SPHERES 10

/// Fog amount of the scene from which the clouds behind it show through: only the nearly invisible
/// scene at the end of the view distance fades into the sky with the clouds.
#define CLOUD_BEHIND_FOG 0.9
/// Distance of a pixel without clouds.
#define CLOUD_NO_DISTANCE 1e9
