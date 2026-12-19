// Constants shared by `post_precipitation.frag` and the client (`rendering/precipitation.rs`).

/// Columns of the height map along X and Z; the camera's column is in the middle.
#define PRECIPITATION_GRID 64
/// A column height for: nothing stops the precipitation.
#define PRECIPITATION_OPEN -32768
/// Vertical distance between the drops (flakes) of a column, in blocks.
#define RAIN_SPACING 4.0
#define SNOW_SPACING 2.5
/// The fall distances passed to the shader wrap around at this many spacings.
#define PRECIPITATION_PHASE_WRAP 1024
