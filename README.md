# project-107cf1

A voxel game engine and sandbox built from scratch in Rust with a custom Vulkan renderer.

## Features

### Rendering Engine
- Custom Vulkan 1.3 rendering backend with modern GPU-driven techniques
- Deferred shading with G-buffer
- Sun and moon light with colors derived from the atmospheric sky model; day and night sky with a moon
- Water with screen-space effects
- Cascaded shadow maps, sharp at contact and softer with distance; sparkling materials
- Bloom, tonemapping, and post-processing pipeline
- GPU frustum culling and depth pyramid occlusion
- MSDF-based text rendering
- Basis Universal texture compression

### UI System
- Declarative reactive UI framework with state management
- Flexbox-style layout engine (flow, alignment, padding, constraints)
- HUD overlay with health/satiety indicators
- Inventory system with item slots
- Main menu with world selection
- Debug overlay with runtime information

### World System
- Graph-based world generation (inspired by Hytale's WorldGen V2): density, material and prop graphs built with a Rust builder API
- Climate-driven biomes with blended terrain, 3D caves and overhangs, depth-based material layers and trees
- Rivers, ore pockets, boulders, plants and trees with light-filtering foliage; selectable world types
- Procedural pixel-art block textures from node graphs, registered together with each block and turned at random per face
- Material transitions: ground grows over the edges of neighbouring ground
- Block-based voxel world with 24³ cluster chunks
- Day-night cycle: a 20-minute day, saved with the world
- Dynamic lighting with light propagation
- Liquid simulation with flow dynamics
- Structure generation system (caves, buildings, etc.)

### Physics & Gameplay
- AABB collision detection
- Gravity and player movement physics
- First-person camera controls

### Architecture
- Multi-threaded task execution with work-stealing
- Async coroutine system
- Entity Component System (ECS)
- Resource caching and streaming
- Cross-platform support (macOS, Windows, Linux)

## Project Structure

```
├── base/           # Core game logic (world, physics, registry)
├── client/         # Application entry point and game client
│   ├── engine/     # Rendering engine
│   │   ├── vk-wrapper/   # Vulkan abstraction layer
│   │   ├── msdfgen/      # MSDF font generation
│   │   └── shaders/      # Engine shaders
│   ├── res/        # Game resources (textures, models, fonts)
│   └── src/        # Client source (rendering, UI, game logic)
└── common/         # Shared utilities and types
```

## Building

### Prerequisites

- Rust (latest stable)
- VulkanSDK 1.3+
- LLVM/Clang

### Platform-specific Dependencies

**Windows**
```
- Visual Studio 2019+
- LLVM
```

**Ubuntu/Debian**
```bash
sudo apt install build-essential xorg-dev llvm-dev libclang-dev clang
```

**macOS**
```bash
brew install llvm
```

### Build & Run

```bash
cd client/work_dir
cargo build --release
cargo run --release
```

### Git Hooks

A pre-commit hook that formats all Rust files with `cargo fmt`.

```bash
git config core.hooksPath .githooks
```

## License

See [LICENSE](LICENSE) for details.
