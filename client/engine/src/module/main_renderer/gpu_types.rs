use crate::module::main_renderer::constants::{
    COMPUTE_LOCAL_THREADS_1D, COMPUTE_LOCAL_THREADS_2D, TEXTURE_ID_NONE,
};
use crate::module::ui::color::Color;
use common::glm::{I32Vec4, Mat4, U32Vec4, UVec2, Vec2, Vec4};
use lazy_static::lazy_static;
use vk_wrapper::{
    BindingLoc, BindingType, DescriptorSet, ShaderBinding, ShaderBindingDescription, ShaderStageFlags,
};

/// A material channel: a texture in the atlas or a constant color.
#[derive(Copy, Clone)]
pub enum MatComponent {
    Texture(u16),
    Color(Color),
}

#[derive(Debug, Default, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct CameraInfo {
    pub(crate) pos: Vec4,
    pub(crate) dir: Vec4,
    pub(crate) proj: Mat4,
    pub(crate) view: Mat4,
    pub(crate) view_inverse: Mat4,
    pub(crate) proj_view: Mat4,
    pub(crate) z_near: f32,
    pub(crate) fovy: f32,
}

#[derive(Debug, Default, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct FrameInfo {
    pub(crate) camera: CameraInfo,
    pub(crate) main_light_dir: Vec4,
    pub(crate) atlas_info: U32Vec4,
    pub(crate) frame_size: UVec2,
    pub(crate) surface_size: UVec2,
    pub(crate) scale_factor: f32,
    pub(crate) time: f32,
    pub(crate) fog_distance: Vec2,
    pub(crate) light_dir: Vec4,
    pub(crate) light_color: Vec4,
    pub(crate) ambient_color: Vec4,
    pub(crate) horizon_color: Vec4,
    pub(crate) sun_tint: Vec4,
    /// `.w`: visibility of the moon.
    pub(crate) night_sky: Vec4,
    pub(crate) shadow_cascades: [Mat4; N_SHADOW_CASCADES],
    pub(crate) shadow_texel_sizes: Vec4,
    /// The origin of the rendered coordinates in the world: the block it is in and its position in it.
    pub(crate) origin_block: I32Vec4,
    /// `.w`: height of the clouds above `origin_block`.
    pub(crate) origin_offset: Vec4,
    /// Cover, darkness and the wind offset of the clouds.
    pub(crate) clouds: Vec4,
    /// Flash, and azimuth, seed and brightness of the bolt.
    pub(crate) lightning: Vec4,
    /// `.rgb`: sky light on the clouds, `.a`: share of the direct light they get.
    pub(crate) cloud_light: Vec4,
    /// `.x`: density of the haze at the camera per block, `.y`: how fast it thins upwards per block.
    pub(crate) haze: Vec4,
    /// The scattered sky at the zenith, and low above the horizon towards the sun and away from it.
    pub(crate) sky_zenith: Vec4,
    pub(crate) sky_horizon_sun: Vec4,
    pub(crate) sky_horizon_away: Vec4,
    /// `x`: how far the surface of the liquid that the camera is in is above it, 0 outside of liquids.
    pub(crate) camera_liquid: Vec4,
    pub(crate) prev_proj_view: Mat4,
    /// `.xyz`: current pivot - previous pivot, `.w`: `1.0` if history is valid.
    pub(crate) temporal_reproj: Vec4,
    pub(crate) temporal_frame: U32Vec4,
}

/// The diffuse texture is mapped with the quads' own UVs, once per quad, instead of the
/// world-space anti-tiling projection. For pixel art and sprites.
pub const MATERIAL_FLAG_UV_MAPPED: u32 = 1;
/// Fragments whose diffuse alpha is below `CUTOUT_ALPHA_THRESHOLD` are discarded (foliage, plants).
pub const MATERIAL_FLAG_CUTOUT: u32 = 2;
/// Shades upward faces as a waving liquid surface; goes with vertices marked as waving.
pub const MATERIAL_FLAG_WAVES: u32 = 4;
/// Single texels glint in direct light, like snow crystals.
pub const MATERIAL_FLAG_SPARKLE: u32 = 8;
/// Thin parts like leaves: light shines through to the side that faces away from it.
pub const MATERIAL_FLAG_THIN: u32 = 16;
/// Grows from the ground: darkens towards its root and is lit like the ground around it. Vertices
/// hold the height above the root instead of ambient occlusion.
pub const MATERIAL_FLAG_ROOTED: u32 = 32;

pub(crate) const N_SHADOW_CASCADES: usize = shader_ids::SHADOW_CASCADES as usize;

#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct MaterialInfo {
    pub(crate) diffuse_tex_id: u32,
    pub(crate) specular_tex_id: u32,
    pub(crate) normal_tex_id: u32,
    /// `MATERIAL_FLAG_*` bits; mirrors `Material::flags` in `common.glsl`.
    pub(crate) flags: u32,
    pub(crate) diffuse: Vec4,
    pub(crate) specular: Vec4,
    pub(crate) emission: Vec4,
    /// Pixel-art texels per unit of the texture coordinates; the light is constant over each texel.
    /// 0 for smooth materials.
    pub(crate) pixel_grid: f32,
}

impl MaterialInfo {
    pub fn new(
        diffuse: MatComponent,
        specular: MatComponent,
        normal_tex_id: u16,
        emission: Vec4,
    ) -> MaterialInfo {
        let mut info = MaterialInfo {
            diffuse_tex_id: u32::MAX,
            specular_tex_id: u32::MAX,
            normal_tex_id: if normal_tex_id == TEXTURE_ID_NONE {
                u32::MAX
            } else {
                normal_tex_id as u32
            },
            flags: 0,
            diffuse: Default::default(),
            specular: Default::default(),
            emission,
            pixel_grid: 0.0,
        };

        match diffuse {
            MatComponent::Texture(id) => info.diffuse_tex_id = id as u32,
            MatComponent::Color(col) => info.diffuse = col.to_raw_linear(),
        }
        match specular {
            MatComponent::Texture(id) => info.specular_tex_id = id as u32,
            MatComponent::Color(col) => info.specular = col.to_raw_linear(),
        }

        info
    }

    pub fn with_flags(mut self, flags: u32) -> Self {
        self.flags = flags;
        self
    }

    /// `texels` of pixel art per unit of the texture coordinates.
    pub fn with_pixel_grid(mut self, texels: f32) -> Self {
        self.pixel_grid = texels;
        self
    }
}

lazy_static! {
    pub(crate) static ref ADDITIONAL_PIPELINE_BINDINGS: [(BindingLoc, ShaderBindingDescription); 11] = [
        // Per frame info
        (
            BindingLoc::new(shader_ids::SET_GENERAL_PER_FRAME, shader_ids::BINDING_FRAME_INFO),
            ShaderBinding {
                stage_flags: ShaderStageFlags::VERTEX | ShaderStageFlags::PIXEL,
                binding_type: BindingType::UNIFORM_BUFFER_DYNAMIC,
                count: 1,
            }.auto_describe(),
        ),
        // Material buffer
        (
            BindingLoc::new(shader_ids::SET_GENERAL_PER_FRAME, shader_ids::BINDING_MATERIAL_BUFFER),
            ShaderBinding {
                stage_flags: ShaderStageFlags::PIXEL,
                binding_type: BindingType::STORAGE_BUFFER,
                count: 1,
            }.auto_describe(),
        ),
        // Albedo atlas
        (
            BindingLoc::new(shader_ids::SET_GENERAL_PER_FRAME, shader_ids::BINDING_ALBEDO_ATLAS),
            ShaderBinding {
                stage_flags: ShaderStageFlags::PIXEL,
                binding_type: BindingType::SAMPLED_IMAGE,
                count: 1,
            }.auto_describe(),
        ),
        // Specular atlas
        (
            BindingLoc::new(shader_ids::SET_GENERAL_PER_FRAME, shader_ids::BINDING_SPECULAR_ATLAS),
            ShaderBinding {
                stage_flags: ShaderStageFlags::PIXEL,
                binding_type: BindingType::SAMPLED_IMAGE,
                count: 1,
            }.auto_describe(),
        ),
        // Normal atlas
        (
            BindingLoc::new(shader_ids::SET_GENERAL_PER_FRAME, shader_ids::BINDING_NORMAL_ATLAS),
            ShaderBinding {
                stage_flags: ShaderStageFlags::PIXEL,
                binding_type: BindingType::SAMPLED_IMAGE,
                count: 1,
            }.auto_describe(),
        ),
        // Translucency depths (only used in translucency passes)
        (
            BindingLoc::new(shader_ids::SET_GENERAL_PER_FRAME, shader_ids::BINDING_TRANSPARENCY_DEPTHS),
            ShaderBinding {
                stage_flags: ShaderStageFlags::PIXEL,
                binding_type: BindingType::STORAGE_BUFFER,
                count: 1,
            }.auto_describe(),
        ),
        // Translucency colors (only used in translucency passes)
        (
            BindingLoc::new(shader_ids::SET_GENERAL_PER_FRAME, shader_ids::BINDING_TRANSPARENCY_COLORS),
            ShaderBinding {
                stage_flags: ShaderStageFlags::PIXEL,
                binding_type: BindingType::STORAGE_IMAGE,
                count: 1,
            }.auto_describe(),
        ),
        // Solid depths attachment (only used in translucency depths pass)
        (
            BindingLoc::new(shader_ids::SET_GENERAL_PER_FRAME, shader_ids::BINDING_SOLID_DEPTHS),
            ShaderBinding {
                stage_flags: ShaderStageFlags::PIXEL,
                binding_type: BindingType::INPUT_ATTACHMENT,
                count: 1,
            }.auto_describe(),
        ),
        // Scene depth texture (sampled by overlay shaders)
        (
            BindingLoc::new(shader_ids::SET_GENERAL_PER_FRAME, shader_ids::BINDING_SCENE_DEPTH),
            ShaderBinding {
                stage_flags: ShaderStageFlags::PIXEL,
                binding_type: BindingType::SAMPLED_IMAGE,
                count: 1,
            }.auto_describe(),
        ),
        // Shadow maps
        (
            BindingLoc::new(shader_ids::SET_GENERAL_PER_FRAME, shader_ids::BINDING_SHADOW_MAPS),
            ShaderBinding {
                stage_flags: ShaderStageFlags::PIXEL,
                binding_type: BindingType::SAMPLED_IMAGE,
                count: shader_ids::SHADOW_CASCADES,
            }.auto_describe(),
        ),
        // Per object info
        (
            BindingLoc::new(shader_ids::SET_PER_OBJECT, shader_ids::BINDING_OBJECT_INFO),
            ShaderBinding {
                stage_flags: ShaderStageFlags::VERTEX,
                binding_type: BindingType::UNIFORM_BUFFER_DYNAMIC,
                count: 1,
            }.auto_describe(),
        ),
    ];
}

fn calc_group_count(thread_count: u32, group_size: u32) -> u32 {
    (thread_count + group_size - 1) / group_size
}

pub(crate) fn calc_group_count_1d(thread_count: u32) -> u32 {
    calc_group_count(thread_count, COMPUTE_LOCAL_THREADS_1D)
}

pub(crate) fn calc_group_count_2d(thread_count: (u32, u32)) -> (u32, u32) {
    (
        calc_group_count(thread_count.0, COMPUTE_LOCAL_THREADS_2D),
        calc_group_count(thread_count.1, COMPUTE_LOCAL_THREADS_2D),
    )
}

pub(crate) fn compose_descriptor_sets(
    per_frame_general: DescriptorSet,
    per_frame_custom: DescriptorSet,
    per_object_general: DescriptorSet,
) -> [DescriptorSet; 3] {
    let mut v = [DescriptorSet::default(); 3];
    v[shader_ids::SET_GENERAL_PER_FRAME as usize] = per_frame_general;
    v[shader_ids::SET_CUSTOM_PER_FRAME as usize] = per_frame_custom;
    v[shader_ids::SET_PER_OBJECT as usize] = per_object_general;
    v
}
