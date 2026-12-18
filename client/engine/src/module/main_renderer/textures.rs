use crate::module::main_renderer::settings::{TextureQuality, TextureSettings};
use crate::module::main_renderer::texture_atlas::TextureAtlas;
use basis_universal::{TranscodeParameters, TranscoderTextureFormat};
use std::sync::Arc;
use vk_wrapper::{Device, Format};

pub(crate) const N_TEXTURE_ATLASES: usize = TextureAtlasType::ALL.len();

#[derive(Copy, Clone, Eq, PartialEq, Hash)]
pub enum TextureAtlasType {
    ALBEDO = 0,
    SPECULAR = 1,
    NORMAL = 2,
}

impl TextureAtlasType {
    /// All atlas types, in atlas index order.
    pub const ALL: [TextureAtlasType; 3] = [
        TextureAtlasType::ALBEDO,
        TextureAtlasType::SPECULAR,
        TextureAtlasType::NORMAL,
    ];

    /// Whether the textures of this atlas hold sRGB colors (as opposed to linear data).
    pub fn is_srgb(&self) -> bool {
        matches!(self, TextureAtlasType::ALBEDO)
    }

    fn format(&self) -> Format {
        match self {
            // sRGB colors, decoded to linear by the sampler
            TextureAtlasType::ALBEDO => Format::BC7_SRGB,
            TextureAtlasType::SPECULAR => Format::BC7_UNORM,
            TextureAtlasType::NORMAL => Format::BC5_RG_UNORM,
        }
    }

    fn basis_decode_type(&self) -> TranscoderTextureFormat {
        match self {
            TextureAtlasType::ALBEDO | TextureAtlasType::SPECULAR => TranscoderTextureFormat::BC7_RGBA,
            TextureAtlasType::NORMAL => TranscoderTextureFormat::BC5_RG,
        }
    }
}

/// Creates one atlas per [TextureAtlasType], indexed by `atlas_type as usize`.
pub(crate) fn create_texture_atlases(
    device: &Arc<Device>,
    settings: &TextureSettings,
    tile_count: u32,
) -> [TextureAtlas; N_TEXTURE_ATLASES] {
    TextureAtlasType::ALL.map(|ty| {
        TextureAtlas::new(
            device,
            ty.format(),
            settings.mipmaps,
            tile_count,
            settings.quality as u32,
        )
        .unwrap()
    })
}

/// Transcodes a `.basis` file into the mip levels an atlas tile holds.
/// Returns `None` if the texture is not square, not a power of two or smaller than `quality`.
pub(crate) fn transcode_basis_texture(
    res_data: &[u8],
    atlas_type: TextureAtlasType,
    quality: TextureQuality,
) -> Option<Vec<Vec<u8>>> {
    let mut t = basis_universal::Transcoder::new();
    t.prepare_transcoding(res_data).unwrap();

    let img_info = t.image_info(res_data, 0).unwrap();
    let width = img_info.m_width;
    let height = img_info.m_height;

    if !width.is_power_of_two() || width != height || width < (quality as u32) {
        return None;
    }

    let mut mipmaps: Vec<_> = (0..img_info.m_total_levels)
        .map(|i| {
            t.transcode_image_level(
                res_data,
                atlas_type.basis_decode_type(),
                TranscodeParameters {
                    image_index: 0,
                    level_index: i,
                    decode_flags: None,
                    output_row_pitch_in_blocks_or_pixels: None,
                    output_rows_in_pixels: None,
                },
            )
            .unwrap()
        })
        .collect();

    t.end_transcoding();

    let first_level = (width / (quality as u32)).ilog2();
    let last_level = (width / 4).ilog2(); // BC block size = 4x4

    Some(
        mipmaps
            .drain((first_level as usize)..=(last_level as usize))
            .collect(),
    )
}
