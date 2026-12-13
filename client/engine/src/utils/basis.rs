//! Helpers for Basis Universal textures.

use basis_universal::{BasisTextureFormat, ColorSpace, Compressor, CompressorParams, UASTC_QUALITY_DEFAULT};

/// Encodes a square RGBA8 image with a full mip chain into a `.basis` (UASTC) file.
/// `srgb` tells whether the pixels are sRGB-encoded colors (as opposed to linear values); it tunes
/// the encoder's error metric and does not convert anything.
/// Takes ~0.1 s for 256x256; thread-safe, so batches can be encoded in parallel.
pub fn encode_rgba_to_basis(size: u32, rgba: &[u8], srgb: bool) -> Vec<u8> {
    assert!(size.is_power_of_two());
    assert_eq!(rgba.len(), (size * size * 4) as usize);

    let mut params = CompressorParams::new();
    params.set_basis_format(BasisTextureFormat::UASTC4x4);
    params.set_uastc_quality_level(UASTC_QUALITY_DEFAULT);
    params.set_generate_mipmaps(true);
    params.set_mipmap_smallest_dimension(1);
    params.set_color_space(if srgb {
        ColorSpace::Srgb
    } else {
        ColorSpace::Linear
    });
    params.source_image_mut(0).init(rgba, size, size, 4);

    let mut compressor = Compressor::new(1);
    // SAFETY: the source image holds `size * size` RGBA pixels, as asserted above
    unsafe {
        compressor.init(&params);
        compressor.process().unwrap();
    }
    compressor.basis_file().to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use basis_universal::{TranscodeParameters, Transcoder, TranscoderTextureFormat};

    #[test]
    fn rgba_roundtrips_through_basis_to_bc7() {
        let size = 256u32;
        let rgba: Vec<u8> = (0..size * size)
            .flat_map(|i| [(i % size) as u8, (i / size) as u8, 128, 255])
            .collect();
        let basis = encode_rgba_to_basis(size, &rgba, true);

        let mut t = Transcoder::new();
        t.prepare_transcoding(&basis).unwrap();
        let info = t.image_info(&basis, 0).unwrap();
        assert_eq!((info.m_width, info.m_height), (size, size));
        // Texture atlases need every level down to 4x4
        assert!(info.m_total_levels >= size.ilog2() - 1);

        for level in 0..=(size / 4).ilog2() {
            let data = t
                .transcode_image_level(
                    &basis,
                    TranscoderTextureFormat::BC7_RGBA,
                    TranscodeParameters {
                        image_index: 0,
                        level_index: level,
                        decode_flags: None,
                        output_row_pitch_in_blocks_or_pixels: None,
                        output_rows_in_pixels: None,
                    },
                )
                .unwrap();
            let blocks = ((size >> level) / 4).pow(2) as usize;
            assert!(data.len() >= blocks * 16, "level {level}");
        }
        t.end_transcoding();
    }
}
