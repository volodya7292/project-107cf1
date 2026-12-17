use crate::module::main_renderer::upload::{BufferUpdate, ImageWrite};
use std::sync::Arc;
use vk_wrapper as vkw;
use vk_wrapper::image::ImageParams;

#[derive(Debug)]
pub enum Error {
    IndexOutOfBounds(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::IndexOutOfBounds(msg) => write!(f, "Index out of bounds: {}", msg),
        }
    }
}

pub struct TextureAtlas {
    image: Arc<vkw::Image>,
    width_in_tiles: u32,
    tile_width: u32,
}

impl TextureAtlas {
    /// Creates an atlas with at least `tile_count` tiles of `tile_width` (rounded up to a power of two).
    /// Its contents are undefined until [Self::init_update] has been uploaded.
    pub fn new(
        device: &Arc<vkw::Device>,
        format: vkw::Format,
        mipmaps: bool,
        tile_count: u32,
        tile_width: u32,
    ) -> Result<TextureAtlas, vkw::DeviceError> {
        let max_tile_width = tile_width.next_power_of_two();
        let width_in_tiles = (tile_count as f64).sqrt().ceil() as u32;
        let width = width_in_tiles * max_tile_width;
        let max_mip_levels = if mipmaps {
            max_tile_width.ilog2().max(3) - 2 // Account for BC block size (4x4)
        } else {
            1
        };

        let image = device.create_image(
            &ImageParams::d2(
                format,
                vkw::ImageUsageFlags::TRANSFER_DST | vkw::ImageUsageFlags::SAMPLED,
                (width, width),
            )
            .with_preferred_mip_levels(max_mip_levels),
            "tex-atlas",
        )?;

        Ok(TextureAtlas {
            image,
            width_in_tiles,
            tile_width: max_tile_width,
        })
    }

    pub fn image(&self) -> Arc<vkw::Image> {
        Arc::clone(&self.image)
    }

    pub fn tile_width(&self) -> u32 {
        self.tile_width
    }

    /// Moves the new atlas image into the layout that [Self::set_texture] expects.
    pub(crate) fn init_update(&self) -> BufferUpdate {
        BufferUpdate::InitImage(Arc::clone(&self.image))
    }

    /// Returns the uploads that write `mip_maps` (level 0 first) into tile `index`.
    pub(crate) fn set_texture(&self, index: u32, mip_maps: Vec<Vec<u8>>) -> Result<Vec<BufferUpdate>, Error> {
        let max_index = self.width_in_tiles * self.width_in_tiles - 1;
        if index > max_index {
            return Err(Error::IndexOutOfBounds(format!(
                "index {} > {}",
                index, max_index
            )));
        }

        let texel_size = vkw::FORMAT_SIZES[&self.image.format()] as usize;
        let updates = mip_maps
            .into_iter()
            .take(self.image.mip_levels() as usize)
            .enumerate()
            .map(|(level, mut data)| {
                let level = level as u32;
                let mip_size = calc_texture_size(self.tile_width, level);
                data.truncate(mip_size as usize * mip_size as usize * texel_size);
                BufferUpdate::Image(ImageWrite {
                    image: Arc::clone(&self.image),
                    mip_level: level,
                    array_layer: 0,
                    offset: calc_texture_offset(self.width_in_tiles, self.tile_width, index, level),
                    size: (mip_size, mip_size),
                    data,
                })
            })
            .collect();
        Ok(updates)
    }
}

fn calc_texture_offset(width_in_tiles: u32, tile_width: u32, index: u32, level: u32) -> (u32, u32) {
    (
        (index % width_in_tiles) * tile_width / (1 << level),
        (index / width_in_tiles) * tile_width / (1 << level),
    )
}

fn calc_texture_size(tile_width: u32, level: u32) -> u32 {
    tile_width / (1 << level)
}
