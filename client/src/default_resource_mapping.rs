use crate::rendering::item_visuals::ItemVisuals;
use crate::rendering::texture_material::{Opacity, TextureMaterial};
use crate::rendering::textured_block_model::{
    QuadMaterial, QuadTexUV, TexturedBlockModel, TexturedFoliage, TexturedGround, TexturedPlant,
};
use crate::rendering::ui::backgrounds;
use crate::rendering::ui::image::ImageSource;
use crate::resource_mapping::ResourceMapping;
use base::main_registry::MainRegistry;
use base::overworld::facing::Facing;
use base::procedural_texture::TextureRecipe;
use base::registry::Registry;
use common::glm::Vec4;
use common::resource_file::BufferedResourceReader;
use engine::module::main_renderer::MatComponent;
use engine::module::main_renderer::TextureAtlasType;
use engine::module::ui::color::Color;
use std::sync::Arc;

/// Atlas resolution of generated block textures; their pixel grid is upscaled to it.
const GENERATED_TEXTURE_SIZE: u32 = 256;

/// Registers the texture of `recipe` and its material. Returns the material and whether the texture
/// has holes; `finish` sets what else the material needs, given whether it has holes.
fn register_recipe(
    map: &mut ResourceMapping,
    recipe: &TextureRecipe,
    seed: u64,
    finish: impl FnOnce(TextureMaterial, bool) -> TextureMaterial,
) -> (u16, bool) {
    let image = recipe.render(seed).upscaled(GENERATED_TEXTURE_SIZE);
    let cutout = image.has_transparency();
    let texture = map.register_generated_texture(TextureAtlasType::ALBEDO, image.size, image.rgba, cutout);
    let material = TextureMaterial::new(MatComponent::Texture(texture))
        .with_uv_mapped(true)
        .with_opacity(if cutout { Opacity::Cutout } else { Opacity::Opaque })
        .with_pixel_grid(recipe.resolution())
        .with_sparkle(recipe.sparkles())
        .with_orientation(recipe.orientation());
    (map.register_material(finish(material, cutout)), cutout)
}

/// Builds textures, materials and textured models for every block with a registered appearance.
fn map_block_appearances(map: &mut ResourceMapping, reg: &Registry) {
    for (block_id, appearance) in reg.block_appearances() {
        let block = reg.get_block(block_id).unwrap();
        let model = reg
            .get_block_model(block.model_id())
            .expect("a block with an appearance needs a model");

        let seed = |texture: usize| (block_id as u64) << 8 | texture as u64;
        let mut has_holes = false;
        let materials: Vec<u16> = appearance
            .textures()
            .iter()
            .enumerate()
            .map(|(i, recipe)| {
                let (material, cutout) = register_recipe(map, recipe, seed(i), |material, cutout| {
                    // Textures with holes are leaves and plants
                    material.with_thin(cutout).with_rooted(appearance.plant.is_some())
                });
                has_holes |= cutout;
                material
            })
            .collect();

        // Drawn over other ground with the seed of the top, which they continue
        let top = appearance.texture_index(Some(Facing::PositiveY));
        let mut over_ground =
            |recipe: &TextureRecipe| register_recipe(map, recipe, seed(top), |material, _| material).0 as u32;
        let ground = appearance.ground_rank.map(|rank| TexturedGround {
            rank,
            margins: appearance
                .margin_textures()
                .map(|recipes| recipes.each_ref().map(&mut over_ground)),
        });

        // Quad order of a model: quads inside the block first, then the sides by facing
        let inner_mat = materials[appearance.texture_index(None)];
        let mut quad_materials: Vec<QuadMaterial> = model
            .get_inner_quads()
            .iter()
            .map(|q| QuadMaterial::new(inner_mat).with_tex_uv(QuadTexUV::for_quad(q)))
            .collect();
        for facing in (0..6).map(Facing::from_u8) {
            let material = materials[appearance.texture_index(Some(facing))];
            quad_materials.extend(
                model
                    .get_quads_by_facing(facing)
                    .iter()
                    .map(|q| QuadMaterial::new(material).with_tex_uv(QuadTexUV::for_quad(q))),
            );
        }

        let shade_materials = appearance.shade_texture_indices().map(|i| materials[i] as u32);
        let foliage = appearance.foliage.clone().map(|shape| TexturedFoliage {
            shape,
            materials: shade_materials,
        });
        let plant = appearance.plant.clone().map(|shape| TexturedPlant {
            shape,
            material_id: inner_mat as u32,
        });
        let textured_model = TexturedBlockModel::new(model, &quad_materials, map)
            // Blocks with holes keep the faces between each other, otherwise they look hollow
            .with_merge(!has_holes)
            .with_foliage(foliage)
            .with_branch(appearance.branch.then_some(inner_mat as u32))
            .with_plant(plant)
            .with_ground(ground);
        map.set_block_textured_model(block_id, textured_model);
    }
}

pub struct DefaultResourceMapping {
    mapping: Arc<ResourceMapping>,
}

impl DefaultResourceMapping {
    pub fn init(main_reg: &MainRegistry, resources: &Arc<BufferedResourceReader>) -> Arc<Self> {
        let reg = main_reg.registry();
        let null_tex_res = resources.file().get("textures/test_texture.basis").unwrap();

        let mut map = ResourceMapping::new(
            reg.get_block_model(main_reg.model_cube()).unwrap(),
            null_tex_res,
            Registry::MAX_BLOCKS,
            Registry::MAX_LIQUIDS,
            Registry::MAX_ITEMS,
        );

        // Textures
        let tex_lawn = map.register_texture(
            TextureAtlasType::ALBEDO,
            resources.file().get("textures/lawn.basis").unwrap(),
        );

        let tex_glow = map.register_texture(
            TextureAtlasType::ALBEDO,
            resources.file().get("textures/glow_texture.basis").unwrap(),
        );

        // Materials
        let material_lawn = map.register_material(TextureMaterial::new(MatComponent::Texture(tex_lawn)));
        let material_glow = map.register_material(
            TextureMaterial::new(MatComponent::Texture(tex_glow))
                .with_emission(Vec4::new(2.2, 1.65, 0.85, 1.0)),
        );
        let material_water = map.register_material(
            TextureMaterial::new(MatComponent::Color(Color::from_hex(0x1f6e8aff).with_alpha(0.78)))
                .with_opacity(Opacity::Translucent)
                .with_waves(true),
        );

        map.set_block_textured_model(
            main_reg.block_test.block_id,
            TexturedBlockModel::new(
                reg.get_block_model(main_reg.model_cube()).unwrap(),
                &[QuadMaterial::new(material_lawn); 6],
                &map,
            ),
        );
        map.set_block_textured_model(
            main_reg.block_glow.block_id,
            TexturedBlockModel::new(
                reg.get_block_model(main_reg.model_cube()).unwrap(),
                &[QuadMaterial::new(material_glow); 6],
                &map,
            ),
        );

        map_block_appearances(&mut map, reg);

        map.set_liquid_material(main_reg.liquid_water, material_water);

        {
            let image_data = resources.get_image("/textures/lawn.png").unwrap();
            map.set_item_visuals(
                main_reg.item_block_default,
                ItemVisuals::new(backgrounds::material_item(ImageSource::Data(image_data))),
            );
        }

        Arc::new(Self {
            mapping: Arc::new(map),
        })
    }

    pub fn storage(&self) -> &Arc<ResourceMapping> {
        &self.mapping
    }
}
