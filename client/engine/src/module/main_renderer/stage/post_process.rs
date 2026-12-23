use crate::module::main_renderer::UniformsBlock;
use crate::module::main_renderer::constants::{BLOOM_BLURRED_MAX_MIPS, BLOOM_BLURRED_MAX_SIZE};
use crate::module::main_renderer::gpu_types::FrameInfo;
use crate::module::main_renderer::resource_manager::{OwnedDescriptorSets, ResourceManagementScope};
use crate::module::main_renderer::stage::depth::DepthStage;
use crate::module::main_renderer::stage::g_buffer::GBufferStage;
use crate::module::main_renderer::stage::shadow::ShadowStage;
use crate::module::main_renderer::stage::temporal::TemporalStage;
use crate::module::main_renderer::stage::{FrameView, RenderStage};
use common::glm;
use common::glm::Vec2;
use common::parking_lot::Mutex;
use std::mem;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use vk_wrapper::buffer::BufferHandleImpl;
use vk_wrapper::image::ImageParams;
use vk_wrapper::sampler::SamplerClamp;
use vk_wrapper::shader::BindingLoc;
use vk_wrapper::{
    AccessFlags, Attachment, AttachmentColorBlend, AttachmentRef, BindingRes, CmdList, Device, DeviceBuffer,
    Format, Framebuffer, Image, ImageLayout, ImageMod, ImageUsageFlags, ImageView, LoadStore, Pipeline,
    PipelineOutputInfo, PipelineSignature, PipelineStageFlags, PrimitiveTopology, RenderPass, Sampler,
    SamplerFilter, SamplerMipmap, Shader, Subpass, SubpassDependency,
};

/// Pixels of the frame per pixel of the reflections of liquids along each axis, as in `g_buffer.glsl`.
const REFLECTION_DIVISOR: u32 = 3;

pub type PostProcessUniformData = Arc<Mutex<dyn UniformsBlock>>;

/// Where a post process draws.
#[derive(Copy, Clone, PartialEq, Eq)]
pub enum PostProcessTarget {
    /// The frame: its image is the `previousComposition` of the next post process.
    Frame,
    /// Images of its own, `1 / divisor` of the frame along each axis: a color (location 0) and a
    /// number (location 1) per pixel. The post processes after it that have bindings 5 and 6
    /// sample them there, bilinearly.
    Side { divisor: u32 },
}

struct CustomPostProcess {
    name: String,
    pipeline: Arc<Pipeline>,
    target: PostProcessTarget,
    uniform_data: PostProcessUniformData,
    enabled: Option<Arc<AtomicBool>>,
}

pub struct PostProcessStage {
    device: Arc<Device>,
    quad_shader: Arc<Shader>,
    custom_process_render_pass: Arc<RenderPass>,
    /// Of the post processes that draw to `PostProcessTarget::Side`
    side_process_render_pass: Arc<RenderPass>,

    /// Of the merge and of the reflections that it uses
    merge_render_pass: Arc<RenderPass>,
    reflections_pipeline: Arc<Pipeline>,
    merge_pipeline: Arc<Pipeline>,

    combine_main_overlay_render_pass: Arc<RenderPass>,
    combine_main_overlay_pipeline: Arc<Pipeline>,

    bloom_downscale_render_pass: Arc<RenderPass>,
    bloom_upscale_render_pass: Arc<RenderPass>,
    bloom_downscale_pipeline: Arc<Pipeline>,
    bloom_upscale_pipeline: Arc<Pipeline>,
    /// Bilinear, clamped to the edge: bloom pyramid and the upscaling of the scene in tonemap
    linear_sampler: Arc<Sampler>,

    post_processes: Vec<CustomPostProcess>,

    tonemap_render_pass: Arc<RenderPass>,
    tonemap_pipeline: Arc<Pipeline>,
}

#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct DownscalePushConstants {
    src_resolution: Vec2,
}

#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct UpscalePushConstants {
    filter_radius: f32,
}

impl PostProcessStage {
    pub const RES_OUTPUT_FRAMEBUFFER: &'static str = "post-output-fb";
    const RES_MERGE_FRAMEBUFFER: &'static str = "post-merge_framebuffer";

    pub fn new(device: &Arc<Device>) -> Self {
        let merge_render_pass = device
            .create_render_pass(
                &[Attachment {
                    format: Format::RGBA16_FLOAT,
                    init_layout: ImageLayout::UNDEFINED,
                    final_layout: ImageLayout::SHADER_READ,
                    load_store: LoadStore::FinalStore,
                }],
                &[Subpass::new().with_color(vec![AttachmentRef {
                    index: 0,
                    layout: ImageLayout::COLOR_ATTACHMENT,
                }])],
                &[SubpassDependency {
                    src_subpass: 0,
                    dst_subpass: Subpass::EXTERNAL,
                    src_stage_mask: PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    dst_stage_mask: PipelineStageFlags::PIXEL_SHADER,
                    src_access_mask: AccessFlags::COLOR_ATTACHMENT_WRITE,
                    dst_access_mask: AccessFlags::SHADER_READ,
                }],
            )
            .unwrap();

        let quad_shader = device
            .create_vertex_shader(
                include_bytes!("../../../../shaders/build/quad.vert.spv"),
                &[],
                "quad.vert",
            )
            .unwrap();
        let create_merge_pipeline = |code, name| {
            let pixel_shader = device.create_pixel_shader(code, name).unwrap();
            let signature = device
                .create_pipeline_signature(&[Arc::clone(&quad_shader), pixel_shader], &[])
                .unwrap();
            device
                .create_graphics_pipeline(
                    PipelineOutputInfo::RenderPass {
                        pass: Arc::clone(&merge_render_pass),
                        subpass: 0,
                    },
                    PrimitiveTopology::TRIANGLE_LIST,
                    Default::default(),
                    Default::default(),
                    &[],
                    &signature,
                    &[],
                )
                .unwrap()
        };
        let reflections_pipeline = create_merge_pipeline(
            include_bytes!("../../../../shaders/build/liquid_reflections.frag.spv").as_slice(),
            "liquid_reflections.frag",
        );
        let merge_pipeline = create_merge_pipeline(
            include_bytes!("../../../../shaders/build/g_buffer_merge.frag.spv").as_slice(),
            "g_buffer_merge.frag",
        );

        let combine_main_overlay_render_pass = device
            .create_render_pass(
                &[Attachment {
                    format: Format::RGBA16_FLOAT,
                    init_layout: ImageLayout::UNDEFINED,
                    final_layout: ImageLayout::SHADER_READ,
                    load_store: LoadStore::FinalStore,
                }],
                &[Subpass::new().with_color(vec![AttachmentRef {
                    index: 0,
                    layout: ImageLayout::COLOR_ATTACHMENT,
                }])],
                &[SubpassDependency {
                    src_subpass: 0,
                    dst_subpass: Subpass::EXTERNAL,
                    src_stage_mask: PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    dst_stage_mask: PipelineStageFlags::PIXEL_SHADER,
                    src_access_mask: AccessFlags::COLOR_ATTACHMENT_WRITE,
                    dst_access_mask: AccessFlags::SHADER_READ,
                }],
            )
            .unwrap();

        let combine_main_overlay_pixel_shader = device
            .create_pixel_shader(
                include_bytes!("../../../../shaders/build/combine_main_and_overlay.frag.spv"),
                "combine_main_and_overlay.frag",
            )
            .unwrap();
        let combine_main_overlay_signature = device
            .create_pipeline_signature(
                &[Arc::clone(&quad_shader), combine_main_overlay_pixel_shader],
                &[],
            )
            .unwrap();
        let combine_main_overlay_pipeline = device
            .create_graphics_pipeline(
                vk_wrapper::PipelineOutputInfo::RenderPass {
                    pass: combine_main_overlay_render_pass.clone(),
                    subpass: 0,
                },
                PrimitiveTopology::TRIANGLE_LIST,
                Default::default(),
                Default::default(),
                &[],
                &combine_main_overlay_signature,
                &[],
            )
            .unwrap();

        let bloom_downscale_render_pass = device
            .create_render_pass(
                &[Attachment {
                    format: Format::RGBA16_FLOAT,
                    init_layout: ImageLayout::UNDEFINED,
                    final_layout: ImageLayout::SHADER_READ,
                    load_store: LoadStore::FinalStore,
                }],
                &[Subpass::new().with_color(vec![AttachmentRef {
                    index: 0,
                    layout: ImageLayout::COLOR_ATTACHMENT,
                }])],
                &[
                    SubpassDependency {
                        src_subpass: Subpass::EXTERNAL,
                        dst_subpass: 0,
                        src_stage_mask: PipelineStageFlags::ALL_GRAPHICS,
                        dst_stage_mask: PipelineStageFlags::ALL_GRAPHICS,
                        src_access_mask: AccessFlags::MEMORY_READ | AccessFlags::MEMORY_WRITE,
                        dst_access_mask: AccessFlags::MEMORY_READ | AccessFlags::MEMORY_WRITE,
                    },
                    SubpassDependency {
                        src_subpass: 0,
                        dst_subpass: Subpass::EXTERNAL,
                        src_stage_mask: PipelineStageFlags::ALL_GRAPHICS,
                        dst_stage_mask: PipelineStageFlags::ALL_GRAPHICS,
                        src_access_mask: AccessFlags::MEMORY_READ | AccessFlags::MEMORY_WRITE,
                        dst_access_mask: AccessFlags::MEMORY_READ | AccessFlags::MEMORY_WRITE,
                    },
                ],
            )
            .unwrap();
        let bloom_upscale_render_pass = device
            .create_render_pass(
                &[Attachment {
                    format: Format::RGBA16_FLOAT,
                    init_layout: ImageLayout::SHADER_READ,
                    final_layout: ImageLayout::SHADER_READ,
                    load_store: LoadStore::InitLoadFinalStore,
                }],
                &[Subpass::new().with_color(vec![AttachmentRef {
                    index: 0,
                    layout: ImageLayout::COLOR_ATTACHMENT,
                }])],
                &[
                    SubpassDependency {
                        src_subpass: Subpass::EXTERNAL,
                        dst_subpass: 0,
                        src_stage_mask: PipelineStageFlags::ALL_GRAPHICS,
                        dst_stage_mask: PipelineStageFlags::ALL_GRAPHICS,
                        src_access_mask: AccessFlags::MEMORY_READ | AccessFlags::MEMORY_WRITE,
                        dst_access_mask: AccessFlags::MEMORY_READ | AccessFlags::MEMORY_WRITE,
                    },
                    SubpassDependency {
                        src_subpass: 0,
                        dst_subpass: Subpass::EXTERNAL,
                        src_stage_mask: PipelineStageFlags::ALL_GRAPHICS,
                        dst_stage_mask: PipelineStageFlags::ALL_GRAPHICS,
                        src_access_mask: AccessFlags::MEMORY_READ | AccessFlags::MEMORY_WRITE,
                        dst_access_mask: AccessFlags::MEMORY_READ | AccessFlags::MEMORY_WRITE,
                    },
                ],
            )
            .unwrap();

        let bloom_downscale_pixel_shader = device
            .create_pixel_shader(
                include_bytes!("../../../../shaders/build/bloom_downscale.frag.spv"),
                "bloom_downscale.frag",
            )
            .unwrap();
        let bloom_upscale_pixel_shader = device
            .create_pixel_shader(
                include_bytes!("../../../../shaders/build/bloom_upscale.frag.spv"),
                "bloom_upscale.frag",
            )
            .unwrap();
        let bloom_downscale_signature = device
            .create_pipeline_signature(&[Arc::clone(&quad_shader), bloom_downscale_pixel_shader], &[])
            .unwrap();
        let bloom_upscale_signature = device
            .create_pipeline_signature(&[Arc::clone(&quad_shader), bloom_upscale_pixel_shader], &[])
            .unwrap();

        let bloom_downscale_pipeline = device
            .create_graphics_pipeline(
                PipelineOutputInfo::RenderPass {
                    pass: bloom_downscale_render_pass.clone(),
                    subpass: 0,
                },
                PrimitiveTopology::TRIANGLE_LIST,
                Default::default(),
                Default::default(),
                &[],
                &bloom_downscale_signature,
                &[],
            )
            .unwrap();

        let bloom_upscale_pipeline = device
            .create_graphics_pipeline(
                PipelineOutputInfo::RenderPass {
                    pass: bloom_upscale_render_pass.clone(),
                    subpass: 0,
                },
                PrimitiveTopology::TRIANGLE_LIST,
                Default::default(),
                Default::default(),
                &[(0, AttachmentColorBlend::additive())],
                &bloom_upscale_signature,
                &[],
            )
            .unwrap();

        let custom_process_render_pass = device
            .create_render_pass(
                &[Attachment {
                    format: Format::RGBA16_FLOAT,
                    init_layout: ImageLayout::UNDEFINED,
                    final_layout: ImageLayout::SHADER_READ,
                    load_store: LoadStore::FinalStore,
                }],
                &[Subpass::new().with_color(vec![AttachmentRef {
                    index: 0,
                    layout: ImageLayout::COLOR_ATTACHMENT,
                }])],
                &[SubpassDependency {
                    src_subpass: 0,
                    dst_subpass: Subpass::EXTERNAL,
                    src_stage_mask: PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | PipelineStageFlags::PIXEL_SHADER,
                    dst_stage_mask: PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | PipelineStageFlags::PIXEL_SHADER,
                    src_access_mask: AccessFlags::COLOR_ATTACHMENT_WRITE | AccessFlags::SHADER_READ,
                    dst_access_mask: AccessFlags::COLOR_ATTACHMENT_WRITE | AccessFlags::SHADER_READ,
                }],
            )
            .unwrap();

        let side_process_render_pass = device
            .create_render_pass(
                &[Format::RGBA16_FLOAT, Format::R32_FLOAT].map(|format| Attachment {
                    format,
                    init_layout: ImageLayout::UNDEFINED,
                    final_layout: ImageLayout::SHADER_READ,
                    load_store: LoadStore::FinalStore,
                }),
                &[Subpass::new().with_color(
                    [0, 1]
                        .map(|index| AttachmentRef {
                            index,
                            layout: ImageLayout::COLOR_ATTACHMENT,
                        })
                        .to_vec(),
                )],
                &[SubpassDependency {
                    src_subpass: 0,
                    dst_subpass: Subpass::EXTERNAL,
                    src_stage_mask: PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | PipelineStageFlags::PIXEL_SHADER,
                    dst_stage_mask: PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | PipelineStageFlags::PIXEL_SHADER,
                    src_access_mask: AccessFlags::COLOR_ATTACHMENT_WRITE | AccessFlags::SHADER_READ,
                    dst_access_mask: AccessFlags::COLOR_ATTACHMENT_WRITE | AccessFlags::SHADER_READ,
                }],
            )
            .unwrap();

        let tonemap_render_pass = device
            .create_render_pass(
                &[Attachment {
                    format: Format::RGBA16_FLOAT,
                    init_layout: ImageLayout::UNDEFINED,
                    final_layout: ImageLayout::SHADER_READ,
                    load_store: LoadStore::FinalStore,
                }],
                &[Subpass::new().with_color(vec![AttachmentRef {
                    index: 0,
                    layout: ImageLayout::COLOR_ATTACHMENT,
                }])],
                &[SubpassDependency {
                    src_subpass: 0,
                    dst_subpass: Subpass::EXTERNAL,
                    src_stage_mask: PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    dst_stage_mask: PipelineStageFlags::PIXEL_SHADER,
                    src_access_mask: AccessFlags::COLOR_ATTACHMENT_WRITE,
                    dst_access_mask: AccessFlags::SHADER_READ,
                }],
            )
            .unwrap();

        let tonemap_pixel_shader = device
            .create_pixel_shader(
                include_bytes!("../../../../shaders/build/tonemap.frag.spv"),
                "tonemap.frag",
            )
            .unwrap();
        let tonemap_signature = device
            .create_pipeline_signature(&[Arc::clone(&quad_shader), tonemap_pixel_shader], &[])
            .unwrap();
        let tonemap_pipeline = device
            .create_graphics_pipeline(
                PipelineOutputInfo::RenderPass {
                    pass: tonemap_render_pass.clone(),
                    subpass: 0,
                },
                PrimitiveTopology::TRIANGLE_LIST,
                Default::default(),
                Default::default(),
                &[],
                &tonemap_signature,
                &[],
            )
            .unwrap();

        let linear_sampler = device
            .create_sampler(
                SamplerFilter::LINEAR,
                SamplerFilter::LINEAR,
                SamplerMipmap::NEAREST,
                SamplerClamp::CLAMP_TO_EDGE,
                1.0,
            )
            .unwrap();

        Self {
            device: Arc::clone(device),
            quad_shader,
            custom_process_render_pass,
            side_process_render_pass,
            merge_render_pass,
            reflections_pipeline,
            merge_pipeline,
            combine_main_overlay_render_pass,
            combine_main_overlay_pipeline,
            bloom_downscale_render_pass,
            bloom_upscale_render_pass,
            bloom_downscale_pipeline,
            bloom_upscale_pipeline,
            linear_sampler,
            post_processes: vec![],
            tonemap_render_pass,
            tonemap_pipeline,
        }
    }

    pub fn add_custom_post_process(
        &mut self,
        name: &str,
        pixel_shader: Arc<Shader>,
        uniform_data: Arc<Mutex<dyn UniformsBlock>>,
        enabled: Option<Arc<AtomicBool>>,
        target: PostProcessTarget,
    ) {
        let signature = self
            .device
            .create_pipeline_signature(&[Arc::clone(&self.quad_shader), pixel_shader], &[])
            .unwrap();

        let pipeline = self
            .device
            .create_graphics_pipeline(
                PipelineOutputInfo::RenderPass {
                    pass: Arc::clone(self.custom_render_pass(target)),
                    subpass: 0,
                },
                PrimitiveTopology::TRIANGLE_LIST,
                Default::default(),
                Default::default(),
                &[],
                &signature,
                &[],
            )
            .unwrap();

        self.post_processes.push(CustomPostProcess {
            name: name.to_string(),
            pipeline,
            target,
            uniform_data,
            enabled,
        });
    }

    fn custom_render_pass(&self, target: PostProcessTarget) -> &Arc<RenderPass> {
        match target {
            PostProcessTarget::Frame => &self.custom_process_render_pass,
            PostProcessTarget::Side { .. } => &self.side_process_render_pass,
        }
    }

    /// Binds the scene and what was computed from it, as in `g_buffer.glsl`, to `desc`.
    fn bind_g_buffer(
        &self,
        desc: &OwnedDescriptorSets,
        signature: &PipelineSignature,
        resources: &ResourceManagementScope,
        ctx: &FrameView,
    ) {
        let g_framebuffer: Arc<Framebuffer> = resources.get(GBufferStage::RES_FRAMEBUFFER);
        let attachment = |id, layout| {
            let image = g_framebuffer.get_image(id).unwrap();
            BindingRes::Image(Arc::clone(image), None, layout)
        };
        let translucency_depths: Arc<DeviceBuffer> = resources.get(DepthStage::RES_TRANSLUCENCY_DEPTHS_IMAGE);
        let translucency_colors = resources.get_image(DepthStage::RES_TRANSLUCENCY_COLORS_IMAGE);
        let shadow_mask = resources.get_image(TemporalStage::shadow_mask_name(ctx.temporal_frame));

        let inputs = [
            attachment(GBufferStage::POSITION_ATTACHMENT_ID, ImageLayout::SHADER_READ),
            attachment(GBufferStage::ALBEDO_ATTACHMENT_ID, ImageLayout::SHADER_READ),
            attachment(GBufferStage::SPECULAR_ATTACHMENT_ID, ImageLayout::SHADER_READ),
            attachment(GBufferStage::EMISSIVE_ATTACHMENT_ID, ImageLayout::SHADER_READ),
            attachment(GBufferStage::NORMAL_ATTACHMENT_ID, ImageLayout::SHADER_READ),
            attachment(GBufferStage::DEPTH_ATTACHMENT_ID, ImageLayout::DEPTH_STENCIL_READ),
            BindingRes::BufferRange(ctx.per_frame_ub.handle(), 0..mem::size_of::<FrameInfo>() as u64),
            BindingRes::Buffer(translucency_depths.handle()),
            BindingRes::Image(translucency_colors, None, ImageLayout::GENERAL),
            BindingRes::Image(shadow_mask, None, ImageLayout::SHADER_READ),
        ];
        let inputs = (0..).zip(inputs).map(|(id, input)| (id, 0, input));
        self.bind_used(desc, signature, inputs);
    }

    /// Binds those of the `inputs` (by binding and array index) that the shaders of `signature` use.
    fn bind_used(
        &self,
        desc: &OwnedDescriptorSets,
        signature: &PipelineSignature,
        inputs: impl IntoIterator<Item = (u32, u32, BindingRes)>,
    ) {
        let bindings: Vec<_> = inputs
            .into_iter()
            .filter(|(id, _, _)| signature.bindings().contains_key(&BindingLoc::new(0, *id)))
            .map(|(id, index, input)| desc.create_binding(id, index, input))
            .collect();
        unsafe { self.device.update_descriptor_set(desc.get(0), &bindings) };
    }

    /// What liquids reflect of the scene, at a lower resolution.
    fn liquid_reflections_stage(
        &self,
        cl: &mut CmdList,
        resources: &ResourceManagementScope,
        ctx: &FrameView,
    ) -> Arc<Image> {
        let size = (
            ctx.render_size.0.div_ceil(REFLECTION_DIVISOR),
            ctx.render_size.1.div_ceil(REFLECTION_DIVISOR),
        );
        let framebuffer = resources.request("post-reflections-framebuffer", (size,), |(size,), _| {
            self.merge_render_pass
                .create_framebuffer(*size, &[(0, ImageMod::AdditionalUsage(ImageUsageFlags::SAMPLED))])
                .unwrap()
        });
        let signature = self.reflections_pipeline.signature();
        let desc = resources.request_descriptors("post-reflections-desc", signature, 0, 1);
        self.bind_g_buffer(&desc, signature, resources, ctx);

        cl.begin_label("liquid_reflections");
        cl.begin_render_pass(&self.merge_render_pass, &framebuffer, &[], false);
        cl.bind_pipeline(&self.reflections_pipeline);
        cl.bind_graphics_inputs(signature, 0, &[desc.get(0)], &[]);
        cl.draw(3, 0);
        cl.end_render_pass();
        cl.end_label();

        Arc::clone(framebuffer.get_image(0).unwrap())
    }

    fn g_buffer_merge_stage(
        &self,
        cl: &mut CmdList,
        resources: &ResourceManagementScope,
        ctx: &FrameView,
        reflections: Arc<Image>,
    ) -> Arc<Image> {
        let merge_framebuffer = resources.request(
            Self::RES_MERGE_FRAMEBUFFER,
            (ctx.render_size,),
            |(render_size,), _| {
                self.merge_render_pass
                    .create_framebuffer(
                        *render_size,
                        &[(0, ImageMod::AdditionalUsage(ImageUsageFlags::SAMPLED))],
                    )
                    .unwrap()
            },
        );
        let signature = self.merge_pipeline.signature();
        let desc = resources.request_descriptors("post-merge-desc", signature, 0, 1);
        self.bind_g_buffer(&desc, signature, resources, ctx);
        let reflections = BindingRes::Image(reflections, None, ImageLayout::SHADER_READ);
        unsafe {
            self.device
                .update_descriptor_set(desc.get(0), &[desc.create_binding(10, 0, reflections)]);
        }

        cl.begin_label("g_buffer_merge");
        cl.begin_render_pass(&self.merge_render_pass, &merge_framebuffer, &[], false);
        cl.bind_pipeline(&self.merge_pipeline);
        cl.bind_graphics_inputs(signature, 0, &[desc.get(0)], &[]);
        cl.draw(3, 0);
        cl.end_render_pass();
        cl.end_label();

        Arc::clone(merge_framebuffer.get_image(0).unwrap())
    }

    fn custom_post_processing(
        &self,
        cl: &mut CmdList,
        resources: &ResourceManagementScope,
        ctx: &FrameView,
        input_position: &Arc<Image>,
        input_image: Arc<Image>,
        input_depth: &Arc<Image>,
    ) -> Arc<Image> {
        let mut curr_back_image = input_image;
        // The images of the last post process that drew to the side
        let mut side_images: Option<[Arc<Image>; 2]> = None;

        for CustomPostProcess {
            name,
            pipeline,
            target,
            uniform_data,
            enabled,
        } in &self.post_processes
        {
            if let Some(flag) = enabled {
                if !flag.load(Ordering::Relaxed) {
                    continue;
                }
            }
            let render_pass = self.custom_render_pass(*target);
            let size = match *target {
                PostProcessTarget::Frame => ctx.render_size,
                PostProcessTarget::Side { divisor } => (
                    ctx.render_size.0.div_ceil(divisor).max(1),
                    ctx.render_size.1.div_ceil(divisor).max(1),
                ),
            };
            let fb = resources.request(&format!("post_{name}_fb"), (size,), |(size,), _| {
                let sampled = ImageMod::AdditionalUsage(ImageUsageFlags::SAMPLED);
                let mods = [(0, sampled.clone()), (1, sampled)];
                let attachments = if *target == PostProcessTarget::Frame { 1 } else { 2 };
                render_pass
                    .create_framebuffer(*size, &mods[..attachments])
                    .unwrap()
            });

            let custom_ub_present = !uniform_data.lock().as_raw().is_empty();
            let custom_info_ub = custom_ub_present.then(|| {
                resources.request_uniform_buffer_raw(
                    &format!("post_{name}_ub"),
                    uniform_data.lock().as_raw(),
                    cl,
                )
            });

            let resources_desc =
                resources.request_descriptors(&format!("post_{name}_desc"), pipeline.signature(), 0, 1);

            let sampled = |image: &Arc<Image>, layout| BindingRes::Image(Arc::clone(image), None, layout);
            let mut inputs = vec![
                (0, 0, sampled(&curr_back_image, ImageLayout::SHADER_READ)),
                (1, 0, sampled(input_position, ImageLayout::SHADER_READ)),
                (2, 0, sampled(input_depth, ImageLayout::DEPTH_STENCIL_READ)),
                (
                    3,
                    0,
                    BindingRes::BufferRange(ctx.per_frame_ub.handle(), 0..mem::size_of::<FrameInfo>() as u64),
                ),
            ];
            if let Some(custom_info_ub) = custom_info_ub {
                inputs.push((4, 0, BindingRes::Buffer(custom_info_ub.handle())));
            }
            for (id, image) in (5..).zip(side_images.iter().flatten()) {
                let sampler = Some(Arc::clone(&self.linear_sampler));
                inputs.push((
                    id,
                    0,
                    BindingRes::Image(Arc::clone(image), sampler, ImageLayout::SHADER_READ),
                ));
            }
            for (index, map) in (0..).zip(ShadowStage::shadow_maps(resources)) {
                inputs.push((7, index, sampled(&map, ImageLayout::SHADER_READ)));
            }
            self.bind_used(&resources_desc, pipeline.signature(), inputs);

            cl.begin_label(&format!("post_{name}"));
            cl.bind_pipeline(pipeline);
            cl.begin_render_pass(render_pass, &fb, &[], false);

            cl.bind_graphics_inputs(pipeline.signature(), 0, &[resources_desc.get(0)], &[]);
            cl.draw(3, 0);

            cl.end_render_pass();
            cl.end_label();

            let images = [0, 1].map(|index| fb.get_image(index).cloned());
            match (*target, images) {
                (PostProcessTarget::Frame, [Some(image), _]) => curr_back_image = image,
                (PostProcessTarget::Side { .. }, [Some(color), Some(number)]) => {
                    side_images = Some([color, number]);
                }
                _ => unreachable!("the render pass has these attachments"),
            }
        }

        curr_back_image
    }

    fn combine_main_and_overlay_stage(
        &self,
        cl: &mut CmdList,
        resources: &ResourceManagementScope,
        ctx: &FrameView,
        main_source_image: &Arc<Image>,
        g_overlay_albedo: &Arc<Image>,
    ) -> Arc<Image> {
        let desc = resources.request_descriptors(
            "post_combine-main-overlay_desc",
            self.combine_main_overlay_pipeline.signature(),
            0,
            1,
        );

        unsafe {
            self.device.update_descriptor_set(
                desc.get(0),
                &[
                    desc.create_binding(
                        0,
                        0,
                        BindingRes::Image(
                            Arc::clone(main_source_image),
                            Some(Arc::clone(&self.linear_sampler)),
                            ImageLayout::SHADER_READ,
                        ),
                    ),
                    desc.create_binding(
                        1,
                        0,
                        BindingRes::Image(
                            Arc::clone(g_overlay_albedo),
                            Some(Arc::clone(&self.linear_sampler)),
                            ImageLayout::SHADER_READ,
                        ),
                    ),
                ],
            );
        }

        // Bloom scales it down anyway
        let size = (ctx.render_size.0.div_ceil(2), ctx.render_size.1.div_ceil(2));
        let framebuffer = resources.request("post_combine-main-overlay", (size,), |(size,), _| {
            self.combine_main_overlay_render_pass
                .create_framebuffer(*size, &[(0, ImageMod::AdditionalUsage(ImageUsageFlags::SAMPLED))])
                .unwrap()
        });

        // Mix source and bloom
        cl.bind_pipeline(&self.combine_main_overlay_pipeline);
        cl.bind_graphics_inputs(
            self.combine_main_overlay_pipeline.signature(),
            0,
            &[desc.get(0)],
            &[],
        );
        cl.begin_label("combine_main_overlay");
        cl.begin_render_pass(&self.combine_main_overlay_render_pass, &framebuffer, &[], false);
        cl.draw(3, 0);
        cl.end_render_pass();
        cl.end_label();

        Arc::clone(framebuffer.get_image(0).unwrap())
    }

    fn bloom_stage(
        &self,
        cl: &mut CmdList,
        resources: &ResourceManagementScope,
        ctx: &FrameView,
        combined_source_image: &Arc<Image>,
    ) -> Arc<ImageView> {
        // Algorithm overview (example with four mipmaps)
        // 1. Downscaling
        // I1 = downscale(SOURCE);
        // I2 = downscale(I1);
        // I3 = downscale(I2);
        // I4 = downscale(I3);
        //
        // 2. Upscaling
        // I3 += blur(I4, radius3)
        // I2 += blur(I3, radius2)
        // I1 += blur(I2, radius1)
        //
        // FINAL = mix(SOURCE, I1, factor)

        let render_size_min = ctx.render_size.0.min(ctx.render_size.1);
        let blur_img_scale_factor = (BLOOM_BLURRED_MAX_SIZE as f32 / render_size_min as f32).min(1.0);
        let blurred_image_size = (
            (ctx.render_size.0 as f32 * blur_img_scale_factor) as u32,
            (ctx.render_size.1 as f32 * blur_img_scale_factor) as u32,
        );

        let bloom_image = resources.request_image(
            "post-blurred-output",
            ImageParams::d2(
                Format::RGBA16_FLOAT,
                ImageUsageFlags::COLOR_ATTACHMENT | ImageUsageFlags::SAMPLED,
                blurred_image_size,
            )
            .with_preferred_mip_levels(BLOOM_BLURRED_MAX_MIPS),
        );

        let bloom_image_views = resources.request(
            "post-blurred-image-view",
            (Arc::clone(&bloom_image),),
            |(blurred_image,), _| {
                let views: Vec<_> = (0..blurred_image.mip_levels())
                    .map(|i| {
                        blurred_image
                            .create_view()
                            .base_mip_level(i)
                            .mip_level_count(1)
                            .build()
                            .unwrap()
                    })
                    .collect();
                Arc::new(views)
            },
        );

        let bloom_framebuffers = resources.request(
            "post-bloom-downscale-fb",
            (Arc::clone(&bloom_image_views),),
            |(blurred_image_views,), _| {
                let fbs: Vec<_> = blurred_image_views
                    .iter()
                    .enumerate()
                    .map(|(i, view)| {
                        self.bloom_downscale_render_pass
                            .create_framebuffer(
                                bloom_image.mip_size(i as u32),
                                &[(0, ImageMod::OverrideImageView(Arc::clone(view)))],
                            )
                            .unwrap()
                    })
                    .collect();
                Arc::new(fbs)
            },
        );

        let downscale_descs = resources.request_descriptors(
            "post-downscale-desc",
            self.bloom_downscale_pipeline.signature(),
            0,
            bloom_image.mip_levels() as usize,
        );
        let upscale_descs = resources.request_descriptors(
            "post-upscale-desc",
            self.bloom_upscale_pipeline.signature(),
            0,
            bloom_image.mip_levels() as usize - 1,
        );

        unsafe {
            for (i, set) in downscale_descs.sets().iter().enumerate() {
                self.device.update_descriptor_set(
                    *set,
                    &[downscale_descs.create_binding(
                        0,
                        0,
                        BindingRes::ImageView(
                            if i == 0 {
                                Arc::clone(combined_source_image.view())
                            } else {
                                Arc::clone(&bloom_image_views[i - 1])
                            },
                            Some(Arc::clone(&self.linear_sampler)),
                            ImageLayout::SHADER_READ,
                        ),
                    )],
                );
            }
            for (i, set) in upscale_descs.sets().iter().enumerate() {
                self.device.update_descriptor_set(
                    *set,
                    &[upscale_descs.create_binding(
                        0,
                        0,
                        BindingRes::ImageView(
                            Arc::clone(&bloom_image_views[bloom_image_views.len() - 1 - i]),
                            Some(Arc::clone(&self.linear_sampler)),
                            ImageLayout::SHADER_READ,
                        ),
                    )],
                );
            }
        }

        // ------------------------------------------------------------------------------------

        // Do downscaling
        cl.begin_label("bloom");
        cl.bind_pipeline(&self.bloom_downscale_pipeline);

        for (i, (fb, desc)) in bloom_framebuffers.iter().zip(downscale_descs.sets()).enumerate() {
            cl.begin_render_pass(&self.bloom_downscale_render_pass, fb, &[], false);
            cl.bind_graphics_inputs(self.bloom_downscale_pipeline.signature(), 0, &[*desc], &[]);

            let src_size = if i == 0 {
                combined_source_image.size_2d()
            } else {
                bloom_image.mip_size((i - 1) as u32)
            };

            cl.push_constants(
                self.bloom_downscale_pipeline.signature(),
                &DownscalePushConstants {
                    src_resolution: glm::vec2(src_size.0 as f32, src_size.1 as f32),
                },
            );
            cl.draw(3, 0);
            cl.end_render_pass();
        }

        // Do upscaling
        cl.bind_pipeline(&self.bloom_upscale_pipeline);
        cl.push_constants(
            self.bloom_upscale_pipeline.signature(),
            &UpscalePushConstants { filter_radius: 0.005 },
        );

        for (fb, desc) in bloom_framebuffers[0..bloom_framebuffers.len() - 1]
            .iter()
            .rev()
            .zip(upscale_descs.sets())
        {
            cl.begin_render_pass(&self.bloom_upscale_render_pass, fb, &[], false);
            cl.bind_graphics_inputs(self.bloom_upscale_pipeline.signature(), 0, &[*desc], &[]);
            cl.draw(3, 0);
            cl.end_render_pass();
        }
        cl.end_label();

        Arc::clone(&bloom_image_views[0])
    }

    fn tonemap_stage(
        &self,
        cl: &mut CmdList,
        resources: &ResourceManagementScope,
        ctx: &FrameView,
        g_overlay_albedo: &Arc<Image>,
        main_source_image: &Arc<Image>,
        bloom: &Arc<ImageView>,
    ) {
        let tonemap_desc =
            resources.request_descriptors("post-tonemap-desc", self.tonemap_pipeline.signature(), 0, 1);

        unsafe {
            self.device.update_descriptor_set(
                tonemap_desc.get(0),
                &[
                    tonemap_desc.create_binding(
                        0,
                        0,
                        BindingRes::Image(
                            Arc::clone(main_source_image),
                            Some(Arc::clone(&self.linear_sampler)),
                            ImageLayout::SHADER_READ,
                        ),
                    ),
                    tonemap_desc.create_binding(
                        1,
                        0,
                        BindingRes::Image(Arc::clone(g_overlay_albedo), None, ImageLayout::SHADER_READ),
                    ),
                    tonemap_desc.create_binding(
                        2,
                        0,
                        BindingRes::ImageView(
                            Arc::clone(bloom),
                            Some(Arc::clone(&self.linear_sampler)),
                            ImageLayout::SHADER_READ,
                        ),
                    ),
                ],
            );
        }

        // Output at surface size: upscales the scene (bilinear) under the native-resolution UI
        let tonemap_fb = resources.request(
            Self::RES_OUTPUT_FRAMEBUFFER,
            (ctx.surface_size,),
            |(surface_size,), _| {
                self.tonemap_render_pass
                    .create_framebuffer(
                        *surface_size,
                        &[(
                            0,
                            // Captures read the image back
                            ImageMod::AdditionalUsage(
                                ImageUsageFlags::SAMPLED | ImageUsageFlags::TRANSFER_SRC,
                            ),
                        )],
                    )
                    .unwrap()
            },
        );

        // Mix source and bloom
        cl.bind_pipeline(&self.tonemap_pipeline);
        cl.bind_graphics_inputs(self.tonemap_pipeline.signature(), 0, &[tonemap_desc.get(0)], &[]);
        cl.begin_label("tonemap");
        cl.begin_render_pass(&self.tonemap_render_pass, &tonemap_fb, &[], false);
        cl.draw(3, 0);
        cl.end_render_pass();
        cl.end_label();
    }
}

impl RenderStage for PostProcessStage {
    fn name(&self) -> &'static str {
        "post"
    }

    fn run(&mut self, cl: &mut CmdList, resources: &ResourceManagementScope, ctx: &FrameView) {
        let g_framebuffer: Arc<Framebuffer> = resources.get(GBufferStage::RES_FRAMEBUFFER);
        let g_position = g_framebuffer
            .get_image(GBufferStage::POSITION_ATTACHMENT_ID)
            .unwrap();
        let g_depth = g_framebuffer
            .get_image(GBufferStage::DEPTH_ATTACHMENT_ID)
            .unwrap();
        let g_overlay_framebuffer: Arc<Framebuffer> = resources.get(GBufferStage::RES_OVERLAY_FRAMEBUFFER);
        let g_overlay_albedo = g_overlay_framebuffer
            .get_image(GBufferStage::OVERLAY_ALBEDO_ATTACHMENT_ID)
            .unwrap();

        let reflections = self.liquid_reflections_stage(cl, resources, ctx);
        let main_source_image = self.g_buffer_merge_stage(cl, resources, ctx, reflections);

        let main_source_image =
            self.custom_post_processing(cl, resources, ctx, g_position, main_source_image, g_depth);

        let combined_source_image =
            self.combine_main_and_overlay_stage(cl, resources, ctx, &main_source_image, g_overlay_albedo);

        let bloom = self.bloom_stage(cl, resources, ctx, &combined_source_image);

        self.tonemap_stage(cl, resources, ctx, g_overlay_albedo, &main_source_image, &bloom);
    }
}
