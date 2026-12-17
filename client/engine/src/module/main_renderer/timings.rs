use std::fmt::{Display, Formatter};

#[derive(Default, Copy, Clone)]
pub struct UpdateTimings {
    pub module_jobs: f64,
    pub transfer_sync: f64,
    pub systems_batch0: f64,
    pub batch0_render_events: f64,
    pub batch0_vertex_meshes: f64,
    pub batch0_hierarchy_propag: f64,
    pub systems_batch1: f64,
    pub batch1_h_cache: f64,
    pub batch1_mesh_upload: f64,
    pub uniform_buffers_update: f64,
    pub total: f64,
}

#[derive(Default, Clone)]
pub struct RenderTimings {
    pub stages: Vec<(String, f64)>,
    pub total: f64,
}

#[derive(Default, Clone)]
pub struct RendererTimings {
    /// CPU wait for the GPU to finish the frame that last used this frame slot.
    pub frame_wait: f64,
    pub acquire: f64,
    pub update: UpdateTimings,
    pub render: RenderTimings,
    pub present: f64,
}

impl Display for RendererTimings {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_fmt(format_args!(
            "fw {:.2} | acq {:.2} | mod {:.2} | xfer {:.2} | b0 {:.2} | b1 {:.2} | ub {:.2} | upd {:.2} || {} | ren {:.2} | pres {:.2}",
            self.frame_wait * 1000.0,
            self.acquire * 1000.0,
            self.update.module_jobs * 1000.0,
            self.update.transfer_sync * 1000.0,
            self.update.systems_batch0 * 1000.0,
            self.update.systems_batch1 * 1000.0,
            self.update.uniform_buffers_update * 1000.0,
            self.update.total * 1000.0,
            self.render
                .stages
                .iter()
                .map(|v| format!("{} {:.2}", v.0, v.1 * 1000.0))
                .collect::<Vec<String>>()
                .join(" | "),
            self.render.total * 1000.0,
            self.present * 1000.0,
        ))
    }
}
