pub mod vec2;

/// Window System Integration
use crate::utils::wsi::vec2::{WSIVec2, WSizingInfo};
use winit::window::Window;

pub type WSIPosition<T> = WSIVec2<T>;
pub type WSISize<T> = WSIVec2<T>;

pub fn find_best_video_mode(monitor: &winit::monitor::MonitorHandle) -> winit::monitor::VideoModeHandle {
    let curr_refresh_rate = monitor.refresh_rate_millihertz().unwrap();

    monitor
        .video_modes()
        .max_by(|a, b| {
            let a_width = a.size().width;
            let b_width = b.size().width;
            let a_fps_diff = a.refresh_rate_millihertz().abs_diff(curr_refresh_rate);
            let b_fsp_diff = b.refresh_rate_millihertz().abs_diff(curr_refresh_rate);

            a_width.cmp(&b_width).then(a_fps_diff.cmp(&b_fsp_diff).reverse())
        })
        .unwrap()
}

pub fn real_window_size(window: &Window) -> WSISize<u32> {
    let inner = window.inner_size();
    let sizing_info = WSizingInfo::get(window);
    WSISize::<u32>::from_raw((inner.width, inner.height), &sizing_info)
}
