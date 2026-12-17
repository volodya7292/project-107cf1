use engine::module::main_renderer::RendererTimings;
use std::fmt::Write;
use std::time::{Duration, Instant};

const INTERVAL: Duration = Duration::from_secs(5);

/// Averages the renderer's CPU timings over a few seconds and prints them (dev config `log_frame_timings`).
pub struct FrameTimingsLog {
    started: Instant,
    frames: u32,
    /// Summed milliseconds per entry, in first-seen order.
    sums: Vec<(String, f64)>,
}

impl FrameTimingsLog {
    pub fn new() -> Self {
        Self {
            started: Instant::now(),
            frames: 0,
            sums: vec![],
        }
    }

    pub fn add(&mut self, frame_time: f64, t: &RendererTimings) {
        self.add_entry("frame", frame_time);
        self.add_entry("frame_wait", t.frame_wait);
        self.add_entry("acquire", t.acquire);
        self.add_entry("update", t.update.total);
        // `exec` is the submit of a batch, including any CPU wait for it; batches are numbered in submit order
        let mut batch = 0;
        for (name, time) in &t.render.stages {
            if name == "exec" {
                self.add_entry(&format!("wait batch{batch}"), *time);
                batch += 1;
            } else {
                self.add_entry(&format!("record {name}"), *time);
            }
        }
        self.add_entry("render", t.render.total);
        self.add_entry("present", t.present);
        self.frames += 1;

        if self.started.elapsed() >= INTERVAL {
            self.print();
            *self = Self::new();
        }
    }

    fn add_entry(&mut self, name: &str, seconds: f64) {
        let ms = seconds * 1000.0;
        match self.sums.iter_mut().find(|(n, _)| n == name) {
            Some((_, sum)) => *sum += ms,
            None => self.sums.push((name.to_owned(), ms)),
        }
    }

    fn print(&self) {
        let n = self.frames.max(1) as f64;
        let fps = self.frames as f64 / self.started.elapsed().as_secs_f64();
        let mut line = format!(
            "frame timings (avg ms over {} frames, {fps:.1} FPS):",
            self.frames
        );
        for (name, sum) in &self.sums {
            let _ = write!(line, " {name} {:.2} |", sum / n);
        }
        println!("{}", line.trim_end_matches(" |"));
    }
}
