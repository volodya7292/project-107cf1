//! The path of the sun over the day.

use common::glm::Vec3;
use std::f64::consts::TAU;

/// Tilt of the sun's path from the zenith towards +Z: the noon sun stands at 90° minus this,
/// so shadows never vanish under the blocks and south faces get sun all day.
const PATH_TILT: f64 = 0.6;

/// Days per second of real time while the time is fast-forwarded: a day in 20 seconds.
pub const FAST_FORWARD_DAYS_PER_SECOND: f64 = 0.05;

/// Direction towards the sun at `day_time` (see `OverworldState::day_time`). It rises in +X at 0.25,
/// is highest at noon (0.5) and sets in -X at 0.75.
pub fn sun_direction(day_time: f64) -> Vec3 {
    let angle = (day_time - 0.25) * TAU;
    let (height, east) = angle.sin_cos();
    Vec3::new(
        east as f32,
        (height * PATH_TILT.cos()) as f32,
        (height * PATH_TILT.sin()) as f32,
    )
}

/// The axis the sun turns around: perpendicular to its path.
pub fn sun_path_axis() -> Vec3 {
    Vec3::new(0.0, -PATH_TILT.sin() as f32, PATH_TILT.cos() as f32)
}

/// `HH:MM` on a 24 hour clock.
pub fn clock_time(day_time: f64) -> String {
    let minutes = (day_time.rem_euclid(1.0) * 24.0 * 60.0).round() as u32 % (24 * 60);
    format!("{:02}:{:02}", minutes / 60, minutes % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sun_rises_culminates_and_sets() {
        let sunrise = sun_direction(0.25);
        let noon = sun_direction(0.5);
        let sunset = sun_direction(0.75);
        let midnight = sun_direction(0.0);
        assert!(sunrise.y.abs() < 1e-6 && sunrise.x > 0.99);
        assert!(sunset.y.abs() < 1e-6 && sunset.x < -0.99);
        assert!(noon.y > 0.8 && noon.z > 0.5);
        assert!(midnight.y < -0.8);
        assert!((noon.norm() - 1.0).abs() < 1e-6);
        assert_eq!(clock_time(0.5), "12:00");
        assert_eq!(clock_time(0.3), "07:12");
    }

    #[test]
    fn sun_turns_around_its_path_axis() {
        let axis = sun_path_axis();
        assert!((axis.norm() - 1.0).abs() < 1e-6);
        for i in 0..24 {
            assert!(sun_direction(i as f64 / 24.0).dot(&axis).abs() < 1e-6);
        }
    }
}
