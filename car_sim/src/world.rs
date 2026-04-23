//! 시뮬 월드: 트랙(폴리라인) + 차량 자세 + 자전거 키네마틱 모델.
//!
//! 좌표계 (월드 상 2D):
//!   - x 축 = 동쪽 (오른쪽)
//!   - y 축 = 북쪽 (위쪽)
//!   - heading = 라디안, 0 = +x 방향, π/2 = +y 방향 (반시계 양수)
//!   - 차량 프레임: 전방 = 차량 heading 방향, 왼쪽 = heading + π/2 방향
//!
//! **원형 트랙도 이제 폴리라인(many-waypoint 원 근사)** 으로 표현됩니다.
//! `scenarios/circle.json` / `scenarios/seoul_jindo.json` 등 참고.

use std::f32::consts::TAU;

pub use crate::polyline_track::PolylineTrack;

/// 트랙 — 폴리라인만 지원. 원형은 `scenarios/circle.json` 로 표현.
pub type Track = PolylineTrack;

/// 차량 자세(pose) + 동역학 상태.
#[derive(Debug, Clone, Copy)]
pub struct CarPose {
    pub x: f32,         // m (월드 x)
    pub y: f32,         // m (월드 y)
    pub heading: f32,   // rad
    pub speed: f32,     // m/s (전방 +, 후진 -)
    pub wheelbase: f32, // m — 1/10 스케일 RC카 ≈ 0.25
}

impl Default for CarPose {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            heading: 0.0,
            speed: 0.0,
            wheelbase: 0.25,
        }
    }
}

impl CarPose {
    /// 키네마틱 자전거 모델 한 스텝.
    ///
    /// - `throttle_percent`: -100 ~ +100 (명령 스로틀)
    /// - `steering_deg`:     -45 ~ +45  (DriveCommand 관례: **음수 = 좌회전**)
    /// - `dt`:               초
    pub fn step(&mut self, throttle_percent: f32, steering_deg: f32, dt: f32) {
        const MAX_SPEED_MPS: f32 = 3.0;
        const ACCEL_TAU: f32 = 0.25;
        const MAX_STEERING_DEG: f32 = 25.0;

        // 종방향 1차 지연
        let target = (throttle_percent / 100.0) * MAX_SPEED_MPS;
        let alpha = (dt / ACCEL_TAU).min(1.0);
        self.speed += (target - self.speed) * alpha;

        // 명령(음수=좌) → 물리(양수 δ=좌, 반시계). 부호 뒤집음.
        let delta = (-steering_deg)
            .clamp(-MAX_STEERING_DEG, MAX_STEERING_DEG)
            .to_radians();

        // 자전거 키네마틱
        self.x += self.speed * self.heading.cos() * dt;
        self.y += self.speed * self.heading.sin() * dt;
        if self.wheelbase.abs() > 1e-6 {
            self.heading += self.speed / self.wheelbase * delta.tan() * dt;
        }

        // heading 을 -π..π 로 정규화
        while self.heading > std::f32::consts::PI {
            self.heading -= TAU;
        }
        while self.heading < -std::f32::consts::PI {
            self.heading += TAU;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bicycle_straight_forward() {
        let mut p = CarPose {
            x: 0.0,
            y: 0.0,
            heading: 0.0,
            speed: 0.0,
            wheelbase: 0.25,
        };
        for _ in 0..300 {
            p.step(100.0, 0.0, 1.0 / 30.0);
        }
        assert!(p.speed > 2.9 && p.speed < 3.1);
        assert!(p.x > 20.0);
        assert!(p.y.abs() < 0.01);
    }

    #[test]
    fn bicycle_turn_left() {
        let mut p = CarPose {
            x: 0.0,
            y: 0.0,
            heading: 0.0,
            speed: 1.0,
            wheelbase: 0.25,
        };
        for _ in 0..30 {
            p.step(30.0, -25.0, 1.0 / 30.0);
        }
        assert!(p.heading > 0.5, "좌회전 명령 → heading +");
    }

    #[test]
    fn bicycle_turn_right() {
        let mut p = CarPose {
            x: 0.0,
            y: 0.0,
            heading: 0.0,
            speed: 1.0,
            wheelbase: 0.25,
        };
        for _ in 0..30 {
            p.step(30.0, 25.0, 1.0 / 30.0);
        }
        assert!(p.heading < -0.5, "우회전 명령 → heading -");
    }
}
