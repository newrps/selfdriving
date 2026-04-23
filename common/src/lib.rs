//! 모든 크레이트가 공유하는 타입과 트레이트 정의.
//!
//! 이 크레이트는 `no_std` 호환을 목표로 하므로 표준 라이브러리에 의존하는
//! 기능은 최소화합니다 (ESP32에서 가능한 부분 재사용 위해).

#![cfg_attr(not(feature = "std"), no_std)]
#![allow(clippy::too_many_arguments)]

#[cfg(feature = "std")]
extern crate std;

use serde::{Deserialize, Serialize};
use thiserror::Error;

// ============================================================
// 에러 타입
// ============================================================
#[derive(Debug, Error, Clone)]
pub enum CarError {
    #[error("배터리 부족: {0:.1}V")]
    BatteryLow(f32),
    #[error("배터리 과전압: {0:.1}V")]
    BatteryHigh(f32),
    #[error("센서 오류: {sensor} - {reason}")]
    SensorFailure { sensor: &'static str, reason: heapless::String<64> },
    #[error("모터 과열: {0:.0}°C")]
    MotorOverheat(f32),
    #[error("통신 타임아웃: {0}")]
    CommTimeout(&'static str),
    #[error("비상 정지 활성화")]
    EmergencyStop,
}

// ============================================================
// 주행 모드
// ============================================================
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DriveMode {
    /// 시동 끔
    Off,
    /// WiFi 웹 UI 또는 게임패드로 직접 조종
    Manual,
    /// 차선 추종 (단순 비전)
    LaneFollow,
    /// End-to-End CNN 자율주행 (FSD 흉내)
    FullAutonomy,
    /// 비상 정지
    Emergency,
}

impl Default for DriveMode {
    fn default() -> Self {
        Self::Off
    }
}

// ============================================================
// 자동차 명령 (web_control → car_brain → esp32_firmware)
// ============================================================
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default)]
pub struct DriveCommand {
    /// -100 ~ +100 (% 스로틀, 음수=후진)
    pub throttle: i8,
    /// -100 ~ +100 (% 조향, 음수=좌)
    pub steering: i8,
    /// 모드 변경 요청
    pub mode: Option<DriveMode>,
    /// true면 즉시 비상 정지
    pub emergency: bool,
}

impl DriveCommand {
    pub const STOP: Self = Self {
        throttle: 0,
        steering: 0,
        mode: None,
        emergency: false,
    };

    pub fn clamp(mut self) -> Self {
        self.throttle = self.throttle.clamp(-100, 100);
        self.steering = self.steering.clamp(-100, 100);
        self
    }
}

// ============================================================
// 자동차 상태 (car_brain → web_control 텔레메트리)
// ============================================================
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CarState {
    pub speed_kmh: f32,
    pub steering_deg: f32,
    pub battery_voltage: f32,
    pub motor_temp_c: f32,
    pub mode: DriveMode,
    pub emergency_count: u32,
    /// 누적 주행 거리 (cm)
    pub odometer_cm: u32,
    /// 마지막 명령 수신 후 경과 ms
    pub last_command_ms: u32,
}

impl Default for CarState {
    fn default() -> Self {
        Self {
            speed_kmh: 0.0,
            steering_deg: 0.0,
            battery_voltage: 12.0,
            motor_temp_c: 25.0,
            mode: DriveMode::Off,
            emergency_count: 0,
            odometer_cm: 0,
            last_command_ms: 0,
        }
    }
}

impl CarState {
    pub fn check_safety(&self) -> Result<(), CarError> {
        if self.battery_voltage < 10.5 {
            return Err(CarError::BatteryLow(self.battery_voltage));
        }
        if self.battery_voltage > 13.5 {
            return Err(CarError::BatteryHigh(self.battery_voltage));
        }
        if self.motor_temp_c > 80.0 {
            return Err(CarError::MotorOverheat(self.motor_temp_c));
        }
        if self.last_command_ms > 1000 {
            return Err(CarError::CommTimeout("WiFi 1초 이상 무응답"));
        }
        Ok(())
    }
}

// ============================================================
// 센서 트레이트 (no_std에서도 사용 가능)
// ============================================================
pub trait DistanceSensor {
    fn name(&self) -> &'static str;
    fn read_cm(&mut self) -> Result<f32, CarError>;
}

pub trait ImuSensor {
    fn read_orientation(&mut self) -> Result<Orientation, CarError>;
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Orientation {
    pub roll_deg: f32,
    pub pitch_deg: f32,
    pub yaw_deg: f32,
}

// ============================================================
// PWM 변환 헬퍼 (서보·ESC 공통)
// ============================================================
/// -100~+100 입력을 표준 RC PWM 펄스폭(us)로 변환.
/// 1500us = 중립, 1000us = 풀 역방향, 2000us = 풀 정방향.
pub fn percent_to_pulse_us(percent: i8) -> u16 {
    let p = percent.clamp(-100, 100) as f32;
    (1500.0 + p * 5.0) as u16
}

/// 조향 각도(deg, -45 ~ +45)를 PWM us로 변환.
pub fn steering_deg_to_pulse_us(deg: f32) -> u16 {
    let clamped = deg.clamp(-45.0, 45.0);
    (1500.0 + clamped * (500.0 / 45.0)) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_pulse() {
        assert_eq!(percent_to_pulse_us(0), 1500);
    }

    #[test]
    fn full_forward() {
        assert_eq!(percent_to_pulse_us(100), 2000);
    }

    #[test]
    fn full_reverse() {
        assert_eq!(percent_to_pulse_us(-100), 1000);
    }

    #[test]
    fn percent_clamps() {
        assert_eq!(percent_to_pulse_us(127), 2000);
        assert_eq!(percent_to_pulse_us(-128), 1000);
    }

    #[test]
    fn steering_neutral() {
        assert_eq!(steering_deg_to_pulse_us(0.0), 1500);
    }

    #[test]
    fn drive_command_clamp() {
        // i8 범위(-128..=127) 안에서 "비즈니스 범위(-100..=100)" 를 벗어난 값.
        let c = DriveCommand { throttle: 120, steering: -128, ..Default::default() };
        let c = c.clamp();
        assert_eq!(c.throttle, 100);
        assert_eq!(c.steering, -100);
    }
}
