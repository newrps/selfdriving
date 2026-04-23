//! 비전 파이프라인: 스테레오 카메라 캡처 → 전처리 → CNN 추론 → 주행 명령.
//!
//! End-to-End 모델 입력: 160×120 **스테레오** RGB 이미지 (6채널)
//!   - CSI0 (좌 카메라) + CSI1 (우 카메라) 를 채널 방향으로 concat
//!   - 좌/우 시차(disparity)로부터 깊이 정보를 학습 (Early Fusion)
//! 출력: (steering: f32, throttle: f32) — NVIDIA PilotNet 스테레오 버전
//!
//! 하드웨어: Jetson Orin Nano Dev Kit의 CSI0/CSI1 슬롯에
//!           Arducam IMX219 B0180 (120° 광각) 2대 연결,
//!           3D 프린팅 스테레오 마스트에 120mm 베이스라인으로 장착.

use anyhow::Result;
use common::DriveCommand;
use serde::{Deserialize, Serialize};

pub mod camera;
pub mod model;
pub mod preprocess;

/// 비전 파이프라인 설정 — 스테레오 버전
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionConfig {
    /// 좌 카메라 V4L 장치 경로 (Jetson CSI0 → 보통 /dev/video0)
    pub left_device: String,
    /// 우 카메라 V4L 장치 경로 (Jetson CSI1 → 보통 /dev/video1)
    pub right_device: String,
    /// 입력 이미지 가로 (픽셀) — 각 카메라
    pub input_width: u32,
    /// 입력 이미지 세로 (픽셀) — 각 카메라
    pub input_height: u32,
    /// 스테레오 베이스라인 (mm) — 두 카메라 간 수평 거리.
    /// 3D 마스트에 하드코딩된 값과 일치해야 함 (generate_stl.py STEREO_BASELINE_MM).
    pub baseline_mm: f32,
    /// 학습된 모델 가중치 파일 경로 (safetensors)
    pub model_path: String,
    /// 안전 상한 — 스로틀이 아무리 세게 나와도 이 이상은 안 나감
    pub max_throttle_percent: i8,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            left_device: "/dev/video0".into(),
            right_device: "/dev/video1".into(),
            input_width: 160,
            input_height: 120,
            baseline_mm: 120.0,
            model_path: "models/pilotnet_stereo.safetensors".into(),
            max_throttle_percent: 50,
        }
    }
}

/// 한 시점에 캡처된 좌/우 이미지 쌍
#[derive(Debug, Clone)]
pub struct StereoFrame {
    pub left: image::DynamicImage,
    pub right: image::DynamicImage,
}

/// 비전 결과
#[derive(Debug, Clone, Copy)]
pub struct VisionDecision {
    pub steering_normalized: f32,  // -1.0 ~ +1.0
    pub throttle_normalized: f32,  // -1.0 ~ +1.0
    pub confidence: f32,           // 0.0 ~ 1.0
}

impl VisionDecision {
    /// VisionDecision → DriveCommand 변환
    pub fn to_command(&self, max_throttle: i8) -> DriveCommand {
        let throttle = (self.throttle_normalized * max_throttle as f32) as i8;
        let steering = (self.steering_normalized * 100.0) as i8;
        DriveCommand {
            throttle,
            steering,
            mode: None,
            emergency: false,
        }
        .clamp()
    }
}

/// 비전 파이프라인 — 한 프레임 처리
pub trait VisionPipeline {
    fn step(&mut self) -> Result<VisionDecision>;
}

/// 스테레오 깊이 계산 헬퍼 (참고용)
///
/// `depth = baseline × focal_length / disparity`
///
/// * `baseline_mm`   : 두 카메라 간 거리 (mm)
/// * `focal_length_px`: 카메라 초점거리 (픽셀 단위)
/// * `disparity_px`  : 좌/우 이미지에서 같은 물체의 픽셀 위치 차
///
/// 반환: 물체까지 거리 (mm). disparity 가 0 이면 `f32::INFINITY`.
pub fn stereo_depth_mm(baseline_mm: f32, focal_length_px: f32, disparity_px: f32) -> f32 {
    if disparity_px.abs() < 1e-6 {
        f32::INFINITY
    } else {
        baseline_mm * focal_length_px / disparity_px
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decision_to_command() {
        let d = VisionDecision {
            steering_normalized: 0.5,
            throttle_normalized: 0.8,
            confidence: 0.9,
        };
        let cmd = d.to_command(50);
        assert_eq!(cmd.throttle, 40);  // 0.8 * 50 = 40
        assert_eq!(cmd.steering, 50);  // 0.5 * 100 = 50
    }

    #[test]
    fn decision_clamps_overshoot() {
        let d = VisionDecision {
            steering_normalized: 1.5,  // overshoot
            throttle_normalized: 1.2,
            confidence: 1.0,
        };
        let cmd = d.to_command(100);
        assert_eq!(cmd.throttle, 100);
        assert_eq!(cmd.steering, 100);
    }

    #[test]
    fn stereo_depth_formula() {
        // baseline 120mm, focal 2.75mm @ ~pixel size 1.12µm for IMX219 → ~2455 px
        // disparity 10px → depth = 120 × 2455 / 10 = 29460 mm ≈ 29m
        let d = stereo_depth_mm(120.0, 2455.0, 10.0);
        assert!((d - 29460.0).abs() < 1.0);
        // disparity 이 커질수록 가까움
        let d2 = stereo_depth_mm(120.0, 2455.0, 100.0);
        assert!((d2 - 2946.0).abs() < 1.0);
    }

    #[test]
    fn stereo_depth_zero_disparity() {
        // disparity 0 = 무한대 (수렴점)
        let d = stereo_depth_mm(120.0, 2455.0, 0.0);
        assert!(d.is_infinite());
    }
}
