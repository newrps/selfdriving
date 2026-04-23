//! End-to-End 자율주행 CNN — NVIDIA PilotNet **스테레오** 버전.
//!
//! 입력:  **6**×120×160 (좌+우 RGB concat, Early Fusion)
//! 출력: (steering, throttle) ∈ [-1, +1]²
//!
//! 구조 (원본 PilotNet 와 동일하되 첫 Conv 만 입력 채널 6):
//!   Conv 24×5×5 stride 2  (in=6)  → ReLU
//!   Conv 36×5×5 stride 2  (in=24) → ReLU
//!   Conv 48×5×5 stride 2  (in=36) → ReLU
//!   Conv 64×3×3           (in=48) → ReLU
//!   Conv 64×3×3           (in=64) → ReLU
//!   Flatten → FC 100 → FC 50 → FC 10 → FC 2 (tanh)
//!
//! Early Fusion 을 선택한 이유:
//!   - 파라미터 수가 Siamese 대비 훨씬 적다 (첫 Conv 만 ~1.8K 파라미터 증가)
//!   - 좌/우 correspondence 를 네트워크가 스스로 학습
//!   - Jetson Orin Nano 의 VRAM 8GB 에 여유 있음
//!   - 추론 지연이 한 번의 forward pass 로 끝남 (Siamese 는 2번)

use crate::VisionDecision;
use anyhow::Result;

/// 입력 채널 수 (좌RGB + 우RGB = 6)
pub const INPUT_CHANNELS: usize = 6;

/// 추론 인터페이스 — 실제 candle 백엔드와 시뮬레이션 더미 둘 다 구현
pub trait DrivingModel {
    /// CHW 정규화된 f32 입력을 받아 결정 반환.
    /// 스테레오 입력은 길이 = 6 × 120 × 160 = 115,200.
    fn infer(&mut self, input: &[f32]) -> Result<VisionDecision>;
}

/// 시뮬레이션용 더미 — 스테레오 입력의 좌/우 밝기 차이로 단순 결정
pub struct DummyModel;

impl DrivingModel for DummyModel {
    fn infer(&mut self, input: &[f32]) -> Result<VisionDecision> {
        // 6채널 입력 가정: 앞 절반 = 좌 카메라, 뒤 절반 = 우 카메라
        let half = input.len() / 2;
        let left_avg: f32 = input[..half].iter().sum::<f32>() / half as f32;
        let right_avg: f32 = input[half..].iter().sum::<f32>() / half as f32;

        // 전체 평균 밝기로 스로틀 조절 (어두우면 감속)
        let mean = (left_avg + right_avg) * 0.5;
        let throttle = (mean - 0.3).clamp(0.0, 1.0);

        // 좌 카메라의 좌/우 절반 밝기 차이로 조향
        let quarter = half / 2;
        let left_of_left: f32 =
            input[..quarter].iter().sum::<f32>() / quarter as f32;
        let right_of_left: f32 =
            input[quarter..half].iter().sum::<f32>() / quarter as f32;
        let steering = (right_of_left - left_of_left).clamp(-1.0, 1.0);

        Ok(VisionDecision {
            steering_normalized: steering,
            throttle_normalized: throttle,
            confidence: 0.5,
        })
    }
}

// ============================================================
// Candle 백엔드 (feature = "ml" 활성화 시)
// ============================================================
#[cfg(feature = "ml")]
pub mod candle_impl {
    use super::*;
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{conv2d, linear, Conv2dConfig, Module, VarBuilder, VarMap};

    pub struct PilotNetStereo {
        c1: candle_nn::Conv2d,
        c2: candle_nn::Conv2d,
        c3: candle_nn::Conv2d,
        c4: candle_nn::Conv2d,
        c5: candle_nn::Conv2d,
        fc1: candle_nn::Linear,
        fc2: candle_nn::Linear,
        fc3: candle_nn::Linear,
        fc_out: candle_nn::Linear,
        device: Device,
    }

    impl PilotNetStereo {
        pub fn new_random(device: Device) -> Result<Self> {
            let varmap = VarMap::new();
            let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);

            let conv_cfg_s2 = Conv2dConfig { stride: 2, ..Default::default() };

            // ⭐ 첫 Conv: in_channels = 6 (스테레오)
            let c1 = conv2d(super::INPUT_CHANNELS, 24, 5, conv_cfg_s2, vb.pp("c1"))?;
            let c2 = conv2d(24, 36, 5, conv_cfg_s2, vb.pp("c2"))?;
            let c3 = conv2d(36, 48, 5, conv_cfg_s2, vb.pp("c3"))?;
            let c4 = conv2d(48, 64, 3, Default::default(), vb.pp("c4"))?;
            let c5 = conv2d(64, 64, 3, Default::default(), vb.pp("c5"))?;
            // 입력 120×160 → c1: 58×78 → c2: 27×37 → c3: 12×17 → c4: 10×15 → c5: 8×13
            // flatten = 64 × 8 × 13 = 6656
            let fc1 = linear(64 * 8 * 13, 100, vb.pp("fc1"))?;
            let fc2 = linear(100, 50, vb.pp("fc2"))?;
            let fc3 = linear(50, 10, vb.pp("fc3"))?;
            let fc_out = linear(10, 2, vb.pp("fc_out"))?;

            Ok(Self { c1, c2, c3, c4, c5, fc1, fc2, fc3, fc_out, device })
        }

        pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
            let x = self.c1.forward(x)?.relu()?;
            let x = self.c2.forward(&x)?.relu()?;
            let x = self.c3.forward(&x)?.relu()?;
            let x = self.c4.forward(&x)?.relu()?;
            let x = self.c5.forward(&x)?.relu()?;
            let (b, c, h, w) = x.dims4()?;
            let x = x.reshape((b, c * h * w))?;
            let x = self.fc1.forward(&x)?.relu()?;
            let x = self.fc2.forward(&x)?.relu()?;
            let x = self.fc3.forward(&x)?.relu()?;
            let x = self.fc_out.forward(&x)?.tanh()?;
            Ok(x)
        }
    }

    impl DrivingModel for PilotNetStereo {
        fn infer(&mut self, input: &[f32]) -> Result<VisionDecision> {
            // (1, 6, 120, 160) — 배치 1개, 스테레오 6채널
            let t = Tensor::from_slice(
                input,
                (1, super::INPUT_CHANNELS, 120, 160),
                &self.device,
            )?;
            let out = self.forward(&t)?;
            let v: Vec<f32> = out.flatten_all()?.to_vec1()?;
            Ok(VisionDecision {
                steering_normalized: v[0],
                throttle_normalized: v[1],
                confidence: 1.0,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dummy_model_handles_stereo_input() {
        let mut m = DummyModel;
        // 6채널 × 120 × 160
        let input = vec![0.5_f32; INPUT_CHANNELS * 120 * 160];
        let d = m.infer(&input).unwrap();
        // 균일 입력 → 조향 ~0
        assert!(d.steering_normalized.abs() < 0.01);
        // 밝기 0.5 → 스로틀 > 0
        assert!(d.throttle_normalized > 0.0);
    }

    #[test]
    fn input_channels_is_six() {
        assert_eq!(INPUT_CHANNELS, 6);
    }
}
