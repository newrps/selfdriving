//! 카메라 이미지 → 모델 입력 텐서 전처리.
//!
//! **스테레오 버전 (Early Fusion)**:
//!   좌/우 이미지를 각각 크롭·리사이즈·정규화 후
//!   채널 방향으로 concat → 6×H×W 텐서.
//!
//! NVIDIA PilotNet 스타일 전처리:
//! 1. 하늘 부분 잘라내기 (top crop — 학습에 방해되는 정보 제거)
//! 2. 160×120 리사이즈 (각 카메라)
//! 3. 0.0~1.0 정규화
//! 4. CHW 레이아웃 (candle 기본)
//! 5. 좌+우 채널 연결 → 6채널

use crate::StereoFrame;
use image::{DynamicImage, GenericImageView, RgbImage};

#[derive(Debug, Clone, Copy)]
pub struct Preprocessor {
    pub target_w: u32,
    pub target_h: u32,
    /// 위쪽 몇 %를 잘라낼지 (0.0~1.0). 하늘은 주행 결정에 무관 → 보통 0.4.
    pub crop_top_ratio: f32,
}

impl Default for Preprocessor {
    fn default() -> Self {
        Self {
            target_w: 160,
            target_h: 120,
            crop_top_ratio: 0.4,
        }
    }
}

impl Preprocessor {
    /// 단일 이미지 → 3채널 CHW f32 벡터 [0,1]. (테스트/레거시용)
    pub fn process(&self, img: &DynamicImage) -> Vec<f32> {
        let rgb = self.crop_and_resize(img);
        rgb_to_chw_normalized(&rgb)
    }

    /// 스테레오 페어 → **6채널** CHW f32 벡터. 모델 입력.
    ///
    /// 레이아웃 (C×H×W, row-major):
    /// ```text
    ///   [R_L][G_L][B_L][R_R][G_R][B_R]
    ///     0    1    2    3    4    5
    /// ```
    /// 각 채널은 160×120 = 19200 개 float.
    /// 총 길이 = 6 × 160 × 120 = 115,200.
    pub fn process_stereo(&self, frame: &StereoFrame) -> Vec<f32> {
        let l = self.crop_and_resize(&frame.left);
        let r = self.crop_and_resize(&frame.right);
        stereo_rgb_to_chw_normalized(&l, &r)
    }

    /// 공통 전처리: 하늘 크롭 + 리사이즈
    fn crop_and_resize(&self, img: &DynamicImage) -> RgbImage {
        let (w, h) = img.dimensions();
        let crop_y = (h as f32 * self.crop_top_ratio) as u32;
        let cropped = img.crop_imm(0, crop_y, w, h.saturating_sub(crop_y));
        let resized = cropped.resize_exact(
            self.target_w,
            self.target_h,
            image::imageops::FilterType::Triangle,
        );
        resized.to_rgb8()
    }
}

/// HWC u8 → CHW f32 [0,1] (단일 이미지, 3채널)
fn rgb_to_chw_normalized(img: &RgbImage) -> Vec<f32> {
    let (w, h) = img.dimensions();
    let n = (w * h) as usize;
    let mut out = vec![0.0_f32; n * 3];
    let r_base = 0;
    let g_base = n;
    let b_base = n * 2;
    for (i, p) in img.pixels().enumerate() {
        out[r_base + i] = p[0] as f32 / 255.0;
        out[g_base + i] = p[1] as f32 / 255.0;
        out[b_base + i] = p[2] as f32 / 255.0;
    }
    out
}

/// 좌/우 이미지 → CHW f32 [0,1] (6채널 concat)
fn stereo_rgb_to_chw_normalized(left: &RgbImage, right: &RgbImage) -> Vec<f32> {
    debug_assert_eq!(left.dimensions(), right.dimensions(),
        "좌/우 이미지 크기가 다릅니다");

    let (w, h) = left.dimensions();
    let n = (w * h) as usize;
    let mut out = vec![0.0_f32; n * 6];

    // 채널 레이아웃: [R_L, G_L, B_L, R_R, G_R, B_R]
    let l_r = 0;
    let l_g = n;
    let l_b = n * 2;
    let r_r = n * 3;
    let r_g = n * 4;
    let r_b = n * 5;

    for (i, (pl, pr)) in left.pixels().zip(right.pixels()).enumerate() {
        out[l_r + i] = pl[0] as f32 / 255.0;
        out[l_g + i] = pl[1] as f32 / 255.0;
        out[l_b + i] = pl[2] as f32 / 255.0;
        out[r_r + i] = pr[0] as f32 / 255.0;
        out[r_g + i] = pr[1] as f32 / 255.0;
        out[r_b + i] = pr[2] as f32 / 255.0;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_outputs_correct_size() {
        let img = DynamicImage::ImageRgb8(image::RgbImage::new(640, 480));
        let pp = Preprocessor::default();
        let v = pp.process(&img);
        assert_eq!(v.len(), 160 * 120 * 3);
    }

    #[test]
    fn process_normalizes_to_unit() {
        let mut buf = image::RgbImage::new(160, 120);
        for p in buf.pixels_mut() {
            *p = image::Rgb([255, 128, 0]);
        }
        let img = DynamicImage::ImageRgb8(buf);
        let pp = Preprocessor { crop_top_ratio: 0.0, ..Default::default() };
        let v = pp.process(&img);
        assert!((v[0] - 1.0).abs() < 1e-3);
        assert!((v[160 * 120] - 128.0 / 255.0).abs() < 1e-3);
    }

    #[test]
    fn stereo_outputs_6_channels() {
        let left = DynamicImage::ImageRgb8(image::RgbImage::new(640, 480));
        let right = DynamicImage::ImageRgb8(image::RgbImage::new(640, 480));
        let frame = StereoFrame { left, right };
        let pp = Preprocessor::default();
        let v = pp.process_stereo(&frame);
        // 6 × 160 × 120
        assert_eq!(v.len(), 6 * 160 * 120);
    }

    #[test]
    fn stereo_preserves_left_right_distinction() {
        // 좌=빨강, 우=파랑 — 채널 분리가 제대로 되는지 확인
        let mut lbuf = image::RgbImage::new(160, 120);
        for p in lbuf.pixels_mut() { *p = image::Rgb([255, 0, 0]); }
        let mut rbuf = image::RgbImage::new(160, 120);
        for p in rbuf.pixels_mut() { *p = image::Rgb([0, 0, 255]); }

        let frame = StereoFrame {
            left: DynamicImage::ImageRgb8(lbuf),
            right: DynamicImage::ImageRgb8(rbuf),
        };
        let pp = Preprocessor { crop_top_ratio: 0.0, ..Default::default() };
        let v = pp.process_stereo(&frame);

        let n = 160 * 120;
        // 좌 R채널 첫 픽셀 = 1.0 (빨강)
        assert!((v[0] - 1.0).abs() < 1e-3);
        // 좌 B채널 = 0.0
        assert!(v[n * 2].abs() < 1e-3);
        // 우 R채널 = 0.0
        assert!(v[n * 3].abs() < 1e-3);
        // 우 B채널 = 1.0 (파랑)
        assert!((v[n * 5] - 1.0).abs() < 1e-3);
    }
}
