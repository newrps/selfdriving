//! 카메라 캡처 — Linux V4L2 (Pi/Jetson 둘 다 지원).
//!
//! camera feature 활성화 시 실제 카메라, 아니면 시뮬레이터.
//!
//! 두 가지 인터페이스 제공:
//!   - `Camera`        : 단일 카메라 (테스트/데이터 재생용)
//!   - `StereoCamera`  : 좌/우 동시 캡처 (FSD 메인 파이프라인)

use crate::StereoFrame;
use anyhow::Result;
use image::DynamicImage;

// ============================================================
// 단일 카메라 — 기존 인터페이스 유지 (테스트용)
// ============================================================
pub trait Camera {
    fn capture(&mut self) -> Result<DynamicImage>;
}

/// 시뮬레이션 단일 카메라 — 정해진 이미지 시퀀스 반복 (학습용 데이터셋 재생)
pub struct SimCamera {
    frames: Vec<DynamicImage>,
    idx: usize,
}

impl SimCamera {
    pub fn from_dir(dir: &str) -> Result<Self> {
        let mut frames = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                if matches!(ext.to_lowercase().as_str(), "jpg" | "jpeg" | "png") {
                    frames.push(image::open(&path)?);
                }
            }
        }
        anyhow::ensure!(!frames.is_empty(), "프레임 없음: {}", dir);
        Ok(Self { frames, idx: 0 })
    }

    pub fn from_color(width: u32, height: u32, r: u8, g: u8, b: u8) -> Self {
        let buf = image::ImageBuffer::from_fn(width, height, |_, _| image::Rgb([r, g, b]));
        Self {
            frames: vec![DynamicImage::ImageRgb8(buf)],
            idx: 0,
        }
    }
}

impl Camera for SimCamera {
    fn capture(&mut self) -> Result<DynamicImage> {
        let img = self.frames[self.idx % self.frames.len()].clone();
        self.idx += 1;
        Ok(img)
    }
}

// ============================================================
// 스테레오 카메라 — FSD 메인 인터페이스
// ============================================================

/// 좌/우 카메라 동시 캡처.
///
/// ⚠️ 좌/우 프레임은 **같은 시점**에 찍혀야 정확한 스테레오 매칭이 된다.
/// CSI 카메라는 하드웨어 V-Sync 이 가능하지만, 없으면 순차 캡처로 ~1~2ms 차이가
/// 생긴다 (RC 30fps 에선 무시 가능).
pub trait StereoCamera {
    fn capture_pair(&mut self) -> Result<StereoFrame>;
}

/// 두 단일 카메라를 합쳐 스테레오로 쓰는 어댑터.
/// 시뮬레이션이나 USB 카메라 2대를 묶을 때 사용.
pub struct PairedCamera<L: Camera, R: Camera> {
    pub left: L,
    pub right: R,
}

impl<L: Camera, R: Camera> PairedCamera<L, R> {
    pub fn new(left: L, right: R) -> Self {
        Self { left, right }
    }
}

impl<L: Camera, R: Camera> StereoCamera for PairedCamera<L, R> {
    fn capture_pair(&mut self) -> Result<StereoFrame> {
        let left = self.left.capture()?;
        let right = self.right.capture()?;
        Ok(StereoFrame { left, right })
    }
}

/// 시뮬레이션 스테레오 — 동일 이미지를 좌우에 복사 (개발/테스트용).
pub struct SimStereoCamera {
    inner: SimCamera,
}

impl SimStereoCamera {
    pub fn from_color(width: u32, height: u32, r: u8, g: u8, b: u8) -> Self {
        Self {
            inner: SimCamera::from_color(width, height, r, g, b),
        }
    }

    /// 디렉터리에서 이미지를 순차 재생하며 좌/우에 동일 이미지 공급.
    /// 실제 스테레오 데이터셋이 필요하면 `PairedCamera::new(SimCamera::from_dir("L"), ...)` 사용.
    pub fn from_dir(dir: &str) -> Result<Self> {
        Ok(Self {
            inner: SimCamera::from_dir(dir)?,
        })
    }
}

impl StereoCamera for SimStereoCamera {
    fn capture_pair(&mut self) -> Result<StereoFrame> {
        let left = self.inner.capture()?;
        let right = left.clone();
        Ok(StereoFrame { left, right })
    }
}

// ===== V4L2 실제 카메라 =====
#[cfg(all(feature = "camera", target_os = "linux"))]
pub mod v4l_cam {
    use super::*;
    use v4l::buffer::Type;
    use v4l::io::traits::CaptureStream;
    use v4l::prelude::*;
    use v4l::video::Capture;

    pub struct V4lCamera {
        #[allow(dead_code)]
        device: Device,
        stream: MmapStream<'static>,
        width: u32,
        height: u32,
    }

    impl V4lCamera {
        pub fn open(device_path: &str, width: u32, height: u32) -> Result<Self> {
            let device = Device::with_path(device_path)?;
            let mut fmt = device.format()?;
            fmt.width = width;
            fmt.height = height;
            fmt.fourcc = v4l::FourCC::new(b"MJPG"); // MJPEG 권장 (대역폭↓)
            device.set_format(&fmt)?;

            let stream = MmapStream::with_buffers(&device, Type::VideoCapture, 4)?;
            let stream: MmapStream<'static> = unsafe { std::mem::transmute(stream) };

            Ok(Self { device, stream, width, height })
        }
    }

    impl Camera for V4lCamera {
        fn capture(&mut self) -> Result<DynamicImage> {
            let (buf, _meta) = self.stream.next()?;
            let img = image::load_from_memory(buf)?;
            Ok(img.resize_exact(self.width, self.height, image::imageops::FilterType::Triangle))
        }
    }

    /// V4L 스테레오 카메라 — 좌/우 동시 오픈.
    /// Jetson Orin Nano 의 CSI0 (`/dev/video0`) + CSI1 (`/dev/video1`) 에 대응.
    ///
    /// 예:
    /// ```no_run
    /// use vision::camera::v4l_cam::V4lStereoCamera;
    /// use vision::camera::StereoCamera;
    /// let mut cam = V4lStereoCamera::open("/dev/video0", "/dev/video1", 160, 120).unwrap();
    /// let frame = cam.capture_pair().unwrap();
    /// ```
    pub struct V4lStereoCamera {
        left: V4lCamera,
        right: V4lCamera,
    }

    impl V4lStereoCamera {
        pub fn open(
            left_path: &str,
            right_path: &str,
            width: u32,
            height: u32,
        ) -> Result<Self> {
            let left = V4lCamera::open(left_path, width, height)?;
            let right = V4lCamera::open(right_path, width, height)?;
            Ok(Self { left, right })
        }
    }

    impl StereoCamera for V4lStereoCamera {
        fn capture_pair(&mut self) -> Result<StereoFrame> {
            // V4L 블로킹 → 좌/우 순차 캡처. 30fps 면 ~2ms 차이로 충분.
            let left = self.left.capture()?;
            let right = self.right.capture()?;
            Ok(StereoFrame { left, right })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sim_stereo_produces_pair() {
        let mut cam = SimStereoCamera::from_color(160, 120, 100, 150, 200);
        let frame = cam.capture_pair().unwrap();
        assert_eq!(frame.left.width(), 160);
        assert_eq!(frame.right.width(), 160);
        assert_eq!(frame.left.height(), 120);
        assert_eq!(frame.right.height(), 120);
    }

    #[test]
    fn paired_camera_returns_different_images() {
        let l = SimCamera::from_color(160, 120, 255, 0, 0);
        let r = SimCamera::from_color(160, 120, 0, 0, 255);
        let mut cam = PairedCamera::new(l, r);
        let frame = cam.capture_pair().unwrap();
        let lpx = frame.left.to_rgb8().get_pixel(0, 0).0;
        let rpx = frame.right.to_rgb8().get_pixel(0, 0).0;
        assert_eq!(lpx, [255, 0, 0]);
        assert_eq!(rpx, [0, 0, 255]);
    }
}
