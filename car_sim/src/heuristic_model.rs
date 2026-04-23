//! 학습 없이도 시뮬에서 차량을 굴러가게 하는 **단순 heuristic 드라이버**.
//!
//! v2 (look-ahead) 원리:
//!   - 좌 카메라의 **하반부** 를 near/far 두 y-밴드로 쪼갠다.
//!     - near (y=90..120): 지금 내 바로 앞 지면 — "현재 위치 보정"
//!     - far  (y=60..89) : 10~20m 앞의 도로 — "곧 돌 길"
//!   - 각 밴드에서 차선 픽셀 (흰 edge + 노란 centerline) 수평 centroid 계산.
//!   - 원거리 centroid 가 왼쪽으로 shift 되어 있으면 "앞에서 좌회전" → 미리 조향.
//!   - steer = clamp(0.3*err_near + 0.7*err_far) * gain.
//!
//! 왜 v1 (단일 centroid) 이 실패했나:
//!   좌/우 흰 edge 는 커브 중에도 대칭으로 같이 쏠리기 때문에 둘의 무게중심은
//!   계속 이미지 중앙에 머문다. 결과적으로 "커브를 감지 못함".
//!   look-ahead 방식은 FAR 밴드가 먼저 shift 되므로 커브 예측 가능.
//!
//! 이건 어디까지나 "학습 전 시뮬레이션 sanity check" 용.
//! 실제 FSD 는 `PilotNetStereo` (candle) 모델이 담당.

use anyhow::Result;
use vision::{
    model::{DrivingModel, INPUT_CHANNELS},
    VisionDecision,
};

#[derive(Clone)]
pub struct LaneCenterModel {
    pub target_throttle: f32,       // 0.0 ~ 1.0 (정규화 스로틀)
    pub brightness_threshold: f32,  // 흰 픽셀로 취급할 밝기 (0~1)
    pub steering_gain: f32,         // 이미지 error → steering_normalized 배율
    pub corner_brake: f32,          // 조향 크기당 스로틀 감소율
    pub near_weight: f32,           // 근거리 err 가중치 (즉시 보정)
    pub far_weight: f32,            // 원거리 err 가중치 (커브 예측)
    /// 차선이 프레임 밖으로 나간 짧은 순간에 "돌던 방향으로 계속 돌기" 관성.
    pub last_steer: f32,
    pub last_steer_decay: f32,
    /// 시야 신뢰도(차선 픽셀 수)가 낮을 때 throttle 최저 배율. 기본 0.35 = 신뢰도 0 이면 35%.
    pub confidence_floor: f32,
    /// 충분히 신뢰할 최소 픽셀 수. 이 값 도달 시 confidence = 1.0.
    pub confidence_full_pixels: f32,
    /// near/far err 불일치 시 감속 배율. 0 = 감속 없음, 1 = err 차 1.0 당 100% 감속.
    pub uncertainty_gain: f32,
}

impl Default for LaneCenterModel {
    fn default() -> Self {
        Self {
            target_throttle: 0.70,
            brightness_threshold: 0.75,
            steering_gain: 1.6,
            corner_brake: 0.7,
            near_weight: 0.3,
            far_weight: 0.7,          // 앞을 더 많이 본다 — 커브 예측
            last_steer: 0.0,
            last_steer_decay: 0.85,
            confidence_floor: 0.35,
            confidence_full_pixels: 300.0,
            uncertainty_gain: 0.8,
        }
    }
}

impl DrivingModel for LaneCenterModel {
    fn infer(&mut self, input: &[f32]) -> Result<VisionDecision> {
        // 입력 레이아웃: 6 × H × W, 먼저 좌(RGB), 그 다음 우(RGB).
        const H: usize = 120;
        const W: usize = 160;
        let n = H * W;
        anyhow::ensure!(
            input.len() == INPUT_CHANNELS * n,
            "입력 크기 불일치: {} != 6×120×160={}",
            input.len(),
            INPUT_CHANNELS * n
        );

        let r_l = &input[0..n];
        let g_l = &input[n..2 * n];
        let b_l = &input[2 * n..3 * n];

        let cx = (W as f32) * 0.5;
        let y_far_start = H / 2;        // 60 — horizon 바로 아래
        let y_near_start = (H * 3) / 4; // 90 — 차량 코앞

        let mut sum_u_near = 0.0_f32;
        let mut count_near = 0.0_f32;
        let mut sum_u_far = 0.0_f32;
        let mut count_far = 0.0_f32;

        for y in y_far_start..H {
            for x in 0..W {
                let i = y * W + x;
                let r = r_l[i];
                let g = g_l[i];
                let b = b_l[i];
                let brightness = (r + g + b) / 3.0;
                // 흰 edge: RGB 모두 높음
                let is_white = brightness > self.brightness_threshold && b > 0.6;
                // 노란 centerline: R,G 높고 B 낮음
                let is_yellow = r > 0.70 && g > 0.60 && b < 0.45;
                if is_white || is_yellow {
                    let xf = x as f32;
                    if y >= y_near_start {
                        sum_u_near += xf;
                        count_near += 1.0;
                    } else {
                        sum_u_far += xf;
                        count_far += 1.0;
                    }
                }
            }
        }

        let total = count_near + count_far;
        if total < 5.0 {
            // 차선이 프레임 밖 → 직전 조향 감쇠 유지 (급커브 관성).
            self.last_steer *= self.last_steer_decay;
            return Ok(VisionDecision {
                steering_normalized: self.last_steer.clamp(-1.0, 1.0),
                throttle_normalized: self.target_throttle * 0.3,
                confidence: 0.05,
            });
        }

        // 각 밴드 error — 픽셀 충분할 때만 유효, 부족하면 0 (못 본 것)
        let err_near = if count_near >= 3.0 {
            (sum_u_near / count_near - cx) / cx
        } else {
            0.0
        };
        let err_far = if count_far >= 3.0 {
            (sum_u_far / count_far - cx) / cx
        } else {
            0.0
        };

        // near 만 보이고 far 는 못 보는 경우 → far 를 near 로 fallback
        let (w_near, w_far) = if count_far < 3.0 {
            (1.0, 0.0)
        } else if count_near < 3.0 {
            (0.0, 1.0)
        } else {
            (self.near_weight, self.far_weight)
        };
        let err = w_near * err_near + w_far * err_far;
        let steering = (err * self.steering_gain).clamp(-1.0, 1.0);
        self.last_steer = steering;

        // ── throttle 계산 — 세 가지 감속 요인 조합 ────────────────
        //   1) corner_brake: 조향 크면 감속 (코너 진입)
        //   2) confidence: 차선 픽셀 적으면 (시야 확보 안 되면) 감속 — 판단 시간 확보
        //   3) uncertainty: near 와 far err 가 크게 엇갈리면 (복잡한 커브/교차) 감속
        let confidence = (total / self.confidence_full_pixels.max(1.0)).min(1.0);
        let conf_scale =
            self.confidence_floor + (1.0 - self.confidence_floor) * confidence;

        let disagreement = (err_near - err_far).abs();
        let uncertainty_scale = (1.0 - self.uncertainty_gain * disagreement).max(0.35);

        let throttle = self.target_throttle
            * (1.0 - self.corner_brake * steering.abs())
            * conf_scale
            * uncertainty_scale;

        Ok(VisionDecision {
            steering_normalized: steering,
            throttle_normalized: throttle,
            confidence,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 완전 검정 입력 → 차선 못 봄 → 관성 없으므로 steering=0, 감속.
    #[test]
    fn no_lane_visible_means_slow_straight() {
        let mut m = LaneCenterModel::default();
        let input = vec![0.0_f32; INPUT_CHANNELS * 120 * 160];
        let d = m.infer(&input).unwrap();
        assert_eq!(d.steering_normalized, 0.0);
        assert!(d.throttle_normalized < m.target_throttle * 0.4);
    }

    /// 이미지 중앙에 수직 흰 띠 → near/far 둘 다 중앙 centroid → steering ≈ 0.
    #[test]
    fn lane_centered_means_no_steering() {
        let mut m = LaneCenterModel::default();
        let mut input = vec![0.0_f32; INPUT_CHANNELS * 120 * 160];
        let n = 120 * 160;
        for y in 60..120 {
            for x in [79, 80].iter().copied() {
                let i = y * 160 + x;
                input[i] = 1.0;
                input[n + i] = 1.0;
                input[2 * n + i] = 1.0;
            }
        }
        let d = m.infer(&input).unwrap();
        assert!(
            d.steering_normalized.abs() < 0.02,
            "centered lane → zero steer; got {}",
            d.steering_normalized
        );
    }

    /// 흰 띠가 오른쪽(x=130) → near/far 둘 다 오른쪽 centroid → steer right.
    #[test]
    fn lane_to_the_right_means_steer_right() {
        let mut m = LaneCenterModel::default();
        let mut input = vec![0.0_f32; INPUT_CHANNELS * 120 * 160];
        let n = 120 * 160;
        for y in 60..120 {
            let i = y * 160 + 130;
            input[i] = 1.0;
            input[n + i] = 1.0;
            input[2 * n + i] = 1.0;
        }
        let d = m.infer(&input).unwrap();
        assert!(d.steering_normalized > 0.3);
    }

    /// **핵심 회귀 테스트**: near 는 중앙(현재 온 도로 중심) 이지만 far 만 왼쪽
    /// (앞 길이 좌회전) → look-ahead 로 "좌회전" 조향이 나와야 한다.
    #[test]
    fn curve_ahead_triggers_lookahead_steering() {
        let mut m = LaneCenterModel::default();
        let mut input = vec![0.0_f32; INPUT_CHANNELS * 120 * 160];
        let n = 120 * 160;
        // near 밴드 (y=90..120): 중앙(x=79,80) 수직 흰 띠
        for y in 90..120 {
            for x in [79, 80].iter().copied() {
                let i = y * 160 + x;
                input[i] = 1.0;
                input[n + i] = 1.0;
                input[2 * n + i] = 1.0;
            }
        }
        // far 밴드 (y=60..89): 왼쪽(x=40) — 앞 길이 왼쪽으로 꺾임
        for y in 60..89 {
            let i = y * 160 + 40;
            input[i] = 1.0;
            input[n + i] = 1.0;
            input[2 * n + i] = 1.0;
        }
        let d = m.infer(&input).unwrap();
        // err_near ≈ 0, err_far ≈ (40-80)/80 = -0.5
        // err = 0.3*0 + 0.7*-0.5 = -0.35. steering = -0.35*1.6 = -0.56 (좌회전)
        assert!(
            d.steering_normalized < -0.2,
            "look-ahead 왼쪽 커브 → 좌회전 조향 (음수) 나와야; got {}",
            d.steering_normalized
        );
    }

    /// 차선 없는 프레임이 연속 → last_steer 가 점점 0 으로 감쇠.
    #[test]
    fn last_steer_decays_when_lane_lost() {
        let mut m = LaneCenterModel::default();
        let mut input = vec![0.0_f32; INPUT_CHANNELS * 120 * 160];
        let n = 120 * 160;
        // 첫 프레임: 오른쪽 차선 → steer right (+)
        for y in 60..120 {
            let i = y * 160 + 130;
            input[i] = 1.0;
            input[n + i] = 1.0;
            input[2 * n + i] = 1.0;
        }
        let d1 = m.infer(&input).unwrap();
        assert!(d1.steering_normalized > 0.3);
        let initial = d1.steering_normalized;

        // 이후 프레임들: 검정 (차선 못 봄) — last_steer 감쇠해야 함
        let black = vec![0.0_f32; INPUT_CHANNELS * 120 * 160];
        let d2 = m.infer(&black).unwrap();
        assert!(d2.steering_normalized > 0.0);         // 아직 오른쪽
        assert!(d2.steering_normalized < initial);      // 하지만 감쇠
        let d3 = m.infer(&black).unwrap();
        assert!(d3.steering_normalized < d2.steering_normalized); // 계속 감쇠
    }
}
