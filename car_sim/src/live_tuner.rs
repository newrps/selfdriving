//! 라이브 tuner — 차량이 **운전하면서** 자체적으로 LaneCenterModel 파라미터를 조정.
//!
//! 구조: trip N 개(window) 마다 해당 창의 평균 점수 = (주행거리 − 가중사고)를 계산해
//! best 보다 좋으면 채택하고 더 탐색, 나쁘면 best 로 revert. 매 평가마다 하나의 knob
//! (또는 30% 확률로 두 개)을 랜덤 perturb 해서 다음 창 출발.
//!
//! auto_improve 와 같은 점수 가중치를 쓰되, **라이브 주행 루프 안에서** 돌아간다.
//! → 사용자가 대시보드 켜 놓고 구경하는 동안에도 knob 이 slowly drift.

use crate::heuristic_model::LaneCenterModel;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
pub struct LiveKnobs {
    pub steering_gain: f32,
    pub target_throttle: f32,
    pub near_weight: f32,
    pub far_weight: f32,
    pub corner_brake: f32,
    pub last_steer_decay: f32,
}

impl LiveKnobs {
    pub fn from_model(m: &LaneCenterModel) -> Self {
        Self {
            steering_gain: m.steering_gain,
            target_throttle: m.target_throttle,
            near_weight: m.near_weight,
            far_weight: m.far_weight,
            corner_brake: m.corner_brake,
            last_steer_decay: m.last_steer_decay,
        }
    }
    pub fn apply(self, m: &mut LaneCenterModel) {
        m.steering_gain = self.steering_gain;
        m.target_throttle = self.target_throttle;
        m.near_weight = self.near_weight;
        m.far_weight = self.far_weight;
        m.corner_brake = self.corner_brake;
        m.last_steer_decay = self.last_steer_decay;
        // last_steer 는 주행 상태라 초기화하지 않음 (연속성 유지)
    }
    pub fn as_json(&self) -> serde_json::Value {
        serde_json::json!({
            "SIM_STEER_GAIN": self.steering_gain,
            "SIM_TARGET_THROTTLE": self.target_throttle,
            "SIM_NEAR_WEIGHT": self.near_weight,
            "SIM_FAR_WEIGHT": self.far_weight,
            "SIM_CORNER_BRAKE": self.corner_brake,
            "SIM_STEER_DECAY": self.last_steer_decay,
        })
    }
    pub fn summary(&self) -> String {
        format!(
            "gain={:.2} thr={:.2} near={:.2} far={:.2} brake={:.2} decay={:.2}",
            self.steering_gain,
            self.target_throttle,
            self.near_weight,
            self.far_weight,
            self.corner_brake,
            self.last_steer_decay,
        )
    }
}

/// (env 이름, 기본값, 하한, 상한, 기본값 대비 step 비율).
const KNOB_SPEC: &[(&str, f32, f32, f32, f32)] = &[
    ("steering_gain", 1.6, 1.0, 2.4, 0.10),
    ("target_throttle", 0.70, 0.45, 0.85, 0.08),
    ("near_weight", 0.30, 0.10, 0.60, 0.15),
    ("far_weight", 0.70, 0.40, 0.95, 0.10),
    ("corner_brake", 0.70, 0.30, 1.00, 0.15),
    ("last_steer_decay", 0.85, 0.70, 0.95, 0.05),
];

pub enum TuneAction {
    NoChange,
    Update { knobs: LiveKnobs, score: f32, best_score: f32 },
    Revert { knobs: LiveKnobs, score: f32, best_score: f32 },
}

pub struct LiveTuner {
    current: LiveKnobs,
    best: LiveKnobs,
    best_score: f32,
    window_scores: Vec<f32>,
    /// 몇 trip 마다 평가할지.
    eval_every: u32,
    rng: u64,
    /// 최초 best 가 초기화됐는지 (첫 윈도우는 무조건 accept).
    initialized: bool,
}

impl LiveTuner {
    pub fn new(initial: LiveKnobs, eval_every_trips: u32, seed: u64) -> Self {
        Self {
            current: initial,
            best: initial,
            best_score: f32::NEG_INFINITY,
            window_scores: Vec::with_capacity(eval_every_trips as usize),
            eval_every: eval_every_trips.max(1),
            rng: if seed == 0 { 0xDEAD_BEEF } else { seed },
            initialized: false,
        }
    }

    #[allow(dead_code)]
    pub fn current(&self) -> LiveKnobs {
        self.current
    }
    #[allow(dead_code)]
    pub fn best(&self) -> LiveKnobs {
        self.best
    }
    #[allow(dead_code)]
    pub fn best_score(&self) -> f32 {
        self.best_score
    }

    /// 한 trip 이 끝나면 호출. 윈도우가 채워지면 평가·perturb 하고 Action 반환.
    pub fn on_trip_end(
        &mut self,
        trip_counts: &HashMap<String, u32>,
        trip_distance_m: f32,
    ) -> TuneAction {
        let score = trip_score(trip_counts, trip_distance_m);
        self.window_scores.push(score);
        if (self.window_scores.len() as u32) < self.eval_every {
            return TuneAction::NoChange;
        }
        let window_avg =
            self.window_scores.iter().sum::<f32>() / self.window_scores.len() as f32;
        self.window_scores.clear();

        let action = if !self.initialized || window_avg > self.best_score {
            self.initialized = true;
            self.best = self.current;
            self.best_score = window_avg;
            self.current = self.perturb(self.current);
            TuneAction::Update {
                knobs: self.current,
                score: window_avg,
                best_score: self.best_score,
            }
        } else {
            // best 로 되돌린 뒤 새 perturb 로 다시 탐색
            self.current = self.perturb(self.best);
            TuneAction::Revert {
                knobs: self.current,
                score: window_avg,
                best_score: self.best_score,
            }
        };
        action
    }

    /// knob 1~2 개를 랜덤 방향·크기로 조정.
    fn perturb(&mut self, base: LiveKnobs) -> LiveKnobs {
        let mut k = base;
        let multi = rng_f32(&mut self.rng) < 0.30;
        let n = if multi { 2 } else { 1 };
        for _ in 0..n {
            let idx = (rng_u32(&mut self.rng) as usize) % KNOB_SPEC.len();
            let (name, default, lo, hi, step) = KNOB_SPEC[idx];
            let direction = if rng_f32(&mut self.rng) < 0.5 { -1.0 } else { 1.0 };
            let mag = 1.0 + rng_f32(&mut self.rng) * 0.8;
            let delta = direction * default * step * mag;
            match name {
                "steering_gain" => {
                    k.steering_gain = (k.steering_gain + delta).clamp(lo, hi);
                }
                "target_throttle" => {
                    k.target_throttle = (k.target_throttle + delta).clamp(lo, hi);
                }
                "near_weight" => {
                    k.near_weight = (k.near_weight + delta).clamp(lo, hi);
                }
                "far_weight" => {
                    k.far_weight = (k.far_weight + delta).clamp(lo, hi);
                }
                "corner_brake" => {
                    k.corner_brake = (k.corner_brake + delta).clamp(lo, hi);
                }
                "last_steer_decay" => {
                    k.last_steer_decay = (k.last_steer_decay + delta).clamp(lo, hi);
                }
                _ => {}
            }
        }
        k
    }
}

fn trip_score(counts: &HashMap<String, u32>, distance_m: f32) -> f32 {
    let g = |k: &str, w: f32| *counts.get(k).unwrap_or(&0) as f32 * w;
    let penalty = g("lane_excursion", 20.0)
        + g("harsh_steering", 2.0)
        + g("ran_red_light", 60.0)
        + g("ran_yellow_light", 15.0)
        + g("pedestrian_near_miss", 80.0);
    distance_m - penalty
}

fn rng_u32(s: &mut u64) -> u32 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*s >> 32) as u32
}
fn rng_f32(s: &mut u64) -> f32 {
    rng_u32(s) as f32 / u32::MAX as f32
}
