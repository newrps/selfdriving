//! 보행자 에이전트 — 횡단보도에서 무작위 spawn → 반대편까지 건너감 → despawn.
//!
//! 차량은 supervisor 단계에서 "내 앞 crosswalk 안에 보행자가 있으면" 정지선 역할로 멈춤.
//! 간단한 LCG 로 재현 가능한 난수 흐름.

use crate::world::Track;

#[derive(Debug, Clone, Copy)]
pub struct Pedestrian {
    pub crosswalk_idx: usize,
    /// 0.0 = 시작 인도, 1.0 = 반대편 인도. road + 인도 buffer 포함 [−0.1, 1.1] 범위로 움직임.
    pub progress: f32,
    /// +1 또는 -1 (시작 방향).
    pub direction: i8,
    /// 보폭(sim m/s).
    pub speed: f32,
}

impl Pedestrian {
    /// 월드 좌표 반환. lane_width 만큼의 도로 + 인도 여유 0.15 씩.
    pub fn world_xy(&self, track: &Track) -> (f32, f32) {
        let cw = &track.crosswalks[self.crosswalk_idx];
        let (cx, cy) = track.s_to_point(cw.s);
        let (tx, ty) = track.s_to_tangent(cw.s);
        // 왼쪽 법선
        let (nlx, nly) = (-ty, tx);
        // progress: 0 = 왼쪽 인도 바깥(-0.5 lane_hw 바깥 + 여유), 1 = 오른쪽 인도
        // 왼쪽(+nl)에서 오른쪽(-nl)으로 이동하는 표준 경로
        let span = track.lane_hw * 2.0 + 0.3; // 도로 폭 + 양쪽 인도 여유
        let start = track.lane_hw + 0.15;     // +nl 바깥 인도
        // direction=+1 이면 progress 진행 방향은 왼→오 (nl 반대로), -1 이면 반대
        let lateral_from_start = self.progress * span;
        let signed = if self.direction > 0 { start - lateral_from_start } else { -start + lateral_from_start };
        (cx + signed * nlx, cy + signed * nly)
    }

    /// 횡단보도 "도로 내부" (실제 차량과 충돌 가능한 구간) 에 있는지.
    /// 인도(progress ≤ 0.07 또는 ≥ 0.93)는 안전.
    pub fn in_roadway(&self) -> bool {
        self.progress > 0.07 && self.progress < 0.93
    }
}

pub struct PedestrianSystem {
    pub active: Vec<Pedestrian>,
    /// 횡단보도당 초당 평균 spawn 시도 수. 0.15 이면 약 6–7 초당 1명.
    spawn_rate: f32,
    rng: SimpleRng,
}

impl PedestrianSystem {
    pub fn new(seed: u64, spawn_rate_per_cw_per_s: f32) -> Self {
        Self {
            active: Vec::new(),
            spawn_rate: spawn_rate_per_cw_per_s,
            rng: SimpleRng::new(seed),
        }
    }

    #[allow(dead_code)] // 외부 사용자 위한 API. main 은 런마다 새 PedestrianSystem 생성.
    pub fn clear(&mut self) {
        self.active.clear();
    }

    /// 매 tick 호출. track 의 crosswalks 개수 × spawn_rate × dt 확률로 새 보행자 등장.
    /// 활성 보행자들은 progress 를 갱신하고, [-0.05, 1.05] 벗어나면 제거.
    pub fn tick(&mut self, track: &Track, dt: f32) {
        // ① 이동
        self.active.retain_mut(|p| {
            let span_m = track.lane_hw * 2.0 + 0.3;
            // progress 1 단위 = span_m 거리
            let dprog = (p.speed * dt) / span_m.max(1e-6);
            p.progress += dprog;
            p.progress >= -0.05 && p.progress <= 1.05
        });

        // ② spawn
        for (idx, _cw) in track.crosswalks.iter().enumerate() {
            // 기존에 그 crosswalk 에서 "도로 안" 에 사람이 너무 많으면 추가 안 함 (최대 2명)
            let current = self
                .active
                .iter()
                .filter(|p| p.crosswalk_idx == idx)
                .count();
            if current >= 2 {
                continue;
            }
            let prob = self.spawn_rate * dt;
            if self.rng.next_f32() < prob {
                let direction = if self.rng.next_f32() < 0.5 { 1 } else { -1 };
                // 보폭: 0.35~0.6 m/s 사이 랜덤 (RC 1/10 감안, 실제 1.2~2 m/s 스케일)
                let speed = 0.35 + self.rng.next_f32() * 0.25;
                self.active.push(Pedestrian {
                    crosswalk_idx: idx,
                    progress: 0.0,
                    direction,
                    speed,
                });
            }
        }
    }

    /// 현재 주어진 crosswalk 안에 "도로 내부" 보행자가 있는가?
    pub fn is_crosswalk_occupied(&self, cw_idx: usize) -> bool {
        self.active
            .iter()
            .any(|p| p.crosswalk_idx == cw_idx && p.in_roadway())
    }
}

/// 결정적 재현 가능한 간단한 LCG (Donald Knuth 의 MMIX 파라미터).
#[derive(Debug, Clone, Copy)]
struct SimpleRng(u64);

impl SimpleRng {
    fn new(seed: u64) -> Self {
        // seed 0 은 고정점이 되니 회피
        Self(if seed == 0 { 0xDEADBEEF } else { seed })
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() as f32) / (u32::MAX as f32)
    }
}
