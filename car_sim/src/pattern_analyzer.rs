//! 공간 패턴 분석기 — `incidents.jsonl` 을 읽어 **반복적으로 같은 위치에서 나는 사고**
//! 를 클러스터로 묶어 "hotspot" 추출. 런 시작 시 호출되며, 실행 중 supervisor 가
//! hotspot 근처를 지날 때 자동 감속·추가 주의를 적용한다.
//!
//! 클러스터링: 간단한 greedy union — 반경 내에 이미 있으면 run-avg 로 center 이동 + count 증가.
//!
//! **이것이 "자기 로그 보고 운전 습관 고치는" 핵심 메커니즘.**

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Hotspot {
    pub kind: String,
    pub x: f32,
    pub y: f32,
    pub count: u32,
}

#[derive(Default, Debug)]
pub struct Hotspots {
    pub list: Vec<Hotspot>,
}

impl Hotspots {
    /// `incidents.jsonl` 을 한 번 훑어 kind 별로 2D 위치 클러스터링.
    /// `radius_m` 안의 사고는 같은 hotspot 으로 병합, 중심은 누적 평균으로 이동.
    pub fn from_log(path: &Path, radius_m: f32) -> Self {
        let file = match File::open(path) {
            Ok(f) => f,
            Err(_) => return Self::default(),
        };
        let reader = BufReader::new(file);
        // kind → Vec<(x, y, count)>
        let mut by_kind: HashMap<String, Vec<(f32, f32, u32)>> = HashMap::new();
        let r2 = radius_m * radius_m;

        for line in reader.lines().map_while(Result::ok) {
            if line.trim().is_empty() {
                continue;
            }
            let v: serde_json::Value = match serde_json::from_str(&line) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let kind = v.get("kind").and_then(|s| s.as_str()).unwrap_or("");
            // run_summary / 빈 kind 는 스킵
            if kind.is_empty() || kind == "run_summary" {
                continue;
            }
            // 관심 kind 만 — harsh_steering 은 위치 기반 쓸 일이 적어 제외.
            if !matches!(
                kind,
                "lane_excursion" | "ran_red_light" | "ran_yellow_light" | "pedestrian_near_miss"
            ) {
                continue;
            }
            let pose = match v.get("pose") {
                Some(p) => p,
                None => continue,
            };
            let x = pose.get("x").and_then(|n| n.as_f64()).unwrap_or(0.0) as f32;
            let y = pose.get("y").and_then(|n| n.as_f64()).unwrap_or(0.0) as f32;

            let clusters = by_kind.entry(kind.to_string()).or_default();
            let mut joined = false;
            for c in clusters.iter_mut() {
                let dx = c.0 - x;
                let dy = c.1 - y;
                if dx * dx + dy * dy < r2 {
                    let n = c.2 as f32;
                    c.0 = (c.0 * n + x) / (n + 1.0);
                    c.1 = (c.1 * n + y) / (n + 1.0);
                    c.2 += 1;
                    joined = true;
                    break;
                }
            }
            if !joined {
                clusters.push((x, y, 1));
            }
        }

        let mut list: Vec<Hotspot> = Vec::new();
        for (kind, clusters) in by_kind {
            for (x, y, count) in clusters {
                list.push(Hotspot {
                    kind: kind.clone(),
                    x,
                    y,
                    count,
                });
            }
        }
        list.sort_by(|a, b| b.count.cmp(&a.count));
        Self { list }
    }

    /// count ≥ min 인 hotspot 만 — 단발성 사고는 무시.
    pub fn filter(&self, min_count: u32) -> Vec<&Hotspot> {
        self.list.iter().filter(|h| h.count >= min_count).collect()
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(&self.list)?)?;
        Ok(())
    }
}

/// 현재 차량 pose 에 대해 hotspot 이 요구하는 throttle 캡을 계산.
/// 여러 hotspot 이 겹치면 가장 엄격한 것 사용. None = 캡 없음.
pub fn hotspot_throttle_cap(hotspots: &[Hotspot], px: f32, py: f32) -> Option<f32> {
    let mut cap: Option<f32> = None;
    for h in hotspots {
        let dx = h.x - px;
        let dy = h.y - py;
        let d2 = dx * dx + dy * dy;
        if d2 > 4.0 {
            continue; // 2m 밖은 무시
        }
        let d = d2.sqrt();
        let closeness = (1.0 - d / 2.0).max(0.0);
        // count 많을수록, 가까울수록 severity ↑
        let severity = ((h.count as f32) / 8.0).min(1.0) * closeness;
        let this_cap = match h.kind.as_str() {
            "lane_excursion" => 60.0 * (1.0 - severity * 0.6), // 24~60%
            "pedestrian_near_miss" => 30.0 * (1.0 - severity * 0.7), // 9~30%
            "ran_red_light" => 45.0 * (1.0 - severity * 0.5),   // 22~45%
            "ran_yellow_light" => 55.0 * (1.0 - severity * 0.4), // 33~55%
            _ => continue,
        };
        cap = Some(match cap {
            Some(c) => c.min(this_cap),
            None => this_cap,
        });
    }
    cap
}
