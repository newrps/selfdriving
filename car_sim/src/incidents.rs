//! 주행 인시던트 로거 — 이탈/신호위반/보행자 near-miss 등을 JSONL 로 기록.
//!
//! 목적: **모델/주행 로직 개선용 회귀 테스트 데이터**. 매 이벤트는 한 줄 JSON,
//! 시간/시나리오/trip/pose/컨텍스트를 포함. `sim_output/incidents.jsonl` 에 append.
//!
//! 런이 끝날 때 summary(카운트 집계)를 별도로 쓴다.

use anyhow::Result;
use serde::Serialize;
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Serialize, Clone)]
pub struct Pose {
    pub x: f32,
    pub y: f32,
    pub heading_deg: f32,
}

#[derive(Serialize)]
pub struct Incident<'a> {
    pub ts: String,
    pub scenario: &'a str,
    pub run_no: u32,
    pub trip_no: u32,
    pub tick: u32,
    pub t_sec: f32,
    pub kind: &'a str,
    pub severity: &'a str, // "info" | "warn" | "critical"
    pub pose: Pose,
    pub speed: f32,
    pub lane_err: f32,
    #[serde(skip_serializing_if = "serde_json::Value::is_null")]
    pub context: serde_json::Value,
}

pub struct IncidentLogger {
    path: PathBuf,
    file: Mutex<std::fs::File>,
    /// 이번 런에서 kind 별 카운트 — summary 작성용.
    counts: Mutex<HashMap<String, u32>>,
}

impl IncidentLogger {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Self {
            path: path.to_path_buf(),
            file: Mutex::new(file),
            counts: Mutex::new(HashMap::new()),
        })
    }

    pub fn record(&self, inc: &Incident) -> Result<()> {
        let line = serde_json::to_string(inc)?;
        {
            let mut f = self.file.lock().unwrap();
            writeln!(f, "{}", line)?;
        }
        {
            let mut c = self.counts.lock().unwrap();
            *c.entry(inc.kind.to_string()).or_insert(0) += 1;
        }
        tracing::warn!(
            "[incident] {} @ trip#{} tick{} pose=({:+.2},{:+.2}) lane_err={:+.2}",
            inc.kind,
            inc.trip_no,
            inc.tick,
            inc.pose.x,
            inc.pose.y,
            inc.lane_err
        );
        Ok(())
    }

    /// 런 종료 시 호출 — 카운트 요약을 한 줄 "summary" 레코드로 append 하고 로그에 찍음.
    /// 추가로 auto-tuner 가 읽을 수 있게 `sim_output/run_summary.json` 에 최신 메트릭 덮어쓰기.
    pub fn run_summary(
        &self,
        scenario: &str,
        run_no: u32,
        metrics: &RunMetrics,
    ) -> Result<()> {
        let counts = {
            let c = self.counts.lock().unwrap();
            c.clone()
        };
        let summary = serde_json::json!({
            "ts": now_iso(),
            "scenario": scenario,
            "run_no": run_no,
            "kind": "run_summary",
            "counts": counts.clone(),
            "metrics": metrics,
        });
        {
            let mut f = self.file.lock().unwrap();
            writeln!(f, "{}", summary.to_string())?;
        }
        if counts.is_empty() {
            tracing::info!("📋 인시던트 없음 (run #{}) — 깨끗한 주행 ✨", run_no);
        } else {
            let pairs: Vec<String> = counts
                .iter()
                .map(|(k, v)| format!("{}={}", k, v))
                .collect();
            tracing::info!("📋 인시던트 요약 (run #{}): {}", run_no, pairs.join(", "));
        }
        // auto-tuner 입력용 단일 파일 (덮어쓰기) — incidents.jsonl 와 같은 디렉토리.
        if let Some(parent) = self.path.parent() {
            let single = parent.join("run_summary.json");
            if let Ok(s) = serde_json::to_string_pretty(&summary) {
                let _ = std::fs::write(&single, s);
            }
        }
        // 다음 런 준비 — 카운트 리셋
        self.counts.lock().unwrap().clear();
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// 한 런이 끝날 때 summary JSON 에 같이 들어가는 주행 품질 메트릭.
#[derive(Serialize, Default, Clone)]
pub struct RunMetrics {
    pub sim_time_s: f32,
    pub total_distance_m: f32,
    pub final_progress: f32,
    pub trips_completed: u32,
    pub ticks: u32,
    pub scenario: String,
    pub knobs: serde_json::Value,
}

pub fn now_iso() -> String {
    // chrono 없이 UNIX epoch 기준 ISO 비슷한 포맷 만들기는 번거로움 → UNIX ms 문자열만.
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    format!("{:.3}", t)
}
