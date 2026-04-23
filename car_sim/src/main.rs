//! 🚗 자율주행 RC카 **완전 파이프라인** 시뮬레이터 — 폴리라인 시나리오 지원.
//!
//! 하드웨어 없이 PC 에서:
//!   합성 스테레오 카메라(`TrackStereoCamera`) →
//!   진짜 전처리(`vision::preprocess::Preprocessor`) →
//!   진짜 모델 (`DrivingModel` 트레이트) →
//!   명령(`DriveCommand`) →
//!   자전거 키네마틱으로 월드 업데이트
//! 를 한 루프로 돌려서 FSD 파이프라인 전체를 검증합니다.
//!
//! 시나리오 (환경변수 `SIM_SCENARIO`):
//!   - `scenarios/seoul_jindo.json`  (기본): 서울→진도 국도 폴리라인
//!   - `scenarios/circle.json`             : 원형 트랙 (회귀 테스트용)
//!   - `scenarios/busan_seoul_east.json`   : 부산→서울 동해안
//!   - `scenarios/incheon_gangneung.json`  : 인천→강릉 횡단
//!   - 다른 경로도 WGS84 (lon, lat) waypoint + scale 로 JSON 만들면 됨.
//!
//! 모델 선택 (환경변수 `SIM_MODEL`):
//!   - `lane`  (기본) : LaneCenterModel — heuristic
//!   - `dummy`       : vision::model::DummyModel
//!   - `pilotnet`    : candle PilotNetStereo (feature="ml" 일 때만)
//!
//! 실행:
//!   cargo run -p car_sim --release
//!   SIM_SCENARIO=car_sim/scenarios/seoul_jindo.json cargo run -p car_sim --release
//!   SIM_SCENARIO=car_sim/scenarios/circle.json     SIM_TICKS=600 cargo run -p car_sim --release
//!   SIM_MODEL=pilotnet cargo run -p car_sim --release --features ml

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tracing::{info, warn};
use vision::{
    camera::StereoCamera,
    model::{DrivingModel, DummyModel},
    preprocess::Preprocessor,
};

mod heuristic_model;
mod incidents;
mod live_server;
mod live_tuner;
mod pattern_analyzer;
mod pedestrians;
mod polyline_track;
mod render;
mod road_graph;
mod world;

use heuristic_model::LaneCenterModel;
use incidents::{Incident, IncidentLogger, Pose as IncPose, RunMetrics};
use live_server::LiveState;
use live_tuner::{LiveKnobs, LiveTuner, TuneAction};
use pedestrians::PedestrianSystem;
use polyline_track::{LightColor, WorldPois};
use render::TrackStereoCamera;
use road_graph::RoadGraph;
use world::{CarPose, Track};

// ─── 시뮬 설정 상수 ────────────────────────────────────────────────
const BASELINE_M: f32 = 0.12;
const CAMERA_FOV_DEG: f32 = 120.0;
const IMG_W: u32 = 160;
const IMG_H: u32 = 120;
const WHEELBASE_M: f32 = 0.25;
const SIM_HZ: f32 = 30.0;
const DEFAULT_TICKS: u32 = 12_000; // 긴 트랙 완주 여유 (6.7 분)
const MAX_THROTTLE_PCT: i8 = 85;   // 긴 트랙 완주용

fn out_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("SIM_OUT").unwrap_or_else(|_| "./sim_output".to_string()),
    )
}

fn scenario_path() -> PathBuf {
    // 1) SIM_SCENARIO 환경변수
    if let Ok(p) = std::env::var("SIM_SCENARIO") {
        return PathBuf::from(p);
    }
    // 2) 기본값: OSM 임포트된 도심 맵 (gangnam) 우선. 없으면 seoul_jindo 폴백.
    for candidate in &[
        "car_sim/scenarios/gangnam.json",
        "scenarios/gangnam.json",
        "./car_project/car_sim/scenarios/gangnam.json",
        "car_sim/scenarios/seoul_jindo.json",
        "scenarios/seoul_jindo.json",
        "./car_project/car_sim/scenarios/seoul_jindo.json",
    ] {
        let p = Path::new(candidate);
        if p.exists() {
            return p.to_path_buf();
        }
    }
    // fallback (없어도 일단 반환 — 로더가 에러로 죽음)
    PathBuf::from("car_sim/scenarios/gangnam.json")
}

/// 웹 대시보드 드롭다운용 — 발견 가능한 scenarios 디렉토리에서 `*.json` 을 모음.
fn list_scenarios() -> Vec<PathBuf> {
    for candidate in &[
        "car_sim/scenarios",
        "scenarios",
        "./car_project/car_sim/scenarios",
    ] {
        let p = Path::new(candidate);
        if p.is_dir() {
            let mut out: Vec<PathBuf> = std::fs::read_dir(p)
                .into_iter()
                .flatten()
                .filter_map(|r| r.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
                .collect();
            out.sort();
            return out;
        }
    }
    Vec::new()
}

/// 결정적 LCG — 택시 trip 목적지 뽑기에 사용. 외부 rand 크레이트 피하려고.
fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

/// 택시 한 trip 생성: 현재 pose 에서 heading 에 맞춰 "앞쪽" outgoing edge 가 있는 노드를 start 로
/// 잡고, 연결 성분 내 충분히 먼 노드까지 Dijkstra 경로를 계산한다.
///
/// 성공 시 `(new_track, destination_xy)` 반환. 폴리라인 첫 세그먼트가 차량 heading 뒤쪽으로
/// 향하지 않도록 start 선택 + 혹시 그래도 뒤로 향하면 그 start 를 skip 하고 다른 후보 탐색.
fn plan_new_trip(
    graph: &RoadGraph,
    world_pois: &WorldPois,
    old_track: &Track,
    pose_arc: std::sync::Arc<std::sync::Mutex<CarPose>>,
    rng_state: &mut u64,
) -> Option<(Track, (f32, f32))> {
    let (px, py, heading) = {
        let p = pose_arc.lock().unwrap();
        (p.x, p.y, p.heading)
    };
    // heading 에 맞춘 forward start 우선. 실패 시 가장 가까운 노드 폴백.
    let start = graph
        .nearest_forward_node((px, py), heading, 10.0)
        .or_else(|| graph.nearest_node((px, py)))?;
    let comp = graph.connected_component(start);
    if comp.len() < 3 {
        return None;
    }
    // 거리 분포 상위 50% 에서 목적지 후보
    let mut candidates: Vec<(usize, f32)> = comp
        .iter()
        .filter(|&&n| n != start)
        .map(|&n| {
            let (nx, ny) = graph.nodes[n];
            (n, (nx - px).powi(2) + (ny - py).powi(2))
        })
        .collect();
    candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let far_half = &candidates[candidates.len() / 2..];
    if far_half.is_empty() {
        return None;
    }
    let c = heading.cos();
    let s = heading.sin();
    // 라우팅 시도 — 최대 32번, 경로가 (a) 너무 짧거나 (b) 첫 에지가 뒤로 향하면 skip
    for _ in 0..32 {
        let pick = lcg_next(rng_state) as usize % far_half.len();
        let end = far_half[pick].0;
        let route = match graph.plan_route(start, end) {
            Some(r) => r,
            None => continue,
        };
        if route.len() < 2 {
            continue;
        }
        // 첫 에지 방향이 heading 과 ±110° 안이면 OK (정반대에 가까우면 reject)
        let (sx0, sy0) = graph.nodes[route[0]];
        let (sx1, sy1) = graph.nodes[route[1]];
        let edx = sx1 - sx0;
        let edy = sy1 - sy0;
        let el = (edx * edx + edy * edy).sqrt().max(1e-6);
        let align = (edx * c + edy * s) / el;
        if align < -0.3 {
            continue;
        }
        // 폴리라인: 차 pose 가 start 노드에서 0.4m 이상 떨어져 있으면 stub 으로 포함,
        // 아니면 드롭 (seg_tangent[0] 노이즈 방지).
        let start_xy = graph.nodes[start];
        let dist_to_start =
            ((px - start_xy.0).powi(2) + (py - start_xy.1).powi(2)).sqrt();
        let mut polyline: Vec<(f32, f32)> = if dist_to_start > 0.4 {
            vec![(px, py)]
        } else {
            Vec::new()
        };
        polyline.extend(graph.route_to_polyline(&route));
        // 너무 짧으면 skip
        let seg_total: f32 = polyline
            .windows(2)
            .map(|w| {
                let (x0, y0) = w[0];
                let (x1, y1) = w[1];
                ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt()
            })
            .sum();
        if seg_total < 3.0 {
            continue;
        }
        let mut new_track =
            match Track::new(polyline, old_track.lane_width, old_track.name.clone()) {
                Ok(t) => t,
                Err(_) => continue,
            };
        new_track.background_roads = old_track.background_roads.clone();
        world_pois.remap_for(&mut new_track);
        let (dx, dy) = graph.nodes[end];
        return Some((new_track, (dx, dy)));
    }
    None
}

/// LaneCenterModel 의 knob 들을 환경변수 + `sim_output/best_knobs.json` 으로 override 해서 인스턴스 생성.
/// 우선순위: 환경변수 > best_knobs.json > Default.
/// auto-tuner 가 각 knob 을 개별 조정해볼 수 있게.
fn lane_model_from_env() -> LaneCenterModel {
    let mut m = LaneCenterModel::default();
    // 1) best_knobs.json 이 있으면 우선 로드 (tuner 가 남긴 최적값)
    let best_path = out_dir().join("best_knobs.json");
    if best_path.exists() {
        if let Ok(txt) = std::fs::read_to_string(&best_path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                let get = |k: &str| v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32);
                if let Some(x) = get("SIM_STEER_GAIN") { m.steering_gain = x; }
                if let Some(x) = get("SIM_TARGET_THROTTLE") { m.target_throttle = x.clamp(0.0, 1.0); }
                if let Some(x) = get("SIM_NEAR_WEIGHT") { m.near_weight = x; }
                if let Some(x) = get("SIM_FAR_WEIGHT") { m.far_weight = x; }
                if let Some(x) = get("SIM_CORNER_BRAKE") { m.corner_brake = x; }
                if let Some(x) = get("SIM_STEER_DECAY") { m.last_steer_decay = x.clamp(0.0, 0.99); }
                tracing::info!("📥 best_knobs.json 로드됨 → LaneCenterModel 초깃값에 반영");
            }
        }
    }
    // 2) 환경변수는 항상 최종 덮어쓰기
    fn f(k: &str) -> Option<f32> {
        std::env::var(k).ok().and_then(|v| v.parse().ok())
    }
    if let Some(v) = f("SIM_STEER_GAIN") { m.steering_gain = v; }
    if let Some(v) = f("SIM_TARGET_THROTTLE") { m.target_throttle = v.clamp(0.0, 1.0); }
    if let Some(v) = f("SIM_NEAR_WEIGHT") { m.near_weight = v; }
    if let Some(v) = f("SIM_FAR_WEIGHT") { m.far_weight = v; }
    if let Some(v) = f("SIM_CORNER_BRAKE") { m.corner_brake = v; }
    if let Some(v) = f("SIM_STEER_DECAY") { m.last_steer_decay = v.clamp(0.0, 0.99); }
    if let Some(v) = f("SIM_BRIGHTNESS_TH") { m.brightness_threshold = v.clamp(0.0, 1.0); }
    if let Some(v) = f("SIM_CONF_FLOOR") { m.confidence_floor = v.clamp(0.1, 1.0); }
    if let Some(v) = f("SIM_CONF_FULL_PIX") { m.confidence_full_pixels = v.max(10.0); }
    if let Some(v) = f("SIM_UNCERTAINTY_GAIN") { m.uncertainty_gain = v.clamp(0.0, 2.0); }
    m
}

/// 현재 LaneCenterModel knob 값을 요약 JSON 에 넣기 좋은 형태로 반환.
fn knobs_json(m: &LaneCenterModel) -> serde_json::Value {
    serde_json::json!({
        "steering_gain": m.steering_gain,
        "target_throttle": m.target_throttle,
        "near_weight": m.near_weight,
        "far_weight": m.far_weight,
        "corner_brake": m.corner_brake,
        "last_steer_decay": m.last_steer_decay,
        "brightness_threshold": m.brightness_threshold,
    })
}

/// 같은 목적지로 재라우팅 — 이탈 복구 시 사용. 현재 pose 에서 `dest_xy` 최근접 노드까지 경로.
/// trip_no 는 호출부에서 증가시켜 대시보드 새로고침 트리거.
fn plan_trip_to(
    graph: &RoadGraph,
    world_pois: &WorldPois,
    old_track: &Track,
    pose_arc: std::sync::Arc<std::sync::Mutex<CarPose>>,
    dest_xy: (f32, f32),
) -> Option<Track> {
    let (px, py, heading) = {
        let p = pose_arc.lock().unwrap();
        (p.x, p.y, p.heading)
    };
    let start = graph
        .nearest_forward_node((px, py), heading, 10.0)
        .or_else(|| graph.nearest_node((px, py)))?;
    let dest_node = graph.nearest_node(dest_xy)?;
    if start == dest_node {
        return None;
    }
    let route = graph.plan_route(start, dest_node)?;
    if route.len() < 2 {
        return None;
    }
    let start_xy = graph.nodes[start];
    let dist_to_start =
        ((px - start_xy.0).powi(2) + (py - start_xy.1).powi(2)).sqrt();
    let mut polyline: Vec<(f32, f32)> = if dist_to_start > 0.4 {
        vec![(px, py)]
    } else {
        Vec::new()
    };
    polyline.extend(graph.route_to_polyline(&route));
    if polyline.len() < 2 {
        return None;
    }
    let seg_total: f32 = polyline
        .windows(2)
        .map(|w| ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt())
        .sum();
    if seg_total < 2.0 {
        return None;
    }
    let mut new_track =
        Track::new(polyline, old_track.lane_width, old_track.name.clone()).ok()?;
    new_track.background_roads = old_track.background_roads.clone();
    world_pois.remap_for(&mut new_track);
    Some(new_track)
}

/// 환경변수 → 새 모델 인스턴스 (재시작 시 내부 상태를 리셋하려면 이걸 다시 부름).
fn build_model(name: &str) -> Box<dyn DrivingModel> {
    match name {
        "dummy" => {
            info!("🤖 모델: DummyModel (밝기 휴리스틱 스텁)");
            Box::new(DummyModel)
        }
        "pilotnet" => {
            #[cfg(feature = "ml")]
            {
                use candle_core::Device;
                use vision::model::candle_impl::PilotNetStereo;
                info!("🤖 모델: PilotNetStereo (무작위 가중치) — candle");
                match PilotNetStereo::new_random(Device::Cpu) {
                    Ok(m) => Box::new(m) as Box<dyn DrivingModel>,
                    Err(e) => {
                        warn!("PilotNetStereo 초기화 실패({e}) → LaneCenterModel 로 폴백");
                        Box::new(lane_model_from_env())
                    }
                }
            }
            #[cfg(not(feature = "ml"))]
            {
                warn!("pilotnet 요청됐지만 feature=\"ml\" 꺼짐. LaneCenterModel 로 폴백.");
                Box::new(lane_model_from_env())
            }
        }
        _ => {
            let m = lane_model_from_env();
            info!(
                "🤖 모델: LaneCenterModel (gain={:.2}, thr={:.2}, near={:.2}, far={:.2}, brake={:.2})",
                m.steering_gain,
                m.target_throttle,
                m.near_weight,
                m.far_weight,
                m.corner_brake
            );
            Box::new(m)
        }
    }
}

fn main() -> Result<()> {
    init_logging();

    // 영구(런 간 공유) 설정 ────────────────────────
    let preprocessor = Preprocessor {
        target_w: IMG_W,
        target_h: IMG_H,
        crop_top_ratio: 0.0,
    };
    let out = out_dir();
    std::fs::create_dir_all(&out)?;
    let total_ticks: u32 = std::env::var("SIM_TICKS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_TICKS);
    let dt = 1.0 / SIM_HZ;
    let target_frame_dt = Duration::from_secs_f32(dt);
    let live_mode = std::env::var("SIM_LIVE")
        .map(|v| !v.is_empty() && v != "0" && v.to_lowercase() != "false")
        .unwrap_or(false);
    let live_port: u16 = std::env::var("SIM_LIVE_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8080);
    let model_name = std::env::var("SIM_MODEL").unwrap_or_else(|_| "lane".into());
    // 시나리오 자동 순환 — 기본 OFF. 택시 모드에서도 같은 맵 내 trip 반복이 기본 동작.
    // 명시적으로 SIM_AUTO_CYCLE=1 설정 시에만 scenario 단위 rotation.
    let auto_cycle = std::env::var("SIM_AUTO_CYCLE")
        .map(|v| !v.is_empty() && v != "0" && v.to_lowercase() != "false")
        .unwrap_or(false);
    // auto_cycle 이 켜진 경우에만 의미 있는 "시나리오당 trip 상한".
    // auto_cycle=OFF 이면 무제한 (u32::MAX) 로 해서 실질 무한 주행.
    let max_trips: u32 = std::env::var("SIM_MAX_TRIPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(if auto_cycle { 3 } else { u32::MAX });

    // 카메라/월드가 공유할 pose — 매 런 시작 때 값만 갈아끼움.
    let pose = Arc::new(Mutex::new(CarPose::default()));

    // 인시던트 로거 — 런 전반 공유 (live_mode/non-live 모두)
    let incident_path = out_dir().join("incidents.jsonl");
    let incident_logger = IncidentLogger::open(&incident_path)
        .with_context(|| format!("incident 로그 열기 실패: {}", incident_path.display()))?;
    info!("📋 인시던트 로그: {}", incident_logger.path().display());

    // 과거 사고 공간 패턴 분석 → hotspot 추출. 런 시작 시 한 번만 (로그가 append-only 라 매 런 누적).
    // 매 trip 반복해도 같음이라 pose 주기 루프에서 읽지 않고 여기서 먼저 확보.
    let hotspots_all = pattern_analyzer::Hotspots::from_log(&incident_path, 2.0);
    let hotspots: Vec<pattern_analyzer::Hotspot> = hotspots_all
        .filter(3) // 3회 이상 반복된 위치만 — 단발성 무시
        .iter()
        .map(|&h| h.clone())
        .collect();
    if !hotspots.is_empty() {
        info!(
            "🗺️  과거 로그 분석 → hotspot {} 개 발견 (3회 이상 반복). 해당 위치에서 자동 감속.",
            hotspots.len()
        );
        for h in hotspots.iter().take(10) {
            info!(
                "   • {} @ ({:+.1}, {:+.1}) — {} 회 기록",
                h.kind, h.x, h.y, h.count
            );
        }
        let _ = hotspots_all.save(&out_dir().join("hotspots.json"));
    } else {
        info!("🗺️  hotspot 없음 (아직 반복 패턴 형성 전). 계속 주행하면서 학습.");
    }

    // 드롭다운용 시나리오 목록 (부팅 시 스캔, 재시작해도 재사용)
    let scenario_list: Vec<PathBuf> = list_scenarios();

    // 실시간 모드면 서버 먼저 띄움 (런 간에 계속 살아 있음).
    let live_state: Option<Arc<Mutex<LiveState>>> = if live_mode {
        let mut st = LiveState::new_empty();
        st.available_scenarios = scenario_list
            .iter()
            .map(|p| p.to_string_lossy().to_string())
            .collect();
        let state = Arc::new(Mutex::new(st));
        let _handle = live_server::start_server(state.clone(), live_port)?;
        info!(
            "🌐 실시간 모드 — 브라우저로 http://localhost:{} 열어 주세요",
            live_port
        );
        info!("   (1초 뒤 주행 시작 — 브라우저 준비 시간)");
        std::thread::sleep(Duration::from_secs(1));
        Some(state)
    } else {
        None
    };

    // 첫 시나리오 — 이후 웹에서 재시작 시 requested_scenario 로 바뀔 수 있음.
    let mut scn_path = scenario_path();
    let mut run_no: u32 = 0;

    // ───── 외부 루프: live_mode 면 /reset 으로 무한 재시작, 아니면 1회 ─────
    'outer: loop {
    run_no += 1;

    // 1) 시나리오 로드
    info!("📍 시나리오 로드: {}", scn_path.display());
    let track = Track::from_scenario_file(&scn_path)
        .with_context(|| format!("시나리오 로드 실패: {}", scn_path.display()))?;
    info!(
        "   ✓ '{}' — 길이 {:.1} m, waypoint {} 개, 차선폭 {:.2} m",
        track.name,
        track.total_length,
        track.waypoints.len(),
        track.lane_width
    );

    // 2) 시작 자세: 첫 waypoint + 첫 세그 방향
    let (x0, y0, h0) = track.starting_pose();
    let initial_pose = CarPose {
        x: x0,
        y: y0,
        heading: h0,
        speed: 0.0,
        wheelbase: WHEELBASE_M,
    };
    *pose.lock().unwrap() = initial_pose;

    // 3) 합성 스테레오 카메라 (새 트랙으로 매번 재생성)
    let mut camera = TrackStereoCamera::new(
        track,
        pose.clone(),
        IMG_W,
        IMG_H,
        CAMERA_FOV_DEG,
        BASELINE_M,
    );
    // 원래 track 기준 POI 를 월드 좌표로 스냅샷 — 택시 모드에서 재매핑 기반으로 사용
    let world_pois = WorldPois::from_track(&camera.track);
    // 배경 도로망으로 그래프 빌드 (택시 모드)
    let taxi_mode = std::env::var("SIM_TAXI")
        .map(|v| !v.is_empty() && v != "0" && v.to_lowercase() != "false")
        .unwrap_or(false);
    let road_graph = if taxi_mode {
        let g = RoadGraph::from_background_roads(&camera.track.background_roads);
        let trip_mode_desc = if auto_cycle {
            format!("{}-trip 씩 시나리오 순환", max_trips)
        } else {
            "같은 맵 내 무한 trip".to_string()
        };
        info!(
            "🚕 택시 모드 — 그래프 nodes={}, edges={} · {}",
            g.nodes.len(),
            g.edges.len(),
            trip_mode_desc
        );
        Some(g)
    } else {
        None
    };
    let total_length = camera.track.total_length;

    // 4) 모델 — 내부 상태(last_steer 등)가 있어 매 런 새로 만듦.
    //    LaneCenterModel 은 live_tuner 가 knob 을 주기적으로 바꿔 주므로 따로 보관.
    let mut lane_model_live = lane_model_from_env();
    let mut model: Box<dyn DrivingModel> = if model_name == "lane" {
        Box::new(lane_model_live.clone())
    } else {
        build_model(&model_name)
    };
    // 라이브 tuner: 차가 운전하면서 스스로 파라미터 조정.
    // SIM_LIVE_TUNE=0 으로 끌 수 있음. 기본 ON.
    let live_tune = std::env::var("SIM_LIVE_TUNE")
        .map(|v| !(v == "0" || v.to_lowercase() == "false"))
        .unwrap_or(true)
        && model_name == "lane";
    let tune_window: u32 = std::env::var("SIM_TUNE_WINDOW")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let tuner_seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0xA5A5_5A5A);
    let mut tuner = if live_tune {
        Some(LiveTuner::new(
            LiveKnobs::from_model(&lane_model_live),
            tune_window,
            tuner_seed,
        ))
    } else {
        None
    };
    if live_tune {
        info!(
            "🧠 라이브 자가 튜닝 ON (창 크기 {} trip) — 주행 중 knob 자동 조정",
            tune_window
        );
    }

    // 4b) 택시 모드 첫 trip — camera.track 을 새 경로로 치환 (destination_xy 는 main tick 루프에서 접근)
    let mut trip_no: u32 = 1;
    // 프로그램 시작 시각을 엔트로피로 — 매 실행마다 첫 trip 이 달라짐.
    let wall_entropy = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x1234_5678_ABCD_EF01);
    let mut taxi_rng: u64 = (run_no as u64)
        .wrapping_mul(0x9E3779B97F4A7C15)
        ^ wall_entropy
        ^ 0xC0FFEE_u64;
    let mut destination_xy: Option<(f32, f32)> = None;
    if let Some(ref g) = road_graph {
        // 🎲 시작 지점도 랜덤 — 매번 다른 곳에서 시작해서 "정해진 운전 패턴" 느낌 제거
        if g.nodes.len() > 10 {
            // nearest_node 로 현재 pose 근처 시드 찾고, 그 연결 성분 내에서 랜덤 노드 픽
            let seed_node = g.nearest_node((x0, y0)).unwrap_or(0);
            let comp = g.connected_component(seed_node);
            if !comp.is_empty() {
                let idx = (lcg_next(&mut taxi_rng) as usize) % comp.len();
                let start_node = comp[idx];
                let (nx, ny) = g.nodes[start_node];
                // outgoing edge 기준 heading
                let heading = g.adj[start_node]
                    .first()
                    .map(|&e_idx| {
                        let e = &g.edges[e_idx];
                        let other = if e.a == start_node { e.b } else { e.a };
                        let (ox, oy) = g.nodes[other];
                        (oy - ny).atan2(ox - nx)
                    })
                    .unwrap_or(h0);
                *pose.lock().unwrap() = CarPose {
                    x: nx,
                    y: ny,
                    heading,
                    speed: 0.0,
                    wheelbase: WHEELBASE_M,
                };
                info!(
                    "🎲 택시 랜덤 시작 → 노드 {}/{} @ ({:+.1}, {:+.1}) heading {:+.1}°",
                    idx,
                    comp.len(),
                    nx,
                    ny,
                    heading.to_degrees()
                );
            }
        }
        if let Some((new_track, dest)) =
            plan_new_trip(g, &world_pois, &camera.track, pose.clone(), &mut taxi_rng)
        {
            camera.track = new_track;
            destination_xy = Some(dest);
            info!(
                "🚕 Trip #{} 출발 → 목적지 ({:+.1}, {:+.1})",
                trip_no, dest.0, dest.1
            );
        } else {
            warn!("택시 모드 초기 라우팅 실패 — 원래 시나리오 polyline 유지");
        }
    }

    // 5) live_state: 새 트랙 메타로 갱신 + 런 플래그 리셋
    if let Some(ref live) = live_state {
        let mut st = live.lock().unwrap();
        st.scenario_name = camera.track.name.clone();
        st.track_length = camera.track.total_length;
        st.lane_width = camera.track.lane_width;
        st.waypoints = camera.track.waypoints.clone();
        st.background_roads = camera.track.background_roads.clone();
        st.crosswalks = camera.track.crosswalks.clone();
        st.stop_lines = camera.track.stop_lines.clone();
        st.traffic_lights = camera.track.traffic_lights.clone();
        st.pose = initial_pose;
        st.tick = 0;
        st.t_sec = 0.0;
        st.steering_pct = 0;
        st.throttle_pct = 0;
        st.lane_err = 0.0;
        st.on_track = true;
        st.progress = 0.0;
        st.s_along = 0.0;
        st.trajectory.clear();
        st.pedestrians.clear();
        st.latest_left = None;
        st.finished = false;
        st.finish_reason = None;
        st.reset_requested = false;
        st.requested_scenario = None;
        st.run_no = run_no;
        st.destination = destination_xy;
        st.trip_no = trip_no;
    }

    // 6) 런 로컬 카운터
    let mut traj_csv = String::from(
        "tick,time_s,x_m,y_m,heading_deg,speed_mps,\
         steering_cmd_pct,throttle_cmd_pct,lane_err_m,on_track,progress,s_m\n",
    );
    let save_every_n_ticks: u32 = {
        let est_secs = (total_length / 1.5).max(20.0);
        let est_ticks = (est_secs * SIM_HZ) as u32;
        (est_ticks / 30).max(30)
    };
    let mut off_track_streak: u32 = 0;
    let mut total_distance = 0.0_f32;
    let mut final_progress: f32 = 0.0;
    let mut last_tick: u32 = 0;

    // supervisor: 정지선/횡단보도 기반 throttle 규제 상태
    //   - stop_queue: 아직 처리 안 한 정지선 인덱스 FIFO (s 오름차순으로 pre-sorted)
    //   - stop_hold_start: 정지선에 멈춘 시각 (None = 아직 속도 없는 정지 상태 아님)
    use std::collections::VecDeque;
    let mut stop_queue: VecDeque<usize> = (0..camera.track.stop_lines.len()).collect();
    let mut stop_hold_start_s: Option<f32> = None;

    // 보행자 시스템 — 매 런 새로 시작 (결정적 재현 위해 seed = run_no)
    let ped_rate: f32 = std::env::var("SIM_PED_RATE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.18);
    // 보행자 seed 도 wall-clock 엔트로피 섞어서 매 실행마다 다르게.
    let ped_entropy = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut peds = PedestrianSystem::new(
        (run_no as u64).wrapping_mul(0xBF58476D1CE4E5B9) ^ ped_entropy,
        ped_rate,
    );

    // 인시던트 감지 상태 (매 trip 리셋)
    let mut prev_on_track = true;
    let mut prev_steering: i8 = 0;
    let mut tl_was_ahead: Vec<bool> = camera.track.traffic_lights.iter().map(|_| true).collect();
    let mut near_miss_logged: std::collections::HashSet<usize> = std::collections::HashSet::new();

    // Live tuner 에 넘길 "이번 trip 의 사고 카운트" + "trip 시작 시 누적거리"
    let mut trip_counts: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut trip_start_distance = 0.0_f32;
    let bump = |m: &mut std::collections::HashMap<String, u32>, k: &str| {
        *m.entry(k.to_string()).or_insert(0) += 1;
    };

    info!(
        "🚗 Run #{} 시작 — {}Hz × {} ticks = {:.1}s (최대), PNG 저장 간격 {} ticks",
        run_no,
        SIM_HZ,
        total_ticks,
        total_ticks as f32 * dt,
        save_every_n_ticks
    );
    info!(
        "   카메라: {}×{} FOV {:.0}°, baseline {:.0}mm",
        IMG_W,
        IMG_H,
        CAMERA_FOV_DEG,
        BASELINE_M * 1000.0
    );

    // 7) 메인 tick 루프
    for tick in 0..total_ticks {
        last_tick = tick;
        let tick_start = Instant::now();
        let t_sec = tick as f32 * dt;

        // 0) 웹에서 재시작 요청이 오면 즉시 현재 런 종료
        if let Some(ref live) = live_state {
            if live.lock().unwrap().reset_requested {
                info!("🔄 재시작 요청 수신 — run #{} 중단 (tick {})", run_no, tick);
                break;
            }
        }

        // 1) 캡처 — 신호등 색상은 sim_time_s 로, 보행자는 camera.pedestrians 로 넘겨 매 tick 갱신
        camera.sim_time_s = t_sec;
        camera.pedestrians = peds.active.clone();
        let frame = camera.capture_pair()?;
        // 2) 전처리
        let input = preprocessor.process_stereo(&frame);
        // 3) 추론
        let decision = match model.infer(&input) {
            Ok(d) => d,
            Err(e) => {
                warn!("추론 실패(tick {}): {}", tick, e);
                continue;
            }
        };
        // 4) 명령
        let cmd = decision.to_command(MAX_THROTTLE_PCT);
        let steering_deg = (cmd.steering as f32) * 0.45;
        let mut throttle_pct = cmd.throttle as f32;

        // 4b) 주행 supervisor — 모델 출력 위에 정지선/횡단보도 규제 적용
        //      (모델이 트랙 정답을 모르는 흑상자여도 이 래퍼가 stop/yield 를 보장)
        let (s_car_pre, speed_pre, pose_x_pre, pose_y_pre) = {
            let p = pose.lock().unwrap();
            let (_, _, _, s) = camera.track.closest_point(p.x, p.y);
            (s, p.speed, p.x, p.y)
        };
        // 🗺️  과거 사고 hotspot 근처면 스로틀 강제 감속 — "자기 로그 보고 조심" 메커니즘
        if !hotspots.is_empty() {
            if let Some(cap) = pattern_analyzer::hotspot_throttle_cap(&hotspots, pose_x_pre, pose_y_pre) {
                throttle_pct = throttle_pct.min(cap);
            }
        }
        // 보행자 시스템 업데이트
        peds.tick(&camera.track, dt);

        // 횡단보도 내부면 절반 스로틀 — 또 그 안에 보행자가 있으면 즉시 정지
        if let Some(cw) = camera.track.crosswalk_at(s_car_pre) {
            let cw_idx = camera
                .track
                .crosswalks
                .iter()
                .position(|c| (c.s - cw.s).abs() < 1e-4)
                .unwrap_or(0);
            throttle_pct = throttle_pct.min(45.0);
            if peds.is_crosswalk_occupied(cw_idx) {
                throttle_pct = 0.0;
            }
        }

        // 앞 2m 이내 "사람 들어있는" 횡단보도가 있으면 접근 브레이크 + 정지
        for (idx, cw) in camera.track.crosswalks.iter().enumerate() {
            let dist = cw.s - cw.width * 0.5 - s_car_pre;
            if dist <= 0.0 || dist > 2.0 {
                continue;
            }
            if peds.is_crosswalk_occupied(idx) {
                let cap = (dist / 2.0) * 50.0;
                throttle_pct = throttle_pct.min(cap);
                if dist < 0.25 {
                    throttle_pct = 0.0;
                }
            }
        }
        // 신호등: 앞쪽(거리 > 0) 가장 가까운 신호등 하나만 고려.
        //   Green = 무시, Yellow = 브레이크(정지선 접근과 동일), Red = 같이 + 정지.
        let mut approaching_red_or_yellow = false;
        let mut nearest_ahead: Option<(f32, LightColor)> = None;
        for tl in camera.track.traffic_lights.iter() {
            let dist = tl.s - s_car_pre;
            if dist <= 0.0 || dist > 1.8 {
                continue;
            }
            match nearest_ahead {
                None => nearest_ahead = Some((dist, tl.color_at(t_sec))),
                Some((d0, _)) if dist < d0 => nearest_ahead = Some((dist, tl.color_at(t_sec))),
                _ => {}
            }
        }
        if let Some((dist, color)) = nearest_ahead {
            match color {
                LightColor::Green => {}
                LightColor::Yellow => {
                    let cap = (dist / 1.5) * 60.0;
                    throttle_pct = throttle_pct.min(cap);
                    approaching_red_or_yellow = true;
                }
                LightColor::Red => {
                    let cap = (dist / 1.5) * 60.0;
                    throttle_pct = throttle_pct.min(cap);
                    if dist <= 0.15 {
                        throttle_pct = 0.0;
                    }
                    approaching_red_or_yellow = true;
                }
            }
        }
        let _ = approaching_red_or_yellow; // 향후 UI 상태에 쓰려고 남김.

        // 앞에 있는 (아직 안 처리된) 첫 정지선에 대한 접근·정지·해제 제어
        if let Some(&idx) = stop_queue.front() {
            let sl = &camera.track.stop_lines[idx];
            let dist = sl.s - s_car_pre;
            if dist > 0.0 && dist < 1.5 {
                // 접근 구간 — dist 가 줄수록 스로틀 캡이 줄어듦
                let cap = (dist / 1.5) * 60.0;
                throttle_pct = throttle_pct.min(cap);
            }
            if dist <= 0.15 {
                // 정지선 도달 — 완전 정지
                throttle_pct = 0.0;
                if stop_hold_start_s.is_none() {
                    if speed_pre.abs() < 0.1 {
                        stop_hold_start_s = Some(t_sec);
                        info!("🛑 정지선 {} 도달 (s={:.2}m) — {:.1}s 대기", idx, sl.s, sl.hold_s);
                    }
                } else if let Some(start) = stop_hold_start_s {
                    if t_sec - start >= sl.hold_s {
                        info!("✅ 정지선 {} 통과", idx);
                        stop_queue.pop_front();
                        stop_hold_start_s = None;
                    }
                }
            }
        }

        // 5) 월드 업데이트
        let (x, y, heading_deg, speed, lane_err, on_track, progress, s_along) = {
            let mut p = pose.lock().unwrap();
            let prev_x = p.x;
            let prev_y = p.y;
            p.step(throttle_pct, steering_deg, dt);

            let (_, _, signed, s) = camera.track.closest_point(p.x, p.y);
            let on_road = signed.abs() <= camera.track.lane_hw;
            let tl = camera.track.total_length;
            let prog = if tl > 0.0 {
                (s / tl).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let dist = ((p.x - prev_x).powi(2) + (p.y - prev_y).powi(2)).sqrt();
            total_distance += dist;
            (
                p.x,
                p.y,
                p.heading.to_degrees(),
                p.speed,
                signed,
                on_road,
                prog,
                s,
            )
        };
        final_progress = progress;

        // 6) 인시던트 감지 — 이탈/신호위반/보행자 근접/거친 조향
        {
            let inc_pose = IncPose { x, y, heading_deg };
            let scn = camera.track.name.as_str();
            let make_inc = |kind: &'static str, severity: &'static str, ctx: serde_json::Value| Incident {
                ts: incidents::now_iso(),
                scenario: scn,
                run_no,
                trip_no,
                tick,
                t_sec,
                kind,
                severity,
                pose: inc_pose.clone(),
                speed,
                lane_err,
                context: ctx,
            };
            // (a) 차선 이탈: on_track true→false 에지에서만 로그 (스팸 방지)
            if prev_on_track && !on_track {
                let _ = incident_logger.record(&make_inc(
                    "lane_excursion",
                    "warn",
                    serde_json::json!({"lane_hw": camera.track.lane_hw}),
                ));
                bump(&mut trip_counts, "lane_excursion");
            }
            prev_on_track = on_track;

            // (b) 거친 조향: 한 tick 에 |Δsteering| > 60%
            let dsteer = (cmd.steering as i32 - prev_steering as i32).abs();
            if dsteer > 60 && speed > 0.5 {
                let _ = incident_logger.record(&make_inc(
                    "harsh_steering",
                    "info",
                    serde_json::json!({"delta_pct": dsteer, "from": prev_steering, "to": cmd.steering}),
                ));
                bump(&mut trip_counts, "harsh_steering");
            }
            prev_steering = cmd.steering;

            // (c) 신호등 위반: 앞→뒤 전환 시점에 색이 red/yellow 였고 속도가 있다면
            //     tl_was_ahead 길이가 track.traffic_lights 와 다르면 리셋 (trip 교체 시)
            if tl_was_ahead.len() != camera.track.traffic_lights.len() {
                tl_was_ahead = camera.track.traffic_lights.iter().map(|_| true).collect();
            }
            for (i, tl) in camera.track.traffic_lights.iter().enumerate() {
                let ahead = (tl.s - s_along) > 0.0;
                if tl_was_ahead.get(i).copied().unwrap_or(true) && !ahead && speed > 0.3 {
                    let color = tl.color_at(t_sec);
                    if !matches!(color, LightColor::Green) {
                        let kind = if matches!(color, LightColor::Red) {
                            "ran_red_light"
                        } else {
                            "ran_yellow_light"
                        };
                        let sev = if matches!(color, LightColor::Red) { "critical" } else { "warn" };
                        let _ = incident_logger.record(&make_inc(
                            kind,
                            sev,
                            serde_json::json!({"light_s": tl.s, "speed_at_cross": speed}),
                        ));
                        bump(&mut trip_counts, kind);
                    }
                }
                if let Some(flag) = tl_was_ahead.get_mut(i) {
                    *flag = ahead;
                }
            }

            // (d) 보행자 근접: 0.35m 이내 (한 번만 기록)
            for (idx, p) in peds.active.iter().enumerate() {
                let (px, py) = p.world_xy(&camera.track);
                let d2 = (px - x).powi(2) + (py - y).powi(2);
                if d2 < 0.35_f32.powi(2) && p.in_roadway() {
                    let key = p.crosswalk_idx * 1000 + idx; // 대강 고유화
                    if near_miss_logged.insert(key) {
                        let _ = incident_logger.record(&make_inc(
                            "pedestrian_near_miss",
                            "critical",
                            serde_json::json!({
                                "ped_xy": [px, py],
                                "dist_m": d2.sqrt(),
                                "crosswalk_idx": p.crosswalk_idx,
                            }),
                        ));
                        bump(&mut trip_counts, "pedestrian_near_miss");
                    }
                }
            }
        }

        // 7) 텔레메트리 — supervisor 가 감속했다면 실제 적용 스로틀을 기록
        let applied_throttle = throttle_pct.round().clamp(-100.0, 100.0) as i8;
        traj_csv.push_str(&format!(
            "{},{:.3},{:.4},{:.4},{:.2},{:.3},{},{},{:.3},{},{:.4},{:.3}\n",
            tick,
            t_sec,
            x,
            y,
            heading_deg,
            speed,
            cmd.steering,
            applied_throttle,
            lane_err,
            on_track,
            progress,
            s_along,
        ));

        // 7) 주기 프레임 저장 + 로그
        if tick % save_every_n_ticks == 0 {
            let left_path = out.join(format!("tick{:05}_L.png", tick));
            let right_path = out.join(format!("tick{:05}_R.png", tick));
            frame.left.save(&left_path)?;
            frame.right.save(&right_path)?;
            info!(
                "  t={:>5.2}s  pos=({:+.2},{:+.2})  h={:+6.1}°  v={:.2}m/s  \
                 st={:>+4}%  th={:>+4}%  err={:+.2}m  s={:.1}/{:.1}m  {}",
                t_sec,
                x,
                y,
                heading_deg,
                speed,
                cmd.steering,
                cmd.throttle,
                lane_err,
                s_along,
                camera.track.total_length,
                if on_track { "✅" } else { "⚠️ OFF" },
            );
        }

        // 8) 실시간 대시보드 상태 업데이트
        if let Some(ref live) = live_state {
            let p_snap = *pose.lock().unwrap(); // CarPose: Copy — 짧게 lock 풀고
            let mut st = live.lock().unwrap();
            st.pose = p_snap;
            // 매 tick 이미지를 갈아끼우면 인코딩 비용이 있으니 3 tick 당 한 번 (10fps).
            if tick % 3 == 0 {
                st.latest_left = Some(frame.left.clone());
            }
            st.tick = tick;
            st.t_sec = t_sec;
            st.steering_pct = cmd.steering;
            st.throttle_pct = applied_throttle;
            st.lane_err = lane_err;
            st.on_track = on_track;
            st.progress = progress;
            st.s_along = s_along;
            // 궤적 샘플링 — 너무 촘촘하면 브라우저 JSON 파싱 느려짐.
            if tick % 3 == 0 {
                st.trajectory.push((x, y));
                if st.trajectory.len() > 2200 {
                    // 절반으로 다운샘플
                    st.trajectory = st.trajectory.iter().step_by(2).copied().collect();
                }
            }
            // 보행자 스냅샷 (현재 활성 모두)
            st.pedestrians = peds
                .active
                .iter()
                .map(|p| p.world_xy(&camera.track))
                .collect();
        }

        // 9) 도착·이탈 처리
        let trip_ended = progress >= 0.99;
        let mut give_up = false;
        if on_track {
            off_track_streak = 0;
        } else {
            off_track_streak += 1;
            if off_track_streak > 60 && tick > 10 {
                give_up = true;
            }
        }

        if trip_ended || give_up {
            // 🧠 라이브 튜너에 이번 trip 결과 전달 → 다음 trip 파라미터 결정
            if let Some(ref mut t) = tuner {
                let trip_dist = (total_distance - trip_start_distance).max(0.0);
                trip_start_distance = total_distance;
                let action = t.on_trip_end(&trip_counts, trip_dist);
                trip_counts.clear();
                match action {
                    TuneAction::NoChange => {}
                    TuneAction::Update { knobs, score, best_score } => {
                        info!(
                            "🧠 튜너 ✅ 개선 (윈도우 avg {:+.1}, best {:+.1}) → {}",
                            score,
                            best_score,
                            knobs.summary()
                        );
                        knobs.apply(&mut lane_model_live);
                        model = Box::new(lane_model_live.clone());
                        // 개선된 knob 을 best_knobs.json 에 저장 → 다음 실행이 이어서 학습
                        let out = out_dir().join("best_knobs.json");
                        let _ = std::fs::write(
                            &out,
                            serde_json::to_string_pretty(&knobs.as_json()).unwrap_or_default(),
                        );
                    }
                    TuneAction::Revert { knobs, score, best_score } => {
                        info!(
                            "🧠 튜너 🔙 revert (윈도우 avg {:+.1} < best {:+.1}) → {}",
                            score,
                            best_score,
                            knobs.summary()
                        );
                        knobs.apply(&mut lane_model_live);
                        model = Box::new(lane_model_live.clone());
                    }
                }
            }
            if let Some(ref g) = road_graph {
                // 택시 모드 분기:
                //   - trip_ended (도착): 새 목적지 뽑아 새 trip 시작
                //   - give_up (이탈):    기존 목적지 유지하고 현 위치에서 그쪽으로 재라우팅
                //                        실패하면 그때 비로소 랜덤 목적지로 fallback
                if trip_ended {
                    info!("🏁 Trip #{} 도착. t={:.1}s (tick {})", trip_no, t_sec, tick);
                } else if let Some(dest) = destination_xy {
                    warn!(
                        "🧭 Trip #{} 이탈 — 목적지 ({:+.1}, {:+.1}) 유지하고 재라우팅",
                        trip_no, dest.0, dest.1
                    );
                } else {
                    warn!("⚠️  Trip #{} 이탈 — 목적지 없음, 새로 선택", trip_no);
                }

                // 이탈 + 기존 목적지 있으면 그쪽으로 먼저 시도
                let planned: Option<(Track, (f32, f32))> =
                    if give_up && !trip_ended {
                        if let Some(dest) = destination_xy {
                            plan_trip_to(g, &world_pois, &camera.track, pose.clone(), dest)
                                .map(|t| (t, dest))
                                .or_else(|| {
                                    warn!("   ↳ 기존 목적지 재라우팅 실패 → 랜덤 목적지로 전환");
                                    plan_new_trip(
                                        g,
                                        &world_pois,
                                        &camera.track,
                                        pose.clone(),
                                        &mut taxi_rng,
                                    )
                                })
                        } else {
                            plan_new_trip(
                                g,
                                &world_pois,
                                &camera.track,
                                pose.clone(),
                                &mut taxi_rng,
                            )
                        }
                    } else {
                        plan_new_trip(
                            g,
                            &world_pois,
                            &camera.track,
                            pose.clone(),
                            &mut taxi_rng,
                        )
                    };
                match planned {
                    Some((new_track, dest)) => {
                        trip_no += 1;
                        // 택시 모드에서 max_trips 도달 시 런 종료 → 바깥에서 시나리오 advance
                        if trip_no > max_trips {
                            info!(
                                "🚕 max_trips({}) 도달 — 다음 시나리오로 advance 준비",
                                max_trips
                            );
                            break;
                        }
                        camera.track = new_track;
                        destination_xy = Some(dest);
                        let _ = destination_xy; // 다음 trip-end 까지는 읽히지 않음
                        info!(
                            "🚕 Trip #{} 출발 → 목적지 ({:+.1}, {:+.1})",
                            trip_no, dest.0, dest.1
                        );
                        // 새 track 의 stop/hold/인시던트 감지 상태 리셋
                        stop_queue = (0..camera.track.stop_lines.len()).collect();
                        stop_hold_start_s = None;
                        off_track_streak = 0;
                        tl_was_ahead = camera.track.traffic_lights.iter().map(|_| true).collect();
                        near_miss_logged.clear();
                        // 보행자 — 이전 track 의 crosswalk_idx 를 들고 있어 새 track 에서 panic 유발.
                        // 싹 비우고 새 crosswalks 기준으로 다시 spawn 되게 함.
                        peds.clear();
                        // live_state 갱신 (트랙 변경)
                        if let Some(ref live) = live_state {
                            let mut st = live.lock().unwrap();
                            st.scenario_name = camera.track.name.clone();
                            st.track_length = camera.track.total_length;
                            st.waypoints = camera.track.waypoints.clone();
                            st.crosswalks = camera.track.crosswalks.clone();
                            st.stop_lines = camera.track.stop_lines.clone();
                            st.traffic_lights = camera.track.traffic_lights.clone();
                            st.destination = Some(dest);
                            st.trip_no = trip_no;
                            st.trajectory.clear();
                            st.progress = 0.0;
                        }
                    }
                    None => {
                        // 이번 tick 은 실패 — 스로틀 0 유지하고 다음 tick 에 다시 시도.
                        // off_track_streak 만 0 으로 리셋해서 중단 직전까지 가지 않게.
                        off_track_streak = 0;
                        warn!("재라우팅 일시 실패 — 잠시 대기 후 재시도");
                    }
                }
            } else {
                // 단일 경로 모드 — 기존 동작
                if trip_ended {
                    info!("🏁 트랙 끝에 도달. t={:.1}s (tick {})", t_sec, tick);
                    break;
                }
                if give_up {
                    warn!("❌ 차량이 2초 이상 이탈 — 종료 (tick {})", tick);
                    break;
                }
            }
        }

        // 11) 실시간 모드: 한 tick 을 정확히 1/SIM_HZ 초에 맞춤 (187x → 1x).
        if live_mode {
            let elapsed = tick_start.elapsed();
            if elapsed < target_frame_dt {
                std::thread::sleep(target_frame_dt - elapsed);
            }
        }
    }

    // 8) 런 결과 저장 (매번 덮어쓰기)
    let csv_path = out.join("trajectory.csv");
    std::fs::write(&csv_path, &traj_csv)?;

    // 시나리오 메타(visualize 에서 쓰려고)
    let waypoints_json: Vec<[f32; 2]> = camera
        .track
        .waypoints
        .iter()
        .map(|(x, y)| [*x, *y])
        .collect();
    let meta = serde_json::json!({
        "scenario": camera.track.name,
        "scenario_path": scn_path.to_string_lossy(),
        "track_length_m": camera.track.total_length,
        "lane_width_m": camera.track.lane_width,
        "waypoints": waypoints_json,
    });
    std::fs::write(out.join("scenario_meta.json"), serde_json::to_string_pretty(&meta)?)?;

    info!("───────────────────────────────────────────────");
    info!("✅ Run #{} 완료.", run_no);
    info!("   시나리오:     {}", camera.track.name);
    info!("   총 주행 거리: {:.2} m", total_distance);
    let final_total = camera.track.total_length;
    info!(
        "   진행도:       {:.1}% ({:.1} / {:.1} m)  ·  trips: {}",
        final_progress * 100.0,
        final_progress * final_total,
        final_total,
        trip_no
    );
    {
        let p_snap = *pose.lock().unwrap();
        info!(
            "   최종 pose:    ({:+.2}, {:+.2}) heading {:+.1}°",
            p_snap.x,
            p_snap.y,
            p_snap.heading.to_degrees(),
        );
    }
    info!("   결과 폴더:    {}", out.display());
    info!("   궤적 CSV:     {}", csv_path.display());
    // 인시던트 요약 기록 (JSONL append + run_summary.json 덮어쓰기)
    let metrics = RunMetrics {
        sim_time_s: (last_tick + 1) as f32 * dt,
        total_distance_m: total_distance,
        final_progress,
        trips_completed: trip_no,
        ticks: last_tick + 1,
        scenario: camera.track.name.clone(),
        knobs: knobs_json(&lane_model_from_env()),
    };
    let _ = incident_logger.run_summary(&camera.track.name, run_no, &metrics);

    // 9) live_state: finished 표시
    if let Some(ref live) = live_state {
        let mut st = live.lock().unwrap();
        st.finished = true;
        st.finish_reason = Some(format!(
            "progress {:.1}% · 주행 {:.1}m",
            final_progress * 100.0,
            total_distance
        ));
    }

    // 10) live_mode 가 아니면 단일 실행으로 종료
    if !live_mode {
        break 'outer;
    }

    // 11) live_mode 후속: auto_cycle 이면 다음 시나리오로 자동 전환, 아니면 reset 대기
    if auto_cycle {
        let pause_s: f32 = std::env::var("SIM_CYCLE_PAUSE_S")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2.5);
        info!(
            "▶️  {:.1}초 후 다음 시나리오로 자동 전환 (웹에서 재시작/변경 가능)",
            pause_s
        );
        let start = Instant::now();
        let mut user_picked: Option<PathBuf> = None;
        while start.elapsed().as_secs_f32() < pause_s {
            std::thread::sleep(Duration::from_millis(100));
            let (requested, scen) = {
                let st = live_state.as_ref().unwrap().lock().unwrap();
                (st.reset_requested, st.requested_scenario.clone())
            };
            if requested {
                if let Some(s) = scen {
                    let p = PathBuf::from(&s);
                    if p.exists() {
                        user_picked = Some(p);
                    }
                }
                break;
            }
        }
        if let Some(p) = user_picked {
            scn_path = p;
            info!("🔄 사용자 선택 시나리오: {}", scn_path.display());
        } else {
            // 자동 advance — scenario_list 에서 다음 것
            if scenario_list.len() >= 2 {
                let cur_idx = scenario_list
                    .iter()
                    .position(|p| p == &scn_path)
                    .unwrap_or(0);
                let next_idx = (cur_idx + 1) % scenario_list.len();
                scn_path = scenario_list[next_idx].clone();
                info!(
                    "▶️  auto-cycle → {} ({}/{})",
                    scn_path.display(),
                    next_idx + 1,
                    scenario_list.len()
                );
            } else {
                info!("▶️  시나리오 단일 — 재시작");
            }
        }
    } else {
        info!("🌐 대시보드 유지 중 — 웹에서 '재시작' 또는 Ctrl+C");
        loop {
            std::thread::sleep(Duration::from_millis(200));
            let (requested, scen) = {
                let st = live_state.as_ref().unwrap().lock().unwrap();
                (st.reset_requested, st.requested_scenario.clone())
            };
            if requested {
                if let Some(s) = scen {
                    let p = PathBuf::from(&s);
                    if p.exists() {
                        scn_path = p;
                    } else {
                        warn!("요청된 시나리오 '{}' 없음 — 현재 '{}' 유지", s, scn_path.display());
                    }
                }
                break;
            }
        }
    }
    info!("🔄 재시작 — 새 run 준비");
    } // 'outer loop 끝

    Ok(())
}

fn init_logging() {
    use tracing_subscriber::{fmt, EnvFilter};
    fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_target(false)
        .compact()
        .init();
}
