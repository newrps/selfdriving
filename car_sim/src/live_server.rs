//! 🌐 실시간 웹 대시보드 서버 — `SIM_LIVE=1` 에서 활성화.
//!
//! 구조:
//!   - `LiveState` : sim 루프와 서버 스레드가 공유하는 `Arc<Mutex<…>>` 상태.
//!   - `start_server(state, port)` : blocking tiny_http 서버를 별도 스레드에 띄움.
//!   - 루트 `GET /` → 임베디드 HTML 대시보드 (단일 파일, Vanilla JS).
//!   - `GET /state.json` → 차량 자세·속도·조향 등 매 폴링 (30Hz).
//!   - `GET /frame.png` → 최신 좌 카메라 POV PNG.
//!   - `GET /track.json` → waypoints·트랙 정보 (1회 로드).
//!
//! 인코딩 비용:
//!   160×120 PNG 는 ~10KB, 인코딩 ~1ms. 30Hz 렌더·추론 안 막음.
//!   PNG 인코딩은 **요청받을 때** 만 함 (브라우저 폴링 속도에 pacing 됨).

use anyhow::Result;
use image::DynamicImage;
use std::io::Cursor;
use std::sync::{Arc, Mutex};
use std::thread;
use tiny_http::{Header, Method, Response, Server};

use crate::polyline_track::{CrosswalkSpec, StopLineSpec, TrafficLightSpec};
use crate::world::CarPose;

/// sim 루프와 서버가 공유하는 상태.
pub struct LiveState {
    // ── 시나리오 메타 (1회 고정) ─────────────────
    pub scenario_name: String,
    pub track_length: f32,
    pub lane_width: f32,
    pub waypoints: Vec<(f32, f32)>,
    pub background_roads: Vec<Vec<(f32, f32)>>,
    pub crosswalks: Vec<CrosswalkSpec>,
    pub stop_lines: Vec<StopLineSpec>,
    pub traffic_lights: Vec<TrafficLightSpec>,

    // ── 매 tick 업데이트 ──────────────────────────
    pub pose: CarPose,
    pub latest_left: Option<DynamicImage>,
    /// 매 tick 보행자 위치 (월드 좌표 m). 렌더용.
    pub pedestrians: Vec<(f32, f32)>,
    /// 택시 모드 현재 목적지 (x, y). None = 택시 off 이거나 도착 전.
    pub destination: Option<(f32, f32)>,
    /// 택시 모드 trip 번호. 지도 갱신 트리거.
    pub trip_no: u32,
    pub tick: u32,
    pub t_sec: f32,
    pub steering_pct: i8,
    pub throttle_pct: i8,
    pub lane_err: f32,
    pub on_track: bool,
    pub progress: f32,
    pub s_along: f32,

    // ── 누적 ─────────────────────────────────────
    /// 차량이 지나온 궤적. 메모리 폭주 방지 위해 ~2000 점으로 샘플링.
    pub trajectory: Vec<(f32, f32)>,
    pub finished: bool,
    pub finish_reason: Option<String>,

    // ── 제어 ─────────────────────────────────────
    /// 웹에서 POST /reset 으로 올린 재시작 요청. main 루프가 소비 후 false 로 클리어.
    pub reset_requested: bool,
    pub run_no: u32,
    /// 재시작 시 바꿀 시나리오(파일 경로 또는 이름). None = 동일 시나리오로 재시작.
    pub requested_scenario: Option<String>,
    /// 웹 드롭다운용 — 기동 시 scanned 된 시나리오 파일 목록 (파일 경로 문자열).
    pub available_scenarios: Vec<String>,
}

impl LiveState {
    pub fn new_empty() -> Self {
        Self {
            scenario_name: String::new(),
            track_length: 0.0,
            lane_width: 0.6,
            waypoints: Vec::new(),
            background_roads: Vec::new(),
            crosswalks: Vec::new(),
            stop_lines: Vec::new(),
            traffic_lights: Vec::new(),
            pose: CarPose::default(),
            latest_left: None,
            pedestrians: Vec::new(),
            destination: None,
            trip_no: 0,
            tick: 0,
            t_sec: 0.0,
            steering_pct: 0,
            throttle_pct: 0,
            lane_err: 0.0,
            on_track: true,
            progress: 0.0,
            s_along: 0.0,
            trajectory: Vec::with_capacity(2200),
            finished: false,
            finish_reason: None,
            reset_requested: false,
            run_no: 0,
            requested_scenario: None,
            available_scenarios: Vec::new(),
        }
    }
}

/// 서버 스레드 시작. 반환된 JoinHandle 은 main 이 drop 하면 자동으로 끝나지만,
/// 현재는 sim 완료 후에도 서버를 살려두려고 `std::mem::forget` 하는 호출도 있음.
pub fn start_server(
    state: Arc<Mutex<LiveState>>,
    port: u16,
) -> Result<thread::JoinHandle<()>> {
    let addr = format!("0.0.0.0:{}", port);
    let server = Server::http(&addr)
        .map_err(|e| anyhow::anyhow!("HTTP 서버 바인드 실패 {}: {}", addr, e))?;
    tracing::info!("🌐 실시간 대시보드: http://localhost:{}", port);

    let handle = thread::spawn(move || {
        for mut req in server.incoming_requests() {
            let url = req.url().to_string();
            let method = req.method().clone();
            // 경로와 쿼리 분리 (path 기반 라우팅).
            let path = url.split('?').next().unwrap_or("/").to_string();

            let res = match (&method, path.as_str()) {
                (Method::Get, "/") | (Method::Get, "/index.html") => serve_html(),
                (Method::Get, "/state.json") => serve_state(&state),
                (Method::Get, "/track.json") => serve_track(&state),
                (Method::Get, "/frame.png") => serve_frame(&state),
                (Method::Post, "/reset") => serve_reset(&state, &mut req),
                (Method::Get, _) => Response::from_string("not found").with_status_code(404).boxed(),
                _ => Response::from_string("method not allowed").with_status_code(405).boxed(),
            };
            let _ = req.respond(res);
        }
    });
    Ok(handle)
}

// ================================================================
// 라우트 핸들러
// ================================================================

fn serve_html() -> BoxedResponse {
    Response::from_string(DASHBOARD_HTML)
        .with_header(header("Content-Type", "text/html; charset=utf-8"))
        .boxed()
}

fn serve_state(state: &Arc<Mutex<LiveState>>) -> BoxedResponse {
    let s = state.lock().unwrap();
    let json = serde_json::json!({
        "tick": s.tick,
        "t_sec": s.t_sec,
        "x": s.pose.x,
        "y": s.pose.y,
        "heading_deg": s.pose.heading.to_degrees(),
        "speed": s.pose.speed,
        "steering_pct": s.steering_pct,
        "throttle_pct": s.throttle_pct,
        "lane_err": s.lane_err,
        "on_track": s.on_track,
        "progress": s.progress,
        "s_along": s.s_along,
        "trajectory": s.trajectory,
        "pedestrians": s.pedestrians,
        "destination": s.destination,
        "trip_no": s.trip_no,
        "finished": s.finished,
        "finish_reason": s.finish_reason,
        "run_no": s.run_no,
    });
    Response::from_string(json.to_string())
        .with_header(header("Content-Type", "application/json"))
        .with_header(header("Cache-Control", "no-store"))
        .boxed()
}

fn serve_track(state: &Arc<Mutex<LiveState>>) -> BoxedResponse {
    let s = state.lock().unwrap();
    let json = serde_json::json!({
        "scenario": s.scenario_name,
        "track_length": s.track_length,
        "lane_width": s.lane_width,
        "waypoints": s.waypoints,
        "background_roads": s.background_roads,
        "crosswalks": s.crosswalks,
        "stop_lines": s.stop_lines,
        "traffic_lights": s.traffic_lights,
        "available_scenarios": s.available_scenarios,
        "run_no": s.run_no,
    });
    Response::from_string(json.to_string())
        .with_header(header("Content-Type", "application/json"))
        .with_header(header("Cache-Control", "no-store"))
        .boxed()
}

fn serve_reset(
    state: &Arc<Mutex<LiveState>>,
    req: &mut tiny_http::Request,
) -> BoxedResponse {
    // 바디는 선택 — JSON {"scenario":"<path>"} 또는 비어 있으면 동일 시나리오 재시작.
    let mut body = String::new();
    let _ = req.as_reader().read_to_string(&mut body);
    let requested_scenario: Option<String> = if body.trim().is_empty() {
        None
    } else {
        serde_json::from_str::<serde_json::Value>(&body)
            .ok()
            .and_then(|v| v.get("scenario").and_then(|s| s.as_str()).map(|s| s.to_string()))
            .filter(|s| !s.is_empty())
    };
    {
        let mut s = state.lock().unwrap();
        s.reset_requested = true;
        s.requested_scenario = requested_scenario.clone();
    }
    tracing::info!("🔄 /reset 수신 — scenario={:?}", requested_scenario);
    Response::from_string("{\"ok\":true}")
        .with_header(header("Content-Type", "application/json"))
        .boxed()
}

fn serve_frame(state: &Arc<Mutex<LiveState>>) -> BoxedResponse {
    // 이미지는 lock 을 짧게 — 클론 뽑고 unlock 한 뒤 인코딩.
    let img_opt = {
        let s = state.lock().unwrap();
        s.latest_left.clone()
    };
    match img_opt {
        Some(img) => {
            let mut buf: Vec<u8> = Vec::with_capacity(16 * 1024);
            if let Err(e) = img.write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png) {
                return Response::from_string(format!("encode err: {}", e))
                    .with_status_code(500)
                    .boxed();
            }
            Response::from_data(buf)
                .with_header(header("Content-Type", "image/png"))
                .with_header(header("Cache-Control", "no-store"))
                .boxed()
        }
        None => Response::from_string("no frame yet")
            .with_status_code(503)
            .boxed(),
    }
}

// ================================================================
// 유틸
// ================================================================

// tiny_http 의 `Response<R>` 은 R 이 달라 타입이 전부 다름. match 로 리턴하려면
// `boxed()` (inherent 메서드) 로 R 을 Box<dyn Read + Send> 로 통일시킨다.
type BoxedResponse = Response<Box<dyn std::io::Read + Send + 'static>>;

fn header(k: &str, v: &str) -> Header {
    Header::from_bytes(k.as_bytes(), v.as_bytes()).expect("header")
}

// ================================================================
// 임베디드 HTML 대시보드
// ================================================================

const DASHBOARD_HTML: &str = r##"<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>🚗 자율주행 실시간 대시보드</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; background: #0b0d12; color: #e8eaed; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif; }
  h1 { margin: 0; padding: 14px 20px; font-size: 18px; border-bottom: 1px solid #222; background: #12151c; display: flex; justify-content: space-between; align-items: center; gap: 12px; }
  h1 .right { display: flex; align-items: center; gap: 10px; }
  h1 .badge { font-size: 12px; padding: 3px 8px; border-radius: 12px; background: #2a6e3f; }
  h1 .badge.off { background: #6e2a2a; }
  h1 select, h1 button { font-size: 13px; padding: 6px 10px; border-radius: 6px; border: 1px solid #2a3040; background: #1a1f28; color: #e8eaed; cursor: pointer; }
  h1 select:hover, h1 button:hover { background: #232a36; }
  h1 button.primary { background: #2a6e3f; border-color: #2a6e3f; }
  h1 button.primary:hover { background: #348a4f; }
  .grid { display: grid; grid-template-columns: 1.4fr 1fr; gap: 16px; padding: 16px; }
  .panel { background: #14181f; border: 1px solid #1f242c; border-radius: 10px; padding: 14px; }
  .panel h2 { margin: 0 0 10px; font-size: 13px; color: #9aa0a6; font-weight: 600; letter-spacing: 0.5px; text-transform: uppercase; }
  #map { width: 100%; height: 560px; background: #090b0f; display: block; border-radius: 6px; }
  #pov { width: 100%; image-rendering: pixelated; background: #000; border-radius: 6px; }
  .stats { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px 18px; }
  .stat { display: flex; flex-direction: column; }
  .stat .k { font-size: 11px; color: #9aa0a6; letter-spacing: 0.3px; text-transform: uppercase; }
  .stat .v { font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; }
  .bar { height: 8px; background: #1e232c; border-radius: 4px; margin-top: 4px; overflow: hidden; position: relative; }
  .bar .fill { height: 100%; background: linear-gradient(90deg, #4285f4, #34d399); border-radius: 4px; transition: width 80ms linear; }
  .bar.signed { background: #1e232c; }
  .bar.signed .fill { background: #4285f4; position: absolute; top: 0; }
  .steer { display: flex; align-items: center; gap: 8px; }
  .steer .deg { font-size: 22px; font-weight: 600; min-width: 72px; }
  .steer svg { flex-shrink: 0; }
  .wheel { transition: transform 80ms linear; transform-origin: 40px 40px; }
  .throttle-bar { display: flex; align-items: center; gap: 8px; }
  .throttle-bar .val { min-width: 54px; font-size: 20px; font-weight: 600; }
  .throttle-bar .bar { flex: 1; }
  #progress { height: 12px; }
  small.muted { color: #9aa0a6; }
</style>
</head>
<body>
  <h1>
    <span>🚗 자율주행 실시간 대시보드</span>
    <div class="right">
      <select id="scenario-select" title="재시작 시 사용할 시나리오"></select>
      <button id="restart-btn" class="primary">🔄 재시작</button>
      <span id="status" class="badge">연결중…</span>
    </div>
  </h1>
  <div class="grid">
    <div class="panel" style="grid-row: span 2;">
      <h2>🗺️ 트랙 & 궤적 <small class="muted" id="scenario"></small></h2>
      <canvas id="map" width="900" height="560"></canvas>
    </div>

    <div class="panel">
      <h2>👁️ 좌 카메라 POV <small class="muted">160×120 (업스케일)</small></h2>
      <img id="pov" src="/frame.png" alt="POV">
    </div>

    <div class="panel">
      <h2>📊 상태</h2>
      <div class="stats">
        <div class="stat"><span class="k">진행도</span>
          <span class="v" id="s-progress">0%</span>
          <div class="bar"><div class="fill" id="progress-fill" style="width:0%"></div></div>
        </div>
        <div class="stat"><span class="k">아크 길이</span>
          <span class="v" id="s-along">0.0 m</span>
          <span style="font-size:12px;color:#9aa0a6" id="track-len"></span>
        </div>
        <div class="stat"><span class="k">속도</span>
          <span class="v" id="s-speed">0.00 m/s</span>
        </div>
        <div class="stat"><span class="k">경과</span>
          <span class="v" id="s-time">0.0 s</span>
          <span style="font-size:12px;color:#9aa0a6" id="tick-n"></span>
        </div>
        <div class="stat" style="grid-column: span 2;"><span class="k">조향 명령</span>
          <div class="steer">
            <svg width="80" height="80" viewBox="0 0 80 80">
              <circle cx="40" cy="40" r="34" fill="none" stroke="#2a3040" stroke-width="3"/>
              <g class="wheel" id="wheel">
                <line x1="40" y1="6" x2="40" y2="74" stroke="#9aa0a6" stroke-width="3"/>
                <line x1="6" y1="40" x2="74" y2="40" stroke="#4285f4" stroke-width="5" stroke-linecap="round"/>
              </g>
            </svg>
            <span class="deg" id="s-steer">0%</span>
          </div>
        </div>
        <div class="stat" style="grid-column: span 2;"><span class="k">스로틀</span>
          <div class="throttle-bar">
            <span class="val" id="s-throttle">0%</span>
            <div class="bar"><div class="fill" id="throttle-fill" style="width:0%"></div></div>
          </div>
        </div>
        <div class="stat" style="grid-column: span 2;"><span class="k">차선 오차 (왼+ / 오-)</span>
          <span class="v" id="s-laneerr">0.00 m</span>
          <div class="bar signed"><div class="fill" id="laneerr-fill" style="left:50%; width:0%"></div></div>
        </div>
      </div>
    </div>
  </div>

<script>
(function() {
  const canvas = document.getElementById('map');
  const ctx = canvas.getContext('2d');
  const pov = document.getElementById('pov');
  const statusBadge = document.getElementById('status');

  let track = null;
  let bbox = null;
  let lastStateFetch = 0;
  let lastRunNo = -1;
  let lastTripNo = -1;
  let cumS = null; // 누적 아크길이 (waypoint 별) — s 쿼리용

  function computeCumS() {
    cumS = [0];
    for (let i = 1; i < track.waypoints.length; i++) {
      const [x0, y0] = track.waypoints[i-1];
      const [x1, y1] = track.waypoints[i];
      const dx = x1 - x0, dy = y1 - y0;
      cumS.push(cumS[i-1] + Math.sqrt(dx*dx + dy*dy));
    }
  }

  function segForS(s) {
    // cumS 의 i 중 cumS[i] <= s 인 가장 큰 i
    if (!cumS || cumS.length < 2) return 0;
    s = Math.max(0, Math.min(s, cumS[cumS.length-1]));
    let lo = 0, hi = cumS.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (cumS[mid] <= s) lo = mid; else hi = mid;
    }
    return Math.min(lo, track.waypoints.length - 2);
  }

  function sToPoint(s) {
    const i = segForS(s);
    const [x0, y0] = track.waypoints[i];
    const [x1, y1] = track.waypoints[i+1];
    const segLen = cumS[i+1] - cumS[i];
    const t = segLen > 0 ? (s - cumS[i]) / segLen : 0;
    return [x0 + t*(x1-x0), y0 + t*(y1-y0)];
  }

  function sToTangent(s) {
    const i = segForS(s);
    const [x0, y0] = track.waypoints[i];
    const [x1, y1] = track.waypoints[i+1];
    const dx = x1 - x0, dy = y1 - y0;
    const L = Math.max(1e-9, Math.sqrt(dx*dx + dy*dy));
    return [dx/L, dy/L];
  }

  // 지도 좌표에서의 (단위 월드벡터 → 화면벡터) — 균일 스케일이니 한 방향 스케일로 충분.
  function worldDirToScreen(tx, ty) {
    const w = canvas.width, h = canvas.height;
    const wx = bbox.maxX - bbox.minX;
    const wy = bbox.maxY - bbox.minY;
    const scale = Math.min(w / wx, h / wy);
    // y 는 화면에서 뒤집힘.
    return [tx * scale, -ty * scale];
  }

  function drawCrosswalk(cw) {
    const halfW = cw.width * 0.5;
    const [cx, cy] = sToPoint(cw.s);
    const [tx, ty] = sToTangent(cw.s);
    // 지면에서 도로 폭 = lane_width, 진행방향 폭 = cw.width
    // 얼룩말 줄무늬: 진행방향으로 stripe+gap 주기 = cw.width / 7, stripe = period/2
    const nStripes = 7;
    const period = cw.width / nStripes;
    const stripeW = period * 0.5;
    const hwLane = (track.lane_width || 0.6) * 0.5;
    // 좌우 법선 (왼쪽) = (-ty, tx)
    for (let k = 0; k < nStripes; k++) {
      const sA = cw.s - halfW + k * period;
      const sB = sA + stripeW;
      // 각 stripe 의 네 꼭짓점 (월드) → 화면 폴리곤
      const corners = [
        [cx + (sA - cw.s)*tx - hwLane*ty, cy + (sA - cw.s)*ty + hwLane*tx],
        [cx + (sB - cw.s)*tx - hwLane*ty, cy + (sB - cw.s)*ty + hwLane*tx],
        [cx + (sB - cw.s)*tx + hwLane*ty, cy + (sB - cw.s)*ty - hwLane*tx],
        [cx + (sA - cw.s)*tx + hwLane*ty, cy + (sA - cw.s)*ty - hwLane*tx],
      ];
      ctx.fillStyle = 'rgba(240, 240, 240, 0.95)';
      ctx.beginPath();
      corners.forEach(([wx, wy], i) => {
        const [sx, sy] = worldToScreen(wx, wy);
        if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      });
      ctx.closePath();
      ctx.fill();
    }
  }

  function trafficLightColorAt(tl, t) {
    const period = Math.max(0.1, (tl.green_s||0) + (tl.yellow_s||0) + (tl.red_s||0));
    const phase = ((t + (tl.offset_s||0)) % period + period) % period;
    if (phase < tl.green_s) return 'green';
    if (phase < tl.green_s + tl.yellow_s) return 'yellow';
    return 'red';
  }

  function drawTrafficLight(tl, t) {
    const color = trafficLightColorAt(tl, t);
    const [cx, cy] = sToPoint(tl.s);
    const [tx, ty] = sToTangent(tl.s);
    // 도로 오른쪽 바깥으로 offset = lane_hw + 0.1
    const off = (track.lane_width || 0.6) * 0.5 + 0.12;
    const wx = cx + off * ty;  // 오른쪽 법선 = (ty, -tx)
    const wy = cy - off * tx;
    const [sx, sy] = worldToScreen(wx, wy);
    // 신호등 박스: 세로 3등 (적-황-녹)
    const boxW = 10, boxH = 24;
    ctx.fillStyle = '#222';
    ctx.fillRect(sx - boxW/2, sy - boxH/2, boxW, boxH);
    ctx.strokeStyle = '#555';
    ctx.lineWidth = 1;
    ctx.strokeRect(sx - boxW/2, sy - boxH/2, boxW, boxH);
    const lamps = [
      { y: sy - boxH/2 + 4,      on: color === 'red',    on_col: '#ff5050', off_col: '#3a1a1a' },
      { y: sy,                   on: color === 'yellow', on_col: '#ffd74a', off_col: '#3a301a' },
      { y: sy + boxH/2 - 4,      on: color === 'green',  on_col: '#4ad27a', off_col: '#1a3a25' },
    ];
    for (const lamp of lamps) {
      ctx.fillStyle = lamp.on ? lamp.on_col : lamp.off_col;
      ctx.beginPath();
      ctx.arc(sx, lamp.y, 3, 0, Math.PI*2);
      ctx.fill();
    }
  }

  function drawStopLine(sl) {
    const [cx, cy] = sToPoint(sl.s);
    const [tx, ty] = sToTangent(sl.s);
    const half = (sl.thickness || 0.2) * 0.5;
    const hwLane = (track.lane_width || 0.6) * 0.5;
    const corners = [
      [cx - half*tx - hwLane*ty, cy - half*ty + hwLane*tx],
      [cx + half*tx - hwLane*ty, cy + half*ty + hwLane*tx],
      [cx + half*tx + hwLane*ty, cy + half*ty - hwLane*tx],
      [cx - half*tx + hwLane*ty, cy - half*ty - hwLane*tx],
    ];
    ctx.fillStyle = '#f3f3f3';
    ctx.beginPath();
    corners.forEach(([wx, wy], i) => {
      const [sx, sy] = worldToScreen(wx, wy);
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    });
    ctx.closePath();
    ctx.fill();
  }

  // ── 트랙 로드 (시나리오 바뀔 때마다) ───────────────
  async function loadTrack() {
    try {
      const r = await fetch('/track.json');
      track = await r.json();
      document.getElementById('scenario').textContent = ' · ' + track.scenario;
      document.getElementById('track-len').textContent = track.track_length.toFixed(1) + ' m 총 길이';
      lastRunNo = track.run_no ?? 0;
      computeCumS();

      // 시나리오 드롭다운 옵션 채움 (한 번만 — 목록은 서버 기동 시 고정)
      const sel = document.getElementById('scenario-select');
      if (sel.options.length === 0 && Array.isArray(track.available_scenarios)) {
        for (const p of track.available_scenarios) {
          const opt = document.createElement('option');
          opt.value = p;
          // 파일명만 표시 (full path 는 hover title)
          opt.textContent = p.split('/').pop().replace(/\.json$/, '');
          opt.title = p;
          sel.appendChild(opt);
        }
        // 현재 시나리오로 pre-select (가능하면 이름 매칭)
        for (const opt of sel.options) {
          if (opt.value.includes(track.scenario) || opt.textContent === track.scenario) {
            sel.value = opt.value;
            break;
          }
        }
      }

      // bbox 계산 — 주행 경로 + 배경 도로 모두 포함
      let minX=Infinity, minY=Infinity, maxX=-Infinity, maxY=-Infinity;
      const acc = ([x, y]) => {
        if (x<minX)minX=x; if (x>maxX)maxX=x;
        if (y<minY)minY=y; if (y>maxY)maxY=y;
      };
      track.waypoints.forEach(acc);
      if (Array.isArray(track.background_roads)) {
        for (const road of track.background_roads) {
          for (const p of road) acc(p);
        }
      }
      const padX = (maxX-minX)*0.05 + 2;
      const padY = (maxY-minY)*0.05 + 2;
      bbox = { minX:minX-padX, maxX:maxX+padX, minY:minY-padY, maxY:maxY+padY };
      draw(null);
    } catch(e) {
      console.error(e);
      setTimeout(loadTrack, 1000);
    }
  }

  // ── 재시작 버튼 ─────────────────────────────────
  document.getElementById('restart-btn').addEventListener('click', async () => {
    const sel = document.getElementById('scenario-select');
    const scenario = sel.value || '';
    const btn = document.getElementById('restart-btn');
    btn.disabled = true;
    btn.textContent = '⏳ 재시작 중…';
    try {
      await fetch('/reset', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ scenario }),
      });
      // 서버가 run_no 증가 + 시나리오 갱신 → pollState 에서 감지해 loadTrack 호출.
    } catch(e) {
      console.error(e);
    }
    setTimeout(() => {
      btn.disabled = false;
      btn.textContent = '🔄 재시작';
    }, 800);
  });

  function worldToScreen(x, y) {
    const w = canvas.width, h = canvas.height;
    const wx = bbox.maxX - bbox.minX;
    const wy = bbox.maxY - bbox.minY;
    // 균일 스케일 (px/m 동일) — 비등방 스케일을 쓰면 heading 이 화면 경로 방향과 어긋남.
    const scale = Math.min(w / wx, h / wy);
    const offX = (w - wx * scale) * 0.5;
    const offY = (h - wy * scale) * 0.5;
    const sx = offX + (x - bbox.minX) * scale;
    // y 축 뒤집기: 월드 +y=북(위) → 화면 위
    const sy = h - offY - (y - bbox.minY) * scale;
    return [sx, sy];
  }

  // ── 지도 + 궤적 + 차량 ─────────────────────────
  function draw(state) {
    if (!track || !bbox) return;
    const w = canvas.width, h = canvas.height;

    // 배경
    ctx.fillStyle = '#090b0f';
    ctx.fillRect(0, 0, w, h);

    // 도로 폭 = lane_width. 화면 스케일은 균일 → 같은 scale 사용.
    const worldScale = Math.min(w / (bbox.maxX - bbox.minX), h / (bbox.maxY - bbox.minY));
    const roadPx = Math.max(8, (track.lane_width || 0.6) * worldScale);
    const bgRoadPx = Math.max(3, roadPx * 0.6);

    // 배경 도로망 (OSM 모든 ways) — 어둡고 얇게
    if (Array.isArray(track.background_roads) && track.background_roads.length > 0) {
      ctx.strokeStyle = '#1f2731';
      ctx.lineWidth = bgRoadPx;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      for (const road of track.background_roads) {
        if (road.length < 2) continue;
        ctx.beginPath();
        road.forEach(([x, y], i) => {
          const [sx, sy] = worldToScreen(x, y);
          if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
        });
        ctx.stroke();
      }
      // 배경 도로 가장자리 얇은 라인 (도로 윤곽 느낌)
      ctx.strokeStyle = '#2d3846';
      ctx.lineWidth = 1;
      for (const road of track.background_roads) {
        if (road.length < 2) continue;
        ctx.beginPath();
        road.forEach(([x, y], i) => {
          const [sx, sy] = worldToScreen(x, y);
          if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
        });
        ctx.stroke();
      }
    }

    // 주행 경로: 아스팔트 → 파란 오버레이(현재 trip 계획 경로) → 노란 중심선.
    // 파란 오버레이는 택시 모드에서 "이번 trip 의 지시된 길" 을 시각화.
    // 배경 도로망과 확연히 구분되게 밝고 두껍게.
    ctx.strokeStyle = '#3a4556';
    ctx.lineWidth = roadPx;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    track.waypoints.forEach(([x, y], i) => {
      const [sx, sy] = worldToScreen(x, y);
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    });
    ctx.stroke();

    // 파란 계획 경로 오버레이 — trip 바뀔 때마다 새로 그려짐
    ctx.strokeStyle = 'rgba(96, 165, 250, 0.65)';
    ctx.lineWidth = Math.max(4, roadPx * 0.5);
    ctx.stroke();

    // 진행 방향 화살표 — 차가 어느 방향으로 운전해야 하는지 한눈에 보이게
    ctx.fillStyle = 'rgba(147, 197, 253, 0.85)';
    const arrowEvery = Math.max(3, Math.floor(track.waypoints.length / 12));
    for (let i = 1; i < track.waypoints.length; i += arrowEvery) {
      const [x0, y0] = track.waypoints[i-1];
      const [x1, y1] = track.waypoints[i];
      const [sx0, sy0] = worldToScreen(x0, y0);
      const [sx1, sy1] = worldToScreen(x1, y1);
      const dx = sx1 - sx0, dy = sy1 - sy0;
      const len = Math.hypot(dx, dy);
      if (len < 8) continue;
      const ux = dx / len, uy = dy / len;
      const cx = (sx0 + sx1) * 0.5, cy = (sy0 + sy1) * 0.5;
      const size = 6;
      ctx.beginPath();
      ctx.moveTo(cx + ux*size, cy + uy*size);
      ctx.lineTo(cx - ux*size*0.5 - uy*size*0.6, cy - uy*size*0.5 + ux*size*0.6);
      ctx.lineTo(cx - ux*size*0.5 + uy*size*0.6, cy - uy*size*0.5 - ux*size*0.6);
      ctx.closePath();
      ctx.fill();
    }

    // 주행 경로 중심선 (얇은 노란 dashed)
    ctx.strokeStyle = '#f1c40f';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 6]);
    ctx.stroke();
    ctx.setLineDash([]);

    // waypoint 점
    ctx.fillStyle = '#4a5566';
    track.waypoints.forEach(([x, y]) => {
      const [sx, sy] = worldToScreen(x, y);
      ctx.beginPath();
      ctx.arc(sx, sy, 3, 0, Math.PI*2);
      ctx.fill();
    });

    // ── 횡단보도 (얼룩말 줄무늬) ───────────────────
    if (Array.isArray(track.crosswalks)) {
      for (const cw of track.crosswalks) {
        drawCrosswalk(cw);
      }
    }
    // ── 정지선 ─────────────────────────────────
    if (Array.isArray(track.stop_lines)) {
      for (const sl of track.stop_lines) {
        drawStopLine(sl);
      }
    }
    // ── 신호등 (현재 색) ───────────────────────
    if (Array.isArray(track.traffic_lights) && state) {
      for (const tl of track.traffic_lights) {
        drawTrafficLight(tl, state.t_sec || 0);
      }
    }

    if (!state) return;

    // 궤적
    if (state.trajectory && state.trajectory.length > 1) {
      ctx.strokeStyle = state.on_track ? '#34d399' : '#ef4444';
      ctx.lineWidth = 3;
      ctx.beginPath();
      state.trajectory.forEach(([x, y], i) => {
        const [sx, sy] = worldToScreen(x, y);
        if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
    }

    // 목적지 핀 (택시 모드)
    if (state.destination) {
      const [dx, dy] = state.destination;
      const [sx, sy] = worldToScreen(dx, dy);
      // 외곽 펄스
      const pulse = 8 + 4 * Math.sin(performance.now() / 250);
      ctx.fillStyle = 'rgba(239, 68, 68, 0.28)';
      ctx.beginPath();
      ctx.arc(sx, sy, pulse, 0, Math.PI*2);
      ctx.fill();
      // 중앙 점
      ctx.fillStyle = '#ef4444';
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(sx, sy, 5, 0, Math.PI*2);
      ctx.fill();
      ctx.stroke();
    }

    // 보행자 (작은 원 + 주황색)
    if (state.pedestrians && state.pedestrians.length > 0) {
      ctx.fillStyle = '#fb923c';
      ctx.strokeStyle = '#1f1a14';
      ctx.lineWidth = 1;
      for (const [x, y] of state.pedestrians) {
        const [sx, sy] = worldToScreen(x, y);
        ctx.beginPath();
        ctx.arc(sx, sy, 4, 0, Math.PI*2);
        ctx.fill();
        ctx.stroke();
      }
    }

    // 차량 (삼각형, heading 방향)
    const [cx, cy] = worldToScreen(state.x, state.y);
    const hRad = state.heading_deg * Math.PI / 180;
    ctx.save();
    ctx.translate(cx, cy);
    // 화면 y 뒤집힘 보정: rotate 에 -hRad 사용 (+x 세계 오른쪽 = 화면 오른쪽, +y 세계 위 = 화면 위)
    ctx.rotate(-hRad);
    ctx.fillStyle = state.on_track ? '#4285f4' : '#ef4444';
    ctx.beginPath();
    ctx.moveTo(12, 0);
    ctx.lineTo(-8, 6);
    ctx.lineTo(-8, -6);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // 차량 테두리 (흰 윤곽)
    ctx.strokeStyle = 'white';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, 11, 0, Math.PI*2);
    ctx.stroke();
  }

  // ── 스탯 업데이트 ─────────────────────────────
  function updateStats(s) {
    document.getElementById('s-progress').textContent = (s.progress*100).toFixed(1) + '%';
    document.getElementById('progress-fill').style.width = (s.progress*100) + '%';
    document.getElementById('s-along').textContent = s.s_along.toFixed(1) + ' m';
    document.getElementById('s-speed').textContent = s.speed.toFixed(2) + ' m/s';
    document.getElementById('s-time').textContent = s.t_sec.toFixed(1) + ' s';
    document.getElementById('tick-n').textContent = 'tick ' + s.tick;
    document.getElementById('s-steer').textContent = (s.steering_pct>=0?'+':'') + s.steering_pct + '%';
    // 명령 부호: 음수=좌회전 → 바퀴 음수각으로 돌림
    document.getElementById('wheel').setAttribute('transform', 'rotate('+(s.steering_pct*0.9)+' 40 40)');
    document.getElementById('s-throttle').textContent = (s.throttle_pct>=0?'+':'') + s.throttle_pct + '%';
    document.getElementById('throttle-fill').style.width = Math.max(0, s.throttle_pct) + '%';
    document.getElementById('s-laneerr').textContent = (s.lane_err>=0?'+':'') + s.lane_err.toFixed(3) + ' m';
    // signed bar: center = 50%, offset by err
    const errFrac = Math.max(-1, Math.min(1, s.lane_err / 0.3)); // ±30cm fullscale
    const errEl = document.getElementById('laneerr-fill');
    if (errFrac >= 0) {
      errEl.style.left = (50 - errFrac*50) + '%';
      errEl.style.width = (errFrac*50) + '%';
      errEl.style.background = '#4285f4';
    } else {
      errEl.style.left = '50%';
      errEl.style.width = (-errFrac*50) + '%';
      errEl.style.background = '#f4a742';
    }

    const tripLabel = (s.trip_no && s.trip_no > 0) ? ` · Trip #${s.trip_no}` : '';
    if (s.finished) {
      statusBadge.textContent = '완료 · ' + (s.finish_reason||'');
      statusBadge.className = 'badge';
    } else if (!s.on_track) {
      statusBadge.textContent = '이탈' + tripLabel;
      statusBadge.className = 'badge off';
    } else {
      statusBadge.textContent = '주행중' + tripLabel;
      statusBadge.className = 'badge';
    }
  }

  // ── 상태 폴링 (50ms → 20Hz) ───────────────────
  async function pollState() {
    try {
      const r = await fetch('/state.json');
      const s = await r.json();
      // run 번호 또는 trip 번호가 바뀌었으면 경로/트랙 다시 로드
      if (typeof s.run_no === 'number' && s.run_no !== lastRunNo) {
        lastRunNo = s.run_no;
        lastTripNo = -1;
        await loadTrack();
      } else if (typeof s.trip_no === 'number' && s.trip_no !== lastTripNo) {
        lastTripNo = s.trip_no;
        await loadTrack();
      }
      updateStats(s);
      draw(s);
    } catch(e) {
      statusBadge.textContent = '연결끊김';
      statusBadge.className = 'badge off';
    }
  }

  // ── POV 영상 갱신 (100ms → 10Hz) ──────────────
  function refreshPov() {
    pov.src = '/frame.png?t=' + Date.now();
  }

  loadTrack();
  setInterval(pollState, 50);
  setInterval(refreshPov, 100);
})();
</script>
</body>
</html>
"##;
