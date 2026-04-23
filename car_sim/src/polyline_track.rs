//! 폴리라인 기반 트랙.
//!
//! waypoint 리스트를 받아 세그먼트별 접선/법선/누적 아크길이를 계산해두고,
//! 월드 점에 대한 "가장 가까운 중심선 점", "부호 있는 측방거리", "진행도" 를
//! 빠르게 질의할 수 있게 합니다.
//!
//! **Python `polyline_track.py` 와 완전히 동일한 수식** 을 씁니다 (검증된 레퍼런스).
//!
//! 좌표 변환 정책:
//!   - 시나리오 JSON 이 `"waypoints_are_local_m": true` 면 waypoints 를 이미 시뮬 미터로 해석.
//!   - 아니면 WGS84 (lon°, lat°) 로 해석 → 첫 점 기준 equirectangular 근사로 로컬 미터 → `scale_m_per_km` 적용.

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// 2D 점 (시뮬 좌표계 미터).
pub type Point2 = (f32, f32);

#[derive(Debug, Deserialize)]
struct Scenario {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    #[allow(dead_code)] // JSON 에 메모 용으로만 둠 — 코드에서 읽지는 않음
    description: Option<String>,
    /// 시뮬 m / 실거리 km. 1.5 면 실 1km = 1.5 시뮬m.
    #[serde(default = "default_scale")]
    scale_m_per_km: f64,
    /// true 면 waypoints 를 이미 로컬 미터로 해석 (scale/위경도 변환 무시).
    #[serde(default)]
    waypoints_are_local_m: bool,
    /// (lon, lat, [optional name]) 또는 (x_m, y_m, [optional name]).
    waypoints: Vec<Vec<serde_json::Value>>,
    /// 배경 도로망 (OSM 같은 임포트에서 ways 여러 개). 각 원소는 [[lon, lat], ...].
    /// 주행 로직엔 쓰이지 않고 지도 렌더 전용. waypoints 와 같은 좌표계 가정.
    #[serde(default)]
    roads: Vec<Vec<Vec<serde_json::Value>>>,
    #[serde(default)]
    lane_width: Option<f32>,
    #[serde(default)]
    crosswalks: Vec<CrosswalkSpec>,
    #[serde(default)]
    stop_lines: Vec<StopLineSpec>,
    #[serde(default)]
    traffic_lights: Vec<TrafficLightSpec>,
}
fn default_scale() -> f64 {
    1.0
}
fn default_crosswalk_width() -> f32 {
    1.0
}
fn default_stop_hold_s() -> f32 {
    2.0
}
fn default_stop_thickness() -> f32 {
    0.2
}
fn default_green_s() -> f32 {
    5.0
}
fn default_yellow_s() -> f32 {
    1.5
}
fn default_red_s() -> f32 {
    3.5
}
fn default_light_height() -> f32 {
    0.6
}

/// 시나리오 JSON 입력 — 아크길이 s(m) 기준 횡단보도 한 개.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CrosswalkSpec {
    /// 트랙 중심선 아크길이 (미터, 트랙 시작점 기준).
    pub s: f32,
    /// 도로 진행 방향으로의 폭 (m). 예) 실제 3m → 1/10 스케일 0.3m.
    #[serde(default = "default_crosswalk_width")]
    pub width: f32,
}

/// 시나리오 JSON 입력 — 아크길이 s(m) 기준 정지선 한 개.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StopLineSpec {
    /// 트랙 중심선 아크길이 (미터).
    pub s: f32,
    /// 차량이 정지선에 멈춰 있어야 할 시간(초). 0 이면 통과.
    #[serde(default = "default_stop_hold_s")]
    pub hold_s: f32,
    /// 정지선 두께(진행 방향, m). 시각 렌더용.
    #[serde(default = "default_stop_thickness")]
    pub thickness: f32,
}

/// 신호등. 주기 = green + yellow + red. `t_start_s` 위상 오프셋 으로 서로 다른 주기 가능.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TrafficLightSpec {
    /// 정지 위치 (트랙 아크길이). 빨간불에서 차가 여기 멈춤.
    pub s: f32,
    #[serde(default = "default_green_s")]
    pub green_s: f32,
    #[serde(default = "default_yellow_s")]
    pub yellow_s: f32,
    #[serde(default = "default_red_s")]
    pub red_s: f32,
    /// 시뮬 t=0 시점의 위상 (초). 여러 신호등을 서로 어긋나게 배치하려고.
    #[serde(default)]
    pub offset_s: f32,
    /// 지면 기준 신호등 박스 높이 (m, POV 렌더용). 1/10 스케일이면 0.6 이 실제 6m 폴 상단.
    #[serde(default = "default_light_height")]
    pub pole_height: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightColor {
    Green,
    Yellow,
    Red,
}

/// POI 들 (crosswalk/stop/traffic_light) 을 월드 좌표로 보관 — 택시 모드에서 매 trip 폴리라인 바뀌어도
/// 그대로 재매핑 가능. 시나리오 로딩 시 한 번 원 폴리라인 기준으로 계산해 둔다.
#[derive(Debug, Clone, Default)]
pub struct WorldPois {
    pub crosswalks: Vec<(Point2, f32)>,             // (world xy, width)
    pub stop_lines: Vec<(Point2, StopLineSpec)>,
    pub traffic_lights: Vec<(Point2, TrafficLightSpec)>,
}

impl WorldPois {
    pub fn from_track(track: &PolylineTrack) -> Self {
        Self {
            crosswalks: track
                .crosswalks
                .iter()
                .map(|c| (track.s_to_point(c.s), c.width))
                .collect(),
            stop_lines: track
                .stop_lines
                .iter()
                .map(|s| (track.s_to_point(s.s), s.clone()))
                .collect(),
            traffic_lights: track
                .traffic_lights
                .iter()
                .map(|t| (track.s_to_point(t.s), t.clone()))
                .collect(),
        }
    }

    /// 주어진 폴리라인에 대해 POI 를 s 기반으로 재매핑. 차선폭 범위 안에 떨어지는 것만 포함.
    pub fn remap_for(&self, track: &mut PolylineTrack) {
        let max_perp = track.lane_hw * 2.0;
        let mut cws = Vec::new();
        for ((x, y), width) in &self.crosswalks {
            let (_, _, perp, s) = track.closest_point(*x, *y);
            if perp.abs() <= max_perp {
                cws.push(CrosswalkSpec { s, width: *width });
            }
        }
        cws.sort_by(|a, b| a.s.partial_cmp(&b.s).unwrap_or(std::cmp::Ordering::Equal));
        track.crosswalks = cws;

        let mut sls = Vec::new();
        for ((x, y), spec) in &self.stop_lines {
            let (_, _, perp, s) = track.closest_point(*x, *y);
            if perp.abs() <= max_perp {
                let mut c = spec.clone();
                c.s = s;
                sls.push(c);
            }
        }
        sls.sort_by(|a, b| a.s.partial_cmp(&b.s).unwrap_or(std::cmp::Ordering::Equal));
        track.stop_lines = sls;

        let mut tls = Vec::new();
        for ((x, y), spec) in &self.traffic_lights {
            let (_, _, perp, s) = track.closest_point(*x, *y);
            if perp.abs() <= max_perp {
                let mut c = spec.clone();
                c.s = s;
                tls.push(c);
            }
        }
        tls.sort_by(|a, b| a.s.partial_cmp(&b.s).unwrap_or(std::cmp::Ordering::Equal));
        track.traffic_lights = tls;
    }
}

impl TrafficLightSpec {
    pub fn color_at(&self, t: f32) -> LightColor {
        let period = (self.green_s + self.yellow_s + self.red_s).max(0.1);
        let phase = (t + self.offset_s).rem_euclid(period);
        if phase < self.green_s {
            LightColor::Green
        } else if phase < self.green_s + self.yellow_s {
            LightColor::Yellow
        } else {
            LightColor::Red
        }
    }
}

/// WGS84 lon/lat → 원점(`lon0`,`lat0`) 기준 로컬 미터 (equirectangular 근사).
///
/// 한국 위도대(33-38°) 안에서는 오차 <1% 수준. 큰 지역 투영이지만
/// 우리 스케일(전국 횡단 → 수백 m 시뮬) 에서는 충분히 정확.
pub fn latlon_to_local_m(lon_deg: f64, lat_deg: f64, lon0: f64, lat0: f64) -> (f64, f64) {
    const R: f64 = 6_378_137.0; // WGS84 equatorial
    let x = (lon_deg - lon0).to_radians() * R * lat0.to_radians().cos();
    let y = (lat_deg - lat0).to_radians() * R;
    (x, y)
}

/// 폴리라인 트랙. 구성 시점에 세그 길이/접선/법선/누적 s 를 모두 캐시.
#[derive(Debug, Clone)]
pub struct PolylineTrack {
    pub name: String,
    pub waypoints: Vec<Point2>,       // N
    pub seg_tangent: Vec<Point2>,     // N-1 (unit)
    pub seg_normal_left: Vec<Point2>, // N-1 (unit, 접선 90° CCW)
    pub seg_len: Vec<f32>,            // N-1
    pub cum_s: Vec<f32>,              // N (cum_s[0]=0, cum_s[N-1]=total_length)
    pub total_length: f32,
    pub lane_width: f32,
    pub lane_hw: f32,
    /// 아크길이 s 로 정의된 도로 마킹/규제 요소. 렌더·주행 로직 모두 공유.
    pub crosswalks: Vec<CrosswalkSpec>,
    pub stop_lines: Vec<StopLineSpec>,
    pub traffic_lights: Vec<TrafficLightSpec>,
    /// 지도 배경으로 그릴 다른 도로들 (시뮬 좌표계, m). 주행 안 함.
    pub background_roads: Vec<Vec<Point2>>,
}

impl PolylineTrack {
    pub fn new(waypoints: Vec<Point2>, lane_width_m: f32, name: impl Into<String>) -> Result<Self> {
        if waypoints.len() < 2 {
            return Err(anyhow!("PolylineTrack 은 waypoint 가 최소 2개 필요합니다"));
        }
        let n = waypoints.len();
        let mut seg_tangent = Vec::with_capacity(n - 1);
        let mut seg_normal_left = Vec::with_capacity(n - 1);
        let mut seg_len = Vec::with_capacity(n - 1);
        let mut cum_s = Vec::with_capacity(n);
        cum_s.push(0.0);
        for i in 0..n - 1 {
            let (x0, y0) = waypoints[i];
            let (x1, y1) = waypoints[i + 1];
            let dx = x1 - x0;
            let dy = y1 - y0;
            let len = (dx * dx + dy * dy).sqrt();
            let len_safe = len.max(1e-9);
            let tx = dx / len_safe;
            let ty = dy / len_safe;
            seg_tangent.push((tx, ty));
            // 90° CCW rotation: (-ty, tx)
            seg_normal_left.push((-ty, tx));
            seg_len.push(len);
            cum_s.push(*cum_s.last().unwrap() + len);
        }
        let total_length = *cum_s.last().unwrap();
        Ok(Self {
            name: name.into(),
            waypoints,
            seg_tangent,
            seg_normal_left,
            seg_len,
            cum_s,
            total_length,
            lane_width: lane_width_m,
            lane_hw: lane_width_m * 0.5,
            crosswalks: Vec::new(),
            stop_lines: Vec::new(),
            traffic_lights: Vec::new(),
            background_roads: Vec::new(),
        })
    }

    pub fn from_scenario_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .with_context(|| format!("시나리오 파일 열기 실패: {}", path.display()))?;
        let scn: Scenario = serde_json::from_slice(&bytes)
            .with_context(|| format!("시나리오 JSON 파싱 실패: {}", path.display()))?;

        let name = scn.name.unwrap_or_else(|| {
            path.file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "route".into())
        });

        // waypoints 각 항목은 [lon, lat, ...] 또는 [x, y, ...] — 앞 2 개만 사용.
        let mut raw: Vec<(f64, f64)> = Vec::with_capacity(scn.waypoints.len());
        for (i, w) in scn.waypoints.iter().enumerate() {
            if w.len() < 2 {
                return Err(anyhow!("waypoint[{}] 은 최소 2 개 값 필요", i));
            }
            let a = w[0]
                .as_f64()
                .ok_or_else(|| anyhow!("waypoint[{}][0] 은 숫자여야 함", i))?;
            let b = w[1]
                .as_f64()
                .ok_or_else(|| anyhow!("waypoint[{}][1] 은 숫자여야 함", i))?;
            raw.push((a, b));
        }

        // 로컬 m 로 변환
        let pts: Vec<Point2> = if scn.waypoints_are_local_m {
            raw.into_iter().map(|(x, y)| (x as f32, y as f32)).collect()
        } else {
            let (lon0, lat0) = raw[0];
            let scale = scn.scale_m_per_km;
            raw.into_iter()
                .map(|(lon, lat)| {
                    let (x_m, y_m) = latlon_to_local_m(lon, lat, lon0, lat0);
                    // real meters → real km → sim meters
                    let x_sim = x_m * scale * 1e-3;
                    let y_sim = y_m * scale * 1e-3;
                    (x_sim as f32, y_sim as f32)
                })
                .collect()
        };

        // 배경 도로망 — waypoints 와 동일한 좌표 변환 사용. waypoints_are_local_m 이면
        // 그대로, 아니면 lon0/lat0 기준 equirectangular.
        let (ref_lon, ref_lat) = if scn.waypoints_are_local_m {
            (0.0, 0.0)
        } else {
            // 주행경로 원점과 같은 기준을 쓰려면 첫 원본 waypoint 사용
            let w0 = &scn.waypoints[0];
            (w0[0].as_f64().unwrap_or(0.0), w0[1].as_f64().unwrap_or(0.0))
        };
        let scale = scn.scale_m_per_km;
        let mut background_roads: Vec<Vec<Point2>> = Vec::with_capacity(scn.roads.len());
        for road in &scn.roads {
            let mut seg: Vec<Point2> = Vec::with_capacity(road.len());
            for p in road {
                if p.len() < 2 {
                    continue;
                }
                let a = match p[0].as_f64() { Some(v) => v, None => continue };
                let b = match p[1].as_f64() { Some(v) => v, None => continue };
                let (x, y) = if scn.waypoints_are_local_m {
                    (a as f32, b as f32)
                } else {
                    let (xm, ym) = latlon_to_local_m(a, b, ref_lon, ref_lat);
                    ((xm * scale * 1e-3) as f32, (ym * scale * 1e-3) as f32)
                };
                seg.push((x, y));
            }
            if seg.len() >= 2 {
                background_roads.push(seg);
            }
        }

        let lane_w = scn.lane_width.unwrap_or(0.6);
        let mut t = Self::new(pts, lane_w, name)?;
        // s 오름차순 유지 — 주행 로직이 "앞쪽 다음 stop" 탐색할 때 단조성 가정.
        let mut cws = scn.crosswalks;
        cws.sort_by(|a, b| a.s.partial_cmp(&b.s).unwrap_or(std::cmp::Ordering::Equal));
        let mut sls = scn.stop_lines;
        sls.sort_by(|a, b| a.s.partial_cmp(&b.s).unwrap_or(std::cmp::Ordering::Equal));
        let mut tls = scn.traffic_lights;
        tls.sort_by(|a, b| a.s.partial_cmp(&b.s).unwrap_or(std::cmp::Ordering::Equal));
        t.crosswalks = cws;
        t.stop_lines = sls;
        t.traffic_lights = tls;
        t.background_roads = background_roads;
        Ok(t)
    }

    /// 주행 중 s 위치가 어느 crosswalk 안에 있는지 (s_center ± width/2) — 감속 판단용.
    pub fn crosswalk_at(&self, s: f32) -> Option<&CrosswalkSpec> {
        self.crosswalks
            .iter()
            .find(|c| (s - c.s).abs() <= c.width * 0.5)
    }

    /// 현재 s 에서 **앞쪽** 에 있는 다음 정지선 인덱스 (없으면 None).
    #[allow(dead_code)] // main 은 stop_queue 로 직접 관리 — 외부 사용자 위한 API.
    pub fn next_stop_line_from(&self, s: f32) -> Option<usize> {
        self.stop_lines.iter().position(|sl| sl.s > s - 0.01)
    }

    // ───── 질의 API ─────

    /// (x,y) 에 대해 (세그 idx, 세그내 t∈[0,1], 부호있는 측방거리(왼쪽+), 누적 s).
    /// 모든 세그에 대해 최단점 찾기 → 최소 dist 선택.
    pub fn closest_point(&self, x: f32, y: f32) -> (usize, f32, f32, f32) {
        let mut best_idx = 0usize;
        let mut best_d2 = f32::INFINITY;
        let mut best_t = 0.0_f32;
        for i in 0..self.seg_tangent.len() {
            let (x0, y0) = self.waypoints[i];
            let (tx, ty) = self.seg_tangent[i];
            let rx = x - x0;
            let ry = y - y0;
            let t_raw = (rx * tx + ry * ty) / self.seg_len[i].max(1e-9);
            let t = t_raw.clamp(0.0, 1.0);
            // foot = waypoints[i] + t * seg
            let fx = x0 + t * self.seg_len[i] * tx;
            let fy = y0 + t * self.seg_len[i] * ty;
            let dx = x - fx;
            let dy = y - fy;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = i;
                best_t = t;
            }
        }
        // signed lateral: 왼쪽 법선 벡터와 내적
        let (x0, y0) = self.waypoints[best_idx];
        let (tx, ty) = self.seg_tangent[best_idx];
        let fx = x0 + best_t * self.seg_len[best_idx] * tx;
        let fy = y0 + best_t * self.seg_len[best_idx] * ty;
        let (nlx, nly) = self.seg_normal_left[best_idx];
        let signed = (x - fx) * nlx + (y - fy) * nly;
        let s_along = self.cum_s[best_idx] + best_t * self.seg_len[best_idx];
        (best_idx, best_t, signed, s_along)
    }

    /// 차선 내부 여부.
    #[allow(dead_code)] // 외부에서 쓸 수 있도록 API 로 공개 (현재 main 은 closest_point 에서 직접 판단)
    pub fn on_road(&self, x: f32, y: f32) -> bool {
        let (_, _, signed, _) = self.closest_point(x, y);
        signed.abs() <= self.lane_hw
    }

    /// 부호있는 측방거리만 (왼쪽 +, 오른쪽 -).
    #[allow(dead_code)] // API 완결성용 (closest_point 로 이미 계산 가능)
    pub fn signed_lateral(&self, x: f32, y: f32) -> f32 {
        let (_, _, s, _) = self.closest_point(x, y);
        s
    }

    /// 아크길이 s 에서의 중심선 점.
    pub fn s_to_point(&self, s: f32) -> Point2 {
        let s = s.clamp(0.0, self.total_length);
        // cum_s 에서 searchsorted
        let idx = self.seg_index_for_s(s);
        let (x0, y0) = self.waypoints[idx];
        let local = (s - self.cum_s[idx]).max(0.0);
        let (tx, ty) = self.seg_tangent[idx];
        (x0 + local * tx, y0 + local * ty)
    }

    /// 아크길이 s 에서의 단위 접선.
    pub fn s_to_tangent(&self, s: f32) -> Point2 {
        let s = s.clamp(0.0, self.total_length);
        let idx = self.seg_index_for_s(s);
        self.seg_tangent[idx]
    }

    fn seg_index_for_s(&self, s: f32) -> usize {
        // self.cum_s[0]=0, 마지막=total. 0<=s<=total. 이진탐색.
        // partition_point returns first i where pred is false; we want last i with cum_s[i] <= s.
        if self.cum_s.len() <= 2 {
            return 0;
        }
        // linear scan is fine for <100 waypoints
        let mut idx = 0;
        for i in 0..self.seg_len.len() {
            if self.cum_s[i] <= s {
                idx = i;
            } else {
                break;
            }
        }
        idx
    }

    /// 트랙 시작점 + 첫 세그 방향의 heading (라디안).
    pub fn starting_pose(&self) -> (f32, f32, f32) {
        let (x0, y0) = self.waypoints[0];
        let (tx, ty) = self.seg_tangent[0];
        let heading = ty.atan2(tx);
        (x0, y0, heading)
    }

    /// 트랙이 원형 고리인지 (첫/끝 waypoint 가 거의 같은지).
    #[allow(dead_code)] // 루프 시나리오 감지용 — 현재 main 은 progress 로만 종료 판정
    pub fn is_loop(&self) -> bool {
        let (x0, y0) = self.waypoints[0];
        let (xn, yn) = *self.waypoints.last().unwrap();
        ((x0 - xn).powi(2) + (y0 - yn).powi(2)).sqrt() < 0.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn straight_line_closest_point() {
        // 직선 (0,0) → (10,0) 폴리라인. (5, 2) 점은 왼쪽 2m, s=5.
        let t = PolylineTrack::new(vec![(0.0, 0.0), (10.0, 0.0)], 0.6, "test").unwrap();
        let (idx, _tseg, signed, s) = t.closest_point(5.0, 2.0);
        assert_eq!(idx, 0);
        assert!((signed - 2.0).abs() < 1e-4, "왼쪽 2m, got {}", signed);
        assert!((s - 5.0).abs() < 1e-4, "s=5, got {}", s);
    }

    #[test]
    fn right_side_is_negative() {
        let t = PolylineTrack::new(vec![(0.0, 0.0), (10.0, 0.0)], 0.6, "test").unwrap();
        let (_, _, signed, _) = t.closest_point(5.0, -1.5);
        assert!(signed < 0.0, "오른쪽은 -, got {}", signed);
        assert!((signed + 1.5).abs() < 1e-4);
    }

    #[test]
    fn on_road_within_half_width() {
        let t = PolylineTrack::new(vec![(0.0, 0.0), (10.0, 0.0)], 0.6, "test").unwrap();
        assert!(t.on_road(5.0, 0.0));
        assert!(t.on_road(5.0, 0.29));
        assert!(!t.on_road(5.0, 0.31));
    }

    #[test]
    fn s_to_point_interpolates() {
        let t = PolylineTrack::new(
            vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)],
            0.6,
            "corner",
        )
        .unwrap();
        assert!((t.total_length - 20.0).abs() < 1e-4);
        let (x, y) = t.s_to_point(5.0);
        assert!((x - 5.0).abs() < 1e-4 && (y - 0.0).abs() < 1e-4);
        let (x, y) = t.s_to_point(15.0);
        assert!((x - 10.0).abs() < 1e-4 && (y - 5.0).abs() < 1e-4);
    }

    #[test]
    fn latlon_conversion_basic() {
        // 서울 시청 (126.978, 37.567) → 진도 (126.263, 34.487). 대략 400km 남하.
        let (dx, dy) = latlon_to_local_m(126.2633, 34.4867, 126.9780, 37.5665);
        // x 는 -(서쪽), y 는 -(남쪽)
        assert!(dx < -50_000.0 && dx > -80_000.0, "dx={}", dx); // 대략 -65km
        assert!(dy < -300_000.0 && dy > -400_000.0, "dy={}", dy); // 대략 -340km
    }

    #[test]
    fn starting_pose_heads_along_first_segment() {
        // 첫 세그가 +y 방향이면 heading = π/2
        let t = PolylineTrack::new(vec![(3.0, 0.0), (3.0, 1.0)], 0.6, "test").unwrap();
        let (x, y, h) = t.starting_pose();
        assert!((x - 3.0).abs() < 1e-6);
        assert!((y - 0.0).abs() < 1e-6);
        assert!((h - std::f32::consts::FRAC_PI_2).abs() < 1e-4);
    }
}
