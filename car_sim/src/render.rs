//! 트랙을 차량 POV 에서 합성한 좌/우 RGB 이미지로 렌더.
//!
//! 간단한 핀홀 카메라 + 지면 평면 투영:
//!   - 카메라는 지면 위 15cm 높이, 차량 heading 방향을 바라봄 (피치 0)
//!   - 좌 카메라: 차량 중심으로부터 +baseline/2 만큼 왼쪽
//!   - 우 카메라: 차량 중심으로부터 -baseline/2 만큼 왼쪽 (=오른쪽)
//!
//! 폴리라인 트랙이므로 **아크길이 s** 축을 따라 샘플:
//!   1. 차량의 현재 s 를 `track.closest_point` 로 구함
//!   2. `[s - 2m, s + 20m]` 구간을 5cm 간격으로 샘플
//!   3. 각 샘플 점에 대해 중심선 노랑 + 좌/우 offset 흰선 3개를 투영
//!
//! `vision::camera::StereoCamera` 트레이트를 구현해서 `car_brain` 의 비전 파이프라인으로 흘릴 수 있음.

use anyhow::Result;
use image::{DynamicImage, Rgb, RgbImage};
use std::sync::{Arc, Mutex};
use vision::{camera::StereoCamera, StereoFrame};

use crate::pedestrians::Pedestrian;
use crate::polyline_track::LightColor;
use crate::world::{CarPose, Track};

/// 합성 스테레오 카메라.
pub struct TrackStereoCamera {
    pub track: Track,
    pose: Arc<Mutex<CarPose>>,
    pub width: u32,
    pub height: u32,
    pub focal_px: f32,
    pub cam_height_m: f32,
    pub baseline_m: f32,
    /// 시뮬 시간 — main 루프가 매 tick 갱신. 신호등 색 판정에 사용.
    pub sim_time_s: f32,
    /// 매 tick 갱신되는 보행자 스냅샷 — POV 렌더용.
    pub pedestrians: Vec<Pedestrian>,
}

impl TrackStereoCamera {
    pub fn new(
        track: Track,
        pose: Arc<Mutex<CarPose>>,
        width: u32,
        height: u32,
        fov_deg: f32,
        baseline_m: f32,
    ) -> Self {
        let half_fov_rad = (fov_deg.to_radians()) * 0.5;
        let focal_px = (width as f32) / (2.0 * half_fov_rad.tan());
        Self {
            track,
            pose,
            width,
            height,
            focal_px,
            cam_height_m: 0.15,
            baseline_m,
            sim_time_s: 0.0,
            pedestrians: Vec::new(),
        }
    }

    fn render_one(&self, cam_left_offset_m: f32) -> RgbImage {
        let mut img = RgbImage::new(self.width, self.height);

        // 배경: 하늘 + 지면
        let horizon_v = self.height as f32 * 0.5;
        for y in 0..self.height {
            let (r, g, b) = if (y as f32) < horizon_v {
                let t = y as f32 / horizon_v;
                let r = lerp(120.0, 180.0, t) as u8;
                let g = lerp(170.0, 210.0, t) as u8;
                let b = lerp(230.0, 240.0, t) as u8;
                (r, g, b)
            } else {
                let t = (y as f32 - horizon_v) / horizon_v;
                let gray = lerp(55.0, 90.0, t) as u8;
                (gray, gray, gray)
            };
            for x in 0..self.width {
                img.put_pixel(x, y, Rgb([r, g, b]));
            }
        }

        // pose 스냅샷
        let pose = *self.pose.lock().unwrap();

        // 차량 진행도 s → 앞 20m, 뒤 2m 구간만 샘플
        let (_, _, _, s_car) = self.track.closest_point(pose.x, pose.y);
        let s_min = (s_car - 2.0).max(0.0);
        let s_max = (s_car + 20.0).min(self.track.total_length);
        if s_max <= s_min {
            return img;
        }

        // ── 배경 도로망 (교차 도로) 투영 ──────────
        // 주행 경로 아래층으로 먼저 그림 → 주 도로가 위에 덮이도록.
        // - bbox culling (road 전체가 차량 25m 밖이면 skip)
        // - 0.15m 간격 샘플, 가장자리(±0.3m) 만 회색으로 찍음
        let bg_hw = 0.3_f32;
        let bg_color = Rgb([210, 210, 210]);
        let vis_range = 25.0_f32;
        for road in self.track.background_roads.iter() {
            if road.len() < 2 {
                continue;
            }
            // 이 road 의 bbox 가 차량 vis_range 안에 겹치나 체크
            let (mut min_x, mut min_y) = (f32::INFINITY, f32::INFINITY);
            let (mut max_x, mut max_y) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for &(x, y) in road.iter() {
                if x < min_x { min_x = x; } if x > max_x { max_x = x; }
                if y < min_y { min_y = y; } if y > max_y { max_y = y; }
            }
            if max_x < pose.x - vis_range
                || min_x > pose.x + vis_range
                || max_y < pose.y - vis_range
                || min_y > pose.y + vis_range
            {
                continue;
            }
            for win in road.windows(2) {
                let (x0, y0) = win[0];
                let (x1, y1) = win[1];
                let seg_dx = x1 - x0;
                let seg_dy = y1 - y0;
                let seg_len = (seg_dx * seg_dx + seg_dy * seg_dy).sqrt();
                if seg_len < 1e-3 {
                    continue;
                }
                let tx = seg_dx / seg_len;
                let ty = seg_dy / seg_len;
                let (nlx, nly) = (-ty, tx);
                let n_samples = (seg_len / 0.15).ceil() as usize + 1;
                for i in 0..=n_samples {
                    let t = (i as f32) / (n_samples as f32);
                    let cx_w = x0 + t * seg_dx;
                    let cy_w = y0 + t * seg_dy;
                    for side in [-1.0, 1.0] {
                        let wx = cx_w + side * bg_hw * nlx;
                        let wy = cy_w + side * bg_hw * nly;
                        if let Some((u, v)) = project_ground_point(
                            wx,
                            wy,
                            &pose,
                            cam_left_offset_m,
                            self.cam_height_m,
                            self.focal_px,
                            self.width,
                            self.height,
                        ) {
                            let uu = u.clamp(0, self.width as i32 - 1) as u32;
                            let vv = v.clamp(0, self.height as i32 - 1) as u32;
                            img.put_pixel(uu, vv, bg_color);
                        }
                    }
                }
            }
        }

        let hw = self.track.lane_hw;
        // 샘플 간격 0.05 → 0.03 으로 더 촘촘하게 (원거리 dotted 방지)
        let n_samples = (((s_max - s_min) / 0.03).ceil() as usize).max(12);
        let step = (s_max - s_min) / (n_samples as f32);

        // ── 도로 단면 렌더 ────────────────────────────────
        // 폭 구성 (polyline 중심 기준, left_normal 방향 = +, right = −):
        //   [-hw-0.45 .. -hw-0.03]  = 오른쪽 보도 (연한 회색)
        //   [-hw-0.03 .. -hw     ]  = 오른쪽 연석 (거의 검정)
        //   [-hw      .. +hw     ]  = 아스팔트 (진한 회색)
        //   [+hw      .. +hw+0.03]  = 중앙분리대 연석
        //   [+hw+0.03 .. +hw+0.45]  = 반대편 도로면 (조금 더 어둡게, 오가는 차로 암시)
        // 보도·연석이 있어야 진짜 "도로"로 인식됨.
        let asphalt_center = Rgb([48, 52, 62]);
        let asphalt_edge = Rgb([30, 32, 40]);
        let oncoming = Rgb([34, 36, 44]);
        let curb = Rgb([18, 18, 24]);
        let sidewalk = Rgb([138, 138, 132]);

        for k in 0..n_samples {
            let s = s_min + (k as f32) * step;
            let (cx_w, cy_w) = self.track.s_to_point(s);
            let (tx, ty) = self.track.s_to_tangent(s);
            let (nlx, nly) = (-ty, tx);

            // 드로잉 유틸 — perp offset 하나당 1 픽셀 찍기
            let mut paint = |perp: f32, col: Rgb<u8>| {
                let wx = cx_w + perp * nlx;
                let wy = cy_w + perp * nly;
                if let Some((u, v)) = project_ground_point(
                    wx,
                    wy,
                    &pose,
                    cam_left_offset_m,
                    self.cam_height_m,
                    self.focal_px,
                    self.width,
                    self.height,
                ) {
                    let uu = u.clamp(0, self.width as i32 - 1) as u32;
                    let vv = v.clamp(0, self.height as i32 - 1) as u32;
                    img.put_pixel(uu, vv, col);
                }
            };

            // 1) 본 아스팔트 (−hw..+hw) : 2cm 간격, 중앙 밝음 → 외곽 어둠
            let n_asphalt = (((hw * 2.0) / 0.02).ceil() as usize).max(40);
            for j in 1..n_asphalt {
                let perp = -hw + (j as f32 / n_asphalt as f32) * (2.0 * hw);
                let rel = (perp / hw).abs().min(1.0);
                let r = (asphalt_center.0[0] as f32 * (1.0 - rel)
                    + asphalt_edge.0[0] as f32 * rel) as u8;
                let g = (asphalt_center.0[1] as f32 * (1.0 - rel)
                    + asphalt_edge.0[1] as f32 * rel) as u8;
                let b = (asphalt_center.0[2] as f32 * (1.0 - rel)
                    + asphalt_edge.0[2] as f32 * rel) as u8;
                paint(perp, Rgb([r, g, b]));
            }

            // 2) 오른쪽 연석 (−hw..−hw−0.03) — 검정
            for j in 0..=6 {
                paint(-hw - (j as f32) * 0.005, curb);
            }
            // 3) 오른쪽 보도 (−hw−0.03 .. −hw−0.45) — 밝은 회색
            let n_sw = 30;
            for j in 0..=n_sw {
                let perp = -hw - 0.035 - (j as f32 / n_sw as f32) * 0.42;
                paint(perp, sidewalk);
            }
            // 4) 중앙분리 연석 (+hw..+hw+0.03) — 검정
            for j in 0..=6 {
                paint(hw + (j as f32) * 0.005, curb);
            }
            // 5) 반대편 도로면 (+hw+0.03 .. +hw+0.45) — 살짝 더 어둡게 (오가는 차로 암시)
            let n_on = ((0.42_f32 / 0.02).ceil() as usize).max(20);
            for j in 0..=n_on {
                let perp = hw + 0.035 + (j as f32 / n_on as f32) * 0.42;
                paint(perp, oncoming);
            }
        }

        // 한국식 우측통행 규격:
        //   왼쪽  = 노란 중앙분리선 (실선) — 반대 방향 차로와 구분
        //   오른쪽 = 흰 실선 외곽선         — 도로 바깥 경계
        //   polyline 은 "우측 차로 중심" 으로 간주 → 차가 여기 있으면 "우측 통행 중".
        //   중앙 점선 노랑은 제거 (이전 버전은 중앙선 위를 달리게 보여 역주행처럼 보임).
        let yellow = Rgb([250, 210, 60]);
        let white = Rgb([250, 250, 250]);
        // 라인 두께: 세로 방향 여러 offset 으로 5cm 띠처럼 보이게.
        // 원거리는 투영이 수렴해 자연스레 얇아짐.
        let thickness_offsets: [f32; 5] = [-0.025, -0.012, 0.0, 0.012, 0.025];
        for k in 0..n_samples {
            let s = s_min + (k as f32) * step;
            let (cx_w, cy_w) = self.track.s_to_point(s);
            let (tx, ty) = self.track.s_to_tangent(s);
            // 왼쪽 법선 = (-ty, tx)
            let (nlx, nly) = (-ty, tx);

            for off in thickness_offsets.iter() {
                // 왼쪽 노란 중앙분리선 — 중심 +hw, 두께 ±2.5cm
                let ly = hw + off;
                // 오른쪽 흰 외곽선 — 중심 -hw, 두께 ±2.5cm
                let lw = -hw + off;
                let lanes: [(f32, f32, Rgb<u8>); 2] = [
                    (cx_w + ly * nlx, cy_w + ly * nly, yellow),
                    (cx_w + lw * nlx, cy_w + lw * nly, white),
                ];
                for (wx, wy, color) in lanes.iter() {
                    if let Some((u, v)) = project_ground_point(
                        *wx,
                        *wy,
                        &pose,
                        cam_left_offset_m,
                        self.cam_height_m,
                        self.focal_px,
                        self.width,
                        self.height,
                    ) {
                        for du in 0..2 {
                            for dv in 0..2 {
                                let uu =
                                    (u + du).clamp(0, self.width as i32 - 1) as u32;
                                let vv =
                                    (v + dv).clamp(0, self.height as i32 - 1) as u32;
                                img.put_pixel(uu, vv, *color);
                            }
                        }
                    }
                }
            }
        }

        // ── 횡단보도 ──────────────────────────────
        // 얼룩말 줄무늬: 진행 방향(s) 축 위에서 stripe/gap 주기 0.14m (stripe 0.07, gap 0.07).
        // 각 줄무늬는 차선 폭 전체를 가로지름 (±hw).
        let white = Rgb([245, 245, 245]);
        let stripe_period = 0.14_f32;
        let stripe_on = 0.07_f32;
        for cw in self.track.crosswalks.iter() {
            let s0 = cw.s - cw.width * 0.5;
            let s1 = cw.s + cw.width * 0.5;
            if s1 < s_min || s0 > s_max {
                continue;
            }
            let s_lo = s0.max(s_min);
            let s_hi = s1.min(s_max);
            let n_s = (((s_hi - s_lo) / 0.015).ceil() as usize).max(4);
            let ds = (s_hi - s_lo) / (n_s as f32);
            let n_p = (((self.track.lane_width) / 0.03).ceil() as usize).max(8);
            let dp = self.track.lane_width / (n_p as f32);
            for i in 0..n_s {
                let s = s_lo + (i as f32) * ds;
                // stripe 패턴 판정
                let phase = ((s - s0).rem_euclid(stripe_period)) / stripe_period;
                if phase * stripe_period >= stripe_on {
                    continue; // gap
                }
                let (cx_w, cy_w) = self.track.s_to_point(s);
                let (tx, ty) = self.track.s_to_tangent(s);
                let (nlx, nly) = (-ty, tx);
                for j in 0..n_p {
                    let perp = -self.track.lane_hw + (j as f32) * dp;
                    let wx = cx_w + perp * nlx;
                    let wy = cy_w + perp * nly;
                    if let Some((u, v)) = project_ground_point(
                        wx,
                        wy,
                        &pose,
                        cam_left_offset_m,
                        self.cam_height_m,
                        self.focal_px,
                        self.width,
                        self.height,
                    ) {
                        let uu = u.clamp(0, self.width as i32 - 1) as u32;
                        let vv = v.clamp(0, self.height as i32 - 1) as u32;
                        img.put_pixel(uu, vv, white);
                    }
                }
            }
        }

        // ── 신호등 ────────────────────────────────
        // 폴은 도로 오른쪽 lane_hw 바깥에 세움. 램프 박스: 세로 3등(적·황·녹), 현재 색만 밝게.
        let off_pole = self.track.lane_hw + 0.08; // 도로 밖 8cm 바깥
        let box_half_h = 0.06; // 램프 하나당 6cm
        let box_half_w = 0.04;
        for tl in self.track.traffic_lights.iter() {
            if tl.s < s_min - 1.0 || tl.s > s_max + 1.0 {
                continue;
            }
            let (cx_w, cy_w) = self.track.s_to_point(tl.s);
            let (tx, ty) = self.track.s_to_tangent(tl.s);
            // 오른쪽 법선 = +(ty, -tx). (왼쪽 +(-ty, tx) 의 반대)
            let (nrx, nry) = (ty, -tx);
            let pole_x = cx_w + off_pole * nrx;
            let pole_y = cy_w + off_pole * nry;
            // 폴 기둥: 지면 (z=0) → 탑 (z=pole_height), 수직 선. 샘플 6개로 긋기.
            let gray = Rgb([90, 90, 90]);
            for i in 0..=8 {
                let z = (i as f32 / 8.0) * tl.pole_height;
                if let Some((u, v)) = project_world_point(
                    pole_x,
                    pole_y,
                    z,
                    &pose,
                    cam_left_offset_m,
                    self.cam_height_m,
                    self.focal_px,
                    self.width,
                    self.height,
                ) {
                    for du in 0..2 {
                        for dv in 0..2 {
                            let uu = (u + du).clamp(0, self.width as i32 - 1) as u32;
                            let vv = (v + dv).clamp(0, self.height as i32 - 1) as u32;
                            img.put_pixel(uu, vv, gray);
                        }
                    }
                }
            }
            // 3등(적·황·녹) 박스를 폴 상단에 쌓아 그림 (위가 적, 중간 황, 아래 녹)
            let color = tl.color_at(self.sim_time_s);
            let dim = Rgb([35, 35, 35]);
            let red_on = Rgb([240, 60, 60]);
            let yel_on = Rgb([245, 215, 60]);
            let grn_on = Rgb([80, 220, 110]);
            let lamps = [
                (0, if matches!(color, LightColor::Red) { red_on } else { dim }),
                (1, if matches!(color, LightColor::Yellow) { yel_on } else { dim }),
                (2, if matches!(color, LightColor::Green) { grn_on } else { dim }),
            ];
            let lamp_spacing = box_half_h * 2.2;
            // 램프 중심 높이: top= pole + 0 (맨 위 빨강), 내려가면서 황→녹.
            let top_z = tl.pole_height + box_half_h;
            for (row, lamp_color) in lamps.iter() {
                let center_z = top_z - (*row as f32) * lamp_spacing;
                // 각 램프를 작은 직사각형으로 채움: 좌우 box_half_w, 위아래 box_half_h 범위.
                let n = 5;
                for iz in -n..=n {
                    for ix in -n..=n {
                        let dz = (iz as f32 / n as f32) * box_half_h;
                        let dx_perp = (ix as f32 / n as f32) * box_half_w;
                        // 측면(도로 가로 방향) 이동 = left-normal 방향(-nrx, -nry) 기준으로 dx_perp.
                        let wx = pole_x + dx_perp * (-nrx);
                        let wy = pole_y + dx_perp * (-nry);
                        let wz = center_z + dz;
                        if let Some((u, v)) = project_world_point(
                            wx,
                            wy,
                            wz,
                            &pose,
                            cam_left_offset_m,
                            self.cam_height_m,
                            self.focal_px,
                            self.width,
                            self.height,
                        ) {
                            let uu = u.clamp(0, self.width as i32 - 1) as u32;
                            let vv = v.clamp(0, self.height as i32 - 1) as u32;
                            img.put_pixel(uu, vv, *lamp_color);
                        }
                    }
                }
            }
        }

        // ── 정지선 ────────────────────────────────
        // s=s_sl 중심, thickness 만큼 진행 방향, 차선 폭 전체를 가로지르는 채워진 백색 바.
        for sl in self.track.stop_lines.iter() {
            let s0 = sl.s - sl.thickness * 0.5;
            let s1 = sl.s + sl.thickness * 0.5;
            if s1 < s_min || s0 > s_max {
                continue;
            }
            let s_lo = s0.max(s_min);
            let s_hi = s1.min(s_max);
            let n_s = (((s_hi - s_lo) / 0.015).ceil() as usize).max(3);
            let ds = (s_hi - s_lo) / (n_s as f32).max(1.0);
            let n_p = (((self.track.lane_width) / 0.03).ceil() as usize).max(8);
            let dp = self.track.lane_width / (n_p as f32);
            for i in 0..=n_s {
                let s = s_lo + (i as f32) * ds;
                let (cx_w, cy_w) = self.track.s_to_point(s);
                let (tx, ty) = self.track.s_to_tangent(s);
                let (nlx, nly) = (-ty, tx);
                for j in 0..=n_p {
                    let perp = -self.track.lane_hw + (j as f32) * dp;
                    let wx = cx_w + perp * nlx;
                    let wy = cy_w + perp * nly;
                    if let Some((u, v)) = project_ground_point(
                        wx,
                        wy,
                        &pose,
                        cam_left_offset_m,
                        self.cam_height_m,
                        self.focal_px,
                        self.width,
                        self.height,
                    ) {
                        let uu = u.clamp(0, self.width as i32 - 1) as u32;
                        let vv = v.clamp(0, self.height as i32 - 1) as u32;
                        img.put_pixel(uu, vv, white);
                    }
                }
            }
        }

        // ── 보행자 (바닥에 서 있는 작은 기둥으로 근사) ───
        // 머리 색 = 피부톤, 몸통 = 진한 파랑. 지면→ body 높이 0.18m, 머리 0.03m 더.
        let body_color = Rgb([52, 92, 158]);
        let head_color = Rgb([230, 192, 160]);
        for ped in self.pedestrians.iter() {
            let (wx, wy) = ped.world_xy(&self.track);
            // 몸통 (수직 기둥): z 0.0 ~ 0.18. 좌우로 ±0.04m 두께.
            let body_top_z = 0.18_f32;
            let head_top_z = body_top_z + 0.04;
            let width_m = 0.04_f32;
            // 세로로 20 샘플, 가로로 2 샘플 → 기둥 채움
            for iz in 0..24 {
                let t = iz as f32 / 23.0;
                let z = t * head_top_z;
                let is_head = z > body_top_z;
                let color = if is_head { head_color } else { body_color };
                for ix in -2..=2 {
                    let perp = (ix as f32 / 2.0) * width_m;
                    // 이 보행자의 자세 방향으로 몸통 두께를 벌리지는 않음 — 어느 방향 카메라에서
                    // 봐도 어느 정도 굵어 보이게 포즈 없이 축에 정렬한 사각기둥.
                    let (tx_body, ty_body) = (0.0, 1.0); // 월드 y 축 기준
                    let wx_p = wx + perp * tx_body;
                    let wy_p = wy + perp * ty_body;
                    if let Some((u, v)) = project_world_point(
                        wx_p,
                        wy_p,
                        z,
                        &pose,
                        cam_left_offset_m,
                        self.cam_height_m,
                        self.focal_px,
                        self.width,
                        self.height,
                    ) {
                        let uu = u.clamp(0, self.width as i32 - 1) as u32;
                        let vv = v.clamp(0, self.height as i32 - 1) as u32;
                        img.put_pixel(uu, vv, color);
                    }
                }
            }
        }

        img
    }
}

impl StereoCamera for TrackStereoCamera {
    fn capture_pair(&mut self) -> Result<StereoFrame> {
        let left_img = self.render_one(self.baseline_m * 0.5);
        let right_img = self.render_one(-self.baseline_m * 0.5);
        Ok(StereoFrame {
            left: DynamicImage::ImageRgb8(left_img),
            right: DynamicImage::ImageRgb8(right_img),
        })
    }
}

// ================================================================
// 기하 헬퍼
// ================================================================

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

pub fn project_ground_point(
    wx: f32,
    wy: f32,
    pose: &CarPose,
    cam_left_offset: f32,
    cam_height: f32,
    focal_px: f32,
    img_w: u32,
    img_h: u32,
) -> Option<(i32, i32)> {
    project_world_point(
        wx,
        wy,
        0.0,
        pose,
        cam_left_offset,
        cam_height,
        focal_px,
        img_w,
        img_h,
    )
}

/// 일반 3D 점 (지면 위 높이 `wz` 포함) 을 핀홀 카메라에 투영.
/// `wz`=0 이면 지면. 값이 클수록 이미지 위쪽으로 올라감.
pub fn project_world_point(
    wx: f32,
    wy: f32,
    wz: f32,
    pose: &CarPose,
    cam_left_offset: f32,
    cam_height: f32,
    focal_px: f32,
    img_w: u32,
    img_h: u32,
) -> Option<(i32, i32)> {
    let dx = wx - pose.x;
    let dy = wy - pose.y;
    let c = pose.heading.cos();
    let s = pose.heading.sin();

    let forward_car = dx * c + dy * s;
    let left_car = -dx * s + dy * c;

    if forward_car <= 0.05 {
        return None;
    }

    let left_rel_cam = left_car - cam_left_offset;
    let x_cam = -left_rel_cam;
    // 카메라 y 축 = 아래쪽 +. 점의 세계 z 가 높을수록 카메라 기준 y 작음(더 위).
    let y_cam = cam_height - wz;
    let z_cam = forward_car;

    let cx = img_w as f32 * 0.5;
    let cy = img_h as f32 * 0.5;
    let u = focal_px * x_cam / z_cam + cx;
    let v = focal_px * y_cam / z_cam + cy;

    if !u.is_finite() || !v.is_finite() {
        return None;
    }
    if u < 0.0 || u >= img_w as f32 || v < 0.0 || v >= img_h as f32 {
        return None;
    }
    Some((u as i32, v as i32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::polyline_track::PolylineTrack;

    #[test]
    fn ground_point_in_front_projects_near_bottom() {
        let pose = CarPose::default();
        let (_u, v) = project_ground_point(5.0, 0.0, &pose, 0.0, 0.15, 46.0, 160, 120).unwrap();
        assert!(v > 60);
    }

    #[test]
    fn point_behind_camera_returns_none() {
        let pose = CarPose::default();
        assert!(project_ground_point(-1.0, 0.0, &pose, 0.0, 0.15, 46.0, 160, 120).is_none());
    }

    #[test]
    fn left_and_right_cameras_see_different_x() {
        let pose = CarPose::default();
        let (u_left, _) =
            project_ground_point(5.0, 0.0, &pose, 0.06, 0.15, 46.0, 160, 120).unwrap();
        let (u_right, _) =
            project_ground_point(5.0, 0.0, &pose, -0.06, 0.15, 46.0, 160, 120).unwrap();
        assert!(u_left > u_right);
    }

    #[test]
    fn polyline_camera_renders_correct_size() {
        let track = PolylineTrack::new(
            vec![(0.0, 0.0), (0.0, 10.0), (0.0, 20.0)],
            0.6,
            "test",
        )
        .unwrap();
        let pose = Arc::new(Mutex::new(CarPose {
            x: 0.0,
            y: 0.0,
            heading: std::f32::consts::FRAC_PI_2,
            speed: 0.0,
            wheelbase: 0.25,
        }));
        let mut cam = TrackStereoCamera::new(track, pose, 160, 120, 120.0, 0.12);
        let frame = cam.capture_pair().unwrap();
        assert_eq!(frame.left.width(), 160);
        assert_eq!(frame.left.height(), 120);
        assert_eq!(frame.right.width(), 160);
    }
}
