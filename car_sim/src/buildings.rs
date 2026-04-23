//! 배경 건물 — 도심 POV 에 "도로 양옆 건물이 서 있는" 느낌을 내기 위한 단순 3D 박스 세트.
//!
//! - 시나리오 로드 시 `background_roads` 를 따라 각 세그의 양쪽 인도 바깥쪽으로 생성.
//! - 건물은 월드 AABB (축 정렬 박스): `(x, y, width, depth, height, color)`.
//! - 렌더: 5 면 (top + 4 walls) 을 sparse 3D 그리드로 샘플링 → 각 점을 카메라에 투영.
//! - 주행 로직엔 영향 없음 — 시각만. 모델 픽셀 감지에 혼란 주지 않게 채도 낮은 회색톤.

use image::{Rgb, RgbImage};

use crate::render::project_world_point;
use crate::world::CarPose;

#[derive(Debug, Clone, Copy)]
pub struct Building {
    pub x: f32,
    pub y: f32,
    pub width_m: f32,
    pub depth_m: f32,
    pub height_m: f32,
    pub color: [u8; 3],
}

/// 배경 도로망 각 세그먼트의 중간점에서 양쪽으로 일정 거리 떨어져 건물 생성.
/// `seed` 로 재현 가능 (같은 seed → 같은 건물 배치).
pub fn generate_along_roads(roads: &[Vec<(f32, f32)>], seed: u64) -> Vec<Building> {
    let mut out: Vec<Building> = Vec::new();
    let mut rng = if seed == 0 { 0xDEAD_BEEF } else { seed };
    // 도로에서 보도블럭 바깥쪽까지 거리 + 랜덤 여유
    let base_offset = 0.8_f32;
    for road in roads {
        for win in road.windows(2) {
            let (x0, y0) = win[0];
            let (x1, y1) = win[1];
            let dx = x1 - x0;
            let dy = y1 - y0;
            let len = (dx * dx + dy * dy).sqrt();
            if len < 0.3 {
                continue;
            }
            let tx = dx / len;
            let ty = dy / len;
            // 왼쪽 법선
            let (nlx, nly) = (-ty, tx);
            let mid_x = (x0 + x1) * 0.5;
            let mid_y = (y0 + y1) * 0.5;

            // 세그 길이에 비례해 개수 조절 (너무 긴 세그에 건물 하나만 있으면 티 남)
            let n_per_side = ((len / 2.0).ceil() as usize).clamp(1, 3);

            for side_sign in [1.0_f32, -1.0_f32] {
                if lcg_f32(&mut rng) < 0.35 {
                    continue; // 35% 확률로 스킵 (드문드문)
                }
                for k in 0..n_per_side {
                    // 세그를 따라 위치 분할
                    let t = if n_per_side == 1 {
                        0.5
                    } else {
                        (k as f32 + 0.5) / n_per_side as f32
                    };
                    let along_x = x0 + t * dx;
                    let along_y = y0 + t * dy;
                    // 도로에서 수직으로 떨어진 거리 (랜덤 여유)
                    let extra = lcg_f32(&mut rng) * 0.6;
                    let offset = (base_offset + extra) * side_sign;
                    let bx = along_x + offset * nlx;
                    let by = along_y + offset * nly;
                    // 크기 — 폭/깊이 0.5~1.4 m, 높이 0.8~3.5 m (1/10 RC 기준 실제 8~35m)
                    let w = 0.5 + lcg_f32(&mut rng) * 0.9;
                    let d = 0.5 + lcg_f32(&mut rng) * 0.9;
                    let h = 0.8 + lcg_f32(&mut rng) * 2.7;
                    // 도시 건물 색감 — 중채도 회색/베이지/하늘회색 중 하나
                    let base = 110 + (lcg_u32(&mut rng) % 60) as u8;
                    let tint_kind = lcg_u32(&mut rng) % 4;
                    let color = match tint_kind {
                        0 => [base, base, base],                       // pure gray
                        1 => [base, base.saturating_sub(10), base.saturating_sub(18)], // beige
                        2 => [base.saturating_sub(12), base, base.saturating_add(10).min(220)], // cool blue-gray
                        _ => [base.saturating_sub(8), base.saturating_sub(4), base], // slight lavender
                    };
                    let mut adj = mid_x; // just to suppress warnings on unused variables
                    adj += mid_y * 0.0;
                    let _ = adj;
                    out.push(Building {
                        x: bx,
                        y: by,
                        width_m: w,
                        depth_m: d,
                        height_m: h,
                        color,
                    });
                }
            }
        }
    }
    out
}

/// POV 이미지에 건물들을 투영.
/// `max_dist_m` 이내의 건물만 렌더 — 멀면 픽셀 변화 없이 cost 만.
pub fn render_buildings(
    img: &mut RgbImage,
    buildings: &[Building],
    pose: &CarPose,
    cam_left_offset: f32,
    cam_height: f32,
    focal_px: f32,
    max_dist_m: f32,
) {
    let (iw, ih) = (img.width(), img.height());
    let c = pose.heading.cos();
    let s = pose.heading.sin();

    // 거리순 정렬 (먼 것부터 그려서 가까운 게 위에 덮이도록 — painter's algorithm)
    let mut visible: Vec<(f32, &Building)> = buildings
        .iter()
        .filter_map(|b| {
            let dx = b.x - pose.x;
            let dy = b.y - pose.y;
            let d2 = dx * dx + dy * dy;
            if d2 > max_dist_m * max_dist_m {
                return None;
            }
            let forward = dx * c + dy * s;
            if forward < 0.5 {
                return None;
            }
            Some((d2, b))
        })
        .collect();
    visible.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    for (_, b) in visible {
        // 건물 AABB
        let (bx0, bx1) = (b.x - b.width_m * 0.5, b.x + b.width_m * 0.5);
        let (by0, by1) = (b.y - b.depth_m * 0.5, b.y + b.depth_m * 0.5);
        let bz_top = b.height_m;

        // 면당 샘플 수 — 가까울수록 더 촘촘히 (건물 크기 비례)
        let n: usize = {
            let dist = ((b.x - pose.x).powi(2) + (b.y - pose.y).powi(2)).sqrt();
            let k = (b.width_m.max(b.height_m) * 50.0 / dist.max(1.0)) as usize;
            k.clamp(10, 26)
        };
        let step = 1.0 / (n as f32);

        // 벽 색 — 방향별로 약간 shading (햇빛 가정 west→east)
        let wall_color = Rgb(b.color);
        let wall_shadow = Rgb([
            b.color[0].saturating_sub(25),
            b.color[1].saturating_sub(25),
            b.color[2].saturating_sub(25),
        ]);
        let top_color = Rgb([
            b.color[0].saturating_sub(35),
            b.color[1].saturating_sub(35),
            b.color[2].saturating_sub(30),
        ]);

        let mut paint = |wx: f32, wy: f32, wz: f32, col: Rgb<u8>| {
            if let Some((u, v)) = project_world_point(
                wx,
                wy,
                wz,
                pose,
                cam_left_offset,
                cam_height,
                focal_px,
                iw,
                ih,
            ) {
                let uu = u.clamp(0, iw as i32 - 1) as u32;
                let vv = v.clamp(0, ih as i32 - 1) as u32;
                img.put_pixel(uu, vv, col);
            }
        };

        // Top face (옥상)
        for i in 0..=n {
            for j in 0..=n {
                let wx = bx0 + (i as f32 * step) * (bx1 - bx0);
                let wy = by0 + (j as f32 * step) * (by1 - by0);
                paint(wx, wy, bz_top, top_color);
            }
        }
        // West wall (x=bx0) — 동향 벽 밝게
        for i in 0..=n {
            for j in 0..=n {
                let wy = by0 + (i as f32 * step) * (by1 - by0);
                let wz = (j as f32 * step) * bz_top;
                paint(bx0, wy, wz, wall_color);
            }
        }
        // East wall (x=bx1) — 서향 벽, 그림자 (해가 west 에서)
        for i in 0..=n {
            for j in 0..=n {
                let wy = by0 + (i as f32 * step) * (by1 - by0);
                let wz = (j as f32 * step) * bz_top;
                paint(bx1, wy, wz, wall_shadow);
            }
        }
        // South wall (y=by0)
        for i in 0..=n {
            for j in 0..=n {
                let wx = bx0 + (i as f32 * step) * (bx1 - bx0);
                let wz = (j as f32 * step) * bz_top;
                paint(wx, by0, wz, wall_color);
            }
        }
        // North wall (y=by1)
        for i in 0..=n {
            for j in 0..=n {
                let wx = bx0 + (i as f32 * step) * (bx1 - bx0);
                let wz = (j as f32 * step) * bz_top;
                paint(wx, by1, wz, wall_shadow);
            }
        }
    }
}

// 간단한 LCG (결정적 건물 배치용)
fn lcg_u32(s: &mut u64) -> u32 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*s >> 32) as u32
}
fn lcg_f32(s: &mut u64) -> f32 {
    (lcg_u32(s) as f32) / (u32::MAX as f32)
}
