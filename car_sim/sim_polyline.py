"""폴리라인 시나리오용 시뮬레이터.

기존 `preview_sim.py` (원형 트랙) 를 일반화. 폴리라인 트랙 + 동일한 자전거 모델
+ 동일한 차선추종 휴리스틱. 렌더/휴리스틱/물리 전부 `preview_sim.py` 와 같은 공식.

사용법:
    python3 sim_polyline.py                                  # 기본: scenarios/seoul_jindo.json
    python3 sim_polyline.py scenarios/seoul_jindo.json 1800  # 1800 틱 (60 s)
    SIM_SCENARIO=scenarios/seoul_jindo.json python3 sim_polyline.py
"""
from __future__ import annotations
import os, sys, csv, math
from pathlib import Path
import numpy as np
from PIL import Image

from polyline_track import PolylineTrack

ROOT = Path(__file__).parent
OUT_DIR = Path(os.environ.get("SIM_OUT", str(ROOT / "sim_output_polyline")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 카메라/차량 상수 (preview_sim 과 동일) ─────────────────────
BASELINE = 0.12
FOV_DEG = 120.0
W, H = 160, 120
CAM_HEIGHT = 0.15
WHEELBASE = 0.25
SIM_HZ = 30.0
DT = 1.0 / SIM_HZ
# PNG 저장 간격은 트랙 길이에 맞춰 결정 (총 ~30장 내외 되도록). main() 에서 계산.
SAVE_EVERY_DEFAULT = 30
MAX_THROTTLE_PCT = 85  # 긴 트랙 완주용

HALF_FOV = np.radians(FOV_DEG) / 2
FOCAL_PX = W / (2 * np.tan(HALF_FOV))
CX, CY = W / 2, H / 2


class CarPose:
    def __init__(self, x=0.0, y=0.0, heading=0.0):
        self.x = x
        self.y = y
        self.heading = heading
        self.speed = 0.0

    def step(self, throttle_pct, steering_deg, dt):
        MAX_MPS = 3.0
        TAU = 0.25
        MAX_STEER_DEG = 25.0
        target = (throttle_pct / 100) * MAX_MPS
        alpha = min(dt / TAU, 1.0)
        self.speed += (target - self.speed) * alpha
        # 명령: 음수=좌. 물리: 양수 δ=좌회전. 부호 뒤집음.
        delta = np.radians(np.clip(-steering_deg, -MAX_STEER_DEG, MAX_STEER_DEG))
        self.x += self.speed * np.cos(self.heading) * dt
        self.y += self.speed * np.sin(self.heading) * dt
        if abs(WHEELBASE) > 1e-6:
            self.heading += self.speed / WHEELBASE * np.tan(delta) * dt


def project(wx, wy, pose: CarPose, cam_left_offset: float):
    dx = wx - pose.x
    dy = wy - pose.y
    c, s = np.cos(pose.heading), np.sin(pose.heading)
    fwd = dx * c + dy * s
    left = -dx * s + dy * c
    if fwd <= 0.05:
        return None
    left_rel = left - cam_left_offset
    x_cam = -left_rel
    y_cam = CAM_HEIGHT
    z_cam = fwd
    u = FOCAL_PX * x_cam / z_cam + CX
    v = FOCAL_PX * y_cam / z_cam + CY
    if not (0 <= u < W and 0 <= v < H):
        return None
    return int(u), int(v)


def render_one(pose: CarPose, cam_left_offset: float, track: PolylineTrack):
    img = np.zeros((H, W, 3), dtype=np.uint8)
    # 하늘/지면 그라데이션 (preview_sim 과 동일)
    horizon = H // 2
    for y in range(H):
        if y < horizon:
            t = y / horizon
            r = int(120 + (180 - 120) * t)
            g = int(170 + (210 - 170) * t)
            b = int(230 + (240 - 230) * t)
        else:
            t = (y - horizon) / (H - horizon)
            gray = int(55 + (90 - 55) * t)
            r = g = b = gray
        img[y, :, 0] = r
        img[y, :, 1] = g
        img[y, :, 2] = b

    # ── 폴리라인 차선 샘플링 ──
    # 차량 앞/뒤 15m 범위만 샘플 (멀리까지 그릴 필요 없음, 성능)
    _, _, _, s_car = track.closest_point(pose.x, pose.y)
    s_min = max(0.0, s_car - 2.0)
    s_max = min(track.total_length, s_car + 20.0)
    # 샘플 간격 5cm 수준
    n = max(8, int((s_max - s_min) / 0.05))
    s_samples = np.linspace(s_min, s_max, n)
    hw = track.lane_hw

    for k, s in enumerate(s_samples):
        c = track.s_to_point(s)
        tan = track.s_to_tangent(s)
        normal_left = np.array([-tan[1], tan[0]])
        # 중심선 (노랑 점선)
        points_colors = [
            (c + hw * normal_left, (240, 240, 240), False),  # 왼쪽 흰
            (c - hw * normal_left, (240, 240, 240), False),  # 오른쪽 흰
            (c, (250, 210, 60), True),                       # 중심 노랑 점선
        ]
        for pt, color, dashed in points_colors:
            if dashed and (k // 8) % 2 == 0:
                continue
            proj = project(pt[0], pt[1], pose, cam_left_offset)
            if proj is None:
                continue
            u, v = proj
            for du in range(2):
                for dv in range(2):
                    uu = min(max(u + du, 0), W - 1)
                    vv = min(max(v + dv, 0), H - 1)
                    img[vv, uu] = color
    return img


def lane_center_model(frame_left):
    """하반부 흰 픽셀 중심 → 조향. preview_sim 과 동일."""
    lower = frame_left[H // 2:, :, :]
    brightness = lower.mean(axis=2) / 255
    blue = lower[:, :, 2] / 255
    white_mask = (brightness > 0.75) & (blue > 0.6)
    count = white_mask.sum()
    if count < 5:
        return 0.0, 0.35 * 0.3, 0.05
    ys, xs = np.where(white_mask)
    u_bar = xs.mean()
    err = (u_bar - CX) / CX
    steering = np.clip(err * 1.2, -1, 1)
    # 조향이 클수록 스로틀을 줄임 (안전)
    base_throttle = 0.85
    throttle = base_throttle * (1.0 - 0.4 * abs(steering))
    return steering, throttle, min(count / 300, 1.0)


def to_command(steer_norm, throttle_norm, max_throttle=MAX_THROTTLE_PCT):
    th = int(throttle_norm * max_throttle)
    st = int(steer_norm * 100)
    return max(-100, min(100, st)), max(-100, min(100, th))


def main():
    scn_arg = os.environ.get("SIM_SCENARIO") or (
        sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "scenarios" / "seoul_jindo.json")
    )
    ticks_arg = int(os.environ.get("SIM_TICKS") or (
        sys.argv[2] if len(sys.argv) > 2 else 2400
    ))

    track = PolylineTrack.from_scenario_file(scn_arg)
    # 긴 트랙은 PNG 저장 간격을 늘려서 총 이미지 ~30장 내외로 유지
    est_ticks_to_finish = int(track.total_length / max(1.5, 0.1) * SIM_HZ) + 60
    save_every = max(30, est_ticks_to_finish // 30)
    print(f"📍 시나리오: {track.name}  길이 {track.total_length:.1f} m  waypoint {len(track.waypoints)}  save_every={save_every}")

    # 시작 pose 를 트랙 첫 세그 방향으로
    x0, y0, h0 = track.starting_pose()
    pose = CarPose(x=x0, y=y0, heading=h0)

    traj = []
    total_dist = 0.0
    saved_frames = 0
    for tick in range(ticks_arg):
        t = tick * DT
        left = render_one(pose, BASELINE / 2, track)
        right = render_one(pose, -BASELINE / 2, track)

        steer_norm, throttle_norm, conf = lane_center_model(left)
        st_cmd, th_cmd = to_command(steer_norm, throttle_norm)

        prev = (pose.x, pose.y)
        pose.step(th_cmd, st_cmd * 0.45, DT)
        total_dist += np.hypot(pose.x - prev[0], pose.y - prev[1])

        _, _, signed, s_along = track.closest_point(pose.x, pose.y)
        lane_err = signed           # 왼쪽 +, 오른쪽 -
        on_track = abs(lane_err) <= track.lane_hw
        progress = s_along / track.total_length

        traj.append({
            'tick': tick, 'time_s': t,
            'x_m': pose.x, 'y_m': pose.y,
            'heading_deg': np.degrees(pose.heading),
            'speed_mps': pose.speed,
            'steering_cmd_pct': st_cmd, 'throttle_cmd_pct': th_cmd,
            'lane_err_m': lane_err, 'on_track': str(on_track).lower(),
            'progress': progress, 's_m': s_along,
        })

        if tick % save_every == 0:
            Image.fromarray(left).save(OUT_DIR / f"tick{tick:04d}_L.png")
            Image.fromarray(right).save(OUT_DIR / f"tick{tick:04d}_R.png")
            saved_frames += 1
            print(f"  t={t:5.2f}s pos=({pose.x:+.2f},{pose.y:+.2f}) h={np.degrees(pose.heading):+6.1f}° "
                  f"v={pose.speed:.2f}m/s st={st_cmd:+4d}% th={th_cmd:+4d}% "
                  f"err={lane_err:+.2f}m s={s_along:.1f}/{track.total_length:.1f}m "
                  f"{'✅' if on_track else '⚠️'}")

        # 도착했으면 종료
        if progress >= 0.99:
            print(f"🏁 트랙 끝에 도달. t={t:.1f}s, tick={tick}")
            break

    # CSV
    keys = ['tick', 'time_s', 'x_m', 'y_m', 'heading_deg', 'speed_mps',
            'steering_cmd_pct', 'throttle_cmd_pct', 'lane_err_m', 'on_track',
            'progress', 's_m']
    with open(OUT_DIR / "trajectory.csv", 'w') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in traj:
            w.writerow(row)

    # 메타데이터 (visualize 에서 읽음)
    meta = {
        'scenario': track.name,
        'scenario_path': str(scn_arg),
        'track_length_m': track.total_length,
        'lane_width_m': track.lane_width,
        'waypoints': [[float(p[0]), float(p[1])] for p in track.waypoints],
    }
    import json as _json
    with open(OUT_DIR / "scenario_meta.json", 'w') as f:
        _json.dump(meta, f, indent=2)

    # 요약 통계
    errs = np.array([r['lane_err_m'] for r in traj])
    on_ratio = sum(1 for r in traj if r['on_track'] == 'true') / len(traj)
    progress_final = traj[-1]['progress']
    print(f"\n🏁 결과 ({track.name}):")
    print(f"   총 틱 {len(traj)}  시간 {traj[-1]['time_s']:.1f}s  주행 거리 {total_dist:.2f} m")
    print(f"   진행도 {progress_final*100:.1f}%  on-track 비율 {on_ratio*100:.1f}%")
    print(f"   차선 오차 RMS {np.sqrt((errs**2).mean()):.3f} m  |  max |{np.abs(errs).max():.3f}| m")
    print(f"   저장: {OUT_DIR}")


if __name__ == "__main__":
    main()
