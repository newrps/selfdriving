"""Rust 시뮬레이터의 Python 미러 — 사용자가 cargo 설치 전에 동작을 미리 볼 수 있게.

같은 기하학(자전거 모델, 핀홀 투영, 트랙)을 numpy 로 구현.
"""
import os, csv
from pathlib import Path
import numpy as np
from PIL import Image

OUT_DIR = Path("/sessions/pensive-bold-sagan/mnt/selfdriving/car_project/car_sim/sim_output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 설정 (Rust main.rs 와 1:1 대응) ───────────────────────────────
TRACK_RADIUS = 3.0
LANE_WIDTH = 0.6
LANE_HW = LANE_WIDTH / 2
BASELINE = 0.12
FOV_DEG = 120.0
W, H = 160, 120
CAM_HEIGHT = 0.15
WHEELBASE = 0.25
SIM_HZ = 30.0
DT = 1.0 / SIM_HZ
TICKS = 600  # 20초 (한 바퀴 ~19m / 1.2m/s ≈ 16초)
SAVE_EVERY = 30
MAX_THROTTLE_PCT = 40

# 핀홀 focal length
HALF_FOV = np.radians(FOV_DEG) / 2
FOCAL_PX = W / (2 * np.tan(HALF_FOV))
CX, CY = W/2, H/2

print(f"focal_px = {FOCAL_PX:.2f}")

# ── 자전거 모델 ────────────────────────────────────────────────────
class CarPose:
    def __init__(self):
        self.x = TRACK_RADIUS
        self.y = 0.0
        self.heading = np.pi/2   # +y 방향
        self.speed = 0.0
    def step(self, throttle_pct, steering_deg, dt):
        MAX_MPS = 3.0
        TAU = 0.25
        MAX_STEER_DEG = 25.0
        target = (throttle_pct/100) * MAX_MPS
        alpha = min(dt / TAU, 1.0)
        self.speed += (target - self.speed) * alpha
        # 명령 관례: 음수 = 좌회전. 자전거 물리: 양수 δ = 좌회전(반시계). 부호 뒤집음.
        delta = np.radians(np.clip(-steering_deg, -MAX_STEER_DEG, MAX_STEER_DEG))
        self.x += self.speed * np.cos(self.heading) * dt
        self.y += self.speed * np.sin(self.heading) * dt
        if abs(WHEELBASE) > 1e-6:
            self.heading += self.speed/WHEELBASE * np.tan(delta) * dt

# ── 투영 ───────────────────────────────────────────────────────────
def project(wx, wy, pose, cam_left_offset):
    dx = wx - pose.x
    dy = wy - pose.y
    c, s = np.cos(pose.heading), np.sin(pose.heading)
    fwd = dx*c + dy*s
    left = -dx*s + dy*c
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

# ── 렌더 ───────────────────────────────────────────────────────────
def render_one(pose, cam_left_offset):
    img = np.zeros((H, W, 3), dtype=np.uint8)
    # 하늘 + 지면 그라데이션
    horizon = H//2
    for y in range(H):
        if y < horizon:
            t = y / horizon
            r = int(120 + (180-120)*t); g = int(170 + (210-170)*t); b = int(230 + (240-230)*t)
        else:
            t = (y-horizon) / (H - horizon)
            gray = int(55 + (90-55)*t)
            r = g = b = gray
        img[y, :, 0] = r; img[y, :, 1] = g; img[y, :, 2] = b

    # 차선 샘플
    r_in, r_mid, r_out = TRACK_RADIUS - LANE_HW, TRACK_RADIUS, TRACK_RADIUS + LANE_HW
    lines = [(r_in,(240,240,240),False), (r_mid,(250,210,60),True), (r_out,(240,240,240),False)]
    samples = max(int(np.ceil(r_out * 2*np.pi / 0.05)), 1000)
    for i in range(samples):
        theta = i * 2*np.pi / samples
        for radius, color, dashed in lines:
            if dashed and (i//8) % 2 == 0: continue
            wx = radius * np.cos(theta)
            wy = radius * np.sin(theta)
            proj = project(wx, wy, pose, cam_left_offset)
            if proj is None: continue
            u, v = proj
            for du in range(2):
                for dv in range(2):
                    uu = min(max(u+du, 0), W-1)
                    vv = min(max(v+dv, 0), H-1)
                    img[vv, uu] = color
    return img

# ── 차선 중앙 추종 휴리스틱 ────────────────────────────────────────
def lane_center_model(frame_left):
    # 하반부에서 흰 픽셀 중심 찾기
    lower = frame_left[H//2:, :, :]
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
    return steering, 0.35, min(count / 300, 1.0)

def to_command(steer_norm, throttle_norm, max_throttle=MAX_THROTTLE_PCT):
    th = int(throttle_norm * max_throttle)
    st = int(steer_norm * 100)
    return max(-100, min(100, st)), max(-100, min(100, th))

# ── 시뮬 루프 ─────────────────────────────────────────────────────
pose = CarPose()
traj = []
total_dist = 0.0
for tick in range(TICKS):
    t = tick * DT
    left = render_one(pose, BASELINE/2)
    right = render_one(pose, -BASELINE/2)

    steer_norm, throttle_norm, conf = lane_center_model(left)
    st_cmd, th_cmd = to_command(steer_norm, throttle_norm)

    prev = (pose.x, pose.y)
    pose.step(th_cmd, st_cmd * 0.45, DT)
    total_dist += np.hypot(pose.x - prev[0], pose.y - prev[1])

    r = np.hypot(pose.x, pose.y)
    lane_err = r - TRACK_RADIUS
    on_track = abs(lane_err) <= LANE_HW

    traj.append({
        'tick': tick, 'time_s': t,
        'x_m': pose.x, 'y_m': pose.y,
        'heading_deg': np.degrees(pose.heading),
        'speed_mps': pose.speed,
        'steering_cmd_pct': st_cmd, 'throttle_cmd_pct': th_cmd,
        'lane_err_m': lane_err, 'on_track': str(on_track).lower()
    })

    if tick % SAVE_EVERY == 0:
        Image.fromarray(left).save(OUT_DIR / f"tick{tick:04d}_L.png")
        Image.fromarray(right).save(OUT_DIR / f"tick{tick:04d}_R.png")
        print(f"  t={t:5.2f}s pos=({pose.x:+.2f},{pose.y:+.2f}) h={np.degrees(pose.heading):+6.1f}° "
              f"v={pose.speed:.2f}m/s st={st_cmd:+4d}% th={th_cmd:+4d}% err={lane_err:+.2f}m "
              f"{'✅' if on_track else '⚠️'}")

# CSV 저장
keys = ['tick','time_s','x_m','y_m','heading_deg','speed_mps',
        'steering_cmd_pct','throttle_cmd_pct','lane_err_m','on_track']
with open(OUT_DIR / "trajectory.csv", 'w') as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for row in traj:
        w.writerow(row)

print(f"\n총 주행 거리 {total_dist:.2f}m, 최종 pose ({pose.x:+.2f}, {pose.y:+.2f})")
print(f"저장: {OUT_DIR}")
