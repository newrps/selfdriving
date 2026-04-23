#!/usr/bin/env python3
"""시뮬레이션 결과 시각화 — trajectory.csv + tick PNG 들을 한 요약 이미지로."""
import csv, os, sys
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.image as mpimg
import numpy as np

ROOT = Path(__file__).parent
OUT_DIR = Path(os.environ.get("SIM_OUT", ROOT / "sim_output"))

CSV_PATH = OUT_DIR / "trajectory.csv"
if not CSV_PATH.exists():
    print(f"❌ {CSV_PATH} 없음. 먼저 `cargo run -p car_sim --release` 실행")
    sys.exit(1)

TRACK_R = float(os.environ.get("TRACK_R", 3.0))
LANE_HW = float(os.environ.get("LANE_HW", 0.3))

# --- CSV 읽기 ---
rows = []
with open(CSV_PATH) as f:
    r = csv.DictReader(f)
    for row in r:
        rows.append(row)

xs = [float(r['x_m']) for r in rows]
ys = [float(r['y_m']) for r in rows]
hs = [float(r['heading_deg']) for r in rows]
vs = [float(r['speed_mps']) for r in rows]
st = [float(r['steering_cmd_pct']) for r in rows]
th = [float(r['throttle_cmd_pct']) for r in rows]
errs = [float(r['lane_err_m']) for r in rows]
on  = [r['on_track'] == 'true' for r in rows]
times = [float(r['time_s']) for r in rows]

# --- 샘플 프레임 찾기 ---
sample_files = sorted(OUT_DIR.glob("tick*_L.png"))
# 최대 6개 골라서 균등 간격으로
if len(sample_files) > 6:
    idxs = np.linspace(0, len(sample_files)-1, 6, dtype=int)
    sample_files = [sample_files[i] for i in idxs]

# --- 플롯 ---
fig = plt.figure(figsize=(16, 10), constrained_layout=True)
gs = fig.add_gridspec(3, 6, height_ratios=[3.2, 1.2, 1.4])

# (1) 궤적 — 위 왼쪽 큰 영역
ax_traj = fig.add_subplot(gs[0, :3])
# 차선 띠
outer = Circle((0,0), TRACK_R + LANE_HW, fill=False, ec='0.3', lw=1.2)
inner = Circle((0,0), TRACK_R - LANE_HW, fill=False, ec='0.3', lw=1.2)
center = Circle((0,0), TRACK_R, fill=False, ec='0.6', lw=1, ls='--')
ax_traj.add_patch(outer); ax_traj.add_patch(inner); ax_traj.add_patch(center)
# 도로를 반투명하게 색칠
theta = np.linspace(0, 2*np.pi, 360)
road_x = np.concatenate([(TRACK_R-LANE_HW)*np.cos(theta), (TRACK_R+LANE_HW)*np.cos(theta[::-1])])
road_y = np.concatenate([(TRACK_R-LANE_HW)*np.sin(theta), (TRACK_R+LANE_HW)*np.sin(theta[::-1])])
ax_traj.fill(road_x, road_y, color='0.85', alpha=0.5, zorder=0)

# 궤적 (on/off 색 구분)
xs_arr = np.array(xs); ys_arr = np.array(ys); on_arr = np.array(on)
# 선: 시간순 컬러맵
from matplotlib.collections import LineCollection
pts = np.column_stack([xs_arr, ys_arr])
segs = np.stack([pts[:-1], pts[1:]], axis=1)
lc = LineCollection(segs, cmap='viridis', array=np.array(times[:-1]), lw=2.2)
ax_traj.add_collection(lc)

# off-track 지점 붉은 마커
if (~on_arr).any():
    ax_traj.scatter(xs_arr[~on_arr], ys_arr[~on_arr], c='red', s=6, zorder=5, label='이탈')
ax_traj.scatter(xs[0], ys[0], c='lime', s=80, ec='black', zorder=6, label='시작', marker='o')
ax_traj.scatter(xs[-1], ys[-1], c='red', s=80, ec='black', zorder=6, label='종료', marker='s')

# 화살표로 가끔 heading 표시
arrow_n = max(1, len(xs)//20)
for i in range(0, len(xs), arrow_n):
    hx = 0.18 * np.cos(np.radians(hs[i]))
    hy = 0.18 * np.sin(np.radians(hs[i]))
    ax_traj.arrow(xs[i], ys[i], hx, hy, head_width=0.1, head_length=0.08,
                  fc='navy', ec='navy', alpha=0.55, lw=0.6)

ax_traj.set_xlim(-(TRACK_R+1), TRACK_R+1)
ax_traj.set_ylim(-(TRACK_R+1), TRACK_R+1)
ax_traj.set_aspect('equal')
ax_traj.grid(True, alpha=0.3)
ax_traj.set_xlabel('x (m)')
ax_traj.set_ylabel('y (m)')
ax_traj.set_title(f'주행 궤적 — 반경 {TRACK_R}m 트랙, 차선폭 {LANE_HW*2:.1f}m',
                  fontsize=12, weight='bold')
ax_traj.legend(loc='upper right', fontsize=9)

# (2) 차선 이탈 오차 — 상단 오른쪽
ax_err = fig.add_subplot(gs[0, 3:])
ax_err.axhspan(-LANE_HW, LANE_HW, color='lightgreen', alpha=0.35, label='차선 내부')
ax_err.axhline(0, color='k', lw=0.7, ls='--', alpha=0.5)
ax_err.plot(times, errs, color='darkblue', lw=1.3)
ax_err.set_xlabel('시간 (s)')
ax_err.set_ylabel('중심선 오차 (m, + = 바깥)')
ax_err.set_title('차선 중심 추종 오차', fontsize=12, weight='bold')
ax_err.grid(True, alpha=0.3)
ax_err.legend(loc='upper right', fontsize=9)

# (3) 명령 시계열 — 중단
ax_cmd = fig.add_subplot(gs[1, :])
ax_cmd.plot(times, st, label='조향 명령 (%)', color='crimson', lw=1.2)
ax_cmd.plot(times, th, label='스로틀 명령 (%)', color='teal', lw=1.2)
ax_cmd.plot(times, np.array(vs)*30, label='속도 × 30 (m/s→%)', color='darkorange', lw=0.9, alpha=0.7)
ax_cmd.axhline(0, color='k', lw=0.5, alpha=0.5)
ax_cmd.set_xlabel('시간 (s)')
ax_cmd.set_ylabel('명령값 (%)')
ax_cmd.set_title('시간별 명령 & 속도', fontsize=11)
ax_cmd.grid(True, alpha=0.3)
ax_cmd.legend(loc='upper right', fontsize=9, ncol=3)

# (4) 좌카메라 샘플 프레임 6개 — 하단
for idx, fpath in enumerate(sample_files):
    ax = fig.add_subplot(gs[2, idx])
    img = mpimg.imread(fpath)
    ax.imshow(img)
    ax.set_xticks([]); ax.set_yticks([])
    tick_num = int(fpath.stem.split('tick')[1].split('_')[0])
    t_s = tick_num / 30.0
    ax.set_title(f't={t_s:.1f}s', fontsize=9)

fig.suptitle(
    f"🚗 자율주행 RC카 시뮬레이션 리포트  |  "
    f"총 {len(rows)} ticks ({times[-1]:.1f}s)  |  "
    f"이탈 횟수 {sum(1 for o in on if not o)} frames",
    fontsize=14, weight='bold'
)

out_path = OUT_DIR / "sim_report.png"
plt.savefig(out_path, dpi=120, bbox_inches='tight')
print(f"✅ 저장: {out_path}")
