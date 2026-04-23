#!/usr/bin/env python3
"""폴리라인 시나리오용 시뮬 시각화. scenario_meta.json 이 있으면 트랙 모양을 렌더."""
import csv, json, os, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.collections import LineCollection

ROOT = Path(__file__).parent
OUT_DIR = Path(os.environ.get("SIM_OUT", str(ROOT / "sim_output_polyline")))

CSV_PATH = OUT_DIR / "trajectory.csv"
META_PATH = OUT_DIR / "scenario_meta.json"
if not CSV_PATH.exists():
    print(f"❌ {CSV_PATH} 없음"); sys.exit(1)
if not META_PATH.exists():
    print(f"❌ {META_PATH} 없음"); sys.exit(1)

with open(META_PATH) as f:
    meta = json.load(f)
wp = np.array(meta["waypoints"])
lane_hw = meta["lane_width_m"] / 2
total_len = meta["track_length_m"]
scenario = meta["scenario"]

# polyline offset for lane edges (sample dense center, offset by normal)
segs = wp[1:] - wp[:-1]
seg_len = np.linalg.norm(segs, axis=1)
cum = np.concatenate([[0.0], np.cumsum(seg_len)])

def s_to_xy(s):
    idx = int(np.searchsorted(cum, s, side="right") - 1)
    idx = max(0, min(idx, len(segs) - 1))
    t = (s - cum[idx]) / max(seg_len[idx], 1e-9)
    return wp[idx] + t * segs[idx], segs[idx] / max(seg_len[idx], 1e-9)

ss = np.linspace(0, total_len, 400)
center_pts = []
left_edge = []
right_edge = []
for s in ss:
    xy, tan = s_to_xy(s)
    n_left = np.array([-tan[1], tan[0]])
    center_pts.append(xy)
    left_edge.append(xy + lane_hw * n_left)
    right_edge.append(xy - lane_hw * n_left)
center_pts = np.array(center_pts)
left_edge = np.array(left_edge)
right_edge = np.array(right_edge)

# CSV 읽기
rows = []
with open(CSV_PATH) as f:
    for r in csv.DictReader(f):
        rows.append(r)
xs = np.array([float(r['x_m']) for r in rows])
ys = np.array([float(r['y_m']) for r in rows])
hs = np.array([float(r['heading_deg']) for r in rows])
vs = np.array([float(r['speed_mps']) for r in rows])
st = np.array([float(r['steering_cmd_pct']) for r in rows])
th = np.array([float(r['throttle_cmd_pct']) for r in rows])
errs = np.array([float(r['lane_err_m']) for r in rows])
on = np.array([r['on_track'] == 'true' for r in rows])
times = np.array([float(r['time_s']) for r in rows])
prog = np.array([float(r.get('progress', 0)) for r in rows])

# Plot
fig = plt.figure(figsize=(17, 11), constrained_layout=True)
gs = fig.add_gridspec(3, 6, height_ratios=[3.2, 1.2, 1.4])

# (1) Track + trajectory
ax = fig.add_subplot(gs[0, :3])
# 차선 띠를 채색
pol_x = np.concatenate([left_edge[:, 0], right_edge[::-1, 0]])
pol_y = np.concatenate([left_edge[:, 1], right_edge[::-1, 1]])
ax.fill(pol_x, pol_y, color='0.87', alpha=0.5, zorder=0)
ax.plot(left_edge[:, 0], left_edge[:, 1], color='0.35', lw=1, zorder=1)
ax.plot(right_edge[:, 0], right_edge[:, 1], color='0.35', lw=1, zorder=1)
ax.plot(center_pts[:, 0], center_pts[:, 1], color='0.65', lw=0.8, ls='--', zorder=1)

# waypoints 강조
ax.scatter(wp[:, 0], wp[:, 1], c='orange', s=18, zorder=3, ec='black', lw=0.5, label='waypoints')

# 궤적 color=시간
pts = np.column_stack([xs, ys])
segs_traj = np.stack([pts[:-1], pts[1:]], axis=1)
lc = LineCollection(segs_traj, cmap='viridis', array=times[:-1], lw=2.2, zorder=4)
ax.add_collection(lc)
if (~on).any():
    ax.scatter(xs[~on], ys[~on], c='red', s=6, zorder=5, label='이탈')
ax.scatter(xs[0], ys[0], c='lime', s=90, ec='black', zorder=6, marker='o', label='서울 시작')
ax.scatter(xs[-1], ys[-1], c='red', s=90, ec='black', zorder=6, marker='s', label='종료')
ax.scatter(wp[-1, 0], wp[-1, 1], c='gold', s=130, ec='black', zorder=5, marker='*', label='진도 (목표)')

# waypoint 라벨 일부
for i, (x, y) in enumerate(wp):
    if i in (0, 3, 7, 13, 18, 22, 25) or i == len(wp) - 1:
        ax.annotate(f' {i}', (x, y), fontsize=7, color='dimgray')

ax.set_aspect('equal')
ax.grid(True, alpha=0.3)
ax.set_xlabel('x (m)')
ax.set_ylabel('y (m)')
ax.set_title(f'시나리오: {scenario}  |  트랙 {total_len:.1f}m  |  진행도 {prog[-1]*100:.1f}%',
             fontsize=12, weight='bold')
ax.legend(loc='upper right', fontsize=8)

# (2) 차선 오차
ax_err = fig.add_subplot(gs[0, 3:])
ax_err.axhspan(-lane_hw, lane_hw, color='lightgreen', alpha=0.35, label='차선 내부')
ax_err.axhline(0, color='k', lw=0.7, ls='--', alpha=0.5)
ax_err.plot(times, errs, color='darkblue', lw=1.1)
ax_err.set_xlabel('시간 (s)')
ax_err.set_ylabel('중심선 오차 (m, + = 왼쪽)')
ax_err.set_title(f'차선 추종 오차  |  RMS {np.sqrt((errs**2).mean()):.3f}m  '
                 f'max |{np.abs(errs).max():.2f}|m  on-track {on.mean()*100:.1f}%',
                 fontsize=11, weight='bold')
ax_err.grid(True, alpha=0.3)
ax_err.legend(loc='upper right', fontsize=9)

# (3) 명령 시계열
ax_cmd = fig.add_subplot(gs[1, :])
ax_cmd.plot(times, st, label='조향 (%)', color='crimson', lw=1.1)
ax_cmd.plot(times, th, label='스로틀 (%)', color='teal', lw=1.1)
ax_cmd.plot(times, vs * 30, label='속도×30', color='darkorange', lw=0.9, alpha=0.7)
ax_cmd.plot(times, prog * 100, label='진행도 (%)', color='purple', lw=1.2, alpha=0.6)
ax_cmd.axhline(0, color='k', lw=0.4, alpha=0.4)
ax_cmd.set_xlabel('시간 (s)')
ax_cmd.set_ylabel('값')
ax_cmd.grid(True, alpha=0.3)
ax_cmd.legend(loc='upper right', fontsize=9, ncol=4)

# (4) POV 샘플 프레임
sample_files = sorted(OUT_DIR.glob("tick*_L.png"))
if len(sample_files) > 6:
    idxs = np.linspace(0, len(sample_files) - 1, 6, dtype=int)
    sample_files = [sample_files[i] for i in idxs]
for i, fp in enumerate(sample_files):
    axf = fig.add_subplot(gs[2, i])
    try:
        img = mpimg.imread(fp)
        axf.imshow(img)
    except Exception as e:
        axf.text(0.5, 0.5, str(e), ha='center', va='center')
    axf.set_xticks([]); axf.set_yticks([])
    tick_num = int(fp.stem.split('tick')[1].split('_')[0])
    axf.set_title(f't={tick_num/30.0:.1f}s', fontsize=9)

fig.suptitle(
    f"🚗 자율주행 RC — {scenario}  |  "
    f"{len(rows)} ticks ({times[-1]:.1f}s)  |  "
    f"이탈 {int((~on).sum())} frames",
    fontsize=14, weight='bold'
)

out = OUT_DIR / "sim_report.png"
plt.savefig(out, dpi=115, bbox_inches='tight')
print(f"✅ 저장: {out}")
