"""폴리라인 트랙 — waypoint 리스트(경위도) → 미터 → 스케일 → 아크길이 파라미터화.

원형 트랙(Track.circle) 을 일반화한 버전. 주요 연산:

* `closest_point(x, y)` → 트랙 중심선까지 **부호 있는 거리** (좌측 +, 우측 -? 이건 아래 표기 참고)
  + 표준: 우측 양수(도로가 왼쪽에 있을 때 오차 음). preview_sim 에선 "중심선 ↔ 차" 의 부호를 lane_err_m 로 씀.
* `centerline_points(n)` → 시각화용 중심선 폴리라인
* `lane_edges(side_m)` → 좌/우 차선 가장자리 폴리라인 (offset curve)
"""
from __future__ import annotations
import json, math
from pathlib import Path
from typing import List, Tuple

import numpy as np


def latlon_to_local_m(lon_deg: float, lat_deg: float, lon0: float, lat0: float) -> Tuple[float, float]:
    """Equirectangular approximation: 한국 안이면 오차 <1% 정도."""
    R = 6378137.0  # WGS84 equatorial
    x = math.radians(lon_deg - lon0) * R * math.cos(math.radians(lat0))
    y = math.radians(lat_deg - lat0) * R
    return x, y


class PolylineTrack:
    """
    waypoints_m: (N, 2) numpy. 이미 스케일된 **시뮬 좌표계 미터**. 원점은 첫 waypoint.
    lane_width_m: 차선 전체 폭 (중심선 기준 ±half).
    """

    def __init__(self, waypoints_m: np.ndarray, lane_width_m: float = 0.6, name: str = "polyline"):
        assert waypoints_m.ndim == 2 and waypoints_m.shape[1] == 2 and len(waypoints_m) >= 2
        self.waypoints = waypoints_m.astype(np.float64)
        self.lane_width = lane_width_m
        self.lane_hw = lane_width_m / 2
        self.name = name

        # 세그먼트 벡터 + 누적 아크길이
        self.segs = self.waypoints[1:] - self.waypoints[:-1]
        self.seg_len = np.linalg.norm(self.segs, axis=1)  # (N-1,)
        self.seg_tangent = self.segs / np.maximum(self.seg_len[:, None], 1e-9)
        self.seg_normal_left = np.column_stack([-self.seg_tangent[:, 1], self.seg_tangent[:, 0]])
        self.cum_s = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.total_length = float(self.cum_s[-1])

    @classmethod
    def from_scenario_file(cls, path: str | Path) -> "PolylineTrack":
        with open(path) as f:
            scn = json.load(f)
        wp = np.array([[w[0], w[1]] for w in scn["waypoints"]], dtype=np.float64)
        name = scn.get("name", Path(path).stem if isinstance(path, (str, Path)) else "route")

        if scn.get("waypoints_are_local_m", False):
            # 이미 시뮬 좌표계 미터 (원형 트랙 등 절차적 생성 시나리오)
            return cls(wp, lane_width_m=0.6, name=name)

        # WGS84 lon/lat → 로컬 미터 → 스케일
        lon0, lat0 = float(wp[0, 0]), float(wp[0, 1])
        xs_m, ys_m = [], []
        for lon, lat in wp:
            x, y = latlon_to_local_m(lon, lat, lon0, lat0)
            xs_m.append(x); ys_m.append(y)
        xs_m = np.array(xs_m); ys_m = np.array(ys_m)

        scale = float(scn.get("scale_m_per_km", 1.0))  # sim_m per real_km
        xs_sim = xs_m * scale * 1e-3
        ys_sim = ys_m * scale * 1e-3
        pts = np.column_stack([xs_sim, ys_sim])
        return cls(pts, lane_width_m=0.6, name=name)

    # ---- 쿼리 API ----

    def closest_point(self, x: float, y: float) -> tuple[int, float, float, float]:
        """
        (세그 idx, 세그내 param t ∈ [0,1], 부호있는 법선거리 (좌+/우-), 누적 s).
        부호: 차량이 진행방향 **왼쪽** 에 있을 때 +, 오른쪽에 있을 때 -.
        """
        p = np.array([x, y])
        # 모든 세그에 대한 최단 점 계산 (N-1 개 — 서울-진도 25 이면 24. OK)
        rel = p - self.waypoints[:-1]          # (N-1, 2)
        t = np.sum(rel * self.seg_tangent, axis=1) / np.maximum(self.seg_len, 1e-9)
        t_clamped = np.clip(t, 0.0, 1.0)
        foot = self.waypoints[:-1] + t_clamped[:, None] * self.segs
        dist = np.linalg.norm(p - foot, axis=1)
        idx = int(np.argmin(dist))
        # 부호: 법선 왼쪽 벡터와 내적
        signed = float(np.dot(p - foot[idx], self.seg_normal_left[idx]))
        s = float(self.cum_s[idx] + t_clamped[idx] * self.seg_len[idx])
        return idx, float(t_clamped[idx]), signed, s

    def on_road(self, x: float, y: float) -> bool:
        _, _, signed, _ = self.closest_point(x, y)
        return abs(signed) <= self.lane_hw

    def lane_edges(self, n_samples: int = 400) -> dict:
        """차선 가장자리 폴리라인. 세그 corner 에서 offset curve 가 꺾이므로 단순 버전."""
        ts = np.linspace(0, self.total_length, n_samples)
        center = np.array([self.s_to_point(s) for s in ts])
        tangents = np.array([self.s_to_tangent(s) for s in ts])
        normals_left = np.column_stack([-tangents[:, 1], tangents[:, 0]])
        inner = center - self.lane_hw * normals_left   # 오른쪽 가장자리 (-)
        outer = center + self.lane_hw * normals_left   # 왼쪽 가장자리 (+)
        return {"center": center, "left": outer, "right": inner}

    def s_to_point(self, s: float) -> np.ndarray:
        s = np.clip(s, 0.0, self.total_length)
        idx = int(np.searchsorted(self.cum_s, s, side="right") - 1)
        idx = max(0, min(idx, len(self.segs) - 1))
        t = (s - self.cum_s[idx]) / max(self.seg_len[idx], 1e-9)
        return self.waypoints[idx] + t * self.segs[idx]

    def s_to_tangent(self, s: float) -> np.ndarray:
        idx = int(np.searchsorted(self.cum_s, s, side="right") - 1)
        idx = max(0, min(idx, len(self.segs) - 1))
        return self.seg_tangent[idx]

    def starting_pose(self) -> tuple[float, float, float]:
        """첫 세그 방향을 heading 으로, 시작점은 waypoint[0]."""
        tan = self.seg_tangent[0]
        heading = math.atan2(tan[1], tan[0])
        return float(self.waypoints[0, 0]), float(self.waypoints[0, 1]), heading


if __name__ == "__main__":
    import sys
    scn_path = sys.argv[1] if len(sys.argv) > 1 else (
        Path(__file__).parent / "scenarios" / "seoul_jindo.json"
    )
    track = PolylineTrack.from_scenario_file(scn_path)
    print(f"트랙 '{track.name}'  waypoint {len(track.waypoints)}  총 길이 {track.total_length:.2f} m")
    print(f"시작: {track.waypoints[0]}   끝: {track.waypoints[-1]}")
    print(f"차선폭 {track.lane_width} m")
    # 세그 길이 분포
    print(f"세그 길이: min {track.seg_len.min():.2f} / mean {track.seg_len.mean():.2f} / max {track.seg_len.max():.2f}")
    # 샘플 쿼리
    x0, y0, h0 = track.starting_pose()
    print(f"시작 pose: x={x0:.2f}, y={y0:.2f}, heading={math.degrees(h0):.1f}°")
    idx, t, sgn, s = track.closest_point(x0, y0)
    print(f"시작점 closest: seg{idx} t={t:.3f} signed={sgn:.3f}m s={s:.2f}m")
    # 중간점
    mid = track.s_to_point(track.total_length / 2)
    print(f"중간점: ({mid[0]:.2f}, {mid[1]:.2f})")
