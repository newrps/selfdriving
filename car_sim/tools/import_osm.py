#!/usr/bin/env python3
"""
OpenStreetMap (Overpass API) → car_sim 시나리오 JSON 임포터.

사용 예:
  python3 car_sim/tools/import_osm.py \
      --bbox 37.494,127.022,37.502,127.033 \
      --name gangnam \
      --out car_sim/scenarios/gangnam.json

동작:
  1. Overpass API 에서 bbox 내 highway=primary|secondary|tertiary|residential 도로 way 들 fetch.
     동시에 highway=crossing (횡단보도) 와 highway=traffic_signals (신호등) 노드도 받음.
  2. way 의 node 를 이어 undirected 그래프를 만들고, 가장 큰 연결 성분을 고름.
  3. double-BFS 로 성분의 approximate diameter 양끝을 찾고 그 사이 BFS 최단경로를 trace —
     이게 "격자를 크게 가로지르는" 시각적으로 긴 경로가 됨.
  4. 경로 상의 waypoint (lon, lat) 열과 누적 실거리(m) 를 계산.
  5. crossing/traffic_signals 노드들을 경로 위 가장 가까운 세그먼트에 투영해 s(m) 로 매핑
     (세그에서 투영 거리 > max_perp_m 이면 제외).
  6. scenario JSON 으로 저장. `scale_m_per_km` 은 로더에서 실거리→시뮬거리 축소에 쓰임.

의존성: 표준 라이브러리만 사용 (urllib, json, math, argparse).
"""

import argparse
import json
import math
import sys
import urllib.parse
import urllib.request
from collections import defaultdict

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]


def fetch_overpass(bbox, max_retries=3):
    """bbox = (lat_s, lon_w, lat_n, lon_e)."""
    import time

    lat_s, lon_w, lat_n, lon_e = bbox
    q = f"""
    [out:json][timeout:60];
    (
      way["highway"~"^(primary|secondary|tertiary|residential|unclassified|primary_link|secondary_link|tertiary_link)$"]
        ({lat_s},{lon_w},{lat_n},{lon_e});
      node["highway"="crossing"]
        ({lat_s},{lon_w},{lat_n},{lon_e});
      node["highway"="traffic_signals"]
        ({lat_s},{lon_w},{lat_n},{lon_e});
      node["crossing"="traffic_signals"]
        ({lat_s},{lon_w},{lat_n},{lon_e});
      node["traffic_signals"]
        ({lat_s},{lon_w},{lat_n},{lon_e});
    );
    (._;>;);
    out body;
    """
    data = urllib.parse.urlencode({"data": q}).encode()
    headers = {
        "User-Agent": "car_sim-osm-importer/1.0 (https://github.com/)",
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
    }
    last_err = None
    for attempt in range(max_retries):
        for url in OVERPASS_ENDPOINTS:
            try:
                req = urllib.request.Request(url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=90) as r:
                    return json.load(r)
            except Exception as e:
                last_err = e
                print(
                    f"⚠️  Overpass {url} 시도 {attempt+1}/{max_retries} 실패: {e}",
                    file=sys.stderr,
                )
        if attempt + 1 < max_retries:
            print(f"   ⏳ 5초 후 재시도", file=sys.stderr)
            time.sleep(5)
    raise RuntimeError(f"모든 Overpass 엔드포인트 실패: {last_err}")


def build_graph(osm):
    nodes = {
        e["id"]: (e["lon"], e["lat"])
        for e in osm["elements"]
        if e["type"] == "node"
    }
    ways = [
        e
        for e in osm["elements"]
        if e["type"] == "way" and "highway" in e.get("tags", {})
    ]
    g = defaultdict(set)
    for w in ways:
        nds = w["nodes"]
        for a, b in zip(nds, nds[1:]):
            if a in nodes and b in nodes:
                g[a].add(b)
                g[b].add(a)
    return nodes, g, ways


def largest_component(g):
    visited = set()
    best = set()
    for start in list(g.keys()):
        if start in visited:
            continue
        comp = set()
        stack = [start]
        while stack:
            n = stack.pop()
            if n in comp:
                continue
            comp.add(n)
            stack.extend(v for v in g[n] if v not in comp)
        visited |= comp
        if len(comp) > len(best):
            best = comp
    return best


def bfs_farthest(g, comp, src):
    dist = {src: 0}
    order = [src]
    i = 0
    far = src
    while i < len(order):
        u = order[i]
        i += 1
        for v in g[u]:
            if v in comp and v not in dist:
                dist[v] = dist[u] + 1
                order.append(v)
                if dist[v] > dist[far]:
                    far = v
    return far, dist


def trace_path(g, src, dst, comp):
    parent = {src: None}
    order = [src]
    i = 0
    while i < len(order):
        u = order[i]
        i += 1
        if u == dst:
            break
        for v in g[u]:
            if v in comp and v not in parent:
                parent[v] = u
                order.append(v)
    path = []
    cur = dst
    while cur is not None:
        path.append(cur)
        cur = parent.get(cur)
    path.reverse()
    return path


def haversine_m(p0, p1):
    lon0, lat0 = p0
    lon1, lat1 = p1
    R = 6378137.0
    dx = math.radians(lon1 - lon0) * R * math.cos(math.radians(lat0))
    dy = math.radians(lat1 - lat0) * R
    return math.hypot(dx, dy)


def local_xy(ll, ref):
    lon, lat = ll
    lon0, lat0 = ref
    R = 6378137.0
    dx = math.radians(lon - lon0) * R * math.cos(math.radians(lat0))
    dy = math.radians(lat - lat0) * R
    return (dx, dy)


def project_to_seg(p, a, b):
    """p 를 선분 a-b 에 투영. (t∈[0,1], perp_dist_m) 반환."""
    ax, ay = local_xy(a, a)  # (0,0)
    bx, by = local_xy(b, a)
    px, py = local_xy(p, a)
    abx = bx - ax
    aby = by - ay
    ab2 = abx * abx + aby * aby
    if ab2 < 1e-9:
        return (0.0, math.hypot(px, py))
    t = max(0.0, min(1.0, (px * abx + py * aby) / ab2))
    fx = ax + t * abx
    fy = ay + t * aby
    return (t, math.hypot(px - fx, py - fy))


def map_poi_to_s(path_nodes, nodes, cum_m, pois, max_perp_m=15.0):
    """각 POI 를 경로 상 가장 가까운 세그에 투영, 실거리 s(m) 반환."""
    out = []
    for poi_id, poi_ll in pois.items():
        best = None
        for i in range(len(path_nodes) - 1):
            a = nodes[path_nodes[i]]
            b = nodes[path_nodes[i + 1]]
            t, d = project_to_seg(poi_ll, a, b)
            if d <= max_perp_m:
                seg_len = cum_m[i + 1] - cum_m[i]
                s = cum_m[i] + t * seg_len
                if best is None or d < best[1]:
                    best = (s, d)
        if best is not None:
            out.append(best[0])
    out.sort()
    # 너무 가까운 것들은 병합 (같은 교차로 주변에 중복 노드가 흔함)
    merged = []
    min_gap_m = 5.0
    for s in out:
        if merged and s - merged[-1] < min_gap_m:
            continue
        merged.append(s)
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", required=True, help="lat_s,lon_w,lat_n,lon_e")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--scale", type=float, default=1.5,
        help="sim m 당 실거리 km 변환 계수 (scale_m_per_km). 기본 1.5 (실1km→시뮬1.5m)"
    )
    ap.add_argument("--lane-width", type=float, default=0.9)
    ap.add_argument(
        "--min-waypoints", type=int, default=20,
        help="경로 waypoint 수 최소 — 이하면 실패 처리"
    )
    args = ap.parse_args()

    bbox = [float(x) for x in args.bbox.split(",")]
    if len(bbox) != 4:
        sys.exit("--bbox 는 네 개 숫자 (lat_s,lon_w,lat_n,lon_e)")
    print(f"📡 Overpass 질의 bbox={bbox}")
    osm = fetch_overpass(bbox)
    print(f"   elements: {len(osm['elements'])}")

    nodes, g, ways = build_graph(osm)
    edge_count = sum(len(v) for v in g.values()) // 2
    print(f"   road nodes: {len(nodes)}, edges: {edge_count}, ways: {len(ways)}")
    if edge_count < 2:
        sys.exit("❌ 도로 데이터 없음 — bbox 바꿔 보세요")

    comp = largest_component(g)
    print(f"   largest component: {len(comp)} 노드")
    if len(comp) < args.min_waypoints:
        sys.exit(f"❌ 연결된 도로가 너무 작음 (<{args.min_waypoints} 노드)")

    # double-BFS 로 diameter 양끝 추정
    any_start = next(iter(comp))
    a, _ = bfs_farthest(g, comp, any_start)
    b, _ = bfs_farthest(g, comp, a)
    path = trace_path(g, a, b, comp)
    print(f"   경로 노드 수: {len(path)}")

    # waypoints (lon, lat) + 누적 실거리 m
    wpts = [nodes[n] for n in path]
    cum_m = [0.0]
    for i in range(1, len(wpts)):
        cum_m.append(cum_m[-1] + haversine_m(wpts[i - 1], wpts[i]))
    total_real_m = cum_m[-1]
    scale_factor = args.scale / 1000.0  # sim m / real m
    sim_total = total_real_m * scale_factor
    print(f"   실거리: {total_real_m:.0f} m → 시뮬 길이: {sim_total:.1f} m")

    # POI 매핑
    crossings = {
        e["id"]: (e["lon"], e["lat"])
        for e in osm["elements"]
        if e["type"] == "node" and e.get("tags", {}).get("highway") == "crossing"
    }
    signals = {
        e["id"]: (e["lon"], e["lat"])
        for e in osm["elements"]
        if e["type"] == "node"
        and (
            e.get("tags", {}).get("highway") == "traffic_signals"
            or e.get("tags", {}).get("crossing") == "traffic_signals"
            or "traffic_signals" in e.get("tags", {})
        )
    }
    cw_s_real = map_poi_to_s(path, nodes, cum_m, crossings)
    tl_s_real = map_poi_to_s(path, nodes, cum_m, signals)
    cw_s_sim = [round(s * scale_factor, 3) for s in cw_s_real]
    tl_s_sim = [round(s * scale_factor, 3) for s in tl_s_real]
    print(f"   crossings: {len(cw_s_sim)} (시뮬 s={cw_s_sim[:5]}{'…' if len(cw_s_sim)>5 else ''})")
    print(f"   signals:   {len(tl_s_sim)} (시뮬 s={tl_s_sim[:5]}{'…' if len(tl_s_sim)>5 else ''})")

    # ── 신호등 보강 ──
    # 태그된 신호등이 있어도 route 상에 골고루 분포 안 되면 (뭉치거나 부족) 교차로 노드에 보강.
    # 기준: "경로를 6 구간으로 나눠 각 구간에 최소 1개" 정도를 목표.
    sim_total = total_real_m * scale_factor
    bucket_count = 6
    bucket_size = sim_total / bucket_count
    covered_buckets = {int(s / bucket_size) for s in tl_s_sim}
    if len(covered_buckets) < bucket_count - 1 and len(path) > 10:
        junctions = []
        for i, node_id in enumerate(path):
            if len(g[node_id]) >= 3:
                s_sim = cum_m[i] * scale_factor
                junctions.append((i, s_sim, node_id))
        # 비어 있는 버킷을 선호해서 추가
        for bi in range(bucket_count):
            if bi in covered_buckets:
                continue
            b_lo, b_hi = bi * bucket_size, (bi + 1) * bucket_size
            in_bucket = [
                (i, s, n) for i, s, n in junctions if b_lo <= s < b_hi
            ]
            if not in_bucket:
                continue
            # 해당 버킷 중간 위치의 교차로 하나 선택
            mid_idx = len(in_bucket) // 2
            _, s_new, _ = in_bucket[mid_idx]
            tl_s_sim.append(round(s_new, 3))
            covered_buckets.add(bi)
        tl_s_sim.sort()
        print(
            f"   💡 신호등 보강 → 총 {len(tl_s_sim)} 개 (route 상 {len(covered_buckets)}/{bucket_count} 구간 커버)"
        )

    # 배경 도로망: 주행 경로 외에 모든 ways 의 geometry 를 WGS84 로 저장.
    # 로더가 같은 equirectangular 변환으로 시뮬 좌표 바꿈.
    roads_wgs = []
    for w in ways:
        nds = [n for n in w["nodes"] if n in nodes]
        if len(nds) < 2:
            continue
        roads_wgs.append([[round(nodes[n][0], 7), round(nodes[n][1], 7)] for n in nds])
    print(f"   배경 도로 ways: {len(roads_wgs)}")

    scenario = {
        "name": args.name,
        "description": (
            f"OSM 임포트 (bbox={args.bbox}). "
            f"주행 경로 실거리 ~{total_real_m:.0f}m → 시뮬 ~{sim_total:.1f}m. "
            f"crossings={len(cw_s_sim)}, signals={len(tl_s_sim)}, 배경도로={len(roads_wgs)} ways."
        ),
        "source": f"OpenStreetMap via Overpass API ({len(path)} waypoints, longest-path BFS)",
        "coordinate_system": "WGS84 lon/lat degrees",
        "scale_m_per_km": args.scale,
        "lane_width": args.lane_width,
        "waypoints": [[round(lon, 7), round(lat, 7)] for (lon, lat) in wpts],
        "roads": roads_wgs,
        "crosswalks": [{"s": s, "width": 1.0} for s in cw_s_sim],
        "stop_lines": [],
        "traffic_lights": [
            {
                "s": s,
                "green_s": 4.0,
                "yellow_s": 1.5,
                "red_s": 3.0,
                "offset_s": round((i * 2.3) % 8.5, 2),
                "pole_height": 0.6,
            }
            for i, s in enumerate(tl_s_sim)
        ],
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(scenario, f, ensure_ascii=False, indent=2)
    print(f"✅ 저장: {args.out}")


if __name__ == "__main__":
    main()
