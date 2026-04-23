//! 도로 그래프 — scenario 의 `background_roads` (OSM ways 의 시뮬좌표 폴리라인들)
//! 를 노드+에지 그래프로 변환해 라우팅 가능한 형태로 만든다.
//!
//! 주요 용도: 택시 모드 (`SIM_TAXI=1`) 에서 매 trip 무작위 목적지로 최단 경로 계산.
//!
//! 노드 동일성은 격자 해시 (0.05m) 로 근사 — OSM ways 가 원래 공유하던 교차 노드들이
//! 다시 하나의 그래프 노드로 통합된다.

use std::collections::BinaryHeap;

use crate::polyline_track::Point2;

#[derive(Debug, Clone)]
pub struct Edge {
    pub a: usize,
    pub b: usize,
    pub len: f32,
}

#[derive(Debug, Clone)]
pub struct RoadGraph {
    pub nodes: Vec<Point2>,       // node_id → (x, y)
    pub edges: Vec<Edge>,         // 에지 리스트
    pub adj: Vec<Vec<usize>>,     // node_id → [edge_idx]
}

impl RoadGraph {
    /// `background_roads` 로부터 그래프를 생성. 각 road 는 연속 점들이고, 연속 두 점 사이에
    /// 에지를 만든다. 동일 좌표는 0.05m 격자 기준으로 같은 노드로 병합.
    pub fn from_background_roads(roads: &[Vec<Point2>]) -> Self {
        use std::collections::HashMap;
        let cell: f32 = 0.05;

        let mut nodes: Vec<Point2> = Vec::new();
        let mut key_to_id: HashMap<(i32, i32), usize> = HashMap::new();

        let mut get_or_add = |p: Point2, nodes: &mut Vec<Point2>| -> usize {
            let k = ((p.0 / cell).round() as i32, (p.1 / cell).round() as i32);
            if let Some(&id) = key_to_id.get(&k) {
                id
            } else {
                let id = nodes.len();
                nodes.push(p);
                key_to_id.insert(k, id);
                id
            }
        };

        let mut edges: Vec<Edge> = Vec::new();
        let mut adj: Vec<Vec<usize>> = Vec::new();

        // 먼저 한 번 훑어 노드만 모음 → adj 길이 확정
        for road in roads {
            for &p in road {
                let _ = get_or_add(p, &mut nodes);
            }
        }
        adj.resize(nodes.len(), Vec::new());

        // 에지 생성 (중복 허용 — 동일 쌍이 여러 way 에서 나오면 여러 에지가 됨)
        for road in roads {
            for win in road.windows(2) {
                let a = get_or_add(win[0], &mut nodes);
                let b = get_or_add(win[1], &mut nodes);
                if a == b {
                    continue;
                }
                let (x0, y0) = nodes[a];
                let (x1, y1) = nodes[b];
                let len = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
                let idx = edges.len();
                edges.push(Edge { a, b, len });
                adj[a].push(idx);
                adj[b].push(idx);
            }
        }

        Self { nodes, edges, adj }
    }

    /// 주어진 월드 좌표에 가장 가까운 노드 (선형 탐색 — 그래프 수천 노드까지 OK).
    pub fn nearest_node(&self, p: Point2) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (i, n) in self.nodes.iter().enumerate() {
            let d2 = (p.0 - n.0).powi(2) + (p.1 - n.1).powi(2);
            match best {
                None => best = Some((i, d2)),
                Some((_, bd2)) if d2 < bd2 => best = Some((i, d2)),
                _ => {}
            }
        }
        best.map(|(i, _)| i)
    }

    /// heading 에 맞춰 "앞쪽으로 연결된 outgoing edge 를 가진" 가장 가까운 노드를 찾는다.
    /// trip 교체 직후 차량이 뒤쪽 경로로 끌려가지 않도록 하기 위함.
    /// - 차량 pose 에서 10m 이내 노드만 고려
    /// - 그 노드의 outgoing edge 중 하나라도 heading 과 60° 이내면 후보
    /// - 후보 중 거리·정렬도 점수 최고 노드 반환
    /// 실패 시 None — 호출 측은 `nearest_node` 로 폴백하면 됨.
    pub fn nearest_forward_node(
        &self,
        p: Point2,
        heading_rad: f32,
        max_dist_m: f32,
    ) -> Option<usize> {
        let c = heading_rad.cos();
        let s = heading_rad.sin();
        let mut best: Option<(usize, f32)> = None;
        for (i, &(nx, ny)) in self.nodes.iter().enumerate() {
            let dx = nx - p.0;
            let dy = ny - p.1;
            let d = (dx * dx + dy * dy).sqrt();
            if d > max_dist_m {
                continue;
            }
            // 차→노드 방향이 너무 뒤면 skip (정면 뒤 90° 이상)
            if d > 0.1 {
                let car_to_node_forward = (dx * c + dy * s) / d;
                if car_to_node_forward < -0.2 {
                    continue;
                }
            }
            // 이 노드의 outgoing edge 중 heading 과 충분히 정렬된 게 있는지
            let mut best_align: f32 = -1.0;
            for &e_idx in &self.adj[i] {
                let edge = &self.edges[e_idx];
                let other = if edge.a == i { edge.b } else { edge.a };
                let (ox, oy) = self.nodes[other];
                let edx = ox - nx;
                let edy = oy - ny;
                let el = (edx * edx + edy * edy).sqrt();
                if el < 0.1 {
                    continue;
                }
                let align = (edx * c + edy * s) / el;
                if align > best_align {
                    best_align = align;
                }
            }
            // 60° 이내 = cos > 0.5. 너무 날카로우면 skip.
            if best_align < 0.3 {
                continue;
            }
            // 점수: 정렬 우선, 거리 가벼운 페널티
            let score = best_align - 0.05 * d;
            match best {
                None => best = Some((i, score)),
                Some((_, bs)) if score > bs => best = Some((i, score)),
                _ => {}
            }
        }
        best.map(|(i, _)| i)
    }

    /// 가장 큰 연결 성분 (start 포함). 이 안에서 목적지를 뽑아야 경로가 존재.
    pub fn connected_component(&self, start: usize) -> Vec<usize> {
        let mut seen = vec![false; self.nodes.len()];
        let mut stack = vec![start];
        let mut out = Vec::new();
        while let Some(u) = stack.pop() {
            if seen[u] {
                continue;
            }
            seen[u] = true;
            out.push(u);
            for &e in &self.adj[u] {
                let edge = &self.edges[e];
                let v = if edge.a == u { edge.b } else { edge.a };
                if !seen[v] {
                    stack.push(v);
                }
            }
        }
        out
    }

    /// Dijkstra 최단경로 (에지 len 기반). 경로 못 찾으면 None.
    pub fn plan_route(&self, start: usize, end: usize) -> Option<Vec<usize>> {
        if start == end {
            return Some(vec![start]);
        }
        let n = self.nodes.len();
        let mut dist = vec![f32::INFINITY; n];
        let mut parent: Vec<Option<usize>> = vec![None; n];
        dist[start] = 0.0;
        let mut heap: BinaryHeap<std::cmp::Reverse<(OrdF32, usize)>> = BinaryHeap::new();
        heap.push(std::cmp::Reverse((OrdF32(0.0), start)));
        while let Some(std::cmp::Reverse((OrdF32(d), u))) = heap.pop() {
            if u == end {
                break;
            }
            if d > dist[u] {
                continue;
            }
            for &e in &self.adj[u] {
                let edge = &self.edges[e];
                let v = if edge.a == u { edge.b } else { edge.a };
                let nd = d + edge.len;
                if nd < dist[v] {
                    dist[v] = nd;
                    parent[v] = Some(u);
                    heap.push(std::cmp::Reverse((OrdF32(nd), v)));
                }
            }
        }
        if dist[end].is_infinite() {
            return None;
        }
        let mut path = Vec::new();
        let mut cur = end;
        loop {
            path.push(cur);
            match parent[cur] {
                Some(p) => cur = p,
                None => break,
            }
        }
        path.reverse();
        Some(path)
    }

    /// 노드 id 열 → (x, y) 폴리라인 (라인트랙 바로 만들 수 있게).
    pub fn route_to_polyline(&self, route: &[usize]) -> Vec<Point2> {
        route.iter().map(|&i| self.nodes[i]).collect()
    }
}

/// BinaryHeap 에서 f32 비교용 wrapper — NaN 없을 때만 안전.
#[derive(Copy, Clone, PartialEq, PartialOrd)]
struct OrdF32(f32);
impl Eq for OrdF32 {}
impl Ord for OrdF32 {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.partial_cmp(&o.0).unwrap_or(std::cmp::Ordering::Equal)
    }
}
