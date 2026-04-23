# 🚗 프로젝트 핸드오프 — RC 1/10 자율주행 FSD (Rust)

> 이 문서는 다른 환경(Windows PC 등)으로 옮겨 작업 이어갈 때, **AI 어시스턴트나 본인이 즉시 컨텍스트를 잡기 위한 요약**입니다. 최상단에 현재 상태와 다음 단계, 하단에 AI 프롬프트 템플릿이 있습니다.

---

## 1. 프로젝트 목표

- **최종 타겟**: 1/10 스케일 RC 카에서 Rust 로 자율주행 (FSD) — Pi/Jetson + ESP32 모터 제어
- **현 단계**: 시뮬레이션 기반 FSD 개발 + 로직 검증
- **접근**: 시뮬 우선 → 딥러닝 학습 → 실 RC 이식
- **원칙**: **모든 핵심 코드는 Rust**. Python 은 데이터 임포트 도구(일회성)만

---

## 2. 리포지토리 구조

```
car_project/
├── Cargo.toml              ← workspace
├── common/                 ← DriveCommand, DriveMode 등 공유 타입
├── vision/                 ← ★ FSD 두뇌 (camera trait, DrivingModel trait,
│                              LaneCenterModel heuristic, PilotNetStereo CNN)
├── car_sim/                ← 시뮬 실행기 (합성 카메라 + 자전거 모델 + 대시보드)
│   ├── src/
│   │   ├── main.rs         ← 메인 tick 루프 (supervisor 로직 대부분 여기 — 리팩터 대상)
│   │   ├── heuristic_model.rs   ← LaneCenterModel (centroid 기반 차선 추종)
│   │   ├── world.rs         ← CarPose, 자전거 키네마틱
│   │   ├── polyline_track.rs    ← Track + WorldPois (crosswalk/stop_line/tl)
│   │   ├── render.rs        ← TrackStereoCamera (합성 카메라)
│   │   ├── road_graph.rs    ← 그래프 + Dijkstra (택시 모드)
│   │   ├── pedestrians.rs   ← 보행자 에이전트
│   │   ├── live_server.rs   ← 웹 대시보드 (포트 8080/8090)
│   │   ├── live_tuner.rs    ← 주행 중 자가 파라미터 튜너
│   │   ├── pattern_analyzer.rs  ← 사고 hotspot 감지 → 위치별 감속
│   │   ├── incidents.rs     ← JSONL 인시던트 로거
│   │   └── bin/
│   │       └── auto_improve.rs  ← 배치 hill-climb 튜너 (SA + multi-knob)
│   ├── scenarios/          ← 시나리오 JSON (circle, downtown, gangnam, seoul_jindo 등)
│   └── tools/
│       └── import_osm.py   ← OSM Overpass → 시나리오 JSON 변환기
├── car_brain/              ← 실 RC 실행기 (Pi/Jetson + ESP32 UART)
├── web_control/            ← 웹 컨트롤 API (공용)
├── docs/
│   └── PROJECT_HANDOFF.md  ← 이 파일
└── sim_output/             ← 런타임 산출물 (git 에서 제외)
    ├── incidents.jsonl     ← 사고 로그 (append-only)
    ├── run_summary.json    ← 최신 런 요약
    ├── best_knobs.json     ← auto_improve 학습한 최적 파라미터
    ├── best_knobs.env      ← 위를 bash source 가능한 형태
    ├── hotspots.json       ← 공간 사고 클러스터
    └── trajectory.csv      ← 런 주행 기록
```

---

## 3. 현재 구현된 기능 (한눈에)

### 주행 로직 (`vision` + `car_sim/src`)
- ✅ `LaneCenterModel` heuristic — near/far band centroid 기반 차선 추종
- ✅ 신뢰도 기반 감속: 차선 픽셀 적을수록 / near-far 엇갈릴수록 자동 감속 (`conf_floor`, `uncertainty_gain`)
- ✅ `PilotNetStereo` CNN 스켈레톤 (candle, `feature="ml"`) — **학습 파이프라인 미구현**

### 시뮬 월드
- ✅ Polyline 트랙 + 자전거 키네마틱
- ✅ 스테레오 카메라 합성 (160×120×6)
- ✅ 도로 단면 렌더 (아스팔트·노란 중앙분리선·흰 외곽선·연석·보도)
- ✅ 배경 도로망 (OSM ways) 렌더
- ✅ 횡단보도 얼룩말 줄무늬 (POV + 지도)
- ✅ 정지선 + hold 시간
- ✅ 신호등 (적·황·녹 주기) — POV 3D 폴 + 지도 색점
- ✅ 보행자 에이전트 (확률적 spawn, 횡단)

### 지도·경로
- ✅ OSM Overpass API 임포트 (`import_osm.py`) → 시나리오 JSON
- ✅ 도로 그래프 + Dijkstra 최단경로
- ✅ 택시 모드 (`SIM_TAXI=1`): 무한 trip, heading-aware start 노드 선택
- ✅ 랜덤 시작 지점
- ✅ 이탈 시 **같은 목적지로 재라우팅** (목적지 유지)
- ✅ POI 월드좌표 보존 + 매 trip polyline 재매핑 (`WorldPois`)

### Supervisor (안전/규제 레이어)
- ✅ 정지선 접근 감속 + 정지 + hold 후 통과
- ✅ 신호등 적신호 정지 (자동 재출발)
- ✅ 횡단보도 내부 throttle cap + 보행자 있으면 완전 정지
- ✅ 보행자 2m 접근 전 예방 감속

### 학습·개선 인프라
- ✅ 인시던트 로거 (JSONL: lane_excursion, ran_red_light, pedestrian_near_miss, harsh_steering)
- ✅ `pattern_analyzer` — JSONL 에서 공간 hotspot 추출 → 매 런 재분석
- ✅ Supervisor 가 hotspot 근처에서 자동 감속
- ✅ `live_tuner` — 주행 중 trip 3개씩 평가해 knob drift (SA + multi-knob)
- ✅ `auto_improve` (배치) — 무한 iter, 온도 감쇠, stale restart
- ✅ `best_knobs.json` 영구 저장, 시작 시 자동 로드

### 대시보드
- ✅ 실시간 지도 (top-down) + 트랙 + 차량 + 경로 + 궤적 + 보행자 + 목적지 핀
- ✅ POV 카메라 프레임 스트리밍
- ✅ 주행 상태 (진행도·속도·스티어링·스로틀·lane_err)
- ✅ 시나리오 드롭다운 + 재시작 버튼
- ✅ 신호등 실시간 색 표시
- ✅ 방향 화살표 오버레이

---

## 4. 안 된 것 / 알려진 한계

### 🔴 핵심 (다음 단계)
- **딥러닝 학습 파이프라인 없음** — `PilotNetStereo` 는 forward 만 가능, 학습 binary 미구현
- **supervisor 로직이 `car_sim/main.rs` 에 박혀 있음** — `fsd` 크레이트로 추출해야 `car_brain`(실 RC)·CARLA 등 다른 실행기에서 재사용 가능

### 🟡 개선 여지
- Heuristic 모델 한계: brightness threshold 기반이라 실사 이미지 도메인 전이 X
- 합성 카메라 사실성 낮음 — Bevy 3D 업그레이드가 다음 시각 개선 카드
- `car_brain` 은 현재 DummyModel + ESP32 스텁만 있음 — 실 카메라 V4L2 연동 필요

### ⚪ 장기
- CARLA 연동 (carla-rust community crate 로 가능, bridge 1-2주 작업)
- 강화학습 (RL) — candle 에 RL 성숙도 낮음, burn/tch-rs 후보

---

## 5. 실행 명령어 (복붙용)

### 기본 시뮬 (웹 대시보드 + 택시 모드)
```bash
SIM_LIVE=1 SIM_LIVE_PORT=8090 SIM_TAXI=1 cargo run --release --bin car_sim
```
→ 브라우저: http://localhost:8090

### 배치 자동 튜닝 (무한 hill-climb, Ctrl+C 종료)
```bash
cargo run --release --bin auto_improve
# 또는
cargo run --release --bin auto_improve -- --iters 300 --ticks 3000
```

### 시나리오 전환
```bash
SIM_SCENARIO=car_sim/scenarios/downtown.json SIM_LIVE=1 cargo run --release --bin car_sim
```

### OSM 에서 새 지역 임포트 (Python, 일회성)
```bash
python3 car_sim/tools/import_osm.py \
    --bbox 37.489,127.017,37.507,127.038 \
    --name gangnam \
    --out car_sim/scenarios/gangnam.json \
    --scale 30 --lane-width 1.2
```

---

## 6. 주요 환경변수

| 변수 | 기본 | 설명 |
|---|---|---|
| `SIM_LIVE` | 0 | 1 이면 웹 대시보드 + 실시간 pacing |
| `SIM_LIVE_PORT` | 8080 | 대시보드 포트 |
| `SIM_TAXI` | 0 | 1 이면 택시 모드 (도로 그래프 + 라우팅 + 무한 trip) |
| `SIM_SCENARIO` | gangnam.json | 시나리오 경로 |
| `SIM_MODEL` | lane | `lane`/`dummy`/`pilotnet` |
| `SIM_TICKS` | 12000 | 한 런 최대 tick (30Hz 기준 400초) |
| `SIM_PED_RATE` | 0.18 | 횡단보도당 초당 보행자 spawn 기대값 |
| `SIM_AUTO_CYCLE` | 0 | 시나리오 자동 순환 (원치 않으면 0) |
| `SIM_MAX_TRIPS` | ∞(taxi) | 시나리오당 최대 trip |
| `SIM_LIVE_TUNE` | 1 | 주행 중 자가 튜닝 on/off |
| `SIM_TUNE_WINDOW` | 3 | 몇 trip 마다 평가할지 |
| `SIM_STEER_GAIN` 등 | — | 개별 knob 직접 override |
| `RUST_LOG` | info | 로그 레벨 |

`sim_output/best_knobs.json` 이 있으면 LaneCenterModel 초기값이 자동으로 그걸로 설정됨 (env var 가 최종 덮어쓰기).

---

## 7. 시나리오 JSON 스키마

```json
{
  "name": "gangnam",
  "description": "...",
  "scale_m_per_km": 30,
  "lane_width": 1.2,
  "waypoints_are_local_m": false,     // false → WGS84 lon/lat
  "waypoints": [[lon, lat], ...],
  "roads": [[[lon, lat], ...], ...],   // 배경 도로망
  "crosswalks": [{"s": 12.5, "width": 1.0}],
  "stop_lines": [{"s": 14.0, "hold_s": 1.5, "thickness": 0.15}],
  "traffic_lights": [
    {"s": 26.0, "green_s": 4.0, "yellow_s": 1.5, "red_s": 3.0,
     "offset_s": 0.0, "pole_height": 0.6}
  ]
}
```

---

## 8. 다음 단계 (우선순위)

### 우선순위 1: Supervisor → `fsd` 크레이트 추출 (2-3일)
**이유**: `car_sim/main.rs` 에 600+ 줄의 supervisor 로직이 박혀 있음. 이걸 뽑아야 CARLA bridge·실 RC·Bevy 등 **어디든 같은 FSD 재사용 가능**.

추출 대상:
- stop_queue 관리
- 신호등 색 감지 + 정지 로직
- 횡단보도 보행자 양보
- hotspot 기반 throttle cap
- `plan_new_trip` / `plan_trip_to` (taxi 라우팅)

신규 API 예상:
```rust
pub struct Supervisor {
    pub knobs: LiveKnobs,
    pub hotspots: Vec<Hotspot>,
    pub stop_queue: VecDeque<usize>,
    ...
}
impl Supervisor {
    pub fn on_tick(&mut self, state: &WorldState, model_cmd: DriveCommand) -> DriveCommand;
    pub fn on_trip_end(&mut self, counts: HashMap<String, u32>, distance: f32);
}
```

### 우선순위 2: 딥러닝 학습 파이프라인 (본격 FSD, 2-3주)
**Phase 1 · 데이터 수집**
- `SIM_RECORD=data/session_01` env var 지원
- 매 tick 스테레오 PNG 저장 + `labels.csv` (steering_gt, throttle_gt, speed, lane_err)
- heuristic 을 "선생님" 으로 쓰는 Behavior Cloning

**Phase 2 · 학습 binary `car_train` (신규)**
- candle-nn + AdamW
- `cargo run --release --bin car_train --features ml -- --data data/session_01 --epochs 30 --out models/pilotnet_v1.safetensors`
- 배치 128, lr=1e-3, 손실: MSE steering + 0.3 × MSE throttle

**Phase 3 · 학습 모델 사용**
- `SIM_MODEL=pilotnet SIM_WEIGHTS=models/pilotnet_v1.safetensors`
- Heuristic 대비 incident 비교

**Phase 4 · 개선**
- 도메인 랜덤화 (매 런 텍스처·조명 변경)
- 엣지케이스 수집 (DAgger)
- RL 전환 (burn 크레이트 검토)

### 우선순위 3: Bevy 3D 업그레이드 (1-2주, 선택)
- 신규 `car_sim_3d` 크레이트
- Bevy + wgpu 로 OSM 도로 → 3D mesh
- 건물·가로등·차량 3D spawn
- 3D 카메라 → 기존 `DrivingModel` 로 프레임 전달

### 우선순위 4: 실 RC 이식 (2-3주, 하드웨어 필요)
- `car_brain` 에 V4L2 스테레오 카메라 붙이기
- 같은 FSD 크레이트 호출
- `best_knobs.json` / `model.safetensors` 그대로 로드
- ESP32 UART 로 모터 명령

### 우선순위 5: CARLA 연동 (선택, 1-2주 + Windows 필요)
- `car_carla` 크레이트 신규
- `carla-rust` (커뮤니티) 바인딩
- CARLA 카메라 → `StereoFrame` → 우리 FSD
- 실사 도메인 검증용

---

## 9. Windows 이전 체크리스트

- [ ] macOS 에서 git repo 초기화 + 원격 push
- [ ] `.gitignore` 확인 (`/target`, `/sim_output`, `*.safetensors` 등)
- [ ] Windows PC 에 Rust 설치 (`winget install Rustlang.Rustup`)
- [ ] Visual Studio Build Tools (C++) — candle CUDA 용
- [ ] Python 3.11 (OSM 임포터용, 일회성)
- [ ] `cargo build --release` 통과 확인
- [ ] `SIM_LIVE=1 SIM_TAXI=1 cargo run --release --bin car_sim` 동작 확인
- [ ] NVIDIA CUDA 툴킷 (candle GPU 학습용)

---

## 10. AI 어시스턴트 인수인계 프롬프트 (Windows 에서 복붙용)

새 세션 시작할 때 아래 블록 전체를 AI 에게 붙여넣으면 컨텍스트 완성:

```
나는 Rust 로 RC 1/10 자율주행 FSD 를 개발 중이다. 이 프로젝트는 macOS 에서 시작해 지금 Windows (RTX 3080) 로 옮겼다. 워크스페이스 루트에 docs/PROJECT_HANDOFF.md 가 있으니 먼저 읽어라. 

현재 상태 요약:
- 시뮬레이터 (car_sim): 완성. 택시 모드, 보행자, 신호등, 횡단보도, OSM 임포트 전부 됨
- FSD 로직: heuristic (LaneCenterModel) + supervisor (신호·보행자·hotspot 감속)
- 학습 인프라: auto_improve (파라미터 hill-climb), live_tuner (주행 중 튜닝), incident 로거, pattern_analyzer
- PilotNetStereo CNN: forward 만 가능, 학습 코드 없음

다음 작업 목표: **딥러닝 FSD 학습 파이프라인 구축**. 우선순위는:
1. supervisor 로직을 `car_sim/main.rs` 에서 신규 `fsd` 크레이트로 추출 (2-3일)
2. 데이터 수집 기능 (`SIM_RECORD=path` env var) 추가 — heuristic 이 "선생님"
3. `car_train` binary — candle + AdamW 로 PilotNetStereo behavior cloning 학습
4. 학습된 모델로 sim 돌려서 heuristic vs ML 비교

핵심 원칙: **모든 코드는 Rust**, Python 은 데이터 임포트 도구만.

먼저 cargo build --release 로 빌드 확인하고, docs/PROJECT_HANDOFF.md 의 "우선순위 1" 부터 같이 진행하자.
```

---

## 11. 연락·참고

- **원본 개발자 / 프로젝트 오너**: 본인
- **주요 참고 모델**: NVIDIA PilotNet (arxiv 1604.07316)
- **시뮬 영감**: CARLA (carla.org), Duckietown
- **사용 크레이트**: candle, tiny_http, image, serde, anyhow, tokio
