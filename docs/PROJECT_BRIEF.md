# 🚗 Project Brief — 1/10 RC 자율주행 FSD

> **한 문장 요약**: 1/10 스케일 RC 카에 스테레오 카메라 두 대 달고 Rust 로 End-to-End 자율주행을 구현한다. 시뮬에서 학습·검증 완료 후 실물 RC 에 이식.

---

## 1. 하드웨어 스펙 (타겟)

### 섀시
| 항목 | 사양 | 비고 |
|---|---|---|
| 스케일 | **1/10** | 표준 RC 크롤러/투어링 |
| 휠베이스 | 0.25 m | 자전거 모델 계산 기준값 |
| 최고 속도 | 3.0 m/s (throttle 100%) | 실 속도 실측으로 튜닝 예정 |
| 최대 조향각 | ±25° | 서보 한계 |
| 모터 | 브러시리스 (ESC 경유) | 채널: throttle PWM |
| 서보 | 스티어링 전용 | 채널: steering PWM |

### 연산 플랫폼
| 항목 | 1차 후보 | 대안 |
|---|---|---|
| 메인 CPU | **Raspberry Pi 5** (8GB) | Jetson Nano / Orin Nano |
| 모터 제어 | **ESP32** (UART → Pi) | 전용 PWM 보드 |
| 통신 | USB-C UART | I2C 여분 |
| 전원 | 3S LiPo + BEC 5V | RPi 용 별도 승압 고려 |

### 센서
| 항목 | 사양 | 비고 |
|---|---|---|
| **카메라 개수** | **2 (스테레오)** | 좌·우 USB 카메라 |
| 해상도 | 640×480 캡처 → 160×120 다운샘플 | 모델 입력 크기 |
| 프레임레이트 | 30 Hz | sim 도 동일 |
| Baseline | 12 cm (120 mm) | depth 추정용 |
| 시야각 (FOV) | 120° 수평 | 광각 USB 캠 (예: 아두캠) |
| 마운트 | 차 지붕, 지면 15 cm 높이, pitch 0° | sim 과 동일 |
| IMU (선택) | BNO055 / MPU9250 | 나중 — 일단 카메라만 |
| LiDAR (선택) | 불포함 | 카메라만으로 End-to-End |

### 액추에이터 인터페이스 (ESP32 ↔ Pi)
- UART 115200 baud
- 메시지 포맷: `common::DriveCommand { steering: i8, throttle: i8 }` (각 -100..+100)
- 50 Hz 제어 루프

---

## 2. 소프트웨어 스택

| 계층 | 기술 | 선택 이유 |
|---|---|---|
| 언어 | **Rust 전용** | 메모리 안전, 임베디드 친화, 성능 |
| 런타임 | tokio (car_brain), std::thread (car_sim) | async ↔ sync 상황별 |
| 신경망 | **candle** (feature="ml") | Rust 네이티브, safetensors, CUDA 지원 |
| 웹 (대시보드) | tiny_http + 임베디드 HTML/JS | 외부 의존 최소 |
| 이미지 처리 | image 크레이트 | PNG I/O, 포맷 변환 |
| 시리얼 (ESP32) | serialport 크레이트 | 크로스플랫폼 |
| 카메라 (Linux) | v4l 크레이트 | V4L2 바인딩 |
| OS — RC 본체 | Raspberry Pi OS (Debian 12) / JetPack | ARM64 |
| OS — 개발 | macOS / Windows / Linux | Rust 크로스컴파일 |

**Python 은 일회성 데이터 임포트(OSM) 에만 사용. 나머지 100% Rust.**

---

## 3. 비전 파이프라인

```
Stereo Camera (좌/우 USB) 
   → V4L2 capture (640×480)
   → Preprocessor: crop top 40% + downscale → 160×120
   → Normalize [0,1] + RGB 유지 + CHW layout
   → Stack L/R → 6×120×160 tensor
   → Model (DrivingModel trait)
   → VisionDecision { steering_normalized, throttle_normalized, confidence }
   → Supervisor (규칙 레이어) → 최종 DriveCommand
   → UART → ESP32 → PWM
```

**핵심 원칙**: `DrivingModel` trait 은 시뮬·실차에서 동일. 입력 텐서 shape 고정 (6×120×160).

---

## 4. FSD 알고리즘 단계 (Roadmap)

### Phase 0 (완료) — 인프라
- ✅ 시뮬레이터 (합성 카메라, 자전거 동역학)
- ✅ `vision::DrivingModel` trait, `vision::StereoCamera` trait
- ✅ 시나리오 시스템, OSM 임포트, 웹 대시보드

### Phase 1 (완료) — Heuristic Baseline
- ✅ `LaneCenterModel` (centroid 기반 차선 추종)
- ✅ Supervisor (신호·횡단보도·정지선·보행자)
- ✅ 택시 모드 (road graph + Dijkstra)
- ✅ 자가 튜너 (auto_improve, live_tuner)
- ✅ 인시던트 로깅 + 공간 패턴 분석

### Phase 2 (다음 타겟) — Behavior Cloning
- 🔲 데이터 수집: heuristic 주행 로그를 (이미지, 조향) 라벨로
- 🔲 `car_train` binary: candle + AdamW 로 PilotNetStereo 학습
- 🔲 sim 에서 학습 모델 평가, heuristic 대비 비교
- 🔲 도메인 랜덤화 (텍스처·조명 변화)

### Phase 3 — 실 RC 이식
- 🔲 `car_brain` 에 V4L2 스테레오 카메라 연결
- 🔲 ESP32 통신 완성 (현재 스텁)
- 🔲 Pi/Jetson 에서 실시간 30 Hz 동작 확인
- 🔲 실내 트랙 (흰 테이프 차선) 에서 heuristic 로 선행 테스트
- 🔲 학습된 모델 safetensors 포팅

### Phase 4 — 실차 데이터 + Fine-tune
- 🔲 실 RC 에서 사람 운전 + 카메라 기록
- 🔲 실 데이터로 모델 fine-tune
- 🔲 실내 → 실외 (운동장) 확장

### Phase 5 (장기) — 강화학습 / CARLA
- 🔲 RL (burn 또는 tch-rs) 로 supervisor 학습
- 🔲 CARLA 로 실사 도메인 검증 (선택)
- 🔲 안전 케이스 formal 검증

---

## 5. 개발 방식

### 커밋 컨벤션
- `feat: ...` 새 기능
- `fix: ...` 버그 수정
- `refactor: ...` 리팩터링
- `docs: ...` 문서
- `data: ...` 시나리오/데이터셋 추가
- `model: ...` 모델 가중치 변경

### 테스트
- **단위 테스트**: `cargo test --release --bin car_sim`
  - heuristic_model 회귀 테스트 (차선 방향 감지·관성 등)
  - polyline_track 기하 테스트
- **통합 테스트**: sim 배치 런 + `run_summary.json` 자동 검증
- **성능 벤치**: auto_improve 의 score 추이

### CI (나중)
- GitHub Actions: push 마다 `cargo build`, `cargo test`
- Release: 크로스컴파일 taret → `armv8-unknown-linux-gnueabihf` (Pi)

### 작업 순서 철칙
1. **sim 에서 먼저 동작시키고** 실차 이식
2. **한 번에 한 컴포넌트만** 변경 (supervisor 수정할 땐 모델 그대로)
3. **incident 로그 기반 회귀 감시** — 새 기능 추가 후 lane_excursion 카운트 증가하면 롤백
4. **모든 새 기능은 `DrivingModel` / `StereoCamera` trait 경계 안쪽에서** (실차 호환성 유지)

---

## 6. 디렉토리 책임 (크레이트별 role)

| 크레이트 | 어디서 돌아감 | 책임 |
|---|---|---|
| `common` | 모두 | DriveCommand, DriveMode 등 공통 타입 |
| `vision` | 모두 (핵심) | 카메라 trait, 모델 trait, LaneCenterModel, PilotNetStereo |
| `car_sim` | PC (개발·학습) | 합성 카메라, 자전거 모델, 웹 대시보드, 튜너 |
| `car_brain` | Pi/Jetson (실 RC) | V4L2 카메라, UART, 제어 루프, 웹 컨트롤 |
| `web_control` | 모두 | 원격 조종 API (사람 + 자율 혼합) |
| `fsd` (예정) | 모두 | Supervisor 추출 크레이트 |

---

## 7. 성능 목표

### 시뮬
- 30 Hz 실시간 렌더 + 추론
- auto_improve 배치 모드: 10 초 sim = 1-2 초 wall

### 실 RC (Pi 5)
- 30 Hz 추론 (모델 추론 + 전처리 합쳐 < 30 ms)
- UART 레이턴시 < 5 ms
- 배터리 1시간 이상 주행

### 정확도 (sim 기준 — heuristic baseline)
- 차선 이탈 < 10회 / 분
- 신호 위반 < 1회 / 10분
- 보행자 near-miss 0회 (supervisor 보장)

### 정확도 (ML 모델 타겟)
- 차선 이탈 heuristic 의 **1/3 이하**
- 복잡한 교차로 처리 heuristic 보다 자연스러움

---

## 8. 데이터셋 계획

### 합성 데이터 (Phase 2)
- **Source**: heuristic 이 운전하는 sim 주행 기록
- **포맷**: PNG 스테레오 쌍 + labels.csv (tick, steering_gt, throttle_gt, speed, lane_err)
- **크기**: 한 세션 = 10만 샘플 (30Hz × 3600s = 108k)
- **분할**: 80% train, 10% val, 10% test
- **저장 위치**: `data/session_<name>/` (.gitignore 됨, 큰 파일은 LFS/외부 보관)

### 실 데이터 (Phase 4)
- **Source**: 실 RC 에 카메라 달고 사람이 조종
- **포맷**: 동일 (PNG + CSV)
- **용도**: sim-to-real fine-tune
- **라벨**: 조이스틱 입력을 steering/throttle 로 직접 기록

---

## 9. 아키텍처 결정 (ADR)

### ADR-1: Rust 전용 (Python 배제)
- **이유**: 임베디드 타겟 (Pi/Jetson) 에서 Rust 단일 바이너리 배포가 Python 대비 단순. 런타임 의존성 없음.
- **예외**: `import_osm.py` 는 **일회성** — 시나리오 JSON 만들면 끝. 실 RC 엔 동행하지 않음.

### ADR-2: Heuristic 먼저, ML 나중
- **이유**: Heuristic 이 동작해야 (a) 데이터 수집 가능 (b) supervisor 로 학습된 모델 감쌀 수 있음
- **학습 모델** 은 heuristic 을 imitation 하는 데서 출발 (Behavior Cloning)

### ADR-3: 스테레오 카메라 (단안 아님)
- **이유**: RC 스케일에선 depth 가 안전에 중요. 보행자·장애물 거리 추정
- **비용**: 입력 채널 6 (3×2). PilotNetStereo 가 첫 Conv 만 6ch 로 수정된 형태
- **대안**: 단안 + monocular depth 모델 → 복잡도 증가

### ADR-4: 시뮬에서 먼저 개발
- **이유**: 실 RC 반복 속도 ∝ 배터리 수명 + 충돌 위험. 시뮬 iteration 은 초 단위
- **리스크**: sim-to-real 도메인 갭 — 도메인 랜덤화 + 실 데이터 fine-tune 으로 완화

### ADR-5: OSM 실제 지도 사용
- **이유**: 학습 데이터 다양성 (artificial 원형 트랙만으론 커브 변화 부족)
- **스케일**: 실 km → sim m 로 축소 (`scale_m_per_km` 파라미터). 1 km 실 = 30 m sim (기본값)

---

## 10. 개발 환경 요구사항

### 필수
- Rust stable (rustup)
- Git
- C++ 툴체인 (candle CUDA 빌드용): Windows = Visual Studio Build Tools, macOS = Xcode CLT, Linux = build-essential

### GPU 학습 (Phase 2+)
- **NVIDIA GPU + CUDA 11/12** (candle GPU feature)
- RTX 3060 이상 권장. RTX 3080 여유 있음
- VRAM 6 GB+

### 실 RC (Phase 3+)
- Raspberry Pi 5 (8 GB) + SD 카드 32 GB+
- USB 2.0 허브 (카메라 2대용)
- 아두캠 등 USB 광각 카메라 × 2 (FOV 120°+)
- ESP32 개발 보드
- 1/10 RC 섀시 (서보 + 모터 + ESC + LiPo)

### Python (일회성)
- Python 3.11+ — `car_sim/tools/import_osm.py` 실행용만

---

## 11. 다음 세션 시작할 때 AI 에게 줄 브리프

**아래 한 블록을 새 AI 세션 시작 시 그대로 복붙**:

```
프로젝트: 1/10 RC 자율주행 FSD. Rust 전용.

하드웨어 타겟:
- 섀시: 1/10 스케일 RC, 휠베이스 0.25m, 최고 3m/s
- 연산: Raspberry Pi 5 8GB + ESP32 (UART, 115200 baud)
- 센서: USB 스테레오 카메라 2개 (baseline 12cm, 지면 15cm, 광각 120°, 640x480→160x120)
- 액추에이터: 스티어링 서보 ±25°, 브러시리스 모터 via ESC, PWM

소프트웨어:
- 언어: Rust 100% (Python 은 OSM 임포트 일회성만)
- 딥러닝: candle (feature="ml", CUDA 학습)
- 웹 대시보드: tiny_http + 임베디드 HTML/JS
- 카메라: v4l 크레이트 (Linux)
- 시리얼: serialport 크레이트

현재 완료: heuristic FSD (LaneCenterModel + supervisor), 시뮬레이터 (합성 카메라·택시 모드·OSM 임포트), 자가 튜너 (auto_improve + live_tuner), 인시던트 로깅, 공간 hotspot 분석

다음 목표: Behavior Cloning 딥러닝 파이프라인
1. 데이터 수집: heuristic 주행을 (stereo frame, steering_gt, throttle_gt) 라벨로 저장
2. car_train 신규 binary: candle 로 PilotNetStereo 학습 (AdamW, MSE, 30 epoch)
3. 학습 모델로 sim 평가 후 heuristic 과 incident 비교
4. 실 RC 이식

작업 철칙:
- sim 에서 동작 확인 후 실 RC 이식
- 모든 FSD 로직은 DrivingModel / StereoCamera trait 경계 안쪽에서
- 한 번에 한 컴포넌트만 변경
- 새 기능 후 incident 카운트 증가하면 롤백

시작 순서:
1. cargo build --release 로 빌드 검증
2. docs/PROJECT_HANDOFF.md 와 docs/PROJECT_BRIEF.md 읽기
3. "우선순위 1: supervisor → fsd 크레이트 추출" 부터 진행
```

---

## 12. 참고 문헌

- NVIDIA PilotNet: arxiv 1604.07316 ("End to End Learning for Self-Driving Cars")
- CARLA: carla.org (실사급 AV 시뮬, 장기 참고)
- Duckietown: duckietown.org (RC 1/10 스케일, 현 프로젝트와 스케일 일치)
- candle (Rust ML): github.com/huggingface/candle
- OSM Overpass API: overpass-turbo.eu
