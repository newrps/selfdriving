# car_sim — 자율주행 RC카 시뮬레이터 (폴리라인 시나리오)

하드웨어(Jetson + 카메라 + 모터) 없이 **PC 에서** FSD 파이프라인 전체를 돌립니다.
이제 **실제 국도 경로** (서울→진도 등) 를 폴리라인 트랙으로 따라갑니다.

`car_brain` 에서 쓰는 것과 **완전히 동일한** `vision` crate (전처리 + 모델 트레이트)
를 사용하므로, 실제 차량에 올리기 전에 PC 에서 로직 버그를 다 잡을 수 있어요.

```
┌─ TrackStereoCamera ─┐   ┌─ Preprocessor ─┐   ┌─ DrivingModel ─┐   ┌─ CarPose ─┐
│ 합성 스테레오 RGB   │→ │ 크롭/리사이즈/   │→ │ 추론           │→ │ 자전거    │
│ (좌/우 160×120)     │   │ 정규화 6ch CHW  │   │ steer/throttle │   │ 운동모델  │
└─────────────────────┘   └────────────────┘   └────────────────┘   └───────────┘
         ↑                                                               │
         └───────────────── Arc<Mutex<CarPose>> ─────────────────────────┘
                                       │
                            PolylineTrack (scenarios/*.json)
```

## 시나리오 (scenarios/*.json)

| 파일 | 설명 | 길이 (sim m) |
|---|---|---|
| `seoul_jindo.json` | 서울→진도 국도 1호→13호 (26 waypoint) | 594 |
| `circle.json` | 원형 트랙 회귀 테스트 | 18 |
| `busan_seoul_east.json` | 부산→서울 동해안 국도 7호 | 840 |
| `incheon_gangneung.json` | 인천→강릉 (국도 6호) | 425 |

스케일: `scale_m_per_km` = 1.5 (실 1km = 시뮬 1.5m). `waypoints` 는 [lon, lat, name] 배열.
새 시나리오 추가하려면 같은 포맷으로 JSON 만 추가하면 됨.

## 실행 (Rust)

```bash
cd car_project
cargo run -p car_sim --release                                       # 기본: 서울→진도

# 시나리오 바꾸기
SIM_SCENARIO=car_sim/scenarios/circle.json           cargo run -p car_sim --release
SIM_SCENARIO=car_sim/scenarios/busan_seoul_east.json cargo run -p car_sim --release
SIM_SCENARIO=car_sim/scenarios/incheon_gangneung.json cargo run -p car_sim --release

# 모델 바꾸기
SIM_MODEL=dummy    cargo run -p car_sim --release
SIM_MODEL=lane     cargo run -p car_sim --release   # 기본
SIM_MODEL=pilotnet cargo run -p car_sim --release --features ml

# 출력 폴더 바꾸기
SIM_OUT=./runs/seoul_jindo_$(date +%Y%m%d) cargo run -p car_sim --release
```

출력:
* `sim_output/trajectory.csv` — 틱별 자세/속도/명령/차선오차/진행도
* `sim_output/scenario_meta.json` — 시나리오명/waypoints (시각화에서 씀)
* `sim_output/tickNNNNN_L.png`, `tickNNNNN_R.png` — 주기적 스테레오 쌍

## 시각화

```bash
SIM_OUT=sim_output python3 visualize_polyline.py
```

`sim_report.png` 생성 — 트랙(waypoint 포함) + 궤적 + 차선오차 + 명령 + 6 POV 프레임.

## Python 미러 (알고리즘 검증용)

cargo 없이 바로 로직 확인할 때 씁니다. Rust 와 **1:1 동일 공식**.

```bash
pip install numpy Pillow matplotlib --break-system-packages
python3 sim_polyline.py                              # 기본: seoul_jindo
SIM_SCENARIO=scenarios/circle.json python3 sim_polyline.py
python3 visualize_polyline.py
```

## 구조

```
src/
├── main.rs              # 루프: capture → preprocess → infer → command → step
├── world.rs             # CarPose + 자전거 모델 (Track = PolylineTrack 별칭)
├── polyline_track.rs    # PolylineTrack — JSON 로드, closest_point, s→(x,y) 변환
├── render.rs            # TrackStereoCamera (s 축으로 차선 샘플링)
└── heuristic_model.rs   # LaneCenterModel — 코너 감속 포함

scenarios/
├── seoul_jindo.json        # 서울→진도 (기본)
├── circle.json             # 원형 (회귀)
├── busan_seoul_east.json   # 부산→서울 동해안
└── incheon_gangneung.json  # 인천→강릉

polyline_track.py       # Python 미러 (PolylineTrack 등가)
sim_polyline.py         # Python 미러 루프
visualize_polyline.py   # matplotlib 리포트
```

## 주요 파라미터 (main.rs)

| 상수 | 값 | 의미 |
|---|---|---|
| `BASELINE_M` | 0.12 | 스테레오 베이스라인 (m) — 3D 마스트와 동일 |
| `CAMERA_FOV_DEG` | 120 | 카메라 수평 시야각 |
| `IMG_W × IMG_H` | 160 × 120 | 합성 이미지 해상도 = 모델 입력 |
| `WHEELBASE_M` | 0.25 | 1/10 스케일 RC카 축간거리 |
| `SIM_HZ` | 30 | 시뮬 주기 = 실차 비전 루프 주기 |
| `MAX_THROTTLE_PCT` | 85 | 긴 트랙 완주용 (안전 상한) |
| `DEFAULT_TICKS` | 12000 | 최대 6.7분 |

## 좌표/부호 관례

**월드**: x = 동(오른쪽), y = 북(위), heading 라디안 (0 = +x, +π/2 = +y).
**폴리라인 부호있는 측방거리**: `+` = 진행방향의 왼쪽, `-` = 오른쪽.
**명령 `DriveCommand`**: throttle +100=풀전진, steering -100=풀좌회전.

자전거 모델 내부에서 δ_physics = -steering_deg 로 부호 변환 (물리 관례: 양수 δ = 좌회전/반시계).

## 시나리오 추가하는 법

1. `scenarios/my_route.json` 파일 생성:
   ```json
   {
     "name": "my_route",
     "description": "...",
     "scale_m_per_km": 1.5,
     "waypoints": [
       [lon, lat, "도시1"],
       [lon, lat, "도시2"]
     ]
   }
   ```
2. `SIM_SCENARIO=car_sim/scenarios/my_route.json cargo run -p car_sim --release` 로 실행.

로컬 미터 좌표계를 직접 쓰려면 `"waypoints_are_local_m": true` 추가하고 waypoints 를 (x_m, y_m) 로 적으면 됨.

## 다음 단계

1. **데이터 수집 모드**: 사람이 웹 UI 로 주행 → (stereo_pair, steering_gt, throttle_gt) 저장
2. **candle 학습**: PilotNetStereo 를 수집 데이터로 train → safetensors 저장
3. **sim 재평가**: 학습된 weights 로 `SIM_MODEL=pilotnet` 돌려서 차선 추종 정확도 측정
4. **실차 배포**: 동일 weights 를 `car_brain` 이 `models/pilotnet_stereo.safetensors` 로 로드
