# 🚗 자율주행 RC카 — Pure Rust 프로젝트

테슬라 FSD 를 축소 흉내내는 1/10 스케일 RC 자동차.
**모델링부터 펌웨어까지 전부 Rust 로 작성**.

```
┌─────────────────────────────────────────────────────────────────┐
│                       자율주행 RC카 구조                         │
└─────────────────────────────────────────────────────────────────┘

   [웹 UI (HTML/JS)]                           [카메라 PiCam v2]
         │                                            │
         │ WebSocket                                  │ V4L2
         ▼                                            ▼
   ┌───────────────────── Raspberry Pi 5 ─────────────────────┐
   │                                                           │
   │   web_control ── car_brain ──────── vision (CNN 추론)     │
   │   (axum)        (tokio 메인루프)    (candle/tract)        │
   │                      │                                    │
   │                      │  7바이트 UART 패킷                 │
   └──────────────────────┼────────────────────────────────────┘
                          │
                          │ /dev/serial0  115200 baud
                          ▼
                    ┌───────────┐
                    │   ESP32   │ ← esp32_firmware (no_std Rust)
                    └───────────┘
                        │    │
                     PWM│    │PWM
                        ▼    ▼
                     [ESC]  [서보]
                       │      │
                       ▼      ▼
                   [BLDC모터] [조향]
```

---

## 📁 크레이트 구성 (Cargo 워크스페이스)

| 크레이트          | 역할                                              | 빌드 타겟         |
|------------------|--------------------------------------------------|-------------------|
| `common`         | 공유 타입 (`CarState`, `DriveCommand`, `CarError`) | PC + ESP32 (no_std) |
| `web_control`    | WiFi 웹 UI + WebSocket 서버 (axum)               | PC / Pi 5         |
| `vision`         | 카메라 · 전처리 · CNN 추론 (candle)              | PC / Pi 5 / Jetson |
| `car_brain`      | 메인 제어 루프 (50Hz 제어, 30Hz 비전, 10Hz 텔레) | PC / Pi 5         |
| `car_sim`        | 하드웨어 없이 로직 검증하는 시뮬레이터           | PC                |
| `esp32_firmware` | UART→PWM 변환 저수준 펌웨어 (워크스페이스 밖)    | xtensa-esp32      |

---

## 🎯 실행 시나리오

### 1) 부품 도착 전 — PC 에서 시뮬레이터 돌리기
```bash
cd car_project
cargo run -p car_sim
```
→ 가짜 초음파·LiDAR 센서로 7틱 자율주행 시퀀스가 출력됨.

### 2) 웹 UI 만 먼저 테스트 (시뮬 액추에이터)
```bash
cargo run -p car_brain --features sim
```
→ 브라우저에서 `http://localhost:8080` 접속. 조이스틱으로 "가상 차량" 조종.

### 3) 실제 차량 배포 (Pi 5)
```bash
# Pi 5 에서
cargo run -p car_brain --release --no-default-features --features hardware
```
→ UART 로 ESP32 와 통신. 카메라 캡처. CNN 추론.

### 4) ESP32 펌웨어 플래시 (별도 단계)
```bash
cd esp32_firmware
cargo build --release
espflash flash --monitor target/xtensa-esp32-none-elf/release/esp32_firmware
```

---

## 🔌 UART 프로토콜 (Pi 5 ↔ ESP32)

7바이트 고정 길이 패킷. 50Hz (20ms 마다 1패킷).

```
Byte 0  │ 0xAA        │ Sync Mark 0
Byte 1  │ 0x55        │ Sync Mark 1
Byte 2  │ throttle    │ -100..+100 (i8)
Byte 3  │ steering    │ -100..+100 (i8)
Byte 4  │ mode        │ 0=Off 1=Manual 2=Lane 3=FSD 4=Emerg 0xFF=유지
Byte 5  │ emergency   │ 0 또는 1
Byte 6  │ checksum    │ (byte0..byte5).sum() wrapping
```

ESP32 는 500ms 이상 패킷이 안 오면 **페일세이프** (모든 PWM 중립 1500us).

---

## 🧪 테스트

```bash
# 전체 테스트 (워크스페이스)
cargo test --workspace

# common 크레이트만
cargo test -p common

# 특정 테스트만
cargo test -p car_sim lidar_filters_angle_range
```

`esp32_firmware` 는 워크스페이스 밖이라 `cargo test --workspace` 로 돌지 않아요.
ESP32 단위 테스트는 Xtensa 타겟 때문에 복잡 — 호스트에서 parser 로직만 따로 검증하는 것이 낫습니다.

---

## 📋 개발 순서 가이드

초보자 기준 권장 학습/개발 순서:

1. **`common`** 를 읽고 타입 감각 익히기 (Enum, Result, trait)
2. **`car_sim`** 실행 → 콘솔에서 자율주행 "흉내" 확인
3. **`web_control`** 로 UI 먼저 띄워보기 (모바일/PC 브라우저)
4. **`car_brain`** 의 3개 루프 (control/vision/telemetry) 읽기
5. **`vision::model`** DummyModel → PilotNet 으로 교체 (ml feature)
6. **`esp32_firmware`** 는 ESP32 보드 있을 때 마지막으로

---

## 🛒 부품

`/selfdriving/bom_parts_list.xlsx` 참고 (예산 ~49만원).

주요 품목:
- Raspberry Pi 5 8GB (메인 컴퓨터)
- ESP32 DevKitC (저수준 PWM 컨트롤러)
- 1/10 RC 섀시 롤러 키트
- Pi Camera v2
- HC-SR04 초음파 × 3
- 2S/3S LiPo + 5V UBEC

---

## ⚖️ 라이선스

MIT OR Apache-2.0
