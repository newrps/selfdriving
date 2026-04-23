//! 자율주행 RC카 메인 루프 (라즈베리파이 5 / Jetson 위에서 실행).
//!
//! 구조:
//!   - tokio 비동기 런타임
//!   - 50Hz 메인 제어 루프 (control_loop)
//!   - 30Hz 비전 추론 루프 (vision_loop, FullAutonomy 모드일 때만)
//!   - WiFi 웹 서버 (web_control crate)
//!   - ESP32와 UART 통신해서 명령 전달
//!
//! 실행:
//!   PC 시뮬레이션:  cargo run --features sim
//!   Pi 실제 차량:   cargo run --release --no-default-features --features hardware

use anyhow::Result;
use common::{DriveCommand, DriveMode};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;
use tracing::{info, warn};
use vision::{model::DummyModel, model::DrivingModel, VisionConfig, VisionDecision};

mod hardware;
use hardware::Actuator;

#[tokio::main]
async fn main() -> Result<()> {
    init_logging();
    info!("🚗 car_brain 시작");

    // 공유 상태
    let app = web_control::AppState::new();

    // ESP32(혹은 sim) 액추에이터
    let actuator = hardware::open_actuator()?;
    let actuator = Arc::new(RwLock::new(actuator));

    // 1) 웹서버 — 포트는 환경변수 PORT 로 덮어쓸 수 있음 (기본 8080)
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8080);
    info!("🌐 웹 UI 포트: {} (환경변수 PORT 로 변경 가능)", port);
    let web_handle = {
        let app = app.clone();
        tokio::spawn(async move {
            if let Err(e) = web_control::run_server(app, port).await {
                warn!("웹서버 종료: {}", e);
            }
        })
    };

    // 2) 50Hz 제어 루프
    let control_handle = tokio::spawn(control_loop(
        app.clone(),
        actuator.clone(),
    ));

    // 3) 30Hz 비전 루프
    let vision_handle = tokio::spawn(vision_loop(
        app.clone(),
        VisionConfig::default(),
    ));

    // 4) 텔레메트리 송출 루프 (10Hz)
    let telem_handle = tokio::spawn(telemetry_loop(app.clone()));

    info!("✅ 모든 태스크 가동. http://<차량IP>:8080 접속 가능.");
    info!("   Ctrl+C 로 종료.");

    tokio::select! {
        _ = tokio::signal::ctrl_c() => info!("🛑 종료 신호 수신"),
        _ = web_handle              => warn!("웹서버 죽음"),
        _ = control_handle          => warn!("제어루프 죽음"),
        _ = vision_handle           => warn!("비전루프 죽음"),
        _ = telem_handle            => warn!("텔레메트리 죽음"),
    }

    info!("🏁 종료 — 액추에이터 안전 정지");
    actuator.write().await.send(DriveCommand::STOP)?;
    Ok(())
}

fn init_logging() {
    use tracing_subscriber::{fmt, EnvFilter};
    fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,car_brain=debug")),
        )
        .with_target(false)
        .compact()
        .init();
}

// ============================================================
// 50Hz 메인 제어 루프
// ============================================================
async fn control_loop(
    app: web_control::AppState,
    actuator: Arc<RwLock<Box<dyn Actuator + Send + Sync>>>,
) -> Result<()> {
    let mut command_rx = app.command_tx.subscribe();
    let mut tick = tokio::time::interval(Duration::from_millis(20));
    let mut current_cmd = DriveCommand::default();
    let mut last_command_at = tokio::time::Instant::now();

    loop {
        tokio::select! {
            // 새 명령 도착
            Ok(cmd) = command_rx.recv() => {
                current_cmd = cmd;
                last_command_at = tokio::time::Instant::now();

                if cmd.emergency {
                    let mut s = app.car.write().await;
                    s.mode = DriveMode::Emergency;
                    s.emergency_count += 1;
                    s.speed_kmh = 0.0;
                    drop(s);
                    actuator.write().await.send(DriveCommand::STOP)?;
                    continue;
                }
                if let Some(new_mode) = cmd.mode {
                    let mut s = app.car.write().await;
                    if s.mode != new_mode {
                        info!("🔄 모드 변경: {:?} → {:?}", s.mode, new_mode);
                    }
                    s.mode = new_mode;
                }
            }
            // 50Hz 주기
            _ = tick.tick() => {
                let elapsed_ms = last_command_at.elapsed().as_millis() as u32;

                // 현재 상태
                let mode = { app.car.read().await.mode };

                // 모드별 명령 결정
                let final_cmd = match mode {
                    DriveMode::Off | DriveMode::Emergency => DriveCommand::STOP,
                    DriveMode::Manual => {
                        if elapsed_ms > 500 { DriveCommand::STOP } else { current_cmd }
                    }
                    DriveMode::LaneFollow | DriveMode::FullAutonomy => {
                        // 비전 루프가 별도로 명령을 채널에 push 한다.
                        // current_cmd 가 가장 최근 비전 결과를 담고 있음.
                        current_cmd
                    }
                };

                // 안전 체크
                {
                    let s = app.car.read().await;
                    if s.check_safety().is_err() {
                        actuator.write().await.send(DriveCommand::STOP)?;
                        continue;
                    }
                }

                // 액추에이터에 전송
                actuator.write().await.send(final_cmd)?;

                // 텔레메트리 업데이트
                let mut s = app.car.write().await;
                s.last_command_ms = elapsed_ms;
                s.steering_deg = (final_cmd.steering as f32) * 0.45; // -45~+45도
                s.speed_kmh = (final_cmd.throttle as f32).abs() * 0.3; // 거친 추정
            }
        }
    }
}

// ============================================================
// 30Hz 비전 추론 루프 — 스테레오 (CSI0 좌 + CSI1 우)
// ============================================================
async fn vision_loop(
    app: web_control::AppState,
    cfg: VisionConfig,
) -> Result<()> {
    use vision::camera::{SimStereoCamera, StereoCamera};
    use vision::preprocess::Preprocessor;

    // 하드웨어(Jetson) 모드면 실제 V4L 스테레오, 아니면 시뮬레이션.
    // car_brain 의 `hardware` feature 가 vision 의 `camera` feature 를 활성화함.
    let mut camera: Box<dyn StereoCamera + Send> = {
        #[cfg(all(feature = "hardware", target_os = "linux"))]
        {
            use vision::camera::v4l_cam::V4lStereoCamera;
            match V4lStereoCamera::open(
                &cfg.left_device,
                &cfg.right_device,
                cfg.input_width,
                cfg.input_height,
            ) {
                Ok(c) => {
                    info!(
                        "📷 스테레오 카메라 오픈: L={}, R={}, baseline={}mm",
                        cfg.left_device, cfg.right_device, cfg.baseline_mm
                    );
                    Box::new(c) as Box<dyn StereoCamera + Send>
                }
                Err(e) => {
                    warn!("V4L 스테레오 실패 ({e}), 시뮬레이션으로 폴백");
                    Box::new(SimStereoCamera::from_color(
                        cfg.input_width, cfg.input_height, 100, 100, 120,
                    )) as Box<dyn StereoCamera + Send>
                }
            }
        }
        #[cfg(not(all(feature = "hardware", target_os = "linux")))]
        {
            info!("📷 시뮬레이션 스테레오 카메라");
            Box::new(SimStereoCamera::from_color(
                cfg.input_width, cfg.input_height, 100, 100, 120,
            )) as Box<dyn StereoCamera + Send>
        }
    };

    let preprocessor = Preprocessor::default();
    let mut model: Box<dyn DrivingModel + Send> = Box::new(DummyModel);

    let mut tick = tokio::time::interval(Duration::from_millis(33)); // 30fps

    loop {
        tick.tick().await;

        let mode = { app.car.read().await.mode };
        if !matches!(mode, DriveMode::LaneFollow | DriveMode::FullAutonomy) {
            continue;
        }

        let frame = match camera.capture_pair() {
            Ok(f) => f,
            Err(e) => { warn!("스테레오 캡처 실패: {}", e); continue; }
        };
        let input = preprocessor.process_stereo(&frame);
        let decision: VisionDecision = match model.infer(&input) {
            Ok(d) => d,
            Err(e) => { warn!("추론 실패: {}", e); continue; }
        };

        let cmd = decision.to_command(cfg.max_throttle_percent);
        let _ = app.command_tx.send(cmd);
    }
}

// ============================================================
// 10Hz 텔레메트리 브로드캐스트
// ============================================================
async fn telemetry_loop(app: web_control::AppState) -> Result<()> {
    let mut tick = tokio::time::interval(Duration::from_millis(100));
    loop {
        tick.tick().await;
        let s = *app.car.read().await;
        let _ = app.state_tx.send(s);
    }
}
