//! 하드웨어 추상화 — 시뮬레이션과 실제 ESP32 둘 다 지원.
//!
//! 통신 방식:
//!   Pi 5 ↔ ESP32 : UART (/dev/serial0, 115200 baud)
//!   프로토콜      : 7바이트 패킷
//!     [0xAA] [0x55] [throttle:i8] [steering:i8] [mode:u8] [emergency:u8] [checksum:u8]

use anyhow::Result;
use common::DriveCommand;
use std::time::Instant;
use tracing::info;

pub trait Actuator {
    fn send(&mut self, cmd: DriveCommand) -> Result<()>;
}

/// 시뮬레이션 액추에이터 — 실제 하드웨어 대신 로그 출력.
/// 명령 "변화"와 "주기적 하트비트" 둘 다 보여줘서 디버깅하기 쉽게.
pub struct SimActuator {
    last: DriveCommand,
    last_log: Instant,
}

impl SimActuator {
    pub fn new() -> Self {
        Self {
            last: DriveCommand::default(),
            last_log: Instant::now(),
        }
    }
}

impl Actuator for SimActuator {
    fn send(&mut self, cmd: DriveCommand) -> Result<()> {
        let changed =
            cmd.throttle != self.last.throttle || cmd.steering != self.last.steering;
        let heartbeat = self.last_log.elapsed().as_millis() >= 1000;

        if changed || heartbeat {
            info!(
                "[SIM → ESP32] throttle={:>+4} steering={:>+4}{}",
                cmd.throttle,
                cmd.steering,
                if cmd.emergency { " 🛑EMERGENCY" } else { "" },
            );
            self.last_log = Instant::now();
        }
        self.last = cmd;
        Ok(())
    }
}

// ============================================================
// 실제 ESP32 UART 액추에이터 (hardware feature)
// ============================================================
#[cfg(feature = "hardware")]
pub mod uart {
    use super::*;
    use serialport::SerialPort;

    pub struct Esp32Actuator {
        port: Box<dyn SerialPort>,
    }

    impl Esp32Actuator {
        pub fn open(path: &str, baud: u32) -> Result<Self> {
            let port = serialport::new(path, baud)
                .timeout(std::time::Duration::from_millis(50))
                .open()?;
            Ok(Self { port })
        }

        fn pack(cmd: DriveCommand) -> [u8; 7] {
            let mode_u8 = match cmd.mode {
                Some(common::DriveMode::Off)          => 0,
                Some(common::DriveMode::Manual)       => 1,
                Some(common::DriveMode::LaneFollow)   => 2,
                Some(common::DriveMode::FullAutonomy) => 3,
                Some(common::DriveMode::Emergency)    => 4,
                None                                  => 0xFF,
            };
            let bytes = [
                0xAA,
                0x55,
                cmd.throttle as u8,
                cmd.steering as u8,
                mode_u8,
                cmd.emergency as u8,
                0,
            ];
            let checksum = bytes.iter().take(6).fold(0u8, |a, b| a.wrapping_add(*b));
            let mut out = bytes;
            out[6] = checksum;
            out
        }
    }

    impl Actuator for Esp32Actuator {
        fn send(&mut self, cmd: DriveCommand) -> Result<()> {
            let packet = Self::pack(cmd);
            self.port.write_all(&packet)?;
            Ok(())
        }
    }
}

pub fn open_actuator() -> Result<Box<dyn Actuator + Send + Sync>> {
    #[cfg(feature = "hardware")]
    {
        match uart::Esp32Actuator::open("/dev/serial0", 115200) {
            Ok(a) => return Ok(Box::new(a)),
            Err(e) => tracing::warn!("UART 열기 실패: {}, 시뮬모드로 폴백", e),
        }
    }
    Ok(Box::new(SimActuator::new()))
}
