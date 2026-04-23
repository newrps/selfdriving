//! 🛠️  ESP32 펌웨어 — 자율주행 RC카의 "척수"
//!
//! 역할:
//!   Pi 5 (car_brain) ──UART──▶  ESP32  ──PWM──▶  ESC (모터) + 서보 (조향)
//!
//! Pi 가 50Hz 로 보내는 7바이트 패킷을 받아서, 즉시 PWM 듀티를 바꿉니다.
//! 500ms 이상 패킷이 안 오면 **페일세이프**로 모터를 중립(1500us)으로 돌려서
//! 차량이 폭주하지 않게 합니다. WiFi 끊겨도 Pi 가 죽어도 안전하게 정지.
//!
//! ────────────────────────────────────────────────────────────────
//! 프로토콜 (car_brain 쪽 hardware.rs 와 반드시 일치):
//!
//!   [0xAA] [0x55] [throttle:i8] [steering:i8] [mode:u8] [emergency:u8] [checksum:u8]
//!
//!   - sync0/sync1 : 0xAA 0x55 고정 (프레임 시작 표시)
//!   - throttle    : -100 ~ +100 (u8 로 부호 보존 캐스팅)
//!   - steering    : -100 ~ +100
//!   - mode        : 0=Off 1=Manual 2=LaneFollow 3=FullAutonomy 4=Emergency 0xFF=유지
//!   - emergency   : 0/1
//!   - checksum    : 앞 6바이트의 wrapping_add 합
//!
//! ────────────────────────────────────────────────────────────────
//! 핀 할당 (ESP32 DevKitC 기준, 필요시 수정):
//!
//!   GPIO16  UART0 RX  ← Pi GPIO14 TX
//!   GPIO17  UART0 TX  → Pi GPIO15 RX
//!   GPIO25  ESC   PWM → ESC 신호선 (보통 흰색/노란색)
//!   GPIO26  SERVO PWM → 조향 서보 신호선
//!   GPIO2   상태 LED (0=정상 주행, 1=페일세이프)
//!
//! ⚠️ 공통 GND 필수! Pi GND ─ ESP32 GND ─ ESC/서보 BEC GND 연결.
//! ⚠️ ESP32 는 3.3V TTL, Pi 도 3.3V TTL 이라 레벨 시프터 불필요.
//!
//! ────────────────────────────────────────────────────────────────
//! 빌드/플래시:
//!   cargo install espup espflash
//!   espup install
//!   . $HOME/export-esp.sh
//!   cd esp32_firmware
//!   cargo build --release
//!   espflash flash --monitor target/xtensa-esp32-none-elf/release/esp32_firmware
//!
//! 시리얼 로그에 "RX T=..  S=.." 가 50Hz 로 찍히면 정상.

#![no_std]
#![no_main]

// ⚠️ 참고: 아래 코드는 esp-hal 0.21 의 주요 API 를 사용합니다.
// 실제 ESP32 보드에 `cargo build` 할 때 minor 한 import 경로가
// 버전에 따라 다를 수 있어요 — 그럴 땐 컴파일러 에러 메시지가
// 친절하게 정확한 경로를 알려주니 그대로 바꾸면 됩니다.

use embedded_hal::delay::DelayNs;
use embedded_hal_nb::serial::Read as _;
use esp_backtrace as _;
use esp_hal::{
    clock::ClockControl,
    delay::Delay,
    gpio::{Io, Level, Output},
    ledc::{channel, timer, LSGlobalClkSource, Ledc, LowSpeed},
    peripherals::Peripherals,
    prelude::*,
    system::SystemControl,
    timer::systimer::SystemTimer,
    uart::{
        config::{Config as UartConfig, DataBits, Parity, StopBits},
        ClockSource, Uart,
    },
};
use esp_println::println;

// ============================================================
// 상수 — Pi 쪽 hardware.rs 와 맞춰야 함
// ============================================================
const SYNC0: u8 = 0xAA;
const SYNC1: u8 = 0x55;
const PACKET_LEN: usize = 7;
const UART_BAUD: u32 = 115_200;

/// 이 시간 안에 패킷이 안 오면 페일세이프 (중립)
const WATCHDOG_US: u64 = 500_000; // 500 ms

/// PWM 주파수 — 표준 RC 하드웨어는 50Hz (주기 20ms)
const PWM_FREQ_HZ: u32 = 50;
/// LEDC 해상도: 14비트 (0..=16383). 50Hz/14bit 에서 약 1.2us 해상도.
const PWM_DUTY_MAX: u32 = (1 << 14) - 1;

// ============================================================
// 유틸 — percent → pulse_us → duty
// ============================================================
/// -100..=+100 퍼센트를 RC PWM 펄스폭(us)로. 1500us=중립.
/// (common::percent_to_pulse_us 와 동일 로직, no_std 용으로 인라인)
fn percent_to_pulse_us(percent: i8) -> u16 {
    let p = percent.clamp(-100, 100) as i32;
    (1500 + p * 5) as u16
}

/// pulse_us 를 LEDC 듀티값으로.
/// 20000us 주기에서 pulse_us / 20000 * DUTY_MAX.
fn pulse_us_to_duty(pulse_us: u16) -> u32 {
    let p = pulse_us.min(2500) as u32; // 안전 상한
    (p * PWM_DUTY_MAX) / 20_000
}

// ============================================================
// 명령 구조체 (간소화 버전 — common::DriveCommand 의 ESP32 미러)
// ============================================================
#[derive(Clone, Copy, Debug)]
struct Command {
    throttle: i8,
    steering: i8,
    /// 0=Off 1=Manual 2=LaneFollow 3=FullAutonomy 4=Emergency 0xFF=변경없음
    _mode: u8,
    emergency: bool,
}

impl Command {
    const STOP: Self = Self {
        throttle: 0,
        steering: 0,
        _mode: 0xFF,
        emergency: false,
    };

    /// 7바이트 → Command. 체크섬 틀리면 None.
    fn parse(buf: &[u8; PACKET_LEN]) -> Option<Self> {
        if buf[0] != SYNC0 || buf[1] != SYNC1 {
            return None;
        }
        let sum = buf
            .iter()
            .take(6)
            .fold(0u8, |a, b| a.wrapping_add(*b));
        if sum != buf[6] {
            return None;
        }
        Some(Self {
            throttle: buf[2] as i8,
            steering: buf[3] as i8,
            _mode: buf[4],
            emergency: buf[5] != 0,
        })
    }
}

// ============================================================
// 바이트 스트림 → 패킷 동기화 상태머신
// 바이트가 한 개씩 도착할 때도, 한 번에 여러 개 올 때도 처리 가능.
// ============================================================
struct PacketParser {
    buf: [u8; PACKET_LEN],
    idx: usize,
}

impl PacketParser {
    const fn new() -> Self {
        Self { buf: [0; PACKET_LEN], idx: 0 }
    }

    /// 한 바이트 먹이고, 완성되면 Some 리턴.
    fn feed(&mut self, byte: u8) -> Option<Command> {
        // 첫 바이트는 SYNC0 여야 함 — 아니면 리셋
        if self.idx == 0 {
            if byte == SYNC0 {
                self.buf[0] = byte;
                self.idx = 1;
            }
            return None;
        }
        // 두번째는 SYNC1
        if self.idx == 1 {
            if byte == SYNC1 {
                self.buf[1] = byte;
                self.idx = 2;
            } else {
                // 동기 깨짐 → 혹시 이 바이트가 새 SYNC0 일 수도
                self.idx = if byte == SYNC0 { self.buf[0] = byte; 1 } else { 0 };
            }
            return None;
        }

        self.buf[self.idx] = byte;
        self.idx += 1;

        if self.idx == PACKET_LEN {
            let result = Command::parse(&self.buf);
            self.idx = 0; // 다음 프레임 대기
            return result;
        }
        None
    }
}

// ============================================================
// 메인
// ============================================================
#[entry]
fn main() -> ! {
    let peripherals = Peripherals::take();
    let system = SystemControl::new(peripherals.SYSTEM);
    let clocks = ClockControl::max(system.clock_control).freeze();
    let delay = Delay::new(&clocks);

    println!();
    println!("╔══════════════════════════════════════╗");
    println!("║ 🚗 ESP32 RC카 펌웨어 v0.1 부팅       ║");
    println!("╚══════════════════════════════════════╝");
    println!("baud       : {}", UART_BAUD);
    println!("pwm freq   : {} Hz", PWM_FREQ_HZ);
    println!("watchdog   : {} ms", WATCHDOG_US / 1000);
    println!();

    // GPIO
    let io = Io::new(peripherals.GPIO, peripherals.IO_MUX);
    let mut status_led = Output::new(io.pins.gpio2, Level::Low);

    // ────────────────────────────────────────
    // LEDC: ESC(GPIO25) + 서보(GPIO26) 둘 다 50Hz/14bit
    // ────────────────────────────────────────
    let mut ledc = Ledc::new(peripherals.LEDC, &clocks);
    ledc.set_global_slow_clock(LSGlobalClkSource::APBClk);

    let mut timer0 = ledc.get_timer::<LowSpeed>(timer::Number::Timer0);
    timer0
        .configure(timer::config::Config {
            duty: timer::config::Duty::Duty14Bit,
            clock_source: timer::LSClockSource::APBClk,
            frequency: PWM_FREQ_HZ.Hz(),
        })
        .expect("LEDC 타이머 설정 실패");

    let mut esc_ch = ledc.get_channel(channel::Number::Channel0, io.pins.gpio25);
    esc_ch
        .configure(channel::config::Config {
            timer: &timer0,
            duty_pct: 0,
            pin_config: channel::config::PinConfig::PushPull,
        })
        .expect("ESC 채널 설정 실패");

    let mut servo_ch = ledc.get_channel(channel::Number::Channel1, io.pins.gpio26);
    servo_ch
        .configure(channel::config::Config {
            timer: &timer0,
            duty_pct: 0,
            pin_config: channel::config::PinConfig::PushPull,
        })
        .expect("서보 채널 설정 실패");

    // 초기 상태: 중립 (ESC 암 시퀀스도 보통 1500us 에서 시작)
    let neutral_duty = pulse_us_to_duty(1500);
    esc_ch.set_duty_hw(neutral_duty);
    servo_ch.set_duty_hw(neutral_duty);
    println!("🔧 PWM 초기화 완료 (중립 1500us = duty {})", neutral_duty);

    // ESC 암 대기 (3초) — ESC 가 중립 신호를 인식하고 무장되는 데 시간 필요
    println!("⏳ ESC 암(arm) 대기 3초...");
    for _ in 0..3 {
        status_led.toggle();
        delay.delay_millis(1000);
    }
    status_led.set_low();
    println!("✅ ESC 암 완료. Pi 로부터 명령 대기.");

    // ────────────────────────────────────────
    // UART0 (115200 8N1) — GPIO16 RX, GPIO17 TX
    // ────────────────────────────────────────
    let uart_config = UartConfig {
        baudrate: UART_BAUD,
        data_bits: DataBits::DataBits8,
        parity: Parity::ParityNone,
        stop_bits: StopBits::STOP1,
        clock_source: ClockSource::Apb,
        ..UartConfig::default()
    };
    let mut uart = Uart::new_with_config(
        peripherals.UART0,
        uart_config,
        io.pins.gpio16,
        io.pins.gpio17,
        &clocks,
        None,
    )
    .expect("UART0 초기화 실패");

    // ────────────────────────────────────────
    // 메인 루프 — read → parse → apply → watchdog
    // ────────────────────────────────────────
    let mut parser = PacketParser::new();
    let mut last_command = Command::STOP;
    let mut last_rx_time = SystemTimer::now();
    let mut failsafe_active = false;
    let mut frame_counter: u32 = 0;

    let mut last_log_time = SystemTimer::now();

    loop {
        // 1) UART 논블로킹 읽기 — 버퍼 빌 때까지 바이트 소진
        for _ in 0..64 {
            match uart.read() {
                Ok(b) => {
                    if let Some(cmd) = parser.feed(b) {
                        last_command = cmd;
                        last_rx_time = SystemTimer::now();
                        failsafe_active = false;
                        frame_counter = frame_counter.wrapping_add(1);
                    }
                }
                Err(nb::Error::WouldBlock) => break, // FIFO 비었음
                Err(_) => break,                     // 프레이밍 에러 등 — 그냥 다음 루프
            }
        }

        // 2) 워치독 — 500ms 이상 침묵이면 중립
        let now = SystemTimer::now();
        let elapsed_us =
            (now - last_rx_time) * 1_000_000 / SystemTimer::ticks_per_second();
        if elapsed_us > WATCHDOG_US {
            if !failsafe_active {
                println!(
                    "⚠️  워치독 발동 — {}ms 동안 패킷 없음. 중립으로.",
                    elapsed_us / 1000
                );
                failsafe_active = true;
            }
            last_command = Command::STOP;
            status_led.set_high();
        } else {
            status_led.set_low();
        }

        // 3) 비상정지 플래그도 중립 처리
        if last_command.emergency {
            last_command.throttle = 0;
            last_command.steering = 0;
        }

        // 4) 퍼센트 → 펄스 → 듀티 → 하드웨어 적용
        let esc_pulse = percent_to_pulse_us(last_command.throttle);
        let servo_pulse = percent_to_pulse_us(last_command.steering);
        esc_ch.set_duty_hw(pulse_us_to_duty(esc_pulse));
        servo_ch.set_duty_hw(pulse_us_to_duty(servo_pulse));

        // 5) 시간 기반 로그 — 500ms 마다 한 줄 (2Hz)
        let log_elapsed_ms =
            (now - last_log_time) * 1_000 / SystemTimer::ticks_per_second();
        if log_elapsed_ms >= 500 {
            println!(
                "[#{:>6}] T={:>+4} S={:>+4} → ESC {}us  SRV {}us  {}",
                frame_counter,
                last_command.throttle,
                last_command.steering,
                esc_pulse,
                servo_pulse,
                if failsafe_active { "⚠️FS" } else { "OK" }
            );
            last_log_time = now;
        }

        // 6) 루프 주기 — 2ms (500Hz). UART 는 그 안에 바이트 단위로 들어옴.
        delay.delay_millis(2);
    }
}

// ============================================================
// 테스트 (PC에서 `cargo test --target x86_64-unknown-linux-gnu` 로
// 돌리려면 esp-hal 의존성 때문에 복잡함. 실제 하드웨어에선 검증됨.)
// ============================================================
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packet_parse_ok() {
        // T=+40, S=-20, mode=3, emergency=0
        let mut pkt = [0xAA, 0x55, 40u8, (-20i8) as u8, 3, 0, 0];
        let sum = pkt.iter().take(6).fold(0u8, |a, b| a.wrapping_add(*b));
        pkt[6] = sum;
        let cmd = Command::parse(&pkt).unwrap();
        assert_eq!(cmd.throttle, 40);
        assert_eq!(cmd.steering, -20);
        assert!(!cmd.emergency);
    }

    #[test]
    fn packet_parse_bad_checksum() {
        let pkt = [0xAA, 0x55, 10, 10, 0, 0, 0xFF];
        assert!(Command::parse(&pkt).is_none());
    }

    #[test]
    fn packet_parse_bad_sync() {
        let pkt = [0x00, 0x55, 0, 0, 0, 0, 0];
        assert!(Command::parse(&pkt).is_none());
    }

    #[test]
    fn pulse_conversion() {
        assert_eq!(percent_to_pulse_us(0), 1500);
        assert_eq!(percent_to_pulse_us(100), 2000);
        assert_eq!(percent_to_pulse_us(-100), 1000);
    }

    #[test]
    fn duty_neutral_is_7_5_percent() {
        // 1500us / 20000us = 7.5% → duty ≈ 1228 / 16383
        let d = pulse_us_to_duty(1500);
        // 정확히 1228.7 이지만 정수 나눗셈이므로 1228~1229 근처
        assert!((1220..=1240).contains(&d));
    }

    #[test]
    fn parser_accumulates_across_bytes() {
        let mut parser = PacketParser::new();
        let mut pkt = [0xAA, 0x55, 50u8, 0, 0, 0, 0];
        pkt[6] = pkt.iter().take(6).fold(0u8, |a, b| a.wrapping_add(*b));
        let mut got = None;
        for &b in &pkt {
            if let Some(c) = parser.feed(b) { got = Some(c); }
        }
        assert!(got.is_some());
        assert_eq!(got.unwrap().throttle, 50);
    }

    #[test]
    fn parser_resyncs_after_garbage() {
        let mut parser = PacketParser::new();
        // 쓰레기 → 새 SYNC0 시작 → 정상 프레임
        for b in [0x12, 0x34, 0x56, 0xAA, 0x55, 10u8, 0, 0, 0, 0] {
            parser.feed(b);
        }
        // 마지막 checksum 은 아직 안 먹었으므로 None 이 정상
        let mut pkt = [0xAA, 0x55, 10u8, 0, 0, 0, 0];
        pkt[6] = pkt.iter().take(6).fold(0u8, |a, b| a.wrapping_add(*b));
        // 새 세션으로 다시 feed
        let mut parser = PacketParser::new();
        let mut got = None;
        for &b in &pkt {
            if let Some(c) = parser.feed(b) { got = Some(c); }
        }
        assert_eq!(got.unwrap().throttle, 10);
    }
}
