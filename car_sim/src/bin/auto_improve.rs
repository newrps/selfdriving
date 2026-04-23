//! 자율 개선 루프 (Rust 버전).
//!
//! `car_sim` 바이너리를 배치 모드(SIM_LIVE=0, SIM_TAXI=1)로 반복 실행하면서
//! LaneCenterModel knob 들을 hill-climb 튜닝한다.
//!
//! 매 iteration 마다:
//!   1. 현재 knob 조합을 env var 로 넣고 `target/release/car_sim` 호출
//!   2. `sim_output/run_summary.json` 파싱 → 점수 계산
//!   3. 직전 best 보다 좋으면 knob 유지, 아니면 revert
//!   4. 이력을 `car_sim/tools/auto_improve_history.jsonl` 에 append
//!
//! 실행:
//!   cargo run --release --bin auto_improve                     # 무한 (Ctrl+C 로 종료)
//!   cargo run --release --bin auto_improve -- --iters 100      # 고정 횟수
//!   cargo run --release --bin auto_improve -- --ticks 5000     # 더 긴 sim

use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::Value;
use std::collections::HashMap;
use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

/// 튜닝 대상 knob — (env 이름, 기본값, 하한, 상한, 기본값 대비 step 비율).
const KNOBS: &[(&str, f32, f32, f32, f32)] = &[
    ("SIM_STEER_GAIN", 1.6, 1.0, 2.4, 0.10),
    ("SIM_TARGET_THROTTLE", 0.70, 0.45, 0.85, 0.08),
    ("SIM_NEAR_WEIGHT", 0.30, 0.10, 0.60, 0.15),
    ("SIM_FAR_WEIGHT", 0.70, 0.40, 0.95, 0.10),
    ("SIM_CORNER_BRAKE", 0.70, 0.30, 1.00, 0.15),
    ("SIM_STEER_DECAY", 0.85, 0.70, 0.95, 0.05),
    // 신규 — 시야 신뢰도 기반 감속 계열
    ("SIM_CONF_FLOOR", 0.35, 0.15, 0.60, 0.20),
    ("SIM_CONF_FULL_PIX", 300.0, 100.0, 600.0, 0.25),
    ("SIM_UNCERTAINTY_GAIN", 0.80, 0.20, 1.50, 0.20),
];

/// incidents 별 점수 패널티 가중치.
const INCIDENT_WEIGHTS: &[(&str, f32)] = &[
    ("lane_excursion", 20.0),
    ("harsh_steering", 2.0),
    ("ran_red_light", 60.0),
    ("ran_yellow_light", 15.0),
    ("pedestrian_near_miss", 80.0),
];

#[derive(Clone, Default)]
struct RunResult {
    score: f32,
    counts: HashMap<String, u32>,
    distance_m: f32,
    trips: u32,
    sim_time_s: f32,
    wall_s: f32,
    failed: bool,
}

fn score_run(summary: &Value) -> (f32, HashMap<String, u32>, f32, u32, f32) {
    let metrics = summary.get("metrics").cloned().unwrap_or(Value::Null);
    let counts_val = summary.get("counts").cloned().unwrap_or(Value::Null);
    let distance = metrics
        .get("total_distance_m")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    let trips = metrics
        .get("trips_completed")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;
    let progress = metrics
        .get("final_progress")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    let sim_time_s = metrics
        .get("sim_time_s")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    let mut counts: HashMap<String, u32> = HashMap::new();
    if let Some(obj) = counts_val.as_object() {
        for (k, v) in obj {
            counts.insert(k.clone(), v.as_u64().unwrap_or(0) as u32);
        }
    }
    let positive = distance + trips as f32 * 30.0 + progress * 20.0;
    let penalty: f32 = INCIDENT_WEIGHTS
        .iter()
        .map(|(k, w)| *counts.get(*k).unwrap_or(&0) as f32 * *w)
        .sum();
    (positive - penalty, counts, distance, trips, sim_time_s)
}

fn run_sim(knobs: &HashMap<&'static str, f32>, ticks: u32, scenario: &str) -> Result<RunResult> {
    // summary 파일 초기화
    let summary_path = Path::new("sim_output/run_summary.json");
    let _ = std::fs::remove_file(summary_path);

    // binary 경로: target/release/car_sim — 없으면 cargo build 로 한 번 빌드
    let bin = PathBuf::from("target/release/car_sim");
    if !bin.exists() {
        eprintln!("   🔧 target/release/car_sim 없음 — cargo build 실행");
        let status = Command::new("cargo")
            .args(["build", "--release", "--quiet", "--bin", "car_sim"])
            .status()
            .context("cargo build 실행 실패")?;
        if !status.success() {
            anyhow::bail!("cargo build 실패");
        }
    }

    let t0 = Instant::now();
    let mut cmd = Command::new(&bin);
    cmd.env("SIM_TAXI", "1")
        .env("SIM_LIVE", "0")
        .env("SIM_TICKS", ticks.to_string())
        .env("SIM_MODEL", "lane")
        .env("SIM_SCENARIO", scenario);
    // RUST_LOG 기본 warn — 이미 설정돼 있으면 존중
    if env::var_os("RUST_LOG").is_none() {
        cmd.env("RUST_LOG", "warn");
    }
    for (k, v) in knobs {
        cmd.env(k, format!("{:.4}", v));
    }
    let output = cmd.output().context("car_sim 실행 실패")?;
    let wall_s = t0.elapsed().as_secs_f32();

    if !output.status.success() {
        eprintln!(
            "⚠️  sim exit code={:?} wall={:.1}s\n{}",
            output.status.code(),
            wall_s,
            String::from_utf8_lossy(&output.stderr)
                .lines()
                .rev()
                .take(5)
                .collect::<Vec<_>>()
                .join("\n")
        );
        return Ok(RunResult {
            wall_s,
            failed: true,
            ..Default::default()
        });
    }

    if !summary_path.exists() {
        eprintln!("⚠️  run_summary.json 없음 (wall {:.1}s)", wall_s);
        return Ok(RunResult {
            wall_s,
            failed: true,
            ..Default::default()
        });
    }
    let text = std::fs::read_to_string(summary_path)?;
    let summary: Value = serde_json::from_str(&text)?;
    let (score, counts, distance_m, trips, sim_time_s) = score_run(&summary);
    Ok(RunResult {
        score,
        counts,
        distance_m,
        trips,
        sim_time_s,
        wall_s,
        failed: false,
    })
}

#[derive(Serialize)]
struct HistoryRecord<'a> {
    iter: u32,
    started_at: String,
    knobs: &'a HashMap<&'static str, f32>,
    score: Option<f32>,
    accepted: bool,
    failed: bool,
    delta: Option<(String, f32, f32)>, // (knob, old, new)
    wall_s: f32,
    sim_time_s: f32,
    distance_m: f32,
    trips: u32,
    counts: &'a HashMap<String, u32>,
}

fn write_history(path: &Path, rec: &HistoryRecord) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{}", serde_json::to_string(rec)?)?;
    Ok(())
}

/// 매우 간단한 LCG — std 만 써서 외부 rand 크레이트 피함.
struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0xDEAD_BEEF } else { seed })
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() as f32) / (u32::MAX as f32)
    }
    fn choose_knob(&mut self) -> &'static (&'static str, f32, f32, f32, f32) {
        let idx = self.next_u32() as usize % KNOBS.len();
        &KNOBS[idx]
    }
}

fn now_iso() -> String {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    format!("{:.3}", t)
}

fn save_best(best: &HashMap<&'static str, f32>) -> Result<()> {
    std::fs::create_dir_all("sim_output")?;
    // JSON
    let obj: serde_json::Map<String, Value> = best
        .iter()
        .map(|(k, v)| (k.to_string(), Value::from(*v)))
        .collect();
    std::fs::write(
        "sim_output/best_knobs.json",
        serde_json::to_string_pretty(&Value::Object(obj))?,
    )?;
    // ENV (bash source 가능)
    let mut env_text = String::new();
    for (k, v) in best {
        env_text.push_str(&format!("export {}={:.4}\n", k, v));
    }
    std::fs::write("sim_output/best_knobs.env", env_text)?;
    Ok(())
}

struct Args {
    iters: u32,  // 0 = 무한
    ticks: u32,
    scenario: String,
    history: PathBuf,
    seed: Option<u64>,
}

fn parse_args() -> Args {
    let mut a = Args {
        iters: 0,
        ticks: 3000,
        scenario: "car_sim/scenarios/gangnam.json".into(),
        history: PathBuf::from("car_sim/tools/auto_improve_history.jsonl"),
        seed: None,
    };
    let mut it = env::args().skip(1);
    while let Some(k) = it.next() {
        match k.as_str() {
            "--iters" => a.iters = it.next().and_then(|s| s.parse().ok()).unwrap_or(a.iters),
            "--forever" => a.iters = 0,
            "--ticks" => a.ticks = it.next().and_then(|s| s.parse().ok()).unwrap_or(a.ticks),
            "--scenario" => a.scenario = it.next().unwrap_or(a.scenario.clone()),
            "--seed" => a.seed = it.next().and_then(|s| s.parse().ok()),
            "--history" => a.history = it.next().map(PathBuf::from).unwrap_or(a.history.clone()),
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown arg: {}", other);
                print_help();
                std::process::exit(2);
            }
        }
    }
    a
}

fn print_help() {
    println!(
        "auto_improve — LaneCenterModel knob 자율 튜너\n\
         \n\
         옵션:\n  \
           --iters N      고정 반복 수 (기본 0 = 무한)\n  \
           --forever      무한 모드 (Ctrl+C 로 종료)\n  \
           --ticks N      sim 1회당 tick (기본 3000 = 100초 sim time)\n  \
           --scenario P   시나리오 파일 (기본 car_sim/scenarios/gangnam.json)\n  \
           --seed N       RNG seed (재현용)\n  \
           --history P    이력 JSONL 경로\n"
    );
}

fn main() -> Result<()> {
    let args = parse_args();
    let seed = args.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x1234_5678)
    });
    let mut rng = Lcg::new(seed);

    // 초기 knob = 기본값
    let mut current: HashMap<&'static str, f32> =
        KNOBS.iter().map(|(k, d, ..)| (*k, *d)).collect();

    println!(
        "🚕 auto_improve — {} · tick {}/run · scenario {}",
        if args.iters == 0 {
            "무한 (Ctrl+C)".to_string()
        } else {
            format!("{}회", args.iters)
        },
        args.ticks,
        args.scenario
    );
    println!("   초기 knob: {:?}", current);

    println!("▶️  베이스라인 측정…");
    let baseline = run_sim(&current, args.ticks, &args.scenario)?;
    let mut best_score = baseline.score;
    let mut best_knobs = current.clone();
    let mut total_wall = baseline.wall_s;
    println!(
        "   [wall {:.1}s · sim {:.1}s · dist {:.1}m · trips {}] score={:+.1}  counts={:?}",
        baseline.wall_s, baseline.sim_time_s, baseline.distance_m, baseline.trips,
        baseline.score, baseline.counts
    );

    // 베이스라인 이력
    write_history(
        &args.history,
        &HistoryRecord {
            iter: 0,
            started_at: now_iso(),
            knobs: &current,
            score: Some(baseline.score),
            accepted: true,
            failed: baseline.failed,
            delta: None,
            wall_s: baseline.wall_s,
            sim_time_s: baseline.sim_time_s,
            distance_m: baseline.distance_m,
            trips: baseline.trips,
            counts: &baseline.counts,
        },
    )?;
    save_best(&best_knobs)?;

    // Ctrl+C 감지 — 정적 AtomicBool 을 signal handler 가 set.
    install_ctrlc_handler();
    use std::sync::atomic::Ordering;

    // ── 진행 추이 윈도우 ─────────────────────────
    // 최근 N run 의 incident 카운트를 평균 내서 "점점 줄어드는지" 눈으로 보이게.
    use std::collections::VecDeque;
    const WINDOW: usize = 100;
    let mut w_excursion: VecDeque<u32> = VecDeque::with_capacity(WINDOW);
    let mut w_ped: VecDeque<u32> = VecDeque::with_capacity(WINDOW);
    let mut w_red: VecDeque<u32> = VecDeque::with_capacity(WINDOW);
    let mut w_harsh: VecDeque<u32> = VecDeque::with_capacity(WINDOW);
    let push_win = |w: &mut VecDeque<u32>, v: u32| {
        w.push_back(v);
        while w.len() > WINDOW {
            w.pop_front();
        }
    };
    let avg = |w: &VecDeque<u32>| -> f32 {
        if w.is_empty() {
            0.0
        } else {
            w.iter().sum::<u32>() as f32 / w.len() as f32
        }
    };
    push_win(&mut w_excursion, *baseline.counts.get("lane_excursion").unwrap_or(&0));
    push_win(&mut w_ped, *baseline.counts.get("pedestrian_near_miss").unwrap_or(&0));
    push_win(&mut w_red, *baseline.counts.get("ran_red_light").unwrap_or(&0));
    push_win(&mut w_harsh, *baseline.counts.get("harsh_steering").unwrap_or(&0));

    // ── 가속 학습 장치 ───────────────────────────
    // Simulated Annealing: worse 도 확률적으로 받아들여 plateau 탈출.
    // stale-counter 가 오래되면 랜덤 재시작 — 다른 분지로 점프.
    let mut stale: u32 = 0;
    let stale_threshold: u32 = 300;

    let mut i: u32 = 0;
    let infinite = args.iters == 0;
    loop {
        i += 1;
        if !infinite && i > args.iters {
            break;
        }
        if CTRL_C.load(Ordering::SeqCst) {
            println!("\n⚠️  Ctrl+C — 종료");
            break;
        }

        // SA temperature: 초반 높게, 시간 지나며 감쇠.
        let temperature = {
            let base = 40.0_f32;
            let decay = (i as f32 / 3000.0).min(1.0); // 0~1
            base * (1.0 - decay) + 3.0 // 40 → 3 로 수렴
        };

        // stale 오래되면 랜덤 재시작 (best 에서 크게 벗어난 지점으로 점프)
        if stale > stale_threshold {
            println!("\n🌀 stale {} iter 초과 → 무작위 재시작 (plateau 탈출)", stale);
            for (k, _d, lo, hi, _s) in KNOBS {
                let v = lo + rng.next_f32() * (hi - lo);
                current.insert(*k, v);
            }
            stale = 0;
        }

        // 다 knob 동시 perturb 할지 결정 — 30% 확률로 2개 perturb (multi-knob)
        let multi = rng.next_f32() < 0.30;
        let n_perturb: u32 = if multi { 2 } else { 1 };

        let mut trial = current.clone();
        let mut deltas: Vec<(String, f32, f32)> = Vec::new();
        for _ in 0..n_perturb {
            let (knob_key, default_val, lo, hi, step) = *rng.choose_knob();
            let old = *trial.get(knob_key).unwrap_or(&default_val);
            let direction: f32 = if rng.next_f32() < 0.5 { -1.0 } else { 1.0 };
            let magnitude = 1.0 + rng.next_f32() * 0.8; // 1.0 ~ 1.8
            let delta = direction * default_val * step * magnitude;
            let new_val = (old + delta).clamp(lo, hi);
            if (new_val - old).abs() < 1e-4 {
                continue;
            }
            trial.insert(knob_key, new_val);
            deltas.push((knob_key.to_string(), old, new_val));
        }
        if deltas.is_empty() {
            continue;
        }
        // 기록 호환 위해 첫 delta 를 대표로 history 에 남김
        let (knob_key_str, old, new_val) = deltas[0].clone();
        let knob_key: &'static str = KNOBS
            .iter()
            .find(|(k, ..)| *k == knob_key_str.as_str())
            .map(|(k, ..)| *k)
            .unwrap_or("?");

        let label = if infinite {
            format!("{}/∞", i)
        } else {
            format!("{}/{}", i, args.iters)
        };
        let perturb_desc = if deltas.len() == 1 {
            format!("{}: {:.3} → {:.3}", knob_key, old, new_val)
        } else {
            deltas
                .iter()
                .map(|(k, o, n)| format!("{} {:.3}→{:.3}", k, o, n))
                .collect::<Vec<_>>()
                .join(" | ")
        };
        println!("\n🧪 iter {}: {}", label, perturb_desc);

        let res = run_sim(&trial, args.ticks, &args.scenario)?;
        total_wall += res.wall_s;

        if res.failed {
            println!("   실패 — 건너뜀 (wall {:.1}s)", res.wall_s);
            write_history(
                &args.history,
                &HistoryRecord {
                    iter: i,
                    started_at: now_iso(),
                    knobs: &trial,
                    score: None,
                    accepted: false,
                    failed: true,
                    delta: Some((knob_key.to_string(), old, new_val)),
                    wall_s: res.wall_s,
                    sim_time_s: 0.0,
                    distance_m: 0.0,
                    trips: 0,
                    counts: &res.counts,
                },
            )?;
            continue;
        }

        // 윈도우에 이번 run 결과 누적 (성공/실패 무관 — 실제 주행 품질 추이)
        push_win(&mut w_excursion, *res.counts.get("lane_excursion").unwrap_or(&0));
        push_win(&mut w_ped, *res.counts.get("pedestrian_near_miss").unwrap_or(&0));
        push_win(&mut w_red, *res.counts.get("ran_red_light").unwrap_or(&0));
        push_win(&mut w_harsh, *res.counts.get("harsh_steering").unwrap_or(&0));

        // ── SA 수락 로직 ──────────────────────────
        // 더 좋으면 무조건 받고, 더 나쁘면 확률적으로 (temperature 따라) 받아들임.
        // 이게 hill-climb 가 local optimum 에 갇히는 걸 풀어주는 핵심.
        let diff = res.score - best_score;
        let accepted_better = diff > 0.0;
        let accepted_worse = if !accepted_better {
            let prob = (diff / temperature).exp();
            rng.next_f32() < prob.min(0.4) // worse 수락 상한 40%
        } else {
            false
        };

        let tag = if accepted_better {
            "✅ BEST"
        } else if accepted_worse {
            "🔀 sa-move"
        } else {
            "❌ revert"
        };
        println!(
            "   [wall {:.1}s · sim {:.1}s · dist {:.1}m · trips {}] score={:+.1} (best={:+.1})  \
             counts={:?}  {}  T={:.1}  stale={}  ⌚ {:.1}분",
            res.wall_s,
            res.sim_time_s,
            res.distance_m,
            res.trips,
            res.score,
            best_score,
            res.counts,
            tag,
            temperature,
            stale,
            total_wall / 60.0
        );

        write_history(
            &args.history,
            &HistoryRecord {
                iter: i,
                started_at: now_iso(),
                knobs: &trial,
                score: Some(res.score),
                accepted: accepted_better,
                failed: false,
                delta: Some((knob_key_str, old, new_val)),
                wall_s: res.wall_s,
                sim_time_s: res.sim_time_s,
                distance_m: res.distance_m,
                trips: res.trips,
                counts: &res.counts,
            },
        )?;

        if accepted_better {
            current = trial.clone();
            best_score = res.score;
            best_knobs = current.clone();
            save_best(&best_knobs)?;
            stale = 0;
        } else if accepted_worse {
            // SA move — current 위치만 옮기고 best 는 그대로
            current = trial;
            stale += 1;
        } else {
            stale += 1;
        }

        // 주기 저장 (crash 대비)
        if i % 20 == 0 {
            save_best(&best_knobs)?;
        }

        // 100 iter 마다 최근 윈도우 평균 = "사고가 점점 줄고 있는지" 직관적으로 보이게.
        if i % 100 == 0 {
            println!(
                "📊 iter {} · 최근 {} run 평균 사고 — 이탈 {:.1} / 보행자 {:.2} / 적신호 {:.2} / 거친조향 {:.2} · best {:+.1}",
                i,
                w_excursion.len(),
                avg(&w_excursion),
                avg(&w_ped),
                avg(&w_red),
                avg(&w_harsh),
                best_score
            );
        }
    }

    println!("\n{}", "=".repeat(60));
    println!(
        "🏁 종료 — iters {} · wall {:.1}분 · best score {:+.1}",
        i,
        total_wall / 60.0,
        best_score
    );
    println!("   best knobs:");
    for (k, v) in &best_knobs {
        println!("     {}={:.3}", k, v);
    }
    save_best(&best_knobs)?;
    println!("   저장: sim_output/best_knobs.json + best_knobs.env");
    Ok(())
}

// ── Ctrl+C 처리 ───────────────────────────────────
// 신호 핸들러가 set 할 정적 플래그. async-signal-safe 한 것만 써야 해서 AtomicBool 이 적합.
use std::sync::atomic::AtomicBool;
static CTRL_C: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
fn install_ctrlc_handler() {
    extern "C" fn on_sigint(_: i32) {
        CTRL_C.store(true, std::sync::atomic::Ordering::SeqCst);
    }
    extern "C" {
        fn signal(signum: i32, handler: usize) -> usize;
    }
    unsafe {
        signal(2 /* SIGINT */, on_sigint as *const () as usize);
    }
}

#[cfg(not(unix))]
fn install_ctrlc_handler() {
    // Windows: 이 바이너리는 주로 macOS/Linux 에서 돌리므로 생략.
}
