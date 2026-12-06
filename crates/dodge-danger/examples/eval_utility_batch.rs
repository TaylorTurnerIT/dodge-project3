//! Parallel candidate evaluator for Tier 2 utility-cost GA and DeepSets scalar ES.
//! Usage: eval_utility_batch BASE_MODEL.json CANDIDATES.json GAMES.json MAX_FRAMES THREADS [--mode utility|deepsets]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use dodge_core::{Action, NativeConfig, NativeGame};
use dodge_danger::hnnplan::{self, PhysicsModel, UtilityCost};
use dodge_danger::{observe, start_game};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Utility,
    Deepsets,
}

#[derive(Deserialize)]
struct DeepSetsScalars {
    hit_base: f64,
    hit_frame_slope: f64,
    value_w: f64,
    min_clear_w: f64,
    min_clear_scale: f64,
    spawn_w: f64,
    neutral_bias: f64,
    switch_penalty: f64,
    #[serde(default)]
    tap_weights: Option<Vec<f64>>,
}

#[derive(Clone, Serialize)]
struct GameOutcome {
    difficulty: u8,
    seed: u32,
    alive_frames: u32,
    capped: bool,
}

#[derive(Serialize)]
struct CandidateSummary {
    index: usize,
    mean_frames: f64,
    min_frames: u32,
    capped: usize,
    games: usize,
    per_game: Vec<GameOutcome>,
}

fn run_one_game(
    model: &PhysicsModel,
    difficulty: u8,
    seed: u32,
    max_frames: u32,
) -> Result<GameOutcome, String> {
    let mut game = NativeGame::new(NativeConfig {
        seed,
        difficulty,
        patterns_enabled: true,
        powerups_enabled: false,
        ..NativeConfig::new(seed)
    });
    start_game(&mut game)?;
    observe::reset();
    let mut rect_memory = hnnplan::RectSnapshot::new();
    let mut previous = Action::Neutral;
    for _ in 0..max_frames {
        observe::feed(&game);
        hnnplan::set_history(rect_memory.clone());
        let (action, _) = hnnplan::choose_fast_with_prev(model, &game, 36, Some(previous));
        rect_memory = hnnplan::rect_snapshot(&game);
        previous = action;
        let res = game
            .advance_frame_headless(action.mask())
            .map_err(|e| format!("D{difficulty} seed {seed}: {e}"))?;
        if res.dead {
            break;
        }
    }
    let alive_frames = game.survival_frames();
    let capped = !game.lifecycle().dead && alive_frames >= max_frames;
    Ok(GameOutcome {
        difficulty,
        seed,
        alive_frames,
        capped,
    })
}

fn build_models(
    base: &PhysicsModel,
    raw_candidates: Vec<serde_json::Value>,
    mode: Mode,
) -> Result<Vec<PhysicsModel>, String> {
    let mut models = Vec::with_capacity(raw_candidates.len());
    for (idx, val) in raw_candidates.into_iter().enumerate() {
        let mut m = base.clone();
        match mode {
            Mode::Utility => {
                let util: UtilityCost = serde_json::from_value(val)
                    .map_err(|e| format!("candidate {idx} UtilityCost: {e}"))?;
                m.utility_cost = Some(util);
                m.value_net = None;
            }
            Mode::Deepsets => {
                let sc: DeepSetsScalars = serde_json::from_value(val)
                    .map_err(|e| format!("candidate {idx} DeepSetsScalars: {e}"))?;
                let vnet = m
                    .value_net
                    .as_mut()
                    .ok_or("BASE_MODEL has no value_net for --mode deepsets")?;
                vnet.hit_base = sc.hit_base;
                vnet.hit_frame_slope = sc.hit_frame_slope;
                vnet.value_w = sc.value_w;
                vnet.min_clear_w = sc.min_clear_w;
                vnet.min_clear_scale = sc.min_clear_scale;
                vnet.spawn_w = sc.spawn_w;
                vnet.neutral_bias = sc.neutral_bias;
                vnet.switch_penalty = sc.switch_penalty;
                if let Some(tw) = sc.tap_weights {
                    vnet.tap_weights = tw;
                }
            }
        }
        models.push(m);
    }
    Ok(models)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        return Err(
            "usage: eval_utility_batch BASE_MODEL.json CANDIDATES.json GAMES.json MAX_FRAMES THREADS [--mode utility|deepsets]"
                .into(),
        );
    }
    let base_text = std::fs::read_to_string(&args[1]).map_err(|e| e.to_string())?;
    let base = PhysicsModel::from_json(&base_text)?;
    let cand_text = std::fs::read_to_string(&args[2]).map_err(|e| e.to_string())?;
    let raw_cands: Vec<serde_json::Value> =
        serde_json::from_str(&cand_text).map_err(|e| format!("candidates json: {e}"))?;
    let games_text = std::fs::read_to_string(&args[3]).map_err(|e| e.to_string())?;
    let games: Vec<(u8, u32)> =
        serde_json::from_str(&games_text).map_err(|e| format!("games json: {e}"))?;
    let max_frames: u32 = args[4].parse().map_err(|_| "MAX_FRAMES")?;
    let threads: usize = args[5].parse().map_err(|_| "THREADS")?;
    let mode = match args.get(6).map(String::as_str) {
        None => Mode::Utility,
        Some("--mode") => match args.get(7).map(String::as_str) {
            Some("utility") => Mode::Utility,
            Some("deepsets") => Mode::Deepsets,
            _ => return Err("expected --mode utility|deepsets".into()),
        },
        _ => return Err("unexpected extra argument".into()),
    };

    let models = build_models(&base, raw_cands, mode)?;
    let n_cand = models.len();
    let n_games = games.len();
    let total_jobs = n_cand * n_games;
    let next_job = AtomicUsize::new(0);
    let total_frames = AtomicU64::new(0);
    let outcomes: Vec<Mutex<Option<GameOutcome>>> =
        (0..total_jobs).map(|_| Mutex::new(None)).collect();
    let error_slot: Mutex<Option<String>> = Mutex::new(None);

    let t0 = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                loop {
                    let job = next_job.fetch_add(1, Ordering::Relaxed);
                    if job >= total_jobs {
                        return;
                    }
                    let ci = job / n_games;
                    let gi = job % n_games;
                    let (difficulty, seed) = games[gi];
                    match run_one_game(&models[ci], difficulty, seed, max_frames) {
                        Ok(res) => {
                            total_frames.fetch_add(u64::from(res.alive_frames), Ordering::Relaxed);
                            if let Ok(mut slot) = outcomes[job].lock() {
                                *slot = Some(res);
                            }
                        }
                        Err(err) => {
                            if let Ok(mut slot) = error_slot.lock() {
                                slot.get_or_insert(err);
                            }
                            return;
                        }
                    }
                }
            });
        }
    });
    if let Ok(mut err) = error_slot.lock()
        && let Some(msg) = err.take()
    {
        return Err(msg);
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let frames_sum = total_frames.load(Ordering::Relaxed);
    let mut candidates = Vec::with_capacity(n_cand);
    for ci in 0..n_cand {
        let mut per_game = Vec::with_capacity(n_games);
        for gi in 0..n_games {
            let job = ci * n_games + gi;
            if let Ok(mut slot) = outcomes[job].lock()
                && let Some(item) = slot.take()
            {
                per_game.push(item);
            }
        }
        let mean_frames = if per_game.is_empty() {
            0.0
        } else {
            per_game
                .iter()
                .map(|g| f64::from(g.alive_frames))
                .sum::<f64>()
                / per_game.len() as f64
        };
        let min_frames = per_game.iter().map(|g| g.alive_frames).min().unwrap_or(0);
        let capped = per_game.iter().filter(|g| g.capped).count();
        candidates.push(CandidateSummary {
            index: ci,
            mean_frames,
            min_frames,
            capped,
            games: per_game.len(),
            per_game,
        });
    }

    let report = serde_json::json!({
        "elapsed_sec": elapsed,
        "total_frames": frames_sum,
        "agg_fps": if elapsed > 0.0 { frames_sum as f64 / elapsed } else { 0.0 },
        "candidates": candidates,
    });
    println!(
        "{}",
        serde_json::to_string(&report).map_err(|e| e.to_string())?
    );
    Ok(())
}
