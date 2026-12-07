//! World-model 36-frame error attribution, full-game fidelity, and 2x2 survival ablation.
//!
//! Subcommands:
//!   fidelity-full  Full-game uncapped first-hit fidelity + killer-origin breakdown + 36f position drift
//!   shapley        Exact 10-factor Shapley attribution across simulated modules and unsimulated sources
//!   survival-2x2   Unconfounded 2x2 uncapped survival ablation (Exact vs Learned x Foresight vs No Foresight)

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use dodge_core::{Action, DeathCause, EnemySerial, NativeConfig, NativeGame, PicoFixed};
use dodge_danger::{
    choose_exact_ablation, difficulty_saturation_fixed, hnnplan, observe, start_game,
};
use serde_json::{Value, json};

const HORIZON: u32 = 36;
const NUM_SEQS: usize = 29;
const NUM_FACTORS: usize = hnnplan::OracleMask::NUM_FACTORS;

fn parse_seeds(args: &[String]) -> Result<Vec<u32>, String> {
    if let Some(list) = get_arg(args, "--seeds-list") {
        let mut out = Vec::new();
        for tok in list.split(',') {
            let trimmed = tok.trim();
            if !trimmed.is_empty() {
                out.push(
                    trimmed
                        .parse::<u32>()
                        .map_err(|_| format!("invalid seed: {trimmed}"))?,
                );
            }
        }
        if out.is_empty() {
            return Err("--seeds-list must not be empty".into());
        }
        return Ok(out);
    }
    let first: u32 = get_arg(args, "--first-seed")
        .ok_or("missing --first-seed or --seeds-list")?
        .parse()
        .map_err(|_| "invalid --first-seed")?;
    let count: u32 = get_arg(args, "--seeds")
        .ok_or("missing --seeds")?
        .parse()
        .map_err(|_| "invalid --seeds")?;
    Ok((0..count).map(|i| first + i).collect())
}

fn get_arg<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].as_str())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_u32_arg(args: &[String], flag: &str, default: u32) -> Result<u32, String> {
    match get_arg(args, flag) {
        Some(v) => v.parse().map_err(|_| format!("invalid {flag}: {v}")),
        None => Ok(default),
    }
}

fn parse_usize_arg(args: &[String], flag: &str, default: usize) -> Result<usize, String> {
    match get_arg(args, flag) {
        Some(v) => v.parse().map_err(|_| format!("invalid {flag}: {v}")),
        None => Ok(default),
    }
}

/// Deterministic 29 action sequences matching `crates/dodge-danger/examples/fidelity.rs`.
fn build_sequences(seed: u32, frame: u32, difficulty: u8) -> [[usize; 36]; NUM_SEQS] {
    let mut rng = u64::from(seed) ^ (u64::from(frame) << 32) ^ u64::from(difficulty);
    let mut seqs = [[0usize; 36]; NUM_SEQS];
    for (seq, slot) in seqs.iter_mut().enumerate() {
        for cell in slot.iter_mut() {
            *cell = if seq < 9 {
                seq
            } else {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng % 9) as usize
            };
        }
    }
    seqs
}

fn quantile(sorted: &[f64], q: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let idx = ((sorted.len() - 1) as f64 * q).clamp(0.0, (sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    Some(sorted[lo] * (1.0 - frac) + sorted[hi] * frac)
}

fn quantile_u32(sorted: &[u32], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q).clamp(0.0, (sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    f64::from(sorted[lo]) * (1.0 - frac) + f64::from(sorted[hi]) * frac
}

fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

fn classify_origin(trace: &hnnplan::ExactActionTrace) -> (&'static str, &'static str) {
    let cause_str = trace
        .exact_death_cause
        .map_or("unknown", DeathCause::as_str);
    let origin = if cause_str.contains("rect") {
        if trace.exact_hit_after_pattern_change {
            "pattern_changed_in_window"
        } else {
            "pattern_present_at_decision"
        }
    } else if trace.exact_killer_born_in_window {
        if cause_str == "kamikaze_explosion" {
            "blast_born_in_window"
        } else {
            "enemy_spawned_in_window"
        }
    } else {
        "body_present_at_decision"
    };
    (origin, cause_str)
}

#[inline]
fn hit_error_flags(actual: Option<u32>, predicted: Option<u32>) -> (bool, bool, bool, bool) {
    match (actual, predicted) {
        (None, None) => (false, false, false, false),
        (Some(_), None) => (true, true, false, false), // any, miss, fa, timing_gt1
        (None, Some(_)) => (true, false, true, false),
        (Some(a), Some(p)) => {
            let gt1 = a.abs_diff(p) > 1;
            (gt1, false, false, gt1)
        }
    }
}

// ============================================================================
// Subcommand 1: fidelity-full
// ============================================================================

const FID_HORIZONS: [u32; 5] = [4, 8, 12, 24, 36];
const SITUATION_NAMES: [&str; 5] = [
    "all",
    "near wall",
    "near rectangle",
    "enemy contact",
    "kamikaze near",
];
const PHASE_NAMES: [&str; 5] = [
    "0..=100",
    "101..=2000",
    "2001..=12000",
    "12001..=35000",
    "35001+",
];

fn phase_bin(frame: u32) -> usize {
    if frame <= 100 {
        0
    } else if frame <= 2_000 {
        1
    } else if frame <= 12_000 {
        2
    } else if frame <= 35_000 {
        3
    } else {
        4
    }
}

#[derive(Clone, Default)]
struct HorizonAcc {
    cases: u64,
    engine_hits: u64,
    model_hits: u64,
    tp: u64,
    abs_err_sum: u64,
    exact_frame: u64,
    within_1: u64,
    timing_gt1: u64,
}

impl HorizonAcc {
    fn record(&mut self, actual: Option<u32>, predicted: Option<u32>, h: u32) {
        self.cases += 1;
        let a_in = actual.filter(|&f| f <= h);
        let p_in = predicted.filter(|&f| f <= h);
        if a_in.is_some() {
            self.engine_hits += 1;
        }
        if p_in.is_some() {
            self.model_hits += 1;
        }
        if let (Some(a), Some(p)) = (a_in, p_in) {
            self.tp += 1;
            let diff = a.abs_diff(p);
            self.abs_err_sum += u64::from(diff);
            if diff == 0 {
                self.exact_frame += 1;
            }
            if diff <= 1 {
                self.within_1 += 1;
            } else {
                self.timing_gt1 += 1;
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        self.cases += other.cases;
        self.engine_hits += other.engine_hits;
        self.model_hits += other.model_hits;
        self.tp += other.tp;
        self.abs_err_sum += other.abs_err_sum;
        self.exact_frame += other.exact_frame;
        self.within_1 += other.within_1;
        self.timing_gt1 += other.timing_gt1;
    }

    fn to_json(&self, situation: &str, horizon: u32) -> Value {
        let misses = self.engine_hits.saturating_sub(self.tp);
        let false_alarms = self.model_hits.saturating_sub(self.tp);
        let total_errors = misses + false_alarms + self.timing_gt1;
        let precision = (self.model_hits > 0).then(|| self.tp as f64 / self.model_hits as f64);
        let recall = (self.engine_hits > 0).then(|| self.tp as f64 / self.engine_hits as f64);
        let mae = (self.tp > 0).then(|| self.abs_err_sum as f64 / self.tp as f64);
        json!({
            "situation": situation,
            "horizon": horizon,
            "cases": self.cases,
            "engine_hits": self.engine_hits,
            "model_hits": self.model_hits,
            "tp": self.tp,
            "misses": misses,
            "false_alarms": false_alarms,
            "timing_gt1": self.timing_gt1,
            "total_errors": total_errors,
            "error_rate": if self.cases > 0 { round6(total_errors as f64 / self.cases as f64) } else { 0.0 },
            "precision": precision.map(round6),
            "recall": recall.map(round6),
            "first_hit_mae": mae.map(round6),
            "exact_frame_rate_given_tp": if self.tp > 0 { Some(round6(self.exact_frame as f64 / self.tp as f64)) } else { None },
            "within_1_rate_given_tp": if self.tp > 0 { Some(round6(self.within_1 as f64 / self.tp as f64)) } else { None },
        })
    }
}

#[derive(Clone, Default)]
struct FidelityGameAcc {
    states: u64,
    cases: u64,
    survival_frames: u32,
    dead: bool,
    full_grid: [[HorizonAcc; 5]; 5],  // [situation][horizon_idx]
    early_grid: [[HorizonAcc; 5]; 5], // frame <= 100
    phase_grid: [[HorizonAcc; 5]; 5], // [phase_bin][horizon_idx]
    // origin -> [engine_hits, missed, exact_frame, off_by_gt1]
    origin_counts: BTreeMap<String, [u64; 4]>,
    origin_cause_counts: BTreeMap<String, [u64; 4]>,
    false_alarm_stable: u64,
    false_alarm_pattern_changed: u64,
    // Unbiased no-stop 36f position drift (subsampled)
    pos_body_errors: Vec<f64>,
    pos_player_errors: Vec<f64>,
    pos_tracked_total: u64,
    pos_tracked_matched: u64,
}

impl FidelityGameAcc {
    fn merge(&mut self, other: Self) {
        self.states += other.states;
        self.cases += other.cases;
        for s in 0..5 {
            for h in 0..5 {
                self.full_grid[s][h].merge(&other.full_grid[s][h]);
                self.early_grid[s][h].merge(&other.early_grid[s][h]);
                self.phase_grid[s][h].merge(&other.phase_grid[s][h]);
            }
        }
        for (k, v) in other.origin_counts {
            let entry = self.origin_counts.entry(k).or_default();
            for i in 0..4 {
                entry[i] += v[i];
            }
        }
        for (k, v) in other.origin_cause_counts {
            let entry = self.origin_cause_counts.entry(k).or_default();
            for i in 0..4 {
                entry[i] += v[i];
            }
        }
        self.false_alarm_stable += other.false_alarm_stable;
        self.false_alarm_pattern_changed += other.false_alarm_pattern_changed;
        self.pos_body_errors.extend(other.pos_body_errors);
        self.pos_player_errors.extend(other.pos_player_errors);
        self.pos_tracked_total += other.pos_tracked_total;
        self.pos_tracked_matched += other.pos_tracked_matched;
    }
}

fn run_fidelity_full(args: &[String]) -> Result<(), String> {
    let model_path = get_arg(args, "--model").ok_or("missing --model")?;
    let out_path = PathBuf::from(get_arg(args, "--out").ok_or("missing --out")?);
    let seeds = parse_seeds(args)?;
    let stride = parse_u32_arg(args, "--stride", 25)?;
    let pos_stride = parse_u32_arg(args, "--pos-stride", 1000)?;
    let max_frames = parse_u32_arg(args, "--max-frames", 0)?;
    let threads = parse_usize_arg(args, "--threads", 12)?;

    let model = hnnplan::PhysicsModel::from_json(
        &std::fs::read_to_string(model_path).map_err(|e| e.to_string())?,
    )?;

    let mut jobs = Vec::with_capacity(seeds.len() * 3);
    for &seed in &seeds {
        for diff in 1..=3_u8 {
            jobs.push((diff, seed));
        }
    }

    let t0 = Instant::now();
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<(u8, u32, FidelityGameAcc)>> =
        Mutex::new(Vec::with_capacity(jobs.len()));
    let failure: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                let model = &model;
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(difficulty, seed)) = jobs.get(idx) else {
                        return;
                    };
                    match eval_fidelity_game(
                        model, difficulty, seed, stride, pos_stride, max_frames,
                    ) {
                        Ok(acc) => {
                            if let Ok(mut guard) = results.lock() {
                                guard.push((difficulty, seed, acc));
                            }
                        }
                        Err(err) => {
                            if let Ok(mut slot) = failure.lock() {
                                slot.get_or_insert(err);
                            }
                            return;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = failure.into_inner().map_err(|_| "poisoned")? {
        return Err(err);
    }

    let mut per_game = results.into_inner().map_err(|_| "poisoned")?;
    per_game.sort_unstable_by_key(|(d, s, _)| (*d, *s));

    let mut total = FidelityGameAcc::default();
    let mut game_rows = Vec::with_capacity(per_game.len());
    for (diff, seed, acc) in per_game {
        game_rows.push(json!({
            "difficulty": diff,
            "seed": seed,
            "survival_frames": acc.survival_frames,
            "dead": acc.dead,
            "states": acc.states,
            "cases": acc.cases,
        }));
        total.merge(acc);
    }

    let mut summary = Vec::new();
    let mut early_summary = Vec::new();
    for s in 0..5 {
        for (hi, &h) in FID_HORIZONS.iter().enumerate() {
            summary.push(total.full_grid[s][hi].to_json(SITUATION_NAMES[s], h));
            early_summary.push(total.early_grid[s][hi].to_json(SITUATION_NAMES[s], h));
        }
    }
    let mut phase_summary = Vec::new();
    for p in 0..5 {
        for (hi, &h) in FID_HORIZONS.iter().enumerate() {
            if h == 24 || h == 36 {
                phase_summary.push(total.phase_grid[p][hi].to_json(PHASE_NAMES[p], h));
            }
        }
    }

    let total_misses: u64 = total.origin_counts.values().map(|v| v[1]).sum();
    let total_fa = total.false_alarm_stable + total.false_alarm_pattern_changed;
    let total_gt1: u64 = total.origin_counts.values().map(|v| v[3]).sum();
    let total_36f_errors = total_misses + total_fa + total_gt1;

    let origin_table: Vec<Value> = total
        .origin_counts
        .iter()
        .map(|(origin, row)| {
            let [hits, missed, exact, gt1] = *row;
            json!({
                "origin": origin,
                "engine_hits": hits,
                "missed": missed,
                "exact_frame": exact,
                "off_by_gt1": gt1,
                "miss_rate": if hits > 0 { round6(missed as f64 / hits as f64) } else { 0.0 },
                "share_of_misses": if total_misses > 0 { round6(missed as f64 / total_misses as f64) } else { 0.0 },
                "share_of_all_errors": if total_36f_errors > 0 { round6((missed + gt1) as f64 / total_36f_errors as f64) } else { 0.0 },
            })
        })
        .collect();

    let origin_cause_table: Vec<Value> = total
        .origin_cause_counts
        .iter()
        .map(|(key, row)| {
            let [hits, missed, exact, gt1] = *row;
            json!({
                "origin_cause": key,
                "engine_hits": hits,
                "missed": missed,
                "exact_frame": exact,
                "off_by_gt1": gt1,
                "miss_rate": if hits > 0 { round6(missed as f64 / hits as f64) } else { 0.0 },
            })
        })
        .collect();

    total.pos_body_errors.sort_by(f64::total_cmp);
    total.pos_player_errors.sort_by(f64::total_cmp);
    let body_mean = if total.pos_body_errors.is_empty() {
        None
    } else {
        Some(round6(
            total.pos_body_errors.iter().sum::<f64>() / total.pos_body_errors.len() as f64,
        ))
    };
    let player_mean = if total.pos_player_errors.is_empty() {
        None
    } else {
        Some(round6(
            total.pos_player_errors.iter().sum::<f64>() / total.pos_player_errors.len() as f64,
        ))
    };

    let elapsed = t0.elapsed().as_secs_f64();
    let payload = json!({
        "probe": "fidelity_full",
        "model": model_path,
        "seeds": seeds,
        "games": game_rows.len(),
        "stride": stride,
        "pos_stride": pos_stride,
        "max_frames": max_frames,
        "horizon": HORIZON,
        "sequences_per_state": NUM_SEQS,
        "states": total.states,
        "cases": total.cases,
        "elapsed_sec": round6(elapsed),
        "summary": summary,
        "early_0_100_summary": early_summary,
        "phase_summary": phase_summary,
        "error_36f": {
            "total_errors": total_36f_errors,
            "error_rate": if total.cases > 0 { round6(total_36f_errors as f64 / total.cases as f64) } else { 0.0 },
            "misses": total_misses,
            "false_alarms": total_fa,
            "false_alarm_stable": total.false_alarm_stable,
            "false_alarm_pattern_changed": total.false_alarm_pattern_changed,
            "timing_gt1": total_gt1,
            "origin_breakdown": origin_table,
            "origin_cause_breakdown": origin_cause_table,
        },
        "nostop_36f_position_error": {
            "tracked_bodies_alive_in_engine": total.pos_tracked_total,
            "tracked_bodies_matched_in_model": total.pos_tracked_matched,
            "match_rate": if total.pos_tracked_total > 0 {
                round6(total.pos_tracked_matched as f64 / total.pos_tracked_total as f64)
            } else { 0.0 },
            "body_mean_px": body_mean,
            "body_median_px": quantile(&total.pos_body_errors, 0.5).map(round6),
            "body_p95_px": quantile(&total.pos_body_errors, 0.95).map(round6),
            "player_samples": total.pos_player_errors.len(),
            "player_mean_px": player_mean,
            "player_median_px": quantile(&total.pos_player_errors, 0.5).map(round6),
            "player_p95_px": quantile(&total.pos_player_errors, 0.95).map(round6),
        },
        "per_game": game_rows,
    });

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(
        &out_path,
        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| e.to_string())?;

    // Print concise summary to stdout.
    let h24 = total.full_grid[0][3].to_json("all", 24);
    let h36 = total.full_grid[0][4].to_json("all", 36);
    let e36 = total.early_grid[0][4].to_json("all", 36);
    eprintln!(
        "[fidelity-full] {} games, {} states, {} cases in {:.1}s -> {}",
        game_rows.len(),
        total.states,
        total.cases,
        elapsed,
        out_path.display()
    );
    eprintln!(
        "  Full 24f: P={:.4} R={:.4} MAE={:.4} | Full 36f: P={:.4} R={:.4} MAE={:.4} err_rate={:.5}",
        h24["precision"].as_f64().unwrap_or(0.0),
        h24["recall"].as_f64().unwrap_or(0.0),
        h24["first_hit_mae"].as_f64().unwrap_or(0.0),
        h36["precision"].as_f64().unwrap_or(0.0),
        h36["recall"].as_f64().unwrap_or(0.0),
        h36["first_hit_mae"].as_f64().unwrap_or(0.0),
        h36["error_rate"].as_f64().unwrap_or(0.0),
    );
    eprintln!(
        "  Early 0..=100 36f: cases={} P={:.4} R={:.4} MAE={:.4}",
        e36["cases"].as_u64().unwrap_or(0),
        e36["precision"].as_f64().unwrap_or(0.0),
        e36["recall"].as_f64().unwrap_or(0.0),
        e36["first_hit_mae"].as_f64().unwrap_or(0.0),
    );
    Ok(())
}

fn eval_fidelity_game(
    model: &hnnplan::PhysicsModel,
    difficulty: u8,
    seed: u32,
    stride: u32,
    pos_stride: u32,
    max_frames: u32,
) -> Result<FidelityGameAcc, String> {
    let mut game = NativeGame::new(NativeConfig {
        seed,
        difficulty,
        patterns_enabled: true,
        powerups_enabled: false,
        ..NativeConfig::new(seed)
    });
    start_game(&mut game)?;
    let mut history = hnnplan::RectSnapshot::new();
    observe::reset();
    let mut prev_action = Action::Neutral;
    let mut acc = FidelityGameAcc::default();
    let mut frame: u32 = 0;

    loop {
        if max_frames > 0 && frame >= max_frames {
            break;
        }
        hnnplan::set_history(history.clone());
        observe::feed(&game);

        if frame % stride == 0 {
            acc.states += 1;
            let p = game.player();
            let (px, py) = (p.x.to_double(), p.y.to_double());
            let enemies: Vec<_> = game
                .enemies()
                .iter()
                .filter(|e| e.personality < 2)
                .collect();
            let near_wall = px.min(py).min(128.0 - px).min(128.0 - py) < 16.0;
            let rects = hnnplan::rect_snapshot(&game);
            let near_rect = rects.iter().any(|r| {
                px >= r[0] - 16.0
                    && px <= r[0] + r[2] + 16.0
                    && py >= r[1] - 16.0
                    && py <= r[1] + r[3] + 16.0
            });
            let contact = enemies.iter().enumerate().any(|(i, a)| {
                enemies.iter().skip(i + 1).any(|b| {
                    (a.x.to_double() - b.x.to_double()).hypot(a.y.to_double() - b.y.to_double())
                        < 8.0
                })
            });
            let kamikaze = enemies.iter().any(|e| {
                e.personality == 1 && (e.x.to_double() - px).hypot(e.y.to_double() - py) < 25.0
            });
            let sit_flags = [true, near_wall, near_rect, contact, kamikaze];
            let pbin = phase_bin(frame);
            let is_early = frame <= 100;
            let sample_pos = pos_stride > 0 && frame % pos_stride == 0;
            let initial_serials: Vec<EnemySerial> = if sample_pos {
                game.enemy_serials()
                    .into_iter()
                    .flatten()
                    .zip(game.enemies())
                    .filter(|(_, e)| e.personality < 2)
                    .map(|(&s, _)| s)
                    .collect()
            } else {
                Vec::new()
            };

            let seqs = build_sequences(seed, frame, difficulty);
            for actions in &seqs {
                acc.cases += 1;
                let trace = hnnplan::trace_exact_actions(&game, actions)?;
                let predicted = if sample_pos {
                    let ro = hnnplan::rollout_attributed(
                        model,
                        &game,
                        actions,
                        &trace,
                        hnnplan::OracleMask::NONE,
                        true,
                        false,
                    );
                    let pred_map: BTreeMap<EnemySerial, (f64, f64)> = ro
                        .end_positions
                        .iter()
                        .map(|&(s, x, y, _)| (s, (x, y)))
                        .collect();
                    for &(s, ex, ey, _, _) in &trace.end_enemies {
                        if initial_serials.contains(&s) {
                            acc.pos_tracked_total += 1;
                            if let Some(&(mx, my)) = pred_map.get(&s) {
                                acc.pos_tracked_matched += 1;
                                acc.pos_body_errors.push((mx - ex).hypot(my - ey));
                            }
                        }
                    }
                    acc.pos_player_errors.push(
                        (ro.end_player.0 - trace.end_player.0)
                            .hypot(ro.end_player.1 - trace.end_player.1),
                    );
                    ro.first_hit
                } else {
                    hnnplan::imagine_actions(model, &game, actions).first_hit
                };
                let actual = trace.exact_first_hit;

                for (s, &active) in sit_flags.iter().enumerate() {
                    if !active {
                        continue;
                    }
                    for (hi, &h) in FID_HORIZONS.iter().enumerate() {
                        acc.full_grid[s][hi].record(actual, predicted, h);
                        if is_early {
                            acc.early_grid[s][hi].record(actual, predicted, h);
                        }
                    }
                }
                for (hi, &h) in FID_HORIZONS.iter().enumerate() {
                    acc.phase_grid[pbin][hi].record(actual, predicted, h);
                }

                // 36-frame origin breakdown
                if let Some(hit) = actual {
                    let (origin, cause) = classify_origin(&trace);
                    let row = acc.origin_counts.entry(origin.to_owned()).or_default();
                    row[0] += 1;
                    let key = format!("{origin}|{cause}");
                    let crow = acc.origin_cause_counts.entry(key).or_default();
                    crow[0] += 1;
                    match predicted {
                        None => {
                            row[1] += 1;
                            crow[1] += 1;
                        }
                        Some(p) if p == hit => {
                            row[2] += 1;
                            crow[2] += 1;
                        }
                        Some(p) if p.abs_diff(hit) > 1 => {
                            row[3] += 1;
                            crow[3] += 1;
                        }
                        _ => {}
                    }
                } else if predicted.is_some() {
                    if trace.pattern_changed_in_window {
                        acc.false_alarm_pattern_changed += 1;
                    } else {
                        acc.false_alarm_stable += 1;
                    }
                }
            }
        }

        let (action, _) = hnnplan::choose_fast_with_prev(model, &game, HORIZON, Some(prev_action));
        history = hnnplan::rect_snapshot(&game);
        prev_action = action;
        if game
            .advance_frame_headless(action.mask())
            .map_err(|e| e.to_string())?
            .dead
        {
            break;
        }
        frame += 1;
    }

    acc.survival_frames = game.survival_frames();
    acc.dead = game.lifecycle().dead;
    Ok(acc)
}

// ============================================================================
// Subcommand 2: shapley (Exact 10-factor Shapley attribution)
// ============================================================================

/// Precompute Shapley weights `s! * (k - 1 - s)! / k!` for `k = 1..=10`.
fn shapley_weight_table() -> [[f64; NUM_FACTORS + 1]; NUM_FACTORS + 1] {
    let mut fact = [1.0_f64; NUM_FACTORS + 1];
    for i in 1..=NUM_FACTORS {
        fact[i] = fact[i - 1] * i as f64;
    }
    let mut table = [[0.0_f64; NUM_FACTORS + 1]; NUM_FACTORS + 1];
    for k in 1..=NUM_FACTORS {
        for s in 0..k {
            table[k][s] = (fact[s] * fact[k - 1 - s]) / fact[k];
        }
    }
    table
}

#[derive(Clone, Default)]
struct ShapleyPhaseAcc {
    cases: u64,
    none_any: f64,
    all_any: f64,
    phi_any: [f64; NUM_FACTORS],
}

impl ShapleyPhaseAcc {
    fn merge(&mut self, other: &Self) {
        self.cases += other.cases;
        self.none_any += other.none_any;
        self.all_any += other.all_any;
        for i in 0..NUM_FACTORS {
            self.phi_any[i] += other.phi_any[i];
        }
    }
}

#[derive(Clone, Default)]
struct ShapleyAcc {
    states: u64,
    cases: u64,
    rollouts_evaluated: u64,
    // Exact Shapley sums across cases for 4 hit-error metrics:
    none_any: f64,
    all_any: f64,
    phi_any: [f64; NUM_FACTORS],

    none_miss: f64,
    all_miss: f64,
    phi_miss: [f64; NUM_FACTORS],

    none_fa: f64,
    all_fa: f64,
    phi_fa: [f64; NUM_FACTORS],

    none_timing: f64,
    all_timing: f64,
    phi_timing: [f64; NUM_FACTORS],

    // Leave-one-in (single oracle on from NONE) and leave-one-out (single oracle off from ALL)
    single_on_any: [f64; NUM_FACTORS],
    leave_one_out_any: [f64; NUM_FACTORS],

    // Conditional activity counts and error sums (under NONE) + Shapley sum when active
    active_cases: [u64; NUM_FACTORS],
    active_none_any: [f64; NUM_FACTORS],
    active_single_on_any: [f64; NUM_FACTORS],
    active_phi_any: [f64; NUM_FACTORS],

    // Unbiased no-stop 36f body position errors
    // Exact Shapley on mean per-case position error (over matched bodies alive in both NONE and ALL,
    // plus full unmatched counts!)
    pos_cases_with_bodies: u64,
    pos_none_mean_sum: f64,
    pos_all_mean_sum: f64,
    pos_phi_mean: [f64; NUM_FACTORS],
    pos_none_body_errs: Vec<f64>,
    pos_all_body_errs: Vec<f64>,
    pos_single_on_body_errs: [Vec<f64>; NUM_FACTORS],
    pos_tracked_total: u64,
    pos_none_matched: u64,
    pos_all_matched: u64,

    // Residual diagnostic breakdown (where OracleMask::ALL still has a 36f first-hit error)
    residual_by_category: BTreeMap<String, u64>,

    // Phase bins: 0 (<2000), 1 (2000..18000), 2 (>=18000)
    phases: [ShapleyPhaseAcc; 3],
}

impl ShapleyAcc {
    fn merge(&mut self, other: Self) {
        self.states += other.states;
        self.cases += other.cases;
        self.rollouts_evaluated += other.rollouts_evaluated;
        self.none_any += other.none_any;
        self.all_any += other.all_any;
        self.none_miss += other.none_miss;
        self.all_miss += other.all_miss;
        self.none_fa += other.none_fa;
        self.all_fa += other.all_fa;
        self.none_timing += other.none_timing;
        self.all_timing += other.all_timing;
        for i in 0..NUM_FACTORS {
            self.phi_any[i] += other.phi_any[i];
            self.phi_miss[i] += other.phi_miss[i];
            self.phi_fa[i] += other.phi_fa[i];
            self.phi_timing[i] += other.phi_timing[i];
            self.single_on_any[i] += other.single_on_any[i];
            self.leave_one_out_any[i] += other.leave_one_out_any[i];
            self.active_cases[i] += other.active_cases[i];
            self.active_none_any[i] += other.active_none_any[i];
            self.active_single_on_any[i] += other.active_single_on_any[i];
            self.active_phi_any[i] += other.active_phi_any[i];
            self.pos_phi_mean[i] += other.pos_phi_mean[i];
            self.pos_single_on_body_errs[i]
                .extend(other.pos_single_on_body_errs[i].iter().copied());
        }
        self.pos_cases_with_bodies += other.pos_cases_with_bodies;
        self.pos_none_mean_sum += other.pos_none_mean_sum;
        self.pos_all_mean_sum += other.pos_all_mean_sum;
        self.pos_none_body_errs.extend(other.pos_none_body_errs);
        self.pos_all_body_errs.extend(other.pos_all_body_errs);
        self.pos_tracked_total += other.pos_tracked_total;
        self.pos_none_matched += other.pos_none_matched;
        self.pos_all_matched += other.pos_all_matched;
        for (k, v) in other.residual_by_category {
            *self.residual_by_category.entry(k).or_default() += v;
        }
        for p in 0..3 {
            self.phases[p].merge(&other.phases[p]);
        }
    }
}

fn run_shapley(args: &[String]) -> Result<(), String> {
    let model_path = get_arg(args, "--model").ok_or("missing --model")?;
    let out_path = PathBuf::from(get_arg(args, "--out").ok_or("missing --out")?);
    let seeds = parse_seeds(args)?;
    let stride = parse_u32_arg(args, "--stride", 1000)?;
    let max_frames = parse_u32_arg(args, "--max-frames", 0)?;
    let threads = parse_usize_arg(args, "--threads", 12)?;

    let model = hnnplan::PhysicsModel::from_json(
        &std::fs::read_to_string(model_path).map_err(|e| e.to_string())?,
    )?;
    let weights = shapley_weight_table();

    let mut jobs = Vec::with_capacity(seeds.len() * 3);
    for &seed in &seeds {
        for diff in 1..=3_u8 {
            jobs.push((diff, seed));
        }
    }

    let t0 = Instant::now();
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<ShapleyAcc>> = Mutex::new(Vec::with_capacity(jobs.len()));
    let failure: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                let model = &model;
                let weights = &weights;
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(difficulty, seed)) = jobs.get(idx) else {
                        return;
                    };
                    match eval_shapley_game(model, weights, difficulty, seed, stride, max_frames) {
                        Ok(acc) => {
                            if let Ok(mut guard) = results.lock() {
                                guard.push(acc);
                            }
                        }
                        Err(err) => {
                            if let Ok(mut slot) = failure.lock() {
                                slot.get_or_insert(err);
                            }
                            return;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = failure.into_inner().map_err(|_| "poisoned")? {
        return Err(err);
    }

    let mut total = ShapleyAcc::default();
    for acc in results.into_inner().map_err(|_| "poisoned")? {
        total.merge(acc);
    }

    let cases_f = total.cases.max(1) as f64;
    let none_any_rate = total.none_any / cases_f;
    let all_any_rate = total.all_any / cases_f;
    let pos_cases_f = total.pos_cases_with_bodies.max(1) as f64;

    total.pos_none_body_errs.sort_by(f64::total_cmp);
    total.pos_all_body_errs.sort_by(f64::total_cmp);
    for v in &mut total.pos_single_on_body_errs {
        v.sort_by(f64::total_cmp);
    }

    let mut factors_json = Vec::with_capacity(NUM_FACTORS + 1);
    let mut sim_share_sum = 0.0;
    let mut unsim_share_sum = 0.0;

    for g in 0..NUM_FACTORS {
        let simulated = hnnplan::OracleMask::FACTOR_SIMULATED[g];
        let share_any = if total.none_any > 0.0 {
            total.phi_any[g] / total.none_any
        } else {
            0.0
        };
        if simulated {
            sim_share_sum += share_any;
        } else {
            unsim_share_sum += share_any;
        }
        let share_miss = if total.none_miss > 0.0 {
            total.phi_miss[g] / total.none_miss
        } else {
            0.0
        };
        let share_fa = if total.none_fa > 0.0 {
            total.phi_fa[g] / total.none_fa
        } else {
            0.0
        };
        let share_timing = if total.none_timing > 0.0 {
            total.phi_timing[g] / total.none_timing
        } else {
            0.0
        };
        let share_pos = if total.pos_none_mean_sum > 0.0 {
            total.pos_phi_mean[g] / total.pos_none_mean_sum
        } else {
            0.0
        };
        let act_n = total.active_cases[g];
        let cond_err_rate = if act_n > 0 {
            total.active_none_any[g] / act_n as f64
        } else {
            0.0
        };
        let cond_err_drop_single = if act_n > 0 {
            (total.active_none_any[g] - total.active_single_on_any[g]) / act_n as f64
        } else {
            0.0
        };
        let cond_shapley_rate = if act_n > 0 {
            total.active_phi_any[g] / act_n as f64
        } else {
            0.0
        };
        let single_pos_mean = if total.pos_single_on_body_errs[g].is_empty() {
            None
        } else {
            Some(round6(
                total.pos_single_on_body_errs[g].iter().sum::<f64>()
                    / total.pos_single_on_body_errs[g].len() as f64,
            ))
        };

        factors_json.push(json!({
            "factor": hnnplan::OracleMask::FACTOR_NAMES[g],
            "simulated": simulated,
            "shapley_any_count": round6(total.phi_any[g]),
            "shapley_any_rate": round6(total.phi_any[g] / cases_f),
            "shapley_any_share": round6(share_any),
            "shapley_miss_count": round6(total.phi_miss[g]),
            "shapley_miss_share": round6(share_miss),
            "shapley_fa_count": round6(total.phi_fa[g]),
            "shapley_fa_share": round6(share_fa),
            "shapley_timing_count": round6(total.phi_timing[g]),
            "shapley_timing_share": round6(share_timing),
            "single_oracle_err_rate": round6(total.single_on_any[g] / cases_f),
            "leave_one_out_err_rate": round6(total.leave_one_out_any[g] / cases_f),
            "active_cases": act_n,
            "active_fraction": round6(act_n as f64 / cases_f),
            "cond_baseline_err_rate": round6(cond_err_rate),
            "cond_single_oracle_err_drop": round6(cond_err_drop_single),
            "cond_shapley_err_rate": round6(cond_shapley_rate),
            "shapley_pos_mean_px": round6(total.pos_phi_mean[g] / pos_cases_f),
            "shapley_pos_share": round6(share_pos),
            "single_oracle_pos_mean_px": single_pos_mean,
            "single_oracle_pos_median_px": quantile(&total.pos_single_on_body_errs[g], 0.5).map(round6),
            "single_oracle_pos_p95_px": quantile(&total.pos_single_on_body_errs[g], 0.95).map(round6),
        }));
    }

    let residual_share_any = if total.none_any > 0.0 {
        total.all_any / total.none_any
    } else {
        0.0
    };
    let residual_share_miss = if total.none_miss > 0.0 {
        total.all_miss / total.none_miss
    } else {
        0.0
    };
    let residual_share_fa = if total.none_fa > 0.0 {
        total.all_fa / total.none_fa
    } else {
        0.0
    };
    let residual_share_timing = if total.none_timing > 0.0 {
        total.all_timing / total.none_timing
    } else {
        0.0
    };
    let residual_share_pos = if total.pos_none_mean_sum > 0.0 {
        total.pos_all_mean_sum / total.pos_none_mean_sum
    } else {
        0.0
    };
    let sim_total_share = sim_share_sum + residual_share_any;

    factors_json.push(json!({
        "factor": "fixed_geometry_bookkeeping",
        "simulated": true,
        "shapley_any_count": round6(total.all_any),
        "shapley_any_rate": round6(all_any_rate),
        "shapley_any_share": round6(residual_share_any),
        "shapley_miss_count": round6(total.all_miss),
        "shapley_miss_share": round6(residual_share_miss),
        "shapley_fa_count": round6(total.all_fa),
        "shapley_fa_share": round6(residual_share_fa),
        "shapley_timing_count": round6(total.all_timing),
        "shapley_timing_share": round6(residual_share_timing),
        "shapley_pos_mean_px": round6(total.pos_all_mean_sum / pos_cases_f),
        "shapley_pos_share": round6(residual_share_pos),
    }));

    let phase_labels = ["early_0..2000", "mid_2000..18000", "endgame_18000+"];
    let phases_json: Vec<Value> = total
        .phases
        .iter()
        .enumerate()
        .map(|(p, pa)| {
            let denom = pa.none_any.max(1e-12);
            let mut shares = BTreeMap::new();
            let mut sim_s = pa.all_any / denom;
            let mut unsim_s = 0.0;
            for g in 0..NUM_FACTORS {
                let sh = pa.phi_any[g] / denom;
                shares.insert(hnnplan::OracleMask::FACTOR_NAMES[g], round6(sh));
                if hnnplan::OracleMask::FACTOR_SIMULATED[g] {
                    sim_s += sh;
                } else {
                    unsim_s += sh;
                }
            }
            shares.insert("fixed_geometry_bookkeeping", round6(pa.all_any / denom));
            json!({
                "phase": phase_labels[p],
                "cases": pa.cases,
                "baseline_err_rate": if pa.cases > 0 { round6(pa.none_any / pa.cases as f64) } else { 0.0 },
                "residual_err_rate": if pa.cases > 0 { round6(pa.all_any / pa.cases as f64) } else { 0.0 },
                "simulated_share": round6(sim_s),
                "unsimulated_share": round6(unsim_s),
                "shares": shares,
            })
        })
        .collect();

    let elapsed = t0.elapsed().as_secs_f64();
    let check_sum: f64 = total.phi_any.iter().sum::<f64>() + total.all_any;
    let payload = json!({
        "probe": "shapley_10factor_exact",
        "model": model_path,
        "seeds": seeds,
        "games": jobs.len(),
        "stride": stride,
        "max_frames": max_frames,
        "horizon": HORIZON,
        "sequences_per_state": NUM_SEQS,
        "states": total.states,
        "cases": total.cases,
        "rollouts_evaluated": total.rollouts_evaluated,
        "avg_coalitions_per_case": round6(total.rollouts_evaluated as f64 / cases_f),
        "elapsed_sec": round6(elapsed),
        "baseline_36f": {
            "total_errors": total.none_any as u64,
            "error_rate": round6(none_any_rate),
            "misses": total.none_miss as u64,
            "false_alarms": total.none_fa as u64,
            "timing_gt1": total.none_timing as u64,
        },
        "residual_all_oracle_36f": {
            "total_errors": total.all_any as u64,
            "error_rate": round6(all_any_rate),
            "misses": total.all_miss as u64,
            "false_alarms": total.all_fa as u64,
            "timing_gt1": total.all_timing as u64,
            "category_breakdown": total.residual_by_category,
        },
        "efficiency_check_abs_diff": (check_sum - total.none_any).abs(),
        "group_totals": {
            "simulated_learned_networks_share": round6(sim_share_sum),
            "fixed_geometry_bookkeeping_share": round6(residual_share_any),
            "simulated_total_share": round6(sim_total_share),
            "unsimulated_total_share": round6(unsim_share_sum),
        },
        "nostop_36f_position_error": {
            "cases_with_matched_bodies": total.pos_cases_with_bodies,
            "tracked_bodies_total": total.pos_tracked_total,
            "none_match_rate": if total.pos_tracked_total > 0 { round6(total.pos_none_matched as f64 / total.pos_tracked_total as f64) } else { 0.0 },
            "all_oracle_match_rate": if total.pos_tracked_total > 0 { round6(total.pos_all_matched as f64 / total.pos_tracked_total as f64) } else { 0.0 },
            "none_case_mean_px": round6(total.pos_none_mean_sum / pos_cases_f),
            "all_oracle_case_mean_px": round6(total.pos_all_mean_sum / pos_cases_f),
            "none_body_median_px": quantile(&total.pos_none_body_errs, 0.5).map(round6),
            "none_body_p95_px": quantile(&total.pos_none_body_errs, 0.95).map(round6),
            "all_oracle_body_median_px": quantile(&total.pos_all_body_errs, 0.5).map(round6),
            "all_oracle_body_p95_px": quantile(&total.pos_all_body_errs, 0.95).map(round6),
        },
        "factors": factors_json,
        "phase_breakdown": phases_json,
    });

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(
        &out_path,
        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| e.to_string())?;

    eprintln!(
        "[shapley] {} states, {} cases ({} rollouts, avg {:.1}/case) in {:.1}s -> {}",
        total.states,
        total.cases,
        total.rollouts_evaluated,
        total.rollouts_evaluated as f64 / cases_f,
        elapsed,
        out_path.display()
    );
    eprintln!(
        "  Baseline 36f err={:.5} ({} errs: {} miss, {} fa, {} >1f) | ALL-oracle residual={:.5} ({} errs) | check_diff={:.2e}",
        none_any_rate,
        total.none_any as u64,
        total.none_miss as u64,
        total.none_fa as u64,
        total.none_timing as u64,
        all_any_rate,
        total.all_any as u64,
        (check_sum - total.none_any).abs()
    );
    eprintln!(
        "  Group totals: Learned nets={:.1}%, Fixed geom/bookkeeping={:.1}% (Simulated={:.1}%) | Unsimulated={:.1}%",
        100.0 * sim_share_sum,
        100.0 * residual_share_any,
        100.0 * sim_total_share,
        100.0 * unsim_share_sum
    );
    for f in &factors_json {
        eprintln!(
            "    {:28} share={:6.2}%  miss={:6.2}%  fa={:6.2}%  pos={:6.2}%  sim={}",
            f["factor"].as_str().unwrap_or(""),
            100.0 * f["shapley_any_share"].as_f64().unwrap_or(0.0),
            100.0 * f["shapley_miss_share"].as_f64().unwrap_or(0.0),
            100.0 * f["shapley_fa_share"].as_f64().unwrap_or(0.0),
            100.0 * f["shapley_pos_share"].as_f64().unwrap_or(0.0),
            f["simulated"].as_bool().unwrap_or(false),
        );
    }
    Ok(())
}

fn eval_shapley_game(
    model: &hnnplan::PhysicsModel,
    weights: &[[f64; NUM_FACTORS + 1]; NUM_FACTORS + 1],
    difficulty: u8,
    seed: u32,
    stride: u32,
    max_frames: u32,
) -> Result<ShapleyAcc, String> {
    let mut game = NativeGame::new(NativeConfig {
        seed,
        difficulty,
        patterns_enabled: true,
        powerups_enabled: false,
        ..NativeConfig::new(seed)
    });
    start_game(&mut game)?;
    let mut history = hnnplan::RectSnapshot::new();
    observe::reset();
    let mut prev_action = Action::Neutral;
    let mut acc = ShapleyAcc::default();
    let mut frame: u32 = 0;

    loop {
        if max_frames > 0 && frame >= max_frames {
            break;
        }
        hnnplan::set_history(history.clone());
        observe::feed(&game);

        if frame % stride == 0 {
            acc.states += 1;
            let pbin = if frame < 2_000 {
                0
            } else if frame < 18_000 {
                1
            } else {
                2
            };
            let initial_serials: Vec<EnemySerial> = game
                .enemy_serials()
                .into_iter()
                .flatten()
                .zip(game.enemies())
                .filter(|(_, e)| e.personality < 2)
                .map(|(&s, _)| s)
                .collect();

            let seqs = build_sequences(seed, frame, difficulty);
            for actions in &seqs {
                acc.cases += 1;
                acc.phases[pbin].cases += 1;
                let trace = hnnplan::trace_exact_actions(&game, actions)?;
                let active_bits = trace.active_factor_bits();
                let mut active_factors = Vec::with_capacity(NUM_FACTORS);
                for g in 0..NUM_FACTORS {
                    if (active_bits & (1 << g)) != 0 {
                        active_factors.push(g);
                    }
                }
                let k = active_factors.len();
                let n_sub = 1_usize << k;
                acc.rollouts_evaluated += n_sub as u64;

                // Track initial bodies alive at frame 36 in engine.
                let end_engine_map: Vec<(EnemySerial, f64, f64)> = trace
                    .end_enemies
                    .iter()
                    .filter(|&&(s, _, _, _, _)| initial_serials.contains(&s))
                    .map(|&(s, x, y, _, _)| (s, x, y))
                    .collect();

                let mut v_any = vec![0.0_f64; n_sub];
                let mut v_miss = vec![0.0_f64; n_sub];
                let mut v_fa = vec![0.0_f64; n_sub];
                let mut v_timing = vec![0.0_f64; n_sub];
                // Per-coalition end positions for strictly paired position Shapley
                let mut sub_pos_maps: Vec<Vec<(EnemySerial, f64, f64)>> = Vec::with_capacity(n_sub);

                for sub in 0..n_sub {
                    let mut mask_bits = 0_u16;
                    for (pos, &g) in active_factors.iter().enumerate() {
                        if (sub & (1 << pos)) != 0 {
                            mask_bits |= 1 << g;
                        }
                    }
                    let ro = hnnplan::rollout_attributed(
                        model,
                        &game,
                        actions,
                        &trace,
                        hnnplan::OracleMask(mask_bits),
                        true,
                        false,
                    );
                    let (e_any, e_miss, e_fa, e_tim) =
                        hit_error_flags(trace.exact_first_hit, ro.first_hit);
                    v_any[sub] = f64::from(u8::from(e_any));
                    v_miss[sub] = f64::from(u8::from(e_miss));
                    v_fa[sub] = f64::from(u8::from(e_fa));
                    v_timing[sub] = f64::from(u8::from(e_tim));

                    if !end_engine_map.is_empty() {
                        sub_pos_maps.push(
                            ro.end_positions
                                .into_iter()
                                .map(|(s, x, y, _)| (s, x, y))
                                .collect(),
                        );
                    } else {
                        sub_pos_maps.push(Vec::new());
                    }
                }

                // Exact Shapley accumulation for hit-error metrics
                let full_sub = n_sub - 1;
                acc.none_any += v_any[0];
                acc.all_any += v_any[full_sub];
                acc.none_miss += v_miss[0];
                acc.all_miss += v_miss[full_sub];
                acc.none_fa += v_fa[0];
                acc.all_fa += v_fa[full_sub];
                acc.none_timing += v_timing[0];
                acc.all_timing += v_timing[full_sub];

                acc.phases[pbin].none_any += v_any[0];
                acc.phases[pbin].all_any += v_any[full_sub];

                let mut case_phi_any = [0.0_f64; NUM_FACTORS];
                for (pos, &g) in active_factors.iter().enumerate() {
                    let bit = 1_usize << pos;
                    let mut p_any = 0.0;
                    let mut p_miss = 0.0;
                    let mut p_fa = 0.0;
                    let mut p_tim = 0.0;
                    for sub in 0..n_sub {
                        if (sub & bit) != 0 {
                            continue;
                        }
                        let s = sub.count_ones() as usize;
                        let w = weights[k][s];
                        let with_g = sub | bit;
                        p_any += w * (v_any[sub] - v_any[with_g]);
                        p_miss += w * (v_miss[sub] - v_miss[with_g]);
                        p_fa += w * (v_fa[sub] - v_fa[with_g]);
                        p_tim += w * (v_timing[sub] - v_timing[with_g]);
                    }
                    case_phi_any[g] = p_any;
                    acc.phi_any[g] += p_any;
                    acc.phi_miss[g] += p_miss;
                    acc.phi_fa[g] += p_fa;
                    acc.phi_timing[g] += p_tim;
                    acc.phases[pbin].phi_any[g] += p_any;
                    acc.single_on_any[g] += v_any[bit];
                    acc.leave_one_out_any[g] += v_any[full_sub ^ bit];
                }
                // For inactive (provable no-op) factors, single_on == NONE and leave_one_out == ALL.
                for g in 0..NUM_FACTORS {
                    if (active_bits & (1 << g)) == 0 {
                        acc.single_on_any[g] += v_any[0];
                        acc.leave_one_out_any[g] += v_any[full_sub];
                    }
                    if trace.factor_event_occurred(g) {
                        acc.active_cases[g] += 1;
                        acc.active_none_any[g] += v_any[0];
                        let single_val = active_factors
                            .iter()
                            .position(|&af| af == g)
                            .map_or(v_any[0], |pos| v_any[1_usize << pos]);
                        acc.active_single_on_any[g] += single_val;
                        acc.active_phi_any[g] += case_phi_any[g];
                    }
                }

                // Residual breakdown when ALL-oracle still disagrees with engine
                if v_any[full_sub] > 0.5 {
                    let kind = if v_miss[full_sub] > 0.5 {
                        "miss"
                    } else if v_fa[full_sub] > 0.5 {
                        "false_alarm"
                    } else {
                        "timing_gt1"
                    };
                    let cause = trace.exact_death_cause.map_or("none", DeathCause::as_str);
                    let tags = format!(
                        "{kind}|cause={cause}|rect={}|pair={}|blast={}|bounce={}",
                        u8::from(trace.had_active_rect),
                        u8::from(trace.had_pair_collision),
                        u8::from(trace.had_blast),
                        u8::from(trace.had_bounce),
                    );
                    *acc.residual_by_category.entry(tags).or_default() += 1;
                }

                // Position error statistics + strictly paired position Shapley
                if !end_engine_map.is_empty() {
                    acc.pos_tracked_total += end_engine_map.len() as u64;
                    let lookup = |vec: &[(EnemySerial, f64, f64)], target: EnemySerial| {
                        vec.iter()
                            .find(|&&(s, _, _)| s == target)
                            .map(|&(_, x, y)| (x, y))
                    };
                    for &(s, ex, ey) in &end_engine_map {
                        if let Some((mx, my)) = lookup(&sub_pos_maps[0], s) {
                            acc.pos_none_matched += 1;
                            acc.pos_none_body_errs.push((mx - ex).hypot(my - ey));
                        }
                        if let Some((mx, my)) = lookup(&sub_pos_maps[full_sub], s) {
                            acc.pos_all_matched += 1;
                            acc.pos_all_body_errs.push((mx - ex).hypot(my - ey));
                        }
                        for g in 0..NUM_FACTORS {
                            let sub_idx = active_factors
                                .iter()
                                .position(|&af| af == g)
                                .map_or(0, |pos| 1_usize << pos);
                            if let Some((mx, my)) = lookup(&sub_pos_maps[sub_idx], s) {
                                acc.pos_single_on_body_errs[g].push((mx - ex).hypot(my - ey));
                            }
                        }
                    }

                    // Bodies present in ALL 2^k coalitions -> strictly paired mean position error Shapley
                    let common_bodies: Vec<(EnemySerial, f64, f64)> = end_engine_map
                        .iter()
                        .copied()
                        .filter(|&(s, _, _)| sub_pos_maps.iter().all(|m| lookup(m, s).is_some()))
                        .collect();
                    if !common_bodies.is_empty() {
                        acc.pos_cases_with_bodies += 1;
                        let mut v_pos = vec![0.0_f64; n_sub];
                        let denom = common_bodies.len() as f64;
                        for sub in 0..n_sub {
                            let mut sum = 0.0;
                            for &(s, ex, ey) in &common_bodies {
                                if let Some((mx, my)) = lookup(&sub_pos_maps[sub], s) {
                                    sum += (mx - ex).hypot(my - ey);
                                }
                            }
                            v_pos[sub] = sum / denom;
                        }
                        acc.pos_none_mean_sum += v_pos[0];
                        acc.pos_all_mean_sum += v_pos[full_sub];
                        for (pos, &g) in active_factors.iter().enumerate() {
                            let bit = 1_usize << pos;
                            let mut p_pos = 0.0;
                            for sub in 0..n_sub {
                                if (sub & bit) != 0 {
                                    continue;
                                }
                                let s = sub.count_ones() as usize;
                                p_pos += weights[k][s] * (v_pos[sub] - v_pos[sub | bit]);
                            }
                            acc.pos_phi_mean[g] += p_pos;
                        }
                    }
                }
            }
        }

        let (action, _) = hnnplan::choose_fast_with_prev(model, &game, HORIZON, Some(prev_action));
        history = hnnplan::rect_snapshot(&game);
        prev_action = action;
        if game
            .advance_frame_headless(action.mask())
            .map_err(|e| e.to_string())?
            .dead
        {
            break;
        }
        frame += 1;
    }

    Ok(acc)
}

// ============================================================================
// Subcommand 3: survival-2x2 (Unconfounded 2x2 uncapped survival ablation)
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum CellKind {
    ExactWithForesight,
    ExactNoForesight,
    LearnedNoForesight,
    LearnedWithForesight,
    ExactNoSpawnsOnly,
    LearnedDeployedSpawnTable,
}

impl CellKind {
    fn name(self) -> &'static str {
        match self {
            Self::ExactWithForesight => "exact_with_foresight",
            Self::ExactNoForesight => "exact_no_foresight",
            Self::LearnedNoForesight => "learned_no_foresight",
            Self::LearnedWithForesight => "learned_with_foresight",
            Self::ExactNoSpawnsOnly => "exact_no_spawns_only",
            Self::LearnedDeployedSpawnTable => "learned_deployed_spawn_table",
        }
    }

    fn dynamics(self) -> &'static str {
        match self {
            Self::ExactWithForesight | Self::ExactNoForesight | Self::ExactNoSpawnsOnly => "exact",
            Self::LearnedNoForesight
            | Self::LearnedWithForesight
            | Self::LearnedDeployedSpawnTable => "learned_tier1",
        }
    }

    fn foresight(self) -> &'static str {
        match self {
            Self::ExactWithForesight | Self::LearnedWithForesight => "spawns_and_patterns",
            Self::ExactNoForesight | Self::LearnedNoForesight | Self::LearnedDeployedSpawnTable => {
                "none"
            }
            Self::ExactNoSpawnsOnly => "patterns_only",
        }
    }

    fn uses_spawn_table(self) -> bool {
        matches!(self, Self::LearnedDeployedSpawnTable)
    }
}

#[derive(Clone, Debug)]
struct CellGameRow {
    difficulty: u8,
    seed: u32,
    survival_frames: u32,
    dead: bool,
    score: f32,
    death_cause: Option<&'static str>,
    max_difficulty_frame: Option<u32>,
    score_wrapped: bool,
}

fn play_cell_game(
    kind: CellKind,
    model_with_spawn: &hnnplan::PhysicsModel,
    model_no_spawn: &hnnplan::PhysicsModel,
    difficulty: u8,
    seed: u32,
) -> Result<CellGameRow, String> {
    let mut game = NativeGame::new(NativeConfig {
        seed,
        difficulty,
        patterns_enabled: true,
        powerups_enabled: false,
        ..NativeConfig::new(seed)
    });
    start_game(&mut game)?;
    let [sat_speed, sat_est, sat_bs, sat_bm] =
        difficulty_saturation_fixed(&game, difficulty, false);
    let endgame_score = PicoFixed::from_int(200);
    let mut max_difficulty_frame: Option<u32> = None;
    let mut score_wrapped = false;

    let mut rect_memory = hnnplan::RectSnapshot::new();
    observe::reset();
    let mut prev = Action::Neutral;

    loop {
        if matches!(
            kind,
            CellKind::LearnedNoForesight
                | CellKind::LearnedWithForesight
                | CellKind::LearnedDeployedSpawnTable
        ) {
            observe::feed(&game);
            hnnplan::set_history(rect_memory.clone());
        }

        let action = match kind {
            CellKind::ExactWithForesight => choose_exact_ablation(&game, HORIZON, false, false)?.0,
            CellKind::ExactNoForesight => choose_exact_ablation(&game, HORIZON, true, true)?.0,
            CellKind::ExactNoSpawnsOnly => choose_exact_ablation(&game, HORIZON, true, false)?.0,
            CellKind::LearnedNoForesight => {
                hnnplan::choose_fast_with_prev(model_no_spawn, &game, HORIZON, Some(prev)).0
            }
            CellKind::LearnedDeployedSpawnTable => {
                hnnplan::choose_fast_with_prev(model_with_spawn, &game, HORIZON, Some(prev)).0
            }
            CellKind::LearnedWithForesight => {
                hnnplan::choose_with_foresight(model_no_spawn, &game, HORIZON, true, true, false)?.0
            }
        };

        if matches!(
            kind,
            CellKind::LearnedNoForesight
                | CellKind::LearnedWithForesight
                | CellKind::LearnedDeployedSpawnTable
        ) {
            rect_memory = hnnplan::rect_snapshot(&game);
        }
        prev = action;

        let res = game
            .advance_frame_headless(action.mask())
            .map_err(|e| e.to_string())?;
        if game.score() < PicoFixed::ZERO {
            score_wrapped = true;
        }
        if max_difficulty_frame.is_none()
            && game.score() >= endgame_score
            && game.privileged_view().speed >= sat_speed
            && game.privileged_view().enemy_est <= sat_est
            && game.bounce_cap_static() <= sat_bs
            && game.bounce_cap_moving() <= sat_bm
        {
            max_difficulty_frame = Some(game.survival_frames());
        }
        if res.dead {
            break;
        }
    }

    Ok(CellGameRow {
        difficulty,
        seed,
        survival_frames: game.survival_frames(),
        dead: game.lifecycle().dead,
        score: game.score().to_f32(),
        death_cause: game.death_diagnostic().cause().map(DeathCause::as_str),
        max_difficulty_frame,
        score_wrapped,
    })
}

fn summarize_cell(kind: CellKind, rows: &[CellGameRow], elapsed_sec: f64) -> Value {
    let mut vals: Vec<u32> = rows.iter().map(|r| r.survival_frames).collect();
    vals.sort_unstable();
    let n = rows.len().max(1) as f64;
    let mean = vals.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let q1 = quantile_u32(&vals, 0.25);
    let median = quantile_u32(&vals, 0.50);
    let min = vals.first().copied().unwrap_or(0);
    let max = vals.last().copied().unwrap_or(0);
    let sat = rows
        .iter()
        .filter(|r| r.max_difficulty_frame.is_some())
        .count();
    let wrapped = rows.iter().filter(|r| r.score_wrapped).count();
    let capped = rows.iter().filter(|r| !r.dead).count();

    let mut per_diff = BTreeMap::new();
    for d in 1..=3_u8 {
        let mut dv: Vec<u32> = rows
            .iter()
            .filter(|r| r.difficulty == d)
            .map(|r| r.survival_frames)
            .collect();
        dv.sort_unstable();
        let dm = if dv.is_empty() {
            0.0
        } else {
            dv.iter().map(|&v| f64::from(v)).sum::<f64>() / dv.len() as f64
        };
        per_diff.insert(
            format!("D{d}"),
            json!({
                "mean": (dm * 10.0).round() / 10.0,
                "median": quantile_u32(&dv, 0.5),
                "min": dv.first().copied().unwrap_or(0),
                "max": dv.last().copied().unwrap_or(0),
            }),
        );
    }

    let mut causes: BTreeMap<&'static str, u32> = BTreeMap::new();
    for r in rows {
        *causes
            .entry(r.death_cause.unwrap_or("unknown"))
            .or_default() += 1;
    }

    let game_json: Vec<Value> = rows
        .iter()
        .map(|r| {
            json!({
                "difficulty": r.difficulty,
                "seed": r.seed,
                "survival_frames": r.survival_frames,
                "dead": r.dead,
                "score": r.score,
                "death_cause": r.death_cause,
                "max_difficulty_frame": r.max_difficulty_frame,
                "score_wrapped": r.score_wrapped,
            })
        })
        .collect();

    json!({
        "cell": kind.name(),
        "dynamics": kind.dynamics(),
        "foresight": kind.foresight(),
        "uses_spawn_table": kind.uses_spawn_table(),
        "games": rows.len(),
        "capped": capped,
        "score_wrapped": wrapped,
        "mean": (mean * 10.0).round() / 10.0,
        "q1": q1,
        "median": median,
        "min": min,
        "max": max,
        "saturated": sat,
        "per_difficulty": per_diff,
        "death_causes": causes,
        "elapsed_sec": round6(elapsed_sec),
        "per_game": game_json,
    })
}

fn run_survival_2x2(args: &[String]) -> Result<(), String> {
    let model_path = get_arg(args, "--model").ok_or("missing --model")?;
    let out_path = PathBuf::from(get_arg(args, "--out").ok_or("missing --out")?);
    let seeds = parse_seeds(args)?;
    let threads = parse_usize_arg(args, "--threads", 12)?;
    let include_extra = has_flag(args, "--include-extra");

    let model_with_spawn = hnnplan::PhysicsModel::from_json(
        &std::fs::read_to_string(model_path).map_err(|e| e.to_string())?,
    )?;
    let model_no_spawn = model_with_spawn.without_spawn_table();

    let mut cells = vec![
        CellKind::ExactWithForesight,
        CellKind::ExactNoForesight,
        CellKind::LearnedNoForesight,
        CellKind::LearnedWithForesight,
    ];
    if include_extra {
        cells.push(CellKind::ExactNoSpawnsOnly);
        cells.push(CellKind::LearnedDeployedSpawnTable);
    }

    let mut jobs = Vec::with_capacity(seeds.len() * 3);
    for &seed in &seeds {
        for diff in 1..=3_u8 {
            jobs.push((diff, seed));
        }
    }

    let t_all = Instant::now();
    let mut cell_outputs = Vec::with_capacity(cells.len());

    for kind in cells {
        let t0 = Instant::now();
        let next = AtomicUsize::new(0);
        let results: Mutex<Vec<CellGameRow>> = Mutex::new(Vec::with_capacity(jobs.len()));
        let failure: Mutex<Option<String>> = Mutex::new(None);

        std::thread::scope(|scope| {
            for _ in 0..threads.max(1) {
                scope.spawn(|| {
                    let mw = &model_with_spawn;
                    let mn = &model_no_spawn;
                    loop {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(difficulty, seed)) = jobs.get(idx) else {
                            return;
                        };
                        match play_cell_game(kind, mw, mn, difficulty, seed) {
                            Ok(row) => {
                                if let Ok(mut g) = results.lock() {
                                    g.push(row);
                                }
                            }
                            Err(err) => {
                                if let Ok(mut f) = failure.lock() {
                                    f.get_or_insert(err);
                                }
                                return;
                            }
                        }
                    }
                });
            }
        });

        if let Some(err) = failure.into_inner().map_err(|_| "poisoned")? {
            return Err(err);
        }
        let mut rows = results.into_inner().map_err(|_| "poisoned")?;
        rows.sort_unstable_by_key(|r| (r.difficulty, r.seed));
        let elapsed = t0.elapsed().as_secs_f64();
        let summary = summarize_cell(kind, &rows, elapsed);
        eprintln!(
            "[survival-2x2] {:28} mean={:9.1} median={:9.1} Q1={:8.1} min={:6} max={:7} sat={:2}/{} ({:.1}s)",
            kind.name(),
            summary["mean"].as_f64().unwrap_or(0.0),
            summary["median"].as_f64().unwrap_or(0.0),
            summary["q1"].as_f64().unwrap_or(0.0),
            summary["min"].as_u64().unwrap_or(0),
            summary["max"].as_u64().unwrap_or(0),
            summary["saturated"].as_u64().unwrap_or(0),
            rows.len(),
            elapsed
        );
        cell_outputs.push(summary);
    }

    let payload = json!({
        "probe": "survival_2x2_spawn_ablation",
        "model": model_path,
        "seeds": seeds,
        "games_per_cell": jobs.len(),
        "horizon": HORIZON,
        "identical_cost": "default_clearance_no_spawn_table",
        "elapsed_total_sec": round6(t_all.elapsed().as_secs_f64()),
        "cells": cell_outputs,
    });

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(
        &out_path,
        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| e.to_string())?;
    eprintln!("[survival-2x2] wrote {}", out_path.display());
    Ok(())
}

fn run_inspect_residual(args: &[String]) -> Result<(), String> {
    let model_path = get_arg(args, "--model").ok_or("missing --model")?;
    let seed = parse_u32_arg(args, "--seed", 31001)?;
    let difficulty = parse_u32_arg(args, "--difficulty", 2)? as u8;
    let limit = parse_usize_arg(args, "--limit", 25)?;
    let model = hnnplan::PhysicsModel::from_json(
        &std::fs::read_to_string(model_path).map_err(|e| e.to_string())?,
    )?;
    let mut game = NativeGame::new(NativeConfig {
        seed,
        difficulty,
        patterns_enabled: true,
        powerups_enabled: false,
        ..NativeConfig::new(seed)
    });
    start_game(&mut game)?;
    let mut history = hnnplan::RectSnapshot::new();
    observe::reset();
    let mut prev_action = Action::Neutral;
    let mut shown = 0usize;
    let mut rebound_outliers = 0usize;
    for frame in 0..30_000_u32 {
        hnnplan::set_history(history.clone());
        observe::feed(&game);
        if frame % 250 == 0 {
            let seqs = build_sequences(seed, frame, difficulty);
            for (si, actions) in seqs.iter().enumerate() {
                let trace = hnnplan::trace_exact_actions(&game, actions)?;
                let all_ro = hnnplan::rollout_attributed(
                    &model,
                    &game,
                    actions,
                    &trace,
                    hnnplan::OracleMask::ALL,
                    true,
                    false,
                );
                let (e_any, e_miss, e_fa, e_tim) =
                    hit_error_flags(trace.exact_first_hit, all_ro.first_hit);
                if e_any && shown < limit {
                    shown += 1;
                    let dying0 = game.enemies().iter().filter(|e| e.is_dying).count();
                    let blasts0 = game
                        .enemies()
                        .iter()
                        .filter(|e| e.personality == -1)
                        .count();
                    let pat0 = game
                        .active_pattern_index()
                        .and_then(|i| game.patterns().get(i))
                        .map(|p| (p.id, p.pattern_type));
                    println!(
                        "ALL_ERR f={frame} seq={si} eng={:?} all={:?} miss={} fa={} tim={} cause={:?} born={} dying0={} blasts0={} pat0={:?} pair={} blast={} rect={} bounce={}",
                        trace.exact_first_hit,
                        all_ro.first_hit,
                        u8::from(e_miss),
                        u8::from(e_fa),
                        u8::from(e_tim),
                        trace.exact_death_cause,
                        trace.exact_killer_born_in_window,
                        dying0,
                        blasts0,
                        pat0,
                        u8::from(trace.had_pair_collision),
                        u8::from(trace.had_blast),
                        u8::from(trace.had_active_rect),
                        u8::from(trace.had_bounce),
                    );
                    if shown <= 8 {
                        // Compare end positions and enemy counts
                        let em: BTreeMap<EnemySerial, (f64, f64, f64, i8)> = trace
                            .end_enemies
                            .iter()
                            .map(|&(s, x, y, sz, p)| (s, (x, y, sz, p)))
                            .collect();
                        let am: BTreeMap<EnemySerial, (f64, f64, f64)> = all_ro
                            .end_positions
                            .iter()
                            .map(|&(s, x, y, sz)| (s, (x, y, sz)))
                            .collect();
                        let only_eng = em.keys().filter(|k| !am.contains_key(k)).count();
                        let only_all = am.keys().filter(|k| !em.contains_key(k)).count();
                        let max_d = em
                            .iter()
                            .filter_map(|(k, &(ex, ey, _, _))| {
                                am.get(k).map(|&(ax, ay, _)| (ax - ex).hypot(ay - ey))
                            })
                            .fold(0.0_f64, f64::max);
                        let p_d = (all_ro.end_player.0 - trace.end_player.0)
                            .hypot(all_ro.end_player.1 - trace.end_player.1);
                        // Also check NONE hit vs ALL hit
                        let none_ro = hnnplan::rollout_attributed(
                            &model,
                            &game,
                            actions,
                            &trace,
                            hnnplan::OracleMask::NONE,
                            true,
                            false,
                        );
                        println!(
                            "   detail: none={:?} eng_end_n={} all_end_n={} only_eng={} only_all={} max_pos_d={max_d:.4} player_d={p_d:.6} init_e={}",
                            none_ro.first_hit,
                            em.len(),
                            am.len(),
                            only_eng,
                            only_all,
                            game.enemies().len()
                        );
                    }
                }
                if rebound_outliers < 10 && trace.had_active_rect {
                    let none_ro = hnnplan::rollout_attributed(
                        &model,
                        &game,
                        actions,
                        &trace,
                        hnnplan::OracleMask::NONE,
                        true,
                        false,
                    );
                    let reb_ro = hnnplan::rollout_attributed(
                        &model,
                        &game,
                        actions,
                        &trace,
                        hnnplan::OracleMask(hnnplan::OracleMask::REBOUND),
                        true,
                        false,
                    );
                    let max_err = |ro: &hnnplan::AttributedRollout| -> f64 {
                        let m: BTreeMap<EnemySerial, (f64, f64)> = ro
                            .end_positions
                            .iter()
                            .map(|&(s, x, y, _)| (s, (x, y)))
                            .collect();
                        trace
                            .end_enemies
                            .iter()
                            .filter_map(|&(s, ex, ey, _, _)| {
                                m.get(&s).map(|&(mx, my)| (mx - ex).hypot(my - ey))
                            })
                            .fold(0.0_f64, f64::max)
                    };
                    let en = max_err(&none_ro);
                    let er = max_err(&reb_ro);
                    if er > en + 10.0 {
                        rebound_outliers += 1;
                        println!(
                            "REB_OUTLIER f={frame} seq={si} none_max={en:.2} reb_max={er:.2} pat0={:?}",
                            game.active_pattern_index()
                                .and_then(|i| game.patterns().get(i))
                                .map(|p| (
                                    p.id,
                                    p.pattern_type,
                                    p.rects.iter().map(|r| r.sh.to_double()).collect::<Vec<_>>()
                                ))
                        );
                    }
                }
            }
            if shown >= limit && rebound_outliers >= 10 {
                break;
            }
        }
        let (action, _) = hnnplan::choose_fast_with_prev(&model, &game, HORIZON, Some(prev_action));
        history = hnnplan::rect_snapshot(&game);
        prev_action = action;
        if game
            .advance_frame_headless(action.mask())
            .map_err(|e| e.to_string())?
            .dead
        {
            break;
        }
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let Some(cmd) = args.get(1).map(String::as_str) else {
        return Err(
            "usage: error_attribution <fidelity-full|shapley|survival-2x2|inspect-residual> ..."
                .into(),
        );
    };
    match cmd {
        "fidelity-full" => run_fidelity_full(&args[2..]),
        "shapley" => run_shapley(&args[2..]),
        "survival-2x2" => run_survival_2x2(&args[2..]),
        "inspect-residual" => run_inspect_residual(&args[2..]),
        other => Err(format!("unknown subcommand: {other}")),
    }
}
