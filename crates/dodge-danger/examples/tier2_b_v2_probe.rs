//! Collect Stage-1 BC / Stage-2 DAgger traces and Stage-3 self-play TD + counterfactual RL data for Tier 2 Arm B v2.
//! Usage:
//!   tier2_b_v2_probe collect-bc TEACHER.json SPAWN_BASE.json OUT.jsonl FIRST_SEED NUM_SEEDS MAX_FRAMES THREADS [--driver DRIVER.json]
//!   tier2_b_v2_probe collect-rl ARM_B.json OUT_DIR FIRST_SEED NUM_SEEDS MAX_FRAMES THREADS

use std::collections::{BTreeSet, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use dodge_core::{Action, NativeConfig, NativeGame};
use dodge_danger::hnnplan::{self, ActionMultiTapFeatures, PhysicsModel, RectSnapshot, TapSample};
use dodge_danger::{observe, start_game};
use serde::Serialize;

const TAP_FRAMES: [u32; 3] = [12, 24, 36];
const ENTITY_RADIUS: f64 = 64.0;
const BC_SAMPLE_STRIDE: u32 = 18;
const BC_PRE_DEATH_RING: usize = 75;
const RL_SAFE_STRIDE: u32 = 24;
const RL_TAIL_WINDOW: u32 = 240;

#[derive(Serialize)]
struct BcRecord {
    seed: u32,
    difficulty: u8,
    frame: u32,
    prev_action: usize,
    teacher_action: usize,
    teacher_costs: [f64; 9],
    pre_death: bool,
    actions: [ActionMultiTapFeatures; 9],
}

#[derive(Serialize)]
struct TdRecord {
    seed: u32,
    difficulty: u8,
    frame: u32,
    hazard: f64,
    time_to_death: Option<u32>,
    taps: Vec<TapSample>,
}

#[derive(Serialize)]
struct CfRecord {
    seed: u32,
    difficulty: u8,
    frame: u32,
    death_frame: u32,
    prev_action: usize,
    chosen_action: usize,
    cf_survival: [u32; 9],
    actions: [ActionMultiTapFeatures; 9],
}

#[derive(Clone)]
struct PendingSnapshot {
    frame: u32,
    game: NativeGame,
    prev_action: Action,
    chosen_idx: usize,
    rect_mem: RectSnapshot,
}

fn action_index(action: Action) -> usize {
    Action::ALL.iter().position(|a| *a == action).unwrap_or(0)
}

fn emit_bc_line(
    teacher: &PhysicsModel,
    spawn_base: &PhysicsModel,
    game: &NativeGame,
    prev_action: Action,
    rect_mem: &RectSnapshot,
    difficulty: u8,
    seed: u32,
    frame: u32,
    pre_death: bool,
) -> Result<String, String> {
    hnnplan::set_history(rect_mem.clone());
    let (teacher_action, teacher_costs) =
        hnnplan::choose_fast_with_prev(teacher, game, 36, Some(prev_action));
    hnnplan::set_history(rect_mem.clone());
    let actions = hnnplan::imagine_deepsets_taps(spawn_base, game, 36, &TAP_FRAMES, ENTITY_RADIUS);
    let rec = BcRecord {
        seed,
        difficulty,
        frame,
        prev_action: action_index(prev_action),
        teacher_action: action_index(teacher_action),
        teacher_costs,
        pre_death,
        actions,
    };
    serde_json::to_string(&rec).map_err(|e| e.to_string())
}

fn run_bc_episode(
    teacher: &PhysicsModel,
    spawn_base: &PhysicsModel,
    driver: &PhysicsModel,
    difficulty: u8,
    seed: u32,
    max_frames: u32,
) -> Result<Vec<String>, String> {
    let mut game = NativeGame::new(NativeConfig {
        seed,
        difficulty,
        patterns_enabled: true,
        powerups_enabled: false,
        ..NativeConfig::new(seed)
    });
    start_game(&mut game)?;
    observe::reset();

    let mut rect_memory = RectSnapshot::new();
    let mut prev_driver = Action::Neutral;
    let mut lines = Vec::with_capacity(256);
    let mut pre_death_ring: VecDeque<(u32, NativeGame, Action, RectSnapshot)> =
        VecDeque::with_capacity(BC_PRE_DEATH_RING + 1);
    let mut died = false;

    for frame in 0..max_frames {
        observe::feed(&game);
        hnnplan::set_history(rect_memory.clone());
        let (driver_action, _) =
            hnnplan::choose_fast_with_prev(driver, &game, 36, Some(prev_driver));

        if frame.is_multiple_of(BC_SAMPLE_STRIDE) {
            lines.push(emit_bc_line(
                teacher,
                spawn_base,
                &game,
                prev_driver,
                &rect_memory,
                difficulty,
                seed,
                frame,
                false,
            )?);
        } else {
            if pre_death_ring.len() == BC_PRE_DEATH_RING {
                pre_death_ring.pop_front();
            }
            pre_death_ring.push_back((frame, game.clone(), prev_driver, rect_memory.clone()));
        }

        rect_memory = hnnplan::rect_snapshot(&game);
        prev_driver = driver_action;

        let res = game
            .advance_frame_headless(driver_action.mask())
            .map_err(|e| format!("D{difficulty} seed {seed} f{frame}: {e}"))?;
        if res.dead {
            died = true;
            break;
        }
    }

    if died {
        for (f, g, prev_a, rmem) in pre_death_ring {
            lines.push(emit_bc_line(
                teacher, spawn_base, &g, prev_a, &rmem, difficulty, seed, f, true,
            )?);
        }
    }

    Ok(lines)
}

fn counterfactual_survival(
    model: &PhysicsModel,
    start_game_state: &NativeGame,
    start_rmem: &RectSnapshot,
    forced_idx: usize,
    horizon: u32,
) -> Result<u32, String> {
    let mut game = start_game_state.clone();
    observe::reset();
    let mut rmem = start_rmem.clone();
    let forced_action = Action::ALL
        .get(forced_idx)
        .copied()
        .unwrap_or(Action::Neutral);
    let mut prev = forced_action;
    let mut survived = 0_u32;

    for step in 0..horizon {
        observe::feed(&game);
        let act = if step < 6 {
            forced_action
        } else {
            hnnplan::set_history(rmem.clone());
            hnnplan::choose_fast_with_prev(model, &game, 36, Some(prev)).0
        };
        rmem = hnnplan::rect_snapshot(&game);
        prev = act;
        let res = game
            .advance_frame_headless(act.mask())
            .map_err(|e| format!("cf step {step}: {e}"))?;
        survived += 1;
        if res.dead {
            break;
        }
    }
    Ok(survived)
}

#[derive(Default)]
struct RlEpisodeOutput {
    died: bool,
    td_lines: Vec<String>,
    cf_lines: Vec<String>,
    cf_actionable: usize,
}

fn run_rl_episode(
    model: &PhysicsModel,
    difficulty: u8,
    seed: u32,
    max_frames: u32,
) -> Result<RlEpisodeOutput, String> {
    let mut game = NativeGame::new(NativeConfig {
        seed,
        difficulty,
        patterns_enabled: true,
        powerups_enabled: false,
        ..NativeConfig::new(seed)
    });
    start_game(&mut game)?;
    observe::reset();

    let mut rect_memory = RectSnapshot::new();
    let mut prev_action = Action::Neutral;
    let mut tail_ring: VecDeque<PendingSnapshot> = VecDeque::with_capacity(96);
    let mut out = RlEpisodeOutput::default();
    let mut death_frame: Option<u32> = None;

    for frame in 0..max_frames {
        observe::feed(&game);
        hnnplan::set_history(rect_memory.clone());
        let (chosen, _) = hnnplan::choose_fast_with_prev(model, &game, 36, Some(prev_action));
        let chosen_idx = action_index(chosen);

        if frame.is_multiple_of(3) {
            tail_ring.push_back(PendingSnapshot {
                frame,
                game: game.clone(),
                prev_action,
                chosen_idx,
                rect_mem: rect_memory.clone(),
            });
            while let Some(front) = tail_ring.front()
                && frame.saturating_sub(front.frame) > RL_TAIL_WINDOW
            {
                let old = tail_ring.pop_front().expect("checked front");
                if old.frame.is_multiple_of(RL_SAFE_STRIDE) {
                    hnnplan::set_history(old.rect_mem);
                    let acts = hnnplan::imagine_deepsets_taps(
                        model,
                        &old.game,
                        36,
                        &TAP_FRAMES,
                        ENTITY_RADIUS,
                    );
                    let rec = TdRecord {
                        seed,
                        difficulty,
                        frame: old.frame,
                        hazard: 0.0,
                        time_to_death: None,
                        taps: acts[old.chosen_idx].taps.clone(),
                    };
                    out.td_lines
                        .push(serde_json::to_string(&rec).map_err(|e| e.to_string())?);
                }
            }
        }

        rect_memory = hnnplan::rect_snapshot(&game);
        prev_action = chosen;

        let res = game
            .advance_frame_headless(chosen.mask())
            .map_err(|e| format!("D{difficulty} seed {seed} f{frame}: {e}"))?;
        if res.dead {
            death_frame = Some(frame);
            break;
        }
    }

    if let Some(t_death) = death_frame {
        out.died = true;
        // 1. Emit dense TD hazard samples across the final 240 frames before death.
        for snap in &tail_ring {
            let dt = t_death.saturating_sub(snap.frame);
            if dt <= RL_TAIL_WINDOW {
                hnnplan::set_history(snap.rect_mem.clone());
                let acts = hnnplan::imagine_deepsets_taps(
                    model,
                    &snap.game,
                    36,
                    &TAP_FRAMES,
                    ENTITY_RADIUS,
                );
                let hazard = 0.985_f64.powi(dt as i32);
                let rec = TdRecord {
                    seed,
                    difficulty,
                    frame: snap.frame,
                    hazard,
                    time_to_death: Some(dt),
                    taps: acts[snap.chosen_idx].taps.clone(),
                };
                out.td_lines
                    .push(serde_json::to_string(&rec).map_err(|e| e.to_string())?);
            }
        }

        // 2. Emit counterfactual death checkpoints near {T-90, T-75, T-60, T-48, T-36, T-24}.
        let mut chosen_frames = BTreeSet::new();
        for offset in [90_u32, 75, 60, 48, 36, 24] {
            let target = t_death.saturating_sub(offset);
            if let Some(best) = tail_ring
                .iter()
                .filter(|s| s.frame >= 10 && !chosen_frames.contains(&s.frame))
                .min_by_key(|s| s.frame.abs_diff(target))
            {
                chosen_frames.insert(best.frame);
            }
        }
        for snap in tail_ring
            .iter()
            .filter(|s| chosen_frames.contains(&s.frame))
        {
            hnnplan::set_history(snap.rect_mem.clone());
            let actions =
                hnnplan::imagine_deepsets_taps(model, &snap.game, 36, &TAP_FRAMES, ENTITY_RADIUS);
            let mut cf_survival = [0_u32; 9];
            for (ai, slot) in cf_survival.iter_mut().enumerate() {
                *slot =
                    counterfactual_survival(model, &snap.game, &snap.rect_mem, ai, RL_TAIL_WINDOW)?;
            }
            let max_cf = cf_survival.iter().copied().max().unwrap_or(0);
            if max_cf >= cf_survival[snap.chosen_idx] + 30 {
                out.cf_actionable += 1;
            }
            let rec = CfRecord {
                seed,
                difficulty,
                frame: snap.frame,
                death_frame: t_death,
                prev_action: action_index(snap.prev_action),
                chosen_action: snap.chosen_idx,
                cf_survival,
                actions,
            };
            out.cf_lines
                .push(serde_json::to_string(&rec).map_err(|e| e.to_string())?);
        }
    } else {
        // Capped cleanly: keep sparse safe samples from remaining tail.
        for snap in &tail_ring {
            if snap.frame.is_multiple_of(RL_SAFE_STRIDE) {
                hnnplan::set_history(snap.rect_mem.clone());
                let acts = hnnplan::imagine_deepsets_taps(
                    model,
                    &snap.game,
                    36,
                    &TAP_FRAMES,
                    ENTITY_RADIUS,
                );
                let rec = TdRecord {
                    seed,
                    difficulty,
                    frame: snap.frame,
                    hazard: 0.0,
                    time_to_death: None,
                    taps: acts[snap.chosen_idx].taps.clone(),
                };
                out.td_lines
                    .push(serde_json::to_string(&rec).map_err(|e| e.to_string())?);
            }
        }
    }

    Ok(out)
}

fn load_model(path: &str) -> Result<PhysicsModel, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    PhysicsModel::from_json(&text)
}

fn parallel_jobs<T: Send>(
    jobs: &[(u8, u32)],
    threads: usize,
    work: impl Fn(u8, u32) -> Result<T, String> + Sync,
) -> Result<Vec<T>, String> {
    let total = jobs.len();
    let next_idx = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<T>>> = (0..total).map(|_| Mutex::new(None)).collect();
    let err_slot: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        return;
                    }
                    let (difficulty, seed) = jobs[idx];
                    match work(difficulty, seed) {
                        Ok(res) => {
                            if let Ok(mut slot) = results[idx].lock() {
                                *slot = Some(res);
                            }
                        }
                        Err(err) => {
                            if let Ok(mut slot) = err_slot.lock() {
                                slot.get_or_insert(err);
                            }
                            return;
                        }
                    }
                }
            });
        }
    });
    if let Ok(mut e) = err_slot.lock()
        && let Some(msg) = e.take()
    {
        return Err(msg);
    }
    let mut out = Vec::with_capacity(total);
    for slot in &results {
        if let Ok(mut guard) = slot.lock()
            && let Some(item) = guard.take()
        {
            out.push(item);
        }
    }
    Ok(out)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let sub = args.get(1).map(String::as_str).unwrap_or("");
    let t0 = Instant::now();

    match sub {
        "collect-bc" => {
            if args.len() < 8 {
                return Err(
                    "usage: tier2_b_v2_probe collect-bc TEACHER.json SPAWN_BASE.json OUT.jsonl FIRST_SEED NUM_SEEDS MAX_FRAMES THREADS [--driver DRIVER.json]"
                        .into(),
                );
            }
            let teacher = load_model(&args[2])?;
            let spawn_base = load_model(&args[3])?;
            let out_path = Path::new(&args[4]);
            let first_seed: u32 = args[5].parse().map_err(|_| "FIRST_SEED")?;
            let num_seeds: u32 = args[6].parse().map_err(|_| "NUM_SEEDS")?;
            let max_frames: u32 = args[7].parse().map_err(|_| "MAX_FRAMES")?;
            let threads: usize = args[8].parse().map_err(|_| "THREADS")?;
            let driver_opt = if args.get(9).map(String::as_str) == Some("--driver") {
                Some(load_model(
                    args.get(10).ok_or("missing path after --driver")?,
                )?)
            } else {
                None
            };
            let driver = driver_opt.as_ref().unwrap_or(&teacher);

            let jobs: Vec<(u8, u32)> = (1_u8..=3)
                .flat_map(|d| (first_seed..first_seed + num_seeds).map(move |s| (d, s)))
                .collect();
            let ep_lines = parallel_jobs(&jobs, threads, |d, s| {
                run_bc_episode(&teacher, &spawn_base, driver, d, s, max_frames)
            })?;

            if let Some(parent) = out_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut w = BufWriter::new(File::create(out_path).map_err(|e| e.to_string())?);
            let mut count = 0_usize;
            for lines in ep_lines {
                for line in lines {
                    writeln!(w, "{line}").map_err(|e| e.to_string())?;
                    count += 1;
                }
            }
            w.flush().map_err(|e| e.to_string())?;
            println!(
                "collect-bc: episodes={} rows={} out={} elapsed={:.1}s",
                jobs.len(),
                count,
                out_path.display(),
                t0.elapsed().as_secs_f64()
            );
            Ok(())
        }
        "collect-rl" => {
            if args.len() < 8 {
                return Err(
                    "usage: tier2_b_v2_probe collect-rl ARM_B.json OUT_DIR FIRST_SEED NUM_SEEDS MAX_FRAMES THREADS"
                        .into(),
                );
            }
            let arm_b = load_model(&args[2])?;
            let out_dir = Path::new(&args[3]);
            let first_seed: u32 = args[4].parse().map_err(|_| "FIRST_SEED")?;
            let num_seeds: u32 = args[5].parse().map_err(|_| "NUM_SEEDS")?;
            let max_frames: u32 = args[6].parse().map_err(|_| "MAX_FRAMES")?;
            let threads: usize = args[7].parse().map_err(|_| "THREADS")?;

            let jobs: Vec<(u8, u32)> = (1_u8..=3)
                .flat_map(|d| (first_seed..first_seed + num_seeds).map(move |s| (d, s)))
                .collect();
            let eps = parallel_jobs(&jobs, threads, |d, s| {
                run_rl_episode(&arm_b, d, s, max_frames)
            })?;

            std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
            let mut td_w = BufWriter::new(
                File::create(out_dir.join("td_samples.jsonl")).map_err(|e| e.to_string())?,
            );
            let mut cf_w = BufWriter::new(
                File::create(out_dir.join("cf_pairs.jsonl")).map_err(|e| e.to_string())?,
            );
            let mut deaths = 0_usize;
            let mut td_count = 0_usize;
            let mut cf_count = 0_usize;
            let mut cf_actionable = 0_usize;
            for ep in eps {
                if ep.died {
                    deaths += 1;
                }
                cf_actionable += ep.cf_actionable;
                for line in ep.td_lines {
                    writeln!(td_w, "{line}").map_err(|e| e.to_string())?;
                    td_count += 1;
                }
                for line in ep.cf_lines {
                    writeln!(cf_w, "{line}").map_err(|e| e.to_string())?;
                    cf_count += 1;
                }
            }
            td_w.flush().map_err(|e| e.to_string())?;
            cf_w.flush().map_err(|e| e.to_string())?;
            println!(
                "collect-rl: episodes={} deaths={} td_samples={} cf_checkpoints={} cf_actionable={} out={} elapsed={:.1}s",
                jobs.len(),
                deaths,
                td_count,
                cf_count,
                cf_actionable,
                out_dir.display(),
                t0.elapsed().as_secs_f64()
            );
            Ok(())
        }
        _ => Err(
            "expected subcommand collect-bc or collect-rl; see usage in tier2_b_v2_probe.rs".into(),
        ),
    }
}
