//! Collect training traces for Tier 2 Arm B (SpawnDensityNet + DeepSetsValueNet) on shared_train_seeds.
//! Usage: tier2_probe TIER1_MODEL.json OUT_DIR FIRST_SEED NUM_SEEDS MAX_FRAMES THREADS

use std::collections::{BTreeSet, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use dodge_core::{Action, EnemySerial, NativeConfig, NativeGame};
use dodge_danger::hnnplan::{self, ActionRolloutFeatures, PhysicsModel, RectSnapshot};
use dodge_danger::{DangerConfig, HeatGoalTracker, lookahead_teacher_costs, observe, start_game};
use serde::Serialize;

#[derive(Serialize)]
struct DecisionRecord {
    seed: u32,
    difficulty: u8,
    frame: u32,
    teacher_action: usize,
    teacher_costs: [f64; 9],
    actions: [ActionRolloutFeatures; 9],
}

#[derive(Default)]
struct EpisodeOutput {
    spawn_rows: String,
    decision_lines: Vec<String>,
}

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn rand_0_128(state: &mut u64) -> f64 {
    let u = (lcg_next(state) >> 11) as f64 / (1u64 << 53) as f64;
    u * 128.0
}

fn action_index(action: Action) -> usize {
    Action::ALL.iter().position(|a| *a == action).unwrap_or(0)
}

fn record_snapshot(
    model: &PhysicsModel,
    game: &NativeGame,
    goal: (f64, f64),
    config: &DangerConfig,
    prev_teacher: Action,
    rect_mem: RectSnapshot,
    difficulty: u8,
    seed: u32,
    frame: u32,
) -> Result<String, String> {
    let (teacher_action, teacher_costs) =
        lookahead_teacher_costs(game, goal, config, prev_teacher)?;
    hnnplan::set_history(rect_mem);
    let actions = hnnplan::imagine_deepsets_actions(model, game, 36);
    let rec = DecisionRecord {
        seed,
        difficulty,
        frame,
        teacher_action: action_index(teacher_action),
        teacher_costs,
        actions,
    };
    serde_json::to_string(&rec).map_err(|e| e.to_string())
}

fn run_probe_episode(
    model: &PhysicsModel,
    difficulty: u8,
    seed: u32,
    max_frames: u32,
) -> Result<EpisodeOutput, String> {
    let lookahead_driven = seed.is_multiple_of(2);
    let mut game = NativeGame::new(NativeConfig {
        seed,
        difficulty,
        patterns_enabled: true,
        powerups_enabled: false,
        ..NativeConfig::new(seed)
    });
    start_game(&mut game)?;
    observe::reset();

    let cfg = DangerConfig {
        seed,
        difficulty,
        max_frames,
        horizon: 36,
        grid: 40,
        goal_every: 8,
        patterns: true,
        powerups: false,
        ..DangerConfig::default()
    };
    let mut goal_tracker = HeatGoalTracker::new();
    let mut rect_memory = RectSnapshot::new();
    let mut prev_driver = Action::Neutral;
    let mut prev_teacher = Action::Neutral;

    let mut seen_serials: BTreeSet<EnemySerial> = game
        .enemy_serials()
        .map(|s| s.iter().copied().collect())
        .unwrap_or_default();
    let mut rng_state = (u64::from(seed) << 32) ^ (u64::from(difficulty) * 0x9E37_79B9_7F4A_7C15);

    let mut spawn_rows = String::with_capacity(64 * 1024);
    let mut decision_lines = Vec::with_capacity(256);
    let mut pre_death_ring: VecDeque<(u32, NativeGame, (f64, f64), Action, RectSnapshot)> =
        VecDeque::with_capacity(91);

    let mut died = false;
    for frame in 0..max_frames {
        let goal = goal_tracker.update(&game, frame, &cfg);
        let (driver_action, teacher_action_opt, teacher_costs_opt) = if lookahead_driven {
            let (ta, tc) = lookahead_teacher_costs(&game, goal, &cfg, prev_teacher)?;
            (ta, Some(ta), Some(tc))
        } else {
            hnnplan::set_history(rect_memory.clone());
            let (ha, _) = hnnplan::choose_fast_with_prev(model, &game, 36, Some(prev_driver));
            (ha, None, None)
        };

        let next_rect_memory = hnnplan::rect_snapshot(&game);
        let next_prev_teacher = teacher_action_opt.unwrap_or(prev_teacher);

        if frame % 20 == 0 {
            if let (Some(ta), Some(tc)) = (teacher_action_opt, teacher_costs_opt) {
                hnnplan::set_history(rect_memory.clone());
                let actions = hnnplan::imagine_deepsets_actions(model, &game, 36);
                let rec = DecisionRecord {
                    seed,
                    difficulty,
                    frame,
                    teacher_action: action_index(ta),
                    teacher_costs: tc,
                    actions,
                };
                decision_lines.push(serde_json::to_string(&rec).map_err(|e| e.to_string())?);
            } else {
                decision_lines.push(record_snapshot(
                    model,
                    &game,
                    goal,
                    &cfg,
                    prev_teacher,
                    rect_memory.clone(),
                    difficulty,
                    seed,
                    frame,
                )?);
            }
        } else {
            if pre_death_ring.len() == 90 {
                pre_death_ring.pop_front();
            }
            pre_death_ring.push_back((
                frame,
                game.clone(),
                goal,
                prev_teacher,
                rect_memory.clone(),
            ));
        }

        rect_memory = next_rect_memory;
        prev_driver = driver_action;
        prev_teacher = next_prev_teacher;

        let res = game
            .advance_frame_headless(driver_action.mask())
            .map_err(|e| format!("D{difficulty} seed {seed} f{frame}: {e}"))?;

        let rect_count = hnnplan::rect_snapshot(&game).len();
        if let Some(serials) = game.enemy_serials() {
            for (serial, enemy) in serials.iter().zip(game.enemies()) {
                if seen_serials.insert(*serial) && enemy.personality >= 0 && enemy.personality < 2 {
                    use std::fmt::Write as _;
                    let _ = writeln!(
                        spawn_rows,
                        "{seed},{difficulty},{rect_count},{:.3},{:.3},1",
                        enemy.x.to_double(),
                        enemy.y.to_double()
                    );
                }
            }
        }
        for _ in 0..4 {
            use std::fmt::Write as _;
            let rx = rand_0_128(&mut rng_state);
            let ry = rand_0_128(&mut rng_state);
            let _ = writeln!(
                spawn_rows,
                "{seed},{difficulty},{rect_count},{rx:.3},{ry:.3},0"
            );
        }

        if res.dead {
            died = true;
            break;
        }
    }

    if died {
        for (f, g, goal, prev_t, rmem) in pre_death_ring {
            decision_lines.push(record_snapshot(
                model, &g, goal, &cfg, prev_t, rmem, difficulty, seed, f,
            )?);
        }
    }

    Ok(EpisodeOutput {
        spawn_rows,
        decision_lines,
    })
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 7 {
        return Err(
            "usage: tier2_probe TIER1_MODEL.json OUT_DIR FIRST_SEED NUM_SEEDS MAX_FRAMES THREADS"
                .into(),
        );
    }
    let model_text = std::fs::read_to_string(&args[1]).map_err(|e| e.to_string())?;
    let model = PhysicsModel::from_json(&model_text)?;
    let out_dir = Path::new(&args[2]);
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let first_seed: u32 = args[3].parse().map_err(|_| "FIRST_SEED")?;
    let num_seeds: u32 = args[4].parse().map_err(|_| "NUM_SEEDS")?;
    let max_frames: u32 = args[5].parse().map_err(|_| "MAX_FRAMES")?;
    let threads: usize = args[6].parse().map_err(|_| "THREADS")?;

    let jobs: Vec<(u8, u32)> = (1_u8..=3)
        .flat_map(|d| (first_seed..first_seed + num_seeds).map(move |s| (d, s)))
        .collect();
    let total = jobs.len();
    let next_idx = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<EpisodeOutput>>> = (0..total).map(|_| Mutex::new(None)).collect();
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
                    match run_probe_episode(&model, difficulty, seed, max_frames) {
                        Ok(out) => {
                            if let Ok(mut slot) = results[idx].lock() {
                                *slot = Some(out);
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

    let mut spawn_w =
        BufWriter::new(File::create(out_dir.join("spawn_samples.csv")).map_err(|e| e.to_string())?);
    writeln!(spawn_w, "seed,difficulty,rect_count,x,y,spawned").map_err(|e| e.to_string())?;
    let mut dec_w = BufWriter::new(
        File::create(out_dir.join("deepsets_decisions.jsonl")).map_err(|e| e.to_string())?,
    );

    let mut n_dec = 0_usize;
    let mut n_sp = 0_usize;
    for slot in &results {
        if let Ok(mut guard) = slot.lock()
            && let Some(ep) = guard.take()
        {
            spawn_w
                .write_all(ep.spawn_rows.as_bytes())
                .map_err(|e| e.to_string())?;
            n_sp += ep.spawn_rows.bytes().filter(|&b| b == b'\n').count();
            for line in &ep.decision_lines {
                writeln!(dec_w, "{line}").map_err(|e| e.to_string())?;
                n_dec += 1;
            }
        }
    }
    spawn_w.flush().map_err(|e| e.to_string())?;
    dec_w.flush().map_err(|e| e.to_string())?;
    println!(
        "wrote {n_sp} spawn_samples rows and {n_dec} deepsets_decisions rows to {}",
        out_dir.display()
    );
    Ok(())
}
