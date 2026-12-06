//! Collect black-box observation traces on disjoint seeds for training Tier 1 MLPs.
//! Usage: tier1_probe MODEL.json OUT_DIR FIRST_SEED NUM_SEEDS SHORT_FRAMES REBOUND_FRAMES

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use dodge_core::{Action, NativeConfig, NativeGame};
use dodge_danger::{hnnplan, start_game};

#[derive(Clone, Copy)]
struct SnapEnemy {
    x: f64,
    y: f64,
    vx: f64,
    vy: f64,
    size: f64,
    kind: usize,
    personality: i8,
    rate: f64,
    inside: bool,
    is_dying: bool,
    isizing: bool,
}

fn action_dir(action: Action) -> (f64, f64) {
    match action {
        Action::Neutral => (0.0, 0.0),
        Action::Left => (-1.0, 0.0),
        Action::Right => (1.0, 0.0),
        Action::Up => (0.0, -1.0),
        Action::Down => (0.0, 1.0),
        Action::UpLeft => (-1.0, -1.0),
        Action::UpRight => (1.0, -1.0),
        Action::DownLeft => (-1.0, 1.0),
        Action::DownRight => (1.0, 1.0),
    }
}

fn snapshot_enemies(game: &NativeGame) -> Vec<SnapEnemy> {
    let view = game.privileged_view();
    let step = view.speed.to_double() * view.freeze_rate.to_double();
    game.enemies()
        .iter()
        .filter(|enemy| enemy.personality < 2)
        .map(|enemy| SnapEnemy {
            x: enemy.x.to_double(),
            y: enemy.y.to_double(),
            vx: enemy.vx.to_double(),
            vy: enemy.vy.to_double(),
            size: enemy.size.to_double(),
            kind: usize::from(enemy.personality == 1),
            personality: enemy.personality,
            rate: step * enemy.speed.to_double(),
            inside: enemy.inside,
            is_dying: enemy.is_dying,
            isizing: enemy.isizing,
        })
        .collect()
}

fn match_enemies(before: &[SnapEnemy], after: &[SnapEnemy]) -> Vec<Option<usize>> {
    let mut used = vec![false; after.len()];
    let mut matched = vec![None; before.len()];
    for (i, b) in before.iter().enumerate() {
        let mut best: Option<(f64, usize)> = None;
        for (j, a) in after.iter().enumerate() {
            if used.get(j).copied().unwrap_or(true) || a.personality != b.personality {
                continue;
            }
            let dist = if b.personality == -1 {
                let cx_b = b.x + b.size * 0.5;
                let cy_b = b.y + b.size * 0.5;
                let cx_a = a.x + a.size * 0.5;
                let cy_a = a.y + a.size * 0.5;
                (cx_b - cx_a).hypot(cy_b - cy_a)
            } else {
                let gx = b.x + b.vx * b.rate;
                let gy = b.y + b.vy * b.rate;
                (gx - a.x).hypot(gy - a.y).min((b.x - a.x).hypot(b.y - a.y))
            };
            let limit = if b.personality == -1 { 4.5 } else { 9.0 };
            if dist <= limit && best.is_none_or(|(bd, _)| dist < bd) {
                best = Some((dist, j));
            }
        }
        if let Some((_, j)) = best
            && let Some(slot) = used.get_mut(j)
        {
            *slot = true;
            if let Some(m) = matched.get_mut(i) {
                *m = Some(j);
            }
        }
    }
    matched
}

fn near_wall(e: &SnapEnemy) -> bool {
    e.x <= 4.0 || e.x + e.size >= 124.0 || e.y <= 4.0 || e.y + e.size >= 124.0
}

fn write_player_row(
    w: &mut BufWriter<File>,
    seed: u32,
    before: &dodge_core::PlayerState,
    after: &dodge_core::PlayerState,
    ax: f64,
    ay: f64,
) -> Result<(), String> {
    writeln!(
        w,
        "{seed},{:.6},{:.6},{:.6},{:.6},{ax:.1},{ay:.1},{:.6},{:.6},{:.6},{:.6}",
        before.x.to_double(),
        before.y.to_double(),
        before.vx.to_double(),
        before.vy.to_double(),
        after.x.to_double(),
        after.y.to_double(),
        after.vx.to_double(),
        after.vy.to_double(),
    )
    .map_err(|e| e.to_string())
}

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn dir_to_action(dx: i32, dy: i32) -> Action {
    match (dx.clamp(-1, 1), dy.clamp(-1, 1)) {
        (-1, 0) => Action::Left,
        (1, 0) => Action::Right,
        (0, -1) => Action::Up,
        (0, 1) => Action::Down,
        (-1, -1) => Action::UpLeft,
        (1, -1) => Action::UpRight,
        (-1, 1) => Action::DownLeft,
        (1, 1) => Action::DownRight,
        _ => Action::Neutral,
    }
}

fn rect_overlaps(e: &SnapEnemy, vx_pre: f64, vy_pre: f64, rect: &[f64; 6]) -> bool {
    let (rx, ry, rw, rh) = (rect[0], rect[1], rect[2], rect[3]);
    e.x + vx_pre < rx + rw && e.x + e.size > rx && e.y + e.size > ry && e.y + vy_pre < ry + rh
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 7 {
        return Err(
            "usage: tier1_probe MODEL.json OUT_DIR FIRST_SEED NUM_SEEDS SHORT_FRAMES REBOUND_FRAMES"
                .into(),
        );
    }
    let model_text = std::fs::read_to_string(&args[1]).map_err(|e| e.to_string())?;
    let model = hnnplan::PhysicsModel::from_json(&model_text)?;
    hnnplan::install(model.clone())?;

    let out_dir = Path::new(&args[2]);
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let first_seed: u32 = args[3].parse().map_err(|_| "first_seed")?;
    let num_seeds: u32 = args[4].parse().map_err(|_| "num_seeds")?;
    let short_frames: u32 = args[5].parse().map_err(|_| "short_frames")?;
    let rebound_frames: u32 = args[6].parse().map_err(|_| "rebound_frames")?;

    let mut player_w =
        BufWriter::new(File::create(out_dir.join("player.csv")).map_err(|e| e.to_string())?);
    let mut kami_w =
        BufWriter::new(File::create(out_dir.join("kamikaze_rate.csv")).map_err(|e| e.to_string())?);
    let mut rebound_w =
        BufWriter::new(File::create(out_dir.join("rebound.csv")).map_err(|e| e.to_string())?);
    let mut lifecycle_w =
        BufWriter::new(File::create(out_dir.join("lifecycle.csv")).map_err(|e| e.to_string())?);
    let mut rects_w =
        BufWriter::new(File::create(out_dir.join("rects.csv")).map_err(|e| e.to_string())?);

    writeln!(
        player_w,
        "seed,px,py,pvx,pvy,ax,ay,px_next,py_next,pvx_next,pvy_next"
    )
    .map_err(|e| e.to_string())?;
    writeln!(kami_w, "seed,dx,dy,dist,rate,global_rate,rate_next").map_err(|e| e.to_string())?;
    writeln!(
        rebound_w,
        "seed,f0,f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13,f14,f15,f16,f17,dvx,dvy"
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        lifecycle_w,
        "seed,size,growing,dying,delay,kind,blast,pair_collided,rect_lethal_ov,delta_size,next_growing,next_alive,next_dying,next_delay,spawn_blast"
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        rects_w,
        "seed,x,y,w,h,vx,vy,vw,vh,progress,trend,moving,lethal_age,osc_w,osc_h,dvx,dvy,dvw,dvh,dprogress,is_lethal"
    )
    .map_err(|e| e.to_string())?;

    // Exploratory wall-hugging schedule in D1..D3 so player walls and corners are densely sampled.
    let wall_schedule = [
        (Action::Left, 45_u32),
        (Action::Up, 45),
        (Action::Right, 55),
        (Action::Down, 55),
        (Action::UpLeft, 45),
        (Action::DownRight, 45),
        (Action::DownLeft, 45),
        (Action::UpRight, 45),
        (Action::Neutral, 15),
    ];
    for difficulty in 1_u8..=3 {
        for seed in first_seed..first_seed + num_seeds {
            let mut game = NativeGame::new(NativeConfig {
                seed,
                difficulty,
                patterns_enabled: true,
                powerups_enabled: false,
                ..NativeConfig::new(seed)
            });
            start_game(&mut game)?;
            let mut sched_idx = (seed as usize + usize::from(difficulty)) % wall_schedule.len();
            let mut hold_left = 0_u32;
            for _ in 0..800_u32 {
                if hold_left == 0 {
                    sched_idx = (sched_idx + 1) % wall_schedule.len();
                    hold_left = wall_schedule.get(sched_idx).map_or(20, |(_, d)| *d);
                }
                hold_left -= 1;
                let action = wall_schedule
                    .get(sched_idx)
                    .map_or(Action::Neutral, |(a, _)| *a);
                let (ax, ay) = action_dir(action);
                let p_before = game.player();
                let res = game
                    .advance_frame_headless(action.mask())
                    .map_err(|e| e.to_string())?;
                if res.dead {
                    break;
                }
                let p_after = game.player();
                write_player_row(&mut player_w, seed, &p_before, &p_after, ax, ay)?;
            }
        }
    }

    // Second D1 exploratory pass: random action bursts interspersed with Neutral coasting and wall reversals.
    for seed in first_seed..first_seed + num_seeds {
        let mut game = NativeGame::new(NativeConfig {
            seed,
            difficulty: 1,
            patterns_enabled: true,
            powerups_enabled: false,
            ..NativeConfig::new(seed)
        });
        start_game(&mut game)?;
        let mut rng = u64::from(seed).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678;
        let mut cur_action = Action::Neutral;
        let mut burst_left = 0_u32;
        let mut want_neutral = false;
        for _ in 0..700_u32 {
            if burst_left == 0 {
                if want_neutral {
                    cur_action = Action::Neutral;
                    burst_left = 1 + (lcg_next(&mut rng) % 12) as u32;
                    want_neutral = false;
                } else {
                    let p = game.player();
                    let (px, py) = (p.x.to_double(), p.y.to_double());
                    let (vx, vy) = (p.vx.to_double(), p.vy.to_double());
                    if (px <= 10.0 || px >= 117.0 || py <= 10.0 || py >= 117.0)
                        && (lcg_next(&mut rng) % 2 == 0)
                    {
                        let rx = if vx.abs() > 0.2 {
                            -vx.signum() as i32
                        } else if px < 64.0 {
                            1
                        } else {
                            -1
                        };
                        let ry = if vy.abs() > 0.2 {
                            -vy.signum() as i32
                        } else if py < 64.0 {
                            1
                        } else {
                            -1
                        };
                        cur_action = dir_to_action(rx, ry);
                    } else {
                        let idx = (lcg_next(&mut rng) % 8) as usize + 1;
                        cur_action = Action::ALL.get(idx).copied().unwrap_or(Action::Right);
                    }
                    burst_left = 1 + (lcg_next(&mut rng) % 10) as u32;
                    want_neutral = lcg_next(&mut rng) % 2 == 0;
                }
            }
            burst_left -= 1;
            let (ax, ay) = action_dir(cur_action);
            let p_before = game.player();
            let res = game
                .advance_frame_headless(cur_action.mask())
                .map_err(|e| e.to_string())?;
            if res.dead {
                break;
            }
            let p_after = game.player();
            write_player_row(&mut player_w, seed, &p_before, &p_after, ax, ay)?;
        }
    }

    let mut delayed_pairs: Vec<(u32, f64, usize)> = Vec::new();
    let mut wall_bounces = [0_usize; 4];

    for difficulty in 1_u8..=3 {
        for seed in first_seed..first_seed + num_seeds {
            let mut game = NativeGame::new(NativeConfig {
                seed,
                difficulty,
                patterns_enabled: true,
                powerups_enabled: false,
                ..NativeConfig::new(seed)
            });
            start_game(&mut game)?;
            hnnplan::set_history(Vec::new());
            let mut prev_rects: Option<hnnplan::RectSnapshot> = None;
            let mut prev_rect_deltas: Vec<[f64; 2]> = Vec::new();
            let mut prev_rect_ages: Vec<Option<u32>> = Vec::new();
            let mut rect_consec = false;

            for frame in 0..rebound_frames {
                let cur_rects = hnnplan::rect_snapshot(&game);
                if let Some(prev) = &prev_rects {
                    hnnplan::set_history(prev.clone());
                } else {
                    hnnplan::set_history(Vec::new());
                }
                let (action, _) = hnnplan::choose(&model, &game, 36);
                let (ax, ay) = action_dir(action);

                let p_before = game.player();
                let px = p_before.x.to_double();
                let py = p_before.y.to_double();
                let view_before = game.privileged_view();
                let game_speed = view_before.speed.to_double();
                let global_rate = game_speed * view_before.freeze_rate.to_double();
                let before_enemies = snapshot_enemies(&game);

                let res = game
                    .advance_frame_headless(action.mask())
                    .map_err(|e| e.to_string())?;
                if res.dead {
                    break;
                }

                let p_after = game.player();
                let after_enemies = snapshot_enemies(&game);
                let after_rects = hnnplan::rect_snapshot(&game);
                let view_after = game.privileged_view();
                let global_after =
                    view_after.speed.to_double() * view_after.freeze_rate.to_double();

                // 1. Player gameplay trace (keep all boundary rows, subsample interior).
                if frame < short_frames {
                    let (bpx, bpy) = (p_before.x.to_double(), p_before.y.to_double());
                    let boundary = bpx <= 5.0 || bpx >= 122.0 || bpy <= 5.0 || bpy >= 122.0;
                    if boundary || frame % 2 == 0 {
                        write_player_row(&mut player_w, seed, &p_before, &p_after, ax, ay)?;
                    }
                }

                let matched = match_enemies(&before_enemies, &after_enemies);

                // 2. Kamikaze rate trace.
                if frame < short_frames && global_rate > 1e-6 && global_after > 1e-6 {
                    for (i, b) in before_enemies.iter().enumerate() {
                        if b.personality != 1 || b.is_dying {
                            continue;
                        }
                        if let Some(j) = matched.get(i).and_then(|v| *v)
                            && let Some(a) = after_enemies.get(j)
                        {
                            let dx = (b.x - px).abs();
                            let dy = (b.y - py).abs();
                            let dist = dx.hypot(dy);
                            writeln!(
                                kami_w,
                                "{seed},{dx:.6},{dy:.6},{dist:.6},{:.6},{global_rate:.6},{:.6}",
                                b.rate, a.rate
                            )
                            .map_err(|e| e.to_string())?;
                        }
                    }
                }

                // 3. Rebound trace across full REBOUND_FRAMES.
                let lethal_rects: Vec<&[f64; 6]> = cur_rects
                    .iter()
                    .filter(|r| r[5] > 0.5 || r[4] >= 1.999)
                    .collect();
                for (i, b) in before_enemies.iter().enumerate() {
                    if b.is_dying {
                        continue;
                    }
                    let Some(j) = matched.get(i).and_then(|v| *v) else {
                        continue;
                    };
                    let Some(a) = after_enemies.get(j) else {
                        continue;
                    };
                    if a.is_dying {
                        continue;
                    }
                    let (vx_pre, vy_pre) = if b.personality == -1 {
                        let g = model.gamma_val();
                        (b.vx - g * b.vx, b.vy - g * b.vy)
                    } else {
                        let (fx, fy) = model.eval_force(b.x - px, b.y - py, b.kind);
                        let g = model.gamma_val();
                        (b.vx + fx - g * b.vx, b.vy + fy - g * b.vy)
                    };
                    let ov_rects: Vec<&&[f64; 6]> = lethal_rects
                        .iter()
                        .filter(|r| rect_overlaps(b, vx_pre, vy_pre, r))
                        .collect();
                    let wall_zone = b.personality >= 0 && b.inside && near_wall(b);
                    let feat = if let (Some(&r), 1, false) =
                        (ov_rects.first(), ov_rects.len(), wall_zone)
                    {
                        Some(hnnplan::rebound_input(
                            [b.x, b.y, vx_pre, vy_pre, b.size],
                            b.inside,
                            Some([r[0], r[1], r[2], r[3], r[5], r[4]]),
                            game_speed,
                            difficulty,
                        ))
                    } else if ov_rects.is_empty() && wall_zone {
                        let dv = (a.vx - vx_pre).hypot(a.vy - vy_pre);
                        if dv > 0.05 {
                            if b.x <= 4.0 {
                                wall_bounces[0] += 1;
                            }
                            if b.x + b.size >= 124.0 {
                                wall_bounces[1] += 1;
                            }
                            if b.y <= 4.0 {
                                wall_bounces[2] += 1;
                            }
                            if b.y + b.size >= 124.0 {
                                wall_bounces[3] += 1;
                            }
                        }
                        if dv > 0.05 || frame.is_multiple_of(5) {
                            Some(hnnplan::rebound_input(
                                [b.x, b.y, vx_pre, vy_pre, b.size],
                                b.inside,
                                None,
                                game_speed,
                                difficulty,
                            ))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(f) = feat {
                        let dvx = a.vx - vx_pre;
                        let dvy = a.vy - vy_pre;
                        writeln!(
                            rebound_w,
                            "{seed},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{dvx:.6},{dvy:.6}",
                            f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11], f[12], f[13], f[14], f[15], f[16], f[17],
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }

                // 4. Lifecycle trace (blasts, kamikaze deaths, static-rect dying, pair collision delay).
                if frame < short_frames {
                    let matched_after: Vec<bool> = {
                        let mut flags = vec![false; after_enemies.len()];
                        for m in matched.iter().flatten() {
                            if let Some(slot) = flags.get_mut(*m) {
                                *slot = true;
                            }
                        }
                        flags
                    };
                    let mut pair_flags = vec![false; before_enemies.len()];
                    for i in 0..before_enemies.len() {
                        for j in (i + 1)..before_enemies.len() {
                            let (ea, eb) = (&before_enemies[i], &before_enemies[j]);
                            if ea.personality < 0
                                || eb.personality < 0
                                || ea.is_dying
                                || eb.is_dying
                            {
                                continue;
                            }
                            if model.eval_pair_collision(
                                [ea.x, ea.y, ea.vx, ea.vy, ea.size, ea.kind as f64, ea.rate],
                                [eb.x, eb.y, eb.vx, eb.vy, eb.size, eb.kind as f64, eb.rate],
                            ) {
                                if let Some(s) = pair_flags.get_mut(i) {
                                    *s = true;
                                }
                                if let Some(s) = pair_flags.get_mut(j) {
                                    *s = true;
                                }
                            }
                        }
                    }

                    // Static rects that just reached lethal threshold on this frame.
                    let newly_lethal_static: Vec<&[f64; 6]> = if let Some(prev) = &prev_rects
                        && prev.len() == cur_rects.len()
                    {
                        cur_rects
                            .iter()
                            .zip(prev.iter())
                            .filter_map(|(c, p)| {
                                if c[5] < 0.5 && c[4] >= 1.999 && p[4] < 1.999 {
                                    Some(c)
                                } else {
                                    None
                                }
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };

                    for (i, b) in before_enemies.iter().enumerate() {
                        if b.personality == -1 {
                            let growing = i32::from(b.isizing);
                            if let Some(j) = matched.get(i).and_then(|v| *v)
                                && let Some(a) = after_enemies.get(j)
                            {
                                let dsize = a.size - b.size;
                                let next_grow = i32::from(a.isizing);
                                writeln!(
                                    lifecycle_w,
                                    "{seed},{:.4},{growing},0,0,0,1,0,0,{dsize:.4},{next_grow},1,0,0,0",
                                    b.size
                                )
                                .map_err(|e| e.to_string())?;
                            } else if !b.isizing && b.size <= 1.5 {
                                writeln!(
                                    lifecycle_w,
                                    "{seed},{:.4},0,0,0,0,1,0,0,{:.4},0,0,0,0,0",
                                    b.size, -b.size
                                )
                                .map_err(|e| e.to_string())?;
                            }
                        } else if b.is_dying {
                            if matched.get(i).and_then(|v| *v).is_none() {
                                if b.kind == 1 {
                                    let cx = b.x + b.size * 0.5;
                                    let cy = b.y + b.size * 0.5;
                                    let new_blast = after_enemies
                                        .iter()
                                        .enumerate()
                                        .find(|(j, a)| {
                                            !matched_after.get(*j).copied().unwrap_or(true)
                                                && a.personality == -1
                                                && ((a.x + a.size * 0.5) - cx)
                                                    .hypot((a.y + a.size * 0.5) - cy)
                                                    < 5.0
                                        })
                                        .map(|(_, a)| a.size);
                                    if let Some(init_size) = new_blast {
                                        writeln!(
                                            lifecycle_w,
                                            "{seed},{:.4},0,1,0,1,0,0,0,{init_size:.4},1,0,0,0,1",
                                            b.size
                                        )
                                        .map_err(|e| e.to_string())?;
                                    }
                                } else {
                                    writeln!(
                                        lifecycle_w,
                                        "{seed},{:.4},0,1,0,0,0,0,0,0.0,0,0,0,0,0",
                                        b.size
                                    )
                                    .map_err(|e| e.to_string())?;
                                }
                            }
                        } else {
                            let pair_col = pair_flags.get(i).copied().unwrap_or(false);
                            let rect_ov = newly_lethal_static.iter().any(|r| {
                                b.x + b.size > r[0]
                                    && b.y + b.size > r[1]
                                    && b.x < r[0] + r[2]
                                    && b.y < r[1] + r[3]
                            });
                            if let Some(j) = matched.get(i).and_then(|v| *v)
                                && let Some(a) = after_enemies.get(j)
                            {
                                if pair_col && !rect_ov {
                                    writeln!(
                                        lifecycle_w,
                                        "{seed},{:.4},0,0,0,{},0,1,0,0.0,0,1,1,1,0",
                                        b.size, b.kind
                                    )
                                    .map_err(|e| e.to_string())?;
                                    delayed_pairs.push((seed, b.size, b.kind));
                                } else if rect_ov && a.is_dying {
                                    writeln!(
                                        lifecycle_w,
                                        "{seed},{:.4},0,0,0,{},0,0,1,0.0,0,1,1,0,0",
                                        b.size, b.kind
                                    )
                                    .map_err(|e| e.to_string())?;
                                } else if !a.is_dying
                                    && !pair_col
                                    && !rect_ov
                                    && frame % 12 == 0
                                    && i == 0
                                {
                                    writeln!(
                                        lifecycle_w,
                                        "{seed},{:.4},0,0,0,{},0,0,0,0.0,0,1,0,0,0",
                                        b.size, b.kind
                                    )
                                    .map_err(|e| e.to_string())?;
                                }
                            }
                        }
                    }
                }

                // 5. Pattern rectangle consecutive triples (prev -> cur -> after), tracking lethal_age & oscillation.
                let known_prev = prev_rects
                    .as_ref()
                    .is_some_and(|p| p.len() == cur_rects.len());
                let cur_deltas: Vec<[f64; 2]> = if let Some(prev) = &prev_rects
                    && known_prev
                {
                    cur_rects
                        .iter()
                        .zip(prev.iter())
                        .map(|(c, p)| [c[2] - p[2], c[3] - p[3]])
                        .collect()
                } else {
                    vec![[0.0, 0.0]; cur_rects.len()]
                };
                let cur_osc: Vec<[bool; 2]> = cur_deltas
                    .iter()
                    .enumerate()
                    .map(|(idx, delta)| {
                        let old = prev_rect_deltas.get(idx).copied().unwrap_or([0.0, 0.0]);
                        std::array::from_fn(|axis| {
                            rect_consec
                                && delta[axis].abs() > 0.05
                                && (old[axis] + delta[axis]).abs() < 0.001
                        })
                    })
                    .collect();
                let cur_ages: Vec<Option<u32>> = if let Some(prev) = &prev_rects
                    && known_prev
                {
                    cur_rects
                        .iter()
                        .zip(prev.iter())
                        .enumerate()
                        .map(|(idx, (c, p))| {
                            if c[5] > 0.5 || c[4] < 1.999 || p[..4] != c[..4] {
                                return None;
                            }
                            if p[4] < 1.999 {
                                return Some(1);
                            }
                            if rect_consec {
                                prev_rect_ages
                                    .get(idx)
                                    .copied()
                                    .flatten()
                                    .map(|age| age + 1)
                            } else {
                                None
                            }
                        })
                        .collect()
                } else {
                    vec![None; cur_rects.len()]
                };

                if frame < 8000
                    && let Some(prev) = &prev_rects
                    && prev.len() == cur_rects.len()
                    && cur_rects.len() == after_rects.len()
                {
                    for (idx, ((p, c), n)) in prev
                        .iter()
                        .zip(cur_rects.iter())
                        .zip(after_rects.iter())
                        .enumerate()
                    {
                        let moving = c[5] > 0.5;
                        let static_interesting = !moving
                            && (c[4] >= 1.85
                                || (c[4] - p[4]) < -1e-3
                                || (n[4] - c[4]).abs() > 1e-4);
                        if frame >= short_frames && !moving && !static_interesting {
                            continue;
                        }
                        let vx = c[0] - p[0];
                        let vy = c[1] - p[1];
                        let vw = c[2] - p[2];
                        let vh = c[3] - p[3];
                        let change = c[4] - p[4];
                        let trend = if change > 1e-3 {
                            1.0
                        } else if change < -1e-3 {
                            -1.0
                        } else {
                            0.0
                        };
                        let vx_next = n[0] - c[0];
                        let vy_next = n[1] - c[1];
                        let vw_next = n[2] - c[2];
                        let vh_next = n[3] - c[3];
                        let dvx = vx_next - vx;
                        let dvy = vy_next - vy;
                        let dvw = vw_next - vw;
                        let dvh = vh_next - vh;
                        let dprogress = n[4] - c[4];
                        let lethal_age = cur_ages.get(idx).copied().flatten().unwrap_or(0);
                        let osc = cur_osc.get(idx).copied().unwrap_or([false, false]);
                        let is_lethal = i32::from(moving || n[4] >= 2.0 - 1e-6);
                        writeln!(
                            rects_w,
                            "{seed},{:.6},{:.6},{:.6},{:.6},{vx:.6},{vy:.6},{vw:.6},{vh:.6},{:.6},{trend:.1},{},{lethal_age},{},{},{dvx:.6},{dvy:.6},{dvw:.6},{dvh:.6},{dprogress:.6},{is_lethal}",
                            c[0],
                            c[1],
                            c[2],
                            c[3],
                            c[4],
                            i32::from(moving),
                            i32::from(osc[0]),
                            i32::from(osc[1]),
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }

                prev_rect_deltas = cur_deltas;
                prev_rect_ages = cur_ages;
                rect_consec = !cur_rects.is_empty();
                prev_rects = Some(cur_rects);
            }
        }
    }

    for (seed, size, kind) in delayed_pairs {
        writeln!(
            lifecycle_w,
            "{seed},{size:.4},0,1,1,{kind},0,0,0,0.0,0,1,1,0,0"
        )
        .map_err(|e| e.to_string())?;
    }

    player_w.flush().map_err(|e| e.to_string())?;
    kami_w.flush().map_err(|e| e.to_string())?;
    rebound_w.flush().map_err(|e| e.to_string())?;
    lifecycle_w.flush().map_err(|e| e.to_string())?;
    rects_w.flush().map_err(|e| e.to_string())?;
    println!(
        "wrote Tier 1 traces to {} (wall bounces L/R/T/B: {:?})",
        out_dir.display(),
        wall_bounces
    );
    Ok(())
}
