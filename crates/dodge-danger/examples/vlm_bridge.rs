//! Stdio JSON-lines interactive simulator for evaluating Python visual policies on dodge-core.
//!
//! Commands (one JSON object per line on stdin):
//!   {"cmd":"reset","seed":31001,"difficulty":2,"patterns":true,"powerups":false,"query_exact":false}
//!   {"cmd":"step","action":0,"repeat":1,"query_exact":false}
//!   {"cmd":"query_exact","horizon":36}
//!   {"cmd":"quit"}

use std::io::{self, BufRead, BufWriter, Write};

use dodge_core::{Action, FRAMEBUFFER_SIZE, NativeConfig, NativeGame};
use dodge_danger::{DangerConfig, choose_exact, hnnplan, start_game};
use serde::Deserialize;
use serde_json::json;

const fn default_repeat() -> u32 {
    1
}

fn default_horizon() -> u32 {
    DangerConfig::default().horizon
}

#[derive(Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum Command {
    Reset {
        seed: u32,
        difficulty: u8,
        #[serde(default)]
        patterns: bool,
        #[serde(default)]
        powerups: bool,
        #[serde(default)]
        query_exact: bool,
        #[serde(default = "default_horizon")]
        horizon: u32,
    },
    Step {
        action: usize,
        #[serde(default = "default_repeat")]
        repeat: u32,
        #[serde(default)]
        query_exact: bool,
        #[serde(default = "default_horizon")]
        horizon: u32,
    },
    QueryExact {
        #[serde(default = "default_horizon")]
        horizon: u32,
    },
    Quit,
}

fn render_hex(game: &NativeGame) -> String {
    let mut buf = [0_u8; FRAMEBUFFER_SIZE];
    game.render_into(&mut buf);
    let mut out = String::with_capacity(FRAMEBUFFER_SIZE * 2);
    for byte in buf {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn action_index(action: Action) -> usize {
    Action::ALL.iter().position(|&a| a == action).unwrap_or(0)
}

fn state_json(
    game: &NativeGame,
    frame: u32,
    difficulty: u8,
    prev_rects: &hnnplan::RectSnapshot,
    query_exact: bool,
    horizon: u32,
) -> Result<serde_json::Value, String> {
    let dead = game.lifecycle().dead;
    let cause = if dead {
        game.death_diagnostic().cause().map(|c| c.as_str())
    } else {
        None
    };
    let mut obj = json!({
        "ok": true,
        "frame": frame,
        "alive_frames": game.survival_frames(),
        "dead": dead,
        "death_cause": cause,
        "score": game.score().to_double(),
        "frame_hex": render_hex(game),
        "state": hnnplan::tier3_state_json(game, prev_rects, difficulty),
    });
    if query_exact {
        if dead {
            obj["teacher_action"] = serde_json::Value::Null;
            obj["teacher_costs"] = serde_json::Value::Null;
        } else {
            let (best_act, costs) = choose_exact(game, horizon)?;
            obj["teacher_action"] = json!(action_index(best_act));
            obj["teacher_costs"] = json!(costs);
        }
    }
    Ok(obj)
}

fn write_response(
    out: &mut BufWriter<io::StdoutLock<'_>>,
    value: &serde_json::Value,
) -> Result<(), String> {
    serde_json::to_writer(&mut *out, value).map_err(|e| e.to_string())?;
    out.write_all(b"\n").map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())
}

fn run() -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let mut active: Option<(NativeGame, u32, u8, hnnplan::RectSnapshot)> = None;

    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cmd: Command = match serde_json::from_str(trimmed) {
            Ok(parsed) => parsed,
            Err(err) => {
                write_response(
                    &mut out,
                    &json!({"ok": false, "error": format!("parse error: {err}")}),
                )?;
                continue;
            }
        };

        match cmd {
            Command::Reset {
                seed,
                difficulty,
                patterns,
                powerups,
                query_exact,
                horizon,
            } => {
                if !(1..=3).contains(&difficulty) {
                    write_response(
                        &mut out,
                        &json!({"ok": false, "error": "difficulty must be 1, 2, or 3"}),
                    )?;
                    continue;
                }
                let mut game = NativeGame::new(NativeConfig {
                    seed,
                    difficulty,
                    patterns_enabled: patterns,
                    powerups_enabled: powerups,
                    ..NativeConfig::new(seed)
                });
                start_game(&mut game)?;
                let prev_rects = hnnplan::RectSnapshot::new();
                let resp = state_json(&game, 0, difficulty, &prev_rects, query_exact, horizon)?;
                active = Some((game, 0, difficulty, prev_rects));
                write_response(&mut out, &resp)?;
            }
            Command::Step {
                action,
                repeat,
                query_exact,
                horizon,
            } => {
                let Some((game, frame, difficulty, prev_rects)) = active.as_mut() else {
                    write_response(
                        &mut out,
                        &json!({"ok": false, "error": "call reset before step"}),
                    )?;
                    continue;
                };
                let Some(&act) = Action::ALL.get(action) else {
                    write_response(
                        &mut out,
                        &json!({"ok": false, "error": format!("invalid action index {action}")}),
                    )?;
                    continue;
                };
                if repeat == 0 {
                    write_response(
                        &mut out,
                        &json!({"ok": false, "error": "repeat must be >= 1"}),
                    )?;
                    continue;
                }
                if !game.lifecycle().dead {
                    for _ in 0..repeat {
                        *prev_rects = hnnplan::rect_snapshot(game);
                        let step_res = game
                            .advance_frame_headless(act.mask())
                            .map_err(|e| e.to_string())?;
                        *frame += 1;
                        if step_res.dead {
                            break;
                        }
                    }
                }
                let resp = state_json(game, *frame, *difficulty, prev_rects, query_exact, horizon)?;
                write_response(&mut out, &resp)?;
            }
            Command::QueryExact { horizon } => {
                let Some((game, frame, _, _)) = active.as_ref() else {
                    write_response(
                        &mut out,
                        &json!({"ok": false, "error": "call reset before query_exact"}),
                    )?;
                    continue;
                };
                if game.lifecycle().dead {
                    write_response(
                        &mut out,
                        &json!({"ok": true, "frame": *frame, "dead": true, "teacher_action": null, "teacher_costs": null}),
                    )?;
                } else {
                    let (best_act, costs) = choose_exact(game, horizon)?;
                    write_response(
                        &mut out,
                        &json!({
                            "ok": true,
                            "frame": *frame,
                            "dead": false,
                            "teacher_action": action_index(best_act),
                            "teacher_costs": costs,
                        }),
                    )?;
                }
            }
            Command::Quit => {
                write_response(&mut out, &json!({"ok": true, "bye": true}))?;
                break;
            }
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("vlm_bridge: {error}");
        std::process::exit(2);
    }
}
