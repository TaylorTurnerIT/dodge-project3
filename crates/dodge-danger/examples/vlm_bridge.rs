//! Stdio JSON-lines interactive simulator for evaluating Python visual policies on dodge-core.
//!
//! Commands (one JSON object per line on stdin):
//!   {"cmd":"reset","seed":31001,"difficulty":2,"patterns":true,"powerups":false}
//!   {"cmd":"step","action":0,"repeat":1}
//!   {"cmd":"quit"}

use std::io::{self, BufRead, BufWriter, Write};

use dodge_core::{Action, FRAMEBUFFER_SIZE, NativeConfig, NativeGame};
use dodge_danger::{hnnplan, start_game};
use serde::Deserialize;
use serde_json::json;

const fn default_repeat() -> u32 {
    1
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
    },
    Step {
        action: usize,
        #[serde(default = "default_repeat")]
        repeat: u32,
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

fn state_json(
    game: &NativeGame,
    frame: u32,
    difficulty: u8,
    prev_rects: &hnnplan::RectSnapshot,
) -> serde_json::Value {
    let dead = game.lifecycle().dead;
    let cause = if dead {
        game.death_diagnostic().cause().map(|c| c.as_str())
    } else {
        None
    };
    json!({
        "ok": true,
        "frame": frame,
        "alive_frames": game.survival_frames(),
        "dead": dead,
        "death_cause": cause,
        "score": game.score().to_double(),
        "frame_hex": render_hex(game),
        "state": hnnplan::tier3_state_json(game, prev_rects, difficulty),
    })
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
                let resp = state_json(&game, 0, difficulty, &prev_rects);
                active = Some((game, 0, difficulty, prev_rects));
                write_response(&mut out, &resp)?;
            }
            Command::Step { action, repeat } => {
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
                let resp = state_json(game, *frame, *difficulty, prev_rects);
                write_response(&mut out, &resp)?;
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
