//! Temporary poster helper: dump specialist gameplay frames and imagined rollouts.
//! Usage: poster_frames MODEL OUT SEED DIFFICULTY CAP SNAP_EVERY
use dodge_core::{Action, NativeConfig, NativeGame, FRAMEBUFFER_SIZE};
use dodge_danger::{hnnplan, start_game, stream_episode, DangerConfig, PolicyKind};
use serde_json::json;
use std::{fs::{self, File}, io::{BufWriter, Write}, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let model_path = &a[1];
    let out = PathBuf::from(&a[2]);
    let seed: u32 = a[3].parse()?;
    let difficulty: u8 = a[4].parse()?;
    let cap: u32 = a[5].parse()?;
    let snap_every: u32 = a[6].parse()?;
    fs::create_dir_all(&out)?;
    let model = hnnplan::PhysicsModel::from_json(&fs::read_to_string(model_path)?)?;
    hnnplan::install(model.clone())?;
    let config = DangerConfig { seed, difficulty, patterns: true, max_frames: cap, heat_every: u32::MAX, ..Default::default() };
    let mut game = NativeGame::new(NativeConfig { seed, difficulty, patterns_enabled: true, powerups_enabled: false, ..NativeConfig::new(seed) });
    start_game(&mut game)?;
    let mut pixels = BufWriter::new(File::create(out.join("frames.bin"))?);
    let mut labels = BufWriter::new(File::create(out.join("frames.jsonl"))?);
    let mut frame = 0_u32;
    let mut count = 0_u32;
    let mut sink = |record: dodge_danger::FrameRecord| -> Result<(), String> {
        let m = frame % snap_every;
        let keep = frame % 10 == 0 || m == snap_every - 4 || m == snap_every - 2 || m == 0;
        if keep {
            let mut image = [0; FRAMEBUFFER_SIZE];
            game.render_into(&mut image);
            pixels.write_all(&image).map_err(|e| e.to_string())?;
            let v = game.privileged_view();
            let p = v.player;
            let enemies: Vec<_> = v.enemies.iter().map(|e| json!([e.x.to_double(), e.y.to_double(), e.size.to_double(), e.personality])).collect();
            let mut imagined = serde_json::Value::Null;
            if m == 0 {
                let rolls: Vec<_> = (0..9).map(|i| {
                    let r = hnnplan::imagine(&model, &game, i, 36, u32::MAX);
                    json!({"cost": r.cost, "first_hit": r.first_hit, "samples": r.samples})
                }).collect();
                imagined = json!(rolls);
            }
            let label = json!({"index": count, "frame": frame, "action": record.a, "player": [p.x.to_double(), p.y.to_double(), p.vx.to_double(), p.vy.to_double(), p.size.to_double()], "enemies": enemies, "n_rects": v.active_pattern.map(|pat| pat.rects.len()).unwrap_or(0), "speed": v.speed.to_double(), "imagined": imagined});
            writeln!(labels, "{label}").map_err(|e| e.to_string())?;
            count += 1;
        }
        let action = Action::ALL.iter().copied().find(|x| x.name() == record.a).ok_or("unknown action")?;
        game.advance_frame_headless(action.mask()).map_err(|e| e.to_string())?;
        frame += 1;
        Ok(())
    };
    let policy = if std::env::var("POLICY").as_deref() == Ok("neutral") { PolicyKind::Neutral } else { PolicyKind::Hnn };
    let result = stream_episode(&config, policy, Some(cap), &mut sink)?;
    let mut image = [0; FRAMEBUFFER_SIZE];
    game.render_into(&mut image);
    fs::write(out.join("last.bin"), image)?;
    pixels.flush()?;
    labels.flush()?;
    println!("{{\"survival\":{},\"dead\":{},\"dumped\":{}}}", result.survival_frames, result.dead, count);
    Ok(())
}
