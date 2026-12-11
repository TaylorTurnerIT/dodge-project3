//! Generate 3-frame indexed-pixel stacks and action labels for VLM adaptation and comparison.
//!
//! Usage:
//!   vlm_dataset OUTPUT_DIR --seeds 30001,30002 --difficulties 1,2,3 \
//!     [--frames-per-game 2000] [--sample-stride 4] [--frame-gap 2] \
//!     [--teacher exact|lookahead|hnn] [--physics-model PATH] [--patterns]

use std::{
    collections::VecDeque,
    env,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use dodge_core::{Action, FRAMEBUFFER_SIZE, NativeConfig, NativeGame};
use dodge_danger::{
    DangerConfig, FrameRecord, PolicyKind, hnnplan, observe, start_game, stream_episode,
};
use serde_json::json;

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_bytes(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut padded = data.to_vec();
    let bit_len = (data.len() as u64).saturating_mul(8);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.chunks_exact(64) {
        let mut w = [0_u32; 64];
        for (idx, chunk) in block.chunks_exact(4).enumerate() {
            if let (Some(slot), [b0, b1, b2, b3]) = (w.get_mut(idx), chunk) {
                *slot = u32::from_be_bytes([*b0, *b1, *b2, *b3]);
            }
        }
        for i in 16..64 {
            let w15 = w.get(i - 15).copied().unwrap_or(0);
            let w2 = w.get(i - 2).copied().unwrap_or(0);
            let w16 = w.get(i - 16).copied().unwrap_or(0);
            let w7 = w.get(i - 7).copied().unwrap_or(0);
            let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
            let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
            if let Some(slot) = w.get_mut(i) {
                *slot = w16.wrapping_add(s0).wrapping_add(w7).wrapping_add(s1);
            }
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for (i, &ki) in K.iter().enumerate() {
            let wi = w.get(i).copied().unwrap_or(0);
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(ki)
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        let next = [a, b, c, d, e, f, g, hh];
        for (acc, val) in h.iter_mut().zip(next) {
            *acc = acc.wrapping_add(val);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

fn parse_u32_list(raw: &str, name: &str) -> Result<Vec<u32>, String> {
    let mut values = Vec::new();
    for token in raw.split(',') {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((start_str, end_str)) = trimmed.split_once("..=") {
            let start: u32 = start_str
                .parse()
                .map_err(|_| format!("invalid {name} range start: {trimmed}"))?;
            let end: u32 = end_str
                .parse()
                .map_err(|_| format!("invalid {name} range end: {trimmed}"))?;
            if start > end {
                return Err(format!("inverted {name} range: {trimmed}"));
            }
            values.extend(start..=end);
        } else {
            let v: u32 = trimmed
                .parse()
                .map_err(|_| format!("invalid {name} integer: {trimmed}"))?;
            values.push(v);
        }
    }
    if values.is_empty() {
        return Err(format!("{name} cannot be empty"));
    }
    Ok(values)
}

fn parse_difficulties(raw: &str) -> Result<Vec<u8>, String> {
    let list = parse_u32_list(raw, "difficulties")?;
    let mut out = Vec::with_capacity(list.len());
    for d in list {
        if !(1..=3).contains(&d) {
            return Err(format!("difficulty must be 1, 2, or 3, got {d}"));
        }
        out.push(d as u8);
    }
    Ok(out)
}

fn action_index_from_name(name: &str) -> Result<usize, String> {
    Action::ALL
        .iter()
        .position(|a| a.name() == name)
        .ok_or_else(|| format!("unknown action name: {name}"))
}

struct CliArgs {
    output: PathBuf,
    seeds: Vec<u32>,
    difficulties: Vec<u8>,
    frames_per_game: u32,
    sample_stride: u32,
    dense_opening_frames: u32,
    dense_opening_stride: u32,
    frame_gap: usize,
    teacher: PolicyKind,
    physics_model_path: Option<PathBuf>,
    patterns: bool,
    include_state: bool,
    include_costs: bool,
}

fn parse_args() -> Result<Option<CliArgs>, String> {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "usage: vlm_dataset OUTPUT_DIR --seeds S1,S2,... [--difficulties 1,2,3] \
             [--frames-per-game 2000] [--sample-stride 4] \
             [--dense-opening-frames 0] [--dense-opening-stride 2] \
             [--frame-gap 2] [--teacher exact|lookahead|hnn] [--physics-model PATH] \
             [--patterns] [--include-state] [--include-costs]"
        );
        return Ok(None);
    }
    let output_str = args
        .get(1)
        .ok_or_else(|| "expected OUTPUT_DIR as first positional argument".to_owned())?;
    let output = PathBuf::from(output_str);

    let mut seeds: Option<Vec<u32>> = None;
    let mut difficulties = vec![1_u8, 2_u8, 3_u8];
    let mut frames_per_game = 2_000_u32;
    let mut sample_stride = 4_u32;
    let mut dense_opening_frames = 0_u32;
    let mut dense_opening_stride = 2_u32;
    let mut frame_gap = 2_usize;
    let mut teacher = PolicyKind::Exact;
    let mut physics_model_path: Option<PathBuf> = None;
    let mut patterns = false;
    let mut include_state = false;
    let mut include_costs = false;

    let mut idx = 2_usize;
    while let Some(flag) = args.get(idx) {
        let next_val = |i: usize| -> Result<&String, String> {
            args.get(i + 1)
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        match flag.as_str() {
            "--seeds" => {
                seeds = Some(parse_u32_list(next_val(idx)?, "seeds")?);
                idx += 2;
            }
            "--difficulties" => {
                difficulties = parse_difficulties(next_val(idx)?)?;
                idx += 2;
            }
            "--frames-per-game" => {
                frames_per_game = next_val(idx)?
                    .parse()
                    .map_err(|_| "invalid --frames-per-game".to_owned())?;
                idx += 2;
            }
            "--sample-stride" => {
                sample_stride = next_val(idx)?
                    .parse()
                    .map_err(|_| "invalid --sample-stride".to_owned())?;
                idx += 2;
            }
            "--dense-opening-frames" => {
                dense_opening_frames = next_val(idx)?
                    .parse()
                    .map_err(|_| "invalid --dense-opening-frames".to_owned())?;
                idx += 2;
            }
            "--dense-opening-stride" => {
                dense_opening_stride = next_val(idx)?
                    .parse()
                    .map_err(|_| "invalid --dense-opening-stride".to_owned())?;
                idx += 2;
            }
            "--frame-gap" => {
                frame_gap = next_val(idx)?
                    .parse()
                    .map_err(|_| "invalid --frame-gap".to_owned())?;
                idx += 2;
            }
            "--teacher" => {
                let name = next_val(idx)?;
                teacher = match name.as_str() {
                    "exact" => PolicyKind::Exact,
                    "lookahead" => PolicyKind::Lookahead,
                    "hnn" => PolicyKind::Hnn,
                    _ => {
                        return Err(format!(
                            "--teacher must be exact, lookahead, or hnn, got {name}"
                        ));
                    }
                };
                idx += 2;
            }
            "--physics-model" => {
                physics_model_path = Some(PathBuf::from(next_val(idx)?));
                idx += 2;
            }
            "--patterns" => {
                patterns = true;
                idx += 1;
            }
            "--include-state" => {
                include_state = true;
                idx += 1;
            }
            "--include-costs" => {
                include_costs = true;
                idx += 1;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let seeds = seeds.ok_or_else(|| "--seeds is required".to_owned())?;
    if frames_per_game == 0 || sample_stride == 0 || dense_opening_stride == 0 || frame_gap == 0 {
        return Err(
            "--frames-per-game, --sample-stride, --dense-opening-stride, and --frame-gap must be > 0"
                .to_owned(),
        );
    }
    if teacher == PolicyKind::Hnn && physics_model_path.is_none() {
        return Err("--teacher hnn requires --physics-model PATH".to_owned());
    }

    Ok(Some(CliArgs {
        output,
        seeds,
        difficulties,
        frames_per_game,
        sample_stride,
        dense_opening_frames,
        dense_opening_stride,
        frame_gap,
        teacher,
        physics_model_path,
        patterns,
        include_state,
        include_costs,
    }))
}

fn push_frame(
    ring: &mut VecDeque<[u8; FRAMEBUFFER_SIZE]>,
    frame: [u8; FRAMEBUFFER_SIZE],
    max_len: usize,
) {
    if ring.len() >= max_len {
        ring.pop_front();
    }
    ring.push_back(frame);
}

fn pick_frame(
    ring: &VecDeque<[u8; FRAMEBUFFER_SIZE]>,
    back_offset: usize,
) -> Option<&[u8; FRAMEBUFFER_SIZE]> {
    let len = ring.len();
    if len == 0 {
        return None;
    }
    let idx = len.saturating_sub(1 + back_offset);
    ring.get(idx)
}

fn run() -> Result<(), String> {
    let Some(cli) = parse_args()? else {
        return Ok(());
    };

    let installed_model = if let Some(path) = &cli.physics_model_path {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("could not read {}: {e}", path.display()))?;
        observe::install_filter_physics(&text)?;
        let model = hnnplan::PhysicsModel::from_json(&text)?;
        hnnplan::install(model.clone())?;
        Some(model)
    } else {
        None
    };

    fs::create_dir_all(&cli.output).map_err(|e| format!("create output dir: {e}"))?;
    let frames_path = cli.output.join("frames.bin");
    let samples_path = cli.output.join("samples.jsonl");
    let manifest_path = cli.output.join("manifest.json");

    let mut frames_writer = BufWriter::new(
        File::create(&frames_path).map_err(|e| format!("create {}: {e}", frames_path.display()))?,
    );
    let mut samples_writer = BufWriter::new(
        File::create(&samples_path)
            .map_err(|e| format!("create {}: {e}", samples_path.display()))?,
    );

    let max_ring_len = 2 * cli.frame_gap + 1;
    let mut sample_index: u64 = 0;
    let mut action_counts = [0_u64; 9];
    let mut diff_counts = [0_u64; 4];

    for &difficulty in &cli.difficulties {
        for &seed in &cli.seeds {
            let config = DangerConfig {
                seed,
                difficulty,
                patterns: cli.patterns,
                powerups: false,
                max_frames: cli.frames_per_game,
                heat_every: u32::MAX,
                ..Default::default()
            };
            let mut game = NativeGame::new(NativeConfig {
                seed,
                difficulty,
                patterns_enabled: cli.patterns,
                powerups_enabled: false,
                ..NativeConfig::new(seed)
            });
            start_game(&mut game)?;

            let mut ring: VecDeque<[u8; FRAMEBUFFER_SIZE]> = VecDeque::with_capacity(max_ring_len);
            let mut frame_num: u32 = 0;
            let mut hnn_rect_history = hnnplan::RectSnapshot::new();
            if cli.teacher != PolicyKind::Hnn && installed_model.is_some() {
                observe::reset();
                hnnplan::set_history(hnnplan::RectSnapshot::new());
            }

            let mut sink = |record: FrameRecord| -> Result<(), String> {
                let mut buf = [0_u8; FRAMEBUFFER_SIZE];
                game.render_into(&mut buf);
                push_frame(&mut ring, buf, max_ring_len);

                if cli.teacher != PolicyKind::Hnn && installed_model.is_some() {
                    observe::feed(&game);
                    hnnplan::set_history(hnn_rect_history.clone());
                }

                let action_idx = action_index_from_name(record.a)?;
                let active_stride = if frame_num < cli.dense_opening_frames {
                    cli.dense_opening_stride
                } else {
                    cli.sample_stride
                };
                if frame_num.is_multiple_of(active_stride) {
                    let hnn_idx = if cli.teacher == PolicyKind::Hnn {
                        Some(action_idx)
                    } else if let Some(model) = &installed_model {
                        let (hnn_act, _) = hnnplan::choose(model, &game, config.horizon);
                        Action::ALL.iter().position(|a| *a == hnn_act)
                    } else {
                        None
                    };

                    for &offset in &[2 * cli.frame_gap, cli.frame_gap, 0] {
                        let f = pick_frame(&ring, offset)
                            .ok_or_else(|| "missing frame in ring buffer".to_owned())?;
                        frames_writer
                            .write_all(f)
                            .map_err(|e| format!("write frames.bin: {e}"))?;
                    }

                    let mut line = json!({
                        "index": sample_index,
                        "seed": seed,
                        "difficulty": difficulty,
                        "frame": frame_num,
                        "action": action_idx,
                        "action_name": record.a,
                    });
                    if let Some(h) = hnn_idx {
                        line["hnn_action"] = json!(h);
                    }
                    if cli.include_state {
                        line["state"] =
                            hnnplan::tier3_state_json(&game, &hnn_rect_history, difficulty);
                    }
                    if cli.include_costs {
                        if let Some(costs) = &record.costs {
                            line["teacher_costs"] = json!(costs);
                        }
                    }
                    serde_json::to_writer(&mut samples_writer, &line)
                        .map_err(|e| format!("encode sample json: {e}"))?;
                    samples_writer
                        .write_all(b"\n")
                        .map_err(|e| format!("write samples.jsonl: {e}"))?;

                    sample_index += 1;
                    if let Some(slot) = action_counts.get_mut(action_idx) {
                        *slot += 1;
                    }
                    if let Some(slot) = diff_counts.get_mut(usize::from(difficulty)) {
                        *slot += 1;
                    }
                }

                if cli.include_state
                    || (cli.teacher != PolicyKind::Hnn && installed_model.is_some())
                {
                    hnn_rect_history = hnnplan::rect_snapshot(&game);
                }

                let played_name = record.x.unwrap_or(record.a);
                let played = Action::from_name(played_name).map_err(|e| e.to_string())?;
                game.advance_frame_headless(played.mask())
                    .map_err(|e| e.to_string())?;
                frame_num += 1;
                Ok(())
            };

            stream_episode(&config, cli.teacher, Some(cli.frames_per_game), &mut sink)?;
        }
    }

    frames_writer
        .flush()
        .map_err(|e| format!("flush frames.bin: {e}"))?;
    samples_writer
        .flush()
        .map_err(|e| format!("flush samples.jsonl: {e}"))?;
    drop(frames_writer);
    drop(samples_writer);

    let samples_bytes = fs::read(&samples_path)
        .map_err(|e| format!("read {} for sha256: {e}", samples_path.display()))?;
    let samples_sha256 = sha256_bytes(&samples_bytes);

    let action_map: serde_json::Map<String, serde_json::Value> = Action::ALL
        .iter()
        .enumerate()
        .map(|(i, act)| {
            let count = action_counts.get(i).copied().unwrap_or(0);
            (act.name().to_owned(), json!(count))
        })
        .collect();

    let diff_map: serde_json::Map<String, serde_json::Value> = cli
        .difficulties
        .iter()
        .map(|&d| {
            let count = diff_counts.get(usize::from(d)).copied().unwrap_or(0);
            (d.to_string(), json!(count))
        })
        .collect();

    let manifest = json!({
        "seeds": cli.seeds,
        "difficulties": cli.difficulties,
        "frames_per_game": cli.frames_per_game,
        "sample_stride": cli.sample_stride,
        "dense_opening_frames": cli.dense_opening_frames,
        "dense_opening_stride": cli.dense_opening_stride,
        "frame_gap": cli.frame_gap,
        "frame_stack": 3,
        "patterns": cli.patterns,
        "include_state": cli.include_state,
        "include_costs": cli.include_costs,
        "teacher": cli.teacher.name(),
        "physics_model": cli.physics_model_path.as_ref().map(|p| Path::display(p).to_string()),
        "samples": sample_index,
        "difficulty_counts": diff_map,
        "action_counts": action_map,
        "samples_jsonl_sha256": samples_sha256,
    });
    let manifest_text =
        serde_json::to_string_pretty(&manifest).map_err(|e| format!("encode manifest: {e}"))?;
    fs::write(&manifest_path, format!("{manifest_text}\n"))
        .map_err(|e| format!("write {}: {e}", manifest_path.display()))?;

    println!(
        "vlm_dataset: wrote {} samples ({} bytes frames.bin) to {}",
        sample_index,
        sample_index * 3 * FRAMEBUFFER_SIZE as u64,
        cli.output.display()
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("vlm_dataset: {error}");
        std::process::exit(2);
    }
}
