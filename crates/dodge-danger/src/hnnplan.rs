//! Plan by rolling a learned enemy model forward, in place of the engine.
//!
//! The enemy model is a port-Hamiltonian system learned from trajectories only
//! (`hnn/physics.py`): `H = 1/2 |p|^2 + U(q_enemy - q_player, kind)`, with a learned damping.
//! The player moves by its own known motion rule. For each of the nine actions the planner
//! rolls the player and every enemy forward `horizon` frames, then scores the rollout with the
//! same collision, clearance and wall terms that the lookahead policy uses.
//!
//! What it assumes without learning it: an enemy has its full size of 3 px, the clock rate
//! stays what it is now, an enemy bounces off the arena edge (sign flip at -2 and 129 - size, as
//! seen in replays), and what else it learns is in the event layer.

use std::sync::OnceLock;

use dodge_core::{Action, NativeGame};
use serde::Deserialize;

use crate::box_clearance;

/// Enemies grow to this size. The model sees the current size, which can be smaller.
const ADULT_SIZE: f64 = 3.0;
/// Pull toward the middle of the arena, scored at the end of a rollout.
pub(crate) const GOAL_WEIGHT: f64 = 0.3;

/// QUICK CHECK ONLY (not part of the learned model): extra cost for being close to a
/// kamikaze, whose death turns into an explosion. Read from `HNN_KAMIKAZE_MARGIN`
/// (cost units, default 0 = off) and `HNN_KAMIKAZE_RADIUS` (pixels, default 20).
pub(crate) fn kamikaze_margin() -> (f64, f64) {
    static VALUE: OnceLock<(f64, f64)> = OnceLock::new();
    *VALUE.get_or_init(|| {
        let read = |name: &str, default: f64| {
            std::env::var(name)
                .ok()
                .and_then(|text| text.parse().ok())
                .unwrap_or(default)
        };
        (
            read("HNN_KAMIKAZE_MARGIN", 0.0),
            read("HNN_KAMIKAZE_RADIUS", 20.0),
        )
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Activation {
    #[default]
    Tanh,
    Relu,
}

#[derive(Clone, Debug, Deserialize)]
struct Layer {
    weights: Vec<Vec<f64>>,
    bias: Vec<f64>,
    #[serde(default)]
    activation: Activation,
    #[serde(skip)]
    flat_weights: Vec<f64>,
    #[serde(skip)]
    in_dim: usize,
}

/// Learned pair-collision classifier (`hnn/events.py`).
#[derive(Clone, Debug, Deserialize)]
struct Collision {
    near: f64,
    layers: Vec<Layer>,
}

/// Explosion size law measured from observed explosions: grows by `rate` per frame
/// from `start` to `peak`, then shrinks at the same rate.
#[derive(Clone, Copy, Debug, Deserialize)]
struct Blast {
    start: f64,
    rate: f64,
    peak: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
struct KamikazeRate {
    radius: f64,
    step: f64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct PhysicsModel {
    layers: Vec<Layer>,
    gamma: f64,
    #[serde(default)]
    kamikaze_acceleration: Option<f64>,
    #[serde(default)]
    kamikaze_rate: Option<KamikazeRate>,
    #[serde(default)]
    collision: Option<Collision>,
    #[serde(default)]
    blast: Option<Blast>,
    #[serde(default)]
    rect: Option<RectLaw>,
    #[serde(default)]
    crush: Option<Crush>,
    #[serde(default)]
    spawn: Option<Spawn>,
    /// Post-bounce enemy speed against game speed, per difficulty (`hnn/bounce_curve.py`).
    #[serde(default)]
    bounce_curve: std::collections::HashMap<String, BounceCurve>,
    /// Tier 1 learned player dynamics network (axis-shared `3 -> 32 -> 2`, or legacy `6 -> ... -> 4`).
    #[serde(default)]
    player_net: Option<Vec<Layer>>,
    /// Tier 1 learned kamikaze clock-rate network (`5 -> 16 -> 16 -> 1`).
    #[serde(default)]
    kamikaze_rate_net: Option<Vec<Layer>>,
    /// Tier 1 learned rebound network (`18 -> 48 -> 48 -> 2`).
    #[serde(default)]
    rebound_net: Option<Vec<Layer>>,
    /// Tier 1 learned blast and dying lifecycle network (`8 -> 24 -> 16 -> 6`).
    #[serde(default)]
    lifecycle_net: Option<Vec<Layer>>,
    /// Tier 1 learned pattern-rectangle evolution network (`11 -> 24 -> 24 -> 6`).
    #[serde(default)]
    rect_net: Option<Vec<Layer>>,
    /// The learned force sampled on a grid, built once on load. See `ForceTable`.
    #[serde(skip)]
    table: Option<ForceTable>,
    /// Precomputed `lifecycle_net` outputs for healthy idle adult enemies
    /// (`growing ∈ {false, true} × kind ∈ {0, 1} × size ∈ {3, 4, 5, 6}`).
    #[serde(skip)]
    lifecycle_idle_cache: Option<[[f64; 6]; 16]>,
}

/// The learned force `-dU/d(offset)` tabulated over enemy-to-player offsets, for fast lookup.
/// The network is smooth at the scale of the grid (0.5 px), so bilinear interpolation
/// reproduces it closely (see the `table_matches_the_network` test). Beyond the grid the
/// edge value is used.
#[derive(Clone, Debug)]
struct ForceTable {
    /// `[kind][row * side + column]` of `(fx, fy)`; row = y offset, column = x offset.
    values: Vec<Vec<[f32; 2]>>,
}

const TABLE_RANGE: f64 = 132.0;
const TABLE_STEP: f64 = 0.5;
const TABLE_KINDS: usize = 2;

fn table_side() -> usize {
    (2.0 * TABLE_RANGE / TABLE_STEP) as usize + 1
}

/// Post-bounce speed as a function of the game speed, measured from observed bounces.
/// Each list holds `[game speed, bounce speed]` points in rising order.
#[derive(Clone, Debug, Deserialize)]
struct BounceCurve {
    #[serde(rename = "static")]
    fixed: Vec<[f64; 2]>,
    moving: Vec<[f64; 2]>,
}

fn curve_at(points: &[[f64; 2]], x: f64) -> Option<f64> {
    let first = points.first()?;
    let last = points.last()?;
    if x <= first[0] {
        return Some(first[1]);
    }
    if x >= last[0] {
        return Some(last[1]);
    }
    points.windows(2).find(|w| x <= w[1][0]).map(|w| {
        let t = (x - w[0][0]) / (w[1][0] - w[0][0]).max(1e-9);
        w[0][1] + t * (w[1][1] - w[0][1])
    })
}

impl PhysicsModel {
    /// Bounce speeds (static rectangle, moving rectangle) for the game as it stands now.
    fn bounce_speeds(&self, game: &NativeGame, law: &RectLaw, bodies: &[Body]) -> (f64, f64) {
        let speed = if crate::observe::replace("bounce") {
            if crate::observe::improved()
                && std::env::var("HNN_OBS_BOUNCE_CURVE")
                    .ok()
                    .is_none_or(|v| v != "0")
            {
                let observed = if crate::observe::full() {
                    None
                } else {
                    Some(read_observed_bodies(self, game.difficulty()))
                };
                let mut rates: Vec<_> = observed
                    .as_deref()
                    .unwrap_or(bodies)
                    .iter()
                    .filter(|body| body.moves && body.kind == 0)
                    .map(|body| body.rate)
                    .collect();
                rates.sort_by(f64::total_cmp);
                let Some(speed) = rates.get(rates.len() / 2) else {
                    return (law.bounce_static, law.bounce_moving);
                };
                *speed
            } else {
                return (law.bounce_static, law.bounce_moving);
            }
        } else {
            game.privileged_view().speed.to_double()
        };
        match self.bounce_curve.get(&game.difficulty().to_string()) {
            Some(curve) => (
                curve_at(&curve.fixed, speed).unwrap_or(law.bounce_static),
                curve_at(&curve.moving, speed).unwrap_or(law.bounce_moving),
            ),
            None => (law.bounce_static, law.bounce_moving),
        }
    }
}

/// Pattern-rectangle law measured from observed frames (`hnn/events.py`): a static rectangle's
/// warning progress rises by `sh_step` per frame and it is lethal once progress reaches `lethal_at`.
#[derive(Clone, Copy, Debug, Deserialize)]
struct RectLaw {
    sh_step: f64,
    lethal_at: f64,
    /// Complete static lethal plateau length, measured from observed trajectories.
    #[serde(default)]
    lethal_frames: u32,
    /// Continue observed two-frame size oscillations.
    #[serde(default)]
    size_oscillation: bool,
    /// Observed transverse target for 24-by-64 moving rectangles.
    #[serde(default)]
    narrow_target: Option<f64>,
    /// Speed an enemy leaves a full-progress rectangle at, measured per rectangle type
    /// (`hnn/bounce.py`). Zero turns the bounce off.
    #[serde(default)]
    bounce_static: f64,
    #[serde(default)]
    bounce_moving: f64,
}

/// Where new enemies appear and how often (`hnn/spawns.py`, measured from observed frames).
#[derive(Clone, Debug, Deserialize)]
struct Spawn {
    points: Vec<SpawnPoint>,
    /// A player closer than this to a spawn point is in the way of a new enemy.
    radius: f64,
}

#[derive(Clone, Debug, Deserialize)]
struct SpawnPoint {
    x: f64,
    y: f64,
    /// Births per frame at any time.
    rate_default: f64,
    /// Births per frame while this many pattern rectangles are active.
    rate_by_rects: std::collections::HashMap<String, f64>,
}

/// Learned classifier for "a moving rectangle destroys an enemy it overlaps" (`hnn/crush.py`).
#[derive(Clone, Debug, Deserialize)]
struct Crush {
    mean: Vec<f64>,
    std: Vec<f64>,
    layers: Vec<Layer>,
}

/// Probability above which a moving rectangle is taken to destroy an overlapping enemy.
/// Read from `HNN_CRUSH_THRESHOLD` (default 0.5).
fn crush_threshold() -> f64 {
    static VALUE: OnceLock<f64> = OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("HNN_CRUSH_THRESHOLD")
            .ok()
            .and_then(|t| t.parse().ok())
            .unwrap_or(0.5)
    })
}

/// A pattern rectangle as the planner sees it: `x, y, width, height, progress, moving`.
pub type RectSnapshot = Vec<[f64; 6]>;

/// The active pattern's rectangles in the current frame.
pub fn rect_snapshot(game: &NativeGame) -> RectSnapshot {
    let view = game.privileged_view();
    let Some(pattern) = view.active_pattern else {
        return Vec::new();
    };
    let moving = if crate::observe::full() {
        0.0 // Movement is derived from consecutive rectangle boxes in read_rects.
    } else if pattern.pattern_type == 1 {
        1.0
    } else {
        0.0
    };
    pattern
        .rects
        .iter()
        .enumerate()
        .map(|(index, rect)| {
            crate::observe::jitter_rectangle(index, [
                rect.x.to_double(),
                rect.y.to_double(),
                rect.width.to_double(),
                rect.height.to_double(),
                rect.sh.to_double(),
                moving,
            ])
        })
        .collect()
}

thread_local! {
    /// The previous frame's rectangles. The planner needs one frame of history to see how
    /// a rectangle is moving, because rectangle velocity is not part of what a player sees.
    static HISTORY: std::cell::RefCell<RectSnapshot> = const { std::cell::RefCell::new(Vec::new()) };
    static RECT_SIZE_HISTORY: std::cell::RefCell<(Option<u32>, RectSnapshot, Vec<[f64; 2]>, Vec<[bool; 2]>)> = const { std::cell::RefCell::new((None, Vec::new(), Vec::new(), Vec::new())) };
    static RECT_AGES: std::cell::RefCell<(Option<u32>, RectSnapshot, Vec<Option<u32>>)> = const { std::cell::RefCell::new((None, Vec::new(), Vec::new())) };
}

/// Tell the planner what the rectangles looked like one frame ago.
pub fn set_history(previous: RectSnapshot) {
    if previous.is_empty() {
        RECT_AGES.with(|slot| *slot.borrow_mut() = (None, Vec::new(), Vec::new()));
        RECT_SIZE_HISTORY.with(|slot| *slot.borrow_mut() = (None, Vec::new(), Vec::new(), Vec::new()));
    }
    HISTORY.with(|slot| *slot.borrow_mut() = previous);
}

#[derive(Clone, Copy, Debug)]
struct RectBody {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    vx: f64,
    vy: f64,
    vw: f64,
    vh: f64,
    oscillating: [bool; 2],
    progress: f64,
    lethal_age: Option<u32>,
    /// +1 rising, -1 falling, 0 steady (from the change since the previous frame).
    trend: f64,
    moving: bool,
    /// Whether this rectangle is currently lethal (set by `rect_net` in Tier 1 or `rect_lethal`).
    lethal: bool,
}

fn read_rects(game: &NativeGame) -> Vec<RectBody> {
    let current = rect_snapshot(game);
    HISTORY.with(|slot| {
        let previous = slot.borrow();
        let known = previous.len() == current.len();
        let oscillations = RECT_SIZE_HISTORY.with(|slot| {
            let mut track = slot.borrow_mut();
            let frame = game.survival_frames();
            if track.0 == Some(frame) && track.1 == current { return track.3.clone(); }
            let consecutive = track.0.and_then(|f| f.checked_add(1)) == Some(frame)
                && track.1 == *previous && known;
            let deltas: Vec<_> = current.iter().enumerate().map(|(i, now)| {
                let before = if known { previous[i] } else { *now };
                [now[2] - before[2], now[3] - before[3]]
            }).collect();
            let flags: Vec<_> = deltas.iter().enumerate().map(|(i, delta)| {
                let old = track.2.get(i).copied().unwrap_or([0.0; 2]);
                std::array::from_fn(|axis| consecutive && delta[axis].abs() > 0.05
                    && (old[axis] + delta[axis]).abs() < 0.001)
            }).collect();
            *track = (Some(frame), current.clone(), deltas, flags.clone());
            flags
        });
        let ages = RECT_AGES.with(|slot| {
            let mut track = slot.borrow_mut();
            let frame = game.survival_frames();
            if track.0 == Some(frame) && track.1 == current { return track.2.clone(); }
            let consecutive = track.0.and_then(|f| f.checked_add(1)) == Some(frame)
                && track.1 == *previous && known;
            let ages: Vec<_> = current.iter().enumerate().map(|(index, now)| {
                if !known || now[5] > 0.5 || now[4] < 1.999 { return None; }
                let before = previous[index];
                if before[..4] != now[..4] { return None; }
                if before[4] < 1.999 { return Some(1); }
                if consecutive { track.2.get(index).copied().flatten().map(|age| age + 1) } else { None }
            }).collect();
            *track = (Some(frame), current.clone(), ages.clone());
            ages
        });
        current
            .iter()
            .enumerate()
            .map(|(index, now)| {
                let before = if known { previous[index] } else { *now };
                let change = now[4] - before[4];
                RectBody {
                    x: now[0],
                    y: now[1],
                    w: now[2],
                    h: now[3],
                    vx: now[0] - before[0],
                    vy: now[1] - before[1],
                    vw: now[2] - before[2],
                    vh: now[3] - before[3],
                    oscillating: oscillations[index],
                    progress: now[4],
                    lethal_age: ages[index],
                    trend: if change > 1e-3 {
                        1.0
                    } else if change < -1e-3 {
                        -1.0
                    } else {
                        0.0
                    },
                    moving: if crate::observe::full() {
                        (now[0] - before[0]).abs()
                            + (now[1] - before[1]).abs()
                            + (now[2] - before[2]).abs()
                            + (now[3] - before[3]).abs()
                            > 1e-6
                    } else {
                        now[5] > 0.5
                    },
                    lethal: now[5] > 0.5 || now[4] >= 2.0 - 1e-6,
                }
            })
            .collect()
    })
}

/// An enemy about to enter a full-progress rectangle is pushed out along the axis it overlaps
/// least, at the measured bounce speed (249 of 251 observed velocity changes pointed away).
fn bounce_off(body: &mut Body, rect: &RectBody, law: &RectLaw, speeds: (f64, f64)) {
    let speed = if rect.moving { speeds.1 } else { speeds.0 };
    if speed <= 0.0 || rect.progress < law.lethal_at - 1e-6 {
        return;
    }
    let inside = body.x + body.vx < rect.x + rect.w
        && body.x + body.size > rect.x
        && body.y + body.size > rect.y
        && body.y + body.vy < rect.y + rect.h;
    if !inside {
        return;
    }
    // Each axis along which the enemy's box sticks out past the rectangle is pushed away at the
    // bounce speed. Observed bounces change both axes in about 64% of cases.
    if body.x + body.vx < rect.x {
        body.vx = -speed;
    } else if body.x + body.vx + body.size > rect.x + rect.w {
        body.vx = speed;
    }
    if body.y + body.vy < rect.y {
        body.vy = -speed;
    } else if body.y + body.vy + body.size > rect.y + rect.h {
        body.vy = speed;
    }
}

fn rect_lethal(rect: &RectBody, law: &RectLaw) -> bool {
    rect.moving || rect.progress >= law.lethal_at - 1e-6
}

/// The game's visible hit rule for a rectangle (player box against rectangle box).
fn rect_hits(px: f64, py: f64, size: f64, rect: &RectBody) -> bool {
    px - 2.0 + size > rect.x
        && py - 2.0 + size > rect.y
        && px + 2.0 - size < rect.x + rect.w - 1.0
        && py + 2.0 - size < rect.y + rect.h - 1.0
}

pub(crate) fn rect_box_clearance(
    px: f64,
    py: f64,
    size: f64,
    rx: f64,
    ry: f64,
    rw: f64,
    rh: f64,
) -> f64 {
    let gap_x = (rx - (px + size - 1.0))
        .max((px - size + 1.0) - (rx + rw))
        .max(0.0);
    let gap_y = (ry - (py + size - 1.0))
        .max((py - size + 1.0) - (ry + rh))
        .max(0.0);
    gap_x.hypot(gap_y)
}

fn rect_gap(px: f64, py: f64, size: f64, rect: &RectBody) -> f64 {
    rect_box_clearance(px, py, size, rect.x, rect.y, rect.w, rect.h)
}

/// Probability above which two enemies are treated as colliding. Read from
/// `HNN_COLLISION_THRESHOLD` (default 0.3: a missed collision costs more than a false one).
fn collision_threshold() -> f64 {
    static VALUE: OnceLock<f64> = OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("HNN_COLLISION_THRESHOLD")
            .ok()
            .and_then(|t| t.parse().ok())
            .unwrap_or(0.3)
    })
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn apply_activation(sum: f64, is_last: bool, act: Activation) -> f64 {
    if is_last {
        sum
    } else {
        match act {
            Activation::Tanh => sum.tanh(),
            Activation::Relu => sum.max(0.0),
        }
    }
}

fn flatten_layers(layers: &mut [Layer]) {
    for layer in layers {
        let in_dim = layer.weights.first().map_or(0, Vec::len);
        if in_dim > 0 && layer.weights.iter().all(|row| row.len() == in_dim) {
            let mut flat = Vec::with_capacity(layer.weights.len() * in_dim);
            for row in &layer.weights {
                flat.extend_from_slice(row);
            }
            layer.flat_weights = flat;
            layer.in_dim = in_dim;
        }
    }
}

/// Zero-allocation stack-buffered MLP forward pass for widths `<= 64`.
#[inline]
fn mlp_forward_vec<const OUT: usize>(layers: &[Layer], input: &[f64]) -> [f64; OUT] {
    let mut buf_a = [0.0_f64; 64];
    let mut buf_b = [0.0_f64; 64];
    let n_in = input.len().min(64);
    buf_a[..n_in].copy_from_slice(&input[..n_in]);
    let mut cur_len = n_in;
    let last = layers.len().saturating_sub(1);
    for (index, layer) in layers.iter().enumerate() {
        let is_last = index == last;
        let act = layer.activation;
        let out_len = layer.bias.len().min(64);
        if !layer.flat_weights.is_empty() && layer.in_dim > 0 {
            let act_in = &buf_a[..cur_len.min(layer.in_dim)];
            for ((row, &bias), dst) in layer
                .flat_weights
                .chunks_exact(layer.in_dim)
                .zip(layer.bias.iter())
                .zip(buf_b.iter_mut())
                .take(out_len)
            {
                let mut sum = bias;
                for (&weight, &val) in row.iter().zip(act_in.iter()) {
                    sum += weight * val;
                }
                *dst = apply_activation(sum, is_last, act);
            }
        } else {
            for ((row, &bias), dst) in layer
                .weights
                .iter()
                .zip(layer.bias.iter())
                .zip(buf_b.iter_mut())
                .take(out_len)
            {
                let mut sum = bias;
                for (&weight, &val) in row.iter().zip(buf_a[..cur_len].iter()) {
                    sum += weight * val;
                }
                *dst = apply_activation(sum, is_last, act);
            }
        }
        buf_a[..out_len].copy_from_slice(&buf_b[..out_len]);
        cur_len = out_len;
    }
    let mut out = [0.0_f64; OUT];
    let take = cur_len.min(OUT);
    out[..take].copy_from_slice(&buf_a[..take]);
    out
}

fn mlp_forward(layers: &[Layer], input: &[f64]) -> f64 {
    mlp_forward_vec::<1>(layers, input)[0]
}

#[inline]
fn rect_overlaps_for_rebound(body: &Body, rect: &RectBody) -> bool {
    body.x + body.vx < rect.x + rect.w
        && body.x + body.size > rect.x
        && body.y + body.size > rect.y
        && body.y + body.vy < rect.y + rect.h
}

#[inline]
fn near_arena_wall(body: &Body) -> bool {
    body.x <= 4.0 || body.x + body.size >= 124.0 || body.y <= 4.0 || body.y + body.size >= 124.0
}

/// Build the 18-element input vector for [`PhysicsModel`]'s `rebound_net`.
/// `state` is `[x, y, vx, vy, size]`.
pub fn rebound_input(
    state: [f64; 5],
    inside: bool,
    rect: Option<[f64; 6]>,
    game_speed: f64,
    difficulty: u8,
) -> [f64; 18] {
    let [x, y, vx, vy, size] = state;
    let (has_rect, sl, sr, st, sb, rect_moving, rect_progress) =
        if let Some([rx, ry, rw, rh, moving, progress]) = rect {
            (
                1.0,
                ((rx - (x + vx)) / 8.0).clamp(-2.0, 2.0),
                (((x + vx + size) - (rx + rw)) / 8.0).clamp(-2.0, 2.0),
                ((ry - (y + vy)) / 8.0).clamp(-2.0, 2.0),
                (((y + vy + size) - (ry + rh)) / 8.0).clamp(-2.0, 2.0),
                moving,
                progress / 2.0,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };
    [
        vx,
        vy,
        if inside { 1.0 } else { 0.0 },
        (x / 8.0).clamp(-1.0, 2.0),
        ((128.0 - x - size) / 8.0).clamp(-1.0, 2.0),
        (y / 8.0).clamp(-1.0, 2.0),
        ((128.0 - y - size) / 8.0).clamp(-1.0, 2.0),
        has_rect,
        sl,
        sr,
        st,
        sb,
        rect_moving,
        game_speed / 3.0,
        if difficulty == 1 { 1.0 } else { 0.0 },
        if difficulty == 2 { 1.0 } else { 0.0 },
        if difficulty == 3 { 1.0 } else { 0.0 },
        rect_progress,
    ]
}

#[inline]
fn apply_rebound_net(
    layers: &[Layer],
    body: &mut Body,
    rect: Option<&RectBody>,
    game_speed: f64,
    difficulty: u8,
) {
    let rect_arr = rect.map(|r| {
        [
            r.x,
            r.y,
            r.w,
            r.h,
            if r.moving { 1.0 } else { 0.0 },
            r.progress,
        ]
    });
    let input = rebound_input(
        [body.x, body.y, body.vx, body.vy, body.size],
        body.inside,
        rect_arr,
        game_speed,
        difficulty,
    );
    let delta = mlp_forward_vec::<2>(layers, &input);
    body.vx += delta[0];
    body.vy += delta[1];
}

#[inline]
fn eval_rect_net(layers: &[Layer], rect: &RectBody, trend: f64) -> [f64; 6] {
    let input = [
        rect.x / 128.0,
        rect.y / 128.0,
        rect.w / 128.0,
        rect.h / 128.0,
        rect.vx / 4.0,
        rect.vy / 4.0,
        rect.vw / 4.0,
        rect.vh / 4.0,
        rect.progress / 2.0,
        trend,
        if rect.moving { 1.0 } else { 0.0 },
    ];
    mlp_forward_vec::<6>(layers, &input)
}

#[inline]
fn step_rect_net(rect_net: &[Layer], rect: &mut RectBody) {
    let out = eval_rect_net(rect_net, rect, rect.trend);
    rect.vx += out[0];
    rect.vy += out[1];
    rect.vw += out[2];
    rect.vh += out[3];
    rect.x += rect.vx;
    rect.y += rect.vy;
    rect.w = (rect.w + rect.vw).max(0.0);
    rect.h = (rect.h + rect.vh).max(0.0);
    rect.progress = (rect.progress + out[4]).max(0.0);
    rect.trend = if out[4] > 0.005 {
        1.0
    } else if out[4] < -0.005 {
        -1.0
    } else {
        0.0
    };
    rect.lethal = out[5] > 0.0;
}

fn preroll_rect_net(
    rect_net: &[Layer],
    mut rects: Vec<RectBody>,
    horizon: u32,
) -> Vec<Vec<RectBody>> {
    for rect in &mut rects {
        rect.lethal = eval_rect_net(rect_net, rect, 0.0)[5] > 0.0;
    }
    let mut frames = Vec::with_capacity(horizon as usize + 1);
    frames.push(rects.clone());
    for _ in 0..horizon {
        for rect in &mut rects {
            step_rect_net(rect_net, rect);
        }
        frames.push(rects.clone());
    }
    frames
}

#[inline]
fn record_lethal_rect_gap_and_overlap(
    px: f64,
    py: f64,
    size: f64,
    rect: &RectBody,
    was_lethal: bool,
    enemies: &[Body],
    gap: &mut f64,
    rect_lethal_ov: &mut [bool],
) {
    if rect.lethal {
        *gap = (*gap).min(rect_gap(px, py, size, rect));
        if !was_lethal && !rect.moving {
            for (idx, body) in enemies.iter().enumerate() {
                if !body.blast
                    && body.x + body.size > rect.x
                    && body.y + body.size > rect.y
                    && body.x < rect.x + rect.w
                    && body.y < rect.y + rect.h
                {
                    if let Some(slot) = rect_lethal_ov.get_mut(idx) {
                        *slot = true;
                    }
                }
            }
        }
    }
}

fn mark_pair_collisions(model: &PhysicsModel, enemies: &[Body]) -> Vec<bool> {
    let mut collided = vec![false; enemies.len()];
    let Some(collision) = &model.collision else {
        return collided;
    };
    let threshold = collision_threshold();
    let count = enemies.len();
    for i in 0..count {
        for j in (i + 1)..count {
            let (a, b) = (&enemies[i], &enemies[j]);
            if a.blast || b.blast || a.dying || b.dying || !a.moves || !b.moves {
                continue;
            }
            if !(1.0..=128.0).contains(&a.x) || !(1.0..=128.0).contains(&b.x) {
                continue;
            }
            if (a.x - b.x).hypot(a.y - b.y) > collision.near {
                continue;
            }
            let logit = mlp_forward(&collision.layers, &pair_features(a, b));
            if sigmoid(logit) > threshold {
                collided[i] = true;
                collided[j] = true;
            }
        }
    }
    collided
}

fn apply_lifecycle_net(
    layers: &[Layer],
    idle_cache: Option<&[[f64; 6]; 16]>,
    enemies: &mut Vec<Body>,
    pair_collided: &[bool],
    rect_lethal_ov: &[bool],
) {
    let mut born: Vec<Body> = Vec::new();
    let mut keep = vec![true; enemies.len()];
    for (idx, body) in enemies.iter_mut().enumerate() {
        let pair_c = *pair_collided.get(idx).unwrap_or(&false);
        let rect_ov = *rect_lethal_ov.get(idx).unwrap_or(&false);
        let size_int = body.size as usize;
        let out = if let Some(cache) = idle_cache
            && !body.blast
            && !body.dying
            && !body.collision_delay
            && !pair_c
            && !rect_ov
            && body.kind < 2
            && (3..=6).contains(&size_int)
            && body.size == size_int as f64
        {
            cache[usize::from(body.growing) * 8 + body.kind * 4 + (size_int - 3)]
        } else {
            let input = [
                body.size / 30.0,
                if body.growing { 1.0 } else { 0.0 },
                if body.dying { 1.0 } else { 0.0 },
                if body.collision_delay { 1.0 } else { 0.0 },
                body.kind as f64,
                if body.blast { 1.0 } else { 0.0 },
                if pair_c { 1.0 } else { 0.0 },
                if rect_ov { 1.0 } else { 0.0 },
            ];
            mlp_forward_vec::<6>(layers, &input)
        };
        let next_growing = out[1] > 0.0;
        let next_alive = out[2] > 0.0;
        let next_dying = out[3] > 0.0;
        let next_delay = out[4] > 0.0;
        let spawn_blast = out[5] > 0.0;
        let cx = body.x + body.size / 2.0;
        let cy = body.y + body.size / 2.0;
        if body.blast {
            if next_alive {
                let next_size = (body.size + out[0]).max(0.0);
                body.size = next_size;
                body.x = cx - next_size / 2.0;
                body.y = cy - next_size / 2.0;
                body.growing = next_growing;
            } else {
                keep[idx] = false;
            }
        } else if next_alive {
            body.dying = next_dying;
            body.collision_delay = next_delay;
        } else {
            keep[idx] = false;
            if spawn_blast {
                let init_size = out[0].max(0.5);
                born.push(Body {
                    x: cx - init_size / 2.0,
                    y: cy - init_size / 2.0,
                    vx: 0.0,
                    vy: 0.0,
                    size: init_size,
                    uncertainty: body.uncertainty,
                    kind: 0,
                    rate: 1.0,
                    moves: false,
                    blast: true,
                    growing: true,
                    dying: false,
                    collision_delay: false,
                    diagnostic_id: None,
                    inside: true,
                });
            }
        }
    }
    let mut write = 0;
    for read in 0..enemies.len() {
        if keep[read] {
            if write != read {
                enemies[write] = enemies[read];
            }
            write += 1;
        }
    }
    enemies.truncate(write);
    enemies.extend(born);
}

impl PhysicsModel {
    pub fn from_json(text: &str) -> Result<Self, String> {
        let mut model: Self = serde_json::from_str(text)
            .map_err(|error| format!("could not parse physics model: {error}"))?;
        flatten_layers(&mut model.layers);
        if let Some(collision) = &mut model.collision {
            flatten_layers(&mut collision.layers);
        }
        if let Some(crush) = &mut model.crush {
            flatten_layers(&mut crush.layers);
        }
        if let Some(layers) = &mut model.player_net {
            flatten_layers(layers);
        }
        if let Some(layers) = &mut model.kamikaze_rate_net {
            flatten_layers(layers);
        }
        if let Some(layers) = &mut model.rebound_net {
            flatten_layers(layers);
        }
        if let Some(layers) = &mut model.lifecycle_net {
            flatten_layers(layers);
            let mut cache = [[0.0_f64; 6]; 16];
            for growing in 0..2 {
                for kind in 0..2 {
                    for sz_idx in 0..4 {
                        let size = (sz_idx + 3) as f64;
                        cache[growing * 8 + kind * 4 + sz_idx] = mlp_forward_vec::<6>(
                            layers,
                            &[
                                size / 30.0,
                                growing as f64,
                                0.0,
                                0.0,
                                kind as f64,
                                0.0,
                                0.0,
                                0.0,
                            ],
                        );
                    }
                }
            }
            model.lifecycle_idle_cache = Some(cache);
        }
        if let Some(layers) = &mut model.rect_net {
            flatten_layers(layers);
        }
        model.table = Some(model.build_table());
        Ok(model)
    }

    /// Learned scalar dissipation rate `gamma`.
    pub fn gamma_val(&self) -> f64 {
        self.gamma
    }

    /// Evaluate the learned force table on an enemy-player offset `(dx, dy)` and `kind`.
    pub fn eval_force(&self, dx: f64, dy: f64, kind: usize) -> (f64, f64) {
        self.force_fast(dx, dy, kind)
    }

    /// Evaluate whether the loaded pair-collision MLP predicts a collision on two enemy states
    /// (`[x, y, vx, vy, size, kind, rate]`).
    pub fn eval_pair_collision(&self, a: [f64; 7], b: [f64; 7]) -> bool {
        let Some(collision) = &self.collision else {
            return false;
        };
        if (a[0] - b[0]).hypot(a[1] - b[1]) > collision.near {
            return false;
        }
        let body_a = Body {
            x: a[0],
            y: a[1],
            vx: a[2],
            vy: a[3],
            size: a[4],
            uncertainty: 0.0,
            kind: a[5] as usize,
            rate: a[6],
            moves: true,
            blast: false,
            growing: false,
            dying: false,
            collision_delay: false,
            diagnostic_id: None,
            inside: true,
        };
        let body_b = Body {
            x: b[0],
            y: b[1],
            vx: b[2],
            vy: b[3],
            size: b[4],
            uncertainty: 0.0,
            kind: b[5] as usize,
            rate: b[6],
            moves: true,
            blast: false,
            growing: false,
            dying: false,
            collision_delay: false,
            diagnostic_id: None,
            inside: true,
        };
        let logit = mlp_forward(&collision.layers, &pair_features(&body_a, &body_b));
        sigmoid(logit) > collision_threshold()
    }

    /// Sample the network's force on the grid, on all cores.
    fn build_table(&self) -> ForceTable {
        let side = table_side();
        let threads = crate::worker_threads();
        let mut values = Vec::with_capacity(TABLE_KINDS);
        for kind in 0..TABLE_KINDS {
            let mut grid = vec![[0.0_f32; 2]; side * side];
            let chunk = side.div_ceil(threads).max(1);
            std::thread::scope(|scope| {
                for (index, rows) in grid.chunks_mut(chunk * side).enumerate() {
                    scope.spawn(move || {
                        for (local, cell) in rows.iter_mut().enumerate() {
                            let row = index * chunk + local / side;
                            let column = local % side;
                            let dy = row as f64 * TABLE_STEP - TABLE_RANGE;
                            let dx = column as f64 * TABLE_STEP - TABLE_RANGE;
                            let (fx, fy) = self.force(dx, dy, kind);
                            *cell = [fx as f32, fy as f32];
                        }
                    });
                }
            });
            values.push(grid);
        }
        ForceTable { values }
    }

    /// The force from the table (bilinear). Falls back to the network if there is no table.
    #[inline]
    fn force_fast(&self, dx: f64, dy: f64, kind: usize) -> (f64, f64) {
        if kind == 1 && let Some(acceleration) = self.kamikaze_acceleration {
            let component = |offset: f64| if offset > 0.0 { -acceleration } else if offset < 0.0 { acceleration } else { 0.0 };
            return (component(dx), component(dy));
        }
        let Some(table) = &self.table else {
            return self.force(dx, dy, kind);
        };
        let side = table_side();
        let grid = &table.values[kind.min(TABLE_KINDS - 1)];
        let limit = (side - 1) as f64 - 1e-9;
        let fx = ((dx.clamp(-TABLE_RANGE, TABLE_RANGE) + TABLE_RANGE) / TABLE_STEP).min(limit);
        let fy = ((dy.clamp(-TABLE_RANGE, TABLE_RANGE) + TABLE_RANGE) / TABLE_STEP).min(limit);
        let (cx, cy) = (fx as usize, fy as usize);
        let (tx, ty) = (fx - cx as f64, fy - cy as f64);
        let at = |row: usize, column: usize| grid[row * side + column];
        let (a, b, c, d) = (
            at(cy, cx),
            at(cy, cx + 1),
            at(cy + 1, cx),
            at(cy + 1, cx + 1),
        );
        let mix = |i: usize| {
            let top = f64::from(a[i]) * (1.0 - tx) + f64::from(b[i]) * tx;
            let bottom = f64::from(c[i]) * (1.0 - tx) + f64::from(d[i]) * tx;
            top * (1.0 - ty) + bottom * ty
        };
        (mix(0), mix(1))
    }

    /// Force on an enemy at `(dx, dy)` from the player: `-dU/d(offset)`.
    fn force(&self, dx: f64, dy: f64, kind: usize) -> (f64, f64) {
        let mut input = vec![0.0; 7];
        input[0] = dx / 64.0;
        input[1] = dy / 64.0;
        input[2 + kind.min(4)] = 1.0;
        let mut activations: Vec<Vec<f64>> = vec![input];
        let last = self.layers.len().saturating_sub(1);
        for (index, layer) in self.layers.iter().enumerate() {
            let previous = &activations[index];
            let mut next = Vec::with_capacity(layer.bias.len());
            for (row, bias) in layer.weights.iter().zip(&layer.bias) {
                let mut sum = *bias;
                for (weight, value) in row.iter().zip(previous) {
                    sum += weight * value;
                }
                next.push(if index == last { sum } else { sum.tanh() });
            }
            activations.push(next);
        }
        // Back-propagate d(output)/d(input).
        let mut gradient = vec![1.0];
        for index in (0..self.layers.len()).rev() {
            if index != last {
                for (value, activation) in gradient.iter_mut().zip(&activations[index + 1]) {
                    *value *= 1.0 - activation * activation;
                }
            }
            let layer = &self.layers[index];
            let width = activations[index].len();
            let mut previous = vec![0.0; width];
            for (row, upstream) in layer.weights.iter().zip(&gradient) {
                for (slot, weight) in previous.iter_mut().zip(row) {
                    *slot += weight * upstream;
                }
            }
            gradient = previous;
        }
        (-gradient[0] / 64.0, -gradient[1] / 64.0)
    }
}

#[derive(Clone, Copy, Debug)]
struct Body {
    x: f64,
    y: f64,
    vx: f64,
    vy: f64,
    size: f64,
    uncertainty: f64,
    kind: usize,
    rate: f64,
    moves: bool,
    /// An explosion: fixed centre, size follows the learned law.
    blast: bool,
    growing: bool,
    /// Marked for removal; a predicted pair collision may remain for one extra frame.
    dying: bool,
    /// Collision predictions use a one-frame-ahead feature; keep the body for that frame.
    collision_delay: bool,
    /// Index of the initial observed enemy, used only in diagnostics.
    diagnostic_id: Option<usize>,
    /// Has been seen between x = 1 and x = 128. Only such enemies bounce off the arena edge.
    inside: bool,
}

/// QUICK CHECK ONLY: perception noise. `HNN_NOISE_PX` (pixels, default 0 = off) is the standard
/// deviation of an independent error on every enemy position on every frame. Velocity gets
/// `sigma * HNN_NOISE_VEL / rate`; the default factor sqrt(2) is a two-frame difference, and
/// a five-frame linear fit gives about 0.35. A factor of 0 leaves velocity exact.
fn noise_sigma() -> f64 {
    static VALUE: OnceLock<f64> = OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("HNN_NOISE_PX")
            .ok()
            .and_then(|t| t.parse().ok())
            .unwrap_or(0.0)
    })
}

fn gaussian() -> f64 {
    use std::cell::Cell;
    thread_local!(static STATE: Cell<u64> = const { Cell::new(0x2545_F491_4F6C_DD1D) });
    STATE.with(|state| {
        let mut sum = 0.0;
        for _ in 0..12 {
            let mut x = state.get();
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            state.set(x);
            sum += (x >> 11) as f64 / (1u64 << 53) as f64;
        }
        sum - 6.0
    })
}

fn read_bodies(model: &PhysicsModel, game: &NativeGame) -> Vec<Body> {
    let mut bodies = if crate::observe::full() {
        read_observed_bodies(model, game.difficulty())
    } else {
        let mut exact = read_exact_bodies(game);
        if crate::observe::enabled() {
            for (body, observed) in exact
                .iter_mut()
                .zip(read_observed_bodies(model, game.difficulty()))
            {
                if crate::observe::replace("velocity") {
                    body.vx = observed.vx * observed.rate / body.rate.abs().max(0.2);
                    body.vy = observed.vy * observed.rate / body.rate.abs().max(0.2);
                }
                if crate::observe::replace("clock") {
                    body.rate = observed.rate;
                }
                if crate::observe::replace("growing") {
                    body.growing = observed.growing;
                }
                if crate::observe::replace("dying") {
                    body.dying = observed.dying;
                }
                if crate::observe::replace("inside") {
                    body.inside = observed.inside;
                }
            }
        }
        exact
    };
    if crate::observe::full() && std::env::var_os("HNN_OBS_DIAGNOSTIC").is_some() {
        let tracks = crate::observe::tracks();
        let predicted_global = if crate::observe::learned() {
            crate::observe::infer(&tracks).0
        } else {
            bodies
                .iter()
                .find(|b| b.moves && b.kind == 0)
                .map_or(1.0, |b| b.rate)
        };
        let view = game.privileged_view();
        let true_global = view.speed.to_double() * view.freeze_rate.to_double();
        crate::observe::label_error(0, predicted_global, true_global);
        if std::env::var("HNN_OBS_SMOOTHER").ok().as_deref() == Some("1") {
            crate::observe::global_rate_diagnostic(predicted_global, true_global);
        }
        // Serial identities are used only to align diagnostics, never to choose a track.
        let truth: std::collections::BTreeMap<_, _> = game.enemy_serials().into_iter().flatten()
            .zip(game.enemies()).filter(|(_, enemy)| enemy.personality < 2)
            .map(|(serial, _)| *serial).zip(read_exact_bodies(game)).collect();
        let estimates: std::collections::BTreeMap<_, _> = tracks.iter().zip(&bodies)
            .map(|(track, body)| (track.id, body)).collect();
        for track in &tracks {
            let Some((body, exact)) = estimates.get(&track.id).zip(track.serial.and_then(|id| truth.get(&id))) else {
                continue;
            };
            if body.moves {
                if std::env::var("HNN_OBS_SMOOTHER").ok().as_deref() == Some("1") {
                    let sample = track.samples.back().unwrap();
                    let near = (sample.x - sample.player_x).hypot(sample.y - sample.player_y) < 26.0;
                    let bounced = crate::observe::diagnostic_wall_bounce(track.id, exact.x, exact.y, exact.size, exact.vx, exact.vy);
                    let category = if bounced { 3 } else if near { 2 } else if track.recent_event() { 1 } else { 0 };
                    let ex = (body.x - exact.x).abs();
                    let ey = (body.y - exact.y).abs();
                    let evx = (body.vx * body.rate - exact.vx * exact.rate).abs();
                    let evy = (body.vy * body.rate - exact.vy * exact.rate).abs();
                    crate::observe::smoother_diagnostic(category, (evx + evy) * 0.5, (ex + ey) * 0.5,
                        ex <= 2.0 * body.uncertainty && ey <= 2.0 * body.uncertainty);
                }
                crate::observe::label_error(1, body.vx, exact.vx);
                crate::observe::label_error(1, body.vy, exact.vy);
                if body.kind == 1 {
                    crate::observe::label_error(
                        2,
                        body.rate / predicted_global.max(0.01),
                        exact.rate / true_global.max(0.01),
                    );
                }
            }
            let samples: Vec<_> = track.samples.iter().collect();
            let category = if samples.len() < 2 {
                0
            } else if samples.len() >= 3 {
                let n = samples.len();
                let (a, b, c) = (samples[n - 3], samples[n - 2], samples[n - 1]);
                if ((c.x - b.x) - (b.x - a.x)).hypot((c.y - b.y) - (b.y - a.y)) > 0.15 {
                    1
                } else if !body.moves {
                    2
                } else {
                    3
                }
            } else if !body.moves {
                2
            } else {
                3
            };
            let error = (body.vx * body.rate - exact.vx * exact.rate)
                .hypot(body.vy * body.rate - exact.vy * exact.rate);
            let rate_error = (body.rate - exact.rate).abs() / exact.rate.abs().max(0.01);
            crate::observe::diagnostic(category, error, rate_error);
        }
    }
    let sigma = noise_sigma();
    if sigma > 0.0 {
        for body in bodies.iter_mut().filter(|body| body.moves) {
            body.x += sigma * gaussian();
            body.y += sigma * gaussian();
            let factor = std::env::var("HNN_NOISE_VEL")
                .ok()
                .and_then(|text| text.parse::<f64>().ok())
                .unwrap_or(std::f64::consts::SQRT_2);
            let velocity_sigma = sigma * factor / body.rate.abs().max(0.2);
            body.vx += velocity_sigma * gaussian();
            body.vy += velocity_sigma * gaussian();
        }
    }
    bodies
}

// Mean observed normal-enemy rate estimates in 500-frame bins, seeds 31000..31012.
fn tempo_curve(difficulty: u8, frame: usize) -> f64 {
    let curves = [
        [
            0.82084, 0.84257, 0.85804, 0.87625, 0.89212, 0.90931, 0.92586, 0.94234, 0.95599,
            0.97225, 0.99060, 1.00588, 1.02077, 1.04046, 1.05639, 1.07190,
        ],
        [
            1.06273, 1.14345, 1.20422, 1.27162, 1.33377, 1.39763, 1.46070, 1.52022, 1.58310,
            1.63818, 1.70014, 1.75837, 1.81568, 1.87886, 1.93304, 1.98375,
        ],
        [
            1.77803, 1.99075, 2.14936, 2.30759, 2.43065, 2.54737, 2.64700, 2.72902, 2.79719,
            2.85231, 2.89670, 2.92680, 2.94687, 2.96038, 2.97220, 2.97896,
        ],
    ];
    let curve = &curves[usize::from(difficulty.saturating_sub(1).min(2))];
    let position = ((frame as f64 - 250.0) / 500.0).clamp(0.0, 15.0);
    let lo = position as usize;
    let hi = (lo + 1).min(15);
    curve[lo] + (curve[hi] - curve[lo]) * (position - lo as f64)
}

fn read_observed_bodies(model: &PhysicsModel, difficulty: u8) -> Vec<Body> {
    let tracks = crate::observe::tracks();
    if crate::observe::learned() {
        let (global, estimates) = crate::observe::infer(&tracks);
        return tracks
            .into_iter()
            .zip(estimates)
            .filter_map(|(track, estimate)| {
                let sample = *track.samples.back()?;
                let mut displacement = (0.0, 0.0);
                if track.samples.len() >= 2 {
                    let previous = track.samples[track.samples.len() - 2];
                    let shift = if sample.kind == -1 {
                        (sample.size - previous.size) * 0.5
                    } else {
                        0.0
                    };
                    displacement = (sample.x - previous.x + shift, sample.y - previous.y + shift);
                }
                let (vx, vy, factor) =
                    estimate.unwrap_or((displacement.0 / global, displacement.1 / global, 1.0));
                let moves = sample.kind >= 0;
                Some(Body {
                    x: sample.x,
                    y: sample.y,
                    vx,
                    vy,
                    size: if moves {
                        sample.size.max(ADULT_SIZE)
                    } else {
                        sample.size
                    },
                    uncertainty: 0.0,
                    kind: usize::from(sample.kind == 1),
                    rate: global * factor,
                    moves,
                    blast: sample.kind == -1,
                    growing: track.growing(),
                    dying: false,
                    collision_delay: false,
                    diagnostic_id: None,
                    inside: track.inside,
                })
            })
            .collect();
    }
    let use_rate = crate::observe::rate_enabled();
    let rates: Vec<Option<f64>> = tracks
        .iter()
        .map(|track| {
            if !use_rate {
                return None;
            }
            if track.samples.back().is_none_or(|s| s.kind != 0)
                && std::env::var_os("HNN_OBS_KAMIKAZE_PROBE").is_none()
            {
                return None;
            }
            let samples: Vec<_> = track.samples.iter().collect();
            let mut numerator = 0.0;
            let mut denominator = 0.0;
            for triple in samples.windows(3) {
                let (a, b, c) = (triple[0], triple[1], triple[2]);
                if b.kind < 0 {
                    continue;
                }
                let (dx, dy) = (b.x - a.x, b.y - a.y);
                let (nx, ny) = (c.x - b.x, c.y - b.y);
                let (fx, fy) =
                    model.force_fast(b.x - c.player_x, b.y - c.player_y, usize::from(b.kind == 1));
                let (ax, ay) = (nx - (1.0 - model.gamma) * dx, ny - (1.0 - model.gamma) * dy);
                // Discard abrupt collision and bounce transitions.
                if ax.hypot(ay) > 0.15 {
                    continue;
                }
                numerator += ax * fx + ay * fy;
                denominator += fx * fx + fy * fy;
            }
            (denominator > 1e-8).then_some((numerator / denominator).clamp(0.2, 5.0))
        })
        .collect();
    let mut normals: Vec<_> = tracks
        .iter()
        .zip(&rates)
        .filter_map(|(t, r)| (t.samples.back()?.kind == 0).then_some(*r).flatten())
        .collect();
    normals.sort_by(f64::total_cmp);
    if std::env::var_os("HNN_OBS_KAMIKAZE_PROBE").is_some() {
        if let Some(global) = normals.get(normals.len() / 2) {
            let frame = crate::observe::frame();
            if frame % 4 == 0 {
                for (track, rate) in tracks.iter().zip(&rates) {
                    if let (Some(sample), Some(rate)) = (track.samples.back(), rate) {
                        if sample.kind == 1 {
                            eprintln!(
                                "probe {frame} {} {} {:.5} {:.5} {:.5}",
                                track.id,
                                track.age,
                                (sample.x - sample.player_x).hypot(sample.y - sample.player_y),
                                rate,
                                global
                            );
                        }
                    }
                }
            }
        }
    }
    if std::env::var_os("HNN_OBS_TEMPO_DATA").is_some() {
        if let Some(normal_rate) = normals.get(normals.len() / 2) {
            crate::observe::tempo_sample(*normal_rate);
        }
    }
    let shared_rate = if use_rate {
        crate::observe::global_rate(
            normals.get(normals.len() / 2).copied(),
            tempo_curve(difficulty, crate::observe::frame()),
        )
    } else {
        1.0
    };
    tracks
        .into_iter()
        .zip(rates)
        .filter_map(|(track, _estimate)| {
            let sample = *track.samples.back()?;
            let (mut vx, mut vy) = track.velocity();
            let centre_correction = sample.kind == -1 && crate::observe::centre_enabled();
            let rate = if use_rate {
                (shared_rate
                    * if sample.kind == 1 {
                        track.speed_factor
                    } else {
                        1.0
                    })
                .clamp(0.2, 5.0)
            } else {
                1.0
            };
            if use_rate {
                if track.samples.len() >= 2 {
                    let previous = track.samples[track.samples.len() - 2];
                    vx = sample.x - previous.x;
                    vy = sample.y - previous.y;
                    if centre_correction {
                        let shift = (sample.size - previous.size) * 0.5;
                        vx += shift;
                        vy += shift;
                    }
                }
                vx /= rate;
                vy /= rate;
            } else if centre_correction {
                let shift = track.size_velocity() * 0.5;
                vx += shift;
                vy += shift;
            }
            if let Some((smoothed_x, smoothed_y)) = track.smoothed_velocity() {
                vx = smoothed_x / rate;
                vy = smoothed_y / rate;
            }
            let moves = sample.kind >= 0;
            Some(Body {
                x: sample.x,
                y: sample.y,
                vx,
                vy,
                size: if moves {
                    sample.size.max(ADULT_SIZE)
                } else {
                    sample.size
                },
                uncertainty: track.position_sigma(),
                kind: usize::from(sample.kind == 1),
                rate,
                moves,
                blast: sample.kind == -1,
                growing: track.growing(),
                dying: false,
                collision_delay: false,
                    diagnostic_id: None,
                inside: track.inside,
            })
        })
        .collect()
}

fn read_exact_bodies(game: &NativeGame) -> Vec<Body> {
    let view = game.privileged_view();
    let step = view.speed.to_double() * view.freeze_rate.to_double();
    game.enemies()
        .iter()
        // Bonus and bomb pickups are not threats.
        .filter(|enemy| enemy.personality < 2)
        .map(|enemy| {
            let moves = enemy.personality >= 0;
            Body {
                x: enemy.x.to_double(),
                y: enemy.y.to_double(),
                vx: enemy.vx.to_double(),
                vy: enemy.vy.to_double(),
                size: if moves {
                    enemy.size.to_double().max(ADULT_SIZE)
                } else {
                    enemy.size.to_double()
                },
                uncertainty: 0.0,
                kind: usize::from(enemy.personality == 1),
                rate: step * enemy.speed.to_double(),
                moves,
                blast: enemy.personality == -1,
                growing: enemy.isizing,
                dying: enemy.is_dying,
                collision_delay: false,
                    diagnostic_id: None,
                inside: enemy.inside,
            }
        })
        .collect()
}

const DIRECTIONS: [(f64, f64); 9] = [
    (0.0, 0.0),
    (-1.0, 0.0),
    (1.0, 0.0),
    (0.0, -1.0),
    (0.0, 1.0),
    (-1.0, -1.0),
    (1.0, -1.0),
    (-1.0, 1.0),
    (1.0, 1.0),
];

/// Features of an enemy pair; must match `pair_features` in `hnn/events.py`.
fn pair_features(a: &Body, b: &Body) -> [f64; 10] {
    let mut f = [0.0; 10];
    for (slot, step) in [0.0, 1.0].iter().enumerate() {
        let (ax, ay) = (a.x + a.vx * a.rate * step, a.y + a.vy * a.rate * step);
        let (bx, by) = (b.x + b.vx * b.rate * step, b.y + b.vy * b.rate * step);
        let ox = (ax + a.size).min(bx + b.size) - ax.max(bx);
        let oy = (ay + a.size).min(by + b.size) - ay.max(by);
        f[slot * 3] = ox / 4.0;
        f[slot * 3 + 1] = oy / 4.0;
        f[slot * 3 + 2] = ox.min(oy) / 4.0;
    }
    f[6] = a.size / 4.0;
    f[7] = b.size / 4.0;
    f[8] = a.kind as f64;
    f[9] = b.kind as f64;
    f
}

/// Apply the learned event layer for one frame: remove enemies that were marked dying
/// (a kamikaze leaves an explosion), mark new colliding pairs, and grow or shrink explosions.
fn apply_events(model: &PhysicsModel, enemies: &mut Vec<Body>) {
    let (Some(collision), Some(blast)) = (&model.collision, &model.blast) else {
        return;
    };
    // Explosions follow the size law around a fixed centre.
    for body in enemies.iter_mut().filter(|body| body.blast) {
        let centre = (body.x + body.size / 2.0, body.y + body.size / 2.0);
        if body.growing {
            body.size += blast.rate;
            if body.size >= blast.peak {
                body.growing = false;
            }
        } else {
            body.size -= blast.rate;
        }
        body.x = centre.0 - body.size / 2.0;
        body.y = centre.1 - body.size / 2.0;
    }
    enemies.retain(|body| !body.blast || body.size > 0.0);

    // Enemies marked on the previous frame leave now.
    let mut born = Vec::new();
    enemies.retain_mut(|body| {
        if body.dying && !body.blast {
            if body.collision_delay {
                body.collision_delay = false;
                return true;
            }
            if body.kind == 1 {
                born.push(Body {
                    x: body.x + body.size / 2.0 - blast.start / 2.0,
                    y: body.y + body.size / 2.0 - blast.start / 2.0,
                    vx: 0.0,
                    vy: 0.0,
                    size: blast.start,
                    uncertainty: body.uncertainty,
                    kind: 0,
                    rate: 1.0,
                    moves: false,
                    blast: true,
                    growing: true,
                    dying: false,
                    collision_delay: false,
                    diagnostic_id: None,
                    inside: true,
                });
            }
            false
        } else {
            true
        }
    });
    enemies.extend(born);

    // New collisions among enemies that are inside the arena.
    let threshold = collision_threshold();
    let count = enemies.len();
    let mut marks = Vec::new();
    for i in 0..count {
        for j in (i + 1)..count {
            let (a, b) = (&enemies[i], &enemies[j]);
            if a.blast || b.blast || a.dying || b.dying || !a.moves || !b.moves {
                continue;
            }
            if !(1.0..=128.0).contains(&a.x) || !(1.0..=128.0).contains(&b.x) {
                continue;
            }
            if (a.x - b.x).hypot(a.y - b.y) > collision.near {
                continue;
            }
            let logit = mlp_forward(&collision.layers, &pair_features(a, b));
            if 1.0 / (1.0 + (-logit).exp()) > threshold {
                marks.push((i, j));
            }
        }
    }
    for (i, j) in marks {
        enemies[i].dying = true;
        enemies[j].dying = true;
        enemies[i].collision_delay = true;
        enemies[j].collision_delay = true;
    }
}

fn hits(px: f64, py: f64, size: f64, body: &Body) -> bool {
    static MARGIN_K: OnceLock<f64> = OnceLock::new();
    static OBSERVED: OnceLock<bool> = OnceLock::new();
    static SMOOTHER: OnceLock<bool> = OnceLock::new();
    let k = *MARGIN_K.get_or_init(|| {
        std::env::var("HNN_MARGIN_K")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|value| value.is_finite())
            .unwrap_or(0.0)
            .clamp(0.0, 10.0)
    });
    let size = if k > 0.0 && *OBSERVED.get_or_init(crate::observe::full) {
        size + k * if *SMOOTHER.get_or_init(|| std::env::var("HNN_OBS_SMOOTHER").ok().as_deref() == Some("1")) {
            body.uncertainty
        } else {
            crate::observe::position_uncertainty()
        }
    } else {
        size
    };
    px + size - 1.0 > body.x
        && py + size - 1.0 > body.y
        && px - size + 1.0 < body.x + body.size
        && py - size + 1.0 < body.y + body.size
}

fn wall_penalty(x: f64, y: f64) -> f64 {
    (8.0 - x).max(0.0) + (x - 120.0).max(0.0) + (8.0 - y).max(0.0) + (y - 120.0).max(0.0)
}

/// What one imagined rollout produced.
#[derive(Clone, Debug)]
pub struct Rollout {
    pub cost: f64,
    /// First frame on which the model predicts a hit, if any.
    pub first_hit: Option<u32>,
    /// Enemy `x, y, size` after `snapshot_at` frames, in the engine's enemy order.
    pub snapshot: Vec<[f64; 3]>,
    /// Initial enemy indices corresponding to the snapshot. Births have no index.
    pub snapshot_ids: Vec<Option<usize>>,
    /// Rectangles after the requested diagnostic horizon, in observed order.
    pub snapshot_rects: RectSnapshot,
    /// Samples every four frames when requested, up to the first hit.
    pub samples: Vec<Vec<[f64; 4]>>,
}

/// Roll the player and enemies forward while playing `direction`, and score the result.
fn rollout(
    model: &PhysicsModel,
    game: &NativeGame,
    bodies: &[Body],
    directions: &[(f64, f64)],
    horizon: u32,
    snapshot_at: u32,
) -> Rollout {
    rollout_inner(model, game, bodies, directions, horizon, snapshot_at, None)
}

fn rollout_inner(
    model: &PhysicsModel,
    game: &NativeGame,
    bodies: &[Body],
    directions: &[(f64, f64)],
    horizon: u32,
    snapshot_at: u32,
    pre_rects: Option<&[Vec<RectBody>]>,
) -> Rollout {
    let player = game.player();
    let size = player.size.to_double();
    let (mut px, mut py) = (player.x.to_double(), player.y.to_double());
    let (mut pvx, mut pvy) = (player.vx.to_double(), player.vy.to_double());
    let mut enemies = bodies.to_vec();
    let global_rate = if crate::observe::full() {
        let mut rates: Vec<_> = bodies.iter().filter(|body| body.moves && body.kind == 0).map(|body| body.rate).collect();
        rates.sort_by(f64::total_cmp);
        rates.get(rates.len() / 2).copied()
    } else {
        let view = game.privileged_view();
        Some(view.speed.to_double() * view.freeze_rate.to_double())
    };
    let mut rects = if pre_rects.is_some() {
        Vec::new()
    } else {
        let mut r = read_rects(game);
        if let Some(rect_net) = &model.rect_net {
            for rect in &mut r {
                rect.lethal = eval_rect_net(rect_net, rect, 0.0)[5] > 0.0;
            }
        }
        r
    };
    let game_speed = game.privileged_view().speed.to_double();
    let difficulty = game.difficulty();
    let law = model.rect.map(|mut law| {
        static RECT_RULES: OnceLock<bool> = OnceLock::new();
        if !*RECT_RULES.get_or_init(|| std::env::var("HNN_RECT_RULES").as_deref() != Ok("0")) {
            law.lethal_frames = 0;
            law.size_oscillation = false;
        }
        law
    });
    let speeds = law.map_or((0.0, 0.0), |law| model.bounce_speeds(game, &law, bodies));
    let rect_count = pre_rects
        .and_then(|frames| frames.first())
        .map_or(rects.len(), Vec::len);
    let mut cost = 0.0;
    let mut clearance = f64::INFINITY;
    let mut first_hit = None;
    let mut snapshot = Vec::new();
    let mut snapshot_ids = Vec::new();
    let mut snapshot_rects = Vec::new();
    let mut samples = Vec::new();

    for frame in 1..=horizon {
        // The engine checks for a hit first, then moves the player, then moves the enemies.
        let cur_rects: &[RectBody] = if let Some(pre) = pre_rects {
            &pre[(frame - 1) as usize]
        } else {
            &rects
        };
        let rect_hit = if model.rect_net.is_some() {
            cur_rects.iter().any(|rect| rect.lethal && rect_hits(px, py, size, rect))
        } else {
            law.is_some_and(|law| {
                cur_rects
                    .iter()
                    .any(|rect| rect_lethal(rect, &law) && rect_hits(px, py, size, rect))
            })
        };
        if rect_hit || enemies.iter().any(|body| hits(px, py, size, body)) {
            cost += 5_000.0 - 50.0 * f64::from(frame);
            clearance = 0.0;
            first_hit = Some(frame);
            break;
        }
        let direction = directions
            .get((frame - 1) as usize)
            .or_else(|| directions.last())
            .copied()
            .unwrap_or((0.0, 0.0));
        if let Some(player_net) = &model.player_net {
            let axis_shared = player_net
                .first()
                .and_then(|layer| layer.weights.first())
                .is_some_and(|row| row.len() == 3);
            if axis_shared {
                let dx = mlp_forward_vec::<2>(
                    player_net,
                    &[(px - 64.0) / 64.0, pvx / 3.0, direction.0],
                );
                let dy = mlp_forward_vec::<2>(
                    player_net,
                    &[(py - 64.0) / 64.0, pvy / 3.0, direction.1],
                );
                px += dx[0];
                pvx += dx[1];
                py += dy[0];
                pvy += dy[1];
            } else {
                let input = [
                    (px - 64.0) / 64.0,
                    (py - 64.0) / 64.0,
                    pvx / 3.0,
                    pvy / 3.0,
                    direction.0,
                    direction.1,
                ];
                let delta = mlp_forward_vec::<4>(player_net, &input);
                px += delta[0];
                py += delta[1];
                pvx += delta[2];
                pvy += delta[3];
            }
        } else {
            pvx = 0.8 * pvx + 0.5 * direction.0;
            pvy = 0.8 * pvy + 0.5 * direction.1;
            px = (px + pvx).clamp(2.0, 125.0);
            py = (py + pvy).clamp(2.0, 125.0);
        }
        // Expected cost of standing where a new enemy is likely to appear.
        if let Some(spawn) = &model.spawn {
            for point in &spawn.points {
                if (px - point.x).hypot(py - point.y) < spawn.radius {
                    let rate = point.rate_default
                        + point
                            .rate_by_rects
                            .get(&rect_count.to_string())
                            .copied()
                            .unwrap_or(0.0);
                    cost += rate * (5_000.0 - 50.0 * f64::from(frame));
                }
            }
        }
        let mut gap = f64::INFINITY;
        let (margin, radius) = kamikaze_margin();
        for body in &mut enemies {
            if margin > 0.0 && body.kind == 1 && body.moves {
                let distance = (px - body.x - body.size / 2.0).hypot(py - body.y - body.size / 2.0);
                if distance < radius {
                    cost += margin * (radius - distance) / radius;
                }
            }
            if body.moves {
                if body.kind == 1 {
                    if let (Some(rate_net), Some(global)) = (&model.kamikaze_rate_net, global_rate)
                        && global > 1e-6
                    {
                        let dx_abs = (body.x - px).abs();
                        let dy_abs = (body.y - py).abs();
                        let dist = dx_abs.hypot(dy_abs);
                        let input = [
                            dx_abs / 64.0,
                            dy_abs / 64.0,
                            dist / 64.0,
                            body.rate / global,
                            1.0,
                        ];
                        let dr_rel = mlp_forward_vec::<1>(rate_net, &input)[0];
                        body.rate = (body.rate + global * dr_rel).max(0.0);
                    } else if let (Some(law), Some(global)) = (model.kamikaze_rate, global_rate) {
                        if (body.x - px).hypot(body.y - py) <= law.radius {
                            body.rate -= law.step * global;
                        } else if body.rate < global {
                            body.rate += law.step * global;
                        } else {
                            body.rate = global;
                        }
                    }
                }
                let (fx, fy) = model.force_fast(body.x - px, body.y - py, body.kind);
                body.vx += fx - model.gamma * body.vx;
                body.vy += fy - model.gamma * body.vy;
                if let Some(rebound_net) = &model.rebound_net {
                    for rect in cur_rects {
                        let is_lethal = if model.rect_net.is_some() {
                            rect.lethal
                        } else {
                            law.is_some_and(|l| rect_lethal(rect, &l))
                        };
                        if is_lethal && rect_overlaps_for_rebound(body, rect) {
                            apply_rebound_net(rebound_net, body, Some(rect), game_speed, difficulty);
                        }
                    }
                    if body.inside && near_arena_wall(body) {
                        apply_rebound_net(rebound_net, body, None, game_speed, difficulty);
                    }
                } else {
                    if let Some(law) = &law {
                        for rect in cur_rects {
                            bounce_off(body, rect, law, speeds);
                        }
                    }
                    // Arena edge: an enemy that has entered turns around at the edge. The test uses
                    // the position before this frame's move. Speed is kept; only the sign flips.
                    if body.inside {
                        if body.y >= 129.0 - body.size {
                            body.vy = -body.vy.abs();
                        } else if body.y <= -2.0 {
                            body.vy = body.vy.abs();
                        }
                        if body.x >= 129.0 - body.size {
                            body.vx = -body.vx.abs();
                        } else if body.x <= -2.0 {
                            body.vx = body.vx.abs();
                        }
                    }
                }
                body.x += body.rate * body.vx;
                body.y += body.rate * body.vy;
                body.inside |= (1.0..=128.0).contains(&body.x);
            } else if body.blast {
                // An explosion can be pushed. It keeps the velocity it has, losing the
                // same fraction to friction as an enemy does (seen in the data: 0.99 per frame).
                body.vx -= model.gamma * body.vx;
                body.vy -= model.gamma * body.vy;
                // Lethal rectangles push explosions away like any other enemy (seen in replays).
                if let Some(rebound_net) = &model.rebound_net {
                    for rect in cur_rects {
                        let is_lethal = if model.rect_net.is_some() {
                            rect.lethal
                        } else {
                            law.is_some_and(|l| rect_lethal(rect, &l))
                        };
                        if is_lethal && rect_overlaps_for_rebound(body, rect) {
                            apply_rebound_net(rebound_net, body, Some(rect), game_speed, difficulty);
                        }
                    }
                } else if let Some(law) = &law {
                    for rect in cur_rects {
                        bounce_off(body, rect, law, speeds);
                    }
                }
                body.x += body.rate * body.vx;
                body.y += body.rate * body.vy;
            }
            gap = gap.min(box_clearance(px, py, size, body.x, body.y, body.size));
        }
        if model.lifecycle_net.is_none() && model.rect_net.is_none() {
            apply_events(model, &mut enemies);
            if let Some(law) = law {
                for rect in &mut rects {
                    if let Some(target) = law.narrow_target.filter(|_| rect.moving) {
                        if (rect.w - 24.0).abs() < 0.01 && (rect.h - 64.0).abs() < 0.01 {
                            rect.vy = if target == rect.y { 0.0 } else { (target - rect.y).signum() * rect.vy.abs() };
                        } else if (rect.w - 64.0).abs() < 0.01 && (rect.h - 24.0).abs() < 0.01 {
                            rect.vx = if target == rect.x { 0.0 } else { (target - rect.x).signum() * rect.vx.abs() };
                        }
                    }
                    rect.x += rect.vx;
                    rect.y += rect.vy;
                    if law.size_oscillation {
                        if rect.oscillating[0] { rect.vw = -rect.vw; }
                        if rect.oscillating[1] { rect.vh = -rect.vh; }
                    }
                    rect.w = (rect.w + rect.vw).max(0.0);
                    rect.h = (rect.h + rect.vh).max(0.0);
                    if let (true, Some(crush)) = (rect.moving, &model.crush) {
                        for body in enemies.iter_mut().filter(|body| !body.blast && !body.dying) {
                            let (ox, oy) = (
                                (body.x + body.size).min(rect.x + rect.w) - body.x.max(rect.x),
                                (body.y + body.size).min(rect.y + rect.h) - body.y.max(rect.y),
                            );
                            if ox <= 0.0 || oy <= 0.0 || !body.moves {
                                continue;
                            }
                            let wall = body
                                .x
                                .min(body.y)
                                .min(128.0 - body.x - body.size)
                                .min(128.0 - body.y - body.size);
                            let input = [
                                ox / 4.0,
                                oy / 4.0,
                                ox.min(oy) / 4.0,
                                rect.vx,
                                rect.vy,
                                rect.vw,
                                rect.vh,
                                rect.w / 64.0,
                                rect.h / 64.0,
                                body.size / 4.0,
                                body.kind as f64,
                                body.vx * body.rate,
                                body.vy * body.rate,
                                wall / 16.0,
                            ];
                            let scaled: Vec<f64> = input
                                .iter()
                                .zip(crush.mean.iter().zip(&crush.std))
                                .map(|(value, (mean, std))| (value - mean) / std)
                                .collect();
                            let logit = mlp_forward(&crush.layers, &scaled);
                            if 1.0 / (1.0 + (-logit).exp()) > crush_threshold() {
                                body.dying = true;
                            }
                        }
                    }
                    let was_lethal = rect_lethal(rect, &law);
                    if law.lethal_frames > 0 && !rect.moving && rect.lethal_age.is_some_and(|age| age >= law.lethal_frames) {
                        rect.trend = -1.0;
                    }
                    rect.progress =
                        (rect.progress + rect.trend * law.sh_step).clamp(0.0, law.lethal_at);
                    if !rect.moving && rect.progress >= law.lethal_at - 1e-6 {
                        rect.lethal_age = if was_lethal { rect.lethal_age.map(|age| age + 1) } else { Some(1) };
                    } else {
                        rect.lethal_age = None;
                    }
                    if rect_lethal(rect, &law) {
                        gap = gap.min(rect_gap(px, py, size, rect));
                        // Measured from data: when a static rectangle turns lethal, 46 of 47
                        // enemies inside it were flagged dying on the next frame.
                        if !was_lethal && !rect.moving {
                            for body in enemies.iter_mut().filter(|body| !body.blast) {
                                if body.x + body.size > rect.x
                                    && body.y + body.size > rect.y
                                    && body.x < rect.x + rect.w
                                    && body.y < rect.y + rect.h
                                {
                                    body.dying = true;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            let pair_collided = mark_pair_collisions(model, &enemies);
            let mut rect_lethal_ov = vec![false; enemies.len()];
            if let Some(pre) = pre_rects {
                let prev_rects = &pre[(frame - 1) as usize];
                let next_rects = &pre[frame as usize];
                for (prev, rect) in prev_rects.iter().zip(next_rects.iter()) {
                    record_lethal_rect_gap_and_overlap(
                        px,
                        py,
                        size,
                        rect,
                        prev.lethal,
                        &enemies,
                        &mut gap,
                        &mut rect_lethal_ov,
                    );
                }
            } else if let Some(rect_net) = &model.rect_net {
                for rect in &mut rects {
                    let was_lethal = rect.lethal;
                    step_rect_net(rect_net, rect);
                    record_lethal_rect_gap_and_overlap(
                        px,
                        py,
                        size,
                        rect,
                        was_lethal,
                        &enemies,
                        &mut gap,
                        &mut rect_lethal_ov,
                    );
                }
            } else if let Some(law) = law {
                for rect in &mut rects {
                    if let Some(target) = law.narrow_target.filter(|_| rect.moving) {
                        if (rect.w - 24.0).abs() < 0.01 && (rect.h - 64.0).abs() < 0.01 {
                            rect.vy = if target == rect.y { 0.0 } else { (target - rect.y).signum() * rect.vy.abs() };
                        } else if (rect.w - 64.0).abs() < 0.01 && (rect.h - 24.0).abs() < 0.01 {
                            rect.vx = if target == rect.x { 0.0 } else { (target - rect.x).signum() * rect.vx.abs() };
                        }
                    }
                    rect.x += rect.vx;
                    rect.y += rect.vy;
                    rect.w = (rect.w + rect.vw).max(0.0);
                    rect.h = (rect.h + rect.vh).max(0.0);
                    let was_lethal = rect_lethal(rect, &law);
                    rect.progress =
                        (rect.progress + rect.trend * law.sh_step).clamp(0.0, law.lethal_at);
                    rect.lethal = rect_lethal(rect, &law);
                    if rect.lethal {
                        gap = gap.min(rect_gap(px, py, size, rect));
                        if !was_lethal && !rect.moving {
                            for (idx, body) in enemies.iter().enumerate() {
                                if !body.blast
                                    && body.x + body.size > rect.x
                                    && body.y + body.size > rect.y
                                    && body.x < rect.x + rect.w
                                    && body.y < rect.y + rect.h
                                {
                                    rect_lethal_ov[idx] = true;
                                }
                            }
                        }
                    }
                }
            }
            if let Some(lifecycle_net) = &model.lifecycle_net {
                apply_lifecycle_net(
                    lifecycle_net,
                    model.lifecycle_idle_cache.as_ref(),
                    &mut enemies,
                    &pair_collided,
                    &rect_lethal_ov,
                );
            } else {
                for (idx, body) in enemies.iter_mut().enumerate() {
                    if !body.blast && rect_lethal_ov[idx] {
                        body.dying = true;
                    }
                }
                apply_events(model, &mut enemies);
            }
        }
        if frame == snapshot_at {
            let snap_rects = pre_rects.map_or(rects.as_slice(), |pre| &pre[frame as usize]);
            snapshot_rects = snap_rects.iter().map(|rect| [rect.x, rect.y, rect.w, rect.h, rect.progress, if rect.moving { 1.0 } else { 0.0 }]).collect();
            snapshot_ids = enemies.iter().map(|body| body.diagnostic_id).collect();
            snapshot = enemies
                .iter()
                .map(|body| [body.x, body.y, body.size])
                .collect();
        }
        if snapshot_at == u32::MAX && frame % 4 == 0 {
            samples.push(
                enemies
                    .iter()
                    .map(|body| {
                        [
                            body.x,
                            body.y,
                            body.size,
                            if body.blast { -1.0 } else { body.kind as f64 },
                        ]
                    })
                    .collect(),
            );
        }
        clearance = clearance.min(gap);
        if gap.is_finite() {
            cost += 12.0 / (gap + 1.0).powi(2);
        }
        cost += 0.05 * wall_penalty(px, py);
    }
    cost += GOAL_WEIGHT * (px - 64.0).hypot(py - 64.0);
    if clearance.is_finite() {
        cost += 8.0 * (-clearance / 3.0).exp();
    }
    Rollout {
        cost,
        first_hit,
        snapshot,
        snapshot_ids,
        snapshot_rects,
        samples,
    }
}

/// One imagined rollout for action number `index` (`Action::ALL` order). For diagnostics.
pub fn imagine(
    model: &PhysicsModel,
    game: &NativeGame,
    index: usize,
    horizon: u32,
    snapshot_at: u32,
) -> Rollout {
    let direction = DIRECTIONS.get(index).copied().unwrap_or((0.0, 0.0));
    rollout(
        model,
        game,
        &read_bodies(model, game),
        &[direction],
        horizon,
        snapshot_at,
    )
}

/// Diagnostic rollout under a sequence of action indices, one per frame.
pub fn imagine_actions(model: &PhysicsModel, game: &NativeGame, actions: &[usize]) -> Rollout {
    imagine_actions_at(model, game, actions, 0)
}

/// Diagnostic rollout with a snapshot of identified initial bodies at one frame.
pub fn imagine_actions_at(model: &PhysicsModel, game: &NativeGame, actions: &[usize], snapshot_at: u32) -> Rollout {
    let directions: Vec<_> = actions
        .iter()
        .map(|i| DIRECTIONS.get(*i).copied().unwrap_or((0.0, 0.0)))
        .collect();
    let mut bodies = read_bodies(model, game);
    for (index, body) in bodies.iter_mut().enumerate() {
        body.diagnostic_id = Some(index);
    }
    rollout(model, game, &bodies, &directions, actions.len() as u32, snapshot_at)
}

/// First frame on which a player standing still at `(px, py)` is hit, from learned rollouts.
/// Returns `horizon` when nothing arrives in time. Same frame numbering as the exact field.
fn arrival_at(
    model: &PhysicsModel,
    bodies: &[Body],
    px: f64,
    py: f64,
    size: f64,
    horizon: u32,
) -> f32 {
    let mut enemies: Vec<Body> = bodies.to_vec();
    for frame in 0..horizon {
        if enemies.iter().any(|body| hits(px, py, size, body)) {
            return (frame + 1) as f32;
        }
        for body in &mut enemies {
            if body.moves {
                let (fx, fy) = model.force_fast(body.x - px, body.y - py, body.kind);
                body.vx += fx - model.gamma * body.vx;
                body.vy += fy - model.gamma * body.vy;
                body.x += body.rate * body.vx;
                body.y += body.rate * body.vy;
            } else if body.blast {
                // An explosion can be pushed. It keeps the velocity it has, losing the
                // same fraction to friction as an enemy does (seen in the data: 0.99 per frame).
                body.vx -= model.gamma * body.vx;
                body.vy -= model.gamma * body.vy;
                body.x += body.rate * body.vx;
                body.y += body.rate * body.vy;
            }
        }
    }
    horizon as f32
}

/// The arrival-time field that the learned model predicts, on a `grid` x `grid` lattice.
/// Row-major, like the exact field.
pub fn arrival_field(
    model: &PhysicsModel,
    game: &NativeGame,
    grid: usize,
    horizon: u32,
) -> Vec<f32> {
    let bodies = read_bodies(model, game);
    let size = game.player().size.to_double();
    let mut field = Vec::with_capacity(grid * grid);
    for row in 0..grid {
        for column in 0..grid {
            let x = (column as f64 + 0.5) * 128.0 / grid as f64;
            let y = (row as f64 + 0.5) * 128.0 / grid as f64;
            field.push(arrival_at(model, &bodies, x, y, size, horizon));
        }
    }
    field
}

/// The action with the lowest rollout cost, and all nine costs.
pub fn choose(model: &PhysicsModel, game: &NativeGame, horizon: u32) -> (Action, [f64; 9]) {
    let bodies = read_bodies(model, game);
    LAST_BODIES.with(|last| *last.borrow_mut() = bodies.clone());
    choose_from_bodies(model, game, &bodies, horizon)
}

/// Faster `choose` for headless evaluation that skips cloning `LAST_BODIES`.
pub(crate) fn choose_fast(model: &PhysicsModel, game: &NativeGame, horizon: u32) -> (Action, [f64; 9]) {
    let bodies = read_bodies(model, game);
    choose_from_bodies(model, game, &bodies, horizon)
}

fn choose_from_bodies(
    model: &PhysicsModel,
    game: &NativeGame,
    bodies: &[Body],
    horizon: u32,
) -> (Action, [f64; 9]) {
    let pre_rects = model
        .rect_net
        .as_deref()
        .map(|rect_net| preroll_rect_net(rect_net, read_rects(game), horizon));
    let mut costs = [0.0; 9];
    let mut best = 0;
    for (index, direction) in DIRECTIONS.iter().enumerate() {
        costs[index] = rollout_inner(
            model,
            game,
            bodies,
            &[*direction],
            horizon,
            0,
            pre_rects.as_deref(),
        )
        .cost;
        if index == 0 {
            costs[index] += 0.25;
        }
        if costs[index] < costs[best] {
            best = index;
        }
    }
    let action = Action::ALL.get(best).copied().unwrap_or(Action::Neutral);
    (action, costs)
}

thread_local! {
    static LAST_BODIES: std::cell::RefCell<Vec<Body>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Reuse the planner's input, including any perception noise, for stream diagnostics.
pub fn stream_imagination(
    model: &PhysicsModel,
    game: &NativeGame,
    horizon: u32,
    chosen: usize,
    alternative: usize,
) -> (Vec<Option<u32>>, Vec<Vec<Vec<[f64; 4]>>>) {
    LAST_BODIES.with(|last| {
        let bodies = last.borrow();
        let mut hits = Vec::with_capacity(9);
        let mut paths = vec![Vec::new(), Vec::new()];
        for (index, direction) in DIRECTIONS.iter().enumerate() {
            let capture = index == chosen || index == alternative;
            let result = rollout(
                model,
                game,
                &bodies,
                &[*direction],
                horizon,
                if capture { u32::MAX } else { 0 },
            );
            hits.push(result.first_hit);
            if index == chosen {
                paths[0] = result.samples;
            } else if index == alternative {
                paths[1] = result.samples;
            }
        }
        (hits, paths)
    })
}

static MODEL: OnceLock<PhysicsModel> = OnceLock::new();

pub fn install(model: PhysicsModel) -> Result<(), String> {
    MODEL
        .set(model)
        .map_err(|_| "a physics model is already installed".to_owned())
}

pub fn installed() -> Option<&'static PhysicsModel> {
    MODEL.get()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small fixed network, so the test does not need a trained file.
    fn model() -> PhysicsModel {
        let layer = |inputs: usize, outputs: usize, seed: f64| Layer {
            weights: (0..outputs)
                .map(|row| {
                    (0..inputs)
                        .map(|col| ((row * 7 + col * 3) as f64 * 0.37 + seed).sin() * 0.4)
                        .collect()
                })
                .collect(),
            bias: (0..outputs)
                .map(|row| (row as f64 * 0.11 + seed).cos() * 0.1)
                .collect(),
            activation: Activation::Tanh,
            flat_weights: Vec::new(),
            in_dim: 0,
        };
        let mut model = PhysicsModel {
            layers: vec![layer(7, 12, 0.1), layer(12, 12, 0.7), layer(12, 1, 1.3)],
            gamma: 0.01,
            kamikaze_acceleration: None,
            kamikaze_rate: None,
            collision: None,
            blast: None,
            rect: None,
            crush: None,
            spawn: None,
            bounce_curve: std::collections::HashMap::new(),
            player_net: None,
            kamikaze_rate_net: None,
            rebound_net: None,
            lifecycle_net: None,
            rect_net: None,
            table: None,
            lifecycle_idle_cache: None,
        };
        model.table = Some(model.build_table());
        model
    }

    #[test]
    fn table_matches_the_network() {
        let model = model();
        let mut worst = 0.0_f64;
        for step in 0..400 {
            let dx = -120.0 + f64::from(step) * 0.6137;
            let dy = 95.0 - f64::from(step) * 0.5311;
            for kind in 0..2 {
                let exact = model.force(dx, dy, kind);
                let fast = model.force_fast(dx, dy, kind);
                worst = worst
                    .max((exact.0 - fast.0).abs())
                    .max((exact.1 - fast.1).abs());
            }
        }
        assert!(worst < 2e-4, "table differs from the network by {worst}");
    }

    #[test]
    fn tier1_zero_alloc_mlp_matches_legacy_forward() {
        let layers = vec![
            Layer {
                weights: vec![vec![0.4, -0.3, 0.2], vec![-0.1, 0.5, 0.7]],
                bias: vec![0.1, -0.2],
                activation: Activation::Tanh,
                flat_weights: Vec::new(),
                in_dim: 0,
            },
            Layer {
                weights: vec![vec![0.6, -0.8]],
                bias: vec![0.05],
                activation: Activation::Tanh,
                flat_weights: Vec::new(),
                in_dim: 0,
            },
        ];
        let input = [0.25, -0.5, 0.75];
        let mut cur = input.to_vec();
        for (idx, l) in layers.iter().enumerate() {
            let mut nxt = Vec::new();
            for (row, b) in l.weights.iter().zip(&l.bias) {
                let s: f64 = *b + row.iter().zip(&cur).map(|(w, v)| w * v).sum::<f64>();
                nxt.push(if idx + 1 == layers.len() { s } else { s.tanh() });
            }
            cur = nxt;
        }
        assert!((mlp_forward(&layers, &input) - cur[0]).abs() < 1e-12);
    }

    #[test]
    fn tier1_optional_nets_parse_and_rollout_without_hardcoded_laws() {
        let zero_layer = |ins: usize, outs: usize| {
            serde_json::json!({
                "weights": vec![vec![0.0; ins]; outs],
                "bias": vec![0.0; outs],
            })
        };
        let payload = serde_json::json!({
            "layers": [
                zero_layer(7, 8),
                zero_layer(8, 1),
            ],
            "gamma": 0.01,
            "player_net": [zero_layer(3, 8), zero_layer(8, 2)],
            "kamikaze_rate_net": [zero_layer(5, 8), zero_layer(8, 1)],
            "rebound_net": [zero_layer(18, 8), zero_layer(8, 2)],
            "lifecycle_net": [zero_layer(8, 8), zero_layer(8, 6)],
            "rect_net": [zero_layer(11, 8), zero_layer(8, 6)],
        });
        let parsed = PhysicsModel::from_json(&payload.to_string()).expect("tier1 json");
        assert!(parsed.player_net.is_some());
        assert!(parsed.kamikaze_rate_net.is_some());
        assert!(parsed.rebound_net.is_some());
        assert!(parsed.lifecycle_net.is_some());
        assert!(parsed.rect_net.is_some());
        assert!(parsed.rect.is_none());
        assert!(parsed.blast.is_none());
        assert!(parsed.kamikaze_acceleration.is_none());
        assert!(parsed.kamikaze_rate.is_none());
        assert!(parsed.bounce_curve.is_empty());

        let mut game = dodge_core::NativeGame::new(dodge_core::NativeConfig {
            seed: 9,
            patterns_enabled: true,
            ..dodge_core::NativeConfig::new(9)
        });
        crate::start_game(&mut game).expect("start");
        let (_action, costs) = choose(&parsed, &game, 12);
        assert!(costs.iter().all(|c| c.is_finite()));
    }

    #[test]
    fn tier1_relu_activation_matches_exact_piecewise_linear() {
        let json = serde_json::json!([
            {
                "weights": [[1.0, -2.0], [-1.0, 0.5]],
                "bias": [0.5, -0.25],
                "activation": "relu"
            },
            {
                "weights": [[2.0, -3.0]],
                "bias": [0.1]
            }
        ]);
        let layers: Vec<Layer> = serde_json::from_value(json).expect("relu layers");
        assert_eq!(layers[0].activation, Activation::Relu);
        assert_eq!(layers[1].activation, Activation::Tanh);

        // Input [1.0, 0.0]: pre0 = [1.5, -1.25] -> relu [1.5, 0.0] -> out = 2*1.5 + 0.1 = 3.1
        let out_a = mlp_forward_vec::<1>(&layers, &[1.0, 0.0]);
        assert!((out_a[0] - 3.1).abs() < 1e-12);

        // Input [-2.0, 1.0]: pre0 = [-3.5, 2.25] -> relu [0.0, 2.25] -> out = -3*2.25 + 0.1 = -6.65
        let out_b = mlp_forward_vec::<1>(&layers, &[-2.0, 1.0]);
        assert!((out_b[0] - (-6.65)).abs() < 1e-12);
    }

    #[test]
    fn tier1_flattened_and_lifecycle_cache_are_bit_identical() {
        let seeded_layer = |ins: usize, outs: usize, phase: f64| {
            serde_json::json!({
                "weights": (0..outs)
                    .map(|r| (0..ins).map(|c| ((r * 13 + c * 7) as f64 * 0.29 + phase).sin() * 0.4).collect::<Vec<_>>())
                    .collect::<Vec<_>>(),
                "bias": (0..outs).map(|r| (r as f64 * 0.17 + phase).cos() * 0.2).collect::<Vec<_>>(),
            })
        };
        let payload = serde_json::json!({
            "layers": [seeded_layer(7, 8, 0.1), seeded_layer(8, 1, 0.2)],
            "gamma": 0.01,
            "player_net": [seeded_layer(3, 8, 0.15), seeded_layer(8, 2, 0.25)],
            "kamikaze_rate_net": [seeded_layer(5, 8, 0.35), seeded_layer(8, 1, 0.45)],
            "rebound_net": [seeded_layer(18, 8, 0.55), seeded_layer(8, 2, 0.65)],
            "lifecycle_net": [seeded_layer(8, 12, 0.3), seeded_layer(12, 6, 0.5)],
            "rect_net": [seeded_layer(11, 8, 0.7), seeded_layer(8, 6, 0.9)],
        });
        let parsed = PhysicsModel::from_json(&payload.to_string()).expect("parsed model");
        let lc_flat = parsed.lifecycle_net.as_ref().expect("lifecycle_net");
        let mut lc_unflat = lc_flat.clone();
        for layer in &mut lc_unflat {
            layer.flat_weights.clear();
            layer.in_dim = 0;
        }

        let probe = [0.1, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let out_flat = mlp_forward_vec::<6>(lc_flat, &probe);
        let out_unflat = mlp_forward_vec::<6>(&lc_unflat, &probe);
        for (a, b) in out_flat.iter().zip(out_unflat.iter()) {
            assert!((a - b).abs() < 1e-15);
        }

        let cache = parsed.lifecycle_idle_cache.expect("lifecycle_idle_cache");
        for growing in 0..2 {
            for kind in 0..2 {
                for sz_idx in 0..4 {
                    let size = (sz_idx + 3) as f64;
                    let live = mlp_forward_vec::<6>(
                        lc_flat,
                        &[size / 30.0, growing as f64, 0.0, 0.0, kind as f64, 0.0, 0.0, 0.0],
                    );
                    assert_eq!(cache[growing * 8 + kind * 4 + sz_idx], live);
                }
            }
        }

        let mut game = dodge_core::NativeGame::new(dodge_core::NativeConfig {
            seed: 42,
            patterns_enabled: true,
            ..dodge_core::NativeConfig::new(42)
        });
        crate::start_game(&mut game).expect("start");
        let mut prev = Vec::new();
        for _ in 0..400 {
            set_history(prev);
            prev = rect_snapshot(&game);
            if !prev.is_empty() {
                break;
            }
            if game.advance_frame_headless(0).expect("step").dead {
                break;
            }
        }
        let bodies = read_bodies(&parsed, &game);
        let pre = preroll_rect_net(parsed.rect_net.as_ref().unwrap(), read_rects(&game), 18);
        let r_live = rollout_inner(&parsed, &game, &bodies, &[(1.0, 0.0)], 18, 9, None);
        let r_pre = rollout_inner(&parsed, &game, &bodies, &[(1.0, 0.0)], 18, 9, Some(&pre));
        assert_eq!(r_live.cost.to_bits(), r_pre.cost.to_bits());
        assert_eq!(r_live.first_hit, r_pre.first_hit);
        assert_eq!(r_live.snapshot, r_pre.snapshot);
        assert_eq!(r_live.snapshot_rects, r_pre.snapshot_rects);
    }
}
