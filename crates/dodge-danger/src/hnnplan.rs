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

use std::sync::{Arc, OnceLock};

use dodge_core::{Action, NativeGame};
use serde::{Deserialize, Serialize};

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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Activation {
    #[default]
    Tanh,
    Relu,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Layer {
    pub weights: Vec<Vec<f64>>,
    pub bias: Vec<f64>,
    #[serde(default)]
    pub activation: Activation,
    #[serde(skip)]
    flat_weights: Vec<f64>,
    #[serde(skip)]
    in_dim: usize,
}

/// Parametric rollout utility cost for Tier 2 Arm A (`UtilityCost::default()` matches Tier 1.1).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct UtilityCost {
    pub hit_base: f64,
    pub hit_frame_slope: f64,
    pub gap_w: f64,
    pub gap_eps: f64,
    pub gap_power: f64,
    pub enemy_gap_scale: f64,
    pub rect_gap_scale: f64,
    pub blast_gap_scale: f64,
    pub wall_w: f64,
    pub wall_margin: f64,
    pub goal_w: f64,
    pub goal_power: f64,
    pub min_clear_w: f64,
    pub min_clear_scale: f64,
    pub spawn_w: f64,
    pub kami_w: f64,
    pub kami_radius: f64,
    pub crowd_w: f64,
    pub crowd_radius: f64,
    pub neutral_bias: f64,
    pub switch_penalty: f64,
    pub closing_w: f64,
    pub corner_w: f64,
    pub corner_margin: f64,
    pub centroid_w: f64,
}

impl Default for UtilityCost {
    fn default() -> Self {
        Self {
            hit_base: 5_000.0,
            hit_frame_slope: 50.0,
            gap_w: 12.0,
            gap_eps: 1.0,
            gap_power: 2.0,
            enemy_gap_scale: 1.0,
            rect_gap_scale: 1.0,
            blast_gap_scale: 1.0,
            wall_w: 0.05,
            wall_margin: 8.0,
            goal_w: GOAL_WEIGHT,
            goal_power: 1.0,
            min_clear_w: 8.0,
            min_clear_scale: 3.0,
            spawn_w: 1.0,
            kami_w: 0.0,
            kami_radius: 28.0,
            crowd_w: 0.0,
            crowd_radius: 24.0,
            neutral_bias: 0.25,
            switch_penalty: 0.0,
            closing_w: 0.0,
            corner_w: 0.0,
            corner_margin: 20.0,
            centroid_w: 0.0,
        }
    }
}

/// Permutation-invariant DeepSets value network for Tier 2 Arm B (single or multi-tap).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct DeepSetsValueNet {
    pub enemy_enc: Vec<Layer>,
    pub rect_enc: Vec<Layer>,
    pub head: Vec<Layer>,
    pub hit_base: f64,
    pub hit_frame_slope: f64,
    pub value_w: f64,
    pub min_clear_w: f64,
    pub min_clear_scale: f64,
    pub spawn_w: f64,
    pub neutral_bias: f64,
    pub switch_penalty: f64,
    pub tap_frames: Vec<u32>,
    pub tap_weights: Vec<f64>,
    pub entity_radius: f64,
}

impl Default for DeepSetsValueNet {
    fn default() -> Self {
        Self {
            enemy_enc: Vec::new(),
            rect_enc: Vec::new(),
            head: Vec::new(),
            hit_base: 5_000.0,
            hit_frame_slope: 50.0,
            value_w: 1.0,
            min_clear_w: 8.0,
            min_clear_scale: 3.0,
            spawn_w: 1.0,
            neutral_bias: 0.25,
            switch_penalty: 0.0,
            tap_frames: Vec::new(),
            tap_weights: Vec::new(),
            entity_radius: 0.0,
        }
    }
}

/// Permutation-invariant set features extracted at a rollout state.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct DeepSetsFeatures {
    pub global: [f64; 6],
    pub enemies: Vec<[f64; 10]>,
    pub rects: Vec<[f64; 9]>,
}

/// Imagined rollout features returned for each of the 9 actions (`Action::ALL` order).
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ActionRolloutFeatures {
    pub first_hit: Option<u32>,
    pub min_gap: f64,
    pub spawn_risk_sum: f64,
    pub features: DeepSetsFeatures,
}

/// One horizon tap captured inside an imagined rollout (`frame`, set features).
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct TapSample {
    pub frame: u32,
    pub features: DeepSetsFeatures,
}

/// Multi-tap imagined rollout features returned for each of the 9 candidate actions.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ActionMultiTapFeatures {
    pub first_hit: Option<u32>,
    pub min_gap: f64,
    pub spawn_risk_sum: f64,
    pub taps: Vec<TapSample>,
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
    /// Tier 1 learned pattern-rectangle evolution network (`14 -> 32 -> 32 -> 7`).
    #[serde(default)]
    rect_net: Option<Vec<Layer>>,
    /// Tier 2 Arm B learned spatial spawn density network (`4 -> 16 -> 1`).
    #[serde(default)]
    pub spawn_net: Option<Vec<Layer>>,
    /// Tier 2 Arm A parametric 21-gene rollout utility cost.
    #[serde(default)]
    pub utility_cost: Option<UtilityCost>,
    /// Tier 2 Arm B DeepSets terminal value network + 8 scalars.
    #[serde(default)]
    pub value_net: Option<DeepSetsValueNet>,
    /// The learned force sampled on a grid, built once on load and shared across clones.
    #[serde(skip)]
    table: Option<Arc<ForceTable>>,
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

/// Zero-allocation stack-buffered MLP forward pass for widths `<= 128`.
#[inline]
fn mlp_forward_vec<const OUT: usize>(layers: &[Layer], input: &[f64]) -> [f64; OUT] {
    let mut buf_a = [0.0_f64; 128];
    let mut buf_b = [0.0_f64; 128];
    let n_in = input.len().min(128);
    buf_a[..n_in].copy_from_slice(&input[..n_in]);
    let mut cur_len = n_in;
    let last = layers.len().saturating_sub(1);
    for (index, layer) in layers.iter().enumerate() {
        let is_last = index == last;
        let act = layer.activation;
        let out_len = layer.bias.len().min(128);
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
    let out_dim = layers.last().map_or(2, |l| l.bias.len());
    if out_dim >= 3 {
        let out = mlp_forward_vec::<3>(layers, &input);
        if out[2] > 0.0 {
            body.vx += out[0];
            body.vy += out[1];
        }
    } else {
        let delta = mlp_forward_vec::<2>(layers, &input);
        body.vx += delta[0];
        body.vy += delta[1];
    }
}

#[inline]
fn eval_rect_net(layers: &[Layer], rect: &RectBody) -> [f64; 7] {
    let in_dim = layers
        .first()
        .map_or(0, |l| if l.in_dim > 0 { l.in_dim } else { l.weights.first().map_or(0, Vec::len) });
    let out_dim = layers.last().map_or(6, |l| l.bias.len());
    let forward = |inp: &[f64]| -> [f64; 7] {
        if out_dim >= 7 {
            mlp_forward_vec::<7>(layers, inp)
        } else {
            let o = mlp_forward_vec::<6>(layers, inp);
            [o[0], o[1], o[2], o[3], o[4], o[5], 1.0]
        }
    };
    if in_dim >= 14 {
        let lethal_age_norm = rect
            .lethal_age
            .map_or(0.0, |age| (f64::from(age) / 512.0).min(1.5));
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
            rect.trend,
            if rect.moving { 1.0 } else { 0.0 },
            lethal_age_norm,
            if rect.oscillating[0] { 1.0 } else { 0.0 },
            if rect.oscillating[1] { 1.0 } else { 0.0 },
        ];
        forward(&input)
    } else {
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
            rect.trend,
            if rect.moving { 1.0 } else { 0.0 },
        ];
        forward(&input)
    }
}

#[inline]
fn step_rect_net(rect_net: &[Layer], rect: &mut RectBody) {
    let was_lethal = rect.lethal;
    let prev_vw = rect.vw;
    let prev_vh = rect.vh;
    let out = eval_rect_net(rect_net, rect);
    if out[6] > 0.0 {
        rect.vx += out[0];
        rect.vy += out[1];
        rect.vw += out[2];
        rect.vh += out[3];
    }
    rect.x += rect.vx;
    rect.y += rect.vy;
    rect.w = (rect.w + rect.vw).max(0.0);
    rect.h = (rect.h + rect.vh).max(0.0);
    rect.oscillating = [
        rect.moving && rect.vw.abs() > 0.05 && (prev_vw + rect.vw).abs() < 0.1,
        rect.moving && rect.vh.abs() > 0.05 && (prev_vh + rect.vh).abs() < 0.1,
    ];
    let prev_prog = rect.progress;
    rect.progress = (rect.progress + out[4]).clamp(0.0, 2.0);
    let actual_dprog = rect.progress - prev_prog;
    rect.trend = if actual_dprog > 0.010 {
        1.0
    } else if actual_dprog < -0.010 {
        -1.0
    } else {
        0.0
    };
    rect.lethal = out[5] > 0.0;
    if !rect.moving && was_lethal && !rect.lethal {
        rect.trend = -1.0;
    }
    if !rect.moving && rect.lethal {
        rect.lethal_age = Some(if was_lethal {
            rect.lethal_age.map_or(1, |age| age.saturating_add(1))
        } else {
            1
        });
    } else {
        rect.lethal_age = None;
    }
}

fn preroll_rect_net(
    rect_net: &[Layer],
    mut rects: Vec<RectBody>,
    horizon: u32,
) -> Vec<Vec<RectBody>> {
    for rect in &mut rects {
        rect.lethal = eval_rect_net(rect_net, rect)[5] > 0.0;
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
        let growing = body.blast && body.growing;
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
            cache[usize::from(growing) * 8 + body.kind * 4 + (size_int - 3)]
        } else {
            let input = [
                body.size / 30.0,
                if growing { 1.0 } else { 0.0 },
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
        if let Some(layers) = &mut model.spawn_net {
            flatten_layers(layers);
        }
        if let Some(vnet) = &mut model.value_net {
            flatten_layers(&mut vnet.enemy_enc);
            flatten_layers(&mut vnet.rect_enc);
            flatten_layers(&mut vnet.head);
        }
        model.table = Some(Arc::new(model.build_table()));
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
    wall_penalty_margin(x, y, 8.0)
}

#[inline]
fn wall_penalty_margin(x: f64, y: f64, margin: f64) -> f64 {
    let hi = 128.0 - margin;
    (margin - x).max(0.0) + (x - hi).max(0.0) + (margin - y).max(0.0) + (y - hi).max(0.0)
}

#[inline]
fn eval_spawn_risk(
    model: &PhysicsModel,
    px: f64,
    py: f64,
    rect_count: usize,
    difficulty: u8,
    rect_count_key: Option<&str>,
) -> f64 {
    if let Some(spawn_net) = &model.spawn_net {
        let input = [
            (px - 64.0) / 64.0,
            (py - 64.0) / 64.0,
            (rect_count as f64 / 16.0).min(1.5),
            f64::from(difficulty) / 3.0,
        ];
        mlp_forward_vec::<1>(spawn_net, &input)[0].clamp(0.0, 0.25)
    } else if let Some(spawn) = &model.spawn {
        let key = rect_count_key.unwrap_or("0");
        let mut total = 0.0;
        for point in &spawn.points {
            if (px - point.x).hypot(py - point.y) < spawn.radius {
                total += point.rate_default + point.rate_by_rects.get(key).copied().unwrap_or(0.0);
            }
        }
        total
    } else {
        0.0
    }
}

fn extract_deepsets_features_radius(
    px: f64,
    py: f64,
    pvx: f64,
    pvy: f64,
    size: f64,
    enemies: &[Body],
    rects: &[RectBody],
    min_gap: f64,
    _rect_count: usize,
    _difficulty: u8,
    entity_radius: f64,
) -> DeepSetsFeatures {
    let wall_dist = px.min(py).min(128.0 - px).min(128.0 - py);
    let min_gap_norm = if min_gap.is_finite() {
        (min_gap / 32.0).clamp(0.0, 2.0)
    } else {
        2.0
    };
    let global = [
        (px - 64.0) / 64.0,
        (py - 64.0) / 64.0,
        pvx / 3.0,
        pvy / 3.0,
        (wall_dist / 64.0).clamp(0.0, 1.0),
        min_gap_norm,
    ];
    let use_radius = entity_radius > 0.0;
    let enemy_feats = enemies
        .iter()
        .filter_map(|body| {
            let gap = box_clearance(px, py, size, body.x, body.y, body.size);
            if use_radius && gap > entity_radius {
                return None;
            }
            let cx = body.x + body.size / 2.0;
            let cy = body.y + body.size / 2.0;
            let evx = body.vx * body.rate;
            let evy = body.vy * body.rate;
            let dx = cx - px;
            let dy = cy - py;
            let dist = dx.hypot(dy).max(1.0);
            let closing_speed = -(dx * (evx - pvx) + dy * (evy - pvy)) / dist;
            Some([
                dx / 64.0,
                dy / 64.0,
                evx / 4.0,
                evy / 4.0,
                (gap / 32.0).clamp(-0.5, 2.0),
                body.size / 30.0,
                if body.kind == 1 { 1.0 } else { 0.0 },
                if body.blast { 1.0 } else { 0.0 },
                if body.dying { 1.0 } else { 0.0 },
                closing_speed / 4.0,
            ])
        })
        .collect();
    let rect_feats = rects
        .iter()
        .filter_map(|rect| {
            let rgap = rect_gap(px, py, size, rect);
            if use_radius && rgap > entity_radius {
                return None;
            }
            let rcx = rect.x + rect.w / 2.0;
            let rcy = rect.y + rect.h / 2.0;
            Some([
                (rcx - px) / 64.0,
                (rcy - py) / 64.0,
                rect.w / 128.0,
                rect.h / 128.0,
                (rgap / 32.0).clamp(-0.5, 2.0),
                rect.progress / 2.0,
                if rect.lethal { 1.0 } else { 0.0 },
                if rect.moving { 1.0 } else { 0.0 },
                (rect.vx.hypot(rect.vy) / 4.0).min(1.5),
            ])
        })
        .collect();
    DeepSetsFeatures {
        global,
        enemies: enemy_feats,
        rects: rect_feats,
    }
}

fn eval_deepsets_value(vnet: &DeepSetsValueNet, feats: &DeepSetsFeatures) -> f64 {
    let e_dim = vnet.enemy_enc.last().map_or(0, |l| l.bias.len()).min(24);
    let r_dim = vnet.rect_enc.last().map_or(0, |l| l.bias.len()).min(16);
    let mut e_max = [0.0_f64; 24];
    let mut e_sum = [0.0_f64; 24];
    for (idx, ef) in feats.enemies.iter().enumerate() {
        let enc = mlp_forward_vec::<24>(&vnet.enemy_enc, ef);
        if idx == 0 {
            e_max[..e_dim].copy_from_slice(&enc[..e_dim]);
        } else {
            for i in 0..e_dim {
                e_max[i] = e_max[i].max(enc[i]);
            }
        }
        for i in 0..e_dim {
            e_sum[i] += enc[i] / 8.0;
        }
    }
    let mut r_max = [0.0_f64; 16];
    let mut r_sum = [0.0_f64; 16];
    for (idx, rf) in feats.rects.iter().enumerate() {
        let enc = mlp_forward_vec::<16>(&vnet.rect_enc, rf);
        if idx == 0 {
            r_max[..r_dim].copy_from_slice(&enc[..r_dim]);
        } else {
            for i in 0..r_dim {
                r_max[i] = r_max[i].max(enc[i]);
            }
        }
        for i in 0..r_dim {
            r_sum[i] += enc[i] / 8.0;
        }
    }
    let mut concat = [0.0_f64; 86];
    concat[..6].copy_from_slice(&feats.global);
    let mut off = 6;
    concat[off..off + e_dim].copy_from_slice(&e_max[..e_dim]);
    off += e_dim;
    concat[off..off + e_dim].copy_from_slice(&e_sum[..e_dim]);
    off += e_dim;
    concat[off..off + r_dim].copy_from_slice(&r_max[..r_dim]);
    off += r_dim;
    concat[off..off + r_dim].copy_from_slice(&r_sum[..r_dim]);
    off += r_dim;
    mlp_forward_vec::<1>(&vnet.head, &concat[..off])[0]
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
    rollout_core(
        model,
        game,
        bodies,
        directions,
        horizon,
        snapshot_at,
        pre_rects,
        false,
    )
    .0
}

fn rollout_core(
    model: &PhysicsModel,
    game: &NativeGame,
    bodies: &[Body],
    directions: &[(f64, f64)],
    horizon: u32,
    snapshot_at: u32,
    pre_rects: Option<&[Vec<RectBody>]>,
    capture_deepsets: bool,
) -> (Rollout, Option<ActionRolloutFeatures>) {
    let (ro, single, _) = rollout_core_ext(
        model,
        game,
        bodies,
        directions,
        horizon,
        snapshot_at,
        pre_rects,
        capture_deepsets,
        None,
        0.0,
    );
    (ro, single)
}

#[allow(clippy::too_many_arguments)]
fn rollout_core_ext(
    model: &PhysicsModel,
    game: &NativeGame,
    bodies: &[Body],
    directions: &[(f64, f64)],
    horizon: u32,
    snapshot_at: u32,
    pre_rects: Option<&[Vec<RectBody>]>,
    capture_deepsets: bool,
    capture_taps: Option<&[u32]>,
    tap_entity_radius: f64,
) -> (
    Rollout,
    Option<ActionRolloutFeatures>,
    Option<ActionMultiTapFeatures>,
) {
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
                rect.lethal = eval_rect_net(rect_net, rect)[5] > 0.0;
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
    let value_net = model.value_net.as_ref();
    let utility = if value_net.is_none() {
        model.utility_cost.as_ref()
    } else {
        None
    };
    let rect_count_key = (model.spawn.is_some() && model.spawn_net.is_none())
        .then(|| rect_count.to_string());
    let (hit_base, hit_slope) = if let Some(v) = value_net {
        (v.hit_base, v.hit_frame_slope)
    } else if let Some(u) = utility {
        (u.hit_base, u.hit_frame_slope)
    } else {
        (5_000.0, 50.0)
    };
    let mut cost = 0.0;
    let mut clearance = f64::INFINITY;
    let mut spawn_risk_sum = 0.0;
    let mut first_hit = None;
    let mut snapshot = Vec::new();
    let mut snapshot_ids = Vec::new();
    let mut snapshot_rects = Vec::new();
    let mut samples = Vec::new();
    let mut tap_value_sum = 0.0;
    let mut taps_evaluated = 0_usize;
    let mut captured_taps = Vec::new();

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
            if value_net.is_none() {
                cost += hit_base - hit_slope * f64::from(frame);
            }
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
        let spawn_rate = eval_spawn_risk(
            model,
            px,
            py,
            rect_count,
            difficulty,
            rect_count_key.as_deref(),
        );
        if spawn_rate > 0.0 {
            let weighted = spawn_rate * (hit_base - hit_slope * f64::from(frame));
            if value_net.is_some() || capture_deepsets {
                spawn_risk_sum += weighted;
            }
            if let Some(u) = utility {
                cost += u.spawn_w * weighted;
            } else if value_net.is_none() {
                cost += weighted;
            }
        }
        let mut enemy_gap = f64::INFINITY;
        let mut blast_gap = f64::INFINITY;
        let mut crowd_count = 0_u32;
        let (margin, radius) = kamikaze_margin();
        for body in &mut enemies {
            if margin > 0.0 && body.kind == 1 && body.moves {
                let distance = (px - body.x - body.size / 2.0).hypot(py - body.y - body.size / 2.0);
                if distance < radius {
                    cost += margin * (radius - distance) / radius;
                }
            }
            if let Some(u) = utility {
                if u.kami_w != 0.0 && body.kind == 1 && body.moves {
                    let distance =
                        (px - body.x - body.size / 2.0).hypot(py - body.y - body.size / 2.0);
                    if distance < u.kami_radius {
                        cost += u.kami_w * (u.kami_radius - distance) / u.kami_radius.max(1.0);
                    }
                }
                if u.crowd_w != 0.0 {
                    let distance =
                        (px - body.x - body.size / 2.0).hypot(py - body.y - body.size / 2.0);
                    if distance < u.crowd_radius {
                        crowd_count += 1;
                    }
                }
                if u.closing_w != 0.0 && body.moves {
                    let dx = (body.x + body.size * 0.5) - px;
                    let dy = (body.y + body.size * 0.5) - py;
                    let dist = dx.hypot(dy);
                    if dist < 36.0 {
                        let closing = -(dx * (body.vx * body.rate - pvx)
                            + dy * (body.vy * body.rate - pvy))
                            / dist.max(1.0);
                        if closing > 0.0 {
                            cost += u.closing_w * closing * (36.0 - dist) / 36.0;
                        }
                    }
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
                        body.rate += global * dr_rel;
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
            let clr = box_clearance(px, py, size, body.x, body.y, body.size);
            if body.blast {
                blast_gap = blast_gap.min(clr);
            } else {
                enemy_gap = enemy_gap.min(clr);
            }
        }
        let mut rect_min_gap = f64::INFINITY;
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
                        rect_min_gap = rect_min_gap.min(rect_gap(px, py, size, rect));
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
                        &mut rect_min_gap,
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
                        &mut rect_min_gap,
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
                        rect_min_gap = rect_min_gap.min(rect_gap(px, py, size, rect));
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
        if let Some(u) = utility {
            if u.crowd_w != 0.0 && crowd_count > 1 {
                cost += u.crowd_w * f64::from(crowd_count - 1);
            }
            let scaled_gap = (enemy_gap / u.enemy_gap_scale.max(1e-3))
                .min(blast_gap / u.blast_gap_scale.max(1e-3))
                .min(rect_min_gap / u.rect_gap_scale.max(1e-3));
            clearance = clearance.min(scaled_gap);
            if scaled_gap.is_finite() {
                cost += u.gap_w / (scaled_gap + u.gap_eps).max(1e-4).powf(u.gap_power);
            }
            cost += u.wall_w * wall_penalty_margin(px, py, u.wall_margin);
            if u.corner_w != 0.0 {
                let cm = u.corner_margin.max(1.0);
                let wx = px.min(128.0 - px);
                let wy = py.min(128.0 - py);
                let cx = (cm - wx).max(0.0);
                let cy = (cm - wy).max(0.0);
                cost += u.corner_w * (cx * cy) / (cm * cm);
            }
        } else {
            let gap = enemy_gap.min(blast_gap).min(rect_min_gap);
            clearance = clearance.min(gap);
            if value_net.is_none() {
                if gap.is_finite() {
                    cost += 12.0 / (gap + 1.0).powi(2);
                }
                cost += 0.05 * wall_penalty(px, py);
            }
        }
        let eval_tap_idx = value_net.and_then(|v| v.tap_frames.iter().position(|&tf| tf == frame));
        let cap_tap = capture_taps.is_some_and(|tf| tf.contains(&frame));
        if eval_tap_idx.is_some() || cap_tap {
            let cur_step_rects = pre_rects.map_or(rects.as_slice(), |pre| {
                pre.get(frame as usize).map_or(rects.as_slice(), Vec::as_slice)
            });
            let eval_feats = if let (Some(ti), Some(v)) = (eval_tap_idx, value_net) {
                let f = extract_deepsets_features_radius(
                    px,
                    py,
                    pvx,
                    pvy,
                    size,
                    &enemies,
                    cur_step_rects,
                    clearance,
                    rect_count,
                    difficulty,
                    v.entity_radius,
                );
                let w = v.tap_weights.get(ti).copied().unwrap_or(1.0);
                tap_value_sum += w * eval_deepsets_value(v, &f);
                taps_evaluated += 1;
                Some((f, v.entity_radius))
            } else {
                None
            };
            if cap_tap {
                let tap_feats = if let Some((f, er)) = eval_feats
                    && (er - tap_entity_radius).abs() < 1e-12
                {
                    f
                } else {
                    extract_deepsets_features_radius(
                        px,
                        py,
                        pvx,
                        pvy,
                        size,
                        &enemies,
                        cur_step_rects,
                        clearance,
                        rect_count,
                        difficulty,
                        tap_entity_radius,
                    )
                };
                captured_taps.push(TapSample {
                    frame,
                    features: tap_feats,
                });
            }
        }
    }
    let multi_tap_active = value_net.is_some_and(|v| !v.tap_frames.is_empty());
    let need_terminal_eval = value_net.is_some_and(|v| v.tap_frames.is_empty() || taps_evaluated == 0);
    let need_cap_fallback = capture_taps.is_some_and(|tf| !tf.is_empty() && captured_taps.is_empty());
    let need_feats = need_terminal_eval || capture_deepsets || need_cap_fallback;
    let feats = if need_feats {
        let term_rects = pre_rects.map_or(rects.as_slice(), |pre| {
            let idx = first_hit.map_or(horizon as usize, |h| (h - 1) as usize);
            pre.get(idx).map_or(rects.as_slice(), Vec::as_slice)
        });
        let radius = if let Some(v) = value_net
            && !v.tap_frames.is_empty()
        {
            v.entity_radius
        } else if capture_taps.is_some() && !capture_deepsets {
            tap_entity_radius
        } else {
            0.0
        };
        Some(extract_deepsets_features_radius(
            px,
            py,
            pvx,
            pvy,
            size,
            &enemies,
            term_rects,
            clearance,
            rect_count,
            difficulty,
            radius,
        ))
    } else {
        None
    };
    if let Some(v) = value_net {
        let hit_term = first_hit.map_or(0.0, |h| v.hit_base - v.hit_frame_slope * f64::from(h));
        let clear_term = if clearance.is_finite() {
            v.min_clear_w * (-clearance / v.min_clear_scale.max(0.25)).exp()
        } else {
            0.0
        };
        let value_term = if multi_tap_active {
            if taps_evaluated == 0
                && let Some(f) = &feats
            {
                let w0 = v.tap_weights.first().copied().unwrap_or(1.0);
                w0 * eval_deepsets_value(v, f)
            } else {
                tap_value_sum
            }
        } else if let Some(f) = &feats {
            eval_deepsets_value(v, f)
        } else {
            0.0
        };
        cost = hit_term
            + v.spawn_w * spawn_risk_sum
            + clear_term
            + v.value_w * value_term;
    } else if let Some(u) = utility {
        let dist = (px - 64.0).hypot(py - 64.0);
        let goal_term = if (u.goal_power - 1.0).abs() < 1e-12 {
            dist
        } else {
            dist.powf(u.goal_power)
        };
        cost += u.goal_w * goal_term;
        if clearance.is_finite() {
            cost += u.min_clear_w * (-clearance / u.min_clear_scale.max(0.25)).exp();
        }
        if u.centroid_w != 0.0 {
            let mut density_sum = 0.0;
            for body in enemies.iter().filter(|b| !b.dying) {
                let dx = body.x + body.size * 0.5 - px;
                let dy = body.y + body.size * 0.5 - py;
                density_sum += (-dx.hypot(dy) / 28.0).exp();
            }
            cost += u.centroid_w * density_sum;
        }
    } else {
        cost += GOAL_WEIGHT * (px - 64.0).hypot(py - 64.0);
        if clearance.is_finite() {
            cost += 8.0 * (-clearance / 3.0).exp();
        }
    }
    let min_gap = if clearance.is_finite() {
        clearance
    } else {
        128.0
    };
    if need_cap_fallback {
        let term_rects = pre_rects.map_or(rects.as_slice(), |pre| {
            let idx = first_hit.map_or(horizon as usize, |h| (h - 1) as usize);
            pre.get(idx).map_or(rects.as_slice(), Vec::as_slice)
        });
        let cap_f = extract_deepsets_features_radius(
            px,
            py,
            pvx,
            pvy,
            size,
            &enemies,
            term_rects,
            clearance,
            rect_count,
            difficulty,
            tap_entity_radius,
        );
        captured_taps.push(TapSample {
            frame: first_hit.unwrap_or(horizon),
            features: cap_f,
        });
    }
    let multi_feats = capture_taps.map(|_| ActionMultiTapFeatures {
        first_hit,
        min_gap,
        spawn_risk_sum,
        taps: captured_taps,
    });
    let action_feats = if capture_deepsets {
        feats.map(|features| ActionRolloutFeatures {
            first_hit,
            min_gap,
            spawn_risk_sum,
            features,
        })
    } else {
        None
    };
    (
        Rollout {
            cost,
            first_hit,
            snapshot,
            snapshot_ids,
            snapshot_rects,
            samples,
        },
        action_feats,
        multi_feats,
    )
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
    choose_with_prev(model, game, horizon, None)
}

/// The action with the lowest rollout cost (with optional previous-action hysteresis), and all nine costs.
pub fn choose_with_prev(
    model: &PhysicsModel,
    game: &NativeGame,
    horizon: u32,
    previous: Option<Action>,
) -> (Action, [f64; 9]) {
    let bodies = read_bodies(model, game);
    LAST_BODIES.with(|last| *last.borrow_mut() = bodies.clone());
    choose_from_bodies(model, game, &bodies, horizon, previous)
}

/// Faster `choose_with_prev` for headless evaluation that skips cloning `LAST_BODIES`.
pub fn choose_fast_with_prev(
    model: &PhysicsModel,
    game: &NativeGame,
    horizon: u32,
    previous: Option<Action>,
) -> (Action, [f64; 9]) {
    let bodies = read_bodies(model, game);
    choose_from_bodies(model, game, &bodies, horizon, previous)
}

/// Capture terminal imagined rollout states and risk terms for all 9 candidate actions.
pub fn imagine_deepsets_actions(
    model: &PhysicsModel,
    game: &NativeGame,
    horizon: u32,
) -> [ActionRolloutFeatures; 9] {
    let bodies = read_bodies(model, game);
    let pre_rects = model
        .rect_net
        .as_deref()
        .map(|rect_net| preroll_rect_net(rect_net, read_rects(game), horizon));
    std::array::from_fn(|index| {
        let direction = DIRECTIONS.get(index).copied().unwrap_or((0.0, 0.0));
        rollout_core(
            model,
            game,
            &bodies,
            &[direction],
            horizon,
            0,
            pre_rects.as_deref(),
            true,
        )
        .1
        .unwrap_or_default()
    })
}

/// Capture multi-tap imagined rollout states and risk terms for all 9 candidate actions.
pub fn imagine_deepsets_taps(
    model: &PhysicsModel,
    game: &NativeGame,
    horizon: u32,
    tap_frames: &[u32],
    entity_radius: f64,
) -> [ActionMultiTapFeatures; 9] {
    let bodies = read_bodies(model, game);
    let pre_rects = model
        .rect_net
        .as_deref()
        .map(|rect_net| preroll_rect_net(rect_net, read_rects(game), horizon));
    std::array::from_fn(|index| {
        let direction = DIRECTIONS.get(index).copied().unwrap_or((0.0, 0.0));
        rollout_core_ext(
            model,
            game,
            &bodies,
            &[direction],
            horizon,
            0,
            pre_rects.as_deref(),
            false,
            Some(tap_frames),
            entity_radius,
        )
        .2
        .unwrap_or_default()
    })
}

fn choose_from_bodies(
    model: &PhysicsModel,
    game: &NativeGame,
    bodies: &[Body],
    horizon: u32,
    previous: Option<Action>,
) -> (Action, [f64; 9]) {
    let pre_rects = model
        .rect_net
        .as_deref()
        .map(|rect_net| preroll_rect_net(rect_net, read_rects(game), horizon));
    let (neutral_bias, switch_penalty) = if let Some(v) = &model.value_net {
        (v.neutral_bias, v.switch_penalty)
    } else if let Some(u) = &model.utility_cost {
        (u.neutral_bias, u.switch_penalty)
    } else {
        (0.25, 0.0)
    };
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
            costs[index] += neutral_bias;
        }
        if let Some(prev) = previous {
            let action = Action::ALL.get(index).copied().unwrap_or(Action::Neutral);
            if action != prev {
                costs[index] += switch_penalty;
            }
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

#[inline]
fn round_dp(x: f64, scale: f64) -> f64 {
    let v = (x * scale).round() / scale;
    if v == 0.0 { 0.0 } else { v }
}

/// Export the exact Tier 3 engine state that the specialist planner reads at the current frame.
///
/// Format (compact JSON for both offline dataset export and live bridge evaluation):
/// - `d`: difficulty (1..=3)
/// - `spd`: global effective rate (`speed * freeze_rate`)
/// - `p`: `[px, py, pvx, pvy, psize]` (player center, velocity, half-size)
/// - `e`: list of `[cx, cy, vx_eff, vy_eff, size, kind, rate]` for threat bodies (`personality < 2`),
///   with `kind` in `0` (normal), `1` (kamikaze), `-1` (blast)
/// - `r`: list of `[cx, cy, w, h, vx, vy, prog, moving, lethal]` for active pattern rectangles,
///   with 1-frame center velocity `(vx, vy)` derived from `prev_rects`
pub fn tier3_state_json(
    game: &NativeGame,
    prev_rects: &RectSnapshot,
    difficulty: u8,
) -> serde_json::Value {
    let view = game.privileged_view();
    let step = view.speed.to_double() * view.freeze_rate.to_double();
    let player = game.player();
    let p_arr = [
        round_dp(player.x.to_double(), 1000.0),
        round_dp(player.y.to_double(), 1000.0),
        round_dp(player.vx.to_double(), 1000.0),
        round_dp(player.vy.to_double(), 1000.0),
        round_dp(player.size.to_double(), 1000.0),
    ];

    let enemies: Vec<serde_json::Value> = game
        .enemies()
        .iter()
        .filter(|enemy| enemy.personality < 2)
        .map(|enemy| {
            let moves = enemy.personality >= 0;
            let size = if moves {
                enemy.size.to_double().max(ADULT_SIZE)
            } else {
                enemy.size.to_double()
            };
            let cx = enemy.x.to_double() + 0.5 * size;
            let cy = enemy.y.to_double() + 0.5 * size;
            let rate = step * enemy.speed.to_double();
            let vx_eff = enemy.vx.to_double() * rate;
            let vy_eff = enemy.vy.to_double() * rate;
            let kind: i32 = if enemy.personality == -1 {
                -1
            } else if enemy.personality == 1 {
                1
            } else {
                0
            };
            serde_json::json!([
                round_dp(cx, 1000.0),
                round_dp(cy, 1000.0),
                round_dp(vx_eff, 1000.0),
                round_dp(vy_eff, 1000.0),
                round_dp(size, 1000.0),
                kind,
                round_dp(rate, 1000.0),
            ])
        })
        .collect();

    let current = rect_snapshot(game);
    let known = prev_rects.len() == current.len();
    let rects: Vec<serde_json::Value> = current
        .iter()
        .enumerate()
        .map(|(index, now)| {
            let before = if known {
                prev_rects.get(index).copied().unwrap_or(*now)
            } else {
                *now
            };
            let cx = now[0] + 0.5 * now[2];
            let cy = now[1] + 0.5 * now[3];
            let prev_cx = before[0] + 0.5 * before[2];
            let prev_cy = before[1] + 0.5 * before[3];
            let moving = i32::from(now[5] > 0.5);
            let lethal = i32::from(now[5] > 0.5 || now[4] >= 2.0 - 1e-6);
            serde_json::json!([
                round_dp(cx, 1000.0),
                round_dp(cy, 1000.0),
                round_dp(now[2], 1000.0),
                round_dp(now[3], 1000.0),
                round_dp(cx - prev_cx, 1000.0),
                round_dp(cy - prev_cy, 1000.0),
                round_dp(now[4], 1000.0),
                moving,
                lethal,
            ])
        })
        .collect();

    serde_json::json!({
        "d": difficulty,
        "spd": round_dp(step, 10000.0),
        "p": p_arr,
        "e": enemies,
        "r": rects,
    })
}

impl PhysicsModel {
    /// Return a clone with both empirical and neural spawn-risk terms removed.
    /// Used in the unconfounded 2x2 survival ablation so learned and exact planners
    /// optimize the identical default clearance cost.
    pub fn without_spawn_table(&self) -> Self {
        let mut copy = self.clone();
        copy.spawn = None;
        copy.spawn_net = None;
        copy
    }
}

/// Bitmask selecting which of the 10 world-model / engine factors are replaced with
/// exact engine rules or ground-truth exogenous events in counterfactual rollouts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct OracleMask(pub u16);

impl OracleMask {
    pub const PLAYER: u16 = 1 << 0;
    pub const FLIGHT: u16 = 1 << 1;
    pub const KAMIKAZE_RATE: u16 = 1 << 2;
    pub const REBOUND: u16 = 1 << 3;
    pub const PAIR_COLLISION: u16 = 1 << 4;
    pub const LIFECYCLE: u16 = 1 << 5;
    pub const RECTS: u16 = 1 << 6;
    pub const SPAWNS: u16 = 1 << 7;
    pub const NEW_PATTERNS: u16 = 1 << 8;
    pub const SPEED_ESCALATION: u16 = 1 << 9;

    pub const NUM_FACTORS: usize = 10;
    pub const NONE: Self = Self(0);
    pub const ALL: Self = Self((1 << Self::NUM_FACTORS) - 1);

    pub const FACTOR_NAMES: [&'static str; Self::NUM_FACTORS] = [
        "player",
        "flight",
        "kamikaze_rate",
        "rebound",
        "pair_collision",
        "lifecycle",
        "rects",
        "spawns",
        "new_patterns",
        "speed_escalation",
    ];

    pub const FACTOR_SIMULATED: [bool; Self::NUM_FACTORS] = [
        true,  // player
        true,  // flight
        true,  // kamikaze_rate
        true,  // rebound
        true,  // pair_collision
        true,  // lifecycle
        true,  // rects
        false, // spawns
        false, // new_patterns
        false, // speed_escalation
    ];

    #[inline]
    pub const fn has(self, bit: u16) -> bool {
        (self.0 & bit) != 0
    }
}

/// Exact engine rectangle snapshot used by `RECTS`, `NEW_PATTERNS`, and `REBOUND` oracles.
#[derive(Clone, Copy, Debug)]
pub struct ExactRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub dx: f64,
    pub dy: f64,
    pub progress: f64,
    pub moving: bool,
    pub lethal: bool,
    pub pattern_bounce_cap: bool,
}

/// Threat enemy spawned during one frame of the exact action rollout (post-birth-step state).
#[derive(Clone, Copy, Debug)]
pub struct SpawnedEnemy {
    pub serial: dodge_core::EnemySerial,
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
    pub size: f64,
    pub max_size: f64,
    pub kind: usize,
    pub enemy_speed: f64,
    pub inside: bool,
}

/// Per-frame ground-truth exogenous events and exact engine parameters along one action sequence.
#[derive(Clone, Debug)]
pub struct ExactFrameData {
    pub pre_game_speed: f64,
    pub pre_freeze_rate: f64,
    pub pre_bounce_static: f64,
    pub pre_bounce_moving: f64,
    pub spawned_enemies: Vec<SpawnedEnemy>,
    pub rects_after: Vec<ExactRect>,
    pub pattern_id_after: Option<u8>,
}

/// Complete non-stopping exact engine trace for one `(game, actions)` pair.
#[derive(Clone, Debug)]
pub struct ExactActionTrace {
    pub horizon: u32,
    pub initial_pattern_id: Option<u8>,
    pub initial_has_kamikaze: bool,
    pub initial_moving_count: usize,
    pub initial_blast_count: usize,
    pub rects_at_0: Vec<ExactRect>,
    pub frames: Vec<ExactFrameData>,
    pub exact_first_hit: Option<u32>,
    pub exact_death_cause: Option<dodge_core::DeathCause>,
    pub exact_killer_serial: Option<dodge_core::EnemySerial>,
    pub exact_killer_born_in_window: bool,
    pub exact_hit_after_pattern_change: bool,
    pub pattern_changed_in_window: bool,
    /// `(serial, x, y, size, personality)` for every threat enemy alive at `frame == horizon`.
    pub end_enemies: Vec<(dodge_core::EnemySerial, f64, f64, f64, i8)>,
    pub end_player: (f64, f64),
    pub had_bounce: bool,
    pub had_pair_collision: bool,
    pub had_kamikaze_near: bool,
    pub had_blast: bool,
    pub had_active_rect: bool,
    pub had_spawn: bool,
    pub had_spawn_kamikaze: bool,
    pub had_new_pattern: bool,
    pub had_speed_change: bool,
}

impl ExactActionTrace {
    /// Bitmask of factors that can possibly affect `rollout_attributed` on this trace.
    /// Factors with a 0 bit are provable no-ops across all 2^10 coalitions.
    pub fn active_factor_bits(&self) -> u16 {
        let mut bits = OracleMask::PLAYER;
        let has_any_body =
            self.initial_moving_count > 0 || self.initial_blast_count > 0 || self.had_spawn;
        if has_any_body {
            bits |= OracleMask::FLIGHT | OracleMask::REBOUND | OracleMask::LIFECYCLE;
        }
        if self.initial_has_kamikaze || self.had_spawn_kamikaze {
            bits |= OracleMask::KAMIKAZE_RATE;
        }
        let spawned_total: usize = self.frames.iter().map(|f| f.spawned_enemies.len()).sum();
        if self.initial_moving_count + spawned_total >= 2 {
            bits |= OracleMask::PAIR_COLLISION;
        }
        if self.initial_pattern_id.is_some() || self.had_new_pattern {
            bits |= OracleMask::RECTS;
        }
        if self.had_spawn {
            bits |= OracleMask::SPAWNS;
        }
        if self.had_new_pattern {
            bits |= OracleMask::NEW_PATTERNS;
        }
        if self.had_speed_change {
            bits |= OracleMask::SPEED_ESCALATION;
        }
        bits
    }

    /// Activity flag for conditional error rate reporting per factor index `0..10`.
    pub fn factor_event_occurred(&self, factor_idx: usize) -> bool {
        match factor_idx {
            0 => true,                                            // player
            1 => self.initial_moving_count > 0 || self.had_spawn, // flight
            2 => self.had_kamikaze_near,                          // kamikaze_rate
            3 => self.had_bounce,                                 // rebound
            4 => self.had_pair_collision,                         // pair_collision
            5 => self.had_blast,                                  // lifecycle
            6 => self.had_active_rect,                            // rects
            7 => self.had_spawn,                                  // spawns
            8 => self.had_new_pattern,                            // new_patterns
            9 => self.had_speed_change,                           // speed_escalation
            _ => false,
        }
    }
}

fn read_exact_rects_from_game(game: &NativeGame) -> (Option<u8>, Vec<ExactRect>) {
    let Some(idx) = game.active_pattern_index() else {
        return (None, Vec::new());
    };
    let Some(pattern) = game.patterns().get(idx) else {
        return (None, Vec::new());
    };
    let moving = pattern.pattern_type == 1;
    let bounce_cap = pattern.bounce_cap;
    let rects = pattern
        .rects
        .iter()
        .map(|r| {
            let progress = r.sh.to_double();
            ExactRect {
                x: r.x.to_double(),
                y: r.y.to_double(),
                w: r.width.to_double(),
                h: r.height.to_double(),
                dx: r.dx.to_double(),
                dy: r.dy.to_double(),
                progress,
                moving,
                lethal: moving || progress >= 2.0 - 1e-6,
                pattern_bounce_cap: bounce_cap,
            }
        })
        .collect();
    (Some(pattern.id), rects)
}

/// Run a cloned `NativeGame` without stopping on lethal hits to record ground-truth
/// hit timing, killer origin, exogenous spawns/patterns, speed escalation, and final positions.
pub fn trace_exact_actions(game: &NativeGame, actions: &[usize]) -> Result<ExactActionTrace, String> {
    use std::collections::{BTreeMap, BTreeSet};
    let horizon = actions.len() as u32;
    let mut sim = game.clone();
    let initial_serials: BTreeSet<dodge_core::EnemySerial> = sim
        .enemy_serials()
        .into_iter()
        .flatten()
        .copied()
        .collect();
    let mut initial_has_kamikaze = false;
    let mut initial_moving_count = 0_usize;
    let mut initial_blast_count = 0_usize;
    for e in sim.enemies().iter().filter(|e| e.personality < 2) {
        if e.personality == 1 {
            initial_has_kamikaze = true;
        }
        if e.personality >= 0 {
            initial_moving_count += 1;
        } else if e.personality == -1 {
            initial_blast_count += 1;
        }
    }
    let initial_speed = sim.privileged_view().speed.to_double();
    let (initial_pattern_id, rects_at_0) = read_exact_rects_from_game(&sim);

    let mut frames = Vec::with_capacity(actions.len());
    let mut exact_first_hit = None;
    let mut exact_death_cause = None;
    let mut exact_killer_serial = None;
    let mut exact_killer_born_in_window = false;
    let mut exact_hit_after_pattern_change = false;
    let mut pattern_changed_in_window = false;

    let mut had_bounce = false;
    let mut had_pair_collision = false;
    let mut had_kamikaze_near = false;
    let mut had_blast = initial_blast_count > 0;
    let mut had_active_rect = initial_pattern_id.is_some();
    let mut had_spawn = false;
    let mut had_spawn_kamikaze = false;
    let mut had_new_pattern = false;
    let mut had_speed_change = false;

    for (idx, &act_idx) in actions.iter().enumerate() {
        let frame = idx as u32 + 1;
        let view_pre = sim.privileged_view();
        let pre_game_speed = view_pre.speed.to_double();
        let pre_freeze_rate = view_pre.freeze_rate.to_double();
        let pre_bounce_static = sim.bounce_cap_static().to_double();
        let pre_bounce_moving = sim.bounce_cap_moving().to_double();
        let pre_pattern_id = sim
            .active_pattern_index()
            .and_then(|pi| sim.patterns().get(pi))
            .map(|p| p.id);

        let p_pre = sim.player();
        let (px_pre, py_pre) = (p_pre.x.to_double(), p_pre.y.to_double());

        let mut prev_map: BTreeMap<dodge_core::EnemySerial, (f64, f64)> = BTreeMap::new();
        let pre_enemies = sim.enemies();
        if let Some(serials) = sim.enemy_serials() {
            for (&s, e) in serials.iter().zip(pre_enemies.iter()) {
                prev_map.insert(s, (e.vx.to_double(), e.vy.to_double()));
            }
        }
        if !had_kamikaze_near {
            for e in pre_enemies {
                if e.personality == 1
                    && (e.x.to_double() - px_pre).hypot(e.y.to_double() - py_pre) <= 25.0
                {
                    had_kamikaze_near = true;
                    break;
                }
            }
        }
        if !had_pair_collision {
            let n = pre_enemies.len();
            'pair: for i in 0..n {
                let a = &pre_enemies[i];
                if a.personality < 0 || a.personality >= 2 || !a.inside || a.is_dying {
                    continue;
                }
                for b in &pre_enemies[(i + 1)..n] {
                    if b.personality < 0 || b.personality >= 2 || !b.inside || b.is_dying {
                        continue;
                    }
                    if a.x.add(a.size) > b.x
                        && a.y.add(a.size) > b.y
                        && a.x < b.x.add(b.size)
                        && a.y < b.y.add(b.size)
                    {
                        had_pair_collision = true;
                        break 'pair;
                    }
                }
            }
        }

        let mask = Action::ALL
            .get(act_idx)
            .copied()
            .unwrap_or(Action::Neutral)
            .mask();
        let (_res, hit_opt) = sim
            .advance_frame_headless_nostop(mask)
            .map_err(|e| format!("trace frame {frame}: {e}"))?;

        if exact_first_hit.is_none()
            && let Some((cause, killer_serial)) = hit_opt
        {
            exact_first_hit = Some(frame);
            exact_death_cause = Some(cause);
            exact_killer_serial = killer_serial;
            exact_killer_born_in_window =
                killer_serial.is_some_and(|s| !initial_serials.contains(&s));
            exact_hit_after_pattern_change = pre_pattern_id != initial_pattern_id;
        }

        let mut spawned_enemies = Vec::new();
        if let Some(serials) = sim.enemy_serials() {
            for (&serial, e) in serials.iter().zip(sim.enemies().iter()) {
                if e.personality == -1 {
                    had_blast = true;
                }
                if e.personality >= 2 {
                    continue;
                }
                if let Some(&(pvx, pvy)) = prev_map.get(&serial) {
                    if !had_bounce
                        && ((e.vx.to_double() - pvx).abs() >= 0.05
                            || (e.vy.to_double() - pvy).abs() >= 0.05)
                    {
                        had_bounce = true;
                    }
                } else if e.personality >= 0 {
                    had_spawn = true;
                    if e.personality == 1 {
                        had_spawn_kamikaze = true;
                    }
                    spawned_enemies.push(SpawnedEnemy {
                        serial,
                        x: e.x.to_double(),
                        y: e.y.to_double(),
                        vx: e.vx.to_double(),
                        vy: e.vy.to_double(),
                        size: e.size.to_double(),
                        max_size: e.max_size.to_double(),
                        kind: usize::from(e.personality == 1),
                        enemy_speed: e.speed.to_double(),
                        inside: e.inside,
                    });
                }
            }
        }

        let (pattern_id_after, rects_after) = read_exact_rects_from_game(&sim);
        if pattern_id_after.is_some() {
            had_active_rect = true;
        }
        if pattern_id_after != initial_pattern_id {
            pattern_changed_in_window = true;
            if pattern_id_after.is_some() {
                had_new_pattern = true;
            }
        }
        if (sim.privileged_view().speed.to_double() - initial_speed).abs() > 1e-9 {
            had_speed_change = true;
        }

        frames.push(ExactFrameData {
            pre_game_speed,
            pre_freeze_rate,
            pre_bounce_static,
            pre_bounce_moving,
            spawned_enemies,
            rects_after,
            pattern_id_after,
        });
    }

    let mut end_enemies = Vec::new();
    if let Some(serials) = sim.enemy_serials() {
        for (&serial, e) in serials.iter().zip(sim.enemies().iter()) {
            if e.personality < 2 {
                end_enemies.push((
                    serial,
                    e.x.to_double(),
                    e.y.to_double(),
                    e.size.to_double(),
                    e.personality,
                ));
            }
        }
    }
    let end_p = sim.player();
    Ok(ExactActionTrace {
        horizon,
        initial_pattern_id,
        initial_has_kamikaze,
        initial_moving_count,
        initial_blast_count,
        rects_at_0,
        frames,
        exact_first_hit,
        exact_death_cause,
        exact_killer_serial,
        exact_killer_born_in_window,
        exact_hit_after_pattern_change,
        pattern_changed_in_window,
        end_enemies,
        end_player: (end_p.x.to_double(), end_p.y.to_double()),
        had_bounce,
        had_pair_collision,
        had_kamikaze_near,
        had_blast,
        had_active_rect,
        had_spawn,
        had_spawn_kamikaze,
        had_new_pattern,
        had_speed_change,
    })
}

/// Output of one counterfactual attributed rollout.
#[derive(Clone, Debug)]
pub struct AttributedRollout {
    pub cost: f64,
    pub first_hit: Option<u32>,
    /// `(serial, x, y, size)` of tracked bodies alive at the final horizon frame.
    pub end_positions: Vec<(dodge_core::EnemySerial, f64, f64, f64)>,
    pub end_player: (f64, f64),
}

#[derive(Clone, Copy, Debug)]
struct AttrBody {
    body: Body,
    serial: Option<dodge_core::EnemySerial>,
    enemy_speed: f64,
    life: f64,
    max_size: f64,
    spawned_in_window: bool,
}

#[inline]
fn exact_rect_to_body(r: &ExactRect) -> RectBody {
    RectBody {
        x: r.x,
        y: r.y,
        w: r.w,
        h: r.h,
        vx: 0.0,
        vy: 0.0,
        vw: 0.0,
        vh: 0.0,
        oscillating: [false, false],
        progress: r.progress,
        lethal_age: None,
        trend: if !r.moving && r.progress < 2.0 - 1e-6 {
            1.0
        } else {
            0.0
        },
        moving: r.moving,
        lethal: r.lethal,
    }
}

#[inline]
fn exact_apply_rect_rebound(
    body: &mut Body,
    rect: &ExactRect,
    bounce_static: f64,
    bounce_moving: f64,
    use_exact_rects: bool,
) {
    let bounce_ready = if use_exact_rects {
        (rect.progress - 2.0).abs() <= 1e-6
    } else if !rect.moving {
        rect.lethal
    } else {
        rect.progress >= 1.95
    };
    if !bounce_ready {
        return;
    }
    if body.x + body.vx < rect.x + rect.w
        && body.x + body.size > rect.x + rect.dx
        && body.y + body.size > rect.y + rect.dy
        && body.y + body.vy < rect.y + rect.h
    {
        let minimum = if !rect.moving {
            bounce_static
        } else {
            bounce_moving
        };
        if body.x + body.vx < rect.x {
            body.vx = -(body.vx.abs().max(minimum));
        } else if body.x + body.vx + body.size > rect.x + rect.w {
            body.vx = body.vx.abs().max(minimum);
        }
        if body.y + body.vy < rect.y {
            body.vy = -(body.vy.abs().max(minimum));
        } else if body.y + body.vy + body.size > rect.y + rect.h {
            body.vy = body.vy.abs().max(minimum);
        }
        let mut cap = minimum;
        if rect.pattern_bounce_cap {
            cap -= 0.15;
        }
        body.vx = body.vx.abs().min(cap).copysign(body.vx);
        body.vy = body.vy.abs().min(cap).copysign(body.vy);
    }
}

/// Counterfactual world-model rollout replacing any subset `mask` of the 10 factors
/// with exact engine rules or ground-truth exogenous events along `actions`.
///
/// When `mask == OracleMask::NONE`, `no_stop == false`, and `include_spawn_penalty == true`,
/// this reproduces `rollout_core_ext` for Tier 1.1 default scoring bit-for-bit.
pub fn rollout_attributed(
    model: &PhysicsModel,
    game: &NativeGame,
    actions: &[usize],
    trace: &ExactActionTrace,
    mask: OracleMask,
    no_stop: bool,
    include_spawn_penalty: bool,
) -> AttributedRollout {
    use dodge_core::PicoFixed;
    let horizon = actions.len() as u32;
    let player = game.player();
    let size = player.size.to_double();
    let (mut px, mut py) = (player.x.to_double(), player.y.to_double());
    let (mut pvx, mut pvy) = (player.vx.to_double(), player.vy.to_double());
    let (mut pfx, mut pfy) = (player.x, player.y);
    let (mut pfvx, mut pfvy) = (player.vx, player.vy);

    let view0 = game.privileged_view();
    let init_game_speed = view0.speed.to_double();
    let init_freeze_rate = view0.freeze_rate.to_double();
    let init_global_rate = init_game_speed * init_freeze_rate;
    let init_bounce_static = game.bounce_cap_static().to_double();
    let init_bounce_moving = game.bounce_cap_moving().to_double();
    let difficulty = game.difficulty();

    let serials0 = game.enemy_serials();
    let mut enemies: Vec<AttrBody> = game
        .enemies()
        .iter()
        .enumerate()
        .filter(|(_, e)| e.personality < 2)
        .map(|(idx, e)| {
            let moves = e.personality >= 0;
            let enemy_speed = e.speed.to_double();
            let body = Body {
                x: e.x.to_double(),
                y: e.y.to_double(),
                vx: e.vx.to_double(),
                vy: e.vy.to_double(),
                size: if moves {
                    e.size.to_double().max(ADULT_SIZE)
                } else {
                    e.size.to_double()
                },
                uncertainty: 0.0,
                kind: usize::from(e.personality == 1),
                rate: init_global_rate * enemy_speed,
                moves,
                blast: e.personality == -1,
                growing: e.isizing,
                dying: e.is_dying,
                collision_delay: false,
                diagnostic_id: None,
                inside: e.inside,
            };
            AttrBody {
                body,
                serial: serials0.and_then(|s| s.get(idx)).copied(),
                enemy_speed,
                life: e.life.map_or(0.0, |l| l.to_double()),
                max_size: e.max_size.to_double(),
                spawned_in_window: false,
            }
        })
        .collect();

    // Prepare rectangle timelines for all 4 combinations of (RECTS, NEW_PATTERNS).
    let use_exact_rects = mask.has(OracleMask::RECTS);
    let use_new_patterns = mask.has(OracleMask::NEW_PATTERNS);
    let mut learned_rects: Vec<RectBody> = if !use_exact_rects {
        let mut r = read_rects(game);
        if let Some(rect_net) = &model.rect_net {
            for rect in &mut r {
                rect.lethal = eval_rect_net(rect_net, rect)[5] > 0.0;
            }
        }
        r
    } else {
        Vec::new()
    };
    let mut new_pattern_wait_vel: Option<usize> = None;
    let mut prev_exact_pat_id = trace.initial_pattern_id;

    let rect_count_init = if use_exact_rects {
        trace.rects_at_0.len()
    } else {
        learned_rects.len()
    };
    let rect_count_key =
        (include_spawn_penalty && model.spawn.is_some() && model.spawn_net.is_none())
            .then(|| rect_count_init.to_string());

    let (hit_base, hit_slope) = (5_000.0, 50.0);
    let mut cost = 0.0;
    let mut clearance = f64::INFINITY;
    let mut first_hit = None;

    const ENGINE_FRICTION: f64 = 64_880.0 / 65_536.0;
    const ENGINE_ACCEL: f64 = 655.0 / 65_536.0;
    const ENGINE_SPEED_STEP: f64 = 655.0 / 65_536.0;
    const ENGINE_PLAYER_FRICTION: PicoFixed = PicoFixed::from_raw(52_428);
    const ENGINE_PLAYER_SPEED: PicoFixed = PicoFixed::from_raw(32_768);
    const ENGINE_PLAYER_MIN: PicoFixed = PicoFixed::from_int(2);
    const ENGINE_PLAYER_MAX: PicoFixed = PicoFixed::from_int(125);

    for frame in 1..=horizon {
        let fidx = (frame - 1) as usize;
        let fdata = &trace.frames[fidx];

        // Build current frame's active rectangles (`cur_rects`) and optional exact metadata (`cur_exact_rects`).
        let exact_pre_slice: &[ExactRect] = if fidx == 0 {
            &trace.rects_at_0
        } else {
            &trace.frames[fidx - 1].rects_after
        };
        let exact_pre_pat_id = if fidx == 0 {
            trace.initial_pattern_id
        } else {
            trace.frames[fidx - 1].pattern_id_after
        };
        let allow_exact_pre = use_new_patterns || exact_pre_pat_id == trace.initial_pattern_id;

        let cur_rects: Vec<RectBody> = if use_exact_rects {
            if allow_exact_pre {
                exact_pre_slice.iter().map(exact_rect_to_body).collect()
            } else {
                Vec::new()
            }
        } else {
            learned_rects.clone()
        };

        // Exact metadata for REBOUND oracle (dx, dy, bounce_cap).
        let cur_exact_for_rebound: Vec<ExactRect> = if use_exact_rects {
            if allow_exact_pre {
                exact_pre_slice.to_vec()
            } else {
                Vec::new()
            }
        } else {
            // Pair learned rect geometry with pattern dx/dy/bounce_cap if counts match.
            let same_count = allow_exact_pre && exact_pre_slice.len() == cur_rects.len();
            cur_rects
                .iter()
                .enumerate()
                .map(|(i, r)| ExactRect {
                    x: r.x,
                    y: r.y,
                    w: r.w,
                    h: r.h,
                    dx: if same_count { exact_pre_slice[i].dx } else { 0.0 },
                    dy: if same_count { exact_pre_slice[i].dy } else { 0.0 },
                    progress: r.progress,
                    moving: r.moving,
                    lethal: r.lethal,
                    pattern_bounce_cap: same_count && exact_pre_slice[i].pattern_bounce_cap,
                })
                .collect()
        };

        // 1. Hit check (start of frame, before player & enemies move).
        let rect_hit = cur_rects
            .iter()
            .any(|rect| rect.lethal && rect_hits(px, py, size, rect));
        let enemy_hit = enemies.iter().any(|ab| hits(px, py, size, &ab.body));
        if (rect_hit || enemy_hit) && first_hit.is_none() {
            cost += hit_base - hit_slope * f64::from(frame);
            clearance = 0.0;
            first_hit = Some(frame);
            if !no_stop {
                break;
            }
        }

        // 2. Player dynamics (`OracleMask::PLAYER`).
        let act_idx = actions[fidx];
        let direction = DIRECTIONS.get(act_idx).copied().unwrap_or((0.0, 0.0));
        if mask.has(OracleMask::PLAYER) {
            pfvx = pfvx.mul_fixed(ENGINE_PLAYER_FRICTION);
            pfvy = pfvy.mul_fixed(ENGINE_PLAYER_FRICTION);
            if direction.0 < 0.0 {
                pfvx = pfvx.sub(ENGINE_PLAYER_SPEED);
            } else if direction.0 > 0.0 {
                pfvx = pfvx.add(ENGINE_PLAYER_SPEED);
            }
            if direction.1 < 0.0 {
                pfvy = pfvy.sub(ENGINE_PLAYER_SPEED);
            } else if direction.1 > 0.0 {
                pfvy = pfvy.add(ENGINE_PLAYER_SPEED);
            }
            pfx = pfx.add(pfvx).clamp(ENGINE_PLAYER_MIN, ENGINE_PLAYER_MAX);
            pfy = pfy.add(pfvy).clamp(ENGINE_PLAYER_MIN, ENGINE_PLAYER_MAX);
            px = pfx.to_double();
            py = pfy.to_double();
            pvx = pfvx.to_double();
            pvy = pfvy.to_double();
        } else if let Some(player_net) = &model.player_net {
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

        // 3. Optional empirical spawn penalty (only when `include_spawn_penalty` is true).
        if include_spawn_penalty && first_hit.is_none() {
            let spawn_rate = eval_spawn_risk(
                model,
                px,
                py,
                rect_count_init,
                difficulty,
                rect_count_key.as_deref(),
            );
            if spawn_rate > 0.0 {
                cost += spawn_rate * (hit_base - hit_slope * f64::from(frame));
            }
        }

        // 4. Speed escalation (`OracleMask::SPEED_ESCALATION`).
        let (cur_game_speed, cur_freeze_rate, cur_bounce_static, cur_bounce_moving) =
            if mask.has(OracleMask::SPEED_ESCALATION) {
                (
                    fdata.pre_game_speed,
                    fdata.pre_freeze_rate,
                    fdata.pre_bounce_static,
                    fdata.pre_bounce_moving,
                )
            } else {
                (
                    init_game_speed,
                    init_freeze_rate,
                    init_bounce_static,
                    init_bounce_moving,
                )
            };
        let cur_global_rate = cur_game_speed * cur_freeze_rate;
        if mask.has(OracleMask::SPEED_ESCALATION) {
            for ab in &mut enemies {
                if ab.body.moves {
                    ab.body.rate = cur_global_rate * ab.enemy_speed;
                } else if ab.body.blast {
                    ab.body.rate = cur_global_rate;
                }
            }
        }

        // 5. Enemy motion: `KAMIKAZE_RATE`, `FLIGHT`, `REBOUND`.
        let mut enemy_gap = f64::INFINITY;
        let mut blast_gap = f64::INFINITY;
        for ab in &mut enemies {
            let body = &mut ab.body;
            if ab.spawned_in_window && body.moves && body.size < ab.max_size {
                body.size = (body.size + cur_freeze_rate).min(ab.max_size);
            }
            if body.moves {
                if body.kind == 1 {
                    if mask.has(OracleMask::KAMIKAZE_RATE) {
                        let dist = (body.x - px).hypot(body.y - py);
                        if dist <= 25.0 {
                            ab.enemy_speed -= ENGINE_SPEED_STEP;
                        } else if ab.enemy_speed < 1.0 {
                            ab.enemy_speed += ENGINE_SPEED_STEP;
                        } else {
                            ab.enemy_speed = 1.0;
                        }
                        body.rate = cur_global_rate * ab.enemy_speed;
                    } else if let Some(rate_net) = &model.kamikaze_rate_net
                        && cur_global_rate > 1e-6
                    {
                        let dx_abs = (body.x - px).abs();
                        let dy_abs = (body.y - py).abs();
                        let dist = dx_abs.hypot(dy_abs);
                        let input = [
                            dx_abs / 64.0,
                            dy_abs / 64.0,
                            dist / 64.0,
                            body.rate / cur_global_rate,
                            1.0,
                        ];
                        let dr_rel = mlp_forward_vec::<1>(rate_net, &input)[0];
                        body.rate += cur_global_rate * dr_rel;
                        ab.enemy_speed = body.rate / cur_global_rate;
                    }
                }
                if mask.has(OracleMask::FLIGHT) {
                    body.vx *= ENGINE_FRICTION;
                    body.vy *= ENGINE_FRICTION;
                    if body.x < px {
                        body.vx += ENGINE_ACCEL;
                    } else if body.x > px {
                        body.vx -= ENGINE_ACCEL;
                    }
                    if body.y < py {
                        body.vy += ENGINE_ACCEL;
                    } else if body.y > py {
                        body.vy -= ENGINE_ACCEL;
                    }
                } else {
                    let (fx, fy) = model.force_fast(body.x - px, body.y - py, body.kind);
                    body.vx += fx - model.gamma * body.vx;
                    body.vy += fy - model.gamma * body.vy;
                }
                if mask.has(OracleMask::REBOUND) {
                    for er in &cur_exact_for_rebound {
                        exact_apply_rect_rebound(
                            body,
                            er,
                            cur_bounce_static,
                            cur_bounce_moving,
                            use_exact_rects,
                        );
                    }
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
                } else if let Some(rebound_net) = &model.rebound_net {
                    for rect in &cur_rects {
                        if rect.lethal && rect_overlaps_for_rebound(body, rect) {
                            apply_rebound_net(
                                rebound_net,
                                body,
                                Some(rect),
                                cur_game_speed,
                                difficulty,
                            );
                        }
                    }
                    if body.inside && near_arena_wall(body) {
                        apply_rebound_net(rebound_net, body, None, cur_game_speed, difficulty);
                    }
                }
                body.x += body.rate * body.vx;
                body.y += body.rate * body.vy;
                body.inside |= (1.0..=128.0).contains(&body.x);
            } else if body.blast {
                if mask.has(OracleMask::FLIGHT) {
                    body.vx *= ENGINE_FRICTION;
                    body.vy *= ENGINE_FRICTION;
                } else {
                    body.vx -= model.gamma * body.vx;
                    body.vy -= model.gamma * body.vy;
                }
                if mask.has(OracleMask::REBOUND) {
                    for er in &cur_exact_for_rebound {
                        exact_apply_rect_rebound(
                            body,
                            er,
                            cur_bounce_static,
                            cur_bounce_moving,
                            use_exact_rects,
                        );
                    }
                } else if let Some(rebound_net) = &model.rebound_net {
                    for rect in &cur_rects {
                        if rect.lethal && rect_overlaps_for_rebound(body, rect) {
                            apply_rebound_net(
                                rebound_net,
                                body,
                                Some(rect),
                                cur_game_speed,
                                difficulty,
                            );
                        }
                    }
                }
                body.x += body.rate * body.vx;
                body.y += body.rate * body.vy;
            }
            let clr = box_clearance(px, py, size, body.x, body.y, body.size);
            if body.blast {
                blast_gap = blast_gap.min(clr);
            } else {
                enemy_gap = enemy_gap.min(clr);
            }
        }

        // 6. Pair collisions (`OracleMask::PAIR_COLLISION`).
        let raw_bodies: Vec<Body> = enemies.iter().map(|ab| ab.body).collect();
        let pair_collided = if mask.has(OracleMask::PAIR_COLLISION) {
            let mut collided = vec![false; raw_bodies.len()];
            let n = raw_bodies.len();
            for i in 0..n {
                let a = &raw_bodies[i];
                if a.blast || a.dying || !a.moves || !a.inside {
                    continue;
                }
                for j in (i + 1)..n {
                    let b = &raw_bodies[j];
                    if b.blast || b.dying || !b.moves || !b.inside {
                        continue;
                    }
                    if a.x + a.size > b.x
                        && a.y + a.size > b.y
                        && a.x < b.x + b.size
                        && a.y < b.y + b.size
                    {
                        collided[i] = true;
                        collided[j] = true;
                    }
                }
            }
            collided
        } else {
            mark_pair_collisions(model, &raw_bodies)
        };

        // 7. Rectangle step & lethal overlap (`OracleMask::RECTS`, `OracleMask::NEW_PATTERNS`).
        let mut rect_min_gap = f64::INFINITY;
        let mut rect_lethal_ov = vec![false; enemies.len()];
        if use_exact_rects {
            let allow_after =
                use_new_patterns || fdata.pattern_id_after == trace.initial_pattern_id;
            let next_rects: Vec<RectBody> = if allow_after {
                fdata.rects_after.iter().map(exact_rect_to_body).collect()
            } else {
                Vec::new()
            };
            let same_pattern = fdata.pattern_id_after == exact_pre_pat_id
                && cur_rects.len() == next_rects.len();
            for (idx, rect) in next_rects.iter().enumerate() {
                let was_lethal = if same_pattern {
                    cur_rects[idx].lethal
                } else {
                    false
                };
                record_lethal_rect_gap_and_overlap(
                    px,
                    py,
                    size,
                    rect,
                    was_lethal,
                    &raw_bodies,
                    &mut rect_min_gap,
                    &mut rect_lethal_ov,
                );
            }
        } else {
            // Check whether a new pattern started on this frame when NEW_PATTERNS is ON.
            let new_pat_started = use_new_patterns
                && fdata.pattern_id_after.is_some()
                && fdata.pattern_id_after != prev_exact_pat_id;
            let fill_new_pat_vel = use_new_patterns
                && new_pattern_wait_vel == Some(fidx)
                && fdata.pattern_id_after == prev_exact_pat_id
                && fdata.rects_after.len() == learned_rects.len();
            if new_pat_started {
                learned_rects = fdata.rects_after.iter().map(exact_rect_to_body).collect();
                if let Some(rect_net) = &model.rect_net {
                    for rect in &mut learned_rects {
                        rect.lethal = eval_rect_net(rect_net, rect)[5] > 0.0;
                    }
                }
                new_pattern_wait_vel = Some(fidx + 1);
                for rect in &learned_rects {
                    record_lethal_rect_gap_and_overlap(
                        px,
                        py,
                        size,
                        rect,
                        false,
                        &raw_bodies,
                        &mut rect_min_gap,
                        &mut rect_lethal_ov,
                    );
                }
            } else if fill_new_pat_vel {
                // First step of a newly started pattern: derive (vx, vy, vw, vh) via 1-frame finite diff
                // identical to `read_rects`, then let `rect_net` evolve all subsequent frames.
                for (rect, next_exact) in learned_rects.iter_mut().zip(fdata.rects_after.iter()) {
                    let was_lethal = rect.lethal;
                    let dprog = next_exact.progress - rect.progress;
                    rect.vx = next_exact.x - rect.x;
                    rect.vy = next_exact.y - rect.y;
                    rect.vw = next_exact.w - rect.w;
                    rect.vh = next_exact.h - rect.h;
                    rect.x = next_exact.x;
                    rect.y = next_exact.y;
                    rect.w = next_exact.w;
                    rect.h = next_exact.h;
                    rect.progress = next_exact.progress;
                    rect.trend = if dprog > 1e-3 {
                        1.0
                    } else if dprog < -1e-3 {
                        -1.0
                    } else {
                        0.0
                    };
                    if let Some(rect_net) = &model.rect_net {
                        rect.lethal = eval_rect_net(rect_net, rect)[5] > 0.0;
                    } else {
                        rect.lethal = next_exact.lethal;
                    }
                    record_lethal_rect_gap_and_overlap(
                        px,
                        py,
                        size,
                        rect,
                        was_lethal,
                        &raw_bodies,
                        &mut rect_min_gap,
                        &mut rect_lethal_ov,
                    );
                }
                new_pattern_wait_vel = None;
            } else if let Some(rect_net) = &model.rect_net {
                for rect in &mut learned_rects {
                    let was_lethal = rect.lethal;
                    step_rect_net(rect_net, rect);
                    record_lethal_rect_gap_and_overlap(
                        px,
                        py,
                        size,
                        rect,
                        was_lethal,
                        &raw_bodies,
                        &mut rect_min_gap,
                        &mut rect_lethal_ov,
                    );
                }
            }
            prev_exact_pat_id = fdata.pattern_id_after;
        }

        // 8. Lifecycle (`OracleMask::LIFECYCLE`).
        if mask.has(OracleMask::LIFECYCLE) {
            let mut born: Vec<AttrBody> = Vec::new();
            let mut keep = vec![true; enemies.len()];
            for (idx, ab) in enemies.iter_mut().enumerate() {
                let pair_c = *pair_collided.get(idx).unwrap_or(&false);
                let rect_ov = *rect_lethal_ov.get(idx).unwrap_or(&false);
                let body = &mut ab.body;
                if body.blast {
                    let source_size = body.size;
                    if source_size < 30.0 && body.growing {
                        body.size += cur_freeze_rate;
                        body.x -= 0.5 * cur_freeze_rate;
                        body.y -= 0.5 * cur_freeze_rate;
                    }
                    if source_size >= 30.0 {
                        body.growing = false;
                    }
                    if !body.growing {
                        body.size -= cur_freeze_rate;
                        body.x += 0.5 * cur_freeze_rate;
                        body.y += 0.5 * cur_freeze_rate;
                    }
                    ab.life -= cur_freeze_rate;
                    if ab.life <= 0.0 {
                        keep[idx] = false;
                    }
                } else if body.dying {
                    if body.collision_delay {
                        body.collision_delay = false;
                    } else {
                        keep[idx] = false;
                        if body.kind == 1 {
                            let cx = body.x + body.size * 0.5;
                            let cy = body.y + body.size * 0.5;
                            let init_size = cur_freeze_rate;
                            born.push(AttrBody {
                                body: Body {
                                    x: cx - 0.5 * init_size,
                                    y: cy - 0.5 * init_size,
                                    vx: 0.0,
                                    vy: 0.0,
                                    size: init_size,
                                    uncertainty: 0.0,
                                    kind: 0,
                                    rate: cur_global_rate,
                                    moves: false,
                                    blast: true,
                                    growing: true,
                                    dying: false,
                                    collision_delay: false,
                                    diagnostic_id: None,
                                    inside: false,
                                },
                                serial: None,
                                enemy_speed: 1.0,
                                life: 60.0 - cur_freeze_rate,
                                max_size: 30.0,
                                spawned_in_window: false,
                            });
                        }
                    }
                } else if pair_c || rect_ov {
                    body.dying = true;
                    body.collision_delay = pair_c && !rect_ov;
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
        } else if let Some(lifecycle_net) = &model.lifecycle_net {
            let mut born: Vec<AttrBody> = Vec::new();
            let mut keep = vec![true; enemies.len()];
            for (idx, ab) in enemies.iter_mut().enumerate() {
                let pair_c = *pair_collided.get(idx).unwrap_or(&false);
                let rect_ov = *rect_lethal_ov.get(idx).unwrap_or(&false);
                let body = &mut ab.body;
                let growing = body.blast && body.growing;
                let size_int = body.size as usize;
                let out = if let Some(cache) = model.lifecycle_idle_cache.as_ref()
                    && !body.blast
                    && !body.dying
                    && !body.collision_delay
                    && !pair_c
                    && !rect_ov
                    && body.kind < 2
                    && (3..=6).contains(&size_int)
                    && body.size == size_int as f64
                {
                    cache[usize::from(growing) * 8 + body.kind * 4 + (size_int - 3)]
                } else {
                    let input = [
                        body.size / 30.0,
                        if growing { 1.0 } else { 0.0 },
                        if body.dying { 1.0 } else { 0.0 },
                        if body.collision_delay { 1.0 } else { 0.0 },
                        body.kind as f64,
                        if body.blast { 1.0 } else { 0.0 },
                        if pair_c { 1.0 } else { 0.0 },
                        if rect_ov { 1.0 } else { 0.0 },
                    ];
                    mlp_forward_vec::<6>(lifecycle_net, &input)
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
                        born.push(AttrBody {
                            body: Body {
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
                            },
                            serial: None,
                            enemy_speed: 1.0,
                            life: 59.0,
                            max_size: 30.0,
                            spawned_in_window: false,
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

        // 9. New enemy spawns (`OracleMask::SPAWNS`): inject post-birth-step enemies at end of frame.
        if mask.has(OracleMask::SPAWNS) {
            for sp in &fdata.spawned_enemies {
                enemies.push(AttrBody {
                    body: Body {
                        x: sp.x,
                        y: sp.y,
                        vx: sp.vx,
                        vy: sp.vy,
                        size: sp.size,
                        uncertainty: 0.0,
                        kind: sp.kind,
                        rate: cur_global_rate * sp.enemy_speed,
                        moves: true,
                        blast: false,
                        growing: false,
                        dying: false,
                        collision_delay: false,
                        diagnostic_id: None,
                        inside: sp.inside,
                    },
                    serial: Some(sp.serial),
                    enemy_speed: sp.enemy_speed,
                    life: 0.0,
                    max_size: sp.max_size,
                    spawned_in_window: true,
                });
            }
        }

        // 10. Default clearance cost accumulation (only while alive).
        if first_hit.is_none() {
            let gap = enemy_gap.min(blast_gap).min(rect_min_gap);
            clearance = clearance.min(gap);
            if gap.is_finite() {
                cost += 12.0 / (gap + 1.0).powi(2);
            }
            cost += 0.05 * wall_penalty(px, py);
        }
    }

    cost += GOAL_WEIGHT * (px - 64.0).hypot(py - 64.0);
    if clearance.is_finite() {
        cost += 8.0 * (-clearance / 3.0).exp();
    }

    let end_positions = enemies
        .iter()
        .filter_map(|ab| ab.serial.map(|id| (id, ab.body.x, ab.body.y, ab.body.size)))
        .collect();

    AttributedRollout {
        cost,
        first_hit,
        end_positions,
        end_player: (px, py),
    }
}

/// Lightweight exact-event tracer for `choose_with_foresight`: skips pair/bounce diagnostics
/// and `BTreeMap` allocations, recording only newly spawned threat enemies and newly started patterns.
fn trace_foresight_actions(
    game: &NativeGame,
    action_idx: usize,
    horizon: u32,
    track_spawns: bool,
    track_new_patterns: bool,
) -> Result<ExactActionTrace, String> {
    let mut sim = game.clone();
    let initial_pattern_id = sim
        .active_pattern_index()
        .and_then(|pi| sim.patterns().get(pi))
        .map(|p| p.id);
    let mut seen_serials: Vec<dodge_core::EnemySerial> = if track_spawns {
        sim.enemy_serials()
            .into_iter()
            .flatten()
            .copied()
            .collect()
    } else {
        Vec::new()
    };
    let mask = Action::ALL
        .get(action_idx)
        .copied()
        .unwrap_or(Action::Neutral)
        .mask();
    let mut frames = Vec::with_capacity(horizon as usize);
    let mut prev_pat_id = initial_pattern_id;
    let mut capture_next_rects = false;

    for frame in 1..=horizon {
        let _ = sim
            .advance_frame_headless_nostop(mask)
            .map_err(|e| format!("foresight trace frame {frame}: {e}"))?;

        let mut spawned_enemies = Vec::new();
        if track_spawns && let Some(serials) = sim.enemy_serials() {
            for (&serial, e) in serials.iter().zip(sim.enemies().iter()) {
                if !seen_serials.contains(&serial) {
                    seen_serials.push(serial);
                    if e.personality >= 0 && e.personality < 2 {
                        spawned_enemies.push(SpawnedEnemy {
                            serial,
                            x: e.x.to_double(),
                            y: e.y.to_double(),
                            vx: e.vx.to_double(),
                            vy: e.vy.to_double(),
                            size: e.size.to_double(),
                            max_size: e.max_size.to_double(),
                            kind: usize::from(e.personality == 1),
                            enemy_speed: e.speed.to_double(),
                            inside: e.inside,
                        });
                    }
                }
            }
        }

        let (pattern_id_after, rects_after) = if track_new_patterns {
            let cur_pat_id = sim
                .active_pattern_index()
                .and_then(|pi| sim.patterns().get(pi))
                .map(|p| p.id);
            let started = cur_pat_id.is_some() && cur_pat_id != prev_pat_id;
            let need_rects = started || (capture_next_rects && cur_pat_id == prev_pat_id);
            capture_next_rects = started;
            prev_pat_id = cur_pat_id;
            if need_rects {
                read_exact_rects_from_game(&sim)
            } else {
                (cur_pat_id, Vec::new())
            }
        } else {
            (None, Vec::new())
        };

        frames.push(ExactFrameData {
            pre_game_speed: 0.0,
            pre_freeze_rate: 1.0,
            pre_bounce_static: 0.0,
            pre_bounce_moving: 0.0,
            spawned_enemies,
            rects_after,
            pattern_id_after,
        });
    }

    Ok(ExactActionTrace {
        horizon,
        initial_pattern_id,
        initial_has_kamikaze: false,
        initial_moving_count: 0,
        initial_blast_count: 0,
        rects_at_0: Vec::new(),
        frames,
        exact_first_hit: None,
        exact_death_cause: None,
        exact_killer_serial: None,
        exact_killer_born_in_window: false,
        exact_hit_after_pattern_change: false,
        pattern_changed_in_window: false,
        end_enemies: Vec::new(),
        end_player: (0.0, 0.0),
        had_bounce: false,
        had_pair_collision: false,
        had_kamikaze_near: false,
        had_blast: false,
        had_active_rect: false,
        had_spawn: false,
        had_spawn_kamikaze: false,
        had_new_pattern: false,
        had_speed_change: false,
    })
}

/// Choose an action with the learned Tier 1.1 world model while optionally injecting
/// ground-truth future enemy spawns and/or newly starting patterns inside the 36-frame
/// lookahead window. Used for the `Learned + Foresight` cell of the 2x2 survival ablation.
pub fn choose_with_foresight(
    model: &PhysicsModel,
    game: &NativeGame,
    horizon: u32,
    inject_spawns: bool,
    inject_new_patterns: bool,
    include_spawn_penalty: bool,
) -> Result<(Action, [f64; 9]), String> {
    let mut mask_bits = 0_u16;
    if inject_spawns {
        mask_bits |= OracleMask::SPAWNS;
    }
    if inject_new_patterns {
        mask_bits |= OracleMask::NEW_PATTERNS;
    }
    let mask = OracleMask(mask_bits);
    let mut costs = [0.0; 9];
    let mut best = 0;
    let h = horizon as usize;
    for index in 0..9 {
        let actions = vec![index; h];
        let trace = trace_foresight_actions(
            game,
            index,
            horizon,
            inject_spawns,
            inject_new_patterns,
        )?;
        let mut c = rollout_attributed(
            model,
            game,
            &actions,
            &trace,
            mask,
            false,
            include_spawn_penalty,
        )
        .cost;
        if index == 0 {
            c += 0.25;
        }
        costs[index] = c;
        if costs[index] < costs[best] {
            best = index;
        }
    }
    let action = Action::ALL.get(best).copied().unwrap_or(Action::Neutral);
    Ok((action, costs))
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
            spawn_net: None,
            utility_cost: None,
            value_net: None,
            table: None,
            lifecycle_idle_cache: None,
        };
        model.table = Some(Arc::new(model.build_table()));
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

    #[test]
    fn tier1_lifecycle_ignores_non_blast_growing_flag() {
        // Output 2 (next_alive) drops strongly when input[1] (growing) is 1.0.
        let mut weights = vec![vec![0.0; 8]; 6];
        weights[2][1] = -20.0;
        let layers = vec![Layer {
            weights,
            bias: vec![0.0, 0.0, 5.0, -5.0, -5.0, -5.0],
            activation: Activation::Tanh,
            flat_weights: Vec::new(),
            in_dim: 0,
        }];
        let mut payload = serde_json::json!({
            "layers": [{"weights": [vec![0.0; 7]], "bias": [0.0]}],
            "gamma": 0.01,
            "lifecycle_net": layers.iter().map(|l| serde_json::json!({
                "weights": l.weights,
                "bias": l.bias,
            })).collect::<Vec<_>>(),
        });
        let parsed = PhysicsModel::from_json(&payload.to_string()).expect("parsed");
        let make_body = |blast: bool, growing: bool, size: f64| Body {
            x: 64.0,
            y: 64.0,
            vx: 0.0,
            vy: 0.0,
            size,
            uncertainty: 0.0,
            kind: 0,
            rate: 1.0,
            moves: !blast,
            blast,
            growing,
            dying: false,
            collision_delay: false,
            diagnostic_id: None,
            inside: true,
        };
        // Non-blast bodies (both cached size=4 and uncached size=7) must stay alive even when growing=true.
        let mut non_blasts = vec![make_body(false, true, 4.0), make_body(false, true, 7.0)];
        apply_lifecycle_net(
            parsed.lifecycle_net.as_ref().unwrap(),
            parsed.lifecycle_idle_cache.as_ref(),
            &mut non_blasts,
            &[false, false],
            &[false, false],
        );
        assert_eq!(non_blasts.len(), 2);

        // Blast body with growing=true uses input[1]=1.0, so next_alive becomes false and it is removed.
        let mut blast = vec![make_body(true, true, 4.0)];
        apply_lifecycle_net(
            parsed.lifecycle_net.as_ref().unwrap(),
            parsed.lifecycle_idle_cache.as_ref(),
            &mut blast,
            &[false],
            &[false],
        );
        assert_eq!(blast.len(), 0);
        let _ = &mut payload;
    }

    #[test]
    fn tier1_kamikaze_rate_allows_negative_reversal() {
        let payload = serde_json::json!({
            "layers": [{"weights": [vec![0.0; 7]], "bias": [0.0]}],
            "gamma": 0.0,
            "kamikaze_rate_net": [{
                "weights": [[0.0, 0.0, 0.0, 0.0, 0.0]],
                "bias": [-0.5]
            }],
        });
        let parsed = PhysicsModel::from_json(&payload.to_string()).expect("parsed");
        let mut game = dodge_core::NativeGame::new(dodge_core::NativeConfig {
            seed: 9,
            patterns_enabled: false,
            ..dodge_core::NativeConfig::new(9)
        });
        crate::start_game(&mut game).expect("start");
        let bodies = vec![Body {
            x: 10.0,
            y: 10.0,
            vx: 2.0,
            vy: 0.0,
            size: 3.0,
            uncertainty: 0.0,
            kind: 1,
            rate: 0.002,
            moves: true,
            blast: false,
            growing: false,
            dying: false,
            collision_delay: false,
            diagnostic_id: Some(0),
            inside: true,
        }];
        // Without .max(0.0), rate becomes 0.002 - 0.5*global (< 0), moving x backward below 10.0.
        let r = rollout_inner(&parsed, &game, &bodies, &[(0.0, 0.0)], 2, 1, None);
        assert_eq!(r.snapshot.len(), 1);
        assert!(
            r.snapshot[0][0] < 9.5,
            "expected kamikaze x to reverse below 9.5 via negative rate, got {}",
            r.snapshot[0][0]
        );
    }

    #[test]
    fn tier1_14_input_rect_net_tracks_lethal_age_and_matches_preroll() {
        // 14-input linear layer using lethal_age/512.0 normalization: once lethal_age grows, plateau turns off.
        let mut weights = vec![vec![0.0; 14]; 6];
        weights[4][11] = -25.0;
        weights[5][8] = 1.0;
        weights[5][11] = -15.0;
        let payload = serde_json::json!({
            "layers": [{"weights": [vec![0.0; 7]], "bias": [0.0]}],
            "gamma": 0.01,
            "rect_net": [{
                "weights": weights,
                "bias": [0.0, 0.0, 0.0, 0.0, 0.1, -0.98]
            }],
        });
        let parsed = PhysicsModel::from_json(&payload.to_string()).expect("parsed");
        let rect_net = parsed.rect_net.as_ref().unwrap();
        let initial = vec![RectBody {
            x: 16.0,
            y: 16.0,
            w: 16.0,
            h: 16.0,
            vx: 0.0,
            vy: 0.0,
            vw: 0.0,
            vh: 0.0,
            oscillating: [false, false],
            progress: 1.9,
            lethal_age: None,
            trend: 1.0,
            moving: false,
            lethal: false,
        }];
        let pre = preroll_rect_net(rect_net, initial.clone(), 20);
        // Becomes lethal after progress reaches 2.0, then turns non-lethal once lethal_age grows.
        assert!(!pre[0][0].lethal);
        assert!(pre[2][0].lethal);
        assert_eq!(pre[2][0].lethal_age, Some(1));
        assert!(pre.iter().skip(3).any(|frame| !frame[0].lethal));

        // Compare live stepping vs prerolled stepping in rollout_inner.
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
        let live_pre = preroll_rect_net(rect_net, read_rects(&game), 18);
        let r_live = rollout_inner(&parsed, &game, &bodies, &[(0.0, 0.0)], 18, 9, None);
        let r_pre = rollout_inner(&parsed, &game, &bodies, &[(0.0, 0.0)], 18, 9, Some(&live_pre));
        assert_eq!(r_live.cost.to_bits(), r_pre.cost.to_bits());
        assert_eq!(r_live.snapshot_rects, r_pre.snapshot_rects);
    }

    #[test]
    fn tier1_rebound_gate_blocks_velocity_change_when_logit_negative() {
        // 3-output rebound_net: output[2] logit = -10.0 + 20.0 * I(inside)
        let mut weights = vec![vec![0.0; 18]; 3];
        weights[0][0] = -2.0; // dvx = -2*vx when gate opens
        weights[2][3] = -100.0; // high positive when x < 0 (f3 < 0)
        let layers = vec![Layer {
            weights,
            bias: vec![0.0, 0.0, -5.0],
            activation: Activation::Tanh,
            flat_weights: Vec::new(),
            in_dim: 0,
        }];
        let mut body = Body {
            x: 2.0,
            y: 64.0,
            vx: -0.8,
            vy: 0.2,
            size: 4.0,
            uncertainty: 0.0,
            kind: 0,
            rate: 1.0,
            moves: true,
            blast: false,
            growing: false,
            dying: false,
            collision_delay: false,
            diagnostic_id: None,
            inside: true,
        };
        apply_rebound_net(&layers, &mut body, None, 1.5, 2);
        assert!((body.vx - (-0.8)).abs() < 1e-12, "gate should block pre-wall change");

        body.x = -2.5; // f3 = -2.5/8 = -0.3125 -> logit = +26.25 > 0
        apply_rebound_net(&layers, &mut body, None, 1.5, 2);
        assert!((body.vx - 0.8).abs() < 1e-12, "gate should apply bounce at wall");
    }

    #[test]
    fn tier1_rect_accel_gate_blocks_drift_when_logit_negative() {
        // 7-output rect_net with non-zero dvx/dvy weights but negative has_accel logit (-5.0).
        let layers = vec![Layer {
            weights: vec![vec![0.0; 14]; 7],
            bias: vec![0.05, -0.04, 0.02, -0.02, 0.0, 2.0, -5.0],
            activation: Activation::Relu,
            flat_weights: Vec::new(),
            in_dim: 0,
        }];
        let mut rect = RectBody {
            x: 50.0,
            y: -9.0,
            w: 2.0,
            h: 7.0,
            vx: 0.0,
            vy: 0.0,
            vw: 0.0,
            vh: 0.0,
            oscillating: [false, false],
            progress: 2.0,
            lethal_age: Some(1),
            trend: 0.0,
            moving: false,
            lethal: true,
        };
        for _ in 0..36 {
            step_rect_net(&layers, &mut rect);
        }
        assert!((rect.x - 50.0).abs() < 1e-12);
        assert!((rect.y - (-9.0)).abs() < 1e-12);
        assert!((rect.vx).abs() < 1e-12);
    }

    fn seeded_relu_mlp(widths: &[usize], seed: f64) -> Vec<Layer> {
        let mut layers: Vec<Layer> = widths
            .windows(2)
            .enumerate()
            .map(|(li, pair)| Layer {
                weights: (0..pair[1])
                    .map(|row| {
                        (0..pair[0])
                            .map(|col| ((row * 13 + col * 5 + li * 7) as f64 * 0.29 + seed).sin() * 0.2)
                            .collect()
                    })
                    .collect(),
                bias: (0..pair[1])
                    .map(|row| ((row + li * 3) as f64 * 0.17 + seed).cos() * 0.05)
                    .collect(),
                activation: Activation::Relu,
                flat_weights: Vec::new(),
                in_dim: 0,
            })
            .collect();
        flatten_layers(&mut layers);
        layers
    }

    #[test]
    fn tier2_utility_default_matches_legacy_tier1_costs() {
        let mut game = NativeGame::new(dodge_core::NativeConfig {
            seed: 31001,
            difficulty: 2,
            patterns_enabled: true,
            powerups_enabled: false,
            ..dodge_core::NativeConfig::new(31001)
        });
        crate::start_game(&mut game).expect("start game");
        for _ in 0..120 {
            if game
                .advance_frame_headless(Action::Neutral.mask())
                .expect("step")
                .dead
            {
                break;
            }
        }
        let mut legacy = model();
        legacy.spawn = Some(Spawn {
            radius: 15.0,
            points: vec![SpawnPoint {
                x: 64.0,
                y: 64.0,
                rate_default: 0.015,
                rate_by_rects: std::collections::HashMap::new(),
            }],
        });
        legacy.rect = Some(RectLaw {
            sh_step: 0.03,
            lethal_at: 2.0,
            lethal_frames: 0,
            size_oscillation: false,
            narrow_target: None,
            bounce_static: 1.5,
            bounce_moving: 2.5,
        });
        let mut util_model = legacy.clone();
        util_model.utility_cost = Some(UtilityCost::default());

        let (act_leg, costs_leg) = choose_with_prev(&legacy, &game, 36, Some(Action::Left));
        let (act_util, costs_util) = choose_with_prev(&util_model, &game, 36, Some(Action::Left));
        assert_eq!(act_leg, act_util);
        for (a, b) in costs_leg.iter().zip(&costs_util) {
            assert!((a - b).abs() < 1e-9, "legacy={a} vs util={b}");
        }
    }

    #[test]
    fn tier2_deepsets_is_permutation_invariant() {
        let vnet = DeepSetsValueNet {
            enemy_enc: seeded_relu_mlp(&[10, 32, 24], 0.3),
            rect_enc: seeded_relu_mlp(&[9, 24, 16], 0.9),
            head: seeded_relu_mlp(&[86, 32, 1], 1.7),
            ..DeepSetsValueNet::default()
        };
        let enemies = vec![
            [-0.4, 0.2, 0.1, -0.2, 0.5, 0.15, 0.0, 0.0, 0.0, 0.2],
            [0.3, -0.5, -0.3, 0.1, 0.8, 0.20, 1.0, 0.0, 0.0, -0.1],
            [0.1, 0.6, 0.05, 0.05, 1.2, 0.45, 0.0, 1.0, 0.0, 0.05],
            [-0.2, -0.1, 0.2, 0.3, 0.3, 0.13, 0.0, 0.0, 1.0, 0.4],
        ];
        let rects = vec![
            [0.2, 0.1, 0.5, 0.125, 0.6, 1.0, 1.0, 0.0, 0.0],
            [-0.5, 0.3, 0.1875, 0.5, 1.1, 0.4, 0.0, 1.0, 0.2],
            [0.0, -0.6, 0.4, 0.125, 0.2, 0.95, 0.0, 0.0, 0.0],
        ];
        let feats_a = DeepSetsFeatures {
            global: [0.05, -0.1, 0.2, -0.15, 0.8, 0.3],
            enemies: enemies.clone(),
            rects: rects.clone(),
        };
        let feats_b = DeepSetsFeatures {
            global: feats_a.global,
            enemies: vec![enemies[3], enemies[0], enemies[2], enemies[1]],
            rects: vec![rects[2], rects[0], rects[1]],
        };
        let va = eval_deepsets_value(&vnet, &feats_a);
        let vb = eval_deepsets_value(&vnet, &feats_b);
        assert!((va - vb).abs() < 1e-12, "va={va} vb={vb}");

        let empty = DeepSetsFeatures {
            global: feats_a.global,
            enemies: Vec::new(),
            rects: Vec::new(),
        };
        assert!(eval_deepsets_value(&vnet, &empty).is_finite());
        let direct = mlp_forward_vec::<1>(&vnet.head, &[0.25; 86])[0];
        assert!(direct.is_finite());
    }

    #[test]
    fn tier2_spawn_net_overrides_legacy_spawn_table() {
        let mut game = NativeGame::new(dodge_core::NativeConfig::new(42));
        crate::start_game(&mut game).expect("start game");
        let base = model();
        let mut with_net = base.clone();
        with_net.spawn = None;
        let mut spawn_net = seeded_relu_mlp(&[4, 16, 1], 0.5);
        if let Some(last) = spawn_net.last_mut() {
            last.weights[0].fill(0.0);
            last.bias[0] = 0.12;
        }
        flatten_layers(&mut spawn_net);
        with_net.spawn_net = Some(spawn_net);

        let risk = eval_spawn_risk(&with_net, 64.0, 64.0, 4, 2, None);
        assert!((risk - 0.12).abs() < 1e-12, "unexpected risk={risk}");
        let cost_base = rollout(&base, &game, &[], &[(0.0, 0.0)], 12, 0).cost;
        let cost_net = rollout(&with_net, &game, &[], &[(0.0, 0.0)], 12, 0).cost;
        assert!(cost_net - cost_base > 100.0, "net={cost_net} base={cost_base}");
    }

    #[test]
    fn tier2_switch_penalty_prefers_previous_action_on_tie() {
        let mut game = NativeGame::new(dodge_core::NativeConfig::new(42));
        crate::start_game(&mut game).expect("start game");
        let mut m = model();
        m.utility_cost = Some(UtilityCost {
            gap_w: 0.0,
            wall_w: 0.0,
            goal_w: 0.0,
            min_clear_w: 0.0,
            spawn_w: 0.0,
            neutral_bias: 10.0,
            switch_penalty: 5.0,
            ..UtilityCost::default()
        });
        assert_eq!(
            choose_with_prev(&m, &game, 12, Some(Action::Left)).0,
            Action::Left
        );
        assert_eq!(
            choose_with_prev(&m, &game, 12, Some(Action::Right)).0,
            Action::Right
        );
    }

    #[test]
    fn tier2_v2_utility_new_genes_zero_matches_default() {
        let mut game = NativeGame::new(dodge_core::NativeConfig {
            seed: 31002,
            difficulty: 2,
            patterns_enabled: true,
            powerups_enabled: false,
            ..dodge_core::NativeConfig::new(31002)
        });
        crate::start_game(&mut game).expect("start game");
        for _ in 0..160 {
            if game
                .advance_frame_headless(Action::Neutral.mask())
                .expect("step")
                .dead
            {
                break;
            }
        }
        let mut m_def = model();
        m_def.utility_cost = Some(UtilityCost::default());
        let mut m_explicit_zero = model();
        m_explicit_zero.utility_cost = Some(UtilityCost {
            closing_w: 0.0,
            corner_w: 0.0,
            corner_margin: 20.0,
            centroid_w: 0.0,
            ..UtilityCost::default()
        });
        let (a1, c1) = choose_with_prev(&m_def, &game, 36, Some(Action::Neutral));
        let (a2, c2) = choose_with_prev(&m_explicit_zero, &game, 36, Some(Action::Neutral));
        assert_eq!(a1, a2);
        for (x, y) in c1.iter().zip(&c2) {
            assert!((x - y).abs() < 1e-12, "x={x} y={y}");
        }

        let mut m_active = model();
        m_active.utility_cost = Some(UtilityCost {
            closing_w: 2.5,
            corner_w: 4.0,
            corner_margin: 24.0,
            centroid_w: 3.0,
            ..UtilityCost::default()
        });
        let (_a3, c3) = choose_with_prev(&m_active, &game, 36, Some(Action::Neutral));
        assert!(c3.iter().all(|v| v.is_finite()));
        assert!(c3.iter().zip(&c1).any(|(x, y)| (x - y).abs() > 1e-6));
    }

    #[test]
    fn tier2_v2_deepsets_lean_multitap_and_radius_permutation_invariant() {
        let vnet = DeepSetsValueNet {
            enemy_enc: seeded_relu_mlp(&[10, 16, 12], 0.4),
            rect_enc: seeded_relu_mlp(&[9, 12, 8], 1.1),
            head: seeded_relu_mlp(&[46, 24, 1], 1.9),
            tap_frames: vec![12, 24, 36],
            tap_weights: vec![0.35, 0.35, 1.0],
            entity_radius: 64.0,
            ..DeepSetsValueNet::default()
        };
        let bodies = vec![
            Body {
                x: 50.0,
                y: 50.0,
                vx: 0.4,
                vy: -0.2,
                size: 5.0,
                uncertainty: 0.0,
                kind: 0,
                rate: 1.0,
                moves: true,
                blast: false,
                growing: false,
                dying: false,
                collision_delay: false,
                diagnostic_id: None,
                inside: true,
            },
            Body {
                x: 127.0,
                y: 127.0,
                vx: 0.0,
                vy: 0.0,
                size: 4.0,
                uncertainty: 0.0,
                kind: 1,
                rate: 1.0,
                moves: true,
                blast: false,
                growing: false,
                dying: false,
                collision_delay: false,
                diagnostic_id: None,
                inside: true,
            },
        ];
        let rects = vec![
            RectBody {
                x: 40.0,
                y: 30.0,
                w: 20.0,
                h: 12.0,
                vx: 0.0,
                vy: 0.0,
                vw: 0.0,
                vh: 0.0,
                oscillating: [false, false],
                progress: 1.5,
                lethal_age: None,
                trend: 1.0,
                moving: false,
                lethal: false,
            },
            RectBody {
                x: 120.0,
                y: 120.0,
                w: 8.0,
                h: 8.0,
                vx: 0.0,
                vy: 0.0,
                vw: 0.0,
                vh: 0.0,
                oscillating: [false, false],
                progress: 2.0,
                lethal_age: Some(1),
                trend: 0.0,
                moving: false,
                lethal: true,
            },
        ];
        let fa = extract_deepsets_features_radius(
            20.0, 20.0, 0.2, -0.1, 2.0, &bodies, &rects, 12.0, 2, 2, 64.0,
        );
        // Far entities (127, 127) and rect (120, 120) are > 64 px away from (20, 20) and filtered out.
        assert_eq!(fa.enemies.len(), 1);
        assert_eq!(fa.rects.len(), 1);

        let bodies_rev = vec![bodies[1], bodies[0]];
        let rects_rev = vec![rects[1], rects[0]];
        let fb = extract_deepsets_features_radius(
            20.0,
            20.0,
            0.2,
            -0.1,
            2.0,
            &bodies_rev,
            &rects_rev,
            12.0,
            2,
            2,
            64.0,
        );
        let va = eval_deepsets_value(&vnet, &fa);
        let vb = eval_deepsets_value(&vnet, &fb);
        assert!(va.is_finite());
        assert!((va - vb).abs() < 1e-12, "va={va} vb={vb}");
    }

    #[test]
    fn tier2_v2_imagine_taps_matches_rollout_eval() {
        let mut game = NativeGame::new(dodge_core::NativeConfig {
            seed: 31003,
            difficulty: 1,
            patterns_enabled: true,
            powerups_enabled: false,
            ..dodge_core::NativeConfig::new(31003)
        });
        crate::start_game(&mut game).expect("start game");
        for _ in 0..80 {
            if game
                .advance_frame_headless(Action::Neutral.mask())
                .expect("step")
                .dead
            {
                break;
            }
        }
        let vnet = DeepSetsValueNet {
            enemy_enc: seeded_relu_mlp(&[10, 16, 12], 0.4),
            rect_enc: seeded_relu_mlp(&[9, 12, 8], 1.1),
            head: seeded_relu_mlp(&[46, 24, 1], 1.9),
            hit_base: 5000.0,
            hit_frame_slope: 50.0,
            value_w: 1.25,
            min_clear_w: 12.0,
            min_clear_scale: 3.5,
            spawn_w: 1.0,
            neutral_bias: 0.25,
            switch_penalty: 0.1,
            tap_frames: vec![12, 24, 36],
            tap_weights: vec![0.35, 0.35, 1.0],
            entity_radius: 64.0,
        };
        let mut m = model();
        m.value_net = Some(vnet.clone());

        let prev = Action::Up;
        let (_act, costs) = choose_fast_with_prev(&m, &game, 36, Some(prev));
        let imagined = imagine_deepsets_taps(&m, &game, 36, &[12, 24, 36], 64.0);
        for (idx, item) in imagined.iter().enumerate() {
            if item.first_hit.is_none() {
                let frames: Vec<u32> = item.taps.iter().map(|t| t.frame).collect();
                assert_eq!(frames, vec![12, 24, 36]);
            }
            let hit_term = item
                .first_hit
                .map_or(0.0, |h| vnet.hit_base - vnet.hit_frame_slope * f64::from(h));
            let clear_term = if item.min_gap < 127.99 {
                vnet.min_clear_w * (-item.min_gap / vnet.min_clear_scale.max(0.25)).exp()
            } else {
                0.0
            };
            let v_sum: f64 = item
                .taps
                .iter()
                .enumerate()
                .map(|(ti, tap)| {
                    vnet.tap_weights.get(ti).copied().unwrap_or(1.0)
                        * eval_deepsets_value(&vnet, &tap.features)
                })
                .sum();
            let mut rebuilt = hit_term
                + vnet.spawn_w * item.spawn_risk_sum
                + clear_term
                + vnet.value_w * v_sum;
            if idx == 0 {
                rebuilt += vnet.neutral_bias;
            }
            if Action::ALL.get(idx).copied().unwrap_or(Action::Neutral) != prev {
                rebuilt += vnet.switch_penalty;
            }
            assert!(
                (rebuilt - costs[idx]).abs() < 1e-9,
                "idx={idx}: rebuilt={rebuilt} vs cost={}",
                costs[idx]
            );
        }
    }

    #[test]
    fn tier3_state_json_exports_player_enemies_and_rects() {
        let config = crate::DangerConfig {
            seed: 42,
            difficulty: 2,
            patterns: true,
            powerups: false,
            max_frames: 600,
            heat_every: u32::MAX,
            ..Default::default()
        };
        let mut game = NativeGame::new(dodge_core::NativeConfig {
            seed: 42,
            difficulty: 2,
            patterns_enabled: true,
            powerups_enabled: false,
            ..dodge_core::NativeConfig::new(42)
        });
        crate::start_game(&mut game).expect("start game");
        let mut prev = RectSnapshot::new();
        let mut saw_enemy = false;
        let mut saw_rect = false;
        let mut sink = |record: crate::FrameRecord| -> Result<(), String> {
            let state = tier3_state_json(&game, &prev, 2);
            assert_eq!(state["d"].as_u64(), Some(2));
            assert!(state["spd"].as_f64().is_some_and(|v| v > 0.0 && v.is_finite()));
            assert_eq!(state["p"].as_array().map(Vec::len), Some(5));
            if let Some(enemies) = state["e"].as_array()
                && !enemies.is_empty()
            {
                saw_enemy = true;
                assert_eq!(enemies[0].as_array().map(Vec::len), Some(7));
            }
            if let Some(rects) = state["r"].as_array()
                && !rects.is_empty()
            {
                saw_rect = true;
                assert_eq!(rects[0].as_array().map(Vec::len), Some(9));
            }
            prev = rect_snapshot(&game);
            let act = Action::from_name(record.x.unwrap_or(record.a)).map_err(|e| e.to_string())?;
            game.advance_frame_headless(act.mask())
                .map_err(|e| e.to_string())?;
            Ok(())
        };
        crate::stream_episode(&config, crate::PolicyKind::Exact, Some(600), &mut sink)
            .expect("stream episode");
        assert!(saw_enemy, "expected at least one enemy in tier3_state_json");
        assert!(saw_rect, "expected at least one pattern rect in tier3_state_json");
    }

    #[test]
    fn attributed_none_matches_imagine_and_nostop_matches_engine() {
        let model_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/specialist_tier1_events.json");
        let text = std::fs::read_to_string(model_path).expect("tier1 model json");
        let model = PhysicsModel::from_json(&text).expect("parse tier1 model");

        let mut game = NativeGame::new(dodge_core::NativeConfig {
            seed: 31001,
            difficulty: 2,
            patterns_enabled: true,
            powerups_enabled: false,
            ..dodge_core::NativeConfig::new(31001)
        });
        crate::start_game(&mut game).expect("start game");
        let mut history = RectSnapshot::new();
        crate::observe::reset();
        let mut checked = 0_usize;

        for frame in 0..600_u32 {
            set_history(history.clone());
            crate::observe::feed(&game);
            if frame % 100 == 0 {
                // Verify exact ablation off matches choose_exact bit-for-bit.
                let (a_ex, c_ex) = crate::choose_exact(&game, 36).expect("choose_exact");
                let (a_ab, c_ab) =
                    crate::choose_exact_ablation(&game, 36, false, false).expect("ablation");
                assert_eq!(a_ex, a_ab);
                assert_eq!(c_ex, c_ab);

                // Verify choose_with_foresight(false, false, true) matches choose().
                let (a_ch, c_ch) = choose(&model, &game, 36);
                let (a_fw, c_fw) =
                    choose_with_foresight(&model, &game, 36, false, false, true).expect("foresight");
                assert_eq!(a_ch, a_fw);
                for i in 0..9 {
                    assert!(
                        (c_ch[i] - c_fw[i]).abs() < 1e-9,
                        "frame {frame} action {i}: choose={} vs attr={}",
                        c_ch[i],
                        c_fw[i]
                    );
                }

                // Verify rollout_attributed(NONE) matches imagine_actions AND trace_exact_actions matches engine.
                for act_idx in 0..9 {
                    let actions = vec![act_idx; 36];
                    let trace = trace_exact_actions(&game, &actions).expect("trace");
                    let prod = imagine_actions(&model, &game, &actions);
                    let attr = rollout_attributed(
                        &model,
                        &game,
                        &actions,
                        &trace,
                        OracleMask::NONE,
                        false,
                        true,
                    );
                    assert_eq!(prod.first_hit, attr.first_hit);
                    assert!(
                        (prod.cost - attr.cost).abs() < 1e-9,
                        "frame {frame} act {act_idx}: prod={} vs attr={}",
                        prod.cost,
                        attr.cost
                    );

                    // Also check no_stop preserves first_hit identically.
                    let attr_ns = rollout_attributed(
                        &model,
                        &game,
                        &actions,
                        &trace,
                        OracleMask::NONE,
                        true,
                        true,
                    );
                    assert_eq!(prod.first_hit, attr_ns.first_hit);

                    // Verify nostop trace exact_first_hit and DeathCause match standard advance_frame_headless.
                    let mut sim = game.clone();
                    let mut std_hit = None;
                    for (step, &ai) in actions.iter().enumerate() {
                        if sim
                            .advance_frame_headless(Action::ALL[ai].mask())
                            .expect("step")
                            .dead
                        {
                            std_hit = Some(step as u32 + 1);
                            break;
                        }
                    }
                    assert_eq!(trace.exact_first_hit, std_hit, "frame {frame} act {act_idx}");
                    assert_eq!(
                        trace.exact_death_cause,
                        sim.death_diagnostic().cause(),
                        "frame {frame} act {act_idx}"
                    );
                    checked += 1;
                }
            }
            let (action, _) = choose(&model, &game, 36);
            history = rect_snapshot(&game);
            if game
                .advance_frame_headless(action.mask())
                .expect("advance")
                .dead
            {
                break;
            }
        }
        assert!(checked >= 45, "expected at least 45 checked rollouts, got {checked}");
    }

    #[test]
    fn active_factor_pruning_matches_bruteforce_2_to_10_shapley() {
        let model_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/specialist_tier1_events.json");
        let text = std::fs::read_to_string(model_path).expect("tier1 model json");
        let model = PhysicsModel::from_json(&text).expect("parse tier1 model");

        let mut game = NativeGame::new(dodge_core::NativeConfig {
            seed: 31001,
            difficulty: 3,
            patterns_enabled: true,
            powerups_enabled: false,
            ..dodge_core::NativeConfig::new(31001)
        });
        crate::start_game(&mut game).expect("start game");
        let mut history = RectSnapshot::new();
        crate::observe::reset();
        for _ in 0..250 {
            set_history(history.clone());
            crate::observe::feed(&game);
            let (action, _) = choose(&model, &game, 36);
            history = rect_snapshot(&game);
            if game.advance_frame_headless(action.mask()).expect("step").dead {
                break;
            }
        }
        set_history(history);
        let actions = vec![0usize; 36];
        let trace = trace_exact_actions(&game, &actions).expect("trace");
        let active_bits = trace.active_factor_bits();

        // Verify every inactive bit is truly a no-op on a sample of base masks.
        for g in 0..OracleMask::NUM_FACTORS {
            if (active_bits & (1 << g)) == 0 {
                for &base in &[0_u16, active_bits, active_bits & 0x5555] {
                    let r0 = rollout_attributed(
                        &model,
                        &game,
                        &actions,
                        &trace,
                        OracleMask(base),
                        true,
                        false,
                    );
                    let r1 = rollout_attributed(
                        &model,
                        &game,
                        &actions,
                        &trace,
                        OracleMask(base | (1 << g)),
                        true,
                        false,
                    );
                    assert_eq!(r0.first_hit, r1.first_hit, "inactive bit {g} changed first_hit");
                    assert_eq!(r0.end_positions.len(), r1.end_positions.len());
                    for (a, b) in r0.end_positions.iter().zip(r1.end_positions.iter()) {
                        assert!((a.1 - b.1).abs() < 1e-12 && (a.2 - b.2).abs() < 1e-12);
                    }
                }
            }
        }
    }
}
