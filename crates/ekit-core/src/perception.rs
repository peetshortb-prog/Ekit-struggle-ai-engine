//! Perception and memory: optional helpers that turn raw world facts into
//! the features a stealth guard or a companion brain reads.
//!
//! Every stealth game hand-rolls the same things: a vision cone, hearing
//! that fades with distance, a suspicion meter that rises and decays, the
//! last place the player was seen and how long ago, the spots already
//! searched, and for a companion how well it knows each character and how
//! dangerous it thinks they are. This module computes them, once, the same
//! bits on every machine, so a brain (and its modes: `transition unaware ->
//! suspicious when suspicion >= 0.4`) can use them as plain features.
//!
//! **Optional and outside the decision.** Nothing here runs inside a think
//! call: the game calls [`MemoryTable::perceive`] before it, then
//! [`MemoryTable::write_features`] copies the outputs into the raw rows the
//! thinker reads (and [`MemoryTable::write_target_features`] into the
//! candidates' target features). A brain never knows whether a feature came
//! from here or from the game's own code, and a game that does not use the
//! helpers loses nothing.
//!
//! **The engine never raycasts.** The game supplies the world facts each
//! pulse ([`PerceiveInput`]: the NPC's position and facing, up to
//! [`MAX_PERCEIVE_TARGETS`] targets with the light on them, their cover and
//! whether the game's own line-of-sight test was blocked, the damage taken;
//! and the pulse's [`NoiseEvent`]s), in any units, any axes (nothing here
//! knows which way is up).
//!
//! **Determinism.** Only operations IEEE 754 specifies exactly: `+ - * /`,
//! `sqrt`, comparisons, `floor` and integer conversion. A vision cone is a
//! dot product against the cosine of its half-angle (the game passes
//! cosines, never angles); hearing falls off with squared distance; decay
//! is a multiplication by a constant per pulse; a value that decays below a
//! fixed floor becomes exactly 0, so no subnormal is ever stored. The same
//! inputs give the same memory on every platform, and the memory's state is
//! plain words, so a replay can store it (`ReplayLog::record_perception`).
//!
//! **Fixed size, no allocation.** A table is allocated once for `rows` NPCs
//! ([`MemoryTable::new`]); each row holds a fixed ring of
//! [`MAX_STIMULI`] recent stimuli, [`MAX_SEARCHED`] searched spots and
//! [`MAX_KNOWN_TARGETS`] known characters. Every per-pulse call allocates
//! nothing; when a ring is full the oldest (stimuli) or weakest (spots,
//! characters) entry is replaced.
//!
//! **Outputs** (one value per row after each perceive, in this order;
//! [`OUTPUT_NAMES`]): `suspicion`, `seen`, `seen_player`, `last_seen_age`,
//! `last_seen_dist`, `heard_noise`, `hurt`, `searched_nearby`,
//! `has_last_known`, `max_threat`. An adapter feeds one to a brain feature
//! with a field named `perceive.<output>`
//! (`map perceive.suspicion -> suspicion`); [`PerceptionBinding`] resolves
//! the columns once. Per target: `familiarity` and `threat`, written into
//! the target feature of that name.

// `!(x > 0.0)` is deliberate throughout: it is true for NaN, so a
// non-finite input sees, hears and counts nothing.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use crate::brain::{Brain, MAX_TARGETS, MAX_TARGET_FEATURES, MAX_WAYPOINTS, NO_ID};
use crate::error::{CoreError, Result};
use crate::thinker::{NpcCandidates, ObservationAdapter, MAX_POPULATION};

/// Targets one [`PerceiveInput`] may carry.
pub const MAX_PERCEIVE_TARGETS: usize = 4;
/// Recent stimuli each row remembers (a ring: the oldest is replaced).
pub const MAX_STIMULI: usize = 8;
/// Searched spots each row remembers (the weakest is replaced).
pub const MAX_SEARCHED: usize = 16;
/// Characters each row knows (familiarity and threat; the weakest is
/// replaced).
pub const MAX_KNOWN_TARGETS: usize = 8;
/// Most waypoints [`MemoryTable::propose_search`] returns.
pub const MAX_SEARCH_PROPOSALS: usize = MAX_WAYPOINTS;
/// Number of per-row outputs.
pub const PERCEPTION_OUTPUTS: usize = 10;
/// The outputs, by index: what `perceive.<name>` adapter fields read.
pub const OUTPUT_NAMES: [&str; PERCEPTION_OUTPUTS] = [
    "suspicion",
    "seen",
    "seen_player",
    "last_seen_age",
    "last_seen_dist",
    "heard_noise",
    "hurt",
    "searched_nearby",
    "has_last_known",
    "max_threat",
];
/// Prefix of an adapter field fed by an output (`perceive.suspicion`).
pub const FIELD_PREFIX: &str = "perceive.";
/// Target feature name [`MemoryTable::write_target_features`] fills with
/// familiarity.
pub const FAMILIARITY_FEATURE: &str = "familiarity";
/// Target feature name filled with threat.
pub const THREAT_FEATURE: &str = "threat";

/// Output index: suspicion meter, 0 to 1.
pub const OUT_SUSPICION: usize = 0;
/// Output index: how clearly the best-seen hostile target is seen this
/// pulse, 0 to 1.
pub const OUT_SEEN: usize = 1;
/// Output index: 1 if `seen >= seen_threshold` this pulse, else 0.
pub const OUT_SEEN_PLAYER: usize = 2;
/// Output index: pulses since the last-known position was updated (capped
/// at `max_age`; `max_age` when there is none).
pub const OUT_LAST_SEEN_AGE: usize = 3;
/// Output index: distance from the NPC to the last-known position
/// (`vision_range` when there is none).
pub const OUT_LAST_SEEN_DIST: usize = 4;
/// Output index: loudest noise heard this pulse, 0 to 1.
pub const OUT_HEARD_NOISE: usize = 5;
/// Output index: damage taken this pulse, 0 to 1.
pub const OUT_HURT: usize = 6;
/// Output index: how searched the area around the last-known position is,
/// 0 to 1.
pub const OUT_SEARCHED_NEARBY: usize = 7;
/// Output index: 1 if the row has a last-known position.
pub const OUT_HAS_LAST_KNOWN: usize = 8;
/// Output index: the highest threat among the characters the row knows.
pub const OUT_MAX_THREAT: usize = 9;

/// [`PerceiveInput::flags`]: the NPC is searching; the grid cell it stands
/// in is marked searched.
pub const PERCEIVE_SEARCHING: u32 = 1;
/// [`Stimulus::kind`]: a sighting.
pub const STIMULUS_SIGHT: u32 = 1;
/// [`Stimulus::kind`]: a noise.
pub const STIMULUS_SOUND: u32 = 2;
/// [`Stimulus::kind`]: damage taken.
pub const STIMULUS_DAMAGE: u32 = 3;

/// A decaying value below this is stored as exactly 0 (no subnormals, and
/// a meter that has calmed down reads 0, not 1e-30).
const FORGET: f32 = 1.0 / 4096.0;
/// A searched spot whose weight decays below this is forgotten.
const SPOT_FORGET: f32 = 1.0 / 64.0;

/// Tuning of one [`MemoryTable`], fixed at creation. Distances are in the
/// game's units; cosines are of half-angles from the facing direction (so a
/// 90-degree cone has `cos 45deg`). Every field must be finite.
/// [`MemoryConfig::default`] is a human-sized guard in metres.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MemoryConfig {
    /// Farthest a target can be seen (`> 0`).
    pub vision_range: f32,
    /// Within this distance a target is seen whatever the facing (a guard
    /// feels someone right behind it). `>= 0`.
    pub vision_near: f32,
    /// Cosine of the half-angle of the full-sight cone: inside it the angle
    /// costs nothing. `-1..=1`.
    pub vision_cos_fov: f32,
    /// Cosine of the half-angle of the peripheral cone (`<= vision_cos_fov`):
    /// between the two cones sight falls linearly from `peripheral_weight`
    /// to 0.
    pub vision_cos_peripheral: f32,
    /// Sight at the inner edge of the peripheral band, `0..=1`.
    pub peripheral_weight: f32,
    /// Sight multiplier in total darkness (`light = 0`), `0..=1`; full light
    /// multiplies by 1.
    pub light_floor: f32,
    /// `seen` at or above this is a sighting: `seen_player = 1` and the
    /// last-known position moves to the target. `0..=1`.
    pub seen_threshold: f32,
    /// A noise counts this much towards suspicion (`seen` counts 1, damage
    /// 1). `>= 0`.
    pub hearing_weight: f32,
    /// A noise heard at or above this is a stimulus and, without a
    /// sighting, moves the last-known position to the noise. `0..=1`.
    pub hearing_threshold: f32,
    /// Suspicion added per pulse at stimulus 1 (`stimulus = max(seen,
    /// heard_noise * hearing_weight, hurt)`). `>= 0`.
    pub suspicion_rise: f32,
    /// Suspicion is multiplied by this every pulse, before it rises.
    /// `0..=1`; [`half_life_decay`] gives the factor for a half-life.
    pub suspicion_decay: f32,
    /// Familiarity added per pulse a character is seen, times how clearly.
    /// `>= 0`.
    pub familiarity_rise: f32,
    /// Familiarity is multiplied by this every pulse. `0..=1`.
    pub familiarity_decay: f32,
    /// Threat added per pulse a hostile character is seen, times how
    /// clearly. `>= 0`.
    pub threat_sight: f32,
    /// Threat added to the character that hurt the NPC, times the damage.
    /// `>= 0`.
    pub threat_damage: f32,
    /// Threat is multiplied by this every pulse. `0..=1`.
    pub threat_decay: f32,
    /// Side of a searched-spot grid cell (`> 0`).
    pub search_cell: f32,
    /// A searched spot's weight (1 when searched) is multiplied by this
    /// every pulse; it is forgotten below 1/64. `0..=1`.
    pub search_decay: f32,
    /// Radius around the last-known position that `searched_nearby` counts
    /// and [`MemoryTable::propose_search`] proposes in. `>= 0`.
    pub search_radius: f32,
    /// Summed spot weight within `search_radius` that reads as
    /// `searched_nearby = 1` (`> 0`).
    pub search_full: f32,
    /// A waypoint whose cell has a spot of at least this weight is skipped
    /// by [`MemoryTable::propose_search`]. `0..=1`.
    pub search_skip: f32,
    /// Cap of `last_seen_age`, and its value when there is no last-known
    /// position (`>= 1`).
    pub max_age: u32,
    /// Reserved; must be 0.
    pub reserved: [u32; 10],
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            vision_range: 20.0,
            vision_near: 1.5,
            // cos 40deg and cos 80deg.
            vision_cos_fov: 0.766_044_4,
            vision_cos_peripheral: 0.173_648_18,
            peripheral_weight: 0.5,
            light_floor: 0.15,
            seen_threshold: 0.35,
            hearing_weight: 0.6,
            hearing_threshold: 0.1,
            suspicion_rise: 0.25,
            suspicion_decay: 0.95,
            familiarity_rise: 0.02,
            familiarity_decay: 0.999,
            threat_sight: 0.1,
            threat_damage: 1.0,
            threat_decay: 0.98,
            search_cell: 2.0,
            search_decay: 0.99,
            search_radius: 8.0,
            search_full: 4.0,
            search_skip: 0.5,
            max_age: 600,
            reserved: [0; 10],
        }
    }
}

impl MemoryConfig {
    /// Check every field's range (see the field docs).
    pub fn validate(&self) -> Result<()> {
        let bad = |m: &'static str| Err(CoreError::InvalidInput(m));
        let fl = [
            self.vision_range,
            self.vision_near,
            self.vision_cos_fov,
            self.vision_cos_peripheral,
            self.peripheral_weight,
            self.light_floor,
            self.seen_threshold,
            self.hearing_weight,
            self.hearing_threshold,
            self.suspicion_rise,
            self.suspicion_decay,
            self.familiarity_rise,
            self.familiarity_decay,
            self.threat_sight,
            self.threat_damage,
            self.threat_decay,
            self.search_cell,
            self.search_decay,
            self.search_radius,
            self.search_full,
            self.search_skip,
        ];
        if fl.iter().any(|v| !v.is_finite()) {
            return bad("memory config: every value must be finite");
        }
        if fl.iter().any(|&v| v < -1.0) || self.reserved != [0; 10] {
            return bad("memory config: a value is out of range or a reserved word is set");
        }
        let unit = |v: f32| (0.0..=1.0).contains(&v);
        if !(self.vision_range > 0.0 && self.search_cell > 0.0 && self.search_full > 0.0) {
            return bad("memory config: vision_range, search_cell and search_full must be > 0");
        }
        if !(self.vision_near >= 0.0
            && self.hearing_weight >= 0.0
            && self.suspicion_rise >= 0.0
            && self.familiarity_rise >= 0.0
            && self.threat_sight >= 0.0
            && self.threat_damage >= 0.0
            && self.search_radius >= 0.0)
        {
            return bad("memory config: distances, weights and rises must be >= 0");
        }
        if !(self.vision_cos_fov <= 1.0
            && self.vision_cos_peripheral >= -1.0
            && self.vision_cos_peripheral <= self.vision_cos_fov)
        {
            return bad("memory config: need -1 <= vision_cos_peripheral <= vision_cos_fov <= 1");
        }
        if ![
            self.peripheral_weight,
            self.light_floor,
            self.seen_threshold,
            self.hearing_threshold,
            self.suspicion_decay,
            self.familiarity_decay,
            self.threat_decay,
            self.search_decay,
            self.search_skip,
        ]
        .into_iter()
        .all(unit)
        {
            return bad("memory config: weights, thresholds and decays must be in 0..=1");
        }
        if self.max_age == 0 {
            return bad("memory config: max_age must be >= 1");
        }
        Ok(())
    }
}

/// The per-pulse decay factor that halves a value in about `pulses` pulses:
/// `e^(-ln 2 / pulses)`, computed with [`crate::dmath::exp`], so the same
/// bits on every machine (`0` for `pulses == 0`). Compute it once, at load,
/// and store it in a [`MemoryConfig`]; any factor in `0..=1` is valid there.
pub fn half_life_decay(pulses: u32) -> f32 {
    if pulses == 0 {
        return 0.0;
    }
    crate::dmath::exp(-std::f32::consts::LN_2 / pulses as f32)
}

/// One character an NPC may perceive this pulse.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PerceiveTarget {
    /// The game's id of the character ([`NO_ID`] = empty slot). The same id
    /// as in the candidates' `target_ids`, for target features.
    pub target_id: u32,
    /// 1 if the character counts for suspicion and the last-known position
    /// (the player, an intruder); 0 for a friend or a bystander, who only
    /// gains familiarity.
    pub hostile: u32,
    /// 1 if the game's line-of-sight test from the NPC's eyes to the
    /// character was blocked: not seen at all.
    pub occluded: u32,
    /// The character's position.
    pub pos: [f32; 3],
    /// Light on the character, 0 (dark) to 1 (lit).
    pub light: f32,
    /// How hidden the character is by cover or crouching, 0 (in the open) to
    /// 1 (fully hidden).
    pub cover: f32,
    /// Reserved; must be 0.
    pub reserved: [u32; 2],
}

impl Default for PerceiveTarget {
    fn default() -> Self {
        Self {
            target_id: NO_ID,
            hostile: 0,
            occluded: 0,
            pos: [0.0; 3],
            light: 1.0,
            cover: 0.0,
            reserved: [0; 2],
        }
    }
}

/// What one NPC perceives this pulse: the raw world facts the game knows.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PerceiveInput {
    /// The NPC's memory row (`0..rows`), at most once per call.
    pub row: u32,
    /// [`PERCEIVE_SEARCHING`] or 0; other bits must be 0.
    pub flags: u32,
    /// The NPC's eye position.
    pub pos: [f32; 3],
    /// The way the NPC looks (any length; zero = looks nowhere, sees only
    /// within `vision_near`).
    pub facing: [f32; 3],
    /// How well the NPC hears, 0 (deaf, or behind a closed door) to 1.
    pub hearing: f32,
    /// Damage taken this pulse, 0 to 1 (the game scales it).
    pub damage: f32,
    /// The character that dealt it ([`NO_ID`] if unknown). If it is one of
    /// `targets`, its position becomes the last-known position (without a
    /// sighting) and it gains threat.
    pub damage_from: u32,
    /// Used entries of `targets` (`0..=MAX_PERCEIVE_TARGETS`).
    pub target_count: u32,
    /// The characters the NPC may perceive.
    pub targets: [PerceiveTarget; MAX_PERCEIVE_TARGETS],
    /// Reserved; must be 0.
    pub reserved: [u32; 4],
}

impl Default for PerceiveInput {
    fn default() -> Self {
        Self {
            row: 0,
            flags: 0,
            pos: [0.0; 3],
            facing: [0.0; 3],
            hearing: 1.0,
            damage: 0.0,
            damage_from: NO_ID,
            target_count: 0,
            targets: [PerceiveTarget::default(); MAX_PERCEIVE_TARGETS],
            reserved: [0; 4],
        }
    }
}

/// A noise made this pulse; every NPC in the call may hear it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct NoiseEvent {
    /// Where it was made.
    pub pos: [f32; 3],
    /// How loud at the source, 0 to 1.
    pub loudness: f32,
    /// Distance at which it fades to nothing (`> 0`; 0 = heard by no one).
    pub radius: f32,
    /// Who made it ([`NO_ID`] if no one in particular).
    pub source_id: u32,
    /// Reserved; must be 0.
    pub reserved: [u32; 2],
}

/// One remembered stimulus ([`MemoryTable::stimulus`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Stimulus {
    /// [`STIMULUS_SIGHT`], [`STIMULUS_SOUND`] or [`STIMULUS_DAMAGE`].
    pub kind: u32,
    /// The character (or noise source) behind it, or [`NO_ID`].
    pub source_id: u32,
    /// Where it came from (the target, the noise, or the attacker; the NPC
    /// itself for damage from an unknown attacker).
    pub pos: [f32; 3],
    /// How strong, 0 to 1.
    pub strength: f32,
    /// Pulses since (0 = this pulse).
    pub age_pulses: u32,
    /// Written as 0.
    pub reserved: [u32; 1],
}

/// One searched spot: a grid cell (`floor(pos / search_cell)` per axis)
/// and how recently it was searched (1 = this pulse, decaying).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SearchedSpot {
    /// The cell.
    pub cell: [i32; 3],
    /// 1 when searched, times `search_decay` per pulse since.
    pub weight: f32,
}

/// What a row knows of one character.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct KnownTarget {
    /// The character's id.
    pub target_id: u32,
    /// 0 (stranger) to 1 (old friend): rises while seen, slowly decays.
    pub familiarity: f32,
    /// 0 to 1: rises while a hostile character is seen and when it deals
    /// damage, decays.
    pub threat: f32,
    /// Pulses since the row last perceived it.
    pub age_pulses: u32,
}

impl Default for KnownTarget {
    fn default() -> Self {
        Self {
            target_id: NO_ID,
            familiarity: 0.0,
            threat: 0.0,
            age_pulses: 0,
        }
    }
}

/// A candidate search waypoint for [`MemoryTable::propose_search`] (a
/// navmesh point or cover spot the game knows).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SearchWaypoint {
    /// The game's waypoint id ([`NO_ID`] = skip).
    pub id: u32,
    /// Its position.
    pub pos: [f32; 3],
    /// Reserved; must be 0.
    pub reserved: [u32; 4],
}

/// A summary of one row ([`MemoryTable::view`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MemoryView {
    /// The outputs of the row's last perceive, by `OUT_*` index.
    pub outputs: [f32; PERCEPTION_OUTPUTS],
    /// The last-known position (zeros when there is none).
    pub last_known: [f32; 3],
    /// 1 if there is a last-known position.
    pub has_last_known: u32,
    /// The character it belongs to ([`NO_ID`] if none or a noise without a
    /// source).
    pub last_target_id: u32,
    /// The kind of stimulus that set it (`STIMULUS_*`; 0 = none).
    pub last_kind: u32,
    /// Perceive calls this row has had since creation or reset.
    pub pulses: u32,
    /// Stimuli held (`0..=MAX_STIMULI`).
    pub stimulus_count: u32,
    /// Searched spots held (`0..=MAX_SEARCHED`).
    pub searched_count: u32,
    /// Characters known (`0..=MAX_KNOWN_TARGETS`).
    pub known_count: u32,
    /// Written as 0.
    pub reserved: [u32; 4],
}

/// Which raw column (and target feature slot) each output feeds, resolved
/// once ([`PerceptionBinding::from_adapter`]). Plain data: a game may also
/// fill it by hand.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PerceptionBinding {
    /// Per output (`OUT_*`): the raw column it is written to, or [`NO_ID`].
    pub columns: [u32; PERCEPTION_OUTPUTS],
    /// The target feature (`0..MAX_TARGET_FEATURES`) that gets familiarity,
    /// or [`NO_ID`].
    pub familiarity_slot: u32,
    /// The target feature that gets threat, or [`NO_ID`].
    pub threat_slot: u32,
    /// Reserved; must be 0.
    pub reserved: [u32; 4],
}

impl Default for PerceptionBinding {
    fn default() -> Self {
        Self {
            columns: [NO_ID; PERCEPTION_OUTPUTS],
            familiarity_slot: NO_ID,
            threat_slot: NO_ID,
            reserved: [0; 4],
        }
    }
}

impl PerceptionBinding {
    /// Outputs fed through `adapter`: each field named `perceive.<output>`
    /// gets that output, in the raw row the adapter reads; target features
    /// named `familiarity` and `threat` in `brain` get those.
    pub fn from_adapter(brain: &Brain, adapter: &ObservationAdapter) -> Self {
        let mut b = Self::for_targets(brain);
        for (o, name) in OUTPUT_NAMES.iter().enumerate() {
            let field = format!("{FIELD_PREFIX}{name}");
            b.columns[o] = adapter.field_id(&field).unwrap_or(NO_ID);
        }
        b
    }

    /// Outputs written straight into feature rows (a think call without an
    /// adapter): each output goes to the brain feature of the same name
    /// (`suspicion`, `seen_player`, ...), plus the target features.
    pub fn from_features(brain: &Brain) -> Self {
        let mut b = Self::for_targets(brain);
        for (o, name) in OUTPUT_NAMES.iter().enumerate() {
            b.columns[o] = brain.feature_id(name).unwrap_or(NO_ID);
        }
        b
    }

    fn for_targets(brain: &Brain) -> Self {
        Self {
            familiarity_slot: brain
                .target_feature_id(FAMILIARITY_FEATURE)
                .unwrap_or(NO_ID),
            threat_slot: brain.target_feature_id(THREAT_FEATURE).unwrap_or(NO_ID),
            ..Self::default()
        }
    }

    /// Outputs bound to a column.
    pub fn bound(&self) -> usize {
        self.columns.iter().filter(|&&c| c != NO_ID).count()
    }

    fn check(&self) -> Result<()> {
        let slot_ok = |s: u32| s == NO_ID || (s as usize) < MAX_TARGET_FEATURES;
        if self.reserved != [0; 4] || !slot_ok(self.familiarity_slot) || !slot_ok(self.threat_slot)
        {
            return Err(CoreError::InvalidInput(
                "perception binding: bad target slot or reserved word set",
            ));
        }
        Ok(())
    }
}

/// One row's whole memory: plain words (`#[repr(C)]`, every field 4 bytes),
/// so a replay can store it. Zeroed = a fresh NPC.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MemoryRow {
    pulses: u32,
    suspicion: f32,
    has_last_known: u32,
    last_target_id: u32,
    last_kind: u32,
    last_known: [f32; 3],
    last_age: u32,
    pos: [f32; 3],
    outputs: [f32; PERCEPTION_OUTPUTS],
    stim_next: u32,
    stim_len: u32,
    stimuli: [Stimulus; MAX_STIMULI],
    searched_len: u32,
    searched: [SearchedSpot; MAX_SEARCHED],
    known_len: u32,
    known: [KnownTarget; MAX_KNOWN_TARGETS],
}

/// Words of one [`MemoryRow`].
pub(crate) const ROW_WORDS: usize = std::mem::size_of::<MemoryRow>() / 4;
/// Words of one [`PerceiveInput`].
pub(crate) const INPUT_WORDS: usize = std::mem::size_of::<PerceiveInput>() / 4;
/// Words of one [`NoiseEvent`].
pub(crate) const NOISE_WORDS: usize = std::mem::size_of::<NoiseEvent>() / 4;
/// Words of a [`MemoryConfig`].
pub(crate) const CONFIG_WORDS: usize = std::mem::size_of::<MemoryConfig>() / 4;
/// Words of a [`PerceptionBinding`].
pub(crate) const BINDING_WORDS: usize = std::mem::size_of::<PerceptionBinding>() / 4;

const _: () = assert!(
    std::mem::size_of::<MemoryRow>().is_multiple_of(4)
        && std::mem::size_of::<PerceiveInput>() == 224
        && std::mem::size_of::<PerceiveTarget>() == 40
        && std::mem::size_of::<NoiseEvent>() == 32
        && std::mem::size_of::<MemoryConfig>() == 128
        && std::mem::size_of::<PerceptionBinding>() == 64
        && std::mem::size_of::<Stimulus>() == 32
        && std::mem::size_of::<SearchWaypoint>() == 32
        && std::mem::size_of::<MemoryView>() == 96
        && std::mem::align_of::<MemoryRow>() == 4
);

/// Words of a plain `#[repr(C)]` value whose fields are all 4-byte `u32`,
/// `i32` or `f32` (or arrays of them), with no padding.
pub(crate) fn words_of<T: bytemuck::Pod>(v: &T) -> &[u32] {
    bytemuck::cast_slice(std::slice::from_ref(v))
}

/// Rebuild a plain value from its words (`w.len() >= size / 4`).
pub(crate) fn from_words<T: bytemuck::Pod>(w: &[u32]) -> T {
    let mut v = T::zeroed();
    let n = std::mem::size_of::<T>() / 4;
    bytemuck::cast_slice_mut::<_, u32>(std::slice::from_mut(&mut v)).copy_from_slice(&w[..n]);
    v
}

/// Per-NPC perception memory for `rows` NPCs, allocated once.
#[derive(Clone, Debug)]
pub struct MemoryTable {
    cfg: MemoryConfig,
    rows: Vec<MemoryRow>,
    /// Per row: the call generation that last perceived it (duplicate
    /// check without allocating).
    stamp: Vec<u32>,
    generation: u32,
}

/// `x` clamped to `0..=1`; NaN gives 0.
#[inline]
fn unit(x: f32) -> f32 {
    if x > 0.0 {
        if x < 1.0 {
            x
        } else {
            1.0
        }
    } else {
        0.0
    }
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Multiply a decaying value; below [`FORGET`] it becomes exactly 0.
#[inline]
fn decay(v: f32, k: f32) -> f32 {
    let d = v * k;
    if d < FORGET {
        0.0
    } else {
        d
    }
}

/// How clearly an NPC at `npc_pos` looking along `facing` sees `target`
/// this pulse, 0 to 1: 0 for an empty slot, an occluded target or one out
/// of `vision_range`; otherwise
/// `(1 - dist / vision_range) * angle * light * (1 - cover)`, where `angle` is 1 inside the full-sight cone (or
/// within `vision_near`), falls linearly from `peripheral_weight` to 0
/// across the peripheral band, and is 0 outside it, and `light` is
/// `light_floor + (1 - light_floor) * target.light`. Exact IEEE operations
/// only: the same bits on every machine. Non-finite inputs see nothing.
pub fn vision(cfg: &MemoryConfig, npc_pos: [f32; 3], facing: [f32; 3], t: &PerceiveTarget) -> f32 {
    if t.target_id == NO_ID || t.occluded != 0 || !(cfg.vision_range > 0.0) {
        return 0.0;
    }
    let d = sub3(t.pos, npc_pos);
    let d2 = dot3(d, d);
    let r = cfg.vision_range;
    if !(d2 <= r * r) {
        return 0.0;
    }
    let dist = d2.sqrt();
    let range_f = 1.0 - dist / r;
    let angle_f = if dist <= cfg.vision_near {
        1.0
    } else {
        let f2 = dot3(facing, facing);
        if !(f2 > 0.0) {
            0.0
        } else {
            let c = dot3(facing, d) / (f2.sqrt() * dist);
            if c >= cfg.vision_cos_fov {
                1.0
            } else if c > cfg.vision_cos_peripheral {
                // `vision_cos_fov > c > vision_cos_peripheral`: a non-zero band.
                cfg.peripheral_weight * (c - cfg.vision_cos_peripheral)
                    / (cfg.vision_cos_fov - cfg.vision_cos_peripheral)
            } else {
                0.0
            }
        }
    };
    let light_f = cfg.light_floor + (1.0 - cfg.light_floor) * unit(t.light);
    let cover_f = 1.0 - unit(t.cover);
    unit(range_f * angle_f * light_f * cover_f)
}

/// How loud `noise` is to a listener at `pos` with hearing `hearing` (0 to
/// 1), 0 to 1: `loudness * hearing * (1 - d^2 / radius^2)` inside
/// `radius`, else 0 (squared distance: no square root, a soft edge). Exact
/// IEEE operations only.
pub fn hearing(pos: [f32; 3], hearing: f32, noise: &NoiseEvent) -> f32 {
    let r = noise.radius;
    if !(r > 0.0) {
        return 0.0;
    }
    let d = sub3(noise.pos, pos);
    let d2 = dot3(d, d);
    let r2 = r * r;
    if !(d2 < r2) {
        return 0.0;
    }
    unit(unit(noise.loudness) * unit(hearing) * (1.0 - d2 / r2))
}

/// The grid cell of `pos` (`floor(pos / cell)` per axis, saturating; NaN
/// gives 0).
fn cell_of(pos: [f32; 3], cell: f32) -> [i32; 3] {
    [
        (pos[0] / cell).floor() as i32,
        (pos[1] / cell).floor() as i32,
        (pos[2] / cell).floor() as i32,
    ]
}

fn cell_centre(c: [i32; 3], cell: f32) -> [f32; 3] {
    [
        (c[0] as f32 + 0.5) * cell,
        (c[1] as f32 + 0.5) * cell,
        (c[2] as f32 + 0.5) * cell,
    ]
}

fn finite3(v: [f32; 3]) -> bool {
    v.iter().all(|x| x.is_finite())
}

impl MemoryRow {
    fn push_stimulus(&mut self, kind: u32, source_id: u32, pos: [f32; 3], strength: f32) {
        let i = self.stim_next as usize % MAX_STIMULI;
        self.stimuli[i] = Stimulus {
            kind,
            source_id,
            pos,
            strength,
            age_pulses: 0,
            reserved: [0; 1],
        };
        self.stim_next = ((i + 1) % MAX_STIMULI) as u32;
        self.stim_len = (self.stim_len + 1).min(MAX_STIMULI as u32);
    }

    fn set_last_known(&mut self, pos: [f32; 3], id: u32, kind: u32) {
        self.has_last_known = 1;
        self.last_known = pos;
        self.last_target_id = id;
        self.last_kind = kind;
        self.last_age = 0;
    }

    /// The known-target slot for `id`, inserted (replacing the weakest:
    /// lowest familiarity + threat, ties to the lower slot) if new.
    fn known_slot(&mut self, id: u32) -> usize {
        let n = self.known_len as usize;
        if let Some(i) = self.known[..n].iter().position(|k| k.target_id == id) {
            return i;
        }
        let i = if n < MAX_KNOWN_TARGETS {
            self.known_len += 1;
            n
        } else {
            let mut w = 0;
            for j in 1..MAX_KNOWN_TARGETS {
                let a = self.known[j].familiarity + self.known[j].threat;
                let b = self.known[w].familiarity + self.known[w].threat;
                if a < b {
                    w = j;
                }
            }
            w
        };
        self.known[i] = KnownTarget {
            target_id: id,
            ..KnownTarget::default()
        };
        i
    }

    fn known(&self, id: u32) -> Option<&KnownTarget> {
        self.known[..self.known_len as usize]
            .iter()
            .find(|k| k.target_id == id)
    }

    /// Mark `cell` searched (weight 1), replacing the weakest spot (ties to
    /// the lower slot) when full.
    fn mark(&mut self, cell: [i32; 3]) {
        let n = self.searched_len as usize;
        if let Some(s) = self.searched[..n].iter_mut().find(|s| s.cell == cell) {
            s.weight = 1.0;
            return;
        }
        let i = if n < MAX_SEARCHED {
            self.searched_len += 1;
            n
        } else {
            let mut w = 0;
            for j in 1..MAX_SEARCHED {
                if self.searched[j].weight < self.searched[w].weight {
                    w = j;
                }
            }
            w
        };
        self.searched[i] = SearchedSpot { cell, weight: 1.0 };
    }

    fn spot_weight(&self, cell: [i32; 3]) -> f32 {
        self.searched[..self.searched_len as usize]
            .iter()
            .find(|s| s.cell == cell)
            .map_or(0.0, |s| s.weight)
    }

    /// Where a search centres: the last-known position, else the NPC.
    fn centre(&self) -> [f32; 3] {
        if self.has_last_known != 0 {
            self.last_known
        } else {
            self.pos
        }
    }

    /// Recompute the outputs that depend on the stored state.
    fn refresh_outputs(&mut self, cfg: &MemoryConfig, seen: f32, heard: f32, hurt: f32) {
        let c = self.centre();
        let mut o = self.outputs;
        o[OUT_SUSPICION] = self.suspicion;
        o[OUT_SEEN] = seen;
        o[OUT_SEEN_PLAYER] = if seen >= cfg.seen_threshold && seen > 0.0 {
            1.0
        } else {
            0.0
        };
        let has = self.has_last_known != 0;
        o[OUT_LAST_SEEN_AGE] = if has {
            self.last_age.min(cfg.max_age) as f32
        } else {
            cfg.max_age as f32
        };
        o[OUT_LAST_SEEN_DIST] = if has {
            let d = sub3(self.last_known, self.pos);
            dot3(d, d).sqrt()
        } else {
            cfg.vision_range
        };
        o[OUT_HEARD_NOISE] = heard;
        o[OUT_HURT] = hurt;
        let r2 = cfg.search_radius * cfg.search_radius;
        let mut sum = 0.0f32;
        for s in &self.searched[..self.searched_len as usize] {
            let d = sub3(cell_centre(s.cell, cfg.search_cell), c);
            if dot3(d, d) <= r2 {
                sum += s.weight;
            }
        }
        o[OUT_SEARCHED_NEARBY] = unit(sum / cfg.search_full);
        o[OUT_HAS_LAST_KNOWN] = if has { 1.0 } else { 0.0 };
        let mut mt = 0.0f32;
        for k in &self.known[..self.known_len as usize] {
            if k.threat > mt {
                mt = k.threat;
            }
        }
        o[OUT_MAX_THREAT] = mt;
        self.outputs = o;
    }

    /// One pulse of this row (inputs already checked).
    fn step(&mut self, cfg: &MemoryConfig, inp: &PerceiveInput, noises: &[NoiseEvent]) {
        self.pulses = self.pulses.wrapping_add(1);
        // Decay and age everything first.
        self.suspicion = decay(self.suspicion, cfg.suspicion_decay);
        if self.has_last_known != 0 {
            self.last_age = self.last_age.saturating_add(1);
        }
        for s in &mut self.stimuli[..self.stim_len as usize] {
            s.age_pulses = s.age_pulses.saturating_add(1);
        }
        let n = self.searched_len as usize;
        let mut k = 0;
        for i in 0..n {
            let mut s = self.searched[i];
            s.weight *= cfg.search_decay;
            if s.weight >= SPOT_FORGET {
                self.searched[k] = s;
                k += 1;
            }
        }
        self.searched[k..n].fill(SearchedSpot::default());
        self.searched_len = k as u32;
        let n = self.known_len as usize;
        let mut k = 0;
        for i in 0..n {
            let mut t = self.known[i];
            t.familiarity = decay(t.familiarity, cfg.familiarity_decay);
            t.threat = decay(t.threat, cfg.threat_decay);
            t.age_pulses = t.age_pulses.saturating_add(1);
            if t.familiarity > 0.0 || t.threat > 0.0 {
                self.known[k] = t;
                k += 1;
            }
        }
        self.known[k..n].fill(KnownTarget::default());
        self.known_len = k as u32;
        self.pos = inp.pos;

        // Sight: every target, the best-seen hostile one counts.
        let mut seen = 0.0f32;
        let mut best = usize::MAX;
        for (i, t) in inp.targets[..inp.target_count as usize].iter().enumerate() {
            if t.target_id == NO_ID {
                continue;
            }
            let v = vision(cfg, inp.pos, inp.facing, t);
            if v > 0.0 {
                let s = self.known_slot(t.target_id);
                let kt = &mut self.known[s];
                kt.age_pulses = 0;
                kt.familiarity = unit(kt.familiarity + cfg.familiarity_rise * v);
                if t.hostile != 0 {
                    kt.threat = unit(kt.threat + cfg.threat_sight * v);
                }
            }
            if t.hostile != 0 && v > seen {
                seen = v;
                best = i;
            }
        }
        let mut locked = false;
        if best != usize::MAX {
            let t = &inp.targets[best];
            self.push_stimulus(STIMULUS_SIGHT, t.target_id, t.pos, seen);
            if seen >= cfg.seen_threshold {
                self.set_last_known(t.pos, t.target_id, STIMULUS_SIGHT);
                locked = true;
            }
        }

        // Hearing: the loudest noise (ties to the earlier one).
        let mut heard = 0.0f32;
        let mut loudest = usize::MAX;
        for (i, ev) in noises.iter().enumerate() {
            let h = hearing(inp.pos, inp.hearing, ev);
            if h > heard {
                heard = h;
                loudest = i;
            }
        }
        if loudest != usize::MAX && heard >= cfg.hearing_threshold {
            let ev = &noises[loudest];
            self.push_stimulus(STIMULUS_SOUND, ev.source_id, ev.pos, heard);
            if !locked {
                self.set_last_known(ev.pos, ev.source_id, STIMULUS_SOUND);
            }
        }

        // Damage.
        let hurt = unit(inp.damage);
        if hurt > 0.0 {
            let from = inp.targets[..inp.target_count as usize]
                .iter()
                .find(|t| t.target_id != NO_ID && t.target_id == inp.damage_from);
            let at = from.map_or(inp.pos, |t| t.pos);
            self.push_stimulus(STIMULUS_DAMAGE, inp.damage_from, at, hurt);
            if inp.damage_from != NO_ID {
                let s = self.known_slot(inp.damage_from);
                let kt = &mut self.known[s];
                kt.threat = unit(kt.threat + cfg.threat_damage * hurt);
            }
            if let (false, Some(t)) = (locked, from) {
                self.set_last_known(t.pos, t.target_id, STIMULUS_DAMAGE);
            }
        }

        // Suspicion rises with the strongest stimulus.
        let mut stim = seen;
        let hw = heard * cfg.hearing_weight;
        if hw > stim {
            stim = hw;
        }
        if hurt > stim {
            stim = hurt;
        }
        self.suspicion = unit(self.suspicion + cfg.suspicion_rise * stim);

        if inp.flags & PERCEIVE_SEARCHING != 0 {
            self.mark(cell_of(inp.pos, cfg.search_cell));
        }
        self.refresh_outputs(cfg, seen, heard, hurt);
    }
}

impl MemoryTable {
    /// A table for `rows` NPCs (`1..=` [`MAX_POPULATION`]; more is
    /// `CapacityExceeded` before anything is allocated), every row fresh. The
    /// only allocation the table makes.
    pub fn new(cfg: &MemoryConfig, rows: u32) -> Result<Self> {
        cfg.validate()?;
        if rows == 0 {
            return Err(CoreError::InvalidShape("memory table of 0 rows"));
        }
        if rows > MAX_POPULATION {
            return Err(CoreError::CapacityExceeded(
                "memory table rows above MAX_POPULATION (1048576)",
            ));
        }
        let n = rows as usize;
        let mut v = Vec::new();
        v.try_reserve_exact(n)
            .map_err(|_| CoreError::CapacityExceeded("not enough memory for the memory table"))?;
        let mut st = Vec::new();
        st.try_reserve_exact(n)
            .map_err(|_| CoreError::CapacityExceeded("not enough memory for the memory table"))?;
        let mut t = Self {
            cfg: *cfg,
            rows: v,
            stamp: st,
            generation: 0,
        };
        for _ in 0..n {
            let mut r = MemoryRow::default();
            r.reset(cfg);
            t.rows.push(r);
            t.stamp.push(0);
        }
        Ok(t)
    }

    /// Row `i`'s state as [`ROW_WORDS`] words (a snapshot).
    pub(crate) fn row_state(&self, i: usize) -> &[u32] {
        words_of(&self.rows[i])
    }

    /// Set row `i` from words [`check_row_words`] accepted (a restore).
    pub(crate) fn set_row_state(&mut self, i: usize, r: MemoryRow) {
        self.rows[i] = r;
    }

    /// The table's tuning.
    pub fn config(&self) -> &MemoryConfig {
        &self.cfg
    }

    /// Rows (NPCs) the table holds.
    pub fn rows(&self) -> u32 {
        self.rows.len() as u32
    }

    fn row_ref(&self, row: u32) -> Result<&MemoryRow> {
        self.rows
            .get(row as usize)
            .ok_or(CoreError::InvalidId("memory row out of range"))
    }

    /// Forget everything about `row` (an NPC that respawned or was
    /// replaced).
    pub fn reset_row(&mut self, row: u32) -> Result<()> {
        let cfg = self.cfg;
        self.rows
            .get_mut(row as usize)
            .ok_or(CoreError::InvalidId("memory row out of range"))?
            .reset(&cfg);
        Ok(())
    }

    /// Check a perceive call's inputs without changing anything: every row
    /// in range and named once, counts in range, every float finite, and
    /// reserved words 0. [`Self::perceive`] runs this first.
    pub fn check_inputs(&mut self, inputs: &[PerceiveInput], noises: &[NoiseEvent]) -> Result<()> {
        let bad = |m: &'static str| Err(CoreError::InvalidInput(m));
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.stamp.fill(0);
            self.generation = 1;
        }
        for inp in inputs {
            let r = inp.row as usize;
            if r >= self.rows.len() {
                return Err(CoreError::InvalidId("perceive input row out of range"));
            }
            if self.stamp[r] == self.generation {
                return bad("perceive: a row is named twice in one call");
            }
            self.stamp[r] = self.generation;
            if inp.flags & !PERCEIVE_SEARCHING != 0 || inp.reserved != [0; 4] {
                return bad("perceive: unknown flag or reserved word set");
            }
            if inp.target_count as usize > MAX_PERCEIVE_TARGETS {
                return bad("perceive: target_count over EKT_PERCEIVE_MAX_TARGETS");
            }
            if !(finite3(inp.pos)
                && finite3(inp.facing)
                && inp.hearing.is_finite()
                && inp.damage.is_finite())
            {
                return bad("perceive: a position, facing, hearing or damage is not finite");
            }
            for t in &inp.targets[..inp.target_count as usize] {
                if t.reserved != [0; 2] {
                    return bad("perceive: a target's reserved word is set");
                }
                if !(finite3(t.pos) && t.light.is_finite() && t.cover.is_finite()) {
                    return bad("perceive: a target's position, light or cover is not finite");
                }
            }
        }
        for ev in noises {
            if ev.reserved != [0; 2] {
                return bad("perceive: a noise's reserved word is set");
            }
            if !(finite3(ev.pos) && ev.loudness.is_finite() && ev.radius.is_finite()) {
                return bad("perceive: a noise's position, loudness or radius is not finite");
            }
        }
        Ok(())
    }

    /// One pulse of perception for the rows in `inputs`: decay every meter
    /// and ring of those rows, then take in what each NPC sees (its
    /// targets), hears (every event in `noises`) and suffers (damage), and
    /// compute its outputs. Rows not named keep their state (they neither
    /// decay nor age: call it every pulse for every NPC that is awake). On
    /// error ([`Self::check_inputs`]) nothing changes. Allocates nothing.
    pub fn perceive(&mut self, inputs: &[PerceiveInput], noises: &[NoiseEvent]) -> Result<()> {
        self.check_inputs(inputs, noises)?;
        let cfg = self.cfg;
        for inp in inputs {
            self.rows[inp.row as usize].step(&cfg, inp, noises);
        }
        Ok(())
    }

    /// [`Self::perceive`], recorded: the call's inputs, each named row's
    /// memory before it, `binding` and `first_row` go into `log` first (a
    /// perception record, replay format 7), so a replay re-runs the
    /// perception bit for bit and checks what it wrote. `first_row`: the
    /// think call's row that `inputs[0]` feeds (`inputs[i]` feeds
    /// `first_row + i`; write the features with
    /// [`Self::write_features`] for those rows, in input order), or
    /// [`NO_ID`] when the outputs feed no recorded row. Record the think
    /// call after it as usual. On error nothing is recorded or changed.
    /// Allocates nothing.
    pub fn perceive_recorded(
        &mut self,
        log: &mut crate::ReplayLog,
        binding: &PerceptionBinding,
        first_row: u32,
        inputs: &[PerceiveInput],
        noises: &[NoiseEvent],
    ) -> Result<()> {
        binding.check()?;
        self.check_inputs(inputs, noises)?;
        log.record_perception(self, binding, first_row, inputs, noises)?;
        let cfg = self.cfg;
        for inp in inputs {
            self.rows[inp.row as usize].step(&cfg, inp, noises);
        }
        Ok(())
    }

    /// Mark the grid cell of `pos` searched for `row` (weight 1), as a
    /// [`PERCEIVE_SEARCHING`] pulse does for the NPC's own cell. For a game
    /// that knows the NPC looked into a spot (a locker, under a bed).
    pub fn mark_searched(&mut self, row: u32, pos: [f32; 3]) -> Result<()> {
        if !finite3(pos) {
            return Err(CoreError::InvalidInput(
                "mark_searched: position not finite",
            ));
        }
        let cfg = self.cfg;
        let r = self
            .rows
            .get_mut(row as usize)
            .ok_or(CoreError::InvalidId("memory row out of range"))?;
        r.mark(cell_of(pos, cfg.search_cell));
        let o = r.outputs;
        r.refresh_outputs(&cfg, o[OUT_SEEN], o[OUT_HEARD_NOISE], o[OUT_HURT]);
        Ok(())
    }

    /// The outputs of `row`'s last perceive, by `OUT_*` index.
    pub fn outputs(&self, row: u32) -> Result<&[f32; PERCEPTION_OUTPUTS]> {
        Ok(&self.row_ref(row)?.outputs)
    }

    /// A summary of `row`.
    pub fn view(&self, row: u32) -> Result<MemoryView> {
        let r = self.row_ref(row)?;
        Ok(MemoryView {
            outputs: r.outputs,
            last_known: r.last_known,
            has_last_known: r.has_last_known,
            last_target_id: r.last_target_id,
            last_kind: r.last_kind,
            pulses: r.pulses,
            stimulus_count: r.stim_len,
            searched_count: r.searched_len,
            known_count: r.known_len,
            reserved: [0; 4],
        })
    }

    /// `row`'s `index`-th most recent stimulus (0 = newest), or `None`.
    pub fn stimulus(&self, row: u32, index: u32) -> Result<Option<Stimulus>> {
        let r = self.row_ref(row)?;
        if index >= r.stim_len {
            return Ok(None);
        }
        let i = (r.stim_next as usize + MAX_STIMULI - 1 - index as usize) % MAX_STIMULI;
        Ok(Some(r.stimuli[i]))
    }

    /// What `row` knows of character `target_id`, or `None` for a stranger.
    pub fn known_target(&self, row: u32, target_id: u32) -> Result<Option<KnownTarget>> {
        Ok(self.row_ref(row)?.known(target_id).copied())
    }

    /// `row`'s searched spots, in slot order.
    pub fn searched(&self, row: u32) -> Result<&[SearchedSpot]> {
        let r = self.row_ref(row)?;
        Ok(&r.searched[..r.searched_len as usize])
    }

    /// Write each listed row's outputs into its raw row: `raw` holds
    /// `memory_rows.len()` rows of `row_stride` floats, row `i` written from
    /// memory row `memory_rows[i]`, each output to its bound column (unbound
    /// outputs leave the row alone). Allocates nothing.
    pub fn write_features(
        &self,
        binding: &PerceptionBinding,
        memory_rows: &[u32],
        raw: &mut [f32],
        row_stride: usize,
    ) -> Result<()> {
        binding.check()?;
        let need = memory_rows
            .len()
            .checked_mul(row_stride)
            .ok_or(CoreError::InvalidShape("raw rows overflow"))?;
        if raw.len() < need {
            return Err(CoreError::LengthMismatch {
                expected: need,
                got: raw.len(),
            });
        }
        if binding
            .columns
            .iter()
            .any(|&c| c != NO_ID && c as usize >= row_stride)
        {
            return Err(CoreError::InvalidInput(
                "perception binding: a column is past the row stride",
            ));
        }
        for &m in memory_rows {
            self.row_ref(m)?;
        }
        for (i, &m) in memory_rows.iter().enumerate() {
            let o = &self.rows[m as usize].outputs;
            let dst = &mut raw[i * row_stride..(i + 1) * row_stride];
            for (k, &c) in binding.columns.iter().enumerate() {
                if c != NO_ID {
                    dst[c as usize] = o[k];
                }
            }
        }
        Ok(())
    }

    /// Write familiarity and threat into each listed row's candidates: for
    /// every legal target slot (`target_mask`), the row's familiarity and
    /// threat of that `target_ids` character (0 for a stranger) go to the
    /// binding's target feature slots. `cands[i]` belongs to memory row
    /// `memory_rows[i]`. Allocates nothing.
    pub fn write_target_features(
        &self,
        binding: &PerceptionBinding,
        memory_rows: &[u32],
        cands: &mut [NpcCandidates],
    ) -> Result<()> {
        binding.check()?;
        if cands.len() < memory_rows.len() {
            return Err(CoreError::LengthMismatch {
                expected: memory_rows.len(),
                got: cands.len(),
            });
        }
        for &m in memory_rows {
            self.row_ref(m)?;
        }
        for (i, &m) in memory_rows.iter().enumerate() {
            let r = &self.rows[m as usize];
            let c = &mut cands[i];
            for t in 0..MAX_TARGETS {
                if c.target_mask & (1u32 << t) == 0 {
                    continue;
                }
                let k = r.known(c.target_ids[t]);
                let (fam, thr) = k.map_or((0.0, 0.0), |k| (k.familiarity, k.threat));
                if binding.familiarity_slot != NO_ID {
                    c.target_features
                        [t * MAX_TARGET_FEATURES + binding.familiarity_slot as usize] = fam;
                }
                if binding.threat_slot != NO_ID {
                    c.target_features[t * MAX_TARGET_FEATURES + binding.threat_slot as usize] = thr;
                }
            }
        }
        Ok(())
    }

    /// Search waypoints for `row`: of `waypoints`, those within
    /// `search_radius` of the last-known position (the NPC's own position
    /// when there is none) whose cell is not searched (spot weight below
    /// `search_skip`), nearest first (ties to the lower id, then the
    /// earlier entry). Writes up to `out.len()` (at most
    /// [`MAX_SEARCH_PROPOSALS`]) ids and returns how many. Allocates
    /// nothing.
    pub fn propose_search(
        &self,
        row: u32,
        waypoints: &[SearchWaypoint],
        out: &mut [u32],
    ) -> Result<usize> {
        let mut d2s = [0.0f32; MAX_SEARCH_PROPOSALS];
        let n = self.rank_search(row, waypoints, out, &mut d2s)?;
        Ok(n)
    }

    fn rank_search(
        &self,
        row: u32,
        waypoints: &[SearchWaypoint],
        out: &mut [u32],
        d2s: &mut [f32; MAX_SEARCH_PROPOSALS],
    ) -> Result<usize> {
        let r = self.row_ref(row)?;
        if waypoints.iter().any(|w| w.reserved != [0; 4]) {
            return Err(CoreError::InvalidInput(
                "search waypoint: reserved word set",
            ));
        }
        let cap = out.len().min(MAX_SEARCH_PROPOSALS);
        let cfg = &self.cfg;
        let c = r.centre();
        let r2 = cfg.search_radius * cfg.search_radius;
        let mut ids = [NO_ID; MAX_SEARCH_PROPOSALS];
        let mut n = 0usize;
        for w in waypoints {
            if w.id == NO_ID || !finite3(w.pos) {
                continue;
            }
            let d = sub3(w.pos, c);
            let d2 = dot3(d, d);
            if !(d2 <= r2) || r.spot_weight(cell_of(w.pos, cfg.search_cell)) >= cfg.search_skip {
                continue;
            }
            // Insert into the sorted top `cap` (strictly before an entry that
            // is farther, or as far with a higher id).
            let mut at = n;
            while at > 0 && (d2 < d2s[at - 1] || (d2 == d2s[at - 1] && w.id < ids[at - 1])) {
                at -= 1;
            }
            if at >= cap {
                continue;
            }
            let end = n.min(cap - 1);
            let mut j = end;
            while j > at {
                d2s[j] = d2s[j - 1];
                ids[j] = ids[j - 1];
                j -= 1;
            }
            d2s[at] = d2;
            ids[at] = w.id;
            if n < cap {
                n += 1;
            }
        }
        out[..n].copy_from_slice(&ids[..n]);
        Ok(n)
    }

    /// [`Self::propose_search`] straight into `cand`'s waypoint slots:
    /// `waypoint_ids` get the proposals, `waypoint_costs` their distance
    /// from the search centre, `waypoint_mask` one bit per proposal (the
    /// rest cleared). Returns how many.
    pub fn fill_search(
        &self,
        row: u32,
        waypoints: &[SearchWaypoint],
        cand: &mut NpcCandidates,
    ) -> Result<usize> {
        let mut ids = [NO_ID; MAX_SEARCH_PROPOSALS];
        let mut d2s = [0.0f32; MAX_SEARCH_PROPOSALS];
        let n = self.rank_search(row, waypoints, &mut ids, &mut d2s)?;
        cand.waypoint_ids = [NO_ID; MAX_WAYPOINTS];
        cand.waypoint_costs = [0.0; MAX_WAYPOINTS];
        cand.waypoint_ids[..n].copy_from_slice(&ids[..n]);
        for (c, d2) in cand.waypoint_costs.iter_mut().zip(&d2s[..n]) {
            *c = d2.sqrt();
        }
        cand.waypoint_mask = if n == 0 { 0 } else { (1u32 << n) - 1 };
        Ok(n)
    }

    /// `row`'s whole state as words (for replays and tests).
    pub(crate) fn row_words(&self, row: u32) -> Result<&[u32]> {
        Ok(words_of(self.row_ref(row)?))
    }

    /// Overwrite `row` with stored words ([`ROW_WORDS`] long). Words that
    /// do not form a valid row ([`check_row_words`]) are refused and change
    /// nothing.
    pub(crate) fn set_row_words(&mut self, row: u32, w: &[u32]) -> Result<()> {
        let stored = check_row_words(w)?;
        let r = self
            .rows
            .get_mut(row as usize)
            .ok_or(CoreError::InvalidId("memory row out of range"))?;
        *r = stored;
        Ok(())
    }

    /// EKIT-AIHASH v1 of every row's perception memory from `seed`, for a
    /// lockstep or rollback checksum next to [`crate::decisions_hash`] and
    /// [`crate::LifeTable::state_hash`] (pass the previous hash as `seed` to
    /// chain them): everything in the table that later perceive calls and
    /// decisions depend on. The lanes of [`crate::statehash`] are fed, row
    /// by row in index order, the row's 186 32-bit values packed two to a
    /// word (`a | b << 32`, floats by their bits, signed cells as two's
    /// complement), 93 words a row, and `rows` is the number of rows. A
    /// row's values, in order:
    ///
    /// ```text
    /// pulses, suspicion, has_last_known, last_target_id, last_kind,
    /// last_known x y z, last_age, pos x y z, the 10 outputs (OUT_* order),
    /// stimulus cursor, stimulus count,
    /// 8 stimuli: kind, source_id, pos x y z, strength, age_pulses, 0,
    /// searched count, 16 searched spots: cell x y z, weight,
    /// known count, 8 known targets: target_id, familiarity, threat, age_pulses
    /// ```
    ///
    /// Ring slots past their count hold their cleared value (0, and
    /// `NO_ID` for a known target's id), so equal memories hash equal. The
    /// duplicate-row check's scratch is not part of it. Allocates nothing.
    pub fn state_hash(&self, seed: u64) -> u64 {
        const _: () = assert!(
            ROW_WORDS == 186
                && MAX_STIMULI == 8
                && MAX_SEARCHED == 16
                && MAX_KNOWN_TARGETS == 8
                && PERCEPTION_OUTPUTS == 10,
            "EKIT-AIHASH v1 memory rows"
        );
        let mut h = crate::statehash::Lanes::new(seed);
        for r in &self.rows {
            for p in words_of(r).as_chunks::<2>().0 {
                h.word(u64::from(p[0]) | u64::from(p[1]) << 32);
            }
        }
        h.finish(self.rows.len() as u64)
    }

    /// FNV-1a over every row's state words, in row order: two tables with
    /// the same digest hold the same bits. [`Self::state_hash`] is the
    /// lockstep checksum (the same family as the decision and life
    /// hashes); this digest is kept for existing callers.
    pub fn digest(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for r in &self.rows {
            for &w in words_of(r) {
                for b in w.to_le_bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        h
    }
}

/// Decode one stored memory row ([`ROW_WORDS`] words), refusing words that
/// no perceive call can produce: a ring length over its capacity or a ring
/// cursor out of range. Every slice and index of a row relies on these, so
/// stored words (a replay file) pass through here before they are used.
pub(crate) fn check_row_words(w: &[u32]) -> Result<MemoryRow> {
    if w.len() < ROW_WORDS {
        return Err(CoreError::InvalidShape("memory row words cut short"));
    }
    let r: MemoryRow = from_words(w);
    r.validate()?;
    Ok(r)
}

impl MemoryRow {
    /// Ring lengths within capacity and the stimulus cursor in range.
    fn validate(&self) -> Result<()> {
        if self.stim_next as usize >= MAX_STIMULI
            || self.stim_len as usize > MAX_STIMULI
            || self.searched_len as usize > MAX_SEARCHED
            || self.known_len as usize > MAX_KNOWN_TARGETS
        {
            return Err(CoreError::InvalidInput(
                "memory row: a ring length or cursor is out of range",
            ));
        }
        Ok(())
    }

    fn reset(&mut self, cfg: &MemoryConfig) {
        *self = MemoryRow {
            last_target_id: NO_ID,
            known: [KnownTarget::default(); MAX_KNOWN_TARGETS],
            ..MemoryRow::default()
        };
        self.refresh_outputs(cfg, 0.0, 0.0, 0.0);
    }
}

/// The index of output `name` (`suspicion`, ...), or `None`.
pub fn output_id(name: &str) -> Option<usize> {
    OUTPUT_NAMES.iter().position(|&n| n == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(id: u32, pos: [f32; 3]) -> PerceiveTarget {
        PerceiveTarget {
            target_id: id,
            hostile: 1,
            pos,
            ..PerceiveTarget::default()
        }
    }

    #[test]
    fn vision_cone_range_light_and_cover() {
        let cfg = MemoryConfig::default();
        let eye = [0.0, 0.0, 0.0];
        let ahead = [1.0, 0.0, 0.0];
        // Straight ahead at 10 m of 20, lit, open: 0.5 exactly.
        assert_eq!(vision(&cfg, eye, ahead, &target(1, [10.0, 0.0, 0.0])), 0.5);
        // Behind: nothing, unless within vision_near.
        assert_eq!(vision(&cfg, eye, ahead, &target(1, [-5.0, 0.0, 0.0])), 0.0);
        assert!(vision(&cfg, eye, ahead, &target(1, [-1.0, 0.0, 0.0])) > 0.9);
        // Out of range, occluded, empty slot.
        assert_eq!(vision(&cfg, eye, ahead, &target(1, [20.5, 0.0, 0.0])), 0.0);
        let mut t = target(1, [5.0, 0.0, 0.0]);
        t.occluded = 1;
        assert_eq!(vision(&cfg, eye, ahead, &t), 0.0);
        assert_eq!(
            vision(&cfg, eye, ahead, &target(NO_ID, [5.0, 0.0, 0.0])),
            0.0
        );
        // Darkness and cover scale it down.
        let mut t = target(1, [10.0, 0.0, 0.0]);
        t.light = 0.0;
        assert_eq!(vision(&cfg, eye, ahead, &t), 0.5 * 0.15);
        t.light = 1.0;
        t.cover = 0.5;
        assert_eq!(vision(&cfg, eye, ahead, &t), 0.25);
        // Peripheral: at 60 degrees off (cos 0.5), between the cones.
        let p = vision(&cfg, eye, ahead, &target(1, [5.0, 8.660_254, 0.0]));
        assert!(p > 0.0 && p < 0.5 * 0.5, "{p}");
        // The facing need not be normalised.
        assert_eq!(
            vision(&cfg, eye, [7.0, 0.0, 0.0], &target(1, [10.0, 0.0, 0.0])),
            0.5
        );
        // No facing sees only near.
        assert_eq!(
            vision(&cfg, eye, [0.0; 3], &target(1, [10.0, 0.0, 0.0])),
            0.0
        );
    }

    #[test]
    fn hearing_falls_off_with_squared_distance() {
        let n = NoiseEvent {
            pos: [3.0, 4.0, 0.0],
            loudness: 1.0,
            radius: 10.0,
            ..NoiseEvent::default()
        };
        assert_eq!(hearing([0.0; 3], 1.0, &n), 0.75);
        assert_eq!(hearing([0.0; 3], 0.5, &n), 0.375);
        assert_eq!(hearing([13.0, 4.0, 0.0], 1.0, &n), 0.0);
        assert_eq!(
            hearing([0.0; 3], 1.0, &NoiseEvent { radius: 0.0, ..n }),
            0.0
        );
    }

    #[test]
    fn half_life_halves() {
        assert_eq!(half_life_decay(0), 0.0);
        let k = half_life_decay(10);
        let mut v = 1.0f32;
        for _ in 0..10 {
            v *= k;
        }
        assert!((v - 0.5).abs() < 1e-5, "{v}");
        assert_eq!(half_life_decay(10).to_bits(), 0x3f6e_db40);
    }

    #[test]
    fn config_validation() {
        assert!(MemoryConfig::default().validate().is_ok());
        let d = MemoryConfig::default();
        for c in [
            MemoryConfig {
                suspicion_decay: 1.5,
                ..d
            },
            MemoryConfig {
                vision_cos_peripheral: 0.9,
                ..d
            },
            MemoryConfig {
                vision_range: f32::NAN,
                ..d
            },
        ] {
            assert!(c.validate().is_err());
        }
        let mut c = MemoryConfig::default();
        c.reserved[3] = 1;
        assert!(c.validate().is_err());
    }

    #[test]
    fn stored_rows_with_out_of_range_rings_are_refused() {
        let mut m = MemoryTable::new(&MemoryConfig::default(), 2).unwrap();
        let good = m.row_words(0).unwrap().to_vec();
        assert!(m.set_row_words(1, &good).is_ok());
        let fresh = m.row_words(1).unwrap().to_vec();
        let mut bad = |f: fn(&mut MemoryRow)| {
            let mut r: MemoryRow = from_words(&good);
            f(&mut r);
            assert!(m.set_row_words(1, words_of(&r)).is_err());
            // Refused words change nothing.
            assert_eq!(m.row_words(1).unwrap(), &fresh[..]);
        };
        bad(|r| r.stim_len = 1000);
        bad(|r| r.stim_len = MAX_STIMULI as u32 + 1);
        bad(|r| r.stim_next = MAX_STIMULI as u32);
        bad(|r| r.stim_next = u32::MAX);
        bad(|r| r.searched_len = MAX_SEARCHED as u32 + 1);
        bad(|r| r.known_len = u32::MAX);
        // Full rings are valid.
        let mut r: MemoryRow = from_words(&good);
        r.stim_len = MAX_STIMULI as u32;
        r.stim_next = MAX_STIMULI as u32 - 1;
        r.searched_len = MAX_SEARCHED as u32;
        r.known_len = MAX_KNOWN_TARGETS as u32;
        assert!(m.set_row_words(1, words_of(&r)).is_ok());
    }

    /// The written-out EKIT-AIHASH v1 (statehash module docs) over the
    /// documented row values, independent of `Lanes`.
    fn spec_hash(m: &MemoryTable, seed: u64) -> u64 {
        const M: u64 = 0x9e37_79b9_7f4a_7c15;
        const K: [u64; 4] = [
            0x243f_6a88_85a3_08d3,
            0x1319_8a2e_0370_7344,
            0xa409_3822_299f_31d0,
            0x082e_fa98_ec4e_6c89,
        ];
        let mut lane = K.map(|k| seed ^ k);
        let mut j = 0usize;
        for row in 0..m.rows() {
            let u = m.row_words(row).unwrap();
            assert_eq!(u.len(), 186);
            for p in u.chunks(2) {
                let w = u64::from(p[0]) | u64::from(p[1]) << 32;
                lane[j % 4] = (lane[j % 4] ^ w).rotate_left(29).wrapping_mul(M);
                j += 1;
            }
        }
        let mut h = lane[0]
            ^ lane[1].rotate_left(16)
            ^ lane[2].rotate_left(32)
            ^ lane[3].rotate_left(48)
            ^ u64::from(m.rows());
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        h ^ (h >> 33)
    }

    #[test]
    fn the_memory_hash_is_the_documented_aihash_and_sees_every_word() {
        let mut m = MemoryTable::new(&MemoryConfig::default(), 3).unwrap();
        let inp = PerceiveInput {
            row: 1,
            pos: [1.0, 0.0, 0.0],
            facing: [1.0, 0.0, 0.0],
            target_count: 1,
            targets: [
                target(7, [4.0, 0.0, 0.0]),
                PerceiveTarget::default(),
                PerceiveTarget::default(),
                PerceiveTarget::default(),
            ],
            damage: 0.5,
            ..PerceiveInput::default()
        };
        m.perceive(&[inp], &[]).unwrap();
        for seed in [0, 1, 0xdead_beef] {
            assert_eq!(m.state_hash(seed), spec_hash(&m, seed));
        }
        let h = m.state_hash(5);
        assert_ne!(h, m.state_hash(6), "the seed counts");
        // The test vector in docs/lockstep.md (default config).
        let fresh = MemoryTable::new(&MemoryConfig::default(), 3).unwrap();
        let v = fresh.state_hash(0);
        assert_eq!(
            v, 0xb580_4fb9_a3c5_457b,
            "fresh 3-row memory, seed 0: {v:#018x}"
        );
        // Any one word of any row changes it.
        let base: Vec<u32> = m.row_words(2).unwrap().to_vec();
        for i in [0, 1, 21, 185] {
            let mut w = base.clone();
            w[i] ^= 1;
            if check_row_words(&w).is_err() {
                continue;
            }
            let mut t = m.clone();
            t.set_row_words(2, &w).unwrap();
            assert_ne!(t.state_hash(5), h, "word {i}");
        }
    }
}
