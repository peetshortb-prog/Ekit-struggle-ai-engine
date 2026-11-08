//! The AI director sample's level: a seeded squad of four survivors, the
//! director deciding pacing once per pulse, and the rhythm measured from
//! what it decided. Shared by the example (`main.rs`) and the tests
//! (`crates/ekit-core/tests/director.rs`), so both run the very same level.
//!
//! Everything the level does is integer arithmetic on a seeded generator,
//! so a seed is the same level on every machine; the floats the director
//! sees are exact conversions of those integers.

#![allow(dead_code)]

use ekit_core::{
    Brain, CpuThinker, Decision, ModeState, NpcCandidates, ObservationAdapter, ReplayLog, NO_ID,
};

/// The director's brain and adapter, beside this file.
pub const BRAIN: &str = include_str!("director.brain");
pub const ADAPTER: &str = include_str!("director.adapter");

/// Pulses a second, and the level's length: 10 minutes at 2 pulses/s.
pub const PULSES_PER_SECOND: u32 = 2;
pub const LEVEL_PULSES: u32 = 10 * 60 * PULSES_PER_SECOND;
/// Game fields per row, in the adapter's order.
pub const FIELDS: usize = 7;
/// The seed of the level the golden digest and the docs' table come from.
pub const GOLDEN_SEED: u64 = 0x00d1_2ec7;

const SURVIVORS: usize = 4;
const MAX_HP: i32 = 100;
const MAX_AMMO: i32 = 100;
/// Intensity is kept in hundredths of a percent, 0..=10_000.
const MAX_INTENSITY: i32 = 10_000;
/// A downed survivor is back up (rescued) after 30 s.
const DOWN_PULSES: u32 = 30 * PULSES_PER_SECOND;
/// Damage window (5 s) and downs window (60 s), in pulses.
const DAMAGE_WINDOW: usize = 5 * PULSES_PER_SECOND as usize;
const DOWNS_WINDOW: usize = 60 * PULSES_PER_SECOND as usize;
/// The level starts as if the last peak were 30 s ago.
const START_SINCE_PEAK: u32 = 30 * PULSES_PER_SECOND;

/// The director's verbs and modes, by name, looked up once.
#[derive(Clone, Copy, Debug)]
pub struct Names {
    pub hold: u32,
    pub build_up: u32,
    pub spawn_wave: u32,
    pub spawn_special: u32,
    pub peak: u32,
    pub relax: u32,
    pub reward: u32,
    pub mode_build_up: u32,
    pub mode_peak: u32,
    pub mode_relax: u32,
}

impl Names {
    pub fn of(b: &Brain) -> Self {
        let v = |n: &str| b.verb_id(n).unwrap_or_else(|| panic!("no verb {n}"));
        let m = |n: &str| b.mode_id(n).unwrap_or_else(|| panic!("no mode {n}"));
        Self {
            hold: v("hold"),
            build_up: v("build_up"),
            spawn_wave: v("spawn_wave"),
            spawn_special: v("spawn_special"),
            peak: v("peak"),
            relax: v("relax"),
            reward: v("reward"),
            mode_build_up: m("build_up"),
            mode_peak: m("peak"),
            mode_relax: m("relax"),
        }
    }

    pub fn is_spawn(&self, verb: u32) -> bool {
        verb == self.spawn_wave || verb == self.spawn_special || verb == self.peak
    }
}

pub fn brain() -> Brain {
    Brain::from_text(BRAIN).expect("director.brain")
}

pub fn adapter(b: &Brain) -> ObservationAdapter {
    ObservationAdapter::from_text(ADAPTER, b).expect("director.adapter")
}

/// One level: the squad, the infected, and the director's own clocks.
#[derive(Clone, Debug)]
pub struct Level {
    rng: u64,
    pulse: u32,
    hp: [i32; SURVIVORS],
    ammo: [i32; SURVIVORS],
    /// Pulses until a downed survivor is back up; 0 = up.
    down: [u32; SURVIVORS],
    commons: i32,
    specials: i32,
    intensity: i32,
    damage: [i32; DAMAGE_WINDOW],
    downs: [u8; DOWNS_WINDOW],
    since_peak: u32,
    /// Hundredths of a percent, 0..=10_000.
    progress: i32,
    // What the game keeps for the director's row.
    pub mode: ModeState,
    pub decision: Decision,
    last_verb: u32,
    prev_verb: u32,
    verb_age: u32,
}

impl Level {
    pub fn new(seed: u64) -> Self {
        let mut l = Self {
            rng: seed ^ 0x9e37_79b9_7f4a_7c15,
            pulse: 0,
            hp: [MAX_HP; SURVIVORS],
            ammo: [80; SURVIVORS],
            down: [0; SURVIVORS],
            commons: 0,
            specials: 0,
            intensity: 0,
            damage: [0; DAMAGE_WINDOW],
            downs: [0; DOWNS_WINDOW],
            since_peak: START_SINCE_PEAK,
            progress: 0,
            mode: ModeState::default(),
            decision: Decision::default(),
            last_verb: NO_ID,
            prev_verb: NO_ID,
            verb_age: 0,
        };
        l.next();
        l
    }

    /// SplitMix64.
    fn next(&mut self) -> u64 {
        self.rng = self.rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// 0..n.
    fn roll(&mut self, n: u32) -> u32 {
        (self.next() % u64::from(n)) as u32
    }

    fn up(&self, i: usize) -> bool {
        self.down[i] == 0
    }

    /// The game fields the adapter maps, in its order.
    pub fn observe(&self) -> [f32; FIELDS] {
        let damage: i32 = self.damage.iter().sum();
        let low_ammo = (0..SURVIVORS)
            .filter(|&i| self.up(i) && self.ammo[i] < 30)
            .count();
        let downs: u32 = self.downs.iter().map(|&d| u32::from(d)).sum();
        [
            self.intensity as f32 / 100.0,
            damage.min(400) as f32,
            (self.commons + self.specials).min(40) as f32,
            low_ammo as f32,
            downs.min(4) as f32,
            (self.since_peak.min(120 * PULSES_PER_SECOND) / PULSES_PER_SECOND) as f32,
            (self.progress / 100) as f32,
        ]
    }

    /// The director's candidates row: every verb allowed (the modes and the
    /// verb clock narrow it), and the mode and verb clock the last call
    /// returned.
    pub fn candidates(&self, id: u32, b: &Brain) -> NpcCandidates {
        let mut c = NpcCandidates {
            npc_id: id,
            last_verb_id: self.last_verb,
            prev_verb_id: self.prev_verb,
            verb_age_pulses: self.verb_age,
            mode_id: self.mode.mode_id,
            mode_age_pulses: self.mode.mode_age_pulses,
            ..NpcCandidates::default()
        };
        let a = b.action_count();
        c.legal_count = a;
        for v in 0..a {
            c.legal_verbs[v as usize] = v;
        }
        c
    }

    /// Take the director's decision and mode, then play one pulse of the
    /// level under it.
    pub fn step(&mut self, n: &Names, d: Decision, mode: ModeState) {
        self.mode = mode;
        self.decision = d;
        // The verb clock the next call reads (min_commit, cooldown).
        if d.action_id != NO_ID && d.action_id != self.last_verb {
            self.prev_verb = self.last_verb;
            self.last_verb = d.action_id;
            self.verb_age = 0;
        } else {
            self.verb_age = self.verb_age.saturating_add(1);
        }
        let verb = d.action_id;
        // The director's order, carried out every pulse the verb lasts, up
        // to the game's own caps (30 commons and 3 specials alive).
        if verb == n.build_up {
            if self.roll(3) == 0 {
                self.commons += 1;
            }
        } else if verb == n.spawn_wave {
            if self.commons < 30 {
                self.commons += 4 + self.roll(4) as i32;
            }
        } else if verb == n.spawn_special {
            if self.specials < 3 {
                self.specials += 1;
            }
        } else if verb == n.peak {
            self.commons += 3 + self.roll(3) as i32;
            if self.roll(6) == 0 {
                self.specials += 1;
            }
        } else if verb == n.reward {
            for i in 0..SURVIVORS {
                if self.up(i) {
                    self.ammo[i] = (self.ammo[i] + 25).min(MAX_AMMO);
                    self.hp[i] = (self.hp[i] + 8).min(MAX_HP);
                }
            }
        }
        self.since_peak = if verb == n.peak {
            0
        } else {
            self.since_peak.saturating_add(1)
        };
        // The squad fights back.
        let before = self.commons + self.specials;
        for i in 0..SURVIVORS {
            if !self.up(i) || self.commons + self.specials == 0 {
                continue;
            }
            if self.ammo[i] > 0 {
                self.ammo[i] -= 1;
                if self.specials > 0 && self.roll(3) == 0 {
                    self.specials -= 1;
                } else {
                    let kills = (self.roll(5) as i32 + 1) / 2;
                    self.commons = (self.commons - kills).max(0);
                }
            } else if self.commons > 0 && self.roll(3) == 0 {
                self.commons -= 1;
            }
        }
        let kills = before - (self.commons + self.specials);
        // Commons out of sight wander off while the director spawns nothing.
        if !n.is_spawn(verb) && verb != n.build_up && self.commons > 0 && self.roll(2) == 0 {
            self.commons -= 1;
        }
        // The infected hit back.
        let mut dmg = [0i32; SURVIVORS];
        let ups: Vec<usize> = (0..SURVIVORS).filter(|&i| self.up(i)).collect();
        if !ups.is_empty() {
            for _ in 0..self.commons {
                if self.roll(8) == 0 {
                    let who = ups[self.roll(ups.len() as u32) as usize];
                    dmg[who] += 2;
                }
            }
            for _ in 0..self.specials {
                if self.roll(3) == 0 {
                    let who = ups[self.roll(ups.len() as u32) as usize];
                    dmg[who] += 6;
                }
            }
        }
        let mut taken = 0;
        let mut downed = 0u8;
        for (i, &hit) in dmg.iter().enumerate() {
            if self.down[i] > 0 {
                self.down[i] -= 1;
                if self.down[i] == 0 {
                    self.hp[i] = 40;
                    self.ammo[i] = self.ammo[i].max(30);
                }
                continue;
            }
            taken += hit;
            self.hp[i] -= hit;
            if self.hp[i] <= 0 {
                self.hp[i] = 0;
                self.down[i] = DOWN_PULSES;
                downed += 1;
            }
        }
        let slot = self.pulse as usize;
        self.damage[slot % DAMAGE_WINDOW] = taken;
        self.downs[slot % DOWNS_WINDOW] = downed;
        // Intensity: damage, downs and kills close by push it up, enemies
        // near keep it up, a clear level lets it fall.
        let enemies = self.commons + self.specials;
        let mut di = taken * 60 + i32::from(downed) * 2500 + kills * 40 + enemies.min(40) * 3;
        di -= if enemies == 0 { 120 } else { 25 };
        self.intensity = (self.intensity + di).clamp(0, MAX_INTENSITY);
        // Progress: a calm level is crossed faster.
        self.progress = (self.progress + (14 - enemies / 3).clamp(2, 14)).min(10_000);
        self.pulse += 1;
    }
}

/// What the director did on one pulse of one level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pulse {
    pub decision: Decision,
    pub mode: ModeState,
    pub intensity: f32,
    /// Infected near the squad when the director decided.
    pub enemies: u32,
    /// Survivors up, and their ammo in total.
    pub up: u32,
    pub ammo: u32,
}

/// Run `seeds.len()` levels side by side (one director row each, one think
/// call per pulse) for `pulses` pulses on a thinker with `threads` threads
/// (1 = no pool). Records every call into `log` if given.
pub fn run_levels(
    b: &Brain,
    ad: &ObservationAdapter,
    seeds: &[u64],
    pulses: u32,
    threads: u32,
    mut log: Option<&mut ReplayLog>,
) -> Vec<Vec<Pulse>> {
    let n = Names::of(b);
    let rows = seeds.len();
    let mut th = if threads == 1 {
        CpuThinker::new(b, rows as u32, 0)
    } else {
        CpuThinker::with_threads(b, rows as u32, 0, threads)
    }
    .expect("thinker");
    let mut levels: Vec<Level> = seeds.iter().map(|&s| Level::new(s)).collect();
    let mut out = vec![Vec::with_capacity(pulses as usize); rows];
    let mut raw = vec![0f32; rows * FIELDS];
    let mut cands = Vec::with_capacity(rows);
    let mut before = vec![Decision::default(); rows];
    for p in 0..pulses {
        cands.clear();
        for (i, l) in levels.iter().enumerate() {
            raw[i * FIELDS..(i + 1) * FIELDS].copy_from_slice(&l.observe());
            cands.push(l.candidates(i as u32, b));
            before[i] = l.decision;
        }
        let mut after = before.clone();
        let rep = th
            .think_batch(
                b,
                u64::from(p),
                Some(ad),
                &raw,
                FIELDS,
                &cands,
                &mut after,
                rows as u32,
            )
            .expect("think");
        assert_eq!(rep.rows_failed, 0, "pulse {p}: a director row failed");
        if let Some(log) = log.as_deref_mut() {
            log.record_modes(
                u64::from(p),
                &raw,
                FIELDS,
                &cands,
                &before,
                &after,
                &rep,
                th.row_modes(),
            )
            .expect("replay record");
        }
        for (i, l) in levels.iter_mut().enumerate() {
            let m = th.row_modes()[i];
            out[i].push(Pulse {
                decision: after[i],
                mode: m,
                intensity: l.observe()[0] / 100.0,
                enemies: (l.commons + l.specials) as u32,
                up: (0..SURVIVORS).filter(|&s| l.up(s)).count() as u32,
                ammo: l.ammo.iter().sum::<i32>() as u32,
            });
            l.step(&n, after[i], m);
        }
    }
    out
}

/// A ring big enough for a whole level of `rows` directors.
pub fn replay_log(b: &Brain, ad: &ObservationAdapter, rows: u32) -> ReplayLog {
    ReplayLog::new(b, ad, 64 << 20, rows).expect("replay log")
}

/// The pacing rhythm one level's director kept, measured from its pulses.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rhythm {
    /// Each peak (a run of the `peak` verb): first pulse and length.
    pub peaks: Vec<(u32, u32)>,
    /// Pulses from each peak's first pulse to the first relax-mode pulse
    /// after it (`None`: the level ended first).
    pub relax_after_peak: Vec<Option<u32>>,
    /// Pulses between consecutive peaks' first pulses.
    pub peak_gaps: Vec<u32>,
    /// Each relax stretch's length in pulses (the last may be cut short by
    /// the level's end: see `ends_in_relax`).
    pub relax_lengths: Vec<u32>,
    /// The level ended during a relax stretch (the last length is cut).
    pub ends_in_relax: bool,
    /// Peaks the squad's intensity started (build_up -> peak on
    /// 'intensity >= 0.7' before the 75 s since the last peak ran out).
    pub stress_peaks: u32,
    /// Peaks the squad's intensity ended ('intensity >= 0.95') before the
    /// 24-pulse limit.
    pub stress_exits: u32,
    /// Pulses decided in relax mode with a spawn verb (must be 0).
    pub spawns_in_relax: u32,
    /// Pulses spent in each mode: build_up, peak, relax.
    pub mode_pulses: [u32; 3],
    /// Times each order started: spawn_wave, spawn_special, reward.
    pub waves: u32,
    pub specials: u32,
    pub rewards: u32,
    /// Fewest pulses between two spawn_wave starts (`u32::MAX`: fewer than two).
    pub min_wave_gap: u32,
}

pub fn measure(n: &Names, pulses: &[Pulse]) -> Rhythm {
    let mut r = Rhythm {
        min_wave_gap: u32::MAX,
        ..Rhythm::default()
    };
    let mut prev_verb = NO_ID;
    let mut prev_mode = u32::MAX;
    let mut last_wave = None;
    let mut relax_start = None;
    for (p, x) in pulses.iter().enumerate() {
        let p = p as u32;
        let v = x.decision.action_id;
        let m = x.mode.mode_id;
        let starts = v != prev_verb;
        if v == n.peak {
            if starts {
                r.peaks.push((p, 1));
                r.relax_after_peak.push(None);
            } else if let Some(last) = r.peaks.last_mut() {
                last.1 += 1;
            }
        }
        if starts && v == n.spawn_wave {
            if let Some(w) = last_wave {
                r.min_wave_gap = r.min_wave_gap.min(p - w);
            }
            last_wave = Some(p);
            r.waves += 1;
        }
        if starts && v == n.spawn_special {
            r.specials += 1;
        }
        if starts && v == n.reward {
            r.rewards += 1;
        }
        if m == n.mode_relax {
            if n.is_spawn(v) {
                r.spawns_in_relax += 1;
            }
            if let (Some(&(start, _)), Some(slot)) = (r.peaks.last(), r.relax_after_peak.last_mut())
            {
                if slot.is_none() {
                    *slot = Some(p - start);
                }
            }
            if prev_mode != n.mode_relax {
                relax_start = Some(p);
            }
        } else if prev_mode == n.mode_relax {
            if let Some(s) = relax_start.take() {
                r.relax_lengths.push(p - s);
            }
        }
        let slot = if m == n.mode_build_up {
            0
        } else if m == n.mode_peak {
            1
        } else {
            2
        };
        r.mode_pulses[slot] += 1;
        prev_verb = v;
        prev_mode = m;
    }
    if let Some(s) = relax_start {
        r.relax_lengths.push(pulses.len() as u32 - s);
        r.ends_in_relax = true;
    }
    r.peak_gaps = r.peaks.windows(2).map(|w| w[1].0 - w[0].0).collect();
    // The time trigger: the level starts with the last peak 60 pulses ago,
    // and 'since_peak >= 75' (150 pulses) holds 151 pulses after a peak's
    // last pulse.
    let time_due = |i: usize| match i {
        0 => 150 - START_SINCE_PEAK,
        _ => r.peaks[i - 1].0 + r.peaks[i - 1].1 - 1 + 151,
    };
    r.stress_peaks = (0..r.peaks.len())
        .filter(|&i| r.peaks[i].0 < time_due(i))
        .count() as u32;
    r.stress_exits = r
        .peaks
        .iter()
        .zip(&r.relax_after_peak)
        .filter(|(p, rel)| rel.is_some() && p.1 < 24)
        .count() as u32;
    r
}

/// The level's mode and verb as one line per stretch, for a quick look.
pub fn timeline(b: &Brain, pulses: &[Pulse]) -> Vec<String> {
    let mut lines = Vec::new();
    let mut start = 0usize;
    for p in 1..=pulses.len() {
        let same = p < pulses.len()
            && pulses[p].decision.action_id == pulses[start].decision.action_id
            && pulses[p].mode.mode_id == pulses[start].mode.mode_id;
        if !same {
            let x = pulses[start];
            lines.push(format!(
                "pulses {:4}-{:4}  {:8}  {:13}  intensity {:.2}  enemies {:3}  up {}  ammo {:3}",
                start,
                p - 1,
                b.mode_names()[x.mode.mode_id as usize],
                b.action_names()[x.decision.action_id as usize],
                x.intensity,
                x.enemies,
                x.up,
                x.ammo
            ));
            start = p;
        }
    }
    lines
}

/// min / median / max of a list (`None` if empty).
pub fn spread(v: &[u32]) -> Option<(u32, u32, u32)> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_unstable();
    Some((s[0], s[s.len() / 2], s[s.len() - 1]))
}
