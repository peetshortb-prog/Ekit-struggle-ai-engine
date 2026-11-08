//! The stealth sample's level: three guards, a courtyard, walls, a locker
//! and an intruder who follows a fixed path. Shared by the sample
//! (`main.rs`, which writes the replay) and the engine's test
//! (`crates/ekit-core/tests/samples.rs`), so both play the same pulses.
//!
//! Everything here is the game's side of the contract: positions, walls,
//! raycasts (`occluded`), light, footsteps, the alarm. The engine's memory
//! table turns those facts into features (`perceive.*` in `guard.adapter`)
//! and the brain (`guard.brain`) decides. Guards walk straight lines (no
//! navmesh) at fixed speeds; the level runs 5 pulses a second.

#![allow(dead_code)] // the sample and the test each use part of it

use ekit_core::perception::PERCEIVE_SEARCHING;
use ekit_core::{
    decisions_digest, Brain, CpuThinker, Decision, MemoryConfig, MemoryTable, ModeState,
    NoiseEvent, NpcCandidates, ObservationAdapter, PerceiveInput, PerceiveTarget,
    PerceptionBinding, ReplayLog, SearchWaypoint, NO_ID,
};

pub const BRAIN: &str = include_str!("guard.brain");
pub const ADAPTER: &str = include_str!("guard.adapter");

/// Pulses a second.
pub const HZ: u32 = 5;
/// 90 seconds.
pub const PULSES: u32 = 450;
pub const GUARDS: usize = 3;
/// The intruder's target id.
pub const PLAYER: u32 = 7;
/// The alarm rings this long after it is raised.
pub const ALARM_PULSES: u32 = 200;

/// The rule thresholds, shared with `stealth.checks`.
pub const CLEAR_SIGHTING: f32 = 0.6;
pub const ALARM_WITHIN: u32 = 6;
pub const FLICKER_WINDOW: u32 = 20;
pub const REACH_DIST: f32 = 2.0;
pub const REACH_WITHIN: u32 = 40;
pub const DECAY_WITHIN: u32 = 20;

/// An axis-aligned wall in the ground plane: `x0..x1`, `z0..z1`.
#[derive(Clone, Copy, Debug)]
pub struct Wall {
    pub x0: f32,
    pub z0: f32,
    pub x1: f32,
    pub z1: f32,
}

/// The level's walls (metres). The south lane (z 0..6) runs behind a wall
/// with one gap at x 11..14; the courtyard (x 14..30, z 8..18) is lit; the
/// north-east room holds the locker.
pub const WALLS: [Wall; 6] = [
    // South wall of the courtyard, with a gap at x 11..14 and one at 26..28.
    Wall {
        x0: 0.0,
        z0: 6.0,
        x1: 11.0,
        z1: 6.6,
    },
    Wall {
        x0: 14.0,
        z0: 6.0,
        x1: 26.0,
        z1: 6.6,
    },
    Wall {
        x0: 28.0,
        z0: 6.0,
        x1: 40.0,
        z1: 6.6,
    },
    // The north-east room's west wall (door at z 24..26).
    Wall {
        x0: 30.0,
        z0: 18.0,
        x1: 30.6,
        z1: 24.0,
    },
    // A crate stack in the courtyard.
    Wall {
        x0: 19.0,
        z0: 13.0,
        x1: 21.0,
        z1: 15.0,
    },
    // The north corridor's south wall.
    Wall {
        x0: 0.0,
        z0: 18.0,
        x1: 22.0,
        z1: 18.6,
    },
];

/// Where the locker is: the intruder hides in it.
pub const LOCKER: [f32; 3] = [34.0, 0.0, 22.0];

/// A guard's post and patrol route.
#[derive(Clone, Copy, Debug)]
pub struct Post {
    pub post: [f32; 3],
    pub route: [[f32; 3]; 2],
}

pub const POSTS: [Post; GUARDS] = [
    // Courtyard, west half.
    Post {
        post: [17.0, 0.0, 10.0],
        route: [[15.0, 0.0, 10.0], [24.0, 0.0, 10.0]],
    },
    // Courtyard, east half, looking north and south along x = 28.
    Post {
        post: [28.0, 0.0, 12.0],
        route: [[28.0, 0.0, 9.0], [28.0, 0.0, 17.0]],
    },
    // North corridor.
    Post {
        post: [8.0, 0.0, 21.0],
        route: [[3.0, 0.0, 21.0], [18.0, 0.0, 21.0]],
    },
];

/// How the intruder moves between two keyframes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gait {
    /// Crouched: quiet, low.
    Sneak,
    Walk,
    Run,
    /// Inside the locker: unseen, silent.
    Hidden,
}

/// The intruder's path: from each keyframe's pulse it moves in a straight
/// line to the next keyframe's position, arriving at its pulse.
pub const PATH: [(u32, [f32; 3], Gait); 13] = [
    (0, [1.0, 0.0, 3.0], Gait::Sneak),
    // Along the dark south lane, past the gap at x 11..14.
    (60, [17.0, 0.0, 3.0], Gait::Sneak),
    // A bottle falls at pulse 66 (below); the intruder freezes, then creeps on.
    (80, [17.0, 0.0, 3.0], Gait::Sneak),
    (130, [26.5, 0.0, 3.0], Gait::Sneak),
    // Through the east gap and across the lit courtyard: seen.
    (150, [27.0, 0.0, 7.0], Gait::Walk),
    (170, [26.0, 0.0, 15.0], Gait::Run),
    // Running for the north-east room and the locker.
    (182, [29.0, 0.0, 25.0], Gait::Run),
    (190, [LOCKER[0], 0.0, LOCKER[2]], Gait::Hidden),
    // Hidden until pulse 380.
    (380, [LOCKER[0], 0.0, LOCKER[2]], Gait::Sneak),
    // Out through the room's north door, quietly.
    (400, [36.0, 0.0, 28.0], Gait::Sneak),
    (430, [39.0, 0.0, 29.0], Gait::Sneak),
    (449, [39.5, 0.0, 29.5], Gait::Sneak),
    (450, [39.5, 0.0, 29.5], Gait::Sneak),
];

/// The bottle the intruder knocks over: it clatters for three pulses.
pub const BOTTLE_PULSE: u32 = 66;
pub const BOTTLE_POS: [f32; 3] = [17.0, 0.0, 4.0];

/// The courtyard is lit; everything else is dark.
pub fn light_at(p: [f32; 3]) -> f32 {
    if p[0] >= 14.0 && p[0] <= 30.0 && p[2] >= 8.0 && p[2] <= 18.0 {
        0.9
    } else {
        0.15
    }
}

/// The intruder at a pulse: position and gait.
pub fn player_at(pulse: u32) -> ([f32; 3], Gait) {
    for w in PATH.windows(2) {
        let (p0, a, _) = w[0];
        let (p1, b, g) = w[1];
        if pulse >= p0 && pulse < p1 {
            let t = (pulse - p0) as f32 / (p1 - p0) as f32;
            let pos = [a[0] + (b[0] - a[0]) * t, 0.0, a[2] + (b[2] - a[2]) * t];
            // Standing still is as quiet as sneaking.
            let g = if a == b && g != Gait::Hidden {
                Gait::Sneak
            } else {
                g
            };
            let g = if w[0].2 == Gait::Hidden {
                Gait::Hidden
            } else {
                g
            };
            return (pos, g);
        }
    }
    (PATH[PATH.len() - 1].1, Gait::Sneak)
}

/// The game's raycast: does any wall cut the segment `a -> b`? (Slab test
/// in the ground plane; exact float operations only.)
pub fn blocked(a: [f32; 3], b: [f32; 3]) -> bool {
    let (dx, dz) = (b[0] - a[0], b[2] - a[2]);
    WALLS.iter().any(|w| {
        let (mut t0, mut t1) = (0.0f32, 1.0f32);
        for (o, d, lo, hi) in [(a[0], dx, w.x0, w.x1), (a[2], dz, w.z0, w.z1)] {
            if d == 0.0 {
                if o < lo || o > hi {
                    return false;
                }
            } else {
                let (mut u, mut v) = ((lo - o) / d, (hi - o) / d);
                if u > v {
                    std::mem::swap(&mut u, &mut v);
                }
                t0 = t0.max(u);
                t1 = t1.min(v);
                if t0 > t1 {
                    return false;
                }
            }
        }
        true
    })
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (dx, dz) = (b[0] - a[0], b[2] - a[2]);
    (dx * dx + dz * dz).sqrt()
}

/// Step from `a` toward `b` by at most `speed`. Walls stop a guard: it
/// slides along one axis if it can, else stays.
fn step(a: [f32; 3], b: [f32; 3], speed: f32) -> [f32; 3] {
    let d = dist(a, b);
    let to = if d <= speed || d == 0.0 {
        b
    } else {
        [
            a[0] + (b[0] - a[0]) / d * speed,
            0.0,
            a[2] + (b[2] - a[2]) / d * speed,
        ]
    };
    for next in [to, [to[0], 0.0, a[2]], [a[0], 0.0, to[2]]] {
        if !blocked(a, next) {
            return next;
        }
    }
    a
}

fn toward(a: [f32; 3], b: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let d = dist(a, b);
    if d == 0.0 {
        fallback
    } else {
        [(b[0] - a[0]) / d, 0.0, (b[2] - a[2]) / d]
    }
}

/// Eight compass facings for a guard looking around.
const LOOK: [[f32; 3]; 8] = [
    [1.0, 0.0, 0.0],
    [0.707_106_77, 0.0, 0.707_106_77],
    [0.0, 0.0, 1.0],
    [-0.707_106_77, 0.0, 0.707_106_77],
    [-1.0, 0.0, 0.0],
    [-0.707_106_77, 0.0, -0.707_106_77],
    [0.0, 0.0, -1.0],
    [0.707_106_77, 0.0, -0.707_106_77],
];

/// One guard on one pulse, after the decision.
#[derive(Clone, Copy, Debug, Default)]
pub struct GuardFrame {
    pub pos: [f32; 3],
    /// Mode after this pulse's transition, and before it.
    pub mode: u32,
    pub mode_from: u32,
    /// The brain's action id.
    pub verb: u32,
    pub seen: f32,
    pub seen_player: f32,
    pub suspicion: f32,
    pub last_seen_age: f32,
    pub last_seen_dist: f32,
}

/// One pulse of the level.
#[derive(Clone, Debug)]
pub struct Frame {
    pub pulse: u32,
    pub player: [f32; 3],
    pub hidden: bool,
    /// The alarm the guards read this pulse.
    pub alarm: bool,
    pub guards: [GuardFrame; GUARDS],
}

/// A played session.
pub struct Session {
    pub brain: Brain,
    pub frames: Vec<Frame>,
    /// The recorded replay (format 7: perception and modes).
    pub replay: Vec<u8>,
    /// Every decision, pulse after pulse.
    pub decisions: Vec<Decision>,
    pub modes: Vec<ModeState>,
    /// Shots the guards fired at a visible intruder.
    pub shots: u32,
}

impl Session {
    /// Digest of every decision and mode (FNV-1a over
    /// `decisions_digest` and the mode words).
    pub fn digest(&self) -> u64 {
        let mut h = decisions_digest(&self.decisions);
        for m in &self.modes {
            for w in [m.mode_id, m.mode_age_pulses, m.from_mode_id, m.transition] {
                h ^= u64::from(w);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }
}

/// Play the level once and record it.
pub fn play() -> Session {
    let brain = Brain::from_text(BRAIN).expect("guard.brain");
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).expect("guard.adapter");
    let bind = PerceptionBinding::from_adapter(&brain, &ad);
    let stride = ad.num_fields() as usize;
    let field = |n: &str| ad.field_id(n).unwrap() as usize;
    let (health, alarm_f, post_m) = (field("health"), field("alarm"), field("post_m"));
    let v = |n: &str| brain.verb_id(n).unwrap();
    let (patrol, idle_look, investigate, look_toward, search) = (
        v("patrol"),
        v("idle_look"),
        v("investigate"),
        v("look_toward"),
        v("search"),
    );
    let (raise_alarm, chase, shoot, flee, return_post) = (
        v("raise_alarm"),
        v("chase"),
        v("shoot"),
        v("flee"),
        v("return_post"),
    );
    let calm = brain.style_id("calm").unwrap();
    let cfg = MemoryConfig {
        vision_range: 22.0,
        ..MemoryConfig::default()
    };
    let mut mem = MemoryTable::new(&cfg, GUARDS as u32).unwrap();
    let mut th = CpuThinker::new(&brain, GUARDS as u32, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 16 << 20, GUARDS as u32).unwrap();

    // Search spots on a 3 m grid over the level (a navmesh's points).
    let spots: Vec<SearchWaypoint> = (0..14 * 10)
        .map(|i| SearchWaypoint {
            id: 1000 + i,
            pos: [
                (i % 14) as f32 * 3.0 + 1.0,
                0.0,
                (i / 14) as f32 * 3.0 + 1.0,
            ],
            ..SearchWaypoint::default()
        })
        .collect();

    let mut pos: [[f32; 3]; GUARDS] = [POSTS[0].post, POSTS[1].post, POSTS[2].post];
    let mut facing = [[1.0f32, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
    let mut leg = [1usize; GUARDS];
    let mut reached = [false; GUARDS];
    let mut live = vec![Decision::default(); GUARDS];
    for d in &mut live {
        d.action_id = NO_ID;
        d.verb_id = NO_ID;
    }
    let mut modes = [ModeState::default(); GUARDS];
    let mut age = [0u32; GUARDS];
    let mut prev = [NO_ID; GUARDS];
    let mut alarm_until = 0u32;
    let mut radio: Option<[f32; 3]> = None;
    let mut frames = Vec::with_capacity(PULSES as usize);
    let mut decisions = Vec::with_capacity(PULSES as usize * GUARDS);
    let mut all_modes = Vec::with_capacity(PULSES as usize * GUARDS);
    let mut shots = 0u32;
    let a = brain.action_count();

    for pulse in 0..PULSES {
        let (pl, gait) = player_at(pulse);
        let hidden = gait == Gait::Hidden;
        let alarm = pulse < alarm_until;
        // What each guard perceives: the intruder (the level's raycast
        // says whether a wall is in the way) and this pulse's noises.
        let inputs: Vec<PerceiveInput> = (0..GUARDS)
            .map(|g| {
                let searching = live[g].action_id == search && reached[g];
                let mut i = PerceiveInput {
                    row: g as u32,
                    flags: if searching { PERCEIVE_SEARCHING } else { 0 },
                    pos: pos[g],
                    facing: facing[g],
                    hearing: 1.0,
                    target_count: 1,
                    ..PerceiveInput::default()
                };
                i.targets[0] = PerceiveTarget {
                    target_id: PLAYER,
                    hostile: 1,
                    occluded: u32::from(hidden || blocked(pos[g], pl)),
                    pos: pl,
                    light: light_at(pl),
                    ..PerceiveTarget::default()
                };
                i
            })
            .collect();
        let mut noises = Vec::new();
        let (loud, radius) = match gait {
            Gait::Sneak => (0.1, 3.0),
            Gait::Walk => (0.35, 7.0),
            Gait::Run => (0.85, 16.0),
            Gait::Hidden => (0.0, 1.0),
        };
        if loud > 0.0 {
            noises.push(NoiseEvent {
                pos: pl,
                loudness: loud,
                radius,
                source_id: PLAYER,
                ..NoiseEvent::default()
            });
        }
        if (BOTTLE_PULSE..BOTTLE_PULSE + 3).contains(&pulse) {
            noises.push(NoiseEvent {
                pos: BOTTLE_POS,
                loudness: 1.0,
                radius: 16.0,
                source_id: NO_ID,
                ..NoiseEvent::default()
            });
        }
        // The radio: the pulse after an alarm is raised, every guard is
        // told where the intruder was (a loud call from that spot).
        if let Some(at) = radio.take() {
            noises.push(NoiseEvent {
                pos: at,
                loudness: 1.0,
                radius: 100.0,
                source_id: NO_ID,
                ..NoiseEvent::default()
            });
        }
        mem.perceive_recorded(&mut log, &bind, 0, &inputs, &noises)
            .unwrap();
        let rows: Vec<u32> = (0..GUARDS as u32).collect();
        let mut raw = vec![0.0f32; GUARDS * stride];
        for g in 0..GUARDS {
            raw[g * stride + health] = 100.0;
            raw[g * stride + alarm_f] = if alarm { 1.0 } else { 0.0 };
            raw[g * stride + post_m] = dist(pos[g], POSTS[g].post);
        }
        mem.write_features(&bind, &rows, &mut raw, stride).unwrap();
        let mut cands: Vec<NpcCandidates> = (0..GUARDS)
            .map(|g| {
                let mut c = NpcCandidates {
                    npc_id: 1 + g as u32,
                    style_id: calm,
                    last_verb_id: live[g].action_id,
                    verb_age_pulses: age[g],
                    prev_verb_id: prev[g],
                    mode_id: modes[g].mode_id,
                    mode_age_pulses: modes[g].mode_age_pulses,
                    target_mask: 1,
                    legal_count: a,
                    ..NpcCandidates::default()
                };
                c.target_ids[0] = PLAYER;
                c.target_features[0] = dist(pos[g], pl);
                for k in 0..a {
                    c.legal_verbs[k as usize] = k;
                }
                c
            })
            .collect();
        mem.write_target_features(&bind, &rows, &mut cands).unwrap();
        for (g, c) in cands.iter_mut().enumerate() {
            mem.fill_search(g as u32, &spots, c).unwrap();
        }
        let mut fresh = live.clone();
        let rep = th
            .think_batch(
                &brain,
                u64::from(pulse),
                Some(&ad),
                &raw,
                stride,
                &cands,
                &mut fresh,
                GUARDS as u32,
            )
            .unwrap();
        assert_eq!(rep.rows_failed, 0, "pulse {pulse}");
        log.record_modes(
            u64::from(pulse),
            &raw,
            stride,
            &cands,
            &live,
            &fresh,
            &rep,
            th.row_modes(),
        )
        .unwrap();
        let new_modes = th.row_modes().to_vec();

        // Play the decisions.
        let mut gf = [GuardFrame::default(); GUARDS];
        for g in 0..GUARDS {
            let d = fresh[g];
            let view = mem.view(g as u32).unwrap();
            let o = view.outputs;
            let lk = view.last_known;
            if d.action_id != live[g].action_id {
                prev[g] = live[g].action_id;
                age[g] = 0;
                if d.action_id == search {
                    reached[g] = false;
                }
            } else {
                age[g] += 1;
            }
            let seen_now = o[ekit_core::perception::OUT_SEEN_PLAYER] >= 1.0;
            let act = d.action_id;
            if act == patrol {
                let r = POSTS[g].route;
                if dist(pos[g], r[leg[g]]) < 0.05 {
                    leg[g] = 1 - leg[g];
                }
                facing[g] = toward(pos[g], r[leg[g]], facing[g]);
                pos[g] = step(pos[g], r[leg[g]], 0.28);
            } else if act == idle_look {
                facing[g] = LOOK[((pulse / 4) as usize + g * 3) % 8];
            } else if act == investigate {
                facing[g] = toward(pos[g], lk, facing[g]);
                if dist(pos[g], lk) > 1.0 {
                    pos[g] = step(pos[g], lk, 0.3);
                }
            } else if act == look_toward {
                facing[g] = toward(pos[g], lk, facing[g]);
            } else if act == search {
                // First to the last-known spot, then from spot to spot.
                if !reached[g] {
                    facing[g] = toward(pos[g], lk, facing[g]);
                    pos[g] = step(pos[g], lk, 0.5);
                    if dist(pos[g], lk) < 1.0 {
                        reached[g] = true;
                    }
                } else if let Some(s) = spots.iter().find(|s| s.id == d.waypoint_id) {
                    facing[g] = toward(pos[g], s.pos, facing[g]);
                    pos[g] = step(pos[g], s.pos, 0.4);
                } else {
                    facing[g] = LOOK[((pulse / 3) as usize + g) % 8];
                }
            } else if act == raise_alarm {
                if !alarm {
                    alarm_until = pulse + 1 + ALARM_PULSES;
                    radio = Some(lk);
                }
                facing[g] = toward(pos[g], lk, facing[g]);
            } else if act == chase {
                let goal = if seen_now { pl } else { lk };
                facing[g] = toward(pos[g], goal, facing[g]);
                if dist(pos[g], goal) > 1.5 {
                    pos[g] = step(pos[g], goal, 0.7);
                }
            } else if act == shoot {
                facing[g] = toward(pos[g], pl, facing[g]);
                if seen_now {
                    shots += 1;
                }
            } else if act == flee {
                let away = toward(pl, pos[g], facing[g]);
                pos[g] = [pos[g][0] + away[0] * 0.7, 0.0, pos[g][2] + away[2] * 0.7];
            } else if act == return_post {
                facing[g] = toward(pos[g], POSTS[g].post, facing[g]);
                pos[g] = step(pos[g], POSTS[g].post, 0.3);
            }
            gf[g] = GuardFrame {
                pos: pos[g],
                mode: new_modes[g].mode_id,
                mode_from: new_modes[g].from_mode_id,
                verb: act,
                seen: o[ekit_core::perception::OUT_SEEN],
                seen_player: o[ekit_core::perception::OUT_SEEN_PLAYER],
                suspicion: o[ekit_core::perception::OUT_SUSPICION],
                last_seen_age: o[ekit_core::perception::OUT_LAST_SEEN_AGE],
                last_seen_dist: o[ekit_core::perception::OUT_LAST_SEEN_DIST],
            };
        }
        frames.push(Frame {
            pulse,
            player: pl,
            hidden,
            alarm,
            guards: gf,
        });
        modes.copy_from_slice(&new_modes);
        decisions.extend_from_slice(&fresh);
        all_modes.extend_from_slice(&new_modes);
        live = fresh;
    }
    Session {
        brain,
        frames,
        replay: log.to_bytes(),
        decisions,
        modes: all_modes,
        shots,
    }
}

/// One rule of `stealth.checks`, judged on the session in Rust.
#[derive(Clone, Debug)]
pub struct RuleResult {
    pub name: &'static str,
    pub episodes: u32,
    pub violations: Vec<String>,
}

impl RuleResult {
    pub fn passed(&self) -> bool {
        self.violations.is_empty() && self.episodes > 0
    }
}

/// The sample's four rules, as the `.checks` file states them.
pub fn rules(s: &Session) -> Vec<RuleResult> {
    let b = &s.brain;
    let m = |n: &str| b.mode_id(n).unwrap();
    let (unaware, suspicious, searching, alert) =
        (m("unaware"), m("suspicious"), m("searching"), m("alert"));
    let raise = b.verb_id("raise_alarm").unwrap();
    let f = &s.frames;
    let n = f.len();
    let mut out = Vec::new();

    // 1. Every clear sighting is followed by the alarm within ALARM_WITHIN
    //    pulses: the guard raises it, or it already rings.
    let mut r = RuleResult {
        name: "alarm_after_clear_sighting",
        episodes: 0,
        violations: vec![],
    };
    for g in 0..GUARDS {
        for p in 0..n {
            let clear = |q: usize| f[q].guards[g].seen >= CLEAR_SIGHTING;
            if clear(p) && (p == 0 || !clear(p - 1)) {
                if p + ALARM_WITHIN as usize >= n {
                    continue;
                }
                r.episodes += 1;
                let ok = (p..=p + ALARM_WITHIN as usize)
                    .any(|q| f[q].guards[g].verb == raise || f[q].alarm);
                if !ok {
                    r.violations.push(format!("guard {} pulse {p}", g + 1));
                }
            }
        }
    }
    out.push(r);

    // 2. No unaware <-> suspicious flicker: at most one switch between the
    //    two in any FLICKER_WINDOW pulses.
    let mut r = RuleResult {
        name: "no_unaware_suspicious_flicker",
        episodes: 0,
        violations: vec![],
    };
    for g in 0..GUARDS {
        let switches: Vec<usize> = (1..n)
            .filter(|&p| {
                let (a, z) = (f[p - 1].guards[g].mode, f[p].guards[g].mode);
                (a == unaware && z == suspicious) || (a == suspicious && z == unaware)
            })
            .collect();
        r.episodes += switches.len() as u32;
        for w in switches.windows(2) {
            if w[1] - w[0] < FLICKER_WINDOW as usize {
                r.violations
                    .push(format!("guard {} pulses {} and {}", g + 1, w[0], w[1]));
            }
        }
    }
    out.push(r);

    // 3. A guard that starts searching reaches the last-known spot (within
    //    REACH_DIST) within REACH_WITHIN pulses, or goes alert on the way.
    let mut r = RuleResult {
        name: "searchers_reach_last_known",
        episodes: 0,
        violations: vec![],
    };
    for g in 0..GUARDS {
        for p in 0..n {
            let entered = f[p].guards[g].mode == searching
                && (p == 0 || f[p - 1].guards[g].mode != searching);
            if !entered || p + REACH_WITHIN as usize >= n {
                continue;
            }
            r.episodes += 1;
            // A guard that spots the intruder on the way and goes alert
            // has a better lead than the spot: that counts too.
            let ok = (p..=p + REACH_WITHIN as usize).any(|q| {
                let x = &f[q].guards[g];
                (x.mode == searching && x.last_seen_dist <= REACH_DIST) || x.mode == alert
            });
            if !ok {
                r.violations.push(format!("guard {} pulse {p}", g + 1));
            }
        }
    }
    out.push(r);

    // 4. Once the intruder hides, every alert guard is searching again
    //    within DECAY_WITHIN pulses.
    let mut r = RuleResult {
        name: "alert_decays_to_searching",
        episodes: 0,
        violations: vec![],
    };
    for p in 1..n {
        if f[p].hidden && !f[p - 1].hidden {
            for g in 0..GUARDS {
                if f[p].guards[g].mode != alert {
                    continue;
                }
                r.episodes += 1;
                let ok = (p..(p + DECAY_WITHIN as usize).min(n))
                    .any(|q| f[q].guards[g].mode == searching);
                if !ok {
                    r.violations
                        .push(format!("guard {} after pulse {p}", g + 1));
                }
            }
        }
    }
    out.push(r);
    out
}
