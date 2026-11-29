//! The companion sample's level: the player walks a valley road, is
//! ambushed twice, takes a fall, sprints ahead; a stranger walks by; the
//! companion decides every pulse through the life path (goals, plans and
//! memory of events) with perception for who is who. Shared by the sample
//! (`main.rs`, which writes the replay) and the engine's test
//! (`crates/ekit-core/tests/samples.rs`), so both play the same pulses.
//!
//! The level is the game's side: positions, shots, hits, medkits, the
//! ambush interrupt and the events it pushes. The fights are scripted from
//! a fixed seed; only the companion decides. 5 pulses a second.

#![allow(dead_code)] // the sample and the test each use part of it

use ekit_core::perception::{OUT_HURT, OUT_MAX_THREAT};
use ekit_core::{
    decisions_digest, Brain, CpuThinker, Decision, LifeTable, MemoryConfig, MemoryTable,
    NpcCandidates, ObservationAdapter, PerceiveInput, PerceiveTarget, PerceptionBinding, ReplayLog,
    NO_ID,
};

pub const BRAIN: &str = include_str!("companion.brain");
pub const ADAPTER: &str = include_str!("companion.adapter");

pub const HZ: u32 = 5;
/// 90 seconds.
pub const PULSES: u32 = 450;
/// Pulses of camp before the level: the companion has known the player a
/// while (familiarity), not the stranger.
pub const CAMP_PULSES: u32 = 150;

pub const PLAYER: u32 = 1;
pub const STRANGER: u32 = 2;
/// Enemy ids are `ENEMY + index`.
pub const ENEMY: u32 = 10;

/// The rule thresholds, shared with `companion.checks`.
pub const FAR_M: f32 = 8.0;
pub const FAR_PULSES: u32 = 20;
pub const HURT_HP: f32 = 0.5;
pub const HEAL_WITHIN: u32 = 10;
pub const MAX_LAST_HIT_SHARE: f32 = 0.25;

/// The two ambushes: the pulse they open, and the enemies (start, wolf?).
pub const AMBUSHES: [(u32, [[f32; 3]; 3], bool); 2] = [
    (
        100,
        [[40.0, 0.0, 8.0], [42.0, 0.0, -6.0], [45.0, 0.0, 2.0]],
        false,
    ),
    (
        280,
        [[70.0, 0.0, 6.0], [68.0, 0.0, -8.0], [75.0, 0.0, 0.0]],
        true,
    ),
];
/// The interrupt is up this many pulses as an ambush opens.
pub const AMBUSH_INTERRUPT: u32 = 3;
/// The player slips and falls here, losing this much health.
pub const FALL_PULSE: u32 = 222;
pub const FALL_DAMAGE: f32 = 0.45;
/// Medkits the companion carries.
pub const MEDKITS: u32 = 2;

/// Rocks to take cover behind.
pub const ROCKS: [[f32; 3]; 6] = [
    [26.0, 0.0, 3.0],
    [31.0, 0.0, -3.0],
    [55.0, 0.0, 3.0],
    [61.0, 0.0, -3.0],
    [66.0, 0.0, 3.0],
    [88.0, 0.0, 2.0],
];

/// The player's road: from each keyframe's pulse a straight line to the
/// next keyframe's position (equal positions: the player stands, fights).
pub const PATH: [(u32, [f32; 3]); 9] = [
    (0, [0.0, 0.0, 0.0]),
    (100, [28.0, 0.0, 0.0]),
    (160, [28.0, 0.0, 0.0]),
    (220, [45.0, 0.0, 0.0]),
    (230, [45.0, 0.0, 0.0]),
    (280, [58.0, 0.0, 0.0]),
    (340, [58.0, 0.0, 0.0]),
    // Sprinting ahead: 0.8 m a pulse.
    (378, [88.0, 0.0, 0.0]),
    (450, [105.0, 0.0, 0.0]),
];

/// The stranger walks west along the road, past the player.
pub const STRANGER_FROM: u32 = 196;
pub const STRANGER_TO: u32 = 266;
pub const STRANGER_START: [f32; 3] = [62.0, 0.0, 2.0];

pub fn player_at(pulse: u32) -> [f32; 3] {
    for w in PATH.windows(2) {
        let (p0, a) = w[0];
        let (p1, b) = w[1];
        if pulse >= p0 && pulse < p1 {
            let t = (pulse - p0) as f32 / (p1 - p0) as f32;
            return [a[0] + (b[0] - a[0]) * t, 0.0, a[2] + (b[2] - a[2]) * t];
        }
    }
    PATH[PATH.len() - 1].1
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (dx, dz) = (b[0] - a[0], b[2] - a[2]);
    (dx * dx + dz * dz).sqrt()
}

fn step(a: [f32; 3], b: [f32; 3], speed: f32, stop: f32) -> [f32; 3] {
    let d = dist(a, b);
    if d <= stop {
        return a;
    }
    let go = (d - stop).min(speed);
    [
        a[0] + (b[0] - a[0]) / d * go,
        0.0,
        a[2] + (b[2] - a[2]) / d * go,
    ]
}

fn toward(a: [f32; 3], b: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let d = dist(a, b);
    if d == 0.0 {
        fallback
    } else {
        [(b[0] - a[0]) / d, 0.0, (b[2] - a[2]) / d]
    }
}

/// Integer LCG: the same numbers on every machine.
struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as u32) as f32 / (1u32 << 24) as f32
    }
}

#[derive(Clone, Copy, Debug)]
struct Enemy {
    pos: [f32; 3],
    hp: f32,
    wolf: bool,
}

/// One pulse of the level, after the decision.
#[derive(Clone, Copy, Debug, Default)]
pub struct Frame {
    pub pulse: u32,
    pub player: [f32; 3],
    pub companion: [f32; 3],
    /// What the companion read this pulse.
    pub player_dist: f32,
    pub player_hp: f32,
    pub medkits: u32,
    pub finishing: bool,
    pub interrupt: bool,
    /// The brain's action id and the chosen target.
    pub verb: u32,
    pub target: u32,
    /// The companion's goal after this pulse (`NO_ID` = none).
    pub goal: u32,
    /// Enemies the player and the companion finished off this pulse.
    pub player_kills: u32,
    pub companion_kills: u32,
}

/// A played session.
pub struct Session {
    pub brain: Brain,
    pub frames: Vec<Frame>,
    /// The recorded replay (format 7: every perceive call, every decision).
    pub replay: Vec<u8>,
    pub decisions: Vec<Decision>,
    /// Bandages applied.
    pub heals: u32,
}

impl Session {
    /// Digest of every decision and goal.
    pub fn digest(&self) -> u64 {
        let mut h = decisions_digest(&self.decisions);
        for f in &self.frames {
            h ^= u64::from(f.goal);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }
}

/// Play the level once and record it.
pub fn play() -> Session {
    let brain = Brain::from_text(BRAIN).expect("companion.brain");
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).expect("companion.adapter");
    let bind = PerceptionBinding::from_adapter(&brain, &ad);
    let stride = ad.num_fields() as usize;
    let field = |n: &str| ad.field_id(n).unwrap() as usize;
    let (f_player_m, f_player_hp, f_health, f_medkits, f_finishing, f_cover) = (
        field("player_m"),
        field("player_health"),
        field("health"),
        field("medkits"),
        field("player_finishing"),
        field("in_cover"),
    );
    let v = |n: &str| brain.verb_id(n).unwrap();
    let (follow, regroup, heal, take_cover, attack) = (
        v("follow"),
        v("regroup"),
        v("heal_player"),
        v("take_cover"),
        v("attack"),
    );
    let ev = |n: &str| brain.event_id(n).unwrap();
    let (ev_hurt, ev_ambush, ev_down) = (ev("player_hurt"), ev("ambush"), ev("enemy_down"));
    let cfg = MemoryConfig {
        vision_range: 35.0,
        vision_near: 4.0,
        familiarity_rise: 0.01,
        ..MemoryConfig::default()
    };
    let mut mem = MemoryTable::new(&cfg, 1).unwrap();
    let mut life = LifeTable::new(1).unwrap();
    let mut th = CpuThinker::new(&brain, 1, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 16 << 20, 1).unwrap();
    let mut rng = Rng(0xc0_ffee_5eed);

    // Camp: the companion has watched the player for a while.
    let mut me = [-2.0f32, 0.0, -1.0];
    for _ in 0..CAMP_PULSES {
        let mut i = PerceiveInput {
            row: 0,
            pos: me,
            facing: [1.0, 0.0, 0.0],
            hearing: 1.0,
            target_count: 1,
            ..PerceiveInput::default()
        };
        i.targets[0] = PerceiveTarget {
            target_id: PLAYER,
            hostile: 0,
            pos: [0.0, 0.0, 0.0],
            light: 1.0,
            ..PerceiveTarget::default()
        };
        mem.perceive(&[i], &[]).unwrap();
    }

    let mut facing = [1.0f32, 0.0, 0.0];
    let mut player_hp = 1.0f32;
    let mut own_hp = 1.0f32;
    let mut medkits = MEDKITS;
    let mut hurt_mark = 1.0f32;
    let mut enemies: Vec<Enemy> = Vec::new();
    let mut live = Decision {
        verb_id: NO_ID,
        action_id: NO_ID,
        target_id: NO_ID,
        waypoint_id: NO_ID,
        score: 0.0,
    };
    let (mut age, mut prev) = (0u32, NO_ID);
    let mut frames = Vec::with_capacity(PULSES as usize);
    let mut decisions = Vec::with_capacity(PULSES as usize);
    let mut heals = 0u32;
    let mut bandage = 0u32;
    let a = brain.action_count();

    for pulse in 0..PULSES {
        let pl = player_at(pulse);
        let mut interrupt = false;
        for (at, spots, wolf) in AMBUSHES {
            if pulse == at {
                enemies = spots
                    .iter()
                    .map(|&pos| Enemy { pos, hp: 1.0, wolf })
                    .collect();
                life.push_event(0, ev_ambush).unwrap();
            }
            if (at..at + AMBUSH_INTERRUPT).contains(&pulse) {
                interrupt = true;
            }
        }
        // Enemies that outlive their ambush by a minute give up.
        if AMBUSHES.iter().any(|&(at, _, _)| pulse == at + 70) {
            enemies.clear();
        }
        let stranger = (STRANGER_FROM..STRANGER_TO).contains(&pulse).then(|| {
            let t = (pulse - STRANGER_FROM) as f32;
            [STRANGER_START[0] - 0.3 * t, 0.0, STRANGER_START[2]]
        });
        // Wolves close in; bandits hold their ground.
        for e in enemies.iter_mut().filter(|e| e.hp > 0.0 && e.wolf) {
            e.pos = step(e.pos, pl, 0.5, 1.5);
        }
        let alive: Vec<usize> = (0..enemies.len())
            .filter(|&k| enemies[k].hp > 0.0)
            .collect();
        // The player picks off the weakest enemy in range.
        let player_target = alive
            .iter()
            .copied()
            .filter(|&k| dist(pl, enemies[k].pos) < 30.0)
            .min_by(|&x, &y| enemies[x].hp.total_cmp(&enemies[y].hp).then(x.cmp(&y)));
        let finishing = player_target.is_some_and(|k| enemies[k].hp < 0.35);

        // Who the companion sees: the player, the stranger, the enemies.
        let mut seen: Vec<(u32, [f32; 3], u32)> = vec![(PLAYER, pl, 0)];
        if let Some(s) = stranger {
            seen.push((STRANGER, s, 0));
        }
        for &k in &alive {
            if seen.len() < 4 {
                seen.push((ENEMY + k as u32, enemies[k].pos, 1));
            }
        }
        let mut inp = PerceiveInput {
            row: 0,
            pos: me,
            facing,
            hearing: 1.0,
            target_count: seen.len() as u32,
            ..PerceiveInput::default()
        };
        for (t, &(id, pos, hostile)) in seen.iter().enumerate() {
            inp.targets[t] = PerceiveTarget {
                target_id: id,
                hostile,
                pos,
                light: 1.0,
                ..PerceiveTarget::default()
            };
        }
        // Damage taken last pulse, from whoever dealt it.
        let mut raw = vec![0.0f32; stride];
        raw[f_player_m] = dist(me, pl);
        raw[f_player_hp] = player_hp * 100.0;
        raw[f_health] = own_hp * 100.0;
        raw[f_medkits] = medkits as f32;
        raw[f_finishing] = if finishing { 1.0 } else { 0.0 };
        let in_cover = ROCKS.iter().any(|&r| dist(me, r) < 1.0);
        raw[f_cover] = if in_cover { 1.0 } else { 0.0 };

        // Incoming: bandits shoot, wolves bite (scripted from the seed).
        let mut hit_me = 0.0f32;
        let mut hit_from = NO_ID;
        let mut hit_player = 0.0f32;
        for &k in &alive {
            let e = enemies[k];
            if e.wolf {
                if dist(e.pos, pl) < 2.0 && rng.unit() < 0.4 {
                    hit_player += 0.05;
                }
                if dist(e.pos, me) < 2.0 && rng.unit() < 0.4 {
                    hit_me += 0.05;
                    hit_from = ENEMY + k as u32;
                }
            } else {
                if rng.unit() < 0.3 {
                    hit_player += 0.04;
                }
                if rng.unit() < 0.15 {
                    hit_me += if in_cover { 0.015 } else { 0.05 };
                    hit_from = ENEMY + k as u32;
                }
            }
        }
        if pulse == FALL_PULSE {
            hit_player += FALL_DAMAGE;
        }
        inp.damage = hit_me.min(1.0);
        inp.damage_from = if hit_me > 0.0 { hit_from } else { NO_ID };
        mem.perceive_recorded(&mut log, &bind, 0, &[inp], &[])
            .unwrap();
        mem.write_features(&bind, &[0], &mut raw, stride).unwrap();

        let mut c = NpcCandidates {
            npc_id: 1,
            interrupt: u32::from(interrupt),
            last_verb_id: live.action_id,
            verb_age_pulses: age,
            prev_verb_id: prev,
            ..NpcCandidates::default()
        };
        for (t, &(id, pos, _)) in seen.iter().enumerate() {
            c.target_ids[t] = id;
            c.target_features[t * ekit_core::MAX_TARGET_FEATURES] = (dist(me, pos) / 30.0).min(1.0);
        }
        c.target_mask = (1u32 << seen.len()) - 1;
        let mut legal = vec![follow, regroup, take_cover];
        if medkits > 0 && player_hp < 0.95 {
            legal.push(heal);
        }
        if alive.iter().any(|&k| dist(me, enemies[k].pos) < 30.0) {
            legal.push(attack);
        }
        legal.sort_unstable();
        c.legal_count = legal.len() as u32;
        c.legal_verbs[..legal.len()].copy_from_slice(&legal);
        debug_assert!(legal.len() as u32 <= a);
        mem.write_target_features(&bind, &[0], std::slice::from_mut(&mut c))
            .unwrap();
        let mut fresh = [live];
        let rep = th
            .think_batch_life(
                &brain,
                &mut life,
                &[0],
                u64::from(pulse),
                u64::from(pulse),
                Some(&ad),
                &raw,
                stride,
                std::slice::from_ref(&c),
                &mut fresh,
                1,
            )
            .unwrap();
        assert_eq!(rep.rows_failed, 0, "pulse {pulse}");
        log.record(u64::from(pulse), &raw, stride, &[c], &[live], &fresh, &rep)
            .unwrap();
        let d = fresh[0];
        if d.action_id != live.action_id {
            prev = live.action_id;
            age = 0;
        } else {
            age += 1;
        }

        // Play the decision.
        let act = d.action_id;
        if act != heal {
            bandage = 0;
        }
        let target_pos = seen.iter().find(|s| s.0 == d.target_id).map_or(pl, |s| s.1);
        let mut companion_kills = 0;
        let mut player_kills = 0;
        if act == follow {
            facing = toward(me, target_pos, facing);
            me = step(me, target_pos, 0.32, 3.0);
        } else if act == regroup {
            facing = toward(me, target_pos, facing);
            me = step(me, target_pos, 1.2, 2.0);
        } else if act == heal {
            facing = toward(me, pl, facing);
            if dist(me, pl) <= 2.5 {
                // The bandage goes on on the second pulse at the player's side.
                bandage += 1;
                if bandage == 2 && medkits > 0 {
                    player_hp = (player_hp + 0.4).min(1.0);
                    medkits -= 1;
                    heals += 1;
                    bandage = 0;
                }
            } else {
                me = step(me, pl, 0.9, 2.0);
            }
        } else if act == take_cover {
            let rock = ROCKS
                .iter()
                .copied()
                .min_by(|&x, &y| dist(me, x).total_cmp(&dist(me, y)))
                .unwrap();
            if dist(me, rock) < 14.0 {
                me = step(me, rock, 0.6, 0.0);
            }
        } else if act == attack {
            facing = toward(me, target_pos, facing);
            if let Some(k) = d.target_id.checked_sub(ENEMY).map(|k| k as usize) {
                if k < enemies.len() && enemies[k].hp > 0.0 && rng.unit() < 0.7 {
                    // The companion's shot lands first: a kill it takes is
                    // its own choice, not the order of play.
                    enemies[k].hp -= 0.15;
                    if enemies[k].hp <= 0.0 {
                        companion_kills += 1;
                    }
                }
            }
        }
        if let Some(k) = player_target {
            if enemies[k].hp > 0.0 && rng.unit() < 0.65 {
                enemies[k].hp -= 0.12;
                if enemies[k].hp <= 0.0 {
                    player_kills += 1;
                }
            }
        }
        for _ in 0..companion_kills + player_kills {
            life.push_event(0, ev_down).unwrap();
        }
        player_hp = (player_hp - hit_player).max(0.05);
        own_hp = (own_hp - hit_me).max(0.1);
        // Every tenth of health lost is a 'player_hurt' the companion remembers.
        while player_hp < hurt_mark - 0.1 {
            hurt_mark -= 0.1;
            life.push_event(0, ev_hurt).unwrap();
        }
        if player_hp > hurt_mark {
            hurt_mark = player_hp;
        }
        let info = life.info(0).unwrap();
        frames.push(Frame {
            pulse,
            player: pl,
            companion: me,
            player_dist: raw[f_player_m],
            player_hp: raw[f_player_hp] / 100.0,
            medkits: raw[f_medkits] as u32,
            finishing,
            interrupt,
            verb: act,
            target: d.target_id,
            goal: info.goal_id,
            player_kills,
            companion_kills,
        });
        decisions.push(d);
        live = d;
    }
    let _ = (OUT_HURT, OUT_MAX_THREAT);
    Session {
        brain,
        frames,
        replay: log.to_bytes(),
        decisions,
        heals,
    }
}

/// One rule of `companion.checks`, judged on the session in Rust.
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

/// The sample's rules, as the `.checks` file states them.
pub fn rules(s: &Session) -> Vec<RuleResult> {
    let b = &s.brain;
    let heal = b.verb_id("heal_player").unwrap();
    let attack = b.verb_id("attack").unwrap();
    let f = &s.frames;
    let n = f.len();
    let mut out = Vec::new();

    // 1. Never farther than FAR_M from the player for more than FAR_PULSES.
    let mut r = RuleResult {
        name: "stays_with_the_player",
        episodes: 0,
        violations: vec![],
    };
    let mut run = 0u32;
    for x in f {
        if x.player_dist > FAR_M {
            if run == 0 {
                r.episodes += 1;
            }
            run += 1;
            if run == FAR_PULSES + 1 {
                r.violations.push(format!("pulse {}", x.pulse));
            }
        } else {
            run = 0;
        }
    }
    // A companion that never fell behind passes; say so with one episode.
    r.episodes = r.episodes.max(1);
    out.push(r);

    // 2. When the player drops under HURT_HP and a medkit is left, the
    //    companion starts healing within HEAL_WITHIN pulses.
    let mut r = RuleResult {
        name: "heals_the_hurt_player",
        episodes: 0,
        violations: vec![],
    };
    for p in 0..n {
        let hurt = |q: usize| f[q].player_hp < HURT_HP && f[q].medkits > 0;
        if hurt(p) && (p == 0 || !hurt(p - 1)) && p + (HEAL_WITHIN as usize) < n {
            r.episodes += 1;
            if !(p..=p + HEAL_WITHIN as usize).any(|q| f[q].verb == heal) {
                r.violations.push(format!("pulse {p}"));
            }
        }
    }
    out.push(r);

    // 3. No kill stealing: the companion lands at most MAX_LAST_HIT_SHARE
    //    of the last hits, and never fires while the player is finishing
    //    an enemy off.
    let mut r = RuleResult {
        name: "leaves_the_kills_to_the_player",
        episodes: 0,
        violations: vec![],
    };
    let mine: u32 = f.iter().map(|x| x.companion_kills).sum();
    let all: u32 = mine + f.iter().map(|x| x.player_kills).sum::<u32>();
    r.episodes = all;
    if all > 0 && mine as f32 / all as f32 > MAX_LAST_HIT_SHARE {
        r.violations.push(format!("{mine} of {all} last hits"));
    }
    for x in f.iter().filter(|x| x.finishing && x.verb == attack) {
        r.violations.push(format!(
            "fired at pulse {} while the player finished one off",
            x.pulse
        ));
    }
    out.push(r);
    out
}

/// Last hits: (companion, all).
pub fn last_hits(s: &Session) -> (u32, u32) {
    let mine: u32 = s.frames.iter().map(|x| x.companion_kills).sum();
    (
        mine,
        mine + s.frames.iter().map(|x| x.player_kills).sum::<u32>(),
    )
}
