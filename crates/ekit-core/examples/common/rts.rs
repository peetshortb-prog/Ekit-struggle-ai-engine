//! A synthetic RTS battle for the replay size and cost measurements
//! (`replay_size` example, `spec/replay-v13.md` appendix): `rows` units of
//! the sample role in squads of ten, each tick one `ekt_think`-style call's
//! rows. Deterministic (its own LCG), no clock.
//!
//! The realistic workload: each squad is idle (60 %), moving (25 %) or
//! fighting (15 %) and changes state with probability 1 % per tick. Idle
//! units have no targets and one fixed waypoint; moving units move every
//! tick, see 0 to 2 targets of a nearby squad and have two waypoints whose
//! costs change; fighting units see 2 to 6 units of the enemy squad, strafe
//! on every other tick, lose health and rounds, and one in 500 dies per tick
//! (the last row moves into its slot and a fresh unit is appended, so the
//! row count stays the same). Every row's `verb_age_pulses` counts ticks as
//! a game would. Unused slots are 0, as `EktNpcCandidates` zero-initialised.
//!
//! The worst case: every slot of every row used (32 targets, 8 waypoints,
//! 64 legal verbs, 4 features per target) and every value new every tick.

use ekit_core::{Decision, NpcCandidates};

pub struct Rts {
    pub rows: usize,
    worst: bool,
    actions: u32,
    rng: u64,
    tick: u64,
    next_id: u32,
    units: Vec<Unit>,
    squads: Vec<Squad>,
    /// This tick's raw rows (`FIELDS` floats each) and candidate rows.
    pub raw: Vec<f32>,
    pub npcs: Vec<NpcCandidates>,
}

/// The sample role's adapter fields: health, rounds, cover_m, danger,
/// objective.
pub const FIELDS: usize = 5;

#[derive(Clone)]
struct Unit {
    id: u32,
    squad: usize,
    x: f32,
    y: f32,
    hp: f32,
    rounds: f32,
    verb: u32,
    verb_age: u32,
}

#[derive(Clone, Copy)]
struct Squad {
    /// 0 idle, 1 moving, 2 fighting.
    state: u8,
    vx: f32,
    vy: f32,
    enemy: usize,
}

impl Rts {
    pub fn new(rows: usize, actions: u32, seed: u64, worst: bool) -> Self {
        let mut s = Self {
            rows,
            worst,
            actions,
            rng: seed,
            tick: 0,
            next_id: 1000,
            units: Vec::with_capacity(rows),
            squads: Vec::new(),
            raw: vec![0.0; rows * FIELDS],
            npcs: vec![NpcCandidates::default(); rows],
        };
        let n_squads = rows.div_ceil(10);
        for q in 0..n_squads {
            let st = s.pick_state();
            let sq = s.new_squad(q, st, n_squads);
            s.squads.push(sq);
        }
        for r in 0..rows {
            let u = s.new_unit(r / 10);
            s.units.push(u);
        }
        s
    }

    fn next(&mut self) -> u32 {
        self.rng = self
            .rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.rng >> 33) as u32
    }

    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * (self.next() % 100_000) as f32 / 100_000.0
    }

    fn chance(&mut self, p: f32) -> bool {
        self.f(0.0, 1.0) < p
    }

    fn pick_state(&mut self) -> u8 {
        let x = self.f(0.0, 1.0);
        if x < 0.60 {
            0
        } else if x < 0.85 {
            1
        } else {
            2
        }
    }

    fn new_squad(&mut self, q: usize, state: u8, n: usize) -> Squad {
        // Squads alternate teams; an enemy is a squad of the other parity.
        let k = (self.next() as usize % n.max(2)) | 1;
        Squad {
            state,
            vx: self.f(-1.5, 1.5),
            vy: self.f(-1.5, 1.5),
            enemy: (q + k) % n,
        }
    }

    fn new_unit(&mut self, squad: usize) -> Unit {
        let id = self.next_id;
        self.next_id += 1;
        let (cx, cy) = ((squad % 100) as f32 * 40.0, (squad / 100) as f32 * 40.0);
        Unit {
            id,
            squad,
            x: cx + self.f(0.0, 20.0),
            y: cy + self.f(0.0, 20.0),
            hp: 100.0,
            rounds: 10.0,
            verb: 0,
            verb_age: 0,
        }
    }

    /// Advance one tick (`last`: the decisions of the previous tick, one
    /// per row) and fill `raw` and `npcs`.
    pub fn step(&mut self, last: &[Decision]) {
        self.tick += 1;
        if self.worst {
            self.step_worst();
            return;
        }
        let n = self.squads.len();
        for q in 0..n {
            if self.chance(0.01) {
                let st = self.pick_state();
                let sq = self.new_squad(q, st, n);
                self.squads[q] = sq;
            }
        }
        for r in 0..self.rows {
            let d = last.get(r).copied().unwrap_or_default();
            let u = &mut self.units[r];
            if d.action_id == u.verb {
                u.verb_age += 1;
            } else {
                u.verb = d.action_id;
                u.verb_age = 0;
            }
        }
        // Deaths in fights: the last row moves into the dead one's slot,
        // a fresh unit is appended.
        let mut r = 0;
        while r < self.rows {
            let sq = self.squads[self.units[r].squad];
            if sq.state == 2 && self.chance(0.002) {
                let squad = self.units[r].squad;
                self.units.swap_remove(r);
                let u = self.new_unit(squad);
                self.units.push(u);
            }
            r += 1;
        }
        for r in 0..self.rows {
            let sq = self.squads[self.units[r].squad];
            match sq.state {
                1 => {
                    self.units[r].x += sq.vx;
                    self.units[r].y += sq.vy;
                }
                2 => {
                    if self.tick.is_multiple_of(2) {
                        let (dx, dy) = (self.f(-0.3, 0.3), self.f(-0.3, 0.3));
                        self.units[r].x += dx;
                        self.units[r].y += dy;
                    }
                    if self.chance(0.3) {
                        let hit = self.f(0.0, 2.0);
                        self.units[r].hp = (self.units[r].hp - hit).max(1.0);
                    }
                    if self.chance(0.2) {
                        let u = &mut self.units[r];
                        u.rounds = if u.rounds <= 1.0 {
                            10.0
                        } else {
                            u.rounds - 1.0
                        };
                    }
                }
                _ => {}
            }
        }
        for r in 0..self.rows {
            self.fill_row(r);
        }
    }

    fn fill_row(&mut self, r: usize) {
        let u = self.units[r].clone();
        let sq = self.squads[u.squad];
        let enemy_first = sq.enemy * 10;
        let n_targets = match sq.state {
            2 => 2 + (u.id as usize % 5),
            1 => u.id as usize % 3,
            _ => 0,
        };
        let mut c = NpcCandidates {
            npc_id: u.id,
            interrupt: u32::from(u.hp < 20.0),
            style_id: u.id % 2,
            last_verb_id: u.verb,
            verb_age_pulses: u.verb_age,
            legal_count: self.actions - (u.id % 2),
            ..NpcCandidates::default()
        };
        for v in 0..c.legal_count {
            c.legal_verbs[v as usize] = v;
        }
        let mut danger = 0.0f32;
        for t in 0..n_targets {
            let e = &self.units[(enemy_first + t).min(self.rows - 1)];
            let (dx, dy) = (e.x - u.x, e.y - u.y);
            let dist = (dx * dx + dy * dy).sqrt();
            c.target_ids[t] = e.id;
            c.target_scores[t] = 1.0 / (1.0 + dist * 0.01);
            c.target_features[t * 4] = dist * 0.01;
            c.target_features[t * 4 + 1] = e.hp * 0.01;
            danger += e.hp * 0.002;
        }
        c.target_mask = (1u32 << n_targets) - 1;
        let n_way = if sq.state == 1 { 2 } else { 1 };
        for w in 0..n_way {
            let (wx, wy) = (
                (u.squad % 100) as f32 * 40.0 + 100.0 * w as f32,
                (u.squad / 100) as f32 * 40.0 + 50.0,
            );
            c.waypoint_ids[w] = 50 + u.squad as u32 * 4 + w as u32;
            c.waypoint_costs[w] = ((wx - u.x).abs() + (wy - u.y).abs()) * 0.01;
        }
        c.waypoint_mask = (1u32 << n_way) - 1;
        self.npcs[r] = c;
        let row = &mut self.raw[r * FIELDS..(r + 1) * FIELDS];
        row[0] = u.hp;
        row[1] = u.rounds;
        row[2] = (u.x * 0.37).rem_euclid(10.0);
        row[3] = danger;
        row[4] = ((u.x * u.x + u.y * u.y).sqrt() * 0.001).min(1.0);
    }

    fn step_worst(&mut self) {
        for r in 0..self.rows {
            let mut c = NpcCandidates {
                npc_id: self.next(),
                interrupt: self.next() & 1,
                trace_sample: 0,
                goal_id: self.next(),
                plan_step: self.next(),
                goal_age_pulses: self.next(),
                style_id: self.next() % 2,
                last_verb_id: self.next() % self.actions,
                target_mask: u32::MAX,
                waypoint_mask: 0xff,
                legal_count: 64,
                verb_age_pulses: self.next(),
                prev_verb_id: self.next(),
                variety_seed: self.next(),
                ..NpcCandidates::default()
            };
            for t in 0..32 {
                c.target_ids[t] = self.next();
                c.target_scores[t] = self.f(-1.0, 1.0);
            }
            for x in c.target_features.iter_mut() {
                *x = self.f(0.0, 100.0);
            }
            for w in 0..8 {
                c.waypoint_ids[w] = self.next();
                c.waypoint_costs[w] = self.f(0.0, 100.0);
            }
            for v in c.legal_verbs.iter_mut() {
                *v = self.next() % self.actions;
            }
            self.npcs[r] = c;
            for k in 0..FIELDS {
                self.raw[r * FIELDS + k] = self.f(0.0, 100.0);
            }
        }
    }
}
