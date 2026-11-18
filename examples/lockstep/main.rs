//! Fatelock lockstep demo: N peers, one deterministic battle, zero desyncs.
//!
//! Every peer (a thread here, a machine in a game) runs the same toy battle:
//! 200 units in two teams, integer physics, and Fatelock deciding every unit
//! every tick (`examples/sample_role.brain`: goals, plans, interrupts and
//! styles, with a `LifeTable` per peer). Peers exchange **only player
//! inputs** (a scripted command stream: rally point and stance per player),
//! never AI state, and each tick's message carries the sender's AI state hash
//! of the previous tick (`ekit_core::decisions_hash` chained with
//! `LifeTable::state_hash`) so every peer checks every other peer.
//!
//! ```text
//! cargo run --release -p ekit-core --example lockstep -- [options]
//!   (default)            lockstep, all peers the same build: expect 0 desyncs
//!   --perturb [T]        peer N-1 receives player 0's input for tick T
//!                        (default 5000) off by 1 cm: the demo must detect the
//!                        desync at exactly tick T and name the first NPC
//!   --rollback           rollback netcode: no input delay, simulated latency,
//!                        remote inputs predicted, re-simulated from snapshots
//!                        when the real one differs; the final decisions must
//!                        equal the plain run's bit for bit
//!   --cross-platform F   write the per-tick hash log to F (diff two OSes)
//!   --peers N (4)  --units N (200)  --ticks N (10000)  --quiet
//! ```
//!
//! Exit status: 0 the claim held (no desync; or, with `--perturb`, the
//! desync found at exactly T; or, with `--rollback`, every re-simulated tick
//! equal to the plain run), 1 it did not, 2 bad arguments. The last line is a
//! machine-readable `EKIT-LOCKSTEP v1` summary. See `docs/lockstep.md`.

use std::collections::VecDeque;
use std::sync::mpsc;
use std::time::Instant;

use ekit_core::{
    decisions_hash, Brain, CpuThinker, Decision, LifeTable, NpcCandidates, ObservationAdapter,
    ResidentInfo, MAX_TARGETS, MAX_TARGET_FEATURES, NO_ID,
};

const BRAIN: &str = include_str!("../sample_role.brain");
const ADAPTER: &str = include_str!("../sample_role.adapter");

/// Map side, in centimetres.
const MAP: i32 = 20_000;
/// Lockstep input delay: a player's command for tick `t` is sent at `t - D`.
const INPUT_DELAY: u32 = 2;
/// Rollback: most ticks a remote input can be late.
const MAX_LATENCY: u32 = 6;
/// Rollback: saved snapshots (enough to go back `MAX_LATENCY` ticks).
const RING: usize = MAX_LATENCY as usize + 2;
/// Targets nominated per unit (the nearest living enemies).
const TARGETS: usize = 4;
const _: () = assert!(TARGETS <= MAX_TARGETS);
const COVER: [(i32, i32); 6] = [
    (5_000, 4_000),
    (5_000, 16_000),
    (10_000, 10_000),
    (15_000, 4_000),
    (15_000, 16_000),
    (10_000, 2_000),
];

// ---------------------------------------------------------------- inputs --

/// One player's command for one tick: where its squad rallies, and how.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Input {
    rally_x: i32,
    rally_y: i32,
    /// 0 steady, 1 aggressive (the brain's styles).
    stance: u32,
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The scripted input stream: player `p`'s command at tick `t`. A player
/// changes orders every 9 to 25 ticks, which a rollback peer cannot predict.
fn script(p: u32, t: u32) -> Input {
    let period = 9 + (splitmix(u64::from(p)) % 17) as u32;
    let r = splitmix(u64::from(p) << 32 | u64::from(t / period));
    Input {
        rally_x: (r % MAP as u64) as i32,
        rally_y: ((r >> 20) % MAP as u64) as i32,
        stance: ((r >> 40) & 1) as u32,
    }
}

// ----------------------------------------------------------------- world --

#[derive(Clone, Debug, PartialEq)]
struct Unit {
    x: i32,
    y: i32,
    hp: i32,
    ammo: i32,
    cool: i32,
    /// Ticks until respawn; 0 = alive.
    dead_for: i32,
    last_verb: u32,
    prev_verb: u32,
    verb_age: u32,
}

/// The game's own state (positions, health, verb clocks). The AI's state is
/// the `LifeTable` and the decisions buffer, kept beside it.
#[derive(Clone, Debug, PartialEq)]
struct World {
    tick: u32,
    players: u32,
    units: Vec<Unit>,
    orders: Vec<Input>,
    kills: [u32; 2],
}

fn team(players: u32, unit: usize) -> usize {
    (unit as u32 % players % 2) as usize
}

fn spawn(players: u32, i: usize) -> Unit {
    let t = team(players, i);
    Unit {
        x: if t == 0 { 1_000 } else { MAP - 1_000 },
        y: 500 + (i as i32 * 97) % (MAP - 1_000),
        hp: 100,
        ammo: 10,
        cool: 0,
        dead_for: 0,
        last_verb: NO_ID,
        prev_verb: NO_ID,
        verb_age: 0,
    }
}

impl World {
    fn new(players: u32, units: usize) -> Self {
        Self {
            tick: 0,
            players,
            units: (0..units).map(|i| spawn(players, i)).collect(),
            orders: (0..players).map(|p| script(p, 0)).collect(),
            kills: [0; 2],
        }
    }
}

fn dist2(ax: i32, ay: i32, bx: i32, by: i32) -> i64 {
    let (dx, dy) = (i64::from(bx - ax), i64::from(by - ay));
    dx * dx + dy * dy
}

/// Integer square root (floor), deterministic everywhere.
fn isqrt(v: i64) -> i64 {
    if v <= 0 {
        return 0;
    }
    let mut x = (v as f64).sqrt() as i64;
    while x * x > v {
        x -= 1;
    }
    while (x + 1) * (x + 1) <= v {
        x += 1;
    }
    x
}

/// Move `u` up to `speed` cm toward (`tx`, `ty`) (away when `speed < 0`).
fn step_toward(u: &mut Unit, tx: i32, ty: i32, speed: i32) {
    let (dx, dy) = (i64::from(tx - u.x), i64::from(ty - u.y));
    let len = isqrt(dx * dx + dy * dy);
    if len == 0 {
        return;
    }
    let s = i64::from(speed).min(len);
    u.x = (i64::from(u.x) + dx * s / len).clamp(0, i64::from(MAP)) as i32;
    u.y = (i64::from(u.y) + dy * s / len).clamp(0, i64::from(MAP)) as i32;
}

fn nearest_cover(x: i32, y: i32) -> (i32, i32) {
    *COVER
        .iter()
        .min_by_key(|c| dist2(x, y, c.0, c.1))
        .expect("cover points")
}

// -------------------------------------------------------------------- AI --

/// The brain's verbs and styles by name, looked up once.
#[derive(Clone, Copy)]
struct Verbs {
    hold: u32,
    advance: u32,
    flank: u32,
    flee: u32,
}

/// Everything Ekit needs on one peer. `life` and `decisions` are AI state
/// (snapshot them for rollback); the thinker, candidates and raw rows are
/// scratch, rebuilt every tick.
struct Ai {
    brain: Brain,
    adapter: ObservationAdapter,
    thinker: CpuThinker,
    verbs: Verbs,
    fields: [usize; 5],
    life: LifeTable,
    decisions: Vec<Decision>,
    residents: Vec<u32>,
    cands: Vec<NpcCandidates>,
    raw: Vec<f32>,
}

const NO_DECISION: Decision = Decision {
    verb_id: NO_ID,
    action_id: NO_ID,
    target_id: NO_ID,
    waypoint_id: NO_ID,
    score: 0.0,
};

impl Ai {
    fn new(units: usize) -> Self {
        let brain = Brain::from_text(BRAIN).expect("sample_role.brain");
        let adapter = ObservationAdapter::from_text(ADAPTER, &brain).expect("sample_role.adapter");
        let thinker = CpuThinker::new(&brain, units as u32, 0).expect("thinker");
        let v = |n: &str| brain.verb_id(n).expect("verb");
        let verbs = Verbs {
            hold: v("hold_cover"),
            advance: v("advance"),
            flank: v("flank"),
            flee: v("flee"),
        };
        let f = |n: &str| adapter.field_id(n).expect("field") as usize;
        let fields = [
            f("health"),
            f("rounds"),
            f("cover_m"),
            f("danger"),
            f("objective"),
        ];
        let stride = adapter.num_fields() as usize;
        Self {
            life: LifeTable::new(units as u32).expect("life"),
            decisions: vec![NO_DECISION; units],
            residents: (0..units as u32).collect(),
            cands: vec![NpcCandidates::default(); units],
            raw: vec![0.0; units * stride],
            brain,
            adapter,
            thinker,
            verbs,
            fields,
        }
    }

    /// This tick's AI state hash: the decisions, then the life table.
    fn hash(&self, tick: u32) -> u64 {
        self.life
            .state_hash(decisions_hash(&self.decisions, u64::from(tick)))
    }
}

/// The saved state for rollback: the game's state plus Ekit's per-NPC state.
struct Snapshot {
    world: World,
    life: LifeTable,
    decisions: Vec<Decision>,
}

impl Snapshot {
    fn take(world: &World, ai: &Ai) -> Self {
        Self {
            world: world.clone(),
            life: ai.life.clone(),
            decisions: ai.decisions.clone(),
        }
    }

    fn save(&mut self, world: &World, ai: &Ai) {
        self.world.clone_from(world);
        self.life.copy_from(&ai.life).expect("same size");
        self.decisions.copy_from_slice(&ai.decisions);
    }

    fn restore(&self, world: &mut World, ai: &mut Ai) {
        world.clone_from(&self.world);
        ai.life.copy_from(&self.life).expect("same size");
        ai.decisions.copy_from_slice(&self.decisions);
    }
}

/// Simulate one tick with every player's input; return the tick's AI hash.
fn simulate(world: &mut World, ai: &mut Ai, inputs: &[Input]) -> u64 {
    let tick = world.tick;
    world.orders.copy_from_slice(inputs);
    let n = world.units.len();
    let stride = ai.adapter.num_fields() as usize;
    let vb = ai.verbs;

    // 1. Observations and candidates (AI input), from the world as it is.
    let mut near: Vec<(i64, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let u = &world.units[i];
        let c = &mut ai.cands[i];
        *c = NpcCandidates {
            npc_id: i as u32,
            last_verb_id: u.last_verb,
            prev_verb_id: u.prev_verb,
            verb_age_pulses: u.verb_age,
            ..NpcCandidates::default()
        };
        let row = &mut ai.raw[i * stride..][..stride];
        row.fill(f32::NAN);
        if u.dead_for > 0 {
            continue; // legal_count 0: keeps its last decision, life untouched
        }
        let my_team = team(world.players, i);
        let order = world.orders[i % world.players as usize];
        near.clear();
        let mut danger = 0u32;
        for (j, e) in world.units.iter().enumerate() {
            if e.dead_for > 0 || team(world.players, j) == my_team {
                continue;
            }
            let d = dist2(u.x, u.y, e.x, e.y);
            if d <= 3_000 * 3_000 {
                danger += 1;
            }
            near.push((d, j));
        }
        // The TARGETS nearest, by (distance, unit): unique keys, so the same
        // set and order on every machine.
        if near.len() > TARGETS {
            near.select_nth_unstable(TARGETS - 1);
            near.truncate(TARGETS);
        }
        near.sort_unstable();
        for (t, &(d, j)) in near.iter().take(TARGETS).enumerate() {
            c.target_ids[t] = j as u32;
            c.target_mask |= 1 << t;
            let tf = &mut c.target_features[t * MAX_TARGET_FEATURES..][..MAX_TARGET_FEATURES];
            tf[0] = (d as f32).sqrt() / 1_000.0;
            tf[1] = world.units[j].hp as f32 / 100.0;
        }
        let (cx, cy) = nearest_cover(u.x, u.y);
        let rally = (dist2(u.x, u.y, order.rally_x, order.rally_y) as f32).sqrt();
        row[ai.fields[0]] = u.hp as f32;
        row[ai.fields[1]] = u.ammo as f32;
        row[ai.fields[2]] = (dist2(u.x, u.y, cx, cy) as f32).sqrt() / 1_000.0;
        row[ai.fields[3]] = danger as f32 / 5.0;
        row[ai.fields[4]] = 1.0 - rally.min(MAP as f32) / MAP as f32;
        let mut legal = 0;
        let mut allow = |v: u32| {
            c.legal_verbs[legal] = v;
            legal += 1;
        };
        allow(vb.hold);
        allow(vb.flee);
        if c.target_mask != 0 {
            allow(vb.advance);
            if u.ammo > 0 {
                allow(vb.flank);
            }
        }
        c.legal_count = legal as u32;
        c.interrupt = u32::from(u.hp < 35);
        c.style_id = order.stance;
    }

    // 2. Ekit decides every unit (deterministic, same bits on every machine).
    ai.thinker
        .think_batch_life(
            &ai.brain,
            &mut ai.life,
            &ai.residents,
            u64::from(tick),
            u64::from(tick),
            Some(&ai.adapter),
            &ai.raw,
            stride,
            &ai.cands,
            &mut ai.decisions,
            n as u32,
        )
        .expect("think");

    // 3. Apply decisions: integer movement and fire, in unit order.
    let mut damage = vec![0i32; n];
    for i in 0..n {
        if world.units[i].dead_for > 0 {
            continue;
        }
        let d = ai.decisions[i];
        let order = world.orders[i % world.players as usize];
        let target = (d.target_id != NO_ID)
            .then_some(d.target_id as usize)
            .filter(|&j| j < n && world.units[j].dead_for == 0);
        let (tx, ty) = target.map_or((order.rally_x, order.rally_y), |j| {
            (world.units[j].x, world.units[j].y)
        });
        let mut fire = false;
        let u = &mut world.units[i];
        if d.action_id == vb.hold {
            let (cx, cy) = nearest_cover(u.x, u.y);
            step_toward(u, cx, cy, 60);
            if dist2(u.x, u.y, cx, cy) < 300 * 300 && tick.is_multiple_of(3) {
                u.ammo = (u.ammo + 1).min(10);
                u.hp = (u.hp + 2).min(100);
            }
        } else if d.action_id == vb.advance {
            if dist2(u.x, u.y, tx, ty) > 1_200 * 1_200 {
                step_toward(u, tx, ty, 80);
            }
            fire = true;
        } else if d.action_id == vb.flank {
            let side = if i.is_multiple_of(2) { 1 } else { -1 };
            // Close in at an angle: aim beside the target, not at it.
            let (px, py) = (tx - side * (ty - u.y) / 2, ty + side * (tx - u.x) / 2);
            step_toward(u, px, py, 80);
            fire = true;
        } else if d.action_id == vb.flee {
            step_toward(u, tx, ty, -100); // away from the threat
            if dist2(u.x, u.y, tx, ty) > 3_000 * 3_000 && tick.is_multiple_of(2) {
                u.hp = (u.hp + 1).min(100);
            }
        }
        if fire && u.cool == 0 && u.ammo > 0 {
            if let Some(j) = target {
                let (ux, uy) = (u.x, u.y);
                let e = &world.units[j];
                if dist2(ux, uy, e.x, e.y) <= 1_500 * 1_500 {
                    damage[j] += 7 + (i as i32 % 3);
                    let u = &mut world.units[i];
                    u.ammo -= 1;
                    u.cool = 3;
                }
            }
        }
        let u = &mut world.units[i];
        u.cool = (u.cool - 1).max(0);
        if d.action_id != NO_ID && d.action_id != u.last_verb {
            u.prev_verb = u.last_verb;
            u.last_verb = d.action_id;
            u.verb_age = 0;
        } else {
            u.verb_age = u.verb_age.saturating_add(1);
        }
    }

    // 4. Damage, deaths and respawns.
    for (i, &dmg) in damage.iter().enumerate() {
        let players = world.players;
        let u = &mut world.units[i];
        if u.dead_for > 0 {
            u.dead_for -= 1;
            if u.dead_for == 0 {
                *u = spawn(players, i);
                ai.life.clear(i as u32).expect("resident");
            }
            continue;
        }
        u.hp -= dmg;
        if u.hp <= 0 {
            u.hp = 0;
            u.dead_for = 40;
            world.kills[1 - team(players, i)] += 1;
        }
    }
    world.tick += 1;
    ai.hash(tick)
}

// ----------------------------------------------------------------- peers --

/// A desync dump: what a peer decided on the tick the hashes disagreed.
struct Dump {
    hash: u64,
    decisions: Vec<Decision>,
    life: Vec<ResidentInfo>,
}

enum Msg {
    /// The lockstep message: the sender's input for `tick + INPUT_DELAY` and
    /// its AI hash of `tick - 1`.
    Tick {
        from: usize,
        tick: u32,
        input: Input,
        hash_prev: u64,
    },
    /// Sent by every peer once a desync was found (debug, not gameplay).
    Dump { from: usize, dump: Dump },
    /// The rollback message: the sender's input for `tick`, arriving at the
    /// receiver's tick `deliver_at` (simulated latency).
    Late {
        from: usize,
        tick: u32,
        deliver_at: u32,
        input: Input,
    },
}

struct Links {
    me: usize,
    rx: mpsc::Receiver<Msg>,
    tx: Vec<Option<mpsc::Sender<Msg>>>,
    /// Messages that came early, per sender, in order.
    early: Vec<VecDeque<Msg>>,
}

impl Links {
    fn mesh(peers: usize) -> Vec<Links> {
        let (txs, rxs): (Vec<_>, Vec<_>) = (0..peers).map(|_| mpsc::channel()).unzip();
        rxs.into_iter()
            .enumerate()
            .map(|(me, rx)| Links {
                me,
                rx,
                tx: (0..peers)
                    .map(|q| (q != me).then(|| txs[q].clone()))
                    .collect(),
                early: (0..peers).map(|_| VecDeque::new()).collect(),
            })
            .collect()
    }

    fn send(&self, to: usize, m: Msg) {
        if let Some(t) = &self.tx[to] {
            let _ = t.send(m);
        }
    }

    /// The next message from `from` (in the order it sent them).
    fn recv_from(&mut self, from: usize) -> Msg {
        if let Some(m) = self.early[from].pop_front() {
            return m;
        }
        loop {
            let m = self.rx.recv().expect("peer hung up");
            let f = match &m {
                Msg::Tick { from, .. } | Msg::Dump { from, .. } | Msg::Late { from, .. } => *from,
            };
            if f == from {
                return m;
            }
            self.early[f].push_back(m);
        }
    }
}

struct Opts {
    peers: usize,
    units: usize,
    ticks: u32,
    perturb: Option<u32>,
    rollback: bool,
    log: Option<String>,
    quiet: bool,
}

/// What one lockstep peer saw.
struct LockstepResult {
    hashes: Vec<u64>,
    /// (tick, every peer's hash and dump) of the first desync.
    desync: Option<(u32, Vec<Dump>)>,
    final_world: World,
}

fn lockstep_peer(mut net: Links, o: &Opts) -> LockstepResult {
    let p = net.me;
    let players = o.peers as u32;
    let mut world = World::new(players, o.units);
    let mut ai = Ai::new(o.units);
    let horizon = (o.ticks + INPUT_DELAY) as usize;
    // known[player][tick]: the setup fixes the first INPUT_DELAY ticks.
    let mut known: Vec<Vec<Option<Input>>> = (0..players)
        .map(|q| {
            (0..horizon)
                .map(|t| (t < INPUT_DELAY as usize).then(|| script(q, t as u32)))
                .collect()
        })
        .collect();
    let mut hashes = Vec::with_capacity(o.ticks as usize);
    let mut inputs = vec![script(0, 0); o.peers];
    for t in 0..o.ticks {
        let ahead = t + INPUT_DELAY;
        let mine = script(p as u32, ahead);
        if (ahead as usize) < horizon {
            known[p][ahead as usize] = Some(mine);
        }
        let hash_prev = if t > 0 { hashes[t as usize - 1] } else { 0 };
        for q in 0..o.peers {
            net.send(
                q,
                Msg::Tick {
                    from: p,
                    tick: t,
                    input: mine,
                    hash_prev,
                },
            );
        }
        let mut desync = false;
        for q in (0..o.peers).filter(|&q| q != p) {
            let Msg::Tick {
                tick,
                mut input,
                hash_prev: theirs,
                ..
            } = net.recv_from(q)
            else {
                unreachable!("lockstep peers send Tick until a desync");
            };
            assert_eq!(tick, t, "lockstep order");
            // The deliberate bug: the last peer misreads one input by 1 cm.
            if o.perturb == Some(ahead) && p == o.peers - 1 && q == 0 {
                input.rally_x += 1;
            }
            if (ahead as usize) < horizon {
                known[q][ahead as usize] = Some(input);
            }
            desync |= t > 0 && theirs != hash_prev;
        }
        if desync {
            // Every peer saw the same hashes, so every peer stops here.
            let bad = t - 1;
            let dump = Dump {
                hash: hash_prev,
                decisions: ai.decisions.clone(),
                life: (0..o.units as u32)
                    .map(|r| ai.life.info(r).expect("resident"))
                    .collect(),
            };
            for q in (0..o.peers).filter(|&q| q != p) {
                net.send(
                    q,
                    Msg::Dump {
                        from: p,
                        dump: Dump {
                            hash: dump.hash,
                            decisions: dump.decisions.clone(),
                            life: dump.life.clone(),
                        },
                    },
                );
            }
            let mut all = Vec::with_capacity(o.peers);
            for q in 0..o.peers {
                if q == p {
                    all.push(Dump {
                        hash: dump.hash,
                        decisions: dump.decisions.clone(),
                        life: dump.life.clone(),
                    });
                    continue;
                }
                match net.recv_from(q) {
                    Msg::Dump { dump, .. } => all.push(dump),
                    _ => unreachable!("dump expected"),
                }
            }
            return LockstepResult {
                hashes,
                desync: Some((bad, all)),
                final_world: world,
            };
        }
        for (q, slot) in inputs.iter_mut().enumerate() {
            *slot = known[q][t as usize].expect("lockstep has every input");
        }
        hashes.push(simulate(&mut world, &mut ai, &inputs));
        if !o.quiet && p == 0 && (t + 1).is_multiple_of(2_500) {
            report_progress(&world, &ai, t, hashes[t as usize]);
        }
    }
    LockstepResult {
        hashes,
        desync: None,
        final_world: world,
    }
}

fn report_progress(world: &World, ai: &Ai, t: u32, h: u64) {
    let alive = world.units.iter().filter(|u| u.dead_for == 0).count();
    let mut verbs = [0u32; 4];
    for (u, d) in world.units.iter().zip(&ai.decisions) {
        if u.dead_for == 0 && (d.action_id as usize) < 4 {
            verbs[d.action_id as usize] += 1;
        }
    }
    let names = ai.brain.action_names();
    let mix: Vec<String> = names
        .iter()
        .zip(verbs)
        .map(|(n, c)| format!("{n} {c}"))
        .collect();
    println!(
        "  tick {:>6}  hash {h:#018x}  alive {alive:>3}/{}  kills {}:{}  [{}]",
        t,
        world.units.len(),
        world.kills[0],
        world.kills[1],
        mix.join(", ")
    );
}

/// What one rollback peer saw.
struct RollbackResult {
    hashes: Vec<u64>,
    decisions: Vec<Decision>,
    rollbacks: u32,
    resimulated: u64,
    deepest: u32,
    mispredicted_ticks: u64,
    final_world: World,
}

fn latency(from: usize, to: usize, tick: u32) -> u32 {
    (splitmix((from as u64) << 40 ^ (to as u64) << 32 ^ u64::from(tick))
        % u64::from(MAX_LATENCY + 1)) as u32
}

fn rollback_peer(mut net: Links, o: &Opts) -> RollbackResult {
    let p = net.me;
    let players = o.peers as u32;
    let n_ticks = o.ticks as usize;
    let mut world = World::new(players, o.units);
    let mut ai = Ai::new(o.units);
    let mut confirmed: Vec<Vec<Option<Input>>> = vec![vec![None; n_ticks]; o.peers];
    let mut used: Vec<Vec<Input>> = vec![vec![script(0, 0); n_ticks]; o.peers];
    let mut pending: Vec<VecDeque<(u32, u32, Input)>> = vec![VecDeque::new(); o.peers];
    let mut received_upto = vec![0u32; o.peers]; // ticks 0..received_upto[q] received
    let mut ring: Vec<Snapshot> = (0..RING).map(|_| Snapshot::take(&world, &ai)).collect();
    let mut hashes = vec![0u64; n_ticks];
    let mut log = vec![NO_DECISION; n_ticks * o.units];
    let mut inputs = vec![script(0, 0); o.peers];
    let (mut rollbacks, mut resimulated, mut deepest, mut mispredicted) = (0u32, 0u64, 0u32, 0u64);

    // Input for player `q` at tick `t`: confirmed, else the last confirmed
    // one before it (the usual prediction), else the setup's.
    let predict = |confirmed: &Vec<Vec<Option<Input>>>, q: usize, t: usize| -> Input {
        confirmed[q][..=t]
            .iter()
            .rev()
            .flatten()
            .next()
            .copied()
            .unwrap_or_else(|| script(q as u32, 0))
    };
    let mut sim = |world: &mut World,
                   ai: &mut Ai,
                   ring: &mut Vec<Snapshot>,
                   confirmed: &Vec<Vec<Option<Input>>>,
                   used: &mut Vec<Vec<Input>>,
                   inputs: &mut Vec<Input>,
                   t: usize| {
        ring[t % RING].save(world, ai);
        for q in 0..inputs.len() {
            inputs[q] = predict(confirmed, q, t);
            used[q][t] = inputs[q];
        }
        hashes[t] = simulate(world, ai, inputs);
        log[t * o.units..][..o.units].copy_from_slice(&ai.decisions);
    };

    for c in 0..o.ticks + MAX_LATENCY {
        // My own input is known at once; send it with its simulated latency.
        if c < o.ticks {
            let mine = script(p as u32, c);
            confirmed[p][c as usize] = Some(mine);
            for q in (0..o.peers).filter(|&q| q != p) {
                net.send(
                    q,
                    Msg::Late {
                        from: p,
                        tick: c,
                        deliver_at: c + latency(p, q, c),
                        input: mine,
                    },
                );
            }
        }
        // Take every message that has "arrived" by tick c. Waiting until each
        // peer has sent tick c keeps the run reproducible: arrival depends on
        // the simulated latency only, never on thread timing.
        let need = (c + 1).min(o.ticks);
        let mut first_wrong: Option<u32> = None;
        for q in (0..o.peers).filter(|&q| q != p) {
            while received_upto[q] < need {
                let Msg::Late {
                    tick,
                    deliver_at,
                    input,
                    ..
                } = net.recv_from(q)
                else {
                    unreachable!("rollback peers send Late");
                };
                pending[q].push_back((tick, deliver_at, input));
                received_upto[q] = tick + 1;
            }
            let mut keep = VecDeque::new();
            while let Some((tick, deliver_at, input)) = pending[q].pop_front() {
                if deliver_at > c {
                    keep.push_back((tick, deliver_at, input));
                    continue;
                }
                confirmed[q][tick as usize] = Some(input);
                if tick < c.min(o.ticks) && used[q][tick as usize] != input {
                    mispredicted += 1;
                    first_wrong = Some(first_wrong.map_or(tick, |w| w.min(tick)));
                }
            }
            pending[q] = keep;
        }
        let simulated = c.min(o.ticks);
        if let Some(t0) = first_wrong {
            // Roll back: restore the snapshot taken before tick t0 and
            // re-simulate up to now with the inputs we know.
            ring[t0 as usize % RING].restore(&mut world, &mut ai);
            rollbacks += 1;
            deepest = deepest.max(simulated - t0);
            for t in t0..simulated {
                sim(
                    &mut world,
                    &mut ai,
                    &mut ring,
                    &confirmed,
                    &mut used,
                    &mut inputs,
                    t as usize,
                );
                resimulated += 1;
            }
        }
        if c < o.ticks {
            sim(
                &mut world,
                &mut ai,
                &mut ring,
                &confirmed,
                &mut used,
                &mut inputs,
                c as usize,
            );
        }
    }
    RollbackResult {
        hashes,
        decisions: log,
        rollbacks,
        resimulated,
        deepest,
        mispredicted_ticks: mispredicted,
        final_world: world,
    }
}

/// The plain run: one simulation with every input known, no network.
fn reference(o: &Opts) -> (Vec<u64>, Vec<Decision>, World) {
    let players = o.peers as u32;
    let mut world = World::new(players, o.units);
    let mut ai = Ai::new(o.units);
    let mut hashes = Vec::with_capacity(o.ticks as usize);
    let mut log = Vec::with_capacity(o.ticks as usize * o.units);
    let mut inputs = vec![script(0, 0); o.peers];
    for t in 0..o.ticks {
        for (q, s) in inputs.iter_mut().enumerate() {
            *s = script(q as u32, t);
        }
        hashes.push(simulate(&mut world, &mut ai, &inputs));
        log.extend_from_slice(&ai.decisions);
    }
    (hashes, log, world)
}

// ------------------------------------------------------------------ main --

fn run_hash(hashes: &[u64]) -> u64 {
    // The run's one number: the tick hashes chained (as a game would).
    hashes.iter().fold(0u64, |acc, &h| splitmix(acc ^ h))
}

fn write_log(path: &str, o: &Opts, hashes: &[u64]) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    // Nothing platform-specific in the file: two OSes must write the same bytes.
    writeln!(
        f,
        "EKIT-LOCKSTEP-LOG v1 brain=sample_role peers={} units={} ticks={} aihash=v1 math={}",
        o.peers,
        o.units,
        o.ticks,
        ekit_core::dmath::DECISION_MATH_VERSION
    )?;
    for (t, h) in hashes.iter().enumerate() {
        writeln!(f, "{t:06} {h:016x}")?;
    }
    writeln!(f, "run {:016x}", run_hash(hashes))?;
    f.flush()
}

fn describe(brain: &Brain, d: &Decision) -> String {
    let id = |v: u32| {
        if v == NO_ID {
            "none".to_owned()
        } else {
            v.to_string()
        }
    };
    let verb = brain
        .action_names()
        .get(d.action_id as usize)
        .map_or("(none)", String::as_str);
    format!(
        "{verb} (verb_id {}) target {} waypoint {} score {:.6} (bits {:#010x})",
        id(d.verb_id),
        id(d.target_id),
        id(d.waypoint_id),
        d.score,
        d.score.to_bits()
    )
}

/// Hash cost on this machine, ns per row, for the decisions and the life.
fn measure_hash(units: usize) -> (f64, f64) {
    let d: Vec<Decision> = (0..units as u32)
        .map(|i| Decision {
            verb_id: i % 3,
            action_id: i % 4,
            target_id: i * 7,
            waypoint_id: NO_ID,
            score: i as f32 / 977.0,
        })
        .collect();
    let life = LifeTable::new(units as u32).expect("life");
    // Best of five: other work on the machine only ever adds time.
    let (mut dec, mut lf, mut acc) = (f64::MAX, f64::MAX, 0u64);
    for _ in 0..5 {
        let reps = 5_000u32;
        let t0 = Instant::now();
        for r in 0..reps {
            acc ^= decisions_hash(std::hint::black_box(&d), u64::from(r));
        }
        dec = dec.min(t0.elapsed().as_nanos() as f64 / (f64::from(reps) * units as f64));
        let reps = 1_000u32;
        let t0 = Instant::now();
        for r in 0..reps {
            acc ^= std::hint::black_box(&life).state_hash(u64::from(r));
        }
        lf = lf.min(t0.elapsed().as_nanos() as f64 / (f64::from(reps) * units as f64));
    }
    std::hint::black_box(acc);
    (dec, lf)
}

fn parse() -> Result<Opts, String> {
    let mut o = Opts {
        peers: 4,
        units: 200,
        ticks: 10_000,
        perturb: None,
        rollback: false,
        log: None,
        quiet: false,
    };
    let mut args = std::env::args().skip(1).peekable();
    let num = |v: Option<String>, what: &str| -> Result<u64, String> {
        v.and_then(|s| s.parse().ok())
            .ok_or_else(|| format!("{what} needs a number"))
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--peers" => o.peers = num(args.next(), "--peers")? as usize,
            "--units" => o.units = num(args.next(), "--units")? as usize,
            "--ticks" => o.ticks = num(args.next(), "--ticks")? as u32,
            "--perturb" => {
                let t = match args.peek() {
                    Some(s) if !s.starts_with("--") => num(args.next(), "--perturb")? as u32,
                    _ => 5_000,
                };
                o.perturb = Some(t);
            }
            "--rollback" => o.rollback = true,
            "--cross-platform" => {
                o.log = Some(args.next().ok_or("--cross-platform needs a file")?);
            }
            "--quiet" => o.quiet = true,
            _ => return Err(format!("unknown argument {a}")),
        }
    }
    if !(2..=8).contains(&o.peers) {
        return Err("--peers must be 2..=8".into());
    }
    if !(2..=4096).contains(&o.units) || o.ticks == 0 {
        return Err("--units must be 2..=4096 and --ticks >= 1".into());
    }
    if o.perturb.is_some_and(|t| t < INPUT_DELAY || t >= o.ticks) {
        return Err(format!(
            "--perturb T needs {INPUT_DELAY} <= T < --ticks (inputs before tick {INPUT_DELAY} are part of the setup)"
        ));
    }
    if o.perturb.is_some() && o.rollback {
        return Err("--perturb and --rollback are separate demos".into());
    }
    Ok(o)
}

fn main() {
    let o = match parse() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("lockstep: {e}");
            eprintln!(
                "usage: lockstep [--perturb [T]] [--rollback] [--cross-platform FILE] [--peers N] [--units N] [--ticks N] [--quiet]"
            );
            std::process::exit(2);
        }
    };
    let mode = if o.rollback {
        "rollback"
    } else if o.perturb.is_some() {
        "perturb"
    } else {
        "lockstep"
    };
    println!(
        "Ekit lockstep demo: {} peers, {} units, {} ticks, examples/sample_role.brain",
        o.peers, o.units, o.ticks
    );
    println!(
        "  platform os={} arch={}, ekit-core {}, decision math {}, AI hash EKIT-AIHASH v1",
        std::env::consts::OS,
        std::env::consts::ARCH,
        env!("CARGO_PKG_VERSION"),
        ekit_core::dmath::DECISION_MATH_VERSION
    );
    let t0 = Instant::now();
    let (ok, hashes, summary) = if o.rollback {
        run_rollback(&o)
    } else {
        run_lockstep(&o)
    };
    let secs = t0.elapsed().as_secs_f64();
    let (ns_dec, ns_life) = measure_hash(o.units);
    println!(
        "  AI hash cost here: {ns_dec:.2} ns per decision row, {ns_life:.2} ns per life resident ({:.1} us per tick for {} units)",
        (ns_dec + ns_life) * o.units as f64 / 1_000.0,
        o.units
    );
    println!("  wall time {secs:.2} s");
    if let Some(path) = &o.log {
        match write_log(path, &o, &hashes) {
            Ok(()) => println!("  per-tick hash log: {path} ({} ticks)", hashes.len()),
            Err(e) => {
                println!("  cannot write {path}: {e}");
                std::process::exit(1);
            }
        }
    }
    println!(
        "EKIT-LOCKSTEP v1 result={} mode={mode} peers={} units={} ticks={} {summary} run={:#018x} os={} arch={}",
        if ok { "PASS" } else { "FAIL" },
        o.peers,
        o.units,
        o.ticks,
        run_hash(&hashes),
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    std::process::exit(if ok { 0 } else { 1 });
}

fn run_lockstep(o: &Opts) -> (bool, Vec<u64>, String) {
    match o.perturb {
        None => println!(
            "mode: lockstep (input delay {INPUT_DELAY} ticks; peers send only inputs and last tick's AI hash)"
        ),
        Some(t) => println!(
            "mode: lockstep with a deliberate bug: peer {} reads player 0's input for tick {t} with rally x + 1 cm",
            o.peers - 1
        ),
    }
    let results: Vec<LockstepResult> = std::thread::scope(|s| {
        let hs: Vec<_> = Links::mesh(o.peers)
            .into_iter()
            .map(|net| s.spawn(move || lockstep_peer(net, o)))
            .collect();
        hs.into_iter().map(|h| h.join().expect("peer")).collect()
    });
    let r0 = &results[0];
    match (&r0.desync, o.perturb) {
        (None, _) => {
            let agree = results.iter().all(|r| r.hashes == r0.hashes)
                && results.iter().all(|r| r.final_world == r0.final_world);
            println!(
                "result: {} ticks, 0 desyncs; all {} peers {} on every tick's AI hash and on the final world",
                r0.hashes.len(),
                o.peers,
                if agree { "agree" } else { "DISAGREE" }
            );
            let ok = agree && o.perturb.is_none() && r0.hashes.len() == o.ticks as usize;
            if o.perturb.is_some() {
                println!("FAIL: the perturbed input was not detected");
            }
            (ok, r0.hashes.clone(), "desyncs=0".into())
        }
        (Some((tick, dumps)), want) => {
            let brain = Brain::from_text(BRAIN).expect("brain");
            let groups: Vec<String> = {
                let mut seen: Vec<(u64, Vec<usize>)> = Vec::new();
                for (q, d) in dumps.iter().enumerate() {
                    match seen.iter_mut().find(|(h, _)| *h == d.hash) {
                        Some((_, v)) => v.push(q),
                        None => seen.push((d.hash, vec![q])),
                    }
                }
                seen.iter()
                    .map(|(h, v)| {
                        let ids: Vec<String> = v.iter().map(usize::to_string).collect();
                        format!("peer {} hash {h:#018x}", ids.join(","))
                    })
                    .collect()
            };
            println!(
                "DESYNC detected at tick {tick}{}: {}",
                want.map_or(String::new(), |w| format!(" (perturbed tick {w})")),
                groups.join("; ")
            );
            let odd = dumps
                .iter()
                .position(|d| d.hash != dumps[0].hash)
                .expect("a differing peer");
            let (a, b) = (&dumps[0], &dumps[odd]);
            match a.decisions.iter().zip(&b.decisions).position(|(x, y)| {
                (x.verb_id, x.action_id, x.target_id, x.waypoint_id, x.score.to_bits())
                    != (y.verb_id, y.action_id, y.target_id, y.waypoint_id, y.score.to_bits())
            }) {
                Some(i) => {
                    let rows = a
                        .decisions
                        .iter()
                        .zip(&b.decisions)
                        .filter(|(x, y)| x != y || x.score.to_bits() != y.score.to_bits())
                        .count();
                    println!(
                        "  first differing NPC: unit {i} (player {}, team {}); {rows} of {} rows differ",
                        i % o.peers,
                        team(o.peers as u32, i),
                        a.decisions.len()
                    );
                    println!("    peer 0: {}", describe(&brain, &a.decisions[i]));
                    println!("    peer {odd}: {}", describe(&brain, &b.decisions[i]));
                }
                None => match a.life.iter().zip(&b.life).position(|(x, y)| x != y) {
                    Some(i) => println!(
                        "  decisions identical; first differing resident: unit {i}\n    peer 0: {:?}\n    peer {odd}: {:?}",
                        a.life[i], b.life[i]
                    ),
                    None => println!("  no differing row found (hash collision?)"),
                },
            }
            let ok = want == Some(*tick);
            if ok {
                println!("PASS: the desync was found at exactly the tick the input differed, before any later tick ran.");
            } else {
                println!("FAIL: unexpected desync");
            }
            (
                ok,
                r0.hashes.clone(),
                format!(
                    "desyncs=1 desync_tick={tick} expected={}",
                    want.map_or("none".into(), |w| w.to_string())
                ),
            )
        }
    }
}

fn run_rollback(o: &Opts) -> (bool, Vec<u64>, String) {
    println!(
        "mode: rollback (no input delay; remote inputs arrive 0..{MAX_LATENCY} ticks late and are predicted until then)"
    );
    let (ref_hashes, ref_log, ref_world) = reference(o);
    println!(
        "  plain run (every input known): run hash {:#018x}",
        run_hash(&ref_hashes)
    );
    let results: Vec<RollbackResult> = std::thread::scope(|s| {
        let hs: Vec<_> = Links::mesh(o.peers)
            .into_iter()
            .map(|net| s.spawn(move || rollback_peer(net, o)))
            .collect();
        hs.into_iter().map(|h| h.join().expect("peer")).collect()
    });
    let mut ok = true;
    let mut total_rb = 0u64;
    let mut total_resim = 0u64;
    for (q, r) in results.iter().enumerate() {
        let same_hash = r.hashes == ref_hashes;
        let first_bad = r
            .decisions
            .iter()
            .zip(&ref_log)
            .position(|(a, b)| a != b || a.score.to_bits() != b.score.to_bits());
        let same_world = r.final_world == ref_world;
        ok &= same_hash && first_bad.is_none() && same_world;
        total_rb += u64::from(r.rollbacks);
        total_resim += r.resimulated;
        println!(
            "  peer {q}: {} rollbacks ({} late inputs mispredicted), {} ticks re-simulated, deepest {} ticks; decisions {} the plain run{}",
            r.rollbacks,
            r.mispredicted_ticks,
            r.resimulated,
            r.deepest,
            if first_bad.is_none() && same_hash { "bit-identical to" } else { "DIFFERENT from" },
            first_bad.map_or(String::new(), |i| format!(
                " (first at tick {} unit {})",
                i / o.units,
                i % o.units
            )),
        );
    }
    println!(
        "result: {} ticks x {} peers; {total_rb} rollbacks, {total_resim} re-simulated ticks; every final AI decision {} the plain run, bit for bit",
        o.ticks,
        o.peers,
        if ok { "equals" } else { "does NOT equal" }
    );
    (
        ok,
        results[0].hashes.clone(),
        format!(
            "desyncs={} rollbacks={total_rb} resimulated={total_resim}",
            u32::from(!ok)
        ),
    )
}
