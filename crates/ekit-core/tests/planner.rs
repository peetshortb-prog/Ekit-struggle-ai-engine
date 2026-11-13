//! The bounded deterministic planner (`facts`, `pre`, `eff`, `cost`,
//! `want`, `plan auto`; brain format 18).

use ekit_core::brain::BRAIN_FORMAT_VERSION;
use ekit_core::plan::{PlanAction, PlanDef, PlanGoal, Planner, MIN_PLAN_COST};
use ekit_core::{
    Brain, CpuThinker, Decision, LifeTable, NpcCandidates, PlanStatus, PlanWhy, NO_ID, PLAN_LEN,
};

const BRAIN: &str = include_str!("../../../examples/companion_planner.brain");

const DOOR: u64 = 1;
const MEDKIT: u64 = 2;
const NEAR: u64 = 4;
const HEALED: u64 = 8;

fn cand(npc: u32) -> NpcCandidates {
    let mut c = NpcCandidates {
        npc_id: npc,
        trace_sample: 1,
        ..NpcCandidates::default()
    };
    c.legal_count = 5;
    c.legal_verbs[..5].copy_from_slice(&[0, 1, 2, 3, 4]);
    c
}

fn verbs(b: &Brain, names: &[&str]) -> Vec<u32> {
    names.iter().map(|n| b.verb_id(n).unwrap()).collect()
}

fn plan_of(life: &LifeTable, r: u32) -> Vec<u32> {
    life.info(r)
        .unwrap()
        .plan
        .iter()
        .copied()
        .take_while(|&p| p != NO_ID)
        .collect()
}

/// One life call for `rows` residents (resident = row index unless given).
struct World {
    brain: Brain,
    th: CpuThinker,
    life: LifeTable,
}

impl World {
    fn new(rows: u32) -> Self {
        let brain = Brain::from_text(BRAIN).unwrap();
        let th = CpuThinker::new(&brain, rows, rows).unwrap();
        Self {
            brain,
            th,
            life: LifeTable::new(rows).unwrap(),
        }
    }

    fn step(&mut self, pulse: u64, residents: &[u32], feats: &[[f32; 4]]) -> Vec<Decision> {
        let n = residents.len();
        let raw: Vec<f32> = feats.iter().flatten().copied().collect();
        let cands: Vec<NpcCandidates> = residents.iter().map(|&r| cand(r)).collect();
        let mut d = vec![Decision::default(); n];
        let rep = self
            .th
            .think_batch_life(
                &self.brain,
                &mut self.life,
                residents,
                pulse,
                pulse,
                None,
                &raw,
                4,
                &cands,
                &mut d,
                n as u32,
            )
            .unwrap();
        assert_eq!(rep.rows_processed, n as u32);
        d
    }

    /// The game's side: the chosen verb's effects come true next pulse.
    fn act(&mut self, residents: &[u32], d: &[Decision]) {
        for (&r, d) in residents.iter().zip(d) {
            let f = self.life.plan_info(r).unwrap().facts;
            let a = self.brain.planner().actions[d.action_id as usize];
            self.life.set_facts(r, a.apply(f)).unwrap();
        }
    }
}

const HURT: [f32; 4] = [1.0, 4.0, 10.0, 6.0];

#[test]
fn the_example_loads_round_trips_and_is_lint_clean() {
    let b = Brain::from_text(BRAIN).unwrap();
    assert!(b.has_planner());
    assert_eq!(b.planner().facts.len(), 4);
    assert_eq!(b.planner().max_nodes, 64);
    assert_eq!(b.fact_id("near_player"), Some(2));
    let again = Brain::from_text(&b.to_text().unwrap()).unwrap();
    assert_eq!(again, b);
    let bytes = b.to_bytes();
    assert_eq!(
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        BRAIN_FORMAT_VERSION
    );
    assert_eq!(BRAIN_FORMAT_VERSION, 19);
    assert_eq!(Brain::from_bytes(&bytes).unwrap(), b);
    let w = ekit_core::lint::lint(&b);
    let codes: Vec<_> = w.iter().map(|w| w.code).collect();
    assert_eq!(codes, ["life-only"], "{w:?}");
}

#[test]
fn heal_up_plans_the_errand_in_order_and_the_companion_runs_it() {
    let mut w = World::new(1);
    let b = w.brain.clone();
    let heal_up = b.goal_id("heal_up").unwrap();
    let errand = verbs(&b, &["open_door", "fetch_medkit", "regroup", "heal_player"]);
    let d = w.step(0, &[0], &[HURT]);
    let info = w.life.info(0).unwrap();
    assert_eq!(info.goal_id, heal_up);
    assert_eq!(plan_of(&w.life, 0), errand);
    let p = w.life.plan_info(0).unwrap();
    assert_eq!(p.status, PlanStatus::Ready as u32);
    assert_eq!(p.why, PlanWhy::GoalSet as u32);
    // (1 + 0.05*4) + (2 + 0.1*10) + (1 + 0.05*6) + 1, summed in step order.
    let want = ((1.0f32 + 0.05 * 4.0) + (2.0 + 0.1 * 10.0)) + (1.0 + 0.05 * 6.0) + 1.0;
    assert_eq!(p.cost.to_bits(), want.to_bits());
    assert!(p.nodes_expanded > 0 && p.nodes_expanded <= 64);
    assert_eq!(w.th.plan_report().plans_made, 1);
    // The plan bonus makes each step win in turn; the game applies effects.
    assert_eq!(d[0].action_id, errand[0]);
    let mut done = vec![d[0].action_id];
    w.act(&[0], &d);
    for pulse in 1..4 {
        let d = w.step(pulse, &[0], &[HURT]);
        // Effects that came true advance the step, no replan.
        assert_eq!(w.th.plan_report().plans_made, 0, "pulse {pulse}");
        assert_eq!(w.life.info(0).unwrap().plan_step, pulse as u32);
        done.push(d[0].action_id);
        w.act(&[0], &d);
    }
    assert_eq!(done, errand);
    assert_eq!(w.life.plan_info(0).unwrap().facts & HEALED, HEALED);
    // Wants met, and stay_close's too: nothing is left to plan; every
    // step is done and no step gets the plan bonus.
    w.step(4, &[0], &[HURT]);
    assert_eq!(w.life.info(0).unwrap().plan_step, 4);
    assert_eq!(w.th.plan_report().plans_made, 0);
    // The player walks off: stay_close (not met) is picked and planned.
    let f = w.life.plan_info(0).unwrap().facts;
    w.life.set_facts(0, f & !NEAR).unwrap();
    let d = w.step(5, &[0], &[HURT]);
    assert_eq!(
        w.life.info(0).unwrap().goal_id,
        b.goal_id("stay_close").unwrap()
    );
    assert_eq!(plan_of(&w.life, 0), verbs(&b, &["regroup"]));
    assert_eq!(d[0].action_id, b.verb_id("regroup").unwrap());
}

#[test]
fn a_fact_that_changes_under_the_plan_makes_it_again() {
    let mut w = World::new(1);
    let b = w.brain.clone();
    let open = b.verb_id("open_door").unwrap();
    let fetch = b.verb_id("fetch_medkit").unwrap();
    // The door is already open: no open_door step.
    w.life.set_facts(0, DOOR).unwrap();
    w.step(0, &[0], &[HURT]);
    assert_eq!(plan_of(&w.life, 0)[0], fetch);
    // Someone shuts it before the companion gets there.
    w.life.set_facts(0, 0).unwrap();
    w.step(1, &[0], &[HURT]);
    let p = w.life.plan_info(0).unwrap();
    assert_eq!(p.why, PlanWhy::StepFailed as u32);
    assert_eq!(p.planned_pulse, 1);
    assert_eq!(plan_of(&w.life, 0)[0], open);
    // The player is healed by someone else: the plan's want changed.
    w.life.set_facts(0, HEALED | NEAR).unwrap();
    w.step(2, &[0], &[HURT]);
    // heal_up is met, so stay_close is picked (also met) or the goal stays:
    // either way no stale errand step is pushed.
    let i = w.life.info(0).unwrap();
    assert!(plan_of(&w.life, 0).is_empty(), "{i:?}");
    // A fact the plan does not read changes nothing.
    let mut w = World::new(1);
    w.step(0, &[0], &[HURT]);
    let before = w.life.plan_info(0).unwrap();
    w.life.set_facts(0, NEAR).unwrap(); // regroup's effect early: read by heal_player's pre
    w.step(1, &[0], &[HURT]);
    assert_eq!(
        w.life.plan_info(0).unwrap().why,
        PlanWhy::FactChanged as u32
    );
    assert_ne!(w.life.plan_info(0).unwrap().plan_facts, before.plan_facts);
}

#[test]
fn rows_decide_and_plan_the_same_in_any_order() {
    let n = 12u32;
    let feats: Vec<[f32; 4]> = (0..n)
        .map(|r| {
            let x = r as f32;
            [(r % 3) as f32 * 0.5, x, 20.0 - x, (x * 7.0) % 13.0]
        })
        .collect();
    let facts = |r: u32| u64::from(r * 5 % 16);
    let run = |order: &[u32]| {
        let mut w = World::new(n);
        for r in 0..n {
            w.life.set_facts(r, facts(r)).unwrap();
        }
        let mut out = Vec::new();
        for pulse in 0..6 {
            let f: Vec<[f32; 4]> = order.iter().map(|&r| feats[r as usize]).collect();
            let d = w.step(pulse, order, &f);
            w.act(order, &d);
            let mut by_res = vec![Decision::default(); n as usize];
            for (&r, d) in order.iter().zip(&d) {
                by_res[r as usize] = *d;
            }
            out.push(by_res);
        }
        let infos: Vec<_> = (0..n)
            .map(|r| (w.life.info(r).unwrap(), w.life.plan_info(r).unwrap()))
            .collect();
        (out, infos, w.life.state_hash(7))
    };
    let fwd: Vec<u32> = (0..n).collect();
    let shuffled = [7, 2, 11, 0, 5, 9, 3, 10, 1, 8, 6, 4];
    let rev: Vec<u32> = (0..n).rev().collect();
    let a = run(&fwd);
    assert_eq!(a, run(&shuffled));
    assert_eq!(a, run(&rev));
}

#[test]
fn the_node_budget_defers_rows_that_keep_their_previous_plan() {
    let n = 6u32;
    let mut w = World::new(n);
    let rows: Vec<u32> = (0..n).collect();
    let feats = vec![HURT; n as usize];
    // Unbudgeted reference: every row plans.
    let mut free = World::new(n);
    free.step(0, &rows, &feats);
    let per = free.life.plan_info(0).unwrap().nodes_expanded;
    assert_eq!(free.th.plan_report().plans_made, n);
    // A search may only start when a full one (plan_nodes = 64) is paid
    // for: 70 covers the first row, and the second (70 - its nodes >= 64).
    assert!(per <= 6, "{per}");
    w.th.set_plan_budget(70);
    w.step(0, &rows, &feats);
    let r = w.th.plan_report();
    assert_eq!(r.node_budget, 70);
    assert!(r.nodes_expanded <= 70, "{r:?}");
    assert_eq!(r.plans_made + r.plans_deferred, n);
    assert_eq!(r.plans_made, 2, "{r:?}");
    let made = r.plans_made;
    for row in 0..n {
        let p = w.life.plan_info(row).unwrap();
        if row < made {
            // A row that planned got exactly the unbudgeted plan.
            assert_eq!(plan_of(&w.life, row), plan_of(&free.life, row));
            assert_eq!(p.nodes_expanded, per);
        } else {
            assert_eq!(p.status, PlanStatus::Pending as u32);
            assert!(plan_of(&w.life, row).is_empty(), "no previous plan yet");
        }
    }
    // The next calls plan the rest; nobody is planned twice.
    let mut pulse = 1;
    while (0..n).any(|r| w.life.plan_info(r).unwrap().status != PlanStatus::Ready as u32) {
        w.step(pulse, &rows, &feats);
        assert!(w.th.plan_report().nodes_expanded <= 70);
        pulse += 1;
        assert!(pulse < 10);
    }
    for row in 0..n {
        assert_eq!(plan_of(&w.life, row), plan_of(&free.life, row));
    }
    // A deferred replan keeps the old plan in the slots.
    w.th.set_plan_budget(1);
    for row in 0..n {
        // A medkit turns up early: heal_player's pre reads it, the plan
        // expected it false here.
        w.life.set_facts(row, MEDKIT).unwrap();
    }
    let old = plan_of(&w.life, 0);
    w.step(pulse, &rows, &feats);
    assert_eq!(w.th.plan_report().plans_deferred, n);
    assert_eq!(w.th.plan_report().nodes_expanded, 0);
    assert_eq!(plan_of(&w.life, 0), old);
    assert_eq!(
        w.life.plan_info(0).unwrap().status,
        PlanStatus::Pending as u32
    );
}

#[test]
fn the_node_cap_stops_a_search() {
    let text = BRAIN.replace("plan_nodes = 64", "plan_nodes = 2");
    let brain = Brain::from_text(&text).unwrap();
    let mut th = CpuThinker::new(&brain, 1, 1).unwrap();
    let mut life = LifeTable::new(1).unwrap();
    let mut d = [Decision::default()];
    th.think_batch_life(
        &brain,
        &mut life,
        &[0],
        0,
        0,
        None,
        &HURT,
        4,
        &[cand(0)],
        &mut d,
        1,
    )
    .unwrap();
    let p = life.plan_info(0).unwrap();
    assert_eq!(p.status, PlanStatus::Failed as u32);
    assert_eq!(p.hit_node_cap, 1);
    assert_eq!(p.nodes_expanded, 2);
    assert_eq!(th.plan_report().plans_failed, 1);
    // Not retried while the facts stay the same.
    th.think_batch_life(
        &brain,
        &mut life,
        &[0],
        1,
        1,
        None,
        &HURT,
        4,
        &[cand(0)],
        &mut d,
        1,
    )
    .unwrap();
    assert_eq!(th.plan_report().plans_failed, 0);
    assert_eq!(th.plan_report().nodes_expanded, 0);
    // plan_len bounds depth too: 3 steps cannot reach the 4-step errand.
    let text = BRAIN.replace("plan_len = 6", "plan_len = 3");
    let brain = Brain::from_text(&text).unwrap();
    let mut p = Planner::for_brain(&brain).unwrap();
    let g = brain.planner().goals[brain.goal_id("heal_up").unwrap() as usize];
    let r = p.search(brain.planner(), 0, g, &[1.0, 4.0, 10.0, 6.0, 0.0], 3);
    assert!(!r.found && !r.hit_node_cap, "{r:?}");
    let r = p.search(brain.planner(), DOOR, g, &[1.0, 4.0, 10.0, 6.0, 0.0], 3);
    assert!(r.found && r.len == 3, "{r:?}");
}

// --- optimality against brute force ---------------------------------------

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn bits(&mut self, nf: u32, p: u32) -> u64 {
        (0..nf).fold(0, |m, k| {
            if self.next().is_multiple_of(p) {
                m | 1 << k
            } else {
                m
            }
        })
    }
}

/// The cheapest cost (summed in step order) of any sequence of at most
/// `depth` applicable actions from `s` to a goal state, by trying them all.
fn brute(def: &PlanDef, goal: PlanGoal, s: u64, depth: u32, g: f32, best: &mut Option<f32>) {
    if goal.met(s) {
        if best.is_none_or(|b| g < b) {
            *best = Some(g);
        }
        return;
    }
    if depth == 0 {
        return;
    }
    for a in &def.actions {
        if a.is_planner() && a.applies(s) {
            let c = a.cost.max(MIN_PLAN_COST);
            brute(def, goal, a.apply(s), depth - 1, g + c, best);
        }
    }
}

#[test]
fn plans_are_optimal_under_the_cost_model() {
    let mut rng = Lcg(0x5eed);
    let mut p = Planner::default();
    let mut found = 0;
    for case in 0..400 {
        let nf = 2 + rng.next() % 4; // 2..=5 facts
        let na = 2 + rng.next() % 5; // 2..=6 actions
        let mut actions = Vec::new();
        for _ in 0..na {
            let pre_on = rng.bits(nf, 3);
            let pre_off = rng.bits(nf, 4) & !pre_on;
            let mut eff_on = rng.bits(nf, 3);
            let eff_off = rng.bits(nf, 4) & !eff_on;
            if eff_on | eff_off == 0 {
                eff_on = 1 << (rng.next() % nf);
            }
            actions.push(PlanAction {
                pre_on,
                pre_off,
                eff_on,
                eff_off,
                cost: (rng.next() % 12) as f32 * 0.25,
            });
        }
        let want_on = rng.bits(nf, 2) | 1 << (rng.next() % nf);
        let want_off = rng.bits(nf, 5) & !want_on;
        let goal = PlanGoal {
            auto: true,
            want_on,
            want_off,
        };
        let def = PlanDef {
            facts: (0..nf).map(|k| format!("f{k}")).collect(),
            actions,
            cost_terms: Vec::new(),
            goals: vec![goal],
            max_nodes: 1024,
        };
        let depth = 1 + rng.next() % 5;
        let start = rng.bits(nf, 2);
        p.ensure(&def).unwrap();
        let r = p.search(&def, start, goal, &[], depth);
        let mut best = None;
        brute(&def, goal, start, depth, 0.0, &mut best);
        assert!(!r.hit_node_cap, "case {case}");
        assert_eq!(r.found, best.is_some(), "case {case}: {r:?} vs {best:?}");
        if let Some(b) = best {
            found += 1;
            assert_eq!(r.cost.to_bits(), b.to_bits(), "case {case}: {r:?} vs {b}");
            // The plan itself is valid and costs what it says.
            assert!(r.len <= depth);
            let mut s = start;
            let mut c = 0.0f32;
            for &v in &r.steps[..r.len as usize] {
                let a = def.actions[v as usize];
                assert!(a.applies(s), "case {case}");
                s = a.apply(s);
                c += a.cost.max(MIN_PLAN_COST);
            }
            assert!(goal.met(s), "case {case}");
            assert_eq!(c.to_bits(), r.cost.to_bits());
            assert!(r.steps[r.len as usize..].iter().all(|&x| x == NO_ID));
        }
        // Same inputs, same plan: no state survives between searches.
        assert_eq!(p.search(&def, start, goal, &[], depth), r);
    }
    assert!(found > 100, "{found}");
    assert_eq!(PLAN_LEN, 8);
}

// --- golden digest ----------------------------------------------------------

fn fnv(h: &mut u64, w: u64) {
    for b in w.to_le_bytes() {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x100_0000_01b3);
    }
}

/// 16 companions for 300 pulses: the player gets hurt now and then, doors
/// get shut, and every decision, plan and life hash is folded into one
/// FNV-1a digest. It must be the same on every machine and every run.
fn battle(budget: u32) -> u64 {
    let n = 16u32;
    let mut w = World::new(n);
    w.th.set_plan_budget(budget);
    let rows: Vec<u32> = (0..n).collect();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut rng = Lcg(42);
    for pulse in 0..300u64 {
        let feats: Vec<[f32; 4]> = (0..n)
            .map(|r| {
                let x = (rng.next() % 1000) as f32 / 1000.0;
                [
                    if (pulse / 25 + u64::from(r)) % 3 == 0 {
                        1.0
                    } else {
                        x * 0.2
                    },
                    (r % 7) as f32 * 3.0 + x,
                    (r % 5) as f32 * 4.0 + x * 2.0,
                    x * 10.0,
                ]
            })
            .collect();
        for &r in &rows {
            let mut f = w.life.plan_info(r).unwrap().facts;
            if (pulse + u64::from(r)) % 25 == 0 {
                f &= !HEALED; // hurt again
            }
            if (pulse * 3 + u64::from(r)) % 41 == 0 {
                f &= !DOOR; // a door swings shut
            }
            w.life.set_facts(r, f).unwrap();
        }
        let d = w.step(pulse, &rows, &feats);
        w.act(&rows, &d);
        for d in &d {
            fnv(&mut h, u64::from(d.action_id));
            fnv(&mut h, u64::from(d.score.to_bits()));
        }
        let rep = w.th.plan_report();
        fnv(&mut h, u64::from(rep.plans_made));
        fnv(&mut h, u64::from(rep.nodes_expanded));
        fnv(&mut h, w.life.state_hash(pulse));
    }
    for r in 0..n {
        let p = w.life.plan_info(r).unwrap();
        fnv(&mut h, p.facts ^ p.plan_facts);
        fnv(&mut h, u64::from(p.cost.to_bits()));
    }
    h
}

#[test]
fn golden_planner_digest() {
    let free = battle(0);
    let tight = battle(100);
    assert_eq!(free, battle(0));
    assert_eq!(tight, battle(100));
    assert_ne!(free, tight, "the budget changes when rows plan");
    // EKIT-PLAN golden digests (x86_64 reference; must match everywhere).
    assert_eq!(
        (free, tight),
        (0xc5d4_6b39_7f65_efe8, 0x420b_65e7_b660_3c8d),
        "golden planner digests: {free:#018x} {tight:#018x}"
    );
}

#[test]
fn rollback_restores_the_plan_state() {
    let mut w = World::new(2);
    w.step(0, &[0, 1], &[HURT, HURT]);
    let mut snap = LifeTable::new(2).unwrap();
    snap.copy_from(&w.life).unwrap();
    let h0 = w.life.state_hash(1);
    w.life.set_facts(0, DOOR | MEDKIT).unwrap();
    w.step(1, &[0, 1], &[HURT, HURT]);
    assert_ne!(w.life.state_hash(1), h0);
    w.life.copy_from(&snap).unwrap();
    assert_eq!(w.life.state_hash(1), h0);
    assert_eq!(w.life.plan_info(0).unwrap(), snap.plan_info(0).unwrap());
    // A table that never saw the planner hashes as before (17 words).
    let a = LifeTable::new(3).unwrap();
    let mut b = LifeTable::new(3).unwrap();
    b.set_facts(1, 0).unwrap();
    assert_eq!(a.state_hash(9), b.state_hash(9));
    b.set_facts(1, 1).unwrap();
    assert_ne!(a.state_hash(9), b.state_hash(9));
}

#[test]
fn explain_sees_the_plan_bonus() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let life = LifeTable::new(1).unwrap();
    let c = cand(0);
    let x = ekit_core::explain::explain_row(
        &brain,
        None,
        &HURT,
        &c,
        Decision::default(),
        Some((&life, 0, 0)),
    )
    .unwrap();
    let open = brain.verb_id("open_door").unwrap() as usize;
    assert_eq!(x.decision.action_id as usize, open);
    assert!(x.verbs[open].goal_term >= brain.plan_bonus());
    let text = ekit_core::explain::plan_text(&brain, &life, 0).unwrap();
    assert!(text.contains("no goal"), "{text}");
}

#[test]
fn planner_lines_are_checked() {
    let bad = |from: &str, to: &str, msg: &str| {
        let e = Brain::from_text(&BRAIN.replace(from, to))
            .unwrap_err()
            .to_string();
        assert!(e.contains(msg), "{e}");
    };
    bad(
        "pre door_open\n",
        "pre door_open, !door_open\n",
        "named twice",
    );
    bad(
        "eff door_open\n",
        "eff window_open\n",
        "unknown fact 'window_open'",
    );
    bad(
        "  want near_player\n  plan auto\n",
        "  plan auto\n",
        "give it a 'want",
    );
    bad(
        "  want near_player\n  plan auto\n",
        "  want near_player\n",
        "add 'plan auto'",
    );
    bad("plan_nodes = 64", "plan_nodes = 5000", "plan_nodes must be");
    bad("cost 2\n", "cost -2\n", "0 or more");
    bad(
        "facts = door_open, has_medkit, near_player, player_healed\n",
        "",
        "need 'facts = ...'",
    );
    // An older brain without any of it still loads and decides as before.
    let old = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
    assert!(!old.has_planner());
}

/// Planned life calls record and replay bit for bit (replay format 11): the
/// residents' facts and plan state travel in each life record, facts set
/// between calls are life events (`set_facts_recorded`), and the node budget
/// the calls ran with is stored, so the replay defers the same rows.
#[test]
fn planned_life_calls_replay_bit_for_bit() {
    const ADAPTER: &str = "schema_version = 1
map hurt -> player_hurt scale=1.0 bias=0.0 default=0.0
map door -> door_dist scale=1.0 bias=0.0 default=0.0
map medkit -> medkit_dist scale=1.0 bias=0.0 default=0.0
map player -> player_dist scale=1.0 bias=0.0 default=0.0
";
    let record = |log_budget: u32| -> Vec<u8> {
        let n = 8u32;
        let mut w = World::new(n);
        w.th.set_plan_budget(64);
        let ad = ekit_core::ObservationAdapter::from_text(ADAPTER, &w.brain).unwrap();
        let mut log = ekit_core::ReplayLog::new(&w.brain, &ad, 8 << 20, n).unwrap();
        log.set_plan_budget(log_budget);
        let rows: Vec<u32> = (0..n).collect();
        let cands: Vec<NpcCandidates> = rows.iter().map(|&r| cand(r)).collect();
        let mut live = vec![Decision::default(); n as usize];
        let mut rng = Lcg(7);
        let mut before = vec![0u32; n as usize * ekit_core::LIFE_ROW_WORDS];
        let mut deferred = 0;
        for pulse in 0..60u64 {
            for &r in &rows {
                let mut f = w.life.plan_info(r).unwrap().facts;
                if pulse % 10 == 0 {
                    f &= !HEALED; // everyone's player gets hurt at once
                }
                if (pulse * 3 + u64::from(r)) % 17 == 0 {
                    f &= !DOOR;
                }
                w.life.set_facts_recorded(&mut log, r, f).unwrap();
            }
            let raw: Vec<f32> = rows
                .iter()
                .flat_map(|&r| {
                    let x = (rng.next() % 1000) as f32 / 1000.0;
                    let hurt = if pulse % 10 < 5 { 1.0 } else { x * 0.2 };
                    [
                        hurt,
                        (r % 7) as f32 * 3.0 + x,
                        (r % 5) as f32 * 4.0,
                        x * 10.0,
                    ]
                })
                .collect();
            for (k, &r) in rows.iter().enumerate() {
                before[k * ekit_core::LIFE_ROW_WORDS..(k + 1) * ekit_core::LIFE_ROW_WORDS]
                    .copy_from_slice(&w.life.row_words(r).unwrap());
            }
            let mut fresh = live.clone();
            let rep =
                w.th.think_batch_life(
                    &w.brain,
                    &mut w.life,
                    &rows,
                    pulse,
                    pulse,
                    Some(&ad),
                    &raw,
                    4,
                    &cands,
                    &mut fresh,
                    n,
                )
                .unwrap();
            log.record_life(
                pulse, &raw, 4, &cands, &live, &fresh, &rep, None, pulse, &rows, &before, &w.life,
            )
            .unwrap();
            deferred += w.th.plan_report().plans_deferred;
            w.act(&rows, &fresh);
            live = fresh;
        }
        assert!(deferred > 0, "the budget defers some rows");
        ekit_core::expand_replay(&log.to_bytes()).unwrap()
    };
    let bytes = record(64);
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 11);
    let file = ekit_core::ReplayFile::from_bytes(&bytes).unwrap();
    assert!(file
        .records
        .iter()
        .all(|r| r.life.as_ref().unwrap().plan_budget == 64));
    assert!(file.records[1]
        .life_ops
        .iter()
        .any(|op| matches!(op, ekit_core::LifeOp::SetFacts { .. })));
    let rep = file.replay().unwrap();
    assert_eq!(
        (rep.records, rep.mismatched_records, rep.life_records),
        (60, 0, 60),
        "{rep:?}"
    );
    assert_eq!(rep.unrecorded_life_records, 0, "{rep:?}");
    // The plan state is in the records: some resident planned.
    assert!(file.records.iter().any(|r| {
        let l = r.life.as_ref().unwrap();
        (0..l.residents.len()).any(|k| l.row_after(k)[ekit_core::LIFE_ROW_WORDS_V8 + 4] != 0)
    }));
    // A log that does not know the budget re-decides some rows differently.
    let wrong = ekit_core::ReplayFile::from_bytes(&record(0)).unwrap();
    assert!(wrong.replay().unwrap().mismatched_records > 0);
}

/// The plan-step word of [`LifeTable::row_words`], and the step an interrupt saved.
const STEP_WORD: usize = 2 + PLAN_LEN;
const SAVED_STEP_WORD: usize = STEP_WORD + 8;

/// A table whose resident 0 holds a ready plan (4 steps) at step 0.
fn world_with_a_plan() -> World {
    let mut w = World::new(1);
    w.step(0, &[0], &[HURT]);
    assert_eq!(
        w.life.plan_info(0).unwrap().status,
        PlanStatus::Ready as u32
    );
    assert_eq!(plan_of(&w.life, 0).len(), 4);
    w
}

#[test]
fn a_plan_step_past_plan_len_is_refused_and_one_past_the_plan_decides() {
    let mut w = world_with_a_plan();
    let honest = w.life.row_words(0).unwrap();
    for word in [STEP_WORD, SAVED_STEP_WORD] {
        for step in [PLAN_LEN as u32 + 1, 0xffff_fff0, u32::MAX] {
            let mut bad = honest;
            bad[word] = step;
            assert!(
                w.life.set_row_words(0, &bad).is_err(),
                "word {word} = {step:#x} was accepted"
            );
            assert_eq!(
                w.life.row_words(0).unwrap(),
                honest,
                "a refusal changed the row"
            );
        }
    }
    // Inside PLAN_LEN but past this plan's 4 steps: accepted (another brain's
    // plan may be longer), and the plan clock must not slice with it.
    for step in 5..=PLAN_LEN as u32 {
        let mut odd = honest;
        odd[STEP_WORD] = step;
        w.life.set_row_words(0, &odd).unwrap();
        w.step(u64::from(step), &[0], &[HURT]);
    }
}

#[test]
fn a_snapshot_with_a_plan_step_past_the_plan_is_refused_whole() {
    use ekit_core::snapshot::{restore, snapshot, snapshot_size};
    let mut w = world_with_a_plan();
    let mut buf = vec![0u8; snapshot_size(None, Some(&w.life), None)];
    let n = snapshot(None, Some(&w.life), None, &mut buf).unwrap();
    // Header (24 bytes), the life part's two counts, then resident 0's words.
    let at = 24 + 8 + STEP_WORD * 4;
    let reseal = |buf: &mut [u8]| {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in &buf[..n - 8] {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        buf[n - 8..n].copy_from_slice(&h.to_le_bytes());
    };
    let honest = w.life.row_words(0).unwrap();
    buf[at..at + 4].copy_from_slice(&0xffff_fff0u32.to_le_bytes());
    reseal(&mut buf);
    assert!(restore(None, Some(&mut w.life), None, &buf[..n]).is_err());
    assert_eq!(w.life.row_words(0).unwrap(), honest);
    // The checksum-valid snapshot the reviewer's probe restored: step 7 of 4.
    buf[at..at + 4].copy_from_slice(&7u32.to_le_bytes());
    reseal(&mut buf);
    restore(None, Some(&mut w.life), None, &buf[..n]).unwrap();
    w.step(1, &[0], &[HURT]);
    w.step(2, &[0], &[HURT]);
}

/// The replay file of review round 1 that made `ReplayFile::replay` panic
/// (`ekt_replay_check_file` answered `EKT_STATUS_PANIC`): one planner life
/// record whose resident starts at plan step `0xfffffff0`.
const PLANSTEP_REPLAY: &[u8] = include_bytes!("fixtures/planstep-past-plan.ekreplay");

#[test]
fn the_replay_with_a_plan_step_past_the_plan_is_refused_at_load() {
    let err = ekit_core::ReplayFile::from_bytes(PLANSTEP_REPLAY).unwrap_err();
    assert!(
        err.to_string().contains("resident state out of range"),
        "{err}"
    );
    // The same file with step 7 of a 4-step plan loads; re-deciding it
    // reports the record instead of panicking.
    let mut odd = PLANSTEP_REPLAY.to_vec();
    let at = odd
        .windows(4)
        .position(|w| w == 0xffff_fff0u32.to_le_bytes())
        .unwrap();
    odd[at..at + 4].copy_from_slice(&7u32.to_le_bytes());
    let file = ekit_core::ReplayFile::from_bytes(&odd).unwrap();
    assert_eq!(file.replay().unwrap().records, 1);
    // The log does not write what the reader refuses.
    let r = &file.records[0];
    let l = r.life.as_ref().unwrap();
    let mut log = ekit_core::ReplayLog::new(&file.brain, &file.adapter, 1 << 20, 4).unwrap();
    let mut record = |life_before: &[u32]| {
        log.record_life_words(
            r.state_version,
            &r.raw,
            r.row_stride,
            &r.candidates,
            &r.before,
            &r.after,
            &r.report,
            None,
            l.pulse,
            &l.residents,
            life_before,
            &l.after,
        )
    };
    let mut bad = l.before.clone();
    bad[STEP_WORD] = 0xffff_fff0;
    assert!(record(&bad).is_err());
    record(&l.before).unwrap();
    assert_eq!(log.records(), 1);
}
