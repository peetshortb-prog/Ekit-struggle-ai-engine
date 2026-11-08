//! A seeded companion battle on the life path, recorded into a replay log:
//! six companions with goals, plans and deadlines, events the game pushes
//! (`push_event_recorded`), interrupts, masked verbs and a companion that
//! leaves and is replaced in its resident slot (`clear_recorded`). Shared by
//! the golden test and the life replay tests.

#![allow(dead_code)]

use ekit_core::{
    Brain, CpuThinker, Decision, LifeTable, NpcCandidates, ObservationAdapter, ReplayLog,
    LIFE_ROW_WORDS, NO_ID,
};

pub const COMPANION: &str = "\
brain_version = 1
schema_version = 1
confidence_threshold = 0.10
switch_cost = 0.5
safe_action = follow
survive_action = retreat
goal_weight = 1.0
plan_bonus = 0.8
interrupt_goal = survive
features = hp_ratio, threat, camp_need, leader_dist
target_features = distance, danger
events = was_shot, leader_helped, ally_died, gift

action follow
  bias 0.6
  feature leader_dist 1.0
  remember leader_helped 1.0 fade

action guard
  bias 0.2
  feature threat 1.0
  target danger 1.0
  remember was_shot 1.5 fade

action scout
  bias 0.3
  feature camp_need -0.5
  target distance -0.05

action rest
  bias 0.4
  feature hp_ratio -1.0
  remember gift 0.8

action retreat
  feature hp_ratio -2.0
  feature threat 1.0
  remember ally_died 2.0

goal stay_close
  bias 1.0
  feature leader_dist 1.0
  advance follow 1.0
  advance guard 0.3
  plan follow guard follow
  complete_at 3.0
  deadline 12

goal make_camp
  bias 0.5
  feature camp_need 2.0
  advance scout 1.0
  advance rest 1.0
  plan scout scout rest
  complete_at 2.5
  deadline 20

goal survive
  advance retreat 1.0
  advance guard 0.5
  complete_at 1000000
";

pub const COMPANION_ADAPTER: &str = "\
schema_version = 1
map hp -> hp_ratio scale=0.01 bias=0.0 default=1.0
map threat -> threat scale=1.0 bias=0.0 default=0.0
map camp -> camp_need scale=1.0 bias=0.0 default=0.0
map leader -> leader_dist scale=0.1 bias=0.0 default=0.0
";

pub const ROWS: usize = 6;
pub const PULSES: u64 = 64;
/// Residents in the game's table; the companions sit at 10.. (not 0..).
pub const RESIDENTS: u32 = 32;

/// What [`record`] can leave out, to make a broken recording.
#[derive(Clone, Copy, Default)]
pub struct Faults {
    /// Push this pulse's events with plain `push_event` (not recorded).
    pub unrecorded_events_at: Option<u64>,
}

/// Record the battle into a log of `ring_bytes`; returns the file, a digest
/// of every decision and every resident's state after every call, and the
/// table as the game left it.
pub fn record(ring_bytes: usize, faults: Faults) -> (Vec<u8>, u64, LifeTable) {
    let brain = Brain::from_text(COMPANION).unwrap();
    let ad = ObservationAdapter::from_text(COMPANION_ADAPTER, &brain).unwrap();
    let verbs = brain.action_count();
    let event = |n: &str| brain.event_id(n).unwrap();
    let mut th = CpuThinker::new(&brain, ROWS as u32, 0).unwrap();
    let mut life = LifeTable::new(RESIDENTS).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, ring_bytes, ROWS as u32).unwrap();
    let mut live = vec![
        Decision {
            verb_id: NO_ID,
            action_id: NO_ID,
            target_id: NO_ID,
            waypoint_id: NO_ID,
            score: 0.0,
        };
        ROWS
    ];
    let mut age = [0u32; ROWS];
    let mut prev = [NO_ID; ROWS];
    let mut ids: Vec<u32> = (0..ROWS as u32).map(|i| 900 + i).collect();
    let residents: Vec<u32> = (0..ROWS as u32).map(|i| 10 + i).collect();
    let mut seed = 0x11fe_u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 40) as u32) as f32 / (1u32 << 24) as f32
    };
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let eat = |h: &mut u64, w: u32| {
        for b in w.to_le_bytes() {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    let mut before_words = vec![0u32; ROWS * LIFE_ROW_WORDS];
    for pulse in 0..PULSES {
        // Events between calls: shots in the fight, help from the leader,
        // a gift at camp, a death that hurts.
        let mut events: Vec<(usize, u32)> = Vec::new();
        for i in 0..ROWS {
            let x = rnd();
            if (16..30).contains(&pulse) && x < 0.3 {
                events.push((i, event("was_shot")));
            } else if x > 0.85 {
                events.push((i, event("leader_helped")));
            } else if pulse == 44 && i % 2 == 0 {
                events.push((i, event("gift")));
            }
        }
        if pulse == 30 {
            events.push((1, event("ally_died")));
        }
        for &(i, e) in &events {
            if faults.unrecorded_events_at == Some(pulse) {
                life.push_event(residents[i], e).unwrap();
            } else {
                life.push_event_recorded(&mut log, residents[i], e).unwrap();
            }
        }
        // Companion 5 leaves at pulse 40; a newcomer takes its slot.
        if pulse == 40 {
            life.clear_recorded(&mut log, residents[5]).unwrap();
            ids[5] = 950;
            live[5] = Decision {
                verb_id: NO_ID,
                action_id: NO_ID,
                target_id: NO_ID,
                waypoint_id: NO_ID,
                score: 0.0,
            };
            age[5] = 0;
            prev[5] = NO_ID;
        }
        let mut raw = vec![0.0f32; ROWS * 4];
        for i in 0..ROWS {
            let r = &mut raw[i * 4..i * 4 + 4];
            r[0] = if (18..34).contains(&pulse) && i % 3 == 0 {
                30.0
            } else {
                90.0
            };
            r[1] = if (16..30).contains(&pulse) {
                0.6 + 0.4 * rnd()
            } else {
                0.1 * rnd()
            };
            r[2] = if pulse > 36 { 1.0 } else { 0.2 * rnd() };
            r[3] = 5.0 + 20.0 * rnd();
        }
        let cands: Vec<NpcCandidates> = (0..ROWS)
            .map(|i| {
                let mut c = NpcCandidates {
                    npc_id: ids[i],
                    trace_sample: 1,
                    // Ambushed at 20..24: the interrupt holds them on survive.
                    interrupt: u32::from((20..24).contains(&pulse) && i < 3),
                    goal_id: NO_ID,
                    last_verb_id: live[i].action_id,
                    verb_age_pulses: age[i],
                    prev_verb_id: prev[i],
                    target_mask: 0b11,
                    ..NpcCandidates::default()
                };
                c.target_ids[..2].copy_from_slice(&[7, 8]);
                c.target_scores[..2].copy_from_slice(&[0.1, 0.2]);
                c.target_features[0] = 10.0 * rnd();
                c.target_features[1] = rnd();
                c.target_features[ekit_core::MAX_TARGET_FEATURES] = 20.0 * rnd();
                c.target_features[ekit_core::MAX_TARGET_FEATURES + 1] = rnd();
                // Scouting is masked now and then: the plan skips the step.
                for v in 0..verbs {
                    if v == 2 && pulse % 7 == 3 {
                        continue;
                    }
                    c.legal_verbs[c.legal_count as usize] = v;
                    c.legal_count += 1;
                }
                c
            })
            .collect();
        for (k, &r) in residents.iter().enumerate() {
            before_words[k * LIFE_ROW_WORDS..(k + 1) * LIFE_ROW_WORDS]
                .copy_from_slice(&life.row_words(r).unwrap());
        }
        let mut fresh = live.clone();
        let rep = th
            .think_batch_life(
                &brain,
                &mut life,
                &residents,
                pulse,
                3000 + pulse,
                Some(&ad),
                &raw,
                4,
                &cands,
                &mut fresh,
                ROWS as u32,
            )
            .unwrap();
        assert_eq!(rep.rows_failed, 0);
        log.record_life(
            3000 + pulse,
            &raw,
            4,
            &cands,
            &live,
            &fresh,
            &rep,
            // A brain without modes still has each row's (initial) mode:
            // record it on odd pulses so both record shapes are covered.
            (pulse % 2 == 1).then(|| th.row_modes()),
            pulse,
            &residents,
            &before_words,
            &life,
        )
        .unwrap();
        for i in 0..ROWS {
            if fresh[i].action_id != live[i].action_id {
                prev[i] = live[i].action_id;
                age[i] = 0;
            } else {
                age[i] += 1;
            }
            for w in [
                fresh[i].verb_id,
                fresh[i].action_id,
                fresh[i].target_id,
                fresh[i].waypoint_id,
                fresh[i].score.to_bits(),
            ] {
                eat(&mut h, w);
            }
            for &w in digest_words(&life.row_words(residents[i]).unwrap()) {
                eat(&mut h, w);
            }
        }
        live = fresh;
    }
    (log.to_bytes(), h, life)
}

/// The resident words the life battle's digest takes: the state of replay
/// formats 8 to 10, then the planner words only when there are any (this
/// battle has no planner, so the digest is the same for both layouts).
pub fn digest_words(w: &[u32]) -> &[u32] {
    let v8 = ekit_core::LIFE_ROW_WORDS_V8;
    if w[v8..].iter().all(|&x| x == 0) {
        &w[..v8]
    } else {
        w
    }
}
