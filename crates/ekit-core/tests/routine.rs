//! Routines (brain format 17): schedules, needs and a command hierarchy.

use ekit_core::lint::{lint, lint_orders};
use ekit_core::{
    order_code, Brain, CpuThinker, Decision, NpcCandidates, ObservationAdapter, OrderBoard,
    OrderSlot, ReplayFile, ReplayLog, RoutineRow, NO_ID, NO_ORDER,
};

const VILLAGER: &str = include_str!("../../../examples/villager_schedule.brain");
const VILLAGER_ADAPTER: &str = include_str!("../../../examples/villager_schedule.adapter");
const SQUAD: &str = include_str!("../../../examples/squad_orders.brain");
const SQUAD_ADAPTER: &str = include_str!("../../../examples/squad_orders.adapter");

fn villager() -> Brain {
    Brain::from_text(VILLAGER).unwrap()
}

fn squad() -> Brain {
    Brain::from_text(SQUAD).unwrap()
}

/// Every verb legal (or the listed ones), no targets.
fn row(npc: u32, brain: &Brain, legal: Option<&[&str]>) -> NpcCandidates {
    let mut c = NpcCandidates {
        npc_id: npc,
        ..NpcCandidates::default()
    };
    let verbs: Vec<u32> = match legal {
        None => (0..brain.action_count()).collect(),
        Some(l) => l.iter().map(|n| brain.verb_id(n).unwrap()).collect(),
    };
    c.legal_count = verbs.len() as u32;
    c.legal_verbs[..verbs.len()].copy_from_slice(&verbs);
    c
}

fn decide(
    brain: &Brain,
    th: &mut CpuThinker,
    feats: &[f32],
    cands: &[NpcCandidates],
    rows: &mut [RoutineRow],
    board: Option<&mut OrderBoard>,
    pulse: u64,
) -> Vec<Decision> {
    let mut dec = vec![Decision::default(); cands.len()];
    th.think_batch_routine(
        brain,
        rows,
        board,
        pulse,
        pulse,
        None,
        feats,
        0,
        cands,
        &mut dec,
        cands.len() as u32,
    )
    .unwrap();
    dec
}

fn name(b: &Brain, d: &Decision) -> String {
    b.action_names()[d.action_id as usize].clone()
}

#[test]
fn the_examples_parse_lint_clean_and_round_trip() {
    for (text, label) in [(VILLAGER, "villager"), (SQUAD, "squad")] {
        let b = Brain::from_text(text).unwrap();
        let w = lint(&b);
        let w: Vec<_> = w.iter().filter(|w| w.code != "routine-only").collect();
        assert!(w.is_empty(), "{label}: {w:#?}");
        let t = b.to_text().unwrap();
        let again = Brain::from_text(&t).unwrap_or_else(|e| panic!("{label}: {e}\n{t}"));
        assert_eq!(again, b, "{label}: text round trip\n{t}");
        assert_eq!(again.to_text().unwrap(), t);
        let bytes = Brain::from_bytes(&b.to_bytes()).unwrap();
        assert_eq!(bytes, b, "{label}: binary round trip");
        assert_eq!(
            &b.to_bytes()[8..12],
            &ekit_core::brain::BRAIN_FORMAT_VERSION.to_le_bytes()
        );
    }
    let v = villager();
    let r = v.routine();
    assert_eq!(r.needs.len(), 3);
    assert_eq!(r.need_id("energy"), Some(1));
    assert_eq!(r.schedule.as_ref().unwrap().blocks.len(), 5);
    assert_eq!(r.block_id("night"), Some(4));
    ObservationAdapter::from_text(VILLAGER_ADAPTER, &v).unwrap();
    let s = squad();
    assert_eq!(s.routine().issues.len(), 2);
    assert_eq!(s.routine().order_rules.len(), 3);
    ObservationAdapter::from_text(SQUAD_ADAPTER, &s).unwrap();
    // The two brains of a chain agree on order names: nothing unread.
    assert!(lint_orders(&[&s]).is_empty());
}

/// Schedule boundaries are half-open and wrap across midnight; the offset
/// shifts one villager's day; `for` limits a block to a style.
#[test]
fn schedule_blocks_switch_at_exact_boundaries() {
    let b = villager();
    let sc = b.routine().schedule.as_ref().unwrap();
    let block = |hour: f32, offset: f32, style: u32| {
        let id = sc.block_at(&[hour, offset, 0.0, 0.0, 0.0], style);
        if id == NO_ID {
            "-".to_string()
        } else {
            sc.blocks[id as usize].name.clone()
        }
    };
    assert_eq!(block(5.999, 0.0, 0), "night");
    assert_eq!(block(6.0, 0.0, 0), "breakfast");
    assert_eq!(block(9.0, 0.0, 0), "work");
    assert_eq!(block(13.0, 0.0, 0), "work");
    assert_eq!(block(13.0, 0.0, 1), "siesta");
    assert_eq!(block(14.0, 0.0, 1), "work");
    assert_eq!(block(17.0, 0.0, 0), "evening");
    assert_eq!(block(22.0, 0.0, 0), "night");
    assert_eq!(block(0.0, 0.0, 0), "night");
    assert_eq!(block(24.0, 0.0, 0), "night");
    // A night watchman: twelve hours later.
    assert_eq!(block(22.0, 12.0, 0), "work");
    assert_eq!(block(10.0, 12.0, 0), "night");

    // The night block narrows the verbs: a sleepy villager at 23:00 sleeps,
    // a starving one may still not eat.
    let mut th = CpuThinker::new(&b, 2, 0).unwrap();
    let cands = [row(1, &b, None), row(2, &b, None)];
    let mut rows = [RoutineRow::default(); 2];
    rows[0].needs[1] = 0.9;
    rows[1].needs[0] = 1.0;
    let feats = [23.0, 0.0, 0.0, 0.0, 1.0, 23.0, 0.0, 0.0, 0.0, 1.0];
    let d = decide(&b, &mut th, &feats, &cands, &mut rows, None, 1);
    assert_eq!(name(&b, &d[0]), "sleep");
    assert_ne!(name(&b, &d[1]), "eat");
    assert_eq!(rows[0].block_id, 4);
    // The same hungry villager at 7:00 eats.
    let mut rows2 = [RoutineRow::default(); 1];
    rows2[0].needs[0] = 1.0;
    let d = decide(
        &b,
        &mut th,
        &[7.0, 0.0, 0.0, 0.0, 1.0],
        &cands[..1],
        &mut rows2,
        None,
        1,
    );
    assert_eq!(name(&b, &d[0]), "eat");
    assert_eq!(rows2[0].block_id, 1);
    // A plain call applies the schedule too (it is pure features).
    let mut dec = [Decision::default()];
    th.think_batch(
        &b,
        1,
        None,
        &[23.0, 0.0, 0.0, 0.0, 1.0],
        0,
        &cands[..1],
        &mut dec,
        1,
    )
    .unwrap();
    assert!(["sleep", "rest", "idle", "flee"].contains(&name(&b, &dec[0]).as_str()));
}

/// A villager's needs decay every decided pulse and fall when a verb that
/// satisfies them wins; the values steer the day.
#[test]
fn needs_decay_drive_and_are_satisfied() {
    let b = villager();
    let mut th = CpuThinker::new(&b, 1, 0).unwrap();
    let cands = [row(7, &b, None)];
    let mut rows = [RoutineRow::default()];
    let mut ate = 0;
    let mut slept = 0;
    let mut max_hunger = 0.0f32;
    for pulse in 0..240u64 {
        let hour = (pulse as f32 * 0.5) % 24.0;
        let before = rows[0];
        let d = decide(
            &b,
            &mut th,
            &[hour, 0.0, 0.0, 0.5, 1.0],
            &cands,
            &mut rows,
            None,
            pulse,
        );
        let v = name(&b, &d[0]);
        ate += usize::from(v == "eat");
        slept += usize::from(v == "sleep");
        max_hunger = max_hunger.max(rows[0].needs[0]);
        // The exact step: (v + decay) - satisfied, clamped.
        let sat = if v == "eat" { 0.25 } else { 0.0 };
        assert_eq!(
            rows[0].needs[0],
            ((before.needs[0] + 0.02) - sat).clamp(0.0, 1.0)
        );
        assert!(rows[0].needs.iter().all(|x| (0.0..=1.0).contains(x)));
        assert_eq!(rows[0].needs[3..], [0.0; 5]);
    }
    assert!(ate > 10 && slept > 10, "ate {ate}, slept {slept}");
    assert!(
        max_hunger < 1.0,
        "hunger reached {max_hunger} (ate {ate}, slept {slept})"
    );

    // A bad need value fails the row: it keeps its decision and its state.
    let mut bad = [RoutineRow::default()];
    bad[0].needs[0] = 1.5;
    let mut dec = [Decision {
        verb_id: 0,
        action_id: 3,
        target_id: NO_ID,
        waypoint_id: NO_ID,
        score: 0.5,
    }];
    let rep = th
        .think_batch_routine(
            &b,
            &mut bad,
            None,
            1,
            1,
            None,
            &[12.0, 0.0, 0.0, 0.0, 0.0],
            0,
            &cands,
            &mut dec,
            1,
        )
        .unwrap();
    assert_eq!(rep.rows_failed, 1);
    assert_eq!(bad[0].needs[0], 1.5);
    assert_eq!(dec[0].action_id, 3);
    let mut bad = [RoutineRow {
        reserved: [0, 0, 1, 0, 0],
        ..RoutineRow::default()
    }];
    let rep = th
        .think_batch_routine(
            &b,
            &mut bad,
            None,
            1,
            1,
            None,
            &[12.0, 0.0, 0.0, 0.0, 0.0],
            0,
            &cands,
            &mut dec,
            1,
        )
        .unwrap();
    assert_eq!(rep.rows_failed, 1);
}

/// One commander, two leaders, four members each: orders travel one rank
/// per pulse, expire, and resolve by priority then issuer.
#[test]
fn orders_flow_down_the_chain_one_rank_per_pulse() {
    let b = squad();
    let fb = order_code("fall_back");
    let atk = order_code("attack_point");
    let n = 11;
    let mut th = CpuThinker::new(&b, n as u32, 0).unwrap();
    let mut board = OrderBoard::new(3).unwrap();
    let all = ["advance", "hold", "retreat", "take_cover", "shoot"];
    let lead = [
        "advance",
        "hold",
        "retreat",
        "take_cover",
        "shoot",
        "order_attack",
        "order_fall_back",
    ];
    let mut cands = Vec::new();
    let mut rows = vec![RoutineRow::default(); n];
    for (i, r) in rows.iter_mut().enumerate() {
        let legal: &[&str] = if i < 3 { &lead } else { &all };
        cands.push(row(100 + i as u32, &b, Some(legal)));
        match i {
            0 => r.lead_group_id = 0,
            1 | 2 => {
                r.group_id = 0;
                r.lead_group_id = i as u32;
            }
            _ => r.group_id = 1 + (i as u32 - 3) / 4,
        }
    }
    // The enemy is strong: the commander orders a fall back.
    let feats: Vec<f32> = (0..n)
        .flat_map(|i| {
            if i == 0 {
                [0.0, 0.1, 0.95, 0.5]
            } else {
                [0.0, 0.6, 0.4, 0.5]
            }
        })
        .collect();
    let d = decide(&b, &mut th, &feats, &cands, &mut rows, Some(&mut board), 10);
    assert_eq!(name(&b, &d[0]), "order_fall_back");
    assert_eq!(rows[0].issued_code, fb);
    // Nobody acts on it in the pulse it was issued.
    assert!(rows[1..].iter().all(|r| r.order_code == NO_ORDER));
    assert_eq!(board.get(0).unwrap().order_code, fb);
    assert_eq!(board.get(1).unwrap().order_code, NO_ORDER);
    // Pulse 11: the leaders hear it and relay it.
    let d = decide(&b, &mut th, &feats, &cands, &mut rows, Some(&mut board), 11);
    for i in 1..3 {
        assert_eq!(rows[i].order_code, fb);
        assert_eq!(rows[i].order_issuer, 100);
        assert_eq!(name(&b, &d[i]), "order_fall_back");
    }
    assert!(rows[3..].iter().all(|r| r.order_code == NO_ORDER));
    // Pulse 12: the members fall back, though they think they are winning.
    let d = decide(&b, &mut th, &feats, &cands, &mut rows, Some(&mut board), 12);
    for i in 3..n {
        assert_eq!(rows[i].order_code, fb);
        assert!(["retreat", "take_cover"].contains(&name(&b, &d[i]).as_str()));
    }
    // A member under heavy fire may ignore the order (paying its cost).
    let mut hot = feats.clone();
    hot[3 * 4] = 0.95;
    let _ = decide(&b, &mut th, &hot, &cands, &mut rows, Some(&mut board), 13);
    assert_eq!(rows[3].order_ignored, 1);
    assert_eq!(rows[4].order_ignored, 0);

    // Expiry: the board's slot for squad 1 runs out 8 pulses after the
    // last relay if nobody repeats it.
    let slot = board.get(1).unwrap();
    assert_eq!(slot.expires_pulse, slot.issued_pulse + 8);

    // Competing orders: a lower priority from another issuer does not
    // replace an active one, a higher one does, whatever the row order.
    let mut b2 = OrderBoard::new(1).unwrap();
    b2.set(
        0,
        OrderSlot {
            order_code: atk,
            priority: 1,
            issuer: 50,
            reserved: 0,
            issued_pulse: 0,
            expires_pulse: 100,
        },
    )
    .unwrap();
    let mut one = [RoutineRow {
        group_id: 0,
        ..RoutineRow::default()
    }];
    let d = decide(
        &b,
        &mut th,
        &[0.0, 0.6, 0.4, 0.5],
        &cands[3..4],
        &mut one,
        Some(&mut b2),
        5,
    );
    assert_eq!(one[0].order_code, atk);
    assert_eq!(name(&b, &d[0]), "advance");
}

/// The same NPCs in another row order (and split over two calls in the
/// same pulse) give the same decisions, routine rows and board.
#[test]
fn routine_calls_do_not_depend_on_row_order() {
    let b = squad();
    let n = 11usize;
    let run = |perm: &[usize], split: bool| {
        let mut th = CpuThinker::new(&b, n as u32, 0).unwrap();
        let mut board = OrderBoard::new(3).unwrap();
        let lead = [
            "advance",
            "hold",
            "retreat",
            "take_cover",
            "shoot",
            "order_attack",
            "order_fall_back",
        ];
        let mut rows = vec![RoutineRow::default(); n];
        let mut out = vec![(Decision::default(), RoutineRow::default()); n];
        for pulse in 0..20u64 {
            let mut cands = Vec::new();
            let mut feats = Vec::new();
            let mut prow = Vec::new();
            for &i in perm {
                cands.push(row(
                    100 + i as u32,
                    &b,
                    Some(&lead[..if i < 3 { 7 } else { 5 }]),
                ));
                let x = ((i as u64 * 7 + pulse * 3) % 10) as f32 / 10.0;
                feats.extend_from_slice(&[x * 0.9, 0.3 + 0.05 * (pulse % 7) as f32, 0.5, x]);
                let mut r = rows[i];
                match i {
                    0 => r.lead_group_id = 0,
                    1 | 2 => {
                        r.group_id = 0;
                        r.lead_group_id = i as u32;
                    }
                    _ => r.group_id = 1 + (i as u32 - 3) / 4,
                }
                prow.push(r);
            }
            let mut dec = vec![Decision::default(); n];
            let cut = if split { 5 } else { n };
            for (lo, hi) in [(0, cut), (cut, n)] {
                if lo == hi {
                    continue;
                }
                th.think_batch_routine(
                    &b,
                    &mut prow[lo..hi],
                    Some(&mut board),
                    pulse,
                    pulse,
                    None,
                    &feats[lo * 4..hi * 4],
                    0,
                    &cands[lo..hi],
                    &mut dec[lo..hi],
                    (hi - lo) as u32,
                )
                .unwrap();
            }
            for (k, &i) in perm.iter().enumerate() {
                rows[i] = prow[k];
                out[i] = (dec[k], prow[k]);
            }
        }
        (out, board.slots().to_vec())
    };
    let base: Vec<usize> = (0..n).collect();
    let want = run(&base, false);
    let rev: Vec<usize> = (0..n).rev().collect();
    let mixed = [5, 0, 9, 2, 7, 1, 10, 3, 8, 4, 6];
    for (p, split) in [
        (&rev[..], false),
        (&mixed[..], false),
        (&base[..], true),
        (&rev[..], true),
    ] {
        let got = run(p, split);
        assert_eq!(got.1, want.1, "board");
        for i in 0..n {
            assert_eq!(got.0[i].0.action_id, want.0[i].0.action_id, "npc {i}");
            assert_eq!(got.0[i].0.score.to_bits(), want.0[i].0.score.to_bits());
            assert_eq!(got.0[i].1, want.0[i].1, "routine row {i}");
        }
    }
}

#[test]
fn routine_mistakes_name_their_line() {
    let base = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0\n\
safe_action = a\nsurvive_action = a\nfeatures = hour, x\n";
    let cases = [
        ("need h decay 2\naction a\n", "decay"),
        ("action a\nneed h decay 0.1\n", "header"),
        (
            "need h decay 0.1 satisfied_by b 0.5\naction a\n",
            "unknown action 'b'",
        ),
        ("action a\n  need q 1.0\n", "unknown need"),
        (
            "need h decay 0.1\nneed h 1.0\naction a\n",
            "inside an action",
        ),
        ("action a\nblock 1..2 x\n", "schedule"),
        ("action a\nschedule hour\nblock 3..3 x\n", "different times"),
        (
            "action a\nschedule hour period 24\nblock 1..30 x\n",
            "different times",
        ),
        ("action a\nschedule nope\nblock 1..2 x\n", "unknown feature"),
        ("action a\nschedule hour\n", "at least one"),
        (
            "action a\nschedule hour\nblock 1..2 x legal b\n",
            "unknown action 'b'",
        ),
        ("action a\nwhen order = go\n", "when order"),
        ("action a\nwhen order go bias a 1\n", "when order"),
        ("action a\n  issue go priority x\n", "whole number"),
        ("action a\n  issue go expires 0\n", "out of range"),
        ("action a\nignore_orders when x > 1\n", "cost"),
        (
            "action a\nignore_orders when y > 1 cost 1\n",
            "unknown feature",
        ),
    ];
    for (tail, want) in cases {
        let text = format!("{base}{tail}");
        let e = Brain::from_text(&text).unwrap_err().to_string();
        assert!(e.contains(want), "{tail:?}: {e}");
        assert!(e.contains("line"), "{tail:?}: {e}");
    }
    // An old brain whose verb is called 'block' or 'need' still loads.
    let old = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0\n\
safe_action = block\nsurvive_action = need\nfeatures = x\nstyles = calm, angry\n\
action block\n  feature x 1.0\naction need\n  bias 0.5\nstyle angry\n  block bias 2.0\n  need bias 1.0\n";
    let b = Brain::from_text(old).unwrap();
    assert!(b.routine().is_empty());
    assert_eq!(b.action_names(), ["block", "need"]);
}

#[test]
fn routine_lint_warnings() {
    let base = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0\n\
safe_action = a\nsurvive_action = a\nfeatures = hour, x\nrange hour 0 24\nrange x 0 1\n";
    let codes = |tail: &str| -> Vec<&'static str> {
        let b = Brain::from_text(&format!("{base}{tail}")).unwrap();
        lint(&b).into_iter().map(|w| w.code).collect()
    };
    let w = codes(
        "action a\n  feature x 1.0\naction b\n  feature x -1.0\n\
schedule hour\nblock 0..12 am\nblock 10..20 pm\n",
    );
    assert!(w.contains(&"schedule-overlap"), "{w:?}");
    assert!(w.contains(&"schedule-gap"), "{w:?}");
    let w = codes(
        "action a\n  feature x 1.0\naction b\n  feature x -1.0\n\
schedule hour\nblock 22..12 night\nblock 12..22 day\n",
    );
    assert!(
        !w.contains(&"schedule-overlap") && !w.contains(&"schedule-gap"),
        "{w:?}"
    );
    let w = codes(
        "need h decay 0.1\naction a\n  feature x 1.0\n  need h 1.0\naction b\n  feature x -1.0\n",
    );
    assert!(w.contains(&"need-unsatisfied"), "{w:?}");
    let w = codes(
        "need h decay 0.1 satisfied_by a 0.5\naction a\n  feature x 1.0\naction b\n  feature x -1.0\n",
    );
    assert!(w.contains(&"need-unread"), "{w:?}");
    // Orders: one brain issues 'go', another reads 'stop'.
    let issuer = Brain::from_text(&format!(
        "{base}action a\n  feature x 1.0\n  issue go\naction b\n  feature x -1.0\n"
    ))
    .unwrap();
    let reader = Brain::from_text(&format!(
        "{base}action a\n  feature x 1.0\naction b\n  feature x -1.0\nwhen order = stop legal a\n"
    ))
    .unwrap();
    let w = lint_orders(&[&issuer, &reader]);
    let c: Vec<&str> = w.iter().map(|w| w.code).collect();
    assert_eq!(c, ["order-unread", "order-never-issued"], "{w:#?}");
    assert!(w[0].message.contains("'go'"));
}

/// A routine call recorded into a replay re-decides bit for bit,
/// decisions, needs, orders and all; an edited routine row is caught.
#[test]
fn routine_replays_re_decide_bit_for_bit() {
    let b = squad();
    let ad = ObservationAdapter::from_text(SQUAD_ADAPTER, &b).unwrap();
    let n = 7usize;
    let mut th = CpuThinker::new(&b, n as u32, 0).unwrap();
    let mut log = ReplayLog::new(&b, &ad, 1 << 20, n as u32).unwrap();
    let mut board = OrderBoard::new(2).unwrap();
    let mut rows = vec![RoutineRow::default(); n];
    rows[0].lead_group_id = 0;
    for r in &mut rows[1..] {
        r.group_id = 0;
    }
    let mut live = vec![Decision::default(); n];
    for pulse in 0..12u64 {
        let cands: Vec<NpcCandidates> = (0..n).map(|i| row(i as u32, &b, None)).collect();
        let raw: Vec<f32> = (0..n)
            .flat_map(|i| {
                let x = ((i as u64 + pulse) % 5) as f32 / 5.0;
                if i == 0 && pulse < 6 {
                    [0.0, 0.1, 1.0, 0.0]
                } else {
                    [x, 0.5, 0.4, 1.0 - x]
                }
            })
            .collect();
        let rows_in = rows.clone();
        let board_in = board.slots().to_vec();
        let mut fresh = live.clone();
        let rep = th
            .think_batch_routine(
                &b,
                &mut rows,
                Some(&mut board),
                pulse,
                pulse,
                Some(&ad),
                &raw,
                4,
                &cands,
                &mut fresh,
                n as u32,
            )
            .unwrap();
        log.record_routine(
            pulse,
            pulse,
            &raw,
            4,
            &cands,
            &live,
            &fresh,
            &rep,
            th.row_modes(),
            &rows_in,
            &rows,
            &board_in,
        )
        .unwrap();
        live = fresh;
    }
    let bytes = log.to_bytes();
    assert_eq!(
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        ekit_core::replay::REPLAY_FORMAT_VERSION
    );
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.records.len(), 12);
    assert!(file.records.iter().all(|r| r.routine.is_some()));
    let rep = file.replay().unwrap();
    assert_eq!(rep.mismatched_records, 0, "{rep:?}");
    // Some order was issued and read along the way.
    assert!(file
        .records
        .iter()
        .any(|r| r.routine.as_ref().unwrap().rows_out[1].order_code != NO_ORDER));
    // Edit one recorded need value: the replay names the record and row.
    let mut edited = file.clone();
    edited.records[4].routine.as_mut().unwrap().rows_out[2].issued_code ^= 1;
    let rep = edited.replay().unwrap();
    assert_eq!(rep.mismatched_records, 1);
    assert_eq!((rep.first_mismatch_record, rep.first_mismatch_row), (4, 2));
}
