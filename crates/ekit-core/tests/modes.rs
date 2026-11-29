//! Modes: named states with transitions, hysteresis and per-mode verbs,
//! styles and biases (brain format 15).

use ekit_core::compact::{expand, CompactRow, CompactTarget};
use ekit_core::explain::{explain_row, mode_text};
use ekit_core::lint::lint;
use ekit_core::{
    Brain, CpuThinker, Decision, LifeTable, ModeState, NpcCandidates, ObservationAdapter,
    ReplayFile, ReplayLog, NO_ID,
};

const GUARD: &str = include_str!("../../../examples/stealth_guard_modes.brain");
const ADAPTER: &str = "schema_version = 1\n\
map noise -> noise scale=1 bias=0 default=0\n\
map seen -> seen scale=1 bias=0 default=0\n\
map hp -> hp_ratio scale=1 bias=0 default=1\n\
map cover -> cover scale=1 bias=0 default=5\n\
map alarm -> alarm scale=1 bias=0 default=0\n";

fn guard() -> Brain {
    Brain::from_text(GUARD).unwrap()
}

/// Every verb legal, one target.
fn row(npc: u32, brain: &Brain, mode: ModeState) -> NpcCandidates {
    let mut c = NpcCandidates {
        npc_id: npc,
        trace_sample: 1,
        target_mask: 1,
        mode_id: mode.mode_id,
        mode_age_pulses: mode.mode_age_pulses,
        ..NpcCandidates::default()
    };
    c.target_ids[0] = 9;
    c.target_features[0] = 10.0;
    let a = brain.action_count() as usize;
    c.legal_count = a as u32;
    for v in 0..a {
        c.legal_verbs[v] = v as u32;
    }
    c
}

fn names(b: &Brain) -> Vec<String> {
    b.mode_names()
}

#[test]
fn the_guard_parses_lints_clean_and_round_trips() {
    let b = guard();
    assert_eq!(
        names(&b),
        ["unaware", "suspicious", "searching", "alert", "giving_up"]
    );
    assert_eq!(b.modes().transitions.len(), 11);
    let warnings = lint(&b);
    assert!(warnings.is_empty(), "{warnings:#?}");
    let text = b.to_text().unwrap();
    let again = Brain::from_text(&text).unwrap();
    assert_eq!(again, b, "text round trip\n{text}");
    let bytes = Brain::from_bytes(&b.to_bytes()).unwrap();
    assert_eq!(bytes, b, "binary round trip");
    assert_eq!(b.mode_id("alert"), Some(3));
}

/// Drive one guard through its alert levels, pulse by pulse, feeding the
/// returned mode back like a game.
#[test]
fn a_guard_walks_its_alert_levels() {
    let b = guard();
    let mut th = CpuThinker::new(&b, 4, 4).unwrap();
    let mut state = ModeState::default();
    let mut dec = [Decision::default()];
    let mut seen_modes = Vec::new();
    // (noise, seen) per pulse.
    let script: Vec<(f32, f32)> = [
        vec![(0.0, 0.0); 2],  // unaware: patrol
        vec![(0.5, 0.0); 4],  // a noise: suspicious, then searching (after 3)
        vec![(0.7, 0.0); 2],  // loud: searching
        vec![(0.2, 0.9); 1],  // spotted: alert
        vec![(0.0, 0.0); 12], // lost: alert holds 6, back to searching after 8
        vec![(0.0, 0.0); 14], // quiet: giving_up after 12, then unaware
    ]
    .concat();
    for (p, &(noise, seen)) in script.iter().enumerate() {
        let feats = [noise, seen, 1.0, 5.0, 0.0];
        let c = row(1, &b, state);
        th.think_batch(&b, p as u64, None, &feats, 5, &[c], &mut dec, 1)
            .unwrap();
        let m = th.row_modes()[0];
        assert_eq!(m.from_mode_id, state.mode_id);
        let md = &b.modes().modes[m.mode_id as usize];
        assert!(
            md.allows(dec[0].action_id as usize),
            "pulse {p}: '{}' is not legal in mode {}",
            b.action_names()[dec[0].action_id as usize],
            md.name
        );
        let t = th.traces()[0];
        assert_eq!(
            (t.mode_id, t.mode_from_id, t.mode_transition),
            (m.mode_id, m.from_mode_id, m.transition)
        );
        assert_eq!(t.style_id, b.row_style(0, false, m.mode_id));
        if seen_modes.last() != Some(&m.mode_id) {
            seen_modes.push(m.mode_id);
        }
        state = m;
    }
    let path: Vec<&str> = seen_modes
        .iter()
        .map(|&m| b.modes().modes[m as usize].name.as_str())
        .collect();
    assert_eq!(
        path,
        [
            "unaware",
            "suspicious",
            "searching",
            "alert",
            "searching",
            "giving_up",
            "unaware"
        ]
    );
}

#[test]
fn min_stay_holds_and_an_interrupt_cuts_through() {
    let b = guard();
    let mut th = CpuThinker::new(&b, 1, 0).unwrap();
    let alert = b.mode_id("alert").unwrap();
    let mut dec = [Decision::default()];
    // In alert 2 pulses, nothing seen: min_stay 6 (and after 8) hold it.
    let c = row(1, &b, ModeState::kept(alert, 2));
    th.think_batch(
        &b,
        0,
        None,
        &[0.0, 0.0, 1.0, 5.0, 0.0],
        5,
        &[c],
        &mut dec,
        1,
    )
    .unwrap();
    assert_eq!(th.row_modes()[0], ModeState::kept(alert, 3));
    // Suspicious, interrupted: the first transition ('* -> alert when
    // interrupt') fires at once.
    let sus = b.mode_id("suspicious").unwrap();
    let mut c = row(1, &b, ModeState::kept(sus, 0));
    c.interrupt = 1;
    th.think_batch(
        &b,
        0,
        None,
        &[0.0, 0.0, 1.0, 5.0, 0.0],
        5,
        &[c],
        &mut dec,
        1,
    )
    .unwrap();
    let m = th.row_modes()[0];
    assert_eq!((m.mode_id, m.mode_age_pulses, m.transition), (alert, 1, 1));
    // The interrupt forces survive_action (flee), legal in alert.
    assert_eq!(dec[0].action_id, b.verb_id("flee").unwrap());
}

#[test]
fn rows_with_bad_mode_words_fail_and_keep_their_state() {
    let b = guard();
    let mut th = CpuThinker::new(&b, 2, 0).unwrap();
    let kept = Decision {
        verb_id: 0,
        action_id: 0,
        target_id: 9,
        waypoint_id: NO_ID,
        score: 0.25,
    };
    let mut dec = [kept, kept];
    let bad = row(2, &b, ModeState::kept(99, 4));
    let good = row(1, &b, ModeState::default());
    let feats = [0.0, 0.0, 1.0, 5.0, 0.0, 0.0, 0.0, 1.0, 5.0, 0.0];
    let r = th
        .think_batch(&b, 0, None, &feats, 5, &[good, bad], &mut dec, 2)
        .unwrap();
    assert_eq!((r.rows_processed, r.rows_failed), (1, 1));
    assert_eq!(dec[1], kept);
    assert_eq!(th.row_modes()[1], ModeState::kept(99, 4));
    // A brain without modes takes only zeros there.
    let no_modes = GUARD.replace(
        "modes = unaware, suspicious, searching, alert, giving_up\n",
        "",
    );
    let plain = Brain::from_text(no_modes.split("\n# Alert levels").next().unwrap()).unwrap();
    assert!(!plain.has_modes());
    let mut th = CpuThinker::new(&plain, 2, 0).unwrap();
    let r = th
        .think_batch(
            &plain,
            0,
            None,
            &feats,
            5,
            &[good, row(2, &plain, ModeState::kept(0, 1))],
            &mut dec,
            2,
        )
        .unwrap();
    assert_eq!((r.rows_processed, r.rows_failed), (1, 1));
    assert_eq!(th.row_modes()[0], ModeState::default());
}

/// A seeded crowd of guards over many pulses: the plain, life, compact
/// and threaded paths give the same decisions and modes.
#[test]
fn every_think_path_decides_the_same_modes() {
    let b = guard();
    let rows = 600usize;
    let mut one = CpuThinker::new(&b, rows as u32, 0).unwrap();
    let mut two = CpuThinker::with_threads(&b, rows as u32, 0, 2).unwrap();
    let mut life_th = CpuThinker::new(&b, rows as u32, 0).unwrap();
    let mut life = LifeTable::new(rows as u32).unwrap();
    let residents: Vec<u32> = (0..rows as u32).collect();
    let mut states = vec![ModeState::default(); rows];
    let mut live = vec![Decision::default(); rows];
    let mut seed = 7u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 40) as u32) as f32 / (1u32 << 24) as f32
    };
    let mut transitions = 0;
    let mut visited = vec![false; b.modes().count() as usize];
    for pulse in 0..30u64 {
        let mut feats = Vec::with_capacity(rows * 5);
        let mut cands = Vec::with_capacity(rows);
        for (i, st) in states.iter().enumerate() {
            feats.extend_from_slice(&[
                rnd(),
                rnd() * rnd(),
                rnd(),
                rnd() * 10.0,
                (i % 7 == 0) as u32 as f32,
            ]);
            let mut c = row(i as u32, &b, *st);
            c.interrupt = u32::from(rnd() < 0.03);
            c.last_verb_id = live[i].action_id;
            cands.push(c);
        }
        let mut d1 = live.clone();
        one.think_batch(&b, pulse, None, &feats, 5, &cands, &mut d1, rows as u32)
            .unwrap();
        let mut d2 = live.clone();
        two.think_batch(&b, pulse, None, &feats, 5, &cands, &mut d2, rows as u32)
            .unwrap();
        let mut d3 = live.clone();
        life_th
            .think_batch_life(
                &b,
                &mut life,
                &residents,
                pulse,
                pulse,
                None,
                &feats,
                5,
                &cands,
                &mut d3,
                rows as u32,
            )
            .unwrap();
        assert_eq!(d1, d2);
        assert_eq!(d1, d3);
        assert_eq!(one.row_modes(), two.row_modes());
        assert_eq!(one.row_modes(), life_th.row_modes());
        // Compact rows: the same candidates, packed.
        let crow: Vec<CompactRow> = cands
            .iter()
            .enumerate()
            .map(|(i, c)| CompactRow {
                npc_id: c.npc_id,
                interrupt: c.interrupt,
                trace_sample: 1,
                last_verb_id: c.last_verb_id,
                prev_verb_id: NO_ID,
                first_target: i as u32,
                target_count: 1,
                first_legal: 0,
                legal_count: b.action_count(),
                mode_id: c.mode_id,
                mode_age_pulses: c.mode_age_pulses,
                ..CompactRow::default()
            })
            .collect();
        let tg: Vec<CompactTarget> = (0..rows)
            .map(|_| CompactTarget {
                id: 9,
                score: 0.0,
                features: [
                    10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
            })
            .collect();
        let legal: Vec<u32> = (0..b.action_count()).collect();
        let mut full = vec![NpcCandidates::default(); rows];
        expand(&crow, &tg, &[], &legal, &mut full).unwrap();
        let mut d4 = live.clone();
        let mut th4 = CpuThinker::new(&b, rows as u32, 0).unwrap();
        th4.think_batch(&b, pulse, None, &feats, 5, &full, &mut d4, rows as u32)
            .unwrap();
        assert_eq!(d1, d4);
        assert_eq!(one.row_modes(), th4.row_modes());
        transitions += one.row_modes().iter().filter(|m| m.transition != 0).count();
        for m in one.row_modes() {
            visited[m.mode_id as usize] = true;
        }
        states.copy_from_slice(one.row_modes());
        live = d1;
    }
    assert!(transitions > 100, "only {transitions} transitions");
    for (m, &v) in visited.iter().enumerate() {
        assert!(v, "mode {m} never entered");
    }
}

#[test]
fn modes_work_under_considerations_scoring() {
    let text = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.0\n\
scoring = considerations\nsafe_action = wait\nfeatures = noise\nstyles = calm, keen\n\
modes = calm, alarmed\n\
action wait\n  consider noise curve points 0:1 1:0.2\n\
action look\n  consider noise curve points 0:0.1 1:1\n\
action run\n  weight 0.5\n  consider noise curve points 0:0.5 1:0.5\n\
style keen\n  look weight 2.0\n\
transition calm -> alarmed when noise >= 0.5\n\
transition alarmed -> calm when noise < 0.2 after 2 pulses\n\
mode alarmed\n  legal look run\n  style keen\n  bias run 1.2\n";
    let b = Brain::from_text(text).unwrap();
    assert_eq!(Brain::from_text(&b.to_text().unwrap()).unwrap(), b);
    let mut th = CpuThinker::new(&b, 1, 1).unwrap();
    let mut d = [Decision::default()];
    let mut c = row(1, &b, ModeState::default());
    c.target_mask = 0;
    th.think_batch(&b, 0, None, &[0.1], 1, &[c], &mut d, 1)
        .unwrap();
    assert_eq!((th.row_modes()[0].mode_id, d[0].action_id), (0, 0));
    th.think_batch(&b, 0, None, &[0.6], 1, &[c], &mut d, 1)
        .unwrap();
    // Alarmed: wait is not legal; run's 0.25 + 1.2 beats look's keen 2 * 0.64.
    assert_eq!(th.row_modes()[0].mode_id, 1);
    assert_eq!(th.traces()[0].style_id, 1);
    assert_eq!(b.action_names()[d[0].action_id as usize], "run");
    assert!((d[0].score - (0.5f32 * 0.5 + 1.2)).abs() < 1e-6);
}

#[test]
fn explain_names_the_transition_and_why() {
    let b = guard();
    let ad = ObservationAdapter::from_text(ADAPTER, &b).unwrap();
    let sus = b.mode_id("suspicious").unwrap();
    let c = row(1, &b, ModeState::kept(sus, 4));
    let raw = [0.8, 0.0, 1.0, 5.0, 0.0];
    let x = explain_row(&b, Some(&ad), &raw, &c, Decision::default(), None).unwrap();
    assert_eq!(x.mode.mode_id, b.mode_id("searching").unwrap());
    assert_eq!(x.mode.transition, 5);
    let fired: Vec<u32> = x
        .transitions
        .iter()
        .filter(|t| t.fired)
        .map(|t| t.transition)
        .collect();
    assert_eq!(fired, [5]);
    // The searching mode's legal list and the wary style.
    assert_eq!(x.style, b.style_id("wary").unwrap());
    for v in &x.verbs {
        assert_eq!(
            v.legal,
            b.modes().modes[x.mode.mode_id as usize].allows(v.action as usize)
        );
    }
    let text = mode_text(&b, &c, &x);
    assert!(
        text.contains("mode searching: entered from suspicious by transition 5"),
        "{text}"
    );
    assert!(text.contains("noise = 0.8 > 0.6 yes"), "{text}");
    assert!(
        text.contains("transition 6 (line 109) -> unaware: waiting: after 6 pulses"),
        "{text}"
    );
    // The bias line shows up as the verb's mode term.
    let s = explain_row(
        &b,
        Some(&ad),
        &raw,
        &row(1, &b, ModeState::kept(sus, 0)),
        Decision::default(),
        None,
    )
    .unwrap();
    let inv = b.verb_id("investigate").unwrap() as usize;
    assert_eq!(s.verbs[inv].mode_term, 0.5);
}

#[test]
fn lint_finds_mode_mistakes() {
    let text = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.1\n\
safe_action = a\nfeatures = x, y\nrange x 0 1\nrange y 0 1\nmodes = m0, m1, m2, m3\n\
action a\n  feature x 1.0\n  feature y 1.0\naction b\n  consider x curve step at=2\n\
transition m0 -> m1 when x > 2\n\
transition m1 -> m0 when interrupt\n\
mode m1\n  legal b\n  min_stay 4\n\
mode m2\n  legal a\n  bias b 1.0\n";
    let b = Brain::from_text(text).unwrap();
    let w = lint(&b);
    let codes: Vec<&str> = w.iter().map(|w| w.code).collect();
    for code in [
        "unreachable-mode",
        "mode-no-legal",
        "min-stay-exit",
        "mode-condition-range",
        "idle-mode-bias",
    ] {
        assert!(codes.contains(&code), "{code} missing from {w:#?}");
    }
    let unreachable: Vec<&String> = w
        .iter()
        .filter(|w| w.code == "unreachable-mode")
        .map(|w| &w.message)
        .collect();
    assert_eq!(unreachable.len(), 2, "m2 and m3: {unreachable:?}");
    assert!(
        w.iter().any(|w| w
            .message
            .starts_with("line 14: transition 1: 'x > 2' is never true")),
        "{w:#?}"
    );
    let dead_end = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.1\n\
safe_action = a\nfeatures = x\nmodes = calm, dead\naction a\n  feature x 1.0\n\
transition calm -> dead when x > 0.5\n";
    let codes: Vec<&str> = lint(&Brain::from_text(dead_end).unwrap())
        .iter()
        .map(|w| w.code)
        .collect();
    assert_eq!(codes, ["mode-no-exit"]);
}

#[test]
fn mode_mistakes_name_their_line() {
    let base = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.1\n\
safe_action = a\nfeatures = x\nmodes = calm, alert\naction a\n  feature x 1.0\n";
    let cases = [
        (
            "transition calm -> nowhere when x > 1\n",
            "unknown mode 'nowhere'",
        ),
        (
            "transition calm -> alert when mana > 1\n",
            "unknown feature 'mana'",
        ),
        ("transition calm -> calm when x > 1\n", "another mode"),
        ("transition calm -> alert\n", "a 'when' condition or 'after"),
        (
            "transition calm -> alert when x = 1\n",
            "op is <, <=, > or >=",
        ),
        ("mode alert\n  legal b\n", "unknown action 'b'"),
        ("mode alert\n  feature x 1.0\n", "a mode block holds"),
        ("mode alert\n  style keen\n", "needs 'styles = ...'"),
        ("mode alert\naction b\n", "'mode' blocks come last"),
        (
            "mode alert\n  min_stay 1\n  min_stay 2\n",
            "two min_stay lines",
        ),
        ("mode ghost\n", "unknown mode 'ghost'"),
    ];
    for (tail, want) in cases {
        let e = Brain::from_text(&format!("{base}{tail}"))
            .unwrap_err()
            .to_string();
        assert!(e.contains(want), "{tail:?}: {e}");
        assert!(
            e.contains("line 9") || e.contains("line 10") || e.contains("line 11"),
            "{tail:?}: {e}"
        );
    }
    // No spaces needed around the operators.
    let b = Brain::from_text(&format!(
        "{base}transition calm->alert when x>=1 after 2 pulses\n"
    ))
    .unwrap();
    assert_eq!(b.modes().transitions[0].after, 2);
    assert!(Brain::from_text("brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.1\nsafe_action = a\nfeatures = x\naction a\ntransition a -> b when x > 1\n")
        .unwrap_err()
        .to_string()
        .contains("put 'modes = a, b, ...' before"));
}

#[test]
fn a_replay_records_and_re_decides_modes() {
    let b = guard();
    let ad = ObservationAdapter::from_text(ADAPTER, &b).unwrap();
    let mut th = CpuThinker::new(&b, 2, 0).unwrap();
    let mut log = ReplayLog::new(&b, &ad, 1 << 20, 2).unwrap();
    let mut states = [ModeState::default(); 2];
    let mut live = [Decision::default(); 2];
    for p in 0..6u64 {
        let raw = [0.5, 0.0, 1.0, 5.0, 0.0, 0.0, 0.9, 1.0, 5.0, 0.0];
        let cands = [row(1, &b, states[0]), row(2, &b, states[1])];
        let mut fresh = live;
        let rep = th
            .think_batch(&b, p, Some(&ad), &raw, 5, &cands, &mut fresh, 2)
            .unwrap();
        log.record_modes(p, &raw, 5, &cands, &live, &fresh, &rep, th.row_modes())
            .unwrap();
        states.copy_from_slice(th.row_modes());
        live = fresh;
    }
    let bytes = log.to_bytes();
    assert_eq!(
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        ekit_core::replay::REPLAY_FORMAT_VERSION
    );
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert!(file.brain.has_modes());
    assert!(file.records.iter().all(|r| r.modes.is_some()));
    assert_eq!(file.replay().unwrap().mismatched_records, 0);
    // A changed transition shows up as a mismatch, even where the decision
    // does not change.
    let mut tampered = file.clone();
    tampered.records[2].modes.as_mut().unwrap()[0].mode_age_pulses += 1;
    let rep = tampered.replay().unwrap();
    assert_eq!(
        (
            rep.mismatched_records,
            rep.first_mismatch_record,
            rep.first_mismatch_row
        ),
        (1, 2, 0)
    );
}
