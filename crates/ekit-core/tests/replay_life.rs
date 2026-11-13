//! Replay format 8 (11 with the planner words): a recording of calls on the life path re-decides bit for
//! bit (decisions, modes and every resident's state after each call), any
//! trimmed window of it re-decides on its own, and the replay says what
//! differed first when something did.

mod common;

use common::life_battle::{self, Faults, PULSES, ROWS};
use ekit_core::replay::mismatch;
use ekit_core::{
    resident_info, trim_replay, Brain, LifeOp, ReplayFile, LIFE_ROW_WORDS, LIFE_ROW_WORDS_V8, NO_ID,
};

/// The format the file had before format 13 (the log writes 13; expanded
/// it is the format the older writer chose).
fn version(bytes: &[u8]) -> u32 {
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 13);
    let old = ekit_core::expand_replay(bytes).unwrap();
    u32::from_le_bytes(old[8..12].try_into().unwrap())
}

#[test]
fn a_life_recording_re_decides_decisions_and_resident_state() {
    let (bytes, _, table) = life_battle::record(8 << 20, Faults::default());
    assert_eq!(version(&bytes), 11);
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.records.len() as u64, PULSES);
    assert!(file.records.iter().all(|r| r.life.is_some()));
    // Both record shapes: with and without the rows' modes.
    assert!(file.records.iter().any(|r| r.modes.is_some()));
    assert!(file.records.iter().any(|r| r.modes.is_none()));
    // The events between calls are there, in order, with the forget.
    let ops: Vec<LifeOp> = file
        .records
        .iter()
        .flat_map(|r| r.life_ops.clone())
        .collect();
    assert!(ops
        .iter()
        .any(|o| matches!(o, LifeOp::Forget { resident: 15 })));
    assert!(ops.len() > 20, "{} events", ops.len());
    let rep = file.replay().unwrap();
    assert_eq!(
        (
            rep.mismatched_records,
            rep.first_mismatch_kind,
            rep.life_records
        ),
        (0, mismatch::NONE, PULSES as u32),
        "record {} row {} kind {}",
        rep.first_mismatch_record,
        rep.first_mismatch_row,
        rep.first_mismatch_kind
    );
    // The last record's after-state is the game's table.
    let last = file.records.last().unwrap().life.as_ref().unwrap();
    for (k, &r) in last.residents.iter().enumerate() {
        assert_eq!(last.row_after(k), &table.row_words(r).unwrap()[..]);
        assert_eq!(last.info_after(k).unwrap(), table.info(r).unwrap());
    }
}

#[test]
fn life_really_ran_goals_plans_memory_and_deadlines() {
    let (bytes, _, _) = life_battle::record(8 << 20, Faults::default());
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    let brain = Brain::from_text(life_battle::COMPANION).unwrap();
    let mut goals = std::collections::BTreeSet::new();
    let (mut steps, mut remembered, mut interrupted, mut deadline) = (false, false, false, false);
    for r in &file.records {
        let l = r.life.as_ref().unwrap();
        for k in 0..l.residents.len() {
            let i = l.info_after(k).unwrap();
            goals.insert(i.goal_id);
            steps |= i.plan_step > 0;
            remembered |= i.memory_len > 0;
            interrupted |= i.interrupted != 0;
            // The last word is the goal pass's change: 2 = deadline passed.
            deadline |= l.row_after(k)[LIFE_ROW_WORDS_V8 - 1] == 2;
        }
    }
    for g in ["stay_close", "make_camp", "survive"] {
        assert!(
            goals.contains(&brain.goal_id(g).unwrap()),
            "goal {g} never active"
        );
    }
    assert!(steps && remembered && interrupted && deadline);
}

#[test]
fn a_trimmed_life_window_re_decides_on_its_own() {
    let (bytes, _, _) = life_battle::record(8 << 20, Faults::default());
    for keep in [1u64, 5, 23, 40, PULSES - 1, PULSES, PULSES + 9] {
        let cut = trim_replay(&bytes, keep).unwrap();
        let file = ReplayFile::from_bytes(&cut).unwrap();
        let kept = keep.min(PULSES);
        assert_eq!(file.records.len() as u64, kept);
        assert_eq!(u64::from(file.dropped_before), PULSES - kept);
        let rep = file.replay().unwrap();
        assert_eq!(rep.mismatched_records, 0, "keep {keep}: {rep:?}");
        // The window is the end of the whole recording, record for record.
        let whole = ReplayFile::from_bytes(&bytes).unwrap();
        let tail = &whole.records[(PULSES - kept) as usize..];
        for (a, b) in file.records.iter().zip(tail) {
            assert_eq!(a.state_version, b.state_version);
            assert_eq!(a.life, b.life);
            assert_eq!(a.life_ops, b.life_ops);
        }
    }
    // Trimming to nothing leaves a valid file of no calls.
    let none = ReplayFile::from_bytes(&trim_replay(&bytes, 0).unwrap()).unwrap();
    assert_eq!(none.records.len(), 0);
    assert_eq!(u64::from(none.dropped_before), PULSES);
}

#[test]
fn a_small_ring_that_dropped_old_calls_still_re_decides() {
    // Room for about a dozen calls of six rows: the ring wraps many times.
    let (bytes, _, _) = life_battle::record(120_000, Faults::default());
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert!(file.dropped_before > 0);
    assert_eq!(
        u64::from(file.dropped_before) + file.records.len() as u64,
        PULSES
    );
    let rep = file.replay().unwrap();
    assert_eq!(rep.mismatched_records, 0, "{rep:?}");
}

#[test]
fn an_event_pushed_without_recording_is_counted_not_a_mismatch() {
    let (bytes, _, _) = life_battle::record(
        8 << 20,
        Faults {
            unrecorded_events_at: Some(25),
        },
    );
    let rep = ReplayFile::from_bytes(&bytes).unwrap().replay().unwrap();
    // Every call still re-decides (the record carries the state with the
    // event), but the replay says the table changed behind its back.
    assert_eq!(rep.mismatched_records, 0, "{rep:?}");
    assert_eq!(
        (
            rep.unrecorded_life_records,
            rep.first_unrecorded_life_record
        ),
        (1, 25),
        "{rep:?}"
    );
    // A clean recording has none, and neither does any trimmed window of it.
    let (clean, _, _) = life_battle::record(8 << 20, Faults::default());
    let rep = ReplayFile::from_bytes(&clean).unwrap().replay().unwrap();
    assert_eq!(
        (
            rep.unrecorded_life_records,
            rep.first_unrecorded_life_record
        ),
        (0, u32::MAX)
    );
    let cut = trim_replay(&clean, 17).unwrap();
    let rep = ReplayFile::from_bytes(&cut).unwrap().replay().unwrap();
    assert_eq!(rep.unrecorded_life_records, 0);
    // Calls missing in between (a live buffer with gaps) show the same way.
    let mut gappy = ReplayFile::from_bytes(&clean).unwrap();
    gappy.records.remove(30);
    let rep = gappy.replay().unwrap();
    assert_eq!(
        (rep.mismatched_records, rep.unrecorded_life_records),
        (0, 1)
    );
}

#[test]
fn a_resident_that_comes_out_differently_is_named() {
    let (bytes, _, _) = life_battle::record(8 << 20, Faults::default());
    let mut file = ReplayFile::from_bytes(&bytes).unwrap();
    // Record 33, row 4: claim the resident ended on another plan step.
    let l = file.records[33].life.as_mut().unwrap();
    let mut info = resident_info(l.row_after(4)).unwrap();
    let step_word = 2 + ekit_core::PLAN_LEN;
    l.after[4 * LIFE_ROW_WORDS + step_word] ^= 1;
    info.plan_step ^= 1;
    assert_eq!(l.info_after(4).unwrap(), info);
    let rep = file.replay().unwrap();
    assert_eq!(rep.first_mismatch_record, 33);
    assert_eq!(rep.first_mismatch_row, 4);
    assert_eq!(rep.first_mismatch_kind, mismatch::RESIDENT);
    // One bad record is one mismatch; the next call starts from what the
    // file says it started from, which no longer follows from record 33.
    assert_eq!(rep.mismatched_records, 1, "{rep:?}");
    assert_eq!(
        (
            rep.unrecorded_life_records,
            rep.first_unrecorded_life_record
        ),
        (1, 34)
    );
}

#[test]
fn a_log_without_life_keeps_its_old_format() {
    // Life events alone make a format-11 file; no life at all stays 6.
    let brain = Brain::from_text(life_battle::COMPANION).unwrap();
    let ad =
        ekit_core::ObservationAdapter::from_text(life_battle::COMPANION_ADAPTER, &brain).unwrap();
    let log = ekit_core::ReplayLog::new(&brain, &ad, 1 << 20, 4).unwrap();
    // An empty log is still the format-6 file (the live-attach hello).
    assert_eq!(
        u32::from_le_bytes(log.to_bytes()[8..12].try_into().unwrap()),
        6
    );
    let mut log2 = log.clone();
    let mut t = ekit_core::LifeTable::new(4).unwrap();
    t.push_event_recorded(&mut log2, 2, 1).unwrap();
    assert_eq!(version(&log2.to_bytes()), 11);
    let used = log2.bytes_used();
    // A bad resident is refused and records nothing.
    assert!(t.push_event_recorded(&mut log2, 9, 1).is_err());
    assert!(t.clear_recorded(&mut log2, 9).is_err());
    assert_eq!(log2.bytes_used(), used);
    assert_eq!(t.info(2).unwrap().memory[0], 1);
    assert_eq!(t.info(2).unwrap().memory[1], NO_ID);
}

#[test]
fn resident_words_round_trip_and_bad_words_are_refused() {
    let (_, _, table) = life_battle::record(8 << 20, Faults::default());
    let mut t = ekit_core::LifeTable::new(32).unwrap();
    for r in 0..32 {
        let w = table.row_words(r).unwrap();
        t.set_row_words(r, &w).unwrap();
        assert_eq!(t.row_words(r).unwrap(), w);
        assert_eq!(t.info(r).unwrap(), table.info(r).unwrap());
    }
    let mut w = table.row_words(12).unwrap();
    w[LIFE_ROW_WORDS_V8 - 3] = 9; // more remembered events than the ring holds
    assert!(t.set_row_words(12, &w).is_err());
    assert!(t.set_row_words(12, &w[..5]).is_err());
    assert_eq!(t.row_words(12).unwrap(), table.row_words(12).unwrap());
}

#[test]
fn damaged_life_files_are_refused_not_panicked() {
    let (bytes, _, _) = life_battle::record(1 << 20, Faults::default());
    // Every cut point fails cleanly (the header says how many words).
    for cut in (36..bytes.len()).step_by(97) {
        assert!(ReplayFile::from_bytes(&bytes[..cut]).is_err());
        assert!(trim_replay(&bytes[..cut], 3).is_err());
    }
}

#[test]
fn a_decoded_life_file_re_encodes_to_the_same_bytes() {
    // What a live stream or a converter does: decode, re-encode each record
    // (life ops, then the call, with the after-states as words).
    let (bytes, _, _) = life_battle::record(8 << 20, Faults::default());
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    let mut log =
        ekit_core::ReplayLog::new(&file.brain, &file.adapter, 8 << 20, ROWS as u32).unwrap();
    let mut t = ekit_core::LifeTable::new(life_battle::RESIDENTS).unwrap();
    for r in &file.records {
        for op in &r.life_ops {
            match *op {
                LifeOp::Remember { resident, event } => {
                    t.push_event_recorded(&mut log, resident, event).unwrap()
                }
                LifeOp::Forget { resident } => t.clear_recorded(&mut log, resident).unwrap(),
                LifeOp::SetFacts { resident, facts } => {
                    t.set_facts_recorded(&mut log, resident, facts).unwrap()
                }
            }
        }
        let l = r.life.as_ref().unwrap();
        log.set_plan_budget(l.plan_budget);
        log.record_life_words(
            r.state_version,
            &r.raw,
            r.row_stride,
            &r.candidates,
            &r.before,
            &r.after,
            &r.report,
            r.modes.as_deref(),
            l.pulse,
            &l.residents,
            &l.before,
            &l.after,
        )
        .unwrap();
    }
    assert_eq!(log.to_bytes(), bytes);
    // And re-deciding a record through the one entry point gives the
    // recorded decisions and resident states.
    let r = &file.records[37];
    let mut th = ekit_core::CpuThinker::new(&file.brain, ROWS as u32, 0).unwrap();
    let mut dec = r.before.clone();
    let (_, run) = r
        .think(
            &mut th,
            &file.brain,
            Some(&file.adapter),
            &r.raw,
            r.row_stride,
            &r.candidates,
            &mut dec,
        )
        .unwrap();
    let run = run.expect("a life call");
    assert_eq!(dec, r.after);
    assert_eq!(r.life.as_ref().unwrap().first_resident_mismatch(&run), None);
    assert_eq!(
        run.info(2).unwrap(),
        r.life.as_ref().unwrap().info_after(2).unwrap()
    );
}

#[test]
fn the_replay_digest_takes_life_through_the_lockstep_life_hash() {
    let (bytes, _, _) = life_battle::record(8 << 20, Faults::default());
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    let (rep, got) = file.replay_with_digest().unwrap();
    assert_eq!(rep.mismatched_records, 0);
    // The same digest computed from the file: FNV-1a 64 over each record's
    // decisions, then the EKIT-AIHASH v1 life hash (seed 0) of its
    // residents after the call, as 8 little-endian bytes.
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut eat = |b: &[u8]| {
        for &x in b {
            h ^= u64::from(x);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for r in &file.records {
        for d in &r.after {
            for w in [
                d.verb_id,
                d.action_id,
                d.target_id,
                d.waypoint_id,
                d.score.to_bits(),
            ] {
                eat(&w.to_le_bytes());
            }
        }
        let l = r.life.as_ref().unwrap();
        let mut seen: Vec<u32> = Vec::new();
        let mut t = ekit_core::LifeTable::new(ROWS as u32).unwrap();
        for (k, &res) in l.residents.iter().enumerate() {
            if !seen.contains(&res) {
                t.set_row_words(seen.len() as u32, l.row_after(k)).unwrap();
                seen.push(res);
            }
        }
        eat(&t.state_hash(0).to_le_bytes());
    }
    assert_eq!(got, h);
    // Life is in it: decisions alone digest differently.
    assert_ne!(
        got,
        ekit_core::decisions_digest(file.records.iter().flat_map(|r| &r.after))
    );
}
