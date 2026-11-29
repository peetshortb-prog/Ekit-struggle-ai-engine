//! Game request 2 (`ekt_replay_reader_*`, experimental): a recording reads
//! back through the C ABI call by call, with the inputs, NPC candidates,
//! scored candidates, chosen indices, decisions and report the file holds;
//! the conformance replays read back to the digest `ekt_replay_digest_file`
//! gives; truncated and corrupt files are refused, never a panic.

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::ptr;

use ekit_core::replay::ThinkCall;
use ekit_core::{
    Brain, Candidate, CandidateRun, CpuThinker, Decision, Inputs, NpcCandidates,
    ObservationAdapter, ReplayFile, ReplayLog, ReplayRecord, ThinkArgs, ThinkOut, NO_ID,
};
use ekt::*;

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");
const FIELDS: usize = 5;
const ROWS: usize = 12;

/// A recording of `ticks` think calls: plain, Q16.16 and with candidates
/// (and their chosen indices) in turn.
fn recording(ticks: u64) -> Vec<u8> {
    let brain = Brain::from_text(BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 22, ROWS as u32).unwrap();
    let mut th = CpuThinker::new(&brain, ROWS as u32, 64).unwrap();
    let mut live = vec![Decision::default(); ROWS];
    let mut s = 0x5eed_0002u64;
    let mut f = |lo: f32, hi: f32| {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        lo + (hi - lo) * ((s >> 33) % 10_000) as f32 / 10_000.0
    };
    for t in 0..ticks {
        let raw: Vec<f32> = (0..ROWS * FIELDS).map(|_| f(0.0, 10.0)).collect();
        let q16: Vec<i32> = raw.iter().map(|&x| (x * 65536.0) as i32).collect();
        let mut npcs = Vec::new();
        let mut runs = Vec::new();
        let mut list = Vec::new();
        for (r, prev) in live.iter().enumerate() {
            let mut c = NpcCandidates {
                npc_id: 100 + r as u32,
                last_verb_id: prev.verb_id,
                ..NpcCandidates::default()
            };
            c.legal_count = 4;
            c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
            npcs.push(c);
            let first = list.len() as u32;
            for k in 0..(r % 4) as u32 {
                list.push(Candidate {
                    id: 9_000 + t as u32 * 100 + first + k,
                    action_id: NO_ID,
                    score: f(-0.5, 0.5),
                    features: [f(0.0, 2.0), f(0.0, 1.0), 0.0, 0.0],
                    token_slot_id: 0,
                });
            }
            runs.push(CandidateRun {
                first,
                count: list.len() as u32 - first,
            });
        }
        let inputs = if t % 3 == 1 {
            Inputs::Q16_16(&q16)
        } else {
            Inputs::F32(&raw)
        };
        let scored = t % 3 == 2;
        let before = live.clone();
        let mut chosen = vec![0u32; ROWS];
        let mut args = ThinkArgs::new(&npcs, inputs)
            .adapter(&ad, FIELDS)
            .state_version(500 + t);
        if scored {
            args = args.candidates(&runs, &list);
        }
        let rep = th
            .think(
                &brain,
                args,
                ThinkOut::new(&mut live).candidate(&mut chosen),
            )
            .unwrap();
        let mut call = ThinkCall::new(500 + t, inputs, FIELDS, &npcs, &before, &live, &rep);
        if scored {
            call = call.candidates(&runs, &list).out_candidate(&chosen);
        }
        log.record_think(&call).unwrap();
    }
    log.to_bytes()
}

struct Reader(*mut EktReplayReader);
impl Drop for Reader {
    fn drop(&mut self) {
        unsafe { ekt_replay_reader_destroy(self.0) };
    }
}

fn open_memory(bytes: &[u8]) -> (EktStatus, Reader) {
    let mut r = ptr::null_mut();
    let st = unsafe { ekt_replay_reader_open_memory(bytes.as_ptr(), bytes.len(), &mut r) };
    (st, Reader(r))
}

fn blank() -> EktReplayCall {
    // SAFETY: integers, floats and pointers; all-zero bits are valid.
    let mut c: EktReplayCall = unsafe { std::mem::zeroed() };
    c.struct_size = std::mem::size_of::<EktReplayCall>() as u32;
    c
}

fn next(r: &Reader) -> Option<EktReplayCall> {
    let mut has = 7u32;
    let mut c = blank();
    assert_eq!(
        unsafe { ekt_replay_reader_next(r.0, &mut has, &mut c) },
        EktStatus::Ok
    );
    assert_eq!(c.struct_size as usize, std::mem::size_of::<EktReplayCall>());
    (has == 1).then_some(c)
}

/// The array `p` of `n` elements (empty when `n` is 0, where `p` is NULL).
fn view<'a, T>(p: *const T, n: u32) -> &'a [T] {
    if n == 0 {
        assert!(p.is_null());
        return &[];
    }
    assert!(!p.is_null());
    // SAFETY: the reader is alive and was not called since `next`.
    unsafe { std::slice::from_raw_parts(p, n as usize) }
}

fn dec_bits(d: &[EktDecision]) -> Vec<[u32; 5]> {
    d.iter()
        .map(|d| {
            [
                d.verb_id,
                d.action_id,
                d.target_id,
                d.waypoint_id,
                d.score.to_bits(),
            ]
        })
        .collect()
}

fn core_dec_bits(d: &[Decision]) -> Vec<[u32; 5]> {
    d.iter()
        .map(|d| {
            [
                d.verb_id,
                d.action_id,
                d.target_id,
                d.waypoint_id,
                d.score.to_bits(),
            ]
        })
        .collect()
}

/// The bytes of `s` (plain `#[repr(C)]` rows of integers and floats).
fn bytes<T>(s: &[T]) -> &[u8] {
    // SAFETY: any initialised memory reads as bytes.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

/// `c` is `rec` as the core decoded it: every array byte for byte, the
/// report's recorded words, and each flag and `left_out` bit worked out
/// from the core's record (not from `c.flags`).
fn check_call(c: &EktReplayCall, rec: &ReplayRecord, at: &str) {
    let t = rec.think.as_ref();
    let fixed = t.is_some_and(|t| t.fixed.is_some());
    let want_left_out = [
        (
            t.is_some_and(|t| t.outcomes.is_some()),
            EKT_REPLAY_RECORD_OUTCOMES,
        ),
        (rec.modes.is_some(), EKT_REPLAY_RECORD_MODES),
        (
            rec.life.is_some() || !rec.life_ops.is_empty(),
            EKT_REPLAY_RECORD_LIFE,
        ),
        (rec.squad.is_some(), EKT_REPLAY_RECORD_SQUAD),
        (rec.routine.is_some(), EKT_REPLAY_RECORD_ROUTINE),
        (!rec.perception.is_empty(), EKT_REPLAY_RECORD_PERCEPTION),
        (fixed, EKT_REPLAY_RECORD_FIXED_POINT),
        (
            t.is_some_and(|t| t.extra_target_count > 0),
            EKT_REPLAY_RECORD_TARGET_SIDE,
        ),
    ]
    .iter()
    .filter(|(on, _)| *on)
    .fold(0, |a, (_, b)| a | b);
    assert_eq!(c.left_out, want_left_out, "{at}");
    let runs = t.and_then(|t| t.candidate_runs.as_deref());
    let chosen = t.and_then(|t| t.out_candidate.as_deref());
    let want_flags = want_left_out
        | [
            (t.is_some(), EKT_REPLAY_RECORD_THINK),
            (runs.is_some(), EKT_REPLAY_RECORD_CANDIDATES),
            (chosen.is_some(), EKT_REPLAY_RECORD_CHOSEN),
            (t.is_some_and(|t| t.checked), EKT_REPLAY_RECORD_CHECKED),
        ]
        .iter()
        .filter(|(on, _)| *on)
        .fold(0, |a, (_, b)| a | b);
    assert_eq!(c.flags, want_flags, "{at}");
    assert_eq!(c.input_format != EKT_INPUT_F32, fixed, "{at}");
    assert_eq!(c.rows as usize, rec.candidates.len(), "{at}");
    assert_eq!(c.row_stride as usize, rec.row_stride, "{at}");
    assert_eq!(c.state_version, rec.state_version, "{at}");
    assert_eq!(bytes(view(c.inputs, c.input_len)), bytes(&rec.raw), "{at}");
    assert_eq!(bytes(view(c.npcs, c.rows)), bytes(&rec.candidates), "{at}");
    assert_eq!(bytes(view(c.before, c.rows)), bytes(&rec.before), "{at}");
    assert_eq!(bytes(view(c.after, c.rows)), bytes(&rec.after), "{at}");
    match runs {
        Some(runs) => {
            let list = &t.unwrap().candidate_list;
            assert_eq!(bytes(view(c.candidate_runs, c.rows)), bytes(runs), "{at}");
            assert_eq!(
                bytes(view(c.candidate_list, c.candidate_count)),
                bytes(list),
                "{at}"
            );
        }
        None => {
            assert!(
                c.candidate_runs.is_null() && c.candidate_list.is_null(),
                "{at}"
            );
            assert_eq!(c.candidate_count, 0, "{at}");
        }
    }
    match chosen {
        Some(ch) => assert_eq!(view(c.chosen, c.rows), ch, "{at}"),
        None => assert!(c.chosen.is_null(), "{at}"),
    }
    let r = &rec.report;
    assert_eq!(
        [
            c.report.rows_processed,
            c.report.rows_failed,
            c.report.rows_no_legal,
            c.report.trace_count,
            c.report.used_gpu,
            c.report.reserved,
        ],
        [
            r.rows_processed,
            r.rows_failed,
            r.rows_no_legal,
            r.trace_count,
            r.used_gpu,
            r.reserved,
        ],
        "{at}"
    );
    assert_eq!(
        (c.report.measured_cpu_ns, c.report.state_version),
        (r.measured_cpu_ns, r.state_version),
        "{at}"
    );
    assert_eq!((c.reserved, c.reserved_tail), (0, [0; 4]), "{at}");
}

#[test]
fn every_call_reads_back_as_the_file_holds_it() {
    let bytes = recording(6);
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    let (st, r) = open_memory(&bytes);
    assert_eq!(st, EktStatus::Ok);
    let mut n = 0;
    while let Some(c) = next(&r) {
        let rec = &file.records[n];
        assert_eq!(c.index as usize, n);
        assert_eq!(c.rows as usize, ROWS);
        assert_eq!(c.row_stride as usize, FIELDS);
        assert_eq!(c.input_len as usize, ROWS * FIELDS);
        assert_eq!(c.state_version, 500 + n as u64);
        assert_eq!(c.report.rows_processed, rec.report.rows_processed);
        assert_eq!(c.report.measured_cpu_ns, 0);
        check_call(&c, rec, &format!("call {n}"));
        assert_eq!(c.report.measured_cpu_ns, 0);
        // Only the Q16.16 calls leave something out: their integers.
        let fixed = if n % 3 == 1 {
            EKT_REPLAY_RECORD_FIXED_POINT
        } else {
            0
        };
        assert_eq!(c.left_out, fixed);
        assert_eq!((c.reserved, c.reserved_tail), (0, [0; 4]));
        // A call without options is stored as a plain record.
        assert_eq!(c.flags & EKT_REPLAY_RECORD_THINK != 0, n % 3 != 0);
        let want_fmt = if n % 3 == 1 {
            EKT_INPUT_Q16_16
        } else {
            EKT_INPUT_F32
        };
        assert_eq!(c.input_format, want_fmt);
        let raw = view(c.inputs, c.input_len);
        assert!(raw
            .iter()
            .zip(&rec.raw)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let npcs = view(c.npcs, c.rows);
        assert!(npcs
            .iter()
            .zip(&rec.candidates)
            .all(|(a, b)| a.npc_id == b.npc_id && a.legal_count == b.legal_count));
        let after = view(c.after, c.rows);
        assert_eq!(dec_bits(view(c.before, c.rows)), core_dec_bits(&rec.before));
        assert_eq!(dec_bits(after), core_dec_bits(&rec.after));
        if n % 3 == 2 {
            assert_ne!(c.flags & EKT_REPLAY_RECORD_CANDIDATES, 0);
            assert_ne!(c.flags & EKT_REPLAY_RECORD_CHOSEN, 0);
            let th = rec.think.as_ref().unwrap();
            let runs = view(c.candidate_runs, c.rows);
            let list = view(c.candidate_list, c.candidate_count);
            let chosen = view(c.chosen, c.rows);
            assert_eq!(list.len(), th.candidate_list.len());
            assert!(list
                .iter()
                .zip(&th.candidate_list)
                .all(|(a, b)| a.id == b.id && a.score.to_bits() == b.score.to_bits()));
            assert_eq!(chosen, &th.out_candidate.as_ref().unwrap()[..]);
            // The chosen candidate is the decision's target.
            for row in 0..ROWS {
                if chosen[row] != NO_ID {
                    let cand = list[(runs[row].first + chosen[row]) as usize];
                    assert_eq!(after[row].target_id, cand.id);
                }
            }
        } else {
            assert_eq!(c.flags & EKT_REPLAY_RECORD_CANDIDATES, 0);
            assert!(c.candidate_runs.is_null() && c.candidate_list.is_null());
            assert!(c.chosen.is_null());
        }
        n += 1;
    }
    assert_eq!(n, file.records.len());
    assert_eq!(n, 6);
    // After the end it stays at the end.
    assert!(next(&r).is_none());
}

#[test]
fn a_small_struct_size_and_null_arguments_are_refused() {
    let bytes = recording(2);
    let (st, r) = open_memory(&bytes);
    assert_eq!(st, EktStatus::Ok);
    let mut has = 5u32;
    let mut c = blank();
    c.struct_size = 8;
    unsafe {
        assert_eq!(
            ekt_replay_reader_next(r.0, &mut has, &mut c),
            EktStatus::InvalidArgument
        );
        // Nothing written, `has` included.
        assert_eq!((has, c.struct_size, c.rows), (5, 8, 0));
        let mut c = blank();
        assert_eq!(
            ekt_replay_reader_next(ptr::null_mut(), &mut has, &mut c),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_replay_reader_next(r.0, ptr::null_mut(), &mut c),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_replay_reader_next(r.0, &mut has, ptr::null_mut()),
            EktStatus::NullPointer
        );
        let mut out = ptr::null_mut();
        assert_eq!(
            ekt_replay_reader_open_memory(ptr::null(), 4, &mut out),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_replay_reader_open_file(ptr::null(), &mut out),
            EktStatus::NullPointer
        );
        assert!(out.is_null());
        ekt_replay_reader_destroy(ptr::null_mut());
    }
    // A refused call moved nothing: the first call is still next.
    assert_eq!(next(&r).unwrap().index, 0);
}

#[test]
fn truncated_and_corrupt_recordings_are_refused_without_a_panic() {
    let bytes = recording(4);
    // Every cut: refused with a plain status and no handle.
    for cut in 0..bytes.len() {
        let (st, r) = open_memory(&bytes[..cut]);
        assert_eq!(st, EktStatus::InvalidArgument, "cut at {cut}");
        assert!(r.0.is_null());
    }
    // Flipped bits anywhere: refused, or read to the end; never a panic.
    let mut refused = 0;
    for at in (0..bytes.len()).step_by(7) {
        let mut bad = bytes.clone();
        bad[at] ^= 0x5a;
        let (st, r) = open_memory(&bad);
        match st {
            EktStatus::Ok => while next(&r).is_some() {},
            EktStatus::InvalidArgument => refused += 1,
            other => panic!("byte {at}: {other:?}"),
        }
    }
    assert!(refused > 0);
    let (st, r) = open_memory(b"not a replay file at all, not at all");
    assert_eq!(st, EktStatus::InvalidArgument);
    assert!(r.0.is_null());
    // A missing file: the status `ekt_replay_check_file` gives for it.
    let missing = CString::new("no/such/file.ekreplay").unwrap();
    let mut out = ptr::null_mut();
    let mut rep = EktReplayReport::default();
    let want = unsafe { ekt_replay_check_file(missing.as_ptr(), &mut rep) };
    assert_ne!(want, EktStatus::Ok);
    assert_eq!(
        unsafe { ekt_replay_reader_open_file(missing.as_ptr(), &mut out) },
        want
    );
    assert!(out.is_null());
}

/// FNV-1a 64 over each decision, as `ekt_replay_digest_file` digests the
/// decisions it re-decided.
fn digest(h: &mut u64, d: &[EktDecision]) {
    for d in d {
        for w in [
            d.verb_id,
            d.action_id,
            d.target_id,
            d.waypoint_id,
            d.score.to_bits(),
        ] {
            for b in w.to_le_bytes() {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x100_0000_01b3);
            }
        }
    }
}

fn replays(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            matches!(
                p.extension().and_then(|x| x.to_str()),
                Some("ekreplay" | "uaereplay")
            )
        })
        .collect();
    v.sort();
    v
}

/// The conformance replays (every format, 1 to 13) and the golden battles:
/// each opens from its file exactly when the core decodes it, reads every
/// call, and a file that re-decides bit for bit (no mismatch, no life
/// state in its digest) reads back to `ekt_replay_digest_file`'s digest.
#[test]
fn the_conformance_replays_read_back_to_the_checked_digest() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut files = replays(&root.join("conformance/vectors/replay"));
    files.extend(replays(&root.join("crates/ekit-core/tests/golden")));
    let (mut opened, mut digested) = (0, 0);
    for p in &files {
        let c = CString::new(p.to_str().unwrap()).unwrap();
        let core = ReplayFile::from_bytes(&std::fs::read(p).unwrap());
        let mut r = ptr::null_mut();
        let st = unsafe { ekt_replay_reader_open_file(c.as_ptr(), &mut r) };
        let r = Reader(r);
        let Ok(file) = core else {
            assert_eq!(st, EktStatus::InvalidArgument, "{p:?}");
            continue;
        };
        assert_eq!(st, EktStatus::Ok, "{p:?}");
        opened += 1;
        let (mut n, mut h, mut life) = (0, 0xcbf2_9ce4_8422_2325u64, false);
        while let Some(call) = next(&r) {
            let after = view(call.after, call.rows);
            assert_eq!(dec_bits(after), core_dec_bits(&file.records[n].after));
            digest(&mut h, after);
            life |= call.flags & EKT_REPLAY_RECORD_LIFE != 0;
            check_call(&call, &file.records[n], &format!("{p:?} call {n}"));
            n += 1;
        }
        assert_eq!(n, file.records.len(), "{p:?}");
        let mut rep = EktReplayReport::default();
        let mut want = 0u64;
        let st = unsafe { ekt_replay_digest_file(c.as_ptr(), &mut rep, &mut want) };
        if st == EktStatus::Ok && rep.mismatched_records == 0 && !life {
            assert_eq!(h, want, "{p:?}");
            digested += 1;
        }
    }
    assert!(opened >= 20, "{opened} of {} opened", files.len());
    assert!(digested >= 15, "{digested} digests compared");
}

#[test]
fn replay_reader_marks_format15_target_side_in_flags_and_left_out() {
    let mut btxt = String::from(
        "brain_version = 1\n\
         schema_version = 1\n\
         min_format = 20\n\
         confidence_threshold = 0.0\n\
         safe_action = hold\n\
         survive_action = hold\n\
         features = dist\n\
         target_features = tf0, tf1, tf2, tf3, tf4, tf5\n\
         action hold\n\
           bias 0.0\n\
         action strike\n\
           bias 0.1\n\
           target tf5 1.0\n",
    );
    btxt.push_str("  feature dist 0.2\n");
    let brain = Brain::from_text(&btxt).unwrap();
    let ad =
        ObservationAdapter::from_text("schema_version = 1\nmap dist -> dist\n", &brain).unwrap();
    let mut th = CpuThinker::new(&brain, 2, 0).unwrap();
    let mut npc = NpcCandidates {
        npc_id: 1,
        legal_count: 2,
        target_mask: 0b1,
        ..NpcCandidates::default()
    };
    npc.legal_verbs[..2].copy_from_slice(&[0, 1]);
    npc.target_ids[0] = 9;
    let npcs = [npc];
    let row_extra = vec![0.5f32; 32 * 2];
    let extra = ekit_core::ExtraTargetFeatures {
        count: 2,
        row_features: &row_extra,
        cand_features: &[],
    };
    let inputs = [1.0f32];
    let before = [Decision {
        verb_id: NO_ID,
        action_id: NO_ID,
        target_id: NO_ID,
        waypoint_id: NO_ID,
        score: 0.0,
    }];
    let mut after = before;
    let rep = th
        .think(
            &brain,
            ThinkArgs::new(&npcs, &inputs[..])
                .adapter(&ad, 1)
                .state_version(1)
                .with_extra_target_features(extra),
            ThinkOut::new(&mut after),
        )
        .unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 20, 2).unwrap();
    log.record_think(
        &ThinkCall::new(1, &inputs[..], 1, &npcs, &before, &after, &rep)
            .extra_target_features(extra),
    )
    .unwrap();
    let bytes = log.to_bytes();
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 15);

    let mut r = ptr::null_mut();
    assert_eq!(
        unsafe { ekt_replay_reader_open_memory(bytes.as_ptr(), bytes.len(), &mut r) },
        EktStatus::Ok
    );
    let r = Reader(r);
    let call = next(&r).expect("one recorded call");
    assert_ne!(call.flags & EKT_REPLAY_RECORD_TARGET_SIDE, 0);
    assert_ne!(call.left_out & EKT_REPLAY_RECORD_TARGET_SIDE, 0);
}
