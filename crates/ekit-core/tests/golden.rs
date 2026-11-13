//! The determinism contract: a battle recorded on one machine re-decides to
//! the same bits on every other.
//!
//! `tests/golden/battle.uaereplay` was recorded once (on Linux x86_64) from a
//! fixed, seeded battle: the sample role plus a variant with every curve
//! kind, two styles, interrupts, masked verbs and rows with nothing legal.
//! CI runs this file on Linux x86_64, macOS ARM and Windows x86_64. If any of
//! them decides a single bit differently, the promise is broken and this
//! test says where.
//!
//! After a deliberate change to the decision math, bump
//! `dmath::DECISION_MATH_VERSION` and rewrite the file:
//! `EKT_WRITE_GOLDEN=1 cargo test -p ekit-core --test golden`.

use std::path::PathBuf;

mod common;

use ekit_core::dmath::DECISION_MATH_VERSION;
use ekit_core::{
    Brain, CpuThinker, Decision, NpcCandidates, ObservationAdapter, ReplayFile, ReplayLog, NO_ID,
};

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");
const FIELDS: usize = 5;
const ROWS: usize = 48;
const PULSES: u64 = 12;

/// The committed digests, one per golden replay: the same file the
/// desync-check kit reads, so the test and the kit can not drift.
const DIGESTS: &str = include_str!("golden/digests.txt");

/// `(file name, digest)` for every line of `golden/digests.txt`.
fn golden_digests() -> Vec<(&'static str, u64)> {
    DIGESTS
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let mut it = l.split_whitespace();
            let name = it.next().unwrap();
            let hex = it
                .next()
                .expect("digests.txt: a file name without a digest");
            let d = u64::from_str_radix(hex.trim_start_matches("0x"), 16)
                .expect("digests.txt: digest is not hex");
            (name, d)
        })
        .collect()
}

/// The committed digest of one golden replay.
fn golden_digest(name: &str) -> u64 {
    golden_digests()
        .into_iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("tests/golden/digests.txt has no line for {name}"))
        .1
}

/// FNV-1a over every recorded decision's bits, oldest first: one number that
/// any platform can compare (the digest of `battle.uaereplay`).
fn golden() -> u64 {
    golden_digest("battle.uaereplay")
}

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/battle.uaereplay")
}

/// The sample role with all four curve kinds on top.
fn curved_brain() -> Brain {
    let text = BRAIN
        .replacen(
            "action flee\n  feature hp_ratio -2.0\n  feature threat_level 1.5\n",
            "action flee\n  feature hp_ratio -2.0 curve clamp lo=0.0 hi=0.6\n  feature threat_level 6.0 curve logistic mid=1.6 k=9\n  feature threat_level 0.5\n",
            1,
        )
        .replacen(
            "action flank\n  feature hp_ratio 0.5\n  feature ammo_ratio 1.0\n  feature cover_dist 1.5\n",
            "action flank\n  feature hp_ratio 0.5 curve points 0:0 0.4:0.2 0.7:1 1:1\n  feature ammo_ratio 1.0 curve step at=0.3\n  feature cover_dist 1.5\n",
            1,
        )
        // Decision version 3 language: a consider gate (ammo vetoes and
        // ramps advancing up to full by 40% ammo), a per-verb switch cost and a keep bonus.
        .replacen(
            "  target distance -0.5\n",
            "  target distance -0.5\n  consider ammo_ratio curve points 0:0 0.4:1\n  switch_cost 0.5\n",
            1,
        )
        .replacen(
            "action hold_cover\n  bias 0.5\n",
            "action hold_cover\n  bias 0.5\n  keep_bonus 0.75\n",
            1,
        )
        // ABI 10 language: commitment timing and a curve on a target line.
        .replacen(
            "  target threat -1.0\n",
            "  target threat -1.0 curve clamp lo=0.0 hi=2.0\n  min_commit 2\n",
            1,
        )
        .replacen("action flee\n", "action flee\n  cooldown 3\n", 1);
    let brain = Brain::from_text(&text).unwrap();
    assert_eq!(
        brain.considers().len(),
        1,
        "the sample brain changed; update the consider edit"
    );
    assert!(brain.has_verb_switching());
    assert!(brain.has_verb_timing());
    assert_eq!(brain.target_curves().len(), 1);
    assert_eq!(
        brain.curves().len(),
        4,
        "the sample brain changed; update the curve edits"
    );
    brain
}

/// A seeded battle: the same rows on every machine (integer LCG, values
/// built with exact f32 operations).
fn record_battle() -> (Vec<u8>, Vec<Decision>) {
    record_battle_with(&curved_brain(), false)
}

/// The battle with any brain of the sample role's features and styles;
/// `seeded` gives every other NPC a `variety_seed`.
fn record_battle_with(brain: &Brain, seeded: bool) -> (Vec<u8>, Vec<Decision>) {
    let brain = brain.clone();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let mut th = CpuThinker::new(&brain, ROWS as u32, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 4 << 20, ROWS as u32).unwrap();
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
    let mut seed = 0x5eed_u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 40) as u32) as f32 / (1u32 << 24) as f32
    };
    let aggressive = brain.style_id("aggressive").unwrap();
    // The game's verb clock: pulses on the current verb, and the verb before.
    let mut age = [0u32; ROWS];
    let mut prev = [NO_ID; ROWS];
    let mut all = Vec::new();
    for pulse in 0..PULSES {
        let mut raw = Vec::with_capacity(ROWS * FIELDS);
        let mut cands = Vec::with_capacity(ROWS);
        #[allow(clippy::needless_range_loop)] // i also numbers the NPC and picks its style
        for i in 0..ROWS {
            let hp = (100.0 - pulse as f32 * 6.0 * rnd() - i as f32 * 1.1).max(3.0);
            let objective = if i % 5 == 0 { f32::NAN } else { rnd() };
            raw.extend_from_slice(&[
                hp,
                (20.0 - pulse as f32 * rnd()).max(0.0),
                rnd() * 6.0,
                rnd() * 3.2,
                objective,
            ]);
            let mut c = NpcCandidates {
                npc_id: 500 + i as u32,
                interrupt: u32::from(rnd() < 0.1),
                style_id: u32::from(i % 3 == 1) * aggressive,
                last_verb_id: live[i].action_id,
                verb_age_pulses: age[i],
                prev_verb_id: prev[i],
                variety_seed: if seeded && i % 2 == 1 {
                    pulse as u32 + 1
                } else {
                    0
                },
                target_mask: 0b111,
                waypoint_mask: 0b11,
                ..NpcCandidates::default()
            };
            c.target_ids[..3].copy_from_slice(&[11, 12, 13]);
            for t in 0..3 {
                c.target_scores[t] = rnd();
                c.target_features[t * 4] = 1.0 + rnd() * 9.0;
                c.target_features[t * 4 + 1] = rnd() * 3.0;
            }
            c.waypoint_ids = [70, 71, 0, 0, 0, 0, 0, 0];
            c.waypoint_costs[0] = 2.0 + rnd();
            c.waypoint_costs[1] = 1.0 + rnd() * 3.0;
            let legal: &[u32] = if i % 13 == 0 && pulse % 4 == 0 {
                &[]
            } else if i % 6 == 0 {
                &[0, 1, 2]
            } else {
                &[0, 1, 2, 3]
            };
            c.legal_count = legal.len() as u32;
            c.legal_verbs[..legal.len()].copy_from_slice(legal);
            cands.push(c);
        }
        let mut fresh = live.clone();
        let rep = th
            .think_batch(
                &brain,
                1000 + pulse,
                Some(&ad),
                &raw,
                FIELDS,
                &cands,
                &mut fresh,
                ROWS as u32,
            )
            .unwrap();
        log.record(1000 + pulse, &raw, FIELDS, &cands, &live, &fresh, &rep)
            .unwrap();
        for i in 0..ROWS {
            if fresh[i].action_id != live[i].action_id {
                prev[i] = live[i].action_id;
                age[i] = 0;
            } else {
                age[i] += 1;
            }
        }
        all.extend_from_slice(&fresh);
        live = fresh;
    }
    (log.to_bytes(), all)
}

fn digest<'a>(decisions: impl IntoIterator<Item = &'a Decision>) -> u64 {
    ekit_core::decisions_digest(decisions)
}

#[test]
fn the_golden_battle_decides_the_same_bits_on_every_platform() {
    // The file bytes also hold each call's measured CPU time, which varies;
    // the contract is the decisions.
    let (bytes, decisions) = record_battle();
    let got = digest(&decisions);
    if std::env::var_os("EKT_WRITE_GOLDEN").is_some() {
        std::fs::create_dir_all(golden_path().parent().unwrap()).unwrap();
        // The golden keeps the format the older writer chose (format 13
        // is the same records, `expand_replay`).
        std::fs::write(golden_path(), ekit_core::expand_replay(&bytes).unwrap()).unwrap();
        println!(
            "wrote {} ({} bytes); set its line in tests/golden/digests.txt to {got:#018x}",
            golden_path().display(),
            bytes.len()
        );
        return;
    }
    assert_eq!(
        got,
        golden(),
        "this machine decides the golden battle differently ({got:#018x}): the cross-platform promise is broken"
    );
}

/// The golden battle as recorded before ABI 10 (replay format 2, brain
/// format 9, decision math 3): an older file must keep loading and
/// re-deciding exactly.
#[test]
fn a_replay_from_the_previous_format_still_re_decides_bit_for_bit() {
    let path = golden_path().with_file_name("battle-format2.uaereplay");
    let bytes = std::fs::read(&path).expect("tests/golden/battle-format2.uaereplay");
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 2);
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.math_version, 3);
    assert!(!file.brain.has_verb_timing());
    let c = &file.records[0].candidates[0];
    assert_eq!((c.verb_age_pulses, c.prev_verb_id), (0, NO_ID));
    let rep = file.replay().unwrap();
    assert_eq!(rep.mismatched_records, 0);
    assert_eq!(
        digest(file.records.iter().flat_map(|r| &r.after)),
        golden_digest("battle-format2.uaereplay")
    );
}

/// The golden battle as recorded with ABI 10 (replay format 3: 8 target
/// slots, 16 legal verbs, the verb clock): widened on read to ABI 11's 32
/// and 64, it must re-decide exactly, to today's digest.
#[test]
fn a_replay_from_abi_10_is_widened_and_re_decides_bit_for_bit() {
    let path = golden_path().with_file_name("battle-format3.uaereplay");
    let bytes = std::fs::read(&path).expect("tests/golden/battle-format3.uaereplay");
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 3);
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert!(file.brain.has_verb_timing());
    assert!(file
        .records
        .iter()
        .flat_map(|r| &r.candidates)
        .any(|c| c.verb_age_pulses > 0 && c.prev_verb_id != NO_ID));
    let rep = file.replay().unwrap();
    assert_eq!(rep.mismatched_records, 0);
    assert_eq!(
        digest(file.records.iter().flat_map(|r| &r.after)),
        golden_digest("battle-format3.uaereplay")
    );
}

#[test]
fn the_committed_golden_replay_re_decides_bit_for_bit_here() {
    if std::env::var_os("EKT_WRITE_GOLDEN").is_some() {
        return;
    }
    let bytes = std::fs::read(golden_path()).expect("tests/golden/battle.uaereplay");
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.math_version, DECISION_MATH_VERSION);
    assert_eq!(file.records.len() as u64, PULSES);
    let rep = file.replay().unwrap();
    assert_eq!(
        rep.mismatched_records, 0,
        "record {} row {} re-decided differently on this machine",
        rep.first_mismatch_record, rep.first_mismatch_row
    );
    assert_eq!(rep.rows as usize, ROWS * PULSES as usize);
    assert_eq!(digest(file.records.iter().flat_map(|r| &r.after)), golden());
}

/// `tests/golden/digests.txt` lists exactly the committed replays, and each
/// re-decides to its digest (the check the desync-check kit runs).
#[test]
fn every_golden_replay_has_a_digest_and_re_decides_to_it() {
    if std::env::var_os("EKT_WRITE_GOLDEN").is_some() {
        return;
    }
    let dir = golden_path().parent().unwrap().to_path_buf();
    let mut on_disk: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.ends_with(".uaereplay") || n.ends_with(".ekreplay"))
        .collect();
    on_disk.sort();
    let mut listed: Vec<String> = golden_digests()
        .iter()
        .map(|(n, _)| n.to_string())
        .collect();
    listed.sort();
    assert_eq!(
        on_disk, listed,
        "tests/golden/digests.txt and the replays differ"
    );
    for (name, want) in golden_digests() {
        let (rep, got) = ekit_core::replay_file_with_digest(&dir.join(name)).unwrap();
        assert_eq!(rep.mismatched_records, 0, "{name}");
        assert_eq!(got, want, "{name}: {got:#018x}");
    }
}

/// `scoring = considerations` (brain format 14): the bounded mode has its own
/// golden battle, recorded once on Linux x86_64 and re-decided on every CI
/// platform. Half the NPCs carry a `variety_seed`, so the softmax of
/// `score / temperature` (through the engine's own `exp`) picks their verbs.
const CONSIDERATIONS: &str = include_str!("../../../examples/considerations_soldier.brain");

/// The committed digest of `battle-considerations.ekreplay`.
fn considerations_digest() -> u64 {
    golden_digest("battle-considerations.ekreplay")
}

fn considerations_path() -> PathBuf {
    golden_path().with_file_name("battle-considerations.ekreplay")
}

#[test]
fn the_considerations_battle_decides_the_same_bits_on_every_platform() {
    let brain = Brain::from_text(CONSIDERATIONS).unwrap();
    assert_eq!(brain.scoring(), ekit_core::Scoring::Considerations);
    let (bytes, decisions) = record_battle_with(&brain, true);
    let got = digest(&decisions);
    if std::env::var_os("EKT_WRITE_GOLDEN").is_some() {
        // The golden keeps the format the older writer chose (format 13
        // is the same records, `expand_replay`).
        std::fs::write(
            considerations_path(),
            ekit_core::expand_replay(&bytes).unwrap(),
        )
        .unwrap();
        println!(
            "wrote {} ({} bytes); set its line in tests/golden/digests.txt to {got:#018x}",
            considerations_path().display(),
            bytes.len()
        );
        return;
    }
    // Every verb is chosen somewhere and the variety rows differ from the
    // plain ones, so the battle exercises the whole mode.
    for v in 0..brain.action_count() {
        assert!(
            decisions.iter().any(|d| d.action_id == v),
            "verb {v} never chosen"
        );
    }
    assert_eq!(
        got,
        considerations_digest(),
        "this machine decides the considerations battle differently ({got:#018x})"
    );
}

#[test]
fn the_committed_considerations_replay_re_decides_bit_for_bit_here() {
    if std::env::var_os("EKT_WRITE_GOLDEN").is_some() {
        return;
    }
    let bytes =
        std::fs::read(considerations_path()).expect("tests/golden/battle-considerations.ekreplay");
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.math_version, DECISION_MATH_VERSION);
    assert_eq!(file.brain.scoring(), ekit_core::Scoring::Considerations);
    assert_eq!(file.records.len() as u64, PULSES);
    let rep = file.replay().unwrap();
    assert_eq!(
        rep.mismatched_records, 0,
        "record {} row {} re-decided differently on this machine",
        rep.first_mismatch_record, rep.first_mismatch_row
    );
    assert_eq!(
        digest(file.records.iter().flat_map(|r| &r.after)),
        considerations_digest()
    );
}

#[test]
fn the_golden_battle_decides_the_same_bits_when_the_host_flushes_subnormals() {
    // Game hosts often switch the CPU to flush-to-zero / denormals-are-zero
    // for speed; those modes belong to the thread. The engine must decide
    // as if they were off (see `fpenv`).
    let Some(saved) = ekit_core::fpenv::set_fast_modes_for_test() else {
        return; // no known float control register on this target
    };
    let (_, decisions) = record_battle();
    ekit_core::fpenv::restore_modes(saved);
    assert_eq!(
        digest(&decisions),
        golden(),
        "with the host's flush-to-zero modes on, this machine decides the golden battle differently"
    );
}

/// Modes (brain format 15, replay format 6): a squad of stealth guards
/// walks its alert levels for 24 pulses, recorded once on Linux x86_64 with
/// every row's mode, and re-decided on every CI platform: decisions and
/// modes, bit for bit.
const GUARD: &str = include_str!("../../../examples/stealth_guard_modes.brain");
const GUARD_ADAPTER: &str = "schema_version = 1\n\
map noise -> noise scale=1 bias=0 default=0\n\
map seen -> seen scale=1 bias=0 default=0\n\
map health -> hp_ratio scale=0.01 bias=0 default=1\n\
map cover_m -> cover scale=1 bias=0 default=5\n\
map alarm -> alarm scale=1 bias=0 default=0\n";
const MODES_PULSES: u64 = 24;
const MODES_DIGEST: u64 = 0xdc97_389a_3330_c094;

fn modes_path() -> PathBuf {
    golden_path().with_file_name("battle-modes.ekreplay")
}

/// FNV-1a over the decisions, then every row's mode words.
fn modes_digest(decisions: &[Decision], modes: &[ekit_core::ModeState]) -> u64 {
    let mut h = digest(decisions);
    for m in modes {
        for w in [m.mode_id, m.mode_age_pulses, m.from_mode_id, m.transition] {
            for b in w.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    h
}

fn record_guards() -> (Vec<u8>, Vec<Decision>, Vec<ekit_core::ModeState>) {
    let brain = Brain::from_text(GUARD).unwrap();
    let ad = ObservationAdapter::from_text(GUARD_ADAPTER, &brain).unwrap();
    let mut th = CpuThinker::new(&brain, ROWS as u32, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 4 << 20, ROWS as u32).unwrap();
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
    let mut seed = 0x9a7d_u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 40) as u32) as f32 / (1u32 << 24) as f32
    };
    let mut modes = vec![ekit_core::ModeState::default(); ROWS];
    let mut age = [0u32; ROWS];
    let mut prev = [NO_ID; ROWS];
    let (mut all, mut all_modes) = (Vec::new(), Vec::new());
    let a = brain.action_count();
    for pulse in 0..MODES_PULSES {
        // The player sneaks past: noise rises mid-battle, then fades.
        let loud = if (6..14).contains(&pulse) { 0.6 } else { 0.15 };
        let mut raw = Vec::with_capacity(ROWS * 5);
        let mut cands = Vec::with_capacity(ROWS);
        #[allow(clippy::needless_range_loop)] // i also numbers the NPC
        for i in 0..ROWS {
            let near = (i % 8) as f32 / 8.0;
            raw.extend_from_slice(&[
                (rnd() * loud * 1.6 * (1.0 - near)).min(1.0),
                if rnd() < 0.15 { rnd() } else { 0.0 },
                100.0 - pulse as f32 * rnd() * 3.0,
                rnd() * 10.0,
                if pulse >= 10 && i % 4 == 0 { 1.0 } else { 0.0 },
            ]);
            let mut c = NpcCandidates {
                npc_id: 900 + i as u32,
                interrupt: u32::from(rnd() < 0.03),
                style_id: u32::from(i % 5 == 2),
                last_verb_id: live[i].action_id,
                verb_age_pulses: age[i],
                prev_verb_id: prev[i],
                target_mask: 0b11,
                mode_id: modes[i].mode_id,
                mode_age_pulses: modes[i].mode_age_pulses,
                ..NpcCandidates::default()
            };
            c.target_ids[..2].copy_from_slice(&[31, 32]);
            for t in 0..2 {
                c.target_scores[t] = rnd();
                c.target_features[t * 4] = rnd() * 40.0;
            }
            c.waypoint_ids[0] = 5;
            c.waypoint_mask = 1;
            // Most guards may do anything; some never shoot.
            let n = if i % 6 == 0 { a - 1 } else { a };
            c.legal_count = n;
            for (v, slot) in c.legal_verbs[..n as usize].iter_mut().enumerate() {
                *slot = if i % 6 == 0 && v as u32 >= brain.verb_id("shoot").unwrap() {
                    v as u32 + 1
                } else {
                    v as u32
                };
            }
            cands.push(c);
        }
        let mut fresh = live.clone();
        let rep = th
            .think_batch(
                &brain,
                2000 + pulse,
                Some(&ad),
                &raw,
                5,
                &cands,
                &mut fresh,
                ROWS as u32,
            )
            .unwrap();
        log.record_modes(
            2000 + pulse,
            &raw,
            5,
            &cands,
            &live,
            &fresh,
            &rep,
            th.row_modes(),
        )
        .unwrap();
        modes.copy_from_slice(th.row_modes());
        for i in 0..ROWS {
            if fresh[i].action_id != live[i].action_id {
                prev[i] = live[i].action_id;
                age[i] = 0;
            } else {
                age[i] += 1;
            }
        }
        all.extend_from_slice(&fresh);
        all_modes.extend_from_slice(&modes);
        live = fresh;
    }
    (log.to_bytes(), all, all_modes)
}

#[test]
fn the_modes_battle_decides_the_same_bits_on_every_platform() {
    let (bytes, decisions, modes) = record_guards();
    let got = modes_digest(&decisions, &modes);
    if std::env::var_os("EKT_WRITE_GOLDEN").is_some() {
        // The golden keeps the format the older writer chose (format 13
        // is the same records, `expand_replay`).
        std::fs::write(modes_path(), ekit_core::expand_replay(&bytes).unwrap()).unwrap();
        println!(
            "wrote {} ({} bytes); set MODES_DIGEST = {got:#018x}",
            modes_path().display(),
            bytes.len()
        );
        return;
    }
    // Every mode is entered and left somewhere.
    let brain = Brain::from_text(GUARD).unwrap();
    for m in 0..brain.modes().count() {
        assert!(
            modes.iter().any(|s| s.mode_id == m),
            "mode {m} never entered"
        );
    }
    assert!(modes.iter().filter(|s| s.transition != 0).count() > 50);
    assert_eq!(
        got, MODES_DIGEST,
        "this machine decides the modes battle differently ({got:#018x})"
    );
}

#[test]
fn the_committed_modes_replay_re_decides_bit_for_bit_here() {
    if std::env::var_os("EKT_WRITE_GOLDEN").is_some() {
        return;
    }
    let bytes = std::fs::read(modes_path()).expect("tests/golden/battle-modes.ekreplay");
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 6);
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.math_version, DECISION_MATH_VERSION);
    assert!(file.brain.has_modes());
    assert_eq!(file.records.len() as u64, MODES_PULSES);
    let rep = file.replay().unwrap();
    assert_eq!(
        rep.mismatched_records, 0,
        "record {} row {} re-decided differently on this machine",
        rep.first_mismatch_record, rep.first_mismatch_row
    );
    let decisions: Vec<Decision> = file.records.iter().flat_map(|r| r.after.clone()).collect();
    let modes: Vec<ekit_core::ModeState> = file
        .records
        .iter()
        .flat_map(|r| r.modes.clone().expect("modes recorded"))
        .collect();
    assert_eq!(modes_digest(&decisions, &modes), MODES_DIGEST);
}

/// Perception and memory (replay format 7): a squad of stealth guards whose
/// features all come from the memory table (suspicion, sightings, the
/// last-known position, searched spots, per-target threat, search
/// waypoints), recorded once on Linux x86_64 with every perceive call and
/// every row's mode, and re-decided on every CI platform: the perception
/// is re-run from the recorded world facts, its outputs must equal the
/// recorded rows, and the decisions and modes must match, bit for bit.
const PGUARD: &str = include_str!("../../../examples/stealth_guard_perception.brain");
const PGUARD_ADAPTER: &str = include_str!("../../../examples/stealth_guard_perception.adapter");
const PROWS: usize = 16;
const PPULSES: u64 = 56;
const PERCEPTION_DIGEST: u64 = 0x6424_71df_cfeb_30a7;

fn perception_path() -> PathBuf {
    golden_path().with_file_name("battle-perception.ekreplay")
}

fn record_perception() -> (Vec<u8>, u64, Vec<ekit_core::ModeState>) {
    use ekit_core::perception::PERCEIVE_SEARCHING;
    use ekit_core::{
        MemoryConfig, MemoryTable, ModeState, NoiseEvent, PerceiveInput, PerceiveTarget,
        PerceptionBinding, SearchWaypoint,
    };
    let brain = Brain::from_text(PGUARD).unwrap();
    let ad = ObservationAdapter::from_text(PGUARD_ADAPTER, &brain).unwrap();
    let bind = PerceptionBinding::from_adapter(&brain, &ad);
    let stride = ad.num_fields() as usize;
    let (health, alarm) = (
        ad.field_id("health").unwrap() as usize,
        ad.field_id("alarm").unwrap() as usize,
    );
    let searching = brain.mode_id("searching").unwrap();
    let mut mem = MemoryTable::new(&MemoryConfig::default(), PROWS as u32).unwrap();
    let mut th = CpuThinker::new(&brain, PROWS as u32, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 8 << 20, PROWS as u32).unwrap();
    let mut live = vec![Decision::default(); PROWS];
    let mut modes = vec![ModeState::default(); PROWS];
    let mut age = [0u32; PROWS];
    let mut prev = [NO_ID; PROWS];
    let mut seed = 0x5ee_u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 40) as u32) as f32 / (1u32 << 24) as f32
    };
    // Search spots on a 4 m grid around the yard.
    let spots: Vec<SearchWaypoint> = (0..48)
        .map(|i| SearchWaypoint {
            id: 500 + i,
            pos: [
                (i % 12) as f32 * 4.0 - 22.0,
                0.0,
                (i / 12) as f32 * 4.0 - 6.0,
            ],
            ..SearchWaypoint::default()
        })
        .collect();
    let a = brain.action_count();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut all_modes = Vec::new();
    for pulse in 0..PPULSES {
        // The player sneaks along the yard, stops in the dark, then runs.
        let t = pulse as f32;
        let pl = [t * 1.1 - 22.0, 0.0, if pulse < 20 { 2.0 } else { -2.0 }];
        let running = (28..34).contains(&pulse);
        // After pulse 38 the player is gone: no sightings, no footsteps.
        let gone = pulse > 38;
        let inputs: Vec<PerceiveInput> = (0..PROWS)
            .map(|i| {
                let post = [
                    (i % 8) as f32 * 6.0 - 21.0,
                    0.0,
                    if i < 8 { 6.0 } else { -6.0 },
                ];
                let toward = [pl[0] - post[0], 0.0, pl[2] - post[2]];
                let mut inp = PerceiveInput {
                    row: i as u32,
                    pos: post,
                    // Half the guards look at the yard, the others along it.
                    facing: if i % 2 == 0 {
                        [rnd() - 0.5, 0.0, if i < 8 { -1.0 } else { 1.0 }]
                    } else {
                        [1.0, 0.0, toward[2] * 0.1]
                    },
                    hearing: 0.6 + 0.4 * rnd(),
                    target_count: 1,
                    ..PerceiveInput::default()
                };
                if modes[i].mode_id == searching {
                    // A searching guard walks around the last-known spot.
                    let v = mem.view(i as u32).unwrap();
                    inp.flags = PERCEIVE_SEARCHING;
                    inp.pos = [
                        v.last_known[0] + rnd() * 6.0 - 3.0,
                        0.0,
                        v.last_known[2] + rnd() * 6.0 - 3.0,
                    ];
                }
                inp.targets[0] = PerceiveTarget {
                    target_id: 7,
                    hostile: 1,
                    occluded: u32::from(gone || rnd() < 0.25),
                    pos: pl,
                    light: if (12..20).contains(&pulse) { 0.05 } else { 0.8 },
                    cover: if rnd() < 0.3 { 0.7 } else { 0.0 },
                    ..PerceiveTarget::default()
                };
                if pulse == 31 && i % 5 == 0 {
                    inp.damage = 0.4;
                    inp.damage_from = 7;
                }
                inp
            })
            .collect();
        let noises = [
            NoiseEvent {
                pos: pl,
                loudness: if gone {
                    0.0
                } else if running {
                    0.9
                } else {
                    0.25
                },
                radius: if running { 18.0 } else { 6.0 },
                source_id: 7,
                ..NoiseEvent::default()
            },
            NoiseEvent {
                pos: [rnd() * 40.0 - 20.0, 0.0, rnd() * 8.0 - 4.0],
                loudness: 0.3 * rnd(),
                radius: 8.0,
                source_id: NO_ID,
                ..NoiseEvent::default()
            },
        ];
        mem.perceive_recorded(&mut log, &bind, 0, &inputs, &noises)
            .unwrap();
        let rows: Vec<u32> = (0..PROWS as u32).collect();
        let mut raw = vec![0.0f32; PROWS * stride];
        for i in 0..PROWS {
            raw[i * stride + health] = 100.0 - if pulse > 31 && i % 5 == 0 { 40.0 } else { 0.0 };
            raw[i * stride + alarm] = if pulse >= 33 && i % 3 == 0 { 1.0 } else { 0.0 };
        }
        mem.write_features(&bind, &rows, &mut raw, stride).unwrap();
        let mut cands: Vec<NpcCandidates> = (0..PROWS)
            .map(|i| {
                let mut c = NpcCandidates {
                    npc_id: 700 + i as u32,
                    interrupt: u32::from(pulse == 31 && i % 5 == 0),
                    last_verb_id: live[i].action_id,
                    verb_age_pulses: age[i],
                    prev_verb_id: prev[i],
                    mode_id: modes[i].mode_id,
                    mode_age_pulses: modes[i].mode_age_pulses,
                    target_mask: 1,
                    legal_count: a,
                    ..NpcCandidates::default()
                };
                c.target_ids[0] = 7;
                let d = [pl[0] - inputs[i].pos[0], pl[2] - inputs[i].pos[2]];
                c.target_features[0] = (d[0] * d[0] + d[1] * d[1]).sqrt();
                for v in 0..a {
                    c.legal_verbs[v as usize] = v;
                }
                c
            })
            .collect();
        mem.write_target_features(&bind, &rows, &mut cands).unwrap();
        for (i, c) in cands.iter_mut().enumerate() {
            mem.fill_search(i as u32, &spots, c).unwrap();
        }
        let mut fresh = live.clone();
        let rep = th
            .think_batch(
                &brain,
                5000 + pulse,
                Some(&ad),
                &raw,
                stride,
                &cands,
                &mut fresh,
                PROWS as u32,
            )
            .unwrap();
        assert_eq!(rep.rows_failed, 0);
        log.record_modes(
            5000 + pulse,
            &raw,
            stride,
            &cands,
            &live,
            &fresh,
            &rep,
            th.row_modes(),
        )
        .unwrap();
        modes.copy_from_slice(th.row_modes());
        for i in 0..PROWS {
            if fresh[i].action_id != live[i].action_id {
                prev[i] = live[i].action_id;
                age[i] = 0;
            } else {
                age[i] += 1;
            }
        }
        // Digest: decisions, modes, the raw rows the memory wrote.
        h ^= modes_digest(&fresh, &modes);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        for &f in &raw {
            h ^= u64::from(f.to_bits());
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= mem.digest();
        all_modes.extend_from_slice(&modes);
        live = fresh;
    }
    (log.to_bytes(), h, all_modes)
}

#[test]
fn the_perception_battle_decides_the_same_bits_on_every_platform() {
    let (bytes, got, modes) = record_perception();
    if std::env::var_os("EKT_WRITE_GOLDEN").is_some() {
        // The golden keeps the format the older writer chose (format 13
        // is the same records, `expand_replay`).
        std::fs::write(perception_path(), ekit_core::expand_replay(&bytes).unwrap()).unwrap();
        println!(
            "wrote {} ({} bytes); set PERCEPTION_DIGEST = {got:#018x}",
            perception_path().display(),
            bytes.len()
        );
        return;
    }
    let brain = Brain::from_text(PGUARD).unwrap();
    let hist: Vec<usize> = (0..brain.modes().count())
        .map(|m| modes.iter().filter(|s| s.mode_id == m).count())
        .collect();
    println!("mode histogram {hist:?}");
    for m in 0..brain.modes().count() {
        assert!(
            modes.iter().any(|s| s.mode_id == m),
            "mode {} never entered",
            brain.mode_names()[m as usize]
        );
    }
    assert_eq!(
        got, PERCEPTION_DIGEST,
        "this machine perceives or decides the perception battle differently ({got:#018x})"
    );
}

#[test]
fn the_committed_perception_replay_re_decides_bit_for_bit_here() {
    if std::env::var_os("EKT_WRITE_GOLDEN").is_some() {
        return;
    }
    let bytes = std::fs::read(perception_path()).expect("tests/golden/battle-perception.ekreplay");
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 7);
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.math_version, DECISION_MATH_VERSION);
    assert_eq!(file.records.len() as u64, PPULSES);
    assert!(file.records.iter().all(|r| r.perception.len() == 1));
    let rep = file.replay().unwrap();
    assert_eq!(
        rep.mismatched_records, 0,
        "record {} row {} re-perceived or re-decided differently on this machine",
        rep.first_mismatch_record, rep.first_mismatch_row
    );
    // Every recorded call fed its perception into the decided rows.
    assert!(file
        .records
        .iter()
        .all(|r| r.perception[0].first_row == 0 && r.perception[0].inputs.len() == PROWS));
}

// ---- Life (replay format 8, and 11 with the planner words) --------------
//
// Six companions on the life path (tests/common/life_battle.rs): goals with
// plans and deadlines, events the game pushed, an ambush interrupt, masked
// verbs and a companion replaced in its resident slot. The digest covers
// every decision and every resident's whole state after every call.

const LIFE_DIGEST: u64 = 0x1597_7c48_6f96_34ec;

fn life_path() -> PathBuf {
    golden_path().with_file_name("battle-life.ekreplay")
}

/// The life battle's digest, from a decoded file: decisions and resident
/// states after every call, in the recorder's order.
fn life_digest(file: &ReplayFile) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut eat = |w: u32| {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for r in &file.records {
        let l = r.life.as_ref().expect("a life record");
        for (k, d) in r.after.iter().enumerate() {
            for w in [
                d.verb_id,
                d.action_id,
                d.target_id,
                d.waypoint_id,
                d.score.to_bits(),
            ] {
                eat(w);
            }
            for &w in common::life_battle::digest_words(l.row_after(k)) {
                eat(w);
            }
        }
    }
    h
}

#[test]
fn the_life_battle_decides_the_same_bits_on_every_platform() {
    let (bytes, got, _) = common::life_battle::record(8 << 20, Default::default());
    if std::env::var_os("EKT_WRITE_GOLDEN").is_some() {
        // The golden keeps the format the older writer chose (format 13
        // is the same records, `expand_replay`).
        std::fs::write(life_path(), ekit_core::expand_replay(&bytes).unwrap()).unwrap();
        println!(
            "wrote {} ({} bytes); set LIFE_DIGEST = {got:#018x}",
            life_path().display(),
            bytes.len()
        );
        return;
    }
    assert_eq!(
        got, LIFE_DIGEST,
        "this machine decides the life battle differently ({got:#018x})"
    );
    assert_eq!(life_digest(&ReplayFile::from_bytes(&bytes).unwrap()), got);
}

#[test]
fn the_committed_life_replay_re_decides_bit_for_bit_here() {
    if std::env::var_os("EKT_WRITE_GOLDEN").is_some() {
        return;
    }
    for (name, format) in [
        ("battle-life.ekreplay", 11),
        ("battle-life-format8.ekreplay", 8),
    ] {
        committed_life_replay_re_decides(name, format);
    }
}

/// The life battle as recorded in replay format `format`: format 8 (34
/// resident words, before the planner) must keep loading and re-deciding
/// to the same digest as format 11.
fn committed_life_replay_re_decides(name: &str, format: u32) {
    let bytes = std::fs::read(life_path().with_file_name(name)).expect(name);
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), format);
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.math_version, DECISION_MATH_VERSION);
    assert_eq!(file.records.len() as u64, common::life_battle::PULSES);
    let rep = file.replay().unwrap();
    assert_eq!(
        rep.mismatched_records, 0,
        "record {} row {} (kind {}) re-decided differently on this machine",
        rep.first_mismatch_record, rep.first_mismatch_row, rep.first_mismatch_kind
    );
    assert_eq!(rep.life_records as u64, common::life_battle::PULSES);
    assert_eq!(life_digest(&file), LIFE_DIGEST);
    // Its last 10 calls, trimmed, re-decide on their own.
    let cut = ekit_core::trim_replay(&bytes, 10).unwrap();
    let rep = ReplayFile::from_bytes(&cut).unwrap().replay().unwrap();
    assert_eq!((rep.records, rep.mismatched_records), (10, 0));
}

/// Routines (brain format 17, replay format 10): a village of 24 lives two
/// days on a schedule with needs (night watchmen on a 12-hour offset, night
/// owls with a siesta), and a company of one commander, three squad
/// leaders and twelve members passes orders down the chain. Recorded once
/// on Linux x86_64 with every row's routine state and the order board;
/// re-decided on every CI platform: decisions, needs, blocks and orders,
/// bit for bit.
const VILLAGER: &str = include_str!("../../../examples/villager_schedule.brain");
const VILLAGER_ADAPTER: &str = include_str!("../../../examples/villager_schedule.adapter");
const SQUAD_ORDERS: &str = include_str!("../../../examples/squad_orders.brain");
const SQUAD_ADAPTER: &str = include_str!("../../../examples/squad_orders.adapter");
const VILLAGE_ROWS: usize = 12;
const VILLAGE_PULSES: u64 = 64;
const COMPANY_ROWS: usize = 16;
const COMPANY_PULSES: u64 = 40;
const VILLAGE_DIGEST: u64 = 0x1565_502e_3d67_ca02;
const COMPANY_DIGEST: u64 = 0xf60c_c4e0_69ab_9224;

fn village_path() -> PathBuf {
    golden_path().with_file_name("village-routine.ekreplay")
}

fn company_path() -> PathBuf {
    golden_path().with_file_name("company-orders.ekreplay")
}

/// FNV-1a over the decisions, then every routine row's words.
fn routine_digest(decisions: &[Decision], rows: &[ekit_core::RoutineRow]) -> u64 {
    let mut h = digest(decisions);
    for r in rows {
        let mut w: Vec<u32> = r.needs.iter().map(|x| x.to_bits()).collect();
        w.extend_from_slice(&[
            r.group_id,
            r.lead_group_id,
            r.block_id,
            r.order_code,
            r.order_issuer,
            r.order_ignored,
            r.issued_code,
        ]);
        for x in w {
            for b in x.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    h
}

type RoutineRun = (Vec<u8>, Vec<Decision>, Vec<ekit_core::RoutineRow>);

/// Run `pulses` pulses of `rows` NPCs: `raw(pulse, i, rnd)` gives a row's
/// raw fields, `cand(pulse, i, c, rnd)` finishes its candidates, `rt` holds
/// the routine rows the game keeps.
#[allow(clippy::too_many_arguments)]
fn record_routine_run(
    brain_text: &str,
    adapter_text: &str,
    rows: usize,
    pulses: u64,
    groups: u32,
    mut rt: Vec<ekit_core::RoutineRow>,
    mut raw_of: impl FnMut(u64, usize, &mut dyn FnMut() -> f32) -> Vec<f32>,
    mut cand_of: impl FnMut(u64, usize, &mut NpcCandidates, &mut dyn FnMut() -> f32),
) -> RoutineRun {
    let brain = Brain::from_text(brain_text).unwrap();
    let ad = ObservationAdapter::from_text(adapter_text, &brain).unwrap();
    let stride = ad.num_fields() as usize;
    let mut th = CpuThinker::new(&brain, rows as u32, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 8 << 20, rows as u32).unwrap();
    let mut board = (groups > 0).then(|| ekit_core::OrderBoard::new(groups).unwrap());
    let mut live = vec![
        Decision {
            verb_id: NO_ID,
            action_id: NO_ID,
            target_id: NO_ID,
            waypoint_id: NO_ID,
            score: 0.0,
        };
        rows
    ];
    let mut seed = 0x51ed_u64;
    let mut rnd = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 40) as u32) as f32 / (1u32 << 24) as f32
    };
    let mut age = vec![0u32; rows];
    let mut prev = vec![NO_ID; rows];
    let (mut all, mut all_rows) = (Vec::new(), Vec::new());
    let a = brain.action_count();
    for pulse in 0..pulses {
        let mut raw = Vec::with_capacity(rows * stride);
        let mut cands = Vec::with_capacity(rows);
        for i in 0..rows {
            raw.extend(raw_of(pulse, i, &mut rnd));
            let mut c = NpcCandidates {
                npc_id: 500 + i as u32,
                last_verb_id: live[i].action_id,
                verb_age_pulses: age[i],
                prev_verb_id: prev[i],
                target_mask: 1,
                ..NpcCandidates::default()
            };
            c.target_ids[0] = 77;
            c.waypoint_ids[0] = 3;
            c.waypoint_mask = 1;
            c.legal_count = a;
            for v in 0..a {
                c.legal_verbs[v as usize] = v;
            }
            cand_of(pulse, i, &mut c, &mut rnd);
            cands.push(c);
        }
        let rows_in = rt.clone();
        let board_in = board.as_ref().map_or(Vec::new(), |b| b.slots().to_vec());
        let mut fresh = live.clone();
        let rep = th
            .think_batch_routine(
                &brain,
                &mut rt,
                board.as_mut(),
                pulse,
                3000 + pulse,
                Some(&ad),
                &raw,
                stride,
                &cands,
                &mut fresh,
                rows as u32,
            )
            .unwrap();
        log.record_routine(
            3000 + pulse,
            pulse,
            &raw,
            stride,
            &cands,
            &live,
            &fresh,
            &rep,
            th.row_modes(),
            &rows_in,
            &rt,
            &board_in,
        )
        .unwrap();
        for i in 0..rows {
            if fresh[i].action_id != live[i].action_id {
                prev[i] = live[i].action_id;
                age[i] = 0;
            } else {
                age[i] += 1;
            }
        }
        all.extend_from_slice(&fresh);
        all_rows.extend_from_slice(&rt);
        live = fresh;
    }
    (log.to_bytes(), all, all_rows)
}

fn record_village() -> RoutineRun {
    record_routine_run(
        VILLAGER,
        VILLAGER_ADAPTER,
        VILLAGE_ROWS,
        VILLAGE_PULSES,
        0,
        vec![ekit_core::RoutineRow::default(); VILLAGE_ROWS],
        |pulse, i, rnd| {
            let hour = (pulse as f32 * 0.75 + (i % 3) as f32 * 0.25) % 24.0;
            vec![
                hour,
                if i % 6 == 0 { 12.0 } else { 0.0 },
                if rnd() < 0.04 { rnd() } else { 0.0 },
                rnd(),
                rnd(),
            ]
        },
        |_, i, c, rnd| {
            c.style_id = u32::from(i % 4 == 1);
            c.interrupt = u32::from(rnd() < 0.02);
            c.trace_sample = u32::from(i % 8 == 0);
            // Some villagers have no food at hand: no eating.
            if i % 7 == 3 {
                c.legal_count -= 1;
                c.legal_verbs[1..c.legal_count as usize + 1].rotate_left(1);
            }
        },
    )
}

fn record_company() -> RoutineRun {
    let mut rt = vec![ekit_core::RoutineRow::default(); COMPANY_ROWS];
    rt[0].lead_group_id = 0;
    for (i, r) in rt.iter_mut().enumerate().skip(1) {
        if i < 4 {
            r.group_id = 0;
            r.lead_group_id = i as u32;
        } else {
            r.group_id = 1 + (i as u32 - 4) % 3;
        }
    }
    record_routine_run(
        SQUAD_ORDERS,
        SQUAD_ADAPTER,
        COMPANY_ROWS,
        COMPANY_PULSES,
        4,
        rt,
        |pulse, i, rnd| {
            // The enemy pushes for 12 pulses, falls away, then pushes again.
            // The commander sees it all; everyone else sees a little.
            let push = (6..18).contains(&pulse) || pulse >= 30;
            let fire = if rnd() < 0.1 {
                0.85 + rnd() * 0.15
            } else {
                rnd() * 0.5
            };
            if i == 0 {
                return if push {
                    vec![0.0, 0.2, 1.0, 0.5]
                } else {
                    vec![0.0, 0.8, 0.1, 0.5]
                };
            }
            let enemy = if push { 0.9 } else { 0.2 };
            vec![
                fire,
                0.5 + (rnd() - 0.5) * 0.2,
                0.5 + (enemy - 0.5) * 0.4,
                rnd(),
            ]
        },
        |_, i, c, rnd| {
            c.interrupt = u32::from(i >= 4 && rnd() < 0.02);
            c.trace_sample = u32::from(i % 5 == 0);
            // Only the commander and the leaders give orders.
            if i >= 4 {
                c.legal_count -= 2;
            }
        },
    )
}

#[test]
fn the_routine_battles_decide_the_same_bits_on_every_platform() {
    for (name, (bytes, decisions, rows), want, path) in [
        ("village", record_village(), VILLAGE_DIGEST, village_path()),
        ("company", record_company(), COMPANY_DIGEST, company_path()),
    ] {
        let got = routine_digest(&decisions, &rows);
        if std::env::var_os("EKT_WRITE_GOLDEN").is_some() {
            // The golden keeps the format the older writer chose (format 13
            // is the same records, `expand_replay`).
            std::fs::write(&path, ekit_core::expand_replay(&bytes).unwrap()).unwrap();
            println!(
                "wrote {} ({} bytes); {name} digest {got:#018x}, decisions {:#018x}",
                path.display(),
                bytes.len(),
                digest(&decisions)
            );
            continue;
        }
        assert_eq!(
            got, want,
            "this machine decides the {name} battle differently ({got:#018x})"
        );
    }
    // The battles use what they are there to show.
    let (_, dv, rv) = record_village();
    let brain = Brain::from_text(VILLAGER).unwrap();
    for blk in 0..5u32 {
        assert!(
            rv.iter().any(|r| r.block_id == blk),
            "block {blk} never used"
        );
    }
    for v in ["sleep", "eat", "work", "talk", "rest"] {
        let id = brain.verb_id(v).unwrap();
        assert!(dv.iter().any(|d| d.action_id == id), "{v} never chosen");
    }
    let (_, dc, rc) = record_company();
    let squad = Brain::from_text(SQUAD_ORDERS).unwrap();
    assert!(rc.iter().any(|r| r.order_ignored == 1));
    for o in ["attack_point", "fall_back"] {
        let code = ekit_core::order_code(o);
        assert!(rc.iter().any(|r| r.issued_code == code), "{o} never issued");
        assert!(
            rc.iter().skip(4).any(|r| r.order_code == code),
            "{o} never reached a member"
        );
    }
    assert!(dc
        .iter()
        .any(|d| d.action_id == squad.verb_id("retreat").unwrap()));
}

#[test]
fn the_committed_routine_replays_re_decide_bit_for_bit_here() {
    if std::env::var_os("EKT_WRITE_GOLDEN").is_some() {
        return;
    }
    for (path, want, pulses) in [
        (village_path(), VILLAGE_DIGEST, VILLAGE_PULSES),
        (company_path(), COMPANY_DIGEST, COMPANY_PULSES),
    ] {
        let bytes = std::fs::read(&path).expect("tests/golden routine replay");
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 10);
        let file = ReplayFile::from_bytes(&bytes).unwrap();
        assert_eq!(file.math_version, DECISION_MATH_VERSION);
        assert!(!file.brain.routine().is_empty());
        assert_eq!(file.records.len() as u64, pulses);
        let rep = file.replay().unwrap();
        assert_eq!(
            rep.mismatched_records,
            0,
            "{}: record {} row {} re-decided differently on this machine",
            path.display(),
            rep.first_mismatch_record,
            rep.first_mismatch_row
        );
        let decisions: Vec<Decision> = file.records.iter().flat_map(|r| r.after.clone()).collect();
        let rows: Vec<ekit_core::RoutineRow> = file
            .records
            .iter()
            .flat_map(|r| r.routine.clone().expect("routine recorded").rows_out)
            .collect();
        assert_eq!(routine_digest(&decisions, &rows), want);
    }
}
