//! Step 8: the replay log. Record decision calls into a fixed ring, write
//! one self-contained file, re-decide it anywhere and compare bit for bit.

use ekit_core::{
    replay_file, Brain, CpuThinker, Decision, NpcCandidates, ObservationAdapter, ReplayFile,
    ReplayLog, NO_ID,
};

fn load() -> (Brain, ObservationAdapter) {
    let brain = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
    let ad = ObservationAdapter::from_text(
        include_str!("../../../examples/sample_role.adapter"),
        &brain,
    )
    .unwrap();
    (brain, ad)
}

fn cands(rows: usize, verbs: usize, seed: u32) -> Vec<NpcCandidates> {
    (0..rows)
        .map(|r| {
            let x = (r as u32).wrapping_mul(2654435761).wrapping_add(seed);
            let mut c = NpcCandidates {
                npc_id: r as u32,
                interrupt: u32::from(x.is_multiple_of(13)),
                trace_sample: 0,
                last_verb_id: (x % verbs as u32).min(verbs as u32 - 1),
                style_id: x % 2,
                target_mask: 1 | (x & 2),
                waypoint_mask: 1,
                ..NpcCandidates::default()
            };
            c.target_scores[0] = (x % 7) as f32 * 0.1;
            c.target_scores[1] = 0.3;
            c.target_features[0] = (x % 5) as f32;
            c.legal_count = verbs as u32;
            for (v, slot) in c.legal_verbs[..verbs].iter_mut().enumerate() {
                *slot = v as u32;
            }
            c
        })
        .collect()
}

/// Run `calls` decision calls of `rows` rows through `th`, recording each.
fn drive(
    th: &mut CpuThinker,
    brain: &Brain,
    ad: &ObservationAdapter,
    log: &mut ReplayLog,
    rows: usize,
    calls: u64,
) -> Vec<Decision> {
    let f = ad.num_fields() as usize;
    let verbs = brain.action_count() as usize;
    let mut live = vec![Decision::default(); rows];
    for call in 0..calls {
        let raw: Vec<f32> = (0..rows * f)
            .map(|i| ((i as u64 * 31 + call * 7) % 101) as f32)
            .collect();
        let cs = cands(rows, verbs, call as u32);
        let mut fresh = live.clone();
        let rep = th
            .think_batch(
                brain,
                100 + call,
                Some(ad),
                &raw,
                f,
                &cs,
                &mut fresh,
                rows as u32,
            )
            .unwrap();
        log.record(100 + call, &raw, f, &cs, &live, &fresh, &rep)
            .unwrap();
        live = fresh;
    }
    live
}

#[test]
fn a_recorded_log_replays_bit_for_bit_and_a_changed_brain_is_caught() {
    let (brain, ad) = load();
    let mut th = CpuThinker::new(&brain, 64, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 20, 64).unwrap();
    drive(&mut th, &brain, &ad, &mut log, 50, 12);
    assert_eq!((log.records(), log.dropped()), (12, 0));
    let dir = std::env::temp_dir().join(format!("ekt_replay_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("calls.uaereplay");
    log.write(&path).unwrap();

    // The file carries the pair and the calls; replayed, every bit agrees.
    let file = ReplayFile::from_bytes(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(file.records.len(), 12);
    assert_eq!(file.brain.to_bytes(), brain.to_bytes());
    assert_eq!(file.records[3].state_version, 103);
    assert_eq!(file.records[3].candidates.len(), 50);
    let rep = replay_file(&path).unwrap();
    assert_eq!(
        (rep.records, rep.rows, rep.mismatched_records),
        (12, 600, 0)
    );
    assert_eq!(rep.first_mismatch_record, u32::MAX);
    assert_eq!(rep.first_mismatch_row, u32::MAX);
    assert!(rep.wall_ns > 0);

    // Tamper with one recorded decision: the replay names the record and the row.
    let mut tampered = file.clone();
    tampered.records[7].after[21].target_id ^= 1;
    let rep = tampered.replay().unwrap();
    assert_eq!(rep.mismatched_records, 1);
    assert_eq!((rep.first_mismatch_record, rep.first_mismatch_row), (7, 21));

    // A changed brain (one weight) replays differently: the bug-report
    // path tells a reporter and a developer apart.
    let mut other = file.clone();
    let text = brain
        .to_text()
        .unwrap()
        .replace("  feature ammo_ratio 2.0\n", "  feature ammo_ratio 5.0\n");
    other.brain = Brain::from_text(&text).unwrap();
    let rep = other.replay().unwrap();
    assert!(rep.mismatched_records > 0, "{rep:?}");
    assert!(
        rep.first_mismatch_record < 12 && rep.first_mismatch_row < 50,
        "{rep:?}"
    );

    // Truncated or corrupt bytes are refused, never a panic.
    let bytes = std::fs::read(&path).unwrap();
    for cut in [
        0usize,
        7,
        31,
        40,
        bytes.len() / 2,
        bytes.len() - 4,
        bytes.len() - 1,
    ] {
        assert!(ReplayFile::from_bytes(&bytes[..cut]).is_err(), "cut {cut}");
    }
    let mut trailing = bytes.clone();
    trailing.extend_from_slice(&[0, 0, 0, 0]);
    assert!(ReplayFile::from_bytes(&trailing).is_err());
    for i in (0..bytes.len()).step_by(1511) {
        let mut b = bytes.clone();
        b[i] ^= 0xA5;
        // Either refused, or decoded to a file that re-serialises consistently.
        if let Ok(f) = ReplayFile::from_bytes(&b) {
            let _ = f.replay().unwrap();
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_ring_keeps_the_latest_calls_and_refuses_an_oversized_one() {
    let (brain, ad) = load();
    let mut th = CpuThinker::new(&brain, 8, 0).unwrap();
    // The smallest ring that takes a record of 8 rows: it holds what fits
    // of the latest calls (compact frames, whole key groups dropped).
    let min = (4..1 << 20)
        .step_by(4)
        .find(|&b| ReplayLog::new(&brain, &ad, b, 8).is_ok())
        .unwrap();
    assert!(ReplayLog::new(&brain, &ad, min - 4, 8).is_err());
    let mut log = ReplayLog::new(&brain, &ad, min, 8).unwrap();
    drive(&mut th, &brain, &ad, &mut log, 8, 10);
    let kept = log.records();
    assert!(kept >= 1 && log.dropped() > 0, "{kept}");
    assert_eq!(kept + log.dropped(), 10);
    assert!(log.bytes_used() <= min);
    let file = ReplayFile::from_bytes(&log.to_bytes()).unwrap();
    assert_eq!(u64::from(file.dropped_before), log.dropped());
    assert_eq!(
        file.records
            .iter()
            .map(|r| r.state_version)
            .collect::<Vec<_>>(),
        (110 - kept..110).collect::<Vec<_>>(),
        "the latest calls"
    );
    assert_eq!(file.replay().unwrap().mismatched_records, 0);
    // A call larger than the ring is refused when recorded.
    let cs = cands(30, brain.action_count() as usize, 1);
    let dec = vec![Decision::default(); 30];
    let raw = vec![0.0f32; 30 * ad.num_fields() as usize];
    assert!(log
        .record(1, &raw, 5, &cs, &dec, &dec, &Default::default())
        .is_err());
    assert_eq!(log.records(), kept, "a refused record changes nothing");
    let mut short = dec.clone();
    short.pop();
    assert!(log
        .record(1, &raw, 5, &cs, &short, &dec, &Default::default())
        .is_err());
    let _ = NO_ID;
}
