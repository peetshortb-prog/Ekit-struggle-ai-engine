//! What recording a tick costs: `ReplayLog::record`, `record_life` and
//! `record_think` (with candidates and outcomes, replay format 12) on a
//! batch of 10,000 rows of the sample role, each into its own 256 MiB ring
//! (the oldest records are dropped once it is full, as in a long match).
//!
//! `cargo run --release -p ekit-core --example replay_record_bench`
//!
//! Prints, per record call, the median and the fastest of `EKT_RECORD_TICKS`
//! ticks (default 40) in ms per tick and ns per row. With `EKT_RECORD_OUT`
//! set to a directory, it also writes the three logs there
//! (`record.ekreplay`, `record_life.ekreplay`, `record_think.ekreplay`), so
//! two builds can be compared byte for byte.

use std::time::Instant;

use ekit_core::{
    Brain, Candidate, CandidateRun, CandidateSet, CpuThinker, Decision, Inputs, LifeTable,
    NpcCandidates, ObservationAdapter, ReplayLog, ThinkArgs, ThinkCall, ThinkOut, LIFE_ROW_WORDS,
    NO_ID,
};

const ROWS: usize = 10_000;
const RING_BYTES: usize = 256 << 20;
/// Candidates per row of the `record_think` call.
const PER_ROW: usize = 4;

fn main() {
    let ticks: usize = std::env::var("EKT_RECORD_TICKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    let out_dir = std::env::var_os("EKT_RECORD_OUT").map(std::path::PathBuf::from);
    let brain = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
    let adapter = ObservationAdapter::from_text(
        include_str!("../../../examples/sample_role.adapter"),
        &brain,
    )
    .unwrap();
    let f = adapter.num_fields() as usize;
    let a = brain.action_count();
    let npcs: Vec<NpcCandidates> = (0..ROWS)
        .map(|r| {
            let mut c = NpcCandidates {
                npc_id: r as u32,
                target_mask: 0b11,
                waypoint_mask: 0b1,
                legal_count: a,
                last_verb_id: (r as u32) % a,
                ..NpcCandidates::default()
            };
            c.target_ids[..2].copy_from_slice(&[7, 8]);
            c.target_scores[..2].copy_from_slice(&[0.5, 0.25]);
            c.waypoint_ids[0] = 50;
            for v in 0..a {
                c.legal_verbs[v as usize] = v;
            }
            c
        })
        .collect();
    let raw: Vec<f32> = (0..ROWS * f).map(|i| (i * 37 % 101) as f32).collect();
    let list: Vec<Candidate> = (0..ROWS * PER_ROW)
        .map(|i| Candidate {
            id: i as u32,
            action_id: NO_ID,
            score: (i % 7) as f32 * 0.1,
            features: [(i % 5) as f32, (i % 3) as f32, 0.0, 0.0],
            token_slot_id: 0,
        })
        .collect();
    let runs: Vec<CandidateRun> = (0..ROWS)
        .map(|r| CandidateRun {
            first: (r * PER_ROW) as u32,
            count: PER_ROW as u32,
        })
        .collect();
    let outcomes: Vec<u32> = (0..ROWS).map(|r| (r % 4) as u32).collect();
    let residents: Vec<u32> = (0..ROWS as u32).collect();

    let mut th = CpuThinker::new(&brain, ROWS as u32, 0).unwrap();
    let before = vec![Decision::default(); ROWS];
    // A plain call, a life call and a call with options, once: what the
    // records hold.
    let mut plain = before.clone();
    let plain_rep = th
        .think(
            &brain,
            ThinkArgs::new(&npcs, raw.as_slice())
                .adapter(&adapter, f)
                .state_version(1),
            ThinkOut::new(&mut plain),
        )
        .unwrap();
    let mut table = LifeTable::new(ROWS as u32).unwrap();
    let life_before: Vec<u32> = residents
        .iter()
        .flat_map(|&r| table.row_words(r).unwrap())
        .collect();
    let mut lived = before.clone();
    let life_rep = th
        .think(
            &brain,
            ThinkArgs::new(&npcs, raw.as_slice())
                .adapter(&adapter, f)
                .state_version(1)
                .life(&mut table, &residents, 1),
            ThinkOut::new(&mut lived),
        )
        .unwrap();
    let mut opts = before.clone();
    let mut chosen = vec![0u32; ROWS];
    let opts_rep = th
        .think(
            &brain,
            ThinkArgs::new(&npcs, raw.as_slice())
                .adapter(&adapter, f)
                .state_version(1)
                .candidates(&runs, &list)
                .outcomes(&outcomes),
            ThinkOut::new(&mut opts).candidate(&mut chosen),
        )
        .unwrap();
    assert_eq!(life_before.len(), ROWS * LIFE_ROW_WORDS);

    println!(
        "replay_record_bench ({} build): {ROWS} rows of the sample role, {} MiB ring, \
         {ticks} ticks per call\n",
        if cfg!(debug_assertions) {
            "DEBUG"
        } else {
            "release"
        },
        RING_BYTES >> 20
    );
    println!("| record call | median ms per tick | fastest ms per tick | median ns per row |");
    println!("|---|---:|---:|---:|");
    let run = |label: &str, file: &str, rec: &mut dyn FnMut(&mut ReplayLog, u64)| {
        let mut log = ReplayLog::new(&brain, &adapter, RING_BYTES, ROWS as u32).unwrap();
        let mut ms = Vec::with_capacity(ticks);
        for t in 0..ticks as u64 {
            let t0 = Instant::now();
            rec(&mut log, t + 1);
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(|x, y| x.total_cmp(y));
        let median = ms[ms.len() / 2];
        println!(
            "| {label} | {median:.2} | {:.2} | {:.0} |",
            ms[0],
            median * 1e6 / ROWS as f64
        );
        if let Some(dir) = &out_dir {
            log.write(&dir.join(file)).unwrap();
        }
    };
    run("`record` (plain call)", "record.ekreplay", &mut |log, t| {
        log.record(t, &raw, f, &npcs, &before, &plain, &plain_rep)
            .unwrap()
    });
    run("`record_life`", "record_life.ekreplay", &mut |log, t| {
        log.record_life(
            t,
            &raw,
            f,
            &npcs,
            &before,
            &lived,
            &life_rep,
            None,
            t,
            &residents,
            &life_before,
            &table,
        )
        .unwrap()
    });
    run(
        "`record_think` (candidates, outcomes)",
        "record_think.ekreplay",
        &mut |log, t| {
            log.record_think(&ThinkCall {
                state_version: t,
                inputs: Inputs::F32(&raw),
                row_stride: f,
                npcs: &npcs,
                candidates: Some(CandidateSet {
                    runs: &runs,
                    list: &list,
                }),
                outcomes: Some(&outcomes),
                checked: true,
                life: None,
                before: &before,
                after: &opts,
                out_candidate: Some(&chosen),
                modes: None,
                squad: None,
                routine: None,
                target_features_extra: None,
                report: &opts_rep,
            })
            .unwrap()
        },
    );
}
