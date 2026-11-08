//! The AI director sample (`examples/samples/director`): one brain row
//! paces a 10-minute level, and its pacing keeps a guaranteed rhythm.
//!
//! `cargo test -p ekit-core --test director -- --nocapture` prints the
//! measured rhythm table that `docs/samples-director.md` quotes.

use ekit_core::lint::lint;
use ekit_core::{decisions_digest, Brain, ReplayFile};

#[path = "../../../examples/samples/director/sim.rs"]
mod sim;

use sim::{Names, Pulse};

/// The rhythm's bounds, in pulses (2 pulses = 1 s). Each follows from the
/// brain's modes, not from tuning; the comment says how.
///
/// At most this long between two peaks' first pulses: a peak lasts at most
/// 24 pulses ('after 24 pulses'), and a build-up turns into a peak once the
/// last peak pulse is 75 s old (151 pulses after it: the game's clock reads
/// 0 s on the pulse after the peak).
const MAX_PEAK_GAP: u32 = 24 + 150;
/// The first peak comes this soon: the level starts as if the last peak
/// were 30 s ago, so 'since_peak >= 75' holds after 45 s at the latest.
const FIRST_PEAK_BY: u32 = 90;
/// Relax begins at most this many pulses after a peak's first pulse (the
/// peak's last pulse is at most 23 after its first).
const RELAX_WITHIN: u32 = 24;
/// At least this long between two peaks' first pulses: peak min_stay 12,
/// relax min_stay 30, build_up min_stay 20.
const MIN_PEAK_GAP: u32 = 12 + 30 + 20;
/// Relax lasts 30 to 60 pulses (min_stay 30, 'after 60 pulses').
const RELAX_MIN: u32 = 30;
const RELAX_MAX: u32 = 60;
/// A peak lasts 12 to 24 pulses.
const PEAK_MIN: u32 = 12;
const PEAK_MAX: u32 = 24;

/// The golden level's decisions digest (`decisions_digest` over all 1200
/// decisions, oldest first). A change here is a change to the director's
/// decisions: say why in the pull request.
const GOLDEN_DIGEST: u64 = 0x3b5f_d9f9_485f_4cc8;

fn level(seed: u64) -> (Brain, Vec<Pulse>) {
    let b = sim::brain();
    let ad = sim::adapter(&b);
    let mut v = sim::run_levels(&b, &ad, &[seed], sim::LEVEL_PULSES, 1, None);
    (b, v.pop().unwrap())
}

#[test]
fn the_director_parses_lints_clean_and_round_trips() {
    let b = sim::brain();
    assert_eq!(b.mode_names(), ["build_up", "peak", "relax"]);
    for v in [
        "build_up",
        "spawn_wave",
        "spawn_special",
        "peak",
        "relax",
        "reward",
        "hold",
    ] {
        assert!(b.verb_id(v).is_some(), "verb {v}");
    }
    let w = lint(&b);
    assert!(w.is_empty(), "{w:#?}");
    assert_eq!(Brain::from_text(&b.to_text().unwrap()).unwrap(), b);
    assert_eq!(Brain::from_bytes(&b.to_bytes()).unwrap(), b);
    sim::adapter(&b);
}

/// Every bound of the rhythm, checked on one level's pulses.
fn assert_rhythm(seed: u64, n: &Names, pulses: &[Pulse]) {
    let r = sim::measure(n, pulses);
    let at = |what: &str| format!("seed {seed:#x}: {what}\n{r:#?}");
    assert!(!r.peaks.is_empty(), "{}", at("no peak"));
    assert!(r.peaks[0].0 <= FIRST_PEAK_BY, "{}", at("first peak late"));
    for &g in &r.peak_gaps {
        assert!(g <= MAX_PEAK_GAP, "{}", at("peaks too far apart"));
        assert!(g >= MIN_PEAK_GAP, "{}", at("peaks too close"));
    }
    // After the last peak, the next is due within MAX_PEAK_GAP too: the
    // level may end first, but not by more.
    let last = r.peaks.last().unwrap().0;
    assert!(
        pulses.len() as u32 - last <= MAX_PEAK_GAP,
        "{}",
        at("no peak at the end")
    );
    for (i, &(_, len)) in r.peaks.iter().enumerate() {
        let cut = i + 1 == r.peaks.len() && r.relax_after_peak[i].is_none();
        if !cut {
            assert!(
                (PEAK_MIN..=PEAK_MAX).contains(&len),
                "{}",
                at("peak length")
            );
        }
    }
    for (i, rel) in r.relax_after_peak.iter().enumerate() {
        match rel {
            Some(d) => assert!(*d <= RELAX_WITHIN, "{}", at("relax late")),
            None => assert_eq!(i + 1, r.peaks.len(), "{}", at("a peak with no relax")),
        }
    }
    let n_relax = r.relax_lengths.len();
    for (i, &len) in r.relax_lengths.iter().enumerate() {
        assert!(len <= RELAX_MAX, "{}", at("relax too long"));
        if i + 1 < n_relax {
            assert!(len >= RELAX_MIN, "{}", at("relax too short"));
        }
    }
    assert_eq!(r.spawns_in_relax, 0, "{}", at("spawn during relax"));
    assert_verb_timing(seed, n, pulses);
    // Every pulse's verb is one its mode allows, and peaks happen only in
    // the peak mode.
    let b = sim::brain();
    for (p, x) in pulses.iter().enumerate() {
        let md = &b.modes().modes[x.mode.mode_id as usize];
        assert!(
            md.allows(x.decision.action_id as usize),
            "seed {seed:#x} pulse {p}"
        );
        assert_eq!(
            x.decision.action_id == n.peak,
            x.mode.mode_id == n.mode_peak,
            "seed {seed:#x} pulse {p}"
        );
    }
}

/// `min_commit` and `cooldown` as the engine applies them, seen in the
/// runs of verbs: `(verb, min_commit, cooldown)`.
fn assert_verb_timing(seed: u64, n: &Names, pulses: &[Pulse]) {
    // Runs of one verb: (verb, first pulse, length).
    let mut runs: Vec<(u32, usize, usize)> = Vec::new();
    for (p, x) in pulses.iter().enumerate() {
        match runs.last_mut() {
            Some(r) if r.0 == x.decision.action_id => r.2 += 1,
            _ => runs.push((x.decision.action_id, p, 1)),
        }
    }
    for (verb, commit, cooldown) in [(n.spawn_wave, 2, 10), (n.reward, 2, 40)] {
        for (i, &(v, start, len)) in runs.iter().enumerate() {
            if v != verb {
                continue;
            }
            // min_commit: the run lasts long enough, unless the next pulse
            // is in a mode where the verb is not legal, or the level ended.
            let end = start + len;
            let cut =
                end == pulses.len() || pulses[end].mode.mode_id != pulses[end - 1].mode.mode_id;
            assert!(
                len >= commit || cut,
                "seed {seed:#x}: verb {v} ran {len} pulses from {start}"
            );
            // cooldown: left for one other verb, it comes back only after
            // that verb has run `cooldown` pulses (the engine's cooldown
            // reads the verb before the current one).
            if let (Some(mid), Some(next)) = (runs.get(i + 1), runs.get(i + 2)) {
                if next.0 == verb {
                    assert!(
                        mid.2 >= cooldown,
                        "seed {seed:#x}: verb {v} back at {} after {} pulses",
                        next.1,
                        mid.2
                    );
                }
            }
        }
    }
}

#[test]
fn the_pacing_rhythm_holds_on_the_golden_level() {
    let (b, pulses) = level(sim::GOLDEN_SEED);
    assert_eq!(pulses.len() as u32, sim::LEVEL_PULSES);
    assert_rhythm(sim::GOLDEN_SEED, &Names::of(&b), &pulses);
}

#[test]
fn the_pacing_rhythm_holds_on_many_levels() {
    let b = sim::brain();
    let ad = sim::adapter(&b);
    let n = Names::of(&b);
    let seeds: Vec<u64> = (1..=64).collect();
    let levels = sim::run_levels(&b, &ad, &seeds, sim::LEVEL_PULSES, 1, None);
    let (mut peaks, mut stress_peaks, mut stress_exits) = (0, 0, 0);
    for (s, pulses) in seeds.iter().zip(&levels) {
        assert_rhythm(*s, &n, pulses);
        let r = sim::measure(&n, pulses);
        peaks += r.peaks.len() as u32;
        stress_peaks += r.stress_peaks;
        stress_exits += r.stress_exits;
    }
    // The squad does drive the director: the stress transitions fire, and
    // the time limits are only the fallback. Both kinds happen.
    assert!(stress_peaks > peaks / 2, "{stress_peaks} of {peaks}");
    assert!(stress_peaks < peaks, "{stress_peaks} of {peaks}");
    assert!(
        stress_exits > 0 && stress_exits < peaks,
        "{stress_exits} of {peaks}"
    );
}

#[test]
fn reruns_are_bit_identical_and_the_replay_re_decides() {
    let b = sim::brain();
    let ad = sim::adapter(&b);
    let mut log = sim::replay_log(&b, &ad, 1);
    let a = sim::run_levels(
        &b,
        &ad,
        &[sim::GOLDEN_SEED],
        sim::LEVEL_PULSES,
        1,
        Some(&mut log),
    );
    let again = sim::run_levels(&b, &ad, &[sim::GOLDEN_SEED], sim::LEVEL_PULSES, 1, None);
    assert_eq!(a, again);
    let two = sim::run_levels(&b, &ad, &[sim::GOLDEN_SEED], sim::LEVEL_PULSES, 2, None);
    assert_eq!(a, two);
    assert_eq!(log.records(), u64::from(sim::LEVEL_PULSES));
    assert_eq!(log.dropped(), 0);
    let file = ReplayFile::from_bytes(&log.to_bytes()).unwrap();
    assert!(file.brain.has_modes());
    let (rep, digest) = file.replay_with_digest().unwrap();
    assert_eq!(rep.mismatched_records, 0);
    assert_eq!(rep.records, sim::LEVEL_PULSES);
    let ours = decisions_digest(a[0].iter().map(|p| &p.decision));
    assert_eq!(digest, ours, "the replay re-decides the same decisions");
    assert_eq!(
        ours, GOLDEN_DIGEST,
        "golden level digest {ours:#018x} != {GOLDEN_DIGEST:#018x}"
    );
}

/// 512 levels side by side (a server running many matches): enough rows
/// that a 2-thread thinker really splits the batch. Same bits either way,
/// and each level the same as when it runs alone.
#[test]
fn one_and_two_threads_decide_the_same_bits() {
    let b = sim::brain();
    let ad = sim::adapter(&b);
    let seeds: Vec<u64> = (0..512u64).map(|i| 1000 + i).collect();
    let pulses = 240;
    let th = ekit_core::CpuThinker::with_threads(&b, seeds.len() as u32, 0, 2).unwrap();
    assert_eq!(th.threads(), 2, "512 rows are enough to split");
    let one = sim::run_levels(&b, &ad, &seeds, pulses, 1, None);
    let two = sim::run_levels(&b, &ad, &seeds, pulses, 2, None);
    assert_eq!(one, two);
    for i in [0usize, 255, 511] {
        let alone = sim::run_levels(&b, &ad, &[seeds[i]], pulses, 1, None);
        assert_eq!(alone[0], one[i], "level {i}");
    }
}

/// The rhythm table in docs/samples-director.md, printed from the golden
/// level and from 64 more (run with --nocapture to see it).
#[test]
fn print_the_rhythm_table() {
    let b = sim::brain();
    let ad = sim::adapter(&b);
    let n = Names::of(&b);
    let (_, golden) = level(sim::GOLDEN_SEED);
    let g = sim::measure(&n, &golden);
    let seeds: Vec<u64> = (1..=64).collect();
    let many: Vec<sim::Rhythm> = sim::run_levels(&b, &ad, &seeds, sim::LEVEL_PULSES, 1, None)
        .iter()
        .map(|p| sim::measure(&n, p))
        .collect();
    let all =
        |f: &dyn Fn(&sim::Rhythm) -> Vec<u32>| -> Vec<u32> { many.iter().flat_map(f).collect() };
    let fmt = |v: Option<(u32, u32, u32)>| match v {
        Some((a, m, z)) => format!("{a} / {m} / {z}"),
        None => "-".into(),
    };
    let peaks_of = |r: &sim::Rhythm| vec![r.peaks.len() as u32];
    let first_of = |r: &sim::Rhythm| r.peaks.first().map(|p| p.0).into_iter().collect();
    let len_of = |r: &sim::Rhythm| {
        r.peaks
            .iter()
            .zip(&r.relax_after_peak)
            .filter(|(_, rel)| rel.is_some())
            .map(|(p, _)| p.1)
            .collect()
    };
    let gap_of = |r: &sim::Rhythm| r.peak_gaps.clone();
    let rel_of = |r: &sim::Rhythm| r.relax_after_peak.iter().flatten().copied().collect();
    let rlen_of = |r: &sim::Rhythm| {
        let mut v = r.relax_lengths.clone();
        if r.ends_in_relax {
            v.pop();
        }
        v
    };
    let sp_of = |r: &sim::Rhythm| vec![r.stress_peaks];
    let se_of = |r: &sim::Rhythm| vec![r.stress_exits];
    let wave_of = |r: &sim::Rhythm| vec![r.waves];
    let spec_of = |r: &sim::Rhythm| vec![r.specials];
    let rew_of = |r: &sim::Rhythm| vec![r.rewards];
    let mode_of = |i: usize| move |r: &sim::Rhythm| vec![r.mode_pulses[i]];
    let wgap_of = |r: &sim::Rhythm| {
        if r.min_wave_gap == u32::MAX {
            vec![]
        } else {
            vec![r.min_wave_gap]
        }
    };
    let relax_spawns: u32 = many.iter().map(|r| r.spawns_in_relax).sum();
    type Row<'a> = (&'a str, &'a dyn Fn(&sim::Rhythm) -> Vec<u32>);
    let m0 = mode_of(0);
    let m1 = mode_of(1);
    let m2 = mode_of(2);
    let rows: [Row; 15] = [
        ("peaks per level", &peaks_of),
        ("peaks started by intensity >= 0.7", &sp_of),
        ("peaks ended early by intensity >= 0.95", &se_of),
        ("first peak starts at pulse", &first_of),
        ("peak length (pulses, complete peaks)", &len_of),
        ("pulses between peak starts", &gap_of),
        ("relax begins, pulses after peak start", &rel_of),
        ("relax length (pulses, complete stretches)", &rlen_of),
        ("pulses in build_up", &m0),
        ("pulses in peak", &m1),
        ("pulses in relax", &m2),
        ("spawn_wave runs per level", &wave_of),
        ("spawn_special runs per level", &spec_of),
        ("reward runs (supply drops) per level", &rew_of),
        ("fewest pulses between two spawn_wave starts", &wgap_of),
    ];
    println!(
        "| measure | golden level ({:#x}) | 64 levels: min / median / max |",
        sim::GOLDEN_SEED
    );
    println!("| --- | --- | --- |");
    for (name, f) in rows {
        println!(
            "| {name} | {} | {} |",
            fmt(sim::spread(&f(&g))),
            fmt(sim::spread(&all(f)))
        );
    }
    println!(
        "| spawns decided in relax | {} | {} (total) |",
        g.spawns_in_relax, relax_spawns
    );
}
