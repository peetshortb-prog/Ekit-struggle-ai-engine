//! Ekit AI director sample: Left 4 Dead-style pacing from one brain row.
//!
//! The director is decided once per pulse (2 pulses/s) over a 10-minute
//! level, with the level's aggregates as its features, and orders the
//! pacing: `build_up`, `spawn_wave`, `spawn_special`, `peak`, `relax`,
//! `reward`, `hold`. Its modes `build_up -> peak -> relax -> build_up` give
//! the pacing a guaranteed rhythm. The squad it paces is a seeded model of
//! four survivors (`sim.rs`). See `docs/samples-director.md`.
//!
//! ```text
//! cargo run -p ekit-core --example director -- [options]
//!   --seed N        the level's seed (default: the golden level's)
//!   --out FILE      write the replay (.ekreplay) of the whole level
//!   --timeline      print every stretch of mode and verb
//! ```
//!
//! Prints the measured rhythm and the decisions' digest.

use std::path::PathBuf;

use ekit_core::decisions_digest;

#[path = "sim.rs"]
mod sim;

fn main() {
    let mut seed = sim::GOLDEN_SEED;
    let mut out: Option<PathBuf> = None;
    let mut show_timeline = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--seed" => {
                let v = args.next().unwrap_or_default();
                seed = match v.strip_prefix("0x") {
                    Some(h) => u64::from_str_radix(h, 16),
                    None => v.parse(),
                }
                .unwrap_or_else(|_| usage(&format!("bad seed '{v}'")));
            }
            "--out" => out = Some(args.next().unwrap_or_else(|| usage("--out FILE")).into()),
            "--timeline" => show_timeline = true,
            other => usage(&format!("unknown option '{other}'")),
        }
    }
    let b = sim::brain();
    let ad = sim::adapter(&b);
    let n = sim::Names::of(&b);
    let mut log = sim::replay_log(&b, &ad, 1);
    let levels = sim::run_levels(&b, &ad, &[seed], sim::LEVEL_PULSES, 1, Some(&mut log));
    let pulses = &levels[0];
    if show_timeline {
        for line in sim::timeline(&b, pulses) {
            println!("{line}");
        }
    }
    let r = sim::measure(&n, pulses);
    println!(
        "level seed {seed:#x}: {} pulses ({} s)",
        pulses.len(),
        pulses.len() as u32 / sim::PULSES_PER_SECOND
    );
    println!(
        "pulses in build_up / peak / relax: {} / {} / {}",
        r.mode_pulses[0], r.mode_pulses[1], r.mode_pulses[2]
    );
    let first: Vec<u32> = r.peaks.iter().map(|p| p.0).collect();
    let lens: Vec<u32> = r.peaks.iter().map(|p| p.1).collect();
    println!("peaks: {} starting at pulses {first:?}", r.peaks.len());
    println!("peak lengths: {lens:?}");
    println!("pulses between peak starts: {:?}", r.peak_gaps);
    println!(
        "relax entered, pulses after peak start: {:?}",
        r.relax_after_peak
    );
    println!("relax lengths: {:?}", r.relax_lengths);
    println!(
        "spawn_wave {} / spawn_special {} / reward {}; spawns in relax: {}",
        r.waves, r.specials, r.rewards, r.spawns_in_relax
    );
    let digest = decisions_digest(pulses.iter().map(|p| &p.decision));
    println!("decisions digest: {digest:#018x}");
    if let Some(path) = out {
        log.write(&path).expect("write replay");
        println!("replay: {} ({} records)", path.display(), log.records());
    }
}

fn usage(why: &str) -> ! {
    eprintln!("director: {why}\nusage: director [--seed N] [--out FILE] [--timeline]");
    std::process::exit(2);
}
