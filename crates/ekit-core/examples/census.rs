//! Census generator CLI: a seeded, deterministic NPC population from a
//! `.census` spec (see `docs/census.md`).
//!
//! ```text
//! cargo run -p ekit-core --example census -- examples/census/villagers.census \
//!     --brain examples/census/villager.brain --out villagers.csv
//! ```
//!
//! Options:
//! * `--out <file>`: write the population; `.json` writes JSON, anything
//!   else CSV. Repeat for both.
//! * `--brain <file.brain>`: check the spec against the brain that will
//!   play it (params it never reads, `times` params the census does not
//!   set, styles it lacks).
//! * `--seed <n>`: use this seed instead of the spec's.
//! * `--quiet`: no report; print only the digest line.
//! * `--strict`: exit 1 on any brain warning or an `OFF` report.
//!
//! Prints the report (quantiles, histograms, correlations and mixes against
//! the spec) and a final `digest 0x...` line.

use std::process::ExitCode;

use ekit_core::census::{check, CensusSpec};
use ekit_core::Brain;

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("census: {e}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let mut args = std::env::args().skip(1);
    let mut spec_path = None;
    let mut outs = Vec::new();
    let mut brain_path = None;
    let mut seed = None;
    let mut quiet = false;
    let mut strict = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => outs.push(args.next().ok_or("--out needs a file")?),
            "--brain" => brain_path = Some(args.next().ok_or("--brain needs a file")?),
            "--seed" => {
                let s = args.next().ok_or("--seed needs a number")?;
                seed = Some(s.parse::<u64>().map_err(|_| format!("bad seed '{s}'"))?);
            }
            "--quiet" => quiet = true,
            "--strict" => strict = true,
            "-h" | "--help" => {
                println!(
                    "usage: census <spec.census> [--out pop.csv|pop.json]... \
                     [--brain role.brain] [--seed n] [--quiet] [--strict]"
                );
                return Ok(ExitCode::SUCCESS);
            }
            s if s.starts_with("--") => return Err(format!("unknown option '{s}'")),
            s => {
                if spec_path.replace(s.to_owned()).is_some() {
                    return Err("give one spec file".to_owned());
                }
            }
        }
    }
    let spec_path = spec_path.ok_or("usage: census <spec.census> [--out pop.csv] (see --help)")?;
    let text =
        std::fs::read_to_string(&spec_path).map_err(|e| format!("cannot read {spec_path}: {e}"))?;
    let spec = CensusSpec::from_text(&text).map_err(|e| format!("{spec_path}: {e}"))?;
    let pop = spec.generate_with_seed(seed.unwrap_or(spec.seed()));

    let mut warnings = 0;
    if let Some(bp) = &brain_path {
        let bt = std::fs::read_to_string(bp).map_err(|e| format!("cannot read {bp}: {e}"))?;
        let brain = Brain::from_text(&bt).map_err(|e| format!("{bp}: {e}"))?;
        let found = check(&spec, &brain);
        warnings = found.len();
        for w in &found {
            eprintln!("warning: {}: {}", w.code, w.message);
        }
        if found.is_empty() && !quiet {
            println!("brain check: {bp} reads every param and has every style\n");
        }
    }
    for o in &outs {
        let body = if o.ends_with(".json") {
            pop.to_json(&spec)
        } else {
            pop.to_csv(&spec)
        };
        std::fs::write(o, body).map_err(|e| format!("cannot write {o}: {e}"))?;
    }
    let report = pop.report(&spec);
    if quiet {
        println!("digest {:#018x}", pop.digest());
    } else {
        print!("{}", report.to_text(&spec));
        for o in &outs {
            println!("wrote {o}");
        }
        println!("digest {:#018x}", pop.digest());
    }
    if strict && (warnings > 0 || !report.ok()) {
        return Ok(ExitCode::from(1));
    }
    Ok(ExitCode::SUCCESS)
}
