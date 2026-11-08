//! Ekit stealth sample: three guards with alert levels (modes) and
//! perception, an intruder on a fixed path, 90 seconds of pulses.
//!
//! ```text
//! cargo run -p ekit-core --example stealth_sample [-- out.ekreplay]
//! ```
//!
//! Plays the level (`level.rs`), prints each guard's mode changes and the
//! sample's four rules (the same as `stealth.checks`, judged here in
//! Rust), and writes the replay (default
//! `examples/samples/stealth/stealth.ekreplay`). Exit status 1 if a rule
//! fails. Open the replay in the Workbench, or check it in CI:
//! `ekit-check --checks stealth.checks stealth.ekreplay`.

mod level;

fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/samples/stealth/stealth.ekreplay"
        )
        .to_owned()
    });
    let s = level::play();
    let modes = s.brain.mode_names();
    let verbs = s.brain.action_names();
    for g in 0..level::GUARDS {
        println!("guard {}:", g + 1);
        let mut last = u32::MAX;
        for f in &s.frames {
            let gf = &f.guards[g];
            if gf.mode != last {
                println!(
                    "  {:>5.1}s  pulse {:>3}  {:<10}  ({})",
                    f.pulse as f32 / level::HZ as f32,
                    f.pulse,
                    modes[gf.mode as usize],
                    verbs[gf.verb as usize]
                );
                last = gf.mode;
            }
        }
    }
    println!("shots at the intruder: {}", s.shots);
    let mut failed = false;
    for r in level::rules(&s) {
        let ok = r.passed();
        failed |= !ok;
        println!(
            "{} {} ({} episodes){}",
            if ok { "PASS" } else { "FAIL" },
            r.name,
            r.episodes,
            if r.violations.is_empty() {
                String::new()
            } else {
                format!(": {}", r.violations.join(", "))
            }
        );
    }
    std::fs::write(&out, &s.replay).expect("write the replay");
    println!(
        "wrote {out} ({} bytes, {} pulses); digest {:#018x}",
        s.replay.len(),
        s.frames.len(),
        s.digest()
    );
    std::process::exit(i32::from(failed));
}
