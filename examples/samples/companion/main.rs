//! Ekit companion sample: a companion with goals, plans, memory of events
//! and perception, travelling with the player for 90 seconds of pulses.
//!
//! ```text
//! cargo run -p ekit-core --example companion_sample [-- out.ekreplay]
//! ```
//!
//! Plays the level (`level.rs`), prints the companion's goal and verb
//! changes and the sample's rules (the same as `companion.checks`, judged
//! here in Rust), and writes the replay (default
//! `examples/samples/companion/companion.ekreplay`). Exit status 1 if a
//! rule fails.

mod level;

fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/samples/companion/companion.ekreplay"
        )
        .to_owned()
    });
    let s = level::play();
    let verbs = s.brain.action_names();
    let goals: Vec<String> = s.brain.goals().iter().map(|g| g.name.clone()).collect();
    let name = |g: u32| goals.get(g as usize).map_or("-", String::as_str);
    let mut last = (u32::MAX, u32::MAX);
    for f in &s.frames {
        if (f.goal, f.verb) != last {
            println!(
                "{:>5.1}s  pulse {:>3}  goal {:<15} {:<12} player {:>4.0}% hp, {:>4.1} m{}",
                f.pulse as f32 / level::HZ as f32,
                f.pulse,
                name(f.goal),
                verbs[f.verb as usize],
                f.player_hp * 100.0,
                f.player_dist,
                if f.interrupt { "  (ambush!)" } else { "" }
            );
            last = (f.goal, f.verb);
        }
    }
    let (mine, all) = level::last_hits(&s);
    println!(
        "bandages: {}; last hits: companion {mine} of {all}",
        s.heals
    );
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
