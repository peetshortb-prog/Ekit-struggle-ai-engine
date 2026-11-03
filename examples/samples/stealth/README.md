# Stealth guard sample

Three guards with alert levels (modes) and perception, an intruder on a
fixed path, 90 seconds at 5 pulses a second. The walk-through is in
[docs/samples.md](../../../docs/samples.md#the-stealth-guard).

| file | |
|---|---|
| `guard.brain`, `guard.adapter` | the guard: modes unaware, suspicious, searching, alert, returning; features from the perception helpers |
| `level.rs` | the level: walls (the game's raycast), lamps, the intruder's path, the bottle, the locker, how each verb moves a guard |
| `main.rs` | `cargo run -p ekit-core --example stealth_sample [-- out.ekreplay]` |
| `stealth.ekreplay` | the recorded session (format 7: perception and modes) |
| `stealth.checks` | the rules: `ekit-check --checks stealth.checks stealth.ekreplay` |

`crates/ekit-core/tests/samples.rs` plays the level, judges the rules in
Rust and pins the session's digest. After changing the brain or the level:
`EKT_WRITE_GOLDEN=1 cargo test -p ekit-core --test samples -- --nocapture`
rewrites the replay and prints the new digest.
