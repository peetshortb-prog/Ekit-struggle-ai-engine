# Companion sample

A companion with goals and fixed plans, memory of events and perception
familiarity, travelling with the player for 90 seconds at 5 pulses a
second: two ambushes, a fall, a stranger, a sprint. The walk-through is
in [docs/samples.md](../../../docs/samples.md#the-companion).

| file | |
|---|---|
| `companion.brain`, `companion.adapter` | the companion: goals escort, patch_up, fight_back, weather_ambush; events player_hurt, ambush, enemy_down |
| `level.rs` | the level: the road, the fights (scripted from a seed), medkits, the interrupt and the events the game pushes |
| `main.rs` | `cargo run -p ekit-core --example companion_sample [-- out.ekreplay]` |
| `companion.ekreplay` | the recorded session (format 7: every perceive call and decision) |
| `companion.checks` | the rules: `ekit-check --checks companion.checks companion.ekreplay` |

The companion decides through the life path; a replay does not carry the
resident table yet, so the Workbench re-decides it without goals and
memory and the rules read `recorded` (see docs/samples.md, "Why
`recorded`").

`crates/ekit-core/tests/samples.rs` plays the level, judges the rules in
Rust and pins the session's digest. After changing the brain or the level:
`EKT_WRITE_GOLDEN=1 cargo test -p ekit-core --test samples -- --nocapture`
rewrites the replay and prints the new digest.
