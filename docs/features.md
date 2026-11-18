# Features at a glance

Decision QA for game AI, in one list. Each item links to the guide that
covers it; the words are defined in the [glossary](glossary.md).

- **Same bits everywhere**: exactly specified math (its own `exp`) on Windows, macOS, Linux, x86_64 and ARM, any thread count.
- **Checked in CI**: a battle recorded on Linux re-decides to the same bits on macOS ARM, Windows, Linux ARM64 and WebAssembly; Android and iOS build ([platform tiers](determinism.md#platform-tiers); the contract and its limits: [docs/determinism.md](determinism.md)).
- **Replays**: the game records its calls into a `.ekreplay` file that re-decides bit for bit on any machine (`ReplayFile::replay`, `ekt_replay_*`), life (goals, plans, remembered events) included, so a player's bug report reproduces on the developer's PC.
- **Lockstep**: every client can run the AI; a per-tick AI hash and a 4-peer lockstep / rollback demo show it ([docs/lockstep.md](lockstep.md)).
- **Regression tests**: in a recorded battle, a changed weight shows up as the first differing row.
- **One text brain per role**: utility scores with response curves, a supervisor (legal verbs, safe and survive actions, interrupts), playstyles, goals with fixed plans or a bounded, deterministic planner (`plan auto`), verb x target scoring, vetoes, commitment timing, memory, composition (`include`, `const`, `override`), and a lint.
- **Frame-safe**: budgeted crowds with priority and starvation protection, budget shares between roles, squad followers that cost nothing, hot-swap that replays held-out rows before a new brain goes live, no heap allocation per call.
- **CPU first**: the CPU-only build has no GPU dependencies; an optional, experimental GPU path and helper process for very large crowds measure on the player's machine whether the GPU pays off ([MEASUREMENTS.md](../MEASUREMENTS.md)).
