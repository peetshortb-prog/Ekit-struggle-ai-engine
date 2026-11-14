# Glossary

One meaning per word in these docs. Where the API spells it differently,
the API word is given.

**Tick.** One step of the game's simulation. The game's tick count is
the `state_version` of a think call and must advance from call to call;
lockstep peers compare their state per tick. (`ekt_engine_tick` is not a
tick in this sense: it advances the experimental GPU engine's queued work
and makes no decision.)

**Pulse.** One decision step: every NPC that is due decides once. A game
may pulse every tick, every few ticks, or once a day of game time in a
strategy game. Brain timings count pulses. API: `pulse` (the argument of
`ekt_thinker_think_life`), `verb_age_pulses`, `mode_age_pulses`,
`after <n> pulses` in a brain.

**Frame.** One rendered frame. Budgets (`budget_ns`, crowds) are per frame,
because that is the time the game has to spend.

**Brain.** One text file per role (`.brain`) that says how its NPCs score
verbs, targets and waypoints. API: `EktBrain`, `ekt_brain_*`.

**Adapter.** One text file (`.adapter`) that maps the game's raw fields
(`health`, `rounds`) to the brain's features (`hp_ratio`, `ammo_ratio`), so
the brain stays the same when the game's struct changes. API: `EktAdapter`.

**Thinker.** The object that runs a brain over a batch of NPC rows: it owns
the scratch memory and worker threads, so a think call allocates nothing.
Create one per brain and per worker thread that calls it. API:
`EktThinker`, `ekt_thinker_*`.

**Verb.** Something an NPC can do (`flank`, `heal_player`), written as an
`action` block in the brain. A decision names it twice: `action_id` is the
verb's id in the brain (`ekt_brain_verb_id`, `ekt_brain_name`), `verb_id` is
its index in that NPC's legal list for this call.

**Decision.** The three ids a think call returns per NPC: verb, target,
waypoint, plus the verb's score. API: `EktDecision`.

**Life.** Optional per-NPC state that outlives a pulse: goals, plans and the
last 8 events the game pushed. API: `EktLife`, `ekt_life_*`,
`ekt_thinker_think_life`.

**Resident.** One NPC's row in a life table, addressed by index.

**Perception.** Optional helpers that turn raw world facts (positions,
raycast results, noises, damage) into features such as `suspicion` and
`last_seen_age`, the same on every machine ([perception.md](perception.md)).
API: the perception table is `ekt_memory_*`.

**Mode.** A named state of an NPC (`unaware`, `alert`) with its own legal
verbs and biases, changed by `transition` lines in the brain.

**Replay.** A `.ekreplay` file holding a brain, its adapter and recorded
calls; any machine re-decides it and compares bit for bit. API:
`ekt_replay_*`.

**Golden replay.** A replay committed to the repository
(`crates/ekit-core/tests/golden/`) with the digest every platform must
re-decide it to (`digests.txt`). CI checks it on every platform it tests.
