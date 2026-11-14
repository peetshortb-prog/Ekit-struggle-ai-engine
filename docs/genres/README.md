# Genre guides

One page per kind of game: which Fatelock features matter for it and why, a
starter brain that loads and that lint finds no fault in (a brain with goals
or `remember` lines gets the `life-only` note: those lines need a think
call with a life table), the per-tick integration loop,
the `.checks` rules worth writing, how to record and replay a bug, and the
usual mistakes. Read the [quickstart](../quickstart.md) first if you have
not run a decision yet.

| your game | read | starter brain |
|---|---|---|
| Stealth or immersive sim: guards with alert levels, senses and searches | [stealth.md](stealth.md) | `examples/genres/stealth.brain` |
| Cover or squad shooter: cover, flanking, only N attackers at once | [squad-shooter.md](squad-shooter.md) | `examples/genres/squad-shooter.brain` |
| RTS with lockstep multiplayer: thousands of units, every peer simulates | [rts-lockstep.md](rts-lockstep.md) | `examples/genres/rts-lockstep.brain` |
| Colony or life sim: routines, needs, personalities, crowds | [colony-life-sim.md](colony-life-sim.md) | `examples/genres/colony-life-sim.brain` |
| Companions and followers: intent, memory, not stealing the spotlight | [companions.md](companions.md) | `examples/genres/companions.brain` |
| Fighting game with rollback netcode: re-deciding past frames | [fighting-rollback.md](fighting-rollback.md) | `examples/genres/fighting-rollback.brain` |
| Open world: crowds with level of detail, variety and pacing | [open-world-crowds.md](open-world-crowds.md) | `examples/genres/open-world-crowds.brain` |

## Every starter brain is tested

Every starter brain in `examples/genres/` loads with its adapter.
`crates/ekit-core/tests/genres.rs` loads each one with its adapter,
lints it (only the `life-only` note is allowed, for brains that use goals or
memory), decides 60 seeded pulses of 600 NPCs carrying modes, the verb clock
and residents like a game, checks one thread against two bit for bit, and
fails if any verb is never chosen. The same test checks that every guide
carries its brains verbatim.

The brains in `examples/genres/pending/` use squad tokens
(`squad-shooter-tokens`), schedules and needs (`colony-life-sim-routine`)
and the bounded planner (`companions-planner`). They are decided by the
squad, routine and life calls, not the plain call the test above runs, so
the test loads and lints them only: lint's one note for each says which
call reads those lines (`squad-only`, `routine-only`, `life-only`).

## The `.checks` rules

The rules in each guide are for `ekit-check`, part of the separate,
commercial Fatelock Workbench: designers' rules run as pass/fail decision tests
over recorded battles, in CI. Every rule block in these guides was checked
with `ekit-check --lint --brain <starter brain>` against its starter brain.
A `.checks` `where` line reads features, `style`, `verb`, `recorded`,
`legal`, `reason`, `interrupt`, `npc`, `record`, `target` and `waypoint`;
it does not read a brain's mode, so the rules below use the features that
drive the modes.

## Shared vocabulary

- **Pulse**: one decision call for an NPC. It can be every frame, every
  simulation tick, or twice a second; you choose.
- **Plain path**: `ekt_thinker_think_cpu` (and `_compact`, and the budgeted
  crowd). Modes, styles, curves, vetoes, targets and timing work here.
- **Life path**: `ekt_thinker_think_life` with a resident table
  (`ekt_life_create`). Goals, plans and `remember` lines are read only here.
- **Recording**: `ekt_replay_create` + `ekt_replay_record` (or
  `_record_modes` for a brain with modes) after each think call, then
  `ekt_replay_write`. `ekt_replay_check_file` re-decides the file bit for
  bit. A life call is recorded with `ekt_replay_record_life`.
