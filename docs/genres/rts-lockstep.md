# RTS with lockstep multiplayer

For a real-time strategy game (or any game with many units) whose
multiplayer is lockstep: peers exchange only player commands and every peer
simulates the whole world, AI included. Everything here is on `main`.

The deal: Fatelock gives the same decision bits for the same rows on every
peer, on any thread count. The game must give it the same rows. Most of
this guide is about the second half. Read [lockstep.md](../lockstep.md)
alongside it; it holds the full rules and the 4-peer demo.

## The features that matter

1. **The CPU thinker, never the GPU path, inside the simulation.** The CPU
   decision path uses only exactly specified math (the engine's own `exp`)
   and is bit-identical on Windows, macOS, Linux, x86_64, ARM and
   WebAssembly ([determinism.md](../determinism.md)). GPU float sums are not
   part of the promise.
2. **Fixed rows, not a time budget.** A time-budgeted crowd decides as many
   units as fit in `budget_ns`, and that depends on the machine. In
   lockstep, decide every unit every tick, or a fixed number per tick in a
   fixed order: `ekt_crowd_set_fixed_rows`, or your own round robin over a
   gathered batch (needed if you record, see below).
3. **The AI state hash.** `ekt_decisions_hash(live, n, tick, &h)` (and
   `ekt_life_hash` if you use goals or memory) checksums a tick's AI state
   with integer arithmetic only (EKIT-AIHASH v1, fixed forever). Send it in
   the next input message; a mismatch names the tick it happened on.
4. **Threads and float modes are safe.** A batch is split over threads by
   whole rows, so decisions are bit for bit what one thread gives, and the
   thread count may differ between peers. On x86_64 and AArch64 every
   decision call sets IEEE default float modes for its own duration and
   restores the host's, so an engine that runs its sim thread with
   flush-to-zero still gets the same decisions.
5. **Followers and compact rows for scale.** A unit that should mirror its
   group leader is a squad follower (`ekt_squads_set_leader`): it copies the
   leader's decision in `ekt_squads_apply` and takes no row of thinking.
   `ekt_thinker_think_compact` takes 96-byte rows plus only the targets,
   waypoints and verbs each unit lists, instead of 1,156-byte full rows.
6. **Commands as legal lists and styles.** The player's order is not a
   score: "hold position" leaves only the verbs that order allows, an
   attack-move sets a feature, a stance is the row's `style_id`. A brain
   can never pick a verb the game did not list.

## Starter brain

`examples/genres/rts-lockstep.brain` (adapter
`examples/genres/rts-lockstep.adapter`):

```text
# Ekit Brain - starter unit for a lockstep RTS (docs/genres/rts-lockstep.md).
#
# One file for every combat unit of a type. The player's commands do not go
# through the brain's scores: the game turns them into the legal list
# ('hold position' leaves only hold and attack in range) and a feature
# (ordered_attack), and the player's stance is the row's style. Every
# number the game sends must come from simulated state and confirmed
# inputs (integers or one correctly rounded operation per feature), so
# every peer builds the same rows.
#
# Features (0..1):
#   hp_ratio        own health
#   enemy_near      enemies in weapon range, saturating at the unit's limit
#   outnumbered     enemy strength nearby / (own + enemy), 0.5 = even
#   rally_far       distance to the rally point / the leash
#   ordered_attack  1 while the player's attack-move order is active
# Per target:
#   distance        0 = in contact, 1 = edge of sight
#   weakness        1 - that enemy's health ratio
#   threat          that enemy's damage per second against this unit, scaled

brain_version = 1
schema_version = 1
min_format = 13
waypoint_slots = 4
confidence_threshold = 0.20
switch_cost = 0.6
safe_action = hold
survive_action = retreat
features = hp_ratio, enemy_near, outnumbered, rally_far, ordered_attack
range hp_ratio 0 1
range enemy_near 0 1
range outnumbered 0 1
range rally_far 0 1
range ordered_attack 0 1
target_features = distance, weakness, threat
target_range distance 0 1
target_range weakness 0 1
target_range threat 0 1
styles = aggressive, defensive

action hold
  bias 0.5
  feature enemy_near -0.5
  keep_bonus 0.3

action attack
  feature enemy_near 2.0
  feature hp_ratio 1.0
  feature outnumbered -1.0
  target weakness 1.0                         # focus fire: finish the hurt one
  target threat 0.5
  target distance -1.5
  consider enemy_near curve step at=0.05      # nobody in range: never

action attack_move
  bias -0.5
  feature ordered_attack 2.5
  feature enemy_near -1.0                     # in contact, attack instead
  feature hp_ratio 0.5

action regroup
  feature rally_far 2.0 curve points 0:0 0.5:0.2 1:1   # strayed far from the rally point
  feature outnumbered 1.0
  feature ordered_attack -1.0

action retreat
  feature hp_ratio -3.0 curve clamp lo=0 hi=0.4
  feature outnumbered 2.0 curve logistic mid=0.75 k=12
  switch_cost 0.1
  min_commit 3                                # no dancing at the edge of range

style defensive
  attack target distance -3.0                 # only what is right in front
  attack_move bias -1.0
  hold bias 1.0
```

`gallery/rts_worker/` is a gatherer for the same game (`gather`,
`return_cargo`, `build`), and `gallery/cavalry/` a mounted unit.

## The loop, per tick

```c
/* At match start, identical on every peer */
ekt_brain_load_file("rts-lockstep.brain", &brain);   /* compare a hash of the files in the lobby */
ekt_adapter_load_file("rts-lockstep.adapter", brain, &adapter);
ekt_thinker_create(brain, MAX_UNITS, 0, EKT_THREADS_PER_CORE, &thinker);    /* one thread per core: allowed */
ekt_squads_create(MAX_UNITS, &squads);
ekt_replay_create(brain, adapter, 256u << 20, BATCH, &log);

/* Every simulation tick, after the tick's confirmed inputs are applied */
first = (tick * BATCH) % thinkers_count;          /* round robin, fixed size */
for (k = 0; k < BATCH; k++) {
    Unit *u = thinkers[(first + k) % thinkers_count];  /* leaders and independents, sorted by unit id */
    fill_raw_row(&raw[k * STRIDE], u);            /* from simulated state only: integers,
                                                     one correctly rounded op per feature */
    c = &cands[k];  memset(c, 0, sizeof *c);
    c->npc_id = u->id;
    c->legal_count = legal_for_order(u, c->legal_verbs);   /* the player's command */
    c->style_id = u->stance;                      /* aggressive / defensive */
    nominate_targets(u, c);                       /* sorted by (distance, unit id) */
    c->last_verb_id = u->decision.action_id;
    c->verb_age_pulses = u->verb_age;  c->prev_verb_id = u->prev_verb;
    c->interrupt = u->hit_this_tick;
    before[k] = u->decision;
}
ekt_thinker_think_cpu(thinker, brain, tick, adapter, view(raw, BATCH * STRIDE), STRIDE,
                      cands, BATCH, fresh, NULL, 0, &report);
ekt_replay_record(log, tick, view(raw, BATCH * STRIDE), STRIDE, cands, BATCH,
                  before, fresh, &report);
scatter(fresh, units);                            /* into the unit table, by id */
ekt_squads_apply(squads, all_cands, all_decisions, NULL);   /* followers copy leaders */

ekt_decisions_hash(all_decisions, unit_count, tick, &h);
send_with_next_input(h);                          /* compare with every peer's */
```

Use the tick number as `state_version`; the desync finder matches the two
recordings call by call by it. If you do not record, `ekt_crowd_create` +
`ekt_crowd_set_fixed_rows(crowd, BATCH)` + `ekt_thinker_think_budget` does
the same round robin inside the engine, repeatably; snapshot the cursor
position if you roll back and restore it with `ekt_crowd_seek`.

## What the game must keep deterministic itself

From [lockstep.md](../lockstep.md); these are where lockstep games desync,
and none of them is inside Fatelock:

- **Inputs from simulated state only.** Rows and candidates are built from
  the simulation and confirmed commands, never from render state, the
  camera, frame rate or wall-clock time.
- **Deterministic float math on the game side.** No fast-math, the same
  operation order everywhere, no x87 builds. Integer positions and one
  correctly rounded operation per feature (`sqrt`, `/`) are the safe
  choice; the demo does exactly that.
- **Fixed order.** Fill rows by unit id, not in a hash map's order.
  Nominate targets with a deterministic tie-break.
- **The same files and calls.** The same brain and adapter on every peer
  (check a hash in the lobby), the same call sequence per tick. Hot-swap a
  brain only at a tick every peer agreed on.
- **Seeds from the match.** If a brain uses `variety`, the per-row
  `variety_seed` comes from the match seed and the tick, never a clock.
- **Snapshot what decisions depend on** if you also roll back: the verb
  clock, the live decision array (a failed row keeps last tick's decision),
  `ekt_life_copy` of the resident table, the crowd cursor.

## Checks to write

```text
# Units that are hurt and outnumbered pull back.
check hurt_outnumbered_units_retreat
  where hp_ratio < 0.2
  where outnumbered > 0.8
  expect retreat >= 70%

# An attack-move order is followed while nothing is in range.
check attack_move_is_obeyed
  where ordered_attack >= 1
  where enemy_near < 0.05
  where interrupt = no
  expect attack_move >= 90%

# No dancing at the edge of range.
check no_retreat_attack_dance
  at most 2 times in 30 pulses: retreat <-> attack

# A defensive stance does not run off.
check defensive_units_hold
  where style = defensive
  expect attack_move <= 5%
```

These test the brain. The determinism of the match is tested by the hash
every tick, the desync-check kit on each target platform and the desync
finder below.

## Record and replay a desync

- Every peer records its think calls into a ring (`ekt_replay_record`, the
  tick as `state_version`). On a hash mismatch every peer writes its ring
  (`ekt_replay_write`) and the files go to the developer.
- `ekit-check --first-divergence peer0.ekreplay peer3.ekreplay` walks both
  files call by call and row by row, stops at the first difference in
  anything the AI was given or decided, and says whose fault it is:
  **different inputs** (the game fed this unit another state: the desync
  is in the game, before this call; the differing fields are listed),
  **different brain** (another brain, adapter or decision math), or
  **determinism bug** (identical inputs and brain, different decision:
  send both files). Exit code 1 at a divergence.
- `cargo run --release -p ekit-core --example lockstep -- --perturb 5000`
  shows the same thing in the demo: a 1 cm input bug on one peer is caught
  on tick 5000 with the first differing unit and both peers' decisions.
- Before shipping on a new platform (a console, a phone, another
  compiler), build the desync-check kit there
  (`crates/ekit-ffi/examples/c/desync_check.c`,
  [desync-check.md](../desync-check.md)): it re-decides the golden battles
  through the C API, with and without flush-to-zero, and prints PASS or
  FAIL.

## Pitfalls

- **A time budget in a lockstep game.** It decides a different set of
  units on a slower peer. Fixed rows only.
- **The GPU thinker in the simulation.** Its verbs match the CPU's except
  where the two best verbs are within GPU float noise; that is a
  measurement, not a promise. Keep it for crowds only one machine
  simulates.
- **Hashing too early.** Hash the live decision array after the think call,
  `ekt_decisions_apply` and `ekt_squads_apply`, then the life table.
- **Followers of followers.** A leader is never a follower; give the think
  list the leaders and independents only.
- **Recording a budget frame.** The recording calls take one think call's
  batch; `ekt_thinker_think_budget` runs several inside the engine and has
  no recording call. To record, gather the tick's units yourself and call
  `ekt_thinker_think_cpu` as above.
- **Modes and the budget filler.** `ekt_thinker_modes` reports nothing
  after `ekt_thinker_think_budget`; a unit brain with modes needs plain
  calls (the round robin above).

## Performance

From [MEASUREMENTS.md](../../MEASUREMENTS.md) and [lockstep.md](../lockstep.md):

- GitHub macOS runner (5 cores), the 5-feature, 4-verb sample role at
  4096 rows: 113 ns per decision on 1 thread, 54 ns on 5 threads; a
  32-feature, 16-verb role: 508 ns and 109 ns.
- 2-core sandbox, `crowd_vs_script`: 16,384 NPCs in 3.44 ms on 1 thread,
  2.10 ms on 2 threads (sample role, every NPC every frame).
- The AI hash: about 1 ns per decision row (measured 1.0 ns on a loaded
  2-core cloud VM), 5 to 20 ns per life resident.
- The lockstep demo: 200 units, 4 peers, 10,000 ticks, 0 desyncs; CI diffs
  its per-tick hash logs across Linux and Windows.

This brain's shape (5 features, 5 verbs, 3 target features) is close to
the sample role's, but its own cost has not been measured; each call
reports `EktThinkReport.measured_cpu_ns`.
