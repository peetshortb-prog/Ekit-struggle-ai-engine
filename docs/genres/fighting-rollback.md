# Fighting games with rollback netcode

For a fighting game (or any small, fast game) with rollback netcode whose
CPU opponents, assist characters or training dummies decide inside the
simulation. Rollback means the simulation, AI included, is re-run for past
frames whenever a late input arrives, and every peer must land on the same
bits. Everything here is on `main`.

[when-not-to-use.md](../when-not-to-use.md) is honest about this genre: for
one or two fighters with no rollback, replay or test needs, a script is
simpler and, on one core, faster per decision. Fatelock earns its place here
through determinism (the AI can live inside a rollback simulation), replays
of a reported match, and `.checks` on the opponent's habits.

## The features that matter

1. **Re-deciding past frames exactly.** A decision is a pure function of
   the brain, the adapter and the call's inputs (rows, candidates, the verb
   clock, the decision the row starts from, the seed). The thinker keeps
   nothing between calls. Restore those inputs and the re-simulated frame
   decides the same bits; the lockstep demo's `--rollback` mode proves it
   (below).
2. **What to snapshot** ([lockstep.md](../lockstep.md#rollback-what-to-snapshot)):
   your game state, the verb clock you send (`last_verb_id`,
   `prev_verb_id`, `verb_age_pulses`), the live `EktDecision` array (a row
   that fails or has nothing legal keeps last frame's decision), and, if
   the brain uses goals or `remember`, the resident table with
   `ekt_life_copy(snapshot, live)` (restore with `ekt_life_copy(live,
   snapshot)`; no allocation). Not the thinker (scratch only) and not the
   brain or adapter (read-only).
3. **Per-frame cost, multiplied by the rollback depth.** Re-simulating 7
   frames runs 7 decision calls. Decide on a fixed schedule (every frame, or
   every N frames as reaction time) with a fixed set of rows; never a time
   budget, whose rows depend on the machine's speed.
4. **Variety that replays.** `variety = 2` picks among the two most likely
   moves, weighted by probability, from a hash of the row's `variety_seed`
   and the NPC id: no random generator, so the same seed gives the same move
   everywhere. Derive the seed from the match seed and the frame number.
5. **Range gates and rhythm.** `consider distance curve points 0:1 0.08:1
   0.12:0` makes a throw impossible outside throw range, whatever the other
   scores say. `cooldown 45` spaces fireballs; `cooldown 20` stops a sweep
   twice in a row. Styles are personalities (`rushdown`, `zoner`,
   `turtle`).
6. **Determinism across platforms.** The CPU path is bit-identical on
   Windows, macOS, Linux (x86_64 and ARM) and WebAssembly, tested in CI
   against one digest ([platform tiers](../determinism.md#platform-tiers));
   Android and iOS build in CI. Each decision call sets IEEE default float
   modes and restores the host's afterwards (x86_64 and AArch64), so an
   engine thread with flush-to-zero does not change a decision.

## Starter brain

`examples/genres/fighting-rollback.brain` (adapter
`examples/genres/fighting-rollback.adapter`):

```text
# Ekit Brain - starter CPU opponent for a rollback fighting game
# (docs/genres/fighting-rollback.md).
#
# One decision per AI fighter per decision pulse (every frame, or every N
# frames as reaction time). The game lists only the moves the character
# can start this frame (it is not in hitstun, the move is in its list);
# the brain picks among them. Range gates are 'consider' vetoes, so a throw
# is never tried from across the screen. 'variety = 2' with a seed derived
# from the match seed and the frame makes the CPU less predictable while
# every peer, and every re-simulated frame, picks the same move.
#
# Features (0..1):
#   distance         0 = touching, 1 = full screen
#   opp_attacking    the opponent is in an attack's startup or active frames
#   opp_airborne     the opponent is in the air
#   opp_recovering   the opponent is in recovery frames (punishable)
#   meter            super meter, 1 = full
#   own_hp, opp_hp   health
#   cornered         1 = own back to the wall

brain_version = 1
schema_version = 1
min_format = 13
confidence_threshold = 0.10
switch_cost = 0.3
variety = 2
safe_action = block
survive_action = block
features = distance, opp_attacking, opp_airborne, opp_recovering, meter, own_hp, opp_hp, cornered
range distance 0 1
range opp_attacking 0 1
range opp_airborne 0 1
range opp_recovering 0 1
range meter 0 1
range own_hp 0 1
range opp_hp 0 1
range cornered 0 1
styles = balanced, rushdown, zoner, turtle

action block
  bias 0.3
  feature opp_attacking 2.5
  feature own_hp -0.5

action jab
  bias 0.2
  feature opp_recovering 1.5
  consider distance curve points 0:1 0.2:1 0.3:0      # out of reach: never

action sweep
  feature opp_recovering 2.0
  feature opp_airborne -2.0
  consider distance curve points 0:1 0.25:1 0.35:0
  cooldown 20                                          # not twice in a row

action throw
  feature opp_attacking -2.0
  feature cornered -0.5
  bias 0.5
  consider distance curve points 0:1 0.08:1 0.12:0     # throw range only
  cooldown 30

action anti_air
  feature opp_airborne 4.0
  consider opp_airborne curve step at=0.5
  consider distance curve points 0:1 0.3:1 0.4:0

action fireball
  bias -0.5
  feature distance 2.0
  feature opp_airborne -1.5
  cooldown 45

action super_move
  feature opp_recovering 3.0
  feature opp_hp -1.0                                  # save it for the finish
  consider meter curve step at=0.99                    # full bar only
  consider distance curve points 0:1 0.3:1 0.4:0

action walk_in
  bias 0.2
  feature distance 1.0
  feature opp_attacking -1.0

action backdash
  bias -0.5
  feature opp_attacking 1.0
  feature cornered -2.0                                # nowhere to go
  feature own_hp -1.0
  cooldown 15

style rushdown
  walk_in bias 0.8
  throw bias 1.0
  fireball bias -1.0

style zoner
  fireball bias 1.0
  backdash bias 0.6
  walk_in bias -0.8

style turtle
  block bias 0.8
  jab bias -0.2
```

The game lists only the moves the character can start this frame (not in
hitstun or blockstun, the move is in its list), so the brain never has to
know frame data. `gallery/boss/` shows phases as styles with
`interrupt_style`, if your CPU opponent changes behaviour at low health.

## The loop, per frame

```c
/* At match start */
ekt_brain_load_file("fighting-rollback.brain", &brain);
ekt_adapter_load_file("fighting-rollback.adapter", brain, &adapter);
ekt_thinker_create(brain, 2, 0, 1, &thinker);     /* one or two AI fighters, no threads */
ekt_replay_create(brain, adapter, 8u << 20, 2, &log);

/* simulate_frame(f): called for new frames and again for re-simulated ones */
void simulate_frame(uint32_t f) {
    apply_inputs(f);                              /* confirmed or predicted */
    if (f % AI_EVERY == 0) {                      /* fixed reaction schedule */
        for (k = 0; k < ai_count; k++) {
            Fighter *x = ai[k];
            fill_raw_row(&raw[k * STRIDE], x);    /* fixed-point state: distance, frames, meter */
            c = &cands[k];  memset(c, 0, sizeof *c);
            c->npc_id = x->id;
            c->legal_count = startable_moves(x, f, c->legal_verbs);
            c->style_id = x->personality;
            c->variety_seed = hash32(match_seed, f) | 1;   /* never 0, never a clock */
            c->last_verb_id = x->decision.action_id;
            c->verb_age_pulses = x->verb_age;  c->prev_verb_id = x->prev_verb;
            before[k] = x->decision;
        }
        ekt_thinker_think_cpu(thinker, brain, f, adapter, view(raw, ai_count * STRIDE),
                              STRIDE, cands, ai_count, fresh, NULL, 0, &report);
        for (k = 0; k < ai_count; k++) commit_decision(ai[k], fresh[k]);  /* + verb clock */
        keep_for_recording(f, raw, cands, before, fresh, &report);
    }
    step_physics(f);
}

/* Every rendered frame */
snapshot_save(&ring[now % RING]);                 /* game state + decisions + verb clocks */
                                                  /* + ekt_life_copy(ring_life[now % RING], life) if used */
if (late_input_changed(&rollback_to)) {
    snapshot_load(&ring[rollback_to % RING]);     /* + ekt_life_copy(life, ring_life[...]) */
    for (f = rollback_to; f < now; f++) simulate_frame(f);
}
simulate_frame(now++);
record_confirmed_frames(log);                     /* ekt_replay_record once a frame is final */
```

Record a frame's decision call once every input of that frame is confirmed
(the last `simulate_frame` of it is the true one); then both peers'
recordings line up call for call by `state_version` = frame.

## Checks to write

```text
# A jump-in close by is anti-aired.
check anti_airs_jump_ins
  within 2 pulses after opp_airborne >= 1 and distance < 0.3 expect anti_air

# No throws from outside throw range.
check no_throws_from_range
  where distance > 0.15
  expect throw == 0%

# A punishable opponent in reach gets punished.
check punishes_recovery
  within 2 pulses after opp_recovering >= 1 and distance < 0.2 expect jab or sweep or super_move

# Not a fireball machine.
check fireballs_are_spaced
  at most 2 times in 60 pulses: fireball

# Variety is there: it does not always jab first.
check not_only_jabs
  where opp_recovering >= 1
  where distance < 0.2
  expect jab <= 80%
```

A pulse in these rules is one recorded decision call, so with `AI_EVERY =
2` "within 2 pulses" is 4 frames.

## Record and replay a bug

- "The CPU never anti-airs" from a tester is a recording: write the ring
  (`ekt_replay_write`) after the round, open it with `ekit-view`, filter
  to `opp_airborne >= 1` and read why each row chose what it did.
- A desync between two players' machines:
  `ekit-check --first-divergence p1.ekreplay p2.ekreplay` stops at the
  first call that differs and says **different inputs** (the game state
  diverged before this call: look at your simulation), **different brain**
  (another file or decision math) or **determinism bug**.
- Before shipping on a new platform, run the desync-check kit there
  ([desync-check.md](../desync-check.md)): the golden battles re-decided
  through the C API, with and without flush-to-zero, PASS or FAIL.
- Training an opponent from a player's habits stays offline: the
  Workbench's `ekit-check --tune --imitate` fits a brain to recorded
  choices and writes a reviewable diff; nothing learns during a match.

## Pitfalls

- **Forgetting the decision array in the snapshot.** A row that fails or
  has nothing legal keeps its previous decision; after a rollback that
  previous decision must be the one of the restored frame.
- **Seeds from time.** A `variety_seed` from a clock or a frame-rate
  dependent counter re-decides differently on re-simulation. Seed 0 means
  "always the best move".
- **Floats on the game side.** Distances and ratios must come from the
  simulation's fixed-point state; a feature from render interpolation
  differs between peers and between a frame and its re-simulation.
- **A time budget.** Never in a rollback game: the rows it reaches depend
  on how fast this machine ran this frame.
- **The GPU path.** Not bit-identical; not for anything inside the
  simulation.
- **Hot-swapping a brain mid-match.** Re-simulation must use the brain that
  was live at that frame. Swap only between matches, or at a frame both
  peers agreed on and older than any rollback.

## Performance

From [lockstep.md](../lockstep.md) and [MEASUREMENTS.md](../../MEASUREMENTS.md):

- The lockstep demo's `--rollback` mode (no input delay, remote inputs 0
  to 6 ticks late, predicted until they arrive): about 7,000 rollbacks and
  22,000 re-simulated ticks over 4 peers, every final decision of every tick
  bit-identical to the plain run (200 units, life table snapshotted with
  `ekt_life_copy`).
- The 5-feature, 4-verb sample role costs about 111 ns per decision on one
  thread at 64 rows (GitHub macOS runner). This brain is larger (8
  features, 9 verbs) and its own cost is not measured; multiply your
  measured `EktThinkReport.measured_cpu_ns` by the deepest rollback you
  allow to get the worst frame.
- The AI hash, if you compare AI state between peers each frame: about
  1 ns per decision row.
