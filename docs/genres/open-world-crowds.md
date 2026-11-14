# Open-world crowds

For a single-player open world full of ambient people: thousands of
townsfolk who wander, run errands, chat, shelter from rain, stop to watch a
fight and flee from danger, with the ones near the camera thinking often and
the far ones rarely. Everything here is on `main`.

Fatelock decides; the game streams NPCs in and out, paths, animates and owns the
level of detail. A crowd of followers (a family, a tour group) costs one
leader's decision.

## The features that matter

1. **Budgeted, prioritised thinking (level of detail)** ([integration §5](../integration.md#5-budgets-and-crowds)).
   `ekt_crowd_create_prioritized` replaces the round robin: the game sets
   each NPC's priority (in the camera, in combat, quest-relevant; its own
   units) and each frame `ekt_thinker_think_budget` decides the rows with
   the highest `priority + starvation_boost * frames_since_think` that fit
   in `budget_ns`. The age term means a far NPC is reached within about
   `(highest priority - its own) / boost` frames: nobody starves. NPCs not
   reached keep their last decision.
2. **Budget shares between roles.** `ekt_shares_load_text("combat
   3\nambient 1", ...)`: several brains split one frame budget by weight;
   time an early brain did not use flows to the later ones, and an overrun
   shrinks their slices instead of the frame.
3. **Variety seeds** ([designer guide §4](../designer-guide.md#variety)).
   `variety = 3` picks among the three most likely legal verbs, weighted by
   probability, so a street does not move as one. It needs a non-zero
   `variety_seed` per row; the draw is a hash of that seed and the NPC id,
   so a recording re-decides the same verbs.
4. **Per-NPC parameters and styles.** `feature spectacle 2.5 times
   curiosity`: the archetype table's `curiosity` (0..2) makes a gawker or a
   passer-by from one file. The director sets the style per district
   (`calm`, `tense`).
5. **Director pacing is the game's.** Fatelock has no director. Yours reads the
   world (a fight nearby, a chase, a festival) and writes into the rows:
   the district's style, a `spectacle` or `danger` feature, a narrower legal
   list (no `chat` during a riot), or the interrupt flag for an NPC that
   must react now (the supervisor then forces `survive_action`).
6. **Squad followers.** `ekt_squads_set_leader(squads, follower, leader)`:
   a follower copies its leader's verb, target, waypoint and score in
   `ekt_squads_apply` and takes no row of thinking, so the visible crowd
   can be larger than the think list.

## Starter brain

`examples/genres/open-world-crowds.brain` (adapter
`examples/genres/open-world-crowds.adapter`):

```text
# Ekit Brain - starter ambient townsperson for an open world
# (docs/genres/open-world-crowds.md).
#
# Thousands of these share one budgeted crowd: the near ones decide often,
# the far ones rarely, nobody starves. 'variety = 3' with a per-NPC seed
# keeps a crowd from moving as one; 'curiosity' and 'nerve' are per-NPC
# parameters (0..2, 1 = the file's plain weight) so one file plays a
# gawker and a coward. The game's director sets the style per district
# (calm by default, tense while a fight or a chase is near).
#
# Decided on the plain path, so it works with ekt_thinker_think_budget
# and squad followers.
#
# Features (0..1):
#   evening        0 by day, 1 after dark
#   rain           how hard it rains
#   spectacle      something worth watching nearby (a fight, a performer)
#   danger         a threat nearby
#   crowd          how crowded the spot is
#   errand         1 while the NPC has an errand (shop, deliver)
#   curiosity, nerve   per-NPC parameters, 0..2

brain_version = 1
schema_version = 1
min_format = 13
waypoint_slots = 8
confidence_threshold = 0.10
switch_cost = 0.5
variety = 3
safe_action = wander
survive_action = flee
features = evening, rain, spectacle, danger, crowd, errand, curiosity, nerve
range evening 0 1
range rain 0 1
range spectacle 0 1
range danger 0 1
range crowd 0 1
range errand 0 1
range curiosity 0 2
range nerve 0 2
styles = calm, tense

action wander
  bias 0.5
  feature crowd -0.5
  feature rain -1.0

action do_errand
  feature errand 2.5
  feature danger -1.0
  min_commit 5                                  # an errand is not dropped for nothing

action chat
  bias -0.2
  feature crowd 0.8
  feature evening 0.5
  feature rain -0.8
  cooldown 10

action shelter
  feature rain 3.0 curve logistic mid=0.5 k=10
  keep_bonus 0.5

action watch
  bias -0.8
  feature spectacle 2.5 times curiosity         # a gawker stops and stares
  feature danger -1.0 times nerve

action go_home
  bias -1.0
  feature evening 2.0 curve points 0:0 0.6:0.3 1:1
  keep_bonus 0.5

action flee
  bias -1.0
  feature danger 4.0 curve logistic mid=0.6 k=10
  feature nerve -1.0                            # a steady one keeps their head
  switch_cost 0.1

style tense
  watch bias -1.5
  flee bias 0.0
  go_home bias -0.5
  chat bias -0.8
```

`gallery/wildlife/` is the same idea for animals (`variety = 2`, `times
skittish`), and `gallery/town_guard/` a guard for the same streets.

## The loop, per frame

```c
/* At load */
ekt_brain_load_file("open-world-crowds.brain", &brain);
ekt_adapter_load_file("open-world-crowds.adapter", brain, &adapter);
ekt_brain_style_id(brain, "tense", &TENSE);
ekt_thinker_create(brain, 512, 0, EKT_THREADS_PER_CORE, &thinker);   /* batches of 512+ are split */
/* Rows 0..THINKERS-1: leaders and independents; followers after them. */
ekt_crowd_create_prioritized(THINKERS, MAX_ROWS_PER_FRAME, STRIDE, &crowd);
ekt_crowd_set_starvation_boost(crowd, 1.0f);
ekt_squads_create(POPULATION, &squads);
ekt_shares_load_text("combat 3\nambient 1", 18, &shares);
ekt_shares_id(shares, "ambient", &AMBIENT);

/* When an NPC streams in */
init_row(&raw[slot * STRIDE], &cands[slot], npc);  /* npc_id, legal verbs, waypoints, ... */
if (npc->group_leader) ekt_squads_set_leader(squads, slot, npc->group_leader_slot);

/* Every frame */
director_update(districts);                       /* style and danger per district */
for (i = 0; i < THINKERS; i++) {                  /* cheap updates; far rows may be stale */
    priority[i] = in_camera(i) ? 100.0f : near_player(i) ? 20.0f : 0.0f;
    if (dirty(i)) refresh_row(&raw[i * STRIDE], &cands[i]);
    cands[i].style_id = districts[district_of(i)].tense ? TENSE : 0;
    cands[i].variety_seed = hash32(world_seed, cands[i].npc_id, frame) | 1;
    cands[i].last_verb_id = live[i].action_id;
}
ekt_crowd_set_priorities(crowd, view(priority, THINKERS));
ekt_shares_begin(shares, AI_FRAME_NS);
/* ... the combat brain's slice and call first ... */
ekt_shares_slice(shares, AMBIENT, &slice);
if (slice > 0) {
    ekt_thinker_think_budget(thinker, brain, crowd, slice, frame, adapter,
                             view(raw, THINKERS * STRIDE), STRIDE, cands, fresh,
                             NULL, 0, &br);
    ekt_shares_spent(shares, AMBIENT, br.spent_ns, NULL);
    ekt_crowd_decided_rows(crowd, &rows, &count);
    ekt_budget_apply_rows(&br, frame, rows, count, fresh, live, THINKERS);
}
ekt_squads_apply(squads, cands, live, NULL);       /* all POPULATION rows: followers copy */
```

The crowd walks only the leaders and independents (a follower takes no
row of thinking), so keep them in the first `THINKERS` rows of the arrays
and the followers after them; `ekt_squads_apply` then runs over the whole
`POPULATION`. When an NPC joins or leaves a group, move its row and call
`ekt_squads_set_leader` / `ekt_squads_clear`.

## Checks to write

```text
# Danger empties the street.
check crowds_flee_danger
  where style = calm
  within 3 pulses after danger > 0.8 expect flee

# Errands are finished.
check errands_are_carried_through
  stays do_errand for at least 5 pulses once entered

# Nobody stares forever.
check nobody_stares_forever
  never watch for more than 40 pulses

# A tense district does not stop to watch.
check tense_districts_do_not_gawk
  where style = tense
  expect watch <= 5%
```

## Record and replay a bug

- **A time budget is not repeatable**: which NPCs a frame reaches depends
  on the machine's speed. Each decision is still deterministic, and a
  recording stores the inputs, so a recorded call re-decides exactly. But
  the budget filler has no recording call (it runs several calls inside the
  engine). To record a crowd, pick the frame's rows yourself (by priority,
  in game code), gather them into one batch and decide it with
  `ekt_thinker_think_cpu` + `ekt_replay_record`. The Unity plugin's
  `EkitThinkerHost` does this: it decides its queue in one `Think` call of
  at most `RowsPerFrame` agents, and records as usual.
- For a reproducible crowd (a cinematic, a test), `ekt_crowd_set_fixed_rows`
  decides exactly `n` rows per frame, ignoring time; in priority mode the
  same priorities and ages pick the same rows (ties to the lower index).
- With a recording, Unity's `EkitCrashReplay.Install()` keeps the last 10
  seconds; `ekit-view` filters by verb, style and NPC, and the NPC timeline
  shows "the man who stared at the fight for a minute".

## Pitfalls

- **Stale far rows are a choice, not a bug.** The filler reads the rows it
  picks as they are. Refresh a far NPC's row before it is likely to be
  picked (its age grows each frame), or accept a decision on old data.
- **`ekt_budget_apply` refuses a priority frame.** Use
  `ekt_budget_apply_rows` with `ekt_crowd_decided_rows`; the contiguous
  apply returns `EKT_STATUS_SHAPE_MISMATCH` (`first_row` is `UINT32_MAX`).
- **Seed 0 turns variety off for that row** (the best verb wins). A seed
  that never changes makes an NPC's pick depend only on its scores.
- **Modes, goals and memory do not go through the budget filler.**
  `ekt_thinker_think_budget` is the plain path: `ekt_thinker_modes` reports
  nothing after it, and goals and `remember` need `ekt_thinker_think_life`.
  The starter brain uses neither.
- **Followers copy only verbs they may do.** A follower whose legal list
  lacks its leader's verb keeps its last decision.
- **The GPU thinker is experimental.** It decides verbs, targets and
  waypoints with the CPU's own code on GPU logits, so it is the same as the
  CPU except where the two best verbs are within GPU float noise. Consider
  it only above the cutoff `ekt_engine_measure_cutoff` measures on the
  player's machine.

## Performance

From [MEASUREMENTS.md](../../MEASUREMENTS.md) and the crowd test:

- GitHub macOS runner (5 cores), sample role (5 features, 4 verbs) at 4096
  rows: 113 ns per decision on 1 thread, 54 ns on 5 threads.
- 2-core sandbox, `crowd_vs_script`, every NPC every frame: 4,096 NPCs in
  0.78 ms on 1 thread (0.48 ms on 2); 16,384 in 3.44 ms (2.10 ms).
- Measured GPU cutoff on that macOS runner's GPU: a 32-feature, 16-verb
  brain pays off from about 4,096 rows per frame; the 5x4 sample role never
  did within 8,192. On software adapters it never does.
- `crates/ekit-core/tests/crowd.rs`: 100 NPCs, 10 decided per frame, 10 in
  the camera at priority 100: the camera owns 191 of 200 frames and the
  longest wait is 110 frames.

This brain (8 features, 7 verbs) has not been measured on its own; the
budget filler adapts its row cap to the measured time of each frame, and
`ekt_crowd_state` reports the cap, ns per row and overruns.
