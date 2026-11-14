# Colony and life sims

For a game of many people living a day: colonists, villagers, townsfolk,
residents of a sim. They work, eat, sleep, talk, sulk and run from danger,
each a little differently. The starter brain works on `main`; needs and
schedules inside the brain are **coming in PR #86**
(`schedules-needs-hierarchy`), and replays of the life path (goals, plans,
memory) are **coming in PR #82** (`replay-life`).

## The features that matter

1. **Needs.** On `main` the game owns each need (hunger, fatigue, boredom:
   0 satisfied, 1 desperate), steps it, and sends it as a feature; a
   logistic curve turns it into urgency (`feature hunger 4.0 curve logistic
   mid=0.6 k=10`: barely matters, then suddenly does). **Coming in PR
   #86**: `need hunger decay 0.02 satisfied_by eat 0.25` in the brain. The
   need lives in a game-owned `EktRoutineRow` and the engine steps it each
   decided pulse.
2. **Schedules.** On `main` the hour is a feature (`night`) and a goal's
   `feature night -2.0` makes the work day unattractive after dark.
   **Coming in PR #86**: `schedule hour period 24 offset shift_offset` with
   `block 9..17 work legal work, ...` lines: half-open hour blocks that
   narrow the legal verbs and add biases, a per-colonist offset (the night
   shift lives the same day 12 hours later), and `for <style>` blocks.
3. **Personalities as per-NPC parameters** ([designer guide §2](../designer-guide.md#per-npc-parameters-times)).
   `feature work_waiting 2.0 times industry`: the colonist's `industry`
   (0..2 from its character sheet, 1 = the file's weight) scales the term.
   One brain file plays the hard worker and the idler; the adapter's
   `default=1` covers a colonist without a sheet.
4. **Styles for archetypes** ([§6](../designer-guide.md#6-playstyles)).
   `styles = day_person, night_owl`: a style block lists only what it
   changes (a style line sets the value, it does not add to it).
5. **Goals, plans and memory** ([§7, §8](../designer-guide.md#7-goals-and-plans)).
   A goal is a long-lived bias with a fixed plan (`plan work work eat
   work`); an interrupt (a raid) switches to `interrupt_goal` and the old
   goal resumes with its progress afterwards. Events the game pushes
   (`was_insulted`, `shared_meal`) colour the next pulses through
   `remember ... fade`. These are read on the life path only.
6. **Crowds.** Hundreds of colonists do not need a decision every frame.
   Decide a fixed number per tick in a fixed order; the rest keep their
   last decision.

## Starter brain (main)

`examples/genres/colony-life-sim.brain` (adapter
`examples/genres/colony-life-sim.adapter`):

```text
# Ekit Brain - starter colonist for a colony or life sim
# (docs/genres/colony-life-sim.md).
#
# Works on main today: the game keeps each colonist's needs and sends them
# as features (0 = satisfied, 1 = desperate); the hour is a feature too.
# Personality is per-colonist parameters (industry, sociability: 0..2,
# 1 = the file's plain weight) multiplied in with 'times', and the
# day_person / night_owl style. Goals with plans give the day a shape;
# events the game pushes (was_insulted, shared_meal) colour the mood.
# Goals and remember lines are read on the life path only
# (ekt_thinker_think_life with a resident table).
#
# PR #86 moves needs and schedules into the brain:
# examples/genres/pending/colony-life-sim-routine.brain.
#
# Features:
#   hunger, fatigue, boredom   needs, 0..1
#   night                      1 between 22:00 and 6:00, 0 by day, ramped at dusk and dawn
#   work_waiting               jobs on the colony's board within reach, 0..1
#   friends_near               friends within talking range, 0..1
#   danger                     raiders or fire nearby, 0..1
#   industry, sociability      per-colonist parameters, 0..2

brain_version = 1
schema_version = 1
min_format = 13
waypoint_slots = 4
confidence_threshold = 0.15
switch_cost = 0.4
safe_action = idle
survive_action = flee
goal_weight = 1.0
plan_bonus = 0.8
plan_len = 4
interrupt_goal = stay_safe
features = hunger, fatigue, boredom, night, work_waiting, friends_near, danger, industry, sociability
range hunger 0 1
range fatigue 0 1
range boredom 0 1
range night 0 1
range work_waiting 0 1
range friends_near 0 1
range danger 0 1
range industry 0 2
range sociability 0 2
styles = day_person, night_owl
events = was_insulted, shared_meal

action work
  bias 0.3
  feature work_waiting 2.0 times industry      # a hard worker goes for the board
  feature night -1.5
  feature fatigue -1.0
  min_commit 4                                 # a job is worked for a while

action eat
  bias -0.5
  feature hunger 4.0 curve logistic mid=0.6 k=10
  cooldown 6

action sleep
  bias -1.0
  feature fatigue 3.0 curve logistic mid=0.7 k=10
  feature night 1.5
  keep_bonus 1.0                               # do not wake for nothing

action socialize
  bias -0.4
  feature friends_near 1.5 times sociability
  feature boredom 1.5
  feature night -0.5
  remember was_insulted -1.0 fade              # sulks for a while
  remember shared_meal 0.5 fade
  cooldown 3

action relax
  bias -0.2
  feature boredom 2.0
  remember was_insulted 0.8 fade

action idle
  bias 0.6
  feature work_waiting -1.0

action flee
  bias -1.0
  feature danger 6.0 curve logistic mid=0.5 k=10
  switch_cost 0.1

style night_owl
  sleep feature night -1.0
  work feature night 1.0
  socialize feature night 0.8

goal work_day
  bias 0.3
  feature night -2.0
  feature work_waiting 1.0
  advance work 1.0
  advance eat 0.3
  plan work work eat work
  complete_at 4.0
  deadline 40

goal evening
  bias -0.2
  feature boredom 1.5
  feature friends_near 0.5
  advance socialize 1.0
  advance relax 0.5
  plan eat socialize relax
  complete_at 2.0
  deadline 20

goal rest
  feature fatigue 2.0
  feature night 1.0
  advance sleep 1.0
  plan sleep sleep
  complete_at 3.0
  deadline 60

goal stay_safe
  advance flee 2.0
  complete_at 1000000
```

`gallery/villager/` is a tested shopkeeper with a work-day plan, and
`examples/roles/guard_params.brain` the smallest example of `times`.

## With PR #86: needs and a schedule in the brain

**Coming in PR #86.** `examples/genres/pending/colony-life-sim-routine.brain`
loads and lints on the `schedules-needs-hierarchy` branch (the only lint
note is `routine-only`: needs are read by `ekt_thinker_think_routine`
alone). It does not load on `main`. On that branch needs are not yet read
on the life path, so this version trades goals and `remember` for needs and
the schedule.

```text
# Ekit Brain - the colonist of examples/genres/colony-life-sim.brain with
# needs and a schedule in the brain. NEEDS PR #86
# (schedules-needs-hierarchy, brain format 16); it does not load on main
# yet, so tests/genres.rs skips the pending/ folder.
#
# Needs live in the game's EktRoutineRow (needs[0..8], 0 = satisfied,
# 1 = desperate); the engine steps them every decided pulse
# (v' = min(1, max(0, v + decay - satisfied_by[chosen]))) in
# ekt_thinker_think_routine, and the game saves them with the colonist.
# The schedule reads the hour and a per-colonist offset (a night-shift
# colonist sends shift_offset = 12) and works on every think call.
#
# Features:
#   hour            0..24
#   shift_offset    hours this colonist's day is shifted by, 0..24
#   work_waiting    jobs within reach, 0..1
#   friends_near    0..1
#   danger          0..1
#   industry, sociability   per-colonist parameters, 0..2

brain_version = 1
schema_version = 1
min_format = 17
waypoint_slots = 4
confidence_threshold = 0.0
switch_cost = 0.3
safe_action = idle
survive_action = flee
features = hour, shift_offset, work_waiting, friends_near, danger, industry, sociability
range hour 0 24
range shift_offset 0 24
range work_waiting 0 1
range friends_near 0 1
range danger 0 1
range industry 0 2
range sociability 0 2
styles = day_person, night_owl

need hunger decay 0.02 satisfied_by eat 0.25
need fatigue decay 0.01 satisfied_by sleep 0.06 relax 0.02
need boredom decay 0.015 satisfied_by socialize 0.1 relax 0.05

action work
  bias 1.0
  feature work_waiting 1.5 times industry
  need fatigue -1.5

action eat
  bias -0.5
  need hunger 5.0 curve logistic mid=0.4 k=10

action sleep
  bias -0.5
  need fatigue 4.0 curve logistic mid=0.5 k=10

action socialize
  bias -0.4
  feature friends_near 1.0 times sociability
  need boredom 3.0

action relax
  bias -0.2
  need boredom 1.0
  need fatigue 1.0

action idle
  bias -0.8

action flee
  bias -2.0
  feature danger 6.0

style night_owl
  sleep bias -1.0
  socialize bias 0.2

schedule hour period 24 offset shift_offset
block 13..14 siesta legal relax, sleep, flee; for night_owl
block 6..9 morning bias eat 1.5; bias socialize 0.5
block 9..17 work legal work, relax, socialize, eat, flee
block 17..22 evening bias socialize 1.0; bias eat 0.5; bias relax 0.5
block 22..6 night legal sleep, relax, idle, flee; bias sleep 1.0
```

## The loop, per tick

On `main`, life path, a fixed number of colonists per tick:

```c
/* At load */
ekt_brain_load_file("colony-life-sim.brain", &brain);
ekt_adapter_load_file("colony-life-sim.adapter", brain, &adapter);
ekt_brain_event_id(brain, "was_insulted", &EV_INSULTED);
ekt_brain_event_id(brain, "shared_meal", &EV_MEAL);
ekt_brain_style_id(brain, "night_owl", &NIGHT_OWL);
ekt_thinker_create(brain, BATCH, 0, 1, &thinker);
ekt_life_create(MAX_COLONISTS, &life);            /* sized once, never grows */

/* Whenever the game sees it happen */
ekt_life_push_event(life, colonist->resident, EV_INSULTED);   /* the last 8 are kept */

/* Every tick */
first = (tick * BATCH) % colonist_count;
for (k = 0; k < BATCH; k++) {
    Colonist *p = &colonists[(first + k) % colonist_count];
    step_needs(p);                                /* yours on main: hunger += ..., ... */
    residents[k] = p->resident;                   /* its row in the life table */
    fill_raw_row(&raw[k * STRIDE], p);            /* hunger, fatigue, boredom, night, ...,
                                                     trait_industry, trait_sociability */
    c = &cands[k];  memset(c, 0, sizeof *c);
    c->npc_id = p->id;
    c->legal_count = legal_here(p, c->legal_verbs);   /* no bed nearby: no sleep */
    c->style_id = p->night_owl ? NIGHT_OWL : 0;
    fill_waypoints(p, c);                         /* workbench, table, bed, friend */
    c->last_verb_id = p->decision.action_id;
    c->verb_age_pulses = p->verb_age;  c->prev_verb_id = p->prev_verb;
    c->interrupt = raid_nearby(p);                /* stay_safe takes over, then resumes */
    out[k] = p->decision;
}
ekt_thinker_think_life(thinker, brain, life, residents, tick, tick, adapter,
                       view(raw, BATCH * STRIDE), STRIDE, cands, BATCH, out, NULL, 0, &report);
for (k = 0; k < BATCH; k++) apply(&colonists[(first + k) % colonist_count], &out[k]);
```

`ekt_thinker_think_life` always runs on the calling thread and does not go
through the budgeted crowd, so pick the batch yourself as above.
`ekt_life_info` reads a colonist's goal, plan, step and memory for a debug
panel; `ekt_life_clear` resets a resident when a colonist dies and the slot
is reused.

**Coming in PR #86**: keep one `EktRoutineRow` per colonist (start it with
`ekt_routine_row_default`; save it with the colonist: its `needs` come back
stepped), and call

```c
ekt_thinker_think_routine(thinker, brain, routine_rows, board, tick, tick, adapter,
                          view(raw, BATCH * STRIDE), STRIDE, cands, BATCH, out, NULL, 0, &report);
```

`block_id` in each routine row says which schedule block applied. The same
pull request adds orders (`issue`, `when order = ...`) for a chain of
command; a colony foreman could post `fall_back` to a work group. The order
board (`ekt_order_board_create`) is game-owned and saved with the game.

## Checks to write

```text
# Nobody starves at work.
check nobody_works_while_starving
  never work and hunger > 0.9 for more than 3 pulses

# Every colonist eats now and then.
check everyone_eats
  every npc gets eat within 300 pulses

# Danger is answered at once.
check colonists_flee_danger
  within 2 pulses after danger > 0.8 expect flee

# Day people sleep at night.
check day_people_sleep_at_night
  where style = day_person
  where night >= 1
  where danger < 0.2
  expect sleep >= 50%

# A job is worked for a while, not dropped every pulse.
check jobs_are_worked
  stays work for at least 4 pulses once entered
```

`every npc gets eat within 300 pulses` is the starvation guard: it fails on
the colonist who never eats, not on the average. Pulses here are records,
so with a fixed batch per tick each colonist's timeline has one row every
`colonist_count / BATCH` ticks.

## Record and replay a bug

- **On `main`, a life call cannot be recorded** so that it re-decides: the
  replay does not carry the resident table (the Unity, Unreal and Godot
  plugins refuse recording while life is on). If you need recordings
  today, decide the colonists on the plain path (move the goals' intent
  into features and styles) and record with `ekt_replay_record`.
- **Coming in PR #82**: copy the batch's residents with
  `ekt_life_save_rows` right before `ekt_thinker_think_life`, record the
  call with `ekt_replay_record_life`, and push events with
  `ekt_life_push_event_recorded`. `ekt_replay_check_file` then re-decides
  every life call and checks every resident's goal, plan, progress and
  memory after it, bit for bit; `ekt_replay_write_last(log, keep_calls,
  path)` writes only the last seconds for a crash dump.
- **Coming in PR #86**: `ekt_replay_record_routine` records the order board
  and every routine row before and after, so needs and orders re-decide too.

## Pitfalls

- **A style line replaces, it does not add.** `style night_owl` /
  `sleep feature night -1.0` makes the weight -1.0, not 1.5 - 1.0. Lint's
  `idle-style` flags a style line that sets the default's own value.
- **Goals and `remember` are silent on the plain path.** Lint says
  `life-only`; log it at load so a programmer who calls
  `ekt_thinker_think_cpu` sees why goals do nothing.
- **Twin verbs split their probability.** Two actions with identical lines
  (an `idle` and a `wait` with the same bias) share one verb's chance and
  can both drop under `confidence_threshold`; lint's `twin-actions` catches
  it.
- **Parameters must not be NaN.** A missing `times` parameter fails that
  row (it keeps its last decision). Give the adapter's `map` a `default=`.
- **Events are the game's.** The engine keeps the last 8 events a resident
  was pushed; it does not invent biography. Push them where the game
  decides they happened, in a fixed order.
- **Schedules on PR #86 are half-open.** `block 9..17` holds 9:00 but not
  17:00, and the first matching block in file order wins; lint reports
  `schedule-overlap` and `schedule-gap`.

## Performance

No measurement of a colony brain exists yet. The life path runs on the
calling thread, allocates nothing per call, and the resident table is sized
once (`crates/ekit-core/tests/life.rs`). For the plain-path cost of the
measured shapes see [MEASUREMENTS.md](../../MEASUREMENTS.md); each call
reports its own `EktThinkReport.measured_cpu_ns`. With PR #82, recording
a life call costs 276 bytes more per row than a plain record (each touched
resident's state before and after).
