# Stealth and immersive-sim guards

For a game whose guards patrol, notice, investigate, search and raise the
alarm: a stealth game, an immersive sim, the stealth layer of an action
game. Everything here is on `main`.

Fatelock does not see or path. The game raycasts, lights and moves; Fatelock's
perception helpers turn those facts into the same suspicion and memory
numbers on every machine, and the brain picks the guard's next verb, the
target and the search spot. The behaviour tree or animation layer still
owns *how* a verb is performed ([when-not-to-use.md](../when-not-to-use.md)).

## The features that matter

1. **Modes for alert levels** ([designer guide §9](../designer-guide.md#9-modes-alert-levels-and-other-states)).
   `unaware -> suspicious -> searching -> alert -> giving_up` is a state
   machine, not one utility function. A mode narrows the legal verbs, can
   switch the style and adds biases; transitions fire on feature
   thresholds, the interrupt flag and `after N pulses`. The game only keeps
   two words per guard (`mode_id`, `mode_age_pulses`) and sends back what
   `ekt_thinker_modes` returned.
2. **Hysteresis and `min_stay`.** Different thresholds up and down
   (suspicious at 0.3, calm only below 0.1 and only after 4 pulses) stop a
   guard on the edge from flickering. `min_stay 6` on `alert` means "once
   alert, stay alert"; an `interrupt` transition always gets through.
3. **Perception and memory helpers** ([perception.md](../perception.md)).
   `ekt_memory_perceive` turns position, facing, the game's raycast, light,
   cover, noises and damage into `suspicion`, `seen`, `seen_player`,
   `last_seen_age`, `heard_noise` and `searched_nearby`, and per target
   `threat` and `familiarity`. Exact IEEE operations only, so lockstep and
   replays hold. The suspicion meter's decay is itself hysteresis.
4. **Search spots as waypoints.** `ekt_memory_fill_search` puts the game's
   candidate spots near the last-known position that are not yet searched
   into the guard's waypoint slots, nearest first, ties to the lower id.
   The `search` verb then picks one; `searched_nearby` tells the brain when
   the area is done.
5. **Vetoes and commitment.** `consider alarm_raised curve points 0:1 0.5:0`
   means no second alarm once one rings. `min_commit` keeps an
   investigation or a sweep going long enough to read as intent.

## Starter brain

`examples/genres/stealth.brain` (adapter `examples/genres/stealth.adapter`):

```text
# Ekit Brain - starter guard for a stealth game (docs/genres/stealth.md).
#
# Alert levels are modes; the senses come from the engine's perception and
# memory helpers (docs/perception.md), so the game never computes suspicion
# itself. Each pulse, per awake guard: ekt_memory_perceive with the guard's
# eye position, facing, the player's position and the game's own raycast,
# light and cover numbers, then ekt_memory_write_features into the row and
# ekt_memory_fill_search into the waypoint slots. The game sends hp_ratio
# and alarm_raised (1 once any guard has raised the base alarm) itself.
#
# Decided on the plain path (ekt_thinker_think_cpu); the game keeps each
# guard's mode_id / mode_age_pulses and sends back what ekt_thinker_modes
# returned.

brain_version = 1
schema_version = 1
min_format = 15
waypoint_slots = 4
confidence_threshold = 0.20
switch_cost = 0.3
safe_action = look_around
survive_action = take_cover
features = suspicion, seen, seen_player, last_seen_age, heard_noise, searched_nearby, hp_ratio, alarm_raised
range suspicion 0 1
range seen 0 1
range seen_player 0 1
range last_seen_age 0 600
range heard_noise 0 1
range searched_nearby 0 1
range hp_ratio 0 1
range alarm_raised 0 1
target_features = distance, threat
target_range distance 0 50
target_range threat 0 1
styles = calm, wary, hostile
modes = unaware, suspicious, searching, alert, giving_up

action patrol
  bias 1.0
  feature suspicion -2.0

action look_around
  bias 0.5
  feature heard_noise 1.0

action investigate
  feature suspicion 2.0
  feature heard_noise 1.0
  min_commit 2                                  # walk over and actually look

action search
  bias 0.8
  feature searched_nearby -1.5                  # fresh ground first (waypoints from ekt_memory_fill_search)
  min_commit 3                                  # a sweep of one spot is finished

action raise_alarm
  bias 0.5
  feature seen_player 1.5
  consider alarm_raised curve points 0:1 0.5:0  # the alarm is already ringing: never

action chase
  feature seen 2.0
  feature hp_ratio 1.0
  target distance -0.05
  target threat 1.0

action shoot
  feature seen 3.0 curve step at=0.6           # only at a clear sighting
  feature hp_ratio 0.5
  target distance -0.1
  target threat 1.5

action take_cover
  bias 0.5
  feature hp_ratio -2.0

action return_post
  bias 0.5
  feature searched_nearby 1.5

style wary
  search bias 1.0
  investigate feature suspicion 2.5

style hostile
  chase bias 0.5
  shoot bias 0.5

# Alert levels. The first transition that applies fires, one per pulse.
transition * -> alert when interrupt
transition unaware -> alert when seen_player >= 1 and suspicion >= 0.5
transition unaware -> suspicious when suspicion >= 0.3
transition suspicious -> alert when seen_player >= 1
transition suspicious -> searching when suspicion >= 0.6
transition suspicious -> unaware when suspicion < 0.1 after 4 pulses
transition searching -> alert when seen_player >= 1
transition searching -> giving_up when searched_nearby >= 0.75 and last_seen_age >= 20
transition searching -> giving_up when last_seen_age >= 120
transition alert -> searching when seen_player < 1 and last_seen_age >= 6 and not interrupt
transition giving_up -> suspicious when suspicion >= 0.5
transition giving_up -> unaware after 5 pulses

mode unaware
  legal patrol look_around

mode suspicious
  legal look_around investigate
  bias investigate 0.5

mode searching
  legal investigate search raise_alarm
  style wary

mode alert
  legal raise_alarm chase shoot take_cover
  style hostile
  bias raise_alarm 3.0                          # first thing on alert: raise it
  min_stay 6                                    # once alert, stay alert

mode giving_up
  legal return_post look_around
```

The adapter maps the perception outputs (`perceive.<name>` fields, filled
by `ekt_memory_write_features`) and the game's own `health` and `alarm`:

```text
# Ekit Observation Adapter v1 - for examples/genres/stealth.brain.
#
# perceive.<output> fields are written by ekt_memory_write_features (the
# binding comes from ekt_memory_bind); the game fills health and alarm.
schema_version = 1
map perceive.suspicion -> suspicion scale=1 bias=0 default=0
map perceive.seen -> seen scale=1 bias=0 default=0
map perceive.seen_player -> seen_player scale=1 bias=0 default=0
map perceive.last_seen_age -> last_seen_age scale=1 bias=0 default=600
map perceive.heard_noise -> heard_noise scale=1 bias=0 default=0
map perceive.searched_nearby -> searched_nearby scale=1 bias=0 default=0
map health -> hp_ratio scale=0.01 bias=0 default=1
map alarm -> alarm_raised scale=1 bias=0 default=0
```

`examples/stealth_guard_modes.brain` is the same alert-level design driven
by raw `noise` and `seen` features instead of the helpers, if your game
already has its own senses.

## The loop, per pulse

Pseudo-code in C; the calls are the real ones from `ekt.h`.

```c
/* At load */
ekt_brain_load_file("stealth.brain", &brain);
ekt_adapter_load_file("stealth.adapter", brain, &adapter);
ekt_brain_lint(brain, buf, sizeof buf, &len, &count);    /* log it */
ekt_thinker_create(brain, MAX_GUARDS, 32, 1, &thinker);
EktMemoryConfig cfg;  ekt_memory_config_default(&cfg);   /* tune ranges, cones */
ekt_memory_create(&cfg, MAX_GUARDS, &memory);
ekt_memory_bind(brain, adapter, &binding);
ekt_replay_create(brain, adapter, 64u << 20, MAX_GUARDS, &log); /* the bug-report ring */

/* Every pulse, guards in a fixed order (by guard id) */
for (i = 0; i < n; i++) {
    Guard *g = &awake[i];
    rows[i] = g->memory_row;
    in[i] = (EktPerceiveInput){0};
    in[i].row = g->memory_row;
    in[i].flags = g->searching ? EKT_PERCEIVE_SEARCHING : 0;
    copy3(in[i].pos, g->eye);  copy3(in[i].facing, g->forward);
    in[i].hearing = 1.0f;  in[i].damage = g->damage_this_pulse;
    in[i].target_count = 1;                      /* the player */
    in[i].targets[0].target_id = PLAYER;  in[i].targets[0].hostile = 1;
    copy3(in[i].targets[0].pos, player.pos);
    in[i].targets[0].occluded = !line_of_sight(g->eye, player.head); /* your raycast */
    in[i].targets[0].light = light_at(player.pos);
    in[i].targets[0].cover = cover_of(player);

    raw[i * STRIDE + COL_HEALTH] = g->health;    /* the game's own columns */
    raw[i * STRIDE + COL_ALARM]  = alarm_ringing ? 1.0f : 0.0f;

    c = &cands[i];  memset(c, 0, sizeof *c);
    c->npc_id = g->id;
    c->legal_count = legal_verbs_for(g, c->legal_verbs); /* what it can do now */
    c->target_ids[0] = PLAYER;  c->target_mask = 1;
    c->target_features[0 * EKT_MAX_TARGET_FEATURES + 0] = dist(g, player) /* distance */;
    c->last_verb_id = live[i].action_id;          /* the verb clock */
    c->verb_age_pulses = g->verb_age;  c->prev_verb_id = g->prev_verb;
    c->mode_id = g->mode.mode_id;                 /* what ekt_thinker_modes said last pulse */
    c->mode_age_pulses = g->mode.mode_age_pulses;
    c->interrupt = g->was_shot_this_pulse;
}
ekt_memory_perceive_recorded(memory, log, &binding, 0, in, n, noises, noise_count);
ekt_memory_write_features(memory, &binding, rows, n, raw, n * STRIDE, STRIDE);
ekt_memory_write_target_features(memory, &binding, rows, n, cands); /* threat */
for (i = 0; i < n; i++)
    ekt_memory_fill_search(memory, rows[i], spots, spot_count, &cands[i], NULL);

ekt_thinker_think_cpu(thinker, brain, pulse, adapter, view(raw, n * STRIDE), STRIDE,
                      cands, n, fresh, NULL, 0, &report);
ekt_thinker_modes(thinker, modes, n, &got);
ekt_replay_record_modes(log, pulse, view(raw, n * STRIDE), STRIDE, cands, n,
                        live, fresh, &report, modes);
ekt_decisions_apply(&report, pulse, fresh, live, n);
for (i = 0; i < n; i++) {
    awake[i].mode = modes[i];                     /* send it back next pulse */
    perform(&awake[i], live[i].action_id, live[i].target_id, live[i].waypoint_id);
    if (live[i].action_id == RAISE_ALARM) alarm_ringing = 1;
}
```

Look verbs up by name at load (`ekt_brain_verb_id(brain, "raise_alarm",
&RAISE_ALARM)`), never by position. A guard asleep or out of the level is
simply not in the batch; its memory row keeps its state (no decay, no
ageing) until it is perceived again.

In Unity, Unreal and Godot the Workbench plugins do the per-pulse part:
`thinker.EnablePerception(...)`, per-NPC `Senses`, and the thinker carries
each guard's mode itself (Unity: `GetMode`, `ModeChanged`, `ExplainMode`).
The Unity package's **StealthGuard** sample is three guards wired this way.

## Checks to write

```text
# A guard who clearly sees the player raises the alarm within 3 pulses,
# unless it is already ringing.
check guards_raise_the_alarm
  where alarm_raised < 0.5
  within 3 pulses after seen_player >= 1 expect raise_alarm

# A guard who sees the player does not keep patrolling.
check guards_do_not_ignore_the_player
  never patrol and seen_player >= 1 for more than 1 pulses

# A search is carried through, not dropped after one step.
check searches_are_carried_through
  stays search for at least 3 pulses once entered

# No flicker between investigating and looking around.
check no_investigate_flicker
  at most 4 times in 20 pulses: investigate <-> look_around

# Once the alarm rings, nobody patrols as if nothing happened.
check no_patrol_during_the_alarm
  where alarm_raised >= 1
  expect patrol == 0%
```

The first rule is the one designers ask for most: "raise the alarm within N
pulses of seeing the player". `where alarm_raised < 0.5` keeps it to guards
for whom the alarm is not already ringing; a `where` line cuts the timeline,
so a sighting whose window the alarm interrupts counts as not judged.

## Record and replay a bug

- Record every pulse into the ring (`ekt_replay_record_modes` above,
  `ekt_memory_perceive_recorded` for the senses). The ring drops the oldest
  calls, so it is always the last stretch of play. Write it with
  `ekt_replay_write` when QA presses the bug key or the game crashes.
  Unity: `EkitCrashReplay.Install()` and `InstallHotkey(KeyCode.F8)` keep
  every thinker's last 10 seconds and write `crash_<time>.ekreplay`; Godot
  has the `EkitCrashReplay` autoload; Unreal records with
  `StartRecording` / `SaveRecording`.
- On the developer's machine `ekt_replay_check_file(path, &report)` (or
  `ekit-view crash_<time>.ekreplay`) re-perceives every recorded perceive
  call, checks the features it wrote, and re-decides every guard and its
  mode bit for bit. "The guard ignored me in plain sight" becomes a row:
  click it in the viewer for the weight x value table, or call
  `ekt_explain_row` and `ekt_explain_mode` (`held: min_stay 6 of alert`,
  `waiting: after 4 pulses`, `conditions not met`).
- After a brain fix, `ekit-check --checks guards.checks --brain
  stealth.brain bugs/` re-decides the bug recordings with the new brain and
  runs the rules; keep the file in the battle folder so it stays a
  regression test.

## Pitfalls

- **Perception before the think call, every pulse, for every guard in the
  batch.** A guard not named in a perceive call keeps its meter unchanged:
  the meter does not decay while you skip it.
- **The raycast is yours.** `occluded`, `light` and `cover` are the game's
  numbers. If they come from render state (a frame-rate dependent light
  probe, a physics query that differs between machines), replays still
  re-decide (they record the inputs), but lockstep peers will not agree.
- **`after` counts pulses in the mode, not time since an event.** Any
  transition resets the count. When "not seen for 8 pulses" must be exact,
  use `last_seen_age >= 8` as a condition, as the starter brain does.
- **`min_stay` holds every non-interrupt way out, escalation included.** A
  long `min_stay` on `suspicious` would stop a guard who now sees the player
  from going `alert`. Keep it for `alert`; use `after` on calming
  transitions.
- **Modes and the budgeted crowd.** `ekt_thinker_think_budget` does not
  report per-row modes yet (`ekt_thinker_modes` returns 0 rows after it).
  Decide guards with plain calls; pick which guards think this pulse in
  game code if you need a budget.
- **Modes are not visible to `.checks`.** Write rules on the features that
  drive the modes (`seen_player`, `alarm_raised`) and on the verbs a mode
  allows.
- **A misspelt `perceive.` field** in the adapter is a load error; a brain
  feature the adapter never fills reads its `default=` every pulse. Lint's
  `unread-feature` catches the reverse.

## Performance

No measurement of this brain exists yet. The measured shapes are in
[MEASUREMENTS.md](../../MEASUREMENTS.md): on a GitHub macOS runner the
5-feature, 4-verb sample role costs about 111 ns per decision on one thread
at 64 rows, and a generated 32-feature, 16-verb role about 463 ns. This
brain's shape (8 features, 9 verbs) is between the two, but its own cost
has not been measured. Each call reports its own
cost in `EktThinkReport.measured_cpu_ns`: read that in your game. The
perception table is allocated once at `ekt_memory_create` and no per-pulse
call allocates.
