# Companions and followers

For a companion, sidekick or follower who travels with the player: keeps
up, helps in a fight, heals, remembers what happened, and does not take the
player's moment. The starter brain works on `main`; the planner (`facts`,
`pre` / `eff`, `want`, `plan auto`) is **coming in PR #87**
(`bounded-planner`), and replays of the life path are **coming in PR #82**
(`replay-life`).

Read [when-not-to-use.md](../when-not-to-use.md) first: a companion who
banters, follows story beats and plays authored scenes belongs in a
behaviour tree, StateTree or your scripting. Fatelock fits *under* it: in the
"free roam" and "combat" states, the tree asks Fatelock for the next verb,
target and waypoint, lists the verbs that state allows, and raises the
interrupt when the companion must react now.

## The features that matter

1. **Goals with plans** ([designer guide §7](../designer-guide.md#7-goals-and-plans)).
   A goal is a long-lived bias: `stick_with_player` while nothing happens,
   `protect_player` when the player is hurt in a fight, with a fixed plan
   (`guard_player heal_player guard_player`) whose next step gets
   `plan_bonus`. When an interrupt hits, `interrupt_goal` (`stay_alive`)
   takes over; when it clears, the old goal comes back with its progress and
   plan step, and the trace says "resumed goal". That return reads as a
   person.
2. **Memory with `remember`** ([§8](../designer-guide.md#8-memory-events-and-remember)).
   The game pushes events (`friendly_fire`, `player_helped_me`); the last 8
   per resident are kept. `remember friendly_fire 1.0 fade` on `hang_back`
   makes a companion who was shot by the player keep its distance for a
   while, less with every newer event.
3. **Not stealing the spotlight.** Three plain tools: a `spotlight` feature
   the game raises during the player's scripted or hero moments
   (`assist_attack` weighs it -3.0, `hang_back` +3.0); a per-target
   `player_target` feature so the companion fights the enemies the player
   is *not* fighting (`target player_target -1.5`); and the legal list, so
   a cutscene or a finisher can simply leave out the combat verbs.
4. **Following the player.** `follow` with a `points` curve on
   `player_far` (nothing while close, urgent at the leash) and a
   `keep_bonus`, as `safe_action` so a low-confidence pulse means "stay with
   the player". The game nominates follow positions as waypoints.
5. **Per-companion parameters.** `feature player_hp -2.0 times loyalty`: a
   loyal companion shields a hurt player sooner. Player-picked stances are
   styles (`balanced`, `defensive`, `aggressive`).
6. **The planner.** **Coming in PR #87.** For errands with preconditions
   ("the medkit is behind the door"): `facts = door_open, has_medkit, ...`,
   actions with `pre` and `eff`, a goal with `want player_healed` and `plan
   auto`. A bounded A* (at most `plan_len` steps, `plan_nodes` expansions)
   finds the cheapest chain, the same on every machine; the plan is made
   again when a step's `pre` fails or a fact it relies on changes. Facts
   are a 64-bit word per resident (`ekt_life_set_facts`).

## Starter brain (main)

`examples/genres/companions.brain` (adapter
`examples/genres/companions.adapter`):

```text
# Ekit Brain - starter companion (docs/genres/companions.md).
#
# Works on main today. The companion follows, helps in a fight without
# stealing the player's kills, heals, and steps back when the game says
# the player has the spotlight (a dialogue, a boss finisher, a set piece).
# Goals with fixed plans give it intent; events the game pushes give it a
# short memory. Goals and remember lines are read on the life path only
# (ekt_thinker_think_life with a resident table).
#
# PR #87 adds a planner (facts, pre / eff, want, plan auto) for errands the
# companion works out itself: examples/genres/pending/companions-planner.brain.
#
# Features (0..1):
#   player_far     distance to the player / the leash
#   player_hp      the player's health
#   own_hp         the companion's health
#   in_combat      1 while enemies are engaged
#   spotlight      1 while the player has a scripted or hero moment
#   told_to_wait   1 after the player's "wait here" order
#   loyalty        per-companion parameter, 0..2
# Per target:
#   threat_to_player   how dangerous that enemy is to the player
#   distance           0 = next to the companion, 1 = far
#   player_target      1 if the player is fighting that enemy

brain_version = 1
schema_version = 1
min_format = 13
waypoint_slots = 4
confidence_threshold = 0.20
switch_cost = 0.6
safe_action = follow
survive_action = retreat
goal_weight = 1.0
plan_bonus = 0.6
plan_len = 4
interrupt_goal = stay_alive
features = player_far, player_hp, own_hp, in_combat, spotlight, told_to_wait, loyalty
range player_far 0 1
range player_hp 0 1
range own_hp 0 1
range in_combat 0 1
range spotlight 0 1
range told_to_wait 0 1
range loyalty 0 2
target_features = threat_to_player, distance, player_target
target_range threat_to_player 0 1
target_range distance 0 1
target_range player_target 0 1
styles = balanced, defensive, aggressive
events = friendly_fire, player_helped_me

action follow
  bias 0.3
  feature player_far 2.5 curve points 0:0 0.3:0.2 1:1   # far behind: catch up
  keep_bonus 0.3

action assist_attack
  bias -0.3
  feature in_combat 2.0 curve step at=0.5
  feature own_hp 1.0
  feature spotlight -3.0                       # the player's moment: hold fire
  target threat_to_player 2.0
  target player_target -1.5                    # take the ones the player is not fighting
  target distance -0.8

action guard_player
  bias -0.8
  feature in_combat 1.0
  feature player_hp -2.0 times loyalty         # a loyal companion shields a hurt player
  target threat_to_player 1.0
  target distance -0.5
  remember player_helped_me 0.5 fade

action heal_player
  bias -0.5
  feature player_hp 4.0 curve points 0:1 0.4:1 0.7:0  # the lower, the more urgent
  feature player_far -1.0
  consider player_hp curve points 0:1 0.6:1 0.75:0     # a healthy player is never healed
  cooldown 6

action hang_back
  bias -1.0
  feature spotlight 3.0
  remember friendly_fire 1.0 fade              # shot by the player: keeps its distance a while

action wait_here
  bias -1.5
  feature told_to_wait 3.0 curve step at=0.5

action retreat
  feature own_hp -3.0 curve clamp lo=0 hi=0.5
  feature in_combat 0.5
  switch_cost 0.1

style defensive
  guard_player bias 0.6
  assist_attack bias -0.6

style aggressive
  assist_attack bias 0.8
  guard_player bias -0.5

goal stick_with_player
  bias 0.5
  feature in_combat -1.0
  advance follow 1.0
  complete_at 1000000

goal protect_player
  feature in_combat 1.0
  feature player_hp -1.5 times loyalty
  advance guard_player 1.0
  advance heal_player 1.0
  advance assist_attack 0.5
  plan guard_player heal_player guard_player
  complete_at 4.0
  deadline 30

goal stay_alive
  advance retreat 2.0
  advance follow 0.5
  complete_at 1000000
```

`gallery/companion/` is a plain-path companion (no goals or memory) with
`loot` and stances, and `examples/companion_perception.brain` tells friends
from threats with the perception helpers' `familiarity` and `threat`.

## With PR #87: errands the companion works out itself

**Coming in PR #87.** `examples/genres/pending/companions-planner.brain`
loads and lints on the `bounded-planner` branch (the only lint note is
`life-only`). It does not load on `main`. From nothing true, `heal_up`
plans `open_door -> fetch_medkit -> regroup -> heal_player`; with the door
open, `fetch_medkit -> regroup -> heal_player`.

```text
# Ekit Brain - a companion that works out short errands itself. NEEDS
# PR #87 (bounded-planner, brain format 16); it does not load on main yet,
# so tests/genres.rs skips the pending/ folder.
#
# The game reports four facts per companion each pulse, one 64-bit word
# set with ekt_life_set_facts before the life call (bit 0 door_open,
# bit 1 has_medkit, bit 2 near_player, bit 3 player_healed). A goal with
# 'plan auto' asks the bounded planner for the cheapest chain of actions
# whose pre / eff lines reach its want, at most plan_len steps and
# plan_nodes expansions, the same chain on every machine. A step is done
# when its effects show in the facts; the plan is made again when a step's
# pre fails or a fact it relies on changes.
#
# The plan's next step gets plan_bonus on top of the normal utility, so the
# companion still hangs back during the player's spotlight or retreats
# when hurt.

brain_version = 1
schema_version = 1
min_format = 18
confidence_threshold = 0.05
safe_action = follow
survive_action = retreat
goal_weight = 1.0
plan_bonus = 3.0
plan_len = 6
plan_nodes = 64
interrupt_goal = stay_alive
features = player_hurt, door_dist, medkit_dist, player_dist, own_hp, spotlight
range player_hurt 0 1
range door_dist 0 50
range medkit_dist 0 50
range player_dist 0 50
range own_hp 0 1
range spotlight 0 1
facts = door_open, has_medkit, near_player, player_healed

action follow
  bias 0.5
  feature player_dist 0.02

action hang_back
  bias -1.0
  feature spotlight 4.0

action retreat
  feature own_hp -3.0 curve clamp lo=0 hi=0.5

action open_door
  feature door_dist -0.01
  eff door_open
  cost 1
  cost_feature door_dist 0.05

action fetch_medkit
  feature medkit_dist -0.01
  pre door_open
  eff has_medkit, !near_player
  cost 2
  cost_feature medkit_dist 0.1

action regroup
  feature player_dist 0.01
  eff near_player
  cost 1
  cost_feature player_dist 0.05

action heal_player
  feature player_hurt 0.5
  pre has_medkit, near_player
  eff player_healed, !has_medkit
  cost 1

goal heal_up
  bias -0.5
  feature player_hurt 2.0
  want player_healed
  plan auto

goal stay_close
  bias 0.25
  want near_player
  plan auto

goal stay_alive
  advance retreat 2.0
  complete_at 1000000
```

## The loop, per pulse

```c
/* At load */
ekt_brain_load_file("companions.brain", &brain);
ekt_adapter_load_file("companions.adapter", brain, &adapter);
ekt_brain_event_id(brain, "friendly_fire", &EV_FF);
ekt_brain_event_id(brain, "player_helped_me", &EV_HELPED);
ekt_thinker_create(brain, MAX_COMPANIONS, 8, 1, &thinker);
ekt_life_create(MAX_COMPANIONS, &life);

/* When it happens */
if (player_shot(companion)) ekt_life_push_event(life, companion->resident, EV_FF);

/* Every pulse (a few times a second is enough for a companion) */
for (i = 0; i < n; i++) {
    Companion *m = &party[i];
    residents[i] = m->resident;
    fill_raw_row(&raw[i * STRIDE], m);            /* player_far, health, spotlight, ... */
    c = &cands[i];  memset(c, 0, sizeof *c);
    c->npc_id = m->id;
    c->legal_count = verbs_allowed_by_tree_state(m, c->legal_verbs); /* cutscene: follow only */
    nominate_enemies(m, c);                       /* threat_to_player, distance, player_target */
    nominate_follow_spots(m, c);                  /* waypoints */
    c->style_id = m->stance;                      /* the player picked it */
    c->last_verb_id = m->decision.action_id;
    c->verb_age_pulses = m->verb_age;  c->prev_verb_id = m->prev_verb;
    c->interrupt = m->hit_hard_this_pulse;        /* stay_alive, then the old goal resumes */
    c->trace_sample = 1;                          /* few rows: trace them all */
    out[i] = m->decision;
}
/* Coming in PR #87: ekt_life_set_facts(life, m->resident, facts_word(m)) per companion here. */
ekt_thinker_think_life(thinker, brain, life, residents, pulse, pulse, adapter,
                       view(raw, n * STRIDE), STRIDE, cands, n, out, traces, 8, &report);
for (i = 0; i < n; i++) party[i].decision = out[i];   /* the tree runs the verb */
```

For a debug overlay: `ekt_life_info(life, resident, &info)` gives the goal,
the plan, the plan step, progress and the memory; the traces name the
feature that moved the decision and the supervisor's reason
(`EKT_TRACE_REASON_RESUMED_GOAL` after an interrupt). With PR #87,
`ekt_life_explain_plan` prints the plan and why it was made.

## Checks to write

```text
# The player's moment is the player's.
check companion_holds_fire_in_the_spotlight
  where spotlight >= 1
  expect assist_attack == 0%

# A badly hurt player gets healed soon.
check hurt_player_gets_healed
  within 6 pulses after player_hp < 0.3 expect heal_player

# A companion left far behind catches up.
check companion_keeps_up
  where told_to_wait < 0.5
  where in_combat < 0.5
  within 3 pulses after player_far > 0.8 expect follow

# "Wait here" is obeyed outside a fight.
check companion_waits_when_told
  where told_to_wait >= 1
  where in_combat < 0.5
  where interrupt = no
  expect wait_here >= 90%
```

## Record and replay a bug

- **On `main`, a life call cannot be recorded** so that it re-decides: the
  replay does not carry the resident table, and the engine plugins refuse
  recording while life is on. What you can do today: log
  `ekt_life_info` per companion next to the bug, and keep the starter
  brain's combat choice reproducible by recording a plain-path variant
  (the same file decides on `ekt_thinker_think_cpu`; goals and `remember`
  are then ignored, which lint reports as `life-only`).
- **Coming in PR #82**: `ekt_life_save_rows` before the life call,
  `ekt_replay_record_life` after it, `ekt_life_push_event_recorded` for the
  events. Every recorded call then carries each touched resident's whole
  state before and after, so any window of the ring re-decides on its own:
  `ekt_replay_write_last(log, keep_calls, path)` is a crash dump of the
  last seconds, and `ekt_replay_check_file` checks decisions and every
  resident's goal, plan and memory bit for bit.
- **Coming in PR #87**: the planner's state lives in the life table, so
  rollback (`ekt_life_copy`) and the lockstep hash (`ekt_life_hash`) cover
  it; its replay needs #82 and is to be joined at merge.

## Pitfalls

- **Do not make Fatelock the whole character.** Story beats, barks and
  authored scenes stay in the tree; Fatelock picks among the verbs the tree
  allows. A cutscene is a legal list, not a weight.
- **A goal's plan is a nudge, not an order.** On `main` the plan is fixed
  in the file and its next step only gets `plan_bonus`; the supervisor,
  vetoes and stronger scores can still win, and a step whose verb is not
  legal is skipped. If a step must happen, make it the only legal verb.
- **`consider` on `safe_action`.** A `consider` that vetoes `follow` would
  leave a low-confidence pulse with nothing safe to do. The starter vetoes
  `heal_player` (never heal a healthy player), never `follow`.
- **The spotlight is a feature the game must send.** Fatelock cannot know a
  boss finisher is on; raise `spotlight` from the same trigger that starts
  the camera move.
- **One resident per companion, for the whole session.** Residents hold
  goals and memory; clear one (`ekt_life_clear`) only when the companion
  leaves for good.
- **Planner facts are game truth** (PR #87). Report them every pulse; a
  stale `door_open` keeps a plan alive that the world already broke.

## Performance

A party is a handful of rows, so the cost is small and not separately
measured. The life path allocates nothing per call and runs on the calling
thread (`crates/ekit-core/tests/life.rs`). For the planner, PR #87 bounds
each search at `plan_nodes` expansions (at most 1024) and offers a per-call
node budget across rows (`ekt_thinker_set_planner_budget`); a row that
does not fit is deferred and keeps its previous plan.
