# Designer guide: the brain language

One text file per NPC role decides what every NPC of that role does each
pulse: a **verb** (an action such as `advance` or `flee`), the **target** it
is aimed at and the **waypoint** it moves to. You change a number, save, and
the decision changes. No code, no shader, no rebuild of the game.

This page is for the person who writes those files. The programmer who wires
Fatelock into the game reads [integration.md](integration.md); the exact
promise about "same decision on every machine" is in
[determinism.md](determinism.md).

Every line in this guide appears in a real, tested file:

- `examples/sample_role.brain`: a rifleman with linear weights, goals and two
  styles. Start here.
- `examples/showcase_soldier.brain`: the same rifleman with every designer
  line (curves, vetoes, commitment, timing, memory).
- `examples/sniper.brain`: composition (`include`, `const`,
  `override`).
- `examples/roles/guard_params.brain`: one brain, many personalities
  (`times`).
- `examples/diplomat.brain`: a grand-strategy court with an eight-step plan.
- `examples/squad_tokens.brain`: a squad of six with attack tokens, a
  leader / flankers / support and target hysteresis.
- `examples/villager_schedule.brain` and `examples/squad_orders.brain`:
  schedules, needs and a chain of command (section 11).

## 1. The mental model

Each action's score is

```text
bias + sum(feature * weight)
```

and features not listed under an action weigh 0. It is a readable utility,
not a weight matrix. The scores go through a softmax (so they become
chances that add up to 1), then a **supervisor** applies the game's rules,
then the best legal verb wins (or, with `variety`, one of the best few).

The game supplies, per NPC and per pulse: the raw fields (health, rounds,
danger...), which verbs are legal right now, up to 32 nominated targets and
up to 8 waypoints. The brain only scores; the game performs the chosen verb
with its own systems.

```text
confidence_threshold = 0.30
switch_cost = 1.5
safe_action = hold_cover
survive_action = flee
features = hp_ratio, ammo_ratio, cover_dist, threat_level, goal_progress

action advance
  feature hp_ratio 1.0
  feature ammo_ratio 2.0
  feature threat_level -1.0
  feature goal_progress 2.0
```

### The header

| line | what it does |
|---|---|
| `brain_version = 1`, `schema_version = 1` | versions of your file and of the game's field layout. A hot-swap refuses a brain with another `schema_version`. |
| `min_format = 11` | the oldest brain format the file works with; an engine that only knows older formats refuses it. Set it to the highest format any line you use needs (sections below name it). |
| `features = a, b, c` | the inputs, in the order the adapter fills them. |
| `target_features = distance, threat` | per-target inputs, up to 4 (section 5). |
| `waypoint_slots = 8` | waypoints the game nominates per NPC (at most 8). |
| `confidence_threshold`, `safe_action`, `survive_action`, `switch_cost` | the supervisor (section 4). |
| `styles = ...`, `interrupt_style = ...` | playstyles (section 6). |
| `events = ...` | memory (section 8). |
| `modes = ...`, `transition ...`, `mode <name>` | modes: alert levels and other states (section 9). |
| `need <name> decay ...` | needs (section 11); `schedule`, `block`, `when order` and `ignore_orders` lines go anywhere after the actions. |
| `goal_weight`, `plan_bonus`, `plan_len`, `interrupt_goal` | goals and plans (section 7). |
| `variety = 3` | pick among the 3 most likely verbs (section 4). |

### The adapter

A second small file maps the game's raw fields onto the brain's features, so
the game sends what it has and the brain reads what it means.
`examples/sample_role.adapter`:

```text
schema_version = 1
map health    -> hp_ratio      scale=0.01 bias=0.0 default=1.0
map rounds    -> ammo_ratio    scale=0.1  bias=0.0 default=0.5
map cover_m   -> cover_dist    scale=0.2  bias=0.0 default=0.25
map danger    -> threat_level  scale=1.0  bias=0.0 default=0.0
map objective -> goal_progress scale=1.0  bias=0.0 default=0.0
```

`feature = raw * scale + bias`. The game sends `NaN` for a field it does not
have this frame and the default is used. A row of the wrong length, or one
containing an infinite value, fails that row only: the NPC keeps its last
decision.

## 2. Actions and features

```text
action flee
  bias -0.5
  feature hp_ratio -2.0
  feature threat_level 1.5
```

An `action <name>` block is one verb. `bias` is its score when every feature
is 0; each `feature <name> <weight>` line adds `value * weight`. A feature
the header does not declare is an error that names the line (section 13).

### Response curves

A feature line may end with `curve <kind> <params>` to reshape the value
before it is weighed, so a role can say "fear kicks in above 0.7 and
saturates" instead of growing linearly forever:

```text
action flee
  feature threat_level 8.0 curve logistic mid=0.7 k=8
  feature hp_ratio -2.0 curve clamp lo=0 hi=1
  feature ammo_ratio 1.0 curve step at=0.2
  feature cover_dist 1.0 curve points 0:0 2:0.2 6:1
```

| kind | value |
|---|---|
| `clamp lo= hi=` | the value held between `lo` and `hi` |
| `step at=` | `1` at or above `at`, else `0` |
| `logistic mid= k=` | `1 / (1 + exp(-k (x - mid)))` |
| `points x:y x:y ...` | piecewise linear through up to 8 points with increasing `x`, flat outside them |

The same feature may appear plain and curved under one action, and a curve
works on style override lines and in goal blocks. At most 64 curves per
brain. A brain without curves scores bit for bit as it did before curves
existed. Traces name the game's feature, never an internal column. Needs
`min_format = 8`.

*For programmers:* inside the brain every distinct `(feature, curve)` pair is
one extra input column after the game's features (`Brain::input_count()`):
the thinker fills those columns itself, so the game's rows and adapter are
unchanged, and scoring stays one matrix multiply on the CPU, GPU and host
paths. A hot-swap may add or drop curves (the thinker's rows are sized for
the maximum); a GPU thinker is built for one input width and refuses a brain
with another.

### Per-NPC parameters (`times`)

A feature line may end with `times <feature>`, after any curve: the (curved)
value is multiplied by another feature before it is weighed. Make that
feature a per-NPC parameter the game sends on every row (a column from its
character sheet, or an adapter `map` with a `default=`), and one brain file
plays every personality:

```text
features = threat_level, hp_ratio, bravery, caution
action attack
  feature threat_level 2.0 times bravery
action flee
  feature threat_level 3.0 curve logistic mid=0.5 k=10 times caution
```

A parameter of `0` turns its term off and `1` gives the file's plain weight.
Each distinct `(feature, curve, times)` is one derived column and counts
toward the 64 curves, so scoring stays one matrix multiply, training learns
its weight like any other, and an explained row lists it under the feature it
reads. A missing (NaN) parameter fails that row only. See
`examples/roles/guard_params.brain`. Needs `min_format = 13`.

## 3. Vetoes and commitment

### Consider gates (vetoes)

A `consider <feature> curve <kind> ...` line inside an action multiplies that
verb's chance by the curve's value (clamped to 0..1) after the softmax, then
the row is renormalised. A value of 0 is a **veto**: the verb is treated as
not legal for that row, so it can never win, not even through `safe_action`.
Several considers on one action multiply. This is the classic "infinite
axis" rule a designer reaches for when a weight cannot say "never charge
with no ammo":

```text
action advance
  feature goal_progress 2.0
  consider ammo_ratio curve points 0:0 0.4:1    # no ammo: never; full chance from 40%
  consider hp_ratio curve step at=0.25          # under a quarter health: never
```

A gate of exactly 1 changes nothing, bit for bit. At most 256 considers.

### Bounded scoring (`scoring = considerations`)

Needs `min_format = 14`. By default a verb's score is `bias + sum(weight *
feature)` fed to a softmax: weights are unbounded and relative, so raising
one verb's weight lowers every other verb's chance, and tuning a role feels
like tuning a neural net. `scoring = considerations` (in the header; `scoring = utility` is the
default and scores bit for bit as before) switches a brain to the
"infinite axis" style of utility AI: each action is a product of answers
to questions, each between 0 and 1.

```text
scoring = considerations
temperature = 0                  # 0: the best score wins (the default)

action advance
  consider hp_ratio curve points 0:0 0.3:0.4 0.8:1     # healthy enough?
  consider ammo_ratio curve points 0:0 0.2:0.5 0.5:1   # armed? (0 ammo: never)
  target distance curve points 1:1 10:0.3              # how near is the enemy?

action flee
  weight 1.5                                           # an emergency outranks a routine
  consider hp_ratio curve points 0:1 0.25:0.8 0.5:0
```

Each `consider` line (and each `target <feature> curve ...` line, which
in this mode has no weight) is a *consideration*: its curve's output,
clamped to 0..1 (non-finite counts as 0). An action's score is

```text
score = weight * f(c1) * f(c2) * ... * f(cn)
f(c)  = c + (1 - c) * (1 - 1/n) * c        # n = the action's considerations
```

`f` is Dave Mark's compensation factor: without it an action that asks
more questions would always lose, since every answer below 1 shrinks the
product (two answers of 0.5 give 0.39 instead of 0.25; with one
consideration `f(c) = c`; 0 stays 0 and 1 stays 1). `weight <n>` (default
1, 0 or more) is the action's priority. A worked example, the advance
above at hp 0.8, ammo 0.35, nearest enemy at 2 m (n = 3, so `1 - 1/n` is
0.667): the answers are 1, 0.75 and 0.92; compensated 1, 0.875 and 0.97;
score `1 * 1 * 0.875 * 0.97 = 0.85`. flee at hp 0.8 answers 0: score 0.
Changing flee's `weight` or curves changes flee's score only; advance
still scores 0.85.

The rest of the language keeps its meaning:
- The best score wins (the lowest action id on ties). `temperature = T`
  above 0 makes the engine's probabilities a softmax of `score / T`
  (through the engine's own `exp`): they drive `variety` and the score
  bars; the best verb is still the one with the highest score.
- The decision's `score` is the chosen verb's score, and
  `confidence_threshold` reads it: if the winner scores under the
  threshold, the supervisor plays `safe_action` ("nothing makes sense
  here"). Legal lists, interrupts and `survive_action`, `min_commit` and
  `cooldown` work as before.
- A verb that scores exactly 0 (a consideration of 0, or `weight 0`) is
  vetoed for the row, as a `consider` gate is in utility mode: not even
  the supervisor plays it.
- Target lines multiply in: each legal target gets the product of the
  verb's target considerations, and the verb aims at the target with the
  highest score. A verb without target lines aims at the game's best
  `target_score`, which does not change its score. With no legal target a
  verb's target lines are skipped.
- `switch_cost`, `keep_bonus`, goal `advance` / `plan_bonus` and
  `remember` weights are *added* to the bounded score, so keep them small
  (0.05 to 0.3).
- A style changes weights only: `style aggressive` / `advance weight 1.3`.
- `feature` and `bias` lines are refused inside actions (goals keep them),
  `weight` and `temperature` are refused in a utility brain, and
  `ekt_explain_row` lists each verb's considerations as its terms (the
  response, the compensated factor and the product; see
  `EktExplainTerm`). `examples/considerations_soldier.brain` is the sample rifleman
  in this mode, with its own golden replay.

*Which mode?* Pick `considerations` when designers tune the role by hand
and want each number to mean something on its own ("flee is worth 1.5
when it fully makes sense", "advancing with 20% ammo is half as good"),
when many actions grow over time, or when hard rules ("never with no
ammo") are most of the logic. Keep `utility` when verbs trade off against
each other by degree (a linear "health vs threat" balance), when the
weights come from training (`ekt_train`; a considerations brain has no
weights to train), or for brains that already ship.

### Per-verb commitment

Inside an action, `switch_cost <n>` replaces the global `switch_cost` for
switching *to* that verb (so `flee` can be cheap to start while `reload` is
expensive), and `keep_bonus <n>` adds to the verb while it is what the NPC
is already doing (so a started `heal` is finished). Both are 0 or more.

### Commitment timing

Inside an action, `min_commit <pulses>` keeps an NPC on that verb until it
has run that long (every other verb is illegal for the row meanwhile), and
`cooldown <pulses>` keeps the verb out for that long after the NPC left it,
unless it is the only legal verb. Neither applies while the interrupt flag
is up. Whole pulses, 0 to 1,000,000.

```text
action reload
  min_commit 3        # a reload is never cut short
action charge
  cooldown 10         # no charge again within 10 pulses of the last one
```

These read the game's verb clock, two row fields: `verb_age_pulses` (pulses
on the current verb, `0` the pulse it started) and `prev_verb_id` (the verb
before it). A brain without these lines ignores both fields, so a game that
does not track them loses nothing. Ask your programmer whether the game sends
them before relying on these lines.

### When an action finishes or fails

A game that knows how the NPC's current action went (the behaviour-tree
task, StateTree state or animation said "done" or "failed") can tell the
engine every pulse. Nothing to write in the brain; your timing lines change
meaning slightly:

| The game reports | What the brain does |
|---|---|
| nothing, or "running" | as above |
| "succeeded" | the action is over: `min_commit` no longer holds it, nothing pays `switch_cost` to leave it and it gets no `keep_bonus`; its `cooldown` starts now |
| "failed" | as "succeeded", and the failed verb cannot be picked again this pulse unless it is the only legal one |

So `min_commit 5` on `reload` means "at least 5 pulses, unless the reload
finished sooner", and `cooldown 10` on `charge` means "not again within 10
pulses of the charge ending, however it ended". A charge that failed is
never retried on the very next pulse, which keeps an NPC from bumping into
the same blocked door forever. The why snapshot lists the failed verb as
vetoed by its outcome.

## 4. The supervisor

The supervisor is the set of rules that sit on top of the scores. They are
always on and always the same (decision-math version 3):

- **Legal list.** A verb the game did not list as legal this pulse (or that
  a `consider` vetoed) never wins.
- **Low confidence.** If the winner's chance among the legal verbs is under
  `confidence_threshold`, the NPC does `safe_action` instead, if that verb
  is legal.
- **Interrupt.** When the game raises an NPC's interrupt flag (it was shot,
  a grenade landed), the NPC does `survive_action`. If the game made that
  illegal it falls back to `safe_action`, and only if both are illegal to
  the best legal verb.
- **Switch cost.** `switch_cost` is taken off every verb except the one the
  NPC is already doing, so NPCs do not flicker between two close scores.
- **Nothing legal.** A row with no legal verb keeps its last decision. A
  target or waypoint slot with nothing legal returns "no id".

The supervisor's own verbs need only be legal: forced with no target
nominated, they come back with no target.

### Variety

`variety = 3` in the header picks among the 3 most likely legal verbs,
weighted by probability, instead of always the best, so a squad does not
move as one. It needs the game to send a non-zero seed per row (seed 0 keeps
the best verb, so existing games are unchanged). The draw is exact on every
machine, so a replay with the recorded seed picks the same verbs. The trace
says "varied" when it picked another verb than the best. The supervisor
still applies: low confidence, interrupts and vetoes come first.

## 5. Targets and waypoints

The game nominates up to 32 targets per NPC, each with a game score and up
to 4 `target_features`. Every legal verb is scored against every legal
target:

```text
action score + target game score + sum(target feature * target weight)
```

and each verb keeps its own best target, so `advance` can pick the nearest
enemy while `flank` picks the least dangerous one:

```text
target_features = distance, threat

action advance
  target distance -0.5
action flank
  target threat -1.0
```

`target <name> <weight> curve <kind> ...` reshapes a target feature before
it is weighed, so "threat above 1 does not matter more" is
`target threat -1.0 curve clamp lo=0 hi=1` (action target lines only; a
goal's target line stays plain). Needs `min_format = 10`.

### Candidates: scoring the game's own list of spots

32 target slots suit enemies. For "pick the best cover spot", "the best
place to stand", "which of 200 items to grab", the game can instead send
each NPC its own list of **candidates**, as many as it likes (up to 1,024
per NPC per pulse), each with up to 4 features in your `target_features`
order. The same `target` lines score them: nothing new to write.

```text
target_features = distance, exposure

action take_cover
  bias 0.5
  target distance -0.3 curve clamp lo=0 hi=20   # near is better, up to 20 m
  target exposure -2.0                           # hidden is much better
action advance
  target distance -0.5
```

Every legal verb scores every candidate (game score + your target terms)
and keeps its best, which also adds to how much the verb is worth: an NPC
with no good cover spot nearby will not choose `take_cover`. The game can
also mark a candidate as only for one verb (cover spots only for
`take_cover`, ammo crates only for `reload`). The decision says which
candidate won; that is the spot the NPC walks to. Ask your programmer to
send candidates when 32 slots are too few or each verb wants its own list.

The game also nominates up to 8 waypoints with a cost each; the decision
carries the chosen one.

## 6. Playstyles

`styles = steady, aggressive` names the styles. The first is the default and
is what the action blocks say. A `style <name>` block lists only what that
style changes:

```text
styles = steady, aggressive
interrupt_style = aggressive

style aggressive
  advance feature threat_level 0.5
  advance bias 1.0
  flank target threat -0.2
  hold_cover bias -0.5
```

Each NPC row carries a style (the game looks it up by name). While the
game raises an NPC's interrupt flag, `interrupt_style` scores the row, and
the NPC's own style returns when the flag clears; the trace says which style
scored the row. A style the brain lacks fails that row (it keeps its
decision). A batch of one style costs what it did without styles.

## 7. Goals and plans

> **What this is.** A goal is a long-lived bias: while it is
> active it adds to some verbs' scores. A plan is either a **fixed
> sequence** of up to 8 verbs written in the file, or, with `plan auto`, a
> short sequence the **bounded planner** finds at runtime from world facts,
> preconditions and effects (see [Planned goals](#planned-goals-plan-auto)).
> Either way the plan's next step is a bonus on that verb's score, not an
> order: the scoring, the supervisor and the game's legal list still decide.

```text
goal_weight = 1.0
plan_bonus = 1.0
interrupt_goal = stay_alive

goal take_hill
  bias 1.0
  feature ammo_ratio 0.5
  advance advance 1.0
  advance flank 0.5
  plan flank advance advance hold_cover
  complete_at 4.0
  deadline 30

goal stay_alive
  advance flee 1.0
  advance hold_cover 0.5
  complete_at 1000000
```

How it runs (only when the game calls the "life" path with a resident
table; a plain decision call ignores goals, and lint says so):

- **Picking a goal.** Each resident holds one goal. A goal's
  attractiveness is `bias + sum(feature * weight)` from its own `feature`
  lines. A new goal is picked only when the resident has none, its goal is
  done (`progress >= complete_at`), its `deadline` (in pulses) passed, or an
  interrupt started or cleared.
- **Pushing verbs.** While a goal is active every verb's score also gets
  `goal_weight * advance <verb>`, and the plan's next step gets
  `plan_bonus` on top. Choosing a verb adds its (non-negative) `advance`
  amount to the goal's progress.
- **The plan.** The `plan` line is copied when the goal is picked. The step
  moves on only when the NPC actually chose that step's verb; a step whose
  verb is not legal this pulse is skipped so it cannot stall the plan; after
  the last step the plan starts again. The bonus is a nudge, not an order:
  the supervisor, vetoes and other scores can still win.
- **Plan length.** `plan_len = n` in the header (`1..=8`, default 4) sets
  how many steps a plan may have; a longer `plan` line is a line-numbered
  error. A soldier plans 4 moves, a diplomat 8.
- **Goal targets.** A goal's own `target <feature> <weight>` lines decide
  which nominated target it is aimed at when picked (the best
  `game score + sum(target feature * weight)`; no lines = best game score).
  Each verb still picks its own target when it acts.
- **Interrupts.** An interrupt switches the resident to `interrupt_goal`.
  When it clears, the old goal comes back with its progress, plan step and
  age, and the trace says "resumed goal". That return to the goal is what
  reads as a person.

`examples/diplomat.brain` is a ruler's court in a grand-strategy game, run
once per ruler on the daily pulse: eight court moves (`wait`, `send_envoy`,
`send_gift`, `propose_marriage`, `sign_treaty`, `raise_levies`,
`declare_war`, `sue_for_peace`) scored from treasury, prestige, war score,
border threat, heir and truce against up to 32 nominated courts (diplomatic
`distance`, relative `strength`); goals `forge_alliance` (an eight-step plan
the `plan_bonus` leads: envoy, gift, envoy, gift, marriage, gift, treaty,
wait; the treaty completes it), `prepare_for_war`, `conquer_neighbour` and
the interrupt goal `survive_the_war`. The game lists the legal moves each day
and performs the chosen one with its own systems; this file only scores
them. In its test the plan runs past four steps, the war interrupt forces
`sue_for_peace`, and the alliance plan resumes with its step and progress
when the war ends. To write one: start from this file, keep the verbs your
game can perform, map your daily fields in the adapter, and let the plan
carry the long chain.

### Planned goals (`plan auto`)

For companions and immersive-sim NPCs that need a short chain chosen at
runtime ("the medkit is behind a locked door: open it, fetch it, come back,
heal"), a goal can say which **facts** it wants and let the planner find the
cheapest chain of verbs that gets there. It is GOAP-like (F.E.A.R., Shadow
of Mordor), but **bounded** and **bit-identical**: hard caps on depth and
nodes, no clocks, no hash seeds, the same plan on every machine.

```text
plan_len = 6                 # at most 6 steps (1..8)
plan_nodes = 64              # at most 64 expansions per search (1..1024, default 256)
facts = door_open, has_medkit, near_player, player_healed

action open_door
  eff door_open
  cost 1
  cost_feature door_dist 0.05      # + 0.05 x this row's door_dist

action fetch_medkit
  pre door_open
  eff has_medkit, !near_player
  cost 2
  cost_feature medkit_dist 0.1

action regroup
  eff near_player
  cost_feature player_dist 0.05    # cost 1 (the default) + 0.05 x player_dist

action heal_player
  pre has_medkit, near_player
  eff player_healed, !has_medkit

goal heal_up
  feature player_hurt 2.0
  want player_healed
  plan auto
```

- **Facts.** `facts = a, b, ...` (up to 64) names the world facts. The game
  reports them for each resident as one 64-bit word, bit `k` = fact `k`
  (`ekt_life_set_facts`, Rust `LifeTable::set_facts`), before the life
  call. They stay until set again. The candidates row has no word to spare
  for them, and they are resident state like the goal they serve. A life
  replay carries them with the rest of the resident (replay format 11;
  `ekt_life_set_facts_recorded` records a change between calls).
- **Actions.** `pre` lists the facts that must hold (`!x` = must be false),
  `eff` the facts the action makes true (`!x` makes false). Only an action
  with an `eff` line is a planner action. `cost <n>` (default 1) plus each
  `cost_feature <feature> <weight> [curve ...] [times ...]` line times that
  row's value is the step's cost, so a far medkit makes an errand dearer.
  Costs are clamped to 1/1024..1000000; a cost that is not finite drops the
  action from that row's search.
- **Goals.** `want` lists the facts the goal wants; `plan auto` lets the
  planner fill the plan (both or neither). `complete_at` is optional: the
  goal is complete when its wants hold. A planned goal whose wants already
  hold is not picked. Goal selection is otherwise unchanged.
- **The search.** A* from the reported facts to any fact word where the
  wants hold, at most `plan_len` steps and `plan_nodes` expansions. The
  plan is the cheapest within `plan_len` steps (under the costs above)
  whenever the node cap is not hit; if it is hit, or nothing reaches the
  wants, the resident has no plan (it still acts on its scores) and the
  search is tried again only when its facts change. The heuristic (unmet
  wants / most wants one action fixes, x the cheapest cost) never
  overestimates. Ties in the open list go to the lower `f = cost so far +
  estimate`, then the higher cost so far (the deeper node), then the lower
  action id, then the lower fact word, then the lower depth: a total order,
  so nothing depends on memory layout. Costs are `f32` sums in step order
  under the engine's IEEE defaults.
- **Running the plan.** The plan's next step gets `plan_bonus`, like a
  fixed plan's. A step is **done when its effects show up in the facts**
  (the game reports them), not when the verb is chosen; a step is never
  skipped. The plan is made again when the next step's `pre` no longer
  holds, or when any fact a remaining step's `pre` or a `want` reads is not
  what the plan expected at this step (a door shut again, the player healed
  by someone else). Facts the plan does not read change nothing.
- **Budget.** `ekt_thinker_set_planner_budget(thinker, nodes)` caps the
  expansions per life call across all rows (0 = no cap). Rows plan in batch
  order; a row that needs a plan when less than one full search
  (`plan_nodes`) is left is deferred: it keeps its previous plan and plans
  in a later call. A row that does plan gets exactly the plan it would get
  without a budget. `ekt_thinker_planner_report` says how many plans were
  made, failed and deferred, and how many nodes were spent.
- **Why.** `ekt_life_plan_info` gives each resident's facts, the facts its
  plan started from, its status (`EKT_PLANNER_READY`, `_PENDING`,
  `_FAILED`), why it was made (goal set, step failed, fact changed), cost,
  nodes and pulse. `ekt_life_explain_plan` says it in words:

```text
goal heal_up (plan auto) wants player_healed
facts: door_open, !has_medkit, !near_player, !player_healed
plan fetch_medkit -> regroup -> heal_player (made at pulse 12 because: next step's pre failed; cost 6.3, 4 nodes expanded)
next step fetch_medkit (1 of 3): needs door_open, makes has_medkit, !near_player
```

- **Lockstep and replay.** The facts and plan state live in the resident
  table, so `ekt_life_copy` snapshots them and `ekt_life_hash` covers them.
  A plan re-derives bit for bit from the same brain, facts and features;
  a replay that records life calls records the facts words with them.

`examples/companion_planner.brain` is the companion above with a
`stay_close` goal (`want near_player`). From nothing true it plans
`open_door -> fetch_medkit -> regroup -> heal_player`; with the door already
open, `fetch_medkit -> regroup -> heal_player`.

## 8. Memory: events and `remember`

The game pushes events into each resident's memory (the last 8 are kept). A
brain names them and reacts:

```text
events = was_shot, heard_noise, ally_died
action flee
  remember was_shot 3.0 fade
  remember ally_died 1.5
action hold_cover
  remember heard_noise 1.0 fade
```

`remember <event> <weight> [fade]` adds the weight while the event is among
the resident's last 8. With `fade` the weight shrinks as newer events arrive
(`1` for the newest, `1/8` for the oldest), so a soldier shot a moment ago is
jumpier than one shot long ago. Event ids are in the order of the `events`
line (`ekt_brain_event_id` looks one up for the game). Read by
`ekt_thinker_think_life` only (the resident table holds the memory); a plain
`ekt_thinker_think_cpu` call ignores these lines. Up to 64 events and 256
`remember` lines. Needs `min_format = 11`.

## 9. Modes: alert levels and other states

Needs `min_format = 15`. A stealth guard is not one utility function: unaware it patrols, suspicious it
looks around, searching it sweeps the area, alert it fights, and when it
gives up it walks back to its post. `modes = ...` in the header names
such states (the first is where every NPC starts), `transition` lines
say when an NPC moves between them, and a `mode <name>` block says what
changes while it is in one. `examples/stealth_guard_modes.brain`:

```text
modes = unaware, suspicious, searching, alert, giving_up

transition * -> alert when interrupt
transition unaware -> alert when seen > 0.7
transition unaware -> suspicious when noise > 0.3
transition suspicious -> alert when seen > 0.5
transition suspicious -> searching when noise > 0.6 after 3 pulses
transition suspicious -> unaware when noise < 0.1 after 6 pulses
transition searching -> alert when seen > 0.4
transition searching -> giving_up when noise < 0.1 and seen < 0.1 after 12 pulses
transition alert -> searching when seen < 0.1 and not interrupt after 8 pulses
transition giving_up -> suspicious when noise > 0.5
transition giving_up -> unaware after 5 pulses

mode unaware
  legal patrol idle_look
mode suspicious
  legal idle_look investigate call_out
  bias investigate 0.5
mode alert
  legal chase shoot take_cover call_out flee
  style aggressive
  bias call_out 0.5
  min_stay 6
```

*Per mode* (all optional; a mode without a block changes nothing):
`legal <verbs...>` narrows the game's legal list (a verb must be in
both), `style <name>` scores the row with that style (the brain's
`interrupt_style` still wins while the interrupt flag is up), `bias
<verb> <n>` adds `n` to that verb's score (under `scoring =
considerations` it is added to the bounded score, like `keep_bonus`), and
`min_stay <pulses>` keeps the NPC in the mode that long.

*Transitions*: `transition <from|*> -> <to> [when <cond> [and <cond>]...]
[after <n> pulses]`. A condition is `<feature> <op> <number>` (`<`,
`<=`, `>`, `>=` on one of the game's features after the adapter; a
missing or NaN value is never true), `interrupt` or `not interrupt`.
`*` means any other mode. Once per pulse, before scoring, the
transitions are tried **in file order** and the **first** that applies
fires (never two in one pulse): its `from` is the NPC's mode (or `*`),
every condition holds, the NPC has been in the mode at least `after`
pulses, and the mode's `min_stay` has run out. A transition with an
`interrupt` condition ignores `min_stay`, so an emergency always gets
through. Hysteresis comes from different thresholds (suspicious above
0.3, calm again only below 0.1) and from `after` on the way back down,
so a guard on the edge does not flicker; `min_stay` holds every
non-interrupt way out, escalation included, so prefer `after` on the
calming transitions and keep `min_stay` for "once alert, stay alert".
Mode age counts pulses in the mode, so "not seen for 8 pulses" is
`after 8 pulses` only when nothing else moved the NPC; send a
`time_since_seen` feature when it must be exact. Then the row is scored
in its new mode, with either scoring.

*Where the state lives.* The game keeps each NPC's mode, the way it keeps
the verb clock: two `EktNpcCandidates` words that were reserved,
`mode_id` (0 = the initial mode) and `mode_age_pulses` (pulses decided in
that mode). After every think call, `ekt_thinker_modes(thinker, out,
max_rows, &n)` (Rust: `CpuThinker::row_modes`) gives one `EktModeState`
per row: the new `mode_id` and `mode_age_pulses` (send both back next
pulse), the mode it came from and the transition that fired (counted
from 1 in file order, 0 = none). One mechanism for every call: plain
(`ekt_thinker_think_cpu`, what the engine plugins use, no resident table
needed), life, compact (`EktCompactRow.mode_id` / `mode_age_pulses`),
threads and the GPU profile (a mode with a `style` line is CPU-only
there). A zeroed row is a fresh NPC in the initial mode, so a game that
never heard of modes sends zeros and nothing changes; a brain without
modes needs both words 0, and a mode the brain lacks fails that row
(it keeps its decision and its mode). Rows whose features fail keep
their state; a row with nothing legal still takes its transition.
Not yet: per-row modes after `ekt_thinker_think_budget` (its frame spans
several calls: `ekt_thinker_modes` reports 0 rows, so decide a mode
brain with plain calls) and through `ekit-remote` (the host reads the
mode words, but neither returns the new mode nor the trace's mode
fields).

*Seeing it.* Each `EktTraceEntry` carries `mode_id`, `mode_from_id` and
`mode_transition`; `EktExplainReport` the same plus `mode_age_pulses`,
each verb's `mode_term` (its bias in the mode) and `legal` narrowed by the
mode; `ekt_explain_mode` writes why, one line per transition out of the
row's mode (`transition 5 (line 108) -> searching: fired; noise = 0.8 >
0.6 yes`, `held: min_stay 6 of alert`, `waiting: after 6 pulses`,
`conditions not met`). `EKT_NAME_MODE` names modes,
`ekt_brain_mode_id` looks one up. `ekt_replay_record_modes` records each
row's mode too, so `ekt_replay_check_file` re-decides modes bit for
bit; CI re-decides a recorded squad of guards
(`tests/golden/battle-modes.ekreplay`) on every platform. A hot-swap
keeps mode names and order (rows hold mode ids); transitions and mode
blocks may change. Up to 32 modes, 256 transitions, 8 conditions each.
Lint: `unreachable-mode`, `mode-no-legal`, `mode-no-exit`,
`min-stay-exit`, `mode-condition-range` (with declared ranges) and
`idle-mode-bias`. A wrong name in a transition (mode, feature) is a
load error with its line, not a lint.

## 10. Squads: tokens, roles and target hysteresis

Everything above decides one NPC at a time. Squad lines decide something
*between* the NPCs of one batch: who may attack now, who leads, and whether
an NPC stays on its target. They take effect in `ekt_thinker_think_squad`
(Rust `CpuThinker::think_squad`), which carries one `EktSquadRow` per NPC
beside its candidates and decision: the game stores it per NPC and passes it
back every pulse, and the engine writes the role, the token and the target
memory into it. Every other think call ignores these lines (lint says
`squad-only`). Brain format 16.

Nothing in a squad decision depends on the order of the rows: ties go by
value and then `npc_id`, so the same NPCs in a shuffled batch decide the
same bits. Give every NPC of a batch its own `npc_id`.

### Tokens: only two attack at once

The classic attack-ticket problem (Doom 2016, The Last of Us): six soldiers
surround the player and all six attacking at once is unfair and unreadable.

```text
token attack_player max 2

action attack
  feature aggression 1.5
  target exposure 0.8
  needs_token attack_player
  token_priority aggression

action suppress
  feature aggression 0.5
  target exposure 0.4
```

`token <pool> max <n>` (before the first action) declares a pool;
`needs_token <pool>` in an action makes the verb need one of its tokens.
Every NPC first picks its verb as usual. Then each pool, in the order
declared, hands out at most `max` tokens per batch:

1. an NPC that held the pool's token last pulse keeps it while it still
   wants the pool (no flicker between attackers);
2. the others go by their score, then by the verb's `token_priority
   <feature>` (highest first), then by `npc_id`;
3. an NPC left without a token loses that verb for this pulse and takes its
   next-best legal verb, with the usual supervisor rules (so here it
   suppresses).

With `token attack_player max 2 per_target` the limit counts per target:
two attackers per enemy, a holder keeping its token while it stays on the
same target. A verb needs at most one pool. An NPC that keeps its last
decision this pulse (a failed row, or nothing legal) keeps its token while
that decision still needs it, and it counts against `max`, so `max` is
never exceeded. Give every NPC a verb without a token, or an NPC refused
one with nothing else legal keeps its last decision.

### Roles: leader, flankers, support

```text
role_switch_cost = 0.3

role leader max 1 prefer leadership
role flanker max 2 prefer agility
role support

action flank
  feature agility 1.0
  only_role flanker leader
  role_bias flanker 1.0

action command
  feature leadership 1.0
  only_role leader

action suppress
  feature aggression 0.5
  role_bias support 0.6
```

Rows with the same `squad_id` (set by the game in `EktSquadRow`) form a
squad. Every pulse, role by role in the order written, the members not yet
placed with the highest `prefer` feature take that role's `max` seats (no
`prefer`: lowest `npc_id` first). A role without `max` takes every member
left, so write the catch-all role last. Last pulse's holder of a role ranks
`role_switch_cost` higher, so a flanker is not replaced by someone a hair
more agile, and the seats do not churn every pulse.

In an action block, `role_bias <role> <number>` adds to the verb's score for
the role's holders (utility scoring only), and `only_role <role> ...` makes
the verb legal only for them. The role (`role_id`) and how long it has been
held (`role_age_pulses`) come back in each `EktSquadRow`; role names are
`EKT_NAME_ROLE` for `ekt_brain_name`.

Lint warns when every role has a `max` (members past the sum get no role:
`no-default-role`), when a role follows the catch-all and is never reached
(`unreachable-role`), when a role or pool is never used, and when
`safe_action` or `survive_action` needs a token or is limited to roles.

### Target hysteresis: no ping-pong

Two enemies whose scores swap leads every pulse make an NPC turn back and
forth. Three settings keep it on the target it aimed at last pulse
(`target_id` in its `EktSquadRow`):

```text
target_switch_cost = 0.2
target_keep_bonus = 0.3
target_min_commit = 2
```

When each verb picks its best target, last pulse's target ranks
`target_keep_bonus + target_switch_cost` higher than the others (the two
add up; use whichever reads better). The verb's own score still uses the
target's real value. For `target_min_commit` pulses after the NPC took a
target, it stays on it while the game still nominates it as legal (not
while the interrupt flag is up). A target that is no longer nominated is
simply dropped.

### Tokens, roles and replays

A squad call is recorded with `ekt_replay_record_squad` (the squad rows
before and after the call go into the record) and re-decides bit for bit
like any other replay (replay format 9).
`crates/ekit-core/tests/golden/battle-squad.ekreplay` is a three-squad
battle with shuffled rows that every CI platform re-decides to the same
digest.

## 11. Schedules, needs and orders

Brain format 17. Three things a role's file can say about time, the body
and the chain of command. Each is decided bit for bit on every machine and
recorded in replays. `examples/villager_schedule.brain` (a day of a
villager: sleep, eat, work, socialise) and `examples/squad_orders.brain`
(commander, squad leaders and members in one file) use every line below.

### Schedules: a day in blocks

```text
features = day_hour, schedule_offset, danger, friends_near, food_near
styles = day_person, night_owl

schedule day_hour period 24 offset schedule_offset
block 13..14 siesta legal rest, sleep, flee; for night_owl
block 6..9 breakfast bias eat 1.5; bias talk 0.5
block 9..17 work legal work, rest, talk, eat, flee
block 17..22 evening bias talk 1.0; bias wander 0.5; bias eat 0.5
block 22..6 night legal sleep, rest, idle, flee; bias sleep 1.0
```

`schedule <clock feature> [period <p>] [offset <feature>]` reads a clock
the game sends (here the hour, `period 24` is the default) plus an
optional per-NPC offset, and wraps the sum into `0..period`. A night
watchman sends `schedule_offset = 12` and lives the same day twelve hours
later: one file, every shift.

`block <from>..<to> <name> [clauses]` holds the times `from <= t < to`:
**half-open**, so 9:00 is work and 17:00 is evening, never both. A block
whose `from` is after its `to` wraps across midnight (`22..6` holds 22:00
to 5:59). The **first** block in file order that holds the time wins.
Clauses, separated by `;`:

- `legal <verb>, <verb> ...`: only these verbs (and only those the game
  allows) while the block holds; at night the villager can sleep, rest,
  idle or flee, nothing else. Keep the `survive_action` in every `legal`
  list, or an interrupt in that block falls back to `safe_action`.
- `bias <verb> <n>`: adds `n` to that verb's score (under `scoring =
  considerations`, to the bounded score).
- `for <style>, ...`: the block applies only to NPCs scored with those
  styles. Put such a block above the general ones: here a night owl takes
  a siesta at 13:00 while everyone else works on. That and the offset are
  the two ways to give NPCs different schedules from one file.

A time no block holds leaves the NPC unscheduled (nothing changes). A
schedule is only features, so it works on every think call: plain, life,
compact, threads, GPU logits and the crowd budget. The block each row was
decided in comes back in `EktRoutineRow.block_id` on routine calls
(`EKT_NAME_BLOCK` names it). Lint: `schedule-overlap` (a block partly
hidden by an earlier one for the same styles), `schedule-gap` (hours no
block holds, per style). Up to 32 blocks.

### Needs: hunger, energy, company

```text
need hunger decay 0.02 satisfied_by eat 0.25
need energy decay 0.01 satisfied_by sleep 0.06 rest 0.02
need social decay 0.015 satisfied_by talk 0.1

action eat
  feature food_near 0.5
  need hunger 5.0 curve logistic mid=0.4 k=10
action talk
  feature friends_near 1.0
  feature need.social 3.0
```

`need <name> decay <d> [satisfied_by <verb> <amount> ...]` (in the
header, before the first action) declares a need the NPC carries from
pulse to pulse, The Sims / RimWorld style. Its value is an **urgency**
from 0 (satisfied) to 1 (desperate), so a fresh NPC starts content. Every
pulse the NPC is decided, the value rises by `decay`, and falls by the
chosen verb's `satisfied_by` amount: exactly `min(1, max(0, (value +
decay) - amount))` in 32-bit floats, after the row was scored with the old
value. A villager who eats every pulse goes from hungry to full in a few
pulses, then something else wins.

An action reads a need with `need <name> <weight> [curve <kind> ...]`, or
in the feature form `feature need.<name> <weight> [curve ...]` (the same
line; use it when you think of needs as features): `weight *
curve(value)` is added to the action's score (under considerations, to the
bounded score). The curves are the ones of section 2: a logistic makes
"eat when hunger passes 0.4" a switch rather than a slope.

Where the values live: in the game's `EktRoutineRow.needs[0..8]`, by need
id in declaration order (`EKT_NAME_NEED`), next to the NPC's decision. The
game sends them back every pulse (`ekt_thinker_think_routine`) and saves
them with the NPC, so a save game, a replay and a hot-swap see exactly the
same needs; the engine keeps nothing between calls. A plain think call
reads every need as 0. Keep the need order when you hot-swap a brain.
Lint: `need-unsatisfied` (no `satisfied_by`: it only climbs to 1),
`need-unread` (no action reads it), `routine-only`. Up to 8 needs, 256 need
lines.

### Orders: commander, squad leader, members

```text
action order_fall_back
  feature enemy_strength 2.5
  feature own_strength -2.0
  issue fall_back priority 5 expires 8

when order = attack_point bias advance 1.5; bias shoot 0.5; bias order_attack 2.5
when order = fall_back legal retreat, take_cover, order_fall_back; bias retreat 1.0; bias order_fall_back 3.0
when order = none bias hold 0.5
ignore_orders when threat > 0.8 cost 2.5
```

- `issue <order> [priority <p>] [expires <n>]` inside an action: when that
  action wins for an NPC that leads a group, the order goes to that group
  (default `priority 0`, `expires 1`). Orders are matched **by name**
  across brains, so a commander's brain and a rifleman's brain only need
  to spell `fall_back` the same way (`lint_orders` checks a set of brains:
  `order-unread`, `order-never-issued`).
- `when order = <name> <clauses>`: what a member does while that order is
  active for its group: `legal ...` and `bias <verb> <n>`, as in a block.
  `when order = none` applies while no order is active.
- `ignore_orders when <condition> [and ...] cost <c>`: a member for which
  the conditions hold (a feature `<`, `<=`, `>`, `>=` a number, or
  `interrupt`) may break orders: the order's `legal` list stops binding,
  and every verb it would have left out pays `c` instead. Under direct fire
  a rifleman ordered back may still shoot, if shooting is worth more than
  the cost. Its biases still apply.

The hierarchy is in the game's rows, not in the file: each NPC's
`EktRoutineRow` names the group whose orders it follows (`group_id`) and
the group it commands (`lead_group_id`). One file plays every rank:

| NPC | `group_id` | `lead_group_id` | legal verbs |
|---|---|---|---|
| commander | none | 0 | everything |
| squad leader *k* | 0 | 1 + *k* | everything |
| member of squad *k* | 1 + *k* | none | no `order_*` verbs |

**Timing: one pulse per rank.** An order issued at pulse P is active for
pulses P+1 to P+`expires`. Nothing issued in a call changes a decision of
that same call, so it does not matter in which order the rows are listed,
how a crowd budget splits them, or whether a leader and its members are in
the same batch: the commander orders at pulse 6, the leaders relay at 7,
the members fall back at 8 (`tests/golden/company-orders.ekreplay`). That
delay is the radio call; a leader that keeps choosing the same verb keeps
its order alive.

**Several orders for one group.** The board keeps one order per group.
In a call, the issuer of the group's current order may always replace it
(a leader can call off its own attack); another issuer's order takes the
group only if the current one has expired or the new one ranks higher:
higher `priority` first, then the lower issuer `npc_id`. Ties never
depend on row order. So `fall_back priority 5` from anyone overrides
`attack_point priority 1`, and two leaders fighting over one squad give
the same answer on every machine. Each member's `EktRoutineRow` reports
the order it read (`order_code`, `order_issuer`, `order_ignored`) and each
leader's what it posted (`issued_code`).

## 12. Composition: 30 roles, not 30 copies

```text
include sample_role.brain
const PATIENCE = 4

override action hold_cover
  bias 1.5                      # prefers to stay put
  keep_bonus 1.0

override action flank
  feature cover_dist 3.0        # repositions to cover far more readily
  min_commit $PATIENCE          # and finishes the move
```

`include base.brain` pastes another file's lines (path relative to the
including file), `const AGGRO = 1.5` names a number used as `$AGGRO`, and
`override action flank` changes an action declared earlier: a line with the
same key (`bias`, `feature cover_dist`, `target threat`, `min_commit`, ...)
replaces the old one, a new key is added. `examples/sniper.brain` is
the sample rifleman with three actions changed. Errors inside an included
file name that file and line. Includes need a file on disk (loading by
path); `const` and `override` also work on text. An include must name a
file in the folder of the brain being loaded or below it (`include
shared/base.brain` works): absolute paths and paths that lead above that
folder (`../`, or a link pointing outside) are refused with a line error, so
a brain shipped by a mod cannot read other files on the player's machine.
Put a family's base brain next to its roles.

## 13. Errors, lint and "why did it do that?"

**Errors name the line.** A file that does not load says why, in plain
words: `brain line 29: unknown feature 'mana'`,
`brain line 42: unknown curve 'logistc'`. The game's checker call returns
this message without loading anything, so a build step or an editor can run
it on save. An unlabeled `weights = [...]` block and a binary blob given as a
text file are refused.

**Lint** lists what loads fine but may not do what it looks like, one
`code: message` line each. It never refuses a brain; the game calls it once
at load and logs what it says:

| code | meaning |
|---|---|
| `life-only` | a note, not a fault: the brain has `remember` lines or `goal` blocks, which only a think call given a life table reads (`ekt_think` with `life`); a call without one ignores them |
| `unread-feature` | a feature is declared but no line weighs it |
| `unread-target-feature` | the same for a target feature |
| `unused-event` | an event no `remember` line uses |
| `squad-only` | a note: token, role and target hysteresis lines, which only the squad call reads |
| `routine-only` | a note: needs and orders, which only routine calls read; a plain call reads every need as 0 and no order |
| `unused-token` / `unused-role` | a pool no `needs_token` names / a role no `role_bias` or `only_role` names |
| `token-on-supervisor` / `role-limited-supervisor` | `safe_action` or `survive_action` needs a token or is limited to roles |
| `no-default-role` / `unreachable-role` | every role has a `max` / a role after the catch-all role |
| `idle-style` | a style, or a line of it, that sets the default's value |
| `twin-actions` | two verbs with identical lines: they split one verb's probability, or under considerations the later never wins |
| `idle-variety` | `variety` under considerations with `temperature = 0` |
| `unreachable-mode` | a mode no transition from the initial mode (or a mode it can reach) leads to |
| `mode-no-legal` | every verb a mode allows is `never-legal` |
| `mode-no-exit` | a mode no transition leaves: once an NPC enters it, it stays |
| `min-stay-exit` | a `min_stay` only interrupt transitions leave, or longer than an exit's `after` |
| `idle-mode-bias` | a mode biases a verb its `legal` line leaves out, so the bias changes nothing |
| `unreachable-want` | a `plan auto` goal wants a fact value no action's `eff` makes: the planner finds a plan only while the game already reports it |
| `impossible-pre` | an action's `pre` needs a fact value no `eff` makes, so the planner can use it only while the game reports that value; or a `pre` on an action without `eff`, which the planner never uses |
| `fact-never-set` | a fact no `eff` line sets or clears: only the game changes it (or, if nothing reads it, it is unused) |

A message about a line starts with it, like a load error (`line 12: ...`,
or `line 3 (base.brain line 12): ...` for an included file).

**Declared ranges** make lint check what the numbers mean. In the header,
after `features =` / `target_features =`:

```text
range hp_ratio 0 1           # what the game sends for this feature
range cover_dist 0 6
target_range distance 0 50
```

They change no decision (and are kept by the text form only; a binary brain
has none). With them lint also reports:

| code | meaning |
|---|---|
| `never-legal` | a verb vetoed in every situation (a `consider` curve that is 0 over the whole range; under considerations, `weight 0` in every style). Not even the supervisor can play it |
| `never-wins` | a verb whose best score over the ranges is below another verb's worst in every style, so it loses whenever both are legal (with `variety = N`, below N others). Goal, memory and switch terms are counted at their extremes; `safe_action` and `survive_action` are exempt |
| `curve-range` | a curve set outside its feature's range: `step` always 0 or 1, a `logistic` midpoint outside, a `clamp` that clamps nothing, `points` breakpoints the feature never reaches, a constant curve |
| `saturating-weights` | (utility) a verb whose score spans more than 20 over the ranges; past a gap of about 10 the softmax gives one verb ~100%, so `confidence_threshold`, `variety` and the score bars stop telling verbs apart |
| `mode-condition-range` | a transition condition that is always or never true over its feature's declared range |

A feature without a range may take any value, except where a curve bounds
it, so the checks only conclude what is certain.

**Explain a row.** The game (or a debug tool) can ask, for one NPC: per verb
the bias, every feature or curve term (value x weight), the best target's
term, the goal and `remember` terms, the switch cost or keep bonus, the
`consider` factor, any `min_commit` / `cooldown` veto, the score they add up
to and the engine's probability, plus the decision and the supervisor's
reason. It runs the real decision code on that row, so the probability and
decision are exactly the engine's. **Score bars** give every verb's chance
behind a row of the last call, so a viewer can draw why one verb won.

**Traces.** For sampled NPCs the engine records the feature that moved the
score most against the runner-up (or "its bias" when the bias decided) and
the supervisor's reason.

**Replays.** A recorded session (`.ekreplay`) re-decides bit for bit on any
machine, so "the soldier ran away for no reason" from a player's PC is a
file you can open and step through. A changed weight shows up as the first
differing row. The separate, commercial Fatelock Workbench is a decision viewer
over these files, and runs designers' rules (`.checks`) as pass/fail tests
in CI.

## 14. Limits at a glance

| what | limit |
|---|---|
| targets per NPC | 32, each with up to 4 target features |
| waypoints per NPC | 8 |
| legal verbs per NPC | 64 |
| curves (incl. `times` columns) | 64 |
| `consider` lines | 256 |
| events / `remember` lines | 64 / 256 |
| plan steps | `plan_len`, 1 to 8 (default 4) |
| memory per resident | last 8 events |
| `min_commit` / `cooldown` | 0 to 1,000,000 pulses |
| modes / transitions / conditions per transition | 32 / 256 / 8 |
| token pools / roles | 16 / 16 (a pool's or role's `max`: 1 to 1,000,000) |
| schedule blocks / needs / need lines / `when order` lines | 32 / 8 / 256 / 64 |
| order `priority` / `expires` | 0 to 1,000,000 / 1 to 1,000,000 pulses |
| planner facts / actions with `eff` / `cost_feature` lines | 64 / 64 / 256 |
| planner search | `plan_len` steps (1 to 8), `plan_nodes` expansions (1 to 1,024, default 256) |

A text brain compiles to one linear layer. The experimental GPU path uses
only features and the legal mask: it does not apply `target_features`,
`target` weights, `switch_cost`, `keep_bonus`, `consider`, timing or
`remember` lines, so a role that uses those runs on the CPU path (the
default). See [integration.md](integration.md#experimental-gpu-and-helper-process).
