# Which features for which NPC

Fatelock has a lot of brain lines. Most NPCs need a handful of them. This page
says, for thirteen common kinds of NPC, which ones to reach for, what the
game has to sense and send in, what the game has to do with the decision,
which `.checks` rules prove the NPC behaves, and which file to start from.

The split is the same for every type. **Fatelock chooses**: a verb, the target
it is aimed at and the waypoint it moves to, once per pulse. **The game
does everything else**: it senses the world, fills the rows, lists the
legal verbs, and then moves, animates, paths and plays sounds for the verb
it gets back. A verb is an order the game carries out with its own
systems. Fatelock never moves a character.

Read the [designer guide](designer-guide.md) for what each brain line
means and the [integration guide](integration.md) for the calls. Features
from open pull requests are marked **coming in PR #N**: their files exist
only on that branch, so they are given as paths, not links, until it
merges.

## The matrix

✓ = use it for this type, *opt* = useful in some games, — = not needed.

| NPC type | curves | `consider` | commitment | styles | per-NPC params | `variety` | life | considerations scoring | modes | perception | squad (#85) | schedules, needs, orders (#86) | planner (#87) | census (#91) | budgets, followers |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [Guard (stealth)](#guard-stealth) | ✓ | ✓ | ✓ | opt | opt | opt | opt | opt | ✓ | ✓ | opt | opt | opt | opt | opt |
| [Soldier (squad shooter)](#soldier-squad-shooter) | ✓ | ✓ | ✓ | ✓ | opt | ✓ | opt | opt | opt | opt | ✓ | opt | — | opt | opt |
| [Squad leader / commander](#squad-leader--commander) | ✓ | ✓ | ✓ | opt | opt | — | opt | opt | opt | — | ✓ | ✓ | — | — | — |
| [Companion](#companion) | ✓ | ✓ | ✓ | ✓ | ✓ | — | ✓ | opt | opt | ✓ | — | — | opt | — | — |
| [Villager / townsperson](#villager--townsperson) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | opt | opt | opt | — | ✓ | opt | ✓ | ✓ |
| [Shopkeeper / service NPC](#shopkeeper--service-npc) | ✓ | ✓ | ✓ | opt | opt | — | opt | opt | opt | — | opt | ✓ | — | — | opt |
| [Crowd / pedestrian](#crowd--pedestrian) | ✓ | opt | ✓ | ✓ | ✓ | ✓ | — | opt | — | — | — | opt | — | ✓ | ✓ |
| [Boss / monster](#boss--monster) | ✓ | ✓ | ✓ | ✓ | — | opt | — | opt | opt | — | — | — | — | — | — |
| [Wildlife / animal](#wildlife--animal) | ✓ | opt | ✓ | opt | ✓ | ✓ | opt | opt | opt | opt | — | opt | — | ✓ | ✓ |
| [RTS unit](#rts-unit) | ✓ | ✓ | ✓ | ✓ | opt | opt | — | opt | opt | — | opt | opt | — | — | ✓ |
| [Faction / strategy AI](#faction--strategy-ai) | ✓ | ✓ | ✓ | opt | ✓ | opt | ✓ | opt | opt | — | — | opt | opt | opt | opt |
| [AI director](#ai-director) | opt | opt | ✓ | opt | — | — | — | opt | ✓ | — | — | — | — | — | — |
| [Rival / nemesis-style](#rival--nemesis-style) | † | † | † | † | † | † | † | † | † | † | † | † | † | † | † |

† Not mapped here: a rival system needs a patent review before it ships.
See [its section](#rival--nemesis-style).

What the columns mean, and where they are documented:

| column | lines | on main? |
|---|---|---|
| curves | `feature ... curve clamp / step / logistic / points` ([guide](designer-guide.md#response-curves)) | yes |
| `consider` | `consider <feature> curve ...`: vetoes and gates ([guide](designer-guide.md#consider-gates-vetoes)) | yes |
| commitment | `switch_cost`, `keep_bonus`, `min_commit`, `cooldown` ([guide](designer-guide.md#per-verb-commitment)) | yes |
| styles | `styles =`, `style <name>`, `interrupt_style` ([guide](designer-guide.md#6-playstyles)) | yes |
| per-NPC params | `feature ... times <param>` ([guide](designer-guide.md#per-npc-parameters-times)) | yes |
| `variety` | `variety = N` with a per-row seed ([guide](designer-guide.md#variety)) | yes |
| life | `goal`, `plan`, `events =`, `remember`, on the life path ([guide](designer-guide.md#7-goals-and-plans)) | yes; recording a life call is coming in PR #82 |
| considerations scoring | `scoring = considerations` ([guide](designer-guide.md#bounded-scoring-scoring--considerations)) | yes |
| modes | `modes =`, `transition`, `mode <name>` ([guide](designer-guide.md#9-modes-alert-levels-and-other-states)) | yes |
| perception | the `ekt_memory_*` helpers: vision, hearing, suspicion, last-known position ([perception.md](perception.md)) | yes |
| squad | `token`, `needs_token`, `role`, `only_role`, `role_bias`, `target_switch_cost` / `target_keep_bonus` / `target_min_commit` | coming in PR #85 |
| schedules, needs, orders | `schedule`, `block`, `need`, `issue`, `when order`, `ignore_orders` | coming in PR #86 |
| planner | `facts =`, `pre`, `eff`, `cost`, `want`, `plan auto` | coming in PR #87 |
| census | `.census` specs that generate per-NPC params, styles and names | coming in PR #91 |
| budgets, followers | the budgeted crowd, priorities, budget shares, squad followers ([integration](integration.md#5-budgets-and-crowds)) | yes |

Two more open pull requests matter to several types: the genre guides and
their starter brains (**coming in PR #88**, `docs/genres/` and
`examples/genres/`), and complete runnable samples: the AI director
(**coming in PR #89**) and a stealth guard, a companion and one soldier as
six personalities (**coming in PR #90**).

### Things that hold for every type

- **Supervisor first.** Every brain names a `safe_action` (where low
  confidence lands) and a `survive_action` (what the interrupt flag
  forces), two different verbs. Raise the interrupt when the NPC must react
  now: shot, grenade, ambush.
- **The verb clock.** `min_commit` and `cooldown` read two row fields the
  game keeps per NPC, `verb_age_pulses` and `prev_verb_id`. A game that
  does not send them gets no commitment timing. `switch_cost` and
  `keep_bonus` need only `last_verb_id`.
- **Plain or life path.** Curves, vetoes, commitment, styles, params,
  variety, modes and targets work on the plain call
  (`ekt_thinker_think_cpu`, `_compact`, the budgeted crowd). Goals, plans
  and `remember` are read only by `ekt_thinker_think_life` with a resident
  table; lint says `life-only` when a brain has them. Squad lines are read
  only by the squad call and needs and orders only by the routine call
  (both coming, see above).
- **Ids by name.** Look verbs, styles, goals and events up with
  `ekt_brain_*_id` at load, never by position.
- **Rules.** The `.checks` rules below are for `ekit-check`, part of the
  separate, commercial Fatelock Workbench: designers' rules run as pass/fail
  tests over recorded sessions, in CI. Every rule block on this page lints
  against the brain named next to it. For a life-path NPC, read
  `recorded` (what the NPC did in the session) rather than the re-decided
  verb until life replays land (PR #82): the Workbench re-decides a replay
  through the plain path, without goal and memory terms.

---

## Guard (stealth)

A guard that patrols, gets suspicious, searches, fights and gives up.

**The game senses and sends.** Raw world facts for the perception helpers
each pulse: the guard's position and facing, each target's position,
light and cover, `occluded` from the game's own raycast, noises with a
loudness and radius, damage taken. The helpers turn those into
`suspicion`, `seen`, `seen_player`, `last_seen_age`, `last_seen_dist`,
`heard_noise`, `searched_nearby` and per-target `threat` and
`familiarity`. Add the game's own: health, whether the alarm rings,
distance to the post. Send the mode words back each pulse (`mode_id`,
`mode_age_pulses` from `ekt_thinker_modes`) and the verb clock.

**The game does.** Walks the patrol route, turns the head for a look,
paths to the last-known spot or to the search waypoints the helpers
propose (`ekt_memory_fill_search`), plays the bark for `raise_alarm` and
tells the other guards (a noise or an event), runs the chase and the shot.
It marks searched spots (`EKT_PERCEIVE_SEARCHING`, or
`ekt_memory_mark_searched` for a locker it opened).

**Features and why.**

- **Modes** are the core: `unaware -> suspicious -> searching -> alert ->
  giving_up`, each with its own `legal` verbs, so the verb says the alert
  level. Different thresholds up and down (suspicious above 0.3, calm only
  below 0.1) and `after N pulses` on the calming transitions are the
  hysteresis that stops flicker; `min_stay` keeps "once alert, stay
  alert".
- **Perception** writes the senses as plain feature columns, the same on
  every machine. The engine never raycasts.
- **Curves** for thresholds ("seen above 0.6 means a sighting"),
  **`consider`** for hard rules (no shooting with nothing seen).
- **Commitment**: `min_commit` on `search` and `investigate` so a search
  is carried through; a long `cooldown` on `raise_alarm`.
- *Optional:* `remember` of events (a heard noise, a lost sighting, an ally
  calling) on the life path, as the gallery's town guard does; a per-NPC
  `times vigilance`; a `schedule` for guard shifts (PR #86); tokens so only
  one guard investigates a noise (PR #85); the planner for immersive-sim
  guards with errands (PR #87).

**Rules that prove it** (from the stealth sample, PR #90; they lint
against its `guard.brain`):

```text
check alarm_after_clear_sighting
  within 6 pulses after seen >= 0.6 expect raise_alarm or alarm >= 1

check no_unaware_suspicious_flicker
  at most 1 times in 20 pulses: verb in patrol, idle_look <-> verb in investigate, look_toward

check searchers_reach_last_known
  within 40 pulses after search expect last_seen_dist <= 2 or verb in raise_alarm, chase, shoot

check searches_end
  never search for more than 120 pulses
```

A `.checks` `where` does not read a brain's mode; read the level from the
verbs each mode allows, or from the features that drive the transitions.

**Start from.** [`examples/stealth_guard_modes.brain`](../examples/stealth_guard_modes.brain)
(modes alone), [`examples/stealth_guard_perception.brain`](../examples/stealth_guard_perception.brain)
with its adapter (modes driven by the helpers),
[`gallery/town_guard/`](../gallery/town_guard/) (life path, memory). The
complete stealth sample with a level, a replay and `stealth.checks` is
coming in PR #90 (`examples/samples/stealth/`, `docs/samples.md`); the
stealth genre guide in PR #88 (`docs/genres/stealth.md`,
`examples/genres/stealth.brain`).

## Soldier (squad shooter)

A rifleman in cover: suppresses, advances, flanks, reloads, retreats.

**The game senses and sends.** Health, ammo, cover within reach, how
exposed the soldier is, incoming fire, squad cohesion, objective progress.
Per target (up to 32): distance, exposure, threat, whether a flank is open.
Up to 8 waypoints (cover spots) with a cost. The legal list (no `reload`
on a full magazine). The verb clock, a style id, and a non-zero
`variety_seed` per row. The interrupt flag when hit.

**The game does.** Moves to the chosen cover waypoint, plays the reload,
aims and fires at the chosen target, runs the flank path.

**Features and why.**

- **Curves** for fear (`threat 8.0 curve logistic mid=0.7 k=8`: kicks in,
  then saturates) and **`consider` vetoes** for "never advance with no
  ammo".
- **Commitment**: `min_commit` on `flank` and `reload` (never cut short),
  a `cooldown` on `flank`, `keep_bonus` on `take_cover` (once in cover,
  stay a little), a cheap per-verb `switch_cost` on `retreat`.
- **Styles** (`disciplined`, `reckless`) and `interrupt_style` for how the
  squad fights under fire.
- **`variety`** so six soldiers with the same numbers do not move as one.
- **Squad (coming in PR #85)**: `token attack_player max 2` so only two
  attack at once and the rest suppress; roles (leader, flankers, support);
  target hysteresis (`target_keep_bonus`, `target_min_commit`) so a
  soldier does not ping-pong between two enemies. These run in
  `ekt_thinker_think_squad`; the game stores one `EktSquadRow` per NPC
  and passes it back each pulse.
- *Optional:* per-NPC params (`times bravery`, `times caution`) for
  personalities; a census of 2,000 soldiers (PR #91); orders from a squad
  leader (PR #86); squad followers for extras that copy a leader for free.

**Rules that prove it** (squad-shooter genre guide, PR #88):

```text
check hurt_soldiers_do_not_attack
  where hp_ratio < 0.25
  expect attack <= 5%

check hit_soldiers_get_safe
  within 2 pulses after interrupt expect take_cover or retreat

check flanks_are_carried_through
  stays flank for at least 4 pulses once entered

check targets_are_stable
  at most 3 times in 20 pulses: target changes
```

"Never more than two attackers at once" is a count across soldiers in
one pulse, which a `.checks` rule does not express; the squad test in
PR #85 asserts it.

**Start from.** [`gallery/squad_soldier/`](../gallery/squad_soldier/),
[`examples/showcase_soldier.brain`](../examples/showcase_soldier.brain)
(every designer line), [`examples/considerations_soldier.brain`](../examples/considerations_soldier.brain)
(bounded scoring). Coming: `examples/squad_tokens.brain` (PR #85),
`gallery/personalities/` (one brain, six characters, PR #90),
`examples/census/soldiers.census` (PR #91), `docs/genres/squad-shooter.md`
and `examples/genres/pending/squad-shooter-tokens.brain` (PR #88).

## Squad leader / commander

An NPC that decides for a group: when to attack, when to fall back.

**The game senses and sends.** Side-level numbers as this NPC sees them:
own strength, enemy strength, fire on it, cover. With orders (PR #86),
each NPC's `EktRoutineRow` names the group whose orders it follows
(`group_id`) and the group it commands (`lead_group_id`); the game sets
these from its own chain of command. The legal list gives `order_*` verbs
to leaders only.

**The game does.** Plays the order (a radio bark, a hand signal) and moves
the leader like any soldier. The orders themselves travel inside Fatelock.

**Features and why.**

- **Orders (coming in PR #86)**: `issue fall_back priority 5 expires 8`
  on a leader's verb posts the order for its group; members read it with
  `when order = fall_back legal ...; bias ...`, and `ignore_orders when
  threat > 0.8 cost 2.5` lets a rifleman under direct fire break orders
  at a price. One file plays every rank. An order issued at pulse P is
  active from P+1, so a commander, its leaders and their members take one
  pulse per rank, whatever the order of the rows.
- **Roles (coming in PR #85)**: `role leader max 1 prefer leadership`
  picks the leader inside a squad, `only_role leader` limits a `command`
  verb to it, `role_switch_cost` stops the seat churning.
- **Commitment**: `keep_bonus` on an order verb keeps the order alive (a
  leader that keeps choosing the same verb keeps its order posted).
- *Optional:* goals with plans for a multi-step objective (life path).

**Rules that prove it** (written for this page; they lint against
`squad_orders.brain` from PR #86):

```text
check leaders_call_fall_back
  where enemy_strength > 0.8
  within 4 pulses after own_strength < 0.3 expect order_fall_back or retreat

check members_do_not_charge_when_outgunned
  where enemy_strength > 0.9
  where own_strength < 0.2
  expect advance <= 10%
```

That the order reaches every member one pulse per rank is asserted by the
golden replay `crates/ekit-core/tests/golden/company-orders.ekreplay` on PR #86.

**Start from.** Coming: `examples/squad_orders.brain` (commander, squad
leaders and members in one file, PR #86) and the leader role in
`examples/squad_tokens.brain` (PR #85).

## Companion

A follower who sticks with the player, helps in a fight, heals, and does
not steal the spotlight.

**The game senses and sends.** Distance to the player, the player's and
the companion's health, whether a fight is on, the player's commands as
features (`told_to_wait`), whether the player is finishing an enemy off
(`spotlight`), loot nearby, medkits left, a per-NPC `loyalty`. Per target:
threat to the player, distance, and `familiarity` and `threat` from the
perception helpers (so it follows the player, not a stranger). Events
pushed into memory with `ekt_life_push_event` (`player_hurt`, `ambush`,
`enemy_down`). The interrupt flag when an ambush opens.

**The game does.** Paths to the player, plays heals and attacks on the
chosen target, holds position on `wait_here`, keeps out of the player's
line of fire.

**Features and why.**

- **Life**: goals (`escort`, `patch_up`, `fight_back`) with short plans,
  and an `interrupt_goal` for an ambush; when it clears the old goal
  resumes with its progress, which reads as a person. `remember
  player_hurt 0.8 fade` makes a recent event count more than an old one.
- **Perception**: `target familiarity 2.0` aims follow and heal at the
  player, `target threat` aims attacks at whoever is dangerous.
- **`consider` vetoes** for hard rules: no healing a healthy player, no
  attack while the player takes the kill, no looting in combat.
- **Styles** for player-picked stances (balanced, defensive, aggressive);
  **`times loyalty`** for how close it sticks.
- **Commitment**: a `cooldown` on heals so it does not spam them.
- *Optional:* the planner (coming in PR #87) for short errands chosen at
  runtime ("the medkit is behind a locked door: open it, fetch it, come
  back, heal"): the game reports facts as a 64-bit word per resident
  (`ekt_life_set_facts`), actions carry `pre` / `eff` / `cost`, a goal
  `want`s facts with `plan auto`. Bounded by `plan_len` and `plan_nodes`,
  the same plan on every machine.

**Rules that prove it** (companion sample, PR #90; they read `recorded`
because a life call is not re-decided on main):

```text
check stays_with_the_player
  never player_dist > 0.4 for more than 20 pulses

check heals_the_hurt_player
  within 10 pulses after player_hp < 0.5 and medkits > 0.1 expect recorded = heal_player

check leaves_the_kills_to_the_player
  where player_finishing > 0.5
  where legal = attack
  where recorded = attack
  expect rows == 0
  min_rows 0

check takes_cover_in_an_ambush
  within 0 pulses after interrupt expect recorded = take_cover
```

**Start from.** [`gallery/companion/`](../gallery/companion/) (plain
path, stances), [`examples/companion_perception.brain`](../examples/companion_perception.brain)
(friends from threats). Coming: the companion sample with a level and a
replay (`examples/samples/companion/`, PR #90), `docs/genres/companions.md`
(PR #88), `examples/companion_planner.brain` (PR #87).

## Villager / townsperson

Someone with a day: sleeps, eats, works, chats, goes home, hides from
danger.

**The game senses and sends.** The hour (or a day phase), danger nearby,
friends nearby, food nearby, work waiting, and per-NPC traits
(`industry`, `sociability`, `curiosity`) from the character sheet or a
census. A style per NPC (`day_person`, `night_owl`). With needs
(PR #86), the `EktRoutineRow.needs` the engine returned last pulse; the
game saves them with the NPC.

**The game does.** Paths to the bed, the table, the workplace; plays the
eat, sleep and talk animations; pairs up two NPCs that both chose `talk`.

**Features and why.**

- **Schedules (coming in PR #86)**: `schedule day_hour period 24 offset
  schedule_offset` and `block 22..6 night legal sleep, rest, idle, flee`
  give a day in half-open blocks; a per-NPC offset makes a night
  watchman from the same file, and `for night_owl` gives one style its own
  block. A schedule is only features, so it works on every think call.
- **Needs (coming in PR #86)**: `need hunger decay 0.02 satisfied_by eat
  0.25` climbs every pulse and falls when the NPC eats; an action reads it
  with `need hunger 5.0 curve logistic mid=0.4 k=10`. Needs are read and
  updated by `ekt_thinker_think_routine`.
- **On main today**, the same day is goals with plans (`work_day`,
  `lunch_break`, `night_rest`) and an `interrupt_goal` for danger, on the
  life path, with the needs as game-computed features.
- **Per-NPC params and styles** for personality, **`variety`** so a
  village does not move in lockstep.
- **Budgets**: a prioritised crowd so villagers near the camera think
  often and far ones rarely, nobody starving.
- **Census (coming in PR #91)**: `examples/census/villagers.census` deals
  out 500 villagers' params, styles, archetypes (elder, child) and names
  from one seed, the same on every machine.

**Rules that prove it** (colony and life-sim genre guide, PR #88):

```text
check nobody_works_while_starving
  never work and hunger > 0.9 for more than 3 pulses

check everyone_eats
  every npc gets eat within 300 pulses

check colonists_flee_danger
  within 2 pulses after danger > 0.8 expect flee

check day_people_sleep_at_night
  where style = day_person
  where night >= 1
  where danger < 0.2
  expect sleep >= 50%
```

`every npc gets ... within` fails on the one villager who never eats, not
on the average.

**Start from.** [`gallery/villager/`](../gallery/villager/) (goals and
plans on main). Coming: `examples/villager_schedule.brain` (schedules and
needs, PR #86), `docs/genres/colony-life-sim.md` with
`examples/genres/colony-life-sim.brain` and
`examples/genres/pending/colony-life-sim-routine.brain` (PR #88),
`examples/census/villagers.census` (PR #91).

## Shopkeeper / service NPC

A shopkeeper, bartender, clerk or healer: opens, serves, restocks,
closes.

**The game senses and sends.** Daylight or the hour, customers waiting,
stock level, whether the shop is open, hunger and fatigue. Per target
(customers, up to 32): patience, distance. The legal list (no
`serve_customer` with nobody at the counter).

**The game does.** Opens the shop UI or plays the serve animation for the
chosen customer, walks to the store room, locks the door at closing.

**Features and why.**

- **`consider` vetoes**: no serving with an empty shelf, no restocking a
  full one.
- **Commitment**: `min_commit` on `restock` (finished, not dropped),
  `keep_bonus` on `sleep` (not woken for nothing), a `cooldown` on
  meals and chats, a global `switch_cost` so a served customer is not
  dropped for a slightly better one.
- **Targets**: `target patience` serves the customer about to leave
  first.
- **Opening hours**: a `schedule` block (coming in PR #86, `block 9..17
  open legal serve_customer, restock, ...`), or on main a goal with a plan
  on the life path (`work_day`) or a game feature `shop_open`.
- *Optional:* `scoring = considerations` when the role is mostly hard
  rules; a mode for open and closed; with several clerks, `token serve
  max 1 per_target` so two never serve one customer (PR #85).

**Rules that prove it** (written for this page; they lint against
`gallery/villager/villager.brain`, a life-path brain, so they read
`recorded`):

```text
check customers_are_served
  where shop_open >= 1
  within 5 pulses after customers > 0.5 expect recorded = serve_customer

check closed_at_night
  where daylight < 0.1
  where recorded = serve_customer
  expect rows == 0
  min_rows 0
```

**Start from.** [`gallery/villager/`](../gallery/villager/): its verbs
are a shopkeeper's day (`open_shop`, `serve_customer`, `restock`, `eat`,
`walk_home`, `sleep`, `chat`).

## Crowd / pedestrian

Thousands of ambient people who wander, run errands, shelter from rain,
stop to watch, flee danger.

**The game senses and sends.** Cheap facts per NPC: evening, rain,
something worth watching nearby (`spectacle`), danger, how crowded the
spot is, whether it has an errand, per-NPC `curiosity` and `nerve`. A
style per district (`calm`, `tense`) set by the game's own pacing. A
priority per NPC (in the camera, near combat). A non-zero `variety_seed`.

**The game does.** Streams NPCs in and out, owns level of detail, paths,
animates, and decides which NPCs are followers of which.

**Features and why.**

- **Budgets** are the core: `ekt_crowd_create_prioritized` and
  `ekt_thinker_think_budget` decide the most important rows that fit in
  the frame; the age term (`starvation_boost`) means a far NPC is reached
  within a bounded number of frames. `ekt_shares_*` splits one frame
  between crowd and combat brains. **Squad followers**: a family or a tour
  group costs one leader's decision.
- **`variety`** so a street does not move as one, replayable from the
  seed.
- **Per-NPC params** (`times curiosity`) and **styles** per district: one
  file plays a gawker and a passer-by.
- **Commitment**: `min_commit` on errands (not dropped for nothing), a
  `cooldown` on chatting, a cheap per-verb `switch_cost` on `flee`.
- **Census (coming in PR #91)** to generate the population.
- Avoid modes here unless needed: per-row modes are not returned after
  `ekt_thinker_think_budget` yet (decide a mode brain with plain calls).
  A time budget is not repeatable (which NPCs a frame reaches depends on
  the machine); for a recording, pick the frame's rows yourself or use
  fixed rows.

**Rules that prove it** (open-world crowds genre guide, PR #88):

```text
check crowds_flee_danger
  where style = calm
  within 3 pulses after danger > 0.8 expect flee

check errands_are_carried_through
  stays do_errand for at least 5 pulses once entered

check nobody_stares_forever
  never watch for more than 40 pulses
```

**Start from.** Coming: `docs/genres/open-world-crowds.md` and
`examples/genres/open-world-crowds.brain` (PR #88). The budgeted crowd
itself is in [integration.md](integration.md#5-budgets-and-crowds).

## Boss / monster

A boss with phases, telegraphed big moves and a rhythm the player can
learn.

**The game senses and sends.** Health, adds alive, how many players are
in melee range, how spread out they are, an enrage timer. Per target
(players): aggro, distance. A style per phase. The legal list (no
`charge` without a lane). The interrupt flag at a phase change or a
stagger.

**The game does.** Plays the wind-up animation (the tell), the hitboxes,
the summon, the arena events. It decides when the phase changes and sets
the style.

**Features and why.**

- **Commitment timing** is the rhythm: `min_commit 2` on a slam is the
  wind-up the player reads; a `cooldown` on every big move keeps the boss
  from spamming one.
- **Styles** as phases (`phase_one`, `phase_two`, `enraged`) and
  `interrupt_style` (here `enraged`) while the interrupt flag is up; each phase only lists what changes.
- **`consider` vetoes**: no summon while adds are up.
- **Targets**: `target aggro` turns it on the player doing the most
  damage; a curve on `distance` (`step` for a charge only at a far
  player, `clamp` for a slam) shapes who each move is aimed at. A global
  `switch_cost` keeps it from flipping moves on close scores.
- *Optional:* phases as **modes** with transitions on `hp_ratio` and
  `min_stay`, when the brain should own the phase change; `variety` for a
  less predictable move order that still replays.

**Rules that prove it** (written for this page; they lint against
`gallery/boss/boss.brain`):

```text
check slams_are_telegraphed
  stays slam for at least 2 pulses once entered

check no_summon_with_adds_up
  where adds_alive >= 0.5
  expect summon_adds == 0%

check summons_are_spaced
  at most 1 times in 12 pulses: summon_adds
```

**Start from.** [`gallery/boss/`](../gallery/boss/).

## Wildlife / animal

Herd animals that graze, drink, wander, bunch up and bolt.

**The game senses and sends.** Hunger, thirst, predator scent, distance
from the herd, fatigue, a per-NPC `skittish`. Per target (grazing spots,
water): quality, distance. The interrupt flag on a gunshot.

**The game does.** Moves and animates the animal; picks the herd leader
for followers.

**Features and why.**

- **`variety`** (`variety = 2`) so a herd does not graze in sync.
- **Per-NPC params**: `times skittish` on a logistic fear curve, so one
  animal bolts first and the herd follows.
- **Squad followers** and the **budgeted crowd**: most of a herd can copy
  one leader for free; far herds think rarely.
- **Commitment**: `keep_bonus` on resting, `cooldown` on wandering, a
  zero per-verb `switch_cost` on `flee` so bolting starts at once.
- *Optional:* needs (coming in PR #86) for hunger and thirst that the
  engine carries instead of the game; `remember` of a hunt on the life
  path; a calm and alarmed mode; hearing from the perception helpers;
  a census for the herd (PR #91).

**Rules that prove it** (written for this page; they lint against
`gallery/wildlife/wildlife.brain`):

```text
check prey_flees_predators
  within 2 pulses after scent > 0.8 expect flee

check no_grazing_in_danger
  never graze and scent > 0.9 for more than 1 pulses

check everyone_drinks
  every npc gets drink within 600 pulses
```

**Start from.** [`gallery/wildlife/`](../gallery/wildlife/).

## RTS unit

Thousands of units under player orders, simulated on every peer of a
lockstep match.

**The game senses and sends.** Health, enemy in range, outnumbered,
distance from the rally point, the player's standing order as a feature
(`ordered_attack`). Per target: distance, weakness, threat. A style per
unit for the stance the player picked (aggressive, defensive). The legal
list from the order (a hold order removes `attack_move`).

**The game does.** Pathing, formations, the attack itself. In lockstep,
every peer feeds the same rows in the same order each tick and compares
`ekt_decisions_hash`.

**Features and why.**

- **Budgets with fixed rows**: `ekt_crowd_set_fixed_rows` decides exactly
  N units per tick, independent of time, so every peer decides the same
  units. Squad followers for units in a formation.
- **Styles** for stances, **`consider` vetoes** for hard rules (no attack
  out of range: `consider enemy_near curve step at=0.05`), **commitment**
  so units do not dance at the edge of range (`min_commit 3` and a cheap
  `switch_cost` on `retreat`).
- **Determinism** is the point: see [lockstep.md](lockstep.md) and
  [determinism.md](determinism.md).
- *Optional:* target hysteresis and `per_target` tokens (PR #85) to keep
  focus fire stable or spread it; orders (PR #86) for the AI side's own
  chain of command.

**Rules that prove it** (RTS lockstep genre guide, PR #88):

```text
check hurt_outnumbered_units_retreat
  where hp_ratio < 0.2
  where outnumbered > 0.8
  expect retreat >= 70%

check no_retreat_attack_dance
  at most 2 times in 30 pulses: retreat <-> attack

check defensive_units_hold
  where style = defensive
  expect attack_move <= 5%
```

These test the brain; the match's determinism is tested by the per-tick
hash and the desync-check kit ([desync-check.md](desync-check.md)).

**Start from.** [`gallery/rts_worker/`](../gallery/rts_worker/),
[`gallery/archer/`](../gallery/archer/), [`gallery/cavalry/`](../gallery/cavalry/),
the lockstep demo [`examples/lockstep/`](../examples/lockstep/). Coming:
`docs/genres/rts-lockstep.md` and `examples/genres/rts-lockstep.brain`
(PR #88).

## Faction / strategy AI

A ruler or a faction deciding once a day or once a turn: expand, fortify,
trade, ally, sue for peace.

**The game senses and sends.** Treasury, army size, threat, free land,
trade partners, stability, and per-ruler traits as params. Per target
(other factions, up to 32): relation, relative power, proximity. The legal
moves for the day.

**The game does.** Carries out the move with its own economy and
diplomacy systems: raises the army, sends the envoy, signs the treaty.

**Features and why.**

- **Life**: goals with plans carry a long chain (envoy, gift, envoy,
  marriage, treaty) with `plan_len` up to 8, and goal `target` lines aim a
  goal at one court; an `interrupt_goal` handles a war, and the old plan
  resumes when it ends.
- **Per-NPC params** for ruler personality (ambition, caution).
- **Commitment**: a long `cooldown` on alliances, shorter ones on
  fortifying.
- **Fixed rows** so the daily pulse is repeatable.
- *Optional:* the planner (PR #87) when the chain must be found at runtime
  from facts; orders (PR #86) to command armies; a census of rulers
  (PR #91); a war and peace mode.

**Rules that prove it** (written for this page; they lint against
`gallery/faction_ruler/faction_ruler.brain`, a life-path brain):

```text
check threatened_rulers_do_not_expand
  where threat > 0.8
  where recorded = expand
  expect rows == 0
  min_rows 0

check threatened_rulers_arm
  within 3 pulses after threat > 0.8 expect recorded = muster or recorded = fortify or recorded = sue_for_peace
```

**Start from.** [`gallery/faction_ruler/`](../gallery/faction_ruler/),
[`examples/diplomat.brain`](../examples/diplomat.brain) (an eight-step
court plan).

## AI director

Not an NPC but one row that decides pacing for a level: build up, peak,
relax, reward (Left 4 Dead-style).

**The game senses and sends.** Level-wide aggregates, not one character's
view: the squad's intensity estimate, damage taken lately, enemies near,
survivors low on ammo, recent downs, seconds since the last peak, level
progress. One row per pulse.

**The game does.** Carries out the pacing order with its own spawner and
item system: a trickle, a wave, a special, the horde, supplies, nothing.
It keeps the `since_peak` clock.

**Features and why.**

- **Modes** give the rhythm guarantees scores cannot: `build_up -> peak
  -> relax`, with `min_stay`, `after` and each mode's `legal` line, so a
  peak always comes round, is a burst, and relax has no spawn verb at all.
- **Commitment**: `min_commit` and `cooldown` on waves, specials and
  rewards. A `cooldown` reads only the verb before the current one, so
  space spawns with modes as well.

**Rules that prove it** (director sample, PR #89):

```text
check a_peak_comes_round
  every npc gets peak within 150 pulses

check peaks_do_not_drag
  never peak for more than 24 pulses

check peaks_are_spaced
  at most 1 times in 60 pulses: peak

check waves_are_committed
  stays spawn_wave for at least 2 pulses once entered
```

**Start from.** Coming in PR #89: `docs/samples-director.md` and
`examples/samples/director/` (brain, adapter, a seeded level and
`director.checks`). The open-world crowds guide (PR #88) shows a game-side
director feeding styles and features to a crowd.

## Rival / nemesis-style

An enemy that remembers the player, comes back changed and climbs a
hierarchy.

**Get a patent review before you ship one.** WB Games holds a US patent on
the Nemesis System of *Middle-earth: Shadow of Mordor* and *Shadow of
War* (US 10,926,179, granted February 2021, reported to run to about
2036). Its main claims are broad: the player interacts with one enemy
and, because of that, a *second* enemy changes. Dropping the hierarchy or
making it non-combat does not by itself avoid them. A rival system that
remembers encounters, promotes enemies and has them return may come close
to its claims, however it is built. Have a patent lawyer review your design against it
before shipping. This page does not map engine features to this type, and
this is not legal advice.

What Fatelock does and does not do here, plainly: it decides one pulse at a
time from the rows the game sends. Its per-NPC state is small and
fixed-size (a resident's goal, plan and last 8 events; the perception
table's recent stimuli and known characters) and it invents no
biography. Anything a rival "remembers" across encounters is the game's
data, in the game's save.

---

See also: the [brain gallery](../gallery/index.md),
[perception.md](perception.md), [when-not-to-use.md](when-not-to-use.md)
(where a behaviour tree or StateTree is the better tool).
