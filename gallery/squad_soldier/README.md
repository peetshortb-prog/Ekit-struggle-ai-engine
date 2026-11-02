# Squad soldier

A rifleman in a fire team: cover, suppress, push, flank, regroup, reload, retreat. Two playstyles in one file.

Files: `squad_soldier.brain`, `squad_soldier.adapter`. **Plain think path.** Works with `ekt_thinker_think_cpu`, `ekt_thinker_think_compact` and the budgeted crowd; no resident table needed.

## Verbs

| verb | what it does |
|---|---|
| `take_cover` | get behind the cheapest cover waypoint; the **safe action** |
| `suppress` | fire at the most exposed enemy; vetoed with an empty magazine |
| `advance` | push the objective; vetoed under 30% health |
| `flank` | work around the dug-in enemy; `min_commit 3`, `cooldown 5` |
| `regroup` | close up when the squad has spread out |
| `reload` | reload; rises as the magazine empties, `min_commit 2` |
| `retreat` | fall back; the **survive action** |

Pass the verbs your game can perform this pulse as the legal list; a verb the game leaves out never wins.

## Game fields (adapter)

| game field | feature | units |
|---|---|---|
| `health` | `hp_ratio` | 100 hp |
| `rounds_in_mag` | `ammo_ratio` | 30 rounds |
| `cover_score` | `cover_near` | 0..1 |
| `danger` | `threat` | 0..1 |
| `squad_close` | `cohesion` | 1 = squad together |
| `objective` | `objective` | 0..1 progress / pull |

Every feature is 0..1 after the adapter; change `scale=` to fit your game's units, and send `NaN` for a field you lack (its `default=` is used).

Targets: visible enemies: `distance` (0..1 of weapon range), `exposure` (1 = in the open).

## Tuning

Send `style_id` = `reckless` for conscripts; `const PUSH` sets how hard the whole squad drives at the objective.

Licence: MIT OR Apache-2.0, like the engine.
