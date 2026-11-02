# Ranged archer

Holds a sweet-spot range, takes aimed shots at soft targets when screened, kites melee, finds high ground, draws a dagger when cornered.

Files: `archer.brain`, `archer.adapter`. **Plain think path.** Works with `ekt_thinker_think_cpu`, `ekt_thinker_think_compact` and the budgeted crowd; no resident table needed.

## Verbs

| verb | what it does |
|---|---|
| `volley` | quick shots; a `points` target curve rewards mid range |
| `aimed_shot` | slow strong shot at a soft target; vetoed with an enemy closing in |
| `kite` | step back from an approaching melee enemy; vetoed when cornered |
| `reposition` | move to a better firing spot; `cooldown 4` |
| `dagger` | melee when cornered |
| `hold` | wait for a shot; the **safe action** |
| `retreat` | run behind the line; the **survive action** |

Pass the verbs your game can perform this pulse as the legal list; a verb the game leaves out never wins.

## Game fields (adapter)

| game field | feature | units |
|---|---|---|
| `health` | `hp_ratio` | 40 hp |
| `arrows_left` | `arrows` | 20 arrows |
| `melee_closeness` | `enemy_close` | 1 = in its face |
| `elevation` | `high_ground` | 0..1 |
| `front_line_holds` | `screened` | 1 = allies in front |

Every feature is 0..1 after the adapter; change `scale=` to fit your game's units, and send `NaN` for a field you lack (its `default=` is used).

Targets: enemies in range: `distance` (0..1 of range), `armour`, `sight` (line of sight, 0/1).

## Tuning

Move the `volley` distance points to change the preferred range (a crossbow likes it closer).

Licence: MIT OR Apache-2.0, like the engine.
