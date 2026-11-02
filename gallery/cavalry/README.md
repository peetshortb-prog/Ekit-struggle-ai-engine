# Cavalry

Charges isolated, unbraced targets down a clear lane, never into pikes, waits for the horses to recover, and wheels away out of a melee.

Files: `cavalry.brain`, `cavalry.adapter`. **Plain think path.** Works with `ekt_thinker_think_cpu`, `ekt_thinker_think_compact` and the budgeted crowd; no resident table needed.

## Verbs

| verb | what it does |
|---|---|
| `charge` | commit to a charge; vetoed with pikes ahead or blown horses, `min_commit 2`, `cooldown 6` |
| `flank_ride` | swing wide toward an exposed flank |
| `skirmish` | harass at range |
| `wheel_away` | disengage from a melee and re-form |
| `hold_formation` | wait; the **safe action** |
| `rout` | break and ride off; the **survive action** (morale break) |

Pass the verbs your game can perform this pulse as the legal list; a verb the game leaves out never wins.

## Game fields (adapter)

| game field | feature | units |
|---|---|---|
| `unit_strength` | `hp_ratio` | 100 = full unit |
| `horse_stamina` | `stamina` | 100 = fresh |
| `lane_clearance` | `lane_clear` | 1 = clear run |
| `pikes_in_lane` | `spears_ahead` | 1 = braced pikes |
| `flank_exposure` | `flank_open` | 0..1 |
| `engaged` | `in_melee` | 0..1 |

Every feature is 0..1 after the adapter; change `scale=` to fit your game's units, and send `NaN` for a field you lack (its `default=` is used).

Targets: enemy units: `distance` (0..1), `braced` (0/1), `isolation` (0..1).

## Tuning

`const CHARGE` sets how eager the whole cavalry is; the charge `cooldown` sets the rhythm of a cavalry battle.

Licence: MIT OR Apache-2.0, like the engine.
