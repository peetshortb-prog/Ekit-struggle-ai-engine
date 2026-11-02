# Wildlife (herd prey)

Graze, drink, wander, rest, close in on the herd, bolt from predators. `variety = 2` so a herd does not move as one.

Files: `wildlife.brain`, `wildlife.adapter`. **Plain think path.** Works with `ekt_thinker_think_cpu`, `ekt_thinker_think_compact` and the budgeted crowd; no resident table needed.

## Verbs

| verb | what it does |
|---|---|
| `graze` | eat the best nominated patch |
| `drink` | drink (risky when predators are about) |
| `wander` | drift about; `cooldown 2` |
| `herd_up` | close in on the herd when strayed or scared |
| `rest` | lie down; the **safe action** |
| `flee` | bolt; the **survive action**, and a steep logistic on scent `times skittish` |

Pass the verbs your game can perform this pulse as the legal list; a verb the game leaves out never wins.

## Game fields (adapter)

| game field | feature | units |
|---|---|---|
| `hunger` | `hunger` | 0..100 |
| `thirst` | `thirst` | 0..100 |
| `predator_scent` | `scent` | 0..1 |
| `herd_distance` | `herd_far` | 50 m = far |
| `tiredness` | `fatigue` | 0..100 |
| `temperament` | `skittish` | per-animal parameter (`times`) |

Every feature is 0..1 after the adapter; change `scale=` to fit your game's units, and send `NaN` for a field you lack (its `default=` is used).

Targets: grass or water patches: `quality` (0..1), `distance` (0..1).

## Tuning

Send a `variety_seed` that changes per pulse (a hash of the match seed and the pulse) for natural variation; send 0 to always take the best verb.

Licence: MIT OR Apache-2.0, like the engine.
