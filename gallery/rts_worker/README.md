# RTS worker

Gathers, carries cargo home, builds what the player ordered, and runs when raided. One brain for every worker of a faction.

Files: `rts_worker.brain`, `rts_worker.adapter`. **Plain think path.** Works with `ekt_thinker_think_cpu`, `ekt_thinker_think_compact` and the budgeted crowd; no resident table needed.

## Verbs

| verb | what it does |
|---|---|
| `gather` | mine or harvest the best nominated node (richer and nearer first); vetoed with a full bag |
| `return_cargo` | carry the load to the drop-off; logistic on cargo, keeps walking once started |
| `build` | work an ordered build site; `min_commit 4` so a scaffold is not abandoned |
| `idle` | stand by; the **safe action** (low confidence) |
| `flee` | run to the town hall; the **survive action** (interrupt) and the answer to a raid |

Pass the verbs your game can perform this pulse as the legal list; a verb the game leaves out never wins.

## Game fields (adapter)

| game field | feature | units |
|---|---|---|
| `carried_units` | `cargo` | 10 units = full |
| `node_closeness` | `node_near` | 1 adjacent, 0 none in leash |
| `has_build_order` | `build_order` | 0/1 |
| `enemy_pressure` | `threat` | 0 calm .. 1 raided |
| `health` | `hp_ratio` | 50 hp |
| `dropoff_closeness` | `dropoff_near` | 1 next to it |

Every feature is 0..1 after the adapter; change `scale=` to fit your game's units, and send `NaN` for a field you lack (its `default=` is used).

Targets: resource nodes and build sites: `distance` (0..1 of the leash), `value` (richness).

## Tuning

Raise `return_cargo`'s `mid` to make workers fill up more before walking home; lower `flee`'s `mid` for timid workers.

Licence: MIT OR Apache-2.0, like the engine.
