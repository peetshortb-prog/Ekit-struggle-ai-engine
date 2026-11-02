# Villager / shopkeeper

A daily routine carried by goals: open the shop, serve and restock, lunch, walk home and sleep; an alarm sends everyone indoors and the day resumes after.

Files: `villager.brain`, `villager.adapter`. **Life path.** Uses goals or memory, so decide with `ekt_thinker_think_life` and a resident table (`ekt_life_create`). The lint's `life-only` note on this brain is expected.

## Verbs

| verb | what it does |
|---|---|
| `open_shop` | open in the morning; vetoed once open |
| `serve_customer` | serve the least patient customer; vetoed with nobody there |
| `restock` | fetch goods when the shelves run low |
| `eat` | have a meal; `cooldown 8` |
| `walk_home` | go home in the evening (waypoints: the route home) |
| `sleep` | sleep; `keep_bonus` so it does not wake for nothing |
| `chat` | chat with a neighbour |
| `idle` | stand about; the **safe action** |
| `hide` | run indoors; the **survive action** (raid, fire) |

Pass the verbs your game can perform this pulse as the legal list; a verb the game leaves out never wins.

## Game fields (adapter)

| game field | feature | units |
|---|---|---|
| `sun` | `daylight` | 0 midnight .. 1 noon |
| `hunger` | `hunger` | 0..100 |
| `tiredness` | `fatigue` | 0..100 |
| `queue_length` | `customers` | 5 = busy |
| `shelf_fill` | `stock` | 0..1 |
| `is_open` | `shop_open` | 0/1 |

Every feature is 0..1 after the adapter; change `scale=` to fit your game's units, and send `NaN` for a field you lack (its `default=` is used).

Targets: customers: `patience` (0..1), `distance` (0..1).

## Tuning

Goals `work_day`, `lunch_break`, `night_rest` and the interrupt goal `take_shelter`. The plan lines are the routine; change them, not the action weights, to change the day.

Licence: MIT OR Apache-2.0, like the engine.
