# Faction ruler

An AI player on the strategy pulse: expand, defend (fortify, muster), trade, ally; a long-term strategy goal with a plan, and a war interrupt.

Files: `faction_ruler.brain`, `faction_ruler.adapter`. **Life path.** Uses goals or memory, so decide with `ekt_thinker_think_life` and a resident table (`ekt_life_create`). The lint's `life-only` note on this brain is expected.

## Verbs

| verb | what it does |
|---|---|
| `expand` | settle or claim free land; vetoed with none left |
| `fortify` | build border defences; `cooldown 2` |
| `muster` | raise armies; vetoed when bankrupt |
| `open_trade` | open a route with a friendly, near, strong partner |
| `send_envoy` | court the undecided (a `points` curve on relation) |
| `sign_alliance` | ally with a real friend (step curve); `cooldown 10` |
| `wait` | bank the turn; the **safe action** |
| `sue_for_peace` | end a losing war; the **survive action** |

Pass the verbs your game can perform this pulse as the legal list; a verb the game leaves out never wins.

## Game fields (adapter)

| game field | feature | units |
|---|---|---|
| `gold_ratio` | `treasury` | 0..1 |
| `army_ratio` | `army` | 0..1 of the strongest |
| `border_threat` | `threat` | 0..1 |
| `free_tiles` | `free_land` | 100 tiles |
| `trade_routes` | `partners` | 5 routes |
| `stability` | `stability` | 0..1 |

Every feature is 0..1 after the adapter; change `scale=` to fit your game's units, and send `NaN` for a field you lack (its `default=` is used).

Targets: other factions: `relation` (0 hostile .. 1 friendly), `power` (0..1 relative), `proximity` (0..1).

## Tuning

Goals `grow`, `secure_borders`, `prosper`, `coalition` and the interrupt goal `survive`. Run with fixed rows (`ekt_crowd_set_fixed_rows`) so lockstep clients decide the same turn.

Licence: MIT OR Apache-2.0, like the engine.
