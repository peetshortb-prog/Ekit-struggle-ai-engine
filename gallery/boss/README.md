# Boss with phases

Three fight phases as playstyles, cooldowns that give the fight a learnable rhythm, wind-ups that are never cancelled, and a stagger interrupt.

Files: `boss.brain`, `boss.adapter`. **Plain think path.** Works with `ekt_thinker_think_cpu`, `ekt_thinker_think_compact` and the budgeted crowd; no resident table needed.

## Verbs

| verb | what it does |
|---|---|
| `slam` | heavy hit on the top-aggro player in reach; `min_commit 2` (the tell) |
| `sweep` | wide swing at a melee crowd; `cooldown 4` |
| `charge` | rush a far player; `cooldown 6` |
| `barrage` | ranged volley at a spread party |
| `summon_adds` | call minions; vetoed while minions are up, `cooldown 12` |
| `roar` | buff and knock back; `cooldown 10` |
| `stalk` | circle and pick a target; the **safe action** |
| `recover` | regain its guard; the **survive action** (the stagger) |

Pass the verbs your game can perform this pulse as the legal list; a verb the game leaves out never wins.

## Game fields (adapter)

| game field | feature | units |
|---|---|---|
| `health_ratio` | `hp_ratio` | 0..1 |
| `minions_alive` | `adds_alive` | 8 = many |
| `players_melee` | `melee_crowd` | 4 players = crowd |
| `party_spread` | `spread` | 0..1 |
| `enrage_timer` | `enrage` | 0..1 |

Every feature is 0..1 after the adapter; change `scale=` to fit your game's units, and send `NaN` for a field you lack (its `default=` is used).

Targets: the players: `aggro` (threat table, 0..1), `distance` (0..1).

## Tuning

Send `style_id` by phase: `phase_one` above 66% health, `phase_two` above 33%, `enraged` below (also the `interrupt_style`). Cooldowns are the fight's rhythm; tune them first.

Licence: MIT OR Apache-2.0, like the engine.
