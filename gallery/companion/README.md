# Companion follower

Stays close, helps in a fight, heals the player when it matters, loots only when it is safe; three player-picked stances in one file.

Files: `companion.brain`, `companion.adapter`. **Plain think path.** Works with `ekt_thinker_think_cpu`, `ekt_thinker_think_compact` and the budgeted crowd; no resident table needed.

## Verbs

| verb | what it does |
|---|---|
| `follow` | stay at the player's side; the **safe action** |
| `assist_attack` | attack whoever threatens the player most |
| `guard_player` | step in front of a hurt player (`times loyalty`) |
| `heal_player` | heal; vetoed above 75% player health, `cooldown 6` |
| `loot` | pick up items; vetoed in combat |
| `wait_here` | hold position when told to |
| `retreat` | back off to recover; the **survive action** |

Pass the verbs your game can perform this pulse as the legal list; a verb the game leaves out never wins.

## Game fields (adapter)

| game field | feature | units |
|---|---|---|
| `metres_to_player` | `player_far` | 20 m = far |
| `player_health` | `player_hp` | 100 hp |
| `health` | `own_hp` | 100 hp |
| `combat` | `in_combat` | 0/1 |
| `loot_closeness` | `loot_near` | 0..1 |
| `wait_order` | `told_to_wait` | 0/1 |
| `loyalty` | `loyalty` | per-companion parameter (`times`) |

Every feature is 0..1 after the adapter; change `scale=` to fit your game's units, and send `NaN` for a field you lack (its `default=` is used).

Targets: enemies near the player: `threat_to_player` (0..1), `distance` (0..1).

## Tuning

Stances are styles: `balanced` (default), `defensive`, `aggressive`; send the player's menu choice as `style_id`.

Licence: MIT OR Apache-2.0, like the engine.
