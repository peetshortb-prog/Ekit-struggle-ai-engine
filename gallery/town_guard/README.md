# Town guard

Patrol, investigate a noise, chase an intruder, search where they were last seen, return to post, ring the bell. Reacts to perception events with fading memory.

Files: `town_guard.brain`, `town_guard.adapter`. **Life path.** Uses goals or memory, so decide with `ekt_thinker_think_life` and a resident table (`ekt_life_create`). The lint's `life-only` note on this brain is expected.

## Verbs

| verb | what it does |
|---|---|
| `patrol` | walk the route (waypoints = route points); the **safe action** |
| `investigate` | go to the noise; `remember heard_noise ... fade`, `min_commit 3` |
| `chase` | run after the most visible, closest intruder; vetoed when badly hurt |
| `return_to_post` | walk back once things are quiet |
| `raise_alarm` | ring the bell; `cooldown 20` |
| `call_for_help` | shout for backup; the **survive action** |

Pass the verbs your game can perform this pulse as the legal list; a verb the game leaves out never wins.

## Game fields (adapter)

| game field | feature | units |
|---|---|---|
| `noise_level` | `suspicion` | 0..1 |
| `intruder_vis` | `intruder_seen` | 0..1 visibility |
| `dist_from_route` | `off_post` | 50 m = far |
| `health` | `hp_ratio` | 100 hp |
| `town_alarm` | `alarm` | 0/1 |
| `guard_vigilance` | `vigilance` | per-guard parameter (`times`) |

Every feature is 0..1 after the adapter; change `scale=` to fit your game's units, and send `NaN` for a field you lack (its `default=` is used).

Targets: intruders: `distance` (0..1), `visibility` (0..1).

## Tuning

Events to push with `ekt_life_push_event`: `heard_noise`, `saw_intruder`, `lost_sight`, `ally_called`. Vigilance 0..1 per guard plays the whole watch from one file.

Licence: MIT OR Apache-2.0, like the engine.
