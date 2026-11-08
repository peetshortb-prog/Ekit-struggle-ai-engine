# Samples: a stealth guard and a companion

Two complete NPCs, each in a small level you can run, read and change.
Every part a game would have is there: the brain and its adapter, the
game-side code that feeds them (positions, raycasts, noises, shots), a
recorded replay of a 90-second session, and the designer's rules as a
`.checks` file the Workbench runs in CI.

| sample | what it shows | run it |
|---|---|---|
| [Stealth guard](../examples/samples/stealth/) | alert levels as **modes** (unaware → suspicious → searching → alert → back to the post), every sense from the **perception** helpers (vision cone, light, walls as the game's raycast, hearing, suspicion, last-known position, searched spots) | `cargo run -p ekit-core --example stealth_sample` |
| [Companion](../examples/samples/companion/) | **goals with fixed plans** (escort, patch the player up, fight back, weather an ambush), **memory** of events (`remember player_hurt`, `ambush`, `enemy_down`), **familiarity** from perception (it follows the player, not a stranger) | `cargo run -p ekit-core --example companion_sample` |

And one showcase without a level: [gallery/personalities](../gallery/personalities/README.md),
one soldier brain played as six personalities through per-NPC parameters
and styles, with a test that measures each in the same battle.

Each sample's folder holds:

| file | what it is |
|---|---|
| `*.brain`, `*.adapter` | the role; start reading here |
| `level.rs` | the game's side: the map, the scripted path, what each NPC sees and hears, how a verb moves it |
| `main.rs` | plays the level, prints the story, judges the rules, writes the replay |
| `*.ekreplay` | the recorded session (replay format 7: every perceive call and every decision) |
| `*.checks` | the designer's rules for the Workbench: `ekit-check --checks stealth.checks stealth.ekreplay` |

Everything in a level is scripted from fixed numbers and a fixed seed; only
the NPCs decide. So a session is the same on every machine:
`crates/ekit-core/tests/samples.rs` plays both, judges every rule in Rust,
pins each session's digest, and re-reads the committed replays.

## The stealth guard

Three guards: two in a lit courtyard, one in a dark corridor. An intruder
sneaks along a dark lane behind the courtyard wall, knocks over a bottle,
freezes, creeps on, crosses the lit courtyard, runs for a locker in the
north-east room, hides there for 38 seconds and slips out.

`guard.brain` has five modes, and each mode allows its own verbs, so what a
guard does says which level it is at:

| mode | verbs | enters when |
|---|---|---|
| `unaware` | `patrol`, `idle_look` | the start; back at the post |
| `suspicious` | `investigate`, `look_toward` | suspicion >= 0.3 |
| `searching` | `search` | suspicion >= 0.65, or the alarm with a fresh lead, or the intruder lost while alert |
| `alert` | `raise_alarm`, `chase`, `shoot`, `flee` | a clear sighting (seen >= 0.6) |
| `returning` | `return_post` | the search came up empty |

Hysteresis keeps a guard on the edge from flickering: suspicious at 0.3,
calm again only below 0.1 and after 8 pulses in the mode. The memory's
decay does the rest.

What the level does (`level.rs`), per pulse:

1. Builds each guard's `PerceiveInput`: position, facing (from its last
   verb), and the intruder with `occluded` from the level's own raycast
   against its walls, `light` from the courtyard lamps. Noises: the
   intruder's footsteps (quiet sneaking, loud running), the bottle, and the
   radio call that tells every guard where the intruder was when one raises
   the alarm.
2. `perceive_recorded` (the call goes into the replay), then
   `write_features` fills the `perceive.*` columns, the level fills
   `health`, `alarm` and `post_m`, `write_target_features` the intruder's
   threat and `fill_search` the search waypoints.
3. One plain think call for the three guards, with each guard's mode sent
   back as the engine returned it (`mode_id`, `mode_age_pulses`).
4. Moves each guard by its verb: patrol its route, turn to look, walk to the
   last-known spot, run after the intruder, sweep the proposed search
   spots, walk back. Walls stop a guard (it slides along them).

What happens (`cargo run -p ekit-core --example stealth_sample`): the bottle
makes the nearest guard suspicious; it walks to the wall, finds nothing and
calms down 26 pulses later. Crossing the courtyard, the intruder is heard,
then seen by the east guard, which raises the alarm on the pulse it goes
alert; the radio sends the other two guards searching toward that spot,
and each goes alert when it sights the intruder itself. When the intruder
hides, the alert guards search the last-known spot, give up, walk back to
their posts and patrol again. The intruder leaves unseen.

`stealth.checks` (Workbench) and the test (Rust) hold the same rules:

| rule | `.checks` |
|---|---|
| a clear sighting raises the alarm within 6 pulses | `within 6 pulses after seen >= 0.6 expect raise_alarm or alarm >= 1` |
| no unaware ↔ suspicious flicker | `at most 1 times in 20 pulses: verb in patrol, idle_look <-> verb in investigate, look_toward` |
| searchers reach the last-known spot (2 m) within 40 pulses | `within 40 pulses after search expect last_seen_dist <= 2 or verb in raise_alarm, chase, shoot` |
| alert decays to searching within 20 pulses once the intruder is gone | `within 20 pulses after last_seen_age >= 1 and verb in chase, shoot expect search` |
| a search ends | `never search for more than 120 pulses` |
| the replay re-decides unchanged | `expect changed == 0` |

## The companion

The player walks a valley road. Bandits ambush the party at 20 s, the
player slips and falls at 44 s, a stranger walks past, wolves attack at
56 s, and the player sprints ahead at 68 s. The companion carries two
medkits.

`companion.brain` decides through the life path (`think_batch_life` with a
`LifeTable`):

| goal | plan | picked when |
|---|---|---|
| `escort` | follow, follow, follow, regroup | the default (looked at again every 2 s) |
| `patch_up` | regroup, heal_player, follow | the player is hurt and a medkit is left |
| `fight_back` | take_cover, attack, attack, attack | a threat is about |
| `weather_ambush` | (take_cover) | the interrupt goal: the level raises the interrupt as an ambush opens |

The level pushes events into the companion's memory: `ambush` as each
ambush opens, `player_hurt` for every tenth of the player's health lost,
`enemy_down` for each kill. `remember` lines make a recent event count:
`heal_player` remembers `player_hurt`, `take_cover` and `attack` remember
the ambush, `follow` remembers a kill (back to the player).

Perception gives each character a familiarity and a threat: 150 pulses at
camp before the level make the player familiar, so `follow`, `regroup` and
`heal_player` aim at the most familiar target (the player, never the
stranger), and `attack` aims at the biggest threat and never at a familiar
face. Hard rules are `consider` vetoes: no `heal_player` without a medkit,
no `attack` while the player is finishing an enemy off.

`companion.checks` and the test:

| rule | `.checks` |
|---|---|
| never farther than 8 m for more than 20 pulses | `never player_dist > 0.4 for more than 20 pulses` |
| heals within 10 pulses when the player drops under half health and a medkit is left | `within 10 pulses after player_hp < 0.5 and medkits > 0.1 expect recorded = heal_player` |
| does not steal kills | no `attack` while the player is finishing an enemy off (`where player_finishing > 0.5`, `where recorded = attack`, `expect rows == 0`); the test also counts last hits: the companion lands at most a quarter (in the recorded session: none of 6, although its shot lands before the player's in a pulse) |
| takes cover the pulse an ambush opens | `within 0 pulses after interrupt expect recorded = take_cover` |

**Why `recorded`.** A replay (format 7) carries every perceive call and
every decision, but not the resident table that holds goals and memory.
The Workbench re-decides a replay through the plain path, which leaves
the goal and memory terms out, so for the companion the re-decided verb
is not always the one it chose. Its rules read `recorded` (what the
companion did in the session), and the test asserts that the perception
re-runs bit for bit and that the recorded decisions are the life path's.
The stealth guard uses no goals or memory: its replay re-decides bit for
bit, and its rules read the re-decided verb.

## Making your own

Copy a sample folder. Change the level first (it is your game): positions,
walls, the path. Then the brain: run the sample, read the story it prints,
change a number, run again. When the session is what you want, rewrite
the replay and the digest
(`EKT_WRITE_GOLDEN=1 cargo test -p ekit-core --test samples`) and run the
`.checks` file on it with the Workbench.
