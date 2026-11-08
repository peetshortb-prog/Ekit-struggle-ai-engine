# Personalities: one soldier brain, six characters

A rifleman in a squad, written once. A coward, a hothead, a veteran, a
loyal bodyguard, a glory hound and a cautious medic are **the same file**:
what differs is five numbers the game sends on every row (the NPC's
character sheet) and the playstyle it puts the NPC in. No second brain, no
copy to keep in sync.

Files: `personalities.brain`, `personalities.adapter`. **Plain think path.**
Works with `ekt_thinker_think_cpu`, `ekt_thinker_think_compact` and the
budgeted crowd; no resident table needed.

## How a parameter changes a soldier

A `times <param>` tail multiplies a line's (curved) value by a feature the
game sends per NPC:

```text
action take_cover
  feature threat 2.0 times caution          # 2.0 for the medic (caution 0.9), 0.2 for the hothead (0.1)
action flee
  feature threat 2.5 curve logistic mid=0.6 k=8 times caution   # fear above 0.6 threat, if careful
  feature threat -1.5 times bravery                             # the brave stand their ground
action guard_leader
  feature leader_threat 2.6 times loyalty   # only the loyal run to a pinned-down leader
```

A parameter of 0 switches its line off for that NPC; 1 gives the file's
plain weight. Each distinct `(feature, curve, times)` is one extra input
column, so scoring stays one matrix multiply and the decision is the same
on every machine.

| parameter | 0..1 | what it changes |
|---|---|---|
| `bravery` | leans in | `attack` and `charge` when the enemy is close, `flank` under threat; against `flee` |
| `caution` | holds back | `take_cover` under threat and when wounded, `flee` when badly hurt or afraid; against `charge` and a close `flank` |
| `aggression` | wants the fight | `attack` with the threat, `charge` when an enemy is near |
| `loyalty` | stays by the leader | `guard_leader` when the leader is under fire |
| `compassion` | patches up | `heal_ally` with the share of wounded squadmates |

## The six personalities

| personality | style | bravery | caution | aggression | loyalty | compassion |
|---|---|---|---|---|---|---|
| coward | `steady` | 0.1 | 1.0 | 0.2 | 0.2 | 0.2 |
| hothead | `reckless` | 0.9 | 0.1 | 1.0 | 0.3 | 0.1 |
| veteran | `disciplined` | 0.7 | 0.6 | 0.5 | 0.5 | 0.3 |
| loyal bodyguard | `disciplined` | 0.8 | 0.4 | 0.3 | 1.0 | 0.3 |
| glory hound | `glory` | 1.0 | 0.2 | 0.9 | 0.0 | 0.0 |
| cautious medic | `steady` | 0.4 | 0.9 | 0.1 | 0.5 | 1.0 |

Styles (`styles = steady, reckless, disciplined, glory`) change a few lines
on top: `reckless` fires sooner and scorns cover, `disciplined` takes cover
harder and flanks more readily, `glory` charges and flanks more and leaves
guarding and healing to others.

## Measured, not claimed

`crates/ekit-core/tests/personalities.rs` puts a squad of six soldiers of
one personality through the same scripted battle (seed
`0x5eedba771e000001`: three waves of four enemies walking in from 70 m to a
firing line at 15 m, the squad leader pinned down twice, 240 pulses at two
pulses a second) and measures what they did. Shares are of the decisions
made by soldiers still on the field; "first attack" is the squad's mean
first pulse of `attack`, `charge` or `flank` (240 = never); "dead" and
"fled" count the six soldiers at the end. The digest is of every decision
(`ekit_core::decisions_digest`): the test re-runs each battle, and on four
threads, and requires the same bits.

<!-- measured: start (crates/ekit-core/tests/personalities.rs writes this table) -->
| personality | style | flee | charge | flank | cover | guard | heal | first attack (pulse) | dead | fled | enemies killed | decisions digest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| coward | `steady` | 5.3% | 0.0% | 0.0% | 4.5% | 0.0% | 0.0% | 240.0 | 0 | 6 | 0 | `0x71858269ef99bc79` |
| hothead | `reckless` | 0.0% | 3.5% | 0.0% | 0.0% | 0.0% | 0.0% | 32.8 | 6 | 0 | 9 | `0xc8f97802c8e2b6fa` |
| veteran | `disciplined` | 0.0% | 0.0% | 3.8% | 2.1% | 0.0% | 0.0% | 38.8 | 1 | 0 | 10 | `0xf102ccc77c5ba361` |
| loyal bodyguard | `disciplined` | 0.0% | 0.0% | 13.1% | 0.7% | 35.8% | 0.0% | 56.8 | 4 | 0 | 9 | `0xa98e30f8af9c0085` |
| glory hound | `glory` | 0.0% | 10.5% | 0.0% | 0.0% | 0.0% | 0.0% | 64.2 | 6 | 0 | 8 | `0xd2c57df8f2cdf06c` |
| cautious medic | `steady` | 0.0% | 0.0% | 0.0% | 4.4% | 0.0% | 2.4% | 95.7 | 0 | 0 | 8 | `0xbea90caf45adece6` |
<!-- measured: end -->

The test asserts what this page says, not just that the numbers stay put:
the coward flees most and leaves the field; the hothead opens fire first;
the glory hound charges most; the loyal bodyguard guards most; the
cautious medic heals most; the veteran takes cover more than the hothead
and the glory hound and loses no more soldiers than either; and the six
decide six different battles. After a deliberate change to the brain or
the battle, rewrite the table with
`EKT_WRITE_README=1 cargo test -p ekit-core --test personalities`.

## Verbs

| verb | what it does |
|---|---|
| `hold` | stay put and watch; the **safe action** |
| `attack` | fire from where it stands; vetoed with an empty magazine |
| `charge` | rush the nearest enemy; vetoed under 30% health, `min_commit 2`, `cooldown 6` |
| `flank` | work around the enemy line; `min_commit 3` |
| `take_cover` | get behind cover (the game reloads the soldier there) |
| `guard_leader` | stand by the squad leader and cover them |
| `heal_ally` | patch up the most wounded squadmate; `cooldown 2` |
| `flee` | run for it; the **survive action** |

## Game fields (adapter)

| game field | feature | units |
|---|---|---|
| `health` | `hp_ratio` | 100 hp |
| `rounds_in_mag` | `ammo_ratio` | 30 rounds |
| `danger` | `threat` | 0..1, enemies in range weighted by nearness |
| `enemy_close` | `enemy_near` | 0..1, 1 = the nearest enemy is on top of the soldier |
| `behind_cover` | `in_cover` | 1 = in cover |
| `squad_wounded` | `ally_hurt` | 0..1, share of wounded squadmates |
| `leader_danger` | `leader_threat` | 0..1, how hard the leader is pressed |
| `bravery`, `caution`, `aggression`, `loyalty`, `compassion` | the same | 0..1, the NPC's character sheet (default 0.5) |

Targets: visible enemies, with `distance` (0..1 of 50 m). Pass the verbs
your game can perform this pulse as the legal list (`heal_ally` only with a
wounded squadmate, `charge` only with an enemy in reach).

## Tuning

Start from the character sheets: a new personality is a new row of five
numbers, not a new file. Then the `times` weights: raising `take_cover`'s
`threat 2.0 times caution` makes every careful soldier more careful and
leaves the brave ones as they are.

Licence: MIT OR Apache-2.0, like the engine.
