# Sample: an AI director (Left 4 Dead-style pacing)

An AI director decides *pacing*, not what one NPC does: when to let the
level fill, when to throw a horde at the players, when to back off and
drop supplies. This sample builds one with an ordinary Fatelock brain. Nothing
in the engine is special-cased for it: it uses features and modes that
are on main (brain format 15), and the usual replay format.

Files:

| file | what it is |
| --- | --- |
| `examples/samples/director/director.brain` | the director's brain: 7 verbs, 3 modes |
| `examples/samples/director/director.adapter` | maps the game's level-wide numbers onto its features |
| `examples/samples/director/sim.rs` | a seeded 10-minute level with a 4-survivor squad, and the rhythm measurement |
| `examples/samples/director/main.rs` | the harness: runs the level, prints the rhythm, writes a replay |
| `examples/samples/director/director.checks` | the rhythm as Workbench time rules |
| `crates/ekit-core/tests/director.rs` | the tests: rhythm, reruns, threads, replay, golden digest |

```text
cargo run -p ekit-core --example director -- --timeline --out director.ekreplay
cargo test -p ekit-core --test director -- --nocapture     # prints the table below
ekit-check --checks examples/samples/director/director.checks director.ekreplay
```

## One row is the director

A game sends Fatelock one candidates row per NPC. Here there is one row, and it
is the director. It is decided once per pulse (2 pulses a second) and its
features are aggregates over the whole level, not one character's view:

| feature | meaning | game field (adapter) |
| --- | --- | --- |
| `intensity` | the squad's running intensity estimate, 0 calm to 1 breaking | `squad_intensity`, 0-100 |
| `damage_taken` | damage the squad took in the last 5 s | `damage_5s`, HP over the squad, 0-400 |
| `enemies_near` | infected near the squad | `enemies_near`, a count (40 = 1.0) |
| `ammo_low` | share of survivors low on ammo | `survivors_low_ammo`, 0-4 |
| `recent_deaths` | survivors downed in the last 60 s | `downs_60s`, 0-4 |
| `since_peak` | seconds since the director last ran `peak` (the game stops counting at 120) | `since_peak_s` |
| `progress` | how far the squad is through the level | `progress_pct`, 0-100 |

Damage, enemies near, low ammo and downs are the player-stress signals;
`intensity` is the estimate a director keeps from them (here: damage,
downs and kills close by push it up, a clear level lets it fall; see
`Level::step` in `sim.rs`).

The verbs are pacing orders the game carries out with its own spawner and
item system, every pulse the verb lasts:

| verb | the game does | timing |
| --- | --- | --- |
| `build_up` | a trickle of wandering commons | |
| `spawn_wave` | a mob of commons streaming in (game cap: 30 alive) | `min_commit 2`, `cooldown 10` |
| `spawn_special` | a special infected (game cap: 3 alive) | `cooldown 30` |
| `peak` | the horde: maximum pressure | the only verb the peak mode allows |
| `relax` | nothing; stragglers wander off | |
| `reward` | supplies: ammo and health near the squad | `min_commit 2`, `cooldown 40` |
| `hold` | nothing new (the level is full enough); the safe verb | |

## Modes give the pacing a rhythm

Scores alone would let a director peak twice in a row or spawn during a
breather if the numbers said so. The pacing cycle is therefore made of
modes, `build_up -> peak -> relax -> build_up`, and each mode's `legal`
line, `min_stay` and transitions bound it whatever the scores do:

```text
transition build_up -> peak when intensity >= 0.7
transition build_up -> peak when since_peak >= 75
transition peak -> relax when intensity >= 0.95
transition peak -> relax after 24 pulses
transition relax -> build_up when intensity < 0.3
transition relax -> build_up after 60 pulses

mode build_up    legal build_up spawn_wave spawn_special hold reward   min_stay 20
mode peak        legal peak                                            min_stay 12
mode relax       legal relax reward hold                               min_stay 30
```

(The brain writes each mode as a block; it is condensed here.) What that
guarantees, in pulses (2 pulses = 1 s):

- **A peak comes round.** Stress starts a peak (`intensity >= 0.7`); if the
  squad stays calm, time does: once the last peak is 75 s old. At most 150
  pulses without a peak, and at most 174 from one peak's start to the
  next (a peak of 24 plus 150).
- **Peaks are bursts.** 12 to 24 pulses: `min_stay 12` holds a peak even if
  the squad breaks at once, `after 24 pulses` ends it. A breaking squad
  (`intensity >= 0.95`) ends it early, never under `min_stay`.
- **Relax follows every peak, at once.** The peak mode's only way out is
  relax, so relax starts the pulse after the peak's last.
- **Peaks are spaced.** Peak (12+), relax (30+) and build_up (20+): at least
  62 pulses from one peak's start to the next.
- **No spawn during relax.** Relax's legal line has no spawn verb, so no
  score, bias or bug in the weights can spawn there.

Inside build_up the scores do the work: waves and specials grow with
`since_peak` and shrink with `enemies_near`, `hold` wins when the level is
full, `reward` when ammo is low or the squad is hurting. Spawns are
committed and spaced with `min_commit` and `cooldown`. One engine detail
matters for a director: a `cooldown` reads the game's verb clock, which
remembers only the verb before the current one. `spawn_wave -> build_up ->
spawn_wave` waits the full 10 pulses; `spawn_wave -> hold -> spawn_special
-> spawn_wave` does not. The table shows the closest two waves came.

## The level the director paces

`sim.rs` plays a 10-minute level (1200 pulses) with four survivors. Each
pulse the director decides first, then the level plays one pulse under that
order: spawns arrive, survivors shoot (ammo runs down, kills come in) or
melee when dry, infected deal damage, a survivor at 0 HP is down for 30 s,
intensity moves, and progress is faster on a clear level. All of it is
integer arithmetic on a SplitMix64 generator seeded per level, so a seed is
the same level everywhere, and the director's features are exact
conversions of those integers.

A stretch of the golden level (`--timeline`; intensity and enemies as the
director saw them on the stretch's first pulse):

```text
pulses   44-  89  build_up  spawn_special  intensity 0.34  enemies   0  up 4  ammo 223
pulses   90- 113  peak      peak           intensity 0.45  enemies   0  up 4  ammo  81
pulses  114- 116  relax     reward         intensity 0.74  enemies  13  up 4  ammo  14
pulses  117- 158  relax     relax          intensity 0.79  enemies   0  up 4  ammo 305
pulses  159- 187  build_up  build_up       intensity 0.29  enemies   0  up 4  ammo 305
...
pulses  238- 262  build_up  spawn_wave     intensity 0.19  enemies   0  up 4  ammo 178
pulses  263- 263  build_up  reward         intensity 0.69  enemies   8  up 4  ammo  84
pulses  264- 278  peak      peak           intensity 0.71  enemies   1  up 4  ammo 180
pulses  279- 333  relax     relax          intensity 0.95  enemies   1  up 4  ammo 122
```

The first peak (pulse 90) is the time fallback: the level starts as if the
last peak were 30 s ago, and the squad was not stressed enough by then. The
second (pulse 264) is stress: intensity reached 0.7, and the squad broke
(0.95) after 15 pulses, so the peak ended early.

## Measured rhythm

Printed by `cargo test -p ekit-core --test director -- --nocapture`
(`print_the_rhythm_table`): the golden level (seed `0xd12ec7`) and 64 more
(seeds 1 to 64). Lengths and gaps are in pulses; "complete" leaves out a
peak or relax stretch the level's end cut short. These are the test's
output, not targets; the bounds the tests assert are the guarantees above.

| measure | golden level (0xd12ec7) | 64 levels: min / median / max |
| --- | --- | --- |
| peaks per level | 9 / 9 / 9 | 9 / 9 / 10 |
| peaks started by intensity >= 0.7 | 7 / 7 / 7 | 6 / 8 / 10 |
| peaks ended early by intensity >= 0.95 | 7 / 7 / 7 | 5 / 7 / 10 |
| first peak starts at pulse | 90 / 90 / 90 | 65 / 90 / 90 |
| peak length (pulses, complete peaks) | 12 / 15 / 24 | 12 / 16 / 24 |
| pulses between peak starts | 103 / 128 / 174 | 91 / 124 / 174 |
| relax begins, pulses after peak start | 12 / 15 / 24 | 12 / 16 / 24 |
| relax length (pulses, complete stretches) | 45 / 56 / 60 | 30 / 57 / 60 |
| pulses in build_up | 552 / 552 / 552 | 474 / 539 / 593 |
| pulses in peak | 153 / 153 / 153 | 136 / 155 / 187 |
| pulses in relax | 495 / 495 / 495 | 450 / 505 / 573 |
| spawn_wave runs per level | 33 / 33 / 33 | 28 / 35 / 44 |
| spawn_special runs per level | 14 / 14 / 14 | 8 / 15 / 24 |
| reward runs (supply drops) per level | 7 / 7 / 7 | 6 / 6 / 7 |
| fewest pulses between two spawn_wave starts | 7 / 7 / 7 | 5 / 6 / 8 |
| spawns decided in relax | 0 | 0 (total) |

Most peaks are started by the squad's stress, not by the clock, and most
end early on a breaking squad; the time limits are the fallback that keeps
the rhythm when the players are doing well (or badly). Over the golden
level's 1200 pulses the director spent 153 at peak (12.75 %), 495 in relax
(41.25 %) and 552 building up (46 %).

## What the tests check

`crates/ekit-core/tests/director.rs`:

- the brain parses, lints clean, and round-trips through text and bytes;
- the rhythm on the golden level and on 64 seeded levels: a first peak by
  pulse 90, at most 174 and at least 62 pulses between peak starts, the
  level never ending more than 174 pulses after the last peak, complete
  peaks 12 to 24 pulses, relax beginning at most 24 pulses after each
  peak's start, complete relax stretches 30 to 60 pulses, no spawn verb in
  relax, every verb legal in its mode and `peak` only in the peak mode;
- `min_commit` (a wave or a reward runs at least 2 pulses unless a mode
  change cuts it) and `cooldown` (left for one other verb, a wave comes
  back only after 10 pulses, a reward after 40);
- the stress transitions really fire: over the 64 levels more than half of
  the peaks are started by intensity, but not all, and some end early;
- reruns are bit-identical, and so are 1 and 2 thinker threads: the golden
  level alone, and 512 levels side by side in one batch (a server running
  many matches; enough rows for the 2-thread thinker to split the batch),
  each equal to the same level run alone;
- the replay of the golden level (1200 records, modes included) re-decides
  with no mismatch, and its decisions digest is the committed golden
  digest `0x3b5fd9f9485f4cc8`.

## The same rules as Workbench checks

`director.checks` says the rhythm in the Workbench's time rules, so a
designer tuning the brain gets a pass/fail panel in `ekit-view --watch`
and CI gets `ekit-check`:

| check | rule |
| --- | --- |
| `a_peak_comes_round` | `every npc gets peak within 150 pulses` |
| `peaks_do_not_drag` | `never peak for more than 24 pulses` |
| `relax_follows_each_peak` | `within 24 pulses after peak expect relax or reward or hold` |
| `peaks_are_spaced` | `at most 1 times in 60 pulses: peak` |
| `no_spawn_from_peak_through_relax` | `stays verb in peak, relax, reward, hold for at least 42 pulses once peak` |
| `no_spawn_while_the_peak_is_recent` | `never verb in spawn_wave, spawn_special and since_peak < 15 for more than 0 pulses` |
| `every_relax_relaxes` | `during since_peak > 0 and since_peak < 15 expect relax` |
| `waves_are_committed` | `stays spawn_wave for at least 2 pulses once entered` |

The rules name verbs and features, not modes: on workbench main a `where`
does not take a mode name yet (workbench PR #35 adds that). The phase is
read from the verbs (only the peak mode allows `peak`; relax allows only
`relax`, `reward` and `hold`) and from `since_peak`, which the game resets
on every peak pulse, so it reads under 15 s exactly while the peak runs and
through relax's first 30 pulses. With mode conditions, the last three
become `during mode = relax ...` one-liners.

Run with `ekit-check` built from workbench main against this branch, all 8
checks pass on the golden level and on seeds 1 to 3 together (4 levels,
4800 decisions). A deliberately broken brain (spawn_wave legal and biased
in relax, peaks allowed 40 pulses), re-deciding the same recorded level
with `--brain`, fails 5 of the 8.

## Plugging in your own stress signals

The director only sees the adapter's columns, so a studio keeps the brain
and swaps the left-hand side of `director.adapter` for its own numbers:

```text
map squad_intensity    -> intensity     scale=0.01   bias=0 default=0
map damage_5s          -> damage_taken  scale=0.0025 bias=0 default=0
map enemies_near       -> enemies_near  scale=0.025  bias=0 default=0
...
```

- **Use your own aggregates.** Anything level-wide works: damage over a
  window, health lost, enemies in a radius or with line of sight, ammo or
  consumables, downs, revives, time since the last fight, objective
  progress, a heart-rate sensor. Aggregate across the players yourself
  (sum, max, the worst player) and send one row.
- **Scale onto the declared ranges.** The brain's transitions read
  thresholds (`intensity >= 0.7`), so pick `scale` so that your signal
  means the same thing: 1.0 is "about to break". Clamp what can run off
  the top (the sample caps damage at 400 HP and enemies at 40).
- **Keep an intensity estimate.** The sample's is a few lines in
  `Level::step`: up with damage, downs and kills close by, down when the
  level is clear. Your game's own "combat intensity" or "threat level"
  usually fits as is.
- **Keep the clocks.** Send `since_peak` from the director's own decisions
  (reset to 0 whenever the decision is `peak`), and send back the mode
  (`mode_id`, `mode_age_pulses`) and the verb clock (`last_verb_id`,
  `prev_verb_id`, `verb_age_pulses`) the last call returned, like any
  Fatelock row.
- **Tune the rhythm in the modes, the flavour in the scores.** Peak length,
  breather length and the "too long without a peak" fallback are the
  `min_stay` and `after` numbers; what build-up throws at the players is
  the weights. Re-run the tests and the checks after either.
- **Record it.** The director's replay is an ordinary Fatelock replay (one row
  per record), so `ekit-view` shows every pacing decision with its reasons
  and `ekit-check` runs the rhythm rules over every recorded session.
