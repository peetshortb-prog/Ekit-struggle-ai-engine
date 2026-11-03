# Perception and memory

Optional helpers that compute the standard stealth and companion features
the same way on every machine, so a game does not hand-roll vision cones,
suspicion meters and "where did I last see them". They run **outside** the
think call: the game hands them raw world facts before it, they write
plain feature columns into the rows the thinker reads, and a brain (and its
modes: `transition unaware -> suspicious when suspicion >= 0.3`) uses them
like any other feature. A game that does not call them loses nothing.
`examples/stealth_guard_perception.brain` (+ `.adapter`) is the alert-level
guard of `stealth_guard_modes.brain` driven entirely by them;
`examples/companion_perception.brain` tells friends from threats.

**For designers: the features.** One value per NPC per pulse, by name (an
adapter field `perceive.<name>` feeds it to a brain feature):

| Output | Meaning |
|---|---|
| `suspicion` | 0..1 meter: rises by `suspicion_rise * stimulus` each pulse, where `stimulus = max(seen, heard_noise * hearing_weight, hurt)`; multiplied by `suspicion_decay` every pulse (`ekt_memory_half_life_decay(n)` gives the factor for a half-life of `n` pulses); exactly 0 once below 1/4096 |
| `seen` | how clearly the best-seen hostile target is seen this pulse, 0..1 |
| `seen_player` | 1 if `seen >= seen_threshold` (a real sighting), else 0 |
| `last_seen_age` | pulses since the last-known position was set (by a sighting, a heard noise or damage from a known attacker); `max_age` when there is none |
| `last_seen_dist` | distance from the NPC to the last-known position (`vision_range` when there is none) |
| `heard_noise` | loudest noise this pulse, 0..1 |
| `hurt` | damage taken this pulse, 0..1 |
| `searched_nearby` | how much of the area around the last-known position the NPC has already searched, 0..1 |
| `has_last_known` | 1 if there is a last-known position |
| `max_threat` | the highest threat among the characters the NPC knows |

Per target, `familiarity` (rises while a character is seen, decays very
slowly) and `threat` (rises while a hostile character is seen and when it
deals damage, decays) go into the brain's target features of those names
(`target_features = distance, familiarity, threat`), so `target threat
1.5` aims a shot at whoever hurt the NPC and `target familiarity 2.0` makes
a companion stand by an old friend.

**The maths** (exact IEEE operations only: `+ - * /`, `sqrt`,
comparisons, `floor`; no `exp`, `pow` or trigonometry):

- *Vision*: 0 if the game's raycast was blocked (`occluded`) or the target
  is beyond `vision_range`; otherwise `(1 - dist / vision_range) * angle *
  light * (1 - cover)`. `angle` compares the dot product of the facing and
  the direction to the target with the cosines of two half-angles the
  game passes (`vision_cos_fov`, `vision_cos_peripheral`): 1 inside the
  full cone or within `vision_near`, falling linearly from
  `peripheral_weight` to 0 across the peripheral band, 0 behind. `light`
  is `light_floor + (1 - light_floor) * target.light`.
- *Hearing*: `loudness * hearing * (1 - d^2 / radius^2)` inside the
  noise's radius (squared distance, no square root). The loudest noise
  counts; at or above `hearing_threshold` it is a stimulus and, without a
  sighting, moves the last-known position to the noise.
- *Damage*: `hurt = damage`; the attacker (if it is one of the NPC's
  targets) becomes the last-known position and gains `threat_damage *
  hurt`.
- *Searching*: a pulse with `EKT_PERCEIVE_SEARCHING` marks the grid cell
  (`floor(pos / search_cell)` per axis) the NPC stands in with weight 1,
  decaying by `search_decay` a pulse and forgotten below 1/64;
  `ekt_memory_mark_searched` marks any spot (a locker it opened).
  `searched_nearby` sums the weights within `search_radius` of the
  last-known position, divided by `search_full`.

**For integrators: one pulse.**

```c
EktMemoryConfig cfg;  ekt_memory_config_default(&cfg);   /* tune, then: */
EktMemory *mem;       ekt_memory_create(&cfg, npc_count, &mem);
EktPerceptionBinding bind;  ekt_memory_bind(brain, adapter, &bind);   /* once */

/* each pulse, per awake NPC: an EktPerceiveInput with its memory row, eye
   position, facing, hearing, damage, and up to EKT_PERCEIVE_MAX_TARGETS
   targets (position, light, cover, hostile, occluded = your raycast) */
ekt_memory_perceive(mem, inputs, n, noises, noise_count);
ekt_memory_write_features(mem, &bind, rows, n, raw, raw_len, row_stride);
ekt_memory_write_target_features(mem, &bind, rows, n, cands);
ekt_memory_fill_search(mem, row, spots, spot_count, &cands[i], NULL);  /* optional */
ekt_thinker_think_cpu(...);   /* as before */
```

The engine never raycasts: occlusion, light and cover are the game's
numbers. Positions and facings are in any units and any axes (nothing here
knows which way is up); cosines are passed, never angles. The table is
allocated once (`rows` NPCs; per row a ring of `EKT_MEMORY_MAX_STIMULI` = 8
recent stimuli, `EKT_MEMORY_MAX_SEARCHED` = 16 searched spots and
`EKT_MEMORY_MAX_KNOWN` = 8 known characters; when full the oldest stimulus
or the weakest spot or character is replaced), and no per-pulse call
allocates. Rows not named in a perceive call keep their state (they
neither decay nor age); `ekt_memory_reset_row` forgets an NPC. A bad input
(a row out of range or named twice, a non-finite value, a reserved word
set) fails the whole call and changes nothing.

*The binding.* `ekt_memory_bind(brain, adapter, &bind)` maps each output to
the raw column of the adapter field `perceive.<output>`:

```text
map perceive.suspicion -> suspicion scale=1 bias=0 default=0
map perceive.last_seen_age -> last_seen_age scale=1 bias=0 default=600
map health -> hp_ratio scale=0.01 bias=0 default=1
```

so the adapter stays the one place that says where a feature comes from,
and a brain cannot tell a helper's feature from the game's own. A
misspelt `perceive.` field is a plain adapter error. With `adapter` NULL
(think calls on feature rows), each output goes to the brain feature of
the same name. Target features named `familiarity` and `threat` get those.
`EktPerceptionBinding` is plain data: a game may also fill it by hand.

*Search waypoints.* `ekt_memory_propose_search` (or `_fill_search`,
straight into the candidates' waypoint slots, with the distance as cost)
takes the game's candidate spots (navmesh points, cover) and returns those
within `search_radius` of the last-known position whose cell is not yet
searched (`search_skip`), nearest first, ties to the lower id: the same
order on every machine.

*Reading it.* `ekt_memory_view` (outputs, last-known position, ring sizes),
`ekt_memory_stimulus` (newest first), `ekt_memory_known_target`;
`ekt_perceive_vision` and `ekt_perceive_hearing` are the per-target
formulas on their own, no table needed.

*Replays.* `ekt_memory_perceive_recorded(mem, replay, &bind, first_row,
...)` is `ekt_memory_perceive` that first stores the call in the replay
log: its world facts and the memory of each named row before the call
(replay format 7; a log without perception records is still written as
format 6). `ekt_replay_check_file` re-runs each recorded perceive call,
writes its features the way the game did (decision row `first_row + i`
from input `i`; `EKT_NO_ID` = none), requires those columns and target
features to equal the recorded rows bit for bit, and re-decides. CI
re-perceives and re-decides a recorded squad of guards
(`tests/golden/battle-perception.ekreplay`) on every platform, and
evolves a busy memory table for 10,000 pulses to fixed bits. C ABI stays
1: only functions and structs were added.
