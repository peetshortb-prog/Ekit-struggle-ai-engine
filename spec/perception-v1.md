# Fatelock perception and memory, version 1

Status: normative. Document revision 1 (new in suite 2.0.0). Reference:
`ekit-core` `perception.rs` (`MemoryTable`), the `ekt_memory_*` and
`ekt_perceive_*` C entry points. Conformance vectors: `perception/*`,
`replay/format7-*`, `think/perception-adapter`.

The perception and memory helpers turn raw world facts (positions, facing,
light, cover, noises, damage) into the features a stealth guard or a
companion brain reads: a suspicion meter, how clearly the player is seen,
the last-known position and its age, the loudest noise, how searched the
area is, and per character a familiarity and a threat. They are **optional
and outside the decision**: the game calls a perceive before the think call
and copies the outputs into the rows the thinker reads. A brain never knows
whether a feature came from here.

Since a replay (format 7, [replay-v7](replay-v7.md)) re-runs recorded
perceive calls and compares the features they write bit for bit, an
implementation that offers these helpers MUST compute them exactly as this
document says.

## 1. Arithmetic

The rules of [decision-math 1](decision-math-v3.md#1-arithmetic-requirements)
apply (IEEE 754 binary32, round to nearest even, no fused multiply-add,
subnormals kept, every operation in the order written). The operations used
are `+ - * /`, `sqrt` (IEEE correctly rounded), comparisons, `floor`,
conversions, and the engine's `exp` (only in `half_life_decay`). Helpers:

```text
dot(a, b)   = ((a.x * b.x) + (a.y * b.y)) + (a.z * b.z)
sub(a, b)   = (a.x - b.x, a.y - b.y, a.z - b.z)
unit(x)     = x > 0 ? (x < 1 ? x : 1.0) : 0.0        # NaN -> 0
decay(v, k) = let d = v * k in (d < 2^-12) ? 0.0 : d  # never a subnormal
cell_of(p, s) = (int(floor(p.x / s)), int(floor(p.y / s)), int(floor(p.z / s)))
cell_centre(c, s) = (((f32) c.x + 0.5) * s, ((f32) c.y + 0.5) * s, ((f32) c.z + 0.5) * s)
```

`int(v)` converts to `i32` saturating (below `-2^31` gives `-2^31`, above
`2^31 - 1` gives `2^31 - 1`, NaN gives 0). Comparisons written `!(a > b)` are
true for NaN, so a non-finite value sees, hears and counts nothing.

## 2. Structures

All structures are plain 4-byte words (`u32`, `i32`, `f32`), `#[repr(C)]`,
no padding. `NO_ID` is `0xFFFFFFFF`. The word layouts below are the C
structs and are also how a replay stores them.

### 2.1 `EktMemoryConfig` (32 words)

The table's tuning, fixed at creation. Distances are in the game's units;
cosines are of half-angles from the facing direction.

| Word | Field | Rule | Default |
|---|---|---|---|
| 0 | `vision_range` (f32) | > 0 | 20.0 |
| 1 | `vision_near` | >= 0 | 1.5 |
| 2 | `vision_cos_fov` | <= 1 | 0.7660444 (cos 40 deg) |
| 3 | `vision_cos_peripheral` | >= -1, <= `vision_cos_fov` | 0.17364818 (cos 80 deg) |
| 4 | `peripheral_weight` | 0..=1 | 0.5 |
| 5 | `light_floor` | 0..=1 | 0.15 |
| 6 | `seen_threshold` | 0..=1 | 0.35 |
| 7 | `hearing_weight` | >= 0 | 0.6 |
| 8 | `hearing_threshold` | 0..=1 | 0.1 |
| 9 | `suspicion_rise` | >= 0 | 0.25 |
| 10 | `suspicion_decay` | 0..=1 | 0.95 |
| 11 | `familiarity_rise` | >= 0 | 0.02 |
| 12 | `familiarity_decay` | 0..=1 | 0.999 |
| 13 | `threat_sight` | >= 0 | 0.1 |
| 14 | `threat_damage` | >= 0 | 1.0 |
| 15 | `threat_decay` | 0..=1 | 0.98 |
| 16 | `search_cell` | > 0 | 2.0 |
| 17 | `search_decay` | 0..=1 | 0.99 |
| 18 | `search_radius` | >= 0 | 8.0 |
| 19 | `search_full` | > 0 | 4.0 |
| 20 | `search_skip` | 0..=1 | 0.5 |
| 21 | `max_age` (u32) | >= 1 | 600 |
| 22..32 | `reserved[10]` | 0 | 0 |

`ekt_memory_create` MUST refuse (status 2) a tuning where any of words 0 to
20 is not finite or is below -1, a reserved word is set, or a rule above is
broken; and `rows == 0` (status 3). The defaults are informative (a
human-sized guard in metres); the vectors spell every field out.

`half_life_decay(p)`: the factor that halves a value in about `p` pulses:
`p == 0 ? 0.0 : exp(-LN2 / (f32) p)` with `LN2 = 0x3f317218` and the
engine's `exp` ([decision-math 2](decision-math-v3.md#2-the-engines-exp)).

### 2.2 `EktPerceiveInput` (56 words)

What one NPC perceives this pulse.

| Word | Field |
|---|---|
| 0 | `row`: the NPC's memory row (`< rows`), at most once per call |
| 1 | `flags`: bit 0 `SEARCHING` (the NPC's cell is marked searched); other bits MUST be 0 |
| 2..5 | `pos[3]`: the NPC's eyes |
| 5..8 | `facing[3]`: where it looks (any length; zero looks nowhere) |
| 8 | `hearing`: 0 (deaf) to 1 |
| 9 | `damage`: taken this pulse, 0 to 1 |
| 10 | `damage_from`: the character that dealt it, or `NO_ID` |
| 11 | `target_count`: 0..=4 |
| 12..52 | `targets[4]`: `EktPerceiveTarget` (2.3), the first `target_count` used |
| 52..56 | `reserved[4]`: 0 |

Defaults (unused slots, the vectors' omitted fields): `hearing = 1.0`,
`damage_from = NO_ID`, targets as in 2.3, everything else 0.

### 2.3 `EktPerceiveTarget` (10 words)

| Word | Field |
|---|---|
| 0 | `target_id` (`NO_ID` = empty slot) |
| 1 | `hostile`: non-zero counts for suspicion and the last-known position |
| 2 | `occluded`: non-zero: the game's line-of-sight test was blocked |
| 3..6 | `pos[3]` |
| 6 | `light`: 0 (dark) to 1 (lit) |
| 7 | `cover`: 0 (open) to 1 (hidden) |
| 8..10 | `reserved[2]`: 0 |

Default: `target_id = NO_ID`, `light = 1.0`, everything else 0.

### 2.4 `EktNoiseEvent` (8 words)

`pos[3]` (words 0..3), `loudness` (3, 0 to 1), `radius` (4; 0 = heard by no
one), `source_id` (5, or `NO_ID`), `reserved[2]` (6..8, 0).

### 2.5 `EktPerceptionBinding` (16 words)

`columns[10]` (words 0..10: per output of section 3.4, the raw column it is
written to, or `NO_ID`), `familiarity_slot` (10) and `threat_slot` (11): the
target feature (0..=3) that gets familiarity / threat, or `NO_ID`;
`reserved[4]` (12..16, 0). A binding with a slot not `NO_ID` and `>= 4`, or a
reserved word set, is refused (status 2) by every call that takes one.

`ekt_memory_bind(brain, adapter)` fills it: with an adapter, `columns[o]` is
the adapter field index of the field named `perceive.<name of output o>`;
without one (think calls on feature rows), the brain feature of that name;
`NO_ID` when there is none. `familiarity_slot` and `threat_slot` are the
brain's target features named `familiarity` and `threat`, or `NO_ID`.

### 2.6 Memory row (186 words)

One NPC's whole memory. It is not a C struct (the C API exposes it through
`ekt_memory_view`, `_stimulus` and `_known_target`); this layout is how a
replay stores a row:

| Word | Field |
|---|---|
| 0 | `pulses` (u32): perceive calls since creation or reset |
| 1 | `suspicion` (f32) |
| 2 | `has_last_known` (0 or 1) |
| 3 | `last_target_id` |
| 4 | `last_kind`: the stimulus kind that set the last-known position (0 none) |
| 5..8 | `last_known[3]` |
| 8 | `last_age` (u32): pulses since the last-known position was set |
| 9..12 | `pos[3]`: the NPC's position at its last perceive |
| 12..22 | `outputs[10]` (section 3.4) |
| 22 | `stim_next`: the stimulus slot written next (0..8) |
| 23 | `stim_len` (0..=8) |
| 24..88 | `stimuli[8]`, 8 words each: `kind` (1 sight, 2 sound, 3 damage), `source_id`, `pos[3]`, `strength`, `age_pulses`, `reserved` (0) |
| 88 | `searched_len` (0..=16) |
| 89..153 | `searched[16]`, 4 words each: `cell[3]` (i32), `weight` (f32) |
| 153 | `known_len` (0..=8) |
| 154..186 | `known[8]`, 4 words each: `target_id`, `familiarity`, `threat`, `age_pulses` |

**A fresh row** (creation, `ekt_memory_reset_row`): every word 0 except
`last_target_id = NO_ID` and every `known[i].target_id = NO_ID`, then the
outputs refreshed with `seen = heard = hurt = 0` (section 3.4): `suspicion`
0, `seen` 0, `seen_player` 0, `last_seen_age = max_age`, `last_seen_dist =
vision_range`, the rest 0.

### 2.7 Read-outs

* `EktMemoryView` (24 words, `ekt_memory_view`): `outputs[10]`,
  `last_known[3]`, `has_last_known`, `last_target_id`, `last_kind`,
  `pulses`, `stimulus_count` (= `stim_len`), `searched_count`,
  `known_count`, `reserved[4]` (0).
* `EktStimulus` (8 words, `ekt_memory_stimulus(row, index)`): the
  `index`-th most recent stimulus, `index` 0 the newest: slot `(stim_next +
  8 - 1 - index) % 8`; not found when `index >= stim_len`.
* `ekt_memory_known_target(row, id)`: the entry of `known[0..known_len]`
  with that `target_id`: `known = 1`, its familiarity and threat; else
  `known = 0` and both 0.

## 3. A perceive call

`ekt_memory_perceive(inputs, noises)`. First every input and noise is
checked; any failure refuses the whole call (status 2) and changes nothing:

* `row < rows` and no row named twice in the call;
* `flags` has no bit but bit 0; the input's and every used target's
  reserved words are 0; `target_count <= 4`;
* `pos`, `facing`, `hearing`, `damage` finite; every used target's `pos`,
  `light`, `cover` finite;
* every noise's reserved words 0 and `pos`, `loudness`, `radius` finite.

Then each input, **in the order given**, steps its own row (rows not named
keep their state: they neither decay nor age). All noises are heard by every
input.

### 3.1 Vision

How clearly an NPC at `p` looking along `f` sees target `t` (also C
`ekt_perceive_vision`):

```text
if t.target_id == NO_ID or t.occluded != 0 or !(vision_range > 0): return 0
d  = sub(t.pos, p); d2 = dot(d, d); r = vision_range
if !(d2 <= r * r): return 0
dist    = sqrt(d2)
range_f = 1 - dist / r
if dist <= vision_near: angle_f = 1
else:
    f2 = dot(f, f)
    if !(f2 > 0): angle_f = 0
    else:
        c = dot(f, d) / (sqrt(f2) * dist)
        if c >= vision_cos_fov:             angle_f = 1
        else if c > vision_cos_peripheral:  angle_f = (peripheral_weight * (c - vision_cos_peripheral))
                                                      / (vision_cos_fov - vision_cos_peripheral)
        else:                               angle_f = 0
light_f = light_floor + (1 - light_floor) * unit(t.light)
cover_f = 1 - unit(t.cover)
return unit(((range_f * angle_f) * light_f) * cover_f)
```

### 3.2 Hearing

How loud noise `n` is to a listener at `p` with hearing `h` (also C
`ekt_perceive_hearing`):

```text
if !(n.radius > 0): return 0
d2 = dot(sub(n.pos, p), sub(n.pos, p)); r2 = n.radius * n.radius
if !(d2 < r2): return 0
return unit((unit(n.loudness) * unit(h)) * (1 - d2 / r2))
```

### 3.3 One row's step

For input `in` and its row `R`, in this order:

```text
1.  R.pulses = R.pulses + 1                           # wrapping
2.  R.suspicion = decay(R.suspicion, suspicion_decay)
3.  if R.has_last_known: R.last_age = R.last_age + 1  # saturating
4.  for s in R.stimuli[0 .. stim_len]: s.age_pulses += 1   # saturating
5.  searched: keep, in order, each spot whose weight * search_decay >= 1/64
    (with that new weight); the freed slots become zero; searched_len = kept
6.  known: for each entry in order: familiarity = decay(familiarity, familiarity_decay),
    threat = decay(threat, threat_decay), age_pulses += 1 (saturating);
    keep it if familiarity > 0 or threat > 0; freed slots become
    {NO_ID, 0, 0, 0}; known_len = kept
7.  R.pos = in.pos
8.  sight: seen = 0; best = none
    for (i, t) in in.targets[0 .. target_count]:
        if t.target_id == NO_ID: continue
        v = vision(in.pos, in.facing, t)
        if v > 0:
            k = known_slot(t.target_id); k.age_pulses = 0
            k.familiarity = unit(k.familiarity + familiarity_rise * v)
            if t.hostile != 0: k.threat = unit(k.threat + threat_sight * v)
        if t.hostile != 0 and v > seen: seen = v; best = i
9.  locked = false
    if best: push(SIGHT, t.target_id, t.pos, seen) for t = targets[best]
             if seen >= seen_threshold: set_last_known(t.pos, t.target_id, SIGHT); locked = true
10. hearing: heard = 0; loudest = none
    for (i, n) in noises: h = hearing(in.pos, in.hearing, n); if h > heard: heard = h; loudest = i
    if loudest and heard >= hearing_threshold:
        push(SOUND, n.source_id, n.pos, heard) for n = noises[loudest]
        if not locked: set_last_known(n.pos, n.source_id, SOUND)
11. damage: hurt = unit(in.damage)
    if hurt > 0:
        from = the first used target with target_id != NO_ID and target_id == in.damage_from
        push(DAMAGE, in.damage_from, from ? from.pos : in.pos, hurt)
        if in.damage_from != NO_ID:
            k = known_slot(in.damage_from); k.threat = unit(k.threat + threat_damage * hurt)
        if not locked and from: set_last_known(from.pos, from.target_id, DAMAGE)
12. stim = seen; if heard * hearing_weight > stim: stim = heard * hearing_weight
    if hurt > stim: stim = hurt
    R.suspicion = unit(R.suspicion + suspicion_rise * stim)
13. if in.flags & SEARCHING: mark(cell_of(in.pos, search_cell))
14. refresh(seen, heard, hurt)                          # section 3.4
```

The rings:

* `push(kind, source, pos, strength)`: `i = stim_next % 8`; `stimuli[i] =
  {kind, source, pos, strength, 0, 0}`; `stim_next = (i + 1) % 8`; `stim_len
  = min(stim_len + 1, 8)` (the oldest is replaced).
* `set_last_known(pos, id, kind)`: `has_last_known = 1`, `last_known =
  pos`, `last_target_id = id`, `last_kind = kind`, `last_age = 0`.
* `known_slot(id)`: the entry of `known[0..known_len]` with `target_id ==
  id`; else, if `known_len < 8`, slot `known_len` (and `known_len` grows);
  else the weakest: the lowest slot `w` such that no later slot `j` has
  `familiarity_j + threat_j < familiarity_w + threat_w` (scanning `j = 1..8`
  against the running weakest, strict `<`). A new or replaced slot becomes
  `{id, 0, 0, 0}`.
* `mark(cell)`: the spot of `searched[0..searched_len]` with that cell gets
  weight 1; else, if `searched_len < 16`, a new spot `{cell, 1.0}` is
  appended; else the lowest slot with the smallest weight (strict `<`, as
  above) is replaced by `{cell, 1.0}`.

### 3.4 Outputs

`refresh(seen, heard, hurt)` writes the row's 10 outputs (the order is the
output index, and `perceive.<name>` adapter fields use these names):

| Index | Name | Value |
|---|---|---|
| 0 | `suspicion` | `R.suspicion` |
| 1 | `seen` | `seen` |
| 2 | `seen_player` | `seen >= seen_threshold and seen > 0` ? 1 : 0 |
| 3 | `last_seen_age` | `has_last_known` ? `(f32) min(last_age, max_age)` : `(f32) max_age` |
| 4 | `last_seen_dist` | `has_last_known` ? `sqrt(dot(sub(last_known, pos), sub(last_known, pos)))` : `vision_range` |
| 5 | `heard_noise` | `heard` |
| 6 | `hurt` | `hurt` |
| 7 | `searched_nearby` | `unit(sum / search_full)`, `sum` (f32, from 0, slot order) of the weights of spots with `dot(d, d) <= search_radius * search_radius`, `d = sub(cell_centre(cell, search_cell), centre)` |
| 8 | `has_last_known` | `has_last_known` ? 1 : 0 |
| 9 | `max_threat` | the largest `threat` of `known[0..known_len]` (from 0, strict `>`) |

`centre` is `last_known` when the row has one, else `pos`.

## 4. Writing the outputs

* `ekt_memory_write_features(binding, memory_rows[k], raw, raw_len,
  row_stride)`: raw row `i` (`raw[i * row_stride ..]`) gets memory row
  `memory_rows[i]`'s outputs: for each output `o` with `columns[o] !=
  NO_ID`, `raw[i * row_stride + columns[o]] = outputs[o]`; other columns are
  left alone. Refused, writing nothing: a bad binding (2), `k * row_stride`
  overflowing (3), `raw_len < k * row_stride` (3), a bound column `>=
  row_stride` (2), a memory row out of range (2).
* `ekt_memory_write_target_features(binding, memory_rows[k], cands)`: for
  each `i` and each target slot `t` in `0..32` whose `target_mask` bit is
  set, with `(fam, thr)` what row `memory_rows[i]` knows of
  `cands[i].target_ids[t]` (0, 0 for a stranger): `target_features[t * 4 +
  familiarity_slot] = fam` and `target_features[t * 4 + threat_slot] = thr`
  for the slots that are not `NO_ID`. Refused: a bad binding (2), a memory
  row out of range (2).

A game calls perceive, then these two, then the think call. A replay records
the perceive with `ekt_memory_perceive_recorded(replay, binding, first_row,
...)`, which also checks the binding; `first_row` names the decision row
that `inputs[0]` feeds (section 1.4 of [replay-v7](replay-v7.md)).

## 5. Other calls

* `ekt_memory_mark_searched(row, pos)`: `pos` finite (else 2), row in range
  (else 2); `mark(cell_of(pos, search_cell))`, then `refresh` with the row's
  current `seen`, `heard_noise` and `hurt` outputs.
* `ekt_memory_reset_row(row)`: the row becomes fresh (2.6); out of range: 2.
* `ekt_memory_propose_search(row, waypoints, max_ids)`: waypoints whose
  reserved words are set refuse the call (2). With `centre` as in 3.4,
  every waypoint with `id != NO_ID`, a finite `pos`, `dot(d, d) <=
  search_radius^2` (`d = sub(pos, centre)`) and a cell (`cell_of(pos,
  search_cell)`) whose spot weight is below `search_skip` (0 without a spot)
  is ranked by squared distance, then by id, then by input order, and the
  first `min(max_ids, 8)` ids are returned nearest first.
  `ekt_memory_fill_search` writes them into a candidate row's waypoint slots
  (`waypoint_costs` = `sqrt` of the squared distance, the mask one bit per
  proposal, the other slots `NO_ID` and 0).
* `ekt_memory_view`, `_stimulus`, `_known_target`: section 2.7; a row out of
  range: 2.

## Revision history

| Revision | Suite | Changes |
|---|---|---|
| 1 | 2.0.0 | First version (engine PR #80). |
