# EKIT-AIHASH, version 1

Status: normative, frozen. Document revision 1 (new in suite 2.0.0).
Reference: `ekit-core` `statehash.rs` (`decisions_hash`), `life.rs`
(`LifeTable::state_hash`), C `ekt_decisions_hash` and `ekt_life_hash`; the
narrative is in `docs/lockstep.md`. Conformance vectors: `hash/decisions`
and the `hash` steps of `life/*`.

A lockstep or rollback game checks every tick that every peer simulated the
same world. EKIT-AIHASH v1 is the AI's part of that checksum: one `u64` over
the decisions of a tick, and one over the long-term life table. It is
defined on integer values, not on memory, so it is the same on little- and
big-endian machines; it is pure integer arithmetic (wrapping 64-bit
multiply, xor, rotate), so no float mode can change it. **Version 1 never
changes**; a different hash would be a new name.

## 1. The lanes

```text
M = 0x9e3779b97f4a7c15
K = [0x243f6a8885a308d3, 0x13198a2e03707344, 0xa4093822299f31d0, 0x082efa98ec4e6c89]

new(seed):    lane[k] = seed ^ K[k] for k in 0..4; words = 0
word(w):      lane[words % 4] = rotl(lane[words % 4] ^ w, 29) * M; words = words + 1
finish(rows): h = lane[0] ^ rotl(lane[1], 16) ^ rotl(lane[2], 32) ^ rotl(lane[3], 48) ^ rows
              return fmix64(h)

fmix64(h):    h ^= h >> 33; h *= 0xff51afd7ed558ccd; h ^= h >> 33
              h *= 0xc4ceb9fe1a85ec53; h ^= h >> 33; return h
```

Every multiply wraps modulo 2^64; `rotl` rotates a `u64` left; `rows` is a
count (decisions or residents). Each `word` step is a bijection of its lane,
so changing any one word always changes the result.

`pair(a, b) = (u64) a | ((u64) b << 32)` packs two `u32`s.

## 2. Decisions (`ekt_decisions_hash`)

`ekt_decisions_hash(decisions[rows], seed)`: let `u` be the decisions' fields
as `u32`s, five per row in field order: `verb_id`, `action_id`, `target_id`,
`waypoint_id`, the score's bits. Feed `pair(u[2j], u[2j+1])` for `j = 0, 1,
...` (when `u` has an odd length the last word is `pair(u[last], 0)`), then
`finish(rows)`. Seen as bytes, the words are the `EktDecision` array (20
bytes a row) read as little-endian `u64`s, zero padded. `rows == 0` is valid
(the hash of `seed` alone).

Pass the tick number as `seed` to key the hash by tick, or the previous hash
to chain ticks. The score counts by its exact bits: `-0.0` and `0.0` differ.

Check values: with `row(i) = {i % 3, i % 5, i % 7 == 0 ? NO_ID : 1000 + i,
i / 2, 0.25 + i / 1024}`, `hash([], 0) = 0x5d387212dd445ee0`,
`hash(row(0..10), 0) = 0xcc5830a3546ba625`, `hash(row(0..10), 7) =
0x860e36dd98a84377`.

## 3. The life table (`ekt_life_hash`)

`ekt_life_hash(life, seed)`: `new(seed)`, then for every resident in index
order (`0 .. max_residents`) these 17 words, then `finish(max_residents)`:

```text
pair(goal, goal_target),
pair(plan[0], plan[1]), pair(plan[2], plan[3]), pair(plan[4], plan[5]), pair(plan[6], plan[7]),
pair(plan_step, bits(progress)),
pair(pulses_on_goal, interrupted ? 1 : 0),
deadline_pulse,                                   # u64, u64::MAX = none
pair(saved_goal, saved_target),
pair(saved_step, bits(saved_progress)),
(u64) saved_pulses,
saved_pulses_left,                                # u64
(u64) memory_len,
pair(memory[0], memory[1]), pair(memory[2], memory[3]),
pair(memory[4], memory[5]), pair(memory[6], memory[7])
```

The resident's state is that of [decision-math 12](decision-math-v3.md#12-the-life-path)
(`saved_*` is the goal the last interrupt saved, kept after it resumed;
all zero until an interrupt saved one, and after `ekt_life_clear`);
`memory` is oldest first, as `ekt_life_info` reports it, with `NO_ID` past
`memory_len`. The last goal pass's change (which only feeds the trace) is not
hashed. A fresh table of 3 residents hashes to `0xaace172ec0bed2d0` from seed
0.

The life vectors chain the two: after each life call they check
`ekt_life_hash(life, ekt_decisions_hash(decisions, pulse))`.

## 4. Attribution (`ekt_npc_hashes`, `ekt_thinker_row_inputs`)

Two hashes narrow a mismatching tick hash down, built from the same lanes
(nothing above changes):

* **Per-NPC decision hash**: `ekt_npc_hashes` writes, for each row `r`,
  the section 2 hash of the one-row batch `decisions[r]` (same `seed`).
  The rows whose hashes differ between two peers are the NPCs that
  diverged.
* **Row input hash**: the input columns a row was scored on (the brain's
  features after the adapter, then each curve / `times` column, `n`
  values) feed the lanes in pairs, `bits(x[2k]) | bits(x[2k+1]) << 32`, a
  last odd value as `bits(x[n-1])`; `rows` in the finish is `n`. If it
  differs between peers, the first differing column is the input that
  diverged (the game's simulation, not the AI); if it agrees while the
  decision differs, the row's `EktWhy` rule ids name the brain lines.

## Revision history

| Revision | Suite | Changes |
|---|---|---|
| 1 | 2.0.0 | First version (engine PR #79). |
| 2 | 2.4.0 | Section 4: the per-NPC decision hash and the row input hash (attribution). Sections 1 to 3 unchanged. |
