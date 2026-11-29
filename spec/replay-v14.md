# Fatelock replay file, format 14: squad and routine think records

Status: normative. Document revision 1 of this addendum. It extends the
compact replay file of [replay-v13.md](replay-v13.md) (format 13) and
[replay-v12.md](replay-v12.md) (format 12) so `RECT` think records can carry
squad coordination (`THINK_SQUAD`, bit 6 = `64`), shared token-board claims,
and routine state (`THINK_ROUTINE`, bit 7 = `128`). Reference: `ekit-core`
`replay.rs` (`ThinkCall::squad`, `ThinkCall::routine`, `ThinkCallSquad`,
`ThinkCallRoutine`, `ThinkRecord::shared_claims`, `ReplayFile`,
`trim_replay`, `upgrade_replay`, `expand_replay`).

As before, everything is little-endian, `f32` is stored as its bits in a
`u32`, there is no padding, and a reader MUST refuse (an error, never a
crash and never an allocation larger than the file justifies) a file that is
truncated, has bytes after its end, or breaks a rule below. Through the C ABI
a refused file returns `EKT_STATUS_INVALID_ARGUMENT` (2).

## 1. What format 14 adds

Format 14 uses the exact `RECZ` compact frame body and `RECK` SHA-256
checksum trailer of [replay-v13.md](replay-v13.md) (sections 1–3), and adds
two optional `flags` bits on `RECT` (`0x52454354`) records:

| Bit | Value | Constant | Meaning |
|---|---|---|---|
| 6 | 64 | `THINK_SQUAD` | `SquadRow` before/after arrays and pre-call `SharedTokenBoard` claims follow `life` |
| 7 | 128 | `THINK_ROUTINE` | `RoutineRow` before/after arrays and pre-call `OrderBoard` slots follow `squad` |

In formats 12 and 13, `RECT` `flags` bits 6 and 7 MUST remain 0
(`malformed-think-record-unknown-flag` and `malformed-format13-think-squad-flag`
require refusing `flags >= 64` with `"unknown think record flags"` in
formats `<= 13`).

With `THINK_SQUAD`, `Candidate::token_slot_id` (the existing `reserved` word
at byte offset 28 of `EktCandidate` / `Candidate`) may be non-zero to assign
1-to-1 per-target token slots across candidates. Without `THINK_SQUAD`,
non-zero `token_slot_id` is refused (`CoreError::InvalidShape`).

## 2. Extended `RECT` layout (when bit 6 or bit 7 is set)

When `flags & (64 | 128) == 0`, a `RECT` record keeps its exact 12-word
format-12 head and 14 sections.

When `flags & (64 | 128) != 0`, the record head is **16 words** (matching
`HEAD_SCAN = 16`, so `FrameReader` learns the full record length from the
first 16 words before decoding body sections):

| Words | Field |
|---|---|
| 12 | Format-12 `RECT` head (`marker` .. `plan_budget`, [replay-v12.md](replay-v12.md) section 3) |
| 1 | `n_claims`: entries in `shared_claims_before` (`0` when bit 6 is clear) |
| 2 | `rt_pulse`: routine pulse (`u64`, low word then high word; `0` when bit 7 is clear) |
| 1 | `n_board`: `OrderSlot` entries in `board` (`0` when bit 7 is clear) |

After the format-12 `life` fields (if bit 1 is set) and immediately before
the 10-word `report` (`REPORT_WORDS`), the record carries:

| Words | Condition | Field |
|---|---|---|
| `rows * 6` | bit 6 (`64`) | `squad_before`: each row's `SquadRow` before the call (6 words/row, before `reserved`) |
| `rows * 6` | bit 6 (`64`) | `squad_after`: each row's `SquadRow` after the call |
| `n_claims * 4` | bit 6 (`64`) | `shared_claims_before`: `(pool_hash lo, pool_hash hi, target_id, count)` |
| `rows * 20` | bit 7 (`128`) | `routine_before`: each row's `RoutineRow` before the call (`RROW_WORDS = 20`) |
| `rows * 20` | bit 7 (`128`) | `routine_after`: each row's `RoutineRow` after the call |
| `n_board * 8` | bit 7 (`128`) | `board`: `OrderSlot`s before the call (`SLOT_WORDS = 8`) |
| 10 | always | `report`: call's `ThinkReport` (`measured_cpu_ns` written as `0`) |

In a `RECZ` frame with `flags & (64 | 128) != 0`, the writer splits the
record into **16 sections** (`MAX_SECTIONS = 16`): the 16-word head (section 0),
the 12 format-12 body sections (sections 1–12), section 13 (`squad` +
`shared_claims_before`, empty when bit 6 is clear), section 14 (`routine` +
`board`, empty when bit 7 is clear), and section 15 (`report`).

## 3. Re-deciding a format-14 `RECT` record

`ReplayRecord::decide_think` / `ReplayFile::replay_with_digest` reconstructs:

* `squad`: mutable copy of `squad_before`, plus a `SharedTokenBoard` seeded
  with `shared_claims_before` (if bit 6 is set);
* `routine`: mutable copy of `routine_before`, plus an `OrderBoard` seeded
  with `board`, and `rt_pulse` (if bit 7 is set);

and calls `CpuThinker::think` with those options alongside `candidates`,
`outcomes`, and `life`. After re-decision, `squad` is compared word-for-word
against `squad_after` (mismatch kind `6`, `SQUAD`) and `routine` against
`routine_after` (mismatch kind `7`, `ROUTINE`).

## 4. Writer, upgrade, expand, and compatibility

* Readers MUST accept formats `1` to `14`.
* `ReplayLog` writes format `14` when at least one `RECT` record sets
  `THINK_SQUAD` or `THINK_ROUTINE`; otherwise it writes format `13` (or
  format `6` when the log is empty).
* `upgrade_replay` upgrades formats `1..=12` to format `13`, and returns
  format `13` and `14` files unchanged.
* `expand_replay` expands format `13` (and format `14` files without
  `THINK_SQUAD` / `THINK_ROUTINE` records) back to formats `6..=12`. A
  format-14 file that holds `THINK_SQUAD` or `THINK_ROUTINE` cannot be
  represented in format 12 (which forbids `flags >= 64`) and is refused.
* `trim_replay` trims both format `13` and format `14` directly on frames,
  emitting format `14` if any kept `RECT` record sets `THINK_SQUAD` or
  `THINK_ROUTINE`, and format `13` otherwise.

## Revision history

| Revision | Suite | Changes |
|---|---|---|
| 1 | 2.7.0 | Replay format 14: `THINK_SQUAD` (64) and `THINK_ROUTINE` (128) on `RECT`, 16-word extended head, `SharedTokenBoard` claims, 16-section frame split. |
