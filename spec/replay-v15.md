# Fatelock replay file, format 15: extra side-array target features

Status: normative. Document revision 1 of this addendum. It extends the
compact replay file of [replay-v14.md](replay-v14.md) (format 14),
[replay-v13.md](replay-v13.md) (format 13), and [replay-v12.md](replay-v12.md)
(format 12) so `RECT` think records can carry extra target features (`4..16`,
flag `THINK_TARGET_SIDE`, bit 8 = `256`). Reference: `ekit-core` `replay.rs`
(`ThinkCall::extra_target_features`, `ThinkRecord::extra_target_count`,
`ThinkRecord::row_extra_features`, `ThinkRecord::cand_extra_features`,
`ReplayFile`, `trim_replay`, `upgrade_replay`, `expand_replay`).

As before, everything is little-endian, `f32` is stored as its bits in a
`u32`, there is no padding, and a reader MUST refuse (an error, never a
crash and never an allocation larger than the file justifies) a file that is
truncated, has bytes after its end, or breaks a rule below. Through the C ABI
a refused file returns `EKT_STATUS_INVALID_ARGUMENT` (2).

## 1. What format 15 adds

Format 15 uses the exact `RECZ` compact frame body and `RECK` SHA-256 checksum
trailer of [replay-v13.md](replay-v13.md) (sections 1–3), preserves all
format-14 flags (`THINK_SQUAD = 64`, `THINK_ROUTINE = 128`), and adds bit 8
on `RECT` (`0x52454354`) records:

| Bit | Value | Constant | Meaning |
|---|---|---|---|
| 8 | 256 | `THINK_TARGET_SIDE` | Extended 18-word head (`w[16..18]`) plus optional `row_extra_features` and `cand_extra_features` sections before `report` |

In format 14, `RECT` `flags` bit 8 MUST remain `0` (refused with
`"unknown think record flags"`), and frames MAY hold at most 16 sections. In
formats `<= 13`, `flags >= 64` MUST be refused. Format 15 allows up to 18
sections per frame (`MAX_SECTIONS = 18`).

## 2. Extended `RECT` layout (when bit 8 is set)

When `flags & 256 == 0`, a `RECT` record keeps its exact format-13 (12-word
head, 14 sections) or format-14 (16-word head, 16 sections) layout.

When `flags & 256 != 0` (`THINK_TARGET_SIDE`), the record head is **18 words**
(matching `HEAD_SCAN = 18`, so `FrameReader` learns the full record length
from the first 18 words before decoding body sections):

| Words | Field |
|---|---|
| 12 | Format-12 `RECT` head (`marker` .. `plan_budget`, [replay-v12.md](replay-v12.md) section 3) |
| 1 | `n_claims`: entries in `shared_claims_before` (`0` when bit 6 is clear) |
| 2 | `rt_pulse`: routine pulse (`u64`, low word then high word; `0` when bit 7 is clear) |
| 1 | `n_board`: `OrderSlot` entries in `board` (`0` when bit 7 is clear) |
| 1 | `extra_count`: extra target features per slot/candidate (`0..=12`) |
| 1 | `side_mask`: bit `0` (`1`) = `row_extra_features` present, bit `1` (`2`) = `cand_extra_features` present |

Readers MUST enforce:
* `extra_count <= 12` (`MAX_SIDE_TARGET_FEATURES`);
* `side_mask & !3 == 0`;
* if `extra_count == 0`, `side_mask == 0`;
* if `side_mask & 2 != 0`, `flags & THINK_CANDIDATES != 0`.

After the format-14 `squad` and `routine` fields (when present) and
immediately before the 10-word `report` (`REPORT_WORDS`), the record carries:

| Words | Condition | Field |
|---|---|---|
| `rows * 32 * extra_count` | `side_mask & 1 != 0` | `row_extra_features`: `[row][slot][k]` (`f32` bits) |
| `list * extra_count` | `side_mask & 2 != 0` | `cand_extra_features`: `[candidate][k]` (`f32` bits) |
| 10 | always | `report`: call's `ThinkReport` (`measured_cpu_ns` written as `0`) |

In a `RECZ` frame with `THINK_TARGET_SIDE`, the writer splits the record into
**18 sections**: sections `0..=14` as in format 14 (with empty sections `13`/`14`
when `THINK_SQUAD`/`THINK_ROUTINE` are clear), section `15`
(`row_extra_features`), section `16` (`cand_extra_features`), and section `17`
(`report`).

## 3. Re-deciding a format-15 `RECT` record

`ReplayRecord::decide_think` / `ReplayFile::replay_with_digest` attaches
`ExtraTargetFeatures` built from `extra_target_count`, `row_extra_features`,
and `cand_extra_features` to `ThinkArgs` (alongside `candidates`, `outcomes`,
`life`, `squad`, and `routine`) and re-decides the call bit for bit. For
formats `<= 14`, `extra_target_count` is `0` and both side arrays are empty.

## 4. Writer, upgrade, expand, and compatibility

* Readers MUST accept formats `1` to `15`.
* `ReplayLog` writes format `15` when at least one `RECT` record sets
  `THINK_TARGET_SIDE`; otherwise format `14` when at least one sets
  `THINK_SQUAD` or `THINK_ROUTINE`; otherwise format `13` (or format `6` when
  the log is empty).
* `upgrade_replay` upgrades formats `1..=12` to format `13`, and returns
  format `13`, `14`, and `15` files unchanged.
* `expand_replay` expands format `13` (and format `14`/`15` files without
  `THINK_SQUAD`, `THINK_ROUTINE`, or `THINK_TARGET_SIDE`) back to formats
  `6..=12`. A format-15 file holding `THINK_TARGET_SIDE` cannot be represented
  in format 12 and is refused.
* `trim_replay` trims format `13`, `14`, and `15` files directly on frames,
  emitting the highest extension format among kept `RECT` records (`15`, `14`,
  or `13`).

## Revision history

| Revision | Suite | Changes |
|---|---|---|
| 1 | 2.8.0 | Replay format 15: `THINK_TARGET_SIDE` (256) on `RECT`, 18-word extended head, `row_extra_features` / `cand_extra_features`, 18-section frame split. |
