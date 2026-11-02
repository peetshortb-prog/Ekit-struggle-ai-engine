# Ekit `.checks` language, version 1

Status: normative. Reference: the Brain Workbench (zephyr-workbench,
`workbench/src/checks.rs`, `ekit-check`). Conformance vectors: `checks/*`
(produced by the Workbench; see `conformance/tools/checks_vectors.rs`).

A `.checks` file holds a designer's rules about what characters should do,
checked against recorded battles in CI: "hurt aggressive soldiers never
flank", "calm squads mostly advance", "this change moves at most 5% of the
decisions".

```text
# Hurt aggressive soldiers back off instead of flanking.
check hurt_aggressive_never_flank
  where style = aggressive
  where hp_ratio < 0.5
  expect flank == 0

check calm_squads_mostly_advance
  where threat_level < 0.5
  expect advance >= 40%
  min_rows 20

check this_change_stays_small
  expect changed <= 5%
```

## 1. The rows a check sees

A check runs over **decided rows**: every row of every record of one or more
replay files ([replay-v5](replay-v5.md)), re-decided with a brain and
adapter (the one being checked, which need not be the recorded pair) on the
CPU thinker with every row traced. Each row has:

| Field | Value |
|---|---|
| `record` | the record's index in its file (0-based) |
| `npc` | the candidate row's `npc_id` |
| features | the row's adapted feature values (by the checked brain's feature names); NaN when the adapter could not read the row |
| `style` | the style the row was scored with (the trace's `style_id`: the interrupt style while the flag was up) |
| `interrupt` | the candidate row's `interrupt != 0` |
| `legal` | the row's legal verbs |
| `verb` | the verb chosen now (`action_id`) |
| `recorded` | the verb the replay recorded (`after.action_id`), mapped to the checked brain's ids by name (`NO_ID` when the checked brain has no verb of that name) |
| `reason` | the trace reason ([decision-math](decision-math-v3.md) section 10) |
| `kept` | the row decided nothing (failed, or no legal verb): it has no trace |

Rows with `kept` set are skipped by every check.

## 2. Lexical rules

UTF-8, an optional leading byte-order mark, lines split at `\n` with a
trailing `\r` removed. A `#` starts a comment unless it is inside double
quotes (each `"` toggles quoting). Lines are trimmed; empty lines are
ignored. Words are runs of non-whitespace.

## 3. Grammar

```ebnf
file        = { line } ;
line        = check | where | expect | min-rows | known-issue ;
check       = "check" , NAME ;                      (* exactly two words *)
where       = "where" , rule ;
expect      = "expect" , rule ;
min-rows    = "min_rows" , UINT ;                    (* exactly two words *)
known-issue = "known_issue" , TEXT ;                 (* quotes are stripped *)

rule        = FIELD , "in" , LIST                    (* where only *)
            | LEFT , OP , RIGHT ;                    (* spaces around OP optional *)
OP          = "<=" | ">=" | "!=" | "==" | "~=" | "<" | ">" | "=" ;
LIST        = NAME , { "," , NAME } ;                (* items trimmed, empty dropped *)
```

The first word of a line decides its kind; any other first word is an
error. `where`, `expect`, `min_rows` and `known_issue` belong to the last
`check` line and are an error before the first one. Check names are unique
(any characters but whitespace).

**Splitting a rule.** If the rule has at least three words and the second
is `in`, it is `FIELD in LIST` (the list is the rest, rejoined with single
spaces). Otherwise the operators are tried in the order `<= >= != == ~= < >
=`; the first one that occurs anywhere in the rule splits it at its first
occurrence, and both sides, trimmed, MUST be non-empty and contain no
whitespace (`hp_ratio<0.5` and `hp_ratio < 0.5` are the same; `=` means
`==`).

## 4. `where`

| Field | Operators | Value | Holds for a row when |
|---|---|---|---|
| a feature of the brain | all | a number (`f32`) | the feature is finite and `feature OP value` holds (compared as `f64`); NaN or infinite never matches, not even `!=` |
| `style` | `=` `==` `!=` `in` | style names | the row's style is (`=`, `in`) or is not (`!=`) one of them |
| `verb`, `recorded` | `=` `==` `!=` `in` | verb names | as `style`, for the chosen / recorded verb |
| `legal` | `=` `==` `!=` `in` | verb names | one of them is in the row's legal list (`=`, `in`), or none is (`!=`) |
| `reason` | `=` `==` `!=` `in` | `chosen`, `masked`, `low_confidence`, `interrupt`, `resumed_goal`, `supervisor_veto`, `varied` (codes 0 to 6) | as `style` |
| `interrupt` | `=` `==` `!=` | `yes`, `true`, `1` / `no`, `false`, `0` | the flag is (or is not) that value |
| `npc`, `record` | all | a number (`f64`) | `field OP value` |

Names are resolved when the file is parsed, so a typo is an error with its
line, not a check that silently matches nothing. `in` takes names only.
`~=` is "about": `abs(a - b) <= 1`. A check's rows are the non-kept rows that
match **every** `where` line (none: every non-kept row).

## 5. `expect`

`expect SUBJECT OP VALUE`, where `SUBJECT` is a verb name, `changed` or
`rows`; `OP` any operator but `in`; `VALUE` a number, or a number followed
by `%` (a share). With `n` the check's rows and `count` the rows that are
the subject (chose that verb; `changed`: `verb != recorded` and `recorded
!= NO_ID`; `rows`: every row):

* the measured value is `count`, or for a share `100 * count / n` (0 when
  `n == 0`), as `f64`;
* the line holds when `measured OP VALUE` holds, `~=` being within 1 row or
  1 percentage point.

`rows` is a count only (`expect rows >= 20%` is an error).

## 6. Results

A check **passes** when `n >= min_rows` (default 1: a rule nobody exercised
proves nothing) and every `expect` line holds. Its status:

| Passes | `known_issue` | Status | Fails the run |
|---|---|---|---|
| yes | no | `PASS` | no |
| no | no | `FAIL` | yes |
| no | yes | `KNOWN` | no |
| yes | yes | `FIXED` (remove the `known_issue` line) | no |

`known_issue "why"` records a known gap: it stays visible in every report
instead of being deleted. Its text is the rest of the line, trimmed, with
the surrounding quotes removed; it MUST NOT be empty.

The Workbench also reports, per expectation, the count and share, and up to
50 offending rows (the counted rows when there are too many, the others when
too few); these are presentation and not part of conformance.

## 7. Errors

The first error stops parsing: `checks line N: message`. After all lines,
a check without an `expect` line is an error at its `check` line, and a
file without any `check` is an error (`checks file has no 'check' blocks`).
Unknown names SHOULD suggest the closest name within edit distance 2 (`did
you mean 'hp_ratio'?`). The vectors carry the reference messages.
