# Ekit brain language, version 1

Status: normative. Feature level (`min_format`) 13. Reference: `ekit-core`
`brain.rs` (`Brain::from_text`), `compose.rs`, `curve.rs`, `thinker.rs`
(`ObservationAdapter::from_text`). Conformance vectors: `think/*`, `life/*`,
`brain_reject/*`, `adapter_reject/*`.

A **brain** describes one role (a rifleman, a shopkeeper): the features the
game sends for each character, the verbs (actions) the character can take,
how each verb is scored, and the supervisor's settings. One brain decides
every character of its role. This document fixes the text form; the binary
form is in [replay-v5.md](replay-v5.md#binary-brain), the meaning of the
numbers in [decision-math-v3.md](decision-math-v3.md).

```text
brain_version = 1
schema_version = 1
min_format = 13
confidence_threshold = 0.30
switch_cost = 1.5
safe_action = hold_cover
survive_action = flee
features = hp_ratio, ammo_ratio, cover_dist, threat_level

action hold_cover
  bias 0.5
  feature cover_dist -1.0
action flee
  feature hp_ratio -2.0
  feature threat_level 3.0 curve logistic mid=0.7 k=8
```

## 1. Processing model

Loading a text brain is two phases, and a conforming loader MUST produce the
same result as doing them in this order:

1. **Composition** (section 3): resolve `include` lines, then `const`
   definitions and `$NAME` uses, then `override action` blocks. The result
   is a list of lines, each remembering the file and line it came from.
2. **Parsing** (sections 4 to 8): read the composed lines top to bottom into
   a brain, then run the end-of-file checks (section 9).

The first error stops loading; nothing partial is kept (section 10).

A brain given as bytes in memory (C `ekt_brain_load`) is a binary brain when
its first 8 bytes are the binary magic (`UAEBRN01`), otherwise it MUST be
valid UTF-8 text and is loaded as a text brain with `include` refused
(there is no folder to resolve it against). A brain loaded from a path
(`ekt_brain_load_file`) MUST be text: a binary brain file on disk is refused,
so the shipped file is always the one a person can read.

## 2. Lexical rules

* **Encoding**: UTF-8. One leading byte-order mark (`U+FEFF`) is ignored, in
  the top file and in every included file.
* **Lines**: the text is split at `\n`; one `\r` before a `\n` (and at the
  very end) is removed, so CRLF files read as LF files. Line numbers are
  1-based.
* **Comments**: a `#` and everything after it on the line is removed before
  anything else looks at the line. There is no escape: `#` cannot appear in
  any name or value.
* **Whitespace**: after removing the comment the line is trimmed of
  leading and trailing whitespace (Unicode `White_Space`); an empty line is
  ignored. Indentation has no meaning to the parser (it matters to `override`,
  section 3.3). **Words** are the maximal runs of non-whitespace characters.
* **Names** (`name` below) of actions, features, target features, styles,
  goals and events: 1 to 256 bytes of ASCII letters, digits, `_`, `-` and
  `.`. Names are case-sensitive. Each kind has its own namespace, except that
  a style line starts with an action name (section 7).
* **Numbers** (`number`): an `f32` written in decimal: an optional `+` or
  `-`, digits with an optional `.` and fraction (or a `.` and digits), and an
  optional exponent `e`/`E` with an optional sign. The value is the decimal
  rounded once to the nearest `f32` (ties to even). `inf`, `infinity` and
  `nan` (any case) parse, but every place a number is used rejects
  non-finite values, so they are never valid. Hexadecimal and `_` separators
  are not numbers.
* **Whole numbers** (`uint`): optional `+`, then decimal digits, at most
  `4294967295`.
* **Lists** (`list`): the text after `=`, split at `,`; each item is trimmed
  and empty items are dropped (`a,,b,` is `a, b`).

## 3. Composition

### 3.1 `include`

```text
include base_soldier.brain        # another file's lines, here
```

A line whose first word is `include` MUST have exactly one more word: a
path relative to the folder of the file that contains the line. The included
file's lines (after its own composition of `include` lines, recursively)
replace the `include` line. Rules:

* Includes nest at most **8** deep (the top file is depth 0).
* A file that is already being included further up the chain (by its
  canonical path) MUST be refused: "includes itself".
* A missing or non-UTF-8 file is an error.
* A brain loaded from memory refuses every `include`.
* An `include` line is recognised at any indentation, and anywhere in the
  file, including inside blocks: the lines are spliced in place.

### 3.2 `const` and `$NAME`

```text
const AGGRO = 1.5
action charge
  feature hp_ratio $AGGRO
```

After includes are expanded, the lines are read once from top to bottom:

* A line whose first word is `const` MUST be exactly the four words
  `const NAME = VALUE` (spaces around `=` are required). `NAME` is one or
  more ASCII letters, digits and `_`. `VALUE` MUST parse as a finite number.
  A name is defined at most once. The `const` line is removed.
* In every later line, each `$` in the code part (before any `#`) starts a
  use: the longest following run of letters, digits and `_` is the name, and
  `$NAME` is replaced by `VALUE` **as it was written** (text substitution,
  so `const W = 1.50` substitutes `1.50`). A `$` whose name is not defined
  by a line above is an error, including `$` followed by no name.
* Substitution happens before the line is parsed, so a constant may stand
  for any word, and constants defined in an included file are visible after
  the `include` line.

### 3.3 `override action`

```text
include base_soldier.brain
override action flank             # change an action the base declared
  feature cover_dist 3.0          #   same key: replaces the base line
  min_commit 2                    #   new key: added to the block
```

For composition a **block starts** at a line whose code part begins in the
first column (no leading whitespace) and whose first word is `action`,
`goal`, `style` or `override`; the block runs to the next line that starts a
block.

A line whose first word is `override` MUST be exactly `override action
NAME`. The action's block is looked up among the lines composed so far (the
first block that starts with the words `action NAME`); a missing one is an
error. Each following line up to the next block start is applied to that
block by its **key**: the first word, plus the second word when the first is
`feature`, `target`, `consider` or `remember` (so `feature cover_dist` and
`feature hp_ratio` are different keys, and `bias` is one key). If the block
has a line with the same key, the first such line is replaced; otherwise
the line is added at the end of the block. Blank and comment-only lines in
an override body are dropped. The `override` line itself is removed. An
action may be overridden several times; each override sees the result of the
earlier ones.

Errors in composed lines point at the file and line they came from:
`brain line 3: base.brain line 12: unknown feature 'z'` (the first number is
the `include` line in the top file).

## 4. Grammar

The grammar below describes one composed, comment-free, trimmed line. Which
production a line is read with depends on its first word and on the current
block, as the dispatch rules in section 4.1 say.

```ebnf
line          = setting | action-head | action-line | style-head | style-line
              | goal-head | goal-line ;

setting       = key , "=" , value ;                (* split at the first "=" *)
key           = ? text before the first "=", trimmed ? ;
value         = ? text after the first "=", trimmed ? ;

action-head   = "action" , name ;
action-line   = bias | feature-line | target-line | consider-line
              | switch-line | keep-line | commit-line | cooldown-line
              | remember-line ;
bias          = "bias" , number ;
feature-line  = "feature" , name , number , [ curve ] , [ "times" , name ] ;
target-line   = "target" , name , number , [ curve ] ;
consider-line = "consider" , name , curve ;
switch-line   = "switch_cost" , number ;
keep-line     = "keep_bonus" , number ;
commit-line   = "min_commit" , uint ;
cooldown-line = "cooldown" , uint ;
remember-line = "remember" , name , number , [ "fade" ] ;

curve         = "curve" , ( clamp | step | logistic | points ) ;
clamp         = "clamp" , "lo=" , number , "hi=" , number ;
step          = "step" , "at=" , number ;
logistic      = "logistic" , "mid=" , number , "k=" , number ;
points        = "points" , point , point , { point } ;  (* 2 to 8 points *)
point         = number , ":" , number ;               (* one word: x:y *)

style-head    = "style" , name ;
style-line    = name , ( "feature" , name , number , [ curve ] , [ "times" , name ]
                       | "bias" , number
                       | "target" , name , number ) ;

goal-head     = "goal" , name ;
goal-line     = bias | feature-line | advance-line | plan-line
              | complete-line | deadline-line | goal-target ;
advance-line  = "advance" , name , number ;
plan-line     = "plan" , name , { name } ;            (* 1 to 8 actions *)
complete-line = "complete_at" , number ;
deadline-line = "deadline" , uint ;
goal-target   = "target" , name , number ;
```

Keyword parameters (`lo=`, `hi=`, `at=`, `mid=`, `k=`) are single words
with no spaces around `=` and MUST appear in the order shown. In a feature
line `times NAME`, if present, MUST be the last two words, and `curve`, if
present, MUST come right after the weight.

### 4.1 Dispatch

For each line, with `head` its first word, the first matching rule applies:

1. Inside a style block (section 7), a line whose `head` is an action name,
   or is not `action`, `goal` or `style`, is a **style line**. (So an action
   may be called `goal`, and inside a style block a line starting with it is a
   style line.)
2. `style` starts a style block.
3. `action` starts an action block. It is an error inside or after a style
   block, or after the first goal.
4. `goal` starts a goal block.
5. `target` inside a goal block is a goal target line.
6. `advance`, `plan`, `complete_at`, `deadline` are goal lines; outside a
   goal block they are an error.
7. `feature`: in a goal block a goal feature line, otherwise a line of the
   last declared action (an error before the first action, or before the
   `features` setting).
8. `target` (outside a goal): a line of the last declared action.
9. `consider`, `remember`: lines of the last declared action; an error in a
   goal block or before any action.
10. `min_commit`, `cooldown`, `switch_cost`, `keep_bonus` **when the line has
    no `=`**: lines of the last declared action (an error in a goal block or
    before any action). With an `=` the line is a setting, so
    `switch_cost = 1.5` is the global setting and `switch_cost 1.5` the
    action's own.
11. `bias`: in a goal block the goal's bias, otherwise the last action's.
12. Anything else is a setting and MUST contain `=`.

## 5. Settings

Settings MUST come before the first `action` line, each key at most once.
Values are trimmed. Unknown keys are errors.

| Key | Value | Required / default | Meaning |
|---|---|---|---|
| `brain_version` | uint >= 1 | required | The brain's own version, for the game's bookkeeping. |
| `schema_version` | uint >= 1 | required | Version of the feature schema. An adapter MUST declare the same value. |
| `min_format` | uint 1..=13 | 13 | The lowest brain feature level an engine must support (section 11). `min_abi` is the old name and is still read; if both are given the later line wins. |
| `confidence_threshold` | number 0..=1 | required | Below this confidence the supervisor picks `safe_action` (decision-math 9). |
| `switch_cost` | number 0..=1000000 | 0 | Subtracted from every verb except the character's current one. |
| `variety` | uint 1..=8 | 1 | With a non-zero `variety_seed`, draw among the N most likely verbs. |
| `waypoint_slots` | uint 1..=8 | 8 | How many of the 8 waypoint slots are considered. |
| `safe_action` | action name | required | The supervisor's fallback verb. |
| `survive_action` | action name | `safe_action` | Forced while the game raises an interrupt. |
| `features` | list of names, 1..=4096 | required | The game's per-character inputs, in column order. Distinct. |
| `target_features` | list of names, 1..=4 | none | Per-target inputs (the game sends them for each nominated target). Distinct. |
| `events` | list of names, 1..=64 | none | Event names the game pushes into a character's memory (life path). Distinct. |
| `styles` | list of names, 1..=8 | one style, `default` | Playstyles. The first is the default: its weights are the action blocks. |
| `interrupt_style` | style name | none | The style a row is scored with while its interrupt flag is up. Requires `styles`. |
| `goal_weight` | number 0..=1000000 | 1.0 | Scale of the active goal's `advance` term (life path). |
| `plan_bonus` | number 0..=1000000 | 0 | Added to the verb that is the active plan's next step (life path). |
| `plan_len` | uint 1..=8 | 4 | The most steps a goal's plan may have. |
| `interrupt_goal` | goal name | none | The goal forced while the interrupt flag is up (life path). |

These keys are refused with a hint: `weights` and `hidden_dims` (an
unlabeled weight matrix is not a text brain), `actions` (actions are
blocks), `style_count` (styles are named).

`safe_action`, `survive_action`, `interrupt_goal` and `interrupt_style` are
resolved at the end of the file, so they may name blocks declared later.

## 6. Actions

`action NAME` declares a verb; its id is its position (0, 1, ...) among the
action lines. Names are distinct. Every action MUST be declared before the
first `style` block and the first `goal` block. An action's lines:

| Line | Rules | Meaning |
|---|---|---|
| `bias B` | once; abs(B) <= 1000000 | Added to the verb's score. Default 0. |
| `feature F W [curve ...] [times P]` | F, P features; abs(W) <= 1000000; the same input column at most once per action | `W * column` is added to the score (below). |
| `target T W [curve ...]` | T a target feature; abs(W) <= 1000000; once per (action, T) | For each nominated target, `W * curve(T)` is added to the target's term (decision-math 7). |
| `consider F curve ...` | F a feature (not a derived column); any number per action, at most 256 in the brain | A factor `clamp(curve(F), 0, 1)` on the verb's probability; 0 vetoes the verb (decision-math 8). |
| `switch_cost C` | once; 0 <= C <= 1000000 | Replaces the global `switch_cost` for switching **to** this verb. |
| `keep_bonus K` | once; 0 <= K <= 1000000 | Added while this is the character's current verb. |
| `min_commit P` | once; P <= 1000000 | Once chosen, the verb holds for P pulses (decision-math 8). |
| `cooldown P` | once; P <= 1000000 | After leaving the verb it stays out for P pulses. |
| `remember E W [fade]` | E an event; abs(W) <= 1000000; once per (action, E); at most 256 in the brain | Life path: W is added while E is in the character's memory (scaled by recency with `fade`). |

### 6.1 Input columns and curves

The brain's inputs are **columns**: first the `features` in their order
(column `i` is feature `i`), then one **derived column** for each distinct
triple `(feature, curve, times)` that some `feature` line (of an action, a
style or a goal) uses with a curve, a `times`, or both. Derived columns are
numbered in order of first appearance in the file, after the features. Two
lines with equal triples share a column; curve parameters compare as `f32`
values (so `at=0` and `at=-0` are the same curve; the first written is kept).
At most **64** derived columns, and features plus derived columns at most
4096. A brain without curves or `times` has no derived columns.

A derived column's value is `curve(row[feature])`, multiplied by
`row[times]` when `times` is given (decision-math 4.2). Curve kinds and
their parameter rules (each parameter finite and `abs <= 1000000`):

| Kind | Written | Rule | Value |
|---|---|---|---|
| clamp | `clamp lo=L hi=H` | L < H | `min(max(x, L), H)` |
| step | `step at=A` | | `1` if `x >= A`, else `0` |
| logistic | `logistic mid=M k=K` | K != 0 | `1 / (1 + exp(-K * (x - M)))` with the engine's `exp` |
| points | `points x0:y0 x1:y1 ...` | 2 to 8 points, x strictly increasing | piecewise linear, flat outside |

The same curve grammar is used on `target` and `consider` lines (they do not
create columns).

### 6.2 What an action block means

A text brain is one linear layer: for every action `a` and column `c`,
`W[c][a]` is the weight of the `feature` line of `a` that uses column `c`
(0 when there is none), and `b[a]` is its bias. The score of `a` for a row is
`b[a] + sum over c of row[c] * W[c][a]`, in the exact order decision-math 5
fixes. Target weights `TW[a][k]`, consider lines, per-action rules and memory
lines are stored beside it.

## 7. Styles

```text
styles = steady, aggressive        # the first is the default
interrupt_style = aggressive

style aggressive
  advance feature threat_level 0.5   # <action> feature <f> <w> [curve ...] [times p]
  advance bias 1.0                   # <action> bias <b>
  flank target threat -0.2           # <action> target <t> <w>   (no curve)
```

A style block requires `styles` to be set and at least one action. `NAME`
MUST be a listed style other than the first (the default style's weights are
the action blocks), and each style has at most one block. A style starts as a
copy of the default style's weights, biases and target weights; each line
replaces one value (an action's weight for one input column, its bias, or one
target weight). Each `(action, kind, column or target feature)` is set at
most once per style. A style line's `feature` may use a curve or `times`,
which creates a derived column like any feature line (the other styles weigh
it 0 unless they set it). Target curves, `consider` lines, per-action rules
and memory are shared by all styles.

A style block ends at a `style` or `goal` line; an `action` line or a
setting inside it is an error.

## 8. Goals (life path)

```text
interrupt_goal = stay_alive
goal take_hill
  bias 1.0
  feature ammo_ratio 0.5
  advance advance 1.0
  advance flank 0.5
  plan flank advance advance hold_cover
  target distance -0.5
  complete_at 4.0
  deadline 30
```

Goals are read only by the life path (C `ekt_thinker_think_life`), which
keeps a goal per character in a resident table; a plain think call ignores
them (lint `life-only`). At most 64 goals, distinct names, all after the
actions. Lines:

| Line | Rules | Meaning |
|---|---|---|
| `bias B` | once; abs(B) <= 1000000 | Attractiveness bias. |
| `feature F W [curve ...] [times P]` | once per column per goal | Attractiveness `bias + sum(column * W)`; may create derived columns. |
| `advance A X` | A an action; abs(X) <= 1000000; once per action | While active, `goal_weight * X` is added to A; choosing A adds `max(X, 0)` to progress. |
| `plan A1 ... An` | once; 1 to 8 actions, at most `plan_len` | The plan; its next step gets `plan_bonus`. |
| `target T W` | T a target feature; once per T | Picks the target the goal is aimed at (decision-math 12). |
| `complete_at P` | required; 0 < P <= 1000000 | Progress at which the goal is done and a new one is picked. |
| `deadline D` | uint; 0 = none | Pulses after which an unfinished goal is dropped and re-picked. |

## 9. End-of-file checks

After the last line, in this order (errors are reported at the line given):

1. `brain_version`, `schema_version`, `confidence_threshold`, `features`
   present (reported at the last line).
2. At least one action; at most 4096 features and 4096 actions (last line).
3. `safe_action` present (last line) and an action (its line);
   `survive_action`, if given, an action (its line).
4. Each goal has `complete_at` and a plan of at most `plan_len` steps (the
   goal's line).
5. `interrupt_goal`, if given, is a goal (its line).
6. The per-action rules, timing, memory and `variety` pass their range
   checks (last line).
7. `interrupt_style`, if given, is a style (its line) and needs `styles`
   (its line).

## 10. Errors

A loader MUST refuse every text that breaks a rule of this document and
MUST NOT keep any part of it. Through the C ABI a refused brain or adapter
returns `EKT_STATUS_INVALID_ARGUMENT` (2) and a NULL handle. The reference
engine reports the first error as `brain line N: message` (an adapter:
`adapter line N: message`); an implementation SHOULD report the same line,
and its message is free. The conformance vectors list the reference line and
message of each refusal (`brain_reject/*`, `adapter_reject/*`).

The lint pass (`ekt_brain_lint`: `life-only`, `unread-feature`,
`unread-target-feature`, `unused-event`) never refuses a brain and is not
part of conformance.

## 11. Versioning and `min_format`

`min_format` declares the lowest **feature level** an engine must support to
load the brain. An engine MUST refuse a brain whose `min_format` is above its
own level (this engine: 13) and MUST accept every lower value. The level is a
declaration only: an engine does not check that the file's lines fit it, so
authors SHOULD set it to the level of the newest construct they use. The
levels share their numbering with the binary brain format:

| Level | Introduced |
|---|---|
| 1, 2, 5 | Actions, features, bias, styles, waypoints, the supervisor settings |
| 3 | `target_features` and action `target` lines |
| 4 | Goals: `goal` blocks, `interrupt_goal`, `goal_weight`, `plan_bonus` |
| 6 | `plan_len` |
| 7 | Goal `target` lines |
| 8 | Response curves on feature lines |
| 9 | Per-action `switch_cost`, `keep_bonus`, `consider` |
| 10 | `min_commit`, `cooldown`, curves on `target` lines |
| 11 | `events`, `remember` |
| 12 | `variety` |
| 13 | `times` on feature lines |

A new keyword raises the level. The **language version** (1) changes only if
text that loads today would change meaning; composition (`include`, `const`,
`override`) is resolved before loading and has no level.

## 12. Limits

| Limit | Value |
|---|---|
| Name length | 1..=256 bytes |
| Features, actions | 1..=4096 each |
| Derived columns | 64 (features + columns <= 4096) |
| Target features | 4 |
| Styles | 8 |
| Goals | 64 |
| Plan steps (`PLAN_LEN`) | 8 (`plan_len` 1..=8, default 4) |
| Events | 64 |
| `remember` lines | 256 |
| `consider` lines | 256 |
| Curve points | 2..=8 |
| Weight, bias, curve parameter magnitude | 1000000 |
| `min_commit`, `cooldown` | 1000000 pulses |
| `include` depth | 8 |
| `variety` | 1..=8 |
| Per call (C ABI): targets / waypoints / legal verbs per row | 32 / 8 / 64 |

## 13. The observation adapter

An adapter maps the game's raw fields onto the brain's features, so the game
can send what it has (`health` 0..100) and the brain can read what it wants
(`hp_ratio` 0..1):

```text
schema_version = 1
map health -> hp_ratio scale=0.01 bias=0.0 default=1.0
map danger -> threat_level
```

Lexical rules are those of section 2 (BOM, CRLF, `#` comments, trimming).
Lines:

* `schema_version = N`: required, once; MUST equal the brain's
  `schema_version` (otherwise the whole adapter is refused).
* `map FIELD -> FEATURE [scale=S] [bias=B] [default=D]`: a line starting
  with `map ` (with one space). `FIELD` is the trimmed text before `->`: 1 to
  256 bytes, no whitespace, distinct. `FEATURE` is a feature of the brain,
  fed by at most one field. Parameters are `key=value` words in any order,
  each at most once, finite numbers; defaults `scale=1`, `bias=0`,
  `default=0`. At least one `map` line.

Field `i` is the `i`-th `map` line; a raw row has exactly that many floats.
A feature no field maps reads 0. Row adaptation is in decision-math 4.1.

## 14. Canonical text form (informative)

`Brain::to_text` writes a single-layer brain back as text: the header
`# Ekit Brain v1 (utility)`, every setting with numbers in shortest
round-trip form, then each action with non-zero lines only, the style blocks
(only values that differ from the default), then the goals. Loading that text
gives an equal brain. Multi-layer (trained) brains have no text form.
