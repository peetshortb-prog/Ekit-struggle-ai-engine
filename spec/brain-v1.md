# Fatelock brain language, version 1

Status: normative. Document revision 7 (feature level `min_format` 20;
revision history at the end). Reference: `ekit-core` `brain.rs`
(`Brain::from_text`), `compose.rs`, `curve.rs`, `modes.rs`, `coord.rs`,
`routine.rs` (`split_lines`, `parse`), `plan.rs`, `thinker.rs`
(`ObservationAdapter::from_text`). Conformance vectors: `think/*`, `life/*`,
`brain_reject/*`, `adapter_reject/*` (suite 2.2.0 has no vector of the
level 16 to 18 constructs of sections 18 to 20).

A **brain** describes one role (a rifleman, a shopkeeper, a stealth guard):
the features the game sends for each character, the verbs (actions) the
character can take, how each verb is scored, the modes the character moves
through, and the supervisor's settings. One brain decides every character of
its role. This document fixes the text form; the binary form is in
[replay-v11.md](replay-v11.md#2-binary-brain), the meaning of the numbers in
[decision-math-v3.md](decision-math-v3.md). Decision math 3 does not yet
describe what the squad, routine and planner lines (sections 18 to 20) do to
a decision; until it does, the reference engine's behaviour is normative.

```text
brain_version = 1
schema_version = 1
min_format = 15
confidence_threshold = 0.30
switch_cost = 1.5
safe_action = hold_cover
survive_action = flee
features = hp_ratio, ammo_ratio, cover_dist, threat_level
range hp_ratio 0 1
modes = calm, alert
transition calm -> alert when threat_level > 0.6
transition alert -> calm when threat_level < 0.2 after 10 pulses

action hold_cover
  bias 0.5
  feature cover_dist -1.0
action flee
  feature hp_ratio -2.0
  feature threat_level 3.0 curve logistic mid=0.7 k=8

mode alert
  bias flee 0.5
  min_stay 5
```

## 1. Processing model

Loading a text brain is two phases, and a conforming loader MUST produce the
same result as doing them in this order:

1. **Composition** (section 3): resolve `include` lines, then `const`
   definitions and `$NAME` uses, then `override action` blocks. The result
   is a list of lines, each remembering the file and line it came from.
2. **Routine lines** (section 20.1): take the routine lines out of the
   composed lines, leaving empty lines in their place.
3. **Parsing** (sections 4 to 11, 18 and 20): read the remaining lines top
   to bottom into a brain, then run the end-of-file checks (section 12).
4. **Routines** (section 20): read the routine lines against that brain.

The first error stops loading; nothing partial is kept (section 13).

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
  goals, events, modes, token pools, roles, needs, schedule blocks, orders
  and facts: 1 to 256 bytes of ASCII letters, digits, `_`, `-` and `.`.
  Names are case-sensitive. Each kind has its own namespace, except that a
  style line starts with an action name (section 7).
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

`mode` lines do not start a composition block: a `mode` block written after
an action block belongs, for `override`, to that action's block (an override
of that action adds its new lines after the mode block's lines, where the
parser reads them as mode lines). Put `override` lines before the first
`mode` block, or override actions that are not the last.

Errors in composed lines point at the file and line they came from:
`brain line 3: base.brain line 12: unknown feature 'z'` (the first number is
the `include` line in the top file).

## 4. Grammar

The grammar below describes one composed, comment-free, trimmed line. Which
production a line is read with depends on its first word and on the current
block, as the dispatch rules in section 4.1 say.

```ebnf
line          = setting | range-line | transition-line
              | action-head | action-line | style-head | style-line
              | goal-head | goal-line | mode-head | mode-line
              | squad-line | need-decl | schedule-line | block-line
              | when-line | ignore-line ;

setting       = key , "=" , value ;                (* split at the first "=" *)
key           = ? text before the first "=", trimmed ? ;
value         = ? text after the first "=", trimmed ? ;

range-line    = ( "range" | "target_range" ) , name , number , number ;

action-head   = "action" , name ;
action-line   = bias | weight | feature-line | target-line | consider-line
              | switch-line | keep-line | commit-line | cooldown-line
              | remember-line | squad-action-line | routine-action-line
              | plan-action-line ;
bias          = "bias" , number ;                      (* utility scoring *)
weight        = "weight" , number ;                    (* considerations scoring *)
feature-line  = "feature" , name , number , [ curve ] , [ "times" , name ] ;
target-line   = "target" , name , number , [ curve ]   (* utility scoring *)
              | "target" , name , curve ;              (* considerations scoring *)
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
                       | "target" , name , number
                       | "weight" , number ) ;           (* weight: considerations only *)

goal-head     = "goal" , name ;
goal-line     = bias | feature-line | advance-line | plan-line
              | complete-line | deadline-line | goal-target | want-line ;
advance-line  = "advance" , name , number ;
plan-line     = "plan" , name , { name }              (* 1 to 8 actions *)
              | "plan" , "auto" ;                     (* level 18, section 21 *)
complete-line = "complete_at" , number ;
deadline-line = "deadline" , uint ;
goal-target   = "target" , name , number ;

mode-head     = "mode" , name ;
mode-line     = "legal" , name , { [ "," ] , name }   (* commas or spaces *)
              | "style" , name
              | "bias" , name , number
              | "min_stay" , uint
              | transition-line ;
transition-line = "transition" , ( name | "*" ) , "->" , name ,
                  [ "when" , condition , { "and" , condition } ] ,
                  [ "after" , uint , ( "pulse" | "pulses" ) ] ;
condition     = name , op , number | "interrupt" | "not" , "interrupt" ;
op            = "<" | "<=" | ">" | ">=" ;

(* Level 16, section 19 *)
squad-line    = "token" , name , "max" , uint , [ "per_target" ]   (* any order after the name *)
              | "role" , name , [ "max" , uint ] , [ "prefer" , name ] ;
squad-action-line = "needs_token" , name | "token_priority" , name
              | "role_bias" , name , number | "only_role" , name , { name } ;

(* Level 17, section 20 *)
need-decl     = "need" , name , "decay" , number ,
                [ "satisfied_by" , name , number , { name , number } ] ;
routine-action-line = "need" , name , number , [ curve ]
              | "feature" , "need." name , number , [ curve ]  (* one word: need.<name> *)
              | "issue" , name , { ( "priority" | "expires" ) , uint } ;
schedule-line = "schedule" , name , { ( "period" , number | "offset" , name ) } ;
block-line    = "block" , range , name , [ clauses ] ;
range         = number , ".." , number ;                     (* one word: 6..9 *)
clauses       = clause , { [ ";" ] , clause } ;
clause        = "legal" , name , { [ "," ] , name }
              | "bias" , name , number
              | "for" , name , { [ "," ] , name } ;          (* block lines only *)
when-line     = "when" , "order" , "=" , ( name | "none" ) , clauses ;
ignore-line   = "ignore_orders" , "when" , condition , { "and" , condition } ,
                "cost" , number ;

(* Level 18, section 21 *)
plan-action-line = "pre" , facts | "eff" , facts | "cost" , number
              | "cost_feature" , name , number , [ curve ] , [ "times" , name ] ;
want-line     = "want" , facts ;
facts         = fact , { [ "," ] , fact } ;
fact          = [ "!" ] , name ;                             (* one word: !door_open *)
```

Keyword parameters (`lo=`, `hi=`, `at=`, `mid=`, `k=`) are single words
with no spaces around `=` and MUST appear in the order shown. In a feature
line `times NAME`, if present, MUST be the last two words, and `curve`, if
present, MUST come right after the weight.

In a transition line `->`, `<`, `<=`, `>` and `>=` need no spaces around
them (`calm->alert when noise>0.3` is the same line as `calm -> alert when
noise > 0.3`): before splitting into words, every `->` and every `<`, `>`
(with a following `=`, if any) is surrounded by spaces. A transition MUST
have a `when` part or an `after` part (or both), at most 8 conditions, and
`after` at most 1000000.

### 4.1 Dispatch

For each line, with `head` its first word, the first matching rule applies:

1. Inside a style block (section 7), a line whose `head` is an action name,
   or is not `action`, `goal`, `style`, `mode` or `transition`, is a **style
   line**. (So an action may be called `goal`, and inside a style block a
   line starting with it is a style line.)
2. `transition` is a transition line (section 9.2), anywhere after the
   `modes` setting (an error before it).
3. `mode` starts a mode block (section 9.3).
4. Inside a mode block, `legal`, `style`, `bias` and `min_stay` are mode
   lines; `action` and `goal` are errors (mode blocks come last); any other
   line without `=` is an error. A line with `=` falls through to rule 18
   (and is an error there, because settings come before the first action).
5. `min_stay` outside a mode block is an error.
6. `range`, `target_range` **when the line has no `=`**: a declared range
   (section 11).
7. `style` starts a style block.
8. `action` starts an action block. It is an error inside or after a style
   block, or after the first goal.
9. `goal` starts a goal block.
10. `target` inside a goal block is a goal target line.
11. `advance`, `plan`, `complete_at`, `deadline` are goal lines; outside a
    goal block they are an error.
12. Under `scoring = considerations`, outside a goal block: `feature` and
    `bias` are errors (section 6.3).
13. `weight`: a line of the last declared action; an error in a goal or
    style block, before any action, or under utility scoring.
14. Under `scoring = considerations`, `target` outside a goal block is a
    considerations target line (`target NAME curve ...`) of the last action.
15. `feature`: in a goal block a goal feature line, otherwise a line of the
    last declared action (an error before the first action, or before the
    `features` setting).
16. `target` (outside a goal): a line of the last declared action.
17. `consider`, `remember`: lines of the last declared action; an error in a
    goal block or before any action. `min_commit`, `cooldown`, `switch_cost`,
    `keep_bonus` **when the line has no `=`**: lines of the last declared
    action (an error in a goal block or before any action). With an `=` the
    line is a setting, so `switch_cost = 1.5` is the global setting and
    `switch_cost 1.5` the action's own. `bias`: in a goal block the goal's
    bias, otherwise the last action's.
18. Anything else is a setting and MUST contain `=`.

The routine lines (section 20) are not dispatched here: they were taken
out before parsing. Rules for the other lines added at levels 16 and 18 sit
between the rules above in this order: after rule 11, `want` (a goal line;
an error outside a goal block) and then `pre`, `eff`, `cost`, `cost_feature`
(lines of the last declared action; an error in a goal block or before any
action); after the action lines of rule 17 and before its `bias`, `token`
and `role` (squad header lines; an error after the first action or in a goal
block) and then `needs_token`, `token_priority`, `role_bias`, `only_role`
(lines of the last declared action; an error in a goal block or before any
action). Inside a style block rule 1 still comes first, and inside a mode
block rule 4.

The order of blocks is therefore: settings, declared ranges, squad lines,
need declarations and transitions; actions; style blocks; goals; mode
blocks (transition lines may also appear among the mode blocks; schedule,
block, order and `ignore_orders` lines may appear anywhere, section 20.1).

## 5. Settings

Settings MUST come before the first `action` line, each key at most once.
Values are trimmed. Unknown keys are errors.

| Key | Value | Required / default | Meaning |
|---|---|---|---|
| `brain_version` | uint >= 1 | required | The brain's own version, for the game's bookkeeping. |
| `schema_version` | uint >= 1 | required | Version of the feature schema. An adapter MUST declare the same value. |
| `min_format` | uint 1..=20 | 20 | The lowest brain feature level an engine must support (section 14). `min_abi` is the old name and is still read; if both are given the later line wins. |
| `confidence_threshold` | number 0..=1 | required | Below this confidence (or, under considerations, this score) the supervisor picks `safe_action` (decision-math 10). |
| `switch_cost` | number 0..=1000000 | 0 | Subtracted from every verb except the character's current one. |
| `variety` | uint 1..=8 | 1 | With a non-zero `variety_seed`, draw among the N most likely verbs. |
| `waypoint_slots` | uint 1..=8 | 8 | How many of the 8 waypoint slots are considered. |
| `safe_action` | action name | required | The supervisor's fallback verb. |
| `survive_action` | action name | `safe_action` | Forced while the game raises an interrupt. |
| `features` | list of names, 1..=4096 | required | The game's per-character inputs, in column order. Distinct. |
| `target_features` | list of names, 1..=16 | none | Per-target inputs (first 4 inline in `EktNpcCandidates`/`EktCandidate`; 5..=16 via `EktTargetFeaturesExtra`, feature level 20). Distinct. |
| `events` | list of names, 1..=64 | none | Event names the game pushes into a character's memory (life path). Distinct. |
| `styles` | list of names, 1..=8 | one style, `default` | Playstyles. The first is the default: its weights are the action blocks. |
| `interrupt_style` | style name | none | The style a row is scored with while its interrupt flag is up. Requires `styles`. |
| `goal_weight` | number 0..=1000000 | 1.0 | Scale of the active goal's `advance` term (life path). |
| `plan_bonus` | number 0..=1000000 | 0 | Added to the verb that is the active plan's next step (life path). |
| `plan_len` | uint 1..=8 | 4 | The most steps a goal's plan may have. |
| `interrupt_goal` | goal name | none | The goal forced while the interrupt flag is up (life path). |
| `scoring` | `utility` or `considerations` | `utility` | How verbs are scored (section 6.3). |
| `temperature` | number 0..=1000000 | 0 | Considerations only: 0 puts all probability on the best score; above 0 the probabilities are a softmax of `score / temperature`. An error under utility scoring (reported at its line, after the last line is read). |
| `modes` | list of names, 1..=32 | none | The brain's modes (section 9); the first is the initial mode. Distinct. |
| `role_switch_cost` | number 0..=1000000 | 0 | Squad (section 19): extra rank of last pulse's holder of a role. |
| `target_switch_cost` | number 0..=1000000 | 0 | Squad: every target but last pulse's ranks this much lower. |
| `target_keep_bonus` | number 0..=1000000 | 0 | Squad: last pulse's target ranks this much higher. |
| `target_min_commit` | uint 0..=1000000 | 0 | Squad: pulses a character stays on its target while it is nominated and legal. |
| `facts` | list of names, 1..=64 | none | The planner's world facts (section 21); fact `k` is bit `k` of a fact word. Distinct. |
| `plan_nodes` | uint 1..=1024 | 256 | The planner's node cap per search. Requires `facts` (checked at the last line). |

These keys are refused with a hint: `weights` and `hidden_dims` (an
unlabeled weight matrix is not a text brain), `actions` (actions are
blocks), `style_count` (styles are named).

`safe_action`, `survive_action`, `interrupt_goal` and `interrupt_style` are
resolved at the end of the file, so they may name blocks declared later.

`scoring` MUST come before the first action line (like every setting), so it
is known when the actions are read; it changes which action lines are valid.

## 6. Actions

`action NAME` declares a verb; its id is its position (0, 1, ...) among the
action lines. Names are distinct. Every action MUST be declared before the
first `style`, `goal` and `mode` block. An action's lines:

| Line | Rules | Meaning |
|---|---|---|
| `bias B` | utility only; once; abs(B) <= 1000000 | Added to the verb's score. Default 0. |
| `weight W` | considerations only; once; 0 <= W <= 1000000 | The verb's priority (default 1): its score is `W` times the product of its considerations. `weight 0` vetoes the verb. |
| `feature F W [curve ...] [times P]` | utility only (in actions); F, P features; abs(W) <= 1000000; the same input column at most once per action | `W * column` is added to the score (below). |
| `target T W [curve ...]` | utility; T a target feature; abs(W) <= 1000000; once per (action, T) | For each nominated target, `W * curve(T)` is added to the target's term (decision-math 7). |
| `target T curve ...` | considerations; T a target feature; once per (action, T) | For each nominated target, a consideration `curve(T)` (decision-math 5.2). |
| `consider F curve ...` | F a feature (not a derived column); any number per action, at most 256 in the brain | Utility: a factor `clamp(curve(F), 0, 1)` on the verb's probability, 0 vetoes the verb (decision-math 8). Considerations: one of the verb's considerations. |
| `switch_cost C` | once; 0 <= C <= 1000000 | Replaces the global `switch_cost` for switching **to** this verb. |
| `keep_bonus K` | once; 0 <= K <= 1000000 | Added while this is the character's current verb. |
| `min_commit P` | once; P <= 1000000 | Once chosen, the verb holds for P pulses (decision-math 8). |
| `cooldown P` | once; P <= 1000000 | After leaving the verb it stays out for P pulses. |
| `remember E W [fade]` | E an event; abs(W) <= 1000000; once per (action, E); at most 256 in the brain | Life path: W is added while E is in the character's memory (scaled by recency with `fade`). |
| `needs_token`, `token_priority`, `role_bias`, `only_role` | section 19 | Squad lines. |
| `need`, `feature need.<name>`, `issue` | section 20 | Routine lines. |
| `pre`, `eff`, `cost`, `cost_feature` | section 21 | Planner lines. |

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

### 6.2 What an action block means (utility scoring)

A utility text brain is one linear layer: for every action `a` and column
`c`, `W[c][a]` is the weight of the `feature` line of `a` that uses column
`c` (0 when there is none), and `b[a]` is its bias. The score of `a` for a
row is `b[a] + sum over c of row[c] * W[c][a]`, in the exact order
decision-math 5.1 fixes. Target weights `TW[a][k]`, consider lines, per-action
rules and memory lines are stored beside it.

The `target` lines (and `target_features`) also score the candidate lists
of the args call `ekt_think` (decision-math section 14a): a candidate is a
target slot that comes in a list of any length, so candidate scoring needs
no keyword and no new feature level.

### 6.3 Considerations scoring

```text
scoring = considerations
temperature = 0            # optional; 0 = always the best score
target_features = dist

action attack
  weight 2.0
  consider ammo curve step at=0.2
  consider hp curve logistic mid=0.4 k=10
  target dist curve points 0:1 30:0
```

Under `scoring = considerations` ("infinite axis" utility) a verb's score is
its `weight` times the product of its **considerations**, each a curve output
clamped to 0..1, so every score lies in `[0, weight]` and the scores of
different verbs compare directly. The considerations of a verb are its
`consider` lines and its `target` lines (decision-math 5.2). The rules:

* `feature` and `bias` lines are errors in actions (goals keep theirs: the
  life path adds them as under utility).
* Each action has a `weight` (default 1), stored where a utility brain keeps
  its bias, so a binary brain carries it as the layer bias.
* A `target` line is `target NAME curve ...` (no weight; it is stored as
  target weight 1 with the curve).
* A style line is `<action> weight <number>` (0..=1000000) and nothing else:
  styles change only weights.
* A considerations brain has exactly one layer and no feature weights; the
  binary reader refuses one that breaks this (replay-v7 2.2).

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
and memory are shared by all styles. Under considerations a style line is
`<action> weight <number>` (section 6.3).

A style block ends at a `style`, `goal` or `mode` line; an `action` line or a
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

Goals are read only by a think call that is given a life table (C
`ekt_think` with `life`), which keeps a goal per character in a resident
table; a call without one ignores them (lint `life-only`). At most 64 goals, distinct names, all after the
actions. Lines:

| Line | Rules | Meaning |
|---|---|---|
| `bias B` | once; abs(B) <= 1000000 | Attractiveness bias. |
| `feature F W [curve ...] [times P]` | once per column per goal | Attractiveness `bias + sum(column * W)`; may create derived columns. |
| `advance A X` | A an action; abs(X) <= 1000000; once per action | While active, `goal_weight * X` is added to A; choosing A adds `max(X, 0)` to progress. |
| `plan A1 ... An` | once; 1 to 8 actions, at most `plan_len` | The plan; its next step gets `plan_bonus`. |
| `target T W` | T a target feature; once per T | Picks the target the goal is aimed at (decision-math 12). |
| `want F1, !F2 ...` | section 21 | Facts the goal wants; requires `plan auto`. |
| `plan auto` | section 21; instead of a `plan` line | The planner fills the plan. |
| `complete_at P` | required, except for a `plan auto` goal; 0 < P <= 1000000 | Progress at which the goal is done and a new one is picked. A `plan auto` goal without it reads 1000000 (it is done when its wants hold). |
| `deadline D` | uint; 0 = none | Pulses after which an unfinished goal is dropped and re-picked. |

## 9. Modes

```text
modes = unaware, suspicious, alert          # the first is the initial mode
transition unaware -> suspicious when noise > 0.3
transition suspicious -> unaware when noise < 0.1 after 8 pulses
transition * -> alert when seen > 0.5
transition * -> alert when interrupt

mode alert
  legal chase, shoot, take_cover
  style aggressive
  bias shoot 0.5
  min_stay 10
```

Modes are named states of a character with rules for moving between them.
The game keeps each character's mode the way it keeps its current verb: it
sends `mode_id` and `mode_age_pulses` in the candidate row and stores what
the call returns (`ekt_thinker_modes`; decision-math 4.4). A brain without
`modes` has no modes and every row MUST send zeros.

### 9.1 `modes`

`modes = a, b, ...` (a setting, so before the first action) lists 1 to 32
distinct mode names; mode `i` has id `i`, and mode 0 is the initial mode (a
fresh character sends `mode_id = 0`, `mode_age_pulses = 0`).

### 9.2 Transitions

`transition FROM -> TO [when C1 and C2 ...] [after N pulses]` (grammar in
section 4), anywhere after the `modes` setting, in the header or among the
mode blocks:

* `FROM` is a listed mode or `*` (any mode other than `TO`); `TO` a listed
  mode, not equal to `FROM`.
* A condition is `FEATURE OP NUMBER` (a base feature, not a derived column;
  the number finite), `interrupt` or `not interrupt` (the row's interrupt
  flag). Conditions are joined with `and`; at most 8.
* `after N pulses` (or `pulse`): the character must have been in the mode
  at least N pulses (N <= 1000000).
* A transition needs `when` or `after` (or both); the same transition (equal
  from, to, conditions and `after`) may not be listed twice; at most 256
  transitions. Their order is the file order, and it is normative: the
  first that applies fires (decision-math 4.4).

### 9.3 Mode blocks

`mode NAME` starts the block of a listed mode, after every action, style and
goal block, at most one block per mode; a mode without a block changes
nothing but the transitions that name it. Its lines, each at most once
(`bias` once per verb):

| Line | Rules | Meaning |
|---|---|---|
| `legal A1, A2 ...` | actions, separated by commas or spaces, distinct, at least one | Only these verbs may be played in the mode (on top of the game's legal list). |
| `style S` | a listed style (needs `styles`) | The style rows in this mode are scored with (the brain's `interrupt_style` still wins while the interrupt flag is up). |
| `bias A B` | A an action; abs(B) <= 1000000 | Added to A's score in this mode. |
| `min_stay P` | uint <= 1000000 | A character stays at least P pulses before a transition without an `interrupt` condition may take it out. |
| `transition ...` | section 9.2 | A transition line (it does not belong to the block). |

## 10. The adapter's perception fields

An adapter field (section 15) whose name starts with `perceive.` is fed by
the perception and memory helpers ([perception-v1.md](perception-v1.md)):
`perceive.suspicion`, `perceive.seen`, `perceive.seen_player`,
`perceive.last_seen_age`, `perceive.last_seen_dist`, `perceive.heard_noise`,
`perceive.hurt`, `perceive.searched_nearby`, `perceive.has_last_known`,
`perceive.max_threat`. Any other name after `perceive.` MUST be refused. To
the brain and the decision these are ordinary fields; the name only lets
`ekt_memory_bind` find the column each output is written to. Target
features named `familiarity` and `threat` are filled the same way.

## 11. Declared ranges

```text
range hp_ratio 0 1
target_range distance 0 50
```

`range FEATURE LO HI` and `target_range TARGET_FEATURE LO HI` declare the
values a feature (a base feature, or a target feature) takes. They are
**annotations**: the lint pass reads them (section 13), the loader checks
them, and nothing else does. They are not stored in the binary brain, are not
part of brain equality, and change no decision. Rules: in the header (before
the first action), after the `features` (or `target_features`) setting that
declares the name; `LO` and `HI` finite with `LO < HI`; at most one `range`
per feature and one `target_range` per target feature.

## 12. End-of-file checks

After the last line, in this order (errors are reported at the line given):

1. `brain_version`, `schema_version`, `confidence_threshold`, `features`
   present (reported at the last line).
2. At least one action; at most 4096 features and 4096 actions (last line).
3. `safe_action` present (last line) and an action (its line);
   `survive_action`, if given, an action (its line).
4. Each goal, in order: a `plan auto` goal has a `want` line (the goal's
   line), a `want` line has `plan auto` (the `want` line), a `plan auto`
   goal needs an action with an `eff` line (the goal's line); then the goal
   has `complete_at` (unless it is `plan auto`) and a plan of at most
   `plan_len` steps (the goal's line).
5. `interrupt_goal`, if given, is a goal (its line).
6. The per-action rules, timing, memory and `variety` pass their range
   checks (last line).
7. `interrupt_style`, if given, is a style (its line) and needs `styles`
   (its line).
8. `temperature` needs `scoring = considerations` (its line); the
   considerations rules of section 6.3 hold (last line).
9. Squad: an action with `token_priority` has `needs_token` (last line); a
   role's `prefer` names a feature (the role's line); the squad lines pass
   their range checks (last line).
10. The modes pass their checks: names, a `legal` list that fits the brain
    and names at least one verb, a `style` that exists, transitions that
    name existing modes and features (last line).
11. Planner: `plan_nodes` needs `facts` (last line); at most 64 actions
    with an `eff` line (last line); the planner lines pass their checks
    (last line).
12. Routines (section 20), after everything above: a routine line's errors
    are reported only once the rest of the brain has loaded, at the routine
    line's own line.

## 13. Errors

A loader MUST refuse every text that breaks a rule of this document and
MUST NOT keep any part of it. Through the C ABI a refused brain or adapter
returns `EKT_STATUS_INVALID_ARGUMENT` (2) and a NULL handle. The reference
engine reports the first error as `brain line N: message` (an adapter:
`adapter line N: message`); an implementation SHOULD report the same line,
and its message is free. The conformance vectors list the reference line and
message of each refusal (`brain_reject/*`, `adapter_reject/*`).

The lint pass (`ekt_brain_lint`) never refuses a brain and is not part of
conformance. Its codes, for reference: `life-only`, `unread-feature`,
`unread-target-feature`, `unused-event`, `never-legal`, `never-wins`,
`curve-range`, `idle-style`, `saturating-weights`, `twin-actions`,
`idle-variety`, `unreachable-mode`, `mode-no-legal`, `mode-no-exit`,
`min-stay-exit`, `mode-condition-range`, `idle-mode-bias`, `min-format`
(section 14); squad:
`squad-only`, `unused-token`, `token-on-supervisor`, `unused-role`,
`unreachable-role`, `no-default-role`, `role-limited-supervisor`; routines:
`routine-only`, `schedule-gap`, `schedule-overlap`, `need-unread`,
`need-unsatisfied`, `order-never-issued`, `order-unread`; planner:
`fact-never-set`, `impossible-pre`, `unreachable-want`. The score and
range checks read the declared ranges of section 11.

## 14. Versioning and `min_format`

`min_format` declares the lowest **feature level** an engine must support to
load the brain. An engine MUST refuse a brain whose `min_format` is above its
own level (this engine: 20) and MUST accept every lower value. The level is a
declaration only: an engine does not check that the file's lines fit it, so
authors SHOULD set it to the level of the newest construct they use. The
reference lint does check it: `min-format` names each construct whose
level is above the declared one, its line and the level it needs, and
`ekit_core::lint::format_needs` lists every construct a brain uses with
its level (the table below, and 16 to 18 for the reference engine's squad,
routine and planner sections, which are outside this document). The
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
| 14 | `scoring = considerations`, `temperature`, `weight` |
| 15 | `modes`, `transition`, `mode` blocks (`legal`, `style`, `bias`, `min_stay`) |
| 16 | Squad lines: `token`, `role`, `needs_token`, `token_priority`, `role_bias`, `only_role`, `role_switch_cost`, `target_switch_cost`, `target_keep_bonus`, `target_min_commit` |
| 17 | Routines: `schedule`, `block`, `need` (declarations and terms, `feature need.<name>`), `issue`, `when order`, `ignore_orders` |
| 18 | The planner: `facts`, `plan_nodes`, `pre`, `eff`, `cost`, `cost_feature`, `want`, `plan auto` |
| 19 | Source map (`EKIT-BRAINHASH v1` and positional rule ids) |
| 20 | More than 4 `target_features` (`5..=16`, binary brain format 20) |

`range` and `target_range` lines and the adapter's `perceive.` fields have no
level of their own (they change nothing a decision reads); they arrived with
level 15, so a brain that uses them SHOULD declare 15.

A new keyword raises the level. The **language version** (1) changes only if
text that loads today would change meaning; composition (`include`, `const`,
`override`) is resolved before loading and has no level. No construct of
levels 14 to 18 changed the meaning of an older text, so the language is
still version 1: the new keywords were errors before, an action named
`block`, `need` (or any routine keyword) still starts a style line, and
`plan auto` is a one-step plan when the brain has an action called `auto`.

## 15. Limits

| Limit | Value |
|---|---|
| Name length | 1..=256 bytes |
| Features, actions | 1..=4096 each |
| Derived columns | 64 (features + columns <= 4096) |
| Target features | 16 (`4` inline + `12` via side arrays; <= 4 stays binary format 19) |
| Styles | 8 |
| Goals | 64 |
| Plan steps (`PLAN_LEN`) | 8 (`plan_len` 1..=8, default 4) |
| Events | 64 |
| `remember` lines | 256 |
| `consider` lines | 256 |
| Modes | 32 |
| Transitions | 256 |
| Conditions per transition | 8 |
| Curve points | 2..=8 |
| Weight, bias, curve parameter magnitude | 1000000 |
| `temperature` | 0..=1000000 |
| `min_commit`, `cooldown`, `min_stay`, `after` | 1000000 pulses |
| `include` depth | 8 |
| `variety` | 1..=8 |
| Token pools, roles | 16 each |
| Token pool or role `max` | 1..=1000000 |
| `target_min_commit` | 1000000 pulses |
| Needs | 8 |
| Need terms (`need` lines in actions) | 256 |
| Schedule blocks | 32 |
| `when order` lines | 64 |
| `issue` lines | one per action |
| `priority`, `expires` | 1000000, 1..=1000000 |
| `period` | above 0, at most 1000000 |
| Facts | 64 |
| Actions with an `eff` line | 64 |
| `cost_feature` lines | 256 |
| `plan_nodes` | 1..=1024 (default 256) |
| Per call (C ABI): targets / waypoints / legal verbs per row | 32 / 8 / 64 |

## 16. The observation adapter

An adapter maps the game's raw fields onto the brain's features, so the game
can send what it has (`health` 0..100) and the brain can read what it wants
(`hp_ratio` 0..1):

```text
schema_version = 1
map health -> hp_ratio scale=0.01 bias=0.0 default=1.0
map danger -> threat_level
map perceive.suspicion -> suspicion
```

Lexical rules are those of section 2 (BOM, CRLF, `#` comments, trimming).
Lines:

* `schema_version = N`: required, once; MUST equal the brain's
  `schema_version` (otherwise the whole adapter is refused).
* `map FIELD -> FEATURE [scale=S] [bias=B] [default=D]`: a line starting
  with `map ` (with one space). `FIELD` is the trimmed text before `->`: 1 to
  256 bytes, no whitespace, distinct; a field starting with `perceive.` MUST
  name a perception output (section 10). `FEATURE` is a feature of the brain,
  fed by at most one field. Parameters are `key=value` words in any order,
  each at most once, finite numbers; defaults `scale=1`, `bias=0`,
  `default=0`. At least one `map` line.

Field `i` is the `i`-th `map` line; a raw row has exactly that many floats.
A feature no field maps reads 0. Row adaptation is in decision-math 4.1.

## 17. Canonical text form (informative)

`Brain::to_text` writes a single-layer brain back as text: the header
`# Ekit Brain v1 (utility)`, every setting with numbers in shortest
round-trip form (`scoring`, `temperature` and the squad settings when set),
the declared ranges after the `features` and `target_features` lines, the
`token` and `role` lines, `modes`, the need declarations, `facts` and a
non-default `plan_nodes`, then each action with
non-zero lines only (its squad, routine and planner lines included), the
style blocks (only values that differ from the default), the goals (with
`want` and `plan auto`), then the transitions, the mode blocks, and last the
schedule and its blocks, the `when order` lines and `ignore_orders`. Loading that text gives an equal brain. Multi-layer (trained)
brains have no text form.

## 18. Brain hash and source map (binary brain format 19)

### 18.1 Brain hash (EKIT-BRAINHASH v1)

The brain hash names a brain by what it decides. It is SHA-256 (FIPS
180-4) of the 18 bytes `EKIT-BRAINHASH v1` followed by one zero byte, then
the brain's binary form (`UAEBRN01`, format 19) **with an empty source
map** (file count 0, rule count 0; 18.2). `ekt_brain_hash` returns the 32
bytes. Consequences:

* comments, blank lines, spacing and indentation, the order of an action's
  `feature` lines (they fill one weight matrix), `range` / `target_range`
  lines, `include` / `const` / `override action` structure, and the file a
  line came from do **not** change the hash;
* any change that can change a decision or a name does: a weight or bias, a
  curve or its parameters, the order of the curve columns (first use), the
  order of `consider` lines (their product is taken in file order), the
  order or names of actions, features, styles, goals or modes, any setting.

A later binary format MUST keep computing EKIT-BRAINHASH v1 over the
format-19 bytes (or over format-20 bytes with empty source map when `target_features > 4`). The conformance suite
pins the hash of every brain vector (`brain_hash`).

### 18.2 Source map

Format 19 adds, after the planner section and before the style names:

```text
u32 file_count            (<= 4096)
file_count x { u32 len (<= 256), len bytes UTF-8, 0 to 3 zero bytes
                          to a multiple of 4 }   file 0 = the brain file's
                          own name (empty for a brain parsed from a buffer),
                          then each included file's name as its include line
                          wrote it, in first-use order
u32 rule_count            (<= 2^20)
rule_count x { u32 rule_id, u32 file, u32 line, u32 column }
```

Rules are sorted by strictly increasing `rule_id`; `file < file_count`;
`line` and `column` count from 1 (`column` is that of the line's first
character that is not white space, in characters). A reader MUST refuse a
map that breaks these rules. Formats 9 to 18 have no source map and load
with an empty one.

A **rule id** is `kind << 28 | a << 14 | b` with `a, b < 16384`:

| kind | `EKT_RULE_*` | the line | a | b |
|---|---|---|---|---|
| 1 | `ACTION` | `action <name>` | action id | 0 |
| 2 | `TERM` | an action's `feature` line | action id | input column |
| 3 | `CONSIDER` | a `consider` line | its index in file order | 0 |
| 4 | `TARGET` | an action's `target` line | action id | target feature |
| 5 | `CURVE` | the first line that made a curve / `times` column | curve index | 0 |
| 6 | `MIN_COMMIT` | an action's `min_commit` line | action id | 0 |
| 7 | `COOLDOWN` | an action's `cooldown` line | action id | 0 |
| 8 | `STYLE` | a line of a `style` block | style id (1 to 7) | `action << 13 \| slot` |

A `STYLE` id is packed as `8 << 28 | a << 25 | b` (`b < 2^25`: action id
`< 4096`, slot `< 8192`). The slot is the input column of an `<action>
feature` line (a curve column included; columns `< 0x1ff0`), `0x1fff` for
`<action> bias` (`<action> weight` under `scoring = considerations`),
`0x1ff0 + k` for `<action> target <k>` when `k < 4` (`STYLE_SLOT_TARGET`),
and `0x1f00 + (k - 4)` for `<action> target <k>` when `4 <= k < 16`
(`STYLE_SLOT_TARGET_EXT`, avoiding collision with `0x1fff`). Binary format 20
(`UAEBRN01`, format `20`) uses the same binary layout as format 19 while
allowing `n_target` up to `16` and emitting format `19` whenever `n_target <= 4`.
Readers MUST refuse `n_target > 4` in formats `< 20` and `n_target > 16` in
format `20`. A reader MUST refuse a `STYLE` id with style 0 or 8 and more.

An id is **positional**: it names a rule by the action id, input column,
curve index, `consider` index or style id it has in one brain. It stays
the same when comments, blank lines or unrelated blocks are edited, but
inserting or reordering actions, features, curve columns, `consider` lines
or styles can give an id to another rule. A rule id is therefore only
valid together with the brain hash (18.1) of the brain that produced it;
resolving an id against a brain with another hash is unsupported (the
result is unspecified). A tool that keeps rule ids (a replay viewer, a
desync report) MUST keep the brain hash with them and compare it before
resolving (`ekt_brain_hash`; the reference engine's
`Brain::rule_for_hash` does both).

The why snapshot (`EktWhy`) carries the rule id of each top verb's action
line (no span), and the rule id and span of each term's line and each
veto's `consider`, `min_commit` or `cooldown` line. A feature term's line
is the row's style's `<action> feature` line when that style set the
weight, else the action's own `feature` line. `ekt_brain_rule_span` and
`ekt_brain_name` (`EKT_NAME_SOURCE_FILE`) resolve them.

## 19. Squad lines (level 16)

```text
role_switch_cost = 0.3
target_switch_cost = 0.2
target_keep_bonus = 0.3
target_min_commit = 2
token attack_player max 2          # a pool of 2 tokens per batch
role leader max 1 prefer leadership
role support                       # no max: everyone left

action attack
  needs_token attack_player
  token_priority aggression
action command
  only_role leader
  role_bias leader 0.5
```

Squad lines decide something between the characters of one call. They take
effect only in the squad call (C `ekt_thinker_think_squad`), which carries
one `EktSquadRow` per character; every other think call ignores them. What
they do is described in the reference engine (`coord.rs`): after every row
has picked its verb, each pool hands out at most `max` tokens (per target
with `per_target`) and a row without one takes its next-best legal verb;
rows with the same `squad_id` share out the roles, role by role in
declaration order; the target settings keep a character on last pulse's
target.

Header lines (before the first `action`, not in a goal block):

| Line | Rules |
|---|---|
| `token NAME max N [per_target]` | `max` required, 1..=1000000; `max` and `per_target` each at most once, in either order; NAME distinct; at most 16 pools. Pool `i` is the `i`-th `token` line. |
| `role NAME [max N] [prefer F]` | `max` 1..=1000000 (none: the role takes every member left when its turn comes); `prefer` a feature (ranks members, highest first; none: by `npc_id`); each at most once, in either order; NAME distinct; at most 16 roles. Role `i` is the `i`-th `role` line, and roles are filled in that order. |

The four settings `role_switch_cost`, `target_switch_cost`,
`target_keep_bonus` and `target_min_commit` are in section 5.

Action lines (each at most once per action unless stated):

| Line | Rules | Meaning |
|---|---|---|
| `needs_token P` | P a declared pool | The verb needs one of P's tokens. |
| `token_priority F` | F a feature; the action has `needs_token` (end-of-file check) | Ranks rows for P's tokens after score. |
| `role_bias R B` | R a declared role; abs(B) <= 1000000; once per (action, R); an error under `scoring = considerations` | Added to the verb's score for R's holders. |
| `only_role R1 R2 ...` | declared roles, separated by spaces, at least one | The verb is legal only for holders of these roles. |

## 20. Routines (level 17)

```text
need hunger decay 0.02 satisfied_by eat 0.25
need energy decay 0.01 satisfied_by sleep 0.06 rest 0.02

action eat
  need hunger 5.0 curve logistic mid=0.4 k=10
action sleep
  feature need.energy 4.0
action order_attack
  issue attack_point priority 1 expires 6

schedule day_hour period 24 offset schedule_offset
block 22..6 night legal sleep, rest; bias sleep 1.0
block 13..14 siesta legal rest; for night_owl
when order = attack_point legal advance, fire; bias fire 0.5
when order = none bias patrol 0.2
ignore_orders when threat > 0.8 and not interrupt cost 2.5
```

Schedules, needs and orders. A schedule reads only features, so it applies
on every think call. Needs and orders read and write the game's
`EktRoutineRow` (needs, groups, the active order) and an order board; they
take effect in the routine call (C `ekt_thinker_think_routine`). What they
do is described in the reference engine (`routine.rs`): the schedule's time
is `clock + offset` wrapped into `[0, period)`, the first block that holds
it (half-open, `lo <= t < hi`, or across the wrap when `lo > hi`) and
applies to the row's style narrows the legal verbs and adds its biases; a
need rises by `decay` each decided pulse and falls by the chosen verb's
`satisfied_by` amount, clamped to `[0, 1]`; a winning verb's `issue` line
posts its order to the group the character leads, active from the next
pulse for `expires` pulses; the group's members read it with `when order`
lines.

### 20.1 Taking the routine lines out

Before parsing, every composed line whose code part has one of these first
words is a **routine line**, unless the first word is the name of an
action (declared anywhere in the text by an `action NAME` line, so a style
line that starts with an action called `block` stays a style line):
`schedule`, `block`, `when`, `ignore_orders`, `need`, `issue`, and
`feature` when its second word starts with `need.` and is not a name listed
in `features`. Routine lines are replaced by empty lines (line numbers do
not change), so the parser of sections 4 to 11 never sees them.

A routine line belongs to the action block it sits in: the block starts at
an `action` line and ends at the next `style`, `goal`, `mode`,
`transition` or `override` line, or at a `schedule`, `block`, `when` or
`ignore_orders` line. Need declarations (`need NAME decay ...`) MUST come
before the first `action` line; need terms and `issue` lines MUST be inside
an action block; `schedule`, `block`, `when` and `ignore_orders` lines may
appear anywhere (a `block` may come before its `schedule` line).

The routine lines are read after the rest of the brain has loaded (so their
errors come after every error of the rest), in three passes over them in
file order: the need declarations; then need terms, `issue` and `schedule`
lines; then `block`, `when` and `ignore_orders` lines. Then a schedule MUST
have at least one block (the `schedule` line).

### 20.2 Lines

`clauses` are words separated by whitespace and commas, with `;` as an
optional separator between clauses; a clause keyword (`legal`, `bias`,
`for`) ends the list before it. In `when` and `ignore_orders` lines `=`,
`<`, `<=`, `>` and `>=` need no spaces around them.

| Line | Rules | Meaning |
|---|---|---|
| `need N decay D [satisfied_by A1 X1 A2 X2 ...]` | header; N not `none`, distinct, at most 8 needs; 0 <= D <= 1; each A an action, at most once, 0 < X <= 1 | Need `i` is the `i`-th declaration and `EktRoutineRow.needs[i]`. |
| `need N W [curve ...]` (in an action) | N a declared need; abs(W) <= 1000000; once per (action, N); at most 256 in the brain | `W * curve(value)` (no curve: `W * value`) is added to the verb's score. |
| `feature need.N W [curve ...]` (in an action) | the same line written as a feature line; no `times` | As above. |
| `issue O [priority P] [expires E]` (in an action) | O a name other than `none`; P 0..=1000000 (default 0); E 1..=1000000 (default 1); one `issue` line per action | When the verb wins, order O is posted to the group the character leads. |
| `schedule C [period P] [offset F]` | one per brain; C and F features (base features, not derived columns), F not C; 0 < P <= 1000000 (default 24) | The clock. |
| `block LO..HI NAME [clauses]` | needs a schedule; LO and HI in `0..=P`, LO != HI (LO > HI wraps); NAME distinct; at most 32 blocks; clauses `legal`, `bias`, `for` | Block `i` is the `i`-th `block` line; the first that holds the time wins. |
| `when order = O clauses` | O a name or `none` (no active order); one line per O; at most 64; clauses `legal` and `bias` only, at least one | What the active order does. |
| `ignore_orders when C1 [and C2 ...] cost K` | one per brain; 1 to 8 conditions as in section 9.2 (`FEATURE OP NUMBER`, `interrupt`, `not interrupt`); 0 <= K <= 1000000 | While the conditions hold, the order's `legal` list does not bind; every verb it leaves out pays K. |

Clauses: `legal A1, A2 ...` (actions, distinct, at least one; at most one
`legal` clause per line), `bias A B` (abs(B) <= 1000000, once per action per
line), `for S1, S2 ...` (listed styles, at least one; the block applies only
to rows scored with them).

An order name travels as its order code, FNV-1a 32 of its bytes
([replay-v11 2.3](replay-v11.md#23-routine-section-format-17); C
`ekt_order_code`), so brains of different roles agree on an order by name
alone.

## 21. The planner (level 18)

```text
facts = door_open, has_medkit, near_player, player_healed
plan_nodes = 64

action fetch_medkit
  pre door_open, !has_medkit
  eff has_medkit, !near_player
  cost 2
  cost_feature medkit_dist 0.1

goal heal_up
  want player_healed
  plan auto
```

A bounded planner fills the plan of a `plan auto` goal on the life path.
The game reports each resident's facts as one 64-bit word (bit `k` = fact
`k`; C `ekt_life_set_facts`). The search, its bounds (`plan_len` steps,
`plan_nodes` expansions per search, the thinker's node budget per call) and
its tie order are described in the reference engine (`plan.rs`).

`facts` and `plan_nodes` are settings (section 5). A `facts` list in a line
below is fact names separated by commas or spaces, each optionally prefixed
with `!` (the fact is false), each fact at most once per line, at least one.

| Line | Rules | Meaning |
|---|---|---|
| `pre FACTS` (in an action) | needs `facts`; once per action | The action applies when these hold. |
| `eff FACTS` (in an action) | needs `facts`; once per action; at most 64 actions with one | The facts the action sets (`!x` clears). An action with `eff` is a planner action. |
| `cost N` (in an action) | needs `facts`; once per action; 0 <= N <= 1000000; default 1 | The action's base cost. |
| `cost_feature F W [curve ...] [times P]` (in an action) | needs `facts`; F and P features; abs(W) <= 1000000; creates a derived column like a feature line (section 6.1); once per (action, column); at most 256 in the brain | `W * column` is added to the action's cost for the row. |
| `want FACTS` (in a goal) | needs `facts`; once per goal; requires `plan auto` | The facts the goal wants. |
| `plan auto` (in a goal) | needs `facts`, a `want` line and a planner action; counts as the goal's `plan` line | The planner fills the plan; `complete_at` is optional (section 8). |

## Revision history

| Revision | Suite | Changes |
|---|---|---|
| 1 | 1.0.0 | Feature level 13. |
| 2 | 2.0.0 | Feature level 15: `scoring = considerations`, `temperature`, `weight` (level 14); modes, transitions and mode blocks (level 15); declared ranges (`range`, `target_range`); the adapter's `perceive.` fields; the lint codes of the semantic lint. The pending-extensions appendix of the README is folded in. Section numbers changed (modes, perception fields and ranges are sections 9 to 11). |
| 3 | 2.3.0 | Section 6.2: target lines also score `ekt_think` candidates. The language and feature level are unchanged. |
| 4 | 2.4.0 | Section 18: the brain hash (EKIT-BRAINHASH v1, always over format-19 bytes) and the source map of binary brain format 19 (positional rule ids, valid with the brain hash; style-block lines). The language and feature level are unchanged. |
| 5 | 2.6.0 | Section 14: the reference lint warns (`min-format`) when `min_format` is below the level a construct needs. The language and feature level are unchanged. |
| 6 | 2.6.0 | Feature level 18: squad lines (level 16, section 19), routines (level 17, section 20: schedules, needs, orders, and how routine lines are taken out before parsing), the planner (level 18, section 21); their grammar, dispatch, settings, end-of-file checks, limits and lint codes. The binary form of formats 16 to 18 is in [replay-v11.md](replay-v11.md). No vector changed. |
| 7 | 2.8.0 | Feature level 20: up to 16 `target_features` (`4` inline + `12` via side arrays), binary brain format 20 (`n_target <= 4` stays format 19; `STYLE_SLOT_TARGET_EXT = 0x1f00` for `k = 4..15`), `format_needs` level 20. |
