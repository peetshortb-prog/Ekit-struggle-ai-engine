# Fatelock decision math, version 3

Status: normative. `DECISION_MATH_VERSION = 3`, document revision 4
(revision history in section 16). Reference: `ekit-core` `thinker.rs`
(`CpuThinker::think_impl`), `modes.rs`, `cpu.rs`, `dmath.rs`, `curve.rs`,
`brain.rs` (`consideration_factor`), `life.rs`. Conformance vectors:
`think/*`, `life/*`, `math/*`.

A decision is a pure function of its inputs: the brain, the adapter, the raw
rows, the candidate rows (each with the character's mode), the decisions the
call starts from and, on the life path, the resident table and the pulse. The engine promises the **same
output bits on every machine**. This document fixes every operation, its
operands and its order; an implementation that follows it produces the
reference engine's bits.

## 1. Arithmetic requirements

1. All `f32` and `f64` operations are IEEE 754 operations, rounded to
   nearest with ties to even. `+ - * /`, comparisons, `abs`, negation and
   conversions between `f32`, `f64` and integers are the only floating
   operations used, plus the engine's own `exp` (section 2).
2. **No fused multiply-add.** `a * b + c` is a rounded product, then a
   rounded sum. Compilers MUST NOT contract (C: `-ffp-contract=off`; MSVC:
   `/fp:precise` or `/fp:strict`; no `-ffast-math`).
3. **Subnormals are kept**: no flush-to-zero and no denormals-are-zero.
   Game hosts often set these modes (x86 MXCSR FTZ/DAZ, Arm FPCR.FZ) on their
   threads for speed. A conforming library MUST decide as if they were off:
   the reference engine saves the thread's float control register on entry to
   every decision call (and in every worker thread), sets IEEE defaults
   (round-to-nearest, no FTZ, no DAZ) when they differ, and restores the
   host's register on return.
4. The platform's `exp`, `pow`, `sin`, etc. MUST NOT be used: they differ
   between C libraries. `round` below is round-half-away-from-zero
   (`f32::round`), computed exactly.
5. `max(a, b)` (`f32::max`) returns the larger value; if one argument is
   NaN it returns the other. Where it is used (section 6) the sign of a zero
   result cannot change any later bit.
6. Sums written `sum(...)` accumulate left to right in the order the
   sequence is written. Where this document says "from -0.0" the accumulator
   starts at -0.0 (this is the same as starting from the first term).
7. Threads: the result MUST NOT depend on how many threads decide a call or
   how its rows are split (rows are independent; sampled traces are kept in
   row order).
8. **The canonical NaN.** IEEE 754 fixes every finite and infinite result,
   but not the sign and payload of a NaN an operation creates (x86 makes
   `0xffc00000`, Arm `0x7fc00000`, WebAssembly either). The engine never
   branches on NaN bits (every test is `is_finite` or a comparison, false
   for any NaN), but it hands some values out bit for bit: every probability
   (`row_scores`) and every decision's `score` is passed through
   `canonical(x)`: if `x` is a NaN (`bits & 0x7fffffff > 0x7f800000`) the
   result is `0x7fc00000`, otherwise `x` unchanged. It is an integer
   operation on the bits, so no compiler may fold it away.

## 2. The engine's `exp`

`exp(x)` for `f32 x`, the same bits everywhere (error within 2 ulp of the
true value for normal results). Constants (all `f32`):

| Name | Bits | Value |
|---|---|---|
| `LOG2E` | `0x3fb8aa3b` | `log2(e)` rounded to f32 (1.44269502...) |
| `LN2_HI` | `0x3f317000` | 0.693115234375 (low 12 mantissa bits clear) |
| `LN2_LO` | `0x3805fdf4` | 3.1946183e-5 (`ln 2 - LN2_HI`, rounded) |
| `EXP_MAX` | `0x42b17217` | 88.72283 |
| `EXP_MIN` | `0xc2aeac4f` | -87.33654 |

```text
exp(x):
    if x is NaN:        return x                 # the same NaN
    if x > EXP_MAX:     return +inf
    if x < EXP_MIN:     return +0.0              # never a subnormal
    kf = round(x * LOG2E)                        # half away from zero
    r  = (x - kf * LN2_HI) - kf * LN2_LO         # each op rounded
    p  = 1 + r*(1 + r*(1/2 + r*(1/6 + r*(1/24 + r*(1/120 + r*(1/720 + r*(1/5040)))))))
    k  = kf as i32                               # -126 <= k <= 128 here
    if k > 127: return p * 2^127 * 2             # (p * 2^127) * 2
    return p * 2^k
```

* The polynomial is evaluated innermost first, every `*` and `+` rounded to
  `f32`: `t = 1/5040; t = 1/720 + r*t; t = 1/120 + r*t; ...; t = 1 + r*t;
  p = 1 + r*t`. The coefficients are the `f32` values of the fractions
  (`1/6` is `0x3e2aaaab`, `1/24` `0x3d2aaaab`, `1/120` `0x3c088889`, `1/720`
  `0x3ab60b61`, `1/5040` `0x39500d01`; `1/2` and `1` are exact).
* `2^k` is built exactly from bits: `f32::from_bits(((k + 127) as u32) << 23)`
  for `-126 <= k <= 127`.
* `exp(+inf) = +inf`, `exp(-inf) = 0`, `exp(-0.0) = exp(0.0) = 1`.

Check values (`math/exp` has 2,300 more):

| x | exp(x) bits |
|---|---|
| -30.0 | `0x29d2b706` |
| -1.0 | `0x3ebc5ab2` |
| 0.5 | `0x3fd3094c` |
| 1.0 | `0x402df854` |
| 40.0 | `0x5c51106a` |

## 3. Inputs of a call

A think call (C `ekt_thinker_think_cpu`; `ekt_thinker_think_life` adds the
life inputs) gets: `state_version` (u64), an optional adapter, a float
buffer `raw` of length `len`, `row_stride`, `B >= 1` candidate rows, and
`B` decisions `out` that hold each character's last decision on entry and
the result on return. Let `F` be the brain's feature count, `N` its input
count (features plus derived columns), `A` its action count, `S` its style
count, `TF` its target feature count.

### 3.1 Candidate row (`EktNpcCandidates`, 1,156 bytes, 289 words)

| Field | Type | Meaning |
|---|---|---|
| `npc_id` | u32 | The game's id; copied to the trace; seeds `variety`. |
| `interrupt` | u32 | Non-zero: an emergency (forces `survive_action`). |
| `trace_sample` | u32 | Non-zero: record a trace for this row. |
| `goal_id`, `plan_step`, `goal_age_pulses` | u32 | Copied to the trace when the life path does not supply them. |
| `style_id` | u32 | Style the row is scored with. |
| `last_verb_id` | u32 | The verb the character is doing, as a brain action id, or `NO_ID`. |
| `target_ids[32]` | u32 | Nominated targets. |
| `target_scores[32]` | f32 | The game's score for each target. |
| `target_mask` | u32 | Bit `t` set: slot `t` is legal. |
| `waypoint_ids[8]`, `waypoint_costs[8]` | u32, f32 | Nominated next steps and their costs. |
| `waypoint_mask` | u32 | Bit `w` set: slot `w` is legal. |
| `legal_count` | u32 | Entries of `legal_verbs` in use (0..=64). |
| `legal_verbs[64]` | u32 | The verbs allowed this pulse, as brain action ids. |
| `target_features[128]` | f32 | Feature `k` of slot `t` at `t * 4 + k`. |
| `verb_age_pulses` | u32 | Pulses on `last_verb_id` (0 = started this pulse). |
| `prev_verb_id` | u32 | The verb before `last_verb_id`, or `NO_ID`. |
| `variety_seed` | u32 | 0: always the best verb; otherwise the `variety` draw seed. |
| `mode_id` | u32 | The character's mode (a brain with modes; 0 = the initial mode). MUST be 0 for a brain without modes. |
| `mode_age_pulses` | u32 | Pulses the character has been decided in `mode_id` (0 for a fresh one). MUST be 0 for a brain without modes. |
| `reserved[1]` | u32 | MUST be 0 (a non-zero word fails the row). |

`mode_id` and `mode_age_pulses` were the first two of three reserved words
before brain format 15; the struct's size and every other offset are
unchanged.

### 3.2 Decision (`EktDecision`, 20 bytes)

`verb_id` (index into this row's `legal_verbs`), `action_id` (the brain's
id of the verb), `target_id`, `waypoint_id` (or `NO_ID`), `score` (f32, the
confidence of the chosen verb among the legal verbs).

### 3.3 Mode state (`EktModeState`, 32 bytes)

Every call also produces, for each row, the row's mode after the call (C
`ekt_thinker_modes`, which copies the last call's states in row order):
`mode_id` (the mode the row was decided in), `mode_age_pulses` (pulses in it,
this one included), `from_mode_id` (the mode before this pulse), `transition`
(the transition that fired, counted from 1 in file order; 0 = none) and four
reserved words written as 0. The game sends `mode_id` and `mode_age_pulses`
back in the character's next candidate row. Section 4.3 fixes the values. A
call that fails as a whole (section 3.4) produces no mode states (the count
is 0).

### 3.4 Call-level errors

A call that breaks one of these is refused as a whole: no decision changes,
the report is zeroed, and the status is returned (C values):

| Condition | Status |
|---|---|
| `B == 0` | 3 `SHAPE_MISMATCH` |
| `B` above the thinker's `max_batch` | 4 `CAPACITY_EXCEEDED` |
| The brain's layer shapes differ from the thinker's | 3 |
| With an adapter: `row_stride != ` the adapter's field count | 3 |
| The adapter was checked against another brain | 2 `INVALID_ARGUMENT` |
| Life path: a resident index `>= max_residents` | 2 |

## 4. Rows

### 4.1 Validity and the input row

For each row `r` (independently):

1. **Style.** `st = (interrupt != 0 && interrupt_style != NO_ID) ?
   interrupt_style : style_id`. If `st >= S` the row fails.
2. **Base features** `x[0..F]`:
   * With an adapter, the raw row is `raw[r*row_stride .. (r+1)*row_stride]`
     (a row that does not fit inside `raw` fails). Start from the adapter's
     defaults (`default=` of each mapped feature, 0 for unmapped features).
     For each `map` line `i` in order, with `v = raw_row[i]`: if `v` is
     `+-inf` the row fails; if `v` is NaN the default stays; otherwise
     `s = v * scale + bias` (product rounded, then sum rounded); if `s` is not
     finite the row fails; else `x[feature] = s`.
   * Without an adapter, the row is `raw[r*F .. (r+1)*F]` (`row_stride` is
     not used); a row that does not fit, or holds any NaN or infinity,
     fails.
3. `legal_count > 64` fails the row; a non-zero `reserved` word fails the
   row. **Mode state**: for a brain with modes, `mode_id >= ` the mode count
   fails the row (any `mode_age_pulses` is valid); for a brain without
   modes, a non-zero `mode_id` or `mode_age_pulses` fails the row.
4. **Mask.** `mask[0..A] = 0`; for `v` in `legal_verbs[0..legal_count]`: if
   `v < A` then `mask[v] = 1` (ids outside the brain, `NO_ID` included, are
   ignored).

A failed row's input row is all zeros and its style 0 for the steps below;
its decision is not changed except for the re-indexing of section 10, and
its mode state is what it sent: `{mode_id, mode_age_pulses, from_mode_id =
mode_id, transition = 0}`.

### 4.2 Derived columns

For each derived column `j` (in order) with triple `(f, curve, times)`:

```text
y = curve is none ? x[f] : curve(x[f])
x[F + j] = times is none ? y : y * x[times]
```

A product of two finite features can overflow to `+-inf`; it is kept.

### 4.3 Curves

For `f32 x` (a non-finite `x` is returned unchanged, so NaN stays NaN):

```text
clamp(lo, hi):   max(x, lo) then min(., hi)       # x finite here
step(at):        x >= at ? 1.0 : 0.0
logistic(mid,k): 1.0 / (1.0 + exp((-k) * (x - mid)))
points(p0..pn):  if x <= p0.x: return p0.y
                 if x >= pn.x: return pn.y
                 for each consecutive (a, b): if x <= b.x:
                     return a.y + (b.y - a.y) * ((x - a.x) / (b.x - a.x))
```

Every operation is rounded to `f32` in the order of the parentheses.

### 4.4 Modes

Only for a brain with modes, and only for valid rows (a valid row of a brain
without modes gets the all-zero mode state). With `m = mode_id`, `age =
mode_age_pulses`, `x[0..F]` the base features (section 4.1, before derived
columns) and `irq = interrupt != 0`:

```text
min_stay = modes[m].min_stay
for (i, t) in transitions (file order):
    if not (t.from == m or (t.from is "*" and t.to != m)): continue
    if t.to == m: continue
    urgent = t.when contains the condition "interrupt"
    if age < min_stay and not urgent: continue
    if age < t.after: continue
    if every condition of t holds:
        state = {mode_id: t.to, mode_age_pulses: 1, from_mode_id: m, transition: i + 1}
        stop
otherwise:
    state = {mode_id: m, mode_age_pulses: age + 1 (saturating at 2^32-1),
             from_mode_id: m, transition: 0}
```

A condition `f op v` holds when `x[f] op v` is true as an `f32` comparison
(false for NaN); `interrupt` holds when `irq`; `not interrupt` when `!irq`.
At most one transition fires per pulse; the first in file order wins. Then,
in the new mode `M = state.mode_id`:

1. **Legal verbs.** If `M` has a `legal` line, `mask[v] = 0` for every verb
   it does not list.
2. **Style.** The row's style becomes `interrupt_style` if `irq` and the
   brain has one, else `M`'s `style` if it has one, else `style_id`. (The
   validity check of 4.1 step 1 used `style_id`, so a row with a bad
   `style_id` fails even when its mode names a style.)

`M`'s `bias` lines are added later, in section 6.

## 5. Scores

Under utility scoring the scores are the logits of section 5.1; under
considerations scoring (`scoring = considerations`) they are the bounded
scores of section 5.2. Either way `l[a]` is the row's score of verb `a` going
into section 6.

### 5.1 Utility logits

For each row, `l[a]` for `a` in `0..A`, using the row's style `st` (style
`st`'s copy of every layer's weights and biases).

**Single layer (every text brain).** `W` is `N x A` (row = input column),
`b` has `A` entries:

```text
acc = 0.0
for c in 0..N: acc = acc + x[c] * W[c][a]       # every column, zero weights included
l[a] = acc + b[a]
```

**Several layers (binary brains only).** Hidden layer `h` (`in_h x out_h`):

```text
for o in 0..out_h:
    acc = 0.0
    for c in 0..in_h: acc = acc + in[c] * W_h[c][o]
    v = acc + b_h[o]
    out[o] = (v < 0.0) ? 0.0 : v                # ReLU: NaN and -0.0 pass through
```

The last layer is the single-layer rule applied to the last hidden output.

### 5.2 Considerations scores

A considerations brain has one layer and no feature weights; its layer bias
`b_st[a]` is verb `a`'s `weight` in style `st`. Let `n[a]` be the number of
`consider` lines of `a` plus the number of non-zero default-style target
weights of `a` (its target lines), and

```text
mod(n)       = n <= 1 ? 0.0 : 1.0 - 1.0 / (f32) n        # f32 division
factor(s, m) = let s' = (s is finite) ? clamp(s, 0.0, 1.0) : 0.0
               in  s' + ((1.0 - s') * m) * s'            # each op rounded
```

`factor` is Dave Mark's compensation: without it a verb with many
considerations would always lose to one with few. For a valid row:

```text
for a: sc[a] = 1.0
for each consider line (a, f, curve), file order:
    sc[a] = sc[a] * factor(curve(x[f]), mod(n[a]))
plain = the row's plain target choice (section 7)
for a in 0..A:
    terms = a's target lines (non-zero target weights, increasing k, each with its curve)
    if terms is empty:
        target[a] = plain                     # sc[a] unchanged
    else:
        slot = none; best = 0.0
        for t in legal_slots (lowest first):
            p = sc[a]
            for (k, curve) in terms:
                p = p * factor(curve(target_features[t*4 + k]), mod(n[a]))
            if slot is none or p > best: best = p; slot = t
        target[a] = slot
        if slot is not none: sc[a] = best
    sc[a] = sc[a] * b_st[a]
l[a] = sc[a];  g[a] = sc[a]
```

A failed row has `l = 0`, `g = 0` and no targets. `g` (the score before any
additive term) is kept for the veto of section 8. A NaN target feature makes
its factor 0 (a NaN curve output counts as 0).

## 6. Additive terms

Applied to `l` in this order, for every row (failed rows included; their
results are discarded):

1. **Life terms** (section 12; life path only).
2. **Mode bias.** For a valid row of a brain with modes, each `bias v b`
   line of the row's mode `M` (section 4.4), in file order: `l[v] = l[v] +
   b`.
3. **Switching.** If the global `switch_cost > 0` or any action has its own
   `switch_cost` or a non-zero `keep_bonus`, and `last_verb_id` is not
   `NO_ID` and `< A`: for every `a != last_verb_id` with
   `c = own_switch_cost[a] or else switch_cost`: if `c > 0`, `l[a] = l[a] -
   c`; and for `a == last_verb_id` with `k = keep_bonus[a]`: if `k > 0`,
   `l[a] = l[a] + k`.
4. **Targets** (section 7; utility scoring only: under considerations the
   targets were scored in section 5.2).

## 7. Targets (utility scoring)

Let `legal_slots` be the set bits of `target_mask`, visited lowest first.
For a verb `a` in style `st`, its **target terms** are its non-zero target
weights `TW_st[a][k]` in increasing `k`, each with the curve of the action's
`target` line for `k` (curves belong to the action, shared by all styles).

**A verb with no target terms** takes the row's plain choice, computed once
per row:

```text
slot = none; best = -inf
for t in legal_slots:
    s = target_scores[t]; if s is not finite: s = -inf
    if slot is none or s > best: best = s; slot = t
```

**A verb with target terms:**

```text
slot = none; best = -inf
for t in legal_slots:
    term = target_scores[t]
    for (k, w) in the verb's target terms:     # k = 0..tf in name order (0..3 inline, 4..15 side arrays)
        v = target_feature_value(t, k)          # target_features[t*4 + k] if k < 4 else extra
        if the line has a curve: v = curve(v)
        term = term + w * v
    if term is not finite: term = -inf
    if slot is none or term > best: best = term; slot = t
```

A zero weight is not a term, so its feature is never read (a NaN there
changes nothing). In both cases: if `best` is finite, `l[a] = l[a] + best`;
the verb's target is `target_ids[slot]`, or `NO_ID` when no slot is legal.
Ties go to the lowest slot; a non-finite term ranks last but its slot can
still be chosen.

## 8. Gates and timing

**Considerations veto** (considerations scoring). For a valid row, every
action with `g[a] <= 0` (section 5.2: a factor of 0, `weight 0`, or a product
that underflowed to 0) is masked (`mask[a] = 0`).

**`consider` lines** (utility scoring, only if the brain has any). For a
valid row, `g[a] = 1.0` for every action, then for each `consider` line `(a,
f, curve)` in file order:

```text
v = curve(x[f])
v = (v is finite) ? clamp(v, 0.0, 1.0) : 0.0
g[a] = g[a] * v
```

Then every action with `g[a] <= 0` is masked (`mask[a] = 0`). A failed row
keeps `g = 1`.

**`min_commit` and `cooldown`** (only if some action has a non-zero one).
For a valid row with `interrupt == 0`, with `legal(v) = mask[v] > 0`, `age =
verb_age_pulses`, `last = last_verb_id`, `prev = prev_verb_id`, in this
order:

1. Cooldown: if `prev != NO_ID`, `prev < A`, `prev != last`, `age <
   cooldown[prev]`, `legal(prev)`, and some other verb is legal, then
   `mask[prev] = 0`.
2. Commitment: if `last != NO_ID`, `last < A`, `age < min_commit[last]` and
   `legal(last)`, then every other verb is masked.

## 9. Probabilities

**The brain's favourite** (for the trace), from `l` after section 6, before
masking:

```text
top = 0
for c in 0..A: if l[c] > l[top] or (l[top] is NaN and l[c] is not NaN): top = c
```

**Masking.** For every `a` with `mask[a] <= 0`: `l[a] = -inf`.

**Softmax** of the row (utility scoring):

```text
m = l[0]; for c in 0..A: m = max(m, l[c])        # section 1.5
e[c] = exp(l[c] - m)                              # f32 subtraction, engine exp
s = 0.0 (f64); for c in 0..A: s = s + (f64) e[c]
p[c] = (f32) ((f64) e[c] / s)                     # f64 division, rounded to f32
```

A masked verb gets `exp(-inf) = 0`. If every logit is `-inf`, or any
infinite logit meets another (`inf - inf`), the row's probabilities are NaN;
the supervisor treats them as 0.

**Gate renormalisation** (utility scoring). If the brain has `consider`
lines and some `g[a] != 1.0` in the row:

```text
for c: p[c] = p[c] * g[c]                         # f32
s = 0.0 (f64); for c: s = s + (f64) p[c]
if s > 0: for c: p[c] = (f32) ((f64) p[c] / s)
```

**Considerations probabilities.** With `T = temperature`:

* `T > 0`: the softmax above of `q[c] = l[c] / T` (f32 division; a masked
  `-inf` stays `-inf`).
* `T == 0`: `p[c] = 0` for every `c`, then `p[best] = 1.0`, where

  ```text
  best = none
  for c in 0..A: if l[c] > -inf and (best is none or l[c] > l[best]): best = c
  ```

  (the lowest id among the largest scores; NaN is never chosen); no `p` is 1
  when every verb is masked.

There is no gate renormalisation under considerations.

**Canonical NaN.** Finally every `p[c]` is replaced by `canonical(p[c])`
(section 1.8). A row whose logits overflowed (`+inf` meets `+inf` in the
softmax) is NaN throughout and hands out `0x7fc00000` on every platform.

## 10. The supervisor

For each valid row, with `legal(c) = mask[c] > 0`, the **rank** `r[c] =
p[c]` (utility) or `r[c] = l[c]` (considerations: the score itself, after
the additive terms, so `confidence_threshold` reads "no verb scores this
well"), and `q(c) = r[c]` if finite else `0`:

```text
best = none; best_p = -inf; sum = 0.0 (f32)
for c in 0..A where legal(c):
    sum = sum + q(c)
    if best is none or q(c) > best_p: best_p = q(c); best = c
conf(v) = considerations ? r[v]
        : (sum > 0) ? r[v] / sum : 0.0           # f32 division
```

In the table below `conf(best)` is `conf(best_p)` (the finite value); the
other cells read `r` of the named verb.

Then the verb, its score and the trace reason:

| Case | Verb | Score | Reason |
|---|---|---|---|
| `interrupt != 0` and `survive_action` legal | `survive_action` | `conf(survive)` | 3 `interrupt` |
| `interrupt != 0`, survive not legal, `safe_action` legal | `safe_action` | `conf(safe)` | 3 |
| `interrupt != 0`, neither legal, `best` exists | `best` | `conf(best)` | 3 |
| no interrupt, `conf(best) < confidence_threshold` and `safe_action` legal | `safe_action` | `conf(safe)` | 5 `supervisor_veto` if `best != safe`, else 2 `low_confidence` |
| no interrupt, `variety > 1`, `variety_seed != 0`, the draw (section 11) gives `v != best` | `v` | `conf(v)` | 6 `varied` |
| otherwise | `best` | `conf(best)` | 1 `masked` if `best != top`, else 0 `chosen` |

Ties go to the lowest action id (the legal verbs are visited in brain
order, not list order). If no verb is legal (`best` is none and the
supervisor's own verbs are not legal either) the row **decides nothing**:
it counts in `rows_no_legal` and keeps its decision like a failed row.

**The decision** of a decided row: `action_id` = the verb; `verb_id` = the
first position of the verb in `legal_verbs[0..legal_count]`; `target_id` =
the verb's target (section 7, or 5.2 under considerations); `waypoint_id`
(section 10.1); `score` = `canonical(score)` (section 1.8; never NaN by
construction, but written canonical anyway).

A row that decides nothing still has the mode state of section 4.4 (the
transition, if one fired, stands).

**Kept decisions.** A failed row and a row that decided nothing keep
`action_id`, `target_id`, `waypoint_id` and `score`; their `verb_id` becomes
the first position of `action_id` in this row's `legal_verbs[0..legal_count]`,
or `NO_ID` when it is not listed, is `NO_ID`, or `legal_count > 64`.

### 10.1 Waypoint

```text
bits = waypoint_mask & ((1 << min(waypoint_slots, 8)) - 1)
slot = none; best = +inf
for w in set bits, lowest first:
    c = waypoint_costs[w]; if c is not finite: c = +inf
    if slot is none or c < best: best = c; slot = w
waypoint_id = slot is none ? NO_ID : waypoint_ids[slot]
```

## 11. `variety`

With `n = variety` and the row's probabilities `p` (after gating; under
considerations the probabilities of section 9, which with `temperature = 0`
leave nothing to vary):

```text
top = n empty entries (p, verb)
for v in 0..A:                                    # brain order
    if not (legal(v) and p[v] finite and p[v] > 0): continue
    i = n
    while i > 0 and (top[i-1] is empty or p[v] > top[i-1].p): i = i - 1
    if i < n: shift top[i..n-1] one place right; top[i] = (p[v], v)
k = number of filled entries; if k == 0: no draw (the best verb stands)
total = sum of top[0..k].p (f32, from -0.0)
z = ((u64) variety_seed << 32 | npc_id) + 0x9e3779b97f4a7c15     # wrapping u64
z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9                         # wrapping
z = (z ^ (z >> 27)) * 0x94d049bb133111eb                         # wrapping
z = z ^ (z >> 31)
u = (f32) (z >> 40) / 16777216.0                                  # exact, in [0, 1)
at = u * total
for t in top[0..k]: if at < t.p: return t.verb; at = at - t.p
return top[k-1].verb
```

The same seed and `npc_id` draw the same verb everywhere; send a seed that
changes per pulse to vary, a constant to replay.

## 12. The life path

`ekt_thinker_think_life` adds a resident table (`max_residents` entries), a
`residents[B]` array (row `r` is resident `residents[r]`, each at most once
per call) and `pulse` (u64, the game's pulse counter). A resident holds:
`goal` (or `NO_ID`), `target`, `plan[8]`, `step`, `progress` (f32),
`pulses` (u32), `deadline` (u64, `u64::MAX` = none), `interrupted`, a saved
goal (goal, target, step, progress, pulses, pulses left), and a memory of
the last 8 events. A new or cleared resident has no goal, `deadline =
u64::MAX` and an empty memory.

### 12.1 Per row (the life terms of section 6, step 1)

Only for a valid row that has at least one legal verb in its mask from the
legal list (section 4.1, narrowed by the mode in 4.4, before gates and
timing), and only if the brain has goals or `remember` lines:

1. **Goal pass** (if the brain has goals), with `ig = interrupt_goal`:
   * A stored goal or saved goal id `>= ` the goal count is dropped.
   * **Interrupt starts** (`interrupt != 0`, not `interrupted`, `ig !=
     NO_ID`): save (goal, target, step, progress, pulses, `deadline - pulse`
     saturating, or none), set `interrupted`, set goal `ig` (below), change =
     interrupted. Stop.
   * **Interrupt clears** (`interrupt == 0` and `interrupted`): restore the
     saved goal (its plan from the brain, deadline = `pulse + left`
     saturating, or none), clear `interrupted`, change = resumed. Continue.
   * If `interrupted`: stop (the interrupt goal holds while the flag is up).
   * If goal is none or `progress >= complete_at`: re-pick (change =
     picked); else if `pulse >= deadline`: re-pick (change = deadline); else
     stop.
   * **Re-pick**: over every goal except `ig`, `u = bias + sum(x[c] *
     weights[c] for c in 0..N)` (the sum from -0.0, then added to the bias);
     the first goal with the largest finite `u` wins. None finite: nothing
     changes.
   * **Set goal `g`**: goal = `g`; target = the goal's target (below);
     `plan` = the goal's plan; step 0; progress 0; pulses 0; deadline =
     `deadline == 0 ? none : pulse + deadline` (saturating).
   * **Goal target**: over legal target slots `t` in `0..32`: `term =
     target_scores[t]` plus, for `k` in `0..TF` with goal target weight `w[k]
     != 0`, `+ w[k] * target_features[t*4+k]` in `k` order; skip non-finite
     terms; the first slot with the largest term; `NO_ID` if none.
2. **Plan step skip** (if the brain has goals and the resident has a goal):
   `len` = plan steps before the first `NO_ID`; if `len > 0` and some step is
   legal: `while !legal(plan[step % len]): step = (step + 1) % len`; then
   `step = step % len`.
3. **Goal bonus**: for every action `a`, `l[a] = l[a] + (goal_weight *
   advance[goal][a] + (plan[step] == a ? plan_bonus : 0))` (nothing without
   a goal).
4. **Memory**: for each `remember` line `(a, event, weight, fade)` in file
   order: find the newest `k` (0 = newest) among the resident's `len`
   remembered events with that event; if found, `f = fade ? (8 - k) as f32 /
   8.0 : 1.0` and `l[a] = l[a] + weight * f`.

### 12.2 After the supervisor

For a decided row (when the brain has goals): the trace takes `goal_id`,
`plan_step` and `goal_age_pulses` from the resident **before** this update,
and the reason becomes 4 `resumed_goal` when this pulse's change was
"resumed" and the reason was not 3 or 5. Then, if the resident has a goal:
`progress = progress + max(advance[goal][verb], 0)`; `pulses =
pulses + 1` (saturating); if `plan[step] == verb`: `step = step + 1`, and
`step = 0` if it reached 8 or `plan[step] == NO_ID`.

Failed rows and rows that decide nothing do not touch their resident.

### 12.3 Events

`ekt_life_push_event(resident, event)` writes `event` at the memory head
(the oldest of 8 is overwritten), advances the head, and grows the length to
at most 8. `ekt_life_info` reports the state above, memory oldest first.

## 13. Traces

A decided row with `trace_sample != 0` writes one trace record, in row
order, until the thinker's trace buffer (`max_trace`) is full: `npc_id`,
`goal_id`, `plan_step`, `goal_age_pulses` (from the candidates, or section
12.2), `action_id`, `target_id`, `waypoint_id`, `score`, `reason`,
`style_id` (the style the row was scored with, section 4.4), `mode_id`,
`mode_from_id`, `mode_transition` (the row's mode state, section 4.4: its
`mode_id`, `from_mode_id` and `transition`; zeros without modes) and
`top_feature_id`:

**Considerations.** Among the chosen verb's `consider` lines in file order,
the first with the lowest `factor(curve(x[f]), 0.0)` (what held its score
down most); `top_feature_id` is its feature, or `NO_ID` for a verb without
`consider` lines.

**Single-layer brain.** With the row's style weights `W`, `b` and input row
`x`: the runner-up is the legal verb `o != verb` with the largest `u(o) =
b[o] + sum(x[c] * W[c][o])` (sum from -0.0, first on ties). Then over the
columns `c` in order, `contrib = x[c] * (W[c][verb] - W[c][o])`, or
`abs(x[c] * W[c][verb])` with no runner-up; the first column with the
largest `contrib` (starting from `-inf`). `top_feature_id` is that column's
feature (a derived column names the feature it reads) if the largest
`contrib > 0`, else `NO_ID`.

**Several layers.** Forward the row through the hidden layers with `z =
b[o]` then `z = z + in[c] * W[c][o]` for each `c` (note: the bias first),
ReLU `z > 0 ? z : 0`. Seed `g[k] = W_last[k][verb]`; back through each
hidden layer `h` (last first): `g'[i] = sum over o with act_h[o] > 0 of
W_h[i][o] * g[o]` (from 0.0). The column with the largest `abs(x[c] *
g[c])` (first on ties, starting from -1) gives the feature.

Target terms, switching, gates, mode biases and life terms are not
attributed.

## 14. The report

`rows_processed` (decided rows), `rows_failed` (section 4.1 failures),
`rows_no_legal` (valid rows that decided nothing), `trace_count`
(records written), `used_gpu` (0 on the CPU path), `state_version` (echoed),
`measured_cpu_ns` (wall time; not part of the contract). The three row
counts sum to `B`.

## 14a. The args call's options (`ekt_think`)

`ekt_think` takes one `EktThinkArgs` (C ABI 1). With every option off it
is exactly the call of sections 3 to 14. Each option below changes only
what it names; none changes the decision math version (a call without it
decides as before).

**Fixed-point rows** (`input_format` 1 = Q16.16 `int32`, 2 = raw Q48.16
`int64`). Before section 4.1, each raw integer `q` of the row becomes

```text
x = f32(q) * 2^-16
```

where `f32(q)` is the IEEE 754 conversion from integer, round to nearest,
ties to even, and the multiplication is exact (a power of two; no result is
subnormal or infinite). So `x` is exact when `|q| <= 2^24` (`|x| <= 256`)
and otherwise the nearest `f32` to `q / 65536`. Every converted value is
finite. A row shorter than its buffer fails exactly as a short float row.

**Candidate scoring** (`candidate_runs`, `candidate_list`). Each row has a
run, `list[first..first + count]` (`count <= 1024`; a run past the list or
a candidate with a non-zero reserved word refuses the call, 3.4). The run
replaces the row's target slots: `target_ids`, `target_scores`,
`target_mask` and `target_features` are not read. A candidate `c` is
eligible for verb `a` when `c.action_id` is `NO_ID` or `a`. Section 7 then
reads, for verb `a`, the eligible candidates in run order instead of
`legal_slots`, with `c.score` for `target_scores[t]` and `c.features[k]` for
`target_features[t*4 + k]`; the plain choice of a verb with no target terms
is made per verb over its eligible candidates (same rule). Under
considerations scoring (5.2) the same substitution applies to the target
factors, with no hysteresis (`ekt_think` has no squad). Ties go to the first
eligible candidate in run order (as slots go to the lowest slot), so the
run's order is an input: the game must build it deterministically. The verb's target
is the chosen candidate's `id`, and `out_candidate[row]` its index in the
run (`NO_ID`: none, or the row kept its decision). Traces carry the
candidate's id as `target_id`.

**Action outcomes** (`outcomes`, one `u32` per row). 0 none and 1 running
change nothing. 2 succeeded and 3 failed **end the current verb**: when
`last_verb_id != NO_ID`, the row is decided with `last = NO_ID`, `prev =
last_verb_id` and `age = 0` in place of the row's `last_verb_id`,
`prev_verb_id` and `verb_age_pulses`, everywhere section 6 (switch cost and
keep bonus) and section 8 (cooldown, commitment) read them. For 3 failed,
after section 8: if `interrupt == 0`, the failed verb `v = last_verb_id` is
`< A` and legal, and some other verb is legal, `mask[v] = 0`. A code above
3 fails the row (status reserved-set, 4.1), so a later code is never
misread. The failed verb is masked for that one call only; the next call
sees no outcome unless the game passes one again.

**`ekt_think_range`** decides rows `first..first + count` of the args as a
call of those rows alone (every array indexed from `first`); rows are
independent, so the bits do not depend on how a batch is split. It reads
and writes only the range's entries, so ranges of one batch may be decided
at the same time.

The why snapshot (`EktWhy`) is an output only: it reads the call's
intermediate values and changes nothing.

## 15. Version history

| Version | Change |
|---|---|
| 1 | The platform's `exp` (replay files before the engine's own exp). |
| 2 | The engine's `exp` (section 2). |
| 3 | The supervisor falls back to `safe_action` when an interrupt's `survive_action` is not legal; forced verbs need only be legal (no target needed); `consider`, per-action `switch_cost` and `keep_bonus`. |

Later language features that do not change earlier brains' bits (timing,
target curves, memory, `variety`, `times`, 32 targets and 64 verbs,
considerations scoring, modes, and the `ekt_think` options of section
14a) did not bump the version: a brain that does
not use them decides exactly as before. The canonical NaN (section 1.8)
changed only which NaN bits a probability carries; no decision reads them
and no decision's score is NaN, so it did not bump the version either. Any
change that could alter a decision's bits for the same inputs MUST bump it,
and the conformance vectors with it.

## 16. Revision history

| Revision | Suite | Changes |
|---|---|---|
| 1 | 1.0.0 | Decision math 3 for brain feature level 13. |
| 2 | 2.0.0 | Feature level 15: the candidate row's `mode_id` and `mode_age_pulses` (3.1), the mode state output (3.3), the mode step (4.4), considerations scores (5.2), the mode bias term (6), the considerations veto and probabilities (8, 9), the supervisor's rank (10), the canonical NaN (1.8), the trace's mode fields and considerations attribution (13). Section 3.3 became 3.4. |
| 3 | 2.3.0 | Section 14a: the options of the args call `ekt_think` (fixed-point rows, candidate scoring, action outcomes, row ranges). Nothing else changed. |
| 4 | 2.8.0 | Target feature terms 4..15 (`brain` format 20) via side arrays (`EktTargetFeaturesExtra`), evaluated strictly in increasing `k = 0..tf` name order after `0..3`; brains with `<= 4` target features stay bit-identical. |
