# Census: seeded NPC populations

One brain file plays many personalities through per-NPC parameters
(`feature threat_level 2.0 times bravery`, see the
[designer guide](designer-guide.md)). The census generator deals those
parameters out: from a small `.census` spec it generates 500 villagers or
2,000 soldiers that differ believably — per-NPC parameter values, a style,
an archetype, an id and a name each — and the same spec and seed give the
same population, bit for bit, on every machine.

```text
cargo run -p ekit-core --example census -- examples/census/villagers.census \
    --brain examples/census/villager.brain --out villagers.csv
```

prints a report (quantiles, histograms, realized correlations and mixes
against the spec), checks the spec against the brain, writes the CSV and
ends with the population's digest. Games can do the same at runtime through
the C ABI (`ekt_census_generate`, below).

Examples: [`examples/census/villagers.census`](../examples/census/villagers.census)
with [`villager.brain`](../examples/census/villager.brain), and
[`soldiers.census`](../examples/census/soldiers.census) with
[`soldier.brain`](../examples/census/soldier.brain).

## The spec

Plain text, one statement per line, `#` starts a comment, blank lines are
ignored, words are separated by spaces. Names (params, styles, archetypes,
name syllables) are 1 to 64 letters, digits, `_` or `-`. Every error names
its line: `census line 7: uniform needs low <= high`.

```text
census villagers                     # a label (optional)
population 500 seed 42               # required; seed defaults to 0
ids from 1000                        # npc_id = 1000 + row (default 0)
names syllables 2 3 al bri cor dun   # or: names prefix villager

param curiosity normal mean 0.5 sd 0.15 clamp 0 1
param caution beta 2 3
param sociability uniform 0.2 1.0
param rank choice 1 2 3 weights 6 3 1
param loyalty const 1
param age normal mean 30 sd 8 round 1 clamp 16 70

correlate curiosity caution -0.6
correlate curiosity sociability 0.3

default_style homebody
style wanderer 15% when curiosity > 0.6
style gossip 20% when sociability >= 0.6 and archetype base

archetype elder 15%
  param caution beta 5 2
  param curiosity normal mean 0.35 sd 0.1 clamp 0 1
archetype child 20%
  param curiosity normal mean 0.8 sd 0.1 clamp 0 1
```

| Line | Meaning |
|---|---|
| `census <name>` | A label, printed in reports and JSON. |
| `population <n> [seed <s>]` | How many NPCs (1 to 1,000,000) and the seed (unsigned 64-bit). `seed <s>` may also be its own line. |
| `ids from <n>` | First `npc_id`; row `i` gets `n + i`. |
| `names prefix <p>` | Names `<p>_<id>`, the id zero-padded to the width of the largest id (`soldier_0001`). The default is `names prefix npc`. |
| `names syllables <min> <max> <syl>...` | Names of `min..=max` syllables (1 to 8) drawn from the list, first letter upper-cased (`Linal`, `Mosanor`). Not unique. |
| `param <name> <distribution> [round <step>] [clamp <lo> <hi>]` | One per-NPC parameter. The order of `param` lines is the column order of every output. |
| `correlate <a> <b> <r>` | The two params' latent correlation, `-1 < r < 1` (see below). Pairs without a line are uncorrelated. |
| `default_style <name>` | Names the style of every NPC no `style` line picks. Without it that style is `default`, which a brain reads as its style 0, whatever its name. |
| `style <name> <p>% [when <cond> [and <cond>]...]` | Exactly `round(population * p)` NPCs get the style, picked among those the conditions hold for and no earlier `style` line took. A condition is `<param> <op> <number>` (`< <= > >= == !=`, on the NPC's final value) or `archetype <name>`. Several lines may give the same style. |
| `archetype <name> <p>%` | A sub-population of exactly `round(population * p)` NPCs. The `param` lines right below it override the top-level line of that param for its members. Every param must be declared at the top, before the first archetype. The NPCs no archetype takes are `base`. |

Distributions (each NPC draws one latent standard normal `z` per param; see
[the math](#the-exact-algorithm)):

| Distribution | Value |
|---|---|
| `normal mean <m> sd <s>` | `m + s z` |
| `uniform <lo> <hi>` | `lo + (hi - lo) Phi(z)` |
| `beta <a> <b> [scale <lo> <hi>]` | the Beta(a, b) quantile of `Phi(z)`, mapped to `[lo, hi]` (default `[0, 1]`); `a`, `b` from 0.05 to 1000 |
| `choice <v>... [weights <w>...]` | value `i` when `Phi(z)` falls in its slice of the cumulative weights (equal weights by default); up to 64 values |
| `const <v>` | `v` (the latent draw still happens, so other params are not shifted) |

Then `round <step>` gives `round(x / step) * step`, then `clamp <lo> <hi>`
limits the value, then it is rounded to f32.

Shares: `10%`, `12.5%` (at most four decimals) are read exactly as parts per
million; a quota is `(population * ppm + 500000) / 1000000` in integers
(halves round up). Archetype shares may add up to at most 100%; a later
archetype gets fewer NPCs only if rounding left too few. A `style` line that
too few NPCs qualify for takes all of them, and the report warns
(`line 13: style 'coward' wanted 50 NPCs but only 31 met its conditions`).

### What a correlation means

`correlate a b r` sets the correlation of the two params' latent normals (a
Gaussian copula). For two `normal` params it is their correlation, before
clamping. For any two continuous params (normal, uniform, beta) the rank
(Spearman) correlation is `(6 / pi) asin(r / 2)`, whatever their
distributions — the report prints that target next to what it measured. For
`choice` params it orders the values as listed. The correlations hold within
each archetype; archetypes with different means also move the overall
figure, so the report measures within archetypes. A set of correlations that
cannot all hold at once (no valid correlation matrix) is refused with the
line of the last `correlate`.

## The exact algorithm

Everything below is fully specified so another implementation (another
language, a tool chain without Rust) can produce the same bits. All
arithmetic is IEEE 754 binary64 with round-to-nearest-even and no fused
multiply-add, except where integers are named; the only functions used are
`sqrt` (exactly rounded by IEEE 754), `round` (half away from zero; exact),
and the libm-free `exp64` and `ln64` from `ekit_core::dmath`. The generator
runs with the IEEE default float modes (no flush-to-zero; the engine's
`FpGuard`), so a host that sets FTZ/DAZ gets the same population.

### Random numbers: splitmix64, one stream per NPC and lane

```text
mix64(z):  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
           z = (z ^ (z >> 27)) * 0x94d049bb133111eb
           return z ^ (z >> 31)                       (all u64, wrapping)

stream(seed, lane, row):  state = mix64(seed + mix64((lane << 32) | row))
next():                   state = state + 0x9e3779b97f4a7c15; return mix64(state)
uniform():                (next() >> 11) * 2^-53       (exact, in [0, 1))
below(n):                 ((next() >> 32) * n) >> 32   (integer in 0..n)
```

Lanes: 0 archetype key, 1 params, 2 style keys, 3 name. `row` is the NPC's
row (0-based, not its id). Because every NPC has its own streams, a row's
values do not depend on the rows before it.

### Latent normals: polar Box–Muller (Marsaglia)

```text
normal():  loop {
             u = 2 uniform() - 1;  v = 2 uniform() - 1
             s = u*u + v*v
             if s < 1 and s != 0: return u * sqrt(-2 ln64(s) / s)
           }
```

(`v` only shapes the rejection; one normal per accepted pair.)

### Correlations: Cholesky in f64

The correlation matrix `C` is `P x P` over the params in file order: 1 on
the diagonal, `r` at both `(a, b)` and `(b, a)` for each `correlate` line, 0
elsewhere. Its lower factor `L` (`C = L L^T`):

```text
for j in 0..P:            (ascending)
  for i in j..P:          (ascending)
    s = C[i][j]
    for k in 0..j: s = s - L[i][k] * L[j][k]     (ascending)
    if i == j: if not (s > 1e-9): refuse; L[j][j] = sqrt(s)
    else:      L[i][j] = s / L[j][j]
```

### Generating

1. **Archetypes.** Every row's key is the first `next()` of its lane-0
   stream. Rows are sorted by `(key, row)` ascending. Walking the archetypes
   in file order, each takes the next `min(quota, rows left)` rows of that
   order. The rest are `base` (index 0). Without archetypes, lane 0 is not
   used.
2. **Params.** For each row, from its lane-1 stream: `z[j] = normal()` for
   `j = 0..P` in order; `zc[i] = sum_{k=0..i} L[i][k] * z[k]` (k ascending,
   starting from `0.0`); the value of param `j` is its distribution (the
   archetype's line if it overrides it) applied to `zc[j]`, then `round`,
   then `clamp` (`max(lo)` then `min(hi)`), then rounded to f32.
   - `Phi(z)`: 0 below `-8.5`, 1 above `8.5`; else Marsaglia's series: `s =
     z, t = 0, b = z, q = z*z, i = 1`; while `s != t` (at most 1000 times):
     `t = s; i = i + 2; b = b * (q / i); s = s + b`; then `0.5 + s *
     exp64(-0.5 q - 0.9189385332046728)`, clamped to `[0, 1]`.
   - Beta quantile of `u`: 0 for `u <= 0`, 1 for `u >= 1`; else 64 bisection
     steps on `lo = 0, hi = 1`: `mid = 0.5 (lo + hi)`; if `I(mid) < u` then
     `lo = mid` else `hi = mid`; the result is `0.5 (lo + hi)`. `I` is the
     regularized incomplete beta: `front = exp64(a ln64(x) + b ln64(1 - x)
     - lnB)` with `lnB = lnGamma(a) + lnGamma(b) - lnGamma(a + b)` (computed
     once per line); if `x < (a + 1) / (a + b + 2)`, `front * cf(x, a, b) /
     a`, else `1 - front * cf(1 - x, b, a) / b`, where `cf` is the modified
     Lentz continued fraction of Numerical Recipes' `betacf` (at most 300
     iterations, tiny = 1e-300, stop when `|delta - 1| < 1e-15`; the source
     is `ekit_core::census::incomplete_beta`). `lnGamma` is Lanczos with g =
     7 and the nine standard coefficients (`ekit_core::census::ln_gamma`;
     below 0.5 via `lnGamma(x + 1) - ln64(x)`).
   - Choice: `target = Phi(z) * total` (total = the weights summed in
     order); the first value whose running sum of weights exceeds `target`;
     the last if none does.
3. **Styles.** Each row draws one `next()` per `style` line, in file order,
   from its lane-2 stream: its key for that line. Line by line in file
   order: the rows not yet styled whose conditions hold, sorted by `(key,
   row)`, and the first `min(quota, eligible)` take the style. The rest get
   style 0, the default.
4. **Names.** `names prefix`: from the id. `names syllables`: from the
   row's lane-3 stream, `k = min + below(max - min + 1)`, then `k` times
   `syllables[below(count)]`, concatenated, first letter upper-cased.

`exp64(x)` (`x = k ln2 + r`, `k = round(x log2 e)`, ln2 split as fdlibm's
`0x3fe62e42fee00000` + `0x3dea39ef35793c76`, `e^r` by its Taylor series to
`r^13 / 13!` in Horner form, scaled by `2^k` through the exponent bits) and
`ln64(x)` (`x = m 2^e` from the bits with `m` in `[sqrt(1/2), sqrt(2))`,
`s = (m - 1) / (m + 1)`, `2 atanh(s)` by its series to `s^23 / 23` in
Horner form, plus `e ln2` split the same way) are written out with their
constants in `crates/ekit-core/src/dmath.rs`, with fixed-bit tests.

### Digest

FNV-1a 64 (offset `0xcbf29ce484222325`, prime `0x100000001b3`) over every
row in order: `npc_id`, archetype index, census style index and each param's
f32 bits, each as 4 little-endian bytes, then the name's UTF-8 bytes and one
0 byte. Equal digests mean the same population. Golden digests of the
example specs are pinned in `crates/ekit-core/tests/census.rs`, which CI
runs on every tier-1 platform.

### What changes a population, and what does not

The same spec text and seed always give the same population. Beyond that:

- A row's params depend only on the seed, its row and the spec, not on the
  population size — unless the spec has archetypes (which rows are which
  archetype is dealt over the whole population).
- Appending a `param` line at the end keeps every earlier param's values
  (each param's latent draw and Cholesky row depend only on the params
  before it). Inserting one in the middle, or adding a `correlate` line,
  changes the params after it.
- Appending a `style` line keeps the earlier lines' picks.
- Archetype and style membership are dealt over the whole population, so
  changing `population` re-deals them.

## Outputs

**CSV** (`--out pop.csv`): a header `npc_id,name,archetype,style,<params...>`
and one line per NPC. **JSON** (`--out pop.json`): `{"census", "seed",
"population", "digest" (hex string), "params" (names), "npcs": [{"npc_id",
"name", "archetype", "style", "params": {name: value}}]}`. Values are printed
as the shortest decimal that reads back to the same f32 (Rust's formatting,
the same text on every platform).

**C ABI** (`ekt.h`; all three take the spec text and its length, so the game
can ship `.census` files or build specs in code):

```c
EktCensusInfo info;
ekt_census_generate(spec, spec_len, 0, 0, brain, NULL, &info);   /* size */
uint32_t *ids = malloc(info.population * sizeof *ids);
uint32_t *styles = malloc(info.population * sizeof *styles);
float *params = malloc((size_t)info.population * info.param_count * sizeof *params);
uint32_t *feature_ids = malloc(info.param_count * sizeof *feature_ids);
EktCensusBuffers out = {0};
out.npc_ids = ids;
out.style_ids = styles;            /* the brain's style ids, given a brain */
out.params = params;               /* row i, param j at i * param_stride + j */
out.param_feature_ids = feature_ids; /* each param's feature column in the brain */
out.row_capacity = info.population;
out.param_stride = info.param_count;
ekt_census_generate(spec, spec_len, 0, 0, brain, &out, &info);
```

- `ekt_census_generate(spec, len, seed, flags, brain, buffers, info)`:
  `flags = EKT_CENSUS_SEED_OVERRIDE` uses `seed` instead of the spec's (one
  spec, a different village per seed). `info` (population, counts, seed,
  digest, `names_bytes`, unfilled style lines) is written first, so a call
  with `buffers == NULL` sizes everything. Every buffer pointer may be NULL;
  every capacity is checked before anything is written. With a `brain`,
  `style_ids` are its style ids (a census style it lacks is an error) and
  `param_feature_ids` map each param to its feature column (`EKT_NO_ID` if
  none). `names` receives every name NUL-terminated, back to back.
  `param_stride` may be wider than `param_count`: write params straight into
  a per-NPC table.
- `ekt_census_name(spec, len, kind, index, buf, buf_len, out_len)`: the
  name of a param, census style or archetype (`EKT_CENSUS_NAME_*`).
- `ekt_census_check(spec, len, brain, buf, buf_len, out_len, out_count)`:
  the brain check below, as `code: message` lines.

## Checking a spec against its brain

`--brain role.brain` (CLI), `ekit_core::census::check` or `ekt_census_check`:

| Code | Meaning |
|---|---|
| `unread-param` | The census sets a param that is not a feature of the brain: the brain never reads it. |
| `unset-param` | The brain multiplies by a feature with `times <param>` and the census does not set it. |
| `unknown-style` | A census style is not a style of the brain (a row with it would fail in the thinker). |
| `unused-style` | A brain style the census never assigns. |

`--strict` makes the CLI exit 1 on any finding or an `OFF` report.

## The report

Per param: mean, sd, min, the 5th / 25th / 50th / 75th / 95th percentiles
(nearest rank), max, and a 10-bin text histogram. Per `correlate` line: the
target, the rank correlation it implies, and the measured Pearson and
Spearman correlations overall and within archetypes; `ok` when the
within-archetype rank correlation is within `4 / sqrt(n)` of the target
(about four standard errors), else `OFF`. Archetype and style counts against
their quotas, and any `style` line that fell short. `result: ok` when every
correlation is `ok` and every style line got its share. The test
`realized_correlations_are_within_tolerance_of_the_spec` holds the generator
to this on 8,000 NPCs.
