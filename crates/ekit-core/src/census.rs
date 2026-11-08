//! Census generator: a seeded, deterministic population of NPCs for one role.
//!
//! A `.census` spec (plain text, like a brain file) says how many NPCs, from
//! which seed, how each per-NPC parameter is distributed (the features a
//! brain multiplies by with `times <param>`, such as `bravery`), how the
//! parameters correlate, which share of the population plays which style,
//! and which archetypes (sub-populations with their own distributions) make
//! it up:
//!
//! ```text
//! census villagers
//! population 500 seed 42
//! ids from 1000
//! names syllables 2 3 al bri cor dun el fen gar
//! param bravery normal mean 0.5 sd 0.15 clamp 0 1
//! param caution beta 2 5
//! correlate bravery caution -0.6
//! style coward 10% when bravery < 0.25
//! archetype elder 15%
//!   param caution beta 5 2
//! ```
//!
//! [`CensusSpec::generate`] turns it into a [`Population`]: one row per NPC
//! with its id, name, archetype, style and parameter values (f32). The same
//! spec and seed give the same population, bit for bit, on every IEEE 754
//! platform: the random numbers come from a fully specified integer
//! generator (splitmix64), and every sampling step uses only `+ - * /`,
//! `sqrt`, comparisons and the libm-free [`crate::dmath::exp64`] and
//! [`crate::dmath::ln64`]. The exact algorithm is written out in
//! `docs/census.md` so another implementation can match it; the golden
//! digests in `tests/census.rs` pin it.
//!
//! [`check`] compares a spec with a brain (params the brain never reads,
//! `times` params the census does not set, styles the brain lacks), and
//! [`Population::report`] measures what was generated (quantiles,
//! histograms, realized correlations and mixes against the spec).

use crate::brain::Brain;
use crate::dmath::{exp64, ln64};
use crate::error::{CoreError, Result};
use crate::fpenv::FpGuard;
use crate::lint::Warning;

/// Most NPCs one census generates.
pub const MAX_CENSUS_POPULATION: u32 = 1_000_000;
/// Most parameters one census declares.
pub const MAX_CENSUS_PARAMS: usize = 64;
/// Most style names one census uses (the default style included).
pub const MAX_CENSUS_STYLES: usize = 64;
/// Most archetypes one census declares (the base archetype included).
pub const MAX_CENSUS_ARCHETYPES: usize = 32;
/// Most syllables a `names syllables` line lists.
pub const MAX_CENSUS_SYLLABLES: usize = 256;

/// Stream lanes: each NPC draws from four independent splitmix64 streams.
const LANE_ARCHETYPE: u64 = 0;
const LANE_PARAMS: u64 = 1;
const LANE_STYLE: u64 = 2;
const LANE_NAME: u64 = 3;

/// splitmix64's increment (the golden ratio, `2^64 / phi`).
const GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// splitmix64's output function (Stafford's "Mix13").
#[inline]
pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// One splitmix64 stream: `state += GAMMA; return mix64(state)`.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// The stream of `lane` for NPC row `index` of a census with `seed`:
    /// `state = mix64(seed + mix64((lane << 32) | index))` (wrapping add).
    pub fn for_npc(seed: u64, lane: u64, index: u32) -> Self {
        Self {
            state: mix64(seed.wrapping_add(mix64((lane << 32) | u64::from(index)))),
        }
    }

    /// The next 64 random bits.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GAMMA);
        mix64(self.state)
    }

    /// A uniform f64 in `[0, 1)`: the top 53 bits times `2^-53` (exact).
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// A uniform integer in `0..n` (`n >= 1`): `((x >> 32) * n) >> 32`.
    #[inline]
    pub fn below(&mut self, n: u32) -> u32 {
        (((self.next_u64() >> 32) * u64::from(n)) >> 32) as u32
    }

    /// A standard normal by the polar form of Box-Muller (Marsaglia):
    /// `u = 2a - 1`, `v = 2b - 1` from two [`Self::next_f64`] draws,
    /// `s = u*u + v*v`, retried while `s >= 1` or `s == 0`, then
    /// `u * sqrt(-2 ln64(s) / s)`. The `v` half is not used.
    pub fn next_normal(&mut self) -> f64 {
        loop {
            let u = 2.0 * self.next_f64() - 1.0;
            let v = 2.0 * self.next_f64() - 1.0;
            let s = u * u + v * v;
            if s < 1.0 && s != 0.0 {
                return u * (-2.0 * ln64(s) / s).sqrt();
            }
        }
    }
}

/// How one parameter is distributed.
#[derive(Clone, Debug, PartialEq)]
pub enum Dist {
    /// `normal mean <m> sd <s>`: `m + s z`.
    Normal {
        /// Mean.
        mean: f64,
        /// Standard deviation (`>= 0`).
        sd: f64,
    },
    /// `uniform <lo> <hi>`: `lo + (hi - lo) Phi(z)`.
    Uniform {
        /// Low end.
        lo: f64,
        /// High end.
        hi: f64,
    },
    /// `beta <a> <b> [scale <lo> <hi>]`: the Beta(a, b) quantile of
    /// `Phi(z)`, mapped to `[lo, hi]` (default `[0, 1]`).
    Beta {
        /// Shape `a` (`0.05..=1000`).
        a: f64,
        /// Shape `b` (`0.05..=1000`).
        b: f64,
        /// Low end of the scale.
        lo: f64,
        /// High end of the scale.
        hi: f64,
        /// `ln B(a, b)`, computed once.
        ln_beta: f64,
    },
    /// `choice <v>... [weights <w>...]`: value `i` when `Phi(z)` falls in
    /// its slice of the cumulative weights (equal weights by default).
    Choice {
        /// The values, in file order.
        values: Vec<f32>,
        /// Their weights (`> 0`), as many as the values.
        weights: Vec<f64>,
    },
    /// `const <v>`.
    Const(f32),
}

/// One `param` line: a distribution and its optional `round` and `clamp`.
#[derive(Clone, Debug, PartialEq)]
pub struct ParamSpec {
    /// The distribution.
    pub dist: Dist,
    /// `round <step>`: `round(x / step) * step` (`step > 0`).
    pub round: Option<f64>,
    /// `clamp <lo> <hi>`.
    pub clamp: Option<(f64, f64)>,
    /// 1-based line in the spec.
    pub line: usize,
}

/// A comparison of a `when` condition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `==`
    Eq,
    /// `!=`
    Ne,
}

impl CmpOp {
    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "<" => Self::Lt,
            "<=" => Self::Le,
            ">" => Self::Gt,
            ">=" => Self::Ge,
            "==" => Self::Eq,
            "!=" => Self::Ne,
            _ => return None,
        })
    }

    fn holds(self, a: f32, b: f32) -> bool {
        match self {
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
            Self::Eq => a == b,
            Self::Ne => a != b,
        }
    }
}

/// One condition of a `style ... when` line.
#[derive(Clone, Debug, PartialEq)]
pub enum Cond {
    /// `<param> <op> <number>`, on the NPC's f32 value.
    Param {
        /// Parameter index.
        param: usize,
        /// Comparison.
        op: CmpOp,
        /// Right-hand side, as f32.
        value: f32,
    },
    /// `archetype <name>`.
    Archetype(usize),
}

/// One `style <name> <pct>% [when ...]` line.
#[derive(Clone, Debug, PartialEq)]
pub struct StyleRule {
    /// Style index (into [`CensusSpec::style_names`]).
    pub style: usize,
    /// Share of the whole population, in parts per million.
    pub ppm: u32,
    /// All must hold (`and`).
    pub when: Vec<Cond>,
    /// 1-based line in the spec.
    pub line: usize,
}

/// One archetype: a share of the population and its parameter overrides.
#[derive(Clone, Debug, PartialEq)]
pub struct Archetype {
    /// Name (`base` for the top-level parameters).
    pub name: String,
    /// Share in parts per million (the base archetype: the rest).
    pub ppm: u32,
    /// Overrides by parameter index (`None`: the top-level line).
    pub params: Vec<Option<ParamSpec>>,
    /// 1-based line in the spec (0 for the base archetype).
    pub line: usize,
}

/// How NPCs are named.
#[derive(Clone, Debug, PartialEq)]
pub enum Names {
    /// `names prefix <p>`: `<p>_<id>`, the id zero-padded to the width of
    /// the largest id (default prefix `npc`).
    Prefix(String),
    /// `names syllables <min> <max> <syl>...`: `min..=max` syllables, the
    /// first letter upper-cased.
    Syllables {
        /// Fewest syllables.
        min: u32,
        /// Most syllables.
        max: u32,
        /// The syllables.
        syllables: Vec<String>,
    },
}

/// A parsed `.census` spec. See the module docs and `docs/census.md`.
#[derive(Clone, Debug, PartialEq)]
pub struct CensusSpec {
    name: String,
    population: u32,
    seed: u64,
    id_start: u32,
    names: Names,
    param_names: Vec<String>,
    params: Vec<ParamSpec>,
    /// `(a, b, r, line)`, `a != b`.
    correlations: Vec<(usize, usize, f64, usize)>,
    /// Lower-triangular Cholesky factor, row-major `P x P`.
    chol: Vec<f64>,
    style_names: Vec<String>,
    /// Whether the default style (index 0) was named by `default_style`.
    default_style_named: bool,
    default_style_line: usize,
    style_rules: Vec<StyleRule>,
    /// Index 0 is the base archetype.
    archetypes: Vec<Archetype>,
}

fn syntax(line: usize, msg: impl Into<String>) -> CoreError {
    CoreError::FileSyntax {
        file: "census",
        line,
        msg: msg.into(),
    }
}

fn is_ident(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn ident<'a>(ln: usize, what: &str, s: Option<&'a str>) -> Result<&'a str> {
    match s {
        Some(s) if is_ident(s) => Ok(s),
        Some(s) => Err(syntax(
            ln,
            format!("{what} '{s}' must be 1 to 64 letters, digits, '_' or '-'"),
        )),
        None => Err(syntax(ln, format!("missing {what}"))),
    }
}

fn num(ln: usize, what: &str, s: Option<&str>) -> Result<f64> {
    let s = s.ok_or_else(|| syntax(ln, format!("missing {what}")))?;
    match s.parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err(syntax(ln, format!("{what} '{s}' is not a finite number"))),
    }
}

fn uint(ln: usize, what: &str, s: Option<&str>) -> Result<u64> {
    let s = s.ok_or_else(|| syntax(ln, format!("missing {what}")))?;
    s.parse::<u64>()
        .map_err(|_| syntax(ln, format!("{what} '{s}' is not a whole number")))
}

/// `"12.5%"` to parts per million, exactly (at most four decimals).
fn percent(ln: usize, s: Option<&str>) -> Result<u32> {
    let s = s.ok_or_else(|| syntax(ln, "missing share (for example 10%)"))?;
    let bad = || syntax(ln, format!("share '{s}' must look like 10% or 12.5%"));
    let body = s.strip_suffix('%').ok_or_else(bad)?;
    let (int, frac) = body.split_once('.').unwrap_or((body, ""));
    if int.is_empty()
        || int.len() > 3
        || frac.len() > 4
        || !int.bytes().all(|b| b.is_ascii_digit())
        || !frac.bytes().all(|b| b.is_ascii_digit())
        || (body.contains('.') && frac.is_empty())
    {
        return Err(bad());
    }
    let mut ppm: u64 = int.parse::<u64>().map_err(|_| bad())? * 10_000;
    let mut scale = 1000;
    for b in frac.bytes() {
        ppm += u64::from(b - b'0') * scale;
        scale /= 10;
    }
    if ppm > 1_000_000 {
        return Err(syntax(ln, format!("share '{s}' is over 100%")));
    }
    Ok(ppm as u32)
}

/// `round(n * ppm / 1e6)`, halves up, in integers.
fn quota(n: u32, ppm: u32) -> u32 {
    ((u64::from(n) * u64::from(ppm) + 500_000) / 1_000_000) as u32
}

impl CensusSpec {
    /// Parse a `.census` spec. Errors are line-numbered
    /// ([`CoreError::FileSyntax`] with `file: "census"`).
    pub fn from_text(text: &str) -> Result<Self> {
        let mut name = String::from("census");
        let mut population: Option<(u32, usize)> = None;
        let mut seed: Option<u64> = None;
        let mut id_start: u32 = 0;
        let mut names = Names::Prefix("npc".to_owned());
        let mut param_names: Vec<String> = Vec::new();
        let mut params: Vec<ParamSpec> = Vec::new();
        let mut correlations: Vec<(usize, usize, f64, usize)> = Vec::new();
        // Style names, the default first; resolved after every line is read
        // so `default_style` may come anywhere.
        let mut default_style: Option<(String, usize)> = None;
        let mut raw_styles: Vec<(String, u32, Vec<RawCond>, usize)> = Vec::new();
        let mut archetypes: Vec<RawArchetype> = Vec::new();
        let mut in_archetype = false;

        for (i, raw) in text.lines().enumerate() {
            let ln = i + 1;
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let words: Vec<&str> = line.split_whitespace().collect();
            let mut it = words.iter().copied();
            let kw = it.next().unwrap_or("");
            if kw != "param" {
                in_archetype = false;
            }
            match kw {
                "census" => {
                    name = ident(ln, "census name", it.next())?.to_owned();
                    no_more(ln, it)?;
                }
                "population" => {
                    if population.is_some() {
                        return Err(syntax(ln, "'population' given twice"));
                    }
                    let n = uint(ln, "population", it.next())?;
                    if n == 0 || n > u64::from(MAX_CENSUS_POPULATION) {
                        return Err(syntax(
                            ln,
                            format!("population must be 1 to {MAX_CENSUS_POPULATION}"),
                        ));
                    }
                    population = Some((n as u32, ln));
                    match it.next() {
                        None => {}
                        Some("seed") => {
                            if seed.replace(uint(ln, "seed", it.next())?).is_some() {
                                return Err(syntax(ln, "'seed' given twice"));
                            }
                            no_more(ln, it)?;
                        }
                        Some(w) => {
                            return Err(syntax(ln, format!("expected 'seed <n>', got '{w}'")))
                        }
                    }
                }
                "seed" => {
                    if seed.replace(uint(ln, "seed", it.next())?).is_some() {
                        return Err(syntax(ln, "'seed' given twice"));
                    }
                    no_more(ln, it)?;
                }
                "ids" => {
                    if it.next() != Some("from") {
                        return Err(syntax(ln, "expected 'ids from <n>'"));
                    }
                    let s = uint(ln, "first id", it.next())?;
                    if s >= u64::from(u32::MAX) {
                        return Err(syntax(ln, "first id must be below 4294967295"));
                    }
                    id_start = s as u32;
                    no_more(ln, it)?;
                }
                "names" => match it.next() {
                    Some("prefix") => {
                        names = Names::Prefix(ident(ln, "name prefix", it.next())?.to_owned());
                        no_more(ln, it)?;
                    }
                    Some("syllables") => {
                        let min = uint(ln, "fewest syllables", it.next())?;
                        let max = uint(ln, "most syllables", it.next())?;
                        if min == 0 || max < min || max > 8 {
                            return Err(syntax(ln, "syllable counts must be 1 <= min <= max <= 8"));
                        }
                        let syl: Vec<String> = it
                            .map(|s| ident(ln, "syllable", Some(s)).map(str::to_owned))
                            .collect::<Result<_>>()?;
                        if syl.is_empty() || syl.len() > MAX_CENSUS_SYLLABLES {
                            return Err(syntax(
                                ln,
                                format!("list 1 to {MAX_CENSUS_SYLLABLES} syllables"),
                            ));
                        }
                        names = Names::Syllables {
                            min: min as u32,
                            max: max as u32,
                            syllables: syl,
                        };
                    }
                    _ => {
                        return Err(syntax(
                            ln,
                            "expected 'names prefix <p>' or 'names syllables <min> <max> <syl>...'",
                        ))
                    }
                },
                "param" => {
                    let pname = ident(ln, "param name", it.next())?.to_owned();
                    let rest: Vec<&str> = it.collect();
                    let spec = parse_param(ln, &rest)?;
                    if in_archetype {
                        let Some(arch) = archetypes.last_mut() else {
                            return Err(syntax(ln, "param outside an archetype"));
                        };
                        if !param_names.contains(&pname) {
                            return Err(syntax(
                                ln,
                                format!(
                                    "archetype '{}' overrides param '{pname}', which is not \
                                     declared at the top (declare every param before the first \
                                     archetype)",
                                    arch.0
                                ),
                            ));
                        }
                        if arch.3.iter().any(|(n, _)| *n == pname) {
                            return Err(syntax(
                                ln,
                                format!("param '{pname}' given twice in archetype '{}'", arch.0),
                            ));
                        }
                        arch.3.push((pname, spec));
                    } else {
                        if param_names.contains(&pname) {
                            return Err(syntax(ln, format!("param '{pname}' declared twice")));
                        }
                        if params.len() == MAX_CENSUS_PARAMS {
                            return Err(syntax(ln, format!("at most {MAX_CENSUS_PARAMS} params")));
                        }
                        param_names.push(pname);
                        params.push(spec);
                    }
                }
                "correlate" => {
                    let a = ident(ln, "param name", it.next())?;
                    let b = ident(ln, "param name", it.next())?;
                    let r = num(ln, "correlation", it.next())?;
                    no_more(ln, it)?;
                    let find = |n: &str| {
                        param_names.iter().position(|p| p == n).ok_or_else(|| {
                            syntax(
                                ln,
                                format!("unknown param '{n}' (declare it before 'correlate')"),
                            )
                        })
                    };
                    let (ia, ib) = (find(a)?, find(b)?);
                    if ia == ib {
                        return Err(syntax(ln, "a param cannot correlate with itself"));
                    }
                    if !(r > -1.0 && r < 1.0) {
                        return Err(syntax(ln, "correlation must be strictly between -1 and 1"));
                    }
                    let (lo, hi) = (ia.min(ib), ia.max(ib));
                    if correlations.iter().any(|c| c.0 == lo && c.1 == hi) {
                        return Err(syntax(ln, format!("'{a}' and '{b}' correlated twice")));
                    }
                    correlations.push((lo, hi, r, ln));
                }
                "default_style" => {
                    let s = ident(ln, "style name", it.next())?.to_owned();
                    no_more(ln, it)?;
                    if default_style.replace((s, ln)).is_some() {
                        return Err(syntax(ln, "'default_style' given twice"));
                    }
                }
                "style" => {
                    let s = ident(ln, "style name", it.next())?.to_owned();
                    let ppm = percent(ln, it.next())?;
                    let mut conds = Vec::new();
                    match it.next() {
                        None => {}
                        Some("when") => {
                            let rest: Vec<&str> = it.collect();
                            for part in rest.split(|w| *w == "and") {
                                conds.push(parse_cond(ln, part)?);
                            }
                        }
                        Some(w) => {
                            return Err(syntax(ln, format!("expected 'when ...', got '{w}'")))
                        }
                    }
                    if raw_styles.len() == MAX_CENSUS_STYLES {
                        return Err(syntax(
                            ln,
                            format!("at most {MAX_CENSUS_STYLES} style lines"),
                        ));
                    }
                    raw_styles.push((s, ppm, conds, ln));
                }
                "archetype" => {
                    let a = ident(ln, "archetype name", it.next())?.to_owned();
                    let ppm = percent(ln, it.next())?;
                    no_more(ln, it)?;
                    if a == "base" || archetypes.iter().any(|x| x.0 == a) {
                        return Err(syntax(
                            ln,
                            format!("archetype '{a}' is taken ('base' is the top-level params)"),
                        ));
                    }
                    if archetypes.len() + 1 == MAX_CENSUS_ARCHETYPES {
                        return Err(syntax(
                            ln,
                            format!("at most {} archetypes", MAX_CENSUS_ARCHETYPES - 1),
                        ));
                    }
                    archetypes.push((a, ppm, ln, Vec::new()));
                    in_archetype = true;
                }
                other => {
                    return Err(syntax(
                        ln,
                        format!(
                            "unknown line '{other}' (expected census, population, seed, ids, \
                             names, param, correlate, style, default_style or archetype)"
                        ),
                    ))
                }
            }
        }

        let Some((population, _)) = population else {
            return Err(syntax(
                text.lines().count().max(1),
                "no 'population <n>' line",
            ));
        };
        if params.is_empty() {
            return Err(syntax(text.lines().count().max(1), "no 'param' line"));
        }
        if u64::from(id_start) + u64::from(population) > u64::from(u32::MAX) {
            return Err(syntax(1, "ids run past 4294967294"));
        }
        let total: u64 = archetypes.iter().map(|a| u64::from(a.1)).sum();
        if total > 1_000_000 {
            let ln = archetypes.last().map_or(1, |a| a.2);
            return Err(syntax(ln, "archetype shares add up to more than 100%"));
        }

        // Styles: index 0 is the default.
        let (default_name, default_line, default_named) = match default_style {
            Some((s, ln)) => (s, ln, true),
            None => ("default".to_owned(), 0, false),
        };
        let mut style_names = vec![default_name];
        let mut archetype_list = vec![Archetype {
            name: "base".to_owned(),
            ppm: 1_000_000 - total as u32,
            params: vec![None; params.len()],
            line: 0,
        }];
        for (a, ppm, line, over) in archetypes {
            let mut p = vec![None; params.len()];
            for (n, s) in over {
                let Some(i) = param_names.iter().position(|x| *x == n) else {
                    return Err(syntax(line, format!("unknown param '{n}'")));
                };
                p[i] = Some(s);
            }
            archetype_list.push(Archetype {
                name: a,
                ppm,
                params: p,
                line,
            });
        }
        let mut style_rules = Vec::new();
        for (s, ppm, conds, ln) in raw_styles {
            let style = match style_names.iter().position(|x| *x == s) {
                Some(i) => i,
                None => {
                    style_names.push(s);
                    style_names.len() - 1
                }
            };
            let mut when = Vec::new();
            for c in conds {
                when.push(match c {
                    RawCond::Param(p, op, v) => Cond::Param {
                        param: param_names
                            .iter()
                            .position(|x| *x == p)
                            .ok_or_else(|| syntax(ln, format!("unknown param '{p}' in 'when'")))?,
                        op,
                        value: v,
                    },
                    RawCond::Archetype(a) => Cond::Archetype(
                        archetype_list
                            .iter()
                            .position(|x| x.name == a)
                            .ok_or_else(|| syntax(ln, format!("unknown archetype '{a}'")))?,
                    ),
                });
            }
            style_rules.push(StyleRule {
                style,
                ppm,
                when,
                line: ln,
            });
        }

        let chol = cholesky(params.len(), &correlations, &param_names)?;
        Ok(Self {
            name,
            population,
            seed: seed.unwrap_or(0),
            id_start,
            names,
            param_names,
            params,
            correlations,
            chol,
            style_names,
            default_style_named: default_named,
            default_style_line: default_line,
            style_rules,
            archetypes: archetype_list,
        })
    }

    /// The `census <name>` label (`census` if none).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// NPCs generated.
    pub fn population(&self) -> u32 {
        self.population
    }

    /// The spec's seed (0 if none).
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// The first NPC id (`ids from`, default 0).
    pub fn id_start(&self) -> u32 {
        self.id_start
    }

    /// Parameter names, in file order (the column order of every output).
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// The top-level `param` lines, by parameter index.
    pub fn params(&self) -> &[ParamSpec] {
        &self.params
    }

    /// `(a, b, r)` of every `correlate` line, `a < b` by parameter index.
    pub fn correlations(&self) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
        self.correlations.iter().map(|c| (c.0, c.1, c.2))
    }

    /// Style names by census style index: the default style first (named by
    /// `default_style`, else `default`), then each `style` line's name in
    /// first-appearance order.
    pub fn style_names(&self) -> &[String] {
        &self.style_names
    }

    /// Whether `default_style` named the default style. When it did not, a
    /// brain maps the default style to its style 0 whatever its name.
    pub fn default_style_named(&self) -> bool {
        self.default_style_named
    }

    /// The `style` lines, in file order.
    pub fn style_rules(&self) -> &[StyleRule] {
        &self.style_rules
    }

    /// Archetypes: `base` (the top-level params) first, then each
    /// `archetype` block in file order.
    pub fn archetypes(&self) -> &[Archetype] {
        &self.archetypes
    }

    /// Generate the population with the spec's own seed.
    pub fn generate(&self) -> Population {
        self.generate_with_seed(self.seed)
    }

    /// Generate the population with `seed` instead of the spec's (one spec,
    /// a different village per seed). Allocates; the same bits on every
    /// IEEE 754 platform (runs under [`FpGuard`]).
    pub fn generate_with_seed(&self, seed: u64) -> Population {
        let _fp = FpGuard::new();
        let n = self.population as usize;
        let p = self.params.len();

        // 1. Archetypes: rank NPCs by their lane-0 key, deal quotas in file
        //    order from the front; the rest are `base`.
        let mut archetype = vec![0u32; n];
        if self.archetypes.len() > 1 {
            let mut order: Vec<(u64, u32)> = (0..n as u32)
                .map(|i| (SplitMix64::for_npc(seed, LANE_ARCHETYPE, i).next_u64(), i))
                .collect();
            order.sort_unstable();
            let mut at = 0usize;
            for (ai, a) in self.archetypes.iter().enumerate().skip(1) {
                let k = (quota(self.population, a.ppm) as usize).min(n - at);
                for &(_, i) in &order[at..at + k] {
                    archetype[i as usize] = ai as u32;
                }
                at += k;
            }
        }

        // 2. Params: P latent normals (polar Box-Muller) from lane 1, made
        //    correlated by the Cholesky factor, mapped through each param's
        //    distribution, rounded, clamped, then rounded to f32.
        let mut values = vec![0f32; n * p];
        let mut z = vec![0f64; p];
        let mut zc = vec![0f64; p];
        for i in 0..n {
            let mut rng = SplitMix64::for_npc(seed, LANE_PARAMS, i as u32);
            for zj in z.iter_mut() {
                *zj = rng.next_normal();
            }
            for (r, zr) in zc.iter_mut().enumerate() {
                let mut s = 0.0;
                for (k, zk) in z.iter().enumerate().take(r + 1) {
                    s += self.chol[r * p + k] * zk;
                }
                *zr = s;
            }
            let arch = &self.archetypes[archetype[i] as usize];
            for j in 0..p {
                let spec = arch.params[j].as_ref().unwrap_or(&self.params[j]);
                values[i * p + j] = spec.sample(zc[j]);
            }
        }

        // 3. Styles: rule by rule in file order, the still-unassigned NPCs
        //    whose conditions hold, ranked by that rule's lane-2 key; the
        //    first `quota` of them take the style. The rest: style 0.
        let rules = self.style_rules.len();
        let mut style = vec![0u32; n];
        let mut unfilled = Vec::new();
        if rules > 0 {
            let mut keys = vec![0u64; n * rules];
            for i in 0..n {
                let mut rng = SplitMix64::for_npc(seed, LANE_STYLE, i as u32);
                for r in 0..rules {
                    keys[i * rules + r] = rng.next_u64();
                }
            }
            let mut assigned = vec![false; n];
            for (r, rule) in self.style_rules.iter().enumerate() {
                let want = quota(self.population, rule.ppm);
                let mut eligible: Vec<(u64, u32)> = (0..n)
                    .filter(|&i| {
                        !assigned[i]
                            && rule.when.iter().all(|c| match *c {
                                Cond::Param { param, op, value } => {
                                    op.holds(values[i * p + param], value)
                                }
                                Cond::Archetype(a) => archetype[i] as usize == a,
                            })
                    })
                    .map(|i| (keys[i * rules + r], i as u32))
                    .collect();
                eligible.sort_unstable();
                let got = (want as usize).min(eligible.len());
                for &(_, i) in &eligible[..got] {
                    assigned[i as usize] = true;
                    style[i as usize] = rule.style as u32;
                }
                if (got as u32) < want {
                    unfilled.push(Unfilled {
                        rule: r,
                        wanted: want,
                        got: got as u32,
                    });
                }
            }
        }

        // 4. Names and ids.
        let ids: Vec<u32> = (0..n as u32).map(|i| self.id_start + i).collect();
        let names = match &self.names {
            Names::Prefix(pre) => {
                let width = (self.id_start + self.population - 1).to_string().len();
                ids.iter().map(|id| format!("{pre}_{id:0width$}")).collect()
            }
            Names::Syllables {
                min,
                max,
                syllables,
            } => (0..n as u32)
                .map(|i| {
                    let mut rng = SplitMix64::for_npc(seed, LANE_NAME, i);
                    let k = min + rng.below(max - min + 1);
                    let mut s = String::new();
                    for _ in 0..k {
                        s.push_str(&syllables[rng.below(syllables.len() as u32) as usize]);
                    }
                    let mut c = s.chars();
                    match c.next() {
                        Some(f) => f.to_ascii_uppercase().to_string() + c.as_str(),
                        None => s,
                    }
                })
                .collect(),
        };

        Population {
            seed,
            param_count: p,
            ids,
            names,
            archetype,
            style,
            values,
            unfilled,
        }
    }
}

fn no_more<'a>(ln: usize, mut it: impl Iterator<Item = &'a str>) -> Result<()> {
    match it.next() {
        None => Ok(()),
        Some(w) => Err(syntax(
            ln,
            format!("unexpected '{w}' at the end of the line"),
        )),
    }
}

/// An `archetype` block as read: name, share, line, overrides.
type RawArchetype = (String, u32, usize, Vec<(String, ParamSpec)>);

enum RawCond {
    Param(String, CmpOp, f32),
    Archetype(String),
}

fn parse_cond(ln: usize, w: &[&str]) -> Result<RawCond> {
    match w {
        ["archetype", a] => Ok(RawCond::Archetype(
            ident(ln, "archetype name", Some(a))?.to_owned(),
        )),
        [p, op, v] => {
            let p = ident(ln, "param name", Some(p))?.to_owned();
            let op = CmpOp::parse(op).ok_or_else(|| {
                syntax(
                    ln,
                    format!("unknown comparison '{op}' (use < <= > >= == !=)"),
                )
            })?;
            let v = num(ln, "threshold", Some(v))?;
            Ok(RawCond::Param(p, op, v as f32))
        }
        _ => Err(syntax(
            ln,
            "a condition is '<param> <op> <number>' or 'archetype <name>', joined by 'and'",
        )),
    }
}

fn parse_param(ln: usize, w: &[&str]) -> Result<ParamSpec> {
    let mut it = w.iter().copied().peekable();
    let kind = it.next().ok_or_else(|| {
        syntax(
            ln,
            "missing distribution (normal, uniform, beta, choice or const)",
        )
    })?;
    let dist = match kind {
        "normal" => {
            if it.next() != Some("mean") {
                return Err(syntax(ln, "expected 'normal mean <m> sd <s>'"));
            }
            let mean = num(ln, "mean", it.next())?;
            if it.next() != Some("sd") {
                return Err(syntax(ln, "expected 'normal mean <m> sd <s>'"));
            }
            let sd = num(ln, "sd", it.next())?;
            if sd < 0.0 {
                return Err(syntax(ln, "sd must be >= 0"));
            }
            Dist::Normal { mean, sd }
        }
        "uniform" => {
            let lo = num(ln, "low end", it.next())?;
            let hi = num(ln, "high end", it.next())?;
            if hi < lo {
                return Err(syntax(ln, "uniform needs low <= high"));
            }
            Dist::Uniform { lo, hi }
        }
        "beta" => {
            let a = num(ln, "beta a", it.next())?;
            let b = num(ln, "beta b", it.next())?;
            if !(0.05..=1000.0).contains(&a) || !(0.05..=1000.0).contains(&b) {
                return Err(syntax(ln, "beta shapes a and b must be 0.05 to 1000"));
            }
            let (lo, hi) = if it.peek() == Some(&"scale") {
                it.next();
                let lo = num(ln, "scale low end", it.next())?;
                let hi = num(ln, "scale high end", it.next())?;
                if hi < lo {
                    return Err(syntax(ln, "scale needs low <= high"));
                }
                (lo, hi)
            } else {
                (0.0, 1.0)
            };
            Dist::Beta {
                a,
                b,
                lo,
                hi,
                ln_beta: ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b),
            }
        }
        "choice" => {
            let mut values = Vec::new();
            while let Some(&v) = it.peek() {
                if matches!(v, "weights" | "round" | "clamp") {
                    break;
                }
                it.next();
                values.push(num(ln, "choice value", Some(v))? as f32);
            }
            if values.is_empty() || values.len() > 64 {
                return Err(syntax(ln, "choice lists 1 to 64 values"));
            }
            let weights = if it.peek() == Some(&"weights") {
                it.next();
                let mut ws = Vec::new();
                for _ in 0..values.len() {
                    let w = num(ln, "weight", it.next())?;
                    if w <= 0.0 {
                        return Err(syntax(ln, "choice weights must be > 0"));
                    }
                    ws.push(w);
                }
                ws
            } else {
                vec![1.0; values.len()]
            };
            Dist::Choice { values, weights }
        }
        "const" => Dist::Const(num(ln, "value", it.next())? as f32),
        other => {
            return Err(syntax(
                ln,
                format!("unknown distribution '{other}' (normal, uniform, beta, choice or const)"),
            ))
        }
    };
    let mut round = None;
    let mut clamp = None;
    while let Some(w) = it.next() {
        match w {
            "round" if round.is_none() => {
                let s = num(ln, "round step", it.next())?;
                if s <= 0.0 {
                    return Err(syntax(ln, "round step must be > 0"));
                }
                round = Some(s);
            }
            "clamp" if clamp.is_none() => {
                let lo = num(ln, "clamp low end", it.next())?;
                let hi = num(ln, "clamp high end", it.next())?;
                if hi < lo {
                    return Err(syntax(ln, "clamp needs low <= high"));
                }
                clamp = Some((lo, hi));
            }
            other => {
                return Err(syntax(
                    ln,
                    format!("unexpected '{other}' (a param line may end in 'round <step>' and 'clamp <lo> <hi>')"),
                ))
            }
        }
    }
    Ok(ParamSpec {
        dist,
        round,
        clamp,
        line: ln,
    })
}

/// The correlation matrix's lower Cholesky factor `L` (`C = L L^T`), f64,
/// row-major. Column by column (`j` ascending), each row `i >= j` (ascending):
/// `s = C[i][j] - sum_{k<j} L[i][k] L[j][k]` (k ascending), then
/// `L[j][j] = sqrt(s)` or `L[i][j] = s / L[j][j]`. A pivot `s <= 1e-9` means
/// the correlations cannot all hold at once.
fn cholesky(p: usize, corr: &[(usize, usize, f64, usize)], names: &[String]) -> Result<Vec<f64>> {
    let mut c = vec![0f64; p * p];
    for i in 0..p {
        c[i * p + i] = 1.0;
    }
    for &(a, b, r, _) in corr {
        c[a * p + b] = r;
        c[b * p + a] = r;
    }
    let mut l = vec![0f64; p * p];
    for j in 0..p {
        for i in j..p {
            let mut s = c[i * p + j];
            for k in 0..j {
                s -= l[i * p + k] * l[j * p + k];
            }
            if i == j {
                if s.is_nan() || s <= 1e-9 {
                    let ln = corr.iter().map(|c| c.3).max().unwrap_or(1);
                    return Err(syntax(
                        ln,
                        format!(
                            "the correlations cannot all hold at once (no valid correlation \
                             matrix; the trouble shows at param '{}'): weaken some of them",
                            names[j]
                        ),
                    ));
                }
                l[j * p + j] = s.sqrt();
            } else {
                l[i * p + j] = s / l[j * p + j];
            }
        }
    }
    Ok(l)
}

impl ParamSpec {
    /// The f32 value for a (correlated) latent standard normal `z`.
    fn sample(&self, z: f64) -> f32 {
        let mut x = match &self.dist {
            Dist::Normal { mean, sd } => mean + sd * z,
            Dist::Uniform { lo, hi } => lo + (hi - lo) * normal_cdf(z),
            Dist::Beta {
                a,
                b,
                lo,
                hi,
                ln_beta,
            } => lo + (hi - lo) * beta_quantile(normal_cdf(z), *a, *b, *ln_beta),
            Dist::Choice { values, weights } => {
                let u = normal_cdf(z);
                let total: f64 = weights.iter().sum();
                let target = u * total;
                let mut cum = 0.0;
                let mut pick = values.len() - 1;
                for (i, w) in weights.iter().enumerate() {
                    cum += w;
                    if target < cum {
                        pick = i;
                        break;
                    }
                }
                f64::from(values[pick])
            }
            Dist::Const(v) => f64::from(*v),
        };
        if let Some(step) = self.round {
            x = (x / step).round() * step;
        }
        if let Some((lo, hi)) = self.clamp {
            x = x.max(lo).min(hi);
        }
        x as f32
    }

    /// The line as a spec writes it (without `param <name>`).
    pub fn to_text(&self) -> String {
        let mut s = match &self.dist {
            Dist::Normal { mean, sd } => format!("normal mean {mean} sd {sd}"),
            Dist::Uniform { lo, hi } => format!("uniform {lo} {hi}"),
            Dist::Beta { a, b, lo, hi, .. } => {
                if *lo == 0.0 && *hi == 1.0 {
                    format!("beta {a} {b}")
                } else {
                    format!("beta {a} {b} scale {lo} {hi}")
                }
            }
            Dist::Choice { values, weights } => {
                let v: Vec<String> = values.iter().map(|v| v.to_string()).collect();
                let mut s = format!("choice {}", v.join(" "));
                if weights.iter().any(|w| *w != 1.0) {
                    let w: Vec<String> = weights.iter().map(|w| w.to_string()).collect();
                    s.push_str(" weights ");
                    s.push_str(&w.join(" "));
                }
                s
            }
            Dist::Const(v) => format!("const {v}"),
        };
        if let Some(r) = self.round {
            s.push_str(&format!(" round {r}"));
        }
        if let Some((lo, hi)) = self.clamp {
            s.push_str(&format!(" clamp {lo} {hi}"));
        }
        s
    }
}

/// `ln(sqrt(2 pi))`.
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_8;

/// Standard normal CDF `Phi(z)` (Marsaglia 2004): `0` below `-8.5`, `1`
/// above `8.5`, else `0.5 + phi(z) (z + z^3/3 + z^5/(3*5) + ...)`, summed
/// until the sum stops changing (at most 1000 terms), with
/// `phi(z) = exp64(-z^2/2 - ln(sqrt(2 pi)))`. Absolute error about 1e-15.
pub fn normal_cdf(z: f64) -> f64 {
    if z.is_nan() {
        return 0.5;
    }
    if z < -8.5 {
        return 0.0;
    }
    if z > 8.5 {
        return 1.0;
    }
    let q = z * z;
    let mut s = z;
    let mut t = 0.0;
    let mut b = z;
    let mut i = 1.0;
    let mut n = 0;
    while s != t && n < 1000 {
        t = s;
        i += 2.0;
        b *= q / i;
        s += b;
        n += 1;
    }
    (0.5 + s * exp64(-0.5 * q - LN_SQRT_2PI)).clamp(0.0, 1.0)
}

/// Lanczos (g = 7, 9 terms) coefficients.
const LANCZOS: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

/// `ln Gamma(x)` for `x > 0`: below `0.5` by `ln Gamma(x+1) - ln x`, else
/// Lanczos (g = 7): `y = x - 1`, `a = c0 + sum_{i=1..8} c_i / (y + i)`,
/// `t = y + 7.5`, `ln(sqrt(2 pi)) + (y + 0.5) ln t - t + ln a`.
pub fn ln_gamma(x: f64) -> f64 {
    if x < 0.5 {
        return ln_gamma(x + 1.0) - ln64(x);
    }
    let y = x - 1.0;
    let mut a = LANCZOS[0];
    for (i, c) in LANCZOS.iter().enumerate().skip(1) {
        a += c / (y + i as f64);
    }
    let t = y + 7.5;
    LN_SQRT_2PI + (y + 0.5) * ln64(t) - t + ln64(a)
}

/// Regularized incomplete beta `I_x(a, b)` by its continued fraction
/// (modified Lentz, as in Numerical Recipes `betai`/`betacf`; at most 300
/// terms, stop when `|delta - 1| < 1e-15`, tiny = 1e-300), using the
/// symmetry `1 - I_{1-x}(b, a)` when `x >= (a + 1) / (a + b + 2)`.
pub fn incomplete_beta(x: f64, a: f64, b: f64, ln_beta: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let front = exp64(a * ln64(x) + b * ln64(1.0 - x) - ln_beta);
    if x < (a + 1.0) / (a + b + 2.0) {
        front * beta_cf(x, a, b) / a
    } else {
        1.0 - front * beta_cf(1.0 - x, b, a) / b
    }
}

fn beta_cf(x: f64, a: f64, b: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=300 {
        let m = m as f64;
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    h
}

/// The Beta(a, b) quantile of `u` by 64 bisection steps on `[0, 1]`:
/// `mid = (lo + hi) / 2`; `I_mid < u` moves `lo` up, else `hi` down; the
/// answer is the final `(lo + hi) / 2`. `0` for `u <= 0`, `1` for `u >= 1`.
pub fn beta_quantile(u: f64, a: f64, b: f64, ln_beta: f64) -> f64 {
    if u <= 0.0 {
        return 0.0;
    }
    if u >= 1.0 {
        return 1.0;
    }
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if incomplete_beta(mid, a, b, ln_beta) < u {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// `asin(y)` for `|y| <= 0.5` by its series (60 terms); used only to print
/// the rank correlation a latent correlation implies.
fn asin_small(y: f64) -> f64 {
    let y2 = y * y;
    let mut term = y; // (2n)! / (4^n (n!)^2) * y^(2n+1)
    let mut s = y;
    for n in 1..60 {
        let n = n as f64;
        term *= y2 * (2.0 * n - 1.0) / (2.0 * n);
        s += term / (2.0 * n + 1.0);
    }
    s
}

/// The Spearman rank correlation a Gaussian copula with latent correlation
/// `r` gives any two continuous params: `(6 / pi) asin(r / 2)`.
pub fn expected_rank_correlation(r: f64) -> f64 {
    6.0 / std::f64::consts::PI * asin_small(r / 2.0)
}

/// A `style` line that could not take its whole share: fewer NPCs met its
/// `when` conditions (and were still unassigned) than its quota.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unfilled {
    /// Index into [`CensusSpec::style_rules`].
    pub rule: usize,
    /// NPCs the share asked for.
    pub wanted: u32,
    /// NPCs that got the style.
    pub got: u32,
}

/// A generated population: one row per NPC.
#[derive(Clone, Debug, PartialEq)]
pub struct Population {
    seed: u64,
    param_count: usize,
    ids: Vec<u32>,
    names: Vec<String>,
    archetype: Vec<u32>,
    style: Vec<u32>,
    values: Vec<f32>,
    unfilled: Vec<Unfilled>,
}

impl Population {
    /// The seed it was generated with.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// NPCs.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether there are none (never, for a parsed spec).
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Parameters per NPC.
    pub fn param_count(&self) -> usize {
        self.param_count
    }

    /// NPC ids (`ids from` + row).
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// NPC names.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Archetype index of each NPC (0 = `base`).
    pub fn archetypes(&self) -> &[u32] {
        &self.archetype
    }

    /// Census style index of each NPC (0 = the default style).
    pub fn styles(&self) -> &[u32] {
        &self.style
    }

    /// Parameter values, row-major (`len() * param_count()`).
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// One NPC's parameter values.
    pub fn row(&self, i: usize) -> &[f32] {
        &self.values[i * self.param_count..(i + 1) * self.param_count]
    }

    /// One parameter's values over the population.
    pub fn column(&self, j: usize) -> Vec<f32> {
        (0..self.len())
            .map(|i| self.values[i * self.param_count + j])
            .collect()
    }

    /// The `style` lines that could not take their whole share.
    pub fn unfilled(&self) -> &[Unfilled] {
        &self.unfilled
    }

    /// FNV-1a 64 over every row in order: `npc_id`, archetype index, style
    /// index and each param's f32 bits (each a little-endian u32), then the
    /// name's UTF-8 bytes and a 0 byte. Equal digests mean the same
    /// population, bit for bit.
    pub fn digest(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |b: u8| {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        for i in 0..self.len() {
            for w in [self.ids[i], self.archetype[i], self.style[i]]
                .into_iter()
                .chain(self.row(i).iter().map(|v| v.to_bits()))
            {
                w.to_le_bytes().into_iter().for_each(&mut eat);
            }
            self.names[i].bytes().for_each(&mut eat);
            eat(0);
        }
        h
    }

    /// CSV: a header `npc_id,name,archetype,style,<params...>`, then one line
    /// per NPC. Values print as the shortest decimal that reads back to the
    /// same f32 (Rust's formatting, not the C library's, so the text is the
    /// same everywhere). Names are identifiers, so nothing needs quoting.
    pub fn to_csv(&self, spec: &CensusSpec) -> String {
        let mut s = String::from("npc_id,name,archetype,style");
        for p in spec.param_names() {
            s.push(',');
            s.push_str(p);
        }
        s.push('\n');
        for i in 0..self.len() {
            s.push_str(&format!(
                "{},{},{},{}",
                self.ids[i],
                self.names[i],
                spec.archetypes[self.archetype[i] as usize].name,
                spec.style_names[self.style[i] as usize]
            ));
            for v in self.row(i) {
                s.push(',');
                s.push_str(&v.to_string());
            }
            s.push('\n');
        }
        s
    }

    /// JSON: `{"census", "seed", "population", "digest", "params", "npcs":
    /// [{"npc_id", "name", "archetype", "style", "params": {...}}]}`, one NPC
    /// per line. The digest is a hex string (`"0x..."`), so it survives
    /// JSON readers that hold numbers as doubles.
    pub fn to_json(&self, spec: &CensusSpec) -> String {
        let mut s = format!(
            "{{\"census\":\"{}\",\"seed\":{},\"population\":{},\"digest\":\"{:#018x}\",\"params\":[",
            spec.name,
            self.seed,
            self.len(),
            self.digest()
        );
        let quoted: Vec<String> = spec
            .param_names()
            .iter()
            .map(|p| format!("\"{p}\""))
            .collect();
        s.push_str(&quoted.join(","));
        s.push_str("],\"npcs\":[\n");
        for i in 0..self.len() {
            s.push_str(&format!(
                "{{\"npc_id\":{},\"name\":\"{}\",\"archetype\":\"{}\",\"style\":\"{}\",\"params\":{{",
                self.ids[i],
                self.names[i],
                spec.archetypes[self.archetype[i] as usize].name,
                spec.style_names[self.style[i] as usize]
            ));
            for (j, v) in self.row(i).iter().enumerate() {
                if j > 0 {
                    s.push(',');
                }
                // Shortest round-trip form; never NaN or infinite (every
                // distribution is finite).
                s.push_str(&format!("\"{}\":{}", spec.param_names[j], v));
            }
            s.push_str("}}");
            if i + 1 < self.len() {
                s.push(',');
            }
            s.push('\n');
        }
        s.push_str("]}\n");
        s
    }

    /// Measure the population against its spec. See [`CensusReport`].
    pub fn report(&self, spec: &CensusSpec) -> CensusReport {
        let n = self.len();
        let params = (0..self.param_count)
            .map(|j| ParamStats::of(&spec.param_names[j], &self.column(j)))
            .collect();
        let correlations = spec
            .correlations()
            .map(|(a, b, r)| {
                let (xa, xb) = (self.column(a), self.column(b));
                // Within each archetype (the spec's correlation holds there;
                // archetypes with other means shift the overall figure),
                // pooled by NPC count. An archetype that holds either param
                // constant, or has fewer than 3 NPCs, is left out.
                let (mut sum, mut used) = (0.0, 0u32);
                for k in 0..spec.archetypes.len() as u32 {
                    let rows: Vec<usize> = (0..n).filter(|&i| self.archetype[i] == k).collect();
                    let ya: Vec<f32> = rows.iter().map(|&i| xa[i]).collect();
                    let yb: Vec<f32> = rows.iter().map(|&i| xb[i]).collect();
                    let constant = |v: &[f32]| v.iter().all(|x| *x == v[0]);
                    if rows.len() < 3 || constant(&ya) || constant(&yb) {
                        continue;
                    }
                    sum += pearson(&ranks(&ya), &ranks(&yb)) * rows.len() as f64;
                    used += rows.len() as u32;
                }
                CorrelationCheck {
                    a,
                    b,
                    target: r,
                    expected_rank: expected_rank_correlation(r),
                    pearson: pearson(&xa, &xb),
                    spearman: pearson(&ranks(&xa), &ranks(&xb)),
                    within_spearman: if used > 0 { sum / f64::from(used) } else { 0.0 },
                    within_n: used,
                }
            })
            .collect();
        let mut style_counts = vec![0u32; spec.style_names.len()];
        for &s in &self.style {
            style_counts[s as usize] += 1;
        }
        let mut archetype_counts = vec![0u32; spec.archetypes.len()];
        for &a in &self.archetype {
            archetype_counts[a as usize] += 1;
        }
        CensusReport {
            population: n as u32,
            seed: self.seed,
            digest: self.digest(),
            params,
            correlations,
            style_counts,
            archetype_counts,
            unfilled: self.unfilled.clone(),
        }
    }
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// Pearson correlation (0 if either side is constant).
fn pearson(a: &[f32], b: &[f32]) -> f64 {
    let a: Vec<f64> = a.iter().map(|&v| f64::from(v)).collect();
    let b: Vec<f64> = b.iter().map(|&v| f64::from(v)).collect();
    let (ma, mb) = (mean(&a), mean(&b));
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(&b) {
        let (dx, dy) = (x - ma, y - mb);
        sab += dx * dy;
        saa += dx * dx;
        sbb += dy * dy;
    }
    if saa == 0.0 || sbb == 0.0 {
        0.0
    } else {
        sab / (saa.sqrt() * sbb.sqrt())
    }
}

/// Ranks `1..=n`, ties sharing their average rank.
fn ranks(x: &[f32]) -> Vec<f32> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&i, &j| x[i].total_cmp(&x[j]).then(i.cmp(&j)));
    let mut r = vec![0f32; x.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && x[idx[j + 1]] == x[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for &k in &idx[i..=j] {
            r[k] = avg as f32;
        }
        i = j + 1;
    }
    r
}

/// Summary of one parameter's values.
#[derive(Clone, Debug, PartialEq)]
pub struct ParamStats {
    /// Parameter name.
    pub name: String,
    /// Mean.
    pub mean: f64,
    /// Standard deviation (population).
    pub sd: f64,
    /// Minimum.
    pub min: f32,
    /// 5th, 25th, 50th, 75th and 95th percentiles (nearest rank).
    pub quantiles: [f32; 5],
    /// Maximum.
    pub max: f32,
    /// Counts in 10 equal bins from `min` to `max` (all in bin 0 when the
    /// param is constant).
    pub histogram: [u32; 10],
}

impl ParamStats {
    fn of(name: &str, v: &[f32]) -> Self {
        let mut s = v.to_vec();
        s.sort_by(f32::total_cmp);
        let x: Vec<f64> = v.iter().map(|&a| f64::from(a)).collect();
        let m = mean(&x);
        let var = x.iter().map(|a| (a - m) * (a - m)).sum::<f64>() / x.len() as f64;
        let q = |p: u64| {
            // Nearest rank: ceil(p/100 * n), 1-based.
            let n = s.len() as u64;
            let r = (p * n).div_ceil(100).max(1);
            s[(r - 1) as usize]
        };
        let (min, max) = (s[0], s[s.len() - 1]);
        let mut histogram = [0u32; 10];
        let w = f64::from(max) - f64::from(min);
        for &a in v {
            let b = if w > 0.0 {
                (((f64::from(a) - f64::from(min)) / w * 10.0) as usize).min(9)
            } else {
                0
            };
            histogram[b] += 1;
        }
        Self {
            name: name.to_owned(),
            mean: m,
            sd: var.sqrt(),
            min,
            quantiles: [q(5), q(25), q(50), q(75), q(95)],
            max,
            histogram,
        }
    }
}

/// One `correlate` line, measured.
#[derive(Clone, Debug, PartialEq)]
pub struct CorrelationCheck {
    /// Parameter index.
    pub a: usize,
    /// Parameter index.
    pub b: usize,
    /// The spec's (latent) correlation.
    pub target: f64,
    /// The rank correlation that implies for continuous params:
    /// [`expected_rank_correlation`].
    pub expected_rank: f64,
    /// Realized Pearson correlation of the values.
    pub pearson: f64,
    /// Realized Spearman (rank) correlation over the whole population.
    pub spearman: f64,
    /// Realized Spearman correlation within each archetype, averaged by
    /// NPC count: what the spec's correlation controls (archetypes with
    /// different means move the overall figure).
    pub within_spearman: f64,
    /// NPCs [`Self::within_spearman`] was measured on.
    pub within_n: u32,
}

impl CorrelationCheck {
    /// Whether the realized within-archetype rank correlation is within
    /// `tol` of what the spec implies.
    pub fn within(&self, tol: f64) -> bool {
        self.within_n >= 3 && (self.within_spearman - self.expected_rank).abs() <= tol
    }

    /// The tolerance [`CensusReport::ok`] uses: `4 / sqrt(within_n)`, about
    /// four standard errors of a rank correlation.
    pub fn tolerance(&self) -> f64 {
        4.0 / f64::from(self.within_n.max(1)).sqrt()
    }
}

/// What a generated population looks like next to its spec.
#[derive(Clone, Debug, PartialEq)]
pub struct CensusReport {
    /// NPCs.
    pub population: u32,
    /// Seed used.
    pub seed: u64,
    /// [`Population::digest`].
    pub digest: u64,
    /// Per-param summaries, in param order.
    pub params: Vec<ParamStats>,
    /// Each `correlate` line, measured.
    pub correlations: Vec<CorrelationCheck>,
    /// NPCs per census style index.
    pub style_counts: Vec<u32>,
    /// NPCs per archetype index.
    pub archetype_counts: Vec<u32>,
    /// Style lines short of their share.
    pub unfilled: Vec<Unfilled>,
}

impl CensusReport {
    /// Whether every correlation is within tolerance and every style line
    /// got its share.
    pub fn ok(&self) -> bool {
        self.unfilled.is_empty() && self.correlations.iter().all(|c| c.within(c.tolerance()))
    }

    /// A plain-text report: per-param quantiles and a histogram bar chart,
    /// correlations (target, implied rank, realized Pearson and Spearman,
    /// `ok` / `OFF`), archetype and style counts against their quotas.
    pub fn to_text(&self, spec: &CensusSpec) -> String {
        let mut s = format!(
            "census {}: {} NPCs, seed {}, digest {:#018x}\n",
            spec.name, self.population, self.seed, self.digest
        );
        s.push_str("\nparams          mean      sd       min      p5       p25      p50      p75      p95      max\n");
        for p in &self.params {
            s.push_str(&format!(
                "  {:<12} {:>8.4} {:>8.4} {:>8.4} {:>8.4} {:>8.4} {:>8.4} {:>8.4} {:>8.4} {:>8.4}\n",
                p.name,
                p.mean,
                p.sd,
                p.min,
                p.quantiles[0],
                p.quantiles[1],
                p.quantiles[2],
                p.quantiles[3],
                p.quantiles[4],
                p.max
            ));
        }
        for p in &self.params {
            s.push_str(&format!("\n{} (10 bins, {} to {})\n", p.name, p.min, p.max));
            let top = p.histogram.iter().copied().max().unwrap_or(1).max(1);
            let w = f64::from(p.max) - f64::from(p.min);
            for (b, &c) in p.histogram.iter().enumerate() {
                let lo = f64::from(p.min) + w * b as f64 / 10.0;
                let bar = (c as usize * 40).div_ceil(top as usize);
                s.push_str(&format!("  {lo:>9.4} | {:<40} {c}\n", "#".repeat(bar)));
            }
        }
        if !self.correlations.is_empty() {
            s.push_str(
                "\ncorrelations (rank: Spearman; 'within' is per archetype, what the spec sets)\n  \
                 pair                     target  rank-target  pearson    rank   within  tolerance\n",
            );
            for c in &self.correlations {
                let pair = format!("{} ~ {}", spec.param_names[c.a], spec.param_names[c.b]);
                let tol = c.tolerance();
                s.push_str(&format!(
                    "  {pair:<24} {:>6.3} {:>12.3} {:>8.3} {:>7.3} {:>8.3} {:>10.3}  {}\n",
                    c.target,
                    c.expected_rank,
                    c.pearson,
                    c.spearman,
                    c.within_spearman,
                    tol,
                    if c.within(tol) { "ok" } else { "OFF" }
                ));
            }
        }
        if spec.archetypes.len() > 1 {
            s.push_str("\narchetypes\n");
            for (i, a) in spec.archetypes.iter().enumerate() {
                let want = if i == 0 {
                    "rest".to_owned()
                } else {
                    quota(self.population, a.ppm).to_string()
                };
                s.push_str(&format!(
                    "  {:<16} {:>7}  (quota {want})\n",
                    a.name, self.archetype_counts[i]
                ));
            }
        }
        s.push_str("\nstyles\n");
        for (i, name) in spec.style_names.iter().enumerate() {
            let quotas: Vec<String> = spec
                .style_rules
                .iter()
                .filter(|r| r.style == i)
                .map(|r| quota(self.population, r.ppm).to_string())
                .collect();
            let want = if i == 0 && quotas.is_empty() {
                "rest".to_owned()
            } else if i == 0 {
                format!("rest + {}", quotas.join(" + "))
            } else {
                quotas.join(" + ")
            };
            s.push_str(&format!(
                "  {name:<16} {:>7}  (quota {want})\n",
                self.style_counts[i]
            ));
        }
        for u in &self.unfilled {
            let r = &spec.style_rules[u.rule];
            s.push_str(&format!(
                "  warning: line {}: style '{}' wanted {} NPCs but only {} met its conditions\n",
                r.line, spec.style_names[r.style], u.wanted, u.got
            ));
        }
        s.push_str(if self.ok() {
            "\nresult: ok\n"
        } else {
            "\nresult: OFF (see above)\n"
        });
        s
    }
}

/// Compare a spec with the brain that will play it. Warnings (codes):
///
/// * `unread-param`: the census sets a param that is not one of the
///   brain's features, so the brain never reads it.
/// * `unset-param`: the brain multiplies by a feature with `times <param>`
///   and the census does not set it.
/// * `unknown-style`: a census style is not one of the brain's styles (a
///   row with it would fail in the thinker).
/// * `unused-style`: a brain style the census never assigns.
///
/// An empty list means they match.
pub fn check(spec: &CensusSpec, brain: &Brain) -> Vec<Warning> {
    let mut out = Vec::new();
    for (j, p) in spec.param_names.iter().enumerate() {
        if brain.feature_id(p).is_none() {
            out.push(Warning {
                code: "unread-param",
                message: format!(
                    "line {}: param '{p}' is not a feature of the brain, so the brain never reads it",
                    spec.params[j].line
                ),
            });
        }
    }
    let mut times: Vec<u32> = brain.curves().iter().filter_map(|c| c.times).collect();
    times.sort_unstable();
    times.dedup();
    for t in times {
        let name = &brain.feature_names()[t as usize];
        if !spec.param_names.contains(name) {
            out.push(Warning {
                code: "unset-param",
                message: format!(
                    "the brain reads 'times {name}' but the census does not set '{name}'"
                ),
            });
        }
    }
    let mut used = vec![false; brain.style_count() as usize];
    for (i, s) in spec.style_names.iter().enumerate() {
        let assigned = i == 0 || spec.style_rules.iter().any(|r| r.style == i);
        if i == 0 && !spec.default_style_named {
            used[0] = true;
            continue;
        }
        match brain.style_id(s) {
            Some(id) => {
                if assigned {
                    used[id as usize] = true;
                }
            }
            None => {
                let line = if i == 0 {
                    spec.default_style_line
                } else {
                    spec.style_rules
                        .iter()
                        .find(|r| r.style == i)
                        .map_or(0, |r| r.line)
                };
                out.push(Warning {
                    code: "unknown-style",
                    message: format!(
                        "line {line}: style '{s}' is not a style of the brain (its styles: {})",
                        brain.style_names().join(", ")
                    ),
                });
            }
        }
    }
    for (id, u) in used.iter().enumerate() {
        if !u {
            out.push(Warning {
                code: "unused-style",
                message: format!(
                    "the brain's style '{}' is never assigned by the census",
                    brain.style_names()[id]
                ),
            });
        }
    }
    out
}

/// Brain style id of each census style index: the unnamed default style is
/// the brain's style 0; a named style is looked up by name. `Err` names the
/// first census style the brain lacks.
pub fn brain_style_ids(spec: &CensusSpec, brain: &Brain) -> std::result::Result<Vec<u32>, String> {
    spec.style_names
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if i == 0 && !spec.default_style_named {
                Ok(0)
            } else {
                brain.style_id(s).ok_or_else(|| s.clone())
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_matches_the_reference_sequence() {
        // splitmix64 seeded with 0, as in Vigna's reference implementation.
        let mut r = SplitMix64 { state: 0 };
        assert_eq!(r.next_u64(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(r.next_u64(), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(r.next_u64(), 0x06c4_5d18_8009_454f);
    }

    #[test]
    fn percent_parses_exactly() {
        assert_eq!(percent(1, Some("10%")).unwrap(), 100_000);
        assert_eq!(percent(1, Some("12.5%")).unwrap(), 125_000);
        assert_eq!(percent(1, Some("0.0001%")).unwrap(), 1);
        assert_eq!(percent(1, Some("100%")).unwrap(), 1_000_000);
        for bad in ["10", "%", "1.%", "101%", "1.00001%", "-1%", "a%"] {
            assert!(percent(1, Some(bad)).is_err(), "{bad}");
        }
        assert_eq!(quota(500, 100_000), 50);
        assert_eq!(quota(5, 100_000), 1); // 0.5 rounds up
        assert_eq!(quota(3, 100_000), 0);
    }

    #[test]
    fn normal_cdf_and_beta_are_close_to_reference_values() {
        for (z, want) in [
            (0.0, 0.5),
            (1.0, 0.841_344_746_068_542_9),
            (-1.96, 0.024_997_895_148_220_435),
            (3.0, 0.998_650_101_968_369_9),
            (-6.0, 9.865_876_450_376_946e-10),
        ] {
            assert!(
                (normal_cdf(z) - want).abs() < 1e-14,
                "Phi({z}) = {}",
                normal_cdf(z)
            );
        }
        assert!((ln_gamma(0.5) - 0.572_364_942_924_700_1).abs() < 1e-13);
        assert!((ln_gamma(10.0) - 12.801_827_480_081_469).abs() < 1e-12);
        assert!((ln_gamma(0.1) - 2.252_712_651_734_206).abs() < 1e-12);
        // Beta(2, 5): median 0.26445..., I_0.5(2, 5) = 57/64.
        let lb = ln_gamma(2.0) + ln_gamma(5.0) - ln_gamma(7.0);
        assert!((incomplete_beta(0.5, 2.0, 5.0, lb) - 57.0 / 64.0).abs() < 1e-13);
        let med = beta_quantile(0.5, 2.0, 5.0, lb);
        assert!((med - 0.264_449_983_295_660_05).abs() < 1e-10, "{med}");
        // Beta(1, 1) is uniform.
        assert!((beta_quantile(0.3, 1.0, 1.0, 0.0) - 0.3).abs() < 1e-12);
        assert!((expected_rank_correlation(0.5) - 0.482_583_739_530_997_4).abs() < 1e-12);
    }

    #[test]
    fn cholesky_rebuilds_the_matrix_and_refuses_impossible_ones() {
        let names: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let corr = [(0, 1, 0.5, 1), (0, 2, -0.3, 2), (1, 2, 0.2, 3)];
        let l = cholesky(3, &corr, &names).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                let c: f64 = (0..3).map(|k| l[i * 3 + k] * l[j * 3 + k]).sum();
                let want = if i == j {
                    1.0
                } else {
                    corr.iter()
                        .find(|x| (x.0 == i.min(j)) && x.1 == i.max(j))
                        .unwrap()
                        .2
                };
                assert!((c - want).abs() < 1e-12);
            }
        }
        let bad = [(0, 1, 0.9, 1), (0, 2, 0.9, 2), (1, 2, -0.9, 3)];
        let e = cholesky(3, &bad, &names).unwrap_err().to_string();
        assert!(e.contains("cannot all hold"), "{e}");
    }
}
