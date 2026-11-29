//! Plug-and-play NPC brain file and batched graph builder (Step 3).
//!
//! One [`Brain`] holds the metadata, layer shapes and contiguous `f32` weights
//! for every NPC of a role:
//! * `brain_version`, `schema_version`, `min_abi`
//! * `feature_names` (`feature_count`), `action_names` (`action_count`)
//! * `layer_shapes`: `(in_0, out_0), ..., (in_{L-1}, out_{L-1})` with
//!   `in_0 == feature_count`, `in_{l+1} == out_l`, and `out_{L-1} == action_count`
//! * `weights`: contiguous `f32` storage of `W_0, b_0, ..., W_{L-1}, b_{L-1}`
//! * `style_count`, `confidence_threshold`, `safe_action_id`
//!
//! ## Arena math (`max_batch`)
//! For a batch of `B` rows and hidden dimensions `H_0, ..., H_{L-2}` (`A` actions,
//! `F` features):
//! * Every hidden layer `l < L - 1` uses [`Graph::matmul_bias_relu`], which
//!   `GpuEngine::prepare` fuses into a single `MatMul + Bias + ReLU`
//!   dispatch and elides the two intermediate `[B, H_l]` tensors from the arena.
//!   Thus the largest live hidden activation tensor in the arena is
//!   `B * max(H_l) * 4` bytes.
//! * The ring is sized once at engine creation time and never grows;
//!   [`Brain::max_batch`] computes from a [`RingConfig`]
//!   (and optional remote shared-data size) the exact maximum `B` that fits in
//!   `arena_bytes`, `upload_bytes` and `readback_bytes`.

use crate::coord::{Coordination, RoleBias, RoleDef, TokenPool};
use crate::cpu;
use crate::curve::{Curve, CurveKind, MAX_CURVES, MAX_CURVE_POINTS};
use crate::modes::{CmpOp, Condition, ModeDef, Modes, Transition};
use crate::modes::{MAX_CONDITIONS, MAX_MODES, MAX_TRANSITIONS};
use crate::suggest::did_you_mean;
use std::path::Path;

use crate::error::{CoreError, Result};
use crate::gpu::RingConfig;
use crate::graph::Graph;
use crate::plan::{
    CostTerm, PlanAction, PlanDef, PlanGoal, DEFAULT_PLAN_NODES, MAX_FACTS, MAX_PLAN_NODES,
};
use crate::tensor::Shape;

/// Magic header of a binary brain file (`"UAEBRN01"`).
pub const BRAIN_MAGIC: u64 = 0x3130_4e52_4245_4155;

/// Current binary format version of [`Brain::to_bytes`] / [`Brain::from_bytes`].
///
/// Version 3 added the per-target features (`target_features` names and the
/// `action_count * target_feature_count` target weights). Version 4 added the
/// long-term goals (`goal` blocks, `interrupt_goal`, `goal_weight`, `plan_bonus`).
/// Version 6 added `plan_len`. Version 7 added each goal's target weights.
/// Version 8 added response curves. Version 9 added per-action
/// `switch_cost` / `keep_bonus` and `consider` lines. Version 12 added
/// `variety`. Version 13 added `times <feature>` on derived input columns
/// (per-NPC parameters). Version 14 added `scoring = considerations` and
/// `temperature`. Version 15 added modes (`modes = ...`, `mode` blocks and
/// `transition` lines, see [`crate::modes`]). Version 16 added the squad
/// lines (`token`, `needs_token`, `token_priority`, `role`, `role_bias`,
/// `only_role`, `role_switch_cost` and the target hysteresis settings; see
/// [`crate::coord`]). Version 17 added routines (`schedule` / `block`,
/// `need`, `issue`, `when order` and `ignore_orders` lines, see
/// [`crate::routine`]). Version 18 added the planner (`facts = ...`,
/// `plan_nodes`, `pre` / `eff` / `cost` / `cost_feature` action lines,
/// `want` and `plan auto` goal lines, see [`crate::plan`]). Version 19 added
/// the source map ([`SourceMap`]). Version 20 allows 5 to 16 `target_features`
/// (brains with 4 or fewer still serialize as format 19).
pub const BRAIN_FORMAT_VERSION: u32 = 20;

/// First brain format with the squad coordination section.
const COORD_FORMAT: u32 = 16;
/// First brain format with the routine section (schedule, needs, orders).
const ROUTINE_FORMAT: u32 = 17;
/// First brain format with the planner section.
const PLAN_FORMAT: u32 = 18;
/// First format with a source map ([`SourceMap`]).
const SOURCE_MAP_FORMAT: u32 = 19;
/// First brain format allowing 5 to [`MAX_TOTAL_TARGET_FEATURES`] (16)
/// `target_features`.
const EXTRA_TARGET_FORMAT: u32 = 20;
/// The format number EKIT-BRAINHASH v1 hashes ([`Brain::brain_hash`]):
/// fixed at 19 by `spec/brain-v1.md` section 18.1, whatever
/// [`BRAIN_FORMAT_VERSION`] becomes.
pub const BRAIN_HASH_FORMAT: u32 = 19;

/// Binary curve tag of a derived column without a curve (`times` only).
const NO_CURVE_TAG: u32 = u32::MAX;

/// Most playstyles one brain may author (`styles = ...`).
pub const MAX_STYLES: usize = 8;

/// Highest brain `min_abi` level this build reads. It continues the
/// pre-release C ABI numbering and is not `EKT_ABI_VERSION` (1 since 1.0):
/// it only says which brain-file features a brain needs.
pub const BRAIN_MAX_ABI_VERSION: u32 = 20;

/// Maximum number of linear layers in one [`Brain`] (`2 + 2 * MAX_BRAIN_LAYERS <= 16`
/// graph inputs so `features`, `mask`, and all `(W_l, b_l)` fit inside
/// `EKT_MAX_BINDINGS = 16`).
pub const MAX_BRAIN_LAYERS: usize = 6;

/// Maximum length in bytes of a feature or action name in a brain file.
pub const MAX_NAME_BYTES: usize = 256;

/// Maximum number of features or actions in one brain file.
pub const MAX_BRAIN_IO: usize = 4096;

/// Maximum candidate targets nominated per NPC row (`target_id` in `0..MAX_TARGETS`).
pub const MAX_TARGETS: usize = 32;

/// Maximum candidate waypoints nominated per NPC row (`waypoint_id` in `0..MAX_WAYPOINTS`).
pub const MAX_WAYPOINTS: usize = 8;

/// Id returned in `verb_id`, `target_id` or `waypoint_id` when nothing legal
/// was nominated for that slot. It is never one of the game's own ids, so a
/// caller that checks for it cannot act on an id it did not send.
pub const NO_ID: u32 = u32::MAX;

/// Maximum per-target features stored in the frozen 1.0 candidate structs
/// (`NpcCandidates::target_features` and `Candidate::features`).
pub const MAX_TARGET_FEATURES: usize = 4;

/// Maximum per-target features a brain may declare (`target_features = ...`),
/// including the extra target features (`5..=16`) passed via
/// [`crate::ExtraTargetFeatures`].
pub const MAX_TOTAL_TARGET_FEATURES: usize = 16;

/// Maximum extra per-target features passed via the side-array path
/// (`MAX_TOTAL_TARGET_FEATURES - MAX_TARGET_FEATURES`).
pub const MAX_SIDE_TARGET_FEATURES: usize = MAX_TOTAL_TARGET_FEATURES - MAX_TARGET_FEATURES;

/// Maximum verbs in one NPC's legal list.
pub const MAX_LEGAL_VERBS: usize = 64;

/// Largest `|weight|`, `|bias|` or `switch_cost` a text brain may use, so a
/// sum of terms cannot overflow `f32` for sensible feature values.
pub const MAX_UTILITY_WEIGHT: f32 = 1.0e6;

/// How a brain turns its lines into each verb's score (`scoring = ...`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scoring {
    /// `scoring = utility` (the default): `bias + sum(weight * feature)`
    /// plus the target term, into a softmax; `consider` lines gate the
    /// probabilities.
    #[default]
    Utility,
    /// `scoring = considerations` (bounded, "infinite axis"): each verb's
    /// score is its `weight` times the product of its considerations, each
    /// a curve output clamped to `0..=1` and compensated for how many the
    /// verb has (see [`consideration_factor`]). The best score wins; with
    /// `temperature > 0` the probabilities are a softmax of
    /// `score / temperature`.
    Considerations,
}

impl Scoring {
    /// The word after `scoring =`.
    pub fn as_str(self) -> &'static str {
        match self {
            Scoring::Utility => "utility",
            Scoring::Considerations => "considerations",
        }
    }
}

/// Largest `temperature` a brain may set.
pub const MAX_TEMPERATURE: f32 = 1.0e6;

/// One consideration's contribution under `scoring = considerations`: the
/// response `s` (a curve output; non-finite counts as 0, then clamped to
/// `0..=1`) with Dave Mark's compensation for a verb of `mod_factor = 1 -
/// 1/n` (`n` considerations): `s + (1 - s) * mod_factor * s`. Without it a
/// verb with many considerations would always lose to one with few, since
/// every factor below 1 shrinks the product. With `n = 1` (`mod_factor = 0`)
/// the factor is `s` itself; 0 stays 0 and 1 stays 1. Only `+ - *` and a
/// comparison: the same bits on every platform.
#[inline]
pub fn consideration_factor(s: f32, mod_factor: f32) -> f32 {
    let s = if s.is_finite() {
        s.clamp(0.0, 1.0)
    } else {
        0.0
    };
    s + (1.0 - s) * mod_factor * s
}

/// `1 - 1/n` for a verb with `n` considerations (`0` for `n <= 1`).
#[inline]
pub fn consideration_mod_factor(n: usize) -> f32 {
    if n <= 1 {
        0.0
    } else {
        1.0 - 1.0 / n as f32
    }
}

/// The form of a transition line, for error messages.
const TRANSITION_FORM: &str = "expected 'transition <from|*> -> <to> [when <feature> <op> <number> [and ...]] [after <n> pulses]' (op is <, <=, > or >=; a condition may also be 'interrupt' or 'not interrupt')";

/// Parse what follows `transition`: `<from|*> -> <to> [when <cond> [and
/// <cond>]...] [after <n> pulses]`. Operators may be written without
/// spaces (`noise>0.3`, `a->b`).
fn parse_transition(
    rest: &str,
    modes: &[String],
    feats: &[String],
) -> std::result::Result<Transition, String> {
    // Space out `->`, `<`, `<=`, `>`, `>=` so they are words of their own.
    let cs: Vec<char> = rest.chars().collect();
    let mut spaced = String::with_capacity(rest.len() + 16);
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if c == '-' && cs.get(i + 1) == Some(&'>') {
            spaced.push_str(" -> ");
            i += 2;
            continue;
        }
        if c == '<' || c == '>' {
            spaced.push(' ');
            spaced.push(c);
            if cs.get(i + 1) == Some(&'=') {
                spaced.push('=');
                i += 1;
            }
            spaced.push(' ');
            i += 1;
            continue;
        }
        spaced.push(c);
        i += 1;
    }
    let words: Vec<&str> = spaced.split_whitespace().collect();
    let mode_of = |n: &str| {
        modes
            .iter()
            .position(|m| m == n)
            .map(|i| i as u32)
            .ok_or_else(|| {
                let hint = did_you_mean(n, modes, " (list it in 'modes = ...')");
                format!("unknown mode '{n}'{hint}")
            })
    };
    let (Some(&from), Some(&"->"), Some(&to)) = (words.first(), words.get(1), words.get(2)) else {
        return Err(TRANSITION_FORM.to_owned());
    };
    let from = if from == "*" { NO_ID } else { mode_of(from)? };
    let to = mode_of(to)?;
    if from == to {
        return Err("a transition must lead to another mode".to_owned());
    }
    let mut rest = &words[3..];
    let mut when = Vec::new();
    if rest.first() == Some(&"when") {
        rest = &rest[1..];
        loop {
            let (cond, used) = match rest {
                ["interrupt", ..] => (Condition::Interrupt(true), 1),
                ["not", "interrupt", ..] => (Condition::Interrupt(false), 2),
                [f, op, v, ..] => {
                    let op = CmpOp::parse(op).ok_or_else(|| TRANSITION_FORM.to_owned())?;
                    let fi = feats.iter().position(|x| x == f).ok_or_else(|| {
                        let hint =
                            did_you_mean(f, feats, " (declare it in 'features = ...' first)");
                        format!("unknown feature '{f}' in a transition{hint}")
                    })?;
                    let value: f32 =
                        v.parse()
                            .ok()
                            .filter(|x: &f32| x.is_finite())
                            .ok_or_else(|| {
                                format!("a transition compares '{f}' with a number, got '{v}'")
                            })?;
                    (
                        Condition::Feature {
                            feature: fi as u32,
                            op,
                            value,
                        },
                        3,
                    )
                }
                _ => return Err(TRANSITION_FORM.to_owned()),
            };
            if when.len() >= MAX_CONDITIONS {
                return Err(format!(
                    "a transition joins at most {MAX_CONDITIONS} conditions"
                ));
            }
            when.push(cond);
            rest = &rest[used..];
            match rest.first() {
                Some(&"and") => rest = &rest[1..],
                _ => break,
            }
        }
    }
    let mut after = 0u32;
    match rest {
        [] => {}
        ["after", n, unit] if matches!(*unit, "pulse" | "pulses") => {
            after = n
                .parse()
                .ok()
                .filter(|&p| p <= MAX_TIMING_PULSES)
                .ok_or_else(|| {
                    format!("'after' needs a whole number of pulses, 0 to {MAX_TIMING_PULSES}")
                })?;
        }
        _ => return Err(TRANSITION_FORM.to_owned()),
    }
    if when.is_empty() && after == 0 {
        return Err("a transition needs a 'when' condition or 'after <n> pulses'".to_owned());
    }
    Ok(Transition {
        from,
        to,
        when,
        after,
    })
}

/// A transition line as [`parse_transition`] reads it.
fn transition_text(t: &Transition, modes: &[String], feats: &[String]) -> String {
    let from = if t.from == NO_ID {
        "*"
    } else {
        modes[t.from as usize].as_str()
    };
    let mut s = format!("transition {from} -> {}", modes[t.to as usize]);
    for (i, c) in t.when.iter().enumerate() {
        s.push_str(if i == 0 { " when " } else { " and " });
        match *c {
            Condition::Feature { feature, op, value } => s.push_str(&format!(
                "{} {} {value:?}",
                feats[feature as usize],
                op.as_str()
            )),
            Condition::Interrupt(true) => s.push_str("interrupt"),
            Condition::Interrupt(false) => s.push_str("not interrupt"),
        }
    }
    if t.after > 0 {
        s.push_str(&format!(" after {} pulses", t.after));
    }
    s
}

/// Feature and action names: letters, digits, `_`, `-`, `.`.
pub(crate) fn plain_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= MAX_NAME_BYTES
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

/// What a text brain says about itself that does not change a decision:
/// the declared feature ranges and where each line came from, for
/// [`crate::lint`]. Not part of a brain's identity: two brains that decide
/// alike compare equal whatever their annotations (and have the same
/// [`Brain::brain_hash`]). The binary form keeps only the [`SourceMap`]
/// (format 19); a brain loaded from bytes has no ranges, lines or labels.
#[derive(Clone, Debug, Default)]
pub struct Annotations {
    /// Per feature: `range <feature> <lo> <hi>`, if declared.
    pub ranges: Vec<Option<(f32, f32)>>,
    /// Per target feature: `target_range <name> <lo> <hi>`, if declared.
    pub target_ranges: Vec<Option<(f32, f32)>>,
    /// Source lines (0 = unknown), indexes into [`Annotations::label`].
    pub lines: SourceLines,
    /// Per composed line (index = line - 1): `line 12`, or for a line from
    /// an included file `line 3 (base.brain line 12)`.
    labels: Vec<String>,
    /// Where each rule is in its source file (kept in the binary form).
    pub source_map: SourceMap,
}

impl PartialEq for Annotations {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Annotations {
    /// `line N` for a line recorded in [`SourceLines`], `None` for 0 or a
    /// brain loaded from bytes.
    pub fn label(&self, line: usize) -> Option<&str> {
        line.checked_sub(1)
            .and_then(|i| self.labels.get(i))
            .map(String::as_str)
    }
}

/// Where a text brain's lines are (0 = unknown). Lines count in the brain
/// as composed (includes expanded); [`Annotations::label`] names them.
#[derive(Clone, Debug, Default)]
pub struct SourceLines {
    /// The `features = ...` line.
    pub features: usize,
    /// The `target_features = ...` line.
    pub target_features: usize,
    /// The `variety = ...` line.
    pub variety: usize,
    /// Each action's `action <name>` line.
    pub actions: Vec<usize>,
    /// The first line that made each derived input column (curve / times).
    pub curves: Vec<usize>,
    /// Each `consider` line, in [`Brain::considers`] order.
    pub considers: Vec<usize>,
    /// Each target-line curve, in [`Brain::target_curves`] order.
    pub target_curves: Vec<usize>,
    /// Each style's `style <name>` line (0 for the default style).
    pub styles: Vec<usize>,
    /// Each style override line: `(style, action, kind, index, line)` with
    /// kind 0 feature (index = input column), 1 bias / weight, 2 target.
    pub style_lines: Vec<(u32, u32, u8, u32, usize)>,
    /// Each `remember` line, in [`Brain::remembers`] order.
    pub remembers: Vec<usize>,
    /// Each goal's `goal <name>` line.
    pub goals: Vec<usize>,
    /// The `modes = ...` line.
    pub modes: usize,
    /// Each mode's `mode <name>` line (0 for a mode without a block).
    pub mode_blocks: Vec<usize>,
    /// Each `transition` line, in [`Modes::transitions`] order.
    pub transitions: Vec<usize>,
    /// The `facts = ...` line.
    pub facts: usize,
    /// Each action's `pre` line (0 = none), in action id order (empty
    /// without facts).
    pub pre: Vec<usize>,
    /// Each goal's `want` line (0 = none), in goal id order (empty without
    /// facts).
    pub wants: Vec<usize>,
    /// Each action `feature` line: `(action, input column, line)`.
    pub terms: Vec<(u32, u32, usize)>,
    /// Each action `target` line: `(action, target feature, line)`.
    pub targets: Vec<(u32, u32, usize)>,
    /// Each action `min_commit` line: `(action, line)`.
    pub min_commit: Vec<(u32, usize)>,
    /// Each action `cooldown` line: `(action, line)`.
    pub cooldown: Vec<(u32, usize)>,
}

/// Rule kind ([`rule_id`]): an `action <name>` line (`a` = action id).
pub const RULE_ACTION: u32 = 1;
/// Rule kind ([`rule_id`]): an action's `feature` line (`a` = action, `b` = input
/// column, a curve or `times` column included).
pub const RULE_TERM: u32 = 2;
/// Rule kind ([`rule_id`]): a `consider` line (`a` = its index in
/// [`Brain::considers`]).
pub const RULE_CONSIDER: u32 = 3;
/// Rule kind ([`rule_id`]): an action's `target` line (`a` = action, `b` = target
/// feature).
pub const RULE_TARGET: u32 = 4;
/// Rule kind ([`rule_id`]): the first line that made a derived input column (`a` =
/// the curve's index: column `feature_count + a`).
pub const RULE_CURVE: u32 = 5;
/// Rule kind ([`rule_id`]): an action's `min_commit` line (`a` = action).
pub const RULE_MIN_COMMIT: u32 = 6;
/// Rule kind ([`rule_id`]): an action's `cooldown` line (`a` = action).
pub const RULE_COOLDOWN: u32 = 7;
/// Rule kind ([`rule_id`]): a line of a `style` block (`a` = the style id,
/// 1 to 7; `b` = `action << 13 | slot`, see [`style_rule_id`]). Its id is
/// packed as `8 << 28 | a << 25 | b`.
pub const RULE_STYLE: u32 = 8;
/// [`style_rule_id`] slot of a style's `<action> bias` (or, under
/// `scoring = considerations`, `<action> weight`) line.
pub const STYLE_SLOT_BIAS: u32 = 0x1fff;
/// [`style_rule_id`] slot of a style's `<action> target <k>` line for
/// `k < 4`: `STYLE_SLOT_TARGET + k`.
pub const STYLE_SLOT_TARGET: u32 = 0x1ff0;
/// [`style_rule_id`] slot of a style's `<action> target <k>` line for
/// `k >= 4` (`4..=15`): `STYLE_SLOT_TARGET_EXT + (k - 4)`. Kept separate from
/// [`STYLE_SLOT_TARGET`] (`0x1ff0`) so `k = 15` does not collide with
/// [`STYLE_SLOT_BIAS`] (`0x1fff`) while preserving Format 19 rule ids for `k < 4`.
/// Input columns (`<action> feature`) sit at `0..MAX_BRAIN_IO` (`< 0x1000 < 0x1f00`).
pub const STYLE_SLOT_TARGET_EXT: u32 = 0x1f00;
/// Largest `a` or `b` a rule id holds.
const RULE_FIELD_MAX: u32 = (1 << 14) - 1;
/// Largest `b` of a [`RULE_STYLE`] id.
const STYLE_FIELD_MAX: u32 = (1 << 25) - 1;

/// The id of rule `(kind, a, b)` (never 0): `kind << 28 | a << 14 | b`
/// with `a`, `b` < 16384, or for [`RULE_STYLE`] `8 << 28 | a << 25 | b`
/// with `a` in 1..=7 and `b` < 2^25. `None` for an unknown kind or a field
/// out of range.
///
/// An id is **positional**: it names a rule by the action, column, curve
/// or `consider` index it has in one brain, so editing comments, blank
/// lines or unrelated blocks leaves it alone, but inserting an action,
/// feature, curve or `consider` line can give the same id to another rule.
/// An id is only meaningful together with the [`Brain::brain_hash`] of the
/// brain that produced it; resolving it against another brain is
/// unsupported (use [`Brain::rule_for_hash`] to check).
pub fn rule_id(kind: u32, a: u32, b: u32) -> Option<u32> {
    if kind == RULE_STYLE {
        return ((1..MAX_STYLES as u32).contains(&a) && b <= STYLE_FIELD_MAX)
            .then_some(kind << 28 | a << 25 | b);
    }
    ((RULE_ACTION..=RULE_COOLDOWN).contains(&kind) && a <= RULE_FIELD_MAX && b <= RULE_FIELD_MAX)
        .then_some(kind << 28 | a << 14 | b)
}

/// `(kind, a, b)` of a rule id ([`rule_id`]'s inverse).
pub fn rule_parts(id: u32) -> (u32, u32, u32) {
    if id >> 28 == RULE_STYLE {
        return (RULE_STYLE, (id >> 25) & 7, id & STYLE_FIELD_MAX);
    }
    (id >> 28, (id >> 14) & RULE_FIELD_MAX, id & RULE_FIELD_MAX)
}

/// The [`RULE_STYLE`] id of style `style`'s line for `action` at `slot`
/// (an input column, [`STYLE_SLOT_BIAS`] or [`STYLE_SLOT_TARGET`]` + k`).
/// `None` for style 0 (the default style has no style block), an action
/// of 4096 or more, or a slot of 8192 or more.
pub fn style_rule_id(style: u32, action: u32, slot: u32) -> Option<u32> {
    (action < 1 << 12 && slot < 1 << 13)
        .then(|| rule_id(RULE_STYLE, style, action << 13 | slot))
        .flatten()
}

/// Where one rule of a brain is in its source.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rule {
    /// [`rule_id`] of the rule.
    pub id: u32,
    /// Index into [`SourceMap::files`] (0 = the brain file itself).
    pub file: u32,
    /// Line in that file, from 1.
    pub line: u32,
    /// Column of the line's first character that is not a space, from 1.
    pub column: u32,
}

/// Most rules a source map holds.
pub const MAX_SOURCE_RULES: usize = 1 << 20;
/// Most files a source map names.
pub const MAX_SOURCE_FILES: usize = 1 << 12;

/// Where a brain's actions, terms, vetoes and curves are in its text: the
/// files it was composed from (index 0 the brain itself, then each
/// `include`d file as written) and one [`Rule`] per rule, sorted by id.
/// Built when a text brain loads; kept in the binary form (format 19) so a
/// replay's brain still points at its lines. Not part of the brain hash.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SourceMap {
    /// File names: the brain file's own name (empty for a brain parsed from
    /// a string), then the included files' names as the `include` lines
    /// wrote them.
    pub files: Vec<String>,
    /// Sorted by [`Rule::id`], each id once.
    pub rules: Vec<Rule>,
}

impl SourceMap {
    /// The rule with id `id`. Allocates nothing.
    pub fn rule(&self, id: u32) -> Option<&Rule> {
        self.rules
            .binary_search_by_key(&id, |r| r.id)
            .ok()
            .map(|i| &self.rules[i])
    }

    /// `(rule id, line, column)` of `(kind, a, b)`, all 0 when unknown.
    pub fn span(&self, kind: u32, a: u32, b: u32) -> (u32, u32, u32) {
        rule_id(kind, a, b)
            .and_then(|id| self.rule(id))
            .map_or((0, 0, 0), |r| (r.id, r.line, r.column))
    }

    /// `(rule id, line, column)` of style `style`'s line for `action` at
    /// `slot` ([`style_rule_id`]), all 0 when that style has no such line
    /// (the value is then the default style's).
    pub fn style_span(&self, style: u32, action: u32, slot: u32) -> (u32, u32, u32) {
        style_rule_id(style, action, slot)
            .and_then(|id| self.rule(id))
            .map_or((0, 0, 0), |r| (r.id, r.line, r.column))
    }
}

/// One parsed `action` block: name, bias, and `(feature index, weight)` terms.
type ActionBlock = (String, f32, Vec<(usize, f32)>);

/// A `consider <feature> curve <kind> ...` line of an action: the curve of
/// the feature, clamped to `[0, 1]`, multiplies the action's probability.
#[derive(Clone, Debug, PartialEq)]
pub struct Consider {
    /// Action id the factor applies to.
    pub action: u32,
    /// Feature id it reads (one of the game's features, not a curve column).
    pub feature: u32,
    /// The response; its value is clamped to `[0, 1]`.
    pub kind: CurveKind,
}

/// Most `consider` lines one brain may declare.
pub const MAX_CONSIDERS: usize = 256;

/// A `target <name> <weight> curve <kind> ...` line of an action: the
/// target feature is reshaped by the curve before it is weighed.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetCurve {
    /// Action id the line belongs to.
    pub action: u32,
    /// Target feature id (index into [`Brain::target_feature_names`]).
    pub target_feature: u32,
    /// The response.
    pub kind: CurveKind,
}

/// A `remember <event> <weight> [fade]` line of an action: while the event
/// is among the resident's last [`crate::life::MEMORY_LEN`] events, the
/// weight is added to the action's score (scaled down with the event's age
/// with `fade`). Read on the life path only (`think_batch_life`).
#[derive(Clone, Debug, PartialEq)]
pub struct Remember {
    /// Action id the line belongs to.
    pub action: u32,
    /// Event id (index into [`Brain::event_names`]).
    pub event: u32,
    /// Added to the action's score while the event is remembered.
    pub weight: f32,
    /// Scale the weight by recency: `1` for the newest event, `1/8` for the
    /// oldest of 8.
    pub fade: bool,
}

/// Most verbs `variety = N` may pick among.
pub const MAX_VARIETY: u32 = 8;

/// Most event names a brain may declare (`events = ...`).
pub const MAX_EVENTS: usize = 64;
/// Most `remember` lines one brain may declare.
pub const MAX_REMEMBERS: usize = 256;

/// Longest `min_commit` / `cooldown` a brain may declare, in pulses.
pub const MAX_TIMING_PULSES: u32 = 1_000_000;

/// A `goal` block while it is being parsed.
struct GoalBlock {
    name: String,
    line: usize,
    bias: f32,
    weights: Vec<(usize, f32)>,
    advance: Vec<(usize, f32)>,
    targets: Vec<(usize, f32)>,
    plan: [u32; PLAN_LEN],
    plan_set: bool,
    complete_at: Option<f32>,
    deadline: u32,
    /// `plan auto`.
    auto: bool,
    /// `want` facts (true, false) and its line.
    want: Option<(u64, u64, usize)>,
}

impl Default for GoalBlock {
    fn default() -> Self {
        Self {
            name: String::new(),
            line: 0,
            bias: 0.0,
            weights: Vec::new(),
            advance: Vec::new(),
            targets: Vec::new(),
            plan: [NO_ID; PLAN_LEN],
            plan_set: false,
            complete_at: None,
            deadline: 0,
            auto: false,
            want: None,
        }
    }
}

/// Maximum number of goals in one brain.
pub const MAX_GOALS: usize = 64;
/// Plan storage of every goal and resident: the most steps a plan can have.
/// A brain sets its own length with `plan_len = n` (`1..=PLAN_LEN`, default
/// [`DEFAULT_PLAN_LEN`]): a soldier plans 4 moves, a diplomat 8.
pub const PLAN_LEN: usize = 8;
/// `plan_len` of a brain that does not set it.
pub const DEFAULT_PLAN_LEN: usize = 4;

/// One long-term goal of a role, from a `goal <name>` block.
///
/// How attractive the goal is: `bias + sum(feature * weight)` over the
/// brain's features. While it is active, every action gets
/// `goal_weight * advance[action]` added to its score, so a verb that serves
/// the goal wins a close call. Progress grows by `advance[chosen verb]` each
/// pulse; at `complete_at` the goal is done and a new one is picked. A goal
/// not done after `deadline` pulses (0 = never) is dropped and re-picked.
#[derive(Clone, Debug, PartialEq)]
pub struct GoalDef {
    /// Goal name, looked up with [`Brain::goal_id`].
    pub name: String,
    /// Attractiveness bias.
    pub bias: f32,
    /// Attractiveness weight per input column (`len == input_count`).
    pub weights: Vec<f32>,
    /// How much each action advances this goal (`len == action_count`).
    pub advance: Vec<f32>,
    /// Weight per target feature (`len == target_features`) for the target the
    /// goal is aimed at: the nominated target with the highest `game score +
    /// sum(target feature * weight)` when the goal is picked. All zero: the
    /// best game score alone.
    pub target_weights: Vec<f32>,
    /// Up to [`PLAN_LEN`] action ids in order, padded with [`NO_ID`].
    pub plan: [u32; PLAN_LEN],
    /// Progress at which the goal is complete (`> 0`).
    pub complete_at: f32,
    /// Pulses before the goal is dropped (`0` = no deadline).
    pub deadline: u32,
}

/// One plug-and-play NPC role brain loaded from or saved to a text or binary brain file.
#[derive(Clone, Debug, PartialEq)]
pub struct Brain {
    brain_version: u32,
    schema_version: u32,
    min_abi: u32,
    feature_names: Vec<String>,
    /// Response curves; each is one extra input column after the features
    /// (`input_count() == feature_count() + curves.len()`).
    curves: Vec<Curve>,
    action_names: Vec<String>,
    /// Output width of each layer `0..L`: `hidden_dims` followed by `action_count`.
    layer_out_dims: Vec<u32>,
    /// Contiguous `f32` storage: `[W_0, b_0, W_1, b_1, ..., W_{L-1}, b_{L-1}]`.
    weights: Vec<f32>,
    /// Byte/element slice `(w_off, w_len, b_off, b_len)` of each layer inside `weights`.
    layer_slices: Vec<(usize, usize, usize, usize)>,
    style_count: u32,
    waypoint_slots: u32,
    confidence_threshold: f32,
    safe_action_id: u32,
    survive_action_id: u32,
    /// Utility subtracted from every action except the NPC's current one.
    switch_cost: f32,
    /// Per action: its own `switch_cost` (paid to switch *to* it), replacing
    /// the global one for that action; `None` = the global one.
    verb_switch_cost: Vec<Option<f32>>,
    /// Per action: added to its score while it is the NPC's current verb.
    keep_bonus: Vec<f32>,
    /// `consider` lines: per action, factors in `[0, 1]` that multiply its
    /// probability; a factor of 0 vetoes the action for that row.
    considers: Vec<Consider>,
    /// Per action: pulses the NPC keeps doing it before another verb may
    /// win (`0` = no rule). Read against `NpcCandidates::verb_age_pulses`.
    min_commit: Vec<u32>,
    /// Per action: pulses after the NPC left it before it may win again
    /// (`0` = no rule). Read against `prev_verb_id` and `verb_age_pulses`.
    cooldown: Vec<u32>,
    /// Curves on action `target` lines, at most one per (action, target feature).
    target_curves: Vec<TargetCurve>,
    /// Names of the events the game pushes (`events = ...`); id = index.
    event_names: Vec<String>,
    /// `remember` lines, in file order.
    remembers: Vec<Remember>,
    /// `variety = N`: with a non-zero `NpcCandidates::variety_seed`, pick
    /// among the N most likely legal verbs, weighted by probability (1 = the
    /// best, always).
    variety: u32,
    /// Names of the per-target features (`0..=MAX_TARGET_FEATURES`).
    target_feature_names: Vec<String>,
    /// `[action_count * target_feature_count]` weights: how much each target
    /// feature adds to an action aimed at that target.
    target_weights: Vec<f32>,
    /// Long-term goals (`goal` blocks); empty for a brain without goals.
    goals: Vec<GoalDef>,
    /// Goal forced while the game raises an interrupt ([`NO_ID`] = none).
    interrupt_goal: u32,
    /// Scale of the active goal's `advance` term in each action's score.
    goal_weight: f32,
    /// Extra score for the verb that is the active plan's next step.
    plan_bonus: f32,
    /// Steps a plan may have (`1..=PLAN_LEN`, the file's `plan_len`).
    plan_len: u32,
    /// Playstyle names (`style_count` of them; style 0 is the default and
    /// owns `weights` / `target_weights`).
    style_names: Vec<String>,
    /// Style used while a row's interrupt flag is up ([`NO_ID`] = keep the
    /// row's own style).
    interrupt_style: u32,
    /// Full weight slices of styles `1..style_count`, each `weights.len()`
    /// long, in the layout of `weights`.
    style_weights: Vec<f32>,
    /// Target weights of styles `1..style_count`, each `target_weights.len()`.
    style_target_weights: Vec<f32>,
    /// `scoring = ...`. Under [`Scoring::Considerations`] layer 0's weights
    /// are all 0 and its bias holds each action's `weight` (priority).
    scoring: Scoring,
    /// `temperature = ...` (considerations only): `0` picks the best score;
    /// above 0 the probabilities are a softmax of `score / temperature`.
    temperature: f32,
    /// Squad lines: tokens, roles, target hysteresis (read by `think_squad`).
    coord: Coordination,
    /// Modes and transitions (`modes = ...`); empty for a brain without.
    modes: Modes,
    /// Planner facts, preconditions, effects, costs and wants (`facts =
    /// ...`); empty for a brain without (see [`crate::plan`]).
    planner: PlanDef,
    /// Declared ranges and source lines (text brains only; see
    /// [`Annotations`]).
    annotations: Annotations,
    /// Schedule, needs and orders (brain format 17, see [`crate::routine`]);
    /// empty for a brain without them.
    routine: crate::routine::Routine,
}

impl Brain {
    /// Construct and validate a [`Brain`] from its metadata, hidden-layer output widths,
    /// and contiguous `[W_0, b_0, ..., W_{L-1}, b_{L-1}]` weights.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        brain_version: u32,
        schema_version: u32,
        min_abi: u32,
        feature_names: Vec<String>,
        action_names: Vec<String>,
        hidden_dims: &[u32],
        weights: Vec<f32>,
        style_count: u32,
        confidence_threshold: f32,
        safe_action_id: u32,
    ) -> Result<Self> {
        Self::new_with_curves(
            brain_version,
            schema_version,
            min_abi,
            feature_names,
            Vec::new(),
            action_names,
            hidden_dims,
            weights,
            style_count,
            confidence_threshold,
            safe_action_id,
        )
    }

    /// [`Brain::new`] with response curves: layer 0 then has
    /// `feature_names.len() + curves.len()` inputs, the curved columns after
    /// the features in the order given. Each curve names a feature id and a
    /// valid [`CurveKind`]; the same `(feature, curve)` pair may not repeat.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_curves(
        brain_version: u32,
        schema_version: u32,
        min_abi: u32,
        feature_names: Vec<String>,
        curves: Vec<Curve>,
        action_names: Vec<String>,
        hidden_dims: &[u32],
        weights: Vec<f32>,
        style_count: u32,
        confidence_threshold: f32,
        safe_action_id: u32,
    ) -> Result<Self> {
        if brain_version == 0 {
            return Err(CoreError::InvalidBrain("brain_version must be >= 1"));
        }
        if schema_version == 0 {
            return Err(CoreError::InvalidBrain("schema_version must be >= 1"));
        }
        if min_abi == 0 || min_abi > BRAIN_MAX_ABI_VERSION {
            return Err(CoreError::InvalidBrain(
                "min_abi is 0 or exceeds engine ABI version",
            ));
        }
        if feature_names.is_empty() || feature_names.len() > MAX_BRAIN_IO {
            return Err(CoreError::InvalidBrain(
                "feature_names must contain 1..=MAX_BRAIN_IO entries",
            ));
        }
        if action_names.is_empty() || action_names.len() > MAX_BRAIN_IO {
            return Err(CoreError::InvalidBrain(
                "action_names must contain 1..=MAX_BRAIN_IO entries",
            ));
        }
        validate_names(
            &feature_names,
            "feature_names contains empty or duplicate entry",
        )?;
        validate_names(
            &action_names,
            "action_names contains empty or duplicate entry",
        )?;
        if curves.len() > MAX_CURVES || feature_names.len() + curves.len() > MAX_BRAIN_IO {
            return Err(CoreError::InvalidBrain("too many curves"));
        }
        for (i, c) in curves.iter().enumerate() {
            if c.feature as usize >= feature_names.len()
                || c.times.is_some_and(|t| t as usize >= feature_names.len())
            {
                return Err(CoreError::InvalidBrain(
                    "curve names a feature the brain lacks",
                ));
            }
            match &c.kind {
                Some(k) => k.validate()?,
                None if c.times.is_none() => {
                    return Err(CoreError::InvalidBrain(
                        "a derived column needs a curve or a 'times' feature",
                    ))
                }
                None => {}
            }
            if curves[..i].contains(c) {
                return Err(CoreError::InvalidBrain("the same curve is declared twice"));
            }
        }

        let num_layers = hidden_dims
            .len()
            .checked_add(1)
            .ok_or(CoreError::InvalidBrain("too many hidden layers"))?;
        if num_layers > MAX_BRAIN_LAYERS {
            return Err(CoreError::InvalidBrain(
                "num_layers exceeds MAX_BRAIN_LAYERS",
            ));
        }

        let mut layer_out_dims = Vec::with_capacity(num_layers);
        for &h in hidden_dims {
            if h == 0 || h as usize > MAX_BRAIN_IO {
                return Err(CoreError::InvalidBrain(
                    "hidden layer width must be in 1..=MAX_BRAIN_IO",
                ));
            }
            layer_out_dims.push(h);
        }
        let action_count = action_names.len() as u32;
        layer_out_dims.push(action_count);

        if style_count != 1 {
            return Err(CoreError::InvalidBrain(
                "Brain::new builds one style; add more with Brain::with_styles",
            ));
        }
        if !confidence_threshold.is_finite() || !(0.0..=1.0).contains(&confidence_threshold) {
            return Err(CoreError::InvalidBrain(
                "confidence_threshold must be finite and in 0.0..=1.0",
            ));
        }
        if safe_action_id >= action_count {
            return Err(CoreError::InvalidBrain(
                "safe_action_id must be < action_count",
            ));
        }

        let mut layer_slices = Vec::with_capacity(num_layers);
        let mut cursor = 0usize;
        let mut in_dim = feature_names.len() + curves.len();
        for &out_u32 in &layer_out_dims {
            let out_dim = out_u32 as usize;
            let w_len = in_dim
                .checked_mul(out_dim)
                .ok_or(CoreError::InvalidBrain("layer weight count overflow"))?;
            let w_off = cursor;
            let b_off = w_off
                .checked_add(w_len)
                .ok_or(CoreError::InvalidBrain("layer offset overflow"))?;
            cursor = b_off
                .checked_add(out_dim)
                .ok_or(CoreError::InvalidBrain("layer offset overflow"))?;
            layer_slices.push((w_off, w_len, b_off, out_dim));
            in_dim = out_dim;
        }
        if weights.len() != cursor {
            return Err(CoreError::InvalidBrain(
                "weights length does not match layer shapes",
            ));
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(CoreError::InvalidBrain(
                "weights contain NaN or infinite values",
            ));
        }

        Ok(Self {
            brain_version,
            schema_version,
            min_abi,
            feature_names,
            curves,
            action_names,
            layer_out_dims,
            weights,
            layer_slices,
            style_count,
            waypoint_slots: MAX_WAYPOINTS as u32,
            confidence_threshold,
            safe_action_id,
            survive_action_id: safe_action_id,
            switch_cost: 0.0,
            target_feature_names: Vec::new(),
            target_weights: Vec::new(),
            goals: Vec::new(),
            interrupt_goal: NO_ID,
            goal_weight: 1.0,
            plan_bonus: 0.0,
            plan_len: DEFAULT_PLAN_LEN as u32,
            style_names: vec!["default".to_owned()],
            interrupt_style: NO_ID,
            style_weights: Vec::new(),
            style_target_weights: Vec::new(),
            verb_switch_cost: vec![None; action_count as usize],
            keep_bonus: vec![0.0; action_count as usize],
            considers: Vec::new(),
            min_commit: vec![0; action_count as usize],
            cooldown: vec![0; action_count as usize],
            target_curves: Vec::new(),
            event_names: Vec::new(),
            remembers: Vec::new(),
            variety: 1,
            scoring: Scoring::Utility,
            temperature: 0.0,
            coord: Coordination::empty(action_count as usize),
            modes: Modes::default(),
            planner: PlanDef::default(),
            annotations: Annotations::default(),
            routine: crate::routine::Routine::default(),
        })
    }

    /// Give the brain `names.len()` playstyles. Style 0
    /// keeps the brain's own weights and target weights; `style_weights` holds
    /// one full slice per further style, each `weights().len()` long in the
    /// same layout, and `style_target_weights` one `target_weights().len()`
    /// slice each. `interrupt_style` ([`NO_ID`] = none) is the style a row uses
    /// while its interrupt flag is up. Names must be plain and distinct, at
    /// most [`MAX_STYLES`].
    pub fn with_styles(
        mut self,
        names: Vec<String>,
        interrupt_style: u32,
        style_weights: Vec<f32>,
        style_target_weights: Vec<f32>,
    ) -> Result<Self> {
        if names.is_empty() || names.len() > MAX_STYLES {
            return Err(CoreError::InvalidBrain("1 to 8 styles"));
        }
        for (i, n) in names.iter().enumerate() {
            if !plain_name(n) || names[..i].contains(n) {
                return Err(CoreError::InvalidBrain("invalid or repeated style name"));
            }
        }
        let extra = names.len() - 1;
        if style_weights.len() != extra * self.weights.len()
            || style_target_weights.len() != extra * self.target_weights.len()
        {
            return Err(CoreError::InvalidBrain(
                "style weight slices do not match the brain's shape",
            ));
        }
        if style_weights.iter().any(|w| !w.is_finite())
            || style_target_weights
                .iter()
                .any(|w| !w.is_finite() || w.abs() > MAX_UTILITY_WEIGHT)
        {
            return Err(CoreError::InvalidBrain("style weights out of range"));
        }
        if interrupt_style != NO_ID && interrupt_style as usize >= names.len() {
            return Err(CoreError::InvalidBrain("interrupt_style is not a style"));
        }
        self.style_count = names.len() as u32;
        self.style_names = names;
        self.interrupt_style = interrupt_style;
        self.style_weights = style_weights;
        self.style_target_weights = style_target_weights;
        Ok(self)
    }

    /// The same brain with new weights (the offline
    /// training job): `weights` replaces the default style's
    /// `[W_0, b_0, ...]` and `style_weights` the further styles' slices, both
    /// in the brain's own layout and lengths. Every value must be finite and
    /// within `MAX_UTILITY_WEIGHT`. Nothing else changes, so the result is
    /// hot-swap compatible with the original.
    pub fn with_new_weights(mut self, weights: Vec<f32>, style_weights: Vec<f32>) -> Result<Self> {
        if weights.len() != self.weights.len() || style_weights.len() != self.style_weights.len() {
            return Err(CoreError::InvalidBrain(
                "new weights do not match the brain's shape",
            ));
        }
        let ok = |w: &f32| w.is_finite() && w.abs() <= MAX_UTILITY_WEIGHT;
        if !weights.iter().all(ok) || !style_weights.iter().all(ok) {
            return Err(CoreError::InvalidBrain("new weights out of range"));
        }
        if self.scoring == Scoring::Considerations {
            return Err(CoreError::InvalidBrain(
                "a 'scoring = considerations' brain has no feature weights to train",
            ));
        }
        self.weights = weights;
        self.style_weights = style_weights;
        Ok(self)
    }

    /// Playstyle names, by style id (style 0 is the default).
    pub fn style_names(&self) -> &[String] {
        &self.style_names
    }

    /// Style id of `name`, if the brain has that style.
    pub fn style_id(&self, name: &str) -> Option<u32> {
        self.style_names
            .iter()
            .position(|n| n == name)
            .map(|i| i as u32)
    }

    /// Style a row uses while its interrupt flag is up ([`NO_ID`] = its own).
    pub fn interrupt_style(&self) -> u32 {
        self.interrupt_style
    }

    /// The whole `[W_0, b_0, ..., W_{L-1}, b_{L-1}]` slice of `style` (`None`
    /// for a style the brain lacks). Style 0 is [`Self::weights`].
    pub fn style_weights(&self, style: u32) -> Option<&[f32]> {
        if style == 0 {
            return Some(&self.weights);
        }
        let n = self.weights.len();
        let i = (style as usize).checked_sub(1)?;
        self.style_weights.get(i * n..(i + 1) * n)
    }

    /// Layer `l`'s weights for `style` (`None` for an unknown style or layer).
    pub fn layer_weights_styled(&self, style: u32, l: usize) -> Option<&[f32]> {
        let (w_off, w_len, _, _) = *self.layer_slices.get(l)?;
        self.style_weights(style)?.get(w_off..w_off + w_len)
    }

    /// Layer `l`'s bias for `style` (`None` for an unknown style or layer).
    pub fn layer_bias_styled(&self, style: u32, l: usize) -> Option<&[f32]> {
        let (_, _, b_off, b_len) = *self.layer_slices.get(l)?;
        self.style_weights(style)?.get(b_off..b_off + b_len)
    }

    /// The `[action_count * target_feature_count]` target weights of `style`.
    pub fn target_weights_styled(&self, style: u32) -> Option<&[f32]> {
        if style == 0 {
            return Some(&self.target_weights);
        }
        let n = self.target_weights.len();
        let i = (style as usize).checked_sub(1)?;
        self.style_target_weights.get(i * n..(i + 1) * n)
    }

    /// Configure `survive_action_id` (forced on interrupt) and `waypoint_slots` (`1..=8`).
    pub fn with_survive_and_waypoints(
        mut self,
        survive_action_id: u32,
        waypoint_slots: u32,
    ) -> Result<Self> {
        if survive_action_id >= self.action_count() {
            return Err(CoreError::InvalidBrain(
                "survive_action_id must be < action_count",
            ));
        }
        if waypoint_slots == 0 || waypoint_slots as usize > MAX_WAYPOINTS {
            return Err(CoreError::InvalidBrain("waypoint_slots must be in 1..=8"));
        }
        self.survive_action_id = survive_action_id;
        self.waypoint_slots = waypoint_slots;
        Ok(self)
    }

    /// Set the switch cost (finite, `>= 0`): utility subtracted from every
    /// action other than the one the NPC is already doing, so a small score
    /// lead does not flip the decision every pulse.
    pub fn with_switch_cost(mut self, switch_cost: f32) -> Result<Self> {
        if !switch_cost.is_finite() || switch_cost < 0.0 {
            return Err(CoreError::InvalidBrain(
                "switch_cost must be finite and >= 0",
            ));
        }
        self.switch_cost = switch_cost;
        Ok(self)
    }

    /// Utility subtracted from every action except the NPC's current one.
    pub fn switch_cost(&self) -> f32 {
        self.switch_cost
    }

    /// What switching *to* `action` costs: its own `switch_cost` line, or
    /// the global [`Brain::switch_cost`].
    pub fn verb_switch_cost(&self, action: usize) -> f32 {
        self.verb_switch_cost
            .get(action)
            .copied()
            .flatten()
            .unwrap_or(self.switch_cost)
    }

    /// `action`'s own `switch_cost` line, if it has one.
    pub fn verb_switch_cost_override(&self, action: usize) -> Option<f32> {
        self.verb_switch_cost.get(action).copied().flatten()
    }

    /// Added to `action`'s score while it is the NPC's current verb.
    pub fn keep_bonus(&self, action: usize) -> f32 {
        self.keep_bonus.get(action).copied().unwrap_or(0.0)
    }

    /// `true` if any action has its own `switch_cost` or a `keep_bonus`.
    pub fn has_verb_switching(&self) -> bool {
        self.verb_switch_cost.iter().any(Option::is_some)
            || self.keep_bonus.iter().any(|&k| k != 0.0)
    }

    /// The `consider` lines, in file order.
    pub fn considers(&self) -> &[Consider] {
        &self.considers
    }

    /// The brain with per-action switching and `consider` lines (used by the
    /// text parser and the binary reader; checked here).
    pub fn with_verb_rules(
        mut self,
        verb_switch_cost: Vec<Option<f32>>,
        keep_bonus: Vec<f32>,
        considers: Vec<Consider>,
    ) -> Result<Self> {
        let a = self.action_count() as usize;
        let ok = |v: f32| v.is_finite() && v.abs() <= MAX_UTILITY_WEIGHT;
        if verb_switch_cost.len() != a || keep_bonus.len() != a {
            return Err(CoreError::InvalidBrain(
                "per-action rules do not match the actions",
            ));
        }
        if verb_switch_cost
            .iter()
            .flatten()
            .any(|&v| !ok(v) || v < 0.0)
            || keep_bonus.iter().any(|&v| !ok(v) || v < 0.0)
        {
            return Err(CoreError::InvalidBrain(
                "switch_cost and keep_bonus must be finite and >= 0",
            ));
        }
        if considers.len() > MAX_CONSIDERS {
            return Err(CoreError::InvalidBrain("too many consider lines"));
        }
        for c in &considers {
            if c.action as usize >= a || c.feature >= self.feature_count() {
                return Err(CoreError::InvalidBrain(
                    "consider names an action or feature the brain lacks",
                ));
            }
            c.kind.validate()?;
        }
        self.verb_switch_cost = verb_switch_cost;
        self.keep_bonus = keep_bonus;
        self.considers = considers;
        Ok(self)
    }

    /// Pulses `action` must run before another verb may win (`0` = none).
    pub fn min_commit(&self, action: usize) -> u32 {
        self.min_commit.get(action).copied().unwrap_or(0)
    }

    /// Pulses after leaving `action` before it may win again (`0` = none).
    pub fn cooldown(&self, action: usize) -> u32 {
        self.cooldown.get(action).copied().unwrap_or(0)
    }

    /// `true` if any action has a `min_commit` or `cooldown` line.
    pub fn has_verb_timing(&self) -> bool {
        self.min_commit.iter().any(|&p| p != 0) || self.cooldown.iter().any(|&p| p != 0)
    }

    /// The squad lines (tokens, roles, target hysteresis); see
    /// [`crate::coord`]. Read only by [`crate::CpuThinker::think_squad`].
    pub fn coordination(&self) -> &Coordination {
        &self.coord
    }

    /// Id of token pool `name` (its `token` line), if declared.
    pub fn token_id(&self, name: &str) -> Option<u32> {
        self.coord
            .tokens
            .iter()
            .position(|t| t.name == name)
            .map(|i| i as u32)
    }

    /// Id of role `name` (its `role` line), if declared.
    pub fn role_id(&self, name: &str) -> Option<u32> {
        self.coord
            .roles
            .iter()
            .position(|r| r.name == name)
            .map(|i| i as u32)
    }

    /// The brain with squad lines `c` (used by the text parser and the
    /// binary reader; checked here).
    pub fn with_coordination(mut self, c: Coordination) -> Result<Self> {
        c.validate(self.feature_count(), self.action_count() as usize)?;
        self.coord = c;
        Ok(self)
    }

    /// The curves on action `target` lines, in file order.
    pub fn target_curves(&self) -> &[TargetCurve] {
        &self.target_curves
    }

    /// The curve on `action`'s `target` line for target feature `k`, if any.
    pub fn target_curve(&self, action: u32, k: u32) -> Option<&CurveKind> {
        self.target_curves
            .iter()
            .find(|c| c.action == action && c.target_feature == k)
            .map(|c| &c.kind)
    }

    /// The brain with per-action `min_commit` / `cooldown` and target-line
    /// curves (used by the text parser and the binary reader; checked here).
    pub fn with_verb_timing(
        mut self,
        min_commit: Vec<u32>,
        cooldown: Vec<u32>,
        target_curves: Vec<TargetCurve>,
    ) -> Result<Self> {
        let a = self.action_count() as usize;
        if min_commit.len() != a || cooldown.len() != a {
            return Err(CoreError::InvalidBrain(
                "per-action timing does not match the actions",
            ));
        }
        if min_commit
            .iter()
            .chain(&cooldown)
            .any(|&p| p > MAX_TIMING_PULSES)
        {
            return Err(CoreError::InvalidBrain(
                "min_commit and cooldown must be at most 1000000 pulses",
            ));
        }
        let tf = self.target_feature_names.len();
        for (i, c) in target_curves.iter().enumerate() {
            if c.action as usize >= a || c.target_feature as usize >= tf {
                return Err(CoreError::InvalidBrain(
                    "a target curve names an action or target feature the brain lacks",
                ));
            }
            if target_curves[..i]
                .iter()
                .any(|d| d.action == c.action && d.target_feature == c.target_feature)
            {
                return Err(CoreError::InvalidBrain("two curves on one target line"));
            }
            c.kind.validate()?;
        }
        self.min_commit = min_commit;
        self.cooldown = cooldown;
        self.target_curves = target_curves;
        Ok(self)
    }

    /// Names of the events the game pushes with `ekt_life_push_event`, in
    /// id order (`events = ...`; empty if the brain declares none).
    pub fn event_names(&self) -> &[String] {
        &self.event_names
    }

    /// Look up an event id by name.
    pub fn event_id(&self, name: &str) -> Option<u32> {
        self.event_names
            .iter()
            .position(|n| n == name)
            .map(|i| i as u32)
    }

    /// The `remember` lines, in file order.
    pub fn remembers(&self) -> &[Remember] {
        &self.remembers
    }

    /// `variety = N` (1 = always the best verb).
    pub fn variety(&self) -> u32 {
        self.variety
    }

    /// Declared ranges and source lines of a text brain (empty for one
    /// loaded from bytes).
    pub fn annotations(&self) -> &Annotations {
        &self.annotations
    }

    /// `range <feature> <lo> <hi>` of feature `f`, if declared.
    pub fn feature_range(&self, f: usize) -> Option<(f32, f32)> {
        self.annotations.ranges.get(f).copied().flatten()
    }

    /// `target_range <name> <lo> <hi>` of target feature `k`, if declared.
    pub fn target_feature_range(&self, k: usize) -> Option<(f32, f32)> {
        self.annotations.target_ranges.get(k).copied().flatten()
    }

    /// How the brain scores its verbs (`scoring = ...`).
    pub fn scoring(&self) -> Scoring {
        self.scoring
    }

    /// `temperature = ...` (`0` = pick the best; considerations only).
    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    /// Under [`Scoring::Considerations`], `action`'s `weight` (priority) in
    /// `style`; `None` for a utility brain or an unknown style.
    pub fn action_weight(&self, style: u32, action: usize) -> Option<f32> {
        if self.scoring != Scoring::Considerations {
            return None;
        }
        self.layer_bias_styled(style, 0)?.get(action).copied()
    }

    /// The number of considerations of `action` under
    /// [`Scoring::Considerations`]: its `consider` lines plus its target
    /// lines (the `n` of the compensation factor).
    pub fn consideration_count(&self, action: usize) -> usize {
        let tf = self.target_feature_names.len();
        self.considers
            .iter()
            .filter(|c| c.action as usize == action)
            .count()
            + (0..tf)
                .filter(|&k| self.target_weight(action, k) != 0.0)
                .count()
    }

    /// The brain with `scoring` and `temperature` (used by the text parser
    /// and the binary reader; checked here). A considerations brain is one
    /// layer with every feature weight 0 (its actions are scored by their
    /// `consider` and target lines), each action `weight` (the layer bias)
    /// in `0..=1000000`, every target line a curve with weight 1 and styles
    /// that change only `weight`. `temperature` is `0..=1000000`, and `0`
    /// for a utility brain.
    pub fn with_scoring(mut self, scoring: Scoring, temperature: f32) -> Result<Self> {
        if !temperature.is_finite() || !(0.0..=MAX_TEMPERATURE).contains(&temperature) {
            return Err(CoreError::InvalidBrain(
                "temperature must be between 0 and 1000000",
            ));
        }
        if scoring == Scoring::Utility {
            if temperature != 0.0 {
                return Err(CoreError::InvalidBrain(
                    "temperature needs 'scoring = considerations'",
                ));
            }
        } else {
            if self.num_layers() != 1 {
                return Err(CoreError::InvalidBrain(
                    "'scoring = considerations' needs a one-layer (text) brain",
                ));
            }
            for st in 0..self.style_count {
                let w = self.layer_weights_styled(st, 0).unwrap_or(&[]);
                let b = self.layer_bias_styled(st, 0).unwrap_or(&[]);
                if w.iter().any(|&x| x != 0.0) {
                    return Err(CoreError::InvalidBrain(
                        "a 'scoring = considerations' brain has no feature weights",
                    ));
                }
                if b.iter()
                    .any(|&x| !x.is_finite() || !(0.0..=MAX_UTILITY_WEIGHT).contains(&x))
                {
                    return Err(CoreError::InvalidBrain(
                        "an action weight must be between 0 and 1000000",
                    ));
                }
                let tw = self.target_weights_styled(st).unwrap_or(&[]);
                if tw != self.target_weights.as_slice() {
                    return Err(CoreError::InvalidBrain(
                        "under 'scoring = considerations' a style changes only action weights",
                    ));
                }
            }
            let tf = self.target_feature_names.len();
            for (i, &x) in self.target_weights.iter().enumerate() {
                let has_curve = tf > 0
                    && self
                        .target_curve((i / tf) as u32, (i % tf) as u32)
                        .is_some();
                if (x != 0.0 && x != 1.0) || (x != 0.0) != has_curve {
                    return Err(CoreError::InvalidBrain(
                        "under 'scoring = considerations' a target line is 'target <name> curve <kind> ...'",
                    ));
                }
            }
        }
        self.scoring = scoring;
        self.temperature = temperature;
        Ok(self)
    }

    /// The brain's modes (empty without `modes = ...`).
    pub fn modes(&self) -> &Modes {
        &self.modes
    }

    /// Does the brain declare modes?
    pub fn has_modes(&self) -> bool {
        !self.modes.is_empty()
    }

    /// The planner's lines (`facts = ...`, `pre`, `eff`, `cost`, `want`,
    /// `plan auto`); empty for a brain without (see [`crate::plan`]).
    pub fn planner(&self) -> &PlanDef {
        &self.planner
    }

    /// Does the brain declare planner facts?
    pub fn has_planner(&self) -> bool {
        !self.planner.is_empty()
    }

    /// Fact id by name.
    pub fn fact_id(&self, name: &str) -> Option<u32> {
        self.planner
            .facts
            .iter()
            .position(|n| n == name)
            .map(|i| i as u32)
    }

    /// Give the brain a planner (see [`crate::plan`]). `def.actions` has one
    /// entry per action and `def.goals` one per goal (both empty, like
    /// everything else, for an empty `def`).
    pub fn with_planner(mut self, def: PlanDef) -> Result<Self> {
        def.validate(
            self.action_count() as usize,
            self.goals.len(),
            self.input_count() as usize,
        )?;
        for (i, n) in def.facts.iter().enumerate() {
            if !plain_name(n) || def.facts[..i].contains(n) {
                return Err(CoreError::InvalidBrain("invalid or repeated fact name"));
            }
        }
        self.planner = def;
        Ok(self)
    }

    /// Mode id by name.
    pub fn mode_id(&self, name: &str) -> Option<u32> {
        self.modes.id(name)
    }

    /// Mode names, by id (empty without modes).
    pub fn mode_names(&self) -> Vec<String> {
        self.modes.modes.iter().map(|m| m.name.clone()).collect()
    }

    /// The style a row is scored with in mode `mode`: the brain's
    /// `interrupt_style` while the interrupt flag is up, else the mode's
    /// `style`, else the row's own `style_id`.
    pub fn row_style(&self, style_id: u32, interrupt: bool, mode: u32) -> u32 {
        if interrupt && self.interrupt_style != NO_ID {
            return self.interrupt_style;
        }
        match self.modes.modes.get(mode as usize) {
            Some(m) if m.style != NO_ID => m.style,
            _ => style_id,
        }
    }

    /// The brain with `modes` (used by the text parser and the binary
    /// reader; checked here: names, ids, verb and style references, limits).
    pub fn with_modes(mut self, modes: Modes) -> Result<Self> {
        let bad = CoreError::InvalidBrain;
        if modes.modes.len() > MAX_MODES || modes.transitions.len() > MAX_TRANSITIONS {
            return Err(bad("too many modes or transitions"));
        }
        if modes.modes.is_empty() && !modes.transitions.is_empty() {
            return Err(bad("transitions need modes"));
        }
        let n = modes.modes.len() as u32;
        let a = self.action_count() as usize;
        for (i, m) in modes.modes.iter().enumerate() {
            if !plain_name(&m.name) || modes.modes[..i].iter().any(|o| o.name == m.name) {
                return Err(bad("invalid or repeated mode name"));
            }
            if m.legal
                .as_ref()
                .is_some_and(|l| l.len() != a || !l.contains(&true))
            {
                return Err(bad("a mode's legal list does not fit the brain"));
            }
            if m.style != NO_ID && m.style >= self.style_count {
                return Err(bad("a mode's style is not a style"));
            }
            if m.min_stay > MAX_TIMING_PULSES {
                return Err(bad("min_stay out of range"));
            }
            for (j, &(v, b)) in m.bias.iter().enumerate() {
                if v as usize >= a || !b.is_finite() || b.abs() > MAX_UTILITY_WEIGHT {
                    return Err(bad("a mode's bias line is out of range"));
                }
                if m.bias[..j].iter().any(|&(u, _)| u == v) {
                    return Err(bad("a mode biases one verb twice"));
                }
            }
        }
        for t in &modes.transitions {
            if t.to >= n || (t.from != NO_ID && t.from >= n) || t.from == t.to {
                return Err(bad("a transition names a mode the brain lacks"));
            }
            if t.when.len() > MAX_CONDITIONS || t.after > MAX_TIMING_PULSES {
                return Err(bad("a transition has too many conditions"));
            }
            for c in &t.when {
                if let Condition::Feature { feature, value, .. } = *c {
                    if feature >= self.feature_count() || !value.is_finite() {
                        return Err(bad("a transition condition is out of range"));
                    }
                }
            }
        }
        self.modes = modes;
        Ok(self)
    }

    /// Schedule, needs and orders (brain format 17; empty without them).
    pub fn routine(&self) -> &crate::routine::Routine {
        &self.routine
    }

    /// The brain with `routine` (used by the text parser and the binary
    /// reader; checked here: ids, names and limits).
    pub fn with_routine(mut self, routine: crate::routine::Routine) -> Result<Self> {
        routine.validate(
            self.action_count() as usize,
            self.feature_count() as usize,
            self.style_count,
        )?;
        self.routine = routine;
        Ok(self)
    }

    /// The brain with `variety = n` (`1..=MAX_VARIETY`).
    pub fn with_variety(mut self, n: u32) -> Result<Self> {
        if n == 0 || n > MAX_VARIETY {
            return Err(CoreError::InvalidBrain("variety must be 1 to 8"));
        }
        self.variety = n;
        Ok(self)
    }

    /// The brain with its event names and `remember` lines (used by the text
    /// parser and the binary reader; checked here).
    pub fn with_memory(
        mut self,
        event_names: Vec<String>,
        remembers: Vec<Remember>,
    ) -> Result<Self> {
        if event_names.len() > MAX_EVENTS || remembers.len() > MAX_REMEMBERS {
            return Err(CoreError::InvalidBrain("too many events or remember lines"));
        }
        for (i, n) in event_names.iter().enumerate() {
            if n.is_empty() || n.len() > MAX_NAME_BYTES || event_names[..i].contains(n) {
                return Err(CoreError::InvalidBrain("bad or repeated event name"));
            }
        }
        let a = self.action_count();
        for (i, m) in remembers.iter().enumerate() {
            if m.action >= a || m.event as usize >= event_names.len() {
                return Err(CoreError::InvalidBrain(
                    "a remember line names an action or event the brain lacks",
                ));
            }
            if !m.weight.is_finite() || m.weight.abs() > MAX_UTILITY_WEIGHT {
                return Err(CoreError::InvalidBrain("remember weight out of range"));
            }
            if remembers[..i]
                .iter()
                .any(|o| o.action == m.action && o.event == m.event)
            {
                return Err(CoreError::InvalidBrain("two remember lines for one event"));
            }
        }
        self.event_names = event_names;
        self.remembers = remembers;
        Ok(self)
    }

    /// Names of the per-target features, in the order the game fills
    /// `NpcCandidates::target_features[t * MAX_TARGET_FEATURES + k]`.
    pub fn target_feature_names(&self) -> &[String] {
        &self.target_feature_names
    }

    /// Weight of target feature `k` for `action` (`0.0` if none declared).
    pub fn target_weight(&self, action: usize, k: usize) -> f32 {
        let tf = self.target_feature_names.len();
        if k < tf {
            self.target_weights
                .get(action * tf + k)
                .copied()
                .unwrap_or(0.0)
        } else {
            0.0
        }
    }

    /// All target weights, `[action_count * target_feature_count]`, row-major
    /// by action (the hot path reads one action's row as a slice).
    pub fn target_weights(&self) -> &[f32] {
        &self.target_weights
    }

    /// Look up a target feature index by name.
    pub fn target_feature_id(&self, name: &str) -> Option<u32> {
        self.target_feature_names
            .iter()
            .position(|f| f == name)
            .map(|i| i as u32)
    }

    /// The role's long-term goals (empty when the file has no `goal` blocks).
    pub fn goals(&self) -> &[GoalDef] {
        &self.goals
    }

    /// Look up a goal id (`0..goals().len()`) by name.
    pub fn goal_id(&self, name: &str) -> Option<u32> {
        self.goals
            .iter()
            .position(|g| g.name == name)
            .map(|i| i as u32)
    }

    /// Goal forced while an interrupt is raised, or [`NO_ID`].
    pub fn interrupt_goal(&self) -> u32 {
        self.interrupt_goal
    }

    /// Scale of the active goal's `advance` term in each action's score.
    pub fn goal_weight(&self) -> f32 {
        self.goal_weight
    }

    /// Extra score for the verb that is the active plan's next step.
    pub fn plan_bonus(&self) -> f32 {
        self.plan_bonus
    }

    /// Steps a goal's plan may have in this brain (`plan_len`, `1..=PLAN_LEN`;
    /// [`DEFAULT_PLAN_LEN`] when the file does not say).
    pub fn plan_len(&self) -> u32 {
        self.plan_len
    }

    /// Brain weights/model version (`>= 1`).
    pub fn brain_version(&self) -> u32 {
        self.brain_version
    }

    /// Feature/action schema version (`>= 1`).
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// Minimum required C ABI version (`1..=BRAIN_MAX_ABI_VERSION`).
    pub fn min_abi(&self) -> u32 {
        self.min_abi
    }

    /// Number of features the game supplies per NPC row.
    pub fn feature_count(&self) -> u32 {
        self.feature_names.len() as u32
    }

    /// Number of inputs of layer 0: the features, then one column per
    /// response curve ([`Brain::curves`]). The thinker fills the curved
    /// columns itself; the game never sees them.
    pub fn input_count(&self) -> u32 {
        (self.feature_names.len() + self.curves.len()) as u32
    }

    /// The brain's response curves, in input-column order (column
    /// `feature_count() + i` is `curves()[i]`).
    pub fn curves(&self) -> &[Curve] {
        &self.curves
    }

    /// The feature id an input column reads: itself for a feature column,
    /// the curve's feature for a curved column.
    pub fn input_feature(&self, col: u32) -> u32 {
        let f = self.feature_names.len() as u32;
        if col < f {
            col
        } else {
            self.curves
                .get((col - f) as usize)
                .map_or(NO_ID, |c| c.feature)
        }
    }

    /// The curve of an input column, if it is a curved column.
    pub fn input_curve(&self, col: u32) -> Option<&CurveKind> {
        let f = self.feature_names.len() as u32;
        if col < f {
            None
        } else {
            self.curves
                .get((col - f) as usize)
                .and_then(|c| c.kind.as_ref())
        }
    }

    /// The feature an input column is multiplied by (`times <feature>`), if any.
    pub fn input_times(&self, col: u32) -> Option<u32> {
        let f = self.feature_names.len() as u32;
        if col < f {
            None
        } else {
            self.curves.get((col - f) as usize).and_then(|c| c.times)
        }
    }

    /// `curve <kind> ...` and ` times <feature>` tail of an input column.
    fn input_tail(&self, col: u32) -> String {
        let mut s = String::new();
        if let Some(k) = self.input_curve(col) {
            s.push_str(" curve ");
            s.push_str(&k.to_text());
        }
        if let Some(t) = self.input_times(col) {
            s.push_str(" times ");
            s.push_str(
                self.feature_names
                    .get(t as usize)
                    .map_or("?", String::as_str),
            );
        }
        s
    }

    /// An input column as a brain file writes it: `threat_level`,
    /// `threat_level curve logistic mid=0.7 k=8.0` or
    /// `threat_level times bravery`.
    pub fn input_label(&self, col: u32) -> String {
        let feat = self.input_feature(col);
        let name = self
            .feature_names
            .get(feat as usize)
            .map_or("?", String::as_str);
        format!("{name}{}", self.input_tail(col))
    }

    /// A feature line's tail for an input column and weight, as a brain file
    /// writes it: `threat_level 1.5` or `threat_level 1.5 curve step at=0.2`.
    pub fn input_text(&self, col: u32, weight: f32) -> String {
        let feat = self.input_feature(col);
        let name = self
            .feature_names
            .get(feat as usize)
            .map_or("?", String::as_str);
        format!("{name} {weight:?}{}", self.input_tail(col))
    }

    /// Fill the curved columns of one input row from its feature columns.
    /// `row` is `input_count()` long with the first `feature_count()` values
    /// set; a brain without curves leaves it untouched.
    #[inline]
    pub fn expand_inputs(&self, row: &mut [f32]) {
        let f = self.feature_names.len();
        for (i, c) in self.curves.iter().enumerate() {
            row[f + i] = c.value(row);
        }
    }

    /// Number of candidate actions per NPC row (`out_{L-1}`).
    pub fn action_count(&self) -> u32 {
        self.action_names.len() as u32
    }

    /// Ordered feature names (`len() == feature_count()`).
    pub fn feature_names(&self) -> &[String] {
        &self.feature_names
    }

    /// Ordered action names (`len() == action_count()`).
    pub fn action_names(&self) -> &[String] {
        &self.action_names
    }

    /// Number of linear layers `L` (`hidden_dims.len() + 1`).
    pub fn num_layers(&self) -> usize {
        self.layer_out_dims.len()
    }

    /// Shape `(in_dim, out_dim)` of linear layer `l` (`0 <= l < num_layers()`).
    pub fn layer_shape(&self, l: usize) -> Option<(u32, u32)> {
        let out_dim = *self.layer_out_dims.get(l)?;
        let in_dim = if l == 0 {
            self.input_count()
        } else {
            self.layer_out_dims[l - 1]
        };
        Some((in_dim, out_dim))
    }

    /// Weight matrix slice `W_l` of length `in_l * out_l` for layer `l`.
    pub fn layer_weights(&self, l: usize) -> Option<&[f32]> {
        let &(w_off, w_len, _, _) = self.layer_slices.get(l)?;
        Some(&self.weights[w_off..w_off + w_len])
    }

    /// Bias vector slice `b_l` of length `out_l` for layer `l`.
    pub fn layer_bias(&self, l: usize) -> Option<&[f32]> {
        let &(_, _, b_off, b_len) = self.layer_slices.get(l)?;
        Some(&self.weights[b_off..b_off + b_len])
    }

    /// Contiguous `[W_0, b_0, ..., W_{L-1}, b_{L-1}]` storage.
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Number of behavioral styles authored for this role (`>= 1`).
    pub fn style_count(&self) -> u32 {
        self.style_count
    }

    /// Minimum winning probability required before falling back to [`Self::safe_action_id`].
    pub fn confidence_threshold(&self) -> f32 {
        self.confidence_threshold
    }

    /// Safe fallback action index (`< action_count()`) chosen when confidence is too low.
    pub fn safe_action_id(&self) -> u32 {
        self.safe_action_id
    }

    /// Interrupt fallback action index (`< action_count()`) forced when an interrupt is raised.
    pub fn survive_action_id(&self) -> u32 {
        self.survive_action_id
    }

    /// Number of candidate waypoint slots (`1..=8`) scored per NPC row.
    pub fn waypoint_slots(&self) -> u32 {
        self.waypoint_slots
    }

    /// Look up the action/verb ID (`0..action_count()`) for `name`.
    pub fn verb_id(&self, name: &str) -> Option<u32> {
        self.action_names
            .iter()
            .position(|a| a == name)
            .map(|i| i as u32)
    }

    /// Look up the feature ID (`0..feature_count()`) for `name`.
    pub fn feature_id(&self, name: &str) -> Option<u32> {
        self.feature_names
            .iter()
            .position(|f| f == name)
            .map(|i| i as u32)
    }

    /// Format this [`Brain`] as a readable utility text file.
    ///
    /// Only single-layer (utility) brains have a text form. A multi-layer brain
    /// built through [`Brain::new`] is an opaque weight matrix and is refused,
    /// because the text file is the thing a stranger edits.
    pub fn to_text(&self) -> Result<String> {
        if self.num_layers() != 1 {
            return Err(CoreError::InvalidBrain(
                "only a single-layer utility brain has a text form",
            ));
        }
        let mut s = String::with_capacity(512 + self.weights.len() * 24);
        s.push_str("# Ekit Brain v1 (utility)\n");
        s.push_str(&format!("brain_version = {}\n", self.brain_version));
        s.push_str(&format!("schema_version = {}\n", self.schema_version));
        s.push_str(&format!("min_format = {}\n", self.min_abi));
        s.push_str(&format!("waypoint_slots = {}\n", self.waypoint_slots));
        s.push_str(&format!(
            "confidence_threshold = {:?}\n",
            self.confidence_threshold
        ));
        s.push_str(&format!("switch_cost = {:?}\n", self.switch_cost));
        if self.variety > 1 {
            s.push_str(&format!("variety = {}\n", self.variety));
        }
        let cons = self.scoring == Scoring::Considerations;
        if cons {
            s.push_str("scoring = considerations\n");
            s.push_str(&format!("temperature = {:?}\n", self.temperature));
        }
        if !self.goals.is_empty() {
            s.push_str(&format!("goal_weight = {:?}\n", self.goal_weight));
            s.push_str(&format!("plan_bonus = {:?}\n", self.plan_bonus));
        }
        if self.plan_len as usize != DEFAULT_PLAN_LEN {
            s.push_str(&format!("plan_len = {}\n", self.plan_len));
        }
        if self.interrupt_goal != NO_ID {
            s.push_str(&format!(
                "interrupt_goal = {}\n",
                self.goals[self.interrupt_goal as usize].name
            ));
        }
        s.push_str(&format!(
            "safe_action = {}\n",
            self.action_names[self.safe_action_id as usize]
        ));
        s.push_str(&format!(
            "survive_action = {}\n",
            self.action_names[self.survive_action_id as usize]
        ));
        s.push_str(&format!("features = {}\n", self.feature_names.join(", ")));
        for (f, name) in self.feature_names.iter().enumerate() {
            if let Some((lo, hi)) = self.feature_range(f) {
                s.push_str(&format!("range {name} {lo:?} {hi:?}\n"));
            }
        }
        if self.style_count > 1 || self.style_names[0] != "default" {
            s.push_str(&format!("styles = {}\n", self.style_names.join(", ")));
            if self.interrupt_style != NO_ID {
                s.push_str(&format!(
                    "interrupt_style = {}\n",
                    self.style_names[self.interrupt_style as usize]
                ));
            }
        }
        if !self.target_feature_names.is_empty() {
            s.push_str(&format!(
                "target_features = {}\n",
                self.target_feature_names.join(", ")
            ));
            for (k, name) in self.target_feature_names.iter().enumerate() {
                if let Some((lo, hi)) = self.target_feature_range(k) {
                    s.push_str(&format!("target_range {name} {lo:?} {hi:?}\n"));
                }
            }
        }
        if !self.event_names.is_empty() {
            s.push_str(&format!("events = {}\n", self.event_names.join(", ")));
        }
        let co = &self.coord;
        if co.role_switch_cost != 0.0 {
            s.push_str(&format!("role_switch_cost = {:?}\n", co.role_switch_cost));
        }
        if co.target_switch_cost != 0.0 {
            s.push_str(&format!(
                "target_switch_cost = {:?}\n",
                co.target_switch_cost
            ));
        }
        if co.target_keep_bonus != 0.0 {
            s.push_str(&format!("target_keep_bonus = {:?}\n", co.target_keep_bonus));
        }
        if co.target_min_commit != 0 {
            s.push_str(&format!("target_min_commit = {}\n", co.target_min_commit));
        }
        for t in &co.tokens {
            s.push_str(&format!(
                "token {} max {}{}\n",
                t.name,
                t.max,
                if t.per_target { " per_target" } else { "" }
            ));
        }
        for r in &co.roles {
            s.push_str(&format!("role {}", r.name));
            if r.max != NO_ID {
                s.push_str(&format!(" max {}", r.max));
            }
            if r.prefer != NO_ID {
                s.push_str(&format!(
                    " prefer {}",
                    self.feature_names[r.prefer as usize]
                ));
            }
            s.push('\n');
        }
        let mode_names = self.mode_names();
        if self.has_modes() {
            s.push_str(&format!("modes = {}\n", mode_names.join(", ")));
        }
        s.push_str(&self.routine.header_text(&self.action_names));
        let pl = &self.planner;
        if self.has_planner() {
            s.push_str(&format!("facts = {}\n", pl.facts.join(", ")));
            if pl.max_nodes != DEFAULT_PLAN_NODES {
                s.push_str(&format!("plan_nodes = {}\n", pl.max_nodes));
            }
        }
        let a = self.action_count() as usize;
        let e = self.input_count() as usize;
        let w = self
            .layer_weights(0)
            .ok_or(CoreError::InvalidBrain("brain layer missing"))?;
        let b = self
            .layer_bias(0)
            .ok_or(CoreError::InvalidBrain("brain layer missing"))?;
        for (o, name) in self.action_names.iter().enumerate() {
            s.push_str(&format!("\naction {name}\n"));
            if cons {
                if b[o] != 1.0 {
                    s.push_str(&format!("  weight {:?}\n", b[o]));
                }
            } else if b[o] != 0.0 {
                s.push_str(&format!("  bias {:?}\n", b[o]));
            }
            for k in 0..e {
                let wv = w[k * a + o];
                if wv != 0.0 {
                    s.push_str(&format!("  feature {}\n", self.input_text(k as u32, wv)));
                }
            }
            for (k, tname) in self.target_feature_names.iter().enumerate() {
                let tw = self.target_weight(o, k);
                if tw != 0.0 {
                    match self.target_curve(o as u32, k as u32) {
                        Some(kind) if cons => {
                            s.push_str(&format!("  target {tname} curve {}\n", kind.to_text()))
                        }
                        Some(kind) => s.push_str(&format!(
                            "  target {tname} {tw:?} curve {}\n",
                            kind.to_text()
                        )),
                        None => s.push_str(&format!("  target {tname} {tw:?}\n")),
                    }
                }
            }
            for c in self.considers.iter().filter(|c| c.action as usize == o) {
                s.push_str(&format!(
                    "  consider {} curve {}\n",
                    self.feature_names[c.feature as usize],
                    c.kind.to_text()
                ));
            }
            if let Some(v) = self.verb_switch_cost[o] {
                s.push_str(&format!("  switch_cost {v:?}\n"));
            }
            for m in self.remembers.iter().filter(|m| m.action as usize == o) {
                s.push_str(&format!(
                    "  remember {} {:?}{}\n",
                    self.event_names[m.event as usize],
                    m.weight,
                    if m.fade { " fade" } else { "" }
                ));
            }
            if self.min_commit[o] != 0 {
                s.push_str(&format!("  min_commit {}\n", self.min_commit[o]));
            }
            if self.cooldown[o] != 0 {
                s.push_str(&format!("  cooldown {}\n", self.cooldown[o]));
            }
            if self.keep_bonus[o] != 0.0 {
                s.push_str(&format!("  keep_bonus {:?}\n", self.keep_bonus[o]));
            }
            if co.needs_token[o] != NO_ID {
                s.push_str(&format!(
                    "  needs_token {}\n",
                    co.tokens[co.needs_token[o] as usize].name
                ));
            }
            if co.token_priority[o] != NO_ID {
                s.push_str(&format!(
                    "  token_priority {}\n",
                    self.feature_names[co.token_priority[o] as usize]
                ));
            }
            for rb in co.role_biases.iter().filter(|rb| rb.action as usize == o) {
                s.push_str(&format!(
                    "  role_bias {} {:?}\n",
                    co.roles[rb.role as usize].name, rb.bias
                ));
            }
            if co.only_roles[o] != 0 {
                let names: Vec<&str> = co
                    .roles
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| co.only_roles[o] >> i & 1 == 1)
                    .map(|(_, r)| r.name.as_str())
                    .collect();
                s.push_str(&format!("  only_role {}\n", names.join(" ")));
            }
            s.push_str(&self.routine.action_text(o as u32));
            if let Some(pa) = pl.actions.get(o) {
                if pa.pre_on | pa.pre_off != 0 {
                    s.push_str(&format!("  pre {}\n", pl.facts_text(pa.pre_on, pa.pre_off)));
                }
                if pa.is_planner() {
                    s.push_str(&format!("  eff {}\n", pl.facts_text(pa.eff_on, pa.eff_off)));
                }
                if pa.cost != 1.0 {
                    s.push_str(&format!("  cost {:?}\n", pa.cost));
                }
                for t in pl.cost_terms.iter().filter(|t| t.action as usize == o) {
                    s.push_str(&format!(
                        "  cost_feature {}\n",
                        self.input_text(t.input, t.weight)
                    ));
                }
            }
        }
        for st in 1..self.style_count {
            let sw = self
                .layer_weights_styled(st, 0)
                .ok_or(CoreError::InvalidBrain("brain layer missing"))?;
            let sb = self
                .layer_bias_styled(st, 0)
                .ok_or(CoreError::InvalidBrain("brain layer missing"))?;
            let stw = self
                .target_weights_styled(st)
                .ok_or(CoreError::InvalidBrain("brain layer missing"))?;
            s.push_str(&format!("\nstyle {}\n", self.style_names[st as usize]));
            for (o, name) in self.action_names.iter().enumerate() {
                if sb[o] != b[o] {
                    let word = if cons { "weight" } else { "bias" };
                    s.push_str(&format!("  {name} {word} {:?}\n", sb[o]));
                }
                for k in 0..e {
                    if sw[k * a + o] != w[k * a + o] {
                        s.push_str(&format!(
                            "  {name} feature {}\n",
                            self.input_text(k as u32, sw[k * a + o])
                        ));
                    }
                }
                let tf = self.target_feature_names.len();
                for (k, tname) in self.target_feature_names.iter().enumerate() {
                    if stw[o * tf + k] != self.target_weight(o, k) {
                        s.push_str(&format!("  {name} target {tname} {:?}\n", stw[o * tf + k]));
                    }
                }
            }
        }
        for (gi, g) in self.goals.iter().enumerate() {
            s.push_str(&format!("\ngoal {}\n", g.name));
            if g.bias != 0.0 {
                s.push_str(&format!("  bias {:?}\n", g.bias));
            }
            for (k, &w) in g.weights[..e].iter().enumerate() {
                if w != 0.0 {
                    s.push_str(&format!("  feature {}\n", self.input_text(k as u32, w)));
                }
            }
            for (o, act) in self.action_names.iter().enumerate() {
                if g.advance[o] != 0.0 {
                    s.push_str(&format!("  advance {act} {:?}\n", g.advance[o]));
                }
            }
            for (k, tname) in self.target_feature_names.iter().enumerate() {
                if g.target_weights.get(k).is_some_and(|&w| w != 0.0) {
                    s.push_str(&format!("  target {tname} {:?}\n", g.target_weights[k]));
                }
            }
            let plan: Vec<&str> = g
                .plan
                .iter()
                .take_while(|&&p| p != NO_ID)
                .map(|&p| self.action_names[p as usize].as_str())
                .collect();
            if !plan.is_empty() {
                s.push_str(&format!("  plan {}\n", plan.join(" ")));
            }
            let auto = pl.goals.get(gi).copied().unwrap_or_default();
            if auto.auto {
                s.push_str(&format!(
                    "  want {}\n  plan auto\n",
                    pl.facts_text(auto.want_on, auto.want_off)
                ));
            }
            if !(auto.auto && g.complete_at == MAX_UTILITY_WEIGHT) {
                s.push_str(&format!("  complete_at {:?}\n", g.complete_at));
            }
            if g.deadline != 0 {
                s.push_str(&format!("  deadline {}\n", g.deadline));
            }
        }
        if !self.modes.transitions.is_empty() {
            s.push('\n');
        }
        for t in &self.modes.transitions {
            s.push_str(&transition_text(t, &mode_names, &self.feature_names));
            s.push('\n');
        }
        for m in &self.modes.modes {
            if m.legal.is_none() && m.style == NO_ID && m.bias.is_empty() && m.min_stay == 0 {
                continue;
            }
            s.push_str(&format!("\nmode {}\n", m.name));
            if let Some(l) = &m.legal {
                let names: Vec<&str> = (0..a)
                    .filter(|&v| l[v])
                    .map(|v| self.action_names[v].as_str())
                    .collect();
                s.push_str(&format!("  legal {}\n", names.join(" ")));
            }
            if m.style != NO_ID {
                s.push_str(&format!("  style {}\n", self.style_names[m.style as usize]));
            }
            for &(v, b) in &m.bias {
                s.push_str(&format!("  bias {} {b:?}\n", self.action_names[v as usize]));
            }
            if m.min_stay != 0 {
                s.push_str(&format!("  min_stay {}\n", m.min_stay));
            }
        }
        s.push_str(&self.routine.tail_text(self));
        Ok(s)
    }

    /// Parse and check a readable utility brain file.
    ///
    /// ```text
    /// brain_version = 1
    /// schema_version = 1
    /// confidence_threshold = 0.30
    /// switch_cost = 1.5
    /// safe_action = hold_cover
    /// survive_action = flee
    /// features = health, distance, goal_progress
    ///
    /// action charge
    ///   feature health 1.0
    ///   feature distance -0.5
    ///   feature goal_progress 2.0
    /// ```
    ///
    /// The score of an action is `bias + sum(feature * weight)`; features not
    /// listed under an action weigh `0`. `switch_cost` is subtracted from every
    /// action except the one the NPC is already doing. Errors are plain and
    /// carry the line number. An unlabeled `weights = [...]` matrix is refused.
    pub fn from_text(text: &str) -> Result<Self> {
        Self::from_composed(crate::compose::compose(text, None)?, "")
    }

    /// Parse composed lines, pointing errors back into their files. `top`
    /// is the brain file's name for the source map.
    fn from_composed(lines: Vec<crate::compose::SrcLine>, top: &str) -> Result<Self> {
        let text: String = lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let labels: Vec<String> = lines
            .iter()
            .map(|l| match &l.file {
                None => format!("line {}", l.line),
                Some(f) => format!("line {} ({f} line {})", l.top_line, l.line),
            })
            .collect();
        Self::parse_text(&text)
            .map(|mut b| {
                b.annotations.source_map = source_map(&b.annotations.lines, &lines, top);
                b.annotations.labels = labels;
                b
            })
            .map_err(|e| match e {
                CoreError::FileSyntax { line, msg, .. } => match lines.get(line.wrapping_sub(1)) {
                    Some(l) => crate::compose::err_at(l, msg),
                    None => CoreError::FileSyntax {
                        file: "brain",
                        line,
                        msg,
                    },
                },
                other => other,
            })
    }

    fn parse_text(text: &str) -> Result<Self> {
        // Routine lines (format 16) come out first, so the rest of the
        // parser sees exactly the text an older brain has.
        let (rest, lines) = crate::routine::split_lines(text);
        let mut b = Self::parse_core(&rest)?;
        if !lines.is_empty() {
            let r = crate::routine::parse(&lines, &b)?;
            b = b.with_routine(r)?;
        }
        Ok(b)
    }

    fn parse_core(text: &str) -> Result<Self> {
        fn err(line: usize, msg: impl Into<String>) -> CoreError {
            CoreError::FileSyntax {
                file: "brain",
                line,
                msg: msg.into(),
            }
        }
        fn num<T: std::str::FromStr>(line: usize, key: &str, val: &str) -> Result<T> {
            val.parse::<T>()
                .map_err(|_| err(line, format!("'{key}' needs a number, got '{val}'")))
        }
        fn utility(line: usize, what: &str, v: f32) -> Result<f32> {
            if v.is_finite() && v.abs() <= MAX_UTILITY_WEIGHT {
                Ok(v)
            } else {
                Err(err(
                    line,
                    format!("{what} must be a number between -1000000 and 1000000"),
                ))
            }
        }
        const BLOB: &str = "an unlabeled weight matrix is not allowed; write 'action <name>' blocks with 'feature <name> <weight>' lines";
        // Response curves seen so far; column `feats.len() + i` is `curves[i]`.
        let mut curves: Vec<Curve> = Vec::new();
        // Per-action rules: (action, value) and consider lines.
        let mut verb_switch: Vec<(usize, f32)> = Vec::new();
        let mut verb_keep: Vec<(usize, f32)> = Vec::new();
        let mut considers: Vec<Consider> = Vec::new();
        let mut verb_commit: Vec<(usize, u32)> = Vec::new();
        let mut verb_cool: Vec<(usize, u32)> = Vec::new();
        let mut target_curve_lines: Vec<TargetCurve> = Vec::new();
        let mut event_names: Vec<String> = Vec::new();
        let mut remember_lines: Vec<Remember> = Vec::new();
        // Squad lines (brain format 15). Roles' `prefer` features are
        // resolved once `features =` is known: (line, feature name).
        let mut coord = Coordination::empty(0);
        let mut role_prefer: Vec<Option<(usize, String)>> = Vec::new();
        // Per action: (action, pool), (action, feature), (action, role mask).
        let mut verb_token: Vec<(usize, u32)> = Vec::new();
        let mut verb_token_prio: Vec<(usize, u32)> = Vec::new();
        let mut verb_only: Vec<(usize, u32)> = Vec::new();
        // Where things are, and `range` / `target_range` lines, for lint.
        let mut src = SourceLines::default();
        let mut range_lines: Vec<(usize, bool, String, f32, f32)> = Vec::new();
        // Resolve `<name> <weight> [curve <kind> <params>] [times <name>]` to
        // (input column, weight).
        fn feature_term<'a>(
            ln: usize,
            feats: &[String],
            curves: &mut Vec<Curve>,
            mut words: impl Iterator<Item = &'a str>,
            form: &str,
        ) -> Result<(usize, f32)> {
            let (Some(fname), Some(wtxt)) = (words.next(), words.next()) else {
                return Err(err(ln, format!("expected '{form}'")));
            };
            let fi = feats.iter().position(|f| f == fname).ok_or_else(|| {
                let hint = did_you_mean(fname, feats, "");
                err(ln, format!("unknown feature '{fname}'{hint}"))
            })?;
            let wv = utility(ln, "weight", num(ln, fname, wtxt)?)?;
            let rest: Vec<&str> = words.collect();
            let (rest, times) = match rest.iter().position(|&w| w == "times") {
                Some(p) => {
                    let (Some(tname), None) = (rest.get(p + 1), rest.get(p + 2)) else {
                        return Err(err(ln, "'times' needs exactly one feature name, last"));
                    };
                    let ti = feats.iter().position(|f| f == tname).ok_or_else(|| {
                        let hint = did_you_mean(tname, feats, "");
                        err(ln, format!("unknown feature '{tname}' after 'times'{hint}"))
                    })?;
                    (&rest[..p], Some(ti as u32))
                }
                None => (&rest[..], None),
            };
            let kind = match rest.split_first() {
                None => None,
                Some((&"curve", kw)) => {
                    Some(CurveKind::parse_words(kw.iter().copied()).map_err(|m| err(ln, m))?)
                }
                Some((other, _)) => {
                    return Err(err(
                        ln,
                        format!(
                            "expected '{form}' then optionally 'curve <kind> ...' \
                             and 'times <feature>', got '{other}'"
                        ),
                    ))
                }
            };
            match (kind, times) {
                (None, None) => Ok((fi, wv)),
                (kind, times) => {
                    let c = Curve {
                        feature: fi as u32,
                        kind,
                        times,
                    };
                    let ci = match curves.iter().position(|x| *x == c) {
                        Some(i) => i,
                        None => {
                            if curves.len() >= MAX_CURVES {
                                return Err(err(ln, format!("more than {MAX_CURVES} curves")));
                            }
                            curves.push(c);
                            curves.len() - 1
                        }
                    };
                    Ok((feats.len() + ci, wv))
                }
            }
        }

        let mut brain_version: Option<(usize, u32)> = None;
        let mut schema_version: Option<(usize, u32)> = None;
        let mut min_abi: (usize, u32) = (0, BRAIN_MAX_ABI_VERSION);
        let mut waypoint_slots: (usize, u32) = (0, MAX_WAYPOINTS as u32);
        let mut confidence_threshold: Option<(usize, f32)> = None;
        let mut variety: u32 = 1;
        // `scoring = considerations` changes what an action block may say.
        let mut scoring = Scoring::Utility;
        let mut temperature: Option<(usize, f32)> = None;
        const CONS_FEATURE: &str = "under 'scoring = considerations' an action is scored by its 'consider <feature> curve ...' lines (and 'weight <n>'), not by feature weights";
        let mut switch_cost: f32 = 0.0;
        let mut safe_action_name: Option<(usize, String)> = None;
        let mut survive_action_name: Option<(usize, String)> = None;
        let mut feature_names: Option<Vec<String>> = None;
        let mut actions: Vec<ActionBlock> = Vec::new();
        let mut bias_seen = false;
        let mut target_names: Vec<String> = Vec::new();
        // (action index, target feature index, weight)
        let mut target_terms: Vec<(usize, usize, f32)> = Vec::new();
        // (name, bias, feature terms, advance terms, plan, complete_at, deadline)
        let mut goals: Vec<GoalBlock> = Vec::new();
        let mut in_goal = false;
        let mut goal_weight: f32 = 1.0;
        let mut plan_bonus: f32 = 0.0;
        let mut plan_len: u32 = DEFAULT_PLAN_LEN as u32;
        let mut interrupt_goal_name: Option<(usize, String)> = None;
        let mut seen_keys: Vec<String> = Vec::new();
        // Step 7: playstyles. `styles = a, b` names them (style 0 is the
        // default); a `style <name>` block lists `<action> feature|bias|target`
        // overrides of the default.
        let mut style_names: Option<(usize, Vec<String>)> = None;
        let mut interrupt_style_name: Option<(usize, String)> = None;
        // Per style 1..: (action, kind, index, value); kind 0 feature, 1 bias, 2 target.
        let mut style_over: Vec<Vec<(usize, u8, usize, f32)>> = Vec::new();
        let mut style_seen: Vec<usize> = Vec::new();
        let mut in_style: Option<usize> = None;
        // Modes: `modes = a, b` names them (the first is the initial mode);
        // `mode <name>` blocks come after every action, style and goal.
        let mut mode_names: Option<(usize, Vec<String>)> = None;
        let mut mode_defs: Vec<ModeDef> = Vec::new();
        let mut in_mode: Option<usize> = None;
        let mut mode_legal_seen: Vec<bool> = Vec::new();
        let mut mode_stay_seen: Vec<bool> = Vec::new();
        let mut transitions: Vec<Transition> = Vec::new();
        // The planner (format 16): `facts = ...`, per action its pre / eff /
        // cost lines (parallel to `actions`), `cost_feature` lines.
        let mut fact_names: Vec<String> = Vec::new();
        let mut plan_nodes: u32 = DEFAULT_PLAN_NODES;
        let mut plan_acts: Vec<PlanAction> = Vec::new();
        // Per action: (pre line, eff seen, cost seen).
        let mut plan_seen: Vec<(usize, bool, bool)> = Vec::new();
        let mut cost_terms: Vec<CostTerm> = Vec::new();
        // `a, !b c` -> (true bits, false bits).
        fn fact_bits<'a>(
            ln: usize,
            facts: &[String],
            words: impl Iterator<Item = &'a str>,
            what: &str,
        ) -> Result<(u64, u64)> {
            if facts.is_empty() {
                return Err(err(
                    ln,
                    format!("'{what}' lines need 'facts = ...' in the header"),
                ));
            }
            let (mut on, mut off) = (0u64, 0u64);
            let mut any = false;
            for w in words.flat_map(|w| w.split(',')) {
                let w = w.trim();
                if w.is_empty() {
                    continue;
                }
                let (neg, name) = match w.strip_prefix('!') {
                    Some(n) => (true, n),
                    None => (false, w),
                };
                let k = facts.iter().position(|f| f == name).ok_or_else(|| {
                    err(
                        ln,
                        format!("unknown fact '{name}' (list it in 'facts = ...')"),
                    )
                })?;
                let bit = 1u64 << k;
                if (on | off) & bit != 0 {
                    return Err(err(ln, format!("fact '{name}' is named twice in '{what}'")));
                }
                if neg {
                    off |= bit;
                } else {
                    on |= bit;
                }
                any = true;
            }
            if !any {
                return Err(err(
                    ln,
                    format!("'{what}' lists one or more facts, e.g. '{what} door_open, !alarm'"),
                ));
            }
            Ok((on, off))
        }
        // Editors on Windows may save a UTF-8 byte-order mark.
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);

        for (idx, raw_line) in text.lines().enumerate() {
            let ln = idx + 1;
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let mut words = line.split_whitespace();
            let head = words.next().unwrap_or("");
            match head {
                // Inside a style block every line starts with an action name, which
                // may itself be "style", "goal" or "action"; a new block starts only
                // with a head that is not an action.
                h if in_style.is_some()
                    && (actions.iter().any(|(n, _, _)| n == h)
                        || !matches!(h, "action" | "goal" | "style" | "mode" | "transition")) =>
                {
                    // The guard above saw a style section.
                    let Some(si) = in_style else {
                        return Err(err(ln, "line outside a style section"));
                    };
                    let ai = actions.iter().position(|(n, _, _)| n == h).ok_or_else(|| {
                        err(
                            ln,
                            format!(
                                "a style line starts with an action name; '{h}' is not an action{}",
                                did_you_mean(h, actions.iter().map(|(a, _, _)| a), "")
                            ),
                        )
                    })?;
                    let what = words.next().unwrap_or("");
                    let cons = scoring == Scoring::Considerations;
                    if cons && what != "weight" {
                        return Err(err(
                            ln,
                            "under 'scoring = considerations' a style line is '<action> weight <number>'",
                        ));
                    }
                    let (kind, idx, val) = match what {
                        "weight" if cons => {
                            let (Some(t), None) = (words.next(), words.next()) else {
                                return Err(err(ln, "expected '<action> weight <number>'"));
                            };
                            let v = utility(ln, "weight", num(ln, "weight", t)?)?;
                            if v < 0.0 {
                                return Err(err(ln, "an action weight must be 0 or more"));
                            }
                            (1u8, 0, v)
                        }
                        "feature" => {
                            let feats = feature_names.as_ref().ok_or_else(|| {
                                err(ln, "put 'features = ...' before the first action")
                            })?;
                            let had = curves.len();
                            let (col, wv) = feature_term(
                                ln,
                                feats,
                                &mut curves,
                                words.by_ref(),
                                "<action> feature <name> <weight>",
                            )?;
                            if curves.len() > had {
                                src.curves.push(ln);
                            }
                            (0u8, col, wv)
                        }
                        "bias" => {
                            let (Some(btxt), None) = (words.next(), words.next()) else {
                                return Err(err(ln, "expected '<action> bias <number>'"));
                            };
                            (1u8, 0, utility(ln, "bias", num(ln, "bias", btxt)?)?)
                        }
                        "target" => {
                            let (Some(tname), Some(wtxt), None) =
                                (words.next(), words.next(), words.next())
                            else {
                                return Err(err(ln, "expected '<action> target <target feature> <weight>'"));
                            };
                            let k = target_names.iter().position(|t| t == tname).ok_or_else(|| {
                                err(ln, format!("unknown target feature '{tname}'"))
                            })?;
                            (2u8, k, utility(ln, "weight", num(ln, tname, wtxt)?)?)
                        }
                        _ => {
                            return Err(err(
                                ln,
                                "a style line is '<action> feature <name> <weight>', '<action> bias <number>' or '<action> target <name> <weight>'",
                            ))
                        }
                    };
                    let over = &mut style_over[si - 1];
                    if over
                        .iter()
                        .any(|&(a2, k2, i2, _)| a2 == ai && k2 == kind && i2 == idx)
                    {
                        return Err(err(
                            ln,
                            format!(
                                "style '{}' sets this twice for action '{h}'",
                                style_names.as_ref().map_or("?", |n| n.1[si].as_str())
                            ),
                        ));
                    }
                    over.push((ai, kind, idx, val));
                    src.style_lines
                        .push((si as u32, ai as u32, kind, idx as u32, ln));
                    continue;
                }
                "transition" => {
                    let Some((_, names)) = mode_names.as_ref() else {
                        return Err(err(
                            ln,
                            "put 'modes = a, b, ...' before the first transition",
                        ));
                    };
                    if transitions.len() >= MAX_TRANSITIONS {
                        return Err(err(ln, format!("more than {MAX_TRANSITIONS} transitions")));
                    }
                    let feats: &[String] = feature_names.as_deref().unwrap_or(&[]);
                    let rest = line[head.len()..].trim();
                    let t = parse_transition(rest, names, feats).map_err(|m| err(ln, m))?;
                    if transitions.contains(&t) {
                        return Err(err(ln, "the same transition is listed twice"));
                    }
                    transitions.push(t);
                    src.transitions.push(ln);
                    continue;
                }
                "mode" => {
                    let name = words.next().ok_or_else(|| err(ln, "'mode' needs a name"))?;
                    if words.next().is_some() {
                        return Err(err(ln, "a mode name cannot contain spaces"));
                    }
                    let Some((_, names)) = mode_names.as_ref() else {
                        return Err(err(
                            ln,
                            "put 'modes = a, b, ...' before the first 'mode' block",
                        ));
                    };
                    if actions.is_empty() {
                        return Err(err(ln, "declare the actions before the first 'mode'"));
                    }
                    let mi = names.iter().position(|n| n == name).ok_or_else(|| {
                        err(
                            ln,
                            format!(
                                "unknown mode '{name}'{}",
                                did_you_mean(name, names, " (list it in 'modes = ...')")
                            ),
                        )
                    })?;
                    if src.mode_blocks[mi] != 0 {
                        return Err(err(ln, format!("mode '{name}' has two blocks")));
                    }
                    src.mode_blocks[mi] = ln;
                    in_mode = Some(mi);
                    in_style = None;
                    in_goal = false;
                    continue;
                }
                "legal" | "style" | "bias" | "min_stay" if in_mode.is_some() => {
                    // The guard above saw a mode section.
                    let Some(mi) = in_mode else {
                        return Err(err(ln, "line outside a mode section"));
                    };
                    let mname = mode_defs[mi].name.clone();
                    let find_action = |n: &str| {
                        actions.iter().position(|(a, _, _)| a == n).ok_or_else(|| {
                            let hint = did_you_mean(n, actions.iter().map(|(a, _, _)| a), "");
                            err(ln, format!("unknown action '{n}'{hint}"))
                        })
                    };
                    match head {
                        "legal" => {
                            if mode_legal_seen[mi] {
                                return Err(err(ln, format!("mode '{mname}' has two legal lines")));
                            }
                            let mut allowed = vec![false; actions.len()];
                            let mut any = false;
                            for v in line[head.len()..]
                                .split(|c: char| c == ',' || c.is_whitespace())
                                .filter(|w| !w.is_empty())
                            {
                                let ai = find_action(v)?;
                                if allowed[ai] {
                                    return Err(err(ln, format!("action '{v}' is listed twice")));
                                }
                                allowed[ai] = true;
                                any = true;
                            }
                            if !any {
                                return Err(err(ln, "expected 'legal <action> <action> ...'"));
                            }
                            mode_defs[mi].legal = Some(allowed);
                            mode_legal_seen[mi] = true;
                        }
                        "style" => {
                            let (Some(sname), None) = (words.next(), words.next()) else {
                                return Err(err(ln, "expected 'style <name>' (in a mode block)"));
                            };
                            let Some((_, snames)) = style_names.as_ref() else {
                                return Err(err(
                                    ln,
                                    "a mode's style needs 'styles = ...' in the header",
                                ));
                            };
                            let si = snames.iter().position(|n| n == sname).ok_or_else(|| {
                                err(
                                    ln,
                                    format!("unknown style '{sname}' (list it in 'styles = ...')"),
                                )
                            })?;
                            if mode_defs[mi].style != NO_ID {
                                return Err(err(ln, format!("mode '{mname}' has two style lines")));
                            }
                            mode_defs[mi].style = si as u32;
                        }
                        "bias" => {
                            let (Some(an), Some(v), None) =
                                (words.next(), words.next(), words.next())
                            else {
                                return Err(err(
                                    ln,
                                    "expected 'bias <action> <number>' (in a mode block)",
                                ));
                            };
                            let ai = find_action(an)? as u32;
                            let bv = utility(ln, "bias", num(ln, "bias", v)?)?;
                            if mode_defs[mi].bias.iter().any(|&(u, _)| u == ai) {
                                return Err(err(
                                    ln,
                                    format!("mode '{mname}' biases action '{an}' twice"),
                                ));
                            }
                            mode_defs[mi].bias.push((ai, bv));
                        }
                        _ => {
                            let (Some(t), None) = (words.next(), words.next()) else {
                                return Err(err(ln, "expected 'min_stay <pulses>'"));
                            };
                            let p: u32 = t
                                .parse()
                                .ok()
                                .filter(|&p| p <= MAX_TIMING_PULSES)
                                .ok_or_else(|| {
                                    err(ln, format!("min_stay must be a whole number of pulses, 0 to {MAX_TIMING_PULSES}"))
                                })?;
                            if mode_stay_seen[mi] {
                                return Err(err(
                                    ln,
                                    format!("mode '{mname}' has two min_stay lines"),
                                ));
                            }
                            mode_defs[mi].min_stay = p;
                            mode_stay_seen[mi] = true;
                        }
                    }
                    continue;
                }
                "action" | "goal" if in_mode.is_some() => {
                    return Err(err(
                        ln,
                        format!(
                            "'mode' blocks come last: put every '{head}' before the first 'mode'"
                        ),
                    ));
                }
                h if in_mode.is_some() && !line.contains('=') => {
                    return Err(err(
                        ln,
                        format!("a mode block holds 'legal', 'style', 'bias', 'min_stay' (and 'transition') lines, not '{h}'"),
                    ));
                }
                "min_stay" => {
                    return Err(err(ln, "'min_stay <pulses>' belongs in a 'mode' block"));
                }
                "range" | "target_range" if !line.contains('=') => {
                    let target = head == "target_range";
                    let form = format!("expected '{head} <name> <lo> <hi>'");
                    let (Some(name), Some(lo), Some(hi), None) =
                        (words.next(), words.next(), words.next(), words.next())
                    else {
                        return Err(err(ln, form));
                    };
                    if !actions.is_empty() {
                        return Err(err(
                            ln,
                            format!("'{head}' lines go in the header, before the first action"),
                        ));
                    }
                    let known = if target {
                        target_names.iter().any(|t| t == name)
                    } else {
                        feature_names
                            .as_ref()
                            .is_some_and(|f| f.iter().any(|n| n == name))
                    };
                    if !known {
                        let list = if target {
                            "target_features"
                        } else {
                            "features"
                        };
                        return Err(err(
                            ln,
                            format!(
                                "unknown {} '{name}' (declare it in '{list} = ...' first)",
                                if target { "target feature" } else { "feature" }
                            ),
                        ));
                    }
                    let (lo, hi): (f32, f32) = (num(ln, head, lo)?, num(ln, head, hi)?);
                    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                        return Err(err(ln, format!("{head} needs finite numbers with lo < hi")));
                    }
                    if range_lines
                        .iter()
                        .any(|(_, t, n, _, _)| *t == target && n == name)
                    {
                        return Err(err(ln, format!("'{name}' has two {head} lines")));
                    }
                    range_lines.push((ln, target, name.to_owned(), lo, hi));
                    continue;
                }
                "style" => {
                    let name = words
                        .next()
                        .ok_or_else(|| err(ln, "'style' needs a name"))?;
                    if words.next().is_some() {
                        return Err(err(ln, "a style name cannot contain spaces"));
                    }
                    if actions.is_empty() {
                        return Err(err(ln, "declare the actions before the first 'style'"));
                    }
                    let Some((_, names)) = style_names.as_ref() else {
                        return Err(err(
                            ln,
                            "put 'styles = a, b' before the first 'style' block",
                        ));
                    };
                    let si = names.iter().position(|n| n == name).ok_or_else(|| {
                        err(
                            ln,
                            format!("unknown style '{name}' (list it in 'styles = ...')"),
                        )
                    })?;
                    if si == 0 {
                        return Err(err(
                            ln,
                            format!(
                                "'{name}' is the default style: its weights are the action blocks"
                            ),
                        ));
                    }
                    if style_seen.contains(&si) {
                        return Err(err(ln, format!("style '{name}' has two blocks")));
                    }
                    style_seen.push(si);
                    if src.styles.len() <= si {
                        src.styles.resize(si + 1, 0);
                    }
                    src.styles[si] = ln;
                    in_style = Some(si);
                    in_goal = false;
                    continue;
                }
                "action" if in_style.is_some() => {
                    return Err(err(ln, "declare every 'action' before the first 'style'"));
                }
                "action" => {
                    let name = words
                        .next()
                        .ok_or_else(|| err(ln, "'action' needs a name"))?;
                    if words.next().is_some() {
                        return Err(err(ln, "an action name cannot contain spaces"));
                    }
                    if !plain_name(name) {
                        return Err(err(
                            ln,
                            format!(
                                "action name '{name}' may only use letters, digits, '_', '-' and '.'"
                            ),
                        ));
                    }
                    if actions.iter().any(|(n, _, _)| n == name) {
                        return Err(err(ln, format!("action '{name}' is declared twice")));
                    }
                    if in_goal {
                        return Err(err(ln, "declare every 'action' before the first 'goal'"));
                    }
                    // Under considerations the bias slot holds the action's
                    // weight (priority), 1 unless a 'weight' line says otherwise.
                    let start = if scoring == Scoring::Considerations {
                        1.0
                    } else {
                        0.0
                    };
                    actions.push((name.to_owned(), start, Vec::new()));
                    plan_acts.push(PlanAction::default());
                    plan_seen.push((0, false, false));
                    src.actions.push(ln);
                    bias_seen = false;
                    continue;
                }
                "goal" => {
                    let name = words.next().ok_or_else(|| err(ln, "'goal' needs a name"))?;
                    if words.next().is_some() || !plain_name(name) {
                        return Err(err(
                            ln,
                            format!(
                                "goal name '{name}' may only use letters, digits, '_', '-' and '.'"
                            ),
                        ));
                    }
                    if actions.is_empty() {
                        return Err(err(ln, "declare the actions before the first 'goal'"));
                    }
                    if goals.iter().any(|g| g.name == name) {
                        return Err(err(ln, format!("goal '{name}' is declared twice")));
                    }
                    if goals.len() >= MAX_GOALS {
                        return Err(err(ln, format!("more than {MAX_GOALS} goals")));
                    }
                    src.goals.push(ln);
                    goals.push(GoalBlock {
                        name: name.to_owned(),
                        line: ln,
                        ..GoalBlock::default()
                    });
                    in_goal = true;
                    in_style = None;
                    bias_seen = false;
                    continue;
                }
                "target" if in_goal => {
                    // `in_goal` is set only after a goal is pushed.
                    let Some(g) = goals.last_mut() else {
                        return Err(err(ln, "line outside a goal section"));
                    };
                    let (Some(tname), Some(wtxt), None) =
                        (words.next(), words.next(), words.next())
                    else {
                        return Err(err(ln, "expected 'target <target feature> <weight>'"));
                    };
                    let k = target_names.iter().position(|t| t == tname).ok_or_else(|| {
                        err(
                            ln,
                            format!("unknown target feature '{tname}' (declare it in 'target_features = ...')"),
                        )
                    })?;
                    let wv = utility(ln, "weight", num(ln, tname, wtxt)?)?;
                    if g.targets.iter().any(|&(kk, _)| kk == k) {
                        return Err(err(
                            ln,
                            format!("goal '{}' weighs target feature '{tname}' twice", g.name),
                        ));
                    }
                    g.targets.push((k, wv));
                    continue;
                }
                "advance" | "plan" | "complete_at" | "deadline" if in_goal => {
                    // `in_goal` is set only after a goal is pushed.
                    let Some(g) = goals.last_mut() else {
                        return Err(err(ln, "line outside a goal section"));
                    };
                    let find_action = |n: &str| {
                        actions.iter().position(|(a, _, _)| a == n).ok_or_else(|| {
                            let hint = did_you_mean(n, actions.iter().map(|(a, _, _)| a), "");
                            err(ln, format!("unknown action '{n}'{hint}"))
                        })
                    };
                    match head {
                        "advance" => {
                            let (Some(an), Some(v), None) =
                                (words.next(), words.next(), words.next())
                            else {
                                return Err(err(ln, "expected 'advance <action> <amount>'"));
                            };
                            let ai = find_action(an)?;
                            let amt = utility(ln, "advance", num(ln, "advance", v)?)?;
                            if g.advance.iter().any(|&(i, _)| i == ai) {
                                return Err(err(
                                    ln,
                                    format!("action '{an}' is advanced twice in goal '{}'", g.name),
                                ));
                            }
                            g.advance.push((ai, amt));
                        }
                        "plan" => {
                            if g.plan_set {
                                return Err(err(
                                    ln,
                                    format!("goal '{}' has two plan lines", g.name),
                                ));
                            }
                            let steps: Vec<&str> = words.collect();
                            if steps == ["auto"] && !actions.iter().any(|(n, _, _)| n == "auto") {
                                if fact_names.is_empty() {
                                    return Err(err(
                                        ln,
                                        "'plan auto' needs 'facts = ...' in the header (and 'want' / 'pre' / 'eff' lines)",
                                    ));
                                }
                                g.auto = true;
                                g.plan_set = true;
                                continue;
                            }
                            if steps.is_empty() || steps.len() > PLAN_LEN {
                                return Err(err(
                                    ln,
                                    format!("a plan lists 1 to {PLAN_LEN} actions"),
                                ));
                            }
                            for (i, st) in steps.iter().enumerate() {
                                g.plan[i] = find_action(st)? as u32;
                            }
                            g.plan_set = true;
                        }
                        "complete_at" => {
                            let (Some(v), None) = (words.next(), words.next()) else {
                                return Err(err(ln, "expected 'complete_at <progress>'"));
                            };
                            let c: f32 = num(ln, "complete_at", v)?;
                            if !c.is_finite() || c <= 0.0 || c > MAX_UTILITY_WEIGHT {
                                return Err(err(
                                    ln,
                                    "complete_at must be a number above 0 and at most 1000000",
                                ));
                            }
                            g.complete_at = Some(c);
                        }
                        _ => {
                            let (Some(v), None) = (words.next(), words.next()) else {
                                return Err(err(ln, "expected 'deadline <pulses>'"));
                            };
                            g.deadline = num(ln, "deadline", v)?;
                        }
                    }
                    continue;
                }
                "advance" | "plan" | "complete_at" | "deadline" => {
                    return Err(err(
                        ln,
                        format!("'{head}' line must be inside a 'goal' block"),
                    ));
                }
                "want" => {
                    let Some(g) = goals.last_mut().filter(|_| in_goal) else {
                        return Err(err(ln, "'want' line must be inside a 'goal' block"));
                    };
                    if g.want.is_some() {
                        return Err(err(ln, format!("goal '{}' has two want lines", g.name)));
                    }
                    let (on, off) = fact_bits(ln, &fact_names, words.by_ref(), "want")?;
                    g.want = Some((on, off, ln));
                    continue;
                }
                "pre" | "eff" | "cost" | "cost_feature" => {
                    let Some(ai) = actions.len().checked_sub(1).filter(|_| !in_goal) else {
                        return Err(err(
                            ln,
                            format!("'{head}' line must be inside an 'action' block"),
                        ));
                    };
                    if fact_names.is_empty() {
                        return Err(err(
                            ln,
                            format!("'{head}' lines need 'facts = ...' in the header"),
                        ));
                    }
                    let aname = actions[ai].0.clone();
                    match head {
                        "pre" | "eff" => {
                            let (on, off) = fact_bits(ln, &fact_names, words.by_ref(), head)?;
                            let pa = &mut plan_acts[ai];
                            let seen = &mut plan_seen[ai];
                            if head == "pre" {
                                if seen.0 != 0 {
                                    return Err(err(
                                        ln,
                                        format!("action '{aname}' has two pre lines"),
                                    ));
                                }
                                seen.0 = ln;
                                pa.pre_on = on;
                                pa.pre_off = off;
                            } else {
                                if seen.1 {
                                    return Err(err(
                                        ln,
                                        format!("action '{aname}' has two eff lines"),
                                    ));
                                }
                                seen.1 = true;
                                pa.eff_on = on;
                                pa.eff_off = off;
                            }
                        }
                        "cost" => {
                            let (Some(t), None) = (words.next(), words.next()) else {
                                return Err(err(
                                    ln,
                                    "expected 'cost <number>' (and 'cost_feature <feature> <weight>' lines for costs that vary)",
                                ));
                            };
                            let c = utility(ln, "cost", num(ln, "cost", t)?)?;
                            if c < 0.0 {
                                return Err(err(ln, "a cost must be 0 or more"));
                            }
                            if plan_seen[ai].2 {
                                return Err(err(
                                    ln,
                                    format!("action '{aname}' has two cost lines"),
                                ));
                            }
                            plan_seen[ai].2 = true;
                            plan_acts[ai].cost = c;
                        }
                        _ => {
                            let feats = feature_names.as_ref().ok_or_else(|| {
                                err(ln, "put 'features = ...' before the first action")
                            })?;
                            let had = curves.len();
                            let (col, wv) = feature_term(
                                ln,
                                feats,
                                &mut curves,
                                words.by_ref(),
                                "cost_feature <feature> <weight>",
                            )?;
                            if curves.len() > had {
                                src.curves.push(ln);
                            }
                            if cost_terms
                                .iter()
                                .any(|t| t.action as usize == ai && t.input as usize == col)
                            {
                                return Err(err(
                                    ln,
                                    format!(
                                        "action '{aname}' weighs that column twice in its cost"
                                    ),
                                ));
                            }
                            if cost_terms.len() >= crate::plan::MAX_COST_TERMS {
                                return Err(err(ln, "too many cost_feature lines"));
                            }
                            cost_terms.push(CostTerm {
                                action: ai as u32,
                                input: col as u32,
                                weight: wv,
                            });
                        }
                    }
                    continue;
                }
                "feature" if !in_goal && scoring == Scoring::Considerations => {
                    return Err(err(ln, CONS_FEATURE));
                }
                "bias" if !in_goal && scoring == Scoring::Considerations => {
                    return Err(err(
                        ln,
                        "under 'scoring = considerations' an action has a 'weight <n>' (its priority, default 1), not a bias",
                    ));
                }
                "weight" => {
                    let Some(ai) = actions
                        .len()
                        .checked_sub(1)
                        .filter(|_| !in_goal && in_style.is_none())
                    else {
                        return Err(err(ln, "'weight <n>' belongs in an 'action' block"));
                    };
                    if scoring != Scoring::Considerations {
                        return Err(err(
                            ln,
                            "'weight <n>' is an action's priority under 'scoring = considerations'; a utility action uses 'bias <n>'",
                        ));
                    }
                    let (Some(t), None) = (words.next(), words.next()) else {
                        return Err(err(ln, "expected 'weight <number>'"));
                    };
                    let v = utility(ln, "weight", num(ln, "weight", t)?)?;
                    if v < 0.0 {
                        return Err(err(ln, "an action weight must be 0 or more"));
                    }
                    if bias_seen {
                        return Err(err(
                            ln,
                            format!("action '{}' has two weight lines", actions[ai].0),
                        ));
                    }
                    actions[ai].1 = v;
                    bias_seen = true;
                    continue;
                }
                "target" if !in_goal && scoring == Scoring::Considerations => {
                    if actions.is_empty() {
                        return Err(err(ln, "'target' line must be inside an 'action' block"));
                    }
                    const CFORM: &str = "under 'scoring = considerations' a target line is 'target <target feature> curve <kind> ...'";
                    let (Some(tname), Some("curve")) = (words.next(), words.next()) else {
                        return Err(err(ln, CFORM));
                    };
                    let kind = CurveKind::parse_words(words.by_ref()).map_err(|m| err(ln, m))?;
                    let k = target_names.iter().position(|t| t == tname).ok_or_else(|| {
                        err(
                            ln,
                            format!("unknown target feature '{tname}' (declare it in 'target_features = ...')"),
                        )
                    })?;
                    let ai = actions.len() - 1;
                    if target_terms.iter().any(|&(a, kk, _)| a == ai && kk == k) {
                        return Err(err(
                            ln,
                            format!(
                                "target feature '{tname}' is listed twice in action '{}'",
                                actions[ai].0
                            ),
                        ));
                    }
                    target_terms.push((ai, k, 1.0));
                    src.targets.push((ai as u32, k as u32, ln));
                    target_curve_lines.push(TargetCurve {
                        action: ai as u32,
                        target_feature: k as u32,
                        kind,
                    });
                    src.target_curves.push(ln);
                    continue;
                }
                "feature" => {
                    let feats = feature_names
                        .as_ref()
                        .ok_or_else(|| err(ln, "put 'features = ...' before the first action"))?;
                    let had = curves.len();
                    let (fi, wv) = feature_term(
                        ln,
                        feats,
                        &mut curves,
                        words.by_ref(),
                        "feature <name> <weight>",
                    )?;
                    if curves.len() > had {
                        src.curves.push(ln);
                    }
                    let fname = &feats[fi.min(feats.len() - 1)];
                    if in_goal {
                        // `in_goal` is set only after a goal is pushed.
                        let Some(g) = goals.last_mut() else {
                            return Err(err(ln, "line outside a goal section"));
                        };
                        if g.weights.iter().any(|&(i, _)| i == fi) {
                            return Err(err(
                                ln,
                                format!("feature '{fname}' is listed twice in goal '{}'", g.name),
                            ));
                        }
                        g.weights.push((fi, wv));
                        continue;
                    }
                    let Some(act) = actions.last_mut() else {
                        return Err(err(
                            ln,
                            "'feature' line must be inside an 'action' or 'goal' block",
                        ));
                    };
                    if act.2.iter().any(|&(i, _)| i == fi) {
                        return Err(err(
                            ln,
                            format!("feature '{fname}' is listed twice in action '{}'", act.0),
                        ));
                    }
                    act.2.push((fi, wv));
                    src.terms.push((actions.len() as u32 - 1, fi as u32, ln));
                    continue;
                }
                "target" => {
                    if actions.is_empty() {
                        return Err(err(ln, "'target' line must be inside an 'action' block"));
                    }
                    const TFORM: &str =
                        "expected 'target <target feature> <weight> [curve <kind> ...]'";
                    let (Some(tname), Some(wtxt)) = (words.next(), words.next()) else {
                        return Err(err(ln, TFORM));
                    };
                    let tcurve = match words.next() {
                        None => None,
                        Some("curve") => {
                            Some(CurveKind::parse_words(words.by_ref()).map_err(|m| err(ln, m))?)
                        }
                        Some(_) => return Err(err(ln, TFORM)),
                    };
                    let k = target_names.iter().position(|t| t == tname).ok_or_else(|| {
                        err(
                            ln,
                            format!("unknown target feature '{tname}' (declare it in 'target_features = ...')"),
                        )
                    })?;
                    let wv = utility(ln, "weight", num(ln, tname, wtxt)?)?;
                    let ai = actions.len() - 1;
                    if target_terms.iter().any(|&(a, kk, _)| a == ai && kk == k) {
                        return Err(err(
                            ln,
                            format!(
                                "target feature '{tname}' is listed twice in action '{}'",
                                actions[ai].0
                            ),
                        ));
                    }
                    target_terms.push((ai, k, wv));
                    src.targets.push((ai as u32, k as u32, ln));
                    if let Some(kind) = tcurve {
                        target_curve_lines.push(TargetCurve {
                            action: ai as u32,
                            target_feature: k as u32,
                            kind,
                        });
                        src.target_curves.push(ln);
                    }
                    continue;
                }
                "consider" => {
                    let Some(ai) = actions.len().checked_sub(1).filter(|_| !in_goal) else {
                        return Err(err(ln, "'consider' line must be inside an 'action' block"));
                    };
                    let feats = feature_names
                        .as_ref()
                        .ok_or_else(|| err(ln, "put 'features = ...' before the first action"))?;
                    let (Some(fname), Some("curve")) = (words.next(), words.next()) else {
                        return Err(err(
                            ln,
                            "expected 'consider <feature> curve <kind> ...', e.g. 'consider noise_heard curve step at=0.2'",
                        ));
                    };
                    let fi = feats.iter().position(|f| f == fname).ok_or_else(|| {
                        let hint = did_you_mean(fname, feats, "");
                        err(ln, format!("unknown feature '{fname}'{hint}"))
                    })?;
                    let kind = CurveKind::parse_words(words.by_ref()).map_err(|m| err(ln, m))?;
                    if considers.len() >= MAX_CONSIDERS {
                        return Err(err(ln, format!("more than {MAX_CONSIDERS} consider lines")));
                    }
                    considers.push(Consider {
                        action: ai as u32,
                        feature: fi as u32,
                        kind,
                    });
                    src.considers.push(ln);
                    continue;
                }
                "remember" => {
                    let Some(ai) = actions.len().checked_sub(1).filter(|_| !in_goal) else {
                        return Err(err(ln, "'remember' line must be inside an 'action' block"));
                    };
                    const RFORM: &str = "expected 'remember <event> <weight> [fade]'";
                    let (Some(ename), Some(wtxt)) = (words.next(), words.next()) else {
                        return Err(err(ln, RFORM));
                    };
                    let fade = match (words.next(), words.next()) {
                        (None, _) => false,
                        (Some("fade"), None) => true,
                        _ => return Err(err(ln, RFORM)),
                    };
                    let ev = event_names.iter().position(|e| e == ename).ok_or_else(|| {
                        err(ln, format!("unknown event '{ename}' (declare it in 'events = ...' before the actions)"))
                    })?;
                    let wv = utility(ln, "weight", num(ln, ename, wtxt)?)?;
                    if remember_lines
                        .iter()
                        .any(|m| m.action as usize == ai && m.event as usize == ev)
                    {
                        return Err(err(
                            ln,
                            format!(
                                "event '{ename}' is remembered twice in action '{}'",
                                actions[ai].0
                            ),
                        ));
                    }
                    if remember_lines.len() >= MAX_REMEMBERS {
                        return Err(err(ln, format!("more than {MAX_REMEMBERS} remember lines")));
                    }
                    src.remembers.push(ln);
                    remember_lines.push(Remember {
                        action: ai as u32,
                        event: ev as u32,
                        weight: wv,
                        fade,
                    });
                    continue;
                }
                "min_commit" | "cooldown" if !line.contains('=') => {
                    let Some(ai) = actions.len().checked_sub(1).filter(|_| !in_goal) else {
                        return Err(err(
                            ln,
                            format!("'{head} <pulses>' belongs in an 'action' block"),
                        ));
                    };
                    let (Some(t), None) = (words.next(), words.next()) else {
                        return Err(err(ln, format!("expected '{head} <pulses>'")));
                    };
                    let p: u32 = t
                        .parse()
                        .ok()
                        .filter(|&p| p <= MAX_TIMING_PULSES)
                        .ok_or_else(|| {
                            err(ln, format!("{head} must be a whole number of pulses, 0 to {MAX_TIMING_PULSES}"))
                        })?;
                    let list = if head == "min_commit" {
                        &mut verb_commit
                    } else {
                        &mut verb_cool
                    };
                    if list.iter().any(|&(a2, _)| a2 == ai) {
                        return Err(err(
                            ln,
                            format!("action '{}' has two {head} lines", actions[ai].0),
                        ));
                    }
                    list.push((ai, p));
                    if head == "min_commit" {
                        src.min_commit.push((ai as u32, ln));
                    } else {
                        src.cooldown.push((ai as u32, ln));
                    }
                    continue;
                }
                "switch_cost" | "keep_bonus" if !line.contains('=') => {
                    let Some(ai) = actions.len().checked_sub(1).filter(|_| !in_goal) else {
                        let hint = if head == "switch_cost" {
                            " (the global setting is 'switch_cost = <number>')"
                        } else {
                            ""
                        };
                        return Err(err(
                            ln,
                            format!("'{head} <number>' belongs in an 'action' block{hint}"),
                        ));
                    };
                    let (Some(t), None) = (words.next(), words.next()) else {
                        return Err(err(ln, format!("expected '{head} <number>'")));
                    };
                    let v = utility(ln, head, num(ln, head, t)?)?;
                    if v < 0.0 {
                        return Err(err(ln, format!("{head} must be 0 or more")));
                    }
                    let list = if head == "switch_cost" {
                        &mut verb_switch
                    } else {
                        &mut verb_keep
                    };
                    if list.iter().any(|&(a2, _)| a2 == ai) {
                        return Err(err(
                            ln,
                            format!("action '{}' has two {head} lines", actions[ai].0),
                        ));
                    }
                    list.push((ai, v));
                    continue;
                }
                "token" | "role" if !actions.is_empty() || in_goal => {
                    let hint = if head == "role" {
                        "; inside an action block use 'role_bias <role> <number>' or 'only_role <role> ...'"
                    } else {
                        "; inside an action block use 'needs_token <pool>'"
                    };
                    return Err(err(
                        ln,
                        format!("'{head}' lines come before the first 'action' block{hint}"),
                    ));
                }
                "token" => {
                    const TFORM: &str = "expected 'token <name> max <count> [per_target]'";
                    let name = words.next().ok_or_else(|| err(ln, TFORM))?;
                    if !plain_name(name) {
                        return Err(err(
                            ln,
                            format!("token name '{name}' may only use letters, digits, '_', '-' and '.'"),
                        ));
                    }
                    if coord.tokens.iter().any(|t| t.name == name) {
                        return Err(err(ln, format!("token pool '{name}' is declared twice")));
                    }
                    if coord.tokens.len() >= crate::coord::MAX_TOKEN_POOLS {
                        return Err(err(
                            ln,
                            format!("more than {} token pools", crate::coord::MAX_TOKEN_POOLS),
                        ));
                    }
                    let mut max = None;
                    let mut per_target = false;
                    while let Some(w) = words.next() {
                        match w {
                            "max" if max.is_none() => {
                                let t = words.next().ok_or_else(|| err(ln, TFORM))?;
                                let m: u32 = t
                                    .parse()
                                    .ok()
                                    .filter(|&m| (1..=crate::coord::MAX_SEATS).contains(&m))
                                    .ok_or_else(|| {
                                        err(ln, "a token pool's max must be a whole number from 1 to 1000000")
                                    })?;
                                max = Some(m);
                            }
                            "per_target" if !per_target => per_target = true,
                            _ => return Err(err(ln, TFORM)),
                        }
                    }
                    let max = max.ok_or_else(|| err(ln, TFORM))?;
                    coord.tokens.push(TokenPool {
                        name: name.to_owned(),
                        max,
                        per_target,
                    });
                    continue;
                }
                "role" => {
                    const RFORM: &str = "expected 'role <name> [max <count>] [prefer <feature>]'";
                    let name = words.next().ok_or_else(|| err(ln, RFORM))?;
                    if !plain_name(name) {
                        return Err(err(
                            ln,
                            format!(
                                "role name '{name}' may only use letters, digits, '_', '-' and '.'"
                            ),
                        ));
                    }
                    if coord.roles.iter().any(|r| r.name == name) {
                        return Err(err(ln, format!("role '{name}' is declared twice")));
                    }
                    if coord.roles.len() >= crate::coord::MAX_ROLES {
                        return Err(err(
                            ln,
                            format!("more than {} roles", crate::coord::MAX_ROLES),
                        ));
                    }
                    let mut max = None;
                    let mut prefer = None;
                    while let Some(w) = words.next() {
                        match w {
                            "max" if max.is_none() => {
                                let t = words.next().ok_or_else(|| err(ln, RFORM))?;
                                let m: u32 = t
                                    .parse()
                                    .ok()
                                    .filter(|&m| (1..=crate::coord::MAX_SEATS).contains(&m))
                                    .ok_or_else(|| {
                                        err(
                                            ln,
                                            "a role's max must be a whole number from 1 to 1000000",
                                        )
                                    })?;
                                max = Some(m);
                            }
                            "prefer" if prefer.is_none() => {
                                let f = words.next().ok_or_else(|| err(ln, RFORM))?;
                                prefer = Some((ln, f.to_owned()));
                            }
                            _ => return Err(err(ln, RFORM)),
                        }
                    }
                    coord.roles.push(RoleDef {
                        name: name.to_owned(),
                        max: max.unwrap_or(NO_ID),
                        prefer: NO_ID,
                    });
                    role_prefer.push(prefer);
                    continue;
                }
                "needs_token" | "token_priority" | "role_bias" | "only_role" => {
                    let Some(ai) = actions
                        .len()
                        .checked_sub(1)
                        .filter(|_| !in_goal && in_style.is_none())
                    else {
                        return Err(err(
                            ln,
                            format!("'{head}' line must be inside an 'action' block"),
                        ));
                    };
                    let aname = actions[ai].0.clone();
                    match head {
                        "needs_token" => {
                            let (Some(pn), None) = (words.next(), words.next()) else {
                                return Err(err(ln, "expected 'needs_token <pool>'"));
                            };
                            let p = coord.tokens.iter().position(|t| t.name == pn).ok_or_else(|| {
                                err(
                                    ln,
                                    format!("unknown token pool '{pn}' (declare it with 'token {pn} max <count>' before the actions)"),
                                )
                            })?;
                            if verb_token.iter().any(|&(a2, _)| a2 == ai) {
                                return Err(err(
                                    ln,
                                    format!("action '{aname}' has two needs_token lines (a verb needs one pool)"),
                                ));
                            }
                            verb_token.push((ai, p as u32));
                        }
                        "token_priority" => {
                            let feats = feature_names.as_ref().ok_or_else(|| {
                                err(ln, "put 'features = ...' before the first action")
                            })?;
                            let (Some(fname), None) = (words.next(), words.next()) else {
                                return Err(err(ln, "expected 'token_priority <feature>'"));
                            };
                            let fi = feats.iter().position(|f| f == fname).ok_or_else(|| {
                                let hint = did_you_mean(fname, feats, "");
                                err(ln, format!("unknown feature '{fname}'{hint}"))
                            })?;
                            if verb_token_prio.iter().any(|&(a2, _)| a2 == ai) {
                                return Err(err(
                                    ln,
                                    format!("action '{aname}' has two token_priority lines"),
                                ));
                            }
                            verb_token_prio.push((ai, fi as u32));
                        }
                        "role_bias" => {
                            if scoring == Scoring::Considerations {
                                return Err(err(
                                    ln,
                                    "under 'scoring = considerations' a score stays in 0..weight; use 'only_role' instead of 'role_bias'",
                                ));
                            }
                            let (Some(rn), Some(t), None) =
                                (words.next(), words.next(), words.next())
                            else {
                                return Err(err(ln, "expected 'role_bias <role> <number>'"));
                            };
                            let ri = coord.roles.iter().position(|r| r.name == rn).ok_or_else(|| {
                                err(ln, format!("unknown role '{rn}' (declare it with 'role {rn}' before the actions)"))
                            })?;
                            let v = utility(ln, "role_bias", num(ln, "role_bias", t)?)?;
                            if coord
                                .role_biases
                                .iter()
                                .any(|b| b.action as usize == ai && b.role as usize == ri)
                            {
                                return Err(err(
                                    ln,
                                    format!("action '{aname}' biases role '{rn}' twice"),
                                ));
                            }
                            coord.role_biases.push(RoleBias {
                                action: ai as u32,
                                role: ri as u32,
                                bias: v,
                            });
                        }
                        _ => {
                            if verb_only.iter().any(|&(a2, _)| a2 == ai) {
                                return Err(err(
                                    ln,
                                    format!("action '{aname}' has two only_role lines (list every role on one)"),
                                ));
                            }
                            let mut mask = 0u32;
                            for rn in words.by_ref() {
                                let ri = coord.roles.iter().position(|r| r.name == rn).ok_or_else(|| {
                                    err(ln, format!("unknown role '{rn}' (declare it with 'role {rn}' before the actions)"))
                                })?;
                                mask |= 1 << ri;
                            }
                            if mask == 0 {
                                return Err(err(ln, "expected 'only_role <role> [<role> ...]'"));
                            }
                            verb_only.push((ai, mask));
                        }
                    }
                    continue;
                }
                "bias" => {
                    let (Some(btxt), None) = (words.next(), words.next()) else {
                        return Err(err(ln, "expected 'bias <number>'"));
                    };
                    let bv = utility(ln, "bias", num(ln, "bias", btxt)?)?;
                    if in_goal {
                        // `in_goal` is set only after a goal is pushed.
                        let Some(g) = goals.last_mut() else {
                            return Err(err(ln, "line outside a goal section"));
                        };
                        if bias_seen {
                            return Err(err(ln, format!("goal '{}' has two bias lines", g.name)));
                        }
                        g.bias = bv;
                        bias_seen = true;
                        continue;
                    }
                    let Some(act) = actions.last_mut() else {
                        return Err(err(
                            ln,
                            "'bias' line must be inside an 'action' or 'goal' block",
                        ));
                    };
                    if bias_seen {
                        return Err(err(ln, format!("action '{}' has two bias lines", act.0)));
                    }
                    act.1 = bv;
                    bias_seen = true;
                    continue;
                }
                _ => {}
            }

            let Some((k, v)) = line.split_once('=') else {
                return Err(err(
                    ln,
                    "expected 'key = value', 'action <name>', 'feature <name> <weight>' or 'bias <number>'",
                ));
            };
            let key = k.trim();
            let val = v.trim();
            if matches!(key, "weights" | "hidden_dims") {
                return Err(err(ln, BLOB));
            }
            if !actions.is_empty() {
                return Err(err(
                    ln,
                    "settings must come before the first 'action' block",
                ));
            }
            if seen_keys.iter().any(|s| s == key) {
                return Err(err(ln, format!("'{key}' is set twice")));
            }
            seen_keys.push(key.to_owned());
            match key {
                "brain_version" => {
                    let bv: u32 = num(ln, key, val)?;
                    if bv == 0 {
                        return Err(err(ln, "brain_version must be 1 or more"));
                    }
                    brain_version = Some((ln, bv));
                }
                "schema_version" => {
                    let sv: u32 = num(ln, key, val)?;
                    if sv == 0 {
                        return Err(err(ln, "schema_version must be 1 or more"));
                    }
                    schema_version = Some((ln, sv));
                }
                // `min_format` (was `min_abi`, still read): the brain-format
                // feature level this file needs.
                "min_format" | "min_abi" => {
                    let m: u32 = num(ln, key, val)?;
                    if m == 0 || m > BRAIN_MAX_ABI_VERSION {
                        return Err(err(
                            ln,
                            format!(
                                "{key} must be between 1 and {BRAIN_MAX_ABI_VERSION} (this engine)"
                            ),
                        ));
                    }
                    min_abi = (ln, m);
                }
                "waypoint_slots" => {
                    let w: u32 = num(ln, key, val)?;
                    if w == 0 || w as usize > MAX_WAYPOINTS {
                        return Err(err(ln, "waypoint_slots must be between 1 and 8"));
                    }
                    waypoint_slots = (ln, w);
                }
                "variety" => {
                    let n: u32 = num(ln, key, val)?;
                    if n == 0 || n > MAX_VARIETY {
                        return Err(err(
                            ln,
                            format!("variety must be a whole number from 1 to {MAX_VARIETY}"),
                        ));
                    }
                    variety = n;
                    src.variety = ln;
                }
                "scoring" => {
                    scoring = match val {
                        "utility" => Scoring::Utility,
                        "considerations" => Scoring::Considerations,
                        _ => {
                            return Err(err(
                                ln,
                                format!("scoring is 'utility' or 'considerations', got '{val}'"),
                            ))
                        }
                    };
                }
                "temperature" => {
                    let t: f32 = num(ln, key, val)?;
                    if !t.is_finite() || !(0.0..=MAX_TEMPERATURE).contains(&t) {
                        return Err(err(
                            ln,
                            "temperature must be a number between 0 and 1000000",
                        ));
                    }
                    temperature = Some((ln, t));
                }
                "confidence_threshold" => {
                    let c: f32 = num(ln, key, val)?;
                    if !c.is_finite() || !(0.0..=1.0).contains(&c) {
                        return Err(err(ln, "confidence_threshold must be between 0.0 and 1.0"));
                    }
                    confidence_threshold = Some((ln, c));
                }
                "switch_cost" => {
                    let sc: f32 = num(ln, key, val)?;
                    if !sc.is_finite() || !(0.0..=MAX_UTILITY_WEIGHT).contains(&sc) {
                        return Err(err(
                            ln,
                            "switch_cost must be a number between 0 and 1000000",
                        ));
                    }
                    switch_cost = sc;
                }
                "role_switch_cost" | "target_switch_cost" | "target_keep_bonus" => {
                    let v: f32 = num(ln, key, val)?;
                    if !v.is_finite() || !(0.0..=MAX_UTILITY_WEIGHT).contains(&v) {
                        return Err(err(
                            ln,
                            format!("{key} must be a number between 0 and 1000000"),
                        ));
                    }
                    match key {
                        "role_switch_cost" => coord.role_switch_cost = v,
                        "target_switch_cost" => coord.target_switch_cost = v,
                        _ => coord.target_keep_bonus = v,
                    }
                }
                "target_min_commit" => {
                    coord.target_min_commit = val
                        .parse()
                        .ok()
                        .filter(|&p| p <= MAX_TIMING_PULSES)
                        .ok_or_else(|| {
                            err(
                                ln,
                                format!("target_min_commit must be a whole number of pulses, 0 to {MAX_TIMING_PULSES}"),
                            )
                        })?;
                }
                "safe_action" => safe_action_name = Some((ln, val.to_owned())),
                "interrupt_goal" => interrupt_goal_name = Some((ln, val.to_owned())),
                "goal_weight" => {
                    let gw: f32 = num(ln, key, val)?;
                    if !gw.is_finite() || !(0.0..=MAX_UTILITY_WEIGHT).contains(&gw) {
                        return Err(err(
                            ln,
                            "goal_weight must be a number between 0 and 1000000",
                        ));
                    }
                    goal_weight = gw;
                }
                "plan_bonus" => {
                    let pb: f32 = num(ln, key, val)?;
                    if !pb.is_finite() || !(0.0..=MAX_UTILITY_WEIGHT).contains(&pb) {
                        return Err(err(ln, "plan_bonus must be a number between 0 and 1000000"));
                    }
                    plan_bonus = pb;
                }
                "plan_len" => {
                    let n: u32 = val.parse().map_err(|_| {
                        err(
                            ln,
                            format!("plan_len must be a whole number from 1 to {PLAN_LEN}"),
                        )
                    })?;
                    if n == 0 || n as usize > PLAN_LEN {
                        return Err(err(
                            ln,
                            format!("plan_len must be a whole number from 1 to {PLAN_LEN}"),
                        ));
                    }
                    plan_len = n;
                }
                "survive_action" => survive_action_name = Some((ln, val.to_owned())),
                "facts" => {
                    let list: Vec<String> = val
                        .split(',')
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if list.is_empty() || list.len() > MAX_FACTS {
                        return Err(err(ln, format!("'facts =' lists 1 to {MAX_FACTS} names")));
                    }
                    if let Some(bad) = list.iter().find(|f| !plain_name(f)) {
                        return Err(err(
                            ln,
                            format!(
                                "fact name '{bad}' may only use letters, digits, '_', '-' and '.'"
                            ),
                        ));
                    }
                    for (i, f) in list.iter().enumerate() {
                        if list[..i].contains(f) {
                            return Err(err(ln, format!("fact '{f}' is listed twice")));
                        }
                    }
                    fact_names = list;
                    src.facts = ln;
                }
                "plan_nodes" => {
                    let n: u32 = val.parse().map_err(|_| {
                        err(
                            ln,
                            format!("plan_nodes must be a whole number from 1 to {MAX_PLAN_NODES}"),
                        )
                    })?;
                    if n == 0 || n > MAX_PLAN_NODES {
                        return Err(err(
                            ln,
                            format!("plan_nodes must be a whole number from 1 to {MAX_PLAN_NODES}"),
                        ));
                    }
                    plan_nodes = n;
                }
                "events" => {
                    let list: Vec<String> = val
                        .split(',')
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if list.is_empty() || list.len() > MAX_EVENTS {
                        return Err(err(ln, format!("'events =' lists 1 to {MAX_EVENTS} names")));
                    }
                    if let Some(bad) = list.iter().find(|f| !plain_name(f)) {
                        return Err(err(
                            ln,
                            format!(
                                "event name '{bad}' may only use letters, digits, '_', '-' and '.'"
                            ),
                        ));
                    }
                    for (i, f) in list.iter().enumerate() {
                        if list[..i].contains(f) {
                            return Err(err(ln, format!("event '{f}' is listed twice")));
                        }
                    }
                    event_names = list;
                }
                "target_features" => {
                    let list: Vec<String> = val
                        .split(',')
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if list.is_empty() || list.len() > MAX_TOTAL_TARGET_FEATURES {
                        return Err(err(
                            ln,
                            format!(
                                "'target_features =' lists 1 to {MAX_TOTAL_TARGET_FEATURES} names"
                            ),
                        ));
                    }
                    if let Some(bad) = list.iter().find(|f| !plain_name(f)) {
                        return Err(err(
                            ln,
                            format!("target feature name '{bad}' may only use letters, digits, '_', '-' and '.'"),
                        ));
                    }
                    for (i, f) in list.iter().enumerate() {
                        if list[..i].contains(f) {
                            return Err(err(ln, format!("target feature '{f}' is listed twice")));
                        }
                    }
                    target_names = list;
                    src.target_features = ln;
                }
                "features" => {
                    let list: Vec<String> = val
                        .split(',')
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if list.is_empty() {
                        return Err(err(ln, "'features =' lists no features"));
                    }
                    if let Some(bad) = list.iter().find(|f| !plain_name(f)) {
                        return Err(err(
                            ln,
                            format!(
                                "feature name '{bad}' may only use letters, digits, '_', '-' and '.' (separate names with commas)"
                            ),
                        ));
                    }
                    for (i, f) in list.iter().enumerate() {
                        if list[..i].contains(f) {
                            return Err(err(ln, format!("feature '{f}' is listed twice")));
                        }
                    }
                    feature_names = Some(list);
                    src.features = ln;
                }
                "style_count" => {
                    return Err(err(
                        ln,
                        "styles are named: 'styles = calm, aggressive' (the first is the default)",
                    ));
                }
                "styles" => {
                    let list: Vec<String> = val
                        .split(',')
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if list.is_empty() || list.len() > MAX_STYLES {
                        return Err(err(ln, format!("'styles =' lists 1 to {MAX_STYLES} names")));
                    }
                    if let Some(bad) = list.iter().find(|f| !plain_name(f)) {
                        return Err(err(
                            ln,
                            format!(
                                "style name '{bad}' may only use letters, digits, '_', '-' and '.'"
                            ),
                        ));
                    }
                    for (i, f) in list.iter().enumerate() {
                        if list[..i].contains(f) {
                            return Err(err(ln, format!("style '{f}' is listed twice")));
                        }
                    }
                    style_over = vec![Vec::new(); list.len() - 1];
                    style_names = Some((ln, list));
                }
                "interrupt_style" => interrupt_style_name = Some((ln, val.to_owned())),
                "modes" => {
                    let list: Vec<String> = val
                        .split(',')
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if list.is_empty() || list.len() > MAX_MODES {
                        return Err(err(ln, format!("'modes =' lists 1 to {MAX_MODES} names")));
                    }
                    if let Some(bad) = list.iter().find(|f| !plain_name(f)) {
                        return Err(err(
                            ln,
                            format!(
                                "mode name '{bad}' may only use letters, digits, '_', '-' and '.'"
                            ),
                        ));
                    }
                    for (i, f) in list.iter().enumerate() {
                        if list[..i].contains(f) {
                            return Err(err(ln, format!("mode '{f}' is listed twice")));
                        }
                    }
                    mode_defs = list.iter().map(|n| ModeDef::plain(n)).collect();
                    mode_legal_seen = vec![false; list.len()];
                    mode_stay_seen = vec![false; list.len()];
                    src.mode_blocks = vec![0; list.len()];
                    src.modes = ln;
                    mode_names = Some((ln, list));
                }
                "actions" => {
                    return Err(err(
                        ln,
                        "actions are declared with 'action <name>' blocks, not an 'actions =' list",
                    ));
                }
                _ => return Err(err(ln, format!("unknown setting '{key}'"))),
            }
        }

        let last = text.lines().count().max(1);
        let (_, bv) = brain_version.ok_or_else(|| err(last, "missing 'brain_version = N'"))?;
        let (_, sv) = schema_version.ok_or_else(|| err(last, "missing 'schema_version = N'"))?;
        let (_, ct) = confidence_threshold
            .ok_or_else(|| err(last, "missing 'confidence_threshold = 0.x'"))?;
        let feats = feature_names.ok_or_else(|| err(last, "missing 'features = a, b, c'"))?;
        if feats.len() > MAX_BRAIN_IO {
            return Err(err(last, format!("more than {MAX_BRAIN_IO} features")));
        }
        if actions.is_empty() {
            return Err(err(last, "the brain has no 'action <name>' blocks"));
        }
        if actions.len() > MAX_BRAIN_IO {
            return Err(err(last, format!("more than {MAX_BRAIN_IO} actions")));
        }
        let (safe_ln, safe_name) =
            safe_action_name.ok_or_else(|| err(last, "missing 'safe_action = <action>'"))?;
        let safe_id = actions
            .iter()
            .position(|(n, _, _)| *n == safe_name)
            .ok_or_else(|| {
                err(
                    safe_ln,
                    format!(
                        "safe_action '{safe_name}' is not an action{}",
                        did_you_mean(&safe_name, actions.iter().map(|(n, _, _)| n), "")
                    ),
                )
            })? as u32;
        let survive_id = match survive_action_name {
            Some((ln, ref name)) => {
                actions
                    .iter()
                    .position(|(n, _, _)| n == name)
                    .ok_or_else(|| {
                        let hint = did_you_mean(name, actions.iter().map(|(n, _, _)| n), "");
                        err(
                            ln,
                            format!("survive_action '{name}' is not an action{hint}"),
                        )
                    })? as u32
            }
            None => safe_id,
        };

        // Compile to one linear layer: W[F x A] (row = feature, column = action), b[A].
        // Every value was range-checked above, so `Brain::new` cannot fail on it.
        let f = feats.len() + curves.len();
        let a = actions.len();
        let mut weights = vec![0.0f32; f * a + a];
        for (o, (_, bias, terms)) in actions.iter().enumerate() {
            for &(k, wv) in terms {
                weights[k * a + o] = wv;
            }
            weights[f * a + o] = *bias;
        }
        let mut goal_defs = Vec::with_capacity(goals.len());
        let mut plan_goals = Vec::with_capacity(goals.len());
        let any_eff = plan_acts.iter().any(PlanAction::is_planner);
        for g in goals {
            match (g.auto, g.want) {
                (true, None) => {
                    return Err(err(
                        g.line,
                        format!(
                            "goal '{}' plans automatically: give it a 'want <facts>' line",
                            g.name
                        ),
                    ))
                }
                (false, Some((_, _, ln))) => {
                    return Err(err(
                        ln,
                        format!(
                            "goal '{}' wants facts: add 'plan auto' so the planner reaches them",
                            g.name
                        ),
                    ))
                }
                (true, Some(_)) if !any_eff => {
                    return Err(err(
                        g.line,
                        format!(
                            "goal '{}' plans automatically but no action has an 'eff' line",
                            g.name
                        ),
                    ))
                }
                _ => {}
            }
            if !fact_names.is_empty() {
                src.wants.push(g.want.map_or(0, |w| w.2));
                plan_goals.push(PlanGoal {
                    auto: g.auto,
                    want_on: g.want.map_or(0, |w| w.0),
                    want_off: g.want.map_or(0, |w| w.1),
                });
            }
            // An auto goal is done when its wants hold; `complete_at` is
            // optional there.
            let complete_at = match (g.complete_at, g.auto) {
                (Some(c), _) => c,
                (None, true) => MAX_UTILITY_WEIGHT,
                (None, false) => {
                    return Err(err(
                        g.line,
                        format!("goal '{}' needs a 'complete_at <progress>' line", g.name),
                    ))
                }
            };
            let mut weights = vec![0.0f32; f];
            for (k, w) in g.weights {
                weights[k] = w;
            }
            let mut advance = vec![0.0f32; a];
            for (o, v) in g.advance {
                advance[o] = v;
            }
            let mut target_weights = vec![0.0f32; target_names.len()];
            for (k, v) in g.targets {
                target_weights[k] = v;
            }
            let steps = g.plan.iter().take_while(|&&p| p != NO_ID).count();
            if steps > plan_len as usize {
                return Err(err(
                    g.line,
                    format!(
                        "goal '{}' plans {steps} steps but plan_len is {plan_len} (set `plan_len = {steps}`, at most {PLAN_LEN})",
                        g.name
                    ),
                ));
            }
            goal_defs.push(GoalDef {
                name: g.name,
                bias: g.bias,
                weights,
                advance,
                target_weights,
                plan: g.plan,
                complete_at,
                deadline: g.deadline,
            });
        }
        let interrupt_goal = match interrupt_goal_name {
            Some((ln, name)) => goal_defs
                .iter()
                .position(|g| g.name == name)
                .ok_or_else(|| {
                    let hint = did_you_mean(&name, goal_defs.iter().map(|g| &g.name), "");
                    err(ln, format!("interrupt_goal '{name}' is not a goal{hint}"))
                })? as u32,
            None => NO_ID,
        };
        let action_names: Vec<String> = actions.into_iter().map(|(n, _, _)| n).collect();

        let brain = Self::new_with_curves(
            bv,
            sv,
            min_abi.1,
            feats,
            curves,
            action_names,
            &[],
            weights,
            1,
            ct,
            safe_id,
        )?
        .with_switch_cost(switch_cost)?;
        let mut brain = brain.with_survive_and_waypoints(survive_id, waypoint_slots.1)?;
        let tf = target_names.len();
        let mut tw = vec![0.0f32; a * tf];
        for (ai, k, w) in target_terms {
            tw[ai * tf + k] = w;
        }
        brain.target_feature_names = target_names;
        brain.target_weights = tw;
        brain.goals = goal_defs;
        brain.interrupt_goal = interrupt_goal;
        brain.goal_weight = goal_weight;
        brain.plan_bonus = plan_bonus;
        brain.plan_len = plan_len;
        let mut vs = vec![None; a];
        for (ai, v) in verb_switch {
            vs[ai] = Some(v);
        }
        let mut vk = vec![0.0f32; a];
        for (ai, v) in verb_keep {
            vk[ai] = v;
        }
        let mut mc = vec![0u32; a];
        for (ai, p) in verb_commit {
            mc[ai] = p;
        }
        let mut cd = vec![0u32; a];
        for (ai, p) in verb_cool {
            cd[ai] = p;
        }
        let mut brain = brain
            .with_verb_rules(vs, vk, considers)
            .and_then(|b| b.with_verb_timing(mc, cd, target_curve_lines))
            .and_then(|b| b.with_memory(event_names, remember_lines))
            .and_then(|b| b.with_variety(variety))
            .map_err(|e| err(last, format!("{e}")))?;
        if let Some((_, names)) = style_names {
            // Each further style is the default's slice with its overrides applied.
            let base_w = brain.weights.clone();
            let base_tw = brain.target_weights.clone();
            let mut sw = Vec::with_capacity((names.len() - 1) * base_w.len());
            let mut stw = Vec::with_capacity((names.len() - 1) * base_tw.len());
            for over in &style_over {
                let mut w = base_w.clone();
                let mut t = base_tw.clone();
                for &(ai, kind, idx, val) in over {
                    match kind {
                        0 => w[idx * a + ai] = val,
                        1 => w[f * a + ai] = val,
                        _ => t[ai * tf + idx] = val,
                    }
                }
                sw.extend_from_slice(&w);
                stw.extend_from_slice(&t);
            }
            let interrupt_style =
                match interrupt_style_name {
                    Some((ln, name)) => names.iter().position(|n| *n == name).ok_or_else(|| {
                        err(ln, format!("interrupt_style '{name}' is not a style"))
                    })? as u32,
                    None => NO_ID,
                };
            brain = brain
                .with_styles(names, interrupt_style, sw, stw)
                .map_err(|e| err(last, format!("{e}")))?;
        } else if let Some((ln, _)) = interrupt_style_name {
            return Err(err(ln, "interrupt_style needs 'styles = ...'"));
        }
        if let (Scoring::Utility, Some((ln, _))) = (scoring, temperature) {
            return Err(err(ln, "temperature needs 'scoring = considerations'"));
        }
        let brain = brain
            .with_scoring(scoring, temperature.map_or(0.0, |t| t.1))
            .map_err(|e| err(last, format!("{e}")))?;
        // Squad lines: per-action entries, then the roles' prefer features.
        let mut coord = Coordination {
            needs_token: vec![NO_ID; a],
            token_priority: vec![NO_ID; a],
            only_roles: vec![0; a],
            ..coord
        };
        for (ai, p) in verb_token {
            coord.needs_token[ai] = p;
        }
        for (ai, f) in verb_token_prio {
            if coord.needs_token[ai] == NO_ID {
                return Err(err(
                    last,
                    format!(
                        "action '{}' has token_priority but no needs_token line",
                        brain.action_names[ai]
                    ),
                ));
            }
            coord.token_priority[ai] = f;
        }
        for (ai, m) in verb_only {
            coord.only_roles[ai] = m;
        }
        for (role, pf) in coord.roles.iter_mut().zip(role_prefer) {
            if let Some((ln, fname)) = pf {
                role.prefer = brain
                    .feature_names
                    .iter()
                    .position(|f| *f == fname)
                    .ok_or_else(|| {
                        let hint = did_you_mean(&fname, &brain.feature_names, "");
                        err(
                            ln,
                            format!("unknown feature '{fname}' after 'prefer'{hint}"),
                        )
                    })? as u32;
            }
        }
        let brain = brain
            .with_coordination(coord)
            .map_err(|e| err(last, format!("{e}")))?;
        let brain = if mode_names.is_some() {
            brain
                .with_modes(Modes {
                    modes: mode_defs,
                    transitions,
                })
                .map_err(|e| err(last, format!("{e}")))?
        } else {
            brain
        };
        let mut brain = if fact_names.is_empty() {
            if plan_nodes != DEFAULT_PLAN_NODES {
                return Err(err(last, "plan_nodes needs 'facts = ...'"));
            }
            brain
        } else {
            if plan_acts.iter().filter(|p| p.is_planner()).count() > crate::plan::MAX_PLAN_ACTIONS {
                return Err(err(last, "more than 64 actions with an 'eff' line"));
            }
            src.pre = plan_seen.iter().map(|p| p.0).collect();
            brain
                .with_planner(PlanDef {
                    facts: fact_names,
                    actions: plan_acts,
                    cost_terms,
                    goals: plan_goals,
                    max_nodes: plan_nodes,
                })
                .map_err(|e| err(last, format!("{e}")))?
        };
        let mut ranges = vec![None; brain.feature_names.len()];
        let mut target_ranges = vec![None; brain.target_feature_names.len()];
        for (_, target, name, lo, hi) in range_lines {
            let (names, out) = if target {
                (&brain.target_feature_names, &mut target_ranges)
            } else {
                (&brain.feature_names, &mut ranges)
            };
            if let Some(i) = names.iter().position(|n| *n == name) {
                out[i] = Some((lo, hi));
            }
        }
        brain.annotations = Annotations {
            ranges,
            target_ranges,
            lines: src,
            labels: Vec::new(),
            source_map: SourceMap::default(),
        };
        Ok(brain)
    }

    /// Plain-error checker for a text brain buffer.
    pub fn check_text(text: &str) -> Result<()> {
        Self::from_text(text).map(|_| ())
    }

    /// Load a readable utility brain from a text file at `path`.
    ///
    /// A binary `UAEBRN01` blob is refused here: the plug-and-play file is the
    /// text a stranger can edit. Binary brains remain available in memory
    /// through [`Brain::from_bytes`] (for example the output of an offline job
    /// that is installed later through hot-swap).
    pub fn load_path(path: &std::path::Path) -> Result<Self> {
        // A regular file of at most MAX_BRAIN_TEXT_BYTES: not a device or pipe.
        let bytes = crate::compose::read_text_file(path)
            .map_err(|(kind, reason)| CoreError::file("brain file", path, kind, reason))?;
        if bytes.starts_with(&BRAIN_MAGIC.to_le_bytes()) {
            return Err(CoreError::InvalidBrain(
                "binary brain blob refused: ship a readable text brain file",
            ));
        }
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| CoreError::InvalidBrain("brain file is not valid UTF-8 text"))?;
        let dir = path.parent().map(|d| {
            if d.as_os_str().is_empty() {
                Path::new(".")
            } else {
                d
            }
        });
        let top = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        Self::from_composed(crate::compose::compose(text, dir)?, &top)
    }

    /// Validate a brain file on disk without replacing any live state.
    pub fn check_path(path: &std::path::Path) -> Result<()> {
        Self::load_path(path).map(|_| ())
    }

    /// Serialize this [`Brain`] to the self-contained binary brain file format.
    ///
    /// Emits format 19 when `target_features` has at most 4 names (preserving
    /// 1.0 compatibility) and format 20 when it declares 5 to 16 names.
    pub fn to_bytes(&self) -> Vec<u8> {
        let fmt = if self.target_feature_names.len() > MAX_TARGET_FEATURES {
            EXTRA_TARGET_FORMAT
        } else {
            SOURCE_MAP_FORMAT
        };
        self.encode(fmt, Some(&self.annotations.source_map))
    }

    /// The source map: where each action, term, veto and curve is in the
    /// text (empty for a brain built in code or loaded from format 18 or
    /// older).
    pub fn source_map(&self) -> &SourceMap {
        &self.annotations.source_map
    }

    /// The brain hash (EKIT-BRAINHASH v1): SHA-256 of the 18 bytes
    /// `EKIT-BRAINHASH v1\0` then the brain's format-19 binary form with an
    /// empty source map. The binary form holds what decides (names, weights,
    /// curves, rules, in the order the engine reads them) and nothing a
    /// text editor adds: comments, blank lines, spacing, the order of an
    /// action's `feature` lines, `range` lines and where lines are all hash
    /// alike, while a change that can change a decision (a weight, a curve,
    /// the order of `consider` lines or of the curve columns, a name) gives
    /// another hash. Two machines with the same brain hash run the same
    /// brain. See `spec/brain-v1.md`.
    ///
    /// The format number in the hashed bytes is always 19
    /// ([`BRAIN_HASH_FORMAT`]), whatever [`BRAIN_FORMAT_VERSION`] is: a
    /// format bump alone does not change any brain's hash.
    pub fn brain_hash(&self) -> [u8; 32] {
        let mut h = crate::sha256::Sha256::new();
        h.update(b"EKIT-BRAINHASH v1\0");
        h.update(&self.encode(BRAIN_HASH_FORMAT, None));
        h.finish()
    }

    /// Rule `rule_id` of this brain's source map, only if this brain's
    /// [`Brain::brain_hash`] is `expected_hash`: the safe way for a tool to
    /// resolve a rule id it got from somewhere else (a replay, a desync
    /// report, another process). Rule ids are positional ([`rule_id`]):
    /// against another brain the same id can name another rule. `None` when
    /// the hash differs or the brain has no such rule. Computes the hash
    /// (allocates); not for the tick path.
    pub fn rule_for_hash(&self, expected_hash: &[u8; 32], rule_id: u32) -> Option<Rule> {
        (self.brain_hash() == *expected_hash)
            .then(|| self.source_map().rule(rule_id).copied())
            .flatten()
    }

    /// The binary form with `map` (or an empty source map), with format
    /// number `format` in its header.
    fn encode(&self, format: u32, map: Option<&SourceMap>) -> Vec<u8> {
        let mut out = Vec::with_capacity(128 + self.weights.len() * 4);
        out.extend_from_slice(&BRAIN_MAGIC.to_le_bytes());
        out.extend_from_slice(&format.to_le_bytes());
        out.extend_from_slice(&self.brain_version.to_le_bytes());
        out.extend_from_slice(&self.schema_version.to_le_bytes());
        out.extend_from_slice(&self.min_abi.to_le_bytes());
        out.extend_from_slice(&(self.feature_names.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.action_names.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.layer_out_dims.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.style_count.to_le_bytes());
        out.extend_from_slice(&self.waypoint_slots.to_le_bytes());
        out.extend_from_slice(&self.confidence_threshold.to_bits().to_le_bytes());
        out.extend_from_slice(&self.safe_action_id.to_le_bytes());
        out.extend_from_slice(&self.survive_action_id.to_le_bytes());
        out.extend_from_slice(&self.switch_cost.to_bits().to_le_bytes());
        out.extend_from_slice(&(self.target_feature_names.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.goals.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.interrupt_goal.to_le_bytes());
        out.extend_from_slice(&self.goal_weight.to_bits().to_le_bytes());
        out.extend_from_slice(&self.plan_bonus.to_bits().to_le_bytes());
        out.extend_from_slice(&self.plan_len.to_le_bytes());
        out.extend_from_slice(&(self.curves.len() as u32).to_le_bytes());

        for name in &self.feature_names {
            let b = name.as_bytes();
            out.extend_from_slice(&(b.len() as u16).to_le_bytes());
            out.extend_from_slice(b);
        }
        for name in &self.action_names {
            let b = name.as_bytes();
            out.extend_from_slice(&(b.len() as u16).to_le_bytes());
            out.extend_from_slice(b);
        }
        for name in &self.target_feature_names {
            let b = name.as_bytes();
            out.extend_from_slice(&(b.len() as u16).to_le_bytes());
            out.extend_from_slice(b);
        }
        for c in &self.curves {
            out.extend_from_slice(&c.feature.to_le_bytes());
            match &c.kind {
                Some(k) => k.encode(&mut out),
                None => {
                    out.extend_from_slice(&NO_CURVE_TAG.to_le_bytes());
                    out.extend_from_slice(&0u32.to_le_bytes());
                }
            }
            out.extend_from_slice(&c.times.unwrap_or(NO_ID).to_le_bytes());
        }
        for &dim in &self.layer_out_dims {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        for &w in &self.target_weights {
            out.extend_from_slice(&w.to_bits().to_le_bytes());
        }
        for g in &self.goals {
            let b = g.name.as_bytes();
            out.extend_from_slice(&(b.len() as u16).to_le_bytes());
            out.extend_from_slice(b);
            out.extend_from_slice(&g.bias.to_bits().to_le_bytes());
            for &w in g.weights.iter().chain(&g.advance).chain(&g.target_weights) {
                out.extend_from_slice(&w.to_bits().to_le_bytes());
            }
            for &p in &g.plan {
                out.extend_from_slice(&p.to_le_bytes());
            }
            out.extend_from_slice(&g.complete_at.to_bits().to_le_bytes());
            out.extend_from_slice(&g.deadline.to_le_bytes());
        }
        for o in 0..self.action_names.len() {
            let v = self.verb_switch_cost[o];
            out.extend_from_slice(&u32::from(v.is_some()).to_le_bytes());
            out.extend_from_slice(&v.unwrap_or(0.0).to_bits().to_le_bytes());
            out.extend_from_slice(&self.keep_bonus[o].to_bits().to_le_bytes());
        }
        out.extend_from_slice(&(self.considers.len() as u32).to_le_bytes());
        for c in &self.considers {
            out.extend_from_slice(&c.action.to_le_bytes());
            out.extend_from_slice(&c.feature.to_le_bytes());
            c.kind.encode(&mut out);
        }
        for o in 0..self.action_names.len() {
            out.extend_from_slice(&self.min_commit[o].to_le_bytes());
            out.extend_from_slice(&self.cooldown[o].to_le_bytes());
        }
        out.extend_from_slice(&(self.target_curves.len() as u32).to_le_bytes());
        for c in &self.target_curves {
            out.extend_from_slice(&c.action.to_le_bytes());
            out.extend_from_slice(&c.target_feature.to_le_bytes());
            c.kind.encode(&mut out);
        }
        out.extend_from_slice(&(self.event_names.len() as u32).to_le_bytes());
        for name in &self.event_names {
            let b = name.as_bytes();
            out.extend_from_slice(&(b.len() as u16).to_le_bytes());
            out.extend_from_slice(b);
        }
        out.extend_from_slice(&(self.remembers.len() as u32).to_le_bytes());
        for m in &self.remembers {
            out.extend_from_slice(&m.action.to_le_bytes());
            out.extend_from_slice(&m.event.to_le_bytes());
            out.extend_from_slice(&m.weight.to_bits().to_le_bytes());
            out.extend_from_slice(&u32::from(m.fade).to_le_bytes());
        }
        out.extend_from_slice(&self.variety.to_le_bytes());
        let scoring_tag: u32 = match self.scoring {
            Scoring::Utility => 0,
            Scoring::Considerations => 1,
        };
        out.extend_from_slice(&scoring_tag.to_le_bytes());
        out.extend_from_slice(&self.temperature.to_bits().to_le_bytes());
        // Format 15: modes and transitions.
        out.extend_from_slice(&(self.modes.modes.len() as u32).to_le_bytes());
        for m in &self.modes.modes {
            let b = m.name.as_bytes();
            out.extend_from_slice(&(b.len() as u16).to_le_bytes());
            out.extend_from_slice(b);
            out.extend_from_slice(&m.min_stay.to_le_bytes());
            out.extend_from_slice(&m.style.to_le_bytes());
            out.extend_from_slice(&u32::from(m.legal.is_some()).to_le_bytes());
            if let Some(l) = &m.legal {
                for &x in l {
                    out.extend_from_slice(&u32::from(x).to_le_bytes());
                }
            }
            out.extend_from_slice(&(m.bias.len() as u32).to_le_bytes());
            for &(v, w) in &m.bias {
                out.extend_from_slice(&v.to_le_bytes());
                out.extend_from_slice(&w.to_bits().to_le_bytes());
            }
        }
        out.extend_from_slice(&(self.modes.transitions.len() as u32).to_le_bytes());
        for t in &self.modes.transitions {
            out.extend_from_slice(&t.from.to_le_bytes());
            out.extend_from_slice(&t.to.to_le_bytes());
            out.extend_from_slice(&t.after.to_le_bytes());
            out.extend_from_slice(&(t.when.len() as u32).to_le_bytes());
            for c in &t.when {
                let (kind, feature, op, value) = match *c {
                    Condition::Feature { feature, op, value } => (0u32, feature, op.tag(), value),
                    Condition::Interrupt(true) => (1, 0, 0, 0.0),
                    Condition::Interrupt(false) => (2, 0, 0, 0.0),
                };
                out.extend_from_slice(&kind.to_le_bytes());
                out.extend_from_slice(&feature.to_le_bytes());
                out.extend_from_slice(&op.to_le_bytes());
                out.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
        // Format 16: the squad lines.
        self.coord.encode(&mut out);
        // Format 17: schedule, needs and orders.
        self.routine.write(&mut out);
        // Format 18: the planner.
        let pl = &self.planner;
        out.extend_from_slice(&(pl.facts.len() as u32).to_le_bytes());
        for name in &pl.facts {
            let b = name.as_bytes();
            out.extend_from_slice(&(b.len() as u16).to_le_bytes());
            out.extend_from_slice(b);
        }
        out.extend_from_slice(&pl.max_nodes.to_le_bytes());
        if !pl.facts.is_empty() {
            for a in &pl.actions {
                for w in [a.pre_on, a.pre_off, a.eff_on, a.eff_off] {
                    out.extend_from_slice(&w.to_le_bytes());
                }
                out.extend_from_slice(&a.cost.to_bits().to_le_bytes());
            }
            out.extend_from_slice(&(pl.cost_terms.len() as u32).to_le_bytes());
            for t in &pl.cost_terms {
                out.extend_from_slice(&t.action.to_le_bytes());
                out.extend_from_slice(&t.input.to_le_bytes());
                out.extend_from_slice(&t.weight.to_bits().to_le_bytes());
            }
            for g in &pl.goals {
                out.extend_from_slice(&u32::from(g.auto).to_le_bytes());
                out.extend_from_slice(&g.want_on.to_le_bytes());
                out.extend_from_slice(&g.want_off.to_le_bytes());
            }
        }
        // Format 19: the source map.
        let empty = SourceMap::default();
        let map = map.unwrap_or(&empty);
        out.extend_from_slice(&(map.files.len() as u32).to_le_bytes());
        for f in &map.files {
            let mut n = f.len().min(MAX_NAME_BYTES);
            while !f.is_char_boundary(n) {
                n -= 1;
            }
            out.extend_from_slice(&(n as u32).to_le_bytes());
            out.extend_from_slice(&f.as_bytes()[..n]);
            // Padded to 4 bytes: the section keeps the file 4-byte aligned.
            out.resize(out.len() + (4 - n % 4) % 4, 0);
        }
        out.extend_from_slice(&(map.rules.len() as u32).to_le_bytes());
        for r in &map.rules {
            for w in [r.id, r.file, r.line, r.column] {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        for name in &self.style_names {
            let b = name.as_bytes();
            out.extend_from_slice(&(b.len() as u16).to_le_bytes());
            out.extend_from_slice(b);
        }
        out.extend_from_slice(&self.interrupt_style.to_le_bytes());
        for &w in &self.style_target_weights {
            out.extend_from_slice(&w.to_bits().to_le_bytes());
        }
        for &w in self.weights.iter().chain(&self.style_weights) {
            out.extend_from_slice(&w.to_bits().to_le_bytes());
        }
        out
    }

    /// Parse and validate a [`Brain`] from a binary brain file buffer.
    ///
    /// Rejects truncated, trailing, or malformed bytes cleanly without panicking.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        let mut r = ByteReader { buf, pos: 0 };
        let magic = r.read_u64()?;
        if magic != BRAIN_MAGIC {
            return Err(CoreError::InvalidBrain("bad brain file magic"));
        }
        let fmt_ver = r.read_u32()?;
        // Formats 9 (no min_commit / cooldown / target curves) and 10 (no
        // events / remember lines) are still read, so replays recorded with
        // them still load.
        if !(9..=BRAIN_FORMAT_VERSION).contains(&fmt_ver) {
            return Err(CoreError::InvalidBrain("unsupported brain format version"));
        }
        let brain_version = r.read_u32()?;
        let schema_version = r.read_u32()?;
        let min_abi = r.read_u32()?;
        let n_features = r.read_u32()? as usize;
        let n_actions = r.read_u32()? as usize;
        let n_layers = r.read_u32()? as usize;
        let style_count = r.read_u32()?;
        let waypoint_slots = r.read_u32()?;
        let confidence_threshold = f32::from_bits(r.read_u32()?);
        let safe_action_id = r.read_u32()?;
        let survive_action_id = r.read_u32()?;
        let switch_cost = f32::from_bits(r.read_u32()?);
        let n_target = r.read_u32()? as usize;
        let n_goals = r.read_u32()? as usize;
        let interrupt_goal = r.read_u32()?;
        let goal_weight = f32::from_bits(r.read_u32()?);
        let plan_bonus = f32::from_bits(r.read_u32()?);
        let plan_len = r.read_u32()?;
        let n_curves = r.read_u32()? as usize;

        let in_range = |v: f32| v.is_finite() && (0.0..=MAX_UTILITY_WEIGHT).contains(&v);
        if n_goals > MAX_GOALS
            || !in_range(goal_weight)
            || !in_range(plan_bonus)
            || plan_len == 0
            || plan_len as usize > PLAN_LEN
            || (interrupt_goal != NO_ID && interrupt_goal as usize >= n_goals)
        {
            return Err(CoreError::InvalidBrain("goal settings out of range"));
        }
        let max_tf = if fmt_ver >= EXTRA_TARGET_FORMAT {
            MAX_TOTAL_TARGET_FEATURES
        } else {
            MAX_TARGET_FEATURES
        };
        if n_target > max_tf {
            return Err(CoreError::InvalidBrain("target_feature_count out of range"));
        }
        if n_features == 0 || n_features > MAX_BRAIN_IO {
            return Err(CoreError::InvalidBrain("feature_count out of range"));
        }
        if n_curves > MAX_CURVES || n_features + n_curves > MAX_BRAIN_IO {
            return Err(CoreError::InvalidBrain("curve count out of range"));
        }
        if n_actions == 0 || n_actions > MAX_BRAIN_IO {
            return Err(CoreError::InvalidBrain("action_count out of range"));
        }
        if n_layers == 0 || n_layers > MAX_BRAIN_LAYERS {
            return Err(CoreError::InvalidBrain("num_layers out of range"));
        }

        let mut feature_names = Vec::with_capacity(n_features);
        for _ in 0..n_features {
            feature_names.push(r.read_name()?);
        }
        let mut action_names = Vec::with_capacity(n_actions);
        for _ in 0..n_actions {
            action_names.push(r.read_name()?);
        }
        let mut target_names: Vec<String> = Vec::with_capacity(n_target);
        for _ in 0..n_target {
            let name = r.read_name()?;
            if !plain_name(&name) || target_names.contains(&name) {
                return Err(CoreError::InvalidBrain(
                    "invalid or repeated target feature name",
                ));
            }
            target_names.push(name);
        }

        let mut curves: Vec<Curve> = Vec::with_capacity(n_curves);
        for _ in 0..n_curves {
            let feature = r.read_u32()?;
            let tag = r.read_u32()?;
            let n = r.read_u32()? as usize;
            if n > 2 * MAX_CURVE_POINTS {
                return Err(CoreError::InvalidBrain("malformed curve"));
            }
            let mut params = Vec::with_capacity(n);
            for _ in 0..n {
                params.push(f32::from_bits(r.read_u32()?));
            }
            let kind = if fmt_ver >= 13 && tag == NO_CURVE_TAG && params.is_empty() {
                None
            } else {
                Some(CurveKind::decode(tag, &params)?)
            };
            let times = if fmt_ver >= 13 {
                Some(r.read_u32()?).filter(|&t| t != NO_ID)
            } else {
                None
            };
            curves.push(Curve {
                feature,
                kind,
                times,
            });
        }
        let n_inputs = n_features + n_curves;
        let mut layer_out_dims = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layer_out_dims.push(r.read_u32()?);
        }
        if *layer_out_dims.last().unwrap_or(&0) != n_actions as u32 {
            return Err(CoreError::InvalidBrain(
                "final layer output dim must equal action_count",
            ));
        }

        let mut target_weights = Vec::with_capacity(n_actions * n_target);
        for _ in 0..n_actions * n_target {
            let w = f32::from_bits(r.read_u32()?);
            if !w.is_finite() || w.abs() > MAX_UTILITY_WEIGHT {
                return Err(CoreError::InvalidBrain("target weight out of range"));
            }
            target_weights.push(w);
        }

        let utility_ok = |v: f32| v.is_finite() && v.abs() <= MAX_UTILITY_WEIGHT;
        let mut goals: Vec<GoalDef> = Vec::with_capacity(n_goals);
        for _ in 0..n_goals {
            let name = r.read_name()?;
            if !plain_name(&name) || goals.iter().any(|g| g.name == name) {
                return Err(CoreError::InvalidBrain("invalid or repeated goal name"));
            }
            let bias = f32::from_bits(r.read_u32()?);
            let mut weights = Vec::with_capacity(n_inputs);
            for _ in 0..n_inputs {
                weights.push(f32::from_bits(r.read_u32()?));
            }
            let mut advance = Vec::with_capacity(n_actions);
            for _ in 0..n_actions {
                advance.push(f32::from_bits(r.read_u32()?));
            }
            let mut target_weights = Vec::with_capacity(n_target);
            for _ in 0..n_target {
                target_weights.push(f32::from_bits(r.read_u32()?));
            }
            let mut plan = [NO_ID; PLAN_LEN];
            for p in plan.iter_mut() {
                *p = r.read_u32()?;
            }
            let complete_at = f32::from_bits(r.read_u32()?);
            let deadline = r.read_u32()?;
            let steps = plan.iter().take_while(|&&p| p != NO_ID).count();
            if !utility_ok(bias)
                || !weights
                    .iter()
                    .chain(&advance)
                    .chain(&target_weights)
                    .all(|&v| utility_ok(v))
                || plan[..steps].iter().any(|&p| p as usize >= n_actions)
                || plan[steps..].iter().any(|&p| p != NO_ID)
                || !complete_at.is_finite()
                || complete_at <= 0.0
                || complete_at > MAX_UTILITY_WEIGHT
            {
                return Err(CoreError::InvalidBrain("goal out of range"));
            }
            goals.push(GoalDef {
                name,
                bias,
                weights,
                advance,
                target_weights,
                plan,
                complete_at,
                deadline,
            });
        }

        let mut verb_switch = Vec::with_capacity(n_actions);
        let mut keep = Vec::with_capacity(n_actions);
        for _ in 0..n_actions {
            let has = r.read_u32()?;
            let v = f32::from_bits(r.read_u32()?);
            verb_switch.push(match has {
                0 => None,
                1 => Some(v),
                _ => return Err(CoreError::InvalidBrain("bad per-action switch_cost flag")),
            });
            keep.push(f32::from_bits(r.read_u32()?));
        }
        let n_considers = r.read_u32()? as usize;
        if n_considers > MAX_CONSIDERS {
            return Err(CoreError::InvalidBrain("too many consider lines"));
        }
        let mut considers = Vec::with_capacity(n_considers);
        for _ in 0..n_considers {
            let action = r.read_u32()?;
            let feature = r.read_u32()?;
            let tag = r.read_u32()?;
            let n = r.read_u32()? as usize;
            if n > 2 * MAX_CURVE_POINTS {
                return Err(CoreError::InvalidBrain("malformed consider curve"));
            }
            let mut params = Vec::with_capacity(n);
            for _ in 0..n {
                params.push(f32::from_bits(r.read_u32()?));
            }
            considers.push(Consider {
                action,
                feature,
                kind: CurveKind::decode(tag, &params)?,
            });
        }
        let mut min_commit = vec![0u32; n_actions];
        let mut cooldown = vec![0u32; n_actions];
        if fmt_ver >= 10 {
            for o in 0..n_actions {
                min_commit[o] = r.read_u32()?;
                cooldown[o] = r.read_u32()?;
            }
        }
        let n_tcurves = if fmt_ver >= 10 {
            r.read_u32()? as usize
        } else {
            0
        };
        if n_tcurves > n_actions.saturating_mul(n_target) {
            return Err(CoreError::InvalidBrain("too many target curves"));
        }
        let mut target_curves = Vec::with_capacity(n_tcurves);
        for _ in 0..n_tcurves {
            let action = r.read_u32()?;
            let target_feature = r.read_u32()?;
            let tag = r.read_u32()?;
            let n = r.read_u32()? as usize;
            if n > 2 * MAX_CURVE_POINTS {
                return Err(CoreError::InvalidBrain("malformed target curve"));
            }
            let mut params = Vec::with_capacity(n);
            for _ in 0..n {
                params.push(f32::from_bits(r.read_u32()?));
            }
            target_curves.push(TargetCurve {
                action,
                target_feature,
                kind: CurveKind::decode(tag, &params)?,
            });
        }
        let mut event_names = Vec::new();
        let mut remembers = Vec::new();
        if fmt_ver >= 11 {
            let n = r.read_u32()? as usize;
            if n > MAX_EVENTS {
                return Err(CoreError::InvalidBrain("too many events"));
            }
            for _ in 0..n {
                event_names.push(r.read_name()?);
            }
            let n = r.read_u32()? as usize;
            if n > MAX_REMEMBERS {
                return Err(CoreError::InvalidBrain("too many remember lines"));
            }
            for _ in 0..n {
                let action = r.read_u32()?;
                let event = r.read_u32()?;
                let weight = f32::from_bits(r.read_u32()?);
                let fade = match r.read_u32()? {
                    0 => false,
                    1 => true,
                    _ => return Err(CoreError::InvalidBrain("bad remember fade flag")),
                };
                remembers.push(Remember {
                    action,
                    event,
                    weight,
                    fade,
                });
            }
        }
        let variety = if fmt_ver >= 12 { r.read_u32()? } else { 1 };
        // Format 14: the scoring mode and temperature (older: utility).
        let (scoring, temperature) = if fmt_ver >= 14 {
            let s = match r.read_u32()? {
                0 => Scoring::Utility,
                1 => Scoring::Considerations,
                _ => return Err(CoreError::InvalidBrain("unknown scoring mode")),
            };
            (s, f32::from_bits(r.read_u32()?))
        } else {
            (Scoring::Utility, 0.0)
        };
        // Format 15: modes (older: none).
        let mut modes = Modes::default();
        if fmt_ver >= 15 {
            let bad = CoreError::InvalidBrain;
            let n = r.read_u32()? as usize;
            if n > MAX_MODES {
                return Err(bad("too many modes"));
            }
            for _ in 0..n {
                let name = r.read_name()?;
                let min_stay = r.read_u32()?;
                let style = r.read_u32()?;
                let legal = match r.read_u32()? {
                    0 => None,
                    1 => {
                        let mut l = Vec::with_capacity(n_actions);
                        for _ in 0..n_actions {
                            l.push(match r.read_u32()? {
                                0 => false,
                                1 => true,
                                _ => return Err(bad("bad mode legal flag")),
                            });
                        }
                        Some(l)
                    }
                    _ => return Err(bad("bad mode legal flag")),
                };
                let nb = r.read_u32()? as usize;
                if nb > n_actions {
                    return Err(bad("too many mode bias lines"));
                }
                let mut bias = Vec::with_capacity(nb);
                for _ in 0..nb {
                    let v = r.read_u32()?;
                    bias.push((v, f32::from_bits(r.read_u32()?)));
                }
                modes.modes.push(ModeDef {
                    name,
                    legal,
                    style,
                    bias,
                    min_stay,
                });
            }
            let nt = r.read_u32()? as usize;
            if nt > MAX_TRANSITIONS {
                return Err(bad("too many transitions"));
            }
            for _ in 0..nt {
                let from = r.read_u32()?;
                let to = r.read_u32()?;
                let after = r.read_u32()?;
                let nc = r.read_u32()? as usize;
                if nc > MAX_CONDITIONS {
                    return Err(bad("too many transition conditions"));
                }
                let mut when = Vec::with_capacity(nc);
                for _ in 0..nc {
                    let kind = r.read_u32()?;
                    let feature = r.read_u32()?;
                    let op = r.read_u32()?;
                    let value = f32::from_bits(r.read_u32()?);
                    when.push(match kind {
                        0 => Condition::Feature {
                            feature,
                            op: CmpOp::from_tag(op).ok_or(bad("bad transition operator"))?,
                            value,
                        },
                        1 => Condition::Interrupt(true),
                        2 => Condition::Interrupt(false),
                        _ => return Err(bad("bad transition condition")),
                    });
                }
                modes.transitions.push(Transition {
                    from,
                    to,
                    when,
                    after,
                });
            }
        }
        // Format 16: the squad lines (older: none).
        let coord = if fmt_ver >= COORD_FORMAT {
            Coordination::decode(&mut r, n_actions)?
        } else {
            Coordination::empty(n_actions)
        };
        // Format 17: schedule, needs and orders (older: none).
        let routine = if fmt_ver >= ROUTINE_FORMAT {
            crate::routine::Routine::read(&mut r, n_actions)?
        } else {
            crate::routine::Routine::default()
        };
        // Format 18: the planner (older: none).
        let mut planner = PlanDef::default();
        if fmt_ver >= PLAN_FORMAT {
            let bad = CoreError::InvalidBrain;
            let nf = r.read_u32()? as usize;
            if nf > MAX_FACTS {
                return Err(bad("too many facts"));
            }
            for _ in 0..nf {
                planner.facts.push(r.read_name()?);
            }
            planner.max_nodes = r.read_u32()?;
            if nf > 0 {
                for _ in 0..n_actions {
                    let pre_on = r.read_u64()?;
                    let pre_off = r.read_u64()?;
                    let eff_on = r.read_u64()?;
                    let eff_off = r.read_u64()?;
                    let cost = f32::from_bits(r.read_u32()?);
                    planner.actions.push(PlanAction {
                        pre_on,
                        pre_off,
                        eff_on,
                        eff_off,
                        cost,
                    });
                }
                let nt = r.read_u32()? as usize;
                if nt > crate::plan::MAX_COST_TERMS {
                    return Err(bad("too many cost_feature lines"));
                }
                for _ in 0..nt {
                    let action = r.read_u32()?;
                    let input = r.read_u32()?;
                    let weight = f32::from_bits(r.read_u32()?);
                    planner.cost_terms.push(CostTerm {
                        action,
                        input,
                        weight,
                    });
                }
                for _ in 0..n_goals {
                    let auto = match r.read_u32()? {
                        0 => false,
                        1 => true,
                        _ => return Err(bad("bad plan auto flag")),
                    };
                    let want_on = r.read_u64()?;
                    let want_off = r.read_u64()?;
                    planner.goals.push(PlanGoal {
                        auto,
                        want_on,
                        want_off,
                    });
                }
            }
        }
        let mut source_map = SourceMap::default();
        if fmt_ver >= SOURCE_MAP_FORMAT {
            let bad = CoreError::InvalidBrain;
            let nf = r.read_u32()? as usize;
            if nf > MAX_SOURCE_FILES {
                return Err(bad("too many source files"));
            }
            for _ in 0..nf {
                let len = r.read_u32()? as usize;
                if len > MAX_NAME_BYTES {
                    return Err(bad("source file name too long"));
                }
                let b = r.take(len)?;
                let name =
                    std::str::from_utf8(b).map_err(|_| bad("invalid UTF-8 source file name"))?;
                source_map.files.push(name.to_owned());
                if r.take((4 - len % 4) % 4)?.iter().any(|&p| p != 0) {
                    return Err(bad("source file name padding is not 0"));
                }
            }
            let nr = r.read_u32()? as usize;
            if nr > MAX_SOURCE_RULES || nr > r.remaining() / 16 {
                return Err(bad("too many source map rules"));
            }
            let mut last = 0u32;
            for _ in 0..nr {
                let rule = Rule {
                    id: r.read_u32()?,
                    file: r.read_u32()?,
                    line: r.read_u32()?,
                    column: r.read_u32()?,
                };
                let (kind, a, b) = rule_parts(rule.id);
                if rule.id <= last
                    || rule_id(kind, a, b) != Some(rule.id)
                    || rule.file as usize >= nf
                    || rule.line == 0
                    || rule.column == 0
                {
                    return Err(bad("bad source map rule"));
                }
                last = rule.id;
                source_map.rules.push(rule);
            }
        }
        if style_count == 0 || style_count as usize > MAX_STYLES {
            return Err(CoreError::InvalidBrain("style_count out of range"));
        }
        let mut style_names = Vec::with_capacity(style_count as usize);
        for _ in 0..style_count {
            style_names.push(r.read_name()?);
        }
        let interrupt_style = r.read_u32()?;
        let extra = style_count as usize - 1;
        let mut style_target_weights = Vec::with_capacity(extra * n_actions * n_target);
        for _ in 0..extra * n_actions * n_target {
            style_target_weights.push(f32::from_bits(r.read_u32()?));
        }

        let rem_bytes = r.remaining();
        if !rem_bytes.is_multiple_of(4) {
            return Err(CoreError::InvalidBrain(
                "trailing bytes not aligned to f32 weights",
            ));
        }
        let n_all = rem_bytes / 4;
        if !n_all.is_multiple_of(style_count as usize) {
            return Err(CoreError::InvalidBrain(
                "weights do not split into style slices",
            ));
        }
        let n_weights = n_all / style_count as usize;
        let mut weights = Vec::with_capacity(n_weights);
        for _ in 0..n_weights {
            weights.push(f32::from_bits(r.read_u32()?));
        }
        let mut style_weights = Vec::with_capacity(n_all - n_weights);
        for _ in n_weights..n_all {
            style_weights.push(f32::from_bits(r.read_u32()?));
        }

        let hidden_dims = &layer_out_dims[..n_layers - 1];
        let brain = Self::new_with_curves(
            brain_version,
            schema_version,
            min_abi,
            feature_names,
            curves,
            action_names,
            hidden_dims,
            weights,
            1,
            confidence_threshold,
            safe_action_id,
        )?
        .with_switch_cost(switch_cost)?;
        let mut brain = brain.with_survive_and_waypoints(survive_action_id, waypoint_slots)?;
        brain.target_feature_names = target_names;
        brain.target_weights = target_weights;
        brain.goals = goals;
        brain.interrupt_goal = interrupt_goal;
        brain.goal_weight = goal_weight;
        brain.plan_bonus = plan_bonus;
        brain.plan_len = plan_len;
        let brain = brain
            .with_verb_rules(verb_switch, keep, considers)?
            .with_verb_timing(min_commit, cooldown, target_curves)?
            .with_memory(event_names, remembers)?
            .with_variety(variety)?;
        let brain = brain
            .with_styles(
                style_names,
                interrupt_style,
                style_weights,
                style_target_weights,
            )?
            .with_scoring(scoring, temperature)?
            .with_modes(modes)?
            .with_coordination(coord)?
            .with_routine(routine)?
            .with_planner(planner)?;
        let mut brain = brain;
        brain.annotations.source_map = source_map;
        Ok(brain)
    }

    /// Compute the maximum NPC batch size (`batch_rows`) that fits inside `cfg`
    /// without resizing the ring.
    pub fn max_batch(&self, cfg: &RingConfig) -> u32 {
        self.max_batch_with_data(cfg, None)
    }

    /// Compute the maximum NPC batch size (`batch_rows`) that fits inside `cfg`
    /// and an optional remote shared-data region (`data_bytes`).
    ///
    /// Returns `0` if not even a single row fits in the supplied ring configuration.
    pub fn max_batch_with_data(&self, cfg: &RingConfig, data_bytes: Option<u64>) -> u32 {
        let num_layers = self.num_layers();
        // Minimum dispatches for `build_graph(B)`, B >= 1: each of the
        // `num_layers` matmuls may K-split into 2 dispatches (`k_split_main` +
        // `reduce_rows_sum`) when M * N < 4096 and K > 16 in
        // `GpuEngine::prepare_impl`, plus 1 bias add, 3 softmax passes and 1
        // mask mul: `2 * num_layers + 5`.
        let min_dispatches = (2 * num_layers + 5) as u32;
        if cfg.max_dispatches < min_dispatches {
            return 0;
        }

        let f = self.input_count() as u64;
        let a = self.action_count() as u64;
        let w_total = self.weights.len() as u64;
        let h_sum: u64 = self.layer_out_dims[..num_layers - 1]
            .iter()
            .map(|&d| d as u64)
            .sum();

        let mut max_dim = f.max(a);
        for &d in &self.layer_out_dims {
            max_dim = max_dim.max(d as u64);
        }
        // `Shape::new(&[B, max_dim])` requires `B * max_dim <= u32::MAX`.
        let shape_cap = (u32::MAX as u64) / max_dim.max(1);
        if shape_cap == 0 {
            return 0;
        }

        let mut lo = 0u64;
        let mut hi = shape_cap.min(1 << 24);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if self.fits_in_ring(mid, f, a, w_total, h_sum, cfg, data_bytes) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo as u32
    }

    #[allow(clippy::too_many_arguments)]
    fn fits_in_ring(
        &self,
        b: u64,
        f: u64,
        a: u64,
        w_total: u64,
        h_sum: u64,
        cfg: &RingConfig,
        data_bytes: Option<u64>,
    ) -> bool {
        if b == 0 {
            return true;
        }
        let Some(in_elems) = b.checked_mul(f + a).and_then(|x| x.checked_add(w_total)) else {
            return false;
        };
        let Some(upload_bytes) = in_elems.checked_mul(4) else {
            return false;
        };
        if upload_bytes > cfg.upload_bytes {
            return false;
        }

        let Some(out_elems) = b.checked_mul(a) else {
            return false;
        };
        let Some(readback_bytes) = out_elems.checked_mul(4) else {
            return false;
        };
        if readback_bytes > cfg.readback_bytes {
            return false;
        }

        if let Some(db) = data_bytes {
            let Some(total_io) = upload_bytes.checked_add(readback_bytes) else {
                return false;
            };
            if total_io > db {
                return false;
            }
        }

        let per_row_arena = f + h_sum + 5 * a;
        let Some(val_elems) = b
            .checked_mul(per_row_arena)
            .and_then(|x| x.checked_add(w_total))
        else {
            return false;
        };
        let Some(cursor) = val_elems.checked_mul(4) else {
            return false;
        };
        let scratch_base = cursor.div_ceil(256) * 256;
        let Some(arena_bytes) = scratch_base.checked_add(b * 8) else {
            return false;
        };
        if arena_bytes > cfg.arena_bytes {
            return false;
        }

        let num_layers = self.num_layers() as u64;
        let mm_dispatches = num_layers * b.div_ceil(65_535 * 16);
        let row_dispatches = 4 * b.div_ceil(65_535);
        let mul_dispatches = out_elems.div_ceil(65_535 * 64);
        let total_dispatches = mm_dispatches + row_dispatches + mul_dispatches;
        total_dispatches <= u64::from(cfg.max_dispatches)
    }

    /// Build the static batched compute [`Graph`] for `batch_rows` NPC rows.
    ///
    /// Graph inputs (in order):
    /// * `0`: `features` of shape `[batch_rows, input_count]` (the game's
    ///   features then the response-curve columns, see [`Brain::expand_inputs`];
    ///   the same as `feature_count` for a brain without curves)
    /// * `1`: `mask` of shape `[batch_rows, action_count]` (`0.0` = masked, `1.0` = legal)
    /// * `2 + 2*l`: `W_l` of shape `[in_l, out_l]` for `l in 0..num_layers()`
    /// * `2 + 2*l + 1`: `b_l` of shape `[out_l]` for `l in 0..num_layers()`
    ///
    /// Graph output:
    /// * `0`: `scores` of shape `[batch_rows, action_count]` (`softmax(logits) * mask`)
    pub fn build_graph(&self, batch_rows: u32) -> Result<Graph> {
        if batch_rows == 0 {
            return Err(CoreError::InvalidShape("batch_rows must be >= 1"));
        }
        let mut g = Graph::new();
        let f = self.input_count();
        let a = self.action_count();
        let features = g.input(Shape::matrix(batch_rows, f)?)?;
        let mask = g.input(Shape::matrix(batch_rows, a)?)?;

        let num_layers = self.num_layers();
        let mut weights_ids = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let (in_dim, out_dim) = self
                .layer_shape(l)
                .ok_or(CoreError::InvalidBrain("missing layer shape"))?;
            let w = g.input(Shape::matrix(in_dim, out_dim)?)?;
            let b = g.input(Shape::new(&[out_dim])?)?;
            weights_ids.push((w, b));
        }

        let mut h = features;
        for &(w, b) in &weights_ids[..num_layers - 1] {
            h = g.matmul_bias_relu(h, w, b)?;
        }
        let (w_last, b_last) = weights_ids[num_layers - 1];
        let mm = g.matmul(h, w_last)?;
        let logits = g.add_bias(mm, b_last)?;
        let probs = g.softmax(logits)?;
        let scores = g.mul(probs, mask)?;
        g.mark_output(scores)?;
        Ok(g)
    }

    /// Number of input slices expected by the graph returned from [`Self::build_graph`]:
    /// `2 + 2 * num_layers()`.
    pub fn num_graph_inputs(&self) -> usize {
        2 + 2 * self.num_layers()
    }

    /// The MLP alone, for the GPU profile that returns the same three ids as
    /// the CPU thinker (`GpuThinker`): the layers of
    /// [`Self::build_graph`] without the softmax and the mask, so the output is
    /// the pre-softmax logits the CPU thinker continues from
    /// ([`crate::CpuThinker::think_batch_with_logits`]).
    ///
    /// Graph inputs (in order): `0`: `features` `[batch_rows, input_count]`;
    /// `1 + 2*l`: `W_l`; `2 + 2*l`: `b_l`. Output `0`: `logits`
    /// `[batch_rows, action_count]`.
    pub fn build_logits_graph(&self, batch_rows: u32) -> Result<Graph> {
        if batch_rows == 0 {
            return Err(CoreError::InvalidShape("batch_rows must be >= 1"));
        }
        let mut g = Graph::new();
        let f = self.input_count();
        let features = g.input(Shape::matrix(batch_rows, f)?)?;
        let num_layers = self.num_layers();
        let mut weights_ids = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let (in_dim, out_dim) = self
                .layer_shape(l)
                .ok_or(CoreError::InvalidBrain("missing layer shape"))?;
            let w = g.input(Shape::matrix(in_dim, out_dim)?)?;
            let b = g.input(Shape::new(&[out_dim])?)?;
            weights_ids.push((w, b));
        }
        let mut h = features;
        for &(w, b) in &weights_ids[..num_layers - 1] {
            h = g.matmul_bias_relu(h, w, b)?;
        }
        let (w_last, b_last) = weights_ids[num_layers - 1];
        let mm = g.matmul(h, w_last)?;
        let logits = g.add_bias(mm, b_last)?;
        g.mark_output(logits)?;
        Ok(g)
    }

    /// Input slices of a plan from [`Self::build_logits_graph`]: `1 + 2 * num_layers()`.
    pub fn num_logits_inputs(&self) -> usize {
        1 + 2 * self.num_layers()
    }

    /// Fill `out` with `[features, W_0, b_0, ..., W_{L-1}, b_{L-1}]` for a plan
    /// from [`Self::build_logits_graph`], with `style`'s weight slice
    /// (`InvalidId` for a style the brain lacks). Returns the slices written.
    pub fn bind_logits_inputs<'a>(
        &'a self,
        style: u32,
        features: &'a [f32],
        batch_rows: u32,
        out: &mut [&'a [f32]],
    ) -> Result<usize> {
        if batch_rows == 0 {
            return Err(CoreError::InvalidShape("batch_rows must be >= 1"));
        }
        if style >= self.style_count {
            return Err(CoreError::InvalidId("style the brain lacks"));
        }
        let expected_feat = (batch_rows as usize)
            .checked_mul(self.input_count() as usize)
            .ok_or(CoreError::InvalidShape("feature length overflow"))?;
        if features.len() != expected_feat {
            return Err(CoreError::LengthMismatch {
                expected: expected_feat,
                got: features.len(),
            });
        }
        let needed = self.num_logits_inputs();
        if out.len() < needed {
            return Err(CoreError::CapacityExceeded(
                "bind_logits_inputs output slice is smaller than num_logits_inputs()",
            ));
        }
        out[0] = features;
        for l in 0..self.num_layers() {
            out[1 + 2 * l] = self
                .layer_weights_styled(style, l)
                .ok_or(CoreError::InvalidBrain("missing layer weights"))?;
            out[2 + 2 * l] = self
                .layer_bias_styled(style, l)
                .ok_or(CoreError::InvalidBrain("missing layer bias"))?;
        }
        Ok(needed)
    }

    /// Fill `out` with the input slices `[features, mask, W_0, b_0, ..., W_{L-1}, b_{L-1}]`
    /// required to execute a plan compiled from [`Self::build_graph`].
    ///
    /// Returns the number of bound input slices written into `out`.
    pub fn bind_inputs<'a>(
        &'a self,
        features: &'a [f32],
        mask: &'a [f32],
        batch_rows: u32,
        out: &mut [&'a [f32]],
    ) -> Result<usize> {
        if batch_rows == 0 {
            return Err(CoreError::InvalidShape("batch_rows must be >= 1"));
        }
        let expected_feat = (batch_rows as usize)
            .checked_mul(self.input_count() as usize)
            .ok_or(CoreError::InvalidShape("feature length overflow"))?;
        if features.len() != expected_feat {
            return Err(CoreError::LengthMismatch {
                expected: expected_feat,
                got: features.len(),
            });
        }
        let expected_mask = (batch_rows as usize)
            .checked_mul(self.action_count() as usize)
            .ok_or(CoreError::InvalidShape("mask length overflow"))?;
        if mask.len() != expected_mask {
            return Err(CoreError::LengthMismatch {
                expected: expected_mask,
                got: mask.len(),
            });
        }
        let needed = self.num_graph_inputs();
        if out.len() < needed {
            return Err(CoreError::CapacityExceeded(
                "bind_inputs output slice is smaller than num_graph_inputs()",
            ));
        }
        out[0] = features;
        out[1] = mask;
        for l in 0..self.num_layers() {
            out[2 + 2 * l] = self
                .layer_weights(l)
                .ok_or(CoreError::InvalidBrain("missing layer weights"))?;
            out[2 + 2 * l + 1] = self
                .layer_bias(l)
                .ok_or(CoreError::InvalidBrain("missing layer bias"))?;
        }
        Ok(needed)
    }

    /// [`Self::bind_inputs`] with `style`'s weight slice (step 7, GPU
    /// profile): the same graph from [`Self::build_graph`] scores a batch of
    /// rows that share one style with that style's weights. Group the rows by
    /// style (the interrupt style for rows whose flag is up) and run one pass
    /// per group. `InvalidId` for a style the brain lacks.
    pub fn bind_inputs_styled<'a>(
        &'a self,
        style: u32,
        features: &'a [f32],
        mask: &'a [f32],
        batch_rows: u32,
        out: &mut [&'a [f32]],
    ) -> Result<usize> {
        if style >= self.style_count {
            return Err(CoreError::InvalidId("style the brain lacks"));
        }
        let n = self.bind_inputs(features, mask, batch_rows, out)?;
        for l in 0..self.num_layers() {
            out[2 + 2 * l] = self
                .layer_weights_styled(style, l)
                .ok_or(CoreError::InvalidBrain("missing layer weights"))?;
            out[2 + 2 * l + 1] = self
                .layer_bias_styled(style, l)
                .ok_or(CoreError::InvalidBrain("missing layer bias"))?;
        }
        Ok(n)
    }

    /// Apply the action mask and confidence-threshold supervisor to `scores`
    /// (`[batch_rows, action_count]`), writing one winning action ID per row
    /// into `out_actions` (`[batch_rows]`).
    ///
    /// Rules:
    /// 1. Any action `a` with `mask[r * A + a] <= 0.0` (or non-finite) has its
    ///    score zeroed in `scores` and **never wins**, even if it had the highest
    ///    raw score or all legal actions have score `0.0`.
    /// 2. Among legal actions (`mask[r * A + a] > 0.0`), the action with the
    ///    highest score wins (ties break to the lowest action index).
    /// 3. Scores are renormalized over the legal actions, so `scores` holds each
    ///    legal action's confidence among the legal ones. If the winning score is
    ///    `< confidence_threshold`, `safe_action_id` is
    ///    selected if it is legal (`mask[r * A + safe_action_id] > 0.0`).
    /// 4. A row with no legal action gets [`NO_ID`]: a masked action is never
    ///    returned, not even the safe one. The caller keeps that NPC's last action.
    pub fn select_actions(
        &self,
        mask: &[f32],
        scores: &mut [f32],
        out_actions: &mut [u32],
        batch_rows: u32,
    ) -> Result<()> {
        if batch_rows == 0 {
            return Err(CoreError::InvalidShape("batch_rows must be >= 1"));
        }
        let b = batch_rows as usize;
        let a = self.action_count() as usize;
        let total = b.checked_mul(a).ok_or(CoreError::InvalidShape(
            "batch_rows * action_count overflow",
        ))?;
        if mask.len() != total {
            return Err(CoreError::LengthMismatch {
                expected: total,
                got: mask.len(),
            });
        }
        if scores.len() != total {
            return Err(CoreError::LengthMismatch {
                expected: total,
                got: scores.len(),
            });
        }
        if out_actions.len() != b {
            return Err(CoreError::LengthMismatch {
                expected: b,
                got: out_actions.len(),
            });
        }

        let safe = self.safe_action_id as usize;
        for r in 0..b {
            let row_mask = &mask[r * a..(r + 1) * a];
            let row_scores = &mut scores[r * a..(r + 1) * a];
            let mut best_action: Option<usize> = None;
            let mut best_score = f32::NEG_INFINITY;
            let mut legal_sum = 0.0f32;

            for col in 0..a {
                let m = row_mask[col];
                if m.is_finite() && m > 0.0 {
                    let s = if row_scores[col].is_finite() {
                        row_scores[col]
                    } else {
                        0.0
                    };
                    row_scores[col] = s;
                    legal_sum += s;
                    if best_action.is_none() || s > best_score {
                        best_score = s;
                        best_action = Some(col);
                    }
                } else {
                    row_scores[col] = 0.0;
                }
            }
            // Confidence among the legal actions only (same rule as the CPU thinker).
            if legal_sum > 0.0 {
                for v in row_scores.iter_mut() {
                    *v /= legal_sum;
                }
                best_score /= legal_sum;
            }

            let chosen = match best_action {
                Some(act) => {
                    let safe_legal = row_mask[safe].is_finite() && row_mask[safe] > 0.0;
                    if best_score < self.confidence_threshold && safe_legal {
                        safe as u32
                    } else {
                        act as u32
                    }
                }
                None => NO_ID,
            };
            out_actions[r] = chosen;
        }
        Ok(())
    }

    /// Evaluate this [`Brain`] on the CPU reference kernels (`cpu::matmul_bias_relu`,
    /// `cpu::matmul`, `cpu::add_bias`, `cpu::softmax`, `cpu::mul`) and run
    /// [`Self::select_actions`].
    pub fn eval_cpu(
        &self,
        features: &[f32],
        mask: &[f32],
        out_scores: &mut [f32],
        out_actions: &mut [u32],
        batch_rows: u32,
    ) -> Result<()> {
        if batch_rows == 0 {
            return Err(CoreError::InvalidShape("batch_rows must be >= 1"));
        }
        let b = batch_rows as usize;
        let f = self.input_count() as usize;
        let a = self.action_count() as usize;
        if features.len() != b * f {
            return Err(CoreError::LengthMismatch {
                expected: b * f,
                got: features.len(),
            });
        }
        if mask.len() != b * a {
            return Err(CoreError::LengthMismatch {
                expected: b * a,
                got: mask.len(),
            });
        }
        if out_scores.len() != b * a {
            return Err(CoreError::LengthMismatch {
                expected: b * a,
                got: out_scores.len(),
            });
        }

        let num_layers = self.num_layers();
        let mut cur: Vec<f32> = features.to_vec();
        for l in 0..num_layers - 1 {
            let (in_dim, out_dim) = self
                .layer_shape(l)
                .ok_or(CoreError::InvalidBrain("brain layer missing"))?;
            let w = self
                .layer_weights(l)
                .ok_or(CoreError::InvalidBrain("brain layer missing"))?;
            let bias = self
                .layer_bias(l)
                .ok_or(CoreError::InvalidBrain("brain layer missing"))?;
            let mut next = vec![0.0f32; b * out_dim as usize];
            cpu::matmul_bias_relu(
                &cur,
                w,
                bias,
                &mut next,
                b,
                in_dim as usize,
                out_dim as usize,
            )?;
            cur = next;
        }
        let (in_last, out_last) = self
            .layer_shape(num_layers - 1)
            .ok_or(CoreError::InvalidBrain("brain layer missing"))?;
        let w_last = self
            .layer_weights(num_layers - 1)
            .ok_or(CoreError::InvalidBrain("brain layer missing"))?;
        let b_last = self
            .layer_bias(num_layers - 1)
            .ok_or(CoreError::InvalidBrain("brain layer missing"))?;
        let mut mm = vec![0.0f32; b * out_last as usize];
        cpu::matmul(
            &cur,
            w_last,
            &mut mm,
            b,
            in_last as usize,
            out_last as usize,
        )?;
        let mut logits = vec![0.0f32; b * out_last as usize];
        cpu::add_bias(&mm, b_last, &mut logits)?;
        let mut probs = vec![0.0f32; b * out_last as usize];
        cpu::softmax_rows(&logits, &mut probs, out_last as usize)?;
        cpu::mul(&probs, mask, out_scores)?;
        self.select_actions(mask, out_scores, out_actions, batch_rows)
    }
}

/// The source map of a parsed text brain: each rule's composed line `src`
/// recorded, pointed back into its file through `lines`.
fn source_map(src: &SourceLines, lines: &[crate::compose::SrcLine], top: &str) -> SourceMap {
    let mut files: Vec<String> = vec![top.to_owned()];
    let mut rules: Vec<Rule> = Vec::new();
    let mut add = |kind: u32, a: u32, b: u32, ln: usize| {
        let (Some(id), Some(l)) = (
            rule_id(kind, a, b),
            ln.checked_sub(1).and_then(|i| lines.get(i)),
        ) else {
            return;
        };
        let file = match &l.file {
            None => 0,
            Some(f) => match files.iter().skip(1).position(|x| x == f) {
                Some(i) => i + 1,
                None => {
                    files.push(f.clone());
                    files.len() - 1
                }
            },
        };
        let text = l.text.strip_prefix('\u{feff}').unwrap_or(&l.text);
        let column = text.chars().take_while(|c| c.is_whitespace()).count() + 1;
        rules.push(Rule {
            id,
            file: file as u32,
            line: l.line as u32,
            column: column as u32,
        });
    };
    for (a, &ln) in src.actions.iter().enumerate() {
        add(RULE_ACTION, a as u32, 0, ln);
    }
    for &(a, col, ln) in &src.terms {
        add(RULE_TERM, a, col, ln);
    }
    for (i, &ln) in src.considers.iter().enumerate() {
        add(RULE_CONSIDER, i as u32, 0, ln);
    }
    for &(a, k, ln) in &src.targets {
        add(RULE_TARGET, a, k, ln);
    }
    for (i, &ln) in src.curves.iter().enumerate() {
        add(RULE_CURVE, i as u32, 0, ln);
    }
    for &(a, ln) in &src.min_commit {
        add(RULE_MIN_COMMIT, a, 0, ln);
    }
    for &(a, ln) in &src.cooldown {
        add(RULE_COOLDOWN, a, 0, ln);
    }
    for &(st, a, kind, idx, ln) in &src.style_lines {
        let slot = match kind {
            0 if idx < STYLE_SLOT_TARGET_EXT => idx,
            0 => continue,
            1 => STYLE_SLOT_BIAS,
            _ if idx < MAX_TARGET_FEATURES as u32 => STYLE_SLOT_TARGET + idx,
            _ => STYLE_SLOT_TARGET_EXT + (idx - MAX_TARGET_FEATURES as u32),
        };
        if let Some(id) = style_rule_id(st, a, slot) {
            let (kind, a, b) = rule_parts(id);
            add(kind, a, b, ln);
        }
    }
    rules.sort_by_key(|r| r.id);
    rules.dedup_by_key(|r| r.id);
    rules.truncate(MAX_SOURCE_RULES);
    files.truncate(MAX_SOURCE_FILES);
    SourceMap { files, rules }
}

fn validate_names(names: &[String], err: &'static str) -> Result<()> {
    for (i, n) in names.iter().enumerate() {
        if n.is_empty()
            || n.len() > MAX_NAME_BYTES
            || n.chars()
                .any(|c| c.is_whitespace() || matches!(c, ',' | '=' | '[' | ']' | '#'))
            || n.contains("->")
        {
            return Err(CoreError::InvalidBrain(err));
        }
        if names[..i].iter().any(|prev| prev == n) {
            return Err(CoreError::InvalidBrain(err));
        }
    }
    Ok(())
}

pub(crate) struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl crate::routine::Reader for ByteReader<'_> {
    fn u32(&mut self) -> Result<u32> {
        self.read_u32()
    }

    fn name(&mut self) -> Result<String> {
        self.read_name()
    }
}

impl<'a> ByteReader<'a> {
    pub(crate) fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(CoreError::InvalidBrain("unexpected EOF in brain file"))?;
        if end > self.buf.len() {
            return Err(CoreError::InvalidBrain("unexpected EOF in brain file"));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    pub(crate) fn read_u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub(crate) fn read_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn read_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub(crate) fn read_name(&mut self) -> Result<String> {
        let len = self.read_u16()? as usize;
        if len == 0 || len > MAX_NAME_BYTES {
            return Err(CoreError::InvalidBrain("invalid name length in brain file"));
        }
        let b = self.take(len)?;
        let s = std::str::from_utf8(b)
            .map_err(|_| CoreError::InvalidBrain("invalid UTF-8 name in brain file"))?;
        Ok(s.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::CpuExecutor;

    /// EKIT-BRAINHASH v1 hashes the format-19 bytes (spec/brain-v1.md
    /// 18.1): the hash must not move when `BRAIN_FORMAT_VERSION` does.
    #[test]
    fn brain_hash_hashes_format_19_whatever_the_current_format() {
        const _: () = assert!(BRAIN_HASH_FORMAT == 19);
        let b = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
        let mut bytes = b.encode(BRAIN_FORMAT_VERSION, None);
        let at = std::mem::size_of_val(&BRAIN_MAGIC);
        bytes[at..at + 4].copy_from_slice(&19u32.to_le_bytes());
        let mut h = crate::sha256::Sha256::new();
        h.update(b"EKIT-BRAINHASH v1\0");
        h.update(&bytes);
        assert_eq!(b.brain_hash(), h.finish());
    }

    fn sample_brain() -> Brain {
        let features = vec![
            "hp_ratio".to_owned(),
            "ammo_ratio".to_owned(),
            "cover_dist".to_owned(),
            "threat_angle".to_owned(),
        ];
        let actions = vec![
            "hold_cover".to_owned(),
            "advance".to_owned(),
            "flank".to_owned(),
        ];
        // Layer 0: 4 -> 5 (20 weights + 5 bias = 25)
        // Layer 1: 5 -> 3 (15 weights + 3 bias = 18)
        let mut weights = Vec::with_capacity(43);
        for i in 0..43 {
            weights.push(((i as f32) - 18.0) * 0.125);
        }
        // Four styles: the default plus three slices shifted by 0.5, 1.0, 1.5.
        let style_weights: Vec<f32> = (1..4)
            .flat_map(|st| weights.iter().map(move |w| w + 0.5 * st as f32))
            .collect();
        Brain::new(
            2,
            1,
            BRAIN_MAX_ABI_VERSION,
            features,
            actions,
            &[5],
            weights,
            1,
            0.40,
            0,
        )
        .unwrap()
        .with_styles(
            ["calm", "bold", "wary", "support"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            1,
            style_weights,
            Vec::new(),
        )
        .unwrap()
    }

    #[test]
    fn styles_are_named_slices_with_readable_overrides() {
        let text = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.2\n\
            switch_cost = 0.5\nsafe_action = hold\nsurvive_action = flee\n\
            features = hp, threat\nstyles = calm, aggressive, cautious\n\
            interrupt_style = aggressive\ntarget_features = distance\n\n\
            action hold\n  bias 0.1\n  feature hp 1.0\n\
            action advance\n  feature threat -1.0\n  target distance -0.5\n\
            action flee\n  feature threat 2.0\n\n\
            style aggressive\n  advance feature threat 0.5\n  advance bias 0.3\n  flee target distance 1.0\n\n\
            style cautious\n  hold bias 0.9\n";
        let b = Brain::from_text(text).unwrap();
        assert_eq!(b.style_count(), 3);
        assert_eq!(b.style_names(), ["calm", "aggressive", "cautious"]);
        assert_eq!(b.style_id("cautious"), Some(2));
        assert_eq!(b.style_id("bold"), None);
        assert_eq!(b.interrupt_style(), 1);
        let a = b.action_count() as usize;
        let (adv, flee, hold) = (1usize, 2usize, 0usize);
        let threat = 1usize;
        // Style 0 is the action blocks.
        assert_eq!(b.layer_weights(0).unwrap()[threat * a + adv], -1.0);
        // Aggressive overrides advance's threat weight and bias and flee's target weight;
        // everything else is inherited.
        let w1 = b.layer_weights_styled(1, 0).unwrap();
        let b1 = b.layer_bias_styled(1, 0).unwrap();
        assert_eq!(w1[threat * a + adv], 0.5);
        assert_eq!(b1[adv], 0.3);
        assert_eq!(w1[threat * a + flee], 2.0, "inherited");
        assert_eq!(b1[hold], 0.1, "inherited");
        let t1 = b.target_weights_styled(1).unwrap();
        assert_eq!((t1[flee], t1[adv]), (1.0, -0.5));
        let b2 = b.layer_bias_styled(2, 0).unwrap();
        assert_eq!(b2[hold], 0.9);
        assert_eq!(
            b.layer_weights_styled(2, 0).unwrap(),
            b.layer_weights(0).unwrap()
        );
        assert!(b.layer_weights_styled(3, 0).is_none());
        assert_eq!(b.style_weights(1).unwrap().len(), b.weights().len());

        // Text and binary round-trips keep every slice.
        let again = Brain::from_text(&b.to_text().unwrap()).unwrap();
        assert_eq!(again.brain_hash(), b.brain_hash());
        let bin = Brain::from_bytes(&b.to_bytes()).unwrap();
        assert_eq!(bin.style_names(), b.style_names());
        assert_eq!(bin.interrupt_style(), 1);
        assert_eq!(bin.style_weights(2), b.style_weights(2));
        assert_eq!(bin.target_weights_styled(1), b.target_weights_styled(1));
        assert_eq!(bin.to_text().unwrap(), b.to_text().unwrap());
        // A one-style brain reads back as before.
        let plain_text = text
            .replace("styles = calm, aggressive, cautious\n", "")
            .replace("interrupt_style = aggressive\n", "");
        let plain =
            Brain::from_text(plain_text.split("\nstyle aggressive").next().unwrap()).unwrap();
        assert_eq!(plain.style_count(), 1);
        assert_eq!(plain.style_names(), ["default"]);
        assert_eq!(plain.interrupt_style(), NO_ID);
        assert_eq!(
            Brain::from_bytes(&plain.to_bytes())
                .unwrap()
                .to_text()
                .unwrap(),
            plain.to_text().unwrap()
        );

        // Plain errors.
        let bad = |t: &str| format!("{:?}", Brain::check_text(t).unwrap_err());
        assert!(bad(&text.replace("style cautious", "style calm")).contains("default style"));
        assert!(bad(&text.replace("style cautious", "style bold")).contains("unknown style 'bold'"));
        assert!(
            bad(&text.replace("  hold bias 0.9", "  hold bias 0.9\n  hold bias 0.8"))
                .contains("twice")
        );
        assert!(
            bad(&text.replace("  hold bias 0.9", "  hold bais 0.9")).contains("a style line is")
        );
        assert!(bad(&text.replace("  hold bias 0.9", "  jump bias 0.9")).contains("not an action"));
        assert!(
            bad(&text.replace("interrupt_style = aggressive", "interrupt_style = bold"))
                .contains("not a style")
        );
        assert!(bad(&text.replace("styles = calm, aggressive, cautious\n", "")).contains("styles"));
        assert!(
            bad(&text.replace("style cautious\n", "style cautious\naction extra\n"))
                .contains("before the first 'style'")
        );
        assert!(bad(&text.replace(
            "features = hp, threat",
            "features = hp, threat\nstyle_count = 2"
        ))
        .contains("named"));
    }

    #[test]
    fn style_review_regressions() {
        // 1. A style line before any `features =`: a plain error, not a panic.
        let no_feats = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.2\n\
            safe_action = hold\nsurvive_action = hold\nstyles = a, b\n\naction hold\n  bias 1\n\n\
            style b\n  hold feature hp 1\n";
        let msg = format!("{:?}", Brain::check_text(no_feats).unwrap_err());
        assert!(
            msg.contains("features") && msg.contains("FileSyntax"),
            "{msg}"
        );
        // 2. Actions named like keywords round-trip through a style block.
        let kw = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.2\n\
            safe_action = style\nsurvive_action = goal\nfeatures = hp\nstyles = a, b\n\n\
            action style\n  feature hp 1.0\naction goal\n  bias 0.5\naction action\n  bias 0.1\n\n\
            style b\n  style feature hp 3.0\n  goal bias 0.7\n  action bias 0.9\n";
        let b = Brain::from_text(kw).unwrap();
        assert_eq!(b.layer_weights_styled(1, 0).unwrap()[0], 3.0);
        assert_eq!(b.layer_bias_styled(1, 0).unwrap()[2], 0.9);
        let again = Brain::from_text(&b.to_text().unwrap()).unwrap();
        assert_eq!(again.brain_hash(), b.brain_hash());
        // 3. One named style survives a text round-trip (and so a hot-swap of its own dump).
        let one = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.2\n\
            safe_action = hold\nsurvive_action = hold\nfeatures = hp\nstyles = calm\n\
            interrupt_style = calm\n\naction hold\n  feature hp 1.0\n";
        let b = Brain::from_text(one).unwrap();
        assert_eq!(
            (b.style_names(), b.interrupt_style()),
            (&["calm".to_owned()][..], 0)
        );
        let again = Brain::from_text(&b.to_text().unwrap()).unwrap();
        assert_eq!(again.style_names(), b.style_names());
        assert_eq!(again.interrupt_style(), 0);
        assert_eq!(again.brain_hash(), b.brain_hash());
    }

    #[test]
    fn binary_roundtrip_keeps_target_features() {
        let text = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/sample_role.brain"
        ))
        .unwrap();
        let text = text.as_str();
        let brain = Brain::from_text(text).unwrap();
        assert_eq!(brain.target_feature_names().len(), 2);
        let bytes = brain.to_bytes();
        let decoded = Brain::from_bytes(&bytes).unwrap();
        assert_eq!(brain, decoded);
        assert!((0..brain.action_count() as usize)
            .any(|v| (0..2).any(|k| decoded.target_weight(v, k) != 0.0)));
        for cut in 0..bytes.len() {
            assert!(Brain::from_bytes(&bytes[..cut]).is_err());
        }
        // The goals (the sample has three) survive the binary form too.
        assert!(!brain.goals().is_empty());
        assert_eq!(decoded.goals(), brain.goals());
        assert_eq!(decoded.interrupt_goal(), brain.interrupt_goal());
        // An older version (before goals or target features) is refused, not misread.
        for old in [2u32, 3] {
            let mut v = bytes.clone();
            v[8..12].copy_from_slice(&old.to_le_bytes());
            assert!(Brain::from_bytes(&v).is_err());
        }
        // A goal plan naming a missing action is refused.
        let mut bad = brain.clone();
        bad.goals[0].plan[0] = 99;
        assert!(Brain::from_bytes(&bad.to_bytes()).is_err());
    }

    #[test]
    fn binary_roundtrip_and_corrupt_rejection() {
        let brain = sample_brain();
        let bytes = brain.to_bytes();
        let decoded = Brain::from_bytes(&bytes).unwrap();
        assert_eq!(brain, decoded);

        // Every prefix truncation must fail cleanly without panicking.
        for cut in 0..bytes.len() {
            assert!(Brain::from_bytes(&bytes[..cut]).is_err());
        }
        // Trailing byte must fail.
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(Brain::from_bytes(&trailing).is_err());

        // Bad magic must fail.
        let mut bad_magic = bytes.clone();
        bad_magic[0] ^= 0xff;
        assert!(Brain::from_bytes(&bad_magic).is_err());

        // Future min_abi must fail.
        assert!(Brain::new(
            1,
            1,
            BRAIN_MAX_ABI_VERSION + 1,
            vec!["f0".into()],
            vec!["a0".into()],
            &[4],
            vec![0.0; 4 + 4 + 4 + 1],
            1,
            0.25,
            0,
        )
        .is_err());
    }

    #[test]
    fn mask_zero_never_wins_and_confidence_fallback() {
        // 1-layer brain (2 features -> 3 actions) where action 1 has a huge bias
        // so its raw probability is ~1.0, while actions 0 and 2 have tiny probabilities.
        let weights = vec![
            0.0, 0.0, 0.0, // W row 0
            0.0, 0.0, 0.0, // W row 1
            0.0, 20.0, 0.0, // bias: action 1 dominates raw softmax
        ];
        let brain = Brain::new(
            1,
            1,
            BRAIN_MAX_ABI_VERSION,
            vec!["f0".into(), "f1".into()],
            vec![
                "safe_idle".into(),
                "illegal_ultimate".into(),
                "patrol".into(),
            ],
            &[2],
            vec![
                1.0, 0.0, 0.0, 1.0, 0.0, 0.0, // Layer 0: identity 2x2 + zero bias
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0, 0.0, // Layer 1: bias [0, 20, 0]
            ],
            1,
            0.50,
            0,
        )
        .unwrap();
        let _ = weights;

        // Row 0: action 1 (highest raw score ~1.0) is masked out (0.0); legal actions 0 and 2
        // have score ~0.0 (< confidence_threshold = 0.50), so safe_action_id (0) wins.
        // Row 1: action 0 (safe) is ALSO masked out; only action 2 is legal, so action 2 MUST win
        // (mask == 0 on action 1 and action 0 never wins!).
        let features = [1.0f32, 1.0, 1.0, 1.0];
        let mask = [
            1.0f32, 0.0, 1.0, // row 0: action 1 masked
            0.0f32, 0.0, 1.0, // row 1: actions 0 and 1 masked, only action 2 legal
        ];
        let mut scores = [0.0f32; 6];
        let mut actions = [99u32; 2];
        brain
            .eval_cpu(&features, &mask, &mut scores, &mut actions, 2)
            .unwrap();
        assert_eq!(scores[1], 0.0, "masked action 1 score must be 0");
        assert_eq!(
            actions[0], 0,
            "low confidence falls back to legal safe_action_id 0"
        );
        assert_eq!(
            actions[1], 2,
            "masked actions 0 and 1 must never win; legal action 2 wins"
        );

        // A row where every action is masked returns NO_ID, never the masked safe action.
        let all_masked = [0.0f32; 3];
        let mut one_score = [0.0f32; 3];
        let mut one_action = [7u32; 1];
        brain
            .eval_cpu(
                &features[..2],
                &all_masked,
                &mut one_score,
                &mut one_action,
                1,
            )
            .unwrap();
        assert_eq!(
            one_action[0], NO_ID,
            "all-masked row must not return a masked action"
        );
    }

    #[test]
    fn graph_matches_eval_cpu_and_max_batch_scales_with_ring() {
        let brain = sample_brain();
        let b = 5u32;
        let features: Vec<f32> = (0..b * brain.feature_count())
            .map(|i| ((i as f32) - 7.0) * 0.2)
            .collect();
        let mask: Vec<f32> = (0..b * brain.action_count())
            .map(|i| if i % 4 == 1 { 0.0 } else { 1.0 })
            .collect();

        let mut cpu_scores = vec![0.0f32; (b * brain.action_count()) as usize];
        let mut cpu_actions = vec![0u32; b as usize];
        brain
            .eval_cpu(&features, &mask, &mut cpu_scores, &mut cpu_actions, b)
            .unwrap();

        let g = brain.build_graph(b).unwrap();
        let mut bound: [&[f32]; 16] = [&[]; 16];
        let n_in = brain.bind_inputs(&features, &mask, b, &mut bound).unwrap();
        let mut exec = CpuExecutor::new(&g).unwrap();
        let mut graph_scores = vec![0.0f32; (b * brain.action_count()) as usize];
        exec.run(&g, &bound[..n_in], &mut [&mut graph_scores])
            .unwrap();
        // Same order as the GPU profile: graph, readback, then the CPU supervisor.
        let mut graph_actions = vec![0u32; b as usize];
        brain
            .select_actions(&mask, &mut graph_scores, &mut graph_actions, b)
            .unwrap();
        for (x, y) in cpu_scores.iter().zip(&graph_scores) {
            assert!((x - y).abs() < 1e-6, "cpu={x} vs graph={y}");
        }
        assert_eq!(cpu_actions, graph_actions);

        let small_ring = RingConfig {
            frames_in_flight: 2,
            arena_bytes: 8 * 1024,
            upload_bytes: 4 * 1024,
            readback_bytes: 2 * 1024,
            max_dispatches: 64,
        };
        let big_ring = RingConfig {
            frames_in_flight: 2,
            arena_bytes: 64 * 1024,
            upload_bytes: 32 * 1024,
            readback_bytes: 16 * 1024,
            max_dispatches: 64,
        };
        let mb_small = brain.max_batch(&small_ring);
        let mb_big = brain.max_batch(&big_ring);
        assert!(mb_small > 0);
        assert!(mb_big > mb_small * 4);
    }
}
