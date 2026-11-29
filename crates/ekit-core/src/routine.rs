//! Routines: schedules, needs and orders (brain format 17).
//!
//! Three ways a day and a chain of command shape what an NPC does, all
//! written in the brain file and all decided bit for bit on every machine.
//!
//! **Schedules.** `schedule <clock feature> [period <p>] [offset
//! <feature>]` reads a game-supplied clock (an hour of the day, say) plus an
//! optional per-NPC offset (a night watchman's `schedule_offset = 12`),
//! wraps it into `[0, period)` and finds the first `block <lo>..<hi>
//! <name> ...` line that holds it. Blocks are half-open (`lo <= t < hi`),
//! and a block whose `lo` is above its `hi` wraps across midnight (`22..6`
//! holds `t >= 22` or `t < 6`), so every exact boundary value belongs to
//! exactly one side. The block narrows the legal verbs (`legal ...`) and
//! adds `bias <verb> <n>` terms; `for <style>, ...` limits a block to rows
//! scored with those styles (per-NPC schedule variants). A schedule is pure
//! features: it applies on every think call.
//!
//! ```text
//! schedule day_hour period 24 offset schedule_offset
//! block 6..9 breakfast bias eat 1.5
//! block 9..17 work legal work, rest, talk
//! block 22..6 sleep legal sleep
//! ```
//!
//! **Needs.** `need hunger decay 0.01 satisfied_by eat 0.2` declares a need
//! the NPC carries between pulses (in [`RoutineRow::needs`], owned by the
//! game like the mode words). Its value reads as urgency: 0 is satisfied, 1
//! desperate. Each decided pulse it rises by `decay` and falls by the
//! chosen verb's `satisfied_by` amount, clamped to `[0, 1]`:
//! `v' = min(1, max(0, (v + decay) - sat))`, in `f32`, after the row was
//! scored with the old value. An action reads it with `need hunger 2.0
//! [curve ...]` (or `feature need.hunger 2.0 [curve ...]`): `weight *
//! curve(value)` added to its score.
//!
//! **Orders.** An action's `issue <order> [priority p] [expires n]` line
//! posts an order to the group the deciding NPC leads
//! ([`RoutineRow::lead_group_id`]) on an [`OrderBoard`] when that action
//! wins. Members ([`RoutineRow::group_id`]) read the group's active order
//! with `when order = <name|none> legal ...; bias ...` lines, and
//! `ignore_orders when <condition> [and ...] cost <c>` lets a member under
//! direct threat break orders: the order's `legal` list stops binding and
//! every verb it would have left out pays `cost` instead.
//!
//! **Order timing: across pulses.** Orders posted by a call take effect from
//! the next pulse on: an order issued at pulse `P` with `expires n` is
//! active for pulses `P + 1 ..= P + n`. Nothing posted in a call changes a
//! decision of the same call, so the result does not depend on row order,
//! batch splitting, threads or whether a leader and its members are in the
//! same batch; a commander -> squad leader -> member chain takes one pulse
//! per level, the delay a radio call has anyway. When several orders reach
//! one group in one pulse (in one call or several), the board keeps one by
//! a fixed rule (see `OrderBoard::commit`): the slot's own issuer may
//! always replace its order; another issuer must outrank it (higher
//! priority, then lower issuer `npc_id`) unless the slot is empty or
//! expired.

use crate::brain::{Brain, Scoring, MAX_UTILITY_WEIGHT, NO_ID};
use crate::curve::CurveKind;
use crate::error::{CoreError, Result};
use crate::modes::{CmpOp, Condition, MAX_CONDITIONS};
use crate::suggest::did_you_mean;
use crate::thinker::MAX_POPULATION;

/// Most needs one brain may declare (and floats in [`RoutineRow::needs`]).
pub const MAX_NEEDS: usize = 8;
/// Most schedule blocks one brain may declare.
pub const MAX_BLOCKS: usize = 32;
/// Most `when order = ...` lines one brain may declare.
pub const MAX_ORDER_RULES: usize = 64;
/// Most need terms (`need <name> <w>` lines in actions) one brain may hold.
pub const MAX_NEED_TERMS: usize = 256;
/// Largest `priority` an `issue` line may give.
pub const MAX_ORDER_PRIORITY: u32 = 1_000_000;
/// Largest `expires` (pulses) an `issue` line may give.
pub const MAX_ORDER_EXPIRY: u32 = 1_000_000;
/// The order code of "no order".
pub const NO_ORDER: u32 = 0;

/// The code an order name travels under: FNV-1a 32 of its UTF-8 bytes
/// (0 is moved to 1, since 0 means "no order"). Brains of different roles
/// agree on an order by name alone, without a shared list.
pub fn order_code(name: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for b in name.as_bytes() {
        h ^= u32::from(*b);
        h = h.wrapping_mul(0x0100_0193);
    }
    if h == NO_ORDER {
        1
    } else {
        h
    }
}

/// What a block or an order does to a row: narrow its legal verbs, add
/// biases.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Effect {
    /// Per brain action: allowed (`legal` line). `None` = every verb.
    pub legal: Option<Vec<bool>>,
    /// `bias <verb> <n>` terms, in file order.
    pub bias: Vec<(u32, f32)>,
}

impl Effect {
    /// May verb `v` be played under this effect?
    #[inline]
    pub fn allows(&self, v: usize) -> bool {
        self.legal
            .as_ref()
            .is_none_or(|l| l.get(v).copied().unwrap_or(false))
    }

    fn is_empty(&self) -> bool {
        self.legal.is_none() && self.bias.is_empty()
    }
}

/// One `block <lo>..<hi> <name> ...` line.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    /// Block name.
    pub name: String,
    /// Start of the block (inclusive).
    pub lo: f32,
    /// End of the block (exclusive). Below `lo`: the block wraps.
    pub hi: f32,
    /// Bit `s` set: the block applies to rows scored with style `s`; 0 =
    /// every style.
    pub styles: u32,
    /// What it does.
    pub effect: Effect,
}

impl Block {
    /// Does the block hold time `t` (already wrapped into `[0, period)`)?
    /// Half-open: `lo <= t < hi`, or across the wrap `t >= lo || t < hi`.
    #[inline]
    pub fn contains(&self, t: f32) -> bool {
        if self.lo < self.hi {
            self.lo <= t && t < self.hi
        } else {
            t >= self.lo || t < self.hi
        }
    }

    /// Does the block apply to a row scored with `style`?
    #[inline]
    pub fn for_style(&self, style: u32) -> bool {
        self.styles == 0 || (style < 32 && self.styles & (1 << style) != 0)
    }
}

/// `schedule <clock> [period <p>] [offset <feature>]` and its blocks.
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule {
    /// Feature id of the clock.
    pub clock: u32,
    /// Length of one cycle (24 for hours).
    pub period: f32,
    /// Feature id of the per-NPC offset, or [`NO_ID`].
    pub offset: u32,
    /// Blocks in file order (the first that holds the time wins).
    pub blocks: Vec<Block>,
}

impl Schedule {
    /// The row's schedule time: `clock + offset` wrapped into `[0,
    /// period)`. NaN when the sum is not finite.
    #[inline]
    pub fn time(&self, features: &[f32]) -> f32 {
        let c = features
            .get(self.clock as usize)
            .copied()
            .unwrap_or(f32::NAN);
        let o = if self.offset == NO_ID {
            0.0
        } else {
            features
                .get(self.offset as usize)
                .copied()
                .unwrap_or(f32::NAN)
        };
        let t = c + o;
        if !t.is_finite() {
            return f32::NAN;
        }
        // `%` is exact in IEEE arithmetic; adding the period back to a
        // negative remainder may round up to the period itself, which is
        // the cycle's start.
        let mut r = t % self.period;
        if r < 0.0 {
            r += self.period;
        }
        if r >= self.period {
            r = 0.0;
        }
        r
    }

    /// The block a row is in (first in file order that holds its time and
    /// applies to its style), or [`NO_ID`].
    pub fn block_at(&self, features: &[f32], style: u32) -> u32 {
        let t = self.time(features);
        if t.is_nan() {
            return NO_ID;
        }
        self.blocks
            .iter()
            .position(|b| b.for_style(style) && b.contains(t))
            .map_or(NO_ID, |i| i as u32)
    }
}

/// `need <name> decay <d> satisfied_by <verb> <amount> ...`.
#[derive(Clone, Debug, PartialEq)]
pub struct NeedDef {
    /// Need name (read as `need.<name>`).
    pub name: String,
    /// Added to the value every decided pulse.
    pub decay: f32,
    /// `(verb, amount)`: taken off the value on a pulse that verb is chosen.
    pub satisfied_by: Vec<(u32, f32)>,
}

impl NeedDef {
    /// The value after one decided pulse in which `verb` was chosen.
    #[inline]
    pub fn step(&self, value: f32, verb: u32) -> f32 {
        let sat = self
            .satisfied_by
            .iter()
            .find(|&&(v, _)| v == verb)
            .map_or(0.0, |&(_, a)| a);
        ((value + self.decay) - sat).clamp(0.0, 1.0)
    }
}

/// `need <name> <weight> [curve ...]` inside an action.
#[derive(Clone, Debug, PartialEq)]
pub struct NeedTerm {
    /// The action it scores.
    pub action: u32,
    /// The need it reads.
    pub need: u32,
    /// Its weight.
    pub weight: f32,
    /// Optional curve on the need's value.
    pub curve: Option<CurveKind>,
}

impl NeedTerm {
    /// `weight * curve(value)`.
    #[inline]
    pub fn term(&self, value: f32) -> f32 {
        let y = match &self.curve {
            Some(c) => c.apply(value),
            None => value,
        };
        self.weight * y
    }
}

/// `issue <order> [priority <p>] [expires <n>]` inside an action.
#[derive(Clone, Debug, PartialEq)]
pub struct IssueRule {
    /// The action that issues it when it wins.
    pub action: u32,
    /// Order name.
    pub order: String,
    /// [`order_code`] of the name.
    pub code: u32,
    /// Priority against other issuers' orders to the same group.
    pub priority: u32,
    /// Pulses the order stays active after the one it was issued in.
    pub expires: u32,
}

/// `when order = <name|none> ...`.
#[derive(Clone, Debug, PartialEq)]
pub struct OrderRule {
    /// Order name, or `None` for `none` (no active order).
    pub order: Option<String>,
    /// [`order_code`] of the name ([`NO_ORDER`] for `none`).
    pub code: u32,
    /// What it does.
    pub effect: Effect,
}

/// `ignore_orders when <cond> [and ...] cost <c>`.
#[derive(Clone, Debug, PartialEq)]
pub struct OrderOverride {
    /// Conditions joined with `and`.
    pub when: Vec<Condition>,
    /// Paid by every verb the order's `legal` list leaves out.
    pub cost: f32,
}

/// Where the routine lines are in the text (for lint); not part of the
/// brain's identity.
#[derive(Clone, Debug, Default)]
pub struct RoutineLines {
    /// The `schedule` line.
    pub schedule: usize,
    /// Each block's line.
    pub blocks: Vec<usize>,
    /// Each need's declaration line.
    pub needs: Vec<usize>,
    /// Each issue rule's line.
    pub issues: Vec<usize>,
    /// Each `when order` line.
    pub order_rules: Vec<usize>,
    /// The `ignore_orders` line.
    pub ignore: usize,
}

impl PartialEq for RoutineLines {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// A brain's schedule, needs and orders; empty for a brain without them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Routine {
    /// The schedule, if any.
    pub schedule: Option<Schedule>,
    /// Needs (id = index into [`RoutineRow::needs`]).
    pub needs: Vec<NeedDef>,
    /// Need terms in actions.
    pub need_terms: Vec<NeedTerm>,
    /// Issue lines (at most one per action).
    pub issues: Vec<IssueRule>,
    /// `when order` lines.
    pub order_rules: Vec<OrderRule>,
    /// `ignore_orders`, if any.
    pub ignore: Option<OrderOverride>,
    /// Source lines (text brains only).
    pub lines: RoutineLines,
}

impl Routine {
    /// Nothing declared.
    pub fn is_empty(&self) -> bool {
        self.schedule.is_none()
            && self.needs.is_empty()
            && self.issues.is_empty()
            && self.order_rules.is_empty()
            && self.ignore.is_none()
    }

    /// Needs or orders: the parts that read and write [`RoutineRow`]s.
    pub fn uses_rows(&self) -> bool {
        !self.needs.is_empty()
            || !self.issues.is_empty()
            || !self.order_rules.is_empty()
            || self.ignore.is_some()
    }

    /// Need id by name.
    pub fn need_id(&self, name: &str) -> Option<u32> {
        self.needs
            .iter()
            .position(|n| n.name == name)
            .map(|i| i as u32)
    }

    /// Block id by name.
    pub fn block_id(&self, name: &str) -> Option<u32> {
        self.schedule
            .as_ref()?
            .blocks
            .iter()
            .position(|b| b.name == name)
            .map(|i| i as u32)
    }

    /// The `when order` rule for an active order `code` ([`NO_ORDER`] for
    /// none), by index.
    pub fn rule_for(&self, code: u32) -> Option<usize> {
        self.order_rules.iter().position(|r| r.code == code)
    }

    /// The issue line of action `v`, if any.
    pub fn issue_of(&self, v: u32) -> Option<&IssueRule> {
        self.issues.iter().find(|i| i.action == v)
    }

    /// Check ids and limits against a brain of `actions` verbs, `features`
    /// game features and `styles` styles (for the binary reader and the
    /// parser).
    pub(crate) fn validate(&self, actions: usize, features: usize, styles: u32) -> Result<()> {
        let bad = CoreError::InvalidBrain;
        let effect_ok = |e: &Effect| {
            e.legal
                .as_ref()
                .is_none_or(|l| l.len() == actions && l.contains(&true))
                && e.bias.iter().enumerate().all(|(j, &(v, b))| {
                    (v as usize) < actions
                        && b.is_finite()
                        && b.abs() <= MAX_UTILITY_WEIGHT
                        && !e.bias[..j].iter().any(|&(u, _)| u == v)
                })
        };
        if let Some(s) = &self.schedule {
            if s.clock as usize >= features
                || (s.offset != NO_ID && s.offset as usize >= features)
                || !(s.period.is_finite() && s.period > 0.0 && s.period <= 1.0e6)
                || s.blocks.is_empty()
                || s.blocks.len() > MAX_BLOCKS
            {
                return Err(bad("schedule out of range"));
            }
            for (i, b) in s.blocks.iter().enumerate() {
                let in_p = |x: f32| x.is_finite() && (0.0..=s.period).contains(&x);
                if !in_p(b.lo)
                    || !in_p(b.hi)
                    || b.lo == b.hi
                    || !plain(&b.name)
                    || s.blocks[..i].iter().any(|o| o.name == b.name)
                    || (styles < 32 && b.styles >> styles != 0)
                    || !effect_ok(&b.effect)
                {
                    return Err(bad("a schedule block is out of range"));
                }
            }
        }
        if self.needs.len() > MAX_NEEDS || self.need_terms.len() > MAX_NEED_TERMS {
            return Err(bad("too many needs"));
        }
        for (i, n) in self.needs.iter().enumerate() {
            if !plain(&n.name)
                || self.needs[..i].iter().any(|o| o.name == n.name)
                || !(n.decay.is_finite() && (0.0..=1.0).contains(&n.decay))
                || n.satisfied_by.len() > actions
            {
                return Err(bad("a need is out of range"));
            }
            for (j, &(v, a)) in n.satisfied_by.iter().enumerate() {
                if v as usize >= actions
                    || !(a.is_finite() && a > 0.0 && a <= 1.0)
                    || n.satisfied_by[..j].iter().any(|&(u, _)| u == v)
                {
                    return Err(bad("a need's satisfied_by is out of range"));
                }
            }
        }
        for t in &self.need_terms {
            if t.action as usize >= actions
                || t.need as usize >= self.needs.len()
                || !t.weight.is_finite()
                || t.weight.abs() > MAX_UTILITY_WEIGHT
                || t.curve.as_ref().is_some_and(|c| c.validate().is_err())
            {
                return Err(bad("a need term is out of range"));
            }
        }
        for (i, is) in self.issues.iter().enumerate() {
            if is.action as usize >= actions
                || !plain(&is.order)
                || is.code != order_code(&is.order)
                || is.priority > MAX_ORDER_PRIORITY
                || is.expires == 0
                || is.expires > MAX_ORDER_EXPIRY
                || self.issues[..i].iter().any(|o| o.action == is.action)
            {
                return Err(bad("an issue line is out of range"));
            }
        }
        if self.order_rules.len() > MAX_ORDER_RULES {
            return Err(bad("too many order rules"));
        }
        for (i, r) in self.order_rules.iter().enumerate() {
            let code_ok = match &r.order {
                None => r.code == NO_ORDER,
                Some(n) => plain(n) && n != "none" && r.code == order_code(n),
            };
            if !code_ok
                || self.order_rules[..i].iter().any(|o| o.code == r.code)
                || r.effect.is_empty()
                || !effect_ok(&r.effect)
            {
                return Err(bad("an order rule is out of range"));
            }
        }
        if let Some(o) = &self.ignore {
            if o.when.is_empty()
                || o.when.len() > MAX_CONDITIONS
                || !(o.cost.is_finite() && (0.0..=MAX_UTILITY_WEIGHT).contains(&o.cost))
            {
                return Err(bad("ignore_orders is out of range"));
            }
            for c in &o.when {
                if let Condition::Feature { feature, value, .. } = *c {
                    if feature as usize >= features || !value.is_finite() {
                        return Err(bad("an ignore_orders condition is out of range"));
                    }
                }
            }
        }
        Ok(())
    }
}

fn plain(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= crate::brain::MAX_NAME_BYTES
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

/// One NPC's routine state, kept by the game beside its decision and passed
/// to [`crate::CpuThinker::think_batch_routine`] every pulse (`#[repr(C)]`,
/// the C ABI's `EktRoutineRow`, 80 bytes). Start a fresh NPC from
/// [`RoutineRow::default`] (needs 0, no groups) and set its groups.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoutineRow {
    /// In/out: the NPC's need values in `[0, 1]` (0 = satisfied), by need
    /// id. Slots past the brain's needs are passed through unchanged.
    pub needs: [f32; MAX_NEEDS],
    /// In: the group whose orders this NPC follows, or [`NO_ID`].
    pub group_id: u32,
    /// In: the group this NPC's `issue` lines post to, or [`NO_ID`].
    pub lead_group_id: u32,
    /// Out: the schedule block the row was decided in, or [`NO_ID`].
    pub block_id: u32,
    /// Out: the order active for this NPC this pulse ([`order_code`]), or
    /// [`NO_ORDER`].
    pub order_code: u32,
    /// Out: the `npc_id` that issued it, or [`NO_ID`].
    pub order_issuer: u32,
    /// Out: 1 when `ignore_orders` held, so the order's `legal` list did
    /// not bind (its verbs paid the cost instead).
    pub order_ignored: u32,
    /// Out: the order this NPC posted this pulse, or [`NO_ORDER`].
    pub issued_code: u32,
    /// Reserved for fields added later; must be 0 (a row with a non-zero
    /// word fails and keeps its decision).
    pub reserved: [u32; 5],
}

impl Default for RoutineRow {
    fn default() -> Self {
        Self {
            needs: [0.0; MAX_NEEDS],
            group_id: NO_ID,
            lead_group_id: NO_ID,
            block_id: NO_ID,
            order_code: NO_ORDER,
            order_issuer: NO_ID,
            order_ignored: 0,
            issued_code: NO_ORDER,
            reserved: [0; 5],
        }
    }
}

/// One group's order on an [`OrderBoard`] (`#[repr(C)]`, the C ABI's
/// `EktOrderSlot`, 32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OrderSlot {
    /// [`order_code`] of the order, or [`NO_ORDER`] for an empty slot.
    pub order_code: u32,
    /// Its priority.
    pub priority: u32,
    /// The `npc_id` that issued it.
    pub issuer: u32,
    /// Reserved, 0.
    pub reserved: u32,
    /// The pulse it was issued in.
    pub issued_pulse: u64,
    /// The last pulse it is active in.
    pub expires_pulse: u64,
}

impl OrderSlot {
    /// Is the order active at `pulse` (`issued < pulse <= expires`)?
    #[inline]
    pub fn active_at(&self, pulse: u64) -> bool {
        self.order_code != NO_ORDER && self.issued_pulse < pulse && pulse <= self.expires_pulse
    }

    /// Does `self` (a new post) rank before `o`: higher priority, then
    /// lower issuer, then lower code?
    #[inline]
    fn outranks(&self, o: &OrderSlot) -> bool {
        (
            self.priority,
            std::cmp::Reverse(self.issuer),
            std::cmp::Reverse(self.order_code),
        ) > (
            o.priority,
            std::cmp::Reverse(o.issuer),
            std::cmp::Reverse(o.order_code),
        )
    }
}

/// The order channel of one set of groups: one slot per group, sized at
/// creation, nothing grows. Owned by the game (one per world or per side)
/// and passed to every routine call; see the module docs for the timing.
#[derive(Clone, Debug)]
pub struct OrderBoard {
    slots: Vec<OrderSlot>,
    /// The slots as they were before the first post of `pending`'s pulse.
    base: Vec<OrderSlot>,
    /// The pulse's best post per group from the base slot's own issuer.
    own: Vec<OrderSlot>,
    /// The pulse's best post per group from anyone else.
    other: Vec<OrderSlot>,
    /// The pulse the queued posts belong to.
    pending: Option<u64>,
}

impl OrderBoard {
    /// A board for groups `0..max_groups` (`1..=` [`MAX_POPULATION`]; more is
    /// `CapacityExceeded` before anything is allocated), all empty.
    pub fn new(max_groups: u32) -> Result<Self> {
        if max_groups == 0 {
            return Err(CoreError::InvalidShape("max_groups must be >= 1"));
        }
        if max_groups > MAX_POPULATION {
            return Err(CoreError::CapacityExceeded(
                "max_groups above MAX_POPULATION (1048576)",
            ));
        }
        let n = max_groups as usize;
        let mk = || -> Result<Vec<OrderSlot>> {
            let mut v = Vec::new();
            v.try_reserve_exact(n)
                .map_err(|_| CoreError::CapacityExceeded("not enough memory for max_groups"))?;
            v.resize(n, OrderSlot::default());
            Ok(v)
        };
        Ok(Self {
            slots: mk()?,
            base: mk()?,
            own: mk()?,
            other: mk()?,
            pending: None,
        })
    }

    /// Groups on the board.
    pub fn max_groups(&self) -> u32 {
        self.slots.len() as u32
    }

    /// Every group's slot (for saving a game or recording a replay).
    pub fn slots(&self) -> &[OrderSlot] {
        &self.slots
    }

    /// One group's slot.
    pub fn get(&self, group: u32) -> Result<OrderSlot> {
        self.slots
            .get(group as usize)
            .copied()
            .ok_or(CoreError::InvalidId("group out of range"))
    }

    /// Set one group's slot (loading a saved game, a scripted order).
    pub fn set(&mut self, group: u32, slot: OrderSlot) -> Result<()> {
        let s = self
            .slots
            .get_mut(group as usize)
            .ok_or(CoreError::InvalidId("group out of range"))?;
        *s = slot;
        self.pending = None;
        Ok(())
    }

    /// Empty every slot.
    pub fn clear(&mut self) {
        self.slots.fill(OrderSlot::default());
        self.pending = None;
    }

    /// The order a member of `group` follows at `pulse`, if any.
    #[inline]
    pub fn active(&self, group: u32, pulse: u64) -> Option<OrderSlot> {
        self.slots
            .get(group as usize)
            .copied()
            .filter(|s| s.active_at(pulse))
    }

    /// Queue an order for `group`, issued at `slot.issued_pulse` (applied
    /// by [`Self::commit`]).
    pub(crate) fn post(&mut self, group: u32, slot: OrderSlot) {
        let g = group as usize;
        if g >= self.slots.len() {
            return;
        }
        let pulse = slot.issued_pulse;
        if self.pending != Some(pulse) {
            self.base.copy_from_slice(&self.slots);
            self.own.fill(OrderSlot::default());
            self.other.fill(OrderSlot::default());
            self.pending = Some(pulse);
        }
        let cur = self.base[g];
        let q = if cur.order_code != NO_ORDER && cur.issuer == slot.issuer {
            &mut self.own[g]
        } else {
            &mut self.other[g]
        };
        if q.order_code == NO_ORDER || slot.outranks(q) {
            *q = slot;
        }
    }

    /// Apply the orders queued at `pulse`, independent of the order they
    /// were queued in and of how many calls of that pulse queued them.
    /// Per group, starting from the slot as it was before the pulse's
    /// first post: the slot's own issuer's new order replaces it; then the
    /// best other post (higher priority, then lower issuer `npc_id`, then
    /// lower code) replaces the slot if the slot is empty, will have
    /// expired by `pulse + 1`, or ranks below it.
    pub(crate) fn commit(&mut self, pulse: u64) {
        if self.pending != Some(pulse) {
            return;
        }
        for g in 0..self.slots.len() {
            let (own, other) = (self.own[g], self.other[g]);
            if own.order_code == NO_ORDER && other.order_code == NO_ORDER {
                continue;
            }
            let mut s = self.base[g];
            if own.order_code != NO_ORDER {
                s = own;
            }
            if other.order_code != NO_ORDER
                && (!s.active_at(pulse.saturating_add(1)) || other.outranks(&s))
            {
                s = other;
            }
            self.slots[g] = s;
        }
    }
}

// ---------------------------------------------------------------------------
// Text form.

/// A routine line taken out of the text before the rest is parsed.
#[derive(Clone, Debug)]
pub(crate) struct RLine {
    /// 1-based line number.
    pub ln: usize,
    /// The action block it sits in, if any.
    pub action: Option<String>,
    /// Whether an `action` line came before it.
    pub after_action: bool,
    /// The line without its comment, trimmed.
    pub text: String,
}

const HEADS: [&str; 6] = [
    "schedule",
    "block",
    "when",
    "ignore_orders",
    "need",
    "issue",
];

/// Take the routine lines out of a composed brain text: they are returned
/// with their line numbers and the text keeps an empty line in their place.
/// A line counts only when its first word is not one of the brain's action
/// names (a style line starts with an action name), so a brain whose verb
/// is called `block` still reads as before.
pub(crate) fn split_lines(text: &str) -> (String, Vec<RLine>) {
    let code = |l: &str| l.split('#').next().unwrap_or("").trim().to_owned();
    let mut actions: Vec<String> = Vec::new();
    let mut features: Vec<String> = Vec::new();
    for l in text.lines() {
        let c = code(l);
        let mut w = c.split_whitespace();
        match w.next() {
            Some("action") => {
                if let Some(n) = w.next() {
                    actions.push(n.to_owned());
                }
            }
            Some(h) if h == "features" || h.starts_with("features=") => {
                if let Some((_, v)) = c.split_once('=') {
                    features.extend(v.split(',').map(|s| s.trim().to_owned()));
                }
            }
            _ => {}
        }
    }
    if !text
        .lines()
        .any(|l| HEADS.iter().any(|h| code(l).starts_with(h)) || code(l).contains("need."))
    {
        return (text.to_owned(), Vec::new());
    }
    let mut out = String::with_capacity(text.len());
    let mut taken = Vec::new();
    let mut scope: Option<String> = None;
    let mut after_action = false;
    for (i, raw) in text.lines().enumerate() {
        let c = code(raw);
        let words: Vec<&str> = c.split_whitespace().collect();
        let head = words.first().copied().unwrap_or("");
        let is_action_name = actions.iter().any(|a| a == head);
        let mine = !is_action_name
            && match head {
                "schedule" | "block" | "when" | "ignore_orders" | "need" | "issue" => true,
                "feature" => words
                    .get(1)
                    .is_some_and(|f| f.starts_with("need.") && !features.iter().any(|x| x == f)),
                _ => false,
            };
        if !mine {
            if !is_action_name {
                match head {
                    "action" => {
                        scope = words.get(1).map(|s| (*s).to_owned());
                        after_action = true;
                    }
                    "style" | "goal" | "mode" | "transition" | "override" => scope = None,
                    _ => {}
                }
            }
            if i > 0 {
                out.push('\n');
            }
            out.push_str(raw);
            continue;
        }
        if matches!(head, "schedule" | "block" | "when" | "ignore_orders") {
            scope = None;
        }
        taken.push(RLine {
            ln: i + 1,
            action: scope.clone(),
            after_action,
            text: c,
        });
        if i > 0 {
            out.push('\n');
        }
    }
    (out, taken)
}

fn err(line: usize, msg: impl Into<String>) -> CoreError {
    CoreError::FileSyntax {
        file: "brain",
        line,
        msg: msg.into(),
    }
}

fn number(ln: usize, what: &str, s: Option<&str>) -> Result<f32> {
    s.and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .ok_or_else(|| err(ln, format!("'{what}' needs a number")))
}

/// Words of a clause list: whitespace and commas separate, `;` is a word.
fn clause_words(s: &str) -> Vec<String> {
    s.replace(';', " ; ")
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Parse `legal a, b; bias v n; for s` clauses (`for` only when
/// `styles` is given) into an effect and a style mask.
fn parse_effect(
    ln: usize,
    words: &[String],
    brain: &Brain,
    allow_for: bool,
) -> Result<(Effect, u32)> {
    let a = brain.action_count() as usize;
    let kw = |w: &str| matches!(w, "legal" | "bias" | "for" | ";");
    let mut e = Effect::default();
    let mut styles = 0u32;
    let mut i = 0;
    while i < words.len() {
        match words[i].as_str() {
            ";" => i += 1,
            "legal" => {
                if e.legal.is_some() {
                    return Err(err(ln, "two 'legal' clauses on one line"));
                }
                let mut l = vec![false; a];
                i += 1;
                let start = i;
                while i < words.len() && !kw(&words[i]) {
                    let v = brain
                        .verb_id(&words[i])
                        .ok_or_else(|| unknown_action(brain, ln, &words[i]))?;
                    if l[v as usize] {
                        return Err(err(ln, format!("action '{}' is listed twice", words[i])));
                    }
                    l[v as usize] = true;
                    i += 1;
                }
                if i == start {
                    return Err(err(ln, "expected 'legal <action>, <action> ...'"));
                }
                e.legal = Some(l);
            }
            "bias" => {
                let (Some(v), Some(n)) = (words.get(i + 1), words.get(i + 2)) else {
                    return Err(err(ln, "expected 'bias <action> <number>'"));
                };
                let vi = brain
                    .verb_id(v)
                    .ok_or_else(|| unknown_action(brain, ln, v))?;
                let b = number(ln, "bias", Some(n))?;
                if b.abs() > MAX_UTILITY_WEIGHT {
                    return Err(err(ln, "bias must be between -1000000 and 1000000"));
                }
                if e.bias.iter().any(|&(u, _)| u == vi) {
                    return Err(err(ln, format!("action '{v}' is biased twice")));
                }
                e.bias.push((vi, b));
                i += 3;
            }
            "for" if allow_for => {
                i += 1;
                let start = i;
                while i < words.len() && !kw(&words[i]) {
                    let s = brain
                        .style_id(&words[i])
                        .ok_or_else(|| err(ln, format!("unknown style '{}'", words[i])))?;
                    styles |= 1 << s;
                    i += 1;
                }
                if i == start {
                    return Err(err(ln, "expected 'for <style>, <style> ...'"));
                }
            }
            other => {
                return Err(err(
                    ln,
                    format!(
                        "expected 'legal <actions>', 'bias <action> <number>'{} (separate with ';'), got '{other}'",
                        if allow_for { " or 'for <styles>'" } else { "" }
                    ),
                ))
            }
        }
    }
    Ok((e, styles))
}

/// Space out comparison operators and `=` so they are words of their own.
fn spaced(s: &str) -> String {
    let cs: Vec<char> = s.chars().collect();
    let mut o = String::with_capacity(s.len() + 8);
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if c == '<' || c == '>' || c == '=' {
            o.push(' ');
            o.push(c);
            if c != '=' && cs.get(i + 1) == Some(&'=') {
                o.push('=');
                i += 1;
            }
            o.push(' ');
        } else {
            o.push(c);
        }
        i += 1;
    }
    o
}

/// The error for an action name the brain lacks, naming the closest one.
fn unknown_action(brain: &Brain, ln: usize, name: &str) -> CoreError {
    let hint = did_you_mean(name, brain.action_names(), "");
    err(ln, format!("unknown action '{name}'{hint}"))
}

/// Parse the routine lines against the brain the rest of the text made.
pub(crate) fn parse(lines: &[RLine], brain: &Brain) -> Result<Routine> {
    let mut r = Routine::default();
    let feats = brain.feature_names();
    let feature = |ln: usize, n: &str| -> Result<u32> {
        brain.feature_id(n).ok_or_else(|| {
            err(
                ln,
                format!(
                    "unknown feature '{n}'{}",
                    did_you_mean(
                        n,
                        brain.feature_names(),
                        " (declare it in 'features = ...' first)"
                    )
                ),
            )
        })
    };
    // Needs first: action lines may name a need declared further down only
    // if it was declared in the header, which comes first anyway.
    for l in lines {
        let w: Vec<&str> = l.text.split_whitespace().collect();
        if w.first() != Some(&"need") || w.get(2) != Some(&"decay") {
            continue;
        }
        let ln = l.ln;
        if l.after_action {
            return Err(err(
                ln,
                "'need <name> decay ...' lines go in the header, before the first action",
            ));
        }
        let name = w[1];
        if !plain(name) || name == "none" {
            return Err(err(
                ln,
                format!("need name '{name}' may only use letters, digits, '_', '-' and '.'"),
            ));
        }
        if r.needs.iter().any(|n| n.name == name) {
            return Err(err(ln, format!("need '{name}' is declared twice")));
        }
        if r.needs.len() >= MAX_NEEDS {
            return Err(err(ln, format!("more than {MAX_NEEDS} needs")));
        }
        let decay = number(ln, "decay", w.get(3).copied())?;
        if !(0.0..=1.0).contains(&decay) {
            return Err(err(ln, "decay must be between 0 and 1"));
        }
        let mut sat: Vec<(u32, f32)> = Vec::new();
        let mut rest = &w[4..];
        if let Some((&"satisfied_by", tail)) = rest.split_first() {
            rest = tail;
            if rest.is_empty() {
                return Err(err(ln, "expected 'satisfied_by <action> <amount> ...'"));
            }
            while let [v, a, tail @ ..] = rest {
                let vi = brain
                    .verb_id(v)
                    .ok_or_else(|| unknown_action(brain, ln, v))?;
                let amt = number(ln, v, Some(a))?;
                if !(amt > 0.0 && amt <= 1.0) {
                    return Err(err(
                        ln,
                        "a satisfied_by amount must be above 0 and at most 1",
                    ));
                }
                if sat.iter().any(|&(u, _)| u == vi) {
                    return Err(err(ln, format!("action '{v}' is listed twice")));
                }
                sat.push((vi, amt));
                rest = tail;
            }
        }
        if !rest.is_empty() {
            return Err(err(
                ln,
                "expected 'need <name> decay <number> [satisfied_by <action> <amount> ...]'",
            ));
        }
        r.needs.push(NeedDef {
            name: name.to_owned(),
            decay,
            satisfied_by: sat,
        });
        r.lines.needs.push(ln);
    }
    let cons = brain.scoring() == Scoring::Considerations;
    let _ = cons;
    for l in lines {
        let ln = l.ln;
        let text = l.text.as_str();
        let w: Vec<&str> = text.split_whitespace().collect();
        let head = w[0];
        let in_action = || -> Result<u32> {
            let a = l.action.as_deref().ok_or_else(|| {
                err(
                    ln,
                    format!("a '{head}' line belongs inside an action block"),
                )
            })?;
            brain.verb_id(a).ok_or_else(|| unknown_action(brain, ln, a))
        };
        match head {
            "need" if w.get(2) == Some(&"decay") => {}
            "need" | "feature" => {
                let action = in_action()?;
                let nname = if head == "feature" {
                    w[1].strip_prefix("need.").unwrap_or(w[1])
                } else {
                    w.get(1).copied().unwrap_or("")
                };
                let need = r.need_id(nname).ok_or_else(|| {
                    err(
                        ln,
                        format!(
                            "unknown need '{nname}' (declare it with 'need {nname} decay ...' in the header)"
                        ),
                    )
                })?;
                let weight = number(ln, "weight", w.get(2).copied())?;
                if weight.abs() > MAX_UTILITY_WEIGHT {
                    return Err(err(ln, "weight must be between -1000000 and 1000000"));
                }
                let curve = match w.get(3) {
                    None => None,
                    Some(&"curve") => Some(
                        CurveKind::parse_words(w[4..].iter().copied()).map_err(|m| err(ln, m))?,
                    ),
                    Some(o) => {
                        return Err(err(
                            ln,
                            format!(
                                "expected 'need <name> <weight> [curve <kind> ...]', got '{o}'"
                            ),
                        ))
                    }
                };
                if r.need_terms
                    .iter()
                    .any(|t| t.action == action && t.need == need)
                {
                    return Err(err(
                        ln,
                        format!(
                            "action '{}' reads need '{nname}' twice",
                            brain.action_names()[action as usize]
                        ),
                    ));
                }
                if r.need_terms.len() >= MAX_NEED_TERMS {
                    return Err(err(ln, format!("more than {MAX_NEED_TERMS} need terms")));
                }
                r.need_terms.push(NeedTerm {
                    action,
                    need,
                    weight,
                    curve,
                });
            }
            "issue" => {
                let action = in_action()?;
                let Some(&order) = w.get(1) else {
                    return Err(err(
                        ln,
                        "expected 'issue <order> [priority <n>] [expires <pulses>]'",
                    ));
                };
                if !plain(order) || order == "none" {
                    return Err(err(
                        ln,
                        format!(
                            "order name '{order}' may only use letters, digits, '_', '-' and '.'"
                        ),
                    ));
                }
                let (mut priority, mut expires) = (0u32, 1u32);
                let mut rest = &w[2..];
                while let [k, v, tail @ ..] = rest {
                    let n: u32 = v
                        .parse()
                        .map_err(|_| err(ln, format!("'{k}' needs a whole number, got '{v}'")))?;
                    match *k {
                        "priority" if n <= MAX_ORDER_PRIORITY => priority = n,
                        "expires" if (1..=MAX_ORDER_EXPIRY).contains(&n) => expires = n,
                        "priority" | "expires" => {
                            return Err(err(ln, format!("'{k}' is out of range")))
                        }
                        _ => {
                            return Err(err(
                                ln,
                                format!("expected 'priority' or 'expires', got '{k}'"),
                            ))
                        }
                    }
                    rest = tail;
                }
                if !rest.is_empty() {
                    return Err(err(
                        ln,
                        "expected 'issue <order> [priority <n>] [expires <pulses>]'",
                    ));
                }
                if r.issues.iter().any(|i| i.action == action) {
                    return Err(err(ln, "an action issues at most one order"));
                }
                r.issues.push(IssueRule {
                    action,
                    order: order.to_owned(),
                    code: order_code(order),
                    priority,
                    expires,
                });
                r.lines.issues.push(ln);
            }
            "schedule" => {
                if r.schedule.is_some() {
                    return Err(err(ln, "a brain has one 'schedule' line"));
                }
                let Some(&clock) = w.get(1) else {
                    return Err(err(
                        ln,
                        "expected 'schedule <clock feature> [period <n>] [offset <feature>]'",
                    ));
                };
                let clock = feature(ln, clock)?;
                let (mut period, mut offset) = (24.0f32, NO_ID);
                let mut rest = &w[2..];
                while let [k, v, tail @ ..] = rest {
                    match *k {
                        "period" => {
                            period = number(ln, "period", Some(v))?;
                            if !(period > 0.0 && period <= 1.0e6) {
                                return Err(err(ln, "period must be above 0 and at most 1000000"));
                            }
                        }
                        "offset" => offset = feature(ln, v)?,
                        _ => {
                            return Err(err(
                                ln,
                                format!("expected 'period' or 'offset', got '{k}'"),
                            ))
                        }
                    }
                    rest = tail;
                }
                if !rest.is_empty() {
                    return Err(err(
                        ln,
                        "expected 'schedule <clock feature> [period <n>] [offset <feature>]'",
                    ));
                }
                if offset == clock {
                    return Err(err(ln, "the offset must be another feature than the clock"));
                }
                r.schedule = Some(Schedule {
                    clock,
                    period,
                    offset,
                    blocks: Vec::new(),
                });
                r.lines.schedule = ln;
            }
            _ => {}
        }
    }
    // Blocks and order lines (after the schedule line wherever it is).
    for l in lines {
        let ln = l.ln;
        let w: Vec<&str> = l.text.split_whitespace().collect();
        match w[0] {
            "block" => {
                let Some(s) = r.schedule.as_mut() else {
                    return Err(err(
                        ln,
                        "a 'block' needs a 'schedule <clock feature> ...' line",
                    ));
                };
                let form = "expected 'block <from>..<to> <name> [legal ...; bias ...; for ...]'";
                let (Some(range), Some(name)) = (w.get(1), w.get(2)) else {
                    return Err(err(ln, form));
                };
                let Some((lo, hi)) = range.split_once("..") else {
                    return Err(err(ln, form));
                };
                let lo = number(ln, "block", Some(lo))?;
                let hi = number(ln, "block", Some(hi))?;
                if !(0.0..=s.period).contains(&lo) || !(0.0..=s.period).contains(&hi) || lo == hi {
                    return Err(err(
                        ln,
                        format!(
                            "a block runs between two different times from 0 to the period ({:?})",
                            s.period
                        ),
                    ));
                }
                if !plain(name) || s.blocks.iter().any(|b| b.name == *name) {
                    return Err(err(
                        ln,
                        format!("block name '{name}' is not a plain new name"),
                    ));
                }
                if s.blocks.len() >= MAX_BLOCKS {
                    return Err(err(ln, format!("more than {MAX_BLOCKS} blocks")));
                }
                let rest = l.text.splitn(4, char::is_whitespace).nth(3).unwrap_or("");
                let (effect, styles) = parse_effect(ln, &clause_words(rest), brain, true)?;
                s.blocks.push(Block {
                    name: (*name).to_owned(),
                    lo,
                    hi,
                    styles,
                    effect,
                });
                r.lines.blocks.push(ln);
            }
            "when" => {
                let sp = spaced(&l.text);
                let ws: Vec<&str> = sp.split_whitespace().collect();
                let form = "expected 'when order = <order|none> legal ...; bias ...'";
                let (Some(&"order"), Some(&"="), Some(&name)) = (ws.get(1), ws.get(2), ws.get(3))
                else {
                    return Err(err(ln, form));
                };
                if r.order_rules.len() >= MAX_ORDER_RULES {
                    return Err(err(
                        ln,
                        format!("more than {MAX_ORDER_RULES} 'when order' lines"),
                    ));
                }
                let (order, code) = if name == "none" {
                    (None, NO_ORDER)
                } else if plain(name) {
                    (Some(name.to_owned()), order_code(name))
                } else {
                    return Err(err(ln, form));
                };
                if r.order_rules.iter().any(|o| o.code == code) {
                    return Err(err(ln, format!("two 'when order = {name}' lines")));
                }
                let rest = ws[4..].join(" ");
                let (effect, _) = parse_effect(ln, &clause_words(&rest), brain, false)?;
                if effect.is_empty() {
                    return Err(err(ln, form));
                }
                r.order_rules.push(OrderRule {
                    order,
                    code,
                    effect,
                });
                r.lines.order_rules.push(ln);
            }
            "ignore_orders" => {
                if r.ignore.is_some() {
                    return Err(err(ln, "a brain has one 'ignore_orders' line"));
                }
                let form =
                    "expected 'ignore_orders when <feature> <op> <number> [and ...] cost <number>'";
                let sp = spaced(&l.text);
                let ws: Vec<&str> = sp.split_whitespace().collect();
                if ws.get(1) != Some(&"when") {
                    return Err(err(ln, form));
                }
                let mut rest = &ws[2..];
                let mut when = Vec::new();
                loop {
                    let (c, used) = match rest {
                        ["interrupt", ..] => (Condition::Interrupt(true), 1),
                        ["not", "interrupt", ..] => (Condition::Interrupt(false), 2),
                        [f, op, v, ..] => {
                            let op = CmpOp::parse(op).ok_or_else(|| err(ln, form))?;
                            let feature = feature(ln, f)?;
                            let value = number(ln, f, Some(v))?;
                            (Condition::Feature { feature, op, value }, 3)
                        }
                        _ => return Err(err(ln, form)),
                    };
                    if when.len() >= MAX_CONDITIONS {
                        return Err(err(ln, format!("at most {MAX_CONDITIONS} conditions")));
                    }
                    when.push(c);
                    rest = &rest[used..];
                    match rest.first() {
                        Some(&"and") => rest = &rest[1..],
                        _ => break,
                    }
                }
                let ["cost", c] = rest else {
                    return Err(err(ln, form));
                };
                let cost = number(ln, "cost", Some(c))?;
                if !(0.0..=MAX_UTILITY_WEIGHT).contains(&cost) {
                    return Err(err(ln, "cost must be between 0 and 1000000"));
                }
                r.ignore = Some(OrderOverride { when, cost });
                r.lines.ignore = ln;
            }
            _ => {}
        }
    }
    if let Some(s) = &r.schedule {
        if s.blocks.is_empty() {
            return Err(err(
                r.lines.schedule,
                "a schedule needs at least one 'block' line",
            ));
        }
    }
    let _ = feats;
    r.validate(
        brain.action_count() as usize,
        brain.feature_count() as usize,
        brain.style_count(),
    )?;
    Ok(r)
}

fn legal_text(l: &[bool], names: &[String]) -> String {
    let v: Vec<&str> = l
        .iter()
        .enumerate()
        .filter(|(_, &x)| x)
        .map(|(i, _)| names[i].as_str())
        .collect();
    v.join(", ")
}

fn effect_text(e: &Effect, names: &[String]) -> String {
    let mut parts = Vec::new();
    if let Some(l) = &e.legal {
        parts.push(format!("legal {}", legal_text(l, names)));
    }
    for &(v, b) in &e.bias {
        parts.push(format!("bias {} {b:?}", names[v as usize]));
    }
    parts.join("; ")
}

impl Routine {
    /// Header lines (`need` declarations).
    pub(crate) fn header_text(&self, actions: &[String]) -> String {
        let mut s = String::new();
        for n in &self.needs {
            s.push_str(&format!("need {} decay {:?}", n.name, n.decay));
            if !n.satisfied_by.is_empty() {
                s.push_str(" satisfied_by");
                for &(v, a) in &n.satisfied_by {
                    s.push_str(&format!(" {} {a:?}", actions[v as usize]));
                }
            }
            s.push('\n');
        }
        s
    }

    /// Lines inside action `v` (need terms, the issue line).
    pub(crate) fn action_text(&self, v: u32) -> String {
        let mut s = String::new();
        for t in self.need_terms.iter().filter(|t| t.action == v) {
            s.push_str(&format!(
                "  need {} {:?}",
                self.needs[t.need as usize].name, t.weight
            ));
            if let Some(c) = &t.curve {
                s.push_str(&format!(" curve {}", c.to_text()));
            }
            s.push('\n');
        }
        if let Some(i) = self.issue_of(v) {
            s.push_str(&format!(
                "  issue {} priority {} expires {}\n",
                i.order, i.priority, i.expires
            ));
        }
        s
    }

    /// The schedule, blocks, order rules and `ignore_orders` (the end of
    /// the file).
    pub(crate) fn tail_text(&self, brain: &Brain) -> String {
        let names = brain.action_names();
        let feats = brain.feature_names();
        let mut s = String::new();
        if let Some(sc) = &self.schedule {
            s.push_str(&format!(
                "\nschedule {} period {:?}",
                feats[sc.clock as usize], sc.period
            ));
            if sc.offset != NO_ID {
                s.push_str(&format!(" offset {}", feats[sc.offset as usize]));
            }
            s.push('\n');
            for b in &sc.blocks {
                s.push_str(&format!("block {:?}..{:?} {}", b.lo, b.hi, b.name));
                let mut e = effect_text(&b.effect, names);
                if b.styles != 0 {
                    let st: Vec<&str> = brain
                        .style_names()
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| b.styles & (1 << i) != 0)
                        .map(|(_, n)| n.as_str())
                        .collect();
                    if !e.is_empty() {
                        e.push_str("; ");
                    }
                    e.push_str(&format!("for {}", st.join(", ")));
                }
                if !e.is_empty() {
                    s.push(' ');
                    s.push_str(&e);
                }
                s.push('\n');
            }
        }
        if !self.order_rules.is_empty() || self.ignore.is_some() {
            s.push('\n');
        }
        for r in &self.order_rules {
            s.push_str(&format!(
                "when order = {} {}\n",
                r.order.as_deref().unwrap_or("none"),
                effect_text(&r.effect, names)
            ));
        }
        if let Some(o) = &self.ignore {
            s.push_str("ignore_orders when ");
            for (i, c) in o.when.iter().enumerate() {
                if i > 0 {
                    s.push_str(" and ");
                }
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
            s.push_str(&format!(" cost {:?}\n", o.cost));
        }
        s
    }
}

// ---------------------------------------------------------------------------
// Binary form (brain format 17).

fn put(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_name(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u16).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn put_effect(out: &mut Vec<u8>, e: &Effect) {
    match &e.legal {
        None => put(out, 0),
        Some(l) => {
            put(out, 1);
            for &x in l {
                put(out, u32::from(x));
            }
        }
    }
    put(out, e.bias.len() as u32);
    for &(v, b) in &e.bias {
        put(out, v);
        put(out, b.to_bits());
    }
}

/// Reads what [`Routine::write`] wrote (the brain reader's cursor).
pub(crate) trait Reader {
    fn u32(&mut self) -> Result<u32>;
    fn name(&mut self) -> Result<String>;
}

fn get_effect(r: &mut impl Reader, actions: usize) -> Result<Effect> {
    let bad = CoreError::InvalidBrain;
    let legal = match r.u32()? {
        0 => None,
        1 => {
            let mut l = Vec::with_capacity(actions);
            for _ in 0..actions {
                l.push(match r.u32()? {
                    0 => false,
                    1 => true,
                    _ => return Err(bad("bad routine legal flag")),
                });
            }
            Some(l)
        }
        _ => return Err(bad("bad routine legal flag")),
    };
    let n = r.u32()? as usize;
    if n > actions {
        return Err(bad("too many routine bias lines"));
    }
    let mut bias = Vec::with_capacity(n);
    for _ in 0..n {
        let v = r.u32()?;
        bias.push((v, f32::from_bits(r.u32()?)));
    }
    Ok(Effect { legal, bias })
}

impl Routine {
    /// Append the binary form.
    pub(crate) fn write(&self, out: &mut Vec<u8>) {
        match &self.schedule {
            None => put(out, 0),
            Some(s) => {
                put(out, 1);
                put(out, s.clock);
                put(out, s.period.to_bits());
                put(out, s.offset);
                put(out, s.blocks.len() as u32);
                for b in &s.blocks {
                    put_name(out, &b.name);
                    put(out, b.lo.to_bits());
                    put(out, b.hi.to_bits());
                    put(out, b.styles);
                    put_effect(out, &b.effect);
                }
            }
        }
        put(out, self.needs.len() as u32);
        for n in &self.needs {
            put_name(out, &n.name);
            put(out, n.decay.to_bits());
            put(out, n.satisfied_by.len() as u32);
            for &(v, a) in &n.satisfied_by {
                put(out, v);
                put(out, a.to_bits());
            }
        }
        put(out, self.need_terms.len() as u32);
        for t in &self.need_terms {
            put(out, t.action);
            put(out, t.need);
            put(out, t.weight.to_bits());
            match &t.curve {
                None => put(out, 0),
                Some(c) => {
                    put(out, 1);
                    c.encode(out);
                }
            }
        }
        put(out, self.issues.len() as u32);
        for i in &self.issues {
            put(out, i.action);
            put_name(out, &i.order);
            put(out, i.priority);
            put(out, i.expires);
        }
        put(out, self.order_rules.len() as u32);
        for o in &self.order_rules {
            match &o.order {
                None => put(out, 0),
                Some(n) => {
                    put(out, 1);
                    put_name(out, n);
                }
            }
            put_effect(out, &o.effect);
        }
        match &self.ignore {
            None => put(out, 0),
            Some(o) => {
                put(out, 1);
                put(out, o.cost.to_bits());
                put(out, o.when.len() as u32);
                for c in &o.when {
                    let (kind, feature, op, value) = match *c {
                        Condition::Feature { feature, op, value } => {
                            (0u32, feature, op.tag(), value)
                        }
                        Condition::Interrupt(true) => (1, 0, 0, 0.0),
                        Condition::Interrupt(false) => (2, 0, 0, 0.0),
                    };
                    put(out, kind);
                    put(out, feature);
                    put(out, op);
                    put(out, value.to_bits());
                }
            }
        }
    }

    /// Read the binary form (unchecked; the caller validates).
    pub(crate) fn read(r: &mut impl Reader, actions: usize) -> Result<Self> {
        let bad = CoreError::InvalidBrain;
        let mut out = Routine::default();
        match r.u32()? {
            0 => {}
            1 => {
                let clock = r.u32()?;
                let period = f32::from_bits(r.u32()?);
                let offset = r.u32()?;
                let n = r.u32()? as usize;
                if n > MAX_BLOCKS {
                    return Err(bad("too many schedule blocks"));
                }
                let mut blocks = Vec::with_capacity(n);
                for _ in 0..n {
                    let name = r.name()?;
                    let lo = f32::from_bits(r.u32()?);
                    let hi = f32::from_bits(r.u32()?);
                    let styles = r.u32()?;
                    let effect = get_effect(r, actions)?;
                    blocks.push(Block {
                        name,
                        lo,
                        hi,
                        styles,
                        effect,
                    });
                }
                out.schedule = Some(Schedule {
                    clock,
                    period,
                    offset,
                    blocks,
                });
            }
            _ => return Err(bad("bad schedule flag")),
        }
        let n = r.u32()? as usize;
        if n > MAX_NEEDS {
            return Err(bad("too many needs"));
        }
        for _ in 0..n {
            let name = r.name()?;
            let decay = f32::from_bits(r.u32()?);
            let k = r.u32()? as usize;
            if k > actions {
                return Err(bad("too many satisfied_by entries"));
            }
            let mut satisfied_by = Vec::with_capacity(k);
            for _ in 0..k {
                let v = r.u32()?;
                satisfied_by.push((v, f32::from_bits(r.u32()?)));
            }
            out.needs.push(NeedDef {
                name,
                decay,
                satisfied_by,
            });
        }
        let n = r.u32()? as usize;
        if n > MAX_NEED_TERMS {
            return Err(bad("too many need terms"));
        }
        for _ in 0..n {
            let action = r.u32()?;
            let need = r.u32()?;
            let weight = f32::from_bits(r.u32()?);
            let curve = match r.u32()? {
                0 => None,
                1 => {
                    let tag = r.u32()?;
                    let np = r.u32()? as usize;
                    if np > 2 * crate::curve::MAX_CURVE_POINTS {
                        return Err(bad("malformed curve"));
                    }
                    let mut p = Vec::with_capacity(np);
                    for _ in 0..np {
                        p.push(f32::from_bits(r.u32()?));
                    }
                    Some(CurveKind::decode(tag, &p)?)
                }
                _ => return Err(bad("bad need curve flag")),
            };
            out.need_terms.push(NeedTerm {
                action,
                need,
                weight,
                curve,
            });
        }
        let n = r.u32()? as usize;
        if n > actions {
            return Err(bad("too many issue lines"));
        }
        for _ in 0..n {
            let action = r.u32()?;
            let order = r.name()?;
            let priority = r.u32()?;
            let expires = r.u32()?;
            out.issues.push(IssueRule {
                action,
                code: order_code(&order),
                order,
                priority,
                expires,
            });
        }
        let n = r.u32()? as usize;
        if n > MAX_ORDER_RULES {
            return Err(bad("too many order rules"));
        }
        for _ in 0..n {
            let order = match r.u32()? {
                0 => None,
                1 => Some(r.name()?),
                _ => return Err(bad("bad order rule flag")),
            };
            let effect = get_effect(r, actions)?;
            out.order_rules.push(OrderRule {
                code: order.as_deref().map_or(NO_ORDER, order_code),
                order,
                effect,
            });
        }
        match r.u32()? {
            0 => {}
            1 => {
                let cost = f32::from_bits(r.u32()?);
                let n = r.u32()? as usize;
                if n > MAX_CONDITIONS {
                    return Err(bad("too many ignore_orders conditions"));
                }
                let mut when = Vec::with_capacity(n);
                for _ in 0..n {
                    let kind = r.u32()?;
                    let feature = r.u32()?;
                    let op = r.u32()?;
                    let value = f32::from_bits(r.u32()?);
                    when.push(match kind {
                        0 => Condition::Feature {
                            feature,
                            op: CmpOp::from_tag(op).ok_or(bad("bad condition operator"))?,
                            value,
                        },
                        1 => Condition::Interrupt(true),
                        2 => Condition::Interrupt(false),
                        _ => return Err(bad("bad ignore_orders condition")),
                    });
                }
                out.ignore = Some(OrderOverride { when, cost });
            }
            _ => return Err(bad("bad ignore_orders flag")),
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(lo: f32, hi: f32) -> Block {
        Block {
            name: "b".into(),
            lo,
            hi,
            styles: 0,
            effect: Effect::default(),
        }
    }

    #[test]
    fn blocks_are_half_open_and_wrap() {
        let day = block(9.0, 17.0);
        assert!(day.contains(9.0) && day.contains(16.999) && !day.contains(17.0));
        let night = block(22.0, 6.0);
        assert!(night.contains(22.0) && night.contains(23.5) && night.contains(0.0));
        assert!(night.contains(5.999) && !night.contains(6.0) && !night.contains(21.999));
        let s = Schedule {
            clock: 0,
            period: 24.0,
            offset: 1,
            blocks: vec![night, day],
        };
        assert_eq!(s.time(&[23.0, 12.0]), 11.0);
        assert_eq!(s.time(&[-1.0, 0.0]), 23.0);
        assert_eq!(s.time(&[48.0, 0.0]), 0.0);
        // A remainder a hair below zero rounds back up to the period: 0.
        assert_eq!(s.time(&[-1.0e-9, 0.0]), 0.0);
        assert_eq!(s.block_at(&[3.0, 0.0], 0), 0);
        assert_eq!(s.block_at(&[3.0, 12.0], 0), 1);
        assert_eq!(s.block_at(&[19.0, 0.0], 0), NO_ID);
        assert_eq!(s.block_at(&[f32::INFINITY, 0.0], 0), NO_ID);
    }

    #[test]
    fn needs_rise_and_fall_within_bounds() {
        let n = NeedDef {
            name: "hunger".into(),
            decay: 0.25,
            satisfied_by: vec![(2, 0.5)],
        };
        assert_eq!(n.step(0.0, 0), 0.25);
        assert_eq!(n.step(0.9, 0), 1.0);
        assert_eq!(n.step(0.1, 2), 0.0);
        assert_eq!(n.step(0.75, 2), 0.5);
    }

    #[test]
    fn the_board_resolves_competing_orders_the_same_in_any_order() {
        let post = |code, priority, issuer| OrderSlot {
            order_code: code,
            priority,
            issuer,
            reserved: 0,
            issued_pulse: 10,
            expires_pulse: 15,
        };
        let posts = [
            post(7, 1, 30),
            post(8, 2, 40),
            post(9, 2, 20),
            post(5, 0, 10),
        ];
        let mut results = Vec::new();
        for perm in [[0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2], [2, 0, 3, 1]] {
            let mut b = OrderBoard::new(2).unwrap();
            for &i in &perm {
                b.post(1, posts[i]);
            }
            b.commit(10);
            results.push(b.get(1).unwrap());
        }
        assert!(results.iter().all(|r| *r == results[0]));
        // Priority 2 twice: the lower issuer wins.
        assert_eq!(results[0].order_code, 9);
        let mut b = OrderBoard::new(1).unwrap();
        b.post(0, post(9, 2, 20));
        b.commit(10);
        assert!(!b.active(0, 10).is_some() && b.active(0, 11).is_some());
        assert!(b.active(0, 15).is_some() && b.active(0, 16).is_none());
        // A lower priority from someone else does not replace it...
        let mut low = post(4, 1, 1);
        low.issued_pulse = 11;
        low.expires_pulse = 20;
        b.post(0, low);
        b.commit(11);
        assert_eq!(b.get(0).unwrap().order_code, 9);
        // ...but the issuer itself may, and an expired order goes.
        let mut own = post(3, 0, 20);
        own.issued_pulse = 12;
        own.expires_pulse = 18;
        b.post(0, own);
        b.commit(12);
        assert_eq!(b.get(0).unwrap().order_code, 3);
        let mut later = post(4, 0, 99);
        later.issued_pulse = 20;
        later.expires_pulse = 21;
        b.post(0, later);
        b.commit(20);
        assert_eq!(b.get(0).unwrap().order_code, 4);
        // Two calls in one pulse resolve like one: the issuer of the slot
        // replaces its own order even when another issuer posted first.
        let mk = |code, priority, issuer| OrderSlot {
            order_code: code,
            priority,
            issuer,
            reserved: 0,
            issued_pulse: 30,
            expires_pulse: 40,
        };
        let mut one = b.clone();
        let mut two = b.clone();
        one.post(0, mk(6, 1, 50));
        one.post(0, mk(7, 0, 99));
        one.commit(30);
        two.post(0, mk(6, 1, 50));
        two.commit(30);
        two.post(0, mk(7, 0, 99));
        two.commit(30);
        assert_eq!(one.slots(), two.slots());
        assert_eq!(one.get(0).unwrap().order_code, 6);
    }

    #[test]
    fn order_codes_are_stable() {
        assert_eq!(order_code("fall_back"), order_code("fall_back"));
        assert_ne!(order_code("fall_back"), order_code("attack_point"));
        assert_ne!(order_code(""), NO_ORDER);
    }
}
