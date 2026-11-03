//! Modes: named states of an NPC (a stealth guard's `unaware`,
//! `suspicious`, `searching`, `alert`, `giving_up`) with transition rules,
//! hysteresis and per-mode verb sets, styles and biases.
//!
//! A brain declares `modes = a, b, c` in its header (the first is the
//! initial mode), a `mode <name>` block per mode that changes something, and
//! `transition` lines:
//!
//! ```text
//! modes = unaware, suspicious, alert
//! transition unaware -> suspicious when noise > 0.3
//! transition suspicious -> unaware when noise < 0.1 after 8 pulses
//! transition * -> alert when seen > 0.5
//! transition * -> alert when interrupt
//!
//! mode alert
//!   legal chase, shoot, take_cover
//!   style aggressive
//!   bias shoot 0.5
//!   min_stay 10
//! ```
//!
//! **Where the state lives.** The game owns each NPC's mode the way it owns
//! its verb clock: two words of the candidates row, `mode_id` (0 = the
//! initial mode) and `mode_age_pulses` (pulses the NPC has been decided in
//! that mode). Every think call, life or not, compact or full, takes them
//! in and gives the new pair out ([`ModeState`], one per row, from
//! [`crate::CpuThinker::row_modes`]); the game stores it and sends it back
//! next pulse. A zeroed row is an NPC in the initial mode that just
//! started, so a game that has never heard of modes, with a brain that has
//! none, sends zeros and loses nothing.
//!
//! **One step per pulse, before scoring.** For a row whose features are
//! valid (see [`Modes::step`]): the transitions are tried in file order and
//! the first that applies fires; at most one fires per pulse. A transition
//! applies when its `from` is the current mode (or `*`, any other mode),
//! every condition holds, the NPC has been in the mode at least `after`
//! pulses, and the mode's `min_stay` has run out (a transition with an
//! `interrupt` condition ignores `min_stay`: emergencies come first). Then
//! the row is scored in the new mode: its legal list narrowed to the
//! mode's `legal` verbs, scored with the mode's `style` (the brain's
//! `interrupt_style` still wins while the interrupt flag is up), and the
//! mode's `bias` lines added to their verbs' scores. Only exact `f32`
//! comparisons and integer counters: the same mode on every machine.

use crate::brain::NO_ID;

/// Most modes one brain may declare.
pub const MAX_MODES: usize = 32;
/// Most `transition` lines one brain may declare.
pub const MAX_TRANSITIONS: usize = 256;
/// Most conditions one transition may join with `and`.
pub const MAX_CONDITIONS: usize = 8;

/// A comparison in a transition condition.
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
}

impl CmpOp {
    /// The operator as written.
    pub fn as_str(self) -> &'static str {
        match self {
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
        }
    }

    /// Parse `<`, `<=`, `>` or `>=`.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "<" => CmpOp::Lt,
            "<=" => CmpOp::Le,
            ">" => CmpOp::Gt,
            ">=" => CmpOp::Ge,
            _ => return None,
        })
    }

    /// `x op value`; a NaN on either side is false.
    #[inline]
    pub fn holds(self, x: f32, value: f32) -> bool {
        match self {
            CmpOp::Lt => x < value,
            CmpOp::Le => x <= value,
            CmpOp::Gt => x > value,
            CmpOp::Ge => x >= value,
        }
    }

    pub(crate) fn tag(self) -> u32 {
        match self {
            CmpOp::Lt => 0,
            CmpOp::Le => 1,
            CmpOp::Gt => 2,
            CmpOp::Ge => 3,
        }
    }

    pub(crate) fn from_tag(t: u32) -> Option<Self> {
        Some(match t {
            0 => CmpOp::Lt,
            1 => CmpOp::Le,
            2 => CmpOp::Gt,
            3 => CmpOp::Ge,
            _ => return None,
        })
    }
}

/// One condition of a transition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Condition {
    /// `<feature> <op> <value>`: one of the game's features (after the
    /// adapter), compared exactly.
    Feature {
        /// Feature id.
        feature: u32,
        /// The comparison.
        op: CmpOp,
        /// The number it is compared with.
        value: f32,
    },
    /// `interrupt` (`true`) or `not interrupt` (`false`): the row's
    /// interrupt flag.
    Interrupt(bool),
}

impl Condition {
    /// Whether the condition holds for a row's `features` and interrupt flag.
    #[inline]
    pub fn holds(&self, features: &[f32], interrupt: bool) -> bool {
        match *self {
            Condition::Feature { feature, op, value } => features
                .get(feature as usize)
                .is_some_and(|&x| op.holds(x, value)),
            Condition::Interrupt(want) => interrupt == want,
        }
    }
}

/// One `transition <from|*> -> <to> [when ...] [after <n> pulses]` line.
#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    /// Mode it leaves, or [`NO_ID`] for `*` (any mode but `to`).
    pub from: u32,
    /// Mode it enters.
    pub to: u32,
    /// Conditions joined with `and` (all must hold; none = always).
    pub when: Vec<Condition>,
    /// Pulses the NPC must have been in the mode before this fires.
    pub after: u32,
}

impl Transition {
    /// Has an `interrupt` condition, so `min_stay` does not hold it back.
    pub fn urgent(&self) -> bool {
        self.when.contains(&Condition::Interrupt(true))
    }
}

/// One mode: what changes while an NPC is in it.
#[derive(Clone, Debug, PartialEq)]
pub struct ModeDef {
    /// Mode name.
    pub name: String,
    /// Per brain action: may it be played in this mode (`legal` line).
    /// `None` = every verb the game allows.
    pub legal: Option<Vec<bool>>,
    /// Style the mode scores with ([`NO_ID`] = the row's own).
    pub style: u32,
    /// `bias <verb> <b>` lines: added to that verb's score, in file order.
    pub bias: Vec<(u32, f32)>,
    /// Pulses an NPC stays before any non-interrupt transition may take it
    /// out (`0` = none).
    pub min_stay: u32,
}

impl ModeDef {
    /// A mode named `name` that changes nothing.
    pub fn plain(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            legal: None,
            style: NO_ID,
            bias: Vec::new(),
            min_stay: 0,
        }
    }

    /// May verb `v` be played in this mode?
    #[inline]
    pub fn allows(&self, v: usize) -> bool {
        self.legal
            .as_ref()
            .is_none_or(|l| l.get(v).copied().unwrap_or(false))
    }
}

/// A brain's modes and transitions; empty for a brain without modes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Modes {
    /// The modes, initial first (id = index).
    pub modes: Vec<ModeDef>,
    /// Transition lines, in file order (evaluated in this order).
    pub transitions: Vec<Transition>,
}

/// One row's mode after a think call. A failed row keeps its state
/// (`mode_id` and `mode_age_pulses` as sent, no transition). All zero for a
/// brain without modes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModeState {
    /// The mode the row was decided in (after any transition). Send it back
    /// as the row's `mode_id` next pulse.
    pub mode_id: u32,
    /// Pulses decided in `mode_id`, this one included (1 on the pulse a
    /// transition entered it). Send it back as `mode_age_pulses`.
    pub mode_age_pulses: u32,
    /// The mode the row was in before this pulse (`mode_id` when no
    /// transition fired).
    pub from_mode_id: u32,
    /// The transition that fired, counted from 1 in file order; 0 = none.
    pub transition: u32,
    /// Reserved for fields added later; always written as 0.
    pub reserved_tail: [u32; 4],
}

impl Modes {
    /// Does the brain declare modes?
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.modes.is_empty()
    }

    /// Number of modes.
    #[inline]
    pub fn count(&self) -> u32 {
        self.modes.len() as u32
    }

    /// Mode id by name.
    pub fn id(&self, name: &str) -> Option<u32> {
        self.modes
            .iter()
            .position(|m| m.name == name)
            .map(|i| i as u32)
    }

    /// One pulse of the mode machine for a row in `mode` for `age` pulses,
    /// with `features` (the game's features after the adapter) and the
    /// row's interrupt flag. `mode` must be a valid id. Pure: the same
    /// inputs give the same state everywhere.
    ///
    /// The transitions are tried in file order; the first that applies
    /// fires (at most one per pulse):
    /// 1. `from` is `mode`, or `*` and `to` is not `mode`;
    /// 2. `age >= min_stay` of `mode`, unless the transition has an
    ///    `interrupt` condition;
    /// 3. `age >= after`;
    /// 4. every condition holds.
    ///
    /// Fired: the new mode at age 1. Otherwise the same mode at `age + 1`
    /// (saturating).
    pub fn step(&self, features: &[f32], interrupt: bool, mode: u32, age: u32) -> ModeState {
        let min_stay = self.modes.get(mode as usize).map_or(0, |m| m.min_stay);
        for (i, t) in self.transitions.iter().enumerate() {
            if !self.applies(t, mode, age, min_stay) {
                continue;
            }
            if t.when.iter().all(|c| c.holds(features, interrupt)) {
                return ModeState {
                    mode_id: t.to,
                    mode_age_pulses: 1,
                    from_mode_id: mode,
                    transition: i as u32 + 1,
                    reserved_tail: [0; 4],
                };
            }
        }
        ModeState {
            mode_id: mode,
            mode_age_pulses: age.saturating_add(1),
            from_mode_id: mode,
            transition: 0,
            reserved_tail: [0; 4],
        }
    }

    /// Rules 1 to 3 of [`Self::step`] (everything but the conditions).
    fn applies(&self, t: &Transition, mode: u32, age: u32, min_stay: u32) -> bool {
        (t.from == mode || t.from == NO_ID)
            && t.to != mode
            && (age >= min_stay || t.urgent())
            && age >= t.after
    }

    /// Why each transition did or did not fire this pulse (for
    /// [`crate::explain`]): the same walk as [`Self::step`].
    pub fn check(
        &self,
        features: &[f32],
        interrupt: bool,
        mode: u32,
        age: u32,
    ) -> Vec<TransitionCheck> {
        let min_stay = self.modes.get(mode as usize).map_or(0, |m| m.min_stay);
        let mut fired = false;
        self.transitions
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let from_matches = (t.from == mode || t.from == NO_ID) && t.to != mode;
                let held = from_matches && age < min_stay && !t.urgent();
                let waiting = from_matches && age < t.after;
                let conditions: Vec<ConditionCheck> = t
                    .when
                    .iter()
                    .map(|c| ConditionCheck {
                        condition: *c,
                        value: match *c {
                            Condition::Feature { feature, .. } => {
                                features.get(feature as usize).copied().unwrap_or(f32::NAN)
                            }
                            Condition::Interrupt(_) => f32::from(u8::from(interrupt)),
                        },
                        holds: c.holds(features, interrupt),
                    })
                    .collect();
                let ok = from_matches
                    && !held
                    && !waiting
                    && conditions.iter().all(|c| c.holds)
                    && !fired;
                fired |= ok;
                TransitionCheck {
                    transition: i as u32 + 1,
                    from_matches,
                    held_by_min_stay: held,
                    waiting_after: waiting,
                    conditions,
                    fired: ok,
                }
            })
            .collect()
    }

    /// Modes reachable from the initial mode through the transitions.
    pub fn reachable(&self) -> Vec<bool> {
        let n = self.modes.len();
        let mut seen = vec![false; n];
        if n == 0 {
            return seen;
        }
        seen[0] = true;
        let mut changed = true;
        while changed {
            changed = false;
            for t in &self.transitions {
                let from_ok = if t.from == NO_ID {
                    seen.iter()
                        .enumerate()
                        .any(|(m, &s)| s && m != t.to as usize)
                } else {
                    seen.get(t.from as usize).copied().unwrap_or(false)
                };
                if from_ok && !seen[t.to as usize] {
                    seen[t.to as usize] = true;
                    changed = true;
                }
            }
        }
        seen
    }
}

/// One condition of a transition, checked for one row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConditionCheck {
    /// The condition.
    pub condition: Condition,
    /// The value it read: the feature, or 1 / 0 for the interrupt flag.
    pub value: f32,
    /// Whether it held.
    pub holds: bool,
}

/// One transition, checked for one row.
#[derive(Clone, Debug, PartialEq)]
pub struct TransitionCheck {
    /// Its number, from 1 in file order.
    pub transition: u32,
    /// Its `from` is the row's mode (or `*`) and its `to` is another mode.
    pub from_matches: bool,
    /// Held back by the current mode's `min_stay`.
    pub held_by_min_stay: bool,
    /// Held back by its own `after`.
    pub waiting_after: bool,
    /// Each condition.
    pub conditions: Vec<ConditionCheck>,
    /// It fired (the first one that could).
    pub fired: bool,
}

impl ModeState {
    /// The state of a row that was not decided: what it sent, no transition.
    pub fn kept(mode_id: u32, mode_age_pulses: u32) -> Self {
        Self {
            mode_id,
            mode_age_pulses,
            from_mode_id: mode_id,
            transition: 0,
            reserved_tail: [0; 4],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn machine() -> Modes {
        let mut calm = ModeDef::plain("calm");
        calm.min_stay = 0;
        let mut alert = ModeDef::plain("alert");
        alert.min_stay = 3;
        Modes {
            modes: vec![calm, alert],
            transitions: vec![
                Transition {
                    from: 0,
                    to: 1,
                    when: vec![Condition::Feature {
                        feature: 0,
                        op: CmpOp::Gt,
                        value: 0.5,
                    }],
                    after: 0,
                },
                Transition {
                    from: 1,
                    to: 0,
                    when: vec![Condition::Feature {
                        feature: 0,
                        op: CmpOp::Lt,
                        value: 0.2,
                    }],
                    after: 0,
                },
                Transition {
                    from: NO_ID,
                    to: 0,
                    when: vec![Condition::Interrupt(true)],
                    after: 0,
                },
            ],
        }
    }

    #[test]
    fn hysteresis_and_min_stay() {
        let m = machine();
        let s = m.step(&[0.9], false, 0, 0);
        assert_eq!((s.mode_id, s.mode_age_pulses, s.transition), (1, 1, 1));
        // Quiet again, but alert holds for 3 pulses.
        let s = m.step(&[0.0], false, 1, 1);
        assert_eq!((s.mode_id, s.mode_age_pulses, s.transition), (1, 2, 0));
        let s = m.step(&[0.0], false, 1, 3);
        assert_eq!((s.mode_id, s.mode_age_pulses, s.transition), (0, 1, 2));
        // Between the thresholds nothing moves (hysteresis).
        let s = m.step(&[0.3], false, 1, 5);
        assert_eq!(s.mode_id, 1);
        // An interrupt condition ignores min_stay.
        let s = m.step(&[0.3], true, 1, 1);
        assert_eq!((s.mode_id, s.transition, s.from_mode_id), (0, 3, 1));
        // NaN never satisfies a comparison.
        assert_eq!(m.step(&[f32::NAN], false, 0, 0).mode_id, 0);
        let c = m.check(&[0.0], false, 1, 1);
        assert!(c[1].held_by_min_stay && !c[1].fired && !c[0].from_matches);
        assert_eq!(m.reachable(), vec![true, true]);
    }
}
