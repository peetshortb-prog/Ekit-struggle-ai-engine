//! Several brains share one tick budget (build-order step 6, rules item):
//! "Combat brains get a larger share than ambient brains. The split is data."
//!
//! A [`BudgetShares`] holds one weight per brain, set at init from the game's
//! data (numbers, or a text table of `name weight` lines). Each frame the game
//! calls [`BudgetShares::begin`] with the frame's budget, then for every brain
//! in order: [`BudgetShares::slice`] to get that brain's nanoseconds, the
//! brain's `think_budget` with that slice, and [`BudgetShares::spent`] with
//! the report's `spent_ns`. A brain's slice is its share of what is left:
//! `remaining_ns * weight / remaining_weights`, so time an early brain did not
//! use flows to the later ones and an overrun shrinks their slices instead of
//! the frame. A later brain whose slice reaches `0` sits the frame out
//! (`slice` returns `0`; `think_budget` would refuse a budget of 0, so the game
//! skips the call or uses fixed rows). Allocates at creation only.

use crate::error::{CoreError, Result};

/// Most brains one share table holds.
pub const MAX_SHARE_BRAINS: usize = 64;

/// What one frame of a share table did so far.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SharesReport {
    /// Nanoseconds the frame began with.
    pub budget_ns: u64,
    /// Nanoseconds reported spent so far this frame.
    pub spent_ns: u64,
    /// Nanoseconds still unassigned.
    pub remaining_ns: u64,
    /// Brains that have reported this frame.
    pub brains_done: u32,
    /// `1` if the spent time exceeded the frame's budget.
    pub overrun: u32,
    /// Frames begun.
    pub frames: u64,
    /// Frames that overran.
    pub overruns: u64,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

/// One tick budget split across brains by weight. See the module docs.
#[derive(Clone, Debug)]
pub struct BudgetShares {
    weights: Vec<f32>,
    names: Vec<String>,
    total_weight: f32,
    budget: u64,
    remaining: u64,
    spent: u64,
    remaining_weight: f32,
    next: usize,
    frames: u64,
    overruns: u64,
}

impl BudgetShares {
    /// One brain per weight (`1..=MAX_SHARE_BRAINS`, each finite and `> 0`),
    /// unnamed.
    pub fn new(weights: &[f32]) -> Result<Self> {
        let names = (0..weights.len()).map(|i| format!("brain{i}")).collect();
        Self::build(weights.to_vec(), names)
    }

    /// Parse a share table: one `name weight` per line, `#` comments and blank
    /// lines ignored, names unique. Example: `combat 3\nambient 1`.
    pub fn from_text(text: &str) -> Result<Self> {
        let mut weights = Vec::new();
        let mut names: Vec<String> = Vec::new();
        for (ln, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let mut it = line.split_whitespace();
            let (Some(name), Some(w), None) = (it.next(), it.next(), it.next()) else {
                return Err(CoreError::FileSyntax {
                    file: "shares",
                    line: ln + 1,
                    msg: "expected `name weight`".to_owned(),
                });
            };
            let w: f32 = w.parse().map_err(|_| CoreError::FileSyntax {
                file: "shares",
                line: ln + 1,
                msg: format!("bad weight '{w}'"),
            })?;
            if names.iter().any(|n| n == name) {
                return Err(CoreError::FileSyntax {
                    file: "shares",
                    line: ln + 1,
                    msg: format!("duplicate brain '{name}'"),
                });
            }
            if !(w.is_finite() && w > 0.0) {
                return Err(CoreError::FileSyntax {
                    file: "shares",
                    line: ln + 1,
                    msg: "weight must be finite and > 0".to_owned(),
                });
            }
            names.push(name.to_owned());
            weights.push(w);
        }
        Self::build(weights, names)
    }

    fn build(weights: Vec<f32>, names: Vec<String>) -> Result<Self> {
        if weights.is_empty() || weights.len() > MAX_SHARE_BRAINS {
            return Err(CoreError::InvalidShape("a share table holds 1..=64 brains"));
        }
        if weights.iter().any(|w| !(w.is_finite() && *w > 0.0)) {
            return Err(CoreError::InvalidShape(
                "every share weight must be finite and > 0",
            ));
        }
        let total_weight: f32 = weights.iter().sum();
        if !total_weight.is_finite() {
            return Err(CoreError::InvalidShape("share weights overflow"));
        }
        Ok(Self {
            weights,
            names,
            total_weight,
            budget: 0,
            remaining: 0,
            spent: 0,
            remaining_weight: total_weight,
            next: 0,
            frames: 0,
            overruns: 0,
        })
    }

    /// Brains in the table.
    pub fn count(&self) -> usize {
        self.weights.len()
    }

    /// Weight of brain `i` (`0.0` out of range).
    pub fn weight(&self, i: usize) -> f32 {
        self.weights.get(i).copied().unwrap_or(0.0)
    }

    /// Index of a named brain (from [`Self::from_text`]).
    pub fn id(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// Name of brain `i`.
    pub fn name(&self, i: usize) -> Option<&str> {
        self.names.get(i).map(String::as_str)
    }

    /// Start a frame of `budget_ns` (`> 0`). Brains not reported in the
    /// previous frame are simply dropped from it.
    pub fn begin(&mut self, budget_ns: u64) -> Result<()> {
        if budget_ns == 0 {
            return Err(CoreError::InvalidShape("frame budget must be > 0"));
        }
        self.budget = budget_ns;
        self.remaining = budget_ns;
        self.spent = 0;
        self.remaining_weight = self.total_weight;
        self.next = 0;
        self.frames += 1;
        Ok(())
    }

    /// Nanoseconds for brain `i` this frame: its share of what is left.
    /// Brains ask in order (`i` must be the next brain not yet reported);
    /// `0` means the earlier brains used the frame up and this one sits it
    /// out. Before the first `begin`: error.
    pub fn slice(&self, i: usize) -> Result<u64> {
        if self.frames == 0 {
            return Err(CoreError::InvalidShape("call begin() first"));
        }
        if i != self.next {
            return Err(CoreError::InvalidId(
                "brains take their slices in order, one per frame",
            ));
        }
        if i >= self.weights.len() {
            return Err(CoreError::InvalidId("brain index out of range"));
        }
        if self.remaining_weight <= 0.0 {
            return Ok(0);
        }
        let frac = f64::from(self.weights[i]) / f64::from(self.remaining_weight);
        let ns = (self.remaining as f64 * frac.clamp(0.0, 1.0)).floor();
        Ok(ns.min(self.remaining as f64) as u64)
    }

    /// Record what brain `i` spent (the report's `spent_ns`); `i` must be the
    /// brain whose slice was just taken. Returns `true` if the frame is now
    /// over budget.
    pub fn spent(&mut self, i: usize, spent_ns: u64) -> Result<bool> {
        if self.frames == 0 {
            return Err(CoreError::InvalidShape("call begin() first"));
        }
        if i != self.next || i >= self.weights.len() {
            return Err(CoreError::InvalidId(
                "brains report in order, one per frame",
            ));
        }
        self.spent = self.spent.saturating_add(spent_ns);
        let was_over = self.spent.saturating_sub(spent_ns) > self.budget;
        self.remaining = self.remaining.saturating_sub(spent_ns);
        self.remaining_weight -= self.weights[i];
        self.next += 1;
        let over = self.spent > self.budget;
        if over && !was_over {
            self.overruns += 1;
        }
        Ok(over)
    }

    /// Where the current frame stands.
    pub fn report(&self) -> SharesReport {
        SharesReport {
            reserved_tail: Default::default(),
            budget_ns: self.budget,
            spent_ns: self.spent,
            remaining_ns: self.remaining,
            brains_done: self.next as u32,
            overrun: u32::from(self.spent > self.budget),
            frames: self.frames,
            overruns: self.overruns,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_follow_the_weights_and_leftovers_flow_forward() {
        let mut s = BudgetShares::from_text("# combat first\ncombat 3\nambient 1\n\nui 1").unwrap();
        assert_eq!(s.count(), 3);
        assert_eq!(s.id("ambient"), Some(1));
        assert_eq!(s.name(2), Some("ui"));
        assert!(s.slice(0).is_err(), "begin first");
        s.begin(1_000_000).unwrap();
        assert_eq!(s.slice(0).unwrap(), 600_000);
        assert!(s.slice(1).is_err(), "in order");
        // Combat used only 100 us: the rest flows to the others, half each.
        assert!(!s.spent(0, 100_000).unwrap());
        assert_eq!(s.slice(1).unwrap(), 450_000);
        // Ambient overran its slice: ui gets what is left.
        assert!(!s.spent(1, 800_000).unwrap());
        assert_eq!(s.slice(2).unwrap(), 100_000);
        assert!(s.spent(2, 300_000).unwrap(), "now over the frame");
        let r = s.report();
        assert_eq!(
            (
                r.budget_ns,
                r.spent_ns,
                r.remaining_ns,
                r.brains_done,
                r.overrun,
                r.overruns
            ),
            (1_000_000, 1_200_000, 0, 3, 1, 1)
        );
        assert!(s.slice(3).is_err());
        // Next frame: a brain that eats everything leaves 0 for the rest.
        s.begin(1_000_000).unwrap();
        s.spent(0, 5_000_000).unwrap();
        assert_eq!(s.slice(1).unwrap(), 0);
        assert_eq!(s.report().frames, 2);

        assert!(BudgetShares::new(&[]).is_err());
        assert!(BudgetShares::new(&[1.0, 0.0]).is_err());
        assert!(BudgetShares::new(&[1.0, f32::NAN]).is_err());
        assert!(BudgetShares::new(&[1.0; MAX_SHARE_BRAINS + 1]).is_err());
        assert!(BudgetShares::from_text("combat 3\ncombat 1").is_err());
        assert!(BudgetShares::from_text("combat three").is_err());
        assert!(BudgetShares::from_text("combat 3 extra").is_err());
        assert!(BudgetShares::from_text("").is_err());
        let mut one = BudgetShares::new(&[2.0]).unwrap();
        assert!(one.begin(0).is_err());
        one.begin(7).unwrap();
        assert_eq!(one.slice(0).unwrap(), 7);
    }
}
