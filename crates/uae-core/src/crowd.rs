//! Machine-max crowd on the CPU thinker (build-order step 6): a time-budget
//! filler over a population of any size.
//!
//! A [`CrowdCursor`] walks the population round-robin. Each frame
//! [`crate::CpuThinker::think_budget`] decides as many NPCs as fit in the
//! frame's budget, starting where the last frame stopped, and returns. NPCs it
//! did not reach keep their last decision. There is no population cap: the
//! population is whatever the game sized its arrays for; the budget only
//! decides how many of them think this frame.
//!
//! The row cap adapts from measured time: a frame that overruns its budget
//! shrinks the next frame's cap, a frame that finishes early raises it. Within
//! a frame the filler also stops before a chunk that would not fit.
//!
//! Budgeted frames depend on timing, so which NPCs think in a given frame is
//! not repeatable. A game that needs repeatable results sets a fixed row count
//! ([`CrowdCursor::set_fixed_rows`]): every frame then decides exactly that
//! many NPCs, round-robin, whatever the time.

use crate::error::{CoreError, Result};
use crate::thinker::Decision;

/// Smoothing of the measured nanoseconds per row (weight of the newest chunk).
const NS_ALPHA: f64 = 0.25;
/// Plan to use this share of the budget, leaving room for timing noise.
const BUDGET_SHARE: f64 = 0.9;
/// Row cap of the first budgeted frame, before anything is measured.
pub const FIRST_FRAME_ROWS: u32 = 256;

/// Round-robin position and adaptive row cap for one population (one brain's
/// NPCs). Sized at creation; never allocates.
#[derive(Clone, Debug)]
pub struct CrowdCursor {
    population: u32,
    next: u32,
    row_cap: u32,
    fixed_rows: u32,
    ns_per_row: f64,
    overruns: u64,
    frames: u64,
}

/// What one [`crate::CpuThinker::think_budget`] frame did. `#[repr(C)]`, the
/// same layout as the C ABI's `UaeBudgetReport`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetReport {
    /// NPCs considered this frame (`rows_processed + rows_failed + rows_no_legal`).
    pub rows_decided: u32,
    /// Rows that received a new decision.
    pub rows_processed: u32,
    /// Rows with bad observation data (kept their decision).
    pub rows_failed: u32,
    /// Rows with no legal verb (kept their decision).
    pub rows_no_legal: u32,
    /// Sampled trace entries recorded this frame (all chunks, row order from `first_row`).
    pub trace_count: u32,
    /// Index of the first NPC decided this frame (the walk wraps at the population).
    pub first_row: u32,
    /// Index the next frame starts at.
    pub next_row: u32,
    /// Row cap the next budgeted frame plans with.
    pub next_row_cap: u32,
    /// Thinker calls this frame (more than one when the walk wraps or the
    /// frame is split to fit the budget or `max_batch`).
    pub chunks: u32,
    /// `1` if this frame took longer than its budget, else `0`.
    pub overrun: u32,
    /// The budget this frame was given (`0` in fixed-rows mode).
    pub budget_ns: u64,
    /// Measured time this frame took. Subtract it from a shared frame budget
    /// before the next brain's call.
    pub spent_ns: u64,
    /// The game's `state_version`, echoed for `apply_decisions`.
    pub state_version: u64,
}

/// Copy the NPCs a budgeted frame decided (`report.first_row`, wrapping,
/// for `report.rows_decided` rows) from `fresh` into `live`, only while the
/// game is still at the `state_version` the frame was computed for. The other
/// NPCs' entries in `live` are untouched. On a mismatch nothing is copied and
/// [`CoreError::StaleState`] is returned.
pub fn apply_budget(
    report: &BudgetReport,
    current_state_version: u64,
    fresh: &[Decision],
    live: &mut [Decision],
) -> Result<()> {
    let n = live.len();
    if fresh.len() != n {
        return Err(CoreError::LengthMismatch {
            expected: n,
            got: fresh.len(),
        });
    }
    let first = report.first_row as usize;
    let rows = report.rows_decided as usize;
    let covered = u64::from(report.rows_processed)
        + u64::from(report.rows_failed)
        + u64::from(report.rows_no_legal);
    // A real frame decides at least one row; a zeroed report (a failed call)
    // decides none and is refused, like `apply_decisions` refuses it.
    if n == 0 || rows == 0 || first >= n || rows > n || covered != rows as u64 {
        return Err(CoreError::InvalidShape(
            "budget report does not fit these decisions (different population)",
        ));
    }
    if report.state_version != current_state_version {
        return Err(CoreError::StaleState {
            result: report.state_version,
            current: current_state_version,
        });
    }
    let end = first + rows;
    if end <= n {
        live[first..end].copy_from_slice(&fresh[first..end]);
    } else {
        live[first..].copy_from_slice(&fresh[first..]);
        live[..end - n].copy_from_slice(&fresh[..end - n]);
    }
    Ok(())
}

impl CrowdCursor {
    /// A cursor over `population` NPCs (at least 1), starting at NPC 0, in
    /// budgeted mode.
    pub fn new(population: u32) -> Result<Self> {
        if population == 0 {
            return Err(CoreError::InvalidShape("crowd population must be >= 1"));
        }
        Ok(Self {
            population,
            next: 0,
            row_cap: FIRST_FRAME_ROWS.min(population),
            fixed_rows: 0,
            ns_per_row: 0.0,
            overruns: 0,
            frames: 0,
        })
    }

    /// NPCs in the population.
    pub fn population(&self) -> u32 {
        self.population
    }

    /// Index the next frame starts at.
    pub fn next_row(&self) -> u32 {
        self.next
    }

    /// Row cap the next budgeted frame plans with.
    pub fn row_cap(&self) -> u32 {
        self.row_cap
    }

    /// `0` = budgeted (the default). `n > 0` = decide exactly
    /// `min(n, population)` NPCs per frame, round-robin, ignoring time: same
    /// inputs, same NPCs, same decisions, every run.
    pub fn set_fixed_rows(&mut self, rows: u32) {
        self.fixed_rows = rows;
    }

    /// The fixed row count (`0` = budgeted).
    pub fn fixed_rows(&self) -> u32 {
        self.fixed_rows
    }

    /// Smoothed measured nanoseconds per row (`0` before the first frame).
    pub fn ns_per_row(&self) -> f64 {
        self.ns_per_row
    }

    /// Budgeted frames that took longer than their budget.
    pub fn overruns(&self) -> u64 {
        self.overruns
    }

    /// Frames run with this cursor.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Start the next frame at `row` (for example after the game reorders
    /// its NPCs). Out of range wraps.
    pub fn seek(&mut self, row: u32) {
        self.next = row % self.population;
    }

    /// Rows this frame should try, before the in-frame time check.
    ///
    /// This and the three methods after it are the building blocks of
    /// [`crate::CpuThinker::think_budget`], public so a filler that runs its
    /// chunks elsewhere (the helper process, `uae-remote`) walks the same
    /// cursor the same way: plan, `rows_fitting` per chunk, `measure` each
    /// chunk, `finish` the frame.
    pub fn plan_rows(&self) -> u32 {
        if self.fixed_rows > 0 {
            self.fixed_rows.min(self.population)
        } else {
            self.row_cap.min(self.population)
        }
    }

    /// Rows that fit in `left_ns` at the measured rate (`u32::MAX` before
    /// anything is measured).
    pub fn rows_fitting(&self, left_ns: f64) -> u32 {
        if self.ns_per_row <= 0.0 {
            return u32::MAX;
        }
        let r = (left_ns * BUDGET_SHARE / self.ns_per_row).floor();
        if r <= 0.0 {
            0
        } else if r >= f64::from(u32::MAX) {
            u32::MAX
        } else {
            r as u32
        }
    }

    /// Fold one chunk's measured time into the rate.
    pub fn measure(&mut self, rows: u32, ns: u64) {
        if rows == 0 {
            return;
        }
        let per = ns as f64 / f64::from(rows);
        self.ns_per_row = if self.ns_per_row <= 0.0 {
            per
        } else {
            self.ns_per_row + NS_ALPHA * (per - self.ns_per_row)
        };
    }

    /// End a frame: advance the walk and adapt the row cap. Returns whether
    /// the frame overran its budget.
    pub fn finish(&mut self, rows: u32, planned: u32, budget_ns: u64, spent_ns: u64) -> bool {
        self.frames += 1;
        self.next = ((u64::from(self.next) + u64::from(rows)) % u64::from(self.population)) as u32;
        if self.fixed_rows > 0 || budget_ns == 0 {
            return false;
        }
        let overrun = spent_ns > budget_ns;
        let spent = spent_ns.max(1) as f64;
        // Rows this frame's rate says would fill the budget.
        let fit = (f64::from(rows.max(1)) * budget_ns as f64 / spent * BUDGET_SHARE).floor();
        let fit = if fit >= f64::from(u32::MAX) {
            u32::MAX
        } else {
            fit as u32
        };
        if overrun {
            self.overruns += 1;
            // Shrink: never more rows than this frame managed.
            self.row_cap = fit.min(rows).max(1);
        } else if rows >= planned {
            // Finished every planned row early: grow, at most double per frame.
            self.row_cap = fit
                .min(planned.saturating_mul(2))
                .max(planned.saturating_add(1))
                .min(self.population);
        }
        // Stopped short of the plan by the in-frame check without overrunning:
        // the cap was right or high, keep it; the next frame stops early again.
        overrun
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overrun_shrinks_and_early_finish_grows_the_cap() {
        let mut c = CrowdCursor::new(10_000).unwrap();
        assert_eq!(c.plan_rows(), FIRST_FRAME_ROWS);
        // 256 rows in 100 us against a 1 ms budget: grows, at most double.
        assert!(!c.finish(256, 256, 1_000_000, 100_000));
        assert_eq!(c.row_cap(), 512);
        assert_eq!(c.next_row(), 256);
        // 512 rows took 2 ms against 1 ms: shrinks below what fit.
        assert!(c.finish(512, 512, 1_000_000, 2_000_000));
        assert_eq!(c.row_cap(), 230);
        assert_eq!(c.overruns(), 1);
        // Never past the population, and the walk wraps.
        let mut c = CrowdCursor::new(300).unwrap();
        c.finish(256, 256, 1_000_000, 1);
        assert_eq!(c.row_cap(), 300);
        c.finish(300, 300, 1_000_000, 1);
        assert_eq!(c.next_row(), 256);
        // Fixed mode never adapts.
        c.set_fixed_rows(7);
        assert_eq!(c.plan_rows(), 7);
        assert!(!c.finish(7, 7, 0, 99_999_999));
        assert_eq!(c.row_cap(), 300);
        assert!(CrowdCursor::new(0).is_err());
    }
}
