//! Machine-max crowd on the CPU thinker: a time-budget
//! filler over a population of any size.
//!
//! A [`CrowdCursor`] walks the population round-robin. Each frame
//! [`crate::CpuThinker::think_budget`] decides as many NPCs as fit in the
//! frame's budget, starting where the last frame stopped, and returns. NPCs it
//! did not reach keep their last decision. There is no population cap: the
//! population is whatever the game sized its arrays for; the budget only
//! decides how many of them think this frame.
//!
//! A new cursor decides a fixed number of NPCs per frame
//! ([`DEFAULT_FIXED_ROWS`], or [`CrowdCursor::set_fixed_rows`]): every frame
//! decides exactly that many, round-robin, whatever the time, so the same
//! inputs give the same NPCs and the same decisions on every run.
//!
//! The wall-clock budget is an explicit opt-in
//! ([`CrowdCursor::with_wall_clock_budget`],
//! [`CrowdCursor::set_wall_clock_budget`]): the row cap then adapts from
//! measured time (a frame that overruns its budget shrinks the next frame's
//! cap, a frame that finishes early raises it) and within a frame the filler
//! stops before a chunk that would not fit. Which NPCs think in such a frame
//! depends on the machine's speed and load, so it is not repeatable; the
//! frame's [`BudgetReport::wall_clock`] is `1`. Lockstep games and replays
//! keep the fixed default.
//!
//! Priority mode ([`CrowdCursor::with_priority`]) replaces the round-robin
//! walk: the game gives each NPC a priority (camera, combat, quest ...), and
//! each frame the filler decides the rows with the highest `priority +
//! starvation_boost * frames_since_think`. The age term guarantees that the
//! same near NPCs cannot eat every frame: an NPC's score grows every frame it
//! waits, so it is reached within about `(highest priority - its priority) /
//! boost` frames plus the drain. That holds while priorities stay within
//! about 2^24 boost units of each other (f32 precision; the age saturates at
//! `u32::MAX`); a game that uses wild priority ranges raises the boost. The chosen rows are gathered into a scratch sized at
//! creation (no allocation per frame), decided most important first, and
//! their decisions scattered back; [`CrowdCursor::decided_rows`] lists them
//! and [`apply_budget_rows`] applies them. Same priorities, same ages, same
//! rows: fixed-rows mode stays repeatable.

use crate::error::{CoreError, Result};
use crate::thinker::{Decision, NpcCandidates, MAX_POPULATION};

/// Most raw floats in a priority crowd's scratch (`rows * row_stride`): 1 GiB,
/// the replay ring's bound. Checked before anything is allocated.
const MAX_PRIORITY_SCRATCH_FLOATS: usize = (1 << 30) / std::mem::size_of::<f32>();

/// Default starvation boost per frame waited (priority units).
pub const DEFAULT_STARVATION_BOOST: f32 = 1.0;

/// Smoothing of the measured nanoseconds per row (weight of the newest chunk).
const NS_ALPHA: f64 = 0.25;
/// Plan to use this share of the budget, leaving room for timing noise.
const BUDGET_SHARE: f64 = 0.9;
/// Row cap of the first budgeted frame, before anything is measured.
pub const FIRST_FRAME_ROWS: u32 = 256;
/// NPCs per frame of a new cursor (at most its population): fixed, not
/// timed.
pub const DEFAULT_FIXED_ROWS: u32 = FIRST_FRAME_ROWS;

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
    priority: Option<Priority>,
}

/// Priority mode state: priorities and ages per NPC, the selection and the
/// gather scratch, all sized at creation.
#[derive(Clone, Debug)]
struct Priority {
    prio: Vec<f32>,
    age: Vec<u32>,
    boost: f32,
    /// Row indices; after `select`, the first `selected` are the frame's rows
    /// in decreasing score, the rest the unselected ones in any order.
    order: Vec<u32>,
    selected: usize,
    /// Rows decided last frame (`order[..decided]`).
    decided: usize,
    max_rows: usize,
    stride: usize,
    raw: Vec<f32>,
    cands: Vec<NpcCandidates>,
    decs: Vec<Decision>,
}

/// What one [`crate::CpuThinker::think_budget`] frame did. `#[repr(C)]`, the
/// same layout as the C ABI's `EktBudgetReport`.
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
    /// `1` if measured time chose how many NPCs this frame decided (a
    /// wall-clock budget cursor): the frame is not repeatable. `0` for a
    /// fixed-rows frame. (Was the first reserved word, always 0.)
    pub wall_clock: u32,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail2: [u32; 7],
}

/// `n` copies of `v`, or `None` if the memory is not there.
fn filled<T: Clone>(n: usize, v: T) -> Option<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n).ok()?;
    out.resize(n, v);
    Some(out)
}

/// Copy the NPCs a priority frame decided (`rows`, from
/// [`CrowdCursor::decided_rows`]) from `fresh` into `live`, only while the
/// game is still at the `state_version` the frame was computed for. The other
/// NPCs' entries in `live` are untouched. `rows.len()` must be
/// `report.rows_decided`; a row out of range refuses the whole call before
/// anything is copied. On a version mismatch nothing is copied and
/// [`CoreError::StaleState`] is returned.
pub fn apply_budget_rows(
    report: &BudgetReport,
    current_state_version: u64,
    rows: &[u32],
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
    let covered = u64::from(report.rows_processed)
        + u64::from(report.rows_failed)
        + u64::from(report.rows_no_legal);
    if report.first_row != u32::MAX
        || rows.is_empty()
        || rows.len() != report.rows_decided as usize
        || covered != u64::from(report.rows_decided)
        || rows.iter().any(|&r| r as usize >= n)
    {
        return Err(CoreError::InvalidShape(
            "budget report does not fit these rows (different population or frame)",
        ));
    }
    if report.state_version != current_state_version {
        return Err(CoreError::StaleState {
            result: report.state_version,
            current: current_state_version,
        });
    }
    for &r in rows {
        live[r as usize] = fresh[r as usize];
    }
    Ok(())
}

/// Copy the NPCs a budgeted frame decided (`report.first_row`, wrapping,
/// for `report.rows_decided` rows) from `fresh` into `live`, only while the
/// game is still at the `state_version` the frame was computed for. The other
/// NPCs' entries in `live` are untouched. On a mismatch nothing is copied and
/// [`CoreError::StaleState`] is returned. A priority frame
/// (`first_row == u32::MAX`) is refused: use [`apply_budget_rows`].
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
    if report.first_row == u32::MAX
        || n == 0
        || rows == 0
        || first >= n
        || rows > n
        || covered != rows as u64
    {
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
    /// A cursor over `population` NPCs (at least 1), starting at NPC 0,
    /// deciding [`DEFAULT_FIXED_ROWS`] (at most `population`) NPCs per frame
    /// whatever the time: repeatable. See [`Self::with_wall_clock_budget`]
    /// for a timed cursor.
    pub fn new(population: u32) -> Result<Self> {
        if population == 0 {
            return Err(CoreError::InvalidShape("crowd population must be >= 1"));
        }
        Ok(Self {
            population,
            next: 0,
            row_cap: FIRST_FRAME_ROWS.min(population),
            fixed_rows: DEFAULT_FIXED_ROWS,
            ns_per_row: 0.0,
            overruns: 0,
            frames: 0,
            priority: None,
        })
    }

    /// A cursor over `population` NPCs whose frames decide as many NPCs as
    /// fit the frame's `budget_ns`, measured with the wall clock (see the
    /// module docs). Not repeatable: use it only where a frame-rate budget
    /// matters more than identical runs.
    pub fn with_wall_clock_budget(population: u32) -> Result<Self> {
        let mut c = Self::new(population)?;
        c.set_wall_clock_budget();
        Ok(c)
    }

    /// Switch to the wall-clock budget ([`Self::with_wall_clock_budget`]).
    pub fn set_wall_clock_budget(&mut self) {
        self.fixed_rows = 0;
    }

    /// Whether frames are sized by the wall clock (not repeatable).
    pub fn is_wall_clock(&self) -> bool {
        self.fixed_rows == 0
    }

    /// A cursor in priority mode (see the module docs): at most `max_rows`
    /// NPCs per frame (`1..`), gathered into a scratch of `max_rows` rows of
    /// `row_stride` raw floats (the stride the filler will be given; `0` when
    /// the brain's features are passed directly is not allowed, pass the
    /// feature count). Every priority starts at `0`, every age at `0`, the
    /// starvation boost at [`DEFAULT_STARVATION_BOOST`]. Allocates here only.
    /// `population` is at most [`MAX_POPULATION`] and the scratch at most
    /// 1 GiB (`min(max_rows, population) * row_stride` floats); more is
    /// `CapacityExceeded` before anything is allocated.
    /// A waiting NPC is reached within about `(highest priority - its
    /// priority) / boost` frames plus the drain (see the module docs).
    pub fn with_priority(population: u32, max_rows: u32, row_stride: usize) -> Result<Self> {
        let mut c = Self::new(population)?;
        if max_rows == 0 || row_stride == 0 {
            return Err(CoreError::InvalidShape(
                "priority crowd needs max_rows >= 1 and row_stride >= 1",
            ));
        }
        if population > MAX_POPULATION {
            return Err(CoreError::CapacityExceeded(
                "priority crowd population above MAX_POPULATION (1048576)",
            ));
        }
        let rows = (max_rows.min(population)) as usize;
        let raw_len = rows
            .checked_mul(row_stride)
            .ok_or(CoreError::CapacityExceeded(
                "priority scratch size overflow",
            ))?;
        if raw_len > MAX_PRIORITY_SCRATCH_FLOATS {
            return Err(CoreError::CapacityExceeded(
                "priority scratch (rows * row_stride floats) over 1 GiB",
            ));
        }
        let oom = || CoreError::CapacityExceeded("not enough memory for the priority crowd");
        let n = population as usize;
        c.priority = Some(Priority {
            prio: filled(n, 0.0f32).ok_or_else(oom)?,
            age: filled(n, 0u32).ok_or_else(oom)?,
            boost: DEFAULT_STARVATION_BOOST,
            order: {
                let mut o = filled(n, 0u32).ok_or_else(oom)?;
                for (i, v) in o.iter_mut().enumerate() {
                    *v = i as u32;
                }
                o
            },
            selected: 0,
            decided: 0,
            max_rows: rows,
            stride: row_stride,
            raw: filled(raw_len, 0.0f32).ok_or_else(oom)?,
            cands: filled(rows, NpcCandidates::default()).ok_or_else(oom)?,
            decs: filled(rows, Decision::default()).ok_or_else(oom)?,
        });
        Ok(c)
    }

    /// Whether this cursor is in priority mode.
    pub fn is_prioritized(&self) -> bool {
        self.priority.is_some()
    }

    /// Priority mode: the most rows one frame gathers.
    pub fn max_rows(&self) -> u32 {
        self.priority
            .as_ref()
            .map_or(self.population, |p| p.max_rows as u32)
    }

    /// Priority mode: the raw row stride the scratch was sized for.
    pub fn row_stride(&self) -> usize {
        self.priority.as_ref().map_or(0, |p| p.stride)
    }

    /// Set one NPC's priority (any finite number; the game's units). Not in
    /// priority mode or out of range: error. Allocates nothing.
    pub fn set_priority(&mut self, row: u32, priority: f32) -> Result<()> {
        let p = self.priority.as_mut().ok_or(CoreError::InvalidShape(
            "cursor is not in priority mode (CrowdCursor::with_priority)",
        ))?;
        let slot = p
            .prio
            .get_mut(row as usize)
            .ok_or(CoreError::InvalidId("row out of range"))?;
        if !priority.is_finite() {
            return Err(CoreError::InvalidShape("priority must be finite"));
        }
        *slot = priority;
        Ok(())
    }

    /// Set every NPC's priority from a slice of `population` values. A
    /// non-finite value refuses the whole call. Allocates nothing.
    pub fn set_priorities(&mut self, priorities: &[f32]) -> Result<()> {
        let p = self.priority.as_mut().ok_or(CoreError::InvalidShape(
            "cursor is not in priority mode (CrowdCursor::with_priority)",
        ))?;
        if priorities.len() != p.prio.len() {
            return Err(CoreError::LengthMismatch {
                expected: p.prio.len(),
                got: priorities.len(),
            });
        }
        if priorities.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidShape("priority must be finite"));
        }
        p.prio.copy_from_slice(priorities);
        Ok(())
    }

    /// One NPC's priority (`0.0` outside priority mode or out of range).
    pub fn priority(&self, row: u32) -> f32 {
        self.priority
            .as_ref()
            .and_then(|p| p.prio.get(row as usize).copied())
            .unwrap_or(0.0)
    }

    /// Frames since the NPC was last decided (`0` outside priority mode).
    pub fn frames_since_think(&self, row: u32) -> u32 {
        self.priority
            .as_ref()
            .and_then(|p| p.age.get(row as usize).copied())
            .unwrap_or(0)
    }

    /// Priority units added per frame an NPC waits (`>= 0`, finite). `0`
    /// turns starvation protection off: pure priority order.
    pub fn set_starvation_boost(&mut self, boost_per_frame: f32) -> Result<()> {
        let p = self.priority.as_mut().ok_or(CoreError::InvalidShape(
            "cursor is not in priority mode (CrowdCursor::with_priority)",
        ))?;
        if !(boost_per_frame.is_finite() && boost_per_frame >= 0.0) {
            return Err(CoreError::InvalidShape(
                "starvation boost must be finite and >= 0",
            ));
        }
        p.boost = boost_per_frame;
        Ok(())
    }

    /// The starvation boost per frame (`0.0` outside priority mode).
    pub fn starvation_boost(&self) -> f32 {
        self.priority.as_ref().map_or(0.0, |p| p.boost)
    }

    /// Priority mode: the rows the last frame decided, most important first
    /// (`report.rows_decided` of them). Empty outside priority mode or before
    /// the first frame. Valid until the next frame.
    pub fn decided_rows(&self) -> &[u32] {
        match &self.priority {
            Some(p) => &p.order[..p.decided],
            None => &[],
        }
    }

    /// Priority mode, filler building block: pick this frame's `n` rows
    /// (`n <= max_rows`) by `priority + boost * age`, ties by lower index, in
    /// decreasing score. Nothing is aged yet; see [`Self::scatter`].
    /// Outside priority mode: no-op.
    pub fn select(&mut self, n: usize) {
        let Some(p) = self.priority.as_mut() else {
            return;
        };
        let n = n.min(p.max_rows).min(p.order.len());
        // Highest score first, lower index first on a tie: a total order, so
        // the selection is a pure function of priorities and ages.
        let (prio, age, boost) = (&p.prio, &p.age, p.boost);
        let sc = |r: u32| prio[r as usize] + boost * age[r as usize] as f32;
        let cmp = |a: &u32, b: &u32| {
            let (sa, sb) = (sc(*a), sc(*b));
            sb.partial_cmp(&sa)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(b))
        };
        if n < p.order.len() {
            p.order.select_nth_unstable_by(n, cmp);
        }
        // Order the chosen rows: the budget cut drops the least important.
        p.order[..n].sort_unstable_by(cmp);
        p.selected = n;
        p.decided = 0;
    }

    /// Priority mode, filler building block: the number of rows [`Self::select`]
    /// chose this frame.
    pub fn selected(&self) -> usize {
        self.priority.as_ref().map_or(0, |p| p.selected)
    }

    /// Priority mode, filler building block: copy the selected rows' raw
    /// fields (`stride` floats each), candidates and current decisions from
    /// the population arrays into the scratch. Lengths must match the
    /// population (`raw.len() == population * stride`).
    pub fn gather(
        &mut self,
        raw: &[f32],
        candidates: &[NpcCandidates],
        decisions: &[Decision],
    ) -> Result<()> {
        let p = self.priority.as_mut().ok_or(CoreError::InvalidShape(
            "cursor is not in priority mode (CrowdCursor::with_priority)",
        ))?;
        let n = p.prio.len();
        if candidates.len() != n || decisions.len() != n {
            return Err(CoreError::LengthMismatch {
                expected: n,
                got: candidates.len().min(decisions.len()),
            });
        }
        if raw.len() != n * p.stride {
            return Err(CoreError::LengthMismatch {
                expected: n * p.stride,
                got: raw.len(),
            });
        }
        let st = p.stride;
        for (k, &r) in p.order[..p.selected].iter().enumerate() {
            let r = r as usize;
            p.raw[k * st..(k + 1) * st].copy_from_slice(&raw[r * st..(r + 1) * st]);
            p.cands[k] = candidates[r];
            p.decs[k] = decisions[r];
        }
        Ok(())
    }

    /// Priority mode, filler building block: the gathered scratch of the
    /// selected rows (raw, candidates, decisions in/out). Empty outside
    /// priority mode.
    pub fn scratch(&mut self) -> (&[f32], &[NpcCandidates], &mut [Decision]) {
        match self.priority.as_mut() {
            Some(p) => {
                let n = p.selected;
                (&p.raw[..n * p.stride], &p.cands[..n], &mut p.decs[..n])
            }
            None => (&[], &[], &mut []),
        }
    }

    /// Priority mode, filler building block: copy the first `done` scratch
    /// decisions back to their rows of `decisions`, age every NPC by one
    /// frame and reset the decided rows' ages. `done <= selected`.
    pub fn scatter(&mut self, done: usize, decisions: &mut [Decision]) -> Result<()> {
        let p = self.priority.as_mut().ok_or(CoreError::InvalidShape(
            "cursor is not in priority mode (CrowdCursor::with_priority)",
        ))?;
        if decisions.len() != p.prio.len() {
            return Err(CoreError::LengthMismatch {
                expected: p.prio.len(),
                got: decisions.len(),
            });
        }
        let done = done.min(p.selected);
        for a in p.age.iter_mut() {
            *a = a.saturating_add(1);
        }
        for (k, &r) in p.order[..done].iter().enumerate() {
            decisions[r as usize] = p.decs[k];
            p.age[r as usize] = 0;
        }
        p.decided = done;
        Ok(())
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

    /// `n > 0` = decide exactly `min(n, population)` NPCs per frame,
    /// round-robin, ignoring time: same inputs, same NPCs, same decisions,
    /// every run (a new cursor has [`DEFAULT_FIXED_ROWS`]). `0` switches to
    /// the wall-clock budget, like [`Self::set_wall_clock_budget`] (kept so
    /// `ekt_crowd_set_fixed_rows(crowd, 0)` keeps its meaning in the C ABI).
    pub fn set_fixed_rows(&mut self, rows: u32) {
        self.fixed_rows = rows;
    }

    /// The fixed row count (`0` = wall-clock budget).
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

    /// Rows this frame should try, before the in-frame time check (in
    /// priority mode also at most `max_rows`).
    ///
    /// This and the three methods after it are the building blocks of
    /// [`crate::CpuThinker::think_budget`], public so a filler that runs its
    /// chunks elsewhere (the helper process, `ekit-remote`) walks the same
    /// cursor the same way: plan, `rows_fitting` per chunk, `measure` each
    /// chunk, `finish` the frame. In priority mode the frame is `select`,
    /// `gather`, chunks over `scratch`, `scatter`, then `finish`.
    pub fn plan_rows(&self) -> u32 {
        let want = if self.fixed_rows > 0 {
            self.fixed_rows.min(self.population)
        } else {
            self.row_cap.min(self.population)
        };
        match &self.priority {
            Some(p) => want.min(p.max_rows as u32),
            None => want,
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
        if self.priority.is_none() {
            self.next =
                ((u64::from(self.next) + u64::from(rows)) % u64::from(self.population)) as u32;
        }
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
                .min(self.population)
                .min(self.max_rows());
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
        let mut c = CrowdCursor::with_wall_clock_budget(10_000).unwrap();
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
        let mut c = CrowdCursor::with_wall_clock_budget(300).unwrap();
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

    #[test]
    fn a_new_cursor_is_fixed_and_the_wall_clock_is_opt_in() {
        let c = CrowdCursor::new(10_000).unwrap();
        assert!(!c.is_wall_clock());
        assert_eq!(c.fixed_rows(), DEFAULT_FIXED_ROWS);
        assert_eq!(c.plan_rows(), DEFAULT_FIXED_ROWS);
        assert_eq!(CrowdCursor::new(9).unwrap().plan_rows(), 9);
        let mut c = CrowdCursor::with_wall_clock_budget(10_000).unwrap();
        assert!(c.is_wall_clock());
        c.set_fixed_rows(12);
        assert!(!c.is_wall_clock());
        c.set_fixed_rows(0);
        assert!(c.is_wall_clock());
    }
}
