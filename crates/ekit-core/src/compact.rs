//! Compact candidate rows: an NPC with 3 targets sends 3 targets, not 32.
//!
//! [`NpcCandidates`] is fixed-size (32 target slots with their features, 8
//! waypoints, 64 legal verbs: 1,156 bytes) so a C caller can fill an array
//! of them without allocating. Most NPCs nominate a handful of targets, so
//! the compact form packs a batch into four flat arrays instead:
//!
//! * one [`CompactRow`] per NPC (96 bytes): the scalar fields, and where
//!   its targets, waypoints and legal verbs start in the other arrays;
//! * every row's [`CompactTarget`]s back to back (24 bytes each);
//! * every row's [`CompactWaypoint`]s back to back (8 bytes each);
//! * every row's legal verbs back to back (`u32` action ids).
//!
//! An NPC with 3 targets, 2 waypoints and 6 legal verbs is 208 bytes.
//! Every listed target and waypoint is legal (leave out the illegal ones).
//! [`expand`] writes the same [`NpcCandidates`] the full form would, so a
//! compact batch decides bit for bit as the full one.

use crate::brain::{MAX_LEGAL_VERBS, MAX_TARGETS, MAX_TARGET_FEATURES, MAX_WAYPOINTS, NO_ID};
use crate::error::{CoreError, Result};
use crate::thinker::NpcCandidates;

/// One NPC of a compact batch. The fields not about lists mean what the
/// same-named [`NpcCandidates`] fields mean.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompactRow {
    /// Game-side NPC identifier.
    pub npc_id: u32,
    /// Non-zero while an interrupt forces `survive_action`.
    pub interrupt: u32,
    /// Non-zero to trace this row.
    pub trace_sample: u32,
    /// Game-tracked goal id (copied into the trace).
    pub goal_id: u32,
    /// Game-tracked plan step (copied into the trace).
    pub plan_step: u32,
    /// Pulses on the goal (copied into the trace).
    pub goal_age_pulses: u32,
    /// Playstyle id.
    pub style_id: u32,
    /// Brain action id of what the NPC is doing now, or [`NO_ID`].
    pub last_verb_id: u32,
    /// Pulses on `last_verb_id`.
    pub verb_age_pulses: u32,
    /// The verb before `last_verb_id`, or [`NO_ID`].
    pub prev_verb_id: u32,
    /// Seed for the brain's `variety`.
    pub variety_seed: u32,
    /// Index of the row's first target in the targets array.
    pub first_target: u32,
    /// Number of targets (`0..=32`); all of them are legal.
    pub target_count: u32,
    /// Index of the row's first waypoint in the waypoints array.
    pub first_waypoint: u32,
    /// Number of waypoints (`0..=8`); all of them are legal.
    pub waypoint_count: u32,
    /// Index of the row's first legal verb in the legal-verbs array.
    pub first_legal: u32,
    /// Number of legal verbs (`0..=64`; 0 keeps the last decision).
    pub legal_count: u32,
    /// The NPC's mode (`NpcCandidates::mode_id`).
    pub mode_id: u32,
    /// Pulses in that mode (`NpcCandidates::mode_age_pulses`).
    pub mode_age_pulses: u32,
    /// Reserved for fields added after the ABI freeze. Must be 0.
    pub reserved: [u32; 5],
}

/// One nominated target of a compact row.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompactTarget {
    /// Game target id.
    pub id: u32,
    /// Game score for it (as `NpcCandidates::target_scores`).
    pub score: f32,
    /// Its target features, in the brain's `target_features` order.
    pub features: [f32; MAX_TARGET_FEATURES],
}

/// One candidate waypoint of a compact row.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompactWaypoint {
    /// Game waypoint id.
    pub id: u32,
    /// Movement cost (lower wins).
    pub cost: f32,
}

fn span<'a, T>(
    all: &'a [T],
    first: u32,
    count: u32,
    max: usize,
    what: &'static str,
) -> Result<&'a [T]> {
    if count as usize > max {
        return Err(CoreError::CapacityExceeded(what));
    }
    let start = first as usize;
    all.get(start..start + count as usize)
        .ok_or(CoreError::InvalidId(
            "a compact row's list runs past the end of its array",
        ))
}

/// Write each compact row as the [`NpcCandidates`] it stands for into
/// `out[..rows.len()]`. Fails without writing a partial batch when a row's
/// list is longer than the limit or runs past its array, or a reserved word
/// is not 0.
pub fn expand(
    rows: &[CompactRow],
    targets: &[CompactTarget],
    waypoints: &[CompactWaypoint],
    legal: &[u32],
    out: &mut [NpcCandidates],
) -> Result<()> {
    if out.len() < rows.len() {
        return Err(CoreError::LengthMismatch {
            expected: rows.len(),
            got: out.len(),
        });
    }
    // Check everything first, so a bad row never leaves half a batch written.
    for r in rows {
        if r.reserved.iter().any(|&w| w != 0) {
            return Err(CoreError::InvalidId(
                "a compact row's reserved words must be 0",
            ));
        }
        span(
            targets,
            r.first_target,
            r.target_count,
            MAX_TARGETS,
            "more than 32 targets in a compact row",
        )?;
        span(
            waypoints,
            r.first_waypoint,
            r.waypoint_count,
            MAX_WAYPOINTS,
            "more than 8 waypoints in a compact row",
        )?;
        span(
            legal,
            r.first_legal,
            r.legal_count,
            MAX_LEGAL_VERBS,
            "more than 64 legal verbs in a compact row",
        )?;
    }
    for (r, c) in rows.iter().zip(out.iter_mut()) {
        let t = span(targets, r.first_target, r.target_count, MAX_TARGETS, "")?;
        let w = span(
            waypoints,
            r.first_waypoint,
            r.waypoint_count,
            MAX_WAYPOINTS,
            "",
        )?;
        let l = span(legal, r.first_legal, r.legal_count, MAX_LEGAL_VERBS, "")?;
        *c = NpcCandidates {
            npc_id: r.npc_id,
            interrupt: r.interrupt,
            trace_sample: r.trace_sample,
            goal_id: r.goal_id,
            plan_step: r.plan_step,
            goal_age_pulses: r.goal_age_pulses,
            style_id: r.style_id,
            last_verb_id: r.last_verb_id,
            verb_age_pulses: r.verb_age_pulses,
            prev_verb_id: r.prev_verb_id,
            variety_seed: r.variety_seed,
            mode_id: r.mode_id,
            mode_age_pulses: r.mode_age_pulses,
            ..NpcCandidates::default()
        };
        for (s, x) in t.iter().enumerate() {
            c.target_ids[s] = x.id;
            c.target_scores[s] = x.score;
            c.target_features[s * MAX_TARGET_FEATURES..(s + 1) * MAX_TARGET_FEATURES]
                .copy_from_slice(&x.features);
        }
        c.target_mask = if t.len() == 32 {
            u32::MAX
        } else {
            (1u32 << t.len()) - 1
        };
        for (s, x) in w.iter().enumerate() {
            c.waypoint_ids[s] = x.id;
            c.waypoint_costs[s] = x.cost;
        }
        c.waypoint_mask = (1u32 << w.len()) - 1;
        c.legal_verbs = [NO_ID; MAX_LEGAL_VERBS];
        c.legal_verbs[..l.len()].copy_from_slice(l);
        c.legal_count = l.len() as u32;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_are_what_the_docs_say() {
        assert_eq!(std::mem::size_of::<CompactRow>(), 96);
        assert_eq!(
            std::mem::size_of::<CompactTarget>(),
            8 + 4 * MAX_TARGET_FEATURES
        );
        assert_eq!(std::mem::size_of::<CompactWaypoint>(), 8);
        assert_eq!(
            std::mem::size_of::<NpcCandidates>(),
            1156 + 4 * (MAX_TARGETS * (MAX_TARGET_FEATURES - 4))
        );
    }

    #[test]
    fn bad_rows_are_refused_before_anything_is_written() {
        let t = [CompactTarget::default(); 2];
        let mut out = [NpcCandidates::default(); 2];
        out[0].npc_id = 77;
        let ok = CompactRow {
            npc_id: 1,
            target_count: 2,
            ..Default::default()
        };
        let past = CompactRow {
            first_target: 1,
            target_count: 2,
            ..Default::default()
        };
        assert!(expand(&[ok, past], &t, &[], &[], &mut out).is_err());
        assert_eq!(out[0].npc_id, 77, "nothing written");
        let res = CompactRow {
            reserved: [0, 0, 0, 0, 1],
            ..Default::default()
        };
        assert!(expand(&[res], &t, &[], &[], &mut out).is_err());
        let many = CompactRow {
            legal_count: 65,
            ..Default::default()
        };
        assert!(expand(&[many], &t, &[], &[0; 70], &mut out).is_err());
        expand(&[ok], &t, &[], &[], &mut out).unwrap();
        assert_eq!(
            (out[0].npc_id, out[0].target_mask, out[0].legal_count),
            (1, 0b11, 0)
        );
    }
}
