//! Squad followers: an NPC that follows a leader copies
//! the leader's decision and takes no row of thinking, on the CPU or the
//! GPU. That is how a visible crowd can be larger than the think list.
//!
//! The table is sized at creation for the population and never grows. A
//! follower copies its leader's verb, target, waypoint and score only if the
//! leader's action is in the follower's own legal list for this batch
//! (`verb_id` is re-indexed into that list); otherwise it keeps its last
//! decision. A verb the game did not send a follower can never come back
//! from it, the same rule as for a thinking row.

use crate::brain::NO_ID;
use crate::error::{CoreError, Result};
use crate::thinker::{legal_slot, Decision, NpcCandidates, MAX_POPULATION};

/// Who follows whom, for one population.
#[derive(Clone, Debug)]
pub struct Squads {
    /// `leader[i]` is the NPC index row `i` follows, or `NO_ID`.
    leader: Vec<u32>,
    followers: u32,
}

/// What one [`Squads::apply`] did. `#[repr(C)]`, the same layout as the C
/// ABI's `EktFollowReport`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FollowReport {
    /// Followers in the table.
    pub followers: u32,
    /// Followers that copied their leader's decision.
    pub copied: u32,
    /// Followers that kept their last decision because the leader's action is
    /// not in their legal list (or the leader has no decision yet).
    pub kept: u32,
    /// Reserved, `0`.
    pub reserved: u32,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

impl Squads {
    /// A table for `population` NPCs (`1..=` [`MAX_POPULATION`]; more is
    /// `CapacityExceeded` before anything is allocated), nobody following
    /// anyone.
    pub fn new(population: u32) -> Result<Self> {
        if population == 0 {
            return Err(CoreError::InvalidShape("squad population must be >= 1"));
        }
        if population > MAX_POPULATION {
            return Err(CoreError::CapacityExceeded(
                "squad population above MAX_POPULATION (1048576)",
            ));
        }
        let mut leader = Vec::new();
        leader
            .try_reserve_exact(population as usize)
            .map_err(|_| CoreError::CapacityExceeded("not enough memory for the squad table"))?;
        leader.resize(population as usize, NO_ID);
        Ok(Self {
            leader,
            followers: 0,
        })
    }

    /// NPCs in the population.
    pub fn population(&self) -> u32 {
        self.leader.len() as u32
    }

    /// Followers in the table.
    pub fn followers(&self) -> u32 {
        self.followers
    }

    /// Make `follower` copy `leader` from the next [`Self::apply`] on.
    /// Refused (`InvalidId`) when either index is out of range, when they are
    /// the same NPC, when `leader` is itself a follower (no chains: a follower
    /// copies a decision that was thought, not another copy), or when
    /// `follower` leads someone.
    pub fn set_leader(&mut self, follower: u32, leader: u32) -> Result<()> {
        let n = self.leader.len();
        if follower as usize >= n || leader as usize >= n {
            return Err(CoreError::InvalidId("squad: NPC index out of range"));
        }
        if follower == leader {
            return Err(CoreError::InvalidId("squad: an NPC cannot follow itself"));
        }
        if self.leader[leader as usize] != NO_ID {
            return Err(CoreError::InvalidId(
                "squad: the leader is a follower itself (no chains)",
            ));
        }
        if self.leader.contains(&follower) {
            return Err(CoreError::InvalidId(
                "squad: the follower leads someone (no chains)",
            ));
        }
        if self.leader[follower as usize] == NO_ID {
            self.followers += 1;
        }
        self.leader[follower as usize] = leader;
        Ok(())
    }

    /// `npc` thinks for itself again (a no-op for a non-follower).
    pub fn clear(&mut self, npc: u32) -> Result<()> {
        let slot = self
            .leader
            .get_mut(npc as usize)
            .ok_or(CoreError::InvalidId("squad: NPC index out of range"))?;
        if *slot != NO_ID {
            *slot = NO_ID;
            self.followers -= 1;
        }
        Ok(())
    }

    /// The leader `npc` follows, or `NO_ID` (also for an index out of range).
    pub fn leader_of(&self, npc: u32) -> u32 {
        self.leader.get(npc as usize).copied().unwrap_or(NO_ID)
    }

    /// Whether `npc` is a follower (a row the think list can skip).
    pub fn is_follower(&self, npc: u32) -> bool {
        self.leader_of(npc) != NO_ID
    }

    /// Copy each leader's decision onto its followers. `candidates` and
    /// `decisions` hold the whole population; call it after the leaders'
    /// decisions for this pulse are in `decisions` (after `think_batch`,
    /// `think_budget` or the GPU readback). A follower whose legal list lacks
    /// the leader's action keeps its last decision, with `verb_id` re-indexed
    /// into its own list. Allocates nothing.
    pub fn apply(
        &self,
        candidates: &[NpcCandidates],
        decisions: &mut [Decision],
    ) -> Result<FollowReport> {
        let n = self.leader.len();
        if candidates.len() != n {
            return Err(CoreError::LengthMismatch {
                expected: n,
                got: candidates.len(),
            });
        }
        if decisions.len() != n {
            return Err(CoreError::LengthMismatch {
                expected: n,
                got: decisions.len(),
            });
        }
        let mut rep = FollowReport {
            followers: self.followers,
            ..FollowReport::default()
        };
        for (i, &l) in self.leader.iter().enumerate() {
            if l == NO_ID {
                continue;
            }
            // A leader is never a follower, so its decision is a thought one.
            let lead = decisions[l as usize];
            let cand = &candidates[i];
            let slot = legal_slot(cand, lead.action_id);
            if slot == NO_ID {
                let d = &mut decisions[i];
                d.verb_id = legal_slot(cand, d.action_id);
                rep.kept += 1;
            } else {
                decisions[i] = Decision {
                    verb_id: slot,
                    ..lead
                };
                rep.copied += 1;
            }
        }
        Ok(rep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(legal: &[u32]) -> NpcCandidates {
        let mut c = NpcCandidates {
            legal_count: legal.len() as u32,
            ..NpcCandidates::default()
        };
        c.legal_verbs[..legal.len()].copy_from_slice(legal);
        c
    }

    #[test]
    fn followers_copy_a_legal_leader_decision_and_keep_otherwise() {
        let mut s = Squads::new(5).unwrap();
        // 1 and 2 follow 0; 4 follows 3.
        s.set_leader(1, 0).unwrap();
        s.set_leader(2, 0).unwrap();
        s.set_leader(4, 3).unwrap();
        assert_eq!(s.followers(), 3);
        assert!(s.is_follower(1) && !s.is_follower(0) && !s.is_follower(3));
        // No chains, no self, no out of range, no leading follower.
        assert!(s.set_leader(3, 1).is_err(), "1 is a follower");
        assert!(s.set_leader(0, 3).is_err(), "0 leads someone");
        assert!(s.set_leader(2, 2).is_err());
        assert!(s.set_leader(5, 0).is_err());
        assert!(s.set_leader(0, 9).is_err());
        assert!(Squads::new(0).is_err());

        let cands = [
            cand(&[0, 1, 2]), // leader 0
            cand(&[2, 7, 1]), // follower: action 2 is its slot 0
            cand(&[5, 6]),    // follower: action 2 not legal -> keeps
            cand(&[3]),       // leader 3
            cand(&[3, 4]),    // follower of 3
        ];
        let mut dec = [Decision::default(); 5];
        dec[0] = Decision {
            verb_id: 2,
            action_id: 2,
            target_id: 70,
            waypoint_id: 80,
            score: 0.9,
        };
        dec[2] = Decision {
            verb_id: 1,
            action_id: 6,
            target_id: 1,
            waypoint_id: 1,
            score: 0.1,
        };
        dec[3] = Decision {
            verb_id: 0,
            action_id: 3,
            target_id: 30,
            waypoint_id: NO_ID,
            score: 0.5,
        };
        let rep = s.apply(&cands, &mut dec).unwrap();
        assert_eq!((rep.followers, rep.copied, rep.kept), (3, 2, 1));
        assert_eq!(
            dec[1],
            Decision {
                verb_id: 0,
                action_id: 2,
                target_id: 70,
                waypoint_id: 80,
                score: 0.9
            }
        );
        assert_eq!(dec[2].action_id, 6, "kept");
        assert_eq!(dec[2].verb_id, 1, "re-indexed into its own list");
        assert_eq!(dec[4].action_id, 3);
        assert_eq!(dec[4].verb_id, 0);
        assert_eq!(dec[0].target_id, 70, "leaders untouched");

        // Clearing makes the NPC think for itself again.
        s.clear(2).unwrap();
        s.clear(2).unwrap();
        assert_eq!(s.followers(), 2);
        assert_eq!(s.leader_of(2), NO_ID);
        assert_eq!(s.leader_of(99), NO_ID);
        assert!(s.clear(5).is_err());
        assert!(s.apply(&cands[..4], &mut dec).is_err());
    }
}
