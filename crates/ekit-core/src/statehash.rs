//! Per-tick AI state hash for lockstep and rollback games.
//!
//! A lockstep game checks every tick that every peer simulated the same
//! world. [`decisions_hash`] is the AI's part of that checksum: one `u64`
//! over the decisions the thinker wrote this tick, cheap enough to call on
//! every row of every tick (about a nanosecond a row on a desktop CPU), and
//! [`crate::LifeTable::state_hash`] adds the long-term life state (goal,
//! plan, progress, interrupt, saved goal, memory) that the next tick's
//! decisions depend on, and [`crate::MemoryTable::state_hash`] the
//! perception memory. Two peers whose hashes for a tick agree decided every
//! row of that tick to the same bits (up to a 2^-64 chance per tick); a
//! single differing word always changes the hash.
//!
//! The hash is **EKIT-AIHASH v1**, fixed forever (a change would be v2 under
//! a new name). It is defined on integer values, not on memory, so it is the
//! same on little- and big-endian machines, and it is pure integer arithmetic
//! (wrapping `u64` multiply, xor, rotate): no float operation touches the
//! value, so no float mode can change it. Written out:
//!
//! ```text
//! M = 0x9e37_79b9_7f4a_7c15
//! K = [0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344,
//!      0xa409_3822_299f_31d0, 0x082e_fa98_ec4e_6c89]
//!
//! u = the rows' fields as u32s, five per row in field order:
//!     verb_id, action_id, target_id, waypoint_id, score.to_bits()
//! w[j] = u[2j] | u[2j+1] << 32            (an odd count pads the last high half with 0)
//!
//! lane[k] = seed ^ K[k]                   for k in 0..4
//! for each word j (0-based, in order):
//!     lane[j % 4] = rotl(lane[j % 4] ^ w[j], 29) * M
//! h = lane[0] ^ rotl(lane[1], 16) ^ rotl(lane[2], 32) ^ rotl(lane[3], 48) ^ rows
//! hash = fmix64(h)
//!
//! fmix64(h) (MurmurHash3's finalizer):
//!     h ^= h >> 33; h *= 0xff51_afd7_ed55_8ccd; h ^= h >> 33;
//!     h *= 0xc4ce_b9fe_1a85_ec53; h ^= h >> 33
//! ```
//!
//! All multiplies wrap mod 2^64 and `rotl` rotates a `u64` left; `rows` is
//! the number of decisions. Seen as bytes, `w` is the decision array in
//! `#[repr(C)]` layout (20 bytes a row) read as little-endian `u64`s, zero
//! padded. Each step is a bijection of its lane, so changing any one word
//! always changes the result. The seed lets a caller key a hash by tick
//! (`seed` = the tick number) or chain ticks (`seed` = the previous hash).
//! The life hash feeds the same lanes with 17 words per resident (see
//! [`crate::LifeTable::state_hash`]), with `rows` the number of residents;
//! the perception memory hash 93 words per row (see
//! [`crate::MemoryTable::state_hash`]), with `rows` the number of rows.

use crate::thinker::Decision;

const M: u64 = 0x9e37_79b9_7f4a_7c15;
const K: [u64; 4] = [
    0x243f_6a88_85a3_08d3,
    0x1319_8a2e_0370_7344,
    0xa409_3822_299f_31d0,
    0x082e_fa98_ec4e_6c89,
];

#[inline(always)]
fn step(lane: u64, w: u64) -> u64 {
    (lane ^ w).rotate_left(29).wrapping_mul(M)
}

/// MurmurHash3's 64-bit finalizer.
#[inline]
fn fmix64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^ (h >> 33)
}

#[inline(always)]
fn pair(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

/// The four lanes of an EKIT-AIHASH v1 hash, fed one word at a time.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lanes {
    lane: [u64; 4],
    words: u64,
}

impl Lanes {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            lane: [seed ^ K[0], seed ^ K[1], seed ^ K[2], seed ^ K[3]],
            words: 0,
        }
    }

    /// Feed the next word.
    #[inline(always)]
    pub(crate) fn word(&mut self, w: u64) {
        let k = (self.words & 3) as usize;
        self.lane[k] = step(self.lane[k], w);
        self.words += 1;
    }

    /// The hash, with `rows` the number of rows the words came from.
    pub(crate) fn finish(self, rows: u64) -> u64 {
        let [a, b, c, d] = self.lane;
        fmix64(a ^ b.rotate_left(16) ^ c.rotate_left(32) ^ d.rotate_left(48) ^ rows)
    }
}

/// Per-NPC decision hashes: `out[r]` is the EKIT-AIHASH v1 of the one-row
/// batch `decisions[r]` from `seed`. Where two machines' tick hashes
/// ([`decisions_hash`]) differ, the rows whose hashes differ are the NPCs
/// that diverged. `out` must be as long as `decisions`. No allocation.
pub fn npc_hashes(decisions: &[Decision], seed: u64, out: &mut [u64]) {
    for (o, d) in out.iter_mut().zip(decisions) {
        *o = decisions_hash(std::slice::from_ref(d), seed);
    }
}

/// The input hash of one row's input columns
/// ([`crate::CpuThinker::row_inputs`]): the lanes are fed the values' bits
/// in pairs (`inputs[2k] | inputs[2k + 1] << 32`, a last odd value with 0
/// above it), finished with the number of values. Equal rows hash equal;
/// on a mismatch compare the columns. No allocation.
pub fn inputs_hash(inputs: &[f32], seed: u64) -> u64 {
    let mut h = Lanes::new(seed);
    let (pairs, rest) = inputs.as_chunks::<2>();
    for p in pairs {
        h.word(u64::from(p[0].to_bits()) | u64::from(p[1].to_bits()) << 32);
    }
    if let [x] = rest {
        h.word(u64::from(x.to_bits()));
    }
    h.finish(inputs.len() as u64)
}

/// EKIT-AIHASH v1 of `decisions`, from `seed` (module docs). Every field of
/// every row counts, in row order; the score by its exact bits. Pure integer
/// arithmetic, no allocation.
pub fn decisions_hash(decisions: &[Decision], seed: u64) -> u64 {
    // Eight rows are 40 u32s, 20 words: five steps of each lane, the four
    // lanes' multiplies overlapping. The rest goes word by word.
    let mut lane = [seed ^ K[0], seed ^ K[1], seed ^ K[2], seed ^ K[3]];
    let (chunks, rest) = decisions.as_chunks::<8>();
    for c in chunks {
        let mut u = [0u32; 40];
        for (r, d) in c.iter().enumerate() {
            u[r * 5] = d.verb_id;
            u[r * 5 + 1] = d.action_id;
            u[r * 5 + 2] = d.target_id;
            u[r * 5 + 3] = d.waypoint_id;
            u[r * 5 + 4] = d.score.to_bits();
        }
        for round in 0..5 {
            for (k, l) in lane.iter_mut().enumerate() {
                let j = round * 4 + k;
                *l = step(*l, pair(u[2 * j], u[2 * j + 1]));
            }
        }
    }
    let mut h = Lanes { lane, words: 0 };
    let mut half: Option<u32> = None;
    for d in rest {
        for v in [
            d.verb_id,
            d.action_id,
            d.target_id,
            d.waypoint_id,
            d.score.to_bits(),
        ] {
            match half.take() {
                None => half = Some(v),
                Some(lo) => h.word(pair(lo, v)),
            }
        }
    }
    if let Some(lo) = half {
        h.word(pair(lo, 0));
    }
    h.finish(decisions.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::NO_ID;

    fn row(i: u32) -> Decision {
        Decision {
            verb_id: i % 3,
            action_id: i % 5,
            target_id: if i.is_multiple_of(7) { NO_ID } else { 1000 + i },
            waypoint_id: i / 2,
            score: 0.25 + i as f32 / 1024.0,
        }
    }

    /// The word loop exactly as the module docs say.
    fn reference(d: &[Decision], seed: u64) -> u64 {
        let u: Vec<u32> = d
            .iter()
            .flat_map(|d| {
                [
                    d.verb_id,
                    d.action_id,
                    d.target_id,
                    d.waypoint_id,
                    d.score.to_bits(),
                ]
            })
            .collect();
        let mut l = Lanes::new(seed);
        u.chunks(2)
            .for_each(|p| l.word(pair(p[0], p.get(1).copied().unwrap_or(0))));
        l.finish(d.len() as u64)
    }

    #[test]
    fn unrolled_matches_the_spec_loop() {
        for n in 0..=27u32 {
            let d: Vec<Decision> = (0..n).map(row).collect();
            for seed in [0, 1, u64::MAX, 0x1234_5678] {
                assert_eq!(decisions_hash(&d, seed), reference(&d, seed), "n {n}");
            }
        }
    }

    /// EKIT-AIHASH v1 is fixed: these values never change. They were
    /// computed by an independent implementation of the module docs.
    #[test]
    fn v1_values_are_pinned() {
        let d: Vec<Decision> = (0..10).map(row).collect();
        assert_eq!(decisions_hash(&[], 0), 0x5d38_7212_dd44_5ee0);
        assert_eq!(decisions_hash(&d, 0), 0xcc58_30a3_546b_a625);
        assert_eq!(decisions_hash(&d, 7), 0x860e_36dd_98a8_4377);
        let life = crate::LifeTable::new(3).unwrap();
        assert_eq!(life.state_hash(0), 0xaace_172e_c0be_d2d0);
    }

    #[test]
    fn every_field_order_and_seed_counts() {
        let d: Vec<Decision> = (0..64).map(row).collect();
        let h = decisions_hash(&d, 0);
        let mut seen = std::collections::HashSet::new();
        seen.insert(h);
        for r in [0, 1, 31, 63] {
            for f in 0..5 {
                let mut e = d.clone();
                match f {
                    0 => e[r].verb_id ^= 1,
                    1 => e[r].action_id ^= 1 << 31,
                    2 => e[r].target_id ^= 1,
                    3 => e[r].waypoint_id ^= 1 << 16,
                    _ => e[r].score = f32::from_bits(e[r].score.to_bits() ^ 1),
                }
                assert!(seen.insert(decisions_hash(&e, 0)), "row {r} field {f}");
            }
        }
        let mut swapped = d.clone();
        swapped.swap(0, 4); // same lane, other order
        assert!(seen.insert(decisions_hash(&swapped, 0)));
        assert!(seen.insert(decisions_hash(&d[..63], 0)));
        assert!(seen.insert(decisions_hash(&d, 1)));
        // -0.0 and 0.0 are different bits.
        let mut z = d.clone();
        z[5].score = 0.0;
        let mut nz = d;
        nz[5].score = -0.0;
        assert_ne!(decisions_hash(&z, 0), decisions_hash(&nz, 0));
    }

    #[test]
    fn life_hash_follows_the_state() {
        use crate::LifeTable;
        let mut a = LifeTable::new(5).unwrap();
        let fresh = a.state_hash(0);
        assert_eq!(fresh, LifeTable::new(5).unwrap().state_hash(0));
        assert_ne!(fresh, LifeTable::new(6).unwrap().state_hash(0));
        assert_ne!(fresh, a.state_hash(1));
        a.push_event(3, 2).unwrap();
        let one = a.state_hash(0);
        assert_ne!(one, fresh);
        let snap = a.clone();
        assert_eq!(snap.state_hash(0), one);
        a.push_event(3, 2).unwrap();
        assert_ne!(a.state_hash(0), one);
        a.clear(3).unwrap();
        assert_eq!(a.state_hash(0), fresh);
        // The memory ring hashes oldest first, not by its raw slots.
        let (mut x, mut y) = (LifeTable::new(1).unwrap(), LifeTable::new(1).unwrap());
        (0..9).for_each(|e| x.push_event(0, e).unwrap());
        (1..9).for_each(|e| y.push_event(0, e).unwrap());
        assert_eq!(x.info(0).unwrap(), y.info(0).unwrap());
        assert_eq!(x.state_hash(0), y.state_hash(0));
    }
}
