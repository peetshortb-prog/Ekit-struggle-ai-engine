//! The 1.0 determinism guarantees through the C ABI: `ekt_think` refuses
//! rows out of `npc_id` order and a tick that does not advance (unless
//! `EKT_THINK_UNCHECKED`), and reads no clock; `ekt_snapshot` /
//! `ekt_restore` roll a thinker, life table and memory table back so the
//! re-run decides the same bits.

// The deprecated think calls are still part of the ABI and tested.
#![allow(deprecated)]

use std::ptr;

use ekit_core::{NpcCandidates, NO_ID};
use ekt::*;

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");
const FIELDS: usize = 5;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * (self.next() % 10_000) as f32 / 10_000.0
    }
}

struct Handles {
    brain: *mut EktBrain,
    adapter: *mut EktAdapter,
}

fn load() -> Handles {
    let mut brain = ptr::null_mut();
    let mut adapter = ptr::null_mut();
    // SAFETY: valid buffers and out-pointers.
    unsafe {
        assert_eq!(
            ekt_brain_load(BRAIN.as_ptr(), BRAIN.len(), &mut brain),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_adapter_load_text(ADAPTER.as_ptr().cast(), ADAPTER.len(), brain, &mut adapter),
            EktStatus::Ok
        );
    }
    Handles { brain, adapter }
}

impl Drop for Handles {
    fn drop(&mut self) {
        // SAFETY: live handles, destroyed once.
        unsafe {
            ekt_adapter_destroy(self.adapter);
            ekt_brain_destroy(self.brain);
        }
    }
}

fn thinker(h: &Handles, max_batch: u32) -> *mut EktThinker {
    let mut th = ptr::null_mut();
    // SAFETY: live brain, valid out-pointer.
    assert_eq!(
        unsafe { ekt_thinker_create(h.brain, max_batch, 64, 1, &mut th) },
        EktStatus::Ok
    );
    th
}

/// Tick `tick`'s rows for `n` NPCs (ids `10, 20, ...`): raw fields and
/// candidates, the clocks carried from `prev` decisions.
fn tick_rows(tick: u64, n: usize, prev: &[EktDecision]) -> (Vec<f32>, Vec<NpcCandidates>) {
    let mut rng = Rng(tick.wrapping_mul(0x9e37_79b9) ^ 0x51);
    let mut raw = Vec::new();
    let mut cands = Vec::new();
    for r in 0..n {
        raw.extend([
            rng.f(0.0, 100.0),
            rng.f(0.0, 30.0),
            rng.f(0.0, 10.0),
            rng.f(0.0, 1.5),
            rng.f(0.0, 1.0),
        ]);
        let mut c = NpcCandidates {
            npc_id: 10 * (r as u32 + 1),
            interrupt: rng.next().is_multiple_of(13) as u32,
            style_id: (r % 2) as u32,
            ..NpcCandidates::default()
        };
        c.legal_count = 4;
        c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
        for t in 0..(r % 4) {
            c.target_ids[t] = 100 + t as u32;
            c.target_scores[t] = rng.f(-0.5, 0.5);
            c.target_features[t * 4] = rng.f(0.0, 2.0);
            c.target_mask |= 1 << t;
        }
        let d = prev.get(r).copied().unwrap_or_default();
        c.last_verb_id = if prev.is_empty() { NO_ID } else { d.action_id };
        c.verb_age_pulses = (tick % 5) as u32;
        cands.push(c);
    }
    (raw, cands)
}

fn args(
    h: &Handles,
    raw: &[f32],
    cands: &[NpcCandidates],
    decs: &mut [EktDecision],
    tick: u64,
) -> EktThinkArgs {
    // SAFETY: every field of EktThinkArgs is an integer or a pointer: all
    // zero is valid (NULL / 0).
    let mut a: EktThinkArgs = unsafe { std::mem::zeroed() };
    a.struct_size = std::mem::size_of::<EktThinkArgs>() as u32;
    a.batch_rows = cands.len() as u32;
    a.brain = h.brain;
    a.adapter = h.adapter;
    a.inputs = EktTensorView {
        data: raw.as_ptr(),
        len: raw.len(),
    };
    a.row_stride = FIELDS;
    a.npcs = cands.as_ptr().cast();
    a.out_decisions = decs.as_mut_ptr();
    a.state_version = tick;
    a
}

fn think(th: *mut EktThinker, a: &EktThinkArgs) -> EktStatus {
    // SAFETY: live thinker; `a` points at valid buffers by construction.
    unsafe { ekt_think(th, a) }
}

#[test]
fn npc_ids_out_of_order_or_repeated_are_refused() {
    let h = load();
    let th = thinker(&h, 64);
    let (raw, mut cands) = tick_rows(1, 8, &[]);
    let mut decs = vec![EktDecision::default(); 8];
    let before = decs.clone();
    // A repeated id.
    cands[5].npc_id = cands[4].npc_id;
    let a = args(&h, &raw, &cands, &mut decs, 1);
    assert_eq!(think(th, &a), EktStatus::NpcOrder);
    assert_eq!(decs, before, "nothing decided");
    // Out of order.
    cands[5].npc_id = 1;
    let a = args(&h, &raw, &cands, &mut decs, 1);
    assert_eq!(think(th, &a), EktStatus::NpcOrder);
    // A range call checks its own rows and the boundary with the row
    // before it (each pair once over a split batch), not the whole batch.
    for (first, count, want) in [
        (0, 2, EktStatus::Ok),
        (4, 2, EktStatus::NpcOrder),
        (5, 2, EktStatus::NpcOrder),
        (6, 2, EktStatus::Ok),
    ] {
        // SAFETY: as above.
        let got = unsafe { ekt_think_range(th, &a, first, count) };
        assert_eq!(got, want, "rows {first}..{}", first + count);
    }
    // Unchecked: decided as before.
    let mut a = args(&h, &raw, &cands, &mut decs, 1);
    a.flags = EKT_THINK_UNCHECKED;
    assert_eq!(think(th, &a), EktStatus::Ok);
    // An unknown flag bit is refused.
    let mut a = args(&h, &raw, &cands, &mut decs, 1);
    a.flags = 1 << 63;
    assert_eq!(think(th, &a), EktStatus::InvalidArgument);
    // SAFETY: live thinker, destroyed once.
    unsafe { ekt_thinker_destroy(th) };
}

#[test]
fn a_tick_that_does_not_advance_is_refused() {
    let h = load();
    let th = thinker(&h, 64);
    let mut decs = vec![EktDecision::default(); 8];
    let (raw, cands) = tick_rows(7, 8, &[]);
    assert_eq!(
        think(th, &args(&h, &raw, &cands, &mut decs, 7)),
        EktStatus::Ok
    );
    let before = decs.clone();
    for t in [7, 6, 0] {
        let a = args(&h, &raw, &cands, &mut decs, t);
        assert_eq!(think(th, &a), EktStatus::TickNotAdvancing, "tick {t}");
        assert_eq!(decs, before, "nothing decided");
    }
    assert_eq!(
        think(th, &args(&h, &raw, &cands, &mut decs, 8)),
        EktStatus::Ok
    );
    // Ranges of one tick may share a thinker; an earlier tick may not.
    let a = args(&h, &raw, &cands, &mut decs, 9);
    // SAFETY: as above.
    unsafe {
        assert_eq!(ekt_think_range(th, &a, 0, 4), EktStatus::Ok);
        assert_eq!(ekt_think_range(th, &a, 4, 4), EktStatus::Ok);
        let old = args(&h, &raw, &cands, &mut decs, 8);
        assert_eq!(ekt_think_range(th, &old, 0, 4), EktStatus::TickNotAdvancing);
    }
    // The deprecated call never checks.
    let mut rep = EktThinkReport::default();
    // SAFETY: live handles, valid local buffers.
    let s = unsafe {
        ekt_thinker_think_cpu(
            th,
            h.brain,
            3,
            h.adapter,
            EktTensorView {
                data: raw.as_ptr(),
                len: raw.len(),
            },
            FIELDS,
            cands.as_ptr().cast(),
            8,
            decs.as_mut_ptr(),
            ptr::null_mut(),
            0,
            &mut rep,
        )
    };
    assert_eq!(s, EktStatus::Ok);
    // With a life table the tick is the pulse.
    let mut life = ptr::null_mut();
    let residents: Vec<u32> = (0..8).collect();
    // SAFETY: valid out-pointer and buffers; destroyed once.
    unsafe {
        assert_eq!(ekt_life_create(8, &mut life), EktStatus::Ok);
        let mut a = args(&h, &raw, &cands, &mut decs, 1_000);
        a.life = life;
        a.residents = residents.as_ptr();
        a.pulse = 5;
        assert_eq!(think(th, &a), EktStatus::TickNotAdvancing);
        a.pulse = 10;
        a.state_version = 0;
        assert_eq!(think(th, &a), EktStatus::Ok);
        ekt_life_destroy(life);
        ekt_thinker_destroy(th);
    }
}

#[test]
fn ekt_think_reads_no_clock() {
    let h = load();
    let th = thinker(&h, 64);
    let (raw, cands) = tick_rows(1, 32, &[]);
    let mut decs = vec![EktDecision::default(); 32];
    let mut rep = EktThinkReport::default();
    let mut a = args(&h, &raw, &cands, &mut decs, 1);
    a.out_report = &mut rep;
    assert_eq!(think(th, &a), EktStatus::Ok);
    assert_eq!(rep.measured_cpu_ns, 0);
    assert_eq!(rep.rows_processed, 32);
    // SAFETY: live thinker, destroyed once.
    unsafe { ekt_thinker_destroy(th) };
}

/// The AI side of a rollback game: one thinker, a life table, a memory
/// table, 32 NPCs and their last decisions.
struct World {
    th: *mut EktThinker,
    life: *mut EktLife,
    memory: *mut EktMemory,
    decs: Vec<EktDecision>,
}

const NPCS: usize = 32;

impl World {
    fn new(h: &Handles) -> Self {
        let mut life = ptr::null_mut();
        let mut memory = ptr::null_mut();
        // SAFETY: valid out-pointers.
        unsafe {
            let mut cfg: EktMemoryConfig = std::mem::zeroed();
            assert_eq!(ekt_memory_config_default(&mut cfg), EktStatus::Ok);
            assert_eq!(ekt_life_create(NPCS as u32, &mut life), EktStatus::Ok);
            assert_eq!(
                ekt_memory_create(&cfg, NPCS as u32, &mut memory),
                EktStatus::Ok
            );
        }
        World {
            th: thinker(h, 64),
            life,
            memory,
            decs: vec![EktDecision::default(); NPCS],
        }
    }

    /// One game tick: perceive, push an event now and then, think. Returns
    /// the tick's chained hash of decisions, life and memory.
    fn tick(&mut self, h: &Handles, tick: u64) -> u64 {
        let (raw, cands) = tick_rows(tick, NPCS, &self.decs);
        let residents: Vec<u32> = (0..NPCS as u32).collect();
        let mut rng = Rng(tick ^ 0xabcdef);
        // SAFETY: all-zero is a valid EktPerceiveInput.
        let mut ins: Vec<EktPerceiveInput> =
            (0..NPCS).map(|_| unsafe { std::mem::zeroed() }).collect();
        for (r, i) in ins.iter_mut().enumerate() {
            i.row = r as u32;
            i.facing = [1.0, 0.0, 0.0];
            i.hearing = 1.0;
            i.target_count = 1;
            i.targets[0].target_id = 7;
            i.targets[0].hostile = 1;
            i.targets[0].pos = [rng.f(1.0, 30.0), rng.f(-5.0, 5.0), 0.0];
            i.targets[0].light = 1.0;
        }
        let mut a = args(h, &raw, &cands, &mut self.decs, 0);
        a.life = self.life;
        a.residents = residents.as_ptr();
        a.pulse = tick;
        // SAFETY: live handles and valid local buffers.
        unsafe {
            assert_eq!(
                ekt_memory_perceive(self.memory, ins.as_ptr(), NPCS as u32, ptr::null(), 0),
                EktStatus::Ok
            );
            if tick.is_multiple_of(7) {
                assert_eq!(
                    ekt_life_push_event(self.life, (tick % NPCS as u64) as u32, 0),
                    EktStatus::Ok
                );
            }
            assert_eq!(ekt_think(self.th, &a), EktStatus::Ok, "tick {tick}");
            let mut hsh = 0u64;
            assert_eq!(
                ekt_decisions_hash(self.decs.as_ptr(), NPCS as u32, tick, &mut hsh),
                EktStatus::Ok
            );
            assert_eq!(ekt_life_hash(self.life, hsh, &mut hsh), EktStatus::Ok);
            assert_eq!(ekt_memory_hash(self.memory, hsh, &mut hsh), EktStatus::Ok);
            hsh
        }
    }

    fn size(&self) -> usize {
        let mut n = 0usize;
        // SAFETY: live handles.
        assert_eq!(
            unsafe { ekt_snapshot(self.th, self.life, self.memory, ptr::null_mut(), 0, &mut n) },
            EktStatus::Ok
        );
        n
    }

    fn save(&self, buf: &mut [u8]) {
        // SAFETY: live handles, `buf` valid for its length.
        assert_eq!(
            unsafe {
                ekt_snapshot(
                    self.th,
                    self.life,
                    self.memory,
                    buf.as_mut_ptr(),
                    buf.len(),
                    ptr::null_mut(),
                )
            },
            EktStatus::Ok
        );
    }

    fn load(&mut self, buf: &[u8]) -> EktStatus {
        // SAFETY: live handles, `buf` valid for its length.
        unsafe { ekt_restore(self.th, self.life, self.memory, buf.as_ptr(), buf.len()) }
    }
}

impl Drop for World {
    fn drop(&mut self) {
        // SAFETY: live handles, destroyed once.
        unsafe {
            ekt_memory_destroy(self.memory);
            ekt_life_destroy(self.life);
            ekt_thinker_destroy(self.th);
        }
    }
}

#[test]
fn snapshot_at_500_run_100_restore_run_again_gives_the_same_hashes() {
    let h = load();
    let mut w = World::new(&h);
    for t in 1..=500 {
        w.tick(&h, t);
    }
    let mut snap = vec![0u8; w.size()];
    w.save(&mut snap);
    let saved_decs = w.decs.clone();
    let first: Vec<u64> = (501..=600).map(|t| w.tick(&h, t)).collect();
    // Without the restore the thinker refuses to go back in time.
    let (raw, cands) = tick_rows(501, NPCS, &saved_decs);
    let mut d = saved_decs.clone();
    let mut a = args(&h, &raw, &cands, &mut d, 0);
    let residents: Vec<u32> = (0..NPCS as u32).collect();
    a.life = w.life;
    a.residents = residents.as_ptr();
    a.pulse = 501;
    assert_eq!(think(w.th, &a), EktStatus::TickNotAdvancing);
    assert_eq!(w.load(&snap), EktStatus::Ok);
    w.decs = saved_decs;
    let again: Vec<u64> = (501..=600).map(|t| w.tick(&h, t)).collect();
    assert_eq!(first, again);
    // A second snapshot of the same state is the same bytes.
    let mut snap2 = vec![0u8; w.size()];
    assert_eq!(w.load(&snap), EktStatus::Ok);
    w.save(&mut snap2);
    assert_eq!(snap, snap2);
}

#[test]
fn a_bad_snapshot_is_refused_and_changes_nothing() {
    let h = load();
    let mut w = World::new(&h);
    for t in 1..=20 {
        w.tick(&h, t);
    }
    let mut snap = vec![0u8; w.size()];
    w.save(&mut snap);
    for t in 21..=30 {
        w.tick(&h, t);
    }
    let mut now = vec![0u8; w.size()];
    w.save(&mut now);
    // Too small a buffer to write: refused, the size still reported.
    let mut small = vec![0u8; snap.len() - 1];
    let mut need = 0usize;
    // SAFETY: live handles, `small` valid for its length.
    assert_eq!(
        unsafe {
            ekt_snapshot(
                w.th,
                w.life,
                w.memory,
                small.as_mut_ptr(),
                small.len(),
                &mut need,
            )
        },
        EktStatus::CapacityExceeded
    );
    assert_eq!(need, snap.len());
    let mut corrupt = snap.clone();
    corrupt[100] ^= 1;
    let mut version = snap.clone();
    version[8] = 2;
    for bad in [
        &corrupt[..],
        &version[..],
        &snap[..snap.len() - 1],
        &snap[..4],
    ] {
        assert_eq!(w.load(bad), EktStatus::BadSnapshot);
        let mut after = vec![0u8; w.size()];
        w.save(&mut after);
        assert_eq!(after, now, "nothing changed");
    }
    // Other parts than the snapshot's.
    // SAFETY: live handles, `snap` valid for its length.
    assert_eq!(
        unsafe { ekt_restore(w.th, w.life, ptr::null_mut(), snap.as_ptr(), snap.len()) },
        EktStatus::BadSnapshot
    );
    // A life table of another size.
    let mut other = ptr::null_mut();
    // SAFETY: valid out-pointer; destroyed once.
    unsafe {
        assert_eq!(ekt_life_create(NPCS as u32 + 1, &mut other), EktStatus::Ok);
        assert_eq!(
            ekt_restore(w.th, other, w.memory, snap.as_ptr(), snap.len()),
            EktStatus::BadSnapshot
        );
        ekt_life_destroy(other);
    }
    assert_eq!(w.load(&snap), EktStatus::Ok);
}

#[test]
fn rollback_of_8_frames_of_32_npcs_is_fast() {
    let h = load();
    let mut w = World::new(&h);
    for t in 1..=100 {
        w.tick(&h, t);
    }
    let mut snap = vec![0u8; w.size()];
    w.save(&mut snap);
    let decs = w.decs.clone();
    let reference: Vec<u64> = (101..=108).map(|t| w.tick(&h, t)).collect();
    // Rows prepared up front, as a game has them: time restore + 8 thinks.
    let frames: Vec<(Vec<f32>, Vec<NpcCandidates>)> =
        (101..=108).map(|t| tick_rows(t, NPCS, &decs)).collect();
    let residents: Vec<u32> = (0..NPCS as u32).collect();
    let mut best = u128::MAX;
    for _ in 0..20 {
        w.decs.copy_from_slice(&decs);
        let t0 = std::time::Instant::now();
        assert_eq!(w.load(&snap), EktStatus::Ok);
        for (k, (raw, cands)) in frames.iter().enumerate() {
            let mut a = args(&h, raw, cands, &mut w.decs, 0);
            a.life = w.life;
            a.residents = residents.as_ptr();
            a.pulse = 101 + k as u64;
            assert_eq!(think(w.th, &a), EktStatus::Ok);
        }
        best = best.min(t0.elapsed().as_nanos());
    }
    println!(
        "rollback: restore + 8 frames x {NPCS} NPCs = {:.1} us (snapshot {} bytes)",
        best as f64 / 1000.0,
        snap.len()
    );
    // The frames above skipped perception, so re-run the real ticks for
    // the hashes.
    assert_eq!(w.load(&snap), EktStatus::Ok);
    w.decs.copy_from_slice(&decs);
    let again: Vec<u64> = (101..=108).map(|t| w.tick(&h, t)).collect();
    assert_eq!(reference, again);
    if !cfg!(debug_assertions) {
        assert!(best < 1_000_000, "rollback took {best} ns");
    }
}

#[test]
fn attribution_narrows_a_desync_to_the_npc_and_the_input() {
    let h = load();
    let (ta, tb) = (thinker(&h, 64), thinker(&h, 64));
    let (raw, cands) = tick_rows(3, NPCS, &[]);
    // Peer B's game state differs in one field of NPC row 11: ammo.
    let mut raw_b = raw.clone();
    raw_b[11 * FIELDS + 1] += 7.5;
    let mut da = vec![EktDecision::default(); NPCS];
    let mut db = vec![EktDecision::default(); NPCS];
    assert_eq!(
        think(ta, &args(&h, &raw, &cands, &mut da, 3)),
        EktStatus::Ok
    );
    assert_eq!(
        think(tb, &args(&h, &raw_b, &cands, &mut db, 3)),
        EktStatus::Ok
    );
    let mut ha = vec![0u64; NPCS];
    let mut hb = vec![0u64; NPCS];
    // SAFETY: valid buffers of `NPCS` entries.
    unsafe {
        assert_eq!(
            ekt_npc_hashes(da.as_ptr(), NPCS as u32, 9, ha.as_mut_ptr()),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_npc_hashes(db.as_ptr(), NPCS as u32, 9, hb.as_mut_ptr()),
            EktStatus::Ok
        );
        // One row's hash is ekt_decisions_hash of that row.
        let mut one = 0u64;
        assert_eq!(
            ekt_decisions_hash(da.as_ptr().add(4), 1, 9, &mut one),
            EktStatus::Ok
        );
        assert_eq!(one, ha[4]);
    }
    // Every row's input hash: only row 11's differs, in the ammo column.
    let input = |th: *mut EktThinker, r: u32| {
        let mut hash = 0u64;
        let mut cols = [0f32; 64];
        let mut n = 0u32;
        // SAFETY: live thinker, valid outputs.
        let s =
            unsafe { ekt_thinker_row_inputs(th, r, 9, &mut hash, cols.as_mut_ptr(), 64, &mut n) };
        assert_eq!(s, EktStatus::Ok);
        (hash, cols[..n as usize].to_vec())
    };
    let mut diverged = Vec::new();
    for r in 0..NPCS as u32 {
        let (a, b) = (input(ta, r), input(tb, r));
        if a.0 != b.0 {
            let col = (0..a.1.len()).find(|&k| a.1[k].to_bits() != b.1[k].to_bits());
            diverged.push((r, col));
        } else {
            assert_eq!(a.1, b.1);
            assert_eq!(da[r as usize], db[r as usize], "same inputs, same decision");
        }
    }
    let mut ammo = 0u32;
    let mut n = 0usize;
    // SAFETY: live brain; `EKT_NAME_INPUT` names the columns.
    unsafe {
        let mut buf = [0u8; 64];
        for k in 0..8u32 {
            if ekt_brain_name(
                h.brain,
                EKT_NAME_INPUT,
                k,
                buf.as_mut_ptr().cast(),
                64,
                &mut n,
            ) == EktStatus::Ok
                && &buf[..n] == b"ammo_ratio"
            {
                ammo = k;
            }
        }
    }
    assert_eq!(diverged, vec![(11, Some(ammo as usize))]);
    // A row the call did not score is refused; a small buffer reports it.
    let mut c = 0u32;
    let mut hash = 0u64;
    // SAFETY: live thinker, valid outputs.
    unsafe {
        assert_eq!(
            ekt_thinker_row_inputs(ta, 999, 0, &mut hash, ptr::null_mut(), 0, &mut c),
            EktStatus::InvalidArgument
        );
        assert_eq!(
            ekt_thinker_row_inputs(ta, 0, 0, &mut hash, ptr::null_mut(), 0, &mut c),
            EktStatus::CapacityExceeded
        );
        assert!(c > 0 && hash != 0);
        ekt_thinker_destroy(ta);
        ekt_thinker_destroy(tb);
    }
}

fn last_error() -> String {
    let mut msg = [0u8; 256];
    // SAFETY: a live buffer of the given length.
    let len = unsafe { ekt_last_error_message(msg.as_mut_ptr().cast(), msg.len()) };
    String::from_utf8_lossy(&msg[..len]).into_owned()
}

/// `EKT_THINK_RESET_TICK`: the first call after a load may have any tick,
/// and from there the check is back.
#[test]
fn reset_tick_accepts_one_older_tick_and_keeps_the_checks() {
    let h = load();
    let th = thinker(&h, 64);
    let fresh = thinker(&h, 64);
    let (raw, mut cands) = tick_rows(3, 8, &[]);
    let mut decs = vec![EktDecision::default(); 8];
    let tick = |t: u64, flags: u64, decs: &mut [EktDecision], cands: &[NpcCandidates]| {
        let mut a = args(&h, &raw, cands, decs, t);
        a.flags = flags;
        think(th, &a)
    };
    assert_eq!(tick(20, 0, &mut decs, &cands), EktStatus::Ok);
    let at_20 = decs.clone();

    // The game loads a save from tick 5.
    assert_eq!(tick(5, 0, &mut decs, &cands), EktStatus::TickNotAdvancing);
    let msg = last_error();
    assert!(
        msg.starts_with("tick 5 does not advance past the thinker's last tick 20")
            && msg.contains("EKT_THINK_RESET_TICK")
            && msg.contains("ekt_restore"),
        "the message names both fixes: {msg}"
    );
    assert_eq!(decs, at_20, "nothing decided");
    assert_eq!(
        tick(5, EKT_THINK_RESET_TICK, &mut decs, &cands),
        EktStatus::Ok
    );
    // 5 is the last tick now: the check is back on.
    assert_eq!(tick(5, 0, &mut decs, &cands), EktStatus::TickNotAdvancing);
    assert_eq!(tick(4, 0, &mut decs, &cands), EktStatus::TickNotAdvancing);
    assert_eq!(tick(6, 0, &mut decs, &cands), EktStatus::Ok);

    // The flag does not turn the order check off, and a call it refuses
    // leaves the last tick alone.
    let sorted = cands[3].npc_id;
    cands[3].npc_id = cands[2].npc_id;
    let before = decs.clone();
    assert_eq!(
        tick(2, EKT_THINK_RESET_TICK, &mut decs, &cands),
        EktStatus::NpcOrder
    );
    assert_eq!(decs, before, "nothing decided");
    cands[3].npc_id = sorted;
    assert_eq!(tick(6, 0, &mut decs, &cands), EktStatus::TickNotAdvancing);
    assert_eq!(tick(7, 0, &mut decs, &cands), EktStatus::Ok);

    // With the checks off the flag does nothing: the last tick stays 7.
    let both = EKT_THINK_UNCHECKED | EKT_THINK_RESET_TICK;
    assert_eq!(tick(1, both, &mut decs, &cands), EktStatus::Ok);
    assert_eq!(tick(3, 0, &mut decs, &cands), EktStatus::TickNotAdvancing);
    assert_eq!(tick(8, 0, &mut decs, &cands), EktStatus::Ok);

    // An unknown flag bit is still refused.
    assert_eq!(
        tick(9, EKT_THINK_RESET_TICK | 1 << 40, &mut decs, &cands),
        EktStatus::InvalidArgument
    );

    // The flag changes no decision: a fresh thinker, with and without it.
    let mut with = vec![EktDecision::default(); 8];
    let mut without = vec![EktDecision::default(); 8];
    let mut a = args(&h, &raw, &cands, &mut with, 5);
    a.flags = EKT_THINK_RESET_TICK;
    assert_eq!(think(th, &a), EktStatus::Ok);
    assert_eq!(
        think(fresh, &args(&h, &raw, &cands, &mut without, 5)),
        EktStatus::Ok
    );
    assert_eq!(with, without);
    // SAFETY: live handles, destroyed once.
    unsafe {
        ekt_thinker_destroy(fresh);
        ekt_thinker_destroy(th);
    }
}

/// After a load every thinker that decides needs the flag once: each
/// worker's first `ekt_think_range` too.
#[test]
fn reset_tick_on_each_workers_first_range_call() {
    let h = load();
    let workers = [thinker(&h, 64), thinker(&h, 64)];
    let (raw, cands) = tick_rows(3, 8, &[]);
    let mut decs = vec![EktDecision::default(); 8];
    let ranges = [(0u32, 4u32), (4, 4)];
    let batch = |t: u64, flags: [u64; 2], decs: &mut [EktDecision]| {
        let mut out = [EktStatus::Ok; 2];
        for (k, (&th, &(first, count))) in workers.iter().zip(&ranges).enumerate() {
            let mut a = args(&h, &raw, &cands, decs, t);
            a.flags = flags[k];
            // SAFETY: live thinker; the range is inside the batch.
            out[k] = unsafe { ekt_think_range(th, &a, first, count) };
        }
        out
    };
    assert_eq!(batch(20, [0, 0], &mut decs), [EktStatus::Ok; 2]);
    let at_20 = decs.clone();
    // A load back to tick 5: a worker without the flag is refused.
    assert_eq!(
        batch(5, [EKT_THINK_RESET_TICK, 0], &mut decs),
        [EktStatus::Ok, EktStatus::TickNotAdvancing]
    );
    assert_eq!(decs[4..], at_20[4..], "the refused range decided nothing");
    assert_eq!(
        batch(5, [0, EKT_THINK_RESET_TICK], &mut decs),
        [EktStatus::Ok; 2],
        "worker 0 is at tick 5 already; ranges of one tick may repeat it"
    );
    assert_eq!(
        batch(4, [0, 0], &mut decs),
        [EktStatus::TickNotAdvancing; 2]
    );
    assert_eq!(batch(6, [0, 0], &mut decs), [EktStatus::Ok; 2]);
    // SAFETY: live handles, destroyed once.
    unsafe {
        for th in workers {
            ekt_thinker_destroy(th);
        }
    }
}

/// The other way back to "no tick yet": a snapshot of the thinker alone,
/// taken right after it was created. Restoring it resets the tick check.
#[test]
fn restoring_a_snapshot_taken_before_any_tick_resets_the_check() {
    let h = load();
    let th = thinker(&h, 64);
    let (raw, cands) = tick_rows(3, 8, &[]);
    let mut decs = vec![EktDecision::default(); 8];
    let mut size = 0usize;
    // SAFETY: live thinker; NULL life and memory are allowed with one.
    unsafe {
        assert_eq!(
            ekt_snapshot(th, ptr::null(), ptr::null(), ptr::null_mut(), 0, &mut size),
            EktStatus::Ok
        );
        let mut no_tick_yet = vec![0u8; size];
        assert_eq!(
            ekt_snapshot(
                th,
                ptr::null(),
                ptr::null(),
                no_tick_yet.as_mut_ptr(),
                size,
                ptr::null_mut()
            ),
            EktStatus::Ok
        );
        assert_eq!(
            think(th, &args(&h, &raw, &cands, &mut decs, 20)),
            EktStatus::Ok
        );
        assert_eq!(
            think(th, &args(&h, &raw, &cands, &mut decs, 5)),
            EktStatus::TickNotAdvancing
        );
        assert_eq!(
            ekt_restore(
                th,
                ptr::null_mut(),
                ptr::null_mut(),
                no_tick_yet.as_ptr(),
                size
            ),
            EktStatus::Ok
        );
        assert_eq!(
            think(th, &args(&h, &raw, &cands, &mut decs, 5)),
            EktStatus::Ok
        );
        assert_eq!(
            think(th, &args(&h, &raw, &cands, &mut decs, 5)),
            EktStatus::TickNotAdvancing
        );
        ekt_thinker_destroy(th);
    }
}
