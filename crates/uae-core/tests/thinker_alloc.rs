//! Heap allocations made by `CpuThinker::think_batch`, measured with a
//! counting global allocator (own test binary, so the allocator is
//! process-wide and only this test runs in it).
//!
//! Parsing the brain and adapter allocates, once, at load. The decision call
//! itself, including sampled traces and the stale-state check, must allocate
//! nothing.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use uae_core::thinker::apply_decisions;
use uae_core::{Brain, CpuThinker, Decision, NpcCandidates, ObservationAdapter};

struct Counting;

static ALLOCS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static A: Counting = Counting;

#[test]
fn think_batch_allocates_nothing() {
    let brain = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
    let adapter = ObservationAdapter::from_text(
        include_str!("../../../examples/sample_role.adapter"),
        &brain,
    )
    .unwrap();
    const ROWS: usize = 64;
    let fields = adapter.num_fields() as usize;
    let verbs = brain.action_count() as usize;
    let mut thinker = CpuThinker::new(&brain, ROWS as u32, ROWS as u32).unwrap();
    let raw: Vec<f32> = (0..ROWS * fields)
        .map(|i| {
            if i % 7 == 3 {
                f32::NAN
            } else {
                (i % 11) as f32
            }
        })
        .collect();
    let cands: Vec<NpcCandidates> = (0..ROWS)
        .map(|r| {
            let mut c = NpcCandidates {
                npc_id: r as u32,
                interrupt: (r % 9 == 0) as u32,
                trace_sample: 1,
                last_verb_id: (r % verbs) as u32,
                target_mask: 0b11,
                waypoint_mask: 0b11,
                ..NpcCandidates::default()
            };
            // Row 0 may not flee; every row scores every verb against both targets.
            let legal: &[u32] = if r == 0 { &[0, 1, 2] } else { &[0, 1, 2, 3] };
            c.legal_count = legal.len() as u32;
            c.legal_verbs[..legal.len()].copy_from_slice(legal);
            c.target_features[0] = (r % 5) as f32;
            c.target_features[5] = 1.0;
            c
        })
        .collect();
    let mut fresh = vec![Decision::default(); ROWS];
    let mut live = vec![Decision::default(); ROWS];

    let before = ALLOCS.load(Ordering::Relaxed);
    for pulse in 0..100u64 {
        let rep = thinker
            .think_batch(
                &brain,
                pulse,
                Some(&adapter),
                &raw,
                fields,
                &cands,
                &mut fresh,
                ROWS as u32,
            )
            .unwrap();
        assert_eq!(rep.trace_count as usize, ROWS);
        apply_decisions(&rep, pulse, &fresh, &mut live).unwrap();
        assert!(apply_decisions(&rep, pulse + 1, &fresh, &mut live).is_err());
    }
    let after = ALLOCS.load(Ordering::Relaxed);
    assert_eq!(
        after - before,
        0,
        "think_batch allocated {} times",
        after - before
    );

    // Long-term life: goal passes, interrupts, resumes and events allocate nothing either.
    let mut life = uae_core::LifeTable::new(ROWS as u32).unwrap();
    let residents: Vec<u32> = (0..ROWS as u32).collect();
    let mut cands = cands;
    let before = ALLOCS.load(Ordering::Relaxed);
    for pulse in 0..100u64 {
        for (r, c) in cands.iter_mut().enumerate() {
            c.interrupt = ((pulse as usize + r) % 13 < 2) as u32;
        }
        life.push_event((pulse % ROWS as u64) as u32, pulse as u32)
            .unwrap();
        thinker
            .think_batch_life(
                &brain,
                &mut life,
                &residents,
                pulse,
                pulse,
                Some(&adapter),
                &raw,
                fields,
                &cands,
                &mut fresh,
                ROWS as u32,
            )
            .unwrap();
        let _ = life.info(0).unwrap();
    }
    let after = ALLOCS.load(Ordering::Relaxed);
    assert_eq!(
        after - before,
        0,
        "think_batch_life allocated {} times",
        after - before
    );

    // Hot-swap: staging parses (allocates, off the pulse); the flip at the
    // pulse boundary and thinking with the newly live pair allocate nothing.
    let mut slots =
        uae_core::BrainSlots::new(brain.clone(), adapter.clone(), &raw, fields, &cands).unwrap();
    let text = include_str!("../../../examples/sample_role.brain").replacen(
        "  feature ammo_ratio 1.0\n",
        "  feature ammo_ratio 2.0\n",
        1,
    );
    let ad_text = include_str!("../../../examples/sample_role.adapter");
    slots.stage_text(&text, ad_text).unwrap();
    let before = ALLOCS.load(Ordering::Relaxed);
    assert!(slots.flip());
    thinker
        .think_batch(
            slots.live_brain(),
            1,
            Some(slots.live_adapter()),
            &raw,
            fields,
            &cands,
            &mut fresh,
            ROWS as u32,
        )
        .unwrap();
    let after = ALLOCS.load(Ordering::Relaxed);
    assert_eq!(
        after - before,
        0,
        "flip + think allocated {} times",
        after - before
    );
}
