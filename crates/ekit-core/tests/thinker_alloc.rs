//! Heap allocations made by `CpuThinker::think_batch`, measured with a
//! counting global allocator. Own test binary with no test harness
//! (`harness = false`): the allocator is process-wide, so no other thread
//! but the thinker's own may run while it counts.
//!
//! Parsing the brain and adapter allocates, once, at load. The decision call
//! itself, including sampled traces and the stale-state check, must allocate
//! nothing.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use ekit_core::thinker::apply_decisions;
use ekit_core::{Brain, CpuThinker, Decision, NpcCandidates, ObservationAdapter};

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

fn main() {
    think_batch_allocates_nothing();
    println!("thinker_alloc: think_batch, think_batch_life, flip, threaded think_batch, think_budget (round-robin and priority), squads.apply, think_batch_routine, replay record and training record allocate nothing");
}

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
    let mut life = ekit_core::LifeTable::new(ROWS as u32).unwrap();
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
        ekit_core::BrainSlots::new(brain.clone(), adapter.clone(), &raw, fields, &cands).unwrap();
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

    // Worker threads: started at creation; a call wakes them, sums their
    // reports and copies their traces without allocating.
    const BIG: usize = 2048;
    let mut threaded = CpuThinker::with_threads(&brain, BIG as u32, BIG as u32, 4).unwrap();
    assert_eq!(threaded.threads(), 4);
    let raw_big: Vec<f32> = raw.iter().copied().cycle().take(BIG * fields).collect();
    let cands_big: Vec<NpcCandidates> = cands.iter().copied().cycle().take(BIG).collect();
    let mut out_big = vec![Decision::default(); BIG];
    let mut fresh_big = vec![Decision::default(); BIG];
    let before = ALLOCS.load(Ordering::Relaxed);
    for pulse in 0..50u64 {
        let rep = threaded
            .think_batch(
                &brain,
                pulse,
                Some(&adapter),
                &raw_big,
                fields,
                &cands_big,
                &mut out_big,
                BIG as u32,
            )
            .unwrap();
        assert_eq!(rep.rows_processed as usize + rep.rows_failed as usize, BIG);
        assert_eq!(rep.trace_count as usize, BIG);
    }
    let after = ALLOCS.load(Ordering::Relaxed);
    assert_eq!(
        after - before,
        0,
        "threaded think_batch allocated {} times",
        after - before
    );

    // Budgeted frames over a population larger than max_batch: several
    // chunks, wrapping, traces gathered; nothing allocated.
    let mut cur = ekit_core::CrowdCursor::new(BIG as u32).unwrap();
    let mut small = CpuThinker::new(&brain, 300, 64).unwrap();
    let mut pcur = ekit_core::CrowdCursor::with_priority(BIG as u32, 700, fields).unwrap();
    let prios: Vec<f32> = (0..BIG).map(|i| (i % 13) as f32).collect();
    let before = ALLOCS.load(Ordering::Relaxed);
    for pulse in 0..50u64 {
        let r = small
            .think_budget(
                &brain,
                &mut cur,
                200_000,
                pulse,
                Some(&adapter),
                &raw_big,
                fields,
                &cands_big,
                &mut out_big,
            )
            .unwrap();
        assert!(r.rows_decided >= 1);
        ekit_core::apply_budget(&r, pulse, &out_big, &mut fresh_big).unwrap();
    }
    cur.set_fixed_rows(700);
    for pulse in 0..20u64 {
        let r = small
            .think_budget(
                &brain,
                &mut cur,
                0,
                pulse,
                Some(&adapter),
                &raw_big,
                fields,
                &cands_big,
                &mut out_big,
            )
            .unwrap();
        assert_eq!(r.rows_decided, 700);
        assert!(
            r.chunks == 3 || r.chunks == 4,
            "3 chunks of 300, or 4 when wrapping"
        );
    }
    // Priority mode: select, gather, chunks, scatter, in both modes.
    for pulse in 0..20u64 {
        pcur.set_priorities(&prios).unwrap();
        pcur.set_priority(5, 99.0).unwrap();
        // Alternate budgeted and fixed-rows frames.
        pcur.set_fixed_rows(if pulse % 2 == 0 { 0 } else { 700 });
        let r = small
            .think_budget(
                &brain,
                &mut pcur,
                if pulse % 2 == 0 { 200_000 } else { 0 },
                pulse,
                Some(&adapter),
                &raw_big,
                fields,
                &cands_big,
                &mut out_big,
            )
            .unwrap();
        assert!(r.rows_decided >= 1 && r.first_row == u32::MAX);
        ekit_core::apply_budget_rows(&r, pulse, pcur.decided_rows(), &out_big, &mut fresh_big)
            .unwrap();
    }
    let after = ALLOCS.load(Ordering::Relaxed);
    assert_eq!(
        after - before,
        0,
        "think_budget allocated {} times",
        after - before
    );

    // Squad followers: copying leaders onto followers allocates nothing.
    let mut squads = ekit_core::Squads::new(BIG as u32).unwrap();
    for i in (1..BIG as u32).filter(|i| i % 4 != 0) {
        squads.set_leader(i, i / 4 * 4).unwrap();
    }
    let before = ALLOCS.load(Ordering::Relaxed);
    for _ in 0..20 {
        let r = squads.apply(&cands_big, &mut out_big).unwrap();
        assert_eq!(r.followers, squads.followers());
    }
    let after = ALLOCS.load(Ordering::Relaxed);
    assert_eq!(
        after - before,
        0,
        "squads.apply allocated {} times",
        after - before
    );

    // Routines: schedule, needs and orders (and the board's commit)
    // allocate nothing.
    {
        let sq = Brain::from_text(include_str!("../../../examples/squad_orders.brain")).unwrap();
        let vil =
            Brain::from_text(include_str!("../../../examples/villager_schedule.brain")).unwrap();
        let n = 64usize;
        let mut board = ekit_core::OrderBoard::new(8).unwrap();
        let mut rows = vec![ekit_core::RoutineRow::default(); n];
        for (i, r) in rows.iter_mut().enumerate() {
            r.group_id = (i % 8) as u32;
            r.lead_group_id = ((i + 1) % 8) as u32;
        }
        let mut cands = vec![NpcCandidates::default(); n];
        for (i, c) in cands.iter_mut().enumerate() {
            c.npc_id = i as u32;
            c.legal_count = sq.action_count();
            for v in 0..sq.action_count() {
                c.legal_verbs[v as usize] = v;
            }
        }
        let feats: Vec<f32> = (0..n * 4).map(|k| (k % 7) as f32 / 7.0).collect();
        let vfeats: Vec<f32> = (0..n * 5).map(|k| (k % 11) as f32 * 2.0).collect();
        let mut out = vec![ekit_core::Decision::default(); n];
        let mut th_sq = CpuThinker::new(&sq, n as u32, 8).unwrap();
        let mut th_v = CpuThinker::new(&vil, n as u32, 8).unwrap();
        let mut vcands = cands.clone();
        for c in &mut vcands {
            c.legal_count = vil.action_count();
        }
        let before = ALLOCS.load(Ordering::Relaxed);
        for pulse in 0..20u64 {
            th_sq
                .think_batch_routine(
                    &sq,
                    &mut rows,
                    Some(&mut board),
                    pulse,
                    pulse,
                    None,
                    &feats,
                    0,
                    &cands,
                    &mut out,
                    n as u32,
                )
                .unwrap();
            th_v.think_batch_routine(
                &vil, &mut rows, None, pulse, pulse, None, &vfeats, 0, &vcands, &mut out, n as u32,
            )
            .unwrap();
        }
        let after = ALLOCS.load(Ordering::Relaxed);
        assert_eq!(
            after - before,
            0,
            "think_batch_routine allocated {} times",
            after - before
        );
    }

    // Replay log: recording a call into the ring (including wrapping and
    // dropping old records) allocates nothing.
    let mut log = ekit_core::ReplayLog::new(&brain, &adapter, 2_500_000, BIG as u32).unwrap();
    let rep = ekit_core::ThinkReport {
        rows_processed: BIG as u32,
        ..Default::default()
    };
    let before = ALLOCS.load(Ordering::Relaxed);
    for pulse in 0..40u64 {
        log.record(
            pulse, &raw_big, fields, &cands_big, &fresh_big, &out_big, &rep,
        )
        .unwrap();
    }
    let after = ALLOCS.load(Ordering::Relaxed);
    assert!(log.dropped() > 0, "the ring wrapped");
    assert_eq!(
        after - before,
        0,
        "replay record allocated {} times",
        after - before
    );

    // Training log: recording rows with rewards (adapting each row, wrapping
    // the ring) allocates nothing.
    let mut tlog = ekit_core::TrainLog::new(&brain, 300_000).unwrap();
    let rewards = vec![0.5f32; BIG];
    let before = ALLOCS.load(Ordering::Relaxed);
    for pulse in 0..20u64 {
        tlog.record_batch(
            pulse,
            Some(&adapter),
            &raw_big,
            fields,
            &cands_big,
            &out_big,
            &rewards,
        )
        .unwrap();
    }
    let after = ALLOCS.load(Ordering::Relaxed);
    assert!(tlog.dropped() > 0, "the ring wrapped");
    assert_eq!(
        after - before,
        0,
        "training record allocated {} times",
        after - before
    );
}
