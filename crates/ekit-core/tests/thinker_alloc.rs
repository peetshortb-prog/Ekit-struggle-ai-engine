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
    f3_side_target_features_allocate_nothing();
    perception_allocates_nothing();
    first_call_on_a_fresh_thread_allocates_nothing();
    println!("thinker_alloc: think_batch, think (every option) and think_range, think_batch_life, flip, threaded think_batch, think_budget (round-robin and priority), squads.apply, think_batch_routine, replay record (life and think records too), training record and the perception helpers allocate nothing, from the first call on a fresh thread on");
}

/// Perceive (plain and recorded, rings wrapping), writing features and
/// target features, and proposing search waypoints allocate nothing.
fn perception_allocates_nothing() {
    use ekit_core::perception::PERCEIVE_SEARCHING;
    use ekit_core::{
        MemoryConfig, MemoryTable, NoiseEvent, PerceiveInput, PerceiveTarget, PerceptionBinding,
        ReplayLog, SearchWaypoint,
    };
    let brain = Brain::from_text(include_str!(
        "../../../examples/stealth_guard_perception.brain"
    ))
    .unwrap();
    let ad = ObservationAdapter::from_text(
        include_str!("../../../examples/stealth_guard_perception.adapter"),
        &brain,
    )
    .unwrap();
    const ROWS: usize = 32;
    let bind = PerceptionBinding::from_adapter(&brain, &ad);
    let stride = ad.num_fields() as usize;
    let mut mem = MemoryTable::new(&MemoryConfig::default(), ROWS as u32).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 256 << 10, ROWS as u32).unwrap();
    let mut inputs: Vec<PerceiveInput> = (0..ROWS)
        .map(|r| {
            let mut i = PerceiveInput {
                row: r as u32,
                pos: [r as f32, 0.0, 0.0],
                facing: [0.0, 0.0, 1.0],
                target_count: 2,
                flags: PERCEIVE_SEARCHING,
                damage: if r % 4 == 0 { 0.3 } else { 0.0 },
                damage_from: 7,
                ..PerceiveInput::default()
            };
            i.targets[0] = PerceiveTarget {
                target_id: 7,
                hostile: 1,
                pos: [r as f32, 0.0, 5.0],
                ..PerceiveTarget::default()
            };
            i.targets[1] = PerceiveTarget {
                target_id: 8,
                pos: [r as f32 + 1.0, 0.0, 3.0],
                ..PerceiveTarget::default()
            };
            i
        })
        .collect();
    let noises = [NoiseEvent {
        pos: [3.0, 0.0, 3.0],
        loudness: 0.8,
        radius: 20.0,
        source_id: 7,
        ..NoiseEvent::default()
    }];
    let rows: Vec<u32> = (0..ROWS as u32).collect();
    let mut raw = vec![0.0f32; ROWS * stride];
    let mut cands = vec![NpcCandidates::default(); ROWS];
    for c in &mut cands {
        c.target_ids[0] = 7;
        c.target_mask = 1;
    }
    let spots: Vec<SearchWaypoint> = (0..40)
        .map(|i| SearchWaypoint {
            id: i,
            pos: [i as f32 * 1.5, 0.0, 4.0],
            ..SearchWaypoint::default()
        })
        .collect();
    let mut ids = [0u32; 8];
    let before = ALLOCS.load(Ordering::Relaxed);
    for pulse in 0..200u32 {
        for (r, i) in inputs.iter_mut().enumerate() {
            // Walk, so stimuli, spots and known targets wrap their rings.
            i.pos[0] = (r as u32 * 3 + pulse) as f32 * 2.0;
            i.targets[1].target_id = 100 + pulse % 20;
        }
        if pulse % 2 == 0 {
            mem.perceive(&inputs, &noises).unwrap();
        } else {
            mem.perceive_recorded(&mut log, &bind, 0, &inputs, &noises)
                .unwrap();
        }
        mem.write_features(&bind, &rows, &mut raw, stride).unwrap();
        mem.write_target_features(&bind, &rows, &mut cands).unwrap();
        for r in 0..ROWS as u32 {
            mem.propose_search(r, &spots, &mut ids).unwrap();
            mem.fill_search(r, &spots, &mut cands[r as usize]).unwrap();
        }
    }
    let after = ALLOCS.load(Ordering::Relaxed);
    assert!(log.dropped() == 0 && log.bytes_used() > 0);
    assert_eq!(
        after - before,
        0,
        "the perception helpers allocated {} times",
        after - before
    );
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

    // A hot-swapped brain with more response curves has wider rows than
    // the workspace was created for: its first call grows the row buffers,
    // once, and every call after that allocates nothing.
    {
        let curved = Brain::from_text(
            &include_str!("../../../examples/sample_role.brain").replacen(
                "  feature threat_level 1.5",
                "  feature threat_level 1.5 curve logistic mid=0.7 k=8",
                1,
            ),
        )
        .unwrap();
        assert!(curved.input_count() > brain.input_count());
        let curved_ad = ObservationAdapter::from_text(
            include_str!("../../../examples/sample_role.adapter"),
            &curved,
        )
        .unwrap();
        let mut th = CpuThinker::new(&brain, ROWS as u32, ROWS as u32).unwrap();
        let mut d = vec![Decision::default(); ROWS];
        let mut call = |pulse: u64| {
            th.think_batch(
                &curved,
                pulse,
                Some(&curved_ad),
                &raw,
                fields,
                &cands,
                &mut d,
                ROWS as u32,
            )
            .unwrap();
        };
        let before = ALLOCS.load(Ordering::Relaxed);
        call(0);
        let grew = ALLOCS.load(Ordering::Relaxed) - before;
        // The five row buffers, at most.
        assert!(
            (1..=5).contains(&grew),
            "the first call with a wider brain allocated {grew} times"
        );
        let before = ALLOCS.load(Ordering::Relaxed);
        for pulse in 1..100 {
            call(pulse);
        }
        let n = ALLOCS.load(Ordering::Relaxed) - before;
        assert_eq!(n, 0, "calls after the workspace grew allocated {n} times");
    }

    // The args call with every option on (fixed-point rows, candidate
    // scoring, outcomes, why snapshots, candidate indices, life) and its
    // range form allocate nothing either.
    {
        use ekit_core::{Candidate, CandidateRun, Inputs, ThinkArgs, ThinkOut, Why};
        let q48: Vec<i64> = raw
            .iter()
            .map(|&x| if x.is_nan() { 0 } else { (x * 65536.0) as i64 })
            .collect();
        let list: Vec<Candidate> = (0..ROWS * 40)
            .map(|i| Candidate {
                id: i as u32,
                action_id: if i % 5 == 0 { 1 } else { ekit_core::NO_ID },
                score: (i % 13) as f32 * 0.1,
                features: [(i % 7) as f32, (i % 3) as f32, 0.0, 0.0],
                token_slot_id: 0,
            })
            .collect();
        let runs: Vec<CandidateRun> = (0..ROWS)
            .map(|r| CandidateRun {
                first: (r * 40) as u32,
                count: (r % 41) as u32,
            })
            .collect();
        let outcomes: Vec<u32> = (0..ROWS).map(|r| (r % 4) as u32).collect();
        let mut idx = vec![0u32; ROWS];
        let mut why = vec![Why::default(); ROWS];
        let mut life = ekit_core::LifeTable::new(ROWS as u32).unwrap();
        let residents: Vec<u32> = (0..ROWS as u32).collect();
        let before = ALLOCS.load(Ordering::Relaxed);
        for pulse in 0..50u64 {
            let args = ThinkArgs::new(&cands, Inputs::Q48_16(&q48))
                .adapter(&adapter, fields)
                .state_version(pulse)
                .candidates(&runs, &list)
                .outcomes(&outcomes)
                .life(&mut life, &residents, pulse);
            let out = ThinkOut::new(&mut fresh).candidate(&mut idx).why(&mut why);
            let rep = thinker.think(&brain, args, out).unwrap();
            assert_eq!(rep.trace_count as usize, ROWS);
            for (first, n) in [(0u32, 20u32), (20, 44)] {
                let args = ThinkArgs::new(&cands, Inputs::F32(&raw))
                    .adapter(&adapter, fields)
                    .candidates(&runs, &list)
                    .outcomes(&outcomes);
                let r = first as usize..(first + n) as usize;
                let out = ThinkOut::new(&mut fresh[r.clone()])
                    .candidate(&mut idx[r.clone()])
                    .why(&mut why[r]);
                thinker.think_range(&brain, args, out, first, n).unwrap();
            }
        }
        let after = ALLOCS.load(Ordering::Relaxed);
        assert_eq!(
            after - before,
            0,
            "think with every option allocated {} times",
            after - before
        );

        // Recording those calls (format 12 think records, every option and
        // life, the ring wrapping) allocates nothing.
        let mut log = ekit_core::ReplayLog::new(&brain, &adapter, 1_500_000, ROWS as u32).unwrap();
        let life_before = vec![0u32; ROWS * ekit_core::life::LIFE_ROW_WORDS];
        let rep = ekit_core::ThinkReport {
            rows_processed: ROWS as u32,
            ..Default::default()
        };
        let modes = vec![ekit_core::ModeState::default(); ROWS];
        let before = ALLOCS.load(Ordering::Relaxed);
        for pulse in 0..60u64 {
            let call = ekit_core::ThinkCall::new(
                pulse,
                Inputs::Q48_16(&q48),
                fields,
                &cands,
                &fresh,
                &fresh,
                &rep,
            )
            .candidates(&runs, &list)
            .outcomes(&outcomes)
            .out_candidate(&idx)
            .modes(&modes)
            .checked(true)
            .life(ekit_core::ThinkCallLife {
                pulse,
                residents: &residents,
                before: &life_before,
                after: ekit_core::LifeAfter::Table(&life),
            });
            log.record_think(&call).unwrap();
        }
        let after = ALLOCS.load(Ordering::Relaxed);
        assert!(log.dropped() > 0, "the ring wrapped");
        assert_eq!(
            after - before,
            0,
            "replay record_think allocated {} times",
            after - before
        );
    }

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

    // Recording life (format 8): the residents' state before the call, the
    // recorded events and the life record, wrapping the ring, allocate nothing.
    let mut llog = ekit_core::ReplayLog::new(&brain, &adapter, 160 << 10, ROWS as u32).unwrap();
    let mut words = vec![0u32; ROWS * ekit_core::LIFE_ROW_WORDS];
    let prev = fresh.clone();
    let rep = ekit_core::ThinkReport::default();
    let before = ALLOCS.load(Ordering::Relaxed);
    for pulse in 0..60u64 {
        life.push_event_recorded(&mut llog, (pulse % ROWS as u64) as u32, pulse as u32)
            .unwrap();
        for (k, &r) in residents.iter().enumerate() {
            words[k * ekit_core::LIFE_ROW_WORDS..(k + 1) * ekit_core::LIFE_ROW_WORDS]
                .copy_from_slice(&life.row_words(r).unwrap());
        }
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
        llog.record_life(
            pulse,
            &raw,
            fields,
            &cands,
            &prev,
            &fresh,
            &rep,
            Some(thinker.row_modes()),
            pulse,
            &residents,
            &words,
            &life,
        )
        .unwrap();
    }
    let after = ALLOCS.load(Ordering::Relaxed);
    assert!(llog.dropped() > 0, "the life ring wrapped");
    assert_eq!(
        after - before,
        0,
        "replay record_life allocated {} times",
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
    let mut cur = ekit_core::CrowdCursor::with_wall_clock_budget(BIG as u32).unwrap();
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

/// A job system hands the batch to a thread that never decided before:
/// its first call (a success and a failure) allocates nothing either. The
/// count starts inside the thread, after std's own thread start-up; the
/// spawning thread waits in `join` meanwhile.
fn first_call_on_a_fresh_thread_allocates_nothing() {
    let brain = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
    let adapter = ObservationAdapter::from_text(
        include_str!("../../../examples/sample_role.adapter"),
        &brain,
    )
    .unwrap();
    const ROWS: usize = 64;
    let fields = adapter.num_fields() as usize;
    let mut thinker = CpuThinker::new(&brain, ROWS as u32, ROWS as u32).unwrap();
    let raw: Vec<f32> = (0..ROWS * fields).map(|i| (i % 11) as f32).collect();
    let cands: Vec<NpcCandidates> = (0..ROWS)
        .map(|r| {
            let mut c = NpcCandidates {
                npc_id: r as u32,
                trace_sample: 1,
                legal_count: 4,
                ..NpcCandidates::default()
            };
            c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
            c
        })
        .collect();
    let mut out = vec![Decision::default(); ROWS];
    let n = std::thread::scope(|s| {
        s.spawn(|| {
            let before = ALLOCS.load(Ordering::Relaxed);
            thinker
                .think_batch(
                    &brain,
                    1,
                    Some(&adapter),
                    &raw,
                    fields,
                    &cands,
                    &mut out,
                    ROWS as u32,
                )
                .unwrap();
            // Rows of the wrong length: refused.
            assert!(thinker
                .think_batch(
                    &brain,
                    2,
                    Some(&adapter),
                    &raw,
                    fields + 1,
                    &cands,
                    &mut out,
                    ROWS as u32
                )
                .is_err());
            ALLOCS.load(Ordering::Relaxed) - before
        })
        .join()
        .unwrap()
    });
    assert_eq!(
        n, 0,
        "the first think_batch calls on a fresh thread allocated {n} times"
    );
}

fn f3_side_target_features_allocate_nothing() {
    use ekit_core::{
        ExtraTargetFeatures, ReplayLog, ThinkArgs, ThinkCall, ThinkOut, MAX_TARGET_FEATURES,
    };
    let mut btxt = String::from(
        "brain_version = 1\nschema_version = 1\nmin_format = 20\nconfidence_threshold = 0.0\n\
         safe_action = hold\nsurvive_action = hold\nfeatures = dist\n\
         target_features = tf0, tf1, tf2, tf3, tf4, tf5, tf6, tf7, tf8, tf9, tf10, tf11, tf12, tf13, tf14, tf15\n\
         action hold\n  bias 0.0\naction strike\n  bias 0.2\n  feature dist 0.1\n",
    );
    for k in 0..16 {
        btxt.push_str(&format!("  target tf{k} 0.1\n"));
    }
    let brain = Brain::from_text(&btxt).unwrap();
    let ad =
        ObservationAdapter::from_text("schema_version = 1\nmap dist -> dist\n", &brain).unwrap();
    const N: usize = 64;
    let mut th = CpuThinker::new(&brain, N as u32, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 20, N as u32).unwrap();
    let raw = vec![1.0f32; N];
    let npcs: Vec<NpcCandidates> = (0..N)
        .map(|r| {
            let mut c = NpcCandidates {
                npc_id: r as u32,
                legal_count: 2,
                target_mask: 0b11,
                ..NpcCandidates::default()
            };
            c.legal_verbs[..2].copy_from_slice(&[0, 1]);
            c.target_ids[0] = 1;
            c.target_ids[1] = 2;
            c.target_features[..MAX_TARGET_FEATURES].fill(0.5);
            c.target_features[MAX_TARGET_FEATURES..2 * MAX_TARGET_FEATURES].fill(0.25);
            c
        })
        .collect();
    let row_extra = vec![0.3f32; N * 32 * 12];
    let extra = ExtraTargetFeatures {
        count: 12,
        row_features: &row_extra,
        cand_features: &[],
    };
    let mut out = vec![Decision::default(); N];
    let before_dec = out.clone();
    // Warm up one call? Actually from the very first call, CpuThinker::new pre-allocates.
    let before = ALLOCS.load(Ordering::Relaxed);
    for sv in 1..=5u64 {
        let rep = th
            .think(
                &brain,
                ThinkArgs::new(&npcs, &raw[..])
                    .adapter(&ad, 1)
                    .state_version(sv)
                    .with_extra_target_features(extra),
                ThinkOut::new(&mut out),
            )
            .unwrap();
        th.think_range(
            &brain,
            ThinkArgs::new(&npcs, &raw[..])
                .adapter(&ad, 1)
                .state_version(sv)
                .with_extra_target_features(extra),
            ThinkOut::new(&mut out[..N / 2]),
            0,
            N as u32 / 2,
        )
        .unwrap();
        log.record_think(
            &ThinkCall::new(sv, &raw[..], 1, &npcs, &before_dec, &out, &rep)
                .extra_target_features(extra),
        )
        .unwrap();
    }
    let after = ALLOCS.load(Ordering::Relaxed);
    assert_eq!(
        after - before,
        0,
        "F-3 16-TF path allocated {} times",
        after - before
    );
}
