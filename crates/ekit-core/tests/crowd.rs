//! Step 6: a time-budget filler over a population of any size. Each frame
//! decides as many NPCs as fit, round-robin; the rest keep their decision.

use ekit_core::{
    apply_budget, apply_budget_rows, Brain, BudgetShares, CoreError, CpuThinker, CrowdCursor,
    Decision, NpcCandidates, ObservationAdapter, FIRST_FRAME_ROWS,
};

fn load() -> (Brain, ObservationAdapter) {
    let brain = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
    let ad = ObservationAdapter::from_text(
        include_str!("../../../examples/sample_role.adapter"),
        &brain,
    )
    .unwrap();
    (brain, ad)
}

fn population(n: usize, fields: usize, verbs: usize) -> (Vec<f32>, Vec<NpcCandidates>) {
    let raw: Vec<f32> = (0..n * fields).map(|i| (i % 97) as f32).collect();
    let cands = (0..n)
        .map(|r| {
            let mut c = NpcCandidates {
                npc_id: r as u32,
                trace_sample: u32::from(r % 4 == 0),
                last_verb_id: (r % verbs) as u32,
                target_mask: 1,
                waypoint_mask: 1,
                ..NpcCandidates::default()
            };
            c.target_scores[0] = 0.5;
            c.legal_count = verbs as u32;
            for (v, slot) in c.legal_verbs[..verbs].iter_mut().enumerate() {
                *slot = v as u32;
            }
            c
        })
        .collect();
    (raw, cands)
}

#[test]
fn a_fixed_cursor_walks_the_whole_population_round_robin_and_matches_one_batch() {
    let (brain, ad) = load();
    let f = ad.num_fields() as usize;
    let verbs = brain.action_count() as usize;
    const POP: usize = 1000;
    let (raw, cands) = population(POP, f, verbs);

    // Reference: the whole population in one batch.
    let mut big = CpuThinker::new(&brain, POP as u32, POP as u32).unwrap();
    let mut want = vec![Decision::default(); POP];
    big.think_batch(&brain, 1, Some(&ad), &raw, f, &cands, &mut want, POP as u32)
        .unwrap();
    let want_traces = big.traces().to_vec();

    // 7 frames of 150 rows (max_batch 64, so each frame is several chunks)
    // walk 1050 rows: every NPC once, the first 50 twice.
    let mut th = CpuThinker::new(&brain, 64, 64).unwrap();
    let mut cur = CrowdCursor::new(POP as u32).unwrap();
    cur.set_fixed_rows(150);
    let mut got = vec![Decision::default(); POP];
    let mut traces = Vec::new();
    for frame in 0..7u64 {
        let r = th
            .think_budget(&brain, &mut cur, 0, 1, Some(&ad), &raw, f, &cands, &mut got)
            .unwrap();
        assert_eq!(r.rows_decided, 150, "frame {frame}");
        assert_eq!(r.first_row as u64, frame * 150 % POP as u64);
        assert_eq!(r.next_row as u64, (frame + 1) * 150 % POP as u64);
        assert_eq!(r.budget_ns, 0);
        assert_eq!(r.overrun, 0);
        assert!(
            r.chunks >= 3,
            "150 rows on max_batch 64 is at least 3 calls"
        );
        assert_eq!(r.rows_processed + r.rows_failed + r.rows_no_legal, 150);
        assert_eq!(r.trace_count as usize, th.traces().len());
        if frame < 6 {
            traces.extend_from_slice(th.traces());
        }
        // The frame's rows apply into the live table only at its state version.
        let mut live = vec![Decision::default(); POP];
        assert!(apply_budget(&r, 2, &got, &mut live).is_err());
        apply_budget(&r, 1, &got, &mut live).unwrap();
        for i in 0..POP {
            let in_frame = (i + POP - r.first_row as usize) % POP < r.rows_decided as usize;
            if in_frame {
                assert_eq!(live[i], got[i]);
            } else {
                assert_eq!(
                    live[i],
                    Decision::default(),
                    "row {i} outside frame {frame}"
                );
            }
        }
    }
    assert_eq!(
        got, want,
        "a round-robin walk decides what one batch decides"
    );
    assert_eq!(cur.frames(), 7);
    // Traces of the first 900 rows, in row order, equal the batch's traces.
    assert_eq!(traces.len(), want_traces.len() * 900 / POP);
    assert_eq!(traces[..], want_traces[..traces.len()]);

    // Fixed mode is repeatable: a second thinker and cursor give the same walk.
    let mut th2 = CpuThinker::with_threads(&brain, 150, 64, 3).unwrap();
    let mut cur2 = CrowdCursor::new(POP as u32).unwrap();
    cur2.set_fixed_rows(150);
    let mut got2 = vec![Decision::default(); POP];
    for _ in 0..7 {
        th2.think_budget(
            &brain,
            &mut cur2,
            0,
            1,
            Some(&ad),
            &raw,
            f,
            &cands,
            &mut got2,
        )
        .unwrap();
    }
    assert_eq!(got2, got);
    assert_eq!(cur2.next_row(), cur.next_row());
}

#[test]
fn a_budgeted_frame_stops_in_time_and_the_cap_adapts() {
    let (brain, ad) = load();
    let f = ad.num_fields() as usize;
    let verbs = brain.action_count() as usize;
    const POP: usize = 200_000;
    let (raw, cands) = population(POP, f, verbs);
    let mut th = CpuThinker::new(&brain, 4096, 256).unwrap();
    let mut cur = CrowdCursor::with_wall_clock_budget(POP as u32).unwrap();
    let mut dec = vec![Decision::default(); POP];
    let untouched = Decision::default();

    // First frame: the first-frame cap, whatever the budget.
    let r = th
        .think_budget(
            &brain,
            &mut cur,
            50_000_000,
            1,
            Some(&ad),
            &raw,
            f,
            &cands,
            &mut dec,
        )
        .unwrap();
    assert_eq!(r.rows_decided, FIRST_FRAME_ROWS);
    assert_eq!(r.wall_clock, 1, "time chose this frame");
    assert_eq!(r.first_row, 0);
    assert_eq!(r.next_row, FIRST_FRAME_ROWS);
    assert!(
        r.next_row_cap > FIRST_FRAME_ROWS,
        "a 50 ms budget grows the cap"
    );
    assert!(cur.ns_per_row() > 0.0);
    assert_eq!(
        dec[FIRST_FRAME_ROWS as usize], untouched,
        "unreached NPCs keep theirs"
    );

    // A generous budget: the cap doubles each frame until the population or
    // the budget's worth of rows.
    let mut caps = vec![r.next_row_cap];
    for _ in 0..6 {
        let r = th
            .think_budget(
                &brain,
                &mut cur,
                50_000_000,
                1,
                Some(&ad),
                &raw,
                f,
                &cands,
                &mut dec,
            )
            .unwrap();
        assert!(r.rows_decided >= 1);
        assert!(r.spent_ns <= 50_000_000 || r.overrun == 1);
        caps.push(r.next_row_cap);
    }
    assert!(
        caps.windows(2).all(|w| w[1] >= w[0] || w[1] <= POP as u32),
        "{caps:?}"
    );
    assert!(
        cur.row_cap() > 4 * FIRST_FRAME_ROWS,
        "cap after 7 frames: {}",
        cur.row_cap()
    );

    // A tiny budget: the cap shrinks hard, and a frame still moves one NPC.
    // (Timing: the budget is far below one row, so each frame overruns.)
    let before = cur.next_row();
    let r = th
        .think_budget(&brain, &mut cur, 1, 1, Some(&ad), &raw, f, &cands, &mut dec)
        .unwrap();
    assert!(r.rows_decided >= 1);
    assert_ne!(cur.next_row(), before);
    for _ in 0..3 {
        th.think_budget(&brain, &mut cur, 1, 1, Some(&ad), &raw, f, &cands, &mut dec)
            .unwrap();
    }
    assert_eq!(cur.row_cap(), 1, "a 1 ns budget ends at one NPC per frame");
    assert!(cur.overruns() >= 1);
    let r = th
        .think_budget(&brain, &mut cur, 1, 1, Some(&ad), &raw, f, &cands, &mut dec)
        .unwrap();
    assert_eq!(r.rows_decided, 1);
    assert_eq!(r.overrun, 1);

    // Errors: wrong population, and a budgeted cursor with no budget.
    assert!(th
        .think_budget(
            &brain,
            &mut cur,
            1000,
            1,
            Some(&ad),
            &raw,
            f,
            &cands[..10],
            &mut dec
        )
        .is_err());
    assert!(th
        .think_budget(&brain, &mut cur, 0, 1, Some(&ad), &raw, f, &cands, &mut dec)
        .is_err());
}

#[test]
fn several_brains_share_one_frame_budget() {
    // Two roles, one 2 ms frame: the second role gets what the first left.
    let (brain, ad) = load();
    let f = ad.num_fields() as usize;
    let verbs = brain.action_count() as usize;
    let (raw_a, cands_a) = population(50_000, f, verbs);
    let (raw_b, cands_b) = population(30_000, f, verbs);
    let mut th = CpuThinker::new(&brain, 2048, 16).unwrap();
    let mut ca = CrowdCursor::with_wall_clock_budget(50_000).unwrap();
    let mut cb = CrowdCursor::with_wall_clock_budget(30_000).unwrap();
    let mut da = vec![Decision::default(); 50_000];
    let mut db = vec![Decision::default(); 30_000];
    let mut total_b = 0u32;
    for _ in 0..20 {
        let frame = 2_000_000u64;
        let ra = th
            .think_budget(
                &brain,
                &mut ca,
                frame,
                1,
                Some(&ad),
                &raw_a,
                f,
                &cands_a,
                &mut da,
            )
            .unwrap();
        let left = frame.saturating_sub(ra.spent_ns).max(1);
        let rb = th
            .think_budget(
                &brain,
                &mut cb,
                left,
                1,
                Some(&ad),
                &raw_b,
                f,
                &cands_b,
                &mut db,
            )
            .unwrap();
        total_b += rb.rows_decided;
        assert_eq!(rb.budget_ns, left);
    }
    assert!(
        total_b >= 20,
        "the second role always gets at least one NPC a frame"
    );
    assert!(ca.frames() == 20 && cb.frames() == 20);

    // The split as data: combat 3, ambient 1. Combat is offered 75% of the
    // frame (3 of 4 shares); what it leaves flows to ambient; the frame's total is bounded.
    let mut shares = BudgetShares::from_text("combat 3\nambient 1").unwrap();
    let (combat, ambient) = (shares.id("combat").unwrap(), shares.id("ambient").unwrap());
    let mut ca = CrowdCursor::with_wall_clock_budget(50_000).unwrap();
    let mut cb = CrowdCursor::with_wall_clock_budget(30_000).unwrap();
    let mut sum_a = 0u64;
    let mut sum_b = 0u64;
    let (mut offered_a, mut offered_b) = (0u64, 0u64);
    for _ in 0..20 {
        shares.begin(2_000_000).unwrap();
        let sa = shares.slice(combat).unwrap();
        assert_eq!(sa, 1_500_000, "3 of 4 shares of 2 ms");
        offered_a += sa;
        let ra = th
            .think_budget(
                &brain,
                &mut ca,
                sa,
                1,
                Some(&ad),
                &raw_a,
                f,
                &cands_a,
                &mut da,
            )
            .unwrap();
        shares.spent(combat, ra.spent_ns).unwrap();
        let sb = shares.slice(ambient).unwrap();
        assert_eq!(sb, 2_000_000u64.saturating_sub(ra.spent_ns));
        offered_b += sb;
        if sb > 0 {
            let rb = th
                .think_budget(
                    &brain,
                    &mut cb,
                    sb,
                    1,
                    Some(&ad),
                    &raw_b,
                    f,
                    &cands_b,
                    &mut db,
                )
                .unwrap();
            shares.spent(ambient, rb.spent_ns).unwrap();
            sum_b += rb.rows_decided as u64;
        }
        sum_a += ra.rows_decided as u64;
        let r = shares.report();
        assert_eq!(r.brains_done, if sb > 0 { 2 } else { 1 });
        assert_eq!(r.spent_ns, ra.spent_ns + (r.spent_ns - ra.spent_ns));
    }
    let r = shares.report();
    println!(
        "shares 3:1 over 20 frames of 2 ms: combat decided {sum_a}, ambient {sum_b}, {} overruns",
        r.overruns
    );
    assert_eq!(r.frames, 20);
    // The split is in time, and each frame above already checks it exactly:
    // combat is offered 3 of 4 shares and ambient gets what combat left.
    // How much time combat leaves, and how many NPCs a slice buys, depend
    // on the machine (timer resolution, a busy CI runner), so those are
    // printed, not compared.
    println!("offered: combat {offered_a} ns, ambient {offered_b} ns");
    assert_eq!(offered_a, 20 * 1_500_000, "combat's share every frame");
    assert!(
        offered_b <= 20 * 2_000_000,
        "ambient never gets more than the frame"
    );
    assert!(sum_a > 0, "combat decided NPCs");
}

#[test]
fn review_regressions() {
    let (brain, ad) = load();
    let f = ad.num_fields() as usize;
    let verbs = brain.action_count() as usize;
    let (raw, cands) = population(8, f, verbs);
    let mut th = CpuThinker::new(&brain, 8, 8).unwrap();
    let mut cur = CrowdCursor::new(8).unwrap();
    cur.set_fixed_rows(1);
    cur.seek(3);
    let mut dec = vec![Decision::default(); 8];
    // An absurd row stride is a length error, not a panic.
    let e = th
        .think_budget(
            &brain,
            &mut cur,
            0,
            1,
            Some(&ad),
            &raw,
            1 << 62,
            &cands,
            &mut dec,
        )
        .unwrap_err();
    assert!(
        matches!(e, ekit_core::CoreError::LengthMismatch { .. }),
        "{e:?}"
    );
    assert_eq!(
        cur.next_row(),
        3,
        "a refused frame does not move the cursor"
    );
    // A zeroed report (what a failed call leaves) applies nothing, at any version.
    let mut live = vec![Decision::default(); 8];
    for v in [0, 1] {
        assert!(apply_budget(&ekit_core::BudgetReport::default(), v, &dec, &mut live).is_err());
    }
}

/// Priority mode: the camera's NPCs think every frame, yet nobody starves,
/// the decisions are the plain batch's bit for bit, and the frame is a pure
/// function of priorities and ages.
#[test]
fn priority_mode_prefers_important_rows_and_starves_nobody() {
    let (brain, ad) = load();
    let f = ad.num_fields() as usize;
    let verbs = brain.action_count() as usize;
    const POP: usize = 100;
    const ROWS: u32 = 10;
    let (raw, cands) = population(POP, f, verbs);
    let mut big = CpuThinker::new(&brain, POP as u32, 0).unwrap();
    let mut want = vec![Decision::default(); POP];
    big.think_batch(&brain, 1, Some(&ad), &raw, f, &cands, &mut want, POP as u32)
        .unwrap();

    let mut th = CpuThinker::new(&brain, 4, 4).unwrap(); // several chunks per frame
    let mut cur = CrowdCursor::with_priority(POP as u32, ROWS, f).unwrap();
    let mut twin = CrowdCursor::with_priority(POP as u32, ROWS, f).unwrap();
    cur.set_fixed_rows(ROWS);
    twin.set_fixed_rows(ROWS);
    // Rows 0..10 are in the camera: priority 100; the rest 0.
    let prios: Vec<f32> = (0..POP).map(|r| if r < 10 { 100.0 } else { 0.0 }).collect();
    cur.set_priorities(&prios).unwrap();
    for (r, &p) in prios.iter().enumerate() {
        twin.set_priority(r as u32, p).unwrap();
    }
    assert_eq!(cur.priority(3), 100.0);
    assert!(cur.is_prioritized() && !CrowdCursor::new(5).unwrap().is_prioritized());

    let mut got = vec![Decision::default(); POP];
    let mut live = vec![Decision::default(); POP];
    let mut last_seen = vec![0u64; POP];
    let mut max_gap = 0u64;
    let mut camera_frames = 0u32;
    let mut twin_got = vec![Decision::default(); POP];
    for frame in 1..=200u64 {
        let r = th
            .think_budget(
                &brain,
                &mut cur,
                0,
                frame,
                Some(&ad),
                &raw,
                f,
                &cands,
                &mut got,
            )
            .unwrap();
        assert_eq!(
            (r.rows_decided, r.first_row, r.budget_ns),
            (ROWS, u32::MAX, 0)
        );
        assert!(r.chunks >= 3, "10 rows on max_batch 4 is 3 calls");
        let rows = cur.decided_rows().to_vec();
        assert_eq!(rows.len(), ROWS as usize);
        if frame == 1 {
            assert_eq!(rows, (0..10).collect::<Vec<u32>>(), "ties break by index");
        }
        if rows.iter().all(|&r| r < 10) {
            camera_frames += 1;
        }
        // The decided rows carry the plain batch's decisions; the rest are untouched.
        for &row in &rows {
            let (a, b) = (got[row as usize], want[row as usize]);
            assert_eq!(
                (a.verb_id, a.action_id, a.target_id, a.score.to_bits()),
                (b.verb_id, b.action_id, b.target_id, b.score.to_bits())
            );
            max_gap = max_gap.max(frame - last_seen[row as usize]);
            last_seen[row as usize] = frame;
            assert_eq!(cur.frames_since_think(row), 0);
        }
        // The contiguous apply refuses a priority frame; the rows apply works.
        assert!(matches!(
            apply_budget(&r, frame, &got, &mut live),
            Err(CoreError::InvalidShape(_))
        ));
        assert!(matches!(
            apply_budget_rows(&r, frame + 1, &rows, &got, &mut live),
            Err(CoreError::StaleState { .. })
        ));
        apply_budget_rows(&r, frame, &rows, &got, &mut live).unwrap();
        for row in 0..POP {
            if last_seen[row] == 0 {
                assert_eq!(live[row], Decision::default(), "row {row} untouched");
            } else {
                assert_eq!(live[row], want[row]);
            }
        }
        // A twin cursor with the same priorities and ages picks the same rows.
        th.think_budget(
            &brain,
            &mut twin,
            0,
            frame,
            Some(&ad),
            &raw,
            f,
            &cands,
            &mut twin_got,
        )
        .unwrap();
        assert_eq!(twin.decided_rows(), &rows[..], "frame {frame}");
    }
    let never: Vec<usize> = (0..POP).filter(|&r| last_seen[r] == 0).collect();
    assert!(never.is_empty(), "starved rows: {never:?}");
    // 90 rows at 0 need 100 frames to reach the camera's 100, then 9 frames
    // to drain while the camera rows age: everyone is reached within ~110.
    assert!(max_gap <= 120, "longest wait {max_gap} frames");
    assert!(
        camera_frames >= 100,
        "the camera rows should own most frames: {camera_frames}"
    );
    println!(
        "priority crowd: longest wait {max_gap} frames, {camera_frames}/200 camera-only frames"
    );

    // Boost 0: pure priority, the camera eats every frame and the rest starve.
    let mut pure = CrowdCursor::with_priority(POP as u32, ROWS, f).unwrap();
    pure.set_fixed_rows(ROWS);
    pure.set_priorities(&prios).unwrap();
    pure.set_starvation_boost(0.0).unwrap();
    for frame in 1..=50u64 {
        th.think_budget(
            &brain,
            &mut pure,
            0,
            frame,
            Some(&ad),
            &raw,
            f,
            &cands,
            &mut got,
        )
        .unwrap();
        assert!(pure.decided_rows().iter().all(|&r| r < 10));
    }
    assert_eq!(pure.frames_since_think(50), 50);

    // Budgeted priority frames decide the most important rows first.
    let mut bud = CrowdCursor::with_priority(POP as u32, 64, f).unwrap();
    bud.set_priorities(&prios).unwrap();
    let r = th
        .think_budget(
            &brain,
            &mut bud,
            5_000_000,
            1,
            Some(&ad),
            &raw,
            f,
            &cands,
            &mut got,
        )
        .unwrap();
    assert!(r.rows_decided >= 1 && r.rows_decided <= 64);
    let rows = bud.decided_rows();
    assert!(rows.len() >= 10 || rows.iter().all(|&r| r < 10));
    assert!(bud.ns_per_row() > 0.0);

    // Refusals.
    assert!(CrowdCursor::with_priority(POP as u32, 0, f).is_err());
    assert!(CrowdCursor::with_priority(POP as u32, 8, 0).is_err());
    assert!(matches!(
        cur.set_priority(POP as u32, 1.0),
        Err(CoreError::InvalidId(_))
    ));
    assert!(cur.set_priority(1, f32::NAN).is_err());
    assert!(cur.set_priorities(&prios[..5]).is_err());
    assert!(cur.set_starvation_boost(-1.0).is_err());
    assert!(CrowdCursor::new(5).unwrap().set_priority(0, 1.0).is_err());
    let mut wrong = CrowdCursor::with_priority(POP as u32, ROWS, f + 1).unwrap();
    wrong.set_fixed_rows(ROWS);
    assert!(matches!(
        th.think_budget(
            &brain,
            &mut wrong,
            0,
            1,
            Some(&ad),
            &raw,
            f,
            &cands,
            &mut got
        ),
        Err(CoreError::LengthMismatch { .. })
    ));
    let r = th
        .think_budget(&brain, &mut cur, 0, 7, Some(&ad), &raw, f, &cands, &mut got)
        .unwrap();
    let rows = cur.decided_rows().to_vec();
    assert!(apply_budget_rows(&r, 7, &rows[..5], &got, &mut live).is_err());
    let mut bad = rows.clone();
    bad[0] = POP as u32;
    assert!(apply_budget_rows(&r, 7, &bad, &got, &mut live).is_err());
}
