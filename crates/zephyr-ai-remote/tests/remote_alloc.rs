//! The client's per-frame calls (`submit`, `poll`, `read`, `check`) perform
//! no heap allocation, measured with a counting global allocator that counts
//! only on the test thread (own test binary).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use zephyr_ai_core::gpu::MatmulKernel;
use zephyr_ai_core::graph::CpuExecutor;
use zephyr_ai_core::{Graph, Shape};
use zephyr_ai_remote::proto::code;
use zephyr_ai_remote::{PrepareOpts, RemoteEngine, RemoteError, RemoteOptions};

struct Counting;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

fn note() {
    // `try_with`: never touch a thread-local that is being torn down.
    let on = COUNTING.try_with(Cell::get).unwrap_or(false);
    if on {
        let _ = ALLOCS.try_with(|a| a.set(a.get() + 1));
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        note();
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static A: Counting = Counting;

/// Allocations made by `f` on this thread.
fn count<R>(f: impl FnOnce() -> R) -> (R, u64) {
    ALLOCS.with(|a| a.set(0));
    COUNTING.with(|c| c.set(true));
    let r = f();
    COUNTING.with(|c| c.set(false));
    (r, ALLOCS.with(Cell::get))
}

#[test]
fn client_frame_calls_allocate_nothing() {
    // The counter works: a Vec allocation on this thread is seen.
    let (v, n) = count(|| vec![1u8; 32]);
    assert!(n >= 1 && v.len() == 32, "counting allocator inactive");
    let o = RemoteOptions {
        host_path: Some(PathBuf::from(env!("CARGO_BIN_EXE_zai-host"))),
        ..RemoteOptions::default()
    };
    let mut r = match RemoteEngine::spawn(o) {
        Ok(r) => r,
        Err(RemoteError::Host {
            code: code::NO_ADAPTER,
            message,
        }) if std::env::var("ZAI_REQUIRE_GPU").as_deref() != Ok("1") => {
            println!("SKIP: no GPU adapter in the host ({message})");
            return;
        }
        Err(e) => panic!("cannot start zai-host: {e}"),
    };
    let mut g = Graph::new();
    let a = g.input(Shape::matrix(64, 32).unwrap()).unwrap();
    let b = g.input(Shape::matrix(32, 48).unwrap()).unwrap();
    let p = g.matmul(a, b).unwrap();
    let y = g.add(p, p).unwrap();
    g.mark_output(y).unwrap();
    let plan = r
        .prepare(
            &g,
            PrepareOpts {
                matmul: MatmulKernel::Tiled,
                slice: None,
                cap_ns: 0,
            },
        )
        .unwrap();
    let av: Vec<f32> = (0..64 * 32).map(|i| (i % 7) as f32).collect();
    let bv: Vec<f32> = (0..32 * 48).map(|i| (i % 5) as f32).collect();
    let mut out = vec![0.0f32; 64 * 48];
    let ins: [&[f32]; 2] = [&av, &bv];

    // Frame loop: submit, poll every "frame", read when ready. Bounded by
    // wall time, not a frame count (frame length differs per OS).
    let jobs = 50u32;
    let mut total = 0u64;
    let mut done_jobs = 0;
    let mut polls = 0u64;
    let mut frames = 0u64;
    let mut ticket = None;
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(60) {
        frames += 1;
        let ((), n) = count(|| {
            r.check().unwrap();
            match ticket {
                None if done_jobs < jobs => ticket = Some(r.submit(plan, &ins).unwrap()),
                None => {}
                Some(t) => {
                    polls += 1;
                    if r.poll(t).unwrap() {
                        r.read(plan, t, &mut [&mut out]).unwrap();
                        ticket = None;
                        done_jobs += 1;
                    }
                }
            }
        });
        total += n;
        if done_jobs >= jobs && ticket.is_none() {
            break;
        }
        std::thread::sleep(Duration::from_micros(50));
    }
    println!(
        "client frame calls: {done_jobs} jobs, {polls} polls, {frames} frames in {:.0} ms, {total} heap allocations (last host job {:.2} ms)",
        t0.elapsed().as_secs_f64() * 1e3,
        r.last_host_ns() as f64 / 1e6
    );
    assert_eq!(
        done_jobs,
        jobs,
        "jobs did not finish in 60 s (in flight: {:?}, lost: {:?})",
        ticket,
        r.lost_reason()
    );
    assert_eq!(total, 0, "client hot path allocated");
    let mut want = vec![0.0f32; 64 * 48];
    CpuExecutor::new(&g)
        .unwrap()
        .run(&g, &ins, &mut [&mut want])
        .unwrap();
    assert_eq!(out, want, "small integers: exact on any adapter");

    // The remote CPU thinker: `think` allocates nothing on success either.
    use zephyr_ai_core::{Decision, NpcCandidates, TraceEntry};
    let brain_txt = include_str!("../../../examples/sample_role.brain");
    let adapter_txt = include_str!("../../../examples/sample_role.adapter");
    const ROWS: usize = 32;
    let rb = r
        .load_brain(brain_txt, Some(adapter_txt), ROWS as u32, ROWS as u32)
        .unwrap();
    let raw: Vec<f32> = (0..ROWS * 5).map(|i| (i % 9) as f32).collect();
    let cands: Vec<NpcCandidates> = (0..ROWS)
        .map(|i| {
            let mut c = NpcCandidates {
                npc_id: i as u32,
                trace_sample: 1,
                target_mask: 0b11,
                waypoint_mask: 1,
                legal_count: 4,
                ..NpcCandidates::default()
            };
            c.legal_verbs[..4].copy_from_slice(&[3, 2, 1, 0]);
            c.target_features[1] = i as f32;
            c
        })
        .collect();
    let mut dec = vec![Decision::default(); ROWS];
    let mut tr = vec![TraceEntry::default(); ROWS];
    let mut think_allocs = 0u64;
    for pulse in 0..50u64 {
        let ((rep, n), a) = count(|| r.think(rb, pulse, &raw, &cands, &mut dec, &mut tr).unwrap());
        assert_eq!((rep.state_version, n), (pulse, ROWS));
        think_allocs += a;
    }
    println!("remote think: 50 batches of {ROWS} rows, {think_allocs} heap allocations");
    assert_eq!(think_allocs, 0, "remote think allocated");

    // The rest of the pulse through the host (protocol 5): life think and
    // events, the budget filler (fixed rows and budgeted), the flip.
    use zephyr_ai_core::CrowdCursor;
    use zephyr_ai_remote::{RemoteBrainOptions, RemoteSlots};
    let life = r.life_create(ROWS as u32).unwrap();
    let residents: Vec<u32> = (0..ROWS as u32).collect();
    let mut cursor = CrowdCursor::new(ROWS as u32).unwrap();
    cursor.set_fixed_rows(12);
    let mut budgeted = CrowdCursor::new(ROWS as u32).unwrap();
    let mut slots = RemoteSlots::new(
        &mut r,
        brain_txt,
        adapter_txt,
        &raw[..4 * 5],
        5,
        &cands[..4],
        &RemoteBrainOptions {
            max_batch: ROWS as u32,
            max_trace: ROWS as u32,
            threads: 1,
            gpu_rows: 0,
        },
    )
    .unwrap();
    slots.stage_text(&mut r, brain_txt, adapter_txt).unwrap();
    let mut pulse_allocs = 0u64;
    for pulse in 0..20u64 {
        let ((), a) = count(|| {
            r.life_push_event(life, (pulse % ROWS as u64) as u32, 4)
                .unwrap();
            let (rep, _) = r
                .think_life(
                    rb, life, &residents, pulse, pulse, &raw, &cands, &mut dec, &mut tr,
                )
                .unwrap();
            assert_eq!(rep.state_version, pulse);
            let b = r
                .think_budget(rb, &mut cursor, 0, pulse, &raw, &cands, &mut dec, &mut tr)
                .unwrap();
            assert_eq!(b.rows_decided, 12);
            let b = r
                .think_budget(
                    rb,
                    &mut budgeted,
                    5_000_000,
                    pulse,
                    &raw,
                    &cands,
                    &mut dec,
                    &mut tr,
                )
                .unwrap();
            assert!(b.rows_decided >= 1);
            let _ = r.life_info(life, 3).unwrap();
            if pulse == 10 {
                assert!(slots.flip());
            }
        });
        pulse_allocs += a;
    }
    println!("remote pulse: 20 pulses of life think + events + two budget frames + a flip, {pulse_allocs} heap allocations");
    assert_eq!(pulse_allocs, 0, "remote pulse calls allocated");
}
