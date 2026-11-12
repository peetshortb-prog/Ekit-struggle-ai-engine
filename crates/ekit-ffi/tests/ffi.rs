//! Drives the C ABI from Rust exactly as a C caller would.

// The deprecated think calls are still part of the ABI and tested.
#![allow(deprecated)]
// Without `gpu` the GPU tests are compiled out and their helpers go unused.
#![cfg_attr(not(feature = "gpu"), allow(dead_code))]

use std::ffi::CStr;
use std::ptr;
use std::sync::Mutex;

use ekt::*;

/// `ekt_thinker_gpu_cutoff_rows` of a live thinker.
unsafe fn cutoff_of(th: *const EktThinker) -> u32 {
    let mut v = 0u32;
    // SAFETY: forwarded caller contract.
    assert_eq!(
        unsafe { ekt_thinker_gpu_cutoff_rows(th, &mut v) },
        EktStatus::Ok
    );
    v
}

/// `ekt_squads_leader_of` of a live squad table.
unsafe fn leader_of(sq: *const EktSquads, npc: u32) -> u32 {
    let mut v = 0u32;
    // SAFETY: forwarded caller contract.
    assert_eq!(
        unsafe { ekt_squads_leader_of(sq, npc, &mut v) },
        EktStatus::Ok
    );
    v
}

/// Tests that create an engine run one at a time: concurrent device and
/// pipeline creation on several devices crashed inside the Vulkan loader on
/// lavapipe (see ekit-core/tests/gpu.rs).
static GPU_SERIAL: Mutex<()> = Mutex::new(());

fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
    GPU_SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

fn last_error() -> String {
    let mut buf = [0 as std::ffi::c_char; 256];
    // SAFETY: buf is valid for 256 bytes.
    unsafe { ekt_last_error_message(buf.as_mut_ptr(), buf.len()) };
    // SAFETY: the function always NUL-terminates when buf_len > 0.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

#[test]
#[cfg(feature = "gpu")]
fn null_and_bad_arguments_are_reported() {
    // SAFETY: deliberately passing NULL / bogus values, which the API must reject.
    unsafe {
        assert_eq!(
            ekt_engine_create(ptr::null(), ptr::null(), ptr::null_mut()),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_graph_input(ptr::null_mut(), ptr::null(), 0, ptr::null_mut()),
            EktStatus::NullPointer
        );
        ekt_engine_destroy(ptr::null_mut());
        ekt_graph_destroy(ptr::null_mut());
        ekt_plan_destroy(ptr::null_mut());

        let mut g = ptr::null_mut();
        assert_eq!(ekt_graph_create(&mut g), EktStatus::Ok);
        let dims = [2u32, 3];
        let mut a = 0u32;
        assert_eq!(
            ekt_graph_input(g, dims.as_ptr(), 5, &mut a),
            EktStatus::ShapeMismatch
        );
        assert_eq!(ekt_graph_input(g, dims.as_ptr(), 2, &mut a), EktStatus::Ok);
        let mut v = 0u32;
        assert_eq!(
            ekt_graph_op(g, 99, a, a, &mut v),
            EktStatus::InvalidArgument
        );
        assert!(last_error().contains("unknown op"));
        assert_eq!(
            ekt_graph_op(g, EktOp::Matmul as u32, a, a, &mut v),
            EktStatus::ShapeMismatch
        );
        assert_eq!(ekt_graph_mark_output(g, 1234), EktStatus::InvalidArgument);
        // Row ops: unary entry point, codes shared with ekit_core::Op.
        for (c, core) in [
            (EktOp::Add, ekit_core::Op::Add),
            (EktOp::Mul, ekit_core::Op::Mul),
            (EktOp::Matmul, ekit_core::Op::MatMul),
            (EktOp::Relu, ekit_core::Op::Relu),
            (EktOp::Softmax, ekit_core::Op::Softmax),
            (EktOp::SumLast, ekit_core::Op::SumLast),
            (EktOp::MaxLast, ekit_core::Op::MaxLast),
            (EktOp::SumAll, ekit_core::Op::SumAll),
            (EktOp::MaxAll, ekit_core::Op::MaxAll),
        ] {
            assert_eq!(c as u32, core as u32);
        }
        assert_eq!(
            ekt_graph_op(g, EktOp::Relu as u32, a, a, &mut v),
            EktStatus::InvalidArgument
        );
        assert!(last_error().contains("ekt_graph_unary"));
        assert_eq!(
            ekt_graph_unary(g, EktOp::Add as u32, a, &mut v),
            EktStatus::InvalidArgument
        );
        assert_eq!(
            ekt_graph_unary(g, 99, a, &mut v),
            EktStatus::InvalidArgument
        );
        assert_eq!(
            ekt_graph_unary(ptr::null_mut(), EktOp::Relu as u32, a, &mut v),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_graph_unary(g, EktOp::Softmax as u32, 777, &mut v),
            EktStatus::InvalidArgument
        );
        assert_eq!(
            ekt_graph_unary(g, EktOp::SumLast as u32, a, ptr::null_mut()),
            EktStatus::NullPointer
        );
        for op in [
            EktOp::Relu,
            EktOp::Softmax,
            EktOp::SumLast,
            EktOp::MaxLast,
            EktOp::SumAll,
            EktOp::MaxAll,
        ] {
            assert_eq!(ekt_graph_unary(g, op as u32, a, &mut v), EktStatus::Ok);
        }
        ekt_graph_destroy(g);

        // Async entry points reject NULL handles/out-params without a GPU.
        let mut t = EktTicket {
            engine_id: 9,
            generation: 9,
            slot: 9,
            reserved: 9,
        };
        assert_eq!(
            ekt_plan_submit(ptr::null_mut(), ptr::null(), ptr::null(), 0, &mut t),
            EktStatus::NullPointer
        );
        assert_eq!(t, EktTicket::default(), "ticket zeroed on failure");
        assert_eq!(
            ekt_plan_submit(
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
                0,
                ptr::null_mut()
            ),
            EktStatus::NullPointer
        );
        let mut ready = 7;
        assert_eq!(
            ekt_ticket_poll(ptr::null_mut(), t, &mut ready),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_ticket_wait(ptr::null_mut(), t, 0, &mut ready),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_ticket_read(ptr::null_mut(), ptr::null(), t, ptr::null(), 0),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_ticket_release(ptr::null_mut(), t),
            EktStatus::NullPointer
        );
        for (code, text) in [
            (8, "ring busy"),
            (9, "not ready"),
            (10, "invalid ticket"),
            (
                15,
                "allocator locked: ekt_set_allocator must come first, once",
            ),
            (16, "not supported by this build"),
        ] {
            assert_eq!(CStr::from_ptr(ekt_status_str(code)).to_str().unwrap(), text);
        }

        let s = CStr::from_ptr(ekt_status_str(12345));
        assert_eq!(s.to_str().unwrap(), "unknown status");
        assert_eq!(ekt_abi_version(), EKT_ABI_VERSION);
    }
}

#[test]
#[cfg(feature = "gpu")]
fn end_to_end_through_c_abi() {
    let _serial = gpu_serial();
    // SAFETY: all pointers below reference live locals of the right size.
    unsafe {
        let mut cfg = std::mem::zeroed::<EktRingConfig>();
        assert_eq!(ekt_ring_config_default(&mut cfg), EktStatus::Ok);
        let mut eng = ptr::null_mut();
        match ekt_engine_create(&cfg, ptr::null(), &mut eng) {
            EktStatus::Ok => {}
            EktStatus::NoAdapter | EktStatus::Unsupported => {
                if std::env::var("EKT_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("EKT_REQUIRE_GPU=1 but no adapter: {}", last_error());
                }
                eprintln!("SKIP: no GPU adapter ({})", last_error());
                assert!(eng.is_null());
                return;
            }
            s => panic!("engine create failed: {s:?} {}", last_error()),
        }
        let mut before = 0u64;
        assert_eq!(ekt_engine_buffer_creations(eng, &mut before), EktStatus::Ok);

        // y = (a @ b) + c
        let mut g = ptr::null_mut();
        assert_eq!(ekt_graph_create(&mut g), EktStatus::Ok);
        let (mut a, mut b, mut c, mut ab, mut y) = (0, 0, 0, 0, 0);
        assert_eq!(
            ekt_graph_input(g, [2u32, 3].as_ptr(), 2, &mut a),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_input(g, [3u32, 2].as_ptr(), 2, &mut b),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_input(g, [2u32, 2].as_ptr(), 2, &mut c),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_op(g, EktOp::Matmul as u32, a, b, &mut ab),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_op(g, EktOp::Add as u32, ab, c, &mut y),
            EktStatus::Ok
        );
        assert_eq!(ekt_graph_mark_output(g, y), EktStatus::Ok);
        let mut plan = ptr::null_mut();
        assert_eq!(
            ekt_plan_create(eng, g, ptr::null(), 0, &mut plan),
            EktStatus::Ok
        );
        ekt_graph_destroy(g); // plan owns a copy

        let av = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let bv = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
        let cv = [1.0f32, 1.0, 1.0, 1.0];
        let mut out = [0.0f32; 4];
        let ins = [
            EktTensorView {
                data: av.as_ptr(),
                len: 6,
            },
            EktTensorView {
                data: bv.as_ptr(),
                len: 6,
            },
            EktTensorView {
                data: cv.as_ptr(),
                len: 4,
            },
        ];
        let outs = [EktTensorViewMut {
            data: out.as_mut_ptr(),
            len: 4,
        }];
        for _ in 0..50 {
            assert_eq!(
                ekt_plan_run(eng, plan, ins.as_ptr(), 3, outs.as_ptr(), 1),
                EktStatus::Ok,
                "{}",
                last_error()
            );
        }
        assert_eq!(out, [59.0, 65.0, 140.0, 155.0]);

        // Wrong length and aliasing output are rejected.
        let short = [EktTensorViewMut {
            data: out.as_mut_ptr(),
            len: 3,
        }];
        assert_eq!(
            ekt_plan_run(eng, plan, ins.as_ptr(), 3, short.as_ptr(), 1),
            EktStatus::ShapeMismatch
        );
        let alias = [EktTensorViewMut {
            data: cv.as_ptr() as *mut f32,
            len: 4,
        }];
        assert_eq!(
            ekt_plan_run(eng, plan, ins.as_ptr(), 3, alias.as_ptr(), 1),
            EktStatus::InvalidArgument
        );
        assert!(last_error().contains("overlaps"));

        let mut after = 0u64;
        assert_eq!(ekt_engine_buffer_creations(eng, &mut after), EktStatus::Ok);
        assert_eq!(before, after, "buffers created while running");

        ekt_plan_destroy(plan);
        ekt_engine_destroy(eng);
    }
}

/// Engine + `y = (a @ b) + c` plan, or `None` (SKIP) without an adapter.
unsafe fn setup() -> Option<(*mut EktEngine, *mut EktPlan)> {
    // SAFETY (whole fn): pointers reference live locals of the right size.
    unsafe {
        let mut eng = ptr::null_mut();
        match ekt_engine_create(ptr::null(), ptr::null(), &mut eng) {
            EktStatus::Ok => {}
            EktStatus::NoAdapter | EktStatus::Unsupported => {
                if std::env::var("EKT_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("EKT_REQUIRE_GPU=1 but no adapter: {}", last_error());
                }
                eprintln!("SKIP: no GPU adapter ({})", last_error());
                return None;
            }
            s => panic!("engine create failed: {s:?} {}", last_error()),
        }
        let mut g = ptr::null_mut();
        assert_eq!(ekt_graph_create(&mut g), EktStatus::Ok);
        let (mut a, mut b, mut c, mut ab, mut y) = (0, 0, 0, 0, 0);
        assert_eq!(
            ekt_graph_input(g, [2u32, 3].as_ptr(), 2, &mut a),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_input(g, [3u32, 2].as_ptr(), 2, &mut b),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_input(g, [2u32, 2].as_ptr(), 2, &mut c),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_op(g, EktOp::Matmul as u32, a, b, &mut ab),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_op(g, EktOp::Add as u32, ab, c, &mut y),
            EktStatus::Ok
        );
        assert_eq!(ekt_graph_mark_output(g, y), EktStatus::Ok);
        let mut plan = ptr::null_mut();
        assert_eq!(
            ekt_plan_create(eng, g, ptr::null(), 0, &mut plan),
            EktStatus::Ok
        );
        ekt_graph_destroy(g);
        Some((eng, plan))
    }
}

fn view(v: &[f32]) -> EktTensorView {
    EktTensorView {
        data: v.as_ptr(),
        len: v.len(),
    }
}

fn view_mut(v: &mut [f32]) -> EktTensorViewMut {
    EktTensorViewMut {
        data: v.as_mut_ptr(),
        len: v.len(),
    }
}

/// Inputs for frame `i` (c varies so frames are distinguishable).
fn frame_inputs(i: usize) -> ([f32; 6], [f32; 6], [f32; 4]) {
    let k = (i % 7) as f32;
    (
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        [k, k + 1.0, k + 2.0, k + 3.0],
    )
}

fn expected(i: usize) -> [f32; 4] {
    let (_, _, c) = frame_inputs(i);
    [58.0 + c[0], 64.0 + c[1], 139.0 + c[2], 154.0 + c[3]]
}

#[test]
#[cfg(feature = "gpu")]
fn async_submit_poll_read_through_c_abi() {
    let _serial = gpu_serial();
    // SAFETY: all pointers below reference live locals of the right size.
    unsafe {
        let Some((eng, plan)) = setup() else { return };
        let mut before = 0u64;
        assert_eq!(ekt_engine_buffer_creations(eng, &mut before), EktStatus::Ok);

        let (a0, b0, c0) = frame_inputs(0);
        let (a1, b1, c1) = frame_inputs(1);
        let (a2, b2, c2) = frame_inputs(2);
        let ins0 = [view(&a0), view(&b0), view(&c0)];
        let ins1 = [view(&a1), view(&b1), view(&c1)];
        let ins2 = [view(&a2), view(&b2), view(&c2)];
        let mut out = [0.0f32; 4];
        let mut sync_out = [0.0f32; 4];

        // Sync reference for frame 0.
        let souts = [view_mut(&mut sync_out)];
        assert_eq!(
            ekt_plan_run(eng, plan, ins0.as_ptr(), 3, souts.as_ptr(), 1),
            EktStatus::Ok
        );
        assert_eq!(sync_out, expected(0));

        // Two frames in flight, third is BUSY (also for the sync run).
        let (mut t0, mut t1, mut t2) = Default::default();
        assert_eq!(
            ekt_plan_submit(eng, plan, ins0.as_ptr(), 3, &mut t0),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_plan_submit(eng, plan, ins1.as_ptr(), 3, &mut t1),
            EktStatus::Ok
        );
        assert_ne!(t0, t1);
        assert_ne!(t0.engine_id, 0);
        assert_eq!(
            ekt_plan_submit(eng, plan, ins2.as_ptr(), 3, &mut t2),
            EktStatus::Busy
        );
        assert_eq!(t2, EktTicket::default());
        assert!(last_error().contains("busy"));
        let outs = [view_mut(&mut out)];
        assert_eq!(
            ekt_plan_run(eng, plan, ins2.as_ptr(), 3, outs.as_ptr(), 1),
            EktStatus::Busy
        );

        // Non-blocking poll until ready, then read.
        let mut ready = u32::MAX;
        let mut polls = 0u64;
        loop {
            assert_eq!(ekt_ticket_poll(eng, t0, &mut ready), EktStatus::Ok);
            assert!(ready == 0 || ready == 1);
            if ready == 1 {
                break;
            }
            polls += 1;
            assert!(polls < 50_000_000, "frame never completed");
        }
        let outs = [view_mut(&mut out)];
        assert_eq!(
            ekt_ticket_read(eng, plan, t0, outs.as_ptr(), 1),
            EktStatus::Ok
        );
        assert_eq!(out, sync_out, "async result differs from sync run");
        // Double read is rejected.
        assert_eq!(
            ekt_ticket_read(eng, plan, t0, outs.as_ptr(), 1),
            EktStatus::InvalidTicket
        );
        assert_eq!(
            ekt_ticket_poll(eng, t0, &mut ready),
            EktStatus::InvalidTicket
        );
        assert_eq!(ekt_ticket_release(eng, t0), EktStatus::InvalidTicket);

        // Bad output views keep the ticket valid.
        assert_eq!(
            ekt_ticket_read(eng, plan, t1, ptr::null(), 1),
            EktStatus::NullPointer
        );
        let mut short = [0.0f32; 3];
        let bad = [view_mut(&mut short)];
        assert_eq!(
            ekt_ticket_read(eng, plan, t1, bad.as_ptr(), 1),
            EktStatus::ShapeMismatch
        );
        assert_eq!(
            ekt_ticket_wait(eng, t1, EKT_WAIT_INFINITE, &mut ready),
            EktStatus::Ok
        );
        assert_eq!(ready, 1);
        let outs = [view_mut(&mut out)];
        assert_eq!(
            ekt_ticket_read(eng, plan, t1, outs.as_ptr(), 1),
            EktStatus::Ok
        );
        assert_eq!(out, expected(1));

        // Stale (forged generation), foreign engine id, all-zero ticket.
        for bogus in [
            EktTicket {
                generation: t1.generation + 100,
                ..t1
            },
            EktTicket {
                engine_id: t1.engine_id + 1000,
                ..t1
            },
            EktTicket { slot: 1_000, ..t1 },
            EktTicket::default(),
        ] {
            assert_eq!(
                ekt_ticket_poll(eng, bogus, &mut ready),
                EktStatus::InvalidTicket
            );
            assert_eq!(
                ekt_ticket_wait(eng, bogus, 0, ptr::null_mut()),
                EktStatus::InvalidTicket
            );
            assert_eq!(
                ekt_ticket_read(eng, plan, bogus, outs.as_ptr(), 1),
                EktStatus::InvalidTicket
            );
            assert_eq!(ekt_ticket_release(eng, bogus), EktStatus::InvalidTicket);
        }
        // Null out-params on a live engine.
        assert_eq!(
            ekt_plan_submit(eng, ptr::null(), ins0.as_ptr(), 3, &mut t2),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_plan_submit(eng, plan, ptr::null(), 3, &mut t2),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_ticket_poll(eng, t1, ptr::null_mut()),
            EktStatus::NullPointer
        );

        // Release without reading, with a zero-timeout wait first.
        assert_eq!(
            ekt_plan_submit(eng, plan, ins2.as_ptr(), 3, &mut t2),
            EktStatus::Ok
        );
        ready = u32::MAX;
        assert_eq!(ekt_ticket_wait(eng, t2, 0, &mut ready), EktStatus::Ok);
        assert!(ready == 0 || ready == 1);
        assert_eq!(ekt_ticket_release(eng, t2), EktStatus::Ok);
        assert_eq!(ekt_ticket_release(eng, t2), EktStatus::InvalidTicket);

        // 200 async frames, two in flight, results checked, no new buffers.
        let mut pending: Option<(usize, EktTicket)> = None;
        let mut bufs: Vec<([f32; 6], [f32; 6], [f32; 4])> = (0..200).map(frame_inputs).collect();
        for (i, (a, b, c)) in bufs.iter_mut().enumerate() {
            let ins = [view(a), view(b), view(c)];
            let mut t = EktTicket::default();
            // The ticket released above keeps its slot until the GPU finishes
            // it, so a submit needing that slot may be BUSY; each retry polls
            // the device without blocking.
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            let mut st = ekt_plan_submit(eng, plan, ins.as_ptr(), 3, &mut t);
            while st == EktStatus::Busy && std::time::Instant::now() < deadline {
                std::thread::yield_now();
                st = ekt_plan_submit(eng, plan, ins.as_ptr(), 3, &mut t);
            }
            assert_eq!(st, EktStatus::Ok, "frame {i}: {}", last_error());
            // Inputs were copied at submit: clobbering them must not matter.
            c.fill(f32::NAN);
            if let Some((j, pt)) = pending.take() {
                let outs = [view_mut(&mut out)];
                let mut st = ekt_ticket_read(eng, plan, pt, outs.as_ptr(), 1);
                if st == EktStatus::NotReady {
                    assert_eq!(
                        ekt_ticket_wait(eng, pt, EKT_WAIT_INFINITE, ptr::null_mut()),
                        EktStatus::Ok
                    );
                    st = ekt_ticket_read(eng, plan, pt, outs.as_ptr(), 1);
                }
                assert_eq!(st, EktStatus::Ok, "frame {j}: {}", last_error());
                assert_eq!(out, expected(j), "frame {j}");
            }
            pending = Some((i, t));
        }
        let (j, pt) = pending.unwrap();
        assert_eq!(
            ekt_ticket_wait(eng, pt, EKT_WAIT_INFINITE, &mut ready),
            EktStatus::Ok
        );
        let outs = [view_mut(&mut out)];
        assert_eq!(
            ekt_ticket_read(eng, plan, pt, outs.as_ptr(), 1),
            EktStatus::Ok
        );
        assert_eq!(out, expected(j));

        // Sync path still works after async use and gives the same answer.
        let souts = [view_mut(&mut sync_out)];
        assert_eq!(
            ekt_plan_run(eng, plan, ins0.as_ptr(), 3, souts.as_ptr(), 1),
            EktStatus::Ok
        );
        assert_eq!(sync_out, expected(0));

        let mut after = 0u64;
        assert_eq!(ekt_engine_buffer_creations(eng, &mut after), EktStatus::Ok);
        assert_eq!(before, after, "buffers created by async frames");
        eprintln!("ffi async: 200 frames, buffers created at init = {after} (unchanged)");

        ekt_plan_destroy(plan);
        ekt_engine_destroy(eng);
    }
}

/// Budgeted job through the C ABI: sliced plan, one tick per "frame",
/// result equal to `ekt_plan_run` on the same plan.
#[test]
#[cfg(feature = "gpu")]
fn budgeted_tick_loop_through_c_abi() {
    let _serial = gpu_serial();
    // SAFETY: all pointers below reference live locals of the right size.
    unsafe {
        // Argument checks need no adapter.
        assert_eq!(
            ekt_engine_tick(ptr::null_mut(), 0, ptr::null_mut()),
            EktStatus::NullPointer
        );
        let mut so = EktSliceOptions {
            reserved_tail: Default::default(),
            max_elementwise_elems: 0,
            reserved: 7,
            max_matmul_macs: 0,
        };
        assert_eq!(ekt_slice_options_default(&mut so), EktStatus::Ok);
        assert_eq!(
            (so.max_elementwise_elems, so.reserved, so.max_matmul_macs),
            (1 << 16, 0, 1 << 20)
        );
        let mut eng = ptr::null_mut();
        let bad = EktEngineOptions {
            reserved_tail: Default::default(),
            gpu_timing: 1,
            reserved: 1,
            max_binding_bytes: 0,
        };
        assert_eq!(
            ekt_engine_create(ptr::null(), &bad, &mut eng),
            EktStatus::InvalidArgument
        );
        assert!(eng.is_null());
        let opts = EktEngineOptions {
            gpu_timing: 1,
            ..EktEngineOptions::default()
        };
        match ekt_engine_create(ptr::null(), &opts, &mut eng) {
            EktStatus::Ok => {}
            EktStatus::NoAdapter | EktStatus::Unsupported => {
                if std::env::var("EKT_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("EKT_REQUIRE_GPU=1 but no adapter: {}", last_error());
                }
                eprintln!("SKIP: no GPU adapter ({})", last_error());
                return;
            }
            s => panic!("engine create failed: {s:?} {}", last_error()),
        }
        let (m, k, n) = (96u32, 40u32, 72u32);
        let mut g = ptr::null_mut();
        assert_eq!(ekt_graph_create(&mut g), EktStatus::Ok);
        let (mut a, mut b, mut c, mut ab, mut y) = (0, 0, 0, 0, 0);
        assert_eq!(
            ekt_graph_input(g, [m, k].as_ptr(), 2, &mut a),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_input(g, [k, n].as_ptr(), 2, &mut b),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_input(g, [m, n].as_ptr(), 2, &mut c),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_op(g, EktOp::Matmul as u32, a, b, &mut ab),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_op(g, EktOp::Add as u32, ab, c, &mut y),
            EktStatus::Ok
        );
        assert_eq!(ekt_graph_mark_output(g, y), EktStatus::Ok);
        let mut plan = ptr::null_mut();
        so.reserved = 1;
        assert_eq!(
            ekt_plan_create(eng, g, &so, 0, &mut plan),
            EktStatus::InvalidArgument
        );
        assert!(plan.is_null());
        so = EktSliceOptions {
            reserved_tail: Default::default(),
            max_elementwise_elems: 512,
            reserved: 0,
            max_matmul_macs: 64 * 64 * 40,
        };
        assert_eq!(ekt_plan_create(eng, g, &so, 0, &mut plan), EktStatus::Ok);
        ekt_graph_destroy(g);

        let av: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) / 8.0).collect();
        let bv: Vec<f32> = (0..k * n).map(|i| ((i % 7) as f32 - 3.0) / 4.0).collect();
        let cv: Vec<f32> = (0..m * n).map(|i| (i % 5) as f32).collect();
        let ins = [view(&av), view(&bv), view(&cv)];
        let mut want = vec![0.0f32; (m * n) as usize];
        assert_eq!(
            ekt_plan_run(eng, plan, ins.as_ptr(), 3, &view_mut(&mut want), 1),
            EktStatus::Ok
        );
        let mut before = 0u64;
        assert_eq!(ekt_engine_buffer_creations(eng, &mut before), EktStatus::Ok);

        let mut t = EktTicket::default();
        assert_eq!(
            ekt_plan_submit_budgeted(eng, plan, ins.as_ptr(), 3, &mut t),
            EktStatus::Ok
        );
        let mut got = vec![f32::NAN; (m * n) as usize];
        assert_eq!(
            ekt_ticket_read(eng, plan, t, &view_mut(&mut got), 1),
            EktStatus::NotReady
        );
        let mut ready = 0;
        let mut submits = 0u32;
        let mut ticks = 0u32;
        let mut measured = 0u32;
        let mut finished = 0u32;
        while ready == 0 {
            let mut r = EktTickReport::default();
            assert_eq!(ekt_engine_tick(eng, 0, &mut r), EktStatus::Ok);
            ticks += 1;
            assert!(ticks < 100_000);
            assert_eq!(r.reserved, 0);
            if r.dispatches > 0 {
                assert_eq!(r.dispatches, 1, "budget 0 submits one dispatch");
                assert_eq!(r.waiting_for_gpu, 0);
                submits += 1;
            }
            if r.previous_slice_gpu_ns != EKT_NO_GPU_TIME {
                measured += 1;
            }
            finished += r.finished_submitting;
            assert_eq!(ekt_ticket_poll(eng, t, &mut ready), EktStatus::Ok);
        }
        assert!(submits >= 4, "{submits} slices");
        assert_eq!(finished, 1);
        eprintln!("ffi tick loop: {ticks} ticks, {submits} slices, {measured} timed");
        assert_eq!(
            ekt_ticket_read(eng, plan, t, &view_mut(&mut got), 1),
            EktStatus::Ok
        );
        assert_eq!(got, want);
        assert_eq!(
            ekt_ticket_read(eng, plan, t, &view_mut(&mut got), 1),
            EktStatus::InvalidTicket
        );
        // Release mid-job.
        assert_eq!(
            ekt_plan_submit_budgeted(eng, plan, ins.as_ptr(), 3, &mut t),
            EktStatus::Ok
        );
        // A NULL report is allowed.
        assert_eq!(ekt_engine_tick(eng, 0, ptr::null_mut()), EktStatus::Ok);
        assert_eq!(ekt_ticket_release(eng, t), EktStatus::Ok);
        assert_eq!(ekt_ticket_release(eng, t), EktStatus::InvalidTicket);
        let mut r = EktTickReport::default();
        assert_eq!(
            ekt_engine_tick(eng, EKT_DEFAULT_TICK_BUDGET_NS, &mut r),
            EktStatus::Ok
        );
        assert_eq!((r.dispatches, r.jobs_pending), (0, 0));
        let mut after = 0u64;
        assert_eq!(ekt_engine_buffer_creations(eng, &mut after), EktStatus::Ok);
        assert_eq!(before, after, "buffers created while ticking");
        ekt_plan_destroy(plan);
        ekt_engine_destroy(eng);
    }
}

#[test]
#[cfg(feature = "gpu")]
fn capped_plan_through_c_abi() {
    let _serial = gpu_serial();
    // SAFETY: all pointers below reference live locals of the right size.
    unsafe {
        let mut plan = ptr::null_mut();
        assert_eq!(
            ekt_plan_create(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                EKT_DEFAULT_DISPATCH_CAP_NS,
                &mut plan
            ),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_engine_cap_stats(ptr::null(), ptr::null_mut(), ptr::null_mut()),
            EktStatus::NullPointer
        );
        let mut eng = ptr::null_mut();
        let opts = EktEngineOptions {
            gpu_timing: 1,
            ..EktEngineOptions::default()
        };
        match ekt_engine_create(ptr::null(), &opts, &mut eng) {
            EktStatus::Ok => {}
            EktStatus::NoAdapter | EktStatus::Unsupported => {
                if std::env::var("EKT_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("EKT_REQUIRE_GPU=1 but no adapter: {}", last_error());
                }
                eprintln!("SKIP: no GPU adapter ({})", last_error());
                return;
            }
            s => panic!("engine create failed: {s:?} {}", last_error()),
        }
        let (m, k, n) = (96u32, 300u32, 72u32);
        let mut g = ptr::null_mut();
        assert_eq!(ekt_graph_create(&mut g), EktStatus::Ok);
        let (mut a, mut b, mut c, mut ab, mut y) = (0, 0, 0, 0, 0);
        assert_eq!(
            ekt_graph_input(g, [m, k].as_ptr(), 2, &mut a),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_input(g, [k, n].as_ptr(), 2, &mut b),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_input(g, [m, n].as_ptr(), 2, &mut c),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_op(g, EktOp::Matmul as u32, a, b, &mut ab),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_graph_op(g, EktOp::Add as u32, ab, c, &mut y),
            EktStatus::Ok
        );
        assert_eq!(ekt_graph_mark_output(g, y), EktStatus::Ok);
        for bad in [EKT_MAX_DISPATCH_CAP_NS + 1, u64::MAX] {
            assert_eq!(
                ekt_plan_create(eng, g, ptr::null(), bad, &mut plan),
                EktStatus::InvalidArgument
            );
            assert!(plan.is_null());
        }
        assert_eq!(
            ekt_plan_create(eng, g, ptr::null(), 1, &mut plan),
            EktStatus::CapacityExceeded
        );
        assert!(last_error().contains("dispatch cap"), "{}", last_error());
        // 300 us: the 96x300x72 matmul needs several dispatches. The cap is
        // checked against this adapter's measured cost model, so on a slow
        // software adapter (llvmpipe, WARP) 300 us can need more dispatches
        // than the ring holds; that refusal is correct, so retry larger caps.
        let mut cap_ns = 0u64;
        for cap in [300_000u64, 1_000_000, 3_000_000, 10_000_000] {
            match ekt_plan_create(eng, g, ptr::null(), cap, &mut plan) {
                EktStatus::Ok => {
                    cap_ns = cap;
                    break;
                }
                EktStatus::CapacityExceeded => {
                    assert!(
                        last_error().contains("max_dispatches"),
                        "cap {cap} ns: {}",
                        last_error()
                    );
                    assert!(plan.is_null());
                }
                s => panic!("cap {cap} ns: {s:?} {}", last_error()),
            }
        }
        assert_ne!(cap_ns, 0, "no capped plan up to 10 ms: {}", last_error());
        ekt_graph_destroy(g);
        let mut within = 7u32;
        assert_eq!(ekt_plan_within_cap(eng, plan, &mut within), EktStatus::Ok);
        assert_eq!(within, 1);

        let av: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) / 8.0).collect();
        let bv: Vec<f32> = (0..k * n).map(|i| ((i % 7) as f32 - 3.0) / 4.0).collect();
        let cv: Vec<f32> = (0..m * n).map(|i| (i % 5) as f32).collect();
        let ins = [view(&av), view(&bv), view(&cv)];
        let mut want = vec![0.0f32; (m * n) as usize];
        assert_eq!(
            ekt_plan_run(eng, plan, ins.as_ptr(), 3, &view_mut(&mut want), 1),
            EktStatus::Ok
        );
        // CPU reference (values are small integers / 32: exact in f32).
        for i in 0..m as usize {
            for j in 0..n as usize {
                let mut acc = 0.0f64;
                for t in 0..k as usize {
                    acc += f64::from(av[i * k as usize + t]) * f64::from(bv[t * n as usize + j]);
                }
                let r = acc + f64::from(cv[i * n as usize + j]);
                let got = f64::from(want[i * n as usize + j]);
                assert!((got - r).abs() <= 1e-4 * (1.0 + r.abs()), "{got} vs {r}");
            }
        }
        let mut t = EktTicket::default();
        assert_eq!(
            ekt_plan_submit_budgeted(eng, plan, ins.as_ptr(), 3, &mut t),
            EktStatus::Ok
        );
        let mut ready = 0;
        let mut slices = 0u32;
        let mut last = EktTickReport::default();
        while ready == 0 {
            let mut r = EktTickReport::default();
            assert_eq!(ekt_engine_tick(eng, 0, &mut r), EktStatus::Ok);
            if r.previous_slice_gpu_ns != EKT_NO_GPU_TIME {
                // One dispatch per slice: attribution is the measurement.
                assert_eq!(r.previous_slice_max_dispatch_ns, r.previous_slice_gpu_ns);
                slices += 1;
            } else {
                assert_eq!(r.previous_slice_max_dispatch_ns, EKT_NO_GPU_TIME);
            }
            last = r;
            assert_eq!(ekt_ticket_poll(eng, t, &mut ready), EktStatus::Ok);
        }
        let mut got = vec![f32::NAN; (m * n) as usize];
        assert_eq!(
            ekt_ticket_read(eng, plan, t, &view_mut(&mut got), 1),
            EktStatus::Ok
        );
        assert_eq!(got, want, "budgeted == sync for the same capped plan");
        let (mut overruns, mut worst) = (u64::MAX, 0u64);
        assert_eq!(
            ekt_engine_cap_stats(eng, &mut overruns, &mut worst),
            EktStatus::Ok
        );
        // A tick reports the slice before it, so the final slice's GPU time
        // is only read with the result, after the last tick: it may add one
        // overrun the last report does not include yet (WARP overruns about
        // half of these capped dispatches).
        assert!(
            overruns == last.cap_overruns || overruns == last.cap_overruns + 1,
            "overruns {overruns}, last tick reported {}",
            last.cap_overruns
        );
        assert_eq!(
            ekt_engine_cap_stats(eng, ptr::null_mut(), ptr::null_mut()),
            EktStatus::Ok
        );
        eprintln!(
            "ffi capped plan: {slices} timed slices, cap {} us, overruns {overruns}, worst dispatch {} ns",
            cap_ns / 1000,
            if worst == EKT_NO_GPU_TIME { "n/a".to_string() } else { worst.to_string() }
        );
        ekt_plan_destroy(plan);
        ekt_engine_destroy(eng);
    }
}

#[test]
fn brain_through_c_abi() {
    let _serial = gpu_serial();
    let w_len = (3 * 4 + 4) + (4 * 3 + 3);
    let mut weights: Vec<f32> = (0..w_len)
        .map(|i| (((i * 11 + 7) % 17) as f32 - 8.0) * 0.125)
        .collect();
    // Action 1 has +20.0 bias so raw score is ~1.0 before masking.
    weights[w_len - 3] = 0.0;
    weights[w_len - 2] = 20.0;
    weights[w_len - 1] = 0.25;

    let rust_brain = ekit_core::Brain::new(
        2,
        1,
        EKT_ABI_VERSION,
        vec!["hp".into(), "ammo".into(), "threat".into()],
        vec!["safe_hold".into(), "masked_ult".into(), "advance".into()],
        &[4],
        weights,
        1,
        0.55,
        0,
    )
    .unwrap();
    let bytes = rust_brain.to_bytes();

    // SAFETY: driving C ABI with valid local pointers and intentional bad args.
    unsafe {
        ekt_brain_destroy(ptr::null_mut());
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(ptr::null(), 10, &mut br),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_brain_load(bytes.as_ptr(), bytes.len(), ptr::null_mut()),
            EktStatus::NullPointer
        );
        // Corrupt/truncated bytes must fail cleanly with InvalidArgument.
        assert_eq!(
            ekt_brain_load(bytes.as_ptr(), bytes.len() - 3, &mut br),
            EktStatus::InvalidArgument
        );
        assert!(br.is_null());

        assert_eq!(
            ekt_brain_load(bytes.as_ptr(), bytes.len(), &mut br),
            EktStatus::Ok
        );
        assert!(!br.is_null());

        let (mut fc, mut ac, mut sc, mut safe_id) = (0u32, 0u32, 0u32, 99u32);
        let mut thresh = 0.0f32;
        assert_eq!(
            ekt_brain_info(br, &mut fc, &mut ac, &mut sc, &mut safe_id, &mut thresh),
            EktStatus::Ok
        );
        assert_eq!((fc, ac, sc, safe_id), (3, 3, 1, 0));
        assert!((thresh - 0.55).abs() < 1e-6);

        let ring = EktRingConfig {
            reserved_tail: Default::default(),
            frames_in_flight: 2,
            max_dispatches: 64,
            arena_bytes: 8 * 1024,
            upload_bytes: 4 * 1024,
            readback_bytes: 2 * 1024,
        };
        let mut max_b = 0u32;
        assert_eq!(ekt_brain_max_batch(br, &ring, &mut max_b), EktStatus::Ok);
        assert!(max_b >= 4);

        let mut eng = ptr::null_mut();
        match ekt_engine_create(&ring, ptr::null(), &mut eng) {
            EktStatus::Ok => {}
            EktStatus::NoAdapter | EktStatus::Unsupported => {
                if std::env::var("EKT_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("EKT_REQUIRE_GPU=1 but no adapter: {}", last_error());
                }
                ekt_brain_destroy(br);
                return;
            }
            s => panic!("engine create failed: {s:?} {}", last_error()),
        }
        let mut before_bufs = 0u64;
        assert_eq!(
            ekt_engine_buffer_creations(eng, &mut before_bufs),
            EktStatus::Ok
        );

        // `max_b + 1` must fail with `EKT_STATUS_CAPACITY_EXCEEDED` and not grow ring.
        let mut g_over = ptr::null_mut();
        assert_eq!(
            ekt_brain_build_graph(br, max_b + 1, &mut g_over),
            EktStatus::Ok
        );
        let mut plan_over = ptr::null_mut();
        assert_eq!(
            ekt_plan_create(eng, g_over, ptr::null(), 0, &mut plan_over),
            EktStatus::CapacityExceeded
        );
        assert!(plan_over.is_null());
        ekt_graph_destroy(g_over);

        // `max_b` succeeds and runs via budgeted `ekt_engine_tick`.
        let mut g = ptr::null_mut();
        assert_eq!(ekt_brain_build_graph(br, max_b, &mut g), EktStatus::Ok);
        let mut plan = ptr::null_mut();
        assert_eq!(
            ekt_plan_create(eng, g, ptr::null(), 0, &mut plan),
            EktStatus::Ok
        );
        ekt_graph_destroy(g);

        let features: Vec<f32> = (0..max_b * fc)
            .map(|i| (((i * 7 + 1) % 13) as f32 - 6.0) * 0.25)
            .collect();
        let mut mask = vec![1.0f32; (max_b * ac) as usize];
        for r in 0..max_b as usize {
            if r % 2 == 0 {
                mask[r * 3 + 1] = 0.0; // mask out action 1 (+20.0 bias)
            }
            if r == 2 {
                mask[r * 3] = 0.0; // also mask out safe action 0 on row 2
            }
        }

        let mut views = [EktTensorView {
            data: ptr::null(),
            len: 0,
        }; EKT_MAX_BINDINGS];
        let mut n_views = 0usize;
        assert_eq!(
            ekt_brain_bind_inputs(
                br,
                max_b,
                view(&features),
                view(&mask),
                views.as_mut_ptr(),
                views.len(),
                &mut n_views,
            ),
            EktStatus::Ok
        );
        assert_eq!(n_views, 6);

        let mut ticket = EktTicket::default();
        assert_eq!(
            ekt_plan_submit_budgeted(eng, plan, views.as_ptr(), n_views, &mut ticket),
            EktStatus::Ok
        );
        let mut ready = 0;
        while ready == 0 {
            assert_eq!(
                ekt_engine_tick(eng, EKT_DEFAULT_TICK_BUDGET_NS, ptr::null_mut()),
                EktStatus::Ok
            );
            assert_eq!(ekt_ticket_poll(eng, ticket, &mut ready), EktStatus::Ok);
        }
        let mut scores = vec![0.0f32; (max_b * ac) as usize];
        let outs = [view_mut(&mut scores)];
        assert_eq!(
            ekt_ticket_read(eng, plan, ticket, outs.as_ptr(), 1),
            EktStatus::Ok
        );
        let mut actions = vec![99u32; max_b as usize];
        assert_eq!(
            ekt_brain_select_actions(
                br,
                max_b,
                view(&mask),
                view_mut(&mut scores),
                actions.as_mut_ptr(),
                actions.len(),
            ),
            EktStatus::Ok
        );

        let mut cpu_scores = vec![0.0f32; (max_b * ac) as usize];
        let mut cpu_actions = vec![0u32; max_b as usize];
        rust_brain
            .eval_cpu(&features, &mask, &mut cpu_scores, &mut cpu_actions, max_b)
            .unwrap();
        for (got, want) in scores.iter().zip(&cpu_scores) {
            assert!((got - want).abs() <= 1e-5, "{got} vs {want}");
        }
        assert_eq!(actions, cpu_actions);
        assert_eq!(actions[2], 2, "masked actions 0 and 1 must never win");

        let mut after_bufs = 0u64;
        assert_eq!(
            ekt_engine_buffer_creations(eng, &mut after_bufs),
            EktStatus::Ok
        );
        assert_eq!(before_bufs, after_bufs);

        ekt_plan_destroy(plan);
        ekt_engine_destroy(eng);
        ekt_brain_destroy(br);
    }
}

#[test]
fn cpu_thinker_and_text_files_through_c_abi() {
    use std::ffi::CString;

    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().unwrap().parent().unwrap();
    let brain_path =
        CString::new(root.join("examples/sample_role.brain").to_str().unwrap()).unwrap();
    let adapter_path =
        CString::new(root.join("examples/sample_role.adapter").to_str().unwrap()).unwrap();

    // SAFETY: driving C ABI with valid local pointers and intentional bad args.
    unsafe {
        assert_eq!(
            ekt_brain_check_file(brain_path.as_ptr()),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load_file(brain_path.as_ptr(), &mut br),
            EktStatus::Ok
        );
        assert!(!br.is_null());

        // Verb and feature lookup by name:
        let mut vid = 99u32;
        let c_advance = CString::new("advance").unwrap();
        let c_flee = CString::new("flee").unwrap();
        let c_unknown = CString::new("teleport").unwrap();
        assert_eq!(
            ekt_brain_verb_id(br, c_advance.as_ptr(), &mut vid),
            EktStatus::Ok
        );
        assert_eq!(vid, 1);
        assert_eq!(
            ekt_brain_verb_id(br, c_flee.as_ptr(), &mut vid),
            EktStatus::Ok
        );
        assert_eq!(vid, 3);
        assert_eq!(
            ekt_brain_verb_id(br, c_unknown.as_ptr(), &mut vid),
            EktStatus::InvalidArgument
        );

        // Event lookup: the sample brain declares none; one that
        // does names them in `events = ...` order.
        let c_shot = CString::new("was_shot").unwrap();
        let mut eid = 99u32;
        assert_eq!(
            ekt_brain_event_id(br, c_shot.as_ptr(), &mut eid),
            EktStatus::InvalidArgument
        );
        let text = std::fs::read_to_string(root.join("examples/sample_role.brain"))
            .unwrap()
            .replacen(
                "target_features = distance, threat\n",
                "target_features = distance, threat\nevents = heard_noise, was_shot\n",
                1,
            )
            .replacen(
                "action flee\n",
                "action flee\n  remember was_shot 4.0 fade\n",
                1,
            );
        let mut eb: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(text.as_ptr(), text.len(), &mut eb),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!(
            ekt_brain_event_id(eb, c_shot.as_ptr(), &mut eid),
            EktStatus::Ok
        );
        assert_eq!(eid, 1);
        assert_eq!(
            ekt_brain_event_id(eb, c_shot.as_ptr(), ptr::null_mut()),
            EktStatus::NullPointer
        );
        ekt_brain_destroy(eb);

        let mut fid = 99u32;
        let c_ammo = CString::new("ammo_ratio").unwrap();
        assert_eq!(
            ekt_brain_feature_id(br, c_ammo.as_ptr(), &mut fid),
            EktStatus::Ok
        );
        assert_eq!(fid, 1);

        let mut name_buf = [0 as std::ffi::c_char; 64];
        let mut name_len = 0usize;
        assert_eq!(
            ekt_brain_feature_name(br, 1, name_buf.as_mut_ptr(), name_buf.len(), &mut name_len),
            EktStatus::Ok
        );
        assert_eq!(
            CStr::from_ptr(name_buf.as_ptr()).to_str().unwrap(),
            "ammo_ratio"
        );
        assert_eq!(name_len, "ammo_ratio".len());

        // Observation adapter load & check by path:
        assert_eq!(
            ekt_adapter_check_file(adapter_path.as_ptr(), br),
            EktStatus::Ok
        );
        let mut ad: *mut EktAdapter = ptr::null_mut();
        assert_eq!(
            ekt_adapter_load_file(adapter_path.as_ptr(), br, &mut ad),
            EktStatus::Ok
        );
        assert!(!ad.is_null());

        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 8, 8, 1, &mut th), EktStatus::Ok);
        assert!(!th.is_null());

        // Fields: health, rounds, cover_m, danger, objective.
        let raw_obs = [
            20.0f32,
            20.0,
            2.0,
            3.0,
            0.0, // Row 0: flee scores highest but is masked -> flank
            80.0,
            5.0,
            f32::NAN,
            0.1,
            0.0, // Row 1: interrupt -> flee forced
            f32::INFINITY,
            1.0,
            1.0,
            1.0,
            0.0, // Row 2: corrupt -> keeps prior decision
        ];
        let base_cand = EktNpcCandidates {
            npc_id: 501,
            interrupt: 0,
            trace_sample: 1,
            goal_id: 9,
            plan_step: 2,
            goal_age_pulses: 40,
            style_id: 0,
            last_verb_id: EKT_NO_ID,
            target_ids: {
                let mut a = [0; EKT_MAX_TARGETS];
                a[..3].copy_from_slice(&[11, 22, 33]);
                a
            },
            target_scores: {
                let mut a = [0.0; EKT_MAX_TARGETS];
                a[..3].copy_from_slice(&[0.1, 0.95, 0.4]);
                a
            },
            target_mask: 0b111,
            waypoint_ids: [700, 701, 702, 0, 0, 0, 0, 0],
            waypoint_costs: [8.0, 1.5, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            waypoint_mask: 0b111,
            // Row 0: flee (3) is not in the list.
            legal_count: 3,
            legal_verbs: {
                let mut v = [EKT_NO_ID; EKT_MAX_LEGAL_VERBS];
                v[..3].copy_from_slice(&[0, 1, 2]);
                v
            },
            target_features: [0.0; EKT_TARGET_FEATURE_SLOTS],
            verb_age_pulses: 0,
            prev_verb_id: EKT_NO_ID,
            variety_seed: 0,
            mode_id: 0,
            mode_age_pulses: 0,
            reserved2: [0; 1],
        };
        let mut c1 = base_cand;
        c1.legal_count = 4;
        c1.legal_verbs[3] = 3;
        c1.npc_id = 502;
        c1.interrupt = 1;
        let mut c2 = c1;
        c2.interrupt = 0;
        c2.npc_id = 503;
        let cands = [base_cand, c1, c2];

        let prior = EktDecision {
            verb_id: 91,
            action_id: 91,
            target_id: 92,
            waypoint_id: 93,
            score: 0.75,
        };
        let live_start = [prior; 3];
        let mut live = live_start;
        let mut decs = live; // fresh buffer seeded with the last decisions
        let mut traces = [EktTraceEntry::default(); 4];
        let mut rep = EktThinkReport::default();

        assert_eq!(
            ekt_thinker_think_cpu(
                th,
                br,
                1234,
                ad,
                view(&raw_obs),
                5,
                cands.as_ptr(),
                3,
                decs.as_mut_ptr(),
                traces.as_mut_ptr(),
                traces.len(),
                &mut rep,
            ),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!(rep.rows_processed, 2);
        assert_eq!(rep.rows_failed, 1);
        assert_eq!(rep.rows_no_legal, 0);
        assert_eq!(rep.trace_count, 2);
        assert_eq!(rep.used_gpu, 0);
        assert_eq!(rep.state_version, 1234);

        // verb_id indexes each row's legal list; action_id is the brain's id.
        assert_eq!(
            (
                decs[0].verb_id,
                decs[0].action_id,
                decs[0].target_id,
                decs[0].waypoint_id
            ),
            (2, 2, 22, 701)
        );
        assert_eq!(
            (decs[1].verb_id, decs[1].target_id, decs[1].waypoint_id),
            (3, 22, 701)
        );
        // Kept row: action 91 is not in this pulse's list, so verb_id is NO_ID.
        assert_eq!(
            decs[2],
            EktDecision {
                verb_id: EKT_NO_ID,
                ..prior
            }
        );

        assert_eq!(traces[0].npc_id, 501);
        assert_eq!(traces[0].goal_id, 9);
        assert_eq!(traces[0].top_feature_id, 1); // ammo_ratio
        assert_eq!(traces[0].reason, EktTraceReason::Masked as u32);
        assert_eq!(traces[1].npc_id, 502);
        assert_eq!(traces[1].reason, EktTraceReason::Interrupt as u32);

        // The world moved on (state 1235): the result is not applied.
        assert_eq!(
            ekt_decisions_apply(&rep, 1235, decs.as_ptr(), live.as_mut_ptr(), 3),
            EktStatus::StaleState
        );
        assert_eq!(live, live_start);
        assert_eq!(
            ekt_decisions_apply(&rep, 1234, decs.as_ptr(), live.as_mut_ptr(), 3),
            EktStatus::Ok
        );
        assert_eq!(live, decs);

        // A thinker created for one brain refuses a brain of another shape instead of panicking.
        let wider = CString::new(
            "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.3\n\
             safe_action = a\nfeatures = x\n\naction a\n  feature x 1.0\n",
        )
        .unwrap();
        let mut br2: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(wider.as_ptr().cast(), wider.as_bytes().len(), &mut br2),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        let one = [0.0f32; 1];
        assert_eq!(
            ekt_thinker_think_cpu(
                th,
                br2,
                0,
                ptr::null(),
                view(&one),
                1,
                cands.as_ptr(),
                1,
                decs.as_mut_ptr(),
                ptr::null_mut(),
                0,
                ptr::null_mut(),
            ),
            EktStatus::ShapeMismatch
        );
        ekt_brain_destroy(br2);

        // A bad edit gives a plain, line-numbered message through the C API.
        let dir = std::env::temp_dir().join(format!("ekt_ffi_bad_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bad = dir.join("bad.brain");
        let text = std::fs::read_to_string(root.join("examples/sample_role.brain")).unwrap();
        std::fs::write(
            &bad,
            text.replace("feature ammo_ratio 2.0", "feature mana 2.0"),
        )
        .unwrap();
        let bad_c = CString::new(bad.to_str().unwrap()).unwrap();
        assert_eq!(
            ekt_brain_check_file(bad_c.as_ptr()),
            EktStatus::InvalidArgument
        );
        let msg = last_error();
        assert!(
            msg.contains("brain line") && msg.contains("unknown feature 'mana'"),
            "{msg}"
        );
        std::fs::remove_dir_all(&dir).unwrap();

        ekt_thinker_destroy(th);
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(br);
    }
}

/// Build-order step 4 through C: stage, flip at the boundary, think with the
/// live handles; a refused stage keeps the live pair and its handles.
#[test]
fn hot_swap_through_c_abi() {
    use std::ffi::CString;

    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().unwrap().parent().unwrap();
    let brain_text = std::fs::read_to_string(root.join("examples/sample_role.brain")).unwrap();
    let adapter_text = std::fs::read_to_string(root.join("examples/sample_role.adapter")).unwrap();
    let brain_path =
        CString::new(root.join("examples/sample_role.brain").to_str().unwrap()).unwrap();
    let adapter_path =
        CString::new(root.join("examples/sample_role.adapter").to_str().unwrap()).unwrap();
    let calm = [100.0f32, 10.0, 5.0, 0.0, 0.0];
    let mut c = EktNpcCandidates {
        npc_id: 9,
        interrupt: 0,
        trace_sample: 0,
        goal_id: 0,
        plan_step: 0,
        goal_age_pulses: 0,
        style_id: 0,
        last_verb_id: EKT_NO_ID,
        target_ids: {
            let mut a = [0; EKT_MAX_TARGETS];
            a[..1].copy_from_slice(&[8]);
            a
        },
        target_scores: [0.0; EKT_MAX_TARGETS],
        target_mask: 1,
        waypoint_ids: [51, 0, 0, 0, 0, 0, 0, 0],
        waypoint_costs: [0.0; EKT_MAX_WAYPOINTS],
        waypoint_mask: 1,
        legal_count: 4,
        legal_verbs: [EKT_NO_ID; EKT_MAX_LEGAL_VERBS],
        target_features: [0.0; EKT_TARGET_FEATURE_SLOTS],
        verb_age_pulses: 0,
        prev_verb_id: EKT_NO_ID,
        variety_seed: 0,
        mode_id: 0,
        mode_age_pulses: 0,
        reserved2: [0; 1],
    };
    c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);

    // SAFETY: driving the C ABI with valid local pointers and intentional bad args.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load_file(brain_path.as_ptr(), &mut br),
            EktStatus::Ok
        );
        let mut ad: *mut EktAdapter = ptr::null_mut();
        assert_eq!(
            ekt_adapter_load_file(adapter_path.as_ptr(), br, &mut ad),
            EktStatus::Ok
        );
        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 1, 0, 1, &mut th), EktStatus::Ok);

        // Bad arguments.
        let mut slots: *mut EktSlots = ptr::null_mut();
        assert_eq!(
            ekt_slots_create(br, ad, view(&calm), 5, &c, 0, &mut slots),
            EktStatus::InvalidArgument
        );
        assert!(slots.is_null());
        assert_eq!(
            ekt_slots_create(ptr::null(), ad, view(&calm), 5, &c, 1, &mut slots),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_slots_create(br, ad, view(&calm[..4]), 5, &c, 1, &mut slots),
            EktStatus::ShapeMismatch
        );
        assert_eq!(
            ekt_slots_flip(ptr::null_mut(), ptr::null_mut()),
            EktStatus::NullPointer
        );

        assert_eq!(
            ekt_slots_create(br, ad, view(&calm), 5, &c, 1, &mut slots),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        // The caller still owns its handles; the slots hold copies.
        ekt_brain_destroy(br);
        ekt_adapter_destroy(ad);

        let (mut lb, mut la): (*const EktBrain, *const EktAdapter) = (ptr::null(), ptr::null());
        let mut generation = 7u64;
        assert_eq!(
            ekt_slots_live(slots, &mut lb, &mut la, &mut generation),
            EktStatus::Ok
        );
        assert_eq!(generation, 0);
        let mut d = EktDecision::default();
        let mut rep = EktThinkReport::default();
        let advance = 1u32;
        let flank = 2u32;
        let think = |lb, la, d: &mut EktDecision, rep: &mut EktThinkReport| {
            ekt_thinker_think_cpu(
                th,
                lb,
                0,
                la,
                view(&calm),
                5,
                &c,
                1,
                d,
                ptr::null_mut(),
                0,
                rep,
            )
        };
        assert_eq!(think(lb, la, &mut d, &mut rep), EktStatus::Ok);
        assert_eq!(d.action_id, advance);

        // Incompatible (renamed action): refused, nothing staged, handles unchanged.
        let renamed = brain_text.replace("flank", "outflank");
        let mut sr = EktStageReport::default();
        assert_eq!(
            ekt_slots_stage_text(
                slots,
                renamed.as_ptr().cast(),
                renamed.len(),
                adapter_text.as_ptr().cast(),
                adapter_text.len(),
                &mut sr
            ),
            EktStatus::ShapeMismatch
        );
        assert!(last_error().contains("actions differ"), "{}", last_error());
        assert_eq!(sr, EktStageReport::default());
        let mut flipped = 9u32;
        assert_eq!(ekt_slots_flip(slots, &mut flipped), EktStatus::Ok);
        assert_eq!(flipped, 0);

        // One weight changed: staged, live only after the flip.
        let heavier = brain_text.replacen(
            "  feature ammo_ratio 1.0\n",
            "  feature ammo_ratio 9.0\n",
            1,
        );
        assert_ne!(heavier, brain_text);
        assert_eq!(
            ekt_slots_stage_text(
                slots,
                heavier.as_ptr().cast(),
                heavier.len(),
                adapter_text.as_ptr().cast(),
                adapter_text.len(),
                &mut sr
            ),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!((sr.replay_rows, sr.changed_rows), (1, 1));
        // A stage invalidates earlier handles: fetch them again.
        assert_eq!(
            ekt_slots_live(slots, &mut lb, &mut la, &mut generation),
            EktStatus::Ok
        );
        assert_eq!(think(lb, la, &mut d, &mut rep), EktStatus::Ok);
        assert_eq!(d.action_id, advance, "not live before the flip");
        assert_eq!(ekt_slots_flip(slots, &mut flipped), EktStatus::Ok);
        assert_eq!(flipped, 1);
        let (mut lb2, mut la2): (*const EktBrain, *const EktAdapter) = (ptr::null(), ptr::null());
        assert_eq!(
            ekt_slots_live(slots, &mut lb2, &mut la2, &mut generation),
            EktStatus::Ok
        );
        assert_eq!(generation, 1);
        assert_ne!(lb2, lb);
        assert_eq!(think(lb2, la2, &mut d, &mut rep), EktStatus::Ok);
        assert_eq!(d.action_id, flank);

        // An argument error drops a pair staged earlier: nothing to flip.
        assert_eq!(
            ekt_slots_stage_text(
                slots,
                heavier.as_ptr().cast(),
                heavier.len(),
                adapter_text.as_ptr().cast(),
                adapter_text.len(),
                ptr::null_mut()
            ),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_slots_stage_text(
                slots,
                ptr::null(),
                0,
                adapter_text.as_ptr().cast(),
                adapter_text.len(),
                ptr::null_mut()
            ),
            EktStatus::NullPointer
        );
        assert_eq!(ekt_slots_flip(slots, &mut flipped), EktStatus::Ok);
        assert_eq!(flipped, 0);
        let bad_utf8 = [0xffu8, 0xfe];
        assert_eq!(
            ekt_slots_stage_files(
                slots,
                brain_path.as_ptr(),
                adapter_path.as_ptr(),
                ptr::null_mut()
            ),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_slots_stage_text(
                slots,
                bad_utf8.as_ptr().cast(),
                2,
                adapter_text.as_ptr().cast(),
                adapter_text.len(),
                ptr::null_mut()
            ),
            EktStatus::InvalidArgument
        );
        assert_eq!(ekt_slots_flip(slots, &mut flipped), EktStatus::Ok);
        assert_eq!(flipped, 0);
        assert_eq!(
            ekt_slots_live(slots, &mut lb2, &mut la2, &mut generation),
            EktStatus::Ok
        );
        assert_eq!(generation, 1);

        // Files work too; a missing file is refused.
        let missing = CString::new("missing.adapter").unwrap();
        assert_ne!(
            ekt_slots_stage_files(slots, brain_path.as_ptr(), missing.as_ptr(), &mut sr),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_slots_stage_files(
                slots,
                brain_path.as_ptr(),
                adapter_path.as_ptr(),
                ptr::null_mut()
            ),
            EktStatus::Ok
        );
        assert_eq!(ekt_slots_flip(slots, &mut flipped), EktStatus::Ok);
        assert_eq!(flipped, 1);

        // The live handles are borrowed from the slots. A debug build
        // refuses to destroy them (a release build would free memory it
        // does not own) and the slots stay usable.
        #[cfg(debug_assertions)]
        {
            let (mut lb3, mut la3) = (ptr::null(), ptr::null());
            assert_eq!(
                ekt_slots_live(slots, &mut lb3, &mut la3, ptr::null_mut()),
                EktStatus::Ok
            );
            ekt_brain_destroy(lb3.cast_mut());
            assert!(last_error().contains("borrowed"), "{}", last_error());
            ekt_adapter_destroy(la3.cast_mut());
            assert!(last_error().contains("borrowed"), "{}", last_error());
            let mut n = 0u32;
            assert_eq!(
                ekt_brain_name_count(lb3, EKT_NAME_VERB, &mut n),
                EktStatus::Ok
            );
            assert!(n > 0);
        }

        ekt_slots_destroy(slots);
        ekt_slots_destroy(ptr::null_mut());
        ekt_thinker_destroy(th);
    }
}

/// Step 5: `ekt_engine_warmup` runs every pipeline before play, creates no
/// GPU buffers, and can run again.
#[test]
#[cfg(feature = "gpu")]
fn warmup_through_c_abi() {
    let _serial = gpu_serial();
    // SAFETY: all pointers below reference live locals of the right size.
    unsafe {
        assert_eq!(
            ekt_engine_warmup(ptr::null_mut(), ptr::null_mut()),
            EktStatus::NullPointer
        );
        let mut eng = ptr::null_mut();
        match ekt_engine_create(ptr::null(), ptr::null(), &mut eng) {
            EktStatus::Ok => {}
            EktStatus::NoAdapter | EktStatus::Unsupported => {
                if std::env::var("EKT_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("EKT_REQUIRE_GPU=1 but no adapter: {}", last_error());
                }
                eprintln!("SKIP: no GPU adapter ({})", last_error());
                return;
            }
            s => panic!("engine create failed: {s:?} {}", last_error()),
        }
        let mut before = 0u64;
        assert_eq!(ekt_engine_buffer_creations(eng, &mut before), EktStatus::Ok);
        let mut r = EktWarmupReport::default();
        assert_eq!(
            ekt_engine_warmup(eng, &mut r),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!(r.graphs, 7);
        assert_eq!(r.dispatches, 18);
        assert!(r.first_run_ns[..7].iter().all(|&t| t > 0), "{r:?}");
        assert_eq!(r.first_run_ns[7], 0);
        // NULL report is fine; nothing is created either time.
        assert_eq!(ekt_engine_warmup(eng, ptr::null_mut()), EktStatus::Ok);
        let mut after = 0u64;
        assert_eq!(ekt_engine_buffer_creations(eng, &mut after), EktStatus::Ok);
        assert_eq!(before, after);
        ekt_engine_destroy(eng);
    }
}

#[test]
#[cfg(feature = "gpu")]
fn budgeted_crowd_through_the_c_abi() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let brain_path =
        std::ffi::CString::new(root.join("examples/sample_role.brain").to_str().unwrap()).unwrap();
    let adapter_path =
        std::ffi::CString::new(root.join("examples/sample_role.adapter").to_str().unwrap())
            .unwrap();
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load_file(brain_path.as_ptr(), &mut br),
            EktStatus::Ok
        );
        let mut ad: *mut EktAdapter = ptr::null_mut();
        assert_eq!(
            ekt_adapter_load_file(adapter_path.as_ptr(), br, &mut ad),
            EktStatus::Ok
        );
        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 8, 8, 1, &mut th), EktStatus::Ok);
        let mut crowd: *mut EktCrowd = ptr::null_mut();
        assert_eq!(ekt_crowd_create(0, &mut crowd), EktStatus::ShapeMismatch);
        assert!(crowd.is_null());
        assert_eq!(ekt_crowd_create(8, &mut crowd), EktStatus::Ok);
        // A new crowd is fixed-rows (min(256, population) = 8 here): it
        // needs no budget and time chooses nothing.

        let raw = [10.0f32; 8 * 5];
        // SAFETY: `EktNpcCandidates` is plain `#[repr(C)]` integers and floats.
        let mut cands: [EktNpcCandidates; 8] = std::mem::zeroed();
        for (i, c) in cands.iter_mut().enumerate() {
            c.npc_id = i as u32;
            c.trace_sample = 1;
            c.last_verb_id = EKT_NO_ID;
            c.legal_count = 4;
            c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
        }
        let mut decs = [EktDecision::default(); 8];
        let mut traces = [EktTraceEntry::default(); 2];
        let mut rep = EktBudgetReport::default();
        assert_eq!(
            ekt_thinker_think_budget(
                th,
                br,
                crowd,
                0,
                7,
                ad,
                view(&raw),
                5,
                cands.as_ptr(),
                decs.as_mut_ptr(),
                traces.as_mut_ptr(),
                traces.len(),
                &mut rep,
            ),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!(rep.rows_decided, 8);
        assert_eq!(rep.state_version, 7);
        assert_eq!(rep.wall_clock, 0, "fixed rows: time chose nothing");
        // Review finding: the count is what was written to `out_traces`, as
        // in `ekt_thinker_think_cpu` (8 sampled rows, room for 2).
        assert_eq!(rep.trace_count, 2);
        assert_eq!((traces[0].npc_id, traces[1].npc_id), (0, 1));

        let mut live = [EktDecision::default(); 8];
        assert_eq!(
            ekt_budget_apply(&rep, 8, decs.as_ptr(), live.as_mut_ptr(), 8),
            EktStatus::StaleState
        );
        assert_eq!(
            ekt_budget_apply(&rep, 7, decs.as_ptr(), live.as_mut_ptr(), 8),
            EktStatus::Ok
        );
        assert_eq!(live, decs);
        // A zeroed report (a failed call) is refused.
        let zero = EktBudgetReport::default();
        assert_eq!(
            ekt_budget_apply(&zero, 0, decs.as_ptr(), live.as_mut_ptr(), 8),
            EktStatus::ShapeMismatch
        );
        // A budgeted cursor with no budget is refused, and the report is zeroed.
        assert_eq!(ekt_crowd_set_fixed_rows(crowd, 0), EktStatus::Ok);
        rep.rows_decided = 99;
        assert_eq!(
            ekt_thinker_think_budget(
                th,
                br,
                crowd,
                0,
                7,
                ad,
                view(&raw),
                5,
                cands.as_ptr(),
                decs.as_mut_ptr(),
                ptr::null_mut(),
                0,
                &mut rep,
            ),
            EktStatus::ShapeMismatch
        );
        assert_eq!(rep, EktBudgetReport::default());
        // With a budget, the opted-in wall-clock frame says time chose it.
        assert_eq!(
            ekt_thinker_think_budget(
                th,
                br,
                crowd,
                1_000_000_000,
                7,
                ad,
                view(&raw),
                5,
                cands.as_ptr(),
                decs.as_mut_ptr(),
                ptr::null_mut(),
                0,
                &mut rep,
            ),
            EktStatus::Ok
        );
        assert_eq!(rep.wall_clock, 1);
        assert_eq!(ekt_crowd_seek(crowd, 0), EktStatus::Ok);
        let (mut next, mut cap, mut ns, mut over) = (0u32, 0u32, 0f64, 0u64);
        assert_eq!(
            ekt_crowd_state(crowd, &mut next, &mut cap, &mut ns, &mut over),
            EktStatus::Ok
        );
        assert_eq!(next, 0, "8 fixed rows over 8 NPCs wrap to the start");
        ekt_crowd_destroy(crowd);
        ekt_crowd_destroy(ptr::null_mut());

        // Priority mode: the two important rows every frame, the
        // rest by age; the contiguous apply refuses, the rows apply works.
        let mut pc: *mut EktCrowd = ptr::null_mut();
        assert_eq!(
            ekt_crowd_create_prioritized(8, 0, 5, &mut pc),
            EktStatus::ShapeMismatch
        );
        assert_eq!(
            ekt_crowd_create_prioritized(8, 3, 5, &mut pc),
            EktStatus::Ok
        );
        assert_eq!(ekt_crowd_set_fixed_rows(pc, 3), EktStatus::Ok);
        let prios = [0.0f32, 50.0, 0.0, 0.0, 0.0, 0.0, 50.0, 0.0];
        assert_eq!(ekt_crowd_set_priorities(pc, view(&prios)), EktStatus::Ok);
        assert_eq!(
            ekt_crowd_set_priorities(pc, view(&prios[..4])),
            EktStatus::ShapeMismatch
        );
        assert_eq!(
            ekt_crowd_set_priority(pc, 8, 1.0),
            EktStatus::InvalidArgument
        );
        assert_eq!(
            ekt_crowd_set_priority(pc, 2, f32::NAN),
            EktStatus::ShapeMismatch
        );
        assert_eq!(
            ekt_crowd_set_starvation_boost(pc, -1.0),
            EktStatus::ShapeMismatch
        );
        assert_eq!(ekt_crowd_set_starvation_boost(pc, 2.0), EktStatus::Ok);
        let mut fresh = [EktDecision::default(); 8];
        let mut live = [EktDecision::default(); 8];
        let mut seen = [0u32; 8];
        for frame in 1..=6u64 {
            assert_eq!(
                ekt_thinker_think_budget(
                    th,
                    br,
                    pc,
                    0,
                    frame,
                    ad,
                    view(&raw),
                    5,
                    cands.as_ptr(),
                    fresh.as_mut_ptr(),
                    ptr::null_mut(),
                    0,
                    &mut rep,
                ),
                EktStatus::Ok,
                "{}",
                last_error()
            );
            assert_eq!((rep.rows_decided, rep.first_row), (3, u32::MAX));
            let (mut rows, mut count) = (ptr::null::<u32>(), 0u32);
            assert_eq!(
                ekt_crowd_decided_rows(pc, &mut rows, &mut count),
                EktStatus::Ok
            );
            assert_eq!(count, 3);
            let rows = std::slice::from_raw_parts(rows, 3);
            assert_eq!(
                &rows[..2],
                &[1, 6],
                "the two important rows lead every frame"
            );
            for &r in rows {
                seen[r as usize] += 1;
            }
            let (mut p, mut age) = (0f32, 0u32);
            assert_eq!(
                ekt_crowd_priority_state(pc, 1, &mut p, &mut age),
                EktStatus::Ok
            );
            assert_eq!((p, age), (50.0, 0));
            assert_eq!(
                ekt_budget_apply(&rep, frame, fresh.as_ptr(), live.as_mut_ptr(), 8),
                EktStatus::ShapeMismatch
            );
            assert_eq!(
                ekt_budget_apply_rows(
                    &rep,
                    frame + 1,
                    rows.as_ptr(),
                    3,
                    fresh.as_ptr(),
                    live.as_mut_ptr(),
                    8
                ),
                EktStatus::StaleState
            );
            assert_eq!(
                ekt_budget_apply_rows(
                    &rep,
                    frame,
                    rows.as_ptr(),
                    2,
                    fresh.as_ptr(),
                    live.as_mut_ptr(),
                    8
                ),
                EktStatus::ShapeMismatch
            );
            assert_eq!(
                ekt_budget_apply_rows(
                    &rep,
                    frame,
                    rows.as_ptr(),
                    3,
                    fresh.as_ptr(),
                    live.as_mut_ptr(),
                    8
                ),
                EktStatus::Ok
            );
        }
        assert!(seen.iter().all(|&n| n >= 1), "nobody starves: {seen:?}");
        assert_eq!(live, decs, "the same brain, the same decisions");
        ekt_crowd_destroy(pc);

        // Budget shares: the split is data; slices follow the weights
        // and leftovers flow to later brains.
        let mut sh: *mut EktShares = ptr::null_mut();
        let text = "combat 3\nambient 1\n";
        assert_eq!(
            ekt_shares_load_text(text.as_ptr().cast(), text.len(), &mut sh),
            EktStatus::Ok
        );
        let (mut combat, mut ambient) = (9u32, 9u32);
        assert_eq!(
            ekt_shares_id(sh, c"combat".as_ptr(), &mut combat),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_shares_id(sh, c"ambient".as_ptr(), &mut ambient),
            EktStatus::Ok
        );
        assert_eq!((combat, ambient), (0, 1));
        assert_eq!(
            ekt_shares_id(sh, c"nobody".as_ptr(), &mut combat),
            EktStatus::InvalidArgument
        );
        let mut ns = 0u64;
        assert_eq!(
            ekt_shares_slice(sh, 0, &mut ns),
            EktStatus::ShapeMismatch,
            "begin first"
        );
        assert_eq!(ekt_shares_begin(sh, 0), EktStatus::ShapeMismatch);
        assert_eq!(ekt_shares_begin(sh, 1_000_000), EktStatus::Ok);
        assert_eq!(
            ekt_shares_slice(sh, 1, &mut ns),
            EktStatus::InvalidArgument,
            "in order"
        );
        assert_eq!(ekt_shares_slice(sh, 0, &mut ns), EktStatus::Ok);
        assert_eq!(ns, 750_000);
        let mut over = 7u32;
        assert_eq!(ekt_shares_spent(sh, 0, 250_000, &mut over), EktStatus::Ok);
        assert_eq!(over, 0);
        assert_eq!(ekt_shares_slice(sh, 1, &mut ns), EktStatus::Ok);
        assert_eq!(ns, 750_000, "ambient gets all that combat left");
        assert_eq!(ekt_shares_spent(sh, 1, 900_000, &mut over), EktStatus::Ok);
        assert_eq!(over, 1);
        let mut sr = EktSharesReport::default();
        assert_eq!(ekt_shares_report(sh, &mut sr), EktStatus::Ok);
        assert_eq!(
            (
                sr.budget_ns,
                sr.spent_ns,
                sr.remaining_ns,
                sr.brains_done,
                sr.overrun,
                sr.frames,
                sr.overruns
            ),
            (1_000_000, 1_150_000, 0, 2, 1, 1, 1)
        );
        ekt_shares_destroy(sh);
        ekt_shares_destroy(ptr::null_mut());
        let bad = [1.0f32, -1.0];
        assert_eq!(
            ekt_shares_create(bad.as_ptr(), 2, &mut sh),
            EktStatus::ShapeMismatch
        );
        assert!(sh.is_null());
        let text = "combat three";
        assert_eq!(
            ekt_shares_load_text(text.as_ptr().cast(), text.len(), &mut sh),
            EktStatus::InvalidArgument
        );
        assert!(last_error().contains("line 1"), "{}", last_error());
        ekt_thinker_destroy(th);
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(br);
    }
}

/// Step 6: the GPU cutoff is measured at load and set on the thinker; a
/// fresh thinker never sends work to the GPU.
#[test]
#[cfg(feature = "gpu")]
fn measured_cutoff_through_c_abi() {
    let _serial = gpu_serial();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let brain_path =
        std::ffi::CString::new(root.join("examples/sample_role.brain").to_str().unwrap()).unwrap();
    // SAFETY: all pointers below reference live locals of the right size.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load_file(brain_path.as_ptr(), &mut br),
            EktStatus::Ok
        );
        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 1024, 0, 1, &mut th), EktStatus::Ok);
        assert_eq!(cutoff_of(th), u32::MAX);
        let mut v = 0u32;
        assert_eq!(
            ekt_thinker_gpu_cutoff_rows(ptr::null(), &mut v),
            EktStatus::NullPointer
        );
        assert_eq!(ekt_thinker_set_gpu_cutoff_rows(th, 300), EktStatus::Ok);
        assert_eq!(cutoff_of(th), 300);
        assert_eq!(
            ekt_thinker_set_gpu_cutoff_rows(ptr::null_mut(), 1),
            EktStatus::NullPointer
        );
        let mut r = EktCutoffReport::default();
        assert_eq!(
            ekt_engine_measure_cutoff(ptr::null_mut(), br, th, 1024, 3, &mut r),
            EktStatus::NullPointer
        );
        let mut eng = ptr::null_mut();
        match ekt_engine_create(ptr::null(), ptr::null(), &mut eng) {
            EktStatus::Ok => {}
            EktStatus::NoAdapter | EktStatus::Unsupported => {
                if std::env::var("EKT_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("EKT_REQUIRE_GPU=1 but no adapter: {}", last_error());
                }
                eprintln!("SKIP: no GPU adapter ({})", last_error());
                ekt_thinker_destroy(th);
                ekt_brain_destroy(br);
                return;
            }
            s => panic!("engine create failed: {s:?} {}", last_error()),
        }
        assert_eq!(
            ekt_engine_measure_cutoff(eng, ptr::null(), th, 1024, 3, &mut r),
            EktStatus::NullPointer
        );
        assert_eq!(cutoff_of(th), 300, "a failed call changes nothing");
        assert_eq!(
            ekt_engine_measure_cutoff(eng, br, th, 1024, 3, &mut r),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        // 64 .. 1024: 5 sizes, each timed on both paths.
        assert_eq!(r.sizes_measured, 5, "{r:?}");
        assert_eq!(r.runs, 3);
        assert_eq!(&r.rows[..5], &[64, 128, 256, 512, 1024]);
        assert!(r.cpu_ns[..5].iter().all(|&t| t > 0), "{r:?}");
        assert!(r.gpu_ns[..5].iter().all(|&t| t > 0), "{r:?}");
        assert_eq!(r.rows[5], 0);
        assert_eq!(cutoff_of(th), r.cutoff_rows);
        assert!(r.cutoff_rows == u32::MAX || r.rows[..5].contains(&r.cutoff_rows));
        // NULL report is fine.
        assert_eq!(
            ekt_engine_measure_cutoff(eng, br, th, 64, 1, ptr::null_mut()),
            EktStatus::Ok
        );

        // The GPU profile returns the same three ids: the layers on
        // the GPU, the decision on the CPU, row for row the CPU thinker's.
        let mut gt: *mut EktGpuThinker = ptr::null_mut();
        assert_eq!(
            ekt_gpu_thinker_create(eng, br, 0, &mut gt),
            EktStatus::ShapeMismatch
        );
        assert!(gt.is_null());
        assert_eq!(
            ekt_gpu_thinker_create(eng, br, 256, &mut gt),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        let (mut grows, mut passes) = (0u32, 9u32);
        assert_eq!(
            ekt_gpu_thinker_state(gt, &mut grows, &mut passes),
            EktStatus::Ok
        );
        assert_eq!((grows, passes), (256, 0));
        const N: usize = 200;
        let feats: Vec<f32> = (0..N * 5).map(|i| ((i * 37) % 101) as f32 * 0.01).collect();
        // SAFETY: plain `#[repr(C)]` integers and floats.
        let mut cands: [EktNpcCandidates; N] = std::mem::zeroed();
        for (i, c) in cands.iter_mut().enumerate() {
            c.npc_id = i as u32;
            c.interrupt = u32::from(i % 13 == 2);
            c.last_verb_id = (i % 4) as u32;
            c.target_mask = 0b11;
            c.target_ids[1] = 44;
            c.target_scores[1] = 0.6;
            c.waypoint_mask = 1;
            c.legal_count = 4;
            c.legal_verbs[..4].copy_from_slice(&[3, 2, 1, 0]);
            c.target_features[4] = (i % 5) as f32;
        }
        let mut cpu = [EktDecision::default(); N];
        let mut gpu = [EktDecision::default(); N];
        let mut rc = EktThinkReport::default();
        let mut rg = EktThinkReport::default();
        assert_eq!(
            ekt_thinker_think_cpu(
                th,
                br,
                3,
                ptr::null(),
                view(&feats),
                5,
                cands.as_ptr(),
                N as u32,
                cpu.as_mut_ptr(),
                ptr::null_mut(),
                0,
                &mut rc
            ),
            EktStatus::Ok
        );
        // The CPU's margin between its two best verbs per row: a GPU id may
        // differ only where that margin is within float noise (a real GPU's
        // sums are not bit-identical to the CPU's).
        let mut margin = [f32::INFINITY; N];
        for (r, m) in margin.iter_mut().enumerate() {
            let mut sc = [0f32; 4];
            let mut n = 0usize;
            assert_eq!(
                ekt_thinker_row_scores(th, r as u32, sc.as_mut_ptr(), 4, &mut n),
                EktStatus::Ok
            );
            if n == 4 {
                sc.sort_by(|a, b| b.partial_cmp(a).unwrap());
                *m = sc[0] - sc[1];
            }
        }
        assert_eq!(
            ekt_thinker_think_gpu(
                th,
                br,
                eng,
                gt,
                3,
                ptr::null(),
                view(&feats),
                5,
                cands.as_ptr(),
                N as u32,
                gpu.as_mut_ptr(),
                ptr::null_mut(),
                0,
                &mut rg
            ),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!(
            (rg.used_gpu, rg.state_version, rg.rows_processed),
            (1, 3, rc.rows_processed)
        );
        assert_eq!(
            ekt_gpu_thinker_state(gt, &mut grows, &mut passes),
            EktStatus::Ok
        );
        assert_eq!(
            passes, 2,
            "two styles in the batch (steady + interrupt rows)"
        );
        let mut differ = 0;
        for (r, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
            if (c.verb_id, c.action_id, c.target_id, c.waypoint_id)
                != (g.verb_id, g.action_id, g.target_id, g.waypoint_id)
            {
                assert!(
                    margin[r] < 1e-3,
                    "row {r}: {c:?} vs {g:?}, CPU margin {}",
                    margin[r]
                );
                differ += 1;
            }
        }
        assert!(differ <= N / 50, "{differ} of {N} rows differ");
        // More rows than the plan, or a NULL engine, are refused and leave the decisions alone.
        let mut big = [EktDecision::default(); 257];
        let bigc: Vec<EktNpcCandidates> = (0..257).map(|_| cands[0]).collect();
        let bigf = vec![0.5f32; 257 * 5];
        assert_eq!(
            ekt_thinker_think_gpu(
                th,
                br,
                eng,
                gt,
                3,
                ptr::null(),
                view(&bigf),
                5,
                bigc.as_ptr(),
                257,
                big.as_mut_ptr(),
                ptr::null_mut(),
                0,
                &mut rg
            ),
            EktStatus::CapacityExceeded
        );
        assert_eq!(rg, EktThinkReport::default());
        assert_eq!(
            ekt_thinker_think_gpu(
                th,
                br,
                ptr::null_mut(),
                gt,
                3,
                ptr::null(),
                view(&feats),
                5,
                cands.as_ptr(),
                N as u32,
                gpu.as_mut_ptr(),
                ptr::null_mut(),
                0,
                &mut rg
            ),
            EktStatus::NullPointer
        );
        ekt_gpu_thinker_destroy(gt);
        ekt_gpu_thinker_destroy(ptr::null_mut());
        ekt_engine_destroy(eng);
        ekt_thinker_destroy(th);
        ekt_brain_destroy(br);
    }
}

/// Step 6: followers copy their leader through the C ABI, within their own
/// legal list.
#[test]
fn squads_through_c_abi() {
    // SAFETY: all pointers below reference live locals of the right size.
    unsafe {
        let mut sq: *mut EktSquads = ptr::null_mut();
        assert_eq!(ekt_squads_create(0, &mut sq), EktStatus::ShapeMismatch);
        assert!(sq.is_null());
        assert_eq!(ekt_squads_create(4, &mut sq), EktStatus::Ok);
        assert_eq!(ekt_squads_set_leader(sq, 1, 0), EktStatus::Ok);
        assert_eq!(ekt_squads_set_leader(sq, 2, 0), EktStatus::Ok);
        assert_eq!(
            ekt_squads_set_leader(sq, 3, 1),
            EktStatus::InvalidArgument,
            "no chains"
        );
        assert_eq!(
            ekt_squads_set_leader(sq, 0, 3),
            EktStatus::InvalidArgument,
            "0 leads"
        );
        assert_eq!(ekt_squads_set_leader(sq, 4, 0), EktStatus::InvalidArgument);
        assert_eq!(leader_of(sq, 1), 0);
        assert_eq!(leader_of(sq, 3), EKT_NO_ID);
        let mut v = 0u32;
        assert_eq!(
            ekt_squads_leader_of(ptr::null(), 1, &mut v),
            EktStatus::NullPointer
        );

        // SAFETY: plain `#[repr(C)]` integers and floats.
        let mut cands: [EktNpcCandidates; 4] = std::mem::zeroed();
        for (i, c) in cands.iter_mut().enumerate() {
            c.npc_id = i as u32;
            c.legal_count = 2;
            c.legal_verbs[0] = 5;
            c.legal_verbs[1] = 7;
        }
        cands[2].legal_verbs[1] = 9; // follower 2 may not do 7
        let mut decs = [EktDecision::default(); 4];
        decs[0] = EktDecision {
            verb_id: 1,
            action_id: 7,
            target_id: 40,
            waypoint_id: 41,
            score: 0.8,
        };
        decs[2] = EktDecision {
            verb_id: 0,
            action_id: 5,
            target_id: 1,
            waypoint_id: 2,
            score: 0.3,
        };
        let mut rep = EktFollowReport::default();
        assert_eq!(
            ekt_squads_apply(sq, cands.as_ptr(), decs.as_mut_ptr(), &mut rep),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!((rep.followers, rep.copied, rep.kept), (2, 1, 1));
        assert_eq!(decs[1], decs[0]);
        assert_eq!(
            (decs[2].action_id, decs[2].target_id),
            (5, 1),
            "kept its own"
        );
        assert_eq!(decs[3], EktDecision::default(), "not a follower");
        assert_eq!(
            ekt_squads_apply(sq, cands.as_ptr(), ptr::null_mut(), &mut rep),
            EktStatus::NullPointer
        );
        assert_eq!(
            rep,
            EktFollowReport::default(),
            "a failed call zeroes the report"
        );
        assert_eq!(ekt_squads_clear(sq, 1), EktStatus::Ok);
        assert_eq!(leader_of(sq, 1), EKT_NO_ID);
        assert_eq!(ekt_squads_clear(sq, 4), EktStatus::InvalidArgument);
        ekt_squads_destroy(sq);
        ekt_squads_destroy(ptr::null_mut());
    }
}

/// Step 7: styles by name through the C ABI; `style_id` on a row and in its
/// trace; the GPU binding of a style slice; ABI 8.
#[test]
fn styles_through_c_abi() {
    assert_eq!(ekt_abi_version(), EKT_ABI_VERSION);
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let brain_path =
        std::ffi::CString::new(root.join("examples/sample_role.brain").to_str().unwrap()).unwrap();
    let adapter_path =
        std::ffi::CString::new(root.join("examples/sample_role.adapter").to_str().unwrap())
            .unwrap();
    // SAFETY: all pointers below reference live locals of the right size.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load_file(brain_path.as_ptr(), &mut br),
            EktStatus::Ok
        );
        let mut ad: *mut EktAdapter = ptr::null_mut();
        assert_eq!(
            ekt_adapter_load_file(adapter_path.as_ptr(), br, &mut ad),
            EktStatus::Ok
        );
        let (mut fc, mut ac, mut sc, mut safe_id) = (0u32, 0u32, 0u32, 0u32);
        let mut thresh = 0.0f32;
        assert_eq!(
            ekt_brain_info(br, &mut fc, &mut ac, &mut sc, &mut safe_id, &mut thresh),
            EktStatus::Ok
        );
        assert_eq!(sc, 2, "steady, aggressive");
        let mut steady = 9u32;
        let mut aggressive = 9u32;
        assert_eq!(
            ekt_brain_style_id(br, c"steady".as_ptr(), &mut steady),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_brain_style_id(br, c"aggressive".as_ptr(), &mut aggressive),
            EktStatus::Ok
        );
        assert_eq!((steady, aggressive), (0, 1));
        assert_eq!(
            ekt_brain_style_id(br, c"timid".as_ptr(), &mut steady),
            EktStatus::InvalidArgument
        );
        assert_eq!(
            ekt_brain_style_id(br, ptr::null(), &mut steady),
            EktStatus::NullPointer
        );

        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 4, 4, 1, &mut th), EktStatus::Ok);
        // SAFETY: plain `#[repr(C)]` integers and floats.
        let mut cands: [EktNpcCandidates; 3] = std::mem::zeroed();
        for (i, c) in cands.iter_mut().enumerate() {
            c.npc_id = i as u32;
            c.trace_sample = 1;
            c.last_verb_id = EKT_NO_ID;
            c.target_mask = 1;
            c.target_scores[0] = 0.5;
            c.target_features[0] = 4.0; // distance: far, so steady does not advance
            c.legal_count = 4;
            c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
        }
        cands[1].style_id = aggressive;
        cands[2].style_id = 7; // the brain has no style 7
        let raw = [
            90.0f32, 20.0, 1.0, 1.5, 0.0, 90.0, 20.0, 1.0, 1.5, 0.0, 90.0, 20.0, 1.0, 1.5, 0.0,
        ];
        let mut decs = [EktDecision::default(); 3];
        let mut traces = [EktTraceEntry::default(); 3];
        let mut rep = EktThinkReport::default();
        assert_eq!(
            ekt_thinker_think_cpu(
                th,
                br,
                1,
                ad,
                view(&raw),
                5,
                cands.as_ptr(),
                3,
                decs.as_mut_ptr(),
                traces.as_mut_ptr(),
                3,
                &mut rep,
            ),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!((rep.rows_processed, rep.rows_failed), (2, 1));
        assert_ne!(
            decs[0].action_id, decs[1].action_id,
            "the style changed the verb"
        );
        assert_eq!(
            decs[2],
            EktDecision::default(),
            "an unknown style keeps the row"
        );
        assert_eq!((traces[0].style_id, traces[1].style_id), (0, 1));
        // Per-verb scores behind row 0: action_count values summing to 1; the
        // decision's score is the chosen verb's share among the legal verbs.
        let mut scores = [0.0f32; 8];
        let mut n = 0usize;
        assert_eq!(
            ekt_thinker_row_scores(th, 0, scores.as_mut_ptr(), 8, &mut n),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!(n, 4);
        assert!((scores[..4].iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(
            (scores[decs[0].action_id as usize] - decs[0].score).abs() < 1e-6,
            "all 4 verbs legal"
        );
        assert_eq!(
            ekt_thinker_row_scores(th, 2, scores.as_mut_ptr(), 8, &mut n),
            EktStatus::InvalidArgument,
            "row 2 failed (unknown style)"
        );
        assert_eq!(
            ekt_thinker_row_scores(th, 0, scores.as_mut_ptr(), 2, &mut n),
            EktStatus::CapacityExceeded
        );
        assert_eq!(
            ekt_thinker_row_scores(th, 0, ptr::null_mut(), 8, ptr::null_mut()),
            EktStatus::NullPointer
        );

        // GPU profile: bind a style's slice.
        let feats = [0.9f32, 0.2, 0.1, 1.5, 0.0];
        let mask = [1.0f32; 4];
        let mut views = [EktTensorView {
            data: ptr::null(),
            len: 0,
        }; 16];
        let mut n = 0usize;
        assert_eq!(
            ekt_brain_bind_inputs_styled(
                br,
                1,
                1,
                view(&feats),
                view(&mask),
                views.as_mut_ptr(),
                16,
                &mut n
            ),
            EktStatus::Ok
        );
        assert_eq!(n, 4);
        let mut base = [EktTensorView {
            data: ptr::null(),
            len: 0,
        }; 16];
        assert_eq!(
            ekt_brain_bind_inputs(
                br,
                1,
                view(&feats),
                view(&mask),
                base.as_mut_ptr(),
                16,
                &mut n
            ),
            EktStatus::Ok
        );
        assert_ne!(views[2].data, base[2].data, "another weight slice");
        assert_eq!(views[2].len, base[2].len);
        assert_eq!(
            ekt_brain_bind_inputs_styled(
                br,
                2,
                1,
                view(&feats),
                view(&mask),
                views.as_mut_ptr(),
                16,
                &mut n
            ),
            EktStatus::InvalidArgument
        );
        ekt_thinker_destroy(th);
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(br);
    }
}

/// Step 8: the replay log through the C ABI: record, write, check; a
/// tampered file is caught; NULL and bad paths are reported.
#[test]
fn replay_log_through_c_abi() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let brain_path =
        std::ffi::CString::new(root.join("examples/sample_role.brain").to_str().unwrap()).unwrap();
    let adapter_path =
        std::ffi::CString::new(root.join("examples/sample_role.adapter").to_str().unwrap())
            .unwrap();
    let dir = std::env::temp_dir().join(format!("ekt_ffi_replay_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("log.uaereplay");
    let cpath = std::ffi::CString::new(file.to_str().unwrap()).unwrap();
    // SAFETY: all pointers below reference live locals of the right size.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load_file(brain_path.as_ptr(), &mut br),
            EktStatus::Ok
        );
        let mut ad: *mut EktAdapter = ptr::null_mut();
        assert_eq!(
            ekt_adapter_load_file(adapter_path.as_ptr(), br, &mut ad),
            EktStatus::Ok
        );
        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 8, 0, 1, &mut th), EktStatus::Ok);
        let mut log: *mut EktReplay = ptr::null_mut();
        assert_eq!(
            ekt_replay_create(br, ad, 16, 8, &mut log),
            EktStatus::CapacityExceeded,
            "a ring too small for one record"
        );
        assert!(log.is_null());
        assert_eq!(
            ekt_replay_create(br, ptr::null(), 1 << 16, 8, &mut log),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_replay_create(br, ad, 1 << 16, 8, &mut log),
            EktStatus::Ok
        );

        // SAFETY: plain `#[repr(C)]` integers and floats.
        let mut cands: [EktNpcCandidates; 8] = std::mem::zeroed();
        for (i, c) in cands.iter_mut().enumerate() {
            c.npc_id = i as u32;
            c.last_verb_id = EKT_NO_ID;
            c.target_mask = 1;
            c.target_scores[0] = 0.5;
            c.legal_count = 4;
            c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
        }
        let mut live = [EktDecision::default(); 8];
        for call in 0..6u64 {
            let raw: Vec<f32> = (0..40)
                .map(|i| ((i * 7 + call as usize * 13) % 50) as f32)
                .collect();
            let mut fresh = live;
            let mut rep = EktThinkReport::default();
            assert_eq!(
                ekt_thinker_think_cpu(
                    th,
                    br,
                    900 + call,
                    ad,
                    view(&raw),
                    5,
                    cands.as_ptr(),
                    8,
                    fresh.as_mut_ptr(),
                    ptr::null_mut(),
                    0,
                    &mut rep
                ),
                EktStatus::Ok
            );
            assert_eq!(
                ekt_replay_record(
                    log,
                    900 + call,
                    view(&raw),
                    5,
                    cands.as_ptr(),
                    8,
                    live.as_ptr(),
                    fresh.as_ptr(),
                    &rep
                ),
                EktStatus::Ok,
                "{}",
                last_error()
            );
            live = fresh;
        }
        let (mut n, mut dropped) = (0u64, 0u64);
        assert_eq!(ekt_replay_state(log, &mut n, &mut dropped), EktStatus::Ok);
        assert_eq!((n, dropped), (6, 0));
        assert_eq!(ekt_replay_write(log, ptr::null()), EktStatus::NullPointer);
        assert_eq!(
            ekt_replay_write(log, cpath.as_ptr()),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        ekt_replay_destroy(log);
        ekt_replay_destroy(ptr::null_mut());

        let mut rr = EktReplayReport::default();
        assert_eq!(
            ekt_replay_check_file(cpath.as_ptr(), &mut rr),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!((rr.records, rr.rows, rr.mismatched_records), (6, 48, 0));
        assert_eq!(rr.first_mismatch_record, u32::MAX);

        // Flip one recorded decision word in the file: the check names it.
        let mut bytes = std::fs::read(&file).unwrap();
        let orig = ReplayProbe::find_after_decision(&bytes);
        bytes[orig] ^= 1;
        let bad = dir.join("bad.uaereplay");
        std::fs::write(&bad, &bytes).unwrap();
        let cbad = std::ffi::CString::new(bad.to_str().unwrap()).unwrap();
        assert_eq!(ekt_replay_check_file(cbad.as_ptr(), &mut rr), EktStatus::Ok);
        assert_eq!(rr.mismatched_records, 1, "{rr:?}");

        // Missing file, truncated file, NULL report.
        let missing = std::ffi::CString::new(dir.join("none").to_str().unwrap()).unwrap();
        assert_eq!(
            ekt_replay_check_file(missing.as_ptr(), &mut rr),
            EktStatus::InvalidArgument
        );
        assert_eq!(
            rr,
            EktReplayReport::default(),
            "a failed check zeroes the report"
        );
        std::fs::write(&bad, &std::fs::read(&file).unwrap()[..100]).unwrap();
        assert_eq!(
            ekt_replay_check_file(cbad.as_ptr(), &mut rr),
            EktStatus::InvalidArgument
        );
        assert_eq!(
            ekt_replay_check_file(cpath.as_ptr(), ptr::null_mut()),
            EktStatus::NullPointer
        );

        // The digest call: same report, and the digest of the re-decided rows.
        let mut dr = EktReplayReport::default();
        let mut digest = 1u64;
        assert_eq!(
            ekt_replay_digest_file(cpath.as_ptr(), &mut dr, &mut digest),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!((dr.records, dr.rows, dr.mismatched_records), (6, 48, 0));
        let file_rows = ekit_core::ReplayFile::from_bytes(&std::fs::read(&file).unwrap()).unwrap();
        assert_eq!(
            digest,
            ekit_core::decisions_digest(file_rows.records.iter().flat_map(|r| &r.after))
        );
        assert_ne!(digest, 0);
        assert_eq!(
            ekt_replay_digest_file(missing.as_ptr(), &mut dr, &mut digest),
            EktStatus::InvalidArgument
        );
        assert_eq!((dr, digest), (EktReplayReport::default(), 0));
        assert_eq!(
            ekt_replay_digest_file(cpath.as_ptr(), &mut dr, ptr::null_mut()),
            EktStatus::NullPointer
        );
        ekt_thinker_destroy(th);
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(br);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Locates a byte of the last record's `after` decisions in a replay file
/// (the file's own decoder places them; this only finds an offset to flip).
struct ReplayProbe;
impl ReplayProbe {
    fn find_after_decision(bytes: &[u8]) -> usize {
        // Header (format 6): magic 8, version 4, math version 4, brain_len 4,
        // ad_len 4, records 4, dropped 4, words 4.
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        assert_eq!(u32_at(8), 6, "replay format");
        let brain_len = u32_at(16);
        let ad_len = u32_at(20);
        let words_off = 36 + brain_len + ad_len;
        // Last record: walk the records (marker, rows, stride, raw_len, sv lo, sv hi).
        let cand_words = std::mem::size_of::<EktNpcCandidates>() / 4;
        let mut p = words_off;
        let end = bytes.len();
        let mut last_after = 0;
        while p < end {
            let rows = u32_at(p + 4);
            let raw_len = u32_at(p + 12);
            let after_off = p + 4 * (6 + raw_len + rows * cand_words + rows * 5);
            last_after = after_off + 4; // action_id of row 0
            p = after_off + 4 * (rows * 5 + 10);
        }
        last_after
    }
}

/// Step 8 (asked for): the training log through the C ABI. Record rows with
/// rewards, write, train offline, and the trained text brain stages through
/// the hot-swap.
#[test]
fn training_log_through_c_abi() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let brain_path =
        std::ffi::CString::new(root.join("examples/sample_role.brain").to_str().unwrap()).unwrap();
    let adapter_path =
        std::ffi::CString::new(root.join("examples/sample_role.adapter").to_str().unwrap())
            .unwrap();
    let dir = std::env::temp_dir().join(format!("ekt_ffi_train_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let log_file = std::ffi::CString::new(dir.join("rows.uaetrain").to_str().unwrap()).unwrap();
    let out_file = std::ffi::CString::new(dir.join("trained.brain").to_str().unwrap()).unwrap();
    // SAFETY: all pointers below reference live locals of the right size.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load_file(brain_path.as_ptr(), &mut br),
            EktStatus::Ok
        );
        let mut ad: *mut EktAdapter = ptr::null_mut();
        assert_eq!(
            ekt_adapter_load_file(adapter_path.as_ptr(), br, &mut ad),
            EktStatus::Ok
        );
        let mut log: *mut EktTrain = ptr::null_mut();
        assert_eq!(
            ekt_train_create(br, 8, &mut log),
            EktStatus::CapacityExceeded
        );
        assert_eq!(
            ekt_train_create(ptr::null(), 1 << 16, &mut log),
            EktStatus::NullPointer
        );
        assert_eq!(ekt_train_create(br, 1 << 16, &mut log), EktStatus::Ok);

        // SAFETY: plain `#[repr(C)]` integers and floats.
        let mut cands: [EktNpcCandidates; 8] = std::mem::zeroed();
        for (i, c) in cands.iter_mut().enumerate() {
            c.npc_id = i as u32;
            c.last_verb_id = EKT_NO_ID;
            c.legal_count = 4;
            c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
        }
        let mut decs = [EktDecision::default(); 8];
        for (i, d) in decs.iter_mut().enumerate() {
            d.action_id = (i % 4) as u32; // the game explored every verb
        }
        decs[7].action_id = EKT_NO_ID; // no verb: not recorded
        let raw: Vec<f32> = (0..40).map(|i| (i % 17) as f32 * 5.0).collect();
        // advance (1) paid, flee (3) cost.
        let rewards: Vec<f32> = decs
            .iter()
            .map(|d| match d.action_id {
                1 => 1.0,
                3 => -1.0,
                _ => 0.0,
            })
            .collect();
        let mut recorded = 0u32;
        for pulse in 0..30u64 {
            assert_eq!(
                ekt_train_record(
                    log,
                    pulse,
                    ad,
                    view(&raw),
                    5,
                    cands.as_ptr(),
                    8,
                    decs.as_ptr(),
                    rewards.as_ptr(),
                    &mut recorded
                ),
                EktStatus::Ok,
                "{}",
                last_error()
            );
            assert_eq!(recorded, 7);
        }
        assert_eq!(
            ekt_train_record(
                log,
                1,
                ad,
                view(&raw),
                4,
                cands.as_ptr(),
                8,
                decs.as_ptr(),
                rewards.as_ptr(),
                ptr::null_mut()
            ),
            EktStatus::ShapeMismatch,
            "stride must match the adapter"
        );
        let (mut rows, mut dropped) = (0u64, 0u64);
        assert_eq!(ekt_train_state(log, &mut rows, &mut dropped), EktStatus::Ok);
        assert_eq!((rows, dropped), (210, 0));
        assert_eq!(
            ekt_train_write(log, log_file.as_ptr()),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        ekt_train_destroy(log);
        ekt_train_destroy(ptr::null_mut());

        let mut rep = EktTrainReport::default();
        assert_eq!(
            ekt_train_file(
                log_file.as_ptr(),
                brain_path.as_ptr(),
                out_file.as_ptr(),
                0.1,
                2,
                1.0,
                &mut rep
            ),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!((rep.rows, rep.rows_used, rep.passes), (210, 210, 2));
        assert!(
            rep.weights_changed > 0 && rep.max_abs_change <= 1.0,
            "{rep:?}"
        );
        // The trained file is a readable brain that stages through the hot-swap.
        let text = std::fs::read_to_string(dir.join("trained.brain")).unwrap();
        assert!(text.contains("action advance\n"), "{text}");
        let mut slots: *mut EktSlots = ptr::null_mut();
        let held = [80.0f32, 10.0, 2.0, 0.5, 0.0];
        let mut hc: [EktNpcCandidates; 1] = std::mem::zeroed();
        hc[0] = cands[0];
        assert_eq!(
            ekt_slots_create(br, ad, view(&held), 5, hc.as_ptr(), 1, &mut slots),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        let mut sr = EktStageReport::default();
        assert_eq!(
            ekt_slots_stage_files(slots, out_file.as_ptr(), adapter_path.as_ptr(), &mut sr),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        ekt_slots_destroy(slots);
        // Bad options and a missing log are plain errors; the report is zeroed.
        assert_eq!(
            ekt_train_file(
                log_file.as_ptr(),
                brain_path.as_ptr(),
                out_file.as_ptr(),
                0.0,
                1,
                1.0,
                &mut rep
            ),
            EktStatus::InvalidArgument
        );
        assert_eq!(rep, EktTrainReport::default());
        let missing = std::ffi::CString::new(dir.join("none").to_str().unwrap()).unwrap();
        assert_eq!(
            ekt_train_file(
                missing.as_ptr(),
                brain_path.as_ptr(),
                out_file.as_ptr(),
                0.1,
                1,
                1.0,
                &mut rep
            ),
            EktStatus::InvalidArgument
        );
        assert_eq!(
            ekt_train_file(
                ptr::null(),
                brain_path.as_ptr(),
                out_file.as_ptr(),
                0.1,
                1,
                1.0,
                ptr::null_mut()
            ),
            EktStatus::NullPointer
        );
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(br);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A build without the `gpu` feature keeps every entry point: the GPU ones
/// answer `Unsupported` (compiled out, as opposed to `NoAdapter`: built in
/// but no device here) with a plain message, and the CPU thinker is whole.
#[test]
#[cfg(not(feature = "gpu"))]
fn a_cpu_only_build_answers_gpu_calls_with_unsupported() {
    let mut engine: *mut EktEngine = std::ptr::NonNull::dangling().as_ptr();
    let st = unsafe { ekt_engine_create(std::ptr::null(), ptr::null(), &mut engine) };
    assert_eq!(st, EktStatus::Unsupported);
    assert_eq!(st as u32, 16);
    assert!(engine.is_null(), "the out handle is nulled");
    let msg = last_error();
    assert!(msg.contains("without GPU support"), "{msg}");
    let mut graph: *mut EktGraph = std::ptr::null_mut();
    assert_eq!(
        unsafe { ekt_graph_create(&mut graph) },
        EktStatus::Unsupported
    );
    // Destroying a NULL handle is still a no-op.
    unsafe { ekt_engine_destroy(std::ptr::null_mut()) };
}

/// A build without the `remote` feature answers every `ekt_remote_*` call
/// with `Unsupported`, not a spawn failure that suggests a missing file.
#[test]
#[cfg(not(feature = "remote"))]
fn a_build_without_remote_answers_unsupported() {
    let mut r: *mut EktRemote = std::ptr::NonNull::dangling().as_ptr();
    let st = unsafe { ekt_remote_create(ptr::null(), &mut r) };
    assert_eq!(st, EktStatus::Unsupported);
    assert!(last_error().contains("without the helper process"));
}

/// `ekt_explain_row`: the numbers a decision debugger draws, through C.
#[test]
fn explain_row_through_c_abi() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let brain_text = std::fs::read_to_string(root.join("examples/showcase_soldier.brain")).unwrap();
    let adapter_text = std::fs::read_to_string(root.join("examples/sample_role.adapter")).unwrap();
    // SAFETY: valid local buffers and handles throughout.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(brain_text.as_ptr(), brain_text.len(), &mut br),
            EktStatus::Ok
        );
        let mut ad: *mut EktAdapter = ptr::null_mut();
        assert_eq!(
            ekt_adapter_load_text(
                adapter_text.as_ptr().cast(),
                adapter_text.len(),
                br,
                &mut ad
            ),
            EktStatus::Ok
        );
        let mut c: EktNpcCandidates = std::mem::zeroed();
        c.last_verb_id = EKT_NO_ID;
        c.prev_verb_id = EKT_NO_ID;
        c.target_ids[0] = 70;
        c.target_mask = 1;
        c.waypoint_mask = 0;
        c.legal_count = 4;
        c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
        let raw = [100.0f32, 10.0, 5.0, 0.0, 0.5];
        let prev = EktDecision::default();
        let mut rep = EktExplainReport::default();
        // Too little room: the counts come back with CAPACITY_EXCEEDED.
        assert_eq!(
            ekt_explain_row(
                br,
                ad,
                raw.as_ptr(),
                5,
                &c,
                prev,
                ptr::null(),
                0,
                0,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                0,
                &mut rep
            ),
            EktStatus::CapacityExceeded
        );
        assert_eq!(rep.verb_count, 4);
        let mut verbs = vec![EktExplainVerb::default(); rep.verb_count as usize];
        let mut terms = vec![EktExplainTerm::default(); rep.term_count as usize];
        assert_eq!(
            ekt_explain_row(
                br,
                ad,
                raw.as_ptr(),
                5,
                &c,
                prev,
                ptr::null(),
                0,
                0,
                verbs.as_mut_ptr(),
                verbs.len(),
                terms.as_mut_ptr(),
                terms.len(),
                &mut rep
            ),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        let total: f32 = verbs.iter().map(|v| v.probability).sum();
        assert!((total - 1.0).abs() < 1e-5);
        let won = verbs
            .iter()
            .max_by(|a, b| a.probability.total_cmp(&b.probability))
            .unwrap();
        assert_eq!(rep.decision.action_id, won.action_id);
        // advance (1): `feature ammo_ratio 2.0` at 10 rounds is +2.0.
        let adv = &verbs[1];
        let mine = &terms[adv.first_term as usize..(adv.first_term + adv.term_count) as usize];
        assert!(mine.iter().any(|t| t.input == 1 && t.contribution == 2.0));
        assert_eq!(adv.reserved_tail, [0; 3]);
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(br);
    }
}

#[test]
fn explain_row_lists_considerations_through_c_abi() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let brain_text =
        std::fs::read_to_string(root.join("examples/considerations_soldier.brain")).unwrap();
    // SAFETY: valid local buffers and handles throughout.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(brain_text.as_ptr(), brain_text.len(), &mut br),
            EktStatus::Ok
        );
        let mut c: EktNpcCandidates = std::mem::zeroed();
        c.last_verb_id = EKT_NO_ID;
        c.prev_verb_id = EKT_NO_ID;
        c.target_ids[..2].copy_from_slice(&[70, 71]);
        c.target_mask = 0b11;
        c.target_features[0] = 9.0; // distance of target 70
        c.target_features[4] = 2.0; // distance of target 71
        c.legal_count = 4;
        c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
        // hp, ammo, cover, threat, goal: healthy, armed, a little threat.
        let raw = [0.9f32, 0.8, 2.0, 0.5, 0.0];
        let mut verbs = vec![EktExplainVerb::default(); 4];
        let mut terms = vec![EktExplainTerm::default(); 16];
        let mut rep = EktExplainReport::default();
        assert_eq!(
            ekt_explain_row(
                br,
                ptr::null(),
                raw.as_ptr(),
                5,
                &c,
                EktDecision::default(),
                ptr::null(),
                0,
                0,
                verbs.as_mut_ptr(),
                verbs.len(),
                terms.as_mut_ptr(),
                terms.len(),
                &mut rep
            ),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        // advance (1): 4 consider lines then its target line, for target 71.
        let adv = &verbs[1];
        assert_eq!(adv.term_count, 5);
        assert_eq!(adv.target_id, 71);
        let mine = &terms[adv.first_term as usize..][..5];
        assert_eq!(mine[0].input, 0, "hp_ratio");
        assert_eq!(mine[4].input, EKT_NO_ID, "a target line");
        assert_eq!(mine[4].feature, 0, "distance");
        assert_eq!(mine[4].value, 2.0);
        // Every factor is at least its response (compensation lifts it).
        assert!(mine
            .iter()
            .all(|t| t.contribution >= t.weight && t.contribution <= 1.0));
        let product = mine.iter().fold(1.0f32, |p, t| p * t.contribution);
        assert_eq!(adv.consider, product);
        assert_eq!(adv.logit, adv.bias * adv.consider);
        assert_eq!(rep.decision.action_id, 1, "{verbs:?}");
        assert_eq!(rep.decision.score, adv.logit);
        ekt_brain_destroy(br);
    }
}

#[test]
fn brain_names_through_c_abi() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let text = std::fs::read_to_string(root.join("examples/sample_role.brain")).unwrap();
    // SAFETY: valid local buffers and handles throughout.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(text.as_ptr(), text.len(), &mut br),
            EktStatus::Ok
        );
        let name = |kind: u32, i: u32| {
            let mut buf = [0 as std::ffi::c_char; 64];
            let mut len = 0usize;
            let st = ekt_brain_name(br, kind, i, buf.as_mut_ptr(), buf.len(), &mut len);
            (
                st,
                std::ffi::CStr::from_ptr(buf.as_ptr())
                    .to_string_lossy()
                    .into_owned(),
                len,
            )
        };
        let count = |kind: u32| {
            let mut n = 0u32;
            assert_eq!(ekt_brain_name_count(br, kind, &mut n), EktStatus::Ok);
            n
        };
        assert_eq!(count(EKT_NAME_VERB), 4);
        assert_eq!(count(EKT_NAME_FEATURE), 5);
        assert_eq!(count(EKT_NAME_TARGET_FEATURE), 2);
        assert_eq!(count(EKT_NAME_STYLE), 2);
        assert_eq!(count(EKT_NAME_GOAL), 3);
        assert_eq!(count(EKT_NAME_INPUT), 5);
        let mut flank = 0u32;
        assert_eq!(
            ekt_brain_verb_id(br, c"flank".as_ptr(), &mut flank),
            EktStatus::Ok
        );
        assert_eq!(
            name(EKT_NAME_VERB, flank),
            (EktStatus::Ok, "flank".into(), 5)
        );
        assert_eq!(name(EKT_NAME_FEATURE, 0).1, "hp_ratio");
        assert_eq!(name(EKT_NAME_TARGET_FEATURE, 1).1, "threat");
        assert_eq!(name(EKT_NAME_STYLE, 1).1, "aggressive");
        assert_eq!(name(EKT_NAME_VERB, 4).0, EktStatus::InvalidArgument);
        assert_eq!(name(99, 0).0, EktStatus::InvalidArgument);
        // Short buffers are cut and NUL-terminated; out_len is the full length.
        let mut small = [1 as std::ffi::c_char; 3];
        let mut len = 0usize;
        assert_eq!(
            ekt_brain_name(br, EKT_NAME_VERB, flank, small.as_mut_ptr(), 3, &mut len),
            EktStatus::Ok
        );
        assert_eq!((small[2], len), (0, 5));
        ekt_brain_destroy(br);
    }
}

#[test]
fn lint_through_c_abi() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let text = std::fs::read_to_string(root.join("examples/showcase_soldier.brain")).unwrap();
    // SAFETY: valid local buffers and handles throughout.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(text.as_ptr(), text.len(), &mut br),
            EktStatus::Ok
        );
        let (mut len, mut count) = (0usize, 0u32);
        assert_eq!(
            ekt_brain_lint(br, ptr::null_mut(), 0, &mut len, &mut count),
            EktStatus::Ok
        );
        assert_eq!(count, 1);
        let mut buf = vec![0 as std::ffi::c_char; len + 1];
        assert_eq!(
            ekt_brain_lint(
                br,
                buf.as_mut_ptr(),
                buf.len(),
                ptr::null_mut(),
                ptr::null_mut()
            ),
            EktStatus::Ok
        );
        let s = std::ffi::CStr::from_ptr(buf.as_ptr()).to_str().unwrap();
        let first = text
            .lines()
            .position(|l| l.trim_start().starts_with("remember "))
            .unwrap()
            + 1;
        assert!(
            s.starts_with(&format!("life-only: line {first}: 3 remember line(s)")),
            "{s}"
        );
        assert!(s.ends_with('\n'));
        // A short buffer is cut and still NUL-terminated.
        let mut small = [1 as std::ffi::c_char; 8];
        assert_eq!(
            ekt_brain_lint(br, small.as_mut_ptr(), 8, ptr::null_mut(), ptr::null_mut()),
            EktStatus::Ok
        );
        assert_eq!(small[7], 0);
        assert_eq!(
            ekt_brain_lint(
                ptr::null(),
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                ptr::null_mut()
            ),
            EktStatus::NullPointer
        );
        ekt_brain_destroy(br);

        // The semantic codes come through the same call (no ABI change).
        let ranged = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.0\nsafe_action = hold\nfeatures = hp\nrange hp 0 1\naction hold\n  bias 0.5\naction crawl\n  bias -1.0\n  feature hp 0.2\n";
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(ranged.as_ptr(), ranged.len(), &mut br),
            EktStatus::Ok
        );
        let mut buf = vec![0 as std::ffi::c_char; 1024];
        let mut count = 0u32;
        assert_eq!(
            ekt_brain_lint(br, buf.as_mut_ptr(), buf.len(), ptr::null_mut(), &mut count),
            EktStatus::Ok
        );
        let s = std::ffi::CStr::from_ptr(buf.as_ptr()).to_str().unwrap();
        assert_eq!(count, 1, "{s}");
        assert!(
            s.starts_with("never-wins: line 9: action 'crawl' can never win"),
            "{s}"
        );
        ekt_brain_destroy(br);
    }
}

#[test]
fn compact_rows_through_c_abi_refuse_bad_runs() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let text = std::fs::read_to_string(root.join("examples/sample_role.brain")).unwrap();
    // SAFETY: valid local buffers and handles throughout.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(text.as_ptr(), text.len(), &mut br),
            EktStatus::Ok
        );
        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 4, 0, 1, &mut th), EktStatus::Ok);
        let feats = [1.0f32, 0.5, 0.2, 0.0, 0.0];
        let fv = EktTensorView {
            data: feats.as_ptr(),
            len: feats.len(),
        };
        let legal = [0u32, 1, 2, 3];
        let row = EktCompactRow {
            npc_id: 1,
            last_verb_id: EKT_NO_ID,
            prev_verb_id: EKT_NO_ID,
            legal_count: 4,
            ..Default::default()
        };
        let think = |rows: &[EktCompactRow], legal: &[u32], d: &mut [EktDecision]| {
            ekt_thinker_think_compact(
                th,
                br,
                ptr::null_mut(),
                ptr::null(),
                0,
                1,
                ptr::null(),
                fv,
                5,
                rows.as_ptr(),
                rows.len() as u32,
                ptr::null(),
                0,
                ptr::null(),
                0,
                if legal.is_empty() {
                    ptr::null()
                } else {
                    legal.as_ptr()
                },
                legal.len(),
                d.as_mut_ptr(),
                ptr::null_mut(),
                0,
                ptr::null_mut(),
            )
        };
        let mut d = [EktDecision::default()];
        // No targets, no waypoints (NULL with a count of 0): still decides.
        assert_eq!(think(&[row], &legal, &mut d), EktStatus::Ok);
        assert!((d[0].action_id as usize) < 4);
        // A legal run past the end of the array.
        let past = EktCompactRow {
            first_legal: 2,
            ..row
        };
        let before = d;
        assert_eq!(think(&[past], &legal, &mut d), EktStatus::InvalidArgument);
        assert_eq!(d[0].action_id, before[0].action_id, "nothing decided");
        // More than 64 legal verbs.
        let many = vec![0u32; 70];
        let long = EktCompactRow {
            legal_count: 65,
            ..row
        };
        assert_eq!(think(&[long], &many, &mut d), EktStatus::CapacityExceeded);
        // A reserved word.
        let res = EktCompactRow {
            reserved: [1, 0, 0, 0, 0],
            ..row
        };
        assert_eq!(think(&[res], &legal, &mut d), EktStatus::InvalidArgument);
        // A non-empty array given as NULL.
        assert_eq!(
            ekt_thinker_think_compact(
                th,
                br,
                ptr::null_mut(),
                ptr::null(),
                0,
                1,
                ptr::null(),
                fv,
                5,
                [row].as_ptr(),
                1,
                ptr::null(),
                0,
                ptr::null(),
                0,
                ptr::null(),
                4,
                d.as_mut_ptr(),
                ptr::null_mut(),
                0,
                ptr::null_mut(),
            ),
            EktStatus::NullPointer
        );
        ekt_thinker_destroy(th);
        ekt_brain_destroy(br);
    }
}

#[test]
fn state_hash_through_c_abi() {
    let rows: Vec<EktDecision> = (0..37u32)
        .map(|i| EktDecision {
            verb_id: i % 3,
            action_id: i % 4,
            target_id: 100 + i,
            waypoint_id: EKT_NO_ID,
            score: 0.5 + i as f32 / 64.0,
        })
        .collect();
    let core: Vec<ekit_core::Decision> = rows
        .iter()
        .map(|d| ekit_core::Decision {
            verb_id: d.verb_id,
            action_id: d.action_id,
            target_id: d.target_id,
            waypoint_id: d.waypoint_id,
            score: d.score,
        })
        .collect();
    // SAFETY: every pointer below is valid for what each call reads / writes.
    unsafe {
        let mut h = 0u64;
        assert_eq!(
            ekt_decisions_hash(rows.as_ptr(), 37, 9, &mut h),
            EktStatus::Ok
        );
        assert_eq!(h, ekit_core::decisions_hash(&core, 9));
        assert_eq!(ekt_decisions_hash(ptr::null(), 0, 9, &mut h), EktStatus::Ok);
        assert_eq!(h, ekit_core::decisions_hash(&[], 9));
        assert_eq!(
            ekt_decisions_hash(ptr::null(), 1, 9, &mut h),
            EktStatus::NullPointer
        );
        assert_eq!(h, 0);
        assert_eq!(
            ekt_decisions_hash(rows.as_ptr(), 1, 9, ptr::null_mut()),
            EktStatus::NullPointer
        );

        let (mut a, mut b, mut c) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
        assert_eq!(ekt_life_create(4, &mut a), EktStatus::Ok);
        assert_eq!(ekt_life_create(4, &mut b), EktStatus::Ok);
        assert_eq!(ekt_life_create(5, &mut c), EktStatus::Ok);
        let (mut ha, mut hb) = (0u64, 0u64);
        assert_eq!(ekt_life_hash(a, h, &mut ha), EktStatus::Ok);
        assert_eq!(ekt_life_push_event(a, 2, 1), EktStatus::Ok);
        assert_eq!(ekt_life_hash(a, h, &mut hb), EktStatus::Ok);
        assert_ne!(ha, hb);
        // Snapshot into b, change a, restore a from b.
        assert_eq!(ekt_life_copy(b, a), EktStatus::Ok, "{}", last_error());
        assert_eq!(ekt_life_push_event(a, 0, 3), EktStatus::Ok);
        assert_eq!(ekt_life_copy(a, b), EktStatus::Ok);
        assert_eq!(ekt_life_hash(a, h, &mut ha), EktStatus::Ok);
        assert_eq!(ha, hb);
        assert_eq!(ekt_life_copy(c, a), EktStatus::ShapeMismatch);
        assert_eq!(ekt_life_copy(a, a), EktStatus::InvalidArgument);
        assert_eq!(ekt_life_copy(ptr::null_mut(), a), EktStatus::NullPointer);
        assert_eq!(
            ekt_life_hash(ptr::null(), 0, &mut ha),
            EktStatus::NullPointer
        );
        assert_eq!(ha, 0);
        ekt_life_destroy(a);
        ekt_life_destroy(b);
        ekt_life_destroy(c);
    }
}

/// Modes through the C ABI: the plain think call takes the mode in the
/// candidates' (once reserved) words and gives the new one out through
/// `ekt_thinker_modes`; names, explain and the replay log follow.
#[test]
fn modes_through_c_abi() {
    use std::ffi::CString;

    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().unwrap().parent().unwrap();
    let brain_path = CString::new(
        root.join("examples/stealth_guard_modes.brain")
            .to_str()
            .unwrap(),
    )
    .unwrap();
    let adapter_text = "schema_version = 1\nmap noise -> noise scale=1 bias=0 default=0\n\
map seen -> seen scale=1 bias=0 default=0\nmap hp -> hp_ratio scale=1 bias=0 default=1\n\
map cover -> cover scale=1 bias=0 default=5\nmap alarm -> alarm scale=1 bias=0 default=0\n";
    let out_dir = std::env::temp_dir().join(format!("ekt-modes-{}", std::process::id()));
    std::fs::create_dir_all(&out_dir).unwrap();
    let replay_path = CString::new(out_dir.join("guards.ekreplay").to_str().unwrap()).unwrap();

    // SAFETY: driving the C ABI with valid local pointers.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load_file(brain_path.as_ptr(), &mut br),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        let mut ad: *mut EktAdapter = ptr::null_mut();
        assert_eq!(
            ekt_adapter_load_text(
                adapter_text.as_ptr().cast(),
                adapter_text.len(),
                br,
                &mut ad
            ),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        let mut n = 0u32;
        assert_eq!(
            ekt_brain_name_count(br, EKT_NAME_MODE, &mut n),
            EktStatus::Ok
        );
        assert_eq!(n, 5);
        let alert = CString::new("alert").unwrap();
        let mut alert_id = 0u32;
        assert_eq!(
            ekt_brain_mode_id(br, alert.as_ptr(), &mut alert_id),
            EktStatus::Ok
        );
        assert_eq!(alert_id, 3);
        let mut verbs = 0u32;
        assert_eq!(
            ekt_brain_name_count(br, EKT_NAME_VERB, &mut verbs),
            EktStatus::Ok
        );

        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 2, 2, 1, &mut th), EktStatus::Ok);
        let mut log: *mut EktReplay = ptr::null_mut();
        assert_eq!(
            ekt_replay_create(br, ad, 1 << 20, 2, &mut log),
            EktStatus::Ok
        );
        let mut cands: [EktNpcCandidates; 2] = std::mem::zeroed();
        for (i, c) in cands.iter_mut().enumerate() {
            c.npc_id = i as u32 + 1;
            c.trace_sample = 1;
            c.last_verb_id = EKT_NO_ID;
            c.prev_verb_id = EKT_NO_ID;
            c.legal_count = verbs;
            for (v, slot) in c.legal_verbs[..verbs as usize].iter_mut().enumerate() {
                *slot = v as u32;
            }
        }
        let mut live = [EktDecision::default(); 2];
        let mut modes = [EktModeState::default(); 2];
        // Guard 1 hears a noise, guard 2 sees the player.
        let raw = [0.5f32, 0.0, 1.0, 5.0, 0.0, 0.0, 0.9, 1.0, 5.0, 0.0];
        for pulse in 0..3u64 {
            for (c, m) in cands.iter_mut().zip(&modes) {
                c.mode_id = m.mode_id;
                c.mode_age_pulses = m.mode_age_pulses;
            }
            let mut fresh = live;
            let mut traces = [EktTraceEntry::default(); 2];
            let mut rep = EktThinkReport::default();
            assert_eq!(
                ekt_thinker_think_cpu(
                    th,
                    br,
                    pulse,
                    ad,
                    EktTensorView {
                        data: raw.as_ptr(),
                        len: raw.len()
                    },
                    5,
                    cands.as_ptr(),
                    2,
                    fresh.as_mut_ptr(),
                    traces.as_mut_ptr(),
                    2,
                    &mut rep,
                ),
                EktStatus::Ok,
                "{}",
                last_error()
            );
            let mut rows = 0u32;
            // Too small an array is refused, with the count written.
            assert_eq!(
                ekt_thinker_modes(th, modes.as_mut_ptr(), 1, &mut rows),
                EktStatus::CapacityExceeded
            );
            assert_eq!(rows, 2);
            assert_eq!(
                ekt_thinker_modes(th, modes.as_mut_ptr(), 2, &mut rows),
                EktStatus::Ok
            );
            assert_eq!(
                ekt_replay_record_modes(
                    log,
                    pulse,
                    EktTensorView {
                        data: raw.as_ptr(),
                        len: raw.len()
                    },
                    5,
                    cands.as_ptr(),
                    2,
                    live.as_ptr(),
                    fresh.as_ptr(),
                    &rep,
                    modes.as_ptr(),
                ),
                EktStatus::Ok,
                "{}",
                last_error()
            );
            assert_eq!(
                (traces[1].mode_id, traces[1].mode_from_id),
                (modes[1].mode_id, modes[1].from_mode_id)
            );
            if pulse == 0 {
                assert_eq!(
                    (modes[0].mode_id, modes[0].transition),
                    (1, 3),
                    "unaware -> suspicious"
                );
                assert_eq!(
                    (modes[1].mode_id, modes[1].transition),
                    (alert_id, 2),
                    "unaware -> alert"
                );
                assert_eq!(traces[1].mode_transition, 2);
            }
            live = fresh;
        }
        assert_eq!(
            modes[1],
            EktModeState {
                mode_id: alert_id,
                mode_age_pulses: 3,
                from_mode_id: alert_id,
                transition: 0,
                reserved_tail: [0; 4]
            }
        );

        // Why guard 1 is where it is.
        let mut c = cands[0];
        c.mode_id = modes[0].mode_id;
        c.mode_age_pulses = modes[0].mode_age_pulses;
        let mut len = 0usize;
        assert_eq!(
            ekt_explain_mode(
                br,
                ad,
                raw.as_ptr(),
                5,
                &c,
                live[0],
                ptr::null_mut(),
                0,
                &mut len
            ),
            EktStatus::Ok
        );
        let mut buf = vec![0 as std::ffi::c_char; len + 1];
        assert_eq!(
            ekt_explain_mode(
                br,
                ad,
                raw.as_ptr(),
                5,
                &c,
                live[0],
                buf.as_mut_ptr(),
                buf.len(),
                &mut len
            ),
            EktStatus::Ok
        );
        let text = CStr::from_ptr(buf.as_ptr()).to_str().unwrap();
        assert!(text.starts_with("mode suspicious: stays"), "{text}");
        let mut verbs_out = vec![EktExplainVerb::default(); verbs as usize];
        let mut terms = vec![EktExplainTerm::default(); 64];
        let mut xr = EktExplainReport::default();
        assert_eq!(
            ekt_explain_row(
                br,
                ad,
                raw.as_ptr(),
                5,
                &c,
                live[0],
                ptr::null(),
                0,
                0,
                verbs_out.as_mut_ptr(),
                verbs_out.len(),
                terms.as_mut_ptr(),
                terms.len(),
                &mut xr
            ),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!((xr.mode_id, xr.mode_age_pulses), (1, 4));
        let investigate = &verbs_out[2];
        assert_eq!(investigate.mode_term, 0.5);
        assert_eq!(
            verbs_out[0].legal, 0,
            "patrol is not legal while suspicious"
        );

        assert_eq!(ekt_replay_write(log, replay_path.as_ptr()), EktStatus::Ok);
        let mut rr = EktReplayReport::default();
        assert_eq!(
            ekt_replay_check_file(replay_path.as_ptr(), &mut rr),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!((rr.records, rr.mismatched_records), (3, 0));

        ekt_replay_destroy(log);
        ekt_thinker_destroy(th);
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(br);
    }
    let _ = std::fs::remove_dir_all(&out_dir);
}

/// Perception and memory through the C ABI: a guard perceives (recorded),
/// its features and target features are written into the rows the thinker
/// reads, search waypoints fill its candidates, and the replay file
/// re-perceives and re-decides bit for bit.
#[test]
fn perception_and_memory_through_c_abi() {
    use std::ffi::CString;

    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().unwrap().parent().unwrap();
    let brain_path = CString::new(
        root.join("examples/stealth_guard_perception.brain")
            .to_str()
            .unwrap(),
    )
    .unwrap();
    let adapter_text =
        std::fs::read_to_string(root.join("examples/stealth_guard_perception.adapter")).unwrap();
    let out_dir = std::env::temp_dir().join(format!("ekt-perception-{}", std::process::id()));
    std::fs::create_dir_all(&out_dir).unwrap();
    let replay_path = CString::new(out_dir.join("guard.ekreplay").to_str().unwrap()).unwrap();

    // SAFETY: driving the C ABI with valid local pointers.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load_file(brain_path.as_ptr(), &mut br),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        let mut ad: *mut EktAdapter = ptr::null_mut();
        assert_eq!(
            ekt_adapter_load_text(
                adapter_text.as_ptr().cast(),
                adapter_text.len(),
                br,
                &mut ad
            ),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        // Nine fields: seven perceive.*, then health and alarm.
        let stride = 9usize;
        let mut verbs = 0u32;
        assert_eq!(
            ekt_brain_name_count(br, EKT_NAME_VERB, &mut verbs),
            EktStatus::Ok
        );

        let mut cfg: EktMemoryConfig = std::mem::zeroed();
        assert_eq!(ekt_memory_config_default(&mut cfg), EktStatus::Ok);
        assert_eq!(cfg.vision_range, 20.0);
        cfg.suspicion_decay = ekt_memory_half_life_decay(10);
        let mut mem: *mut EktMemory = ptr::null_mut();
        assert_eq!(
            ekt_memory_create(&cfg, 0, &mut mem),
            EktStatus::ShapeMismatch
        );
        assert!(mem.is_null());
        assert_eq!(ekt_memory_create(&cfg, 2, &mut mem), EktStatus::Ok);
        let mut bind: EktPerceptionBinding = std::mem::zeroed();
        assert_eq!(ekt_memory_bind(br, ad, &mut bind), EktStatus::Ok);
        assert_eq!(bind.threat_slot, 1);
        assert_ne!(bind.columns[EKT_PERCEPTION_SUSPICION as usize], EKT_NO_ID);
        assert_eq!(bind.columns[EKT_PERCEPTION_HURT as usize], EKT_NO_ID);
        assert_eq!(
            CStr::from_ptr(ekt_perception_output_name(EKT_PERCEPTION_SEARCHED_NEARBY))
                .to_str()
                .unwrap(),
            "searched_nearby"
        );
        assert!(ekt_perception_output_name(EKT_PERCEPTION_OUTPUTS as u32).is_null());

        // The pure helpers.
        let player = EktPerceiveTarget {
            target_id: 7,
            hostile: 1,
            occluded: 0,
            pos: [10.0, 0.0, 0.0],
            light: 1.0,
            cover: 0.0,
            reserved: [0; 2],
        };
        let mut v = 0.0f32;
        let eye = [0.0f32; 3];
        let ahead = [1.0f32, 0.0, 0.0];
        assert_eq!(
            ekt_perceive_vision(&cfg, eye.as_ptr(), ahead.as_ptr(), &player, &mut v),
            EktStatus::Ok
        );
        assert_eq!(v, 0.5);
        let step = EktNoiseEvent {
            pos: [0.0, 0.0, 6.0],
            loudness: 1.0,
            radius: 12.0,
            source_id: 7,
            reserved: [0; 2],
        };
        assert_eq!(
            ekt_perceive_hearing(eye.as_ptr(), 1.0, &step, &mut v),
            EktStatus::Ok
        );
        assert_eq!(v, 0.75);

        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 2, 0, 1, &mut th), EktStatus::Ok);
        let mut log: *mut EktReplay = ptr::null_mut();
        assert_eq!(
            ekt_replay_create(br, ad, 1 << 20, 2, &mut log),
            EktStatus::Ok
        );
        let spots: Vec<EktSearchWaypoint> = (0..10)
            .map(|i| EktSearchWaypoint {
                id: 40 + i,
                pos: [i as f32 * 3.0, 0.0, 0.0],
                reserved: [0; 4],
            })
            .collect();
        let rows = [0u32, 1];
        let mut live = [EktDecision::default(); 2];
        let mut modes = [EktModeState::default(); 2];
        for pulse in 0..12u64 {
            let mut inputs: [EktPerceiveInput; 2] = std::mem::zeroed();
            for (i, inp) in inputs.iter_mut().enumerate() {
                inp.row = i as u32;
                inp.pos = [0.0, 0.0, i as f32 * 4.0];
                inp.facing = if i == 0 { ahead } else { [-1.0, 0.0, 0.0] };
                inp.hearing = 1.0;
                inp.damage_from = EKT_NO_ID;
                inp.target_count = 1;
                inp.targets[0] = EktPerceiveTarget {
                    pos: [10.0 - pulse as f32 * 0.5, 0.0, 0.0],
                    ..player
                };
            }
            assert_eq!(
                ekt_memory_perceive_recorded(mem, log, &bind, 0, inputs.as_ptr(), 2, &step, 1),
                EktStatus::Ok,
                "{}",
                last_error()
            );
            let mut raw = vec![0.0f32; 2 * stride];
            for r in 0..2 {
                raw[r * stride + stride - 2] = 100.0; // health
            }
            assert_eq!(
                ekt_memory_write_features(
                    mem,
                    &bind,
                    rows.as_ptr(),
                    2,
                    raw.as_mut_ptr(),
                    raw.len(),
                    stride
                ),
                EktStatus::Ok,
                "{}",
                last_error()
            );
            let mut cands: [EktNpcCandidates; 2] = std::mem::zeroed();
            for (i, c) in cands.iter_mut().enumerate() {
                c.npc_id = i as u32;
                c.last_verb_id = live[i].action_id;
                c.prev_verb_id = EKT_NO_ID;
                c.mode_id = modes[i].mode_id;
                c.mode_age_pulses = modes[i].mode_age_pulses;
                c.target_ids[0] = 7;
                c.target_mask = 1;
                c.legal_count = verbs;
                for (v, slot) in c.legal_verbs[..verbs as usize].iter_mut().enumerate() {
                    *slot = v as u32;
                }
                let mut n = 0u32;
                assert_eq!(
                    ekt_memory_fill_search(mem, i as u32, spots.as_ptr(), 10, c, &mut n),
                    EktStatus::Ok
                );
                assert!(n >= 1);
            }
            assert_eq!(
                ekt_memory_write_target_features(mem, &bind, rows.as_ptr(), 2, cands.as_mut_ptr()),
                EktStatus::Ok
            );
            let mut fresh = live;
            let mut rep = EktThinkReport::default();
            assert_eq!(
                ekt_thinker_think_cpu(
                    th,
                    br,
                    pulse,
                    ad,
                    EktTensorView {
                        data: raw.as_ptr(),
                        len: raw.len()
                    },
                    stride,
                    cands.as_ptr(),
                    2,
                    fresh.as_mut_ptr(),
                    ptr::null_mut(),
                    0,
                    &mut rep,
                ),
                EktStatus::Ok,
                "{}",
                last_error()
            );
            let mut n = 0u32;
            assert_eq!(
                ekt_thinker_modes(th, modes.as_mut_ptr(), 2, &mut n),
                EktStatus::Ok
            );
            assert_eq!(
                ekt_replay_record_modes(
                    log,
                    pulse,
                    EktTensorView {
                        data: raw.as_ptr(),
                        len: raw.len()
                    },
                    stride,
                    cands.as_ptr(),
                    2,
                    live.as_ptr(),
                    fresh.as_ptr(),
                    &rep,
                    modes.as_ptr(),
                ),
                EktStatus::Ok
            );
            live = fresh;
        }
        let mut view: EktMemoryView = std::mem::zeroed();
        assert_eq!(ekt_memory_view(mem, 0, &mut view), EktStatus::Ok);
        assert_eq!((view.pulses, view.has_last_known), (12, 1));
        assert_eq!(view.last_kind, EKT_STIMULUS_SIGHT);
        assert_eq!(view.outputs[EKT_PERCEPTION_SEEN_PLAYER as usize], 1.0);
        let mut s: EktStimulus = std::mem::zeroed();
        let mut found = 0u32;
        assert_eq!(
            ekt_memory_stimulus(mem, 1, 0, &mut s, &mut found),
            EktStatus::Ok
        );
        assert_eq!((found, s.kind), (1, EKT_STIMULUS_SOUND));
        assert_eq!(
            ekt_memory_stimulus(mem, 1, 99, &mut s, &mut found),
            EktStatus::Ok
        );
        assert_eq!(found, 0);
        let (mut fam, mut thr, mut known) = (0.0f32, 0.0f32, 0u32);
        assert_eq!(
            ekt_memory_known_target(mem, 0, 7, &mut fam, &mut thr, &mut known),
            EktStatus::Ok
        );
        assert!(known == 1 && thr > 0.0 && fam > 0.0);
        let mut ids = [0u32; 8];
        let mut n = 0u32;
        let spot = [3.0f32, 0.0, 0.0];
        assert_eq!(
            ekt_memory_mark_searched(mem, 0, spot.as_ptr()),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_memory_propose_search(mem, 0, spots.as_ptr(), 10, ids.as_mut_ptr(), 3, &mut n),
            EktStatus::Ok
        );
        assert_eq!(n, 3);
        assert!(!ids[..3].contains(&41), "the searched spot is skipped");
        // Bad input changes nothing and says why.
        let mut bad: EktPerceiveInput = std::mem::zeroed();
        bad.row = 5;
        assert_eq!(
            ekt_memory_perceive(mem, &bad, 1, ptr::null(), 0),
            EktStatus::InvalidArgument
        );
        assert!(
            last_error().contains("row out of range"),
            "{}",
            last_error()
        );
        // A misaligned array is refused, not undefined behaviour.
        let mut words = [0u32; 9];
        let odd = words.as_mut_ptr().cast::<u8>().add(1).cast::<f32>();
        let row0 = [0u32];
        assert_eq!(
            ekt_memory_write_features(mem, &bind, row0.as_ptr(), 1, odd, 8, 8),
            EktStatus::InvalidArgument
        );
        assert!(
            last_error().contains("raw is misaligned"),
            "{}",
            last_error()
        );
        assert_eq!(words, [0; 9], "nothing written");
        // The lockstep hash: seed-keyed, and it sees a reset.
        let (mut h0, mut h1) = (0u64, 0u64);
        assert_eq!(ekt_memory_hash(mem, 9, &mut h0), EktStatus::Ok);
        assert_eq!(ekt_memory_hash(mem, 10, &mut h1), EktStatus::Ok);
        assert_ne!(h0, h1, "the seed counts");
        assert_eq!(ekt_memory_reset_row(mem, 1), EktStatus::Ok);
        assert_eq!(ekt_memory_view(mem, 1, &mut view), EktStatus::Ok);
        assert_eq!(view.pulses, 0);
        assert_eq!(ekt_memory_hash(mem, 9, &mut h1), EktStatus::Ok);
        assert_ne!(h0, h1);
        assert_eq!(
            ekt_memory_hash(ptr::null(), 9, &mut h1),
            EktStatus::NullPointer
        );
        assert_eq!(h1, 0);
        assert_eq!(
            ekt_memory_hash(mem, 9, ptr::null_mut()),
            EktStatus::NullPointer
        );

        assert_eq!(ekt_replay_write(log, replay_path.as_ptr()), EktStatus::Ok);
        let mut rr = EktReplayReport::default();
        assert_eq!(
            ekt_replay_check_file(replay_path.as_ptr(), &mut rr),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!((rr.records, rr.mismatched_records), (12, 0));

        ekt_memory_destroy(mem);
        ekt_memory_destroy(ptr::null_mut());
        ekt_replay_destroy(log);
        ekt_thinker_destroy(th);
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(br);
    }
    let _ = std::fs::remove_dir_all(&out_dir);
}

/// One row with four legal verbs and nothing else set.
fn plain_cand(npc_id: u32) -> EktNpcCandidates {
    let mut legal_verbs = [EKT_NO_ID; EKT_MAX_LEGAL_VERBS];
    legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
    EktNpcCandidates {
        npc_id,
        interrupt: 0,
        trace_sample: 0,
        goal_id: 0,
        plan_step: 0,
        goal_age_pulses: 0,
        style_id: 0,
        last_verb_id: EKT_NO_ID,
        target_ids: [0; EKT_MAX_TARGETS],
        target_scores: [0.0; EKT_MAX_TARGETS],
        target_mask: 0,
        waypoint_ids: [0; EKT_MAX_WAYPOINTS],
        waypoint_costs: [0.0; EKT_MAX_WAYPOINTS],
        waypoint_mask: 0,
        legal_count: 4,
        legal_verbs,
        target_features: [0.0; EKT_TARGET_FEATURE_SLOTS],
        verb_age_pulses: 0,
        prev_verb_id: EKT_NO_ID,
        variety_seed: 0,
        mode_id: 0,
        mode_age_pulses: 0,
        reserved2: [0],
    }
}

#[test]
fn row_status_and_strict_mode_through_c_abi() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let text = std::fs::read_to_string(root.join("examples/sample_role.brain")).unwrap();
    // SAFETY: valid local buffers and handles throughout.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(text.as_ptr(), text.len(), &mut br),
            EktStatus::Ok
        );
        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 8, 0, 1, &mut th), EktStatus::Ok);
        // One row per status, in code order (5 features per row, no adapter).
        let mut feats = [1.0f32, 0.5, 0.2, 0.0, 0.0].repeat(8);
        feats[5] = f32::INFINITY;
        let mut rows: Vec<EktNpcCandidates> = (0..8).map(plain_cand).collect();
        rows[2].reserved2[0] = 1;
        rows[3].legal_count = EKT_MAX_LEGAL_VERBS as u32 + 1;
        rows[4].mode_id = 1;
        rows[5].style_id = 7;
        rows[6].legal_verbs[1] = 99;
        rows[7].legal_count = 0;
        let want = [
            EktRowStatus::Ok,
            EktRowStatus::BadObservation,
            EktRowStatus::ReservedSet,
            EktRowStatus::TooManyLegal,
            EktRowStatus::BadMode,
            EktRowStatus::BadStyle,
            EktRowStatus::UnknownVerb,
            EktRowStatus::NoLegalVerb,
        ]
        .map(|s| s as u32);
        let kept = EktDecision {
            action_id: 42,
            ..Default::default()
        };
        let mut d = [kept; 8];
        let think = |rows: &[EktNpcCandidates], feats: &[f32], d: &mut [EktDecision]| {
            ekt_thinker_think_cpu(
                th,
                br,
                0,
                ptr::null(),
                view(feats),
                5,
                rows.as_ptr(),
                8,
                d.as_mut_ptr(),
                ptr::null_mut(),
                0,
                ptr::null_mut(),
            )
        };
        let status = |th: *const EktThinker| {
            let (mut s, mut n) = ([u32::MAX; 8], 0u32);
            assert_eq!(
                ekt_thinker_row_status(th, s.as_mut_ptr(), 8, &mut n),
                EktStatus::Ok
            );
            assert_eq!(n, 8);
            s
        };
        let first_bad = |th: *const EktThinker| {
            let (mut r, mut s) = (0u32, 0u32);
            assert_eq!(ekt_thinker_first_bad_row(th, &mut r, &mut s), EktStatus::Ok);
            (r, s)
        };

        // Lenient (the default): each row says what happened to it.
        assert_eq!(think(&rows, &feats, &mut d), EktStatus::Ok);
        assert_eq!(status(th), want);
        assert_eq!(first_bad(th), (1, want[1]));
        assert_eq!(d[1].action_id, 42, "a failed row keeps its decision");
        let mut n = 0u32;
        assert_eq!(
            ekt_thinker_row_status(th, ptr::null_mut(), 0, &mut n),
            EktStatus::CapacityExceeded
        );
        assert_eq!(n, 8);

        // Strict: each bad row in turn refuses the batch; nothing decided.
        assert_eq!(ekt_thinker_set_strict(th, 2), EktStatus::InvalidArgument);
        assert_eq!(ekt_thinker_set_strict(th, 1), EktStatus::Ok);
        for row in 1..=6usize {
            let mut fresh = [kept; 8];
            assert_eq!(
                think(&rows, &feats, &mut fresh),
                EktStatus::InvalidArgument,
                "row {row}"
            );
            assert!(
                last_error().contains(&format!("row {row}")),
                "{}",
                last_error()
            );
            assert_eq!(first_bad(th), (row as u32, want[row]));
            assert!(fresh.iter().all(|x| x.action_id == 42));
            match row {
                1 => feats[5] = 1.0,
                _ => rows[row] = plain_cand(row as u32),
            }
        }
        assert_eq!(think(&rows, &feats, &mut d), EktStatus::Ok);
        assert_eq!(first_bad(th), (EKT_NO_ID, EktRowStatus::Ok as u32));
        assert_eq!(status(th)[7], EktRowStatus::NoLegalVerb as u32);
        assert_eq!(
            ekt_thinker_set_strict(ptr::null_mut(), 1),
            EktStatus::NullPointer
        );
        ekt_thinker_destroy(th);
        ekt_brain_destroy(br);
    }
}

#[test]
fn census_generates_into_caller_buffers_and_checks_against_a_brain() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/census/");
    let spec = std::fs::read_to_string(format!("{root}soldiers.census")).unwrap();
    let core = ekit_core::census::CensusSpec::from_text(&spec).unwrap();
    let want = core.generate();
    let brain_path = std::ffi::CString::new(format!("{root}soldier.brain")).unwrap();
    // SAFETY: driving the C ABI with valid local pointers and deliberate bad args.
    unsafe {
        let s = spec.as_ptr().cast::<std::ffi::c_char>();
        // Sizing call: no buffers.
        let mut info = EktCensusInfo::default();
        assert_eq!(
            ekt_census_generate(s, spec.len(), 0, 0, ptr::null(), ptr::null(), &mut info),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!(info.population, 2000);
        assert_eq!(info.param_count, 4);
        assert_eq!(info.style_count, 3);
        assert_eq!(info.archetype_count, 3);
        assert_eq!(info.seed, 7);
        assert_eq!(info.digest, want.digest());
        assert_eq!(info.digest, 0x036d_ba7b_c30f_20d0);
        assert_eq!(info.unfilled_rules, 0);
        let n = info.population as usize;

        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load_file(brain_path.as_ptr(), &mut br),
            EktStatus::Ok
        );
        let stride = 6usize; // wider than param_count: extra columns untouched
        let mut ids = vec![0u32; n];
        let mut styles = vec![0u32; n];
        let mut arch = vec![0u32; n];
        let mut params = vec![-7.0f32; n * stride];
        let mut feats = vec![0u32; stride];
        let mut names = vec![0 as std::ffi::c_char; info.names_bytes as usize];
        let mut buf = EktCensusBuffers {
            npc_ids: ids.as_mut_ptr(),
            style_ids: styles.as_mut_ptr(),
            archetype_ids: arch.as_mut_ptr(),
            params: params.as_mut_ptr(),
            param_feature_ids: feats.as_mut_ptr(),
            names: names.as_mut_ptr(),
            names_capacity: names.len(),
            row_capacity: n as u32,
            param_stride: stride as u32,
            reserved_tail: [0; 4],
        };
        assert_eq!(
            ekt_census_generate(s, spec.len(), 0, 0, br, &buf, ptr::null_mut()),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!(ids, want.ids());
        assert_eq!(arch, want.archetypes());
        // The soldier brain's styles are regular, veteran, coward: the same
        // order as the census's.
        assert_eq!(styles, want.styles());
        for i in 0..n {
            assert_eq!(&params[i * stride..i * stride + 4], want.row(i));
            assert_eq!(&params[i * stride + 4..(i + 1) * stride], [-7.0, -7.0]);
        }
        // bravery, caution, aggression, loyalty are features 3..=6.
        assert_eq!(&feats[..4], [3, 4, 5, 6]);
        let first = CStr::from_ptr(names.as_ptr()).to_str().unwrap();
        assert_eq!(first, "soldier_0001");
        assert_eq!(names.iter().filter(|&&c| c == 0).count(), n);

        // A seed override changes the population.
        assert_eq!(
            ekt_census_generate(
                s,
                spec.len(),
                99,
                EKT_CENSUS_SEED_OVERRIDE,
                ptr::null(),
                ptr::null(),
                &mut info
            ),
            EktStatus::Ok
        );
        assert_eq!(info.seed, 99);
        assert_eq!(info.digest, core.generate_with_seed(99).digest());

        // Too few rows: nothing written, info still filled.
        ids.iter_mut().for_each(|v| *v = 0);
        buf.row_capacity = n as u32 - 1;
        info = EktCensusInfo::default();
        assert_eq!(
            ekt_census_generate(s, spec.len(), 0, 0, ptr::null(), &buf, &mut info),
            EktStatus::CapacityExceeded
        );
        assert!(last_error().contains("row_capacity 1999 < population 2000"));
        assert_eq!(info.population, 2000);
        assert!(ids.iter().all(|&v| v == 0));
        buf.row_capacity = n as u32;
        buf.param_stride = 3;
        assert_eq!(
            ekt_census_generate(s, spec.len(), 0, 0, ptr::null(), &buf, ptr::null_mut()),
            EktStatus::ShapeMismatch
        );
        buf.param_stride = stride as u32;
        buf.names_capacity -= 1;
        assert_eq!(
            ekt_census_generate(s, spec.len(), 0, 0, ptr::null(), &buf, ptr::null_mut()),
            EktStatus::CapacityExceeded
        );
        buf.names_capacity += 1;
        buf.reserved_tail[1] = 1;
        assert_eq!(
            ekt_census_generate(s, spec.len(), 0, 0, ptr::null(), &buf, ptr::null_mut()),
            EktStatus::InvalidArgument
        );
        buf.reserved_tail[1] = 0;
        assert_eq!(
            ekt_census_generate(s, spec.len(), 0, 2, ptr::null(), &buf, ptr::null_mut()),
            EktStatus::InvalidArgument
        );

        // A spec error names its line.
        let bad = "population 10\nparam x uniform 1 0\n";
        assert_eq!(
            ekt_census_generate(
                bad.as_ptr().cast(),
                bad.len(),
                0,
                0,
                ptr::null(),
                ptr::null(),
                ptr::null_mut()
            ),
            EktStatus::InvalidArgument
        );
        assert_eq!(last_error(), "census line 2: uniform needs low <= high");
        assert_eq!(
            ekt_census_generate(
                ptr::null(),
                0,
                0,
                0,
                ptr::null(),
                ptr::null(),
                ptr::null_mut()
            ),
            EktStatus::NullPointer
        );

        // Names.
        let mut nb = [0 as std::ffi::c_char; 32];
        let mut len = 0usize;
        for (kind, index, name) in [
            (EKT_CENSUS_NAME_PARAM, 2, "aggression"),
            (EKT_CENSUS_NAME_STYLE, 0, "regular"),
            (EKT_CENSUS_NAME_STYLE, 2, "coward"),
            (EKT_CENSUS_NAME_ARCHETYPE, 0, "base"),
            (EKT_CENSUS_NAME_ARCHETYPE, 1, "sergeant"),
        ] {
            assert_eq!(
                ekt_census_name(
                    s,
                    spec.len(),
                    kind,
                    index,
                    nb.as_mut_ptr(),
                    nb.len(),
                    &mut len
                ),
                EktStatus::Ok
            );
            assert_eq!(CStr::from_ptr(nb.as_ptr()).to_str().unwrap(), name);
            assert_eq!(len, name.len());
        }
        assert_eq!(
            ekt_census_name(
                s,
                spec.len(),
                EKT_CENSUS_NAME_PARAM,
                4,
                nb.as_mut_ptr(),
                32,
                ptr::null_mut()
            ),
            EktStatus::InvalidArgument
        );
        assert_eq!(
            ekt_census_name(s, spec.len(), 9, 0, nb.as_mut_ptr(), 32, ptr::null_mut()),
            EktStatus::InvalidArgument
        );

        // Check against the brain: clean, then a mismatched spec.
        let mut count = 9u32;
        assert_eq!(
            ekt_census_check(s, spec.len(), br, ptr::null_mut(), 0, &mut len, &mut count),
            EktStatus::Ok
        );
        assert_eq!((count, len), (0, 0));
        let other = "population 10\nparam charisma uniform 0 1\nstyle hero 10%\n";
        let mut text = [0 as std::ffi::c_char; 1024];
        assert_eq!(
            ekt_census_check(
                other.as_ptr().cast(),
                other.len(),
                br,
                text.as_mut_ptr(),
                text.len(),
                &mut len,
                &mut count
            ),
            EktStatus::Ok
        );
        let t = CStr::from_ptr(text.as_ptr()).to_str().unwrap();
        assert_eq!(t.len(), len);
        assert!(
            t.starts_with("unread-param: line 2: param 'charisma'"),
            "{t}"
        );
        assert!(t.contains("unknown-style: line 3: style 'hero'"), "{t}");
        assert_eq!(count as usize, t.lines().count());
        // With a brain, a census style it lacks fails generation.
        assert_eq!(
            ekt_census_generate(
                other.as_ptr().cast(),
                other.len(),
                0,
                0,
                br,
                ptr::null(),
                ptr::null_mut()
            ),
            EktStatus::InvalidArgument
        );
        assert!(last_error().contains("census style 'hero' is not a style of the brain"));
        assert_eq!(
            ekt_census_check(
                s,
                spec.len(),
                ptr::null(),
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                ptr::null_mut()
            ),
            EktStatus::NullPointer
        );
        ekt_brain_destroy(br);
    }
}

#[test]
fn squad_tokens_and_roles_through_c_abi() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let brain_path =
        std::ffi::CString::new(root.join("examples/squad_tokens.brain").to_str().unwrap()).unwrap();
    let adapter_path =
        std::ffi::CString::new(root.join("examples/squad_tokens.adapter").to_str().unwrap())
            .unwrap();
    let dir = std::env::temp_dir().join(format!("ekt_ffi_squad_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("squad.ekreplay");
    let cpath = std::ffi::CString::new(file.to_str().unwrap()).unwrap();
    // SAFETY: all pointers below reference live locals of the right size.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load_file(brain_path.as_ptr(), &mut br),
            EktStatus::Ok
        );
        let mut ad: *mut EktAdapter = ptr::null_mut();
        assert_eq!(
            ekt_adapter_load_file(adapter_path.as_ptr(), br, &mut ad),
            EktStatus::Ok
        );
        let mut n = 0u32;
        assert_eq!(
            ekt_brain_name_count(br, EKT_NAME_TOKEN, &mut n),
            EktStatus::Ok
        );
        assert_eq!(n, 1);
        assert_eq!(
            ekt_brain_name_count(br, EKT_NAME_ROLE, &mut n),
            EktStatus::Ok
        );
        assert_eq!(n, 3);
        let mut buf = [0 as std::ffi::c_char; 32];
        let mut len = 0usize;
        assert_eq!(
            ekt_brain_name(br, EKT_NAME_ROLE, 1, buf.as_mut_ptr(), buf.len(), &mut len),
            EktStatus::Ok
        );
        assert_eq!(CStr::from_ptr(buf.as_ptr()).to_str().unwrap(), "flanker");

        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 6, 0, 1, &mut th), EktStatus::Ok);
        let mut log: *mut EktReplay = ptr::null_mut();
        assert_eq!(
            ekt_replay_create(br, ad, 1 << 18, 6, &mut log),
            EktStatus::Ok
        );
        let mut rows: [EktSquadRow; 6] = std::mem::zeroed();
        for r in rows.iter_mut() {
            assert_eq!(ekt_squad_row_default(3, r), EktStatus::Ok);
        }
        assert_eq!(rows[0].role_id, EKT_NO_ID);
        assert_eq!(
            ekt_squad_row_default(3, ptr::null_mut()),
            EktStatus::NullPointer
        );
        // SAFETY: plain `#[repr(C)]` integers and floats.
        let mut cands: [EktNpcCandidates; 6] = std::mem::zeroed();
        for (i, c) in cands.iter_mut().enumerate() {
            c.npc_id = 10 + i as u32;
            c.last_verb_id = EKT_NO_ID;
            c.prev_verb_id = EKT_NO_ID;
            c.target_ids[0] = 77;
            c.target_mask = 1;
            c.target_scores[0] = 0.5;
            c.legal_count = 5;
            c.legal_verbs[..5].copy_from_slice(&[0, 1, 2, 3, 4]);
        }
        // Everyone is healthy and aggressive: all six would attack.
        let raw: Vec<f32> = (0..6)
            .flat_map(|i| {
                [
                    100.0,
                    1.0,
                    if i == 4 { 0.9 } else { 0.1 },
                    0.2 * i as f32,
                    0.0,
                ]
            })
            .collect();
        let mut live = [EktDecision::default(); 6];
        for d in live.iter_mut() {
            d.action_id = EKT_NO_ID;
            d.target_id = EKT_NO_ID;
        }
        for call in 0..4u64 {
            let mut fresh = live;
            let before = rows;
            let mut rep = EktThinkReport::default();
            assert_eq!(
                ekt_thinker_think_squad(
                    th,
                    br,
                    call,
                    ad,
                    view(&raw),
                    5,
                    cands.as_ptr(),
                    rows.as_mut_ptr(),
                    6,
                    fresh.as_mut_ptr(),
                    ptr::null_mut(),
                    0,
                    &mut rep
                ),
                EktStatus::Ok,
                "{}",
                last_error()
            );
            assert_eq!(rep.rows_processed, 6);
            assert_eq!(rows.iter().filter(|r| r.token_id == 0).count(), 2);
            assert_eq!(rows.iter().filter(|r| r.role_id == 0).count(), 1);
            assert_eq!(rows[4].role_id, 0, "the most leadership leads");
            assert_eq!(
                ekt_replay_record_squad(
                    log,
                    call,
                    view(&raw),
                    5,
                    cands.as_ptr(),
                    6,
                    live.as_ptr(),
                    fresh.as_ptr(),
                    before.as_ptr(),
                    rows.as_ptr(),
                    &rep
                ),
                EktStatus::Ok,
                "{}",
                last_error()
            );
            for (c, d) in cands.iter_mut().zip(&fresh) {
                c.last_verb_id = d.action_id;
            }
            live = fresh;
        }
        // squad_rows NULL is refused.
        let mut fresh = live;
        assert_eq!(
            ekt_thinker_think_squad(
                th,
                br,
                9,
                ad,
                view(&raw),
                5,
                cands.as_ptr(),
                ptr::null_mut(),
                6,
                fresh.as_mut_ptr(),
                ptr::null_mut(),
                0,
                ptr::null_mut()
            ),
            EktStatus::NullPointer
        );
        assert_eq!(ekt_replay_write(log, cpath.as_ptr()), EktStatus::Ok);
        let mut rr = EktReplayReport::default();
        assert_eq!(
            ekt_replay_check_file(cpath.as_ptr(), &mut rr),
            EktStatus::Ok
        );
        assert_eq!((rr.records, rr.mismatched_records), (4, 0));
        ekt_replay_destroy(log);
        ekt_thinker_destroy(th);
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(br);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn life_replay_through_c_abi() {
    use std::ffi::CString;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let brain_path =
        CString::new(root.join("examples/sample_role.brain").to_str().unwrap()).unwrap();
    let adapter_path =
        CString::new(root.join("examples/sample_role.adapter").to_str().unwrap()).unwrap();
    let dir = std::env::temp_dir().join(format!("ekt_ffi_life_replay_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let whole = CString::new(dir.join("life.ekreplay").to_str().unwrap()).unwrap();
    let last = CString::new(dir.join("last.ekreplay").to_str().unwrap()).unwrap();
    let trimmed = CString::new(dir.join("trimmed.ekreplay").to_str().unwrap()).unwrap();
    const N: usize = 4;
    // SAFETY: all pointers below reference live locals of the right size.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load_file(brain_path.as_ptr(), &mut br),
            EktStatus::Ok
        );
        let mut ad: *mut EktAdapter = ptr::null_mut();
        assert_eq!(
            ekt_adapter_load_file(adapter_path.as_ptr(), br, &mut ad),
            EktStatus::Ok
        );
        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(
            ekt_thinker_create(br, N as u32, 0, 1, &mut th),
            EktStatus::Ok
        );
        let mut life: *mut EktLife = ptr::null_mut();
        assert_eq!(ekt_life_create(16, &mut life), EktStatus::Ok);
        let mut log: *mut EktReplay = ptr::null_mut();
        assert_eq!(
            ekt_replay_create(br, ad, 1 << 20, N as u32, &mut log),
            EktStatus::Ok
        );
        let residents = [3u32, 9, 4, 12];
        // SAFETY: plain `#[repr(C)]` integers and floats.
        let mut cands: [EktNpcCandidates; N] = std::mem::zeroed();
        for (i, c) in cands.iter_mut().enumerate() {
            c.npc_id = 40 + i as u32;
            c.last_verb_id = EKT_NO_ID;
            c.goal_id = EKT_NO_ID;
            c.target_mask = 0b11;
            c.target_ids[..2].copy_from_slice(&[70, 80]);
            c.target_scores[..2].copy_from_slice(&[0.1, 0.9]);
            c.legal_count = 4;
            c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
        }
        let mut live = [EktDecision::default(); N];
        let mut before = [0u32; N * EKT_LIFE_ROW_WORDS];
        // Too small a buffer is refused before anything is written.
        assert_eq!(
            ekt_life_save_rows(life, residents.as_ptr(), N as u32, before.as_mut_ptr(), 10),
            EktStatus::CapacityExceeded
        );
        let bad = [99u32];
        assert_eq!(
            ekt_life_save_rows(life, bad.as_ptr(), 1, before.as_mut_ptr(), before.len()),
            EktStatus::InvalidArgument
        );
        assert_eq!(
            ekt_life_push_event_recorded(life, log, 99, 1),
            EktStatus::InvalidArgument
        );
        for pulse in 0..30u64 {
            if pulse % 4 == 1 {
                let r = residents[(pulse / 4) as usize % N];
                assert_eq!(
                    ekt_life_push_event_recorded(life, log, r, pulse as u32),
                    EktStatus::Ok
                );
            }
            if pulse == 17 {
                assert_eq!(ekt_life_clear_recorded(life, log, 9), EktStatus::Ok);
            }
            for (i, c) in cands.iter_mut().enumerate() {
                c.interrupt = u32::from((10..13).contains(&pulse) && i == 0);
            }
            let raw: Vec<f32> = (0..N * 5)
                .map(|i| ((i * 7 + pulse as usize * 13) % 50) as f32)
                .collect();
            assert_eq!(
                ekt_life_save_rows(
                    life,
                    residents.as_ptr(),
                    N as u32,
                    before.as_mut_ptr(),
                    before.len()
                ),
                EktStatus::Ok
            );
            let mut fresh = live;
            let mut rep = EktThinkReport::default();
            assert_eq!(
                ekt_thinker_think_life(
                    th,
                    br,
                    life,
                    residents.as_ptr(),
                    pulse,
                    500 + pulse,
                    ad,
                    view(&raw),
                    5,
                    cands.as_ptr(),
                    N as u32,
                    fresh.as_mut_ptr(),
                    ptr::null_mut(),
                    0,
                    &mut rep
                ),
                EktStatus::Ok,
                "{}",
                last_error()
            );
            let mut modes: [EktModeState; N] = std::mem::zeroed();
            let mut count = 0u32;
            assert_eq!(
                ekt_thinker_modes(th, modes.as_mut_ptr(), N as u32, &mut count),
                EktStatus::Ok
            );
            assert_eq!(
                ekt_replay_record_life(
                    log,
                    500 + pulse,
                    view(&raw),
                    5,
                    cands.as_ptr(),
                    N as u32,
                    live.as_ptr(),
                    fresh.as_ptr(),
                    &rep,
                    if pulse % 2 == 0 {
                        ptr::null()
                    } else {
                        modes.as_ptr()
                    },
                    pulse,
                    residents.as_ptr(),
                    before.as_ptr(),
                    life
                ),
                EktStatus::Ok,
                "{}",
                last_error()
            );
            live = fresh;
            for (c, d) in cands.iter_mut().zip(&live) {
                c.last_verb_id = d.action_id;
            }
        }
        // A NULL life_before is refused.
        let rep = EktThinkReport::default();
        assert_eq!(
            ekt_replay_record_life(
                log,
                0,
                view(&[0.0; N * 5]),
                5,
                cands.as_ptr(),
                N as u32,
                live.as_ptr(),
                live.as_ptr(),
                &rep,
                ptr::null(),
                0,
                residents.as_ptr(),
                ptr::null(),
                life
            ),
            EktStatus::NullPointer
        );
        let mut held = 0u64;
        assert_eq!(
            ekt_replay_state(log, &mut held, ptr::null_mut()),
            EktStatus::Ok
        );
        assert_eq!(held, 30);
        assert_eq!(ekt_replay_write(log, whole.as_ptr()), EktStatus::Ok);
        let bytes = std::fs::read(dir.join("life.ekreplay")).unwrap();
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 11);
        let mut rr = EktReplayReport::default();
        assert_eq!(
            ekt_replay_check_file(whole.as_ptr(), &mut rr),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!(
            (
                rr.records,
                rr.mismatched_records,
                rr.life_records,
                rr.first_mismatch_kind
            ),
            (30, 0, 30, EKT_REPLAY_MISMATCH_NONE),
            "{rr:?}"
        );
        assert_eq!(
            (rr.unrecorded_life_records, rr.first_unrecorded_life_record),
            (0, u32::MAX)
        );
        // The last 7 calls, written from the log and trimmed from the file,
        // are the same file and re-decide on their own.
        assert_eq!(ekt_replay_write_last(log, 7, last.as_ptr()), EktStatus::Ok);
        assert_eq!(
            ekt_replay_trim_file(whole.as_ptr(), 7, trimmed.as_ptr()),
            EktStatus::Ok
        );
        assert_eq!(
            std::fs::read(dir.join("last.ekreplay")).unwrap(),
            std::fs::read(dir.join("trimmed.ekreplay")).unwrap()
        );
        assert_eq!(ekt_replay_check_file(last.as_ptr(), &mut rr), EktStatus::Ok);
        assert_eq!(
            (rr.records, rr.mismatched_records, rr.dropped_before),
            (7, 0, 23)
        );
        let missing = CString::new(dir.join("none.ekreplay").to_str().unwrap()).unwrap();
        assert_eq!(
            ekt_replay_trim_file(missing.as_ptr(), 7, trimmed.as_ptr()),
            EktStatus::InvalidArgument
        );
        assert_eq!(
            ekt_replay_write_last(log, 7, ptr::null()),
            EktStatus::NullPointer
        );

        // An event pushed behind the log's back is named.
        assert_eq!(ekt_life_push_event(life, 3, 77), EktStatus::Ok);
        let raw = vec![1.0f32; N * 5];
        assert_eq!(
            ekt_life_save_rows(
                life,
                residents.as_ptr(),
                N as u32,
                before.as_mut_ptr(),
                before.len()
            ),
            EktStatus::Ok
        );
        let mut fresh = live;
        let mut rep = EktThinkReport::default();
        assert_eq!(
            ekt_thinker_think_life(
                th,
                br,
                life,
                residents.as_ptr(),
                30,
                530,
                ad,
                view(&raw),
                5,
                cands.as_ptr(),
                N as u32,
                fresh.as_mut_ptr(),
                ptr::null_mut(),
                0,
                &mut rep
            ),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_replay_record_life(
                log,
                530,
                view(&raw),
                5,
                cands.as_ptr(),
                N as u32,
                live.as_ptr(),
                fresh.as_ptr(),
                &rep,
                ptr::null(),
                30,
                residents.as_ptr(),
                before.as_ptr(),
                life
            ),
            EktStatus::Ok
        );
        assert_eq!(ekt_replay_write(log, whole.as_ptr()), EktStatus::Ok);
        assert_eq!(
            ekt_replay_check_file(whole.as_ptr(), &mut rr),
            EktStatus::Ok
        );
        assert_eq!(
            (
                rr.mismatched_records,
                rr.unrecorded_life_records,
                rr.first_unrecorded_life_record
            ),
            (0, 1, 30),
            "{rr:?}"
        );

        ekt_replay_destroy(log);
        ekt_life_destroy(life);
        ekt_thinker_destroy(th);
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(br);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Routines (brain format 17): a commander and two members on an order
/// board through `ekt_thinker_think_routine`, the routine replay record,
/// names and the chain lint.
#[test]
fn routines_through_c_abi() {
    use std::ffi::CString;

    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().unwrap().parent().unwrap();
    let brain_path =
        CString::new(root.join("examples/squad_orders.brain").to_str().unwrap()).unwrap();
    let adapter_path =
        CString::new(root.join("examples/squad_orders.adapter").to_str().unwrap()).unwrap();
    let villager_path = CString::new(
        root.join("examples/villager_schedule.brain")
            .to_str()
            .unwrap(),
    )
    .unwrap();
    let out_dir = std::env::temp_dir().join(format!("ekt-routine-{}", std::process::id()));
    std::fs::create_dir_all(&out_dir).unwrap();
    let replay_path = CString::new(out_dir.join("squad.ekreplay").to_str().unwrap()).unwrap();

    // SAFETY: driving the C ABI with valid local pointers.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load_file(brain_path.as_ptr(), &mut br),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        let mut ad: *mut EktAdapter = ptr::null_mut();
        assert_eq!(
            ekt_adapter_load_file(adapter_path.as_ptr(), br, &mut ad),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        let mut vb: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load_file(villager_path.as_ptr(), &mut vb),
            EktStatus::Ok
        );
        let mut n = 0u32;
        assert_eq!(
            ekt_brain_name_count(vb, EKT_NAME_NEED, &mut n),
            EktStatus::Ok
        );
        assert_eq!(n, 3);
        assert_eq!(
            ekt_brain_name_count(vb, EKT_NAME_BLOCK, &mut n),
            EktStatus::Ok
        );
        assert_eq!(n, 5);
        let mut buf = [0 as std::ffi::c_char; 32];
        assert_eq!(
            ekt_brain_name(
                vb,
                EKT_NAME_NEED,
                1,
                buf.as_mut_ptr(),
                buf.len(),
                ptr::null_mut()
            ),
            EktStatus::Ok
        );
        assert_eq!(CStr::from_ptr(buf.as_ptr()).to_str().unwrap(), "energy");
        assert_eq!(
            ekt_brain_name_count(br, EKT_NAME_NEED, &mut n),
            EktStatus::Ok
        );
        assert_eq!(n, 0);

        let fb = CString::new("fall_back").unwrap();
        let mut fb_code = 0u32;
        assert_eq!(ekt_order_code(fb.as_ptr(), &mut fb_code), EktStatus::Ok);
        assert_ne!(fb_code, EKT_NO_ORDER);

        // The chain lint: the squad brain reads every order it issues.
        let list = [br as *const EktBrain, vb as *const EktBrain];
        let mut count = 9u32;
        assert_eq!(
            ekt_lint_orders(
                list.as_ptr(),
                2,
                ptr::null_mut(),
                0,
                ptr::null_mut(),
                &mut count
            ),
            EktStatus::Ok
        );
        assert_eq!(count, 0);

        let mut board: *mut EktOrderBoard = ptr::null_mut();
        assert_eq!(
            ekt_order_board_create(0, &mut board),
            EktStatus::ShapeMismatch
        );
        assert_eq!(ekt_order_board_create(1, &mut board), EktStatus::Ok);
        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 3, 0, 1, &mut th), EktStatus::Ok);
        let mut log: *mut EktReplay = ptr::null_mut();
        assert_eq!(
            ekt_replay_create(br, ad, 1 << 20, 3, &mut log),
            EktStatus::Ok
        );

        let mut verbs = 0u32;
        assert_eq!(
            ekt_brain_name_count(br, EKT_NAME_VERB, &mut verbs),
            EktStatus::Ok
        );
        let mut cands: [EktNpcCandidates; 3] = std::mem::zeroed();
        let mut rows = [EktRoutineRow {
            needs: [1.0; EKT_MAX_NEEDS],
            group_id: 0,
            lead_group_id: 0,
            block_id: 0,
            order_code: 0,
            order_issuer: 0,
            order_ignored: 0,
            issued_code: 0,
            reserved: [0; 5],
        }; 3];
        for (i, (c, r)) in cands.iter_mut().zip(rows.iter_mut()).enumerate() {
            c.npc_id = 10 + i as u32;
            c.last_verb_id = EKT_NO_ID;
            c.prev_verb_id = EKT_NO_ID;
            // Members may not give orders.
            c.legal_count = if i == 0 { verbs } else { verbs - 2 };
            for v in 0..c.legal_count as usize {
                c.legal_verbs[v] = v as u32;
            }
            assert_eq!(ekt_routine_row_default(r), EktStatus::Ok);
            assert_eq!(r.group_id, EKT_NO_ID);
            r.needs = [1.0; EKT_MAX_NEEDS];
            if i == 0 {
                r.lead_group_id = 0;
            } else {
                r.group_id = 0;
            }
        }
        // fire, ours, enemy, cover: the commander sees a strong enemy.
        let raw = [
            0.0f32, 0.1, 1.0, 0.0, 0.0, 0.6, 0.4, 0.5, 0.0, 0.6, 0.4, 0.5,
        ];
        let mut live = [EktDecision::default(); 3];
        for pulse in 0..3u64 {
            let rows_in = rows;
            let mut board_in = [EktOrderSlot::default(); 1];
            let mut groups = 0u32;
            assert_eq!(
                ekt_order_board_slots(board, board_in.as_mut_ptr(), 1, &mut groups),
                EktStatus::Ok
            );
            assert_eq!(groups, 1);
            let mut fresh = live;
            let mut rep = EktThinkReport::default();
            assert_eq!(
                ekt_thinker_think_routine(
                    th,
                    br,
                    rows.as_mut_ptr(),
                    board,
                    pulse,
                    pulse,
                    ad,
                    EktTensorView {
                        data: raw.as_ptr(),
                        len: raw.len()
                    },
                    4,
                    cands.as_ptr(),
                    3,
                    fresh.as_mut_ptr(),
                    ptr::null_mut(),
                    0,
                    &mut rep,
                ),
                EktStatus::Ok,
                "{}",
                last_error()
            );
            assert_eq!(rep.rows_processed, 3);
            assert_eq!(
                ekt_replay_record_routine(
                    log,
                    pulse,
                    pulse,
                    EktTensorView {
                        data: raw.as_ptr(),
                        len: raw.len()
                    },
                    4,
                    cands.as_ptr(),
                    3,
                    live.as_ptr(),
                    fresh.as_ptr(),
                    &rep,
                    ptr::null(),
                    rows_in.as_ptr(),
                    rows.as_ptr(),
                    board_in.as_ptr(),
                    1,
                ),
                EktStatus::Ok,
                "{}",
                last_error()
            );
            if pulse == 0 {
                assert_eq!(rows[0].issued_code, fb_code);
                assert_eq!(rows[1].order_code, EKT_NO_ORDER);
            } else {
                assert_eq!(rows[1].order_code, fb_code);
                assert_eq!(rows[2].order_issuer, 10);
            }
            // Needs pass through: the squad brain declares none.
            assert_eq!(rows[1].needs, [1.0; EKT_MAX_NEEDS]);
            live = fresh;
        }
        let mut slot = EktOrderSlot::default();
        let mut n_slots = 0u32;
        assert_eq!(
            ekt_order_board_slots(board, &mut slot, 1, &mut n_slots),
            EktStatus::Ok
        );
        assert_eq!(
            (slot.order_code, slot.issuer, slot.priority),
            (fb_code, 10, 5)
        );
        // A routine row with a reserved word set fails that row only.
        rows[1].reserved[4] = 1;
        let mut fresh = live;
        let mut rep = EktThinkReport::default();
        assert_eq!(
            ekt_thinker_think_routine(
                th,
                br,
                rows.as_mut_ptr(),
                board,
                3,
                3,
                ad,
                EktTensorView {
                    data: raw.as_ptr(),
                    len: raw.len()
                },
                4,
                cands.as_ptr(),
                3,
                fresh.as_mut_ptr(),
                ptr::null_mut(),
                0,
                &mut rep,
            ),
            EktStatus::Ok
        );
        assert_eq!(rep.rows_failed, 1);
        assert_eq!(
            ekt_thinker_think_routine(
                th,
                br,
                ptr::null_mut(),
                board,
                3,
                3,
                ad,
                EktTensorView {
                    data: raw.as_ptr(),
                    len: raw.len()
                },
                4,
                cands.as_ptr(),
                3,
                fresh.as_mut_ptr(),
                ptr::null_mut(),
                0,
                &mut rep,
            ),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_order_board_set(board, 0, &EktOrderSlot::default()),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_order_board_set(board, 1, &slot),
            EktStatus::InvalidArgument
        );
        assert_eq!(ekt_order_board_clear(board), EktStatus::Ok);

        assert_eq!(ekt_replay_write(log, replay_path.as_ptr()), EktStatus::Ok);
        let mut check = EktReplayReport::default();
        assert_eq!(
            ekt_replay_check_file(replay_path.as_ptr(), &mut check),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        assert_eq!((check.records, check.mismatched_records), (3, 0));

        ekt_replay_destroy(log);
        ekt_thinker_destroy(th);
        ekt_order_board_destroy(board);
        ekt_order_board_destroy(ptr::null_mut());
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(vb);
        ekt_brain_destroy(br);
    }
    let _ = std::fs::remove_dir_all(&out_dir);
}

/// The bounded planner through the C ABI: facts in through
/// `ekt_life_set_facts`, the plan out through `ekt_life_info` /
/// `ekt_life_plan_info`, the node budget and report on the thinker, and the
/// plan explained as text.
#[test]
fn planner_through_c_abi() {
    use std::ffi::CString;

    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent().unwrap().parent().unwrap();
    let brain_path = CString::new(
        root.join("examples/companion_planner.brain")
            .to_str()
            .unwrap(),
    )
    .unwrap();
    // SAFETY: driving the C ABI with valid local pointers.
    unsafe {
        let mut br: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load_file(brain_path.as_ptr(), &mut br),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        let mut n = 0u32;
        assert_eq!(
            ekt_brain_name_count(br, EKT_NAME_FACT, &mut n),
            EktStatus::Ok
        );
        assert_eq!(n, 4);
        let mut buf = [0 as std::ffi::c_char; 64];
        assert_eq!(
            ekt_brain_name(
                br,
                EKT_NAME_FACT,
                0,
                buf.as_mut_ptr(),
                buf.len(),
                ptr::null_mut()
            ),
            EktStatus::Ok
        );
        assert_eq!(CStr::from_ptr(buf.as_ptr()).to_str().unwrap(), "door_open");
        let mut verbs = 0u32;
        assert_eq!(
            ekt_brain_name_count(br, EKT_NAME_VERB, &mut verbs),
            EktStatus::Ok
        );

        let mut th: *mut EktThinker = ptr::null_mut();
        assert_eq!(ekt_thinker_create(br, 2, 2, 1, &mut th), EktStatus::Ok);
        let mut life: *mut EktLife = ptr::null_mut();
        assert_eq!(ekt_life_create(2, &mut life), EktStatus::Ok);
        // Resident 1: the door is already open.
        assert_eq!(ekt_life_set_facts(life, 1, 1), EktStatus::Ok);
        assert_eq!(
            ekt_life_set_facts(life, 9, 1),
            EktStatus::InvalidArgument,
            "{}",
            last_error()
        );
        let mut cands: [EktNpcCandidates; 2] = std::mem::zeroed();
        for (i, c) in cands.iter_mut().enumerate() {
            c.npc_id = i as u32 + 1;
            c.last_verb_id = EKT_NO_ID;
            c.prev_verb_id = EKT_NO_ID;
            c.legal_count = verbs;
            for (v, slot) in c.legal_verbs[..verbs as usize].iter_mut().enumerate() {
                *slot = v as u32;
            }
        }
        let raw = [1.0f32, 4.0, 10.0, 6.0, 1.0, 4.0, 10.0, 6.0];
        let residents = [0u32, 1];
        let mut d = [EktDecision::default(); 2];
        let mut rep = EktThinkReport::default();
        assert_eq!(
            ekt_thinker_set_planner_budget(ptr::null_mut(), 1),
            EktStatus::NullPointer
        );
        assert_eq!(ekt_thinker_set_planner_budget(th, 0), EktStatus::Ok);
        assert_eq!(
            ekt_thinker_think_life(
                th,
                br,
                life,
                residents.as_ptr(),
                0,
                0,
                ptr::null(),
                EktTensorView {
                    data: raw.as_ptr(),
                    len: raw.len()
                },
                4,
                cands.as_ptr(),
                2,
                d.as_mut_ptr(),
                ptr::null_mut(),
                0,
                &mut rep
            ),
            EktStatus::Ok,
            "{}",
            last_error()
        );
        let mut pr = EktPlannerReport::default();
        assert_eq!(ekt_thinker_planner_report(th, &mut pr), EktStatus::Ok);
        assert_eq!(pr.plans_made, 2);
        assert!(pr.nodes_expanded > 0);
        let mut info = EktResidentInfo::default();
        assert_eq!(ekt_life_info(life, 0, &mut info), EktStatus::Ok);
        assert_eq!(&info.plan[..5], &[1, 2, 3, 4, EKT_NO_ID]);
        assert_eq!(d[0].action_id, 1, "open_door first");
        assert_eq!(ekt_life_info(life, 1, &mut info), EktStatus::Ok);
        assert_eq!(&info.plan[..4], &[2, 3, 4, EKT_NO_ID]);
        let mut pi = EktLifePlanInfo::default();
        assert_eq!(ekt_life_plan_info(life, 1, &mut pi), EktStatus::Ok);
        assert_eq!(pi.status, EKT_PLANNER_READY);
        assert_eq!(pi.why, EKT_PLANNER_WHY_GOAL_SET);
        assert_eq!((pi.facts, pi.plan_facts), (1, 1));
        assert_eq!(
            ekt_life_plan_info(life, 1, ptr::null_mut()),
            EktStatus::NullPointer
        );
        let mut len = 0usize;
        assert_eq!(
            ekt_life_explain_plan(br, life, 0, ptr::null_mut(), 0, &mut len),
            EktStatus::Ok
        );
        let mut text = vec![0 as std::ffi::c_char; len + 1];
        assert_eq!(
            ekt_life_explain_plan(br, life, 0, text.as_mut_ptr(), text.len(), ptr::null_mut()),
            EktStatus::Ok
        );
        let text = CStr::from_ptr(text.as_ptr()).to_str().unwrap().to_owned();
        assert!(
            text.contains("open_door -> fetch_medkit -> regroup -> heal_player"),
            "{text}"
        );
        // A budget too small for one search defers what must plan again.
        assert_eq!(ekt_life_set_facts(life, 0, 2), EktStatus::Ok);
        assert_eq!(ekt_life_set_facts(life, 1, 2), EktStatus::Ok);
        assert_eq!(ekt_thinker_set_planner_budget(th, 1), EktStatus::Ok);
        assert_eq!(
            ekt_thinker_think_life(
                th,
                br,
                life,
                residents.as_ptr(),
                1,
                1,
                ptr::null(),
                EktTensorView {
                    data: raw.as_ptr(),
                    len: raw.len()
                },
                4,
                cands.as_ptr(),
                2,
                d.as_mut_ptr(),
                ptr::null_mut(),
                0,
                &mut rep
            ),
            EktStatus::Ok
        );
        assert_eq!(ekt_thinker_planner_report(th, &mut pr), EktStatus::Ok);
        // Resident 0's plan expected no medkit yet: it must plan again, and
        // is deferred. Resident 1's fetch_medkit is done (its effects hold);
        // the shut door is read by no remaining step: no new plan needed.
        assert_eq!(
            (pr.plans_deferred, pr.node_budget, pr.nodes_expanded),
            (1, 1, 0)
        );
        assert_eq!(ekt_life_info(life, 1, &mut info), EktStatus::Ok);
        assert_eq!(info.plan_step, 1);
        assert_eq!(ekt_life_plan_info(life, 0, &mut pi), EktStatus::Ok);
        assert_eq!(pi.status, EKT_PLANNER_PENDING);
        assert_eq!(pi.why, EKT_PLANNER_WHY_FACT_CHANGED);
        ekt_life_destroy(life);
        ekt_thinker_destroy(th);
        ekt_brain_destroy(br);
    }
}

/// Every create call that sizes storage from a caller's number answers a
/// size the process cannot allocate with a status (`CAPACITY_EXCEEDED`,
/// or `SHAPE_MISMATCH` / `INVALID_ARGUMENT` where a documented bound is
/// broken), never an allocation-failure abort or a panic, and leaves
/// `*out` NULL (round-3 tester: `ekt_sync_open` aborted for 64 GiB).
#[test]
fn every_caller_sized_allocation_fails_with_a_status() {
    let text = include_str!("../../../examples/sample_role.brain");
    let mut br = ptr::null_mut();
    let mut ad = ptr::null_mut();
    let at = include_str!("../../../examples/sample_role.adapter");
    // SAFETY: valid buffers and out-pointers.
    unsafe {
        assert_eq!(
            ekt_brain_load(text.as_ptr(), text.len(), &mut br),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_adapter_load_text(at.as_ptr().cast(), at.len(), br, &mut ad),
            EktStatus::Ok
        );
    }
    let refused = |what: &str, s: EktStatus, out_null: bool| {
        assert!(
            matches!(
                s,
                EktStatus::CapacityExceeded | EktStatus::ShapeMismatch | EktStatus::InvalidArgument
            ),
            "{what}: {s:?} ({})",
            last_error()
        );
        assert!(out_null, "{what}: *out not NULL");
    };
    // SAFETY: live handles; every out-pointer a live local.
    unsafe {
        for (b, t, n) in [(u32::MAX, 0, 1), (64, u32::MAX, 1), (64, 0, u32::MAX)] {
            let mut th = ptr::null_mut();
            let s = ekt_thinker_create(br, b, t, n, &mut th);
            if s == EktStatus::Ok {
                // A thread count is clamped, not allocated per value.
                assert_eq!((b, t), (64, 0), "thinker {b} {t} {n}");
                ekt_thinker_destroy(th);
            } else {
                refused(&format!("thinker {b} {t} {n}"), s, th.is_null());
            }
        }
        let mut l = ptr::null_mut();
        refused("life", ekt_life_create(u32::MAX, &mut l), l.is_null());
        // A round-robin crowd stores no per-NPC state: any population opens.
        let mut c = ptr::null_mut();
        assert_eq!(ekt_crowd_create(u32::MAX, &mut c), EktStatus::Ok);
        ekt_crowd_destroy(c);
        // (A priority crowd's per-NPC arrays are fallible allocations; a
        // population of UINT32_MAX is not probed here because an
        // overcommitting OS may grant it and then page it all in.)
        // `max_rows` is clamped to the population.
        let mut c = ptr::null_mut();
        assert_eq!(
            ekt_crowd_create_prioritized(8, u32::MAX, 5, &mut c),
            EktStatus::Ok
        );
        ekt_crowd_destroy(c);
        let mut c = ptr::null_mut();
        refused(
            "prioritized crowd stride",
            ekt_crowd_create_prioritized(8, 8, usize::MAX, &mut c),
            c.is_null(),
        );
        let mut sq = ptr::null_mut();
        refused("squads", ekt_squads_create(u32::MAX, &mut sq), sq.is_null());
        for (cap, rows) in [(usize::MAX, 64), (1 << 20, u32::MAX)] {
            let mut r = ptr::null_mut();
            refused(
                &format!("replay {cap} {rows}"),
                ekt_replay_create(br, ad, cap, rows, &mut r),
                r.is_null(),
            );
        }
        let mut tr = ptr::null_mut();
        refused(
            "train",
            ekt_train_create(br, usize::MAX, &mut tr),
            tr.is_null(),
        );
        let mut cfg = std::mem::zeroed();
        assert_eq!(ekt_memory_config_default(&mut cfg), EktStatus::Ok);
        let mut m = ptr::null_mut();
        refused(
            "memory",
            ekt_memory_create(&cfg, u32::MAX, &mut m),
            m.is_null(),
        );
        let mut ob = ptr::null_mut();
        refused(
            "order board",
            ekt_order_board_create(u32::MAX, &mut ob),
            ob.is_null(),
        );
        for cap in [1u64 << 40, u64::MAX] {
            let mut sl = ptr::null_mut();
            refused(
                &format!("sync {cap}"),
                ekt_sync_open(cap, 0, 0, &mut sl),
                sl.is_null(),
            );
        }
        ekt_adapter_destroy(ad);
        ekt_brain_destroy(br);
    }
}
