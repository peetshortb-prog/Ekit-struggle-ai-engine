//! Drives the C ABI from Rust exactly as a C caller would.

use std::ffi::CStr;
use std::ptr;

use uae_ffi::*;

fn last_error() -> String {
    let mut buf = [0 as std::ffi::c_char; 256];
    // SAFETY: buf is valid for 256 bytes.
    unsafe { uae_last_error_message(buf.as_mut_ptr(), buf.len()) };
    // SAFETY: the function always NUL-terminates when buf_len > 0.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

#[test]
fn null_and_bad_arguments_are_reported() {
    // SAFETY: deliberately passing NULL / bogus values, which the API must reject.
    unsafe {
        assert_eq!(
            uae_engine_create(ptr::null(), ptr::null_mut()),
            UaeStatus::NullPointer
        );
        assert_eq!(
            uae_graph_input(ptr::null_mut(), ptr::null(), 0, ptr::null_mut()),
            UaeStatus::NullPointer
        );
        uae_engine_destroy(ptr::null_mut());
        uae_graph_destroy(ptr::null_mut());
        uae_plan_destroy(ptr::null_mut());

        let mut g = ptr::null_mut();
        assert_eq!(uae_graph_create(&mut g), UaeStatus::Ok);
        let dims = [2u32, 3];
        let mut a = 0u32;
        assert_eq!(
            uae_graph_input(g, dims.as_ptr(), 5, &mut a),
            UaeStatus::ShapeMismatch
        );
        assert_eq!(uae_graph_input(g, dims.as_ptr(), 2, &mut a), UaeStatus::Ok);
        let mut v = 0u32;
        assert_eq!(
            uae_graph_op(g, 99, a, a, &mut v),
            UaeStatus::InvalidArgument
        );
        assert!(last_error().contains("unknown op"));
        assert_eq!(
            uae_graph_op(g, UaeOp::Matmul as u32, a, a, &mut v),
            UaeStatus::ShapeMismatch
        );
        assert_eq!(uae_graph_mark_output(g, 1234), UaeStatus::InvalidArgument);
        uae_graph_destroy(g);

        let s = CStr::from_ptr(uae_status_str(12345));
        assert_eq!(s.to_str().unwrap(), "unknown status");
        assert_eq!(uae_abi_version(), UAE_ABI_VERSION);
    }
}

#[test]
fn end_to_end_through_c_abi() {
    // SAFETY: all pointers below reference live locals of the right size.
    unsafe {
        let mut cfg = std::mem::zeroed::<UaeRingConfig>();
        assert_eq!(uae_ring_config_default(&mut cfg), UaeStatus::Ok);
        let mut eng = ptr::null_mut();
        match uae_engine_create(&cfg, &mut eng) {
            UaeStatus::Ok => {}
            UaeStatus::NoAdapter => {
                if std::env::var("UAE_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("UAE_REQUIRE_GPU=1 but no adapter: {}", last_error());
                }
                eprintln!("SKIP: no GPU adapter ({})", last_error());
                assert!(eng.is_null());
                return;
            }
            s => panic!("engine create failed: {s:?} {}", last_error()),
        }
        let mut before = 0u64;
        assert_eq!(uae_engine_buffer_creations(eng, &mut before), UaeStatus::Ok);

        // y = (a @ b) + c
        let mut g = ptr::null_mut();
        assert_eq!(uae_graph_create(&mut g), UaeStatus::Ok);
        let (mut a, mut b, mut c, mut ab, mut y) = (0, 0, 0, 0, 0);
        assert_eq!(
            uae_graph_input(g, [2u32, 3].as_ptr(), 2, &mut a),
            UaeStatus::Ok
        );
        assert_eq!(
            uae_graph_input(g, [3u32, 2].as_ptr(), 2, &mut b),
            UaeStatus::Ok
        );
        assert_eq!(
            uae_graph_input(g, [2u32, 2].as_ptr(), 2, &mut c),
            UaeStatus::Ok
        );
        assert_eq!(
            uae_graph_op(g, UaeOp::Matmul as u32, a, b, &mut ab),
            UaeStatus::Ok
        );
        assert_eq!(
            uae_graph_op(g, UaeOp::Add as u32, ab, c, &mut y),
            UaeStatus::Ok
        );
        assert_eq!(uae_graph_mark_output(g, y), UaeStatus::Ok);
        let mut plan = ptr::null_mut();
        assert_eq!(uae_plan_create(eng, g, &mut plan), UaeStatus::Ok);
        uae_graph_destroy(g); // plan owns a copy

        let av = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let bv = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
        let cv = [1.0f32, 1.0, 1.0, 1.0];
        let mut out = [0.0f32; 4];
        let ins = [
            UaeTensorView {
                data: av.as_ptr(),
                len: 6,
            },
            UaeTensorView {
                data: bv.as_ptr(),
                len: 6,
            },
            UaeTensorView {
                data: cv.as_ptr(),
                len: 4,
            },
        ];
        let outs = [UaeTensorViewMut {
            data: out.as_mut_ptr(),
            len: 4,
        }];
        for _ in 0..50 {
            assert_eq!(
                uae_plan_run(eng, plan, ins.as_ptr(), 3, outs.as_ptr(), 1),
                UaeStatus::Ok,
                "{}",
                last_error()
            );
        }
        assert_eq!(out, [59.0, 65.0, 140.0, 155.0]);

        // Wrong length and aliasing output are rejected.
        let short = [UaeTensorViewMut {
            data: out.as_mut_ptr(),
            len: 3,
        }];
        assert_eq!(
            uae_plan_run(eng, plan, ins.as_ptr(), 3, short.as_ptr(), 1),
            UaeStatus::ShapeMismatch
        );
        let alias = [UaeTensorViewMut {
            data: cv.as_ptr() as *mut f32,
            len: 4,
        }];
        assert_eq!(
            uae_plan_run(eng, plan, ins.as_ptr(), 3, alias.as_ptr(), 1),
            UaeStatus::InvalidArgument
        );
        assert!(last_error().contains("overlaps"));

        let mut after = 0u64;
        assert_eq!(uae_engine_buffer_creations(eng, &mut after), UaeStatus::Ok);
        assert_eq!(before, after, "buffers created while running");

        uae_plan_destroy(plan);
        uae_engine_destroy(eng);
    }
}
