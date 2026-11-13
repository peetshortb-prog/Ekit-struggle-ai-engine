//! `ekt_replay_write`, `ekt_replay_write_last` and `ekt_replay_write_memory`
//! with an allocator that refuses every large request (review round 4,
//! runtime engineer m3: a game allocator with 64 KiB left made the process
//! abort): each returns `EKT_STATUS_CAPACITY_EXCEEDED` with a message and
//! leaves the file alone, and writes the file once there is room.
//!
//! The library's own allocator (`alloc-hooks`, on by default) forwards to
//! the game's, which a Rust test cannot install (its runtime allocates
//! before `main`); without the feature this binary installs the refusing
//! allocator itself, in front of the same code. `cargo test -p ekit-ffi
//! --no-default-features` (what CI runs for the C ABI) runs it.

#![allow(deprecated)]

#[cfg(not(feature = "alloc-hooks"))]
mod refusing {
    use std::ffi::CString;
    use std::ptr;

    use ekt::*;

    const LIMIT: usize = 256 << 10;

    thread_local! {
        static REFUSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    fn refused(size: usize) -> bool {
        size > LIMIT && REFUSE.try_with(|r| r.get()).unwrap_or(false)
    }

    struct Refusing;

    // SAFETY: forwards to the system allocator, or returns NULL (a refusal
    // is part of the GlobalAlloc contract).
    unsafe impl std::alloc::GlobalAlloc for Refusing {
        unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
            if refused(l.size()) {
                return ptr::null_mut();
            }
            // SAFETY: forwarded GlobalAlloc contract.
            unsafe { std::alloc::System.alloc(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
            // SAFETY: forwarded GlobalAlloc contract.
            unsafe { std::alloc::System.dealloc(p, l) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
            if refused(n) {
                return ptr::null_mut();
            }
            // SAFETY: forwarded GlobalAlloc contract.
            unsafe { std::alloc::System.realloc(p, l, n) }
        }
    }

    #[global_allocator]
    static GLOBAL: Refusing = Refusing;

    fn refusing<T>(f: impl FnOnce() -> T) -> T {
        REFUSE.with(|r| r.set(true));
        let out = f();
        REFUSE.with(|r| r.set(false));
        out
    }

    fn last_error() -> String {
        let mut buf = vec![0u8; 512];
        // SAFETY: valid buffer of its length.
        let n = unsafe { ekt_last_error_message(buf.as_mut_ptr().cast(), buf.len()) };
        buf.truncate(n.min(buf.len() - 1));
        String::from_utf8_lossy(&buf).into_owned()
    }

    #[test]
    fn a_refused_allocation_is_a_status_not_an_abort() {
        const N: usize = 2_000;
        let brain = include_str!("../../../examples/sample_role.brain");
        let adapter = include_str!("../../../examples/sample_role.adapter");
        let dir = std::env::temp_dir().join(format!("ekt-ffi-write-alloc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("refused.ekreplay");
        std::fs::write(&path, b"untouched").unwrap();
        let cpath = CString::new(path.to_str().unwrap()).unwrap();
        // SAFETY: valid buffers and handles throughout; each destroyed once.
        unsafe {
            let mut br: *mut EktBrain = ptr::null_mut();
            assert_eq!(
                ekt_brain_load(brain.as_ptr(), brain.len(), &mut br),
                EktStatus::Ok
            );
            let mut ad: *mut EktAdapter = ptr::null_mut();
            assert_eq!(
                ekt_adapter_load_text(adapter.as_ptr().cast(), adapter.len(), br, &mut ad),
                EktStatus::Ok
            );
            let mut th: *mut EktThinker = ptr::null_mut();
            assert_eq!(
                ekt_thinker_create(br, N as u32, 0, 1, &mut th),
                EktStatus::Ok
            );
            let mut log: *mut EktReplay = ptr::null_mut();
            assert_eq!(
                ekt_replay_create(br, ad, 64 << 20, N as u32, &mut log),
                EktStatus::Ok
            );
            let mut cands: Vec<EktNpcCandidates> = vec![std::mem::zeroed(); N];
            for (i, c) in cands.iter_mut().enumerate() {
                c.npc_id = i as u32;
                c.last_verb_id = EKT_NO_ID;
                c.legal_count = 4;
                c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
            }
            let mut live = vec![EktDecision::default(); N];
            for call in 0..4u64 {
                let raw: Vec<f32> = (0..N * 5)
                    .map(|i| ((i * 7 + call as usize * 13) % 50) as f32)
                    .collect();
                let view = EktTensorView {
                    data: raw.as_ptr(),
                    len: raw.len(),
                };
                let mut fresh = live.clone();
                let mut rep = EktThinkReport::default();
                assert_eq!(
                    ekt_thinker_think_cpu(
                        th,
                        br,
                        1 + call,
                        ad,
                        view,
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
                    ekt_replay_record(
                        log,
                        1 + call,
                        view,
                        5,
                        cands.as_ptr(),
                        N as u32,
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
            // A record is 2.4 MB; nothing over 256 KiB is granted.
            let mut len = 0usize;
            for (what, st) in [
                ("write", refusing(|| ekt_replay_write(log, cpath.as_ptr()))),
                (
                    "write_last",
                    refusing(|| ekt_replay_write_last(log, 2, cpath.as_ptr())),
                ),
                (
                    "write_memory",
                    refusing(|| ekt_replay_write_memory(log, ptr::null_mut(), 0, &mut len)),
                ),
            ] {
                assert_eq!(st, EktStatus::CapacityExceeded, "{what}");
                let msg = last_error();
                assert!(msg.contains("memory"), "{what}: {msg}");
            }
            assert_eq!(std::fs::read(&path).unwrap(), b"untouched");
            // With room: written, and it checks.
            assert_eq!(
                ekt_replay_write(log, cpath.as_ptr()),
                EktStatus::Ok,
                "{}",
                last_error()
            );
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
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
