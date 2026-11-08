//! Console hooks through the C ABI (docs/consoles.md): caught panics print
//! nothing and reach the log sink, the memory variants of the path calls
//! give the same bytes as the files, the game's clock is the one read, and
//! every entry point stops panics at the boundary.
//!
//! (Allocation counting is `tests/alloc_hooks.rs`: it needs a process to
//! itself.)

// The deprecated think calls are still part of the ABI and tested.
#![allow(deprecated)]

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use ekt::*;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn view(v: &[f32]) -> EktTensorView {
    EktTensorView {
        data: v.as_ptr(),
        len: v.len(),
    }
}

/// Tests that set the process-wide log sink or clock run one at a time.
static GLOBAL: Mutex<()> = Mutex::new(());

fn global() -> std::sync::MutexGuard<'static, ()> {
    GLOBAL.lock().unwrap_or_else(|p| p.into_inner())
}

static LINES: Mutex<Vec<(u32, String)>> = Mutex::new(Vec::new());

unsafe extern "C" fn keep_line(level: u32, msg: *const c_char, user: *mut c_void) {
    assert_eq!(user as usize, 0xC0FFEE);
    // SAFETY: the library passes a NUL-terminated string valid for the call.
    let s = unsafe { CStr::from_ptr(msg) }
        .to_string_lossy()
        .into_owned();
    LINES.lock().unwrap().push((level, s));
}

#[test]
fn a_caught_panic_prints_nothing_and_goes_to_the_log_sink() {
    if std::env::var_os("EKT_PANIC_CHILD").is_some() {
        // The child: no sink set, so the panic must leave no trace on stderr.
        assert_eq!(test_support_panic_at_boundary(), EktStatus::Panic);
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a_caught_panic_prints_nothing_and_goes_to_the_log_sink",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("EKT_PANIC_CHILD", "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "child failed: {stderr}");
    assert!(
        !stderr.contains("panic"),
        "a caught panic printed to stderr: {stderr}"
    );

    let _g = global();
    LINES.lock().unwrap().clear();
    // SAFETY: a valid callback; the user pointer is only compared.
    unsafe { ekt_set_log_callback(Some(keep_line), 0xC0FFEE as *mut c_void) };
    assert_eq!(test_support_panic_at_boundary(), EktStatus::Panic);
    // SAFETY: NULL unsets.
    unsafe { ekt_set_log_callback(None, ptr::null_mut()) };
    let lines = LINES.lock().unwrap().clone();
    assert!(
        lines
            .iter()
            .any(|(l, m)| *l == EKT_LOG_ERROR && m.contains("test_support_panic_at_boundary")),
        "{lines:?}"
    );
    // A panic outside the library still reaches the host's hook (libtest's).
    let r = std::panic::catch_unwind(|| panic!("host panic"));
    assert!(r.is_err());
}

#[test]
fn the_log_level_filters_messages() {
    let _g = global();
    LINES.lock().unwrap().clear();
    // SAFETY: valid callback and arguments.
    unsafe {
        ekt_set_log_callback(Some(keep_line), 0xC0FFEE as *mut c_void);
        ekt_set_log_level(EKT_LOG_WARN);
        let mut b: *mut EktBrain = ptr::null_mut();
        assert_eq!(
            ekt_brain_load(b"nope".as_ptr(), 4, &mut b),
            EktStatus::InvalidArgument
        );
        assert!(LINES.lock().unwrap().is_empty(), "debug lines filtered");
        ekt_set_log_level(EKT_LOG_DEBUG);
        assert_eq!(
            ekt_brain_load(b"nope".as_ptr(), 4, &mut b),
            EktStatus::InvalidArgument
        );
        ekt_set_log_level(99); // clamps to TRACE
        ekt_set_log_level(EKT_LOG_WARN);
        ekt_set_log_callback(None, ptr::null_mut());
        assert_eq!(
            ekt_brain_load(b"nope".as_ptr(), 4, &mut b),
            EktStatus::InvalidArgument
        );
    }
    let lines = LINES.lock().unwrap().clone();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert_eq!(lines[0].0, EKT_LOG_DEBUG);
}

static NOW: AtomicU64 = AtomicU64::new(0);

unsafe extern "C" fn fake_clock(user: *mut c_void) -> u64 {
    assert!(user.is_null());
    NOW.fetch_add(1_000, Ordering::Relaxed)
}

struct Loaded {
    br: *mut EktBrain,
    ad: *mut EktAdapter,
}

impl Loaded {
    fn new() -> Self {
        let brain = std::fs::read(root().join("examples/sample_role.brain")).unwrap();
        let adapter = std::fs::read(root().join("examples/sample_role.adapter")).unwrap();
        let (mut br, mut ad) = (ptr::null_mut(), ptr::null_mut());
        // SAFETY: live buffers and outputs.
        unsafe {
            assert_eq!(
                ekt_brain_load(brain.as_ptr(), brain.len(), &mut br),
                EktStatus::Ok
            );
            assert_eq!(
                ekt_adapter_load_text(adapter.as_ptr().cast(), adapter.len(), br, &mut ad),
                EktStatus::Ok
            );
        }
        Self { br, ad }
    }
}

impl Drop for Loaded {
    fn drop(&mut self) {
        // SAFETY: live handles, destroyed once.
        unsafe {
            ekt_adapter_destroy(self.ad);
            ekt_brain_destroy(self.br);
        }
    }
}

fn cands(n: usize) -> Vec<EktNpcCandidates> {
    (0..n)
        .map(|i| {
            // SAFETY: plain `#[repr(C)]` integers and floats.
            let mut c: EktNpcCandidates = unsafe { std::mem::zeroed() };
            c.npc_id = i as u32;
            c.last_verb_id = EKT_NO_ID;
            c.prev_verb_id = EKT_NO_ID;
            c.target_mask = 1;
            c.target_scores[0] = 0.5;
            c.legal_count = 4;
            c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
            c
        })
        .collect()
}

#[test]
fn the_game_clock_times_think_calls() {
    let _g = global();
    let l = Loaded::new();
    let c = cands(4);
    let raw: Vec<f32> = (0..20).map(|i| (i % 9) as f32).collect();
    // SAFETY: live handles and buffers.
    unsafe {
        let mut th = ptr::null_mut();
        assert_eq!(ekt_thinker_create(l.br, 4, 0, 1, &mut th), EktStatus::Ok);
        ekt_set_clock(Some(fake_clock), ptr::null_mut());
        let mut out = [EktDecision::default(); 4];
        let mut rep = EktThinkReport::default();
        assert_eq!(
            ekt_thinker_think_cpu(
                th,
                l.br,
                1,
                l.ad,
                view(&raw),
                5,
                c.as_ptr(),
                4,
                out.as_mut_ptr(),
                ptr::null_mut(),
                0,
                &mut rep
            ),
            EktStatus::Ok
        );
        ekt_set_clock(None, ptr::null_mut());
        // Read once at the start, once at the end: one tick of 1000 ns.
        assert_eq!(rep.measured_cpu_ns, 1_000);
        ekt_thinker_destroy(th);
    }
}

/// A replay recorded through the C ABI, as a file and in memory.
#[test]
fn memory_variants_match_the_files() {
    let _g = global();
    let l = Loaded::new();
    let dir = std::env::temp_dir().join(format!("ekt_console_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let c = cands(8);
    // SAFETY: live handles and buffers throughout.
    unsafe {
        // ---- replay
        let mut th = ptr::null_mut();
        assert_eq!(ekt_thinker_create(l.br, 8, 0, 1, &mut th), EktStatus::Ok);
        let mut log = ptr::null_mut();
        assert_eq!(
            ekt_replay_create(l.br, l.ad, 1 << 16, 8, &mut log),
            EktStatus::Ok
        );
        let mut live = [EktDecision::default(); 8];
        for call in 0..4u64 {
            let raw: Vec<f32> = (0..40)
                .map(|i| ((i * 3 + call as usize) % 40) as f32)
                .collect();
            let mut fresh = live;
            let mut rep = EktThinkReport::default();
            assert_eq!(
                ekt_thinker_think_cpu(
                    th,
                    l.br,
                    call,
                    l.ad,
                    view(&raw),
                    5,
                    c.as_ptr(),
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
                    call,
                    view(&raw),
                    5,
                    c.as_ptr(),
                    8,
                    live.as_ptr(),
                    fresh.as_ptr(),
                    &rep
                ),
                EktStatus::Ok
            );
            live = fresh;
        }
        let path = dir.join("log.ekreplay");
        let cpath = CString::new(path.to_str().unwrap()).unwrap();
        assert_eq!(ekt_replay_write(log, cpath.as_ptr()), EktStatus::Ok);
        let file = std::fs::read(&path).unwrap();

        let mut need = 0usize;
        assert_eq!(
            ekt_replay_write_memory(log, ptr::null_mut(), 0, &mut need),
            EktStatus::CapacityExceeded
        );
        assert_eq!(need, file.len());
        let mut small = vec![0xAAu8; need - 1];
        assert_eq!(
            ekt_replay_write_memory(log, small.as_mut_ptr(), small.len(), &mut need),
            EktStatus::CapacityExceeded
        );
        assert!(
            small.iter().all(|&b| b == 0xAA),
            "nothing written when short"
        );
        let mut mem = vec![0u8; need + 16];
        let mut got = 0usize;
        assert_eq!(
            ekt_replay_write_memory(log, mem.as_mut_ptr(), mem.len(), &mut got),
            EktStatus::Ok
        );
        assert_eq!(
            &mem[..got],
            &file[..],
            "the memory image is the file, byte for byte"
        );

        let mut rr = EktReplayReport::default();
        let (mut d_mem, mut d_file) = (0u64, 1u64);
        assert_eq!(
            ekt_replay_check_memory(mem.as_ptr(), got, &mut rr, &mut d_mem),
            EktStatus::Ok
        );
        assert_eq!((rr.records, rr.rows, rr.mismatched_records), (4, 32, 0));
        let mut rf = EktReplayReport::default();
        assert_eq!(
            ekt_replay_digest_file(cpath.as_ptr(), &mut rf, &mut d_file),
            EktStatus::Ok
        );
        assert_eq!(d_mem, d_file, "the same digest as ekt_replay_digest_file");
        assert_ne!(d_mem, 0);
        assert_eq!(
            ekt_replay_check_memory(mem.as_ptr(), got, &mut rr, ptr::null_mut()),
            EktStatus::Ok
        );
        assert_eq!(
            ekt_replay_check_memory(mem.as_ptr(), 10, &mut rr, ptr::null_mut()),
            EktStatus::InvalidArgument
        );
        assert_eq!(rr, EktReplayReport::default());
        assert_eq!(
            ekt_replay_check_memory(ptr::null(), 0, &mut rr, ptr::null_mut()),
            EktStatus::NullPointer
        );
        ekt_replay_destroy(log);
        ekt_thinker_destroy(th);

        // ---- training
        let mut tl = ptr::null_mut();
        assert_eq!(ekt_train_create(l.br, 1 << 16, &mut tl), EktStatus::Ok);
        let mut decs = [EktDecision::default(); 8];
        for (i, d) in decs.iter_mut().enumerate() {
            d.action_id = (i % 4) as u32;
        }
        let raw: Vec<f32> = (0..40).map(|i| (i % 17) as f32 * 5.0).collect();
        let rewards: Vec<f32> = decs
            .iter()
            .map(|d| if d.action_id == 1 { 1.0 } else { -0.5 })
            .collect();
        for pulse in 0..10 {
            assert_eq!(
                ekt_train_record(
                    tl,
                    pulse,
                    l.ad,
                    view(&raw),
                    5,
                    c.as_ptr(),
                    8,
                    decs.as_ptr(),
                    rewards.as_ptr(),
                    ptr::null_mut()
                ),
                EktStatus::Ok
            );
        }
        let tpath = dir.join("rows.ektrain");
        let ctpath = CString::new(tpath.to_str().unwrap()).unwrap();
        assert_eq!(ekt_train_write(tl, ctpath.as_ptr()), EktStatus::Ok);
        let tfile = std::fs::read(&tpath).unwrap();
        let mut tneed = 0usize;
        assert_eq!(
            ekt_train_write_memory(tl, ptr::null_mut(), 0, &mut tneed),
            EktStatus::CapacityExceeded
        );
        let mut tmem = vec![0u8; tneed];
        assert_eq!(
            ekt_train_write_memory(tl, tmem.as_mut_ptr(), tmem.len(), ptr::null_mut()),
            EktStatus::Ok
        );
        assert_eq!(tmem, tfile);
        ekt_train_destroy(tl);

        let brain_path = root().join("examples/sample_role.brain");
        let cbrain = CString::new(brain_path.to_str().unwrap()).unwrap();
        let opath = dir.join("trained.brain");
        let copath = CString::new(opath.to_str().unwrap()).unwrap();
        let mut frep = EktTrainReport::default();
        assert_eq!(
            ekt_train_file(
                ctpath.as_ptr(),
                cbrain.as_ptr(),
                copath.as_ptr(),
                0.1,
                2,
                1.0,
                &mut frep
            ),
            EktStatus::Ok
        );
        let brain_text = std::fs::read(&brain_path).unwrap();
        let mut need = 0usize;
        let mut mrep = EktTrainReport::default();
        assert_eq!(
            ekt_train_memory(
                tmem.as_ptr(),
                tmem.len(),
                brain_text.as_ptr().cast(),
                brain_text.len(),
                0.1,
                2,
                1.0,
                ptr::null_mut(),
                0,
                &mut need,
                &mut mrep
            ),
            EktStatus::CapacityExceeded
        );
        let mut out = vec![0u8; need];
        assert_eq!(
            ekt_train_memory(
                tmem.as_ptr(),
                tmem.len(),
                brain_text.as_ptr().cast(),
                brain_text.len(),
                0.1,
                2,
                1.0,
                out.as_mut_ptr(),
                out.len(),
                &mut need,
                &mut mrep
            ),
            EktStatus::Ok
        );
        assert_eq!(
            out,
            std::fs::read(&opath).unwrap(),
            "same brain text as ekt_train_file"
        );
        assert_eq!(mrep, frep);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every `extern "C"` function in `src/` stops panics at the boundary: its
/// body goes through `guard` or `catch_unwind`, or it is one of the few that
/// only read or store atomics and constants (listed here, so a new one has
/// to be looked at).
#[test]
fn every_entry_point_catches_panics() {
    const PANIC_FREE: &[&str] = &[
        "ekt_abi_version",
        "ekt_status_str",
        "ekt_set_allocator",
        "ekt_memory_stats",
        "ekt_set_log_callback",
        "ekt_set_log_level",
        "ekt_set_clock",
        // Plain maths and a static table.
        "ekt_memory_half_life_decay",
        "ekt_perception_output_name",
    ];
    let mut checked = 0;
    for src in [
        include_str!("../src/lib.rs"),
        include_str!("../src/remote.rs"),
        include_str!("../src/console.rs"),
        include_str!("../src/buffers.rs"),
    ] {
        // A Windows checkout may have CRLF line ends.
        let src = src.replace("\r\n", "\n");
        let mut rest = src.as_str();
        while let Some(at) = rest.find("extern \"C\" fn ekt_") {
            let tail = &rest[at + "extern \"C\" fn ".len()..];
            let name: String = tail
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            // The body runs to the first line that is exactly "}".
            let end = tail.find("\n}\n").expect("function end");
            let body = &tail[..end];
            if !PANIC_FREE.contains(&name.as_str()) {
                assert!(
                    body.contains("guard(") || body.contains("catch_unwind("),
                    "{name} does not catch panics at the boundary"
                );
            }
            checked += 1;
            rest = &tail[end..];
        }
    }
    assert!(checked > 150, "found only {checked} entry points");
}
