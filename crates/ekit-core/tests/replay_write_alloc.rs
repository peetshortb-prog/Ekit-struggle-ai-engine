//! Writing a replay file asks the allocator and takes no for an answer
//! (review round 4, runtime engineer m3): with an allocator that refuses
//! every large request, `ReplayLog::write`, `write_last` and
//! `try_to_bytes` return `CapacityExceeded` and leave the file alone; they
//! never abort the process. And `write_last` streams exactly the bytes of
//! `to_bytes_last`.

#[path = "../examples/common/rts.rs"]
mod rts;

use ekit_core::{
    Brain, CoreError, CpuThinker, Decision, Inputs, ObservationAdapter, ReplayLog, ThinkArgs,
    ThinkCall, ThinkOut,
};

/// The system allocator, refusing any single request over `LIMIT` bytes
/// on a thread that set `REFUSE` (a game allocator with little room left).
struct Refusing;

const LIMIT: usize = 256 << 10;

thread_local! {
    static REFUSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn refused(size: usize) -> bool {
    size > LIMIT && REFUSE.try_with(|r| r.get()).unwrap_or(false)
}

// SAFETY: forwards to the system allocator, or returns NULL (a refusal is
// part of the GlobalAlloc contract).
unsafe impl std::alloc::GlobalAlloc for Refusing {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        if refused(l.size()) {
            return std::ptr::null_mut();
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
            return std::ptr::null_mut();
        }
        // SAFETY: forwarded GlobalAlloc contract.
        unsafe { std::alloc::System.realloc(p, l, n) }
    }
}

#[global_allocator]
static GLOBAL: Refusing = Refusing;

/// `ticks` ticks of the synthetic battle at `rows` rows, recorded.
fn battle(rows: usize, ticks: u64, ring: usize) -> ReplayLog {
    let brain = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
    let ad = ObservationAdapter::from_text(
        include_str!("../../../examples/sample_role.adapter"),
        &brain,
    )
    .unwrap();
    let mut world = rts::Rts::new(rows, brain.action_count(), 9, false);
    let mut th = CpuThinker::new(&brain, rows as u32, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, ring, rows as u32).unwrap();
    let mut live = vec![Decision::default(); rows];
    for t in 0..ticks {
        world.step(&live);
        let before = live.clone();
        let inputs = Inputs::F32(&world.raw);
        let args = ThinkArgs::new(&world.npcs, inputs)
            .adapter(&ad, rts::FIELDS)
            .state_version(t);
        let rep = th.think(&brain, args, ThinkOut::new(&mut live)).unwrap();
        let call = ThinkCall::new(t, inputs, rts::FIELDS, &world.npcs, &before, &live, &rep);
        log.record_think(&call).unwrap();
    }
    log
}

fn refusing<T>(f: impl FnOnce() -> T) -> T {
    REFUSE.with(|r| r.set(true));
    let out = f();
    REFUSE.with(|r| r.set(false));
    out
}

#[test]
fn a_refused_allocation_while_writing_is_an_error_not_an_abort() {
    // 2,000 rows: a record is 2.4 MB, far over the allocator's 256 KiB.
    let log = battle(2_000, 6, 64 << 20);
    let dir = std::env::temp_dir().join(format!("ekt-write-alloc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("refused.ekreplay");
    std::fs::write(&path, b"untouched").unwrap();
    for (what, got) in [
        ("write", refusing(|| log.write(&path))),
        ("write_last", refusing(|| log.write_last(&path, 2))),
        ("try_to_bytes", refusing(|| log.try_to_bytes().map(|_| ()))),
    ] {
        match got {
            Err(CoreError::CapacityExceeded(m)) => assert!(m.contains("memory"), "{what}: {m}"),
            other => panic!("{what}: {other:?}"),
        }
    }
    // Refused before the file was opened: it is as it was.
    assert_eq!(std::fs::read(&path).unwrap(), b"untouched");
    // With room, the same calls write the bytes `to_bytes` and
    // `to_bytes_last` give.
    log.write(&path).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), log.to_bytes());
    assert_eq!(log.try_to_bytes().unwrap(), log.to_bytes());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn write_last_streams_the_bytes_of_to_bytes_last() {
    let dir = std::env::temp_dir().join(format!("ekt-write-last-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("last.ekreplay");
    // A ring that wrapped and dropped calls, and one that did not.
    for log in [battle(60, 80, 1 << 20), battle(60, 40, 16 << 20)] {
        let n = log.records();
        for keep in [0, 1, 2, 31, 32, 33, n - 1, n, n + 5] {
            log.write_last(&path, keep).unwrap();
            assert_eq!(
                std::fs::read(&path).unwrap(),
                log.to_bytes_last(keep),
                "keep {keep} of {n}, dropped {}",
                log.dropped()
            );
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
