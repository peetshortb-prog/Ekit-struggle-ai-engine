//! Replay format 13 (`spec/replay-v13.md`): compact frames give back the
//! records of the older formats bit for bit, upgrade and expand round-trip,
//! the writer's bytes do not depend on thread counts, and a damaged file is
//! refused cleanly at every cut, with no allocation the file does not
//! justify.

#[path = "../examples/common/rts.rs"]
mod rts;

use ekit_core::replay::REPLAY_FORMAT_VERSION;
use ekit_core::{
    expand_replay, trim_replay, upgrade_replay, Brain, CpuThinker, Decision, Inputs,
    ObservationAdapter, ReplayFile, ReplayLog, ReplayRecord, ThinkArgs, ThinkCall, ThinkOut,
};

/// Records the largest single allocation of each thread (as
/// `replay_think.rs`): a hostile file must not make one the fuzz job's
/// `-malloc_limit_mb` would call out of memory.
struct Largest;

thread_local! {
    static LARGEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn note_alloc(size: usize) {
    let _ = LARGEST.try_with(|c| c.set(c.get().max(size)));
}

// SAFETY: forwards to the system allocator, only noting sizes.
unsafe impl std::alloc::GlobalAlloc for Largest {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        note_alloc(l.size());
        // SAFETY: forwarded GlobalAlloc contract.
        unsafe { std::alloc::System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: std::alloc::Layout) -> *mut u8 {
        note_alloc(l.size());
        // SAFETY: forwarded GlobalAlloc contract.
        unsafe { std::alloc::System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        // SAFETY: forwarded GlobalAlloc contract.
        unsafe { std::alloc::System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
        note_alloc(n);
        // SAFETY: forwarded GlobalAlloc contract.
        unsafe { std::alloc::System.realloc(p, l, n) }
    }
}

#[global_allocator]
static GLOBAL: Largest = Largest;

fn version(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[8..12].try_into().unwrap())
}

fn repo(path: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path)
}

/// Every committed replay file that the reader accepts: the goldens, the
/// test fixtures, the conformance vectors and the fuzz seeds.
fn every_replay_file() -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    for dir in [
        "tests/golden",
        "tests/fixtures",
        "../../conformance/vectors/replay",
        "../../fuzz/corpus/replay",
    ] {
        let Ok(rd) = std::fs::read_dir(repo(dir)) else {
            continue;
        };
        let mut paths: Vec<_> = rd.map(|e| e.unwrap().path()).collect();
        paths.sort();
        for p in paths {
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
            if !["uaereplay", "ekreplay"].contains(&ext) && !dir.contains("fuzz") {
                continue;
            }
            let bytes = std::fs::read(&p).unwrap();
            if ReplayFile::from_bytes(&bytes).is_ok() {
                out.push((p.display().to_string(), bytes));
            }
        }
    }
    out
}

/// Every stored bit of a record, as text: `f32`s as their bits.
fn bits(r: &ReplayRecord) -> String {
    fn w<T>(v: &[T]) -> Vec<u32> {
        // SAFETY: the record types are `#[repr(C)]` of 4-byte fields.
        let n = std::mem::size_of_val(v) / 4;
        unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u32>(), n) }.to_vec()
    }
    let think = r.think.as_ref().map(|t| {
        (
            format!("{:?}", t.fixed),
            t.candidate_runs.as_ref().map(|x| w(x)),
            w(&t.candidate_list),
            &t.outcomes,
            &t.out_candidate,
            t.checked,
        )
    });
    let perception: Vec<_> = r
        .perception
        .iter()
        .map(|p| (&p.memory_words, w(&p.inputs), w(&p.noises), p.first_row))
        .collect();
    format!(
        "{} {} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
        r.state_version,
        r.row_stride,
        w(&r.raw),
        w(&r.candidates),
        w(&r.before),
        w(&r.after),
        w(std::slice::from_ref(&r.report)),
        r.modes.as_ref().map(|m| w(m)),
        r.squad.as_ref().map(|(a, b)| (w(a), w(b))),
        r.routine
            .as_ref()
            .map(|x| (x.pulse, w(&x.rows_in), w(&x.rows_out), w(&x.board))),
        r.life,
        r.life_ops,
        think,
        perception,
    )
}

fn same_records(a: &ReplayFile, b: &ReplayFile, what: &str) {
    assert_eq!(a.records.len(), b.records.len(), "{what}");
    assert_eq!(a.dropped_before, b.dropped_before, "{what}");
    assert_eq!(a.math_version, b.math_version, "{what}");
    for (i, (x, y)) in a.records.iter().zip(&b.records).enumerate() {
        assert_eq!(bits(x), bits(y), "{what}: record {i}");
    }
}

#[test]
fn every_committed_replay_upgrades_and_expands_to_the_same_records() {
    let files = every_replay_file();
    assert!(files.len() >= 30, "{}", files.len());
    for (name, bytes) in &files {
        let old = ReplayFile::from_bytes(bytes).unwrap();
        let up = upgrade_replay(bytes).unwrap();
        assert_eq!(version(&up), 13, "{name}");
        let compact = ReplayFile::from_bytes(&up).unwrap();
        same_records(&old, &compact, name);
        // Back to an older format, and up again: the same file.
        let back = expand_replay(&up).unwrap();
        assert!(version(&back) <= 12, "{name}");
        same_records(&old, &ReplayFile::from_bytes(&back).unwrap(), name);
        assert_eq!(upgrade_replay(&back).unwrap(), up, "{name}");
        // A file the format-12 writer wrote (formats 5 to 12 without
        // widened life rows) comes back byte for byte, but its format
        // number (the writer of formats 5 and 6 wrote the same records).
        let v = version(bytes);
        if (11..=12).contains(&v)
            || ((5..=10).contains(&v) && old.records.iter().all(|r| r.life.is_none()))
        {
            assert_eq!(back[12..], bytes[12..], "{name}");
        }
        // Re-deciding the compact file gives the same report and digest.
        let (r0, d0) = old.replay_with_digest().unwrap();
        let (r1, d1) = compact.replay_with_digest().unwrap();
        assert_eq!(d0, d1, "{name}");
        assert_eq!(
            (
                r0.mismatched_records,
                r0.first_mismatch_record,
                r0.first_mismatch_kind
            ),
            (
                r1.mismatched_records,
                r1.first_mismatch_record,
                r1.first_mismatch_kind
            ),
            "{name}"
        );
        // Both conversions leave their own format alone.
        assert_eq!(upgrade_replay(&up).unwrap(), up);
        if v <= 12 {
            assert_eq!(expand_replay(bytes).unwrap(), *bytes);
        }
    }
}

fn load() -> (Brain, ObservationAdapter) {
    let brain = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
    let ad = ObservationAdapter::from_text(
        include_str!("../../../examples/sample_role.adapter"),
        &brain,
    )
    .unwrap();
    (brain, ad)
}

/// `ticks` ticks of the synthetic RTS battle at `rows` rows, decided with
/// `threads` threads and recorded with `record_think` (Q16.16 rows on
/// every third tick, so think records and plain records alternate).
fn battle(rows: usize, ticks: u64, threads: u32, ring: usize) -> ReplayLog {
    let (brain, ad) = load();
    let mut world = rts::Rts::new(rows, brain.action_count(), 77, false);
    let mut th = CpuThinker::with_threads(&brain, rows as u32, 0, threads).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, ring, rows as u32).unwrap();
    let mut live = vec![Decision::default(); rows];
    for t in 0..ticks {
        world.step(&live);
        let before = live.clone();
        let q16: Vec<i32> = world.raw.iter().map(|&x| (x * 65536.0) as i32).collect();
        let inputs = if t % 3 == 2 {
            Inputs::Q16_16(&q16)
        } else {
            Inputs::F32(&world.raw)
        };
        let args = ThinkArgs::new(&world.npcs, inputs)
            .adapter(&ad, rts::FIELDS)
            .state_version(t);
        let rep = th.think(&brain, args, ThinkOut::new(&mut live)).unwrap();
        let call = ThinkCall::new(t, inputs, rts::FIELDS, &world.npcs, &before, &live, &rep);
        log.record_think(&call).unwrap();
    }
    log
}

#[test]
fn a_recorded_battle_is_small_re_decides_and_converts_both_ways() {
    let (rows, ticks) = (500, 100);
    let log = battle(rows, ticks, 1, 128 << 20);
    assert_eq!((log.records(), log.dropped()), (ticks, 0));
    let bytes = log.to_bytes();
    assert_eq!(version(&bytes), REPLAY_FORMAT_VERSION);
    let per_row = bytes.len() as f64 / (rows as f64 * ticks as f64);
    assert!(per_row < 100.0, "{per_row:.1} bytes a row");
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    let rep = file.replay().unwrap();
    assert_eq!((rep.records, rep.mismatched_records), (ticks as u32, 0));
    // The older format holds exactly the same records, and the upgrader
    // codes them exactly as the log did (keys every 32 decision records).
    let old = expand_replay(&bytes).unwrap();
    assert_eq!(version(&old), 12);
    assert!(old.len() > 10 * bytes.len());
    same_records(&file, &ReplayFile::from_bytes(&old).unwrap(), "expanded");
    assert_eq!(upgrade_replay(&old).unwrap(), bytes);
    // A window of the last calls starts with a key frame and re-decides.
    for keep in [0, 1, 31, 33, 70] {
        let w = trim_replay(&bytes, keep).unwrap();
        assert_eq!(version(&w), 13);
        let f = ReplayFile::from_bytes(&w).unwrap();
        assert_eq!(f.records.len() as u64, keep);
        assert_eq!(u64::from(f.dropped_before), ticks - keep);
        same_records(
            &f,
            &ReplayFile {
                records: file.records[(ticks - keep) as usize..].to_vec(),
                dropped_before: (ticks - keep) as u32,
                ..file.clone()
            },
            "window",
        );
        assert_eq!(f.replay().unwrap().mismatched_records, 0);
    }
    assert_eq!(log.to_bytes_last(ticks), bytes);
}

#[test]
fn thread_counts_do_not_change_the_bytes() {
    let one = battle(2_000, 40, 1, 64 << 20).to_bytes();
    for threads in [2, 4] {
        assert_eq!(
            battle(2_000, 40, threads, 64 << 20).to_bytes(),
            one,
            "{threads}"
        );
    }
}

#[test]
fn a_ring_that_wraps_writes_a_file_that_starts_with_a_key_frame() {
    // The ring holds plain records and drops the oldest; the file starts
    // with a key frame all the same.
    let log = battle(200, 160, 1, 1 << 20);
    assert!(log.dropped() > 0);
    assert!(log.bytes_used() <= 1 << 20);
    let bytes = log.to_bytes();
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.records.len() as u64, log.records());
    assert_eq!(u64::from(file.dropped_before), log.dropped());
    assert_eq!(file.records.last().unwrap().state_version, 159);
    assert_eq!(file.replay().unwrap().mismatched_records, 0);
    // An empty log is the empty format-6 file the live-attach hello sends.
    let (brain, ad) = load();
    let empty = ReplayLog::new(&brain, &ad, 1 << 20, 4).unwrap().to_bytes();
    assert_eq!(version(&empty), 6);
    assert_eq!(upgrade_replay(&empty).map(|b| version(&b)).unwrap(), 13);
}

/// Decode and expand `bytes` (and replay it when it decodes and `replay`)
/// on this thread; the largest single allocation that made.
fn largest_alloc_reading(bytes: &[u8], replay: bool) -> (bool, usize) {
    LARGEST.with(|c| c.set(0));
    let ok = match ReplayFile::from_bytes(bytes) {
        Ok(f) => {
            if replay {
                let _ = f.replay();
            }
            true
        }
        Err(_) => false,
    };
    let _ = expand_replay(bytes);
    (ok, LARGEST.with(|c| c.get()))
}

#[test]
fn a_damaged_compact_file_is_refused_without_a_large_allocation() {
    // Two key frames (the second after 32 calls).
    let bytes = battle(3, 36, 1, 1 << 20).to_bytes();
    let (ok, base) = largest_alloc_reading(&bytes, true);
    assert!(ok);
    // Far below the fuzz job's 512 MiB; well above what this file needs.
    let limit = (base * 4).max(1 << 20);
    let body = bytes.len() - u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize * 4;
    // Cut short anywhere: refused.
    for cut in 0..bytes.len() {
        let (ok, got) = largest_alloc_reading(&bytes[..cut], false);
        assert!(!ok && got < limit, "cut at {cut}: {got} bytes");
    }
    // Any body word set to a hostile value: an error or a replay, never a
    // large allocation.
    for at in (body..bytes.len()).step_by(4) {
        for v in [u32::MAX, 0x8000_0000, 0x0100_0000, 0x7f7f_7f7f, 0] {
            let mut b = bytes.clone();
            b[at..at + 4].copy_from_slice(&v.to_le_bytes());
            let (_, got) = largest_alloc_reading(&b, true);
            assert!(got < limit, "body word {} = {v:#x}: {got}", (at - body) / 4);
        }
    }
    // Any single body byte flipped.
    for at in body..bytes.len() {
        let mut b = bytes.clone();
        b[at] ^= 0xa5;
        let (_, got) = largest_alloc_reading(&b, false);
        assert!(got < limit, "body byte {}: {got}", at - body);
    }
    // The rules a reader checks, by name.
    let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    let set = |at: usize, v: u32| {
        let mut b = bytes.clone();
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        b
    };
    let err = |b: &[u8]| ReplayFile::from_bytes(b).unwrap_err().to_string();
    assert_eq!(word(&bytes, body), 0x5245_435a);
    assert!(err(&set(body, 0x5245_4344)).contains("frame marker"));
    assert!(err(&set(body + 4, 0x1234_5678)).contains("unknown record marker"));
    assert!(err(&set(body + 8, 3)).contains("frame flags"));
    // The second frame is a delta frame: as the first, it has no base.
    let first = 16 + (word(&bytes, body + 12) as usize).div_ceil(4) * 4;
    assert_eq!(word(&bytes, body + first + 8), 0);
    let mut no_key = bytes[..body].to_vec();
    no_key.extend_from_slice(&bytes[body + first..]);
    let words = (no_key.len() - body) / 4;
    no_key[32..36].copy_from_slice(&(words as u32).to_le_bytes());
    no_key[24..28].copy_from_slice(&35u32.to_le_bytes());
    assert!(err(&no_key).contains("not a key frame"));
    assert!(err(&set(body + 12, u32::MAX)).contains("cut short"));
}
