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
    /// Bytes this thread holds (allocated minus freed here), and the most
    /// it held since `PEAK` was last reset.
    static LIVE: std::cell::Cell<isize> = const { std::cell::Cell::new(0) };
    static PEAK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn note_alloc(size: usize) {
    let _ = LARGEST.try_with(|c| c.set(c.get().max(size)));
    note_live(size as isize);
}

fn note_live(delta: isize) {
    let _ = LIVE.try_with(|l| {
        l.set(l.get() + delta);
        let _ = PEAK.try_with(|p| p.set(p.get().max(l.get().max(0) as usize)));
    });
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
        note_live(-(l.size() as isize));
        // SAFETY: forwarded GlobalAlloc contract.
        unsafe { std::alloc::System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
        note_live(-(l.size() as isize));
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

/// Whether a format-13 file ends with its checksum frame (`RECZ`, `RECK`).
fn has_check(b: &[u8]) -> bool {
    b.len() >= 48 && b[b.len() - 48..b.len() - 40] == *b"ZCERKCER"
}

/// A format-13 file without its checksum frame (the header's words too).
fn without_check(b: &[u8]) -> Vec<u8> {
    if !has_check(b) {
        return b.to_vec();
    }
    let mut out = b[..b.len() - 48].to_vec();
    let words = u32::from_le_bytes(out[32..36].try_into().unwrap()) - 12;
    out[32..36].copy_from_slice(&words.to_le_bytes());
    out
}

#[test]
fn every_committed_replay_upgrades_and_expands_to_the_same_records() {
    let files = every_replay_file();
    assert!(files.len() >= 30, "{}", files.len());
    for (name, bytes) in &files {
        let v = version(bytes);
        let old = ReplayFile::from_bytes(bytes).unwrap();
        let up = upgrade_replay(bytes).unwrap();
        let expected_up = if matches!(v, 14 | REPLAY_FORMAT_VERSION) {
            v
        } else {
            13
        };
        assert_eq!(version(&up), expected_up, "{name}");
        let compact = ReplayFile::from_bytes(&up).unwrap();
        same_records(&old, &compact, name);
        // Back to an older format, and up again: the same file (unless a think
        // record carries format-14/15 extensions, which format 12 cannot hold).
        let has_ext_think = old.records.iter().any(|r| {
            r.think.as_ref().is_some_and(|t| {
                r.squad.is_some() || r.routine.is_some() || t.extra_target_count > 0
            })
        });
        if has_ext_think {
            let err = expand_replay(&up).unwrap_err().to_string();
            assert!(err.contains("cannot expand to format 12"), "{name}: {err}");
        } else {
            let back = expand_replay(&up).unwrap();
            assert!(version(&back) <= 12, "{name}");
            same_records(&old, &ReplayFile::from_bytes(&back).unwrap(), name);
            // (A format-13 file written before the checksum frame comes back
            // with one.)
            let again = upgrade_replay(&back).unwrap();
            assert!(has_check(&again), "{name}");
            assert_eq!(without_check(&again), without_check(&up), "{name}");
            // A file the format-12 writer wrote (formats 5 to 12 without
            // widened life rows) comes back byte for byte, but its format
            // number (the writer of formats 5 and 6 wrote the same records).
            if (11..=12).contains(&v)
                || ((5..=10).contains(&v) && old.records.iter().all(|r| r.life.is_none()))
            {
                assert_eq!(back[12..], bytes[12..], "{name}");
            }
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
    // Without squad/routine/side-target think options, the log writes compact format 13
    // (format 14 for `THINK_SQUAD` / `THINK_ROUTINE`, format 15 for `THINK_TARGET_SIDE`).
    assert_eq!(version(&bytes), 13);
    assert_eq!(REPLAY_FORMAT_VERSION, 15);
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

/// `head` (a file's header, brain and adapter) with `frames` as its body
/// and `records` in the header's record count.
fn with_body(head: &[u8], frames: &[Vec<u8>], records: u32) -> Vec<u8> {
    let mut b = head.to_vec();
    frames.iter().for_each(|f| b.extend_from_slice(f));
    let words = ((b.len() - head.len()) / 4) as u32;
    b[24..28].copy_from_slice(&records.to_le_bytes());
    b[32..36].copy_from_slice(&words.to_le_bytes());
    b
}

/// A frame of `marker` (a key frame when `key`) holding `payload`.
fn frame_of(marker: u32, key: bool, payload: &[u8]) -> Vec<u8> {
    let mut f = Vec::new();
    for w in [0x5245_435a, marker, u32::from(key), payload.len() as u32] {
        f.extend_from_slice(&w.to_le_bytes());
    }
    f.extend_from_slice(payload);
    while f.len() % 4 != 0 {
        f.push(0);
    }
    f
}

fn varint(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// A section of `len` words, mode 0, `tokens` tokens `z = 64, k = 0` (the
/// two bytes that expand furthest: 64 zero words past an empty base).
fn zero_flood(len: u32, tokens: usize) -> Vec<u8> {
    let mut p = Vec::new();
    varint(&mut p, len);
    p.push(0);
    for _ in 0..tokens {
        p.extend_from_slice(&[64, 0]);
    }
    p
}

/// A raw section (mode 1) of `words`.
fn raw_section(words: &[u32]) -> Vec<u8> {
    let mut p = Vec::new();
    varint(&mut p, words.len() as u32);
    p.push(1);
    words
        .iter()
        .for_each(|w| p.extend_from_slice(&w.to_le_bytes()));
    p
}

/// The tester's hostile shapes (review round 4, finding 1): a key frame
/// whose one section claims far more words than its bytes can hold, made
/// of the 2-byte token that expands furthest. The reader used to decode it
/// token by token (a 1 MB file asked for 130 MB) and refuse it only when
/// the payload ran out; it now refuses before it decodes, and nothing it
/// allocates is larger than the bytes can hold (`spec/replay-v13.md`,
/// section 3, "Bounds").
#[test]
fn hostile_frames_are_refused_before_they_allocate() {
    const RECD: u32 = 0x5245_4344;
    let good = battle(3, 2, 1, 1 << 20).to_bytes();
    let head =
        &good[..good.len() - u32::from_le_bytes(good[32..36].try_into().unwrap()) as usize * 4];
    let tokens = 500_000; // a 1 MB file
    let refused = |b: &[u8]| {
        let (ok, got) = largest_alloc_reading(b, false);
        let msg = ReplayFile::from_bytes(b).err().map(|e| e.to_string());
        (ok, got, msg.unwrap_or_default())
    };
    // The reader's own buffers stay a small multiple of the file (the file
    // is copied once by the tests' own `to_vec`s at most).
    let small = |file: &[u8]| 2 * file.len() + (1 << 20);
    for (what, len) in [
        ("len 0xFFFFFFFF", u32::MAX),
        ("len 0x0FFFFFFF", 0x0fff_ffff),
        ("len matching the tokens", 64 * tokens as u32),
    ] {
        let file = with_body(head, &[frame_of(RECD, true, &zero_flood(len, tokens))], 1);
        let (ok, got, msg) = refused(&file);
        assert!(!ok, "{what}");
        assert!(
            got < small(&file),
            "{what}: {got} bytes for a {} byte file ({msg})",
            file.len()
        );
    }
    // A record head that says more words than the frame can hold: refused
    // when the head is decoded, before the rest is.
    let rows = 1_000_000u32;
    let mut payload = raw_section(&[RECD, rows, 0, 0, 0, 0]);
    payload.extend(zero_flood(u32::MAX, 1000));
    let file = with_body(head, &[frame_of(RECD, true, &payload)], 1);
    let (ok, got, msg) = refused(&file);
    assert!(!ok && got < small(&file), "{got} ({msg})");
    assert!(msg.contains("more words than its bytes"), "{msg}");
    // A valid record of 1,000 zero rows (299,016 words), then 200 delta
    // frames of 32 bytes that each repeat it, under a header that says one
    // record: refused at the second record, not after decoding 200 of them
    // (240 MB held at once before).
    let rest = 1_000 * 299 + 10;
    let mut key = raw_section(&[RECD, 1_000, 0, 0, 0, 0]);
    varint(&mut key, rest);
    key.push(0);
    let mut left = rest;
    while left > 0 {
        let z = left.min(64);
        varint(&mut key, z);
        varint(&mut key, 0);
        left -= z;
    }
    let mut delta = Vec::new();
    for len in [6u32, rest] {
        varint(&mut delta, len);
        delta.push(0);
        varint(&mut delta, len);
        varint(&mut delta, 0);
    }
    let mut frames = vec![frame_of(RECD, true, &key)];
    let one = with_body(head, &frames, 1);
    assert!(
        ReplayFile::from_bytes(&one).is_ok(),
        "the key frame alone is a valid file"
    );
    frames.extend(std::iter::repeat_n(frame_of(RECD, false, &delta), 200));
    let file = with_body(head, &frames, 1);
    PEAK.with(|c| c.set(0));
    LIVE.with(|c| c.set(0));
    let msg = ReplayFile::from_bytes(&file).unwrap_err().to_string();
    let peak = PEAK.with(|c| c.get());
    assert!(msg.contains("record count"), "{msg}");
    assert!(peak < 16 << 20, "{peak} bytes held at once ({msg})");
    // The same shapes, small, are fuzz seeds.
    for (seed, says) in [
        ("token-flood", "more words than its bytes"),
        ("zero-flood-no-marker", "start with its marker"),
        ("head-past-bytes", "more words than its bytes"),
        ("delta-flood", "record count"),
    ] {
        let b = std::fs::read(repo(&format!(
            "../../fuzz/corpus/replay/compact13-{seed}.ekreplay"
        )))
        .unwrap();
        let (ok, got, msg) = refused(&b);
        assert!(
            !ok && got < small(&b) && msg.contains(says),
            "{seed}: {got} {msg}"
        );
    }
}

/// Review round 4, tester finding 4: about 7 % of 1- to 8-bit flips in a
/// replay file were accepted as valid with 0 mismatches (they fell in
/// bytes nothing re-decides: unused candidate slots, `dropped_before`,
/// report words). A file the writer writes now ends with a checksum frame
/// (`spec/replay-v13.md` section 2): every such flip is refused.
#[test]
fn bit_flips_in_a_written_file_are_refused() {
    let bytes = battle(40, 12, 1, 4 << 20).to_bytes();
    let mut rng = 0x2545_f491_4f6c_dd1du64;
    let mut next = |n: usize| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng % n as u64) as usize
    };
    let (mut silent, trials) = (0, 2_000);
    for _ in 0..trials {
        let mut b = bytes.clone();
        for _ in 0..1 + next(8) {
            let at = next(b.len() * 8);
            b[at / 8] ^= 1 << (at % 8);
        }
        if b == bytes {
            continue;
        }
        if let Ok(f) = ReplayFile::from_bytes(&b) {
            if f.replay().is_ok_and(|r| r.mismatched_records == 0) {
                silent += 1;
            }
        }
    }
    assert_eq!(
        silent, 0,
        "{silent} of {trials} damaged files passed as valid"
    );
}
