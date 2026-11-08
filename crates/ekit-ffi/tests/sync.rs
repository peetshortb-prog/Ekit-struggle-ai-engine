//! The sync tracer through the C ABI (`ekt_sync_*`), as a C caller drives
//! it: the same hashes as the `ekit-sync` crate, files, the first
//! divergence, decisions on a channel, and the error paths.

use std::ffi::{c_void, CStr};
use std::ptr;

use ekt::*;

fn ok(s: EktStatus) {
    if s != EktStatus::Ok {
        let mut buf = [0u8; 512];
        // SAFETY: `buf` is writable for its length.
        let n = unsafe { ekt_last_error_message(buf.as_mut_ptr().cast(), buf.len()) };
        panic!(
            "{s:?}: {}",
            String::from_utf8_lossy(&buf[..n.min(buf.len() - 1)])
        );
    }
}

fn last_error() -> String {
    let mut buf = [0u8; 512];
    // SAFETY: `buf` is writable for its length.
    let n = unsafe { ekt_last_error_message(buf.as_mut_ptr().cast(), buf.len()) };
    String::from_utf8_lossy(&buf[..n.min(buf.len() - 1)]).into_owned()
}

struct Log(*mut EktSyncLog);

impl Log {
    fn open(capacity: u64, ring: u32, flags: u32) -> Self {
        let mut p = ptr::null_mut();
        // SAFETY: `p` is a live local.
        ok(unsafe { ekt_sync_open(capacity, ring, flags, &mut p) });
        Self(p)
    }
    fn bytes(&self) -> Vec<u8> {
        let mut n = 0usize;
        // SAFETY: asking the size with a NULL buffer is allowed.
        let s = unsafe { ekt_sync_write(self.0, ptr::null_mut(), 0, &mut n) };
        assert_eq!(s, EktStatus::CapacityExceeded);
        let mut v = vec![0u8; n];
        let mut m = 0usize;
        // SAFETY: `v` holds `n` bytes.
        ok(unsafe { ekt_sync_write(self.0, v.as_mut_ptr(), v.len(), &mut m) });
        assert_eq!(m, n);
        v
    }
}

impl Drop for Log {
    fn drop(&mut self) {
        // SAFETY: opened by `Log::open`, closed once.
        unsafe { ekt_sync_close(self.0) };
    }
}

/// One tick through the C ABI and through the crate: the same hash.
#[test]
fn c_abi_hashes_like_the_crate() {
    let log = Log::open(1 << 16, 0, EKT_SYNC_CANONICAL_NAN);
    let mut crate_log = ekit_sync::SyncLog::new(ekit_sync::SyncOptions {
        capacity_bytes: 1 << 16,
        ring_ticks: 0,
        flags: ekit_sync::FLAG_CANONICAL_NAN,
    })
    .unwrap();
    let pos = [1.0f32, f32::from_bits(0xffc0_0123), -0.0];
    let ints = [-3i32, 4];
    let longs = [-5i64];
    let u32s = [7u32, 8];
    let u64s = [9u64];
    let f64s = [0.125f64];
    // SAFETY: every pointer is a live local of the length passed.
    unsafe {
        ok(ekt_sync_name_channel(log.0, 1, c"positions".as_ptr()));
        ok(ekt_sync_begin_tick(log.0, 42));
        ok(ekt_sync_record_f32s(log.0, 1, 5, pos.as_ptr(), 3));
        ok(ekt_sync_record_i32s(log.0, 2, 5, ints.as_ptr(), 2));
        ok(ekt_sync_record_i64s(log.0, 2, 5, longs.as_ptr(), 1));
        ok(ekt_sync_record_u32s(log.0, 2, 6, u32s.as_ptr(), 2));
        ok(ekt_sync_record_u64s(log.0, 2, 6, u64s.as_ptr(), 1));
        ok(ekt_sync_record_f64s(log.0, 2, 6, f64s.as_ptr(), 1));
        ok(ekt_sync_record_u32(log.0, 3, EKT_SYNC_NO_ENTITY, 1));
        ok(ekt_sync_record_u64(log.0, 3, EKT_SYNC_NO_ENTITY, 2));
        ok(ekt_sync_record_f32(log.0, 3, EKT_SYNC_NO_ENTITY, 3.0));
        ok(ekt_sync_record_f64(log.0, 3, EKT_SYNC_NO_ENTITY, 4.0));
        ok(ekt_sync_record(
            log.0,
            4,
            0,
            b"raw".as_ptr().cast::<c_void>(),
            3,
        ));
        ok(ekt_sync_record(log.0, 4, 1, ptr::null(), 0));
    }
    crate_log.name_channel(1, "positions").unwrap();
    crate_log.begin_tick(42).unwrap();
    crate_log.record_f32s(1, 5, &pos).unwrap();
    crate_log.record_i32s(2, 5, &ints).unwrap();
    crate_log.record_i64s(2, 5, &longs).unwrap();
    crate_log.record_u32s(2, 6, &u32s).unwrap();
    crate_log.record_u64s(2, 6, &u64s).unwrap();
    crate_log.record_f64s(2, 6, &f64s).unwrap();
    crate_log.record_u32(3, u64::MAX, 1).unwrap();
    crate_log.record_u64(3, u64::MAX, 2).unwrap();
    crate_log.record_f32(3, u64::MAX, 3.0).unwrap();
    crate_log.record_f64(3, u64::MAX, 4.0).unwrap();
    crate_log.record(4, 0, b"raw").unwrap();
    crate_log.record(4, 1, &[]).unwrap();
    let want = crate_log.end_tick().unwrap();
    let mut h = 0u64;
    // SAFETY: `h` is a live local.
    ok(unsafe { ekt_sync_end_tick(log.0, &mut h) });
    assert_eq!(h, want);

    let (mut ch, mut n) = (0u64, 0u32);
    // SAFETY: live locals.
    ok(unsafe { ekt_sync_channel_hash(log.0, 2, &mut ch, &mut n) });
    assert_eq!((ch, n), crate_log.channel_hash(2).unwrap());
    // SAFETY: live locals.
    ok(unsafe { ekt_sync_channel_hash(log.0, 99, &mut ch, ptr::null_mut()) });
    assert_eq!(ch, 0);

    let mut st = EktSyncStats::default();
    // SAFETY: live local.
    ok(unsafe { ekt_sync_stats(log.0, &mut st) });
    assert_eq!(
        (st.ticks_begun, st.ticks_stored, st.channels, st.tick_open),
        (1, 1, 4, 0)
    );
    assert_eq!(st.capacity_bytes, 1 << 16);
    assert_eq!(log.bytes(), crate_log.to_vec());
    // SAFETY: live handle.
    ok(unsafe { ekt_sync_clear(log.0) });
    ok(unsafe { ekt_sync_stats(log.0, &mut st) });
    assert_eq!(st.ticks_stored, 0);
}

/// Two machines through the C ABI; the second has a different value for
/// entity 7 from tick 30 on.
fn machine(bug: bool, path: Option<&CStr>) -> Vec<u8> {
    let log = Log::open(1 << 20, 0, 0);
    // SAFETY: live handle and locals.
    unsafe {
        ok(ekt_sync_name_channel(log.0, 1, c"hp".as_ptr()));
        for t in 0..50u64 {
            ok(ekt_sync_begin_tick(log.0, t));
            for e in 0..10u64 {
                let hp = if bug && t >= 30 && e == 7 { 99 } else { 100 };
                ok(ekt_sync_record_u32(log.0, 1, e, hp));
            }
            ok(ekt_sync_end_tick(log.0, ptr::null_mut()));
        }
        if let Some(p) = path {
            ok(ekt_sync_write_file(log.0, p.as_ptr()));
        }
    }
    log.bytes()
}

#[test]
fn first_divergence_through_the_c_abi() {
    let dir = std::env::temp_dir().join(format!("ekt-sync-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let pa = dir.join("a.ekitsync");
    let ca = std::ffi::CString::new(pa.to_str().unwrap()).unwrap();
    let a = machine(false, Some(&ca));
    assert_eq!(std::fs::read(&pa).unwrap(), a);
    std::fs::remove_dir_all(&dir).unwrap();
    let b = machine(true, None);
    let mut d = EktSyncDivergence::default();
    // SAFETY: buffers of the lengths passed; `d` a live local.
    ok(unsafe { ekt_sync_first_divergence(a.as_ptr(), a.len(), b.as_ptr(), b.len(), &mut d) });
    assert_eq!(d.found, EKT_SYNC_DIVERGED);
    assert_eq!(d.what, EKT_SYNC_WHAT_VALUE);
    assert_eq!((d.tick, d.channel_id, d.record_index), (30, 1, 7));
    assert_eq!((d.entity_a, d.entity_b), (7, 7));
    assert_eq!((d.kind_a, d.kind_b), (1, 1));
    assert_eq!((d.byte_offset, d.element_index), (0, 0));
    assert_eq!((d.bits_a, d.bits_b), (100, 99));
    assert_eq!((d.count_a, d.count_b), (10, 10));
    assert_eq!((d.common_ticks, d.ticks_agreeing), (50, 30));
    assert_eq!(d.channels_differing, 1);
    // An undescribed u32 channel is taken for game state.
    assert_eq!(d.culprit, EKT_SYNC_CULPRIT_HOST);
    // SAFETY: as above.
    ok(unsafe { ekt_sync_first_divergence(a.as_ptr(), a.len(), a.as_ptr(), a.len(), &mut d) });
    assert_eq!(
        (d.found, d.what, d.record_index),
        (EKT_SYNC_SAME, 0, EKT_NO_ID)
    );
    let s = unsafe { ekt_sync_first_divergence(a.as_ptr(), 10, b.as_ptr(), b.len(), &mut d) };
    assert_eq!(s, EktStatus::InvalidArgument);
    assert!(last_error().starts_with("file A: "), "{}", last_error());
}

#[test]
fn decisions_share_the_timeline() {
    let rows = [
        EktDecision {
            verb_id: 0,
            action_id: 3,
            target_id: 7,
            waypoint_id: EKT_NO_ID,
            score: 0.75,
        },
        EktDecision {
            verb_id: 1,
            action_id: 2,
            target_id: EKT_NO_ID,
            waypoint_id: 50,
            score: 0.5,
        },
    ];
    let ids = [1001u64, 1002];
    let log = Log::open(1 << 16, 0, 0);
    let mut aihash = 0u64;
    // SAFETY: live handle and locals of the lengths passed.
    unsafe {
        ok(ekt_sync_begin_tick(log.0, 9));
        ok(ekt_sync_record_decisions(
            log.0,
            5,
            rows.as_ptr(),
            2,
            ids.as_ptr(),
            0,
        ));
        ok(ekt_sync_record_decisions(
            log.0,
            6,
            rows.as_ptr(),
            2,
            ptr::null(),
            0,
        ));
        ok(ekt_sync_record_decisions(
            log.0,
            7,
            rows.as_ptr(),
            2,
            ptr::null(),
            EKT_SYNC_DECISIONS_AIHASH,
        ));
        ok(ekt_sync_end_tick(log.0, ptr::null_mut()));
        ok(ekt_decisions_hash(rows.as_ptr(), 2, 9, &mut aihash));
    }
    let f = ekit_sync::SyncFile::parse(&log.bytes()).unwrap();
    let t = &f.ticks[0];
    let on = |c: u32| t.records.iter().filter(move |r| r.channel == c);
    let per_row: Vec<_> = on(5).collect();
    assert_eq!(per_row.len(), 2);
    assert_eq!(per_row[1].entity, 1002);
    assert_eq!(per_row[0].kind, ekit_sync::KIND_DECISION);
    assert_eq!(
        ekit_sync::format_element(per_row[0].kind, &per_row[0].data, 0).unwrap(),
        "verb 0 action 3 target 7 waypoint - score 0.75"
    );
    assert_eq!(
        on(6).map(|r| r.entity).collect::<Vec<_>>(),
        vec![0, 1],
        "row index without entity ids"
    );
    let hashed: Vec<_> = on(7).collect();
    assert_eq!(hashed.len(), 1);
    assert_eq!(hashed[0].kind, ekit_sync::KIND_AIHASH);
    assert_eq!(hashed[0].entity, EKT_SYNC_NO_ENTITY);
    assert_eq!(hashed[0].data, aihash.to_le_bytes());
}

#[test]
fn errors_say_why() {
    let mut p = ptr::null_mut();
    // SAFETY: every pointer is NULL or a live local.
    unsafe {
        assert_eq!(ekt_sync_open(10, 0, 0, &mut p), EktStatus::InvalidArgument);
        assert!(p.is_null());
        assert!(last_error().contains("256"), "{}", last_error());
        assert_eq!(
            ekt_sync_open(4096, 0, 64, &mut p),
            EktStatus::InvalidArgument
        );
        assert_eq!(
            ekt_sync_open(4096, 0, 0, ptr::null_mut()),
            EktStatus::NullPointer
        );
        assert_eq!(
            ekt_sync_begin_tick(ptr::null_mut(), 0),
            EktStatus::NullPointer
        );
        ekt_sync_close(ptr::null_mut());
    }
    let log = Log::open(4096, 0, 0);
    let v = [1.0f32];
    // SAFETY: live handle; pointers NULL or live locals.
    unsafe {
        assert_eq!(
            ekt_sync_record_u32(log.0, 1, 0, 0),
            EktStatus::InvalidArgument
        );
        assert!(last_error().contains("no tick is open"), "{}", last_error());
        assert_eq!(
            ekt_sync_record_decisions(log.0, 1, ptr::null(), 0, ptr::null(), 0),
            EktStatus::InvalidArgument
        );
        ok(ekt_sync_begin_tick(log.0, 3));
        assert_eq!(ekt_sync_begin_tick(log.0, 4), EktStatus::InvalidArgument);
        assert_eq!(
            ekt_sync_record_f32s(log.0, 1, 0, ptr::null(), 1),
            EktStatus::NullPointer
        );
        ok(ekt_sync_record_f32s(log.0, 1, 0, ptr::null(), 0));
        ok(ekt_sync_record_f32s(log.0, 1, 0, v.as_ptr(), 1));
        assert_eq!(
            ekt_sync_record_decisions(log.0, 1, ptr::null(), 0, ptr::null(), 2),
            EktStatus::InvalidArgument
        );
        let bad = [0xffu8, 0];
        assert_eq!(
            ekt_sync_name_channel(log.0, 1, bad.as_ptr().cast()),
            EktStatus::InvalidArgument
        );
        assert_eq!(
            ekt_sync_name_channel(log.0, 1, ptr::null()),
            EktStatus::NullPointer
        );
        // Channel 1 is known: 255 more fill the table.
        for c in 0..EKT_SYNC_MAX_CHANNELS - 1 {
            ok(ekt_sync_record_u32(log.0, 1000 + c, 0, 0));
        }
        assert_eq!(
            ekt_sync_record_u32(log.0, 5000, 0, 0),
            EktStatus::CapacityExceeded
        );
        ok(ekt_sync_end_tick(log.0, ptr::null_mut()));
        assert_eq!(ekt_sync_begin_tick(log.0, 3), EktStatus::InvalidArgument);
        assert!(
            last_error().contains("ticks must increase"),
            "{}",
            last_error()
        );
        let mut small = [0u8; 8];
        let mut n = 0usize;
        assert_eq!(
            ekt_sync_write(log.0, small.as_mut_ptr(), small.len(), &mut n),
            EktStatus::CapacityExceeded
        );
        assert!(n > 8);
        assert_eq!(
            ekt_sync_write_file(log.0, c"/nonexistent-dir/x.ekitsync".as_ptr()),
            EktStatus::InvalidArgument
        );
    }
}

/// Two machines whose channels are described: game state, then the AI.
fn described(bug_host: bool, bug_ai: bool) -> Vec<u8> {
    let log = Log::open(1 << 16, 0, 0);
    // SAFETY: live handle and locals.
    unsafe {
        ok(ekt_sync_name_channel(log.0, 1, c"physics".as_ptr()));
        ok(ekt_sync_describe_channel(
            log.0,
            1,
            EKT_SYNC_ROLE_HOST,
            c"x,y,vy".as_ptr(),
        ));
        ok(ekt_sync_name_channel(log.0, 2, c"ai".as_ptr()));
        ok(ekt_sync_describe_channel(
            log.0,
            2,
            EKT_SYNC_ROLE_AI,
            ptr::null(),
        ));
        for t in 0..8u64 {
            ok(ekt_sync_begin_tick(log.0, t));
            let vy = if bug_host && t >= 5 { 1.25 } else { 1.5 };
            ok(ekt_sync_record_f32s(
                log.0,
                1,
                3,
                [0.0f32, 2.0, vy].as_ptr(),
                3,
            ));
            let row = EktDecision {
                verb_id: 0,
                action_id: if bug_ai && t >= 3 { 4 } else { 2 },
                target_id: EKT_NO_ID,
                waypoint_id: EKT_NO_ID,
                score: 0.5,
            };
            let id = 9u64;
            ok(ekt_sync_record_decisions(log.0, 2, &row, 1, &id, 0));
            ok(ekt_sync_end_tick(log.0, ptr::null_mut()));
        }
    }
    log.bytes()
}

fn report(a: &[u8], b: &[u8]) -> String {
    let mut len = 0usize;
    // SAFETY: locals; NULL buffer of length 0 asks the size.
    ok(unsafe {
        ekt_sync_report(
            a.as_ptr(),
            a.len(),
            b.as_ptr(),
            b.len(),
            ptr::null_mut(),
            0,
            &mut len,
        )
    });
    let mut buf = vec![0u8; len + 1];
    let mut len2 = 0usize;
    // SAFETY: locals.
    ok(unsafe {
        ekt_sync_report(
            a.as_ptr(),
            a.len(),
            b.as_ptr(),
            b.len(),
            buf.as_mut_ptr().cast(),
            buf.len(),
            &mut len2,
        )
    });
    assert_eq!((len, buf[len]), (len2, 0));
    String::from_utf8(buf[..len].to_vec()).unwrap()
}

#[test]
fn described_channels_give_a_verdict_through_the_c_abi() {
    let good = described(false, false);
    assert_eq!(
        &good[8..12],
        &EKT_SYNC_FORMAT_VERSION_DESCRIBED.to_le_bytes()
    );
    let mut d = EktSyncDivergence::default();
    for (host, ai, tick, culprit, verdict) in [
        (
            true,
            false,
            5,
            EKT_SYNC_CULPRIT_HOST,
            "VERDICT: not the AI: game state channel 'physics' differs first, field 'vy'",
        ),
        (
            false,
            true,
            3,
            EKT_SYNC_CULPRIT_AI,
            "VERDICT: the AI: decision channel 'ai' differs first, entity 9, field 'action'",
        ),
        (
            true,
            true,
            3,
            EKT_SYNC_CULPRIT_AI,
            "VERDICT: the AI: decision channel 'ai'",
        ),
    ] {
        let bad = described(host, ai);
        // SAFETY: locals.
        ok(unsafe {
            ekt_sync_first_divergence(good.as_ptr(), good.len(), bad.as_ptr(), bad.len(), &mut d)
        });
        assert_eq!((d.tick, d.culprit), (tick, culprit));
        let text = report(&good, &bad);
        assert!(text.contains(verdict), "{text}");
    }
    // SAFETY: locals.
    ok(unsafe {
        ekt_sync_first_divergence(good.as_ptr(), good.len(), good.as_ptr(), good.len(), &mut d)
    });
    assert_eq!(d.culprit, EKT_SYNC_CULPRIT_NONE);
    assert!(report(&good, &good).contains("IN SYNC"));
    // A small buffer is truncated and NUL-terminated.
    let mut small = [0x55u8; 8];
    let mut len = 0usize;
    // SAFETY: locals.
    ok(unsafe {
        ekt_sync_report(
            good.as_ptr(),
            good.len(),
            good.as_ptr(),
            good.len(),
            small.as_mut_ptr().cast(),
            small.len(),
            &mut len,
        )
    });
    assert_eq!((small[7], &small[..3]), (0, &b"A: "[..]));
    assert!(len > 8);
}

#[test]
fn describe_errors_say_why() {
    let log = Log::open(1 << 12, 0, 0);
    // SAFETY: live handle and locals.
    unsafe {
        assert_eq!(
            ekt_sync_describe_channel(log.0, 1, 9, ptr::null()),
            EktStatus::InvalidArgument
        );
        assert!(last_error().contains("roles"), "{}", last_error());
        assert_eq!(
            ekt_sync_describe_channel(log.0, 1, EKT_SYNC_ROLE_HOST, c"x,,y".as_ptr()),
            EktStatus::InvalidArgument
        );
        assert!(last_error().contains("field lists"), "{}", last_error());
        assert_eq!(
            ekt_sync_describe_channel(ptr::null_mut(), 1, 0, ptr::null()),
            EktStatus::NullPointer
        );
        let s = ekt_sync_report(
            ptr::null(),
            0,
            ptr::null(),
            0,
            ptr::null_mut(),
            0,
            ptr::null_mut(),
        );
        assert_eq!(s, EktStatus::InvalidArgument);
    }
}

#[test]
fn a_short_report_buffer_never_splits_a_character() {
    let file = |v: u32| {
        let log = Log::open(1 << 12, 0, 0);
        // SAFETY: live handle and locals.
        unsafe {
            ok(ekt_sync_name_channel(
                log.0,
                1,
                c"Lebensenergie-ü€".as_ptr(),
            ));
            ok(ekt_sync_begin_tick(log.0, 0));
            ok(ekt_sync_record_u32(log.0, 1, 1, v));
            ok(ekt_sync_end_tick(log.0, ptr::null_mut()));
        }
        log.bytes()
    };
    let (a, b) = (file(1), file(2));
    for size in 1..400usize {
        let mut buf = vec![0xaau8; size];
        // SAFETY: locals.
        ok(unsafe {
            ekt_sync_report(
                a.as_ptr(),
                a.len(),
                b.as_ptr(),
                b.len(),
                buf.as_mut_ptr().cast(),
                size,
                ptr::null_mut(),
            )
        });
        let end = buf.iter().position(|&c| c == 0).unwrap();
        assert!(std::str::from_utf8(&buf[..end]).is_ok(), "size {size}");
    }
}
