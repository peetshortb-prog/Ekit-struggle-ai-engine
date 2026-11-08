//! The sync tracer: the hash as specified, the file round trip, the ring,
//! hash-only mode, NaN canonicalisation and the first-divergence report.

use ekit_sync::*;

fn opts(capacity_bytes: usize, ring_ticks: u32, flags: u32) -> SyncOptions {
    SyncOptions {
        capacity_bytes,
        ring_ticks,
        flags,
    }
}

/// `(entity, kind, data)` of one record.
type SpecRecord<'a> = (u64, u16, &'a [u8]);

/// EKIT-SYNCHASH v1 written out from the docs, independently of the crate.
fn spec_tick_hash(tick: u64, channels: &[(u32, &[SpecRecord])]) -> u64 {
    fn f(mut h: u64, b: &[u8]) -> u64 {
        for &x in b {
            h ^= x as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }
    let mut sorted: Vec<_> = channels.to_vec();
    sorted.sort_by_key(|c| c.0);
    let mut h = f(0xcbf29ce484222325, &tick.to_le_bytes());
    for (id, recs) in sorted {
        let mut c = 0xcbf29ce484222325u64;
        for (e, k, d) in recs {
            c = f(c, &e.to_le_bytes());
            c = f(c, &k.to_le_bytes());
            c = f(c, &(d.len() as u32).to_le_bytes());
            c = f(c, d);
        }
        h = f(h, &id.to_le_bytes());
        h = f(h, &(recs.len() as u32).to_le_bytes());
        h = f(h, &c.to_le_bytes());
    }
    h
}

#[test]
fn tick_hash_is_the_documented_one_and_never_changes() {
    let mut log = SyncLog::new(SyncOptions::default()).unwrap();
    log.begin_tick(7).unwrap();
    // Channel 9 first: the tick hash orders channels by id.
    log.record_u32(9, 1, 0xdead_beef).unwrap();
    log.record_f32s(2, 10, &[1.5, -2.0]).unwrap();
    log.record(2, 11, b"abc").unwrap();
    let h = log.end_tick().unwrap();
    let f32s: Vec<u8> = [1.5f32, -2.0]
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    let want = spec_tick_hash(
        7,
        &[
            (9, &[(1, KIND_U32, &0xdead_beefu32.to_le_bytes())]),
            (2, &[(10, KIND_F32, &f32s), (11, KIND_BYTES, b"abc")]),
        ],
    );
    assert_eq!(h, want);
    // Pinned: EKIT-SYNCHASH v1 is fixed forever.
    assert_eq!(h, 0x818a_bdf9_6c70_05f2, "{h:#x}");
    assert_eq!(log.last_tick_hash(), h);
    let (c2, n2) = log.channel_hash(2).unwrap();
    assert_eq!(n2, 2);
    assert_ne!(c2, 0);
    assert_eq!(log.channel_hash(3), None);
}

#[test]
fn channel_order_does_not_matter_record_order_does() {
    let run = |order: &[(u32, u64)]| {
        let mut log = SyncLog::new(SyncOptions::default()).unwrap();
        log.begin_tick(0).unwrap();
        for &(c, e) in order {
            log.record_u64(c, e, e * 3).unwrap();
        }
        log.end_tick().unwrap()
    };
    let a = run(&[(1, 1), (2, 5), (1, 2)]);
    assert_eq!(a, run(&[(2, 5), (1, 1), (1, 2)]));
    assert_ne!(a, run(&[(1, 2), (2, 5), (1, 1)]));
}

#[test]
fn round_trip_keeps_every_record_and_name() {
    let mut log = SyncLog::new(SyncOptions::default()).unwrap();
    log.name_channel(1, "positions").unwrap();
    log.name_channel(40, "rng").unwrap();
    for t in 0..5u64 {
        log.begin_tick(t * 2).unwrap();
        for e in 0..3u64 {
            log.record_f32s(1, e, &[e as f32, t as f32, 0.5]).unwrap();
        }
        log.record_u64(40, NO_ENTITY, t * 77).unwrap();
        log.record_i32s(3, 9, &[-1, 2]).unwrap();
        log.record_i64s(3, 9, &[-5]).unwrap();
        log.record_f64(3, 9, 0.25).unwrap();
        log.end_tick().unwrap();
    }
    let bytes = log.to_vec();
    assert_eq!(bytes.len(), log.encoded_len());
    assert!(SyncFile::is_sync_file(&bytes));
    let f = SyncFile::parse(&bytes).unwrap();
    assert_eq!(f.ticks.len(), 5);
    assert_eq!(f.channel_name(1), Some("positions"));
    assert_eq!(f.channel_name(40), Some("rng"));
    assert_eq!(f.channel_name(3), None);
    assert_eq!(f.channel_label(3), "channel 3");
    let t = f.tick(4).unwrap();
    assert_eq!(t.records.len(), 7);
    assert_eq!(t.records[1].entity, 1);
    assert_eq!(t.records[1].kind, KIND_F32);
    assert_eq!(
        format_element(KIND_F32, &t.records[1].data, 1).unwrap(),
        "2.0 (0x40000000)"
    );
    assert_eq!(t.channel(1).unwrap().count, 3);
    let s = log.stats();
    assert_eq!((s.ticks_begun, s.ticks_stored, s.ticks_dropped), (5, 5, 0));
    // A tick that is still open is not in the file.
    log.begin_tick(100).unwrap();
    log.record_u32(1, 1, 1).unwrap();
    assert_eq!(SyncFile::parse(&log.to_vec()).unwrap().ticks.len(), 5);
}

#[test]
fn ring_keeps_the_last_ticks_and_wraps() {
    // Small storage, so blocks wrap around the end of the buffer.
    let mut log = SyncLog::new(opts(1000, 8, 0)).unwrap();
    let mut hashes = Vec::new();
    for t in 0..200u64 {
        log.begin_tick(t).unwrap();
        for e in 0..(t % 5) {
            log.record_u64s(t as u32 % 3, e, &[t, e]).unwrap();
        }
        hashes.push(log.end_tick().unwrap());
        let f = SyncFile::parse(&log.to_vec()).unwrap();
        assert!(f.ticks.len() <= 8);
        let last = f.ticks.last().unwrap();
        assert_eq!(last.tick, t);
        assert_eq!(last.hash, hashes[t as usize]);
        for w in f.ticks.windows(2) {
            assert_eq!(w[0].tick + 1, w[1].tick, "a ring keeps consecutive ticks");
        }
    }
    let s = log.stats();
    assert_eq!(s.ticks_begun, 200);
    assert_eq!(s.ticks_stored + s.ticks_dropped, 200);
    assert!(s.bytes_used <= 1000);
}

#[test]
fn a_full_log_keeps_its_first_ticks_and_keeps_hashing() {
    let mut log = SyncLog::new(opts(512, 0, 0)).unwrap();
    let mut stored_hashes = Vec::new();
    for t in 0..50u64 {
        log.begin_tick(t).unwrap();
        log.record(1, 0, &[t as u8; 40]).unwrap();
        stored_hashes.push(log.end_tick().unwrap());
    }
    let f = SyncFile::parse(&log.to_vec()).unwrap();
    assert!(!f.ticks.is_empty() && f.ticks.len() < 50);
    for (i, t) in f.ticks.iter().enumerate() {
        assert_eq!(t.tick, i as u64, "the first ticks are kept");
        assert_eq!(t.hash, stored_hashes[i]);
    }
    let s = log.stats();
    assert_eq!(s.ticks_stored as usize, f.ticks.len());
    assert_eq!(s.ticks_dropped, 50 - s.ticks_stored);
}

#[test]
fn a_tick_too_big_for_storage_keeps_its_hashes() {
    let mut log = SyncLog::new(opts(300, 4, 0)).unwrap();
    log.begin_tick(1).unwrap();
    log.record(1, 0, &[1u8; 100]).unwrap();
    log.record(1, 1, &[2u8; 200]).unwrap();
    let h = log.end_tick().unwrap();
    let f = SyncFile::parse(&log.to_vec()).unwrap();
    assert_eq!(f.ticks.len(), 1);
    let t = &f.ticks[0];
    assert_eq!(t.hash, h);
    assert_eq!(t.flags, TICK_RECORDS_DROPPED);
    assert!(t.records.is_empty() && !t.has_records());
    assert_eq!(t.channel(1).unwrap().count, 2);
    assert_eq!(log.stats().ticks_truncated, 1);
    assert_eq!(f.ticks_truncated, 1);
}

#[test]
fn hash_only_mode_names_the_tick_and_channel() {
    let run = |bug: bool| {
        let mut log = SyncLog::new(opts(4096, 0, FLAG_HASH_ONLY)).unwrap();
        log.name_channel(5, "hp").unwrap();
        for t in 0..10u64 {
            log.begin_tick(t).unwrap();
            log.record_u32(4, 0, t as u32).unwrap();
            let hp = if bug && t >= 6 { 99 } else { 100 };
            log.record_u32(5, 3, hp).unwrap();
            log.end_tick().unwrap();
        }
        SyncFile::parse(&log.to_vec()).unwrap()
    };
    let (a, b) = (run(false), run(true));
    assert!(a.ticks.iter().all(|t| t.records.is_empty()));
    let d = first_divergence(&a, &b);
    assert_eq!(d.found, Found::Diverged);
    assert_eq!((d.tick, d.channel, d.what), (6, 5, What::HashOnly));
    assert_eq!(d.ticks_agreeing, 6);
    assert_eq!(d.record_index, None);
    assert_eq!(d.by_channel.len(), 1);
    assert_eq!(d.by_channel[0].ticks_diverged, 4);
}

#[test]
fn canonical_nan_ignores_payloads() {
    let quiet = f32::from_bits(0x7fc0_0000);
    let other = f32::from_bits(0xffc0_0001);
    let one = |flags: u32, v: f32, w: f64| {
        let mut log = SyncLog::new(opts(4096, 0, flags)).unwrap();
        log.begin_tick(0).unwrap();
        log.record_f32(1, 0, v).unwrap();
        log.record_f64(1, 0, w).unwrap();
        let mut dec = [0u8; 20];
        dec[16..].copy_from_slice(&v.to_bits().to_le_bytes());
        log.record_kind(1, 0, KIND_DECISION, &dec).unwrap();
        log.record_kind(1, 0, KIND_F32, &v.to_bits().to_le_bytes())
            .unwrap();
        log.end_tick().unwrap()
    };
    let wq = f64::from_bits(0x7ff8_0000_0000_0000);
    let wo = f64::from_bits(0xfff8_0000_0000_0042);
    assert_ne!(one(0, quiet, wq), one(0, other, wo));
    assert_eq!(
        one(FLAG_CANONICAL_NAN, quiet, wq),
        one(FLAG_CANONICAL_NAN, other, wo)
    );
    // -0.0 and 0.0 are different bits either way.
    assert_ne!(
        one(FLAG_CANONICAL_NAN, 0.0, 0.0),
        one(FLAG_CANONICAL_NAN, -0.0, 0.0)
    );
}

#[test]
fn errors_change_nothing() {
    assert!(matches!(
        SyncLog::new(opts(10, 0, 0)),
        Err(SyncError::InvalidOptions(_))
    ));
    assert!(matches!(
        SyncLog::new(opts(4096, 0, 8)),
        Err(SyncError::InvalidOptions(_))
    ));
    let mut log = SyncLog::new(SyncOptions::default()).unwrap();
    assert_eq!(log.record_u32(1, 0, 0), Err(SyncError::NoTick));
    assert_eq!(log.end_tick(), Err(SyncError::NoTick));
    log.begin_tick(5).unwrap();
    assert_eq!(log.begin_tick(6), Err(SyncError::TickOpen));
    assert_eq!(log.name_channel(1, ""), Err(SyncError::BadName));
    assert_eq!(
        log.name_channel(1, &"x".repeat(MAX_NAME_LEN + 1)),
        Err(SyncError::BadName)
    );
    assert_eq!(
        log.record_kind(1, 0, KIND_F32, &[0, 0, 0]),
        Err(SyncError::BadLength)
    );
    assert_eq!(log.record_kind(1, 0, 99, &[0]), Err(SyncError::BadLength));
    for c in 0..MAX_CHANNELS as u32 {
        log.record_u32(c * 7919, 0, c).unwrap();
    }
    assert_eq!(log.record_u32(1, 0, 0), Err(SyncError::TooManyChannels));
    log.end_tick().unwrap();
    assert_eq!(
        log.begin_tick(5),
        Err(SyncError::TickOrder {
            previous: 5,
            tick: 5
        })
    );
    let mut small = [0u8; 10];
    assert!(matches!(
        log.write(&mut small),
        Err(SyncError::BufferTooSmall { .. })
    ));
    log.clear();
    log.begin_tick(0).unwrap();
    assert_eq!(log.channel_name(0), None);
}

fn file_of(f: impl Fn(&mut SyncLog, u64)) -> SyncFile {
    let mut log = SyncLog::new(SyncOptions::default()).unwrap();
    log.name_channel(1, "positions").unwrap();
    log.name_channel(2, "ai").unwrap();
    for t in 0..20 {
        log.begin_tick(t).unwrap();
        f(&mut log, t);
        log.end_tick().unwrap();
    }
    SyncFile::parse(&log.to_vec()).unwrap()
}

#[test]
fn first_divergence_names_tick_channel_entity_and_value() {
    let sim = |bug: bool| {
        move |log: &mut SyncLog, t: u64| {
            for e in [3u64, 4, 5] {
                let mut x = (t * e) as f32 * 0.5;
                if bug && t >= 12 && e == 4 {
                    x += 1e-3;
                }
                log.record_f32s(1, e, &[x, 1.0]).unwrap();
            }
            let verb: u32 = if bug && t >= 13 { 2 } else { 1 };
            let mut dec = [0u8; 20];
            dec[4..8].copy_from_slice(&verb.to_le_bytes());
            log.record_kind(2, 4, KIND_DECISION, &dec).unwrap();
        }
    };
    let (a, b) = (file_of(sim(false)), file_of(sim(true)));
    assert_eq!(first_divergence(&a, &a.clone()).found, Found::Same);
    let d = first_divergence(&a, &b);
    assert_eq!(d.found, Found::Diverged);
    assert_eq!((d.tick, d.channel, d.what), (12, 1, What::Bytes));
    assert_eq!(d.record_index, Some(1));
    assert_eq!(d.entity, (Some(4), Some(4)));
    assert_eq!(d.element_index, Some(0));
    assert_eq!(d.byte_offset, Some(0));
    let (va, vb) = d.values.clone().unwrap();
    assert_eq!(va, "24.0 (0x41c00000)");
    assert!(vb.starts_with("24.001"), "{vb}");
    assert_eq!(d.bits.unwrap().0, 24.0f32.to_bits() as u64);
    // Positions diverge first, the AI one tick later.
    assert_eq!(d.by_channel.len(), 2);
    assert_eq!(
        (d.by_channel[0].channel, d.by_channel[0].first_tick),
        (1, 12)
    );
    assert_eq!(
        (d.by_channel[1].channel, d.by_channel[1].first_tick),
        (2, 13)
    );
    let text = d.to_text(&a, &b, "a.ekitsync", "b.ekitsync");
    assert!(
        text.contains("DESYNC at tick 12 on 'positions' (channel 1): value"),
        "{text}"
    );
    assert!(
        text.contains("tick       13  'ai' (channel 2, AI)"),
        "{text}"
    );

    // The AI channel's decision is decoded field by field.
    let only_ai = |bug: bool| {
        file_of(move |log, t| {
            let verb: u32 = if bug && t == 3 { 2 } else { 1 };
            let mut dec = [0xffu8; 20];
            dec[4..8].copy_from_slice(&verb.to_le_bytes());
            dec[16..20].copy_from_slice(&0.5f32.to_bits().to_le_bytes());
            log.record_kind(2, 8, KIND_DECISION, &dec).unwrap();
        })
    };
    let d = first_divergence(&only_ai(false), &only_ai(true));
    assert_eq!((d.tick, d.byte_offset, d.bits), (3, Some(4), Some((1, 2))));
    assert_eq!(
        d.values.unwrap().0,
        "verb - action 1 target - waypoint - score 0.5"
    );
}

#[test]
fn first_divergence_spots_another_iteration_order() {
    let order = |bug: bool| {
        file_of(move |log, t| {
            let mut ids = [1u64, 2, 3];
            if bug && t >= 9 {
                ids.reverse();
            }
            for e in ids {
                log.record_u32(1, e, 10).unwrap();
            }
        })
    };
    let d = first_divergence(&order(false), &order(true));
    assert_eq!(
        (d.tick, d.what, d.entity),
        (9, What::Entity, (Some(1), Some(3)))
    );
    assert!(d.notes[0].contains("another order"), "{:?}", d.notes);
}

#[test]
fn first_divergence_counts_and_missing_channels() {
    let a = file_of(|log, _| log.record_u32(1, 1, 1).unwrap());
    let b = file_of(|log, t| {
        log.record_u32(1, 1, 1).unwrap();
        if t >= 4 {
            log.record_u32(1, 2, 1).unwrap();
        }
        if t >= 2 {
            log.record_u32(9, 0, 0).unwrap();
        }
    });
    let d = first_divergence(&a, &b);
    assert_eq!((d.tick, d.channel, d.what), (2, 9, What::ChannelMissing));
    assert_eq!(d.count, (0, 1));
    let b2 = file_of(|log, t| {
        log.record_u32(1, 1, 1).unwrap();
        if t >= 4 {
            log.record_u32(1, 2, 1).unwrap();
        }
    });
    let d = first_divergence(&a, &b2);
    assert_eq!(
        (d.tick, d.what, d.record_index),
        (4, What::RecordCount, Some(1))
    );
    assert_eq!(d.entity, (None, Some(2)));
}

#[test]
fn rings_of_other_windows_line_up_by_tick() {
    let ring = |n: u32, ticks: u64| {
        let mut log = SyncLog::new(opts(1 << 16, n, 0)).unwrap();
        for t in 0..ticks {
            log.begin_tick(t).unwrap();
            log.record_u64(1, 0, t).unwrap();
            log.end_tick().unwrap();
        }
        SyncFile::parse(&log.to_vec()).unwrap()
    };
    let d = first_divergence(&ring(10, 100), &ring(25, 95));
    assert_eq!(d.found, Found::Same);
    assert_eq!((d.common_ticks, d.only_a, d.only_b), (5, 5, 20));
    let d = first_divergence(&ring(10, 100), &ring(10, 50));
    assert_eq!(d.found, Found::NoOverlap);
    let one = ring(1, 1);
    let text = first_divergence(&one, &one).to_text(&one, &one, "a", "b");
    assert!(text.contains("IN SYNC"), "{text}");
}

#[test]
fn damaged_files_are_refused() {
    let mut log = SyncLog::new(SyncOptions::default()).unwrap();
    log.begin_tick(0).unwrap();
    log.record_u32(1, 1, 1).unwrap();
    log.end_tick().unwrap();
    let good = log.to_vec();
    assert!(SyncFile::parse(&good).is_ok());
    assert_eq!(SyncFile::parse(b"EKREPLAY..."), Err(FileError::BadMagic));
    assert_eq!(SyncFile::parse(&good[..20]), Err(FileError::Truncated));
    let mut v3 = good.clone();
    v3[8] = 3;
    assert_eq!(SyncFile::parse(&v3), Err(FileError::UnsupportedVersion(3)));
    let mut flip = good.clone();
    let n = flip.len();
    flip[n - 12] ^= 1;
    assert_eq!(SyncFile::parse(&flip), Err(FileError::Checksum));
    // A consistent checksum over inconsistent content.
    let mut bad = good.clone();
    let n = bad.len();
    bad[n - 9] ^= 1; // the last summary's hash
    let sum = fnv1a(FNV_OFFSET, &bad[..n - 8]);
    bad[n - 8..].copy_from_slice(&sum.to_le_bytes());
    assert!(matches!(SyncFile::parse(&bad), Err(FileError::Corrupt(_))));
}

/// The fuzz target's seeds (`fuzz/corpus/sync_file/`): small files of every
/// shape. Rewrite them with `EKIT_WRITE_SYNC_CORPUS=1 cargo test -p
/// ekit-sync --test sync seeds`; without it, check they still parse.
#[test]
fn seeds_for_the_fuzz_corpus() {
    let shape = |o: SyncOptions, ticks: u64| {
        let mut log = SyncLog::new(o).unwrap();
        log.name_channel(1, "positions").unwrap();
        if o.capacity_bytes == 4097 {
            log.describe_channel(1, ROLE_HOST, "x,y").unwrap();
            log.describe_channel(4, ROLE_AI, "").unwrap();
        }
        for t in 0..ticks {
            log.begin_tick(t).unwrap();
            log.record_f32s(1, t % 3, &[t as f32, 0.5]).unwrap();
            log.record_u64(2, NO_ENTITY, t * 7).unwrap();
            log.record(3, 1, &[t as u8; 5]).unwrap();
            let mut dec = [0u8; 20];
            dec[4] = t as u8;
            log.record_kind(4, 2, KIND_DECISION, &dec).unwrap();
            log.end_tick().unwrap();
        }
        log.to_vec()
    };
    let seeds = [
        ("full.ekitsync", shape(opts(4096, 0, 0), 4)),
        (
            "hash_only.ekitsync",
            shape(opts(4096, 0, FLAG_HASH_ONLY), 4),
        ),
        ("ring.ekitsync", shape(opts(600, 3, FLAG_CANONICAL_NAN), 9)),
        ("small_ring.ekitsync", shape(opts(256, 2, 0), 3)),
        ("empty.ekitsync", shape(opts(256, 0, 0), 0)),
        // Version 2: described channels (4097 asks `shape` to describe).
        ("described.ekitsync", shape(opts(4097, 0, 0), 3)),
    ];
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fuzz/corpus/sync_file");
    for (name, bytes) in &seeds {
        SyncFile::parse(bytes).unwrap();
        if std::env::var_os("EKIT_WRITE_SYNC_CORPUS").is_some() {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(name), bytes).unwrap();
        } else if let Ok(on_disk) = std::fs::read(dir.join(name)) {
            assert_eq!(&on_disk, bytes, "{name} changed: rewrite the seeds");
        }
    }
}
