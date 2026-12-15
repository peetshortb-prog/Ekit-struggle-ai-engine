//! Host-state channels: a game records its own state next to the AI's
//! decisions, and the first-divergence report says plainly whether the
//! first difference is the AI or not (the role is inferred from the
//! records). Also the `EKIT-SYNC-TEXT 1` interchange that imports other
//! tools' data, with field names.

use ekit_sync::*;

/// One NPC decision row as the tracer stores it (`KIND_DECISION`).
fn decision(verb: u32, action: u32, target: u32, score: f32) -> [u8; 20] {
    let mut r = [0u8; 20];
    r[0..4].copy_from_slice(&verb.to_le_bytes());
    r[4..8].copy_from_slice(&action.to_le_bytes());
    r[8..12].copy_from_slice(&target.to_le_bytes());
    r[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    r[16..20].copy_from_slice(&score.to_bits().to_le_bytes());
    r
}

const PHYSICS: u32 = 1;
const PLAYER2: u32 = 2;
const INPUTS: u32 = 3;
const AI: u32 = 4;

/// Which part of the simulation machine B gets wrong, and from which tick.
#[derive(Clone, Copy, Default)]
struct Bugs {
    physics_at: Option<u64>,
    ai_at: Option<u64>,
    input_at: Option<u64>,
    /// Record the AI before the game state in each tick.
    ai_first: bool,
}

/// A small lockstep game: inputs, physics, one player's position and the
/// AI's decisions for two NPCs, every tick.
fn game(bugs: Bugs, flags: u32) -> SyncFile {
    let mut log = SyncLog::new(SyncOptions {
        flags,
        ..SyncOptions::default()
    })
    .unwrap();
    log.name_channel(PHYSICS, "physics").unwrap();
    log.name_channel(PLAYER2, "players[2].pos").unwrap();
    log.name_channel(INPUTS, "inputs").unwrap();
    log.name_channel(AI, "ai").unwrap();
    let on = |at: Option<u64>, t: u64| at.is_some_and(|a| t >= a);
    for t in 0..10u64 {
        log.begin_tick(t).unwrap();
        let input = if on(bugs.input_at, t) { 9 } else { 1 };
        log.record_u32s(INPUTS, NO_ENTITY, &[input, t as u32])
            .unwrap();
        let ai = |log: &mut SyncLog| {
            for npc in [7u64, 8] {
                let action = if npc == 7 && on(bugs.ai_at, t) { 5 } else { 2 };
                log.record_kind(AI, npc, KIND_DECISION, &decision(1, action, 3, 0.75))
                    .unwrap();
            }
        };
        if bugs.ai_first {
            ai(&mut log);
        }
        let vy = if on(bugs.physics_at, t) { 1.25 } else { 1.5 };
        log.record_f32s(PHYSICS, 100, &[t as f32, 2.0, 0.5, vy])
            .unwrap();
        log.record_f32s(PLAYER2, 2, &[t as f32 * 0.5, 4.0]).unwrap();
        if !bugs.ai_first {
            ai(&mut log);
        }
        log.end_tick().unwrap();
    }
    SyncFile::parse(&log.to_vec()).unwrap()
}

/// `f` through `EKIT-SYNC-TEXT 1` with field names on its channels: what
/// an exporter that knows its fields writes.
fn with_fields(f: &SyncFile) -> SyncFile {
    let text = f
        .to_text()
        .replace("channel 1 physics", "channel 1 physics x,y,vx,vy")
        .replace("channel 2 players[2].pos", "channel 2 players[2].pos x,y")
        .replace("channel 3 inputs", "channel 3 inputs buttons,stick");
    SyncFile::from_text(&text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

fn compare(bugs: Bugs, fields: bool) -> (Divergence, String) {
    let same = Bugs {
        ai_first: bugs.ai_first,
        ..Bugs::default()
    };
    let (mut a, mut b) = (game(same, 0), game(bugs, 0));
    if fields {
        (a, b) = (with_fields(&a), with_fields(&b));
    }
    let d = first_divergence(&a, &b);
    let text = d.to_text(&a, &b, "host", "client");
    (d, text)
}

#[test]
fn a_host_channel_divergence_is_found_at_its_tick_and_is_not_the_ai() {
    let (d, text) = compare(
        Bugs {
            physics_at: Some(6),
            ..Bugs::default()
        },
        true,
    );
    assert_eq!(d.found, Found::Diverged);
    assert_eq!(d.tick, 6);
    assert_eq!(d.channel, PHYSICS);
    assert_eq!(d.culprit, Culprit::Host);
    assert_eq!(d.element_index, Some(3));
    assert_eq!(d.field.as_deref(), Some("vy"));
    let (va, vb) = d.values.clone().unwrap();
    assert!(va.starts_with("1.5 "), "{va}");
    assert!(vb.starts_with("1.25 "), "{vb}");
    assert!(
        text.contains(
            "VERDICT: not the AI: game state channel 'physics' differs first, field 'vy'"
        ),
        "{text}"
    );
    assert!(
        text.contains("A 1.5 (0x3fc00000), B 1.25 (0x3fa00000)"),
        "{text}"
    );
    assert!(
        text.contains("holds no Fatelock decision records, so it is taken for game state"),
        "{text}"
    );
    // The binary files store no field names: the same verdict, no field.
    let (d, text) = compare(
        Bugs {
            physics_at: Some(6),
            ..Bugs::default()
        },
        false,
    );
    assert_eq!((d.tick, d.channel, d.culprit), (6, PHYSICS, Culprit::Host));
    assert_eq!(d.field, None);
    assert!(
        text.contains(
            "VERDICT: not the AI: game state channel 'physics' differs first (A 1.5 (0x3fc00000)"
        ),
        "{text}"
    );
}

#[test]
fn an_ai_divergence_is_still_attributed_to_the_npc() {
    let (d, text) = compare(
        Bugs {
            ai_at: Some(4),
            ..Bugs::default()
        },
        true,
    );
    assert_eq!(d.tick, 4);
    assert_eq!(d.channel, AI);
    assert_eq!(d.culprit, Culprit::Ai);
    assert_eq!(d.entity, (Some(7), Some(7)));
    assert_eq!(d.field.as_deref(), Some("action"));
    assert!(
        text.contains(
            "VERDICT: the AI: decision channel 'ai' differs first, entity 7, field 'action'"
        ),
        "{text}"
    );
    assert!(
        text.contains("everything recorded before it agrees (game state)"),
        "{text}"
    );
    assert!(
        text.contains("holds Fatelock decision or AI-hash records, so it is taken for the AI's"),
        "{text}"
    );
}

#[test]
fn inputs_that_differ_first_are_not_the_ais_decisions() {
    // An input channel holds no decision records: it is taken for game
    // state, and the verdict is "not the AI".
    let (d, text) = compare(
        Bugs {
            input_at: Some(2),
            ai_at: Some(2),
            physics_at: Some(2),
            ..Bugs::default()
        },
        true,
    );
    assert_eq!((d.tick, d.channel), (2, INPUTS));
    assert_eq!(d.culprit, Culprit::Host);
    assert_eq!(d.field.as_deref(), Some("buttons"));
    assert!(
        text.contains("VERDICT: not the AI: game state channel 'inputs' differs first"),
        "{text}"
    );
}

#[test]
fn mixed_divergences_report_whichever_came_first() {
    // Game state first by ticks.
    let (d, _) = compare(
        Bugs {
            physics_at: Some(3),
            ai_at: Some(6),
            ..Bugs::default()
        },
        true,
    );
    assert_eq!((d.tick, d.culprit), (3, Culprit::Host));
    let ai = d.by_channel.iter().find(|c| c.channel == AI).unwrap();
    assert_eq!(ai.first_tick, 6);
    // The AI first by ticks.
    let (d, _) = compare(
        Bugs {
            physics_at: Some(6),
            ai_at: Some(3),
            ..Bugs::default()
        },
        true,
    );
    assert_eq!((d.tick, d.culprit), (3, Culprit::Ai));
    // The same tick: the order the game recorded in decides.
    let (d, text) = compare(
        Bugs {
            physics_at: Some(5),
            ai_at: Some(5),
            ..Bugs::default()
        },
        true,
    );
    assert_eq!((d.tick, d.culprit), (5, Culprit::Host));
    assert!(
        text.contains("also differing this tick: 'ai' (channel 4, AI)"),
        "{text}"
    );
    let (d, _) = compare(
        Bugs {
            physics_at: Some(5),
            ai_at: Some(5),
            ai_first: true,
            ..Bugs::default()
        },
        true,
    );
    assert_eq!((d.tick, d.culprit), (5, Culprit::Ai));
}

/// A log of the AI's decisions (they differ from tick 3), with game state
/// recorded only from tick `state_from` on (never with `None`).
fn ai_only(action_at_3: u32, state_from: Option<u64>) -> SyncFile {
    let mut log = SyncLog::new(SyncOptions::default()).unwrap();
    log.name_channel(AI, "ai").unwrap();
    log.name_channel(PHYSICS, "physics").unwrap();
    for t in 0..6u64 {
        log.begin_tick(t).unwrap();
        if state_from.is_some_and(|f| t >= f) {
            log.record_f32s(PHYSICS, 100, &[1.0, 2.0]).unwrap();
        }
        let action = if t >= 3 { action_at_3 } else { 2 };
        log.record_kind(AI, 7, KIND_DECISION, &decision(1, action, 3, 0.75))
            .unwrap();
        log.end_tick().unwrap();
    }
    SyncFile::parse(&log.to_vec()).unwrap()
}

#[test]
fn an_ai_only_trace_does_not_claim_the_game_state_agrees() {
    // No game state at all, or game state only after the AI diverged.
    for state_from in [None, Some(4)] {
        let (a, b) = (ai_only(2, state_from), ai_only(5, state_from));
        let d = first_divergence(&a, &b);
        assert_eq!((d.tick, d.channel, d.culprit), (3, AI, Culprit::Ai));
        let text = d.to_text(&a, &b, "host", "client");
        assert!(
            text.contains("VERDICT: the AI channel 'ai' differs first, entity 7, field 'action'"),
            "{text}"
        );
        assert!(
            text.contains(
                "no game state was recorded in both files at or before this tick, so the cause \
                 may be upstream"
            ),
            "{text}"
        );
        assert!(
            !text.contains("everything recorded before it agrees"),
            "{text}"
        );
    }
    // Game state recorded in both files from the divergent tick: it agrees.
    let (a, b) = (ai_only(2, Some(3)), ai_only(5, Some(3)));
    let d = first_divergence(&a, &b);
    let text = d.to_text(&a, &b, "host", "client");
    assert!(
        text.contains("everything recorded before it agrees (game state)"),
        "{text}"
    );
}

#[test]
fn hash_only_files_cannot_tell_the_role_and_say_when_the_order_is_unknown() {
    let bugs = Bugs {
        physics_at: Some(5),
        ai_at: Some(5),
        ..Bugs::default()
    };
    let a = game(Bugs::default(), FLAG_HASH_ONLY);
    let b = game(bugs, FLAG_HASH_ONLY);
    let d = first_divergence(&a, &b);
    assert_eq!(
        (d.tick, d.channel, d.culprit),
        (5, PHYSICS, Culprit::Unknown)
    );
    let text = d.to_text(&a, &b, "a", "b");
    assert!(
        text.contains("VERDICT: unknown: channel 'physics' differs first, but neither file"),
        "{text}"
    );
    assert!(
        text.contains("which came first within tick 5 is unknown"),
        "{text}"
    );
    assert!(text.contains("'ai' (channel 4, role unknown)"), "{text}");
}

#[test]
fn file_to_vec_is_what_the_log_wrote() {
    for flags in [0, FLAG_HASH_ONLY, FLAG_CANONICAL_NAN] {
        let mut log = SyncLog::new(SyncOptions {
            flags,
            capacity_bytes: 4096,
            ring_ticks: 5,
        })
        .unwrap();
        log.name_channel(2, "pos").unwrap();
        for t in 0..20u64 {
            log.begin_tick(t).unwrap();
            log.record_u64(1, t, t * 3).unwrap();
            log.record_f32s(2, NO_ENTITY, &[t as f32, -0.0]).unwrap();
            log.end_tick().unwrap();
        }
        let bytes = log.to_vec();
        let f = SyncFile::parse(&bytes).unwrap();
        assert_eq!(f.to_vec(), bytes);
        // And through the text form: the same ticks again.
        assert_eq!(SyncFile::from_text(&f.to_text()).unwrap().ticks, f.ticks);
    }
}

// ------------------------------------------------------------------ text

#[test]
fn text_round_trips_full_and_hash_only_files() {
    for flags in [0, FLAG_HASH_ONLY, FLAG_CANONICAL_NAN] {
        let plain = game(
            Bugs {
                physics_at: Some(3),
                ..Bugs::default()
            },
            flags,
        );
        let a = with_fields(&plain);
        assert_eq!(a.field_names.len(), 3);
        let text = a.to_text();
        let back = SyncFile::from_text(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        assert_eq!(back, a);
        assert_eq!(back.ticks, plain.ticks);
        assert_eq!(back.channels, plain.channels);
        assert_eq!(back.flags & FLAG_HASH_ONLY, plain.flags & FLAG_HASH_ONLY);
        // And the binary file of the import parses to the same, minus the
        // field names a .ekitsync file does not store.
        let mut stored = back.clone();
        stored.field_names.clear();
        assert_eq!(SyncFile::parse(&back.to_vec()).unwrap(), stored);
    }
}

#[test]
fn text_keeps_every_kind_and_odd_floats() {
    let mut log = SyncLog::new(SyncOptions::default()).unwrap();
    log.begin_tick(1).unwrap();
    log.record(1, 0, b"\x00\xffab").unwrap();
    log.record(1, 1, b"").unwrap();
    log.record_u32s(2, 2, &[0, u32::MAX]).unwrap();
    log.record_u64s(2, 3, &[u64::MAX]).unwrap();
    log.record_i32s(3, 4, &[-1, i32::MIN]).unwrap();
    log.record_i64s(3, 5, &[i64::MIN]).unwrap();
    log.record_f32s(
        4,
        6,
        &[-0.0, f32::from_bits(0x7fc0_1234), f32::INFINITY, 0.1],
    )
    .unwrap();
    log.record_f64s(4, 7, &[-0.0, f64::from_bits(0x7ff8_0000_0000_0042), 1e-310])
        .unwrap();
    log.record_kind(5, 8, KIND_DECISION, &decision(1, 2, u32::MAX, f32::NAN))
        .unwrap();
    log.record_kind(5, NO_ENTITY, KIND_AIHASH, &0x1234u64.to_le_bytes())
        .unwrap();
    log.end_tick().unwrap();
    let f = SyncFile::parse(&log.to_vec()).unwrap();
    let back = SyncFile::from_text(&f.to_text()).unwrap();
    assert_eq!(back.ticks, f.ticks);
}

const HOST_TEXT: &str = "\
ekit-sync-text 1
# per-system checksums exported from another engine
channel 1 physics
channel 2 players[2].pos x,y
channel * npc-actions
tick 10
r physics - u64 0x1111
r 2 2 f32 1.5 4
r npc-actions 7 u32 3
tick 11
r physics - u64 0x2222
r 2 2 f32 2 4
r npc-actions 7 u32 3
";

#[test]
fn hand_written_text_imports_and_compares() {
    let a = SyncFile::from_text(HOST_TEXT).unwrap();
    let b = SyncFile::from_text(&HOST_TEXT.replace("r 2 2 f32 2 4", "r 2 2 f32 2.5 4")).unwrap();
    assert_eq!(a.ticks.len(), 2);
    // The header reads in any case.
    let upper = HOST_TEXT.replacen("ekit-sync-text 1", "EKIT-SYNC-TEXT 1", 1);
    assert_ne!(upper, HOST_TEXT);
    assert_eq!(SyncFile::from_text(&upper).unwrap(), a);
    // `*` ids come from the name, the same on every machine.
    let id = channel_id_for(b"npc-actions");
    assert_eq!(a.channel_name(id), Some("npc-actions"));
    let d = first_divergence(&a, &b);
    assert_eq!((d.tick, d.channel, d.culprit), (11, 2, Culprit::Host));
    assert_eq!(d.field.as_deref(), Some("x"));
    let text = d.to_text(&a, &b, "a", "b");
    assert!(
        text.contains("not the AI: game state channel 'players[2].pos' differs first, field 'x'"),
        "{text}"
    );
    // The import writes a version 1 file the rest of the toolchain reads;
    // the field names stay in the text.
    let bytes = a.to_vec();
    assert_eq!(&bytes[8..12], &FORMAT_VERSION.to_le_bytes());
    let back = SyncFile::parse(&bytes).unwrap();
    assert!(back.field_names.is_empty());
    assert_eq!((&back.channels, &back.ticks), (&a.channels, &a.ticks));
    let d = first_divergence(&back, &SyncFile::parse(&b.to_vec()).unwrap());
    assert_eq!((d.tick, d.channel, d.field), (11, 2, None));
}

#[test]
fn bad_text_names_the_line() {
    for (text, want) in [
        ("ekit-sync-text 2\n", "line 1"),
        ("EKIT-SYNC-TEXT 1 extra\n", "line 1"),
        ("hello\n", "line 1"),
        ("ekit-sync-text 1\nr 1 - u32 1\n", "line 2"),
        ("ekit-sync-text 1\ntick 1\nr 9 - u32 1\n", "line 3"),
        (
            "ekit-sync-text 1\nchannel 1 p\ntick 1\nr p - f32 x\n",
            "line 4",
        ),
        ("ekit-sync-text 1\nchannel 1 p x,,y\n", "line 2"),
        ("ekit-sync-text 1\nchannel 1 host p a b\n", "line 2"),
        ("ekit-sync-text 1\nchannel 1 123\n", "line 2"),
        ("ekit-sync-text 1\ntick 2\ntick 1\n", "line 3"),
        (
            "ekit-sync-text 1\nchannel 1 p\ntick 1\nr p - aihash 1 2\n",
            "line 4",
        ),
        (
            "ekit-sync-text 1\nchannel 1 p\ntick 1\nr p - u32 1\nsum p 1 0x5\n",
            "line 5",
        ),
    ] {
        let e = SyncFile::from_text(text).unwrap_err().to_string();
        assert!(e.contains(want), "{text:?}: {e}");
    }
    // What a version 1 writer may not write: a name over 63 bytes.
    let long = format!("ekit-sync-text 1\nchannel 1 {}\n", "n".repeat(64));
    let e = SyncFile::from_text(&long).unwrap_err().to_string();
    assert!(e.contains("line 2"), "{e}");
}

/// What a Tickwise exporter writes (docs/sync-tracer.md): one channel per
/// state-dump path (`*` ids from the path), the per-tick light hash, and
/// the input frames on their own channel.
fn tickwise_export(vx: &str, input: &str) -> String {
    format!(
        "ekit-sync-text 1
channel * tickwise.input
channel * tickwise.light_hash
channel * players[2].velocity.x
channel * players[2].alive
channel * players.len
tick 120
r tickwise.input - bytes 0a01
r tickwise.light_hash - u64 0x9e3779b97f4a7c15
r players[2].velocity.x - f32 3.5
r players[2].alive - u32 1
r players.len - u64 4
tick 121
r tickwise.input - bytes {input}
r tickwise.light_hash - u64 0x1234
r players[2].velocity.x - f32 {vx}
r players[2].alive - u32 1
r players.len - u64 4
"
    )
}

#[test]
fn a_tickwise_style_export_names_the_dump_path_or_the_inputs() {
    let a = SyncFile::from_text(&tickwise_export("3.5", "0a01")).unwrap();
    let state = SyncFile::from_text(&tickwise_export("3.25", "0a01")).unwrap();
    let d = first_divergence(&a, &state);
    assert_eq!((d.tick, d.culprit), (121, Culprit::Host));
    assert_eq!(d.channel, channel_id_for(b"players[2].velocity.x"));
    let text = d.to_text(&a, &state, "a", "b");
    assert!(
        text.contains("not the AI: game state channel 'players[2].velocity.x' differs first"),
        "{text}"
    );
    let inputs = SyncFile::from_text(&tickwise_export("3.25", "0a02")).unwrap();
    let d = first_divergence(&a, &inputs);
    assert_eq!((d.tick, d.culprit), (121, Culprit::Host));
    assert_eq!(d.channel, channel_id_for(b"tickwise.input"));
    assert_eq!(d.byte_offset, Some(1));
    // Round trip through the binary file.
    assert_eq!(SyncFile::parse(&a.to_vec()).unwrap(), a);
}

// ------------------------------------------------------- review fixes

#[test]
fn a_canonical_nan_import_hashes_and_stores_like_the_log() {
    let nan32 = [0x7fc0_0001u32, 0xffc0_0000, 0x7f80_0001];
    let nan64 = 0x7ff8_0000_0000_0042u64;
    let mut log = SyncLog::new(SyncOptions {
        flags: FLAG_CANONICAL_NAN,
        ..SyncOptions::default()
    })
    .unwrap();
    log.name_channel(1, "p").unwrap();
    log.begin_tick(1).unwrap();
    log.record_f32s(1, 1, &nan32.map(f32::from_bits)).unwrap();
    log.record_f64s(1, 2, &[f64::from_bits(nan64), 0.5])
        .unwrap();
    let mut row = decision(1, 2, 3, 0.0);
    row[16..].copy_from_slice(&0x7fc0_0005u32.to_le_bytes());
    log.record_kind(1, 3, KIND_DECISION, &row).unwrap();
    log.end_tick().unwrap();
    let logged = SyncFile::parse(&log.to_vec()).unwrap();
    let text = "ekit-sync-text 1
flags 2
channel 1 p
tick 1
r p 1 f32 0x7fc00001 0xffc00000 0x7f800001
r p 2 f64 0x7ff8000000000042 0.5
r p 3 decision 1 2 3 - 0x7fc00005
";
    let imported = SyncFile::from_text(text).unwrap();
    assert_eq!(imported.ticks, logged.ticks);
    // A plain `nan` and a NaN with a payload are the same under flags 2.
    let plain = SyncFile::from_text(&text.replace("0x7fc00001", "nan")).unwrap();
    assert_eq!(first_divergence(&imported, &plain).found, Found::Same);
    // Without the flag the payloads are kept, and they differ.
    let raw = SyncFile::from_text(&text.replace("flags 2\n", "")).unwrap();
    assert_ne!(raw.ticks, logged.ticks);
}

#[test]
fn names_the_text_form_cannot_carry_are_written_unnamed() {
    let mut log = SyncLog::new(SyncOptions::default()).unwrap();
    let names = ["my chan", "-", "123", "0x10", "ok", "ok"];
    for (i, n) in names.iter().enumerate() {
        log.name_channel(i as u32 + 1, n).unwrap();
    }
    log.begin_tick(1).unwrap();
    for i in 1..=names.len() as u32 {
        log.record_u32(i, 1, i).unwrap();
    }
    log.end_tick().unwrap();
    let f = SyncFile::parse(&log.to_vec()).unwrap();
    let text = f.to_text();
    let back = SyncFile::from_text(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    // Ticks, records and hashes round-trip; names it cannot carry do not.
    assert_eq!(back.ticks, f.ticks);
    let got: Vec<&str> = back.channels.iter().map(|c| c.1.as_str()).collect();
    assert_eq!(got, ["", "", "", "", "ok", ""]);
    assert!(back.field_names.is_empty());
    // And `from_text` refuses such names on a channel line.
    for bad in ["123", "0x10", "-0"] {
        let t = format!("ekit-sync-text 1\nchannel 1 {bad}\n");
        if bad == "-0" {
            assert!(SyncFile::from_text(&t).is_ok(), "{bad}");
        } else {
            let e = SyncFile::from_text(&t).unwrap_err().to_string();
            assert!(e.contains("line 2"), "{bad}: {e}");
        }
    }
}

#[test]
fn numbers_take_no_plus_sign() {
    for v in [
        "u32 +5", "u64 +5", "i32 +5", "i64 +5", "f32 +1.5", "f64 +1.5", "bytes +f", "u32 0x+5",
        "i32 --5", "bytes 0g", "u32 5x", "i32 0x",
    ] {
        let t = format!("ekit-sync-text 1\nchannel 1 p\ntick 1\nr p - {v}\n");
        let e = SyncFile::from_text(&t).unwrap_err().to_string();
        assert!(e.contains("line 4"), "{v}: {e}");
    }
    for bad_line in ["tick +1", "r p +1 u32 1"] {
        let t = format!("ekit-sync-text 1\nchannel 1 p\ntick 0\n{bad_line}\n");
        assert!(SyncFile::from_text(&t).is_err(), "{bad_line}");
    }
    let ok = "ekit-sync-text 1\nchannel 1 p\ntick 1\nr p - i32 -5 0xffffffff\nr p - f32 -1.5 nan\n";
    let f = SyncFile::from_text(ok).unwrap();
    assert_eq!(
        f.ticks[0].records[0].data,
        [(-5i32).to_le_bytes(), [0xff; 4]].concat()
    );
}

#[test]
fn to_text_of_a_record_with_a_bad_length_does_not_panic() {
    let mut f =
        SyncFile::from_text("ekit-sync-text 1\nchannel 1 p\ntick 1\nr p - u32 1\n").unwrap();
    for kind in [
        KIND_U32,
        KIND_U64,
        KIND_I32,
        KIND_I64,
        KIND_F32,
        KIND_F64,
        KIND_DECISION,
        KIND_AIHASH,
    ] {
        f.ticks[0].records[0].kind = kind;
        f.ticks[0].records[0].data = vec![
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
        ];
        let text = f.to_text();
        assert!(text.contains("\nr 1 - "), "{text}");
    }
}
