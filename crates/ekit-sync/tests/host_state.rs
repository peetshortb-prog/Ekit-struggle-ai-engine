//! Host-state channels: a game describes its own channels (game state,
//! inputs, AI decisions; optional field names), and the first-divergence
//! report says plainly whether the first difference is the AI or not.
//! Also the `EKIT-SYNC-TEXT 1` interchange that imports other tools' data.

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
fn game(bugs: Bugs, describe: bool, flags: u32) -> SyncFile {
    let mut log = SyncLog::new(SyncOptions {
        flags,
        ..SyncOptions::default()
    })
    .unwrap();
    log.name_channel(PHYSICS, "physics").unwrap();
    log.name_channel(PLAYER2, "players[2].pos").unwrap();
    log.name_channel(INPUTS, "inputs").unwrap();
    log.name_channel(AI, "ai").unwrap();
    if describe {
        log.describe_channel(PHYSICS, ROLE_HOST, "x,y,vx,vy")
            .unwrap();
        log.describe_channel(PLAYER2, ROLE_HOST, "x,y").unwrap();
        log.describe_channel(INPUTS, ROLE_INPUT, "buttons,stick")
            .unwrap();
        log.describe_channel(AI, ROLE_AI, "").unwrap();
    }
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

fn compare(bugs: Bugs, describe: bool) -> (Divergence, String) {
    let same = Bugs {
        ai_first: bugs.ai_first,
        ..Bugs::default()
    };
    let a = game(same, describe, 0);
    let b = game(bugs, describe, 0);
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
    assert!(!d.role_inferred);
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
        text.contains("everything recorded before it agrees (game state and inputs)"),
        "{text}"
    );
}

#[test]
fn inputs_that_differ_first_are_not_the_ais_decisions() {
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
    assert_eq!(d.culprit, Culprit::Input);
    assert_eq!(d.field.as_deref(), Some("buttons"));
    assert!(
        text.contains("VERDICT: not the AI: inputs differ first"),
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

#[test]
fn undescribed_channels_are_inferred_and_say_so() {
    // Decision records make a channel the AI's without a description.
    let (d, _) = compare(
        Bugs {
            ai_at: Some(4),
            ..Bugs::default()
        },
        false,
    );
    assert_eq!(d.culprit, Culprit::Ai);
    assert!(d.role_inferred);
    // Anything else is taken for game state, and the report says it guessed.
    let (d, text) = compare(
        Bugs {
            physics_at: Some(4),
            ..Bugs::default()
        },
        false,
    );
    assert_eq!(d.culprit, Culprit::Host);
    assert!(d.role_inferred);
    assert_eq!(d.field, None);
    assert!(text.contains("taken for game state"), "{text}");
    // The verdict line itself says the role was a guess.
    assert!(
        text.contains(
            "VERDICT: not the AI (role inferred): game state channel 'physics' differs first"
        ),
        "{text}"
    );
    // Hash-only files of undescribed channels cannot tell.
    let a = game(Bugs::default(), false, FLAG_HASH_ONLY);
    let b = game(
        Bugs {
            physics_at: Some(4),
            ..Bugs::default()
        },
        false,
        FLAG_HASH_ONLY,
    );
    let d = first_divergence(&a, &b);
    assert_eq!(
        (d.tick, d.channel, d.culprit),
        (4, PHYSICS, Culprit::Unknown)
    );
}

/// A log with only the AI's decisions: no game state or inputs recorded.
fn ai_only(action_at_3: u32, describe: bool) -> SyncFile {
    let mut log = SyncLog::new(SyncOptions::default()).unwrap();
    log.name_channel(AI, "ai").unwrap();
    if describe {
        log.describe_channel(AI, ROLE_AI, "").unwrap();
    }
    for t in 0..6u64 {
        log.begin_tick(t).unwrap();
        let action = if t >= 3 { action_at_3 } else { 2 };
        log.record_kind(AI, 7, KIND_DECISION, &decision(1, action, 3, 0.75))
            .unwrap();
        log.end_tick().unwrap();
    }
    SyncFile::parse(&log.to_vec()).unwrap()
}

#[test]
fn an_ai_only_trace_does_not_claim_the_game_state_agrees() {
    for describe in [true, false] {
        let (a, b) = (ai_only(2, describe), ai_only(5, describe));
        let d = first_divergence(&a, &b);
        assert_eq!((d.tick, d.channel, d.culprit), (3, AI, Culprit::Ai));
        let text = d.to_text(&a, &b, "host", "client");
        assert!(
            text.contains("VERDICT: the AI channel 'ai' differs first, entity 7, field 'action'"),
            "{text}"
        );
        assert!(
            text.contains(
                "no game-state or input channels were recorded, so the cause may be upstream"
            ),
            "{text}"
        );
        assert!(
            !text.contains("everything recorded before it agrees"),
            "{text}"
        );
    }
}

#[test]
fn hash_only_files_keep_roles_and_say_when_the_order_is_unknown() {
    let bugs = Bugs {
        physics_at: Some(5),
        ai_at: Some(5),
        ..Bugs::default()
    };
    let a = game(Bugs::default(), true, FLAG_HASH_ONLY);
    let b = game(bugs, true, FLAG_HASH_ONLY);
    let d = first_divergence(&a, &b);
    assert_eq!((d.tick, d.channel, d.culprit), (5, PHYSICS, Culprit::Host));
    let text = d.to_text(&a, &b, "a", "b");
    assert!(
        text.contains("which came first within tick 5 is unknown"),
        "{text}"
    );
}

#[test]
fn describing_changes_no_hash_and_old_files_stay_version_1() {
    let plain = SyncLog::new(SyncOptions::default()).unwrap();
    assert_eq!(&plain.to_vec()[8..12], &1u32.to_le_bytes());
    let a = game(Bugs::default(), false, 0);
    let b = game(Bugs::default(), true, 0);
    let ha: Vec<u64> = a.ticks.iter().map(|t| t.hash).collect();
    let hb: Vec<u64> = b.ticks.iter().map(|t| t.hash).collect();
    assert_eq!(ha, hb);
    assert!(a.described.is_empty());
    assert_eq!(
        b.described,
        vec![
            ChannelInfo {
                channel: PHYSICS,
                role: ROLE_HOST,
                fields: ["x", "y", "vx", "vy"].map(String::from).to_vec()
            },
            ChannelInfo {
                channel: PLAYER2,
                role: ROLE_HOST,
                fields: vec!["x".into(), "y".into()]
            },
            ChannelInfo {
                channel: INPUTS,
                role: ROLE_INPUT,
                fields: vec!["buttons".into(), "stick".into()]
            },
            ChannelInfo {
                channel: AI,
                role: ROLE_AI,
                fields: vec![]
            },
        ]
    );
    assert_eq!(first_divergence(&a, &b).found, Found::Same);
    // A described log writes version 2, which reads back to the same bytes.
    let bytes = b.to_vec();
    assert_eq!(&bytes[8..12], &FORMAT_VERSION_DESCRIBED.to_le_bytes());
    assert_eq!(SyncFile::parse(&bytes).unwrap(), b);
    // An undescribed file serialises to version 1, as the log wrote it.
    assert_eq!(&a.to_vec()[8..12], &FORMAT_VERSION.to_le_bytes());
}

#[test]
fn file_to_vec_is_what_the_log_wrote() {
    for describe in [false, true] {
        for flags in [0, FLAG_HASH_ONLY] {
            let mut log = SyncLog::new(SyncOptions {
                flags,
                capacity_bytes: 4096,
                ring_ticks: 5,
            })
            .unwrap();
            if describe {
                log.describe_channel(2, ROLE_AI, "a,b").unwrap();
            }
            for t in 0..20u64 {
                log.begin_tick(t).unwrap();
                log.record_u64(1, t, t * 3).unwrap();
                log.record_f32s(2, NO_ENTITY, &[t as f32, -0.0]).unwrap();
                log.end_tick().unwrap();
            }
            let bytes = log.to_vec();
            assert_eq!(SyncFile::parse(&bytes).unwrap().to_vec(), bytes);
        }
    }
}

#[test]
fn describe_errors_change_nothing() {
    let mut log = SyncLog::new(SyncOptions::default()).unwrap();
    assert_eq!(log.describe_channel(1, 4, ""), Err(SyncError::BadRole));
    assert_eq!(
        log.describe_channel(1, ROLE_HOST, "x,,y"),
        Err(SyncError::BadFields)
    );
    assert_eq!(
        log.describe_channel(1, ROLE_HOST, "x y"),
        Err(SyncError::BadFields)
    );
    let long = "f,".repeat(200);
    assert_eq!(
        log.describe_channel(1, ROLE_HOST, &long),
        Err(SyncError::BadFields)
    );
    assert_eq!(log.stats().channels, 0);
    assert_eq!(&log.to_vec()[8..12], &1u32.to_le_bytes());
    log.describe_channel(1, ROLE_HOST, "x").unwrap();
    log.describe_channel(1, ROLE_AUTO, "").unwrap();
    // Describing back to nothing writes version 1 again.
    assert_eq!(&log.to_vec()[8..12], &1u32.to_le_bytes());
    assert_eq!(log.channel_role(1), Some(ROLE_AUTO));
}

// ------------------------------------------------------------------ text

#[test]
fn text_round_trips_full_and_hash_only_files() {
    for flags in [0, FLAG_HASH_ONLY, FLAG_CANONICAL_NAN] {
        let a = game(
            Bugs {
                physics_at: Some(3),
                ..Bugs::default()
            },
            true,
            flags,
        );
        let text = a.to_text();
        let back = SyncFile::from_text(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        assert_eq!(back.ticks, a.ticks);
        assert_eq!(back.channels, a.channels);
        assert_eq!(back.described, a.described);
        assert_eq!(back.flags & FLAG_HASH_ONLY, a.flags & FLAG_HASH_ONLY);
        // And the binary file of the import parses to the same.
        assert_eq!(SyncFile::parse(&back.to_vec()).unwrap(), back);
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
channel 1 host physics
channel 2 host players[2].pos x,y
channel * ai npc-actions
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
    // The import writes a file the rest of the toolchain reads.
    let bytes = a.to_vec();
    assert_eq!(SyncFile::parse(&bytes).unwrap(), a);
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
            "ekit-sync-text 1\nchannel 1 host p\ntick 1\nr p - f32 x\n",
            "line 4",
        ),
        ("ekit-sync-text 1\nchannel 1 boss p\n", "line 2"),
        ("ekit-sync-text 1\ntick 2\ntick 1\n", "line 3"),
        (
            "ekit-sync-text 1\nchannel 1 host p\ntick 1\nr p - aihash 1 2\n",
            "line 4",
        ),
        (
            "ekit-sync-text 1\nchannel 1 host p\ntick 1\nr p - u32 1\nsum p 1 0x5\n",
            "line 5",
        ),
    ] {
        let e = SyncFile::from_text(text).unwrap_err().to_string();
        assert!(e.contains(want), "{text:?}: {e}");
    }
}

/// What a Tickwise exporter writes (docs/sync-tracer.md): one channel per
/// state-dump path (`*` ids from the path), the per-tick light hash, and
/// the input frames on an input channel.
fn tickwise_export(vx: &str, input: &str) -> String {
    format!(
        "ekit-sync-text 1
channel * input tickwise.input
channel * host tickwise.light_hash
channel * host players[2].velocity.x
channel * host players[2].alive
channel * host players.len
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
    assert_eq!((d.tick, d.culprit), (121, Culprit::Input));
    assert_eq!(d.byte_offset, Some(1));
    // Round trip through the binary file.
    assert_eq!(SyncFile::parse(&a.to_vec()).unwrap(), a);
}
