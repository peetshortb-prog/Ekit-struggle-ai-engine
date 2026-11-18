//! Feeding a GGRS rollback session into the sync tracer.
//!
//! GGRS (and bevy_ggrs) give each saved frame a `u128` checksum and raise
//! `GgrsEvent::DesyncDetected { frame, local_checksum, remote_checksum, .. }`
//! when a peer's checksum differs, every `DesyncDetection::On { interval }`
//! frames. That says *that* the peers split, some frames late. This adapter
//! records the checksum and the game's own channels for every **confirmed**
//! frame, so on `DesyncDetected` both peers' traces name the exact frame,
//! channel, entity and field, and whether it was the AI.
//!
//! Rollback resimulates frames, and the tracer wants each tick once, in
//! order: the adapter stages what each frame recorded (a resimulated frame
//! replaces its staged copy) and writes frames to the log only once
//! `session.confirmed_frame()` has passed them.
//!
//! The GGRS types are mirrored below so this example needs no dependency;
//! in a game, take them from `ggrs` (`GgrsRequest::SaveGameState { cell,
//! frame }`, `cell.save(frame, Some(state), Some(checksum))`,
//! `P2PSession::confirmed_frame()`, `P2PSession::events()`), and check the
//! names against the GGRS version you use.
//!
//! `cargo run -p ekit-sync --example ggrs_adapter [out-dir]`

use std::collections::BTreeMap;

use ekit_sync::{
    first_divergence, Culprit, SyncFile, SyncLog, SyncOptions, KIND_DECISION, NO_ENTITY,
};

/// Mirrors `ggrs::GgrsEvent::DesyncDetected` (the fields this needs).
#[derive(Debug)]
enum GgrsEvent {
    DesyncDetected {
        frame: i32,
        local_checksum: u128,
        remote_checksum: u128,
    },
}

const CH_CHECKSUM: u32 = 1;
const CH_BALL: u32 = 2;
const CH_AI: u32 = 3;

/// What one frame recorded, staged until the frame is confirmed.
#[derive(Clone, Copy)]
struct Staged {
    checksum: u128,
    ball: [f32; 4],
    keeper_action: u32,
}

/// The adapter: stage on every save (also resimulated ones), write to the
/// log once a frame is confirmed.
struct ConfirmedTrace {
    log: SyncLog,
    staged: BTreeMap<i32, Staged>,
}

impl ConfirmedTrace {
    fn new() -> Self {
        // A ring of the last 600 confirmed frames: always on, written when a
        // desync is reported.
        let mut log = SyncLog::new(SyncOptions {
            capacity_bytes: 1 << 20,
            ring_ticks: 600,
            flags: 0,
        })
        .unwrap();
        // Roles are inferred: the decision records make 'keeper-ai' the
        // AI's channel, the others are game state.
        log.name_channel(CH_CHECKSUM, "ggrs.checksum").unwrap();
        log.name_channel(CH_BALL, "ball").unwrap();
        log.name_channel(CH_AI, "keeper-ai").unwrap();
        Self {
            log,
            staged: BTreeMap::new(),
        }
    }

    /// Call where the game handles `GgrsRequest::SaveGameState`.
    fn save(&mut self, frame: i32, s: Staged) {
        self.staged.insert(frame, s);
    }

    /// Call after `session.advance_frame()` with `session.confirmed_frame()`.
    fn confirm(&mut self, confirmed: i32) {
        while let Some((&frame, s)) = self.staged.first_key_value() {
            if frame > confirmed {
                break;
            }
            let s = *s;
            self.staged.remove(&frame);
            let log = &mut self.log;
            log.begin_tick(frame as u64).unwrap();
            log.record_f32s(CH_BALL, 1, &s.ball).unwrap();
            let mut row = [0xffu8; 20];
            row[..4].copy_from_slice(&0u32.to_le_bytes());
            row[4..8].copy_from_slice(&s.keeper_action.to_le_bytes());
            row[16..].copy_from_slice(&1.0f32.to_bits().to_le_bytes());
            log.record_kind(CH_AI, 7, KIND_DECISION, &row).unwrap();
            // The checksum last: it only summarises the state above, so the
            // channels the game recorded first name the cause.
            log.record_u64s(
                CH_CHECKSUM,
                NO_ENTITY,
                &[s.checksum as u64, (s.checksum >> 64) as u64],
            )
            .unwrap();
            log.end_tick().unwrap();
        }
    }
}

/// One peer's simulation: a ball and a goalkeeper AI that dives when the
/// ball comes low. `bug_at`: from this frame the peer's gravity is a few
/// float steps off.
struct Peer {
    ball: [f32; 4],
    bug_at: Option<i32>,
    trace: ConfirmedTrace,
}

impl Peer {
    fn step(&mut self, frame: i32) -> Staged {
        let [x, y, vx, vy] = self.ball;
        // The bug: this peer re-reads gravity from a config file whose
        // float parser keeps fewer digits (0.98100096).
        let g = if self.bug_at.is_some_and(|b| frame >= b) {
            f32::from_bits(0.981f32.to_bits() + 16)
        } else {
            0.981
        };
        let vy = vy - g * 0.016667;
        self.ball = [x + vx * 0.016667, y + vy * 0.016667, vx, vy];
        let keeper_action = u32::from(self.ball[1] < 1.6);
        let h = self.ball.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
            (h ^ u64::from(v.to_bits())).wrapping_mul(0x100_0000_01b3)
        });
        Staged {
            checksum: u128::from(h) | u128::from(!h) << 64,
            ball: self.ball,
            keeper_action,
        }
    }
}

fn main() {
    let start = [0.0f32, 2.0, 3.0, 0.5];
    let mut peers = [None, Some(43)].map(|bug_at| Peer {
        ball: start,
        bug_at,
        trace: ConfirmedTrace::new(),
    });
    let interval = 10; // DesyncDetection::On { interval: 10 }
    let mut event = None;
    let mut history: Vec<[[f32; 4]; 2]> = Vec::new();
    for frame in 0..90i32 {
        for (p, peer) in peers.iter_mut().enumerate() {
            // Every 7th frame a late input forces a rollback of 3 frames:
            // load the state from 3 frames ago and resimulate (the staged
            // copies of those frames are replaced).
            if frame % 7 == 6 && frame >= 3 {
                peer.ball = history[(frame - 3) as usize][p];
                for f in frame - 2..frame {
                    let s = peer.step(f);
                    peer.trace.save(f, s);
                }
            }
            let s = peer.step(frame);
            peer.trace.save(frame, s);
            peer.trace.confirm(frame - 2); // the session's confirmed frame
        }
        history.push([peers[0].ball, peers[1].ball]);
        if frame % interval == 0 && event.is_none() {
            let sums: Vec<u128> = peers
                .iter_mut()
                .map(|p| p.trace.staged[&frame].checksum)
                .collect();
            if sums[0] != sums[1] {
                event = Some(GgrsEvent::DesyncDetected {
                    frame,
                    local_checksum: sums[0],
                    remote_checksum: sums[1],
                });
            }
        }
    }
    let Some(GgrsEvent::DesyncDetected {
        frame,
        local_checksum,
        remote_checksum,
    }) = event
    else {
        panic!("the planted bug should desync the peers");
    };
    println!(
        "GGRS: DesyncDetected at frame {frame} (local {local_checksum:#x}, remote {remote_checksum:#x})"
    );
    // On the event: each peer writes its ring; one compares both.
    let files: Vec<Vec<u8>> = peers.iter().map(|p| p.trace.log.to_vec()).collect();
    if let Some(dir) = std::env::args().nth(1) {
        std::fs::create_dir_all(&dir).unwrap();
        for (name, bytes) in ["ggrs_peer_a.ekitsync", "ggrs_peer_b.ekitsync"]
            .iter()
            .zip(&files)
        {
            std::fs::write(std::path::Path::new(&dir).join(name), bytes).unwrap();
        }
        println!("wrote {dir}/ggrs_peer_{{a,b}}.ekitsync (ekit-sync diff ...)");
    }
    let mut a = SyncFile::parse(&files[0]).unwrap();
    let b = SyncFile::parse(&files[1]).unwrap();
    // The file stores no field names; the tool comparing them can add its
    // own (in memory) so the report names the field.
    a.field_names = vec![
        (CH_CHECKSUM, vec!["lo".into(), "hi".into()]),
        (CH_BALL, ["x", "y", "vx", "vy"].map(String::from).to_vec()),
    ];
    let d = first_divergence(&a, &b);
    print!("{}", d.to_text(&a, &b, "peer A", "peer B"));
    assert_eq!(d.tick, 43, "the tracer names the frame the bug started");
    assert_eq!((d.channel, d.culprit), (CH_BALL, Culprit::Host));
    assert_eq!(d.field.as_deref(), Some("vy"));
    assert!(frame > 43, "GGRS sees it only at its next check");
    println!(
        "ok: GGRS reported frame {frame}; the tracer named frame {}, channel ball, field vy: not the AI",
        d.tick
    );
}
