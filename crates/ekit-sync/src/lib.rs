//! Sync tracer: find the first tick, channel and entity where two lockstep
//! machines part ways, for **any** game state.
//!
//! Most lockstep desyncs come from the game's own simulation (positions, RNG
//! state, entity counts, physics), not from its AI. A game records what it
//! wants checked, once per tick, into a [`SyncLog`]:
//!
//! ```
//! use ekit_sync::{SyncLog, SyncOptions};
//!
//! let mut log = SyncLog::new(SyncOptions::default()).unwrap();
//! log.name_channel(1, "positions").unwrap();
//! log.name_channel(2, "rng").unwrap();
//! for tick in 0..3u64 {
//!     log.begin_tick(tick).unwrap();
//!     for (id, pos) in [(10u64, [1.0f32, 2.0]), (11, [3.0, 4.0])] {
//!         log.record_f32s(1, id, &pos).unwrap();
//!     }
//!     log.record_u64(2, ekit_sync::NO_ENTITY, 0x9e37_79b9 ^ tick).unwrap();
//!     let tick_hash = log.end_tick().unwrap();
//!     // send tick_hash to the peers; on a mismatch, save log.to_vec()
//!     # let _ = tick_hash;
//! }
//! let file = ekit_sync::SyncFile::parse(&log.to_vec()).unwrap();
//! assert_eq!(file.ticks.len(), 3);
//! ```
//!
//! Every tick gets one hash (to exchange with the peers every tick, like the
//! AI's `ekt_decisions_hash`) and one hash per channel; in the default
//! full-bytes mode the log also keeps every record, so two saved logs
//! ([`SyncLog::to_vec`], the `.ekitsync` file) compared with
//! [`first_divergence`] name the tick, the channel, the entity and the byte
//! where they first differ, and decode both values when the record came from
//! a typed helper. [`FLAG_HASH_ONLY`] keeps only the hashes (cheap enough to
//! leave on in shipped builds); a ring ([`SyncOptions::ring_ticks`]) keeps the
//! last N ticks, for always-on desync and crash capture.
//!
//! After [`SyncLog::new`] nothing allocates: every tick, record and hash
//! works in the buffers allocated there (`tests/sync_alloc.rs` counts).
//!
//! The crate depends on nothing (`no_std` with `alloc`), and nothing here
//! knows about brains or thinkers; `ekit-ffi` exposes it as `ekt_sync_*`.
//!
//! # The hash: EKIT-SYNCHASH v1
//!
//! Fixed forever (a change would be v2 under a new name), so a peer can
//! compute it without this library. FNV-1a 64 over little-endian bytes:
//!
//! ```text
//! fnv(h, byte) = (h ^ byte) * 0x0000_0100_0000_01b3   (wrapping u64)
//! start        = 0xcbf2_9ce4_8422_2325
//!
//! channel hash of a tick: from `start`, for each record of the channel in
//! the order recorded:
//!     entity (u64 LE), kind (u16 LE), len (u32 LE), the len data bytes
//! tick hash: from `start`:
//!     tick (u64 LE), then for each channel with at least one record this
//!     tick, by ascending channel id:
//!         channel id (u32 LE), record count (u32 LE), channel hash (u64 LE)
//! ```
//!
//! Typed records store and hash their elements little-endian whatever the
//! CPU, floats by their bits (`-0.0` and `0.0` differ). With
//! [`FLAG_CANONICAL_NAN`] every f32 NaN becomes `0x7fc0_0000` and every f64
//! NaN `0x7ff8_0000_0000_0000` before it is hashed and stored, so NaN
//! payloads (which differ between x86 and ARM) do not count. Raw byte
//! records are hashed as given: a struct with padding hashes its padding,
//! which is a classic false desync (or a real uninitialised value).
//!
//! # Host channels and the verdict
//!
//! [`SyncLog::describe_channel`] gives a channel a role ([`ROLE_HOST`] game
//! state, [`ROLE_INPUT`] inputs, [`ROLE_AI`] decisions) and optional field
//! names for its elements (`"x,y,vx,vy"`). Neither changes a hash. The
//! first-divergence report then says plainly where the first difference
//! is: `not the AI: game state channel 'physics' differs first, field
//! 'vy'`, or `the AI: decision channel 'ai' differs first, entity 7`.
//!
//! The `.ekitsync` byte layout is in [`file`] and `docs/sync-tracer.md`; the
//! `EKIT-SYNC-TEXT 1` interchange other tools export to is in [`text`].

#![no_std]
#![deny(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

mod diverge;
pub mod file;
mod log;
pub mod text;

pub use diverge::{first_divergence, ChannelDivergence, Culprit, Divergence, Found, What};
pub use file::{ChannelInfo, ChannelSum, FileError, Record, SyncFile, Tick};
pub use log::{SyncLog, SyncOptions, SyncStats};
pub use text::{channel_id_for, TextError};

use alloc::string::String;
use core::fmt;

/// First eight bytes of every `.ekitsync` file.
pub const MAGIC: [u8; 8] = *b"EKITSYNC";
/// The `.ekitsync` container version of a log whose channels are not
/// described (what every log wrote before [`SyncLog::describe_channel`]).
pub const FORMAT_VERSION: u32 = 1;
/// The `.ekitsync` container version of a log with a described channel:
/// version 1 plus each channel's role and field names in the channel table.
/// Written only when a channel is described; both versions are read.
pub const FORMAT_VERSION_DESCRIBED: u32 = 2;

/// Channel role: not described. Reports infer it: a channel holding Ekit
/// decision or AI-hash records is the AI's, any other channel with records
/// is taken for game state (and the report says it guessed).
pub const ROLE_AUTO: u32 = 0;
/// Channel role: the game's own simulation state (physics, positions, RNG,
/// entity counts). A first divergence here is not the AI.
pub const ROLE_HOST: u32 = 1;
/// Channel role: inputs (player commands, network input, what the AI is
/// fed). A first divergence here is not the AI's decisions.
pub const ROLE_INPUT: u32 = 2;
/// Channel role: the AI's decisions.
pub const ROLE_AI: u32 = 3;
/// The longest field list of [`SyncLog::describe_channel`], in UTF-8 bytes
/// (names joined by commas).
pub const MAX_FIELDS_LEN: usize = 255;

/// Short name of a channel role, as the text interchange writes it:
/// `auto`, `host`, `input`, `ai`.
pub fn role_name(role: u32) -> &'static str {
    match role {
        ROLE_HOST => "host",
        ROLE_INPUT => "input",
        ROLE_AI => "ai",
        _ => "auto",
    }
}

/// The names of the five fields of a decision row, in order.
pub const DECISION_FIELDS: [&str; 5] = ["verb", "action", "target", "waypoint", "score"];

/// Log flag: keep only the per-tick and per-channel hashes, not the record
/// bytes. A file then still names the first tick and channel that differ,
/// not the entity.
pub const FLAG_HASH_ONLY: u32 = 1;
/// Log flag: hash and store every NaN of a typed float record as the
/// canonical NaN (`0x7fc0_0000`, `0x7ff8_0000_0000_0000`).
pub const FLAG_CANONICAL_NAN: u32 = 2;
/// Every log flag this version knows; others are refused.
pub const KNOWN_FLAGS: u32 = FLAG_HASH_ONLY | FLAG_CANONICAL_NAN;

/// Tick flag in a file: the tick's records did not fit and were dropped;
/// its hashes are complete.
pub const TICK_RECORDS_DROPPED: u32 = 1;

/// The entity id of a record that belongs to no entity (an RNG state, a
/// frame counter, a whole-world checksum).
pub const NO_ENTITY: u64 = u64::MAX;

/// The most channels one log holds.
pub const MAX_CHANNELS: usize = 256;
/// The longest channel name, in UTF-8 bytes.
pub const MAX_NAME_LEN: usize = 63;

/// Record kind: raw bytes, as given.
pub const KIND_BYTES: u16 = 0;
/// Record kind: `u32` elements, little-endian.
pub const KIND_U32: u16 = 1;
/// Record kind: `u64` elements, little-endian.
pub const KIND_U64: u16 = 2;
/// Record kind: `i32` elements, little-endian.
pub const KIND_I32: u16 = 3;
/// Record kind: `i64` elements, little-endian.
pub const KIND_I64: u16 = 4;
/// Record kind: `f32` elements by their bits, little-endian.
pub const KIND_F32: u16 = 5;
/// Record kind: `f64` elements by their bits, little-endian.
pub const KIND_F64: u16 = 6;
/// Record kind: one Ekit decision row, 20 bytes: `verb_id`, `action_id`,
/// `target_id`, `waypoint_id` (u32 LE each), `score` (f32 bits LE).
pub const KIND_DECISION: u16 = 7;
/// Record kind: one EKIT-AIHASH v1 of a tick's decisions (u64 LE).
pub const KIND_AIHASH: u16 = 8;

/// FNV-1a 64 offset basis.
pub const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64 prime.
pub const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a 64 over `bytes`, continuing from `h`.
#[inline]
pub fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
    }
    h
}

/// Whether `fields` is a valid field list: empty, or up to
/// [`MAX_FIELDS_LEN`] bytes of comma-separated names, none empty, no
/// whitespace.
pub(crate) fn fields_ok(fields: &str) -> bool {
    fields.is_empty()
        || (fields.len() <= MAX_FIELDS_LEN
            && fields
                .split(',')
                .all(|f| !f.is_empty() && !f.contains(char::is_whitespace)))
}

/// Bytes per element of a record kind (1 for raw bytes and unknown kinds).
pub fn element_size(kind: u16) -> usize {
    match kind {
        KIND_U32 | KIND_I32 | KIND_F32 => 4,
        KIND_U64 | KIND_I64 | KIND_F64 | KIND_AIHASH => 8,
        KIND_DECISION => 20,
        _ => 1,
    }
}

/// Short name of a record kind, as reports print it.
pub fn kind_name(kind: u16) -> &'static str {
    match kind {
        KIND_BYTES => "bytes",
        KIND_U32 => "u32",
        KIND_U64 => "u64",
        KIND_I32 => "i32",
        KIND_I64 => "i64",
        KIND_F32 => "f32",
        KIND_F64 => "f64",
        KIND_DECISION => "decision",
        KIND_AIHASH => "aihash",
        _ => "unknown",
    }
}

/// Element `index` of a typed record's data, decoded for a report: `1.5
/// (0x3fc00000)` for a float, `verb 2 action 5 target 7 waypoint - score
/// 0.81` for a decision, two hex digits for raw bytes. `None` past the end.
pub fn format_element(kind: u16, data: &[u8], index: usize) -> Option<String> {
    use core::fmt::Write as _;
    let size = element_size(kind);
    let e = data.get(index * size..index * size + size)?;
    let u32_at = |o: usize| u32::from_le_bytes([e[o], e[o + 1], e[o + 2], e[o + 3]]);
    let u64_at = |o: usize| {
        let mut w = [0u8; 8];
        w.copy_from_slice(&e[o..o + 8]);
        u64::from_le_bytes(w)
    };
    let mut s = String::new();
    let _ = match kind {
        KIND_U32 => write!(s, "{}", u32_at(0)),
        KIND_I32 => write!(s, "{}", u32_at(0) as i32),
        KIND_U64 => write!(s, "{}", u64_at(0)),
        KIND_I64 => write!(s, "{}", u64_at(0) as i64),
        KIND_AIHASH => write!(s, "{:#018x}", u64_at(0)),
        KIND_F32 => {
            let b = u32_at(0);
            write!(s, "{:?} ({b:#010x})", f32::from_bits(b))
        }
        KIND_F64 => {
            let b = u64_at(0);
            write!(s, "{:?} ({b:#018x})", f64::from_bits(b))
        }
        KIND_DECISION => {
            let id = |o: usize| {
                let v = u32_at(o);
                if v == u32::MAX {
                    String::from("-")
                } else {
                    alloc::format!("{v}")
                }
            };
            write!(
                s,
                "verb {} action {} target {} waypoint {} score {:?}",
                id(0),
                id(4),
                id(8),
                id(12),
                f32::from_bits(u32_at(16))
            )
        }
        _ => write!(s, "{:#04x}", e[0]),
    };
    Some(s)
}

/// Why a [`SyncLog`] call was refused. Nothing changed in the log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncError {
    /// An option is out of range (the message says which).
    InvalidOptions(&'static str),
    /// `begin_tick` while a tick is open.
    TickOpen,
    /// A record or `end_tick` with no tick open.
    NoTick,
    /// `begin_tick` with a tick number not above the previous one.
    TickOrder {
        /// The previous tick begun.
        previous: u64,
        /// The tick refused.
        tick: u64,
    },
    /// A new channel past [`MAX_CHANNELS`].
    TooManyChannels,
    /// A channel name longer than [`MAX_NAME_LEN`] bytes, or empty.
    BadName,
    /// A channel role other than the `ROLE_*` constants.
    BadRole,
    /// A field list longer than [`MAX_FIELDS_LEN`] bytes, with an empty
    /// name, or with whitespace in a name.
    BadFields,
    /// A record longer than `u32::MAX` bytes, or a typed record whose length
    /// is not a whole number of elements.
    BadLength,
    /// `write` into a buffer smaller than [`SyncLog::encoded_len`].
    BufferTooSmall {
        /// The bytes the file needs.
        needed: usize,
    },
}

impl fmt::Display for SyncError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOptions(m) => write!(f, "invalid sync log options: {m}"),
            Self::TickOpen => write!(f, "a tick is already open (end it first)"),
            Self::NoTick => write!(f, "no tick is open (begin one first)"),
            Self::TickOrder { previous, tick } => write!(
                f,
                "tick {tick} does not come after tick {previous}: ticks must increase"
            ),
            Self::TooManyChannels => write!(f, "more than {MAX_CHANNELS} channels"),
            Self::BadName => write!(f, "channel names are 1 to {MAX_NAME_LEN} UTF-8 bytes"),
            Self::BadRole => write!(f, "channel roles are 0 (auto), 1 (host), 2 (input), 3 (ai)"),
            Self::BadFields => write!(
                f,
                "field lists are up to {MAX_FIELDS_LEN} bytes of comma-separated names, \
                 none empty, no whitespace"
            ),
            Self::BadLength => write!(
                f,
                "record length is over u32::MAX or not a whole number of elements"
            ),
            Self::BufferTooSmall { needed } => write!(f, "the file needs {needed} bytes"),
        }
    }
}
