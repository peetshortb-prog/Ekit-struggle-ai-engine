//! Error type shared by every `ekit-core` module.

use std::path::PathBuf;

use thiserror::Error;

/// All fallible `ekit-core` operations return this error. Nothing in the
/// public API panics on bad input; invalid shapes, capacity exhaustion and
/// GPU failures are all reported here.
///
/// New variants may be added in any release (`#[non_exhaustive]`): match
/// with a `_` arm. The GPU variants exist only with the `gpu` feature.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CoreError {
    /// A shape had rank 0, rank greater than [`crate::tensor::MAX_RANK`], or a
    /// zero / overflowing dimension.
    #[error("invalid shape: {0}")]
    InvalidShape(&'static str),
    /// Operand shapes are incompatible for the requested op.
    #[error("shape mismatch: {0}")]
    ShapeMismatch(&'static str),
    /// A slice length did not match the element count implied by a shape.
    #[error("length mismatch: expected {expected} elements, got {got}")]
    LengthMismatch {
        /// Element count required by the shape.
        expected: usize,
        /// Element count actually supplied.
        got: usize,
    },
    /// A fixed-capacity store or ring segment is full. Capacity is never grown
    /// implicitly; size it at init time instead.
    #[error("capacity exceeded: {0}")]
    CapacityExceeded(&'static str),
    /// An input value is out of its documented range (a non-finite
    /// position, a reserved word set, a row named twice).
    #[error("invalid input: {0}")]
    InvalidInput(&'static str),
    /// An id/handle does not refer to a live object.
    #[error("invalid id: {0}")]
    InvalidId(&'static str),
    /// No GPU adapter matched the request (e.g. headless box without drivers).
    #[cfg(feature = "gpu")]
    #[error("no suitable GPU adapter: {0}")]
    NoAdapter(String),
    /// `request_device` failed.
    #[cfg(feature = "gpu")]
    #[error("device request failed: {0}")]
    DeviceRequest(String),
    /// The device reported a validation / out-of-memory / internal error.
    #[cfg(feature = "gpu")]
    #[error("GPU device error: {0}")]
    Device(String),
    /// Buffer mapping or polling failed.
    #[cfg(feature = "gpu")]
    #[error("GPU map/poll error: {0}")]
    Map(String),
    /// A frame ticket refers to a ring slot that has since been reused.
    #[cfg(feature = "gpu")]
    #[error("stale frame ticket: slot was reused before readback")]
    StaleTicket,
    /// The ring slot the next frame needs still holds an unread async ticket
    /// (or a released one whose GPU work has not finished). Read or release
    /// tickets, then retry. Nothing was submitted.
    #[cfg(feature = "gpu")]
    #[error("ring busy: the next ring slot holds an unread async frame")]
    Busy,
    /// The async frame has not finished on the GPU yet.
    #[cfg(feature = "gpu")]
    #[error("async frame not finished yet")]
    NotReady,
    /// A brain file or brain specification is invalid, corrupt, or unsupported.
    #[error("invalid brain: {0}")]
    InvalidBrain(&'static str),
    /// An observation adapter file or row is invalid or has a schema mismatch.
    #[error("invalid adapter: {0}")]
    InvalidAdapter(&'static str),
    /// A text brain or adapter file has a plain, line-numbered error that a
    /// stranger can fix in a text editor (for example
    /// `brain line 14: unknown feature 'mana'`).
    #[error("{file} line {line}: {msg}")]
    FileSyntax {
        /// `"brain"`, `"adapter"`, `"shares"` or `"census"`.
        file: &'static str,
        /// 1-based line number in the file.
        line: usize,
        /// Plain-language reason.
        msg: String,
    },
    /// A file could not be opened, read or written: which file, the
    /// operating system's [`std::io::ErrorKind`] and a plain reason (for
    /// example `brain file ./guard.brain: cannot open (entity not found)`).
    #[error("{what} {}: {reason} ({kind})", path.display())]
    File {
        /// What the file was for (`"brain file"`, `"replay file"` ...).
        what: &'static str,
        /// The path as given.
        path: PathBuf,
        /// The I/O error's kind (`InvalidInput` for a path that is not a
        /// regular file, `FileTooLarge` for one over the size cap).
        kind: std::io::ErrorKind,
        /// Plain-language reason (`"cannot open"`, `"is not a regular
        /// file"` ...).
        reason: &'static str,
    },
    /// A replay file cannot be decoded (the message says why).
    #[error("replay: {0}")]
    Replay(String),
    /// A result was computed for a `state_version` the game has since moved
    /// past. It was not applied; the NPCs keep their last decision.
    #[error("stale state_version: result was for {result}, game is at {current}")]
    StaleState {
        /// `state_version` the batch was computed for.
        result: u64,
        /// `state_version` the game reports now.
        current: u64,
    },
    /// A strict thinker ([`crate::CpuThinker::set_strict`]) refused a batch
    /// at its first bad row; nothing was decided.
    #[error("row {row}: {}", status.as_str())]
    InvalidRow {
        /// The first bad row, in batch order.
        row: u32,
        /// Why it is bad.
        status: crate::thinker::RowStatus,
    },
    /// A strict call ([`crate::ThinkArgs::strict`]) refused its batch (or
    /// its range) at the first row that would fail or had a legal verb id
    /// outside the brain; nothing was decided, and the life table and the
    /// thinker's last tick are as they were.
    #[error("row {row} (npc_id {npc_id}): {}; a strict call decides nothing then", status.as_str())]
    BadRow {
        /// The first bad row, as a row of the whole batch.
        row: u32,
        /// Its `npc_id`.
        npc_id: u32,
        /// Why it is bad.
        status: crate::thinker::RowStatus,
    },
    /// A checked think call ([`crate::ThinkArgs::checked`]) was given NPC
    /// ids that are not strictly increasing: a row repeats an earlier id or
    /// comes before it. Nothing was decided.
    #[error("row {row}: npc_id {npc_id} is not greater than the previous row's (sort the rows by npc_id, each once)")]
    NpcOrder {
        /// The first row out of order.
        row: u32,
        /// Its id.
        npc_id: u32,
    },
    /// A checked think call's tick (its life pulse, else its
    /// `state_version`) did not advance past the last checked call on this
    /// thinker. Nothing was decided.
    #[error("tick {tick} does not advance past the thinker's last tick {last}")]
    TickNotAdvancing {
        /// The thinker's last checked tick.
        last: u64,
        /// The call's tick.
        tick: u64,
    },
}

impl CoreError {
    /// A [`CoreError::File`] for `path`.
    pub(crate) fn file(
        what: &'static str,
        path: &std::path::Path,
        kind: std::io::ErrorKind,
        reason: &'static str,
    ) -> Self {
        CoreError::File {
            what,
            path: path.to_path_buf(),
            kind,
            reason,
        }
    }
}

/// Convenience alias.
pub type Result<T, E = CoreError> = std::result::Result<T, E>;
