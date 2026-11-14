//! Memory variants of the calls that take a path: the game does the file
//! I/O (its own file system, save-data API or network), the library only
//! reads and writes caller buffers. Nothing here touches a file system.
//!
//! The writing calls share one convention: the image's size goes to
//! `*out_len` (when non-NULL) whether or not it fit; with `buf_len` too
//! small nothing is written to `buf` and the call returns
//! `EKT_STATUS_CAPACITY_EXCEEDED`, so `buf = NULL, buf_len = 0` asks for the
//! size. They build the image to answer (an allocation): call them off the
//! pulse, as their path variants.

use std::ffi::c_char;
use std::ptr;

use ekit_core::{Brain, ReplayFile, TrainFile, TrainOptions};

use crate::{
    fail, guard, map_err, EktReplay, EktReplayReport, EktStatus, EktTrain, EktTrainReport,
};

/// Copy `image` to `buf` under the convention above.
///
/// # Safety
/// `buf` NULL or valid for `buf_len` writes; `out_len` NULL or valid for a
/// write.
unsafe fn copy_out(
    image: &[u8],
    buf: *mut u8,
    buf_len: usize,
    out_len: *mut usize,
) -> Result<(), EktStatus> {
    if !out_len.is_null() {
        // SAFETY: non-null and writable by contract.
        unsafe { out_len.write_unaligned(image.len()) };
    }
    if image.len() > buf_len {
        return Err(fail(
            EktStatus::CapacityExceeded,
            "buffer too small: *out_len holds the size needed",
        ));
    }
    if buf.is_null() {
        return Err(fail(EktStatus::NullPointer, "buf is NULL"));
    }
    // SAFETY: `buf` is valid for `buf_len >= image.len()` writes by contract
    // and cannot overlap the library's own `image`.
    unsafe { ptr::copy_nonoverlapping(image.as_ptr(), buf, image.len()) };
    Ok(())
}

/// The caller's `len` bytes at `bytes` (NULL rejected).
///
/// # Safety
/// `bytes` NULL or valid for `len` reads for `'a`.
unsafe fn input<'a>(bytes: *const u8, len: usize, what: &str) -> Result<&'a [u8], EktStatus> {
    if bytes.is_null() {
        return Err(fail(EktStatus::NullPointer, &format!("{what} is NULL")));
    }
    if len > isize::MAX as usize {
        return Err(fail(
            EktStatus::InvalidArgument,
            &format!("{what} is too large"),
        ));
    }
    // SAFETY: non-null and valid for `len` reads by contract.
    Ok(unsafe { std::slice::from_raw_parts(bytes, len) })
}

/// `ekt_replay_write` into memory: the same self-contained file image (the
/// brain, the adapter and the recorded calls, oldest first), byte for byte,
/// into `buf`; the game stores it with its own file API.
/// The image's size goes to `*out_len` (when non-NULL) whether or not it
/// fits; when `buf_len` is too small nothing is written to `buf` and the call
/// returns `EKT_STATUS_CAPACITY_EXCEEDED`, so `buf` NULL with `buf_len` 0
/// asks for the size. Builds the image to answer: call it off the pulse. It
/// allocates the image and `ekt_replay_write`'s scratch, from the
/// allocator's answer: when the allocator refuses, it returns
/// `EKT_STATUS_CAPACITY_EXCEEDED` ("not enough memory to write the replay
/// file") and writes nothing; it never aborts.
///
/// # Safety
/// `replay` must be a live handle; `buf` NULL or valid for `buf_len` writes;
/// `out_len` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_write_memory(
    replay: *const EktReplay,
    buf: *mut u8,
    buf_len: usize,
    out_len: *mut usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let r = unsafe { replay.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "replay is NULL"))?;
        let image = r.inner.try_to_bytes().map_err(map_err)?;
        // SAFETY: forwarded caller contract.
        unsafe { copy_out(&image, buf, buf_len, out_len) }
    })
}

/// `ekt_replay_check_file` and `ekt_replay_digest_file` on a replay image in
/// memory (`len` bytes at `bytes`, as `ekt_replay_write_memory` or
/// `ekt_replay_write` made it): re-decide every record and compare bit for
/// bit; the first mismatch is named in `*out_report`. When `out_digest` is
/// not NULL it gets the digest `ekt_replay_digest_file` gives (0 on
/// failure). Bytes that do not decode return `EKT_STATUS_INVALID_ARGUMENT`.
///
/// # Safety
/// `bytes` valid for `len` reads; `out_report` valid for a write;
/// `out_digest` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_check_memory(
    bytes: *const u8,
    len: usize,
    out_report: *mut EktReplayReport,
    out_digest: *mut u64,
) -> EktStatus {
    guard(|| {
        if out_report.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_report is NULL"));
        }
        if !out_report.is_aligned() || !out_digest.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "an output is misaligned"));
        }
        // SAFETY: non-null (or, for the digest, checked), aligned and
        // writable by contract.
        unsafe {
            out_report.write(EktReplayReport::default());
            if !out_digest.is_null() {
                out_digest.write(0);
            }
        }
        // SAFETY: forwarded caller contract.
        let image = unsafe { input(bytes, len, "bytes") }?;
        let (rep, digest) = ReplayFile::from_bytes(image)
            .and_then(|f| f.replay_with_digest())
            .map_err(map_err)?;
        // SAFETY: as above; same `#[repr(C)]` layout.
        unsafe {
            out_report.cast::<ekit_core::ReplayReport>().write(rep);
            if !out_digest.is_null() {
                out_digest.write(digest);
            }
        }
        Ok(())
    })
}

/// `ekt_train_write` into memory: the same file image (the brain and the
/// rows, oldest first), byte for byte, into `buf`.
/// The image's size goes to `*out_len` (when non-NULL) whether or not it
/// fits; when `buf_len` is too small nothing is written to `buf` and the call
/// returns `EKT_STATUS_CAPACITY_EXCEEDED`, so `buf` NULL with `buf_len` 0
/// asks for the size. Builds the image to answer (an allocation): call it
/// off the pulse.
///
/// # Safety
/// `train` must be a live handle; `buf` NULL or valid for `buf_len` writes;
/// `out_len` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_train_write_memory(
    train: *const EktTrain,
    buf: *mut u8,
    buf_len: usize,
    out_len: *mut usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let t = unsafe { train.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "train is NULL"))?;
        let image = t.inner.to_bytes();
        // SAFETY: forwarded caller contract.
        unsafe { copy_out(&image, buf, buf_len, out_len) }
    })
}

/// `ekt_train_file` in memory: the training log image at `log` (`log_len`
/// bytes) and the readable one-layer brain text at `brain_text`
/// (`brain_len` bytes; `include` lines need a file and are refused) give the
/// new brain as text in `out_buf` (no NUL). The text's size goes to
/// `*out_len` (when non-NULL) whether or not it fits; when `out_cap` is too
/// small nothing is written and the call returns
/// `EKT_STATUS_CAPACITY_EXCEEDED` (`out_buf` NULL with `out_cap` 0 asks for
/// the size; the training runs either way). Same settings and result as
/// `ekt_train_file`. `out_report` may be NULL.
///
/// # Safety
/// `log` valid for `log_len` reads, `brain_text` for `brain_len` reads;
/// `out_buf` NULL or valid for `out_cap` writes; `out_len` and `out_report`
/// NULL or valid for a write.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_train_memory(
    log: *const u8,
    log_len: usize,
    brain_text: *const c_char,
    brain_len: usize,
    learning_rate: f32,
    passes: u32,
    max_change: f32,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
    out_report: *mut EktTrainReport,
) -> EktStatus {
    guard(|| {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(EktStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(EktTrainReport::default()) };
        }
        // SAFETY: forwarded caller contract.
        let log = unsafe { input(log, log_len, "log") }?;
        // SAFETY: forwarded caller contract.
        let text = unsafe { input(brain_text.cast(), brain_len, "brain_text") }?;
        let text = std::str::from_utf8(text)
            .map_err(|_| fail(EktStatus::InvalidArgument, "brain_text is not UTF-8"))?;
        let file = TrainFile::from_bytes(log).map_err(map_err)?;
        let brain = Brain::from_text(text).map_err(map_err)?;
        let (new, rep) = ekit_core::train(
            &brain,
            &file,
            TrainOptions {
                learning_rate,
                passes,
                max_change,
            },
        )
        .map_err(map_err)?;
        let out = new.to_text().map_err(map_err)?;
        // SAFETY: forwarded caller contract.
        unsafe { copy_out(out.as_bytes(), out_buf, out_cap, out_len) }?;
        if !out_report.is_null() {
            // SAFETY: as above; same `#[repr(C)]` layout.
            unsafe { out_report.cast::<ekit_core::TrainReport>().write(rep) };
        }
        Ok(())
    })
}
