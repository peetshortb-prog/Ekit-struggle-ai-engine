//! File-backed shared memory (`memmap2::MmapRaw`), works the same on Linux,
//! macOS and Windows.
//!
//! The client creates a fresh file in the per-user temp directory with
//! `create_new` (fails instead of opening an existing file, so nobody can
//! pre-plant it). On Unix it is created with mode `0600` (owner read/write
//! only); on Windows `%TEMP%` is per-user and its ACL grants access only to
//! the user, SYSTEM and administrators. The client deletes the file when it
//! is dropped (after the host has exited).

use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

use memmap2::MmapRaw;

use crate::proto::{Header, Layout};

/// A mapped shared file with a validated layout.
pub struct Shm {
    map: MmapRaw,
    // Kept open for the mapping's lifetime (required on Windows).
    _file: File,
    layout: Layout,
}

/// Which part of the mapping a copy targets.
#[derive(Clone, Copy, Debug)]
pub enum Region {
    Request,
    Response,
    Data,
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A fresh, unpredictable-enough unique path in the temp dir.
pub fn new_path() -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("uae-host-{}-{nanos:x}-{n}.shm", std::process::id()))
}

impl Shm {
    /// Create (never open an existing) file of the layout's size and map it.
    /// The file is zero-filled, so every header field starts at 0.
    pub fn create(path: &Path, layout: Layout) -> io::Result<Self> {
        let total = layout
            .total()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "size overflow"))?;
        let mut o = OpenOptions::new();
        o.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        let file = o.open(path)?;
        file.set_len(total as u64)?;
        let map = MmapRaw::map_raw(&file)?;
        if map.len() != total {
            return Err(io::Error::other("mapping size mismatch"));
        }
        Ok(Self {
            map,
            _file: file,
            layout,
        })
    }

    /// Open the client's file (host side) and validate the header against
    /// the actual mapping size.
    pub fn open(path: &Path) -> io::Result<Self> {
        let bad = |m: &'static str| io::Error::new(io::ErrorKind::InvalidData, m);
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        let map = MmapRaw::map_raw(&file)?;
        if map.len() < crate::proto::HEADER_BYTES {
            return Err(bad("shared file smaller than the header"));
        }
        // SAFETY: the mapping is at least HEADER_BYTES long and page aligned;
        // Header consists of atomics only (valid for any bit pattern).
        let h = unsafe { &*(map.as_ptr() as *const Header) };
        if h.magic.load(Ordering::Acquire) != crate::proto::MAGIC {
            return Err(bad("bad magic"));
        }
        if h.version.load(Ordering::Relaxed) != crate::proto::PROTOCOL_VERSION {
            return Err(bad("protocol version mismatch"));
        }
        let layout = Layout::new(
            h.ctrl_bytes.load(Ordering::Relaxed),
            h.data_bytes.load(Ordering::Relaxed),
        )
        .map_err(bad)?;
        if layout.total() != Some(map.len()) {
            return Err(bad("layout does not match the file size"));
        }
        Ok(Self {
            map,
            _file: file,
            layout,
        })
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// The shared header.
    pub fn header(&self) -> &Header {
        // SAFETY: `create`/`open` checked the mapping covers HEADER_BYTES; it
        // is page aligned; all fields are atomics, so shared access from
        // both processes is sound and every bit pattern is valid. The
        // reference lives no longer than `self.map`.
        unsafe { &*(self.map.as_ptr() as *const Header) }
    }

    fn range(&self, r: Region, off: usize, len: usize) -> Option<usize> {
        let (base, size) = match r {
            Region::Request => (self.layout.req_off(), self.layout.ctrl_bytes),
            Region::Response => (self.layout.resp_off(), self.layout.ctrl_bytes),
            Region::Data => (self.layout.data_off(), self.layout.data_bytes),
        };
        let end = off.checked_add(len)?;
        (end <= size).then_some(base + off)
    }

    /// Copy `len` bytes out of a region. `false` if out of bounds.
    ///
    /// # Safety
    /// `dst` must be valid for `len` byte writes and not overlap the mapping.
    unsafe fn copy_out(&self, r: Region, off: usize, dst: *mut u8, len: usize) -> bool {
        let Some(at) = self.range(r, off, len) else {
            return false;
        };
        // SAFETY: `at..at+len` lies inside the mapping (checked); `dst` is
        // valid for `len` writes and disjoint (caller contract). No reference
        // into shared memory is created: a concurrent write by a misbehaving
        // peer can only change the copied values, which are treated as
        // untrusted.
        unsafe { ptr::copy_nonoverlapping(self.map.as_ptr().add(at), dst, len) };
        true
    }

    /// Copy `len` bytes into a region. `false` if out of bounds.
    ///
    /// # Safety
    /// `src` must be valid for `len` byte reads and not overlap the mapping.
    unsafe fn copy_in(&self, r: Region, off: usize, src: *const u8, len: usize) -> bool {
        let Some(at) = self.range(r, off, len) else {
            return false;
        };
        // SAFETY: as in `copy_out`, with `src` valid for `len` reads.
        unsafe { ptr::copy_nonoverlapping(src, self.map.as_mut_ptr().add(at), len) };
        true
    }

    /// Copy bytes out of a region into `dst`. `false` if out of bounds.
    pub fn read(&self, r: Region, off: usize, dst: &mut [u8]) -> bool {
        // SAFETY: `dst` is a live local buffer of exactly that length and,
        // being a Rust slice, cannot alias the shared mapping we never
        // borrow.
        unsafe { self.copy_out(r, off, dst.as_mut_ptr(), dst.len()) }
    }

    /// Copy `src` into a region. `false` if out of bounds.
    pub fn write(&self, r: Region, off: usize, src: &[u8]) -> bool {
        // SAFETY: as in `read`.
        unsafe { self.copy_in(r, off, src.as_ptr(), src.len()) }
    }

    pub fn read_f32(&self, off: usize, dst: &mut [f32]) -> bool {
        match dst.len().checked_mul(4) {
            // SAFETY: `dst` is valid for `n` byte writes (f32 has no invalid
            // bit patterns) and is not part of the mapping.
            Some(n) => unsafe { self.copy_out(Region::Data, off, dst.as_mut_ptr().cast(), n) },
            None => false,
        }
    }

    pub fn write_f32(&self, off: usize, src: &[f32]) -> bool {
        match src.len().checked_mul(4) {
            // SAFETY: `src` is valid for `n` byte reads.
            Some(n) => unsafe { self.copy_in(Region::Data, off, src.as_ptr().cast(), n) },
            None => false,
        }
    }
}
