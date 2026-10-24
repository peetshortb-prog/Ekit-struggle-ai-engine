//! Prepare-time splitting of ops into dispatches whose tensors each fit one
//! storage-binding window.
//!
//! Kernels see three windows of the slot's arena buffer (operand a, operand
//! b, output), each `window` bytes long and placed with its own dynamic
//! offset. A window offset must be a multiple of
//! `min_storage_buffer_offset_alignment` (256 in the wgpu 30.0.1 defaults),
//! so a window starts at the tensor (or chunk) start rounded down to that
//! alignment, and the kernel gets the remaining element offset inside the
//! window. Everything here is integer arithmetic done once in `prepare`.

use crate::error::{CoreError, Result};

/// Geometry of the binding windows of one engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WindowGeom {
    /// Bytes per window (the bound size of each storage binding). A multiple
    /// of `align`, at most `buffer`.
    pub window: u64,
    /// Bytes of the arena buffer the windows are placed in. A multiple of
    /// `align`.
    pub buffer: u64,
    /// `min_storage_buffer_offset_alignment` (bytes, power of two, >= 4).
    pub align: u64,
}

/// One dispatch's view of its tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Piece {
    /// Byte offset of each window (a, b, out) in the arena buffer: the
    /// dynamic offsets of bindings 0, 1, 2.
    pub windows: [u32; 3],
    /// Element offset of each tensor (chunk) inside its window.
    pub offsets: [u32; 3],
    /// Element-wise: elements in this chunk. Matmul: rows of A/C.
    pub count: u32,
}

impl WindowGeom {
    /// Place a window over the byte range `[start, start + bytes)`. Returns
    /// `(window offset, element offset inside it)`, or `None` if the range
    /// does not fit one window.
    pub fn place(&self, start: u64, bytes: u64) -> Option<(u32, u32)> {
        let end = start.checked_add(bytes)?;
        if end > self.buffer || self.window > self.buffer {
            return None;
        }
        let mut off = start / self.align * self.align;
        if off + self.window > self.buffer {
            // Near the end of the buffer: slide the window back so it stays
            // inside; `buffer - window` is aligned since both are.
            off = (self.buffer - self.window) / self.align * self.align;
        }
        if start < off || end > off + self.window {
            return None;
        }
        Some((
            u32::try_from(off).ok()?,
            u32::try_from((start - off) / 4).ok()?,
        ))
    }

    /// Elements per element-wise chunk: the largest multiple of `align / 4`
    /// elements that fits a window whatever the chunk's misalignment (< align).
    /// Consecutive chunk starts therefore stay congruent modulo `align`.
    /// Zero if the window is smaller than two alignment units.
    pub fn ew_chunk_elems(&self) -> u64 {
        self.window.saturating_sub(self.align) / self.align * self.align / 4
    }

    fn place3(&self, starts: [u64; 3], bytes: [u64; 3], count: u32) -> Option<Piece> {
        let (wa, oa) = self.place(starts[0], bytes[0])?;
        let (wb, ob) = self.place(starts[1], bytes[1])?;
        let (wc, oc) = self.place(starts[2], bytes[2])?;
        Some(Piece {
            windows: [wa, wb, wc],
            offsets: [oa, ob, oc],
            count,
        })
    }
}

/// Split an element-wise op over `len` elements whose tensors start at byte
/// offsets `[a, b, out]`. One piece when all three fit a window, otherwise
/// chunks of [`WindowGeom::ew_chunk_elems`] elements. Errors (without
/// allocating more than `max_pieces` entries) when more than `max_pieces`
/// dispatches would be needed or the window is too small to chunk.
pub(crate) fn split_elementwise(
    g: &WindowGeom,
    starts: [u64; 3],
    len: u32,
    max_pieces: usize,
    out: &mut Vec<Piece>,
) -> Result<()> {
    let bytes = u64::from(len) * 4;
    if let Some(p) = g.place3(starts, [bytes; 3], len) {
        return push(out, p, max_pieces);
    }
    let ce = g.ew_chunk_elems();
    if ce == 0 {
        return Err(CoreError::CapacityExceeded(
            "storage binding window too small to split an element-wise op",
        ));
    }
    let n = u64::from(len).div_ceil(ce);
    if n > max_pieces as u64 {
        return Err(CoreError::CapacityExceeded(
            "chunked op needs more dispatches than max_dispatches",
        ));
    }
    let mut c0 = 0u64;
    while c0 < u64::from(len) {
        let clen = ce.min(u64::from(len) - c0);
        let p = g
            .place3(starts.map(|s| s + c0 * 4), [clen * 4; 3], clen as u32)
            .ok_or(CoreError::CapacityExceeded(
                "element-wise chunk does not fit a binding window",
            ))?;
        push(out, p, max_pieces)?;
        c0 += clen;
    }
    Ok(())
}

/// Split `out[m x n] = a[m x k] * b[k x n]` over rows of A and C. B must fit
/// one window (it is read whole by every row). Row chunks are rounded down
/// to a multiple of `row_multiple` (the kernel's output tile height) when
/// at least that many rows fit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn split_matmul(
    g: &WindowGeom,
    starts: [u64; 3],
    m: u32,
    k: u32,
    n: u32,
    row_multiple: u32,
    max_pieces: usize,
    out: &mut Vec<Piece>,
) -> Result<()> {
    let (m64, k64, n64) = (u64::from(m), u64::from(k), u64::from(n));
    let b_bytes = k64 * n64 * 4;
    if g.place(starts[1], b_bytes).is_none() {
        return Err(CoreError::CapacityExceeded(
            "matmul operand B exceeds one storage binding window",
        ));
    }
    if let Some(p) = g.place3(starts, [m64 * k64 * 4, b_bytes, m64 * n64 * 4], m) {
        return push(out, p, max_pieces);
    }
    let room = g.window.saturating_sub(g.align);
    let mut rows = (room / (k64 * 4)).min(room / (n64 * 4)).min(m64);
    if rows == 0 {
        return Err(CoreError::CapacityExceeded(
            "one row of matmul operand A or output exceeds a storage binding window",
        ));
    }
    let mult = u64::from(row_multiple.max(1));
    if rows >= mult {
        rows -= rows % mult;
    }
    if m64.div_ceil(rows) > max_pieces as u64 {
        return Err(CoreError::CapacityExceeded(
            "chunked op needs more dispatches than max_dispatches",
        ));
    }
    let mut r0 = 0u64;
    while r0 < m64 {
        let rr = rows.min(m64 - r0);
        let p = g
            .place3(
                [
                    starts[0] + r0 * k64 * 4,
                    starts[1],
                    starts[2] + r0 * n64 * 4,
                ],
                [rr * k64 * 4, b_bytes, rr * n64 * 4],
                rr as u32,
            )
            .ok_or(CoreError::CapacityExceeded(
                "matmul row chunk does not fit a binding window",
            ))?;
        push(out, p, max_pieces)?;
        r0 += rr;
    }
    Ok(())
}

fn push(out: &mut Vec<Piece>, p: Piece, max: usize) -> Result<()> {
    if out.len() >= max {
        return Err(CoreError::CapacityExceeded(
            "graph needs more dispatches than max_dispatches",
        ));
    }
    out.push(p);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: WindowGeom = WindowGeom {
        window: 4096,
        buffer: 1 << 20,
        align: 256,
    };

    /// Every element of [start, start + bytes) is inside the placed window,
    /// the window is aligned and inside the buffer.
    fn check(g: &WindowGeom, start: u64, bytes: u64, w: u32, o: u32) {
        let w = u64::from(w);
        assert_eq!(w % g.align, 0, "window offset aligned");
        assert!(w + g.window <= g.buffer, "window inside buffer");
        assert_eq!(w + u64::from(o) * 4, start, "offset recovers start");
        assert!(start + bytes <= w + g.window, "range inside window");
    }

    #[test]
    fn place_aligned_misaligned_and_at_end() {
        for start in [0u64, 4, 252, 256, 260, 4092, 1000 * 4] {
            let (w, o) = G.place(start, 1024).unwrap();
            check(&G, start, 1024, w, o);
        }
        // A whole window from an aligned start fits; one more element doesn't.
        assert!(G.place(256, 4096).is_some());
        assert!(G.place(256, 4100).is_none());
        // Misaligned by 4: the window starts 4 bytes earlier.
        assert!(G.place(260, 4092).is_some());
        assert!(G.place(260, 4096).is_none());
        // Range ending at the buffer end slides the window back.
        let start = G.buffer - 100 * 4;
        let (w, o) = G.place(start, 400).unwrap();
        check(&G, start, 400, w, o);
        assert_eq!(u64::from(w), G.buffer - G.window);
        // Out of buffer.
        assert!(G.place(G.buffer - 4, 8).is_none());
    }

    #[test]
    fn ew_chunks_are_aligned_multiples() {
        assert_eq!(G.ew_chunk_elems(), (4096 - 256) / 4);
        assert_eq!(G.ew_chunk_elems() % (G.align / 4), 0);
        let tiny = WindowGeom { window: 256, ..G };
        assert_eq!(tiny.ew_chunk_elems(), 0);
    }

    fn ew(starts: [u64; 3], len: u32) -> Vec<Piece> {
        let mut v = Vec::new();
        split_elementwise(&G, starts, len, 1 << 20, &mut v).unwrap();
        v
    }

    #[test]
    fn ew_single_vs_chunked_and_coverage() {
        let ce = G.ew_chunk_elems() as u32; // 960
                                            // Just under / at one window from aligned starts: single dispatch.
        assert_eq!(ew([0, 4096, 8192], 1023).len(), 1);
        assert_eq!(ew([0, 4096, 8192], 1024).len(), 1);
        // Over: chunked.
        assert_eq!(ew([0, 8192, 16384], 1025).len(), 2);
        // Misaligned base (4 bytes): 1024 no longer fits one window.
        assert_eq!(ew([4, 8192, 16384], 1024).len(), 2);
        for (starts, len) in [
            ([0u64, 40_000, 80_000], 3 * ce + 1),
            ([4, 40_004, 80_012], 10_000),
            ([252, 44_000, 88_888], ce),
            ([0, 0, 40_000], 5000), // a == b
        ] {
            let pieces = ew(starts, len);
            let mut covered = 0u64;
            for p in &pieces {
                for (t, &base) in starts.iter().enumerate() {
                    let start = base + covered * 4;
                    check(
                        &G,
                        start,
                        u64::from(p.count) * 4,
                        p.windows[t],
                        p.offsets[t],
                    );
                }
                covered += u64::from(p.count);
            }
            assert_eq!(covered, u64::from(len), "every element exactly once");
            if pieces.len() > 1 {
                // Every chunk but the last has the aligned chunk size.
                for p in &pieces[..pieces.len() - 1] {
                    assert_eq!(p.count, ce);
                }
            }
        }
    }

    #[test]
    fn ew_errors_cleanly() {
        let tiny = WindowGeom { window: 256, ..G };
        let mut v = Vec::new();
        assert!(split_elementwise(&tiny, [0, 4096, 8192], 100, 64, &mut v).is_err());
        // Too many dispatches: refused before allocating them.
        let mut v = Vec::new();
        assert!(split_elementwise(&G, [0, 100_000, 200_000], 20_000, 4, &mut v).is_err());
        assert!(v.is_empty());
    }

    #[test]
    fn matmul_row_chunks() {
        // m=300, k=20, n=30: A = 24000 B, B = 2400 B, C = 36000 B.
        let (m, k, n) = (300u32, 20u32, 30u32);
        let starts = [0u64, 24_000, 26_400];
        let mut v = Vec::new();
        split_matmul(&G, starts, m, k, n, 64, 1 << 20, &mut v).unwrap();
        // room = 3840 B: 48 rows of A, 32 rows of C -> 32 rows (< 64, no rounding).
        assert!(v.len() > 1);
        let mut r0 = 0u64;
        for p in &v {
            assert!(p.count <= 32);
            let rr = u64::from(p.count);
            check(&G, starts[0] + r0 * 80, rr * 80, p.windows[0], p.offsets[0]);
            check(&G, starts[1], 2400, p.windows[1], p.offsets[1]);
            check(
                &G,
                starts[2] + r0 * 120,
                rr * 120,
                p.windows[2],
                p.offsets[2],
            );
            r0 += rr;
        }
        assert_eq!(r0, u64::from(m));
        // Small enough: one dispatch.
        let mut v = Vec::new();
        split_matmul(&G, [0, 1024, 2048], 8, 8, 8, 64, 16, &mut v).unwrap();
        assert_eq!(v.len(), 1);
        // Rounded to the tile height when >= 64 rows fit.
        let big = WindowGeom {
            window: 65536,
            buffer: 1 << 24,
            align: 256,
        };
        let mut v = Vec::new();
        split_matmul(
            &big,
            [0, 4_000_000, 4_100_000],
            1000,
            64,
            64,
            64,
            1 << 10,
            &mut v,
        )
        .unwrap();
        assert!(v[..v.len() - 1].iter().all(|p| p.count % 64 == 0));
    }

    #[test]
    fn matmul_rejects_cleanly() {
        let mut v = Vec::new();
        // B = 64 x 64 f32 = 16 KiB > 4 KiB window.
        assert_eq!(
            split_matmul(&G, [0, 100_000, 200_000], 4, 64, 64, 64, 16, &mut v),
            Err(CoreError::CapacityExceeded(
                "matmul operand B exceeds one storage binding window"
            ))
        );
        // B = 1 x 1000 = 4000 B fits (aligned start), but one row of the
        // output (n = 1000 -> 4000 B) exceeds the 3840 B usable per chunk.
        assert_eq!(
            split_matmul(&G, [0, 102_400, 204_800], 4, 1, 1000, 64, 16, &mut v),
            Err(CoreError::CapacityExceeded(
                "one row of matmul operand A or output exceeds a storage binding window"
            ))
        );
    }
}
