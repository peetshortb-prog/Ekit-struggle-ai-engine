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
//!
//! Plans prepared for budgeted execution (`GpuEngine::prepare_sliced`) are
//! additionally split by work: element-wise ops into chunks of at most
//! `max_elems` elements, matmuls into row x column blocks of at most
//! `max_macs` multiply-adds (whole kernel tiles; never below one tile).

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
    /// Matmul: columns of B/C in this block (the row stride stays the full
    /// `n`). Element-wise: 0.
    pub cols: u32,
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
            cols: 0,
        })
    }
}

/// Split an element-wise op over `len` elements whose tensors start at byte
/// offsets `[a, b, out]`. One piece when all three fit a window (and `len`
/// is within `max_elems`), otherwise chunks of [`WindowGeom::ew_chunk_elems`]
/// elements, or fewer when `max_elems` is smaller (rounded down to a multiple
/// of `align / 4` elements, at least one such unit, so chunk starts stay
/// congruent modulo `align`). Errors (without allocating more than
/// `max_pieces` entries) when more than `max_pieces` dispatches would be
/// needed or the window is too small to chunk.
pub(crate) fn split_elementwise(
    g: &WindowGeom,
    starts: [u64; 3],
    len: u32,
    max_elems: Option<u64>,
    max_pieces: usize,
    out: &mut Vec<Piece>,
) -> Result<()> {
    let bytes = u64::from(len) * 4;
    let within_cap = max_elems.is_none_or(|c| u64::from(len) <= c);
    if within_cap {
        if let Some(p) = g.place3(starts, [bytes; 3], len) {
            return push(out, p, max_pieces);
        }
    }
    let mut ce = g.ew_chunk_elems();
    if ce == 0 {
        return Err(CoreError::CapacityExceeded(
            "storage binding window too small to split an element-wise op",
        ));
    }
    if let Some(cap) = max_elems {
        let unit = g.align / 4;
        ce = ce.min((cap / unit * unit).max(unit));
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

/// Split `out[m x n] = a[m x k] * b[k x n]` into blocks of rows of A/C and,
/// when `max_macs` requires it, columns of B/C. B must fit one window (every
/// block reads all `k` rows of its column range). Row blocks are rounded
/// down to a multiple of `tile` (the kernel's output tile edge) when at least
/// that many rows fit; column blocks are whole tiles.
///
/// `max_macs` caps the multiply-adds (`rows * cols * k`) of one block, but a
/// block is never smaller than one `tile x tile` output tile (or the whole
/// matrix if smaller), so a block may exceed the cap when `tile * tile * k`
/// does. Every output element is computed by exactly one block with the same
/// k-order as an unsplit dispatch, so results are bit-identical.
#[allow(clippy::too_many_arguments)]
pub(crate) fn split_matmul(
    g: &WindowGeom,
    starts: [u64; 3],
    m: u32,
    k: u32,
    n: u32,
    tile: u32,
    max_macs: Option<u64>,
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
    let edge = u64::from(tile.max(1));
    // Work limits: columns per block and rows per block.
    let (cols, rows_work) = match max_macs {
        Some(cap) if m64 * n64 * k64 > cap => {
            if edge.min(m64) * n64 * k64 <= cap {
                let r = cap / (n64 * k64);
                (n64, if r >= edge { r - r % edge } else { r.max(1) })
            } else {
                let c = cap / (edge * k64);
                ((c - c % edge).max(edge).min(n64), edge)
            }
        }
        _ => (n64, m64),
    };
    let block = |r0: u64, rr: u64, c0: u64, cc: u64| {
        let mut p = g.place3(
            [
                starts[0] + r0 * k64 * 4,
                starts[1] + c0 * 4,
                starts[2] + (r0 * n64 + c0) * 4,
            ],
            [
                rr * k64 * 4,
                ((k64 - 1) * n64 + cc) * 4,
                ((rr - 1) * n64 + cc) * 4,
            ],
            rr as u32,
        )?;
        p.cols = cc as u32;
        Some(p)
    };
    if cols == n64 && rows_work >= m64 {
        if let Some(p) = block(0, m64, 0, n64) {
            return push(out, p, max_pieces);
        }
    }
    // Window limit: a block's A rows and C rows (at the full stride n).
    let room = g.window.saturating_sub(g.align);
    let mut rows = (room / (k64 * 4))
        .min(room / (n64 * 4))
        .min(m64)
        .min(rows_work);
    if rows == 0 {
        return Err(CoreError::CapacityExceeded(
            "one row of matmul operand A or output exceeds a storage binding window",
        ));
    }
    if rows >= edge {
        rows -= rows % edge;
    }
    if m64.div_ceil(rows) * n64.div_ceil(cols) > max_pieces as u64 {
        return Err(CoreError::CapacityExceeded(
            "chunked op needs more dispatches than max_dispatches",
        ));
    }
    let mut r0 = 0u64;
    while r0 < m64 {
        let rr = rows.min(m64 - r0);
        let mut c0 = 0u64;
        while c0 < n64 {
            let cc = cols.min(n64 - c0);
            let p = block(r0, rr, c0, cc).ok_or(CoreError::CapacityExceeded(
                "matmul row chunk does not fit a binding window",
            ))?;
            push(out, p, max_pieces)?;
            c0 += cc;
        }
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
        split_elementwise(&G, starts, len, None, 1 << 20, &mut v).unwrap();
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
        assert!(split_elementwise(&tiny, [0, 4096, 8192], 100, None, 64, &mut v).is_err());
        // Too many dispatches: refused before allocating them.
        let mut v = Vec::new();
        assert!(split_elementwise(&G, [0, 100_000, 200_000], 20_000, None, 4, &mut v).is_err());
        assert!(v.is_empty());
    }

    #[test]
    fn matmul_row_chunks() {
        // m=300, k=20, n=30: A = 24000 B, B = 2400 B, C = 36000 B.
        let (m, k, n) = (300u32, 20u32, 30u32);
        let starts = [0u64, 24_000, 26_400];
        let mut v = Vec::new();
        split_matmul(&G, starts, m, k, n, 64, None, 1 << 20, &mut v).unwrap();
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
        split_matmul(&G, [0, 1024, 2048], 8, 8, 8, 64, None, 16, &mut v).unwrap();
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
            None,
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
            split_matmul(&G, [0, 100_000, 200_000], 4, 64, 64, 64, None, 16, &mut v),
            Err(CoreError::CapacityExceeded(
                "matmul operand B exceeds one storage binding window"
            ))
        );
        // B = 1 x 1000 = 4000 B fits (aligned start), but one row of the
        // output (n = 1000 -> 4000 B) exceeds the 3840 B usable per chunk.
        assert_eq!(
            split_matmul(&G, [0, 102_400, 204_800], 4, 1, 1000, 64, None, 16, &mut v),
            Err(CoreError::CapacityExceeded(
                "one row of matmul operand A or output exceeds a storage binding window"
            ))
        );
    }

    #[test]
    fn ew_work_cap_slices_and_covers() {
        let unit = G.align / 4; // 64 elements
        for (cap, len) in [(1000u64, 5000u32), (10, 300), (64, 64), (100_000, 900)] {
            let starts = [4u64, 40_004, 80_012];
            let mut v = Vec::new();
            split_elementwise(&G, starts, len, Some(cap), 1 << 20, &mut v).unwrap();
            let eff = (cap / unit * unit).max(unit);
            let mut covered = 0u64;
            for p in &v {
                assert!(u64::from(p.count) <= eff.max(u64::from(len).min(cap)));
                for (t, &base) in starts.iter().enumerate() {
                    check(
                        &G,
                        base + covered * 4,
                        u64::from(p.count) * 4,
                        p.windows[t],
                        p.offsets[t],
                    );
                }
                covered += u64::from(p.count);
            }
            assert_eq!(covered, u64::from(len), "cap {cap} len {len}");
            if u64::from(len) > cap {
                assert_eq!(
                    v.len() as u64,
                    u64::from(len).div_ceil(eff.min(G.ew_chunk_elems()))
                );
            } else {
                assert_eq!(v.len(), 1);
            }
        }
        // A zero cap means the smallest unit.
        let mut v = Vec::new();
        split_elementwise(&G, [0, 40_000, 80_000], 1000, Some(0), 1 << 20, &mut v).unwrap();
        assert_eq!(v.len() as u64, 1000u64.div_ceil(unit));
        // Capped split that would need too many dispatches: clean error.
        let mut v = Vec::new();
        assert!(split_elementwise(&G, [0, 40_000, 80_000], 5000, Some(64), 8, &mut v).is_err());
    }

    /// Recover (row0, col0) of a matmul block from its A and C placements and
    /// mark every output element it covers.
    fn mark_blocks(
        g: &WindowGeom,
        starts: [u64; 3],
        (m, k, n): (u64, u64, u64),
        pieces: &[Piece],
        cap: u64,
        tile: u64,
    ) {
        let mut hits = vec![0u8; (m * n) as usize];
        for p in pieces {
            let a = u64::from(p.windows[0]) + u64::from(p.offsets[0]) * 4 - starts[0];
            let c = u64::from(p.windows[2]) + u64::from(p.offsets[2]) * 4 - starts[2];
            let b = u64::from(p.windows[1]) + u64::from(p.offsets[1]) * 4 - starts[1];
            let (rr, cc) = (u64::from(p.count), u64::from(p.cols));
            let r0 = a / (k * 4);
            let c0 = b / 4;
            assert_eq!(
                c / 4,
                r0 * n + c0,
                "C block start matches A row and B column"
            );
            check(
                g,
                starts[0] + r0 * k * 4,
                rr * k * 4,
                p.windows[0],
                p.offsets[0],
            );
            check(
                g,
                starts[1] + c0 * 4,
                ((k - 1) * n + cc) * 4,
                p.windows[1],
                p.offsets[1],
            );
            check(
                g,
                starts[2] + (r0 * n + c0) * 4,
                ((rr - 1) * n + cc) * 4,
                p.windows[2],
                p.offsets[2],
            );
            // Within the work cap unless the block is one tile (or less).
            assert!(
                rr * cc * k <= cap || (rr <= tile && cc <= tile),
                "{rr}x{cc}x{k} > {cap}"
            );
            for r in r0..r0 + rr {
                for col in c0..c0 + cc {
                    hits[(r * n + col) as usize] += 1;
                }
            }
        }
        assert!(
            hits.iter().all(|&h| h == 1),
            "every output element exactly once"
        );
    }

    #[test]
    fn matmul_work_cap_blocks_cover_once() {
        let big = WindowGeom {
            window: 65536,
            buffer: 1 << 24,
            align: 256,
        };
        let starts = [0u64, 1 << 20, 2 << 20];
        // (m, k, n, tile, cap): column blocks, row blocks, a cap below one
        // tile, and no split needed.
        for (m, k, n, tile, cap) in [
            (100u32, 16u32, 200u32, 8u32, 8 * 64 * 16u64),
            (300, 16, 32, 8, 8 * 32 * 16 * 3),
            (130, 40, 150, 64, 1000),
            (64, 8, 64, 64, 1 << 30),
        ] {
            let mut v = Vec::new();
            split_matmul(&big, starts, m, k, n, tile, Some(cap), 1 << 20, &mut v).unwrap();
            let dims = (u64::from(m), u64::from(k), u64::from(n));
            mark_blocks(&big, starts, dims, &v, cap, u64::from(tile));
            // Blocks are whole tiles except the last row/column block.
            for p in &v {
                let r0 = (u64::from(p.windows[0]) + u64::from(p.offsets[0]) * 4 - starts[0])
                    / (u64::from(k) * 4);
                let c0 = (u64::from(p.windows[1]) + u64::from(p.offsets[1]) * 4 - starts[1]) / 4;
                let last_row = r0 + u64::from(p.count) == dims.0;
                let last_col = c0 + u64::from(p.cols) == dims.2;
                assert!(last_row || p.count % tile == 0, "rows {}", p.count);
                assert!(last_col || p.cols % tile == 0, "cols {}", p.cols);
            }
        }
        // A zero cap means one tile per block.
        let mut v = Vec::new();
        split_matmul(&big, starts, 20, 8, 20, 8, Some(0), 1 << 20, &mut v).unwrap();
        assert_eq!(v.len(), 3 * 3);
        mark_blocks(&big, starts, (20, 8, 20), &v, 0, 8);
        // 100x200 with 8x64 blocks: 13 row blocks x 4 column blocks.
        let mut v = Vec::new();
        split_matmul(
            &big,
            starts,
            100,
            16,
            200,
            8,
            Some(8 * 64 * 16),
            1 << 20,
            &mut v,
        )
        .unwrap();
        assert_eq!(v.len(), 13 * 4);
        // Too many blocks for max_pieces: clean error, nothing pushed.
        let mut v = Vec::new();
        assert!(
            split_matmul(&big, starts, 100, 16, 200, 8, Some(8 * 64 * 16), 10, &mut v).is_err()
        );
        assert!(v.is_empty());
    }
}
