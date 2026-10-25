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
//! `max_elems` elements, matmuls into row x column (x K-slice) blocks of at
//! most `max_work` padded multiply-adds (whole kernel tiles and K-steps;
//! never below one tile and one K-step). The engine derives these limits
//! from the slice options and the per-dispatch time cap.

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
    /// Matmul: depth of this block's K slice (`k` when not K-split).
    /// Element-wise: 0.
    pub depth: u32,
    /// Matmul: add to the stored output instead of overwriting it (every
    /// K slice but the first). Row ops: combine with the stored partial
    /// (every column slice of a row but the first).
    pub accumulate: bool,
    /// Row ops: elements of tensor a readable from its offset (the placed
    /// span, clamped to the tensor). Others: 0.
    pub valid: u32,
    /// Matmul: starting column `c0` of this block in `0..n`. Others: 0.
    pub c0: u32,
    /// Matmul: true when this block covers the final K slice (`k0 + kk == k`).
    /// Fused `+ bias + ReLU` applies only on the final K slice. Others: false.
    pub last_k: bool,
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
            depth: 0,
            accumulate: false,
            valid: 0,
            c0: 0,
            last_k: false,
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

/// Kernel launch granularity of a matmul kernel, used to measure the work of
/// a block in *padded* units: the GPU runs whole workgroup tiles and whole
/// K-steps whatever the block's exact size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MatmulTiling {
    /// Output tile edge of one workgroup (rows and columns).
    pub edge: u32,
    /// K granularity of the kernel's inner loop (1 = any depth).
    pub k_step: u32,
}

impl MatmulTiling {
    /// Padded multiply-adds of a `rows x cols x depth` block.
    pub fn work(&self, rows: u64, cols: u64, depth: u64) -> u64 {
        let e = u64::from(self.edge.max(1));
        let s = u64::from(self.k_step.max(1));
        rows.div_ceil(e) * e * (cols.div_ceil(e) * e) * (depth.div_ceil(s) * s)
    }

    /// Smallest possible block: one tile, one K-step.
    pub fn min_work(&self) -> u64 {
        self.work(1, 1, 1)
    }
}

/// Split `out[m x n] = a[m x k] * b[k x n]` into blocks of rows of A/C,
/// columns of B/C and, when needed, depth slices of K. B must fit one window.
///
/// `max_work` caps the padded work ([`MatmulTiling::work`]) of one block.
/// The split prefers, in order: whole rows (row blocks that are multiples of
/// the tile edge), then whole-K column blocks one tile high, then K-split
/// slices of one output tile with a depth that is a multiple of `k_step`.
/// Blocks are never smaller than one tile and one K-step, so a block exceeds
/// `max_work` only when [`MatmulTiling::min_work`] does; callers that must
/// enforce the cap check that first.
///
/// Without K-split every output element is computed by one block with the
/// same k-order as an unsplit dispatch, so results are bit-identical. With
/// K-split, the slices of one output block are pushed consecutively; the
/// first has `accumulate == false` (stores), the others add to it, so the
/// summation order (and rounding) differs from the unsplit kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn split_matmul(
    g: &WindowGeom,
    starts: [u64; 3],
    m: u32,
    k: u32,
    n: u32,
    tiling: MatmulTiling,
    max_work: Option<u64>,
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
    let edge = u64::from(tiling.edge.max(1));
    let step = u64::from(tiling.k_step.max(1));
    let pad = |x: u64, e: u64| x.div_ceil(e) * e;
    // Work limits: rows, columns and depth per block.
    let (rows_work, cols, depth) = match max_work {
        Some(cap) if tiling.work(m64, n64, k64) > cap => {
            let (pn, pk) = (pad(n64, edge), pad(k64, step));
            if tiling.work(edge, n64, k64) <= cap {
                let r = cap / (pn * pk);
                (r - r % edge, n64, k64)
            } else if tiling.work(edge, edge, k64) <= cap {
                let c = cap / (edge * pk);
                (edge, (c - c % edge).min(n64), k64)
            } else {
                let d = cap / (edge * edge);
                (edge, edge.min(n64), (d - d % step).max(step).min(k64))
            }
        }
        _ => (m64, n64, k64),
    };
    let block = |r0: u64, rr: u64, c0: u64, cc: u64, k0: u64, kk: u64| {
        let mut p = g.place3(
            [
                starts[0] + (r0 * k64 + k0) * 4,
                starts[1] + (k0 * n64 + c0) * 4,
                starts[2] + (r0 * n64 + c0) * 4,
            ],
            [
                ((rr - 1) * k64 + kk) * 4,
                ((kk - 1) * n64 + cc) * 4,
                ((rr - 1) * n64 + cc) * 4,
            ],
            rr as u32,
        )?;
        p.cols = cc as u32;
        p.depth = kk as u32;
        p.accumulate = k0 > 0;
        p.c0 = c0 as u32;
        p.last_k = k0 + kk == k64;
        Some(p)
    };
    if cols == n64 && rows_work >= m64 && depth == k64 {
        if let Some(p) = block(0, m64, 0, n64, 0, k64) {
            return push(out, p, max_pieces);
        }
    }
    // Window limit: a block's A rows (at the full stride k) and C rows (at
    // the full stride n).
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
    let count = m64
        .div_ceil(rows)
        .saturating_mul(n64.div_ceil(cols))
        .saturating_mul(k64.div_ceil(depth));
    if count > max_pieces as u64 {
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
            let mut k0 = 0u64;
            while k0 < k64 {
                let kk = depth.min(k64 - k0);
                let p = block(r0, rr, c0, cc, k0, kk).ok_or(CoreError::CapacityExceeded(
                    "matmul row chunk does not fit a binding window",
                ))?;
                push(out, p, max_pieces)?;
                k0 += kk;
            }
            c0 += cc;
        }
        r0 += rr;
    }
    Ok(())
}

/// One tensor of a row op (reductions, softmax passes) as [`split_rows`]
/// sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowTensor {
    /// Byte offset of the tensor in the arena buffer.
    pub start: u64,
    /// Elements between the starts of consecutive rows.
    pub stride: u64,
    /// Elements per row a block touches: `None` = the block's column slice
    /// (`c0 .. c0 + cc` of the row), `Some(w)` = `w` elements at the row
    /// start whatever the slice (per-row outputs and statistics).
    pub width: Option<u64>,
    /// Elements in the tensor; spans are clamped to it.
    pub len: u64,
}

/// Split a row op over `rows` rows of `cols` columns into blocks of whole
/// rows, or, when one row is too long for the work cap or a window, into
/// column slices of one row (multiples of `unit` columns; the first slice of
/// a row has `accumulate == false`, the rest combine with it). `[a, b, out]`
/// describe the three bound tensors.
///
/// The work of a block is `rows x cols` rounded up to whole `unit`s per row
/// (one `unit`-wide workgroup per row); `max_units` caps it (at least one
/// row of one `unit`). Errors when more than `max_pieces` dispatches would
/// be needed or a minimal block does not fit a window.
#[allow(clippy::too_many_arguments)]
pub(crate) fn split_rows(
    g: &WindowGeom,
    t: [RowTensor; 3],
    rows: u64,
    cols: u64,
    unit: u64,
    max_units: Option<u64>,
    max_pieces: usize,
    out: &mut Vec<Piece>,
) -> Result<()> {
    if rows == 0 || cols == 0 || unit == 0 {
        return Err(CoreError::CapacityExceeded("row op needs rows and columns"));
    }
    let padded = cols.div_ceil(unit) * unit;
    let room = g.window.saturating_sub(g.align) / 4;
    let span = |x: &RowTensor, rr: u64, cc: u64| (rr - 1) * x.stride + x.width.unwrap_or(cc);
    let block = |r0: u64, rr: u64, c0: u64, cc: u64| -> Option<Piece> {
        let mut win = [0u32; 3];
        let mut off = [0u32; 3];
        let mut valid = 0u64;
        for (i, x) in t.iter().enumerate() {
            let first = r0 * x.stride + if x.width.is_none() { c0 } else { 0 };
            let n = span(x, rr, cc).min(x.len.checked_sub(first)?);
            if n == 0 {
                return None;
            }
            (win[i], off[i]) = g.place(x.start + first * 4, n * 4)?;
            if i == 0 {
                valid = n;
            }
        }
        Some(Piece {
            windows: win,
            offsets: off,
            count: u32::try_from(rr).ok()?,
            cols: u32::try_from(cc).ok()?,
            depth: 0,
            accumulate: c0 > 0,
            valid: u32::try_from(valid).ok()?,
            c0: 0,
            last_k: false,
        })
    };
    let fits_work = max_units.is_none_or(|u| rows.saturating_mul(padded) <= u);
    if fits_work {
        if let Some(p) = block(0, rows, 0, cols) {
            return push(out, p, max_pieces);
        }
    }
    // Column slice: the whole row if it fits the work cap and a window.
    let mut cc = cols;
    if let Some(u) = max_units {
        if padded > u {
            cc = (u / unit * unit).max(unit);
        }
    }
    if t.iter().any(|x| x.width.is_none()) && cc > room {
        cc = room / unit * unit;
    }
    cc = cc.min(cols);
    let mut rr = 1;
    if cc == cols {
        rr = max_units.map_or(rows, |u| (u / padded).max(1)).min(rows);
        for x in &t {
            let w = x.width.unwrap_or(cc);
            let fit = match room.checked_sub(w) {
                None => 0,
                Some(r) if x.stride > 0 => r / x.stride + 1,
                Some(_) => rows,
            };
            rr = rr.min(fit);
        }
    }
    if cc == 0 || rr == 0 || t.iter().any(|x| x.width.unwrap_or(0) > room) {
        return Err(CoreError::CapacityExceeded(
            "one row of a row op exceeds a storage binding window",
        ));
    }
    let count = rows.div_ceil(rr).saturating_mul(cols.div_ceil(cc));
    if count > max_pieces as u64 {
        return Err(CoreError::CapacityExceeded(
            "chunked op needs more dispatches than max_dispatches",
        ));
    }
    let mut r0 = 0;
    while r0 < rows {
        let nr = rr.min(rows - r0);
        let mut c0 = 0;
        while c0 < cols {
            let nc = cc.min(cols - c0);
            // The short last row of a full reduction's first stage has no
            // elements in its later column slices: nothing to do there (its
            // first slice, at c0 = 0, always exists and stores).
            if r0 * t[0].stride + c0 >= t[0].len {
                break;
            }
            let p = block(r0, nr, c0, nc).ok_or(CoreError::CapacityExceeded(
                "row op block does not fit a binding window",
            ))?;
            push(out, p, max_pieces)?;
            c0 += nc;
        }
        r0 += nr;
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
        split_matmul(&G, starts, m, k, n, tl(64), None, 1 << 20, &mut v).unwrap();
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
        split_matmul(&G, [0, 1024, 2048], 8, 8, 8, tl(64), None, 16, &mut v).unwrap();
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
            tl(64),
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
            split_matmul(
                &G,
                [0, 100_000, 200_000],
                4,
                64,
                64,
                tl(64),
                None,
                16,
                &mut v
            ),
            Err(CoreError::CapacityExceeded(
                "matmul operand B exceeds one storage binding window"
            ))
        );
        // B = 1 x 1000 = 4000 B fits (aligned start), but one row of the
        // output (n = 1000 -> 4000 B) exceeds the 3840 B usable per chunk.
        assert_eq!(
            split_matmul(
                &G,
                [0, 102_400, 204_800],
                4,
                1,
                1000,
                tl(64),
                None,
                16,
                &mut v
            ),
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

    fn tl(edge: u32) -> MatmulTiling {
        MatmulTiling { edge, k_step: 1 }
    }

    /// Recover (row0, k0, col0) of a matmul block from its A and B
    /// placements, check every placement, the work cap and that each output
    /// element's K slices arrive in order (first stores, the rest
    /// accumulate) and cover K exactly once.
    fn mark_blocks(
        g: &WindowGeom,
        starts: [u64; 3],
        (m, k, n): (u64, u64, u64),
        pieces: &[Piece],
        cap: u64,
        tiling: MatmulTiling,
    ) {
        let mut next_k = vec![0u64; (m * n) as usize];
        for p in pieces {
            let a = (u64::from(p.windows[0]) + u64::from(p.offsets[0]) * 4 - starts[0]) / 4;
            let b = (u64::from(p.windows[1]) + u64::from(p.offsets[1]) * 4 - starts[1]) / 4;
            let c = (u64::from(p.windows[2]) + u64::from(p.offsets[2]) * 4 - starts[2]) / 4;
            let (rr, cc, kk) = (u64::from(p.count), u64::from(p.cols), u64::from(p.depth));
            let (r0, k0) = (a / k, a % k);
            let c0 = b - k0 * n;
            assert_eq!(c, r0 * n + c0, "C block start matches A row and B column");
            assert_eq!(p.accumulate, k0 > 0, "first K slice stores");
            assert_eq!(u64::from(p.c0), c0, "c0 matches B/C column start");
            assert_eq!(p.last_k, k0 + kk == k, "last_k marks only final K slice");
            check(
                g,
                starts[0] + a * 4,
                ((rr - 1) * k + kk) * 4,
                p.windows[0],
                p.offsets[0],
            );
            check(
                g,
                starts[1] + b * 4,
                ((kk - 1) * n + cc) * 4,
                p.windows[1],
                p.offsets[1],
            );
            check(
                g,
                starts[2] + c * 4,
                ((rr - 1) * n + cc) * 4,
                p.windows[2],
                p.offsets[2],
            );
            // Within the work cap unless the block is the minimum block.
            let e = u64::from(tiling.edge);
            assert!(
                tiling.work(rr, cc, kk) <= cap
                    || (rr <= e && cc <= e && kk <= u64::from(tiling.k_step)),
                "{rr}x{cc}x{kk} > {cap}"
            );
            for r in r0..r0 + rr {
                for col in c0..c0 + cc {
                    let nk = &mut next_k[(r * n + col) as usize];
                    assert_eq!(*nk, k0, "K slices in order, no gap or overlap");
                    *nk += kk;
                }
            }
        }
        assert!(
            next_k.iter().all(|&d| d == k),
            "every output element gets all of K exactly once"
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
        // (m, k, n, tiling, cap): column blocks, row blocks, K-split below
        // one whole-K tile, K-split with K-steps, and no split needed.
        let tiled = MatmulTiling {
            edge: 64,
            k_step: 16,
        };
        for (m, k, n, tiling, cap) in [
            (100u32, 16u32, 200u32, tl(8), 8 * 64 * 16u64),
            (300, 16, 32, tl(8), 8 * 32 * 16 * 3),
            (130, 40, 150, tl(8), 1000),
            (37, 1500, 9, tl(8), 8 * 8 * 300),
            (130, 200, 70, tiled, 64 * 64 * 48),
            (130, 40, 150, tiled, 1),
            (64, 8, 64, tl(64), 1 << 30),
        ] {
            let mut v = Vec::new();
            split_matmul(&big, starts, m, k, n, tiling, Some(cap), 1 << 20, &mut v).unwrap();
            let dims = (u64::from(m), u64::from(k), u64::from(n));
            mark_blocks(&big, starts, dims, &v, cap, tiling);
            for p in &v {
                // Blocks are whole tiles except the last row/column block,
                // and slices whole K-steps except the last.
                let a = (u64::from(p.windows[0]) + u64::from(p.offsets[0]) * 4 - starts[0]) / 4;
                let b = (u64::from(p.windows[1]) + u64::from(p.offsets[1]) * 4 - starts[1]) / 4;
                let (r0, k0) = (a / dims.1, a % dims.1);
                let c0 = b - k0 * dims.2;
                assert!(r0 + u64::from(p.count) == dims.0 || p.count % tiling.edge == 0);
                assert!(c0 + u64::from(p.cols) == dims.2 || p.cols % tiling.edge == 0);
                assert!(
                    k0 + u64::from(p.depth) == dims.1 || p.depth % tiling.k_step == 0,
                    "depth {}",
                    p.depth
                );
            }
        }
        // A zero cap means minimum blocks: 3 x 3 tiles x 8 K-steps of 1.
        let mut v = Vec::new();
        split_matmul(&big, starts, 20, 8, 20, tl(8), Some(0), 1 << 20, &mut v).unwrap();
        assert_eq!(v.len(), 3 * 3 * 8);
        mark_blocks(&big, starts, (20, 8, 20), &v, 0, tl(8));
        // 100x200 with 8x64 blocks: 13 row blocks x 4 column blocks.
        let mut v = Vec::new();
        split_matmul(
            &big,
            starts,
            100,
            16,
            200,
            tl(8),
            Some(8 * 64 * 16),
            1 << 20,
            &mut v,
        )
        .unwrap();
        assert_eq!(v.len(), 13 * 4);
        assert!(v.iter().all(|p| p.depth == 16 && !p.accumulate));
        // Huge K, one output tile: depth slices of cap / 64 = 300.
        let huge = WindowGeom {
            window: 4 << 20,
            buffer: 16 << 20,
            align: 256,
        };
        let hs = [0u64, 4 << 20, 8 << 20];
        let mut v = Vec::new();
        split_matmul(
            &huge,
            hs,
            5,
            100_000,
            3,
            tl(8),
            Some(64 * 300),
            1 << 20,
            &mut v,
        )
        .unwrap();
        assert_eq!(v.len(), 100_000usize.div_ceil(300));
        mark_blocks(&huge, hs, (5, 100_000, 3), &v, 64 * 300, tl(8));
        // Too many blocks for max_pieces: clean error, nothing pushed.
        let mut v = Vec::new();
        assert!(split_matmul(
            &big,
            starts,
            100,
            16,
            200,
            tl(8),
            Some(8 * 64 * 16),
            10,
            &mut v
        )
        .is_err());
        assert!(v.is_empty());
    }

    /// Recover each block's (row, column) range from tensor a's placement
    /// (a has stride `cols`) and check coverage, caps and windows.
    fn check_rows(
        g: &WindowGeom,
        t: [RowTensor; 3],
        rows: u64,
        cols: u64,
        cap: Option<u64>,
        pieces: &[Piece],
    ) {
        let mut next_col = vec![0u64; rows as usize];
        for p in pieces {
            let first = (u64::from(p.windows[0]) + u64::from(p.offsets[0]) * 4 - t[0].start) / 4;
            let (r0, c0) = (first / cols, first % cols);
            let (rr, cc) = (u64::from(p.count), u64::from(p.cols));
            assert_eq!(p.accumulate, c0 > 0);
            assert!(rr == 1 || cc == cols, "multi-row blocks hold whole rows");
            if let Some(u) = cap {
                assert!(rr * cc.div_ceil(64) * 64 <= u.max(64), "{rr}x{cc} > {u}");
            }
            for (i, x) in t.iter().enumerate() {
                let f = r0 * x.stride + if x.width.is_none() { c0 } else { 0 };
                let n = ((rr - 1) * x.stride + x.width.unwrap_or(cc)).min(x.len - f);
                check(g, x.start + f * 4, n * 4, p.windows[i], p.offsets[i]);
                if i == 0 {
                    assert_eq!(u64::from(p.valid), n);
                }
            }
            for r in r0..r0 + rr {
                assert_eq!(next_col[r as usize], c0, "slices in order, no overlap");
                next_col[r as usize] += cc;
            }
        }
        assert!(next_col.iter().all(|&c| c == cols), "every column once");
    }

    #[test]
    fn rows_split_by_cap_and_window() {
        let big = WindowGeom {
            window: 65536,
            buffer: 1 << 24,
            align: 256,
        };
        // (rows, cols, cap): no split, row blocks, column slices (long rows
        // and the cap), a row longer than a window, odd sizes.
        for (g, rows, cols, cap) in [
            (big, 10u64, 100u64, None),
            (big, 1000, 100, Some(128 * 10)),
            (big, 3, 5000, Some(1000)),
            (G, 2, 3000, None),
            (G, 7, 1, Some(64)),
            (G, 1, 1, Some(0)),
            (big, 4097, 33, Some(64 * 100)),
        ] {
            let t = [
                RowTensor {
                    start: 512,
                    stride: cols,
                    width: None,
                    len: rows * cols,
                },
                RowTensor {
                    start: 512 + rows * cols * 4 + 4,
                    stride: 2,
                    width: Some(2),
                    len: rows * 2,
                },
                RowTensor {
                    start: 512 + rows * cols * 4 + 4 + rows * 8 + 12,
                    stride: 1,
                    width: Some(1),
                    len: rows,
                },
            ];
            let mut v = Vec::new();
            split_rows(&g, t, rows, cols, 64, cap, 1 << 20, &mut v).unwrap();
            check_rows(&g, t, rows, cols, cap, &v);
            if cap.is_none() && rows * cols * 4 < g.window - g.align {
                assert_eq!(v.len(), 1);
            }
        }
        // A short last row (full reduction stage 1: 10 rows of 64 over 600
        // elements) is clamped: the last block's `valid` stops at the end.
        let t = [
            RowTensor {
                start: 0,
                stride: 64,
                width: None,
                len: 600,
            },
            RowTensor {
                start: 4096,
                stride: 1,
                width: Some(1),
                len: 10,
            },
            RowTensor {
                start: 4096,
                stride: 1,
                width: Some(1),
                len: 10,
            },
        ];
        let mut v = Vec::new();
        split_rows(&G, t, 10, 64, 64, Some(64 * 4), 100, &mut v).unwrap();
        assert_eq!(v.len(), 3);
        assert_eq!(v[2].valid, 600 - 8 * 64);
        // Column-sliced short last row (15000 = 14 x 1024 + 664, slices of
        // 960 columns): the last row gets one slice, nothing past the end.
        let x = RowTensor {
            start: 0,
            stride: 1024,
            width: None,
            len: 15_000,
        };
        let part = RowTensor {
            start: 60_416,
            stride: 1,
            width: Some(1),
            len: 15,
        };
        let mut v = Vec::new();
        split_rows(&G, [x, part, part], 15, 1024, 64, None, 100, &mut v).unwrap();
        assert_eq!(v.len(), 14 * 2 + 1);
        let last = v.last().unwrap();
        assert_eq!((last.cols, last.valid, last.accumulate), (960, 664, false));
        // Too many pieces: clean error.
        let mut v = Vec::new();
        assert!(split_rows(&G, t, 10, 64, 64, Some(64), 5, &mut v).is_err());
    }

    #[test]
    fn matmul_tiling_work_is_padded() {
        let t = MatmulTiling {
            edge: 64,
            k_step: 16,
        };
        assert_eq!(t.min_work(), 64 * 64 * 16);
        assert_eq!(t.work(65, 1, 17), 128 * 64 * 32);
        assert_eq!(tl(8).work(8, 8, 3), 8 * 8 * 3);
    }
}
