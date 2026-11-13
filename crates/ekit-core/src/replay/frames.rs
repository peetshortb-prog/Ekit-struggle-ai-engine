//! Replay format 13: compact frames (`spec/replay-v13.md`).
//!
//! A frame holds one record. Its words are cut into sections (the record's
//! parts); each section is coded as the XOR of its words with the same
//! section of the previous frame of the same class (the *base*): runs of
//! unchanged words cost a token, a changed word a 4-bit class and its
//! significant bytes. A key frame codes against nothing. Decoding gives
//! back exactly the record's words, which the format-12 parser then reads.

/// `RECZ`: the first word of every frame.
pub(crate) const FRAME_MARKER: u32 = 0x5245_435a;
/// Bytes of a frame's head: `RECZ`, marker, flags, payload bytes.
pub(crate) const FRAME_HEAD: usize = 16;
/// Frame flag: a key frame (codes against nothing).
pub(crate) const FLAG_KEY: u32 = 1;
/// Most sections a frame may hold.
pub(crate) const MAX_SECTIONS: usize = 16;
/// A zero run may reach at most this many words past its base section.
const RUN_PAST_BASE: usize = 64;
/// The writer ends a literal run at this many unchanged words.
const MIN_RUN: usize = 4;

const MARKER_PERCEPTION: u32 = 0x5245_4350; // "RECP"
const MARKER_LIFE_OP: u32 = 0x5245_434f; // "RECO"
/// Every record marker a frame may hold.
const MARKERS: [u32; 8] = [
    0x5245_4344, // RECD
    0x5245_434d, // RECM
    0x5245_4353, // RECS
    MARKER_PERCEPTION,
    0x5245_434c, // RECL
    MARKER_LIFE_OP,
    0x5245_4352, // RECR
    0x5245_4354, // RECT
];

/// Whether `marker` is a record marker a frame may hold.
pub(crate) fn known_marker(marker: u32) -> bool {
    MARKERS.contains(&marker)
}

/// Whether a frame of `marker` is a decision record (counted in the
/// header's `record_count`): every marker but perception and life events.
pub(crate) fn is_decision(marker: u32) -> bool {
    marker != MARKER_PERCEPTION && marker != MARKER_LIFE_OP
}

/// The base class of a marker: decision records, perception, life events.
fn class_of(marker: u32) -> usize {
    match marker {
        MARKER_PERCEPTION => 1,
        MARKER_LIFE_OP => 2,
        _ => 0,
    }
}

/// The largest frame, in bytes, a record of `words` words can take in at
/// most [`MAX_SECTIONS`] sections (a raw section is `4 * len` bytes after
/// a 5-byte length and its mode byte); `None` on overflow.
pub(crate) fn frame_bound(words: usize) -> Option<usize> {
    words
        .checked_mul(4)?
        .checked_add(FRAME_HEAD + MAX_SECTIONS * 6 + 3)
        .map(|b| b & !3)
}

/// The previous frame's sections of each class: what the next frame of
/// that class is coded against.
#[derive(Clone, Debug)]
pub(crate) struct Bases {
    sets: [Vec<Vec<u32>>; 3],
}

impl Default for Bases {
    fn default() -> Self {
        let set = || (0..MAX_SECTIONS).map(|_| Vec::new()).collect();
        Self {
            sets: [set(), set(), set()],
        }
    }
}

impl Bases {
    /// A key frame: every class codes against nothing (capacity is kept).
    pub(crate) fn reset(&mut self) {
        self.sets.iter_mut().flatten().for_each(Vec::clear);
    }

    /// The sections a frame of `marker` is coded against.
    pub(crate) fn of(&mut self, marker: u32) -> &mut [Vec<u32>] {
        &mut self.sets[class_of(marker)]
    }

    /// Reserve section `s` of the decision class for `words` words, so the
    /// first records of that size allocate nothing.
    pub(crate) fn reserve(&mut self, s: usize, words: usize) {
        self.sets[0][s].reserve_exact(words);
    }
}

/// Where a frame's bytes go: a `Vec` (files) or the replay ring.
pub(crate) trait Sink {
    fn put(&mut self, b: u8);
    fn put_all(&mut self, b: &[u8]);
    /// Bytes written so far.
    fn written(&self) -> usize;
    /// Forget everything written after the first `to` bytes.
    fn rewind(&mut self, to: usize);
    /// Overwrite byte `at` (already written).
    fn patch(&mut self, at: usize, b: u8);
}

impl Sink for &mut Vec<u8> {
    #[inline]
    fn put(&mut self, b: u8) {
        self.push(b);
    }
    #[inline]
    fn put_all(&mut self, b: &[u8]) {
        self.extend_from_slice(b);
    }
    fn written(&self) -> usize {
        self.len()
    }
    fn rewind(&mut self, to: usize) {
        self.truncate(to);
    }
    fn patch(&mut self, at: usize, b: u8) {
        self[at] = b;
    }
}

/// Writes one frame into the ring from byte `start`, wrapping at its end.
/// The caller has made room for the largest frame the record can take.
pub(crate) struct RingSink<'a> {
    ring: &'a mut [u8],
    start: usize,
    n: usize,
}

impl<'a> RingSink<'a> {
    pub(crate) fn new(ring: &'a mut [u8], start: usize) -> Self {
        Self { ring, start, n: 0 }
    }

    #[inline]
    fn at(&self, k: usize) -> usize {
        let p = self.start + k;
        if p >= self.ring.len() {
            p - self.ring.len()
        } else {
            p
        }
    }
}

impl Sink for RingSink<'_> {
    #[inline]
    fn put(&mut self, b: u8) {
        let p = self.at(self.n);
        self.ring[p] = b;
        self.n += 1;
    }
    #[inline]
    fn put_all(&mut self, b: &[u8]) {
        let p = self.at(self.n);
        let first = b.len().min(self.ring.len() - p);
        self.ring[p..p + first].copy_from_slice(&b[..first]);
        self.ring[..b.len() - first].copy_from_slice(&b[first..]);
        self.n += b.len();
    }
    fn written(&self) -> usize {
        self.n
    }
    fn rewind(&mut self, to: usize) {
        self.n = to;
    }
    fn patch(&mut self, at: usize, b: u8) {
        let p = self.at(at);
        self.ring[p] = b;
    }
}

/// Writes one frame: its head, then its sections in order, then the
/// payload length and the padding ([`FrameWriter::finish`]).
pub(crate) struct FrameWriter<'a, S: Sink> {
    out: S,
    bases: &'a mut [Vec<u32>],
    staging: &'a mut Vec<u32>,
    sections: usize,
}

impl<'a, S: Sink> FrameWriter<'a, S> {
    /// Start a frame of `marker` into `out` (empty), coded against
    /// `bases` (the caller has reset them for a key frame).
    pub(crate) fn new(
        mut out: S,
        marker: u32,
        key: bool,
        bases: &'a mut [Vec<u32>],
        staging: &'a mut Vec<u32>,
    ) -> Self {
        let flags = if key { FLAG_KEY } else { 0 };
        for w in [FRAME_MARKER, marker, flags, 0] {
            out.put_all(&w.to_le_bytes());
        }
        Self {
            out,
            bases,
            staging,
            sections: 0,
        }
    }

    /// The next section: these words.
    pub(crate) fn sec(&mut self, words: &[u32]) {
        let s = self.sections;
        assert!(s < MAX_SECTIONS, "a frame has at most 16 sections");
        encode_section(&mut self.out, words, &mut self.bases[s]);
        self.sections += 1;
    }

    /// The next section, assembled by `fill` (into a buffer the log
    /// keeps, so it allocates only when a larger section first comes).
    pub(crate) fn sec_with(&mut self, fill: impl FnOnce(&mut Vec<u32>)) {
        let mut st = std::mem::take(self.staging);
        st.clear();
        fill(&mut st);
        self.sec(&st);
        *self.staging = st;
    }

    /// Patch the payload length, pad to 4 bytes; the frame's size in bytes.
    pub(crate) fn finish(mut self) -> usize {
        let n = self.out.written() - FRAME_HEAD;
        for (k, b) in (n as u32).to_le_bytes().into_iter().enumerate() {
            self.out.patch(12 + k, b);
        }
        while !self.out.written().is_multiple_of(4) {
            self.out.put(0);
        }
        self.out.written()
    }
}

/// A changed word's class (spec section 3), the value whose low bytes are
/// stored, and how many bytes.
#[inline]
fn class(x: u32) -> (u8, u32, usize) {
    if x == 0 {
        return (0, 0, 0);
    }
    if x == u32::MAX {
        return (8, 0, 0);
    }
    let lo = 4 - (x.leading_zeros() / 8) as usize;
    let hi = 4 - (x.trailing_zeros() / 8) as usize;
    if hi < lo {
        (4 + hi as u8, x >> (32 - 8 * hi), hi)
    } else {
        (lo as u8, x, lo)
    }
}

/// The first `i' >= i` where `a` and `b` differ, or `m` (bulk compares
/// first: most of a delta frame is unchanged).
#[inline]
fn equal_run(a: &[u32], b: &[u32], mut i: usize, m: usize) -> usize {
    // Eight words at a time, no call: the compiler makes it vector compares.
    let same = |i: usize, n: usize| {
        let (x, y) = (&a[i..i + n], &b[i..i + n]);
        (0..n).fold(0, |acc, k| acc | (x[k] ^ y[k])) == 0
    };
    while i + 16 <= m && same(i, 16) {
        i += 16;
    }
    while i + 4 <= m && same(i, 4) {
        i += 4;
    }
    while i < m && a[i] == b[i] {
        i += 1;
    }
    i
}

/// Bytes a section's code is put together in before it goes to the sink in
/// one piece (a word costs at most 5 bytes: no per-byte sink calls).
const STAGE: usize = 4096;

struct Stage<'o, S: Sink> {
    out: &'o mut S,
    buf: [u8; STAGE],
    n: usize,
}

impl<S: Sink> Stage<'_, S> {
    #[inline]
    fn room(&mut self, k: usize) {
        if self.n + k > STAGE {
            self.flush();
        }
    }
    fn flush(&mut self) {
        self.out.put_all(&self.buf[..self.n]);
        self.n = 0;
    }
    /// Bytes written so far, staged ones too.
    fn written(&self) -> usize {
        self.out.written() + self.n
    }
    #[inline]
    fn varint(&mut self, mut v: u32) {
        self.room(5);
        if v < 0x80 {
            self.buf[self.n] = v as u8;
            self.n += 1;
            return;
        }
        while v >= 0x80 {
            self.buf[self.n] = v as u8 | 0x80;
            self.n += 1;
            v >>= 7;
        }
        self.buf[self.n] = v as u8;
        self.n += 1;
    }
    /// One tag byte and the bytes of up to two words.
    #[inline]
    fn pair(&mut self, a: (u8, u32, usize), b: (u8, u32, usize)) {
        self.room(9);
        self.buf[self.n] = a.0 | (b.0 << 4);
        self.n += 1;
        self.buf[self.n..self.n + 4].copy_from_slice(&a.1.to_le_bytes());
        self.n += a.2;
        self.buf[self.n..self.n + 4].copy_from_slice(&b.1.to_le_bytes());
        self.n += b.2;
    }
}

/// Code `new` against `base` into `out`, and make `base` equal `new`.
fn encode_section<S: Sink>(out: &mut S, new: &[u32], base: &mut Vec<u32>) {
    let n = new.len();
    let mut st = Stage {
        out,
        buf: [0; STAGE],
        n: 0,
    };
    st.varint(n as u32);
    st.flush();
    let mode_at = st.written();
    st.out.put(0);
    let start = st.written();
    let m = base.len().min(n);
    let mut i = 0;
    let mut raw = false;
    while i < n {
        // Unchanged words (past the base: zeros, at most 64 at a time).
        let z0 = i;
        i = equal_run(new, base, i, m);
        if i >= m {
            let lim = (z0.max(m) + RUN_PAST_BASE).min(n);
            while i + 8 <= lim && new[i..i + 8] == [0; 8] {
                i += 8;
            }
            while i < lim && new[i] == 0 {
                i += 1;
            }
        }
        // Changed words, up to the next run of `MIN_RUN` unchanged ones.
        let l0 = i;
        let mut end = i;
        let mut same = 0;
        while i < n {
            let b = if i < m { base[i] } else { 0 };
            if new[i] == b {
                same += 1;
                if same == MIN_RUN {
                    break;
                }
            } else {
                same = 0;
                end = i + 1;
            }
            i += 1;
        }
        st.varint((l0 - z0) as u32);
        st.varint((end - l0) as u32);
        let x = |j: usize| new[j] ^ if j < m { base[j] } else { 0 };
        let mut j = l0;
        while j < end {
            let b = if j + 1 < end {
                class(x(j + 1))
            } else {
                (0, 0, 0)
            };
            st.pair(class(x(j)), b);
            j += 2;
        }
        let up = end.min(m);
        if l0 < up {
            base[l0..up].copy_from_slice(&new[l0..up]);
        }
        i = end;
        // Already longer than the words themselves: they go raw.
        if st.written() - start > 4 * n {
            raw = true;
            base[..m].copy_from_slice(&new[..m]);
            break;
        }
    }
    st.flush();
    if n < base.len() {
        base.truncate(n);
    } else {
        let have = base.len();
        base.extend_from_slice(&new[have..]);
    }
    // Longer than the words themselves: store them raw (not XORed).
    if raw || st.written() - start > 4 * n {
        let out = st.out;
        out.rewind(start);
        out.patch(mode_at, 1);
        if cfg!(target_endian = "little") {
            out.put_all(bytemuck::cast_slice(new));
        } else {
            new.iter().for_each(|w| out.put_all(&w.to_le_bytes()));
        }
    }
}

/// Reads frames in order and gives back each record's words.
#[derive(Default)]
pub(crate) struct FrameReader {
    bases: Bases,
    seen_key: bool,
}

/// One decoded frame.
pub(crate) struct Frame {
    pub(crate) marker: u32,
    /// The record's words, as format 12 stores them.
    pub(crate) words: Vec<u32>,
    /// The frame's size in bytes.
    pub(crate) size: usize,
}

fn take_varint(src: &mut &[u8]) -> Result<u32, &'static str> {
    let mut v: u64 = 0;
    for k in 0..5 {
        let (&b, rest) = src.split_first().ok_or("frame cut short")?;
        *src = rest;
        v |= u64::from(b & 0x7f) << (7 * k);
        if b & 0x80 == 0 {
            return u32::try_from(v).map_err(|_| "varint past u32");
        }
    }
    Err("varint longer than 5 bytes")
}

fn take<'b>(src: &mut &'b [u8], n: usize) -> Result<&'b [u8], &'static str> {
    if src.len() < n {
        return Err("frame cut short");
    }
    let (a, b) = src.split_at(n);
    *src = b;
    Ok(a)
}

fn decode_section(
    src: &mut &[u8],
    base: &mut Vec<u32>,
    out: &mut Vec<u32>,
) -> Result<(), &'static str> {
    let n = take_varint(src)? as usize;
    let mode = take(src, 1)?[0];
    let start = out.len();
    let bl = base.len();
    let at = |i: usize| if i < bl { base[i] } else { 0 };
    match mode {
        1 => {
            let bytes = take(src, n.checked_mul(4).ok_or("frame cut short")?)?;
            out.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c)),
            );
        }
        0 => {
            let mut pos = 0usize;
            while pos < n {
                let z = take_varint(src)? as usize;
                let k = take_varint(src)? as usize;
                if z + k == 0 || z + k > n - pos {
                    return Err("frame run past its section");
                }
                let zend = pos + z;
                if zend > pos.max(bl) + RUN_PAST_BASE {
                    return Err("frame zero run too long");
                }
                out.extend((pos..zend).map(at));
                pos = zend;
                let mut j = 0;
                while j < k {
                    let tag = take(src, 1)?[0];
                    let pair = if j + 1 < k { 2 } else { 1 };
                    if pair == 1 && tag >> 4 != 0 {
                        return Err("frame tag for a word that is not there");
                    }
                    for c in [tag & 15, tag >> 4].into_iter().take(pair) {
                        let x = match c {
                            0 => 0,
                            8 => u32::MAX,
                            1..=4 => {
                                let b = take(src, c as usize)?;
                                let mut w = [0u8; 4];
                                w[..b.len()].copy_from_slice(b);
                                u32::from_le_bytes(w)
                            }
                            5..=7 => {
                                let h = c as usize - 4;
                                let b = take(src, h)?;
                                let mut w = [0u8; 4];
                                w[..h].copy_from_slice(b);
                                u32::from_le_bytes(w) << (32 - 8 * h)
                            }
                            _ => return Err("unknown frame word class"),
                        };
                        out.push(at(pos) ^ x);
                        pos += 1;
                    }
                    j += pair;
                }
            }
        }
        _ => return Err("unknown frame section mode"),
    }
    base.clear();
    base.extend_from_slice(&out[start..]);
    Ok(())
}

impl FrameReader {
    /// Decode the frame at the start of `body`.
    pub(crate) fn next(&mut self, body: &[u8]) -> Result<Frame, &'static str> {
        const SHORT: &str = "frame cut short";
        let head = body.get(..FRAME_HEAD).ok_or(SHORT)?;
        let word = |k: usize| {
            u32::from_le_bytes([
                head[4 * k],
                head[4 * k + 1],
                head[4 * k + 2],
                head[4 * k + 3],
            ])
        };
        if word(0) != FRAME_MARKER {
            return Err("frame marker missing");
        }
        let (marker, flags, n) = (word(1), word(2), word(3) as usize);
        if !known_marker(marker) {
            return Err("unknown record marker in a frame");
        }
        if flags & !FLAG_KEY != 0 {
            return Err("unknown frame flags");
        }
        let key = flags & FLAG_KEY != 0;
        let size = n
            .checked_add(FRAME_HEAD + 3)
            .map(|s| s & !3)
            .filter(|&s| s <= body.len())
            .ok_or(SHORT)?;
        if body[FRAME_HEAD + n..size].iter().any(|&b| b != 0) {
            return Err("frame padding is not zero");
        }
        if key {
            self.bases.reset();
            self.seen_key = true;
        } else if !self.seen_key {
            return Err("the first frame is not a key frame");
        }
        let bases = self.bases.of(marker);
        let mut src = &body[FRAME_HEAD..FRAME_HEAD + n];
        let mut words = Vec::new();
        let mut s = 0;
        while !src.is_empty() {
            if s == MAX_SECTIONS {
                return Err("frame has more than 16 sections");
            }
            decode_section(&mut src, &mut bases[s], &mut words)?;
            s += 1;
        }
        if words.first() != Some(&marker) {
            return Err("frame words do not start with its marker");
        }
        Ok(Frame {
            marker,
            words,
            size,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(sections: &[&[u32]], key: bool, bases: &mut Bases) -> Vec<u8> {
        let (mut st, mut out) = (Vec::new(), Vec::new());
        if key {
            bases.reset();
        }
        let marker = sections[0][0];
        let mut w = FrameWriter::new(&mut out, marker, key, bases.of(marker), &mut st);
        for s in sections {
            w.sec(s);
        }
        let size = w.finish();
        assert_eq!(size, out.len());
        out
    }

    #[test]
    fn classes_round_trip() {
        for x in [
            0u32,
            1,
            0xff,
            0x100,
            0xffff,
            0x1_0000,
            0x00ff_ffff,
            0x0100_0000,
            0x4148_0000,
            0x3f80_0000,
            0x8000_0000,
            0x0012_3400,
            u32::MAX,
            0xffff_fffe,
        ] {
            let (c, v, nb) = class(x);
            let back = match c {
                0 => 0,
                8 => u32::MAX,
                1..=4 => v,
                _ => v << (32 - 8 * nb),
            };
            assert_eq!(back, x, "{x:#x}");
            assert!(nb <= 4);
        }
    }

    #[test]
    fn frames_round_trip_against_their_bases() {
        let mut wb = Bases::default();
        let mut rb = FrameReader::default();
        let mut prev: Vec<u32> = Vec::new();
        let mut rng = 7u64;
        for t in 0..40u32 {
            let mut body: Vec<u32> = (0..500u32)
                .map(|i| if i % 7 == 0 { i * 3 } else { 0 })
                .collect();
            for _ in 0..(t % 9) {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let k = (rng >> 40) as usize % body.len();
                body[k] = (rng >> 20) as u32;
            }
            if t % 5 == 3 {
                body.truncate(300 + t as usize);
            }
            let head = [0x5245_4344u32, t, 5];
            let key = t % 16 == 0;
            let bytes = frame(&[&head, &body, &[], &[u32::MAX; 3]], key, &mut wb);
            let f = rb.next(&bytes).unwrap();
            assert_eq!(f.size, bytes.len());
            let mut want = head.to_vec();
            want.extend(&body);
            want.extend([u32::MAX; 3]);
            assert_eq!(f.words, want, "tick {t}");
            prev = want;
        }
        assert!(!prev.is_empty());
    }

    /// Bytes land where a byte-at-a-time `(start + k) % cap` loop puts
    /// them, across the end of the ring, and `patch` and `rewind` agree.
    #[test]
    fn ring_sink_wraps_like_the_byte_loop() {
        let cap = 7;
        let bytes: Vec<u8> = (1..=6).collect();
        for start in 0..cap {
            for split in 0..=bytes.len() {
                let mut want = vec![0u8; cap];
                for (k, &b) in bytes.iter().enumerate() {
                    want[(start + k) % cap] = b;
                }
                want[(start + 1) % cap] = 99;
                let mut got = vec![0u8; cap];
                let mut s = RingSink::new(&mut got, start);
                s.put_all(&bytes[..split]);
                bytes[split..].iter().for_each(|&b| s.put(b));
                s.rewind(bytes.len() - 1);
                s.put(bytes[bytes.len() - 1]);
                s.patch(1, 99);
                assert_eq!(s.written(), bytes.len());
                assert_eq!(got, want, "start {start}, split {split}");
            }
        }
    }
}
