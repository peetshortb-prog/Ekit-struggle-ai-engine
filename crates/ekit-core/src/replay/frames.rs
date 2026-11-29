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
/// `RECK`: the marker of the checksum frame a written file ends with
/// (`spec/replay-v13.md` section 2): no flags, a 32-byte payload.
pub(crate) const MARKER_CHECK: u32 = 0x5245_434b;
/// Bytes of the checksum frame: its head and the SHA-256.
pub(crate) const CHECK_FRAME: usize = FRAME_HEAD + 32;
/// Byte offset of the header's `words` field, which the checksum reads as
/// 0 (a streaming writer fills it in last).
pub(crate) const WORDS_AT: usize = 32;

/// The checksum frame of a file whose bytes before it, with the header's
/// `words` read as 0, went into `h`.
pub(crate) fn check_frame(h: crate::sha256::Sha256) -> [u8; CHECK_FRAME] {
    let mut f = [0u8; CHECK_FRAME];
    for (k, w) in [FRAME_MARKER, MARKER_CHECK, 0, 32].into_iter().enumerate() {
        f[4 * k..4 * k + 4].copy_from_slice(&w.to_le_bytes());
    }
    f[FRAME_HEAD..].copy_from_slice(&h.finish());
    f
}

/// SHA-256 of `bytes` (a file's first bytes, its header first) with the
/// header's `words` read as 0.
pub(crate) fn file_hash(bytes: &[u8]) -> crate::sha256::Sha256 {
    let mut h = crate::sha256::Sha256::new();
    h.update(&bytes[..WORDS_AT]);
    h.update(&[0; 4]);
    h.update(&bytes[WORDS_AT + 4..]);
    h
}

/// Whether `body` (the rest of a format-13 body) starts with a checksum
/// frame's head.
pub(crate) fn is_check_frame(body: &[u8]) -> bool {
    let w = |k: usize| {
        body.get(4 * k..4 * k + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    w(0) == Some(FRAME_MARKER) && w(1) == Some(MARKER_CHECK)
}
/// Most sections a frame may hold in format 15+.
pub(crate) const MAX_SECTIONS: usize = 18;
/// Most sections a format-13 or format-14 frame may hold.
pub(crate) const MAX_SECTIONS_V14: usize = 16;
/// A zero run may reach at most this many words past its base section.
const RUN_PAST_BASE: usize = 64;
/// Most words a payload byte can yield past its base (`spec/replay-v13.md`
/// section 3, "Bounds"): a token is at least 2 bytes and adds at most 64
/// zero words past the base and its coded words, which take a tag byte a
/// pair; a raw word takes 4 bytes.
pub(crate) const WORDS_PER_BYTE: usize = RUN_PAST_BASE / 2;
/// Most record words a format-13 file may decode to, all frames together:
/// the largest ring a log may have ([`super::MAX_REPLAY_BYTES`]), which is
/// all a log can write; the upgrader refuses to write more.
pub(crate) const MAX_FILE_WORDS: usize = super::MAX_REPLAY_BYTES / 4;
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
pub(crate) fn class_of(marker: u32) -> usize {
    match marker {
        MARKER_PERCEPTION => 1,
        MARKER_LIFE_OP => 2,
        _ => 0,
    }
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

    /// Room for section `s` of class `c` to hold `lens[c][s]` words, from
    /// the allocator's answer (a refusal is an error, not an abort): coding
    /// frames whose sections are no longer then allocates nothing.
    /// Words the bases have room for, all together (a debug build checks
    /// that coding reserved frames does not grow them).
    pub(crate) fn capacity(&self) -> usize {
        self.sets.iter().flatten().map(Vec::capacity).sum()
    }

    pub(crate) fn try_reserve(
        &mut self,
        lens: &[[usize; MAX_SECTIONS]; 3],
    ) -> Result<(), std::collections::TryReserveError> {
        for (set, lens) in self.sets.iter_mut().zip(lens) {
            for (b, &n) in set.iter_mut().zip(lens) {
                b.try_reserve_exact(n.saturating_sub(b.len()))?;
            }
        }
        Ok(())
    }
}

/// Most bytes [`FrameWriter`] writes, padding included, for a record of
/// `words` words in at most [`MAX_SECTIONS`] sections: per section its
/// length (5 bytes) and mode, and its code before it gives up on it for raw
/// words (at most `4 len` bytes, then one token of at most 10 bytes and
/// 4.5 a word: under `9 len + 26`), and the head.
pub(crate) fn max_frame_bytes(words: usize) -> usize {
    words
        .saturating_mul(9)
        .saturating_add(MAX_SECTIONS * 32 + FRAME_HEAD + 3)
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

/// Writes one frame: its head, then its sections in order, then the
/// payload length and the padding ([`FrameWriter::finish`]).
pub(crate) struct FrameWriter<'a, S: Sink> {
    out: S,
    bases: &'a mut [Vec<u32>],
    sections: usize,
}

impl<'a, S: Sink> FrameWriter<'a, S> {
    /// Start a frame of `marker` into `out` (empty), coded against
    /// `bases` (the caller has reset them for a key frame).
    pub(crate) fn new(mut out: S, marker: u32, key: bool, bases: &'a mut [Vec<u32>]) -> Self {
        let flags = if key { FLAG_KEY } else { 0 };
        for w in [FRAME_MARKER, marker, flags, 0] {
            out.put_all(&w.to_le_bytes());
        }
        Self {
            out,
            bases,
            sections: 0,
        }
    }

    /// The next section: these words.
    pub(crate) fn sec(&mut self, words: &[u32]) {
        let s = self.sections;
        assert!(s < MAX_SECTIONS, "a frame has at most 18 sections");
        encode_section(&mut self.out, words, &mut self.bases[s]);
        self.sections += 1;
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
    // Sixteen words at a time over exact chunks (no bounds checks, no
    // call): the compiler makes it vector compares.
    if i >= m {
        return i;
    }
    let blocks = (m - i) / 16;
    let skip = a[i..i + 16 * blocks]
        .as_chunks::<16>()
        .0
        .iter()
        .zip(b[i..i + 16 * blocks].as_chunks::<16>().0)
        .take_while(|(x, y)| x.iter().zip(*y).fold(0, |acc, (p, q)| acc | (p ^ q)) == 0)
        .count();
    i += 16 * skip;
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

/// Words of a section sampled for the hot early-out.
const SAMPLE: usize = 64;

/// Whether more than three quarters of the first [`SAMPLE`] words of `new`
/// differ from `base` (a section with a base of at least that many words):
/// such a section is stored raw at once instead of coded and given up.
fn hot(new: &[u32], base: &[u32]) -> bool {
    let k = new.len().min(SAMPLE);
    if base.len() < k {
        return false;
    }
    let changed = (0..k).filter(|&i| new[i] != base[i]).count();
    k >= 16 && 4 * changed > 3 * k
}

/// Code `new` against `base` into `out`, and make `base` equal `new`. A
/// section whose first words mostly changed is stored raw at once.
fn encode_section<S: Sink>(out: &mut S, new: &[u32], base: &mut Vec<u32>) {
    let n = new.len();
    if hot(new, base) {
        put_raw(out, new);
        base.clear();
        base.extend_from_slice(new);
        return;
    }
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
        out.rewind(mode_at);
        put_raw_words(out, new);
    }
}

/// A raw section: its length, mode 1, the words themselves.
fn put_raw<S: Sink>(out: &mut S, new: &[u32]) {
    let mut v = new.len() as u32;
    while v >= 0x80 {
        out.put(v as u8 | 0x80);
        v >>= 7;
    }
    out.put(v as u8);
    put_raw_words(out, new);
}

/// Mode 1 and the words, little-endian (one copy on a little-endian CPU).
fn put_raw_words<S: Sink>(out: &mut S, new: &[u32]) {
    out.put(1);
    if cfg!(target_endian = "little") {
        out.put_all(bytemuck::cast_slice(new));
    } else {
        new.iter().for_each(|w| out.put_all(&w.to_le_bytes()));
    }
}

/// The words of the record that a frame's first words start, once they
/// hold its head (`None` before): the frame may hold no more.
pub(crate) type RecordLen = fn(&[u32]) -> Option<u64>;

/// Reads frames in order and gives back each record's words.
pub(crate) struct FrameReader {
    bases: Bases,
    seen_key: bool,
    /// Record words the file may still decode to.
    budget: usize,
    record_len: RecordLen,
    max_sections: usize,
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

/// What the frame being decoded may still grow to (`spec/replay-v13.md`
/// section 3, "Bounds"), checked before words are decoded.
struct Room {
    marker: u32,
    /// Most words the frame may hold: the file's budget, then its record's
    /// length once the head is decoded.
    max: usize,
    /// Most words the frame's bytes can hold: its bases' words and
    /// [`WORDS_PER_BYTE`] a payload byte.
    fits: usize,
    /// Until the record's length is known.
    record_len: Option<RecordLen>,
}

impl Room {
    /// The refusal for a section that would end past `max`.
    fn too_long(&self) -> &'static str {
        if self.record_len.is_some() {
            "replay file decodes to more than 1 GiB of records"
        } else {
            "frame section runs past the end of its record"
        }
    }

    /// After words were added to `out` (a section ends at `sec_end`): the
    /// first word must be the frame's marker; once the record's head is
    /// out, its length caps the frame, which is reserved once.
    fn learn(&mut self, out: &mut Vec<u32>, sec_end: usize) -> Result<(), &'static str> {
        let Some(len_of) = self.record_len else {
            return Ok(());
        };
        if out.first().is_some_and(|&w| w != self.marker) {
            return Err("frame words do not start with its marker");
        }
        let Some(len) = len_of(out) else {
            return Ok(());
        };
        if len > self.fits as u64 {
            return Err("frame's record has more words than its bytes can hold");
        }
        // `len <= fits`, a `usize`.
        let len = len as usize;
        if len > self.max {
            return Err(self.too_long());
        }
        self.record_len = None;
        self.max = len;
        if sec_end > len {
            return Err(self.too_long());
        }
        out.reserve_exact(len - out.len());
        Ok(())
    }
}

fn decode_section(
    src: &mut &[u8],
    base: &mut Vec<u32>,
    out: &mut Vec<u32>,
    room: &mut Room,
) -> Result<(), &'static str> {
    let n = take_varint(src)? as usize;
    let mode = take(src, 1)?[0];
    let start = out.len();
    let bl = base.len();
    // Before a word is decoded: no more than the rest of the payload can
    // hold, no more than the frame may (checked: a hostile `len` is any
    // `u32`, and a 32-bit `usize` overflows).
    if n > bl.saturating_add(src.len().saturating_mul(WORDS_PER_BYTE)) {
        return Err("frame section has more words than its bytes can hold");
    }
    let end = start.checked_add(n).filter(|&e| e <= room.max);
    let end = end.ok_or_else(|| room.too_long())?;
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
            room.learn(out, end)?;
        }
        0 => {
            let mut pos = 0usize;
            while pos < n {
                let z = take_varint(src)? as usize;
                let k = take_varint(src)? as usize;
                // Checked: two u32 counts overflow a 32-bit usize.
                if z.checked_add(k).is_none_or(|r| r == 0 || r > n - pos) {
                    return Err("frame run past its section");
                }
                let zend = pos + z;
                if zend.saturating_sub(pos.max(bl)) > RUN_PAST_BASE {
                    return Err("frame zero run too long");
                }
                out.extend((pos..zend).map(at));
                pos = zend;
                room.learn(out, end)?;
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
                room.learn(out, end)?;
            }
        }
        _ => return Err("unknown frame section mode"),
    }
    base.clear();
    base.extend_from_slice(&out[start..]);
    Ok(())
}

impl FrameReader {
    /// A reader of a file's frames; `record_len` gives a record's words from
    /// its head (format 12's count).
    #[cfg(test)]
    pub(crate) fn new(record_len: RecordLen) -> Self {
        Self::with_max_sections(record_len, MAX_SECTIONS)
    }

    /// A reader enforcing at most `max_sections` sections per frame
    /// (format 13/14 caps at 16; format 15 allows up to 18).
    pub(crate) fn with_max_sections(record_len: RecordLen, max_sections: usize) -> Self {
        Self {
            bases: Bases::default(),
            seen_key: false,
            budget: MAX_FILE_WORDS,
            record_len,
            max_sections: max_sections.min(MAX_SECTIONS),
        }
    }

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
        let base_words = bases.iter().map(Vec::len).sum::<usize>();
        let mut room = Room {
            marker,
            max: self.budget,
            fits: base_words.saturating_add(n.saturating_mul(WORDS_PER_BYTE)),
            record_len: Some(self.record_len),
        };
        let mut src = &body[FRAME_HEAD..FRAME_HEAD + n];
        let mut words = Vec::new();
        let mut s = 0;
        while !src.is_empty() {
            if s >= self.max_sections {
                return Err(if self.max_sections <= MAX_SECTIONS_V14 {
                    "frame has more than 16 sections"
                } else {
                    "frame has more than 18 sections"
                });
            }
            decode_section(&mut src, &mut bases[s], &mut words, &mut room)?;
            s += 1;
        }
        if words.first() != Some(&marker) {
            return Err("frame words do not start with its marker");
        }
        self.budget -= words.len();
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
        let mut out = Vec::new();
        if key {
            bases.reset();
        }
        let marker = sections[0][0];
        let mut w = FrameWriter::new(&mut out, marker, key, bases.of(marker));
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
        let mut rb = FrameReader::new(|_| None);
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

    /// Run counts near `u32::MAX` are refused, never added into an overflow
    /// (two of them overflow a 32-bit `usize`).
    #[test]
    fn huge_run_counts_are_refused() {
        let mut fr = FrameReader::new(|_| None);
        // One section of 4 words: z = k = u32::MAX (varints of 5 bytes).
        let mut payload = vec![4u8, 0];
        for _ in 0..2 {
            payload.extend([0xff, 0xff, 0xff, 0xff, 0x0f]);
        }
        let mut frame = Vec::new();
        for w in [FRAME_MARKER, 0x5245_4344, FLAG_KEY, payload.len() as u32] {
            frame.extend(w.to_le_bytes());
        }
        frame.extend(&payload);
        while !frame.len().is_multiple_of(4) {
            frame.push(0);
        }
        assert_eq!(fr.next(&frame).err(), Some("frame run past its section"));
    }

    /// The writer's furthest expansion (zeros past an empty base, the
    /// tokens `z = 64, k = 0`) is exactly [`WORDS_PER_BYTE`] a byte, which the
    /// reader accepts; one word more than the bytes can hold is refused
    /// before it is decoded.
    #[test]
    fn the_writer_stays_within_the_bound_the_reader_checks() {
        let mut wb = Bases::default();
        let mut words = vec![0x5245_4344u32];
        words.extend(std::iter::repeat_n(0, 64 * 1000));
        let bytes = frame(&[&words[..1], &words[1..]], true, &mut wb);
        let payload = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        // Raw section 1 + 1 + 4 bytes; the zeros: 3 bytes of len, a mode
        // byte and 1000 tokens of 2 bytes.
        assert_eq!(payload, 6 + 4 + 2000);
        let f = FrameReader::new(|_| None).next(&bytes).unwrap();
        assert_eq!(f.words, words);
        // The zero section claims one word past what its 2000 bytes hold.
        let mut p = vec![1u8, 1];
        p.extend(0x5245_4344u32.to_le_bytes());
        let mut v = (64 * 1000 + 1) as u32;
        while v >= 0x80 {
            p.push(v as u8 | 0x80);
            v >>= 7;
        }
        p.push(v as u8);
        p.push(0);
        let len_at = p.len();
        p.extend(std::iter::repeat_n([64u8, 0], 1000).flatten());
        let fr = |p: &[u8], budget: usize, len: RecordLen| {
            let mut f = Vec::new();
            for w in [FRAME_MARKER, 0x5245_4344, FLAG_KEY, p.len() as u32] {
                f.extend(w.to_le_bytes());
            }
            f.extend(p);
            while !f.len().is_multiple_of(4) {
                f.push(0);
            }
            let mut r = FrameReader::new(len);
            r.budget = budget;
            r.next(&f).map(|f| f.words.len())
        };
        // 2000 token bytes hold 64,000 words past the base: 64,001 claimed.
        assert_eq!(p.len() - len_at, 2000);
        assert_eq!(
            fr(&p, MAX_FILE_WORDS, |_| None),
            Err("frame section has more words than its bytes can hold")
        );
        // The file's budget, and the record's own length once its head is
        // out, cap the frame before it is decoded.
        let ok = {
            let mut q = p[..len_at - 4].to_vec();
            q.extend([0x80, 0xf4, 0x03, 0]); // len 64,000
            q.extend(&p[len_at..]);
            q
        };
        assert_eq!(fr(&ok, MAX_FILE_WORDS, |_| None), Ok(64_001));
        assert_eq!(
            fr(&ok, 64_000, |_| None),
            Err("replay file decodes to more than 1 GiB of records")
        );
        assert_eq!(
            fr(&ok, MAX_FILE_WORDS, |w| (!w.is_empty()).then_some(100)),
            Err("frame section runs past the end of its record")
        );
        assert_eq!(
            fr(&ok, MAX_FILE_WORDS, |w| (!w.is_empty()).then_some(1 << 30)),
            Err("frame's record has more words than its bytes can hold")
        );
    }
}
