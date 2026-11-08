//! Where two `.ekitsync` files of one session first part ways.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::file::{Record, SyncFile, Tick};
use crate::{
    element_size, format_element, kind_name, DECISION_FIELDS, KIND_BYTES, KIND_DECISION, NO_ENTITY,
    ROLE_AI, ROLE_AUTO, ROLE_HOST, ROLE_INPUT,
};

/// The verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Found {
    /// Every tick both files hold agrees.
    Same,
    /// A tick both files hold differs.
    Diverged,
    /// The files hold no tick in common.
    NoOverlap,
}

/// What differs first on the divergent channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum What {
    /// Nothing (the files agree).
    None,
    /// The channel recorded on one side only this tick.
    ChannelMissing,
    /// The same records up to `record_index`, then one side has more.
    RecordCount,
    /// Record `record_index` is about another entity on each side.
    Entity,
    /// Record `record_index` has another kind on each side.
    Kind,
    /// Record `record_index` has another length on each side.
    Length,
    /// Record `record_index` has other data: `byte_offset` is the first byte.
    Bytes,
    /// The channel hashes differ, and the records are not in both files
    /// (hash-only mode, or dropped): the channel is all that is known.
    HashOnly,
}

impl What {
    /// Short name, as reports print it.
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ChannelMissing => "channel recorded on one side only",
            Self::RecordCount => "record count",
            Self::Entity => "entity",
            Self::Kind => "kind",
            Self::Length => "length",
            Self::Bytes => "value",
            Self::HashOnly => "hash (no records to compare)",
        }
    }
}

/// Where the first difference is, in plain terms: the verdict a report
/// starts with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Culprit {
    /// Nothing differs (or the files share no tick).
    None,
    /// A game state channel ([`crate::ROLE_HOST`]) differs first: not the AI.
    Host,
    /// An input channel ([`crate::ROLE_INPUT`]) differs first: the machines
    /// were fed different inputs; not the AI's decisions.
    Input,
    /// An AI decision channel ([`crate::ROLE_AI`]) differs first, while
    /// everything recorded before it agrees.
    Ai,
    /// The channel is not described and the files hold no records to tell.
    Unknown,
}

/// When one channel first diverged, across the whole session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelDivergence {
    /// The channel id.
    pub channel: u32,
    /// The first common tick where this channel differs.
    pub first_tick: u64,
    /// Common ticks where it differs.
    pub ticks_diverged: u64,
}

/// What [`first_divergence`] found. Sides are `(A, B)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Divergence {
    /// The verdict.
    pub found: Found,
    /// Ticks in both files, only in A, only in B.
    pub common_ticks: u64,
    /// Ticks only in A (a longer or differently placed ring).
    pub only_a: u64,
    /// Ticks only in B.
    pub only_b: u64,
    /// Common ticks before the divergent one (all of them when the files
    /// agree).
    pub ticks_agreeing: u64,
    /// The first common tick, if any.
    pub first_common_tick: Option<u64>,
    /// The divergent tick (0 when none).
    pub tick: u64,
    /// The divergent channel (0 when none).
    pub channel: u32,
    /// What differs first on it.
    pub what: What,
    /// Records on the channel this tick.
    pub count: (u32, u32),
    /// The first differing record's index among the channel's records this
    /// tick.
    pub record_index: Option<u32>,
    /// That record's entity on each side (`None`: no such record).
    pub entity: (Option<u64>, Option<u64>),
    /// That record's kind on each side.
    pub kind: (Option<u16>, Option<u16>),
    /// That record's data length on each side.
    pub len: (Option<u32>, Option<u32>),
    /// The first differing byte within the record's data.
    pub byte_offset: Option<u32>,
    /// The element that byte is in (typed kinds), counted from 0.
    pub element_index: Option<u32>,
    /// That element decoded, each side (typed kinds), or the bytes in hex.
    pub values: Option<(String, String)>,
    /// That element's bits (u32/u64 elements, a decision's field, a byte),
    /// zero-extended, each side.
    pub bits: Option<(u64, u64)>,
    /// Where the first difference is: game state, inputs, or the AI.
    pub culprit: Culprit,
    /// The channel was not described: its role was inferred from its
    /// records ([`SyncFile::effective_role`]).
    pub role_inferred: bool,
    /// The differing element's field name: from the channel's description,
    /// or a decision row's field (`action`).
    pub field: Option<String>,
    /// Every channel that differs in the divergent tick, by ascending id.
    pub channels_at_tick: Vec<u32>,
    /// Every channel that ever differs, by first divergent tick.
    pub by_channel: Vec<ChannelDivergence>,
    /// Hints (another order of the same entities, a side without records).
    pub notes: Vec<String>,
}

fn differing_channels(a: &Tick, b: &Tick) -> Vec<u32> {
    let mut ids: Vec<u32> = a
        .channels
        .iter()
        .chain(&b.channels)
        .map(|c| c.channel)
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids.retain(|&id| a.channel(id) != b.channel(id));
    ids
}

/// The first difference between two channels' records of one tick:
/// `(index, what, byte offset)`.
fn first_record_diff(ra: &[&Record], rb: &[&Record]) -> (usize, What, Option<usize>) {
    for (i, (x, y)) in ra.iter().zip(rb).enumerate() {
        if x.entity != y.entity {
            return (i, What::Entity, None);
        }
        if x.kind != y.kind {
            return (i, What::Kind, None);
        }
        let off = x.data.iter().zip(&y.data).position(|(p, q)| p != q);
        if x.data.len() != y.data.len() {
            return (i, What::Length, off);
        }
        if let Some(off) = off {
            return (i, What::Bytes, Some(off));
        }
    }
    (ra.len().min(rb.len()), What::RecordCount, None)
}

fn of(t: &Tick, id: u32) -> Vec<(usize, &Record)> {
    t.records
        .iter()
        .enumerate()
        .filter(|(_, r)| r.channel == id)
        .collect()
}

fn element_bits(kind: u16, data: &[u8], off: usize) -> u64 {
    let (start, n) = match kind {
        KIND_BYTES => (off, 1),
        KIND_DECISION => (off / 20 * 20 + off % 20 / 4 * 4, 4),
        k => {
            let s = element_size(k);
            (off / s * s, s)
        }
    };
    let mut w = [0u8; 8];
    if let Some(src) = data.get(start..start + n) {
        w[..n].copy_from_slice(src);
    }
    u64::from_le_bytes(w)
}

/// Compare two files of the same session: ticks are matched by number, and
/// the first common tick whose hash differs is taken apart down to the
/// channel, the record, the entity and the byte. Allocates (it is a tool,
/// not a per-tick call).
pub fn first_divergence(a: &SyncFile, b: &SyncFile) -> Divergence {
    let mut d = Divergence {
        found: Found::Same,
        common_ticks: 0,
        only_a: 0,
        only_b: 0,
        ticks_agreeing: 0,
        first_common_tick: None,
        tick: 0,
        channel: 0,
        what: What::None,
        count: (0, 0),
        record_index: None,
        entity: (None, None),
        kind: (None, None),
        len: (None, None),
        byte_offset: None,
        element_index: None,
        values: None,
        bits: None,
        culprit: Culprit::None,
        role_inferred: false,
        field: None,
        channels_at_tick: Vec::new(),
        by_channel: Vec::new(),
        notes: Vec::new(),
    };
    let mut by: BTreeMap<u32, ChannelDivergence> = BTreeMap::new();
    let (mut i, mut j) = (0, 0);
    let mut first: Option<(&Tick, &Tick)> = None;
    while i < a.ticks.len() && j < b.ticks.len() {
        let (ta, tb) = (&a.ticks[i], &b.ticks[j]);
        if ta.tick < tb.tick {
            d.only_a += 1;
            i += 1;
            continue;
        }
        if tb.tick < ta.tick {
            d.only_b += 1;
            j += 1;
            continue;
        }
        i += 1;
        j += 1;
        d.common_ticks += 1;
        d.first_common_tick.get_or_insert(ta.tick);
        if ta.hash == tb.hash && ta.channels == tb.channels {
            if first.is_none() {
                d.ticks_agreeing += 1;
            }
            continue;
        }
        for id in differing_channels(ta, tb) {
            by.entry(id)
                .and_modify(|c| c.ticks_diverged += 1)
                .or_insert(ChannelDivergence {
                    channel: id,
                    first_tick: ta.tick,
                    ticks_diverged: 1,
                });
        }
        first.get_or_insert((ta, tb));
    }
    d.only_a += (a.ticks.len() - i) as u64;
    d.only_b += (b.ticks.len() - j) as u64;
    d.by_channel = by.into_values().collect();
    d.by_channel.sort_by_key(|c| (c.first_tick, c.channel));
    if d.common_ticks == 0 {
        d.found = Found::NoOverlap;
        return d;
    }
    let Some((ta, tb)) = first else {
        return d;
    };
    d.found = Found::Diverged;
    d.tick = ta.tick;
    d.channels_at_tick = differing_channels(ta, tb);
    let records = ta.has_records() && tb.has_records();
    if !records {
        for (t, side) in [(ta, "A"), (tb, "B")] {
            if !t.has_records() {
                d.notes.push(format!(
                    "file {side} holds no records for tick {} (hash-only mode or they did not fit): only the channel is known",
                    t.tick
                ));
            }
        }
    }
    // The channel whose first differing record came earliest in A's record
    // order: the game records in simulation order, so that is the first
    // thing that went wrong. Without records, the lowest channel id.
    let mut pick: Option<(usize, u32)> = None;
    if records {
        for &id in &d.channels_at_tick {
            let (ra, rb) = (of(ta, id), of(tb, id));
            if ra.is_empty() || rb.is_empty() {
                let pos = ra.first().or(rb.first()).map_or(usize::MAX, |r| r.0);
                if pick.is_none_or(|p| pos < p.0) {
                    pick = Some((pos, id));
                }
                continue;
            }
            let ra2: Vec<&Record> = ra.iter().map(|r| r.1).collect();
            let rb2: Vec<&Record> = rb.iter().map(|r| r.1).collect();
            let (k, _, _) = first_record_diff(&ra2, &rb2);
            let pos = ra.get(k).map_or(ta.records.len() + k, |r| r.0);
            if pick.is_none_or(|p| pos < p.0) {
                pick = Some((pos, id));
            }
        }
    }
    let id = pick.map_or(d.channels_at_tick[0], |p| p.1);
    d.channel = id;
    let (role, inferred) = role_of(a, b, id);
    d.role_inferred = inferred;
    d.culprit = match role {
        ROLE_HOST => Culprit::Host,
        ROLE_INPUT => Culprit::Input,
        ROLE_AI => Culprit::Ai,
        _ => Culprit::Unknown,
    };
    if !records && d.channels_at_tick.len() > 1 {
        d.notes.push(format!(
            "the files hold no records, so which came first within tick {} is unknown: \
             the lowest channel id is reported",
            d.tick
        ));
    }
    let (sa, sb) = (ta.channel(id), tb.channel(id));
    d.count = (sa.map_or(0, |c| c.count), sb.map_or(0, |c| c.count));
    if sa.is_none() || sb.is_none() {
        d.what = What::ChannelMissing;
        return d;
    }
    if !records {
        d.what = What::HashOnly;
        return d;
    }
    let ra: Vec<&Record> = of(ta, id).into_iter().map(|r| r.1).collect();
    let rb: Vec<&Record> = of(tb, id).into_iter().map(|r| r.1).collect();
    let (k, what, off) = first_record_diff(&ra, &rb);
    d.what = what;
    d.record_index = Some(k as u32);
    let (x, y) = (ra.get(k), rb.get(k));
    d.entity = (x.map(|r| r.entity), y.map(|r| r.entity));
    d.kind = (x.map(|r| r.kind), y.map(|r| r.kind));
    d.len = (
        x.map(|r| r.data.len() as u32),
        y.map(|r| r.data.len() as u32),
    );
    if let (Some(x), Some(y), Some(off)) = (x, y, off) {
        d.byte_offset = Some(off as u32);
        if x.kind == y.kind {
            let e = off / element_size(x.kind);
            if x.kind != KIND_BYTES {
                d.element_index = Some(e as u32);
            }
            if let (Some(va), Some(vb)) = (
                format_element(x.kind, &x.data, e),
                format_element(y.kind, &y.data, e),
            ) {
                d.values = Some((va, vb));
            }
            d.bits = Some((
                element_bits(x.kind, &x.data, off),
                element_bits(y.kind, &y.data, off),
            ));
            d.field = if x.kind == KIND_DECISION {
                Some(String::from(DECISION_FIELDS[off % 20 / 4]))
            } else {
                a.info(id)
                    .or(b.info(id))
                    .and_then(|i| i.fields.get(e))
                    .cloned()
            };
        }
    }
    if what == What::Entity {
        let mut ea: Vec<u64> = ra.iter().map(|r| r.entity).collect();
        let mut eb: Vec<u64> = rb.iter().map(|r| r.entity).collect();
        ea.sort_unstable();
        eb.sort_unstable();
        if ea == eb {
            d.notes.push(String::from(
                "both sides recorded the same entities on this channel, in another order: \
                 the game iterates a container whose order is not the same on every machine \
                 (a hash map or set, pointers as keys), or records in that order",
            ));
        }
    }
    d
}

/// A channel's role in a comparison of `a` and `b`: described in either
/// file, else inferred from the records of both.
fn role_of(a: &SyncFile, b: &SyncFile, id: u32) -> (u32, bool) {
    let (ra, ia) = a.effective_role(id);
    if !ia {
        return (ra, false);
    }
    let (rb, ib) = b.effective_role(id);
    if !ib {
        return (rb, false);
    }
    let r = if ra == ROLE_AI || rb == ROLE_AI {
        ROLE_AI
    } else if ra == ROLE_HOST || rb == ROLE_HOST {
        ROLE_HOST
    } else {
        ROLE_AUTO
    };
    (r, true)
}

/// Whether `a` or `b` recorded, on a channel other than `skip`, game state
/// (`.0`) or inputs (`.1`), described or inferred.
fn upstream_roles(a: &SyncFile, b: &SyncFile, skip: u32) -> (bool, bool) {
    let mut ids: Vec<u32> = a
        .channels
        .iter()
        .chain(&b.channels)
        .map(|c| c.0)
        .chain(a.described.iter().chain(&b.described).map(|c| c.channel))
        .chain(
            a.ticks
                .iter()
                .chain(&b.ticks)
                .flat_map(|t| t.channels.iter().map(|c| c.channel)),
        )
        .filter(|&id| id != skip)
        .collect();
    ids.sort_unstable();
    ids.dedup();
    let (mut host, mut input) = (false, false);
    for id in ids {
        match role_of(a, b, id).0 {
            ROLE_HOST => host = true,
            ROLE_INPUT => input = true,
            _ => {}
        }
    }
    (host, input)
}

fn role_text(role: u32) -> &'static str {
    match role {
        ROLE_HOST => "game state",
        ROLE_INPUT => "inputs",
        ROLE_AI => "AI",
        _ => "role unknown",
    }
}

fn entity_text(e: Option<u64>) -> String {
    match e {
        None => String::from("(none)"),
        Some(NO_ENTITY) => String::from("(no entity)"),
        Some(v) => format!("{v}"),
    }
}

impl Divergence {
    /// The verdict in one sentence (and a caveat line when the channel's
    /// role was inferred): `VERDICT: not the AI: game state channel
    /// 'physics' differs first, field 'vy' (A 1.5 (0x3fc00000), B 1.25
    /// (0x3fa00000))`; `not the AI (role inferred): ...` for an undescribed
    /// channel. An AI verdict claims the game state and inputs agree only
    /// when such channels were recorded; otherwise it says the cause may be
    /// upstream. Empty when the files agree.
    pub fn verdict(&self, a: &SyncFile, b: &SyncFile) -> String {
        if self.found != Found::Diverged {
            return String::new();
        }
        let name = match a
            .channel_name(self.channel)
            .or(b.channel_name(self.channel))
        {
            Some(n) => format!("'{n}'"),
            None => format!("{}", self.channel),
        };
        let mut at = String::new();
        if self.culprit == Culprit::Ai {
            if let Some(e) = self.entity.0.filter(|_| self.entity.0 == self.entity.1) {
                let _ = write!(at, ", entity {}", entity_text(Some(e)));
            }
        }
        if let Some(f) = &self.field {
            let _ = write!(at, ", field '{f}'");
        }
        if let Some((va, vb)) = &self.values {
            let _ = write!(at, " (A {va}, B {vb})");
        }
        let inferred = if self.role_inferred {
            " (role inferred)"
        } else {
            ""
        };
        let mut s = match self.culprit {
            Culprit::Host => format!(
                "VERDICT: not the AI{inferred}: game state channel {name} differs first{at}"
            ),
            Culprit::Input => format!(
                "VERDICT: not the AI: inputs differ first, channel {name}{at}: the machines \
                 were fed different inputs, and everything that reads them follows"
            ),
            Culprit::Ai => match upstream_roles(a, b, self.channel) {
                (false, false) => format!(
                    "VERDICT: the AI channel {name} differs first{at}, but no game-state or \
                     input channels were recorded, so the cause may be upstream (in what the \
                     AI read); record the game state and inputs on their own channels"
                ),
                (host, input) => {
                    let mut v = format!(
                        "VERDICT: the AI{inferred}: decision channel {name} differs first{at}"
                    );
                    if self.record_index.is_some() {
                        let what = match (host, input) {
                            (true, true) => "game state and inputs",
                            (true, false) => "game state",
                            _ => "inputs",
                        };
                        let _ = write!(
                            v,
                            "\n  everything recorded before it agrees ({what}): look at this \
                             NPC's decision"
                        );
                    }
                    v
                }
            },
            _ => format!(
                "VERDICT: unknown: channel {name} differs first, but it is not described and \
                 the files hold no records to tell game state from AI decisions (describe \
                 channels with a role)"
            ),
        };
        if self.role_inferred && self.culprit != Culprit::Unknown {
            let why = if self.culprit == Culprit::Ai {
                "it holds Ekit decision records, so it is taken for the AI's"
            } else {
                "it holds no AI decisions, so it is taken for game state"
            };
            let _ = write!(
                s,
                "\n  (channel {name} is not described: {why}; describe it with a role to be sure)"
            );
        }
        s
    }

    /// A plain-text report, naming channels from file `a` (else `b`).
    pub fn to_text(&self, a: &SyncFile, b: &SyncFile, name_a: &str, name_b: &str) -> String {
        let label = |id: u32| match a.channel_name(id).or(b.channel_name(id)) {
            Some(n) => format!("'{n}' (channel {id})"),
            None => format!("channel {id}"),
        };
        let with_role = |id: u32| {
            let r = role_text(role_of(a, b, id).0);
            match a.channel_name(id).or(b.channel_name(id)) {
                Some(n) => format!("'{n}' (channel {id}, {r})"),
                None => format!("channel {id} ({r})"),
            }
        };
        let mut s = String::new();
        let _ = writeln!(
            s,
            "A: {name_a}: {} ticks\nB: {name_b}: {} ticks",
            a.ticks.len(),
            b.ticks.len()
        );
        let _ = writeln!(
            s,
            "{} ticks in common, {} only in A, {} only in B",
            self.common_ticks, self.only_a, self.only_b
        );
        match self.found {
            Found::NoOverlap => {
                let _ = writeln!(s, "NO OVERLAP: the files hold no tick in common");
                return s;
            }
            Found::Same => {
                let _ = writeln!(
                    s,
                    "IN SYNC: all {} common ticks agree, every channel bit for bit",
                    self.common_ticks
                );
                return s;
            }
            Found::Diverged => {}
        }
        let _ = writeln!(
            s,
            "DESYNC at tick {} on {}: {}",
            self.tick,
            label(self.channel),
            self.what.name()
        );
        let _ = writeln!(s, "{}", self.verdict(a, b));
        let _ = writeln!(s, "  {} common ticks agree before it", self.ticks_agreeing);
        let _ = writeln!(
            s,
            "  records on the channel this tick: A {}, B {}",
            self.count.0, self.count.1
        );
        if let Some(k) = self.record_index {
            let _ = writeln!(
                s,
                "  first differing record: #{k}, entity A {} / B {}",
                entity_text(self.entity.0),
                entity_text(self.entity.1)
            );
        }
        if let (Some(ka), Some(kb)) = self.kind {
            if ka != kb {
                let _ = writeln!(s, "  kind A {} / B {}", kind_name(ka), kind_name(kb));
            }
        }
        if let (Some(la), Some(lb)) = self.len {
            if la != lb {
                let _ = writeln!(s, "  length A {la} / B {lb} bytes");
            }
        }
        if let Some(off) = self.byte_offset {
            let at = match self.element_index {
                Some(e) => format!("byte {off} (element {e})"),
                None => format!("byte {off}"),
            };
            let _ = writeln!(s, "  first differing {at}");
        }
        if let Some(f) = &self.field {
            let _ = writeln!(s, "  field '{f}'");
        }
        if let Some((va, vb)) = &self.values {
            let _ = writeln!(s, "  A: {va}\n  B: {vb}");
        }
        if self.channels_at_tick.len() > 1 {
            let others: Vec<String> = self
                .channels_at_tick
                .iter()
                .filter(|&&c| c != self.channel)
                .map(|&c| with_role(c))
                .collect();
            let _ = writeln!(s, "  also differing this tick: {}", others.join(", "));
        }
        for n in &self.notes {
            let _ = writeln!(s, "  note: {n}");
        }
        let _ = writeln!(s, "channels by first divergent tick:");
        for c in &self.by_channel {
            let _ = writeln!(
                s,
                "  tick {:>8}  {}  ({} of {} common ticks differ)",
                c.first_tick,
                with_role(c.channel),
                c.ticks_diverged,
                self.common_ticks
            );
        }
        s
    }
}
