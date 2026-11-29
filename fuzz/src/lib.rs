//! Bodies of the fuzz targets, one `pub fn` per parser of untrusted input.
//!
//! Each `fuzz_targets/<name>.rs` is a one-line `fuzz_target!` around the
//! function of the same name, so the bodies can also be driven by any other
//! harness (a plain test, a corpus replayer) without `libfuzzer-sys`.
//!
//! A target parses the bytes and, when they parse, uses the result a little
//! (a thinker decides one zero row, a replay re-decides, a round trip must
//! give the same value back), so a crash past the parser is found too. Any
//! panic, abort, hang or oversized allocation is a bug in the engine.

use std::path::PathBuf;

use ekit_core::explain::explain_row;
use ekit_core::lint::lint;
use ekit_core::{
    Brain, CpuThinker, Decision, LifeTable, NpcCandidates, ObservationAdapter, ReplayFile,
    TrainFile, TrainOptions, MAX_LEGAL_VERBS,
};

/// The example brains, the fixed brains the adapter target maps onto.
const SAMPLE_BRAIN: &str = include_str!("../../examples/sample_role.brain");
const DIPLOMAT_BRAIN: &str = include_str!("../../examples/diplomat.brain");

/// Candidates with every verb (up to the legal-list size) and the first
/// target and waypoint slot legal, traced.
fn open_candidates(brain: &Brain) -> NpcCandidates {
    let mut c = NpcCandidates::default();
    let n = brain.action_count().min(MAX_LEGAL_VERBS as u32);
    c.legal_count = n;
    for (i, v) in c.legal_verbs.iter_mut().take(n as usize).enumerate() {
        *v = i as u32;
    }
    c.target_mask = 1;
    c.waypoint_mask = 1;
    c.trace_sample = 1;
    c
}

/// Use a parsed brain (and adapter) lightly: lint it, decide one zero row on
/// the plain and the life path, explain the row.
fn exercise(brain: &Brain, adapter: Option<&ObservationAdapter>) {
    let _ = lint(brain);
    let stride = adapter.map_or(brain.feature_count() as usize, |a| a.num_fields() as usize);
    let raw = vec![0.0f32; stride];
    let cand = open_candidates(brain);
    if let Ok(mut th) = CpuThinker::new(brain, 1, 1) {
        let mut dec = [Decision::default()];
        let _ = th.think_batch(brain, 1, adapter, &raw, stride, &[cand], &mut dec, 1);
        if let Ok(mut life) = LifeTable::new(1) {
            for pulse in 0..3 {
                let _ = th.think_batch_life(
                    brain,
                    &mut life,
                    &[0],
                    pulse,
                    pulse,
                    adapter,
                    &raw,
                    stride,
                    &[cand],
                    &mut dec,
                    1,
                );
            }
        }
    }
    let _ = explain_row(brain, adapter, &raw, &cand, Decision::default(), None);
}

/// A brain that loaded must survive its own binary round trip unchanged.
fn binary_round_trip(brain: &Brain) {
    let bytes = brain.to_bytes();
    let back = Brain::from_bytes(&bytes).expect("to_bytes of a loaded brain must load");
    assert_eq!(&back, brain, "binary round trip changed the brain");
}

/// Text brain: `Brain::from_text` (which also resolves `const` and
/// `override action`).
pub fn brain_text(data: &[u8]) {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    let Ok(brain) = Brain::from_text(text) else {
        return;
    };
    exercise(&brain, None);
    binary_round_trip(&brain);
    if let Ok(t) = brain.to_text() {
        Brain::from_text(&t).expect("to_text of a parsed brain must parse");
    }
}

/// Binary brain: `Brain::from_bytes` (magic `UAEBRN01`).
pub fn brain_binary(data: &[u8]) {
    let Ok(brain) = Brain::from_bytes(data) else {
        return;
    };
    exercise(&brain, None);
    binary_round_trip(&brain);
}

/// Observation adapter: `ObservationAdapter::from_text` against the
/// example brains.
pub fn adapter_text(data: &[u8]) {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    for src in [SAMPLE_BRAIN, DIPLOMAT_BRAIN] {
        let brain = Brain::from_text(src).expect("example brain parses");
        let Ok(ad) = ObservationAdapter::from_text(text, &brain) else {
            continue;
        };
        let mut out = vec![0.0f32; brain.feature_count() as usize];
        let n = ad.num_fields() as usize;
        let _ = ad.adapt_row(&vec![0.0; n], &mut out);
        let _ = ad.adapt_row(&vec![f32::NAN; n], &mut out);
        exercise(&brain, Some(&ad));
        let back = ObservationAdapter::from_text(&ad.to_text(&brain), &brain)
            .expect("to_text of a parsed adapter must parse");
        assert_eq!(back, ad, "adapter text round trip changed the adapter");
    }
}

/// Replay file: `ReplayFile::from_bytes` (magic `UAEREPL1`), `upgrade_replay`
/// and `expand_replay` (the same records both ways), then re-decide.
pub fn replay(data: &[u8]) {
    let Ok(file) = ReplayFile::from_bytes(data) else {
        return;
    };
    // Any file the reader accepts converts to format 13 and back to an
    // older format, each holding the same records.
    let up = ekit_core::upgrade_replay(data).expect("an accepted file upgrades");
    let back = ekit_core::expand_replay(&up).expect("an upgraded file expands");
    for b in [&up, &back] {
        let f = ReplayFile::from_bytes(b).expect("a converted file reads");
        assert_eq!(f.records.len(), file.records.len());
    }
    let _ = file.replay();
}

/// Sync tracer file: `SyncFile::parse` (magic `EKITSYNC`), then the first
/// divergence of the file against itself (it must agree) and its report.
pub fn sync_file(data: &[u8]) {
    let Ok(file) = ekit_sync::SyncFile::parse(data) else {
        return;
    };
    let d = ekit_sync::first_divergence(&file, &file);
    assert!(matches!(
        d.found,
        ekit_sync::Found::Same | ekit_sync::Found::NoOverlap
    ));
    let _ = d.to_text(&file, &file, "a", "b");
    for t in &file.ticks {
        for r in &t.records {
            let _ = ekit_sync::format_element(r.kind, &r.data, 0);
        }
    }
}

/// Training log: `TrainFile::from_bytes` (magic `UAETRN01`), then one
/// training pass.
pub fn train_log(data: &[u8]) {
    let Ok(file) = TrainFile::from_bytes(data) else {
        return;
    };
    if let Ok((brain, _)) = ekit_core::train(&file.brain, &file, TrainOptions::default()) {
        exercise(&brain, None);
    }
}

/// Separator between the files of one `compose` input.
pub const COMPOSE_SPLIT: &str = "\n%%%%\n";

/// Brain composition: `include`, `const`, `override action` through
/// `Brain::load_path`. The input is up to four files separated by
/// [`COMPOSE_SPLIT`], written as `a.brain` .. `d.brain` into a private
/// folder; `a.brain` is loaded.
pub fn compose(data: &[u8]) {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    let dir = compose_dir();
    let names = ["a.brain", "b.brain", "c.brain", "d.brain"];
    let mut parts = text.splitn(names.len(), COMPOSE_SPLIT);
    for name in names {
        let path = dir.join(name);
        match parts.next() {
            Some(body) => std::fs::write(&path, body).expect("write compose input"),
            None => {
                let _ = std::fs::remove_file(&path);
            }
        }
    }
    if let Ok(brain) = Brain::load_path(&dir.join("a.brain")) {
        exercise(&brain, None);
        binary_round_trip(&brain);
    }
}

fn compose_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ekit-fuzz-compose-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create compose folder");
    dir
}

/// Remote protocol (`ekit-remote::proto`): the first byte picks the message
/// the host or client decodes from the peer, the rest is its payload.
pub fn remote_proto(data: &[u8]) {
    use ekit_remote::proto::*;
    let Some((&sel, buf)) = data.split_first() else {
        return;
    };
    match sel % 9 {
        0 => {
            if let Ok(m) = InitMsg::decode(buf) {
                let mut out = Vec::new();
                m.encode(&mut out);
                assert_eq!(InitMsg::decode(&out), Ok(m));
            }
        }
        1 => {
            if let Ok((_, _, g)) = decode_prepare(buf) {
                let _ = Bindings::of(&g);
                let mut out = Vec::new();
                encode_graph(&g, &mut out).expect("a decoded graph encodes");
                decode_graph(&out).expect("a re-encoded graph decodes");
            }
        }
        2 => {
            if let Ok(g) = decode_graph(buf) {
                let _ = Bindings::of(&g);
            }
        }
        3 => {
            // The host's LOAD_BRAIN: parse both texts at load.
            if let Ok(m) = LoadBrainMsg::decode(buf) {
                let mut out = Vec::new();
                m.encode(&mut out);
                assert_eq!(LoadBrainMsg::decode(&out).as_ref(), Ok(&m));
                if let Ok(brain) = Brain::from_text(&m.brain_text) {
                    let ad = m
                        .adapter_text
                        .as_deref()
                        .and_then(|t| ObservationAdapter::from_text(t, &brain).ok());
                    let stride = ad
                        .as_ref()
                        .map_or(brain.feature_count() as usize, |a| a.num_fields() as usize);
                    let _ = ThinkLayout::of(m.max_batch as usize, stride, m.max_trace as usize);
                    exercise(&brain, ad.as_ref());
                }
            }
        }
        4 => {
            if let Ok(m) = ThinkMsg::decode(buf) {
                assert_eq!(ThinkMsg::decode(&m.encode()), Ok(m));
            }
        }
        5 => {
            if let Ok(m) = LifeMsg::decode(buf) {
                assert_eq!(LifeMsg::decode(&m.encode()), Ok(m));
            }
        }
        6 => {
            if let Ok(r) = report_from_bytes(buf) {
                let _ = report_from_bytes(&report_to_bytes(&r));
            }
        }
        7 => {
            if let Ok(r) = resident_from_bytes(buf) {
                let _ = resident_from_bytes(&resident_to_bytes(&r));
            }
        }
        _ => {
            // Thinker words copied out of the shared data region.
            let words: Vec<u32> = buf
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            if words.len() >= CAND_WORDS {
                let _ = cand_from_words(&words);
            }
            if words.len() >= DECISION_WORDS {
                let _ = decision_from_words(&words);
            }
            if words.len() >= TRACE_WORDS {
                let _ = trace_from_words(&words);
            }
            if words.len() >= 3 {
                let _ = ThinkLayout::of(words[0] as usize, words[1] as usize, words[2] as usize);
            }
        }
    }
}

/// Budget-share table: `BudgetShares::from_text`, then one frame in which
/// every brain spends exactly its slice; the slices must fit the budget.
pub fn shares_text(data: &[u8]) {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    let Ok(mut shares) = ekit_core::BudgetShares::from_text(text) else {
        return;
    };
    for i in 0..shares.count() {
        let name = shares.name(i).expect("parsed brain has a name");
        assert_eq!(shares.id(name), Some(i), "names must be unique");
    }
    shares.begin(16_000_000).expect("non-zero budget");
    for i in 0..shares.count() {
        let ns = shares.slice(i).expect("slices in order");
        let over = shares.spent(i, ns).expect("reports in order");
        assert!(!over, "spending exactly the slices overran the frame");
    }
}
