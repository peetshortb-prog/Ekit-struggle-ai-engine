//! The conformance suite, run against this engine through its C ABI.
//!
//! `conformance/` holds language-neutral vectors (JSON, plus replay files)
//! that any implementation of the Ekit specifications (`spec/`) must pass.
//! This test:
//!
//! 1. regenerates every vector with the reference engine and checks the
//!    committed files are exactly that (`EKT_WRITE_CONFORMANCE=1 cargo test
//!    -p ekit-ffi --test conformance` rewrites them after a deliberate
//!    change, like `EKT_WRITE_GOLDEN` for the golden replays);
//! 2. runs every vector through the C ABI, as a third party's library is
//!    run by the `certify` tool;
//! 3. checks the reference-only vectors (exp, curves, binary brains, error
//!    lines, replay details) against `ekit-core` directly;
//! 4. runs the desync checks: threads, row-by-row batches, host float modes,
//!    replay round trips.

#[path = "conformance/gen.rs"]
mod gen;
#[path = "conformance/json.rs"]
mod json;
#[path = "conformance/suite.rs"]
mod suite;

use std::collections::BTreeSet;

use ekit_core::{Brain, CurveKind, ObservationAdapter, ReplayFile};

use json::{hex_bytes, hex_f32, Json};
use suite::{load_suite, run_vector, suite_dir, Abi, Outcome, RunOptions, REFERENCE_ONLY};

fn writing() -> bool {
    std::env::var_os("EKT_WRITE_CONFORMANCE").is_some()
}

fn norm(b: &[u8], path: &str) -> Vec<u8> {
    if path.ends_with(".uaereplay") {
        return b.to_vec();
    }
    // A Windows checkout may turn LF into CRLF in text files.
    String::from_utf8_lossy(b)
        .replace("\r\n", "\n")
        .into_bytes()
}

#[test]
fn the_committed_vectors_are_what_the_reference_engine_generates() {
    let out = gen::generate();
    let dir = suite_dir();
    if writing() {
        let _ = std::fs::remove_dir_all(dir.join("vectors"));
        gen::write(&out, &dir);
        println!("wrote {} files under {}", out.files.len(), dir.display());
        return;
    }
    let mut stale = Vec::new();
    for (p, bytes) in &out.files {
        match std::fs::read(dir.join(p)) {
            Ok(have) if norm(&have, p) == norm(bytes, p) => {}
            Ok(_) => stale.push(format!("{p} differs")),
            Err(_) => stale.push(format!("{p} is missing")),
        }
    }
    // Files on disk the generator no longer writes.
    let want: BTreeSet<String> = out.files.iter().map(|(p, _)| p.clone()).collect();
    let mut stack = vec![dir.join("vectors")];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else {
                let rel = p
                    .strip_prefix(&dir)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                if !want.contains(&rel) {
                    stale.push(format!("{rel} is not generated any more"));
                }
            }
        }
    }
    assert!(
        stale.is_empty(),
        "the conformance vectors are stale (rewrite with EKT_WRITE_CONFORMANCE=1 after a deliberate change):\n  {}",
        stale.join("\n  ")
    );
}

#[test]
fn this_engine_passes_every_vector_through_the_c_abi() {
    if writing() {
        return;
    }
    let abi = Abi::linked();
    assert_eq!(abi.abi_version(), 1);
    let (manifest, vectors) = load_suite(&suite_dir()).unwrap();
    assert_eq!(
        manifest.get("vector_count").and_then(Json::as_u64),
        Some(vectors.len() as u64)
    );
    let mut failed = Vec::new();
    let mut ran = 0;
    for (id, dir, v) in &vectors {
        match run_vector(&abi, v, dir, RunOptions::default()) {
            Outcome::Pass => ran += 1,
            Outcome::Skip(why) => {
                let kind = v.get("kind").and_then(Json::as_str).unwrap_or("");
                assert!(REFERENCE_ONLY.contains(&kind), "{id} skipped: {why}");
            }
            Outcome::Fail(why) => failed.push(format!("{id}: {why}")),
        }
    }
    assert!(failed.is_empty(), "failed:\n  {}", failed.join("\n  "));
    assert!(ran > 80, "only {ran} vectors ran");
}

#[test]
fn reference_only_vectors_hold_for_the_reference_engine() {
    if writing() {
        return;
    }
    let (_, vectors) = load_suite(&suite_dir()).unwrap();
    for (id, dir, v) in &vectors {
        match v.get("kind").and_then(Json::as_str).unwrap() {
            "exp" => {
                for c in v.get("cases").and_then(Json::as_arr).unwrap() {
                    let c = c.as_arr().unwrap();
                    let (x, y) = (hex_f32(&c[0]).unwrap(), hex_f32(&c[1]).unwrap());
                    assert_eq!(
                        ekit_core::dmath::exp(x).to_bits(),
                        y.to_bits(),
                        "{id}: exp({x:e})"
                    );
                }
            }
            "curve" => {
                for c in v.get("cases").and_then(Json::as_arr).unwrap() {
                    let text = c.get("curve").and_then(Json::as_str).unwrap();
                    let k = CurveKind::parse_words(text.split_whitespace()).unwrap();
                    for p in c.get("points").and_then(Json::as_arr).unwrap() {
                        let p = p.as_arr().unwrap();
                        let (x, y) = (hex_f32(&p[0]).unwrap(), hex_f32(&p[1]).unwrap());
                        assert_eq!(k.apply(x).to_bits(), y.to_bits(), "{id}: {text} at {x:e}");
                    }
                }
            }
            "brain_binary" => {
                let text = v
                    .get("brain")
                    .and_then(|b| b.get("text"))
                    .and_then(Json::as_str);
                let want = hex_bytes(v.get("binary_hex").and_then(Json::as_str).unwrap()).unwrap();
                let brain = Brain::from_text(text.unwrap()).unwrap();
                assert_eq!(brain.to_bytes(), want, "{id}: encoding");
                assert_eq!(Brain::from_bytes(&want).unwrap(), brain, "{id}: decoding");
                let hash = hex_bytes(v.get("brain_hash").and_then(Json::as_str).unwrap()).unwrap();
                assert_eq!(brain.brain_hash().as_slice(), hash, "{id}: brain hash");
                assert_eq!(
                    Brain::from_bytes(&want).unwrap().brain_hash().as_slice(),
                    hash,
                    "{id}: brain hash after decoding"
                );
            }
            "brain_reject" | "adapter_reject" => {
                // The error names the line the vector says (text brains).
                let want = v
                    .get("reference")
                    .and_then(|r| r.get("message"))
                    .and_then(Json::as_str);
                let b = v.get("brain").unwrap();
                let got = if let Some(t) = b.get("text").and_then(Json::as_str) {
                    let brain = Brain::from_text(t);
                    match (brain, v.get("adapter").and_then(Json::as_str)) {
                        (Ok(brain), Some(a)) => ObservationAdapter::from_text(a, &brain)
                            .err()
                            .map(|e| e.to_string()),
                        (Err(e), _) => Some(e.to_string()),
                        (Ok(_), None) => None,
                    }
                } else if let Some(h) = b.get("binary_hex").and_then(Json::as_str) {
                    let bytes = hex_bytes(h).unwrap();
                    Brain::from_bytes(&bytes).err().map(|e| e.to_string())
                } else {
                    continue; // on-disk includes: covered through the C ABI
                };
                if id.ends_with("binary-bad-magic") {
                    continue;
                }
                assert_eq!(got.as_deref(), want, "{id}: error message");
            }
            "replay" => {
                let file = v.get("file").and_then(Json::as_str).unwrap();
                let bytes = std::fs::read(dir.join(file)).unwrap();
                let r = v.get("reference").unwrap();
                if let Some(mv) = r.get("math_version").and_then(Json::as_u32) {
                    let f = ReplayFile::from_bytes(&bytes).unwrap();
                    assert_eq!(f.math_version, mv, "{id}");
                    assert_eq!(
                        Some(f.records.len() as u64),
                        r.get("records").and_then(Json::as_u64),
                        "{id}"
                    );
                } else {
                    assert!(ReplayFile::from_bytes(&bytes).is_err(), "{id}");
                }
            }
            _ => {}
        }
    }
}

/// The desync checks `certify` runs: decisions must not depend on the
/// thread count, on how a batch is split, on the host thread's float modes,
/// or on a replay round trip through the library's own log.
#[test]
fn desync_checks_hold_for_this_engine() {
    if writing() {
        return;
    }
    let abi = Abi::linked();
    let (_, vectors) = load_suite(&suite_dir()).unwrap();
    let think: Vec<_> = vectors
        .iter()
        .filter(|(_, _, v)| v.get("kind").and_then(Json::as_str) == Some("think"))
        .collect();
    let mut failed = Vec::new();
    for (id, dir, v) in &think {
        for (what, opt) in [
            (
                "4 threads",
                RunOptions {
                    threads: 4,
                    row_by_row: false,
                },
            ),
            (
                "row by row",
                RunOptions {
                    threads: 1,
                    row_by_row: true,
                },
            ),
        ] {
            if let Outcome::Fail(why) = run_vector(&abi, v, dir, opt) {
                failed.push(format!("{id} ({what}): {why}"));
            }
        }
        if let Outcome::Fail(why) = suite::replay_round_trip(&abi, v) {
            failed.push(format!("{id} (replay round trip): {why}"));
        }
    }
    // Host flush-to-zero / denormals-are-zero on the calling thread.
    if let Some(saved) = ekit_core::fpenv::set_fast_modes_for_test() {
        for (id, dir, v) in &think {
            if let Outcome::Fail(why) = run_vector(&abi, v, dir, RunOptions::default()) {
                failed.push(format!("{id} (host FTZ/DAZ): {why}"));
            }
        }
        ekit_core::fpenv::restore_modes(saved);
    }
    assert!(failed.is_empty(), "desync:\n  {}", failed.join("\n  "));
}

/// The replay layouts of `spec/replay-v7.md`, written by the vector
/// generator's own encoder, are byte for byte what the engine's
/// `ReplayLog::to_bytes` writes: plain records (format 6), mode records
/// (RECM) and perception records (RECP, format 7).
#[test]
fn the_spec_replay_encoder_writes_what_the_engine_writes() {
    gen::spec_encoder_matches_engine();
}

/// Every keyword of the brain language (spec/brain-v1.md) is exercised by at
/// least one vector.
#[test]
fn every_brain_keyword_is_covered_by_a_vector() {
    if writing() {
        return;
    }
    let (manifest, _) = load_suite(&suite_dir()).unwrap();
    let covered: BTreeSet<String> = manifest
        .get("vectors")
        .and_then(Json::as_arr)
        .unwrap()
        .iter()
        .flat_map(|e| e.get("covers").and_then(Json::as_arr).unwrap().to_vec())
        .filter_map(|c| c.as_str().map(str::to_owned))
        .collect();
    let keywords = [
        "brain_version",
        "schema_version",
        "min_format",
        "min_abi",
        "waypoint_slots",
        "confidence_threshold",
        "switch_cost",
        "variety",
        "safe_action",
        "survive_action",
        "goal_weight",
        "plan_bonus",
        "plan_len",
        "interrupt_goal",
        "features",
        "target_features",
        "events",
        "styles",
        "interrupt_style",
        "action",
        "bias",
        "feature",
        "target",
        "consider",
        "action switch_cost",
        "keep_bonus",
        "min_commit",
        "cooldown",
        "remember",
        "fade",
        "goal",
        "advance",
        "plan",
        "complete_at",
        "deadline",
        "style",
        "curve clamp",
        "curve step",
        "curve logistic",
        "curve points",
        "times",
        "include",
        "const",
        "override action",
        "weights",
        "actions",
        "style_count",
        // Feature level 14 and 15.
        "scoring",
        "temperature",
        "weight",
        "modes",
        "mode",
        "transition",
        "legal",
        "min_stay",
        "after",
        "range",
        "target_range",
        "adapter perceive",
    ];
    let missing: Vec<&str> = keywords
        .iter()
        .copied()
        .filter(|k| !covered.contains(*k))
        .collect();
    assert!(missing.is_empty(), "no vector covers: {missing:?}");
}
