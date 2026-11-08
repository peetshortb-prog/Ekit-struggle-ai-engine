//! `include/ekt_core.h` is generated from `include/ekt.h` and cannot drift
//! from it.
//!
//! The core tier is the subset of the C API an integration needs: load a
//! brain and an adapter, create a thinker, decide a batch (or a budgeted
//! crowd frame), read names, errors and the ABI version, and record and
//! check a replay. `ekt_core.h` holds exactly the `CORE` items below, each
//! copied byte for byte (doc comment and declaration) from `ekt.h`, which
//! cbindgen generates and CI keeps in sync. This test rebuilds `ekt_core.h`
//! from `ekt.h` and fails if the committed file differs.
//!
//! The two headers mix in either order: after `ekt.h`, `ekt_core.h` adds
//! nothing (`#ifndef EKT_H`), and in `ekt.h` each core type is wrapped in
//! `#if !defined(EKT_CORE_H)` (cbindgen, from `#[cfg(not(ekt_core_h))]`), so
//! after `ekt_core.h` it is not defined twice. Declarations, constants and
//! layout checks may repeat; C and C++ allow identical repeats.
//!
//! After changing `CORE` or regenerating `ekt.h`, rewrite it with
//! `EKT_WRITE_CORE_HEADER=1 cargo test -p ekit-ffi --no-default-features --test core_header`.

use std::collections::BTreeSet;
use std::path::PathBuf;

/// The core tier, by declared name: macros, types and functions. Emitted in
/// `ekt.h` order, whatever the order here.
const CORE: &[&str] = &[
    // Constants the core structs and calls use.
    "EKT_MAX_TARGETS",
    "EKT_MAX_WAYPOINTS",
    "EKT_MAX_LEGAL_VERBS",
    "EKT_MAX_TARGET_FEATURES",
    "EKT_TARGET_FEATURE_SLOTS",
    "EKT_ABI_VERSION",
    "EKT_NO_ID",
    "EKT_NAME_FEATURE",
    "EKT_NAME_VERB",
    "EKT_NAME_STYLE",
    "EKT_NAME_TARGET_FEATURE",
    "EKT_NAME_EVENT",
    "EKT_NAME_GOAL",
    "EKT_NAME_INPUT",
    // Types.
    "EktStatus",
    "EktTraceReason",
    "EktAdapter",
    "EktBrain",
    "EktCrowd",
    "EktReplay",
    "EktThinker",
    "EktTensorView",
    "EktNpcCandidates",
    "EktDecision",
    "EktTraceEntry",
    "EktThinkReport",
    "EktBudgetReport",
    "EktReplayReport",
    // Version and errors.
    "ekt_abi_version",
    "ekt_status_str",
    "ekt_last_error_message",
    // Brain and adapter.
    "ekt_brain_load",
    "ekt_brain_load_file",
    "ekt_brain_destroy",
    "ekt_brain_verb_id",
    "ekt_brain_name_count",
    "ekt_brain_name",
    "ekt_adapter_load_file",
    "ekt_adapter_destroy",
    // Thinker: one batch.
    "ekt_thinker_create",
    "ekt_thinker_destroy",
    "ekt_thinker_think_cpu",
    // Budgeted crowd frame.
    "ekt_crowd_create",
    "ekt_crowd_destroy",
    "ekt_crowd_set_fixed_rows",
    "ekt_thinker_think_budget",
    "ekt_budget_apply",
    // Replay.
    "ekt_replay_create",
    "ekt_replay_destroy",
    "ekt_replay_record",
    "ekt_replay_write",
    "ekt_replay_check_file",
];

fn include_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("include")
}

/// The `#if` cbindgen wraps a core type in (see the module docs).
const CORE_GUARD: &str = "#if !defined(EKT_CORE_H)\n";

/// `chunk` without the core-type guard, if it has one.
fn unguard(chunk: &str) -> &str {
    chunk
        .strip_prefix(CORE_GUARD)
        .and_then(|c| c.strip_suffix("\n#endif"))
        .unwrap_or(chunk)
}

/// What one blank-line-separated chunk of `ekt.h` declares, or `None` for
/// the guards, includes and prose.
fn declared_name(chunk: &str) -> Option<String> {
    let code = unguard(chunk).lines().find(|l| !l.starts_with("//"))?;
    let ident = |s: &str| -> String {
        s.chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect()
    };
    if let Some(rest) = code.strip_prefix("#define ") {
        let name = ident(rest);
        return (name != "EKT_H").then_some(name);
    }
    for prefix in ["typedef enum ", "typedef struct "] {
        if let Some(rest) = code.strip_prefix(prefix) {
            return Some(ident(rest));
        }
    }
    let open = code.find("ekt_")?;
    code[open..].contains('(').then(|| ident(&code[open..]))
}

/// `ekt.h` split into its chunks (cbindgen separates items by one blank line).
fn chunks(header: &str) -> Vec<&str> {
    header.split("\n\n").collect()
}

fn generate(ekt_h: &str) -> String {
    let all = chunks(ekt_h);
    let prose = all
        .iter()
        .find(|c| c.starts_with("// Ekit engine C ABI. Conventions"))
        .expect("the conventions comment in ekt.h");
    let core: BTreeSet<&str> = CORE.iter().copied().collect();
    let mut seen = BTreeSet::new();
    let (mut types, mut functions) = (Vec::new(), Vec::new());
    for chunk in &all {
        let Some(name) = declared_name(chunk) else {
            continue;
        };
        if !core.contains(name.as_str()) {
            continue;
        }
        assert!(
            seen.insert(name.clone()),
            "{name} is declared twice in ekt.h"
        );
        if name.starts_with("ekt_") {
            functions.push(*chunk);
        } else {
            types.push(unguard(chunk));
        }
    }
    let missing: Vec<_> = core.iter().filter(|n| !seen.contains(**n)).collect();
    assert!(
        missing.is_empty(),
        "CORE names not declared in ekt.h: {missing:?}"
    );

    let mut out = String::new();
    out.push_str(&format!(
        "#ifndef EKT_CORE_H\n#define EKT_CORE_H\n\n\
/* Generated from include/ekt.h by crates/ekit-ffi/tests/core_header.rs. Do not edit by hand. */\n\n\
// Ekit core tier: the {n} functions an integration needs to load a brain and\n\
// an adapter, decide a batch or a budgeted crowd frame, read names, errors\n\
// and the ABI version, and record and check a replay. Every declaration\n\
// here is a byte-for-byte copy of the one in ekt.h (a test enforces it), so\n\
// both headers describe the same library: link libekt as usual.\n\
//\n\
// ekt.h is the full API (life tables, squads, shares, hot-swap slots,\n\
// training logs, explain, the GPU engine and the helper process). The two\n\
// mix in either order: after ekt.h this header adds nothing, and ekt.h\n\
// after this header skips the types defined here.\n\n\
#ifndef EKT_H\n\n\
#include <stddef.h>\n#include <stdint.h>\n\n",
        n = functions.len()
    ));
    out.push_str(prose);
    out.push_str("\n\n");
    for t in &types {
        out.push_str(t);
        out.push_str("\n\n");
    }
    out.push_str("#ifdef __cplusplus\nextern \"C\" {\n#endif // __cplusplus\n\n");
    for f in &functions {
        out.push_str(f);
        out.push_str("\n\n");
    }
    out.push_str("#ifdef __cplusplus\n}  // extern \"C\"\n#endif  // __cplusplus\n\n");
    // ekt.h's layout checks, for the core structs only.
    let checks = layout_checks(ekt_h);
    let (pre, rest) = checks
        .split_first()
        .expect("layout checks at the end of ekt.h");
    let (post, per_type) = rest.split_last().expect("layout checks end");
    out.push_str(pre);
    out.push_str("\n\n");
    for c in per_type {
        if core.contains(checked_type(c).as_str()) {
            out.push_str(c);
            out.push_str("\n\n");
        }
    }
    out.push_str(post);
    out.push_str("\n\n#endif  // EKT_H\n\n#endif  /* EKT_CORE_H */\n");
    out
}

/// The layout-check block at the end of `ekt.h`, in chunks: the macros,
/// one chunk per struct, the `#undef`s.
fn layout_checks(ekt_h: &str) -> Vec<&str> {
    let a = ekt_h
        .find("// Layout checks")
        .expect("layout checks in ekt.h");
    let end = "#endif  // layout checks";
    let b = ekt_h[a..].find(end).expect("layout checks end") + a + end.len();
    ekt_h[a..b].split("\n\n").collect()
}

/// The struct one chunk of layout checks is about.
fn checked_type(chunk: &str) -> String {
    let at = chunk.find("sizeof(").expect("a size check") + "sizeof(".len();
    chunk[at..]
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect()
}

fn read(name: &str) -> String {
    std::fs::read_to_string(include_dir().join(name))
        .unwrap_or_else(|e| panic!("include/{name}: {e}"))
        .replace("\r\n", "\n")
}

#[test]
fn core_header_is_generated_from_ekt_h() {
    let want = generate(&read("ekt.h"));
    let path = include_dir().join("ekt_core.h");
    if std::env::var_os("EKT_WRITE_CORE_HEADER").is_some() {
        std::fs::write(&path, &want).unwrap();
        println!("wrote {}", path.display());
        return;
    }
    let got = read("ekt_core.h");
    if got != want {
        let full = read("ekt.h");
        let ekt: BTreeSet<&str> = chunks(&full).into_iter().map(unguard).collect();
        let drifted: Vec<String> = chunks(&got)
            .into_iter()
            .filter(|c| declared_name(c).is_some() && !ekt.contains(c))
            .map(|c| {
                c.lines()
                    .find(|l| !l.starts_with("//"))
                    .unwrap_or(c)
                    .to_string()
            })
            .collect();
        panic!(
            "include/ekt_core.h is out of date with include/ekt.h; declarations not \
             byte-identical to ekt.h: {drifted:#?}\nRegenerate with \
             EKT_WRITE_CORE_HEADER=1 cargo test -p ekit-ffi --no-default-features --test core_header"
        );
    }
}

/// Every `Ekt*` type and `EKT_*` constant a core declaration names (outside
/// comments) is itself in the core tier, so `ekt_core.h` compiles alone.
#[test]
fn core_tier_is_closed() {
    let ekt_h = read("ekt.h");
    let core: BTreeSet<&str> = CORE.iter().copied().collect();
    let mut variants = BTreeSet::new();
    let mut used = BTreeSet::new();
    for chunk in chunks(&ekt_h) {
        let Some(name) = declared_name(chunk) else {
            continue;
        };
        if !core.contains(name.as_str()) {
            continue;
        }
        for line in unguard(chunk)
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
        {
            let trimmed = line.trim_start();
            if trimmed.starts_with("EKT_") && line.starts_with("  ") {
                variants.insert(trimmed.split([' ', ',']).next().unwrap().to_string());
                continue;
            }
            for tok in line.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
                if (tok.starts_with("Ekt") || tok.starts_with("EKT_")) && tok != name {
                    used.insert(tok.to_string());
                }
            }
        }
    }
    let open: Vec<_> = used
        .iter()
        .filter(|t| !core.contains(t.as_str()) && !variants.contains(*t))
        .collect();
    assert!(
        open.is_empty(),
        "core declarations use names outside CORE: {open:?}"
    );
}

/// Exactly the core types are guarded in `ekt.h`: a core type without the
/// guard would be defined twice when `ekt.h` follows `ekt_core.h`, and a
/// guarded non-core type would be missing.
#[test]
fn ekt_h_skips_exactly_the_core_types_after_ekt_core_h() {
    let ekt_h = read("ekt.h");
    let core: BTreeSet<&str> = CORE.iter().copied().collect();
    for chunk in chunks(&ekt_h) {
        let Some(name) = declared_name(chunk) else {
            continue;
        };
        let is_type = !name.starts_with("ekt_") && !name.starts_with("EKT_");
        let guarded = chunk.starts_with(CORE_GUARD);
        assert_eq!(
            guarded,
            is_type && core.contains(name.as_str()),
            "{name}: core types (and only they) need #[cfg(not(ekt_core_h))]"
        );
    }
}
