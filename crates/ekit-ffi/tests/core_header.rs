//! `include/ekt_core.h` and `include/ekt_experimental.h` are generated from
//! `include/ekt.h` and cannot drift from it.
//!
//! The core tier is the 1.0 surface covered by the ABI freeze
//! (docs/api-1.0.md): its functions are the list in `docs/api-1.0-core.txt`,
//! its types and constants are `CORE_TYPES` below. `ekt_core.h` holds
//! exactly those items, and `ekt_experimental.h` every other declaration of
//! `ekt.h` (not covered by the freeze), each copied byte for byte (doc
//! comment and declaration) from `ekt.h`, which cbindgen generates and CI
//! keeps in sync. These tests rebuild both headers from `ekt.h` and fail if
//! a committed file differs.
//!
//! The headers mix in any order: after `ekt.h`, `ekt_core.h` and
//! `ekt_experimental.h` add nothing (`#ifndef EKT_H`); in `ekt.h` each core
//! type is wrapped in `#if !defined(EKT_CORE_H)` (cbindgen, from
//! `#[cfg(not(ekt_core_h))]`), so after `ekt_core.h` it is not defined twice;
//! and `ekt_experimental.h` includes `ekt_core.h` and then, holding the rest
//! of `ekt.h`, defines `EKT_H`, so a later `ekt.h` adds nothing. Declarations,
//! constants and layout checks may repeat; C and C++ allow identical repeats.
//!
//! After changing the core list or regenerating `ekt.h`, rewrite both with
//! `EKT_WRITE_CORE_HEADER=1 cargo test -p ekit-ffi --no-default-features --test core_header`.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::path::PathBuf;

/// The core tier's macros and types (its functions are `CORE_FUNCTIONS`).
/// Emitted in `ekt.h` order, whatever the order here.
const CORE_TYPES: &[&str] = &[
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
    "EKT_NAME_MODE",
    "EKT_LIFE_ROW_WORDS",
    "EKT_REPLAY_MISMATCH_NONE",
    "EKT_REPLAY_MISMATCH_DECISION",
    "EKT_REPLAY_MISMATCH_REPORT",
    "EKT_REPLAY_MISMATCH_MODE",
    "EKT_REPLAY_MISMATCH_PERCEPTION",
    "EKT_REPLAY_MISMATCH_RESIDENT",
    "EKT_REPLAY_MISMATCH_SQUAD",
    "EKT_REPLAY_MISMATCH_ROUTINE",
    "EKT_REPLAY_MISMATCH_CANDIDATE",
    "EKT_SYNC_HASH_ONLY",
    "EKT_SYNC_CANONICAL_NAN",
    "EKT_SYNC_NO_ENTITY",
    "EKT_SYNC_MAX_CHANNELS",
    "EKT_SYNC_MAX_NAME_LEN",
    "EKT_SYNC_FORMAT_VERSION",
    "EKT_SYNC_DECISIONS_AIHASH",
    "EKT_INPUT_F32",
    "EKT_INPUT_Q16_16",
    "EKT_INPUT_Q48_16",
    "EKT_OUTCOME_NONE",
    "EKT_OUTCOME_RUNNING",
    "EKT_OUTCOME_SUCCEEDED",
    "EKT_OUTCOME_FAILED",
    "EKT_THREADS_PER_CORE",
    "EKT_THINK_UNCHECKED",
    "EKT_THINK_RESET_TICK",
    "EKT_THINK_STRICT",
    "EKT_THINK_OPTION_CANDIDATES",
    "EKT_THINK_OPTION_OUTCOMES",
    "EKT_THINK_OPTION_FIXED_POINT",
    "EKT_MAX_RUN_CANDIDATES",
    "EKT_WHY_VERSION",
    "EKT_WHY_MAX_VERBS",
    "EKT_WHY_TERMS_PER_VERB",
    "EKT_WHY_MAX_TERMS",
    "EKT_WHY_MAX_VETOES",
    "EKT_WHY_TERM_FEATURE",
    "EKT_WHY_TERM_CONSIDER",
    "EKT_WHY_VETO_MODE",
    "EKT_WHY_VETO_ROUTINE",
    "EKT_WHY_VETO_CONSIDER",
    "EKT_WHY_VETO_MIN_COMMIT",
    "EKT_WHY_VETO_COOLDOWN",
    "EKT_WHY_VETO_OUTCOME",
    "EKT_WHY_VETO_OTHER",
    // Types.
    "EktStatus",
    "EktTraceReason",
    "EktRowStatus",
    "EktAdapter",
    "EktBrain",
    "EktLife",
    "EktMemory",
    "EktReplay",
    "EktSyncLog",
    "EktThinker",
    "EktTensorView",
    "EktNpcCandidates",
    "EktDecision",
    "EktTraceEntry",
    "EktThinkReport",
    "EktModeState",
    "EktReplayReport",
    "EktCandidate",
    "EktCandidateRun",
    "EktSourceSpan",
    "EktWhyVerb",
    "EktWhyTerm",
    "EktWhyVeto",
    "EktWhy",
    "EktTargetFeaturesExtra",
    "EktThinkArgs",
];

/// The core functions, one per line (`#` comments, blank lines and
/// `reserved` slots skipped). `scripts/check-core-api.py` reads it too.
const CORE_FUNCTIONS: &str = include_str!("../../../docs/api-1.0-core.txt");

/// The core tier: `CORE_TYPES` and the functions of `CORE_FUNCTIONS`.
fn core() -> BTreeSet<&'static str> {
    let functions = CORE_FUNCTIONS
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("reserved "));
    CORE_TYPES.iter().copied().chain(functions).collect()
}

fn include_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("include")
}

/// The `#if` cbindgen wraps a core type in (see the module docs).
const CORE_GUARD: &str = "#if !defined(EKT_CORE_H)\n";

/// The same guard on a type with one definition per pointer width
/// (`EktThinkArgs`): cbindgen joins the two conditions.
const CORE_GUARD_AND: &str = "#if (!defined(EKT_CORE_H) && ";

/// A core type's chunk of `ekt.h` taken apart: the condition it carries
/// besides the core guard (a pointer width), and the definition.
struct Guarded<'a> {
    other: Option<&'a str>,
    body: &'a str,
}

fn guarded(chunk: &str) -> Option<Guarded<'_>> {
    let inner = chunk.strip_suffix("\n#endif")?;
    if let Some(body) = inner.strip_prefix(CORE_GUARD) {
        return Some(Guarded { other: None, body });
    }
    let (other, body) = inner.strip_prefix(CORE_GUARD_AND)?.split_once(")\n")?;
    Some(Guarded {
        other: Some(other),
        body,
    })
}

/// `chunk` without the core-type guard, if it has one.
fn unguard(chunk: &str) -> &str {
    guarded(chunk).map_or(chunk, |g| g.body)
}

/// `chunk` as `ekt_core.h` holds it: without the core guard, and with the
/// pointer-width condition of a type that has one definition per width.
fn core_text(chunk: &str) -> Cow<'_, str> {
    match guarded(chunk) {
        Some(Guarded {
            other: Some(other),
            body,
        }) => Cow::Owned(format!("#if {other}\n{body}\n#endif")),
        Some(Guarded { other: None, body }) => Cow::Borrowed(body),
        None => Cow::Borrowed(chunk),
    }
}

/// `line` without a leading `EKT_DEPRECATED("note") ` (a deprecated
/// function's marker, whose note may name another function).
fn undeprecate(line: &str) -> &str {
    line.strip_prefix("EKT_DEPRECATED(\"")
        .and_then(|rest| rest.find("\") ").map(|at| &rest[at + 3..]))
        .unwrap_or(line)
}

/// Whether `line` is only a deprecated function's marker. cbindgen writes
/// `EKT_DEPRECATED("note")` on a line of its own above a declaration too
/// long for one line (and in front of it, on the same line, when it fits:
/// [`undeprecate`]). The note may name another function, so the marker
/// must not be read as a declaration.
fn is_deprecation_marker(line: &str) -> bool {
    line.starts_with("EKT_DEPRECATED(\"") && line.ends_with("\")")
}

/// What one blank-line-separated chunk of `ekt.h` declares, or `None` for
/// the guards, includes and prose.
fn declared_name(chunk: &str) -> Option<String> {
    let code = undeprecate(
        unguard(chunk)
            .lines()
            .find(|l| !l.starts_with("//") && !is_deprecation_marker(l))?,
    );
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
    // A callback type: `typedef void (*EktLogFn)(...)`.
    if let Some(at) = code.strip_prefix("typedef ").and_then(|c| c.find("(*")) {
        return Some(ident(&code["typedef ".len() + at + 2..]));
    }
    let open = code.find("ekt_")?;
    code[open..].contains('(').then(|| ident(&code[open..]))
}

/// `ekt.h` split into its chunks (cbindgen separates items by one blank line).
fn chunks(header: &str) -> Vec<&str> {
    header.split("\n\n").collect()
}

/// Which of the two generated headers.
#[derive(Clone, Copy, PartialEq)]
enum Tier {
    /// `ekt_core.h`: the core tier.
    Core,
    /// `ekt_experimental.h`: every other declaration of `ekt.h`.
    Experimental,
}

const CORE_PREAMBLE: &str = "#ifndef EKT_CORE_H\n#define EKT_CORE_H\n\n\
/* Generated from include/ekt.h by crates/ekit-ffi/tests/core_header.rs. Do not edit by hand. */\n\n\
// Fatelock 1.0 core: the {n} functions covered by the ABI freeze (docs/api-1.0.md,\n\
// list in docs/api-1.0-core.txt). Load a brain and an adapter (from files\n\
// or from memory), decide a batch (with or without a life table) and get\n\
// each row's why, hash decisions and life, snapshot and restore for\n\
// rollback, record, read and check a replay, record a sync trace, and\n\
// read errors and the ABI version. Every declaration here is a\n\
// byte-for-byte copy of the one in ekt.h (a test enforces it), so the\n\
// headers describe the same library: link libekt as usual.\n\
//\n\
// ekt.h is the full API: this header plus ekt_experimental.h (NOT covered\n\
// by the ABI freeze). They mix in any order: after ekt.h this header adds\n\
// nothing, and ekt.h after this header skips the types defined here.\n\n\
#ifndef EKT_H\n\n\
#include <stddef.h>\n#include <stdint.h>\n\n";

const EXPERIMENTAL_PREAMBLE: &str = "#ifndef EKT_EXPERIMENTAL_H\n#define EKT_EXPERIMENTAL_H\n\n\
/* Generated from include/ekt.h by crates/ekit-ffi/tests/core_header.rs. Do not edit by hand. */\n\n\
// EXPERIMENTAL: NOT COVERED BY THE ABI FREEZE.\n\
//\n\
// The {n} functions of ekt.h outside the 1.0 core (docs/api-1.0.md): the\n\
// GPU engine and GPU thinker, the helper process, training logs, census,\n\
// director shares, squads, schedules, needs and orders, perception memory,\n\
// crowd budgets, hot-swap slots, graphs and the rest. They work and are\n\
// tested, but any of them may change or be removed in a later release\n\
// (always announced in CHANGELOG.md). Do not build a long-lived\n\
// integration on them without pinning the library version.\n\
//\n\
// This header includes ekt_core.h; the two together declare exactly what\n\
// ekt.h declares, byte for byte (a test enforces it). Mix them in any\n\
// order: after ekt.h this header adds nothing, and it defines EKT_H itself,\n\
// so ekt.h after it adds nothing either.\n\n\
#include \"ekt_core.h\"\n\n\
#ifndef EKT_H\n\
#define EKT_H\n\n";

fn generate(ekt_h: &str, tier: Tier) -> String {
    let all = chunks(ekt_h);
    let prose = all
        .iter()
        .find(|c| c.starts_with("// Fatelock engine C ABI. Conventions"))
        .expect("the conventions comment in ekt.h");
    let core = core();
    let mut seen = BTreeSet::new();
    let (mut types, mut functions) = (Vec::new(), Vec::new());
    for chunk in &all {
        let Some(name) = declared_name(chunk) else {
            continue;
        };
        let in_core = core.contains(name.as_str());
        if in_core {
            // One definition per pointer width is one declaration.
            let per_width = guarded(chunk).is_some_and(|g| g.other.is_some());
            assert!(
                seen.insert(name.clone()) || per_width,
                "{name} is declared twice in ekt.h"
            );
        }
        if in_core != (tier == Tier::Core) {
            continue;
        }
        if name.starts_with("ekt_") {
            functions.push(*chunk);
        } else {
            types.push(core_text(chunk));
        }
    }
    let missing: Vec<_> = core.iter().filter(|n| !seen.contains(**n)).collect();
    assert!(
        missing.is_empty(),
        "core names not declared in ekt.h: {missing:?}"
    );

    let mut out = String::new();
    // Count names, not chunks: cbindgen sometimes runs two items together.
    let n = functions
        .iter()
        .flat_map(|f| declarations(f))
        .filter(|d| d.starts_with("ekt_"))
        .count()
        .to_string();
    match tier {
        Tier::Core => {
            out.push_str(&CORE_PREAMBLE.replace("{n}", &n));
            out.push_str(prose);
            out.push_str("\n\n");
        }
        Tier::Experimental => out.push_str(&EXPERIMENTAL_PREAMBLE.replace("{n}", &n)),
    }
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
    // ekt.h's layout checks, for this tier's structs only.
    let checks = layout_checks(ekt_h);
    let (pre, rest) = checks
        .split_first()
        .expect("layout checks at the end of ekt.h");
    let (post, per_type) = rest.split_last().expect("layout checks end");
    out.push_str(pre);
    out.push_str("\n\n");
    for c in per_type {
        if core.contains(checked_type(c).as_str()) == (tier == Tier::Core) {
            out.push_str(c);
            out.push_str("\n\n");
        }
    }
    out.push_str(post);
    out.push_str(match tier {
        Tier::Core => "\n\n#endif  // EKT_H\n\n#endif  /* EKT_CORE_H */\n",
        Tier::Experimental => "\n\n#endif  // EKT_H\n\n#endif  /* EKT_EXPERIMENTAL_H */\n",
    });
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

/// Rewrite (`EKT_WRITE_CORE_HEADER`) or check one generated header.
fn check_generated(file: &str, tier: Tier) {
    let want = generate(&read("ekt.h"), tier);
    let path = include_dir().join(file);
    if std::env::var_os("EKT_WRITE_CORE_HEADER").is_some() {
        std::fs::write(&path, &want).unwrap();
        println!("wrote {}", path.display());
        return;
    }
    let got = read(file);
    if got != want {
        let full = read("ekt.h");
        let ekt: BTreeSet<Cow<str>> = chunks(&full).into_iter().map(core_text).collect();
        let drifted: Vec<String> = chunks(&got)
            .into_iter()
            .filter(|c| declared_name(c).is_some() && !ekt.contains(*c))
            .map(|c| {
                c.lines()
                    .find(|l| !l.starts_with("//"))
                    .unwrap_or(c)
                    .to_string()
            })
            .collect();
        panic!(
            "include/{file} is out of date with include/ekt.h or docs/api-1.0-core.txt; \
             declarations not byte-identical to ekt.h: {drifted:#?}\nRegenerate with \
             EKT_WRITE_CORE_HEADER=1 cargo test -p ekit-ffi --no-default-features --test core_header"
        );
    }
}

#[test]
fn core_header_is_generated_from_ekt_h() {
    check_generated("ekt_core.h", Tier::Core);
}

#[test]
fn experimental_header_is_generated_from_ekt_h() {
    check_generated("ekt_experimental.h", Tier::Experimental);
}

/// The names a header declares outside comments: functions, `typedef`s and
/// `#define EKT_*` constants (the include guards and layout macros aside).
fn declarations(header: &str) -> BTreeSet<String> {
    let ident = |s: &str| -> String {
        s.chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect()
    };
    let mut out = BTreeSet::new();
    for line in header
        .lines()
        .filter(|l| !l.trim_start().starts_with("//") && !is_deprecation_marker(l))
        .map(undeprecate)
    {
        if let Some(rest) = line.strip_prefix("#define ") {
            let name = ident(rest);
            if !name.ends_with("_H") && !name.starts_with("EKT_LAYOUT") && name != "EKT_ALIGNOF" {
                out.insert(name);
            }
        } else if let Some(rest) = line
            .strip_prefix("typedef struct ")
            .or_else(|| line.strip_prefix("typedef enum "))
        {
            out.insert(ident(rest));
        } else if let Some(at) = line.strip_prefix("typedef ").and_then(|c| c.find("(*")) {
            out.insert(ident(&line["typedef ".len() + at + 2..]));
        } else if !line.starts_with(' ') {
            if let Some(at) = line.find("ekt_") {
                if line[at..].contains('(') {
                    out.insert(ident(&line[at..]));
                }
            }
        }
    }
    out
}

/// Nothing is lost or invented in the split: `ekt_core.h` and
/// `ekt_experimental.h` together declare exactly what `ekt.h` declares, and
/// no name is in both.
#[test]
fn core_and_experimental_declare_exactly_ekt_h() {
    let full = declarations(&read("ekt.h"));
    let core = declarations(&read("ekt_core.h"));
    let experimental = declarations(&read("ekt_experimental.h"));
    let both: Vec<_> = core.intersection(&experimental).collect();
    assert!(both.is_empty(), "declared in both headers: {both:?}");
    let union: BTreeSet<String> = core.union(&experimental).cloned().collect();
    let lost: Vec<_> = full.difference(&union).collect();
    let extra: Vec<_> = union.difference(&full).collect();
    assert!(
        lost.is_empty(),
        "in ekt.h but in neither split header: {lost:?}"
    );
    assert!(
        extra.is_empty(),
        "in a split header but not in ekt.h: {extra:?}"
    );
}

/// The 1.0 core stays small: at most 40 functions, reserved slots included
/// (`scripts/check-core-api.py` checks the same in the lint job).
#[test]
fn core_tier_has_at_most_40_functions() {
    let slots = CORE_FUNCTIONS
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .count();
    assert!(
        slots <= 40,
        "{slots} core functions and reserved slots; the cap is 40"
    );
}

/// Every `Ekt*` type and `EKT_*` constant a core declaration names (outside
/// comments) is itself in the core tier, so `ekt_core.h` compiles alone.
#[test]
fn core_tier_is_closed() {
    let ekt_h = read("ekt.h");
    let core = core();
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
        "core declarations use names outside the core tier: {open:?}"
    );
}

/// Exactly the core types are guarded in `ekt.h`: a core type without the
/// guard would be defined twice when `ekt.h` follows `ekt_core.h`, and a
/// guarded non-core type would be missing.
#[test]
fn ekt_h_skips_exactly_the_core_types_after_ekt_core_h() {
    let ekt_h = read("ekt.h");
    let core = core();
    for chunk in chunks(&ekt_h) {
        let Some(name) = declared_name(chunk) else {
            continue;
        };
        let is_type = !name.starts_with("ekt_") && !name.starts_with("EKT_");
        assert_eq!(
            guarded(chunk).is_some(),
            is_type && core.contains(name.as_str()),
            "{name}: core types (and only they) need #[cfg(not(ekt_core_h))]"
        );
    }
}

/// The comment text of `header`, one string per run of comment lines.
fn comment_paragraphs(header: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for line in header.lines() {
        match line.trim_start().strip_prefix("//") {
            Some(text) => {
                current.push_str(text.trim());
                current.push(' ');
            }
            None if !current.is_empty() => out.push(std::mem::take(&mut current)),
            None => {}
        }
    }
    out.push(current);
    out
}

/// A reader of `ekt_core.h` alone must not be sent to a call the freeze
/// does not cover without being told: every `ekt_*` function its comments
/// name is a core function, or is followed where it is named by
/// `(experimental`. A name ending in `*` stands for every function with
/// that prefix. Header file names (`ekt_core.h`) are not functions.
#[test]
fn core_comments_name_core_functions_or_say_experimental() {
    let all = declarations(&read("ekt.h"));
    let core = core();
    let mut untagged = BTreeSet::new();
    let mut unknown = BTreeSet::new();
    for text in comment_paragraphs(&read("ekt_core.h")) {
        let bytes = text.as_bytes();
        let is_ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
        let mut at = 0;
        while let Some(found) = text[at..].find("ekt_") {
            let start = at + found;
            let end = start
                + bytes[start..]
                    .iter()
                    .position(|&c| !is_ident(c))
                    .unwrap_or(bytes.len() - start);
            at = end;
            if start > 0 && is_ident(bytes[start - 1]) {
                continue;
            }
            let name = &text[start..end];
            let rest = &text[end..];
            if rest.starts_with(".h") {
                continue;
            }
            let prefix = rest.starts_with('*');
            let named: Vec<&String> = all
                .iter()
                .filter(|f| {
                    if prefix {
                        f.starts_with(name)
                    } else {
                        f.as_str() == name
                    }
                })
                .collect();
            if named.is_empty() {
                unknown.insert(name.to_string());
                continue;
            }
            let tagged = rest
                .trim_start_matches(['*', '`'])
                .starts_with(" (experimental");
            if !tagged && !named.iter().all(|f| core.contains(f.as_str())) {
                untagged.insert(name.to_string());
            }
        }
    }
    assert!(
        unknown.is_empty(),
        "ekt_core.h comments name functions ekt.h does not declare: {unknown:?}"
    );
    assert!(
        untagged.is_empty(),
        "ekt_core.h comments name functions outside the core without `(experimental ...)` \
         right after the name: {untagged:?}"
    );
}
