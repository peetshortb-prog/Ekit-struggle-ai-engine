//! "No Rust panic crosses the C boundary" is a promise of the header. This
//! test reads the crate's sources and checks that every `extern "C"` entry
//! point runs its body behind the panic boundary (`guard` or
//! `catch_unwind`), or is one of the few listed here that cannot panic.
//! A new entry point without the boundary fails the test.

use std::path::Path;

/// Entry points without `guard` / `catch_unwind`, each with the reason it
/// cannot panic. Adding a name here is a review decision.
const CANNOT_PANIC: &[(&str, &str)] = &[
    ("ekt_abi_version", "returns a constant"),
    ("ekt_status_str", "a match over static strings"),
    ("ekt_perception_output_name", "a match over static strings"),
    (
        "ekt_memory_half_life_decay",
        "float arithmetic on one integer",
    ),
    (
        "ekt_memory_stats",
        "atomic loads; must not allocate (static error slot)",
    ),
    (
        "ekt_set_allocator",
        "atomic stores; must not allocate before the game's allocator is in",
    ),
    ("ekt_set_log_callback", "atomic stores"),
    ("ekt_set_log_level", "atomic stores"),
    ("ekt_set_clock", "atomic stores"),
];

/// Every `extern "C" fn ekt_*` of `src`, with its body.
fn entry_points(src: &str) -> Vec<(&str, &str)> {
    const MARK: &str = "extern \"C\" fn ekt_";
    let mut out = Vec::new();
    let mut rest = src;
    while let Some(at) = rest.find(MARK) {
        let from = &rest[at + MARK.len() - "ekt_".len()..];
        let name_len = from
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .expect("a name ends");
        // The body opens at the first `{` outside the parameter list.
        let mut depth = 0usize;
        let open = from
            .char_indices()
            .find(|&(_, c)| {
                match c {
                    '(' => depth += 1,
                    ')' => depth -= 1,
                    _ => {}
                }
                c == '{' && depth == 0
            })
            .expect("a body opens")
            .0;
        let mut braces = 0usize;
        let close = from[open..]
            .char_indices()
            .find(|&(_, c)| {
                match c {
                    '{' => braces += 1,
                    '}' => braces -= 1,
                    _ => {}
                }
                braces == 0
            })
            .expect("a body closes")
            .0;
        out.push((&from[..name_len], &from[open..open + close + 1]));
        rest = &from[open + close..];
    }
    out
}

#[test]
fn every_entry_point_is_behind_the_panic_boundary() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut total = 0;
    let mut unguarded = Vec::new();
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "rs"))
        .collect();
    files.sort();
    for path in files {
        let src = std::fs::read_to_string(&path).unwrap();
        for (name, body) in entry_points(&src) {
            total += 1;
            let guarded = body.contains("guard(") || body.contains("catch_unwind(");
            let listed = CANNOT_PANIC.iter().any(|&(n, _)| n == name);
            assert!(
                !(guarded && listed),
                "{name} is behind the boundary now: take it off CANNOT_PANIC"
            );
            if !guarded && !listed {
                unguarded.push(name.to_string());
            }
        }
    }
    assert!(
        unguarded.is_empty(),
        "entry points without guard() or catch_unwind: {unguarded:?}"
    );
    // The scan found the API (the header declares about 250 functions), and
    // every listed exception still exists.
    assert!(total >= 200, "only {total} entry points found");
    let all: String = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| std::fs::read_to_string(e.unwrap().path()).unwrap_or_default())
        .collect();
    for (name, _) in CANNOT_PANIC {
        assert!(
            all.contains(&format!("extern \"C\" fn {name}(")),
            "{name} is listed but no longer exists"
        );
    }
}
