//! Generator of the `.checks` conformance vectors (`vectors/checks/*.json`).
//!
//! The `.checks` language lives in the Brain Workbench (zephyr-workbench,
//! `workbench/src/checks.rs`), not in the engine, so its reference outputs
//! come from the Workbench. Copy this file to `workbench/examples/` there
//! and run
//!
//! ```text
//! cargo run --example checks_vectors -- <engine repo>/conformance/vectors/checks
//! ```
//!
//! The engine's conformance test carries the files into the manifest
//! unchanged. Rows are built from integers (exact `f32` values), so the
//! output is the same everywhere. Only the standard library and the
//! Workbench's public API are used; the JSON is written by hand.

use std::fmt::Write as _;

use ekit_core::{Brain, NO_ID};
use ekit_workbench::checks::Checks;
use ekit_workbench::rows::Row;

const BRAIN: &str = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.3\nsafe_action = hold_cover\nsurvive_action = flee\nfeatures = hp_ratio, ammo_ratio, threat_level\nstyles = steady, aggressive\naction hold_cover\n  bias 0.5\naction advance\n  feature ammo_ratio 2.0\naction flank\n  feature hp_ratio 1.0\naction flee\n  feature threat_level 1.5\nstyle aggressive\n  advance bias 1.0\n";

fn esc(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn hex(v: f32) -> String {
    format!("\"{:#010x}\"", v.to_bits())
}

/// 48 decided rows, 4 kept rows, over 3 records.
fn rows() -> Vec<Row> {
    let mut out = Vec::new();
    let mut s = 0x9e37_79b9u32;
    let mut next = |n: u32| {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s % n
    };
    for i in 0..52u32 {
        let record = (i / 18) as usize;
        let hp = next(17) as f32 / 16.0;
        let ammo = next(17) as f32 / 16.0;
        let threat = if i % 11 == 3 { f32::NAN } else { next(9) as f32 / 4.0 };
        let legal: Vec<u32> = if i % 7 == 0 { vec![0, 1, 3] } else { vec![0, 1, 2, 3] };
        let action = legal[next(legal.len() as u32) as usize];
        let recorded = if i % 5 == 0 { legal[next(legal.len() as u32) as usize] } else if i == 1 { NO_ID } else { action };
        let kept = i % 13 == 12;
        out.push(Row {
            record,
            state_version: 100 + record as u64,
            npc_id: 500 + i,
            style: u32::from(i % 3 == 1),
            interrupt: i % 9 == 4,
            legal,
            action,
            verb_id: 0,
            target_id: NO_ID,
            waypoint_id: NO_ID,
            score: 0.5,
            reason: if kept { u32::MAX } else { [0, 0, 0, 1, 5, 2, 3, 0, 6][(i % 9) as usize] },
            top_feature: NO_ID,
            kept,
            mismatch: false,
            changed: action != recorded,
            recorded_verb: recorded,
            prev_verb: None,
            features: vec![hp, ammo, threat],
            scores: Vec::new(),
        });
    }
    out
}

fn row_json(r: &Row) -> String {
    format!(
        "{{\"record\": {}, \"npc\": {}, \"style\": {}, \"interrupt\": {}, \"legal\": [{}], \"verb\": {}, \"recorded\": {}, \"reason\": {}, \"kept\": {}, \"features\": [{}]}}",
        r.record,
        r.npc_id,
        r.style,
        r.interrupt,
        r.legal.iter().map(u32::to_string).collect::<Vec<_>>().join(", "),
        r.action,
        r.recorded_verb,
        r.reason,
        r.kept,
        r.features.iter().map(|&f| hex(f)).collect::<Vec<_>>().join(", ")
    )
}

fn main() {
    let dir = std::env::args().nth(1).expect("output folder");
    std::fs::create_dir_all(&dir).unwrap();
    let brain = Brain::from_text(BRAIN).unwrap();
    let rows = rows();
    let cases: &[(&str, &str, &str)] = &[
        ("where-fields", "Every where field: a feature, style, verb, recorded, legal, reason, interrupt, npc, record.",
         "check features\n  where hp_ratio < 0.5\n  where threat_level >= 0.5\n  expect rows >= 1\ncheck styles\n  where style = aggressive\n  expect rows >= 1\ncheck verbs\n  where verb in advance, flank\n  where recorded != flee\n  expect rows >= 1\ncheck legal_lists\n  where legal = flank\n  expect flank >= 0\ncheck not_legal\n  where legal != flank\n  expect flank == 0\ncheck reasons\n  where reason in supervisor_veto, low_confidence\n  expect hold_cover >= 0\ncheck interrupts\n  where interrupt = yes\n  expect rows >= 1\ncheck calm\n  where interrupt = no\n  where npc >= 510\n  where record < 2\n  expect rows >= 1\n"),
        ("expect-forms", "Every expect form: verb counts, shares, changed, rows, every operator, ~= on counts and shares.",
         "check counts\n  expect advance >= 1\n  expect flee != 0\n  expect flank < 1000\n  expect hold_cover <= 1000\n  expect rows > 10\ncheck shares\n  expect advance >= 10%\n  expect flee <= 90%\n  expect changed <= 50%\ncheck about\n  expect rows ~= 48\n  expect advance ~= 25%\ncheck exact_fail\n  expect flee == 0\ncheck changed_count\n  expect changed == 0\n"),
        ("min-rows-and-known-issues", "min_rows (a check nobody exercised fails), known_issue (KNOWN while failing, FIXED once passing), a '#' inside quotes.",
         "check rare # comment\n  where hp_ratio > 0.99\n  where ammo_ratio > 0.99\n  expect flee == 0\n  min_rows 5\ncheck known\n  expect flee == 0\n  known_issue \"flee is too common # tracked\"\ncheck fixed\n  expect rows >= 1\n  known_issue \"was broken\"\n"),
        ("operator-spacing", "Spaces around the operator are optional; '=' is '=='; a NaN feature never matches.",
         "check tight\n  where hp_ratio<0.5\n  where threat_level>=0\n  expect rows>=1\ncheck nan_never_matches\n  where threat_level != 12345\n  expect rows >= 1\n"),
        ("error-unknown-field", "An unknown field is refused, with a suggestion.", "check c\n  where hp_ration < 0.5\n  expect rows >= 1\n"),
        ("error-unknown-verb", "An unknown verb is refused, with a suggestion.", "check c\n  expect flea == 0\n"),
        ("error-unknown-style", "An unknown style is refused.", "check c\n  where style = calm\n  expect rows >= 1\n"),
        ("error-unknown-reason", "An unknown reason is refused.", "check c\n  where reason = vetoed\n  expect rows >= 1\n"),
        ("error-in-on-number", "'in' takes names, not numbers.", "check c\n  where hp_ratio in 1, 2\n  expect rows >= 1\n"),
        ("error-order-on-name", "A name field compares with =, != or in only.", "check c\n  where style < aggressive\n  expect rows >= 1\n"),
        ("error-rows-share", "'rows' is a count, not a share.", "check c\n  expect rows >= 20%\n"),
        ("error-in-on-expect", "'in' is for where lines.", "check c\n  expect flee in 1\n"),
        ("error-check-twice", "A check name is unique.", "check c\n  expect rows >= 1\ncheck c\n  expect rows >= 1\n"),
        ("error-where-before-check", "A rule line must follow a check line.", "where hp_ratio < 0.5\ncheck c\n  expect rows >= 1\n"),
        ("error-no-expect", "A check needs an expect line.", "check c\n  where hp_ratio < 0.5\n"),
        ("error-no-checks", "A file needs a check block.", "# nothing\n"),
        ("error-min-rows", "min_rows takes a whole number.", "check c\n  expect rows >= 1\n  min_rows many\n"),
        ("error-known-issue-empty", "known_issue needs a reason.", "check c\n  expect rows >= 1\n  known_issue \"\"\n"),
        ("error-unknown-line", "Unknown line heads are refused.", "check c\n  expect rows >= 1\n  assert flee == 0\n"),
        ("error-check-name-spaces", "A check name has no spaces.", "check two words\n  expect rows >= 1\n"),
        ("error-bad-number", "A share must be a number.", "check c\n  expect flee <= lots%\n"),
        ("error-interrupt-value", "interrupt is yes or no.", "check c\n  where interrupt = maybe\n  expect rows >= 1\n"),
    ];
    for (name, desc, text) in cases {
        let mut v = String::new();
        let _ = writeln!(v, "{{");
        let _ = writeln!(v, "  \"suite\": \"ekit-conformance\",");
        let _ = writeln!(v, "  \"suite_version\": \"2.0.0\",");
        let _ = writeln!(v, "  \"id\": \"checks/{name}\",");
        let _ = writeln!(v, "  \"kind\": \"checks\",");
        let _ = writeln!(v, "  \"description\": {},", esc(desc));
        let _ = writeln!(v, "  \"covers\": [\"checks\"],");
        let _ = writeln!(v, "  \"reference\": \"ekit-workbench workbench/src/checks.rs\",");
        let _ = writeln!(v, "  \"brain\": {{\"text\": {}}},", esc(BRAIN));
        let _ = writeln!(v, "  \"checks\": {},", esc(text));
        let _ = writeln!(v, "  \"rows\": [");
        for (i, r) in rows.iter().enumerate() {
            let sep = if i + 1 < rows.len() { "," } else { "" };
            let _ = writeln!(v, "    {}{sep}", row_json(r));
        }
        let _ = writeln!(v, "  ],");
        match Checks::parse(text, &brain) {
            Ok(c) => {
                let res = c.run(&rows);
                let _ = writeln!(v, "  \"expect\": {{");
                let _ = writeln!(v, "    \"status\": \"ok\",");
                let _ = writeln!(v, "    \"results\": [");
                for (i, r) in res.iter().enumerate() {
                    let sep = if i + 1 < res.len() { "," } else { "" };
                    let _ = writeln!(
                        v,
                        "      {{\"name\": {}, \"line\": {}, \"status\": \"{}\", \"pass\": {}, \"rows\": {}, \"offenders_total\": {}, \"fails_run\": {}, \"details\": [{}]}}{sep}",
                        esc(&r.name),
                        r.line,
                        r.status(),
                        r.pass,
                        r.rows,
                        r.offenders_total,
                        r.fails_run(),
                        r.details.iter().map(|d| esc(d)).collect::<Vec<_>>().join(", ")
                    );
                }
                let _ = writeln!(v, "    ]");
                let _ = writeln!(v, "  }}");
            }
            Err(e) => {
                let _ = writeln!(v, "  \"expect\": {{");
                let _ = writeln!(v, "    \"status\": \"error\",");
                let _ = writeln!(v, "    \"message\": {}", esc(&e));
                let _ = writeln!(v, "  }}");
            }
        }
        let _ = writeln!(v, "}}");
        std::fs::write(format!("{dir}/{name}.json"), v).unwrap();
    }
}
