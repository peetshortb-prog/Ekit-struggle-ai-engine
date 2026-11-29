//! Brain lint over the shipped example brains: every finding is real.

use ekit_core::lint::lint;
use ekit_core::Brain;

/// `path` relative to this crate, made absolute: the WebAssembly runner
/// (wasmtime) maps the checkout at its own path but has no working directory.
fn here(path: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn findings(path: &str) -> Vec<String> {
    let b = Brain::load_path(&here(path)).unwrap();
    lint(&b)
        .into_iter()
        .map(|w| format!("{}: {}", w.code, w.message))
        .collect()
}

#[test]
fn the_example_brains_are_clean_apart_from_life_lines() {
    for p in [
        "../../examples/sample_role.brain",
        "../../examples/diplomat.brain",
        "../../examples/showcase_soldier.brain",
        "../../examples/roles/guard_params.brain",
        "../../examples/sniper.brain",
        "../../examples/considerations_soldier.brain",
        "../../examples/stealth_guard_perception.brain",
        "../../examples/companion_perception.brain",
    ] {
        for f in findings(p) {
            // The sniper includes the sample brain, whose `min_format = 8`
            // it cannot raise (a setting after the included blocks would be
            // read as a style line), so it says 8 while its `keep_bonus`
            // and `min_commit` need 9 and 10: a true finding.
            if p.ends_with("sniper.brain") && f.starts_with("min-format: ") {
                assert!(f.contains("set min_format = 10"), "{f}");
                continue;
            }
            assert!(f.starts_with("life-only: "), "{p}: {f}");
        }
    }
}

#[test]
fn an_unused_event_is_named() {
    let text = std::fs::read_to_string(here("../../examples/showcase_soldier.brain")).unwrap();
    let line = text.lines().find(|l| l.starts_with("events = ")).unwrap();
    let b = Brain::from_text(&text.replacen(line, &format!("{line}, door_opened"), 1)).unwrap();
    let f: Vec<_> = lint(&b)
        .into_iter()
        .filter(|w| w.code == "unused-event")
        .collect();
    assert_eq!(f.len(), 1);
    assert!(f[0].message.contains("'door_opened'"), "{f:?}");
}

#[test]
fn the_squad_example_is_clean_apart_from_the_squad_note() {
    for f in findings("../../examples/squad_tokens.brain") {
        assert!(f.starts_with("squad-only: "), "{f}");
    }
}

/// A clean utility brain with declared ranges. Lines: 9 `action hold`,
/// 12 `action go`.
const RANGED: &str = "brain_version = 1
schema_version = 1
confidence_threshold = 0.0
safe_action = hold
features = hp, ammo
range hp 0 1
range ammo 0 1

action hold
  bias 0.5
  feature hp 0.1
action go
  feature hp 1.0
  feature ammo 1.0
";

fn lint_text(text: &str) -> Vec<(&'static str, String)> {
    lint(&Brain::from_text(text).unwrap())
        .into_iter()
        .map(|w| (w.code, w.message))
        .collect()
}

fn only(text: &str, code: &str) -> Vec<String> {
    lint_text(text)
        .into_iter()
        .filter(|w| w.0 == code)
        .map(|w| w.1)
        .collect()
}

#[test]
fn ranges_parse_round_trip_and_name_their_mistakes() {
    let b = Brain::from_text(RANGED).unwrap();
    assert_eq!(b.feature_range(0), Some((0.0, 1.0)));
    assert_eq!(lint_text(RANGED), vec![], "the base brain is clean");
    let text = b.to_text().unwrap();
    assert!(text.contains("range hp 0.0 1.0\n"), "{text}");
    assert_eq!(
        Brain::from_text(&text).unwrap().feature_range(1),
        Some((0.0, 1.0))
    );
    // Ranges are not decisions: the binary form drops them, and a brain
    // with or without them compares equal.
    let bytes = Brain::from_bytes(&b.to_bytes()).unwrap();
    assert_eq!(bytes.feature_range(0), None);
    assert_eq!(bytes, b);
    for (bad, line, msg) in [
        ("range hp 1 0", 6, "lo < hi"),
        ("range mana 0 1", 6, "unknown feature 'mana'"),
        ("range hp 0", 6, "expected 'range <name> <lo> <hi>'"),
        ("range hp 0 1\nrange hp 0 2", 7, "two range lines"),
        ("target_range hp 0 1", 6, "unknown target feature 'hp'"),
    ] {
        let t = RANGED.replace("range hp 0 1", bad);
        match Brain::from_text(&t).unwrap_err() {
            ekit_core::CoreError::FileSyntax {
                line: l, msg: m, ..
            } => {
                assert_eq!(l, line, "{bad}: {m}");
                assert!(m.contains(msg), "{bad}: {m}");
            }
            e => panic!("{e}"),
        }
    }
    let late = RANGED.replace(
        "  feature ammo 1.0\n",
        "  feature ammo 1.0\nrange ammo 0 2\n",
    );
    assert!(Brain::from_text(&late)
        .unwrap_err()
        .to_string()
        .contains("before the first action"));
}

#[test]
fn a_verb_that_can_never_win_is_named_with_its_line() {
    let t = format!("{RANGED}action crawl\n  bias -1.0\n  feature hp 0.2\n");
    let w = only(&t, "never-wins");
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(
        w[0].starts_with("line 15: action 'crawl' can never win"),
        "{w:?}"
    );
    assert!(w[0].contains("(-0.800)"), "{w:?}");
    // With variety = 2 it still loses to both others; with 3 it may be drawn.
    let v2 = t.replace("safe_action", "variety = 2\nsafe_action");
    assert_eq!(only(&v2, "never-wins").len(), 1);
    let v3 = t.replace("safe_action", "variety = 3\nsafe_action");
    assert_eq!(only(&v3, "never-wins"), Vec::<String>::new());
    // Without a declared range nothing can be concluded.
    let open = t.replace("range hp 0 1\n", "");
    assert_eq!(only(&open, "never-wins"), Vec::<String>::new());
    // The safe action is exempt: the supervisor plays it.
    let safe = t.replace("safe_action = hold", "safe_action = crawl");
    assert_eq!(only(&safe, "never-wins"), Vec::<String>::new());
}

#[test]
fn a_verb_that_is_never_legal_is_named() {
    let t = RANGED.replace(
        "  feature ammo 1.0\n",
        "  feature ammo 1.0\n  consider ammo curve step at=2\n",
    );
    let w = only(&t, "never-legal");
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(
        w[0].starts_with("line 15: its consider line on 'ammo'"),
        "{w:?}"
    );
    let c = only(&t, "curve-range");
    assert!(c[0].starts_with("line 15: step at=2 is above"), "{c:?}");
}

#[test]
fn curves_outside_the_declared_range_are_named() {
    for (curve, says) in [
        ("logistic mid=5 k=3", "only one tail"),
        (
            "points 0:0 3:1",
            "points 3:1 lie outside 'hp''s declared range 0..1",
        ),
        ("clamp lo=-1 hi=2", "changes nothing"),
        ("clamp lo=2 hi=3", "constant"),
        ("step at=0", "always 1"),
        ("step at=1.5", "always 0"),
    ] {
        let t = RANGED.replace(
            "  feature hp 1.0\n",
            &format!("  feature hp 1.0 curve {curve}\n"),
        );
        let w = only(&t, "curve-range");
        assert_eq!(w.len(), 1, "{curve}: {w:?}");
        assert!(w[0].starts_with("line 13: "), "{w:?}");
        assert!(w[0].contains(says), "{curve}: {w:?}");
    }
    // Inside the range: nothing to say.
    let ok = RANGED.replace(
        "  feature hp 1.0\n",
        "  feature hp 1.0 curve logistic mid=0.5 k=8\n",
    );
    assert_eq!(only(&ok, "curve-range"), Vec::<String>::new());
    // Target lines read target_range.
    let t = RANGED
        .replace(
            "features = hp, ammo\n",
            "features = hp, ammo\ntarget_features = dist\n",
        )
        .replace(
            "range ammo 0 1\n",
            "range ammo 0 1\ntarget_range dist 0 10\n",
        )
        .replace(
            "  feature ammo 1.0\n",
            "  feature ammo 1.0\n  target dist -1.0 curve step at=20\n",
        );
    let w = only(&t, "curve-range");
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(
        w[0].starts_with("line 17: step at=20 is above 'dist'"),
        "{w:?}"
    );
}

#[test]
fn weights_that_saturate_the_softmax_are_named() {
    let t = RANGED.replace("  feature hp 1.0\n", "  feature hp 30.0\n");
    let w = only(&t, "saturating-weights");
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(
        w[0].starts_with("line 12: action 'go' scores from 0.000 to 31.000"),
        "{w:?}"
    );
}

#[test]
fn a_style_that_changes_nothing_is_named() {
    let styled = RANGED.replace(
        "features = hp, ammo\n",
        "styles = calm, wild\nfeatures = hp, ammo\n",
    );
    // Line 16: style wild; 17 its line.
    let idle = format!("{styled}\nstyle wild\n  go bias 0.0\n");
    let w = only(&idle, "idle-style");
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(
        w[0].starts_with("line 17: style 'wild' changes nothing"),
        "{w:?}"
    );
    let one = format!("{styled}\nstyle wild\n  go bias 1.0\n  go feature ammo 1.0\n");
    let w = only(&one, "idle-style");
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(
        w[0].starts_with("line 19: style 'wild' sets 'ammo' of 'go'"),
        "{w:?}"
    );
    let real = format!("{styled}\nstyle wild\n  go bias 1.0\n");
    assert_eq!(only(&real, "idle-style"), Vec::<String>::new());
}

#[test]
fn twin_actions_are_named() {
    let t = format!("{RANGED}action go2\n  feature ammo 1.0\n  feature hp 1.0\n");
    let w = only(&t, "twin-actions");
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(
        w[0].starts_with("line 15: action 'go2' has the same lines as 'go'"),
        "{w:?}"
    );
    let differs = t.replace("action go2\n", "action go2\n  bias 0.1\n");
    assert_eq!(only(&differs, "twin-actions"), Vec::<String>::new());
}

const CONS: &str = "brain_version = 1
schema_version = 1
confidence_threshold = 0.0
scoring = considerations
safe_action = work
features = hp
range hp 0 1

action work
  consider hp curve points 0:0.5 1:1
action rest
  weight 0.1
";

#[test]
fn considerations_brains_are_linted_in_their_own_terms() {
    assert_eq!(
        lint_text(&CONS.replace("  weight 0.1\n", "  weight 0.6\n")),
        vec![]
    );
    // rest always scores 0.1, work at least 0.5.
    let w = only(CONS, "never-wins");
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(
        w[0].starts_with("line 11: action 'rest' can never win"),
        "{w:?}"
    );
    // weight 0: always vetoed.
    let w = only(&CONS.replace("weight 0.1", "weight 0"), "never-legal");
    assert!(
        w[0].starts_with("line 11: action 'rest' has weight 0 in every style"),
        "{w:?}"
    );
    // variety with temperature 0 has nothing to vary.
    let v = CONS.replace("safe_action", "variety = 2\nsafe_action");
    let w = only(&v, "idle-variety");
    assert!(
        w[0].starts_with("line 5: variety = 2 does nothing"),
        "{w:?}"
    );
    let warm = v.replace(
        "scoring = considerations",
        "scoring = considerations\ntemperature = 0.2",
    );
    assert_eq!(only(&warm, "idle-variety"), Vec::<String>::new());
    // Twins: the later never wins.
    let twin = format!("{CONS}action work2\n  consider hp curve points 0:0.5 1:1\n");
    let w = only(&twin, "twin-actions");
    assert!(w[0].contains("'work2' never wins"), "{w:?}");
}

#[test]
// wasm32-wasip1 has no temporary directory to write the files into.
#[cfg_attr(target_os = "wasi", ignore)]
fn a_line_from_an_included_file_names_both_files() {
    let dir = std::env::temp_dir().join(format!("ekit-lint-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("base.brain"),
        "action crawl\n  bias -1.0\n  feature hp 0.2\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("top.brain"),
        format!("{RANGED}include base.brain\n"),
    )
    .unwrap();
    let b = Brain::load_path(&dir.join("top.brain")).unwrap();
    let w: Vec<String> = lint(&b)
        .into_iter()
        .filter(|w| w.code == "never-wins")
        .map(|w| w.message)
        .collect();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(
        w[0].starts_with("line 15 (base.brain line 1): action 'crawl'"),
        "{w:?}"
    );
}

/// Review round 4 (tester, open since round 1): a `min_format` below what
/// the lines need loaded silently. The lint names each construct, the
/// level it needs and the line, and `format_needs` lists them for tools.
#[test]
fn a_min_format_below_what_the_lines_need_is_named() {
    let text = std::fs::read_to_string(here("../../examples/showcase_soldier.brain")).unwrap();
    let declared = text
        .lines()
        .find(|l| l.starts_with("min_format = "))
        .unwrap();
    let low = text.replacen(declared, "min_format = 3", 1);
    let f = only(&low, "min-format");
    assert!(!f.is_empty(), "no min-format warning");
    for m in &f {
        assert!(
            m.starts_with("line ") && m.contains("declares min_format 3 but uses"),
            "{m}"
        );
    }
    let b = Brain::from_text(&low).unwrap();
    let needs = ekit_core::lint::format_needs(&b);
    let top = needs.iter().map(|n| n.level).max().unwrap();
    assert!(
        f.iter()
            .all(|m| m.contains(&format!("set min_format = {top}"))),
        "{f:?}"
    );
    // At the level the lines need, or the file's own: no warning.
    assert_eq!(only(&text, "min-format"), Vec::<String>::new());
    assert_eq!(
        only(
            &text.replacen(declared, &format!("min_format = {top}"), 1),
            "min-format"
        ),
        Vec::<String>::new()
    );
}
