//! Brain lint over the shipped example brains: every finding is real.

use verdikt_core::lint::lint;
use verdikt_core::Brain;

fn findings(path: &str) -> Vec<String> {
    let b = Brain::load_path(std::path::Path::new(path)).unwrap();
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
        "../../examples/roles/sniper.brain",
    ] {
        for f in findings(p) {
            assert!(f.starts_with("life-only: "), "{p}: {f}");
        }
    }
}

#[test]
fn an_unused_event_is_named() {
    let text = std::fs::read_to_string("../../examples/showcase_soldier.brain").unwrap();
    let line = text.lines().find(|l| l.starts_with("events = ")).unwrap();
    let b = Brain::from_text(&text.replacen(line, &format!("{line}, door_opened"), 1)).unwrap();
    let f: Vec<_> = lint(&b)
        .into_iter()
        .filter(|w| w.code == "unused-event")
        .collect();
    assert_eq!(f.len(), 1);
    assert!(f[0].message.contains("'door_opened'"), "{f:?}");
}
