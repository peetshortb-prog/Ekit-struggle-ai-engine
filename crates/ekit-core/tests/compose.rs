//! Brain composition: `include`, `const`, `override action`.

use std::path::{Path, PathBuf};

use ekit_core::error::CoreError;
use ekit_core::Brain;

fn examples() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples")
}

fn line_msg(e: CoreError) -> (usize, String) {
    match e {
        CoreError::FileSyntax { line, msg, .. } => (line, msg),
        other => panic!("expected a line-numbered error, got {other:?}"),
    }
}

/// A fresh folder for a test's files.
fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ekit-compose-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn a_sniper_is_the_rifleman_with_three_actions_changed() {
    let base = Brain::load_path(&examples().join("sample_role.brain")).unwrap();
    let sniper = Brain::load_path(&examples().join("roles/sniper.brain")).unwrap();
    assert_eq!(sniper.action_names(), base.action_names());
    assert_eq!(sniper.goals().len(), base.goals().len());
    let flank = sniper.verb_id("flank").unwrap() as usize;
    let hold = sniper.verb_id("hold_cover").unwrap() as usize;
    let cover = sniper
        .feature_names()
        .iter()
        .position(|f| f == "cover_dist")
        .unwrap();
    let a = sniper.action_count() as usize;
    let w = sniper.layer_weights(0).unwrap();
    assert_eq!(w[cover * a + flank], 3.0, "override replaced the weight");
    assert_eq!(sniper.layer_bias(0).unwrap()[hold], 1.5);
    assert_eq!(sniper.min_commit(flank), 4, "const PATIENCE");
    assert_eq!(sniper.keep_bonus(hold), 1.0);
    // Lines it did not touch are the base's.
    let flee = sniper.verb_id("flee").unwrap() as usize;
    let wb = base.layer_weights(0).unwrap();
    for k in 0..sniper.input_count() as usize {
        assert_eq!(w[k * a + flee], wb[k * a + flee]);
    }
    // The composed brain prints as one plain file and reads back the same.
    assert_eq!(
        Brain::from_text(&sniper.to_text().unwrap()).unwrap(),
        sniper
    );
}

#[test]
fn const_and_override_work_without_a_file_but_include_needs_one() {
    let base = std::fs::read_to_string(examples().join("sample_role.brain")).unwrap();
    let text = format!("const W = 2.5\n{base}\noverride action flee\n  feature threat_level $W\n");
    let b = Brain::from_text(&text).unwrap();
    let flee = b.verb_id("flee").unwrap() as usize;
    let threat = b
        .feature_names()
        .iter()
        .position(|f| f == "threat_level")
        .unwrap();
    assert_eq!(
        b.layer_weights(0).unwrap()[threat * b.action_count() as usize + flee],
        2.5
    );

    let (line, msg) = line_msg(Brain::from_text("include base.brain\n").unwrap_err());
    assert_eq!(line, 1);
    assert!(msg.contains("needs a brain file on disk"), "{msg}");
    let (_, msg) =
        line_msg(Brain::from_text(&format!("{base}\n  feature hp_ratio $NOPE\n")).unwrap_err());
    assert!(msg.contains("unknown const '$NOPE'"), "{msg}");
    let (_, msg) = line_msg(
        Brain::from_text(&format!("{base}\noverride action dance\n  bias 1\n")).unwrap_err(),
    );
    assert!(msg.contains("override of unknown action 'dance'"), "{msg}");
}

#[test]
fn an_error_in_an_included_file_names_that_file_and_line() {
    let d = scratch("errors");
    let base = std::fs::read_to_string(examples().join("sample_role.brain")).unwrap();
    let broken = base.replacen("  feature hp_ratio 1.0\n", "  feature hp_ratoi 1.0\n", 1);
    let bad_line = broken.lines().position(|l| l.contains("hp_ratoi")).unwrap() + 1;
    std::fs::write(d.join("base.brain"), broken).unwrap();
    std::fs::write(d.join("role.brain"), "# a role\ninclude base.brain\n").unwrap();
    let (line, msg) = line_msg(Brain::load_path(&d.join("role.brain")).unwrap_err());
    assert_eq!(line, 2, "points at the include line of the top file");
    assert!(
        msg.starts_with(&format!("base.brain line {bad_line}:")),
        "{msg}"
    );
    assert!(msg.contains("hp_ratoi"), "{msg}");

    // A file that includes itself (through another) is refused.
    std::fs::write(d.join("a.brain"), "include b.brain\n").unwrap();
    std::fs::write(d.join("b.brain"), "include a.brain\n").unwrap();
    let (_, msg) = line_msg(Brain::load_path(&d.join("a.brain")).unwrap_err());
    assert!(msg.contains("includes itself"), "{msg}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_file_error_keeps_the_path_and_the_io_error_kind() {
    let d = scratch("file_errors");
    let missing = d.join("missing.brain");
    match Brain::load_path(&missing).unwrap_err() {
        CoreError::File {
            path, kind, what, ..
        } => {
            assert_eq!(path, missing);
            assert_eq!(kind, std::io::ErrorKind::NotFound);
            assert_eq!(what, "brain file");
        }
        other => panic!("expected a file error, got {other:?}"),
    }
    // A folder (InvalidInput where it opens, PermissionDenied on Windows).
    let e = Brain::load_path(&d).unwrap_err();
    assert!(matches!(&e, CoreError::File { .. }), "{e:?}");
    assert!(e.to_string().contains("file_errors"), "{e}");
    let e = ekit_core::replay_file(&d.join("missing.ekreplay")).unwrap_err();
    assert!(
        matches!(
            &e,
            CoreError::File {
                kind: std::io::ErrorKind::NotFound,
                ..
            }
        ),
        "{e:?}"
    );
}
