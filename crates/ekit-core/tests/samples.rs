//! The samples (`examples/samples/`, docs/samples.md): a stealth guard and
//! a companion, each in a small scripted level. The test plays each level,
//! judges the sample's rules (the ones its `.checks` file states for the
//! Workbench) in Rust, pins the session's digest, and re-reads the
//! committed replay.
//!
//! After a deliberate change to a sample's brain or level, rewrite its
//! replay and digest:
//!
//! ```text
//! EKT_WRITE_GOLDEN=1 cargo test -p ekit-core --test samples -- --nocapture
//! ```

use std::path::PathBuf;

use ekit_core::lint::lint;
use ekit_core::perception::OUTPUT_NAMES;
use ekit_core::{decisions_digest, Decision, ObservationAdapter, ReplayFile};

#[path = "../../../examples/samples/stealth/level.rs"]
mod stealth;

#[path = "../../../examples/samples/companion/level.rs"]
mod companion;

const STEALTH_DIGEST: u64 = 0x11e9_d7ac_9b6a_10e6;
const COMPANION_DIGEST: u64 = 0x0de7_5ba4_a66b_20b9;

fn sample(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/samples")
        .join(path)
}

fn write_golden() -> bool {
    std::env::var_os("EKT_WRITE_GOLDEN").is_some()
}

fn report(rules: &[(String, bool, u32, Vec<String>)]) -> String {
    rules
        .iter()
        .map(|(n, ok, e, v)| {
            format!(
                "{} {n} ({e} episodes) {}",
                if *ok { "PASS" } else { "FAIL" },
                v.join(", ")
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn the_sample_brains_lint_clean() {
    for (name, text) in [
        ("stealth/guard.brain", stealth::BRAIN),
        ("companion/companion.brain", companion::BRAIN),
    ] {
        let b = ekit_core::Brain::from_text(text).unwrap();
        for w in lint(&b) {
            // The companion decides through the life path on purpose.
            assert!(
                w.code == "life-only" && name.starts_with("companion"),
                "{name}: {}: {}",
                w.code,
                w.message
            );
        }
    }
}

#[test]
fn the_stealth_guards_keep_their_rules_and_their_bits() {
    let s = stealth::play();
    let again = stealth::play();
    assert_eq!(s.digest(), again.digest(), "a second run differs");
    let rules: Vec<_> = stealth::rules(&s)
        .into_iter()
        .map(|r| (r.name.to_owned(), r.passed(), r.episodes, r.violations))
        .collect();
    println!("{}", report(&rules));
    assert!(rules.iter().all(|r| r.1), "{}", report(&rules));
    assert_eq!(rules.len(), 4);

    // Every alert level is visited, by more than one guard for most.
    let b = &s.brain;
    for (m, name) in b.mode_names().iter().enumerate() {
        let guards = (0..stealth::GUARDS)
            .filter(|&g| s.frames.iter().any(|f| f.guards[g].mode == m as u32))
            .count();
        assert!(guards >= 1, "mode {name} never entered");
    }
    // Each mode's verbs say which level a guard is at (the .checks file
    // reads modes through them).
    let legal_of = |m: &str| -> Vec<String> {
        let id = b.mode_id(m).unwrap() as usize;
        let legal = b.modes().modes[id].legal.clone().expect("a legal line");
        let mut v: Vec<String> = (0..legal.len())
            .filter(|&a| legal[a])
            .map(|a| b.action_names()[a].clone())
            .collect();
        v.sort();
        v
    };
    assert_eq!(legal_of("unaware"), ["idle_look", "patrol"]);
    assert_eq!(legal_of("suspicious"), ["investigate", "look_toward"]);
    assert_eq!(legal_of("searching"), ["search"]);
    assert_eq!(legal_of("returning"), ["return_post"]);
    assert!(s.shots > 0, "the alert guards fire at the intruder");

    if write_golden() {
        std::fs::write(
            sample("stealth/stealth.ekreplay"),
            ekit_core::expand_replay(&s.replay).unwrap(),
        )
        .unwrap();
        println!(
            "wrote stealth.ekreplay ({} bytes); set STEALTH_DIGEST = {:#018x}",
            s.replay.len(),
            s.digest()
        );
        return;
    }
    assert_eq!(
        s.digest(),
        STEALTH_DIGEST,
        "this machine plays the stealth sample differently ({:#018x})",
        s.digest()
    );
}

#[test]
fn the_committed_stealth_replay_re_perceives_and_re_decides_bit_for_bit() {
    if write_golden() {
        return;
    }
    let bytes = std::fs::read(sample("stealth/stealth.ekreplay")).expect("stealth.ekreplay");
    // Format 7: perception records and modes.
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 7);
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.records.len(), stealth::PULSES as usize);
    let rep = file.replay().unwrap();
    assert_eq!(
        rep.mismatched_records, 0,
        "record {} row {} re-perceived or re-decided differently",
        rep.first_mismatch_record, rep.first_mismatch_row
    );
    let s = stealth::play();
    let recorded: Vec<Decision> = file.records.iter().flat_map(|r| r.after.clone()).collect();
    assert_eq!(decisions_digest(&recorded), decisions_digest(&s.decisions));
}

#[test]
fn the_companion_keeps_its_rules_and_its_bits() {
    let s = companion::play();
    let again = companion::play();
    assert_eq!(s.digest(), again.digest(), "a second run differs");
    let rules: Vec<_> = companion::rules(&s)
        .into_iter()
        .map(|r| (r.name.to_owned(), r.passed(), r.episodes, r.violations))
        .collect();
    println!("{}", report(&rules));
    assert!(rules.iter().all(|r| r.1), "{}", report(&rules));
    let (mine, all) = companion::last_hits(&s);
    println!("last hits: companion {mine} of {all}; bandages {}", s.heals);
    assert!(all >= 4, "the fights end in kills");
    assert_eq!(s.heals, companion::MEDKITS, "both medkits used");

    let b = &s.brain;
    let v = |n: &str| b.verb_id(n).unwrap();
    // Familiarity: the companion follows, regroups on and heals the player,
    // never the stranger walking by; it never attacks a friendly face.
    let mut stranger_near = 0;
    for f in &s.frames {
        if [v("follow"), v("regroup"), v("heal_player")].contains(&f.verb) {
            assert_eq!(f.target, companion::PLAYER, "pulse {}", f.pulse);
        }
        if f.verb == v("attack") {
            assert!(
                f.target >= companion::ENEMY,
                "pulse {} attacks {}",
                f.pulse,
                f.target
            );
        }
        if (companion::STRANGER_FROM..companion::STRANGER_TO).contains(&f.pulse) {
            stranger_near += 1;
        }
    }
    assert!(stranger_near > 0);
    // Goals: every goal is held at some point; the ambush interrupt puts the
    // companion on weather_ambush and the escort comes back.
    for (g, goal) in b.goals().iter().enumerate() {
        assert!(
            s.frames.iter().any(|f| f.goal == g as u32),
            "goal {} never held",
            goal.name
        );
    }
    let ambush = b.goal_id("weather_ambush").unwrap();
    for f in s.frames.iter().filter(|f| f.interrupt) {
        assert_eq!(f.goal, ambush, "pulse {}", f.pulse);
        assert_eq!(f.verb, v("take_cover"), "pulse {}", f.pulse);
    }

    if write_golden() {
        std::fs::write(
            sample("companion/companion.ekreplay"),
            ekit_core::expand_replay(&s.replay).unwrap(),
        )
        .unwrap();
        println!(
            "wrote companion.ekreplay ({} bytes); set COMPANION_DIGEST = {:#018x}",
            s.replay.len(),
            s.digest()
        );
        return;
    }
    assert_eq!(
        s.digest(),
        COMPANION_DIGEST,
        "this machine plays the companion sample differently ({:#018x})",
        s.digest()
    );
}

#[test]
fn the_committed_companion_replay_re_perceives_bit_for_bit() {
    if write_golden() {
        return;
    }
    let bytes = std::fs::read(sample("companion/companion.ekreplay")).expect("companion.ekreplay");
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 7);
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.records.len(), companion::PULSES as usize);
    let ad = ObservationAdapter::from_text(companion::ADAPTER, &file.brain).unwrap();
    let bind = ekit_core::PerceptionBinding::from_adapter(&file.brain, &ad);
    // Every recorded perceive call, re-run from its recorded memory, gives
    // the feature columns the companion decided on.
    for (i, rec) in file.records.iter().enumerate() {
        assert_eq!(rec.perception.len(), 1);
        let mem = rec.perception[0].rerun().unwrap();
        let out = mem.outputs(0).unwrap();
        for (k, &col) in bind.columns.iter().enumerate() {
            if col != ekit_core::NO_ID {
                assert_eq!(
                    rec.raw[col as usize].to_bits(),
                    out[k].to_bits(),
                    "record {i}: {}",
                    OUTPUT_NAMES[k]
                );
            }
        }
    }
    // The recorded decisions are the ones the life path took here.
    let s = companion::play();
    let recorded: Vec<Decision> = file.records.iter().flat_map(|r| r.after.clone()).collect();
    assert_eq!(decisions_digest(&recorded), decisions_digest(&s.decisions));
    // Replay format 7 has no resident table: re-deciding through the plain
    // path leaves goals and memory out, so some records come out
    // differently (docs/samples.md says so, and the .checks file reads the
    // recorded verb). This fails the day replays carry the table: then the
    // doc and the checks can read the re-decided verb.
    let rep = file.replay().unwrap();
    assert!(rep.mismatched_records > 0);
}
