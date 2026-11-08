//! Brain hash and source maps (brain format 19): the hash ignores what a
//! text editor adds and sees what can change a decision; every action,
//! term, veto and curve keeps its file, line and column through the binary
//! form, under a stable rule id, and reaches the why snapshot.

use ekit_core::brain::{
    rule_id, rule_parts, RULE_ACTION, RULE_CONSIDER, RULE_COOLDOWN, RULE_CURVE, RULE_MIN_COMMIT,
    RULE_TARGET, RULE_TERM,
};
use ekit_core::{Brain, CpuThinker, Decision, NpcCandidates, ThinkArgs, ThinkOut, Why, NO_ID};

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const CONS: &str = include_str!("../../../examples/considerations_soldier.brain");

fn hash(text: &str) -> [u8; 32] {
    Brain::from_text(text).unwrap().brain_hash()
}

/// The 1-based (line, column) of the first line of `text` for which `f`
/// holds.
fn find(text: &str, f: impl Fn(&str) -> bool) -> (u32, u32) {
    for (i, l) in text.lines().enumerate() {
        if f(l.split('#').next().unwrap_or("").trim()) {
            let col = l.chars().take_while(|c| c.is_whitespace()).count() + 1;
            return ((i + 1) as u32, col as u32);
        }
    }
    panic!("no such line");
}

#[test]
fn rule_ids_are_packed_and_round_trip() {
    let id = rule_id(RULE_TERM, 3, 17).unwrap();
    assert_eq!(id, 2 << 28 | 3 << 14 | 17);
    assert_eq!(rule_parts(id), (RULE_TERM, 3, 17));
    assert_eq!(rule_id(0, 0, 0), None);
    assert_eq!(rule_id(8, 0, 0), None);
    assert_eq!(rule_id(RULE_ACTION, 1 << 14, 0), None);
}

#[test]
fn brain_hash_ignores_layout_and_sees_decisions() {
    let base = hash(BRAIN);
    // Comments, blank lines, spacing, indentation: the same hash.
    let edited = format!(
        "# a new header comment\n\n{}",
        BRAIN
            .replace("action flank\n", "action   flank   # moved right\n\n")
            .replace(
                "  feature hp_ratio 0.5\n",
                "\tfeature   hp_ratio  0.5   # tab\n"
            )
    );
    assert_eq!(hash(&edited), base);
    // The order of an action's feature lines does not change its weights.
    let swapped = BRAIN.replace(
        "  feature hp_ratio 0.5\n  feature ammo_ratio 1.0\n",
        "  feature ammo_ratio 1.0\n  feature hp_ratio 0.5\n",
    );
    assert_ne!(swapped, BRAIN);
    assert_eq!(hash(&swapped), base);
    // A weight, a name, the action order: another hash.
    for other in [
        BRAIN.replace("  feature hp_ratio 0.5\n", "  feature hp_ratio 0.25\n"),
        BRAIN.replace("flank", "flanking"),
        BRAIN.replace("switch_cost = 1.5", "switch_cost = 1.25"),
    ] {
        assert_ne!(hash(&other), base);
    }
    // Consider lines multiply in file order: their order is part of it.
    let c = CONS;
    let a = "  consider cover_dist curve points 0:1 3:0.2 6:0      # cover close by: worth it\n";
    let b = "  consider threat_level curve logistic mid=1.0 k=4    # and only under fire\n";
    let flipped = c.replace(&format!("{a}{b}"), &format!("{b}{a}"));
    assert_ne!(flipped, c);
    assert_ne!(hash(&flipped), hash(c));
    // The hash survives the binary form, which keeps the source map.
    let brain = Brain::from_text(BRAIN).unwrap();
    let back = Brain::from_bytes(&brain.to_bytes()).unwrap();
    assert_eq!(back.brain_hash(), base);
    assert_eq!(back.source_map(), brain.source_map());
}

#[test]
fn every_action_term_target_and_veto_has_its_line() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let map = brain.source_map();
    assert_eq!(map.files, vec![String::new()]);
    let flank = brain.verb_id("flank").unwrap();
    let r = map.rule(rule_id(RULE_ACTION, flank, 0).unwrap()).unwrap();
    assert_eq!((r.file, r.line, r.column), {
        let (l, c) = find(BRAIN, |l| l == "action flank");
        (0, l, c)
    });
    // `feature cover_dist 1.5` of flank: after the action line.
    let col = brain.feature_id("cover_dist").unwrap();
    let r = map.rule(rule_id(RULE_TERM, flank, col).unwrap()).unwrap();
    let (al, _) = find(BRAIN, |l| l == "action flank");
    let lines: Vec<&str> = BRAIN.lines().collect();
    assert!(r.line > al);
    assert_eq!(lines[r.line as usize - 1].trim(), "feature cover_dist 1.5");
    assert_eq!(r.column, 3);
    let k = brain.target_feature_id("threat").unwrap();
    let r = map.rule(rule_id(RULE_TARGET, flank, k).unwrap()).unwrap();
    assert_eq!(lines[r.line as usize - 1].trim(), "target threat -1.0");
    // Every rule points at a line of the right kind.
    for r in &map.rules {
        let text = lines[r.line as usize - 1].trim_start();
        let (kind, _, _) = rule_parts(r.id);
        let head = match kind {
            RULE_ACTION => "action",
            RULE_TERM | RULE_CURVE => "feature",
            RULE_TARGET => "target",
            RULE_CONSIDER => "consider",
            RULE_MIN_COMMIT => "min_commit",
            RULE_COOLDOWN => "cooldown",
            _ => unreachable!(),
        };
        assert!(text.starts_with(head), "{text}");
    }
    // Considerations, min_commit and cooldown.
    let timed = BRAIN.replace(
        "action flee\n",
        "action flee\n  min_commit 2\n  cooldown 3\n  consider hp_ratio curve step at=0.1\n",
    );
    let b = Brain::from_text(&timed).unwrap();
    let flee = b.verb_id("flee").unwrap();
    let l: Vec<&str> = timed.lines().collect();
    for (kind, a, want) in [
        (RULE_MIN_COMMIT, flee, "min_commit 2"),
        (RULE_COOLDOWN, flee, "cooldown 3"),
        (RULE_CONSIDER, 0, "consider hp_ratio curve step at=0.1"),
    ] {
        let r = b.source_map().rule(rule_id(kind, a, 0).unwrap()).unwrap();
        assert_eq!(l[r.line as usize - 1].trim(), want);
    }
}

#[test]
fn rule_ids_survive_edits_elsewhere() {
    let a = Brain::from_text(BRAIN).unwrap();
    let edited = BRAIN.replace(
        "action hold_cover\n",
        "# new comment\n\naction hold_cover\n",
    );
    let b = Brain::from_text(&edited).unwrap();
    let ids = |m: &ekit_core::brain::SourceMap| m.rules.iter().map(|r| r.id).collect::<Vec<_>>();
    assert_eq!(ids(a.source_map()), ids(b.source_map()));
    let id = rule_id(RULE_ACTION, 0, 0).unwrap();
    assert_eq!(
        b.source_map().rule(id).unwrap().line,
        a.source_map().rule(id).unwrap().line + 2
    );
}

#[test]
fn an_included_file_is_named_and_its_lines_are_its_own() {
    let dir = std::env::temp_dir().join(format!("ekt-srcmap-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (head, body) = BRAIN.split_at(BRAIN.find("action hold_cover").unwrap());
    std::fs::write(dir.join("base_actions.brain"), body).unwrap();
    std::fs::write(
        dir.join("role.brain"),
        format!("{head}include base_actions.brain\n"),
    )
    .unwrap();
    let b = Brain::load_path(&dir.join("role.brain")).unwrap();
    let map = b.source_map();
    assert_eq!(map.files, vec!["role.brain", "base_actions.brain"]);
    let r = map.rule(rule_id(RULE_ACTION, 0, 0).unwrap()).unwrap();
    assert_eq!((r.file, r.line, r.column), (1, 1, 1));
    // The same rules decide alike: the same hash as the one-file brain.
    assert_eq!(b.brain_hash(), hash(BRAIN));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn why_terms_and_vetoes_carry_their_lines() {
    let text = BRAIN.replace(
        "action flee\n",
        "action flee\n  consider hp_ratio curve step at=0.9\n",
    );
    let brain = Brain::from_text(&text).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let mut th = CpuThinker::new(&brain, 4, 0).unwrap();
    let feats = [0.5f32, 0.5, 2.0, 1.0, 0.2];
    let mut c = NpcCandidates {
        npc_id: 1,
        last_verb_id: NO_ID,
        ..NpcCandidates::default()
    };
    c.legal_count = 4;
    c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
    let npcs = [c];
    let mut d = [Decision::default()];
    let mut why = [Why::default()];
    th.think(
        &brain,
        ThinkArgs::new(&npcs, &feats),
        ThinkOut::new(&mut d).why(&mut why),
    )
    .unwrap();
    let w = &why[0];
    assert!(w.verb_count > 0 && w.term_count > 0);
    for v in &w.verbs[..w.verb_count as usize] {
        let r = brain.source_map().rule(v.rule_id).unwrap();
        assert!(lines[r.line as usize - 1]
            .trim_start()
            .starts_with("action "));
    }
    for t in &w.terms[..w.term_count as usize] {
        assert_ne!(t.rule_id, 0);
        let l = lines[t.span.line as usize - 1];
        assert!(l.trim_start().starts_with("feature "), "{l}");
        assert_eq!(t.span.column, 3);
    }
    // hp 0.5 < 0.9: the consider line vetoes flee.
    let v = &w.vetoes[..w.veto_count as usize];
    assert_eq!(v.len(), 1);
    assert_eq!(
        lines[v[0].span.line as usize - 1].trim(),
        "consider hp_ratio curve step at=0.9"
    );
    assert_eq!(v[0].rule_id, rule_id(RULE_CONSIDER, 0, 0).unwrap());
}
