//! Brain hash and source maps (brain format 19): the hash ignores what a
//! text editor adds and sees what can change a decision; every action,
//! term, veto and curve keeps its file, line and column through the binary
//! form, under a stable rule id, and reaches the why snapshot.

use ekit_core::brain::{
    rule_id, rule_parts, style_rule_id, RULE_ACTION, RULE_CONSIDER, RULE_COOLDOWN, RULE_CURVE,
    RULE_MIN_COMMIT, RULE_STYLE, RULE_TARGET, RULE_TERM, STYLE_SLOT_BIAS, STYLE_SLOT_TARGET,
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
    assert_eq!(rule_id(9, 0, 0), None);
    assert_eq!(rule_id(RULE_ACTION, 1 << 14, 0), None);
    // Style lines: style 1 to 7, `action << 13 | slot`.
    let id = style_rule_id(2, 5, 17).unwrap();
    assert_eq!(id, 8 << 28 | 2 << 25 | 5 << 13 | 17);
    assert_eq!(rule_parts(id), (RULE_STYLE, 2, 5 << 13 | 17));
    assert_eq!(rule_id(RULE_STYLE, 2, 5 << 13 | 17), Some(id));
    assert_eq!(style_rule_id(0, 0, 0), None);
    assert_eq!(style_rule_id(8, 0, 0), None);
    assert_eq!(style_rule_id(1, 1 << 12, 0), None);
    assert_eq!(style_rule_id(1, 0, 1 << 13), None);
}

#[test]
fn style_block_lines_have_their_own_rule_ids() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let lines: Vec<&str> = BRAIN.lines().collect();
    let st = brain.style_id("aggressive").unwrap();
    let advance = brain.verb_id("advance").unwrap();
    let flank = brain.verb_id("flank").unwrap();
    let hold = brain.verb_id("hold_cover").unwrap();
    let threat = brain.feature_id("threat_level").unwrap();
    let k = brain.target_feature_id("threat").unwrap();
    let (style_line, _) = find(BRAIN, |l| l == "style aggressive");
    for (a, slot, want) in [
        (advance, threat, "advance feature threat_level 0.5"),
        (advance, STYLE_SLOT_BIAS, "advance bias 1.0"),
        (flank, STYLE_SLOT_TARGET + k, "flank target threat -0.2"),
        (hold, STYLE_SLOT_BIAS, "hold_cover bias -0.5"),
    ] {
        let id = style_rule_id(st, a, slot).unwrap();
        let r = brain.source_map().rule(id).unwrap();
        assert_eq!(lines[r.line as usize - 1].trim(), want);
        assert!(r.line > style_line);
        assert_eq!(r.column, 3);
    }
    // The default style has no style lines; the binary form keeps them.
    assert_eq!(brain.source_map().style_span(0, advance, threat), (0, 0, 0));
    let back = Brain::from_bytes(&brain.to_bytes()).unwrap();
    assert_eq!(back.source_map(), brain.source_map());
}

#[test]
fn a_rule_id_resolves_only_against_the_brain_hash_it_came_from() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let id = rule_id(RULE_ACTION, 1, 0).unwrap();
    let h = brain.brain_hash();
    assert_eq!(
        brain.rule_for_hash(&h, id),
        brain.source_map().rule(id).copied()
    );
    assert!(brain.rule_for_hash(&h, id).is_some());
    // Another brain (an action inserted first): the same id names another
    // action, so a tool holding the old hash gets nothing.
    let other = Brain::from_text(&BRAIN.replace(
        "action hold_cover\n",
        "action wait\n  bias 0.1\n\naction hold_cover\n",
    ))
    .unwrap();
    assert!(other.source_map().rule(id).is_some());
    assert_eq!(other.rule_for_hash(&h, id), None);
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
            RULE_STYLE => {
                let (_, _, b) = rule_parts(r.id);
                brain.action_names()[(b >> 13) as usize].as_str()
            }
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

#[test]
fn a_row_in_a_style_gets_the_style_line_of_the_weight_it_set() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let lines: Vec<&str> = BRAIN.lines().collect();
    let advance = brain.verb_id("advance").unwrap();
    let threat = brain.feature_id("threat_level").unwrap();
    // hp, ammo, cover, threat, goal_progress: threat dominates advance.
    let feats = [0.1f32, 0.1, 0.5, 4.0, 0.0];
    let term_line = |style: u32| {
        let mut th = CpuThinker::new(&brain, 4, 0).unwrap();
        let mut c = NpcCandidates {
            npc_id: 1,
            last_verb_id: NO_ID,
            style_id: style,
            ..NpcCandidates::default()
        };
        c.legal_count = 1;
        c.legal_verbs[0] = advance;
        let npcs = [c];
        let mut d = [Decision::default()];
        let mut why = [Why::default()];
        th.think(
            &brain,
            ThinkArgs::new(&npcs, &feats),
            ThinkOut::new(&mut d).why(&mut why),
        )
        .unwrap();
        let w = why[0];
        assert_eq!(w.style_id, style);
        let t = w.terms[..w.term_count as usize]
            .iter()
            .find(|t| t.action_id == advance && t.input == threat)
            .copied()
            .unwrap();
        (t.rule_id, lines[t.span.line as usize - 1].trim())
    };
    let st = brain.style_id("aggressive").unwrap();
    let (id, line) = term_line(st);
    assert_eq!(line, "advance feature threat_level 0.5");
    assert_eq!(id, style_rule_id(st, advance, threat).unwrap());
    let (id, line) = term_line(0);
    assert_eq!(line, "feature threat_level -1.0");
    assert_eq!(id, rule_id(RULE_TERM, advance, threat).unwrap());
}
