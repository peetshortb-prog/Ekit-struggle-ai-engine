//! The genre starter brains (`examples/genres/`, guides in `docs/genres/`):
//! every `examples/genres/*.brain` loads with its adapter, lints clean
//! (`life-only` aside, for a brain that uses goals or memory), decides a
//! seeded 60-pulse run, carrying its modes, verb clock and residents like a
//! game, without a failed row, with only legal verbs, the same on one and on
//! several threads, and with every verb chosen at least once.
//!
//! `examples/genres/pending/` holds brains for the squad, routine and life
//! calls (squad tokens, schedules and needs, the planner). The plain run
//! below does not read those lines, so they are loaded and linted only: the
//! one note lint gives each names the call that reads them.

use std::path::{Path, PathBuf};

use ekit_core::lint::lint;
use ekit_core::{
    Brain, CpuThinker, Decision, LifeTable, ModeState, NpcCandidates, ObservationAdapter, NO_ID,
};

fn genres_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/genres")
}

fn docs_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/genres")
}

/// `*.brain` files directly in `dir`, sorted.
fn brains_in(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "brain"))
        .collect();
    v.sort();
    v
}

/// Integer LCG: the same numbers on every machine.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 23) as f32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

/// One pulse's features (drawn in each feature's declared range, 0..1 when
/// none) and candidates (every verb legal, so the brain and its modes
/// decide; the verb clock and mode carried from the last pulse).
#[allow(clippy::too_many_arguments)]
fn pulse_rows(
    b: &Brain,
    rng: &mut Rng,
    rows: usize,
    live: &[Decision],
    ages: &[u32],
    prevs: &[u32],
    modes: &[ModeState],
) -> (Vec<f32>, Vec<NpcCandidates>) {
    let nf = b.feature_count() as usize;
    let verbs = b.action_count();
    let mut feats = Vec::with_capacity(rows * nf);
    let mut cands = Vec::with_capacity(rows);
    for i in 0..rows {
        for f in 0..nf {
            let (lo, hi) = b.feature_range(f).unwrap_or((0.0, 1.0));
            let u = match rng.below(10) {
                0 => 0.0,
                1 => 1.0,
                _ => rng.unit(),
            };
            feats.push(lo + (hi - lo) * u);
        }
        let mut c = NpcCandidates {
            npc_id: 1000 + i as u32,
            interrupt: u32::from(rng.below(12) == 0),
            style_id: rng.below(b.style_count()),
            variety_seed: rng.next() | 1,
            trace_sample: 1,
            last_verb_id: live[i].action_id,
            verb_age_pulses: ages[i],
            prev_verb_id: prevs[i],
            mode_id: modes[i].mode_id,
            mode_age_pulses: modes[i].mode_age_pulses,
            ..NpcCandidates::default()
        };
        let targets = 1 + rng.below(3) as usize;
        for t in 0..targets {
            c.target_ids[t] = 50 + t as u32;
            c.target_scores[t] = rng.unit() * 0.2;
            for k in 0..b.target_feature_names().len() {
                c.target_features[t * 4 + k] = rng.unit();
            }
        }
        c.target_mask = (1u32 << targets) - 1;
        c.waypoint_ids[..2].copy_from_slice(&[70, 71]);
        c.waypoint_costs[0] = rng.unit();
        c.waypoint_costs[1] = rng.unit();
        c.waypoint_mask = 0b11;
        c.legal_count = verbs;
        for v in 0..verbs {
            c.legal_verbs[v as usize] = v;
        }
        cands.push(c);
    }
    (feats, cands)
}

/// Decide `pulses` pulses of `rows` NPCs with `threads` threads; returns
/// every pulse's decisions and how often each verb was chosen.
fn run(b: &Brain, name: &str, rows: usize, pulses: u64, threads: u32) -> (Vec<Decision>, Vec<u32>) {
    let uses_life = !b.goals().is_empty() || !b.remembers().is_empty();
    let mut th = CpuThinker::with_threads(b, rows as u32, rows as u32, threads).unwrap();
    let mut life = LifeTable::new(rows as u32).unwrap();
    let residents: Vec<u32> = (0..rows as u32).collect();
    let events = b.event_names().len() as u32;
    let mut rng = Rng(0x6765_6e72_6573 ^ name.len() as u64);
    let none = Decision {
        verb_id: NO_ID,
        action_id: NO_ID,
        target_id: NO_ID,
        waypoint_id: NO_ID,
        score: 0.0,
    };
    let mut live = vec![none; rows];
    let mut ages = vec![0u32; rows];
    let mut prevs = vec![NO_ID; rows];
    let mut modes = vec![ModeState::default(); rows];
    let mut chosen = vec![0u32; b.action_count() as usize];
    let mut all = Vec::new();
    for p in 0..pulses {
        let (feats, cands) = pulse_rows(b, &mut rng, rows, &live, &ages, &prevs, &modes);
        if events > 0 && rng.below(3) == 0 {
            life.push_event(rng.below(rows as u32), rng.below(events))
                .unwrap();
        }
        let mut out = live.clone();
        let nf = b.feature_count() as usize;
        let report = if uses_life {
            th.think_batch_life(
                b,
                &mut life,
                &residents,
                p,
                p,
                None,
                &feats,
                nf,
                &cands,
                &mut out,
                rows as u32,
            )
        } else {
            th.think_batch(b, p, None, &feats, nf, &cands, &mut out, rows as u32)
        }
        .unwrap_or_else(|e| panic!("{name}: pulse {p}: {e}"));
        assert_eq!(report.rows_failed, 0, "{name}: pulse {p}: failed rows");
        assert_eq!(
            report.rows_no_legal, 0,
            "{name}: pulse {p}: rows with nothing legal"
        );
        if b.modes().modes.is_empty() {
            modes.iter_mut().for_each(|m| *m = ModeState::default());
        } else {
            modes.copy_from_slice(&th.row_modes()[..rows]);
        }
        for i in 0..rows {
            let a = out[i].action_id;
            assert!(a < b.action_count(), "{name}: pulse {p} row {i}: no verb");
            if !b.modes().modes.is_empty() {
                let md = &b.modes().modes[modes[i].mode_id as usize];
                assert!(
                    md.allows(a as usize),
                    "{name}: pulse {p} row {i}: '{}' is not legal in mode {}",
                    b.action_names()[a as usize],
                    md.name
                );
            }
            chosen[a as usize] += 1;
            if a == live[i].action_id {
                ages[i] += 1;
            } else {
                prevs[i] = live[i].action_id;
                ages[i] = 0;
            }
        }
        live = out;
        all.extend_from_slice(&live);
    }
    (all, chosen)
}

fn same_bits(a: &[Decision], b: &[Decision]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            (x.action_id, x.target_id, x.waypoint_id, x.score.to_bits())
                == (y.action_id, y.target_id, y.waypoint_id, y.score.to_bits())
        })
}

#[test]
fn every_genre_brain_loads_lints_clean_and_decides() {
    let brains = brains_in(&genres_dir());
    assert!(
        brains.len() >= 7,
        "examples/genres/ has {} brains",
        brains.len()
    );
    for path in &brains {
        let name = path.file_stem().unwrap().to_str().unwrap().to_owned();
        let b = Brain::load_path(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let adapter_path = path.with_extension("adapter");
        ObservationAdapter::load_path(&adapter_path, &b)
            .unwrap_or_else(|e| panic!("{}: {e}", adapter_path.display()));
        let uses_life = !b.goals().is_empty() || !b.remembers().is_empty();
        for w in lint(&b) {
            assert!(
                w.code == "life-only" && uses_life,
                "{name}: lint {}: {}",
                w.code,
                w.message
            );
        }
        // 600 rows: above the 512-row threshold where worker threads split a batch.
        let (one, chosen) = run(&b, &name, 600, 60, 1);
        let (two, _) = run(&b, &name, 600, 60, 2);
        assert!(same_bits(&one, &two), "{name}: threads changed a decision");
        let never: Vec<&str> = b
            .action_names()
            .iter()
            .zip(&chosen)
            .filter(|(_, &n)| n == 0)
            .map(|(v, _)| v.as_str())
            .collect();
        assert!(never.is_empty(), "{name}: verbs never chosen: {never:?}");
    }
}

#[test]
fn every_pending_brain_loads_and_lints_with_only_its_call_note() {
    let brains = brains_in(&genres_dir().join("pending"));
    assert!(brains.len() >= 3, "examples/genres/pending/");
    for path in &brains {
        let b = Brain::load_path(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        for w in lint(&b) {
            assert!(
                ["squad-only", "routine-only", "life-only"].contains(&w.code),
                "{}: lint {}: {}",
                path.display(),
                w.code,
                w.message
            );
        }
    }
}

/// Each guide carries its starter brains verbatim, so the text a reader
/// copies is the file this test loads.
#[test]
fn every_genre_brain_is_in_its_guide() {
    let mut files = brains_in(&genres_dir());
    files.extend(brains_in(&genres_dir().join("pending")));
    assert!(
        brains_in(&genres_dir().join("pending")).len() >= 3,
        "examples/genres/pending/"
    );
    let index =
        std::fs::read_to_string(docs_dir().join("README.md")).expect("docs/genres/README.md");
    for path in &files {
        let stem = path.file_stem().unwrap().to_str().unwrap();
        // pending/<genre>-<variant>.brain lives in docs/genres/<genre>.md.
        let guide = ["squad-shooter", "colony-life-sim", "companions"]
            .into_iter()
            .find(|g| stem.starts_with(g) && stem != *g)
            .unwrap_or(stem);
        let doc = std::fs::read_to_string(docs_dir().join(format!("{guide}.md")))
            .unwrap_or_else(|e| panic!("docs/genres/{guide}.md: {e}"))
            .replace("\r\n", "\n");
        // A Windows checkout may hand back CRLF for one file and LF for the
        // other; "verbatim" means the same lines, not the same line endings.
        let text = std::fs::read_to_string(path).unwrap().replace("\r\n", "\n");
        assert!(
            doc.contains(text.trim_end()),
            "docs/genres/{guide}.md does not carry {} verbatim",
            path.display()
        );
        assert!(
            index.contains(&format!("({guide}.md)")),
            "README.md links {guide}.md"
        );
    }
}
