//! The brain gallery (`gallery/`): every role brain loads with its adapter,
//! lints clean, decides a seeded batch the same way on one and on several
//! threads, and has no dead verbs: over a seeded sweep of inputs every verb
//! wins at least once.
//!
//! A gallery brain is a role a game can take as it is, so this file is the
//! bar a submitted brain has to clear (see `gallery/README.md`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use ekit_core::lint::lint;
use ekit_core::{
    Brain, CpuThinker, Decision, LifeTable, NpcCandidates, ObservationAdapter, MAX_TARGETS, NO_ID,
};

fn gallery_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../gallery")
}

struct Role {
    name: String,
    brain: Brain,
    adapter: ObservationAdapter,
    /// Per adapter field: the feature it feeds, its scale and its bias.
    fields: Vec<(usize, f32, f32)>,
}

impl Role {
    /// Goals or `remember` lines: decided through the life path.
    fn uses_life(&self) -> bool {
        !self.brain.goals().is_empty() || !self.brain.remembers().is_empty()
    }
}

/// Every `gallery/<role>/` with `<role>.brain`, `<role>.adapter` and a README.
fn roles() -> Vec<Role> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(gallery_dir())
        .expect("gallery/")
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.iter()
        .map(|d| {
            let name = d.file_name().unwrap().to_str().unwrap().to_owned();
            let brain_path = d.join(format!("{name}.brain"));
            let brain = Brain::load_path(&brain_path)
                .unwrap_or_else(|e| panic!("{}: {e}", brain_path.display()));
            let adapter_path = d.join(format!("{name}.adapter"));
            let adapter = ObservationAdapter::load_path(&adapter_path, &brain)
                .unwrap_or_else(|e| panic!("{}: {e}", adapter_path.display()));
            assert!(
                d.join("README.md").is_file(),
                "gallery/{name}/README.md is missing"
            );
            let fields = probe(&adapter, brain.feature_count() as usize);
            Role {
                name,
                brain,
                adapter,
                fields,
            }
        })
        .collect()
}

/// Read each field's mapping back from the adapter: which feature, what
/// scale and bias (`feature = raw * scale + bias`).
fn probe(ad: &ObservationAdapter, features: usize) -> Vec<(usize, f32, f32)> {
    let n = ad.num_fields() as usize;
    let mut base = vec![0.0; features];
    ad.adapt_row(&vec![0.0; n], &mut base).unwrap();
    (0..n)
        .map(|i| {
            let mut raw = vec![f32::NAN; n];
            raw[i] = 0.0;
            let mut at0 = vec![0.0; features];
            ad.adapt_row(&raw, &mut at0).unwrap();
            raw[i] = 1.0;
            let mut at1 = vec![0.0; features];
            ad.adapt_row(&raw, &mut at1).unwrap();
            let f = (0..features)
                .find(|&f| at1[f] != at0[f])
                .unwrap_or_else(|| panic!("adapter field {i} has scale 0"));
            (f, at1[f] - at0[f], at0[f])
        })
        .collect()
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

/// How a batch is drawn.
#[derive(Clone, Copy)]
enum Mode {
    /// Every verb legal, no verb history: the brain's own scoring decides.
    Sweep,
    /// Random legal subsets, verb history and verb clock, rows with nothing legal.
    Messy,
}

/// One batch of raw rows and candidates. Every gallery feature is 0..1, so
/// each row draws its features in 0..1 and turns them into the game's raw
/// units through the adapter's mapping.
fn batch(
    role: &Role,
    rng: &mut Rng,
    rows: usize,
    mode: Mode,
    live: &[Decision],
) -> (Vec<f32>, Vec<NpcCandidates>) {
    let b = &role.brain;
    let fields = role.fields.len();
    let verbs = b.action_count();
    let styles = b.style_count();
    let mut raw = Vec::with_capacity(rows * fields);
    let mut cands = Vec::with_capacity(rows);
    #[allow(clippy::needless_range_loop)] // i also numbers the NPC
    for i in 0..rows {
        for &(_, scale, bias) in &role.fields {
            // A tenth of the rows hit the ends of the range exactly.
            let f = match rng.below(20) {
                0 => 0.0,
                1 => 1.0,
                _ => rng.unit(),
            };
            raw.push((f - bias) / scale);
        }
        let mut c = NpcCandidates {
            npc_id: 1000 + i as u32,
            interrupt: u32::from(rng.below(10) == 0),
            style_id: rng.below(styles),
            variety_seed: rng.next() | 1,
            ..NpcCandidates::default()
        };
        let targets = 1 + rng.below(4) as usize;
        for t in 0..targets {
            c.target_ids[t] = 50 + t as u32;
            c.target_scores[t] = rng.unit() * 0.5;
            for k in 0..b.target_feature_names().len() {
                c.target_features[t * ekit_core::MAX_TARGET_FEATURES + k] = rng.unit();
            }
        }
        c.target_mask = (1u32 << targets) - 1;
        c.waypoint_ids[..3].copy_from_slice(&[70, 71, 72]);
        for w in 0..3 {
            c.waypoint_costs[w] = rng.unit() * 4.0;
        }
        c.waypoint_mask = 0b111;
        match mode {
            Mode::Sweep => {
                c.last_verb_id = NO_ID;
                c.prev_verb_id = NO_ID;
                c.legal_count = verbs;
                for v in 0..verbs {
                    c.legal_verbs[v as usize] = v;
                }
            }
            Mode::Messy => {
                c.last_verb_id = live[i].action_id;
                c.verb_age_pulses = rng.below(12);
                c.prev_verb_id = if rng.below(2) == 0 {
                    NO_ID
                } else {
                    rng.below(verbs)
                };
                let mut n = 0;
                if rng.below(25) != 0 {
                    for v in 0..verbs {
                        if rng.below(4) != 0 {
                            c.legal_verbs[n] = v;
                            n += 1;
                        }
                    }
                }
                c.legal_count = n as u32;
            }
        }
        assert!(targets <= MAX_TARGETS);
        cands.push(c);
    }
    (raw, cands)
}

fn no_decisions(n: usize) -> Vec<Decision> {
    vec![
        Decision {
            verb_id: NO_ID,
            action_id: NO_ID,
            target_id: NO_ID,
            waypoint_id: NO_ID,
            score: 0.0,
        };
        n
    ]
}

fn same_bits(a: &[Decision], b: &[Decision]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            (
                x.verb_id,
                x.action_id,
                x.target_id,
                x.waypoint_id,
                x.score.to_bits(),
            ) == (
                y.verb_id,
                y.action_id,
                y.target_id,
                y.waypoint_id,
                y.score.to_bits(),
            )
        })
}

#[test]
fn the_gallery_has_its_roles_and_an_index() {
    let roles = roles();
    assert!(
        (8..=16).contains(&roles.len()),
        "the gallery has {} roles",
        roles.len()
    );
    let index = std::fs::read_to_string(gallery_dir().join("index.md")).expect("gallery/index.md");
    let readme =
        std::fs::read_to_string(gallery_dir().join("README.md")).expect("gallery/README.md");
    assert!(readme.contains("MIT OR Apache-2.0"), "licence note");
    for r in &roles {
        assert!(
            index.contains(&format!("({}/)", r.name)),
            "gallery/index.md has no row linking {}/",
            r.name
        );
        let own = std::fs::read_to_string(gallery_dir().join(&r.name).join("README.md")).unwrap();
        for v in r.brain.action_names() {
            assert!(
                own.contains(v.as_str()),
                "{}/README.md never names verb '{v}'",
                r.name
            );
        }
    }
}

#[test]
fn every_gallery_brain_lints_clean() {
    for r in roles() {
        for w in lint(&r.brain) {
            // `life-only` is the lint's note that goals and memory need the
            // life path; the gallery says which roles need it (index.md).
            assert!(
                w.code == "life-only" && r.uses_life(),
                "{}: {}: {}",
                r.name,
                w.code,
                w.message
            );
        }
        // Supervisor safety: both fallbacks are named, real verbs.
        assert!(
            r.brain.safe_action_id() < r.brain.action_count(),
            "{}",
            r.name
        );
        assert!(
            r.brain.survive_action_id() < r.brain.action_count(),
            "{}",
            r.name
        );
        assert_ne!(
            r.brain.safe_action_id(),
            r.brain.survive_action_id(),
            "{}: safe and survive are the same verb",
            r.name
        );
    }
}

#[test]
fn a_seeded_batch_decides_the_same_on_one_and_four_threads() {
    const ROWS: usize = 1024;
    for r in roles() {
        let mut rng = Rng(0x6a11_e7f0 ^ r.name.len() as u64);
        let mut one = CpuThinker::new(&r.brain, ROWS as u32, 0).unwrap();
        let mut four = CpuThinker::with_threads(&r.brain, ROWS as u32, 0, 4).unwrap();
        let mut live = no_decisions(ROWS);
        for pulse in 0..4u64 {
            let (raw, cands) = batch(&r, &mut rng, ROWS, Mode::Messy, &live);
            let mut a = live.clone();
            let mut b = live.clone();
            let fields = r.fields.len();
            let ra = one
                .think_batch(
                    &r.brain,
                    pulse,
                    Some(&r.adapter),
                    &raw,
                    fields,
                    &cands,
                    &mut a,
                    ROWS as u32,
                )
                .unwrap();
            let rb = four
                .think_batch(
                    &r.brain,
                    pulse,
                    Some(&r.adapter),
                    &raw,
                    fields,
                    &cands,
                    &mut b,
                    ROWS as u32,
                )
                .unwrap();
            assert_eq!(ra.rows_failed, 0, "{}", r.name);
            assert_eq!(
                ra.rows_processed + ra.rows_no_legal,
                ROWS as u32,
                "{}",
                r.name
            );
            assert!(
                ra.rows_no_legal > 0,
                "{}: the batch has rows with nothing legal",
                r.name
            );
            assert_eq!(
                (ra.rows_no_legal, ra.rows_failed),
                (rb.rows_no_legal, rb.rows_failed)
            );
            assert!(
                same_bits(&a, &b),
                "{} pulse {pulse}: threads changed a bit",
                r.name
            );
            live = a;
        }
    }
}

#[test]
fn every_gallery_verb_wins_somewhere_in_a_seeded_sweep() {
    const ROWS: usize = 512;
    const PULSES: u64 = 24;
    let mut report = String::new();
    let mut dead = Vec::new();
    for r in roles() {
        let b = &r.brain;
        let mut rng = Rng(0x5eed_0000 + r.name.len() as u64);
        let mut th = CpuThinker::new(b, ROWS as u32, 0).unwrap();
        let mut life = LifeTable::new(ROWS as u32).unwrap();
        let residents: Vec<u32> = (0..ROWS as u32).collect();
        let events = b.event_names().len() as u32;
        let mut wins: BTreeMap<u32, u32> = BTreeMap::new();
        let mut live = no_decisions(ROWS);
        for pulse in 0..PULSES {
            let (raw, cands) = batch(&r, &mut rng, ROWS, Mode::Sweep, &live);
            let mut out = live.clone();
            let fields = r.fields.len();
            if r.uses_life() {
                if events > 0 {
                    for &res in &residents {
                        if rng.below(3) == 0 {
                            life.push_event(res, rng.below(events)).unwrap();
                        }
                    }
                }
                th.think_batch_life(
                    b,
                    &mut life,
                    &residents,
                    pulse,
                    pulse,
                    Some(&r.adapter),
                    &raw,
                    fields,
                    &cands,
                    &mut out,
                    ROWS as u32,
                )
                .unwrap();
            } else {
                th.think_batch(
                    b,
                    pulse,
                    Some(&r.adapter),
                    &raw,
                    fields,
                    &cands,
                    &mut out,
                    ROWS as u32,
                )
                .unwrap();
            }
            for d in &out {
                *wins.entry(d.action_id).or_default() += 1;
            }
            live = out;
        }
        let names = b.action_names();
        report.push_str(&format!("{}:", r.name));
        for (v, name) in names.iter().enumerate() {
            let n = wins.get(&(v as u32)).copied().unwrap_or(0);
            report.push_str(&format!(" {name}={n}"));
            if n == 0 {
                dead.push(format!("{}/{name}", r.name));
            }
        }
        report.push('\n');
    }
    println!("{report}");
    assert!(
        dead.is_empty(),
        "dead verbs (never won): {dead:?}\n{report}"
    );
}

#[test]
fn gallery_brains_load_from_their_own_folder_only() {
    // A designer copies one folder: no gallery brain may include a file
    // outside its own directory.
    for r in roles() {
        let text = std::fs::read_to_string(
            gallery_dir()
                .join(&r.name)
                .join(format!("{}.brain", r.name)),
        )
        .unwrap();
        for line in text.lines() {
            let l = line.trim();
            if let Some(p) = l.strip_prefix("include ") {
                assert!(
                    !p.contains("..") && !Path::new(p.trim()).is_absolute(),
                    "{}: include {p} leaves the folder",
                    r.name
                );
            }
        }
    }
}
