//! The conformance vector generator: builds every vector of
//! `conformance/vectors` and decides its expected outputs with the reference
//! engine (`ekit-core`, called directly, not through the C ABI).
//!
//! Run by the conformance test (`tests/conformance.rs`): it checks the
//! committed files are exactly what this produces, and rewrites them with
//! `EKT_WRITE_CONFORMANCE=1`. Every input is built from exact `f32`
//! literals and integer arithmetic, so the output is the same on every
//! platform (the test runs on Linux, macOS and Windows).

#![allow(dead_code)]

use std::path::Path;

use ekit_core::brain::{BRAIN_FORMAT_VERSION, BRAIN_MAX_ABI_VERSION};
use ekit_core::dmath::{self, DECISION_MATH_VERSION};
use ekit_core::replay::REPLAY_FORMAT_VERSION;
use ekit_core::{
    Brain, Candidate, CandidateRun, CoreError, CpuThinker, CurveKind, Decision, Inputs, LifeTable,
    MemoryConfig, MemoryTable, ModeState, NoiseEvent, NpcCandidates, ObservationAdapter,
    PerceiveInput, PerceiveTarget, PerceptionBinding, ReplayFile, ReplayLog, SearchWaypoint,
    ThinkArgs, ThinkOut, ThinkReport, NO_ID,
};

use super::json::{bytes_hex, f32_hex, Json};
use super::suite::{
    binding_json, cand_json, dec_json, floats_json, info_json, memory_config_json,
    memory_view_json, mode_json, noise_json, perceive_input_json, replay_report_json, report_json,
    scratch_dir, stimulus_json, trace_json, u64_hex, waypoint_json, SUITE_NAME, SUITE_VERSION,
};

const SAMPLE_BRAIN: &str = include_str!("../../../../examples/sample_role.brain");
const SAMPLE_ADAPTER: &str = include_str!("../../../../examples/sample_role.adapter");

/// The C status a core error maps to (`ekit-ffi`'s `map_err`).
fn status_of(e: &CoreError) -> u32 {
    match e {
        CoreError::InvalidShape(_)
        | CoreError::ShapeMismatch(_)
        | CoreError::LengthMismatch { .. } => 3,
        CoreError::CapacityExceeded(_) => 4,
        CoreError::StaleState { .. } => 14,
        _ => 2,
    }
}

/// Where a vector's brain comes from.
#[derive(Clone)]
enum Src {
    Text(String),
    Binary(Vec<u8>),
    /// Files on disk (for `include`), and the one to load.
    Files(Vec<(String, String)>, String),
}

impl Src {
    fn load(&self) -> Result<Brain, CoreError> {
        match self {
            Src::Text(t) => Brain::from_text(t),
            Src::Binary(b) => Brain::from_bytes(b),
            Src::Files(files, main) => {
                let dir = scratch_dir("gen");
                for (n, t) in files {
                    let p = dir.join(n);
                    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                    std::fs::write(p, t).unwrap();
                }
                let b = Brain::load_path(&dir.join(main));
                let _ = std::fs::remove_dir_all(&dir);
                b
            }
        }
    }

    fn json(&self) -> Json {
        match self {
            Src::Text(t) => Json::obj().with("text", t.as_str()),
            Src::Binary(b) => Json::obj().with("binary_hex", bytes_hex(b)),
            Src::Files(files, main) => {
                let mut f = Json::obj();
                for (n, t) in files {
                    f.set(n, t.as_str());
                }
                Json::obj().with("files", f).with("main", main.as_str())
            }
        }
    }
}

/// One think call's inputs.
#[derive(Clone)]
struct Call {
    sv: u64,
    stride: usize,
    rows: Vec<f32>,
    cands: Vec<NpcCandidates>,
    before: Vec<Decision>,
}

fn none_dec() -> Decision {
    Decision {
        verb_id: NO_ID,
        action_id: NO_ID,
        target_id: NO_ID,
        waypoint_id: NO_ID,
        score: 0.0,
    }
}

/// A traced candidate row for `npc` with `legal` verbs.
fn cand(npc: u32, legal: &[u32]) -> NpcCandidates {
    let mut c = NpcCandidates {
        npc_id: npc,
        trace_sample: 1,
        legal_count: legal.len() as u32,
        ..NpcCandidates::default()
    };
    c.legal_verbs[..legal.len()].copy_from_slice(legal);
    c
}

/// A call of `rows` (flat) with `cands`, every row starting from no decision.
fn call(sv: u64, stride: usize, rows: Vec<f32>, cands: Vec<NpcCandidates>) -> Call {
    let n = cands.len();
    Call {
        sv,
        stride,
        rows,
        cands,
        before: vec![none_dec(); n],
    }
}

/// The deterministic LCG every generated battle uses: `[0, 1)` in steps of
/// `2^-24`, exact on every platform.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as u32) as f32 / (1u32 << 24) as f32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) % u64::from(n)) as u32
    }
}

/// Everything the generator writes: `(path under conformance/, bytes)`.
pub struct Out {
    pub files: Vec<(String, Vec<u8>)>,
    entries: Vec<Json>,
}

impl Out {
    fn put(&mut self, kind: &str, id: &str, v: Json) {
        let path = format!("vectors/{id}.json");
        let covers = v.get("covers").cloned().unwrap_or(Json::Arr(Vec::new()));
        self.entries.push(
            Json::obj()
                .with("id", id)
                .with("kind", kind)
                .with("file", path.as_str())
                .with("covers", covers),
        );
        self.files.push((path, v.pretty().into_bytes()));
    }
}

fn head(id: &str, kind: &str, desc: &str, covers: &[&str]) -> Json {
    Json::obj()
        .with("suite", SUITE_NAME)
        .with("suite_version", SUITE_VERSION)
        .with("id", id)
        .with("kind", kind)
        .with("description", desc)
        .with(
            "covers",
            Json::Arr(covers.iter().map(|&c| Json::from(c)).collect()),
        )
}

/// Decide `calls` with the reference engine and write a `think` vector.
fn think(
    out: &mut Out,
    id: &str,
    desc: &str,
    covers: &[&str],
    src: Src,
    adapter: Option<&str>,
    calls: Vec<Call>,
) {
    let max_batch = calls
        .iter()
        .map(|c| c.cands.len())
        .max()
        .unwrap_or(1)
        .max(1) as u32;
    think_with(out, id, desc, covers, src, adapter, calls, max_batch);
}

/// [`think`] with the thinker's `max_batch` given.
#[allow(clippy::too_many_arguments)]
fn think_with(
    out: &mut Out,
    id: &str,
    desc: &str,
    covers: &[&str],
    src: Src,
    adapter: Option<&str>,
    calls: Vec<Call>,
    max_batch: u32,
) {
    let brain = src
        .load()
        .unwrap_or_else(|e| panic!("{id}: brain does not load: {e}"));
    let ad = adapter.map(|t| {
        ObservationAdapter::from_text(t, &brain)
            .unwrap_or_else(|e| panic!("{id}: adapter does not load: {e}"))
    });
    let mut th = CpuThinker::new(&brain, max_batch, max_batch).unwrap();
    let mut cj = Vec::new();
    for c in &calls {
        let mut dec = c.before.clone();
        let res = th.think_batch(
            &brain,
            c.sv,
            ad.as_ref(),
            &c.rows,
            c.stride,
            &c.cands,
            &mut dec,
            c.cands.len() as u32,
        );
        let modes = brain.has_modes().then(|| th.row_modes().to_vec());
        cj.push(call_json(c, res, &dec, th.traces(), modes.as_deref()));
    }
    let mut v = head(id, "think", desc, covers).with("brain", src.json());
    if let Some(a) = adapter {
        v.set("adapter", a);
    }
    v.set("max_batch", max_batch);
    v.set("calls", Json::Arr(cj));
    out.put("think", id, v);
}

fn call_json(
    c: &Call,
    res: Result<ThinkReport, CoreError>,
    dec: &[Decision],
    traces: &[ekit_core::TraceEntry],
    modes: Option<&[ModeState]>,
) -> Json {
    let mut e = Json::obj();
    match res {
        Ok(mut r) => {
            r.measured_cpu_ns = 0;
            e.set("status", 0u32);
            e.set("decisions", Json::Arr(dec.iter().map(dec_json).collect()));
            if let Some(m) = modes {
                e.set("modes", Json::Arr(m.iter().map(mode_json).collect()));
            }
            e.set("report", report_json(&r));
            e.set("traces", Json::Arr(traces.iter().map(trace_json).collect()));
        }
        Err(err) => {
            e.set("status", status_of(&err));
            e.set("reference_error", err.to_string());
        }
    }
    Json::obj()
        .with("state_version", c.sv)
        .with("row_stride", c.stride)
        .with("rows", floats_json(&c.rows))
        .with(
            "candidates",
            Json::Arr(c.cands.iter().map(cand_json).collect()),
        )
        .with("before", Json::Arr(c.before.iter().map(dec_json).collect()))
        .with("expect", e)
}

/// A battle of `pulses` calls where each call starts from the last one's
/// decisions and the game keeps the verb clock (`last_verb_id`,
/// `verb_age_pulses`, `prev_verb_id`), as a game would.
fn battle(
    brain: &Brain,
    ad: Option<&ObservationAdapter>,
    pulses: u64,
    rows: usize,
    mut make: impl FnMut(u64, usize) -> (Vec<f32>, NpcCandidates),
) -> Vec<Call> {
    let stride = ad.map_or(brain.feature_count() as usize, |a| a.num_fields() as usize);
    let mut th = CpuThinker::new(brain, rows as u32, 0).unwrap();
    let mut live = vec![none_dec(); rows];
    let mut age = vec![0u32; rows];
    let mut prev = vec![NO_ID; rows];
    let mut modes = vec![ModeState::default(); rows];
    let mut calls = Vec::new();
    for p in 0..pulses {
        let mut raw = Vec::new();
        let mut cands = Vec::new();
        for i in 0..rows {
            let (r, mut c) = make(p, i);
            raw.extend_from_slice(&r);
            c.last_verb_id = live[i].action_id;
            c.verb_age_pulses = age[i];
            c.prev_verb_id = prev[i];
            if brain.has_modes() {
                // The game sends back each NPC's mode, as it does its verb.
                c.mode_id = modes[i].mode_id;
                c.mode_age_pulses = modes[i].mode_age_pulses;
            }
            cands.push(c);
        }
        let c = Call {
            sv: 100 + p,
            stride,
            rows: raw,
            cands,
            before: live.clone(),
        };
        let mut fresh = live.clone();
        let _ = th.think_batch(
            brain,
            c.sv,
            ad,
            &c.rows,
            c.stride,
            &c.cands,
            &mut fresh,
            rows as u32,
        );
        if brain.has_modes() {
            modes.copy_from_slice(th.row_modes());
        }
        for i in 0..rows {
            if fresh[i].action_id != live[i].action_id {
                prev[i] = live[i].action_id;
                age[i] = 0;
            } else {
                age[i] += 1;
            }
        }
        live = fresh;
        calls.push(c);
    }
    calls
}

/// The sample role with every curve kind, a consider gate, per-verb switch
/// cost, keep bonus, min_commit, cooldown and a target-line curve (the
/// golden battle's brain).
fn curved_sample() -> String {
    SAMPLE_BRAIN
        .replacen(
            "action flee\n  feature hp_ratio -2.0\n  feature threat_level 1.5\n",
            "action flee\n  cooldown 3\n  feature hp_ratio -2.0 curve clamp lo=0.0 hi=0.6\n  feature threat_level 6.0 curve logistic mid=1.6 k=9\n  feature threat_level 0.5\n",
            1,
        )
        .replacen(
            "action flank\n  feature hp_ratio 0.5\n  feature ammo_ratio 1.0\n  feature cover_dist 1.5\n",
            "action flank\n  feature hp_ratio 0.5 curve points 0:0 0.4:0.2 0.7:1 1:1\n  feature ammo_ratio 1.0 curve step at=0.3\n  feature cover_dist 1.5\n",
            1,
        )
        .replacen(
            "  target distance -0.5\n",
            "  target distance -0.5\n  consider ammo_ratio curve points 0:0 0.4:1\n  switch_cost 0.5\n",
            1,
        )
        .replacen(
            "action hold_cover\n  bias 0.5\n",
            "action hold_cover\n  bias 0.5\n  keep_bonus 0.75\n",
            1,
        )
        .replacen(
            "  target threat -1.0\n",
            "  target threat -1.0 curve clamp lo=0.0 hi=2.0\n  min_commit 2\n",
            1,
        )
}

/// A sample-role row from the LCG (5 raw fields, 3 targets, 2 waypoints).
fn sample_row(rng: &mut Rng, p: u64, i: usize, styles: u32) -> (Vec<f32>, NpcCandidates) {
    let hp = (100.0 - p as f32 * 6.0 * rng.next() - i as f32 * 1.1).max(3.0);
    let objective = if i.is_multiple_of(5) {
        f32::NAN
    } else {
        rng.next()
    };
    let raw = vec![
        hp,
        (20.0 - p as f32 * rng.next()).max(0.0),
        rng.next() * 6.0,
        rng.next() * 3.2,
        objective,
    ];
    let legal: &[u32] = if i.is_multiple_of(13) && p.is_multiple_of(4) {
        &[]
    } else if i.is_multiple_of(6) {
        &[0, 1, 2]
    } else {
        &[0, 1, 2, 3]
    };
    let mut c = cand(500 + i as u32, legal);
    c.interrupt = u32::from(rng.next() < 0.1);
    c.style_id = u32::from(i % 3 == 1) * styles;
    c.target_mask = 0b111;
    c.waypoint_mask = 0b11;
    c.target_ids[..3].copy_from_slice(&[11, 12, 13]);
    for t in 0..3 {
        c.target_scores[t] = rng.next();
        c.target_features[t * 4] = 1.0 + rng.next() * 9.0;
        c.target_features[t * 4 + 1] = rng.next() * 3.0;
    }
    c.waypoint_ids[..2].copy_from_slice(&[70, 71]);
    c.waypoint_costs[0] = 2.0 + rng.next();
    c.waypoint_costs[1] = 1.0 + rng.next() * 3.0;
    (raw, c)
}

/// A small utility brain with direct features `a, b, c`; `extra` goes
/// after the settings, `body` replaces the default actions.
fn base(settings: &str, body: &str) -> String {
    format!(
        "brain_version = 1\nschema_version = 1\nmin_format = 13\nconfidence_threshold = 0.0\nsafe_action = hold\nsurvive_action = flee\nfeatures = a, b, c\n{settings}\n{body}"
    )
}

const BODY: &str = "action hold\n  bias 0.25\naction attack\n  feature a 1.0\n  feature b -0.5\naction flee\n  feature c 2.0\n  bias -0.5\n";

/// Rows of direct features `a, b, c`, one candidate per row, all verbs legal.
fn abc_call(sv: u64, rows: &[[f32; 3]], legal: &[u32]) -> Call {
    let flat: Vec<f32> = rows.iter().flatten().copied().collect();
    let cands = (0..rows.len()).map(|i| cand(i as u32, legal)).collect();
    call(sv, 3, flat, cands)
}

const ABC_ROWS: [[f32; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.5, 1.0, 0.25],
    [0.75, 0.5, 0.5],
    [2.0, -1.0, 0.125],
    [-1.0, 3.0, 1.0],
    [0.3, 0.6, 0.9],
    [1.5, 1.5, 0.0],
];

/// The whole suite.
pub fn generate() -> Out {
    let mut out = Out {
        files: Vec::new(),
        entries: Vec::new(),
    };
    think_vectors(&mut out);
    level_15_think_vectors(&mut out);
    life_vectors(&mut out);
    reject_vectors(&mut out);
    replay_vectors(&mut out);
    math_vectors(&mut out);
    binary_vectors(&mut out);
    hash_vectors(&mut out);
    perception_vectors(&mut out);
    args_vectors(&mut out);

    let manifest = Json::obj()
        .with("suite", SUITE_NAME)
        .with("suite_version", SUITE_VERSION)
        .with(
            "specs",
            Json::Arr(vec![
                "spec/brain-v1.md".into(),
                "spec/decision-math-v3.md".into(),
                "spec/replay-v7.md".into(),
                "spec/replay-v12.md".into(),
                "spec/replay-v13.md".into(),
                "spec/replay-v14.md".into(),
                "spec/replay-v15.md".into(),
                "spec/perception-v1.md".into(),
                "spec/aihash-v1.md".into(),
            ]),
        )
        .with("decision_math_version", DECISION_MATH_VERSION)
        .with("brain_format_version", BRAIN_FORMAT_VERSION)
        .with("brain_max_min_format", BRAIN_MAX_ABI_VERSION)
        .with("replay_format_version", REPLAY_FORMAT_VERSION)
        .with("aihash_version", 1u32)
        .with("c_abi_version", 1u32)
        .with("vector_count", out.entries.len())
        .with("vectors", Json::Arr(std::mem::take(&mut out.entries)));
    out.files
        .push(("manifest.json".into(), manifest.pretty().into_bytes()));
    out
}

// ------------------------------------------------------------- think

fn think_vectors(out: &mut Out) {
    // --- The sample role, as shipped and with every curve on top.
    for (id, text, desc) in [
        (
            "think/sample-role-battle",
            SAMPLE_BRAIN.to_owned(),
            "The shipped sample role and adapter: a seeded 6-pulse battle of 24 NPCs with styles, interrupts, targets, waypoints and rows with nothing legal.",
        ),
        (
            "think/curved-role-battle",
            curved_sample(),
            "The golden battle's brain (every curve kind, consider, per-verb switch_cost, keep_bonus, min_commit, cooldown, a target-line curve): a seeded 6-pulse battle of 24 NPCs carrying the game's verb clock.",
        ),
    ] {
        let brain = Brain::from_text(&text).unwrap();
        let ad = ObservationAdapter::from_text(SAMPLE_ADAPTER, &brain).unwrap();
        let aggressive = brain.style_id("aggressive").unwrap();
        let mut rng = Rng(0x5eed);
        let calls = battle(&brain, Some(&ad), 6, 24, |p, i| {
            sample_row(&mut rng, p, i, aggressive)
        });
        think(
            out,
            id,
            desc,
            &[
                "brain_version", "schema_version", "min_format", "waypoint_slots",
                "confidence_threshold", "switch_cost", "safe_action", "survive_action",
                "goal_weight", "plan_bonus", "interrupt_goal", "features", "target_features",
                "styles", "interrupt_style", "action", "bias", "feature", "target", "goal",
                "advance", "plan", "complete_at", "deadline", "style", "adapter map",
                "adapter default", "curve clamp", "curve step", "curve logistic", "curve points",
                "consider", "keep_bonus", "action switch_cost", "min_commit", "cooldown",
                "target curve", "interrupt", "no legal verb", "kept decision",
            ],
            Src::Text(text.clone()),
            Some(SAMPLE_ADAPTER),
            calls,
        );
    }

    // --- Plain utility scoring with direct features.
    think(
        out,
        "think/utility-direct-features",
        "Score = bias + sum(feature * weight); direct features (no adapter); every verb legal.",
        &["action", "bias", "feature", "direct features"],
        Src::Text(base("", BODY)),
        None,
        vec![abc_call(1, &ABC_ROWS, &[0, 1, 2])],
    );
    think(
        out,
        "think/utility-partial-legal-list",
        "Legal lists in any order, a subset, and a verb listed twice (verb_id is its first position).",
        &["legal list", "verb_id"],
        Src::Text(base("", BODY)),
        None,
        {
            let mut c = abc_call(2, &ABC_ROWS[..4], &[2, 0]);
            c.cands[1] = cand(1, &[1]);
            c.cands[2] = cand(2, &[1, 2, 1]);
            c.cands[3] = cand(3, &[2, 1, 0]);
            vec![c]
        },
    );

    // --- Adapter.
    let ad_text = "schema_version = 1\nmap f_a -> a scale=2.0 bias=0.5 default=1.0\nmap f_c -> c scale=-1.0\n";
    think(
        out,
        "think/adapter-scale-bias-default",
        "map <field> -> <feature> scale= bias= default=: raw * scale + bias; NaN takes the default; an unmapped feature reads 0; +-inf, an overflowing scaled value and a row past the end of the buffer fail their row only.",
        &["adapter map", "adapter scale", "adapter bias", "adapter default", "failed row"],
        Src::Text(base("", BODY)),
        Some(ad_text),
        vec![{
            let rows = vec![
                0.25, 0.5, // normal
                f32::NAN, 0.25, // default for a
                1.0, f32::NAN, // default 0 for c
                f32::INFINITY, 0.0, // fails
                3.0e38, 0.0, // 3e38 * 2 overflows: fails
                0.0, f32::NEG_INFINITY, // fails
                -0.75, 1.0,
                // row 7 has no data in the buffer: fails
            ];
            let cands = (0..8).map(|i| cand(i, &[0, 1, 2])).collect();
            call(3, 2, rows, cands)
        }],
    );
    think(
        out,
        "think/adapter-row-stride-mismatch",
        "A row_stride other than the adapter's field count refuses the whole call (EKT_STATUS_SHAPE_MISMATCH).",
        &["call error", "row_stride"],
        Src::Text(base("", BODY)),
        Some(ad_text),
        vec![call(4, 3, vec![0.0; 6], vec![cand(0, &[0, 1]), cand(1, &[0, 1])])],
    );
    think(
        out,
        "think/direct-nonfinite-rows",
        "Without an adapter a row holding NaN or +-inf fails (keeps its last decision, verb_id re-indexed); the others decide.",
        &["direct features", "failed row", "kept decision", "NaN row"],
        Src::Text(base("", BODY)),
        None,
        vec![{
            let mut c = abc_call(
                5,
                &[
                    [1.0, 0.0, 0.0],
                    [f32::NAN, 0.0, 0.0],
                    [0.0, f32::INFINITY, 0.0],
                    [0.0, 0.0, f32::NEG_INFINITY],
                    [0.0, 0.0, 1.0],
                ],
                &[0, 1, 2],
            );
            for (i, d) in c.before.iter_mut().enumerate() {
                *d = Decision {
                    verb_id: 7,
                    action_id: (i % 3) as u32,
                    target_id: 40 + i as u32,
                    waypoint_id: 60,
                    score: 0.5,
                };
            }
            c.cands[2] = cand(2, &[1]);
            c.cands[3] = cand(3, &[0, 1]);
            c
        }],
    );
    think(
        out,
        "think/short-buffer-rows-fail",
        "Without an adapter, rows past the end of a short feature buffer fail their row only.",
        &["direct features", "failed row"],
        Src::Text(base("", BODY)),
        None,
        vec![call(
            6,
            3,
            vec![1.0, 0.0, 0.0, 0.0, 0.0],
            vec![cand(0, &[0, 1, 2]), cand(1, &[0, 1, 2])],
        )],
    );
    think_with(
        out,
        "think/batch-over-max-batch",
        "A batch larger than the thinker's max_batch is refused (EKT_STATUS_CAPACITY_EXCEEDED); the vector's thinker is sized for the first call.",
        &["call error", "max_batch"],
        Src::Text(base("", BODY)),
        None,
        vec![
            abc_call(7, &ABC_ROWS[..2], &[0, 1, 2]),
            abc_call(8, &ABC_ROWS[..3], &[0, 1, 2]),
        ],
        2,
    );

    // --- Curves, one kind per vector, at and around their breakpoints.
    let curve_rows: Vec<[f32; 3]> = [
        -2.0f32, -0.5, 0.0, 0.1, 0.2, 0.25, 0.3, 0.5, 0.6999, 0.7, 0.7001, 1.0, 1.5, 2.0, 6.0,
        100.0,
    ]
    .iter()
    .map(|&x| [x, 0.5, 0.0])
    .collect();
    for (id, line, covers) in [
        (
            "think/curve-clamp",
            "feature a 2.0 curve clamp lo=0.2 hi=0.7",
            "curve clamp",
        ),
        (
            "think/curve-step",
            "feature a 2.0 curve step at=0.7",
            "curve step",
        ),
        (
            "think/curve-logistic",
            "feature a 2.0 curve logistic mid=0.5 k=8",
            "curve logistic",
        ),
        (
            "think/curve-logistic-negative-k",
            "feature a 2.0 curve logistic mid=0.25 k=-3.5",
            "curve logistic",
        ),
        (
            "think/curve-points",
            "feature a 2.0 curve points 0:0 0.25:0.8 0.7:0.1 2:1",
            "curve points",
        ),
        ("think/curve-times", "feature a 2.0 times b", "times"),
        (
            "think/curve-times-after-curve",
            "feature a 2.0 curve logistic mid=0.5 k=8 times b",
            "times",
        ),
    ] {
        let body = format!(
            "action hold\n  bias 0.5\naction attack\n  {line}\n  feature a 0.25\naction flee\n  feature b 1.0\n"
        );
        think(
            out,
            id,
            &format!("'{line}' plus the raw feature on the same verb: the curved value is its own input column, filled by the engine."),
            &[covers, "derived column"],
            Src::Text(base("", &body)),
            None,
            vec![abc_call(10, &curve_rows, &[0, 1, 2])],
        );
    }
    think(
        out,
        "think/curve-shared-column",
        "Two verbs naming the same (feature, curve, times) share one derived column; a different parameter is a new column; column order is first appearance.",
        &["derived column", "curve step", "curve clamp"],
        Src::Text(base(
            "",
            "action hold\n  bias 0.5\naction attack\n  feature a 1.0 curve step at=0.5\n  feature b 1.0 curve clamp lo=0 hi=1\naction flee\n  feature a -1.0 curve step at=0.5\n  feature a 0.5 curve step at=0.25\n",
        )),
        None,
        vec![abc_call(11, &ABC_ROWS, &[0, 1, 2])],
    );

    // --- Switching.
    let switch_rows: Vec<[f32; 3]> = ABC_ROWS.to_vec();
    let with_last = |c: &mut Call, lasts: &[u32]| {
        for (cd, &l) in c.cands.iter_mut().zip(lasts.iter().cycle()) {
            cd.last_verb_id = l;
        }
    };
    for (id, settings, body, desc, covers) in [
        (
            "think/switch-cost-global",
            "switch_cost = 0.75",
            BODY.to_owned(),
            "switch_cost = N: every verb but the NPC's current one (last_verb_id) pays N; NO_ID or an id outside the brain pays nothing.",
            &["switch_cost"][..],
        ),
        (
            "think/switch-cost-per-action",
            "switch_cost = 0.25",
            BODY.replace("action flee\n", "action flee\n  switch_cost 2.0\n")
                .replace("action hold\n", "action hold\n  switch_cost 0.0\n"),
            "A verb's own 'switch_cost N' replaces the global one for switching to it (0 makes it free).",
            &["action switch_cost", "switch_cost"][..],
        ),
        (
            "think/keep-bonus",
            "",
            BODY.replace("action attack\n", "action attack\n  keep_bonus 1.25\n"),
            "keep_bonus N is added to a verb while it is the NPC's current verb.",
            &["keep_bonus"][..],
        ),
    ] {
        let mut c = abc_call(12, &switch_rows, &[0, 1, 2]);
        with_last(&mut c, &[NO_ID, 0, 1, 2, 7]);
        think(
            out,
            id,
            desc,
            covers,
            Src::Text(base(settings, &body)),
            None,
            vec![c],
        );
    }

    // --- consider.
    think(
        out,
        "think/consider-gates",
        "consider <feature> curve ...: the curve, clamped to [0, 1], multiplies the verb's probability (renormalised in f64); several lines multiply; a factor of 0 vetoes the verb like a mask.",
        &["consider", "curve step", "curve points", "veto"],
        Src::Text(base(
            "",
            "action hold\n  bias 0.25\naction attack\n  feature a 1.0\n  consider b curve points 0:0 0.5:1\n  consider c curve step at=0.5\naction flee\n  feature c 1.0\n  consider a curve points 0:2 1:-1\n",
        )),
        None,
        vec![abc_call(13, &ABC_ROWS, &[0, 1, 2])],
    );

    // --- min_commit / cooldown.
    let timing = base(
        "",
        "action hold\n  bias 0.25\naction attack\n  feature a 1.0\n  min_commit 3\naction flee\n  feature c 2.0\n  cooldown 2\n",
    );
    let mut c = abc_call(14, &[[0.0, 0.0, 1.0]; 8], &[0, 1, 2]);
    let clock: [(u32, u32, u32, u32); 8] = [
        (1, 0, NO_ID, 0), // attack held (age 0 < 3)
        (1, 2, NO_ID, 0), // still held
        (1, 3, NO_ID, 0), // released
        (0, 1, 2, 0),     // flee left 1 pulse ago: cooling down
        (0, 2, 2, 0),     // cooled down
        (0, 0, 2, 1),     // flee cooling but interrupt: rules off
        (1, 0, NO_ID, 1), // attack held but interrupt
        (2, 0, 2, 0),     // prev == last: no cooldown
    ];
    for (cd, (last, age, prev, intr)) in c.cands.iter_mut().zip(clock) {
        cd.last_verb_id = last;
        cd.verb_age_pulses = age;
        cd.prev_verb_id = prev;
        cd.interrupt = intr;
    }
    let mut only = abc_call(15, &[[0.0, 0.0, 1.0]; 2], &[2]);
    only.cands[0].last_verb_id = 0;
    only.cands[0].prev_verb_id = 2;
    only.cands[0].verb_age_pulses = 0;
    only.cands[1].last_verb_id = 1;
    only.cands[1].verb_age_pulses = 0;
    only.cands[1].legal_count = 2;
    only.cands[1].legal_verbs[..2].copy_from_slice(&[0, 2]);
    think(
        out,
        "think/min-commit-and-cooldown",
        "min_commit N holds the current verb (every other verb illegal) while verb_age_pulses < N and it is legal; cooldown N keeps the previous verb out while verb_age_pulses < N unless it is the only legal verb; neither applies under interrupt.",
        &["min_commit", "cooldown", "interrupt"],
        Src::Text(timing),
        None,
        vec![c, only],
    );

    // --- Targets.
    let tbrain = base(
        "target_features = dist, threat",
        "action hold\n  bias 0.25\naction attack\n  feature a 1.0\n  target dist -0.5\n  target threat 1.0 curve clamp lo=0 hi=2\naction flee\n  feature c 1.0\n  target threat -1.0\n",
    );
    let mut tc = abc_call(16, &ABC_ROWS[..6], &[0, 1, 2]);
    let specs: [&[(u32, f32, f32, f32)]; 6] = [
        &[
            (11, 0.5, 2.0, 1.0),
            (12, 0.25, 1.0, 3.0),
            (13, 0.0, 4.0, 0.5),
        ],
        &[(21, 1.0, 1.0, 1.0), (22, 1.0, 1.0, 1.0)], // ties: first slot
        &[(31, f32::NAN, 1.0, 1.0), (32, 0.0, 9.0, 0.0)], // NaN score ranks last
        &[(41, 0.0, f32::NAN, 1.0), (42, 0.0, 1.0, f32::INFINITY)], // NaN/inf features
        &[],                                         // nothing nominated
        &[(51, 0.5, 2.0, 1.0)],
    ];
    for (r, spec) in specs.iter().enumerate() {
        let cd = &mut tc.cands[r];
        for (t, &(id, s, d, th)) in spec.iter().enumerate() {
            cd.target_ids[t] = id;
            cd.target_scores[t] = s;
            cd.target_features[t * 4] = d;
            cd.target_features[t * 4 + 1] = th;
            cd.target_mask |= 1 << t;
        }
    }
    // Row 5: the legal slot is not slot 0.
    tc.cands[5].target_ids[3] = 54;
    tc.cands[5].target_scores[3] = 2.0;
    tc.cands[5].target_mask = 0b1000;
    let mut wide = abc_call(17, &[[0.5, 0.5, 0.5]], &[0, 1, 2]);
    for t in 0..32 {
        wide.cands[0].target_ids[t] = 1000 + t as u32;
        wide.cands[0].target_scores[t] = (t % 7) as f32 * 0.125;
        wide.cands[0].target_features[t * 4] = (31 - t) as f32 * 0.25;
        wide.cands[0].target_features[t * 4 + 1] = (t % 5) as f32;
    }
    wide.cands[0].target_mask = 0xffff_fffe;
    think(
        out,
        "think/targets",
        "Every legal verb is scored against every legal target (target_score + sum(weight * curve(target feature))) and keeps its best; a verb without target lines takes the best game score; ties go to the lowest slot; a non-finite term ranks last but stays selectable; no legal slot gives NO_ID; 32 slots.",
        &["target_features", "target", "target curve", "target_mask", "NO_ID"],
        Src::Text(tbrain),
        None,
        vec![tc, wide],
    );

    // --- Waypoints.
    let mut wc = abc_call(18, &ABC_ROWS[..6], &[0, 1, 2]);
    let wspec: [(&[(u32, f32)], u32); 6] = [
        (&[(70, 3.0), (71, 1.5), (72, 2.0)], 0b111),
        (&[(70, 1.0), (71, 1.0)], 0b11),      // tie: first slot
        (&[(70, f32::NAN), (71, 9.0)], 0b11), // NaN ranks last
        (&[(70, f32::INFINITY), (71, f32::NAN)], 0b11), // all non-finite: first legal
        (&[(70, 1.0), (71, 0.5)], 0b00),      // none legal
        (&[(70, 5.0), (71, 4.0), (72, 0.1)], 0b111), // slot 2 beyond waypoint_slots
    ];
    for (r, (spec, mask)) in wspec.iter().enumerate() {
        for (w, &(id, cost)) in spec.iter().enumerate() {
            wc.cands[r].waypoint_ids[w] = id;
            wc.cands[r].waypoint_costs[w] = cost;
        }
        wc.cands[r].waypoint_mask = *mask;
    }
    think(
        out,
        "think/waypoints",
        "The lowest-cost legal waypoint among the first waypoint_slots slots; ties to the lowest slot; non-finite costs rank last; none legal gives NO_ID.",
        &["waypoint_slots", "waypoint_mask", "NO_ID"],
        Src::Text(base("waypoint_slots = 2", BODY)),
        None,
        vec![wc],
    );

    // --- Styles.
    let sbrain = base(
        "styles = calm, angry, scared\ninterrupt_style = scared\ntarget_features = dist",
        "action hold\n  bias 0.25\naction attack\n  feature a 1.0\n  target dist -0.25\naction flee\n  feature c 2.0\n  bias -0.5\nstyle angry\n  attack feature a 3.0\n  attack bias 0.5\n  attack target dist 0.5\n  hold bias -1.0\nstyle scared\n  flee feature c 4.0\n  flee feature b 1.0 curve step at=0.5\n",
    );
    let mut sc = abc_call(19, &ABC_ROWS, &[0, 1, 2]);
    for (i, cd) in sc.cands.iter_mut().enumerate() {
        cd.style_id = [0, 1, 2, 1, 0, 1, 3, 1][i];
        cd.interrupt = u32::from(i == 4 || i == 5);
        cd.target_ids[0] = 90;
        cd.target_features[0] = 2.0;
        cd.target_mask = 1;
    }
    think(
        out,
        "think/styles",
        "styles = a, b, c names the playstyles (the first is the action blocks); a style block overrides '<action> feature|bias|target'; interrupt_style scores a row while its interrupt is up; a style_id the brain lacks fails the row.",
        &["styles", "style", "interrupt_style", "failed row"],
        Src::Text(sbrain),
        None,
        vec![sc],
    );

    // --- Supervisor paths.
    let sup = |ct: &str| {
        base(
            &format!("confidence_threshold = {ct}"),
            "action hold\n  bias 0.0\naction attack\n  feature a 1.0\naction flee\n  feature c 1.0\naction dance\n  feature b 1.0\n",
        )
        .replacen("confidence_threshold = 0.0\n", "", 1)
    };
    let sup_rows = [
        [3.0f32, 0.0, 0.0], // attack confident
        [0.1, 0.0, 0.1],    // weak: veto to hold
        [0.0, 0.0, 0.0],    // weak, hold best anyway (all equal: hold lowest id)
        [0.1, 0.0, 0.1],    // weak, hold illegal: keep weak pick
        [3.0, 0.0, 0.0],    // top verb (attack) masked
        [3.0, 0.0, 0.0],    // interrupt: survive (flee)
        [3.0, 0.0, 0.0],    // interrupt, flee illegal: safe (hold)
        [3.0, 0.0, 0.0],    // interrupt, flee and hold illegal: best legal
    ];
    let mut s1 = abc_call(20, &sup_rows, &[0, 1, 2, 3]);
    s1.cands[3] = cand(3, &[1, 2, 3]);
    s1.cands[4] = cand(4, &[0, 2, 3]);
    s1.cands[5].interrupt = 1;
    s1.cands[6] = NpcCandidates {
        interrupt: 1,
        ..cand(6, &[0, 1, 3])
    };
    s1.cands[7] = NpcCandidates {
        interrupt: 1,
        ..cand(7, &[1, 3])
    };
    think(
        out,
        "think/supervisor-paths",
        "Every supervisor path and its trace reason: chosen, supervisor_veto (weak pick replaced by safe_action), low_confidence (weak pick already safe), weak pick kept when safe_action is illegal, masked (the brain's favourite not legal), interrupt -> survive_action, interrupt with survive illegal -> safe_action, interrupt with both illegal -> best legal.",
        &["confidence_threshold", "safe_action", "survive_action", "interrupt", "trace reason"],
        Src::Text(sup("0.4")),
        None,
        vec![s1],
    );

    // --- Legal list edges.
    let mut lc = abc_call(21, &ABC_ROWS[..6], &[0, 1, 2]);
    lc.cands[0] = cand(0, &[]);
    lc.cands[1] = cand(1, &[5, 9, NO_ID]); // ids outside the brain only
    lc.cands[2] = cand(2, &[9, 1, 5]); // outside ids ignored
    lc.cands[3].legal_count = 65; // over the limit: fails
    lc.cands[4] = cand(4, &[2]);
    lc.cands[5] = cand(5, &[1, 0]);
    for (i, d) in lc.before.iter_mut().enumerate() {
        *d = Decision {
            verb_id: 3,
            action_id: [0, 1, 2, 1, 1, NO_ID][i],
            target_id: 77,
            waypoint_id: 78,
            score: 0.25,
        };
    }
    think(
        out,
        "think/legal-list-edges",
        "legal_count 0 and a list of ids the brain lacks decide nothing (rows_no_legal; the row keeps its decision with verb_id re-indexed into this list or NO_ID); legal_count over 64 fails the row; ids outside the brain are ignored.",
        &["no legal verb", "legal list", "kept decision", "verb_id", "failed row"],
        Src::Text(base("", BODY)),
        None,
        vec![lc],
    );
    let mut rc = abc_call(22, &ABC_ROWS[..3], &[0, 1, 2]);
    rc.cands[1].reserved2 = [1];
    rc.cands[2].reserved2 = [0x8000_0000];
    think(
        out,
        "think/reserved-words",
        "A candidate row with a non-zero reserved word fails (keeps its last decision) instead of being misread.",
        &["reserved", "failed row"],
        Src::Text(base("", BODY)),
        None,
        vec![rc],
    );

    // --- Ties.
    think(
        out,
        "think/ties",
        "Equal scores: the lowest action id wins, among the legal verbs in brain order (not list order); equal targets and waypoints go to the lowest slot.",
        &["ties"],
        Src::Text(base(
            "",
            "action hold\n  bias 1.0\naction attack\n  bias 1.0\naction flee\n  bias 1.0\n",
        )),
        None,
        {
            let mut c = abc_call(23, &ABC_ROWS[..4], &[2, 1, 0]);
            c.cands[1] = cand(1, &[2, 1]);
            c.cands[2] = cand(2, &[1, 2]);
            c.cands[3] = cand(3, &[2]);
            vec![c]
        },
    );

    // --- Variety.
    let vbrain = base("variety = 3", BODY);
    let mut vc = abc_call(24, &[[0.5, 0.25, 0.25]; 10], &[0, 1, 2]);
    for (i, cd) in vc.cands.iter_mut().enumerate() {
        cd.variety_seed = [0, 1, 2, 3, 0xdead_beef, 0xffff_ffff, 7, 7, 99, 12345][i];
        cd.npc_id = [0, 1, 2, 3, 4, 5, 6, 600, 8, 9][i];
    }
    vc.cands[9] = NpcCandidates {
        variety_seed: 5,
        ..cand(9, &[1])
    };
    think(
        out,
        "think/variety",
        "variety = N with a non-zero variety_seed draws among the N most likely legal verbs, weighted by probability, from splitmix64(seed, npc_id); seed 0 keeps the best verb; trace reason 'varied'.",
        &["variety", "variety_seed", "trace reason"],
        Src::Text(vbrain),
        None,
        vec![vc],
    );

    // --- Overflow and underflow.
    think(
        out,
        "think/overflow-and-underflow",
        "Huge feature values: an infinite logit makes the softmax NaN, NaN probabilities count as 0 (confidence 0, the first legal verb, safe_action under a threshold); a 1e6 lead underflows the others to exactly 0.",
        &["overflow", "NaN probability", "softmax underflow"],
        Src::Text(base(
            "confidence_threshold = 0.25",
            "action hold\n  bias 0.0\naction attack\n  feature a 1000000.0\naction flee\n  feature a -1000000.0\n  feature c 1000000.0\n",
        ).replacen("confidence_threshold = 0.0\n", "", 1)),
        None,
        vec![abc_call(
            25,
            &[
                [1.0e30, 0.0, 0.0],
                [-1.0e30, 0.0, 0.0],
                [1.0e30, 0.0, 1.0e30],
                [1.0, 0.0, 0.0],
                [3.0e38, 0.0, 3.0e38],
                [1.0e-30, 0.0, 1.0e-38],
            ],
            &[0, 1, 2],
        )],
    );
    think(
        out,
        "think/times-overflow",
        "A 'times' product can overflow although both features are finite: the derived column is +-inf, a zero weight times it is NaN in every other verb's logit, and the row decides with confidence 0 (the first legal verb, or safe_action under a threshold).",
        &["times", "overflow", "NaN probability"],
        Src::Text(base(
            "",
            "action hold\n  bias 0.5\naction attack\n  feature a 1.0 times b\naction flee\n  feature c 1.0\n",
        )),
        None,
        vec![abc_call(
            32,
            &[
                [1.0e30, 1.0e30, 0.0],
                [1.0e30, -1.0e30, 1.0],
                [1.0e19, 1.0e19, 0.0],
                [3.0, 0.5, 0.0],
            ],
            &[0, 1, 2],
        )],
    );
    think(
        out,
        "think/subnormal-intermediates",
        "Products and logits in the subnormal range decide as IEEE 754 says (no flush to zero).",
        &["subnormal", "float modes"],
        Src::Text(base(
            "",
            "action hold\n  bias 0.0\naction attack\n  feature a 0.000001\n  feature b -0.000001\naction flee\n  feature c 0.000001\n",
        )),
        None,
        vec![abc_call(
            26,
            &[
                [1.0e-33, 0.0, 0.0],
                [1.0e-35, 1.0e-35, 2.0e-35],
                [-3.0e-34, 0.0, 1.0e-34],
                [1.1754944e-32, 0.0, 1.1754942e-32],
            ],
            &[0, 1, 2],
        )],
    );

    // --- Trace attribution (top_feature_id).
    think(
        out,
        "think/trace-top-feature",
        "top_feature_id: the feature whose weight * value most separates the chosen verb from the best other legal verb (largest |weight * value| when it is the only legal verb); NO_ID when the bias decided; a curve column names the feature it reads.",
        &["trace top_feature_id"],
        Src::Text(base(
            "",
            "action hold\n  bias 2.0\naction attack\n  feature a 1.0\n  feature b 0.5 curve step at=0.5\naction flee\n  feature c 2.0\n  feature a -1.0\n",
        )),
        None,
        {
            let mut c = abc_call(
                27,
                &[
                    [5.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 3.0],
                    [1.0, 1.0, 0.0],
                    [0.5, 1.0, 2.0],
                ],
                &[0, 1, 2],
            );
            c.cands[3] = cand(3, &[1]);
            vec![c]
        },
    );

    // --- A multi-layer (trained) brain: binary only.
    let mlp = mlp_brain();
    think(
        out,
        "think/mlp-binary",
        "A two-hidden-layer brain (a trained brain has no text form): matmul + bias + ReLU per hidden layer, matmul + bias, softmax; top_feature_id from the input gradient along the active ReLU path.",
        &["binary brain", "hidden layers", "ReLU", "trace top_feature_id"],
        Src::Binary(mlp.to_bytes()),
        None,
        vec![abc_call(28, &ABC_ROWS, &[0, 1, 2])],
    );

    // --- The binary twins of text brains.
    for (id, text) in [
        ("think/binary-twin-curved-role", curved_sample()),
        ("think/binary-twin-styles", base(
            "styles = calm, angry\ntarget_features = dist",
            "action hold\n  bias 0.25\naction attack\n  feature a 1.0 times b\n  target dist -0.25 curve step at=1\naction flee\n  feature c 2.0\nstyle angry\n  attack feature a 3.0\n",
        )),
    ] {
        let brain = Brain::from_text(&text).unwrap();
        let bytes = brain.to_bytes();
        let calls = if id.contains("role") {
            let ad = ObservationAdapter::from_text(SAMPLE_ADAPTER, &brain).unwrap();
            let aggressive = brain.style_id("aggressive").unwrap();
            let mut rng = Rng(0xb1);
            battle(&brain, Some(&ad), 3, 16, |p, i| {
                sample_row(&mut rng, p, i, aggressive)
            })
        } else {
            let mut c = abc_call(29, &ABC_ROWS, &[0, 1, 2]);
            for (i, cd) in c.cands.iter_mut().enumerate() {
                cd.style_id = (i % 2) as u32;
                cd.target_ids[0] = 5;
                cd.target_features[0] = i as f32 * 0.5;
                cd.target_mask = 1;
            }
            vec![c]
        };
        let adapter = id.contains("role").then_some(SAMPLE_ADAPTER);
        think(
            out,
            id,
            "The same brain as its text form, loaded from the binary brain format (UAEBRN01, format 13): decisions must be identical.",
            &["binary brain"],
            Src::Binary(bytes),
            adapter,
            calls,
        );
    }

    // --- Composition.
    let base_file = "# base soldier\nbrain_version = 1\nschema_version = 1\nconfidence_threshold = 0.0\nsafe_action = hold\nsurvive_action = flee\nfeatures = a, b, c\nconst AGGRO = 1.5\naction hold\n  bias 0.25\naction attack\n  feature a $AGGRO\n  feature b -0.5\n  min_commit 1\naction flee\n  feature c 2.0\n";
    let main_file = "include parts/base.brain   # the shared role\nconst FLEE = 3.0\noverride action attack\n  feature b -1.0     # replaces the base line\n  bias $AGGRO\noverride action flee\n  feature c $FLEE\n";
    think(
        out,
        "think/compose-include-const-override",
        "include <file> (relative to the including file), const NAME = number / $NAME, and override action: a line with the same key replaces the old one, a new key is added.",
        &["include", "const", "override action"],
        Src::Files(
            vec![
                ("parts/base.brain".into(), base_file.into()),
                ("main.brain".into(), main_file.into()),
            ],
            "main.brain".into(),
        ),
        None,
        vec![abc_call(30, &ABC_ROWS, &[0, 1, 2])],
    );
    think(
        out,
        "think/syntax-forms",
        "Lexical forms: a UTF-8 byte-order mark, CRLF line ends, tabs, comments after '#', blank lines, 'min_abi' (old name of min_format), spaces around '=' and in lists, scientific notation.",
        &["comments", "byte-order mark", "CRLF", "min_abi"],
        Src::Text(
            "\u{feff}# comment line\r\nbrain_version=1\r\nschema_version   =   1\r\nmin_abi = 13\r\n\r\nconfidence_threshold = 0.0 # trailing\r\nsafe_action = hold\r\nsurvive_action = hold\r\nfeatures =a ,b,  c\r\n\taction hold\r\n\t\tbias 2.5e-1\r\naction attack # a comment\r\n  feature a 1E0\r\n  feature b -5e-1\r\naction flee\r\n  feature c +2\r\n".into(),
        ),
        None,
        vec![abc_call(31, &ABC_ROWS, &[0, 1, 2])],
    );

    // --- A crowd large enough for worker threads (desync checks).
    let brain_text = curved_sample();
    let brain = Brain::from_text(&brain_text).unwrap();
    let ad = ObservationAdapter::from_text(SAMPLE_ADAPTER, &brain).unwrap();
    let aggressive = brain.style_id("aggressive").unwrap();
    let mut rng = Rng(0xc0ffee);
    let calls = battle(&brain, Some(&ad), 1, 520, |p, i| {
        let (r, mut c) = sample_row(&mut rng, p, i, aggressive);
        c.trace_sample = u32::from(i % 97 == 0);
        (r, c)
    });
    think(
        out,
        "think/crowd-520",
        "520 NPCs in one call: large enough that a threaded thinker splits the batch; decisions must not depend on the thread count.",
        &["crowd"],
        Src::Text(brain_text),
        Some(SAMPLE_ADAPTER),
        calls,
    );
}

/// A 3-input, 2-hidden-layer, 3-action brain with fixed weights.
fn mlp_brain() -> Brain {
    let (f, h1, h2, a) = (3usize, 4usize, 3usize, 3usize);
    let mut w = Vec::new();
    let mut k = 0u32;
    let mut val = || {
        k += 1;
        ((k * 37 % 17) as f32 - 8.0) * 0.125
    };
    for (i, o) in [(f, h1), (h1, h2), (h2, a)] {
        for _ in 0..i * o {
            w.push(val());
        }
        for _ in 0..o {
            w.push(val() * 0.5);
        }
    }
    Brain::new(
        1,
        1,
        13,
        vec!["a".into(), "b".into(), "c".into()],
        vec!["hold".into(), "attack".into(), "flee".into()],
        &[h1 as u32, h2 as u32],
        w,
        1,
        0.2,
        0,
    )
    .unwrap()
}

// ------------------------------------------------- feature level 14, 15

/// The modes brain of the vectors: three modes, transitions of every form
/// (`*`, `and`, `not interrupt`, `after`, operators without spaces, one
/// inside a mode block), mode `legal`, `style`, `bias` and `min_stay`.
fn modes_brain() -> String {
    "brain_version = 1
schema_version = 1
min_format = 15
confidence_threshold = 0.0
safe_action = hold
survive_action = flee
features = a, b, c
styles = steady, angry, sly
interrupt_style = angry
modes = calm, alert, searching
transition calm -> alert when a > 0.5
transition alert -> searching when a < 0.2 after 2 pulses
transition searching -> calm when a < 0.1 and b < 0.1 after 3 pulses
transition * -> alert when interrupt
transition calm->searching when c<=0.25 and not interrupt after 5 pulses

action hold
  bias 0.25
action attack
  feature a 1.0
  feature b -0.5
action flee
  feature c 2.0
  bias -0.5

style angry
  attack bias 1.0
style sly
  hold feature c 1.5
  flee bias -1.0

mode alert
  legal attack, flee
  bias attack 0.5
  min_stay 3
mode searching
  legal hold attack
  style sly
  bias hold -0.25
  min_stay 1
  transition searching -> alert when b >= 0.75
"
    .to_owned()
}

/// A modes-battle row of NPC `i` at pulse `p` (features `a, b, c`, or the
/// adapter fields `fa, fb, fc`): NPCs 0 to 3 follow a script that walks
/// every transition, `min_stay` and `after`; NPCs 4 and 5 are random.
fn modes_row(rng: &mut Rng, p: u64, i: usize) -> (Vec<f32>, NpcCandidates) {
    let pi = p as usize;
    let (a, b, c, interrupt) = match i {
        0 => (
            [
                0.0, 0.6, 0.6, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05,
            ][pi.min(11)],
            0.0,
            0.5,
            false,
        ),
        1 => (0.3, 0.0, 0.5, p == 2 || p == 3),
        2 => (
            if p < 2 { 0.7 } else { 0.1 },
            if p >= 6 { 0.8 } else { 0.0 },
            0.5,
            false,
        ),
        3 => (0.0, 0.0, 0.2, p == 7),
        _ => (rng.next(), rng.next(), rng.next(), rng.next() < 0.15),
    };
    let legal: &[u32] = if i == 5 && p % 4 == 3 {
        &[0]
    } else {
        &[0, 1, 2]
    };
    let mut cnd = cand(900 + i as u32, legal);
    cnd.interrupt = u32::from(interrupt);
    cnd.style_id = u32::from(i == 4);
    (vec![a, b, c], cnd)
}

/// The considerations brain: `scoring = considerations`, per-action
/// `weight` (one of 0, a veto), `consider` lines of every curve kind,
/// target lines with curves, a style that changes a weight, per-action
/// switch_cost and keep_bonus.
fn considerations_brain(settings: &str) -> String {
    format!(
        "brain_version = 1
schema_version = 1
min_format = 15
confidence_threshold = 0.2
safe_action = hold
survive_action = flee
features = a, b, c
target_features = dist, hp
styles = steady, angry
scoring = considerations
{settings}
action hold
  weight 0.4
action idle
  weight 0
action attack
  weight 2.0
  consider a curve clamp lo=0 hi=1
  consider b curve logistic mid=0.5 k=-6
  target dist curve points 0:1 10:0
  target hp curve clamp lo=0 hi=1
action flee
  consider c curve points 0:0 1:1
  consider a curve step at=0.25
  switch_cost 0.1
  keep_bonus 0.05

style angry
  attack weight 3.0
"
    )
}

/// A considerations row: random features, 3 targets (one with a NaN
/// target feature on NPC 2), some rows with a partial legal list.
fn considerations_row(rng: &mut Rng, p: u64, i: usize) -> (Vec<f32>, NpcCandidates) {
    let raw = vec![rng.next() * 1.2, rng.next(), rng.next()];
    let legal: &[u32] = match (i + p as usize) % 5 {
        0 => &[0, 2],
        1 => &[1],
        _ => &[0, 1, 2, 3],
    };
    let mut c = cand(700 + i as u32, legal);
    c.interrupt = u32::from(rng.next() < 0.1);
    c.style_id = u32::from(i % 3 == 1);
    c.target_mask = if i % 4 == 3 { 0b101 } else { 0b111 };
    c.target_ids[..3].copy_from_slice(&[21, 22, 23]);
    for t in 0..3 {
        c.target_scores[t] = rng.next();
        c.target_features[t * 4] = rng.next() * 12.0;
        c.target_features[t * 4 + 1] = rng.next() * 1.25;
    }
    if i == 2 {
        c.target_features[4] = f32::NAN;
    }
    if i.is_multiple_of(2) {
        c.variety_seed = (p as u32) * 31 + i as u32 + 1;
    }
    (raw, c)
}

fn level_15_think_vectors(out: &mut Out) {
    // --- Modes.
    let mtext = modes_brain();
    let mbrain = Brain::from_text(&mtext).unwrap();
    let mut rng = Rng(0x30de);
    let calls = battle(&mbrain, None, 12, 6, |p, i| modes_row(&mut rng, p, i));
    think(
        out,
        "think/modes-battle",
        "A brain with modes over 12 pulses of 6 NPCs, the game sending each NPC's mode and age back: transitions in file order (first match fires, one per pulse), '*', 'and', 'not interrupt', 'after', min_stay holding a mode, an interrupt transition ignoring min_stay, mode legal lists narrowing the verbs (a row left with none decides nothing), a mode's style (interrupt_style still wins) and bias. Each call's modes are part of the expectation.",
        &[
            "modes", "transition", "mode", "legal", "min_stay", "after", "mode style",
            "mode bias", "transition *", "transition interrupt", "transition and",
            "transition not interrupt", "interrupt_style", "no legal verb",
        ],
        Src::Text(mtext.clone()),
        None,
        calls,
    );
    let mut rng = Rng(0x30de);
    let ad = ObservationAdapter::from_text(MODES_ADAPTER, &mbrain).unwrap();
    let calls = battle(&mbrain, Some(&ad), 8, 6, |p, i| modes_row(&mut rng, p, i));
    think(
        out,
        "think/modes-battle-adapter",
        "The modes battle behind an adapter (so certify's replay round trip records it with ekt_replay_record_modes).",
        &["modes", "adapter map"],
        Src::Text(mtext.clone()),
        Some(MODES_ADAPTER),
        calls,
    );
    // Mode state the row must carry correctly.
    let mut c = abc_call(41, &ABC_ROWS[..6], &[0, 1, 2]);
    c.cands[0].mode_id = 3; // the brain has 3 modes
    c.cands[1].mode_id = 2;
    c.cands[1].mode_age_pulses = 0;
    c.cands[2].mode_id = 1;
    c.cands[2].mode_age_pulses = u32::MAX; // saturates
    c.cands[3].mode_id = u32::MAX;
    c.cands[4].mode_id = 1;
    c.cands[4].mode_age_pulses = 1; // alert, held by min_stay
    for d in c.before.iter_mut() {
        *d = Decision {
            verb_id: 0,
            action_id: 0,
            target_id: 5,
            waypoint_id: 6,
            score: 0.5,
        };
    }
    think(
        out,
        "think/modes-row-state",
        "A mode id the brain lacks fails the row (it keeps its decision and its mode state, no transition); the age saturates at 2^32-1; a fresh row sends mode 0, age 0.",
        &["modes", "failed row", "mode state"],
        Src::Text(mtext.clone()),
        None,
        vec![c],
    );
    let mut c = abc_call(42, &ABC_ROWS[..4], &[0, 1, 2]);
    c.cands[1].mode_id = 1;
    c.cands[2].mode_age_pulses = 1;
    think(
        out,
        "think/modes-fields-without-modes",
        "A brain without modes needs mode_id and mode_age_pulses 0: a row with either set fails instead of being misread.",
        &["mode state", "failed row"],
        Src::Text(base("", BODY)),
        None,
        vec![c],
    );

    // --- Considerations.
    for (id, settings, desc) in [
        (
            "think/considerations-argmax",
            "",
            "scoring = considerations with temperature 0: each verb scores weight x the product of its consider factors (each clamped to 0..1 and compensated for the verb's consideration count) and its target factors (best legal target first, lowest slot on ties); a 0 score is a veto; the best score wins and is the decision's score; confidence_threshold reads the score itself.",
        ),
        (
            "think/considerations-softmax",
            "temperature = 0.25\nvariety = 3",
            "scoring = considerations with temperature 0.25 and variety 3: the probabilities are a softmax of score / temperature (the engine's exp) and the variety draw reads them; the supervisor still ranks and reports the score.",
        ),
    ] {
        let text = considerations_brain(settings);
        let brain = Brain::from_text(&text).unwrap();
        let mut rng = Rng(0xc0de);
        let calls = battle(&brain, None, 6, 10, |p, i| considerations_row(&mut rng, p, i));
        think(
            out,
            id,
            desc,
            &[
                "scoring", "temperature", "weight", "consider", "target curve",
                "considerations target", "considerations style", "action switch_cost",
                "keep_bonus", "interrupt", "no legal verb",
            ],
            Src::Text(text),
            None,
            calls,
        );
    }
    let text = considerations_brain(
        "modes = calm, alert\ntransition calm -> alert when a > 0.6\ntransition alert -> calm when a < 0.2",
    ) + "mode alert\n  legal attack flee\n  bias attack 0.25\n  min_stay 2\n";
    let brain = Brain::from_text(&text).unwrap();
    let mut rng = Rng(0xc0de);
    let calls = battle(&brain, None, 6, 10, |p, i| {
        considerations_row(&mut rng, p, i)
    });
    think(
        out,
        "think/considerations-with-modes",
        "Considerations and modes together: the mode's bias is added to the bounded score, its legal list narrows the verbs.",
        &["scoring", "modes", "mode bias", "legal"],
        Src::Text(text),
        None,
        calls,
    );

    // --- Declared ranges change nothing.
    think(
        out,
        "think/declared-ranges",
        "range and target_range lines are lint annotations: they are checked when loading but change no decision (the same rows as think/utility-direct-features).",
        &["range", "target_range"],
        Src::Text(base(
            "target_features = dist\nrange a 0 1\nrange b -1 1\ntarget_range dist 0 100",
            BODY,
        )),
        None,
        vec![abc_call(1, &ABC_ROWS, &[0, 1, 2])],
    );

    // --- A brain fed by the perception helpers through its adapter.
    let (_, _, _, recs) = perception_replay(8);
    let calls: Vec<Call> = recs
        .into_iter()
        .map(|r| Call {
            sv: r.sv,
            stride: r.stride,
            rows: r.raw,
            cands: r
                .cands
                .into_iter()
                .map(|mut c| {
                    c.trace_sample = 1;
                    c
                })
                .collect(),
            before: r.before,
        })
        .collect();
    think(
        out,
        "think/perception-adapter",
        "Adapter fields named perceive.<output> carry the memory helpers' outputs into the brain like any other field (rows as ekt_memory_write_features wrote them, target features familiarity and threat as ekt_memory_write_target_features wrote them).",
        &["adapter perceive", "perception"],
        Src::Text(PERCEPTION_BRAIN.to_owned()),
        Some(PERCEPTION_ADAPTER),
        calls,
    );

    // --- Overflowing scores: the canonical NaN never reaches a decision.
    think(
        out,
        "think/overflow-canonical",
        "Finite features whose weighted sums overflow to +inf and -inf: every probability is NaN (written as the canonical 0x7fc00000 inside the engine), the supervisor treats them as 0 and falls back to safe_action (survive_action under an interrupt) with score 0.0, the same bits on every platform.",
        &["canonical nan", "overflow", "supervisor"],
        Src::Text(base("", BODY)),
        None,
        {
            let mut c = abc_call(
                43,
                &[[3.0e38, -3.0e38, 3.0e38], [3.0e38, -3.0e38, -3.0e38]],
                &[0, 1, 2],
            );
            c.cands[1].interrupt = 1;
            vec![c]
        },
    );
}

// -------------------------------------------------------------- hash

fn hash_vectors(out: &mut Out) {
    let row = |i: u32| Decision {
        verb_id: i % 3,
        action_id: i % 5,
        target_id: if i.is_multiple_of(7) { NO_ID } else { 1000 + i },
        waypoint_id: i / 2,
        score: 0.25 + i as f32 / 1024.0,
    };
    let mut cases = Vec::new();
    let mut add = |d: Vec<Decision>, seed: u64| {
        cases.push(
            Json::obj()
                .with("decisions", Json::Arr(d.iter().map(dec_json).collect()))
                .with("seed", u64_hex(seed))
                .with("expect", u64_hex(ekit_core::decisions_hash(&d, seed))),
        );
    };
    for n in [0u32, 1, 2, 7, 8, 9, 10, 16, 27] {
        for seed in [0u64, 1, 7, u64::MAX] {
            add((0..n).map(row).collect(), seed);
        }
    }
    // Field order, the sign of zero, NaN payloads, NO_ID.
    let mut d: Vec<Decision> = (0..5).map(row).collect();
    d[1].score = -0.0;
    d[2].score = f32::from_bits(0x7fc0_0000);
    d[3].score = f32::from_bits(0xffc0_0001);
    d[4] = none_dec();
    add(d, 0x1234_5678_9abc_def0);
    let mut swapped: Vec<Decision> = (0..8).map(row).collect();
    swapped.swap(0, 4);
    add(swapped, 0);
    let v = head(
        "hash/decisions",
        "hash",
        "EKIT-AIHASH v1 (ekt_decisions_hash) of decision arrays of 0 to 27 rows (odd and even word counts, the 8-row block and the tail) under several seeds, and of rows with -0.0, NaN payloads and NO_ID: integer arithmetic only, the same on every machine.",
        &["aihash", "decisions hash"],
    )
    .with("cases", Json::Arr(cases));
    out.put("hash", "hash/decisions", v);
}

// -------------------------------------------------------- perception

/// One perception vector: `steps` run against a fresh table, every
/// expectation computed with the reference engine.
fn perception_vector(
    out: &mut Out,
    id: &str,
    desc: &str,
    covers: &[&str],
    cfg: MemoryConfig,
    rows: u32,
    steps: Vec<PStep>,
) {
    let mut v = head(id, "perception", desc, covers)
        .with("config", memory_config_json(&cfg))
        .with("rows", rows);
    let mut mem = match MemoryTable::new(&cfg, rows) {
        Ok(m) => m,
        Err(e) => {
            v.set("expect", Json::obj().with("status", status_of(&e)));
            v.set("steps", Json::Arr(Vec::new()));
            out.put("perception", id, v);
            return;
        }
    };
    let st = |r: Result<(), CoreError>| r.map_or_else(|e| status_of(&e), |_| 0);
    let mut sj = Vec::new();
    for s in steps {
        let j = match s {
            PStep::Perceive(inputs, noises) => {
                let status = st(mem.perceive(&inputs, &noises));
                Json::obj()
                    .with("op", "perceive")
                    .with(
                        "inputs",
                        Json::Arr(inputs.iter().map(perceive_input_json).collect()),
                    )
                    .with("noises", Json::Arr(noises.iter().map(noise_json).collect()))
                    .with("expect", Json::obj().with("status", status))
            }
            PStep::View(row) => {
                let e = match mem.view(row) {
                    Ok(v) => Json::obj()
                        .with("status", 0u32)
                        .with("view", memory_view_json(&v)),
                    Err(e) => Json::obj().with("status", status_of(&e)),
                };
                Json::obj()
                    .with("op", "view")
                    .with("row", row)
                    .with("expect", e)
            }
            PStep::Known(row, id) => {
                let e = match mem.known_target(row, id) {
                    Ok(k) => {
                        let (f, t) = k.map_or((0.0, 0.0), |k| (k.familiarity, k.threat));
                        Json::obj().with("status", 0u32).with(
                            "known",
                            Json::obj()
                                .with("known", u32::from(k.is_some()))
                                .with("familiarity", f32_hex(f))
                                .with("threat", f32_hex(t)),
                        )
                    }
                    Err(e) => Json::obj().with("status", status_of(&e)),
                };
                Json::obj()
                    .with("op", "known")
                    .with("row", row)
                    .with("target_id", id)
                    .with("expect", e)
            }
            PStep::Stimulus(row, index) => {
                let e = match mem.stimulus(row, index) {
                    Ok(s) => Json::obj()
                        .with("status", 0u32)
                        .with("stimulus", s.as_ref().map_or(Json::Null, stimulus_json)),
                    Err(e) => Json::obj().with("status", status_of(&e)),
                };
                Json::obj()
                    .with("op", "stimulus")
                    .with("row", row)
                    .with("index", index)
                    .with("expect", e)
            }
            PStep::MarkSearched(row, pos) => {
                let status = st(mem.mark_searched(row, pos));
                Json::obj()
                    .with("op", "mark_searched")
                    .with("row", row)
                    .with("pos", floats_json(&pos))
                    .with("expect", Json::obj().with("status", status))
            }
            PStep::Reset(row) => {
                let status = st(mem.reset_row(row));
                Json::obj()
                    .with("op", "reset_row")
                    .with("row", row)
                    .with("expect", Json::obj().with("status", status))
            }
            PStep::Propose(row, wps, max) => {
                let mut ids = vec![NO_ID; max as usize];
                let e = match mem.propose_search(row, &wps, &mut ids) {
                    Ok(n) => Json::obj().with("status", 0u32).with(
                        "ids",
                        Json::Arr(ids[..n].iter().map(|&i| Json::from(i)).collect()),
                    ),
                    Err(e) => Json::obj().with("status", status_of(&e)),
                };
                Json::obj()
                    .with("op", "propose_search")
                    .with("row", row)
                    .with(
                        "waypoints",
                        Json::Arr(wps.iter().map(waypoint_json).collect()),
                    )
                    .with("max_ids", max)
                    .with("expect", e)
            }
            PStep::Features(binding, mrows, stride, raw) => {
                let mut got = raw.clone();
                let e = match mem.write_features(&binding, &mrows, &mut got, stride) {
                    Ok(()) => Json::obj()
                        .with("status", 0u32)
                        .with("raw", floats_json(&got)),
                    Err(e) => Json::obj().with("status", status_of(&e)),
                };
                Json::obj()
                    .with("op", "write_features")
                    .with("binding", binding_json(&binding))
                    .with(
                        "memory_rows",
                        Json::Arr(mrows.iter().map(|&r| Json::from(r)).collect()),
                    )
                    .with("row_stride", stride)
                    .with("raw", floats_json(&raw))
                    .with("expect", e)
            }
            PStep::TargetFeatures(binding, mrows, cands) => {
                let mut got = cands.clone();
                let e = match mem.write_target_features(&binding, &mrows, &mut got) {
                    Ok(()) => Json::obj()
                        .with("status", 0u32)
                        .with("candidates", Json::Arr(got.iter().map(cand_json).collect())),
                    Err(e) => Json::obj().with("status", status_of(&e)),
                };
                Json::obj()
                    .with("op", "write_target_features")
                    .with("binding", binding_json(&binding))
                    .with(
                        "memory_rows",
                        Json::Arr(mrows.iter().map(|&r| Json::from(r)).collect()),
                    )
                    .with(
                        "candidates",
                        Json::Arr(cands.iter().map(cand_json).collect()),
                    )
                    .with("expect", e)
            }
        };
        sj.push(j);
    }
    v.set("steps", Json::Arr(sj));
    out.put("perception", id, v);
}

enum PStep {
    Perceive(Vec<PerceiveInput>, Vec<NoiseEvent>),
    View(u32),
    Known(u32, u32),
    Stimulus(u32, u32),
    MarkSearched(u32, [f32; 3]),
    Reset(u32),
    Propose(u32, Vec<SearchWaypoint>, u32),
    Features(PerceptionBinding, Vec<u32>, usize, Vec<f32>),
    TargetFeatures(PerceptionBinding, Vec<u32>, Vec<NpcCandidates>),
}

fn perception_vectors(out: &mut Out) {
    let brain = Brain::from_text(PERCEPTION_BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(PERCEPTION_ADAPTER, &brain).unwrap();
    let binding = PerceptionBinding::from_adapter(&brain, &ad);
    let stride = ad.num_fields() as usize;

    // The guard scenario of the replay vectors, every output checked.
    let mut steps = Vec::new();
    for p in 0..10u32 {
        let (inputs, noises) = perception_world(p);
        steps.push(PStep::Perceive(inputs, noises));
        for r in 0..3 {
            steps.push(PStep::View(r));
        }
        steps.push(PStep::Known(0, 7));
        steps.push(PStep::Known(0, 3));
        steps.push(PStep::Known(1, 7));
        steps.push(PStep::Stimulus(0, 0));
        steps.push(PStep::Stimulus(1, 1));
        let raw: Vec<f32> = (0..3 * stride).map(|k| k as f32 * 0.5).collect();
        steps.push(PStep::Features(binding, vec![2, 0, 1], stride, raw));
        let cands: Vec<NpcCandidates> = (0..3)
            .map(|i| {
                let mut c = cand(i, &[0]);
                c.target_mask = if i == 1 { 0b01 } else { 0b11 };
                c.target_ids[..2].copy_from_slice(&[7, 3]);
                c.target_features[2] = 9.0; // slot 0, feature 2: untouched
                c
            })
            .collect();
        steps.push(PStep::TargetFeatures(binding, vec![0, 1, 2], cands));
        if p == 6 {
            steps.push(PStep::MarkSearched(2, [7.0, 0.0, 1.0]));
            steps.push(PStep::View(2));
        }
        if p == 8 {
            steps.push(PStep::Reset(1));
            steps.push(PStep::View(1));
        }
    }
    let wps: Vec<SearchWaypoint> = [
        (11, [6.0, 0.0, -2.0]),
        (12, [8.0, 0.0, 4.0]),
        (13, [-1.0, 0.0, 3.0]),
        (14, [4.0, 0.0, 3.0]),
        (NO_ID, [4.0, 0.0, 3.0]),
        (15, [4.0, 0.0, 3.0]),
        (16, [40.0, 0.0, 3.0]),
        (10, [8.0, 0.0, 4.0]),
    ]
    .iter()
    .map(|&(id, pos)| SearchWaypoint {
        id,
        pos,
        reserved: [0; 4],
    })
    .collect();
    steps.push(PStep::Propose(2, wps.clone(), 8));
    steps.push(PStep::Propose(0, wps.clone(), 3));
    steps.push(PStep::Propose(1, wps, 8));
    perception_vector(
        out,
        "perception/guard-scenario",
        "Three guards and a player walking past them (the default tuning): vision cones with light and cover, occlusion, a friend gaining familiarity, noises heard and not heard, a hit from the player, a guard searching; every output, the remembered characters and stimuli, the features written into raw rows and candidates, a marked spot, a reset row and search proposals.",
        &[
            "perception", "perceive", "vision", "hearing", "damage", "suspicion",
            "familiarity", "threat", "last known", "searched", "write_features",
            "write_target_features", "propose_search", "mark_searched", "reset_row",
        ],
        MemoryConfig::default(),
        3,
        steps,
    );

    // Vision and hearing edges, one row each, with a tuning of its own.
    let cfg = MemoryConfig {
        vision_range: 10.0,
        vision_near: 2.0,
        vision_cos_fov: 0.9,
        vision_cos_peripheral: 0.2,
        peripheral_weight: 0.75,
        light_floor: 0.25,
        seen_threshold: 0.5,
        hearing_threshold: 0.25,
        search_cell: 1.5,
        max_age: 5,
        ..MemoryConfig::default()
    };
    let at = |row: u32, facing: [f32; 3], t: [f32; 3], light: f32, cover: f32, occl: u32| {
        let mut i = PerceiveInput {
            row,
            pos: [0.0, 0.0, 0.0],
            facing,
            target_count: 1,
            ..PerceiveInput::default()
        };
        i.targets[0] = PerceiveTarget {
            target_id: 50 + row,
            hostile: 1,
            occluded: occl,
            pos: t,
            light,
            cover,
            reserved: [0; 2],
        };
        i
    };
    let fwd = [0.0, 0.0, 2.0];
    let inputs = vec![
        at(0, fwd, [0.0, 0.0, 5.0], 1.0, 0.0, 0),  // straight ahead
        at(1, fwd, [0.0, 0.0, -1.5], 1.0, 0.0, 0), // behind, within near
        at(2, fwd, [3.0, 0.0, 3.0], 1.0, 0.0, 0),  // peripheral band
        at(3, fwd, [5.0, 0.0, -1.0], 1.0, 0.0, 0), // behind the band
        at(4, fwd, [0.0, 0.0, 10.0], 1.0, 0.0, 0), // exactly at range
        at(5, fwd, [0.0, 0.0, 10.5], 1.0, 0.0, 0), // past range
        at(6, [0.0; 3], [0.0, 0.0, 3.0], 1.0, 0.0, 0), // looks nowhere
        at(7, fwd, [0.0, 0.0, 4.0], 0.0, 0.0, 0),  // dark
        at(8, fwd, [0.0, 0.0, 4.0], 2.0, 1.5, 0),  // light and cover clamped
        at(9, fwd, [0.0, 0.0, 4.0], 1.0, 0.0, 1),  // occluded
        at(10, fwd, [0.0, 0.0, 4.0], -1.0, -0.5, 0), // negative light, cover
        PerceiveInput {
            row: 11,
            hearing: 0.5,
            ..PerceiveInput::default()
        },
        PerceiveInput {
            row: 12,
            pos: [3.0, 0.0, 0.0],
            hearing: 1.0,
            ..PerceiveInput::default()
        },
        PerceiveInput {
            row: 13,
            pos: [0.0, 0.0, 6.0],
            hearing: 2.0,
            damage: 1.5,
            damage_from: 99, // not one of its targets
            flags: 1,
            ..PerceiveInput::default()
        },
    ];
    let noises = vec![
        NoiseEvent {
            pos: [0.0, 0.0, 0.0],
            loudness: 0.6,
            radius: 3.0,
            source_id: 1,
            reserved: [0; 2],
        },
        NoiseEvent {
            pos: [0.0, 0.0, 0.0],
            loudness: 0.6,
            radius: 3.0,
            source_id: 2, // the same loudness: the earlier one wins
            reserved: [0; 2],
        },
        NoiseEvent {
            pos: [0.0, 0.0, 6.0],
            loudness: 1.5,
            radius: 0.0, // heard by no one
            source_id: 3,
            reserved: [0; 2],
        },
        NoiseEvent {
            pos: [0.0, 0.0, 6.5],
            loudness: 0.9,
            radius: 1.0,
            source_id: NO_ID,
            reserved: [0; 2],
        },
    ];
    let mut steps = vec![PStep::Perceive(inputs.clone(), noises.clone())];
    steps.extend((0..14).map(PStep::View));
    steps.push(PStep::Stimulus(11, 0));
    steps.push(PStep::Stimulus(13, 0));
    steps.push(PStep::Stimulus(13, 1));
    // Nothing more happens: meters decay, ages grow and cap at max_age.
    for _ in 0..7 {
        steps.push(PStep::Perceive(
            (0..14)
                .map(|row| PerceiveInput {
                    row,
                    ..PerceiveInput::default()
                })
                .collect(),
            Vec::new(),
        ));
    }
    steps.extend((0..14).map(PStep::View));
    perception_vector(
        out,
        "perception/vision-hearing-edges",
        "Vision and hearing at their edges with a tuning of its own: straight ahead, behind within vision_near, the peripheral band, outside it, exactly at and past vision_range, a zero facing, darkness, light and cover outside 0..1, occlusion; noises at their radius, equal loudness (the earlier wins), radius 0, hearing above 1, damage from an unknown attacker, searching; then seven quiet pulses (decay, ages capped at max_age).",
        &["perception", "vision", "hearing", "damage", "decay", "max_age"],
        cfg,
        14,
        steps,
    );

    // The rings: more characters, spots and stimuli than a row holds.
    let cfg = MemoryConfig {
        familiarity_rise: 0.3,
        familiarity_decay: 0.8,
        threat_decay: 0.7,
        search_decay: 0.9,
        search_cell: 1.0,
        ..MemoryConfig::default()
    };
    let mut steps = Vec::new();
    for p in 0..24u32 {
        let mut i = PerceiveInput {
            row: 0,
            flags: 1,
            pos: [p as f32 * 1.5, 0.0, 0.0],
            facing: [0.0, 0.0, 1.0],
            target_count: 4,
            damage: if p % 5 == 4 { 0.25 } else { 0.0 },
            damage_from: 100 + (p * 3) % 12,
            ..PerceiveInput::default()
        };
        for k in 0..4 {
            let id = 100 + (p * 3 + k) % 12;
            i.targets[k as usize] = PerceiveTarget {
                target_id: id,
                hostile: u32::from(id % 2 == 0),
                occluded: 0,
                pos: [p as f32 * 1.5 + k as f32, 0.0, 4.0 + k as f32],
                light: 0.25 * k as f32,
                cover: 0.0,
                reserved: [0; 2],
            };
        }
        steps.push(PStep::Perceive(vec![i], Vec::new()));
        steps.push(PStep::View(0));
    }
    for id in 100..112 {
        steps.push(PStep::Known(0, id));
    }
    for k in 0..9 {
        steps.push(PStep::Stimulus(0, k));
    }
    perception_vector(
        out,
        "perception/rings",
        "One searching guard meeting 12 characters and visiting 24 cells: the known-character ring (8, the weakest replaced), the searched-spot ring (16, the weakest replaced, faded spots forgotten) and the stimulus ring (8, the oldest replaced).",
        &["perception", "known ring", "searched ring", "stimulus ring"],
        cfg,
        1,
        steps,
    );

    // Errors: refused calls change nothing.
    let good = PerceiveInput {
        row: 0,
        pos: [1.0, 0.0, 0.0],
        ..PerceiveInput::default()
    };
    let mut twice = vec![good, good];
    twice[1].pos = [2.0, 0.0, 0.0];
    let mut bad_row = good;
    bad_row.row = 2;
    let mut nan_pos = good;
    nan_pos.pos[1] = f32::NAN;
    let mut bad_flag = good;
    bad_flag.flags = 2;
    let mut many = good;
    many.target_count = 5;
    let mut inf_light = good;
    inf_light.target_count = 1;
    inf_light.targets[0].target_id = 1;
    inf_light.targets[0].light = f32::INFINITY;
    let bad_noise = NoiseEvent {
        loudness: f32::NAN,
        radius: 1.0,
        ..NoiseEvent::default()
    };
    let mut steps = vec![PStep::Perceive(vec![good], Vec::new()), PStep::View(0)];
    for (inputs, noises) in [
        (twice, Vec::new()),
        (vec![bad_row], Vec::new()),
        (vec![nan_pos], Vec::new()),
        (vec![bad_flag], Vec::new()),
        (vec![many], Vec::new()),
        (vec![inf_light], Vec::new()),
        (vec![good], vec![bad_noise]),
    ] {
        steps.push(PStep::Perceive(inputs, noises));
        steps.push(PStep::View(0));
    }
    steps.push(PStep::View(2));
    steps.push(PStep::Stimulus(5, 0));
    steps.push(PStep::MarkSearched(0, [f32::INFINITY, 0.0, 0.0]));
    steps.push(PStep::Reset(9));
    let mut past = binding;
    past.columns[0] = stride as u32;
    steps.push(PStep::Features(past, vec![0], stride, vec![0.0; stride]));
    steps.push(PStep::Features(
        binding,
        vec![0, 1],
        stride,
        vec![0.0; stride],
    ));
    steps.push(PStep::Features(binding, vec![5], stride, vec![0.0; stride]));
    let mut slot = binding;
    slot.threat_slot = 4;
    steps.push(PStep::TargetFeatures(slot, vec![0], vec![cand(0, &[0])]));
    perception_vector(
        out,
        "perception/errors",
        "Refused calls change nothing: a row named twice, a row out of range, a non-finite position, an unknown flag, more than 4 targets, a non-finite light, a non-finite noise (status 2); bad rows for view, stimulus, mark_searched and reset; a binding column past the row stride (2), a raw buffer too short (3), a memory row out of range (2), a target feature slot out of range (2).",
        &["perception", "perception error"],
        MemoryConfig::default(),
        2,
        steps,
    );
    for (name, cfg, what) in [
        (
            "vision-range-zero",
            MemoryConfig {
                vision_range: 0.0,
                ..MemoryConfig::default()
            },
            "vision_range 0",
        ),
        (
            "cones-crossed",
            MemoryConfig {
                vision_cos_fov: 0.2,
                vision_cos_peripheral: 0.5,
                ..MemoryConfig::default()
            },
            "a peripheral cone narrower than the full-sight cone",
        ),
        (
            "decay-above-one",
            MemoryConfig {
                suspicion_decay: 1.5,
                ..MemoryConfig::default()
            },
            "a decay above 1",
        ),
        (
            "max-age-zero",
            MemoryConfig {
                max_age: 0,
                ..MemoryConfig::default()
            },
            "max_age 0",
        ),
        (
            "nan-value",
            MemoryConfig {
                hearing_weight: f32::NAN,
                ..MemoryConfig::default()
            },
            "a NaN weight",
        ),
    ] {
        perception_vector(
            out,
            &format!("perception/config-{name}"),
            &format!("ekt_memory_create refuses a tuning with {what} (status 2)."),
            &["perception", "memory config"],
            cfg,
            1,
            Vec::new(),
        );
    }
}

// -------------------------------------------------------------- life

#[allow(clippy::too_many_arguments)]
fn life_vector(
    out: &mut Out,
    id: &str,
    desc: &str,
    covers: &[&str],
    text: &str,
    adapter: Option<&str>,
    max_residents: u32,
    steps: Vec<LifeStep>,
) {
    let brain = Brain::from_text(text).unwrap_or_else(|e| panic!("{id}: {e}"));
    let ad = adapter.map(|t| ObservationAdapter::from_text(t, &brain).unwrap());
    let max_batch = steps
        .iter()
        .filter_map(|s| match s {
            LifeStep::Think { call, .. } => Some(call.cands.len()),
            _ => None,
        })
        .max()
        .unwrap_or(1) as u32;
    let mut th = CpuThinker::new(&brain, max_batch, max_batch).unwrap();
    let mut life = LifeTable::new(max_residents).unwrap();
    let mut sj = Vec::new();
    // Decisions carry from one think step to the next, as in a game.
    let mut live: Vec<Decision> = Vec::new();
    // And so do the modes of a brain with modes.
    let mut mstate: Vec<ModeState> = Vec::new();
    for s in steps {
        match s {
            LifeStep::Event(r, e) => {
                let st = life.push_event(r, e).map_or_else(|e| status_of(&e), |_| 0);
                let mut j = Json::obj()
                    .with("op", "event")
                    .with("resident", r)
                    .with("event", e);
                if st != 0 {
                    j.set("status", st);
                }
                sj.push(j);
            }
            LifeStep::Think {
                mut call,
                residents,
                pulse,
            } => {
                if live.len() == call.cands.len() {
                    call.before = live.clone();
                    for (c, d) in call.cands.iter_mut().zip(&live) {
                        c.last_verb_id = d.action_id;
                    }
                }
                if brain.has_modes() && mstate.len() == call.cands.len() {
                    for (c, m) in call.cands.iter_mut().zip(&mstate) {
                        c.mode_id = m.mode_id;
                        c.mode_age_pulses = m.mode_age_pulses;
                    }
                }
                let mut dec = call.before.clone();
                let res = th.think_batch_life(
                    &brain,
                    &mut life,
                    &residents,
                    pulse,
                    call.sv,
                    ad.as_ref(),
                    &call.rows,
                    call.stride,
                    &call.cands,
                    &mut dec,
                    call.cands.len() as u32,
                );
                let ok = res.is_ok();
                if ok {
                    live = dec.clone();
                }
                let modes = brain.has_modes().then(|| th.row_modes().to_vec());
                if let Some(m) = &modes {
                    if ok {
                        mstate = m.clone();
                    }
                }
                let j = call_json(&call, res, &dec, th.traces(), modes.as_deref())
                    .with("op", "think")
                    .with(
                        "residents",
                        Json::Arr(residents.iter().map(|&r| Json::from(r)).collect()),
                    )
                    .with("pulse", pulse);
                sj.push(j);
                // The residents' state after the call: goals, targets, plans,
                // progress, deadlines and memory are part of the contract.
                if ok {
                    for r in 0..max_residents {
                        sj.push(
                            Json::obj()
                                .with("op", "info")
                                .with("resident", r)
                                .with("expect", info_json(&life.info(r).unwrap())),
                        );
                    }
                    // EKIT-AIHASH v1 of the whole table, keyed by the pulse
                    // and chained from the decisions' hash (spec/aihash-v1.md).
                    let seed = ekit_core::decisions_hash(&dec, pulse);
                    sj.push(
                        Json::obj()
                            .with("op", "hash")
                            .with("seed", u64_hex(seed))
                            .with("expect", u64_hex(life.state_hash(seed))),
                    );
                }
            }
        }
    }
    let mut v = head(id, "life", desc, covers).with("brain", Src::Text(text.into()).json());
    if let Some(a) = adapter {
        v.set("adapter", a);
    }
    v.set("max_batch", max_batch);
    v.set("max_residents", max_residents);
    v.set("steps", Json::Arr(sj));
    out.put("life", id, v);
}

enum LifeStep {
    Event(u32, u32),
    Think {
        call: Call,
        residents: Vec<u32>,
        pulse: u64,
    },
}

fn life_vectors(out: &mut Out) {
    // The sample role on the life path: goals, plans, interrupt_goal, resume.
    let brain = Brain::from_text(SAMPLE_BRAIN).unwrap();
    let aggressive = brain.style_id("aggressive").unwrap();
    let mut rng = Rng(0x11fe);
    let mut steps = Vec::new();
    for p in 0..10u64 {
        let mut raw = Vec::new();
        let mut cands = Vec::new();
        for i in 0..12 {
            let (r, mut c) = sample_row(&mut rng, p, i, aggressive);
            // Interrupts on a schedule so goals are saved and resumed.
            c.interrupt = u32::from((p == 3 || p == 4) && i % 2 == 0 || p == 7 && i == 5);
            raw.extend_from_slice(&r);
            cands.push(c);
        }
        steps.push(LifeStep::Think {
            call: call(200 + p, 5, raw, cands),
            residents: (0..12).map(|i| (i * 5) % 12).collect(),
            pulse: p * 10,
        });
    }
    life_vector(
        out,
        "life/sample-role-goals",
        "The sample role on the life path over 10 pulses: goals picked by bias + sum(feature * weight), goal_weight * advance and plan_bonus on every verb, progress, complete_at, deadline, interrupt_goal while the interrupt is up and the saved goal resumed (trace reason resumed_goal).",
        &["goal", "advance", "plan", "complete_at", "deadline", "goal_weight", "plan_bonus", "interrupt_goal", "trace reason", "life path"],
        SAMPLE_BRAIN,
        Some(SAMPLE_ADAPTER),
        12,
        steps,
    );

    // Plans: steps skip illegal verbs; plan_len.
    let plan = base(
        "plan_len = 6\nplan_bonus = 2.0\ngoal_weight = 0.5",
        "action hold\n  bias 0.25\naction attack\n  feature a 1.0\naction flee\n  feature c 1.0\naction dance\n  bias 0.0\ngoal routine\n  bias 1.0\n  advance dance 1.0\n  advance attack 0.5\n  plan dance attack hold flee dance attack\n  complete_at 4.0\ngoal panic\n  feature c 2.0\n  advance flee 1.0\n  complete_at 2.0\n  deadline 3\n",
    );
    let mut steps = Vec::new();
    for p in 0..8u64 {
        let rows: Vec<[f32; 3]> = (0..4)
            .map(|i| {
                [
                    0.25 * i as f32,
                    0.5,
                    if p >= 5 && i == 3 { 2.0 } else { 0.0 },
                ]
            })
            .collect();
        let mut c = abc_call(300 + p, &rows, &[0, 1, 2, 3]);
        // Row 1 never may dance: its plan steps skip it.
        c.cands[1] = cand(1, &[0, 1, 2]);
        // Row 2 has nothing legal on pulse 2: its resident is not touched.
        if p == 2 {
            c.cands[2] = cand(2, &[]);
        }
        steps.push(LifeStep::Think {
            call: c,
            residents: vec![0, 1, 2, 3],
            pulse: p,
        });
    }
    life_vector(
        out,
        "life/plans-and-deadlines",
        "plan steps (plan_len 6) with plan_bonus; a plan step the row may not take is skipped; a row with nothing legal leaves its resident alone; a deadline re-picks the goal.",
        &["plan", "plan_len", "plan_bonus", "goal_weight", "deadline", "life path", "no legal verb"],
        &plan,
        None,
        4,
        steps,
    );

    // Memory: events and remember lines.
    let mem = base(
        "events = shot_at, healed, saw_friend",
        "action hold\n  bias 0.5\n  remember healed 1.0\naction attack\n  feature a 1.0\n  remember shot_at 2.0 fade\naction flee\n  feature c 1.0\n  remember shot_at 1.5\n  remember saw_friend -3.0 fade\n",
    );
    let mut steps = Vec::new();
    let pulse_rows = |sv: u64| abc_call(sv, &[[0.5, 0.0, 0.5]; 3], &[0, 1, 2]);
    steps.push(LifeStep::Think {
        call: pulse_rows(400),
        residents: vec![0, 1, 2],
        pulse: 0,
    });
    steps.push(LifeStep::Event(0, 0));
    steps.push(LifeStep::Event(1, 1));
    steps.push(LifeStep::Event(1, 0));
    steps.push(LifeStep::Think {
        call: pulse_rows(401),
        residents: vec![0, 1, 2],
        pulse: 1,
    });
    for e in [2, 1, 1, 1, 1, 1, 1, 1] {
        steps.push(LifeStep::Event(0, e));
    }
    steps.push(LifeStep::Event(2, 2));
    steps.push(LifeStep::Event(9, 0)); // out of range: refused
    steps.push(LifeStep::Think {
        call: pulse_rows(402),
        residents: vec![0, 1, 2],
        pulse: 2,
    });
    steps.push(LifeStep::Think {
        call: pulse_rows(403),
        residents: vec![2, 1, 7], // resident 7 out of range: the call is refused
        pulse: 3,
    });
    life_vector(
        out,
        "life/remember-and-events",
        "events = ... and remember <event> <weight> [fade]: while the event is among the resident's last 8, the weight (scaled by recency with fade: 1 for the newest, 1/8 for the oldest) is added to the verb; an event or resident out of range is refused.",
        &["events", "remember", "fade", "life path"],
        &mem,
        None,
        3,
        steps,
    );

    // Goal targets.
    let gt = base(
        "target_features = dist, loot",
        "action hold\n  bias 0.25\naction attack\n  feature a 1.0\n  target dist -0.5\naction flee\n  feature b 1.0\n  target loot 1.0\ngoal raid\n  bias 1.0\n  feature b 0.5\n  advance flee 1.0\n  target loot 2.0\n  target dist -0.25\n  complete_at 3.0\ngoal fight\n  feature a 1.0\n  advance attack 1.0\n  complete_at 2.0\n",
    );
    let mut steps = Vec::new();
    for p in 0..4u64 {
        let mut c = abc_call(500 + p, &[[0.25, 1.0, 0.0], [3.0, 0.0, 0.0]], &[0, 1, 2]);
        for cd in c.cands.iter_mut() {
            for t in 0..3 {
                cd.target_ids[t] = 80 + t as u32;
                cd.target_scores[t] = 0.25 * t as f32;
                cd.target_features[t * 4] = [4.0, 1.0, 2.0][t];
                cd.target_features[t * 4 + 1] = [0.0, 0.5, f32::NAN][t];
            }
            cd.target_mask = 0b111;
        }
        steps.push(LifeStep::Think {
            call: c,
            residents: vec![0, 1],
            pulse: p,
        });
    }
    life_vector(
        out,
        "life/goal-targets",
        "A goal's own 'target <feature> <weight>' lines choose the target it is aimed at when it is picked (a non-finite term skips the slot); goals without them take the best game score.",
        &["goal target", "life path"],
        &gt,
        None,
        2,
        steps,
    );
}

// ------------------------------------------------------------ reject

fn reject_vectors(out: &mut Out) {
    let ok = base("", BODY);
    let cases: Vec<(&str, String, &str)> = vec![
        (
            "missing-brain-version",
            ok.replace("brain_version = 1\n", ""),
            "brain_version",
        ),
        (
            "brain-version-zero",
            ok.replace("brain_version = 1", "brain_version = 0"),
            "brain_version",
        ),
        (
            "missing-schema-version",
            ok.replace("schema_version = 1\n", ""),
            "schema_version",
        ),
        (
            "missing-confidence-threshold",
            ok.replace("confidence_threshold = 0.0\n", ""),
            "confidence_threshold",
        ),
        (
            "confidence-threshold-range",
            ok.replace("confidence_threshold = 0.0", "confidence_threshold = 1.5"),
            "confidence_threshold",
        ),
        (
            "min-format-too-new",
            ok.replace(
                "min_format = 13",
                &format!("min_format = {}", BRAIN_FORMAT_VERSION + 1),
            ),
            "min_format",
        ),
        (
            "more-than-16-target-features",
            base(
                "target_features = t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15, t16",
                BODY,
            )
            .replacen("min_format = 13", "min_format = 20", 1),
            "target_features",
        ),
        (
            "min-format-zero",
            ok.replace("min_format = 13", "min_format = 0"),
            "min_format",
        ),
        (
            "missing-features",
            ok.replace("features = a, b, c\n", ""),
            "features",
        ),
        (
            "feature-listed-twice",
            ok.replace("features = a, b, c", "features = a, b, a"),
            "features",
        ),
        (
            "bad-feature-name",
            ok.replace("features = a, b, c", "features = a, b c"),
            "features",
        ),
        (
            "missing-safe-action",
            ok.replace("safe_action = hold\n", ""),
            "safe_action",
        ),
        (
            "safe-action-unknown",
            ok.replace("safe_action = hold", "safe_action = nap"),
            "safe_action",
        ),
        (
            "survive-action-unknown",
            ok.replace("survive_action = flee", "survive_action = nap"),
            "survive_action",
        ),
        ("no-actions", base("", ""), "action"),
        ("action-twice", format!("{ok}action hold\n"), "action"),
        (
            "action-name-spaces",
            ok.replace("action flee", "action flee now"),
            "action",
        ),
        (
            "setting-after-action",
            format!("{ok}switch_cost = 1.0\n"),
            "settings order",
        ),
        (
            "setting-twice",
            ok.replace("min_format = 13", "min_format = 13\nmin_format = 12"),
            "settings",
        ),
        (
            "unknown-setting",
            ok.replace("min_format = 13", "min_format = 13\nspeed = 3"),
            "settings",
        ),
        (
            "weight-matrix-refused",
            ok.replace("min_format = 13", "min_format = 13\nweights = [1, 2]"),
            "weights",
        ),
        (
            "actions-list-refused",
            ok.replace("min_format = 13", "min_format = 13\nactions = a, b"),
            "actions",
        ),
        (
            "style-count-refused",
            ok.replace("min_format = 13", "min_format = 13\nstyle_count = 2"),
            "style_count",
        ),
        (
            "unknown-feature",
            ok.replace("feature a 1.0", "feature z 1.0"),
            "feature",
        ),
        (
            "feature-twice-in-action",
            ok.replace("feature a 1.0", "feature a 1.0\n  feature a 2.0"),
            "feature",
        ),
        (
            "feature-outside-block",
            ok.replace("action hold\n", "feature a 1.0\naction hold\n"),
            "feature",
        ),
        (
            "weight-too-large",
            ok.replace("feature a 1.0", "feature a 2000000"),
            "weight",
        ),
        (
            "weight-not-a-number",
            ok.replace("feature a 1.0", "feature a lots"),
            "weight",
        ),
        (
            "bias-twice",
            ok.replace("bias 0.25", "bias 0.25\n  bias 0.5"),
            "bias",
        ),
        (
            "curve-unknown-kind",
            ok.replace("feature a 1.0", "feature a 1.0 curve sigmoid mid=0 k=1"),
            "curve",
        ),
        (
            "curve-clamp-lo-hi",
            ok.replace("feature a 1.0", "feature a 1.0 curve clamp lo=1 hi=0"),
            "curve clamp",
        ),
        (
            "curve-logistic-k-zero",
            ok.replace("feature a 1.0", "feature a 1.0 curve logistic mid=0 k=0"),
            "curve logistic",
        ),
        (
            "curve-points-order",
            ok.replace("feature a 1.0", "feature a 1.0 curve points 0:0 0:1"),
            "curve points",
        ),
        (
            "curve-points-count",
            ok.replace("feature a 1.0", "feature a 1.0 curve points 0:0"),
            "curve points",
        ),
        (
            "curve-points-nine",
            ok.replace(
                "feature a 1.0",
                "feature a 1.0 curve points 0:0 1:0 2:0 3:0 4:0 5:0 6:0 7:0 8:0",
            ),
            "curve points",
        ),
        (
            "curve-param-missing",
            ok.replace("feature a 1.0", "feature a 1.0 curve step"),
            "curve step",
        ),
        (
            "times-unknown",
            ok.replace("feature a 1.0", "feature a 1.0 times z"),
            "times",
        ),
        (
            "times-not-last",
            ok.replace("feature a 1.0", "feature a 1.0 times b curve step at=1"),
            "times",
        ),
        (
            "target-undeclared",
            ok.replace("feature a 1.0", "feature a 1.0\n  target dist 1.0"),
            "target",
        ),
        (
            "consider-no-curve",
            ok.replace("feature a 1.0", "feature a 1.0\n  consider b"),
            "consider",
        ),
        (
            "switch-cost-negative",
            ok.replace("feature a 1.0", "feature a 1.0\n  switch_cost -1"),
            "action switch_cost",
        ),
        (
            "keep-bonus-twice",
            ok.replace(
                "feature a 1.0",
                "feature a 1.0\n  keep_bonus 1\n  keep_bonus 2",
            ),
            "keep_bonus",
        ),
        (
            "min-commit-too-long",
            ok.replace("feature a 1.0", "feature a 1.0\n  min_commit 1000001"),
            "min_commit",
        ),
        (
            "cooldown-not-whole",
            ok.replace("feature a 1.0", "feature a 1.0\n  cooldown 1.5"),
            "cooldown",
        ),
        (
            "remember-unknown-event",
            ok.replace("feature a 1.0", "feature a 1.0\n  remember shot 1.0"),
            "remember",
        ),
        (
            "variety-range",
            ok.replace("min_format = 13", "min_format = 13\nvariety = 9"),
            "variety",
        ),
        (
            "waypoint-slots-range",
            ok.replace("min_format = 13", "min_format = 13\nwaypoint_slots = 9"),
            "waypoint_slots",
        ),
        (
            "styles-before-style",
            format!("{ok}style angry\n  attack bias 1.0\n"),
            "style",
        ),
        (
            "style-default-block",
            ok.replace("min_format = 13", "min_format = 13\nstyles = calm, angry")
                + "style calm\n  attack bias 1.0\n",
            "style",
        ),
        (
            "style-unknown-action",
            ok.replace("min_format = 13", "min_format = 13\nstyles = calm, angry")
                + "style angry\n  nap bias 1.0\n",
            "style",
        ),
        (
            "action-after-style",
            ok.replace("min_format = 13", "min_format = 13\nstyles = calm, angry")
                + "style angry\n  attack bias 1.0\naction nap\n",
            "style",
        ),
        (
            "interrupt-style-without-styles",
            ok.replace("min_format = 13", "min_format = 13\ninterrupt_style = calm"),
            "interrupt_style",
        ),
        (
            "goal-no-complete-at",
            format!("{ok}goal g\n  bias 1.0\n"),
            "complete_at",
        ),
        (
            "goal-plan-too-long",
            format!("{ok}goal g\n  plan hold hold hold hold hold\n  complete_at 1\n"),
            "plan_len",
        ),
        (
            "advance-outside-goal",
            ok.replace("feature a 1.0", "feature a 1.0\n  advance hold 1.0"),
            "advance",
        ),
        (
            "action-after-goal",
            format!("{ok}goal g\n  complete_at 1\naction nap\n"),
            "goal",
        ),
        (
            "interrupt-goal-unknown",
            ok.replace("min_format = 13", "min_format = 13\ninterrupt_goal = g"),
            "interrupt_goal",
        ),
        (
            "const-unknown",
            ok.replace("feature a 1.0", "feature a $W"),
            "const",
        ),
        (
            "const-twice",
            ok.replace(
                "min_format = 13",
                "min_format = 13\nconst W = 1\nconst W = 2",
            ),
            "const",
        ),
        (
            "const-not-number",
            ok.replace("min_format = 13", "min_format = 13\nconst W = big"),
            "const",
        ),
        (
            "override-unknown-action",
            format!("{ok}override action nap\n  bias 1.0\n"),
            "override action",
        ),
        (
            "include-from-memory",
            format!("include other.brain\n{ok}"),
            "include",
        ),
    ];
    let mut cases = cases;
    cases.extend(feature_level_15_rejects());
    for (name, text, covers) in cases {
        let id = format!("brain_reject/{name}");
        let (status, line, msg) = match Brain::from_text(&text) {
            Ok(_) => panic!("{id}: the reference engine loads it"),
            Err(e) => {
                let line = match &e {
                    CoreError::FileSyntax { line, .. } => Json::from(*line),
                    _ => Json::Null,
                };
                (status_of(&e), line, e.to_string())
            }
        };
        let v = head(
            &id,
            "brain_reject",
            "A text brain the loader must refuse with a plain, line-numbered error.",
            &[covers, "error"],
        )
        .with("brain", Src::Text(text).json())
        .with("expect", Json::obj().with("status", status))
        .with(
            "reference",
            Json::obj().with("line", line).with("message", msg),
        );
        out.put("brain_reject", &id, v);
    }
    // Composition errors that need files on disk.
    for (name, files, covers) in [
        (
            "include-itself",
            vec![("main.brain", "include main.brain\n")],
            "include",
        ),
        (
            "include-missing",
            vec![("main.brain", "include nowhere.brain\n")],
            "include",
        ),
        (
            "include-too-deep",
            (0..10)
                .map(|i| {
                    (
                        [
                            "main.brain",
                            "d1.brain",
                            "d2.brain",
                            "d3.brain",
                            "d4.brain",
                            "d5.brain",
                            "d6.brain",
                            "d7.brain",
                            "d8.brain",
                            "d9.brain",
                        ][i],
                        [
                            "include d1.brain\n",
                            "include d2.brain\n",
                            "include d3.brain\n",
                            "include d4.brain\n",
                            "include d5.brain\n",
                            "include d6.brain\n",
                            "include d7.brain\n",
                            "include d8.brain\n",
                            "include d9.brain\n",
                            "brain_version = 1\n",
                        ][i],
                    )
                })
                .collect(),
            "include",
        ),
    ] {
        let id = format!("brain_reject/{name}");
        let src = Src::Files(
            files
                .iter()
                .map(|&(n, t)| (n.to_owned(), t.to_owned()))
                .collect(),
            "main.brain".into(),
        );
        let e = src.load().expect_err("refused");
        let line = match &e {
            CoreError::FileSyntax { line, .. } => Json::from(*line),
            _ => Json::Null,
        };
        let v = head(
            &id,
            "brain_reject",
            "A composed brain the loader must refuse.",
            &[covers, "error"],
        )
        .with("brain", src.json())
        .with("expect", Json::obj().with("status", status_of(&e)))
        .with(
            "reference",
            Json::obj()
                .with("line", line)
                .with("message", e.to_string()),
        );
        out.put("brain_reject", &id, v);
    }
    // Binary brains that must be refused.
    let good = Brain::from_text(&ok).unwrap().to_bytes();
    let mut bad_magic = good.clone();
    bad_magic[0] ^= 1;
    let mut bad_version = good.clone();
    bad_version[8..12].copy_from_slice(&8u32.to_le_bytes());
    let mut too_new = good.clone();
    // One past the current format, so the vector stays "too new".
    too_new[8..12].copy_from_slice(&(BRAIN_FORMAT_VERSION + 1).to_le_bytes());
    let f20_side = Brain::from_text(
        &base("target_features = t0, t1, t2, t3, t4, t5", BODY).replacen(
            "min_format = 13",
            "min_format = 20",
            1,
        ),
    )
    .unwrap()
    .to_bytes();
    let mut f19_over_4 = f20_side;
    f19_over_4[8..12].copy_from_slice(&19u32.to_le_bytes());
    let truncated = good[..good.len() - 4].to_vec();
    let mut trailing = good.clone();
    trailing.push(0);
    let mut nan_weight = good.clone();
    let n = nan_weight.len();
    nan_weight[n - 4..].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    for (name, bytes) in [
        ("binary-bad-magic", bad_magic),
        ("binary-format-8", bad_version),
        ("binary-format-21", too_new),
        ("binary-format-19-over-4-targets", f19_over_4),
        ("binary-truncated", truncated),
        ("binary-trailing-byte", trailing),
        ("binary-nan-weight", nan_weight),
    ] {
        let id = format!("brain_reject/{name}");
        let e = match Brain::from_bytes(&bytes) {
            Ok(_) if name == "binary-bad-magic" => CoreError::InvalidBrain("not a brain"),
            Ok(_) => panic!("{id}: loads"),
            Err(e) => e,
        };
        let v = head(
            &id,
            "brain_reject",
            "A binary brain the loader must refuse without crashing.",
            &["binary brain", "error"],
        )
        .with("brain", Src::Binary(bytes).json())
        .with("expect", Json::obj().with("status", status_of(&e)))
        .with(
            "reference",
            Json::obj()
                .with("line", Json::Null)
                .with("message", e.to_string()),
        );
        out.put("brain_reject", &id, v);
    }

    // Adapters.
    let brain = Brain::from_text(&ok).unwrap();
    for (name, text) in [
        ("missing-schema-version", "map x -> a\n"),
        ("schema-mismatch", "schema_version = 2\nmap x -> a\n"),
        ("no-map-lines", "schema_version = 1\n"),
        ("unknown-feature", "schema_version = 1\nmap x -> z\n"),
        (
            "field-twice",
            "schema_version = 1\nmap x -> a\nmap x -> b\n",
        ),
        (
            "feature-twice",
            "schema_version = 1\nmap x -> a\nmap y -> a\n",
        ),
        (
            "unknown-parameter",
            "schema_version = 1\nmap x -> a gain=2\n",
        ),
        (
            "non-finite-parameter",
            "schema_version = 1\nmap x -> a scale=inf\n",
        ),
        (
            "parameter-twice",
            "schema_version = 1\nmap x -> a scale=1 scale=2\n",
        ),
        ("no-arrow", "schema_version = 1\nmap x a\n"),
        (
            "unknown-perception-output",
            "schema_version = 1\nmap perceive.alertness -> a\n",
        ),
    ] {
        let id = format!("adapter_reject/{name}");
        let e = ObservationAdapter::from_text(text, &brain)
            .err()
            .unwrap_or_else(|| panic!("{id}: loads"));
        let line = match &e {
            CoreError::FileSyntax { line, .. } => Json::from(*line),
            _ => Json::Null,
        };
        let v = head(
            &id,
            "adapter_reject",
            "An observation adapter the loader must refuse.",
            &["adapter", "error"],
        )
        .with("brain", Src::Text(ok.clone()).json())
        .with("adapter", text)
        .with("expect", Json::obj().with("status", status_of(&e)))
        .with(
            "reference",
            Json::obj()
                .with("line", line)
                .with("message", e.to_string()),
        );
        out.put("adapter_reject", &id, v);
    }
}

/// Text brains using the feature level 14 and 15 grammar (declared
/// ranges, considerations scoring, modes) wrongly.
fn feature_level_15_rejects() -> Vec<(&'static str, String, &'static str)> {
    let ok = base("", BODY);
    let cons =
        |settings: &str, body: &str| base(&format!("scoring = considerations\n{settings}"), body);
    let modes = |extra: &str, blocks: &str| {
        format!(
            "{}{blocks}",
            base(&format!("modes = calm, alert\n{extra}"), BODY)
        )
    };
    let cons_body = "action hold\n  weight 0.5\naction attack\n  consider a curve clamp lo=0 hi=1\naction flee\n  consider c curve step at=0.5\n";
    vec![
        // Declared ranges (lint annotations, feature level 15 text).
        ("range-unknown-feature", base("range z 0 1", BODY), "range"),
        ("range-lo-not-below-hi", base("range a 1 1", BODY), "range"),
        ("range-twice", base("range a 0 1\nrange a 0 2", BODY), "range"),
        ("range-after-action", format!("{ok}range a 0 1\n"), "range"),
        ("range-form", base("range a 0", BODY), "range"),
        (
            "target-range-unknown",
            base("target_features = dist\ntarget_range hp 0 1", BODY),
            "target_range",
        ),
        // Considerations scoring.
        ("scoring-unknown", base("scoring = fuzzy", BODY), "scoring"),
        (
            "temperature-needs-considerations",
            base("temperature = 0.5", BODY),
            "temperature",
        ),
        (
            "temperature-negative",
            cons("temperature = -1", cons_body),
            "temperature",
        ),
        ("considerations-feature-line", cons("", BODY), "scoring"),
        (
            "considerations-bias-line",
            cons("", "action hold\n  bias 1.0\n"),
            "weight",
        ),
        ("weight-under-utility", base("", "action hold\n  weight 1.0\n"), "weight"),
        (
            "weight-negative",
            cons("", "action hold\n  weight -1\naction flee\n"),
            "weight",
        ),
        (
            "weight-twice",
            cons("", "action hold\n  weight 1\n  weight 2\naction flee\n"),
            "weight",
        ),
        (
            "considerations-target-without-curve",
            cons(
                "target_features = dist",
                "action hold\n  target dist 1.0\naction flee\n",
            ),
            "target",
        ),
        (
            "considerations-style-line",
            format!(
                "{}style angry\n  attack bias 1.0\n",
                cons("styles = calm, angry", cons_body)
            ),
            "style",
        ),
        // Modes.
        (
            "transition-before-modes",
            base("transition calm -> alert when a > 0.5", BODY),
            "transition",
        ),
        (
            "transition-unknown-mode",
            modes("transition calm -> panic when a > 0.5", ""),
            "transition",
        ),
        (
            "transition-to-itself",
            modes("transition calm -> calm when a > 0.5", ""),
            "transition",
        ),
        (
            "transition-no-condition",
            modes("transition calm -> alert", ""),
            "transition",
        ),
        (
            "transition-bad-operator",
            modes("transition calm -> alert when a == 0.5", ""),
            "transition",
        ),
        (
            "transition-unknown-feature",
            modes("transition calm -> alert when z > 0.5", ""),
            "transition",
        ),
        (
            "transition-not-a-number",
            modes("transition calm -> alert when a > inf", ""),
            "transition",
        ),
        (
            "transition-too-many-conditions",
            modes(
                "transition calm -> alert when a > 0 and a > 0 and a > 0 and a > 0 and a > 0 and a > 0 and a > 0 and a > 0 and a > 0",
                "",
            ),
            "transition",
        ),
        (
            "transition-twice",
            modes(
                "transition calm -> alert when a > 0.5\ntransition calm -> alert when a > 0.5",
                "",
            ),
            "transition",
        ),
        (
            "transition-after-unit",
            modes("transition calm -> alert after 3 ticks", ""),
            "after",
        ),
        ("modes-listed-twice", base("modes = calm, calm", BODY), "modes"),
        (
            "mode-not-listed",
            modes("", "mode panic\n  min_stay 1\n"),
            "mode",
        ),
        (
            "mode-before-actions",
            base("modes = calm, alert\nmode alert\n  min_stay 1", BODY),
            "mode",
        ),
        (
            "action-after-mode",
            modes("", "mode alert\n  min_stay 1\naction nap\n"),
            "mode",
        ),
        (
            "mode-twice",
            modes("", "mode alert\n  min_stay 1\nmode alert\n  min_stay 2\n"),
            "mode",
        ),
        (
            "mode-legal-unknown-action",
            modes("", "mode alert\n  legal hold nap\n"),
            "legal",
        ),
        (
            "mode-legal-twice",
            modes("", "mode alert\n  legal hold\n  legal flee\n"),
            "legal",
        ),
        (
            "mode-style-without-styles",
            modes("", "mode alert\n  style angry\n"),
            "style",
        ),
        (
            "mode-bias-twice",
            modes("", "mode alert\n  bias hold 1\n  bias hold 2\n"),
            "bias",
        ),
        (
            "mode-stray-line",
            modes("", "mode alert\n  feature a 1.0\n"),
            "mode",
        ),
        (
            "min-stay-outside-mode",
            format!("{ok}  min_stay 2\n"),
            "min_stay",
        ),
        (
            "min-stay-too-long",
            modes("", "mode alert\n  min_stay 1000001\n"),
            "min_stay",
        ),
    ]
}

// ------------------------------------------------------------ replay

/// One recorded perceive call for the replay encoder (format 7).
#[derive(Clone)]
pub struct PRec {
    pub config: MemoryConfig,
    pub binding: PerceptionBinding,
    pub first_row: u32,
    /// Each input's memory row before the call, `MEMORY_ROW_WORDS` each.
    pub memory_words: Vec<u32>,
    pub inputs: Vec<PerceiveInput>,
    pub noises: Vec<NoiseEvent>,
}

/// One recorded call for the replay encoder.
#[derive(Clone)]
pub struct Rec {
    pub sv: u64,
    pub stride: usize,
    pub raw: Vec<f32>,
    pub cands: Vec<NpcCandidates>,
    pub before: Vec<Decision>,
    pub after: Vec<Decision>,
    pub report: ThinkReport,
    /// Each row's mode after the call (a `RECM` record, format 6+).
    pub modes: Option<Vec<ModeState>>,
    /// The perceive calls recorded before this call (`RECP`, format 7+).
    pub perception: Vec<PRec>,
    /// The options of an `ekt_think` call (a `RECT` record, format 12).
    pub think: Option<ThinkExt>,
}

/// What a think record adds to a call (spec/replay-v12.md).
#[derive(Clone)]
pub struct ThinkExt {
    /// `0` float rows (`raw`), `1` Q16.16 or `2` Q48.16 (`fixed`).
    pub input_format: u32,
    pub fixed: Vec<i64>,
    pub runs: Option<(Vec<CandidateRun>, Vec<Candidate>)>,
    pub outcomes: Option<Vec<u32>>,
    pub chosen: Option<Vec<u32>>,
    pub checked: bool,
}

impl Rec {
    fn plain(
        c: Call,
        after: Vec<Decision>,
        report: ThinkReport,
        modes: Option<Vec<ModeState>>,
    ) -> Rec {
        Rec {
            sv: c.sv,
            stride: c.stride,
            raw: c.rows,
            cands: c.cands,
            before: c.before,
            after,
            report,
            modes,
            perception: Vec::new(),
            think: None,
        }
    }
}

/// Words of one memory row in a perception record (spec/perception-v1.md,
/// "Memory row").
pub const MEMORY_ROW_WORDS: usize = 186;

/// The candidate words a replay format stores per row.
fn cand_words(c: &NpcCandidates, format: u32) -> Vec<u32> {
    let mut w = vec![
        c.npc_id,
        c.interrupt,
        c.trace_sample,
        c.goal_id,
        c.plan_step,
        c.goal_age_pulses,
        c.style_id,
        c.last_verb_id,
    ];
    if format <= 3 {
        w.extend_from_slice(&c.target_ids[..8]);
        w.extend(c.target_scores[..8].iter().map(|f| f.to_bits()));
        w.push(c.target_mask & 0xff);
        w.extend_from_slice(&c.waypoint_ids);
        w.extend(c.waypoint_costs.iter().map(|f| f.to_bits()));
        w.push(c.waypoint_mask);
        w.push(c.legal_count);
        w.extend_from_slice(&c.legal_verbs[..16]);
        w.extend(c.target_features[..32].iter().map(|f| f.to_bits()));
        if format == 3 {
            w.push(c.verb_age_pulses);
            w.push(c.prev_verb_id);
        }
        return w;
    }
    w.extend_from_slice(&c.target_ids);
    w.extend(c.target_scores.iter().map(|f| f.to_bits()));
    w.push(c.target_mask);
    w.extend_from_slice(&c.waypoint_ids);
    w.extend(c.waypoint_costs.iter().map(|f| f.to_bits()));
    w.push(c.waypoint_mask);
    w.push(c.legal_count);
    w.extend_from_slice(&c.legal_verbs);
    w.extend(c.target_features.iter().map(|f| f.to_bits()));
    w.push(c.verb_age_pulses);
    w.push(c.prev_verb_id);
    if format >= 5 {
        // Format 5 wrote three reserved words here; since format 6 the first
        // two are `mode_id` and `mode_age_pulses` (0 for a brain without
        // modes, so a format-5 row is a format-6 row).
        w.push(c.variety_seed);
        w.push(c.mode_id);
        w.push(c.mode_age_pulses);
        w.extend_from_slice(&c.reserved2);
    }
    w
}

fn f3_words(v: [f32; 3]) -> [u32; 3] {
    [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()]
}

/// `EktMemoryConfig` as 32 words (spec/perception-v1.md).
fn config_words(c: &MemoryConfig) -> Vec<u32> {
    let mut w: Vec<u32> = [
        c.vision_range,
        c.vision_near,
        c.vision_cos_fov,
        c.vision_cos_peripheral,
        c.peripheral_weight,
        c.light_floor,
        c.seen_threshold,
        c.hearing_weight,
        c.hearing_threshold,
        c.suspicion_rise,
        c.suspicion_decay,
        c.familiarity_rise,
        c.familiarity_decay,
        c.threat_sight,
        c.threat_damage,
        c.threat_decay,
        c.search_cell,
        c.search_decay,
        c.search_radius,
        c.search_full,
        c.search_skip,
    ]
    .iter()
    .map(|f| f.to_bits())
    .collect();
    w.push(c.max_age);
    w.extend_from_slice(&c.reserved);
    w
}

/// `EktPerceptionBinding` as 16 words.
fn binding_words(b: &PerceptionBinding) -> Vec<u32> {
    let mut w = b.columns.to_vec();
    w.push(b.familiarity_slot);
    w.push(b.threat_slot);
    w.extend_from_slice(&b.reserved);
    w
}

/// `EktPerceiveInput` as 56 words.
fn input_words(i: &PerceiveInput) -> Vec<u32> {
    let mut w = vec![i.row, i.flags];
    w.extend(f3_words(i.pos));
    w.extend(f3_words(i.facing));
    w.extend([
        i.hearing.to_bits(),
        i.damage.to_bits(),
        i.damage_from,
        i.target_count,
    ]);
    for t in &i.targets {
        w.extend([t.target_id, t.hostile, t.occluded]);
        w.extend(f3_words(t.pos));
        w.extend([t.light.to_bits(), t.cover.to_bits()]);
        w.extend_from_slice(&t.reserved);
    }
    w.extend_from_slice(&i.reserved);
    w
}

/// `EktNoiseEvent` as 8 words.
fn noise_words(n: &NoiseEvent) -> Vec<u32> {
    let mut w = f3_words(n.pos).to_vec();
    w.extend([n.loudness.to_bits(), n.radius.to_bits(), n.source_id]);
    w.extend_from_slice(&n.reserved);
    w
}

/// One `RECT` record as `spec/replay-v12.md` section 3 lays it out.
fn encode_think(words: &mut Vec<u32>, r: &Rec, t: &ThinkExt) {
    let flag = |on: bool, f: u32| if on { f } else { 0 };
    let flags = flag(r.modes.is_some(), 1)
        | flag(t.runs.is_some(), 4)
        | flag(t.outcomes.is_some(), 8)
        | flag(t.chosen.is_some(), 16)
        | flag(t.checked, 32);
    let in_len = if t.input_format == 0 {
        r.raw.len()
    } else {
        t.fixed.len()
    };
    let list_len = t.runs.as_ref().map_or(0, |(_, l)| l.len());
    words.extend_from_slice(&[
        0x5245_4354, // "RECT"
        r.cands.len() as u32,
        r.stride as u32,
        in_len as u32,
        r.sv as u32,
        (r.sv >> 32) as u32,
        flags,
        t.input_format,
        list_len as u32,
        0,
        0,
        0,
    ]);
    match t.input_format {
        0 => words.extend(r.raw.iter().map(|f| f.to_bits())),
        1 => words.extend(t.fixed.iter().map(|&v| v as i32 as u32)),
        _ => {
            for &v in &t.fixed {
                words.extend_from_slice(&[v as u32, (v as u64 >> 32) as u32]);
            }
        }
    }
    for c in &r.cands {
        words.extend(cand_words(c, 12));
    }
    for d in r.before.iter().chain(&r.after) {
        words.extend_from_slice(&[
            d.verb_id,
            d.action_id,
            d.target_id,
            d.waypoint_id,
            d.score.to_bits(),
        ]);
    }
    for m in r.modes.iter().flatten() {
        words.extend_from_slice(&[m.mode_id, m.mode_age_pulses, m.from_mode_id, m.transition]);
    }
    if let Some((runs, list)) = &t.runs {
        for run in runs {
            words.extend_from_slice(&[run.first, run.count]);
        }
        for c in list {
            words.extend_from_slice(&[c.id, c.action_id, c.score.to_bits()]);
            words.extend(c.features.iter().map(|f| f.to_bits()));
            words.push(c.token_slot_id);
        }
    }
    words.extend(t.chosen.iter().flatten());
    words.extend(t.outcomes.iter().flatten());
    let p = &r.report;
    words.extend_from_slice(&[
        p.rows_processed,
        p.rows_failed,
        p.rows_no_legal,
        p.trace_count,
        p.used_gpu,
        p.reserved,
        p.measured_cpu_ns as u32,
        (p.measured_cpu_ns >> 32) as u32,
        p.state_version as u32,
        (p.state_version >> 32) as u32,
    ]);
}

/// A replay file in `format` (1 to 7, or 12 with think records), written
/// field by field as `spec/replay-v7.md` and `spec/replay-v12.md`
/// describe, independently of `ReplayLog`.
pub fn encode_replay(
    format: u32,
    brain: &Brain,
    adapter: &str,
    recs: &[Rec],
    dropped: u32,
) -> Vec<u8> {
    let bb = brain.to_bytes();
    let mut words: Vec<u32> = Vec::new();
    for r in recs {
        for p in &r.perception {
            assert!(format >= 7, "perception records need format 7");
            words.extend_from_slice(&[
                0x5245_4350, // "RECP"
                p.inputs.len() as u32,
                p.noises.len() as u32,
                p.first_row,
            ]);
            words.extend(config_words(&p.config));
            words.extend(binding_words(&p.binding));
            for (k, inp) in p.inputs.iter().enumerate() {
                words.extend_from_slice(
                    &p.memory_words[k * MEMORY_ROW_WORDS..(k + 1) * MEMORY_ROW_WORDS],
                );
                words.extend(input_words(inp));
            }
            for n in &p.noises {
                words.extend(noise_words(n));
            }
        }
        if let Some(t) = &r.think {
            assert!(format >= 12, "think records need format 12");
            encode_think(&mut words, r, t);
            continue;
        }
        let marker = if r.modes.is_some() {
            assert!(format >= 6, "mode records need format 6");
            0x5245_434d // "RECM"
        } else {
            0x5245_4344 // "RECD"
        };
        words.extend_from_slice(&[
            marker,
            r.cands.len() as u32,
            r.stride as u32,
            r.raw.len() as u32,
            r.sv as u32,
            (r.sv >> 32) as u32,
        ]);
        words.extend(r.raw.iter().map(|f| f.to_bits()));
        for c in &r.cands {
            words.extend(cand_words(c, format));
        }
        for d in r.before.iter().chain(&r.after) {
            words.extend_from_slice(&[
                d.verb_id,
                d.action_id,
                d.target_id,
                d.waypoint_id,
                d.score.to_bits(),
            ]);
        }
        for m in r.modes.iter().flatten() {
            words.extend_from_slice(&[m.mode_id, m.mode_age_pulses, m.from_mode_id, m.transition]);
        }
        let p = &r.report;
        words.extend_from_slice(&[
            p.rows_processed,
            p.rows_failed,
            p.rows_no_legal,
            p.trace_count,
            p.used_gpu,
            p.reserved,
            p.measured_cpu_ns as u32,
            (p.measured_cpu_ns >> 32) as u32,
            p.state_version as u32,
            (p.state_version >> 32) as u32,
        ]);
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"UAEREPL1");
    out.extend_from_slice(&format.to_le_bytes());
    if format >= 2 {
        out.extend_from_slice(&DECISION_MATH_VERSION.to_le_bytes());
    }
    for v in [
        bb.len() as u32,
        adapter.len() as u32,
        recs.len() as u32,
        dropped,
        words.len() as u32,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&bb);
    out.extend_from_slice(adapter.as_bytes());
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Decide `calls` with a fresh thinker and keep everything a record holds
/// (each row's mode too, for a brain with modes).
fn record_calls(brain: &Brain, ad: &ObservationAdapter, calls: Vec<Call>) -> Vec<Rec> {
    let rows = calls.iter().map(|c| c.cands.len()).max().unwrap_or(1) as u32;
    let mut th = CpuThinker::new(brain, rows, 0).unwrap();
    calls
        .into_iter()
        .map(|c| {
            let mut after = c.before.clone();
            let mut report = th
                .think_batch(
                    brain,
                    c.sv,
                    Some(ad),
                    &c.rows,
                    c.stride,
                    &c.cands,
                    &mut after,
                    c.cands.len() as u32,
                )
                .unwrap();
            report.measured_cpu_ns = 0;
            let modes = brain.has_modes().then(|| th.row_modes().to_vec());
            Rec::plain(c, after, report, modes)
        })
        .collect()
}

/// Recorded calls of a small battle (8 targets and 16 verbs at most, so
/// every format can hold them).
fn small_battle(brain: &Brain, ad: &ObservationAdapter, pulses: u64, rows: usize) -> Vec<Rec> {
    let aggressive = brain.style_id("aggressive").unwrap_or(0);
    let mut rng = Rng(0x4e9);
    let calls = battle(brain, Some(ad), pulses, rows, |p, i| {
        let (r, mut c) = sample_row(&mut rng, p, i, aggressive);
        c.trace_sample = 0;
        (r, c)
    });
    record_calls(brain, ad, calls)
}

/// The engine's own log of `recs` (modes recorded when a record has them).
fn log_of(brain: &Brain, ad: &ObservationAdapter, recs: &[Rec], bytes: usize) -> ReplayLog {
    let rows = recs.iter().map(|r| r.cands.len()).max().unwrap_or(1) as u32;
    let mut log = ReplayLog::new(brain, ad, bytes, rows).unwrap();
    for r in recs {
        match &r.modes {
            Some(m) => log.record_modes(
                r.sv, &r.raw, r.stride, &r.cands, &r.before, &r.after, &r.report, m,
            ),
            None => log.record(
                r.sv, &r.raw, r.stride, &r.cands, &r.before, &r.after, &r.report,
            ),
        }
        .unwrap();
    }
    log
}

fn digest(decisions: impl IntoIterator<Item = Decision>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for d in decisions {
        for w in [
            d.verb_id,
            d.action_id,
            d.target_id,
            d.waypoint_id,
            d.score.to_bits(),
        ] {
            for b in w.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    h
}

fn replay_vector(out: &mut Out, name: &str, desc: &str, covers: &[&str], bytes: Vec<u8>) {
    let id = format!("replay/{name}");
    let file = format!("{name}.uaereplay");
    let mut e = Json::obj();
    let mut reference = Json::obj();
    match ReplayFile::from_bytes(&bytes) {
        Ok(f) => {
            let rep = f.replay().unwrap();
            e.set("status", 0u32);
            e.set("report", replay_report_json(&rep));
            reference.set(
                "format_version",
                u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            );
            reference.set("math_version", f.math_version);
            reference.set("records", f.records.len());
            reference.set(
                "mode_records",
                f.records.iter().filter(|r| r.modes.is_some()).count(),
            );
            reference.set(
                "perception_records",
                f.records.iter().map(|r| r.perception.len()).sum::<usize>(),
            );
            reference.set(
                "think_records",
                f.records.iter().filter(|r| r.think.is_some()).count(),
            );
            reference.set(
                "after_digest_fnv1a64",
                format!(
                    "{:#018x}",
                    digest(f.records.iter().flat_map(|r| r.after.iter().copied()))
                ),
            );
        }
        Err(err) => {
            e.set("status", status_of(&err));
            reference.set("message", err.to_string());
        }
    }
    let v = head(&id, "replay", desc, covers)
        .with("file", file.as_str())
        .with("bytes", bytes.len())
        .with("expect", e)
        .with("reference", reference);
    out.put("replay", &id, v);
    out.files.push((format!("vectors/replay/{file}"), bytes));
}

/// The modes brain behind adapter fields `fa`, `fb`, `fc` (a replay needs
/// an adapter).
const MODES_ADAPTER: &str = "schema_version = 1\nmap fa -> a\nmap fb -> b\nmap fc -> c\n";

/// The perception brain: features fed by the memory helpers through its
/// adapter (`perceive.<output>` fields), target features `familiarity` and
/// `threat`.
pub const PERCEPTION_BRAIN: &str = "brain_version = 1
schema_version = 1
min_format = 15
confidence_threshold = 0.2
safe_action = hold
survive_action = flee
features = suspicion, seen, heard, hp, searched
target_features = familiarity, threat
range suspicion 0 1
range hp 0 1
target_range threat 0 1

action hold
  bias 0.5
action investigate
  feature suspicion 3.0 curve step at=0.3
  feature heard 2.0
  feature searched -1.0
action attack
  feature seen 4.0
  feature hp 0.5
  target threat 2.0
  target familiarity -1.0
action flee
  feature hp -3.0
  feature seen 1.0
";

/// Its adapter: perception outputs and the game's own health field.
pub const PERCEPTION_ADAPTER: &str = "schema_version = 1
map perceive.suspicion -> suspicion
map perceive.seen -> seen
map perceive.heard_noise -> heard
map health -> hp scale=0.01 default=1
map perceive.searched_nearby -> searched
";

/// The world of the perception scenario at pulse `p`: three guards and a
/// player walking past them, a noise every few pulses, a hit at pulse 5.
fn perception_world(p: u32) -> (Vec<PerceiveInput>, Vec<NoiseEvent>) {
    let px = -12.0 + p as f32 * 2.5;
    let player = |light: f32, cover: f32, occluded: u32| PerceiveTarget {
        target_id: 7,
        hostile: 1,
        occluded,
        pos: [px, 0.0, 3.0],
        light,
        cover,
        reserved: [0; 2],
    };
    let friend = PerceiveTarget {
        target_id: 3,
        hostile: 0,
        occluded: 0,
        pos: [1.0, 0.0, 1.0],
        light: 1.0,
        cover: 0.0,
        reserved: [0; 2],
    };
    let mut inputs = vec![
        PerceiveInput {
            row: 0,
            pos: [0.0, 0.0, 0.0],
            facing: [0.0, 0.0, 1.0],
            target_count: 2,
            ..PerceiveInput::default()
        },
        PerceiveInput {
            row: 2,
            flags: u32::from(p >= 4),
            pos: [6.0, 0.0, -2.0],
            facing: [-1.0, 0.0, 0.0],
            hearing: 0.75,
            target_count: 1,
            ..PerceiveInput::default()
        },
        PerceiveInput {
            row: 1,
            pos: [-4.0, 0.0, 8.0],
            facing: [1.0, 0.0, -1.0],
            target_count: 1,
            damage: if p == 5 { 0.4 } else { 0.0 },
            damage_from: if p == 5 { 7 } else { NO_ID },
            ..PerceiveInput::default()
        },
    ];
    inputs[0].targets[0] = player(
        0.5 + 0.05 * p as f32,
        if p.is_multiple_of(3) { 0.5 } else { 0.0 },
        0,
    );
    inputs[0].targets[1] = friend;
    inputs[1].targets[0] = player(0.2, 0.0, u32::from(p % 4 == 1));
    inputs[2].targets[0] = player(1.0, 0.25, 0);
    let noises = if p % 3 == 1 {
        vec![
            NoiseEvent {
                pos: [px, 0.0, 3.0],
                loudness: 0.8,
                radius: 15.0,
                source_id: 7,
                reserved: [0; 2],
            },
            NoiseEvent {
                pos: [20.0, 0.0, 20.0],
                loudness: 1.0,
                radius: 4.0,
                source_id: NO_ID,
                reserved: [0; 2],
            },
        ]
    } else {
        Vec::new()
    };
    (inputs, noises)
}

/// The perception scenario recorded: each pulse a recorded perceive call
/// feeds the think call's rows (features and target features), then the
/// call is recorded. Returns the engine's log and the calls as the spec
/// encoder sees them (memory rows before each perceive taken from the
/// engine's file, every other word from here).
fn perception_replay(pulses: u32) -> (ReplayLog, Brain, ObservationAdapter, Vec<Rec>) {
    let brain = Brain::from_text(PERCEPTION_BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(PERCEPTION_ADAPTER, &brain).unwrap();
    let cfg = MemoryConfig::default();
    let binding = PerceptionBinding::from_adapter(&brain, &ad);
    let mut mem = MemoryTable::new(&cfg, 3).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 20, 3).unwrap();
    let mut th = CpuThinker::new(&brain, 3, 0).unwrap();
    let stride = ad.num_fields() as usize;
    let mut live = vec![none_dec(); 3];
    let mut recs = Vec::new();
    for p in 0..pulses {
        let (inputs, noises) = perception_world(p);
        let snapshot = mem.clone();
        mem.perceive_recorded(&mut log, &binding, 0, &inputs, &noises)
            .unwrap();
        check_memory_rows(&snapshot, &inputs);
        let mut raw = vec![0.0f32; 3 * stride];
        for (i, r) in raw.chunks_mut(stride).enumerate() {
            r[ad.field_id("health").unwrap() as usize] = 100.0 - (p * 7 + i as u32 * 13) as f32;
        }
        let order: Vec<u32> = inputs.iter().map(|i| i.row).collect();
        mem.write_features(&binding, &order, &mut raw, stride)
            .unwrap();
        let mut cands: Vec<NpcCandidates> = (0..3)
            .map(|i| {
                let mut c = cand(40 + i, &[0, 1, 2, 3]);
                c.trace_sample = 0;
                c.target_mask = 0b11;
                c.target_ids[..2].copy_from_slice(&[7, 3]);
                c.target_scores[..2].copy_from_slice(&[0.25, 0.0]);
                c.last_verb_id = live[i as usize].action_id;
                c
            })
            .collect();
        mem.write_target_features(&binding, &order, &mut cands)
            .unwrap();
        let before = live.clone();
        let mut after = live.clone();
        let mut report = th
            .think_batch(
                &brain,
                300 + u64::from(p),
                Some(&ad),
                &raw,
                stride,
                &cands,
                &mut after,
                3,
            )
            .unwrap();
        report.measured_cpu_ns = 0;
        log.record(
            300 + u64::from(p),
            &raw,
            stride,
            &cands,
            &before,
            &after,
            &report,
        )
        .unwrap();
        live = after.clone();
        recs.push(Rec {
            sv: 300 + u64::from(p),
            stride,
            raw,
            cands,
            before,
            after,
            report,
            modes: None,
            perception: vec![PRec {
                config: cfg,
                binding,
                first_row: 0,
                memory_words: Vec::new(), // filled from the engine's file below
                inputs,
                noises,
            }],
            think: None,
        });
    }
    let file = ReplayFile::from_bytes(&log.to_bytes()).unwrap();
    for (r, f) in recs.iter_mut().zip(&file.records) {
        r.perception[0].memory_words = f.perception[0].memory_words.clone();
    }
    (log, brain, ad, recs)
}

/// A memory row decoded as `spec/perception-v1.md` lays it out.
struct SpecRow {
    pulses: u32,
    suspicion: f32,
    has_last_known: u32,
    last_target_id: u32,
    last_kind: u32,
    last_known: [f32; 3],
    outputs: [f32; 10],
    stim_next: u32,
    stim_len: u32,
    stimuli: Vec<[u32; 8]>,
    searched: Vec<([i32; 3], f32)>,
    known: Vec<(u32, f32, f32, u32)>,
}

fn spec_row(w: &[u32]) -> SpecRow {
    assert_eq!(w.len(), MEMORY_ROW_WORDS);
    let f = |i: usize| f32::from_bits(w[i]);
    let searched_len = w[88] as usize;
    let known_len = w[153] as usize;
    SpecRow {
        pulses: w[0],
        suspicion: f(1),
        has_last_known: w[2],
        last_target_id: w[3],
        last_kind: w[4],
        last_known: [f(5), f(6), f(7)],
        // w[8] last_age, w[9..12] the NPC's position
        outputs: std::array::from_fn(|k| f(12 + k)),
        stim_next: w[22],
        stim_len: w[23],
        stimuli: (0..8)
            .map(|k| std::array::from_fn(|j| w[24 + k * 8 + j]))
            .collect(),
        searched: (0..searched_len)
            .map(|k| {
                let b = 89 + k * 4;
                ([w[b] as i32, w[b + 1] as i32, w[b + 2] as i32], f(b + 3))
            })
            .collect(),
        known: (0..known_len)
            .map(|k| {
                let b = 154 + k * 4;
                (w[b], f(b + 1), f(b + 2), w[b + 3])
            })
            .collect(),
    }
}

/// The spec's memory-row layout read from the engine's file agrees with
/// what the table's public API says about the same row.
fn check_memory_rows(table: &MemoryTable, inputs: &[PerceiveInput]) {
    let mut log = ReplayLog::new(
        &Brain::from_text(PERCEPTION_BRAIN).unwrap(),
        &ObservationAdapter::from_text(
            PERCEPTION_ADAPTER,
            &Brain::from_text(PERCEPTION_BRAIN).unwrap(),
        )
        .unwrap(),
        1 << 20,
        1,
    )
    .unwrap();
    let mut t = table.clone();
    t.perceive_recorded(&mut log, &PerceptionBinding::default(), NO_ID, inputs, &[])
        .unwrap();
    // The record holds the rows before the call: compare with `table`.
    let bytes = legacy(&log);
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let n = words.len();
    let rec_words = 4 + 32 + 16 + inputs.len() * (MEMORY_ROW_WORDS + 56);
    let rec = &words[n - rec_words..];
    assert_eq!(rec[0], 0x5245_4350);
    for (k, inp) in inputs.iter().enumerate() {
        let b = 4 + 32 + 16 + k * (MEMORY_ROW_WORDS + 56);
        let r = spec_row(&rec[b..b + MEMORY_ROW_WORDS]);
        let v = table.view(inp.row).unwrap();
        assert_eq!(r.pulses, v.pulses);
        assert_eq!(r.has_last_known, v.has_last_known);
        assert_eq!(r.last_target_id, v.last_target_id);
        assert_eq!(r.last_kind, v.last_kind);
        assert_eq!(f3_words(r.last_known), f3_words(v.last_known));
        assert_eq!(r.suspicion.to_bits(), v.outputs[0].to_bits());
        for k in 0..10 {
            assert_eq!(r.outputs[k].to_bits(), v.outputs[k].to_bits());
        }
        assert_eq!(r.stim_len, v.stimulus_count);
        for i in 0..r.stim_len {
            let s = table.stimulus(inp.row, i).unwrap().unwrap();
            let slot = (r.stim_next as usize + 8 - 1 - i as usize) % 8;
            let w = r.stimuli[slot];
            assert_eq!(
                [w[0], w[1], w[2], w[3], w[4], w[5], w[6]],
                [
                    s.kind,
                    s.source_id,
                    s.pos[0].to_bits(),
                    s.pos[1].to_bits(),
                    s.pos[2].to_bits(),
                    s.strength.to_bits(),
                    s.age_pulses
                ]
            );
        }
        let spots = table.searched(inp.row).unwrap();
        assert_eq!(r.searched.len(), spots.len());
        for (a, b) in r.searched.iter().zip(spots) {
            assert_eq!((a.0, a.1.to_bits()), (b.cell, b.weight.to_bits()));
        }
        assert_eq!(r.known.len() as u32, v.known_count);
        for &(id, fam, thr, age) in &r.known {
            let k = table.known_target(inp.row, id).unwrap().unwrap();
            assert_eq!(
                (fam.to_bits(), thr.to_bits(), age),
                (k.familiarity.to_bits(), k.threat.to_bits(), k.age_pulses)
            );
        }
    }
}

/// The modes battle the replay vectors record: 6 NPCs behind
/// [`MODES_ADAPTER`].
fn modes_replay_calls(pulses: u64) -> (Brain, ObservationAdapter, Vec<Rec>) {
    let brain = Brain::from_text(&modes_brain()).unwrap();
    let ad = ObservationAdapter::from_text(MODES_ADAPTER, &brain).unwrap();
    let mut rng = Rng(0x30de);
    let calls = battle(&brain, Some(&ad), pulses, 6, |p, i| {
        let (r, mut c) = modes_row(&mut rng, p, i);
        c.trace_sample = 0;
        (r, c)
    });
    let recs = record_calls(&brain, &ad, calls);
    (brain, ad, recs)
}

/// The log's file in the format of its records before format 13: what the
/// format-12 writer wrote (`expand_replay` of the engine's format-13 file).
fn legacy(log: &ReplayLog) -> Vec<u8> {
    let compact = log.to_bytes();
    let old = ekit_core::expand_replay(&compact).unwrap();
    // The spec's frame decoder gives back the same records word for word.
    let words = u32::from_le_bytes(old[32..36].try_into().unwrap()) as usize;
    assert_eq!(spec_expand13(&compact), old[old.len() - 4 * words..]);
    old
}

/// The spec encoder against `ReplayLog::to_bytes` for every record kind
/// the engine writes (the vectors are generated from the same calls): the
/// engine writes format 13, which expands, by the engine and by the
/// spec's own frame decoder, to exactly what the spec encoder writes.
pub fn spec_encoder_matches_engine() {
    let brain = Brain::from_text(&curved_sample()).unwrap();
    let ad = ObservationAdapter::from_text(SAMPLE_ADAPTER, &brain).unwrap();
    let recs = small_battle(&brain, &ad, 4, 6);
    assert_eq!(
        legacy(&log_of(&brain, &ad, &recs, 1 << 20)),
        encode_replay(6, &brain, &ad.to_text(&brain), &recs, 0),
        "plain records (RECD, format 6)"
    );
    // A ring that wrapped and dropped records holds the latest ones (the
    // smallest ring that takes a record: it keeps one).
    let min = (4..1 << 16)
        .step_by(4)
        .find(|&c| ReplayLog::new(&brain, &ad, c, 6).is_ok())
        .unwrap();
    let wrapped = log_of(&brain, &ad, &recs, min);
    let k = wrapped.dropped() as usize;
    assert!(k > 0);
    assert_eq!(
        legacy(&wrapped),
        encode_replay(6, &brain, &ad.to_text(&brain), &recs[k..], k as u32),
        "a wrapped ring"
    );
    let (mbrain, mad, mrecs) = modes_replay_calls(8);
    assert_eq!(
        legacy(&log_of(&mbrain, &mad, &mrecs, 1 << 20)),
        encode_replay(6, &mbrain, &mad.to_text(&mbrain), &mrecs, 0),
        "mode records (RECM, format 6)"
    );
    let (plog, pbrain, pad, precs) = perception_replay(8);
    assert_eq!(
        legacy(&plog),
        encode_replay(7, &pbrain, &pad.to_text(&pbrain), &precs, 0),
        "perception records (RECP, format 7)"
    );
}

/// The records of a format-13 file as format-12 words, decoded straight
/// from `spec/replay-v13.md` sections 2 and 3 (independent of the
/// engine's decoder; it trusts its input).
fn spec_expand13(file: &[u8]) -> Vec<u8> {
    let u32_at = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    assert_eq!(u32_at(file, 8), 13);
    let body = file.len() - 4 * u32_at(file, 32) as usize;
    let varint = |b: &[u8], at: &mut usize| {
        let (mut v, mut s) = (0u32, 0);
        loop {
            let x = b[*at];
            *at += 1;
            v |= u32::from(x & 0x7f) << s;
            s += 7;
            if x & 0x80 == 0 {
                return v;
            }
        }
    };
    // Bases by class (decision, perception, life event), by section.
    let mut bases: [Vec<Vec<u32>>; 3] = Default::default();
    let mut words: Vec<u32> = Vec::new();
    let mut at = body;
    while at < file.len() {
        assert_eq!(u32_at(file, at), 0x5245_435a);
        let marker = u32_at(file, at + 4);
        if marker == 0x5245_434b {
            // RECK: the checksum frame, the file's last 48 bytes: SHA-256
            // of every byte before it, the header's `words` read as 0.
            assert_eq!(
                (at + 48, u32_at(file, at + 8), u32_at(file, at + 12)),
                (file.len(), 0, 32)
            );
            let mut before = file[..at].to_vec();
            before[32..36].fill(0);
            assert_eq!(ekit_core::sha256::sha256(&before), file[at + 16..]);
            break;
        }
        if u32_at(file, at + 8) & 1 != 0 {
            bases = Default::default();
        }
        let n = u32_at(file, at + 12) as usize;
        let class = match marker {
            0x5245_4350 => 1,
            0x5245_434f => 2,
            _ => 0,
        };
        let (mut p, end) = (at + 16, at + 16 + n);
        let mut s = 0;
        while p < end {
            let len = varint(file, &mut p) as usize;
            let mode = file[p];
            p += 1;
            if bases[class].len() <= s {
                bases[class].resize(s + 1, Vec::new());
            }
            let base = bases[class][s].clone();
            let b = |i: usize| base.get(i).copied().unwrap_or(0);
            let mut sec = Vec::with_capacity(len);
            if mode == 1 {
                for _ in 0..len {
                    sec.push(u32_at(file, p));
                    p += 4;
                }
            }
            while sec.len() < len {
                let z = varint(file, &mut p) as usize;
                let k = varint(file, &mut p) as usize;
                for _ in 0..z {
                    sec.push(b(sec.len()));
                }
                let mut j = 0;
                while j < k {
                    let tag = file[p];
                    p += 1;
                    for c in [tag & 15, tag >> 4].into_iter().take((k - j).min(2)) {
                        // Classes 1 to 4: low bytes; 5 to 7: high bytes; 8: all ones.
                        let (nb, shift) = match c {
                            0 | 8 => (0, 0),
                            1..=4 => (c as usize, 0),
                            _ => (c as usize - 4, 32 - 8 * (c as u32 - 4)),
                        };
                        let mut w = [0u8; 4];
                        w[..nb].copy_from_slice(&file[p..p + nb]);
                        p += nb;
                        let x = if c == 8 {
                            u32::MAX
                        } else {
                            u32::from_le_bytes(w) << shift
                        };
                        sec.push(b(sec.len()) ^ x);
                    }
                    j += 2;
                }
            }
            words.extend_from_slice(&sec);
            bases[class][s] = sec;
            s += 1;
        }
        at += (16 + n).div_ceil(4) * 4;
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Four `ekt_think` calls of the sample role with options, recorded with
/// `ReplayLog::record_think`; the spec encoder must write the same bytes.
fn think_replay() -> (Brain, ObservationAdapter, Vec<Rec>) {
    let brain = Brain::from_text(
        &SAMPLE_BRAIN
            .replacen(
                "  target distance -0.5\n",
                "  target distance -0.5 curve logistic mid=2 k=1.5\n",
                1,
            )
            .replacen(
                "  target threat -1.0\n",
                "  target threat -1.0\n  min_commit 3\n  cooldown 2\n",
                1,
            ),
    )
    .unwrap();
    let ad = ObservationAdapter::from_text(SAMPLE_ADAPTER, &brain).unwrap();
    let n = 16;
    let mut rng = Rng(0x0012_7ec7);
    let mut th = CpuThinker::new(&brain, n as u32, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 22, n as u32).unwrap();
    let mut recs = Vec::new();
    let mut live = vec![none_dec(); n];
    for p in 0..4u64 {
        let mut c = sample_args_call(&mut rng, 140 + p, n);
        c.before = live.clone();
        let runs = sample_candidates(&mut rng, n, &[2, 0, 7, 12]);
        let outcomes: Vec<u32> = (0..n).map(|i| ((i + p as usize) % 4) as u32).collect();
        let (fmt, fixed): (u32, Vec<i64>) = match p {
            1 | 3 => (
                1,
                c.rows
                    .iter()
                    .map(|&x| (f64::from(x) * 65536.0) as i64)
                    .collect(),
            ),
            2 => (
                2,
                c.rows
                    .iter()
                    .enumerate()
                    .map(|(k, &x)| {
                        (f64::from(x) * 65536.0) as i64 * if k % 5 == 0 { 7_000_003 } else { 1 }
                    })
                    .collect(),
            ),
            _ => (0, Vec::new()),
        };
        let q16: Vec<i32> = fixed.iter().map(|&v| v as i32).collect();
        let inputs = match fmt {
            0 => Inputs::F32(&c.rows),
            1 => Inputs::Q16_16(&q16),
            _ => Inputs::Q48_16(&fixed),
        };
        let ext = ThinkExt {
            input_format: fmt,
            fixed: fixed.clone(),
            runs: (p != 2).then(|| runs.clone()),
            outcomes: (p != 0).then(|| outcomes.clone()),
            chosen: None,
            checked: p == 3,
        };
        let mut dec = c.before.clone();
        let mut idx = vec![0u32; n];
        let mut args = ThinkArgs::new(&c.cands, inputs)
            .adapter(&ad, c.stride)
            .state_version(c.sv);
        if let Some((r, l)) = &ext.runs {
            args = args.candidates(r, l);
        }
        if let Some(o) = &ext.outcomes {
            args = args.outcomes(o);
        }
        let mut report = th
            .think(&brain, args, ThinkOut::new(&mut dec).candidate(&mut idx))
            .unwrap();
        report.measured_cpu_ns = 0;
        let ext = ThinkExt {
            chosen: (p != 3 && ext.runs.is_some()).then(|| idx.clone()),
            ..ext
        };
        let mut call =
            ekit_core::ThinkCall::new(c.sv, inputs, c.stride, &c.cands, &c.before, &dec, &report)
                .checked(ext.checked);
        if let Some((r, l)) = &ext.runs {
            call = call.candidates(r, l);
        }
        if let Some(o) = &ext.outcomes {
            call = call.outcomes(o);
        }
        if let Some(ch) = &ext.chosen {
            call = call.out_candidate(ch);
        }
        log.record_think(&call).unwrap();
        live = dec.clone();
        recs.push(Rec {
            sv: c.sv,
            stride: c.stride,
            raw: if fmt == 0 { c.rows } else { Vec::new() },
            cands: c.cands,
            before: c.before,
            after: dec,
            report,
            modes: None,
            perception: Vec::new(),
            think: Some(ext),
        });
    }
    assert_eq!(
        legacy(&log),
        encode_replay(12, &brain, &ad.to_text(&brain), &recs, 0),
        "the spec's RECT layout differs from ReplayLog::to_bytes"
    );
    (brain, ad, recs)
}

fn format14_squad_routine_replay() -> Vec<u8> {
    const BRAIN_SRC: &str = "\
brain_version = 1
schema_version = 1
min_format = 17
confidence_threshold = 0.0
safe_action = hold
survive_action = hold
features = threat, fatigue, leadership
target_features = quality
modes = calm, combat

role leader max 1 prefer leadership
role rifleman
token engage_slot max 1 per_target
need rest decay 0.10 satisfied_by hold 0.20

action hold
  bias 0.2
  need rest 1.0

action engage
  bias 0.5
  feature threat 1.0
  target quality 1.0
  needs_token engage_slot

mode combat
  bias engage 0.3

transition calm -> combat when threat > 0.5
";
    const AD_SRC: &str = "\
schema_version = 1
map threat     -> threat     scale=1.0 bias=0.0 default=0.0
map fatigue    -> fatigue    scale=1.0 bias=0.0 default=0.0
map leadership -> leadership scale=1.0 bias=0.0 default=0.0
";
    let brain = Brain::from_text(BRAIN_SRC).unwrap();
    let ad = ObservationAdapter::from_text(AD_SRC, &brain).unwrap();
    let hold = brain.verb_id("hold").unwrap();
    let engage = brain.verb_id("engage").unwrap();
    let mut th = CpuThinker::new(&brain, 4, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 20, 2).unwrap();

    let inputs = [0.875f32, 0.125, 0.75, 0.875, 0.125, 0.25];
    let mut npcs = [
        NpcCandidates {
            npc_id: 10,
            legal_count: 2,
            ..NpcCandidates::default()
        },
        NpcCandidates {
            npc_id: 20,
            legal_count: 2,
            ..NpcCandidates::default()
        },
    ];
    npcs[0].legal_verbs[..2].copy_from_slice(&[hold, engage]);
    npcs[1].legal_verbs[..2].copy_from_slice(&[hold, engage]);

    let make_cand = |id: u32, slot: u32, q: f32| Candidate {
        id,
        action_id: engage,
        score: 0.5,
        features: [q, 0.0, 0.0, 0.0],
        token_slot_id: slot,
    };
    let list = [
        make_cand(1001, 500, 1.0),
        make_cand(1002, 501, 0.5),
        make_cand(2001, 500, 1.0),
        make_cand(2002, 501, 0.5),
    ];
    let runs = [
        CandidateRun { first: 0, count: 2 },
        CandidateRun { first: 2, count: 2 },
    ];
    let outcomes = [ekit_core::OUTCOME_NONE, ekit_core::OUTCOME_NONE];

    // Pre-claim slot 500 on a shared board so the recorded claim list is non-empty.
    let mut board = ekit_core::SharedTokenBoard::with_capacity(8);
    let mut pre_th = CpuThinker::new(&brain, 2, 0).unwrap();
    let mut pre_sq = [ekit_core::SquadRow {
        squad_id: 6,
        ..ekit_core::SquadRow::default()
    }];
    let mut pre_dec = [none_dec()];
    let pre_list = [make_cand(9001, 500, 1.0)];
    let pre_runs = [CandidateRun { first: 0, count: 1 }];
    pre_th
        .think(
            &brain,
            ThinkArgs::new(&npcs[..1], &inputs[..3])
                .adapter(&ad, 3)
                .candidates(&pre_runs, &pre_list)
                .squad(&mut pre_sq, Some(&mut board)),
            ThinkOut::new(&mut pre_dec),
        )
        .unwrap();
    let claims_before = board.claims().to_vec();

    let mut squad = [
        ekit_core::SquadRow {
            squad_id: 7,
            ..ekit_core::SquadRow::default()
        },
        ekit_core::SquadRow {
            squad_id: 7,
            ..ekit_core::SquadRow::default()
        },
    ];
    let squad_before = squad;
    let mut routine = [
        ekit_core::RoutineRow {
            needs: [0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ..ekit_core::RoutineRow::default()
        },
        ekit_core::RoutineRow {
            needs: [0.375, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ..ekit_core::RoutineRow::default()
        },
    ];
    let routine_before = routine;
    let mut orders = ekit_core::OrderBoard::new(2).unwrap();
    let board_before = orders.slots().to_vec();

    let before = [none_dec(); 2];
    let mut live = before;
    let mut chosen = [NO_ID; 2];
    let rep = th
        .think(
            &brain,
            ThinkArgs::new(&npcs, &inputs[..])
                .adapter(&ad, 3)
                .state_version(1)
                .candidates(&runs, &list)
                .outcomes(&outcomes)
                .squad(&mut squad, Some(&mut board))
                .routine(&mut routine, Some(&mut orders), 5)
                .checked(true),
            ThinkOut::new(&mut live).candidate(&mut chosen),
        )
        .unwrap();
    let call = ekit_core::ThinkCall::new(1, &inputs[..], 3, &npcs, &before, &live, &rep)
        .candidates(&runs, &list)
        .outcomes(&outcomes)
        .out_candidate(&chosen)
        .modes(th.row_modes())
        .squad(ekit_core::ThinkCallSquad::new(&squad_before, &squad).shared_claims(&claims_before))
        .routine(ekit_core::ThinkCallRoutine {
            pulse: 5,
            before: &routine_before,
            after: &routine,
            board: &board_before,
        })
        .checked(true);
    log.record_think(&call).unwrap();
    log.to_bytes()
}

fn brain_16_targets_conformance() -> String {
    let mut s = String::from(
        "brain_version = 1\n\
         schema_version = 1\n\
         min_format = 20\n\
         confidence_threshold = 0.0\n\
         safe_action = hold\n\
         survive_action = hold\n\
         features = health, danger, cover\n\
         styles = calm, fierce\n\
         target_features = tf0, tf1, tf2, tf3, tf4, tf5, tf6, tf7, tf8, tf9, tf10, tf11, tf12, tf13, tf14, tf15\n\
         action hold\n\
           bias 0.0\n\
         action engage\n\
           bias 0.25\n\
           feature health 0.2\n\
           feature danger -0.1\n",
    );
    for k in 0..16 {
        s.push_str(&format!("  target tf{k} {}\n", 0.05 * (k + 1) as f32));
    }
    s.push_str("  target tf15 0.9 curve clamp lo=0 hi=4\n");
    // Replace duplicate tf15 line cleanly:
    s = s.replacen(
        "  target tf15 0.8\n  target tf15 0.9 curve clamp lo=0 hi=4\n",
        "  target tf15 0.9 curve clamp lo=0 hi=4\n",
        1,
    );
    s.push_str(
        "style fierce\n  engage bias 0.5\n  engage target tf15 1.25\n  engage target tf4 -0.25\n",
    );
    s
}

fn format15_target_side_replay() -> Vec<u8> {
    let brain = Brain::from_text(&brain_16_targets_conformance()).unwrap();
    let ad = ObservationAdapter::from_text(
        "schema_version = 1\nmap health -> health\nmap danger -> danger\nmap cover -> cover\n",
        &brain,
    )
    .unwrap();
    let mut th = CpuThinker::new(&brain, 4, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 20, 4).unwrap();
    let none_dec = || Decision {
        verb_id: NO_ID,
        action_id: NO_ID,
        target_id: NO_ID,
        waypoint_id: NO_ID,
        score: 0.0,
    };

    // Call 1: slot-based row_extra_features.
    let mut npcs1 = [cand(1, &[0, 1]), cand(2, &[0, 1])];
    for (r, npc) in npcs1.iter_mut().enumerate() {
        npc.style_id = r as u32 % 2;
        npc.target_mask = 0b11;
        npc.target_ids[0] = 100 + r as u32 * 10;
        npc.target_ids[1] = 101 + r as u32 * 10;
        npc.target_scores[0] = 0.2;
        npc.target_scores[1] = 0.1;
        npc.target_features[..8].copy_from_slice(&[0.5; 8]);
    }
    let inputs1 = [0.8f32, 0.2, 0.5, 0.4, 0.7, 0.1];
    let mut row_extra1 = vec![0.25f32; 2 * 32 * 12];
    row_extra1[12 + 11] = 3.0;
    let ex1 = ekit_core::ExtraTargetFeatures {
        count: 12,
        row_features: &row_extra1,
        cand_features: &[],
    };
    let before1 = [none_dec(); 2];
    let mut after1 = before1;
    let rep1 = th
        .think(
            &brain,
            ThinkArgs::new(&npcs1, &inputs1[..])
                .adapter(&ad, 3)
                .state_version(1)
                .with_extra_target_features(ex1)
                .checked(true),
            ThinkOut::new(&mut after1),
        )
        .unwrap();
    log.record_think(
        &ekit_core::ThinkCall::new(1, &inputs1[..], 3, &npcs1, &before1, &after1, &rep1)
            .checked(true)
            .extra_target_features(ex1),
    )
    .unwrap();

    // Call 2: candidate_list + cand_extra_features.
    let runs2 = [
        CandidateRun { first: 0, count: 2 },
        CandidateRun { first: 2, count: 1 },
    ];
    let list2 = [
        Candidate {
            id: 500,
            action_id: NO_ID,
            score: 0.1,
            features: [0.3, 0.2, 0.1, 0.0],
            token_slot_id: 0,
        },
        Candidate {
            id: 501,
            action_id: NO_ID,
            score: 0.1,
            features: [0.3, 0.2, 0.1, 0.0],
            token_slot_id: 0,
        },
        Candidate {
            id: 600,
            action_id: NO_ID,
            score: 0.5,
            features: [0.4, 0.1, 0.2, 0.1],
            token_slot_id: 0,
        },
    ];
    let mut cand_extra2 = vec![0.1f32; 3 * 12];
    cand_extra2[12 + 11] = 3.5;
    let ex2 = ekit_core::ExtraTargetFeatures {
        count: 12,
        row_features: &[],
        cand_features: &cand_extra2,
    };
    let inputs2 = [0.6f32, 0.3, 0.4, 0.9, 0.1, 0.8];
    let before2 = after1;
    let mut after2 = before2;
    let mut chosen2 = [NO_ID; 2];
    let rep2 = th
        .think(
            &brain,
            ThinkArgs::new(&npcs1, &inputs2[..])
                .adapter(&ad, 3)
                .state_version(2)
                .candidates(&runs2, &list2)
                .with_extra_target_features(ex2)
                .checked(true),
            ThinkOut::new(&mut after2).candidate(&mut chosen2),
        )
        .unwrap();
    log.record_think(
        &ekit_core::ThinkCall::new(2, &inputs2[..], 3, &npcs1, &before2, &after2, &rep2)
            .candidates(&runs2, &list2)
            .out_candidate(&chosen2)
            .checked(true)
            .extra_target_features(ex2),
    )
    .unwrap();
    log.to_bytes()
}

fn replay_vectors(out: &mut Out) {
    let brain = Brain::from_text(&curved_sample()).unwrap();
    let ad = ObservationAdapter::from_text(SAMPLE_ADAPTER, &brain).unwrap();
    let ad_text = ad.to_text(&brain);
    let recs = small_battle(&brain, &ad, 4, 6);

    // A log without modes or perception is written as format 6.
    let from_log = legacy(&log_of(&brain, &ad, &recs, 1 << 20));
    assert_eq!(
        from_log,
        encode_replay(6, &brain, &ad_text, &recs, 0),
        "the spec's replay layout (format 6) differs from ReplayLog::to_bytes"
    );
    replay_vector(
        out,
        "format6-battle",
        "A replay log of 4 calls of 6 NPCs as the engine writes it today (format 6, decision math 3, plain RECD records): header, embedded binary brain, adapter text, records.",
        &["replay format 6", "replay header", "replay record"],
        from_log,
    );
    for f in [1u32, 2, 3, 4, 5] {
        replay_vector(
            out,
            &format!("format{f}-battle"),
            &format!("The same calls written in replay format {f}: older files are still read (narrower candidate rows are widened, missing fields read as their defaults)."),
            &[&format!("replay format {f}"), "replay compatibility"],
            encode_replay(f, &brain, &ad_text, &recs, 0),
        );
    }
    // A ring that dropped its oldest records (as the format-6 writer wrote
    // a ring of two records).
    replay_vector(
        out,
        "format6-dropped",
        "A ring too small for every call: the oldest records were dropped and the header counts them.",
        &["replay format 6", "replay dropped"],
        encode_replay(6, &brain, &ad_text, &recs[2..], 2),
    );
    // A record whose stored decision differs from what the pair decides.
    let mut tampered: Vec<Rec> = small_battle(&brain, &ad, 3, 6);
    tampered[1].after[4].score = f32::from_bits(tampered[1].after[4].score.to_bits() ^ 1);
    replay_vector(
        out,
        "format6-mismatch",
        "One stored decision is one bit off: the check names record 1, row 4.",
        &["replay format 6", "replay mismatch"],
        encode_replay(6, &brain, &ad_text, &tampered, 0),
    );

    // Modes: RECM records carry each row's mode after the call.
    let (mbrain, mad, mrecs) = modes_replay_calls(8);
    let mad_text = mad.to_text(&mbrain);
    let mlog = legacy(&log_of(&mbrain, &mad, &mrecs, 1 << 20));
    assert_eq!(
        mlog,
        encode_replay(6, &mbrain, &mad_text, &mrecs, 0),
        "the spec's RECM layout differs from ReplayLog::to_bytes"
    );
    replay_vector(
        out,
        "format6-modes",
        "A brain with modes recorded with ekt_replay_record_modes: RECM records store each row's mode after the call (mode, age, the mode before, the transition), and the check re-decides them bit for bit.",
        &["replay format 6", "replay modes", "modes"],
        mlog,
    );
    let mut mt: Vec<Rec> = modes_replay_calls(8).2;
    let r = mt
        .iter_mut()
        .find(|r| r.modes.as_ref().unwrap()[2].transition != 0)
        .unwrap();
    r.modes.as_mut().unwrap()[2].mode_age_pulses += 1;
    replay_vector(
        out,
        "format6-mode-mismatch",
        "One stored mode age is off by one: the record mismatches at row 2 although every decision matches.",
        &["replay format 6", "replay modes", "replay mismatch"],
        encode_replay(6, &mbrain, &mad_text, &mt, 0),
    );

    // Perception: RECP records before the call they feed.
    let (plog, pbrain, pad, precs) = perception_replay(8);
    let pad_text = pad.to_text(&pbrain);
    let pbytes = legacy(&plog);
    assert_eq!(
        pbytes,
        encode_replay(7, &pbrain, &pad_text, &precs, 0),
        "the spec's RECP layout differs from ReplayLog::to_bytes"
    );
    replay_vector(
        out,
        "format7-perception",
        "A guard scenario recorded with ekt_memory_perceive_recorded: each RECP record holds the memory tuning, the binding, the rows' memory before the call, the inputs and the noises; the check re-runs perception, writes the features into the recorded rows and compares them bit for bit before re-deciding.",
        &["replay format 7", "replay perception", "perception"],
        pbytes,
    );
    let (_, _, _, mut pt) = perception_replay(8);
    let col = pad.field_id("perceive.suspicion").unwrap() as usize;
    let stride = pt[3].stride;
    pt[3].raw[stride + col] = f32::from_bits(pt[3].raw[stride + col].to_bits() ^ 1);
    replay_vector(
        out,
        "format7-perception-mismatch",
        "A recorded row's suspicion column differs by one bit from what the recorded perception writes: record 3 mismatches at row 1.",
        &["replay format 7", "replay perception", "replay mismatch"],
        encode_replay(7, &pbrain, &pad_text, &pt, 0),
    );

    // Format 12: ekt_think calls with their options.
    let (tbrain, tad, trecs) = think_replay();
    let tad_text = tad.to_text(&tbrain);
    let tbytes = encode_replay(12, &tbrain, &tad_text, &trecs, 0);
    replay_vector(
        out,
        "format12-think",
        "ekt_think calls recorded with ekt_replay_record_think: RECT records hold float, Q16.16 and Q48.16 rows (the integers as given), candidate runs and the candidate list, action outcomes, each row's chosen candidate and the checks flag; the check re-decides each call with its options and compares decisions, report and chosen candidates bit for bit.",
        &["replay format 12", "replay think", "candidates", "outcomes", "fixed-point rows"],
        tbytes.clone(),
    );
    // Record 1's first row that chose a candidate: that candidate's id
    // changes in the file, so the row re-decides another target.
    let mut tt = trecs.clone();
    let (row, idx) = {
        let t = tt[1].think.as_ref().unwrap();
        let chosen = t.chosen.as_ref().unwrap();
        let row = chosen.iter().position(|&c| c != NO_ID).unwrap();
        (row, chosen[row])
    };
    if let Some((runs, list)) = tt[1].think.as_mut().and_then(|t| t.runs.as_mut()) {
        list[(runs[row].first + idx) as usize].id += 1;
    }
    replay_vector(
        out,
        "format12-think-tampered-candidate",
        &format!("The format12-think file with one candidate's id changed (record 1, the candidate row {row} chose): the check re-decides another target there and record 1 mismatches at row {row}."),
        &["replay format 12", "replay think", "replay mismatch"],
        encode_replay(12, &tbrain, &tad_text, &tt, 0),
    );
    let mut tc = trecs.clone();
    let row0 = {
        let c = tc[0]
            .think
            .as_mut()
            .and_then(|t| t.chosen.as_mut())
            .unwrap();
        let r = c.iter().position(|&i| i != NO_ID).unwrap();
        c[r] ^= 1;
        r
    };
    replay_vector(
        out,
        "format12-think-candidate-mismatch",
        &format!("The format12-think file with record 0's chosen candidate index of row {row0} changed: the decisions agree, the index does not (first_mismatch_kind 8, candidate)."),
        &["replay format 12", "replay think", "replay mismatch", "candidate index"],
        encode_replay(12, &tbrain, &tad_text, &tc, 0),
    );

    // Format 13: the same calls in compact frames (spec/replay-v13.md).
    let c13 = log_of(&brain, &ad, &recs, 1 << 20).to_bytes();
    replay_vector(
        out,
        "format13-battle",
        "The format6-battle calls as the engine writes them today (format 13): each record in a frame, the first a key frame, the others XORed with the record before and coded sparsely; the check expands them to the format-12 records and re-decides them bit for bit.",
        &["replay format 13", "replay frames"],
        c13.clone(),
    );
    let long = log_of(&brain, &ad, &small_battle(&brain, &ad, 40, 6), 1 << 20).to_bytes();
    replay_vector(
        out,
        "format13-key-frames",
        "Forty calls of the sample battle in format 13: a key frame starts the file and again after 32 decision records.",
        &["replay format 13", "replay frames", "key frames"],
        long,
    );
    replay_vector(
        out,
        "format13-modes",
        "The format6-modes calls in format 13: RECM records in frames.",
        &["replay format 13", "replay modes"],
        log_of(&mbrain, &mad, &mrecs, 1 << 20).to_bytes(),
    );
    replay_vector(
        out,
        "format13-perception",
        "The format7-perception scenario in format 13: perception frames are coded against the previous perception frame, decision frames against the previous decision frame.",
        &["replay format 13", "replay perception"],
        plog.to_bytes(),
    );
    replay_vector(
        out,
        "format13-think",
        "The format12-think file upgraded to format 13 (upgrade_replay): RECT records in frames, Q48.16 inputs and every option.",
        &["replay format 13", "replay think", "replay upgrade"],
        ekit_core::upgrade_replay(&tbytes).unwrap(),
    );
    let min = (4..1 << 16)
        .step_by(4)
        .find(|&c| ReplayLog::new(&brain, &ad, c, 6).is_ok())
        .unwrap();
    replay_vector(
        out,
        "format13-dropped",
        "The smallest ring that takes one call of 6 rows: it dropped whole key groups and holds the last call, starting with a key frame; the header counts the dropped calls.",
        &["replay format 13", "replay dropped"],
        log_of(&brain, &ad, &recs, min).to_bytes(),
    );
    // Malformed format-13 files.
    let fbody = c13.len() - 4 * u32::from_le_bytes(c13[32..36].try_into().unwrap()) as usize;
    let at = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let set = |o: usize, v: u32| {
        let mut b = c13.clone();
        b[o..o + 4].copy_from_slice(&v.to_le_bytes());
        b
    };
    let first = 16 + (at(&c13, fbody + 12) as usize).div_ceil(4) * 4;
    let mut no_key = c13[..fbody].to_vec();
    no_key.extend_from_slice(&c13[fbody + first..]);
    let nk_words = ((no_key.len() - fbody) / 4) as u32;
    no_key[24..28].copy_from_slice(&3u32.to_le_bytes());
    no_key[32..36].copy_from_slice(&nk_words.to_le_bytes());
    // The first section's mode byte: after its one-byte length.
    let mut mode = c13.clone();
    mode[fbody + 17] = 2;
    // A byte nothing re-decides (the header's dropped count), changed: the
    // checksum frame no longer matches.
    let mut sum = c13.clone();
    sum[28] ^= 1;
    // One key frame whose section claims 0xFFFFFFFF words of the 2-byte
    // token that expands furthest (review round 4, tester finding 1).
    let mut flood = c13[..fbody].to_vec();
    let mut payload = vec![0xff, 0xff, 0xff, 0xff, 0x0f, 0];
    payload.extend([64u8, 0].repeat(400));
    for w in [0x5245_435a, 0x5245_4344, 1, payload.len() as u32] {
        flood.extend(u32::to_le_bytes(w));
    }
    flood.extend(&payload);
    while !(flood.len() - fbody).is_multiple_of(4) {
        flood.push(0);
    }
    let fw = ((flood.len() - fbody) / 4) as u32;
    flood[24..28].copy_from_slice(&1u32.to_le_bytes());
    flood[32..36].copy_from_slice(&fw.to_le_bytes());

    // Format 14: RECT with THINK_SQUAD, THINK_ROUTINE, SharedTokenBoard claims,
    // and Candidate::token_slot_id (spec/replay-v14.md).
    let f14 = format14_squad_routine_replay();
    replay_vector(
        out,
        "format14-think-squad-routine",
        "A format-14 replay holding a RECT record with THINK_SQUAD (64), THINK_ROUTINE (128), SharedTokenBoard claims, OrderBoard slots, and Candidate::token_slot_id: re-decides squad roles, per-target token claims, routine needs, and decisions bit for bit.",
        &["replay format 14", "replay think", "squad", "routine"],
        f14.clone(),
    );
    let mut f13_bad_flag = f14;
    f13_bad_flag[8..12].copy_from_slice(&13u32.to_le_bytes());
    let reck_at = f13_bad_flag.len() - 48;
    let mut pre = f13_bad_flag[..reck_at].to_vec();
    pre[32..36].fill(0);
    f13_bad_flag[reck_at + 16..].copy_from_slice(&ekit_core::sha256::sha256(&pre));
    replay_vector(
        out,
        "malformed-format13-think-squad-flag",
        "A format-13 compact file whose RECT record sets format-14 flag bit 64 (THINK_SQUAD) is refused with unknown think record flags.",
        &["replay error", "replay format 13"],
        f13_bad_flag,
    );

    // Format 15: RECT with THINK_TARGET_SIDE (256), side-array slots and candidates (spec/replay-v15.md).
    let f15 = format15_target_side_replay();
    replay_vector(
        out,
        "format15-think-target-side",
        "A format-15 replay holding RECT records with THINK_TARGET_SIDE (256), 18-word extended head, row_extra_features and cand_extra_features: re-decides 16-target-feature slot and candidate calls bit for bit.",
        &["replay format 15", "replay think", "target_features"],
        f15.clone(),
    );
    let mut f14_bad_flag = f15;
    f14_bad_flag[8..12].copy_from_slice(&14u32.to_le_bytes());
    let reck_at = f14_bad_flag.len() - 48;
    let mut pre = f14_bad_flag[..reck_at].to_vec();
    pre[32..36].fill(0);
    f14_bad_flag[reck_at + 16..].copy_from_slice(&ekit_core::sha256::sha256(&pre));
    replay_vector(
        out,
        "malformed-format14-think-target-side-flag",
        "A format-14 file whose RECT record sets format-15 flag bit 256 (THINK_TARGET_SIDE) is refused with unknown think record flags.",
        &["replay error", "replay format 14"],
        f14_bad_flag,
    );

    for (name, bytes, what) in [
        (
            "frame-marker",
            set(fbody, 0x5245_4344),
            "a frame without its RECZ word",
        ),
        (
            "frame-flags",
            set(fbody + 8, 3),
            "a frame flag bit no reader knows (2)",
        ),
        (
            "frame-record-marker",
            set(fbody + 4, 0x5245_4358),
            "a frame holding an unknown record marker",
        ),
        (
            "frame-cut-short",
            set(fbody + 12, at(&c13, fbody + 12) + 4096),
            "a frame whose payload runs past the end of the file",
        ),
        (
            "first-frame-not-key",
            no_key,
            "a body whose first frame is a delta frame (no base to code against)",
        ),
        (
            "frame-section-mode",
            mode,
            "a section mode no reader knows (2)",
        ),
        (
            "checksum",
            sum,
            "one bit of its header's dropped count flipped, so its checksum frame (RECK) no longer matches",
        ),
        (
            "token-flood",
            flood,
            "a key frame whose one section claims 0xFFFFFFFF words of zero-run tokens (refused before it is decoded: more words than its bytes can hold)",
        ),
    ] {
        replay_vector(
            out,
            &format!("malformed-format13-{name}"),
            &format!("A format-13 file with {what} is refused with a plain error, never a crash."),
            &["replay error", "replay format 13"],
            bytes,
        );
    }

    // Malformed files.
    let good = encode_replay(6, &brain, &ad_text, &recs, 0);
    let mut bad_magic = good.clone();
    bad_magic[7] = b'2';
    let mut bad_version = good.clone();
    bad_version[8..12].copy_from_slice(&99u32.to_le_bytes());
    let truncated = good[..good.len() - 4].to_vec();
    let mut trailing = good.clone();
    trailing.extend_from_slice(&[0, 0, 0, 0]);
    let mut count = good.clone();
    count[24..28].copy_from_slice(&5u32.to_le_bytes());
    let brain_len = brain.to_bytes().len();
    let body = 36 + brain_len + ad_text.len();
    let mut marker = good.clone();
    marker[body] ^= 0xff;
    // A RECM record in a format-5 file, a RECP record in a format-6 file.
    let mut recm5 = encode_replay(6, &mbrain, &mad_text, &mrecs, 0);
    recm5[8..12].copy_from_slice(&5u32.to_le_bytes());
    let mut recp6 = encode_replay(7, &pbrain, &pad_text, &precs, 0);
    recp6[8..12].copy_from_slice(&6u32.to_le_bytes());
    // A RECT record in a format-11 file; a RECT record with an unknown flag.
    let mut rect11 = tbytes.clone();
    rect11[8..12].copy_from_slice(&11u32.to_le_bytes());
    let tbody = 36 + tbrain.to_bytes().len() + tad_text.len();
    let mut rect_flags = tbytes.clone();
    rect_flags[tbody + 24..tbody + 28].copy_from_slice(&0x40u32.to_le_bytes());
    for (name, bytes, what) in [
        ("bad-magic", bad_magic, "a wrong magic"),
        (
            "unknown-format",
            bad_version,
            "an unknown format version (99)",
        ),
        ("truncated", truncated, "a file cut short"),
        ("trailing-bytes", trailing, "bytes after the last record"),
        (
            "record-count",
            count,
            "a header record count that does not match",
        ),
        ("record-marker", marker, "a record without its RECD marker"),
        (
            "too-short",
            good[..20].to_vec(),
            "fewer bytes than a header",
        ),
        (
            "modes-record-in-format-5",
            recm5,
            "a RECM record in a format-5 file (mode records start at format 6)",
        ),
        (
            "perception-record-in-format-6",
            recp6,
            "a RECP record in a format-6 file (perception records start at format 7)",
        ),
        (
            "think-record-in-format-11",
            rect11,
            "a RECT record in a format-11 file (think records start at format 12)",
        ),
        (
            "think-record-unknown-flag",
            rect_flags,
            "a RECT record whose flags set an unknown bit (64)",
        ),
    ] {
        replay_vector(
            out,
            &format!("malformed-{name}"),
            &format!("A replay file with {what} is refused with a plain error, never a crash."),
            &["replay error"],
            bytes,
        );
    }
}

// -------------------------------------------------------------- math

fn math_vectors(out: &mut Out) {
    // exp: special values, the boundaries, a sweep and LCG bit patterns.
    let mut xs: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        88.0,
        88.72283,
        88.722_84,
        89.0,
        -87.33654,
        -87.336_55,
        -88.0,
        -103.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_0001),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::MAX,
        f32::MIN,
        0.346_573_6,
        -0.346_573_6,
        std::f32::consts::LN_2,
        1.0e-7,
        -1.0e-7,
        std::f32::consts::LN_2 * 0.5,
        -std::f32::consts::LN_2 * 0.5,
    ];
    // The x values where round(x * log2e) changes: k ln2 +- ln2/2.
    for k in -126..=128 {
        let x = (k as f32 + 0.5) * std::f32::consts::LN_2;
        xs.push(x);
        xs.push(f32::from_bits(x.to_bits() + 1));
        xs.push(f32::from_bits(x.to_bits() - 1));
    }
    let mut x = -90.0f32;
    while x < 90.0 {
        xs.push(x);
        x += 0.371;
    }
    let mut rng = Rng(0xe4b);
    for _ in 0..512 {
        xs.push((rng.next() - 0.5) * 200.0);
        xs.push((rng.next() - 0.5) * 2.0);
    }
    let pairs: Vec<Json> = xs
        .iter()
        .map(|&x| Json::Arr(vec![f32_hex(x), f32_hex(dmath::exp(x))]))
        .collect();
    let v = head(
        "math/exp",
        "exp",
        "The engine's exp (spec/decision-math-v3.md section 'exp'): [x bits, exp(x) bits] pairs, bit-exact.",
        &["exp"],
    )
    .with("cases", Json::Arr(pairs));
    out.put("exp", "math/exp", v);

    // Curves.
    let inputs: Vec<f32> = vec![
        -1.0e30,
        -10.0,
        -1.0,
        -0.5,
        0.0,
        -0.0,
        0.1,
        0.2,
        0.25,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.75,
        1.0,
        1.5,
        2.0,
        6.0,
        10.0,
        1.0e30,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let mut cases = Vec::new();
    for text in [
        "clamp lo=0 hi=1",
        "clamp lo=-0.5 hi=0.25",
        "step at=0.5",
        "step at=0",
        "step at=-0",
        "logistic mid=0.5 k=8",
        "logistic mid=0 k=1",
        "logistic mid=0.7 k=-12",
        "logistic mid=0 k=1000000",
        "points 0:0 1:1",
        "points 0:0 0.25:0.8 0.7:0.1 2:1",
        "points -1:5 0:0 0.5:0.5 0.6:0 0.7:1 1:0 6:2 10:-3",
    ] {
        let k = CurveKind::parse_words(text.split_whitespace()).unwrap();
        cases.push(
            Json::obj().with("curve", text).with(
                "points",
                Json::Arr(
                    inputs
                        .iter()
                        .map(|&x| Json::Arr(vec![f32_hex(x), f32_hex(k.apply(x))]))
                        .collect(),
                ),
            ),
        );
    }
    let v = head(
        "math/curves",
        "curve",
        "Every curve kind on edge inputs: [x bits, curve(x) bits]; a non-finite x is returned unchanged.",
        &["curve clamp", "curve step", "curve logistic", "curve points"],
    )
    .with("cases", Json::Arr(cases));
    out.put("curve", "math/curves", v);
}

// ------------------------------------------------------------ binary

fn binary_vectors(out: &mut Out) {
    let every = format!(
        "{}{}",
        base(
            "waypoint_slots = 4\nswitch_cost = 0.5\nvariety = 2\ngoal_weight = 0.75\nplan_bonus = 0.5\nplan_len = 5\ninterrupt_goal = hide\nstyles = calm, angry\ninterrupt_style = angry\ntarget_features = dist, hp\nevents = shot, heal",
            "action hold\n  bias 0.25\n  keep_bonus 0.5\n  remember heal 1.0\naction attack\n  feature a 1.0 curve logistic mid=0.5 k=4 times b\n  feature b -0.5\n  target dist -0.5 curve points 0:1 10:0\n  target hp 0.25\n  consider c curve step at=0.1\n  switch_cost 1.0\n  min_commit 2\n  remember shot 2.0 fade\naction flee\n  feature c 2.0 curve clamp lo=0 hi=1\n  cooldown 3\n",
        ),
        "style angry\n  attack feature a 2.0\n  attack bias 1.0\n  attack target hp 1.0\n  hold bias -1.0\ngoal patrol\n  bias 1.0\n  feature a 0.5\n  advance hold 0.5\n  advance attack 1.0\n  target dist -1.0\n  plan hold attack hold attack flee\n  complete_at 5.0\n  deadline 20\ngoal hide\n  advance flee 1.0\n  complete_at 1000000\n"
    );
    for (name, text, desc) in [
        ("minimal", base("", BODY), "The smallest useful brain."),
        (
            "sample-role",
            SAMPLE_BRAIN.to_owned(),
            "The shipped sample role.",
        ),
        (
            "every-keyword",
            every,
            "A brain using every keyword the binary format stores (utility scoring).",
        ),
        (
            "modes",
            modes_brain(),
            "A brain with modes, mode blocks and transitions (format 15 fields).",
        ),
        (
            "considerations",
            considerations_brain("temperature = 0.5"),
            "A considerations brain with a temperature (format 14 fields).",
        ),
        (
            "format-20-side-targets",
            brain_16_targets_conformance(),
            "A 16-target-feature brain with style overrides using binary brain format 20 and STYLE_SLOT_TARGET_EXT.",
        ),
    ] {
        let brain = Brain::from_text(&text).unwrap();
        let bytes = brain.to_bytes();
        let fmt = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        assert_eq!(Brain::from_bytes(&bytes).unwrap(), brain);
        let id = format!("brain_binary/{name}");
        let v = head(
            &id,
            "brain_binary",
            &format!("{desc} Its binary form (UAEBRN01, format {fmt}), byte for byte (spec/replay-v7.md, 'Binary brain'; the source map in spec/brain-v1.md section 18), and its brain hash (EKIT-BRAINHASH v1)."),
            &["binary brain"],
        )
        .with("brain", Src::Text(text).json())
        .with("binary_hex", bytes_hex(&bytes))
        .with("brain_hash", bytes_hex(&brain.brain_hash()));
        out.put("brain_binary", &id, v);
    }
}

/// Write `out` under `dir` (the suite folder).
pub fn write(out: &Out, dir: &Path) {
    for (p, bytes) in &out.files {
        let path = dir.join(p);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
    }
}

// ------------------------------------------------------- think (args)

/// The optional inputs of one `ekt_think` call (suite 2.3).
#[derive(Clone, Default)]
struct ArgsExt {
    /// `1` Q16.16 or `2` Q48.16 rows (replacing the float rows), with the
    /// raw values.
    fixed: Option<(u32, Vec<i64>)>,
    runs: Option<(Vec<CandidateRun>, Vec<Candidate>)>,
    outcomes: Option<Vec<u32>>,
    extra_tf: Option<(usize, Vec<f32>, Vec<f32>)>,
}

/// Decide `calls` (each with its options) with the reference engine's
/// `CpuThinker::think` and write a `think` vector whose calls carry them.
#[allow(clippy::too_many_arguments)]
fn think_args_vector(
    out: &mut Out,
    id: &str,
    desc: &str,
    covers: &[&str],
    src: Src,
    adapter: Option<&str>,
    calls: Vec<(Call, ArgsExt)>,
) {
    let brain = src
        .load()
        .unwrap_or_else(|e| panic!("{id}: brain does not load: {e}"));
    let ad = adapter.map(|t| {
        ObservationAdapter::from_text(t, &brain)
            .unwrap_or_else(|e| panic!("{id}: adapter does not load: {e}"))
    });
    let max_batch = calls.iter().map(|(c, _)| c.cands.len()).max().unwrap_or(1) as u32;
    let mut th = CpuThinker::new(&brain, max_batch, max_batch).unwrap();
    let mut cj = Vec::new();
    for (c, x) in &calls {
        let mut dec = c.before.clone();
        let mut idx = vec![0u32; c.cands.len()];
        let q16: Vec<i32>;
        let inputs = match &x.fixed {
            None => Inputs::F32(&c.rows),
            Some((1, v)) => {
                q16 = v.iter().map(|&r| r as i32).collect();
                Inputs::Q16_16(&q16)
            }
            Some((_, v)) => Inputs::Q48_16(v),
        };
        let mut args = ThinkArgs::new(&c.cands, inputs)
            .maybe_adapter(ad.as_ref(), c.stride)
            .state_version(c.sv);
        if let Some((runs, list)) = &x.runs {
            args = args.candidates(runs, list);
        }
        if let Some(o) = &x.outcomes {
            args = args.outcomes(o);
        }
        if let Some((count, rf, cf)) = &x.extra_tf {
            args = args.with_extra_target_features(ekit_core::ExtraTargetFeatures {
                count: *count,
                row_features: rf,
                cand_features: cf,
            });
        }
        let res = th.think(&brain, args, ThinkOut::new(&mut dec).candidate(&mut idx));
        let modes = brain.has_modes().then(|| th.row_modes().to_vec());
        let ok = res.is_ok();
        let mut j = call_json(c, res, &dec, th.traces(), modes.as_deref());
        if let Some((fmt, v)) = &x.fixed {
            j.set("rows", Json::Arr(Vec::new()));
            j.set("input_format", *fmt);
            j.set(
                "fixed_rows",
                Json::Arr(v.iter().map(|&r| Json::Int(i128::from(r))).collect()),
            );
        }
        if let Some((runs, list)) = &x.runs {
            j.set(
                "candidate_runs",
                Json::Arr(
                    runs.iter()
                        .map(|r| Json::obj().with("first", r.first).with("count", r.count))
                        .collect(),
                ),
            );
            j.set(
                "candidate_list",
                Json::Arr(
                    list.iter()
                        .map(|c| {
                            Json::obj()
                                .with("id", c.id)
                                .with("action_id", c.action_id)
                                .with("score", f32_hex(c.score))
                                .with("features", floats_json(&c.features))
                        })
                        .collect(),
                ),
            );
        }
        if let Some(o) = &x.outcomes {
            j.set(
                "outcomes",
                Json::Arr(o.iter().map(|&v| Json::from(v)).collect()),
            );
        }
        if let Some((count, rf, cf)) = &x.extra_tf {
            let mut tx = Json::obj().with("count", *count as u32);
            if !rf.is_empty() {
                tx.set("row_features", floats_json(rf));
            }
            if !cf.is_empty() {
                tx.set("cand_features", floats_json(cf));
            }
            j.set("target_features_extra", tx);
        }
        if ok {
            let mut e = j.get("expect").cloned().unwrap_or_else(Json::obj);
            e.set(
                "candidate_index",
                Json::Arr(idx.iter().map(|&v| Json::from(v)).collect()),
            );
            j.set("expect", e);
        }
        cj.push(j);
    }
    let mut v = head(id, "think", desc, covers).with("brain", src.json());
    if let Some(a) = adapter {
        v.set("adapter", a);
    }
    v.set("max_batch", max_batch);
    v.set("calls", Json::Arr(cj));
    out.put("think", id, v);
}

/// `rows` rows of candidates for the sample role's targets (distance,
/// threat): row `r` gets `lens[r % lens.len()]` of them, every fourth one
/// for a single verb, and one with a NaN feature.
fn sample_candidates(
    rng: &mut Rng,
    rows: usize,
    lens: &[u32],
) -> (Vec<CandidateRun>, Vec<Candidate>) {
    let mut runs = Vec::new();
    let mut list = Vec::new();
    for r in 0..rows {
        let first = list.len() as u32;
        let n = lens[r % lens.len()];
        for i in 0..n {
            let mut c = Candidate {
                id: 10_000 + r as u32 * 100 + i,
                action_id: if i % 4 == 3 {
                    (r as u32 + i) % 4
                } else {
                    NO_ID
                },
                score: rng.next() - 0.5,
                features: [rng.next() * 8.0, rng.next(), 0.0, 0.0],
                token_slot_id: 0,
            };
            if r == 2 && i == 1 {
                c.features[0] = f32::NAN;
            }
            list.push(c);
        }
        runs.push(CandidateRun { first, count: n });
    }
    (runs, list)
}

/// A seeded call of the sample role: `n` rows of raw fields, every verb
/// legal for most rows, some mid-verb, some interrupted. No target slots.
fn sample_args_call(rng: &mut Rng, sv: u64, n: usize) -> Call {
    let mut rows = Vec::new();
    let mut cands = Vec::new();
    for i in 0..n {
        rows.extend([
            rng.next() * 100.0,
            rng.next() * 30.0,
            rng.next() * 10.0,
            rng.next() * 1.5,
            rng.next(),
        ]);
        let legal: &[u32] = match i % 5 {
            0 => &[0, 2],
            1 => &[1, 2, 3],
            _ => &[0, 1, 2, 3],
        };
        let mut c = cand(300 + i as u32, legal);
        c.interrupt = u32::from(i % 7 == 6);
        c.style_id = u32::from(i % 3 == 1);
        if i % 2 == 0 {
            c.last_verb_id = 2;
            c.verb_age_pulses = (i % 4) as u32;
            c.prev_verb_id = 1;
        }
        c.waypoint_ids[0] = 70;
        c.waypoint_mask = 1;
        cands.push(c);
    }
    call(sv, 5, rows, cands)
}

fn args_vectors(out: &mut Out) {
    // The sample role with a curve on a target line and timing lines.
    let text = SAMPLE_BRAIN
        .replacen(
            "  target distance -0.5\n",
            "  target distance -0.5 curve logistic mid=2 k=1.5\n",
            1,
        )
        .replacen(
            "  target threat -1.0\n",
            "  target threat -1.0\n  min_commit 3\n  cooldown 2\n",
            1,
        );
    let mut rng = Rng(0x005e_eda2);

    // --- Candidate scoring.
    let calls: Vec<(Call, ArgsExt)> = (0..2)
        .map(|p| {
            let c = sample_args_call(&mut rng, 40 + p, 12);
            let runs = sample_candidates(&mut rng, 12, &[0, 1, 5, 40, 3, 33]);
            (
                c,
                ArgsExt {
                    runs: Some(runs),
                    ..ArgsExt::default()
                },
            )
        })
        .collect();
    think_args_vector(
        out,
        "think/args-candidates",
        "ekt_think with candidate scoring: each row's verbs are scored against its own run of a flat candidate list (up to 40 here, past the 32 target slots) with the brain's target lines and curves, like target slots; candidates for one verb only; a NaN feature ranks last; the winning index is returned",
        &["target", "target curve", "candidates", "candidate index", "min_commit", "cooldown"],
        Src::Text(text.clone()),
        Some(SAMPLE_ADAPTER),
        calls,
    );

    // --- Candidates under considerations.
    let ctext = considerations_brain("");
    let calls: Vec<(Call, ArgsExt)> = (0..2)
        .map(|p| {
            let mut rows = Vec::new();
            let mut cands = Vec::new();
            for i in 0..10 {
                let (r, mut c) = considerations_row(&mut rng, p, i);
                c.target_mask = 0;
                rows.extend(r);
                cands.push(c);
            }
            let mut runs = Vec::new();
            let mut list = Vec::new();
            for r in 0..10u32 {
                let first = list.len() as u32;
                for i in 0..(r % 6) {
                    list.push(Candidate {
                        id: 900 + r * 10 + i,
                        action_id: if i == 4 { 2 } else { NO_ID },
                        score: rng.next(),
                        features: [rng.next() * 12.0, rng.next() * 1.25, 0.0, 0.0],
                        token_slot_id: 0,
                    });
                }
                runs.push(CandidateRun {
                    first,
                    count: list.len() as u32 - first,
                });
            }
            (
                call(60 + p, 3, rows, cands),
                ArgsExt {
                    runs: Some((runs, list)),
                    ..ArgsExt::default()
                },
            )
        })
        .collect();
    think_args_vector(
        out,
        "think/args-candidates-considerations",
        "ekt_think candidate scoring under scoring = considerations: each candidate's target lines multiply the verb's score; a verb without target lines takes the best game score",
        &["scoring", "considerations", "candidates", "candidate index"],
        Src::Text(ctext),
        None,
        calls,
    );

    // --- Action outcomes.
    let calls: Vec<(Call, ArgsExt)> = (0..2)
        .map(|p| {
            let mut c = sample_args_call(&mut rng, 80 + p, 15);
            for (i, cd) in c.cands.iter_mut().enumerate() {
                cd.last_verb_id = (i % 4) as u32;
                cd.verb_age_pulses = (i % 3) as u32;
            }
            let outcomes: Vec<u32> = (0..15)
                .map(|i| if i == 14 { 4 } else { (i % 4) as u32 })
                .collect();
            (
                c,
                ArgsExt {
                    outcomes: Some(outcomes),
                    ..ArgsExt::default()
                },
            )
        })
        .collect();
    think_args_vector(
        out,
        "think/args-outcomes",
        "ekt_think with action outcomes: running decides as none; succeeded and failed end the current verb (no min_commit hold, no switch cost or keep bonus, its cooldown starts); a failed verb is not legal this pulse unless it is the only one; an unknown outcome code fails its row",
        &["outcomes", "min_commit", "cooldown", "switch_cost", "interrupt", "kept decision"],
        Src::Text(text.clone()),
        Some(SAMPLE_ADAPTER),
        calls,
    );

    // --- Fixed-point rows.
    for (fmt, id, desc) in [
        (1u32, "think/args-fixed-q16", "ekt_think with Q16.16 rows: each raw int32 is rounded to the nearest f32 (ties to even) and scaled by 2^-16; exact up to |256|, rounded above (health and rounds here reach past it); a short buffer fails the rows it misses"),
        (2u32, "think/args-fixed-q48", "ekt_think with raw Q48.16 rows (int64): converted as Q16.16, here with values far past the int32 range"),
    ] {
        let calls: Vec<(Call, ArgsExt)> = (0..2)
            .map(|p| {
                let c = sample_args_call(&mut rng, 100 + p, 9);
                let mut raw: Vec<i64> = c
                    .rows
                    .iter()
                    .enumerate()
                    .map(|(k, &x)| {
                        let v = (f64::from(x) * 65536.0) as i64;
                        // Large values: health beyond 256 (rounded), negative cover.
                        match (k % 5, fmt) {
                            (0, 1) => v * 300 + 1,
                            (0, _) => v * 7_000_000_003,
                            (2, _) => -v,
                            _ => v,
                        }
                    })
                    .collect();
                if p == 1 {
                    raw.truncate(5 * 7 + 2); // rows 7 and 8 are short
                }
                (
                    c,
                    ArgsExt {
                        fixed: Some((fmt, raw)),
                        ..ArgsExt::default()
                    },
                )
            })
            .collect();
        think_args_vector(
            out,
            id,
            desc,
            &["fixed-point rows", "adapter map"],
            Src::Text(text.clone()),
            Some(SAMPLE_ADAPTER),
            calls,
        );
    }

    // --- Everything at once.
    let calls: Vec<(Call, ArgsExt)> = (0..3)
        .map(|p| {
            let c = sample_args_call(&mut rng, 120 + p, 16);
            let raw: Vec<i64> = c
                .rows
                .iter()
                .map(|&x| (f64::from(x) * 65536.0) as i64)
                .collect();
            let runs = sample_candidates(&mut rng, 16, &[2, 0, 7, 12]);
            let outcomes = (0..16).map(|i| ((i + p as usize) % 4) as u32).collect();
            (
                c,
                ArgsExt {
                    fixed: Some((1, raw)),
                    runs: Some(runs),
                    outcomes: Some(outcomes),
                    extra_tf: None,
                },
            )
        })
        .collect();
    think_args_vector(
        out,
        "think/args-all",
        "ekt_think with Q16.16 rows, candidate scoring and action outcomes together",
        &[
            "fixed-point rows",
            "candidates",
            "candidate index",
            "outcomes",
            "styles",
            "interrupt_style",
        ],
        Src::Text(text),
        Some(SAMPLE_ADAPTER),
        calls,
    );

    // --- Side-array target features (Format 20, slots and candidate runs).
    let f20_brain = brain_16_targets_conformance();
    let f20_ad =
        "schema_version = 1\nmap health -> health\nmap danger -> danger\nmap cover -> cover\n";
    let slot_calls: Vec<(Call, ArgsExt)> = (0..2)
        .map(|p| {
            let mut cands = Vec::new();
            let mut rows = Vec::new();
            let mut row_extra = vec![0.0f32; 4 * 32 * 12];
            for r in 0..4 {
                rows.extend([0.7 - 0.1 * r as f32, 0.2 + 0.1 * r as f32, 0.5]);
                let mut c = cand(400 + r as u32, &[0, 1]);
                c.style_id = (r as u32 + p as u32) % 2;
                c.target_mask = 0b111;
                for s in 0..3 {
                    c.target_ids[s] = 1000 + r as u32 * 10 + s as u32;
                    c.target_scores[s] = 0.1 * s as f32;
                    for k in 0..4 {
                        c.target_features[s * 4 + k] = 0.25 * (k + 1) as f32;
                    }
                    for k in 0..12 {
                        row_extra[(r * 32 + s) * 12 + k] = 0.05 * ((r + s + k) as f32);
                    }
                }
                row_extra[(r * 32 + ((r + p as usize) % 3)) * 12 + 11] = 2.5;
                cands.push(c);
            }
            (
                call(200 + p, 3, rows, cands),
                ArgsExt {
                    extra_tf: Some((12, row_extra, Vec::new())),
                    ..ArgsExt::default()
                },
            )
        })
        .collect();
    think_args_vector(
        out,
        "think/args-target-side-slots",
        "ekt_think with EktTargetFeaturesExtra for 16 target_features via target slots (including style overrides on tf15 and tf4)",
        &["target_features", "target", "target curve", "styles"],
        Src::Text(f20_brain.clone()),
        Some(f20_ad),
        slot_calls,
    );

    let cand_calls: Vec<(Call, ArgsExt)> = (0..2)
        .map(|p| {
            let mut cands = Vec::new();
            let mut rows = Vec::new();
            let mut runs = Vec::new();
            let mut list = Vec::new();
            for r in 0..4 {
                rows.extend([0.8, 0.3, 0.4]);
                let mut c = cand(500 + r as u32, &[0, 1]);
                c.style_id = r as u32 % 2;
                cands.push(c);
                let first = list.len() as u32;
                for i in 0..3u32 {
                    list.push(Candidate {
                        id: 2000 + r as u32 * 10 + i,
                        action_id: NO_ID,
                        score: 0.1 * i as f32,
                        features: [0.5, 0.25, 0.1, 0.05],
                        token_slot_id: 0,
                    });
                }
                runs.push(CandidateRun { first, count: 3 });
            }
            let mut cand_extra = vec![0.1f32; list.len() * 12];
            for r in 0..4 {
                let win = (r + p as usize) % 3;
                cand_extra[(r * 3 + win) * 12 + 11] = 3.2;
            }
            (
                call(210 + p, 3, rows, cands),
                ArgsExt {
                    runs: Some((runs, list)),
                    extra_tf: Some((12, Vec::new(), cand_extra)),
                    ..ArgsExt::default()
                },
            )
        })
        .collect();
    think_args_vector(
        out,
        "think/args-target-side-candidates",
        "ekt_think with EktTargetFeaturesExtra for 16 target_features via candidate_runs and cand_features",
        &["target_features", "candidates", "candidate index"],
        Src::Text(f20_brain),
        Some(f20_ad),
        cand_calls,
    );
}
