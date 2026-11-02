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
    Brain, CoreError, CpuThinker, CurveKind, Decision, LifeTable, NpcCandidates,
    ObservationAdapter, ReplayFile, ReplayLog, ThinkReport, NO_ID,
};

use super::json::{bytes_hex, f32_hex, Json};
use super::suite::{
    cand_json, dec_json, floats_json, info_json, replay_report_json, report_json, scratch_dir,
    suite_dir, trace_json, SUITE_NAME, SUITE_VERSION,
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

    /// A vector whose file is written as given (not re-formatted).
    fn put_raw(&mut self, kind: &str, id: &str, v: &Json, bytes: Vec<u8>) {
        let n = self.files.len();
        self.put(kind, id, v.clone());
        self.files[n].1 = bytes;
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
        cj.push(call_json(c, res, &dec, th.traces()));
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
) -> Json {
    let mut e = Json::obj();
    match res {
        Ok(mut r) => {
            r.measured_cpu_ns = 0;
            e.set("status", 0u32);
            e.set("decisions", Json::Arr(dec.iter().map(dec_json).collect()));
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
    life_vectors(&mut out);
    reject_vectors(&mut out);
    replay_vectors(&mut out);
    math_vectors(&mut out);
    binary_vectors(&mut out);
    checks_vectors(&mut out);

    let manifest = Json::obj()
        .with("suite", SUITE_NAME)
        .with("suite_version", SUITE_VERSION)
        .with(
            "specs",
            Json::Arr(vec![
                "spec/brain-v1.md".into(),
                "spec/decision-math-v3.md".into(),
                "spec/replay-v5.md".into(),
                "spec/checks-v1.md".into(),
            ]),
        )
        .with("decision_math_version", DECISION_MATH_VERSION)
        .with("brain_format_version", BRAIN_FORMAT_VERSION)
        .with("brain_max_min_format", BRAIN_MAX_ABI_VERSION)
        .with("replay_format_version", REPLAY_FORMAT_VERSION)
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
    rc.cands[1].reserved = [0, 1, 0];
    rc.cands[2].reserved = [0, 0, 0x8000_0000];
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
                let j = call_json(&call, res, &dec, th.traces())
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
            ok.replace("min_format = 13", "min_format = 14"),
            "min_format",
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
    too_new[8..12].copy_from_slice(&14u32.to_le_bytes());
    let truncated = good[..good.len() - 4].to_vec();
    let mut trailing = good.clone();
    trailing.push(0);
    let mut nan_weight = good.clone();
    let n = nan_weight.len();
    nan_weight[n - 4..].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    for (name, bytes) in [
        ("binary-bad-magic", bad_magic),
        ("binary-format-8", bad_version),
        ("binary-format-14", too_new),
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

// ------------------------------------------------------------ replay

/// One recorded call for the replay encoder.
struct Rec {
    sv: u64,
    stride: usize,
    raw: Vec<f32>,
    cands: Vec<NpcCandidates>,
    before: Vec<Decision>,
    after: Vec<Decision>,
    report: ThinkReport,
}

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
        w.push(c.variety_seed);
        w.extend_from_slice(&c.reserved);
    }
    w
}

/// A replay file in `format` (1 to 5), written field by field as
/// `spec/replay-v5.md` describes (independently of `ReplayLog`).
fn encode_replay(format: u32, brain: &Brain, adapter: &str, recs: &[Rec], dropped: u32) -> Vec<u8> {
    let bb = brain.to_bytes();
    let mut words: Vec<u32> = Vec::new();
    for r in recs {
        words.extend_from_slice(&[
            0x5245_4344,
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
    let mut th = CpuThinker::new(brain, rows as u32, 0).unwrap();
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
                    rows as u32,
                )
                .unwrap();
            report.measured_cpu_ns = 0;
            Rec {
                sv: c.sv,
                stride: c.stride,
                raw: c.rows,
                cands: c.cands,
                before: c.before,
                after,
                report,
            }
        })
        .collect()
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

fn replay_vectors(out: &mut Out) {
    let brain = Brain::from_text(&curved_sample()).unwrap();
    let ad = ObservationAdapter::from_text(SAMPLE_ADAPTER, &brain).unwrap();
    let ad_text = ad.to_text(&brain);
    let recs = small_battle(&brain, &ad, 4, 6);

    // Format 5 straight from the engine's own ReplayLog.
    let mut log = ReplayLog::new(&brain, &ad, 1 << 20, 6).unwrap();
    for r in &recs {
        log.record(
            r.sv, &r.raw, r.stride, &r.cands, &r.before, &r.after, &r.report,
        )
        .unwrap();
    }
    let from_log = log.to_bytes();
    assert_eq!(
        from_log,
        encode_replay(5, &brain, &ad_text, &recs, 0),
        "the spec's replay layout differs from ReplayLog::to_bytes"
    );
    replay_vector(
        out,
        "format5-battle",
        "A replay log (format 5, decision math 3) of 4 calls of 6 NPCs: header, embedded binary brain, adapter text, records.",
        &["replay format 5", "replay header", "replay record"],
        from_log,
    );
    for f in [1u32, 2, 3, 4] {
        replay_vector(
            out,
            &format!("format{f}-battle"),
            &format!("The same calls written in replay format {f}: older files are still read (narrower candidate rows are widened, missing fields read as their defaults)."),
            &[&format!("replay format {f}"), "replay compatibility"],
            encode_replay(f, &brain, &ad_text, &recs, 0),
        );
    }
    // A ring that dropped its oldest records.
    let mut small = ReplayLog::new(&brain, &ad, 2 * (6 * (5 + 289 + 10) + 16) * 4, 6).unwrap();
    for r in &recs {
        small
            .record(
                r.sv, &r.raw, r.stride, &r.cands, &r.before, &r.after, &r.report,
            )
            .unwrap();
    }
    replay_vector(
        out,
        "format5-dropped",
        "A ring too small for every call: the oldest records were dropped and the header counts them.",
        &["replay format 5", "replay dropped"],
        small.to_bytes(),
    );
    // A record whose stored decision differs from what the pair decides.
    let mut tampered: Vec<Rec> = small_battle(&brain, &ad, 3, 6);
    tampered[1].after[4].score = f32::from_bits(tampered[1].after[4].score.to_bits() ^ 1);
    replay_vector(
        out,
        "format5-mismatch",
        "One stored decision is one bit off: the check names record 1, row 4.",
        &["replay format 5", "replay mismatch"],
        encode_replay(5, &brain, &ad_text, &tampered, 0),
    );
    // Malformed files.
    let good = encode_replay(5, &brain, &ad_text, &recs, 0);
    let mut bad_magic = good.clone();
    bad_magic[7] = b'2';
    let mut bad_version = good.clone();
    bad_version[8..12].copy_from_slice(&6u32.to_le_bytes());
    let truncated = good[..good.len() - 4].to_vec();
    let mut trailing = good.clone();
    trailing.extend_from_slice(&[0, 0, 0, 0]);
    let mut count = good.clone();
    count[24..28].copy_from_slice(&5u32.to_le_bytes());
    let brain_len = brain.to_bytes().len();
    let body = 36 + brain_len + ad_text.len();
    let mut marker = good.clone();
    marker[body] ^= 0xff;
    for (name, bytes, what) in [
        ("bad-magic", bad_magic, "a wrong magic"),
        ("format-6", bad_version, "an unknown format version"),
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
            "A brain using every keyword the binary format stores.",
        ),
    ] {
        let brain = Brain::from_text(&text).unwrap();
        let bytes = brain.to_bytes();
        assert_eq!(Brain::from_bytes(&bytes).unwrap(), brain);
        let id = format!("brain_binary/{name}");
        let v = head(
            &id,
            "brain_binary",
            &format!("{desc} Its binary form (UAEBRN01, format {BRAIN_FORMAT_VERSION}), byte for byte (spec/replay-v5.md, 'Binary brain')."),
            &["binary brain"],
        )
        .with("brain", Src::Text(text).json())
        .with("binary_hex", bytes_hex(&bytes));
        out.put("brain_binary", &id, v);
    }
}

/// The `.checks` vectors: generated by the Brain Workbench
/// (`conformance/tools/checks_vectors.rs`), carried into the manifest as
/// they are.
fn checks_vectors(out: &mut Out) {
    let dir = suite_dir().join("vectors/checks");
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.ends_with(".json"))
        .collect();
    names.sort();
    for n in names {
        let bytes = std::fs::read(dir.join(&n)).unwrap();
        let text = String::from_utf8(bytes).unwrap().replace("\r\n", "\n");
        let v = Json::parse(&text).unwrap_or_else(|e| panic!("checks/{n}: {e}"));
        let id = v.get("id").and_then(Json::as_str).unwrap().to_owned();
        assert_eq!(format!("checks/{}", n.trim_end_matches(".json")), id);
        out.put_raw("checks", &id, &v, text.into_bytes());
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
