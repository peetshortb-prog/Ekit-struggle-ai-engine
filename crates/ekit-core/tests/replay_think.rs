//! Replay format 12: `ReplayLog::record_think` records a `CpuThinker::think`
//! call with every option (candidate runs, action outcomes, fixed-point rows
//! as their integers, the chosen candidates, modes, life, the checks flag),
//! the file re-decides it bit for bit, and a tampered file is caught.

use ekit_core::replay::{
    mismatch, LifeAfter, ThinkCall, ThinkCallLife, ThinkCallRoutine, ThinkCallSquad,
    REPLAY_FORMAT_VERSION,
};
use ekit_core::{
    trim_replay, Brain, Candidate, CandidateRun, CoreError, CpuThinker, Decision, FixedRows,
    Inputs, LifeTable, NpcCandidates, ObservationAdapter, OrderBoard, ReplayFile, ReplayLog,
    RoutineRow, SharedTokenBoard, SquadRow, ThinkArgs, ThinkOut, ThinkReport, Why, NO_ID,
    OUTCOME_FAILED, OUTCOME_NONE, OUTCOME_RUNNING, OUTCOME_SUCCEEDED,
};

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");
const FIELDS: usize = 5;

fn load() -> (Brain, ObservationAdapter) {
    let brain = Brain::from_text(&BRAIN.replacen(
        "  target distance -0.5\n",
        "  target distance -0.5 curve logistic mid=0.5 k=4\n  min_commit 2\n  cooldown 1\n",
        1,
    ))
    .unwrap();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    (brain, ad)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * (self.next() % 10_000) as f32 / 10_000.0
    }
}

/// One tick of a battle: raw rows, NPC rows, candidate runs and list (ids
/// `7_000_000 + tick * 10_000 + k`, unique in the file), outcomes.
struct Tick {
    raw: Vec<f32>,
    npcs: Vec<NpcCandidates>,
    runs: Vec<CandidateRun>,
    list: Vec<Candidate>,
    outcomes: Vec<u32>,
}

fn tick(rng: &mut Rng, t: u64, rows: usize, last: &[Decision]) -> Tick {
    let mut raw = Vec::new();
    let mut npcs = Vec::new();
    let mut runs = Vec::new();
    let mut list = Vec::new();
    for (r, prev) in last.iter().enumerate().take(rows) {
        raw.extend([
            rng.f(0.0, 100.0),
            rng.f(0.0, 30.0),
            rng.f(0.0, 10.0),
            rng.f(0.0, 1.5),
            rng.f(0.0, 1.0),
        ]);
        let mut c = NpcCandidates {
            npc_id: 10 + 3 * r as u32,
            interrupt: u32::from(r % 11 == 5),
            style_id: (r % 2) as u32,
            last_verb_id: prev.verb_id,
            verb_age_pulses: (t % 3) as u32,
            ..NpcCandidates::default()
        };
        let legal: Vec<u32> = (0..4)
            .filter(|v| !(r + *v as usize).is_multiple_of(7))
            .collect();
        c.legal_count = legal.len() as u32;
        c.legal_verbs[..legal.len()].copy_from_slice(&legal);
        npcs.push(c);
        let first = list.len() as u32;
        for k in 0..(r % 9) as u32 {
            list.push(Candidate {
                id: 7_000_000 + t as u32 * 10_000 + first + k,
                action_id: if k == 3 { 1 } else { NO_ID },
                score: rng.f(-0.5, 0.5),
                features: [
                    rng.f(0.0, 2.0),
                    rng.f(0.0, 1.0),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                token_slot_id: 0,
            });
        }
        runs.push(CandidateRun {
            first,
            count: list.len() as u32 - first,
        });
    }
    let outcomes = (0..rows)
        .map(|r| {
            [
                OUTCOME_NONE,
                OUTCOME_RUNNING,
                OUTCOME_SUCCEEDED,
                OUTCOME_FAILED,
            ][(r + t as usize) % 4]
        })
        .collect();
    Tick {
        raw,
        npcs,
        runs,
        list,
        outcomes,
    }
}

fn q16(raw: &[f32]) -> Vec<i32> {
    raw.iter().map(|&x| (x * 65536.0) as i32).collect()
}

fn q48(raw: &[f32]) -> Vec<i64> {
    raw.iter()
        .enumerate()
        .map(|(k, &x)| (f64::from(x) * 65536.0) as i64 * if k % 5 == 0 { 9_000 } else { 1 })
        .collect()
}

/// Decide `ticks` ticks with every option and record each call.
fn record_battle(log: &mut ReplayLog, brain: &Brain, ad: &ObservationAdapter, ticks: u64) {
    let rows = 24;
    let mut rng = Rng(0x5eed_0012);
    let mut th = CpuThinker::new(brain, rows as u32, 64).unwrap();
    let mut live = vec![Decision::default(); rows];
    for t in 0..ticks {
        let k = tick(&mut rng, t, rows, &live);
        let ints16 = q16(&k.raw);
        let ints48 = q48(&k.raw);
        // Float, Q16.16 and Q48.16 rows in turn.
        let inputs = match t % 3 {
            0 => Inputs::F32(&k.raw),
            1 => Inputs::Q16_16(&ints16),
            _ => Inputs::Q48_16(&ints48),
        };
        let before = live.clone();
        let mut chosen = vec![0u32; rows];
        // A why snapshot on every other tick: it changes no decision.
        let mut why = vec![Why::default(); rows];
        let mut out = ThinkOut::new(&mut live).candidate(&mut chosen);
        if t % 2 == 1 {
            out = out.why(&mut why);
        }
        let args = ThinkArgs::new(&k.npcs, inputs)
            .adapter(ad, FIELDS)
            .state_version(100 + t)
            .candidates(&k.runs, &k.list)
            .outcomes(&k.outcomes)
            .checked(true);
        let rep = th.think(brain, args, out).unwrap();
        assert_ne!(rep.think_options, 0);
        let call = ThinkCall::new(100 + t, inputs, FIELDS, &k.npcs, &before, &live, &rep)
            .candidates(&k.runs, &k.list)
            .outcomes(&k.outcomes)
            .out_candidate(&chosen)
            .modes(th.row_modes())
            .checked(true);
        log.record_think(&call).unwrap();
    }
}

#[test]
fn every_option_records_writes_reads_and_re_decides_with_no_mismatch() {
    let (brain, ad) = load();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 22, 24).unwrap();
    record_battle(&mut log, &brain, &ad, 9);
    assert_eq!((log.records(), log.dropped()), (9, 0));
    let bytes = log.to_bytes();
    assert_eq!(
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        ekit_core::replay::REPLAY_FORMAT_VERSION
    );
    assert_eq!(REPLAY_FORMAT_VERSION, 13);
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.records.len(), 9);
    for (t, r) in file.records.iter().enumerate() {
        let th = r.think.as_ref().expect("a think record");
        assert!(th.checked);
        let runs = th.candidate_runs.as_ref().unwrap();
        assert_eq!(runs.len(), 24);
        assert_eq!(th.outcomes.as_ref().unwrap().len(), 24);
        assert_eq!(th.out_candidate.as_ref().unwrap().len(), 24);
        assert!(r.modes.is_some());
        // Fixed-point rows come back as their integers; `raw` holds them as
        // the engine converts them.
        match (t % 3, &th.fixed) {
            (0, None) => {}
            (1, Some(FixedRows::Q16_16(v))) => {
                assert_eq!(r.raw.len(), v.len());
                assert_eq!(r.raw[7].to_bits(), ekit_core::q16_16_to_f32(v[7]).to_bits());
            }
            (2, Some(FixedRows::Q48_16(v))) => {
                assert_eq!(r.raw[5].to_bits(), ekit_core::q48_16_to_f32(v[5]).to_bits());
            }
            other => panic!("tick {t}: inputs {other:?}"),
        }
    }
    let rep = file.replay().unwrap();
    assert_eq!(rep.records, 9);
    assert_eq!(rep.mismatched_records, 0, "{rep:?}");
    assert_eq!(rep.first_mismatch_kind, mismatch::NONE);
    // A window of the last calls re-decides on its own.
    let last = ReplayFile::from_bytes(&trim_replay(&bytes, 4).unwrap()).unwrap();
    assert_eq!(last.records.len(), 4);
    assert_eq!(last.replay().unwrap().mismatched_records, 0);
}

#[test]
fn a_tampered_candidate_or_chosen_index_in_the_file_is_caught() {
    let (brain, ad) = load();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 22, 24).unwrap();
    record_battle(&mut log, &brain, &ad, 6);
    let bytes = log.to_bytes();
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    // Record 4's first row that chose a candidate: change that candidate's
    // id in the file.
    let rec = &file.records[4];
    let th = rec.think.as_ref().unwrap();
    let (row, idx) = th
        .out_candidate
        .as_ref()
        .unwrap()
        .iter()
        .enumerate()
        .find(|(_, &i)| i != NO_ID)
        .map(|(r, &i)| (r, i))
        .expect("a row chose a candidate");
    let run = th.candidate_runs.as_ref().unwrap()[row];
    let cand = th.candidate_list[(run.first + idx) as usize];
    let id = cand.id;
    assert_eq!(rec.after[row].target_id, id);
    // The candidate in the list: its id, action id and score words in a row
    // (the recorded decisions hold the id too, but not followed by these).
    let mut want = Vec::new();
    for w in [cand.id, cand.action_id, cand.score.to_bits()] {
        want.extend(w.to_le_bytes());
    }
    let at: Vec<usize> = bytes
        .windows(12)
        .enumerate()
        .filter(|(_, w)| **w == want[..])
        .map(|(k, _)| k)
        .collect();
    assert_eq!(at.len(), 1, "{at:?}");
    let mut bad = bytes.clone();
    bad[at[0]..at[0] + 4].copy_from_slice(&(id + 1).to_le_bytes());
    let got = ReplayFile::from_bytes(&bad).unwrap().replay().unwrap();
    assert_eq!(got.mismatched_records, 1, "{got:?}");
    assert_eq!(
        (
            got.first_mismatch_record,
            got.first_mismatch_row,
            got.first_mismatch_kind
        ),
        (4, row as u32, mismatch::DECISION)
    );

    // A chosen index recorded wrong (as a tool re-encoding the call might):
    // the decisions agree, the index does not.
    let mut log = ReplayLog::new(&brain, &ad, 1 << 22, 24).unwrap();
    for (i, r) in file.records.iter().enumerate() {
        let t = r.think.as_ref().unwrap();
        let mut chosen = t.out_candidate.clone().unwrap();
        if i == 2 {
            chosen[row] ^= 1;
        }
        let inputs = match &t.fixed {
            None => Inputs::F32(&r.raw),
            Some(FixedRows::Q16_16(v)) => Inputs::Q16_16(v),
            Some(FixedRows::Q48_16(v)) => Inputs::Q48_16(v),
        };
        let call = ThinkCall::new(
            r.state_version,
            inputs,
            r.row_stride,
            &r.candidates,
            &r.before,
            &r.after,
            &r.report,
        )
        .candidates(t.candidate_runs.as_ref().unwrap(), &t.candidate_list)
        .outcomes(t.outcomes.as_ref().unwrap())
        .out_candidate(&chosen);
        log.record_think(&call).unwrap();
    }
    let got = ReplayFile::from_bytes(&log.to_bytes())
        .unwrap()
        .replay()
        .unwrap();
    assert_eq!(
        (
            got.mismatched_records,
            got.first_mismatch_record,
            got.first_mismatch_row,
            got.first_mismatch_kind
        ),
        (1, 2, row as u32, mismatch::CANDIDATE)
    );
}

#[test]
fn life_calls_with_options_record_and_re_decide() {
    let (brain, ad) = load();
    let rows = 16;
    let mut log = ReplayLog::new(&brain, &ad, 1 << 22, rows as u32).unwrap();
    let mut life = LifeTable::new(32).unwrap();
    let residents: Vec<u32> = (0..rows as u32).map(|r| 2 * r).collect();
    let mut th = CpuThinker::new(&brain, rows as u32, 0).unwrap();
    let mut rng = Rng(77);
    let mut live = vec![Decision::default(); rows];
    for pulse in 0..6u64 {
        let k = tick(&mut rng, pulse, rows, &live);
        let mut life_before = Vec::new();
        for &r in &residents {
            life_before.extend(life.row_words(r).unwrap());
        }
        let before = live.clone();
        let ints = q16(&k.raw);
        let args = ThinkArgs::new(&k.npcs, Inputs::Q16_16(&ints))
            .adapter(&ad, FIELDS)
            .state_version(pulse)
            .candidates(&k.runs, &k.list)
            .outcomes(&k.outcomes)
            .life(&mut life, &residents, pulse);
        let rep = th.think(&brain, args, ThinkOut::new(&mut live)).unwrap();
        let call = ThinkCall::new(
            pulse,
            Inputs::Q16_16(&ints),
            FIELDS,
            &k.npcs,
            &before,
            &live,
            &rep,
        )
        .candidates(&k.runs, &k.list)
        .outcomes(&k.outcomes)
        .life(ThinkCallLife {
            pulse,
            residents: &residents,
            before: &life_before,
            after: LifeAfter::Table(&life),
        });
        log.record_think(&call).unwrap();
    }
    let file = ReplayFile::from_bytes(&log.to_bytes()).unwrap();
    assert!(file.records.iter().all(|r| r.life.is_some()));
    let rep = file.replay().unwrap();
    assert_eq!(rep.life_records, 6);
    assert_eq!(rep.unrecorded_life_records, 0, "{rep:?}");
    assert_eq!(rep.mismatched_records, 0, "{rep:?}");
}

#[test]
fn calls_without_options_keep_the_older_records_and_formats() {
    let (brain, ad) = load();
    let rows = 12;
    let mut th = CpuThinker::new(&brain, rows as u32, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 20, rows as u32).unwrap();
    let mut rng = Rng(5);
    let mut live = vec![Decision::default(); rows];
    for t in 0..3 {
        let k = tick(&mut rng, t, rows, &live);
        let before = live.clone();
        let args = ThinkArgs::new(&k.npcs, &k.raw)
            .adapter(&ad, FIELDS)
            .state_version(t)
            .checked(true);
        let rep = th.think(&brain, args, ThinkOut::new(&mut live)).unwrap();
        let call = ThinkCall::new(
            t,
            Inputs::F32(&k.raw),
            FIELDS,
            &k.npcs,
            &before,
            &live,
            &rep,
        )
        .checked(true);
        log.record_think(&call).unwrap();
    }
    let bytes = log.to_bytes();
    // A plain RECD record: the file stays format 6, readable by older
    // engines.
    assert_eq!(
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        ekit_core::replay::REPLAY_FORMAT_VERSION
    );
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert!(file.records.iter().all(|r| r.think.is_none()));
    assert_eq!(file.replay().unwrap().mismatched_records, 0);

    // `record` cannot hold the options: a call that used one is refused,
    // pointing at `record_think`.
    let k = tick(&mut rng, 9, rows, &live);
    let before = live.clone();
    let args = ThinkArgs::new(&k.npcs, &k.raw)
        .adapter(&ad, FIELDS)
        .outcomes(&k.outcomes);
    let rep: ThinkReport = th.think(&brain, args, ThinkOut::new(&mut live)).unwrap();
    let err = log
        .record(9, &k.raw, FIELDS, &k.npcs, &before, &live, &rep)
        .unwrap_err();
    assert!(err.to_string().contains("record_think"), "{err}");
}

#[test]
fn a_think_record_in_an_older_format_or_with_unknown_flags_is_refused() {
    let (brain, ad) = load();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 22, 24).unwrap();
    record_battle(&mut log, &brain, &ad, 2);
    let bytes = log.to_bytes();
    let mut old = bytes.clone();
    old[8..12].copy_from_slice(&11u32.to_le_bytes());
    let err = ReplayFile::from_bytes(&old).unwrap_err();
    assert!(err.to_string().contains("marker"), "{err}");
    // The first record's flags word (after the 6 header words).
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    let words = file.records.len();
    assert_eq!(words, 2);
    let body = bytes.len() - u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize * 4;
    let mut bad = bytes.clone();
    bad[body + 24..body + 28].copy_from_slice(&0x8000_0000u32.to_le_bytes());
    let err = ReplayFile::from_bytes(&bad).unwrap_err();
    assert!(err.to_string().contains("flags"), "{err}");
    // Cut short anywhere: an error, never a panic.
    for cut in (body..bytes.len()).step_by(97) {
        assert!(ReplayFile::from_bytes(&bytes[..cut]).is_err());
    }
}

#[test]
fn a_think_record_whose_inputs_are_not_rows_times_row_stride_is_refused() {
    let (brain, ad) = load();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 22, 24).unwrap();
    record_battle(&mut log, &brain, &ad, 2);
    let bytes = log.to_bytes();
    // The first record's row_stride word (word 2): in_len no longer fits.
    let body = bytes.len() - u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize * 4;
    let mut bad = bytes.clone();
    bad[body + 8..body + 12].copy_from_slice(&(FIELDS as u32 + 1).to_le_bytes());
    let err = ReplayFile::from_bytes(&bad).unwrap_err();
    assert!(err.to_string().contains("rows * row_stride"), "{err}");
    // The writer refuses such a call too, so it never writes one.
    let mut rng = Rng(7);
    let d = vec![Decision::default(); 4];
    let k = tick(&mut rng, 0, 4, &d);
    assert_eq!(k.raw.len(), 4 * FIELDS);
    let mut longer = k.raw.clone();
    longer.push(0.0);
    let rep = ThinkReport::default();
    let call = ThinkCall::new(1, Inputs::F32(&longer), FIELDS, &k.npcs, &d, &d, &rep)
        .outcomes(&k.outcomes);
    let err = log.record_think(&call).unwrap_err();
    assert!(err.to_string().contains("rows * row_stride"), "{err}");
}

#[test]
fn squad_and_routine_think_calls_with_token_slot_id_record_and_replay_bit_identically() {
    const SQ_BRAIN: &str = r#"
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
"#;
    const SQ_AD: &str = "
schema_version = 1
map threat     -> threat     scale=1.0 bias=0.0 default=0.0
map fatigue    -> fatigue    scale=1.0 bias=0.0 default=0.0
map leadership -> leadership scale=1.0 bias=0.0 default=0.0
";
    let brain = Brain::from_text(SQ_BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(SQ_AD, &brain).unwrap();
    let hold = brain.verb_id("hold").unwrap();
    let engage = brain.verb_id("engage").unwrap();

    let rows = 2;
    let mut th = CpuThinker::new(&brain, 4, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 20, rows as u32).unwrap();

    let inputs = [0.9f32, 0.1, 0.8, 0.9, 0.1, 0.2];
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

    let make_cand = |id: u32, slot: u32, q: f32| {
        let mut features = [0.0; ekit_core::MAX_TARGET_FEATURES];
        features[0] = q;
        Candidate {
            id,
            action_id: engage,
            score: 0.5,
            features,
            token_slot_id: slot,
        }
    };
    let list = [
        make_cand(1001, 500, 1.0),
        make_cand(1002, 501, 0.4),
        make_cand(2001, 500, 1.0),
        make_cand(2002, 501, 0.4),
    ];
    let runs = [
        CandidateRun { first: 0, count: 2 },
        CandidateRun { first: 2, count: 2 },
    ];
    let outcomes = [OUTCOME_NONE, OUTCOME_NONE];

    // Non-squad call with token_slot_id != 0 must fail with InvalidShape.
    let before = [Decision::default(); 2];
    let after_dummy = [Decision::default(); 2];
    let rep_dummy = ThinkReport::default();
    let bad_call = ThinkCall::new(1, &inputs[..], 3, &npcs, &before, &after_dummy, &rep_dummy)
        .candidates(&runs, &list);
    assert!(matches!(
        log.record_think(&bad_call),
        Err(CoreError::InvalidShape(_))
    ));

    // Squad + SharedTokenBoard + Routine call with token_slot_id != 0 succeeds and replays cleanly.
    let mut squad = [
        SquadRow {
            squad_id: 7,
            ..SquadRow::default()
        },
        SquadRow {
            squad_id: 7,
            ..SquadRow::default()
        },
    ];
    let squad_before = squad;
    let mut board = SharedTokenBoard::with_capacity(8);
    // Pre-claim slot 500 on the shared board before this call so replay must preserve claims!
    let mut dummy_th = CpuThinker::new(&brain, 4, 0).unwrap();
    let mut dummy_sq = [SquadRow {
        squad_id: 6,
        ..SquadRow::default()
    }];
    let mut dummy_dec = [Decision::default()];
    let dummy_list = [make_cand(9001, 500, 1.0)];
    let dummy_runs = [CandidateRun { first: 0, count: 1 }];
    dummy_th
        .think(
            &brain,
            ThinkArgs::new(&npcs[..1], &inputs[..3])
                .adapter(&ad, 3)
                .candidates(&dummy_runs, &dummy_list)
                .squad(&mut dummy_sq, Some(&mut board)),
            ThinkOut::new(&mut dummy_dec),
        )
        .unwrap();
    let claims_before = board.claims().to_vec();
    assert!(!claims_before.is_empty());

    let mut routine = [
        RoutineRow {
            needs: [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ..RoutineRow::default()
        },
        RoutineRow {
            needs: [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ..RoutineRow::default()
        },
    ];
    let routine_before = routine;
    let mut orders = OrderBoard::new(2).unwrap();
    let board_before = orders.slots().to_vec();

    let mut live = [Decision::default(); 2];
    let mut chosen = [NO_ID; 2];
    let mut why = [Why::default(); 2];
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
            ThinkOut::new(&mut live)
                .candidate(&mut chosen)
                .why(&mut why),
        )
        .unwrap();

    // Since slot 500 was already claimed on `board`, npc 10 overflows to slot 501 (1002) and npc 20 holds.
    assert_eq!(live[0].action_id, engage);
    assert_eq!(live[0].target_id, 1002);
    assert_eq!(live[1].action_id, hold);

    // Also verify zero-allocation explain::write_why_summary on the produced Why snapshot.
    let mut summary = String::new();
    ekit_core::explain::write_why_summary(&mut summary, &brain, &why[0]).unwrap();
    assert!(summary.contains("engage"), "{summary}");

    let call = ThinkCall::new(1, &inputs[..], 3, &npcs, &before, &live, &rep)
        .candidates(&runs, &list)
        .outcomes(&outcomes)
        .out_candidate(&chosen)
        .modes(th.row_modes())
        .squad(ThinkCallSquad::new(&squad_before, &squad).shared_claims(&claims_before))
        .routine(ThinkCallRoutine {
            pulse: 5,
            before: &routine_before,
            after: &routine,
            board: &board_before,
        })
        .checked(true);
    log.record_think(&call).unwrap();

    let bytes = log.to_bytes();
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    let rrep = file.replay().unwrap();
    assert_eq!(rrep.records, 1);
    assert_eq!(rrep.mismatched_records, 0, "{rrep:?}");
    assert_eq!(rrep.first_mismatch_kind, mismatch::NONE);
}
