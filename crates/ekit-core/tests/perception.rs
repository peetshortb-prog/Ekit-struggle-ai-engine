//! Perception and memory helpers: exact bits, decay, capacity limits,
//! bindings into the thinker's rows, search waypoints and replays.

use ekit_core::perception::{
    half_life_decay, hearing, vision, OUTPUT_NAMES, OUT_HAS_LAST_KNOWN, OUT_HEARD_NOISE, OUT_HURT,
    OUT_LAST_SEEN_AGE, OUT_LAST_SEEN_DIST, OUT_MAX_THREAT, OUT_SEARCHED_NEARBY, OUT_SEEN,
    OUT_SEEN_PLAYER, OUT_SUSPICION, PERCEIVE_SEARCHING, STIMULUS_DAMAGE, STIMULUS_SIGHT,
    STIMULUS_SOUND,
};
use ekit_core::{
    Brain, CpuThinker, Decision, MemoryConfig, MemoryTable, NoiseEvent, NpcCandidates,
    ObservationAdapter, PerceiveInput, PerceiveTarget, PerceptionBinding, ReplayFile, ReplayLog,
    SearchWaypoint, MAX_KNOWN_TARGETS, MAX_SEARCHED, MAX_STIMULI, NO_ID,
};

const GUARD: &str = include_str!("../../../examples/stealth_guard_perception.brain");
const GUARD_ADAPTER: &str = include_str!("../../../examples/stealth_guard_perception.adapter");
const COMPANION: &str = include_str!("../../../examples/companion_perception.brain");

fn player(pos: [f32; 3]) -> PerceiveTarget {
    PerceiveTarget {
        target_id: 7,
        hostile: 1,
        pos,
        ..PerceiveTarget::default()
    }
}

fn looking(row: u32, pos: [f32; 3], facing: [f32; 3], targets: &[PerceiveTarget]) -> PerceiveInput {
    let mut i = PerceiveInput {
        row,
        pos,
        facing,
        target_count: targets.len() as u32,
        ..PerceiveInput::default()
    };
    i.targets[..targets.len()].copy_from_slice(targets);
    i
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn one_pulse_gives_exact_outputs() {
    let cfg = MemoryConfig::default();
    let mut m = MemoryTable::new(&cfg, 2).unwrap();
    let noise = NoiseEvent {
        pos: [0.0, 0.0, 6.0],
        loudness: 0.8,
        radius: 12.0,
        source_id: 7,
        ..NoiseEvent::default()
    };
    // Row 0 sees the player 10 m ahead; row 1 only hears the noise.
    let inputs = [
        looking(0, [0.0; 3], [1.0, 0.0, 0.0], &[player([10.0, 0.0, 0.0])]),
        looking(1, [0.0; 3], [-1.0, 0.0, 0.0], &[player([10.0, 0.0, 0.0])]),
    ];
    m.perceive(&inputs, &[noise]).unwrap();
    let o0 = m.outputs(0).unwrap();
    // seen 0.5; suspicion 0.25 * max(0.5, 0.6 * heard) = 0.125.
    assert_eq!(o0[OUT_SEEN], 0.5);
    assert_eq!(o0[OUT_SEEN_PLAYER], 1.0);
    assert_eq!(o0[OUT_HEARD_NOISE], 0.8 * (1.0 - 36.0 / 144.0));
    assert_eq!(o0[OUT_SUSPICION], 0.125);
    assert_eq!(o0[OUT_LAST_SEEN_AGE], 0.0);
    assert_eq!(o0[OUT_LAST_SEEN_DIST], 10.0);
    assert_eq!(o0[OUT_HAS_LAST_KNOWN], 1.0);
    // The player was seen (hostile): threat 0.1 * 0.5.
    assert_eq!(o0[OUT_MAX_THREAT], 0.05);
    let o1 = m.outputs(1).unwrap();
    assert_eq!(o1[OUT_SEEN], 0.0);
    assert_eq!(o1[OUT_SEEN_PLAYER], 0.0);
    // No sighting: the noise becomes the last-known position.
    assert_eq!(o1[OUT_LAST_SEEN_DIST], 6.0);
    assert_eq!(o1[OUT_SUSPICION], 0.25 * (0.6 * 0.6));
    assert_eq!(m.view(1).unwrap().last_kind, STIMULUS_SOUND);
    assert_eq!(m.view(0).unwrap().last_kind, STIMULUS_SIGHT);
    // Every output's bits, fixed once: the same on every CI platform.
    assert_eq!(
        bits(o0),
        [
            0x3e00_0000,
            0x3f00_0000,
            0x3f80_0000,
            0,
            0x4120_0000,
            0x3f19_999a,
            0,
            0,
            0x3f80_0000,
            0x3d4c_cccd
        ]
    );
    assert_eq!(
        bits(o1),
        [
            0x3db8_51ec,
            0,
            0,
            0,
            0x40c0_0000,
            0x3f19_999a,
            0,
            0,
            0x3f80_0000,
            0
        ]
    );
}

#[test]
fn the_pure_helpers_match_the_table() {
    let cfg = MemoryConfig::default();
    let t = PerceiveTarget {
        light: 0.4,
        cover: 0.25,
        ..player([4.0, 3.0, 1.0])
    };
    let v = vision(&cfg, [0.0; 3], [0.6, 0.8, 0.0], &t);
    let mut m = MemoryTable::new(&cfg, 1).unwrap();
    m.perceive(&[looking(0, [0.0; 3], [0.6, 0.8, 0.0], &[t])], &[])
        .unwrap();
    assert_eq!(m.outputs(0).unwrap()[OUT_SEEN].to_bits(), v.to_bits());
    assert_eq!(
        v.to_bits(),
        0x3e8c_303c,
        "vision {v} = {:#010x}",
        v.to_bits()
    );
    let n = NoiseEvent {
        pos: [1.0, 2.0, 2.0],
        loudness: 0.9,
        radius: 5.0,
        ..NoiseEvent::default()
    };
    let h = hearing([0.0; 3], 0.75, &n);
    assert_eq!(
        h.to_bits(),
        0x3edd_2f19,
        "hearing {h} = {:#010x}",
        h.to_bits()
    );
}

#[test]
fn suspicion_decays_by_exactly_the_factor_then_reaches_zero() {
    let cfg = MemoryConfig {
        suspicion_decay: half_life_decay(8),
        ..MemoryConfig::default()
    };
    let mut m = MemoryTable::new(&cfg, 1).unwrap();
    let see = looking(0, [0.0; 3], [1.0, 0.0, 0.0], &[player([2.0, 0.0, 0.0])]);
    for _ in 0..10 {
        m.perceive(&[see], &[]).unwrap();
    }
    let peak = m.outputs(0).unwrap()[OUT_SUSPICION];
    assert_eq!(peak, 1.0);
    let quiet = looking(0, [0.0; 3], [1.0, 0.0, 0.0], &[]);
    let mut want = peak;
    let mut pulses = 0;
    while want > 0.0 {
        m.perceive(&[quiet], &[]).unwrap();
        want *= cfg.suspicion_decay;
        if want < 1.0 / 4096.0 {
            want = 0.0;
        }
        assert_eq!(
            m.outputs(0).unwrap()[OUT_SUSPICION].to_bits(),
            want.to_bits()
        );
        pulses += 1;
    }
    // Half-life 8: 1/4096 is 12 halvings, ~96 pulses.
    assert!((90..=100).contains(&pulses), "{pulses}");
    // The last-known position ages and caps at max_age.
    for _ in 0..1000 {
        m.perceive(&[quiet], &[]).unwrap();
    }
    assert_eq!(m.outputs(0).unwrap()[OUT_LAST_SEEN_AGE], cfg.max_age as f32);
}

/// A busy scenario: guards on posts, a player walking through, noises,
/// damage and searching, for `pulses` pulses.
fn scenario(m: &mut MemoryTable, pulses: u32) -> u64 {
    let rows = m.rows();
    let mut seed = 0x51ce_u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 40) as u32) as f32 / (1u32 << 24) as f32
    };
    let mut inputs = Vec::with_capacity(rows as usize);
    let mut h = 0u64;
    for p in 0..pulses {
        inputs.clear();
        let px = (p % 200) as f32 * 0.25 - 25.0;
        let pl = [px, 0.0, 3.0 * rnd()];
        for r in 0..rows {
            let post = [r as f32 * 6.0 - 20.0, 0.0, 0.0];
            let mut i = looking(
                r,
                post,
                [rnd() - 0.5, 0.0, rnd() - 0.2],
                &[
                    PerceiveTarget {
                        light: rnd(),
                        cover: if rnd() < 0.3 { rnd() } else { 0.0 },
                        occluded: u32::from(rnd() < 0.2),
                        ..player(pl)
                    },
                    PerceiveTarget {
                        target_id: 100 + (p % 11),
                        hostile: 0,
                        pos: [post[0] + 2.0, 0.0, 1.0],
                        ..PerceiveTarget::default()
                    },
                ],
            );
            if rnd() < 0.02 {
                i.damage = rnd();
                i.damage_from = 7;
            }
            if rnd() < 0.4 {
                i.flags = PERCEIVE_SEARCHING;
                i.pos[0] += rnd() * 10.0;
            }
            i.hearing = 0.5 + rnd() * 0.5;
            // Some guards sleep through some pulses (no decay for them).
            if p % 7 != r % 7 {
                inputs.push(i);
            }
        }
        let noises = [
            NoiseEvent {
                pos: pl,
                loudness: if p % 13 < 3 { 0.9 } else { 0.2 },
                radius: 15.0,
                source_id: 7,
                ..NoiseEvent::default()
            },
            NoiseEvent {
                pos: [rnd() * 40.0 - 20.0, 0.0, rnd() * 5.0],
                loudness: rnd(),
                radius: 8.0,
                source_id: NO_ID,
                ..NoiseEvent::default()
            },
        ];
        m.perceive(&inputs, &noises).unwrap();
        h ^= m.digest().rotate_left(p % 64);
    }
    h
}

#[test]
fn ten_thousand_pulses_give_the_same_bits_on_every_platform() {
    let mut m = MemoryTable::new(&MemoryConfig::default(), 8).unwrap();
    let got = scenario(&mut m, 10_000);
    // Twice in one process: no hidden state outside the table.
    let mut again = MemoryTable::new(&MemoryConfig::default(), 8).unwrap();
    assert_eq!(scenario(&mut again, 10_000), got);
    assert_eq!(m.digest(), again.digest());
    assert_eq!(m.state_hash(got), again.state_hash(got));
    for r in 0..8 {
        let o = m.outputs(r).unwrap();
        for (k, v) in o.iter().enumerate() {
            assert!(v.is_finite() && *v >= 0.0, "{} = {v}", OUTPUT_NAMES[k]);
        }
        assert!(o[OUT_SUSPICION] <= 1.0 && o[OUT_SEARCHED_NEARBY] <= 1.0);
    }
    assert_eq!(
        got, 0x0b4f_9b24_4c12_cb05,
        "this machine evolves the memory differently ({got:#018x})"
    );
    // The lockstep hash of the same memory, pinned like the outputs.
    let h = m.state_hash(7);
    assert_eq!(
        h, 0x1183_5c30_aaad_1f0e,
        "this machine hashes the memory differently ({h:#018x})"
    );
}

#[test]
fn rings_hold_their_capacity_and_replace_oldest_or_weakest() {
    let cfg = MemoryConfig {
        search_decay: 0.999,
        ..MemoryConfig::default()
    };
    let mut m = MemoryTable::new(&cfg, 1).unwrap();
    // 20 noises, one per pulse: the ring keeps the 8 newest, newest first.
    for p in 0..20 {
        let n = NoiseEvent {
            pos: [p as f32, 0.0, 0.0],
            loudness: 1.0,
            radius: 100.0,
            source_id: p,
            ..NoiseEvent::default()
        };
        m.perceive(&[looking(0, [0.0; 3], [1.0, 0.0, 0.0], &[])], &[n])
            .unwrap();
    }
    assert_eq!(m.view(0).unwrap().stimulus_count, MAX_STIMULI as u32);
    for i in 0..MAX_STIMULI as u32 {
        let s = m.stimulus(0, i).unwrap().unwrap();
        assert_eq!(
            (s.kind, s.source_id, s.age_pulses),
            (STIMULUS_SOUND, 19 - i, i)
        );
    }
    assert!(m.stimulus(0, MAX_STIMULI as u32).unwrap().is_none());
    // 30 searched cells: 16 kept, the oldest (weakest) replaced first.
    for c in 0..30 {
        let mut i = looking(0, [c as f32 * 2.0 + 0.5, 0.0, 0.0], [1.0, 0.0, 0.0], &[]);
        i.flags = PERCEIVE_SEARCHING;
        m.perceive(&[i], &[]).unwrap();
    }
    let s = m.searched(0).unwrap();
    assert_eq!(s.len(), MAX_SEARCHED);
    let mut cells: Vec<i32> = s.iter().map(|s| s.cell[0]).collect();
    cells.sort_unstable();
    assert_eq!(cells, (14..30).collect::<Vec<_>>());
    // 12 friends seen: 8 known.
    for f in 0..12u32 {
        let t = PerceiveTarget {
            target_id: 200 + f,
            hostile: 0,
            pos: [3.0, 0.0, 0.0],
            ..PerceiveTarget::default()
        };
        m.perceive(&[looking(0, [0.0; 3], [1.0, 0.0, 0.0], &[t])], &[])
            .unwrap();
    }
    assert_eq!(m.view(0).unwrap().known_count, MAX_KNOWN_TARGETS as u32);
    assert!(m.known_target(0, 211).unwrap().is_some());
    // Reset forgets everything.
    m.reset_row(0).unwrap();
    let v = m.view(0).unwrap();
    assert_eq!(
        (v.stimulus_count, v.searched_count, v.known_count),
        (0, 0, 0)
    );
    assert_eq!(v.has_last_known, 0);
    assert_eq!(v.outputs[OUT_LAST_SEEN_AGE], cfg.max_age as f32);
}

#[test]
fn bad_inputs_change_nothing() {
    let mut m = MemoryTable::new(&MemoryConfig::default(), 2).unwrap();
    let ok = looking(0, [0.0; 3], [1.0, 0.0, 0.0], &[player([3.0, 0.0, 0.0])]);
    m.perceive(&[ok], &[]).unwrap();
    let before = m.digest();
    let mut far = ok;
    far.row = 2;
    let mut many = ok;
    many.target_count = 5;
    let mut nan = ok;
    nan.facing[1] = f32::NAN;
    let mut flag = ok;
    flag.flags = 2;
    let mut res = ok;
    res.targets[0].reserved[1] = 1;
    for bad in [far, many, nan, flag, res] {
        assert!(m.perceive(&[ok, bad], &[]).is_err());
    }
    // The same row twice.
    assert!(m.perceive(&[ok, ok], &[]).is_err());
    let loud = NoiseEvent {
        radius: f32::INFINITY,
        ..NoiseEvent::default()
    };
    assert!(m.perceive(&[ok], &[loud]).is_err());
    assert_eq!(m.digest(), before);
    assert!(MemoryTable::new(&MemoryConfig::default(), 0).is_err());
    assert!(m.reset_row(2).is_err());
    assert!(m.outputs(5).is_err());
}

#[test]
fn damage_points_at_the_attacker_and_raises_threat() {
    let mut m = MemoryTable::new(&MemoryConfig::default(), 1).unwrap();
    // Shot from behind by a hidden player.
    let mut i = looking(0, [0.0; 3], [1.0, 0.0, 0.0], &[player([-8.0, 0.0, 0.0])]);
    i.damage = 0.5;
    i.damage_from = 7;
    m.perceive(&[i], &[]).unwrap();
    let o = m.outputs(0).unwrap();
    assert_eq!(o[OUT_HURT], 0.5);
    assert_eq!(o[OUT_SEEN], 0.0);
    assert_eq!(o[OUT_LAST_SEEN_DIST], 8.0);
    assert_eq!(o[OUT_SUSPICION], 0.125);
    assert_eq!(o[OUT_MAX_THREAT], 0.5);
    assert_eq!(m.stimulus(0, 0).unwrap().unwrap().kind, STIMULUS_DAMAGE);
    let k = m.known_target(0, 7).unwrap().unwrap();
    assert_eq!((k.threat, k.familiarity), (0.5, 0.0));
}

#[test]
fn the_guard_adapter_binds_its_perception_fields_and_the_thinker_reads_them() {
    let brain = Brain::from_text(GUARD).unwrap();
    let ad = ObservationAdapter::from_text(GUARD_ADAPTER, &brain).unwrap();
    let b = PerceptionBinding::from_adapter(&brain, &ad);
    assert_eq!(b.bound(), 7);
    assert_eq!(
        b.columns[OUT_SUSPICION],
        ad.field_id("perceive.suspicion").unwrap()
    );
    assert_eq!(b.columns[OUT_HURT], NO_ID);
    assert_eq!(b.threat_slot, 1);
    assert_eq!(b.familiarity_slot, NO_ID);
    // A misspelt perception field is a plain adapter error.
    let bad = GUARD_ADAPTER.replace("perceive.heard_noise", "perceive.heard");
    let e = ObservationAdapter::from_text(&bad, &brain).unwrap_err();
    assert!(
        e.to_string().contains("unknown perception output 'heard'"),
        "{e}"
    );

    let mut m = MemoryTable::new(&MemoryConfig::default(), 4).unwrap();
    let inputs: Vec<PerceiveInput> = (0..4)
        .map(|r| {
            looking(
                3 - r,
                [0.0; 3],
                [1.0, 0.0, 0.0],
                &[player([2.0 + r as f32 * 4.0, 0.0, 0.0])],
            )
        })
        .collect();
    m.perceive(&inputs, &[]).unwrap();
    let stride = ad.num_fields() as usize;
    let mut raw = vec![f32::NAN; 4 * stride];
    let rows: Vec<u32> = inputs.iter().map(|i| i.row).collect();
    m.write_features(&b, &rows, &mut raw, stride).unwrap();
    for (i, &r) in rows.iter().enumerate() {
        let o = m.outputs(r).unwrap();
        for (k, &c) in b.columns.iter().enumerate() {
            if c != NO_ID {
                assert_eq!(raw[i * stride + c as usize].to_bits(), o[k].to_bits());
            }
        }
    }
    // Game fields stay as the game left them.
    assert!(raw[ad.field_id("health").unwrap() as usize].is_nan());
    // Bad shapes are refused.
    assert!(m
        .write_features(&b, &rows, &mut raw[..stride], stride)
        .is_err());
    assert!(m.write_features(&b, &rows, &mut raw, 3).is_err());
    assert!(m.write_features(&b, &[9], &mut raw, stride).is_err());

    // The thinker decides from them.
    let mut cands = vec![NpcCandidates::default(); 4];
    for (i, c) in cands.iter_mut().enumerate() {
        c.npc_id = i as u32;
        c.legal_count = brain.action_count();
        for v in 0..c.legal_count {
            c.legal_verbs[v as usize] = v;
        }
        c.target_ids[0] = 7;
        c.target_mask = 1;
    }
    m.write_target_features(&b, &rows, &mut cands).unwrap();
    let k = m.known_target(rows[0], 7).unwrap().unwrap();
    assert_eq!(cands[0].target_features[1], k.threat);
    let mut th = CpuThinker::new(&brain, 4, 0).unwrap();
    let mut dec = vec![Decision::default(); 4];
    let rep = th
        .think_batch(&brain, 1, Some(&ad), &raw, stride, &cands, &mut dec, 4)
        .unwrap();
    assert_eq!(rep.rows_failed, 0);
}

#[test]
fn a_companion_binds_feature_rows_and_scores_friends_and_threats() {
    let brain = Brain::from_text(COMPANION).unwrap();
    let b = PerceptionBinding::from_features(&brain);
    assert_eq!(b.bound(), 3);
    assert_eq!((b.familiarity_slot, b.threat_slot), (1, 2));
    let cfg = MemoryConfig {
        familiarity_rise: 0.1,
        ..MemoryConfig::default()
    };
    let mut m = MemoryTable::new(&cfg, 1).unwrap();
    let friend = PerceiveTarget {
        target_id: 1,
        hostile: 0,
        pos: [2.0, 0.0, 0.0],
        ..PerceiveTarget::default()
    };
    let foe = PerceiveTarget {
        target_id: 2,
        hostile: 1,
        pos: [6.0, 0.0, 0.0],
        ..PerceiveTarget::default()
    };
    for _ in 0..30 {
        m.perceive(&[looking(0, [0.0; 3], [1.0, 0.0, 0.0], &[friend])], &[])
            .unwrap();
    }
    let mut hit = looking(0, [0.0; 3], [1.0, 0.0, 0.0], &[friend, foe]);
    hit.damage = 0.6;
    hit.damage_from = 2;
    m.perceive(&[hit], &[]).unwrap();
    let mut c = NpcCandidates {
        target_mask: 0b11,
        ..NpcCandidates::default()
    };
    c.target_ids[..2].copy_from_slice(&[1, 2]);
    m.write_target_features(&b, &[0], std::slice::from_mut(&mut c))
        .unwrap();
    let (f, t) = (
        &c.target_features[..ekit_core::MAX_TARGET_FEATURES],
        &c.target_features[ekit_core::MAX_TARGET_FEATURES..2 * ekit_core::MAX_TARGET_FEATURES],
    );
    assert!(f[1] > 0.5 && f[2] < 0.01, "friend {f:?}");
    assert!(t[2] > 0.5 && t[1] < 0.2, "foe {t:?}");
    let mut feats = [0.0f32; 4];
    m.write_features(&b, &[0], &mut feats, 4).unwrap();
    assert_eq!(feats[brain.feature_id("hurt").unwrap() as usize], 0.6);
    // The companion attacks the one who hurt it, not its friend.
    c.legal_count = brain.action_count();
    for v in 0..c.legal_count {
        c.legal_verbs[v as usize] = v;
    }
    feats[brain.feature_id("hp_ratio").unwrap() as usize] = 1.0;
    let mut th = CpuThinker::new(&brain, 1, 0).unwrap();
    let mut dec = [Decision::default()];
    th.think_batch(&brain, 1, None, &feats, 4, &[c], &mut dec, 1)
        .unwrap();
    assert_eq!(dec[0].action_id, brain.verb_id("attack").unwrap());
    assert_eq!(dec[0].target_id, 2);
}

#[test]
fn search_waypoints_skip_searched_spots_nearest_first() {
    let cfg = MemoryConfig::default();
    let mut m = MemoryTable::new(&cfg, 1).unwrap();
    // A sighting at (10, 0, 0) sets the last-known position.
    m.perceive(
        &[looking(
            0,
            [0.0; 3],
            [1.0, 0.0, 0.0],
            &[player([10.0, 0.0, 0.0])],
        )],
        &[],
    )
    .unwrap();
    m.mark_searched(0, [11.0, 0.0, 0.5]).unwrap();
    let wp = |id: u32, x: f32| SearchWaypoint {
        id,
        pos: [x, 0.0, 0.0],
        ..SearchWaypoint::default()
    };
    let wps = [
        wp(5, 13.0),
        wp(4, 7.0),  // 3 m: as near as id 5, lower id first
        wp(3, 11.5), // in the searched cell: skipped
        wp(9, 30.0), // out of search_radius
        wp(2, 9.0),
        wp(NO_ID, 10.0),
        wp(8, 4.0),
    ];
    let mut out = [0u32; 8];
    let n = m.propose_search(0, &wps, &mut out).unwrap();
    assert_eq!(&out[..n], &[2, 4, 5, 8]);
    let mut two = [0u32; 2];
    assert_eq!(m.propose_search(0, &wps, &mut two).unwrap(), 2);
    assert_eq!(two, [2, 4]);
    let mut c = NpcCandidates::default();
    assert_eq!(m.fill_search(0, &wps, &mut c).unwrap(), 4);
    assert_eq!(&c.waypoint_ids[..5], &[2, 4, 5, 8, NO_ID]);
    assert_eq!(c.waypoint_mask, 0b1111);
    assert_eq!(c.waypoint_costs[0], 1.0);
    // searched_nearby counts the marked cell.
    assert_eq!(m.outputs(0).unwrap()[OUT_SEARCHED_NEARBY], 0.25);
}

fn guard_pulse(
    m: &mut MemoryTable,
    log: &mut ReplayLog,
    b: &PerceptionBinding,
    p: u32,
) -> Vec<PerceiveInput> {
    let inputs: Vec<PerceiveInput> = (0..3)
        .map(|r| {
            let mut i = looking(
                r,
                [r as f32 * 5.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                &[player([p as f32 * 0.5, 0.0, 1.0])],
            );
            i.flags = if p.is_multiple_of(3) {
                PERCEIVE_SEARCHING
            } else {
                0
            };
            i
        })
        .collect();
    let n = [NoiseEvent {
        pos: [p as f32 * 0.5, 0.0, 1.0],
        loudness: 0.5,
        radius: 10.0,
        source_id: 7,
        ..NoiseEvent::default()
    }];
    m.perceive_recorded(log, b, 0, &inputs, &n).unwrap();
    inputs
}

#[test]
fn a_recorded_stealth_pulse_replays_bit_for_bit_and_catches_tampering() {
    let brain = Brain::from_text(GUARD).unwrap();
    let ad = ObservationAdapter::from_text(GUARD_ADAPTER, &brain).unwrap();
    let b = PerceptionBinding::from_adapter(&brain, &ad);
    let stride = ad.num_fields() as usize;
    let mut m = MemoryTable::new(&MemoryConfig::default(), 3).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 4 << 20, 3).unwrap();
    let mut th = CpuThinker::new(&brain, 3, 0).unwrap();
    let mut live = vec![Decision::default(); 3];
    let mut modes = [ekit_core::ModeState::default(); 3];
    for p in 0..30 {
        let inputs = guard_pulse(&mut m, &mut log, &b, p);
        let rows: Vec<u32> = inputs.iter().map(|i| i.row).collect();
        let mut raw = vec![1.0f32; 3 * stride];
        m.write_features(&b, &rows, &mut raw, stride).unwrap();
        let mut cands: Vec<NpcCandidates> = (0..3)
            .map(|i| {
                let mut c = NpcCandidates {
                    npc_id: i,
                    last_verb_id: live[i as usize].action_id,
                    mode_id: modes[i as usize].mode_id,
                    mode_age_pulses: modes[i as usize].mode_age_pulses,
                    target_mask: 1,
                    legal_count: brain.action_count(),
                    ..NpcCandidates::default()
                };
                c.target_ids[0] = 7;
                for v in 0..c.legal_count {
                    c.legal_verbs[v as usize] = v;
                }
                c
            })
            .collect();
        m.write_target_features(&b, &rows, &mut cands).unwrap();
        let mut fresh = live.clone();
        let rep = th
            .think_batch(
                &brain,
                p as u64,
                Some(&ad),
                &raw,
                stride,
                &cands,
                &mut fresh,
                3,
            )
            .unwrap();
        log.record_modes(
            p as u64,
            &raw,
            stride,
            &cands,
            &live,
            &fresh,
            &rep,
            th.row_modes(),
        )
        .unwrap();
        modes.copy_from_slice(th.row_modes());
        live = fresh;
    }
    // The log writes format 13; expanded, it is format 7.
    let bytes = ekit_core::expand_replay(&log.to_bytes()).unwrap();
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 7);
    let file = ReplayFile::from_bytes(&bytes).unwrap();
    assert_eq!(file.records.len(), 30);
    assert!(file.records.iter().all(|r| r.perception.len() == 1));
    assert_eq!(file.replay().unwrap().mismatched_records, 0);
    // Re-running the last record's perception gives the live memory.
    let last = &file.records[29].perception[0];
    let again = last.rerun().unwrap();
    for r in 0..3 {
        assert_eq!(again.outputs(r).unwrap(), m.outputs(r).unwrap());
    }
    // A changed input shows up as a mismatch at its row.
    let mut tampered = file.clone();
    tampered.records[12].perception[0].inputs[1].targets[0].pos[0] += 0.25;
    let rep = tampered.replay().unwrap();
    assert!(rep.mismatched_records >= 1);
    assert_eq!((rep.first_mismatch_record, rep.first_mismatch_row), (12, 1));
    // A small ring drops whole records, perception first, and still replays.
    let mut small = ReplayLog::new(&brain, &ad, 64 << 10, 3).unwrap();
    let mut m2 = MemoryTable::new(&MemoryConfig::default(), 3).unwrap();
    for p in 0..30 {
        guard_pulse(&mut m2, &mut small, &b, p);
        let raw = vec![0.0f32; 3 * stride];
        let cands = vec![NpcCandidates::default(); 3];
        let d = vec![Decision::default(); 3];
        let rep = ekit_core::ThinkReport::default();
        small
            .record(p as u64, &raw, stride, &cands, &d, &d, &rep)
            .unwrap();
    }
    assert!(small.dropped() > 0);
    let f = ReplayFile::from_bytes(&small.to_bytes()).unwrap();
    assert_eq!(f.records.len() as u64, small.records());
    // A log without perception expands to format 6; an empty one is
    // written as format 6 (the live-attach hello).
    let plain = ReplayLog::new(&brain, &ad, 1 << 20, 3).unwrap();
    assert_eq!(
        u32::from_le_bytes(plain.to_bytes()[8..12].try_into().unwrap()),
        6
    );
}

/// A real three-pulse stealth replay (perception records, format 7).
fn recorded_stealth_file() -> Vec<u8> {
    let brain = Brain::from_text(GUARD).unwrap();
    let ad = ObservationAdapter::from_text(GUARD_ADAPTER, &brain).unwrap();
    let b = PerceptionBinding::from_adapter(&brain, &ad);
    let stride = ad.num_fields() as usize;
    let mut m = MemoryTable::new(&MemoryConfig::default(), 3).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 20, 3).unwrap();
    for p in 0..3 {
        guard_pulse(&mut m, &mut log, &b, p);
        let raw = vec![0.0f32; 3 * stride];
        let cands = vec![NpcCandidates::default(); 3];
        let d = vec![Decision::default(); 3];
        let rep = ekit_core::ThinkReport::default();
        log.record(p as u64, &raw, stride, &cands, &d, &d, &rep)
            .unwrap();
    }
    // Format 7 words: the tests below edit the stored rows in place.
    ekit_core::expand_replay(&log.to_bytes()).unwrap()
}

/// Byte offsets in `bytes` of the last perception record's input 0: its
/// stored memory row and its `PerceiveInput`.
fn last_perception_input(bytes: &[u8]) -> (usize, usize) {
    let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    // Header: magic (8), format, math version, brain_len, adapter_len,
    // records, dropped, words; then the brain, the adapter and the words.
    let body = 36 + u32_at(16) as usize + u32_at(20) as usize;
    let words: Vec<u32> = (body..bytes.len()).step_by(4).map(u32_at).collect();
    let recp = words.iter().rposition(|&w| w == 0x5245_4350).unwrap();
    let recd = recp
        + words[recp..]
            .iter()
            .position(|&w| w == 0x5245_4344)
            .unwrap();
    let (inputs, noises) = (words[recp + 1] as usize, words[recp + 2] as usize);
    // marker, inputs, noises, first_row (4) + config (32) + binding (16),
    // then per input its memory row and its input (56 words), then noises
    // (8 words each).
    let row_words = (recd - recp - 52 - noises * 8) / inputs - 56;
    let row = body + (recp + 52) * 4;
    (row, row + row_words * 4)
}

#[test]
fn a_replay_with_a_crafted_memory_row_is_refused_not_a_panic() {
    let bytes = recorded_stealth_file();
    ReplayFile::from_bytes(&bytes).unwrap().replay().unwrap();
    let (row, _) = last_perception_input(&bytes);
    // Word 22 of a memory row is the stimulus ring's length (8 slots): a
    // stored 1000 used to be accepted and then panic the re-run.
    let stim_len = row + 22 * 4;
    assert!(u32::from_le_bytes(bytes[stim_len..stim_len + 4].try_into().unwrap()) <= 8);
    for bad in [9u32, 1000, u32::MAX] {
        let mut crafted = bytes.clone();
        crafted[stim_len..stim_len + 4].copy_from_slice(&bad.to_le_bytes());
        let err = ReplayFile::from_bytes(&crafted).unwrap_err();
        assert!(err.to_string().contains("memory row"), "{err}");
    }
}

#[test]
fn a_replay_naming_a_huge_memory_row_re_runs_in_a_table_its_own_size() {
    let bytes = recorded_stealth_file();
    let base = ReplayFile::from_bytes(&bytes).unwrap().replay().unwrap();
    let (_, input) = last_perception_input(&bytes);
    // `PerceiveInput::row` is its first word. The re-run used to allocate
    // `row + 1` memory rows (and overflow at u32::MAX).
    let mut crafted = bytes.clone();
    crafted[input..input + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    let file = ReplayFile::from_bytes(&crafted).unwrap();
    let rec = file.records.last().unwrap().perception.last().unwrap();
    assert_eq!(rec.inputs[0].row, u32::MAX);
    assert_eq!(rec.rerun().unwrap().rows(), 3);
    // The row id does not change what the inputs perceive.
    let rep = file.replay().unwrap();
    assert_eq!(
        (
            rep.mismatched_records,
            rep.first_mismatch_record,
            rep.first_mismatch_row
        ),
        (
            base.mismatched_records,
            base.first_mismatch_record,
            base.first_mismatch_row
        )
    );
}
