//! Squad coordination (brain format 16): tokens, roles and target
//! hysteresis through `CpuThinker::think_squad`.

use ekit_core::{
    Brain, CpuThinker, Decision, NpcCandidates, ObservationAdapter, ReplayFile, ReplayLog,
    SquadRow, NO_ID,
};

const BRAIN: &str = include_str!("../../../examples/squad_tokens.brain");
const ADAPTER: &str = include_str!("../../../examples/squad_tokens.adapter");
const FIELDS: usize = 5;

fn brain() -> Brain {
    Brain::from_text(BRAIN).unwrap()
}

fn no_decision() -> Decision {
    Decision {
        verb_id: NO_ID,
        action_id: NO_ID,
        target_id: NO_ID,
        waypoint_id: NO_ID,
        score: 0.0,
    }
}

/// Integer LCG -> `[0, 1)` with exact f32 operations: the same on every machine.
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
        (self.next() * n as f32) as u32 % n
    }
}

/// One NPC's game state between pulses.
#[derive(Clone)]
struct Npc {
    id: u32,
    squad: u32,
    decision: Decision,
    row: SquadRow,
    age: u32,
    prev: u32,
}

/// A battle of `squads` squads of six over `pulses` pulses: two targets
/// (an enemy pair) whose scores swap leads every pulse. `shuffle` sends the
/// rows in a different order each pulse.
struct Battle {
    npcs: Vec<Npc>,
    rng: Rng,
    shuffle: Option<Rng>,
}

struct Pulse {
    raw: Vec<f32>,
    cands: Vec<NpcCandidates>,
    before: Vec<Decision>,
    after: Vec<Decision>,
    sq_before: Vec<SquadRow>,
    sq_after: Vec<SquadRow>,
    order: Vec<usize>,
    report: ekit_core::ThinkReport,
}

impl Battle {
    fn new(squads: u32, seed: u64, shuffle: Option<u64>) -> Self {
        let npcs = (0..squads * 6)
            .map(|i| Npc {
                id: 900 + i * 7 % (squads * 6),
                squad: 40 + i / 6,
                decision: no_decision(),
                row: SquadRow {
                    squad_id: 40 + i / 6,
                    ..SquadRow::default()
                },
                age: 0,
                prev: NO_ID,
            })
            .collect();
        Self {
            npcs,
            rng: Rng(seed),
            shuffle: shuffle.map(Rng),
        }
    }

    fn pulse(
        &mut self,
        brain: &Brain,
        th: &mut CpuThinker,
        ad: &ObservationAdapter,
        p: u32,
    ) -> Pulse {
        let n = self.npcs.len();
        let mut order: Vec<usize> = (0..n).collect();
        if let Some(r) = self.shuffle.as_mut() {
            for i in (1..n).rev() {
                let j = r.below(i as u32 + 1) as usize;
                order.swap(i, j);
            }
        }
        // Per-NPC values are drawn in NPC order, so the shuffle changes rows only.
        let mut per = Vec::with_capacity(n);
        for (i, npc) in self.npcs.iter().enumerate() {
            let rng = &mut self.rng;
            let raw = [
                100.0 - rng.next() * 40.0,
                rng.next(),
                if i % 6 == 2 { 0.9 } else { rng.next() * 0.5 },
                // Agility is mostly the NPC's own, with a little noise.
                (i * 37 % 10) as f32 / 10.0 + rng.next() * 0.4,
                rng.next() * 0.8,
            ];
            let mut c = NpcCandidates {
                npc_id: npc.id,
                interrupt: u32::from(rng.next() < 0.03),
                last_verb_id: npc.decision.action_id,
                verb_age_pulses: npc.age,
                prev_verb_id: npc.prev,
                target_mask: 0b11,
                waypoint_mask: 0,
                ..NpcCandidates::default()
            };
            c.target_ids[..2].copy_from_slice(&[7000 + npc.squad, 7100 + npc.squad]);
            // Two near-equal enemies whose lead flips every pulse.
            let lead = if p.is_multiple_of(2) { 0.05 } else { -0.05 };
            c.target_scores[0] = 0.5 + lead;
            c.target_scores[1] = 0.5 - lead;
            for t in 0..2 {
                c.target_features[t * 4] = 1.0 + rng.next();
                c.target_features[t * 4 + 1] = 0.5;
            }
            let legal: &[u32] = if i % 11 == 5 && p % 5 == 3 {
                &[]
            } else {
                &[0, 1, 2, 3, 4]
            };
            c.legal_count = legal.len() as u32;
            c.legal_verbs[..legal.len()].copy_from_slice(legal);
            per.push((raw, c));
        }
        let mut raw = Vec::with_capacity(n * FIELDS);
        let mut cands = Vec::with_capacity(n);
        let mut before = Vec::with_capacity(n);
        let mut sq = Vec::with_capacity(n);
        for &i in &order {
            raw.extend_from_slice(&per[i].0);
            cands.push(per[i].1);
            before.push(self.npcs[i].decision);
            sq.push(self.npcs[i].row);
        }
        let sq_before = sq.clone();
        let mut after = before.clone();
        let report = th
            .think_squad(
                brain,
                u64::from(p),
                Some(ad),
                &raw,
                FIELDS,
                &cands,
                &mut sq,
                &mut after,
                n as u32,
            )
            .unwrap();
        for (k, &i) in order.iter().enumerate() {
            let npc = &mut self.npcs[i];
            if after[k].action_id != npc.decision.action_id {
                npc.prev = npc.decision.action_id;
                npc.age = 0;
            } else {
                npc.age += 1;
            }
            npc.decision = after[k];
            npc.row = sq[k];
        }
        Pulse {
            raw,
            cands,
            before,
            after,
            sq_before,
            sq_after: sq,
            order,
            report,
        }
    }
}

#[test]
fn the_example_round_trips_through_text_and_binary() {
    let b = brain();
    let c = b.coordination();
    assert_eq!(c.tokens.len(), 1);
    assert_eq!(b.token_id("attack_player"), Some(0));
    assert_eq!(b.role_id("flanker"), Some(1));
    assert_eq!(c.roles[2].max, NO_ID);
    assert!(c.has_target_hysteresis());
    let again = Brain::from_text(&b.to_text().unwrap()).unwrap();
    assert_eq!(again, b);
    assert_eq!(Brain::from_bytes(&b.to_bytes()).unwrap(), b);
}

#[test]
fn never_more_than_max_attackers_and_every_attacker_holds_a_token() {
    let b = brain();
    let ad = ObservationAdapter::from_text(ADAPTER, &b).unwrap();
    let attack = b.verb_id("attack").unwrap();
    let mut th = CpuThinker::new(&b, 64, 0).unwrap();
    let mut battle = Battle::new(3, 11, None);
    let mut attacks = 0;
    let mut wanted_more = false;
    for p in 0..40 {
        let pulse = battle.pulse(&b, &mut th, &ad, p);
        let holders = pulse.sq_after.iter().filter(|s| s.token_id == 0).count();
        assert!(holders <= 2, "pulse {p}: {holders} token holders");
        for (k, d) in pulse.after.iter().enumerate() {
            let fresh = pulse.cands[k].legal_count > 0;
            if fresh && d.action_id == attack {
                assert_eq!(
                    pulse.sq_after[k].token_id, 0,
                    "pulse {p}: attacker without a token"
                );
                attacks += 1;
            }
        }
        // Without the pool more NPCs would attack: the tokens did something.
        let mut plain = pulse.before.clone();
        let mut th2 = CpuThinker::new(&b, 64, 0).unwrap();
        th2.think_batch(
            &b,
            0,
            Some(&ad),
            &pulse.raw,
            FIELDS,
            &pulse.cands,
            &mut plain,
            pulse.cands.len() as u32,
        )
        .unwrap();
        if plain.iter().filter(|d| d.action_id == attack).count() > 2 {
            wanted_more = true;
        }
    }
    assert!(attacks > 0);
    assert!(
        wanted_more,
        "the battle never asks for more than two attackers"
    );
}

#[test]
fn token_holders_are_stable_while_they_keep_attacking() {
    let b = brain();
    let ad = ObservationAdapter::from_text(ADAPTER, &b).unwrap();
    let attack = b.verb_id("attack").unwrap();
    let mut th = CpuThinker::new(&b, 64, 0).unwrap();
    let mut battle = Battle::new(1, 5, None);
    let mut prev: Vec<SquadRow> = Vec::new();
    let mut kept = 0;
    for p in 0..40 {
        let pulse = battle.pulse(&b, &mut th, &ad, p);
        if p > 0 {
            for (k, s) in pulse.sq_after.iter().enumerate() {
                // A holder that still picks attack is never displaced.
                if prev[k].token_id == 0 && pulse.after[k].action_id == attack {
                    assert_eq!(s.token_id, 0);
                    kept += 1;
                }
            }
            // Nobody new takes a token while two holders still attack.
            let still = (0..6)
                .filter(|&k| prev[k].token_id == 0 && pulse.sq_after[k].token_id == 0)
                .count();
            if still == 2 {
                for (pr, now) in prev.iter().zip(&pulse.sq_after) {
                    if pr.token_id != 0 {
                        assert_ne!(now.token_id, 0, "pulse {p}: a holder was displaced");
                    }
                }
            }
        }
        prev = pulse.sq_after.clone();
    }
    assert!(kept > 10, "holders kept their token only {kept} times");
}

#[test]
fn a_batch_decides_the_same_bits_in_any_row_order() {
    let b = brain();
    let ad = ObservationAdapter::from_text(ADAPTER, &b).unwrap();
    let mut th1 = CpuThinker::new(&b, 64, 0).unwrap();
    let mut th2 = CpuThinker::new(&b, 64, 0).unwrap();
    let mut a = Battle::new(3, 77, None);
    let mut s = Battle::new(3, 77, Some(1234));
    for p in 0..30 {
        let pa = a.pulse(&b, &mut th1, &ad, p);
        let ps = s.pulse(&b, &mut th2, &ad, p);
        assert_ne!(ps.order, pa.order);
        for (x, y) in a.npcs.iter().zip(&s.npcs) {
            let (dx, dy) = (x.decision, y.decision);
            assert_eq!(
                (dx.action_id, dx.target_id, dx.score.to_bits()),
                (dy.action_id, dy.target_id, dy.score.to_bits()),
                "pulse {p}: NPC {} decided differently when its row moved",
                x.id
            );
            assert_eq!(x.row, y.row, "pulse {p}: NPC {} squad state differs", x.id);
        }
        assert_eq!(pa.report.rows_processed, ps.report.rows_processed);
    }
}

#[test]
fn roles_fill_leader_flankers_and_support_and_limit_verbs() {
    let b = brain();
    let ad = ObservationAdapter::from_text(ADAPTER, &b).unwrap();
    let command = b.verb_id("command").unwrap();
    let flank = b.verb_id("flank").unwrap();
    let mut th = CpuThinker::new(&b, 64, 0).unwrap();
    let mut battle = Battle::new(2, 3, None);
    let mut changes = 0;
    let mut prev: Vec<u32> = vec![NO_ID; 12];
    for p in 0..30 {
        let pulse = battle.pulse(&b, &mut th, &ad, p);
        for squad in [40, 41] {
            let members: Vec<usize> = (0..12)
                .filter(|&k| pulse.sq_after[k].squad_id == squad)
                .collect();
            let count = |r: u32| {
                members
                    .iter()
                    .filter(|&&k| pulse.sq_after[k].role_id == r)
                    .count()
            };
            assert_eq!(
                (count(0), count(1), count(2)),
                (1, 2, 3),
                "pulse {p} squad {squad}"
            );
        }
        for (k, d) in pulse.after.iter().enumerate() {
            if pulse.cands[k].legal_count == 0 {
                continue;
            }
            let role = pulse.sq_after[k].role_id;
            if d.action_id == command {
                assert_eq!(role, 0, "only the leader commands");
            }
            if d.action_id == flank {
                assert!(role == 0 || role == 1, "only leaders and flankers flank");
            }
        }
        // The member with 0.9 leadership leads its squad every pulse.
        for (k, &i) in pulse.order.iter().enumerate() {
            if i % 6 == 2 {
                assert_eq!(pulse.sq_after[k].role_id, 0);
            }
            if p > 0 && prev[i] != pulse.sq_after[k].role_id {
                changes += 1;
            }
            prev[i] = pulse.sq_after[k].role_id;
        }
    }
    // role_switch_cost keeps the flanker seats from churning every pulse.
    eprintln!("role changes: {changes}");
    assert!(changes <= 8, "{changes} role changes in 30 pulses");
}

#[test]
fn target_hysteresis_stops_the_ping_pong_between_two_near_equal_targets() {
    let with = brain();
    let without = Brain::from_text(
        &BRAIN
            .replace("target_switch_cost = 0.2\n", "")
            .replace("target_keep_bonus = 0.3\n", "")
            .replace("target_min_commit = 2\n", ""),
    )
    .unwrap();
    assert!(!without.coordination().has_target_hysteresis());
    let flips = |b: &Brain| {
        let ad = ObservationAdapter::from_text(ADAPTER, b).unwrap();
        let mut th = CpuThinker::new(b, 64, 0).unwrap();
        let mut battle = Battle::new(1, 9, None);
        let mut last = [NO_ID; 6];
        let mut flips = 0;
        for p in 0..20 {
            battle.pulse(b, &mut th, &ad, p);
            for (i, npc) in battle.npcs.iter().enumerate() {
                if last[i] != NO_ID
                    && npc.decision.target_id != NO_ID
                    && npc.decision.target_id != last[i]
                {
                    flips += 1;
                }
                if npc.decision.target_id != NO_ID {
                    last[i] = npc.decision.target_id;
                }
            }
        }
        flips
    };
    let (w, wo) = (flips(&with), flips(&without));
    assert!(
        wo > 40,
        "without hysteresis the targets should ping-pong ({wo})"
    );
    assert!(w * 4 < wo, "with hysteresis {w} flips, without {wo}");
}

#[test]
fn per_target_pools_count_per_enemy() {
    let b = Brain::from_text(&BRAIN.replace(
        "token attack_player max 2\n",
        "token attack_player max 1 per_target\n",
    ))
    .unwrap();
    assert!(b.coordination().tokens[0].per_target);
    let ad = ObservationAdapter::from_text(ADAPTER, &b).unwrap();
    let mut th = CpuThinker::new(&b, 64, 0).unwrap();
    let mut battle = Battle::new(1, 21, None);
    for p in 0..30 {
        let pulse = battle.pulse(&b, &mut th, &ad, p);
        for t in [7040, 7140] {
            let n = pulse
                .sq_after
                .iter()
                .zip(&pulse.after)
                .filter(|(s, d)| s.token_id == 0 && d.target_id == t)
                .count();
            assert!(n <= 1, "pulse {p}: {n} attackers on {t}");
        }
    }
}

/// Four eager attackers, two enemies, one attack token per enemy: exactly one attacker
/// lands on each enemy and the other two take cover, on every pulse. An attacker turned away
/// from a full enemy may only switch to an enemy that still has room (the per-target holder
/// count); a wrong count sends rows back and forth (the resolver's pass cap stops that).
#[test]
fn per_target_overflow_moves_rows_only_to_an_enemy_with_room() {
    let b = Brain::from_text(&BRAIN.replace(
        "token attack_player max 2
",
        "token attack_player max 1 per_target
",
    ))
    .unwrap();
    let ad = ObservationAdapter::from_text(ADAPTER, &b).unwrap();
    let mut th = CpuThinker::new(&b, 8, 0).unwrap();
    let mut sq = vec![
        SquadRow {
            squad_id: 40,
            ..SquadRow::default()
        };
        4
    ];
    let mut d = vec![no_decision(); 4];
    for p in 0..6u32 {
        let mut raw = Vec::new();
        let mut cands = Vec::new();
        for i in 0..4u32 {
            raw.extend_from_slice(&[100.0, 1.0, 0.1, 0.5, 0.0]);
            let mut c = NpcCandidates {
                npc_id: 900 + i,
                target_mask: 0b11,
                ..NpcCandidates::default()
            };
            c.target_ids[..2].copy_from_slice(&[7040, 7140]);
            // Everyone prefers 7040 a little; the second choice is 7140.
            c.target_scores[0] = 0.6 + 0.01 * i as f32;
            c.target_scores[1] = 0.5;
            for t in 0..2 {
                c.target_features[t * 4] = 1.0;
                c.target_features[t * 4 + 1] = 0.5;
            }
            c.legal_count = 2;
            c.legal_verbs[..2].copy_from_slice(&[0, 1]);
            cands.push(c);
        }
        th.think_squad(
            &b,
            u64::from(p),
            Some(&ad),
            &raw,
            FIELDS,
            &cands,
            &mut sq,
            &mut d,
            4,
        )
        .unwrap();
        for t in [7040, 7140] {
            let n = sq
                .iter()
                .zip(&d)
                .filter(|(s, x)| s.token_id == 0 && x.target_id == t)
                .count();
            assert_eq!(n, 1, "pulse {p}: {n} attackers on {t}: {d:?}");
        }
        let cover = d.iter().filter(|x| x.action_id == 0).count();
        assert_eq!(cover, 2, "pulse {p}: the two left over take cover: {d:?}");
    }
}

#[test]
fn a_brain_without_squad_lines_decides_as_think_batch() {
    let b = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
    assert!(!b.coordination().is_active());
    let ad =
        ObservationAdapter::from_text(include_str!("../../../examples/sample_role.adapter"), &b)
            .unwrap();
    let mut th = CpuThinker::new(&b, 8, 0).unwrap();
    let mut rng = Rng(4);
    let mut cands = Vec::new();
    let mut raw = Vec::new();
    for i in 0..8u32 {
        raw.extend((0..5).map(|_| rng.next() * 3.0));
        let mut c = NpcCandidates {
            npc_id: i,
            target_mask: 0b111,
            legal_count: 4,
            ..NpcCandidates::default()
        };
        c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
        for t in 0..3 {
            c.target_ids[t] = 10 + t as u32;
            c.target_scores[t] = rng.next();
        }
        cands.push(c);
    }
    let mut d1 = vec![no_decision(); 8];
    let mut d2 = d1.clone();
    let mut sq = vec![
        SquadRow {
            squad_id: 1,
            ..SquadRow::default()
        };
        8
    ];
    th.think_batch(&b, 1, Some(&ad), &raw, 5, &cands, &mut d1, 8)
        .unwrap();
    th.think_squad(&b, 1, Some(&ad), &raw, 5, &cands, &mut sq, &mut d2, 8)
        .unwrap();
    assert_eq!(format!("{d1:?}"), format!("{d2:?}"));
    assert!(sq.iter().all(|s| s.role_id == NO_ID && s.token_id == NO_ID));
}

#[test]
fn a_squad_replay_re_decides_bit_for_bit_and_a_changed_record_is_caught() {
    let b = brain();
    let ad = ObservationAdapter::from_text(ADAPTER, &b).unwrap();
    let mut th = CpuThinker::new(&b, 64, 0).unwrap();
    let mut log = ReplayLog::new(&b, &ad, 1 << 20, 64).unwrap();
    let mut battle = Battle::new(2, 8, Some(5));
    for p in 0..10 {
        let x = battle.pulse(&b, &mut th, &ad, p);
        log.record_squad(
            u64::from(p),
            &x.raw,
            FIELDS,
            &x.cands,
            &x.before,
            &x.after,
            &x.sq_before,
            &x.sq_after,
            &x.report,
        )
        .unwrap();
    }
    let file = ReplayFile::from_bytes(&log.to_bytes()).unwrap();
    assert!(file.records.iter().all(|r| r.squad.is_some()));
    assert_eq!(file.replay().unwrap().mismatched_records, 0);
    // A record whose squad state was different re-decides differently.
    let mut bad = file.clone();
    for s in &mut bad.records[3].squad.as_mut().unwrap().0 {
        s.token_id = NO_ID;
        s.role_id = NO_ID;
        s.target_id = NO_ID;
    }
    let rep = bad.replay().unwrap();
    assert!(rep.mismatched_records >= 1);
    assert_eq!(rep.first_mismatch_record, 3);
}

#[test]
fn squad_line_mistakes_name_their_line() {
    let err = |text: String| match Brain::from_text(&text) {
        Err(ekit_core::CoreError::FileSyntax { line, msg, .. }) => (line, msg),
        other => panic!("expected a syntax error, got {other:?}"),
    };
    let (_, m) = err(BRAIN.replace("needs_token attack_player", "needs_token grenade"));
    assert!(m.contains("unknown token pool 'grenade'"), "{m}");
    let (_, m) = err(BRAIN.replace("only_role leader\n", "only_role sniper\n"));
    assert!(m.contains("unknown role 'sniper'"), "{m}");
    let (_, m) = err(BRAIN.replace("prefer agility", "prefer speed"));
    assert!(m.contains("unknown feature 'speed'"), "{m}");
    let (_, m) = err(BRAIN.replace("token attack_player max 2", "token attack_player max 0"));
    assert!(m.contains("1 to 1000000"), "{m}");
    let (_, m) = err(format!("{BRAIN}\ntoken late max 1\n"));
    assert!(m.contains("before the first 'action'"), "{m}");
    let (_, m) = err(BRAIN
        .replace("  token_priority aggression\n", "")
        .replace("  role_bias leader 0.5\n", "  token_priority aggression\n"));
    assert!(m.contains("no needs_token"), "{m}");
}

#[test]
fn role_switch_cost_is_what_keeps_the_seats_stable() {
    let changes = |b: &Brain| {
        let ad = ObservationAdapter::from_text(ADAPTER, b).unwrap();
        let mut th = CpuThinker::new(b, 64, 0).unwrap();
        let mut battle = Battle::new(2, 3, None);
        let mut prev = [NO_ID; 12];
        let mut n = 0;
        for p in 0..30 {
            battle.pulse(b, &mut th, &ad, p);
            for (i, npc) in battle.npcs.iter().enumerate() {
                if p > 0 && prev[i] != npc.row.role_id {
                    n += 1;
                }
                prev[i] = npc.row.role_id;
            }
        }
        n
    };
    let with = changes(&brain());
    let without =
        changes(&Brain::from_text(&BRAIN.replace("role_switch_cost = 0.3\n", "")).unwrap());
    eprintln!("role changes: with {with}, without {without}");
    assert!(
        without > 3 * with.max(1),
        "with {with} role changes, without {without}"
    );
}

fn golden_path() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/battle-squad.ekreplay")
}

fn golden_digest() -> u64 {
    include_str!("golden/digests.txt")
        .lines()
        .find_map(|l| l.strip_prefix("battle-squad.ekreplay"))
        .map(|h| u64::from_str_radix(h.trim().trim_start_matches("0x"), 16).unwrap())
        .expect("tests/golden/digests.txt has no line for battle-squad.ekreplay")
}

/// The squad battle: three squads of six, rows shuffled every pulse, two
/// near-equal targets, interrupts and rows with nothing legal. Recorded
/// once on Linux x86_64; every CI platform must re-decide it to the same
/// bits (also through `golden.rs`, which checks every committed replay).
fn record_squad_battle() -> (Vec<u8>, Vec<Decision>) {
    let b = brain();
    let ad = ObservationAdapter::from_text(ADAPTER, &b).unwrap();
    let mut th = CpuThinker::new(&b, 64, 0).unwrap();
    let mut log = ReplayLog::new(&b, &ad, 4 << 20, 64).unwrap();
    let mut battle = Battle::new(3, 0x5eed, Some(0xabc));
    let mut all = Vec::new();
    for p in 0..16 {
        let x = battle.pulse(&b, &mut th, &ad, p);
        log.record_squad(
            u64::from(p),
            &x.raw,
            FIELDS,
            &x.cands,
            &x.before,
            &x.after,
            &x.sq_before,
            &x.sq_after,
            &x.report,
        )
        .unwrap();
        all.extend_from_slice(&x.after);
    }
    (log.to_bytes(), all)
}

#[test]
fn the_squad_battle_decides_the_same_bits_on_every_platform() {
    let (bytes, decisions) = record_squad_battle();
    let got = ekit_core::decisions_digest(&decisions);
    if std::env::var_os("EKT_WRITE_GOLDEN").is_some() {
        std::fs::write(golden_path(), &bytes).unwrap();
        println!(
            "wrote {}; set its line in tests/golden/digests.txt to {got:#018x}",
            golden_path().display()
        );
        return;
    }
    assert_eq!(
        got,
        golden_digest(),
        "this machine decides the squad battle differently ({got:#018x})"
    );
    let file = ReplayFile::from_bytes(&std::fs::read(golden_path()).unwrap()).unwrap();
    assert!(file.records.iter().all(|r| r.squad.is_some()));
    let rep = file.replay().unwrap();
    assert_eq!(
        rep.mismatched_records, 0,
        "record {} row {}",
        rep.first_mismatch_record, rep.first_mismatch_row
    );
    assert_eq!(
        ekit_core::decisions_digest(file.records.iter().flat_map(|r| &r.after)),
        golden_digest()
    );
}
