//! The personalities showcase (`gallery/personalities/`): one soldier brain,
//! six characters made only of per-NPC parameters (`times <param>`) and
//! styles. Each personality fights the same scripted battle (same seed,
//! same enemy waves, same squad size); the test measures what they do,
//! asserts the documented differences, checks every personality decides
//! bit for bit the same on a second run and on four threads, and keeps the
//! table in `gallery/personalities/README.md` equal to what it measured.
//!
//! After a deliberate change to the brain or the battle, rewrite the table:
//!
//! ```text
//! EKT_WRITE_README=1 cargo test -p ekit-core --test personalities
//! ```

use std::path::PathBuf;

use ekit_core::{decisions_digest, Brain, CpuThinker, Decision, NpcCandidates, NO_ID};

const BRAIN: &str = include_str!("../../../gallery/personalities/personalities.brain");
const ADAPTER: &str = include_str!("../../../gallery/personalities/personalities.adapter");

/// The seed of the one battle every personality fights.
const BATTLE_SEED: u64 = 0x5eed_ba77_1e00_0001;
/// Soldiers in the squad (all of one personality).
const SQUAD: usize = 6;
/// Pulses in the battle (2 pulses a second: two minutes).
const PULSES: u32 = 240;
/// Enemies per wave, and the pulses the waves come in.
const WAVE: usize = 4;
const WAVES: [u32; 3] = [0, 70, 140];
/// Hit points of one enemy (a soldier's shot does about 0.1).
const ENEMY_HP: f32 = 3.0;
/// Incoming fire per pulse at full threat and exposure 1.
const FIRE: f32 = 0.03;
/// The pulses the squad leader is pinned down (leader_threat high).
const LEADER_PINNED: [(u32, u32); 2] = [(40, 80), (150, 190)];

/// A personality: a name, a style and the character sheet
/// `[bravery, caution, aggression, loyalty, compassion]`.
#[derive(Clone, Copy, Debug)]
struct Personality {
    name: &'static str,
    style: &'static str,
    params: [f32; 5],
}

const PERSONALITIES: [Personality; 6] = [
    Personality {
        name: "coward",
        style: "steady",
        params: [0.1, 1.0, 0.2, 0.2, 0.2],
    },
    Personality {
        name: "hothead",
        style: "reckless",
        params: [0.9, 0.1, 1.0, 0.3, 0.1],
    },
    Personality {
        name: "veteran",
        style: "disciplined",
        params: [0.7, 0.6, 0.5, 0.5, 0.3],
    },
    Personality {
        name: "loyal bodyguard",
        style: "disciplined",
        params: [0.8, 0.4, 0.3, 1.0, 0.3],
    },
    Personality {
        name: "glory hound",
        style: "glory",
        params: [1.0, 0.2, 0.9, 0.0, 0.0],
    },
    Personality {
        name: "cautious medic",
        style: "steady",
        params: [0.4, 0.9, 0.1, 0.5, 1.0],
    },
];

/// Integer LCG: the same numbers on every machine.
struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as u32) as f32 / (1u32 << 24) as f32
    }
}

#[derive(Clone, Copy)]
struct Soldier {
    hp: f32,
    ammo: f32,
    /// Metres advanced from the squad's line toward the enemy (negative:
    /// fell back).
    x: f32,
    in_cover: bool,
    dead: bool,
    fled: bool,
    verb: u32,
    age: u32,
    prev: u32,
}

impl Soldier {
    fn active(&self) -> bool {
        !self.dead && !self.fled
    }
}

#[derive(Clone, Copy)]
struct Enemy {
    /// Metres from the squad's line.
    dist: f32,
    hp: f32,
    arrived: bool,
}

/// What one personality did in the battle.
#[derive(Clone, Debug, Default)]
struct Outcome {
    /// Decisions of soldiers still in the fight, per verb.
    counts: Vec<u32>,
    decided: u32,
    /// Mean over the squad of the first pulse a soldier fired (attack,
    /// charge or flank); a soldier that never did counts as `PULSES`.
    first_attack: f32,
    /// Soldiers dead, and soldiers that ran off the field.
    dead: u32,
    fled: u32,
    enemies_killed: u32,
    /// Every decision of every soldier, pulse after pulse.
    decisions: Vec<Decision>,
}

impl Outcome {
    fn share(&self, brain: &Brain, verb: &str) -> f32 {
        let v = brain.verb_id(verb).unwrap() as usize;
        self.counts[v] as f32 / self.decided.max(1) as f32
    }
    fn digest(&self) -> u64 {
        decisions_digest(&self.decisions)
    }
}

/// The raw adapter row of soldier `i`.
fn raw_row(
    s: &[Soldier],
    i: usize,
    enemies: &[Enemy],
    pulse: u32,
    p: &Personality,
    out: &mut [f32],
) {
    let me = &s[i];
    let mut threat = 0.0f32;
    let mut nearest = f32::INFINITY;
    for e in enemies.iter().filter(|e| e.arrived && e.hp > 0.0) {
        let d = (e.dist - me.x).max(0.0);
        if d < 50.0 {
            threat += (1.0 - d / 50.0) / 3.0;
        }
        nearest = nearest.min(d);
    }
    let threat = threat.min(1.0);
    let enemy_near = if nearest.is_finite() {
        (1.0 - nearest / 50.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let others: Vec<&Soldier> = s
        .iter()
        .enumerate()
        .filter(|&(j, o)| j != i && o.active())
        .map(|(_, o)| o)
        .collect();
    let hurt = others.iter().filter(|o| o.hp < 0.7).count() as f32;
    let ally_hurt = if others.is_empty() {
        0.0
    } else {
        (hurt / others.len() as f32 * 2.0).min(1.0)
    };
    let pinned = LEADER_PINNED.iter().any(|&(a, b)| (a..b).contains(&pulse));
    let leader = if pinned { 0.9 } else { threat * 0.3 };
    out[0] = me.hp * 100.0;
    out[1] = me.ammo * 30.0;
    out[2] = threat;
    out[3] = enemy_near;
    out[4] = if me.in_cover { 1.0 } else { 0.0 };
    out[5] = ally_hurt;
    out[6] = leader;
    out[7..12].copy_from_slice(&p.params);
}

/// The battle: a squad of `SQUAD` soldiers of personality `p` against three
/// waves of `WAVE` enemies. Everything but the decisions is scripted from
/// `BATTLE_SEED`, so the personalities face the same battle; what differs
/// is only what they choose (and what that does to them).
fn battle(brain: &Brain, p: &Personality, threads: u32) -> Outcome {
    let ad = ekit_core::ObservationAdapter::from_text(ADAPTER, brain).unwrap();
    let stride = ad.num_fields() as usize;
    let style = brain.style_id(p.style).unwrap();
    let v = |n: &str| brain.verb_id(n).unwrap();
    let (hold, attack, charge, flank, take_cover, flee, guard, heal) = (
        v("hold"),
        v("attack"),
        v("charge"),
        v("flank"),
        v("take_cover"),
        v("flee"),
        v("guard_leader"),
        v("heal_ally"),
    );
    let mut th = if threads > 1 {
        CpuThinker::with_threads(brain, SQUAD as u32, 0, threads).unwrap()
    } else {
        CpuThinker::new(brain, SQUAD as u32, 0).unwrap()
    };
    let mut rng = Rng(BATTLE_SEED);
    let mut s = [Soldier {
        hp: 1.0,
        ammo: 1.0,
        x: 0.0,
        in_cover: false,
        dead: false,
        fled: false,
        verb: NO_ID,
        age: 0,
        prev: NO_ID,
    }; SQUAD];
    // Not six clones: the soldiers start a little apart, half in cover,
    // some already scratched.
    for (i, x) in s.iter_mut().enumerate() {
        x.hp = 1.0 - 0.06 * i as f32;
        x.x = i as f32 - 2.5;
        x.in_cover = i % 2 == 0;
    }
    let mut enemies: Vec<Enemy> = Vec::new();
    for (w, _) in WAVES.iter().enumerate() {
        for k in 0..WAVE {
            enemies.push(Enemy {
                dist: 70.0 + k as f32 * 3.0 + w as f32,
                hp: ENEMY_HP,
                arrived: false,
            });
        }
    }
    let mut out = Outcome {
        counts: vec![0; brain.action_count() as usize],
        ..Outcome::default()
    };
    let mut first = [PULSES; SQUAD];
    let mut live = vec![
        Decision {
            verb_id: NO_ID,
            action_id: NO_ID,
            target_id: NO_ID,
            waypoint_id: NO_ID,
            score: 0.0,
        };
        SQUAD
    ];
    let mut raw = vec![0.0f32; SQUAD * stride];
    for pulse in 0..PULSES {
        for (w, &at) in WAVES.iter().enumerate() {
            if pulse == at {
                for e in &mut enemies[w * WAVE..(w + 1) * WAVE] {
                    e.arrived = true;
                }
            }
        }
        // The enemy advances to its firing line, 15 m out.
        for e in enemies.iter_mut().filter(|e| e.arrived && e.hp > 0.0) {
            e.dist = (e.dist - 0.6).max(15.0);
        }
        let mut cands = vec![NpcCandidates::default(); SQUAD];
        for i in 0..SQUAD {
            raw_row(
                &s,
                i,
                &enemies,
                pulse,
                p,
                &mut raw[i * stride..(i + 1) * stride],
            );
            let c = &mut cands[i];
            c.npc_id = 100 + i as u32;
            c.style_id = style;
            c.last_verb_id = s[i].verb;
            c.verb_age_pulses = s[i].age;
            c.prev_verb_id = s[i].prev;
            // Targets: the living enemies, nearest first.
            let mut near: Vec<(f32, u32)> = enemies
                .iter()
                .enumerate()
                .filter(|(_, e)| e.arrived && e.hp > 0.0)
                .map(|(k, e)| ((e.dist - s[i].x).max(0.0), k as u32))
                .collect();
            near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for (t, &(d, k)) in near.iter().take(8).enumerate() {
                c.target_ids[t] = 500 + k;
                c.target_features[t * 4] = (d / 50.0).min(1.0);
            }
            let targets = near.len().min(8);
            c.target_mask = (1u32 << targets) - 1;
            // Legal: what the battlefield allows this pulse.
            let mut legal = vec![hold, take_cover, flee, guard];
            if targets > 0 && near[0].0 < 50.0 {
                legal.push(attack);
                legal.push(flank);
                if near[0].0 < 30.0 {
                    legal.push(charge);
                }
            }
            if s.iter()
                .enumerate()
                .any(|(j, o)| j != i && o.active() && o.hp < 0.7)
            {
                legal.push(heal);
            }
            legal.sort_unstable();
            c.legal_count = if s[i].active() { legal.len() as u32 } else { 0 };
            c.legal_verbs[..legal.len()].copy_from_slice(&legal);
        }
        let mut fresh = live.clone();
        let rep = th
            .think_batch(
                brain,
                u64::from(pulse),
                Some(&ad),
                &raw,
                stride,
                &cands,
                &mut fresh,
                SQUAD as u32,
            )
            .unwrap();
        assert_eq!(rep.rows_failed, 0);
        // Play the decisions.
        let mut heal_target: Vec<usize> = Vec::new();
        for i in 0..SQUAD {
            if !s[i].active() {
                continue;
            }
            let a = fresh[i].action_id;
            out.counts[a as usize] += 1;
            out.decided += 1;
            if a != s[i].verb {
                s[i].prev = s[i].verb;
                s[i].verb = a;
                s[i].age = 0;
            } else {
                s[i].age += 1;
            }
            if (a == attack || a == charge || a == flank) && first[i] == PULSES {
                first[i] = pulse;
            }
            let target = fresh[i]
                .target_id
                .checked_sub(500)
                .map(|k| k as usize)
                .filter(|&k| k < enemies.len());
            let mut exposure = 0.6;
            let mut damage = 0.0;
            if a == hold {
                exposure = if s[i].in_cover { 0.25 } else { 0.6 };
                s[i].ammo = (s[i].ammo + 0.05).min(1.0);
            } else if a == attack {
                s[i].ammo = (s[i].ammo - 0.06).max(0.0);
                damage = if s[i].in_cover { 0.09 } else { 0.12 };
                exposure = if s[i].in_cover { 0.35 } else { 0.7 };
            } else if a == charge {
                s[i].x += 1.5;
                s[i].in_cover = false;
                damage = 0.3;
                exposure = 1.4;
            } else if a == flank {
                s[i].x += 0.6;
                s[i].in_cover = false;
                damage = 0.15;
                exposure = 0.5;
            } else if a == take_cover {
                s[i].in_cover = true;
                s[i].ammo = (s[i].ammo + 0.2).min(1.0);
                exposure = 0.15;
            } else if a == flee {
                s[i].x -= 2.0;
                s[i].in_cover = false;
                exposure = 0.4;
                if s[i].x < -15.0 {
                    s[i].fled = true;
                }
            } else if a == guard {
                s[i].in_cover = false;
                exposure = 0.6;
            } else if a == heal {
                exposure = 0.8;
                heal_target.push(i);
            }
            if let Some(k) = target {
                let e = &mut enemies[k];
                let d = (e.dist - s[i].x).max(0.0);
                // Charging only hits up close.
                if damage > 0.0 && (a != charge || d < 12.0) && e.hp > 0.0 {
                    e.hp -= damage * (1.0 - d / 50.0).max(0.2) * (0.5 + rng.unit());
                    if e.hp <= 0.0 {
                        out.enemies_killed += 1;
                    }
                }
            }
            // Incoming fire, scaled by the threat it stands in.
            let mut row = [0.0f32; 12];
            raw_row(&s, i, &enemies, pulse, p, &mut row);
            let hit = row[2] * exposure * FIRE * (0.25 + rng.unit());
            s[i].hp -= hit;
            if s[i].hp <= 0.0 {
                s[i].hp = 0.0;
                s[i].dead = true;
            }
        }
        // Healers patch up the most wounded squadmate.
        for &h in &heal_target {
            if let Some(j) = (0..SQUAD)
                .filter(|&j| j != h && s[j].active())
                .min_by(|&a, &b| s[a].hp.total_cmp(&s[b].hp).then(a.cmp(&b)))
            {
                s[j].hp = (s[j].hp + 0.2).min(1.0);
            }
        }
        out.decisions.extend_from_slice(&fresh);
        live = fresh;
    }
    out.first_attack = first.iter().map(|&f| f as f32).sum::<f32>() / SQUAD as f32;
    out.dead = s.iter().filter(|x| x.dead).count() as u32;
    out.fled = s.iter().filter(|x| x.fled).count() as u32;
    out
}

fn brain() -> Brain {
    Brain::from_text(BRAIN).unwrap()
}

fn all(brain: &Brain) -> Vec<Outcome> {
    PERSONALITIES.iter().map(|p| battle(brain, p, 1)).collect()
}

fn pct(x: f32) -> String {
    format!("{:.1}%", x * 100.0)
}

/// The README table, from the measured outcomes.
fn table(brain: &Brain, out: &[Outcome]) -> String {
    let mut t = String::from(
        "| personality | style | flee | charge | flank | cover | guard | heal | first attack (pulse) | dead | fled | enemies killed | decisions digest |\n\
         |---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    for (p, o) in PERSONALITIES.iter().zip(out) {
        t.push_str(&format!(
            "| {} | `{}` | {} | {} | {} | {} | {} | {} | {:.1} | {} | {} | {} | `{:#018x}` |\n",
            p.name,
            p.style,
            pct(o.share(brain, "flee")),
            pct(o.share(brain, "charge")),
            pct(o.share(brain, "flank")),
            pct(o.share(brain, "take_cover")),
            pct(o.share(brain, "guard_leader")),
            pct(o.share(brain, "heal_ally")),
            o.first_attack,
            o.dead,
            o.fled,
            o.enemies_killed,
            o.digest(),
        ));
    }
    t
}

fn readme_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../gallery/personalities/README.md")
}

const START: &str =
    "<!-- measured: start (crates/ekit-core/tests/personalities.rs writes this table) -->\n";
const END: &str = "<!-- measured: end -->";

#[test]
fn six_personalities_measure_as_documented() {
    let b = brain();
    let out = all(&b);
    let t = table(&b, &out);
    println!("{t}");
    for (p, o) in PERSONALITIES.iter().zip(&out) {
        let names = b.action_names();
        let v: Vec<String> = names
            .iter()
            .map(|n| format!("{n}={}", pct(o.share(&b, n))))
            .collect();
        println!("{}: {}", p.name, v.join(" "));
    }
    let idx = |name: &str| PERSONALITIES.iter().position(|p| p.name == name).unwrap();
    let share = |name: &str, verb: &str| out[idx(name)].share(&b, verb);
    let best = |verb: &str| {
        PERSONALITIES
            .iter()
            .zip(&out)
            .max_by(|x, y| x.1.share(&b, verb).total_cmp(&y.1.share(&b, verb)))
            .unwrap()
            .0
            .name
    };
    // The coward flees most, and far more than the hothead.
    assert_eq!(best("flee"), "coward");
    assert!(share("coward", "flee") > 5.0 * share("hothead", "flee").max(0.01));
    // The hothead opens fire first.
    let first = |name: &str| out[idx(name)].first_attack;
    for p in PERSONALITIES.iter().filter(|p| p.name != "hothead") {
        assert!(
            first("hothead") < first(p.name),
            "{} fires as early",
            p.name
        );
    }
    // The glory hound charges most, the bodyguard guards most, the medic
    // heals most.
    assert_eq!(best("charge"), "glory hound");
    assert_eq!(best("guard_leader"), "loyal bodyguard");
    assert_eq!(best("heal_ally"), "cautious medic");
    // The veteran takes cover more than the hothead and the glory hound,
    // and loses no more soldiers than either.
    for other in ["hothead", "glory hound"] {
        assert!(share("veteran", "take_cover") > share(other, "take_cover"));
        assert!(out[idx("veteran")].dead <= out[idx(other)].dead);
    }
    // Same brain, same battle: the personalities really decide differently.
    let mut digests: Vec<u64> = out.iter().map(Outcome::digest).collect();
    digests.sort_unstable();
    digests.dedup();
    assert_eq!(digests.len(), PERSONALITIES.len());

    // A Windows checkout may hand the page back with CRLF line endings; the
    // table is compared (and rewritten) as LF text.
    let readme = std::fs::read_to_string(readme_path())
        .expect("gallery/personalities/README.md")
        .replace("\r\n", "\n");
    let (Some(a), Some(z)) = (readme.find(START), readme.find(END)) else {
        panic!("README.md has no measured-table markers");
    };
    // The character-sheet table on the page is the one the battle uses.
    for p in &PERSONALITIES {
        let [b0, c, ag, l, co] = p.params;
        let row = format!(
            "| {} | `{}` | {b0:.1} | {c:.1} | {ag:.1} | {l:.1} | {co:.1} |",
            p.name, p.style
        );
        assert!(readme.contains(&row), "README.md has no row {row}");
    }
    assert!(
        readme.contains(&format!("{BATTLE_SEED:#x}")),
        "README.md names the seed"
    );
    let current = &readme[a + START.len()..z];
    if std::env::var_os("EKT_WRITE_README").is_some() {
        let new = format!("{}{START}{t}{}", &readme[..a], &readme[z..]);
        std::fs::write(readme_path(), new).unwrap();
        return;
    }
    assert_eq!(
        current, t,
        "gallery/personalities/README.md's table is not what the battle measures; \
         rewrite it with EKT_WRITE_README=1"
    );
}

#[test]
fn every_personality_decides_bit_for_bit_the_same_on_every_run() {
    let b = brain();
    for p in &PERSONALITIES {
        let one = battle(&b, p, 1);
        let again = battle(&b, p, 1);
        let four = battle(&b, p, 4);
        let bits = |o: &Outcome| -> Vec<(u32, u32, u32, u32, u32)> {
            o.decisions
                .iter()
                .map(|d| {
                    (
                        d.verb_id,
                        d.action_id,
                        d.target_id,
                        d.waypoint_id,
                        d.score.to_bits(),
                    )
                })
                .collect()
        };
        assert_eq!(bits(&one), bits(&again), "{}: a second run differs", p.name);
        assert_eq!(bits(&one), bits(&four), "{}: four threads differ", p.name);
        assert_eq!(one.decisions.len(), SQUAD * PULSES as usize);
    }
}
