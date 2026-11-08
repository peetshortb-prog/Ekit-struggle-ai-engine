//! Census generator: golden digests (the same population, bit for bit, on
//! every platform), distributions, correlations and mixes against the spec,
//! line-numbered errors, and the check against a brain.

use ekit_core::census::{check, CensusSpec, SplitMix64};
use ekit_core::Brain;

const VILLAGERS: &str = include_str!("../../../examples/census/villagers.census");
const SOLDIERS: &str = include_str!("../../../examples/census/soldiers.census");
const VILLAGER_BRAIN: &str = include_str!("../../../examples/census/villager.brain");
const SOLDIER_BRAIN: &str = include_str!("../../../examples/census/soldier.brain");

/// Every distribution, `round`, `clamp`, correlations, archetypes, styles
/// and both name kinds' neighbours in one small spec.
const EVERYTHING: &str = "\
census everything
population 64 seed 123456789
ids from 10
names prefix guard
param a normal mean 0.5 sd 0.2 clamp 0 1
param b uniform -1 1
param c beta 0.5 3 scale 10 20
param d choice 1 2 3 weights 1 2 3
param e const 0.25
param f normal mean 30 sd 8 round 1 clamp 18 60
correlate a b 0.5
correlate a c -0.4
correlate b f 0.2
style brave 25% when a > 0.5
style odd 10% when archetype vet and d == 2
archetype vet 25%
  param a normal mean 0.8 sd 0.05
  param e const 1
";

/// Golden digests, recorded on Linux x86_64. The census uses only IEEE 754
/// operations with exactly specified results and the libm-free
/// `dmath::exp64` / `dmath::ln64`, so every platform must give these.
const GOLDEN: [(&str, &str, u64); 3] = [
    ("villagers", VILLAGERS, 0x268c_6031_3ca7_95d6),
    ("soldiers", SOLDIERS, 0x036d_ba7b_c30f_20d0),
    ("everything", EVERYTHING, 0x2a7f_f8e5_10a0_cf23),
];

#[test]
fn the_golden_censuses_generate_the_same_bits_on_every_platform() {
    let got: Vec<String> = GOLDEN
        .iter()
        .map(|(n, t, _)| {
            let d = CensusSpec::from_text(t).unwrap().generate().digest();
            format!("{n} {d:#018x}")
        })
        .collect();
    let want: Vec<String> = GOLDEN
        .iter()
        .map(|(n, _, d)| format!("{n} {d:#018x}"))
        .collect();
    assert_eq!(got, want);
}

#[test]
fn the_first_rows_are_pinned_bit_for_bit() {
    // A digest says "something changed"; these say where.
    let spec = CensusSpec::from_text(EVERYTHING).unwrap();
    let pop = spec.generate();
    let rows: Vec<String> = (0..3)
        .map(|i| {
            let bits: Vec<String> = pop
                .row(i)
                .iter()
                .map(|v| format!("{:08x}", v.to_bits()))
                .collect();
            format!(
                "{} {} a{} s{} {}",
                pop.ids()[i],
                pop.names()[i],
                pop.archetypes()[i],
                pop.styles()[i],
                bits.join(" ")
            )
        })
        .collect();
    assert_eq!(
        rows,
        [
            "10 guard_10 a1 s0 3f4d9302 beb81ea0 4122aeea 40400000 3f800000 41e80000",
            "11 guard_11 a1 s1 3f514057 3f13a85a 415a6700 40000000 3f800000 42200000",
            "12 guard_12 a1 s0 3f3e2984 3f0b0ba3 412262a8 3f800000 3f800000 42140000",
        ]
    );
}

#[test]
fn the_same_spec_and_seed_give_the_same_population_and_another_seed_does_not() {
    let spec = CensusSpec::from_text(SOLDIERS).unwrap();
    let a = spec.generate();
    let b = spec.generate();
    assert_eq!(a, b);
    let c = spec.generate_with_seed(8);
    assert_ne!(a.digest(), c.digest());
    assert_eq!(c.seed(), 8);
    // The seed in the file and an override with the same value agree.
    assert_eq!(spec.generate_with_seed(7), a);
}

#[test]
fn host_float_modes_do_not_change_the_population() {
    let spec = CensusSpec::from_text(EVERYTHING).unwrap();
    let want = spec.generate().digest();
    if let Some(saved) = ekit_core::fpenv::set_fast_modes_for_test() {
        let got = spec.generate().digest();
        ekit_core::fpenv::restore_modes(saved);
        assert_eq!(got, want, "flush-to-zero changed the census");
    }
}

#[test]
fn an_npcs_params_depend_only_on_seed_and_row_without_archetypes() {
    let small = CensusSpec::from_text(
        "population 100 seed 5\nparam x normal mean 0 sd 1\nparam y beta 2 2\ncorrelate x y 0.3\n",
    )
    .unwrap()
    .generate();
    let big = CensusSpec::from_text(
        "population 300 seed 5\nparam x normal mean 0 sd 1\nparam y beta 2 2\ncorrelate x y 0.3\n",
    )
    .unwrap()
    .generate();
    for i in 0..100 {
        assert_eq!(small.row(i), big.row(i), "row {i}");
    }
}

#[test]
fn the_streams_are_splitmix64_as_documented() {
    // state = mix64(seed + mix64((lane << 32) | row)); next = mix64(state += gamma).
    use ekit_core::census::mix64;
    let mut r = SplitMix64::for_npc(42, 1, 7);
    let mut state = mix64(42u64.wrapping_add(mix64((1u64 << 32) | 7)));
    for _ in 0..4 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        assert_eq!(r.next_u64(), mix64(state));
    }
    let mut r = SplitMix64::for_npc(1, 0, 0);
    let u = r.clone().next_f64();
    assert_eq!(u, (r.next_u64() >> 11) as f64 / 9_007_199_254_740_992.0);
}

fn stats(v: &[f32]) -> (f64, f64) {
    let n = v.len() as f64;
    let m = v.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let var = v.iter().map(|&x| (f64::from(x) - m).powi(2)).sum::<f64>() / n;
    (m, var.sqrt())
}

#[test]
fn each_distribution_has_the_moments_it_says() {
    let spec = CensusSpec::from_text(
        "population 6000 seed 99\n\
         param n normal mean 2 sd 0.5\n\
         param u uniform -3 1\n\
         param b beta 2 5\n\
         param c choice 1 2 3 weights 1 2 5\n\
         param k const 0.75\n\
         param r normal mean 10 sd 3 round 0.5 clamp 4 12\n",
    )
    .unwrap();
    let pop = spec.generate();
    let tol = 4.0 / (6000f64).sqrt();
    let (m, s) = stats(&pop.column(0));
    assert!(
        (m - 2.0).abs() < 0.5 * tol && (s - 0.5).abs() < 0.5 * tol,
        "{m} {s}"
    );
    let u = pop.column(1);
    assert!(u.iter().all(|&x| (-3.0..=1.0).contains(&x)));
    let (m, s) = stats(&u);
    assert!((m + 1.0).abs() < 4.0 * tol && (s - 4.0 / 12f64.sqrt()).abs() < 4.0 * tol);
    let b = pop.column(2);
    assert!(b.iter().all(|&x| (0.0..=1.0).contains(&x)));
    let (m, s) = stats(&b);
    let (bm, bs) = (2.0 / 7.0, (10.0f64 / (49.0 * 8.0)).sqrt());
    assert!(
        (m - bm).abs() < 0.2 * tol && (s - bs).abs() < 0.2 * tol,
        "{m} {s}"
    );
    let c = pop.column(3);
    for (v, w) in [(1.0, 1.0 / 8.0), (2.0, 2.0 / 8.0), (3.0, 5.0 / 8.0)] {
        let f = c.iter().filter(|&&x| x == v).count() as f64 / 6000.0;
        assert!((f - w).abs() < tol, "choice {v}: {f}");
    }
    assert!(c.iter().all(|&x| [1.0, 2.0, 3.0].contains(&x)));
    assert!(pop.column(4).iter().all(|&x| x == 0.75));
    let r = pop.column(5);
    assert!(r
        .iter()
        .all(|&x| (4.0..=12.0).contains(&x) && (x * 2.0).fract() == 0.0));
    assert!(
        r.contains(&12.0) && r.contains(&4.0),
        "clamped at both ends"
    );
}

#[test]
fn realized_correlations_are_within_tolerance_of_the_spec() {
    let spec = CensusSpec::from_text(
        "population 8000 seed 2024\n\
         param x normal mean 0 sd 1\n\
         param y normal mean 5 sd 2\n\
         param u uniform 0 1\n\
         param b beta 3 2\n\
         correlate x y -0.6\n\
         correlate x u 0.5\n\
         correlate y b 0.3\n",
    )
    .unwrap();
    let pop = spec.generate();
    let report = pop.report(&spec);
    assert!(report.ok(), "{}", report.to_text(&spec));
    let tol = 4.0 / 8000f64.sqrt();
    for c in &report.correlations {
        assert!(
            (c.spearman - c.expected_rank).abs() < tol,
            "{}~{}: rank {} vs {}",
            c.a,
            c.b,
            c.spearman,
            c.expected_rank
        );
    }
    // Normal with normal: the Pearson correlation is the spec's own.
    let xy = &report.correlations[0];
    assert!((xy.pearson + 0.6).abs() < tol, "{}", xy.pearson);
    // An uncorrelated pair stays near 0.
    let (x, b) = (pop.column(0), pop.column(3));
    let (mx, sx) = stats(&x);
    let (mb, sb) = stats(&b);
    let r: f64 = x
        .iter()
        .zip(&b)
        .map(|(&p, &q)| (f64::from(p) - mx) * (f64::from(q) - mb))
        .sum::<f64>()
        / (8000.0 * sx * sb);
    // No `correlate x b` line: the latent correlation is exactly 0 (the
    // matrix entry is 0, whatever x~y and y~b say).
    assert!(r.abs() < tol, "{r}");
}

#[test]
fn impossible_correlations_are_refused() {
    let e = CensusSpec::from_text(
        "population 10\nparam a uniform 0 1\nparam b uniform 0 1\nparam c uniform 0 1\n\
         correlate a b 0.9\ncorrelate a c 0.9\ncorrelate b c -0.9\n",
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.starts_with("census line 7:") && e.contains("cannot all hold"),
        "{e}"
    );
}

#[test]
fn archetype_and_style_shares_are_exact_and_conditions_hold() {
    let spec = CensusSpec::from_text(SOLDIERS).unwrap();
    let pop = spec.generate();
    let names = spec.style_names();
    assert_eq!(names, ["regular", "veteran", "coward"]);
    let count = |v: &[u32], k: u32| v.iter().filter(|&&x| x == k).count();
    // 2000 soldiers: sergeant 5% = 100, recruit 30% = 600, base the rest.
    assert_eq!(count(pop.archetypes(), 1), 100);
    assert_eq!(count(pop.archetypes(), 2), 600);
    assert_eq!(count(pop.archetypes(), 0), 1300);
    // veteran 5% when archetype sergeant = every sergeant; coward 8% = 160.
    assert_eq!(count(pop.styles(), 1), 100);
    assert_eq!(count(pop.styles(), 2), 160);
    assert!(pop.unfilled().is_empty());
    let p = |i: usize, j: usize| pop.row(i)[j];
    for i in 0..pop.len() {
        match pop.styles()[i] {
            1 => assert_eq!(pop.archetypes()[i], 1),
            2 => assert!(p(i, 0) < 0.45 && p(i, 1) > 0.3),
            _ => {}
        }
        if pop.archetypes()[i] == 1 {
            assert_eq!(p(i, 3), 1.0, "sergeants are loyal");
        }
    }
    // Sergeants are braver than recruits.
    let mean_of = |k: u32| {
        let v: Vec<f32> = (0..pop.len())
            .filter(|&i| pop.archetypes()[i] == k)
            .map(|i| p(i, 0))
            .collect();
        stats(&v).0
    };
    assert!(mean_of(1) > 0.8 && mean_of(2) < 0.5);
    let report = pop.report(&spec);
    assert!(report.ok(), "{}", report.to_text(&spec));
}

#[test]
fn a_share_that_too_few_npcs_qualify_for_is_reported() {
    let spec = CensusSpec::from_text(
        "population 200 seed 1\nparam x uniform 0 1\nstyle rare 50% when x > 0.9\n",
    )
    .unwrap();
    let pop = spec.generate();
    let u = pop.unfilled();
    assert_eq!(u.len(), 1);
    assert_eq!(u[0].wanted, 100);
    let qualify = pop.column(0).iter().filter(|&&x| x > 0.9).count() as u32;
    assert_eq!(u[0].got, qualify);
    let r = pop.report(&spec);
    assert!(!r.ok());
    let text = r.to_text(&spec);
    assert!(
        text.contains("line 3: style 'rare' wanted 100 NPCs but only"),
        "{text}"
    );
    assert!(text.contains("result: OFF"));
}

#[test]
fn names_and_ids_follow_the_spec() {
    let pop = CensusSpec::from_text(EVERYTHING).unwrap().generate();
    assert_eq!(pop.ids()[0], 10);
    assert_eq!(pop.ids()[63], 73);
    assert_eq!(pop.names()[0], "guard_10");
    let spec = CensusSpec::from_text(VILLAGERS).unwrap();
    let pop = spec.generate();
    assert_eq!(pop.ids()[0], 1000);
    for n in pop.names() {
        assert!(
            n.len() >= 4 && n.chars().next().unwrap().is_ascii_uppercase(),
            "{n}"
        );
    }
    let distinct: std::collections::BTreeSet<&String> = pop.names().iter().collect();
    assert!(distinct.len() > 400, "names vary: {}", distinct.len());
    let pop = CensusSpec::from_text("population 1000\nparam x const 1\n")
        .unwrap()
        .generate();
    assert_eq!(pop.names()[7], "npc_007");
}

#[test]
fn csv_and_json_carry_every_value_exactly() {
    let spec = CensusSpec::from_text(EVERYTHING).unwrap();
    let pop = spec.generate();
    let csv = pop.to_csv(&spec);
    let mut lines = csv.lines();
    assert_eq!(
        lines.next().unwrap(),
        "npc_id,name,archetype,style,a,b,c,d,e,f"
    );
    let mut n = 0;
    for (i, l) in lines.enumerate() {
        let cols: Vec<&str> = l.split(',').collect();
        assert_eq!(cols.len(), 10);
        assert_eq!(cols[0].parse::<u32>().unwrap(), pop.ids()[i]);
        assert_eq!(cols[1], pop.names()[i]);
        assert_eq!(
            cols[2],
            spec.archetypes()[pop.archetypes()[i] as usize].name
        );
        assert_eq!(cols[3], spec.style_names()[pop.styles()[i] as usize]);
        for (j, c) in cols[4..].iter().enumerate() {
            assert_eq!(c.parse::<f32>().unwrap().to_bits(), pop.row(i)[j].to_bits());
        }
        n += 1;
    }
    assert_eq!(n, 64);
    let json = pop.to_json(&spec);
    assert!(json.starts_with(&format!(
        "{{\"census\":\"everything\",\"seed\":123456789,\"population\":64,\"digest\":\"{:#018x}\",\"params\":[\"a\",\"b\",\"c\",\"d\",\"e\",\"f\"],\"npcs\":[\n",
        pop.digest()
    )));
    assert_eq!(json.matches("\"npc_id\":").count(), 64);
    assert!(json.ends_with("]}\n"));
    assert!(json.contains(&format!(
        "{{\"npc_id\":10,\"name\":\"guard_10\",\"archetype\":\"{}\"",
        spec.archetypes()[pop.archetypes()[0] as usize].name
    )));
}

#[test]
fn the_report_lists_quantiles_histograms_and_mixes() {
    let spec = CensusSpec::from_text(VILLAGERS).unwrap();
    let pop = spec.generate();
    let r = pop.report(&spec);
    assert_eq!(r.params.len(), 3);
    for p in &r.params {
        assert_eq!(p.histogram.iter().sum::<u32>(), 500);
        assert!(p.min <= p.quantiles[0] && p.quantiles[4] <= p.max);
        assert!(p.quantiles.windows(2).all(|w| w[0] <= w[1]));
    }
    assert_eq!(r.archetype_counts, [325, 75, 100]);
    assert_eq!(r.style_counts, [325, 75, 100]);
    let t = r.to_text(&spec);
    for want in [
        "census villagers: 500 NPCs, seed 42",
        "curiosity (10 bins",
        "curiosity ~ caution",
        "wanderer",
        "result: ok",
    ] {
        assert!(t.contains(want), "{want}:\n{t}");
    }
}

#[test]
fn the_examples_match_their_brains() {
    for (spec, brain) in [(VILLAGERS, VILLAGER_BRAIN), (SOLDIERS, SOLDIER_BRAIN)] {
        let s = CensusSpec::from_text(spec).unwrap();
        let b = Brain::from_text(brain).unwrap();
        let w = check(&s, &b);
        assert!(w.is_empty(), "{w:?}");
        let ids = ekit_core::census::brain_style_ids(&s, &b).unwrap();
        assert_eq!(ids, [0, 1, 2]);
    }
}

#[test]
fn the_brain_check_names_every_mismatch() {
    let b = Brain::from_text(SOLDIER_BRAIN).unwrap();
    let s = CensusSpec::from_text(
        "population 10\n\
         param bravery uniform 0 1\n\
         param charisma uniform 0 1\n\
         style veteran 10%\n\
         style hero 10%\n",
    )
    .unwrap();
    let w = check(&s, &b);
    let got: Vec<String> = w
        .iter()
        .map(|w| format!("{}: {}", w.code, w.message))
        .collect();
    assert_eq!(
        got,
        [
            "unread-param: line 3: param 'charisma' is not a feature of the brain, so the brain never reads it",
            "unset-param: the brain reads 'times caution' but the census does not set 'caution'",
            "unset-param: the brain reads 'times aggression' but the census does not set 'aggression'",
            "unset-param: the brain reads 'times loyalty' but the census does not set 'loyalty'",
            "unknown-style: line 5: style 'hero' is not a style of the brain (its styles: regular, veteran, coward)",
            "unused-style: the brain's style 'coward' is never assigned by the census",
        ]
    );
    assert_eq!(
        ekit_core::census::brain_style_ids(&s, &b).unwrap_err(),
        "hero"
    );
}

#[test]
fn bad_lines_are_refused_with_their_line() {
    let base = "population 10 seed 1\nparam x uniform 0 1\n";
    for (bad, want) in [
        ("bogus 1", "unknown line 'bogus'"),
        ("param x uniform 0 1", "param 'x' declared twice"),
        ("param y normal mean 0", "expected 'normal mean <m> sd <s>'"),
        ("param y normal mean 0 sd -1", "sd must be >= 0"),
        ("param y uniform 1 0", "uniform needs low <= high"),
        (
            "param y beta 0 1",
            "beta shapes a and b must be 0.05 to 1000",
        ),
        ("param y choice", "choice lists 1 to 64 values"),
        ("param y choice 1 2 weights 1", "missing weight"),
        (
            "param y choice 1 2 weights 1 0",
            "choice weights must be > 0",
        ),
        ("param y lognormal 0 1", "unknown distribution 'lognormal'"),
        ("param y const 1 clamp 2 1", "clamp needs low <= high"),
        ("param y const nan", "is not a finite number"),
        ("param y const 1 extra", "unexpected 'extra'"),
        ("param y! const 1", "param name 'y!' must be"),
        ("correlate x z 0.5", "unknown param 'z'"),
        ("correlate x x 0.5", "cannot correlate with itself"),
        ("correlate x y 1", "unknown param 'y'"),
        ("style s 10", "share '10' must look like 10%"),
        ("style s 150%", "is over 100%"),
        ("style s 10% when y > 1", "unknown param 'y' in 'when'"),
        ("style s 10% when x >> 1", "unknown comparison '>>'"),
        (
            "style s 10% when archetype nope",
            "unknown archetype 'nope'",
        ),
        ("style s 10% if x > 1", "expected 'when ...'"),
        ("archetype base 10%", "archetype 'base' is taken"),
        ("population 5", "'population' given twice"),
        ("seed 3", "'seed' given twice"),
        ("ids from 4294967295", "first id must be below"),
        ("names syllables 0 2 a b", "syllable counts"),
        ("names nope", "expected 'names prefix <p>'"),
    ] {
        let text = format!("{base}{bad}\n");
        let e = CensusSpec::from_text(&text).unwrap_err().to_string();
        assert!(e.starts_with("census line 3:"), "{bad}: {e}");
        assert!(e.contains(want), "{bad}: {e}");
    }
    // Overriding a param an archetype block cannot see.
    let e = CensusSpec::from_text(
        "population 10\nparam x const 1\narchetype a 10%\n  param x const 2\n  param y const 3\n",
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.starts_with("census line 5:")
            && e.contains("declare every param before the first archetype"),
        "{e}"
    );
    let e = CensusSpec::from_text("param x const 1\n")
        .unwrap_err()
        .to_string();
    assert!(e.contains("no 'population <n>' line"), "{e}");
    let e = CensusSpec::from_text("population 0\nparam x const 1\n")
        .unwrap_err()
        .to_string();
    assert!(e.contains("population must be 1 to 1000000"), "{e}");
    let e =
        CensusSpec::from_text("population 10\narchetype a 60%\narchetype b 60%\nparam x const 1\n");
    assert!(e.is_err());
}

#[test]
fn appending_a_param_or_a_style_line_keeps_what_came_before() {
    let base = "population 300 seed 11\nparam a normal mean 0 sd 1\nparam b beta 2 3\n\
                correlate a b 0.4\nstyle x 20% when a > 0\n";
    let more = format!("{base}param c uniform 0 1\ncorrelate b c -0.3\nstyle y 10%\n");
    let p0 = CensusSpec::from_text(base).unwrap().generate();
    let p1 = CensusSpec::from_text(&more).unwrap().generate();
    for i in 0..300 {
        assert_eq!(p0.row(i), &p1.row(i)[..2], "row {i}");
        if p0.styles()[i] == 1 {
            assert_eq!(p1.styles()[i], 1, "row {i} keeps style x");
        }
    }
}
