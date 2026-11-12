//! The generated role the thread tests and the benchmarks decide: a brain
//! of any size made from a formula, and its adapter. One copy, included by
//! path from `tests/thinker_threads.rs` and from the `think_bench` and
//! `measure` examples, so the three measure and test the same brain.

/// A readable utility brain with `f` features, `a` actions and 4 target
/// features, and its adapter, as text.
pub fn role(f: usize, a: usize) -> (String, String) {
    let feats: Vec<String> = (0..f).map(|i| format!("f{i}")).collect();
    let mut b = format!(
        "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.2\nswitch_cost = 0.5\n\
         safe_action = act0\nsurvive_action = act1\nfeatures = {}\ntarget_features = d0, d1, d2, d3\n\n",
        feats.join(", ")
    );
    for o in 0..a {
        b.push_str(&format!(
            "action act{o}\n  bias {:.2}\n",
            (o % 3) as f32 * 0.1
        ));
        for (i, name) in feats.iter().enumerate() {
            if (i + o) % 3 != 0 {
                b.push_str(&format!(
                    "  feature {name} {:.2}\n",
                    ((i * 7 + o * 3) % 11) as f32 / 5.0 - 1.0
                ));
            }
        }
        b.push_str(&format!(
            "  target d{} {:.2}\n",
            o % 4,
            if o % 2 == 0 { -0.5 } else { 0.3 }
        ));
    }
    let mut ad = String::from("schema_version = 1\n");
    for name in &feats {
        ad.push_str(&format!(
            "map raw_{name} -> {name} scale=0.01 bias=0.0 default=0.5\n"
        ));
    }
    (b, ad)
}
