//! Brain lint: lines that load fine but will not do what they look like.
//!
//! [`lint`] never refuses a brain (the loader does that); it lists what a
//! designer would want to know before shipping one:
//!
//! * `life-only`: `remember` lines and `goal` blocks are read only by the
//!   life path (`CpuThinker::think_batch_life`, C `ekt_thinker_think_life`).
//!   A plain think call scores the brain without them.
//! * `unread-feature`: a feature no action, style, goal, `consider` line or
//!   `times` reads with a non-zero weight. The game still has to send it.
//! * `unread-target-feature`: the same for a target feature.
//! * `unused-event`: an event no `remember` line uses; `ekt_life_event`
//!   calls for it change nothing.
//!
//! A trained multi-layer brain has no per-feature lines, so only
//! `life-only` and `unused-event` apply to it.

use crate::brain::Brain;

/// One lint finding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Warning {
    /// Stable short code (`life-only`, `unread-feature`, ...).
    pub code: &'static str,
    /// A plain sentence naming the line or name.
    pub message: String,
}

/// Everything about `brain` that loads but may not do what it looks like.
/// Empty for a clean brain.
pub fn lint(brain: &Brain) -> Vec<Warning> {
    let mut out = Vec::new();
    let mut warn = |code, message: String| out.push(Warning { code, message });

    if !brain.remembers().is_empty() {
        warn(
            "life-only",
            format!(
                "{} remember line(s) are read only by the life path (think_batch_life, ekt_thinker_think_life); a plain think call ignores them",
                brain.remembers().len()
            ),
        );
    }
    if !brain.goals().is_empty() {
        warn(
            "life-only",
            format!(
                "{} goal block(s) are read only by the life path (think_batch_life, ekt_thinker_think_life); a plain think call ignores them",
                brain.goals().len()
            ),
        );
    }

    let a = brain.action_count() as usize;
    if brain.num_layers() == 1 {
        let fc = brain.feature_count() as usize;
        let cols = brain.input_count() as usize;
        let mut read = vec![false; fc];
        let mark_col = |read: &mut Vec<bool>, col: usize| {
            let f = brain.input_feature(col as u32) as usize;
            if f < fc {
                read[f] = true;
            }
            if let Some(t) = brain.input_times(col as u32) {
                if (t as usize) < fc {
                    read[t as usize] = true;
                }
            }
        };
        for st in 0..brain.style_count() {
            if let Some(w) = brain.layer_weights_styled(st, 0) {
                for col in 0..cols {
                    if w[col * a..(col + 1) * a].iter().any(|&x| x != 0.0) {
                        mark_col(&mut read, col);
                    }
                }
            }
        }
        for g in brain.goals() {
            for (col, &x) in g.weights.iter().enumerate() {
                if x != 0.0 {
                    mark_col(&mut read, col);
                }
            }
        }
        for c in brain.considers() {
            if (c.feature as usize) < fc {
                read[c.feature as usize] = true;
            }
        }
        for (f, name) in brain.feature_names().iter().enumerate() {
            if !read[f] {
                warn(
                    "unread-feature",
                    format!(
                        "feature '{name}' is never read (no action, style, goal, consider or times line weighs it); the game still has to send it"
                    ),
                );
            }
        }

        let tf = brain.target_feature_names().len();
        let mut tread = vec![false; tf];
        for st in 0..brain.style_count() {
            if let Some(tw) = brain.target_weights_styled(st) {
                for (i, &x) in tw.iter().enumerate() {
                    if x != 0.0 {
                        tread[i % tf.max(1)] = true;
                    }
                }
            }
        }
        for g in brain.goals() {
            for (k, &x) in g.target_weights.iter().enumerate() {
                if x != 0.0 && k < tf {
                    tread[k] = true;
                }
            }
        }
        for (k, name) in brain.target_feature_names().iter().enumerate() {
            if !tread[k] {
                warn(
                    "unread-target-feature",
                    format!("target feature '{name}' is never read (no target line weighs it)"),
                );
            }
        }
    }

    for (e, name) in brain.event_names().iter().enumerate() {
        if !brain.remembers().iter().any(|m| m.event as usize == e) {
            warn(
                "unused-event",
                format!("event '{name}' has no remember line; recording it changes nothing"),
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codes(text: &str) -> Vec<(&'static str, String)> {
        lint(&Brain::from_text(text).unwrap())
            .into_iter()
            .map(|w| (w.code, w.message))
            .collect()
    }

    const BASE: &str = "brain_version = 1\nschema_version = 1\nmin_format = 8\nconfidence_threshold = 0.0\nsafe_action = hold\nsurvive_action = hold\nfeatures = a, b\naction hold\n  bias 1.0\naction go\n  feature a 1.0\n";

    #[test]
    fn a_clean_brain_has_no_warnings() {
        let text = BASE.replace("  feature a 1.0\n", "  feature a 1.0\n  feature b -1.0\n");
        assert_eq!(codes(&text), vec![]);
    }

    #[test]
    fn an_unread_feature_is_named() {
        let w = codes(BASE);
        assert_eq!(w.len(), 1, "{w:?}");
        assert_eq!(w[0].0, "unread-feature");
        assert!(w[0].1.contains("'b'"), "{w:?}");
    }

    #[test]
    fn times_and_consider_count_as_reads() {
        let t = BASE.replace("  feature a 1.0\n", "  feature a 1.0 times b\n");
        assert_eq!(codes(&t), vec![]);
        let c = BASE.replace(
            "  feature a 1.0\n",
            "  feature a 1.0\n  consider b curve step at=0.5\n",
        );
        assert_eq!(codes(&c), vec![]);
    }
}
