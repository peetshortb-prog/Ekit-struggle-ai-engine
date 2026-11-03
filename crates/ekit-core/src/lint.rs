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
//! * `squad-only`: `token`, `role` and target hysteresis lines are read only
//!   by the squad path (`CpuThinker::think_squad`, C
//!   `ekt_thinker_think_squad`). A plain think call ignores them.
//! * `unused-token`: a token pool no action's `needs_token` names.
//! * `token-on-supervisor`: `safe_action` or `survive_action` needs a token,
//!   so the supervisor's fallback can itself be refused.
//! * `no-default-role`: every role has a `max`, so members past the sum of
//!   the maxes get no role (and no `only_role` verb); end with a role
//!   without `max`.
//! * `unreachable-role`: a role after one without `max`, which never gets a
//!   member.
//! * `unused-role`: a role no `role_bias` or `only_role` line names.
//! * `role-limited-supervisor`: `safe_action` or `survive_action` is
//!   limited by `only_role`, so NPCs without those roles can not fall back.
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
        let co = brain.coordination();
        for &fi in co
            .token_priority
            .iter()
            .chain(co.roles.iter().map(|r| &r.prefer))
        {
            if (fi as usize) < fc {
                read[fi as usize] = true;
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

    let co = brain.coordination();
    if co.is_active() {
        warn(
            "squad-only",
            "token, role and target hysteresis lines are read only by the squad path (think_squad, ekt_thinker_think_squad); a plain think call ignores them".to_owned(),
        );
    }
    for (p, t) in co.tokens.iter().enumerate() {
        if !co.needs_token.contains(&(p as u32)) {
            warn(
                "unused-token",
                format!(
                    "token pool '{}' is declared but no action has 'needs_token {}'",
                    t.name, t.name
                ),
            );
        }
    }
    let names = brain.action_names();
    let supervisor = [brain.safe_action_id(), brain.survive_action_id()];
    for (i, &v) in supervisor.iter().enumerate() {
        if i == 1 && v == supervisor[0] {
            continue;
        }
        let which = if i == 0 {
            "safe_action"
        } else {
            "survive_action"
        };
        let v = v as usize;
        if co
            .needs_token
            .get(v)
            .is_some_and(|&p| p != crate::brain::NO_ID)
        {
            warn(
                "token-on-supervisor",
                format!("{which} '{}' needs a token: an NPC refused one falls back to its next verb, not to {which}", names[v]),
            );
        }
        if co.only_roles.get(v).is_some_and(|&m| m != 0) {
            warn(
                "role-limited-supervisor",
                format!("{which} '{}' is limited by only_role: NPCs without those roles can not fall back to it", names[v]),
            );
        }
    }
    if !co.roles.is_empty() {
        match co.roles.iter().position(|r| r.max == crate::brain::NO_ID) {
            None => {
                let seats: u64 = co.roles.iter().map(|r| u64::from(r.max)).sum();
                warn(
                    "no-default-role",
                    format!("every role has a max ({seats} seats in all): squad members past {seats} get no role; end with a role without max (e.g. 'role support')"),
                );
            }
            Some(open) => {
                for r in &co.roles[open + 1..] {
                    warn(
                        "unreachable-role",
                        format!("role '{}' comes after role '{}', which has no max and takes every member left: '{}' is never assigned", r.name, co.roles[open].name, r.name),
                    );
                }
            }
        }
        for (ri, r) in co.roles.iter().enumerate() {
            let used = co.role_biases.iter().any(|b| b.role as usize == ri)
                || co.only_roles.iter().any(|&m| (m >> ri) & 1 == 1);
            if !used {
                warn(
                    "unused-role",
                    format!("role '{}' is assigned but no role_bias or only_role line names it; holding it changes nothing", r.name),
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
    fn squad_misuse_is_named() {
        let text = BASE
            .replace("features = a, b\n", "features = a, b\ntoken shots max 2\ntoken spare max 1\nrole lead max 1 prefer b\nrole wing max 2\n")
            .replace("  bias 1.0\n", "  bias 1.0\n  needs_token shots\n")
            .replace("  feature a 1.0\n", "  feature a 1.0\n  only_role lead\n");
        let w = codes(&text);
        let c: Vec<&str> = w.iter().map(|x| x.0).collect();
        for want in [
            "squad-only",
            "unused-token",
            "token-on-supervisor",
            "no-default-role",
            "unused-role",
        ] {
            assert!(c.contains(&want), "{want} missing: {w:?}");
        }
        // `prefer b` reads b.
        assert!(!c.contains(&"unread-feature"), "{w:?}");
        let open = text.replace("role wing max 2\n", "role rest\nrole late max 1\n");
        let c: Vec<&str> = codes(&open).iter().map(|x| x.0).collect();
        assert!(
            c.contains(&"unreachable-role") && !c.contains(&"no-default-role"),
            "{c:?}"
        );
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
