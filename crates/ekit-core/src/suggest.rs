//! "Did you mean ...?" for a name a brain file misspells.
//!
//! Used only while a brain is loaded, to finish an error message; nothing
//! here runs in a decision call. The answer depends on the names and their
//! declaration order alone, so the same file gives the same message on
//! every machine.

/// Edit distance between `a` and `b` in characters: insert, delete or
/// replace one character, or swap two neighbours (`flnak` for `flank` is
/// one slip of the fingers, so it counts as one edit).
fn distance(a: &[char], b: &[char]) -> usize {
    // The classic table, three rows at a time: `cur[j]` is the distance
    // between `a[..=i]` and `b[..j]`; a swap reads the row before last.
    let mut before_last: Vec<usize> = Vec::new();
    let mut last: Vec<usize> = (0..=b.len()).collect();
    for (i, &ca) in a.iter().enumerate() {
        let mut cur = Vec::with_capacity(b.len() + 1);
        cur.push(i + 1);
        for (j, &cb) in b.iter().enumerate() {
            let mut d = (last[j] + usize::from(ca != cb))
                .min(last[j + 1] + 1)
                .min(cur[j] + 1);
            if i > 0 && j > 0 && ca == b[j - 1] && a[i - 1] == cb {
                d = d.min(before_last[j - 1] + 1);
            }
            cur.push(d);
        }
        before_last = std::mem::replace(&mut last, cur);
    }
    last[b.len()]
}

/// The declared name `name` was most likely meant to be, if one is close:
/// within one edit per three characters of `name` (at least one edit, and
/// never a name with nothing in common), or one of the two is the start of
/// the other (`ally_distance` for `ally_dist`). The closest wins; on a tie
/// the name declared first.
fn closest<S: AsRef<str>>(name: &str, declared: impl IntoIterator<Item = S>) -> Option<String> {
    /// Shortest name a prefix match is trusted for.
    const MIN_PREFIX: usize = 4;
    let want: Vec<char> = name.chars().collect();
    let mut best: Option<(usize, String)> = None;
    for cand in declared {
        let cand = cand.as_ref();
        let have: Vec<char> = cand.chars().collect();
        let d = distance(&want, &have);
        let short = want.len().min(have.len());
        let typo = d <= (want.len() / 3).max(1) && d < short;
        let prefix =
            short >= MIN_PREFIX && (want.starts_with(&have[..]) || have.starts_with(&want[..]));
        if (typo || prefix) && best.as_ref().is_none_or(|(b, _)| d < *b) {
            best = Some((d, cand.to_owned()));
        }
    }
    best.map(|(_, n)| n)
}

/// What follows `unknown <kind> '<name>'` in an error: ` (did you mean
/// '<closest declared name>'?)`, or `otherwise` (a general hint, possibly
/// empty) when no declared name is close.
pub(crate) fn did_you_mean<S: AsRef<str>>(
    name: &str,
    declared: impl IntoIterator<Item = S>,
    otherwise: &str,
) -> String {
    match closest(name, declared) {
        Some(n) => format!(" (did you mean '{n}'?)"),
        None => otherwise.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FEATURES: [&str; 5] = [
        "hp_ratio",
        "ammo_ratio",
        "cover_dist",
        "threat_level",
        "ally_dist",
    ];

    #[test]
    fn a_typo_and_a_longer_spelling_find_the_declared_name() {
        for (typed, meant) in [
            ("threat_lvl", "threat_level"),
            ("threat_levle", "threat_level"),
            ("ally_distance", "ally_dist"),
            ("hp_ratoi", "hp_ratio"),
            ("amo_ratio", "ammo_ratio"),
            ("cover", "cover_dist"),
        ] {
            assert_eq!(closest(typed, FEATURES).as_deref(), Some(meant), "{typed}");
        }
    }

    #[test]
    fn an_unrelated_name_gets_no_guess() {
        for typed in ["mana", "z", "x", "", "stamina", "dist"] {
            assert_eq!(closest(typed, FEATURES), None, "{typed}");
        }
        assert_eq!(closest("z", ["x", "y"]), None);
        assert_eq!(closest("hp", [] as [&str; 0]), None);
    }

    #[test]
    fn ties_go_to_the_name_declared_first() {
        assert_eq!(closest("goat", ["boat", "coat"]).as_deref(), Some("boat"));
        assert_eq!(closest("goat", ["coat", "boat"]).as_deref(), Some("coat"));
        // A closer name later in the list still wins.
        assert_eq!(closest("goat", ["boot", "goal"]).as_deref(), Some("goal"));
    }

    #[test]
    fn the_message_part_falls_back_to_the_general_hint() {
        assert_eq!(
            did_you_mean("panik", ["calm", "panic"], " (list it)"),
            " (did you mean 'panic'?)"
        );
        assert_eq!(
            did_you_mean("zzz", ["calm", "panic"], " (list it)"),
            " (list it)"
        );
    }
}
