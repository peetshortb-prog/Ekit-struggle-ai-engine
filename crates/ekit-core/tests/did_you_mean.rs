//! A misspelt feature, action, goal or mode name in a brain file is refused
//! with the declared name it most likely meant. The hint is part of the
//! load error only; nothing of it exists at decision time.

use ekit_core::Brain;

const SOLDIER: &str = include_str!("../../../examples/sample_role.brain");
const GUARD: &str = include_str!("../../../examples/stealth_guard_modes.brain");

/// The load error of `text` with `from` replaced by `to` (once).
fn error_after(text: &str, from: &str, to: &str) -> String {
    assert!(text.contains(from), "the example no longer has {from:?}");
    Brain::from_text(&text.replacen(from, to, 1))
        .expect_err("a brain with an unknown name loaded")
        .to_string()
}

#[test]
fn a_misspelt_name_is_answered_with_the_declared_one() {
    for (text, from, to, want) in [
        // The quickstart's own example.
        (
            SOLDIER,
            "  feature threat_level 1.5",
            "  feature threat_lvl 1.5",
            "unknown feature 'threat_lvl' (did you mean 'threat_level'?)",
        ),
        (
            SOLDIER,
            "  feature ammo_ratio 0.5",
            "  feature ammo_ration 0.5",
            "unknown feature 'ammo_ration' (did you mean 'ammo_ratio'?)",
        ),
        (
            SOLDIER,
            "safe_action = hold_cover",
            "safe_action = hold_covr",
            "safe_action 'hold_covr' is not an action (did you mean 'hold_cover'?)",
        ),
        (
            SOLDIER,
            "survive_action = flee",
            "survive_action = fle",
            "survive_action 'fle' is not an action (did you mean 'flee'?)",
        ),
        (
            SOLDIER,
            "  advance flank 0.5",
            "  advance flnak 0.5",
            "unknown action 'flnak' (did you mean 'flank'?)",
        ),
        (
            SOLDIER,
            "interrupt_goal = stay_alive",
            "interrupt_goal = stay_alvie",
            "interrupt_goal 'stay_alvie' is not a goal (did you mean 'stay_alive'?)",
        ),
        (
            GUARD,
            "transition unaware -> alert when seen > 0.7",
            "transition unaware -> alret when seen > 0.7",
            "unknown mode 'alret' (did you mean 'alert'?)",
        ),
        (
            GUARD,
            "transition unaware -> suspicious when noise > 0.3",
            "transition unaware -> suspicious when nose > 0.3",
            "unknown feature 'nose' in a transition (did you mean 'noise'?)",
        ),
    ] {
        let msg = error_after(text, from, to);
        assert!(msg.contains(want), "{to:?}: {msg}");
        assert!(msg.starts_with("brain line "), "{msg}");
    }
}

#[test]
fn a_name_close_to_nothing_keeps_the_plain_message() {
    let msg = error_after(SOLDIER, "  feature threat_level 1.5", "  feature mana 1.5");
    assert!(msg.ends_with("unknown feature 'mana'"), "{msg}");
    let msg = error_after(
        GUARD,
        "transition unaware -> alert when seen > 0.7",
        "transition unaware -> berserk when seen > 0.7",
    );
    assert!(
        msg.ends_with("unknown mode 'berserk' (list it in 'modes = ...')"),
        "{msg}"
    );
}
