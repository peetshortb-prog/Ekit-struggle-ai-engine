//! `ekt_brain_hash`, `ekt_brain_rule_span` and the rule ids of `EktWhy`
//! through the C ABI.

use std::ptr;

use ekt::*;

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");

fn load(text: &str) -> *mut EktBrain {
    let mut b = ptr::null_mut();
    // SAFETY: valid buffer and out-pointer.
    assert_eq!(
        unsafe { ekt_brain_load(text.as_ptr(), text.len(), &mut b) },
        EktStatus::Ok
    );
    b
}

fn hash(b: *const EktBrain) -> [u8; 32] {
    let mut h = [0u8; 32];
    // SAFETY: live brain, 32-byte buffer.
    assert_eq!(unsafe { ekt_brain_hash(b, h.as_mut_ptr()) }, EktStatus::Ok);
    h
}

#[test]
fn the_brain_hash_is_the_core_one_and_ignores_comments() {
    let a = load(BRAIN);
    let b = load(&format!("# comment\n\n{BRAIN}\n# trailing\n"));
    let c = load(&BRAIN.replace("switch_cost = 1.5", "switch_cost = 1.0"));
    let core = ekit_core::Brain::from_text(BRAIN).unwrap().brain_hash();
    assert_eq!(hash(a), core);
    assert_eq!(hash(b), core);
    assert_ne!(hash(c), core);
    let mut h = [7u8; 32];
    // SAFETY: NULL brain is refused; `h` is zeroed.
    assert_eq!(
        unsafe { ekt_brain_hash(ptr::null(), h.as_mut_ptr()) },
        EktStatus::NullPointer
    );
    assert_eq!(h, [0; 32]);
    // SAFETY: live handles, destroyed once.
    unsafe {
        ekt_brain_destroy(a);
        ekt_brain_destroy(b);
        ekt_brain_destroy(c);
    }
}

#[test]
fn rule_spans_resolve_to_lines_and_files() {
    let b = load(BRAIN);
    let lines: Vec<&str> = BRAIN.lines().collect();
    let mut verb = 0u32;
    // SAFETY: live brain, valid buffers and out-pointers.
    unsafe {
        assert_eq!(
            ekt_brain_verb_id(b, c"flank".as_ptr(), &mut verb),
            EktStatus::Ok
        );
        let id = EKT_RULE_ACTION << 28 | verb << 14;
        let (mut file, mut span) = (9u32, EktSourceSpan::default());
        assert_eq!(
            ekt_brain_rule_span(b, id, &mut file, &mut span),
            EktStatus::Ok
        );
        assert_eq!(file, 0);
        assert_eq!(lines[span.line as usize - 1], "action flank");
        assert_eq!(span.column, 1);
        // A rule the brain does not have.
        let none = EKT_RULE_COOLDOWN << 28 | verb << 14;
        assert_eq!(
            ekt_brain_rule_span(b, none, &mut file, &mut span),
            EktStatus::InvalidArgument
        );
        assert_eq!((file, span), (0, EktSourceSpan::default()));
        // File 0 is the brain itself: empty for a brain loaded from memory.
        let mut n = 0u32;
        assert_eq!(
            ekt_brain_name_count(b, EKT_NAME_SOURCE_FILE, &mut n),
            EktStatus::Ok
        );
        assert_eq!(n, 1);
        ekt_brain_destroy(b);
    }
}
