//! ABI layout baseline: size, alignment and field offsets of every
//! `#[repr(C)]` type in `src/` (the structs and enums `include/ekt.h`
//! declares), checked against `tests/abi_layout.txt`.
//!
//! An accidental ABI change (a field added, moved, retyped or removed) fails
//! here with a line diff. The table below must also list every `#[repr(C)]`
//! item and field in `src/`, so a new struct or field cannot slip past it.
//! The baseline is for 64-bit targets. On 32-bit targets the test checks
//! the same sizes and offsets except for the `POINTER_SIZED` types (their
//! pointer and `size_t` fields shrink), and no alignments (a struct with a
//! `u64` field is 4-aligned on i686 Linux).
//!
//! The same table generates the `_Static_assert` layout checks at the end
//! of `include/ekt.h` (the cbindgen `trailer`) and `include/ekt_core.h`.
//!
//! After an intended ABI change, regenerate the baseline and the header
//! checks with
//! `EKT_WRITE_ABI_LAYOUT=1 cargo test -p ekit-ffi --no-default-features --test abi_layout`
//! and review the diff.

use std::fmt::Write as _;
use std::mem::{align_of, offset_of, size_of};
use std::path::PathBuf;

use ekt::*;

/// One `#[repr(C)]` type: its name, size, alignment and field offsets.
struct Item {
    name: &'static str,
    size: usize,
    align: usize,
    /// `None` for an enum.
    fields: Option<Vec<(&'static str, usize)>>,
}

macro_rules! layouts {
    (@acc $v:ident;) => {};
    (@acc $v:ident; enum $n:ident; $($rest:tt)*) => {
        $v.push(Item {
            name: stringify!($n),
            size: size_of::<$n>(),
            align: align_of::<$n>(),
            fields: None,
        });
        layouts!(@acc $v; $($rest)*);
    };
    (@acc $v:ident; struct $n:ident { $($f:ident),* $(,)? } $($rest:tt)*) => {
        $v.push(Item {
            name: stringify!($n),
            size: size_of::<$n>(),
            align: align_of::<$n>(),
            fields: Some(vec![$((stringify!($f), offset_of!($n, $f))),*]),
        });
        layouts!(@acc $v; $($rest)*);
    };
    ($($body:tt)*) => {{
        let mut v = Vec::new();
        layouts!(@acc v; $($body)*);
        v
    }};
}

/// Every `#[repr(C)]` type in `src/`, in source order (lib.rs, remote.rs,
/// sync.rs, census.rs, then console.rs).
fn items() -> Vec<Item> {
    layouts! {
        enum EktStatus;
        enum EktOp;
        struct EktRingConfig { frames_in_flight, max_dispatches, arena_bytes, upload_bytes, readback_bytes, reserved_tail }
        struct EktEngineOptions { gpu_timing, reserved, max_binding_bytes, reserved_tail }
        struct EktSliceOptions { max_elementwise_elems, reserved, max_matmul_macs, reserved_tail }
        struct EktTickReport { dispatches, waiting_for_gpu, finished_submitting, jobs_pending, previous_slice_dispatches, reserved, estimated_gpu_ns, previous_slice_gpu_ns, previous_slice_max_dispatch_ns, cap_overruns, worst_dispatch_ns, reserved_tail }
        struct EktTensorView { data, len }
        struct EktTensorViewMut { data, len }
        struct EktTicket { engine_id, generation, slot, reserved }
        struct EktResidentInfo { goal_id, goal_target_id, plan, plan_step, interrupted, progress, pulses_on_goal, deadline_pulse, memory, memory_len, reserved }
        struct EktStageReport { replay_rows, changed_rows, brain_version, reserved, reserved_tail }
        struct EktWarmupReport { graphs, dispatches, wall_ns, first_run_ns, second_run_ns, reserved_tail }
        struct EktBudgetReport { rows_decided, rows_processed, rows_failed, rows_no_legal, trace_count, first_row, next_row, next_row_cap, chunks, overrun, budget_ns, spent_ns, state_version, wall_clock, reserved_tail2 }
        struct EktCutoffReport { sizes_measured, cutoff_rows, gpu_max_batch, runs, wall_ns, rows, cpu_ns, gpu_ns, reserved_tail }
        struct EktSharesReport { budget_ns, spent_ns, remaining_ns, brains_done, overrun, frames, overruns, reserved_tail }
        struct EktFollowReport { followers, copied, kept, reserved, reserved_tail }
        struct EktSquadRow { squad_id, role_id, role_age_pulses, token_id, target_id, target_age_pulses, reserved }
        struct EktReplayReport { records, rows, mismatched_records, first_mismatch_record, first_mismatch_row, dropped_before, wall_ns, first_mismatch_kind, life_records, unrecorded_life_records, first_unrecorded_life_record, reserved_tail2 }
        struct EktTrainReport { rows, rows_used, rows_skipped, passes, weights_changed, dropped_before, mean_reward, max_abs_change, reserved_tail }
        enum EktTraceReason;
        enum EktRowStatus;
        struct EktDecision { verb_id, action_id, target_id, waypoint_id, score }
        struct EktTraceEntry { npc_id, goal_id, plan_step, action_id, target_id, waypoint_id, score, top_feature_id, reason, goal_age_pulses, style_id, mode_id, mode_from_id, mode_transition, reserved_tail2 }
        struct EktNpcCandidates { npc_id, interrupt, trace_sample, goal_id, plan_step, goal_age_pulses, style_id, last_verb_id, target_ids, target_scores, target_mask, waypoint_ids, waypoint_costs, waypoint_mask, legal_count, legal_verbs, target_features, verb_age_pulses, prev_verb_id, variety_seed, mode_id, mode_age_pulses, reserved2 }
        struct EktCompactRow { npc_id, interrupt, trace_sample, goal_id, plan_step, goal_age_pulses, style_id, last_verb_id, verb_age_pulses, prev_verb_id, variety_seed, first_target, target_count, first_waypoint, waypoint_count, first_legal, legal_count, mode_id, mode_age_pulses, reserved }
        struct EktCompactTarget { id, score, features }
        struct EktCompactWaypoint { id, cost }
        struct EktThinkReport { rows_processed, rows_failed, rows_no_legal, trace_count, used_gpu, reserved, measured_cpu_ns, state_version, used_threads, think_options, rows_nonfinite, reserved_tail3 }
        struct EktCandidate { id, action_id, score, features, reserved }
        struct EktCandidateRun { first, count }
        struct EktSourceSpan { line, column }
        struct EktWhyVerb { action_id, probability, logit, bias, target_term, switch_term, mode_term, other_term, consider, target_id, candidate_index, term_first, term_count, rule_id }
        struct EktWhyTerm { action_id, kind, input, feature, value, weight, contribution, span, rule_id }
        struct EktWhyVeto { action_id, kind, source, span, rule_id, reserved2 }
        struct EktWhy { struct_size, version, npc_id, status, reason, mode_id, style_id, outcome, action_id, target_id, candidate_index, verb_count, term_count, veto_count, vetoes_total, reserved0, verbs, terms, vetoes, reserved_tail }
        struct EktTargetFeaturesExtra { struct_size, count, row_features, cand_features, reserved }
        struct EktThinkArgs { struct_size, batch_rows, brain, adapter, inputs, row_stride, npcs, out_decisions, out_traces, max_traces_out, out_report, state_version, life, residents, pulse, input_format, why_size, fixed_inputs, fixed_input_len, candidate_runs, candidate_list, candidate_count, out_candidate, outcomes, out_why, flags, out_row_status, out_modes, target_features_extra, reserved3 }
        struct EktExplainTerm { input, feature, value, weight, contribution, reserved }
        struct EktExplainVerb { action_id, legal, target_id, timing_veto, bias, target_term, goal_term, memory_term, switch_term, consider, logit, probability, first_term, term_count, mode_term, reserved_tail }
        struct EktExplainReport { decision, reason, style_id, verb_count, term_count, mode_id, mode_from_id, mode_transition, mode_age_pulses, reserved_tail }
        struct EktExplainTargetFeature { feature_id, value, response, weight, contribution }
        struct EktExplainTarget { struct_size, action_id, style_id, target_id, target_score, target_features, extra_count, extra_features, reserved }
        struct EktExplainTargetReport { struct_size, action_id, style_id, target_id, target_score, target_term, count, reserved0, features, reserved }
        struct EktModeState { mode_id, mode_age_pulses, from_mode_id, transition, reserved_tail }
        struct EktLifePlanInfo { facts, plan_facts, planned_pulse, status, why, cost, nodes_expanded, hit_node_cap, reserved }
        struct EktPlannerReport { plans_made, plans_failed, plans_deferred, nodes_expanded, node_budget, reserved }
        struct EktMemoryConfig { vision_range, vision_near, vision_cos_fov, vision_cos_peripheral, peripheral_weight, light_floor, seen_threshold, hearing_weight, hearing_threshold, suspicion_rise, suspicion_decay, familiarity_rise, familiarity_decay, threat_sight, threat_damage, threat_decay, search_cell, search_decay, search_radius, search_full, search_skip, max_age, reserved }
        struct EktPerceiveTarget { target_id, hostile, occluded, pos, light, cover, reserved }
        struct EktNoiseEvent { pos, loudness, radius, source_id, reserved }
        struct EktPerceiveInput { row, flags, pos, facing, hearing, damage, damage_from, target_count, targets, reserved }
        struct EktPerceptionBinding { columns, familiarity_slot, threat_slot, reserved }
        struct EktSearchWaypoint { id, pos, reserved }
        struct EktMemoryView { outputs, last_known, has_last_known, last_target_id, last_kind, pulses, stimulus_count, searched_count, known_count, reserved }
        struct EktStimulus { kind, source_id, pos, strength, age_pulses, reserved }
        struct EktRoutineRow { needs, group_id, lead_group_id, block_id, order_code, order_issuer, order_ignored, issued_code, reserved }
        struct EktOrderSlot { order_code, priority, issuer, reserved, issued_pulse, expires_pulse }
        struct EktRemoteOptions { ring, engine, data_bytes, tick_budget_ns, startup_timeout_ns, request_timeout_ns, heartbeat_timeout_ns, host_path, gpu_mode, reserved_tail }
        struct EktSyncStats { ticks_begun, ticks_stored, ticks_dropped, ticks_truncated, bytes_used, capacity_bytes, channels, tick_open, reserved_tail }
        struct EktSyncDivergence { found, what, tick, channel_id, record_index, entity_a, entity_b, kind_a, kind_b, byte_offset, element_index, bits_a, bits_b, count_a, count_b, common_ticks, ticks_agreeing, only_a, only_b, channels_differing, reserved, reserved_tail }
        struct EktCensusBuffers { npc_ids, style_ids, archetype_ids, params, param_feature_ids, names, names_capacity, row_capacity, param_stride, reserved_tail }
        struct EktCensusInfo { population, param_count, style_count, archetype_count, seed, digest, names_bytes, unfilled_rules, unfilled_npcs, reserved_tail }
        struct EktAllocator { malloc_fn, realloc_fn, free_fn, user, reserved_tail }
        struct EktMemoryStats { bytes_live, bytes_peak, allocations, frees, custom_allocator, reserved, reserved_tail }
        struct EktReplayCall { struct_size, index, flags, left_out, rows, row_stride, input_len, input_format, candidate_count, reserved, state_version, inputs, npcs, candidate_runs, candidate_list, chosen, before, after, report, reserved_tail }
    }
}

/// The `cfg` of the definition for 32-bit pointers of a type with one
/// definition per pointer width.
const NARROW_CFG: &str = ", target_pointer_width = \"32\"))]";

/// `EktThinkArgs` where pointers are 32 bits: its size, and the offsets
/// from `flags` on (the fields made from reserved words, and their pads).
/// The header checks them under `EKT_LAYOUT32`; a 32-bit build of this
/// test checks them against the compiled struct.
const THINK_ARGS_32_SIZE: usize = 176;
const THINK_ARGS_32: &[(&str, usize)] = &[
    ("flags", 112),
    ("out_row_status", 120),
    ("out_row_status_pad", 124),
    ("out_modes", 128),
    ("out_modes_pad", 132),
    ("target_features_extra", 136),
    ("target_features_extra_pad", 140),
    ("reserved3", 144),
];

/// The files of `src/` that declare `#[repr(C)]` types, in table order.
const SOURCES: [&str; 6] = [
    include_str!("../src/lib.rs"),
    include_str!("../src/remote.rs"),
    include_str!("../src/sync.rs"),
    include_str!("../src/census.rs"),
    include_str!("../src/console.rs"),
    include_str!("../src/replay_reader.rs"),
];

/// The `#[repr(C)]` types and their `pub` fields as `src/` declares them,
/// read from the source text: `(name, None)` for an enum.
fn declared() -> Vec<(String, Option<Vec<String>>)> {
    let mut out = Vec::new();
    for src in SOURCES {
        let lines: Vec<&str> = src.lines().collect();
        let mut i = 0;
        while i < lines.len() {
            if lines[i].trim() != "#[repr(C)]" {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while !(lines[j].starts_with("pub struct ") || lines[j].starts_with("pub enum ")) {
                j += 1;
            }
            // The definition for 32-bit pointers of a type that has one per
            // width: the table lists the type once, from the other one
            // (`think_args_32_bit_definition_is_the_64_bit_one_plus_pads`).
            if lines[i..j].iter().any(|l| l.contains(NARROW_CFG)) {
                i = j;
                continue;
            }
            let is_struct = lines[j].starts_with("pub struct ");
            let name = lines[j]
                .trim_start_matches("pub struct ")
                .trim_start_matches("pub enum ")
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .next()
                .unwrap()
                .to_string();
            let mut fields = Vec::new();
            let mut k = j + 1;
            while lines[k] != "}" {
                if let Some(rest) = lines[k].strip_prefix("    pub ") {
                    if let Some((field, _)) = rest.split_once(':') {
                        fields.push(field.to_string());
                    }
                }
                k += 1;
            }
            out.push((name, is_struct.then_some(fields)));
            i = k;
        }
    }
    out
}

fn render(items: &[Item]) -> String {
    let mut s = String::from(
        "# ABI layout of every #[repr(C)] type in crates/ekit-ffi/src (64-bit targets).\n\
         # Checked by tests/abi_layout.rs; regenerate with EKT_WRITE_ABI_LAYOUT=1.\n",
    );
    for it in items {
        let kind = if it.fields.is_some() {
            "struct"
        } else {
            "enum"
        };
        writeln!(s, "{kind} {} size={} align={}", it.name, it.size, it.align).unwrap();
        for (f, off) in it.fields.iter().flatten() {
            writeln!(s, "  {}.{f} @{off}", it.name).unwrap();
        }
    }
    s
}

/// Types with pointer or `size_t` fields: their size and offsets differ on
/// 32-bit targets. Every other struct has the same size and offsets there.
const POINTER_SIZED: &[&str] = &[
    "EktTensorView",
    "EktTensorViewMut",
    "EktTargetFeaturesExtra",
    "EktThinkArgs",
    "EktExplainTarget",
    "EktRemoteOptions",
    "EktCensusBuffers",
    "EktAllocator",
    "EktReplayCall",
];

/// The layout checks for the end of `ekt.h`: size and every field offset of
/// each struct (64-bit only for `POINTER_SIZED`), alignment on 64-bit
/// targets. Enums are left out: none is stored in a struct, and
/// `-fshort-enums` may narrow them.
fn header_checks(items: &[Item]) -> String {
    let mut s = String::from(
        "// Layout checks (C11 or C++11 and later): each struct's size and field\n\
         // offsets, and on 64-bit targets its alignment, as the library was built.\n\
         // Generated by tests/abi_layout.rs from the table of tests/abi_layout.txt.\n\
         // A check for another pointer width becomes one that always holds: an\n\
         // empty macro would leave a stray ';' that strict C refuses.\n\
         #if (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L) || defined(__cplusplus)\n\
         #ifdef __cplusplus\n\
         #define EKT_LAYOUT(c) static_assert(c, #c)\n\
         #define EKT_ALIGNOF(t) alignof(t)\n\
         #else\n\
         #define EKT_LAYOUT(c) _Static_assert(c, #c)\n\
         #define EKT_ALIGNOF(t) _Alignof(t)\n\
         #endif\n\
         #if UINTPTR_MAX == 0xFFFFFFFFFFFFFFFFu\n\
         #define EKT_LAYOUT64(c) EKT_LAYOUT(c)\n\
         #else\n\
         #define EKT_LAYOUT64(c) EKT_LAYOUT(1)\n\
         #endif\n\
         #if UINTPTR_MAX == 0xFFFFFFFFu\n\
         #define EKT_LAYOUT32(c) EKT_LAYOUT(c)\n\
         #else\n\
         #define EKT_LAYOUT32(c) EKT_LAYOUT(1)\n\
         #endif\n",
    );
    for it in items {
        let Some(fields) = &it.fields else {
            continue;
        };
        let n = it.name;
        let m = if POINTER_SIZED.contains(&n) {
            "EKT_LAYOUT64"
        } else {
            "EKT_LAYOUT"
        };
        writeln!(s, "\n{m}(sizeof({n}) == {});", it.size).unwrap();
        writeln!(s, "EKT_LAYOUT64(EKT_ALIGNOF({n}) == {});", it.align).unwrap();
        for (f, off) in fields {
            writeln!(s, "{m}(offsetof({n}, {f}) == {off});").unwrap();
        }
        if n == "EktThinkArgs" {
            writeln!(s, "EKT_LAYOUT32(sizeof({n}) == {THINK_ARGS_32_SIZE});").unwrap();
            for (f, off) in THINK_ARGS_32 {
                writeln!(s, "EKT_LAYOUT32(offsetof({n}, {f}) == {off});").unwrap();
            }
        }
    }
    s.push_str(
        "\n#undef EKT_LAYOUT32\n#undef EKT_LAYOUT64\n#undef EKT_ALIGNOF\n#undef EKT_LAYOUT\n\
         #endif  // layout checks",
    );
    s
}

fn baseline_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/abi_layout.txt")
}

#[test]
fn table_lists_every_repr_c_type_and_field() {
    let table: Vec<(String, Option<Vec<String>>)> = items()
        .iter()
        .map(|it| {
            (
                it.name.to_string(),
                it.fields
                    .as_ref()
                    .map(|f| f.iter().map(|(n, _)| n.to_string()).collect()),
            )
        })
        .collect();
    let src = declared();
    assert!(src.len() > 20, "source scan found only {} types", src.len());
    assert_eq!(
        table, src,
        "tests/abi_layout.rs must list every #[repr(C)] type and pub field of src/, in source order"
    );
}

#[test]
fn abi_layout_matches_baseline() {
    let got = render(&items());
    if std::env::var_os("EKT_WRITE_ABI_LAYOUT").is_some() {
        std::fs::write(baseline_path(), &got).unwrap();
        println!("wrote {}", baseline_path().display());
        return;
    }
    let want = std::fs::read_to_string(baseline_path())
        .expect("tests/abi_layout.txt (generate it with EKT_WRITE_ABI_LAYOUT=1)")
        .replace("\r\n", "\n");
    let (got, want) = if cfg!(target_pointer_width = "64") {
        (got, want)
    } else {
        (portable(&got), portable(&want))
    };
    if got != want {
        let w: Vec<&str> = want.lines().collect();
        let g: Vec<&str> = got.lines().collect();
        let mut diff = String::new();
        for line in &w {
            if !g.contains(line) {
                writeln!(diff, "- {line}").unwrap();
            }
        }
        for line in &g {
            if !w.contains(line) {
                writeln!(diff, "+ {line}").unwrap();
            }
        }
        panic!(
            "ABI layout changed (- baseline, + this build):\n{diff}\n\
             If the change is intended (and EKT_ABI_VERSION reflects it), regenerate with \
             EKT_WRITE_ABI_LAYOUT=1 cargo test -p ekit-ffi --no-default-features --test abi_layout"
        );
    }
}

/// The baseline lines that hold on 32-bit targets too: no `POINTER_SIZED`
/// type, no alignment.
fn portable(layout: &str) -> String {
    let mut out = String::new();
    for line in layout.lines() {
        let ty = line
            .trim_start()
            .trim_start_matches("struct ")
            .trim_start_matches("enum ")
            .split(['.', ' '])
            .next()
            .unwrap_or("");
        if POINTER_SIZED.contains(&ty) {
            continue;
        }
        let line = line.split(" align=").next().unwrap_or(line);
        writeln!(out, "{line}").unwrap();
    }
    out
}

/// `POINTER_SIZED` names exactly the types with a pointer or `usize` field.
#[test]
fn pointer_sized_types_are_listed() {
    let mut found = Vec::new();
    for src in SOURCES {
        let mut current: Option<&str> = None;
        let mut after_repr = false;
        for line in src.lines() {
            if line.trim() == "#[repr(C)]" {
                after_repr = true;
            } else if let Some(rest) = line.strip_prefix("pub struct ").filter(|_| after_repr) {
                current = rest.split([' ', '{']).next();
                after_repr = false;
            } else if line == "}" {
                current = None;
            } else if let (Some(ty), Some(rest)) = (current, line.strip_prefix("    pub ")) {
                let field_ty = rest.split_once(':').map_or("", |(_, t)| t);
                if (field_ty.contains('*') || field_ty.contains("size")) && !found.contains(&ty) {
                    found.push(ty);
                }
            }
        }
    }
    assert_eq!(found, POINTER_SIZED);
}

/// The trailer of `cbindgen.toml`, and the end of `include/ekt.h`, hold
/// exactly the checks this table generates.
#[test]
fn header_layout_checks_match_the_table() {
    if cfg!(not(target_pointer_width = "64")) {
        return; // the numbers are the 64-bit ones
    }
    let checks = header_checks(&items());
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let toml_path = dir.join("cbindgen.toml");
    let h_path = dir.join("include/ekt.h");
    let toml = std::fs::read_to_string(&toml_path)
        .unwrap()
        .replace("\r\n", "\n");
    let h = std::fs::read_to_string(&h_path)
        .unwrap()
        .replace("\r\n", "\n");
    let start = "// Layout checks";
    let end = "#endif  // layout checks";
    let span = |text: &str| -> Option<(usize, usize)> {
        let a = text.find(start)?;
        let b = text[a..].find(end)? + a + end.len();
        Some((a, b))
    };
    if std::env::var_os("EKT_WRITE_ABI_LAYOUT").is_some() {
        let toml = match span(&toml) {
            Some((a, b)) => format!("{}{checks}{}", &toml[..a], &toml[b..]),
            // A top-level key: before the first table.
            None => {
                let at = toml.find("\n[").expect("a table in cbindgen.toml");
                format!(
                    "{}\ntrailer = \"\"\"\n{checks}\"\"\"\n{}",
                    &toml[..at],
                    &toml[at..]
                )
            }
        };
        std::fs::write(&toml_path, toml).unwrap();
        let h = match span(&h) {
            Some((a, b)) => format!("{}{checks}{}", &h[..a], &h[b..]),
            // Where cbindgen writes the trailer: after the include guard.
            None => format!("{h}\n{checks}\n"),
        };
        std::fs::write(&h_path, h).unwrap();
        return;
    }
    let got = |text: &str| span(text).map(|(a, b)| text[a..b].to_string());
    assert_eq!(
        got(&toml).as_deref(),
        Some(checks.as_str()),
        "cbindgen.toml trailer out of date: regenerate with EKT_WRITE_ABI_LAYOUT=1"
    );
    assert_eq!(
        got(&h).as_deref(),
        Some(checks.as_str()),
        "include/ekt.h layout checks out of date: regenerate with EKT_WRITE_ABI_LAYOUT=1"
    );
}

/// The `pub` fields of each `pub struct EktThinkArgs` in `src/lib.rs`:
/// the definition for 64-bit pointers, then the one for 32-bit pointers.
fn think_args_definitions() -> [Vec<String>; 2] {
    let src = include_str!("../src/lib.rs");
    let mut out: Vec<Vec<String>> = Vec::new();
    let mut in_struct = false;
    for line in src.lines() {
        if line.starts_with("pub struct EktThinkArgs {") {
            in_struct = true;
            out.push(Vec::new());
        } else if line == "}" {
            in_struct = false;
        } else if let Some(rest) = line.strip_prefix("    pub ").filter(|_| in_struct) {
            out.last_mut().unwrap().push(rest.to_string());
        }
    }
    out.try_into()
        .expect("two definitions of EktThinkArgs in src/lib.rs")
}

/// `EktThinkArgs` is written out twice (cbindgen cannot make one field
/// conditional without leaving a stray `;` in the header). The two must
/// not drift: the 32-bit definition is the 64-bit one, field for field and
/// type for type, plus a `u32` pad after each pointer named in
/// `THINK_ARGS_32`.
#[test]
fn think_args_32_bit_definition_is_the_64_bit_one_plus_pads() {
    let [wide, narrow] = think_args_definitions();
    let pads: Vec<String> = THINK_ARGS_32
        .iter()
        .filter(|(f, _)| f.ends_with("_pad"))
        .map(|(f, _)| format!("{f}: u32,"))
        .collect();
    assert_eq!(pads.len(), 3);
    let mut want = Vec::new();
    for field in &wide {
        want.push(field.clone());
        let name = field.split(':').next().unwrap();
        if let Some(pad) = pads.iter().find(|p| p.starts_with(&format!("{name}_pad:"))) {
            want.push(pad.clone());
        }
    }
    assert_eq!(narrow, want);
}

/// The 32-bit layout the header asserts is the compiled one.
#[cfg(target_pointer_width = "32")]
#[test]
fn think_args_32_bit_layout_matches_the_header_checks() {
    assert_eq!(size_of::<EktThinkArgs>(), THINK_ARGS_32_SIZE);
    let got = [
        ("flags", offset_of!(EktThinkArgs, flags)),
        ("out_row_status", offset_of!(EktThinkArgs, out_row_status)),
        (
            "out_row_status_pad",
            offset_of!(EktThinkArgs, out_row_status_pad),
        ),
        ("out_modes", offset_of!(EktThinkArgs, out_modes)),
        ("out_modes_pad", offset_of!(EktThinkArgs, out_modes_pad)),
        (
            "target_features_extra",
            offset_of!(EktThinkArgs, target_features_extra),
        ),
        (
            "target_features_extra_pad",
            offset_of!(EktThinkArgs, target_features_extra_pad),
        ),
        ("reserved3", offset_of!(EktThinkArgs, reserved3)),
    ];
    assert_eq!(got.as_slice(), THINK_ARGS_32);
}
