//! The conformance suite runner: executes the language-neutral vectors in
//! `conformance/vectors` against any library that exports the Ekit C ABI
//! (`ekt_*`), either this engine linked in ([`Abi::linked`]) or another
//! implementation opened at run time ([`Abi::open`]).
//!
//! Everything goes through the C ABI, exactly as a game would call it: a
//! vector passes when the library returns the status, decision bits, report
//! counts and traces the reference engine wrote into the vector. Shared by
//! the CI runner (`tests/conformance.rs`) and the `certify` tool.

// The deprecated think calls are still part of the ABI and tested.
#![allow(deprecated)]
#![allow(dead_code)]

use std::ffi::{c_char, c_void, CString};
use std::path::{Path, PathBuf};

use ekit_core::{
    Candidate, CandidateRun, Decision, MemoryConfig, MemoryView, ModeState, NoiseEvent,
    NpcCandidates, PerceiveInput, PerceiveTarget, PerceptionBinding, ReplayReport, ResidentInfo,
    SearchWaypoint, Stimulus, ThinkReport, TraceEntry, MAX_PERCEIVE_TARGETS, NO_ID,
};

use super::json::{f32_hex, hex_bytes, hex_f32, Json};

/// Version of the suite (the vector format and the vector set). A vector
/// that changes meaning bumps the minor version; a format change bumps the
/// major version.
pub const SUITE_VERSION: &str = "2.8.0";
/// Name written into every manifest and report.
pub const SUITE_NAME: &str = "ekit-conformance";

/// Folder of the suite in this repository.
pub fn suite_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../conformance")
}

// ------------------------------------------------------------------ C ABI

type Handle = *mut c_void;

/// `EktTensorView`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct View {
    data: *const f32,
    len: usize,
}

type BrainLoad = unsafe extern "C" fn(*const u8, usize, *mut Handle) -> i32;
type BrainLoadFile = unsafe extern "C" fn(*const c_char, *mut Handle) -> i32;
type Destroy = unsafe extern "C" fn(Handle);
type AdapterLoadText = unsafe extern "C" fn(*const c_char, usize, Handle, *mut Handle) -> i32;
type ThinkerCreate = unsafe extern "C" fn(Handle, u32, u32, u32, *mut Handle) -> i32;
type ThinkCpu = unsafe extern "C" fn(
    Handle,
    Handle,
    u64,
    Handle,
    View,
    usize,
    *const NpcCandidates,
    u32,
    *mut Decision,
    *mut TraceEntry,
    usize,
    *mut ThinkReport,
) -> i32;
type ThinkLife = unsafe extern "C" fn(
    Handle,
    Handle,
    Handle,
    *const u32,
    u64,
    u64,
    Handle,
    View,
    usize,
    *const NpcCandidates,
    u32,
    *mut Decision,
    *mut TraceEntry,
    usize,
    *mut ThinkReport,
) -> i32;
/// `EktTargetFeaturesExtra`.
#[repr(C)]
struct TargetFeaturesExtraC {
    struct_size: u32,
    count: u32,
    row_features: *const f32,
    cand_features: *const f32,
    reserved: [u64; 4],
}

/// `EktThinkArgs` (the 1.0 args struct of `ekt_think`).
#[repr(C)]
struct ArgsC {
    struct_size: u32,
    batch_rows: u32,
    brain: Handle,
    adapter: Handle,
    inputs: View,
    row_stride: usize,
    npcs: *const NpcCandidates,
    out_decisions: *mut Decision,
    out_traces: *mut TraceEntry,
    max_traces_out: usize,
    out_report: *mut ThinkReport,
    state_version: u64,
    life: Handle,
    residents: *const u32,
    pulse: u64,
    input_format: u32,
    why_size: u32,
    fixed_inputs: *const c_void,
    fixed_input_len: usize,
    candidate_runs: *const CandidateRun,
    candidate_list: *const Candidate,
    candidate_count: usize,
    out_candidate: *mut u32,
    outcomes: *const u32,
    out_why: *mut c_void,
    flags: u64,
    out_row_status: *mut u32,
    #[cfg(target_pointer_width = "32")]
    out_row_status_pad: u32,
    out_modes: *mut c_void,
    #[cfg(target_pointer_width = "32")]
    out_modes_pad: u32,
    target_features_extra: *const TargetFeaturesExtraC,
    #[cfg(target_pointer_width = "32")]
    target_features_extra_pad: u32,
    reserved3: [u64; 4],
}
type Think = unsafe extern "C" fn(Handle, *const ArgsC) -> i32;
type LifeCreate = unsafe extern "C" fn(u32, *mut Handle) -> i32;
type LifePushEvent = unsafe extern "C" fn(Handle, u32, u32) -> i32;
type LifeInfo = unsafe extern "C" fn(Handle, u32, *mut ResidentInfo) -> i32;
type ReplayCreate = unsafe extern "C" fn(Handle, Handle, usize, u32, *mut Handle) -> i32;
type ReplayRecord = unsafe extern "C" fn(
    Handle,
    u64,
    View,
    usize,
    *const NpcCandidates,
    u32,
    *const Decision,
    *const Decision,
    *const ThinkReport,
) -> i32;
type ReplayWrite = unsafe extern "C" fn(Handle, *const c_char) -> i32;
type ReplayCheckFile = unsafe extern "C" fn(*const c_char, *mut ReplayReport) -> i32;
type AbiVersion = unsafe extern "C" fn() -> u32;
type ThinkerModes = unsafe extern "C" fn(Handle, *mut ModeState, u32, *mut u32) -> i32;
type ReplayRecordModes = unsafe extern "C" fn(
    Handle,
    u64,
    View,
    usize,
    *const NpcCandidates,
    u32,
    *const Decision,
    *const Decision,
    *const ThinkReport,
    *const ModeState,
) -> i32;
type DecisionsHash = unsafe extern "C" fn(*const Decision, u32, u64, *mut u64) -> i32;
type LifeHash = unsafe extern "C" fn(Handle, u64, *mut u64) -> i32;
type MemoryCreate = unsafe extern "C" fn(*const MemoryConfig, u32, *mut Handle) -> i32;
type MemoryPerceive =
    unsafe extern "C" fn(Handle, *const PerceiveInput, u32, *const NoiseEvent, u32) -> i32;
type MemoryView_ = unsafe extern "C" fn(Handle, u32, *mut MemoryView) -> i32;
type MemoryWriteFeatures = unsafe extern "C" fn(
    Handle,
    *const PerceptionBinding,
    *const u32,
    u32,
    *mut f32,
    usize,
    usize,
) -> i32;
type MemoryWriteTargetFeatures = unsafe extern "C" fn(
    Handle,
    *const PerceptionBinding,
    *const u32,
    u32,
    *mut NpcCandidates,
) -> i32;
type MemoryKnownTarget =
    unsafe extern "C" fn(Handle, u32, u32, *mut f32, *mut f32, *mut u32) -> i32;
type MemoryStimulus = unsafe extern "C" fn(Handle, u32, u32, *mut Stimulus, *mut u32) -> i32;
type MemoryMarkSearched = unsafe extern "C" fn(Handle, u32, *const f32) -> i32;
type MemoryProposeSearch =
    unsafe extern "C" fn(Handle, u32, *const SearchWaypoint, u32, *mut u32, u32, *mut u32) -> i32;
type MemoryResetRow = unsafe extern "C" fn(Handle, u32) -> i32;

/// The `ekt_*` entry points the suite calls.
#[derive(Clone, Copy)]
pub struct Abi {
    abi_version: AbiVersion,
    brain_load: BrainLoad,
    brain_load_file: BrainLoadFile,
    brain_destroy: Destroy,
    adapter_load_text: AdapterLoadText,
    adapter_destroy: Destroy,
    thinker_create: ThinkerCreate,
    thinker_destroy: Destroy,
    think_cpu: ThinkCpu,
    think_life: ThinkLife,
    think: Think,
    life_create: LifeCreate,
    life_destroy: Destroy,
    life_push_event: LifePushEvent,
    life_info: LifeInfo,
    replay_create: ReplayCreate,
    replay_destroy: Destroy,
    replay_record: ReplayRecord,
    replay_write: ReplayWrite,
    replay_check_file: ReplayCheckFile,
    thinker_modes: ThinkerModes,
    replay_record_modes: ReplayRecordModes,
    decisions_hash: DecisionsHash,
    life_hash: LifeHash,
    memory_create: MemoryCreate,
    memory_destroy: Destroy,
    memory_perceive: MemoryPerceive,
    memory_view: MemoryView_,
    memory_write_features: MemoryWriteFeatures,
    memory_write_target_features: MemoryWriteTargetFeatures,
    memory_known_target: MemoryKnownTarget,
    memory_stimulus: MemoryStimulus,
    memory_mark_searched: MemoryMarkSearched,
    memory_propose_search: MemoryProposeSearch,
    memory_reset_row: MemoryResetRow,
}

/// The symbols [`Abi::open`] looks up.
pub const SYMBOLS: [&str; 35] = [
    "ekt_abi_version",
    "ekt_brain_load",
    "ekt_brain_load_file",
    "ekt_brain_destroy",
    "ekt_adapter_load_text",
    "ekt_adapter_destroy",
    "ekt_thinker_create",
    "ekt_thinker_destroy",
    "ekt_thinker_think_cpu",
    "ekt_thinker_think_life",
    "ekt_life_create",
    "ekt_life_destroy",
    "ekt_life_push_event",
    "ekt_life_info",
    "ekt_replay_create",
    "ekt_replay_destroy",
    "ekt_replay_record",
    "ekt_replay_write",
    "ekt_replay_check_file",
    "ekt_thinker_modes",
    "ekt_replay_record_modes",
    "ekt_decisions_hash",
    "ekt_life_hash",
    "ekt_memory_create",
    "ekt_memory_destroy",
    "ekt_memory_perceive",
    "ekt_memory_view",
    "ekt_memory_write_features",
    "ekt_memory_write_target_features",
    "ekt_memory_known_target",
    "ekt_memory_stimulus",
    "ekt_memory_mark_searched",
    "ekt_memory_propose_search",
    "ekt_memory_reset_row",
    "ekt_think",
];

macro_rules! linked {
    ($f:path, $t:ty) => {
        // SAFETY: the `ekt` function has exactly this C signature, with its
        // `#[repr(C)]` structs spelled as the identical `ekit_core` ones and
        // `EktStatus` (a `#[repr(i32)]` enum) read as the `i32` it is.
        unsafe { std::mem::transmute::<*const (), $t>($f as *const ()) }
    };
}

impl Abi {
    /// This engine, linked in.
    pub fn linked() -> Abi {
        Abi {
            abi_version: linked!(ekt::ekt_abi_version, AbiVersion),
            brain_load: linked!(ekt::ekt_brain_load, BrainLoad),
            brain_load_file: linked!(ekt::ekt_brain_load_file, BrainLoadFile),
            brain_destroy: linked!(ekt::ekt_brain_destroy, Destroy),
            adapter_load_text: linked!(ekt::ekt_adapter_load_text, AdapterLoadText),
            adapter_destroy: linked!(ekt::ekt_adapter_destroy, Destroy),
            thinker_create: linked!(ekt::ekt_thinker_create, ThinkerCreate),
            thinker_destroy: linked!(ekt::ekt_thinker_destroy, Destroy),
            think_cpu: linked!(ekt::ekt_thinker_think_cpu, ThinkCpu),
            think_life: linked!(ekt::ekt_thinker_think_life, ThinkLife),
            think: linked!(ekt::ekt_think, Think),
            life_create: linked!(ekt::ekt_life_create, LifeCreate),
            life_destroy: linked!(ekt::ekt_life_destroy, Destroy),
            life_push_event: linked!(ekt::ekt_life_push_event, LifePushEvent),
            life_info: linked!(ekt::ekt_life_info, LifeInfo),
            replay_create: linked!(ekt::ekt_replay_create, ReplayCreate),
            replay_destroy: linked!(ekt::ekt_replay_destroy, Destroy),
            replay_record: linked!(ekt::ekt_replay_record, ReplayRecord),
            replay_write: linked!(ekt::ekt_replay_write, ReplayWrite),
            replay_check_file: linked!(ekt::ekt_replay_check_file, ReplayCheckFile),
            thinker_modes: linked!(ekt::ekt_thinker_modes, ThinkerModes),
            replay_record_modes: linked!(ekt::ekt_replay_record_modes, ReplayRecordModes),
            decisions_hash: linked!(ekt::ekt_decisions_hash, DecisionsHash),
            life_hash: linked!(ekt::ekt_life_hash, LifeHash),
            memory_create: linked!(ekt::ekt_memory_create, MemoryCreate),
            memory_destroy: linked!(ekt::ekt_memory_destroy, Destroy),
            memory_perceive: linked!(ekt::ekt_memory_perceive, MemoryPerceive),
            memory_view: linked!(ekt::ekt_memory_view, MemoryView_),
            memory_write_features: linked!(ekt::ekt_memory_write_features, MemoryWriteFeatures),
            memory_write_target_features: linked!(
                ekt::ekt_memory_write_target_features,
                MemoryWriteTargetFeatures
            ),
            memory_known_target: linked!(ekt::ekt_memory_known_target, MemoryKnownTarget),
            memory_stimulus: linked!(ekt::ekt_memory_stimulus, MemoryStimulus),
            memory_mark_searched: linked!(ekt::ekt_memory_mark_searched, MemoryMarkSearched),
            memory_propose_search: linked!(ekt::ekt_memory_propose_search, MemoryProposeSearch),
            memory_reset_row: linked!(ekt::ekt_memory_reset_row, MemoryResetRow),
        }
    }

    /// A C library opened at run time (`.so`, `.dylib` or `.dll`). Every
    /// symbol in [`SYMBOLS`] must be exported. The library stays loaded for
    /// the life of the process.
    pub fn open(path: &Path) -> Result<Abi, String> {
        let lib = dl::open(path)?;
        let mut syms = [std::ptr::null_mut::<c_void>(); SYMBOLS.len()];
        for (slot, name) in syms.iter_mut().zip(SYMBOLS) {
            *slot = dl::sym(lib, name)
                .ok_or_else(|| format!("{} does not export {name}", path.display()))?;
        }
        // SAFETY: each symbol is the `ekt_*` function of that name, whose C
        // signature (the Ekit C ABI 1 header) is the type it is read as.
        unsafe {
            use std::mem::transmute as t;
            Ok(Abi {
                abi_version: t::<*mut c_void, AbiVersion>(syms[0]),
                brain_load: t::<*mut c_void, BrainLoad>(syms[1]),
                brain_load_file: t::<*mut c_void, BrainLoadFile>(syms[2]),
                brain_destroy: t::<*mut c_void, Destroy>(syms[3]),
                adapter_load_text: t::<*mut c_void, AdapterLoadText>(syms[4]),
                adapter_destroy: t::<*mut c_void, Destroy>(syms[5]),
                thinker_create: t::<*mut c_void, ThinkerCreate>(syms[6]),
                thinker_destroy: t::<*mut c_void, Destroy>(syms[7]),
                think_cpu: t::<*mut c_void, ThinkCpu>(syms[8]),
                think_life: t::<*mut c_void, ThinkLife>(syms[9]),
                think: t::<*mut c_void, Think>(syms[34]),
                life_create: t::<*mut c_void, LifeCreate>(syms[10]),
                life_destroy: t::<*mut c_void, Destroy>(syms[11]),
                life_push_event: t::<*mut c_void, LifePushEvent>(syms[12]),
                life_info: t::<*mut c_void, LifeInfo>(syms[13]),
                replay_create: t::<*mut c_void, ReplayCreate>(syms[14]),
                replay_destroy: t::<*mut c_void, Destroy>(syms[15]),
                replay_record: t::<*mut c_void, ReplayRecord>(syms[16]),
                replay_write: t::<*mut c_void, ReplayWrite>(syms[17]),
                replay_check_file: t::<*mut c_void, ReplayCheckFile>(syms[18]),
                thinker_modes: t::<*mut c_void, ThinkerModes>(syms[19]),
                replay_record_modes: t::<*mut c_void, ReplayRecordModes>(syms[20]),
                decisions_hash: t::<*mut c_void, DecisionsHash>(syms[21]),
                life_hash: t::<*mut c_void, LifeHash>(syms[22]),
                memory_create: t::<*mut c_void, MemoryCreate>(syms[23]),
                memory_destroy: t::<*mut c_void, Destroy>(syms[24]),
                memory_perceive: t::<*mut c_void, MemoryPerceive>(syms[25]),
                memory_view: t::<*mut c_void, MemoryView_>(syms[26]),
                memory_write_features: t::<*mut c_void, MemoryWriteFeatures>(syms[27]),
                memory_write_target_features: t::<*mut c_void, MemoryWriteTargetFeatures>(syms[28]),
                memory_known_target: t::<*mut c_void, MemoryKnownTarget>(syms[29]),
                memory_stimulus: t::<*mut c_void, MemoryStimulus>(syms[30]),
                memory_mark_searched: t::<*mut c_void, MemoryMarkSearched>(syms[31]),
                memory_propose_search: t::<*mut c_void, MemoryProposeSearch>(syms[32]),
                memory_reset_row: t::<*mut c_void, MemoryResetRow>(syms[33]),
            })
        }
    }

    /// `ekt_abi_version()`.
    pub fn abi_version(&self) -> u32 {
        // SAFETY: no arguments.
        unsafe { (self.abi_version)() }
    }
}

#[cfg(unix)]
mod dl {
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::path::Path;

    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }
    const RTLD_NOW: c_int = 2;

    pub fn open(path: &Path) -> Result<*mut c_void, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: a valid NUL-terminated path.
        let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
        if h.is_null() {
            // SAFETY: dlerror returns NULL or a NUL-terminated string.
            let e = unsafe { dlerror() };
            let msg = if e.is_null() {
                "unknown error".to_owned()
            } else {
                // SAFETY: as above.
                unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
            };
            return Err(format!("cannot open {}: {msg}", path.display()));
        }
        Ok(h)
    }

    pub fn sym(h: *mut c_void, name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).ok()?;
        // SAFETY: a live handle from dlopen and a NUL-terminated name.
        let p = unsafe { dlsym(h, c.as_ptr()) };
        (!p.is_null()).then_some(p)
    }
}

#[cfg(windows)]
mod dl {
    use std::ffi::{c_char, c_void, CString};
    use std::path::Path;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    pub fn open(path: &Path) -> Result<*mut c_void, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: a valid NUL-terminated path.
        let h = unsafe { LoadLibraryA(c.as_ptr()) };
        if h.is_null() {
            return Err(format!("cannot open {}", path.display()));
        }
        Ok(h)
    }

    pub fn sym(h: *mut c_void, name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).ok()?;
        // SAFETY: a live module handle and a NUL-terminated name.
        let p = unsafe { GetProcAddress(h, c.as_ptr()) };
        (!p.is_null()).then_some(p)
    }
}

#[cfg(not(any(unix, windows)))]
mod dl {
    use std::ffi::c_void;
    use std::path::Path;
    pub fn open(path: &Path) -> Result<*mut c_void, String> {
        Err(format!(
            "cannot open {}: no loader on this target",
            path.display()
        ))
    }
    pub fn sym(_: *mut c_void, _: &str) -> Option<*mut c_void> {
        None
    }
}

// ------------------------------------------------------ vector encoding

/// `u32` as JSON.
fn ju(v: u32) -> Json {
    Json::from(v)
}

/// An array as JSON, trailing default elements dropped.
fn prefix<T: PartialEq + Copy>(a: &[T], default: T, f: impl Fn(T) -> Json) -> Json {
    let n = a.iter().rposition(|&x| x != default).map_or(0, |p| p + 1);
    Json::Arr(a[..n].iter().map(|&x| f(x)).collect())
}

/// One row's candidates, writing only the fields that differ from
/// `NpcCandidates::default()` (arrays as prefixes).
pub fn cand_json(c: &NpcCandidates) -> Json {
    let d = NpcCandidates::default();
    let mut j = Json::obj();
    let mut u = |k: &str, v: u32, dv: u32| {
        if v != dv {
            j.set(k, ju(v));
        }
    };
    u("npc_id", c.npc_id, d.npc_id);
    u("interrupt", c.interrupt, d.interrupt);
    u("trace_sample", c.trace_sample, d.trace_sample);
    u("goal_id", c.goal_id, d.goal_id);
    u("plan_step", c.plan_step, d.plan_step);
    u("goal_age_pulses", c.goal_age_pulses, d.goal_age_pulses);
    u("style_id", c.style_id, d.style_id);
    u("last_verb_id", c.last_verb_id, d.last_verb_id);
    u("target_mask", c.target_mask, d.target_mask);
    u("waypoint_mask", c.waypoint_mask, d.waypoint_mask);
    u("legal_count", c.legal_count, d.legal_count);
    u("verb_age_pulses", c.verb_age_pulses, d.verb_age_pulses);
    u("prev_verb_id", c.prev_verb_id, d.prev_verb_id);
    u("variety_seed", c.variety_seed, d.variety_seed);
    u("mode_id", c.mode_id, d.mode_id);
    u("mode_age_pulses", c.mode_age_pulses, d.mode_age_pulses);
    let arrays: [(&str, Json); 7] = [
        ("target_ids", prefix(&c.target_ids, 0, ju)),
        (
            "target_scores",
            prefix(&c.target_scores.map(f32::to_bits), 0, |b| {
                f32_hex(f32::from_bits(b))
            }),
        ),
        ("waypoint_ids", prefix(&c.waypoint_ids, 0, ju)),
        (
            "waypoint_costs",
            prefix(&c.waypoint_costs.map(f32::to_bits), 0, |b| {
                f32_hex(f32::from_bits(b))
            }),
        ),
        ("legal_verbs", prefix(&c.legal_verbs, NO_ID, ju)),
        (
            "target_features",
            prefix(&c.target_features.map(f32::to_bits), 0, |b| {
                f32_hex(f32::from_bits(b))
            }),
        ),
        ("reserved", prefix(&c.reserved2, 0, ju)),
    ];
    for (k, v) in arrays {
        if v.as_arr().is_some_and(|a| !a.is_empty()) {
            j.set(k, v);
        }
    }
    j
}

fn get_u32(j: &Json, k: &str, default: u32) -> Result<u32, String> {
    match j.get(k) {
        None => Ok(default),
        Some(v) => v.as_u32().ok_or_else(|| format!("'{k}' is not a u32")),
    }
}

fn fill_u32(j: &Json, k: &str, out: &mut [u32]) -> Result<(), String> {
    if let Some(a) = j.get(k) {
        let a = a.as_arr().ok_or_else(|| format!("'{k}' is not an array"))?;
        if a.len() > out.len() {
            return Err(format!("'{k}' has more than {} entries", out.len()));
        }
        for (o, v) in out.iter_mut().zip(a) {
            *o = v
                .as_u32()
                .ok_or_else(|| format!("'{k}' entry is not a u32"))?;
        }
    }
    Ok(())
}

fn fill_f32(j: &Json, k: &str, out: &mut [f32]) -> Result<(), String> {
    if let Some(a) = j.get(k) {
        let a = a.as_arr().ok_or_else(|| format!("'{k}' is not an array"))?;
        if a.len() > out.len() {
            return Err(format!("'{k}' has more than {} entries", out.len()));
        }
        for (o, v) in out.iter_mut().zip(a) {
            *o = hex_f32(v)?;
        }
    }
    Ok(())
}

/// Inverse of [`cand_json`].
pub fn json_cand(j: &Json) -> Result<NpcCandidates, String> {
    let d = NpcCandidates::default();
    let mut c = NpcCandidates {
        npc_id: get_u32(j, "npc_id", d.npc_id)?,
        interrupt: get_u32(j, "interrupt", d.interrupt)?,
        trace_sample: get_u32(j, "trace_sample", d.trace_sample)?,
        goal_id: get_u32(j, "goal_id", d.goal_id)?,
        plan_step: get_u32(j, "plan_step", d.plan_step)?,
        goal_age_pulses: get_u32(j, "goal_age_pulses", d.goal_age_pulses)?,
        style_id: get_u32(j, "style_id", d.style_id)?,
        last_verb_id: get_u32(j, "last_verb_id", d.last_verb_id)?,
        target_mask: get_u32(j, "target_mask", d.target_mask)?,
        waypoint_mask: get_u32(j, "waypoint_mask", d.waypoint_mask)?,
        legal_count: get_u32(j, "legal_count", d.legal_count)?,
        verb_age_pulses: get_u32(j, "verb_age_pulses", d.verb_age_pulses)?,
        prev_verb_id: get_u32(j, "prev_verb_id", d.prev_verb_id)?,
        variety_seed: get_u32(j, "variety_seed", d.variety_seed)?,
        mode_id: get_u32(j, "mode_id", d.mode_id)?,
        mode_age_pulses: get_u32(j, "mode_age_pulses", d.mode_age_pulses)?,
        ..d
    };
    fill_u32(j, "target_ids", &mut c.target_ids)?;
    fill_f32(j, "target_scores", &mut c.target_scores)?;
    fill_u32(j, "waypoint_ids", &mut c.waypoint_ids)?;
    fill_f32(j, "waypoint_costs", &mut c.waypoint_costs)?;
    fill_u32(j, "legal_verbs", &mut c.legal_verbs)?;
    fill_f32(j, "target_features", &mut c.target_features)?;
    fill_u32(j, "reserved", &mut c.reserved2)?;
    Ok(c)
}

/// A decision as JSON.
pub fn dec_json(d: &Decision) -> Json {
    Json::obj()
        .with("verb_id", d.verb_id)
        .with("action_id", d.action_id)
        .with("target_id", d.target_id)
        .with("waypoint_id", d.waypoint_id)
        .with("score", f32_hex(d.score))
}

/// Inverse of [`dec_json`].
pub fn json_dec(j: &Json) -> Result<Decision, String> {
    Ok(Decision {
        verb_id: get_u32(j, "verb_id", NO_ID)?,
        action_id: get_u32(j, "action_id", NO_ID)?,
        target_id: get_u32(j, "target_id", NO_ID)?,
        waypoint_id: get_u32(j, "waypoint_id", NO_ID)?,
        score: match j.get("score") {
            None => 0.0,
            Some(s) => hex_f32(s)?,
        },
    })
}

/// A trace record as JSON (the reserved tail is not written).
pub fn trace_json(t: &TraceEntry) -> Json {
    Json::obj()
        .with("npc_id", t.npc_id)
        .with("goal_id", t.goal_id)
        .with("plan_step", t.plan_step)
        .with("action_id", t.action_id)
        .with("target_id", t.target_id)
        .with("waypoint_id", t.waypoint_id)
        .with("score", f32_hex(t.score))
        .with("top_feature_id", t.top_feature_id)
        .with("reason", t.reason)
        .with("goal_age_pulses", t.goal_age_pulses)
        .with("style_id", t.style_id)
        .with("mode_id", t.mode_id)
        .with("mode_from_id", t.mode_from_id)
        .with("mode_transition", t.mode_transition)
}

/// The report fields a vector fixes (not the measured time).
pub fn report_json(r: &ThinkReport) -> Json {
    Json::obj()
        .with("rows_processed", r.rows_processed)
        .with("rows_failed", r.rows_failed)
        .with("rows_no_legal", r.rows_no_legal)
        .with("trace_count", r.trace_count)
        .with("used_gpu", r.used_gpu)
        .with("state_version", r.state_version)
}

/// A resident's life state as JSON (`ekt_life_info`).
pub fn info_json(i: &ResidentInfo) -> Json {
    Json::obj()
        .with("goal_id", i.goal_id)
        .with("goal_target_id", i.goal_target_id)
        .with("plan", Json::Arr(i.plan.iter().map(|&p| ju(p)).collect()))
        .with("plan_step", i.plan_step)
        .with("interrupted", i.interrupted)
        .with("progress", f32_hex(i.progress))
        .with("pulses_on_goal", i.pulses_on_goal)
        .with("deadline_pulse", i.deadline_pulse)
        .with(
            "memory",
            Json::Arr(i.memory.iter().map(|&m| ju(m)).collect()),
        )
        .with("memory_len", i.memory_len)
}

/// The `ekt_replay_check_file` report fields a vector fixes (not the time).
pub fn replay_report_json(r: &ReplayReport) -> Json {
    Json::obj()
        .with("records", r.records)
        .with("rows", r.rows)
        .with("mismatched_records", r.mismatched_records)
        .with("first_mismatch_record", r.first_mismatch_record)
        .with("first_mismatch_row", r.first_mismatch_row)
        .with("first_mismatch_kind", r.first_mismatch_kind)
        .with("dropped_before", r.dropped_before)
}

/// A row's mode after a call (`ekt_thinker_modes`; the reserved tail is
/// not written).
pub fn mode_json(m: &ModeState) -> Json {
    Json::obj()
        .with("mode_id", m.mode_id)
        .with("mode_age_pulses", m.mode_age_pulses)
        .with("from_mode_id", m.from_mode_id)
        .with("transition", m.transition)
}

/// Inverse of [`mode_json`].
pub fn json_mode(j: &Json) -> Result<ModeState, String> {
    Ok(ModeState {
        mode_id: get_u32(j, "mode_id", 0)?,
        mode_age_pulses: get_u32(j, "mode_age_pulses", 0)?,
        from_mode_id: get_u32(j, "from_mode_id", 0)?,
        transition: get_u32(j, "transition", 0)?,
        reserved_tail: [0; 4],
    })
}

/// A `u64` as a JSON string `"0x0123456789abcdef"` (exact in every JSON
/// reader; hashes and seeds use it).
pub fn u64_hex(v: u64) -> Json {
    Json::Str(format!("{v:#018x}"))
}

/// Inverse of [`u64_hex`].
pub fn hex_u64(j: &Json) -> Result<u64, String> {
    let s = j.as_str().ok_or("expected a 0x-prefixed u64 string")?;
    u64::from_str_radix(s.trim_start_matches("0x"), 16).map_err(|e| format!("bad u64 '{s}': {e}"))
}

fn f3_json(v: [f32; 3]) -> Json {
    Json::Arr(v.iter().map(|&x| f32_hex(x)).collect())
}

fn json_f3(j: Option<&Json>, k: &str) -> Result<[f32; 3], String> {
    let a = j
        .and_then(Json::as_arr)
        .ok_or_else(|| format!("'{k}' is not an array of 3"))?;
    if a.len() != 3 {
        return Err(format!("'{k}' is not an array of 3"));
    }
    Ok([hex_f32(&a[0])?, hex_f32(&a[1])?, hex_f32(&a[2])?])
}

fn get_f32(j: &Json, k: &str) -> Result<f32, String> {
    hex_f32(j.get(k).ok_or_else(|| format!("'{k}' missing"))?)
}

fn need_u32(j: &Json, k: &str) -> Result<u32, String> {
    j.get(k)
        .and_then(Json::as_u32)
        .ok_or_else(|| format!("'{k}' missing"))
}

/// The memory table's tuning (`EktMemoryConfig`), every field written.
pub fn memory_config_json(c: &MemoryConfig) -> Json {
    let mut j = Json::obj();
    for (k, v) in [
        ("vision_range", c.vision_range),
        ("vision_near", c.vision_near),
        ("vision_cos_fov", c.vision_cos_fov),
        ("vision_cos_peripheral", c.vision_cos_peripheral),
        ("peripheral_weight", c.peripheral_weight),
        ("light_floor", c.light_floor),
        ("seen_threshold", c.seen_threshold),
        ("hearing_weight", c.hearing_weight),
        ("hearing_threshold", c.hearing_threshold),
        ("suspicion_rise", c.suspicion_rise),
        ("suspicion_decay", c.suspicion_decay),
        ("familiarity_rise", c.familiarity_rise),
        ("familiarity_decay", c.familiarity_decay),
        ("threat_sight", c.threat_sight),
        ("threat_damage", c.threat_damage),
        ("threat_decay", c.threat_decay),
        ("search_cell", c.search_cell),
        ("search_decay", c.search_decay),
        ("search_radius", c.search_radius),
        ("search_full", c.search_full),
        ("search_skip", c.search_skip),
    ] {
        j.set(k, f32_hex(v));
    }
    j.with("max_age", c.max_age)
}

/// Inverse of [`memory_config_json`] (every field required).
pub fn json_memory_config(j: &Json) -> Result<MemoryConfig, String> {
    Ok(MemoryConfig {
        vision_range: get_f32(j, "vision_range")?,
        vision_near: get_f32(j, "vision_near")?,
        vision_cos_fov: get_f32(j, "vision_cos_fov")?,
        vision_cos_peripheral: get_f32(j, "vision_cos_peripheral")?,
        peripheral_weight: get_f32(j, "peripheral_weight")?,
        light_floor: get_f32(j, "light_floor")?,
        seen_threshold: get_f32(j, "seen_threshold")?,
        hearing_weight: get_f32(j, "hearing_weight")?,
        hearing_threshold: get_f32(j, "hearing_threshold")?,
        suspicion_rise: get_f32(j, "suspicion_rise")?,
        suspicion_decay: get_f32(j, "suspicion_decay")?,
        familiarity_rise: get_f32(j, "familiarity_rise")?,
        familiarity_decay: get_f32(j, "familiarity_decay")?,
        threat_sight: get_f32(j, "threat_sight")?,
        threat_damage: get_f32(j, "threat_damage")?,
        threat_decay: get_f32(j, "threat_decay")?,
        search_cell: get_f32(j, "search_cell")?,
        search_decay: get_f32(j, "search_decay")?,
        search_radius: get_f32(j, "search_radius")?,
        search_full: get_f32(j, "search_full")?,
        search_skip: get_f32(j, "search_skip")?,
        max_age: need_u32(j, "max_age")?,
        reserved: [0; 10],
    })
}

/// One perceive input (`EktPerceiveInput`): the `target_count` used
/// targets are written in full; the unused slots keep their defaults.
pub fn perceive_input_json(i: &PerceiveInput) -> Json {
    let n = (i.target_count as usize).min(MAX_PERCEIVE_TARGETS);
    Json::obj()
        .with("row", i.row)
        .with("flags", i.flags)
        .with("pos", f3_json(i.pos))
        .with("facing", f3_json(i.facing))
        .with("hearing", f32_hex(i.hearing))
        .with("damage", f32_hex(i.damage))
        .with("damage_from", i.damage_from)
        .with("target_count", i.target_count)
        .with(
            "targets",
            Json::Arr(
                i.targets[..n]
                    .iter()
                    .map(|t| {
                        Json::obj()
                            .with("target_id", t.target_id)
                            .with("hostile", t.hostile)
                            .with("occluded", t.occluded)
                            .with("pos", f3_json(t.pos))
                            .with("light", f32_hex(t.light))
                            .with("cover", f32_hex(t.cover))
                    })
                    .collect(),
            ),
        )
}

/// Inverse of [`perceive_input_json`].
pub fn json_perceive_input(j: &Json) -> Result<PerceiveInput, String> {
    let mut i = PerceiveInput {
        row: need_u32(j, "row")?,
        flags: need_u32(j, "flags")?,
        pos: json_f3(j.get("pos"), "pos")?,
        facing: json_f3(j.get("facing"), "facing")?,
        hearing: get_f32(j, "hearing")?,
        damage: get_f32(j, "damage")?,
        damage_from: need_u32(j, "damage_from")?,
        target_count: need_u32(j, "target_count")?,
        ..PerceiveInput::default()
    };
    let ts = j.get("targets").and_then(Json::as_arr).unwrap_or(&[]);
    if ts.len() > MAX_PERCEIVE_TARGETS {
        return Err("more than 4 targets".into());
    }
    for (slot, t) in i.targets.iter_mut().zip(ts) {
        *slot = PerceiveTarget {
            target_id: need_u32(t, "target_id")?,
            hostile: need_u32(t, "hostile")?,
            occluded: need_u32(t, "occluded")?,
            pos: json_f3(t.get("pos"), "pos")?,
            light: get_f32(t, "light")?,
            cover: get_f32(t, "cover")?,
            reserved: [0; 2],
        };
    }
    Ok(i)
}

/// One noise (`EktNoiseEvent`).
pub fn noise_json(n: &NoiseEvent) -> Json {
    Json::obj()
        .with("pos", f3_json(n.pos))
        .with("loudness", f32_hex(n.loudness))
        .with("radius", f32_hex(n.radius))
        .with("source_id", n.source_id)
}

/// Inverse of [`noise_json`].
pub fn json_noise(j: &Json) -> Result<NoiseEvent, String> {
    Ok(NoiseEvent {
        pos: json_f3(j.get("pos"), "pos")?,
        loudness: get_f32(j, "loudness")?,
        radius: get_f32(j, "radius")?,
        source_id: need_u32(j, "source_id")?,
        reserved: [0; 2],
    })
}

/// A memory row's summary (`EktMemoryView`; the reserved tail is not
/// written).
pub fn memory_view_json(v: &MemoryView) -> Json {
    Json::obj()
        .with(
            "outputs",
            Json::Arr(v.outputs.iter().map(|&x| f32_hex(x)).collect()),
        )
        .with("last_known", f3_json(v.last_known))
        .with("has_last_known", v.has_last_known)
        .with("last_target_id", v.last_target_id)
        .with("last_kind", v.last_kind)
        .with("pulses", v.pulses)
        .with("stimulus_count", v.stimulus_count)
        .with("searched_count", v.searched_count)
        .with("known_count", v.known_count)
}

/// A perception binding (`EktPerceptionBinding`).
pub fn binding_json(b: &PerceptionBinding) -> Json {
    Json::obj()
        .with(
            "columns",
            Json::Arr(b.columns.iter().map(|&c| Json::from(c)).collect()),
        )
        .with("familiarity_slot", b.familiarity_slot)
        .with("threat_slot", b.threat_slot)
}

/// Inverse of [`binding_json`].
pub fn json_binding(j: &Json) -> Result<PerceptionBinding, String> {
    let mut b = PerceptionBinding {
        familiarity_slot: need_u32(j, "familiarity_slot")?,
        threat_slot: need_u32(j, "threat_slot")?,
        ..PerceptionBinding::default()
    };
    fill_u32(j, "columns", &mut b.columns)?;
    Ok(b)
}

/// A remembered stimulus (`EktStimulus`; reserved not written).
pub fn stimulus_json(s: &Stimulus) -> Json {
    Json::obj()
        .with("kind", s.kind)
        .with("source_id", s.source_id)
        .with("pos", f3_json(s.pos))
        .with("strength", f32_hex(s.strength))
        .with("age_pulses", s.age_pulses)
}

/// A search waypoint (`EktSearchWaypoint`).
pub fn waypoint_json(w: &SearchWaypoint) -> Json {
    Json::obj().with("id", w.id).with("pos", f3_json(w.pos))
}

/// Inverse of [`waypoint_json`].
pub fn json_waypoint(j: &Json) -> Result<SearchWaypoint, String> {
    Ok(SearchWaypoint {
        id: need_u32(j, "id")?,
        pos: json_f3(j.get("pos"), "pos")?,
        reserved: [0; 4],
    })
}

/// Floats as bit strings.
pub fn floats_json(v: &[f32]) -> Json {
    Json::Arr(v.iter().map(|&x| f32_hex(x)).collect())
}

fn json_floats(j: Option<&Json>) -> Result<Vec<f32>, String> {
    match j {
        None => Ok(Vec::new()),
        Some(a) => a
            .as_arr()
            .ok_or("'rows' is not an array")?
            .iter()
            .map(hex_f32)
            .collect(),
    }
}

// --------------------------------------------------------------- running

/// The outcome of one vector.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    /// Every expectation held.
    Pass,
    /// The first expectation that did not, in a plain sentence.
    Fail(String),
    /// Not reachable through the C ABI (reference-only vectors), with why.
    Skip(String),
}

/// Options of one run.
#[derive(Clone, Copy, Debug)]
pub struct RunOptions {
    /// `threads` passed to `ekt_thinker_create` (1 = the calling thread).
    pub threads: u32,
    /// Decide each call's rows one at a time instead of as one batch (a
    /// desync check: rows are independent).
    pub row_by_row: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            threads: 1,
            row_by_row: false,
        }
    }
}

/// Kinds with no C entry point: `exp`, `curve` and `brain_binary` are
/// checked against the reference engine's own API.
pub const REFERENCE_ONLY: [&str; 3] = ["exp", "curve", "brain_binary"];

struct Owned {
    abi: Abi,
    brain: Handle,
    adapter: Handle,
    thinker: Handle,
    life: Handle,
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: each handle is NULL or live and owned here; destroy
        // accepts NULL.
        unsafe {
            (self.abi.thinker_destroy)(self.thinker);
            (self.abi.life_destroy)(self.life);
            (self.abi.adapter_destroy)(self.adapter);
            (self.abi.brain_destroy)(self.brain);
        }
    }
}

static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A fresh scratch folder for one vector's files.
pub fn scratch_dir(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("ekit-conformance-{}-{tag}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let _ = std::fs::create_dir_all(&d);
    d
}

fn cpath(p: &Path) -> Result<CString, String> {
    CString::new(p.to_string_lossy().as_bytes()).map_err(|e| e.to_string())
}

/// Load the vector's brain: `{"text": ...}`, `{"binary_hex": ...}` or
/// `{"files": {name: text}, "main": name}` (written to a scratch folder and
/// loaded from disk, for `include`). Returns the status and the handle.
fn load_brain(abi: &Abi, b: &Json) -> Result<(i32, Handle), String> {
    let mut h: Handle = std::ptr::null_mut();
    let st = if let Some(t) = b.get("text").and_then(Json::as_str) {
        // SAFETY: valid buffer and out pointer.
        unsafe { (abi.brain_load)(t.as_ptr(), t.len(), &mut h) }
    } else if let Some(x) = b.get("binary_hex").and_then(Json::as_str) {
        let bytes = hex_bytes(x)?;
        // SAFETY: as above.
        unsafe { (abi.brain_load)(bytes.as_ptr(), bytes.len(), &mut h) }
    } else if let Some(files) = b.get("files").and_then(Json::as_obj) {
        let dir = scratch_dir("brain");
        for (name, text) in files {
            let p = dir.join(name);
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            std::fs::write(&p, text.as_str().ok_or("brain file is not text")?)
                .map_err(|e| e.to_string())?;
        }
        let main = b
            .get("main")
            .and_then(Json::as_str)
            .ok_or("brain 'files' needs 'main'")?;
        let c = cpath(&dir.join(main))?;
        // SAFETY: NUL-terminated path and out pointer.
        let st = unsafe { (abi.brain_load_file)(c.as_ptr(), &mut h) };
        let _ = std::fs::remove_dir_all(&dir);
        st
    } else {
        return Err("brain needs 'text', 'binary_hex' or 'files'".into());
    };
    Ok((st, h))
}

fn load_adapter(abi: &Abi, brain: Handle, text: &str) -> (i32, Handle) {
    let mut h: Handle = std::ptr::null_mut();
    // SAFETY: valid buffer, live brain, out pointer.
    let st = unsafe { (abi.adapter_load_text)(text.as_ptr().cast(), text.len(), brain, &mut h) };
    (st, h)
}

fn expect_u32(e: &Json, k: &str) -> Result<u32, String> {
    e.get(k)
        .and_then(Json::as_u32)
        .ok_or_else(|| format!("expectation '{k}' missing"))
}

/// Run one vector. `dir` is the folder of the vector file (replay files are
/// relative to it).
pub fn run_vector(abi: &Abi, v: &Json, dir: &Path, opt: RunOptions) -> Outcome {
    match run_inner(abi, v, dir, opt) {
        Ok(o) => o,
        Err(e) => Outcome::Fail(e),
    }
}

fn run_inner(abi: &Abi, v: &Json, dir: &Path, opt: RunOptions) -> Result<Outcome, String> {
    let kind = v.get("kind").and_then(Json::as_str).ok_or("no 'kind'")?;
    if REFERENCE_ONLY.contains(&kind) {
        return Ok(Outcome::Skip(
            "reference-only (no C entry point; check with the reference engine's own API)".into(),
        ));
    }
    if kind == "replay" {
        return run_replay(abi, v, dir);
    }
    if kind == "hash" {
        return run_hash(abi, v);
    }
    if kind == "perception" {
        return run_perception(abi, v);
    }
    let brain = v.get("brain").ok_or("no 'brain'")?;
    let (st, bh) = load_brain(abi, brain)?;
    let mut own = Owned {
        abi: *abi,
        brain: bh,
        adapter: std::ptr::null_mut(),
        thinker: std::ptr::null_mut(),
        life: std::ptr::null_mut(),
    };
    let expect = v.get("expect");
    if kind == "brain_reject" {
        let want = expect.map_or(Ok(2), |e| expect_u32(e, "status"))? as i32;
        return Ok(if st == want {
            Outcome::Pass
        } else {
            Outcome::Fail(format!(
                "brain load returned status {st}, expected {want} (refused)"
            ))
        });
    }
    if st != 0 {
        return Ok(Outcome::Fail(format!(
            "brain load returned status {st}, expected 0"
        )));
    }
    if let Some(text) = v.get("adapter").and_then(Json::as_str) {
        let (ast, ah) = load_adapter(abi, own.brain, text);
        own.adapter = ah;
        if kind == "adapter_reject" {
            let want = expect.map_or(Ok(2), |e| expect_u32(e, "status"))? as i32;
            return Ok(if ast == want {
                Outcome::Pass
            } else {
                Outcome::Fail(format!(
                    "adapter load returned status {ast}, expected {want} (refused)"
                ))
            });
        }
        if ast != 0 {
            return Ok(Outcome::Fail(format!(
                "adapter load returned status {ast}, expected 0"
            )));
        }
    }
    let max_batch = v
        .get("max_batch")
        .and_then(Json::as_u32)
        .ok_or("no 'max_batch'")?;
    // SAFETY: live brain and out pointer.
    let st = unsafe {
        (abi.thinker_create)(
            own.brain,
            max_batch,
            max_batch,
            opt.threads,
            &mut own.thinker,
        )
    };
    if st != 0 {
        return Ok(Outcome::Fail(format!("ekt_thinker_create returned {st}")));
    }
    match kind {
        "think" => {
            let calls = v.get("calls").and_then(Json::as_arr).ok_or("no 'calls'")?;
            for (ci, call) in calls.iter().enumerate() {
                if let Some(f) = run_call(&own, call, None, opt)? {
                    return Ok(Outcome::Fail(format!("call {ci}: {f}")));
                }
            }
            Ok(Outcome::Pass)
        }
        "life" => {
            let n = v
                .get("max_residents")
                .and_then(Json::as_u32)
                .ok_or("no 'max_residents'")?;
            // SAFETY: out pointer.
            let st = unsafe { (abi.life_create)(n, &mut own.life) };
            if st != 0 {
                return Ok(Outcome::Fail(format!("ekt_life_create returned {st}")));
            }
            let steps = v.get("steps").and_then(Json::as_arr).ok_or("no 'steps'")?;
            for (si, step) in steps.iter().enumerate() {
                match step.get("op").and_then(Json::as_str) {
                    Some("event") => {
                        let r = expect_u32(step, "resident")?;
                        let e = expect_u32(step, "event")?;
                        // SAFETY: live life table.
                        let st = unsafe { (abi.life_push_event)(own.life, r, e) };
                        let want = get_u32(step, "status", 0)? as i32;
                        if st != want {
                            return Ok(Outcome::Fail(format!(
                                "step {si}: ekt_life_push_event returned {st}, expected {want}"
                            )));
                        }
                    }
                    Some("info") => {
                        let r = expect_u32(step, "resident")?;
                        let mut info = ResidentInfo::default();
                        // SAFETY: live life table, out pointer.
                        let st = unsafe { (abi.life_info)(own.life, r, &mut info) };
                        if st != 0 {
                            return Ok(Outcome::Fail(format!(
                                "step {si}: ekt_life_info returned {st}"
                            )));
                        }
                        let got = info_json(&info);
                        let want = step.get("expect").ok_or("no expect")?;
                        if &got != want {
                            return Ok(Outcome::Fail(format!(
                                "step {si}: resident {r} is {} expected {}",
                                got.compact(),
                                want.compact()
                            )));
                        }
                    }
                    Some("hash") => {
                        let seed = hex_u64(step.get("seed").ok_or("no seed")?)?;
                        let want = hex_u64(step.get("expect").ok_or("no expect")?)?;
                        let mut h = 0u64;
                        // SAFETY: live life table, out pointer.
                        let st = unsafe { (abi.life_hash)(own.life, seed, &mut h) };
                        if st != 0 || h != want {
                            return Ok(Outcome::Fail(format!(
                                "step {si}: ekt_life_hash returned {st} and {h:#018x}, expected {want:#018x}"
                            )));
                        }
                    }
                    Some("think") => {
                        let residents: Vec<u32> = step
                            .get("residents")
                            .and_then(Json::as_arr)
                            .ok_or("no 'residents'")?
                            .iter()
                            .map(|r| r.as_u32().ok_or("bad resident"))
                            .collect::<Result<_, _>>()?;
                        let pulse = step.get("pulse").and_then(Json::as_u64).ok_or("no pulse")?;
                        if let Some(f) = run_call(&own, step, Some((&residents, pulse)), opt)? {
                            return Ok(Outcome::Fail(format!("step {si}: {f}")));
                        }
                    }
                    _ => return Err(format!("step {si}: unknown op")),
                }
            }
            Ok(Outcome::Pass)
        }
        other => Err(format!("unknown kind '{other}'")),
    }
}

/// The `ekt_think` options of a call.
struct ArgsExt {
    input_format: u32,
    q16: Vec<i32>,
    q48: Vec<i64>,
    runs: Option<(Vec<CandidateRun>, Vec<Candidate>)>,
    outcomes: Option<Vec<u32>>,
    target_features_extra: Option<(usize, Vec<f32>, Vec<f32>)>,
}

/// A call's `ekt_think` options, or `None` for a call without any.
fn json_args_ext(call: &Json) -> Result<Option<ArgsExt>, String> {
    let fmt = get_u32(call, "input_format", 0)?;
    if fmt == 0
        && call.get("candidate_runs").is_none()
        && call.get("outcomes").is_none()
        && call.get("target_features_extra").is_none()
    {
        return Ok(None);
    }
    let u32s = |k: &str| -> Result<Vec<u32>, String> {
        call.get(k)
            .and_then(Json::as_arr)
            .ok_or(format!("'{k}' is not an array"))?
            .iter()
            .map(|v| v.as_u32().ok_or(format!("bad '{k}' entry")))
            .collect()
    };
    let fixed: Vec<i64> = match call.get("fixed_rows") {
        None => Vec::new(),
        Some(a) => a
            .as_arr()
            .ok_or("'fixed_rows' is not an array")?
            .iter()
            .map(|v| {
                v.as_int()
                    .and_then(|i| i64::try_from(i).ok())
                    .ok_or_else(|| "bad 'fixed_rows' entry".to_owned())
            })
            .collect::<Result<_, _>>()?,
    };
    let q16 = if fmt == 1 {
        fixed
            .iter()
            .map(|&v| i32::try_from(v).map_err(|_| "Q16.16 value out of range".to_owned()))
            .collect::<Result<_, _>>()?
    } else {
        Vec::new()
    };
    let runs = match call.get("candidate_runs") {
        None => None,
        Some(r) => {
            let runs = r
                .as_arr()
                .ok_or("'candidate_runs' is not an array")?
                .iter()
                .map(|j| {
                    Ok(CandidateRun {
                        first: get_u32(j, "first", 0)?,
                        count: get_u32(j, "count", 0)?,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            let list = call
                .get("candidate_list")
                .and_then(Json::as_arr)
                .ok_or("no 'candidate_list'")?
                .iter()
                .map(|j| {
                    let mut features = [0.0f32; 4];
                    fill_f32(j, "features", &mut features)?;
                    Ok(Candidate {
                        id: get_u32(j, "id", 0)?,
                        action_id: get_u32(j, "action_id", NO_ID)?,
                        score: hex_f32(j.get("score").ok_or("no 'score'")?)?,
                        features,
                        token_slot_id: 0,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            Some((runs, list))
        }
    };
    let outcomes = match call.get("outcomes") {
        None => None,
        Some(_) => Some(u32s("outcomes")?),
    };
    let target_features_extra = match call.get("target_features_extra") {
        None => None,
        Some(tx) => {
            let count = get_u32(tx, "count", 0)? as usize;
            let row_features = match tx.get("row_features") {
                None => Vec::new(),
                Some(v) => json_floats(Some(v))?,
            };
            let cand_features = match tx.get("cand_features") {
                None => Vec::new(),
                Some(v) => json_floats(Some(v))?,
            };
            Some((count, row_features, cand_features))
        }
    };
    Ok(Some(ArgsExt {
        input_format: fmt,
        q48: if fmt == 2 { fixed } else { Vec::new() },
        q16,
        runs,
        outcomes,
        target_features_extra,
    }))
}

/// `EKT_STATUS_SHAPE_MISMATCH`.
const STATUS_SHAPE_MISMATCH: i32 = 3;

/// One think call: `None` when everything matched, else what did not.
fn run_call(
    own: &Owned,
    call: &Json,
    life: Option<(&[u32], u64)>,
    opt: RunOptions,
) -> Result<Option<String>, String> {
    let sv = call
        .get("state_version")
        .and_then(Json::as_u64)
        .ok_or("no state_version")?;
    let stride = call
        .get("row_stride")
        .and_then(Json::as_u64)
        .ok_or("no row_stride")? as usize;
    let rows = json_floats(call.get("rows"))?;
    let cands: Vec<NpcCandidates> = call
        .get("candidates")
        .and_then(Json::as_arr)
        .ok_or("no candidates")?
        .iter()
        .map(json_cand)
        .collect::<Result<_, _>>()?;
    let before: Vec<Decision> = call
        .get("before")
        .and_then(Json::as_arr)
        .ok_or("no before")?
        .iter()
        .map(json_dec)
        .collect::<Result<_, _>>()?;
    let e = call.get("expect").ok_or("no expect")?;
    let want_status = get_u32(e, "status", 0)? as i32;
    let n = cands.len();
    if before.len() != n {
        return Err("before and candidates differ in length".into());
    }
    // The options of `ekt_think` (suite 2.3): such a call goes through it.
    let x = json_args_ext(call)?;
    // `ekt_think` takes exactly `batch_rows` rows of input. A vector whose
    // buffer is another length shows what the engine does with one (it
    // fails the rows the buffer misses); the C call refuses to guess, so
    // through C that refusal is what is checked, and nothing else of the
    // call.
    let given = x.as_ref().map(|x| match x.input_format {
        1 => x.q16.len(),
        2 => x.q48.len(),
        _ => rows.len(),
    });
    let want_status = if given.is_some_and(|len| len != n * stride) {
        STATUS_SHAPE_MISMATCH
    } else {
        want_status
    };
    // Row-by-row only for whole, successful calls of independent rows.
    let split = opt.row_by_row && want_status == 0 && life.is_none() && n > 1 && x.is_none();
    let mut cand_index = vec![0u32; n];
    let want_modes = e.get("modes").and_then(Json::as_arr);
    let mut modes: Vec<ModeState> = Vec::new();
    let read_modes = |rows: usize, into: &mut Vec<ModeState>| -> Result<(), String> {
        let mut m = vec![ModeState::default(); rows];
        let mut count = 0u32;
        // SAFETY: live thinker; `m` valid for `rows` writes.
        let st = unsafe {
            (own.abi.thinker_modes)(own.thinker, m.as_mut_ptr(), rows as u32, &mut count)
        };
        if st != 0 || count as usize != rows {
            return Err(format!(
                "ekt_thinker_modes returned {st} with {count} rows, expected {rows}"
            ));
        }
        into.extend_from_slice(&m);
        Ok(())
    };
    let mut dec = before.clone();
    let mut traces: Vec<TraceEntry> = Vec::new();
    let mut rep = ThinkReport::default();
    let mut think = |r0: usize,
                     r1: usize,
                     dec: &mut [Decision],
                     tr: &mut Vec<TraceEntry>,
                     rep: &mut ThinkReport|
     -> i32 {
        let per = stride;
        let (data, len) = if split {
            let lo = (r0 * per).min(rows.len());
            let hi = (r1 * per).min(rows.len());
            (rows[lo..hi].as_ptr(), hi - lo)
        } else {
            (rows.as_ptr(), rows.len())
        };
        let view = View { data, len };
        let mut out = vec![TraceEntry::default(); r1 - r0];
        let mut one = ThinkReport::default();
        if let Some(x) = &x {
            // SAFETY: an all-zero EktThinkArgs is valid (NULL and 0).
            let mut a: ArgsC = unsafe { std::mem::zeroed() };
            a.struct_size = std::mem::size_of::<ArgsC>() as u32;
            a.batch_rows = (r1 - r0) as u32;
            a.brain = own.brain;
            a.adapter = own.adapter;
            a.inputs = view;
            a.row_stride = stride;
            a.npcs = cands[r0..r1].as_ptr();
            a.out_decisions = dec.as_mut_ptr();
            a.out_traces = out.as_mut_ptr();
            a.max_traces_out = out.len();
            a.out_report = &mut one;
            a.state_version = sv;
            if let Some((res, pulse)) = life {
                a.life = own.life;
                a.residents = res.as_ptr();
                a.pulse = pulse;
            }
            a.input_format = x.input_format;
            match x.input_format {
                1 => {
                    a.fixed_inputs = x.q16.as_ptr().cast();
                    a.fixed_input_len = x.q16.len();
                }
                2 => {
                    a.fixed_inputs = x.q48.as_ptr().cast();
                    a.fixed_input_len = x.q48.len();
                }
                _ => {}
            }
            if let Some((runs, list)) = &x.runs {
                a.candidate_runs = runs.as_ptr();
                a.candidate_list = list.as_ptr();
                a.candidate_count = list.len();
            }
            a.out_candidate = cand_index.as_mut_ptr();
            if let Some(o) = &x.outcomes {
                a.outcomes = o.as_ptr();
            }
            let _extra_keep: Option<TargetFeaturesExtraC> =
                x.target_features_extra
                    .as_ref()
                    .map(|(count, rf, cf)| TargetFeaturesExtraC {
                        struct_size: std::mem::size_of::<TargetFeaturesExtraC>() as u32,
                        count: *count as u32,
                        row_features: if rf.is_empty() {
                            std::ptr::null()
                        } else {
                            rf.as_ptr()
                        },
                        cand_features: if cf.is_empty() {
                            std::ptr::null()
                        } else {
                            cf.as_ptr()
                        },
                        reserved: [0; 4],
                    });
            if let Some(ex) = &_extra_keep {
                a.target_features_extra = ex;
            }
            // SAFETY: live handles; every buffer is valid for its count.
            let st = unsafe { (own.abi.think)(own.thinker, &a) };
            tr.extend_from_slice(&out[..(one.trace_count as usize).min(out.len())]);
            *rep = one;
            return st;
        }
        // SAFETY: live handles; every buffer is valid for `r1 - r0` rows.
        let st = unsafe {
            match life {
                None => (own.abi.think_cpu)(
                    own.thinker,
                    own.brain,
                    sv,
                    own.adapter,
                    view,
                    stride,
                    cands[r0..r1].as_ptr(),
                    (r1 - r0) as u32,
                    dec.as_mut_ptr(),
                    out.as_mut_ptr(),
                    out.len(),
                    &mut one,
                ),
                Some((res, pulse)) => (own.abi.think_life)(
                    own.thinker,
                    own.brain,
                    own.life,
                    res.as_ptr(),
                    pulse,
                    sv,
                    own.adapter,
                    view,
                    stride,
                    cands[r0..r1].as_ptr(),
                    (r1 - r0) as u32,
                    dec.as_mut_ptr(),
                    out.as_mut_ptr(),
                    out.len(),
                    &mut one,
                ),
            }
        };
        tr.extend_from_slice(&out[..(one.trace_count as usize).min(out.len())]);
        rep.rows_processed += one.rows_processed;
        rep.rows_failed += one.rows_failed;
        rep.rows_no_legal += one.rows_no_legal;
        rep.trace_count += one.trace_count;
        rep.used_gpu |= one.used_gpu;
        rep.state_version = one.state_version;
        st
    };
    if split {
        for r in 0..n {
            let st = think(r, r + 1, &mut dec[r..r + 1], &mut traces, &mut rep);
            if st != 0 {
                return Ok(Some(format!("row {r} alone returned status {st}")));
            }
            if want_modes.is_some() {
                if let Err(f) = read_modes(1, &mut modes) {
                    return Ok(Some(format!("row {r} alone: {f}")));
                }
            }
        }
    } else {
        let st = think(0, n, &mut dec, &mut traces, &mut rep);
        if st != want_status {
            return Ok(Some(format!("status {st}, expected {want_status}")));
        }
        if st != 0 {
            return Ok(None);
        }
        if want_modes.is_some() {
            if let Err(f) = read_modes(n, &mut modes) {
                return Ok(Some(f));
            }
        }
    }
    if let Some(wm) = want_modes {
        for (r, (g, w)) in modes.iter().zip(wm).enumerate() {
            if &mode_json(g) != w {
                return Ok(Some(format!(
                    "row {r}: mode {} expected {}",
                    mode_json(g).compact(),
                    w.compact()
                )));
            }
        }
    }
    let want_dec: Vec<Decision> = e
        .get("decisions")
        .and_then(Json::as_arr)
        .ok_or("no expected decisions")?
        .iter()
        .map(json_dec)
        .collect::<Result<_, _>>()?;
    for (r, (g, w)) in dec.iter().zip(&want_dec).enumerate() {
        if dec_json(g) != dec_json(w) {
            return Ok(Some(format!(
                "row {r}: decision {} expected {}",
                dec_json(g).compact(),
                dec_json(w).compact()
            )));
        }
    }
    if let Some(wi) = e.get("candidate_index").and_then(Json::as_arr) {
        for (r, (g, w)) in cand_index.iter().zip(wi).enumerate() {
            if w.as_u32() != Some(*g) {
                return Ok(Some(format!(
                    "row {r}: candidate index {g} expected {}",
                    w.compact()
                )));
            }
        }
    }
    if let Some(wr) = e.get("report") {
        let got = report_json(&rep);
        if &got != wr {
            return Ok(Some(format!(
                "report {} expected {}",
                got.compact(),
                wr.compact()
            )));
        }
    }
    if let Some(wt) = e.get("traces").and_then(Json::as_arr) {
        if traces.len() != wt.len() {
            return Ok(Some(format!(
                "{} trace records, expected {}",
                traces.len(),
                wt.len()
            )));
        }
        for (i, (g, w)) in traces.iter().zip(wt).enumerate() {
            if &trace_json(g) != w {
                return Ok(Some(format!(
                    "trace {i}: {} expected {}",
                    trace_json(g).compact(),
                    w.compact()
                )));
            }
        }
    }
    Ok(None)
}

/// `hash`: `ekt_decisions_hash` of each case's decisions and seed.
fn run_hash(abi: &Abi, v: &Json) -> Result<Outcome, String> {
    let cases = v.get("cases").and_then(Json::as_arr).ok_or("no 'cases'")?;
    for (i, c) in cases.iter().enumerate() {
        let dec: Vec<Decision> = c
            .get("decisions")
            .and_then(Json::as_arr)
            .ok_or("no decisions")?
            .iter()
            .map(json_dec)
            .collect::<Result<_, _>>()?;
        let seed = hex_u64(c.get("seed").ok_or("no seed")?)?;
        let want = hex_u64(c.get("expect").ok_or("no expect")?)?;
        let mut h = 0u64;
        // SAFETY: `dec` valid for its length; out pointer.
        let st = unsafe { (abi.decisions_hash)(dec.as_ptr(), dec.len() as u32, seed, &mut h) };
        if st != 0 || h != want {
            return Ok(Outcome::Fail(format!(
                "case {i}: ekt_decisions_hash returned {st} and {h:#018x}, expected {want:#018x}"
            )));
        }
    }
    Ok(Outcome::Pass)
}

/// `perception`: a memory table driven through `ekt_memory_*`.
fn run_perception(abi: &Abi, v: &Json) -> Result<Outcome, String> {
    let cfg = json_memory_config(v.get("config").ok_or("no 'config'")?)?;
    let rows = need_u32(v, "rows")?;
    let mut h: Handle = std::ptr::null_mut();
    // SAFETY: valid config and out pointer.
    let st = unsafe { (abi.memory_create)(&cfg, rows, &mut h) };
    let want = v.get("expect").map_or(Ok(0), |e| get_u32(e, "status", 0))? as i32;
    if st != want {
        // SAFETY: NULL or live.
        unsafe { (abi.memory_destroy)(h) };
        return Ok(Outcome::Fail(format!(
            "ekt_memory_create returned {st}, expected {want}"
        )));
    }
    if st != 0 {
        return Ok(Outcome::Pass);
    }
    struct Mem(Abi, Handle);
    impl Drop for Mem {
        fn drop(&mut self) {
            // SAFETY: live handle owned here.
            unsafe { (self.0.memory_destroy)(self.1) };
        }
    }
    let mem = Mem(*abi, h);
    let steps = v.get("steps").and_then(Json::as_arr).ok_or("no 'steps'")?;
    for (si, step) in steps.iter().enumerate() {
        let fail = |what: String| Ok(Outcome::Fail(format!("step {si}: {what}")));
        let e = step.get("expect");
        let want_status = e.map_or(Ok(0), |e| get_u32(e, "status", 0))? as i32;
        match step.get("op").and_then(Json::as_str) {
            Some("perceive") => {
                let inputs: Vec<PerceiveInput> = step
                    .get("inputs")
                    .and_then(Json::as_arr)
                    .ok_or("no inputs")?
                    .iter()
                    .map(json_perceive_input)
                    .collect::<Result<_, _>>()?;
                let noises: Vec<NoiseEvent> = step
                    .get("noises")
                    .and_then(Json::as_arr)
                    .ok_or("no noises")?
                    .iter()
                    .map(json_noise)
                    .collect::<Result<_, _>>()?;
                // SAFETY: live table; arrays valid for their lengths.
                let st = unsafe {
                    (abi.memory_perceive)(
                        mem.1,
                        inputs.as_ptr(),
                        inputs.len() as u32,
                        noises.as_ptr(),
                        noises.len() as u32,
                    )
                };
                if st != want_status {
                    return fail(format!(
                        "ekt_memory_perceive returned {st}, expected {want_status}"
                    ));
                }
            }
            Some("view") => {
                let row = need_u32(step, "row")?;
                let mut out = MemoryView::default();
                // SAFETY: live table, out pointer.
                let st = unsafe { (abi.memory_view)(mem.1, row, &mut out) };
                if st != want_status {
                    return fail(format!(
                        "ekt_memory_view returned {st}, expected {want_status}"
                    ));
                }
                if st == 0 {
                    let got = memory_view_json(&out);
                    let w = e.and_then(|e| e.get("view")).ok_or("no expect.view")?;
                    if &got != w {
                        return fail(format!(
                            "row {row} is {} expected {}",
                            got.compact(),
                            w.compact()
                        ));
                    }
                }
            }
            Some("known") => {
                let row = need_u32(step, "row")?;
                let id = need_u32(step, "target_id")?;
                let (mut f, mut t, mut k) = (0f32, 0f32, 0u32);
                // SAFETY: live table, out pointers.
                let st =
                    unsafe { (abi.memory_known_target)(mem.1, row, id, &mut f, &mut t, &mut k) };
                if st != want_status {
                    return fail(format!(
                        "ekt_memory_known_target returned {st}, expected {want_status}"
                    ));
                }
                if st == 0 {
                    let got = Json::obj()
                        .with("known", k)
                        .with("familiarity", f32_hex(f))
                        .with("threat", f32_hex(t));
                    let w = e.and_then(|e| e.get("known")).ok_or("no expect.known")?;
                    if &got != w {
                        return fail(format!("known {} expected {}", got.compact(), w.compact()));
                    }
                }
            }
            Some("stimulus") => {
                let row = need_u32(step, "row")?;
                let index = need_u32(step, "index")?;
                let mut out = Stimulus::default();
                let mut found = 0u32;
                // SAFETY: live table, out pointers.
                let st = unsafe { (abi.memory_stimulus)(mem.1, row, index, &mut out, &mut found) };
                if st != want_status {
                    return fail(format!(
                        "ekt_memory_stimulus returned {st}, expected {want_status}"
                    ));
                }
                if st == 0 {
                    let got = if found != 0 {
                        stimulus_json(&out)
                    } else {
                        Json::Null
                    };
                    let w = e
                        .and_then(|e| e.get("stimulus"))
                        .ok_or("no expect.stimulus")?;
                    if &got != w {
                        return fail(format!(
                            "stimulus {} expected {}",
                            got.compact(),
                            w.compact()
                        ));
                    }
                }
            }
            Some("mark_searched") => {
                let row = need_u32(step, "row")?;
                let pos = json_f3(step.get("pos"), "pos")?;
                // SAFETY: live table; `pos` valid for 3 reads.
                let st = unsafe { (abi.memory_mark_searched)(mem.1, row, pos.as_ptr()) };
                if st != want_status {
                    return fail(format!(
                        "ekt_memory_mark_searched returned {st}, expected {want_status}"
                    ));
                }
            }
            Some("reset_row") => {
                let row = need_u32(step, "row")?;
                // SAFETY: live table.
                let st = unsafe { (abi.memory_reset_row)(mem.1, row) };
                if st != want_status {
                    return fail(format!(
                        "ekt_memory_reset_row returned {st}, expected {want_status}"
                    ));
                }
            }
            Some("propose_search") => {
                let row = need_u32(step, "row")?;
                let wps: Vec<SearchWaypoint> = step
                    .get("waypoints")
                    .and_then(Json::as_arr)
                    .ok_or("no waypoints")?
                    .iter()
                    .map(json_waypoint)
                    .collect::<Result<_, _>>()?;
                let max = need_u32(step, "max_ids")?;
                let mut ids = vec![NO_ID; max as usize];
                let mut n = 0u32;
                // SAFETY: live table; arrays valid for their lengths.
                let st = unsafe {
                    (abi.memory_propose_search)(
                        mem.1,
                        row,
                        wps.as_ptr(),
                        wps.len() as u32,
                        ids.as_mut_ptr(),
                        max,
                        &mut n,
                    )
                };
                if st != want_status {
                    return fail(format!(
                        "ekt_memory_propose_search returned {st}, expected {want_status}"
                    ));
                }
                if st == 0 {
                    let got = Json::Arr(ids[..n as usize].iter().map(|&i| Json::from(i)).collect());
                    let w = e.and_then(|e| e.get("ids")).ok_or("no expect.ids")?;
                    if &got != w {
                        return fail(format!("ids {} expected {}", got.compact(), w.compact()));
                    }
                }
            }
            Some("write_features") => {
                let b = json_binding(step.get("binding").ok_or("no binding")?)?;
                let mrows: Vec<u32> = step
                    .get("memory_rows")
                    .and_then(Json::as_arr)
                    .ok_or("no memory_rows")?
                    .iter()
                    .map(|r| r.as_u32().ok_or("bad row"))
                    .collect::<Result<_, _>>()?;
                let stride = need_u32(step, "row_stride")? as usize;
                let mut raw = json_floats(step.get("raw"))?;
                // SAFETY: live table; arrays valid for their lengths.
                let st = unsafe {
                    (abi.memory_write_features)(
                        mem.1,
                        &b,
                        mrows.as_ptr(),
                        mrows.len() as u32,
                        raw.as_mut_ptr(),
                        raw.len(),
                        stride,
                    )
                };
                if st != want_status {
                    return fail(format!(
                        "ekt_memory_write_features returned {st}, expected {want_status}"
                    ));
                }
                if st == 0 {
                    let got = floats_json(&raw);
                    let w = e.and_then(|e| e.get("raw")).ok_or("no expect.raw")?;
                    if &got != w {
                        return fail(format!("raw {} expected {}", got.compact(), w.compact()));
                    }
                }
            }
            Some("write_target_features") => {
                let b = json_binding(step.get("binding").ok_or("no binding")?)?;
                let mrows: Vec<u32> = step
                    .get("memory_rows")
                    .and_then(Json::as_arr)
                    .ok_or("no memory_rows")?
                    .iter()
                    .map(|r| r.as_u32().ok_or("bad row"))
                    .collect::<Result<_, _>>()?;
                let mut cands: Vec<NpcCandidates> = step
                    .get("candidates")
                    .and_then(Json::as_arr)
                    .ok_or("no candidates")?
                    .iter()
                    .map(json_cand)
                    .collect::<Result<_, _>>()?;
                if cands.len() < mrows.len() {
                    return Err("fewer candidates than memory rows".into());
                }
                // SAFETY: live table; arrays valid for `mrows.len()` rows.
                let st = unsafe {
                    (abi.memory_write_target_features)(
                        mem.1,
                        &b,
                        mrows.as_ptr(),
                        mrows.len() as u32,
                        cands.as_mut_ptr(),
                    )
                };
                if st != want_status {
                    return fail(format!(
                        "ekt_memory_write_target_features returned {st}, expected {want_status}"
                    ));
                }
                if st == 0 {
                    let got = Json::Arr(cands.iter().map(cand_json).collect());
                    let w = e
                        .and_then(|e| e.get("candidates"))
                        .ok_or("no expect.candidates")?;
                    if &got != w {
                        return fail(format!(
                            "candidates {} expected {}",
                            got.compact(),
                            w.compact()
                        ));
                    }
                }
            }
            _ => return Err(format!("step {si}: unknown op")),
        }
    }
    Ok(Outcome::Pass)
}

fn run_replay(abi: &Abi, v: &Json, dir: &Path) -> Result<Outcome, String> {
    let file = v.get("file").and_then(Json::as_str).ok_or("no 'file'")?;
    let e = v.get("expect").ok_or("no 'expect'")?;
    let c = cpath(&dir.join(file))?;
    let mut rep = ReplayReport::default();
    // SAFETY: NUL-terminated path and out pointer.
    let st = unsafe { (abi.replay_check_file)(c.as_ptr(), &mut rep) };
    let want = get_u32(e, "status", 0)? as i32;
    if st != want {
        return Ok(Outcome::Fail(format!(
            "ekt_replay_check_file returned {st}, expected {want}"
        )));
    }
    if st != 0 {
        return Ok(Outcome::Pass);
    }
    let got = replay_report_json(&rep);
    let want = e.get("report").ok_or("no expected report")?;
    Ok(if &got == want {
        Outcome::Pass
    } else {
        Outcome::Fail(format!(
            "replay report {} expected {}",
            got.compact(),
            want.compact()
        ))
    })
}

/// Record every call of a `think` vector through the library's own replay
/// log, write the file and check it with `ekt_replay_check_file`: the
/// library must re-decide its own recording bit for bit (a desync check).
/// Vectors without an adapter are skipped (a replay needs one).
pub fn replay_round_trip(abi: &Abi, v: &Json) -> Outcome {
    match replay_round_trip_inner(abi, v) {
        Ok(o) => o,
        Err(e) => Outcome::Fail(e),
    }
}

fn replay_round_trip_inner(abi: &Abi, v: &Json) -> Result<Outcome, String> {
    let Some(ad_text) = v.get("adapter").and_then(Json::as_str) else {
        return Ok(Outcome::Skip("no adapter".into()));
    };
    let (st, bh) = load_brain(abi, v.get("brain").ok_or("no brain")?)?;
    let mut own = Owned {
        abi: *abi,
        brain: bh,
        adapter: std::ptr::null_mut(),
        thinker: std::ptr::null_mut(),
        life: std::ptr::null_mut(),
    };
    if st != 0 {
        return Ok(Outcome::Fail(format!("brain load returned {st}")));
    }
    let (st, ah) = load_adapter(abi, own.brain, ad_text);
    own.adapter = ah;
    if st != 0 {
        return Ok(Outcome::Fail(format!("adapter load returned {st}")));
    }
    let max_batch = v
        .get("max_batch")
        .and_then(Json::as_u32)
        .ok_or("no max_batch")?;
    // SAFETY: live brain, out pointer.
    let st = unsafe { (abi.thinker_create)(own.brain, max_batch, 0, 1, &mut own.thinker) };
    if st != 0 {
        return Ok(Outcome::Fail(format!("ekt_thinker_create returned {st}")));
    }
    let mut log: Handle = std::ptr::null_mut();
    // SAFETY: live handles, out pointer.
    let st = unsafe { (abi.replay_create)(own.brain, own.adapter, 8 << 20, max_batch, &mut log) };
    if st != 0 {
        return Ok(Outcome::Fail(format!("ekt_replay_create returned {st}")));
    }
    struct Log(Abi, Handle);
    impl Drop for Log {
        fn drop(&mut self) {
            // SAFETY: live or NULL handle owned here.
            unsafe { (self.0.replay_destroy)(self.1) };
        }
    }
    let log = Log(*abi, log);
    let calls = v.get("calls").and_then(Json::as_arr).ok_or("no calls")?;
    if calls
        .iter()
        .any(|c| c.get("target_features_extra").is_some())
    {
        return Ok(Outcome::Skip(
            "uses target_features_extra (covered by format-15 replay vectors)".into(),
        ));
    }
    let mut recorded = 0;
    for call in calls {
        let e = call.get("expect").ok_or("no expect")?;
        if get_u32(e, "status", 0)? != 0 {
            continue;
        }
        let sv = call
            .get("state_version")
            .and_then(Json::as_u64)
            .ok_or("sv")?;
        let stride = call
            .get("row_stride")
            .and_then(Json::as_u64)
            .ok_or("stride")? as usize;
        let rows = json_floats(call.get("rows"))?;
        let cands: Vec<NpcCandidates> = call
            .get("candidates")
            .and_then(Json::as_arr)
            .ok_or("cands")?
            .iter()
            .map(json_cand)
            .collect::<Result<_, _>>()?;
        let before: Vec<Decision> = call
            .get("before")
            .and_then(Json::as_arr)
            .ok_or("before")?
            .iter()
            .map(json_dec)
            .collect::<Result<_, _>>()?;
        let mut after = before.clone();
        let mut rep = ThinkReport::default();
        let view = View {
            data: rows.as_ptr(),
            len: rows.len(),
        };
        // SAFETY: live handles, buffers valid for the rows.
        let st = unsafe {
            (abi.think_cpu)(
                own.thinker,
                own.brain,
                sv,
                own.adapter,
                view,
                stride,
                cands.as_ptr(),
                cands.len() as u32,
                after.as_mut_ptr(),
                std::ptr::null_mut(),
                0,
                &mut rep,
            )
        };
        if st != 0 {
            return Ok(Outcome::Fail(format!("think returned {st}")));
        }
        let with_modes = e.get("modes").is_some();
        let mut modes = vec![ModeState::default(); cands.len()];
        if with_modes {
            let mut count = 0u32;
            // SAFETY: live thinker; `modes` valid for its length.
            let st = unsafe {
                (abi.thinker_modes)(
                    own.thinker,
                    modes.as_mut_ptr(),
                    modes.len() as u32,
                    &mut count,
                )
            };
            if st != 0 {
                return Ok(Outcome::Fail(format!("ekt_thinker_modes returned {st}")));
            }
        }
        // SAFETY: as above.
        let st = unsafe {
            if with_modes {
                (abi.replay_record_modes)(
                    log.1,
                    sv,
                    view,
                    stride,
                    cands.as_ptr(),
                    cands.len() as u32,
                    before.as_ptr(),
                    after.as_ptr(),
                    &rep,
                    modes.as_ptr(),
                )
            } else {
                (abi.replay_record)(
                    log.1,
                    sv,
                    view,
                    stride,
                    cands.as_ptr(),
                    cands.len() as u32,
                    before.as_ptr(),
                    after.as_ptr(),
                    &rep,
                )
            }
        };
        if st != 0 {
            return Ok(Outcome::Fail(format!("ekt_replay_record returned {st}")));
        }
        recorded += 1;
    }
    if recorded == 0 {
        return Ok(Outcome::Skip("no successful call to record".into()));
    }
    let dir = scratch_dir("replay");
    let path = dir.join("round_trip.uaereplay");
    let c = cpath(&path)?;
    // SAFETY: live log, NUL-terminated path.
    let st = unsafe { (abi.replay_write)(log.1, c.as_ptr()) };
    if st != 0 {
        let _ = std::fs::remove_dir_all(&dir);
        return Ok(Outcome::Fail(format!("ekt_replay_write returned {st}")));
    }
    let mut rep = ReplayReport::default();
    // SAFETY: NUL-terminated path, out pointer.
    let st = unsafe { (abi.replay_check_file)(c.as_ptr(), &mut rep) };
    let _ = std::fs::remove_dir_all(&dir);
    if st != 0 {
        return Ok(Outcome::Fail(format!(
            "ekt_replay_check_file returned {st}"
        )));
    }
    Ok(if rep.records == recorded && rep.mismatched_records == 0 {
        Outcome::Pass
    } else {
        Outcome::Fail(format!(
            "own recording re-decided with {} of {} records mismatched (first record {}, row {})",
            rep.mismatched_records, rep.records, rep.first_mismatch_record, rep.first_mismatch_row
        ))
    })
}

/// One loaded vector: its id, the folder of its file, and the vector.
pub type Loaded = (String, PathBuf, Json);

/// The manifest and every vector, in manifest order: `(id, file folder,
/// vector)`.
pub fn load_suite(dir: &Path) -> Result<(Json, Vec<Loaded>), String> {
    let mpath = dir.join("manifest.json");
    let mtext = std::fs::read_to_string(&mpath)
        .map_err(|e| format!("cannot read {}: {e}", mpath.display()))?;
    let manifest = Json::parse(&mtext)?;
    let mut out = Vec::new();
    for entry in manifest
        .get("vectors")
        .and_then(Json::as_arr)
        .ok_or("manifest has no 'vectors'")?
    {
        let file = entry
            .get("file")
            .and_then(Json::as_str)
            .ok_or("manifest entry has no 'file'")?;
        let path = dir.join(file);
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let v = Json::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let id = v
            .get("id")
            .and_then(Json::as_str)
            .ok_or_else(|| format!("{} has no 'id'", path.display()))?
            .to_owned();
        let folder = path.parent().map(Path::to_path_buf).unwrap_or_default();
        out.push((id, folder, v));
    }
    Ok((manifest, out))
}
