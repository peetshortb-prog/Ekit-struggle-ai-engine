//! Ekit desync check, Rust edition: the same check as the C kit
//! (`crates/ekit-ffi/examples/c/desync_check.c`) for targets where Rust
//! builds directly.
//!
//! Re-decides every committed golden battle (`tests/golden/`) and compares
//! each digest with `tests/golden/digests.txt`, then again with the thread's
//! float modes set to flush-to-zero / denormals-are-zero where the CPU allows
//! it (x86_64 MXCSR, AArch64 FPCR), and runs the FTZ probe: one decision that
//! hinges on a subnormal. Prints a PASS/FAIL report with the platform and one
//! machine-readable `EKIT-DESYNC v1` summary line. See `docs/desync-check.md`.
//!
//! ```text
//! cargo run --release -p ekit-core --example desync_check -- \
//!     [--golden DIR] [--replay FILE]... [--no-ftz] [--strict-ftz]
//! ```
//!
//! Exit status: 0 PASS, 1 default-mode mismatch, 2 mismatch only with
//! flush-to-zero (or a sensitive probe with `--strict-ftz`), 3 setup error.

use std::path::{Path, PathBuf};

use ekit_core::{replay_file_with_digest, Brain, CpuThinker, Decision, NpcCandidates, NO_ID};

/// The thread's float control register: set flush-to-zero, restore.
mod fpmode {
    #[cfg(target_arch = "x86_64")]
    pub const NAME: Option<&str> = Some("x86 MXCSR FTZ+DAZ");
    #[cfg(target_arch = "aarch64")]
    pub const NAME: Option<&str> = Some("Arm64 FPCR.FZ");
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub const NAME: Option<&str> = None;

    #[cfg(target_arch = "x86_64")]
    pub fn get() -> u64 {
        let mut v: u32 = 0;
        // SAFETY: stores the MXCSR into a local u32.
        unsafe { std::arch::asm!("stmxcsr [{}]", in(reg) &mut v, options(nostack)) };
        u64::from(v)
    }
    #[cfg(target_arch = "x86_64")]
    pub fn set(m: u64) {
        let v = m as u32;
        // SAFETY: loads a value read from MXCSR with only FTZ/DAZ changed.
        unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &v, options(nostack)) };
    }
    #[cfg(target_arch = "x86_64")]
    pub fn flushing(m: u64) -> u64 {
        m | 0x8040 // FTZ (bit 15) and DAZ (bit 6)
    }

    #[cfg(target_arch = "aarch64")]
    pub fn get() -> u64 {
        let v: u64;
        // SAFETY: reads FPCR.
        unsafe { std::arch::asm!("mrs {}, fpcr", out(reg) v, options(nomem, nostack)) };
        v
    }
    #[cfg(target_arch = "aarch64")]
    pub fn set(m: u64) {
        // SAFETY: writes a value read from FPCR with only FZ changed.
        unsafe { std::arch::asm!("msr fpcr, {}", in(reg) m, options(nomem, nostack)) };
    }
    #[cfg(target_arch = "aarch64")]
    pub fn flushing(m: u64) -> u64 {
        m | (1 << 24) // FZ
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub fn get() -> u64 {
        0
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub fn set(_: u64) {}
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub fn flushing(m: u64) -> u64 {
        m
    }
}

/// Does a subnormal survive a multiply on this thread right now?
fn subnormals_flush() -> bool {
    std::hint::black_box(1.0e-38_f32) * std::hint::black_box(1.0e-3_f32) == 0.0
}

struct Case {
    name: String,
    path: PathBuf,
    want: Option<u64>,
}

fn header(path: &Path) -> (u32, u32) {
    let Ok(b) = std::fs::read(path) else {
        return (0, 0);
    };
    if b.len() < 16 {
        return (0, 0);
    }
    let word = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let fmt = word(8);
    (fmt, if fmt >= 2 { word(12) } else { 1 })
}

/// `Some(true)` pass, `Some(false)` mismatch, `None` could not run.
fn run(c: &Case, section: &str) -> Option<bool> {
    let (fmt, math) = header(&c.path);
    let (rep, got) = match replay_file_with_digest(&c.path) {
        Ok(x) => x,
        Err(e) => {
            println!("  {:<28} ERROR  {e}", c.name);
            return None;
        }
    };
    let same_rec = rep.mismatched_records == 0;
    let same_gold = c.want.is_none_or(|w| w == got);
    let ok = same_rec && same_gold;
    println!(
        "  {:<28} {}  fmt {fmt} math {math}  {:>3} records {:>6} rows  digest {got:#018x}{}",
        c.name,
        if ok { "PASS" } else { "FAIL" },
        rep.records,
        rep.rows,
        if c.want.is_none() {
            "  (own replay)"
        } else {
            ""
        }
    );
    if !same_rec {
        if rep.first_mismatch_row == u32::MAX {
            println!(
                "    {section}: record {}: the call's report differs from the recording ({} of {} records differ)",
                rep.first_mismatch_record, rep.mismatched_records, rep.records
            );
        } else {
            println!(
                "    {section}: record {} row {} decided differently from the recording ({} of {} records differ)",
                rep.first_mismatch_record, rep.first_mismatch_row, rep.mismatched_records, rep.records
            );
        }
    }
    if let Some(w) = c.want.filter(|&w| w != got) {
        println!("    {section}: digest {got:#018x}, the committed digest is {w:#018x}");
    }
    Some(ok)
}

fn section(cases: &[Case], name: &str, setup_error: &mut bool) -> usize {
    let mut pass = 0;
    for c in cases {
        match run(c, name) {
            Some(true) => pass += 1,
            Some(false) => {}
            None => *setup_error = true,
        }
    }
    pass
}

const PROBE_BRAIN: &str = "brain_version = 1\nschema_version = 1\nmin_format = 8\n\
confidence_threshold = 0.0\nsafe_action = wait\nsurvive_action = wait\nfeatures = tiny\n\
action wait\n  bias 1.0\naction act\n  feature tiny 10.0 curve points 1.2e-38:0 1.6e-38:1\n";

/// One decision that hinges on a subnormal (see the C kit for the numbers).
fn probe(brain: &Brain, th: &mut CpuThinker) -> Option<(u32, u32)> {
    let mut c = NpcCandidates {
        npc_id: 1,
        last_verb_id: NO_ID,
        prev_verb_id: NO_ID,
        legal_count: 2,
        ..NpcCandidates::default()
    };
    c.legal_verbs[1] = 1;
    let raw = [std::hint::black_box(1.5e-38_f32)];
    let mut d = [Decision {
        verb_id: NO_ID,
        action_id: NO_ID,
        target_id: NO_ID,
        waypoint_id: NO_ID,
        score: 0.0,
    }];
    th.think_batch(brain, 1, None, &raw, 1, &[c], &mut d, 1)
        .ok()?;
    Some((d[0].action_id, d[0].score.to_bits()))
}

fn main() {
    let mut dir = std::env::var_os("EKT_GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("crates/ekit-core/tests/golden"));
    let mut own = Vec::new();
    let (mut ftz_wanted, mut strict) = (true, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--golden" => dir = args.next().map(PathBuf::from).unwrap_or(dir),
            "--replay" => own.extend(args.next().map(PathBuf::from)),
            "--no-ftz" => ftz_wanted = false,
            "--strict-ftz" => strict = true,
            _ => {
                println!(
                    "usage: desync_check [--golden DIR] [--replay FILE]... [--no-ftz] [--strict-ftz]"
                );
                std::process::exit(3);
            }
        }
    }
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let compiler = format!(
        "rustc-{}",
        option_env!("EKT_RUSTC_VERSION").unwrap_or("unknown")
    );
    println!("Ekit desync check (Rust kit)");
    println!(
        "  platform  os={os} arch={arch} pointer={}-bit {}-endian",
        usize::BITS,
        if cfg!(target_endian = "little") {
            "little"
        } else {
            "big"
        }
    );
    println!(
        "  library   ekit-core {}, decision math {}",
        env!("CARGO_PKG_VERSION"),
        ekit_core::dmath::DECISION_MATH_VERSION
    );
    println!("  golden    {}", dir.display());

    let digests = match std::fs::read_to_string(dir.join("digests.txt")) {
        Ok(t) => t,
        Err(e) => {
            println!(
                "setup: cannot open {}: {e} (pass --golden DIR, or run from the repository root)",
                dir.join("digests.txt").display()
            );
            println!("EKIT-DESYNC v1 result=ERROR reason=no-golden-digests os={os} arch={arch} compiler={compiler} kit=rust");
            std::process::exit(3);
        }
    };
    let mut cases: Vec<Case> = digests
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            let name = it.next()?.to_owned();
            let want = u64::from_str_radix(it.next()?.trim_start_matches("0x"), 16).ok()?;
            Some(Case {
                path: dir.join(&name),
                name,
                want: Some(want),
            })
        })
        .collect();
    for p in own {
        cases.push(Case {
            name: p
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
            path: p,
            want: None,
        });
    }
    let n = cases.len();
    let mut setup_error = n == 0;

    println!("\n[1] default float modes");
    let pass_default = section(&cases, "default", &mut setup_error);

    let mut pass_ftz = None;
    let mut probe_state = "skip";
    let ftz_skip = match (ftz_wanted, fpmode::NAME) {
        (false, _) => Some("disabled"),
        (true, None) => Some("unsupported"),
        (true, Some(name)) => {
            let saved = fpmode::get();
            fpmode::set(fpmode::flushing(saved));
            println!("\n[2] flush-to-zero ({name})");
            if !subnormals_flush() {
                fpmode::set(saved);
                println!("  the mode was set, but subnormals still survive a multiply: skipped");
                Some("not-effective")
            } else {
                println!("  subnormals flush on this thread: yes");
                pass_ftz = Some(section(&cases, "flush-to-zero", &mut setup_error));
                fpmode::set(saved);
                let brain = Brain::from_text(PROBE_BRAIN).expect("probe brain");
                let mut th = CpuThinker::new(&brain, 1, 0).expect("probe thinker");
                let plain = probe(&brain, &mut th);
                fpmode::set(fpmode::flushing(saved));
                let flushed = probe(&brain, &mut th);
                fpmode::set(saved);
                probe_state = match (plain, flushed) {
                    (Some(a), Some(b)) if a == b => {
                        println!("  probe (a decision that hinges on a subnormal): same with and without flush-to-zero: the engine guards its float modes");
                        "guarded"
                    }
                    (Some(a), Some(b)) => {
                        println!(
                            "  probe (a decision that hinges on a subnormal): DIFFERENT with flush-to-zero (action {} -> {}, score bits {:#010x} -> {:#010x})\n    this engine build follows the host thread's FTZ/DAZ: decide on a thread with the default float modes, or the same modes on every machine",
                            a.0, b.0, a.1, b.1
                        );
                        "sensitive"
                    }
                    _ => "error",
                };
                None
            }
        }
    };
    match ftz_skip {
        Some("disabled") => println!("\n[2] flush-to-zero: SKIP (--no-ftz)"),
        Some("unsupported") => {
            println!("\n[2] flush-to-zero: SKIP (no way to set the mode on this CPU)")
        }
        Some(_) => println!("\n[2] flush-to-zero: SKIP (the mode had no effect)"),
        None => {}
    }
    let ftz_summary = match (pass_ftz, ftz_skip) {
        (Some(p), _) => format!("{}:{p}/{n}", if p == n { "PASS" } else { "FAIL" }),
        (None, s) => format!("SKIP:{}", s.unwrap_or("unsupported")),
    };
    let (result, status) = if setup_error {
        ("ERROR", 3)
    } else if pass_default != n {
        ("FAIL", 1)
    } else if pass_ftz.is_some_and(|p| p != n)
        || (strict && pass_ftz.is_some() && probe_state != "guarded")
    {
        ("FAIL-FTZ", 2)
    } else {
        ("PASS", 0)
    };
    println!();
    match status {
        0 => {
            println!(
                "PASS: this machine re-decided every golden battle to the committed bits{}.",
                if pass_ftz.is_some() { ", with and without flush-to-zero" } else { "" }
            );
            if probe_state == "sensitive" {
                println!("NOTE: the FTZ probe shows this engine build follows the host thread's flush modes. The golden battles do not touch subnormals, but your game's data could: decide on a thread with the default float modes, or use an engine build with the float-mode guard (then the probe says 'guarded').");
            }
        }
        1 => println!("FAIL: this machine decides differently from the committed golden battles. Please send this whole output (docs/desync-check.md)."),
        2 => println!("FAIL-FTZ: decisions are exact with the default float modes, but change when the thread flushes subnormals to zero. Engine builds without the float-mode guard are sensitive to the host's FTZ/DAZ; decide on a thread with the default modes, or use a build with the guard. Please send this output."),
        _ => println!("ERROR: the check could not run; see the messages above."),
    }
    println!(
        "EKIT-DESYNC v1 result={result} default={pass_default}/{n} ftz={ftz_summary} probe={probe_state} os={os} arch={arch} compiler={compiler} math={} kit=rust",
        ekit_core::dmath::DECISION_MATH_VERSION
    );
    std::process::exit(status);
}
