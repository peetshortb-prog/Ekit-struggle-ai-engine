//! `certify`: run the Ekit conformance suite and the desync checks against
//! an implementation's C library, and write a signed-ready JSON report.
//!
//! ```text
//! cargo run -p ekit-ffi --example certify -- \
//!     --lib path/to/libvendor_ekt.so      # omit to certify this engine
//!     --implementation "Vendor Engine 2.1" \
//!     --compiler "clang 18.1.8 -O2" \
//!     --out report.json
//! ```
//!
//! The library must export the `ekt_*` entry points the suite calls (see
//! `conformance/README.md`). Every vector is run through them; the desync
//! checks re-run the decision vectors with 4 worker threads, row by row,
//! with the host's flush-to-zero / denormals-are-zero modes set on the
//! calling thread, a second time in the same process, and through the
//! library's own replay log. The report ends with the SHA-256 of its own
//! canonical form; signing it is the vendor's step (see the README).
//! Exit status: 0 when every vector and check passed, 1 otherwise, 2 on a
//! usage error.

#[path = "../tests/conformance/json.rs"]
mod json;
#[path = "../tests/conformance/suite.rs"]
mod suite;

use std::path::PathBuf;

use json::Json;
use suite::{load_suite, run_vector, suite_dir, Abi, Outcome, RunOptions};

struct Args {
    lib: Option<PathBuf>,
    suite: PathBuf,
    implementation: Option<String>,
    compiler: Option<String>,
    out: Option<PathBuf>,
}

fn usage() -> ! {
    eprintln!(
        "usage: certify [--lib <C library>] [--suite <conformance dir>] [--implementation <name>] [--compiler <text>] [--out <report.json>]"
    );
    std::process::exit(2)
}

fn args() -> Args {
    let mut a = Args {
        lib: None,
        suite: suite_dir(),
        implementation: None,
        compiler: None,
        out: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| usage());
        match k.as_str() {
            "--lib" => a.lib = Some(PathBuf::from(v())),
            "--suite" => a.suite = PathBuf::from(v()),
            "--implementation" => a.implementation = Some(v()),
            "--compiler" => a.compiler = Some(v()),
            "--out" => a.out = Some(PathBuf::from(v())),
            "-h" | "--help" => usage(),
            _ => usage(),
        }
    }
    a
}

fn outcome_json(id: &str, kind: &str, o: &Outcome) -> Json {
    let (status, detail) = match o {
        Outcome::Pass => ("pass", None),
        Outcome::Fail(d) => ("fail", Some(d.clone())),
        Outcome::Skip(d) => ("skip", Some(d.clone())),
    };
    let mut j = Json::obj()
        .with("id", id)
        .with("kind", kind)
        .with("status", status);
    if let Some(d) = detail {
        j.set("detail", d);
    }
    j
}

fn rustc_version() -> String {
    std::process::Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map_or_else(|| "rustc (version unknown)".into(), |s| s.trim().to_owned())
}

fn main() {
    let a = args();
    let abi = match &a.lib {
        Some(p) => Abi::open(p).unwrap_or_else(|e| {
            eprintln!("certify: {e}");
            std::process::exit(2)
        }),
        None => Abi::linked(),
    };
    let (manifest, vectors) = load_suite(&a.suite).unwrap_or_else(|e| {
        eprintln!("certify: {e}");
        std::process::exit(2)
    });
    let manifest_bytes = std::fs::read(a.suite.join("manifest.json"))
        .map(|b| {
            String::from_utf8_lossy(&b)
                .replace("\r\n", "\n")
                .into_bytes()
        })
        .unwrap_or_default();

    // 1. Every vector, once.
    let mut results = Vec::new();
    let (mut passed, mut failed, mut skipped) = (0u32, 0u32, 0u32);
    let mut first_pass = Vec::new();
    for (id, dir, v) in &vectors {
        let kind = v.get("kind").and_then(Json::as_str).unwrap_or("?");
        let o = run_vector(&abi, v, dir, RunOptions::default());
        match &o {
            Outcome::Pass => passed += 1,
            Outcome::Fail(_) => failed += 1,
            Outcome::Skip(_) => skipped += 1,
        }
        results.push(outcome_json(id, kind, &o));
        first_pass.push(o);
    }

    // 2. Desync checks.
    let decision = |v: &Json| {
        matches!(
            v.get("kind").and_then(Json::as_str),
            Some("think") | Some("life")
        )
    };
    let mut desync = Vec::new();
    let mut desync_failed = 0u32;
    let mut check = |name: &str, what: &str, fails: Vec<String>, ran: usize| {
        if !fails.is_empty() {
            desync_failed += 1;
        }
        let status = if ran == 0 {
            "skip"
        } else if fails.is_empty() {
            "pass"
        } else {
            "fail"
        };
        desync.push(
            Json::obj()
                .with("check", name)
                .with("what", what)
                .with("status", status)
                .with("vectors", ran)
                .with(
                    "failures",
                    Json::Arr(fails.into_iter().map(Json::from).collect()),
                ),
        );
    };
    let run_all = |opt: RunOptions, only_think: bool| {
        let mut fails = Vec::new();
        let mut ran = 0;
        for (id, dir, v) in &vectors {
            let kind = v.get("kind").and_then(Json::as_str);
            if !decision(v) || (only_think && kind != Some("think")) {
                continue;
            }
            ran += 1;
            if let Outcome::Fail(why) = run_vector(&abi, v, dir, opt) {
                fails.push(format!("{id}: {why}"));
            }
        }
        (fails, ran)
    };
    let (f, n) = run_all(
        RunOptions {
            threads: 4,
            row_by_row: false,
        },
        false,
    );
    check(
        "threads",
        "the decision vectors on a thinker with 4 threads (batches of 512+ rows are split across them)",
        f,
        n,
    );
    let (f, n) = run_all(
        RunOptions {
            threads: 1,
            row_by_row: true,
        },
        true,
    );
    check(
        "row-by-row",
        "every think call decided one row per call instead of as one batch",
        f,
        n,
    );
    match ekit_core::fpenv::set_fast_modes_for_test() {
        Some(saved) => {
            let (f, n) = run_all(RunOptions::default(), false);
            ekit_core::fpenv::restore_modes(saved);
            check(
                "host-float-modes",
                "the decision vectors with flush-to-zero and denormals-are-zero set on the calling thread",
                f,
                n,
            );
        }
        None => check(
            "host-float-modes",
            "no known float control register on this target",
            Vec::new(),
            0,
        ),
    }
    {
        let mut fails = Vec::new();
        let mut ran = 0;
        for ((id, dir, v), first) in vectors.iter().zip(&first_pass) {
            ran += 1;
            let again = run_vector(&abi, v, dir, RunOptions::default());
            if &again != first {
                fails.push(format!("{id}: a second run in the same process differs"));
            }
        }
        check(
            "repeat",
            "the whole suite again in the same process (no state leaks between calls)",
            fails,
            ran,
        );
    }
    {
        let mut fails = Vec::new();
        let mut ran = 0;
        for (id, _, v) in &vectors {
            if v.get("kind").and_then(Json::as_str) != Some("think") {
                continue;
            }
            match suite::replay_round_trip(&abi, v) {
                Outcome::Pass => ran += 1,
                Outcome::Fail(why) => {
                    ran += 1;
                    fails.push(format!("{id}: {why}"));
                }
                Outcome::Skip(_) => {}
            }
        }
        check(
            "replay-round-trip",
            "each think vector recorded with the library's own replay log, written, and re-decided by ekt_replay_check_file",
            fails,
            ran,
        );
    }

    // 3. The report.
    let verdict = failed == 0 && desync_failed == 0;
    let implementation = a.implementation.clone().unwrap_or_else(|| match &a.lib {
        Some(p) => p
            .file_name()
            .map_or("unknown", |s| s.to_str().unwrap_or("unknown"))
            .to_owned(),
        None => format!("Ekit reference engine {}", env!("CARGO_PKG_VERSION")),
    });
    let library = match &a.lib {
        Some(p) => p.display().to_string(),
        None => "linked (ekit-ffi)".into(),
    };
    let compiler = a.compiler.clone().unwrap_or_else(|| {
        if a.lib.is_some() {
            "unknown (pass --compiler)".into()
        } else {
            rustc_version()
        }
    });
    let generated = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let mut report = Json::obj()
        .with("report_format", "ekit-certify-report/1")
        .with(
            "implementation",
            Json::obj()
                .with("name", implementation.as_str())
                .with("library", library.as_str())
                .with("abi_version", abi.abi_version()),
        )
        .with(
            "platform",
            Json::obj()
                .with("os", std::env::consts::OS)
                .with("arch", std::env::consts::ARCH)
                .with("family", std::env::consts::FAMILY)
                .with(
                    "endian",
                    if cfg!(target_endian = "little") {
                        "little"
                    } else {
                        "big"
                    },
                ),
        )
        .with("compiler", compiler.as_str())
        .with(
            "suite",
            manifest
                .get("suite")
                .cloned()
                .unwrap_or_else(|| suite::SUITE_NAME.into()),
        )
        .with(
            "suite_version",
            manifest
                .get("suite_version")
                .cloned()
                .unwrap_or_else(|| suite::SUITE_VERSION.into()),
        )
        .with("suite_manifest_sha256", sha256_hex(&manifest_bytes))
        .with("generated_unix", generated)
        .with(
            "summary",
            Json::obj()
                .with("vectors", vectors.len())
                .with("passed", passed)
                .with("failed", failed)
                .with("skipped", skipped)
                .with("desync_checks", desync.len())
                .with("desync_failed", desync_failed),
        )
        .with("verdict", if verdict { "pass" } else { "fail" })
        .with("results", Json::Arr(results))
        .with("desync", Json::Arr(desync));
    let digest = sha256_hex(report.compact().as_bytes());
    report.set("sha256", digest.as_str());
    let text = report.pretty();
    match &a.out {
        Some(p) => std::fs::write(p, &text).unwrap_or_else(|e| {
            eprintln!("certify: cannot write {}: {e}", p.display());
            std::process::exit(2)
        }),
        None => print!("{text}"),
    }
    eprintln!(
        "certify: {implementation}: {passed} passed, {failed} failed, {skipped} skipped (reference-only), {desync_failed} desync check(s) failed -> {} (sha256 {digest})",
        if verdict { "PASS" } else { "FAIL" }
    );
    std::process::exit(if verdict { 0 } else { 1 });
}

/// SHA-256 (FIPS 180-4) of `data`, as lowercase hex.
fn sha256_hex(data: &[u8]) -> String {
    ekit_core::sha256::hex(&ekit_core::sha256::sha256(data))
}

#[cfg(test)]
mod tests {
    #[test]
    fn sha256_known_answers() {
        assert_eq!(
            super::sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            super::sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
