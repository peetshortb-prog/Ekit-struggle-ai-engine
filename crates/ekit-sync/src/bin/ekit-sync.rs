//! `ekit-sync`: compare two sync traces and import other tools' data, with
//! nothing but this crate (no engine, no brains).
//!
//! ```text
//! ekit-sync diff A B          first divergence and its verdict (exit 0 same,
//!                             1 diverged or no common tick, 2 bad input)
//! ekit-sync import IN OUT     EKIT-SYNC-TEXT 1 -> .ekitsync (OUT must not
//!                             exist; field names are not stored)
//! ekit-sync text IN           any trace -> EKIT-SYNC-TEXT 1 on stdout
//! ```
//!
//! Every input may be a `.ekitsync` file or `EKIT-SYNC-TEXT 1` text in
//! UTF-8 (a UTF-8 byte order mark is skipped; UTF-16 is refused).

use std::process::ExitCode;

use ekit_sync::{first_divergence, Found, SyncFile};

const USAGE: &str = "usage:
  ekit-sync diff A B        first divergence of two traces, with its verdict
  ekit-sync import IN OUT   EKIT-SYNC-TEXT 1 file -> new .ekitsync file (OUT must not exist)
  ekit-sync text IN         any trace -> EKIT-SYNC-TEXT 1 on stdout
A trace is a .ekitsync file or EKIT-SYNC-TEXT 1 text in UTF-8 (docs/sync-tracer.md).";

fn load(path: &str) -> Result<SyncFile, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if SyncFile::is_sync_file(&bytes) {
        return SyncFile::parse(&bytes).map_err(|e| format!("{path}: {e}"));
    }
    if bytes.starts_with(&[0xff, 0xfe]) || bytes.starts_with(&[0xfe, 0xff]) {
        return Err(format!(
            "{path}: UTF-16 text: save it as UTF-8; Windows PowerShell 5.1 `>` writes UTF-16"
        ));
    }
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes);
    let text = std::str::from_utf8(bytes)
        .map_err(|_| format!("{path}: neither a .ekitsync file nor UTF-8 text"))?;
    SyncFile::from_text(text).map_err(|e| format!("{path}: {e}"))
}

fn run(args: &[String]) -> Result<ExitCode, String> {
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    match a.as_slice() {
        ["diff", pa, pb] => {
            let (fa, fb) = (load(pa)?, load(pb)?);
            let d = first_divergence(&fa, &fb);
            print!("{}", d.to_text(&fa, &fb, pa, pb));
            Ok(ExitCode::from(u8::from(d.found != Found::Same)))
        }
        ["import", input, output] => {
            use std::io::Write as _;
            let f = load(input)?;
            let mut out = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(output)
                .map_err(|e| match e.kind() {
                    std::io::ErrorKind::AlreadyExists => {
                        format!("{output}: already exists; import does not overwrite a file")
                    }
                    _ => format!("{output}: {e}"),
                })?;
            out.write_all(&f.to_vec())
                .map_err(|e| format!("{output}: {e}"))?;
            println!(
                "{output}: {} ticks, {} channels",
                f.ticks.len(),
                f.channels.len()
            );
            if !f.field_names.is_empty() {
                println!(
                    "note: a .ekitsync file does not store field names; compare the text files \
                     (ekit-sync diff a.txt b.txt) to see them in the report"
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        ["text", input] => {
            print!("{}", load(input)?.to_text());
            Ok(ExitCode::SUCCESS)
        }
        _ => Err(String::from(USAGE)),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("ekit-sync: {e}");
            ExitCode::from(2)
        }
    }
}
