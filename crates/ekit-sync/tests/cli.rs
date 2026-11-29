//! The `ekit-sync` command line: import a text trace, compare, exit codes.

use std::process::Command;

const TEXT: &str = "\
ekit-sync-text 1
channel 1 physics x,y
channel 2 npc
tick 1
r physics 5 f32 1 2
r npc 7 decision 1 2 - - 0.5
tick 2
r physics 5 f32 1 2.5
r npc 7 decision 1 2 - - 0.5
";

fn ekit_sync(args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_ekit-sync"))
        .args(args)
        .output()
        .unwrap();
    let mut s = String::from_utf8(out.stdout).unwrap();
    s.push_str(&String::from_utf8(out.stderr).unwrap());
    (out.status.code().unwrap(), s)
}

#[test]
fn import_diff_and_text() {
    let dir = std::env::temp_dir().join(format!("ekit-sync-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = |n: &str| dir.join(n).to_str().unwrap().to_owned();
    std::fs::write(p("a.txt"), TEXT).unwrap();
    std::fs::write(p("b.txt"), TEXT.replace("1 2.5", "1 2.75")).unwrap();

    let (code, out) = ekit_sync(&["import", &p("a.txt"), &p("a.ekitsync")]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("does not store field names"), "{out}");
    // An existing file is never overwritten.
    let before = std::fs::read(p("a.ekitsync")).unwrap();
    let (code, out) = ekit_sync(&["import", &p("b.txt"), &p("a.ekitsync")]);
    assert_eq!(code, 2, "{out}");
    assert!(out.contains("already exists"), "{out}");
    assert_eq!(std::fs::read(p("a.ekitsync")).unwrap(), before);
    // Binary against text, both ways round.
    let (code, out) = ekit_sync(&["diff", &p("a.ekitsync"), &p("a.txt")]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("IN SYNC"), "{out}");
    let (code, out) = ekit_sync(&["diff", &p("a.ekitsync"), &p("b.txt")]);
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("VERDICT: not the AI: game state channel 'physics' differs first, field 'y'"),
        "{out}"
    );
    // Text against text keeps the field names; the binary file has none.
    let (code, out) = ekit_sync(&["diff", &p("a.txt"), &p("b.txt")]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("  field 'y'"), "{out}");
    let (code, out) = ekit_sync(&["text", &p("a.txt")]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("channel 1 physics x,y\n"), "{out}");
    let (code, out) = ekit_sync(&["text", &p("a.ekitsync")]);
    assert_eq!(code, 0, "{out}");
    assert_eq!(
        out,
        "ekit-sync-text 1
channel 1 physics
channel 2 npc
tick 1
r 1 5 f32 1.0 2.0
r 2 7 decision 1 2 - - 0.5
tick 2
r 1 5 f32 1.0 2.5
r 2 7 decision 1 2 - - 0.5
"
    );

    // A UTF-8 byte order mark is skipped; UTF-16 is refused plainly.
    std::fs::write(p("bom.txt"), format!("\u{feff}{TEXT}")).unwrap();
    let (code, out) = ekit_sync(&["diff", &p("bom.txt"), &p("a.txt")]);
    assert_eq!(code, 0, "{out}");
    let utf16: Vec<u8> = [0xff, 0xfe]
        .into_iter()
        .chain(TEXT.encode_utf16().flat_map(u16::to_le_bytes))
        .collect();
    std::fs::write(p("utf16.txt"), utf16).unwrap();
    let (code, out) = ekit_sync(&["text", &p("utf16.txt")]);
    assert_eq!(code, 2, "{out}");
    assert!(out.contains("UTF-16 text: save it as UTF-8"), "{out}");

    let (code, out) = ekit_sync(&["diff", &p("a.txt")]);
    assert_eq!(code, 2, "{out}");
    let (code, out) = ekit_sync(&["diff", &p("a.txt"), &p("missing")]);
    assert_eq!(code, 2, "{out}");
    std::fs::remove_dir_all(&dir).unwrap();
}
