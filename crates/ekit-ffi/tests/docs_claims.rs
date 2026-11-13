//! Claims the guides make about the C API, checked against the files they
//! describe: the quickstart's program is as long as the page says and calls
//! only the 1.0 core, and the sync tracer page does not call shipped
//! Workbench commands missing.

const QUICKSTART: &str = include_str!("../../../docs/quickstart.md");
const SYNC_TRACER: &str = include_str!("../../../docs/sync-tracer.md");
const CORE_LIST: &str = include_str!("../../../docs/api-1.0-core.txt");

/// The quickstart's C program: the first ```c block.
fn quickstart_program() -> Vec<&'static str> {
    let mut lines = QUICKSTART.lines();
    lines
        .by_ref()
        .find(|l| l.trim_end() == "```c")
        .expect("a ```c block");
    lines.take_while(|l| l.trim_end() != "```").collect()
}

#[test]
fn the_quickstart_program_has_the_stated_length() {
    let n = quickstart_program().len();
    let stated = QUICKSTART
        .split_once("-line C program")
        .and_then(|(head, _)| head.rsplit(' ').next())
        .and_then(|w| w.parse::<usize>().ok())
        .expect("the quickstart says \"compile a N-line C program\"");
    assert_eq!(
        stated, n,
        "the quickstart says {stated} lines; its program has {n}"
    );
}

#[test]
fn the_quickstart_program_calls_only_the_core() {
    let core: Vec<&str> = CORE_LIST
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("ekt_"))
        .collect();
    for line in quickstart_program() {
        let mut rest = line;
        while let Some(i) = rest.find("ekt_") {
            let name: String = rest[i..]
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            rest = &rest[i + name.len()..];
            if rest.starts_with('(') {
                assert!(core.contains(&name.as_str()), "{name} is not in ekt_core.h");
            }
        }
    }
}

#[test]
fn the_sync_tracer_page_does_not_call_the_workbench_commands_unreleased() {
    assert!(
        !SYNC_TRACER.to_lowercase().contains("not in this release"),
        "the Workbench's .ekitsync commands exist (ekit-check --first-divergence, ekit-view --sync)"
    );
}
