//! Brain composition: `include`, `const` and `override action`.
//!
//! Thirty roles should not be thirty copies of one soldier. Before a text
//! brain is parsed, three lines are resolved:
//!
//! ```text
//! include base_soldier.brain        # another file's lines, here (path relative to this file)
//! const AGGRO = 1.5                 # a named number ...
//!   feature hp_ratio $AGGRO         # ... used as $AGGRO in any later line
//! override action flank             # change an action declared earlier (e.g. in the base):
//!   feature cover_dist 3.0          #   a line with the same key replaces the old one,
//!   min_commit 2                    #   a new key is added
//! ```
//!
//! A line's key is its first word, plus the second for `feature`, `target`,
//! `consider` and `remember` lines (`feature cover_dist`). Includes nest up
//! to 8 deep and a file that includes itself is refused. Errors point at
//! the file and line that caused them, even inside an included file.
//! `include` needs a file on disk ([`crate::Brain::load_path`]);
//! [`crate::Brain::from_text`] resolves `const` and `override` only.
//!
//! Includes are confined to the folder of the brain being loaded (the
//! include root) and the folders below it: an absolute path, or a path
//! that leads above the root (with `..` or through a link), is refused, so
//! a brain file from a mod or a download cannot read other files on the
//! machine.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::error::{CoreError, Result};

/// Deepest `include` chain.
pub const MAX_INCLUDE_DEPTH: usize = 8;

/// Largest brain text, in bytes: one file, and the whole brain after its
/// includes and consts are resolved. A real brain is a few KiB; the bound
/// keeps a file that includes another many times over, or a long const used
/// many times, from growing without limit.
pub const MAX_BRAIN_TEXT_BYTES: usize = 1 << 20;

/// Longest `const` value, in bytes (a number needs far fewer).
pub const MAX_CONST_BYTES: usize = 64;

fn too_big() -> String {
    format!("the brain is larger than {MAX_BRAIN_TEXT_BYTES} bytes after include and const")
}

/// Read a brain or adapter file of at most [`MAX_BRAIN_TEXT_BYTES`]. Only a
/// regular file is read: a device or pipe (`/dev/zero`, a FIFO) could hang
/// the load or never end.
/// `path` made canonical, for the include stack. Where the platform has no
/// `canonicalize` (WASI), an existing file's path is normalised lexically
/// instead (`.` dropped, `..` folded), which still finds an include cycle
/// spelt the same way; `MAX_INCLUDE_DEPTH` bounds any other.
fn canonical(path: &Path) -> Option<PathBuf> {
    if let Ok(c) = path.canonicalize() {
        return Some(c);
    }
    std::fs::metadata(path).ok()?;
    Some(lexical(path))
}

/// `.` dropped and `name/..` folded, without touching the file system.
fn lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir
                if matches!(
                    out.components().next_back(),
                    Some(std::path::Component::Normal(_))
                ) =>
            {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Why [`read_text_file`] failed: the I/O error's kind and a plain reason.
pub(crate) type ReadFail = (std::io::ErrorKind, &'static str);

pub(crate) fn read_text_file(path: &Path) -> std::result::Result<Vec<u8>, ReadFail> {
    use std::io::{ErrorKind, Read};
    let f = std::fs::File::open(path).map_err(|e| (e.kind(), "cannot open"))?;
    let meta = f.metadata().map_err(|e| (e.kind(), "cannot open"))?;
    if !meta.is_file() {
        return Err((ErrorKind::InvalidInput, "is not a regular file"));
    }
    let too_large = (
        ErrorKind::FileTooLarge,
        "is larger than MAX_BRAIN_TEXT_BYTES",
    );
    if meta.len() > MAX_BRAIN_TEXT_BYTES as u64 {
        return Err(too_large);
    }
    let mut buf = Vec::new();
    f.take(MAX_BRAIN_TEXT_BYTES as u64 + 1)
        .read_to_end(&mut buf)
        .map_err(|e| (e.kind(), "cannot be read"))?;
    if buf.len() > MAX_BRAIN_TEXT_BYTES {
        return Err(too_large);
    }
    Ok(buf)
}

/// One line of the composed brain and where it came from.
#[derive(Clone, Debug)]
pub(crate) struct SrcLine {
    pub text: String,
    /// `None` for the top file, else the included file's name as written.
    pub file: Option<String>,
    /// 1-based line in that file.
    pub line: usize,
    /// For a line from an included file: the `include` line in the top file.
    pub top_line: usize,
}

fn err(line: usize, msg: impl Into<String>) -> CoreError {
    CoreError::FileSyntax {
        file: "brain",
        line,
        msg: msg.into(),
    }
}

fn code(text: &str) -> &str {
    text.split('#').next().unwrap_or("")
}

/// Resolve `include`, `const` and `override action` in `text`.
/// `dir` is the folder of the file (`None`: `include` is refused).
/// `dir` is also the include root: no include may leave it.
pub(crate) fn compose(text: &str, dir: Option<&Path>) -> Result<Vec<SrcLine>> {
    let mut stack = Vec::new();
    let mut budget = MAX_BRAIN_TEXT_BYTES;
    let root = dir.and_then(canonical);
    let lines = expand(
        root.as_deref(),
        text,
        dir,
        None,
        0,
        0,
        &mut stack,
        &mut budget,
    )?;
    let lines = substitute_consts(lines)?;
    apply_overrides(lines)
}

/// Whether `canon` (from [`canonical`]) lies inside the canonical include
/// `root`. A lexical path (no `canonicalize`) that still holds a `..`
/// reaches above where it started and is refused too.
fn inside(root: Option<&Path>, canon: &Path) -> bool {
    let up = canon
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir));
    !up && root.is_some_and(|r| canon.starts_with(r))
}

/// `root`: the canonical include root (see [`compose`]).
#[allow(clippy::too_many_arguments)]
fn expand(
    root: Option<&Path>,
    text: &str,
    dir: Option<&Path>,
    file: Option<&str>,
    top_line: usize,
    depth: usize,
    stack: &mut Vec<PathBuf>,
    budget: &mut usize,
) -> Result<Vec<SrcLine>> {
    let mut out = Vec::new();
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    for (i, raw) in text.lines().enumerate() {
        let ln = i + 1;
        let at = if file.is_none() { ln } else { top_line };
        let mut words = code(raw).split_whitespace();
        if words.next() == Some("include") {
            let place = |m: String| match file {
                None => err(at, m),
                Some(f) => err(at, format!("{f} line {ln}: {m}")),
            };
            let (Some(name), None) = (words.next(), words.next()) else {
                return Err(place("expected 'include <file>'".into()));
            };
            let Some(dir) = dir else {
                return Err(place(
                    "'include' needs a brain file on disk (load it with Brain::load_path or ekt_brain_load_file)".into(),
                ));
            };
            if depth + 1 > MAX_INCLUDE_DEPTH {
                return Err(place(format!(
                    "includes nest deeper than {MAX_INCLUDE_DEPTH}"
                )));
            }
            let outside = || {
                place(format!(
                    "'{name}' is outside the brain's folder: an include must name a file in the \
                     folder of the brain being loaded or below it (no absolute path, no '..' above it)"
                ))
            };
            if Path::new(name).has_root()
                || Path::new(name)
                    .components()
                    .any(|c| matches!(c, std::path::Component::Prefix(_)))
            {
                return Err(outside());
            }
            let path = dir.join(name);
            let canon = canonical(&path).ok_or_else(|| place(format!("cannot open '{name}'")))?;
            if !inside(root, &canon) {
                return Err(outside());
            }
            if stack.contains(&canon) {
                return Err(place(format!("'{name}' includes itself")));
            }
            let body = read_text_file(&canon).map_err(|(_, m)| place(format!("'{name}' {m}")))?;
            let body = String::from_utf8(body)
                .map_err(|_| place(format!("cannot read '{name}' as text")))?;
            stack.push(canon.clone());
            let sub_dir = canon.parent().map(Path::to_path_buf);
            let shown = match file {
                None => name.to_owned(),
                Some(f) => format!("{f} > {name}"),
            };
            let inner = expand(
                root,
                &body,
                sub_dir.as_deref(),
                Some(&shown),
                at,
                depth + 1,
                stack,
                budget,
            )?;
            stack.pop();
            out.extend(inner);
            continue;
        }
        // Each line costs its bytes and its newline.
        *budget = budget
            .checked_sub(raw.len() + 1)
            .ok_or_else(|| err(at, too_big()))?;
        out.push(SrcLine {
            text: raw.to_owned(),
            file: file.map(str::to_owned),
            line: ln,
            top_line: at,
        });
    }
    Ok(out)
}

/// Error at a composed line, pointing into its file.
pub(crate) fn err_at(l: &SrcLine, msg: impl Into<String>) -> CoreError {
    match &l.file {
        None => err(l.line, msg),
        Some(f) => err(l.top_line, format!("{f} line {}: {}", l.line, msg.into())),
    }
}

fn substitute_consts(lines: Vec<SrcLine>) -> Result<Vec<SrcLine>> {
    let mut consts: Vec<(String, String)> = Vec::new();
    let mut out = Vec::with_capacity(lines.len());
    // Substituting may lengthen lines; the whole text stays under the bound.
    let mut total: usize = lines.iter().map(|l| l.text.len() + 1).sum();
    for mut l in lines {
        let c = code(&l.text);
        let mut words = c.split_whitespace();
        if words.next() == Some("const") {
            let rest: Vec<&str> = words.collect();
            let [name, "=", value] = rest[..] else {
                return Err(err_at(&l, "expected 'const <NAME> = <number>'"));
            };
            if !name
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
            {
                return Err(err_at(
                    &l,
                    format!("const name '{name}' may only use letters, digits and '_'"),
                ));
            }
            if value.len() > MAX_CONST_BYTES {
                return Err(err_at(
                    &l,
                    format!("const {name} is longer than {MAX_CONST_BYTES} bytes"),
                ));
            }
            if value.parse::<f32>().map_or(true, |v| !v.is_finite()) {
                return Err(err_at(
                    &l,
                    format!("const {name} needs a number, got '{value}'"),
                ));
            }
            if consts.iter().any(|(n, _)| n == name) {
                return Err(err_at(&l, format!("const {name} is defined twice")));
            }
            consts.push((name.to_owned(), value.to_owned()));
            continue;
        }
        if c.contains('$') {
            let comment = &l.text[c.len()..];
            let mut s = String::with_capacity(l.text.len());
            let mut rest = c;
            while let Some(at) = rest.find('$') {
                s.push_str(&rest[..at]);
                let tail = &rest[at + 1..];
                let n = tail
                    .find(|ch: char| !(ch.is_ascii_alphanumeric() || ch == '_'))
                    .unwrap_or(tail.len());
                let name = &tail[..n];
                let Some((_, v)) = consts.iter().find(|(k, _)| k == name) else {
                    return Err(err_at(&l, format!("unknown const '${name}' (define it with 'const {name} = <number>' above)")));
                };
                s.push_str(v);
                if total - l.text.len() + s.len() > MAX_BRAIN_TEXT_BYTES {
                    return Err(err_at(&l, too_big()));
                }
                rest = &tail[n..];
            }
            s.push_str(rest);
            s.push_str(comment);
            total = total - l.text.len() + s.len();
            if total > MAX_BRAIN_TEXT_BYTES {
                return Err(err_at(&l, too_big()));
            }
            l.text = s;
        }
        out.push(l);
    }
    Ok(out)
}

/// The key of a line inside an action block.
fn key(text: &str) -> Option<String> {
    let mut w = code(text).split_whitespace();
    let first = w.next()?;
    Some(match first {
        "feature" | "target" | "consider" | "remember" | "need" => {
            format!("{first} {}", w.next().unwrap_or(""))
        }
        _ => first.to_owned(),
    })
}

/// A block starts at a line whose first word is one of these, at column 0.
fn starts_block(text: &str) -> bool {
    let t = code(text);
    !t.starts_with(char::is_whitespace)
        && matches!(
            t.split_whitespace().next(),
            Some("action" | "goal" | "style" | "override")
        )
}

fn apply_overrides(lines: Vec<SrcLine>) -> Result<Vec<SrcLine>> {
    if !lines
        .iter()
        .any(|l| code(&l.text).trim_start().starts_with("override"))
    {
        return Ok(lines);
    }
    // The output as blocks: block 0 holds the lines before the first block,
    // every other block starts at a block line and runs to the next one.
    // Each action's first block is indexed by name and each override indexes
    // its block's keys, so the work is linear in the lines, however long or
    // many the overrides.
    let mut blocks: Vec<Vec<SrcLine>> = vec![Vec::new()];
    let mut actions: HashMap<String, usize> = HashMap::new();
    let mut i = 0;
    while i < lines.len() {
        let l = &lines[i];
        let c = code(&l.text);
        let mut w = c.split_whitespace();
        if w.next() == Some("override") {
            let (Some("action"), Some(name), None) = (w.next(), w.next(), w.next()) else {
                return Err(err_at(l, "expected 'override action <name>'"));
            };
            let b = *actions.get(name).ok_or_else(|| {
                // Sorted first: the map's own order changes from run to
                // run, and the hint must not.
                let mut known: Vec<&String> = actions.keys().collect();
                known.sort();
                let hint = crate::suggest::did_you_mean(
                    name,
                    known,
                    " (declare it, or include the file that does, first)",
                );
                err_at(l, format!("override of unknown action '{name}'{hint}"))
            })?;
            let block = &mut blocks[b];
            // First line of each key in the block (after its 'action' line).
            let mut keys: HashMap<String, usize> = HashMap::new();
            for (j, o) in block.iter().enumerate().skip(1) {
                if let Some(k) = key(&o.text) {
                    keys.entry(k).or_insert(j);
                }
            }
            i += 1;
            while i < lines.len() && !starts_block(&lines[i].text) {
                let nl = lines[i].clone();
                if let Some(k) = key(&nl.text) {
                    match keys.get(&k) {
                        Some(&j) => block[j] = nl,
                        None => {
                            keys.insert(k, block.len());
                            block.push(nl);
                        }
                    }
                }
                i += 1;
            }
            continue;
        }
        if starts_block(&l.text) {
            let mut bw = c.split_whitespace();
            if let (Some("action"), Some(name)) = (bw.next(), bw.next()) {
                actions.entry(name.to_owned()).or_insert(blocks.len());
            }
            blocks.push(Vec::new());
        }
        // `blocks` starts with block 0, so there is always a last one.
        if let Some(b) = blocks.last_mut() {
            b.push(l.clone());
        }
        i += 1;
    }
    Ok(blocks.into_iter().flatten().collect())
}

#[cfg(test)]
mod tests {
    //! Regressions found by fuzzing the composer (`fuzz/`, target `compose`).

    use super::*;
    use crate::Brain;

    const BASE: &str = include_str!("../../../examples/sample_role.brain");

    #[test]
    fn lexical_paths_fold_dot_and_dot_dot() {
        assert_eq!(
            lexical(Path::new(
                "/w/crates/core/../../examples/roles/./../sample.brain"
            )),
            PathBuf::from("/w/examples/sample.brain")
        );
        assert_eq!(lexical(Path::new("../a/../b")), PathBuf::from("../b"));
    }

    fn scratch(name: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("ekit-compose-unit-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn msg(e: CoreError) -> String {
        match e {
            CoreError::FileSyntax { msg, .. } => msg,
            other => format!("{other}"),
        }
    }

    /// `include /dev/zero` read until memory ran out, and `include` of a
    /// FIFO (or `/dev/stdin`) blocked forever: only a regular file is read,
    /// and only inside the include root.
    #[cfg(unix)]
    #[test]
    fn include_of_a_device_is_refused_without_reading_it() {
        let d = scratch("device");
        std::fs::write(d.join("a.brain"), "include /dev/zero\n").unwrap();
        let e = msg(Brain::load_path(&d.join("a.brain")).unwrap_err());
        assert!(e.contains("outside the brain's folder"), "{e}");
        // Inside the root, a folder (or any non-file) is not read either.
        std::fs::create_dir_all(d.join("sub")).unwrap();
        std::fs::write(d.join("b.brain"), "include sub\n").unwrap();
        let e = msg(Brain::load_path(&d.join("b.brain")).unwrap_err());
        assert!(e.contains("not a regular file"), "{e}");
        // The top file itself too.
        assert!(Brain::load_path(Path::new("/dev/zero")).is_err());
    }

    /// Includes cannot leave the folder of the brain being loaded: no
    /// absolute path, no `..` above it, no link out of it.
    #[test]
    fn includes_are_confined_to_the_root_brains_folder() {
        let d = scratch("confine");
        let root = d.join("mod");
        std::fs::create_dir_all(root.join("shared")).unwrap();
        std::fs::write(d.join("secret.brain"), BASE).unwrap();
        std::fs::write(root.join("shared/base.brain"), BASE).unwrap();
        let load = |body: &str| {
            std::fs::write(root.join("role.brain"), body).unwrap();
            Brain::load_path(&root.join("role.brain"))
        };
        // Below the root, and `..` that stays inside it, are fine.
        assert!(load("include shared/base.brain\n").is_ok());
        assert!(load("include shared/../shared/base.brain\n").is_ok());
        // A nested include may go up again, as long as it stays inside.
        std::fs::write(
            root.join("shared/up.brain"),
            "include ../shared/base.brain\n",
        )
        .unwrap();
        assert!(load("include shared/up.brain\n").is_ok());
        let mut bodies = vec![
            "include ../secret.brain\n".to_owned(),
            "include shared/../../secret.brain\n".to_owned(),
        ];
        // An absolute path (when the temp folder's has no space to split on).
        let abs = d.join("secret.brain").display().to_string();
        if !abs.contains(char::is_whitespace) {
            bodies.push(format!("include {abs}\n"));
        }
        for body in bodies {
            let e = msg(load(&body).unwrap_err());
            assert!(e.contains("outside the brain's folder"), "{body}: {e}");
        }
        // A nested file cannot escape either.
        std::fs::write(
            root.join("shared/out.brain"),
            "include ../../secret.brain\n",
        )
        .unwrap();
        let e = msg(load("include shared/out.brain\n").unwrap_err());
        assert!(e.contains("outside the brain's folder"), "{e}");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(d.join("secret.brain"), root.join("link.brain")).unwrap();
            let e = msg(load("include link.brain\n").unwrap_err());
            assert!(e.contains("outside the brain's folder"), "{e}");
        }
    }

    /// A file that includes another many times, nested, grew exponentially
    /// (16 includes, 4 deep: 65536 copies of the base, ~240 MB).
    #[test]
    fn include_fan_out_is_bounded() {
        let d = scratch("fanout");
        std::fs::write(d.join("e.brain"), BASE).unwrap();
        for (f, inner) in [("d", "e"), ("c", "d"), ("b", "c"), ("a", "b")] {
            let body = format!("include {inner}.brain\n").repeat(16);
            std::fs::write(d.join(format!("{f}.brain")), body).unwrap();
        }
        let e = msg(Brain::load_path(&d.join("a.brain")).unwrap_err());
        assert!(e.contains("larger than"), "{e}");
    }

    /// A long `const` used many times grew the text quadratically (a 60 KB
    /// file became 400 MB; a 1 MB one would have asked for 125 GB).
    #[test]
    fn const_expansion_is_bounded() {
        let long = format!("0.{}1", "0".repeat(20_000));
        let text = format!("const A = {long}\nfeatures = {}\n", "$A".repeat(20_000));
        let e = msg(Brain::from_text(&text).unwrap_err());
        assert!(e.contains("longer than"), "{e}");
        let text = format!("const A = 1.00000000000000000000000000000000000000000000000000000000000\nfeatures = {}\n", "$A".repeat(40_000));
        let e = msg(Brain::from_text(&text).unwrap_err());
        assert!(e.contains("larger than"), "{e}");
    }

    #[test]
    fn text_over_the_bound_is_refused() {
        let text = format!("{BASE}\n{}", "#\n".repeat(MAX_BRAIN_TEXT_BYTES / 2));
        let e = msg(Brain::from_text(&text).unwrap_err());
        assert!(e.contains("larger than"), "{e}");
    }

    /// An `override action` with many new keys resolves in time linear in
    /// its lines (a quadratic rescan would take minutes on a 1 MB file) and
    /// gives the same brain as a plain rescan for ordinary overrides.
    #[test]
    fn a_long_override_block_is_linear() {
        let mut text = format!("{BASE}override action flee\n");
        let mut i = 0;
        while text.len() < 300_000 {
            text.push_str(&format!("  k{i} 1\n"));
            i += 1;
        }
        let t = std::time::Instant::now();
        let lines = compose(&text, None).unwrap();
        assert!(lines.len() > i);
        assert!(t.elapsed() < std::time::Duration::from_secs(20));
        // Many overrides of one action, each replacing one key: the last wins.
        let mut text = BASE.to_owned();
        for k in 0..2000 {
            text.push_str(&format!("override action flee\n  bias {k}\n"));
        }
        let lines = compose(&text, None).unwrap();
        let bias: Vec<&str> = lines
            .iter()
            .filter(|l| l.text.trim_start().starts_with("bias 1999"))
            .map(|l| l.text.as_str())
            .collect();
        assert_eq!(bias.len(), 1);
    }
}
