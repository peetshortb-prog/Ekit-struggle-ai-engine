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

use std::path::{Path, PathBuf};

use crate::error::{CoreError, Result};

/// Deepest `include` chain.
pub const MAX_INCLUDE_DEPTH: usize = 8;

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
pub(crate) fn compose(text: &str, dir: Option<&Path>) -> Result<Vec<SrcLine>> {
    let mut stack = Vec::new();
    let lines = expand(text, dir, None, 0, 0, &mut stack)?;
    let lines = substitute_consts(lines)?;
    apply_overrides(lines)
}

fn expand(
    text: &str,
    dir: Option<&Path>,
    file: Option<&str>,
    top_line: usize,
    depth: usize,
    stack: &mut Vec<PathBuf>,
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
                    "'include' needs a brain file on disk (load it with Brain::load_path or vdk_brain_load_file)".into(),
                ));
            };
            if depth + 1 > MAX_INCLUDE_DEPTH {
                return Err(place(format!(
                    "includes nest deeper than {MAX_INCLUDE_DEPTH}"
                )));
            }
            let path = dir.join(name);
            let canon = path
                .canonicalize()
                .map_err(|_| place(format!("cannot open '{name}'")))?;
            if stack.contains(&canon) {
                return Err(place(format!("'{name}' includes itself")));
            }
            let body = std::fs::read_to_string(&canon)
                .map_err(|_| place(format!("cannot read '{name}' as text")))?;
            stack.push(canon.clone());
            let sub_dir = canon.parent().map(Path::to_path_buf);
            let shown = match file {
                None => name.to_owned(),
                Some(f) => format!("{f} > {name}"),
            };
            let inner = expand(
                &body,
                sub_dir.as_deref(),
                Some(&shown),
                at,
                depth + 1,
                stack,
            )?;
            stack.pop();
            out.extend(inner);
            continue;
        }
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
                rest = &tail[n..];
            }
            s.push_str(rest);
            s.push_str(comment);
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
        "feature" | "target" | "consider" | "remember" => {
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
    let mut out: Vec<SrcLine> = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        let l = &lines[i];
        let c = code(&l.text);
        let mut w = c.split_whitespace();
        if w.next() == Some("override") {
            let (Some("action"), Some(name), None) = (w.next(), w.next(), w.next()) else {
                return Err(err_at(l, "expected 'override action <name>'"));
            };
            // The action's block so far: from its 'action' line to the next block.
            let start = out
                .iter()
                .position(|o| {
                    let mut ow = code(&o.text).split_whitespace();
                    starts_block(&o.text) && ow.next() == Some("action") && ow.next() == Some(name)
                })
                .ok_or_else(|| err_at(l, format!("override of unknown action '{name}' (declare it, or include the file that does, first)")))?;
            let mut end = start + 1;
            while end < out.len() && !starts_block(&out[end].text) {
                end += 1;
            }
            i += 1;
            while i < lines.len() && !starts_block(&lines[i].text) {
                let nl = lines[i].clone();
                if let Some(k) = key(&nl.text) {
                    match (start + 1..end).find(|&j| key(&out[j].text).as_deref() == Some(&k)) {
                        Some(j) => out[j] = nl,
                        None => {
                            out.insert(end, nl);
                            end += 1;
                        }
                    }
                }
                i += 1;
            }
            continue;
        }
        out.push(l.clone());
        i += 1;
    }
    Ok(out)
}
