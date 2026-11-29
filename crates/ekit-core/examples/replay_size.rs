//! Where a replay file's bytes go, and what recording costs: the
//! measurements behind `spec/replay-v13.md`.
//!
//! `cargo run --release -p ekit-core --example replay_size -- groups <file>...`
//! prints, for each replay file, the bytes per row of each field group as
//! format 12 stores them, how many of those words are not 0 and how many
//! differ from the same row of the previous record of the same kind.
//!
//! `cargo run --release -p ekit-core --example replay_size -- record`
//! records the synthetic RTS battle (`examples/common/rts.rs`) with
//! `ReplayLog::record_think` at 2,000 and 10,000 rows for `EKT_TICKS` ticks
//! (default 300) and the worst case at 10,000 rows, and prints the write
//! cost per tick (median, p99), the bytes per row of the written file and
//! the field-group table of the workload. Release build only for timings.
//!
//! `... -- compare <file>...` prints each file's bytes per row in the
//! older format and in format 13.

#[path = "common/rts.rs"]
mod rts;

use std::time::Instant;

use ekit_core::{
    Brain, CpuThinker, Decision, Inputs, ObservationAdapter, ReplayFile, ReplayLog, ReplayRecord,
    ThinkArgs, ThinkCall, ThinkOut,
};

/// One field group's words of one record (row-major).
struct Group {
    name: &'static str,
    words: Vec<u32>,
}

fn words_of<T>(v: &[T], per: usize) -> Vec<u32> {
    // SAFETY: only used on `#[repr(C)]` types of 4-byte fields; the first
    // `per` words of each element are read.
    let n = std::mem::size_of::<T>() / 4;
    let all = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u32>(), v.len() * n) };
    all.chunks_exact(n.max(1))
        .flat_map(|c| c[..per].iter().copied())
        .collect()
}

/// The record's field groups, in the order format 12 stores them.
fn groups(r: &ReplayRecord) -> (&'static str, Vec<Group>) {
    let rows = r.candidates.len();
    let mut g = Vec::new();
    let mut push = |name, words| g.push(Group { name, words });
    let inputs = match r.think.as_ref().and_then(|t| t.fixed.as_ref()) {
        Some(ekit_core::FixedRows::Q16_16(v)) => v.iter().map(|&x| x as u32).collect(),
        Some(ekit_core::FixedRows::Q48_16(v)) => v
            .iter()
            .flat_map(|&x| [x as u32, (x as u64 >> 32) as u32])
            .collect(),
        None => r.raw.iter().map(|x| x.to_bits()).collect(),
    };
    push(
        "header",
        vec![
            rows as u32,
            r.row_stride as u32,
            r.raw.len() as u32,
            r.state_version as u32,
            (r.state_version >> 32) as u32,
        ],
    );
    push("inputs", inputs);
    push("candidates", words_of(&r.candidates, 289));
    push("before", words_of(&r.before, 5));
    push("after", words_of(&r.after, 5));
    if let Some(m) = &r.modes {
        push("modes", words_of(m, 4));
    }
    if let Some((b, a)) = &r.squad {
        let mut w = words_of(b, 6);
        w.extend(words_of(a, 6));
        push("squad", w);
    }
    if let Some(rt) = &r.routine {
        let mut w = words_of(&rt.rows_in, 20);
        w.extend(words_of(&rt.rows_out, 20));
        w.extend(words_of(&rt.board, 8));
        push("routine", w);
    }
    let kind = if let Some(t) = &r.think {
        if let Some(runs) = &t.candidate_runs {
            push("cand runs", words_of(runs, 2));
            push("cand list", words_of(&t.candidate_list, 8));
        }
        if let Some(c) = &t.out_candidate {
            push("chosen", c.clone());
        }
        if let Some(o) = &t.outcomes {
            push("outcomes", o.clone());
        }
        "think"
    } else if r.routine.is_some() {
        "routine"
    } else if r.squad.is_some() {
        "squad"
    } else if r.life.is_some() {
        "life"
    } else {
        "plain"
    };
    if let Some(l) = &r.life {
        push("residents", l.residents.clone());
        push("life before", l.before.clone());
        push("life after", l.after.clone());
    }
    let mut p = Vec::new();
    for pr in &r.perception {
        p.extend_from_slice(&pr.memory_words);
        p.extend(words_of(
            &pr.inputs,
            std::mem::size_of_val(&pr.inputs[0]) / 4,
        ));
    }
    if !p.is_empty() {
        push("perception", p);
    }
    push(
        "report",
        vec![
            r.report.rows_processed,
            r.report.rows_failed,
            r.report.rows_no_legal,
            r.report.trace_count,
            r.report.used_gpu,
            r.report.reserved,
            r.report.measured_cpu_ns as u32,
            (r.report.measured_cpu_ns >> 32) as u32,
            r.report.state_version as u32,
            (r.report.state_version >> 32) as u32,
        ],
    );
    (kind, g)
}

#[derive(Default, Clone)]
struct Stat {
    words: u64,
    nonzero: u64,
    changed: u64,
}

/// Field-group statistics over a sequence of records.
#[derive(Default)]
struct Groups {
    order: Vec<&'static str>,
    stats: std::collections::BTreeMap<&'static str, Stat>,
    prev: std::collections::BTreeMap<(&'static str, &'static str), Vec<u32>>,
    rows: u64,
    records: u64,
}

impl Groups {
    fn add(&mut self, r: &ReplayRecord) {
        let (kind, gs) = groups(r);
        self.rows += r.candidates.len() as u64;
        self.records += 1;
        for g in gs {
            if !self.order.contains(&g.name) {
                self.order.push(g.name);
            }
            let s = self.stats.entry(g.name).or_default();
            s.words += g.words.len() as u64;
            s.nonzero += g.words.iter().filter(|&&w| w != 0).count() as u64;
            let prev = self.prev.entry((kind, g.name)).or_default();
            s.changed += g
                .words
                .iter()
                .enumerate()
                .filter(|&(i, &w)| prev.get(i).copied().unwrap_or(0) != w)
                .count() as u64;
            *prev = g.words;
        }
    }

    fn print(&self, title: &str) {
        println!("\n{title}: {} records, {} rows", self.records, self.rows);
        println!("| group | bytes per row (format 12) | words not 0 | words changed since the previous record |");
        println!("|---|---:|---:|---:|");
        let rows = self.rows.max(1) as f64;
        let mut total = 0.0;
        for name in &self.order {
            let s = &self.stats[name];
            let w = s.words.max(1) as f64;
            let b = s.words as f64 * 4.0 / rows;
            total += b;
            println!(
                "| {name} | {b:.1} | {:.1} % | {:.1} % |",
                100.0 * s.nonzero as f64 / w,
                100.0 * s.changed as f64 / w
            );
        }
        println!("| **total** | **{total:.1}** | | |");
    }
}

fn file_groups(paths: &[String]) {
    for p in paths {
        let bytes = std::fs::read(p).unwrap();
        let file = ReplayFile::from_bytes(&bytes).unwrap();
        let mut g = Groups::default();
        file.records.iter().for_each(|r| g.add(r));
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        g.print(&format!(
            "{p} (format {version}, {} bytes, {:.1} bytes per row)",
            bytes.len(),
            bytes.len() as f64 / g.rows.max(1) as f64
        ));
    }
}

/// Each file in the older format (as the format-12 writer writes it) and
/// in format 13: bytes per row of each.
fn compare(paths: &[String]) {
    println!("| file | rows | format 12 bytes per row | format 13 bytes per row | ratio |");
    println!("|---|---:|---:|---:|---:|");
    for p in paths {
        let bytes = std::fs::read(p).unwrap();
        let compact = ekit_core::upgrade_replay(&bytes).unwrap();
        let old = ekit_core::expand_replay(&compact).unwrap();
        let file = ReplayFile::from_bytes(&compact).unwrap();
        let rows: usize = file.records.iter().map(|r| r.candidates.len()).sum();
        let name = std::path::Path::new(p)
            .file_name()
            .unwrap()
            .to_string_lossy();
        println!(
            "| {name} | {rows} | {:.1} | {:.1} | {:.1}x |",
            old.len() as f64 / rows as f64,
            compact.len() as f64 / rows as f64,
            old.len() as f64 / compact.len() as f64
        );
    }
}

fn load() -> (Brain, ObservationAdapter) {
    let brain = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
    let ad = ObservationAdapter::from_text(
        include_str!("../../../examples/sample_role.adapter"),
        &brain,
    )
    .unwrap();
    (brain, ad)
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// Record `ticks` ticks of the workload with `record_think`; print the
/// cost and the file's size; return the field-group table of the ticks.
fn record(label: &str, rows: usize, ticks: u64, worst: bool, ring: usize) -> Groups {
    let (brain, ad) = load();
    let mut world = rts::Rts::new(rows, brain.action_count(), 0x5eed_0013 + rows as u64, worst);
    let mut th = CpuThinker::new(&brain, rows as u32, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, ring, rows as u32).unwrap();
    let mut live = vec![Decision::default(); rows];
    let mut ms = Vec::with_capacity(ticks as usize);
    let mut g = Groups::default();
    for t in 0..ticks {
        world.step(&live);
        let before = live.clone();
        let args = ThinkArgs::new(&world.npcs, world.raw.as_slice())
            .adapter(&ad, rts::FIELDS)
            .state_version(t);
        let rep = th.think(&brain, args, ThinkOut::new(&mut live)).unwrap();
        let call = ThinkCall::new(
            t,
            Inputs::F32(&world.raw),
            rts::FIELDS,
            &world.npcs,
            &before,
            &live,
            &rep,
        );
        let t0 = Instant::now();
        log.record_think(&call).unwrap();
        ms.push(t0.elapsed().as_secs_f64() * 1e3);
        // The same record as a reader sees it, for the group table.
        g.add(&ReplayRecord {
            state_version: t,
            raw: world.raw.clone(),
            row_stride: rts::FIELDS,
            candidates: world.npcs.clone(),
            before,
            after: live.clone(),
            report: rep,
            modes: None,
            perception: Vec::new(),
            squad: None,
            routine: None,
            life: None,
            life_ops: Vec::new(),
            think: None,
        });
    }
    let t0 = Instant::now();
    let bytes = log.to_bytes();
    let write_ms = t0.elapsed().as_secs_f64() * 1e3;
    let held = log.records();
    // Every 32nd call is a key frame while the ring holds its group.
    let mut keys: Vec<f64> = ms.iter().step_by(32).copied().collect();
    let key = pct(&mut keys, 0.5);
    let max = ms.iter().copied().fold(0.0, f64::max);
    let median = pct(&mut ms, 0.5);
    let p99 = pct(&mut ms, 0.99);
    println!(
        "| {label} | {rows} | {ticks} | {held} | {} | {:.1} | {median:.3} | {p99:.3} | {max:.3} | {key:.3} | {write_ms:.0} |",
        bytes.len(),
        bytes.len() as f64 / (held as f64 * rows as f64),
    );
    g
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("groups") => file_groups(&args[1..]),
        Some("compare") => compare(&args[1..]),
        Some("record") => {
            let ticks: u64 = std::env::var("EKT_TICKS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(300);
            let ring: usize = std::env::var("EKT_RING_MIB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1024)
                << 20;
            println!(
                "replay_size ({} build), ring {} MiB\n",
                if cfg!(debug_assertions) {
                    "DEBUG"
                } else {
                    "release"
                },
                ring >> 20
            );
            println!("| workload | rows | ticks | records held | file bytes | bytes per row | record ms median | record ms p99 | record ms max | every 32nd call ms | to_bytes ms |");
            println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
            // `EKT_ROWS=10000` runs only the realistic battle of that size.
            let only: Option<usize> = std::env::var("EKT_ROWS").ok().and_then(|v| v.parse().ok());
            let tables: Vec<_> = [
                ("realistic", 2_000, false),
                ("realistic", 10_000, false),
                ("worst case", 10_000, true),
            ]
            .into_iter()
            .filter(|&(_, rows, worst)| only.is_none_or(|o| o == rows && !worst))
            .map(|(label, rows, worst)| {
                (
                    format!("{label}, {rows} rows"),
                    record(label, rows, ticks, worst, ring),
                )
            })
            .collect();
            for (title, g) in &tables {
                g.print(title);
            }
        }
        _ => eprintln!("usage: replay_size groups|compare <file>... | replay_size record"),
    }
}
