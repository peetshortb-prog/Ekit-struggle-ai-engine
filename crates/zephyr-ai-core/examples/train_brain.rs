//! The offline training job (build-order step 8, on request): turn a
//! training log written by the game into a new, still readable brain file.
//!
//! `cargo run -p zephyr-ai-core --example train_brain -- <log.uaetrain> <in.brain> <out.brain> [learning_rate] [passes] [max_change]`
//!
//! Run it outside the game. Install the result only through the hot-swap
//! (`zai_slots_stage_files`), which replays a held-out batch and keeps the
//! old brain if the new one fails. Then diff `in.brain` against `out.brain`:
//! every change is one weight on one line.

use std::path::Path;

use zephyr_ai_core::{train_file, TrainOptions};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!(
            "usage: train_brain <log.uaetrain> <in.brain> <out.brain> [learning_rate=0.01] [passes=1] [max_change=1.0]"
        );
        std::process::exit(2);
    }
    let num = |i: usize, d: f32| args.get(i).map_or(d, |s| s.parse().unwrap_or(d));
    let opts = TrainOptions {
        learning_rate: num(4, 0.01),
        passes: args.get(5).map_or(1, |s| s.parse().unwrap_or(1)),
        max_change: num(6, 1.0),
    };
    match train_file(
        Path::new(&args[1]),
        Path::new(&args[2]),
        Path::new(&args[3]),
        opts,
    ) {
        Ok(r) => {
            println!(
                "trained {} of {} rows ({} skipped, {} dropped before the file was written) in {} pass(es); \
                 mean reward {:.4}; {} weights changed, largest change {:.4}; wrote {}",
                r.rows_used,
                r.rows,
                r.rows_skipped,
                r.dropped_before,
                r.passes,
                r.mean_reward,
                r.weights_changed,
                r.max_abs_change,
                args[3]
            );
        }
        Err(e) => {
            eprintln!("train_brain: {e}");
            std::process::exit(1);
        }
    }
}
