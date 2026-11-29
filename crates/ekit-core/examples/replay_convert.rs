//! Convert a replay file between the compact format 13 and the older
//! formats (`spec/replay-v13.md` section 4), for tools that read only
//! formats 1 to 12.
//!
//! `cargo run --release -p ekit-core --example replay_convert -- expand IN OUT`
//! writes the format the format-12 writer would have written (6 to 12);
//! `... -- upgrade IN OUT` writes format 13. Both refuse a file the reader
//! refuses, and print the sizes.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [how, input, output] = args.as_slice() else {
        eprintln!("usage: replay_convert expand|upgrade IN OUT");
        std::process::exit(2);
    };
    let bytes = std::fs::read(input).unwrap_or_else(|e| {
        eprintln!("{input}: {e}");
        std::process::exit(1);
    });
    let out = match how.as_str() {
        "expand" => ekit_core::expand_replay(&bytes),
        "upgrade" => ekit_core::upgrade_replay(&bytes),
        _ => {
            eprintln!("usage: replay_convert expand|upgrade IN OUT");
            std::process::exit(2);
        }
    }
    .unwrap_or_else(|e| {
        eprintln!("{input}: {e}");
        std::process::exit(1);
    });
    if let Err(e) = std::fs::write(output, &out) {
        eprintln!("{output}: {e}");
        std::process::exit(1);
    }
    let version = |b: &[u8]| u32::from_le_bytes(b[8..12].try_into().unwrap());
    println!(
        "{input} (format {}, {} bytes) -> {output} (format {}, {} bytes)",
        version(&bytes),
        bytes.len(),
        version(&out),
        out.len()
    );
}
