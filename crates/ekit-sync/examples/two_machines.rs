//! Two lockstep machines run the same little RTS for 300 ticks: workers walk
//! to a gold mine, mine one gold each when the mine has some, and walk back.
//! Machine A updates its workers in id order. Machine B has the planted bug
//! real games ship: it updates them by iterating a `HashMap`, whose order
//! depends on the hasher's seed (`std`'s `RandomState` is seeded per process,
//! so two players' machines iterate differently). Nothing differs until two
//! workers reach the mine on the same tick with one gold left: then the
//! other worker gets it.
//!
//! Both machines record their state with the sync tracer (positions, gold,
//! the mine, the RNG) in id order, and the tracer names the tick, channel,
//! entity and both values where they part ways.
//!
//! ```text
//! cargo run -p ekit-sync --example two_machines [out-dir]
//! ```
//!
//! With `out-dir`, the two logs are written there as `machine_a.ekitsync`
//! and `machine_b.ekitsync`, to compare again with
//! `ekit_sync::first_divergence` or `ekt_sync_first_divergence` (the
//! Workbench's `ekit-check --first-divergence` and `ekit-view --sync` do
//! not read `.ekitsync` files in this release).

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

use ekit_sync::{first_divergence, Found, SyncFile, SyncLog, SyncOptions, NO_ENTITY};

const POSITIONS: u32 = 1;
const GOLD: u32 = 2;
const MINE: u32 = 3;
const RNG: u32 = 4;

/// A hasher seeded like `RandomState`, but with a seed we choose, so the
/// example prints the same thing on every run.
#[derive(Clone, Copy)]
struct Seeded(u64);

struct SeededHasher(u64);

impl Hasher for SeededHasher {
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^ (h >> 33)
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    }
}

impl BuildHasher for Seeded {
    type Hasher = SeededHasher;
    fn build_hasher(&self) -> SeededHasher {
        SeededHasher(self.0)
    }
}

#[derive(Clone, Copy)]
struct Worker {
    pos: [f32; 2],
    carrying: bool,
    gold: u32,
}

const MINE_POS: [f32; 2] = [0.0, 0.0];
const BASE_POS: [f32; 2] = [40.0, 0.0];

struct World {
    workers: HashMap<u32, Worker, Seeded>,
    mine: u32,
    rng: u64,
    /// Iterate the map (the bug) instead of sorted ids.
    hash_order: bool,
}

impl World {
    fn new(seed: u64, hash_order: bool) -> Self {
        let mut workers = HashMap::with_hasher(Seeded(seed));
        for id in 0..12u32 {
            // Spread along the road, so they meet at the mine now and then.
            let x = 4.0 + (id as f32) * 3.0;
            workers.insert(
                id,
                Worker {
                    pos: [x, (id % 3) as f32],
                    carrying: false,
                    gold: 0,
                },
            );
        }
        Self {
            workers,
            mine: 0,
            rng: 0x2545_f491_4f6c_dd1d,
            hash_order,
        }
    }

    fn next_rng(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng
    }

    fn step(&mut self, tick: u64) {
        // The mine yields one gold every third tick.
        if tick.is_multiple_of(3) {
            self.mine += 1;
        }
        let _ = self.next_rng();
        let ids: Vec<u32> = if self.hash_order {
            self.workers.keys().copied().collect()
        } else {
            let mut v: Vec<u32> = self.workers.keys().copied().collect();
            v.sort_unstable();
            v
        };
        for id in ids {
            let w = self.workers.get_mut(&id).unwrap();
            let goal = if w.carrying { BASE_POS } else { MINE_POS };
            let (dx, dy) = (goal[0] - w.pos[0], goal[1] - w.pos[1]);
            let d = (dx * dx + dy * dy).sqrt();
            if d <= 1.0 {
                if w.carrying {
                    w.carrying = false;
                    w.gold += 1;
                } else if self.mine > 0 {
                    // First come, first served: the update order decides.
                    self.mine -= 1;
                    w.carrying = true;
                }
            } else {
                let s = 1.25f32.min(d) / d;
                w.pos[0] += dx * s;
                w.pos[1] += dy * s;
            }
        }
    }

    fn record(&self, log: &mut SyncLog, tick: u64) {
        log.begin_tick(tick).unwrap();
        // Record in a canonical order (sorted ids), never in container order.
        let mut ids: Vec<&u32> = self.workers.keys().collect();
        ids.sort_unstable();
        for &id in ids {
            let w = &self.workers[&id];
            log.record_f32s(POSITIONS, u64::from(id), &w.pos).unwrap();
            log.record_u32(GOLD, u64::from(id), w.gold + u32::from(w.carrying))
                .unwrap();
        }
        log.record_u32(MINE, NO_ENTITY, self.mine).unwrap();
        log.record_u64(RNG, NO_ENTITY, self.rng).unwrap();
        log.end_tick().unwrap();
    }
}

fn machine(seed: u64, hash_order: bool) -> (Vec<u8>, Vec<u64>) {
    let mut world = World::new(seed, hash_order);
    let mut log = SyncLog::new(SyncOptions {
        capacity_bytes: 1 << 20,
        ring_ticks: 0,
        flags: 0,
    })
    .unwrap();
    log.name_channel(POSITIONS, "positions").unwrap();
    log.name_channel(GOLD, "gold").unwrap();
    log.name_channel(MINE, "mine").unwrap();
    log.name_channel(RNG, "rng").unwrap();
    let mut hashes = Vec::new();
    for tick in 0..300 {
        world.step(tick);
        world.record(&mut log, tick);
        hashes.push(log.last_tick_hash());
    }
    (log.to_vec(), hashes)
}

fn main() {
    let (a, ha) = machine(1, false);
    let (b, hb) = machine(0x5eed, true);
    // What a lockstep game exchanges every tick: one u64.
    let first_bad = ha.iter().zip(&hb).position(|(x, y)| x != y);
    println!(
        "per-tick hashes: {}",
        match first_bad {
            Some(t) => format!("first mismatch at tick {t}"),
            None => "all 300 agree".to_owned(),
        }
    );
    if let Some(dir) = std::env::args().nth(1) {
        std::fs::create_dir_all(&dir).unwrap();
        for (name, bytes) in [("machine_a.ekitsync", &a), ("machine_b.ekitsync", &b)] {
            let p = std::path::Path::new(&dir).join(name);
            std::fs::write(&p, bytes).unwrap();
            println!("wrote {} ({} bytes)", p.display(), bytes.len());
        }
    }
    let (fa, fb) = (SyncFile::parse(&a).unwrap(), SyncFile::parse(&b).unwrap());
    let d = first_divergence(&fa, &fb);
    print!(
        "{}",
        d.to_text(
            &fa,
            &fb,
            "machine A (id order)",
            "machine B (hash map order)"
        )
    );
    // The proof: the tracer found the tick the hashes first disagree at, on
    // the gold channel (who got the contested gold), not on positions.
    assert_eq!(d.found, Found::Diverged);
    assert_eq!(Some(d.tick as usize), first_bad);
    assert_eq!(fa.channel_name(d.channel), Some("gold"));
    assert!(d.entity.0.is_some() && d.values.is_some());
    assert_eq!(d.by_channel[0].channel, GOLD);
}
