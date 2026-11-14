# Mount & Blade II: Bannerlord: first measurements

One battle in a Bannerlord mod, measured once (2026-11-02), with the engine
off and on.

- **Measured:** the engine's decision time per frame, and the game's frame
  rate with the engine off and on.
- **Not measured yet:** the CPU model, repeated runs, and the mod after
  tuning. The mod was still being tuned, so later runs may differ.

These are not a benchmark of Fatelock; for those, see
[MEASUREMENTS.md](../MEASUREMENTS.md).

## Method

- Game: Bannerlord v1.4.8 with a Fatelock mod (not in this repository).
- Machine: a Windows PC. The CPU model was not recorded for this
  run; the next run will record it.
- The mod prints engine ms per frame, decisions per frame and game fps
  every 5 s. The same battle was run with the engine off and on, and the
  printed values were read off.
- Battle: about 300-500 soldiers in 7-8 formations, 128-512 decision rows
  per frame. Measured 2026-11-02.

## Results

| | engine off | engine on |
|---|---:|---:|
| engine decision time | - | 0.3-0.6 ms/frame |
| game fps, median | 66 | 48 |
| game fps, minimum | 42 | 27 |
| time at 40 fps or more | not recorded | 70% |
| at 250-350 soldiers | ~66 fps | ~41 fps |

## What the numbers say

The engine's own decision time (0.3-0.6 ms per frame for 128-512 rows) does
not explain the fps gap. The rest was game-side work in the mod: gathering
agent positions (about 3 ms per frame) and soldiers on scripted movement.
Earlier builds ran at 11-19 fps until the mod capped how many movement
orders it issues.

Next: record the CPU model and re-run as the mod is tuned.
