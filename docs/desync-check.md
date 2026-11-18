# Desync check: prove the determinism promise on your hardware

Fatelock promises that the same inputs give the same decisions, bit for bit, on
every machine. CI checks this on Linux x86_64, Windows x86_64 and macOS ARM.
Your game probably also ships on other hardware: a console, a phone, a
different compiler, a thread your engine has set to flush-to-zero. The
desync check is a small program you build and run **on that target**. It
tells you, in one run, whether Fatelock decides there exactly as it does
everywhere else.

It needs nothing but `libekt` and the C standard library. A Rust version
does the same job on targets where Rust builds directly.

## What it does

1. Loads the golden battles committed in `crates/ekit-core/tests/golden/`.
   These are replay files recorded once on Linux x86_64: 12 pulses of 48
   NPCs each, covering every verb, every curve kind, two styles,
   interrupts, vetoes, the verb clock and rows with nothing legal. Older
   replay formats are included too.
2. Re-decides every row through the public C API (`ekt_replay_digest_file`)
   and checks two things:
   - every re-decided row has the same bits as the recording, and
   - the digest of all re-decided rows matches the committed digest in
     `tests/golden/digests.txt`. That file is the one CI's golden test
     reads, so the kit and the test can never disagree about the expected
     answer.
3. Runs everything again with the thread's float modes set to flush
   subnormals to zero (x86 MXCSR FTZ+DAZ, Arm64 FPCR.FZ, 32-bit Arm
   FPSCR.FZ). Many game engines run this way for speed. Where the compiler
   or CPU gives no way to set the mode, or setting it has no effect, the
   section is skipped and the report says so.
4. Runs the **FTZ probe**: one decision built so that it hinges on a
   subnormal number. The probe shows whether this engine build shields its
   decisions from the host's flush modes.
5. Prints a report: the platform (OS, CPU architecture, compiler, pointer
   width, byte order), the library's ABI, one line per battle, a verdict,
   and a single machine-readable summary line.

## Build and run

From the repository root. To check a target other than the machine you
build on, cross-compile `libekt` and the C file for it, then copy the
binary and the `crates/ekit-core/tests/golden/` folder to the device.

**Linux / macOS**

```sh
cargo build -p ekit-ffi --release --no-default-features
cc -std=c99 -O2 -I crates/ekit-ffi/include \
   crates/ekit-ffi/examples/c/desync_check.c target/release/libekt.a \
   -lpthread -ldl -lm -o desync_check
./desync_check
```

On macOS, link the libraries rustc names
(`cargo rustc -p ekit-ffi --release --no-default-features --lib -- --print native-static-libs`).
These are usually `-framework CoreFoundation -lSystem` or nothing extra.

**Windows (MSVC developer prompt)**

```bat
cargo build -p ekit-ffi --release --no-default-features
cl /nologo /O2 /MD /I crates\ekit-ffi\include crates\ekit-ffi\examples\c\desync_check.c ^
   /link target\release\ekt.lib <libs from --print native-static-libs>
desync_check.exe
```

**Consoles, phones, other toolchains.** Build `libekt` for the target triple
(`cargo build -p ekit-ffi --release --no-default-features --target <triple>`).
Then compile `desync_check.c` with the platform's own C compiler and SDK
(it is plain C99, warning-free under `-Wall -Wextra -pedantic` and MSVC
`/W4`), and run it on the device with the golden folder next to it:

```sh
desync_check --golden path/to/golden
```

On a platform without a console, redirect stdout to a file. The program
only uses `printf`.

**Rust version**, where Rust builds and runs on the target:

```sh
cargo run --release -p ekit-core --no-default-features --example desync_check
```

### Options

| option | meaning |
|---|---|
| `--golden DIR` | folder with `digests.txt` and the golden replays (default `$EKT_GOLDEN_DIR`, else `crates/ekit-core/tests/golden`) |
| `--replay FILE` | also check one of **your own** recorded replays (`.ekreplay`, from `ekt_replay_write`); may be repeated. There is no committed digest for it, so it passes when it re-decides to the recorded bits, and its digest is printed so two machines can compare it |
| `--no-ftz` | skip the flush-to-zero section |
| `--strict-ftz` | also fail (exit 2) when the FTZ probe says the engine follows the host's flush modes |

### Exit status

| status | verdict | meaning |
|---|---|---|
| 0 | `PASS` | every battle re-decided to the committed bits (with and without flush-to-zero where that ran) |
| 1 | `FAIL` | a mismatch with the default float modes: the promise is broken on this machine |
| 2 | `FAIL-FTZ` | exact with the default modes, different with flush-to-zero (or a sensitive probe under `--strict-ftz`) |
| 3 | `ERROR` | the check could not run (missing golden folder, unreadable file, ABI mismatch) |

## Reading the report

```text
Ekit desync check (C kit)
  platform  os=linux arch=x86_64 compiler=gcc-13.3.0 pointer=64-bit little-endian
  library   ekt ABI 1 (header 1)
  golden    crates/ekit-core/tests/golden

[1] default float modes
  battle.uaereplay             PASS  fmt 4 math 3   12 records    576 rows  digest 0x3a9cc16f7c64bc96
  battle-format3.uaereplay     PASS  fmt 3 math 3   12 records    576 rows  digest 0x3a9cc16f7c64bc96
  battle-format2.uaereplay     PASS  fmt 2 math 3   12 records    576 rows  digest 0x20857905d62f95c1
  battle-considerations.ekreplay PASS  fmt 5 math 3   12 records    576 rows  digest 0xf89aa2f52136984f
  ...

[2] flush-to-zero (x86 MXCSR FTZ+DAZ)
  subnormals flush on this thread: yes
  battle.uaereplay             PASS  ...
  probe (a decision that hinges on a subnormal): same with and without flush-to-zero: the engine guards its float modes

PASS: this machine re-decided every golden battle to the committed bits, with and without flush-to-zero.
EKIT-DESYNC v1 result=PASS default=6/6 ftz=PASS:6/6 probe=guarded os=linux arch=x86_64 compiler=gcc-13.3.0 abi=1 kit=c
```

Abbreviated: the real report has one line per battle listed in
`crates/ekit-core/tests/golden/digests.txt` (six today, including the modes
and perception battles) in both sections.

`fmt` is the replay file's format and `math` the decision-math version it
was recorded with. On a mismatch, the line under the battle names the first
record and row that decided differently, or the digest it got against the
committed one.

### The summary line

The last line always starts with `EKIT-DESYNC v1` and holds space-separated
`key=value` pairs, so a build farm can grep it:

| key | values |
|---|---|
| `result` | `PASS`, `FAIL`, `FAIL-FTZ`, `ERROR` |
| `default` | battles passed / checked with the default float modes |
| `ftz` | `PASS:n/n`, `FAIL:k/n`, or `SKIP:<reason>` (`disabled`, `unsupported`, `not-effective`) |
| `probe` | `guarded`, `sensitive`, `skip`, `error` |
| `os`, `arch`, `compiler` | the platform as the compiler saw it |
| `abi` (C) / `math` (Rust) | the library's C ABI / decision-math version |
| `kit` | `c` or `rust` |

## What PASS means, and what it does not

**PASS means** that on this OS, CPU and compiler, the engine's CPU decision
path produced exactly the bits that Linux x86_64 produced when the battles
were recorded. That covers every verb, target and waypoint id and every
score's float bits, across all the brain-language features the battles use.
A replay recorded on one of your players' machines will then re-decide on
this one, and lockstep clients on this hardware will agree with the others.

**PASS does not cover:**

- *Your own data.* The golden battles exercise the engine, not your brains.
  Record a battle from your game (`ekt_replay_create` / `ekt_replay_record`
  / `ekt_replay_write`) and pass it with `--replay`. A PASS on the same file
  on two machines with the same printed digest is the strongest check you can
  run.
- *Paths outside the promise.* These are which rows a crowd opted in to the
  *wall-clock budget* reaches (keep the fixed-rows default for lockstep), and the GPU paths (driver float
  sums differ). See [determinism.md](determinism.md), "What is not".
- *Inputs.* If two machines feed the engine different floats (a physics
  result, a distance from a different `sqrt`), they get different decisions.
  The kit checks the engine, not the game around it.

### Flush-to-zero and the probe

The flush modes belong to the thread. If your engine sets FTZ/DAZ on the
thread that calls Fatelock, any value that passes through the subnormal range
is flushed. The golden battles do not pass through it, so section [2]
passing tells you the hardware is fine with the modes on. The probe tells
you about the engine build:

- `probe=guarded`: the engine puts the IEEE default modes in place for its
  decisions and restores yours afterwards, so your FTZ setting cannot change
  a decision.
- `probe=sensitive`: this build follows the thread's modes. If machines in
  one match run with different modes, a decision that touches a subnormal
  can desync. Call Fatelock from a thread with the default float modes, or make
  sure every client sets the same modes. Builds that include the float-mode
  guard (x86_64 and AArch64, since the float-mode guard landed) report
  `guarded`; run with `--strict-ftz` to keep it that way.

## Sending a report

A report from hardware CI does not have, whether it passes or fails, is how
the list of verified platforms grows. Open an issue titled
`desync check: <platform>` with:

1. the **whole output** of the run (not only the summary line),
2. the target: device or console model, OS version, CPU, compiler and its
   flags, the Rust target triple used for `libekt`,
3. the Fatelock version or commit you built,
4. for a `FAIL`: whether a `--no-ftz` run passes, and, if you can attach
   them, the replay files you checked with `--replay`.

Do not attach anything under NDA. The summary line and the
`os`/`arch`/`compiler` it prints are enough for us to file the result.
