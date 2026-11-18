# Consoles: PlayStation, Xbox, Switch

What a console title needs from middleware, and how Fatelock provides it:
allocate only through the title's allocator, print nothing, start no thread
the title did not ask for, touch no file system and no OS clock on the
decision path, never unwind a panic into C, and build as a static library
for a target whose SDK is under NDA.

Everything on this page is built and tested in CI on Linux, macOS and
Windows. Nothing here has been compiled with a console SDK: that last step
is the studio's, and [what only a devkit can verify](#what-only-a-devkit-can-verify)
lists what it has to check.

## The console build

```sh
cargo build -p ekit-ffi --profile console --no-default-features --features console
# -> target/console/libekt.a (ekt.lib on Windows-like targets), with include/ekt.h
```

- `--no-default-features` drops the GPU engine (`wgpu`, shader compiler,
  driver threads) and the helper process (`ekt-host`, shared-memory file,
  process spawn). The header and the symbols stay the same: a GPU call
  returns `EKT_STATUS_NO_ADAPTER`, a `ekt_remote_*` call
  `EKT_STATUS_HOST_SPAWN_FAILED`.
- `--features console` makes that a promise: it is a compile error together
  with `gpu` or `remote`, and the core never asks `std` for the time
  (`ekit-core/external-clock`); the clock is the game's (`ekt_set_clock`).
- `--profile console` is the release profile (fat LTO, one codegen unit,
  stripped) with `panic = "abort"`. Leave the profile out (plain `--release`)
  to keep `panic = "unwind"` and get `EKT_STATUS_PANIC` back instead; see
  [Panics](#panics).

CI (`cpu_only` job) builds exactly this, checks that it contains no GPU
code, links `examples/c/console_smoke.c` against it and runs it, and links
the same program with section garbage collection to check that nothing
reachable imports `clock_gettime`.

## Allocator

```c
static void *my_malloc(size_t size, size_t align, void *user);
static void *my_realloc(void *ptr, size_t old_size, size_t size, size_t align, void *user); /* optional */
static void  my_free(void *ptr, size_t size, size_t align, void *user);

EktAllocator a = {0};
a.malloc_fn = my_malloc;
a.realloc_fn = my_realloc;   /* NULL: malloc + copy + free */
a.free_fn = my_free;
a.user = &my_heap;
EktStatus s = ekt_set_allocator(&a);   /* first ekt call of the process */
```

- **Every** heap allocation of the library goes through these callbacks:
  the C ABI, `ekit-core` and Rust's `std` alike (the library's
  `#[global_allocator]` forwards to them). Sizes and alignments come back on
  `realloc_fn` and `free_fn`, so a sized allocator needs no header.
  Alignments can exceed 16; return memory aligned to `align`.
- **Set once, first.** It succeeds only while the library has allocated
  nothing; afterwards it returns `EKT_STATUS_ALLOCATOR_LOCKED` and the system
  allocator stays, so no block is ever freed by an allocator that did not
  make it. A second call is refused too. `ekt_set_log_callback`,
  `ekt_set_log_level`, `ekt_set_clock` and `ekt_memory_stats` allocate
  nothing and may come before or after it.
- **Thread-safe callbacks.** They run on the caller's thread and, with
  `threads > 1`, on the thinker's workers (at creation and destruction).
- **Out of memory.** Return NULL; the library then aborts the process
  (Rust's allocation-failure path). Size the heap for the peak from
  `ekt_memory_stats` with a margin.
- `ekt_memory_stats(&st)` reports `bytes_live`, `bytes_peak`,
  `allocations`, `frees` and whether the game's allocator is in use. It
  counts with or without a custom allocator, from any thread, at any time.

**No allocation per decision call.** Loading, creating handles and writing
logs allocate; the decision calls do not. Verified two ways:
`tests/alloc_hooks.rs` counts the library's own allocator over 100 frames of
`ekt_thinker_think_cpu` (one and four threads), `ekt_thinker_think_budget`
and `ekt_replay_record` after warm-up (0 allocations, 0 bytes of growth), and
`console_smoke.c` counts the game heap over 100 think + record frames (0).
The core's `thinker_alloc` test covers the remaining decision calls (life,
squads, hot-swap flip, training record).

A refused call (NULL, a missing callback, a reserved word set) allocates
nothing (its message is static), so the right call after it still
succeeds.

The hook is the `alloc-hooks` cargo feature, on in the default features and
in `console`; add `--features alloc-hooks` to any other
`--no-default-features` C library build. A Rust program that depends on the
`ekt` crate cannot install an allocator this way (its runtime allocates
before `main`): it sets `default-features = false` (leaving `alloc-hooks`
out) and keeps its own `#[global_allocator]`, which a crate's would
otherwise collide with. Without the feature `ekt_set_allocator` returns
`EKT_STATUS_ALLOCATOR_LOCKED` and `ekt_memory_stats` reads 0.

## Logging

```c
static void my_log(uint32_t level, const char *msg, void *user);
ekt_set_log_callback(my_log, NULL);
ekt_set_log_level(EKT_LOG_WARN);   /* the default */
```

The library never writes to stdout or stderr. With no callback, nothing is
reported anywhere; with one, it gets:

| level | what |
|---|---|
| `EKT_LOG_ERROR` | a Rust panic caught at the boundary, with its location |
| `EKT_LOG_WARN` | a refused `ekt_set_allocator`; wgpu warnings (GPU builds) |
| `EKT_LOG_INFO` | wgpu adapter and device notes (GPU builds) |
| `EKT_LOG_DEBUG` | the message of every failing call, as `ekt_last_error_message` would return it |
| `EKT_LOG_TRACE` | wgpu trace output (GPU builds) |

`msg` is NUL-terminated UTF-8 without a trailing newline, valid during the
call. The callback runs on whatever thread logs (a panic on a worker thread
logs there) and must not call back into ekt. Formatting a message allocates,
through the game's allocator; the success path of a decision call logs
nothing (checked by `tests/alloc_hooks.rs` at `EKT_LOG_TRACE`).

The audit found no `print!`/`eprint!` in `ekit-core` or the C ABI. The only
stderr output of the library was `std`'s default panic hook, which prints
even when the panic is caught; the library now installs a hook that sends
panics raised inside an ekt call (or on a thinker worker) to the log
callback and passes any other panic to the hook that was there before.
`ekt-host`, the helper process, still prints its own startup errors to its
own stderr; it is not part of the console build.

## Threads

| call | threads |
|---|---|
| `ekt_thinker_create(..., threads, ...)` | `threads - 1` workers, started here and parked between calls, joined by `ekt_thinker_destroy`. **`threads = 0` or `1` starts none** (`EKT_THREADS_PER_CORE` means one per core). A decision call never starts a thread. |
| GPU engine (`ekt_engine_*`, `ekt_gpu_thinker_*`) | whatever `wgpu` and the driver start. Compiled out by `--no-default-features`. |
| helper process (`ekt_remote_*`) | a child process with its own threads. Compiled out by `--no-default-features`. |
| everything else | none |

On a console, create thinkers with `threads = 1` and run decision calls from
the title's own job system: a thinker is not internally synchronised, but
several thinkers on several job threads are fine, and a brain or adapter is
read-only and shared. A job system callback that would let one thinker fan
out onto the title's workers is not in this version.

## Files

The decision path touches no file system. These calls take a path; each
has a buffer twin, and the console build should use only the twins:

| path | buffer |
|---|---|
| `ekt_brain_load_file`, `ekt_brain_check_file` | `ekt_brain_load` (text or binary bytes; `include` lines need a file and are refused) |
| `ekt_adapter_load_file`, `ekt_adapter_check_file` | `ekt_adapter_load_text` |
| `ekt_slots_stage_files` | `ekt_slots_stage_text` |
| `ekt_replay_write` | `ekt_replay_write_memory` (new) |
| `ekt_replay_check_file`, `ekt_replay_digest_file` | `ekt_replay_check_memory` (new; the digest is optional) |
| `ekt_train_write` | `ekt_train_write_memory` (new) |
| `ekt_train_file` (offline) | `ekt_train_memory` (new) |

The writing twins put the image's size in `*out_len` whether or not it fits
and return `EKT_STATUS_CAPACITY_EXCEEDED` with nothing written when the
buffer is short, so `buf = NULL, buf_len = 0` asks for the size. The images
are byte-identical to the files (`tests/console.rs`), so a replay saved by a
devkit through its save-data API re-decides on a PC with
`ekt_replay_check_file`, and back.

## Time

Decisions never read a clock. A clock feeds only `measured_cpu_ns`, a
replay check's `wall_ns` and the time budget of
`ekt_thinker_think_budget`. With `ekt_set_clock(now_ns, user)` that clock is
the title's (monotonic nanoseconds, any epoch). Without it a normal build
uses `std::time::Instant`, and the console build has none: those values read
0 and a time budget is not enforced, so use fixed rows
(`ekt_crowd_set_fixed_rows`), which is also what lockstep wants.

## Panics

Every C entry point catches Rust panics (`catch_unwind`) and returns
`EKT_STATUS_PANIC`; `tests/console.rs` scans the sources and fails if a new
entry point does not. A panic is a bug in Fatelock (bad input is an error
status, not a panic); the handle involved should be destroyed.

Two ways to ship:

- `panic = "unwind"` (`--release`): the default. The panic stops at the
  boundary, the call returns `EKT_STATUS_PANIC`, the log callback gets the
  message, the title keeps running.
- `panic = "abort"` (`--profile console`): smaller code and no unwinding
  tables, for toolchains whose `std` is built with panic=abort only (`-Z
  build-std=std,panic_abort`). The log callback gets the message, then the
  process aborts, as with an assert.

In neither mode does a Rust panic cross into C or C++ code, so a caller
built without exceptions is safe.

## Stack

A decision call keeps its working set in the thinker (heap, allocated at
creation) and a few fixed arrays (`EKT_MAX_BINDINGS` bindings, at most 16).
`tests/alloc_hooks.rs` runs `ekt_thinker_think_cpu` through the C ABI on a
thread with a 64 KiB stack in a debug build; it also passes on the smallest
stack Linux gives a thread (asked for 8 KiB), unoptimised. Worker threads are created with
Rust's default stack size (2 MiB). Loading and parsing brain text is not
measured for stack use: do it on a loader thread with a normal stack.

## Building for a console target

There is no public Rust target with `std` for PS5, Xbox Series or Switch,
and console SDKs are under NDA, so this repository cannot build for them.
The usual routes, in order of preference:

1. **The platform holder's Rust support**, where your SDK provides one (a
   target, a `std` port, linker setup). Build with it as for any target:
   `cargo build -p ekit-ffi --profile console --no-default-features
   --features console --target <target>`.
2. **A custom target spec plus `-Z build-std`** (nightly):
   start from the closest built-in target (`rustc +nightly -Z
   unstable-options --print target-spec-json --target
   x86_64-unknown-linux-gnu` or `aarch64-unknown-linux-gnu`), set the
   LLVM target, CPU features, linker and `panic-strategy` to match the SDK's
   C compiler, save it as `my-console.json`, and build `std` from source:

   ```sh
   cargo +nightly build -Z build-std=std,panic_abort \
     --target my-console.json -p ekit-ffi --profile console \
     --no-default-features --features console
   ```

   Rust's `std` needs an operating-system layer for the target. If the SDK
   gives you a libc-like API, a `std` port can map to it; if `std` falls
   back to its "unsupported" layer, Fatelock still works with the hooks on this
   page: no thread is needed (`threads = 1`; a larger value fails cleanly
   with `EKT_STATUS_CAPACITY_EXCEEDED`), no file system (buffer twins), no
   clock (`console` feature), and the allocator is the game's.

Fatelock needs `std`: a `no_std` target on its own (`aarch64-unknown-none`, or
the tier-3 `aarch64-nintendo-switch-freestanding`) is not enough.

Link the static library like any C library, plus what `std` needs on that
target (Rust prints it: `cargo rustc -p ekit-ffi --lib --profile console
--no-default-features --features console -- --print native-static-libs`).
Keep the C compiler's float settings IEEE (no fast-math) for code that
feeds the observations. The CPU thinker runs its own calls with IEEE float
modes and restores the title's on return, on x86_64 and AArch64
([determinism.md](determinism.md)).

## What only a devkit can verify

Run on the devkit, with the SDK:

1. The library builds and links for the target, and `console_smoke.c` (with
   your allocator, log sink and clock in place of the sample ones) prints
   its `ok:` line: allocator installed before the first allocation, zero
   allocations per frame, replay re-decided from memory.
2. **Determinism on the console's CPU**: re-decide the golden replays
   (`crates/ekit-core/tests/golden/*.uaereplay`, `*.ekreplay`) with
   `ekt_replay_check_memory` (embed them or load them through the SDK's
   file API): 0 mismatched records, and digests equal to
   `crates/ekit-core/tests/golden/digests.txt`, mean the console decides
   bit for bit like every CI platform. This is the
   [desync-check kit](desync-check.md) (`examples/c/desync_check.c`) with
   buffers instead of paths.
3. Your `std` port: thread-local storage and atomics work as on the
   reference platforms (the library keeps one error string per thread, and
   the allocator shim uses atomics).
4. Your allocator honours alignments above 16.
5. With `panic = "abort"`, that the platform's abort path reports as you
   expect (the log callback has already received the message).
6. Stack use on your job threads, if they are smaller than 64 KiB.
