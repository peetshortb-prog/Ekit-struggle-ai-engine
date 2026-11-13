/* Console integration from C (docs/consoles.md): the game's allocator, log
 * sink and clock, its own file I/O (the library gets buffers, never paths),
 * and a check that the decision path allocates nothing once warmed up.
 * CPU only; it runs the same against the full library and the console
 * build (`--no-default-features --features console`).
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/console_smoke.c \
 *      lib/libekt.a -lpthread -ldl -lm -o console_smoke
 *   ./console_smoke
 *
 * Build (Linux), from the repository root:
 *   cargo build -p ekit-ffi --no-default-features --features console
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/console_smoke.c target/debug/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_console_smoke && ./target/ekt_console_smoke
 * Optional arguments: <brain file> <adapter file>.
 */
#define _CRT_SECURE_NO_WARNINGS /* fopen on MSVC */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* Calls the deprecated ekt_thinker_think_* wrappers on purpose (they stay
 * in the ABI): silence their EKT_DEPRECATED warnings for -Werror builds. */
#define EKT_NO_DEPRECATION_WARNINGS
#include "ekt.h"

#define CHECK(expr)                                                        \
    do {                                                                   \
        EktStatus s_ = (expr);                                             \
        if (s_ != EKT_STATUS_OK) {                                         \
            char msg_[256];                                                \
            ekt_last_error_message(msg_, sizeof msg_);                     \
            fprintf(stderr, "%s failed: %s (%s)\n", #expr,                 \
                    ekt_status_str((int32_t)s_), msg_);                    \
            return 1;                                                      \
        }                                                                  \
    } while (0)

#define EXPECT(cond)                                                       \
    do {                                                                   \
        if (!(cond)) {                                                     \
            fprintf(stderr, "line %d: expected %s\n", __LINE__, #cond);    \
            return 1;                                                      \
        }                                                                  \
    } while (0)

/* ------------------------------------------------------------ game heap */

/* Stands in for a console title's allocator: aligned blocks carved from
 * malloc, with the counters a memory budget would keep. One thread only
 * here (the thinker is created with threads = 1); a real one must be
 * thread-safe. */
typedef struct GameHeap {
    uint64_t allocs, reallocs, frees;
    uint64_t live, peak;
} GameHeap;

static void *heap_raw(size_t size, size_t align) {
    unsigned char *raw;
    uintptr_t p;
    if (align < sizeof(void *)) align = sizeof(void *);
    raw = (unsigned char *)malloc(size + align + sizeof(void *));
    if (raw == NULL) return NULL;
    p = ((uintptr_t)(raw + sizeof(void *)) + align - 1) & ~(uintptr_t)(align - 1);
    ((void **)p)[-1] = raw;
    return (void *)p;
}

static void *game_malloc(size_t size, size_t align, void *user) {
    GameHeap *h = (GameHeap *)user;
    void *p = heap_raw(size, align);
    if (p != NULL) {
        h->allocs++;
        h->live += size;
        if (h->live > h->peak) h->peak = h->live;
    }
    return p;
}

static void *game_realloc(void *ptr, size_t old_size, size_t size, size_t align,
                          void *user) {
    GameHeap *h = (GameHeap *)user;
    void *q = heap_raw(size, align);
    if (q == NULL) return NULL;
    memcpy(q, ptr, old_size < size ? old_size : size);
    free(((void **)ptr)[-1]);
    h->reallocs++;
    h->live = h->live - old_size + size;
    if (h->live > h->peak) h->peak = h->live;
    return q;
}

static void game_free(void *ptr, size_t size, size_t align, void *user) {
    GameHeap *h = (GameHeap *)user;
    (void)align;
    free(((void **)ptr)[-1]);
    h->frees++;
    h->live -= size;
}

/* ----------------------------------------------------- log sink, clock */

static unsigned log_lines[EKT_LOG_TRACE + 1];

static void game_log(uint32_t level, const char *msg, void *user) {
    (void)user;
    if (level <= EKT_LOG_TRACE) log_lines[level]++;
    printf("[ekt log %u] %s\n", (unsigned)level, msg);
}

static uint64_t game_clock(void *user) {
    uint64_t *ticks = (uint64_t *)user;
    *ticks += 1000; /* 1 us per reading */
    return *ticks;
}

/* The game's own file I/O: the whole file into a buffer from its heap. */
static unsigned char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    unsigned char *buf;
    long n;
    if (f == NULL) return NULL;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf = (unsigned char *)malloc(n > 0 ? (size_t)n : 1u);
    if (buf != NULL && fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        buf = NULL;
    }
    fclose(f);
    *len = (size_t)n;
    return buf;
}

#define ROWS 3u
#define FIELDS 5u
#define FRAMES 100u

int main(int argc, char **argv) {
    const char *brain_path = argc > 1 ? argv[1] : "examples/sample_role.brain";
    const char *adapter_path = argc > 2 ? argv[2] : "examples/sample_role.adapter";
    static GameHeap heap;
    uint64_t ticks = 0;
    EktAllocator alloc;
    EktMemoryStats st;
    EktBrain *brain = NULL;
    EktAdapter *adapter = NULL;
    EktThinker *thinker = NULL;
    EktReplay *replay = NULL;
    unsigned char *brain_bytes, *adapter_bytes, *image;
    size_t brain_len = 0, adapter_len = 0, image_len = 0;
    float fields[ROWS * FIELDS];
    EktNpcCandidates cand[ROWS];
    EktDecision live[ROWS], fresh[ROWS];
    EktThinkReport rep;
    EktReplayReport rr;
    uint64_t allocs_after_warmup;
    unsigned frame, r, debug_before;
    uint32_t id = 0;

    /* 1. The allocator first, before any other call. */
    CHECK(ekt_memory_stats(&st));
    EXPECT(st.allocations == 0 && st.custom_allocator == 0);
    memset(&alloc, 0, sizeof alloc);
    alloc.malloc_fn = game_malloc;
    alloc.realloc_fn = game_realloc;
    alloc.free_fn = game_free;
    alloc.user = &heap;
    /* Refused calls allocate nothing, so the right one still succeeds. */
    EXPECT(ekt_set_allocator(NULL) == EKT_STATUS_NULL_POINTER);
    alloc.free_fn = NULL;
    EXPECT(ekt_set_allocator(&alloc) == EKT_STATUS_NULL_POINTER);
    alloc.free_fn = game_free;
    alloc.reserved_tail[2] = 1;
    EXPECT(ekt_set_allocator(&alloc) == EKT_STATUS_INVALID_ARGUMENT);
    alloc.reserved_tail[2] = 0;
    EXPECT(ekt_memory_stats(NULL) == EKT_STATUS_NULL_POINTER);
    CHECK(ekt_memory_stats(&st));
    EXPECT(st.allocations == 0 && st.custom_allocator == 0);
    CHECK(ekt_set_allocator(&alloc));
    EXPECT(ekt_set_allocator(&alloc) == EKT_STATUS_ALLOCATOR_LOCKED);

    /* 2. Log sink and clock. */
    ekt_set_log_callback(game_log, NULL);
    ekt_set_log_level(EKT_LOG_DEBUG);
    ekt_set_clock(game_clock, &ticks);

    if (ekt_abi_version() != EKT_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch\n");
        return 1;
    }

    /* 3. The game reads its files; the library gets buffers. */
    brain_bytes = read_file(brain_path, &brain_len);
    adapter_bytes = read_file(adapter_path, &adapter_len);
    if (brain_bytes == NULL || adapter_bytes == NULL) {
        fprintf(stderr, "cannot read %s or %s\n", brain_path, adapter_path);
        return 1;
    }
    CHECK(ekt_brain_load(brain_bytes, brain_len, &brain));
    CHECK(ekt_adapter_load_text((const char *)adapter_bytes, adapter_len, brain, &adapter));
    free(brain_bytes);
    free(adapter_bytes);
    /* threads = 1: the library starts no thread of its own. */
    CHECK(ekt_thinker_create(brain, ROWS, 0, 1, &thinker));
    CHECK(ekt_replay_create(brain, adapter, 1u << 20, ROWS, &replay));

    memset(cand, 0, sizeof cand);
    memset(live, 0, sizeof live);
    for (r = 0; r < ROWS; ++r) {
        cand[r].npc_id = 1000u + r;
        cand[r].last_verb_id = EKT_NO_ID;
        cand[r].prev_verb_id = EKT_NO_ID;
        cand[r].target_ids[0] = 7;
        cand[r].target_scores[0] = 0.5f;
        cand[r].target_mask = 0x1u;
        cand[r].legal_count = 4;
        cand[r].legal_verbs[0] = 0;
        cand[r].legal_verbs[1] = 1;
        cand[r].legal_verbs[2] = 2;
        cand[r].legal_verbs[3] = 3;
    }

    /* 4. Frames: think, record, keep. Warm up, then count the game heap. */
    allocs_after_warmup = 0;
    for (frame = 0; frame < FRAMES + 3; ++frame) {
        EktTensorView fv;
        if (frame == 3) allocs_after_warmup = heap.allocs + heap.reallocs;
        for (r = 0; r < ROWS * FIELDS; ++r) fields[r] = (float)((r * 7u + frame * 3u) % 50u);
        fv.data = fields;
        fv.len = ROWS * FIELDS;
        memcpy(fresh, live, sizeof live);
        CHECK(ekt_thinker_think_cpu(thinker, brain, frame, adapter, fv, FIELDS, cand, ROWS,
                                    fresh, NULL, 0, &rep));
        CHECK(ekt_replay_record(replay, frame, fv, FIELDS, cand, ROWS, live, fresh, &rep));
        memcpy(live, fresh, sizeof live);
    }
    EXPECT(heap.allocs + heap.reallocs == allocs_after_warmup);
    /* The game's clock timed the call: one reading at each end. */
    EXPECT(rep.measured_cpu_ns == 1000);

    /* Every library allocation went through the game heap. */
    CHECK(ekt_memory_stats(&st));
    EXPECT(st.custom_allocator == 1);
    EXPECT(st.allocations == heap.allocs + heap.reallocs);
    EXPECT(st.frees == heap.frees);
    EXPECT(st.bytes_live == heap.live && st.bytes_peak == heap.peak);

    /* 5. The replay into the game's buffer, and checked from memory. */
    EXPECT(ekt_replay_write_memory(replay, NULL, 0, &image_len) == EKT_STATUS_CAPACITY_EXCEEDED);
    image = (unsigned char *)malloc(image_len);
    EXPECT(image != NULL);
    CHECK(ekt_replay_write_memory(replay, image, image_len, &image_len));
    CHECK(ekt_replay_check_memory(image, image_len, &rr, NULL));
    EXPECT(rr.records == FRAMES + 3 && rr.mismatched_records == 0);
    free(image);

    /* 6. A failing call reports to the sink at EKT_LOG_DEBUG. */
    debug_before = log_lines[EKT_LOG_DEBUG];
    EXPECT(ekt_brain_verb_id(brain, "no_such_verb", &id) == EKT_STATUS_INVALID_ARGUMENT);
    EXPECT(log_lines[EKT_LOG_DEBUG] == debug_before + 1);

    ekt_replay_destroy(replay);
    ekt_thinker_destroy(thinker);
    ekt_adapter_destroy(adapter);
    ekt_brain_destroy(brain);
    CHECK(ekt_memory_stats(&st));
    printf("ok: game allocator served %llu allocations (%llu frees, peak %llu bytes, %llu live "
           "after destroy); 0 allocations in %u think+record frames after warm-up; replay of "
           "%u records re-decided from memory\n",
           (unsigned long long)st.allocations, (unsigned long long)st.frees,
           (unsigned long long)st.bytes_peak, (unsigned long long)st.bytes_live, FRAMES,
           (unsigned)rr.records);
    return 0;
}
