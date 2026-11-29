/* Bounding a frame with the 1.0 core alone (ekt_core.h): decide a fixed
 * number of NPCs per frame, not all of them.
 *
 * The engine has no per-frame cap of its own and reads no clock. The game
 * owns a cursor into its (sorted) NPC array and each frame asks
 * ekt_think_range for the next slice, so the cost of a frame is
 * rows_per_frame times the cost of a row, whatever the population. Pick
 * rows_per_frame from the worst cost of a row of your brain's shape
 * (MEASUREMENTS.md section 1.5, from the frame_cost example) and your
 * budget:
 *
 *     rows_per_frame = budget_ns / worst_ns_per_row
 *
 * Which NPC is decided on which frame then depends only on the frame
 * number, so every peer of a lockstep game slices the same way.
 *
 *   1. 10,000 NPCs, 1,500 decided per frame: every NPC is decided again
 *      within 7 frames, and a slice that reaches the end wraps;
 *   2. the tick (state_version) is the frame number: it advances with
 *      every frame, and the two slices of a wrapping frame share it;
 *   3. each slice's rows get their status (out_row_status); a row decided
 *      this frame is the same bits a whole-batch call would have written.
 * No GPU is needed.
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/frame_budget.c \
 *      lib/libekt.a -lpthread -ldl -lm -o frame_budget
 *   ./frame_budget
 *
 * Build (Linux), from the repository root:
 *   cargo build -p ekit-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/frame_budget.c target/debug/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_frame_budget && ./target/ekt_frame_budget
 * Optional arguments: <brain file> <adapter file>.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ekt_core.h"

#if defined(EKT_H)
#error "frame_budget.c must build against ekt_core.h only"
#endif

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

#define NPCS 10000u
#define FIELDS 5u /* health, rounds, cover_m, danger, objective */
#define ROWS_PER_FRAME 1500u
#define FRAMES 40u

/* The game's cursor: the next row to decide. It is game state: a rollback
 * game saves it with the frame. */
typedef struct {
    uint32_t next_row;
} AiCursor;

/* The game's numbers for one frame: a small deterministic generator. */
static void game_rows(uint64_t frame, float *raw) {
    uint64_t x = frame * 0x9e3779b97f4a7c15ull + 1;
    uint32_t i;
    for (i = 0; i < NPCS * FIELDS; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        raw[i] = (float)(x % 1000u) / 10.0f; /* 0 .. 99.9 */
    }
}

/* Decide the next `budget` rows from the cursor, wrapping at the end of
 * the batch. `args` describes the whole batch; only the slice is read and
 * written. Returns the rows that failed through `failed`. */
static EktStatus think_slice(EktThinker *thinker, EktThinkArgs *args, AiCursor *cursor,
                             uint32_t budget, uint32_t *failed) {
    uint32_t left = budget < args->batch_rows ? budget : args->batch_rows;
    *failed = 0;
    while (left > 0) {
        EktThinkReport rep;
        uint32_t first = cursor->next_row;
        uint32_t count = args->batch_rows - first < left ? args->batch_rows - first : left;
        EktStatus s;
        args->out_report = &rep;
        s = ekt_think_range(thinker, args, first, count);
        if (s != EKT_STATUS_OK) return s;
        *failed += rep.rows_failed;
        left -= count;
        cursor->next_row = (first + count) % args->batch_rows;
    }
    return EKT_STATUS_OK;
}

int main(int argc, char **argv) {
    const char *brain_path = argc > 1 ? argv[1] : "examples/sample_role.brain";
    const char *adapter_path = argc > 2 ? argv[2] : "examples/sample_role.adapter";
    EktBrain *brain = NULL;
    EktAdapter *adapter = NULL;
    EktThinker *thinker = NULL, *whole = NULL;
    AiCursor cursor = {0};
    EktNpcCandidates *npc = NULL;
    EktDecision *dec = NULL, *check = NULL;
    uint32_t *status = NULL, *decided_on = NULL;
    float *raw = NULL;
    uint64_t frame, hash = 0;
    uint32_t r, k, failed = 0, decided = 0;

    if (ekt_abi_version() != EKT_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch\n");
        return 1;
    }
    CHECK(ekt_brain_load_file(brain_path, &brain));
    CHECK(ekt_adapter_load_file(adapter_path, brain, &adapter));
    /* The thinker is sized for a slice, not for the population. */
    CHECK(ekt_thinker_create(brain, ROWS_PER_FRAME, 0, 1, &thinker));
    CHECK(ekt_thinker_create(brain, NPCS, 0, 1, &whole));
    npc = (EktNpcCandidates *)calloc(NPCS, sizeof *npc);
    dec = (EktDecision *)calloc(NPCS, sizeof *dec);
    check = (EktDecision *)calloc(NPCS, sizeof *check);
    status = (uint32_t *)calloc(NPCS, sizeof *status);
    decided_on = (uint32_t *)calloc(NPCS, sizeof *decided_on);
    raw = (float *)calloc((size_t)NPCS * FIELDS, sizeof *raw);
    if (!npc || !dec || !check || !status || !decided_on || !raw) return 1;
    for (r = 0; r < NPCS; ++r) {
        npc[r].npc_id = r; /* sorted: ekt_think_range checks each slice's order */
        npc[r].last_verb_id = EKT_NO_ID;
        npc[r].prev_verb_id = EKT_NO_ID;
        npc[r].legal_count = 4;
        for (k = 0; k < 4; ++k) npc[r].legal_verbs[k] = k;
        dec[r].verb_id = EKT_NO_ID;
        dec[r].action_id = EKT_NO_ID;
        dec[r].target_id = EKT_NO_ID;
        dec[r].waypoint_id = EKT_NO_ID;
    }

    for (frame = 1; frame <= FRAMES; ++frame) {
        EktThinkArgs a;
        uint32_t first = cursor.next_row, frame_failed = 0;
        game_rows(frame, raw);
        memset(&a, 0, sizeof a);
        a.struct_size = (uint32_t)sizeof a;
        a.batch_rows = NPCS;
        a.brain = brain;
        a.adapter = adapter;
        a.inputs.data = raw;
        a.inputs.len = NPCS * FIELDS;
        a.row_stride = FIELDS;
        a.npcs = npc;
        a.state_version = frame; /* the tick: it advances every frame */
        a.out_row_status = status;

        /* What one call over everybody would decide this frame (the check,
         * not something a game does). */
        memcpy(check, dec, NPCS * sizeof *dec);
        a.out_decisions = check;
        CHECK(ekt_think(whole, &a));

        /* The frame's slice. */
        a.out_decisions = dec;
        CHECK(think_slice(thinker, &a, &cursor, ROWS_PER_FRAME, &frame_failed));
        failed += frame_failed;
        for (k = 0; k < ROWS_PER_FRAME; ++k) {
            r = (first + k) % NPCS;
            if (status[r] != EKT_ROW_STATUS_OK ||
                memcmp(&dec[r], &check[r], sizeof dec[r]) != 0) {
                fprintf(stderr, "frame %u, NPC %u: status %u, or not the whole batch's bits\n",
                        (unsigned)frame, (unsigned)npc[r].npc_id, (unsigned)status[r]);
                return 1;
            }
            decided_on[r] = (uint32_t)frame;
            decided += 1;
        }
        CHECK(ekt_decisions_hash(dec, NPCS, hash, &hash));
    }
    /* Nobody waits longer than one trip of the cursor round the array. */
    for (r = 0; r < NPCS; ++r) {
        if (FRAMES - decided_on[r] > (NPCS + ROWS_PER_FRAME - 1) / ROWS_PER_FRAME) {
            fprintf(stderr, "NPC %u was last decided on frame %u\n", (unsigned)r,
                    (unsigned)decided_on[r]);
            return 1;
        }
    }
    if (failed != 0 || decided != FRAMES * ROWS_PER_FRAME) {
        fprintf(stderr, "%u rows failed, %u decided\n", (unsigned)failed, (unsigned)decided);
        return 1;
    }

    printf("ok: frame budget: %u NPCs, %u decided per frame for %u frames (each at most "
           "%u frames apart), every slice the whole batch's bits (hash %016llx)\n",
           (unsigned)NPCS, (unsigned)ROWS_PER_FRAME, (unsigned)FRAMES,
           (unsigned)((NPCS + ROWS_PER_FRAME - 1) / ROWS_PER_FRAME),
           (unsigned long long)hash);
    free(raw);
    free(decided_on);
    free(status);
    free(check);
    free(dec);
    free(npc);
    ekt_thinker_destroy(whole);
    ekt_thinker_destroy(thinker);
    ekt_adapter_destroy(adapter);
    ekt_brain_destroy(brain);
    return 0;
}
