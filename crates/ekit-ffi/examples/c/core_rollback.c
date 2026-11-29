/* Rollback with the AI state in the game's own frames, from the 1.0 core
 * alone (ekt_core.h). A rollback game keeps a ring of saved frames; here
 * each frame also holds the AI's snapshot, and every step is
 *
 *     ekt_restore(from the frame before)  ->  ekt_think  ->  ekt_snapshot(into this frame)
 *
 * so going back in time is not a special case: re-run the steps from an
 * older frame. The restore puts back the life table and the thinker's last
 * tick, which is why an older tick is accepted.
 *   1. 16 NPCs with a life table are stepped 30 ticks;
 *   2. the game rolls back 7 ticks and steps them again: the same hashes;
 *   3. it rolls back again with a late input on the first of those ticks:
 *      that tick's hash differs.
 * No GPU is needed.
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/core_rollback.c \
 *      lib/libekt.a -lpthread -ldl -lm -o core_rollback
 *   ./core_rollback
 *
 * Build (Linux), from the repository root:
 *   cargo build -p ekit-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/core_rollback.c target/debug/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_core_rollback && ./target/ekt_core_rollback
 * Optional arguments: <brain file> <adapter file>.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ekt_core.h"

#if defined(EKT_H)
#error "core_rollback.c must build against ekt_core.h only"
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

#define NPCS 16u
#define FIELDS 5u /* health, rounds, cover_m, danger, objective */
#define TICKS 30u
#define BACK 7u

/* One saved frame: the game's rows and decisions, and the AI's snapshot. */
typedef struct {
    EktNpcCandidates npc[NPCS];
    EktDecision dec[NPCS];
    uint8_t *ai; /* ai_len bytes, owned by the game */
    uint64_t hash;
} Frame;

typedef struct {
    EktThinker *thinker;
    const EktBrain *brain;
    const EktAdapter *adapter;
    EktLife *life;
    size_t ai_len;
} Ai;

/* The game's state for one tick; `late_input` stands for a player's input
 * that arrived after the tick was first simulated. */
static void game_rows(uint64_t tick, int late_input, float *raw) {
    uint64_t x = tick * 0x9e3779b97f4a7c15ull + 1;
    uint32_t i;
    for (i = 0; i < NPCS * FIELDS; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        raw[i] = (float)(x % 1000u) / 10.0f; /* 0 .. 99.9 */
    }
    if (late_input) {
        for (i = 0; i < NPCS; ++i) raw[i * FIELDS] = 1.0f; /* everyone is nearly dead */
    }
}

/* Step `tick` from the frame before it into `cur`. */
static EktStatus step(const Ai *ai, const Frame *prev, Frame *cur, uint64_t tick,
                      int late_input) {
    static float raw[NPCS * FIELDS];
    static uint32_t residents[NPCS];
    EktThinkArgs a;
    EktThinkReport rep;
    EktStatus s;
    uint32_t r;
    /* The AI goes back to where the frame before left it. */
    s = ekt_restore(ai->thinker, ai->life, NULL, prev->ai, ai->ai_len);
    if (s != EKT_STATUS_OK) return s;
    memcpy(cur->npc, prev->npc, sizeof cur->npc);
    memcpy(cur->dec, prev->dec, sizeof cur->dec);
    game_rows(tick, late_input, raw);
    for (r = 0; r < NPCS; ++r) {
        EktNpcCandidates *n = &cur->npc[r];
        residents[r] = r;
        /* The NPC's clocks are the game's: they are in the frame. */
        if (n->last_verb_id == cur->dec[r].action_id) {
            n->verb_age_pulses += 1;
        } else {
            n->prev_verb_id = n->last_verb_id;
            n->last_verb_id = cur->dec[r].action_id;
            n->verb_age_pulses = 0;
        }
    }
    memset(&a, 0, sizeof a);
    a.struct_size = (uint32_t)sizeof a;
    a.batch_rows = NPCS;
    a.brain = ai->brain;
    a.adapter = ai->adapter;
    a.inputs.data = raw;
    a.inputs.len = NPCS * FIELDS;
    a.row_stride = FIELDS;
    a.npcs = cur->npc;
    a.out_decisions = cur->dec;
    a.out_report = &rep;
    a.life = ai->life;
    a.residents = residents;
    a.pulse = tick;
    s = ekt_think(ai->thinker, &a);
    if (s != EKT_STATUS_OK) return s;
    if (rep.rows_failed != 0) {
        fprintf(stderr, "tick %u: %u rows failed\n", (unsigned)tick, (unsigned)rep.rows_failed);
        return EKT_STATUS_INVALID_ARGUMENT;
    }
    s = ekt_snapshot(ai->thinker, ai->life, NULL, cur->ai, ai->ai_len, NULL);
    if (s != EKT_STATUS_OK) return s;
    s = ekt_decisions_hash(cur->dec, NPCS, tick, &cur->hash);
    if (s != EKT_STATUS_OK) return s;
    return ekt_life_hash(ai->life, cur->hash, &cur->hash);
}

int main(int argc, char **argv) {
    const char *brain_path = argc > 1 ? argv[1] : "examples/sample_role.brain";
    const char *adapter_path = argc > 2 ? argv[2] : "examples/sample_role.adapter";
    EktBrain *brain = NULL;
    EktAdapter *adapter = NULL;
    Ai ai;
    static Frame frames[TICKS + 1]; /* frames[t] is the world after tick t */
    uint64_t first[BACK];
    uint32_t r, k, t;

    if (ekt_abi_version() != EKT_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch\n");
        return 1;
    }
    memset(&ai, 0, sizeof ai);
    CHECK(ekt_brain_load_file(brain_path, &brain));
    CHECK(ekt_adapter_load_file(adapter_path, brain, &adapter));
    ai.brain = brain;
    ai.adapter = adapter;
    CHECK(ekt_thinker_create(brain, NPCS, 0, 1, &ai.thinker));
    CHECK(ekt_life_create(NPCS, &ai.life));
    /* The snapshot's size depends only on the handles: ask once. */
    CHECK(ekt_snapshot(ai.thinker, ai.life, NULL, NULL, 0, &ai.ai_len));
    for (t = 0; t <= TICKS; ++t) {
        frames[t].ai = (uint8_t *)malloc(ai.ai_len);
        if (!frames[t].ai) return 1;
    }

    /* Frame 0: the world before the first tick. */
    for (r = 0; r < NPCS; ++r) {
        EktNpcCandidates *n = &frames[0].npc[r];
        n->npc_id = 1000u + r; /* strictly increasing: ekt_think checks */
        n->last_verb_id = EKT_NO_ID;
        n->prev_verb_id = EKT_NO_ID;
        n->legal_count = 4;
        for (k = 0; k < 4; ++k) n->legal_verbs[k] = k;
        n->style_id = r % 2u;
        frames[0].dec[r].verb_id = EKT_NO_ID;
        frames[0].dec[r].action_id = EKT_NO_ID;
        frames[0].dec[r].target_id = EKT_NO_ID;
        frames[0].dec[r].waypoint_id = EKT_NO_ID;
    }
    CHECK(ekt_snapshot(ai.thinker, ai.life, NULL, frames[0].ai, ai.ai_len, NULL));

    /* 1. Thirty ticks. */
    for (t = 1; t <= TICKS; ++t) CHECK(step(&ai, &frames[t - 1], &frames[t], t, 0));
    for (k = 0; k < BACK; ++k) first[k] = frames[TICKS - BACK + 1 + k].hash;

    /* 2. Roll back 7 ticks: step them again from the frame before them. */
    for (t = TICKS - BACK + 1; t <= TICKS; ++t) {
        CHECK(step(&ai, &frames[t - 1], &frames[t], t, 0));
        if (frames[t].hash != first[t - (TICKS - BACK + 1)]) {
            fprintf(stderr, "tick %u: %016llx after the rollback, %016llx before\n", (unsigned)t,
                    (unsigned long long)frames[t].hash,
                    (unsigned long long)first[t - (TICKS - BACK + 1)]);
            return 1;
        }
    }

    /* 3. Roll back again; this time an input for the first tick arrived late. */
    for (t = TICKS - BACK + 1; t <= TICKS; ++t)
        CHECK(step(&ai, &frames[t - 1], &frames[t], t, t == TICKS - BACK + 1));
    if (frames[TICKS - BACK + 1].hash == first[0]) {
        fprintf(stderr, "the late input changed nothing\n");
        return 1;
    }

    printf("ok: core rollback: %u ticks of %u NPCs re-decided to the same hashes from saved "
           "frames (%u AI bytes per frame); a late input changed tick %u\n",
           (unsigned)BACK, (unsigned)NPCS, (unsigned)ai.ai_len, (unsigned)(TICKS - BACK + 1));
    for (t = 0; t <= TICKS; ++t) free(frames[t].ai);
    ekt_life_destroy(ai.life);
    ekt_thinker_destroy(ai.thinker);
    ekt_adapter_destroy(adapter);
    ekt_brain_destroy(brain);
    return 0;
}
