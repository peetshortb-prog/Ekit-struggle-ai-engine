/* Rollback from C: snapshot the AI, run ahead, roll back, re-run, and get
 * the same bits; then ask the brain where its rules are.
 *   1. 32 NPCs of the sample brain with a life table think 20 ticks;
 *   2. ekt_snapshot at tick 20, 8 more ticks (hash each tick);
 *   3. ekt_restore, the same 8 ticks again: the same hashes, and the
 *      thinker refuses an old tick until it is restored;
 *   4. the brain hash, and the file, line and column of each top verb's
 *      action line and its first term, from the why snapshot's rule ids.
 * ekt_snapshot and ekt_restore are in the 1.0 core; the brain hash and
 * rule spans are experimental (ekt_experimental.h). No GPU is needed.
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/rollback.c \
 *      lib/libekt.a -lpthread -ldl -lm -o rollback
 *   ./rollback
 *
 * Build (Linux), from the repository root:
 *   cargo build -p ekit-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -pedantic -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/rollback.c target/debug/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_rollback && ./target/ekt_rollback
 * Optional arguments: <brain file> <adapter file>.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ekt_core.h"
#include "ekt_experimental.h"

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

#define NPCS 32u
#define FIELDS 5u /* health, rounds, cover_m, danger, objective */
#define AHEAD 8u

/* The game's state for one tick: a small deterministic generator. */
static void game_rows(uint64_t tick, float *raw) {
    uint64_t x = tick * 0x9e3779b97f4a7c15ull + 1;
    uint32_t i;
    for (i = 0; i < NPCS * FIELDS; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        raw[i] = (float)(x % 1000u) / 10.0f; /* 0 .. 99.9 */
    }
}

/* One tick: think, then the tick's chained hash of decisions and life. */
static EktStatus tick(EktThinker *th, const EktBrain *brain, const EktAdapter *ad,
                      EktLife *life, EktNpcCandidates *npc, EktDecision *dec,
                      EktWhy *why, uint64_t t, uint64_t *out_hash) {
    static float raw[NPCS * FIELDS];
    static uint32_t residents[NPCS];
    EktThinkArgs a;
    EktStatus s;
    uint32_t r;
    game_rows(t, raw);
    for (r = 0; r < NPCS; ++r) {
        residents[r] = r;
        /* The NPC's clocks live in the game's rows (and roll back with it). */
        if (npc[r].last_verb_id == dec[r].action_id) {
            npc[r].verb_age_pulses += 1;
        } else {
            npc[r].prev_verb_id = npc[r].last_verb_id;
            npc[r].last_verb_id = dec[r].action_id;
            npc[r].verb_age_pulses = 0;
        }
    }
    memset(&a, 0, sizeof a);
    a.struct_size = sizeof a;
    a.batch_rows = NPCS;
    a.brain = brain;
    a.adapter = ad;
    a.inputs.data = raw;
    a.inputs.len = NPCS * FIELDS;
    a.row_stride = FIELDS;
    a.npcs = npc;
    a.out_decisions = dec;
    a.life = life;
    a.residents = residents;
    a.pulse = t; /* the tick: ekt_think refuses one that does not advance */
    if (why) {
        a.out_why = why;
        a.why_size = sizeof *why;
    }
    s = ekt_think(th, &a);
    if (s != EKT_STATUS_OK) return s;
    s = ekt_decisions_hash(dec, NPCS, t, out_hash);
    if (s != EKT_STATUS_OK) return s;
    return ekt_life_hash(life, *out_hash, out_hash);
}

static void print_rule(const EktBrain *brain, uint32_t rule_id, const char *what) {
    uint32_t file = 0;
    EktSourceSpan span;
    char name[256];
    size_t len = 0;
    if (rule_id == 0 || ekt_brain_rule_span(brain, rule_id, &file, &span) != EKT_STATUS_OK) {
        printf("  %s: no source line\n", what);
        return;
    }
    name[0] = '\0';
    if (ekt_brain_name(brain, EKT_NAME_SOURCE_FILE, file, name, sizeof name, &len) != EKT_STATUS_OK)
        name[0] = '\0';
    printf("  %s: %s line %u, column %u (rule 0x%08x)\n", what,
           name[0] ? name : "<brain>", span.line, span.column, rule_id);
}

int main(int argc, char **argv) {
    const char *brain_path = argc > 1 ? argv[1] : "examples/sample_role.brain";
    const char *adapter_path = argc > 2 ? argv[2] : "examples/sample_role.adapter";
    EktBrain *brain = NULL;
    EktAdapter *adapter = NULL;
    EktThinker *th = NULL;
    EktLife *life = NULL;
    static EktNpcCandidates npc[NPCS], npc_saved[NPCS];
    static EktDecision dec[NPCS], dec_saved[NPCS];
    static EktWhy why[NPCS];
    uint64_t first[AHEAD], again[AHEAD], h = 0, t;
    uint8_t brain_hash[32];
    unsigned char *snap = NULL;
    size_t snap_len = 0;
    uint32_t r, k;

    if (ekt_abi_version() != EKT_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch\n");
        return 1;
    }
    CHECK(ekt_brain_load_file(brain_path, &brain));
    CHECK(ekt_adapter_load_file(adapter_path, brain, &adapter));
    CHECK(ekt_thinker_create(brain, NPCS, 0, 1, &th));
    CHECK(ekt_life_create(NPCS, &life));
    memset(npc, 0, sizeof npc);
    memset(dec, 0, sizeof dec);
    for (r = 0; r < NPCS; ++r) {
        npc[r].npc_id = 1000u + r; /* strictly increasing: ekt_think checks */
        npc[r].last_verb_id = EKT_NO_ID;
        npc[r].prev_verb_id = EKT_NO_ID;
        npc[r].legal_count = 4;
        for (k = 0; k < 4; ++k) npc[r].legal_verbs[k] = k;
        npc[r].style_id = r % 2u;
        dec[r].action_id = EKT_NO_ID;
    }

    /* 1. Twenty ticks. */
    for (t = 1; t <= 20; ++t) CHECK(tick(th, brain, adapter, life, npc, dec, NULL, t, &h));

    /* 2. Snapshot at tick 20 (with the game's own rows), run ahead. */
    CHECK(ekt_snapshot(th, life, NULL, NULL, 0, &snap_len)); /* the size */
    snap = (unsigned char *)malloc(snap_len);
    if (!snap) return 1;
    CHECK(ekt_snapshot(th, life, NULL, snap, snap_len, NULL));
    memcpy(npc_saved, npc, sizeof npc);
    memcpy(dec_saved, dec, sizeof dec);
    for (k = 0; k < AHEAD; ++k) CHECK(tick(th, brain, adapter, life, npc, dec, NULL, 21 + k, &first[k]));

    /* 3. Without the restore, tick 21 is in the thinker's past. */
    memcpy(npc, npc_saved, sizeof npc);
    memcpy(dec, dec_saved, sizeof dec);
    if (tick(th, brain, adapter, life, npc, dec, NULL, 21, &h) != EKT_STATUS_TICK_NOT_ADVANCING) {
        fprintf(stderr, "an old tick was not refused\n");
        return 1;
    }
    memcpy(npc, npc_saved, sizeof npc);
    memcpy(dec, dec_saved, sizeof dec);
    CHECK(ekt_restore(th, life, NULL, snap, snap_len));
    for (k = 0; k < AHEAD; ++k) {
        CHECK(tick(th, brain, adapter, life, npc, dec, k + 1 == AHEAD ? why : NULL, 21 + k, &again[k]));
        if (again[k] != first[k]) {
            fprintf(stderr, "tick %u: %016llx after the rollback, %016llx before\n",
                    (unsigned)(21 + k), (unsigned long long)again[k],
                    (unsigned long long)first[k]);
            return 1;
        }
    }
    printf("rollback: %u ticks of %u NPCs re-decided to the same hashes (snapshot %zu bytes)\n",
           AHEAD, NPCS, snap_len);

    /* 4. The brain hash and where the top verb's rules are. */
    CHECK(ekt_brain_hash(brain, brain_hash));
    printf("brain hash: ");
    for (k = 0; k < 32; ++k) printf("%02x", brain_hash[k]);
    printf("\nNPC %u:\n", why[0].npc_id);
    if (why[0].verb_count > 0) {
        const EktWhyVerb *v = &why[0].verbs[0];
        print_rule(brain, v->rule_id, "top verb's action line");
        if (v->term_count > 0) print_rule(brain, why[0].terms[v->term_first].rule_id, "its largest term");
    }
    printf("ok: rollback re-decided bit for bit\n");
    free(snap);
    ekt_life_destroy(life);
    ekt_thinker_destroy(th);
    ekt_adapter_destroy(adapter);
    ekt_brain_destroy(brain);
    return 0;
}
