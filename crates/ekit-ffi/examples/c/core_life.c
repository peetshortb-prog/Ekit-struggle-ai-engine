/* A life table from the 1.0 core alone (ekt_core.h): residents that
 * remember what the game tells them, and a replay that proves it.
 *   1. 8 NPCs of the showcase soldier think 12 pulses with a life table;
 *   2. on pulse 4 the game reports `was_shot` for one of them
 *      (ekt_life_push_event), on pulse 8 it resets another (ekt_life_clear);
 *   3. every call is recorded with ekt_replay_record_think: the residents'
 *      state before it comes from ekt_life_save_rows;
 *   4. the replay is written and re-decided bit for bit, residents included.
 * No GPU is needed.
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/core_life.c \
 *      lib/libekt.a -lpthread -ldl -lm -o core_life
 *   ./core_life
 *
 * Build (Linux), from the repository root:
 *   cargo build -p ekit-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/core_life.c target/debug/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_core_life && ./target/ekt_core_life
 * Optional arguments: <brain file> <adapter file> <replay file to write>.
 */
#include <stdio.h>
#include <string.h>
#include "ekt_core.h"

#if defined(EKT_H)
#error "core_life.c must build against ekt_core.h only"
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

#define NPCS 8u
#define FIELDS 5u /* health, rounds, cover_m, danger, objective */
#define PULSES 12u

/* The game's state for one pulse: a small deterministic generator. */
static void game_rows(uint64_t pulse, float *raw) {
    uint64_t x = pulse * 0x9e3779b97f4a7c15ull + 1;
    uint32_t i;
    for (i = 0; i < NPCS * FIELDS; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        raw[i] = (float)(x % 1000u) / 10.0f; /* 0 .. 99.9 */
    }
}

/* The id of the brain's event `name`, or EKT_NO_ID. */
static uint32_t event_id(const EktBrain *brain, const char *name) {
    uint32_t n = 0, i;
    char buf[64];
    if (ekt_brain_name_count(brain, EKT_NAME_EVENT, &n) != EKT_STATUS_OK) return EKT_NO_ID;
    for (i = 0; i < n; ++i) {
        if (ekt_brain_name(brain, EKT_NAME_EVENT, i, buf, sizeof buf, NULL) == EKT_STATUS_OK &&
            strcmp(buf, name) == 0)
            return i;
    }
    return EKT_NO_ID;
}

int main(int argc, char **argv) {
    const char *brain_path = argc > 1 ? argv[1] : "examples/showcase_soldier.brain";
    const char *adapter_path = argc > 2 ? argv[2] : "examples/sample_role.adapter";
    const char *replay_path = argc > 3 ? argv[3] : "ekt_core_life.ekreplay";
    EktBrain *brain = NULL;
    EktAdapter *adapter = NULL;
    EktThinker *thinker = NULL;
    EktLife *life = NULL;
    EktReplay *replay = NULL;
    static EktNpcCandidates npc[NPCS];
    static float raw[NPCS * FIELDS];
    static uint32_t life_before[NPCS * EKT_LIFE_ROW_WORDS];
    EktDecision dec[NPCS], before[NPCS];
    uint32_t residents[NPCS], verb_count = 0, shot, r, k;
    uint64_t pulse, quiet = 0, shaken = 0;
    EktThinkReport rep;
    EktReplayReport rrep;

    if (ekt_abi_version() != EKT_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch\n");
        return 1;
    }
    CHECK(ekt_brain_load_file(brain_path, &brain));
    CHECK(ekt_adapter_load_file(adapter_path, brain, &adapter));
    CHECK(ekt_thinker_create(brain, NPCS, 0, 1, &thinker));
    CHECK(ekt_life_create(NPCS, &life));
    CHECK(ekt_replay_create(brain, adapter, 1u << 20, NPCS, &replay));
    CHECK(ekt_brain_name_count(brain, EKT_NAME_VERB, &verb_count));
    shot = event_id(brain, "was_shot");
    if (shot == EKT_NO_ID || verb_count == 0 || verb_count > EKT_MAX_LEGAL_VERBS) {
        fprintf(stderr, "the brain has no was_shot event\n");
        return 1;
    }
    memset(npc, 0, sizeof npc);
    memset(dec, 0, sizeof dec);
    for (r = 0; r < NPCS; ++r) {
        residents[r] = r;
        npc[r].npc_id = 500u + r; /* strictly increasing: ekt_think checks */
        npc[r].last_verb_id = EKT_NO_ID;
        npc[r].prev_verb_id = EKT_NO_ID;
        npc[r].legal_count = verb_count;
        for (k = 0; k < verb_count; ++k) npc[r].legal_verbs[k] = k;
        dec[r].verb_id = EKT_NO_ID;
        dec[r].action_id = EKT_NO_ID;
        dec[r].target_id = EKT_NO_ID;
        dec[r].waypoint_id = EKT_NO_ID;
    }

    for (pulse = 1; pulse <= PULSES; ++pulse) {
        EktThinkArgs a;
        /* What happened in the game since the last pulse. */
        if (pulse == 4) {
            CHECK(ekt_life_hash(life, 0, &quiet));
            CHECK(ekt_life_push_event(life, 2, shot));
            CHECK(ekt_life_hash(life, 0, &shaken));
        }
        if (pulse == 8) CHECK(ekt_life_clear(life, 5)); /* NPC 5 died and respawned */
        game_rows(pulse, raw);
        for (r = 0; r < NPCS; ++r) {
            if (npc[r].last_verb_id == dec[r].action_id) {
                npc[r].verb_age_pulses += 1;
            } else {
                npc[r].prev_verb_id = npc[r].last_verb_id;
                npc[r].last_verb_id = dec[r].action_id;
                npc[r].verb_age_pulses = 0;
            }
        }
        /* The record needs what the call started from: the decisions (in/out)
         * and each resident's state. */
        memcpy(before, dec, sizeof before);
        CHECK(ekt_life_save_rows(life, residents, NPCS, life_before,
                                 sizeof life_before / sizeof life_before[0]));
        memset(&a, 0, sizeof a);
        a.struct_size = (uint32_t)sizeof a;
        a.batch_rows = NPCS;
        a.brain = brain;
        a.adapter = adapter;
        a.inputs.data = raw;
        a.inputs.len = NPCS * FIELDS;
        a.row_stride = FIELDS;
        a.npcs = npc;
        a.out_decisions = dec;
        a.out_report = &rep;
        a.life = life;
        a.residents = residents;
        a.pulse = pulse;
        CHECK(ekt_think(thinker, &a));
        if (rep.rows_failed != 0) {
            fprintf(stderr, "pulse %u: %u rows failed\n", (unsigned)pulse,
                    (unsigned)rep.rows_failed);
            return 1;
        }
        CHECK(ekt_replay_record_think(replay, &a, before, NULL, life_before));
    }
    if (quiet == shaken) {
        fprintf(stderr, "the event did not reach the life table\n");
        return 1;
    }

    CHECK(ekt_replay_write(replay, replay_path));
    CHECK(ekt_replay_check_file(replay_path, &rrep));
    if (rrep.records != PULSES || rrep.life_records != PULSES || rrep.mismatched_records != 0) {
        fprintf(stderr, "replay: %u records (%u life), %u mismatched\n", (unsigned)rrep.records,
                (unsigned)rrep.life_records, (unsigned)rrep.mismatched_records);
        return 1;
    }

    ekt_replay_destroy(replay);
    ekt_life_destroy(life);
    ekt_thinker_destroy(thinker);
    ekt_adapter_destroy(adapter);
    ekt_brain_destroy(brain);
    remove(replay_path);
    printf("ok: core life: %u pulses of %u residents (one event, one reset) recorded and "
           "re-decided bit for bit\n",
           (unsigned)PULSES, (unsigned)NPCS);
    return 0;
}
