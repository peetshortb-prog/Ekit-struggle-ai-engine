/* Modes from the 1.0 core alone (ekt_core.h): a stealth guard's alert
 * level is a mode of the brain, and the game carries it.
 *   1. each think call writes every row's mode (EktThinkArgs::out_modes)
 *      and status (out_row_status);
 *   2. the game stores the mode with the NPC and sends mode_id and
 *      mode_age_pulses back in the NPC's next row: the round trip;
 *   3. six guards hear a noise grow, see the intruder, then lose them;
 *      every call is recorded with its modes and re-decided bit for bit.
 * No GPU is needed.
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/core_modes.c \
 *      lib/libekt.a -lpthread -ldl -lm -o core_modes
 *   ./core_modes
 *
 * Build (Linux), from the repository root:
 *   cargo build -p ekit-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/core_modes.c target/debug/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_core_modes && ./target/ekt_core_modes
 * Optional arguments: <brain file> <replay file to write>.
 */
#include <stdio.h>
#include <string.h>
#include "ekt_core.h"

#if defined(EKT_H)
#error "core_modes.c must build against ekt_core.h only"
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

#define GUARDS 6u
#define FEATURES 5u /* noise, seen, hp_ratio, cover, alarm */
#define PULSES 40u

/* The game's fields are the brain's features here: an adapter that maps
 * each to itself (a replay re-decides through the adapter it was made with). */
static const char ADAPTER_TEXT[] =
    "schema_version = 1\n"
    "map noise -> noise scale=1.0 bias=0.0 default=0.0\n"
    "map seen -> seen scale=1.0 bias=0.0 default=0.0\n"
    "map hp_ratio -> hp_ratio scale=1.0 bias=0.0 default=1.0\n"
    "map cover -> cover scale=1.0 bias=0.0 default=0.0\n"
    "map alarm -> alarm scale=1.0 bias=0.0 default=0.0\n";

/* What the guards perceive on a pulse: quiet, a growing noise, the
 * intruder in sight, then nothing again. Guard g is g pulses behind. */
static void world(uint64_t pulse, float *feat) {
    uint32_t g;
    for (g = 0; g < GUARDS; ++g) {
        uint64_t t = pulse > g ? pulse - g : 0;
        float noise = 0.0f, seen = 0.0f;
        if (t >= 4 && t < 12) noise = 0.1f * (float)(t - 3);
        if (t >= 10 && t < 16) seen = 0.9f;
        feat[g * FEATURES + 0] = noise;
        feat[g * FEATURES + 1] = seen;
        feat[g * FEATURES + 2] = 1.0f;
        feat[g * FEATURES + 3] = 2.0f;
        feat[g * FEATURES + 4] = seen > 0.0f ? 1.0f : 0.0f;
    }
}

int main(int argc, char **argv) {
    const char *brain_path = argc > 1 ? argv[1] : "examples/stealth_guard_modes.brain";
    const char *replay_path = argc > 2 ? argv[2] : "ekt_core_modes.ekreplay";
    EktBrain *brain = NULL;
    EktAdapter *adapter = NULL;
    EktThinker *thinker = NULL;
    EktReplay *replay = NULL;
    EktNpcCandidates npc[GUARDS];
    EktDecision dec[GUARDS], before[GUARDS];
    EktModeState mode[GUARDS]; /* the game's copy, kept with each NPC */
    uint32_t status[GUARDS];
    float feat[GUARDS * FEATURES];
    EktThinkReport rep;
    EktReplayReport rrep;
    uint32_t verb_count = 0, mode_count = 0, alert = EKT_NO_ID, g, k;
    uint32_t transitions = 0, went_alert = 0;
    uint64_t pulse;
    char name[32], from[32];

    if (ekt_abi_version() != EKT_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch\n");
        return 1;
    }
    CHECK(ekt_brain_load_file(brain_path, &brain));
    CHECK(ekt_adapter_load_text(ADAPTER_TEXT, sizeof ADAPTER_TEXT - 1, brain, &adapter));
    CHECK(ekt_thinker_create(brain, GUARDS, 0, 1, &thinker));
    CHECK(ekt_replay_create(brain, adapter, 1u << 20, GUARDS, &replay));
    CHECK(ekt_brain_name_count(brain, EKT_NAME_VERB, &verb_count));
    CHECK(ekt_brain_name_count(brain, EKT_NAME_MODE, &mode_count));
    for (k = 0; k < mode_count; ++k) {
        CHECK(ekt_brain_name(brain, EKT_NAME_MODE, k, name, sizeof name, NULL));
        if (strcmp(name, "alert") == 0) alert = k;
    }
    if (alert == EKT_NO_ID || verb_count == 0 || verb_count > EKT_MAX_LEGAL_VERBS) {
        fprintf(stderr, "the brain has no alert mode\n");
        return 1;
    }
    memset(npc, 0, sizeof npc);
    memset(dec, 0, sizeof dec);
    memset(mode, 0, sizeof mode); /* mode 0, age 0: a fresh NPC */
    for (g = 0; g < GUARDS; ++g) {
        npc[g].npc_id = 1u + g;
        npc[g].last_verb_id = EKT_NO_ID;
        npc[g].prev_verb_id = EKT_NO_ID;
        npc[g].legal_count = verb_count; /* the mode narrows them */
        for (k = 0; k < verb_count; ++k) npc[g].legal_verbs[k] = k;
        dec[g].verb_id = EKT_NO_ID;
        dec[g].action_id = EKT_NO_ID;
        dec[g].target_id = EKT_NO_ID;
        dec[g].waypoint_id = EKT_NO_ID;
    }

    for (pulse = 1; pulse <= PULSES; ++pulse) {
        EktThinkArgs a;
        world(pulse, feat);
        for (g = 0; g < GUARDS; ++g) {
            /* The round trip: last call's mode goes back in. */
            npc[g].mode_id = mode[g].mode_id;
            npc[g].mode_age_pulses = mode[g].mode_age_pulses;
            if (npc[g].last_verb_id == dec[g].action_id) {
                npc[g].verb_age_pulses += 1;
            } else {
                npc[g].prev_verb_id = npc[g].last_verb_id;
                npc[g].last_verb_id = dec[g].action_id;
                npc[g].verb_age_pulses = 0;
            }
        }
        memcpy(before, dec, sizeof before);
        memset(&a, 0, sizeof a);
        a.struct_size = (uint32_t)sizeof a;
        a.batch_rows = GUARDS;
        a.brain = brain;
        a.adapter = adapter;
        a.inputs.data = feat;
        a.inputs.len = GUARDS * FEATURES;
        a.row_stride = FEATURES;
        a.npcs = npc;
        a.out_decisions = dec;
        a.out_report = &rep;
        a.state_version = pulse;
        a.out_modes = mode;
        a.out_row_status = status;
        CHECK(ekt_think(thinker, &a));
        if (rep.rows_failed != 0) {
            fprintf(stderr, "pulse %u: %u rows failed\n", (unsigned)pulse,
                    (unsigned)rep.rows_failed);
            return 1;
        }
        for (g = 0; g < GUARDS; ++g) {
            if (status[g] != EKT_ROW_STATUS_OK) {
                fprintf(stderr, "pulse %u, guard %u: row status %u\n", (unsigned)pulse,
                        (unsigned)npc[g].npc_id, (unsigned)status[g]);
                return 1;
            }
            if (mode[g].transition != 0) {
                transitions += 1;
                went_alert += mode[g].mode_id == alert;
                if (g == 0) {
                    CHECK(ekt_brain_name(brain, EKT_NAME_MODE, mode[g].from_mode_id, from,
                                         sizeof from, NULL));
                    CHECK(ekt_brain_name(brain, EKT_NAME_MODE, mode[g].mode_id, name,
                                         sizeof name, NULL));
                    printf("pulse %2u: guard 1 %s -> %s\n", (unsigned)pulse, from, name);
                }
            }
        }
        CHECK(ekt_replay_record_think(replay, &a, before, mode, NULL));
    }
    if (went_alert != GUARDS) {
        fprintf(stderr, "%u of %u guards went alert\n", (unsigned)went_alert, (unsigned)GUARDS);
        return 1;
    }

    CHECK(ekt_replay_write(replay, replay_path));
    CHECK(ekt_replay_check_file(replay_path, &rrep));
    if (rrep.records != PULSES || rrep.mismatched_records != 0) {
        fprintf(stderr, "replay: %u records, %u mismatched\n", (unsigned)rrep.records,
                (unsigned)rrep.mismatched_records);
        return 1;
    }

    ekt_replay_destroy(replay);
    ekt_thinker_destroy(thinker);
    ekt_adapter_destroy(adapter);
    ekt_brain_destroy(brain);
    remove(replay_path);
    printf("ok: core modes: %u guards, %u pulses, %u mode changes carried by the game; "
           "recorded and re-decided bit for bit\n",
           (unsigned)GUARDS, (unsigned)PULSES, (unsigned)transitions);
    return 0;
}
