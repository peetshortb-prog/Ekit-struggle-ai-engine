/* Fixed-point rows from the 1.0 core alone (ekt_core.h): a game that keeps
 * its numbers in Q16.16 hands them to ekt_think as they are, records the
 * call with ekt_replay_record_think, and the replay re-decides it bit for
 * bit from the same integers. The game makes no float. No GPU is needed.
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/core_fixed_point.c \
 *      lib/libekt.a -lpthread -ldl -lm -o core_fixed_point
 *   ./core_fixed_point
 *
 * Build (Linux), from the repository root:
 *   cargo build -p ekit-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/core_fixed_point.c target/debug/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_core_fixed_point && ./target/ekt_core_fixed_point
 * Optional arguments: <brain file> <adapter file> <replay file to write>.
 */
#include <stdio.h>
#include <string.h>
#include "ekt_core.h"

#if defined(EKT_H)
#error "core_fixed_point.c must build against ekt_core.h only"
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

#define ROWS 4u
#define FIELDS 5u /* health, rounds, cover_m, danger, objective */
#define TICKS 6u
/* A Q16.16 constant from integers only: whole + num/den. */
#define Q(whole, num, den) ((int32_t)((whole) * 65536 + ((num) * 65536) / (den)))

int main(int argc, char **argv) {
    const char *brain_path = argc > 1 ? argv[1] : "examples/sample_role.brain";
    const char *adapter_path = argc > 2 ? argv[2] : "examples/sample_role.adapter";
    const char *replay_path = argc > 3 ? argv[3] : "ekt_core_fixed_point.ekreplay";
    EktBrain *brain = NULL;
    EktAdapter *adapter = NULL;
    EktThinker *thinker = NULL;
    EktReplay *replay = NULL;
    int32_t rows[ROWS * FIELDS] = {
        Q(90, 0, 1), Q(25, 0, 1), Q(2, 0, 1), Q(0, 1, 5), Q(0, 1, 2),
        Q(40, 0, 1), Q(10, 0, 1), Q(6, 0, 1), Q(1, 1, 5), Q(0, 0, 1),
        Q(75, 0, 1), Q(18, 0, 1), Q(3, 0, 1), Q(0, 3, 5), Q(0, 4, 5),
        Q(20, 0, 1), Q(2, 0, 1),  Q(9, 0, 1), Q(1, 2, 5), Q(0, 0, 1),
    };
    EktNpcCandidates npc[ROWS];
    EktDecision dec[ROWS], before[ROWS];
    EktThinkReport rep;
    EktReplayReport rrep;
    uint64_t hash = 0, tick;
    uint32_t r, k;

    if (ekt_abi_version() != EKT_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch\n");
        return 1;
    }
    CHECK(ekt_brain_load_file(brain_path, &brain));
    CHECK(ekt_adapter_load_file(adapter_path, brain, &adapter));
    CHECK(ekt_thinker_create(brain, ROWS, 0, 1, &thinker));
    CHECK(ekt_replay_create(brain, adapter, 1u << 20, ROWS, &replay));
    memset(npc, 0, sizeof npc);
    memset(dec, 0, sizeof dec);
    for (r = 0; r < ROWS; ++r) {
        npc[r].npc_id = 10u + r;
        npc[r].last_verb_id = EKT_NO_ID;
        npc[r].prev_verb_id = EKT_NO_ID;
        npc[r].legal_count = 4;
        for (k = 0; k < 4; ++k) npc[r].legal_verbs[k] = k;
        dec[r].verb_id = EKT_NO_ID;
        dec[r].action_id = EKT_NO_ID;
        dec[r].target_id = EKT_NO_ID;
        dec[r].waypoint_id = EKT_NO_ID;
    }

    for (tick = 1; tick <= TICKS; ++tick) {
        EktThinkArgs a;
        /* The world moves in integers: health drains, danger rises. */
        for (r = 0; r < ROWS; ++r) {
            rows[r * FIELDS + 0] -= Q(3, 0, 1);
            rows[r * FIELDS + 3] += Q(0, 1, 8);
        }
        memcpy(before, dec, sizeof before);
        memset(&a, 0, sizeof a);
        a.struct_size = (uint32_t)sizeof a;
        a.batch_rows = ROWS;
        a.brain = brain;
        a.adapter = adapter;
        a.row_stride = FIELDS;
        a.input_format = EKT_INPUT_Q16_16;
        a.fixed_inputs = rows;
        a.fixed_input_len = ROWS * FIELDS;
        a.npcs = npc;
        a.out_decisions = dec;
        a.out_report = &rep;
        a.state_version = tick;
        CHECK(ekt_think(thinker, &a));
        if (rep.rows_failed != 0 || !(rep.think_options & EKT_THINK_OPTION_FIXED_POINT)) {
            fprintf(stderr, "tick %u: not a clean fixed-point call\n", (unsigned)tick);
            return 1;
        }
        CHECK(ekt_replay_record_think(replay, &a, before, NULL, NULL));
        CHECK(ekt_decisions_hash(dec, ROWS, hash, &hash));
    }

    CHECK(ekt_replay_write(replay, replay_path));
    CHECK(ekt_replay_check_file(replay_path, &rrep));
    if (rrep.records != TICKS || rrep.mismatched_records != 0) {
        fprintf(stderr, "replay: %u records, %u mismatched\n", (unsigned)rrep.records,
                (unsigned)rrep.mismatched_records);
        return 1;
    }

    ekt_replay_destroy(replay);
    ekt_thinker_destroy(thinker);
    ekt_adapter_destroy(adapter);
    ekt_brain_destroy(brain);
    remove(replay_path);
    printf("ok: core fixed point: %u ticks of Q16.16 rows (hash %016llx) recorded and "
           "re-decided bit for bit\n",
           (unsigned)TICKS, (unsigned long long)hash);
    return 0;
}
