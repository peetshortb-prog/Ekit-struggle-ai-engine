/* Core tier from C: everything here comes from ekt_core.h alone (the
 * ~two dozen functions an integration needs), not the full ekt.h.
 * Load the sample brain and adapter, decide three NPCs, name the result,
 * run one fixed-rows crowd frame, then record the batch into a replay,
 * write it and check it re-decides bit for bit. No GPU is needed.
 * Build (Linux), from the repository root:
 *   cargo build -p ekit-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/core_smoke.c target/debug/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_core_smoke && ./target/ekt_core_smoke
 * Optional arguments: <brain file> <adapter file> <replay file to write>.
 */
#include <stdio.h>
#include <string.h>
#include "ekt_core.h"

#if defined(EKT_H)
#error "core_smoke.c must build against ekt_core.h only"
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

#define ROWS 3u
#define FIELDS 5u /* health, rounds, cover_m, danger, objective */

int main(int argc, char **argv) {
    const char *brain_path = argc > 1 ? argv[1] : "examples/sample_role.brain";
    const char *adapter_path = argc > 2 ? argv[2] : "examples/sample_role.adapter";
    const char *replay_path = argc > 3 ? argv[3] : "target/ekt_core_smoke.ekreplay";
    EktBrain *brain = NULL;
    EktAdapter *adapter = NULL;
    EktThinker *thinker = NULL;
    EktCrowd *crowd = NULL;
    EktReplay *replay = NULL;
    uint32_t verbs[4], verb_count = 0, r;
    const char *verb_names[4] = {"hold_cover", "advance", "flank", "flee"};
    const float fields[ROWS * FIELDS] = {
        20.0f, 20.0f, 2.0f, 3.0f, 0.0f,
        80.0f, 5.0f,  2.0f, 0.1f, 0.0f,
        60.0f, 12.0f, 9.0f, 1.0f, 1.0f,
    };
    EktNpcCandidates cand[ROWS];
    EktDecision before[ROWS], fresh[ROWS], live[ROWS], frame[ROWS];
    EktThinkReport rep;
    EktBudgetReport brep;
    EktReplayReport rrep;
    EktTensorView fv;
    const uint64_t state_version = 7;
    char name[64];

    if (ekt_abi_version() != EKT_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch: header %u, library %u\n",
                (unsigned)EKT_ABI_VERSION, (unsigned)ekt_abi_version());
        return 1;
    }
    CHECK(ekt_brain_load_file(brain_path, &brain));
    CHECK(ekt_adapter_load_file(adapter_path, brain, &adapter));
    CHECK(ekt_thinker_create(brain, ROWS, 0, 1, &thinker));
    CHECK(ekt_brain_name_count(brain, EKT_NAME_VERB, &verb_count));
    for (r = 0; r < 4; ++r) CHECK(ekt_brain_verb_id(brain, verb_names[r], &verbs[r]));

    memset(cand, 0, sizeof cand);
    for (r = 0; r < ROWS; ++r) {
        cand[r].npc_id = 100u + r;
        cand[r].last_verb_id = EKT_NO_ID;
        cand[r].prev_verb_id = EKT_NO_ID;
        cand[r].target_ids[0] = 7;
        cand[r].target_scores[0] = 0.5f;
        cand[r].target_mask = 0x1u;
        cand[r].waypoint_ids[0] = 50;
        cand[r].waypoint_costs[0] = 1.0f;
        cand[r].waypoint_mask = 0x1u;
        cand[r].legal_count = 4;
        memcpy(cand[r].legal_verbs, verbs, sizeof verbs);
        before[r].verb_id = EKT_NO_ID;
        before[r].action_id = EKT_NO_ID;
        before[r].target_id = EKT_NO_ID;
        before[r].waypoint_id = EKT_NO_ID;
        before[r].score = 0.0f;
    }
    fv.data = fields;
    fv.len = ROWS * FIELDS;

    /* One batch. */
    memcpy(fresh, before, sizeof fresh);
    CHECK(ekt_thinker_think_cpu(thinker, brain, state_version, adapter, fv, FIELDS,
                                cand, ROWS, fresh, NULL, 0, &rep));
    if (rep.rows_processed != ROWS) {
        fprintf(stderr, "expected %u decided rows, got %u\n", ROWS,
                (unsigned)rep.rows_processed);
        return 1;
    }
    for (r = 0; r < ROWS; ++r) {
        if (fresh[r].action_id >= verb_count ||
            cand[r].legal_verbs[fresh[r].verb_id] != fresh[r].action_id) {
            fprintf(stderr, "row %u: bad decision\n", (unsigned)r);
            return 1;
        }
        CHECK(ekt_brain_name(brain, EKT_NAME_VERB, fresh[r].action_id, name,
                             sizeof name, NULL));
        printf("npc %u: %s -> target %u (%.3f)\n", (unsigned)cand[r].npc_id, name,
               (unsigned)fresh[r].target_id, (double)fresh[r].score);
    }

    /* The same population as one fixed-rows crowd frame, applied while the
       state still matches: the same decisions. */
    CHECK(ekt_crowd_create(ROWS, &crowd));
    CHECK(ekt_crowd_set_fixed_rows(crowd, ROWS));
    memcpy(frame, before, sizeof frame);
    memcpy(live, before, sizeof live);
    CHECK(ekt_thinker_think_budget(thinker, brain, crowd, 0, state_version, adapter, fv,
                                   FIELDS, cand, frame, NULL, 0, &brep));
    CHECK(ekt_budget_apply(&brep, state_version, frame, live, ROWS));
    if (brep.rows_decided != ROWS || memcmp(live, fresh, sizeof live) != 0) {
        fprintf(stderr, "crowd frame differs from the batch\n");
        return 1;
    }

    /* Record the batch, write the replay, and check it re-decides. */
    CHECK(ekt_replay_create(brain, adapter, 1u << 20, ROWS, &replay));
    CHECK(ekt_replay_record(replay, state_version, fv, FIELDS, cand, ROWS, before, fresh,
                            &rep));
    CHECK(ekt_replay_write(replay, replay_path));
    CHECK(ekt_replay_check_file(replay_path, &rrep));
    if (rrep.records != 1 || rrep.mismatched_records != 0) {
        fprintf(stderr, "replay: %u records, %u mismatched\n", (unsigned)rrep.records,
                (unsigned)rrep.mismatched_records);
        return 1;
    }

    ekt_replay_destroy(replay);
    ekt_crowd_destroy(crowd);
    ekt_thinker_destroy(thinker);
    ekt_adapter_destroy(adapter);
    ekt_brain_destroy(brain);
    remove(replay_path);
    printf("ok: core tier: %u rows decided, crowd frame matched, replay re-decided "
           "bit for bit\n",
           (unsigned)ROWS);
    return 0;
}
