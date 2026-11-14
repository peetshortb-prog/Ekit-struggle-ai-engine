/* The 1.0 core from C: everything here comes from ekt_core.h alone (the
 * functions covered by the ABI freeze, docs/api-1.0.md), not the full ekt.h.
 * Load the sample brain and adapter, decide three NPCs (checking every
 * row's status: a call can succeed while a row fails), name the result,
 * hash the decisions, read why one row decided what it did (the why
 * snapshot of the same call), put the tick on a sync trace, then record the
 * call into a replay, write it and check it re-decides bit for bit. No GPU
 * is needed.
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/core_smoke.c \
 *      lib/libekt.a -lpthread -ldl -lm -o core_smoke
 *   ./core_smoke
 *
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
    const char *replay_path = argc > 3 ? argv[3] : "ekt_core_smoke.ekreplay";
    EktBrain *brain = NULL;
    EktAdapter *adapter = NULL;
    EktThinker *thinker = NULL;
    EktSyncLog *sync = NULL;
    EktReplay *replay = NULL;
    uint32_t verbs[4], verb_count = 0, r;
    const char *verb_names[4] = {"hold_cover", "advance", "flank", "flee"};
    const float fields[ROWS * FIELDS] = {
        20.0f, 20.0f, 2.0f, 3.0f, 0.0f,
        80.0f, 5.0f,  2.0f, 0.1f, 0.0f,
        60.0f, 12.0f, 9.0f, 1.0f, 1.0f,
    };
    EktNpcCandidates cand[ROWS];
    EktDecision before[ROWS], fresh[ROWS];
    EktThinkReport rep;
    EktThinkArgs args;
    EktWhy why[ROWS];
    uint32_t row_status[ROWS];
    uint64_t hash = 0, again = 0, tick_hash = 0;
    size_t sync_len = 0;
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

    /* One batch: zeroed args are every option off. */
    memcpy(fresh, before, sizeof fresh);
    memset(&args, 0, sizeof args);
    args.struct_size = (uint32_t)sizeof args;
    args.batch_rows = ROWS;
    args.brain = brain;
    args.adapter = adapter;
    args.inputs = fv;
    args.row_stride = FIELDS;
    args.npcs = cand;
    args.out_decisions = fresh;
    args.out_report = &rep;
    args.state_version = state_version;
    /* Why each row decided what it did, written by the same call. */
    args.out_why = why;
    args.why_size = (uint32_t)sizeof why[0];
    /* What happened to each row: decided, or why it kept its last decision. */
    args.out_row_status = row_status;
    CHECK(ekt_think(thinker, &args));
    /* EKT_STATUS_OK says the call ran; a row with an infinite input or a
     * reserved word set still fails alone and keeps its last decision. */
    if (rep.rows_processed != ROWS || rep.rows_failed != 0) {
        fprintf(stderr, "expected %u decided rows, got %u (%u failed)\n", ROWS,
                (unsigned)rep.rows_processed, (unsigned)rep.rows_failed);
        return 1;
    }
    for (r = 0; r < ROWS; ++r) {
        if (row_status[r] != EKT_ROW_STATUS_OK) {
            fprintf(stderr, "npc %u: row status %u\n", (unsigned)cand[r].npc_id,
                    (unsigned)row_status[r]);
            return 1;
        }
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

    /* One number for the whole batch: what lockstep peers compare. */
    CHECK(ekt_decisions_hash(fresh, ROWS, 1, &hash));
    CHECK(ekt_decisions_hash(fresh, ROWS, 1, &again));
    if (hash != again) {
        fprintf(stderr, "decisions hash is not repeatable\n");
        return 1;
    }

    /* Row 0's why: its verbs best first, each with its largest terms. */
    if (why[0].version != EKT_WHY_VERSION || why[0].npc_id != cand[0].npc_id ||
        why[0].action_id != fresh[0].action_id || why[0].verb_count != verb_count ||
        why[0].verbs[0].action_id != fresh[0].action_id) {
        fprintf(stderr, "the why snapshot differs from the decision\n");
        return 1;
    }
    CHECK(ekt_brain_name(brain, EKT_NAME_VERB, why[0].verbs[1].action_id, name, sizeof name,
                         NULL));
    printf("npc %u: %.0f%% sure; next best %s at %.0f%%; %u terms, %u vetoes\n",
           (unsigned)why[0].npc_id, 100.0 * (double)why[0].verbs[0].probability, name,
           100.0 * (double)why[0].verbs[1].probability, (unsigned)why[0].term_count,
           (unsigned)why[0].vetoes_total);

    /* The tick on a sync trace, next to the game's own state. */
    CHECK(ekt_sync_open(1u << 16, 0, 0, &sync));
    CHECK(ekt_sync_begin_tick(sync, 1));
    CHECK(ekt_sync_record(sync, 0, 0, fields, sizeof fields));
    CHECK(ekt_sync_record_decisions(sync, 1, fresh, ROWS, NULL, 0));
    CHECK(ekt_sync_end_tick(sync, &tick_hash));
    /* Asking the file's size: a NULL buffer is too small by design. */
    if (ekt_sync_write(sync, NULL, 0, &sync_len) != EKT_STATUS_CAPACITY_EXCEEDED ||
        sync_len == 0) {
        fprintf(stderr, "empty sync trace\n");
        return 1;
    }

    /* Record the call from its own args (plus the decisions it started
     * from), write the replay, and check it re-decides. */
    CHECK(ekt_replay_create(brain, adapter, 1u << 20, ROWS, &replay));
    CHECK(ekt_replay_record_think(replay, &args, before, NULL, NULL));
    CHECK(ekt_replay_write(replay, replay_path));
    CHECK(ekt_replay_check_file(replay_path, &rrep));
    if (rrep.records != 1 || rrep.mismatched_records != 0) {
        fprintf(stderr, "replay: %u records, %u mismatched\n", (unsigned)rrep.records,
                (unsigned)rrep.mismatched_records);
        return 1;
    }

    ekt_replay_destroy(replay);
    ekt_sync_close(sync);
    ekt_thinker_destroy(thinker);
    ekt_adapter_destroy(adapter);
    ekt_brain_destroy(brain);
    remove(replay_path);
    printf("ok: core tier: %u rows decided (hash %016llx), why read, traced "
           "(%u bytes), replay re-decided bit for bit\n",
           (unsigned)ROWS, (unsigned long long)hash, (unsigned)sync_len);
    return 0;
}
