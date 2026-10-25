/* CPU thinker from C: load the readable sample brain and adapter by path,
 * look verbs up by name, decide for three NPCs, read the trace, and apply
 * the result only while the game's state_version still matches.
 * No GPU is needed on this path.
 * Build (Linux), from the repository root:
 *   cargo build -p uae-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/uae-ffi/include \
 *      crates/uae-ffi/examples/c/think_cpu.c target/debug/libuae_ffi.a \
 *      -lpthread -ldl -lm -o target/uae_think_cpu && ./target/uae_think_cpu
 * Optional arguments: <brain file> <adapter file>.
 */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "uae.h"

#define CHECK(expr)                                                        \
    do {                                                                   \
        UaeStatus s_ = (expr);                                             \
        if (s_ != UAE_STATUS_OK) {                                         \
            char msg_[256];                                                \
            uae_last_error_message(msg_, sizeof msg_);                     \
            fprintf(stderr, "%s failed: %s (%s)\n", #expr,                 \
                    uae_status_str((int32_t)s_), msg_);                    \
            return 1;                                                      \
        }                                                                  \
    } while (0)

#define ROWS 3u
#define FIELDS 5u /* health, rounds, cover_m, danger, objective */
#define VERBS 4u

int main(int argc, char **argv) {
    const char *brain_path = argc > 1 ? argv[1] : "examples/sample_role.brain";
    const char *adapter_path = argc > 2 ? argv[2] : "examples/sample_role.adapter";
    UaeBrain *brain = NULL;
    UaeAdapter *adapter = NULL;
    UaeThinker *thinker = NULL;
    uint32_t flank = 0, flee = 0, hold = 0;
    uint32_t r;

    if (uae_abi_version() != UAE_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch: header %u, library %u\n",
                (unsigned)UAE_ABI_VERSION, (unsigned)uae_abi_version());
        return 1;
    }
    /* Parse and check off the decision path, once, at load. */
    CHECK(uae_brain_load_file(brain_path, &brain));
    CHECK(uae_adapter_load_file(adapter_path, brain, &adapter));
    CHECK(uae_thinker_create(brain, ROWS, ROWS, &thinker));
    /* Verb ids come from names, so reordering the file cannot break the mod. */
    CHECK(uae_brain_verb_id(brain, "flank", &flank));
    CHECK(uae_brain_verb_id(brain, "flee", &flee));
    CHECK(uae_brain_verb_id(brain, "hold_cover", &hold));

    {
        const float nan = (float)NAN;
        /* Row 0: flee scores highest but the game masks it.
         * Row 1: under attack (interrupt).
         * Row 2: a field the game lacks this frame (NaN -> adapter default). */
        const float fields[ROWS * FIELDS] = {
            20.0f, 20.0f, 2.0f, 3.0f, 0.0f,
            80.0f, 5.0f,  2.0f, 0.1f, 0.0f,
            0.0f,  0.0f,  0.0f, 0.0f, nan,
        };
        float mask[ROWS * VERBS];
        UaeNpcCandidates cand[ROWS];
        UaeDecision live[ROWS], fresh[ROWS];
        UaeTraceEntry trace[ROWS];
        UaeThinkReport rep;
        const uint64_t state_version = 100;
        UaeTensorView fv, mv;
        char fname[64];
        size_t flen = 0;

        for (r = 0; r < ROWS * VERBS; ++r) mask[r] = 1.0f;
        mask[0 * VERBS + flee] = 0.0f;
        memset(cand, 0, sizeof cand);
        for (r = 0; r < ROWS; ++r) {
            cand[r].npc_id = 1000u + r;
            cand[r].trace_sample = 1;
            cand[r].last_verb_id = UAE_NO_ID;
            cand[r].target_ids[0] = 7;  /* the player */
            cand[r].target_ids[1] = 8;  /* a rival */
            cand[r].target_scores[0] = 0.4f;
            cand[r].target_scores[1] = 0.9f;
            cand[r].target_mask = 0x3u;
            cand[r].waypoint_ids[0] = 50;
            cand[r].waypoint_ids[1] = 51;
            cand[r].waypoint_costs[0] = 3.0f;
            cand[r].waypoint_costs[1] = 1.0f;
            cand[r].waypoint_mask = 0x3u;
            live[r].verb_id = hold;
            live[r].target_id = UAE_NO_ID;
            live[r].waypoint_id = UAE_NO_ID;
            live[r].score = 0.0f;
        }
        cand[1].interrupt = 1;
        memcpy(fresh, live, sizeof fresh);

        fv.data = fields;
        fv.len = ROWS * FIELDS;
        mv.data = mask;
        mv.len = ROWS * VERBS;
        CHECK(uae_thinker_think_cpu(thinker, brain, state_version, adapter, fv,
                                    FIELDS, mv, cand, ROWS, fresh, trace, ROWS,
                                    &rep));
        printf("rows %u decided, %u failed, %u no legal verb; %llu ns CPU\n",
               (unsigned)rep.rows_processed, (unsigned)rep.rows_failed,
               (unsigned)rep.rows_no_legal,
               (unsigned long long)rep.measured_cpu_ns);
        for (r = 0; r < rep.trace_count; ++r) {
            if (trace[r].top_feature_id == UAE_NO_ID) {
                strcpy(fname, "its bias");
            } else {
                CHECK(uae_brain_feature_name(brain, trace[r].top_feature_id,
                                             fname, sizeof fname, &flen));
            }
            printf("npc %u: verb %u target %u waypoint %u score %.3f reason %u "
                   "(moved most by %s)\n",
                   (unsigned)trace[r].npc_id, (unsigned)trace[r].verb_id,
                   (unsigned)trace[r].target_id, (unsigned)trace[r].waypoint_id,
                   (double)trace[r].score, (unsigned)trace[r].reason, fname);
        }
        if (fresh[0].verb_id != flank || fresh[1].verb_id != flee ||
            fresh[0].target_id != 8 || fresh[0].waypoint_id != 51 ||
            trace[0].reason != UAE_TRACE_REASON_MASKED) {
            fprintf(stderr, "unexpected decisions\n");
            return 1;
        }
        /* The world moved on before we read the result: it is not applied. */
        if (uae_decisions_apply(&rep, state_version + 1, fresh, live, ROWS) !=
                UAE_STATUS_STALE_STATE ||
            live[0].verb_id != hold) {
            fprintf(stderr, "stale result was applied\n");
            return 1;
        }
        CHECK(uae_decisions_apply(&rep, state_version, fresh, live, ROWS));
    }

    uae_thinker_destroy(thinker);
    uae_adapter_destroy(adapter);
    uae_brain_destroy(brain);
    printf("ok: CPU thinker decided %u NPCs from the text brain\n", (unsigned)ROWS);
    return 0;
}
