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
    uint32_t flank = 0, flee = 0, hold = 0, advance = 0, dist_k = 0, threat_k = 0;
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
    CHECK(uae_brain_verb_id(brain, "advance", &advance));
    /* Per-target features, also by name. */
    CHECK(uae_brain_target_feature_id(brain, "distance", &dist_k));
    CHECK(uae_brain_target_feature_id(brain, "threat", &threat_k));

    {
        const float nan = (float)NAN;
        /* Row 0: flee scores highest but is not in the row's legal list.
         * Row 1: under attack (interrupt).
         * Row 2: a field the game lacks this frame (NaN -> adapter default). */
        const float fields[ROWS * FIELDS] = {
            20.0f, 20.0f, 2.0f, 3.0f, 0.0f,
            80.0f, 5.0f,  2.0f, 0.1f, 0.0f,
            0.0f,  0.0f,  0.0f, 0.0f, nan,
        };
        UaeNpcCandidates cand[ROWS];
        UaeDecision live[ROWS], fresh[ROWS];
        UaeTraceEntry trace[ROWS];
        UaeThinkReport rep;
        const uint64_t state_version = 100;
        UaeTensorView fv;
        char fname[64];
        size_t flen = 0;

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
            /* Target 7 is near but dangerous, target 8 far but safe. */
            cand[r].target_features[0 * UAE_MAX_TARGET_FEATURES + dist_k] = 1.0f;
            cand[r].target_features[0 * UAE_MAX_TARGET_FEATURES + threat_k] = 3.0f;
            cand[r].target_features[1 * UAE_MAX_TARGET_FEATURES + dist_k] = 8.0f;
            cand[r].target_features[1 * UAE_MAX_TARGET_FEATURES + threat_k] = 0.0f;
            /* Every verb is legal ... */
            cand[r].legal_count = 4;
            cand[r].legal_verbs[0] = hold;
            cand[r].legal_verbs[1] = advance;
            cand[r].legal_verbs[2] = flank;
            cand[r].legal_verbs[3] = flee;
            live[r].verb_id = 0;
            live[r].action_id = hold;
            live[r].target_id = UAE_NO_ID;
            live[r].waypoint_id = UAE_NO_ID;
            live[r].score = 0.0f;
        }
        /* ... except on row 0, where the game sends only these three, in this order. */
        cand[0].legal_count = 3;
        cand[0].legal_verbs[0] = flank;
        cand[0].legal_verbs[1] = hold;
        cand[0].legal_verbs[2] = advance;
        cand[1].interrupt = 1;
        memcpy(fresh, live, sizeof fresh);

        fv.data = fields;
        fv.len = ROWS * FIELDS;
        CHECK(uae_thinker_think_cpu(thinker, brain, state_version, adapter, fv,
                                    FIELDS, cand, ROWS, fresh, trace, ROWS, &rep));
        printf("rows %u decided, %u failed, %u no legal verb; %llu ns CPU\n",
               (unsigned)rep.rows_processed, (unsigned)rep.rows_failed,
               (unsigned)rep.rows_no_legal,
               (unsigned long long)rep.measured_cpu_ns);
        for (r = 0; r < rep.trace_count; ++r) {
            if (trace[r].top_feature_id == UAE_NO_ID) {
                snprintf(fname, sizeof fname, "%s", "its bias");
            } else {
                CHECK(uae_brain_feature_name(brain, trace[r].top_feature_id,
                                             fname, sizeof fname, &flen));
            }
            printf("npc %u: verb %u target %u waypoint %u score %.3f reason %u "
                   "(moved most by %s)\n",
                   (unsigned)trace[r].npc_id, (unsigned)trace[r].action_id,
                   (unsigned)trace[r].target_id, (unsigned)trace[r].waypoint_id,
                   (double)trace[r].score, (unsigned)trace[r].reason, fname);
        }
        /* verb_id is an index into the row's legal list; action_id is the brain's id. */
        if (fresh[0].action_id != flank ||
            cand[0].legal_verbs[fresh[0].verb_id] != fresh[0].action_id ||
            fresh[1].action_id != flee ||
            fresh[0].target_id != 8 || fresh[0].waypoint_id != 51 ||
            trace[0].reason != UAE_TRACE_REASON_MASKED) {
            fprintf(stderr, "unexpected decisions\n");
            return 1;
        }
        /* The world moved on before we read the result: it is not applied. */
        if (uae_decisions_apply(&rep, state_version + 1, fresh, live, ROWS) !=
                UAE_STATUS_STALE_STATE ||
            live[0].action_id != hold) {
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
