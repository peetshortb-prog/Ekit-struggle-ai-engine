/* ekt_think from C: one args struct for every think call. Decides four NPCs
 * of the sample brain with each 1.0 option in turn:
 *   1. Q16.16 fixed-point rows (as a fixed-point game keeps its numbers);
 *   2. candidate scoring: each NPC scores its own list of cover spots with
 *      the brain's target lines and gets the winning index back;
 *   3. action outcomes: an NPC whose flank failed does not retry it at once;
 *   4. the why snapshot: top verbs, their terms, vetoes;
 *   5. ekt_think_range: two "workers" split the batch and get the same bits.
 * Everything comes from ekt_core.h (the 1.0 core). No GPU is needed.
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/think_args.c \
 *      lib/libekt.a -lpthread -ldl -lm -o think_args
 *   ./think_args
 *
 * Build (Linux), from the repository root:
 *   cargo build -p ekit-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/think_args.c target/debug/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_think_args && ./target/ekt_think_args
 * Optional arguments: <brain file> <adapter file>.
 */
#include <stdio.h>
#include <string.h>
#include "ekt_core.h"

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
#define SPOTS 10u
#define Q(x) ((int32_t)((x) * 65536.0))

int main(int argc, char **argv) {
    const char *brain_path = argc > 1 ? argv[1] : "examples/sample_role.brain";
    const char *adapter_path = argc > 2 ? argv[2] : "examples/sample_role.adapter";
    EktBrain *brain = NULL;
    EktAdapter *adapter = NULL;
    EktThinker *thinker = NULL, *worker_a = NULL, *worker_b = NULL;
    /* The game's numbers in Q16.16: health, rounds, cover_m, danger, objective. */
    const int32_t rows_q16[ROWS * FIELDS] = {
        Q(90), Q(25), Q(2), Q(0.2), Q(0.5),
        Q(40), Q(10), Q(6), Q(1.2), Q(0),
        Q(75), Q(18), Q(3), Q(0.6), Q(0.8),
        Q(20), Q(2),  Q(9), Q(1.4), Q(0),
    };
    const char *verb_names[4] = {"hold_cover", "advance", "flank", "flee"};
    uint32_t verbs[4], r, i;
    EktNpcCandidates npc[ROWS];
    EktCandidate spots[ROWS * SPOTS];
    EktCandidateRun runs[ROWS];
    uint32_t outcomes[ROWS] = {EKT_OUTCOME_RUNNING, EKT_OUTCOME_FAILED,
                               EKT_OUTCOME_SUCCEEDED, EKT_OUTCOME_NONE};
    EktDecision before[ROWS], dec[ROWS], split[ROWS];
    uint32_t spot[ROWS], split_spot[ROWS];
    uint32_t status[ROWS], split_status[ROWS];
    static EktWhy why[ROWS], split_why[ROWS];
    EktThinkReport rep;
    EktThinkArgs args;
    char name[64];

    if (ekt_abi_version() != EKT_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch\n");
        return 1;
    }
    CHECK(ekt_brain_load_file(brain_path, &brain));
    CHECK(ekt_adapter_load_file(adapter_path, brain, &adapter));
    CHECK(ekt_thinker_create(brain, ROWS, 0, 1, &thinker));
    for (r = 0; r < 4; ++r) CHECK(ekt_brain_verb_id(brain, verb_names[r], &verbs[r]));

    memset(npc, 0, sizeof npc);
    for (r = 0; r < ROWS; ++r) {
        npc[r].npc_id = 100u + r;
        npc[r].last_verb_id = verbs[2]; /* every NPC is flanking */
        npc[r].prev_verb_id = EKT_NO_ID;
        npc[r].verb_age_pulses = 3;
        npc[r].legal_count = 4;
        memcpy(npc[r].legal_verbs, verbs, sizeof verbs);
        /* target_* stay empty: the candidate list replaces them. */
        before[r].verb_id = before[r].action_id = EKT_NO_ID;
        before[r].target_id = before[r].waypoint_id = EKT_NO_ID;
        before[r].score = 0.0f;
        /* Ten cover spots per NPC: distance and threat (the brain's
           target_features), the game's own affinity, any verb may use them. */
        runs[r].first = r * SPOTS;
        runs[r].count = SPOTS;
        for (i = 0; i < SPOTS; ++i) {
            EktCandidate *c = &spots[r * SPOTS + i];
            memset(c, 0, sizeof *c);
            c->id = 1000u * (r + 1) + i;
            c->action_id = EKT_NO_ID;
            c->score = 0.05f * (float)((i * 7 + r) % 5);
            c->features[0] = 0.5f + (float)((i * 3 + r) % 10); /* distance */
            c->features[1] = 0.1f * (float)((i * 5 + 2 * r) % 10); /* threat */
        }
    }

    /* One call, every option on. */
    memcpy(dec, before, sizeof dec);
    {
        /* Every option off, struct_size set. */
        const EktThinkArgs init = EKT_THINK_ARGS_INIT;
        args = init;
    }
    args.batch_rows = ROWS;
    args.brain = brain;
    args.adapter = adapter;
    args.row_stride = FIELDS;
    args.input_format = EKT_INPUT_Q16_16;
    args.fixed_inputs = rows_q16;
    args.fixed_input_len = ROWS * FIELDS;
    args.npcs = npc;
    args.out_decisions = dec;
    args.out_report = &rep;
    args.candidate_runs = runs;
    args.candidate_list = spots;
    args.candidate_count = ROWS * SPOTS;
    args.out_candidate = spot;
    args.outcomes = outcomes;
    args.out_why = why;
    args.why_size = (uint32_t)sizeof(EktWhy);
    args.out_row_status = status;
    CHECK(ekt_think(thinker, &args));
    /* The call ran; did every row? A failed row keeps its last decision. */
    if (rep.rows_processed != ROWS || rep.rows_failed != 0) {
        fprintf(stderr, "expected %u decided rows, got %u (%u failed)\n", ROWS,
                (unsigned)rep.rows_processed, (unsigned)rep.rows_failed);
        return 1;
    }
    for (r = 0; r < ROWS; ++r) {
        const EktWhy *w = &why[r];
        if (status[r] != EKT_ROW_STATUS_OK) {
            fprintf(stderr, "npc %u: row status %u\n", (unsigned)npc[r].npc_id,
                    (unsigned)status[r]);
            return 1;
        }
        CHECK(ekt_brain_name(brain, EKT_NAME_VERB, dec[r].action_id, name, sizeof name,
                             NULL));
        printf("npc %u (outcome %u): %s", (unsigned)npc[r].npc_id, (unsigned)outcomes[r],
               name);
        if (spot[r] != EKT_NO_ID) {
            if (spots[runs[r].first + spot[r]].id != dec[r].target_id) {
                fprintf(stderr, "candidate index and target_id disagree\n");
                return 1;
            }
            printf(" -> spot #%u (id %u)", (unsigned)spot[r], (unsigned)dec[r].target_id);
        }
        printf(", p=%.3f\n", (double)dec[r].score);
        if (w->version != EKT_WHY_VERSION || w->action_id != dec[r].action_id ||
            w->verb_count == 0) {
            fprintf(stderr, "bad why snapshot\n");
            return 1;
        }
        for (i = 0; i < w->verb_count; ++i) {
            const EktWhyVerb *v = &w->verbs[i];
            CHECK(ekt_brain_name(brain, EKT_NAME_VERB, v->action_id, name, sizeof name, NULL));
            printf("    %-10s p=%.3f logit=%.2f (bias %.2f, target %.2f, switch %.2f, "
                   "%u terms)\n",
                   name, (double)v->probability, (double)v->logit, (double)v->bias,
                   (double)v->target_term, (double)v->switch_term, (unsigned)v->term_count);
        }
        for (i = 0; i < w->veto_count; ++i) {
            CHECK(ekt_brain_name(brain, EKT_NAME_VERB, w->vetoes[i].action_id, name,
                                 sizeof name, NULL));
            printf("    vetoed %s (kind %u)\n", name, (unsigned)w->vetoes[i].kind);
        }
    }
    /* The NPC whose flank failed did not retry it. */
    if (dec[1].action_id == verbs[2]) {
        fprintf(stderr, "a failed flank was retried at once\n");
        return 1;
    }

    /* Two workers, two ranges, any order: the same bits as one call. */
    CHECK(ekt_thinker_create(brain, 2, 0, 1, &worker_a));
    CHECK(ekt_thinker_create(brain, 2, 0, 1, &worker_b));
    memcpy(split, before, sizeof split);
    args.out_decisions = split;
    args.out_candidate = split_spot;
    args.out_why = split_why;
    args.out_row_status = split_status;
    args.out_report = NULL;
    CHECK(ekt_think_range(worker_b, &args, 2, 2));
    CHECK(ekt_think_range(worker_a, &args, 0, 2));
    if (memcmp(split, dec, sizeof dec) != 0 || memcmp(split_spot, spot, sizeof spot) != 0 ||
        memcmp(split_why, why, sizeof why) != 0 ||
        memcmp(split_status, status, sizeof status) != 0) {
        fprintf(stderr, "a split batch decided differently\n");
        return 1;
    }

    ekt_thinker_destroy(worker_a);
    ekt_thinker_destroy(worker_b);
    ekt_thinker_destroy(thinker);
    ekt_adapter_destroy(adapter);
    ekt_brain_destroy(brain);
    printf("ok: ekt_think with fixed-point rows, candidates, outcomes and why; "
           "split batch identical\n");
    return 0;
}
