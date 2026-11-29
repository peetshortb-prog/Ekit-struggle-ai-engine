/* CPU thinker from C: load the readable sample brain and adapter by path,
 * look verbs up by name, decide for three NPCs, read the trace, and apply
 * the result only while the game's state_version still matches.
 * No GPU is needed on this path.
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/think_cpu.c \
 *      lib/libekt.a -lpthread -ldl -lm -o think_cpu
 *   ./think_cpu
 *
 * Build (Linux), from the repository root:
 *   cargo build -p ekit-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/think_cpu.c target/debug/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_think_cpu && ./target/ekt_think_cpu
 * Optional arguments: <brain file> <adapter file>.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* Calls the deprecated ekt_thinker_think_* wrappers on purpose (they stay
 * in the ABI): silence their EKT_DEPRECATED warnings for -Werror builds. */
#define EKT_NO_DEPRECATION_WARNINGS
#include "ekt.h"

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
#define VERBS 4u

/* A game clock for the budget section: every reading is `*user` ns after the
 * one before, so the budgeted frames are the same on every machine. */
static uint64_t g_clock_ns;
static uint64_t game_clock(void *user) {
    g_clock_ns += *(const uint64_t *)user;
    return g_clock_ns;
}

int main(int argc, char **argv) {
    const char *brain_path = argc > 1 ? argv[1] : "examples/sample_role.brain";
    const char *adapter_path = argc > 2 ? argv[2] : "examples/sample_role.adapter";
    EktBrain *brain = NULL;
    EktAdapter *adapter = NULL;
    EktThinker *thinker = NULL;
    uint32_t flank = 0, flee = 0, hold = 0, advance = 0, dist_k = 0, threat_k = 0;
    uint32_t aggressive = 0;
    uint32_t r;

    if (ekt_abi_version() != EKT_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch: header %u, library %u\n",
                (unsigned)EKT_ABI_VERSION, (unsigned)ekt_abi_version());
        return 1;
    }
    /* Parse and check off the decision path, once, at load. */
    CHECK(ekt_brain_load_file(brain_path, &brain));
    CHECK(ekt_adapter_load_file(adapter_path, brain, &adapter));
    {
        /* Lint at load: lines that load fine but a call may not use. This
           brain has goals, which only ekt_thinker_think_life reads. */
        char lint[1024];
        size_t lint_len = 0;
        uint32_t lint_count = 0;
        CHECK(ekt_brain_lint(brain, lint, sizeof lint, &lint_len, &lint_count));
        if (lint_count != 1 || strstr(lint, "life-only: ") != lint) {
            fprintf(stderr, "unexpected lint (%u): %s\n", (unsigned)lint_count, lint);
            return 1;
        }
        printf("lint: %s", lint);
    }
    CHECK(ekt_thinker_create(brain, ROWS, ROWS, 1, &thinker));
    /* Verb ids come from names, so reordering the file cannot break the mod. */
    CHECK(ekt_brain_verb_id(brain, "flank", &flank));
    CHECK(ekt_brain_verb_id(brain, "flee", &flee));
    CHECK(ekt_brain_verb_id(brain, "hold_cover", &hold));
    CHECK(ekt_brain_verb_id(brain, "advance", &advance));
    /* Per-target features, also by name. */
    CHECK(ekt_brain_target_feature_id(brain, "distance", &dist_k));
    CHECK(ekt_brain_target_feature_id(brain, "threat", &threat_k));
    /* Playstyles, by name too (the first style in 'styles = ...' is 0). */
    CHECK(ekt_brain_style_id(brain, "aggressive", &aggressive));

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
        EktNpcCandidates cand[ROWS];
        EktDecision live[ROWS], fresh[ROWS];
        EktTraceEntry trace[ROWS];
        EktThinkReport rep;
        const uint64_t state_version = 100;
        EktTensorView fv;
        char fname[64];
        size_t flen = 0;

        memset(cand, 0, sizeof cand);
        for (r = 0; r < ROWS; ++r) {
            cand[r].npc_id = 1000u + r;
            cand[r].trace_sample = 1;
            cand[r].last_verb_id = EKT_NO_ID;
            cand[r].prev_verb_id = EKT_NO_ID;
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
            cand[r].target_features[0 * EKT_MAX_TARGET_FEATURES + dist_k] = 1.0f;
            cand[r].target_features[0 * EKT_MAX_TARGET_FEATURES + threat_k] = 3.0f;
            cand[r].target_features[1 * EKT_MAX_TARGET_FEATURES + dist_k] = 8.0f;
            cand[r].target_features[1 * EKT_MAX_TARGET_FEATURES + threat_k] = 0.0f;
            /* Every verb is legal ... */
            cand[r].legal_count = 4;
            cand[r].legal_verbs[0] = hold;
            cand[r].legal_verbs[1] = advance;
            cand[r].legal_verbs[2] = flank;
            cand[r].legal_verbs[3] = flee;
            live[r].verb_id = 0;
            live[r].action_id = hold;
            live[r].target_id = EKT_NO_ID;
            live[r].waypoint_id = EKT_NO_ID;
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
        CHECK(ekt_thinker_think_cpu(thinker, brain, state_version, adapter, fv,
                                    FIELDS, cand, ROWS, fresh, trace, ROWS, &rep));
        printf("rows %u decided, %u failed, %u no legal verb; %llu ns CPU\n",
               (unsigned)rep.rows_processed, (unsigned)rep.rows_failed,
               (unsigned)rep.rows_no_legal,
               (unsigned long long)rep.measured_cpu_ns);
        for (r = 0; r < rep.trace_count; ++r) {
            if (trace[r].top_feature_id == EKT_NO_ID) {
                snprintf(fname, sizeof fname, "%s", "its bias");
            } else {
                CHECK(ekt_brain_feature_name(brain, trace[r].top_feature_id,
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
            trace[0].reason != EKT_TRACE_REASON_MASKED) {
            fprintf(stderr, "unexpected decisions\n");
            return 1;
        }
        /* The same three NPCs in compact rows: 2 targets and 2 waypoints each
         * instead of 32 and 8 slots, and the same decisions bit for bit. */
        {
            EktCompactRow crow[ROWS];
            EktCompactTarget ctgt[ROWS * 2];
            EktCompactWaypoint cwp[ROWS * 2];
            uint32_t clegal[ROWS * EKT_MAX_LEGAL_VERBS];
            EktDecision cfresh[ROWS];
            EktThinkReport crep;
            uint32_t nl = 0, k;
            memset(crow, 0, sizeof crow);
            memset(ctgt, 0, sizeof ctgt);
            for (r = 0; r < ROWS; ++r) {
                crow[r].npc_id = cand[r].npc_id;
                crow[r].interrupt = cand[r].interrupt;
                crow[r].trace_sample = 1;
                crow[r].last_verb_id = EKT_NO_ID;
                crow[r].prev_verb_id = EKT_NO_ID;
                crow[r].first_target = r * 2;
                crow[r].target_count = 2;
                crow[r].first_waypoint = r * 2;
                crow[r].waypoint_count = 2;
                crow[r].first_legal = nl;
                crow[r].legal_count = cand[r].legal_count;
                for (k = 0; k < cand[r].legal_count; ++k) clegal[nl++] = cand[r].legal_verbs[k];
                for (k = 0; k < 2; ++k) {
                    ctgt[r * 2 + k].id = cand[r].target_ids[k];
                    ctgt[r * 2 + k].score = cand[r].target_scores[k];
                    memcpy(ctgt[r * 2 + k].features,
                           &cand[r].target_features[k * EKT_MAX_TARGET_FEATURES],
                           sizeof ctgt[0].features);
                    cwp[r * 2 + k].id = cand[r].waypoint_ids[k];
                    cwp[r * 2 + k].cost = cand[r].waypoint_costs[k];
                }
            }
            memcpy(cfresh, live, sizeof cfresh);
            CHECK(ekt_thinker_think_compact(thinker, brain, NULL, NULL, 0, state_version,
                                            adapter, fv, FIELDS, crow, ROWS, ctgt, ROWS * 2,
                                            cwp, ROWS * 2, clegal, nl, cfresh, NULL, 0, &crep));
            for (r = 0; r < ROWS; ++r) {
                if (memcmp(&cfresh[r], &fresh[r], sizeof fresh[r]) != 0) {
                    fprintf(stderr, "compact row %u decided differently\n", (unsigned)r);
                    return 1;
                }
            }
            printf("compact rows: same %u decisions from %u bytes instead of %u\n",
                   (unsigned)ROWS,
                   (unsigned)(sizeof crow + sizeof ctgt + sizeof cwp + nl * sizeof(uint32_t)),
                   (unsigned)sizeof cand);
        }
        /* Why did row 0 flank? Every term behind every verb, for a debugger. */
        {
            EktExplainVerb ev[8];
            EktExplainTerm et[64];
            EktExplainReport er;
            uint32_t v;
            CHECK(ekt_explain_row(brain, adapter, fields, FIELDS, &cand[0], live[0], NULL, 0, 0,
                                  ev, 8, et, 64, &er));
            if (er.decision.action_id != fresh[0].action_id) {
                fprintf(stderr, "explain: decision differs from the thinker's\n");
                return 1;
            }
            for (v = 0; v < er.verb_count; ++v) {
                printf("  explain verb %u: logit %.3f = bias %.3f + %u feature terms + target %.3f"
                       " + switch %.3f; p %.3f%s\n",
                       (unsigned)ev[v].action_id, (double)ev[v].logit, (double)ev[v].bias,
                       (unsigned)ev[v].term_count, (double)ev[v].target_term,
                       (double)ev[v].switch_term, (double)ev[v].probability,
                       ev[v].legal ? "" : " (not legal)");
            }
        }
        /* The world moved on before we read the result: it is not applied. */
        if (ekt_decisions_apply(&rep, state_version + 1, fresh, live, ROWS) !=
                EKT_STATUS_STALE_STATE ||
            live[0].action_id != hold) {
            fprintf(stderr, "stale result was applied\n");
            return 1;
        }
        CHECK(ekt_decisions_apply(&rep, state_version, fresh, live, ROWS));
    }

    /* Long-term life: one resident keeps a goal, an interrupt switches it to
     * stay_alive, and when the interrupt clears the same goal comes back. */
    {
        const float calm[FIELDS] = {100.0f, 10.0f, 5.0f, 0.0f, 0.0f};
        EktLife *life = NULL;
        EktNpcCandidates c;
        EktDecision d;
        EktTraceEntry t;
        EktThinkReport rep;
        EktResidentInfo before, during, after;
        EktTensorView fv;
        const uint32_t resident = 0;
        uint32_t take_hill = 0, stay_alive = 0;
        uint64_t pulse;

        /* Set inside the loop; zeroed so MSVC /W4 (C4701) sees them initialized. */
        memset(&before, 0, sizeof before);
        memset(&during, 0, sizeof during);
        memset(&after, 0, sizeof after);
        CHECK(ekt_brain_goal_id(brain, "take_hill", &take_hill));
        CHECK(ekt_brain_goal_id(brain, "stay_alive", &stay_alive));
        CHECK(ekt_life_create(16, &life));
        memset(&c, 0, sizeof c);
        c.npc_id = 7;
        c.trace_sample = 1;
        c.last_verb_id = EKT_NO_ID;
        c.prev_verb_id = EKT_NO_ID;
        c.target_ids[0] = 70;
        c.target_mask = 1u;
        c.waypoint_ids[0] = 5;
        c.waypoint_mask = 1u;
        c.legal_count = VERBS;
        for (r = 0; r < VERBS; ++r) c.legal_verbs[r] = (uint32_t)r;
        memset(&d, 0, sizeof d);
        fv.data = calm;
        fv.len = FIELDS;
        for (pulse = 0; pulse < 6; ++pulse) {
            c.interrupt = (pulse == 2 || pulse == 3) ? 1u : 0u;
            if (pulse == 2) CHECK(ekt_life_info(life, resident, &before));
            CHECK(ekt_thinker_think_life(thinker, brain, life, &resident, pulse, pulse,
                                         adapter, fv, FIELDS, &c, 1, &d, &t, 1, &rep));
            if (pulse == 3) CHECK(ekt_life_info(life, resident, &during));
            if (pulse == 4 && t.reason != EKT_TRACE_REASON_RESUMED_GOAL) {
                fprintf(stderr, "pulse 4: expected RESUMED_GOAL, got %u\n", (unsigned)t.reason);
                return 1;
            }
        }
        CHECK(ekt_life_push_event(life, resident, 42));
        CHECK(ekt_life_info(life, resident, &after));
        if (before.goal_id != take_hill || during.goal_id != stay_alive ||
            after.goal_id != take_hill || after.progress < before.progress ||
            after.memory_len != 1 || after.memory[0] != 42) {
            fprintf(stderr, "goal did not resume: before %u during %u after %u\n",
                    (unsigned)before.goal_id, (unsigned)during.goal_id,
                    (unsigned)after.goal_id);
            return 1;
        }
        printf("goal take_hill: progress %.2f before the interrupt, %.2f after; plan step %u\n",
               (double)before.progress, (double)after.progress, (unsigned)after.plan_step);
        ekt_life_destroy(life);
    }

    /* Hot-swap: stage a brain + adapter off the pulse (checked against the
     * live pair and replayed on a held-out row), flip at the pulse boundary,
     * and think with the live handles. A file that cannot be read is refused
     * and the live pair stays. */
    {
        const float calm[FIELDS] = {100.0f, 10.0f, 5.0f, 0.0f, 0.0f};
        EktSlots *slots = NULL;
        EktNpcCandidates c;
        EktDecision d;
        EktThinkReport rep;
        EktStageReport sr;
        EktTensorView fv;
        const EktBrain *live_brain = NULL, *after_brain = NULL;
        const EktAdapter *live_adapter = NULL;
        uint64_t generation = 0;
        uint32_t flipped = 0, replayed = 0;

        memset(&c, 0, sizeof c);
        c.npc_id = 9;
        c.last_verb_id = EKT_NO_ID;
        c.prev_verb_id = EKT_NO_ID;
        c.target_ids[0] = 8;
        c.target_mask = 1u;
        c.waypoint_ids[0] = 51;
        c.waypoint_mask = 1u;
        c.legal_count = VERBS;
        for (r = 0; r < VERBS; ++r) c.legal_verbs[r] = (uint32_t)r;
        memset(&d, 0, sizeof d);
        memset(&rep, 0, sizeof rep);
        memset(&sr, 0, sizeof sr);
        fv.data = calm;
        fv.len = FIELDS;
        CHECK(ekt_slots_create(brain, adapter, fv, FIELDS, &c, 1, &slots));
        CHECK(ekt_slots_stage_files(slots, brain_path, adapter_path, &sr));
        replayed = sr.replay_rows;
        CHECK(ekt_slots_flip(slots, &flipped));
        CHECK(ekt_slots_live(slots, &live_brain, &live_adapter, &generation));
        if (flipped != 1 || generation != 1 || sr.replay_rows != 1) {
            fprintf(stderr, "hot-swap: flipped %u, generation %llu, replay rows %u\n",
                    (unsigned)flipped, (unsigned long long)generation,
                    (unsigned)sr.replay_rows);
            return 1;
        }
        CHECK(ekt_thinker_think_cpu(thinker, live_brain, 1, live_adapter, fv, FIELDS, &c, 1,
                                    &d, NULL, 0, &rep));
        /* A missing adapter file is refused; the live pair stays. */
        if (ekt_slots_stage_files(slots, brain_path, "missing.adapter", &sr) ==
            EKT_STATUS_OK) {
            fprintf(stderr, "hot-swap: a missing adapter was staged\n");
            return 1;
        }
        CHECK(ekt_slots_flip(slots, &flipped));
        CHECK(ekt_slots_live(slots, &after_brain, &live_adapter, &generation));
        if (flipped != 0 || generation != 1 || after_brain != live_brain) {
            fprintf(stderr, "hot-swap: a refused stage changed the live pair\n");
            return 1;
        }
        printf("hot-swap: generation %llu, %u replay row checked, npc 9 verb %u; a bad file "
               "was refused\n",
               (unsigned long long)generation, (unsigned)replayed, (unsigned)d.action_id);
        ekt_slots_destroy(slots);
    }

    {
        /* Step 8: the replay log, the bug-report path. Record a few decision
         * calls into a fixed ring, write one self-contained file (brain,
         * adapter, calls), and check it: the same ids come back bit for bit.
         * A reporter sends the file; a developer replays it without the game. */
        EktReplay *log = NULL;
        EktReplayReport rr;
        EktNpcCandidates rc[ROWS];
        EktDecision live[ROWS], fresh[ROWS];
        EktThinkReport rep;
        EktTensorView rv;
        const char *path = "ekt_think_cpu.ekreplay";
        float obs[ROWS * FIELDS];
        uint32_t call;
        uint64_t records = 0, dropped = 0;

        CHECK(ekt_replay_create(brain, adapter, 64 * 1024, ROWS, &log));
        memset(rc, 0, sizeof rc);
        memset(live, 0, sizeof live);
        for (r = 0; r < ROWS; ++r) {
            rc[r].npc_id = 400u + r;
            rc[r].last_verb_id = EKT_NO_ID;
            rc[r].prev_verb_id = EKT_NO_ID;
            rc[r].target_ids[0] = 7;
            rc[r].target_scores[0] = 0.5f;
            rc[r].target_mask = 0x1u;
            rc[r].legal_count = 4;
            rc[r].legal_verbs[0] = hold;
            rc[r].legal_verbs[1] = advance;
            rc[r].legal_verbs[2] = flank;
            rc[r].legal_verbs[3] = flee;
        }
        rv.data = obs;
        rv.len = ROWS * FIELDS;
        for (call = 0; call < 5; ++call) {
            for (r = 0; r < ROWS * FIELDS; ++r) {
                obs[r] = (float)((r * 7 + call * 13) % 50);
            }
            rc[1].interrupt = (call == 2);
            memcpy(fresh, live, sizeof fresh);
            CHECK(ekt_thinker_think_cpu(thinker, brain, 500 + call, adapter, rv, FIELDS, rc, ROWS,
                                        fresh, NULL, 0, &rep));
            CHECK(ekt_replay_record(log, 500 + call, rv, FIELDS, rc, ROWS, live, fresh, &rep));
            memcpy(live, fresh, sizeof live);
        }
        CHECK(ekt_replay_state(log, &records, &dropped));
        CHECK(ekt_replay_write(log, path));
        ekt_replay_destroy(log);
        memset(&rr, 0, sizeof rr);
        CHECK(ekt_replay_check_file(path, &rr));
        remove(path);
        if (records != 5 || dropped != 0 || rr.records != 5 || rr.rows != 5 * ROWS ||
            rr.mismatched_records != 0) {
            fprintf(stderr, "replay: %llu records (%llu dropped); file %u records, %u rows, "
                    "%u mismatched (first record %u row %u)\n",
                    (unsigned long long)records, (unsigned long long)dropped,
                    (unsigned)rr.records, (unsigned)rr.rows, (unsigned)rr.mismatched_records,
                    (unsigned)rr.first_mismatch_record, (unsigned)rr.first_mismatch_row);
            return 1;
        }
        printf("replay: %u calls (%u rows) written and re-decided bit for bit in %.2f ms\n",
               (unsigned)rr.records, (unsigned)rr.rows, (double)rr.wall_ns / 1e6);
    }

    {
        /* Step 7: playstyles. The same NPC row scored as 'steady' (style 0) and
         * as 'aggressive': the aggressive slice raises advance and lowers
         * hold_cover, so a row that flanked as 'steady' advances. While the
         * game raises an interrupt the brain's interrupt_style scores the row
         * (and the supervisor still forces survive_action); the row's own
         * style is back as soon as the flag clears. */
        EktNpcCandidates sc[3];
        EktDecision sd[3];
        EktTraceEntry st[3];
        EktThinkReport sr;
        EktTensorView sv;
        const float calm[3 * FIELDS] = {
            90.0f, 20.0f, 1.0f, 1.5f, 0.0f, /* row 0: steady */
            90.0f, 20.0f, 1.0f, 1.5f, 0.0f, /* row 1: aggressive */
            90.0f, 20.0f, 1.0f, 1.5f, 0.0f, /* row 2: aggressive, under interrupt */
        };
        memset(sc, 0, sizeof sc);
        memset(sd, 0, sizeof sd);
        for (r = 0; r < 3; ++r) {
            sc[r].npc_id = 300u + r;
            sc[r].trace_sample = 1;
            sc[r].last_verb_id = EKT_NO_ID;
            sc[r].prev_verb_id = EKT_NO_ID;
            sc[r].target_ids[0] = 7;
            sc[r].target_scores[0] = 0.5f;
            sc[r].target_mask = 0x1u;
            sc[r].target_features[dist_k] = 4.0f;
            sc[r].legal_count = 4;
            sc[r].legal_verbs[0] = hold;
            sc[r].legal_verbs[1] = advance;
            sc[r].legal_verbs[2] = flank;
            sc[r].legal_verbs[3] = flee;
        }
        sc[1].style_id = aggressive;
        sc[2].style_id = aggressive;
        sc[2].interrupt = 1;
        sv.data = calm;
        sv.len = 3 * FIELDS;
        memset(&sr, 0, sizeof sr);
        CHECK(ekt_thinker_think_cpu(thinker, brain, 1, adapter, sv, FIELDS, sc, 3, sd, st, 3, &sr));
        if (sr.rows_processed != 3 || sd[0].action_id != flank || sd[1].action_id != advance ||
            sd[2].action_id != flee || st[0].style_id != 0 || st[1].style_id != aggressive ||
            st[2].style_id != aggressive) {
            fprintf(stderr, "styles: verbs %u %u %u, trace styles %u %u %u\n",
                    (unsigned)sd[0].action_id, (unsigned)sd[1].action_id,
                    (unsigned)sd[2].action_id, (unsigned)st[0].style_id,
                    (unsigned)st[1].style_id, (unsigned)st[2].style_id);
            return 1;
        }
        printf("styles: the same row flanks as 'steady' and advances as 'aggressive'; under "
               "interrupt it is scored as the interrupt style and flees\n");
    }

    {
        /* A crowd on worker threads. The threads start here, at creation,
         * and park between calls; a think call never starts one. Pass 1 (or
         * use ekt_thinker_create) if the game forbids a library's threads.
         * The decisions match one thread exactly. */
#define CROWD 2048u
        static float raw[CROWD * FIELDS];
        static EktNpcCandidates cand[CROWD];
        static EktDecision one[CROWD], many[CROWD];
        EktThinker *single = NULL, *threaded = NULL;
        EktThinkReport r1, rn;
        EktTensorView fv;
        uint32_t threads = 0, single_threads = 0;

        memset(cand, 0, sizeof cand);
        for (r = 0; r < CROWD; ++r) {
            raw[r * FIELDS + 0] = (float)(r % 100);
            raw[r * FIELDS + 1] = (float)(r % 30);
            raw[r * FIELDS + 2] = (float)(r % 7);
            raw[r * FIELDS + 3] = (float)(r % 5) * 0.5f;
            raw[r * FIELDS + 4] = (float)(r % 2);
            cand[r].npc_id = r;
            cand[r].last_verb_id = EKT_NO_ID;
            cand[r].prev_verb_id = EKT_NO_ID;
            cand[r].target_ids[0] = 7;
            cand[r].target_scores[0] = 0.5f;
            cand[r].target_mask = 0x1u;
            cand[r].legal_count = 4;
            cand[r].legal_verbs[0] = hold;
            cand[r].legal_verbs[1] = advance;
            cand[r].legal_verbs[2] = flank;
            cand[r].legal_verbs[3] = flee;
        }
        memset(one, 0, sizeof one);
        memset(many, 0, sizeof many);
        fv.data = raw;
        fv.len = CROWD * FIELDS;
        CHECK(ekt_thinker_create(brain, CROWD, 0, 1, &single));
        CHECK(ekt_thinker_create(brain, CROWD, 0, 4, &threaded));
        CHECK(ekt_thinker_threads(threaded, &threads));
        CHECK(ekt_thinker_threads(single, &single_threads));
        CHECK(ekt_thinker_think_cpu(single, brain, 1, adapter, fv, FIELDS, cand, CROWD, one,
                                    NULL, 0, &r1));
        CHECK(ekt_thinker_think_cpu(threaded, brain, 1, adapter, fv, FIELDS, cand, CROWD, many,
                                    NULL, 0, &rn));
        if (threads != 4 || single_threads != 1 ||
            memcmp(one, many, sizeof one) != 0 || rn.rows_processed != CROWD ||
            r1.rows_processed != rn.rows_processed) {
            fprintf(stderr, "threads: %u threads, %u rows, decisions %s\n", (unsigned)threads,
                    (unsigned)rn.rows_processed,
                    memcmp(one, many, sizeof one) ? "differ" : "match");
            return 1;
        }
        printf("crowd: %u NPCs on %u threads in %llu ns (one thread: %llu ns), same decisions\n",
               (unsigned)CROWD, (unsigned)threads, (unsigned long long)rn.measured_cpu_ns,
               (unsigned long long)r1.measured_cpu_ns);
        ekt_thinker_destroy(threaded);

        /* Step 6: a frame budget over the same crowd. Each frame decides as
         * many NPCs as fit in the budget, round-robin, and the rest keep their
         * last action. The row cap adapts from the time measured on the
         * game's clock (ekt_set_clock); here that clock is a counter, so the
         * frames below are the same on every run. */
        {
            EktCrowd *crowd = NULL;
            EktBudgetReport br;
            uint32_t frame, visited = 0, row_cap = 0, shrunk_cap = 0;
            uint64_t overruns = 0, clock_step_ns = 1000u;

            CHECK(ekt_crowd_create(CROWD, &crowd));
            /* A new crowd decides a fixed 256 rows per frame; opt in to the
             * time budget (as repeatable as the clock it is measured on). */
            CHECK(ekt_crowd_set_fixed_rows(crowd, 0));
            ekt_set_clock(game_clock, &clock_step_ns);
            memset(many, 0, sizeof many);
            for (frame = 0; frame < 64 && visited < CROWD; ++frame) {
                /* 200 us of this frame for this role. */
                CHECK(ekt_thinker_think_budget(single, brain, crowd, 200000u, 1, adapter, fv,
                                               FIELDS, cand, many, NULL, 0, &br));
                if (br.rows_decided == 0 || br.rows_decided > CROWD || br.wall_clock != 1) {
                    fprintf(stderr, "budget: frame %u decided %u rows\n", frame,
                            (unsigned)br.rows_decided);
                    return 1;
                }
                visited += br.rows_decided;
                /* Copy only this frame's rows into the live table; a stale
                 * state_version copies nothing. */
                if (ekt_budget_apply(&br, 2, many, one, CROWD) != EKT_STATUS_STALE_STATE) {
                    fprintf(stderr, "budget: a stale frame was applied\n");
                    return 1;
                }
            }
            CHECK(ekt_crowd_state(crowd, NULL, &row_cap, NULL, &overruns));
            if (visited < CROWD) {
                fprintf(stderr, "budget: only %u of %u NPCs visited in %u frames\n",
                        (unsigned)visited, (unsigned)CROWD, frame);
                return 1;
            }
            if (overruns != 0) {
                fprintf(stderr, "budget: %llu overruns on a clock that never ran late\n",
                        (unsigned long long)overruns);
                return 1;
            }
            /* The budgeted walk has now decided every NPC at least once with the
             * same brain: it must agree with the single batch above. */
            if (memcmp(one, many, sizeof one) != 0) {
                fprintf(stderr, "budget: a budgeted walk decided differently\n");
                return 1;
            }
            /* A frame whose clock runs late: one reading is already past the
             * budget, so the frame stops after its first NPC and the cap
             * shrinks to what that frame managed. */
            clock_step_ns = 300000u;
            CHECK(ekt_thinker_think_budget(single, brain, crowd, 200000u, 1, adapter, fv, FIELDS,
                                           cand, many, NULL, 0, &br));
            if (br.rows_decided < 1 || br.rows_decided >= row_cap) {
                fprintf(stderr, "budget: a late frame decided %u rows under a cap of %u\n",
                        (unsigned)br.rows_decided, (unsigned)row_cap);
                return 1;
            }
            CHECK(ekt_crowd_state(crowd, NULL, &shrunk_cap, NULL, &overruns));
            if (overruns != 1 || shrunk_cap > br.rows_decided) {
                fprintf(stderr, "budget: after a late frame of %u rows, cap %u and %llu overruns\n",
                        (unsigned)br.rows_decided, (unsigned)shrunk_cap,
                        (unsigned long long)overruns);
                return 1;
            }
            ekt_set_clock(NULL, NULL);
            printf("budget: %u NPCs visited in %u frames of 200 us on the game's clock; "
                   "row cap %u, then %u after %llu late frame\n",
                   (unsigned)visited, frame, (unsigned)row_cap, (unsigned)shrunk_cap,
                   (unsigned long long)overruns);
            /* A strategy game's daily pulse: a fixed row count, no timing. */
            CHECK(ekt_crowd_set_fixed_rows(crowd, 500));
            CHECK(ekt_crowd_seek(crowd, 0));
            CHECK(ekt_thinker_think_budget(single, brain, crowd, 0, 1, adapter, fv, FIELDS,
                                           cand, many, NULL, 0, &br));
            if (br.rows_decided != 500 || br.first_row != 0 || br.next_row != 500) {
                fprintf(stderr, "budget: fixed rows gave %u rows from %u\n",
                        (unsigned)br.rows_decided, (unsigned)br.first_row);
                return 1;
            }
            ekt_crowd_destroy(crowd);
        }

        /* Priority mode: the camera's 8 NPCs think every frame, the rest by
         * age, so nobody starves. The frame's rows come back as a list and
         * are applied with ekt_budget_apply_rows. */
        {
            EktCrowd *pcrowd = NULL;
            EktBudgetReport br;
            const uint32_t *rows = NULL;
            uint32_t frame, count = 0, j, camera_frames = 0, longest = 0;
            static uint32_t last_seen[CROWD];
            static float prio[CROWD];
            memset(last_seen, 0, sizeof last_seen);
            for (j = 0; j < CROWD; ++j) prio[j] = j < 8u ? 100.0f : 0.0f;
            CHECK(ekt_crowd_create_prioritized(CROWD, 64, FIELDS, &pcrowd));
            CHECK(ekt_crowd_set_fixed_rows(pcrowd, 64));
            {
                EktTensorView pv;
                pv.data = prio;
                pv.len = CROWD;
                CHECK(ekt_crowd_set_priorities(pcrowd, pv));
            }
            CHECK(ekt_crowd_set_starvation_boost(pcrowd, 2.0f));
            memset(many, 0, sizeof many);
            for (frame = 1; frame <= 120; ++frame) {
                CHECK(ekt_thinker_think_budget(single, brain, pcrowd, 0, 1, adapter, fv, FIELDS,
                                               cand, many, NULL, 0, &br));
                CHECK(ekt_crowd_decided_rows(pcrowd, &rows, &count));
                if (br.rows_decided != 64 || count != 64 || br.first_row != UINT32_MAX) {
                    fprintf(stderr, "priority: frame decided %u rows (%u listed)\n",
                            (unsigned)br.rows_decided, (unsigned)count);
                    return 1;
                }
                if (rows[0] < 8u && rows[7] < 8u) camera_frames++;
                for (j = 0; j < count; ++j) {
                    if (frame - last_seen[rows[j]] > longest) longest = frame - last_seen[rows[j]];
                    last_seen[rows[j]] = frame;
                }
                if (ekt_budget_apply(&br, 1, many, one, CROWD) != EKT_STATUS_SHAPE_MISMATCH) {
                    fprintf(stderr, "priority: the contiguous apply accepted a priority frame\n");
                    return 1;
                }
                CHECK(ekt_budget_apply_rows(&br, 1, rows, count, many, one, CROWD));
            }
            for (j = 0; j < CROWD; ++j) {
                if (last_seen[j] == 0) {
                    fprintf(stderr, "priority: NPC %u starved\n", (unsigned)j);
                    return 1;
                }
            }
            if (memcmp(one, many, sizeof one) != 0) {
                fprintf(stderr, "priority: applied rows differ from the fresh decisions\n");
                return 1;
            }
            printf("priority: %u NPCs, 64 per frame, camera rows in %u/120 frames, longest wait %u frames\n",
                   (unsigned)CROWD, (unsigned)camera_frames, (unsigned)longest);
            ekt_crowd_destroy(pcrowd);
        }

        /* Several brains share one frame budget; the split is data. Here the
         * same brain plays "combat" (3 shares) and "ambient" (1 share) over
         * two crowds: combat is offered 3/4 of the frame, ambient gets what
         * combat left, and the table reports where the frame stands. */
        {
            EktShares *shares = NULL;
            EktCrowd *ca = NULL, *cb = NULL;
            EktBudgetReport sbr;
            EktSharesReport sr;
            const char table[] = "# the split\ncombat 3\nambient 1\n";
            uint32_t combat = 9, ambient = 9, sframe, over = 0;
            uint64_t slice_a = 0, slice_b = 0;
            CHECK(ekt_shares_load_text(table, sizeof table - 1, &shares));
            CHECK(ekt_shares_id(shares, "combat", &combat));
            CHECK(ekt_shares_id(shares, "ambient", &ambient));
            if (combat != 0 || ambient != 1 ||
                ekt_shares_id(shares, "nobody", &over) != EKT_STATUS_INVALID_ARGUMENT) {
                fprintf(stderr, "shares: names did not resolve\n");
                return 1;
            }
            CHECK(ekt_crowd_create(CROWD, &ca));
            CHECK(ekt_crowd_create(CROWD, &cb));
            CHECK(ekt_crowd_set_fixed_rows(ca, 0)); /* wall-clock budget */
            CHECK(ekt_crowd_set_fixed_rows(cb, 0));
            for (sframe = 0; sframe < 10; ++sframe) {
                CHECK(ekt_shares_begin(shares, 400000u)); /* 400 us */
                CHECK(ekt_shares_slice(shares, combat, &slice_a));
                if (slice_a != 300000u) {
                    fprintf(stderr, "shares: combat offered %llu ns of 400000\n",
                            (unsigned long long)slice_a);
                    return 1;
                }
                CHECK(ekt_thinker_think_budget(single, brain, ca, slice_a, 1, adapter, fv, FIELDS,
                                               cand, many, NULL, 0, &sbr));
                CHECK(ekt_shares_spent(shares, combat, sbr.spent_ns, NULL));
                CHECK(ekt_shares_slice(shares, ambient, &slice_b));
                if (slice_b > 0) {
                    CHECK(ekt_thinker_think_budget(single, brain, cb, slice_b, 1, adapter, fv,
                                                   FIELDS, cand, many, NULL, 0, &sbr));
                    CHECK(ekt_shares_spent(shares, ambient, sbr.spent_ns, &over));
                }
            }
            CHECK(ekt_shares_report(shares, &sr));
            if (sr.frames != 10 || sr.budget_ns != 400000u) {
                fprintf(stderr, "shares: report frames %llu budget %llu\n",
                        (unsigned long long)sr.frames, (unsigned long long)sr.budget_ns);
                return 1;
            }
            printf("shares 3:1: 10 frames of 400 us, last frame spent %llu ns, %llu overruns\n",
                   (unsigned long long)sr.spent_ns, (unsigned long long)sr.overruns);
            ekt_crowd_destroy(ca);
            ekt_crowd_destroy(cb);
            ekt_shares_destroy(shares);
        }

        /* Squads: every 4th NPC leads the next three. Followers copy the
         * leader's decision and take no row of thinking, so a crowd of 2048
         * costs 512 decisions. A follower whose legal list lacks the leader's
         * action keeps its own. */
        {
            EktSquads *squads = NULL;
            EktFollowReport fr;
            EktDecision before5;
            uint32_t n;
            CHECK(ekt_squads_create(CROWD, &squads));
            for (n = 0; n < CROWD; ++n) {
                if (n % 4 != 0) {
                    CHECK(ekt_squads_set_leader(squads, n, n - n % 4));
                }
            }
            /* NPC 5 is a follower that may only hold cover this frame. */
            cand[5].legal_count = 1;
            cand[5].legal_verbs[0] = hold;
            before5 = one[5];
            memset(&fr, 0, sizeof fr);
            CHECK(ekt_squads_apply(squads, cand, one, &fr));
            if (fr.followers != CROWD / 4 * 3 || fr.copied + fr.kept != fr.followers ||
                one[1].action_id != one[0].action_id || one[1].target_id != one[0].target_id) {
                fprintf(stderr, "squads: %u followers, %u copied, %u kept\n",
                        (unsigned)fr.followers, (unsigned)fr.copied, (unsigned)fr.kept);
                return 1;
            }
            /* Follower 5 copied its leader only if the leader holds cover;
             * otherwise it kept its last decision, verb_id re-indexed into
             * its one-entry list. */
            if (one[4].action_id == hold) {
                if (one[5].action_id != hold || one[5].verb_id != 0) {
                    fprintf(stderr, "squads: follower 5 did not copy a legal hold\n");
                    return 1;
                }
            } else if (one[5].action_id != before5.action_id ||
                       one[5].target_id != before5.target_id ||
                       one[5].verb_id != (before5.action_id == hold ? 0u : EKT_NO_ID)) {
                fprintf(stderr, "squads: follower 5 took a verb outside its list\n");
                return 1;
            }
            printf("squads: %u followers copied their leader, %u kept their own; %u of %u "
                   "NPCs think\n",
                   (unsigned)fr.copied, (unsigned)fr.kept, (unsigned)(CROWD - fr.followers),
                   (unsigned)CROWD);
            ekt_squads_destroy(squads);
        }
        ekt_thinker_destroy(single);
#undef CROWD
    }

    ekt_thinker_destroy(thinker);
    ekt_adapter_destroy(adapter);
    ekt_brain_destroy(brain);
    printf("ok: CPU thinker decided %u NPCs from the text brain; a goal resumed after an "
           "interrupt; a brain was hot-swapped; a crowd was decided on threads, in a frame "
           "budget shared by weight, by priority without starving anyone, and with squad followers; a style changed a decision; a replay log "
           "re-decided bit for bit\n",
           (unsigned)ROWS);
    return 0;
}
