/* C game loop using the optional helper process (ekt_remote_*): the
 * text-brain CPU thinker, the whole pulse (threads, life, budget filler,
 * hot-swap) and the GPU thinker, all through the helper.
 * The GPU engine runs in a separate ekt-host process; the loop submits a
 * job, polls it once per frame (never blocking) and reads it when done.
 * Midway the host is hard-killed (ekt_remote_kill_host, as a driver crash
 * would): the loop keeps running, the next polls return
 * EKT_STATUS_HOST_LOST, the game respawns the host (plans are re-created
 * automatically) and carries on. Results are checked against a CPU
 * reference; prints one "ok:" line.
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/remote_loop.c \
 *      lib/libekt.a -lpthread -ldl -lm -o remote_loop
 *   EKT_HOST_PATH=bin/ekt-host ./remote_loop
 * Shipped in the full archives only: the CPU-only library has no GPU
 * engine or ekt-host.
 *
 * Build (Linux):
 *   cargo build -p ekit-ffi -p ekit-remote --features ekit-ffi/gpu,ekit-ffi/remote
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/remote_loop.c target/debug/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_remote_loop
 *   EKT_HOST_PATH=target/debug/ekt-host ./target/ekt_remote_loop
 */
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#define _POSIX_C_SOURCE 199309L
#include <time.h>
#endif
#include <math.h>
#include <stdio.h>
#include <string.h>
/* Calls the deprecated ekt_thinker_think_* wrappers on purpose (they stay
 * in the ABI): silence their EKT_DEPRECATED warnings for -Werror builds. */
#define EKT_NO_DEPRECATION_WARNINGS
#include "ekt.h"

#define M 64u
#define K 32u
#define N 48u
#define MAX_FRAMES 20000u
#define JOBS 6u
#define KILL_AT_JOB 3u

static void frame_sleep(void) {
#if defined(_WIN32)
    Sleep(1);
#else
    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = 1000000L;
    nanosleep(&ts, NULL);
#endif
}

static int report(const char *what, EktStatus s) {
    char msg[256];
    ekt_last_error_message(msg, sizeof msg);
    fprintf(stderr, "%s failed: %s (%s)\n", what, ekt_status_str((int32_t)s), msg);
    return (s == EKT_STATUS_NO_ADAPTER || s == EKT_STATUS_UNSUPPORTED) ? 0 : 1;
}

#define CHECK(expr)                                        \
    do {                                                   \
        EktStatus s_ = (expr);                             \
        if (s_ != EKT_STATUS_OK) return report(#expr, s_); \
    } while (0)

static float av[M * K], bv[K * N], cv[M * N], want[M * N], got[M * N];

static int verify(void) {
    unsigned i;
    for (i = 0; i < M * N; ++i) {
        if (fabsf(got[i] - want[i]) > 1e-3f * (1.0f + fabsf(want[i]))) {
            fprintf(stderr, "mismatch at %u: %f vs %f\n", i, got[i], want[i]);
            return 0;
        }
    }
    return 1;
}

static int run(EktRemote *r) {
    EktGraph *g = NULL;
    uint32_t a, b, c, p, q, y, plan = 0;
    uint32_t sa[2] = {M, K}, sb[2] = {K, N}, sc[2] = {M, N};
    EktTensorView in[3];
    EktTensorViewMut out[1];
    uint64_t ticket = 0;
    unsigned frame, jobs_done = 0, losses = 0, lost_frames = 0, kill_frame = 0;
    int in_flight = 0;

    CHECK(ekt_graph_create(&g));
    CHECK(ekt_graph_input(g, sa, 2, &a));
    CHECK(ekt_graph_input(g, sb, 2, &b));
    CHECK(ekt_graph_input(g, sc, 2, &c));
    CHECK(ekt_graph_op(g, EKT_OP_MATMUL, a, b, &p));
    CHECK(ekt_graph_op(g, EKT_OP_MUL, p, c, &q));
    CHECK(ekt_graph_op(g, EKT_OP_ADD, q, c, &y));
    CHECK(ekt_graph_mark_output(g, y));
    CHECK(ekt_remote_plan_create(r, g, NULL, 0, &plan));
    ekt_graph_destroy(g);

    in[0].data = av; in[0].len = M * K;
    in[1].data = bv; in[1].len = K * N;
    in[2].data = cv; in[2].len = M * N;
    out[0].data = got; out[0].len = M * N;

    for (frame = 0; frame < MAX_FRAMES && jobs_done < JOBS; ++frame) {
        EktStatus s;
        uint32_t ready = 0;
        /* ... the game's own per-frame work would go here ... */
        if (!in_flight) {
            memset(got, 0, sizeof got);
            s = ekt_remote_submit(r, plan, in, 3, &ticket);
            if (s == EKT_STATUS_OK) {
                in_flight = 1;
                if (jobs_done == KILL_AT_JOB && losses == 0) {
                    /* Simulate a host crash in the middle of a job. */
                    CHECK(ekt_remote_kill_host(r));
                    kill_frame = frame;
                }
            } else if (s != EKT_STATUS_HOST_LOST) {
                return report("ekt_remote_submit", s);
            }
        } else {
            s = ekt_remote_poll(r, ticket, &ready);
            if (s == EKT_STATUS_OK && ready) {
                CHECK(ekt_remote_read(r, plan, ticket, out, 1));
                if (!verify()) return 1;
                in_flight = 0;
                ++jobs_done;
            } else if (s == EKT_STATUS_HOST_LOST) {
                /* The game keeps running; restart the helper. */
                ++losses;
                lost_frames = frame - kill_frame;
                in_flight = 0;
                CHECK(ekt_remote_respawn(r));
                /* Tickets from the dead host are rejected. */
                if (ekt_remote_poll(r, ticket, &ready) != EKT_STATUS_INVALID_TICKET) {
                    fprintf(stderr, "old ticket was not rejected\n");
                    return 1;
                }
            } else if (s != EKT_STATUS_OK) {
                return report("ekt_remote_poll", s);
            }
        }
        frame_sleep();
    }
    if (jobs_done < JOBS || losses != 1) {
        fprintf(stderr, "only %u jobs, %u host losses in %u frames\n", jobs_done, losses,
                frame);
        return 1;
    }
    CHECK(ekt_remote_plan_destroy(r, plan));
    printf("ok: remote_loop: %u jobs verified, host killed at frame %u, HOST_LOST seen %u "
           "frame(s) later, respawned, %u frames total\n",
           jobs_done, kill_frame, lost_frames, frame);
    return 0;
}

/* The same text brain on the in-process CPU thinker and in the host must
 * give the same ids, bit for bit (same CPU code), and a stale result must
 * not be applied. Run from the repository root (paths are relative). */
#define TROWS 3u
static int think_same(EktRemote *r) {
    const char *bp = "examples/sample_role.brain", *ap = "examples/sample_role.adapter";
    const float fields[TROWS * 5u] = {20.0f, 20.0f, 2.0f, 3.0f, 0.0f,
                                      80.0f, 5.0f,  2.0f, 0.1f, 0.0f,
                                      100.0f, 10.0f, 5.0f, 0.0f, 0.5f};
    EktNpcCandidates c[TROWS];
    EktDecision local[TROWS], remote[TROWS], live[TROWS];
    EktTraceEntry tr[TROWS];
    EktThinkReport lrep, rrep;
    EktBrain *brain = NULL;
    EktAdapter *ad = NULL;
    EktThinker *th = NULL;
    EktTensorView fv;
    uint32_t rb = 0, i, v;
    memset(c, 0, sizeof c);
    memset(local, 0, sizeof local);
    for (i = 0; i < TROWS; ++i) {
        c[i].npc_id = 10u + i;
        c[i].last_verb_id = EKT_NO_ID;
        c[i].prev_verb_id = EKT_NO_ID;
        c[i].trace_sample = 1;
        c[i].target_ids[0] = 7;
        c[i].target_mask = 1u;
        c[i].waypoint_ids[0] = 50;
        c[i].waypoint_mask = 1u;
        /* Legal list: every verb, listed in reverse; row 0 may not flee (id 3). */
        c[i].legal_count = 0;
        for (v = 4u; v-- > 0u;) {
            if (i == 0u && v == 3u) continue;
            c[i].legal_verbs[c[i].legal_count++] = v;
        }
        c[i].target_features[0] = (float)i;
    }
    c[1].interrupt = 1;
    memcpy(remote, local, sizeof local);
    memcpy(live, local, sizeof local);
    fv.data = fields;
    fv.len = TROWS * 5u;
    CHECK(ekt_brain_load_file(bp, &brain));
    CHECK(ekt_adapter_load_file(ap, brain, &ad));
    CHECK(ekt_thinker_create(brain, TROWS, TROWS, 1, &th));
    CHECK(ekt_thinker_think_cpu(th, brain, 5, ad, fv, 5, c, TROWS, local, tr, TROWS, &lrep));
    CHECK(ekt_remote_brain_load_file(r, bp, ap, TROWS, TROWS, 1, 0, &rb));
    CHECK(ekt_remote_think_cpu(r, rb, 5, fv, c, TROWS, remote, tr, TROWS, &rrep));
    if (memcmp(local, remote, sizeof local) != 0 || rrep.state_version != 5 ||
        rrep.rows_processed != lrep.rows_processed) {
        fprintf(stderr, "remote thinker differs from in-process\n");
        return 1;
    }
    if (ekt_decisions_apply(&rrep, 6, remote, live, TROWS) != EKT_STATUS_STALE_STATE) {
        fprintf(stderr, "stale remote result was applied\n");
        return 1;
    }
    CHECK(ekt_decisions_apply(&rrep, 5, remote, live, TROWS));
    CHECK(ekt_remote_brain_destroy(r, rb));
    ekt_thinker_destroy(th);
    ekt_adapter_destroy(ad);
    ekt_brain_destroy(brain);
    printf("ok: remote think: %u NPCs, same ids in-process and in ekt-host (verbs %u %u %u)\n",
           (unsigned)TROWS, (unsigned)remote[0].action_id, (unsigned)remote[1].action_id,
           (unsigned)remote[2].action_id);
    return 0;
}

/* The whole pulse through the host (protocol 5), checked against the
 * in-process functions on the same inputs: a life table in the host, the
 * budget filler in fixed-rows mode, a hot-swap, a thinker on the host's
 * cores. Same ids, bit for bit. */
#define PPOP 40u
#define PBATCH 16u
static float praw[PPOP * 5u];
static EktNpcCandidates pc[PPOP];
static uint32_t presidents[PPOP];
static EktDecision pl[PPOP], pr[PPOP], pfl[PPOP], pfr[PPOP];
static EktTraceEntry ptl[PBATCH], ptr_[PBATCH];

static int pulse_same(EktRemote *r) {
    const char *bp = "examples/sample_role.brain", *ap = "examples/sample_role.adapter";
    EktBrain *brain = NULL;
    EktAdapter *ad = NULL;
    EktThinker *th = NULL;
    EktLife *life = NULL;
    EktCrowd *cl = NULL, *cr = NULL;
    EktRemoteSlots *slots = NULL;
    EktTensorView fv;
    EktThinkReport lrep, rrep;
    EktBudgetReport lb, rb_;
    EktResidentInfo il, ir;
    EktStageReport sr;
    uint32_t rb = 0, rlife = 0, threads = 0, live_brain = 0, flipped = 0, i, k;
    uint64_t pulse;
    memset(pc, 0, sizeof pc);
    memset(pl, 0, sizeof pl);
    for (i = 0; i < PPOP; ++i) {
        for (k = 0; k < 5u; ++k) praw[i * 5u + k] = (float)((i * 7u + k * 13u) % 101u) * (k == 0 ? 1.0f : 0.1f);
        pc[i].npc_id = 100u + i;
        pc[i].last_verb_id = EKT_NO_ID;
        pc[i].prev_verb_id = EKT_NO_ID;
        pc[i].trace_sample = (i % 5u == 0u);
        pc[i].target_ids[0] = 70;
        pc[i].target_ids[1] = 80;
        pc[i].target_scores[1] = 0.9f;
        pc[i].target_mask = 3u;
        pc[i].waypoint_ids[0] = 50;
        pc[i].waypoint_mask = 1u;
        pc[i].legal_count = 4u;
        for (k = 0; k < 4u; ++k) pc[i].legal_verbs[k] = k;
        presidents[i] = i;
    }
    fv.data = praw;
    fv.len = PPOP * 5u;
    CHECK(ekt_brain_load_file(bp, &brain));
    CHECK(ekt_adapter_load_file(ap, brain, &ad));
    CHECK(ekt_thinker_create(brain, PBATCH, PBATCH, 1, &th));
    CHECK(ekt_life_create(PPOP, &life));
    CHECK(ekt_remote_brain_load_file(r, bp, ap, PBATCH, PBATCH, EKT_THREADS_PER_CORE, 0, &rb));
    CHECK(ekt_remote_brain_threads(r, rb, &threads));
    CHECK(ekt_remote_life_create(r, PPOP, &rlife));
    /* Life: four pulses in batches, an event on resident 3 between them. */
    for (pulse = 0; pulse < 4u; ++pulse) {
        if (pulse == 2u) {
            CHECK(ekt_life_push_event(life, 3u, 9u));
            CHECK(ekt_remote_life_push_event(r, rlife, 3u, 9u));
        }
        for (i = 0; i < PPOP; i += PBATCH) {
            EktTensorView rows;
            uint32_t n = PPOP - i < PBATCH ? PPOP - i : PBATCH;
            rows.data = praw + i * 5u;
            rows.len = n * 5u;
            CHECK(ekt_thinker_think_life(th, brain, life, presidents + i, pulse, pulse, ad, rows, 5,
                                         pc + i, n, pl + i, ptl, PBATCH, &lrep));
            CHECK(ekt_remote_think_cpu_life(r, rb, rlife, presidents + i, pulse, pulse, rows, pc + i,
                                            n, pr + i, ptr_, PBATCH, &rrep));
            if (rrep.trace_count != lrep.trace_count ||
                memcmp(ptl, ptr_, rrep.trace_count * sizeof ptl[0]) != 0) {
                fprintf(stderr, "remote life traces differ from in-process\n");
                return 1;
            }
        }
        if (memcmp(pl, pr, sizeof pl) != 0) {
            fprintf(stderr, "remote life decisions differ from in-process (pulse %u)\n",
                    (unsigned)pulse);
            return 1;
        }
    }
    CHECK(ekt_life_info(life, 3u, &il));
    CHECK(ekt_remote_life_info(r, rlife, 3u, &ir));
    if (memcmp(&il, &ir, sizeof il) != 0 || ir.memory_len != 1u) {
        fprintf(stderr, "remote resident info differs from in-process\n");
        return 1;
    }
    /* Budget filler, fixed rows: the same NPCs get the same decisions. */
    CHECK(ekt_crowd_create(PPOP, &cl));
    CHECK(ekt_crowd_create(PPOP, &cr));
    CHECK(ekt_crowd_set_fixed_rows(cl, 24u));
    CHECK(ekt_crowd_set_fixed_rows(cr, 24u));
    memset(pl, 0, sizeof pl);
    memcpy(pr, pl, sizeof pl);
    for (pulse = 0; pulse < 3u; ++pulse) {
        memcpy(pfl, pl, sizeof pl);
        memcpy(pfr, pr, sizeof pr);
        CHECK(ekt_thinker_think_budget(th, brain, cl, 0, pulse, ad, fv, 5, pc, pfl, ptl, PBATCH, &lb));
        CHECK(ekt_remote_think_budget(r, rb, cr, 0, pulse, fv, pc, pfr, ptr_, PBATCH, &rb_));
        if (lb.rows_decided != 24u || rb_.rows_decided != 24u || lb.first_row != rb_.first_row ||
            lb.chunks != rb_.chunks || lb.trace_count != rb_.trace_count) {
            fprintf(stderr, "remote budget report differs from in-process\n");
            return 1;
        }
        CHECK(ekt_budget_apply(&lb, pulse, pfl, pl, PPOP));
        CHECK(ekt_budget_apply(&rb_, pulse, pfr, pr, PPOP));
        if (memcmp(pl, pr, sizeof pl) != 0) {
            fprintf(stderr, "remote budget decisions differ from in-process\n");
            return 1;
        }
    }
    /* Hot-swap in the host: stage the same file (0 changed rows), flip. */
    {
        EktTensorView rr;
        rr.data = praw;
        rr.len = 4u * 5u;
        CHECK(ekt_remote_slots_create(r, bp, ap, rr, 5, pc, 4u, PBATCH, PBATCH, 1u, &slots));
        CHECK(ekt_remote_slots_stage_files(r, slots, bp, ap, &sr));
        CHECK(ekt_remote_slots_flip(slots, &flipped));
        CHECK(ekt_remote_slots_live(slots, &live_brain, NULL));
        if (flipped != 1u || sr.changed_rows != 0u || sr.replay_rows != 4u) {
            fprintf(stderr, "remote hot-swap did not flip as expected\n");
            return 1;
        }
        fv.len = PBATCH * 5u;
        CHECK(ekt_remote_think_cpu(r, live_brain, 9, fv, pc, PBATCH, pfr, ptr_, PBATCH, &rrep));
        CHECK(ekt_thinker_think_cpu(th, brain, 9, ad, fv, 5, pc, PBATCH, pfl, ptl, PBATCH, &lrep));
        if (memcmp(pfl, pfr, PBATCH * sizeof pfl[0]) != 0) {
            fprintf(stderr, "flipped remote brain differs from in-process\n");
            return 1;
        }
        CHECK(ekt_remote_slots_destroy(r, slots));
    }
    /* The GPU thinker in the host: the layers on the helper's GPU, the same
     * three ids (a flip only on a near-tie). */
    {
        uint32_t rg_brain = 0, differ = 0;
        EktThinkReport rgpu;
        CHECK(ekt_remote_brain_load_file(r, bp, ap, PBATCH, PBATCH, 1, PBATCH, &rg_brain));
        fv.len = PBATCH * 5u;
        CHECK(ekt_remote_think_cpu(r, rb, 11, fv, pc, PBATCH, pfl, NULL, 0, &rrep));
        CHECK(ekt_remote_think_gpu(r, rg_brain, 11, fv, pc, PBATCH, pfr, NULL, 0, &rgpu));
        for (i = 0; i < PBATCH; ++i) {
            if (pfl[i].action_id != pfr[i].action_id || pfl[i].target_id != pfr[i].target_id) differ++;
        }
        if (rgpu.used_gpu != 1 || rgpu.rows_processed != rrep.rows_processed || differ > PBATCH / 8) {
            fprintf(stderr, "remote gpu think: used_gpu %u, %u rows differ\n", (unsigned)rgpu.used_gpu,
                    (unsigned)differ);
            return 1;
        }
        if (ekt_remote_think_gpu(r, rb, 11, fv, pc, PBATCH, pfr, NULL, 0, &rgpu) != EKT_STATUS_INVALID_ARGUMENT) {
            fprintf(stderr, "remote gpu think on a slot without a GPU thinker was accepted\n");
            return 1;
        }
        CHECK(ekt_remote_brain_destroy(r, rg_brain));
    }
    CHECK(ekt_remote_life_destroy(r, rlife));
    CHECK(ekt_remote_brain_destroy(r, rb));
    ekt_crowd_destroy(cl);
    ekt_crowd_destroy(cr);
    ekt_life_destroy(life);
    ekt_thinker_destroy(th);
    ekt_adapter_destroy(ad);
    ekt_brain_destroy(brain);
    printf("ok: remote pulse: life, budget filler, hot-swap and the GPU thinker through ekt-host match "
           "in-process (host thinker on %u thread%s)\n",
           (unsigned)threads, threads == 1u ? "" : "s");
    return 0;
}

int main(void) {
    EktRemoteOptions o;
    EktRemote *r = NULL;
    unsigned i, j, k;
    int rc;
    if (ekt_abi_version() != EKT_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch: lib %u, header %u\n", ekt_abi_version(),
                (unsigned)EKT_ABI_VERSION);
        return 1;
    }
    for (i = 0; i < M * K; ++i) av[i] = (float)(i % 7) - 3.0f;
    for (i = 0; i < K * N; ++i) bv[i] = (float)(i % 5) * 0.5f;
    for (i = 0; i < M * N; ++i) cv[i] = (float)(i % 3) - 1.0f;
    for (i = 0; i < M; ++i) {
        for (j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (k = 0; k < K; ++k) acc += av[i * K + k] * bv[k * N + j];
            want[i * N + j] = acc * cv[i * N + j] + cv[i * N + j];
        }
    }
    CHECK(ekt_remote_options_default(&o));
    o.heartbeat_timeout_ns = 2000000000u; /* 2 s */
    /* Reserved words must be 0: a struct from a later header is refused, not misread. */
    o.reserved_tail[0] = 1;
    if (ekt_remote_create(&o, &r) != EKT_STATUS_INVALID_ARGUMENT || r != NULL) {
        fprintf(stderr, "remote options with a reserved word set were accepted\n");
        return 1;
    }
    o.reserved_tail[0] = 0;
    CHECK(ekt_remote_create(&o, &r));
    rc = run(r);
    if (rc == 0) rc = think_same(r);
    if (rc == 0) rc = pulse_same(r);
    ekt_remote_destroy(r);
    if (rc == 0) {
        /* A CPU-only helper (no GPU touched) still runs the thinker; GPU work
         * answers NO_ADAPTER. This starts on any machine. */
        EktRemote *cpu = NULL;
        uint32_t has_gpu = 7, rb = 0;
        o.gpu_mode = EKT_REMOTE_GPU_OFF;
        CHECK(ekt_remote_create(&o, &cpu));
        CHECK(ekt_remote_has_gpu(cpu, &has_gpu));
        if (has_gpu != 0) {
            fprintf(stderr, "cpu-only host reports a GPU\n");
            return 1;
        }
        if (ekt_remote_brain_load_file(cpu, "examples/sample_role.brain", "examples/sample_role.adapter", 8, 0, 1, 8, &rb) != EKT_STATUS_NO_ADAPTER) {
            fprintf(stderr, "cpu-only host accepted a GPU brain\n");
            return 1;
        }
        CHECK(ekt_remote_brain_load_file(cpu, "examples/sample_role.brain", "examples/sample_role.adapter", 8, 0, 1, 0, &rb));
        CHECK(ekt_remote_brain_destroy(cpu, rb));
        ekt_remote_destroy(cpu);
        printf("ok: cpu-only helper: no GPU touched, the thinker loads, GPU work answers NO_ADAPTER\n");
    }
    return rc;
}
