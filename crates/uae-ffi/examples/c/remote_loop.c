/* C game loop using the optional helper process (uae_remote_*, ABI 5;
 * the text-brain CPU thinker through the helper is ABI 7; the whole pulse
 * through the helper - threads, life, budget filler, hot-swap - is ABI 8; the
 * GPU thinker in the helper is ABI 9).
 * The GPU engine runs in a separate uae-host process; the loop submits a
 * job, polls it once per frame (never blocking) and reads it when done.
 * Midway the host is hard-killed (uae_remote_kill_host, as a driver crash
 * would): the loop keeps running, the next polls return
 * UAE_STATUS_HOST_LOST, the game respawns the host (plans are re-created
 * automatically) and carries on. Results are checked against a CPU
 * reference; prints one "ok:" line.
 * Build (Linux):
 *   cargo build -p uae-ffi -p uae-remote
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/uae-ffi/include \
 *      crates/uae-ffi/examples/c/remote_loop.c target/debug/libuae_ffi.a \
 *      -lpthread -ldl -lm -o target/uae_remote_loop
 *   UAE_HOST_PATH=target/debug/uae-host ./target/uae_remote_loop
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
#include "uae.h"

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

static int report(const char *what, UaeStatus s) {
    char msg[256];
    uae_last_error_message(msg, sizeof msg);
    fprintf(stderr, "%s failed: %s (%s)\n", what, uae_status_str((int32_t)s), msg);
    return s == UAE_STATUS_NO_ADAPTER ? 0 : 1;
}

#define CHECK(expr)                                        \
    do {                                                   \
        UaeStatus s_ = (expr);                             \
        if (s_ != UAE_STATUS_OK) return report(#expr, s_); \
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

static int run(UaeRemote *r) {
    UaeGraph *g = NULL;
    uint32_t a, b, c, p, q, y, plan = 0;
    uint32_t sa[2] = {M, K}, sb[2] = {K, N}, sc[2] = {M, N};
    UaeTensorView in[3];
    UaeTensorViewMut out[1];
    uint64_t ticket = 0;
    unsigned frame, jobs_done = 0, losses = 0, lost_frames = 0, kill_frame = 0;
    int in_flight = 0;

    CHECK(uae_graph_create(&g));
    CHECK(uae_graph_input(g, sa, 2, &a));
    CHECK(uae_graph_input(g, sb, 2, &b));
    CHECK(uae_graph_input(g, sc, 2, &c));
    CHECK(uae_graph_op(g, UAE_OP_MATMUL, a, b, &p));
    CHECK(uae_graph_op(g, UAE_OP_MUL, p, c, &q));
    CHECK(uae_graph_op(g, UAE_OP_ADD, q, c, &y));
    CHECK(uae_graph_mark_output(g, y));
    CHECK(uae_remote_plan_create(r, g, NULL, 0, &plan));
    uae_graph_destroy(g);

    in[0].data = av; in[0].len = M * K;
    in[1].data = bv; in[1].len = K * N;
    in[2].data = cv; in[2].len = M * N;
    out[0].data = got; out[0].len = M * N;

    for (frame = 0; frame < MAX_FRAMES && jobs_done < JOBS; ++frame) {
        UaeStatus s;
        int ready = 0;
        /* ... the game's own per-frame work would go here ... */
        if (!in_flight) {
            memset(got, 0, sizeof got);
            s = uae_remote_submit(r, plan, in, 3, &ticket);
            if (s == UAE_STATUS_OK) {
                in_flight = 1;
                if (jobs_done == KILL_AT_JOB && losses == 0) {
                    /* Simulate a host crash in the middle of a job. */
                    CHECK(uae_remote_kill_host(r));
                    kill_frame = frame;
                }
            } else if (s != UAE_STATUS_HOST_LOST) {
                return report("uae_remote_submit", s);
            }
        } else {
            s = uae_remote_poll(r, ticket, &ready);
            if (s == UAE_STATUS_OK && ready) {
                CHECK(uae_remote_read(r, plan, ticket, out, 1));
                if (!verify()) return 1;
                in_flight = 0;
                ++jobs_done;
            } else if (s == UAE_STATUS_HOST_LOST) {
                /* The game keeps running; restart the helper. */
                ++losses;
                lost_frames = frame - kill_frame;
                in_flight = 0;
                CHECK(uae_remote_respawn(r));
                /* Tickets from the dead host are rejected. */
                if (uae_remote_poll(r, ticket, &ready) != UAE_STATUS_INVALID_TICKET) {
                    fprintf(stderr, "old ticket was not rejected\n");
                    return 1;
                }
            } else if (s != UAE_STATUS_OK) {
                return report("uae_remote_poll", s);
            }
        }
        frame_sleep();
    }
    if (jobs_done < JOBS || losses != 1) {
        fprintf(stderr, "only %u jobs, %u host losses in %u frames\n", jobs_done, losses,
                frame);
        return 1;
    }
    CHECK(uae_remote_plan_destroy(r, plan));
    printf("ok: remote_loop: %u jobs verified, host killed at frame %u, HOST_LOST seen %u "
           "frame(s) later, respawned, %u frames total\n",
           jobs_done, kill_frame, lost_frames, frame);
    return 0;
}

/* The same text brain on the in-process CPU thinker and in the host must
 * give the same ids, bit for bit (same CPU code), and a stale result must
 * not be applied. Run from the repository root (paths are relative). */
#define TROWS 3u
static int think_same(UaeRemote *r) {
    const char *bp = "examples/sample_role.brain", *ap = "examples/sample_role.adapter";
    const float fields[TROWS * 5u] = {20.0f, 20.0f, 2.0f, 3.0f, 0.0f,
                                      80.0f, 5.0f,  2.0f, 0.1f, 0.0f,
                                      100.0f, 10.0f, 5.0f, 0.0f, 0.5f};
    UaeNpcCandidates c[TROWS];
    UaeDecision local[TROWS], remote[TROWS], live[TROWS];
    UaeTraceEntry tr[TROWS];
    UaeThinkReport lrep, rrep;
    UaeBrain *brain = NULL;
    UaeAdapter *ad = NULL;
    UaeThinker *th = NULL;
    UaeTensorView fv;
    uint32_t rb = 0, i, v;
    memset(c, 0, sizeof c);
    memset(local, 0, sizeof local);
    for (i = 0; i < TROWS; ++i) {
        c[i].npc_id = 10u + i;
        c[i].last_verb_id = UAE_NO_ID;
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
    CHECK(uae_brain_load_file(bp, &brain));
    CHECK(uae_adapter_load_file(ap, brain, &ad));
    CHECK(uae_thinker_create(brain, TROWS, TROWS, &th));
    CHECK(uae_thinker_think_cpu(th, brain, 5, ad, fv, 5, c, TROWS, local, tr, TROWS, &lrep));
    CHECK(uae_remote_brain_load_file(r, bp, ap, TROWS, TROWS, &rb));
    CHECK(uae_remote_think_cpu(r, rb, 5, fv, c, TROWS, remote, tr, TROWS, &rrep));
    if (memcmp(local, remote, sizeof local) != 0 || rrep.state_version != 5 ||
        rrep.rows_processed != lrep.rows_processed) {
        fprintf(stderr, "remote thinker differs from in-process\n");
        return 1;
    }
    if (uae_decisions_apply(&rrep, 6, remote, live, TROWS) != UAE_STATUS_STALE_STATE) {
        fprintf(stderr, "stale remote result was applied\n");
        return 1;
    }
    CHECK(uae_decisions_apply(&rrep, 5, remote, live, TROWS));
    CHECK(uae_remote_brain_unload(r, rb));
    uae_thinker_destroy(th);
    uae_adapter_destroy(ad);
    uae_brain_destroy(brain);
    printf("ok: remote think: %u NPCs, same ids in-process and in uae-host (verbs %u %u %u)\n",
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
static UaeNpcCandidates pc[PPOP];
static uint32_t presidents[PPOP];
static UaeDecision pl[PPOP], pr[PPOP], pfl[PPOP], pfr[PPOP];
static UaeTraceEntry ptl[PBATCH], ptr_[PBATCH];

static int pulse_same(UaeRemote *r) {
    const char *bp = "examples/sample_role.brain", *ap = "examples/sample_role.adapter";
    UaeBrain *brain = NULL;
    UaeAdapter *ad = NULL;
    UaeThinker *th = NULL;
    UaeLife *life = NULL;
    UaeCrowd *cl = NULL, *cr = NULL;
    UaeRemoteSlots *slots = NULL;
    UaeTensorView fv;
    UaeThinkReport lrep, rrep;
    UaeBudgetReport lb, rb_;
    UaeResidentInfo il, ir;
    UaeStageReport sr;
    uint32_t rb = 0, rlife = 0, threads = 0, live_brain = 0, flipped = 0, i, k;
    uint64_t pulse;
    memset(pc, 0, sizeof pc);
    memset(pl, 0, sizeof pl);
    for (i = 0; i < PPOP; ++i) {
        for (k = 0; k < 5u; ++k) praw[i * 5u + k] = (float)((i * 7u + k * 13u) % 101u) * (k == 0 ? 1.0f : 0.1f);
        pc[i].npc_id = 100u + i;
        pc[i].last_verb_id = UAE_NO_ID;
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
    CHECK(uae_brain_load_file(bp, &brain));
    CHECK(uae_adapter_load_file(ap, brain, &ad));
    CHECK(uae_thinker_create(brain, PBATCH, PBATCH, &th));
    CHECK(uae_life_create(PPOP, &life));
    CHECK(uae_remote_brain_load_file_threaded(r, bp, ap, PBATCH, PBATCH, 0, &rb));
    CHECK(uae_remote_brain_threads(r, rb, &threads));
    CHECK(uae_remote_life_create(r, PPOP, &rlife));
    /* Life: four pulses in batches, an event on resident 3 between them. */
    for (pulse = 0; pulse < 4u; ++pulse) {
        if (pulse == 2u) {
            CHECK(uae_life_push_event(life, 3u, 9u));
            CHECK(uae_remote_life_push_event(r, rlife, 3u, 9u));
        }
        for (i = 0; i < PPOP; i += PBATCH) {
            UaeTensorView rows;
            uint32_t n = PPOP - i < PBATCH ? PPOP - i : PBATCH;
            rows.data = praw + i * 5u;
            rows.len = n * 5u;
            CHECK(uae_thinker_think_life(th, brain, life, presidents + i, pulse, pulse, ad, rows, 5,
                                         pc + i, n, pl + i, ptl, PBATCH, &lrep));
            CHECK(uae_remote_think_cpu_life(r, rb, rlife, presidents + i, pulse, pulse, rows, pc + i,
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
    CHECK(uae_life_info(life, 3u, &il));
    CHECK(uae_remote_life_info(r, rlife, 3u, &ir));
    if (memcmp(&il, &ir, sizeof il) != 0 || ir.memory_len != 1u) {
        fprintf(stderr, "remote resident info differs from in-process\n");
        return 1;
    }
    /* Budget filler, fixed rows: the same NPCs get the same decisions. */
    CHECK(uae_crowd_create(PPOP, &cl));
    CHECK(uae_crowd_create(PPOP, &cr));
    CHECK(uae_crowd_set_fixed_rows(cl, 24u));
    CHECK(uae_crowd_set_fixed_rows(cr, 24u));
    memset(pl, 0, sizeof pl);
    memcpy(pr, pl, sizeof pl);
    for (pulse = 0; pulse < 3u; ++pulse) {
        memcpy(pfl, pl, sizeof pl);
        memcpy(pfr, pr, sizeof pr);
        CHECK(uae_thinker_think_budget(th, brain, cl, 0, pulse, ad, fv, 5, pc, pfl, ptl, PBATCH, &lb));
        CHECK(uae_remote_think_budget(r, rb, cr, 0, pulse, fv, pc, pfr, ptr_, PBATCH, &rb_));
        if (lb.rows_decided != 24u || rb_.rows_decided != 24u || lb.first_row != rb_.first_row ||
            lb.chunks != rb_.chunks || lb.trace_count != rb_.trace_count) {
            fprintf(stderr, "remote budget report differs from in-process\n");
            return 1;
        }
        CHECK(uae_budget_apply(&lb, pulse, pfl, pl, PPOP));
        CHECK(uae_budget_apply(&rb_, pulse, pfr, pr, PPOP));
        if (memcmp(pl, pr, sizeof pl) != 0) {
            fprintf(stderr, "remote budget decisions differ from in-process\n");
            return 1;
        }
    }
    /* Hot-swap in the host: stage the same file (0 changed rows), flip. */
    {
        UaeTensorView rr;
        rr.data = praw;
        rr.len = 4u * 5u;
        CHECK(uae_remote_slots_create(r, bp, ap, rr, 5, pc, 4u, PBATCH, PBATCH, 1u, &slots));
        CHECK(uae_remote_slots_stage_files(r, slots, bp, ap, &sr));
        CHECK(uae_remote_slots_flip(slots, &flipped));
        CHECK(uae_remote_slots_live(slots, &live_brain, NULL));
        if (flipped != 1u || sr.changed_rows != 0u || sr.replay_rows != 4u) {
            fprintf(stderr, "remote hot-swap did not flip as expected\n");
            return 1;
        }
        fv.len = PBATCH * 5u;
        CHECK(uae_remote_think_cpu(r, live_brain, 9, fv, pc, PBATCH, pfr, ptr_, PBATCH, &rrep));
        CHECK(uae_thinker_think_cpu(th, brain, 9, ad, fv, 5, pc, PBATCH, pfl, ptl, PBATCH, &lrep));
        if (memcmp(pfl, pfr, PBATCH * sizeof pfl[0]) != 0) {
            fprintf(stderr, "flipped remote brain differs from in-process\n");
            return 1;
        }
        uae_remote_slots_destroy(r, slots);
    }
    /* The GPU thinker in the host: the layers on the helper's GPU, the same
     * three ids (a flip only on a near-tie). */
    {
        uint32_t rg_brain = 0, differ = 0;
        UaeThinkReport rgpu;
        CHECK(uae_remote_brain_load_file_gpu(r, bp, ap, PBATCH, PBATCH, 1, PBATCH, &rg_brain));
        fv.len = PBATCH * 5u;
        CHECK(uae_remote_think_cpu(r, rb, 11, fv, pc, PBATCH, pfl, NULL, 0, &rrep));
        CHECK(uae_remote_think_gpu(r, rg_brain, 11, fv, pc, PBATCH, pfr, NULL, 0, &rgpu));
        for (i = 0; i < PBATCH; ++i) {
            if (pfl[i].action_id != pfr[i].action_id || pfl[i].target_id != pfr[i].target_id) differ++;
        }
        if (rgpu.used_gpu != 1 || rgpu.rows_processed != rrep.rows_processed || differ > PBATCH / 8) {
            fprintf(stderr, "remote gpu think: used_gpu %u, %u rows differ\n", (unsigned)rgpu.used_gpu,
                    (unsigned)differ);
            return 1;
        }
        if (uae_remote_think_gpu(r, rb, 11, fv, pc, PBATCH, pfr, NULL, 0, &rgpu) != UAE_STATUS_INVALID_ARGUMENT) {
            fprintf(stderr, "remote gpu think on a slot without a GPU thinker was accepted\n");
            return 1;
        }
        CHECK(uae_remote_brain_unload(r, rg_brain));
    }
    CHECK(uae_remote_life_destroy(r, rlife));
    CHECK(uae_remote_brain_unload(r, rb));
    uae_crowd_destroy(cl);
    uae_crowd_destroy(cr);
    uae_life_destroy(life);
    uae_thinker_destroy(th);
    uae_adapter_destroy(ad);
    uae_brain_destroy(brain);
    printf("ok: remote pulse: life, budget filler, hot-swap and the GPU thinker through uae-host match "
           "in-process (host thinker on %u thread%s)\n",
           (unsigned)threads, threads == 1u ? "" : "s");
    return 0;
}

int main(void) {
    UaeRemoteOptions o;
    UaeRemote *r = NULL;
    unsigned i, j, k;
    int rc;
    if (uae_abi_version() != UAE_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch: lib %u, header %u\n", uae_abi_version(),
                (unsigned)UAE_ABI_VERSION);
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
    CHECK(uae_remote_options_default(&o));
    o.heartbeat_timeout_ns = 2000000000u; /* 2 s */
    CHECK(uae_remote_create(&o, &r));
    rc = run(r);
    if (rc == 0) rc = think_same(r);
    if (rc == 0) rc = pulse_same(r);
    uae_remote_destroy(r);
    if (rc == 0) {
        /* A CPU-only helper (no GPU touched) still runs the thinker; GPU work
         * answers NO_ADAPTER. This starts on any machine. */
        UaeRemote *cpu = NULL;
        uint32_t has_gpu = 7, rb = 0;
        o.gpu_mode = UAE_REMOTE_GPU_OFF;
        CHECK(uae_remote_create(&o, &cpu));
        CHECK(uae_remote_has_gpu(cpu, &has_gpu));
        if (has_gpu != 0) {
            fprintf(stderr, "cpu-only host reports a GPU\n");
            return 1;
        }
        if (uae_remote_brain_load_file_gpu(cpu, "examples/sample_role.brain", "examples/sample_role.adapter", 8,
                                           0, 1, 8, &rb) != UAE_STATUS_NO_ADAPTER) {
            fprintf(stderr, "cpu-only host accepted a GPU brain\n");
            return 1;
        }
        CHECK(uae_remote_brain_load_file(cpu, "examples/sample_role.brain", "examples/sample_role.adapter", 8, 0, &rb));
        CHECK(uae_remote_brain_unload(cpu, rb));
        uae_remote_destroy(cpu);
        printf("ok: cpu-only helper: no GPU touched, the thinker loads, GPU work answers NO_ADAPTER\n");
    }
    return rc;
}
