/* C consumer of the budgeted API: a "game loop" that calls ekt_engine_tick
 * once per frame so a big plan, y0 = (a @ b) * c + c, runs a little per
 * frame instead of all at once, with no single dispatch estimated longer
 * than a 500 us cap.
 *   ekt_plan_create_capped -> ekt_plan_submit_budgeted ->
 *   every frame: ekt_engine_tick(budget) [+ the game's own work] ->
 *   ekt_ticket_poll -> ekt_ticket_read
 * While the job is in progress, ordinary ekt_plan_run frames keep working
 * on the ring's other slot. Checks the result bit-for-bit against a
 * synchronous run of the same plan, against the unsliced plan and a CPU
 * reference (to rounding: the capped matmul may be split along K), that no
 * GPU buffers are created (ekt_engine_warmup at load included), and prints one "ok:" line with the per-dispatch
 * times measured against the cap and the watchdog's overrun count.
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/tick_loop.c \
 *      lib/libekt.a -lpthread -ldl -lm -o tick_loop
 *   ./tick_loop
 * Shipped in the full archives only: the CPU-only library has no GPU
 * engine or ekt-host.
 *
 * Build (Linux):
 *   cargo build -p ekit-ffi --features gpu
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/tick_loop.c target/debug/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_tick_loop && ./target/ekt_tick_loop
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* Calls the deprecated ekt_thinker_think_* wrappers on purpose (they stay
 * in the ABI): silence their EKT_DEPRECATED warnings for -Werror builds. */
#define EKT_NO_DEPRECATION_WARNINGS
#include "ekt.h"

#define M 256u
#define K 64u
#define N 192u
#define MAX_FRAMES 100000u
#define CAP_NS (EKT_DEFAULT_DISPATCH_CAP_NS / 4u) /* 500 us */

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

#define EXPECT(expr, want)                                                     \
    do {                                                                       \
        EktStatus s_ = (expr);                                                 \
        if (s_ != (want)) {                                                    \
            fprintf(stderr, "%s returned %s, expected %s\n", #expr,            \
                    ekt_status_str((int32_t)s_), ekt_status_str((int32_t)(want))); \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static float av[M * K], bv[K * N], cv[M * N];
static float want[M * N], got[M * N], cpu[M * N];

static float val(unsigned i, unsigned mod, float scale) {
    return ((float)(i % mod) - (float)(mod / 2)) * scale;
}

static void cpu_reference(void) {
    unsigned r, col, t;
    for (r = 0; r < M; ++r) {
        for (col = 0; col < N; ++col) {
            float acc = 0.0f;
            for (t = 0; t < K; ++t) acc += av[r * K + t] * bv[t * N + col];
            cpu[r * N + col] = acc * cv[r * N + col] + cv[r * N + col];
        }
    }
}

int main(void) {
    EktEngine *eng = NULL;
    EktGraph *g = NULL;
    EktPlan *plan = NULL, *whole = NULL;
    EktEngineOptions eo;
    EktSliceOptions so;
    EktTickReport r;
    EktWarmupReport wr;
    EktTicket t = {0, 0, 0, 0};
    EktTensorView ins[3];
    EktTensorViewMut out;
    uint32_t a, b, c, ab, abc, y;
    const uint32_t da[2] = {M, K}, db[2] = {K, N}, dc[2] = {M, N};
    uint64_t before = 0, after = 0, max_slice_ns = 0, est_ns = 0;
    uint64_t max_dispatch_ns = 0, overruns = 0, worst_ns = 0;
    unsigned i, frames = 0, slices = 0, dispatches = 0, timed = 0, game_runs = 0;
    uint32_t within = 0;
    uint32_t ready = 0;
    float worst = 0.0f, worst_whole = 0.0f;
    static float same[M * N];

    for (i = 0; i < M * K; ++i) av[i] = val(i, 13, 0.125f);
    for (i = 0; i < K * N; ++i) bv[i] = val(i, 7, 0.25f);
    for (i = 0; i < M * N; ++i) cv[i] = val(i, 5, 1.0f);
    cpu_reference();

    if (ekt_abi_version() != EKT_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch: lib %u, header %u\n", ekt_abi_version(),
                (unsigned)EKT_ABI_VERSION);
        return 1;
    }
    memset(&eo, 0, sizeof eo);
    memset(&r, 0, sizeof r); /* MSVC C4701: read after the loop */
    eo.gpu_timing = 1; /* calibrate the cost model when timestamps exist */
    CHECK(ekt_engine_create(NULL, &eo, &eng));
    CHECK(ekt_engine_buffer_creations(eng, &before));
    /* At load, before play: run every pipeline once so the first tick is not
     * the first dispatch of any of them (where a driver may compile). */
    memset(&wr, 0, sizeof wr);
    CHECK(ekt_engine_warmup(eng, &wr));
    if (wr.graphs != 7 || wr.dispatches == 0) {
        fprintf(stderr, "warmup ran %u graphs, %u dispatches\n", (unsigned)wr.graphs,
                (unsigned)wr.dispatches);
        return 1;
    }
    printf("warmup: %u dispatches in %.1f ms; tiled matmul first run %.3f ms, second %.3f ms\n",
           (unsigned)wr.dispatches, (double)wr.wall_ns / 1e6, (double)wr.first_run_ns[3] / 1e6,
           (double)wr.second_run_ns[3] / 1e6);

    /* Still at load: measure where one GPU pass of the sample brain beats the
     * CPU thinker on this machine, and give the thinker that cutoff. Until a
     * measurement says otherwise, the cutoff is "never": no tiny batch goes to
     * the GPU. On a software adapter the GPU never wins, and that is right. */
    {
        EktBrain *brain = NULL;
        EktThinker *thinker = NULL;
        EktCutoffReport cr;
        uint32_t k, cutoff = 0;
        memset(&cr, 0, sizeof cr);
        CHECK(ekt_brain_load_file("examples/sample_role.brain", &brain));
        CHECK(ekt_thinker_create(brain, 4096, 0, 1, &thinker));
        CHECK(ekt_thinker_gpu_cutoff_rows(thinker, &cutoff));
        if (cutoff != UINT32_MAX) {
            fprintf(stderr, "cutoff: a fresh thinker must never use the GPU\n");
            return 1;
        }
        CHECK(ekt_engine_measure_cutoff(eng, brain, thinker, 2048, 3, &cr));
        CHECK(ekt_thinker_gpu_cutoff_rows(thinker, &cutoff));
        if (cr.sizes_measured == 0 || cr.cutoff_rows != cutoff) {
            fprintf(stderr, "cutoff: %u sizes, report %u, thinker %u\n",
                    (unsigned)cr.sizes_measured, (unsigned)cr.cutoff_rows, (unsigned)cutoff);
            return 1;
        }
        printf("cutoff: GPU from %s rows (ring fits %u);",
               cr.cutoff_rows == UINT32_MAX ? "never" : "measured", (unsigned)cr.gpu_max_batch);
        for (k = 0; k < cr.sizes_measured; ++k) {
            printf(" %u: cpu %.0f us gpu %.0f us%s", (unsigned)cr.rows[k],
                   (double)cr.cpu_ns[k] / 1e3, (double)cr.gpu_ns[k] / 1e3,
                   k + 1 < cr.sizes_measured ? "," : "");
        }
        if (cr.cutoff_rows != UINT32_MAX) {
            printf(" -> cutoff %u", (unsigned)cr.cutoff_rows);
        }
        printf("\n");

        /* The GPU profile returns the same three ids: the layers on the GPU,
         * the decision on the CPU. Row for row the CPU thinker's verb, target
         * and waypoint (a tie within GPU float noise could differ; none here). */
        {
            enum { GROWS = 300 };
            static float gf[GROWS * 5];
            static EktNpcCandidates gc[GROWS];
            static EktDecision dcpu[GROWS], dgpu[GROWS];
            EktGpuThinker *gt = NULL;
            EktThinkReport rc, rg;
            uint32_t gr, passes = 0, differ = 0;
            memset(gc, 0, sizeof gc);
            for (gr = 0; gr < GROWS; ++gr) {
                uint32_t v;
                for (v = 0; v < 5; ++v) gf[gr * 5 + v] = (float)((gr * 7 + v * 13) % 101) * 0.01f;
                gc[gr].npc_id = gr;
                gc[gr].interrupt = (gr % 11 == 4);
                gc[gr].last_verb_id = gr % 4;
                gc[gr].prev_verb_id = EKT_NO_ID;
                gc[gr].target_mask = 3u;
                gc[gr].target_ids[1] = 44;
                gc[gr].target_scores[1] = 0.6f;
                gc[gr].waypoint_mask = 1u;
                gc[gr].legal_count = 4;
                for (v = 0; v < 4; ++v) gc[gr].legal_verbs[v] = 3 - v;
                gc[gr].target_features[4] = (float)(gr % 5);
            }
            CHECK(ekt_gpu_thinker_create(eng, brain, GROWS, &gt));
            {
                EktTensorView fv;
                fv.data = gf;
                fv.len = GROWS * 5;
                CHECK(ekt_thinker_think_cpu(thinker, brain, 7, NULL, fv, 5, gc, GROWS, dcpu, NULL, 0, &rc));
                CHECK(ekt_thinker_think_gpu(thinker, brain, eng, gt, 7, NULL, fv, 5, gc, GROWS, dgpu, NULL, 0, &rg));
            }
            CHECK(ekt_gpu_thinker_state(gt, NULL, &passes));
            for (gr = 0; gr < GROWS; ++gr) {
                if (dcpu[gr].action_id != dgpu[gr].action_id || dcpu[gr].target_id != dgpu[gr].target_id ||
                    dcpu[gr].waypoint_id != dgpu[gr].waypoint_id || dcpu[gr].verb_id != dgpu[gr].verb_id)
                    differ++;
            }
            if (rg.used_gpu != 1 || rg.rows_processed != rc.rows_processed || differ > GROWS / 100) {
                fprintf(stderr, "gpu think: used_gpu %u, %u/%u rows processed, %u rows differ\n",
                        (unsigned)rg.used_gpu, (unsigned)rg.rows_processed, (unsigned)rc.rows_processed,
                        (unsigned)differ);
                return 1;
            }
            printf("gpu think: %u rows, %u GPU passes, %u rows differ from the CPU thinker, "
                   "cpu %.0f us gpu %.0f us\n",
                   (unsigned)GROWS, (unsigned)passes, (unsigned)differ,
                   (double)rc.measured_cpu_ns / 1e3, (double)rg.measured_cpu_ns / 1e3);
            ekt_gpu_thinker_destroy(gt);
        }
        ekt_thinker_destroy(thinker);
        ekt_brain_destroy(brain);
    }

    CHECK(ekt_graph_create(&g));
    CHECK(ekt_graph_input(g, da, 2, &a));
    CHECK(ekt_graph_input(g, db, 2, &b));
    CHECK(ekt_graph_input(g, dc, 2, &c));
    CHECK(ekt_graph_op(g, EKT_OP_MATMUL, a, b, &ab));
    CHECK(ekt_graph_op(g, EKT_OP_MUL, ab, c, &abc));
    CHECK(ekt_graph_op(g, EKT_OP_ADD, abc, c, &y));
    CHECK(ekt_graph_mark_output(g, y));
    CHECK(ekt_slice_options_default(&so));
    so.max_elementwise_elems = 2048; /* small slices for CPU rasterizers */
    so.max_matmul_macs = 32768;
    /* A cap above EKT_MAX_DISPATCH_CAP_NS is an argument error (0 means the
     * default cap); one nanosecond cannot fit any dispatch. */
    EXPECT(ekt_plan_create(eng, g, &so, EKT_MAX_DISPATCH_CAP_NS + 1u, &plan),
           EKT_STATUS_INVALID_ARGUMENT);
    EXPECT(ekt_plan_create(eng, g, &so, 1, &plan), EKT_STATUS_CAPACITY_EXCEEDED);
    CHECK(ekt_plan_create(eng, g, &so, CAP_NS, &plan));
    CHECK(ekt_plan_within_cap(eng, plan, &within));
    if (!within) {
        fprintf(stderr, "fresh capped plan not within its cap\n");
        return 1;
    }
    CHECK(ekt_plan_create(eng, g, NULL, 0, &whole));
    ekt_graph_destroy(g);

    ins[0].data = av; ins[0].len = M * K;
    ins[1].data = bv; ins[1].len = K * N;
    ins[2].data = cv; ins[2].len = M * N;
    out.data = want; out.len = M * N;
    CHECK(ekt_plan_run(eng, whole, ins, 3, &out, 1));
    out.data = same; /* the capped plan, synchronously */
    CHECK(ekt_plan_run(eng, plan, ins, 3, &out, 1));

    CHECK(ekt_plan_submit_budgeted(eng, plan, ins, 3, &t));
    out.data = got;
    EXPECT(ekt_ticket_read(eng, plan, t, &out, 1), EKT_STATUS_NOT_READY);
    while (!ready) {
        if (++frames > MAX_FRAMES) {
            fprintf(stderr, "job not done after %u frames\n", (unsigned)MAX_FRAMES);
            return 1;
        }
        CHECK(ekt_engine_tick(eng, EKT_DEFAULT_TICK_BUDGET_NS, &r));
        if (r.dispatches > 0) {
            ++slices;
            dispatches += r.dispatches;
            if (r.estimated_gpu_ns > est_ns) est_ns = r.estimated_gpu_ns;
        }
        if (r.previous_slice_gpu_ns != EKT_NO_GPU_TIME) {
            ++timed;
            if (r.previous_slice_gpu_ns > max_slice_ns) max_slice_ns = r.previous_slice_gpu_ns;
            if (r.previous_slice_max_dispatch_ns > max_dispatch_ns)
                max_dispatch_ns = r.previous_slice_max_dispatch_ns;
        }
        /* The game's own per-frame work; every 16th frame it also uses the
         * engine synchronously, on the slot the job does not hold. */
        if (frames % 16 == 0) {
            out.data = got;
            CHECK(ekt_plan_run(eng, whole, ins, 3, &out, 1));
            if (memcmp(got, want, sizeof want) != 0) {
                fprintf(stderr, "frame %u: sync run during job differs\n", frames);
                return 1;
            }
            ++game_runs;
        }
        CHECK(ekt_ticket_poll(eng, t, &ready));
    }
    memset(got, 0, sizeof got);
    out.data = got;
    CHECK(ekt_ticket_read(eng, plan, t, &out, 1));
    EXPECT(ekt_ticket_read(eng, plan, t, &out, 1), EKT_STATUS_INVALID_TICKET);
    if (memcmp(got, same, sizeof same) != 0) {
        fprintf(stderr, "budgeted result differs from the synchronous run\n");
        return 1;
    }
    for (i = 0; i < M * N; ++i) {
        float d = fabsf(got[i] - cpu[i]) / (1.0f + fabsf(cpu[i]));
        float w = fabsf(got[i] - want[i]) / (1.0f + fabsf(want[i]));
        if (d > worst) worst = d;
        if (w > worst_whole) worst_whole = w;
    }
    if (worst > 1e-4f || worst_whole > 1e-4f) {
        fprintf(stderr, "budgeted result: relative error %g vs CPU, %g vs unsliced\n",
                (double)worst, (double)worst_whole);
        return 1;
    }
    CHECK(ekt_engine_cap_stats(eng, &overruns, &worst_ns));
    /* A tick reports the slice before it; the job's final slice is harvested
     * by ekt_ticket_read after the last tick and may add overruns the last
     * report does not include yet. The total never goes below it. */
    if (overruns < r.cap_overruns) {
        fprintf(stderr, "cap overruns: stats %llu, last tick report %llu\n",
                (unsigned long long)overruns, (unsigned long long)r.cap_overruns);
        return 1;
    }
    if (slices < 2) {
        fprintf(stderr, "expected the job to take several slices, got %u\n", slices);
        return 1;
    }
    CHECK(ekt_engine_buffer_creations(eng, &after));
    if (before != after) {
        fprintf(stderr, "GPU buffers created while ticking: %llu -> %llu\n",
                (unsigned long long)before, (unsigned long long)after);
        return 1;
    }
    ekt_plan_destroy(plan);
    ekt_plan_destroy(whole);
    ekt_engine_destroy(eng);
    if (timed > 0) {
        printf("ok: tick_loop %u frames, %u slices, %u dispatches, %u game runs, "
               "max est %.3f ms, max measured slice %.3f ms (%u timed), "
               "dispatch cap %.3f ms: max dispatch %.3f ms, overruns %llu\n",
               frames, slices, dispatches, game_runs, (double)est_ns / 1e6,
               (double)max_slice_ns / 1e6, timed, (double)CAP_NS / 1e6,
               (double)max_dispatch_ns / 1e6, (unsigned long long)overruns);
    } else {
        printf("ok: tick_loop %u frames, %u slices, %u dispatches, %u game runs, "
               "max est %.3f ms, no GPU timestamps, dispatch cap %.3f ms "
               "(estimate only)\n",
               frames, slices, dispatches, game_runs, (double)est_ns / 1e6,
               (double)CAP_NS / 1e6);
    }
    return 0;
}
