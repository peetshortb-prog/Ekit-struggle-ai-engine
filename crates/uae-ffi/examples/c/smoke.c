/* Minimal C consumer of uae.h: y = (a @ b) + c, run 100 times, then the
 * ABI 6 row ops (relu, softmax, sum/max along the last axis and over all
 * elements) on an unsliced and a finely sliced plan.
 * Build (Linux):
 *   cargo build -p uae-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/uae-ffi/include \
 *      crates/uae-ffi/examples/c/smoke.c target/debug/libuae_ffi.a \
 *      -lpthread -ldl -lm -o target/uae_smoke && ./target/uae_smoke
 */
#include <math.h>
#include <stdio.h>
#include "uae.h"

#define CHECK(expr)                                                        \
    do {                                                                   \
        UaeStatus s_ = (expr);                                             \
        if (s_ != UAE_STATUS_OK) {                                         \
            char msg_[256];                                                \
            uae_last_error_message(msg_, sizeof msg_);                     \
            fprintf(stderr, "%s failed: %s (%s)\n", #expr,                 \
                    uae_status_str((int32_t)s_), msg_);                    \
            return s_ == UAE_STATUS_NO_ADAPTER ? 0 : 1;                    \
        }                                                                  \
    } while (0)

#define ROWS 2
#define COLS 5
#define N (ROWS * COLS)

static int close_to(float got, float want) {
    return fabsf(got - want) <= 1e-5f * (1.0f + fabsf(want));
}

/* Row ops on x[2][5]; returns 0 on success, 1 on mismatch or error. */
static int row_ops(UaeEngine *eng, int sliced) {
    static const float x[N] = {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f,
                               4.0f, -2.0f, 0.5f, 10.0f, -3.0f};
    static const uint32_t ops[6] = {UAE_OP_RELU,    UAE_OP_SOFTMAX,
                                    UAE_OP_SUM_LAST, UAE_OP_MAX_LAST,
                                    UAE_OP_SUM_ALL,  UAE_OP_MAX_ALL};
    const uint32_t dx[2] = {ROWS, COLS};
    float relu[N], soft[N], suml[ROWS], maxl[ROWS], suma[1], maxa[1];
    float want_soft[N];
    const float want_suml[ROWS] = {5.0f, 9.5f}, want_maxl[ROWS] = {3.0f, 10.0f};
    UaeGraph *g = NULL;
    UaePlan *plan = NULL;
    uint32_t in, v;
    int i, r;

    CHECK(uae_graph_create(&g));
    CHECK(uae_graph_input(g, dx, 2, &in));
    /* Two-operand entry point must reject a unary op. */
    if (uae_graph_op(g, UAE_OP_RELU, in, in, &v) != UAE_STATUS_INVALID_ARGUMENT) {
        fprintf(stderr, "uae_graph_op accepted a unary op\n");
        return 1;
    }
    for (i = 0; i < 6; ++i) {
        CHECK(uae_graph_unary(g, ops[i], in, &v));
        CHECK(uae_graph_mark_output(g, v));
    }
    if (sliced) {
        UaeSliceOptions so;
        so.max_elementwise_elems = 64; /* one padded row per dispatch */
        so.reserved = 0;
        so.max_matmul_macs = 65536;
        CHECK(uae_plan_create_sliced(eng, g, &so, &plan));
    } else {
        CHECK(uae_plan_create(eng, g, &plan));
    }
    uae_graph_destroy(g);
    {
        const UaeTensorView ins[1] = {{x, N}};
        const UaeTensorViewMut outs[6] = {{relu, N}, {soft, N}, {suml, ROWS},
                                          {maxl, ROWS}, {suma, 1}, {maxa, 1}};
        for (i = 0; i < 10; ++i) {
            CHECK(uae_plan_run(eng, plan, ins, 1, outs, 6));
        }
    }
    uae_plan_destroy(plan);

    for (r = 0; r < ROWS; ++r) {
        float sum = 0.0f;
        for (i = 0; i < COLS; ++i) {
            want_soft[r * COLS + i] = expf(x[r * COLS + i] - want_maxl[r]);
            sum += want_soft[r * COLS + i];
        }
        for (i = 0; i < COLS; ++i) {
            want_soft[r * COLS + i] /= sum;
        }
    }
    for (i = 0; i < N; ++i) {
        const float want_relu = x[i] < 0.0f ? 0.0f : x[i];
        if (relu[i] != want_relu || !close_to(soft[i], want_soft[i])) {
            fprintf(stderr, "row ops mismatch at %d: relu %f, softmax %f != %f\n", i,
                    (double)relu[i], (double)soft[i], (double)want_soft[i]);
            return 1;
        }
    }
    for (r = 0; r < ROWS; ++r) {
        if (!close_to(suml[r], want_suml[r]) || maxl[r] != want_maxl[r]) {
            fprintf(stderr, "row %d: sum %f max %f\n", r, (double)suml[r], (double)maxl[r]);
            return 1;
        }
    }
    if (!close_to(suma[0], 14.5f) || maxa[0] != 10.0f) {
        fprintf(stderr, "sum_all %f max_all %f\n", (double)suma[0], (double)maxa[0]);
        return 1;
    }
    return 0;
}

int main(void) {
    UaeEngine *eng = NULL;
    UaeGraph *g = NULL;
    UaePlan *plan = NULL;
    uint32_t a, b, c, ab, y;
    const uint32_t da[2] = {2, 3}, db[2] = {3, 2}, dc[2] = {2, 2};
    const float av[6] = {1, 2, 3, 4, 5, 6};
    const float bv[6] = {7, 8, 9, 10, 11, 12};
    const float cv[4] = {1, 1, 1, 1};
    float out[4] = {0};
    const float expect[4] = {59, 65, 140, 155};
    uint64_t before = 0, after = 0;
    int i;

    CHECK(uae_engine_create(NULL, &eng));
    CHECK(uae_engine_buffer_creations(eng, &before));
    CHECK(uae_graph_create(&g));
    CHECK(uae_graph_input(g, da, 2, &a));
    CHECK(uae_graph_input(g, db, 2, &b));
    CHECK(uae_graph_input(g, dc, 2, &c));
    CHECK(uae_graph_op(g, UAE_OP_MATMUL, a, b, &ab));
    CHECK(uae_graph_op(g, UAE_OP_ADD, ab, c, &y));
    CHECK(uae_graph_mark_output(g, y));
    CHECK(uae_plan_create(eng, g, &plan));
    uae_graph_destroy(g);

    {
        const UaeTensorView ins[3] = {{av, 6}, {bv, 6}, {cv, 4}};
        const UaeTensorViewMut outs[1] = {{out, 4}};
        for (i = 0; i < 100; ++i) {
            CHECK(uae_plan_run(eng, plan, ins, 3, outs, 1));
        }
    }
    uae_plan_destroy(plan);
    if (uae_abi_version() != UAE_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch: %u != %u\n", uae_abi_version(),
                (unsigned)UAE_ABI_VERSION);
        return 1;
    }
    if (row_ops(eng, 0) != 0 || row_ops(eng, 1) != 0) {
        return 1;
    }
    CHECK(uae_engine_buffer_creations(eng, &after));
    uae_engine_destroy(eng);

    for (i = 0; i < 4; ++i) {
        if (out[i] != expect[i]) {
            fprintf(stderr, "mismatch at %d: %f != %f\n", i, out[i], expect[i]);
            return 1;
        }
    }
    if (before != after) {
        fprintf(stderr, "buffers created during runs: %llu -> %llu\n",
                (unsigned long long)before, (unsigned long long)after);
        return 1;
    }
    printf("ok: y = [%g %g %g %g], row ops match, gpu buffers created at init = %llu "
           "(unchanged after all runs)\n",
           out[0], out[1], out[2], out[3], (unsigned long long)after);
    return 0;
}
