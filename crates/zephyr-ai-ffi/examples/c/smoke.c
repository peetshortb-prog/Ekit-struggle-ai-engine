/* Minimal C consumer of zai.h: y = (a @ b) + c, run 100 times, then the
 * ABI 6 row ops (relu, softmax, sum/max along the last axis and over all
 * elements) on an unsliced and a finely sliced plan.
 * Build (Linux):
 *   cargo build -p zephyr-ai-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/zephyr-ai-ffi/include \
 *      crates/zephyr-ai-ffi/examples/c/smoke.c target/debug/libzai.a \
 *      -lpthread -ldl -lm -o target/zai_smoke && ./target/zai_smoke
 */
#include <math.h>
#include <stdio.h>
#include "zai.h"

#define CHECK(expr)                                                        \
    do {                                                                   \
        ZaiStatus s_ = (expr);                                             \
        if (s_ != ZAI_STATUS_OK) {                                         \
            char msg_[256];                                                \
            zai_last_error_message(msg_, sizeof msg_);                     \
            fprintf(stderr, "%s failed: %s (%s)\n", #expr,                 \
                    zai_status_str((int32_t)s_), msg_);                    \
            return s_ == ZAI_STATUS_NO_ADAPTER ? 0 : 1;                    \
        }                                                                  \
    } while (0)

#define ROWS 2
#define COLS 5
#define N (ROWS * COLS)

static int close_to(float got, float want) {
    return fabsf(got - want) <= 1e-5f * (1.0f + fabsf(want));
}

/* Row ops on x[2][5]; returns 0 on success, 1 on mismatch or error. */
static int row_ops(ZaiEngine *eng, int sliced) {
    static const float x[N] = {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f,
                               4.0f, -2.0f, 0.5f, 10.0f, -3.0f};
    static const uint32_t ops[6] = {ZAI_OP_RELU,    ZAI_OP_SOFTMAX,
                                    ZAI_OP_SUM_LAST, ZAI_OP_MAX_LAST,
                                    ZAI_OP_SUM_ALL,  ZAI_OP_MAX_ALL};
    const uint32_t dx[2] = {ROWS, COLS};
    float relu[N], soft[N], suml[ROWS], maxl[ROWS], suma[1], maxa[1];
    float want_soft[N];
    const float want_suml[ROWS] = {5.0f, 9.5f}, want_maxl[ROWS] = {3.0f, 10.0f};
    ZaiGraph *g = NULL;
    ZaiPlan *plan = NULL;
    uint32_t in, v;
    int i, r;

    CHECK(zai_graph_create(&g));
    CHECK(zai_graph_input(g, dx, 2, &in));
    /* Two-operand entry point must reject a unary op. */
    if (zai_graph_op(g, ZAI_OP_RELU, in, in, &v) != ZAI_STATUS_INVALID_ARGUMENT) {
        fprintf(stderr, "zai_graph_op accepted a unary op\n");
        return 1;
    }
    for (i = 0; i < 6; ++i) {
        CHECK(zai_graph_unary(g, ops[i], in, &v));
        CHECK(zai_graph_mark_output(g, v));
    }
    if (sliced) {
        ZaiSliceOptions so;
        CHECK(zai_slice_options_default(&so)); /* every reserved word 0 */
        so.max_elementwise_elems = 64; /* one padded row per dispatch */
        so.max_matmul_macs = 65536;
        CHECK(zai_plan_create(eng, g, &so, 0, &plan));
    } else {
        CHECK(zai_plan_create(eng, g, NULL, 0, &plan));
    }
    zai_graph_destroy(g);
    {
        const ZaiTensorView ins[1] = {{x, N}};
        const ZaiTensorViewMut outs[6] = {{relu, N}, {soft, N}, {suml, ROWS},
                                          {maxl, ROWS}, {suma, 1}, {maxa, 1}};
        for (i = 0; i < 10; ++i) {
            CHECK(zai_plan_run(eng, plan, ins, 1, outs, 6));
        }
    }
    zai_plan_destroy(plan);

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
    ZaiEngine *eng = NULL;
    ZaiGraph *g = NULL;
    ZaiPlan *plan = NULL;
    uint32_t a, b, c, ab, y;
    const uint32_t da[2] = {2, 3}, db[2] = {3, 2}, dc[2] = {2, 2};
    const float av[6] = {1, 2, 3, 4, 5, 6};
    const float bv[6] = {7, 8, 9, 10, 11, 12};
    const float cv[4] = {1, 1, 1, 1};
    float out[4] = {0};
    const float expect[4] = {59, 65, 140, 155};
    uint64_t before = 0, after = 0;
    int i;

    CHECK(zai_engine_create(NULL, NULL, &eng));
    CHECK(zai_engine_buffer_creations(eng, &before));
    CHECK(zai_graph_create(&g));
    CHECK(zai_graph_input(g, da, 2, &a));
    CHECK(zai_graph_input(g, db, 2, &b));
    CHECK(zai_graph_input(g, dc, 2, &c));
    CHECK(zai_graph_op(g, ZAI_OP_MATMUL, a, b, &ab));
    CHECK(zai_graph_op(g, ZAI_OP_ADD, ab, c, &y));
    CHECK(zai_graph_mark_output(g, y));
    CHECK(zai_plan_create(eng, g, NULL, 0, &plan));
    zai_graph_destroy(g);

    {
        const ZaiTensorView ins[3] = {{av, 6}, {bv, 6}, {cv, 4}};
        const ZaiTensorViewMut outs[1] = {{out, 4}};
        for (i = 0; i < 100; ++i) {
            CHECK(zai_plan_run(eng, plan, ins, 3, outs, 1));
        }
    }
    zai_plan_destroy(plan);
    if (zai_abi_version() != ZAI_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch: %u != %u\n", zai_abi_version(),
                (unsigned)ZAI_ABI_VERSION);
        return 1;
    }
    if (row_ops(eng, 0) != 0 || row_ops(eng, 1) != 0) {
        return 1;
    }
    CHECK(zai_engine_buffer_creations(eng, &after));
    zai_engine_destroy(eng);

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
