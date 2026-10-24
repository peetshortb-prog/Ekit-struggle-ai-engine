/* Minimal C consumer of uae.h: y = (a @ b) + c, run 100 times.
 * Build (Linux):
 *   cargo build -p uae-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/uae-ffi/include \
 *      crates/uae-ffi/examples/c/smoke.c target/debug/libuae_ffi.a \
 *      -lpthread -ldl -lm -o target/uae_smoke && ./target/uae_smoke
 */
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
    CHECK(uae_engine_buffer_creations(eng, &after));
    uae_plan_destroy(plan);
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
    printf("ok: y = [%g %g %g %g], gpu buffers created at init = %llu (unchanged after 100 runs)\n",
           out[0], out[1], out[2], out[3], (unsigned long long)after);
    return 0;
}
