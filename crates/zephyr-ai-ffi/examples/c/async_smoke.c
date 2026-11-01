/* C consumer of the async API: y = (a @ b) + c over 200 frames with two
 * frames in flight on the engine's fixed 2-slot ring.
 *   submit frame i -> read frame i-1 (poll, then wait) -> repeat
 * Also checks: a third submit returns BUSY, a read ticket cannot be read
 * again, a released ticket cannot be used, and no GPU buffers are created.
 * Build (Linux):
 *   cargo build -p zephyr-ai-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/zephyr-ai-ffi/include \
 *      crates/zephyr-ai-ffi/examples/c/async_smoke.c target/debug/libzai.a \
 *      -lpthread -ldl -lm -o target/zai_async_smoke && ./target/zai_async_smoke
 */
#include <stdio.h>
#include <string.h>
#include "zai.h"

#define FRAMES 200

static int report(const char *what, ZaiStatus s) {
    char msg[256];
    zai_last_error_message(msg, sizeof msg);
    fprintf(stderr, "%s failed: %s (%s)\n", what, zai_status_str((int32_t)s), msg);
    return s == ZAI_STATUS_NO_ADAPTER ? 0 : 1;
}

#define CHECK(expr)                                  \
    do {                                             \
        ZaiStatus s_ = (expr);                       \
        if (s_ != ZAI_STATUS_OK) return report(#expr, s_); \
    } while (0)

#define EXPECT(expr, want)                                               \
    do {                                                                 \
        ZaiStatus s_ = (expr);                                           \
        if (s_ != (want)) {                                              \
            fprintf(stderr, "%s returned %s, expected %s\n", #expr,      \
                    zai_status_str((int32_t)s_), zai_status_str((int32_t)(want))); \
            return 1;                                                    \
        }                                                                \
    } while (0)

/* (a @ b) for the fixed a, b below is {58, 64, 139, 154}; c varies. */
static void frame_c(int i, float c[4]) {
    int k;
    for (k = 0; k < 4; ++k) c[k] = (float)(i % 11) + (float)k;
}

static int check_frame(int i, const float out[4]) {
    const float ab[4] = {58, 64, 139, 154};
    float c[4];
    int k;
    frame_c(i, c);
    for (k = 0; k < 4; ++k) {
        if (out[k] != ab[k] + c[k]) {
            fprintf(stderr, "frame %d: out[%d] = %g, expected %g\n", i, k,
                    (double)out[k], (double)(ab[k] + c[k]));
            return 1;
        }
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
    float cv[4];
    float out[4] = {0};
    uint64_t before = 0, after = 0;
    ZaiTicket prev = {0, 0, 0, 0}, t = {0, 0, 0, 0}, extra = {0, 0, 0, 0};
    int have_prev = 0, i, polls = 0, waits = 0;
    uint32_t ready = 0;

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

        for (i = 0; i < FRAMES; ++i) {
            frame_c(i, cv); /* copied into the GPU ring by submit */
            CHECK(zai_plan_submit(eng, plan, ins, 3, &t));
            memset(cv, 0, sizeof cv);
            if (i == 1) {
                /* Two frames in flight: the ring is full. */
                EXPECT(zai_plan_submit(eng, plan, ins, 3, &extra), ZAI_STATUS_BUSY);
            }
            if (have_prev) {
                CHECK(zai_ticket_poll(eng, prev, &ready));
                if (ready) {
                    ++polls;
                } else {
                    CHECK(zai_ticket_wait(eng, prev, ZAI_WAIT_INFINITE, &ready));
                    if (!ready) return report("wait (not ready)", ZAI_STATUS_NOT_READY);
                    ++waits;
                }
                CHECK(zai_ticket_read(eng, plan, prev, outs, 1));
                if (check_frame(i - 1, out)) return 1;
                EXPECT(zai_ticket_read(eng, plan, prev, outs, 1), ZAI_STATUS_INVALID_TICKET);
            }
            prev = t;
            have_prev = 1;
        }
        CHECK(zai_ticket_wait(eng, prev, ZAI_WAIT_INFINITE, &ready));
        CHECK(zai_ticket_read(eng, plan, prev, outs, 1));
        if (check_frame(FRAMES - 1, out)) return 1;

        /* Release without reading; the ticket is then dead. */
        frame_c(0, cv);
        CHECK(zai_plan_submit(eng, plan, ins, 3, &t));
        CHECK(zai_ticket_release(eng, t));
        EXPECT(zai_ticket_release(eng, t), ZAI_STATUS_INVALID_TICKET);
        EXPECT(zai_ticket_poll(eng, t, &ready), ZAI_STATUS_INVALID_TICKET);
        EXPECT(zai_plan_submit(NULL, plan, ins, 3, &t), ZAI_STATUS_NULL_POINTER);
    }
    CHECK(zai_engine_buffer_creations(eng, &after));
    zai_plan_destroy(plan);
    zai_engine_destroy(eng);

    if (after != before) {
        fprintf(stderr, "buffers created while running: %llu -> %llu\n",
                (unsigned long long)before, (unsigned long long)after);
        return 1;
    }
    printf("ok: %d async frames matched (ready at poll %d, after wait %d), "
           "3rd submit busy, gpu buffers created at init = %llu (unchanged)\n",
           FRAMES, polls, waits, (unsigned long long)after);
    return 0;
}
