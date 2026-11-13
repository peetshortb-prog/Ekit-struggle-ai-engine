/* C consumer of the async API: y = (a @ b) + c over 200 frames with two
 * frames in flight on the engine's fixed 2-slot ring.
 *   submit frame i -> read frame i-1 (poll, then wait) -> repeat
 * Also checks: a third submit returns BUSY, a read ticket cannot be read
 * again, a released ticket cannot be used, and no GPU buffers are created.
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/async_smoke.c \
 *      lib/libekt.a -lpthread -ldl -lm -o async_smoke
 *   ./async_smoke
 * Shipped in the full archives only: the CPU-only library has no GPU
 * engine or ekt-host.
 *
 * Build (Linux):
 *   cargo build -p ekit-ffi --features gpu
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/async_smoke.c target/debug/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_async_smoke && ./target/ekt_async_smoke
 */
#include <stdio.h>
#include <string.h>
#include "ekt.h"

#define FRAMES 200

static int report(const char *what, EktStatus s) {
    char msg[256];
    ekt_last_error_message(msg, sizeof msg);
    fprintf(stderr, "%s failed: %s (%s)\n", what, ekt_status_str((int32_t)s), msg);
    return (s == EKT_STATUS_NO_ADAPTER || s == EKT_STATUS_UNSUPPORTED) ? 0 : 1;
}

#define CHECK(expr)                                  \
    do {                                             \
        EktStatus s_ = (expr);                       \
        if (s_ != EKT_STATUS_OK) return report(#expr, s_); \
    } while (0)

#define EXPECT(expr, want)                                               \
    do {                                                                 \
        EktStatus s_ = (expr);                                           \
        if (s_ != (want)) {                                              \
            fprintf(stderr, "%s returned %s, expected %s\n", #expr,      \
                    ekt_status_str((int32_t)s_), ekt_status_str((int32_t)(want))); \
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
    EktEngine *eng = NULL;
    EktGraph *g = NULL;
    EktPlan *plan = NULL;
    uint32_t a, b, c, ab, y;
    const uint32_t da[2] = {2, 3}, db[2] = {3, 2}, dc[2] = {2, 2};
    const float av[6] = {1, 2, 3, 4, 5, 6};
    const float bv[6] = {7, 8, 9, 10, 11, 12};
    float cv[4];
    float out[4] = {0};
    uint64_t before = 0, after = 0;
    EktTicket prev = {0, 0, 0, 0}, t = {0, 0, 0, 0}, extra = {0, 0, 0, 0};
    int have_prev = 0, i, polls = 0, waits = 0;
    uint32_t ready = 0;

    CHECK(ekt_engine_create(NULL, NULL, &eng));
    CHECK(ekt_engine_buffer_creations(eng, &before));
    CHECK(ekt_graph_create(&g));
    CHECK(ekt_graph_input(g, da, 2, &a));
    CHECK(ekt_graph_input(g, db, 2, &b));
    CHECK(ekt_graph_input(g, dc, 2, &c));
    CHECK(ekt_graph_op(g, EKT_OP_MATMUL, a, b, &ab));
    CHECK(ekt_graph_op(g, EKT_OP_ADD, ab, c, &y));
    CHECK(ekt_graph_mark_output(g, y));
    CHECK(ekt_plan_create(eng, g, NULL, 0, &plan));
    ekt_graph_destroy(g);

    {
        const EktTensorView ins[3] = {{av, 6}, {bv, 6}, {cv, 4}};
        const EktTensorViewMut outs[1] = {{out, 4}};

        for (i = 0; i < FRAMES; ++i) {
            frame_c(i, cv); /* copied into the GPU ring by submit */
            CHECK(ekt_plan_submit(eng, plan, ins, 3, &t));
            memset(cv, 0, sizeof cv);
            if (i == 1) {
                /* Two frames in flight: the ring is full. */
                EXPECT(ekt_plan_submit(eng, plan, ins, 3, &extra), EKT_STATUS_BUSY);
            }
            if (have_prev) {
                CHECK(ekt_ticket_poll(eng, prev, &ready));
                if (ready) {
                    ++polls;
                } else {
                    CHECK(ekt_ticket_wait(eng, prev, EKT_WAIT_INFINITE, &ready));
                    if (!ready) return report("wait (not ready)", EKT_STATUS_NOT_READY);
                    ++waits;
                }
                CHECK(ekt_ticket_read(eng, plan, prev, outs, 1));
                if (check_frame(i - 1, out)) return 1;
                EXPECT(ekt_ticket_read(eng, plan, prev, outs, 1), EKT_STATUS_INVALID_TICKET);
            }
            prev = t;
            have_prev = 1;
        }
        CHECK(ekt_ticket_wait(eng, prev, EKT_WAIT_INFINITE, &ready));
        CHECK(ekt_ticket_read(eng, plan, prev, outs, 1));
        if (check_frame(FRAMES - 1, out)) return 1;

        /* Release without reading; the ticket is then dead. */
        frame_c(0, cv);
        CHECK(ekt_plan_submit(eng, plan, ins, 3, &t));
        CHECK(ekt_ticket_release(eng, t));
        EXPECT(ekt_ticket_release(eng, t), EKT_STATUS_INVALID_TICKET);
        EXPECT(ekt_ticket_poll(eng, t, &ready), EKT_STATUS_INVALID_TICKET);
        EXPECT(ekt_plan_submit(NULL, plan, ins, 3, &t), EKT_STATUS_NULL_POINTER);
    }
    CHECK(ekt_engine_buffer_creations(eng, &after));
    ekt_plan_destroy(plan);
    ekt_engine_destroy(eng);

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
