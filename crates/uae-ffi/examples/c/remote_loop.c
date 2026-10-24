/* C game loop using the optional helper process (uae_remote_*, ABI 5).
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
    uae_remote_destroy(r);
    return rc;
}
