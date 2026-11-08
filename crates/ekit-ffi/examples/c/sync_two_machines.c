/* Sync tracer from C: two lockstep "machines" run the same squad for 120
 * ticks. Sixteen soldiers walk to a rally point and push apart when they
 * crowd; an Ekit CPU thinker decides for each of them from how crowded it
 * is. Machine A applies the push in entity-id order. Machine B has the
 * planted bug: it walks its entity hash table in bucket order, and its
 * buckets come from a per-process seed (as with pointer-keyed tables). The
 * push reads positions already pushed this tick, so the order changes the
 * result, but only once three soldiers crowd together.
 *
 * Both machines record their positions, RNG and soldier count, and put the
 * AI's decisions on a channel of the same log (ekt_sync_record_decisions).
 * They compare one tick hash per tick, as a lockstep game would; on the first
 * mismatch the per-channel hashes say which channel split, and at the end
 * ekt_sync_first_divergence names the tick, channel, entity, byte and both
 * values. The game state diverges first; the AI follows: the channels are
 * described (ekt_sync_describe_channel), so ekt_sync_report opens with
 * "VERDICT: not the AI: game state channel 'positions' differs first".
 *
 * Build (Linux), from the repository root:
 *   cargo build -p ekit-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/sync_two_machines.c target/debug/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_sync_two_machines && ./target/ekt_sync_two_machines
 * Optional arguments: <brain file> <adapter file> <out-dir>. With out-dir,
 * the two logs are written there as c_machine_a.ekitsync and
 * c_machine_b.ekitsync (for ekit-check --first-divergence).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ekt.h"

#define CHECK(expr)                                                        \
    do {                                                                   \
        EktStatus s_ = (expr);                                             \
        if (s_ != EKT_STATUS_OK) {                                         \
            char msg_[256];                                                \
            ekt_last_error_message(msg_, sizeof msg_);                     \
            fprintf(stderr, "%s failed: %s (%s)\n", #expr,                 \
                    ekt_status_str((int32_t)s_), msg_);                    \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

#define N 16u
#define BUCKETS 32u
#define FIELDS 5u /* health, rounds, cover_m, danger, objective */
#define TICKS 120u

enum { CH_POSITIONS = 1, CH_RNG = 2, CH_COUNT = 3, CH_AI = 4 };
static const char *const CHANNEL_NAMES[] = {"", "positions", "rng", "count", "ai"};

typedef struct {
    float pos[N][2];
    uint64_t rng;
    /* Entity hash table: bucket -> entity id + 1 (0 empty). */
    uint32_t bucket[BUCKETS];
    int iterate_buckets; /* the bug */
    EktThinker *thinker;
    EktDecision live[N];
    EktSyncLog *log;
} Machine;

static uint32_t hash_id(uint32_t id, uint32_t seed) {
    uint32_t h = (id + 1u) * 0x9e3779b1u ^ seed;
    h ^= h >> 15;
    h *= 0x85ebca6bu;
    return h ^ (h >> 13);
}

static void machine_init(Machine *m, uint32_t seed, int iterate_buckets,
                         EktBrain *brain, uint32_t hold) {
    uint32_t i;
    memset(m, 0, sizeof *m);
    for (i = 0; i < N; ++i) {
        float a = (float)i * 6.2831853f / (float)N;
        m->pos[i][0] = 30.0f * cosf(a);
        m->pos[i][1] = 30.0f * sinf(a);
        {
            uint32_t b = hash_id(i, seed) % BUCKETS;
            while (m->bucket[b] != 0) b = (b + 1u) % BUCKETS;
            m->bucket[b] = i + 1u;
        }
        m->live[i].action_id = hold;
        m->live[i].target_id = EKT_NO_ID;
        m->live[i].waypoint_id = EKT_NO_ID;
    }
    m->rng = 0x853c49e6748fea9bull;
    m->iterate_buckets = iterate_buckets;
    CHECK(ekt_thinker_create(brain, N, N, 1, &m->thinker));
    CHECK(ekt_sync_open(1u << 20, 0, 0, &m->log));
    for (i = 1; i <= 4; ++i) CHECK(ekt_sync_name_channel(m->log, i, CHANNEL_NAMES[i]));
    /* Which channels are the game's and which the AI's: the report then
       says plainly whether the AI is to blame, and names the field. */
    CHECK(ekt_sync_describe_channel(m->log, CH_POSITIONS, EKT_SYNC_ROLE_HOST, "x,y"));
    CHECK(ekt_sync_describe_channel(m->log, CH_RNG, EKT_SYNC_ROLE_HOST, NULL));
    CHECK(ekt_sync_describe_channel(m->log, CH_COUNT, EKT_SYNC_ROLE_HOST, NULL));
    CHECK(ekt_sync_describe_channel(m->log, CH_AI, EKT_SYNC_ROLE_AI, NULL));
}

/* Push soldier i out of anyone closer than 2 m, reading current positions. */
static void separate(Machine *m, uint32_t i) {
    uint32_t j;
    for (j = 0; j < N; ++j) {
        float dx, dy, d;
        if (j == i) continue;
        dx = m->pos[i][0] - m->pos[j][0];
        dy = m->pos[i][1] - m->pos[j][1];
        d = sqrtf(dx * dx + dy * dy);
        if (d > 0.0f && d < 2.0f) {
            float k = (2.0f - d) * 0.5f / d;
            m->pos[i][0] += dx * k;
            m->pos[i][1] += dy * k;
        }
    }
}

static float crowd(const Machine *m, uint32_t i) {
    uint32_t j, n = 0;
    for (j = 0; j < N; ++j) {
        float dx = m->pos[i][0] - m->pos[j][0], dy = m->pos[i][1] - m->pos[j][1];
        if (j != i && dx * dx + dy * dy < 9.0f) ++n;
    }
    return (float)n;
}

static void step(Machine *m, uint32_t tick, EktBrain *brain, EktAdapter *adapter,
                 const uint32_t verbs[4]) {
    uint32_t i, b;
    float fields[N * FIELDS];
    EktNpcCandidates cand[N];
    EktThinkReport rep;
    EktTensorView fv;
    uint64_t ids[N];

    /* Walk to the rally point (0, 0). */
    for (i = 0; i < N; ++i) {
        float dx = -m->pos[i][0], dy = -m->pos[i][1];
        float d = sqrtf(dx * dx + dy * dy);
        if (d > 0.5f) {
            m->pos[i][0] += dx / d * 0.75f;
            m->pos[i][1] += dy / d * 0.75f;
        }
    }
    /* Push apart: machine A by id, machine B in bucket order (the bug). */
    if (m->iterate_buckets) {
        for (b = 0; b < BUCKETS; ++b)
            if (m->bucket[b] != 0) separate(m, m->bucket[b] - 1u);
    } else {
        for (i = 0; i < N; ++i) separate(m, i);
    }
    m->rng ^= m->rng << 13;
    m->rng ^= m->rng >> 7;
    m->rng ^= m->rng << 17;

    /* The AI decides from how crowded each soldier is. */
    memset(cand, 0, sizeof cand);
    for (i = 0; i < N; ++i) {
        float d = sqrtf(m->pos[i][0] * m->pos[i][0] + m->pos[i][1] * m->pos[i][1]);
        fields[i * FIELDS + 0] = 100.0f;
        fields[i * FIELDS + 1] = 10.0f;
        fields[i * FIELDS + 2] = d;
        fields[i * FIELDS + 3] = crowd(m, i) * 0.4f;
        fields[i * FIELDS + 4] = 0.0f;
        cand[i].npc_id = i;
        cand[i].last_verb_id = EKT_NO_ID;
        cand[i].prev_verb_id = EKT_NO_ID;
        cand[i].target_ids[0] = 7;
        cand[i].target_scores[0] = 0.5f;
        cand[i].target_mask = 0x1u;
        cand[i].waypoint_ids[0] = 50;
        cand[i].waypoint_costs[0] = 1.0f;
        cand[i].waypoint_mask = 0x1u;
        cand[i].legal_count = 4;
        memcpy(cand[i].legal_verbs, verbs, 4 * sizeof verbs[0]);
        ids[i] = 1000u + i;
    }
    fv.data = fields;
    fv.len = N * FIELDS;
    CHECK(ekt_thinker_think_cpu(m->thinker, brain, tick, adapter, fv, FIELDS, cand, N,
                                m->live, NULL, 0, &rep));

    /* Record the tick, in id order (never in table order). */
    CHECK(ekt_sync_begin_tick(m->log, tick));
    for (i = 0; i < N; ++i) CHECK(ekt_sync_record_f32s(m->log, CH_POSITIONS, i, m->pos[i], 2));
    CHECK(ekt_sync_record_u64(m->log, CH_RNG, EKT_SYNC_NO_ENTITY, m->rng));
    CHECK(ekt_sync_record_u32(m->log, CH_COUNT, EKT_SYNC_NO_ENTITY, N));
    CHECK(ekt_sync_record_decisions(m->log, CH_AI, m->live, N, ids, 0));
}

static unsigned char *write_log(const Machine *m, size_t *len) {
    unsigned char *buf;
    if (ekt_sync_write(m->log, NULL, 0, len) != EKT_STATUS_CAPACITY_EXCEEDED) exit(1);
    buf = (unsigned char *)malloc(*len);
    if (buf == NULL) exit(1);
    CHECK(ekt_sync_write(m->log, buf, *len, len));
    return buf;
}

int main(int argc, char **argv) {
    const char *brain_path = argc > 1 ? argv[1] : "examples/sample_role.brain";
    const char *adapter_path = argc > 2 ? argv[2] : "examples/sample_role.adapter";
    const char *out_dir = argc > 3 ? argv[3] : NULL;
    EktBrain *brain = NULL;
    EktAdapter *adapter = NULL;
    uint32_t verbs[4];
    static Machine a, b;
    uint32_t t, c;
    int64_t first_tick = -1, first_ai = -1;
    uint32_t first_channel = 0;
    unsigned char *fa, *fb;
    size_t la = 0, lb = 0;
    EktSyncDivergence d;

    if (ekt_abi_version() != EKT_ABI_VERSION) return 1;
    CHECK(ekt_brain_load_file(brain_path, &brain));
    CHECK(ekt_adapter_load_file(adapter_path, brain, &adapter));
    CHECK(ekt_brain_verb_id(brain, "hold_cover", &verbs[0]));
    CHECK(ekt_brain_verb_id(brain, "advance", &verbs[1]));
    CHECK(ekt_brain_verb_id(brain, "flank", &verbs[2]));
    CHECK(ekt_brain_verb_id(brain, "flee", &verbs[3]));
    machine_init(&a, 1u, 0, brain, verbs[0]);
    machine_init(&b, 0x5eedu, 1, brain, verbs[0]);

    for (t = 0; t < TICKS; ++t) {
        uint64_t ha = 0, hb = 0;
        step(&a, t, brain, adapter, verbs);
        step(&b, t, brain, adapter, verbs);
        CHECK(ekt_sync_end_tick(a.log, &ha));
        CHECK(ekt_sync_end_tick(b.log, &hb));
        if (ha != hb && first_tick < 0) {
            /* What a lockstep peer can do with no file: compare the channels. */
            first_tick = t;
            for (c = 1; c <= 4; ++c) {
                uint64_t ca = 0, cb = 0;
                CHECK(ekt_sync_channel_hash(a.log, c, &ca, NULL));
                CHECK(ekt_sync_channel_hash(b.log, c, &cb, NULL));
                if (ca != cb) {
                    printf("tick %u: hashes differ; channel '%s' differs\n", (unsigned)t,
                           CHANNEL_NAMES[c]);
                    if (first_channel == 0) first_channel = c;
                }
            }
        }
        if (first_ai < 0) {
            uint64_t ca = 0, cb = 0;
            CHECK(ekt_sync_channel_hash(a.log, CH_AI, &ca, NULL));
            CHECK(ekt_sync_channel_hash(b.log, CH_AI, &cb, NULL));
            if (ca != cb) first_ai = t;
        }
    }

    fa = write_log(&a, &la);
    fb = write_log(&b, &lb);
    CHECK(ekt_sync_first_divergence(fa, la, fb, lb, &d));
    if (d.found != EKT_SYNC_DIVERGED) {
        fprintf(stderr, "expected a divergence\n");
        return 1;
    }
    printf("first divergence: tick %llu, channel '%s', record %u, entity %llu\n",
           (unsigned long long)d.tick, CHANNEL_NAMES[d.channel_id],
           (unsigned)d.record_index, (unsigned long long)d.entity_a);
    if (d.what == EKT_SYNC_WHAT_VALUE && d.kind_a == 5u) {
        float va, vb;
        uint32_t ba = (uint32_t)d.bits_a, bb = (uint32_t)d.bits_b;
        memcpy(&va, &ba, sizeof va);
        memcpy(&vb, &bb, sizeof vb);
        printf("  byte %u (element %u: %s): A %.9g (0x%08x), B %.9g (0x%08x)\n",
               (unsigned)d.byte_offset, (unsigned)d.element_index,
               d.element_index == 0 ? "x" : "y", (double)va, (unsigned)ba,
               (double)vb, (unsigned)bb);
    }
    printf("  %llu ticks agreed before it; %u channel(s) differ at that tick\n",
           (unsigned long long)d.ticks_agreeing, (unsigned)d.channels_differing);
    printf("AI decisions first differ at tick %lld (game state at tick %lld)\n",
           (long long)first_ai, (long long)first_tick);
    {
        size_t len = 0;
        char *report;
        CHECK(ekt_sync_report(fa, la, fb, lb, NULL, 0, &len));
        report = (char *)malloc(len + 1);
        if (report == NULL) return 1;
        CHECK(ekt_sync_report(fa, la, fb, lb, report, len + 1, NULL));
        printf("%s", report);
        if (strstr(report, "VERDICT: not the AI: game state channel 'positions'") == NULL) {
            fprintf(stderr, "expected a 'not the AI' verdict\n");
            return 1;
        }
        free(report);
    }

    if (out_dir != NULL) {
        char path[1024];
        snprintf(path, sizeof path, "%s/c_machine_a.ekitsync", out_dir);
        CHECK(ekt_sync_write_file(a.log, path));
        snprintf(path, sizeof path, "%s/c_machine_b.ekitsync", out_dir);
        CHECK(ekt_sync_write_file(b.log, path));
        printf("wrote %s/c_machine_{a,b}.ekitsync\n", out_dir);
    }

    /* The proof: the tracer names the tick the hashes first split at, on
       the positions channel (the planted bug), with a real entity, and the
       AI diverges no earlier than the game state it reads. */
    if ((int64_t)d.tick != first_tick || d.channel_id != CH_POSITIONS ||
        first_channel != CH_POSITIONS || d.what != EKT_SYNC_WHAT_VALUE ||
        d.entity_a >= N || first_ai < first_tick || d.culprit != EKT_SYNC_CULPRIT_HOST) {
        fprintf(stderr, "unexpected divergence report\n");
        return 1;
    }
    free(fa);
    free(fb);
    ekt_sync_close(a.log);
    ekt_sync_close(b.log);
    ekt_thinker_destroy(a.thinker);
    ekt_thinker_destroy(b.thinker);
    ekt_adapter_destroy(adapter);
    ekt_brain_destroy(brain);
    printf("ok: the tracer named tick %llu, channel %s, entity %llu\n",
           (unsigned long long)d.tick, CHANNEL_NAMES[d.channel_id],
           (unsigned long long)d.entity_a);
    return 0;
}
