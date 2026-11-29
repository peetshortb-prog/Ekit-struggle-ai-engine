/* Loading from memory with the 1.0 core alone (ekt_core.h): a game whose
 * files live in its own archive hands the brain and the adapter to the
 * library as bytes (ekt_brain_load, ekt_adapter_load_text) and never gives
 * it a path. Decides two NPCs with what it loaded. No GPU is needed.
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/core_memory_load.c \
 *      lib/libekt.a -lpthread -ldl -lm -o core_memory_load
 *   ./core_memory_load
 *
 * Build (Linux), from the repository root:
 *   cargo build -p ekit-ffi
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/core_memory_load.c target/debug/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_core_memory_load && ./target/ekt_core_memory_load
 */
#include <stdio.h>
#include <string.h>
#include "ekt_core.h"

#if defined(EKT_H)
#error "core_memory_load.c must build against ekt_core.h only"
#endif

#define CHECK(expr)                                                        \
    do {                                                                   \
        EktStatus s_ = (expr);                                             \
        if (s_ != EKT_STATUS_OK) {                                         \
            char msg_[256];                                                \
            ekt_last_error_message(msg_, sizeof msg_);                     \
            fprintf(stderr, "%s failed: %s (%s)\n", #expr,                 \
                    ekt_status_str((int32_t)s_), msg_);                    \
            return 1;                                                      \
        }                                                                  \
    } while (0)

#define ROWS 2u
#define FIELDS 2u /* health, enemies_near */

/* What the game's archive would hold: a brain and its adapter as text. */
static const char BRAIN_TEXT[] =
    "brain_version = 1\n"
    "schema_version = 1\n"
    "confidence_threshold = 0.30\n"
    "safe_action = guard\n"
    "survive_action = retreat\n"
    "features = hp_ratio, threat\n"
    "action guard\n"
    "  bias 0.5\n"
    "action attack\n"
    "  feature hp_ratio 2.0\n"
    "  feature threat -1.0\n"
    "action retreat\n"
    "  feature hp_ratio -2.0\n"
    "  feature threat 1.5\n";

static const char ADAPTER_TEXT[] =
    "schema_version = 1\n"
    "map health -> hp_ratio scale=0.01 bias=0.0 default=1.0\n"
    "map enemies_near -> threat scale=0.25 bias=0.0 default=0.0\n";

/* An adapter for a feature the brain does not have. */
static const char BROKEN_ADAPTER_TEXT[] =
    "schema_version = 1\n"
    "map health -> no_such_feature scale=1.0 bias=0.0 default=0.0\n";

int main(void) {
    EktBrain *brain = NULL;
    EktAdapter *adapter = NULL, *broken = NULL;
    EktThinker *thinker = NULL;
    /* A healthy guard with nobody near, a hurt one with four enemies near. */
    const float fields[ROWS * FIELDS] = {95.0f, 0.0f, 15.0f, 4.0f};
    EktNpcCandidates npc[ROWS];
    EktDecision dec[ROWS];
    EktThinkReport rep;
    EktThinkArgs a;
    uint32_t attack = EKT_NO_ID, retreat = EKT_NO_ID, r, k;
    char name[ROWS][32];

    if (ekt_abi_version() != EKT_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch\n");
        return 1;
    }
    CHECK(ekt_brain_load((const uint8_t *)BRAIN_TEXT, sizeof BRAIN_TEXT - 1, &brain));
    CHECK(ekt_adapter_load_text(ADAPTER_TEXT, sizeof ADAPTER_TEXT - 1, brain, &adapter));
    CHECK(ekt_thinker_create(brain, ROWS, 0, 1, &thinker));
    CHECK(ekt_brain_verb_id(brain, "attack", &attack));
    CHECK(ekt_brain_verb_id(brain, "retreat", &retreat));

    memset(npc, 0, sizeof npc);
    memset(dec, 0, sizeof dec);
    for (r = 0; r < ROWS; ++r) {
        npc[r].npc_id = 1u + r;
        npc[r].last_verb_id = EKT_NO_ID;
        npc[r].prev_verb_id = EKT_NO_ID;
        npc[r].legal_count = 3;
        for (k = 0; k < 3; ++k) npc[r].legal_verbs[k] = k;
        dec[r].verb_id = EKT_NO_ID;
        dec[r].action_id = EKT_NO_ID;
        dec[r].target_id = EKT_NO_ID;
        dec[r].waypoint_id = EKT_NO_ID;
    }
    memset(&a, 0, sizeof a);
    a.struct_size = (uint32_t)sizeof a;
    a.batch_rows = ROWS;
    a.brain = brain;
    a.adapter = adapter;
    a.inputs.data = fields;
    a.inputs.len = ROWS * FIELDS;
    a.row_stride = FIELDS;
    a.npcs = npc;
    a.out_decisions = dec;
    a.out_report = &rep;
    a.state_version = 1;
    CHECK(ekt_think(thinker, &a));
    if (rep.rows_processed != ROWS || rep.rows_failed != 0) {
        fprintf(stderr, "expected %u decided rows\n", (unsigned)ROWS);
        return 1;
    }
    if (dec[0].action_id != attack || dec[1].action_id != retreat) {
        fprintf(stderr, "unexpected decisions: %u, %u\n", (unsigned)dec[0].action_id,
                (unsigned)dec[1].action_id);
        return 1;
    }
    for (r = 0; r < ROWS; ++r)
        CHECK(ekt_brain_name(brain, EKT_NAME_VERB, dec[r].action_id, name[r], sizeof name[r],
                             NULL));

    /* A buffer that does not fit the brain is refused, with no handle. */
    if (ekt_adapter_load_text(BROKEN_ADAPTER_TEXT, sizeof BROKEN_ADAPTER_TEXT - 1, brain,
                              &broken) == EKT_STATUS_OK ||
        broken != NULL) {
        fprintf(stderr, "a broken adapter was accepted\n");
        return 1;
    }

    ekt_thinker_destroy(thinker);
    ekt_adapter_destroy(adapter);
    ekt_brain_destroy(brain);
    printf("ok: core memory load: brain and adapter from buffers; the healthy guard chose %s, "
           "the hurt one %s\n",
           name[0], name[1]);
    return 0;
}
