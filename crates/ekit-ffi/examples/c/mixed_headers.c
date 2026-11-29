/* The three headers in one translation unit, in any order: build with
 * -DEKT_ORDER=0 to 6 (CI does all, as C and as C++). It only has to
 * compile: it uses a core type, a core function and an experimental
 * function together.
 *   0  ekt_core.h, ekt.h            1  ekt.h, ekt_core.h
 *   2  ekt_experimental.h, ekt.h    3  ekt.h, ekt_experimental.h
 *   4  ekt_core.h, ekt_experimental.h
 *   5  ekt_experimental.h, ekt_core.h
 *   6  ekt_experimental.h alone (it brings in ekt_core.h)
 * -DEKT_FULL_FIRST is the old spelling of order 1.
 *
 * From the release archive, in its top folder (compile only):
 *   cc -std=c99 -Wall -Wextra -Werror -I include -c examples/c/mixed_headers.c \
 *      -o mixed_headers.o
 */
#if defined(EKT_FULL_FIRST) && !defined(EKT_ORDER)
#define EKT_ORDER 1
#endif
#ifndef EKT_ORDER
#define EKT_ORDER 0
#endif

#if EKT_ORDER == 0
#include "ekt_core.h"
#include "ekt.h"
#elif EKT_ORDER == 1
#include "ekt.h"
#include "ekt_core.h"
#elif EKT_ORDER == 2
#include "ekt_experimental.h"
#include "ekt.h"
#elif EKT_ORDER == 3
#include "ekt.h"
#include "ekt_experimental.h"
#elif EKT_ORDER == 4
#include "ekt_core.h"
#include "ekt_experimental.h"
#elif EKT_ORDER == 5
#include "ekt_experimental.h"
#include "ekt_core.h"
#else
#include "ekt_experimental.h"
#endif

int ekt_mixed_headers_check(const EktLife *life, EktDecision *d, const EktSquads *squads);

int ekt_mixed_headers_check(const EktLife *life, EktDecision *d, const EktSquads *squads) {
    uint64_t h = 0;
    uint32_t leader = 0;
    EktTargetFeaturesExtra extra = {(uint32_t)sizeof(EktTargetFeaturesExtra), 0, NULL, NULL, {0}};
    EktThinkArgs args = EKT_THINK_ARGS_INIT;
    args.target_features_extra = &extra;
    if (args.struct_size != sizeof args || extra.struct_size != sizeof extra) return 1;
    d->verb_id = EKT_NO_ID;
    if (ekt_squads_leader_of(squads, 0, &leader) != EKT_STATUS_OK) return 1;
    return ekt_life_hash(life, 0, &h) == EKT_STATUS_OK ? 0 : 1;
}
