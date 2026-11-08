/* Both headers in one translation unit, in either order: build with and
 * without -DEKT_FULL_FIRST (CI does both, as C and as C++). It only has to
 * compile: it uses a core type and a full-API function together. */
#ifdef EKT_FULL_FIRST
#include "ekt.h"
#include "ekt_core.h"
#else
#include "ekt_core.h"
#include "ekt.h"
#endif

int ekt_mixed_headers_check(const EktLife *life, EktDecision *d);

int ekt_mixed_headers_check(const EktLife *life, EktDecision *d) {
    uint64_t h = 0;
    d->verb_id = EKT_NO_ID;
    return ekt_life_hash(life, 0, &h) == EKT_STATUS_OK ? 0 : 1;
}
