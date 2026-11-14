/* Re-decide a recorded battle through the C ABI and compare bit for bit.
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/replay_check.c \
 *      lib/libekt.a -lpthread -ldl -lm -o replay_check
 *   ./replay_check golden/battle-modes.ekreplay
 *
 * The determinism promise from C: the golden battle in
 * crates/ekit-core/tests/golden/ was recorded once on Linux x86_64; this
 * program re-decides every record with the brain and adapter the file
 * carries and fails if a single decision bit differs on this machine. CI
 * builds it on every target it can (x86_64, ARM64, WebAssembly via
 * wasi-sdk, Android and iOS) and runs it wherever it can run it.
 *
 * From the repository root:
 *   cc -std=c99 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/replay_check.c target/release/libekt.a \
 *      -lpthread -ldl -lm -o target/ekt_replay_check
 *   ./target/ekt_replay_check crates/ekit-core/tests/golden/battle-modes.ekreplay
 */
#include <stdio.h>
#include <string.h>
#include "ekt.h"

int main(int argc, char **argv) {
    int failed = 0;
    if (argc < 2) {
        fprintf(stderr, "usage: %s <file.ekreplay>...\n", argv[0]);
        return 2;
    }
    if (ekt_abi_version() != EKT_ABI_VERSION) {
        fprintf(stderr, "header ABI %u, library ABI %u\n", (unsigned)EKT_ABI_VERSION,
                (unsigned)ekt_abi_version());
        return 1;
    }
    for (int i = 1; i < argc; i++) {
        EktReplayReport rep;
        memset(&rep, 0, sizeof rep);
        EktStatus st = ekt_replay_check_file(argv[i], &rep);
        if (st != EKT_STATUS_OK) {
            char msg[256] = {0};
            ekt_last_error_message(msg, sizeof msg);
            fprintf(stderr, "%s: status %d: %s\n", argv[i], (int)st, msg);
            failed = 1;
            continue;
        }
        if (rep.records == 0 || rep.mismatched_records != 0) {
            fprintf(stderr, "%s: %u of %u records re-decided differently (first: record %u row %u)\n",
                    argv[i], (unsigned)rep.mismatched_records, (unsigned)rep.records,
                    (unsigned)rep.first_mismatch_record, (unsigned)rep.first_mismatch_row);
            failed = 1;
            continue;
        }
        printf("%s: %u records, %u rows, every decision bit for bit\n", argv[i],
               (unsigned)rep.records, (unsigned)rep.rows);
    }
    if (failed) {
        return 1;
    }
    printf("ok: every replay re-decided bit for bit through the C ABI\n");
    return 0;
}
