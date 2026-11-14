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
 *
 * It then reads each file back call by call (ekt_replay_reader_*,
 * experimental): every recorded call, its rows and decisions, and checks
 * the counts against the check's report; and that the first half of the
 * file alone is refused.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ekt.h"

/* Read `path` back call by call; 0 when the calls and rows are the check's. */
static int read_back(const char *path, const EktReplayReport *rep) {
    EktReplayReader *reader = NULL;
    EktStatus st = ekt_replay_reader_open_file(path, &reader);
    if (st != EKT_STATUS_OK) {
        fprintf(stderr, "%s: reader open: status %d\n", path, (int)st);
        return 1;
    }
    unsigned calls = 0, rows = 0, targets = 0;
    for (;;) {
        EktReplayCall call;
        uint32_t has = 0;
        memset(&call, 0, sizeof call);
        call.struct_size = (uint32_t)sizeof call;
        st = ekt_replay_reader_next(reader, &has, &call);
        if (st != EKT_STATUS_OK || !has) {
            break;
        }
        if (call.index != calls || call.rows == 0 || call.after == NULL || call.npcs == NULL) {
            st = EKT_STATUS_INVALID_ARGUMENT;
            break;
        }
        for (uint32_t r = 0; r < call.rows; r++) {
            targets += call.after[r].target_id != EKT_NO_ID;
        }
        calls++;
        rows += call.rows;
    }
    ekt_replay_reader_destroy(reader);
    if (st != EKT_STATUS_OK || calls != rep->records || rows != rep->rows) {
        fprintf(stderr, "%s: read back %u calls, %u rows (status %d); the check saw %u, %u\n",
                path, calls, rows, (int)st, (unsigned)rep->records, (unsigned)rep->rows);
        return 1;
    }
    /* A truncated file is refused, with no handle. */
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return 1;
    }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *bytes = len > 0 ? malloc((size_t)len) : NULL;
    int bad = bytes == NULL || fread(bytes, 1, (size_t)len, f) != (size_t)len;
    fclose(f);
    if (!bad) {
        reader = NULL;
        st = ekt_replay_reader_open_memory(bytes, (size_t)len / 2, &reader);
        bad = st != EKT_STATUS_INVALID_ARGUMENT || reader != NULL;
        ekt_replay_reader_destroy(reader);
    }
    free(bytes);
    if (bad) {
        fprintf(stderr, "%s: half the file was not refused\n", path);
        return 1;
    }
    printf("%s: read back %u calls, %u rows, %u with a target\n", path, calls, rows, targets);
    return 0;
}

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
        if (read_back(argv[i], &rep) != 0) {
            failed = 1;
        }
    }
    if (failed) {
        return 1;
    }
    printf("ok: every replay re-decided bit for bit through the C ABI\n");
    return 0;
}
