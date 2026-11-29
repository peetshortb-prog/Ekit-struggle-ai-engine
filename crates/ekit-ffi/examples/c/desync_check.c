/* Ekit desync check: prove, on this machine, that Ekit decides bit for bit
 * what every other machine decides.
 *
 * Run it on the target you ship to (PC, console, phone, server). It loads
 * the committed golden battles (crates/ekit-core/tests/golden/), re-decides
 * every row through the public C API (ekt_replay_digest_file), and compares
 * each battle's digest with the committed one in digests.txt. Then it does
 * it again with the thread's float modes switched to flush-to-zero /
 * denormals-are-zero, the way many game engines run, where this compiler
 * and CPU let it (skipped, and said so, elsewhere).
 *
 * Needs only libekt and the C standard library. docs/desync-check.md says
 * how to build it for a target, what PASS means and how to send a report.
 *
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   cc -std=c99 -Wall -Wextra -Werror -I include examples/c/desync_check.c \
 *      lib/libekt.a -lpthread -ldl -lm -o desync_check
 *   ./desync_check
 *
 * Build (Linux/macOS), from the repository root:
 *   cargo build -p ekit-ffi --release --no-default-features
 *   cc -std=c99 -O2 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *      crates/ekit-ffi/examples/c/desync_check.c target/release/libekt.a \
 *      -lpthread -ldl -lm -o desync_check
 *   ./desync_check
 *
 * Usage: desync_check [--golden DIR] [--replay FILE]... [--no-ftz] [--strict-ftz]
 *   --golden DIR   folder with digests.txt and the golden replays
 *                  (default: $EKT_GOLDEN_DIR, else golden/ when it holds
 *                  digests.txt (a release archive), else
 *                  crates/ekit-core/tests/golden)
 *   --replay FILE  also self-check one of your own recorded replays
 *                  (.ekreplay): re-decided bits must equal the recording;
 *                  its digest is printed so two machines can compare it
 *   --no-ftz       skip the flush-to-zero section
 *   --strict-ftz   also fail (status 2) when the FTZ probe shows this engine
 *                  build follows the host's flush modes
 *
 * Exit status: 0 PASS; 1 a default-mode mismatch; 2 a mismatch only with
 * flush-to-zero on (or, with --strict-ftz, a sensitive probe); 3 setup
 * error (missing file, unreadable replay).
 * The last line is one machine-readable summary starting "EKIT-DESYNC v1".
 */
#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* Calls the deprecated ekt_thinker_think_* wrappers on purpose (they stay
 * in the ABI): silence their EKT_DEPRECATED warnings for -Werror builds. */
#define EKT_NO_DEPRECATION_WARNINGS
#include "ekt.h"

/* ---- float modes: flush-to-zero / denormals-are-zero ------------------ */

#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <xmmintrin.h>
#define DC_HAVE_FTZ 1
#define DC_FTZ "x86 MXCSR FTZ+DAZ"
typedef unsigned int dc_fpmode;
static dc_fpmode dc_get_mode(void) { return _mm_getcsr(); }
static void dc_set_mode(dc_fpmode m) { _mm_setcsr(m); }
/* FTZ (bit 15) and DAZ (bit 6). */
static dc_fpmode dc_flush_mode(dc_fpmode m) { return m | 0x8040u; }
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#define DC_HAVE_FTZ 1
#define DC_FTZ "Arm64 FPCR.FZ"
typedef unsigned long long dc_fpmode;
static dc_fpmode dc_get_mode(void) {
    dc_fpmode m;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(m));
    return m;
}
static void dc_set_mode(dc_fpmode m) { __asm__ __volatile__("msr fpcr, %0" : : "r"(m)); }
/* FZ is bit 24. */
static dc_fpmode dc_flush_mode(dc_fpmode m) { return m | (1ull << 24); }
#elif defined(__arm__) && defined(__ARM_FP) && (defined(__GNUC__) || defined(__clang__))
#define DC_HAVE_FTZ 1
#define DC_FTZ "Arm FPSCR.FZ"
typedef unsigned int dc_fpmode;
static dc_fpmode dc_get_mode(void) {
    dc_fpmode m;
    __asm__ __volatile__("vmrs %0, fpscr" : "=r"(m));
    return m;
}
static void dc_set_mode(dc_fpmode m) { __asm__ __volatile__("vmsr fpscr, %0" : : "r"(m)); }
static dc_fpmode dc_flush_mode(dc_fpmode m) { return m | (1u << 24); }
#else
#define DC_HAVE_FTZ 0
#endif

#if DC_HAVE_FTZ
/* Does a subnormal survive a multiply on this thread right now? */
static int dc_subnormals_flush(void) {
    volatile float tiny = 1.0e-38f; /* normal; the product is subnormal */
    volatile float scale = 1.0e-3f;
    volatile float r = tiny * scale;
    return r == 0.0f;
}
#endif

/* ---- platform report -------------------------------------------------- */

static const char *dc_os(void) {
#if defined(_GAMING_XBOX) || defined(_XBOX_ONE)
    return "xbox";
#elif defined(__PROSPERO__)
    return "ps5";
#elif defined(__ORBIS__)
    return "ps4";
#elif defined(__NX__) || defined(__SWITCH__)
    return "switch";
#elif defined(_WIN32)
    return "windows";
#elif defined(__ANDROID__)
    return "android";
#elif defined(__APPLE__)
#if defined(__ENVIRONMENT_IPHONE_OS_VERSION_MIN_REQUIRED__)
    return "ios";
#else
    return "macos";
#endif
#elif defined(__linux__)
    return "linux";
#elif defined(__FreeBSD__)
    return "freebsd";
#elif defined(__EMSCRIPTEN__)
    return "web";
#else
    return "unknown";
#endif
}

static const char *dc_arch(void) {
#if defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__i386__) || defined(_M_IX86)
    return "x86";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "aarch64";
#elif defined(__arm__) || defined(_M_ARM)
    return "arm";
#elif defined(__riscv)
    return "riscv";
#elif defined(__wasm__)
    return "wasm";
#elif defined(__powerpc64__)
    return "ppc64";
#else
    return "unknown";
#endif
}

/* Compiler name and version, with no spaces (it goes in the summary). */
static void dc_compiler(char *buf, size_t len) {
#if defined(__clang__)
    snprintf(buf, len, "clang-%d.%d.%d", __clang_major__, __clang_minor__, __clang_patchlevel__);
#elif defined(_MSC_VER)
    snprintf(buf, len, "msvc-%d", (int)_MSC_FULL_VER);
#elif defined(__GNUC__)
    snprintf(buf, len, "gcc-%d.%d.%d", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
#else
    snprintf(buf, len, "unknown");
#endif
}

/* ---- checks ----------------------------------------------------------- */

#define MAX_GOLDEN 32
#define NAME_LEN 256
#define PATH_LEN 1024

typedef struct {
    char name[NAME_LEN];
    char path[PATH_LEN];
    unsigned long long want; /* committed digest; 0 = none (own replay) */
    int has_want;
} dc_case;

/* Replay format and decision-math version from the file header. */
static void dc_header(const char *path, unsigned *format, unsigned *math) {
    unsigned char h[16];
    FILE *f = fopen(path, "rb");
    *format = 0;
    *math = 0;
    if (!f) return;
    if (fread(h, 1, sizeof h, f) == sizeof h) {
        *format = (unsigned)h[8] | (unsigned)h[9] << 8 | (unsigned)h[10] << 16 |
                  (unsigned)h[11] << 24;
        *math = *format >= 2 ? ((unsigned)h[12] | (unsigned)h[13] << 8 |
                                (unsigned)h[14] << 16 | (unsigned)h[15] << 24)
                             : 1u;
    }
    fclose(f);
}

/* 1 pass, 0 mismatch, -1 could not run. */
static int dc_run(const dc_case *c, const char *section) {
    EktReplayReport rep;
    uint64_t got = 0;
    unsigned fmt = 0, math = 0;
    EktStatus s;
    memset(&rep, 0, sizeof rep);
    dc_header(c->path, &fmt, &math);
    s = ekt_replay_digest_file(c->path, &rep, &got);
    if (s != EKT_STATUS_OK) {
        char msg[512];
        ekt_last_error_message(msg, sizeof msg);
        printf("  %-28s ERROR  %s: %s\n", c->name, ekt_status_str((int32_t)s), msg);
        return -1;
    }
    {
        int same_as_recording = rep.mismatched_records == 0;
        int same_as_golden = !c->has_want || (unsigned long long)got == c->want;
        int ok = same_as_recording && same_as_golden;
        printf("  %-28s %s  fmt %u math %u  %3u records %6u rows  digest 0x%016llx", c->name,
               ok ? "PASS" : "FAIL", fmt, math, rep.records, rep.rows, (unsigned long long)got);
        if (!c->has_want) printf("  (own replay)");
        printf("\n");
        if (!same_as_recording) {
            if (rep.first_mismatch_row == UINT32_MAX)
                printf("    %s: record %u: the call's report differs from the recording "
                       "(%u of %u records differ)\n",
                       section, rep.first_mismatch_record, rep.mismatched_records, rep.records);
            else
                printf("    %s: record %u row %u decided differently from the recording "
                       "(%u of %u records differ)\n",
                       section, rep.first_mismatch_record, rep.first_mismatch_row,
                       rep.mismatched_records, rep.records);
        }
        if (!same_as_golden)
            printf("    %s: digest 0x%016llx, the committed digest is 0x%016llx\n", section,
                   (unsigned long long)got, c->want);
        return ok;
    }
}

static int dc_load_digests(const char *dir, dc_case *cases, int max) {
    char path[PATH_LEN], line[1024];
    FILE *f;
    int n = 0;
    snprintf(path, sizeof path, "%s/digests.txt", dir);
    f = fopen(path, "r");
    if (!f) {
        printf("setup: cannot open %s (pass --golden DIR, or run from the repository root or a release archive's top folder)\n",
               path);
        return -1;
    }
    while (fgets(line, sizeof line, f)) {
        char name[NAME_LEN], hex[64];
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\r' || *p == '\0') continue;
        if (sscanf(p, "%255s %63s", name, hex) != 2) {
            printf("setup: %s: cannot read line: %s", path, line);
            fclose(f);
            return -1;
        }
        if (n == max) break;
        snprintf(cases[n].name, NAME_LEN, "%s", name);
        snprintf(cases[n].path, PATH_LEN, "%s/%s", dir, name);
        cases[n].want = strtoull(hex, NULL, 16);
        cases[n].has_want = 1;
        n++;
    }
    fclose(f);
    if (n == 0) printf("setup: %s lists no replay\n", path);
    return n;
}

static int dc_section(const dc_case *cases, int n, const char *section, int *setup_error) {
    int pass = 0, i;
    for (i = 0; i < n; i++) {
        int r = dc_run(&cases[i], section);
        if (r < 0) *setup_error = 1;
        if (r > 0) pass++;
    }
    return pass;
}

#if DC_HAVE_FTZ
/* The FTZ probe: one decision that hinges on a subnormal. A points curve
 * with breakpoints at 1.2e-38 and 1.6e-38 (both normal) reads a feature of
 * 1.5e-38; its distance from the first breakpoint, 3e-39, is subnormal.
 * With IEEE defaults the curve reads 0.75 and `act` wins; a thread that
 * flushes subnormals reads 0 and `wait` wins, unless the engine puts the
 * default modes in place for its decisions (the float-mode guard).
 * Writes the chosen action id and score bits; returns 0 on success. */
static const char DC_PROBE_BRAIN[] =
    "brain_version = 1\nschema_version = 1\nmin_format = 8\n"
    "confidence_threshold = 0.0\nsafe_action = wait\nsurvive_action = wait\n"
    "features = tiny\naction wait\n  bias 1.0\n"
    "action act\n  feature tiny 10.0 curve points 1.2e-38:0 1.6e-38:1\n";

static int dc_probe(const EktBrain *brain, EktThinker *th, uint32_t *action, uint32_t *bits) {
    EktNpcCandidates c;
    EktDecision d;
    EktThinkReport rep;
    volatile float tiny_in = 1.5e-38f;
    float tiny = tiny_in;
    EktTensorView view;
    memset(&c, 0, sizeof c);
    memset(&rep, 0, sizeof rep);
    c.npc_id = 1;
    c.last_verb_id = EKT_NO_ID;
    c.prev_verb_id = EKT_NO_ID;
    c.legal_count = 2;
    c.legal_verbs[0] = 0;
    c.legal_verbs[1] = 1;
    d.verb_id = d.action_id = d.target_id = d.waypoint_id = EKT_NO_ID;
    d.score = 0.0f;
    view.data = &tiny;
    view.len = 1;
    if (ekt_thinker_think_cpu(th, brain, 1, NULL, view, 1, &c, 1, &d, NULL, 0, &rep) !=
        EKT_STATUS_OK)
        return -1;
    *action = d.action_id;
    memcpy(bits, &d.score, sizeof *bits);
    return 0;
}
#endif

int main(int argc, char **argv) {
    static dc_case cases[MAX_GOLDEN + MAX_GOLDEN];
    const char *dir = getenv("EKT_GOLDEN_DIR");
    int ftz_wanted = 1, n_golden, n, i, setup_error = 0;
    int pass_default, pass_ftz = 0, ftz_ran = 0;
    char compiler[64], ftz_summary[96];
    const char *ftz_skip = NULL;
    const char *result;
    int status;
    char *own[MAX_GOLDEN];
    int n_own = 0, strict_ftz = 0;
    const char *probe = "skip";

    if (!dir || !*dir) {
        /* A release archive ships the golden battles in golden/; the
           repository keeps them with the tests. */
        FILE *shipped = fopen("golden/digests.txt", "rb");
        dir = shipped ? "golden" : "crates/ekit-core/tests/golden";
        if (shipped) fclose(shipped);
    }
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--golden") == 0 && i + 1 < argc) {
            dir = argv[++i];
        } else if (strcmp(argv[i], "--replay") == 0 && i + 1 < argc) {
            if (n_own < MAX_GOLDEN) own[n_own++] = argv[++i];
            else i++;
        } else if (strcmp(argv[i], "--no-ftz") == 0) {
            ftz_wanted = 0;
        } else if (strcmp(argv[i], "--strict-ftz") == 0) {
            strict_ftz = 1;
        } else {
            printf("usage: %s [--golden DIR] [--replay FILE]... [--no-ftz] [--strict-ftz]\n",
                   argv[0]);
            return 3;
        }
    }

    dc_compiler(compiler, sizeof compiler);
    {
        unsigned one = 1;
        unsigned char little = *(unsigned char *)&one;
        printf("Ekit desync check (C kit)\n");
        printf("  platform  os=%s arch=%s compiler=%s pointer=%u-bit %s-endian\n", dc_os(),
               dc_arch(), compiler, (unsigned)(sizeof(void *) * 8), little ? "little" : "big");
        printf("  library   ekt ABI %u (header %u)\n", ekt_abi_version(), (unsigned)EKT_ABI_VERSION);
        printf("  golden    %s\n", dir);
    }
    if (ekt_abi_version() != EKT_ABI_VERSION) {
        printf("setup: the library's ABI (%u) is not this header's (%u)\n", ekt_abi_version(),
               (unsigned)EKT_ABI_VERSION);
        return 3;
    }

    n_golden = dc_load_digests(dir, cases, MAX_GOLDEN);
    if (n_golden <= 0) {
        printf("EKIT-DESYNC v1 result=ERROR reason=no-golden-digests os=%s arch=%s compiler=%s "
               "abi=%u kit=c\n",
               dc_os(), dc_arch(), compiler, ekt_abi_version());
        return 3;
    }
    n = n_golden;
    for (i = 0; i < n_own; i++) {
        const char *slash = own[i];
        const char *s;
        for (s = own[i]; *s; s++)
            if (*s == '/' || *s == '\\') slash = s + 1;
        snprintf(cases[n].name, NAME_LEN, "%s", slash);
        snprintf(cases[n].path, PATH_LEN, "%s", own[i]);
        cases[n].want = 0;
        cases[n].has_want = 0;
        n++;
    }

    printf("\n[1] default float modes\n");
    pass_default = dc_section(cases, n, "default", &setup_error);

#if DC_HAVE_FTZ
    if (!ftz_wanted) {
        ftz_skip = "disabled";
    } else {
        dc_fpmode saved = dc_get_mode();
        dc_set_mode(dc_flush_mode(saved));
        printf("\n[2] flush-to-zero (%s)\n", DC_FTZ);
        if (!dc_subnormals_flush()) {
            dc_set_mode(saved);
            printf("  the mode was set, but subnormals still survive a multiply: skipped\n");
            ftz_skip = "not-effective";
        } else {
            EktBrain *pb = NULL;
            EktThinker *pt = NULL;
            uint32_t a0 = 0, b0 = 0, a1 = 0, b1 = 0;
            printf("  subnormals flush on this thread: yes\n");
            ftz_ran = 1;
            pass_ftz = dc_section(cases, n, "flush-to-zero", &setup_error);
            /* The probe: decide it with the default modes, then flushing. */
            dc_set_mode(saved);
            if (ekt_brain_load((const uint8_t *)DC_PROBE_BRAIN, sizeof DC_PROBE_BRAIN - 1, &pb) ==
                    EKT_STATUS_OK &&
                ekt_thinker_create(pb, 1, 0, 1, &pt) == EKT_STATUS_OK &&
                dc_probe(pb, pt, &a0, &b0) == 0) {
                int r;
                dc_set_mode(dc_flush_mode(saved));
                r = dc_probe(pb, pt, &a1, &b1);
                dc_set_mode(saved);
                if (r != 0) {
                    probe = "error";
                } else if (a0 == a1 && b0 == b1) {
                    probe = "guarded";
                    printf("  probe (a decision that hinges on a subnormal): same with and without "
                           "flush-to-zero: the engine guards its float modes\n");
                } else {
                    probe = "sensitive";
                    printf("  probe (a decision that hinges on a subnormal): DIFFERENT with "
                           "flush-to-zero (action %u -> %u, score bits 0x%08x -> 0x%08x)\n"
                           "    this engine build follows the host thread's FTZ/DAZ: decide on a "
                           "thread with the default float modes, or the same modes on every "
                           "machine\n",
                           a0, a1, b0, b1);
                }
            } else {
                probe = "error";
                printf("  probe: could not run\n");
            }
            ekt_thinker_destroy(pt);
            ekt_brain_destroy(pb);
        }
    }
#else
    ftz_skip = ftz_wanted ? "unsupported" : "disabled";
#endif
    if (ftz_skip && strcmp(ftz_skip, "disabled") != 0)
        printf("\n[2] flush-to-zero: SKIP (%s on this compiler and CPU)\n",
               strcmp(ftz_skip, "unsupported") == 0 ? "no way to set the mode"
                                                    : "the mode had no effect");
    else if (ftz_skip)
        printf("\n[2] flush-to-zero: SKIP (--no-ftz)\n");

    if (ftz_ran)
        snprintf(ftz_summary, sizeof ftz_summary, "%s:%d/%d", pass_ftz == n ? "PASS" : "FAIL",
                 pass_ftz, n);
    else
        snprintf(ftz_summary, sizeof ftz_summary, "SKIP:%s", ftz_skip ? ftz_skip : "unsupported");

    if (setup_error) {
        result = "ERROR";
        status = 3;
    } else if (pass_default != n) {
        result = "FAIL";
        status = 1;
    } else if (ftz_ran && (pass_ftz != n || (strict_ftz && strcmp(probe, "guarded") != 0))) {
        result = "FAIL-FTZ";
        status = 2;
    } else {
        result = "PASS";
        status = 0;
    }

    printf("\n");
    if (status == 0)
        printf("PASS: this machine re-decided every golden battle to the committed bits%s.\n",
               ftz_ran ? ", with and without flush-to-zero" : "");
    if (status == 0 && strcmp(probe, "sensitive") == 0)
        printf("NOTE: the FTZ probe shows this engine build follows the host thread's flush "
               "modes. The golden battles do not touch subnormals, but your game's data could: "
               "decide on a thread with the default float modes, or use an engine build with "
               "the float-mode guard (then the probe says 'guarded').\n");
    if (status == 1)
        printf("FAIL: this machine decides differently from the committed golden battles. "
               "Please send this whole output (docs/desync-check.md).\n");
    else if (status == 2)
        printf("FAIL-FTZ: decisions are exact with the default float modes, but change when "
               "the thread flushes subnormals to zero. Engine builds without the float-mode "
               "guard are sensitive to the host's FTZ/DAZ; decide on a thread with the default "
               "modes, or use a build with the guard. Please send this output.\n");
    else if (status == 3)
        printf("ERROR: the check could not run; see the messages above.\n");
    printf("EKIT-DESYNC v1 result=%s default=%d/%d ftz=%s probe=%s os=%s arch=%s compiler=%s "
           "abi=%u kit=c\n",
           result, pass_default, n, ftz_summary, probe, dc_os(), dc_arch(), compiler,
           ekt_abi_version());
    return status;
}
