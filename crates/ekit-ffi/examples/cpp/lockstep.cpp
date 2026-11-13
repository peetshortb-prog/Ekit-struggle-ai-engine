/* Lockstep with the 1.0 core from C++17: two peers step the same
 * 5,000-unit battle from the same player inputs, hash their whole state
 * every tick, and compare. A clean run ends with identical digests. With
 * `--inject T`, peer B receives one player's command for tick T with one
 * bit flipped (an input bug, a corrupted packet); the program reports the
 * first tick whose digests differ and the first unit that differs on it.
 *
 * Uses ekt_core.h only (no experimental call), the C++ standard library and
 * nothing else. Unit state is integers (centimetres, hit points); the rows
 * go to ekt_think as Q16.16 integers (EKT_INPUT_Q16_16), so the game makes
 * no float for the observations. Target features are floats made from
 * integers by one IEEE operation each (exact on every conforming compiler:
 * do not build with -ffast-math or /fp:fast).
 *
 * From the release archive, in its top folder (Linux; macOS: without
 * -ldl; Windows with MinGW-w64: lib/ekt.dll.lib in place of
 * lib/libekt.a and the -l libraries, and lib/ekt.dll copied beside
 * the program; MSVC: docs/quickstart.md):
 *   c++ -std=c++17 -O2 -Wall -Wextra -Werror -I include examples/cpp/lockstep.cpp \
 *      lib/libekt.a -lpthread -ldl -lm -o lockstep
 *   ./lockstep
 *   ./lockstep --inject 120
 *
 * Build, from the repository root (Linux, gcc or clang; `cargo build
 * --release -p ekit-ffi` first, or use target/debug for a debug library):
 *   g++ -std=c++17 -O2 -Wall -Wextra -Werror -I crates/ekit-ffi/include \
 *       crates/ekit-ffi/examples/cpp/lockstep.cpp target/release/libekt.a \
 *       -lpthread -ldl -lm -o target/ekt_lockstep_cpp
 *   (clang++: the same line with clang++; macOS: drop -ldl)
 * Windows, MSVC (Developer Command Prompt):
 *   cl /std:c++17 /EHsc /O2 /W4 /WX /I crates\ekit-ffi\include ^
 *      crates\ekit-ffi\examples\cpp\lockstep.cpp target\release\ekt.dll.lib ^
 *      /Fe:target\ekt_lockstep_cpp.exe
 *   (needs target\release\ekt.dll beside the program or on PATH)
 * Windows, MinGW g++: link the DLL itself, not the MSVC static library:
 *   g++ -std=c++17 -O2 -I crates/ekit-ffi/include \
 *       crates/ekit-ffi/examples/cpp/lockstep.cpp target/release/ekt.dll \
 *       -o target/ekt_lockstep_cpp.exe
 *
 * Run:
 *   ./target/ekt_lockstep_cpp                       clean run: digests equal
 *   ./target/ekt_lockstep_cpp --inject 120          one bit flipped at tick 120
 * Options: --units N (5000) --ticks N (200) --inject T --bit B (30: the
 * stance bit; 0 is the lowest bit of the rally x) --player P (0)
 * --brain FILE --adapter FILE (examples/sample_role.*).
 * Exit status: 0 when the run's claim held (clean: no divergence; inject:
 * a divergence found, at or after T), 1 when it did not, 2 bad arguments.
 * The last line starts with "ok:" on success.
 *
 * The per-tick times it prints are this machine's, under its current load,
 * with the library build it was linked to (a debug library is many times
 * slower). They are a measurement, not a promise.
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ekt_core.h"

#if defined(EKT_H)
#error "lockstep.cpp must build against ekt_core.h only"
#endif

namespace {

constexpr int32_t kMap = 20000;     // map side, centimetres
constexpr int32_t kCell = 1500;     // grid cell = the fire range
constexpr int32_t kGrid = (kMap + kCell - 1) / kCell + 1;
constexpr uint32_t kPlayers = 8;    // units belong to player i % kPlayers
constexpr int kTargets = 4;         // nearest enemies nominated per unit
constexpr uint32_t kFields = 5;     // health, rounds, cover_m, danger, objective
constexpr std::array<std::array<int32_t, 2>, 6> kCover = {{
    {5000, 4000}, {5000, 16000}, {10000, 10000},
    {15000, 4000}, {15000, 16000}, {10000, 2000},
}};

struct Failure {
    std::string what;
};

void check(EktStatus s, const char *what) {
    if (s != EKT_STATUS_OK) {
        char msg[512];
        ekt_last_error_message(msg, sizeof msg);
        throw Failure{std::string(what) + " failed: " + ekt_status_str(static_cast<int32_t>(s)) +
                      ": " + msg};
    }
}

uint64_t splitmix(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// A player's command word for a tick: bits 0-14 rally x, 15-29 rally y
// (both modulo the map), bit 30 stance. Changes every 9 to 25 ticks.
uint32_t script(uint32_t player, uint32_t tick) {
    uint32_t period = 9 + static_cast<uint32_t>(splitmix(player) % 17);
    uint64_t r = splitmix((uint64_t{player} << 32) | (tick / period));
    return static_cast<uint32_t>(r & 0x7fffffffu);
}

struct Command {
    int32_t rally_x, rally_y;
    uint32_t stance;
};

Command decode(uint32_t w) {
    return {static_cast<int32_t>(w & 0x7fffu) % kMap,
            static_cast<int32_t>((w >> 15) & 0x7fffu) % kMap, (w >> 30) & 1u};
}

struct Unit {
    int32_t x, y, hp, ammo, cool, dead_for;
    uint32_t last_verb, prev_verb, verb_age;
};

int team(size_t i) { return static_cast<int>(i % kPlayers % 2); }

Unit spawn(size_t i) {
    Unit u{};
    u.x = team(i) == 0 ? 1000 : kMap - 1000;
    u.y = 500 + static_cast<int32_t>((i * 97) % (kMap - 1000));
    u.hp = 100;
    u.ammo = 10;
    u.last_verb = EKT_NO_ID;
    u.prev_verb = EKT_NO_ID;
    return u;
}

int64_t dist2(int32_t ax, int32_t ay, int32_t bx, int32_t by) {
    int64_t dx = int64_t{bx} - ax, dy = int64_t{by} - ay;
    return dx * dx + dy * dy;
}

// Integer square root (floor) without floating point.
int64_t isqrt(int64_t v) {
    if (v <= 0) return 0;
    int64_t x = 0, bit = int64_t{1} << 62;
    while (bit > v) bit >>= 2;
    while (bit != 0) {
        if (v >= x + bit) {
            v -= x + bit;
            x = (x >> 1) + bit;
        } else {
            x >>= 1;
        }
        bit >>= 2;
    }
    return x;
}

void step_toward(Unit &u, int32_t tx, int32_t ty, int32_t speed) {
    int64_t dx = int64_t{tx} - u.x, dy = int64_t{ty} - u.y;
    int64_t len = isqrt(dx * dx + dy * dy);
    if (len == 0) return;
    int64_t s = std::min<int64_t>(speed, len);
    u.x = static_cast<int32_t>(std::clamp<int64_t>(u.x + dx * s / len, 0, kMap));
    u.y = static_cast<int32_t>(std::clamp<int64_t>(u.y + dy * s / len, 0, kMap));
}

std::array<int32_t, 2> nearest_cover(int32_t x, int32_t y) {
    auto best = kCover[0];
    for (const auto &c : kCover)
        if (dist2(x, y, c[0], c[1]) < dist2(x, y, best[0], best[1])) best = c;
    return best;
}

// FNV-1a over 32-bit words: the game's own state hash.
struct Fnv {
    uint64_t h = 0xcbf29ce484222325ull;
    void word(uint32_t w) {
        for (int k = 0; k < 4; ++k) {
            h ^= (w >> (8 * k)) & 0xffu;
            h *= 0x100000001b3ull;
        }
    }
    void i32(int32_t v) { word(static_cast<uint32_t>(v)); }
};

// Brain, adapter and verb ids: loaded once, read-only, shared by both peers.
struct Shared {
    EktBrain *brain = nullptr;
    EktAdapter *adapter = nullptr;
    uint32_t hold = 0, advance = 0, flank = 0, flee = 0;
};

// One peer: the game's state, Ekit's state (life table, decisions) and the
// per-tick scratch (rows, candidates), all sized once.
class Peer {
  public:
    Peer(const Shared &s, size_t n)
        : s_(s), units_(n), rows_(n * kFields), npcs_(n), decisions_(n), residents_(n),
          damage_(n), cell_start_(kGrid * kGrid + 1), cell_units_(n) {
        check(ekt_thinker_create(s.brain, static_cast<uint32_t>(n), 0, 1, &thinker_),
              "ekt_thinker_create");
        check(ekt_life_create(static_cast<uint32_t>(n), &life_), "ekt_life_create");
        for (size_t i = 0; i < n; ++i) {
            units_[i] = spawn(i);
            residents_[i] = static_cast<uint32_t>(i);
            decisions_[i] = EktDecision{EKT_NO_ID, EKT_NO_ID, EKT_NO_ID, EKT_NO_ID, 0.0f};
        }
    }
    Peer(const Peer &) = delete;
    Peer &operator=(const Peer &) = delete;
    ~Peer() {
        ekt_life_destroy(life_);
        ekt_thinker_destroy(thinker_);
    }

    // Simulate tick `tick` with every player's command word; return the
    // tick's digest. `think_ns` gets the ekt_think call's time.
    uint64_t step(uint32_t tick, const std::array<uint32_t, kPlayers> &words, int64_t &think_ns) {
        const size_t n = units_.size();
        std::array<Command, kPlayers> cmd;
        for (uint32_t p = 0; p < kPlayers; ++p) cmd[p] = decode(words[p]);
        build_grid();

        // 1. Rows (Q16.16) and candidates, from the world as it is.
        for (size_t i = 0; i < n; ++i) {
            const Unit &u = units_[i];
            EktNpcCandidates &c = npcs_[i];
            std::memset(&c, 0, sizeof c);
            c.npc_id = static_cast<uint32_t>(i);
            c.last_verb_id = u.last_verb;
            c.prev_verb_id = u.prev_verb;
            c.verb_age_pulses = u.verb_age;
            int32_t *row = &rows_[i * kFields];
            std::fill(row, row + kFields, 0);
            if (u.dead_for > 0) continue; // legal_count 0: keeps its last decision
            const Command &o = cmd[i % kPlayers];
            std::array<std::pair<int64_t, uint32_t>, kTargets> best;
            int found = 0;
            uint32_t danger = 0;
            nearest_enemies(i, best, found, danger);
            for (int t = 0; t < found; ++t) {
                uint32_t j = best[t].second;
                c.target_ids[t] = j;
                c.target_mask |= 1u << t;
                float *tf = &c.target_features[t * EKT_MAX_TARGET_FEATURES];
                tf[0] = static_cast<float>(isqrt(best[t].first)) / 1000.0f;
                tf[1] = static_cast<float>(units_[j].hp) / 100.0f;
            }
            auto cv = nearest_cover(u.x, u.y);
            int64_t cover_cm = isqrt(dist2(u.x, u.y, cv[0], cv[1]));
            int64_t rally_cm = std::min<int64_t>(isqrt(dist2(u.x, u.y, o.rally_x, o.rally_y)), kMap);
            row[0] = u.hp * 65536;
            row[1] = u.ammo * 65536;
            row[2] = static_cast<int32_t>(cover_cm * 65536 / 100); // metres
            row[3] = static_cast<int32_t>(int64_t{danger} * 65536 / 5);
            row[4] = static_cast<int32_t>(65536 - rally_cm * 65536 / kMap);
            uint32_t legal = 0;
            c.legal_verbs[legal++] = s_.hold;
            c.legal_verbs[legal++] = s_.flee;
            c.legal_verbs[legal++] = s_.advance; // no enemy near: march to the rally point
            if (found > 0 && u.ammo > 0) c.legal_verbs[legal++] = s_.flank;
            c.legal_count = legal;
            c.interrupt = u.hp < 35 ? 1u : 0u;
            c.style_id = o.stance;
        }

        // 2. Ekit decides every unit: same bits on every machine.
        EktThinkArgs a;
        std::memset(&a, 0, sizeof a);
        a.struct_size = static_cast<uint32_t>(sizeof a);
        a.batch_rows = static_cast<uint32_t>(n);
        a.brain = s_.brain;
        a.adapter = s_.adapter;
        a.row_stride = kFields;
        a.input_format = EKT_INPUT_Q16_16;
        a.fixed_inputs = rows_.data();
        a.fixed_input_len = rows_.size();
        a.npcs = npcs_.data();
        a.out_decisions = decisions_.data();
        a.state_version = tick;
        a.life = life_;
        a.residents = residents_.data();
        a.pulse = tick;
        auto t0 = std::chrono::steady_clock::now();
        check(ekt_think(thinker_, &a), "ekt_think");
        think_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now() - t0)
                       .count();

        // 3. Apply the decisions: integer movement and fire, in unit order.
        std::fill(damage_.begin(), damage_.end(), 0);
        for (size_t i = 0; i < n; ++i) {
            if (units_[i].dead_for > 0) continue;
            const EktDecision &d = decisions_[i];
            const Command &o = cmd[i % kPlayers];
            int64_t target = -1;
            if (d.target_id != EKT_NO_ID && d.target_id < n && units_[d.target_id].dead_for == 0)
                target = d.target_id;
            int32_t tx = target >= 0 ? units_[target].x : o.rally_x;
            int32_t ty = target >= 0 ? units_[target].y : o.rally_y;
            Unit &u = units_[i];
            bool fire = false;
            if (d.action_id == s_.hold) {
                auto cv = nearest_cover(u.x, u.y);
                step_toward(u, cv[0], cv[1], 60);
                if (dist2(u.x, u.y, cv[0], cv[1]) < 300 * 300 && tick % 3 == 0) {
                    u.ammo = std::min(u.ammo + 1, 10);
                    u.hp = std::min(u.hp + 2, 100);
                }
            } else if (d.action_id == s_.advance) {
                if (dist2(u.x, u.y, tx, ty) > 1200 * 1200) step_toward(u, tx, ty, 80);
                fire = true;
            } else if (d.action_id == s_.flank) {
                int32_t side = i % 2 == 0 ? 1 : -1;
                step_toward(u, tx - side * (ty - u.y) / 2, ty + side * (tx - u.x) / 2, 80);
                fire = true;
            } else if (d.action_id == s_.flee) {
                step_toward(u, tx, ty, -100);
                if (dist2(u.x, u.y, tx, ty) > 3000 * 3000 && tick % 2 == 0)
                    u.hp = std::min(u.hp + 1, 100);
            }
            if (fire && u.cool == 0 && u.ammo > 0 && target >= 0 &&
                dist2(u.x, u.y, units_[target].x, units_[target].y) <= int64_t{kCell} * kCell) {
                damage_[target] += 7 + static_cast<int32_t>(i % 3);
                u.ammo -= 1;
                u.cool = 3;
            }
            u.cool = std::max(u.cool - 1, 0);
            if (d.action_id != EKT_NO_ID && d.action_id != u.last_verb) {
                u.prev_verb = u.last_verb;
                u.last_verb = d.action_id;
                u.verb_age = 0;
            } else if (u.verb_age < UINT32_MAX) {
                u.verb_age += 1;
            }
        }

        // 4. Damage, deaths, respawns (a respawned unit's goals are reset).
        for (size_t i = 0; i < n; ++i) {
            Unit &u = units_[i];
            if (u.dead_for > 0) {
                if (--u.dead_for == 0) {
                    u = spawn(i);
                    check(ekt_life_clear(life_, static_cast<uint32_t>(i)), "ekt_life_clear");
                }
                continue;
            }
            u.hp -= damage_[i];
            if (u.hp <= 0) {
                u.hp = 0;
                u.dead_for = 40;
                ++kills_;
            }
        }

        // 5. The digest: the game's state, then the decisions and the life
        // table through the core hashes.
        Fnv f;
        f.word(tick);
        for (uint32_t w : words) f.word(w);
        for (const Unit &u : units_) {
            f.i32(u.x), f.i32(u.y), f.i32(u.hp), f.i32(u.ammo), f.i32(u.cool), f.i32(u.dead_for);
            f.word(u.last_verb), f.word(u.prev_verb), f.word(u.verb_age);
        }
        uint64_t h = 0;
        check(ekt_decisions_hash(decisions_.data(), static_cast<uint32_t>(n), f.h, &h),
              "ekt_decisions_hash");
        check(ekt_life_hash(life_, h, &h), "ekt_life_hash");
        return h;
    }

    const std::vector<Unit> &units() const { return units_; }
    uint64_t kills() const { return kills_; }
    const std::vector<EktDecision> &decisions() const { return decisions_; }

  private:
    // Living units into grid cells, each cell in unit order (counting sort:
    // the same layout on every machine, no hash map).
    void build_grid() {
        std::fill(cell_start_.begin(), cell_start_.end(), 0u);
        for (const Unit &u : units_)
            if (u.dead_for == 0) ++cell_start_[cell_of(u) + 1];
        for (size_t c = 1; c < cell_start_.size(); ++c) cell_start_[c] += cell_start_[c - 1];
        std::vector<uint32_t> &fill = cell_fill_;
        fill.assign(cell_start_.begin(), cell_start_.end() - 1);
        for (size_t i = 0; i < units_.size(); ++i)
            if (units_[i].dead_for == 0) cell_units_[fill[cell_of(units_[i])]++] = static_cast<uint32_t>(i);
    }

    static size_t cell_of(const Unit &u) {
        return static_cast<size_t>(u.y / kCell) * kGrid + static_cast<size_t>(u.x / kCell);
    }

    // The kTargets nearest living enemies in the 3x3 cells around unit `i`,
    // ordered by (distance, unit): unique keys, the same set everywhere.
    // `danger` counts the enemies within fire range.
    void nearest_enemies(size_t i, std::array<std::pair<int64_t, uint32_t>, kTargets> &best,
                         int &found, uint32_t &danger) const {
        const Unit &u = units_[i];
        const int32_t cx = u.x / kCell, cy = u.y / kCell;
        for (int32_t gy = std::max(cy - 1, 0); gy <= std::min(cy + 1, kGrid - 1); ++gy) {
            for (int32_t gx = std::max(cx - 1, 0); gx <= std::min(cx + 1, kGrid - 1); ++gx) {
                size_t c = static_cast<size_t>(gy) * kGrid + static_cast<size_t>(gx);
                for (uint32_t k = cell_start_[c]; k < cell_start_[c + 1]; ++k) {
                    uint32_t j = cell_units_[k];
                    if (team(j) == team(i)) continue;
                    std::pair<int64_t, uint32_t> key{dist2(u.x, u.y, units_[j].x, units_[j].y), j};
                    if (key.first <= int64_t{kCell} * kCell) ++danger;
                    if (found < kTargets) {
                        best[found++] = key;
                    } else if (key < best[kTargets - 1]) {
                        best[kTargets - 1] = key;
                    } else {
                        continue;
                    }
                    for (int m = found - 1; m > 0 && best[m] < best[m - 1]; --m)
                        std::swap(best[m], best[m - 1]);
                }
            }
        }
    }

    const Shared &s_;
    EktThinker *thinker_ = nullptr;
    EktLife *life_ = nullptr;
    std::vector<Unit> units_;
    std::vector<int32_t> rows_;
    std::vector<EktNpcCandidates> npcs_;
    std::vector<EktDecision> decisions_;
    std::vector<uint32_t> residents_;
    std::vector<int32_t> damage_;
    std::vector<uint32_t> cell_start_, cell_units_, cell_fill_;
    uint64_t kills_ = 0;
};

const char *verb_name(const Shared &s, uint32_t v) {
    if (v == s.hold) return "hold_cover";
    if (v == s.advance) return "advance";
    if (v == s.flank) return "flank";
    if (v == s.flee) return "flee";
    return "none";
}

void print_unit(const Shared &s, const char *peer, const Unit &u, const EktDecision &d) {
    uint32_t bits;
    std::memcpy(&bits, &d.score, sizeof bits);
    std::printf("    peer %s: pos (%d, %d) hp %d ammo %d; decided %s target %d score %.6f (bits 0x%08x)\n",
                peer, u.x, u.y, u.hp, u.ammo, verb_name(s, d.action_id),
                d.target_id == EKT_NO_ID ? -1 : static_cast<int>(d.target_id),
                static_cast<double>(d.score), bits);
}

double percentile_ms(std::vector<int64_t> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t k = static_cast<size_t>(q * static_cast<double>(v.size() - 1));
    return static_cast<double>(v[k]) / 1e6;
}

int run(int argc, char **argv) {
    size_t units = 5000;
    uint32_t ticks = 200, bit = 30, player = 0;
    int64_t inject = -1;
    const char *brain_path = "examples/sample_role.brain";
    const char *adapter_path = "examples/sample_role.adapter";
    for (int k = 1; k < argc; ++k) {
        std::string a = argv[k];
        const char *v = k + 1 < argc ? argv[k + 1] : nullptr;
        if (v == nullptr) {
            std::fprintf(stderr, "%s needs a value\n", a.c_str());
            return 2;
        }
        ++k;
        if (a == "--units") units = std::strtoul(v, nullptr, 10);
        else if (a == "--ticks") ticks = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        else if (a == "--inject") inject = std::strtoll(v, nullptr, 10);
        else if (a == "--bit") bit = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        else if (a == "--player") player = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        else if (a == "--brain") brain_path = v;
        else if (a == "--adapter") adapter_path = v;
        else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (units == 0 || ticks == 0 || bit > 30 || player >= kPlayers ||
        (inject >= 0 && inject >= int64_t{ticks})) {
        std::fprintf(stderr, "need --units >= 1, --ticks >= 1, --bit 0..30, --player 0..%u, "
                             "--inject below --ticks\n", kPlayers - 1);
        return 2;
    }
    if (ekt_abi_version() != EKT_ABI_VERSION) {
        std::fprintf(stderr, "ABI mismatch: header %u, library %u\n", EKT_ABI_VERSION,
                     ekt_abi_version());
        return 1;
    }

    Shared s;
    check(ekt_brain_load_file(brain_path, &s.brain), "ekt_brain_load_file");
    check(ekt_adapter_load_file(adapter_path, s.brain, &s.adapter), "ekt_adapter_load_file");
    check(ekt_brain_verb_id(s.brain, "hold_cover", &s.hold), "verb hold_cover");
    check(ekt_brain_verb_id(s.brain, "advance", &s.advance), "verb advance");
    check(ekt_brain_verb_id(s.brain, "flank", &s.flank), "verb flank");
    check(ekt_brain_verb_id(s.brain, "flee", &s.flee), "verb flee");

    int rc = 1;
    {
        Peer pa(s, units), pb(s, units);
        std::vector<int64_t> think_ns, tick_ns;
        uint64_t chain_a = 0, chain_b = 0;
        int64_t diverged = -1;
        for (uint32_t t = 0; t < ticks && diverged < 0; ++t) {
            std::array<uint32_t, kPlayers> wa, wb;
            for (uint32_t p = 0; p < kPlayers; ++p) wa[p] = wb[p] = script(p, t);
            if (int64_t{t} == inject) wb[player] ^= 1u << bit; // the injected one-bit difference
            int64_t ta = 0, tb = 0;
            auto t0 = std::chrono::steady_clock::now();
            uint64_t ha = pa.step(t, wa, ta);
            tick_ns.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count());
            uint64_t hb = pb.step(t, wb, tb);
            think_ns.push_back(ta);
            think_ns.push_back(tb);
            chain_a = splitmix(chain_a ^ ha);
            chain_b = splitmix(chain_b ^ hb);
            if (ha != hb) {
                diverged = t;
                std::printf("DESYNC at tick %u: peer A digest %016" PRIx64 ", peer B digest %016" PRIx64 "\n",
                            t, ha, hb);
                size_t differing = 0, first = units;
                for (size_t i = 0; i < units; ++i) {
                    const Unit &a = pa.units()[i], &b = pb.units()[i];
                    const EktDecision &da = pa.decisions()[i], &db = pb.decisions()[i];
                    bool same = std::memcmp(&a, &b, sizeof a) == 0 &&
                                std::memcmp(&da, &db, sizeof da) == 0;
                    if (!same) {
                        ++differing;
                        if (first == units) first = i;
                    }
                }
                if (first < units) {
                    std::printf("  first differing unit: %zu (player %zu, team %d); %zu of %zu units differ\n",
                                first, first % kPlayers, team(first), differing, units);
                    print_unit(s, "A", pa.units()[first], pa.decisions()[first]);
                    print_unit(s, "B", pb.units()[first], pb.decisions()[first]);
                } else {
                    std::printf("  no unit differs: the difference is in the inputs or the life table\n");
                }
                if (inject >= 0)
                    std::printf("  injected: player %u's command for tick %" PRId64 ", bit %u\n", player,
                                inject, bit);
            }
        }
        uint32_t ran = static_cast<uint32_t>(tick_ns.size());
        {
            // What the battle did (peer A): not a check, a sanity line.
            size_t alive = 0, verbs[4] = {0, 0, 0, 0};
            for (size_t i = 0; i < units; ++i) {
                if (pa.units()[i].dead_for != 0) continue;
                ++alive;
                uint32_t v = pa.decisions()[i].action_id;
                verbs[v == s.hold ? 0 : v == s.advance ? 1 : v == s.flank ? 2 : 3] += v != EKT_NO_ID;
            }
            std::printf("after %u ticks: %zu alive, %" PRIu64 " deaths so far; hold_cover %zu, advance %zu, "
                        "flank %zu, flee %zu\n",
                        ran, alive, pa.kills(), verbs[0], verbs[1], verbs[2], verbs[3]);
        }
        std::printf("%zu units, %u ticks, 2 peers: per tick (one peer, whole step) median %.3f ms, "
                    "p99 %.3f ms; ekt_think median %.3f ms, p99 %.3f ms\n",
                    units, ran, percentile_ms(tick_ns, 0.5), percentile_ms(tick_ns, 0.99),
                    percentile_ms(think_ns, 0.5), percentile_ms(think_ns, 0.99));
        std::printf("  (measured on this machine under its current load, with the library it was "
                    "linked to; not a promise)\n");
        if (inject < 0) {
            std::printf("digests: peer A %016" PRIx64 ", peer B %016" PRIx64 " (%s)\n", chain_a, chain_b,
                        chain_a == chain_b ? "identical" : "DIFFERENT");
            if (diverged < 0 && chain_a == chain_b) {
                std::printf("ok: lockstep, %zu units x %u ticks, every tick's digest identical on both peers\n",
                            units, ran);
                rc = 0;
            }
        } else if (diverged >= inject) {
            std::printf("ok: the one-bit input difference at tick %" PRId64 " was found at tick %" PRId64 "\n",
                        inject, diverged);
            rc = 0;
        } else {
            std::printf("FAIL: injected at tick %" PRId64 ", %s\n", inject,
                        diverged < 0 ? "no divergence found" : "diverged before the injection");
        }
    }
    ekt_adapter_destroy(s.adapter);
    ekt_brain_destroy(s.brain);
    return rc;
}

} // namespace

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const Failure &f) {
        std::fprintf(stderr, "%s\n", f.what.c_str());
        return 1;
    }
}
