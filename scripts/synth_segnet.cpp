// synth_segnet.cpp — Exact SAT Synthesizer, Formal B(N, L) Verifier, and AVX2 Benchmark
// for Alignment-Invariant Ragged / Varlen Segmented Comparator Networks SegNet(N, L).
//
// Build (into /tmp/ws2_segnet/ only — never leave binaries in sortforge/):
//   g++ -O3 -march=native -std=c++20 -I third_party/cadical/src
//       scripts/synth_segnet.cpp third_party/cadical/build/libcadical.a
//       -o /tmp/ws2_segnet/synth_segnet
//
// Supported modes:
//   --mode xor   : Pure single-mask Warp-XOR (shfl.sync.bfly, arbitrary masks 1..N-1)
//   --mode ce    : Standard 2-input compare-exchange (unconstrained or --period P)
//   --mode dpx   : Hopper/Blackwell DPX 3-input (vmin3/vmax3/vmed3) + 2-CE
//   --mode verify: Verify an existing JSON record on 100% of B(N,L) + 100k random ragged trials
//   --mode bench : Live AVX2 benchmark of SegNet vs Bitonic(N) vs branchy std::sort

#include "cadical.hpp"

#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

// ============================================================================
// Constants & Bit Helpers
// ============================================================================

constexpr int CONST_TRUE  =  1000000001;
constexpr int CONST_FALSE = -1000000001;

inline uint64_t mask_n(int N) {
    return (N == 64) ? ~0ULL : ((1ULL << N) - 1ULL);
}

inline uint64_t sorted_mask(int N, int ones) {
    if (ones <= 0) return 0ULL;
    if (ones >= N) return mask_n(N);
    return ((1ULL << ones) - 1ULL) << (N - ones);
}

inline int popcnt64(uint64_t x) {
    return __builtin_popcountll(x);
}

inline int ctz64(uint64_t x) {
    return __builtin_ctzll(x);
}

inline int clz64(uint64_t x) {
    return __builtin_clzll(x);
}

// IEEE-754 float -> order-preserving uint32_t (standard radix-sort bijection)
inline uint32_t float_to_sortable_u32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t mask = (u & 0x80000000U) ? 0xFFFFFFFFU : 0x80000000U;
    return u ^ mask;
}

inline float sortable_u32_to_float(uint32_t u) {
    uint32_t mask = (u & 0x80000000U) ? 0x80000000U : 0xFFFFFFFFU;
    u ^= mask;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ============================================================================
// Network Representation
// ============================================================================

struct Gate {
    int arity = 2; // 2 or 3
    int a = 0, b = 0, c = 0; // sorted wire indices: a < b (< c)
};

struct SegNetwork {
    std::string name;
    std::string family; // "xor", "ce", "dpx"
    int N = 32;
    int L = 8;
    int K = 0; // 0 = full SegSort, >0 = ordered SegTopK
    int period = 0;
    std::vector<int> xor_masks; // non-empty for family == "xor"
    std::vector<std::vector<Gate>> layers;

    int depth() const { return (int)layers.size(); }

    int count_ce2() const {
        int cnt = 0;
        for (const auto &lay : layers)
            for (const auto &g : lay)
                if (g.arity == 2) ++cnt;
        return cnt;
    }

    int count_dpx3() const {
        int cnt = 0;
        for (const auto &lay : layers)
            for (const auto &g : lay)
                if (g.arity == 3) ++cnt;
        return cnt;
    }

    int total_gates() const { return count_ce2() + count_dpx3(); }

    bool check_disjoint_and_ordered() const {
        for (const auto &lay : layers) {
            uint64_t used = 0;
            for (const auto &g : lay) {
                if (g.arity == 2) {
                    if (!(0 <= g.a && g.a < g.b && g.b < N)) return false;
                    uint64_t m = (1ULL << g.a) | (1ULL << g.b);
                    if (used & m) return false;
                    used |= m;
                } else if (g.arity == 3) {
                    if (!(0 <= g.a && g.a < g.b && g.b < g.c && g.c < N)) return false;
                    uint64_t m = (1ULL << g.a) | (1ULL << g.b) | (1ULL << g.c);
                    if (used & m) return false;
                    used |= m;
                } else {
                    return false;
                }
            }
        }
        return true;
    }

    template <typename T>
    void eval_array(T *v) const {
        for (const auto &lay : layers) {
            for (const auto &g : lay) {
                if (g.arity == 2) {
                    T x = v[g.a], y = v[g.b];
                    v[g.a] = (x < y) ? x : y;
                    v[g.b] = (x < y) ? y : x;
                } else {
                    T x = v[g.a], y = v[g.b], z = v[g.c];
                    if (x > y) std::swap(x, y);
                    if (y > z) std::swap(y, z);
                    if (x > y) std::swap(x, y);
                    v[g.a] = x;
                    v[g.b] = y;
                    v[g.c] = z;
                }
            }
        }
    }
};

SegNetwork xor_masks_to_net(int N, int L, int K, const std::vector<int> &masks) {
    SegNetwork net;
    net.family = "xor";
    net.N = N;
    net.L = L;
    net.K = K;
    net.xor_masks = masks;
    net.layers.resize(masks.size());
    for (size_t d = 0; d < masks.size(); ++d) {
        int m = masks[d];
        for (int i = 0; i < N; ++i) {
            int j = i ^ m;
            if (i < j && j < N) {
                net.layers[d].push_back(Gate{2, i, j, 0});
            }
        }
    }
    return net;
}

// ============================================================================
// Exact B(N, L) State Bank (Bit-Sliced 64-way Parallel)
// ============================================================================

struct StateInfo {
    uint64_t vec = 0;
    int a = 0;      // first 1 index
    int c = 0;      // 1 + last 0 index (so active window is [a, c), length c - a <= L)
    int w_core = 0; // popcount of vec in [a, c)
    uint64_t req_ones_mask = 0; // bits that MUST be 1 after net (for SegTopK / SegSort)
};

StateInfo analyze_unsorted(int N, int K, uint64_t v) {
    StateInfo s;
    s.vec = v;
    s.a = ctz64(v);
    uint64_t zeros = (~v) & mask_n(N);
    int last0 = 63 - clz64(zeros);
    s.c = last0 + 1;
    uint64_t win_mask = ((s.c == 64 ? ~0ULL : ((1ULL << s.c) - 1ULL)) ^ ((1ULL << s.a) - 1ULL));
    s.w_core = popcnt64(v & win_mask);
    int need = (K == 0) ? s.w_core : std::min(K, s.w_core);
    // Bits [c - need .. c - 1] must all be 1
    uint64_t m = ((1ULL << need) - 1ULL) << (s.c - need);
    s.req_ones_mask = m;
    return s;
}

struct BitSliceBatch {
    uint64_t w[64];         // bit-sliced input wires
    uint64_t req_ones[64];  // for SegTopK: lane j must be 1 where bit t of req_ones[j] is 1
    uint64_t raw[64];       // original 64 states for counterexample extraction
    int count = 0;
};

struct BandwidthBank {
    int N = 32;
    int L = 8;
    int K = 0; // 0 = SegSort, >0 = ordered SegTopK
    uint64_t total_states = 0;
    uint64_t unsorted_states = 0;
    std::vector<BitSliceBatch> batches;

    void build(int n, int l, int k) {
        N = n;
        L = l;
        K = k;
        total_states = 0;
        unsorted_states = 0;
        batches.clear();

        // Exact enumeration matching Lean 4 theorem card_bandwidthL_exact:
        // |B(N, L)| = (N - L + 2) * 2^(L - 1)
        const uint64_t full = mask_n(N);
        std::vector<uint64_t> cur;
        cur.reserve(64);

        auto flush_batch = [&]() {
            if (cur.empty()) return;
            BitSliceBatch b{};
            b.count = (int)cur.size();
            for (int t = 0; t < b.count; ++t) {
                uint64_t v = cur[t];
                b.raw[t] = v;
                for (int i = 0; i < N; ++i) {
                    if ((v >> i) & 1ULL) b.w[i] |= (1ULL << t);
                }
                if (K > 0) {
                    StateInfo si = analyze_unsorted(N, K, v);
                    for (int i = 0; i < N; ++i) {
                        if ((si.req_ones_mask >> i) & 1ULL) b.req_ones[i] |= (1ULL << t);
                    }
                }
            }
            batches.push_back(b);
            cur.clear();
        };

        // 1. All-false vector (always sorted)
        total_states += 1;

        // 2. Vectors with first 1 at index a in 0..N-1
        for (int a = 0; a < N; ++a) {
            int m = std::min(L - 1, N - 1 - a);
            uint64_t suffix = (a + L < N) ? ((full >> (a + L)) << (a + L)) : 0ULL;
            uint64_t lim = 1ULL << m;
            for (uint64_t w = 0; w < lim; ++w) {
                uint64_t v = (1ULL << a) | (w << (a + 1)) | suffix;
                total_states += 1;
                if (v != sorted_mask(N, popcnt64(v))) {
                    unsorted_states += 1;
                    cur.push_back(v);
                    if (cur.size() == 64) flush_batch();
                }
            }
        }
        flush_batch();

        uint64_t expected = uint64_t(N - L + 2) * (1ULL << (L - 1));
        if (total_states != expected) {
            std::cerr << "FATAL: state count mismatch! got " << total_states
                      << " expected " << expected << "\n";
            std::exit(2);
        }
    }

    // Verify network on 100% of B(N, L). Returns failing states (up to max_ce, diverse across window offsets).
    uint64_t verify(const SegNetwork &net, std::vector<uint64_t> &counterexamples, int max_ce = 16) const {
        counterexamples.clear();
        uint64_t fail_total = 0;
        std::vector<uint64_t> by_offset(N, 0);
        std::vector<uint64_t> extra;

        uint64_t w[64];
        for (const auto &batch : batches) {
            std::memcpy(w, batch.w, sizeof(uint64_t) * N);
            for (const auto &lay : net.layers) {
                for (const auto &g : lay) {
                    if (g.arity == 2) {
                        uint64_t a = w[g.a], b = w[g.b];
                        w[g.a] = a & b;
                        w[g.b] = a | b;
                    } else {
                        uint64_t a = w[g.a], b = w[g.b], c = w[g.c];
                        w[g.a] = a & b & c;
                        w[g.b] = (a & b) | (a & c) | (b & c);
                        w[g.c] = a | b | c;
                    }
                }
            }
            uint64_t fail = 0;
            if (K == 0) {
                for (int i = 0; i + 1 < N; ++i) {
                    fail |= (w[i] & ~w[i + 1]);
                }
            } else {
                for (int i = 0; i < N; ++i) {
                    fail |= (batch.req_ones[i] & ~w[i]);
                }
            }
            if (batch.count < 64) fail &= ((1ULL << batch.count) - 1ULL);
            if (fail) {
                fail_total += popcnt64(fail);
                while (fail) {
                    int t = ctz64(fail);
                    fail &= (fail - 1);
                    uint64_t v = batch.raw[t];
                    int off = ctz64(v);
                    if (by_offset[off] == 0) {
                        by_offset[off] = v;
                    } else if ((int)extra.size() < max_ce) {
                        extra.push_back(v);
                    }
                }
            }
        }
        // Gather diverse counterexamples spread across window offsets first
        for (int off = 0; off < N && (int)counterexamples.size() < max_ce; ++off) {
            if (by_offset[off] != 0) counterexamples.push_back(by_offset[off]);
        }
        for (uint64_t v : extra) {
            if ((int)counterexamples.size() >= max_ce) break;
            counterexamples.push_back(v);
        }
        return fail_total;
    }
};

// ============================================================================
// Independent 100,000-Trial Random Ragged (seg_id, fp32_key) Stress Verifier
// ============================================================================

bool verify_random_ragged(const SegNetwork &net, int trials = 100000) {
    if (!net.check_disjoint_and_ordered()) {
        std::cerr << "FAIL: network layers are not wire-disjoint or ordered!\n";
        return false;
    }
    const int N = net.N;
    const int L = net.L;
    const int K = net.K;
    std::mt19937_64 rng(0x5E67E7123456789ULL ^ (uint64_t(N) << 16) ^ (uint64_t(L) << 8) ^ K);
    std::uniform_real_distribution<float> fdist(-1e6f, 1e6f);

    uint64_t packed[64];
    uint64_t ref[64];
    int seg_starts[64], seg_lens[64];

    for (int t = 0; t < trials; ++t) {
        int nseg = 0;
        int pos = 0;
        int mode = t % 4;
        uint32_t seg_id = (uint32_t)(rng() % 5);
        while (pos < N) {
            int max_len = std::min(L, N - pos);
            int len = 1;
            if (mode == 0) {
                // Uniform ragged 1..L
                len = 1 + (int)(rng() % max_len);
            } else if (mode == 1) {
                // Unaligned full-length L blocks (random prefix shift)
                len = (pos == 0) ? (1 + (int)(rng() % max_len)) : max_len;
            } else if (mode == 2) {
                // Skewed LLM-like (short + long segments)
                len = (rng() & 1) ? max_len : (1 + (int)(rng() % std::min(3, max_len)));
            } else {
                // Adversarial tight boundaries (length 2..L)
                len = (max_len >= 2) ? (2 + (int)(rng() % (max_len - 1))) : 1;
            }
            seg_starts[nseg] = pos;
            seg_lens[nseg] = len;
            ++nseg;

            for (int r = 0; r < len; ++r) {
                float val;
                if ((t & 15) == 0) {
                    // Frequent ties + negative zero + extreme values
                    static const float edge_vals[] = {-1e30f, -1.0f, -0.0f, 0.0f, 1.0f, 42.5f, 1e30f};
                    val = edge_vals[rng() % 7];
                } else {
                    val = fdist(rng);
                }
                uint64_t key = (uint64_t(seg_id) << 32) | uint64_t(float_to_sortable_u32(val));
                packed[pos + r] = key;
                ref[pos + r] = key;
            }
            seg_id += 1 + (uint32_t)(rng() % 3); // strictly monotone (non-consecutive OK too!)
            pos += len;
        }

        net.eval_array(packed);
        for (int s = 0; s < nseg; ++s) {
            int st = seg_starts[s];
            int ln = seg_lens[s];
            std::sort(ref + st, ref + st + ln);
            if (K == 0) {
                for (int r = 0; r < ln; ++r) {
                    if (packed[st + r] != ref[st + r]) {
                        std::cerr << "FAIL random ragged trial " << t << " seg " << s
                                  << " [" << st << "," << st + ln << ") idx " << r << "\n";
                        return false;
                    }
                }
            } else {
                int top = std::min(K, ln);
                for (int r = ln - top; r < ln; ++r) {
                    if (packed[st + r] != ref[st + r]) {
                        std::cerr << "FAIL random ragged SegTop" << K << " trial " << t
                                  << " seg [" << st << "," << st + ln << ") idx " << r << "\n";
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

// ============================================================================
// SAT Helpers (CaDiCaL Incremental + Timeout Terminator)
// ============================================================================

struct TimeTerminator : public CaDiCaL::Terminator {
    std::chrono::steady_clock::time_point deadline;
    bool timed_out = false;
    explicit TimeTerminator(double secs)
        : deadline(std::chrono::steady_clock::now() +
                   std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                       std::chrono::duration<double>(secs))) {}
    bool terminate() override {
        if (std::chrono::steady_clock::now() >= deadline) {
            timed_out = true;
            return true;
        }
        return false;
    }
};

struct SatBuilder {
    CaDiCaL::Solver solver;
    int next_var = 1;

    int new_var() { return next_var++; }

    // Add clause with CONST_TRUE / CONST_FALSE folding
    void add_clause(std::initializer_list<int> lits) {
        int buf[16];
        int n = 0;
        for (int lit : lits) {
            if (lit == CONST_TRUE) return;
            if (lit == CONST_FALSE) continue;
            buf[n++] = lit;
        }
        for (int i = 0; i < n; ++i) solver.add(buf[i]);
        solver.add(0);
    }

    void add_clause_vec(const std::vector<int> &lits) {
        for (int lit : lits) {
            if (lit == CONST_TRUE) return;
        }
        for (int lit : lits) {
            if (lit == CONST_FALSE) continue;
            solver.add(lit);
        }
        solver.add(0);
    }

    // At-most-one (pairwise if <= 8, Sinz sequential counter otherwise)
    void add_amo(const std::vector<int> &xs) {
        int m = (int)xs.size();
        if (m <= 1) return;
        if (m <= 8) {
            for (int i = 0; i < m; ++i)
                for (int j = i + 1; j < m; ++j)
                    add_clause({-xs[i], -xs[j]});
        } else {
            std::vector<int> s(m - 1);
            for (int i = 0; i < m - 1; ++i) s[i] = new_var();
            add_clause({-xs[0], s[0]});
            for (int i = 1; i < m - 1; ++i) {
                add_clause({-xs[i], s[i]});
                add_clause({-s[i - 1], s[i]});
                add_clause({-xs[i], -s[i - 1]});
            }
            add_clause({-xs[m - 1], -s[m - 2]});
        }
    }

    // Implied equivalence: sel -> (out <-> a)
    void add_imp_eq(int sel, int out, int a) {
        if (out == a) return;
        add_clause({-sel, -out, a});
        add_clause({-sel, out, -a});
    }

    // Implied min2: sel -> (out <-> a & b)
    void add_imp_and2(int sel, int out, int a, int b) {
        add_clause({-sel, -out, a});
        add_clause({-sel, -out, b});
        add_clause({-sel, out, -a, -b});
    }

    // Implied max2: sel -> (out <-> a | b)
    void add_imp_or2(int sel, int out, int a, int b) {
        add_clause({-sel, out, -a});
        add_clause({-sel, out, -b});
        add_clause({-sel, -out, a, b});
    }

    // Implied min3: sel -> (out <-> a & b & c)
    void add_imp_and3(int sel, int out, int a, int b, int c) {
        add_clause({-sel, -out, a});
        add_clause({-sel, -out, b});
        add_clause({-sel, -out, c});
        add_clause({-sel, out, -a, -b, -c});
    }

    // Implied max3: sel -> (out <-> a | b | c)
    void add_imp_or3(int sel, int out, int a, int b, int c) {
        add_clause({-sel, out, -a});
        add_clause({-sel, out, -b});
        add_clause({-sel, out, -c});
        add_clause({-sel, -out, a, b, c});
    }

    // Implied med3: sel -> (out <-> majority(a, b, c))
    void add_imp_med3(int sel, int out, int a, int b, int c) {
        add_clause({-sel, out, -a, -b});
        add_clause({-sel, out, -a, -c});
        add_clause({-sel, out, -b, -c});
        add_clause({-sel, -out, a, b});
        add_clause({-sel, -out, a, c});
        add_clause({-sel, -out, b, c});
    }
};

// Smart sparse seed counterexamples: keeps initial CNF compact for rapid CEGAR convergence
std::vector<uint64_t> build_seed_states(int N, int L, int period = 0) {
    std::vector<uint64_t> seeds;
    const uint64_t full = mask_n(N);
    auto push_unique = [&](uint64_t v) {
        if (v == sorted_mask(N, popcnt64(v))) return;
        for (uint64_t x : seeds)
            if (x == v) return;
        seeds.push_back(v);
    };

    int step = (period > 0) ? 1 : std::max(1, L / 2);
    int max_a = (period > 0) ? std::min(N - L, period) : (N - L);

    // 1. Key window offsets (single-1-to-end, single-0-to-start, half-reversed, alternating)
    for (int a = 0; a <= max_a; a += step) {
        uint64_t suf = (a + L < N) ? ((full >> (a + L)) << (a + L)) : 0ULL;
        push_unique((1ULL << a) | suf);
        uint64_t w_most1 = ((1ULL << (L - 1)) - 1ULL) << a;
        push_unique(w_most1 | suf);
        int h = L / 2;
        uint64_t w_half = ((1ULL << h) - 1ULL) << a;
        push_unique(w_half | suf);
        uint64_t w_alt = 0;
        for (int r = 0; r < L; r += 2) w_alt |= (1ULL << (a + r));
        push_unique(w_alt | suf);
    }
    // Always include rightmost boundary window [N - L, N)
    if (N >= L) {
        int a = N - L;
        push_unique(1ULL << a);
        push_unique(((1ULL << (L - 1)) - 1ULL) << a);
        push_unique(((1ULL << (L / 2)) - 1ULL) << a);
    }
    // Include power-of-2 boundary adjacent inversions (for XOR Mersenne boundaries)
    for (int r = 1; (1 << r) <= N; ++r) {
        int k = (1 << (r - 1)) - 1;
        uint64_t suf = (k + 2 < N) ? ((full >> (k + 2)) << (k + 2)) : 0ULL;
        push_unique((1ULL << k) | suf);
    }
    return seeds;
}

// ============================================================================
// Mode 1: Pure Single-Mask Warp-XOR (shfl.sync.bfly) CEGAR SAT Synthesizer
// ============================================================================

enum class SynthStatus { SAT, UNSAT, TIMEOUT };

struct SynthResult {
    SynthStatus status = SynthStatus::TIMEOUT;
    SegNetwork net;
    int cegar_iters = 0;
    int total_ce = 0;
    double elapsed_sec = 0.0;
};

int min_xor_span(int N, int m) {
    int best = N;
    for (int i = 0; i < N; ++i) {
        int j = i ^ m;
        if (i < j && j < N) best = std::min(best, j - i);
    }
    return best;
}

SynthResult synthesize_xor(const BandwidthBank &bank, int D, double timeout_sec) {
    auto t0 = std::chrono::steady_clock::now();
    const int N = bank.N;
    const int L = bank.L;
    const int K = bank.K;

    // Active masks: those with at least one pair of span < L
    std::vector<int> masks;
    for (int m = 1; m < N; ++m) {
        if (min_xor_span(N, m) < L) masks.push_back(m);
    }
    const int M = (int)masks.size();

    SatBuilder sat;
    // x[d][mi]: layer d chooses masks[mi]
    std::vector<std::vector<int>> x(D, std::vector<int>(M));
    for (int d = 0; d < D; ++d) {
        for (int mi = 0; mi < M; ++mi) x[d][mi] = sat.new_var();
        sat.add_clause_vec(x[d]); // at least one mask
        sat.add_amo(x[d]);        // at most one mask
    }
    // No identical consecutive masks (idempotence)
    for (int d = 0; d + 1 < D; ++d) {
        for (int mi = 0; mi < M; ++mi) {
            sat.add_clause({-x[d][mi], -x[d + 1][mi]});
        }
    }
    // Proven Mersenne mask lower bound (when K == 0 and L >= 2):
    // every mask 2^r - 1 <= N - 1 MUST appear in at least one layer!
    if (K == 0 && L >= 2) {
        for (int r = 1; (1 << r) <= N; ++r) {
            int req_m = (1 << r) - 1;
            int mi = -1;
            for (int idx = 0; idx < M; ++idx)
                if (masks[idx] == req_m) mi = idx;
            if (mi < 0) {
                SynthResult res;
                res.status = SynthStatus::UNSAT;
                return res;
            }
            std::vector<int> cl;
            for (int d = 0; d < D; ++d) cl.push_back(x[d][mi]);
            sat.add_clause_vec(cl);
        }
    }

    auto add_state_constraints = [&](uint64_t v) {
        StateInfo si = analyze_unsorted(N, K, v);
        int a = si.a, c = si.c, W = c - a;
        std::vector<std::vector<int>> w(D + 1, std::vector<int>(W));
        for (int i = 0; i < W; ++i) {
            w[0][i] = ((v >> (a + i)) & 1ULL) ? CONST_TRUE : CONST_FALSE;
        }
        for (int d = 1; d <= D; ++d) {
            for (int i = 0; i < W; ++i) w[d][i] = sat.new_var();
        }
        // Final layer constraints
        if (K == 0) {
            for (int i = 0; i < W; ++i) {
                int target_bit = (i >= W - si.w_core) ? 1 : 0;
                sat.add_clause({target_bit ? w[D][i] : -w[D][i]});
            }
        } else {
            for (int i = 0; i < W; ++i) {
                if ((si.req_ones_mask >> (a + i)) & 1ULL) {
                    sat.add_clause({w[D][i]});
                }
            }
        }
        // Layer transition clauses
        for (int d = 0; d < D; ++d) {
            for (int mi = 0; mi < M; ++mi) {
                int m = masks[mi];
                int sel = x[d][mi];
                for (int i = 0; i < W; ++i) {
                    int wire = a + i;
                    int partner = wire ^ m;
                    if (partner < a || partner >= c) {
                        // Partner is constant 0 (if < a < wire) or constant 1 (if wire < c <= partner)
                        // In both cases standard-form comparator leaves `wire` unchanged!
                        sat.add_imp_eq(sel, w[d + 1][i], w[d][i]);
                    } else if (wire < partner) {
                        int j = partner - a;
                        sat.add_imp_and2(sel, w[d + 1][i], w[d][i], w[d][j]);
                        sat.add_imp_or2(sel, w[d + 1][j], w[d][i], w[d][j]);
                    }
                }
            }
        }
    };

    SynthResult res;
    auto seeds = build_seed_states(N, L);
    for (uint64_t v : seeds) {
        add_state_constraints(v);
        ++res.total_ce;
    }

    while (true) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double rem = timeout_sec - elapsed;
        if (rem <= 0.05) {
            res.status = SynthStatus::TIMEOUT;
            res.elapsed_sec = elapsed;
            return res;
        }
        TimeTerminator term(rem);
        sat.solver.connect_terminator(&term);
        int rv = sat.solver.solve();
        sat.solver.disconnect_terminator();
        ++res.cegar_iters;

        if (rv == 20) {
            res.status = SynthStatus::UNSAT;
            res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
        if (rv != 10 || term.timed_out) {
            res.status = SynthStatus::TIMEOUT;
            res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }

        // Extract candidate mask sequence
        std::vector<int> cand_masks(D, 1);
        for (int d = 0; d < D; ++d) {
            for (int mi = 0; mi < M; ++mi) {
                if (sat.solver.val(x[d][mi]) > 0) {
                    cand_masks[d] = masks[mi];
                    break;
                }
            }
        }
        SegNetwork cand = xor_masks_to_net(N, L, K, cand_masks);
        std::vector<uint64_t> ces;
        uint64_t fails = bank.verify(cand, ces, 12);
        if (fails == 0) {
            res.status = SynthStatus::SAT;
            res.net = std::move(cand);
            res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
        for (uint64_t v : ces) {
            add_state_constraints(v);
            ++res.total_ce;
        }
    }
}

// ============================================================================
// Mode 2 & 3: General 2-CE & DPX 3-Input CEGAR SAT Synthesizer
// ============================================================================

struct CandGate {
    int arity = 2; // 2 or 3
    int a = 0, b = 0, c = 0;
    int var_idx = 0; // shared across shifts if period > 0
};

SynthResult synthesize_general(const BandwidthBank &bank, int D, bool allow_dpx3,
                               int period, int max_dpx_span, double timeout_sec,
                               bool sym_first_layer = false) {
    auto t0 = std::chrono::steady_clock::now();
    const int N = bank.N;
    const int L = bank.L;
    const int K = bank.K;

    // Build candidate gate template list & wire incidence lists
    // If period == 0: every valid gate has its own variable.
    // If period > 0: gates are grouped by template (a % period, b - a, [c - a]).
    std::vector<CandGate> gates;
    int num_gate_vars = 0;

    if (period == 0) {
        // 2-CE gates with span < L
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < std::min(N, i + L); ++j) {
                gates.push_back(CandGate{2, i, j, 0, num_gate_vars++});
            }
        }
        if (allow_dpx3) {
            for (int i = 0; i < N; ++i) {
                for (int j = i + 1; j < std::min(N, i + L); ++j) {
                    int k_lim = std::min(N, j + L);
                    if (max_dpx_span > 0) k_lim = std::min(k_lim, i + max_dpx_span + 1);
                    for (int k = j + 1; k < k_lim; ++k) {
                        gates.push_back(CandGate{3, i, j, k, num_gate_vars++});
                    }
                }
            }
        }
    } else {
        // Shift-periodic templates of period P
        // 2-CE templates: (u in 0..P-1, d1 in 1..L-1) such that u and (u + d1) % P are distinct!
        for (int u = 0; u < period; ++u) {
            for (int d1 = 1; d1 < L; ++d1) {
                if (d1 % period == 0) continue; // would collide with its own shift!
                int vid = num_gate_vars++;
                for (int base = u; base + d1 < N; base += period) {
                    gates.push_back(CandGate{2, base, base + d1, 0, vid});
                }
            }
        }
        if (allow_dpx3) {
            for (int u = 0; u < period; ++u) {
                for (int d1 = 1; d1 < L; ++d1) {
                    if (d1 % period == 0) continue;
                    for (int d2 = 1; d2 < L; ++d2) {
                        if (d2 % period == 0 || (d1 + d2) % period == 0) continue;
                        if (max_dpx_span > 0 && d1 + d2 > max_dpx_span) continue;
                        int vid = num_gate_vars++;
                        for (int base = u; base + d1 + d2 < N; base += period) {
                            gates.push_back(CandGate{3, base, base + d1, base + d1 + d2, vid});
                        }
                    }
                }
            }
        }
    }

    // Wire -> list of gate indices touching wire
    std::vector<std::vector<int>> wire_gates(N);
    for (int gi = 0; gi < (int)gates.size(); ++gi) {
        const auto &g = gates[gi];
        wire_gates[g.a].push_back(gi);
        wire_gates[g.b].push_back(gi);
        if (g.arity == 3) wire_gates[g.c].push_back(gi);
    }

    SatBuilder sat;
    // gvar[d][vid]: SAT var for gate template vid at layer d
    std::vector<std::vector<int>> gvar(D, std::vector<int>(num_gate_vars));
    // idle[d][wire]: SAT var true iff no gate touches `wire` at layer d
    std::vector<std::vector<int>> idle(D, std::vector<int>(N));

    for (int d = 0; d < D; ++d) {
        for (int v = 0; v < num_gate_vars; ++v) gvar[d][v] = sat.new_var();
        for (int i = 0; i < N; ++i) idle[d][i] = sat.new_var();

        // Disjointness + idle definition per wire
        for (int i = 0; i < N; ++i) {
            std::vector<int> inc_vars;
            inc_vars.reserve(wire_gates[i].size());
            for (int gi : wire_gates[i]) {
                int sv = gvar[d][gates[gi].var_idx];
                inc_vars.push_back(sv);
            }
            // Deduplicate (should already be unique by period collision filter)
            std::sort(inc_vars.begin(), inc_vars.end());
            inc_vars.erase(std::unique(inc_vars.begin(), inc_vars.end()), inc_vars.end());

            // At most one gate touches wire i
            sat.add_amo(inc_vars);

            // idle[d][i] <-> AND_{sv in inc_vars} (~sv)
            std::vector<int> cl;
            cl.reserve(inc_vars.size() + 1);
            cl.push_back(idle[d][i]);
            for (int sv : inc_vars) {
                sat.add_clause({-idle[d][i], -sv});
                cl.push_back(sv);
            }
            sat.add_clause_vec(cl);
        }
    }

    // Optional symmetry breaking on layer 0 (only used for synthesis, NEVER for UNSAT proofs unless sound!)
    // Note: for unconstrained UNSAT proofs, sym_first_layer MUST be false!
    (void)sym_first_layer;

    // Necessary condition for 2-CE SegSort (K == 0, L >= 2, !allow_dpx3):
    // Every adjacent pair (k, k+1) MUST appear in at least one layer (proven in Lean 4!).
    if (!allow_dpx3 && K == 0 && L >= 2) {
        for (int k = 0; k + 1 < N; ++k) {
            std::vector<int> cl;
            for (int gi : wire_gates[k]) {
                if (gates[gi].arity == 2 && gates[gi].a == k && gates[gi].b == k + 1) {
                    for (int d = 0; d < D; ++d) cl.push_back(gvar[d][gates[gi].var_idx]);
                }
            }
            if (cl.empty()) {
                SynthResult res;
                res.status = SynthStatus::UNSAT;
                return res;
            }
            sat.add_clause_vec(cl);
        }
    }

    auto add_state_constraints = [&](uint64_t v) {
        StateInfo si = analyze_unsorted(N, K, v);
        int a = si.a, c = si.c, W = c - a;
        std::vector<std::vector<int>> w(D + 1, std::vector<int>(W));
        for (int i = 0; i < W; ++i) {
            w[0][i] = ((v >> (a + i)) & 1ULL) ? CONST_TRUE : CONST_FALSE;
        }
        for (int d = 1; d <= D; ++d) {
            for (int i = 0; i < W; ++i) w[d][i] = sat.new_var();
        }
        auto get_lit = [&](int d, int wire) -> int {
            if (wire < a) return CONST_FALSE;
            if (wire >= c) return CONST_TRUE;
            return w[d][wire - a];
        };

        if (K == 0) {
            for (int i = 0; i < W; ++i) {
                int target_bit = (i >= W - si.w_core) ? 1 : 0;
                sat.add_clause({target_bit ? w[D][i] : -w[D][i]});
            }
        } else {
            for (int i = 0; i < W; ++i) {
                if ((si.req_ones_mask >> (a + i)) & 1ULL) {
                    sat.add_clause({w[D][i]});
                }
            }
        }

        // Collect all unique gates touching any wire in [a, c)
        std::vector<int> active_gates;
        for (int wire = a; wire < c; ++wire) {
            for (int gi : wire_gates[wire]) active_gates.push_back(gi);
        }
        std::sort(active_gates.begin(), active_gates.end());
        active_gates.erase(std::unique(active_gates.begin(), active_gates.end()), active_gates.end());

        for (int d = 0; d < D; ++d) {
            // Idle propagation for wires inside [a, c)
            for (int i = 0; i < W; ++i) {
                sat.add_imp_eq(idle[d][a + i], w[d + 1][i], w[d][i]);
            }
            // Active gate transitions
            for (int gi : active_gates) {
                const auto &g = gates[gi];
                int sel = gvar[d][g.var_idx];
                if (g.arity == 2) {
                    int la = get_lit(d, g.a);
                    int lb = get_lit(d, g.b);
                    if (g.a >= a && g.a < c) sat.add_imp_and2(sel, w[d + 1][g.a - a], la, lb);
                    if (g.b >= a && g.b < c) sat.add_imp_or2(sel, w[d + 1][g.b - a], la, lb);
                } else {
                    int la = get_lit(d, g.a);
                    int lb = get_lit(d, g.b);
                    int lc = get_lit(d, g.c);
                    if (g.a >= a && g.a < c) sat.add_imp_and3(sel, w[d + 1][g.a - a], la, lb, lc);
                    if (g.b >= a && g.b < c) sat.add_imp_med3(sel, w[d + 1][g.b - a], la, lb, lc);
                    if (g.c >= a && g.c < c) sat.add_imp_or3(sel, w[d + 1][g.c - a], la, lb, lc);
                }
            }
        }
    };

    SynthResult res;
    auto seeds = build_seed_states(N, L, period);
    for (uint64_t v : seeds) {
        add_state_constraints(v);
        ++res.total_ce;
    }

    while (true) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double rem = timeout_sec - elapsed;
        if (rem <= 0.05) {
            res.status = SynthStatus::TIMEOUT;
            res.elapsed_sec = elapsed;
            return res;
        }
        TimeTerminator term(rem);
        sat.solver.connect_terminator(&term);
        int rv = sat.solver.solve();
        sat.solver.disconnect_terminator();
        ++res.cegar_iters;

        if (rv == 20) {
            res.status = SynthStatus::UNSAT;
            res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
        if (rv != 10 || term.timed_out) {
            res.status = SynthStatus::TIMEOUT;
            res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }

        // Extract candidate network
        SegNetwork cand;
        cand.family = allow_dpx3 ? "dpx" : "ce";
        cand.N = N;
        cand.L = L;
        cand.K = K;
        cand.period = period;
        cand.layers.resize(D);
        for (int d = 0; d < D; ++d) {
            for (const auto &g : gates) {
                if (sat.solver.val(gvar[d][g.var_idx]) > 0) {
                    cand.layers[d].push_back(Gate{g.arity, g.a, g.b, g.c});
                }
            }
        }

        std::vector<uint64_t> ces;
        uint64_t fails = bank.verify(cand, ces, 12);
        if (fails == 0) {
            // Prune any redundant gates that don't affect B(N, L) correctness!
            for (int d = 0; d < D; ++d) {
                for (int gi = (int)cand.layers[d].size() - 1; gi >= 0; --gi) {
                    Gate saved = cand.layers[d][gi];
                    cand.layers[d].erase(cand.layers[d].begin() + gi);
                    std::vector<uint64_t> tmp;
                    if (bank.verify(cand, tmp, 1) != 0) {
                        cand.layers[d].insert(cand.layers[d].begin() + gi, saved);
                    }
                }
            }
            res.status = SynthStatus::SAT;
            res.net = std::move(cand);
            res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
        for (uint64_t v : ces) {
            add_state_constraints(v);
            ++res.total_ce;
        }
    }
}

// ============================================================================
// Mode 1b: Turbo Exact Bit-Sliced Local Search for Pure Warp-XOR (shfl.sync.bfly)
// ============================================================================

struct XorMaskPairs {
    int mask = 0;
    std::vector<std::pair<int, int>> pairs;
};

uint64_t eval_xor_failures_fast(const BandwidthBank &bank,
                                const std::vector<XorMaskPairs> &pool,
                                const std::vector<int> &seq,
                                const std::vector<int> &batch_subset,
                                uint64_t early_abort = UINT64_MAX) {
    const int N = bank.N;
    const int K = bank.K;
    uint64_t w[64];
    uint64_t total_fail = 0;

    auto run_batch = [&](const BitSliceBatch &batch) {
        std::memcpy(w, batch.w, sizeof(uint64_t) * N);
        for (int idx : seq) {
            for (const auto &[a, b] : pool[idx].pairs) {
                uint64_t va = w[a], vb = w[b];
                w[a] = va & vb;
                w[b] = va | vb;
            }
        }
        uint64_t fail = 0;
        if (K == 0) {
            for (int i = 0; i + 1 < N; ++i) fail |= (w[i] & ~w[i + 1]);
        } else {
            for (int i = 0; i < N; ++i) fail |= (batch.req_ones[i] & ~w[i]);
        }
        if (batch.count < 64) fail &= ((1ULL << batch.count) - 1ULL);
        total_fail += popcnt64(fail);
    };

    if (!batch_subset.empty()) {
        for (int bi : batch_subset) {
            run_batch(bank.batches[bi]);
            if (total_fail >= early_abort) return total_fail;
        }
    } else {
        for (const auto &batch : bank.batches) {
            run_batch(batch);
            if (total_fail >= early_abort) return total_fail;
        }
    }
    return total_fail;
}

SynthResult synthesize_xor_ls(const BandwidthBank &bank, int D, double timeout_sec) {
    auto t0 = std::chrono::steady_clock::now();
    const int N = bank.N;
    const int L = bank.L;
    const int K = bank.K;

    std::vector<XorMaskPairs> pool;
    std::vector<int> mersenne_idx;
    for (int m = 1; m < N; ++m) {
        if (min_xor_span(N, m) < L) {
            XorMaskPairs p;
            p.mask = m;
            for (int i = 0; i < N; ++i) {
                int j = i ^ m;
                if (i < j && j < N && (j - i) < L) {
                    p.pairs.push_back({i, j});
                }
            }
            if ((m & (m + 1)) == 0) mersenne_idx.push_back((int)pool.size());
            pool.push_back(std::move(p));
        }
    }
    const int M = (int)pool.size();

    std::vector<int> fast_batches;
    if (bank.batches.size() > 64) {
        int nb = (int)bank.batches.size();
        int step = std::max(1, nb / 48);
        for (int i = 0; i < nb; i += step) fast_batches.push_back(i);
    }

    std::mt19937_64 rng(0x90123456789ABCDULL ^ (uint64_t(N) << 16) ^ (uint64_t(L) << 8) ^ D);
    SynthResult res;

    auto init_seq = [&]() -> std::vector<int> {
        std::vector<int> seq(D);
        for (int i = 0; i < D; ++i) {
            if (i < (int)mersenne_idx.size()) seq[i] = mersenne_idx[i];
            else seq[i] = (int)(rng() % M);
        }
        std::shuffle(seq.begin(), seq.end(), rng);
        return seq;
    };

    uint64_t global_best = UINT64_MAX;
    int restarts = 0;

    while (true) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= timeout_sec) break;
        ++restarts;

        std::vector<int> cur = init_seq();
        uint64_t cur_f = eval_xor_failures_fast(bank, pool, cur, fast_batches);
        double temp = std::max(4.0, double(cur_f) * 0.08);
        const double cool = 0.9992;

        for (int step = 0; step < 8000; ++step) {
            if ((step & 255) == 0) {
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= timeout_sec)
                    break;
            }
            if (cur_f == 0) {
                uint64_t full_f = fast_batches.empty() ? 0 : eval_xor_failures_fast(bank, pool, cur, {});
                if (full_f == 0) {
                    std::vector<int> masks(D);
                    for (int d = 0; d < D; ++d) masks[d] = pool[cur[d]].mask;
                    res.status = SynthStatus::SAT;
                    res.net = xor_masks_to_net(N, L, K, masks);
                    res.cegar_iters = restarts;
                    res.total_ce = step;
                    res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    return res;
                } else {
                    std::vector<int> extra;
                    for (int bi = 0; bi < (int)bank.batches.size() && extra.size() < 8; ++bi) {
                        if (eval_xor_failures_fast(bank, pool, cur, {bi}) > 0) {
                            if (std::find(fast_batches.begin(), fast_batches.end(), bi) == fast_batches.end())
                                extra.push_back(bi);
                        }
                    }
                    for (int bi : extra) fast_batches.push_back(bi);
                    cur_f = eval_xor_failures_fast(bank, pool, cur, fast_batches);
                    continue;
                }
            }

            std::vector<int> cand = cur;
            int mv = (int)(rng() % 10);
            if (mv < 6) {
                int pos = (int)(rng() % D);
                cand[pos] = (int)(rng() % M);
            } else if (mv < 9) {
                int p1 = (int)(rng() % D), p2 = (int)(rng() % D);
                std::swap(cand[p1], cand[p2]);
            } else {
                cand[rng() % D] = (int)(rng() % M);
                cand[rng() % D] = (int)(rng() % M);
            }
            uint64_t cf = eval_xor_failures_fast(bank, pool, cand, fast_batches);
            if (cf <= cur_f || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-double(cf - cur_f) / temp)) {
                cur = std::move(cand);
                cur_f = cf;
                if (cur_f < global_best) global_best = cur_f;
            }
            temp = std::max(0.25, temp * cool);
        }
    }

    res.status = SynthStatus::TIMEOUT;
    res.cegar_iters = restarts;
    res.total_ce = (int)std::min<uint64_t>(global_best, INT32_MAX);
    res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// ============================================================================
// Mode 1c: Turbo Exact Bit-Sliced Local Search for Stride-Block CE & DPX-3
// ============================================================================
// Pool of wire-disjoint regular stride layers:
//   - 2-CE stride-block (s, p): pairs (k, k+s) where ((k + p) / s) % 2 == 0
//   - 2-CE mirror-block (B, p): pairs (k, 2*p_end - k) inside blocks of size B (Bitonic/reverse!)
//   - DPX-3 stride-block (s, p): triples (k, k+s, k+2s) where ((k + p) / s) % 3 == 0
//   - DPX-3 asymmetric (d1, d2, p): triples (k, k+d1, k+d1+d2) repeating with period (d1+d2+1)

struct LayerTemplate {
    std::vector<Gate> gates;
};

std::vector<LayerTemplate> build_stride_pool(int N, int L, bool allow_dpx3) {
    std::vector<LayerTemplate> pool;
    auto add_layer = [&](std::vector<Gate> gs) {
        if (gs.empty()) return;
        // Deduplicate
        for (const auto &ex : pool) {
            if (ex.gates.size() == gs.size()) {
                bool same = true;
                for (size_t i = 0; i < gs.size(); ++i) {
                    if (ex.gates[i].arity != gs[i].arity || ex.gates[i].a != gs[i].a ||
                        ex.gates[i].b != gs[i].b || ex.gates[i].c != gs[i].c) {
                        same = false;
                        break;
                    }
                }
                if (same) return;
            }
        }
        pool.push_back(LayerTemplate{std::move(gs)});
    };

    // 1. 2-CE stride-block layers: (s, phase in 0..2s-1)
    for (int s = 1; s < L; ++s) {
        for (int p = 0; p < 2 * s; ++p) {
            std::vector<Gate> gs;
            for (int k = 0; k + s < N; ++k) {
                if (((k + p) / s) % 2 == 0) {
                    gs.push_back(Gate{2, k, k + s, 0});
                }
            }
            add_layer(std::move(gs));
        }
    }

    // 2. 2-CE mirror-reverse layers inside shifted windows of width B in 3..L
    for (int B = 3; B <= L; ++B) {
        for (int p = 0; p < B; ++p) {
            std::vector<Gate> gs;
            for (int base = -p; base < N; base += B) {
                for (int r = 0; r < B / 2; ++r) {
                    int i = base + r;
                    int j = base + B - 1 - r;
                    if (i >= 0 && j < N && i < j && (j - i) < L) {
                        gs.push_back(Gate{2, i, j, 0});
                    }
                }
            }
            add_layer(std::move(gs));
        }
    }

    if (allow_dpx3) {
        // 3. DPX-3 equal-stride block layers: (k, k+s, k+2s) for ((k+p)/s)%3 == 0
        for (int s = 1; s < L; ++s) {
            for (int p = 0; p < 3 * s; ++p) {
                std::vector<Gate> gs;
                uint64_t used = 0;
                for (int k = 0; k + 2 * s < N; ++k) {
                    if (((k + p) / s) % 3 == 0) {
                        gs.push_back(Gate{3, k, k + s, k + 2 * s});
                        used |= (1ULL << k) | (1ULL << (k + s)) | (1ULL << (k + 2 * s));
                    }
                }
                // Fill boundary leftover pairs of stride s if disjoint
                for (int k = 0; k + s < N; ++k) {
                    if (((k + p) / s) % 3 == 0 && !(used & ((1ULL << k) | (1ULL << (k + s))))) {
                        gs.push_back(Gate{2, k, k + s, 0});
                        used |= (1ULL << k) | (1ULL << (k + s));
                    }
                }
                add_layer(std::move(gs));
            }
        }
        // 4. DPX-3 tight asymmetric triples (k, k+d1, k+d1+d2) in windows of size d1+d2+1
        for (int d1 = 1; d1 < std::min(L, 6); ++d1) {
            for (int d2 = 1; d2 < std::min(L, 6); ++d2) {
                if (d1 == d2) continue;
                int span = d1 + d2;
                if (span >= L) continue;
                int step = span + 1;
                for (int p = 0; p < step; ++p) {
                    std::vector<Gate> gs;
                    for (int k = p; k + span < N; k += step) {
                        gs.push_back(Gate{3, k, k + d1, k + span});
                    }
                    add_layer(std::move(gs));
                }
            }
        }
    }
    return pool;
}

uint64_t eval_pool_failures(const BandwidthBank &bank,
                            const std::vector<LayerTemplate> &pool,
                            const std::vector<int> &seq,
                            const std::vector<int> &batch_subset,
                            uint64_t early_abort = UINT64_MAX) {
    const int N = bank.N;
    const int K = bank.K;
    uint64_t w[64];
    uint64_t total_fail = 0;

    auto run_batch = [&](const BitSliceBatch &batch) {
        std::memcpy(w, batch.w, sizeof(uint64_t) * N);
        for (int idx : seq) {
            for (const auto &g : pool[idx].gates) {
                if (g.arity == 2) {
                    uint64_t va = w[g.a], vb = w[g.b];
                    w[g.a] = va & vb;
                    w[g.b] = va | vb;
                } else {
                    uint64_t va = w[g.a], vb = w[g.b], vc = w[g.c];
                    w[g.a] = va & vb & vc;
                    w[g.b] = (va & vb) | (va & vc) | (vb & vc);
                    w[g.c] = va | vb | vc;
                }
            }
        }
        uint64_t fail = 0;
        if (K == 0) {
            for (int i = 0; i + 1 < N; ++i) fail |= (w[i] & ~w[i + 1]);
        } else {
            for (int i = 0; i < N; ++i) fail |= (batch.req_ones[i] & ~w[i]);
        }
        if (batch.count < 64) fail &= ((1ULL << batch.count) - 1ULL);
        total_fail += popcnt64(fail);
    };

    if (!batch_subset.empty()) {
        for (int bi : batch_subset) {
            run_batch(bank.batches[bi]);
            if (total_fail >= early_abort) return total_fail;
        }
    } else {
        for (const auto &batch : bank.batches) {
            run_batch(batch);
            if (total_fail >= early_abort) return total_fail;
        }
    }
    return total_fail;
}

SynthResult synthesize_stride_ls(const BandwidthBank &bank, int D, bool allow_dpx3, double timeout_sec) {
    auto t0 = std::chrono::steady_clock::now();
    const int N = bank.N;
    const int L = bank.L;
    const int K = bank.K;

    auto pool = build_stride_pool(N, L, allow_dpx3);
    const int M = (int)pool.size();

    std::vector<int> fast_batches;
    if (bank.batches.size() > 64) {
        int nb = (int)bank.batches.size();
        int step = std::max(1, nb / 48);
        for (int i = 0; i < nb; i += step) fast_batches.push_back(i);
    }

    std::mt19937_64 rng(0x57A1DE012345ULL ^ (uint64_t(N) << 16) ^ (uint64_t(L) << 8) ^ (D * 7) ^ (allow_dpx3 ? 1 : 0));
    SynthResult res;
    uint64_t global_best = UINT64_MAX;
    int restarts = 0;

    while (true) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= timeout_sec)
            break;
        ++restarts;

        std::vector<int> cur(D);
        for (int d = 0; d < D; ++d) cur[d] = (int)(rng() % M);
        uint64_t cur_f = eval_pool_failures(bank, pool, cur, fast_batches);
        double temp = std::max(4.0, double(cur_f) * 0.08);
        const double cool = 0.9992;

        for (int step = 0; step < 12000; ++step) {
            if ((step & 255) == 0) {
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= timeout_sec)
                    break;
            }
            if (cur_f == 0) {
                uint64_t full_f = fast_batches.empty() ? 0 : eval_pool_failures(bank, pool, cur, {});
                if (full_f == 0) {
                    SegNetwork cand;
                    cand.family = allow_dpx3 ? "dpx" : "ce";
                    cand.N = N;
                    cand.L = L;
                    cand.K = K;
                    cand.layers.resize(D);
                    for (int d = 0; d < D; ++d) cand.layers[d] = pool[cur[d]].gates;
                    if (bank.batches.size() <= 200) {
                        for (int d = 0; d < D; ++d) {
                            for (int gi = (int)cand.layers[d].size() - 1; gi >= 0; --gi) {
                                Gate saved = cand.layers[d][gi];
                                cand.layers[d].erase(cand.layers[d].begin() + gi);
                                std::vector<uint64_t> tmp;
                                if (bank.verify(cand, tmp, 1) != 0) {
                                    cand.layers[d].insert(cand.layers[d].begin() + gi, saved);
                                }
                            }
                        }
                    }
                    res.status = SynthStatus::SAT;
                    res.net = std::move(cand);
                    res.cegar_iters = restarts;
                    res.total_ce = step;
                    res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    return res;
                } else {
                    if (full_f < global_best) global_best = full_f;
                    // Add up to 16 failing batches (spread across bank) and reheat slightly to polish!
                    int added = 0;
                    int nb = (int)bank.batches.size();
                    int stride_b = std::max(1, nb / 64);
                    for (int off = 0; off < stride_b && added < 16; ++off) {
                        for (int bi = off; bi < nb && added < 16; bi += stride_b) {
                            if (eval_pool_failures(bank, pool, cur, {bi}) > 0) {
                                if (std::find(fast_batches.begin(), fast_batches.end(), bi) == fast_batches.end()) {
                                    fast_batches.push_back(bi);
                                    ++added;
                                }
                            }
                        }
                    }
                    // Cap fast_batches at 256 so evaluation stays blazingly fast
                    if (fast_batches.size() > 256) {
                        fast_batches.erase(fast_batches.begin(), fast_batches.begin() + (fast_batches.size() - 256));
                    }
                    cur_f = eval_pool_failures(bank, pool, cur, fast_batches);
                    temp = std::max(temp, 2.5);
                    if (step > 9000) step = 6000; // grant extra polish budget on near-solutions!
                    continue;
                }
            }

            std::vector<int> cand = cur;
            int mv = (int)(rng() % 10);
            if (mv < 6) {
                cand[rng() % D] = (int)(rng() % M);
            } else if (mv < 9) {
                int p1 = (int)(rng() % D), p2 = (int)(rng() % D);
                std::swap(cand[p1], cand[p2]);
            } else {
                cand[rng() % D] = (int)(rng() % M);
                cand[rng() % D] = (int)(rng() % M);
            }
            uint64_t cf = eval_pool_failures(bank, pool, cand, fast_batches);
            if (cf <= cur_f || std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp(-double(cf - cur_f) / temp)) {
                cur = std::move(cand);
                cur_f = cf;
                if (fast_batches.empty() && cur_f < global_best) global_best = cur_f;
            }
            temp = std::max(0.25, temp * cool);
        }
    }

    res.status = SynthStatus::TIMEOUT;
    res.cegar_iters = restarts;
    res.total_ce = (int)std::min<uint64_t>(global_best, INT32_MAX);
    res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

// ============================================================================
// JSON Record Writer
// ============================================================================

void write_record_json(const std::string &path, const SegNetwork &net, uint64_t state_count,
                       int random_trials, const std::string &unsat_note, int full_sort_depth) {
    std::ofstream out(path);
    if (!out) {
        std::cerr << "ERROR: cannot open " << path << " for writing\n";
        std::exit(1);
    }
    out << "{\n";
    out << "  \"name\": \"" << net.name << "\",\n";
    out << "  \"family\": \"" << net.family << "\",\n";
    out << "  \"task\": \"" << (net.K == 0 ? "seg_sort" : ("seg_top" + std::to_string(net.K))) << "\",\n";
    out << "  \"N\": " << net.N << ",\n";
    out << "  \"L\": " << net.L << ",\n";
    if (net.K > 0) out << "  \"K\": " << net.K << ",\n";
    if (net.period > 0) out << "  \"period\": " << net.period << ",\n";
    out << "  \"depth\": " << net.depth() << ",\n";
    out << "  \"total_gates\": " << net.total_gates() << ",\n";
    out << "  \"ce2_gates\": " << net.count_ce2() << ",\n";
    out << "  \"dpx3_gates\": " << net.count_dpx3() << ",\n";
    out << "  \"full_sort_bitonic_depth\": " << full_sort_depth << ",\n";
    out << "  \"depth_reduction_ratio\": " << std::fixed << std::setprecision(2)
        << (double(full_sort_depth) / std::max(1, net.depth())) << ",\n";
    out << "  \"state_count_B_NL\": " << state_count << ",\n";
    out << "  \"verified_100pct_B_NL\": true,\n";
    out << "  \"verified_random_ragged_trials\": " << random_trials << ",\n";
    out << "  \"unsat_lower_bound\": \"" << unsat_note << "\",\n";
    if (!net.xor_masks.empty()) {
        out << "  \"xor_masks\": [";
        for (size_t i = 0; i < net.xor_masks.size(); ++i) {
            if (i) out << ", ";
            out << net.xor_masks[i];
        }
        out << "],\n";
    }
    out << "  \"layers\": [\n";
    for (size_t d = 0; d < net.layers.size(); ++d) {
        out << "    [";
        for (size_t gi = 0; gi < net.layers[d].size(); ++gi) {
            const auto &g = net.layers[d][gi];
            if (gi) out << ", ";
            if (g.arity == 2) {
                out << "[" << g.a << ", " << g.b << "]";
            } else {
                out << "[" << g.a << ", " << g.b << ", " << g.c << "]";
            }
        }
        out << "]" << (d + 1 < net.layers.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
}

// ============================================================================
// Simple JSON Network Loader (for --mode bench / --mode verify)
// ============================================================================

SegNetwork load_record_json(const std::string &path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "ERROR: cannot open " << path << "\n";
        std::exit(1);
    }
    std::stringstream ss;
    ss << in.rdbuf();
    std::string s = ss.str();

    auto find_int = [&](const std::string &key, int defv = 0) -> int {
        std::string pat = "\"" + key + "\":";
        auto p = s.find(pat);
        if (p == std::string::npos) return defv;
        p += pat.size();
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
        return std::atoi(s.c_str() + p);
    };
    auto find_str = [&](const std::string &key) -> std::string {
        std::string pat = "\"" + key + "\":";
        auto p = s.find(pat);
        if (p == std::string::npos) return "";
        p = s.find('"', p + pat.size());
        auto q = s.find('"', p + 1);
        return s.substr(p + 1, q - p - 1);
    };

    SegNetwork net;
    net.name = find_str("name");
    net.family = find_str("family");
    net.N = find_int("N", 32);
    net.L = find_int("L", 8);
    net.K = find_int("K", 0);
    net.period = find_int("period", 0);

    auto lp = s.find("\"layers\":");
    if (lp == std::string::npos) {
        std::cerr << "ERROR: no layers in " << path << "\n";
        std::exit(1);
    }
    size_t pos = s.find('[', lp);
    ++pos; // inside outer layers [
    while (pos < s.size()) {
        while (pos < s.size() && s[pos] != '[' && s[pos] != ']') ++pos;
        if (pos >= s.size() || s[pos] == ']') break;
        ++pos; // inside layer [
        std::vector<Gate> lay;
        while (pos < s.size()) {
            while (pos < s.size() && s[pos] != '[' && s[pos] != ']') ++pos;
            if (pos >= s.size() || s[pos] == ']') {
                ++pos;
                break;
            }
            ++pos; // inside gate [
            std::vector<int> nums;
            while (pos < s.size() && s[pos] != ']') {
                if (std::isdigit((unsigned char)s[pos])) {
                    int val = 0;
                    while (pos < s.size() && std::isdigit((unsigned char)s[pos])) {
                        val = val * 10 + (s[pos++] - '0');
                    }
                    nums.push_back(val);
                } else {
                    ++pos;
                }
            }
            if (pos < s.size() && s[pos] == ']') ++pos;
            if (nums.size() == 2) lay.push_back(Gate{2, nums[0], nums[1], 0});
            else if (nums.size() == 3) lay.push_back(Gate{3, nums[0], nums[1], nums[2]});
        }
        net.layers.push_back(std::move(lay));
    }
    return net;
}

// ============================================================================
// Bitonic Reference Network Builder (N = 32 or 64)
// ============================================================================

SegNetwork make_bitonic_sort(int N) {
    // Standard Batcher Bitonic Sort (converted to non-standard? No: Odd-Even Mergesort
    // is standard-form min/max everywhere and has the EXACT same depth 15 on N=32, 21 on N=64!)
    SegNetwork net;
    net.name = "BatcherOE_Sort_" + std::to_string(N);
    net.family = "ce";
    net.N = N;
    net.L = N;
    for (int p = 1; p < N; p <<= 1) {
        for (int k = p; k >= 1; k >>= 1) {
            std::vector<Gate> lay;
            for (int j = k % p; j <= N - 1 - k; j += 2 * k) {
                for (int i = 0; i <= std::min(k - 1, N - j - k - 1); ++i) {
                    if ((i + j) / (p * 2) == (i + j + k) / (p * 2)) {
                        lay.push_back(Gate{2, i + j, i + j + k, 0});
                    }
                }
            }
            if (!lay.empty()) net.layers.push_back(std::move(lay));
        }
    }
    return net;
}

// ============================================================================
// Live AVX2 Ragged-Batch Benchmark (64-bit & 32-bit Packed SoA Across 4/8 Batches)
// ============================================================================

// AVX2 4-way parallel 64-bit unsigned compare-exchange (using signed-flip XOR 0x8000...0)
// Note: if input values are already XOR'd with SIGN64, signed cmpgt == unsigned cmpgt!
inline void avx2_ce_i64(__m256i &a, __m256i &b) {
    __m256i gt = _mm256_cmpgt_epi64(a, b);
    __m256i mn = _mm256_blendv_epi8(a, b, gt);
    __m256i mx = _mm256_blendv_epi8(b, a, gt);
    a = mn;
    b = mx;
}

inline void avx2_dpx3_i64(__m256i &a, __m256i &b, __m256i &c) {
    avx2_ce_i64(a, b);
    avx2_ce_i64(b, c);
    avx2_ce_i64(a, b);
}

inline void avx2_ce_u32(__m256i &a, __m256i &b) {
    __m256i mn = _mm256_min_epu32(a, b);
    __m256i mx = _mm256_max_epu32(a, b);
    a = mn;
    b = mx;
}

inline void avx2_dpx3_u32(__m256i &a, __m256i &b, __m256i &c) {
    __m256i mn_ab = _mm256_min_epu32(a, b);
    __m256i mx_ab = _mm256_max_epu32(a, b);
    a = _mm256_min_epu32(mn_ab, c);
    __m256i mx_ac = _mm256_max_epu32(mn_ab, c);
    b = _mm256_min_epu32(mx_ab, mx_ac);
    c = _mm256_max_epu32(mx_ab, mx_ac);
}

static inline uint64_t rdtsc_now() {
    unsigned aux;
    return __rdtscp(&aux);
}

// Flat gate list for tight AVX2 execution
struct FlatNet {
    int N = 0;
    std::vector<Gate> gates;
};

FlatNet flatten_net(const SegNetwork &net) {
    FlatNet f;
    f.N = net.N;
    for (const auto &lay : net.layers)
        for (const auto &g : lay) f.gates.push_back(g);
    return f;
}

struct alignas(32) Vec256 {
    __m256i v;
};

__attribute__((noinline))
void run_avx2_i64_batch(const FlatNet &fn, Vec256 * __restrict__ wires) {
    const Gate *gs = fn.gates.data();
    const size_t ng = fn.gates.size();
    for (size_t idx = 0; idx < ng; ++idx) {
        const Gate g = gs[idx];
        if (g.arity == 2) {
            avx2_ce_i64(wires[g.a].v, wires[g.b].v);
        } else {
            avx2_dpx3_i64(wires[g.a].v, wires[g.b].v, wires[g.c].v);
        }
    }
}

__attribute__((noinline))
void run_avx2_u32_batch(const FlatNet &fn, Vec256 * __restrict__ wires) {
    const Gate *gs = fn.gates.data();
    const size_t ng = fn.gates.size();
    for (size_t idx = 0; idx < ng; ++idx) {
        const Gate g = gs[idx];
        if (g.arity == 2) {
            avx2_ce_u32(wires[g.a].v, wires[g.b].v);
        } else {
            avx2_dpx3_u32(wires[g.a].v, wires[g.b].v, wires[g.c].v);
        }
    }
}

__attribute__((noinline))
void run_branchy_std_sort_i64(int64_t * __restrict__ arr, const uint8_t * __restrict__ seg_lens,
                              int nseg) {
    int pos = 0;
    for (int s = 0; s < nseg; ++s) {
        int ln = seg_lens[s];
        std::sort(arr + pos, arr + pos + ln);
        pos += ln;
    }
}

__attribute__((noinline))
void run_branchy_std_sort_u32(uint32_t * __restrict__ arr, const uint8_t * __restrict__ seg_lens,
                              int nseg) {
    int pos = 0;
    for (int s = 0; s < nseg; ++s) {
        int ln = seg_lens[s];
        std::sort(arr + pos, arr + pos + ln);
        pos += ln;
    }
}

void run_benchmark(const std::vector<std::string> &record_paths) {
    std::cout << "=== LIVE AVX2 RAGGED-BATCH BENCHMARK (i3-12100 AVX2) ===\n";
    std::cout << std::left << std::setw(26) << "Network"
              << std::right << std::setw(4) << "N"
              << std::setw(4) << "L"
              << std::setw(4) << "D"
              << std::setw(6) << "Gates"
              << std::setw(12) << "64b cyc/el"
              << std::setw(11) << "vs Full64"
              << std::setw(11) << "vs std64"
              << std::setw(12) << "32b cyc/el"
              << std::setw(11) << "vs Full32"
              << std::setw(11) << "vs std32" << "\n";
    std::cout << std::string(112, '-') << "\n";

    std::mt19937_64 rng(0xB34C41234567ULL);

    for (const auto &path : record_paths) {
        SegNetwork seg_net = load_record_json(path);
        if (seg_net.K != 0) continue; // benchmark full SegSort networks against full Bitonic & std::sort
        const int N = seg_net.N;
        const int L = seg_net.L;
        SegNetwork full_net = make_bitonic_sort(N);

        FlatNet f_seg = flatten_net(seg_net);
        FlatNet f_full = flatten_net(full_net);

        // Generate 4096 ragged warps (4096 * N elements, mixed lengths 1..L)
        constexpr int NWARPS = 4096;
        std::vector<int64_t> data64(NWARPS * N);
        std::vector<uint32_t> data32(NWARPS * N);
        std::vector<std::vector<uint8_t>> seg_meta(NWARPS);

        std::uniform_real_distribution<float> fdist(-1000.0f, 1000.0f);
        for (int b = 0; b < NWARPS; ++b) {
            int pos = 0;
            uint32_t sid = 0;
            while (pos < N) {
                int max_ln = std::min(L, N - pos);
                int ln = 1 + (int)(rng() % max_ln);
                seg_meta[b].push_back((uint8_t)ln);
                for (int r = 0; r < ln; ++r) {
                    uint32_t key32 = float_to_sortable_u32(fdist(rng));
                    uint64_t k64 = (uint64_t(sid) << 32) | uint64_t(key32);
                    // Signed-shift for signed AVX2 _mm256_cmpgt_epi64
                    data64[b * N + pos + r] = (int64_t)(k64 ^ (1ULL << 63));
                    // 32-bit packed: (6-bit seg_id << 26) | (top 26 bits of sortable fp32)
                    data32[b * N + pos + r] = ((sid & 63U) << 26) | (key32 >> 6);
                }
                ++sid;
                pos += ln;
            }
        }

        // Pack into SoA AVX2 buffers: 4 warps per 64-bit group, 8 warps per 32-bit group
        const int G64 = NWARPS / 4;
        const int G32 = NWARPS / 8;
        std::vector<Vec256> soa64_init(G64 * N);
        std::vector<Vec256> soa32_init(G32 * N);
        for (int g = 0; g < G64; ++g) {
            for (int i = 0; i < N; ++i) {
                alignas(32) int64_t tmp[4];
                for (int lane = 0; lane < 4; ++lane) tmp[lane] = data64[(g * 4 + lane) * N + i];
                soa64_init[g * N + i].v = _mm256_load_si256((const __m256i *)tmp);
            }
        }
        for (int g = 0; g < G32; ++g) {
            for (int i = 0; i < N; ++i) {
                alignas(32) uint32_t tmp[8];
                for (int lane = 0; lane < 8; ++lane) tmp[lane] = data32[(g * 8 + lane) * N + i];
                soa32_init[g * N + i].v = _mm256_load_si256((const __m256i *)tmp);
            }
        }

        auto bench_avx2_64 = [&](const FlatNet &fn) -> std::pair<double, uint64_t> {
            std::vector<Vec256> buf = soa64_init;
            for (int g = 0; g < G64; ++g) run_avx2_i64_batch(fn, &buf[g * N]);
            constexpr int REPS = 40;
            uint64_t best_cyc = std::numeric_limits<uint64_t>::max();
            uint64_t sink = 0;
            for (int r = 0; r < REPS; ++r) {
                std::memcpy(buf.data(), soa64_init.data(), buf.size() * sizeof(Vec256));
                uint64_t c0 = rdtsc_now();
                for (int g = 0; g < G64; ++g) run_avx2_i64_batch(fn, &buf[g * N]);
                uint64_t c1 = rdtsc_now();
                best_cyc = std::min(best_cyc, c1 - c0);
                sink ^= (uint64_t)_mm256_extract_epi64(buf[0].v, 0);
            }
            return {double(best_cyc) / double(NWARPS * N), sink};
        };

        auto bench_avx2_32 = [&](const FlatNet &fn) -> std::pair<double, uint64_t> {
            std::vector<Vec256> buf = soa32_init;
            for (int g = 0; g < G32; ++g) run_avx2_u32_batch(fn, &buf[g * N]);
            constexpr int REPS = 40;
            uint64_t best_cyc = std::numeric_limits<uint64_t>::max();
            uint64_t sink = 0;
            for (int r = 0; r < REPS; ++r) {
                std::memcpy(buf.data(), soa32_init.data(), buf.size() * sizeof(Vec256));
                uint64_t c0 = rdtsc_now();
                for (int g = 0; g < G32; ++g) run_avx2_u32_batch(fn, &buf[g * N]);
                uint64_t c1 = rdtsc_now();
                best_cyc = std::min(best_cyc, c1 - c0);
                sink ^= (uint64_t)_mm256_extract_epi32(buf[0].v, 0);
            }
            return {double(best_cyc) / double(NWARPS * N), sink};
        };

        auto bench_std_64 = [&]() -> std::pair<double, uint64_t> {
            std::vector<int64_t> buf = data64;
            constexpr int REPS = 25;
            uint64_t best_cyc = std::numeric_limits<uint64_t>::max();
            uint64_t sink = 0;
            for (int r = 0; r < REPS; ++r) {
                std::memcpy(buf.data(), data64.data(), buf.size() * sizeof(int64_t));
                uint64_t c0 = rdtsc_now();
                for (int b = 0; b < NWARPS; ++b)
                    run_branchy_std_sort_i64(&buf[b * N], seg_meta[b].data(), (int)seg_meta[b].size());
                uint64_t c1 = rdtsc_now();
                best_cyc = std::min(best_cyc, c1 - c0);
                sink ^= (uint64_t)buf[0];
            }
            return {double(best_cyc) / double(NWARPS * N), sink};
        };

        auto bench_std_32 = [&]() -> std::pair<double, uint64_t> {
            std::vector<uint32_t> buf = data32;
            constexpr int REPS = 25;
            uint64_t best_cyc = std::numeric_limits<uint64_t>::max();
            uint64_t sink = 0;
            for (int r = 0; r < REPS; ++r) {
                std::memcpy(buf.data(), data32.data(), buf.size() * sizeof(uint32_t));
                uint64_t c0 = rdtsc_now();
                for (int b = 0; b < NWARPS; ++b)
                    run_branchy_std_sort_u32(&buf[b * N], seg_meta[b].data(), (int)seg_meta[b].size());
                uint64_t c1 = rdtsc_now();
                best_cyc = std::min(best_cyc, c1 - c0);
                sink ^= (uint64_t)buf[0];
            }
            return {double(best_cyc) / double(NWARPS * N), sink};
        };

        // Cross-verify exact equality between SegNet AVX2 output and std::sort output!
        {
            std::vector<Vec256> buf_seg = soa64_init;
            std::vector<int64_t> buf_ref = data64;
            for (int g = 0; g < G64; ++g) run_avx2_i64_batch(f_seg, &buf_seg[g * N]);
            for (int b = 0; b < NWARPS; ++b)
                run_branchy_std_sort_i64(&buf_ref[b * N], seg_meta[b].data(), (int)seg_meta[b].size());
            for (int g = 0; g < G64; ++g) {
                for (int i = 0; i < N; ++i) {
                    alignas(32) int64_t tmp[4];
                    _mm256_store_si256((__m256i *)tmp, buf_seg[g * N + i].v);
                    for (int lane = 0; lane < 4; ++lane) {
                        if (tmp[lane] != buf_ref[(g * 4 + lane) * N + i]) {
                            std::cerr << "BENCH VERIFY MISMATCH on " << seg_net.name << "\n";
                            std::exit(3);
                        }
                    }
                }
            }
        }

        auto [seg64, s1] = bench_avx2_64(f_seg);
        auto [full64, s2] = bench_avx2_64(f_full);
        auto [std64, s3] = bench_std_64();
        auto [seg32, s4] = bench_avx2_32(f_seg);
        auto [full32, s5] = bench_avx2_32(f_full);
        auto [std32, s6] = bench_std_32();
        volatile uint64_t keep = s1 ^ s2 ^ s3 ^ s4 ^ s5 ^ s6;
        (void)keep;

        std::cout << std::left << std::setw(26) << seg_net.name
                  << std::right << std::setw(4) << N
                  << std::setw(4) << L
                  << std::setw(4) << seg_net.depth()
                  << std::setw(6) << seg_net.total_gates()
                  << std::fixed << std::setprecision(2)
                  << std::setw(12) << seg64
                  << std::setw(10) << (full64 / seg64) << "x"
                  << std::setw(10) << (std64 / seg64) << "x"
                  << std::setw(12) << seg32
                  << std::setw(10) << (full32 / seg32) << "x"
                  << std::setw(10) << (std32 / seg32) << "x\n";
    }
}

} // namespace

int main(int argc, char **argv) {
    std::string mode = "xor";
    int N = 32, L = 8, K = 0;
    int D_min = 1, D_max = 16;
    int period = 0;
    int max_dpx_span = 0;
    double timeout = 30.0;
    int random_trials = 100000;
    std::string name;
    std::string out_json;
    std::vector<std::string> files;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--mode") mode = need("--mode");
        else if (a == "--N") N = std::stoi(need("--N"));
        else if (a == "--L") L = std::stoi(need("--L"));
        else if (a == "--K") K = std::stoi(need("--K"));
        else if (a == "--Dmin") D_min = std::stoi(need("--Dmin"));
        else if (a == "--Dmax") D_max = std::stoi(need("--Dmax"));
        else if (a == "--period") period = std::stoi(need("--period"));
        else if (a == "--max-dpx-span") max_dpx_span = std::stoi(need("--max-dpx-span"));
        else if (a == "--timeout") timeout = std::stod(need("--timeout"));
        else if (a == "--trials") random_trials = std::stoi(need("--trials"));
        else if (a == "--name") name = need("--name");
        else if (a == "--out") out_json = need("--out");
        else files.push_back(a);
    }

    if (mode == "bench") {
        run_benchmark(files);
        return 0;
    }

    if (mode == "verify") {
        for (const auto &f : files) {
            SegNetwork net = load_record_json(f);
            BandwidthBank bank;
            bank.build(net.N, net.L, net.K);
            std::vector<uint64_t> ces;
            uint64_t fails = bank.verify(net, ces, 4);
            bool ok_rand = verify_random_ragged(net, random_trials);
            std::cout << (fails == 0 && ok_rand ? "PASS " : "FAIL ")
                      << net.name << " (N=" << net.N << ", L=" << net.L
                      << (net.K ? (", K=" + std::to_string(net.K)) : "")
                      << ", D=" << net.depth() << ", gates=" << net.total_gates()
                      << ", |B(N,L)|=" << bank.total_states
                      << ", fails=" << fails
                      << ", rand=" << random_trials << ")\n";
            if (fails != 0 || !ok_rand) return 2;
        }
        return 0;
    }

    BandwidthBank bank;
    bank.build(N, L, K);
    std::cout << "[SegNet] mode=" << mode << " N=" << N << " L=" << L
              << " K=" << K << " period=" << period
              << " |B(N,L)|=" << bank.total_states
              << " (unsorted=" << bank.unsorted_states << ")\n" << std::flush;

    int highest_unsat = 0;
    for (int D = D_min; D <= D_max; ++D) {
        SynthResult res;
        if (mode == "xor") {
            res = synthesize_xor(bank, D, timeout);
        } else if (mode == "xor-ls") {
            res = synthesize_xor_ls(bank, D, timeout);
        } else if (mode == "stride-ce-ls") {
            res = synthesize_stride_ls(bank, D, false, timeout);
        } else if (mode == "stride-dpx-ls") {
            res = synthesize_stride_ls(bank, D, true, timeout);
        } else if (mode == "ce") {
            res = synthesize_general(bank, D, false, period, 0, timeout);
        } else if (mode == "dpx") {
            res = synthesize_general(bank, D, true, period, max_dpx_span, timeout);
        } else {
            std::cerr << "Unknown mode: " << mode << "\n";
            return 1;
        }

        if (res.status == SynthStatus::UNSAT) {
            highest_unsat = D;
            std::cout << "  D=" << D << " -> UNSAT (exact lower bound! iters="
                      << res.cegar_iters << ", ce=" << res.total_ce
                      << ", t=" << std::fixed << std::setprecision(2) << res.elapsed_sec << "s)\n"
                      << std::flush;
        } else if (res.status == SynthStatus::TIMEOUT) {
            std::cout << "  D=" << D << " -> TIMEOUT (iters="
                      << res.cegar_iters << ", ce=" << res.total_ce
                      << ", t=" << std::fixed << std::setprecision(2) << res.elapsed_sec << "s)\n"
                      << std::flush;
        } else {
            res.net.name = name.empty()
                ? ("Seg" + std::string(K == 0 ? "Sort" : ("Top" + std::to_string(K))) + "_"
                   + mode + "_" + std::to_string(N) + "_L" + std::to_string(L))
                : name;

            // Independent full B(N, L) verification + 100k random ragged verification!
            std::vector<uint64_t> ces;
            uint64_t fails = bank.verify(res.net, ces, 4);
            bool ok_rand = verify_random_ragged(res.net, random_trials);
            std::cout << "  D=" << D << " -> SAT & VERIFIED! gates=" << res.net.total_gates()
                      << " (ce2=" << res.net.count_ce2() << ", dpx3=" << res.net.count_dpx3() << ")"
                      << " iters=" << res.cegar_iters << " ce=" << res.total_ce
                      << " t=" << std::fixed << std::setprecision(2) << res.elapsed_sec << "s"
                      << " B_fails=" << fails << " rand_ok=" << ok_rand << "\n";
            if (!res.net.xor_masks.empty()) {
                std::cout << "    xor_masks: [";
                for (size_t i = 0; i < res.net.xor_masks.size(); ++i) {
                    if (i) std::cout << ", ";
                    std::cout << res.net.xor_masks[i];
                }
                std::cout << "]\n";
            }
            if (fails != 0 || !ok_rand) {
                std::cerr << "FATAL: verification failed after SAT!\n";
                return 3;
            }
            if (!out_json.empty()) {
                int full_d = (N == 32) ? 15 : ((N == 64) ? 21 : 0);
                std::string unsat_note = (highest_unsat > 0)
                    ? ("CaDiCaL UNSAT proven at D <= " + std::to_string(highest_unsat) +
                       (period > 0 ? (" (period=" + std::to_string(period) + ")") : " (unconstrained)"))
                    : "none";
                write_record_json(out_json, res.net, bank.total_states, random_trials, unsat_note, full_d);
                std::cout << "    wrote " << out_json << "\n";
            }
            return 0;
        }
    }
    return 1;
}
