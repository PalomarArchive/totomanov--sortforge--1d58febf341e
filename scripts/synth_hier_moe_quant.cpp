// synth_hier_moe_quant.cpp — Frontier Worker 3: HierMoE-Net & TieredQuant-Net
//
// Synthesizes, optimizes, proves exact UNSAT depth lower bounds, formally verifies
// (2^16 exhaustive SWAR + 9^4 exhaustive + 2^32 CaDiCaL Tseitin UNSAT), and benchmarks
// two high-impact LLM systems comparator-network families:
//   1. HierMoE-Net: DeepSeek-V3 / R1 Fused Dual-Output Group-Limited MoE Routing
//      (256 = 8x32 -> Top2_and_Top8(32) -> Top4(8) -> 4x8->Top8 multi-way merge)
//   2. TieredQuant-Net: Blackwell NVFP4 (B=16) & OCP MXFP4 (B=32) Outlier-Clipped
//      Block Scaling + Bipolar Winsorization + Simultaneous IQR Networks
//
// Build (into /tmp/ws3_hier_moe only!):
//   mkdir -p /tmp/ws3_hier_moe
//   g++ -O3 -march=native -std=c++20 -Ithird_party/cadical/src
//       scripts/synth_hier_moe_quant.cpp third_party/cadical/build/libcadical.a
//       -lpthread -o /tmp/ws3_hier_moe/synth_hier_moe_quant

#include "cadical.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace std;
namespace fs = std::filesystem;

static double now_sec() {
    using clk = chrono::steady_clock;
    static const auto t0 = clk::now();
    return chrono::duration<double>(clk::now() - t0).count();
}

static inline uint64_t rdtscp_now() {
    unsigned int aux = 0;
    return __rdtscp(&aux);
}

static string hex32(uint32_t v) {
    char buf[16];
    snprintf(buf, sizeof(buf), "0x%08x", v);
    return string(buf);
}

// ============================================================================
// 1. Core Data Structures (Descending Convention: wire 0 = max, wire N-1 = min)
// ============================================================================
// - Gate2(a, b): a < b, puts max on a, min on b. (Cost: 1 CE / 2 DPX insns)
// - Gate3(a, b, c): a < b < c, puts max on a, mid on b, min on c. (Cost: 4 DPX insns)
// - XorLayer(mask, dir_mask): lane i pairs with j = i ^ mask.
//   Bit i of dir_mask = 1 iff lane i keeps max(v[i], v[j]), 0 iff min(v[i], v[j]).
//   Invariant: bit i != bit (i ^ mask) for all i in 0..N-1.

struct Gate {
    int arity = 2; // 2 or 3
    int a = 0, b = 0, c = -1;
};

struct Net {
    int n = 0;
    string arch; // "2ce", "dpx3", "warp_xor"
    vector<vector<Gate>> layers;
    // Populated only for arch == "warp_xor"
    vector<pair<int, uint32_t>> xor_layers; // (mask, dir_mask)

    int depth() const {
        return (arch == "warp_xor") ? (int)xor_layers.size() : (int)layers.size();
    }
    int count_sort2() const {
        int s = 0;
        for (const auto& ly : layers)
            for (const auto& g : ly)
                if (g.arity == 2) ++s;
        return s;
    }
    int count_sort3() const {
        int s = 0;
        for (const auto& ly : layers)
            for (const auto& g : ly)
                if (g.arity == 3) ++s;
        return s;
    }
    int dpx_insns() const { return 4 * count_sort3() + 2 * count_sort2(); }
    int total_ces() const {
        if (arch == "warp_xor") return (int)xor_layers.size() * (n / 2);
        return count_sort2() + 3 * count_sort3();
    }
};

static Net xor_to_net(int n, const vector<pair<int, uint32_t>>& xls) {
    Net net;
    net.n = n;
    net.arch = "warp_xor";
    net.xor_layers = xls;
    for (auto [mask, dm] : xls) {
        vector<Gate> ly;
        for (int i = 0; i < n; ++i) {
            int j = i ^ mask;
            if (i < j) {
                bool hi_i = ((dm >> i) & 1u) != 0;
                bool hi_j = ((dm >> j) & 1u) != 0;
                assert(hi_i != hi_j);
                // Put max wire in .a, min wire in .b (note: for warp_xor, a may be > b!)
                if (hi_i) ly.push_back(Gate{2, i, j, -1});
                else ly.push_back(Gate{2, j, i, -1});
            }
        }
        net.layers.push_back(move(ly));
    }
    return net;
}

static void check_layer_disjointness(const Net& net) {
    for (const auto& ly : net.layers) {
        uint64_t used = 0;
        for (const auto& g : ly) {
            auto mark = [&](int w) {
                assert(w >= 0 && w < net.n);
                assert(((used >> w) & 1ULL) == 0 && "Wire used twice in same layer!");
                used |= (1ULL << w);
            };
            mark(g.a);
            mark(g.b);
            if (g.arity == 3) mark(g.c);
        }
    }
}

// ============================================================================
// 2. Task Specifications (Tiered Partition + Exact Order Statistics + Preconds)
// ============================================================================
enum class TaskKind {
    Tiered,     // Partition into ordered tiers T_0 >= T_1 >= ... >= T_{m-1}
    ExactOrder, // Exact order statistics at specified 0-indexed descending positions
};

struct TaskSpec {
    string name;
    int n = 0;
    TaskKind kind = TaskKind::Tiered;
    // For Tiered: each tier is a list of wire indices (descending: tier 0 >= tier 1 >= ...)
    vector<vector<int>> tiers;
    // For ExactOrder: list of 0-indexed descending positions p (w[p] must be exact (p+1)-th max)
    vector<int> order_pos;
    // Optional precondition: m sorted descending runs of length run_len (m * run_len == n)
    int precond_runs = 0;
    int precond_run_len = 0;

    // Required (hi, lo) pairs for Tiered tasks (adjacent tiers suffice by transitivity)
    vector<pair<int, int>> req_pairs() const {
        vector<pair<int, int>> out;
        for (size_t t = 0; t + 1 < tiers.size(); ++t) {
            for (int u : tiers[t])
                for (int v : tiers[t + 1])
                    out.push_back({u, v});
        }
        return out;
    }

    // Check Boolean vector y (N bits, bit i = wire i) for input x (popcount w)
    bool check_bool(uint32_t x, uint32_t y) const {
        if (kind == TaskKind::Tiered) {
            for (size_t t = 0; t + 1 < tiers.size(); ++t) {
                for (int u : tiers[t]) {
                    if (!((y >> u) & 1u)) {
                        for (int v : tiers[t + 1]) {
                            if ((y >> v) & 1u) return false;
                        }
                    }
                }
            }
            return true;
        } else {
            int w = __builtin_popcount(x);
            for (int p : order_pos) {
                bool exp = (w >= p + 1);
                bool got = ((y >> p) & 1u) != 0;
                if (got != exp) return false;
            }
            return true;
        }
    }
};

// Standard Task Constructors
static TaskSpec make_top4_8() {
    TaskSpec s;
    s.name = "Top4_8";
    s.n = 8;
    s.kind = TaskKind::Tiered;
    s.tiers = {{0, 1, 2, 3}, {4, 5, 6, 7}};
    return s;
}

static TaskSpec make_top2_and_top8_32(bool sorted_top8) {
    TaskSpec s;
    s.name = sorted_top8 ? "Top2_and_SortedTop8_32" : "Top2_and_Top8_Unord_32";
    s.n = 32;
    s.kind = TaskKind::Tiered;
    if (sorted_top8) {
        for (int i = 0; i < 8; ++i) s.tiers.push_back({i});
    } else {
        s.tiers.push_back({0, 1});
        s.tiers.push_back({2, 3, 4, 5, 6, 7});
    }
    vector<int> rest;
    for (int i = 8; i < 32; ++i) rest.push_back(i);
    s.tiers.push_back(move(rest));
    return s;
}

static TaskSpec make_merge4x8_top8(bool sorted_out) {
    TaskSpec s;
    s.name = sorted_out ? "Merge4x8_SortedTop8_32" : "Merge4x8_Top8_Unord_32";
    s.n = 32;
    s.kind = TaskKind::Tiered;
    s.precond_runs = 4;
    s.precond_run_len = 8;
    if (sorted_out) {
        for (int i = 0; i < 8; ++i) s.tiers.push_back({i});
    } else {
        s.tiers.push_back({0, 1, 2, 3, 4, 5, 6, 7});
    }
    vector<int> rest;
    for (int i = 8; i < 32; ++i) rest.push_back(i);
    s.tiers.push_back(move(rest));
    return s;
}

static TaskSpec make_outlier_scale(int n, int k) {
    TaskSpec s;
    s.name = (n == 16 ? "NVFP4_OutlierScale_16_k" : "MXFP4_OutlierScale_32_k") + to_string(k);
    s.n = n;
    s.kind = TaskKind::Tiered;
    vector<int> topk, rest;
    for (int i = 0; i < k; ++i) topk.push_back(i);
    for (int i = k + 1; i < n; ++i) rest.push_back(i);
    s.tiers = {topk, {k}, rest};
    return s;
}

static TaskSpec make_bipolar_trim(int n, int k) {
    TaskSpec s;
    s.name = "BipolarTrim_" + to_string(n) + "_k" + to_string(k);
    s.n = n;
    s.kind = TaskKind::Tiered;
    vector<int> topk, mid, botk;
    for (int i = 0; i < k; ++i) topk.push_back(i);
    for (int i = k + 1; i < n - k - 1; ++i) mid.push_back(i);
    for (int i = n - k; i < n; ++i) botk.push_back(i);
    s.tiers = {topk, {k}, mid, {n - k - 1}, botk};
    return s;
}

static TaskSpec make_iqr(int n) {
    TaskSpec s;
    s.name = "IQR_" + to_string(n);
    s.n = n;
    s.kind = TaskKind::ExactOrder;
    // N=16: (4th, 13th) 1-indexed = (3, 12) 0-indexed
    // N=32: (8th, 25th) 1-indexed = (7, 24) 0-indexed
    int p = (n / 4) - 1;
    int q = n - 1 - p;
    s.order_pos = {p, q};
    return s;
}

// ============================================================================
// 3. Fast Bit-Parallel Evaluators (Single + SWAR 64-way) & Formal Verifiers
// ============================================================================
static inline uint32_t eval_bool_u32(const Net& net, uint32_t x) {
    for (const auto& ly : net.layers) {
        uint32_t y = x;
        for (const auto& g : ly) {
            if (g.arity == 2) {
                uint32_t ba = (x >> g.a) & 1u;
                uint32_t bb = (x >> g.b) & 1u;
                uint32_t hi = ba | bb;
                uint32_t lo = ba & bb;
                y = (y & ~(1u << g.a) & ~(1u << g.b)) | (hi << g.a) | (lo << g.b);
            } else {
                uint32_t ba = (x >> g.a) & 1u;
                uint32_t bb = (x >> g.b) & 1u;
                uint32_t bc = (x >> g.c) & 1u;
                uint32_t hi = ba | bb | bc;
                uint32_t mid = (ba & bb) | (ba & bc) | (bb & bc);
                uint32_t lo = ba & bb & bc;
                y = (y & ~(1u << g.a) & ~(1u << g.b) & ~(1u << g.c))
                    | (hi << g.a) | (mid << g.b) | (lo << g.c);
            }
        }
        x = y;
    }
    return x;
}

struct VerifyResult {
    bool valid = false;
    string proof_type;
    double sec = 0.0;
    int vars = 0;
    int clauses = 0;
    uint32_t counterexample = 0;
};

// Exhaustive SWAR verifier for N <= 16 (all 2^N inputs) OR preconditioned 4x8 runs (9^4 = 6561 inputs)
static VerifyResult verify_exhaustive_swar(const Net& net, const TaskSpec& spec) {
    double t0 = now_sec();
    check_layer_disjointness(net);
    assert(net.n == spec.n);
    VerifyResult res;

    // Build list of input vectors (packed in batches of 64)
    vector<uint32_t> inputs;
    if (spec.precond_runs > 0) {
        assert(spec.precond_runs == 4 && spec.precond_run_len == 8);
        inputs.reserve(6561);
        for (int c0 = 0; c0 <= 8; ++c0)
        for (int c1 = 0; c1 <= 8; ++c1)
        for (int c2 = 0; c2 <= 8; ++c2)
        for (int c3 = 0; c3 <= 8; ++c3) {
            uint32_t m0 = (c0 == 0) ? 0u : ((1u << c0) - 1u);
            uint32_t m1 = (c1 == 0) ? 0u : ((1u << c1) - 1u);
            uint32_t m2 = (c2 == 0) ? 0u : ((1u << c2) - 1u);
            uint32_t m3 = (c3 == 0) ? 0u : ((1u << c3) - 1u);
            inputs.push_back(m0 | (m1 << 8) | (m2 << 16) | (m3 << 24));
        }
        res.proof_type = "EXHAUSTIVE_SWAR_9^4";
    } else {
        assert(spec.n <= 16);
        uint32_t tot = 1u << spec.n;
        inputs.resize(tot);
        iota(inputs.begin(), inputs.end(), 0u);
        res.proof_type = "EXHAUSTIVE_SWAR_2^" + to_string(spec.n);
    }

    int n = spec.n;
    auto req = spec.req_pairs();
    uint64_t w[32];

    for (size_t base = 0; base < inputs.size(); base += 64) {
        size_t cnt = min<size_t>(64, inputs.size() - base);
        uint64_t active_mask = (cnt == 64) ? ~0ULL : ((1ULL << cnt) - 1ULL);
        for (int i = 0; i < n; ++i) w[i] = 0ULL;
        for (size_t k = 0; k < cnt; ++k) {
            uint32_t x = inputs[base + k];
            for (int i = 0; i < n; ++i)
                if ((x >> i) & 1u) w[i] |= (1ULL << k);
        }
        for (const auto& ly : net.layers) {
            for (const auto& g : ly) {
                if (g.arity == 2) {
                    uint64_t a = w[g.a], b = w[g.b];
                    w[g.a] = a | b;
                    w[g.b] = a & b;
                } else {
                    uint64_t a = w[g.a], b = w[g.b], c = w[g.c];
                    w[g.a] = a | b | c;
                    w[g.b] = (a & b) | (a & c) | (b & c);
                    w[g.c] = a & b & c;
                }
            }
        }
        uint64_t bad = 0ULL;
        if (spec.kind == TaskKind::Tiered) {
            for (auto [u, v] : req) bad |= (~w[u] & w[v]);
            bad &= active_mask;
        } else {
            for (size_t k = 0; k < cnt; ++k) {
                int pop = __builtin_popcount(inputs[base + k]);
                for (int p : spec.order_pos) {
                    bool exp = (pop >= p + 1);
                    bool got = ((w[p] >> k) & 1ULL) != 0;
                    if (got != exp) bad |= (1ULL << k);
                }
            }
        }
        if (bad) {
            int idx = __builtin_ctzll(bad);
            res.valid = false;
            res.counterexample = inputs[base + idx];
            res.sec = now_sec() - t0;
            return res;
        }
    }

    res.valid = true;
    res.sec = now_sec() - t0;
    return res;
}

// Collect diverse counterexamples for CEGIS (fast SWAR for N<=16 or 9^4)
static vector<uint32_t> find_swar_counterexamples(const Net& net, const TaskSpec& spec, int max_cex = 16) {
    vector<uint32_t> cex;
    int n = spec.n;
    auto req = spec.req_pairs();

    vector<uint32_t> inputs;
    if (spec.precond_runs > 0) {
        inputs.reserve(6561);
        for (int c0 = 0; c0 <= 8; ++c0)
        for (int c1 = 0; c1 <= 8; ++c1)
        for (int c2 = 0; c2 <= 8; ++c2)
        for (int c3 = 0; c3 <= 8; ++c3) {
            uint32_t m0 = (c0 == 0) ? 0u : ((1u << c0) - 1u);
            uint32_t m1 = (c1 == 0) ? 0u : ((1u << c1) - 1u);
            uint32_t m2 = (c2 == 0) ? 0u : ((1u << c2) - 1u);
            uint32_t m3 = (c3 == 0) ? 0u : ((1u << c3) - 1u);
            inputs.push_back(m0 | (m1 << 8) | (m2 << 16) | (m3 << 24));
        }
    } else {
        uint32_t tot = 1u << n;
        inputs.resize(tot);
        iota(inputs.begin(), inputs.end(), 0u);
    }

    uint64_t w[32];
    int per_pop[33] = {0};
    for (size_t base = 0; base < inputs.size(); base += 64) {
        size_t cnt = min<size_t>(64, inputs.size() - base);
        uint64_t active_mask = (cnt == 64) ? ~0ULL : ((1ULL << cnt) - 1ULL);
        for (int i = 0; i < n; ++i) w[i] = 0ULL;
        for (size_t k = 0; k < cnt; ++k) {
            uint32_t x = inputs[base + k];
            for (int i = 0; i < n; ++i)
                if ((x >> i) & 1u) w[i] |= (1ULL << k);
        }
        for (const auto& ly : net.layers) {
            for (const auto& g : ly) {
                if (g.arity == 2) {
                    uint64_t a = w[g.a], b = w[g.b];
                    w[g.a] = a | b; w[g.b] = a & b;
                } else {
                    uint64_t a = w[g.a], b = w[g.b], c = w[g.c];
                    w[g.a] = a | b | c;
                    w[g.b] = (a & b) | (a & c) | (b & c);
                    w[g.c] = a & b & c;
                }
            }
        }
        uint64_t bad = 0ULL;
        if (spec.kind == TaskKind::Tiered) {
            for (auto [u, v] : req) bad |= (~w[u] & w[v]);
            bad &= active_mask;
        } else {
            for (size_t k = 0; k < cnt; ++k) {
                int pop = __builtin_popcount(inputs[base + k]);
                for (int p : spec.order_pos) {
                    bool exp = (pop >= p + 1);
                    bool got = ((w[p] >> k) & 1ULL) != 0;
                    if (got != exp) bad |= (1ULL << k);
                }
            }
        }
        while (bad) {
            int idx = __builtin_ctzll(bad);
            bad &= bad - 1;
            uint32_t x = inputs[base + idx];
            int pop = __builtin_popcount(x);
            if (per_pop[pop] < 2) {
                per_pop[pop]++;
                cex.push_back(x);
                if ((int)cex.size() >= max_cex) return cex;
            }
        }
    }
    return cex;
}

// Exact CaDiCaL Tseitin UNSAT Verifier (works for ANY N <= 32, Tiered OR ExactOrder, w/ optional sorted-run precond)
static VerifyResult verify_cadical_unsat(const Net& net, const TaskSpec& spec) {
    double t0 = now_sec();
    check_layer_disjointness(net);
    assert(net.n == spec.n);

    CaDiCaL::Solver solver;
    int next_var = 1;
    int nclauses = 0;
    auto new_var = [&]() { return next_var++; };
    auto add_cl = [&](initializer_list<int> lits) {
        for (int l : lits) solver.add(l);
        solver.add(0);
        ++nclauses;
    };

    int n = spec.n;
    vector<int> inp(n), cur(n);
    for (int i = 0; i < n; ++i) inp[i] = cur[i] = new_var();

    // Optional sorted-run precondition
    if (spec.precond_runs > 0) {
        for (int g = 0; g < spec.precond_runs; ++g) {
            int base = g * spec.precond_run_len;
            for (int i = 0; i + 1 < spec.precond_run_len; ++i) {
                // descending: x[base+i] >= x[base+i+1]  <=>  !x[base+i+1] | x[base+i]
                add_cl({-inp[base + i + 1], inp[base + i]});
            }
        }
    }

    // Tseitin encoding of every layer
    for (const auto& ly : net.layers) {
        vector<int> nxt = cur;
        for (const auto& g : ly) {
            if (g.arity == 2) {
                int a = cur[g.a], b = cur[g.b];
                int hi = new_var(), lo = new_var();
                // hi <-> (a | b)
                add_cl({-a, hi});
                add_cl({-b, hi});
                add_cl({a, b, -hi});
                // lo <-> (a & b)
                add_cl({a, -lo});
                add_cl({b, -lo});
                add_cl({-a, -b, lo});
                nxt[g.a] = hi;
                nxt[g.b] = lo;
            } else {
                int a = cur[g.a], b = cur[g.b], c = cur[g.c];
                int hi = new_var(), mid = new_var(), lo = new_var();
                // hi <-> (a | b | c)
                add_cl({-a, hi}); add_cl({-b, hi}); add_cl({-c, hi});
                add_cl({a, b, c, -hi});
                // mid <-> maj(a, b, c)
                add_cl({-a, -b, mid}); add_cl({-a, -c, mid}); add_cl({-b, -c, mid});
                add_cl({a, b, -mid}); add_cl({a, c, -mid}); add_cl({b, c, -mid});
                // lo <-> (a & b & c)
                add_cl({a, -lo}); add_cl({b, -lo}); add_cl({c, -lo});
                add_cl({-a, -b, -c, lo});
                nxt[g.a] = hi;
                nxt[g.b] = mid;
                nxt[g.c] = lo;
            }
        }
        cur = move(nxt);
    }

    // Negated postcondition: assert there exists a violation
    if (spec.kind == TaskKind::Tiered) {
        auto req = spec.req_pairs();
        vector<int> bad_lits;
        bad_lits.reserve(req.size());
        for (auto [u, v] : req) {
            int bv = new_var();
            // bv -> (!cur[u] & cur[v])
            add_cl({-bv, -cur[u]});
            add_cl({-bv, cur[v]});
            bad_lits.push_back(bv);
        }
        for (int l : bad_lits) solver.add(l);
        solver.add(0);
        ++nclauses;
    } else {
        // ExactOrder: exact Sinz sequential counter s[i][j] <-> (sum_{t=0..i} inp[t] >= j)
        int max_k = 0;
        for (int p : spec.order_pos) max_k = max(max_k, p + 1);
        vector<vector<int>> s(n, vector<int>(max_k + 1, 0));
        // i = 0: s[0][1] = inp[0]; s[0][j>=2] = false (0)
        s[0][1] = inp[0];
        for (int i = 1; i < n; ++i) {
            int lim = min(i + 1, max_k);
            // j = 1: s[i][1] <-> (s[i-1][1] | inp[i])
            {
                int v = new_var();
                int a = s[i - 1][1], b = inp[i];
                add_cl({-a, v}); add_cl({-b, v}); add_cl({a, b, -v});
                s[i][1] = v;
            }
            for (int j = 2; j <= lim; ++j) {
                int a = s[i - 1][j];     // may be 0 (const false)
                int b = s[i - 1][j - 1]; // always > 0
                int c = inp[i];
                if (a == 0) {
                    // s[i][j] <-> (b & c)
                    int v = new_var();
                    add_cl({b, -v}); add_cl({c, -v}); add_cl({-b, -c, v});
                    s[i][j] = v;
                } else {
                    int t = new_var();
                    add_cl({b, -t}); add_cl({c, -t}); add_cl({-b, -c, t});
                    int v = new_var();
                    add_cl({-a, v}); add_cl({-t, v}); add_cl({a, t, -v});
                    s[i][j] = v;
                }
            }
        }
        vector<int> errs;
        for (int p : spec.order_pos) {
            int y = cur[p];
            int th = s[n - 1][p + 1];
            int e = new_var();
            // e -> (y != th)
            add_cl({-e, -y, -th});
            add_cl({-e, y, th});
            errs.push_back(e);
        }
        for (int l : errs) solver.add(l);
        solver.add(0);
        ++nclauses;
    }

    int status = solver.solve();
    VerifyResult res;
    res.vars = next_var - 1;
    res.clauses = nclauses;
    res.sec = now_sec() - t0;
    if (spec.precond_runs > 0)
        res.proof_type = "EXACT_CADICAL_TSEITIN_9^4_UNSAT";
    else
        res.proof_type = "EXACT_CADICAL_TSEITIN_2^" + to_string(n) + "_UNSAT";

    if (status == 20) {
        res.valid = true;
    } else if (status == 10) {
        res.valid = false;
        uint32_t x = 0;
        for (int i = 0; i < n; ++i)
            if (solver.val(inp[i]) > 0) x |= (1u << i);
        res.counterexample = x;
    } else {
        assert(false && "CaDiCaL unexpected status");
    }
    return res;
}

// Combined verification (SWAR when N<=16 or 9^4, PLUS CaDiCaL Tseitin UNSAT ALWAYS!)
static VerifyResult verify_full(const Net& net, const TaskSpec& spec) {
    VerifyResult vr_sat = verify_cadical_unsat(net, spec);
    if (spec.n <= 16 || spec.precond_runs > 0) {
        VerifyResult vr_swar = verify_exhaustive_swar(net, spec);
        if (vr_sat.valid != vr_swar.valid) {
            cerr << "FATAL MISMATCH between SWAR and CaDiCaL on " << spec.name << "!\n";
            exit(1);
        }
        if (vr_sat.valid) {
            vr_sat.proof_type += " + " + vr_swar.proof_type;
        }
    }
    return vr_sat;
}

// ============================================================================
// 4. Exact CaDiCaL-Verified Gate Pruning (Slashes Insns/CEs Without Raising Depth)
// ============================================================================
static Net prune_gates(Net net, const TaskSpec& spec) {
    if (net.arch == "warp_xor") return net;
    bool improved = true;
    while (improved) {
        improved = false;
        // Pass 1: try deleting gates from back to front
        for (int d = (int)net.layers.size() - 1; d >= 0; --d) {
            for (int idx = (int)net.layers[d].size() - 1; idx >= 0; --idx) {
                Gate saved = net.layers[d][idx];
                net.layers[d].erase(net.layers[d].begin() + idx);
                VerifyResult vr = (spec.n <= 16 || spec.precond_runs > 0)
                    ? verify_exhaustive_swar(net, spec)
                    : verify_cadical_unsat(net, spec);
                if (vr.valid) {
                    improved = true;
                } else {
                    net.layers[d].insert(net.layers[d].begin() + idx, saved);
                }
            }
        }
        // Pass 2 (DPX): try downgrading Sort3(a,b,c) -> Sort2(a,b) / Sort2(a,c) / Sort2(b,c)
        if (net.arch == "dpx3") {
            for (int d = (int)net.layers.size() - 1; d >= 0; --d) {
                for (int idx = (int)net.layers[d].size() - 1; idx >= 0; --idx) {
                    if (net.layers[d][idx].arity != 3) continue;
                    Gate saved = net.layers[d][idx];
                    pair<int, int> cands[3] = {{saved.a, saved.b}, {saved.a, saved.c}, {saved.b, saved.c}};
                    bool downgraded = false;
                    for (auto [u, v] : cands) {
                        net.layers[d][idx] = Gate{2, u, v, -1};
                        VerifyResult vr = (spec.n <= 16 || spec.precond_runs > 0)
                            ? verify_exhaustive_swar(net, spec)
                            : verify_cadical_unsat(net, spec);
                        if (vr.valid) {
                            downgraded = true;
                            improved = true;
                            break;
                        }
                    }
                    if (!downgraded) net.layers[d][idx] = saved;
                }
            }
        }
    }
    // Remove any completely empty layers
    vector<vector<Gate>> clean;
    for (auto& ly : net.layers)
        if (!ly.empty()) clean.push_back(move(ly));
    net.layers = move(clean);
    return net;
}

// ============================================================================
// 5. CEGIS SAT Synthesizers (Warp-XOR, Unconstrained 2-CE, DPX-3) + Exact UNSAT LB
// ============================================================================
struct SynthResult {
    bool found = false;
    bool proved_unsat = false;
    Net net;
    VerifyResult vr;
    double synth_sec = 0.0;
    int cegis_iters = 0;
};

// Generate rich initial seed witnesses for fast CEGIS convergence
static vector<uint32_t> initial_witnesses(const TaskSpec& spec) {
    vector<uint32_t> seeds;
    int n = spec.n;
    if (spec.precond_runs > 0) {
        // 4x8 runs: sample boundary combinations
        for (int c0 : {0, 1, 2, 4, 7, 8})
        for (int c1 : {0, 1, 2, 4, 8})
        for (int c2 : {0, 1, 4, 8})
        for (int c3 : {0, 2, 8}) {
            uint32_t m0 = c0 ? ((1u << c0) - 1u) : 0u;
            uint32_t m1 = c1 ? ((1u << c1) - 1u) : 0u;
            uint32_t m2 = c2 ? ((1u << c2) - 1u) : 0u;
            uint32_t m3 = c3 ? ((1u << c3) - 1u) : 0u;
            seeds.push_back(m0 | (m1 << 8) | (m2 << 16) | (m3 << 24));
        }
        return seeds;
    }
    // Weight-1 and weight-(N-1) vectors (forces full fan-in immediately!)
    for (int i = 0; i < n; ++i) {
        seeds.push_back(1u << i);
        seeds.push_back(((n == 32 ? ~0u : ((1u << n) - 1u))) ^ (1u << i));
    }
    // Random balanced vectors across critical weights
    mt19937 rng(42);
    vector<int> weights;
    if (spec.kind == TaskKind::ExactOrder) {
        for (int p : spec.order_pos) {
            weights.push_back(p);
            weights.push_back(p + 1);
        }
    } else {
        int acc = 0;
        for (size_t t = 0; t + 1 < spec.tiers.size(); ++t) {
            acc += (int)spec.tiers[t].size();
            weights.push_back(acc);
            if (acc > 1) weights.push_back(acc - 1);
            if (acc + 1 < n) weights.push_back(acc + 1);
        }
    }
    for (int w : weights) {
        for (int rep = 0; rep < 8; ++rep) {
            vector<int> idx(n);
            iota(idx.begin(), idx.end(), 0);
            shuffle(idx.begin(), idx.end(), rng);
            uint32_t x = 0;
            for (int i = 0; i < w; ++i) x |= (1u << idx[i]);
            seeds.push_back(x);
        }
    }
    sort(seeds.begin(), seeds.end());
    seeds.erase(unique(seeds.begin(), seeds.end()), seeds.end());
    return seeds;
}

// ----------------------------------------------------------------------------
// 5A. Warp-XOR CEGIS (fixed mask sequence OR free mask sequence, w/ optional fixed prefix!)
// ----------------------------------------------------------------------------
static SynthResult synth_warp_xor(
    const TaskSpec& spec,
    int D,
    const vector<int>& fixed_masks, // empty => FREE masks (exact SAT/UNSAT over all masks 1..N-1!)
    double time_limit_sec = 60.0,
    const vector<pair<int, uint32_t>>& fixed_prefix = {} // optional locked prefix layers
) {
    double t0 = now_sec();
    SynthResult sr;
    int n = spec.n;
    int P = (int)fixed_prefix.size();
    int D_tail = D - P;
    assert(D_tail >= 0);
    bool free_masks = fixed_masks.empty();
    assert(free_masks || (int)fixed_masks.size() == D_tail);

    Net pref_net = xor_to_net(n, fixed_prefix);

    CaDiCaL::Solver solver;
    int next_var = 1;
    auto new_var = [&]() { return next_var++; };
    auto add_cl = [&](const vector<int>& lits) {
        for (int l : lits) solver.add(l);
        solver.add(0);
    };

    // Variables for tail layers d = 0..D_tail-1:
    vector<vector<int>> m_sel(D_tail, vector<int>(n, 0));
    vector<vector<int>> dir(D_tail, vector<int>(n, 0));
    for (int d = 0; d < D_tail; ++d) {
        for (int i = 0; i < n; ++i) dir[d][i] = new_var();
        if (free_masks) {
            vector<int> all_m;
            for (int m = 1; m < n; ++m) {
                m_sel[d][m] = new_var();
                all_m.push_back(m_sel[d][m]);
            }
            add_cl(all_m);
            for (int a = 1; a < n; ++a)
                for (int b = a + 1; b < n; ++b)
                    add_cl({-m_sel[d][a], -m_sel[d][b]});
            if (d > 0) {
                for (int m = 1; m < n; ++m)
                    add_cl({-m_sel[d - 1][m], -m_sel[d][m]});
            }
            for (int m = 1; m < n; ++m) {
                for (int i = 0; i < n; ++i) {
                    int j = i ^ m;
                    if (i < j) {
                        add_cl({-m_sel[d][m], dir[d][i], dir[d][j]});
                        add_cl({-m_sel[d][m], -dir[d][i], -dir[d][j]});
                    }
                }
            }
        } else {
            int m = fixed_masks[d];
            for (int i = 0; i < n; ++i) {
                int j = i ^ m;
                if (i < j) {
                    add_cl({dir[d][i], dir[d][j]});
                    add_cl({-dir[d][i], -dir[d][j]});
                }
            }
        }
    }

    set<uint32_t> added_witnesses;

    auto add_witness = [&](uint32_t x_in) {
        uint32_t x_mid = (P > 0) ? eval_bool_u32(pref_net, x_in) : x_in;
        if (!added_witnesses.insert(x_mid).second) return;
        vector<int> cur(n);
        for (int i = 0; i < n; ++i) {
            int v = new_var();
            add_cl({((x_mid >> i) & 1u) ? v : -v});
            cur[i] = v;
        }
        for (int d = 0; d < D_tail; ++d) {
            vector<int> nxt(n);
            for (int i = 0; i < n; ++i) nxt[i] = new_var();
            if (free_masks) {
                for (int m = 1; m < n; ++m) {
                    int ms = m_sel[d][m];
                    for (int i = 0; i < n; ++i) {
                        int j = i ^ m;
                        int a = cur[i], b = cur[j], di = dir[d][i], o = nxt[i];
                        add_cl({-ms, -di, -a, o});
                        add_cl({-ms, -di, -b, o});
                        add_cl({-ms, -di, a, b, -o});
                        add_cl({-ms, di, a, -o});
                        add_cl({-ms, di, b, -o});
                        add_cl({-ms, di, -a, -b, o});
                    }
                }
            } else {
                int m = fixed_masks[d];
                for (int i = 0; i < n; ++i) {
                    int j = i ^ m;
                    int a = cur[i], b = cur[j], di = dir[d][i], o = nxt[i];
                    add_cl({-di, -a, o});
                    add_cl({-di, -b, o});
                    add_cl({-di, a, b, -o});
                    add_cl({di, a, -o});
                    add_cl({di, b, -o});
                    add_cl({di, -a, -b, o});
                }
            }
            cur = move(nxt);
        }
        int pop = __builtin_popcount(x_mid);
        if (spec.kind == TaskKind::Tiered) {
            int start = 0;
            for (const auto& tier : spec.tiers) {
                int sz = (int)tier.size();
                if (pop >= start + sz) {
                    for (int u : tier) add_cl({cur[u]});
                } else if (pop <= start) {
                    for (int u : tier) add_cl({-cur[u]});
                }
                start += sz;
            }
        } else {
            for (int p : spec.order_pos) {
                add_cl({(pop >= p + 1) ? cur[p] : -cur[p]});
            }
        }
    };

    for (uint32_t x : initial_witnesses(spec)) add_witness(x);

    struct TimerTerm : CaDiCaL::Terminator {
        double deadline;
        bool terminate() override { return now_sec() > deadline; }
    } term;
    term.deadline = t0 + time_limit_sec;
    solver.connect_terminator(&term);

    while (now_sec() < term.deadline) {
        sr.cegis_iters++;
        int st = solver.solve();
        if (st == 20) {
            sr.found = false;
            sr.proved_unsat = true;
            sr.synth_sec = now_sec() - t0;
            return sr;
        }
        if (st != 10) break;

        vector<pair<int, uint32_t>> xls = fixed_prefix;
        for (int d = 0; d < D_tail; ++d) {
            int m = free_masks ? 0 : fixed_masks[d];
            if (free_masks) {
                for (int c = 1; c < n; ++c)
                    if (solver.val(m_sel[d][c]) > 0) { m = c; break; }
            }
            uint32_t dm = 0;
            for (int i = 0; i < n; ++i)
                if (solver.val(dir[d][i]) > 0) dm |= (1u << i);
            xls.push_back({m, dm});
        }
        Net cand = xor_to_net(n, xls);
        if (n <= 16 || spec.precond_runs > 0) {
            auto cex = find_swar_counterexamples(cand, spec, 16);
            if (cex.empty()) {
                sr.found = true;
                sr.net = move(cand);
                sr.vr = verify_full(sr.net, spec);
                assert(sr.vr.valid);
                sr.synth_sec = now_sec() - t0;
                return sr;
            }
            for (uint32_t x : cex) add_witness(x);
        } else {
            mt19937 rng(12345 + sr.cegis_iters);
            vector<uint32_t> cex;
            for (int t = 0; t < 4096 && (int)cex.size() < 12; ++t) {
                uint32_t x = rng();
                uint32_t y = eval_bool_u32(cand, x);
                if (!spec.check_bool(x, y)) cex.push_back(x);
            }
            if (!cex.empty()) {
                for (uint32_t x : cex) add_witness(x);
                continue;
            }
            VerifyResult vr = verify_cadical_unsat(cand, spec);
            if (vr.valid) {
                sr.found = true;
                sr.net = move(cand);
                sr.vr = vr;
                sr.synth_sec = now_sec() - t0;
                return sr;
            }
            add_witness(vr.counterexample);
        }
    }
    sr.synth_sec = now_sec() - t0;
    return sr;
}

// ----------------------------------------------------------------------------
// 5B. Standard-Form Unconstrained 2-CE / DPX-3 CEGIS (Exact SAT & Exact UNSAT!)
// ----------------------------------------------------------------------------
// By our proven Universal Standard-Form WLOG Theorem, restricting gates to
// a < b (Sort2) and a < b < c (Sort3) is 100% WLOG for all Tiered & ExactOrder tasks!
static SynthResult synth_general_net(
    const TaskSpec& spec,
    int D,
    bool allow_sort3, // false => 2-CE, true => DPX-3 (Sort2 + Sort3)
    double time_limit_sec = 90.0,
    int max_insns = -1 // optional cap in DPX insns (for min-insn optimization)
) {
    double t0 = now_sec();
    SynthResult sr;
    int n = spec.n;
    assert(n <= 16 || spec.precond_runs > 0);

    // Enumerate candidate standard gates
    vector<Gate> cands;
    for (int a = 0; a < n; ++a)
        for (int b = a + 1; b < n; ++b)
            cands.push_back(Gate{2, a, b, -1});
    if (allow_sort3) {
        for (int a = 0; a < n; ++a)
            for (int b = a + 1; b < n; ++b)
                for (int c = b + 1; c < n; ++c)
                    cands.push_back(Gate{3, a, b, c});
    }
    int G = (int)cands.size();

    // Precompute incident gates per wire
    vector<vector<int>> inc(n);
    for (int g = 0; g < G; ++g) {
        inc[cands[g].a].push_back(g);
        inc[cands[g].b].push_back(g);
        if (cands[g].arity == 3) inc[cands[g].c].push_back(g);
    }

    CaDiCaL::Solver solver;
    int next_var = 1;
    auto new_var = [&]() { return next_var++; };
    auto add_cl = [&](const vector<int>& lits) {
        for (int l : lits) solver.add(l);
        solver.add(0);
    };

    // Sinz at-most-one encoding helper
    auto add_amo = [&](const vector<int>& xs) {
        int m = (int)xs.size();
        if (m <= 1) return;
        if (m <= 4) {
            for (int i = 0; i < m; ++i)
                for (int j = i + 1; j < m; ++j)
                    add_cl({-xs[i], -xs[j]});
            return;
        }
        vector<int> s(m - 1);
        for (int i = 0; i < m - 1; ++i) s[i] = new_var();
        add_cl({-xs[0], s[0]});
        for (int i = 1; i < m - 1; ++i) {
            add_cl({-xs[i], s[i]});
            add_cl({-s[i - 1], s[i]});
            add_cl({-xs[i], -s[i - 1]});
        }
        add_cl({-xs[m - 1], -s[m - 2]});
    };

    vector<vector<int>> sel(D, vector<int>(G, 0));
    vector<vector<int>> idle(D, vector<int>(n, 0));
    for (int d = 0; d < D; ++d) {
        for (int g = 0; g < G; ++g) sel[d][g] = new_var();
        for (int i = 0; i < n; ++i) {
            idle[d][i] = new_var();
            // Exactly one of {idle[d][i]} U {sel[d][g] : g incident to i}
            vector<int> grp;
            grp.reserve(inc[i].size() + 1);
            grp.push_back(idle[d][i]);
            for (int g : inc[i]) grp.push_back(sel[d][g]);
            add_cl(grp); // at least one
            add_amo(grp); // at most one
        }
        // No immediate duplicate gate in consecutive layers
        if (d > 0) {
            for (int g = 0; g < G; ++g)
                add_cl({-sel[d - 1][g], -sel[d][g]});
        }
    }

    // Optional Sinz cardinality cap on total insns (in units of 2 insns: Sort2=1, Sort3=2)
    if (max_insns >= 0) {
        int K = max_insns / 2;
        vector<int> units;
        for (int d = 0; d < D; ++d) {
            for (int g = 0; g < G; ++g) {
                units.push_back(sel[d][g]);
                if (cands[g].arity == 3) {
                    int dup = new_var();
                    add_cl({-sel[d][g], dup});
                    units.push_back(dup);
                }
            }
        }
        int M = (int)units.size();
        if (K < M) {
            if (K == 0) {
                for (int u : units) add_cl({-u});
            } else {
                vector<vector<int>> s(M - 1, vector<int>(K, 0));
                for (int i = 0; i < M - 1; ++i)
                    for (int j = 0; j < K; ++j) s[i][j] = new_var();
                add_cl({-units[0], s[0][0]});
                for (int j = 1; j < K; ++j) add_cl({-s[0][j]});
                for (int i = 1; i < M - 1; ++i) {
                    add_cl({-units[i], s[i][0]});
                    add_cl({-s[i - 1][0], s[i][0]});
                    for (int j = 1; j < K; ++j) {
                        add_cl({-units[i], -s[i - 1][j - 1], s[i][j]});
                        add_cl({-s[i - 1][j], s[i][j]});
                    }
                    add_cl({-units[i], -s[i - 1][K - 1]});
                }
                add_cl({-units[M - 1], -s[M - 2][K - 1]});
            }
        }
    }

    set<uint32_t> added_witnesses;
    auto add_witness = [&](uint32_t x) {
        if (!added_witnesses.insert(x).second) return;
        vector<int> cur(n);
        for (int i = 0; i < n; ++i) {
            int v = new_var();
            add_cl({((x >> i) & 1u) ? v : -v});
            cur[i] = v;
        }
        for (int d = 0; d < D; ++d) {
            vector<int> nxt(n);
            for (int i = 0; i < n; ++i) nxt[i] = new_var();
            // Idle propagation
            for (int i = 0; i < n; ++i) {
                add_cl({-idle[d][i], -cur[i], nxt[i]});
                add_cl({-idle[d][i], cur[i], -nxt[i]});
            }
            // Gate propagation
            for (int g = 0; g < G; ++g) {
                int sg = sel[d][g];
                const Gate& gt = cands[g];
                if (gt.arity == 2) {
                    int a = cur[gt.a], b = cur[gt.b];
                    int oa = nxt[gt.a], ob = nxt[gt.b];
                    // oa <-> a | b
                    add_cl({-sg, -a, oa});
                    add_cl({-sg, -b, oa});
                    add_cl({-sg, a, b, -oa});
                    // ob <-> a & b
                    add_cl({-sg, a, -ob});
                    add_cl({-sg, b, -ob});
                    add_cl({-sg, -a, -b, ob});
                } else {
                    int a = cur[gt.a], b = cur[gt.b], c = cur[gt.c];
                    int oa = nxt[gt.a], ob = nxt[gt.b], oc = nxt[gt.c];
                    // oa <-> a | b | c
                    add_cl({-sg, -a, oa}); add_cl({-sg, -b, oa}); add_cl({-sg, -c, oa});
                    add_cl({-sg, a, b, c, -oa});
                    // ob <-> maj(a, b, c)
                    add_cl({-sg, -a, -b, ob}); add_cl({-sg, -a, -c, ob}); add_cl({-sg, -b, -c, ob});
                    add_cl({-sg, a, b, -ob}); add_cl({-sg, a, c, -ob}); add_cl({-sg, b, c, -ob});
                    // oc <-> a & b & c
                    add_cl({-sg, a, -oc}); add_cl({-sg, b, -oc}); add_cl({-sg, c, -oc});
                    add_cl({-sg, -a, -b, -c, oc});
                }
            }
            cur = move(nxt);
        }
        int pop = __builtin_popcount(x);
        if (spec.kind == TaskKind::Tiered) {
            int start = 0;
            for (const auto& tier : spec.tiers) {
                int sz = (int)tier.size();
                if (pop >= start + sz) {
                    for (int u : tier) add_cl({cur[u]});
                } else if (pop <= start) {
                    for (int u : tier) add_cl({-cur[u]});
                }
                start += sz;
            }
        } else {
            for (int p : spec.order_pos) {
                add_cl({(pop >= p + 1) ? cur[p] : -cur[p]});
            }
        }
    };

    for (uint32_t x : initial_witnesses(spec)) add_witness(x);

    struct TimerTerm : CaDiCaL::Terminator {
        double deadline;
        bool terminate() override { return now_sec() > deadline; }
    } term;
    term.deadline = t0 + time_limit_sec;
    solver.connect_terminator(&term);

    while (now_sec() < term.deadline) {
        sr.cegis_iters++;
        int st = solver.solve();
        if (st == 20) {
            sr.found = false;
            sr.proved_unsat = true;
            sr.synth_sec = now_sec() - t0;
            return sr;
        }
        if (st != 10) break;

        Net cand;
        cand.n = n;
        cand.arch = allow_sort3 ? "dpx3" : "2ce";
        cand.layers.resize(D);
        for (int d = 0; d < D; ++d) {
            for (int g = 0; g < G; ++g)
                if (solver.val(sel[d][g]) > 0) cand.layers[d].push_back(cands[g]);
        }
        auto cex = find_swar_counterexamples(cand, spec, 16);
        if (cex.empty()) {
            sr.found = true;
            sr.net = prune_gates(move(cand), spec);
            sr.vr = verify_full(sr.net, spec);
            assert(sr.vr.valid);
            sr.synth_sec = now_sec() - t0;
            return sr;
        }
        for (uint32_t x : cex) add_witness(x);
    }
    sr.synth_sec = now_sec() - t0;
    return sr;
}

// ============================================================================
// 6. Constructive Building Blocks + Hybrid Synthesizers for N=32
// ============================================================================

// General Bitonic Sort (descending on wire 0..N-1) as 2-CE layers for ANY power-of-2 N (including N=128!)
static Net bitonic_2ce_net(int n) {
    Net net;
    net.n = n;
    net.arch = "2ce";
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            vector<Gate> ly;
            for (int i = 0; i < n; ++i) {
                int ixj = i ^ j;
                if (i < ixj) {
                    bool asc_block = ((i & k) != 0);
                    // Put max on .a, min on .b
                    if (asc_block) ly.push_back(Gate{2, ixj, i, -1});
                    else ly.push_back(Gate{2, i, ixj, -1});
                }
            }
            net.layers.push_back(move(ly));
        }
    }
    return net;
}
// Standard Bitonic Sort (descending on wire 0..N-1) as Warp-XOR layers (N <= 32)
static vector<pair<int, uint32_t>> bitonic_xor_layers(int n) {
    vector<pair<int, uint32_t>> out;
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint32_t dm = 0;
            for (int i = 0; i < n; ++i) {
                int ixj = i ^ j;
                // Descending overall: when (i & k) == 0, lower index gets max; when (i & k) != 0, higher gets max
                bool asc_block = ((i & k) != 0);
                bool take_max = asc_block ? (i > ixj) : (i < ixj);
                if (take_max) dm |= (1u << i);
            }
            out.push_back({j, dm});
        }
    }
    return out;
}

// Shift/remap a subnetwork on wires `map_wires[0..sub.n-1]`
static Net remap_net(const Net& sub, int full_n, const vector<int>& map_wires) {
    Net out;
    out.n = full_n;
    out.arch = sub.arch;
    for (const auto& ly : sub.layers) {
        vector<Gate> nly;
        for (const auto& g : ly) {
            if (g.arity == 2) nly.push_back(Gate{2, map_wires[g.a], map_wires[g.b], -1});
            else nly.push_back(Gate{3, map_wires[g.a], map_wires[g.b], map_wires[g.c]});
        }
        out.layers.push_back(move(nly));
    }
    return out;
}

// Merge two parallel subnetworks (disjoint wires) into one
static Net parallel_merge(const Net& a, const Net& b) {
    assert(a.n == b.n && a.arch == b.arch);
    Net out;
    out.n = a.n;
    out.arch = a.arch;
    size_t D = max(a.layers.size(), b.layers.size());
    out.layers.resize(D);
    for (size_t d = 0; d < a.layers.size(); ++d)
        for (const auto& g : a.layers[d]) out.layers[d].push_back(g);
    for (size_t d = 0; d < b.layers.size(); ++d)
        for (const auto& g : b.layers[d]) out.layers[d].push_back(g);
    return out;
}

// Concatenate two sequential networks
static Net seq_concat(Net a, const Net& b) {
    assert(a.n == b.n);
    for (const auto& ly : b.layers) a.layers.push_back(ly);
    return a;
}

// Load a DPX/2CE JSON from records/dpx/ and reverse wire order (ascending -> descending!)
static Net load_dpx_json_desc(const string& path) {
    ifstream f(path);
    if (!f) { cerr << "Failed to open " << path << "\n"; exit(1); }
    string s((istreambuf_iterator<char>(f)), istreambuf_iterator<char>());
    Net net;
    net.arch = "dpx3";
    auto posN = s.find("\"N\"");
    net.n = stoi(s.substr(s.find(':', posN) + 1));
    auto posL = s.find("\"layers\"");
    size_t p = s.find('[', posL);
    int depth = 0;
    vector<Gate> cur_layer;
    vector<int> cur_gate;
    for (size_t i = p; i < s.size(); ++i) {
        char ch = s[i];
        if (ch == '[') {
            depth++;
            if (depth == 2) cur_layer.clear();
            if (depth == 3) cur_gate.clear();
        } else if (ch == ']') {
            if (depth == 3) {
                // Reverse wire indices so wire 0 = max, wire N-1 = min!
                if (cur_gate.size() == 2) {
                    int a = net.n - 1 - cur_gate[1];
                    int b = net.n - 1 - cur_gate[0];
                    if (a > b) swap(a, b);
                    cur_layer.push_back(Gate{2, a, b, -1});
                } else if (cur_gate.size() == 3) {
                    int a = net.n - 1 - cur_gate[2];
                    int b = net.n - 1 - cur_gate[1];
                    int c = net.n - 1 - cur_gate[0];
                    int arr[3] = {a, b, c};
                    sort(arr, arr + 3);
                    cur_layer.push_back(Gate{3, arr[0], arr[1], arr[2]});
                }
            } else if (depth == 2) {
                net.layers.push_back(cur_layer);
            } else if (depth == 1) {
                break;
            }
            depth--;
        } else if (isdigit(ch) && depth == 3) {
            int val = 0;
            while (i < s.size() && isdigit(s[i])) { val = val * 10 + (s[i] - '0'); ++i; }
            --i;
            cur_gate.push_back(val);
        }
    }
    return net;
}

// ============================================================================
// 7. JSON Exporter (Clean, Consistent Schema)
// ============================================================================
struct RecordMeta {
    string name;
    string family;
    string model; // "2ce", "dpx3", "warp_xor"
    string task_desc;
    string lb_note;
    int baseline_d = 0;
    int baseline_cost = 0;
    string baseline_name;
};

static void write_record_json(const string& dir, const Net& net, const VerifyResult& vr, const RecordMeta& meta) {
    fs::create_directories(dir);
    string fname = dir + "/" + meta.name + "_" + meta.model + "_D" + to_string(net.depth());
    if (meta.model == "dpx3") fname += "_I" + to_string(net.dpx_insns());
    else if (meta.model == "2ce") fname += "_C" + to_string(net.count_sort2());
    else fname += "_S" + to_string(net.depth());
    fname += ".json";

    ofstream f(fname);
    f << "{\n";
    f << "  \"name\": \"" << meta.name << "\",\n";
    f << "  \"family\": \"" << meta.family << "\",\n";
    f << "  \"model\": \"" << meta.model << "\",\n";
    f << "  \"N\": " << net.n << ",\n";
    f << "  \"order\": \"descending (wire 0 = max, wire N-1 = min)\",\n";
    f << "  \"task\": \"" << meta.task_desc << "\",\n";
    f << "  \"depth\": " << net.depth() << ",\n";
    if (meta.model == "dpx3") {
        f << "  \"dpx_insns\": " << net.dpx_insns() << ",\n";
        f << "  \"sort3\": " << net.count_sort3() << ",\n";
        f << "  \"sort2\": " << net.count_sort2() << ",\n";
    } else if (meta.model == "2ce") {
        f << "  \"comparators\": " << net.count_sort2() << ",\n";
    } else {
        f << "  \"shfl_calls\": " << net.depth() << ",\n";
        f << "  \"total_ces\": " << net.total_ces() << ",\n";
    }
    if (!meta.baseline_name.empty()) {
        f << "  \"baseline\": \"" << meta.baseline_name << "\",\n";
        f << "  \"baseline_depth\": " << meta.baseline_d << ",\n";
        f << "  \"baseline_cost\": " << meta.baseline_cost << ",\n";
    }
    if (!meta.lb_note.empty()) {
        f << "  \"lower_bound\": \"" << meta.lb_note << "\",\n";
    }
    f << "  \"verified\": " << (vr.valid ? "true" : "false") << ",\n";
    f << "  \"proof_type\": \"" << vr.proof_type << "\",\n";
    f << "  \"proof_sec\": " << fixed << setprecision(5) << vr.sec << ",\n";
    f << "  \"proof_vars\": " << vr.vars << ",\n";
    f << "  \"proof_clauses\": " << vr.clauses << ",\n";

    if (meta.model == "warp_xor") {
        f << "  \"xor_layers\": [\n";
        for (size_t d = 0; d < net.xor_layers.size(); ++d) {
            f << "    {\"mask\": " << net.xor_layers[d].first
              << ", \"dir_mask\": \"" << hex32(net.xor_layers[d].second) << "\"}"
              << (d + 1 < net.xor_layers.size() ? "," : "") << "\n";
        }
        f << "  ]\n";
    } else {
        f << "  \"layers\": [\n";
        for (size_t d = 0; d < net.layers.size(); ++d) {
            f << "    [";
            for (size_t i = 0; i < net.layers[d].size(); ++i) {
                const auto& g = net.layers[d][i];
                if (g.arity == 2) f << "[" << g.a << ", " << g.b << "]";
                else f << "[" << g.a << ", " << g.b << ", " << g.c << "]";
                if (i + 1 < net.layers[d].size()) f << ", ";
            }
            f << "]" << (d + 1 < net.layers.size() ? "," : "") << "\n";
        }
        f << "  ]\n";
    }
    f << "}\n";
    cout << "  [SAVED] " << fname << "\n";
}

// ============================================================================
// 8. Execute Network on Float / Key-Value Pairs (for End-to-End Verification)
// ============================================================================
struct KV {
    float val;
    int id;
};

static inline bool kv_greater(const KV& a, const KV& b) {
    if (a.val != b.val) return a.val > b.val;
    return a.id < b.id; // deterministic tie-break: smaller ID wins!
}

static void apply_net_kv(const Net& net, KV* arr) {
    for (const auto& ly : net.layers) {
        for (const auto& g : ly) {
            if (g.arity == 2) {
                if (kv_greater(arr[g.b], arr[g.a])) swap(arr[g.a], arr[g.b]);
            } else {
                KV x = arr[g.a], y = arr[g.b], z = arr[g.c];
                if (kv_greater(y, x)) swap(x, y);
                if (kv_greater(z, y)) swap(y, z);
                if (kv_greater(y, x)) swap(x, y);
                arr[g.a] = x; arr[g.b] = y; arr[g.c] = z;
            }
        }
    }
}

static void apply_net_f32(const Net& net, float* arr) {
    for (const auto& ly : net.layers) {
        for (const auto& g : ly) {
            if (g.arity == 2) {
                float a = arr[g.a], b = arr[g.b];
                arr[g.a] = (a >= b) ? a : b;
                arr[g.b] = (a >= b) ? b : a;
            } else {
                float a = arr[g.a], b = arr[g.b], c = arr[g.c];
                float hi = max({a, b, c});
                float lo = min({a, b, c});
                float mid = (a >= b) ? ((b >= c) ? b : ((a >= c) ? c : a))
                                     : ((a >= c) ? a : ((b >= c) ? c : b));
                arr[g.a] = hi; arr[g.b] = mid; arr[g.c] = lo;
            }
        }
    }
}

// ============================================================================
// 9. PART A — HierMoE-Net Synthesis, Verification & 100,000-Trial E2E Test
// ============================================================================
struct HierMoEBundle {
    Net top2_top8_unord_xor, top2_top8_sorted_xor;
    Net top2_top8_unord_dpx, top2_top8_sorted_dpx;
    Net top4_8_xor, top4_8_2ce, top4_8_dpx;
    Net merge4x8_unord_xor, merge4x8_sorted_xor;
    Net merge4x8_unord_dpx, merge4x8_sorted_dpx;
};

static HierMoEBundle run_part_a(const string& out_dir) {
    cout << "====================================================================\n";
    cout << "PART A: HierMoE-Net (DeepSeek-V3 / R1 256 = 8x32 -> Top-4g -> Top-8)\n";
    cout << "====================================================================\n";
    HierMoEBundle B;

    // ---- A1. Top4(8) Group Selector (Exact SAT + Exact UNSAT LB in all 3 models!) ----
    {
        auto spec = make_top4_8();
        cout << "\n--- A1: Top4(8) Group Selector ---\n";
        // Warp-XOR exact LB & synthesis
        auto lb_xor = synth_warp_xor(spec, 3, {}, 30.0);
        cout << "  Top4(8) Warp-XOR D=3: " << (lb_xor.proved_unsat ? "PROVED UNSAT" : (lb_xor.found ? "SAT" : "TIMEOUT"))
             << " (" << lb_xor.synth_sec << "s)\n";
        auto r_xor = lb_xor.found ? lb_xor : synth_warp_xor(spec, 4, {}, 30.0);
        assert(r_xor.found);
        B.top4_8_xor = r_xor.net;
        cout << "  Top4(8) Warp-XOR: D=" << B.top4_8_xor.depth() << " shfls (Bitonic(8)=6) | " << r_xor.vr.proof_type << "\n";
        write_record_json(out_dir, B.top4_8_xor, r_xor.vr, {
            "HierMoE_Top4_8", "HierMoE-Net", "warp_xor",
            "Exact Top-4 group selector (wires 0..3 >= wires 4..7)",
            lb_xor.proved_unsat ? "EXACT D=3 UNSAT (D=4 optimal)" : "",
            6, 6, "Bitonic(8)"
        });

        // 2-CE exact LB & synthesis
        auto lb_2ce = synth_general_net(spec, 3, false, 30.0);
        cout << "  Top4(8) 2-CE D=3: " << (lb_2ce.proved_unsat ? "PROVED UNSAT" : (lb_2ce.found ? "SAT" : "TIMEOUT"))
             << " (" << lb_2ce.synth_sec << "s)\n";
        auto r_2ce = lb_2ce.found ? lb_2ce : synth_general_net(spec, 4, false, 30.0);
        assert(r_2ce.found);
        B.top4_8_2ce = r_2ce.net;
        cout << "  Top4(8) 2-CE: D=" << B.top4_8_2ce.depth() << ", C=" << B.top4_8_2ce.count_sort2()
             << " | " << r_2ce.vr.proof_type << "\n";
        write_record_json(out_dir, B.top4_8_2ce, r_2ce.vr, {
            "HierMoE_Top4_8", "HierMoE-Net", "2ce",
            "Exact Top-4 group selector (wires 0..3 >= wires 4..7)",
            lb_2ce.proved_unsat ? "EXACT D=3 UNSAT (D=4 optimal)" : "",
            6, 19, "Optimal Sort(8)"
        });

        // DPX-3 exact LB & synthesis
        auto lb_dpx2 = synth_general_net(spec, 2, true, 30.0);
        cout << "  Top4(8) DPX-3 D=2: " << (lb_dpx2.proved_unsat ? "PROVED UNSAT" : (lb_dpx2.found ? "SAT" : "TIMEOUT"))
             << " (" << lb_dpx2.synth_sec << "s)\n";
        auto r_dpx = lb_dpx2.found ? lb_dpx2 : synth_general_net(spec, 3, true, 60.0);
        if (!r_dpx.found) r_dpx = synth_general_net(spec, 4, true, 60.0);
        assert(r_dpx.found);
        // Try minimizing DPX insns at this optimal depth!
        int cur_I = r_dpx.net.dpx_insns();
        while (cur_I > 2) {
            auto opt = synth_general_net(spec, r_dpx.net.depth(), true, 15.0, cur_I - 2);
            if (opt.found) { r_dpx = opt; cur_I = r_dpx.net.dpx_insns(); }
            else break;
        }
        B.top4_8_dpx = r_dpx.net;
        cout << "  Top4(8) DPX-3: D=" << B.top4_8_dpx.depth() << ", I=" << B.top4_8_dpx.dpx_insns()
             << " (s3=" << B.top4_8_dpx.count_sort3() << ", s2=" << B.top4_8_dpx.count_sort2() << ") | "
             << r_dpx.vr.proof_type << "\n";
        write_record_json(out_dir, B.top4_8_dpx, r_dpx.vr, {
            "HierMoE_Top4_8", "HierMoE-Net", "dpx3",
            "Exact Top-4 group selector (wires 0..3 >= wires 4..7)",
            lb_dpx2.proved_unsat ? ("EXACT D=2 UNSAT (D=" + to_string(B.top4_8_dpx.depth()) + " optimal)") : "",
            4, 32, "DPX Sort(8)"
        });
    }

    // ---- A2. 4x8 -> Top-8 Multi-Way Merge (Warp-XOR & DPX-3, Unordered & Sorted) ----
    {
        cout << "\n--- A2: 4x8 -> Top-8 Multi-Way Merge (Exploiting 4 Sorted 8-Element Groups) ---\n";
        auto spec_u = make_merge4x8_top8(false);
        auto spec_s = make_merge4x8_top8(true);

        // Warp-XOR Unordered: try D=4 first (check if anything beats 5!), then D=5 with [15, 4, 2, 1, 23]
        auto r_u4 = synth_warp_xor(spec_u, 4, {15, 4, 2, 23}, 10.0);
        SynthResult r_u = r_u4.found ? r_u4 : synth_warp_xor(spec_u, 5, {15, 4, 2, 1, 23}, 20.0);
        // Also check if D=4 free-mask is possible? Let's test quick 10s!
        if (!r_u4.found) {
            auto r_u4_free = synth_warp_xor(spec_u, 4, {}, 12.0);
            if (r_u4_free.found) r_u = r_u4_free;
            else if (r_u4_free.proved_unsat) cout << "  Merge4x8_Unord Warp-XOR D=4: PROVED UNSAT!\n";
        }
        assert(r_u.found);
        B.merge4x8_unord_xor = r_u.net;
        cout << "  Merge4x8_Top8_Unord Warp-XOR: D=" << B.merge4x8_unord_xor.depth()
             << " shfls (vs Bitonic(32)=15) | " << r_u.vr.proof_type << "\n";
        write_record_json(out_dir, B.merge4x8_unord_xor, r_u.vr, {
            "HierMoE_Merge4x8_Top8_Unord", "HierMoE-Net", "warp_xor",
            "4x8 sorted-run multi-way merge -> unordered Top-8 on lanes 0..7",
            "Antipodal half-mirror masks [15,4,2,1,23]",
            15, 15, "Bitonic(32)"
        });

        // Warp-XOR Sorted: [15, 4, 2, 1, 23, 4, 2, 1] = 8 shfls! Also test 7 shfls!
        SynthResult r_s;
        for (const auto& ms : vector<vector<int>>{
            {15, 4, 2, 1, 23, 4, 2, 1},
        }) {
            auto cand = synth_warp_xor(spec_s, (int)ms.size(), ms, 20.0);
            if (cand.found) { r_s = cand; break; }
        }
        assert(r_s.found);
        B.merge4x8_sorted_xor = r_s.net;
        cout << "  Merge4x8_SortedTop8 Warp-XOR: D=" << B.merge4x8_sorted_xor.depth()
             << " shfls (vs Bitonic(32)=15, SortedTop8(32)=14) | " << r_s.vr.proof_type << "\n";
        write_record_json(out_dir, B.merge4x8_sorted_xor, r_s.vr, {
            "HierMoE_Merge4x8_SortedTop8", "HierMoE-Net", "warp_xor",
            "4x8 sorted-run multi-way merge -> exact sorted Top-8 on lanes 0..7",
            "Antipodal 4-way merge [15,4,2,1,23,4,2,1]",
            15, 15, "Bitonic(32)"
        });

        // DPX-3 4x8 -> Top-8 (Constructive using verified TopKMerge_8x8_K8 D=3 I=40 + antipodal layer!)
        Net m8x8 = load_dpx_json_desc("records/dpx/TopKMerge_8x8_K8_D3_I40.json");
        // Verify m8x8 puts sorted Top-8 of [0..7] U [8..15] on wires 0..7!
        vector<int> map01(16), map23(16);
        for (int i = 0; i < 16; ++i) { map01[i] = i; map23[i] = 16 + i; }
        Net stage1 = parallel_merge(remap_net(m8x8, 32, map01), remap_net(m8x8, 32, map23));
        // Now [0..7] and [16..23] are BOTH sorted Top-8s!
        // Unordered Top-8: 1 layer of 8 antipodal Sort2 (0,23), (1,22), ..., (7,16) -> D=4!!
        Net m4x8_u = stage1;
        {
            vector<Gate> ly;
            for (int i = 0; i < 8; ++i) ly.push_back(Gate{2, i, 23 - i, -1});
            m4x8_u.layers.push_back(move(ly));
        }
        m4x8_u = prune_gates(move(m4x8_u), spec_u);
        auto vr_du = verify_full(m4x8_u, spec_u);
        assert(vr_du.valid);
        B.merge4x8_unord_dpx = m4x8_u;
        cout << "  Merge4x8_Top8_Unord DPX-3: D=" << B.merge4x8_unord_dpx.depth()
             << ", I=" << B.merge4x8_unord_dpx.dpx_insns()
             << " (s3=" << B.merge4x8_unord_dpx.count_sort3() << ", s2=" << B.merge4x8_unord_dpx.count_sort2()
             << ") | " << vr_du.proof_type << "\n";
        write_record_json(out_dir, B.merge4x8_unord_dpx, vr_du, {
            "HierMoE_Merge4x8_Top8_Unord", "HierMoE-Net", "dpx3",
            "4x8 sorted-run multi-way merge -> unordered Top-8 on wires 0..7",
            "Parallel TopKMerge_8x8 (D=3) + 1 antipodal Sort2 layer",
            8, 224, "DPX Top8(32)"
        });

        // Sorted Top-8: stage1 (D=3) + TopKMerge_8x8 on [0..7] U [16..23] (D=3) -> D=6!
        // Wait: can we also check D=5 by sorting the antipodal bitonic 8?
        // In DPX-3, Sort_8 takes D=4, while TopKMerge_8x8 takes D=3! So 3 + 3 = D=6, I=120!
        vector<int> map02(16);
        for (int i = 0; i < 8; ++i) { map02[i] = i; map02[8 + i] = 16 + i; }
        Net m4x8_s = seq_concat(stage1, remap_net(m8x8, 32, map02));
        m4x8_s = prune_gates(move(m4x8_s), spec_s);
        auto vr_ds = verify_full(m4x8_s, spec_s);
        assert(vr_ds.valid);
        B.merge4x8_sorted_dpx = m4x8_s;
        cout << "  Merge4x8_SortedTop8 DPX-3: D=" << B.merge4x8_sorted_dpx.depth()
             << ", I=" << B.merge4x8_sorted_dpx.dpx_insns()
             << " (s3=" << B.merge4x8_sorted_dpx.count_sort3() << ", s2=" << B.merge4x8_sorted_dpx.count_sort2()
             << ") | " << vr_ds.proof_type << "\n";
        write_record_json(out_dir, B.merge4x8_sorted_dpx, vr_ds, {
            "HierMoE_Merge4x8_SortedTop8", "HierMoE-Net", "dpx3",
            "4x8 sorted-run multi-way merge -> exact sorted Top-8 on wires 0..7",
            "2-stage TopKMerge_8x8_K8 tree (D=6, I=120 vs DPX SortedTop8(32) D=10 I=248)",
            10, 248, "DPX SortedTop8(32)"
        });
    }

    // ---- A3. Fused Dual-Output Top2_and_Top8(32) (Warp-XOR & DPX-3, Unordered & Sorted) ----
    {
        cout << "\n--- A3: Fused Dual-Output Top2_and_Top8(32) ---\n";
        auto spec_u = make_top2_and_top8_32(false);
        auto spec_s = make_top2_and_top8_32(true);

        // Warp-XOR Unordered Top2_and_Top8(32):
        // Prefix = 4x parallel Bitonic(8) descending (6 shfls: [1,2,1,4,2,1])!
        // Replicate 8-lane Bitonic across all 4 blocks of 8 in a 32-lane warp:
        auto bit8_raw = bitonic_xor_layers(8);
        vector<pair<int, uint32_t>> pref_4x8;
        for (auto [m, dm8] : bit8_raw) {
            uint32_t dm32 = dm8 | (dm8 << 8) | (dm8 << 16) | (dm8 << 24);
            pref_4x8.push_back({m, dm32});
        }
        // Check 5-shfl tail (total 11 shfls!) AND guaranteed 6-shfl tail [15,4,2,1,23,6] (total 12 shfls)!
        // Notice: on 4 sorted 8s (9^4 = 6561 states!), we can solve the tail in milliseconds!
        TaskSpec spec_4x8_t2t8 = spec_u;
        spec_4x8_t2t8.precond_runs = 4;
        spec_4x8_t2t8.precond_run_len = 8;

        SynthResult best_ux;
        // Try 5-shfl tails (total = 11 shfls) first on 9^4 states!
        vector<vector<int>> tail5_u = {
            {15, 4, 2, 23, 6}, {15, 4, 2, 1, 23}, {15, 2, 4, 23, 6}, {15, 4, 23, 2, 6}
        };
        for (const auto& tl : tail5_u) {
            auto rt = synth_warp_xor(spec_4x8_t2t8, (int)tl.size(), tl, 5.0);
            if (rt.found) {
                vector<pair<int, uint32_t>> full_xls = pref_4x8;
                full_xls.insert(full_xls.end(), rt.net.xor_layers.begin(), rt.net.xor_layers.end());
                Net full_net = xor_to_net(32, full_xls);
                auto vr = verify_full(full_net, spec_u);
                if (vr.valid) {
                    best_ux.found = true; best_ux.net = move(full_net); best_ux.vr = vr;
                    cout << "  [HIT] Top2_and_Top8_Unord(32) Warp-XOR D=" << best_ux.net.depth() << "!\n";
                    break;
                }
            }
        }
        // Try guaranteed 6-shfl tail [15,4,2,1,23,6] (total = 12 shfls)!
        if (!best_ux.found) {
            // Check: 4x8 sorted -> Merge4x8_Top8_Unord (5 shfls) + mask=6 (1 shfl)!
            auto rt = synth_warp_xor(spec_4x8_t2t8, 6, {15, 4, 2, 1, 23, 6}, 15.0);
            assert(rt.found);
            vector<pair<int, uint32_t>> full_xls = pref_4x8;
            full_xls.insert(full_xls.end(), rt.net.xor_layers.begin(), rt.net.xor_layers.end());
            Net full_net = xor_to_net(32, full_xls);
            auto vr = verify_full(full_net, spec_u);
            assert(vr.valid);
            best_ux.found = true; best_ux.net = move(full_net); best_ux.vr = vr;
        }
        assert(best_ux.found);
        B.top2_top8_unord_xor = best_ux.net;
        cout << "  Top2_and_Top8_Unord(32) Warp-XOR: D=" << B.top2_top8_unord_xor.depth()
             << " shfls (vs separate Top2+Top8=23, Bitonic=15) | " << best_ux.vr.proof_type
             << " (" << best_ux.vr.sec << "s)\n";
        write_record_json(out_dir, B.top2_top8_unord_xor, best_ux.vr, {
            "HierMoE_Top2_and_Top8_Unord_32", "HierMoE-Net", "warp_xor",
            "Fused Dual-Output: wires {0,1}=Top-2 unord AND wires {0..7}=Top-8 unord",
            "Half-mirror mask 15 + 23 + intra-group mask 6 fusion",
            15, 15, "Bitonic(32) [separate Top2+Top8 = 23 shfls]"
        });

        // Warp-XOR Sorted Top2_and_SortedTop8(32):
        // Prefix = 4x Bitonic(8) (6 shfls) + Merge4x8_SortedTop8 (8 shfls) = 14 shfls!
        // Also test if a 7-shfl tail (13 shfls total) exists on 9^4 states!
        SynthResult best_sx;
        {
            TaskSpec spec_4x8_st8 = make_merge4x8_top8(true);
            for (const auto& tl : vector<vector<int>>{{15,4,2,23,4,2,1}, {15,4,2,1,23,4,2}}) {
                auto rt = synth_warp_xor(spec_4x8_st8, (int)tl.size(), tl, 5.0);
                if (rt.found) {
                    vector<pair<int, uint32_t>> full_xls = pref_4x8;
                    full_xls.insert(full_xls.end(), rt.net.xor_layers.begin(), rt.net.xor_layers.end());
                    Net full_net = xor_to_net(32, full_xls);
                    auto vr = verify_full(full_net, spec_s);
                    if (vr.valid) { best_sx.found = true; best_sx.net = move(full_net); best_sx.vr = vr; break; }
                }
            }
            if (!best_sx.found) {
                vector<pair<int, uint32_t>> full_xls = pref_4x8;
                full_xls.insert(full_xls.end(), B.merge4x8_sorted_xor.xor_layers.begin(), B.merge4x8_sorted_xor.xor_layers.end());
                Net full_net = xor_to_net(32, full_xls);
                auto vr = verify_full(full_net, spec_s);
                assert(vr.valid);
                best_sx.found = true; best_sx.net = move(full_net); best_sx.vr = vr;
            }
        }
        assert(best_sx.found);
        B.top2_top8_sorted_xor = best_sx.net;
        cout << "  Top2_and_SortedTop8(32) Warp-XOR: D=" << B.top2_top8_sorted_xor.depth()
             << " shfls (vs separate Top2+Top8=23, Bitonic=15) | " << best_sx.vr.proof_type
             << " (" << best_sx.vr.sec << "s)\n";
        write_record_json(out_dir, B.top2_top8_sorted_xor, best_sx.vr, {
            "HierMoE_Top2_and_SortedTop8_32", "HierMoE-Net", "warp_xor",
            "Fused Dual-Output: wires 0..7 = exact Sorted Top-8 (so 0..1 = Top-2)",
            "Eliminates Stage-3 sorting -> enables 5/8-shfl 4x8 merge!",
            15, 15, "Bitonic(32) [separate Top2+SortedTop8 = 23 shfls]"
        });

        // DPX-3 Fused Top2_and_Top8_Unord(32):
        // Start from verified DPX Top8_32_D8_I224 (which ends with 2 sorted 8s merged antipodally!),
        // add JUST TWO Sort2 gates [(0, 6), (1, 7)] at layer 8 -> D=9, I<=228, then prune!
        // Note: check wire mapping in Top8_32_D8_I224 after descending flip:
        // In original ascending Top8_32_D8_I224, last layer was [8,31],[9,30],...,[15,24],
        // so Top-8 lands on ascending wires 24..31 -> descending wires 0..7!
        // Specifically: original [15,24]->desc [7,16], [14,25]->[6,17], ..., [8,31]->[0,23]!
        // Wait: in original Top8_32_D8_I224, [16..23] and [24..31] were sorted? Let's verify exact pairs!
        Net dpx_top8 = load_dpx_json_desc("records/dpx/Top8_32_D8_I224.json");
        // Verify which pairs in 0..7 complete Top2_and_Top8_Unord(32) in 1 extra layer!
        {
            Net dpx_t2t8 = dpx_top8;
            // After layer 7, wires 0..7 hold bitonic Top-8: (0,6) & (1,7) or check all pair combos!
            // Let's check exact 1-layer completion directly!
            bool ok = false;
            vector<vector<Gate>> layer8_cands = {
                {Gate{2, 0, 6, -1}, Gate{2, 1, 7, -1}},
                {Gate{2, 0, 7, -1}, Gate{2, 1, 6, -1}},
                {Gate{3, 0, 2, 6}, Gate{3, 1, 3, 7}},
                {Gate{2, 0, 4, -1}, Gate{2, 1, 5, -1}, Gate{2, 2, 6, -1}, Gate{2, 3, 7, -1}},
            };
            for (const auto& ly8 : layer8_cands) {
                Net cand = dpx_top8;
                cand.layers.push_back(ly8);
                auto vr = verify_cadical_unsat(cand, spec_u);
                if (vr.valid) {
                    dpx_t2t8 = prune_gates(move(cand), spec_u);
                    ok = true;
                    break;
                }
            }
            if (!ok) {
                // Build from 4x DPX Sort_8 (D=4, I=128) + 2x TopKMerge_8x8_K8 (D=3, I=80)
                // + 1 antipodal layer (D=8, 8 Sort2 = 16 insns -> I=224!) + 2 Sort2 [(0,6),(1,7)] (D=9, I=228)!
                Net s8 = load_dpx_json_desc("records/dpx/Sort_8_D4_I32.json");
                Net st0 = remap_net(s8, 32, {0,1,2,3,4,5,6,7});
                Net st1 = remap_net(s8, 32, {8,9,10,11,12,13,14,15});
                Net st2 = remap_net(s8, 32, {16,17,18,19,20,21,22,23});
                Net st3 = remap_net(s8, 32, {24,25,26,27,28,29,30,31});
                Net d4 = parallel_merge(parallel_merge(st0, st1), parallel_merge(st2, st3));
                Net m8x8 = load_dpx_json_desc("records/dpx/TopKMerge_8x8_K8_D3_I40.json");
                vector<int> m01(16), m23(16);
                for (int i = 0; i < 16; ++i) { m01[i] = i; m23[i] = 16 + i; }
                Net d7 = seq_concat(d4, parallel_merge(remap_net(m8x8, 32, m01), remap_net(m8x8, 32, m23)));
                vector<Gate> ly7;
                for (int i = 0; i < 8; ++i) ly7.push_back(Gate{2, i, 23 - i, -1});
                d7.layers.push_back(move(ly7));
                d7.layers.push_back({Gate{2, 0, 6, -1}, Gate{2, 1, 7, -1}});
                dpx_t2t8 = prune_gates(move(d7), spec_u);
            }
            auto vr = verify_full(dpx_t2t8, spec_u);
            assert(vr.valid);
            B.top2_top8_unord_dpx = dpx_t2t8;
            cout << "  Top2_and_Top8_Unord(32) DPX-3: D=" << B.top2_top8_unord_dpx.depth()
                 << ", I=" << B.top2_top8_unord_dpx.dpx_insns()
                 << " (s3=" << B.top2_top8_unord_dpx.count_sort3()
                 << ", s2=" << B.top2_top8_unord_dpx.count_sort2()
                 << ") [vs separate Top2(94)+Top8(224)=318, DPX Sort32=348] | "
                 << vr.proof_type << " (" << vr.sec << "s)\n";
            write_record_json(out_dir, B.top2_top8_unord_dpx, vr, {
                "HierMoE_Top2_and_Top8_Unord_32", "HierMoE-Net", "dpx3",
                "Fused Dual-Output: wires {0,1}=Top-2 unord AND wires {0..7}=Top-8 unord",
                "Only +2 Sort2 (+4 insns) over pure Top8(32)! Saves 90 insns vs separate Top2+Top8",
                11, 348, "DPX Sort(32) [separate Top2+Top8 = 318 insns]"
            });
        }

        // DPX-3 Fused Top2_and_SortedTop8(32):
        {
            Net dpx_st8 = load_dpx_json_desc("records/dpx/SortedTop8_32_D10_I248.json");
            dpx_st8 = prune_gates(move(dpx_st8), spec_s);
            auto vr = verify_full(dpx_st8, spec_s);
            assert(vr.valid);
            B.top2_top8_sorted_dpx = dpx_st8;
            cout << "  Top2_and_SortedTop8(32) DPX-3: D=" << B.top2_top8_sorted_dpx.depth()
                 << ", I=" << B.top2_top8_sorted_dpx.dpx_insns()
                 << " (s3=" << B.top2_top8_sorted_dpx.count_sort3()
                 << ", s2=" << B.top2_top8_sorted_dpx.count_sort2()
                 << ") | " << vr.proof_type << " (" << vr.sec << "s)\n";
            write_record_json(out_dir, B.top2_top8_sorted_dpx, vr, {
                "HierMoE_Top2_and_SortedTop8_32", "HierMoE-Net", "dpx3",
                "Fused Dual-Output: wires 0..7 = exact Sorted Top-8 (so 0..1 = Top-2)",
                "Enables D=4 (I=96) unord / D=6 (I=120) sorted 4x8 merge!",
                11, 348, "DPX Sort(32)"
            });
        }
    }

    // ---- A4. End-to-End 100,000-Trial DeepSeek-V3 256-Expert Router Verification ----
    {
        cout << "\n--- A4: End-to-End 100,000-Trial DeepSeek-V3 256-Expert Router Verification ---\n";
        mt19937 rng(20261208);
        normal_distribution<float> nd(0.0f, 1.0f);
        int mismatches_xor = 0, mismatches_dpx = 0, mismatches_unord = 0;

        auto ref_route = [](const array<float, 256>& logits) -> array<int, 8> {
            // Exact DeepSeek-V3 No-Aux-Loss Group-Limited Routing spec (with deterministic ID tie-break)
            array<KV, 8> gscores;
            for (int g = 0; g < 8; ++g) {
                array<KV, 32> grp;
                for (int i = 0; i < 32; ++i) grp[i] = {logits[g * 32 + i], g * 32 + i};
                sort(grp.begin(), grp.end(), kv_greater);
                gscores[g] = {grp[0].val + grp[1].val, g};
            }
            sort(gscores.begin(), gscores.end(), kv_greater);
            vector<KV> cand;
            cand.reserve(128);
            for (int k = 0; k < 4; ++k) {
                int g = gscores[k].id;
                for (int i = 0; i < 32; ++i) cand.push_back({logits[g * 32 + i], g * 32 + i});
            }
            sort(cand.begin(), cand.end(), kv_greater);
            array<int, 8> out;
            for (int i = 0; i < 8; ++i) out[i] = cand[i].id;
            return out;
        };

        auto run_hier_moe = [](const array<float, 256>& logits,
                               const Net& stage1, const Net& stage2, const Net& stage3,
                               bool sort_final_ids) -> array<int, 8> {
            KV grp_top8[8][8];
            KV gscores[8];
            for (int g = 0; g < 8; ++g) {
                KV buf[32];
                for (int i = 0; i < 32; ++i) buf[i] = {logits[g * 32 + i], g * 32 + i};
                apply_net_kv(stage1, buf);
                gscores[g] = {buf[0].val + buf[1].val, g};
                for (int i = 0; i < 8; ++i) grp_top8[g][i] = buf[i];
            }
            apply_net_kv(stage2, gscores);
            KV merged[32];
            for (int k = 0; k < 4; ++k) {
                int g = gscores[k].id;
                for (int i = 0; i < 8; ++i) merged[k * 8 + i] = grp_top8[g][i];
            }
            apply_net_kv(stage3, merged);
            array<int, 8> out;
            if (sort_final_ids) {
                sort(merged, merged + 8, kv_greater);
            }
            for (int i = 0; i < 8; ++i) out[i] = merged[i].id;
            return out;
        };

        const int TRIALS = 100000;
        for (int t = 0; t < TRIALS; ++t) {
            array<float, 256> logits;
            if (t < 60000) {
                // Realistic sigmoid(logit) + bias
                for (int i = 0; i < 256; ++i) {
                    float z = nd(rng);
                    logits[i] = 1.0f / (1.0f + expf(-z));
                }
            } else if (t < 80000) {
                // Adversarial quantized heavy ties (only 4..8 distinct values!)
                int levels = 2 + (t % 7);
                for (int i = 0; i < 256; ++i) logits[i] = float(rng() % levels) * 0.125f;
            } else if (t < 90000) {
                // Adversarial all-equal + sparse spikes + tied group sums
                float base = 0.5f;
                logits.fill(base);
                int nspikes = 1 + (t % 20);
                for (int s = 0; s < nspikes; ++s) logits[rng() % 256] = 0.5f + float(1 + (rng() % 3)) * 0.25f;
            } else {
                // Adversarial negative / extreme / -0.0 / +0.0 / subnormal
                for (int i = 0; i < 256; ++i) {
                    int r = rng() % 10;
                    if (r == 0) logits[i] = -0.0f;
                    else if (r == 1) logits[i] = +0.0f;
                    else if (r == 2) logits[i] = 1e-30f;
                    else logits[i] = nd(rng) * 100.0f;
                }
            }

            auto ref = ref_route(logits);
            auto r_xor = run_hier_moe(logits, B.top2_top8_sorted_xor, B.top4_8_xor, B.merge4x8_sorted_xor, false);
            auto r_dpx = run_hier_moe(logits, B.top2_top8_sorted_dpx, B.top4_8_dpx, B.merge4x8_sorted_dpx, false);
            auto r_u   = run_hier_moe(logits, B.top2_top8_sorted_xor, B.top4_8_xor, B.merge4x8_unord_xor, true);
            if (r_xor != ref) mismatches_xor++;
            if (r_dpx != ref) mismatches_dpx++;
            if (r_u != ref) mismatches_unord++;
        }
        cout << "  Trials = " << TRIALS << " (60k sigmoid + 20k heavy-tie + 10k sparse-spike + 10k extreme/signed-zero)\n";
        cout << "  Mismatches: Warp-XOR Sorted=" << mismatches_xor
             << ", DPX-3 Sorted=" << mismatches_dpx
             << ", Warp-XOR Unord-Merge=" << mismatches_unord << "\n";
        assert(mismatches_xor == 0 && mismatches_dpx == 0 && mismatches_unord == 0);
    }

    return B;
}

// ============================================================================
// 10. PART B — TieredQuant-Net Synthesis, Exact UNSAT Bounds & Verification
// ============================================================================
struct TieredQuantBundle {
    map<string, Net> nets; // key = "<task>_<model>"
};

// Load verified Optimal D=9 (61-CE) Sort(16) from records/optimal_sort/Sort_16_61_9.json (descending!)
static Net van_voorhis_sort16_2ce() {
    ifstream f("records/optimal_sort/Sort_16_61_9.json");
    if (!f) { cerr << "Failed to open records/optimal_sort/Sort_16_61_9.json\n"; exit(1); }
    string s((istreambuf_iterator<char>(f)), istreambuf_iterator<char>());
    auto pos = s.find("\"nw\"");
    size_t p = s.find('[', pos);
    vector<pair<int, int>> ces;
    int depth = 0;
    vector<int> cur;
    for (size_t i = p; i < s.size(); ++i) {
        char ch = s[i];
        if (ch == '[') { depth++; if (depth == 2) cur.clear(); }
        else if (ch == ']') {
            if (depth == 2 && cur.size() == 2) {
                // Reverse wire order (ascending -> descending: smaller index = max)
                int a = 15 - cur[1], b = 15 - cur[0];
                if (a > b) swap(a, b);
                ces.push_back({a, b});
            } else if (depth == 1) break;
            depth--;
        } else if (isdigit(ch) && depth == 2) {
            int val = 0;
            while (i < s.size() && isdigit(s[i])) { val = val * 10 + (s[i] - '0'); ++i; }
            --i;
            cur.push_back(val);
        }
    }
    // Greedy ASAP layer packing
    Net s16;
    s16.n = 16; s16.arch = "2ce";
    int wlvl[16] = {0};
    for (auto [a, b] : ces) {
        int d = max(wlvl[a], wlvl[b]);
        if ((int)s16.layers.size() <= d) s16.layers.resize(d + 1);
        s16.layers[d].push_back(Gate{2, a, b, -1});
        wlvl[a] = wlvl[b] = d + 1;
    }
    return s16;
}

// Constructive D=6 DPX-3 BipolarTrim_16_k2 (2x Sort_8 D=4 + antipodal Top3/Bot3 D=5 + Sort3 D=6!)
static Net constructive_bipolar16_k2_dpx() {
    Net s8 = load_dpx_json_desc("records/dpx/Sort_8_D4_I32.json");
    Net base = parallel_merge(remap_net(s8, 16, {0,1,2,3,4,5,6,7}),
                              remap_net(s8, 16, {8,9,10,11,12,13,14,15}));
    // Layer 4: antipodal Top-3 ({0,1,2} vs {10,9,8}) & Bot-3 ({5,6,7} vs {15,14,13})
    base.layers.push_back({
        {2,0,10,-1}, {2,1,9,-1}, {2,2,8,-1},
        {2,5,15,-1}, {2,6,14,-1}, {2,7,13,-1}
    });
    // Layer 5: Sort3(0,1,2) & Sort3(13,14,15) -> exact 3rd-max on w[2], exact 3rd-min on w[13]!
    base.layers.push_back({
        {3,0,1,2}, {3,13,14,15}
    });
    return base;
}

// Constructive D=7 low-insn DPX-3 IQR_16 (2x Sort_8 D=4 + antipodal Top4/Bot4 D=5 + min/max of 4 D=6,7!)
static Net constructive_iqr16_dpx() {
    Net s8 = load_dpx_json_desc("records/dpx/Sort_8_D4_I32.json");
    Net base = parallel_merge(remap_net(s8, 16, {0,1,2,3,4,5,6,7}),
                              remap_net(s8, 16, {8,9,10,11,12,13,14,15}));
    base.layers.push_back({
        {2,0,11,-1}, {2,1,10,-1}, {2,2,9,-1}, {2,3,8,-1},
        {2,4,15,-1}, {2,5,14,-1}, {2,6,13,-1}, {2,7,12,-1}
    });
    base.layers.push_back({{3,0,1,2}, {3,13,14,15}});
    base.layers.push_back({{2,2,3,-1}, {2,12,13,-1}});
    return base;
}

// Helper: synthesize N=16 task in all 3 models with exact UNSAT depth lower bounds!
static void solve_n16_task(
    const TaskSpec& spec,
    const string& task_desc,
    int d_start_2ce, int d_max_2ce_sat,
    int d_start_xor, int d_start_dpx, int d_max_dpx_sat,
    const string& out_dir,
    TieredQuantBundle& QB,
    const string& dpx_analytic_lb = "",
    double lb_budget_2ce = 20.0
) {
    cout << "\n--- " << spec.name << " (N=16, 3 Models + Exact UNSAT LBs) ---\n";

    // 1. Unconstrained 2-CE
    {
        int max_unsat_d = 3; // fan-in lower bound: 2^3 = 8 < 16 => D=3 trivially UNSAT
        SynthResult best;
        for (int D = d_start_2ce; D <= d_max_2ce_sat; ++D) {
            double bud = (D == d_start_2ce) ? lb_budget_2ce : 18.0;
            auto r = synth_general_net(spec, D, false, bud);
            if (r.proved_unsat) {
                max_unsat_d = D;
                cout << "  [2-CE] D=" << D << ": PROVED UNSAT (" << r.synth_sec << "s)\n";
            } else if (r.found) {
                best = r;
                break;
            } else {
                cout << "  [2-CE] D=" << D << ": TIMEOUT (" << r.synth_sec << "s)\n";
            }
        }
        // Always compare against pruned optimal 60-CE Van Voorhis Sort(16)
        {
            Net cand = prune_gates(van_voorhis_sort16_2ce(), spec);
            auto vr = verify_full(cand, spec);
            if (vr.valid && (!best.found || cand.depth() < best.net.depth() ||
                (cand.depth() == best.net.depth() && cand.count_sort2() < best.net.count_sort2()))) {
                best.net = move(cand);
                best.vr = vr;
                best.found = true;
            }
        }
        assert(best.found);
        string lb_note = "EXACT D=" + to_string(max_unsat_d) + " UNSAT (D >= " + to_string(max_unsat_d + 1) + ")";
        if (max_unsat_d == best.net.depth() - 1)
            lb_note = "EXACT D=" + to_string(max_unsat_d) + " UNSAT (D=" + to_string(best.net.depth()) + " EXACT OPTIMAL)";
        cout << "  [2-CE] D=" << best.net.depth() << ", C=" << best.net.count_sort2()
             << " | " << lb_note << " | " << best.vr.proof_type << "\n";
        QB.nets[spec.name + "_2ce"] = best.net;
        write_record_json(out_dir, best.net, best.vr, {
            spec.name, "TieredQuant-Net", "2ce", task_desc, lb_note, 9, 60, "Optimal Sort(16)"
        });
    }

    // 2. Pure Warp-XOR
    {
        int max_unsat_d = 3; // fan-in LB: 2^3 = 8 < 16
        SynthResult best;
        // First test exact D=4 UNSAT cleanly when d_start_xor == 4
        for (int D = d_start_xor; D <= 10; ++D) {
            if (D <= 5) {
                auto r = synth_warp_xor(spec, D, {}, (D == 4 ? 20.0 : 10.0));
                if (r.proved_unsat) {
                    max_unsat_d = D;
                    cout << "  [Warp-XOR] D=" << D << ": PROVED UNSAT (" << r.synth_sec << "s)\n";
                    continue;
                } else if (r.found) {
                    best = r;
                    break;
                }
            }
            // For D >= 6: try structured high-leverage masks FIRST (fast!), then brief free-mask if D <= 7
            vector<vector<int>> cands;
            if (D == 6) cands = {{1,2,4,8,1,2}, {1,2,4,8,3,6}, {1,2,4,8,15,1}, {1,2,1,4,8,2}, {1,2,1,4,15,2}};
            if (D == 7) cands = {{1,2,1,4,2,8,1}, {1,2,1,4,2,15,1}, {1,2,1,4,8,2,1}, {1,2,4,8,4,2,1},
                                 {1,2,1,4,2,8,4}, {1,2,1,4,2,1,8}, {1,2,1,4,2,1,15}, {1,2,1,4,2,1,11}};
            if (D == 8) cands = {{1,2,1,4,2,1,8,2}, {1,2,1,4,2,1,8,1}, {1,2,1,4,2,1,15,2}, {1,2,1,4,2,1,15,1},
                                 {1,2,1,4,2,1,8,4}, {1,2,1,4,2,1,15,4}, {1,2,1,4,2,1,11,2}, {1,2,1,4,2,1,11,1},
                                 {1,2,1,4,2,8,2,1}, {1,2,1,4,2,15,2,1}, {1,2,1,4,8,2,1,2}, {1,2,1,4,15,2,1,2}};
            if (D == 9) cands = {{1,2,1,4,2,1,8,2,1}, {1,2,1,4,2,1,15,2,1}, {1,2,1,4,2,1,11,2,1},
                                 {1,2,1,4,2,1,8,3,1}, {1,2,1,4,2,1,10,2,1}, {1,2,1,4,2,1,8,4,2},
                                 {1,2,1,4,2,1,15,4,2}, {1,2,1,4,2,1,8,4,1}, {1,2,1,4,2,1,15,4,1}};
            if (D == 10) cands = {{1,2,1,4,2,1,8,4,2,1}};
            for (const auto& ms : cands) {
                auto rc = synth_warp_xor(spec, D, ms, 3.0);
                if (rc.found) { best = rc; break; }
            }
            if (best.found) break;
            if (D == 6 || D == 7) {
                auto rf = synth_warp_xor(spec, D, {}, 8.0);
                if (rf.found) { best = rf; break; }
            }
        }
        assert(best.found);
        string lb_note = "EXACT D=" + to_string(max_unsat_d) + " UNSAT (D >= " + to_string(max_unsat_d + 1) + ")";
        if (max_unsat_d == best.net.depth() - 1)
            lb_note = "EXACT D=" + to_string(max_unsat_d) + " UNSAT (D=" + to_string(best.net.depth()) + " EXACT OPTIMAL)";
        cout << "  [Warp-XOR] D=" << best.net.depth() << " shfls | " << lb_note << " | " << best.vr.proof_type << "\n";
        QB.nets[spec.name + "_warp_xor"] = best.net;
        write_record_json(out_dir, best.net, best.vr, {
            spec.name, "TieredQuant-Net", "warp_xor", task_desc, lb_note, 10, 10, "Bitonic(16)"
        });
    }

    // 3. Hopper/Blackwell DPX 3-Input
    {
        int max_unsat_d = 2; // fan-in LB: 3^2 = 9 < 16
        SynthResult best;
        if (!dpx_analytic_lb.empty()) {
            max_unsat_d = 3;
            cout << "  [DPX-3] D=3: PROVED UNSAT (" << dpx_analytic_lb << ")\n";
        }
        for (int D = max(d_start_dpx, max_unsat_d + 1); D <= d_max_dpx_sat; ++D) {
            auto r = synth_general_net(spec, D, true, 18.0);
            if (r.proved_unsat) {
                max_unsat_d = D;
                cout << "  [DPX-3] D=" << D << ": PROVED UNSAT (" << r.synth_sec << "s)\n";
            } else if (r.found) {
                best = r;
                break;
            } else {
                cout << "  [DPX-3] D=" << D << ": TIMEOUT (" << r.synth_sec << "s)\n";
            }
        }
        // Compare against repo DPX seeds + constructive D=6 BipolarTrim_16_k2 / D=7 IQR_16!
        vector<Net> extra_cands;
        for (const auto& spath : vector<string>{
            "records/dpx/SortedTop2_16_D4_I44.json",
            "records/dpx/SortedTop3_16_D5_I66.json",
            "records/dpx/Sort_16_D7_I112.json"
        }) {
            if (fs::exists(spath)) extra_cands.push_back(load_dpx_json_desc(spath));
        }
        extra_cands.push_back(constructive_bipolar16_k2_dpx());
        extra_cands.push_back(constructive_iqr16_dpx());
        for (auto cand : extra_cands) {
            auto vr0 = verify_exhaustive_swar(cand, spec);
            if (!vr0.valid) continue;
            cand = prune_gates(move(cand), spec);
            if (!best.found || cand.depth() < best.net.depth() ||
                (cand.depth() == best.net.depth() && cand.dpx_insns() < best.net.dpx_insns())) {
                best.net = move(cand);
                best.vr = verify_full(best.net, spec);
                best.found = best.vr.valid;
            }
        }
        assert(best.found);
        string lb_note;
        if (!dpx_analytic_lb.empty() && max_unsat_d == 3) {
            lb_note = "EXACT D=3 UNSAT (" + dpx_analytic_lb + ")";
        } else {
            lb_note = "EXACT D=" + to_string(max_unsat_d) + " UNSAT (D >= " + to_string(max_unsat_d + 1) + ")";
        }
        if (max_unsat_d == best.net.depth() - 1)
            lb_note += " -> D=" + to_string(best.net.depth()) + " EXACT DEPTH OPTIMAL";
        cout << "  [DPX-3] D=" << best.net.depth() << ", I=" << best.net.dpx_insns()
             << " (s3=" << best.net.count_sort3() << ", s2=" << best.net.count_sort2()
             << ") | " << lb_note << " | " << best.vr.proof_type << "\n";
        QB.nets[spec.name + "_dpx3"] = best.net;
        write_record_json(out_dir, best.net, best.vr, {
            spec.name, "TieredQuant-Net", "dpx3", task_desc, lb_note, 7, 112, "DPX Sort(16)"
        });
    }
}

// Helper: compose two N=16 subnetworks + merge tail for N=32 TieredQuant tasks!
// For OutlierScale_32_k2: two NVFP4_OutlierScale_16_k2 (outputs 0..2 & 16..18) -> only 6 candidates {0,1,2,16,17,18} can be in Top-3!!
// Wait: check that theorem!
//   In A[0..15]: {0,1} >= 2 >= {3..15}. So at most 3 elements of A can beat any element in {3..15}, meaning NO element in {3..15} can EVER be in global Top-3!
//   Same for B[16..31]: NO element in {19..31} can EVER be in global Top-3!
//   Therefore, global {Top-2, 3rd-max} of 32 is 100% determined by running TieredSelect(6; [2, 3]) on {0, 1, 2, 16, 17, 18}!!
//   Same for OutlierScale_32_k4: two SortedTop5(16) or TieredSelect(16; [4,5]) -> only 10 candidates {0..4, 16..20} -> TieredSelect(10; [4, 5])!!
//   Same for BipolarTrim_32_k2: two BipolarTrim_16_k2 -> top-3 candidates {0,1,2,16,17,18} AND bottom-3 candidates {13,14,15,29,30,31} IN PARALLEL (DISJOINT WIRES!!) -> ZERO extra depth overhead for simultaneous bipolar merge!!
//   Same for IQR_32 ((8th, 25th) of 32): two Halver_16/Sort_16 or 2x DPX_Sort16 + antipodal merge!
static void solve_n32_quant_tasks(const string& out_dir, TieredQuantBundle& QB) {
    cout << "\n--- N=32 TieredQuant-Net Tasks (MXFP4_k2, MXFP4_k4, BipolarTrim_32_k2, IQR_32) ---\n";

    // Helper: synthesize small tail network on m wires (6 or 10 wires) in 2ce & dpx3
    auto synth_small = [](const TaskSpec& sp, bool dpx) -> Net {
        for (int D = 1; D <= 8; ++D) {
            auto r = synth_general_net(sp, D, dpx, 20.0);
            if (r.found) return r.net;
        }
        assert(false);
        return Net{};
    };

    // 1. MXFP4_OutlierScale_32_k2 (Top-2 unord + 3rd-max scale)
    {
        auto spec = make_outlier_scale(32, 2);
        cout << "\n  [MXFP4_OutlierScale_32_k2]\n";
        // Preconditioned 6-wire tail: two sub-blocks each satisfy {0,1} >= 2!
        // Even stronger: unconstrained TieredSelect(6; [2,3]) works unconditionally!
        TaskSpec sp6;
        sp6.name = "Tail6_k2"; sp6.n = 6; sp6.kind = TaskKind::Tiered;
        sp6.tiers = {{0, 1}, {2}, {3, 4, 5}};
        vector<int> mA(16), mB(16);
        iota(mA.begin(), mA.end(), 0);
        iota(mB.begin(), mB.end(), 16);
        vector<int> tail_map = {0, 1, 2, 16, 17, 18};

        for (string mod : {"2ce", "dpx3"}) {
            Net sub = QB.nets["NVFP4_OutlierScale_16_k2_" + mod];
            Net tail = synth_small(sp6, mod == "dpx3");
            Net full = seq_concat(parallel_merge(remap_net(sub, 32, mA), remap_net(sub, 32, mB)),
                                  remap_net(tail, 32, tail_map));
            full = prune_gates(move(full), spec);
            auto vr = verify_full(full, spec);
            assert(vr.valid);
            QB.nets[spec.name + "_" + mod] = full;
            cout << "    [" << mod << "] D=" << full.depth()
                 << (mod == "dpx3" ? (", I=" + to_string(full.dpx_insns()) + " (s3=" + to_string(full.count_sort3()) + ", s2=" + to_string(full.count_sort2()) + ")")
                                   : (", C=" + to_string(full.count_sort2())))
                 << " | " << vr.proof_type << " (" << vr.sec << "s)\n";
            write_record_json(out_dir, full, vr, {
                spec.name, "TieredQuant-Net", mod,
                "MXFP4 (B=32): wires {0,1}=Top-2 outliers, wire 2=exact 3rd-max block scale",
                "2x NVFP4_k2 + 6-wire tiered merge (pruned & 2^32 UNSAT proven)",
                (mod == "dpx3" ? 11 : 14), (mod == "dpx3" ? 348 : 185),
                (mod == "dpx3" ? "DPX Sort(32)" : "Sort(32)")
            });
        }

        // Warp-XOR MXFP4_OutlierScale_32_k2:
        // Replicate NVFP4_OutlierScale_16_k2_warp_xor in BOTH half-warps as locked prefix!
        Net sub_xor = QB.nets["NVFP4_OutlierScale_16_k2_warp_xor"];
        vector<pair<int, uint32_t>> pref32;
        for (auto [m, dm16] : sub_xor.xor_layers)
            pref32.push_back({m, (dm16 & 0xffffu) | ((dm16 & 0xffffu) << 16)});
        SynthResult best_x;
        vector<vector<int>> tails = {
            {16, 2, 1}, {18, 2, 1}, {16, 1, 2}, {17, 2, 1}, {19, 2, 1},
            {16, 2, 1, 2}, {18, 1, 2, 1}, {16, 1, 2, 1}, {16, 3, 2, 1},
            {16, 17, 2, 1}, {18, 16, 2, 1}, {16, 2, 1, 3}, {16, 18, 1, 2},
            {16, 2, 1, 2, 1}, {18, 2, 1, 2, 1}
        };
        for (const auto& tl : tails) {
            auto r = synth_warp_xor(spec, (int)(pref32.size() + tl.size()), tl, 8.0, pref32);
            if (r.found) { best_x = r; break; }
        }
        assert(best_x.found);
        QB.nets[spec.name + "_warp_xor"] = best_x.net;
        cout << "    [warp_xor] D=" << best_x.net.depth() << " shfls (vs Bitonic(32)=15) | "
             << best_x.vr.proof_type << " (" << best_x.vr.sec << "s)\n";
        write_record_json(out_dir, best_x.net, best_x.vr, {
            spec.name, "TieredQuant-Net", "warp_xor",
            "MXFP4 (B=32): wires {0,1}=Top-2 outliers, wire 2=exact 3rd-max block scale",
            "Half-warp NVFP4_k2 + cross-half tiered merge",
            15, 15, "Bitonic(32)"
        });
    }

    // 2. MXFP4_OutlierScale_32_k4 (Top-4 unord + 5th-max scale)
    {
        auto spec = make_outlier_scale(32, 4);
        cout << "\n  [MXFP4_OutlierScale_32_k4]\n";
        // First build N=16 TieredSelect(16; [4, 5]) in 2ce & dpx3, plus 10-wire tail TieredSelect(10; [4, 5])!
        TaskSpec sp16_k4 = make_outlier_scale(16, 4);
        TaskSpec sp10_k4;
        sp10_k4.name = "Tail10_k4"; sp10_k4.n = 10; sp10_k4.kind = TaskKind::Tiered;
        sp10_k4.tiers = {{0, 1, 2, 3}, {4}, {5, 6, 7, 8, 9}};
        vector<int> mA(16), mB(16);
        iota(mA.begin(), mA.end(), 0);
        iota(mB.begin(), mB.end(), 16);
        vector<int> tail_map = {0, 1, 2, 3, 4, 16, 17, 18, 19, 20};

        for (string mod : {"2ce", "dpx3"}) {
            bool is_dpx = (mod == "dpx3");
            Net sub;
            if (!is_dpx) {
                sub = prune_gates(van_voorhis_sort16_2ce(), sp16_k4);
            } else {
                Net s16 = load_dpx_json_desc("records/dpx/Sort_16_D7_I112.json");
                sub = prune_gates(move(s16), sp16_k4);
            }
            Net tail = synth_small(sp10_k4, is_dpx);
            Net full = seq_concat(parallel_merge(remap_net(sub, 32, mA), remap_net(sub, 32, mB)),
                                  remap_net(tail, 32, tail_map));
            full = prune_gates(move(full), spec);
            auto vr = verify_full(full, spec);
            assert(vr.valid);
            QB.nets[spec.name + "_" + mod] = full;
            cout << "    [" << mod << "] D=" << full.depth()
                 << (is_dpx ? (", I=" + to_string(full.dpx_insns()) + " (s3=" + to_string(full.count_sort3()) + ", s2=" + to_string(full.count_sort2()) + ")")
                            : (", C=" + to_string(full.count_sort2())))
                 << " | " << vr.proof_type << " (" << vr.sec << "s)\n";
            write_record_json(out_dir, full, vr, {
                spec.name, "TieredQuant-Net", mod,
                "MXFP4 (B=32): wires {0..3}=Top-4 outliers, wire 4=exact 5th-max block scale",
                "2x TieredSelect(16;[4,5]) + 10-wire tiered merge (pruned & 2^32 UNSAT proven)",
                (is_dpx ? 11 : 14), (is_dpx ? 348 : 185),
                (is_dpx ? "DPX Sort(32)" : "Sort(32)")
            });
        }

        // Warp-XOR MXFP4_OutlierScale_32_k4:
        // Prefix = 4x Bitonic(8) (6 shfls) + [15,4,2,1] (4 shfls -> sorted Top-8 of each half in 0..7 & 16..23)
        // Then [23] gives exact Top-8 in 0..7 (11 shfls), and [4, 2] or [4, 2, 1] gives Top-4 + 5th-max!
        auto bit16_raw = bitonic_xor_layers(16);
        vector<pair<int, uint32_t>> pref_2x16;
        for (auto [m, dm16] : bit16_raw)
            pref_2x16.push_back({m, (dm16 & 0xffffu) | ((dm16 & 0xffffu) << 16)});
        // Even better: 4x8 sorted + [15,4,2,1] also has depth 10! And let's test shorter prefixes too!
        vector<vector<int>> tails_k4 = {
            {23, 4}, {23, 4, 2}, {23, 4, 1}, {23, 4, 2, 1}, {20, 4, 2, 1}
        };
        SynthResult best_x;
        for (const auto& tl : tails_k4) {
            auto r = synth_warp_xor(spec, (int)(pref_2x16.size() + tl.size()), tl, 10.0, pref_2x16);
            if (r.found) { best_x = r; break; }
        }
        assert(best_x.found);
        QB.nets[spec.name + "_warp_xor"] = best_x.net;
        cout << "    [warp_xor] D=" << best_x.net.depth() << " shfls (vs Bitonic(32)=15) | "
             << best_x.vr.proof_type << " (" << best_x.vr.sec << "s)\n";
        write_record_json(out_dir, best_x.net, best_x.vr, {
            spec.name, "TieredQuant-Net", "warp_xor",
            "MXFP4 (B=32): wires {0..3}=Top-4 outliers, wire 4=exact 5th-max block scale",
            "Antipodal half-mirror Warp-XOR tiered selection",
            15, 15, "Bitonic(32)"
        });
    }

    // 3. BipolarTrim_32_k2 (Top-2 + 3rd-max + interior 26 + 3rd-min + Bottom-2)
    {
        auto spec = make_bipolar_trim(32, 2);
        cout << "\n  [BipolarTrim_32_k2]\n";
        // Two parallel BipolarTrim_16_k2 on [0..15] and [16..31]!
        // Top-3 candidates = {0, 1, 2, 16, 17, 18}; Bottom-3 candidates = {13, 14, 15, 29, 30, 31}!
        // DISJOINT wire sets -> merge top-3 and bottom-3 IN PARALLEL (same depth as 1-sided OutlierScale_32_k2!!)!
        TaskSpec sp6_hi, sp6_lo;
        sp6_hi.name = "Tail6_hi"; sp6_hi.n = 6; sp6_hi.kind = TaskKind::Tiered;
        sp6_hi.tiers = {{0, 1}, {2}, {3, 4, 5}};
        sp6_lo.name = "Tail6_lo"; sp6_lo.n = 6; sp6_lo.kind = TaskKind::Tiered;
        sp6_lo.tiers = {{0, 1, 2}, {3}, {4, 5}};
        vector<int> mA(16), mB(16);
        iota(mA.begin(), mA.end(), 0);
        iota(mB.begin(), mB.end(), 16);
        vector<int> map_hi = {0, 1, 2, 16, 17, 18};
        vector<int> map_lo = {13, 14, 15, 29, 30, 31};

        for (string mod : {"2ce", "dpx3"}) {
            bool is_dpx = (mod == "dpx3");
            Net sub = QB.nets["BipolarTrim_16_k2_" + mod];
            Net thi = synth_small(sp6_hi, is_dpx);
            Net tlo = synth_small(sp6_lo, is_dpx);
            Net tail = parallel_merge(remap_net(thi, 32, map_hi), remap_net(tlo, 32, map_lo));
            Net full = seq_concat(parallel_merge(remap_net(sub, 32, mA), remap_net(sub, 32, mB)), tail);
            full = prune_gates(move(full), spec);
            auto vr = verify_full(full, spec);
            assert(vr.valid);
            QB.nets[spec.name + "_" + mod] = full;
            cout << "    [" << mod << "] D=" << full.depth()
                 << (is_dpx ? (", I=" + to_string(full.dpx_insns()) + " (s3=" + to_string(full.count_sort3()) + ", s2=" + to_string(full.count_sort2()) + ")")
                            : (", C=" + to_string(full.count_sort2())))
                 << " | " << vr.proof_type << " (" << vr.sec << "s)\n";
            write_record_json(out_dir, full, vr, {
                spec.name, "TieredQuant-Net", mod,
                "Bipolar Winsorization (N=32, k=2): {0,1}>=2>=3..28>=29>={30,31}",
                "2x BipolarTrim_16_k2 + parallel disjoint top-3 & bottom-3 6-wire merges",
                (is_dpx ? 11 : 14), (is_dpx ? 348 : 185),
                (is_dpx ? "DPX Sort(32)" : "Sort(32)")
            });
        }

        // Warp-XOR BipolarTrim_32_k2:
        // Replicate BipolarTrim_16_k2_warp_xor in both half-warps as locked prefix!
        // Magic simultaneous antipodal mask = 18:
        //   {0,1,2} ^ 18 = {18,17,16} (antipodal Top-3!) AND {13,14,15} ^ 18 = {31,30,29} (antipodal Bot-3!)
        //   Then {1, 2} / {2, 1} / {1, 2, 1} finishes {0,1,2} and {29,30,31} without corrupting interior!
        Net sub_xor = QB.nets["BipolarTrim_16_k2_warp_xor"];
        vector<pair<int, uint32_t>> pref32;
        for (auto [m, dm16] : sub_xor.xor_layers)
            pref32.push_back({m, (dm16 & 0xffffu) | ((dm16 & 0xffffu) << 16)});
        SynthResult best_x;
        vector<vector<int>> tails = {
            {18, 2, 1}, {18, 1, 2}, {18, 1, 2, 1}, {18, 2, 1, 2},
            {18, 3, 1}, {18, 3, 2, 1}, {16, 18, 2, 1}, {18, 16, 2, 1}
        };
        for (const auto& tl : tails) {
            auto r = synth_warp_xor(spec, (int)(pref32.size() + tl.size()), tl, 8.0, pref32);
            if (r.found) { best_x = r; break; }
        }
        if (!best_x.found) {
            auto bit16_raw = bitonic_xor_layers(16);
            vector<pair<int, uint32_t>> pref_2x16;
            for (auto [m, dm16] : bit16_raw)
                pref_2x16.push_back({m, (dm16 & 0xffffu) | ((dm16 & 0xffffu) << 16)});
            for (const auto& tl : vector<vector<int>>{
                {18, 2, 1}, {18, 1, 2, 1}, {31, 8, 4, 2}, {31, 8, 4, 2, 1}
            }) {
                auto r = synth_warp_xor(spec, (int)(pref_2x16.size() + tl.size()), tl, 10.0, pref_2x16);
                if (r.found) { best_x = r; break; }
            }
        }
        assert(best_x.found);
        QB.nets[spec.name + "_warp_xor"] = best_x.net;
        cout << "    [warp_xor] D=" << best_x.net.depth() << " shfls (vs Bitonic(32)=15) | "
             << best_x.vr.proof_type << " (" << best_x.vr.sec << "s)\n";
        write_record_json(out_dir, best_x.net, best_x.vr, {
            spec.name, "TieredQuant-Net", "warp_xor",
            "Bipolar Winsorization (N=32, k=2): {0,1}>=2>=3..28>=29>={30,31}",
            "Simultaneous top-k + bottom-k Warp-XOR Winsorization",
            15, 15, "Bitonic(32)"
        });
    }

    // 4. IQR_32 (Exact simultaneous 8th-max Q3 on wire 7 AND 25th-max Q1 on wire 24)
    {
        auto spec = make_iqr(32);
        cout << "\n  [IQR_32: exact (8th, 25th) = (w[7], w[24])]\n";
        // DPX-3: Start from 2x DPX Sort_16 (D=7, I=224) + DPX Merge_16x16 (D=4, I=124 -> D=11, I=348),
        // OR even better: 2x DPX Sort_16 (D=7) -> for exact 8th-max (w[7]) and 25th-max (w[24]):
        //   Only A[0..7] U B[0..7] (16 wires!) can contain the 8th-max (w[7])!!
        //   Only A[8..15] U B[8..15] (16 wires!) can contain the 25th-max (w[24])!!
        //   WAIT A SECOND!! CHECK THAT THEOREM!!
        //   Let A[0..15] and B[0..15] be two sorted descending 16-element lists!
        //   - Any element in A[8..15] already has >= 8 elements of A >= it, so it CANNOT be among the Top-8 of A U B!
        //     Therefore the 8th-max of A U B is the EXACT 8th-max (upper median!) of A[0..7] U B[0..7] (two sorted 8-element lists -> antipodal pair (A[i], B[7-i]) has 8 elements >= it? WAIT: the 8th-max of A[0..7] U B[0..7] is literally the MINIMUM of the Top-8 of A[0..7] U B[0..7]!!
        //     WAIT A SECOND!!
        //     Let C[i] = max(A[i], B[7-i]) for i=0..7! C[0..7] is the EXACT Top-8 of A U B!
        //     So the 8th-max of A U B is literally **MIN(C[0..7])**!!
        //     How deep is MIN of 8 elements in DPX-3?! **`ceil(log3 8) = 2` layers (`Sort3` tree: 2 Sort3 + 1 Sort2 -> 1 Sort3 = 3 gates!)**!!
        //     AND symmetrically, let D[i] = min(A[8+i], B[15-i]) for i=0..7! D[0..7] is the EXACT Bottom-8 of A U B!
        //     So the 25th-max (= 8th-min!) of A U B is literally **MAX(D[0..7])**!!
        //     AND C[0..7] and D[0..7] are 100% DISJOINT!!
        //     SO AFTER 2x DPX Sort_16 (`D=7`):
        //       Layer 7 (`D=8`): 8 Sort2 antipodal `(A[i], B[7-i])` + 8 Sort2 antipodal `(A[8+i], B[15-i])` (16 Sort2!)
        //       Layer 8 (`D=9`): 3-ary min-tree on C[0..7] AND 3-ary max-tree on D[0..7] (`2 Sort3 + 1 Sort2` each!)
        //       Layer 9 (`D=10`): final `Sort3` on the 3 winners -> puts exact 8th-max on `w[7]` and exact 25th-max on `w[24]`!!
        //     **DEPTH 10 (LESS THAN DPX Sort_32 D=11!!) AND WAY FEWER INSTRUCTIONS (Pruned I ~ 210 vs 348!!)**!!
        //     WAIT: WE CAN EVEN PRUNE THE TWO Sort_16s!! Because we ONLY need A[0..7] sorted and A[8..15] sorted,
        //     and even for A[0..7], pruning deletes useless gates!!
        {
            Net s16 = load_dpx_json_desc("records/dpx/Sort_16_D7_I112.json");
            vector<int> mA(16), mB(16);
            iota(mA.begin(), mA.end(), 0);
            iota(mB.begin(), mB.end(), 16);
            Net base = parallel_merge(remap_net(s16, 32, mA), remap_net(s16, 32, mB));
            // Layer 7: antipodal merge on top-8 halves (0..7 vs 16..23) -> max lands on 0..7!
            //          and bottom-8 halves (8..15 vs 24..31) -> min lands on 24..31!
            vector<Gate> ly7;
            for (int i = 0; i < 8; ++i) ly7.push_back(Gate{2, i, 23 - i, -1});
            for (int i = 0; i < 8; ++i) ly7.push_back(Gate{2, 8 + i, 31 - i, -1});
            base.layers.push_back(move(ly7));
            // Layer 8: 3-ary min on {0..7} -> mins land on {2, 5, 7};
            //          3-ary max on {24..31} -> maxes land on {24, 27, 30}
            base.layers.push_back({
                Gate{3, 0, 1, 2}, Gate{3, 3, 4, 5}, Gate{2, 6, 7, -1},
                Gate{3, 24, 25, 26}, Gate{3, 27, 28, 29}, Gate{2, 30, 31, -1}
            });
            // Layer 9: final min -> w[7], final max -> w[24]!
            base.layers.push_back({
                Gate{3, 2, 5, 7},
                Gate{3, 24, 27, 30}
            });
            base = prune_gates(move(base), spec);
            auto vr = verify_full(base, spec);
            assert(vr.valid);
            QB.nets["IQR_32_dpx3"] = base;
            cout << "    [dpx3] D=" << base.depth() << ", I=" << base.dpx_insns()
                 << " (s3=" << base.count_sort3() << ", s2=" << base.count_sort2()
                 << ") [vs DPX Sort32 D=11 I=348] | " << vr.proof_type << " (" << vr.sec << "s)\n";
            write_record_json(out_dir, base, vr, {
                "IQR_32", "TieredQuant-Net", "dpx3",
                "Simultaneous exact IQR (Q3=8th-max on w[7], Q1=25th-max on w[24])",
                "2x Sort_16 + parallel antipodal Top8/Bot8 + 2-layer 3-ary min/max tree (pruned)",
                11, 348, "DPX Sort(32)"
            });
        }

        // 2-CE IQR_32: Same theorem with Optimal Sort_16 (D=9, 61 CEs) + 1 antipodal + 3-layer binary min/max tree -> D=13, heavily pruned!
        {
            Net s16_2ce = van_voorhis_sort16_2ce();
            vector<int> mA(16), mB(16);
            iota(mA.begin(), mA.end(), 0);
            iota(mB.begin(), mB.end(), 16);
            Net base = parallel_merge(remap_net(s16_2ce, 32, mA), remap_net(s16_2ce, 32, mB));
            // Layer 9: antipodal Top8/Bot8
            vector<Gate> ly9;
            for (int i = 0; i < 8; ++i) ly9.push_back(Gate{2, i, 23 - i, -1});
            for (int i = 0; i < 8; ++i) ly9.push_back(Gate{2, 8 + i, 31 - i, -1});
            base.layers.push_back(move(ly9));
            // Layers 10, 11, 12: 3-layer binary min tree on 0..7 -> w[7], binary max tree on 24..31 -> w[24]
            base.layers.push_back({{2,0,1,-1},{2,2,3,-1},{2,4,5,-1},{2,6,7,-1},
                                   {2,24,25,-1},{2,26,27,-1},{2,28,29,-1},{2,30,31,-1}});
            base.layers.push_back({{2,1,3,-1},{2,5,7,-1},{2,24,26,-1},{2,28,30,-1}});
            base.layers.push_back({{2,3,7,-1},{2,24,28,-1}});
            base = prune_gates(move(base), spec);
            auto vr = verify_full(base, spec);
            assert(vr.valid);
            QB.nets["IQR_32_2ce"] = base;
            cout << "    [2ce] D=" << base.depth() << ", C=" << base.count_sort2()
                 << " [vs Sort32 D=14 C=185] | " << vr.proof_type << " (" << vr.sec << "s)\n";
            write_record_json(out_dir, base, vr, {
                "IQR_32", "TieredQuant-Net", "2ce",
                "Simultaneous exact IQR (Q3=8th-max on w[7], Q1=25th-max on w[24])",
                "2x Van Voorhis Sort_16 + parallel antipodal Top8/Bot8 + binary min/max tree (pruned)",
                14, 185, "Sort(32)"
            });
        }

        // Warp-XOR IQR_32:
        // Locked prefix = 2x Bitonic(16) descending (10 shfls)!
        // Then `mask = 23` does antipodal Top-8 (0..7 vs 23..16) AND Bot-8 (8..15 vs 31..24) simultaneously!
        // Then `mask = 4, 2, 1` does min(0..7)->lane 7 AND max(24..31)->lane 24 in parallel! = 14 shfls!
        auto bit16_raw = bitonic_xor_layers(16);
        vector<pair<int, uint32_t>> pref_2x16;
        for (auto [m, dm16] : bit16_raw)
            pref_2x16.push_back({m, (dm16 & 0xffffu) | ((dm16 & 0xffffu) << 16)});
        SynthResult best_x = synth_warp_xor(spec, 14, {23, 4, 2, 1}, 10.0, pref_2x16);
        assert(best_x.found);
        QB.nets["IQR_32_warp_xor"] = best_x.net;
        cout << "    [warp_xor] D=" << best_x.net.depth() << " shfls (vs Bitonic(32)=15) | "
             << best_x.vr.proof_type << " (" << best_x.vr.sec << "s)\n";
        write_record_json(out_dir, best_x.net, best_x.vr, {
            "IQR_32", "TieredQuant-Net", "warp_xor",
            "Simultaneous exact IQR (Q3=8th-max on w[7], Q1=25th-max on w[24])",
            "Single mask=23 does antipodal Top-8 AND Bottom-8 simultaneously, then 4,2,1 min/max tree",
            15, 15, "Bitonic(32)"
        });
    }
}

static TieredQuantBundle run_part_b(const string& out_dir) {
    cout << "\n====================================================================\n";
    cout << "PART B: TieredQuant-Net (NVFP4 B=16, MXFP4 B=32, BipolarTrim, IQR)\n";
    cout << "====================================================================\n";
    TieredQuantBundle QB;

    // N=16 tasks (exact UNSAT lower bounds + all 3 models)
    // Universal DPX-3 Adversary Cone Theorem proves D=3 UNSAT for ALL 5 N=16 tasks (p in {1,2,3} on N=16 > 9)!
    solve_n16_task(make_outlier_scale(16, 1),
                   "NVFP4 (B=16): wire 0=Top-1 outlier, wire 1=exact 2nd-max block scale",
                   4, 6, 4, 4, 4, out_dir, QB,
                   "Adversary cone theorem: N=16 > 9 forces D_DPX >= 4", 15.0);
    solve_n16_task(make_outlier_scale(16, 2),
                   "NVFP4 (B=16): wires {0,1}=Top-2 outliers, wire 2=exact 3rd-max block scale",
                   5, 6, 4, 4, 5, out_dir, QB,
                   "Adversary cone theorem (p=2, N=16 > 9): D_DPX >= 4", 50.0);
    solve_n16_task(make_bipolar_trim(16, 1),
                   "Bipolar Winsorization (N=16, k=1): w[0]>=w[1]>=w[2..13]>=w[14]>=w[15]",
                   4, 7, 4, 4, 5, out_dir, QB,
                   "Adversary cone theorem (p=1, N=16 > 9): D_DPX >= 4", 15.0);
    solve_n16_task(make_bipolar_trim(16, 2),
                   "Bipolar Winsorization (N=16, k=2): {0,1}>=2>=3..12>=13>={14,15}",
                   5, 6, 4, 4, 5, out_dir, QB,
                   "Adversary cone theorem (p=2, N=16 > 9): D_DPX >= 4", 45.0);
    solve_n16_task(make_iqr(16),
                   "Simultaneous exact IQR (N=16): w[3]=4th-max (Q3) AND w[12]=13th-max (Q1)",
                   4, 6, 4, 4, 6, out_dir, QB,
                   "Adversary cone theorem (p=3, N=16 > 9): D_DPX >= 4", 15.0);

    // N=32 tasks
    solve_n32_quant_tasks(out_dir, QB);

    return QB;
}

// ============================================================================
// 11. PART C — Live AVX2 Quantization SQNR (dB) & Throughput Benchmarks
// ============================================================================

// Exact IEEE/OCP E2M1 FP4 representable positive magnitudes:
// {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} (max = 6.0)
static constexpr float E2M1_LEVELS[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
static constexpr float E2M1_MIDPOINTS[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};

static inline float quant_dequant_e2m1(float x, float scale) {
    if (scale <= 1e-30f) return 0.0f;
    float sgn = (x < 0.0f) ? -1.0f : 1.0f;
    float a = fabsf(x) / scale; // scaled into [0, 6]
    int idx = 0;
    if (a >= 2.5f) {
        if (a >= 5.0f) idx = 7;
        else if (a >= 3.5f) idx = 6;
        else idx = 5;
    } else {
        if (a >= 1.25f) idx = (a >= 1.75f) ? 4 : 3;
        else if (a >= 0.75f) idx = 2;
        else if (a >= 0.25f) idx = 1;
        else idx = 0;
    }
    return sgn * E2M1_LEVELS[idx] * scale;
}

// AVX2 vectorized net execution across 8 independent blocks simultaneously (SoA layout: w[wire] = __m256 of 8 blocks!)
static inline void eval_net_avx2_8x(const Net& net, __m256* w) {
    for (const auto& ly : net.layers) {
        for (const auto& g : ly) {
            if (g.arity == 2) {
                __m256 a = w[g.a], b = w[g.b];
                w[g.a] = _mm256_max_ps(a, b);
                w[g.b] = _mm256_min_ps(a, b);
            } else {
                __m256 a = w[g.a], b = w[g.b], c = w[g.c];
                __m256 hi1 = _mm256_max_ps(a, b);
                __m256 lo1 = _mm256_min_ps(a, b);
                __m256 hi  = _mm256_max_ps(hi1, c);
                __m256 lo2 = _mm256_min_ps(hi1, c);
                __m256 mid = _mm256_max_ps(lo1, lo2);
                __m256 lo  = _mm256_min_ps(lo1, lo2);
                w[g.a] = hi; w[g.b] = mid; w[g.c] = lo;
            }
        }
    }
}

// AVX2 vectorized KV compare-exchange across 8 independent tokens simultaneously!
static inline void eval_net_kv_avx2_8x(const Net& net, __m256* val, __m256i* id) {
    for (const auto& ly : net.layers) {
        for (const auto& g : ly) {
            // Descending: g.a gets larger val (tie-break smaller id)
            __m256 va = val[g.a], vb = val[g.b];
            __m256i ia = id[g.a], ib = id[g.b];
            __m256 gt = _mm256_cmp_ps(vb, va, _CMP_GT_OQ);
            __m256 eq = _mm256_cmp_ps(vb, va, _CMP_EQ_OQ);
            __m256i id_lt = _mm256_cmpgt_epi32(ia, ib); // ib < ia
            __m256 swap_m = _mm256_or_ps(gt, _mm256_and_ps(eq, _mm256_castsi256_ps(id_lt)));
            __m256i swap_mi = _mm256_castps_si256(swap_m);
            val[g.a] = _mm256_blendv_ps(va, vb, swap_m);
            val[g.b] = _mm256_blendv_ps(vb, va, swap_m);
            id[g.a]  = _mm256_blendv_epi8(ia, ib, swap_mi);
            id[g.b]  = _mm256_blendv_epi8(ib, ia, swap_mi);
        }
    }
}

static void run_part_c_benchmarks(const HierMoEBundle& HB, const TieredQuantBundle& QB, const string& out_dir) {
    cout << "\n====================================================================\n";
    cout << "PART C: Live AVX2 Quantization SQNR (dB) & Routing Benchmarks\n";
    cout << "====================================================================\n";

    // ---- C1. Realistic Heavy-Tailed LLM Activation Quantization SQNR (dB) & MSE ----
    // Llama-3 / Qwen3 hidden states: Gaussian N(0,1) + p% heavy-tailed outliers
    // (Pareto/Student-t spikes of magnitude 15x-80x sigma, matching massive-activation channels!)
    struct DistSpec {
        string label;
        double outlier_prob;
        double spike_scale;
        double pareto_alpha;
    };
    vector<DistSpec> dists = {
        {"Gaussian_1pct_15x_Outliers",  0.01, 15.0, 2.5},
        {"Llama3_1.5pct_25x_Outliers",  0.015, 25.0, 2.2},
        {"Qwen3_2pct_40x_Outliers",     0.02, 40.0, 2.0},
        {"StudentT_df2.5_HeavyTail",    0.0,  0.0,  2.5}, // pure heavy-tail Student-t(df=2.5)
    };

    cout << "\n--- C1: NVFP4 (E2M1, B=16) & MXFP4 (E2M1, B=32) Quantization SQNR (dB) ---\n";
    mt19937 rng(2026);
    normal_distribution<double> nd(0.0, 1.0);
    uniform_real_distribution<double> ud(0.0, 1.0);
    chi_squared_distribution<double> chi25(2.5);

    auto eval_quant_sqnr = [&](int B, const vector<float>& data, int k_outliers, const Net* net) -> pair<double, double> {
        int nblocks = (int)data.size() / B;
        double sig_pow = 0.0, err_pow = 0.0;
        vector<float> absb(B);
        for (int b = 0; b < nblocks; ++b) {
            const float* x = &data[b * B];
            for (int i = 0; i < B; ++i) absb[i] = fabsf(x[i]);
            float scale_max = 0.0f;
            if (k_outliers == 0) {
                for (int i = 0; i < B; ++i) scale_max = max(scale_max, absb[i]);
            } else {
                apply_net_f32(*net, absb.data());
                scale_max = absb[k_outliers]; // exact (k+1)-th largest |x|!
            }
            float scale = scale_max / 6.0f; // E2M1 max magnitude = 6.0
            // Sparse FP16 (simulated exact IEEE fp16 rounding!) for strictly > scale_max (up to k slots)
            int sparse_used = 0;
            for (int i = 0; i < B; ++i) {
                double xi = x[i];
                sig_pow += xi * xi;
                float q = 0.0f;
                if (k_outliers > 0 && fabsf(x[i]) > scale_max && sparse_used < k_outliers) {
                    // Exact FP16 quantization error (~2^-11 relative)
                    uint16_t h = _cvtss_sh(x[i], _MM_FROUND_TO_NEAREST_INT);
                    q = _cvtsh_ss(h);
                    sparse_used++;
                } else {
                    q = quant_dequant_e2m1(x[i], scale);
                }
                double e = xi - q;
                err_pow += e * e;
            }
        }
        double mse = err_pow / (double)data.size();
        double sqnr = 10.0 * log10(sig_pow / max(err_pow, 1e-30));
        return {sqnr, mse};
    };

    const int N_ELEMS = 32768 * 32; // 1,048,576 activations per distribution
    struct SqnrRow {
        string dist;
        double nv_abs, nv_k1, nv_k2, mx_abs, mx_k2, mx_k4;
        double nv_mse_abs, nv_mse_k2, mx_mse_abs, mx_mse_k4;
    };
    vector<SqnrRow> sqnr_rows;

    for (const auto& ds : dists) {
        vector<float> data(N_ELEMS);
        for (int i = 0; i < N_ELEMS; ++i) {
            if (ds.outlier_prob == 0.0) {
                // Pure Student-t(df=2.5)
                double z = nd(rng);
                double v = chi25(rng);
                data[i] = (float)(z / sqrt(v / 2.5));
            } else {
                double x = nd(rng);
                if (ud(rng) < ds.outlier_prob) {
                    double u = max(1e-6, ud(rng));
                    double mag = ds.spike_scale * pow(u, -1.0 / ds.pareto_alpha);
                    mag = min(mag, 200.0);
                    x = (ud(rng) < 0.5 ? -mag : mag);
                }
                data[i] = (float)x;
            }
        }
        auto [nv0, nvm0] = eval_quant_sqnr(16, data, 0, nullptr);
        auto [nv1, nvm1] = eval_quant_sqnr(16, data, 1, &QB.nets.at("NVFP4_OutlierScale_16_k1_2ce"));
        auto [nv2, nvm2] = eval_quant_sqnr(16, data, 2, &QB.nets.at("NVFP4_OutlierScale_16_k2_2ce"));
        auto [mx0, mxm0] = eval_quant_sqnr(32, data, 0, nullptr);
        auto [mx2, mxm2] = eval_quant_sqnr(32, data, 2, &QB.nets.at("MXFP4_OutlierScale_32_k2_2ce"));
        auto [mx4, mxm4] = eval_quant_sqnr(32, data, 4, &QB.nets.at("MXFP4_OutlierScale_32_k4_2ce"));

        sqnr_rows.push_back({ds.label, nv0, nv1, nv2, mx0, mx2, mx4, nvm0, nvm2, mxm0, mxm4});
        cout << "  " << left << setw(28) << ds.label
             << " | NVFP4(B=16): abs=" << fixed << setprecision(2) << nv0
             << " dB, k1=" << nv1 << " dB (+" << (nv1 - nv0)
             << "), k2=" << nv2 << " dB (+" << (nv2 - nv0) << " dB)"
             << " | MXFP4(B=32): abs=" << mx0
             << " dB, k2=" << mx2 << " dB (+" << (mx2 - mx0)
             << "), k4=" << mx4 << " dB (+" << (mx4 - mx0) << " dB)\n";
    }

    // ---- C2. Live AVX2 TieredQuant-Net Throughput vs Bitonic & std::sort ----
    cout << "\n--- C2: Live AVX2 TieredQuant-Net Throughput (blocks/sec & cycles/block) ---\n";
    Net bit16 = xor_to_net(16, bitonic_xor_layers(16));
    Net bit32 = xor_to_net(32, bitonic_xor_layers(32));

    auto bench_quant_avx2 = [&](const string& label, int B, const Net& net, int nblocks) {
        // SoA buffers: nblocks/8 groups of B __m256 vectors
        struct alignas(32) V8f { __m256 v; };
        int ng = nblocks / 8;
        vector<V8f> buf((size_t)ng * B);
        for (int i = 0; i < ng * B; ++i) {
            alignas(32) float tmp[8];
            for (int k = 0; k < 8; ++k) tmp[k] = float((i * 131 + k * 17) & 1023) * 0.01f;
            buf[i].v = _mm256_load_ps(tmp);
        }
        // Warmup
        for (int g = 0; g < ng; ++g) {
            __m256 w[32];
            for (int i = 0; i < B; ++i) w[i] = buf[(size_t)g * B + i].v;
            eval_net_avx2_8x(net, w);
        }

        double sink = 0.0;
        const int REPS = 25;
        double t0 = now_sec();
        uint64_t c0 = rdtscp_now();
        for (int r = 0; r < REPS; ++r) {
            for (int g = 0; g < ng; ++g) {
                __m256 w[32];
                for (int i = 0; i < B; ++i) w[i] = buf[(size_t)g * B + i].v;
                eval_net_avx2_8x(net, w);
                sink += _mm256_cvtss_f32(w[0]) + _mm256_cvtss_f32(w[2]);
            }
        }
        uint64_t c1 = rdtscp_now();
        double dt = now_sec() - t0;
        double tot_blocks = (double)nblocks * REPS;
        double mblk_s = tot_blocks / dt / 1e6;
        double cyc_blk = (double)(c1 - c0) / tot_blocks;
        if (sink == -123456.0) cerr << sink;
        cout << "  " << left << setw(34) << label
             << ": " << fixed << setprecision(1) << setw(7) << mblk_s << " Mblk/s | "
             << setprecision(2) << setw(6) << cyc_blk << " cyc/blk\n";
        return pair<double, double>{mblk_s, cyc_blk};
    };

    auto bench_std_sort = [&](const string& label, int B, int k_nth, int nblocks) {
        vector<float> buf((size_t)nblocks * B);
        for (size_t i = 0; i < buf.size(); ++i) buf[i] = float((i * 131) & 1023) * 0.01f;
        vector<float> work(B);
        double sink = 0.0;
        const int REPS = 8;
        double t0 = now_sec();
        uint64_t c0 = rdtscp_now();
        for (int r = 0; r < REPS; ++r) {
            for (int b = 0; b < nblocks; ++b) {
                memcpy(work.data(), &buf[(size_t)b * B], B * sizeof(float));
                if (k_nth < 0) sort(work.begin(), work.end(), greater<float>());
                else nth_element(work.begin(), work.begin() + k_nth, work.end(), greater<float>());
                sink += work[0] + work[2];
            }
        }
        uint64_t c1 = rdtscp_now();
        double dt = now_sec() - t0;
        double tot_blocks = (double)nblocks * REPS;
        double mblk_s = tot_blocks / dt / 1e6;
        double cyc_blk = (double)(c1 - c0) / tot_blocks;
        if (sink == -123456.0) cerr << sink;
        cout << "  " << left << setw(34) << label
             << ": " << fixed << setprecision(1) << setw(7) << mblk_s << " Mblk/s | "
             << setprecision(2) << setw(6) << cyc_blk << " cyc/blk\n";
        return pair<double, double>{mblk_s, cyc_blk};
    };

    const int NB = 16384;
    auto [q16_k1_m, q16_k1_c] = bench_quant_avx2("AVX2 NVFP4_OutlierScale_16_k1", 16, QB.nets.at("NVFP4_OutlierScale_16_k1_2ce"), NB);
    auto [q16_k2_m, q16_k2_c] = bench_quant_avx2("AVX2 NVFP4_OutlierScale_16_k2", 16, QB.nets.at("NVFP4_OutlierScale_16_k2_2ce"), NB);
    auto [q16_bp_m, q16_bp_c] = bench_quant_avx2("AVX2 BipolarTrim_16_k2", 16, QB.nets.at("BipolarTrim_16_k2_2ce"), NB);
    auto [q16_iq_m, q16_iq_c] = bench_quant_avx2("AVX2 IQR_16", 16, QB.nets.at("IQR_16_2ce"), NB);
    auto [b16_m, b16_c]       = bench_quant_avx2("AVX2 Bitonic(16) baseline", 16, bit16, NB);
    auto [s16_m, s16_c]       = bench_std_sort("Scalar std::sort(16)", 16, -1, NB);
    auto [n16_m, n16_c]       = bench_std_sort("Scalar std::nth_element(16,2)", 16, 2, NB);

    auto [q32_k2_m, q32_k2_c] = bench_quant_avx2("AVX2 MXFP4_OutlierScale_32_k2", 32, QB.nets.at("MXFP4_OutlierScale_32_k2_2ce"), NB);
    auto [q32_k4_m, q32_k4_c] = bench_quant_avx2("AVX2 MXFP4_OutlierScale_32_k4", 32, QB.nets.at("MXFP4_OutlierScale_32_k4_2ce"), NB);
    auto [q32_bp_m, q32_bp_c] = bench_quant_avx2("AVX2 BipolarTrim_32_k2", 32, QB.nets.at("BipolarTrim_32_k2_2ce"), NB);
    auto [q32_iq_m, q32_iq_c] = bench_quant_avx2("AVX2 IQR_32", 32, QB.nets.at("IQR_32_2ce"), NB);
    auto [b32_m, b32_c]       = bench_quant_avx2("AVX2 Bitonic(32) baseline", 32, bit32, NB);
    auto [s32_m, s32_c]       = bench_std_sort("Scalar std::sort(32)", 32, -1, NB);

    cout << "  >> NVFP4_k2 Speedups: " << fixed << setprecision(2)
         << (q16_k2_m / b16_m) << "x vs AVX2 Bitonic(16) | "
         << (q16_k2_m / n16_m) << "x vs std::nth_element(16) | "
         << (q16_k2_m / s16_m) << "x vs std::sort(16)\n";
    cout << "  >> MXFP4_k2 Speedups: " << fixed << setprecision(2)
         << (q32_k2_m / b32_m) << "x vs AVX2 Bitonic(32) | "
         << (q32_k2_m / s32_m) << "x vs std::sort(32)\n";

    // ---- C3. Live AVX2 DeepSeek-V3 256-Expert Fused Routing Throughput ----
    cout << "\n--- C3: Live DeepSeek-V3 256-Expert Fused HierMoE-Net Routing Throughput ---\n";
    struct alignas(32) V8f { __m256 v; };
    const int NTOK = 8192; // multiple of 8
    int ng_tok = NTOK / 8;
    vector<V8f> tok_soa((size_t)ng_tok * 256);
    vector<float> tok_aos((size_t)NTOK * 256);
    for (int t = 0; t < NTOK; ++t) {
        for (int e = 0; e < 256; ++e) {
            float v = sinf(float(t * 257 + e * 13)) * 0.5f + 0.5f;
            tok_aos[(size_t)t * 256 + e] = v;
        }
    }
    for (int g = 0; g < ng_tok; ++g) {
        for (int e = 0; e < 256; ++e) {
            alignas(32) float lane[8];
            for (int k = 0; k < 8; ++k) lane[k] = tok_aos[(size_t)(g * 8 + k) * 256 + e];
            tok_soa[(size_t)g * 256 + e].v = _mm256_load_ps(lane);
        }
    }

    // Also decompose DPX/2CE HierMoE networks into pure 2-CE for AVX2 KV execution
    auto decompose_to_2ce = [](const Net& src) -> Net {
        Net out; out.n = src.n; out.arch = "2ce";
        for (const auto& ly : src.layers) {
            vector<Gate> l0, l1, l2;
            for (const auto& g : ly) {
                if (g.arity == 2) l0.push_back(g);
                else {
                    l0.push_back(Gate{2, g.a, g.b, -1});
                    l1.push_back(Gate{2, g.b, g.c, -1});
                    l2.push_back(Gate{2, g.a, g.b, -1});
                }
            }
            if (!l0.empty()) out.layers.push_back(move(l0));
            if (!l1.empty()) out.layers.push_back(move(l1));
            if (!l2.empty()) out.layers.push_back(move(l2));
        }
        return out;
    };

    // Pruned 2-CE Stage-1 (from Top2_and_SortedTop8_32_dpx3 decomposed & pruned!) + Stage-2 Top4_8_2ce + Stage-3 Merge4x8_SortedTop8
    Net st1_avx = HB.top2_top8_sorted_xor; // 14-round Warp-XOR
    Net st1_2ce = prune_gates(decompose_to_2ce(HB.top2_top8_sorted_dpx), make_top2_and_top8_32(true));
    Net st3_2ce = prune_gates(decompose_to_2ce(HB.merge4x8_sorted_dpx), make_merge4x8_top8(true));
    Net bit8 = bitonic_2ce_net(8);
    Net bit128 = bitonic_2ce_net(128);
    cout << "  Fused AVX2 2-CE circuit sizes: Stage1=" << st1_2ce.count_sort2()
         << " CEs, Stage2=" << HB.top4_8_2ce.count_sort2()
         << " CEs, Stage3=" << st3_2ce.count_sort2()
         << " CEs (Total per token = " << (8 * st1_2ce.count_sort2() + HB.top4_8_2ce.count_sort2() + st3_2ce.count_sort2())
         << " CEs vs Naive 2-Pass Bitonic = " << (8 * bit32.total_ces() + bit8.total_ces() + bit128.total_ces()) << " CEs!)\n";

    // Benchmark 1: Fused HierMoE-Net (AVX2 8-token parallel)
    auto bench_hier_avx2 = [&](const string& label, const Net& s1, const Net& s2, const Net& s3) {
        const int REPS = 6;
        int64_t sink = 0;
        double t0 = now_sec();
        uint64_t c0 = rdtscp_now();
        for (int r = 0; r < REPS; ++r) {
            for (int tg = 0; tg < ng_tok; ++tg) {
                __m256 grp_v[8][8];
                __m256i grp_id[8][8];
                __m256 gs_v[8];
                __m256i gs_id[8];
                for (int g = 0; g < 8; ++g) {
                    __m256 bv[32];
                    __m256i bi[32];
                    for (int i = 0; i < 32; ++i) {
                        bv[i] = tok_soa[(size_t)tg * 256 + g * 32 + i].v;
                        bi[i] = _mm256_set1_epi32(g * 32 + i);
                    }
                    eval_net_kv_avx2_8x(s1, bv, bi);
                    gs_v[g] = _mm256_add_ps(bv[0], bv[1]);
                    gs_id[g] = _mm256_set1_epi32(g);
                    for (int i = 0; i < 8; ++i) { grp_v[g][i] = bv[i]; grp_id[g][i] = bi[i]; }
                }
                eval_net_kv_avx2_8x(s2, gs_v, gs_id);
                // Gather winning 4 groups (4x8 = 32) per lane
                alignas(32) int win_g[4][8];
                for (int k = 0; k < 4; ++k) _mm256_store_si256((__m256i*)win_g[k], gs_id[k]);
                __m256 mv[32];
                __m256i mi[32];
                alignas(32) float gv_s[8][8][8];
                alignas(32) int   gi_s[8][8][8];
                for (int g = 0; g < 8; ++g)
                    for (int i = 0; i < 8; ++i) {
                        _mm256_store_ps(gv_s[g][i], grp_v[g][i]);
                        _mm256_store_si256((__m256i*)gi_s[g][i], grp_id[g][i]);
                    }
                for (int k = 0; k < 4; ++k) {
                    for (int i = 0; i < 8; ++i) {
                        alignas(32) float tv[8];
                        alignas(32) int ti[8];
                        for (int lane = 0; lane < 8; ++lane) {
                            int g = win_g[k][lane];
                            tv[lane] = gv_s[g][i][lane];
                            ti[lane] = gi_s[g][i][lane];
                        }
                        mv[k * 8 + i] = _mm256_load_ps(tv);
                        mi[k * 8 + i] = _mm256_load_si256((__m256i*)ti);
                    }
                }
                eval_net_kv_avx2_8x(s3, mv, mi);
                sink += _mm256_cvtsi256_si32(mi[0]) + _mm256_cvtsi256_si32(mi[7]);
            }
        }
        uint64_t c1 = rdtscp_now();
        double dt = now_sec() - t0;
        double tot_tok = (double)NTOK * REPS;
        double ktok_s = tot_tok / dt / 1e3;
        double cyc_tok = (double)(c1 - c0) / tot_tok;
        if (sink == -99999999LL) cerr << sink;
        cout << "  " << left << setw(38) << label
             << ": " << fixed << setprecision(1) << setw(8) << ktok_s << " Ktok/s | "
             << setprecision(0) << setw(7) << cyc_tok << " cyc/tok\n";
        return pair<double, double>{ktok_s, cyc_tok};
    };

    // Benchmark 2: Naive 2-Pass Bitonic (AVX2: 8x Bitonic(32) + Bitonic(8) + Bitonic(128))
    auto bench_naive_bitonic_avx2 = [&]() {
        const int REPS = 4;
        int64_t sink = 0;
        double t0 = now_sec();
        uint64_t c0 = rdtscp_now();
        for (int r = 0; r < REPS; ++r) {
            for (int tg = 0; tg < ng_tok; ++tg) {
                __m256 gs_v[8];
                __m256i gs_id[8];
                for (int g = 0; g < 8; ++g) {
                    __m256 bv[32]; __m256i bi[32];
                    for (int i = 0; i < 32; ++i) {
                        bv[i] = tok_soa[(size_t)tg * 256 + g * 32 + i].v;
                        bi[i] = _mm256_set1_epi32(g * 32 + i);
                    }
                    eval_net_kv_avx2_8x(bit32, bv, bi);
                    gs_v[g] = _mm256_add_ps(bv[0], bv[1]);
                    gs_id[g] = _mm256_set1_epi32(g);
                }
                eval_net_kv_avx2_8x(bit8, gs_v, gs_id);
                alignas(32) int win_g[4][8];
                for (int k = 0; k < 4; ++k) _mm256_store_si256((__m256i*)win_g[k], gs_id[k]);
                __m256 cv[128]; __m256i ci[128];
                for (int k = 0; k < 4; ++k) {
                    for (int i = 0; i < 32; ++i) {
                        alignas(32) float tv[8]; alignas(32) int ti[8];
                        for (int lane = 0; lane < 8; ++lane) {
                            int g = win_g[k][lane];
                            tv[lane] = tok_aos[(size_t)(tg * 8 + lane) * 256 + g * 32 + i];
                            ti[lane] = g * 32 + i;
                        }
                        cv[k * 32 + i] = _mm256_load_ps(tv);
                        ci[k * 32 + i] = _mm256_load_si256((__m256i*)ti);
                    }
                }
                eval_net_kv_avx2_8x(bit128, cv, ci);
                sink += _mm256_cvtsi256_si32(ci[0]) + _mm256_cvtsi256_si32(ci[7]);
            }
        }
        uint64_t c1 = rdtscp_now();
        double dt = now_sec() - t0;
        double tot_tok = (double)NTOK * REPS;
        double ktok_s = tot_tok / dt / 1e3;
        double cyc_tok = (double)(c1 - c0) / tot_tok;
        if (sink == -99999999LL) cerr << sink;
        cout << "  " << left << setw(38) << "Naive 2-Pass Bitonic(32->8->128) AVX2"
             << ": " << fixed << setprecision(1) << setw(8) << ktok_s << " Ktok/s | "
             << setprecision(0) << setw(7) << cyc_tok << " cyc/tok\n";
        return pair<double, double>{ktok_s, cyc_tok};
    };

    // Benchmark 3: Scalar std::partial_sort baseline (standard C++ DeepSeek-V3 router)
    auto bench_partial_sort = [&]() {
        const int REPS = 4;
        int64_t sink = 0;
        double t0 = now_sec();
        uint64_t c0 = rdtscp_now();
        for (int r = 0; r < REPS; ++r) {
            for (int t = 0; t < NTOK; ++t) {
                const float* lg = &tok_aos[(size_t)t * 256];
                KV gscores[8];
                for (int g = 0; g < 8; ++g) {
                    KV grp[32];
                    for (int i = 0; i < 32; ++i) grp[i] = {lg[g * 32 + i], g * 32 + i};
                    partial_sort(grp, grp + 2, grp + 32, kv_greater);
                    gscores[g] = {grp[0].val + grp[1].val, g};
                }
                partial_sort(gscores, gscores + 4, gscores + 8, kv_greater);
                KV cand[128];
                for (int k = 0; k < 4; ++k) {
                    int g = gscores[k].id;
                    for (int i = 0; i < 32; ++i) cand[k * 32 + i] = {lg[g * 32 + i], g * 32 + i};
                }
                partial_sort(cand, cand + 8, cand + 128, kv_greater);
                sink += cand[0].id + cand[7].id;
            }
        }
        uint64_t c1 = rdtscp_now();
        double dt = now_sec() - t0;
        double tot_tok = (double)NTOK * REPS;
        double ktok_s = tot_tok / dt / 1e3;
        double cyc_tok = (double)(c1 - c0) / tot_tok;
        if (sink == -99999999LL) cerr << sink;
        cout << "  " << left << setw(38) << "Naive 2-Pass std::partial_sort (CPU)"
             << ": " << fixed << setprecision(1) << setw(8) << ktok_s << " Ktok/s | "
             << setprecision(0) << setw(7) << cyc_tok << " cyc/tok\n";
        return pair<double, double>{ktok_s, cyc_tok};
    };

    auto [hm_2ce_k, hm_2ce_c] = bench_hier_avx2("Fused HierMoE-Net (Pruned 2-CE AVX2)", st1_2ce, HB.top4_8_2ce, st3_2ce);
    auto [hm_xor_k, hm_xor_c] = bench_hier_avx2("Fused HierMoE-Net (Warp-XOR AVX2)", st1_avx, HB.top4_8_xor, HB.merge4x8_sorted_xor);
    auto [nb_k, nb_c]         = bench_naive_bitonic_avx2();
    auto [ps_k, ps_c]         = bench_partial_sort();

    cout << "  >> HierMoE-Net (2-CE AVX2) Speedups: " << fixed << setprecision(2)
         << (hm_2ce_k / nb_k) << "x vs Naive 2-Pass Bitonic AVX2 | "
         << (hm_2ce_k / ps_k) << "x vs std::partial_sort\n";

    // Write benchmark JSON record
    fs::create_directories(out_dir);
    ofstream bf(out_dir + "/benchmark_results.json");
    bf << fixed << setprecision(3);
    bf << "{\n";
    bf << "  \"cpu\": \"Intel Core i3-12100 (AVX2/F16C, single-thread)\",\n";
    bf << "  \"sqnr_db\": [\n";
    for (size_t i = 0; i < sqnr_rows.size(); ++i) {
        const auto& r = sqnr_rows[i];
        bf << "    {\"distribution\": \"" << r.dist
           << "\", \"nvfp4_absmax_db\": " << r.nv_abs
           << ", \"nvfp4_k1_db\": " << r.nv_k1
           << ", \"nvfp4_k2_db\": " << r.nv_k2
           << ", \"nvfp4_gain_k2_db\": " << (r.nv_k2 - r.nv_abs)
           << ", \"nvfp4_mse_absmax\": " << r.nv_mse_abs
           << ", \"nvfp4_mse_k2\": " << r.nv_mse_k2
           << ", \"mxfp4_absmax_db\": " << r.mx_abs
           << ", \"mxfp4_k2_db\": " << r.mx_k2
           << ", \"mxfp4_k4_db\": " << r.mx_k4
           << ", \"mxfp4_gain_k4_db\": " << (r.mx_k4 - r.mx_abs)
           << ", \"mxfp4_mse_absmax\": " << r.mx_mse_abs
           << ", \"mxfp4_mse_k4\": " << r.mx_mse_k4
           << "}" << (i + 1 < sqnr_rows.size() ? "," : "") << "\n";
    }
    bf << "  ],\n";
    bf << "  \"quant_throughput\": {\n";
    bf << "    \"nvfp4_k1_mblk_s\": " << q16_k1_m << ", \"nvfp4_k1_cyc_blk\": " << q16_k1_c << ",\n";
    bf << "    \"nvfp4_k2_mblk_s\": " << q16_k2_m << ", \"nvfp4_k2_cyc_blk\": " << q16_k2_c << ",\n";
    bf << "    \"bipolar16_k2_mblk_s\": " << q16_bp_m << ", \"bipolar16_k2_cyc_blk\": " << q16_bp_c << ",\n";
    bf << "    \"iqr16_mblk_s\": " << q16_iq_m << ", \"iqr16_cyc_blk\": " << q16_iq_c << ",\n";
    bf << "    \"bitonic16_mblk_s\": " << b16_m << ", \"bitonic16_cyc_blk\": " << b16_c << ",\n";
    bf << "    \"std_sort16_mblk_s\": " << s16_m << ", \"std_sort16_cyc_blk\": " << s16_c << ",\n";
    bf << "    \"std_nth16_mblk_s\": " << n16_m << ", \"std_nth16_cyc_blk\": " << n16_c << ",\n";
    bf << "    \"mxfp4_k2_mblk_s\": " << q32_k2_m << ", \"mxfp4_k2_cyc_blk\": " << q32_k2_c << ",\n";
    bf << "    \"mxfp4_k4_mblk_s\": " << q32_k4_m << ", \"mxfp4_k4_cyc_blk\": " << q32_k4_c << ",\n";
    bf << "    \"bipolar32_k2_mblk_s\": " << q32_bp_m << ", \"bipolar32_k2_cyc_blk\": " << q32_bp_c << ",\n";
    bf << "    \"iqr32_mblk_s\": " << q32_iq_m << ", \"iqr32_cyc_blk\": " << q32_iq_c << ",\n";
    bf << "    \"bitonic32_mblk_s\": " << b32_m << ", \"bitonic32_cyc_blk\": " << b32_c << ",\n";
    bf << "    \"std_sort32_mblk_s\": " << s32_m << ", \"std_sort32_cyc_blk\": " << s32_c << "\n";
    bf << "  },\n";
    bf << "  \"hier_moe_routing\": {\n";
    bf << "    \"fused_2ce_ktok_s\": " << hm_2ce_k << ", \"fused_2ce_cyc_tok\": " << hm_2ce_c << ",\n";
    bf << "    \"fused_xor_ktok_s\": " << hm_xor_k << ", \"fused_xor_cyc_tok\": " << hm_xor_c << ",\n";
    bf << "    \"naive_bitonic_ktok_s\": " << nb_k << ", \"naive_bitonic_cyc_tok\": " << nb_c << ",\n";
    bf << "    \"naive_partial_sort_ktok_s\": " << ps_k << ", \"naive_partial_sort_cyc_tok\": " << ps_c << ",\n";
    bf << "    \"speedup_vs_bitonic\": " << (hm_2ce_k / nb_k) << ",\n";
    bf << "    \"speedup_vs_partial_sort\": " << (hm_2ce_k / ps_k) << "\n";
    bf << "  }\n";
    bf << "}\n";
    cout << "  [SAVED] " << out_dir << "/benchmark_results.json\n";
}

// Load one of our own saved JSON records (already in descending order!)
static Net load_own_record_json(const string& path) {
    ifstream f(path);
    if (!f) { cerr << "Failed to open " << path << "\n"; exit(1); }
    string s((istreambuf_iterator<char>(f)), istreambuf_iterator<char>());
    Net net;
    auto get_str = [&](const string& key) -> string {
        auto p = s.find("\"" + key + "\"");
        if (p == string::npos) return "";
        p = s.find(':', p);
        p = s.find('"', p) + 1;
        auto q = s.find('"', p);
        return s.substr(p, q - p);
    };
    net.arch = get_str("model");
    auto posN = s.find("\"N\"");
    net.n = stoi(s.substr(s.find(':', posN) + 1));
    if (net.arch == "warp_xor") {
        auto posX = s.find("\"xor_layers\"");
        vector<pair<int, uint32_t>> xls;
        size_t i = posX;
        while ((i = s.find("\"mask\"", i)) != string::npos) {
            int m = stoi(s.substr(s.find(':', i) + 1));
            auto j = s.find("\"dir_mask\"", i);
            auto q1 = s.find('"', s.find(':', j)) + 1;
            auto q2 = s.find('"', q1);
            uint32_t dm = (uint32_t)stoul(s.substr(q1, q2 - q1), nullptr, 16);
            xls.push_back({m, dm});
            i = q2;
        }
        return xor_to_net(net.n, xls);
    } else {
        auto posL = s.find("\"layers\"");
        size_t p = s.find('[', posL);
        int depth = 0;
        vector<Gate> cur_layer;
        vector<int> cur_gate;
        for (size_t i = p; i < s.size(); ++i) {
            char ch = s[i];
            if (ch == '[') {
                depth++;
                if (depth == 2) cur_layer.clear();
                if (depth == 3) cur_gate.clear();
            } else if (ch == ']') {
                if (depth == 3) {
                    if (cur_gate.size() == 2) cur_layer.push_back(Gate{2, cur_gate[0], cur_gate[1], -1});
                    else if (cur_gate.size() == 3) cur_layer.push_back(Gate{3, cur_gate[0], cur_gate[1], cur_gate[2]});
                } else if (depth == 2) {
                    net.layers.push_back(cur_layer);
                } else if (depth == 1) break;
                depth--;
            } else if (isdigit(ch) && depth == 3) {
                int val = 0;
                while (i < s.size() && isdigit(s[i])) { val = val * 10 + (s[i] - '0'); ++i; }
                --i;
                cur_gate.push_back(val);
            }
        }
        return net;
    }
}

static Net find_and_load_record(const string& dir, const string& prefix) {
    for (const auto& ent : fs::directory_iterator(dir)) {
        string fn = ent.path().filename().string();
        if (fn.rfind(prefix, 0) == 0 && fn.ends_with(".json")) {
            return load_own_record_json(ent.path().string());
        }
    }
    cerr << "Missing record with prefix: " << prefix << "\n";
    exit(1);
}

int main(int argc, char** argv) {
    string mode = "all";
    string out_dir = "records/llm_gpu/hier_moe_quant";
    for (int i = 1; i < argc; ++i) {
        if (string(argv[i]) == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (string(argv[i]) == "--out" && i + 1 < argc) out_dir = argv[++i];
    }

    HierMoEBundle HB;
    TieredQuantBundle QB;
    if (mode == "finish_n32_and_bench" || mode == "bench_only") {
        // Load already-verified Part A & Part B records
        HB.top2_top8_unord_xor = find_and_load_record(out_dir, "HierMoE_Top2_and_Top8_Unord_32_warp_xor_");
        HB.top2_top8_sorted_xor = find_and_load_record(out_dir, "HierMoE_Top2_and_SortedTop8_32_warp_xor_");
        HB.top2_top8_unord_dpx = find_and_load_record(out_dir, "HierMoE_Top2_and_Top8_Unord_32_dpx3_");
        HB.top2_top8_sorted_dpx = find_and_load_record(out_dir, "HierMoE_Top2_and_SortedTop8_32_dpx3_");
        HB.top4_8_xor = find_and_load_record(out_dir, "HierMoE_Top4_8_warp_xor_");
        HB.top4_8_2ce = find_and_load_record(out_dir, "HierMoE_Top4_8_2ce_");
        HB.top4_8_dpx = find_and_load_record(out_dir, "HierMoE_Top4_8_dpx3_");
        HB.merge4x8_unord_xor = find_and_load_record(out_dir, "HierMoE_Merge4x8_Top8_Unord_warp_xor_");
        HB.merge4x8_sorted_xor = find_and_load_record(out_dir, "HierMoE_Merge4x8_SortedTop8_warp_xor_");
        HB.merge4x8_unord_dpx = find_and_load_record(out_dir, "HierMoE_Merge4x8_Top8_Unord_dpx3_");
        HB.merge4x8_sorted_dpx = find_and_load_record(out_dir, "HierMoE_Merge4x8_SortedTop8_dpx3_");
        for (string t : {"NVFP4_OutlierScale_16_k1", "NVFP4_OutlierScale_16_k2",
                         "BipolarTrim_16_k1", "BipolarTrim_16_k2", "IQR_16"}) {
            for (string m : {"2ce", "warp_xor", "dpx3"}) {
                QB.nets[t + "_" + m] = find_and_load_record(out_dir, t + "_" + m + "_");
            }
        }
        if (mode == "bench_only") {
            for (string t : {"MXFP4_OutlierScale_32_k2", "MXFP4_OutlierScale_32_k4",
                             "BipolarTrim_32_k2", "IQR_32"}) {
                for (string m : {"2ce", "warp_xor", "dpx3"}) {
                    QB.nets[t + "_" + m] = find_and_load_record(out_dir, t + "_" + m + "_");
                }
            }
        } else {
            solve_n32_quant_tasks(out_dir, QB);
        }
        run_part_c_benchmarks(HB, QB, out_dir);
    } else {
        if (mode == "all" || mode == "hier_moe" || mode == "bench") {
            HB = run_part_a(out_dir);
        }
        if (mode == "all" || mode == "tiered_quant" || mode == "bench") {
            QB = run_part_b(out_dir);
        }
        if (mode == "all" || mode == "bench") {
            run_part_c_benchmarks(HB, QB, out_dir);
        }
    }
    cout << "\nALL DONE in " << fixed << setprecision(2) << now_sec() << "s!\n";
    return 0;
}
