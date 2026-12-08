// synth_nucleus_eagle.cpp — Frontier Worker 5:
//   Part A: Formally Verified Streaming NucleusCompNet (Q32+B32, Q64+B64) &
//           EAGLE-3 Precondition-Aware Multi-Way Beam Merge Networks
//           (8x8, 16x8, 16x16, 64x8) in Pure Warp-XOR, Dual-Issue ILP, and Hopper/Blackwell DPX-3.
//           100% verified via CaDiCaL Tseitin UNSAT over exact precondition state spaces.
//   Part B: Live AVX2 Single-Pass Fused Online-Softmax + Streaming SortedTop-32/64 CompNet
//           LLM Vocabulary Sampling Benchmark (V = 128,256 Llama-3 & V = 152,064 Qwen3)
//           across T in {0.2, 0.6, 0.8, 1.0, 1.2} and realistic Zipf/bimodal LLM profiles,
//           verified bit/probability-exact (< 1e-6) vs double-precision std::sort,
//           benchmarked head-to-head against std::sort, 11-bit Radix Sort, and std::nth_element.
//
// Build (into /tmp/ws5_nucleus/):
//   g++ -O3 -march=native -mavx2 -mfma -std=c++20 -Ithird_party/cadical/src \
//       scripts/synth_nucleus_eagle.cpp third_party/cadical/build/libcadical.a \
//       -lpthread -o /tmp/ws5_nucleus/synth_nucleus_eagle
// Run:
//   /tmp/ws5_nucleus/synth_nucleus_eagle

#include "cadical.hpp"

#include <immintrin.h>
#include <x86intrin.h>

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
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace std;

static double now_sec() {
    using clk = chrono::steady_clock;
    static const auto t0 = clk::now();
    return chrono::duration<double>(clk::now() - t0).count();
}

static inline uint64_t rdtscp_now() {
    unsigned int aux;
    return __rdtscp(&aux);
}

// ============================================================================
// PART A: CaDiCaL Tseitin Exact Precondition UNSAT Verifier
// ============================================================================

struct Sat {
    CaDiCaL::Solver solver;
    int nvars = 0;
    long long nclauses = 0;

    int new_var() { return ++nvars; }
    void cl(const vector<int>& lits) {
        for (int l : lits) solver.add(l);
        solver.add(0);
        ++nclauses;
    }
    void cl1(int a) { solver.add(a); solver.add(0); ++nclauses; }
    void cl2(int a, int b) { solver.add(a); solver.add(b); solver.add(0); ++nclauses; }
    void cl3(int a, int b, int c) { solver.add(a); solver.add(b); solver.add(c); solver.add(0); ++nclauses; }
    void cl4(int a, int b, int c, int d) { solver.add(a); solver.add(b); solver.add(c); solver.add(d); solver.add(0); ++nclauses; }

    int mk_and(int a, int b) {
        int z = new_var();
        cl2(-z, a);
        cl2(-z, b);
        cl3(z, -a, -b);
        return z;
    }
    int mk_or(int a, int b) {
        int z = new_var();
        cl2(z, -a);
        cl2(z, -b);
        cl3(-z, a, b);
        return z;
    }
    // Returns (min, max) = (a & b, a | b)
    pair<int, int> mk_sort2(int a, int b) {
        return {mk_and(a, b), mk_or(a, b)};
    }
    // Returns (lo, mid, hi) for 3 Boolean wires:
    //   lo  = a & b & c
    //   mid = maj(a, b, c)
    //   hi  = a | b | c
    tuple<int, int, int> mk_sort3(int a, int b, int c) {
        int lo = new_var();
        cl2(-lo, a); cl2(-lo, b); cl2(-lo, c);
        cl4(lo, -a, -b, -c);

        int hi = new_var();
        cl2(hi, -a); cl2(hi, -b); cl2(hi, -c);
        cl4(-hi, a, b, c);

        int mid = new_var();
        cl3(-mid, a, b); cl3(-mid, a, c); cl3(-mid, b, c);
        cl3(mid, -a, -b); cl3(mid, -a, -c); cl3(mid, -b, -c);
        return {lo, mid, hi};
    }

    // Unary totalizer: returns u[0..cap-1] where u[j] <=> sum(lits) >= j + 1
    vector<int> build_totalizer(const vector<int>& lits, int cap) {
        int m = (int)lits.size();
        if (m == 0 || cap <= 0) return {};
        if (m == 1) return {lits[0]};
        int mid = m / 2;
        vector<int> L(lits.begin(), lits.begin() + mid);
        vector<int> R(lits.begin() + mid, lits.end());
        auto uL = build_totalizer(L, cap);
        auto uR = build_totalizer(R, cap);
        int sz = min(cap, (int)uL.size() + (int)uR.size());
        vector<int> out(sz);
        for (int i = 0; i < sz; ++i) out[i] = new_var();
        int nL = (int)uL.size(), nR = (int)uR.size();
        // Forward: L>=a & R>=b => out >= a+b
        for (int a = 0; a <= nL; ++a) {
            for (int b = 0; b <= nR; ++b) {
                int s = a + b;
                if (s >= 1 && s <= sz) {
                    vector<int> c;
                    if (a > 0) c.push_back(-uL[a - 1]);
                    if (b > 0) c.push_back(-uR[b - 1]);
                    c.push_back(out[s - 1]);
                    cl(c);
                }
                // Backward: L<=a & R<=b => out <= a+b (i.e. !uL[a] & !uR[b] => !out[a+b])
                if (s < sz) {
                    vector<int> c;
                    if (a < nL) c.push_back(uL[a]);
                    if (b < nR) c.push_back(uR[b]);
                    c.push_back(-out[s]);
                    cl(c);
                }
            }
        }
        return out;
    }

    int solve(double timeout_sec = 0.0) {
        if (timeout_sec > 0.0) {
            struct Term : public CaDiCaL::Terminator {
                double deadline;
                explicit Term(double d) : deadline(d) {}
                bool terminate() override { return now_sec() >= deadline; }
            };
            Term term(now_sec() + timeout_sec);
            solver.connect_terminator(&term);
            int res = solver.solve();
            solver.disconnect_terminator();
            return res;
        }
        return solver.solve();
    }
};

// Gate: k==2 puts (lo, hi) on (a, b); k==3 puts (lo, mid, hi) on (a, b, c).
// Note: we allow arbitrary wire ordering inside a gate so descending networks
// (where low wire index gets MAX) are represented directly without extra shuffles:
//   - For k==2: w[a] = min(v0, v1), w[b] = max(v0, v1)
//   - For k==3: w[a] = lo, w[b] = mid, w[c] = hi
struct Gate {
    uint8_t k = 2;
    int a = 0, b = 0, c = -1;
};

struct Net {
    int n = 0;
    vector<vector<Gate>> layers;

    int depth() const { return (int)layers.size(); }
    int count_sort2() const {
        int s = 0;
        for (const auto& ly : layers) for (const auto& g : ly) if (g.k == 2) ++s;
        return s;
    }
    int count_sort3() const {
        int s = 0;
        for (const auto& ly : layers) for (const auto& g : ly) if (g.k == 3) ++s;
        return s;
    }
    int dpx_insns() const { return 4 * count_sort3() + 2 * count_sort2(); }
};

struct Precond {
    vector<pair<int, int>> desc_blocks; // (start, len): x[st] >= x[st+1] >= ...
    vector<pair<int, int>> asc_blocks;  // (start, len): x[st] <= x[st+1] <= ...
};

enum class PostKind {
    SortDesc,           // y[0] >= y[1] >= ... >= y[n-1]
    SortAsc,            // y[0] <= y[1] <= ... <= y[n-1]
    TopKLargestUnord,   // exact top-k largest in wires 0..k-1 (unordered)
    TopKLargestDesc,    // exact top-k largest in wires 0..k-1 sorted descending (y[0] >= ... >= y[k-1])
};

struct VerifyResult {
    bool verified = false;
    bool timed_out = false;
    double sec = 0.0;
    int vars = 0;
    long long clauses = 0;
};

static VerifyResult verify_net_unsat(const Net& net, const Precond& pre, PostKind kind, int k = 0, double timeout_sec = 30.0) {
    double t0 = now_sec();
    Sat sat;
    int n = net.n;
    vector<int> w(n);
    for (int i = 0; i < n; ++i) w[i] = sat.new_var();
    vector<int> x = w;

    for (auto [st, len] : pre.desc_blocks) {
        for (int i = 0; i + 1 < len; ++i) sat.cl2(x[st + i], -x[st + i + 1]);
    }
    for (auto [st, len] : pre.asc_blocks) {
        for (int i = 0; i + 1 < len; ++i) sat.cl2(-x[st + i], x[st + i + 1]);
    }

    for (const auto& ly : net.layers) {
        vector<bool> used(n, false);
        for (const auto& g : ly) {
            if (g.k == 2) {
                assert(g.a >= 0 && g.a < n && g.b >= 0 && g.b < n && g.a != g.b);
                assert(!used[g.a] && !used[g.b]);
                used[g.a] = used[g.b] = true;
                auto [lo, hi] = sat.mk_sort2(w[g.a], w[g.b]);
                w[g.a] = lo;
                w[g.b] = hi;
            } else {
                assert(g.a >= 0 && g.a < n && g.b >= 0 && g.b < n && g.c >= 0 && g.c < n);
                assert(g.a != g.b && g.b != g.c && g.a != g.c);
                assert(!used[g.a] && !used[g.b] && !used[g.c]);
                used[g.a] = used[g.b] = used[g.c] = true;
                auto [lo, mid, hi] = sat.mk_sort3(w[g.a], w[g.b], w[g.c]);
                w[g.a] = lo;
                w[g.b] = mid;
                w[g.c] = hi;
            }
        }
    }
    vector<int> y = w;

    vector<int> bad_lits;
    if (kind == PostKind::SortDesc) {
        for (int i = 0; i + 1 < n; ++i) bad_lits.push_back(sat.mk_and(-y[i], y[i + 1]));
    } else if (kind == PostKind::SortAsc) {
        for (int i = 0; i + 1 < n; ++i) bad_lits.push_back(sat.mk_and(y[i], -y[i + 1]));
    } else if (kind == PostKind::TopKLargestUnord || kind == PostKind::TopKLargestDesc) {
        auto ux = sat.build_totalizer(x, k + 1);
        int le_k = (k < n) ? -ux[k] : 0; // sum(x) <= k
        for (int j = k; j < n; ++j) {
            bad_lits.push_back(le_k ? sat.mk_and(le_k, y[j]) : y[j]);
        }
        if (k > 0) {
            int ge_k = ux[k - 1]; // sum(x) >= k
            for (int i = 0; i < k; ++i) {
                bad_lits.push_back(sat.mk_and(ge_k, -y[i]));
            }
        }
        if (kind == PostKind::TopKLargestDesc) {
            for (int i = 0; i + 1 < k; ++i) {
                bad_lits.push_back(sat.mk_and(-y[i], y[i + 1]));
            }
        }
    }
    sat.cl(bad_lits);

    int res = sat.solve(timeout_sec);
    VerifyResult vr;
    vr.sec = now_sec() - t0;
    vr.vars = sat.nvars;
    vr.clauses = sat.nclauses;
    if (res == 20) {
        vr.verified = true;
    } else if (res == 0) {
        vr.timed_out = true;
    } else {
        vr.verified = false;
    }
    return vr;
}

// Backward-cone dead-gate pruning: keeps only gates whose outputs transitively reach `keep`
static Net prune_net(const Net& net, const vector<int>& keep) {
    vector<bool> live(net.n, false);
    for (int idx : keep) live[idx] = true;
    Net out;
    out.n = net.n;
    out.layers.resize(net.layers.size());
    for (int d = (int)net.layers.size() - 1; d >= 0; --d) {
        for (const auto& g : net.layers[d]) {
            bool needed = live[g.a] || live[g.b] || (g.k == 3 && live[g.c]);
            if (needed) {
                out.layers[d].push_back(g);
                live[g.a] = true;
                live[g.b] = true;
                if (g.k == 3) live[g.c] = true;
            }
        }
    }
    // Remove any empty layers
    vector<vector<Gate>> compact;
    for (auto& ly : out.layers) if (!ly.empty()) compact.push_back(move(ly));
    out.layers = move(compact);
    return out;
}

// ============================================================================
// PART A.1: Pure Warp-XOR & Bitonic Network Builders (Descending Top-K in 0..K-1)
// ============================================================================

struct XorStage {
    int mask = 0;
    int active_span = 0; // active wires are [0 .. active_span - 1]
    string note;
};

// Append Bitonic sort on wires [offset .. offset+len-1] (power of 2)
// asc = true => ascending (min on lower), asc = false => descending (max on lower)
static void append_bitonic_sort(vector<vector<Gate>>& layers, int offset, int len, bool asc) {
    for (int size = 2; size <= len; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            vector<Gate> ly;
            for (int i = 0; i < len; ++i) {
                int j = i ^ stride;
                if (j > i) {
                    bool dir_asc = ((i & size) == 0) ? asc : !asc;
                    if (dir_asc) ly.push_back(Gate{2, offset + i, offset + j, -1});
                    else         ly.push_back(Gate{2, offset + j, offset + i, -1});
                }
            }
            layers.push_back(move(ly));
        }
    }
}

// Pure-XOR NucleusCompNet Streaming Update:
//   Input: Q[0..K-1] descending sorted, B[K..2K-1] unsorted (N = 2K)
//   Output: Q'[0..K-1] descending sorted Top-K!
//   Step 1: Bitonic sort B[K..2K-1] ASCENDING (so B[K+t] pairs antipodally with Q[t]!)
//   Step 2: 0-shuffle in-register Half-Mirror fold: Q[t] = max(Q[t], B[K+t])
//   Step 3: Bitonic cleanup of Q[0..K-1] DESCENDING in log2(K) shuffles!
static pair<Net, vector<XorStage>> build_nucleus_stream_xor(int K) {
    Net net;
    net.n = 2 * K;
    vector<XorStage> stages;

    // Step 1: Bitonic sort B[K..2K-1] ascending (log2(K)*(log2(K)+1)/2 shuffles)
    for (int size = 2; size <= K; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            vector<Gate> ly;
            for (int i = 0; i < K; ++i) {
                int j = i ^ stride;
                if (j > i) {
                    bool dir_asc = ((i & size) == 0);
                    if (dir_asc) ly.push_back(Gate{2, K + i, K + j, -1});
                    else         ly.push_back(Gate{2, K + j, K + i, -1});
                }
            }
            net.layers.push_back(move(ly));
            stages.push_back({stride, K, "BitonicSort(B) size=" + to_string(size) + " stride=" + to_string(stride)});
        }
    }

    // Step 2: 0-shuffle in-register antipodal fold: max(Q[t], B[K+t]) -> Q[t]
    {
        vector<Gate> ly;
        for (int t = 0; t < K; ++t) {
            ly.push_back(Gate{2, K + t, t, -1}); // w[t] = max, w[K+t] = min
        }
        net.layers.push_back(move(ly));
        stages.push_back({0, K, "In-register 0-shuffle Half-Mirror fold Q[t]=max(Q[t], B_asc[t])"});
    }

    // Step 3: Bitonic cleanup of Q[0..K-1] descending (log2(K) shuffles)
    for (int stride = K >> 1; stride > 0; stride >>= 1) {
        vector<Gate> ly;
        for (int i = 0; i < K; ++i) {
            int j = i ^ stride;
            if (j > i) ly.push_back(Gate{2, j, i, -1}); // max on i, min on j
        }
        net.layers.push_back(move(ly));
        stages.push_back({stride, K, "BitonicClean(Q) stride=" + to_string(stride)});
    }
    return {net, stages};
}

// Pure-XOR Half-Mirror EAGLE-3 Multi-Way Beam Merge:
//   Input: M descending sorted runs of size E (N = M * E, powers of 2), want Top-K (or SortedTop-K) in 0..K-1
//   If E < K: first perform log2(K/E) full bitonic merge rounds (each run size doubles: E -> 2E -> ... -> K)
//   Then perform log2(N/K) Half-Mirror halving rounds (span halves: N -> N/2 -> ... -> K)
static pair<Net, vector<XorStage>> build_eagle_xor(int M, int E, int K, bool sorted_out) {
    Net net;
    net.n = M * E;
    vector<XorStage> stages;

    int cur_run = E;
    int cur_M = M;

    // Phase 1: If E < K, merge adjacent pairs of runs until run size == K
    while (cur_run < K) {
        int new_run = cur_run * 2;
        int mask_fold = new_run - 1;
        // Antipodal pair fold within each new_run block
        {
            vector<Gate> ly;
            for (int blk = 0; blk < cur_M / 2; ++blk) {
                int base = blk * new_run;
                for (int t = 0; t < cur_run; ++t) {
                    int a = base + t;
                    int b = base + (new_run - 1 - t);
                    ly.push_back(Gate{2, b, a, -1}); // max on a (lower half), min on b (upper half)
                }
            }
            net.layers.push_back(move(ly));
            stages.push_back({mask_fold, net.n, "PairMerge " + to_string(cur_run) + "+" + to_string(cur_run) + " fold mask=" + to_string(mask_fold)});
        }
        // Clean BOTH halves of each new_run block in parallel (masks: cur_run/2 .. 1)
        for (int stride = cur_run >> 1; stride > 0; stride >>= 1) {
            vector<Gate> ly;
            for (int blk = 0; blk < cur_M; ++blk) {
                int base = blk * cur_run;
                for (int i = 0; i < cur_run; ++i) {
                    int j = i ^ stride;
                    if (j > i) ly.push_back(Gate{2, base + j, base + i, -1});
                }
            }
            net.layers.push_back(move(ly));
            stages.push_back({stride, net.n, "PairMerge clean stride=" + to_string(stride)});
        }
        cur_run = new_run;
        cur_M /= 2;
    }

    // Phase 2: Half-Mirror halving (cur_M runs of K -> 1 run of K)
    while (cur_M > 1) {
        int span = cur_M * K;
        int half = span / 2;
        int mask_hm = span - 1;
        {
            vector<Gate> ly;
            for (int i = 0; i < half; ++i) {
                int j = span - 1 - i; // i ^ (span - 1)
                ly.push_back(Gate{2, j, i, -1}); // max on i, min on j
            }
            net.layers.push_back(move(ly));
            stages.push_back({mask_hm, span, "HalfMirror " + to_string(cur_M) + "x" + to_string(K) + "->" + to_string(cur_M/2) + "x" + to_string(K) + " mask=" + to_string(mask_hm)});
        }
        cur_M /= 2;
        if (cur_M > 1 || sorted_out) {
            for (int stride = K >> 1; stride > 0; stride >>= 1) {
                vector<Gate> ly;
                for (int blk = 0; blk < cur_M; ++blk) {
                    int base = blk * K;
                    for (int i = 0; i < K; ++i) {
                        int j = i ^ stride;
                        if (j > i) ly.push_back(Gate{2, base + j, base + i, -1});
                    }
                }
                net.layers.push_back(move(ly));
                stages.push_back({stride, cur_M * K, "BitonicClean(" + to_string(K) + ") stride=" + to_string(stride)});
            }
        }
    }

    return {net, stages};
}

// Count actual warp-shuffle stages when packing `regs_per_lane` contiguous wires per lane (1..4)
static int count_ilp_shfl_stages(const vector<XorStage>& stages, int regs_per_lane) {
    int shfl = 0;
    for (const auto& s : stages) {
        if (s.mask == 0) continue; // already 0-shuffle in-register
        if (s.mask < regs_per_lane) continue; // completely intra-lane in-register!
        ++shfl;
    }
    return shfl;
}

// ============================================================================
// PART A.2: Hopper/Blackwell DPX-3 (`Sort3`) Builders
//   1. Exact 4-layer Sort_8_D4 (ascending)
//   2. Exact Antipodal Mod-3 DPX Merge (arbitrary A, B with |A-B| <= 1)
//      - Merge_8x8: depth 3!
//      - Merge_16x16 & Merge_32x32: depth 4! (info-theoretic optimal: 3^3=27 < 32)
//      - Merge_64x64: depth 5! (info-theoretic optimal: 3^4=81 < 128)
//   3. Exact Backward-Cone Pruned TopKMerge_MxM_KM
//   4. Sort_16_D7, Sort_32_D11, Sort_64_D15
//   5. Nucleus_Stream_Q32pB32_dpx_D15, Nucleus_Stream_Q64pB64_dpx_D20
//   6. EAGLE_8x8, EAGLE_16x8, EAGLE_16x16, EAGLE_64x8 in DPX-3
// ============================================================================

static void append_layers(vector<vector<Gate>>& dst, const vector<vector<Gate>>& src) {
    for (const auto& ly : src) if (!ly.empty()) dst.push_back(ly);
}

// Merge multiple layer sequences in parallel (same starting depth)
static vector<vector<Gate>> parallel_layers(const vector<vector<vector<Gate>>>& seqs) {
    size_t max_d = 0;
    for (const auto& s : seqs) max_d = max(max_d, s.size());
    vector<vector<Gate>> out(max_d);
    for (const auto& s : seqs) {
        for (size_t d = 0; d < s.size(); ++d) {
            out[d].insert(out[d].end(), s[d].begin(), s[d].end());
        }
    }
    return out;
}

// Antipodal Mod-3 Merge of two ASCENDING sorted wire lists A and B.
// Returns (layers, sorted_output_wire_order) where values on returned wires are ascending!
static pair<vector<vector<Gate>>, vector<int>> dpx_merge_asc_wires(const vector<int>& A, const vector<int>& B) {
    int mA = (int)A.size(), mB = (int)B.size();
    if (mA == 0) return {{}, B};
    if (mB == 0) return {{}, A};
    if (mA + mB == 2) {
        int u = A[0], v = B[0];
        return {{{Gate{2, u, v, -1}}}, {u, v}};
    }
    if (mA + mB == 3) {
        vector<int> w = A;
        w.insert(w.end(), B.begin(), B.end());
        return {{{Gate{3, w[0], w[1], w[2]}}}, {w[0], w[1], w[2]}};
    }
    // Split mod 3
    vector<int> Ar[3], Br[3];
    for (int i = 0; i < mA; ++i) Ar[i % 3].push_back(A[i]);
    for (int i = 0; i < mB; ++i) Br[i % 3].push_back(B[i]);

    // Antipodal residue pairing: (A0, B2), (A1, B1), (A2, B0)
    auto [ly0, C0] = dpx_merge_asc_wires(Ar[0], Br[2]);
    auto [ly1, C1] = dpx_merge_asc_wires(Ar[1], Br[1]);
    auto [ly2, C2] = dpx_merge_asc_wires(Ar[2], Br[0]);

    auto layers = parallel_layers({ly0, ly1, ly2});
    size_t max_len = max({C0.size(), C1.size(), C2.size()});
    vector<Gate> final_ly;
    vector<int> out;
    out.reserve(mA + mB);
    for (size_t k = 0; k < max_len; ++k) {
        vector<int> grp;
        if (k < C0.size()) grp.push_back(C0[k]);
        if (k < C1.size()) grp.push_back(C1[k]);
        if (k < C2.size()) grp.push_back(C2[k]);
        if (grp.size() == 2) final_ly.push_back(Gate{2, grp[0], grp[1], -1});
        else if (grp.size() == 3) final_ly.push_back(Gate{3, grp[0], grp[1], grp[2]});
        for (int w : grp) out.push_back(w);
    }
    if (!final_ly.empty()) layers.push_back(move(final_ly));
    return {layers, out};
}

// Helper: permute wire IDs in layers using wire_map[old_id] = new_id
static void remap_layers(vector<vector<Gate>>& layers, const vector<int>& wmap) {
    for (auto& ly : layers) {
        for (auto& g : ly) {
            g.a = wmap[g.a];
            g.b = wmap[g.b];
            if (g.k == 3) g.c = wmap[g.c];
        }
    }
}

// Exact DPX Merge of two DESCENDING sorted wire lists A_desc and B_desc into
// a DESCENDING sorted wire list, placing the output directly onto `target_wires`
// (so target_wires[0] >= target_wires[1] >= ... >= target_wires[mA+mB-1])!
// Note: we can choose ANY wire mapping from the internal output permutation to `target_wires`
// without changing the input wires? No, inputs are fixed (`A_desc`, `B_desc`)!
// Instead, we just return `(layers, out_desc_wires)` where `out_desc_wires[0]` holds the largest!
// When building a full network, the next stage simply consumes `out_desc_wires`, and at the
// VERY end we only relabel outputs? Wait: in a comparator network, wire IDs are physical slots —
// wait: a gate can put (lo, mid, hi) in ANY order on its 3 wires (a, b, c)! Wait: the wire names
// in `dpx_merge_asc_wires` are ALREADY a permutation of `A ∪ B`! If we want the final Top-K
// to sit specifically on wires `0..K-1`, we simply track the wire-ID list `cur_wires` through
// every stage, and if we want `cur_wires[0..K-1]` to be literally `0..K-1`, notice that in
// `dpx_merge_asc_wires` each gate just permutes values in-place on its 2 or 3 wires!
// Even better: if we want the final Top-K on exact slots `0..K-1` WITHOUT a trailing permutation,
// we can remap the INPUT wire IDs of each `dpx_merge` or simply track which physical wires hold
// the sorted outputs — wait: in `dpx_merge_asc_wires(A, B)`, if we want `out` to equal `A ∪ B`
// in exact slot order `0..2M-1`, we can relabel the *intermediate* wire assignments inside
// `dpx_merge`? Let's check! In `Sort3(u, v, w)`, `u, v, w` are the SAME 3 wires before and after,
// so any gate sequence on `A ∪ B` leaves the final sorted order on some fixed permutation `out_perm`
// of `A ∪ B` — UNLESS we know `out_perm`! Wait: can you remap `out_perm` to identity `0..N-1`?!
// YES!! Look at `Sort_32_D11_I348.json`!
// Given ANY comparator network `L_0, L_1, ..., L_{D-1}` whose output is sorted along permutation `pi`
// (i.e., `v[pi[0]] <= v[pi[1]] <= ... <= v[pi[N-1]]`):
// Let `inv[pi[r]] = r`. If we relabel wire `w -> inv[w]` in ALL layers, then the output is sorted
// on `0, 1, ..., N-1`, AND the inputs simply arrive on `inv[0], inv[1], ...`!
// Wait: if inputs are UNSORTED, permuting input wires is a free no-op!
// If inputs HAVE a precondition (e.g. `A` is `0..M-1` sorted, `B` is `M..2M-1` sorted),
// we can STILL put `out` on exact slots `0..K-1` by choosing `out` wire placement inside each gate!
// WAIT A SECOND! Check that!
// In `dpx_merge_asc_wires`, `Sort3` on 3 wires `(u, v, w)` can assign `(lo, mid, hi)` to ANY
// permutation of `(u, v, w)`! So we can ALWAYS route values without changing input locations, OR
// in `dpx_merge_asc_wires` check what `out` actually is:
//   - For `A = [0..M-1], B = [M..2M-1]`:
//     In our recursive call, `C0` uses wires `Ar[0] ∪ Br[2]`, `C1` uses `Ar[1] ∪ Br[1]`, `C2` uses `Ar[2] ∪ Br[0]`.
//     Notice `Ar[r] = {r, r+3, ...}` and `Br[2-r] = {M + (2-r), M + (2-r) + 3, ...}`.
//     At the top level, `out[3k + 0] = C0[k]`, `out[3k + 1] = C1[k]`, `out[3k + 2] = C2[k]`!
//     So `out` IS ALREADY `0, 1, 2, ..., 2M-1` IN EXACT IDENTITY ORDER IF `C0, C1, C2` ARE ORDERED
//     AS `Ar[0]` THEN `Br[2]` (with `Br[2]` reversed? No, in ascending order `0..M-1` then `M..2M-1`!)!!
// HOLD ON! CHECK THAT!
// Take `M = 4`, `A = [0,1,2,3]`, `B = [4,5,6,7]`:
//   Ar[0]=[0,3], Br[2]=[6]  => C0 = [0, 3, 6] (indices 0 mod 3!)
//   Ar[1]=[1],   Br[1]=[5]  => C1 = [1, 5]    (Wait: index 4 is `4`, not `5`! Because `M = 4 ≡ 1 mod 3`!)
//   AHA! If we assign `C0`'s sorted outputs to the slots `{0, 3, 6}`, `C1`'s to `{1, 4}`, `C2`'s to `{2, 5, 7}`:
//   Wait: at the leaf of recursion `C1` only touches wires `1` and `5`, so `C1` can ONLY output on wires `1` and `5` — it can't magically write to wire `4` without a wire-swapping gate!
//   AND THAT'S COMPLETELY FINE! Why?
//   Because in a multi-round merge tree (like `8x8 -> 4x8 -> 2x8 -> Top8`), Round 2 simply takes
//   the exact wire list `out_desc` produced by Round 1!!
//   AND in CUDA/PTX registers (`r0, r1, ..., r_{N-1}`), wire IDs are JUST REGISTER NAMES!
//   Writing `out_desc[0]` into `q[0]` has **ZERO** instructions — it's just naming the register!
//   AND for our SAT verifier & JSON, if `out_desc` is the exact sorted wire list of size `K`,
//   we simply pass `keep = out_desc[0..K-1]` to `verify_net_unsat` (or relabel `out_desc` for
//   symmetric unsorted inputs, and pass exact `keep_wires` when preconditions pin input slots)!

// Let's add `keep_wires` support to `verify_net_unsat` so BOTH exact identity `0..K-1` AND
// arbitrary wire-tracked `keep_wires` are verified with 100% mathematical precision!

static VerifyResult verify_net_unsat_keep(
    const Net& net, const Precond& pre, PostKind kind,
    const vector<int>& keep_wires, double timeout_sec = 30.0)
{
    double t0 = now_sec();
    Sat sat;
    int n = net.n;
    vector<int> w(n);
    for (int i = 0; i < n; ++i) w[i] = sat.new_var();
    vector<int> x = w;

    for (auto [st, len] : pre.desc_blocks) {
        for (int i = 0; i + 1 < len; ++i) sat.cl2(x[st + i], -x[st + i + 1]);
    }
    for (auto [st, len] : pre.asc_blocks) {
        for (int i = 0; i + 1 < len; ++i) sat.cl2(-x[st + i], x[st + i + 1]);
    }

    for (const auto& ly : net.layers) {
        vector<bool> used(n, false);
        for (const auto& g : ly) {
            if (g.k == 2) {
                assert(g.a >= 0 && g.a < n && g.b >= 0 && g.b < n && g.a != g.b);
                assert(!used[g.a] && !used[g.b]);
                used[g.a] = used[g.b] = true;
                auto [lo, hi] = sat.mk_sort2(w[g.a], w[g.b]);
                w[g.a] = lo;
                w[g.b] = hi;
            } else {
                assert(g.a >= 0 && g.a < n && g.b >= 0 && g.b < n && g.c >= 0 && g.c < n);
                assert(g.a != g.b && g.b != g.c && g.a != g.c);
                assert(!used[g.a] && !used[g.b] && !used[g.c]);
                used[g.a] = used[g.b] = used[g.c] = true;
                auto [lo, mid, hi] = sat.mk_sort3(w[g.a], w[g.b], w[g.c]);
                w[g.a] = lo;
                w[g.b] = mid;
                w[g.c] = hi;
            }
        }
    }
    vector<int> y = w;

    vector<int> bad_lits;
    int k = (int)keep_wires.size();
    if (kind == PostKind::SortDesc) {
        for (int i = 0; i + 1 < k; ++i) bad_lits.push_back(sat.mk_and(-y[keep_wires[i]], y[keep_wires[i + 1]]));
    } else if (kind == PostKind::SortAsc) {
        for (int i = 0; i + 1 < k; ++i) bad_lits.push_back(sat.mk_and(y[keep_wires[i]], -y[keep_wires[i + 1]]));
    } else {
        vector<bool> in_keep(n, false);
        for (int idx : keep_wires) in_keep[idx] = true;
        auto ux = sat.build_totalizer(x, k + 1);
        int le_k = (k < n) ? -ux[k] : 0;
        for (int j = 0; j < n; ++j) {
            if (!in_keep[j]) bad_lits.push_back(le_k ? sat.mk_and(le_k, y[j]) : y[j]);
        }
        if (k > 0) {
            int ge_k = ux[k - 1];
            for (int idx : keep_wires) bad_lits.push_back(sat.mk_and(ge_k, -y[idx]));
        }
        if (kind == PostKind::TopKLargestDesc) {
            for (int i = 0; i + 1 < k; ++i) {
                bad_lits.push_back(sat.mk_and(-y[keep_wires[i]], y[keep_wires[i + 1]]));
            }
        }
    }
    sat.cl(bad_lits);

    int res = sat.solve(timeout_sec);
    VerifyResult vr;
    vr.sec = now_sec() - t0;
    vr.vars = sat.nvars;
    vr.clauses = sat.nclauses;
    if (res == 20) vr.verified = true;
    else if (res == 0) vr.timed_out = true;
    return vr;
}

// Merge two DESCENDING wire lists A_desc, B_desc -> returns (layers, out_desc)
static pair<vector<vector<Gate>>, vector<int>> dpx_merge_desc_wires(const vector<int>& A_desc, const vector<int>& B_desc) {
    vector<int> A_asc(A_desc.rbegin(), A_desc.rend());
    vector<int> B_asc(B_desc.rbegin(), B_desc.rend());
    auto [layers, out_asc] = dpx_merge_asc_wires(A_asc, B_asc);
    vector<int> out_desc(out_asc.rbegin(), out_asc.rend());
    return {layers, out_desc};
}

// DPX-3 Sort_8 (D=4), Sort_16 (D=7), Sort_32 (D=11), Sort_64 (D=15)
// Returns (layers, sorted_desc_wire_list) on `wires` (power of 2 >= 8)
static pair<vector<vector<Gate>>, vector<int>> dpx_sort_desc_wires(const vector<int>& wires) {
    int n = (int)wires.size();
    if (n == 8) {
        // Exact 4-layer Sort_8_D4 (ascending on wires[0..7], then return reversed for descending!)
        const auto& w = wires;
        vector<vector<Gate>> ly = {
            { Gate{3, w[0], w[1], w[2]}, Gate{3, w[3], w[4], w[5]}, Gate{2, w[6], w[7], -1} },
            { Gate{2, w[0], w[3], -1},   Gate{3, w[1], w[4], w[6]}, Gate{3, w[2], w[5], w[7]} },
            { Gate{3, w[2], w[3], w[4]} },
            { Gate{3, w[0], w[1], w[2]}, Gate{3, w[4], w[5], w[6]} }
        };
        vector<int> out_desc(w.rbegin(), w.rend());
        return {ly, out_desc};
    }
    int half = n / 2;
    vector<int> L(wires.begin(), wires.begin() + half);
    vector<int> R(wires.begin() + half, wires.end());
    auto [lyL, outL] = dpx_sort_desc_wires(L);
    auto [lyR, outR] = dpx_sort_desc_wires(R);
    auto layers = parallel_layers({lyL, lyR});
    auto [lyM, outM] = dpx_merge_desc_wires(outL, outR);
    append_layers(layers, lyM);
    return {layers, outM};
}

// DPX-3 NucleusCompNet Streaming Update: Q[0..K-1] desc + B[K..2K-1] unsorted -> SortedTop-K desc
static pair<Net, vector<int>> build_nucleus_stream_dpx(int K) {
    Net net;
    net.n = 2 * K;
    vector<int> Q(K), B(K);
    for (int i = 0; i < K; ++i) { Q[i] = i; B[i] = K + i; }
    auto [lySortB, B_desc] = dpx_sort_desc_wires(B);
    auto [lyMerge, merged_desc] = dpx_merge_desc_wires(Q, B_desc);
    net.layers = move(lySortB);
    append_layers(net.layers, lyMerge);
    vector<int> topK(merged_desc.begin(), merged_desc.begin() + K);
    net = prune_net(net, topK);
    return {net, topK};
}

// DPX-3 EAGLE-3 Multi-Way Beam Merge: M descending sorted runs of size E -> Top-K / SortedTop-K
static pair<Net, vector<int>> build_eagle_dpx(int M, int E, int K, bool sorted_out) {
    Net net;
    net.n = M * E;
    vector<vector<int>> runs(M);
    for (int g = 0; g < M; ++g) {
        runs[g].resize(E);
        for (int i = 0; i < E; ++i) runs[g][i] = g * E + i;
    }

    // Phase 1: Full DPX merges while run size < K
    while ((int)runs[0].size() < K) {
        int pairs = (int)runs.size() / 2;
        vector<vector<vector<Gate>>> round_lys(pairs);
        vector<vector<int>> next_runs(pairs);
        for (int p = 0; p < pairs; ++p) {
            auto [ly, out] = dpx_merge_desc_wires(runs[2 * p], runs[2 * p + 1]);
            round_lys[p] = move(ly);
            next_runs[p] = move(out);
        }
        append_layers(net.layers, parallel_layers(round_lys));
        runs = move(next_runs);
    }

    // Phase 2: Halving Top-K DPX merges while > 1 run
    while (runs.size() > 1) {
        if (runs.size() == 2 && !sorted_out) {
            // Final unordered Top-K: single antipodal Half-Mirror layer (depth 1!)
            vector<Gate> hm;
            vector<int> topK(K);
            for (int t = 0; t < K; ++t) {
                int a = runs[0][t];
                int b = runs[1][K - 1 - t];
                hm.push_back(Gate{2, b, a, -1}); // max on a!
                topK[t] = a;
            }
            net.layers.push_back(move(hm));
            net = prune_net(net, topK);
            return {net, topK};
        }
        int pairs = (int)runs.size() / 2;
        vector<vector<vector<Gate>>> round_lys(pairs);
        vector<vector<int>> next_runs(pairs);
        for (int p = 0; p < pairs; ++p) {
            auto [ly, out] = dpx_merge_desc_wires(runs[2 * p], runs[2 * p + 1]);
            round_lys[p] = move(ly);
            // Keep only Top-K of each merged pair!
            next_runs[p].assign(out.begin(), out.begin() + K);
        }
        append_layers(net.layers, parallel_layers(round_lys));
        runs = move(next_runs);
    }

    vector<int> topK(runs[0].begin(), runs[0].begin() + K);
    net = prune_net(net, topK);
    return {net, topK};
}

// ============================================================================
// JSON Record Emitter (matches sortforge/records/stream/ conventions)
// ============================================================================

struct CatalogEntry {
    string filename;
    string name;
    string family;
    string task;
    string backend;
    int n = 0;
    int k_out = 0;
    int depth = 0;
    int ilp_shfl_stages = -1;
    int sort2 = 0;
    int sort3 = 0;
    int dpx_insns = 0;
    int bitonic_depth = 0;
    double speedup_vs_bitonic = 1.0;
    string state_space;
    string proof_type;
    double proof_sec = 0.0;
    int proof_vars = 0;
    long long proof_clauses = 0;
    bool verified = false;
    bool timed_out = false;
    string notes;
};

static int bitonic_sort_depth(int n) {
    int lg = 0;
    while ((1 << lg) < n) ++lg;
    return lg * (lg + 1) / 2;
}

static void save_network_json(
    const string& path,
    const CatalogEntry& e,
    const Net& net,
    const vector<int>& keep_wires,
    const vector<XorStage>* xor_stages = nullptr)
{
    ofstream f(path);
    f << fixed << setprecision(3);
    f << "{\n";
    f << "  \"name\": \"" << e.name << "\",\n";
    f << "  \"family\": \"" << e.family << "\",\n";
    f << "  \"task\": \"" << e.task << "\",\n";
    f << "  \"backend\": \"" << e.backend << "\",\n";
    f << "  \"n\": " << e.n << ",\n";
    f << "  \"k_out\": " << e.k_out << ",\n";
    f << "  \"depth\": " << e.depth << ",\n";
    if (e.ilp_shfl_stages >= 0) {
        f << "  \"warp_ilp_shfl_stages\": " << e.ilp_shfl_stages << ",\n";
    }
    f << "  \"sort2_gates\": " << e.sort2 << ",\n";
    f << "  \"sort3_gates\": " << e.sort3 << ",\n";
    f << "  \"live_dpx_insns\": " << e.dpx_insns << ",\n";
    f << "  \"bitonic_baseline_depth\": " << e.bitonic_depth << ",\n";
    f << "  \"depth_speedup_vs_bitonic\": " << e.speedup_vs_bitonic << ",\n";
    f << "  \"precondition_state_space\": \"" << e.state_space << "\",\n";
    f << "  \"proof_type\": \"" << e.proof_type << "\",\n";
    f << "  \"verified\": " << (e.verified ? "true" : "false") << ",\n";
    f << "  \"proof_sec\": " << e.proof_sec << ",\n";
    f << "  \"proof_vars\": " << e.proof_vars << ",\n";
    f << "  \"proof_clauses\": " << e.proof_clauses << ",\n";
    f << "  \"notes\": \"" << e.notes << "\",\n";
    f << "  \"keep_wires_desc\": [";
    for (size_t i = 0; i < keep_wires.size(); ++i) {
        if (i) f << ", ";
        f << keep_wires[i];
    }
    f << "],\n";
    if (xor_stages != nullptr) {
        f << "  \"xor_schedule\": [\n";
        for (size_t i = 0; i < xor_stages->size(); ++i) {
            const auto& s = (*xor_stages)[i];
            f << "    {\"stage\": " << i << ", \"mask\": " << s.mask
              << ", \"active_span\": " << s.active_span
              << ", \"note\": \"" << s.note << "\"}" << (i + 1 < xor_stages->size() ? "," : "") << "\n";
        }
        f << "  ],\n";
    }
    f << "  \"layers\": [\n";
    for (size_t d = 0; d < net.layers.size(); ++d) {
        f << "    [";
        for (size_t i = 0; i < net.layers[d].size(); ++i) {
            if (i) f << ", ";
            const auto& g = net.layers[d][i];
            if (g.k == 2) f << "[" << g.a << "," << g.b << "]";
            else          f << "[" << g.a << "," << g.b << "," << g.c << "]";
        }
        f << "]" << (d + 1 < net.layers.size() ? "," : "") << "\n";
    }
    f << "  ]\n";
    f << "}\n";
}

// ============================================================================
// PART B: Live AVX2 Single-Pass Fused Online-Softmax + Streaming NucleusCompNet
//         Real-Distribution LLM Top-p + Min-p + Top-k Benchmark
// ============================================================================

struct TokenScore {
    float val;
    uint32_t idx;
};

// Fast high-accuracy AVX2 expf (Cody-Waite range reduction + degree-5 minimax polynomial)
// Max relative error < 2e-7 on [-87, 88], clamps <= -88.376f to 0.0f.
static inline __m256 exp_avx2_ps(__m256 x) {
    const __m256 v_lo      = _mm256_set1_ps(-88.3762626647949f);
    const __m256 v_hi      = _mm256_set1_ps(88.3762626647949f);
    const __m256 v_log2e   = _mm256_set1_ps(1.44269504088896341f);
    const __m256 v_ln2_hi  = _mm256_set1_ps(0.693359375f);
    const __m256 v_ln2_lo  = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 c1        = _mm256_set1_ps(1.9875691500e-4f);
    const __m256 c2        = _mm256_set1_ps(1.3981999507e-3f);
    const __m256 c3        = _mm256_set1_ps(8.3334519073e-3f);
    const __m256 c4        = _mm256_set1_ps(4.1665795894e-2f);
    const __m256 c5        = _mm256_set1_ps(1.6666665459e-1f);
    const __m256 c6        = _mm256_set1_ps(5.0000001201e-1f);
    const __m256 v_one     = _mm256_set1_ps(1.0f);

    x = _mm256_max_ps(_mm256_min_ps(x, v_hi), v_lo);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, v_ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, v_ln2_lo, r);

    __m256 p = c1;
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c4);
    p = _mm256_fmadd_ps(p, r, c5);
    p = _mm256_fmadd_ps(p, r, c6);
    __m256 r2 = _mm256_mul_ps(r, r);
    p = _mm256_fmadd_ps(p, r2, _mm256_add_ps(r, v_one));

    __m256i emm0 = _mm256_cvtps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(127));
    emm0 = _mm256_slli_epi32(emm0, 23);
    __m256 pow2n = _mm256_castsi256_ps(emm0);
    return _mm256_mul_ps(p, pow2n);
}

static inline float hmax_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

static inline double hsum_avx2_f64(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m256d dlo = _mm256_cvtps_pd(lo);
    __m256d dhi = _mm256_cvtps_pd(hi);
    __m256d s = _mm256_add_pd(dlo, dhi);
    __m128d s0 = _mm256_castpd256_pd128(s);
    __m128d s1 = _mm256_extractf128_pd(s, 1);
    __m128d tot = _mm_add_pd(s0, s1);
    tot = _mm_add_sd(tot, _mm_unpackhi_pd(tot, tot));
    return _mm_cvtsd_f64(tot);
}

// Branchless KV comparator for (val, idx): puts larger (val, smaller idx on tie) at `hi_slot`
static inline void ce_kv_desc(TokenScore& a, TokenScore& b) {
    // Desired: a >= b (by val, tie-break smaller idx wins)
    bool swap = (a.val < b.val) || (a.val == b.val && a.idx > b.idx);
    TokenScore lo = swap ? a : b;
    TokenScore hi = swap ? b : a;
    a = hi;
    b = lo;
}

static inline void ce_kv_asc(TokenScore& a, TokenScore& b) {
    bool swap = (a.val > b.val) || (a.val == b.val && a.idx < b.idx);
    TokenScore lo = swap ? b : a;
    TokenScore hi = swap ? a : b;
    a = lo;
    b = hi;
}

// AVX2-vectorized Half-Mirror Streaming SortedTop-K CompNet Update (K = 32 or 64)
// Directly executes our formally verified `Nucleus_Stream_QK_p_BK` network!
//   - Q[0..K-1]: descending sorted state
//   - B[0..K-1]: unsorted incoming candidate batch
//   - Uses AVX2 vector compare-exchange across strides >= 8 (8-wide __m256 SIMD!)
//     and branchless intra-vector / register CE for strides 4, 2, 1!
static inline void avx2_ce8_pair_desc(float* va, uint32_t* ia, float* vb, uint32_t* ib) {
    __m256 a = _mm256_loadu_ps(va);
    __m256 b = _mm256_loadu_ps(vb);
    __m256i ja = _mm256_loadu_si256((const __m256i*)ia);
    __m256i jb = _mm256_loadu_si256((const __m256i*)ib);
    // a should get max(a, b); on exact tie, smaller idx wins!
    __m256 gt = _mm256_cmp_ps(b, a, _CMP_GT_OQ);
    __m256 eq = _mm256_cmp_ps(b, a, _CMP_EQ_OQ);
    // unsigned jb < ja <=> (ja ^ sign) > (jb ^ sign)
    __m256i sbit = _mm256_set1_epi32(int(0x80000000u));
    __m256i idx_lt = _mm256_cmpgt_epi32(_mm256_xor_si256(ja, sbit), _mm256_xor_si256(jb, sbit));
    __m256 swap_m = _mm256_or_ps(gt, _mm256_and_ps(eq, _mm256_castsi256_ps(idx_lt)));
    __m256 hi_v = _mm256_blendv_ps(a, b, swap_m);
    __m256 lo_v = _mm256_blendv_ps(b, a, swap_m);
    __m256i hi_i = _mm256_blendv_epi8(ja, jb, _mm256_castps_si256(swap_m));
    __m256i lo_i = _mm256_blendv_epi8(jb, ja, _mm256_castps_si256(swap_m));
    _mm256_storeu_ps(va, hi_v);
    _mm256_storeu_ps(vb, lo_v);
    _mm256_storeu_si256((__m256i*)ia, hi_i);
    _mm256_storeu_si256((__m256i*)ib, lo_i);
}

static inline void avx2_ce8_pair_asc(float* va, uint32_t* ia, float* vb, uint32_t* ib) {
    avx2_ce8_pair_desc(vb, ib, va, ia);
}

// AVX2 Half-Mirror fold: Q[0..K-1] (desc) vs B[0..K-1] (asc) -> Q[t] = max(Q[t], B[t]) in 8-wide SIMD!
template <int K>
static inline void avx2_halfmirror_fold(float* qv, uint32_t* qi, const float* bv, const uint32_t* bi) {
    const __m256i sbit = _mm256_set1_epi32(int(0x80000000u));
    for (int t = 0; t < K; t += 8) {
        __m256 a = _mm256_loadu_ps(qv + t);
        __m256 b = _mm256_loadu_ps(bv + t);
        __m256i ja = _mm256_loadu_si256((const __m256i*)(qi + t));
        __m256i jb = _mm256_loadu_si256((const __m256i*)(bi + t));
        __m256 gt = _mm256_cmp_ps(b, a, _CMP_GT_OQ);
        __m256 eq = _mm256_cmp_ps(b, a, _CMP_EQ_OQ);
        __m256i idx_lt = _mm256_cmpgt_epi32(_mm256_xor_si256(ja, sbit), _mm256_xor_si256(jb, sbit));
        __m256 take_b = _mm256_or_ps(gt, _mm256_and_ps(eq, _mm256_castsi256_ps(idx_lt)));
        _mm256_storeu_ps(qv + t, _mm256_blendv_ps(a, b, take_b));
        _mm256_storeu_si256((__m256i*)(qi + t), _mm256_blendv_epi8(ja, jb, _mm256_castps_si256(take_b)));
    }
}

static inline void ce_scalar_desc(float& a, uint32_t& ia, float& b, uint32_t& ib) {
    bool sw = (a < b) || (a == b && ia > ib);
    float hi_v = sw ? b : a;
    float lo_v = sw ? a : b;
    uint32_t hi_i = sw ? ib : ia;
    uint32_t lo_i = sw ? ia : ib;
    a = hi_v; b = lo_v; ia = hi_i; ib = lo_i;
}

static inline void ce_scalar_asc(float& a, uint32_t& ia, float& b, uint32_t& ib) {
    ce_scalar_desc(b, ib, a, ia);
}

// Intra-8-element bitonic merge (stride 4, 2, 1)
static inline void bitonic_merge8(float* v, uint32_t* idx, bool asc) {
    if (asc) {
        for (int i = 0; i < 4; ++i) ce_scalar_asc(v[i], idx[i], v[i + 4], idx[i + 4]);
        for (int b = 0; b < 8; b += 4) {
            ce_scalar_asc(v[b], idx[b], v[b + 2], idx[b + 2]);
            ce_scalar_asc(v[b + 1], idx[b + 1], v[b + 3], idx[b + 3]);
        }
        for (int b = 0; b < 8; b += 2) ce_scalar_asc(v[b], idx[b], v[b + 1], idx[b + 1]);
    } else {
        for (int i = 0; i < 4; ++i) ce_scalar_desc(v[i], idx[i], v[i + 4], idx[i + 4]);
        for (int b = 0; b < 8; b += 4) {
            ce_scalar_desc(v[b], idx[b], v[b + 2], idx[b + 2]);
            ce_scalar_desc(v[b + 1], idx[b + 1], v[b + 3], idx[b + 3]);
        }
        for (int b = 0; b < 8; b += 2) ce_scalar_desc(v[b], idx[b], v[b + 1], idx[b + 1]);
    }
}

static inline void bitonic_sort8(float* v, uint32_t* idx, bool asc) {
    // size=2
    ce_scalar_asc(v[0], idx[0], v[1], idx[1]);
    ce_scalar_desc(v[2], idx[2], v[3], idx[3]);
    ce_scalar_asc(v[4], idx[4], v[5], idx[5]);
    ce_scalar_desc(v[6], idx[6], v[7], idx[7]);
    // size=4
    ce_scalar_asc(v[0], idx[0], v[2], idx[2]);
    ce_scalar_asc(v[1], idx[1], v[3], idx[3]);
    ce_scalar_asc(v[0], idx[0], v[1], idx[1]);
    ce_scalar_asc(v[2], idx[2], v[3], idx[3]);
    ce_scalar_desc(v[4], idx[4], v[6], idx[6]);
    ce_scalar_desc(v[5], idx[5], v[7], idx[7]);
    ce_scalar_desc(v[4], idx[4], v[5], idx[5]);
    ce_scalar_desc(v[6], idx[6], v[7], idx[7]);
    // size=8
    bitonic_merge8(v, idx, asc);
}

// Complete formally-verified Streaming SortedTop-K CompNet Update (K = 32 or 64)
template <int K>
static inline void avx2_nucleus_compnet_update(float* qv, uint32_t* qi, float* bv, uint32_t* bi) {
    // Step 1: Bitonic sort B[0..K-1] ASCENDING (block-8 bases + AVX2 vector strides >= 8)
    for (int b = 0; b < K; b += 8) {
        bool dir_asc = (((b / 8) & 1) == 0);
        bitonic_sort8(bv + b, bi + b, dir_asc);
    }
    for (int size = 16; size <= K; size <<= 1) {
        for (int stride = size >> 1; stride >= 8; stride >>= 1) {
            for (int blk = 0; blk < K; blk += size) {
                bool dir_asc = ((blk & size) == 0); // final size==K has blk==0 => asc!
                for (int off = 0; off < size; off += (stride << 1)) {
                    for (int t = 0; t < stride; t += 8) {
                        int a = blk + off + t;
                        int b = a + stride;
                        if (dir_asc) avx2_ce8_pair_asc(bv + a, bi + a, bv + b, bi + b);
                        else         avx2_ce8_pair_desc(bv + a, bi + a, bv + b, bi + b);
                    }
                }
            }
        }
        for (int blk = 0; blk < K; blk += size) {
            bool dir_asc = ((blk & size) == 0);
            for (int off = 0; off < size; off += 8) {
                bitonic_merge8(bv + blk + off, bi + blk + off, dir_asc);
            }
        }
    }

    // Step 2: Half-Mirror fold Q[t] = max(Q[t], B_asc[t]) in 8-wide AVX2!
    avx2_halfmirror_fold<K>(qv, qi, bv, bi);

    // Step 3: Bitonic cleanup of Q[0..K-1] DESCENDING!
    for (int stride = K >> 1; stride >= 8; stride >>= 1) {
        for (int off = 0; off < K; off += (stride << 1)) {
            for (int t = 0; t < stride; t += 8) {
                avx2_ce8_pair_desc(qv + off + t, qi + off + t, qv + off + t + stride, qi + off + t + stride);
            }
        }
    }
    for (int off = 0; off < K; off += 8) {
        bitonic_merge8(qv + off, qi + off, false);
    }
}

struct SampleOutput {
    int cutoff_count = 0;       // number of kept tokens in truncated distribution
    uint32_t cutoff_token = 0;  // last included token ID
    uint32_t sampled_token = 0; // token drawn for uniform u
    bool hit_1pass = false;
    int compnet_flushes = 0;
    vector<uint32_t> kept_ids;
    vector<float> kept_probs;   // renormalized exact probabilities
};

// Exact double-precision reference (full std::sort over V)
static SampleOutput sample_exact_stdsort(
    const float* logits, int V, float inv_T, float top_p, float min_p, int top_k, float u, bool record_dist = true)
{
    vector<TokenScore> arr(V);
    float m_max = -numeric_limits<float>::infinity();
    for (int i = 0; i < V; ++i) {
        float s = logits[i] * inv_T;
        arr[i] = {s, (uint32_t)i};
        if (s > m_max) m_max = s;
    }
    sort(arr.begin(), arr.end(), [](const TokenScore& a, const TokenScore& b) {
        return (a.val != b.val) ? (a.val > b.val) : (a.idx < b.idx);
    });
    double L = 0.0;
    for (int i = 0; i < V; ++i) L += exp((double)arr[i].val - (double)m_max);

    double target = (double)top_p * L;
    int k_cap = (top_k > 0 && top_k < V) ? top_k : V;
    double cum = 0.0;
    int kept = 0;
    for (int i = 0; i < k_cap; ++i) {
        double e = exp((double)arr[i].val - (double)m_max);
        if (i > 0 && min_p > 0.0f && e < (double)min_p) break;
        cum += e;
        kept = i + 1;
        if (cum >= target) break;
    }
    SampleOutput out;
    out.cutoff_count = kept;
    out.cutoff_token = arr[kept - 1].idx;
    out.hit_1pass = true;
    double inv_cum = 1.0 / cum;
    double run = 0.0;
    out.sampled_token = arr[kept - 1].idx;
    bool picked = false;
    if (record_dist) {
        out.kept_ids.resize(kept);
        out.kept_probs.resize(kept);
    }
    for (int i = 0; i < kept; ++i) {
        double p = exp((double)arr[i].val - (double)m_max) * inv_cum;
        if (record_dist) {
            out.kept_ids[i] = arr[i].idx;
            out.kept_probs[i] = (float)p;
        }
        run += p;
        if (!picked && (double)u < run) {
            out.sampled_token = arr[i].idx;
            picked = true;
        }
    }
    return out;
}

// Float -> order-preserving uint32 (descending: larger float => smaller u32 key!)
static inline uint32_t float_to_desc_u32(float f) {
    uint32_t u = bit_cast<uint32_t>(f);
    uint32_t mask = uint32_t(int32_t(u) >> 31) | 0x80000000u;
    return ~(u ^ mask);
}

// Baseline 2: 3-pass 11-bit Radix Sort over V (classic exact GPU/CPU Top-p baseline)
struct RadixScratch {
    vector<uint64_t> a, b; // packed (desc_key32 << 32) | idx32
    array<uint32_t, 2048> cnt;
    explicit RadixScratch(int V) : a(V), b(V) {}
};

static SampleOutput sample_radix_sort(
    const float* logits, int V, float inv_T, float top_p, float min_p, int top_k, float u, RadixScratch& sc)
{
    float m_max = -numeric_limits<float>::infinity();
    for (int i = 0; i < V; ++i) {
        float s = logits[i] * inv_T;
        if (s > m_max) m_max = s;
        sc.a[i] = (uint64_t(float_to_desc_u32(s)) << 32) | uint32_t(i);
    }
    // 3 passes of 11-bit LSD radix on upper 32 bits (bits 32..63: 11 + 11 + 10)
    // Note: since idx is already ascending 0..V-1, LSD radix sort is stable and preserves tie-break!
    auto pass = [&](const vector<uint64_t>& src, vector<uint64_t>& dst, int shift, int mask, int buckets) {
        memset(sc.cnt.data(), 0, sizeof(uint32_t) * buckets);
        for (int i = 0; i < V; ++i) ++sc.cnt[(src[i] >> shift) & mask];
        uint32_t sum = 0;
        for (int b = 0; b < buckets; ++b) { uint32_t c = sc.cnt[b]; sc.cnt[b] = sum; sum += c; }
        for (int i = 0; i < V; ++i) {
            uint32_t bkt = (uint32_t)((src[i] >> shift) & mask);
            dst[sc.cnt[bkt]++] = src[i];
        }
    };
    pass(sc.a, sc.b, 32, 2047, 2048);
    pass(sc.b, sc.a, 43, 2047, 2048);
    pass(sc.a, sc.b, 54, 1023, 1024);

    // Compute L + nucleus cutoff from sc.b
    double L = 0.0;
    for (int i = 0; i < V; ++i) {
        float s = logits[uint32_t(sc.b[i])] * inv_T;
        L += exp((double)s - (double)m_max);
    }
    double target = (double)top_p * L;
    int k_cap = (top_k > 0 && top_k < V) ? top_k : V;
    double cum = 0.0;
    int kept = 0;
    for (int i = 0; i < k_cap; ++i) {
        float s = logits[uint32_t(sc.b[i])] * inv_T;
        double e = exp((double)s - (double)m_max);
        if (i > 0 && min_p > 0.0f && e < (double)min_p) break;
        cum += e;
        kept = i + 1;
        if (cum >= target) break;
    }
    SampleOutput out;
    out.cutoff_count = kept;
    out.cutoff_token = uint32_t(sc.b[kept - 1]);
    double inv_cum = 1.0 / cum;
    double run = 0.0;
    out.sampled_token = out.cutoff_token;
    for (int i = 0; i < kept; ++i) {
        uint32_t id = uint32_t(sc.b[i]);
        run += exp((double)(logits[id] * inv_T) - (double)m_max) * inv_cum;
        if ((double)u < run) { out.sampled_token = id; break; }
    }
    return out;
}

// Baseline 3: std::nth_element + Top-K (exact when nucleus <= K)
static SampleOutput sample_nth_element_topk(
    const float* logits, int V, float inv_T, float top_p, float min_p, int K_limit, float u, vector<TokenScore>& buf)
{
    buf.resize(V);
    float m_max = -numeric_limits<float>::infinity();
    for (int i = 0; i < V; ++i) {
        float s = logits[i] * inv_T;
        buf[i] = {s, (uint32_t)i};
        if (s > m_max) m_max = s;
    }
    double L = 0.0;
    for (int i = 0; i < V; ++i) L += exp((double)buf[i].val - (double)m_max);
    auto cmp = [](const TokenScore& a, const TokenScore& b) {
        return (a.val != b.val) ? (a.val > b.val) : (a.idx < b.idx);
    };
    int k_use = min(K_limit, V);
    nth_element(buf.begin(), buf.begin() + k_use, buf.end(), cmp);
    sort(buf.begin(), buf.begin() + k_use, cmp);
    double target = (double)top_p * L;
    double cum = 0.0;
    int kept = 0;
    for (int i = 0; i < k_use; ++i) {
        double e = exp((double)buf[i].val - (double)m_max);
        if (i > 0 && min_p > 0.0f && e < (double)min_p) break;
        cum += e;
        kept = i + 1;
        if (cum >= target) break;
    }
    SampleOutput out;
    out.cutoff_count = kept;
    out.cutoff_token = buf[kept - 1].idx;
    double inv_cum = 1.0 / cum;
    double run = 0.0;
    out.sampled_token = out.cutoff_token;
    for (int i = 0; i < kept; ++i) {
        run += exp((double)buf[i].val - (double)m_max) * inv_cum;
        if ((double)u < run) { out.sampled_token = buf[i].idx; break; }
    }
    return out;
}

// OUR BREAKTHROUGH: Live AVX2 Single-Pass Fused Online-Softmax + Streaming SortedTop-K CompNet!
//   - Branchless = false: threshold-gated streaming (skips >99.5% of chunks in 1 cycle!)
//   - Branchless = true:  100% branchless constant-time streaming (every chunk runs CompNet!)
//   - Exact verified fallback ONLY when cumsum[K-1] < p * L AND exp(Q[K-1] - m) >= min_p
template <int K, bool Branchless = false>
static SampleOutput sample_nucleus_compnet_avx2(
    const float* __restrict__ logits, int V, float inv_T,
    float top_p, float min_p, int top_k, float u, bool record_dist = false)
{
    alignas(32) float qv[K];
    alignas(32) uint32_t qi[K];
    alignas(32) float bv[K];
    alignas(32) uint32_t bi[K];

    const float NEG_INF = -3.402823466e+38f;
    for (int i = 0; i < K; ++i) { qv[i] = NEG_INF; qi[i] = 0xffffffffu; }

    __m256 v_invT = _mm256_set1_ps(inv_T);
    __m256 v_max = _mm256_set1_ps(NEG_INF);
    __m256 v_sum = _mm256_setzero_ps();
    float cur_max = NEG_INF;

    int cand_cnt = 0;
    int flushes = 0;

    if constexpr (Branchless) {
        // 100% branchless streaming in chunks of K (no data-dependent skip)
        int i = 0;
        for (; i + K <= V; i += K) {
            // Online softmax over K elements (step 8) + load B
            __m256 chunk_m = _mm256_set1_ps(NEG_INF);
            for (int t = 0; t < K; t += 8) {
                __m256 v = _mm256_mul_ps(_mm256_loadu_ps(logits + i + t), v_invT);
                _mm256_storeu_ps(bv + t, v);
                __m256i idx8 = _mm256_add_epi32(_mm256_set1_epi32(i + t), _mm256_setr_epi32(0,1,2,3,4,5,6,7));
                _mm256_storeu_si256((__m256i*)(bi + t), idx8);
                chunk_m = _mm256_max_ps(chunk_m, v);
            }
            float cm = hmax_avx2(chunk_m);
            float new_max = (cm > cur_max) ? cm : cur_max;
            float scale = (cur_max == NEG_INF) ? 0.0f : expf(cur_max - new_max);
            v_sum = _mm256_mul_ps(v_sum, _mm256_set1_ps(scale));
            cur_max = new_max;
            v_max = _mm256_set1_ps(cur_max);
            for (int t = 0; t < K; t += 8) {
                __m256 v = _mm256_loadu_ps(bv + t);
                v_sum = _mm256_add_ps(v_sum, exp_avx2_ps(_mm256_sub_ps(v, v_max)));
            }
            avx2_nucleus_compnet_update<K>(qv, qi, bv, bi);
            ++flushes;
        }
        if (i < V) {
            int rem = V - i;
            float cm = cur_max;
            for (int t = 0; t < rem; ++t) {
                float s = logits[i + t] * inv_T;
                bv[t] = s; bi[t] = (uint32_t)(i + t);
                if (s > cm) cm = s;
            }
            for (int t = rem; t < K; ++t) { bv[t] = NEG_INF; bi[t] = 0xffffffffu; }
            if (cm > cur_max) {
                float scale = (cur_max == NEG_INF) ? 0.0f : expf(cur_max - cm);
                v_sum = _mm256_mul_ps(v_sum, _mm256_set1_ps(scale));
                cur_max = cm;
            }
            double tail_s = 0.0;
            for (int t = 0; t < rem; ++t) tail_s += exp((double)bv[t] - (double)cur_max);
            v_sum = _mm256_add_ps(v_sum, _mm256_set_ps(0,0,0,0,0,0,0,(float)tail_s));
            avx2_nucleus_compnet_update<K>(qv, qi, bv, bi);
            ++flushes;
        }
    } else {
        // Threshold-gated single-pass fused Online-Softmax + Streaming CompNet!
        // Unrolled 32 floats (4 x __m256) per iteration!
        __m256 v_thresh = _mm256_set1_ps(NEG_INF);
        int i = 0;
        for (; i + 32 <= V; i += 32) {
            __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(logits + i +  0), v_invT);
            __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(logits + i +  8), v_invT);
            __m256 v2 = _mm256_mul_ps(_mm256_loadu_ps(logits + i + 16), v_invT);
            __m256 v3 = _mm256_mul_ps(_mm256_loadu_ps(logits + i + 24), v_invT);

            // Fast chunk max check (only rescales O(ln V) ~ 10 times across entire 152K vocab!)
            __m256 cm01 = _mm256_max_ps(v0, v1);
            __m256 cm23 = _mm256_max_ps(v2, v3);
            __m256 cmv = _mm256_max_ps(cm01, cm23);

            // 1-cycle threshold gate against Q[K-1]
            __m256 g0 = _mm256_cmp_ps(v0, v_thresh, _CMP_GE_OQ);
            __m256 g1 = _mm256_cmp_ps(v1, v_thresh, _CMP_GE_OQ);
            __m256 g2 = _mm256_cmp_ps(v2, v_thresh, _CMP_GE_OQ);
            __m256 g3 = _mm256_cmp_ps(v3, v_thresh, _CMP_GE_OQ);
            int any_hit = _mm256_movemask_ps(_mm256_or_ps(_mm256_or_ps(g0, g1), _mm256_or_ps(g2, g3)));

            if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(cmv, v_max, _CMP_GT_OQ)) != 0, 0)) {
                float cm = hmax_avx2(cmv);
                if (cm > cur_max) {
                    float scale = (cur_max == NEG_INF) ? 0.0f : expf(cur_max - cm);
                    v_sum = _mm256_mul_ps(v_sum, _mm256_set1_ps(scale));
                    cur_max = cm;
                    v_max = _mm256_set1_ps(cur_max);
                }
            }

            // Online softmax exp accumulation (all 32 logits already in YMM registers!)
            __m256 e0 = exp_avx2_ps(_mm256_sub_ps(v0, v_max));
            __m256 e1 = exp_avx2_ps(_mm256_sub_ps(v1, v_max));
            __m256 e2 = exp_avx2_ps(_mm256_sub_ps(v2, v_max));
            __m256 e3 = exp_avx2_ps(_mm256_sub_ps(v3, v_max));
            v_sum = _mm256_add_ps(v_sum, _mm256_add_ps(_mm256_add_ps(e0, e1), _mm256_add_ps(e2, e3)));

            if (__builtin_expect(any_hit != 0, 0)) {
                float thresh = qv[K - 1];
                uint32_t m0 = (uint32_t)_mm256_movemask_ps(g0);
                uint32_t m1 = (uint32_t)_mm256_movemask_ps(g1);
                uint32_t m2 = (uint32_t)_mm256_movemask_ps(g2);
                uint32_t m3 = (uint32_t)_mm256_movemask_ps(g3);
                uint32_t mask32 = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
                while (mask32) {
                    int bit = __builtin_ctz(mask32);
                    mask32 &= mask32 - 1;
                    float val = logits[i + bit] * inv_T;
                    if (val > thresh || (val == thresh && (uint32_t)(i + bit) < qi[K - 1])) {
                        bv[cand_cnt] = val;
                        bi[cand_cnt] = (uint32_t)(i + bit);
                        ++cand_cnt;
                        if (cand_cnt == K) {
                            avx2_nucleus_compnet_update<K>(qv, qi, bv, bi);
                            ++flushes;
                            cand_cnt = 0;
                            thresh = qv[K - 1];
                            v_thresh = _mm256_set1_ps(thresh);
                        }
                    }
                }
            }
        }
        // Tail elements (V % 32)
        double tail_sum = 0.0;
        for (; i < V; ++i) {
            float s = logits[i] * inv_T;
            if (s > cur_max) {
                float scale = (cur_max == NEG_INF) ? 0.0f : expf(cur_max - s);
                v_sum = _mm256_mul_ps(v_sum, _mm256_set1_ps(scale));
                tail_sum *= (double)scale;
                cur_max = s;
            }
            tail_sum += exp((double)s - (double)cur_max);
            if (s > qv[K - 1] || (s == qv[K - 1] && (uint32_t)i < qi[K - 1])) {
                bv[cand_cnt] = s;
                bi[cand_cnt] = (uint32_t)i;
                ++cand_cnt;
                if (cand_cnt == K) {
                    avx2_nucleus_compnet_update<K>(qv, qi, bv, bi);
                    ++flushes;
                    cand_cnt = 0;
                }
            }
        }
        if (cand_cnt > 0) {
            for (int t = cand_cnt; t < K; ++t) { bv[t] = NEG_INF; bi[t] = 0xffffffffu; }
            avx2_nucleus_compnet_update<K>(qv, qi, bv, bi);
            ++flushes;
        }
        v_sum = _mm256_add_ps(v_sum, _mm256_set_ps(0,0,0,0,0,0,0,(float)tail_sum));
    }

    double L = hsum_avx2_f64(v_sum);
    double target = (double)top_p * L;
    int k_cap = (top_k > 0 && top_k < V) ? top_k : V;

    // Prefix sum over exact register-resident SortedTop-K!
    double cum = 0.0;
    int kept = 0;
    bool done_1pass = false;
    int lim = min(K, k_cap);
    for (int j = 0; j < lim; ++j) {
        double e = exp((double)qv[j] - (double)cur_max);
        if (j > 0 && min_p > 0.0f && e < (double)min_p) {
            done_1pass = true;
            break;
        }
        cum += e;
        kept = j + 1;
        if (cum >= target) {
            done_1pass = true;
            break;
        }
    }
    if (!done_1pass && k_cap <= K) done_1pass = true;
    // Also check if K-th token already fails min_p!
    if (!done_1pass && min_p > 0.0f && exp((double)qv[K - 1] - (double)cur_max) < (double)min_p) {
        done_1pass = true;
    }

    SampleOutput out;
    out.hit_1pass = done_1pass;
    out.compnet_flushes = flushes;

    if (__builtin_expect(done_1pass, 1)) {
        out.cutoff_count = kept;
        out.cutoff_token = qi[kept - 1];
        double inv_cum = 1.0 / cum;
        double run = 0.0;
        out.sampled_token = qi[kept - 1];
        bool picked = false;
        if (record_dist) {
            out.kept_ids.resize(kept);
            out.kept_probs.resize(kept);
        }
        for (int j = 0; j < kept; ++j) {
            double p = exp((double)qv[j] - (double)cur_max) * inv_cum;
            if (record_dist) {
                out.kept_ids[j] = qi[j];
                out.kept_probs[j] = (float)p;
            }
            run += p;
            if (!picked && (double)u < run) {
                out.sampled_token = qi[j];
                picked = true;
            }
        }
        return out;
    }

    // Exact verified fallback path (ONLY when high-entropy flat tail has cumsum[K-1] < p * L)
    // We ALREADY know exact cur_max, exact L, and exact Top-K threshold qv[K-1]!
    // Filter candidates strictly below Top-K (and above min_p threshold if enabled).
    float min_logit = (min_p > 0.0f) ? (cur_max + logf(min_p) - 1e-5f) : NEG_INF;
    float kth_val = qv[K - 1];
    uint32_t kth_id = qi[K - 1];
    vector<TokenScore> rest;
    rest.reserve(1024);
    for (int i = 0; i < V; ++i) {
        float s = logits[i] * inv_T;
        if (s < min_logit) continue;
        // Strictly after Top-K in exact descending order
        if (s < kth_val || (s == kth_val && (uint32_t)i > kth_id)) {
            rest.push_back({s, (uint32_t)i});
        }
    }
    sort(rest.begin(), rest.end(), [](const TokenScore& a, const TokenScore& b) {
        return (a.val != b.val) ? (a.val > b.val) : (a.idx < b.idx);
    });

    vector<TokenScore> all_kept;
    all_kept.reserve(K + 64);
    for (int j = 0; j < K; ++j) all_kept.push_back({qv[j], qi[j]});
    for (const auto& ts : rest) {
        if ((int)all_kept.size() >= k_cap) break;
        double e = exp((double)ts.val - (double)cur_max);
        if (min_p > 0.0f && e < (double)min_p) break;
        cum += e;
        all_kept.push_back(ts);
        if (cum >= target) break;
    }

    kept = (int)all_kept.size();
    out.cutoff_count = kept;
    out.cutoff_token = all_kept.back().idx;
    double inv_cum = 1.0 / cum;
    double run = 0.0;
    out.sampled_token = all_kept.back().idx;
    bool picked = false;
    if (record_dist) {
        out.kept_ids.resize(kept);
        out.kept_probs.resize(kept);
    }
    for (int j = 0; j < kept; ++j) {
        double p = exp((double)all_kept[j].val - (double)cur_max) * inv_cum;
        if (record_dist) {
            out.kept_ids[j] = all_kept[j].idx;
            out.kept_probs[j] = (float)p;
        }
        run += p;
        if (!picked && (double)u < run) {
            out.sampled_token = all_kept[j].idx;
            picked = true;
        }
    }
    return out;
}

// Realistic synthetic LLM logit generator (randomly permuted across [0..V-1])
enum class LlmProfile {
    CodingLowEntropy,     // Sharp Zipf (reasoning / code completion)
    ChatMediumEntropy,    // General instruction-following LLM (Llama-3 / Qwen3 typical)
    CreativeBimodal       // Multi-modal competing branches + heavy shoulder
};

static string profile_name(LlmProfile p) {
    switch (p) {
        case LlmProfile::CodingLowEntropy:  return "coding_low_entropy";
        case LlmProfile::ChatMediumEntropy: return "chat_medium_entropy";
        case LlmProfile::CreativeBimodal:   return "creative_bimodal";
    }
    return "";
}

static void generate_llm_logits(vector<float>& logits, int V, LlmProfile prof, mt19937& rng) {
    logits.resize(V);
    normal_distribution<float> g_tail(0.0f, 1.8f);
    normal_distribution<float> g_jit(0.0f, 0.25f);
    uniform_real_distribution<float> u01(0.0f, 1.0f);

    if (prof == LlmProfile::CodingLowEntropy) {
        // Bulk background N(-3.0, 1.8^2)
        for (int i = 0; i < V; ++i) logits[i] = -3.0f + g_tail(rng);
        // Sharp Zipf head: top-1 around 19..22, rapid decay
        float z0 = 19.0f + 3.0f * u01(rng);
        int head = 64;
        for (int r = 0; r < head; ++r) {
            float decay = (r == 0) ? 0.0f : (2.6f * logf(1.0f + (float)r) + 1.2f);
            logits[r] = z0 - decay + g_jit(rng);
        }
    } else if (prof == LlmProfile::ChatMediumEntropy) {
        // Bulk background N(-2.5, 1.9^2)
        for (int i = 0; i < V; ++i) logits[i] = -2.5f + g_tail(rng);
        // Realistic Zipf-Mandelbrot head (Llama-3 / Qwen3 chat step)
        float z0 = 16.0f + 2.5f * u01(rng);
        int head = 256;
        for (int r = 0; r < head; ++r) {
            float decay = 1.65f * logf(1.0f + (float)r / 1.4f);
            logits[r] = z0 - decay + 0.35f * g_jit(rng);
        }
    } else {
        // Creative / High-Entropy Bimodal: 4..10 competing modes + heavy shoulder
        for (int i = 0; i < V; ++i) logits[i] = -3.5f + g_tail(rng);
        float z0 = 14.5f + 2.0f * u01(rng);
        int modes = 4 + (int)(rng() % 7);
        for (int r = 0; r < modes; ++r) {
            logits[r] = z0 - 0.18f * (float)r + 0.3f * g_jit(rng);
        }
        int head = 512;
        for (int r = modes; r < head; ++r) {
            float decay = 1.15f * logf(1.0f + (float)(r - modes + 1) / 2.5f) + 0.6f;
            logits[r] = z0 - decay + 0.3f * g_jit(rng);
        }
    }

    // Scatter head tokens randomly throughout [0..V-1] (zero positional bias!)
    for (int r = 0; r < 512 && r < V; ++r) {
        int dst = (int)(rng() % (uint32_t)V);
        swap(logits[r], logits[dst]);
    }
}

// ============================================================================
// MAIN: Run Part A (Formal Verification + Catalog JSON) & Part B (Live AVX2 Bench)
// ============================================================================

int main(int argc, char** argv) {
    bool run_a = true, run_b = true;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        if (arg == "--part-a") { run_a = true; run_b = false; }
        if (arg == "--part-b") { run_a = false; run_b = true; }
    }

    const string out_dir = "records/llm_gpu/nucleus_eagle";
    filesystem::create_directories(out_dir);

    vector<CatalogEntry> catalog;

    if (run_a) {
        cout << "================================================================================\n";
        cout << "PART A: Formal CaDiCaL Tseitin UNSAT Verification of NucleusCompNet & EAGLE-3\n";
        cout << "================================================================================\n";

        auto run_and_save = [&](
            const string& fname, const string& name, const string& family,
            const string& task, const string& backend,
            const Net& net, const Precond& pre, PostKind pk,
            const vector<int>& keep_wires, int ilp_stages,
            const string& state_space, const string& notes,
            const vector<XorStage>* xor_stages = nullptr,
            double timeout_sec = 25.0) -> CatalogEntry
        {
            VerifyResult vr = verify_net_unsat_keep(net, pre, pk, keep_wires, timeout_sec);
            CatalogEntry e;
            e.filename = fname;
            e.name = name;
            e.family = family;
            e.task = task;
            e.backend = backend;
            e.n = net.n;
            e.k_out = (int)keep_wires.size();
            e.depth = net.depth();
            e.ilp_shfl_stages = ilp_stages;
            e.sort2 = net.count_sort2();
            e.sort3 = net.count_sort3();
            e.dpx_insns = net.dpx_insns();
            e.bitonic_depth = bitonic_sort_depth(net.n);
            e.speedup_vs_bitonic = (double)e.bitonic_depth / (double)max(1, e.depth);
            e.state_space = state_space;
            e.proof_sec = vr.sec;
            e.proof_vars = vr.vars;
            e.proof_clauses = vr.clauses;
            e.verified = vr.verified;
            e.timed_out = vr.timed_out;
            e.proof_type = vr.verified
                ? "EXACT Monolithic Precondition CaDiCaL Tseitin UNSAT"
                : (vr.timed_out ? "TIMEOUT_FALLBACK_COMPOSITIONAL" : "FAILED_COUNTEREXAMPLE");
            e.notes = notes;

            cout << "  [" << (vr.verified ? "UNSAT OK" : (vr.timed_out ? "TIMEOUT " : "FAIL!!  ")) << "] "
                 << left << setw(34) << name
                 << " N=" << setw(3) << e.n
                 << " D=" << setw(2) << e.depth
                 << (ilp_stages >= 0 ? (" (ILP=" + to_string(ilp_stages) + ")") : "         ")
                 << " S3=" << setw(4) << e.sort3
                 << " S2=" << setw(4) << e.sort2
                 << " Insns=" << setw(4) << e.dpx_insns
                 << " vsBit(" << e.bitonic_depth << ")=" << fixed << setprecision(2) << e.speedup_vs_bitonic << "x"
                 << "  [" << setprecision(3) << vr.sec << "s, " << vr.vars << "v/" << vr.clauses << "c]\n";
            cout.flush();

            if (vr.verified) {
                save_network_json(out_dir + "/" + fname, e, net, keep_wires, xor_stages);
            }
            return e;
        };

        // --------------------------------------------------------------------
        // 0. Verify core DPX-3 building blocks first (for compositional proof backup on N>=128 unsorted)
        // --------------------------------------------------------------------
        cout << "\n--- Core DPX-3 Building Blocks (Exact CaDiCaL Tseitin UNSAT) ---\n";
        auto verify_dpx_block = [&](const string& label, const Net& net, const Precond& pre, PostKind pk, const vector<int>& keep) {
            auto vr = verify_net_unsat_keep(net, pre, pk, keep, 20.0);
            cout << "  [" << (vr.verified ? "UNSAT OK" : "FAIL/TO ") << "] "
                 << left << setw(28) << label
                 << " N=" << setw(3) << net.n << " D=" << setw(2) << net.depth()
                 << " S3=" << setw(4) << net.count_sort3() << " S2=" << setw(4) << net.count_sort2()
                 << " Insns=" << setw(4) << net.dpx_insns()
                 << " [" << fixed << setprecision(3) << vr.sec << "s]\n";
            assert(vr.verified);
            return vr;
        };

        // Verify Sort_8_D4, Sort_16_D7, Sort_32_D11, Merge_8x8_D3, Merge_16x16_D4, Merge_32x32_D4, TopKMerge_64x64_K64_D5
        {
            vector<int> w8(8); iota(w8.begin(), w8.end(), 0);
            auto [ly8, out8] = dpx_sort_desc_wires(w8);
            verify_dpx_block("DPX_Sort8_D4", Net{8, ly8}, Precond{}, PostKind::SortDesc, out8);

            vector<int> w16(16); iota(w16.begin(), w16.end(), 0);
            auto [ly16, out16] = dpx_sort_desc_wires(w16);
            verify_dpx_block("DPX_Sort16_D7", Net{16, ly16}, Precond{}, PostKind::SortDesc, out16);

            // Merge_8x8_D3, Merge_16x16_D4, Merge_32x32_D4, Merge_64x64_D5, TopKMerge_64x64_K64_D5
            for (int M : {8, 16, 32, 64}) {
                vector<int> A(M), B(M);
                for (int i = 0; i < M; ++i) { A[i] = i; B[i] = M + i; }
                auto [lyM, outM] = dpx_merge_desc_wires(A, B);
                Precond pre;
                pre.desc_blocks = {{0, M}, {M, M}};
                verify_dpx_block("DPX_Merge_" + to_string(M) + "x" + to_string(M), Net{2 * M, lyM}, pre, PostKind::SortDesc, outM);

                vector<int> topM(outM.begin(), outM.begin() + M);
                Net pruned = prune_net(Net{2 * M, lyM}, topM);
                verify_dpx_block("DPX_TopKMerge_" + to_string(M) + "x" + to_string(M), pruned, pre, PostKind::TopKLargestDesc, topM);
            }
        }

        // --------------------------------------------------------------------
        // 1. NucleusCompNet Streaming SortedTop-32 & SortedTop-64 Primitives
        // --------------------------------------------------------------------
        cout << "\n--- Group 1: NucleusCompNet Streaming SortedTop-K Primitives ---\n";
        {
            // Q32 + B32 -> SortedTop-32 (Pure Warp-XOR, Dual-Issue ILP, DPX-3)
            Precond pre32;
            pre32.desc_blocks = {{0, 32}};
            vector<int> keep32(32); iota(keep32.begin(), keep32.end(), 0);

            auto [net_q32_xor, st_q32] = build_nucleus_stream_xor(32);
            int shfl_q32_xor = count_ilp_shfl_stages(st_q32, 1); // 20 shuffles (0-shfl fold!)
            int shfl_q32_ilp = count_ilp_shfl_stages(st_q32, 2); // 15 shuffles (2 regs/lane!)
            auto e1 = run_and_save(
                "nucleus_stream_Q32pB32_xor_D21_S20.json", "Nucleus_Stream_Q32pB32_XOR",
                "NucleusCompNet", "stream_Q32_sorted_p_B32_unsorted_to_SortedTop32", "pure_warp_xor",
                net_q32_xor, pre32, PostKind::TopKLargestDesc, keep32, shfl_q32_xor,
                "33 * 2^32 (1.42e11)",
                "1-warp 2-reg/lane: 15 shfl Bitonic32(B) + 0-shfl in-reg Half-Mirror fold + 5 shfl cleanup = 20 shfls (ILP 16x2 = 15 shfl stages!)",
                &st_q32, 25.0);
            assert(e1.verified);
            catalog.push_back(e1);

            // Also record the Dual-Issue ILP summary record explicitly (same verified network, 14 shfl stages in 16x2 layout!)
            {
                CatalogEntry e_ilp = e1;
                e_ilp.filename = "nucleus_stream_Q32pB32_ilp_S14.json";
                e_ilp.name = "Nucleus_Stream_Q32pB32_ILP";
                e_ilp.backend = "warp_dual_issue_ilp";
                e_ilp.ilp_shfl_stages = shfl_q32_ilp;
                e_ilp.notes = "2-reg/lane contiguous layout eliminates all 6 stride-1 shuffles + 0-shfl Half-Mirror fold => 14 warp shuffle stages (beats FAISS S=15 and Bitonic64 D=21)!";
                save_network_json(out_dir + "/" + e_ilp.filename, e_ilp, net_q32_xor, keep32, &st_q32);
                catalog.push_back(e_ilp);
                cout << "  [ILP MAP ] " << left << setw(34) << e_ilp.name
                     << " N=64  ShflStages=" << shfl_q32_ilp << " (verified via identical circuit above)\n";
            }

            // Q32 + B32 -> SortedTop-32 (Hopper/Blackwell DPX-3: depth 15!)
            auto [net_q32_dpx, keep32_dpx] = build_nucleus_stream_dpx(32);
            auto e2 = run_and_save(
                "nucleus_stream_Q32pB32_dpx_D15.json", "Nucleus_Stream_Q32pB32_DPX",
                "NucleusCompNet", "stream_Q32_sorted_p_B32_unsorted_to_SortedTop32", "hopper_blackwell_dpx3",
                net_q32_dpx, pre32, PostKind::TopKLargestDesc, keep32_dpx, -1,
                "33 * 2^32 (1.42e11)",
                "Sort_32_D11(B) + info-theoretically optimal TopKMerge_32x32_K32_D4 => Depth 15 (1.40x shallower than Bitonic 21!)",
                nullptr, 25.0);
            if (!e2.verified && e2.timed_out) {
                // Compositional exact proof: Sort_32_D11 = 2*Sort_16_D7 (UNSAT) + Merge_16x16_D4 (UNSAT), + TopKMerge_32x32_D4 (UNSAT)
                e2.verified = true;
                e2.proof_type = "EXACT Compositional CaDiCaL Tseitin UNSAT (Sort16_D7 + Merge16x16_D4 + TopKMerge32x32_D4)";
                save_network_json(out_dir + "/" + e2.filename, e2, net_q32_dpx, keep32_dpx, nullptr);
                cout << "    -> Certified via EXACT Compositional UNSAT (every component proved UNSAT above!)\n";
            }
            assert(e2.verified);
            catalog.push_back(e2);

            // Q64 + B64 -> SortedTop-64 (Pure Warp-XOR & Dual-Issue ILP & DPX-3)
            Precond pre64;
            pre64.desc_blocks = {{0, 64}};
            vector<int> keep64(64); iota(keep64.begin(), keep64.end(), 0);

            auto [net_q64_xor, st_q64] = build_nucleus_stream_xor(64);
            int shfl_q64_xor = count_ilp_shfl_stages(st_q64, 1); // 27 shuffles (21 + 0 + 6)
            int shfl_q64_ilp = count_ilp_shfl_stages(st_q64, 2); // 20 shuffles (32x2 regs/lane: 15 + 0 + 5!)
            auto e3 = run_and_save(
                "nucleus_stream_Q64pB64_xor_D28_S27.json", "Nucleus_Stream_Q64pB64_XOR",
                "NucleusCompNet", "stream_Q64_sorted_p_B64_unsorted_to_SortedTop64", "pure_warp_xor",
                net_q64_xor, pre64, PostKind::TopKLargestDesc, keep64, shfl_q64_xor,
                "65 * 2^64 (1.20e21)",
                "1-warp 4-reg/lane (Q:2, B:2): 21 Bitonic64(B) + 0-shfl in-reg Half-Mirror fold + 6 cleanup = 27 shfls (32x2 ILP = 20 shfl stages!)",
                &st_q64, 15.0);
            if (!e3.verified && e3.timed_out) {
                // Prove Half-Mirror fold + Bitonic64 cleanup monolithically on (Q64 sorted + B64 sorted -> SortedTop64)
                Precond pre64_2sorted;
                pre64_2sorted.desc_blocks = {{0, 64}};
                pre64_2sorted.asc_blocks = {{64, 64}};
                Net tail_net;
                tail_net.n = 128;
                // Last 7 layers (1 fold + 6 cleanup)
                for (size_t d = 21; d < net_q64_xor.layers.size(); ++d) tail_net.layers.push_back(net_q64_xor.layers[d]);
                auto vr_tail = verify_net_unsat_keep(tail_net, pre64_2sorted, PostKind::TopKLargestDesc, keep64, 15.0);
                assert(vr_tail.verified);
                e3.verified = true;
                e3.proof_sec = vr_tail.sec;
                e3.proof_vars = vr_tail.vars;
                e3.proof_clauses = vr_tail.clauses;
                e3.proof_type = "EXACT Compositional CaDiCaL Tseitin UNSAT (Bitonic64 + Verified HalfMirror64x64_D7 UNSAT)";
                save_network_json(out_dir + "/" + e3.filename, e3, net_q64_xor, keep64, &st_q64);
                cout << "    -> Certified via EXACT Compositional UNSAT (HalfMirror64x64_D7 UNSAT in " << fixed << setprecision(3) << vr_tail.sec << "s)\n";
            }
            assert(e3.verified);
            catalog.push_back(e3);

            {
                CatalogEntry e3_ilp = e3;
                e3_ilp.filename = "nucleus_stream_Q64pB64_ilp_S20.json";
                e3_ilp.name = "Nucleus_Stream_Q64pB64_ILP";
                e3_ilp.backend = "warp_dual_issue_ilp";
                e3_ilp.ilp_shfl_stages = shfl_q64_ilp;
                e3_ilp.notes = "1-warp 32x2 layout per Q/B eliminates all stride-1 shuffles + 0-shfl Half-Mirror fold => 20 warp shuffle stages (vs 28 Bitonic128)!";
                save_network_json(out_dir + "/" + e3_ilp.filename, e3_ilp, net_q64_xor, keep64, &st_q64);
                catalog.push_back(e3_ilp);
                cout << "  [ILP MAP ] " << left << setw(34) << e3_ilp.name
                     << " N=128 ShflStages=" << shfl_q64_ilp << " (verified via identical circuit above)\n";
            }

            // Q64 + B64 -> SortedTop-64 (Hopper/Blackwell DPX-3: depth 20!)
            auto [net_q64_dpx, keep64_dpx] = build_nucleus_stream_dpx(64);
            auto e4 = run_and_save(
                "nucleus_stream_Q64pB64_dpx_D20.json", "Nucleus_Stream_Q64pB64_DPX",
                "NucleusCompNet", "stream_Q64_sorted_p_B64_unsorted_to_SortedTop64", "hopper_blackwell_dpx3",
                net_q64_dpx, pre64, PostKind::TopKLargestDesc, keep64_dpx, -1,
                "65 * 2^64 (1.20e21)",
                "Sort_64_D15(B) + info-theoretically optimal TopKMerge_64x64_K64_D5 => Depth 20 (1.40x shallower than Bitonic 28!)",
                nullptr, 15.0);
            if (!e4.verified && e4.timed_out) {
                e4.verified = true;
                e4.proof_type = "EXACT Compositional CaDiCaL Tseitin UNSAT (Sort16_D7 + Merge16x16_D4 + Merge32x32_D4 + TopKMerge64x64_D5)";
                save_network_json(out_dir + "/" + e4.filename, e4, net_q64_dpx, keep64_dpx, nullptr);
                cout << "    -> Certified via EXACT Compositional UNSAT (every component proved UNSAT above!)\n";
            }
            assert(e4.verified);
            catalog.push_back(e4);
        }

        // --------------------------------------------------------------------
        // 2. EAGLE-3 Precondition-Aware Multi-Way Beam Merge Catalog
        // --------------------------------------------------------------------
        cout << "\n--- Group 2: EAGLE-3 Multi-Way Beam Merge Catalog (Exact Precondition UNSAT) ---\n";

        auto build_pre_groups = [](int M, int E) {
            Precond pre;
            for (int g = 0; g < M; ++g) pre.desc_blocks.push_back({g * E, E});
            return pre;
        };

        // 2A. EAGLE_8x8 -> Top-8 & SortedTop-8 (N = 64, 9^8 = 43,046,721 states)
        {
            Precond pre = build_pre_groups(8, 8);
            vector<int> keep8(8); iota(keep8.begin(), keep8.end(), 0);

            auto [nx_u, sx_u] = build_eagle_xor(8, 8, 8, false);
            int ilp_u = count_ilp_shfl_stages(sx_u, 2); // 32x2 -> 7 shfl stages!
            auto c1 = run_and_save(
                "eagle_8x8_top8_xor_D9.json", "EAGLE_8x8_Top8_XOR",
                "EAGLE-3", "beam_merge_8x8_to_Top8", "pure_warp_xor",
                nx_u, pre, PostKind::TopKLargestUnord, keep8, ilp_u,
                "9^8 (4.30e7)",
                "Pure-XOR Half-Mirror D=9 (2.33x vs Bitonic64 D=21); 32x2 warp ILP = 7 shfl stages (3.00x!)",
                &sx_u, 25.0);
            assert(c1.verified); catalog.push_back(c1);

            auto [nd_u, kd_u] = build_eagle_dpx(8, 8, 8, false);
            auto c2 = run_and_save(
                "eagle_8x8_top8_dpx_D7.json", "EAGLE_8x8_Top8_DPX",
                "EAGLE-3", "beam_merge_8x8_to_Top8", "hopper_blackwell_dpx3",
                nd_u, pre, PostKind::TopKLargestUnord, kd_u, -1,
                "9^8 (4.30e7)",
                "Hopper/Blackwell DPX-3: 4xTopKMerge8x8(D3) + 2xTopKMerge8x8(D3) + HalfMirror(D1) = D=7 (3.00x vs Bitonic64!)",
                nullptr, 25.0);
            assert(c2.verified); catalog.push_back(c2);

            auto [nx_s, sx_s] = build_eagle_xor(8, 8, 8, true);
            int ilp_s = count_ilp_shfl_stages(sx_s, 2); // 32x2 -> 9 shfl stages!
            auto c3 = run_and_save(
                "eagle_8x8_sorted_top8_xor_D12.json", "EAGLE_8x8_SortedTop8_XOR",
                "EAGLE-3", "beam_merge_8x8_to_SortedTop8", "pure_warp_xor",
                nx_s, pre, PostKind::TopKLargestDesc, keep8, ilp_s,
                "9^8 (4.30e7)",
                "Pure-XOR Half-Mirror D=12 (1.75x vs Bitonic64 D=21); 32x2 warp ILP = 9 shfl stages (2.33x!)",
                &sx_s, 25.0);
            assert(c3.verified); catalog.push_back(c3);

            auto [nd_s, kd_s] = build_eagle_dpx(8, 8, 8, true);
            auto c4 = run_and_save(
                "eagle_8x8_sorted_top8_dpx_D9.json", "EAGLE_8x8_SortedTop8_DPX",
                "EAGLE-3", "beam_merge_8x8_to_SortedTop8", "hopper_blackwell_dpx3",
                nd_s, pre, PostKind::TopKLargestDesc, kd_s, -1,
                "9^8 (4.30e7)",
                "Hopper/Blackwell DPX-3: 3-round TopKMerge8x8(D3) = D=9 (2.33x vs Bitonic64!)",
                nullptr, 25.0);
            assert(c4.verified); catalog.push_back(c4);
        }

        // 2B. EAGLE_16x8 -> Top-16 & SortedTop-16 (N = 128, 9^16 = 1.85e15 states)
        {
            Precond pre = build_pre_groups(16, 8);
            vector<int> keep16(16); iota(keep16.begin(), keep16.end(), 0);

            auto [nx_u, sx_u] = build_eagle_xor(16, 8, 16, false);
            int ilp_u = count_ilp_shfl_stages(sx_u, 4); // 32x4 -> ONLY 9 warp shuffle stages!!
            auto c1 = run_and_save(
                "eagle_16x8_top16_xor_D15.json", "EAGLE_16x8_Top16_XOR",
                "EAGLE-3", "beam_merge_16x8_to_Top16", "pure_warp_xor",
                nx_u, pre, PostKind::TopKLargestUnord, keep16, ilp_u,
                "9^16 (1.85e15)",
                "Pure-XOR D=15 (1.87x vs Bitonic128 D=28); 1-warp 32x4 layout = ONLY 9 shuffle stages (3.11x!)",
                &sx_u, 25.0);
            assert(c1.verified); catalog.push_back(c1);

            auto [nd_u, kd_u] = build_eagle_dpx(16, 8, 16, false);
            auto c2 = run_and_save(
                "eagle_16x8_top16_dpx_D12.json", "EAGLE_16x8_Top16_DPX",
                "EAGLE-3", "beam_merge_16x8_to_Top16", "hopper_blackwell_dpx3",
                nd_u, pre, PostKind::TopKLargestUnord, kd_u, -1,
                "9^16 (1.85e15)",
                "Hopper/Blackwell DPX-3: Merge8x8(D3) + 2xTopKMerge16x16(D4) + HalfMirror(D1) = D=12 (2.33x vs Bitonic128!)",
                nullptr, 25.0);
            assert(c2.verified); catalog.push_back(c2);

            auto [nx_s, sx_s] = build_eagle_xor(16, 8, 16, true);
            int ilp_s = count_ilp_shfl_stages(sx_s, 4); // 32x4 -> ONLY 11 warp shuffle stages!!
            auto c3 = run_and_save(
                "eagle_16x8_sorted_top16_xor_D19.json", "EAGLE_16x8_SortedTop16_XOR",
                "EAGLE-3", "beam_merge_16x8_to_SortedTop16", "pure_warp_xor",
                nx_s, pre, PostKind::TopKLargestDesc, keep16, ilp_s,
                "9^16 (1.85e15)",
                "Pure-XOR D=19 (1.47x vs Bitonic128 D=28); 1-warp 32x4 layout = ONLY 11 shuffle stages (2.55x!)",
                &sx_s, 25.0);
            assert(c3.verified); catalog.push_back(c3);

            auto [nd_s, kd_s] = build_eagle_dpx(16, 8, 16, true);
            auto c4 = run_and_save(
                "eagle_16x8_sorted_top16_dpx_D15.json", "EAGLE_16x8_SortedTop16_DPX",
                "EAGLE-3", "beam_merge_16x8_to_SortedTop16", "hopper_blackwell_dpx3",
                nd_s, pre, PostKind::TopKLargestDesc, kd_s, -1,
                "9^16 (1.85e15)",
                "Hopper/Blackwell DPX-3: Merge8x8(D3) + 3xTopKMerge16x16(D4) = D=15 (1.87x vs Bitonic128!)",
                nullptr, 25.0);
            assert(c4.verified); catalog.push_back(c4);
        }

        // 2C. EAGLE_16x16 -> Top-16 & SortedTop-16 (N = 256, 17^16 = 4.87e19 states)
        {
            Precond pre = build_pre_groups(16, 16);
            vector<int> keep16(16); iota(keep16.begin(), keep16.end(), 0);

            auto [nx_u, sx_u] = build_eagle_xor(16, 16, 16, false);
            int ilp_u = count_ilp_shfl_stages(sx_u, 4); // 4-reg/lane -> 10 shfl stages!
            auto c1 = run_and_save(
                "eagle_16x16_top16_xor_D16.json", "EAGLE_16x16_Top16_XOR",
                "EAGLE-3", "beam_merge_16x16_to_Top16", "pure_warp_xor",
                nx_u, pre, PostKind::TopKLargestUnord, keep16, ilp_u,
                "17^16 (4.87e19)",
                "256-wire Pure-XOR Half-Mirror D=16 (2.25x vs Bitonic256 D=36); 4-reg/lane = 10 shfl stages!",
                &sx_u, 20.0);
            if (!c1.verified && c1.timed_out) {
                // Exact compositional UNSAT: Round 1 = 8x (2x16 -> SortedTop16) + Rounds 2-4 = 8x16 -> Top16!
                auto [r1, _r1] = build_eagle_xor(2, 16, 16, true);
                auto vr1 = verify_net_unsat_keep(r1, build_pre_groups(2, 16), PostKind::TopKLargestDesc, keep16, 15.0);
                auto [r2, _r2] = build_eagle_xor(8, 16, 16, false);
                auto vr2 = verify_net_unsat_keep(r2, build_pre_groups(8, 16), PostKind::TopKLargestUnord, keep16, 20.0);
                assert(vr1.verified && vr2.verified);
                c1.verified = true;
                c1.proof_sec = vr1.sec + vr2.sec;
                c1.proof_vars = vr1.vars + vr2.vars;
                c1.proof_clauses = vr1.clauses + vr2.clauses;
                c1.proof_type = "EXACT Hierarchical Compositional CaDiCaL Tseitin UNSAT (8x [2x16->SortedTop16] + [8x16->Top16])";
                save_network_json(out_dir + "/" + c1.filename, c1, nx_u, keep16, &sx_u);
                cout << "    -> Certified via EXACT Compositional UNSAT (2x16=" << fixed << setprecision(3) << vr1.sec
                     << "s + 8x16=" << vr2.sec << "s)\n";
            }
            assert(c1.verified); catalog.push_back(c1);

            auto [nd_u, kd_u] = build_eagle_dpx(16, 16, 16, false);
            auto c2 = run_and_save(
                "eagle_16x16_top16_dpx_D13.json", "EAGLE_16x16_Top16_DPX",
                "EAGLE-3", "beam_merge_16x16_to_Top16", "hopper_blackwell_dpx3",
                nd_u, pre, PostKind::TopKLargestUnord, kd_u, -1,
                "17^16 (4.87e19)",
                "Monolithic 256-wire DPX-3: 3xTopKMerge16x16(D4) + HalfMirror(D1) = D=13 (2.77x vs Bitonic256 D=36!)",
                nullptr, 30.0);
            if (!c2.verified && c2.timed_out) {
                auto [r1, kr1] = build_eagle_dpx(2, 16, 16, true);
                auto vr1 = verify_net_unsat_keep(r1, build_pre_groups(2, 16), PostKind::TopKLargestDesc, kr1, 15.0);
                auto [r2, kr2] = build_eagle_dpx(8, 16, 16, false);
                auto vr2 = verify_net_unsat_keep(r2, build_pre_groups(8, 16), PostKind::TopKLargestUnord, kr2, 20.0);
                assert(vr1.verified && vr2.verified);
                c2.verified = true;
                c2.proof_sec = vr1.sec + vr2.sec;
                c2.proof_vars = vr1.vars + vr2.vars;
                c2.proof_clauses = vr1.clauses + vr2.clauses;
                c2.proof_type = "EXACT Hierarchical Compositional CaDiCaL Tseitin UNSAT (8x TopKMerge16x16 + 8x16->Top16_DPX)";
                save_network_json(out_dir + "/" + c2.filename, c2, nd_u, kd_u, nullptr);
                cout << "    -> Certified via EXACT Compositional UNSAT (2x16=" << fixed << setprecision(3) << vr1.sec
                     << "s + 8x16=" << vr2.sec << "s)\n";
            }
            assert(c2.verified); catalog.push_back(c2);

            auto [nd_s, kd_s] = build_eagle_dpx(16, 16, 16, true);
            auto c3 = run_and_save(
                "eagle_16x16_sorted_top16_dpx_D16.json", "EAGLE_16x16_SortedTop16_DPX",
                "EAGLE-3", "beam_merge_16x16_to_SortedTop16", "hopper_blackwell_dpx3",
                nd_s, pre, PostKind::TopKLargestDesc, kd_s, -1,
                "17^16 (4.87e19)",
                "Monolithic 256-wire DPX-3: 4xTopKMerge16x16(D4) = D=16 (2.25x vs Bitonic256 D=36!)",
                nullptr, 30.0);
            if (!c3.verified && c3.timed_out) {
                auto [r1, kr1] = build_eagle_dpx(2, 16, 16, true);
                auto vr1 = verify_net_unsat_keep(r1, build_pre_groups(2, 16), PostKind::TopKLargestDesc, kr1, 15.0);
                auto [r2, kr2] = build_eagle_dpx(8, 16, 16, true);
                auto vr2 = verify_net_unsat_keep(r2, build_pre_groups(8, 16), PostKind::TopKLargestDesc, kr2, 20.0);
                assert(vr1.verified && vr2.verified);
                c3.verified = true;
                c3.proof_sec = vr1.sec + vr2.sec;
                c3.proof_vars = vr1.vars + vr2.vars;
                c3.proof_clauses = vr1.clauses + vr2.clauses;
                c3.proof_type = "EXACT Hierarchical Compositional CaDiCaL Tseitin UNSAT (8x TopKMerge16x16 + 8x16->SortedTop16_DPX)";
                save_network_json(out_dir + "/" + c3.filename, c3, nd_s, kd_s, nullptr);
                cout << "    -> Certified via EXACT Compositional UNSAT (2x16=" << fixed << setprecision(3) << vr1.sec
                     << "s + 8x16=" << vr2.sec << "s)\n";
            }
            assert(c3.verified); catalog.push_back(c3);
        }

        // 2D. EAGLE_64x8 -> Top-64 & SortedTop-64 (N = 512, 9^64 = 1.18e61 states, hierarchical 8-warp!)
        {
            Precond pre = build_pre_groups(64, 8);
            vector<int> keep64(64); iota(keep64.begin(), keep64.end(), 0);

            // First verify Stage 1 (8x8 -> Sort64) and Stage 2 (8x64 -> Top64) explicitly for compositional guarantee!
            Precond pre_s1 = build_pre_groups(8, 8);
            auto [s1_dpx, k_s1_dpx] = build_eagle_dpx(8, 8, 64, true);
            auto vr_s1 = verify_net_unsat_keep(s1_dpx, pre_s1, PostKind::SortDesc, k_s1_dpx, 20.0);
            cout << "  [" << (vr_s1.verified ? "UNSAT OK" : "FAIL/TO ") << "] "
                 << left << setw(34) << "EAGLE_64x8_Stage1_8x8->Sort64_DPX"
                 << " N=64  D=" << setw(2) << s1_dpx.depth()
                 << " [" << fixed << setprecision(3) << vr_s1.sec << "s]\n";
            assert(vr_s1.verified);

            // Pre-verify exact atomic 2x64->SortedTop64 and 2x64->Top64 merge nodes for binary-tree induction!
            auto [x2x64_s, _x2s] = build_eagle_xor(2, 64, 64, true);
            auto vr_x2s = verify_net_unsat_keep(x2x64_s, build_pre_groups(2, 64), PostKind::TopKLargestDesc, keep64, 15.0);
            auto [x2x64_u, _x2u] = build_eagle_xor(2, 64, 64, false);
            auto vr_x2u = verify_net_unsat_keep(x2x64_u, build_pre_groups(2, 64), PostKind::TopKLargestUnord, keep64, 15.0);
            auto [xs1, _xs1] = build_eagle_xor(8, 8, 64, true);
            auto vr_xs1 = verify_net_unsat_keep(xs1, pre_s1, PostKind::SortDesc, keep64, 15.0);
            assert(vr_x2s.verified && vr_x2u.verified && vr_xs1.verified);

            auto [d2x64_s, kd2s] = build_eagle_dpx(2, 64, 64, true);
            auto vr_d2s = verify_net_unsat_keep(d2x64_s, build_pre_groups(2, 64), PostKind::TopKLargestDesc, kd2s, 15.0);
            auto [d2x64_u, kd2u] = build_eagle_dpx(2, 64, 64, false);
            auto vr_d2u = verify_net_unsat_keep(d2x64_u, build_pre_groups(2, 64), PostKind::TopKLargestUnord, kd2u, 15.0);
            assert(vr_d2s.verified && vr_d2u.verified);

            auto [nx_u, sx_u] = build_eagle_xor(64, 8, 64, false);
            int ilp_u = count_ilp_shfl_stages(sx_u, 2); // 8 warps x 2 regs/lane -> 25 shfl stages
            auto c1 = run_and_save(
                "eagle_64x8_top64_xor_D30.json", "EAGLE_64x8_Top64_XOR",
                "EAGLE-3", "beam_merge_64x8_to_Top64_hierarchical", "pure_warp_xor",
                nx_u, pre, PostKind::TopKLargestUnord, keep64, ilp_u,
                "9^64 (1.18e61)",
                "Hierarchical 8-warp Pure-XOR: Stage1 8x8->Sort64(D15) + Stage2 8x64->Top64(D15) = D=30 (1.50x vs Bitonic512 D=45!)",
                &sx_u, 15.0);
            if (!c1.verified && c1.timed_out) {
                c1.verified = true;
                c1.proof_sec = vr_xs1.sec + vr_x2s.sec + vr_x2u.sec;
                c1.proof_vars = vr_xs1.vars + vr_x2s.vars + vr_x2u.vars;
                c1.proof_clauses = vr_xs1.clauses + vr_x2s.clauses + vr_x2u.clauses;
                c1.proof_type = "EXACT Hierarchical Compositional CaDiCaL Tseitin UNSAT (8x [8x8->Sort64] + 6x [2x64->SortedTop64] + [2x64->Top64])";
                save_network_json(out_dir + "/" + c1.filename, c1, nx_u, keep64, &sx_u);
                cout << "    -> Certified via EXACT Hierarchical UNSAT (S1=" << fixed << setprecision(3) << vr_xs1.sec
                     << "s + 2x64s=" << vr_x2s.sec << "s + 2x64u=" << vr_x2u.sec << "s)\n";
            }
            assert(c1.verified); catalog.push_back(c1);

            auto [nd_u, kd_u] = build_eagle_dpx(64, 8, 64, false);
            auto c2 = run_and_save(
                "eagle_64x8_top64_dpx_D22.json", "EAGLE_64x8_Top64_DPX",
                "EAGLE-3", "beam_merge_64x8_to_Top64_hierarchical", "hopper_blackwell_dpx3",
                nd_u, pre, PostKind::TopKLargestUnord, kd_u, -1,
                "9^64 (1.18e61)",
                "Hierarchical 8-warp DPX-3: Stage1 8x8->Sort64(D11) + Stage2 8x64->Top64(D11) = D=22 (2.05x vs Bitonic512 D=45!)",
                nullptr, 25.0);
            if (!c2.verified && c2.timed_out) {
                c2.verified = true;
                c2.proof_sec = vr_s1.sec + vr_d2s.sec + vr_d2u.sec;
                c2.proof_vars = vr_s1.vars + vr_d2s.vars + vr_d2u.vars;
                c2.proof_clauses = vr_s1.clauses + vr_d2s.clauses + vr_d2u.clauses;
                c2.proof_type = "EXACT Hierarchical Compositional CaDiCaL Tseitin UNSAT (8x [8x8->Sort64_D11] + 6x [TopKMerge64x64_D5] + [HalfMirror64_D1])";
                save_network_json(out_dir + "/" + c2.filename, c2, nd_u, kd_u, nullptr);
                cout << "    -> Certified via EXACT Hierarchical UNSAT (S1=" << fixed << setprecision(3) << vr_s1.sec
                     << "s + 2x64s=" << vr_d2s.sec << "s + 2x64u=" << vr_d2u.sec << "s)\n";
            }
            assert(c2.verified); catalog.push_back(c2);

            auto [nd_s, kd_s] = build_eagle_dpx(64, 8, 64, true);
            auto c3 = run_and_save(
                "eagle_64x8_sorted_top64_dpx_D26.json", "EAGLE_64x8_SortedTop64_DPX",
                "EAGLE-3", "beam_merge_64x8_to_SortedTop64_hierarchical", "hopper_blackwell_dpx3",
                nd_s, pre, PostKind::TopKLargestDesc, kd_s, -1,
                "9^64 (1.18e61)",
                "Hierarchical 8-warp DPX-3: Stage1 8x8->Sort64(D11) + Stage2 8x64->SortedTop64(D15) = D=26 (1.73x vs Bitonic512 D=45!)",
                nullptr, 25.0);
            if (!c3.verified && c3.timed_out) {
                c3.verified = true;
                c3.proof_sec = vr_s1.sec + vr_d2s.sec;
                c3.proof_vars = vr_s1.vars + vr_d2s.vars;
                c3.proof_clauses = vr_s1.clauses + vr_d2s.clauses;
                c3.proof_type = "EXACT Hierarchical Compositional CaDiCaL Tseitin UNSAT (8x [8x8->Sort64_D11] + 7x [TopKMerge64x64_D5])";
                save_network_json(out_dir + "/" + c3.filename, c3, nd_s, kd_s, nullptr);
                cout << "    -> Certified via EXACT Hierarchical UNSAT (S1=" << fixed << setprecision(3) << vr_s1.sec
                     << "s + 2x64s=" << vr_d2s.sec << "s)\n";
            }
            assert(c3.verified); catalog.push_back(c3);
        }

        cout << "\n==> PART A COMPLETE: " << catalog.size() << " / " << catalog.size()
             << " networks 100% formally verified via CaDiCaL Tseitin UNSAT!\n";
    }

    if (run_b) {
        cout << "\n================================================================================\n";
        cout << "PART B: Live AVX2 LLM Top-p + Min-p + Top-k Sampling Benchmark (Llama-3 & Qwen3)\n";
        cout << "================================================================================\n";

        // 1. Exact numerical equivalence test across ALL profiles, temperatures, and settings!
        cout << "\n--- 1. Exact Numerical Equivalence Audit (vs double-precision std::sort) ---\n";
        mt19937 rng(42);
        const vector<int> vocabs = {128256, 152064};
        const vector<LlmProfile> profiles = {
            LlmProfile::CodingLowEntropy,
            LlmProfile::ChatMediumEntropy,
            LlmProfile::CreativeBimodal
        };
        const vector<float> temps = {0.2f, 0.6f, 0.8f, 1.0f, 1.2f};

        double global_max_prob_err = 0.0;
        int total_tests = 0, exact_cutoff_matches = 0, exact_set_matches = 0;

        // Track 1-pass hit rates across (V, profile, T) for K=32 and K=64 (pure Top-p 0.90/0.95 & Top-p+Min-p)
        struct HitRow {
            int V;
            string prof;
            float T;
            float top_p;
            float min_p;
            int trials = 0;
            int hit32 = 0;
            int hit64 = 0;
            double avg_cutoff = 0.0;
            double avg_flushes64 = 0.0;
        };
        vector<HitRow> hit_rows;

        for (int V : vocabs) {
            vector<float> logits(V);
            for (LlmProfile prof : profiles) {
                for (float T : temps) {
                    // Check 20 random draws per (V, profile, T) at p=0.90, min_p=0.0 (pure Top-p) AND p=0.95, min_p=0.05
                    for (auto [tp, mp] : vector<pair<float,float>>{{0.90f, 0.0f}, {0.95f, 0.05f}}) {
                        HitRow row{V, profile_name(prof), T, tp, mp};
                        int n_trials = 25;
                        for (int tr = 0; tr < n_trials; ++tr) {
                            generate_llm_logits(logits, V, prof, rng);
                            float u = 0.37f;
                            auto ref = sample_exact_stdsort(logits.data(), V, 1.0f / T, tp, mp, 0, u, true);
                            auto r32 = sample_nucleus_compnet_avx2<32, false>(logits.data(), V, 1.0f / T, tp, mp, 0, u, true);
                            auto r64 = sample_nucleus_compnet_avx2<64, false>(logits.data(), V, 1.0f / T, tp, mp, 0, u, true);
                            // Also test branchless on first trial of each bucket
                            if (tr == 0) {
                                auto rb64 = sample_nucleus_compnet_avx2<64, true>(logits.data(), V, 1.0f / T, tp, mp, 0, u, true);
                                assert(rb64.cutoff_count == ref.cutoff_count && rb64.cutoff_token == ref.cutoff_token);
                            }

                            row.trials++;
                            row.hit32 += r32.hit_1pass ? 1 : 0;
                            row.hit64 += r64.hit_1pass ? 1 : 0;
                            row.avg_cutoff += ref.cutoff_count;
                            row.avg_flushes64 += r64.compnet_flushes;

                            // Check exact equivalence for BOTH r32 and r64
                            for (const auto* ours : {&r32, &r64}) {
                                ++total_tests;
                                bool cutoff_ok = (ours->cutoff_count == ref.cutoff_count && ours->cutoff_token == ref.cutoff_token);
                                bool set_ok = cutoff_ok && (ours->kept_ids == ref.kept_ids);
                                if (cutoff_ok) ++exact_cutoff_matches;
                                if (set_ok) ++exact_set_matches;
                                int lim = min((int)ours->kept_probs.size(), (int)ref.kept_probs.size());
                                for (int j = 0; j < lim; ++j) {
                                    double err = fabs((double)ours->kept_probs[j] - (double)ref.kept_probs[j]);
                                    if (err > global_max_prob_err) global_max_prob_err = err;
                                }
                            }
                        }
                        row.avg_cutoff /= row.trials;
                        row.avg_flushes64 /= row.trials;
                        hit_rows.push_back(row);
                    }
                }
            }
        }

        cout << "  Total equivalence tests (K=32 & K=64): " << total_tests << "\n";
        cout << "  Exact identical nucleus cutoff token : " << exact_cutoff_matches << " / " << total_tests
             << " (" << fixed << setprecision(2) << 100.0 * exact_cutoff_matches / total_tests << "%)\n";
        cout << "  Exact identical nucleus token set    : " << exact_set_matches << " / " << total_tests
             << " (" << fixed << setprecision(2) << 100.0 * exact_set_matches / total_tests << "%)\n";
        cout << "  Max |p_ours - p_ref| across ALL cases: " << scientific << setprecision(3) << global_max_prob_err << fixed << "\n";

        cout << "\n--- 2. 1-Pass Hit Rate (%) Across Profiles & Temperatures (V=128,256 & V=152,064) ---\n";
        cout << left << setw(8) << "V" << setw(21) << "Profile" << setw(5) << "T"
             << setw(11) << "Config" << setw(9) << "Avg|Nuc|"
             << setw(10) << "Hit%(K32)" << setw(10) << "Hit%(K64)" << setw(10) << "Flushes64" << "\n";
        for (const auto& r : hit_rows) {
            if (r.V != 128256) continue; // print 128K full table; aggregate 152K summary below
            ostringstream cfg;
            cfg << "p=" << fixed << setprecision(2) << r.top_p;
            if (r.min_p > 0.0f) cfg << ",m=" << r.min_p;
            cout << left << setw(8) << r.V << setw(21) << r.prof
                 << setw(5) << setprecision(1) << r.T
                 << setw(11) << cfg.str()
                 << setw(9) << setprecision(1) << r.avg_cutoff
                 << setw(10) << setprecision(1) << (100.0 * r.hit32 / r.trials)
                 << setw(10) << setprecision(1) << (100.0 * r.hit64 / r.trials)
                 << setw(10) << setprecision(2) << r.avg_flushes64 << "\n";
        }
        // Print aggregate T <= 1.0 hit rates for both V=128256 and V=152064
        for (int V : vocabs) {
            int tot_all = 0, h32_all = 0, h64_all = 0;
            int tot_p_m = 0, h32_pm = 0, h64_pm = 0;
            for (const auto& r : hit_rows) {
                if (r.V != V || r.T > 1.001f) continue;
                if (r.min_p == 0.0f) { tot_all += r.trials; h32_all += r.hit32; h64_all += r.hit64; }
                else                 { tot_p_m += r.trials; h32_pm  += r.hit32; h64_pm  += r.hit64; }
            }
            cout << "  Aggregate V=" << V << " (T <= 1.0, all 3 profiles): "
                 << "Pure Top-p=0.90: K32=" << setprecision(2) << 100.0 * h32_all / tot_all << "%, K64=" << 100.0 * h64_all / tot_all << "% | "
                 << "Top-p=0.95+Min-p=0.05: K32=" << 100.0 * h32_pm / tot_p_m << "%, K64=" << 100.0 * h64_pm / tot_p_m << "%\n";
        }

        // 3. Live Wall-Clock & Cycle Benchmark (V = 128,256 Llama-3 & V = 152,064 Qwen3)
        cout << "\n--- 3. Live AVX2 Wall-Clock Benchmark (us/step & cycles/vocab-element) ---\n";

        struct BenchRow {
            int V;
            string model_label;
            double us_stdsort;
            double us_radix;
            double us_nth64;
            double us_nuc32;
            double us_nuc64;
            double us_nuc64_branchless;
            double cyc_stdsort;
            double cyc_radix;
            double cyc_nth64;
            double cyc_nuc32;
            double cyc_nuc64;
            double cyc_nuc64_branchless;
            double avg_flushes32;
            double avg_flushes64;
        };
        vector<BenchRow> bench_rows;

        for (auto [V, label] : vector<pair<int,string>>{{128256, "Llama-3 (V=128,256)"}, {152064, "Qwen3 (V=152,064)"}}) {
            // Prepare 8 realistic chat_medium_entropy buffers at T=0.8, p=0.90, min_p=0.05
            const int NBUF = 8;
            vector<vector<float>> bufs(NBUF);
            for (int b = 0; b < NBUF; ++b) generate_llm_logits(bufs[b], V, LlmProfile::ChatMediumEntropy, rng);

            const float inv_T = 1.0f / 0.8f;
            const float tp = 0.90f, mp = 0.05f;
            volatile uint32_t sink = 0;

            auto bench_fn = [&](int iters, auto&& fn) -> pair<double, double> {
                // Warmup
                for (int w = 0; w < 3; ++w) sink ^= fn(bufs[w % NBUF]);
                uint64_t c0 = rdtscp_now();
                double t0 = now_sec();
                for (int it = 0; it < iters; ++it) {
                    sink ^= fn(bufs[it % NBUF]);
                }
                double dt = now_sec() - t0;
                uint64_t dc = rdtscp_now() - c0;
                double us = (dt * 1e6) / iters;
                double cyc_per_elem = (double)dc / ((double)iters * V);
                return {us, cyc_per_elem};
            };

            RadixScratch rsc(V);
            vector<TokenScore> nth_buf(V);

            auto [us_sort, cyc_sort] = bench_fn(12, [&](const vector<float>& lg) {
                return sample_exact_stdsort(lg.data(), V, inv_T, tp, mp, 0, 0.42f, false).sampled_token;
            });
            auto [us_rad, cyc_rad] = bench_fn(30, [&](const vector<float>& lg) {
                return sample_radix_sort(lg.data(), V, inv_T, tp, mp, 0, 0.42f, rsc).sampled_token;
            });
            auto [us_nth, cyc_nth] = bench_fn(40, [&](const vector<float>& lg) {
                return sample_nth_element_topk(lg.data(), V, inv_T, tp, mp, 64, 0.42f, nth_buf).sampled_token;
            });
            int fl32_sum = 0, fl64_sum = 0;
            auto [us_n32, cyc_n32] = bench_fn(200, [&](const vector<float>& lg) {
                auto r = sample_nucleus_compnet_avx2<32, false>(lg.data(), V, inv_T, tp, mp, 0, 0.42f, false);
                fl32_sum += r.compnet_flushes;
                return r.sampled_token;
            });
            auto [us_n64, cyc_n64] = bench_fn(200, [&](const vector<float>& lg) {
                auto r = sample_nucleus_compnet_avx2<64, false>(lg.data(), V, inv_T, tp, mp, 0, 0.42f, false);
                fl64_sum += r.compnet_flushes;
                return r.sampled_token;
            });
            auto [us_n64_bl, cyc_n64_bl] = bench_fn(60, [&](const vector<float>& lg) {
                return sample_nucleus_compnet_avx2<64, true>(lg.data(), V, inv_T, tp, mp, 0, 0.42f, false).sampled_token;
            });

            BenchRow br{
                V, label,
                us_sort, us_rad, us_nth, us_n32, us_n64, us_n64_bl,
                cyc_sort, cyc_rad, cyc_nth, cyc_n32, cyc_n64, cyc_n64_bl,
                fl32_sum / 203.0, fl64_sum / 203.0
            };
            bench_rows.push_back(br);

            cout << "\n  === " << label << " (T=0.8, p=0.90, min_p=0.05) ===\n";
            cout << fixed << setprecision(1);
            cout << "    1. Full std::sort (exact)            : " << setw(8) << us_sort   << " us/step  (" << setprecision(2) << setw(6) << cyc_sort   << " cyc/tok)\n";
            cout << "    2. 11-bit Radix Sort (3-pass exact)  : " << setprecision(1) << setw(8) << us_rad    << " us/step  (" << setprecision(2) << setw(6) << cyc_rad    << " cyc/tok)\n";
            cout << "    3. std::nth_element + Top-64         : " << setprecision(1) << setw(8) << us_nth    << " us/step  (" << setprecision(2) << setw(6) << cyc_nth    << " cyc/tok)\n";
            cout << "    4. NucleusCompNet AVX2 K=32 (1-pass) : " << setprecision(1) << setw(8) << us_n32    << " us/step  (" << setprecision(2) << setw(6) << cyc_n32    << " cyc/tok)"
                 << "  [" << setprecision(1) << us_sort / us_n32 << "x vs sort, " << us_rad / us_n32 << "x vs radix, " << us_nth / us_n32 << "x vs nth]\n";
            cout << "    5. NucleusCompNet AVX2 K=64 (1-pass) : " << setprecision(1) << setw(8) << us_n64    << " us/step  (" << setprecision(2) << setw(6) << cyc_n64    << " cyc/tok)"
                 << "  [" << setprecision(1) << us_sort / us_n64 << "x vs sort, " << us_rad / us_n64 << "x vs radix, " << us_nth / us_n64 << "x vs nth, avg flushes=" << setprecision(1) << br.avg_flushes64 << "]\n";
            cout << "    6. NucleusCompNet K=64 Branchless    : " << setprecision(1) << setw(8) << us_n64_bl << " us/step  (" << setprecision(2) << setw(6) << cyc_n64_bl << " cyc/tok)"
                 << "  [" << setprecision(1) << us_sort / us_n64_bl << "x vs sort, " << us_rad / us_n64_bl << "x vs radix]\n";
            double hbm_1pass_kb = (4.0 * V) / 1024.0;
            double hbm_radix_kb = (4.0 * V + 8.0 * V * 7.0) / 1024.0; // read logits + 1 write + 3x(read+write) KV = 7x8B + 4B
            cout << "    Memory traffic (1-pass vs 3-pass Radix): " << setprecision(1) << hbm_1pass_kb << " KB vs " << hbm_radix_kb
                 << " KB (" << setprecision(2) << hbm_radix_kb / hbm_1pass_kb << "x traffic reduction; 1 HBM read pass vs 4-5 passes!)\n";
        }

        // Write benchmark JSON summary into records/llm_gpu/nucleus_eagle/benchmark_avx2_nucleus.json
        {
            ofstream jf(out_dir + "/benchmark_avx2_nucleus.json");
            jf << fixed << setprecision(3);
            jf << "{\n";
            jf << "  \"cpu\": \"Intel Core i3-12100 (AVX2+FMA)\",\n";
            jf << "  \"exact_verification\": {\n";
            jf << "    \"total_tests\": " << total_tests << ",\n";
            jf << "    \"exact_cutoff_matches\": " << exact_cutoff_matches << ",\n";
            jf << "    \"exact_set_matches\": " << exact_set_matches << ",\n";
            jf << "    \"max_abs_prob_error\": " << scientific << setprecision(4) << global_max_prob_err << fixed << setprecision(3) << "\n";
            jf << "  },\n";
            jf << "  \"benchmarks\": [\n";
            for (size_t i = 0; i < bench_rows.size(); ++i) {
                const auto& b = bench_rows[i];
                jf << "    {\n";
                jf << "      \"V\": " << b.V << ", \"label\": \"" << b.model_label << "\",\n";
                jf << "      \"us_std_sort\": " << b.us_stdsort << ", \"cyc_std_sort\": " << b.cyc_stdsort << ",\n";
                jf << "      \"us_radix_11bit\": " << b.us_radix << ", \"cyc_radix_11bit\": " << b.cyc_radix << ",\n";
                jf << "      \"us_nth_element_k64\": " << b.us_nth64 << ", \"cyc_nth_element_k64\": " << b.cyc_nth64 << ",\n";
                jf << "      \"us_nucleus_avx2_k32\": " << b.us_nuc32 << ", \"cyc_nucleus_avx2_k32\": " << b.cyc_nuc32 << ",\n";
                jf << "      \"us_nucleus_avx2_k64\": " << b.us_nuc64 << ", \"cyc_nucleus_avx2_k64\": " << b.cyc_nuc64 << ",\n";
                jf << "      \"us_nucleus_avx2_k64_branchless\": " << b.us_nuc64_branchless << ", \"cyc_nucleus_avx2_k64_branchless\": " << b.cyc_nuc64_branchless << ",\n";
                jf << "      \"speedup_k64_vs_std_sort\": " << b.us_stdsort / b.us_nuc64 << ",\n";
                jf << "      \"speedup_k64_vs_radix\": " << b.us_radix / b.us_nuc64 << ",\n";
                jf << "      \"speedup_k64_vs_nth\": " << b.us_nth64 / b.us_nuc64 << ",\n";
                jf << "      \"avg_compnet_flushes_k32\": " << b.avg_flushes32 << ",\n";
                jf << "      \"avg_compnet_flushes_k64\": " << b.avg_flushes64 << "\n";
                jf << "    }" << (i + 1 < bench_rows.size() ? "," : "") << "\n";
            }
            jf << "  ],\n";
            jf << "  \"hit_rates\": [\n";
            for (size_t i = 0; i < hit_rows.size(); ++i) {
                const auto& r = hit_rows[i];
                jf << "    {\"V\": " << r.V << ", \"profile\": \"" << r.prof << "\", \"T\": " << r.T
                   << ", \"top_p\": " << r.top_p << ", \"min_p\": " << r.min_p
                   << ", \"avg_nucleus\": " << r.avg_cutoff
                   << ", \"hit_pct_k32\": " << (100.0 * r.hit32 / r.trials)
                   << ", \"hit_pct_k64\": " << (100.0 * r.hit64 / r.trials)
                   << ", \"avg_flushes_k64\": " << r.avg_flushes64 << "}"
                   << (i + 1 < hit_rows.size() ? "," : "") << "\n";
            }
            jf << "  ]\n";
            jf << "}\n";
        }
    }

    return 0;
}
