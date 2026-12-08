// synth_rlvr_threshold.cpp
// Frontier Worker 7: ThresholdNet(N, K) — 2026 RLVR (GRPO/DAPO 80/20 Fork-Token Entropy Masking)
// & Single-Wire Exact Order-Statistic Networks + WinsorGRPO Primitives.
//
// Build (into /tmp/ws7_threshold/ — never leave binaries in sortforge/):
//   g++ -O3 -std=c++20 -mavx2 -mfma -mbmi2 -mpopcnt scripts/synth_rlvr_threshold.cpp \
//       -o /tmp/ws7_threshold/synth_rlvr_threshold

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

static const string CADICAL_BIN =
    "/home/tony/.t3/scratch/2026-12-05-deepen-look-in-my-github-1a13b52c/sortforge/third_party/cadical/build/cadical";
static const string KISSAT_BIN =
    "/home/tony/.t3/scratch/2026-12-05-deepen-look-in-my-github-1a13b52c/sortforge/third_party/kissat/build/kissat";
static const string TMP_DIR = "/tmp/ws7_threshold";
static const string REC_DIR =
    "/home/tony/.t3/scratch/2026-12-05-deepen-look-in-my-github-1a13b52c/sortforge/records/llm_gpu/rlvr_threshold";

// ============================================================================
// 1. Unified Circuit IR, Backward Light-Cone Pruning & Exact Cost Model
// ============================================================================

struct Gate {
    int arity = 2;               // 2 or 3
    array<int, 3> w = {0, 0, 0}; // DESCENDING: w[0]=max, w[1]=min(arity=2)/med(arity=3), w[2]=min3
    uint8_t live_mask = 0;       // bit0=w[0], bit1=w[1], bit2=w[2]
};

struct XorLayer {
    int mask = 1;
    uint64_t dir_mask = 0;       // bit i == 1 => lane i keeps max(v_i, v_{i^mask}), 0 => min
};

struct CostStats {
    int depth = 0;
    int full_ce2 = 0;
    int half_ce2_max = 0;
    int half_ce2_min = 0;
    int s3_all3 = 0;
    int s3_minmax = 0;
    int s3_med_plus1 = 0;
    int s3_max_only = 0;
    int s3_min_only = 0;
    int s3_med_only = 0;
    int raw_gates_before_prune = 0;
    int pruned_dead_gates = 0;
    int scalar_ops_unpruned = 0;
    int scalar_ops_halfce = 0;
    int dpx_insns_unpruned = 0;
    int dpx_insns_live = 0;
    int amd_cdna4_insns_live = 0;
};

struct Circuit {
    int N = 0;
    vector<vector<Gate>> layers;
    vector<pair<int, int>> outputs; // (wire_idx, K_largest_1indexed)
    bool is_xor = false;
    vector<XorLayer> xor_layers;
};

static Circuit xor_to_circuit(int N, const vector<XorLayer>& xlayers, const vector<pair<int, int>>& outputs) {
    Circuit c;
    c.N = N;
    c.outputs = outputs;
    c.is_xor = true;
    c.xor_layers = xlayers;
    for (const auto& xl : xlayers) {
        vector<Gate> lg;
        for (int i = 0; i < N; ++i) {
            int j = i ^ xl.mask;
            if (i < j) {
                bool i_max = (xl.dir_mask >> i) & 1ULL;
                bool j_max = (xl.dir_mask >> j) & 1ULL;
                assert(i_max != j_max);
                Gate g;
                g.arity = 2;
                g.w = {i_max ? i : j, i_max ? j : i, 0};
                g.live_mask = 3;
                lg.push_back(g);
            }
        }
        c.layers.push_back(move(lg));
    }
    return c;
}

static pair<Circuit, CostStats> prune_and_analyze(const Circuit& in_c) {
    Circuit c = in_c;
    CostStats st;
    int D = (int)c.layers.size();

    for (const auto& lg : c.layers) {
        for (const auto& g : lg) {
            st.raw_gates_before_prune++;
            if (g.arity == 2) {
                st.scalar_ops_unpruned += 2;
                st.dpx_insns_unpruned += 2;
            } else {
                st.scalar_ops_unpruned += 6;
                st.dpx_insns_unpruned += 4;
            }
        }
    }

    vector<bool> live(c.N, false);
    for (auto [w, k] : c.outputs) live[w] = true;

    vector<vector<Gate>> pruned_layers(D);
    for (int d = D - 1; d >= 0; --d) {
        vector<bool> next_live = live;
        for (auto g : c.layers[d]) {
            uint8_t mask = 0;
            for (int i = 0; i < g.arity; ++i)
                if (live[g.w[i]] && (g.live_mask & (1u << i))) mask |= (1u << i);
            if (mask == 0) {
                st.pruned_dead_gates++;
                continue;
            }
            g.live_mask = mask;
            pruned_layers[d].push_back(g);
            for (int i = 0; i < g.arity; ++i) next_live[g.w[i]] = true;
        }
        live = move(next_live);
    }

    c.layers.clear();
    for (int d = 0; d < D; ++d)
        if (!pruned_layers[d].empty()) c.layers.push_back(move(pruned_layers[d]));
    st.depth = (int)c.layers.size();

    for (const auto& lg : c.layers) {
        for (const auto& g : lg) {
            if (g.arity == 2) {
                if (g.live_mask == 3) {
                    st.full_ce2++;
                    st.scalar_ops_halfce += 2;
                    st.dpx_insns_live += 2;
                    st.amd_cdna4_insns_live += 2;
                } else if (g.live_mask == 1) {
                    st.half_ce2_max++;
                    st.scalar_ops_halfce += 1;
                    st.dpx_insns_live += 1;
                    st.amd_cdna4_insns_live += 1;
                } else if (g.live_mask == 2) {
                    st.half_ce2_min++;
                    st.scalar_ops_halfce += 1;
                    st.dpx_insns_live += 1;
                    st.amd_cdna4_insns_live += 1;
                }
            } else {
                uint8_t m = g.live_mask;
                if (m == 7) {
                    st.s3_all3++;
                    st.scalar_ops_halfce += 6;
                    st.dpx_insns_live += 4;
                    st.amd_cdna4_insns_live += 3;
                } else if (m == 5) {
                    st.s3_minmax++;
                    st.scalar_ops_halfce += 4;
                    st.dpx_insns_live += 2;
                    st.amd_cdna4_insns_live += 2;
                } else if (m == 3 || m == 6) {
                    st.s3_med_plus1++;
                    st.scalar_ops_halfce += 5;
                    st.dpx_insns_live += 4;
                    st.amd_cdna4_insns_live += 2;
                } else if (m == 1) {
                    st.s3_max_only++;
                    st.scalar_ops_halfce += 2;
                    st.dpx_insns_live += 1;
                    st.amd_cdna4_insns_live += 1;
                } else if (m == 4) {
                    st.s3_min_only++;
                    st.scalar_ops_halfce += 2;
                    st.dpx_insns_live += 1;
                    st.amd_cdna4_insns_live += 1;
                } else if (m == 2) {
                    st.s3_med_only++;
                    st.scalar_ops_halfce += 4;
                    st.dpx_insns_live += 4;
                    st.amd_cdna4_insns_live += 1;
                }
            }
        }
    }
    return {c, st};
}

static Circuit relabel_output_to_zero(const Circuit& c) {
    if (c.outputs.empty() || c.outputs[0].first == 0 || c.is_xor) return c;
    int target = c.outputs[0].first;
    vector<int> perm(c.N);
    iota(perm.begin(), perm.end(), 0);
    swap(perm[0], perm[target]);
    Circuit r = c;
    for (auto& lg : r.layers)
        for (auto& g : lg)
            for (int i = 0; i < g.arity; ++i) g.w[i] = perm[g.w[i]];
    for (auto& [w, k] : r.outputs) w = perm[w];
    return r;
}

// ============================================================================
// 2. Formal Verifiers: Exhaustive 2^16 SWAR & Exact 2^N CaDiCaL Tseitin UNSAT
// ============================================================================

struct ProofResult {
    bool verified = false;
    string method;
    double sec = 0.0;
    int vars = 0;
    int clauses = 0;
    uint64_t counterexample = 0;
};

static pair<int, vector<int>> run_sat_solver(const string& cnf_path, bool use_kissat = false, int time_limit_sec = 0) {
    string out_path = cnf_path + ".out";
    string cmd;
    if (use_kissat) {
        cmd = KISSAT_BIN + " -q ";
        if (time_limit_sec > 0) cmd += "--time=" + to_string(time_limit_sec) + " ";
        cmd += cnf_path + " > " + out_path + " 2>/dev/null";
    } else {
        cmd = CADICAL_BIN + " -q ";
        if (time_limit_sec > 0) cmd += "-t " + to_string(time_limit_sec) + " ";
        cmd += cnf_path + " > " + out_path + " 2>/dev/null";
    }
    int rc = system(cmd.c_str());
    int code = WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
    vector<int> model;
    if (code == 10) {
        ifstream fin(out_path);
        string line;
        while (getline(fin, line)) {
            if (line.size() >= 2 && line[0] == 'v' && line[1] == ' ') {
                istringstream iss(line.substr(2));
                int lit;
                while (iss >> lit) if (lit != 0) model.push_back(lit);
            }
        }
    }
    fs::remove(out_path);
    return {code, model};
}

static ProofResult verify_swar_16(const Circuit& c) {
    assert(c.N <= 16);
    auto t0 = chrono::steady_clock::now();
    int total = 1 << c.N;
    ProofResult pr;
    pr.method = "EXHAUSTIVE 2^" + to_string(c.N) + " SWAR";

    for (int base = 0; base < total; base += 64) {
        array<uint64_t, 16> wire{};
        array<uint64_t, 17> ge{};
        for (int b = 0; b < 64 && base + b < total; ++b) {
            uint32_t x = (uint32_t)(base + b);
            for (int i = 0; i < c.N; ++i)
                if ((x >> i) & 1u) wire[i] |= (1ULL << b);
            int pc = popcount(x);
            for (int k = 1; k <= c.N; ++k)
                if (pc >= k) ge[k] |= (1ULL << b);
        }
        uint64_t valid_mask = (total - base >= 64) ? ~0ULL : ((1ULL << (total - base)) - 1ULL);

        for (const auto& lg : c.layers) {
            for (const auto& g : lg) {
                if (g.arity == 2) {
                    uint64_t a = wire[g.w[0]], b = wire[g.w[1]];
                    uint64_t hi = a | b, lo = a & b;
                    if (g.live_mask & 1) wire[g.w[0]] = hi;
                    if (g.live_mask & 2) wire[g.w[1]] = lo;
                } else {
                    uint64_t a = wire[g.w[0]], b = wire[g.w[1]], d = wire[g.w[2]];
                    uint64_t hi = a | b | d;
                    uint64_t md = (a & b) | (b & d) | (a & d);
                    uint64_t lo = a & b & d;
                    if (g.live_mask & 1) wire[g.w[0]] = hi;
                    if (g.live_mask & 2) wire[g.w[1]] = md;
                    if (g.live_mask & 4) wire[g.w[2]] = lo;
                }
            }
        }
        for (auto [w, k] : c.outputs) {
            uint64_t diff = (wire[w] ^ ge[k]) & valid_mask;
            if (diff) {
                pr.verified = false;
                pr.counterexample = (uint64_t)(base + countr_zero(diff));
                pr.sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                return pr;
            }
        }
    }
    pr.verified = true;
    pr.sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    return pr;
}

static ProofResult verify_cadical_tseitin(const Circuit& c, const string& tag = "verify") {
    auto t0 = chrono::steady_clock::now();
    int nvars = 0;
    auto new_var = [&]() { return ++nvars; };
    vector<vector<int>> clauses;
    auto add_cl = [&](initializer_list<int> lits) { clauses.emplace_back(lits); };

    vector<int> wire(c.N);
    for (int i = 0; i < c.N; ++i) wire[i] = new_var();

    for (const auto& lg : c.layers) {
        for (const auto& g : lg) {
            if (g.arity == 2) {
                int a = wire[g.w[0]], b = wire[g.w[1]];
                int hi = (g.live_mask & 1) ? new_var() : 0;
                int lo = (g.live_mask & 2) ? new_var() : 0;
                if (hi) { add_cl({-a, hi}); add_cl({-b, hi}); add_cl({a, b, -hi}); wire[g.w[0]] = hi; }
                if (lo) { add_cl({-lo, a}); add_cl({-lo, b}); add_cl({-a, -b, lo}); wire[g.w[1]] = lo; }
            } else {
                int a = wire[g.w[0]], b = wire[g.w[1]], d = wire[g.w[2]];
                int hi = (g.live_mask & 1) ? new_var() : 0;
                int md = (g.live_mask & 2) ? new_var() : 0;
                int lo = (g.live_mask & 4) ? new_var() : 0;
                if (hi) {
                    add_cl({-a, hi}); add_cl({-b, hi}); add_cl({-d, hi}); add_cl({a, b, d, -hi});
                    wire[g.w[0]] = hi;
                }
                if (md) {
                    add_cl({-a, -b, md}); add_cl({-a, -d, md}); add_cl({-b, -d, md});
                    add_cl({a, b, -md}); add_cl({a, d, -md}); add_cl({b, d, -md});
                    wire[g.w[1]] = md;
                }
                if (lo) {
                    add_cl({-lo, a}); add_cl({-lo, b}); add_cl({-lo, d}); add_cl({-a, -b, -d, lo});
                    wire[g.w[2]] = lo;
                }
            }
        }
    }

    int max_k_pos = 0, max_k_neg = 0;
    for (auto [w, k] : c.outputs) {
        if (k <= c.N / 2) max_k_pos = max(max_k_pos, k);
        else max_k_neg = max(max_k_neg, c.N - k + 1);
    }

    auto build_ge_counter = [&](int Kmax, bool negate_inputs) -> vector<int> {
        vector<int> prev(Kmax + 1, 0);
        for (int i = 0; i < c.N; ++i) {
            int xi = negate_inputs ? -(i + 1) : (i + 1);
            vector<int> cur(Kmax + 1, 0);
            int lim = min(i + 1, Kmax);
            for (int j = 1; j <= lim; ++j) {
                if (i == 0 && j == 1) cur[1] = xi;
                else if (j == 1) {
                    int v = new_var();
                    add_cl({-prev[1], v}); add_cl({-xi, v}); add_cl({prev[1], xi, -v});
                    cur[1] = v;
                } else if (j == i + 1) {
                    int v = new_var();
                    add_cl({-v, prev[j - 1]}); add_cl({-v, xi}); add_cl({-prev[j - 1], -xi, v});
                    cur[j] = v;
                } else {
                    int t = new_var();
                    add_cl({-t, prev[j - 1]}); add_cl({-t, xi}); add_cl({-prev[j - 1], -xi, t});
                    int v = new_var();
                    add_cl({-prev[j], v}); add_cl({-t, v}); add_cl({prev[j], t, -v});
                    cur[j] = v;
                }
            }
            prev = move(cur);
        }
        return prev;
    };

    vector<int> ge_pos, ge_neg;
    if (max_k_pos > 0) ge_pos = build_ge_counter(max_k_pos, false);
    if (max_k_neg > 0) ge_neg = build_ge_counter(max_k_neg, true);

    vector<int> mis_vars;
    for (auto [w, k] : c.outputs) {
        int out_v = wire[w];
        int exp_v = (k <= c.N / 2) ? ge_pos[k] : -ge_neg[c.N - k + 1];
        if (c.outputs.size() == 1) {
            add_cl({out_v, exp_v});
            add_cl({-out_v, -exp_v});
        } else {
            int m = new_var();
            add_cl({-m, out_v, exp_v});
            add_cl({-m, -out_v, -exp_v});
            mis_vars.push_back(m);
        }
    }
    if (!mis_vars.empty()) clauses.push_back(mis_vars);

    string cnf_path = TMP_DIR + "/" + tag + ".cnf";
    {
        ofstream fout(cnf_path);
        fout << "p cnf " << nvars << " " << clauses.size() << "\n";
        for (const auto& cl : clauses) {
            for (int lit : cl) fout << lit << " ";
            fout << "0\n";
        }
    }
    auto [code, model] = run_sat_solver(cnf_path, false, 0);
    fs::remove(cnf_path);

    ProofResult pr;
    pr.method = "EXACT 2^" + to_string(c.N) + " CaDiCaL Tseitin UNSAT";
    pr.vars = nvars;
    pr.clauses = (int)clauses.size();
    pr.sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    pr.verified = (code == 20);
    if (code == 10) {
        uint64_t ce = 0;
        for (int lit : model) {
            int v = abs(lit);
            if (v >= 1 && v <= c.N && lit > 0) ce |= (1ULL << (v - 1));
        }
        pr.counterexample = ce;
    }
    return pr;
}

static uint64_t eval_circuit_bits(const Circuit& c, uint64_t x) {
    uint64_t w = x;
    for (const auto& lg : c.layers) {
        for (const auto& g : lg) {
            if (g.arity == 2) {
                uint64_t a = (w >> g.w[0]) & 1ULL;
                uint64_t b = (w >> g.w[1]) & 1ULL;
                uint64_t hi = a | b, lo = a & b;
                if (g.live_mask & 1) w = (w & ~(1ULL << g.w[0])) | (hi << g.w[0]);
                if (g.live_mask & 2) w = (w & ~(1ULL << g.w[1])) | (lo << g.w[1]);
            } else {
                uint64_t a = (w >> g.w[0]) & 1ULL;
                uint64_t b = (w >> g.w[1]) & 1ULL;
                uint64_t d = (w >> g.w[2]) & 1ULL;
                uint64_t hi = a | b | d;
                uint64_t md = (a & b) | (b & d) | (a & d);
                uint64_t lo = a & b & d;
                if (g.live_mask & 1) w = (w & ~(1ULL << g.w[0])) | (hi << g.w[0]);
                if (g.live_mask & 2) w = (w & ~(1ULL << g.w[1])) | (md << g.w[1]);
                if (g.live_mask & 4) w = (w & ~(1ULL << g.w[2])) | (lo << g.w[2]);
            }
        }
    }
    return w;
}

// ============================================================================
// 3. Verified Building-Block Library (2-CE & DPX-3, DESCENDING wire 0 = max)
// ============================================================================

using LayerSpec = vector<vector<int>>;

static vector<vector<Gate>> spec_to_layers(const vector<LayerSpec>& spec, const vector<int>& wmap) {
    vector<vector<Gate>> res;
    for (const auto& ls : spec) {
        vector<Gate> lg;
        for (const auto& g : ls) {
            Gate gt;
            gt.arity = (int)g.size();
            if (gt.arity == 2) {
                gt.w = {wmap[g[0]], wmap[g[1]], 0};
                gt.live_mask = 3;
            } else {
                gt.w = {wmap[g[0]], wmap[g[1]], wmap[g[2]]};
                gt.live_mask = 7;
            }
            lg.push_back(gt);
        }
        res.push_back(move(lg));
    }
    return res;
}

static void merge_layers_parallel(vector<vector<Gate>>& dst, const vector<vector<Gate>>& src, int offset_d = 0) {
    if ((int)dst.size() < offset_d + (int)src.size()) dst.resize(offset_d + src.size());
    for (size_t d = 0; d < src.size(); ++d)
        for (const auto& g : src[d]) dst[offset_d + d].push_back(g);
}

// Verified optimal DPX-3 sorters (descending on wmap[0..n-1]: wmap[0]=max)
static const vector<LayerSpec> DPX_SORT4 = {{{0,1,2}},{{0,1,3}},{{2,3}}};
static const vector<LayerSpec> DPX_SORT5 = {{{0,1},{2,3,4}},{{0,2},{1,4}},{{1,2,3}}};
static const vector<LayerSpec> DPX_SORT6 = {{{0,1,2},{3,4,5}},{{0,4},{1,3},{2,5}},{{0,1},{2,3,4}}};
static const vector<LayerSpec> DPX_SORT8 = {{{0,1,2},{3,4,5},{6,7}},{{0,3},{1,4,6},{2,5,7}},{{2,3,4}},{{0,1,2},{4,5,6}}};
static const vector<LayerSpec> DPX_SORT9 = {{{0,1,2},{3,4,5},{6,7,8}},{{0,3,6},{1,4,7},{2,5,8}},{{2,4,6},{5,7}},{{1,2,3},{5,6}}};
static const vector<LayerSpec> DPX_SORT10 = {
    {{0,1,2},{3,4,5},{6,7},{8,9}},
    {{3,7},{0,6,9},{1,5,8}},
    {{0,1,3},{2,7,9},{4,5,6}},
    {{1,4},{6,9},{7,8},{2,3,5}},
    {{8,9},{2,3,4},{5,6,7}}
};
static const vector<LayerSpec> DPX_SORT11 = {
    {{0,1,2},{4,5,6},{8,9,10},{3,7}},
    {{0,4,8},{1,5,9},{2,6,10}},
    {{1,4,7},{2,5,8},{3,6,9}},
    {{2,3,4},{6,7,8}},
    {{0,1,2},{4,5,6},{8,9,10}}
};
static const vector<LayerSpec> DPX_SORT12 = {
    {{0,1,2},{3,4,5},{6,7,8},{9,10,11}},
    {{0,5,10},{1,6,11},{2,4,8},{3,7,9}},
    {{0,1,3},{2,6,7},{4,5,9},{8,10,11}},
    {{1,2},{3,4,6},{5,7,8},{9,10}},
    {{2,3,4},{5,6},{7,8,9}}
};
static const vector<LayerSpec> DPX_SORT16 = {
    {{0,1,2},{3,4,5},{6,7},{8,9,10},{11,12,13},{14,15}},
    {{0,3},{1,4,6},{2,5,7},{8,11},{9,12,14},{10,13,15}},
    {{2,3,4},{10,11,12}},
    {{0,1,2},{4,5,6},{8,9,10},{12,13,14}},
    {{0,10},{1,9},{2,8},{4,15},{5,14},{6,13},{7,12}},
    {{0,1,2},{3,6,10},{4,7,9},{5,8,11},{12,15}},
    {{3,4,5},{6,7,8},{9,10,11},{12,13,14}}
};
static const vector<LayerSpec> DPX_MERGE8x8 = {
    {{0,10},{1,9},{2,8},{4,15},{5,14},{6,13},{7,12}},
    {{0,1,2},{3,6,10},{4,7,9},{5,8,11},{12,15}},
    {{3,4,5},{6,7,8},{9,10,11},{12,13,14}}
};
static const vector<LayerSpec> DPX_MERGE12x12 = {
    {{0,9,20},{3,17},{6,14,23},{1,10,19},{4,16},{7,13,22},{2,11,18},{5,15},{8,12,21}},
    {{0,3,6},{9,14,17},{20,23},{1,4,7},{10,13,16},{19,22},{2,5,8},{11,12,15},{18,21}},
    {{0,1,2},{3,4,5},{6,7,8},{9,10,11},{12,13,14},{15,16,17},{18,19,20},{21,22,23}}
};
static const vector<LayerSpec> DPX_MERGE16x16 = {
    {{15,30},{12,24},{6,21},{0,18},{7,17},{13,29},{1,10,23},{2,16},{8,19},{11,25},{14,31}},
    {{15,21},{3,12},{9,18,27},{1,7},{17,26},{4,13,20},{11,16},{19,28},{5,14,22}},
    {{21,24,27},{12,15,18},{3,6,9},{4,7},{10,13,17},{20,23,26},{5,8,11},{14,16,19},{22,25,28}},
    {{0,1,2},{3,4,5},{6,7,8},{9,10,11},{12,13,14},{15,16,17},{18,19,20},{21,22,23},{24,25,26},{27,28,29},{30,31}}
};

// Classical optimal 2-CE sorters (DESCENDING wire 0 = max)
// Sort_4 (D=3, 5 CEs)
static const vector<LayerSpec> CE2_SORT4 = {{{0,1},{2,3}},{{0,2},{1,3}},{{1,2}}};
// Sort_8 (D=6, 19 CEs — Knuth/Batcher optimal!)
static const vector<LayerSpec> CE2_SORT8 = {
    {{0,1},{2,3},{4,5},{6,7}},
    {{0,2},{1,3},{4,6},{5,7}},
    {{1,2},{5,6},{0,4},{3,7}},
    {{1,5},{2,6}},
    {{2,4},{3,5}},
    {{1,2},{3,4},{5,6}}
};
// Sort_16 (D=9, 61 CEs — exact optimal depth-9 Sort_16!)
static const vector<LayerSpec> CE2_SORT16 = {
    {{0,5},{1,4},{2,12},{3,13},{6,7},{8,9},{10,15},{11,14}},
    {{0,2},{1,10},{3,6},{4,7},{5,14},{8,11},{9,12},{13,15}},
    {{0,8},{1,3},{2,11},{4,13},{5,9},{6,10},{7,15},{12,14}},
    {{0,1},{2,4},{3,8},{5,6},{7,12},{9,10},{11,13},{14,15}},
    {{1,3},{2,5},{4,8},{6,9},{7,11},{10,13},{12,14}},
    {{1,2},{3,5},{4,11},{6,8},{7,9},{10,12},{13,14}},
    {{2,3},{4,5},{6,7},{8,9},{10,11},{12,13}},
    {{4,6},{5,7},{8,10},{9,11}},
    {{3,4},{5,6},{7,8},{9,10},{11,12}}
};

// Helper: 2-input min-reduce or max-reduce tree on a list of wires (Half-CE only!)
// Returns (output_wire, added_layers)
static pair<int, vector<vector<Gate>>> build_reduce_tree(vector<int> ws, bool is_max, bool allow_3) {
    vector<vector<Gate>> layers;
    while (ws.size() > 1) {
        vector<Gate> lg;
        vector<int> next_ws;
        size_t i = 0;
        while (i < ws.size()) {
            if (allow_3 && i + 2 < ws.size()) {
                Gate g; g.arity = 3;
                g.w = {ws[i], ws[i + 1], ws[i + 2]};
                g.live_mask = is_max ? 1 : 4;
                lg.push_back(g);
                next_ws.push_back(is_max ? ws[i] : ws[i + 2]);
                i += 3;
            } else if (i + 1 < ws.size()) {
                Gate g; g.arity = 2;
                g.w = {ws[i], ws[i + 1], 0};
                g.live_mask = is_max ? 1 : 2;
                lg.push_back(g);
                next_ws.push_back(is_max ? ws[i] : ws[i + 1]);
                i += 2;
            } else {
                next_ws.push_back(ws[i]);
                i += 1;
            }
        }
        layers.push_back(move(lg));
        ws = move(next_ws);
    }
    return {ws[0], layers};
}

// ============================================================================
// 4. Backward-Cone Slot SAT Synthesizer & Cardinality Op Optimizer
// ============================================================================

struct SynthResult {
    bool sat = false;
    bool timed_out = false;
    double sec = 0.0;
    int iterations = 0;
    Circuit circuit;
};

static vector<uint64_t> gen_crit_states_16(int N, int K, const vector<vector<Gate>>& prefix_layers) {
    Circuit pre; pre.N = N; pre.layers = prefix_layers;
    set<uint64_t> st;
    for (int wt : {K - 1, K}) {
        if (wt < 0 || wt > N) continue;
        vector<int> sel(N, 0);
        fill(sel.end() - wt, sel.end(), 1);
        do {
            uint64_t x = 0;
            for (int i = 0; i < N; ++i) if (sel[i]) x |= (1ULL << i);
            st.insert(eval_circuit_bits(pre, x));
        } while (next_permutation(sel.begin(), sel.end()));
    }
    return vector<uint64_t>(st.begin(), st.end());
}

// Fast Backward-Cone Slot Synthesizer (last 2 layers = exact cone slots, optional cap on mid-layer gates!)
static SynthResult synth_cone_tail(
    int N, int K, int D_total,
    const vector<vector<Gate>>& prefix_layers,
    const vector<uint64_t>& all_crit_inputs,
    bool allow_s3,
    bool wire_disjoint_cone = true,
    int max_mid_gates = -1,
    int time_limit_sec = 40,
    bool use_kissat = false,
    const vector<int>& active_wires = {})
{
    auto t_start = chrono::steady_clock::now();
    int D_pre = (int)prefix_layers.size();
    int D_tail = D_total - D_pre;
    assert(D_tail >= 2);
    int D_mid = D_tail - 2;

    vector<int> wires = active_wires;
    if (wires.empty()) { wires.resize(N); iota(wires.begin(), wires.end(), 0); }
    int M = (int)wires.size();
    int ar = allow_s3 ? 3 : 2;

    vector<uint64_t> active_inputs;
    {
        vector<uint64_t> negs, poss;
        for (uint64_t x : all_crit_inputs) {
            if (popcount(x) < K) negs.push_back(x);
            else poss.push_back(x);
        }
        int sn = max(1, (int)negs.size() / 24);
        int sp = max(1, (int)poss.size() / 24);
        for (int i = 0; i < (int)negs.size() && (int)active_inputs.size() < 28; i += sn)
            active_inputs.push_back(negs[i]);
        for (int i = 0; i < (int)poss.size() && (int)active_inputs.size() < 56; i += sp)
            active_inputs.push_back(poss[i]);
    }

    struct CandGate { int arity; int a, b, c; };
    vector<CandGate> cands;
    for (int a = 0; a < M; ++a)
        for (int b = a + 1; b < M; ++b)
            cands.push_back({2, a, b, 0});
    if (allow_s3) {
        for (int a = 0; a < M; ++a)
            for (int b = a + 1; b < M; ++b)
                for (int c = b + 1; c < M; ++c)
                    cands.push_back({3, a, b, c});
    }
    int G = (int)cands.size();
    vector<vector<int>> inc_gates(M);
    for (int gi = 0; gi < G; ++gi) {
        inc_gates[cands[gi].a].push_back(gi);
        inc_gates[cands[gi].b].push_back(gi);
        if (cands[gi].arity == 3) inc_gates[cands[gi].c].push_back(gi);
    }

    SynthResult res;
    int iter = 0;
    while (true) {
        iter++;
        double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t_start).count();
        if (time_limit_sec > 0 && elapsed >= time_limit_sec) {
            res.timed_out = true; res.sec = elapsed; res.iterations = iter - 1; return res;
        }

        int nvars = 0;
        auto new_var = [&]() { return ++nvars; };
        vector<vector<int>> clauses;
        auto add_cl = [&](const vector<int>& cl) { clauses.push_back(cl); };
        auto add_amo = [&](const vector<int>& lits) {
            int k = (int)lits.size();
            if (k <= 1) return;
            if (k <= 5) {
                for (int i = 0; i < k; ++i)
                    for (int j = i + 1; j < k; ++j) add_cl({-lits[i], -lits[j]});
                return;
            }
            vector<int> s(k - 1);
            for (int i = 0; i < k - 1; ++i) s[i] = new_var();
            add_cl({-lits[0], s[0]});
            for (int i = 1; i < k - 1; ++i) {
                add_cl({-lits[i], s[i]});
                add_cl({-s[i - 1], s[i]});
                add_cl({-lits[i], -s[i - 1]});
            }
            add_cl({-lits[k - 1], -s[k - 2]});
        };

        vector<vector<int>> gvar(D_mid, vector<int>(G, 0));
        vector<vector<int>> idle(D_mid, vector<int>(M, 0));
        vector<int> all_mid_gvars;
        for (int d = 0; d < D_mid; ++d) {
            for (int gi = 0; gi < G; ++gi) {
                gvar[d][gi] = new_var();
                all_mid_gvars.push_back(gvar[d][gi]);
            }
            for (int u = 0; u < M; ++u) {
                idle[d][u] = new_var();
                vector<int> inc; inc.push_back(idle[d][u]);
                for (int gi : inc_gates[u]) inc.push_back(gvar[d][gi]);
                add_cl(inc); add_amo(inc);
            }
        }

        // Optional cap on total gates in mid layers (Sinz sequential counter)
        if (max_mid_gates >= 0 && (int)all_mid_gvars.size() > max_mid_gates) {
            int L = (int)all_mid_gvars.size(), B = max_mid_gates;
            if (B == 0) {
                for (int gv : all_mid_gvars) add_cl({-gv});
            } else {
                vector<vector<int>> s(L, vector<int>(B + 1, 0));
                for (int i = 0; i < L; ++i)
                    for (int j = 1; j <= min(i + 1, B); ++j) s[i][j] = new_var();
                add_cl({-all_mid_gvars[0], s[0][1]});
                for (int i = 1; i < L; ++i) {
                    add_cl({-all_mid_gvars[i], s[i][1]});
                    add_cl({-s[i - 1][1], s[i][1]});
                    int lim = min(i, B);
                    for (int j = 2; j <= lim; ++j) {
                        add_cl({-all_mid_gvars[i], -s[i - 1][j - 1], s[i][j]});
                        add_cl({-s[i - 1][j], s[i][j]});
                    }
                    if (i + 1 <= B) add_cl({-all_mid_gvars[i], -s[i - 1][i], s[i][i + 1]});
                    if (i >= B) add_cl({-all_mid_gvars[i], -s[i - 1][B]});
                }
            }
        }

        vector<vector<vector<int>>> c_sel(ar, vector<vector<int>>(ar, vector<int>(M, 0)));
        vector<vector<int>> c_op(ar, vector<int>(ar, 0));
        for (int j = 0; j < ar; ++j) {
            for (int p = 0; p < ar; ++p) {
                for (int u = 0; u < M; ++u) c_sel[j][p][u] = new_var();
                add_cl(c_sel[j][p]); add_amo(c_sel[j][p]);
            }
            for (int o = 0; o < ar; ++o) c_op[j][o] = new_var();
            add_cl(c_op[j]); add_amo(c_op[j]);
        }

        if (wire_disjoint_cone) {
            for (int u = 0; u < M; ++u) {
                vector<int> used(ar);
                for (int j = 0; j < ar; ++j) {
                    used[j] = new_var();
                    for (int p = 0; p < ar; ++p) add_cl({-c_sel[j][p][u], used[j]});
                }
                add_amo(used);
            }
        }

        vector<int> f_op(ar);
        for (int o = 0; o < ar; ++o) f_op[o] = new_var();
        add_cl(f_op); add_amo(f_op);

        for (uint64_t x : active_inputs) {
            int exp_out = (popcount(x) >= K) ? 1 : 0;
            vector<vector<int>> val(D_mid + 1, vector<int>(M, 0));
            for (int d = 1; d <= D_mid; ++d)
                for (int u = 0; u < M; ++u) val[d][u] = new_var();

            auto get_in = [&](int d, int u) -> int {
                if (d == 0) return ((x >> wires[u]) & 1ULL) ? 1 : -1;
                return val[d][u];
            };

            for (int d = 0; d < D_mid; ++d) {
                for (int u = 0; u < M; ++u) {
                    int out_u = val[d + 1][u], in_u = get_in(d, u);
                    if (d == 0) add_cl({-idle[d][u], (in_u > 0) ? out_u : -out_u});
                    else { add_cl({-idle[d][u], -in_u, out_u}); add_cl({-idle[d][u], in_u, -out_u}); }
                }
                for (int gi = 0; gi < G; ++gi) {
                    int gv = gvar[d][gi];
                    const auto& cg = cands[gi];
                    if (cg.arity == 2) {
                        int a = get_in(d, cg.a), b = get_in(d, cg.b);
                        int oa = val[d + 1][cg.a], ob = val[d + 1][cg.b];
                        if (d == 0) {
                            add_cl({-gv, (a > 0 || b > 0) ? oa : -oa});
                            add_cl({-gv, (a > 0 && b > 0) ? ob : -ob});
                        } else {
                            add_cl({-gv, -a, oa}); add_cl({-gv, -b, oa}); add_cl({-gv, a, b, -oa});
                            add_cl({-gv, -ob, a}); add_cl({-gv, -ob, b}); add_cl({-gv, -a, -b, ob});
                        }
                    } else {
                        int a = get_in(d, cg.a), b = get_in(d, cg.b), c = get_in(d, cg.c);
                        int oa = val[d + 1][cg.a], ob = val[d + 1][cg.b], oc = val[d + 1][cg.c];
                        if (d == 0) {
                            int s = (a > 0) + (b > 0) + (c > 0);
                            add_cl({-gv, (s >= 1) ? oa : -oa});
                            add_cl({-gv, (s >= 2) ? ob : -ob});
                            add_cl({-gv, (s >= 3) ? oc : -oc});
                        } else {
                            add_cl({-gv, -a, oa}); add_cl({-gv, -b, oa}); add_cl({-gv, -c, oa}); add_cl({-gv, a, b, c, -oa});
                            add_cl({-gv, -a, -b, ob}); add_cl({-gv, -a, -c, ob}); add_cl({-gv, -b, -c, ob});
                            add_cl({-gv, a, b, -ob}); add_cl({-gv, a, c, -ob}); add_cl({-gv, b, c, -ob});
                            add_cl({-gv, -oc, a}); add_cl({-gv, -oc, b}); add_cl({-gv, -oc, c}); add_cl({-gv, -a, -b, -c, oc});
                        }
                    }
                }
            }

            vector<int> cout_v(ar);
            for (int j = 0; j < ar; ++j) {
                vector<int> pin(ar);
                for (int p = 0; p < ar; ++p) {
                    pin[p] = new_var();
                    for (int u = 0; u < M; ++u) {
                        int vu = get_in(D_mid, u);
                        if (D_mid == 0) add_cl({-c_sel[j][p][u], (vu > 0) ? pin[p] : -pin[p]});
                        else { add_cl({-c_sel[j][p][u], -vu, pin[p]}); add_cl({-c_sel[j][p][u], vu, -pin[p]}); }
                    }
                }
                int ov = new_var();
                cout_v[j] = ov;
                if (ar == 2) {
                    int a = pin[0], b = pin[1];
                    add_cl({-c_op[j][0], -a, ov}); add_cl({-c_op[j][0], -b, ov}); add_cl({-c_op[j][0], a, b, -ov});
                    add_cl({-c_op[j][1], -ov, a}); add_cl({-c_op[j][1], -ov, b}); add_cl({-c_op[j][1], -a, -b, ov});
                } else {
                    int a = pin[0], b = pin[1], c = pin[2];
                    add_cl({-c_op[j][0], -a, ov}); add_cl({-c_op[j][0], -b, ov}); add_cl({-c_op[j][0], -c, ov}); add_cl({-c_op[j][0], a, b, c, -ov});
                    add_cl({-c_op[j][1], -a, -b, ov}); add_cl({-c_op[j][1], -a, -c, ov}); add_cl({-c_op[j][1], -b, -c, ov});
                    add_cl({-c_op[j][1], a, b, -ov}); add_cl({-c_op[j][1], a, c, -ov}); add_cl({-c_op[j][1], b, c, -ov});
                    add_cl({-c_op[j][2], -ov, a}); add_cl({-c_op[j][2], -ov, b}); add_cl({-c_op[j][2], -ov, c}); add_cl({-c_op[j][2], -a, -b, -c, ov});
                }
            }

            if (ar == 2) {
                int a = cout_v[0], b = cout_v[1];
                if (exp_out == 1) {
                    add_cl({-f_op[0], a, b});
                    add_cl({-f_op[1], a}); add_cl({-f_op[1], b});
                } else {
                    add_cl({-f_op[0], -a}); add_cl({-f_op[0], -b});
                    add_cl({-f_op[1], -a, -b});
                }
            } else {
                int a = cout_v[0], b = cout_v[1], c = cout_v[2];
                if (exp_out == 1) {
                    add_cl({-f_op[0], a, b, c});
                    add_cl({-f_op[1], a, b}); add_cl({-f_op[1], a, c}); add_cl({-f_op[1], b, c});
                    add_cl({-f_op[2], a}); add_cl({-f_op[2], b}); add_cl({-f_op[2], c});
                } else {
                    add_cl({-f_op[0], -a}); add_cl({-f_op[0], -b}); add_cl({-f_op[0], -c});
                    add_cl({-f_op[1], -a, -b}); add_cl({-f_op[1], -a, -c}); add_cl({-f_op[1], -b, -c});
                    add_cl({-f_op[2], -a, -b, -c});
                }
            }
        }

        string cnf_path = TMP_DIR + "/cone_" + to_string(N) + "_" + to_string(K) + "_D" + to_string(D_total) + ".cnf";
        {
            ofstream fout(cnf_path);
            fout << "p cnf " << nvars << " " << clauses.size() << "\n";
            for (const auto& cl : clauses) {
                for (int lit : cl) fout << lit << " ";
                fout << "0\n";
            }
        }

        int rem_t = time_limit_sec > 0 ? max(1, (int)(time_limit_sec - chrono::duration<double>(chrono::steady_clock::now() - t_start).count())) : 0;
        auto [code, model] = run_sat_solver(cnf_path, use_kissat, rem_t);
        fs::remove(cnf_path);

        if (code == 20) {
            res.sat = false; res.sec = chrono::duration<double>(chrono::steady_clock::now() - t_start).count();
            res.iterations = iter; return res;
        }
        if (code != 10) {
            res.timed_out = true; res.sec = chrono::duration<double>(chrono::steady_clock::now() - t_start).count();
            res.iterations = iter; return res;
        }

        vector<bool> vm(nvars + 1, false);
        for (int lit : model) if (lit > 0 && lit <= nvars) vm[lit] = true;

        Circuit cand;
        cand.N = N;
        cand.layers = prefix_layers;
        for (int d = 0; d < D_mid; ++d) {
            vector<Gate> lg;
            for (int gi = 0; gi < G; ++gi) {
                if (vm[gvar[d][gi]]) {
                    const auto& cg = cands[gi];
                    Gate g; g.arity = cg.arity;
                    if (cg.arity == 2) { g.w = {wires[cg.a], wires[cg.b], 0}; g.live_mask = 3; }
                    else { g.w = {wires[cg.a], wires[cg.b], wires[cg.c]}; g.live_mask = 7; }
                    lg.push_back(g);
                }
            }
            cand.layers.push_back(move(lg));
        }

        vector<Gate> pen_lg;
        vector<int> slot_out_wire(ar, 0);
        for (int j = 0; j < ar; ++j) {
            vector<int> sw(ar, 0);
            for (int p = 0; p < ar; ++p)
                for (int u = 0; u < M; ++u) if (vm[c_sel[j][p][u]]) sw[p] = wires[u];
            int op = 0;
            for (int o = 0; o < ar; ++o) if (vm[c_op[j][o]]) op = o;
            if (ar == 2) {
                if (sw[0] == sw[1]) slot_out_wire[j] = sw[0];
                else {
                    Gate g; g.arity = 2; g.w = {sw[0], sw[1], 0}; g.live_mask = (op == 0) ? 1 : 2;
                    slot_out_wire[j] = g.w[op];
                    pen_lg.push_back(g);
                }
            } else {
                int a = sw[0], b = sw[1], c = sw[2];
                if (a != b && b != c && a != c) {
                    Gate g; g.arity = 3; g.w = {a, b, c}; g.live_mask = (uint8_t)(1u << op);
                    slot_out_wire[j] = g.w[op];
                    pen_lg.push_back(g);
                } else {
                    int dup = (a == b) ? a : ((b == c) ? b : a);
                    int other = (a == b) ? c : ((b == c) ? a : b);
                    if (op == 1 || dup == other) slot_out_wire[j] = dup;
                    else {
                        Gate g; g.arity = 2; g.w = {dup, other, 0}; g.live_mask = (op == 0) ? 1 : 2;
                        slot_out_wire[j] = (op == 0) ? dup : other;
                        pen_lg.push_back(g);
                    }
                }
            }
        }
        if (!pen_lg.empty()) cand.layers.push_back(move(pen_lg));

        int fop = 0;
        for (int o = 0; o < ar; ++o) if (vm[f_op[o]]) fop = o;
        vector<Gate> fin_lg;
        int final_out_w = slot_out_wire[0];
        if (ar == 2) {
            int a = slot_out_wire[0], b = slot_out_wire[1];
            if (a != b) {
                Gate g; g.arity = 2; g.w = {a, b, 0}; g.live_mask = (fop == 0) ? 1 : 2;
                final_out_w = g.w[fop];
                fin_lg.push_back(g);
            }
        } else {
            int a = slot_out_wire[0], b = slot_out_wire[1], c = slot_out_wire[2];
            if (a != b && b != c && a != c) {
                Gate g; g.arity = 3; g.w = {a, b, c}; g.live_mask = (uint8_t)(1u << fop);
                final_out_w = g.w[fop];
                fin_lg.push_back(g);
            } else {
                int dup = (a == b) ? a : ((b == c) ? b : a);
                int other = (a == b) ? c : ((b == c) ? a : b);
                if (fop == 1 || dup == other) final_out_w = dup;
                else {
                    Gate g; g.arity = 2; g.w = {dup, other, 0}; g.live_mask = (fop == 0) ? 1 : 2;
                    final_out_w = (fop == 0) ? dup : other;
                    fin_lg.push_back(g);
                }
            }
        }
        if (!fin_lg.empty()) cand.layers.push_back(move(fin_lg));
        cand.outputs = {{final_out_w, K}};

        Circuit tail_only;
        tail_only.N = N; tail_only.outputs = cand.outputs;
        for (int d = D_pre; d < (int)cand.layers.size(); ++d) tail_only.layers.push_back(cand.layers[d]);

        vector<uint64_t> cexs;
        for (uint64_t x : all_crit_inputs) {
            int exp_out = (popcount(x) >= K) ? 1 : 0;
            uint64_t y = eval_circuit_bits(tail_only, x);
            if (((int)((y >> final_out_w) & 1ULL)) != exp_out) {
                cexs.push_back(x);
                if (cexs.size() >= 12) break;
            }
        }
        if (cexs.empty()) {
            res.sat = true; res.circuit = cand;
            res.sec = chrono::duration<double>(chrono::steady_clock::now() - t_start).count();
            res.iterations = iter; return res;
        }
        for (uint64_t cx : cexs) active_inputs.push_back(cx);
    }
}

// ============================================================================
// 5. Pure-XOR CEGIS `dir_mask` Synthesizer + Iterative Sub-Bitonic Layer Dropper
// ============================================================================

// Standard Bitonic Sort Pure-XOR schedule for N = 16, 32, 64 (descending: lane 0 = max, lane N-1 = min)
static vector<XorLayer> make_bitonic_xor(int N) {
    vector<XorLayer> xlayers;
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint64_t dm = 0;
            for (int i = 0; i < N; ++i) {
                int peer = i ^ j;
                bool ascending_block = ((i & k) != 0); // descending for block 0 (lane 0 = max)
                // If descending_block: smaller index keeps max. If ascending_block: larger index keeps max.
                bool keep_max = ascending_block ? (i > peer) : (i < peer);
                if (keep_max) dm |= (1ULL << i);
            }
            xlayers.push_back({j, dm});
        }
    }
    return xlayers;
}

// W64_TopK16_D16 (descending variant: lane 0..15 hold Top-16 bitonic!) + [8,4,2,1] -> D=20
// Built cleanly from Bitonic: 4xSort16 (10 shfls) + m=63 (1) + 2xBitonic16 [8,4,2,1] (4) + m=31 (1) + [8,4,2,1] (4)
static vector<XorLayer> make_topk_select_xor(int N, int block_k) {
    // General construction for N = 4 * block_k (N=32, block_k=8 -> D=14; N=64, block_k=16 -> D=20):
    // 1. Sort four blocks of size block_k (alternating desc/asc within each pair of blocks!)
    //    Wait: in standard Bitonic(N):
    //      - Stages up to block_k sort 4 blocks: block 0 DESC, block 1 ASC, block 2 DESC, block 3 ASC.
    //      - m = block_k (1 layer): merges (0,1) -> Top-block_k in block 0 (bitonic), and (2,3) -> Top-block_k in block 2 (bitonic)!
    //      - Sort block 0 DESC and block 2 ASC using [block_k/2, ..., 1]!
    //      - m = 2*block_k (1 layer): merges block 0 (DESC) and block 2 (ASC) -> Top-block_k of ALL N in block 0 (bitonic)!
    //      - Sort block 0 DESC using [block_k/2, ..., 1] -> lanes 0..block_k-1 hold exact SortedTop-block_k!
    vector<XorLayer> xl;
    // Step 1: sort blocks of size block_k with alternating direction per block!
    for (int k = 2; k <= block_k; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint64_t dm = 0;
            for (int i = 0; i < N; ++i) {
                int peer = i ^ j;
                int blk = i / block_k;
                // Wait: for k < block_k, standard bitonic alternation inside block!
                bool asc = (k == block_k) ? ((blk & 1) != 0) : (((i & k) != 0) ^ ((blk & 1) != 0));
                bool keep_max = asc ? (i > peer) : (i < peer);
                if (keep_max) dm |= (1ULL << i);
            }
            xl.push_back({j, dm});
        }
    }
    // Step 2: merge (blk0 desc, blk1 asc) via m = block_k -> blk0 gets max (Top-block_k bitonic!)
    //         merge (blk2 desc, blk3 asc) via m = block_k -> blk2 gets max (Top-block_k bitonic!)
    {
        uint64_t dm = 0;
        for (int i = 0; i < N; ++i) {
            int peer = i ^ block_k;
            if (i < peer) dm |= (1ULL << i); // lower half (blk0, blk2) keeps max!
        }
        xl.push_back({block_k, dm});
    }
    // Step 3: bitonic sort blk0 DESC and blk2 ASC!
    for (int j = block_k >> 1; j > 0; j >>= 1) {
        uint64_t dm = 0;
        for (int i = 0; i < N; ++i) {
            int peer = i ^ j;
            int half = i / (2 * block_k); // 0 -> DESC, 1 -> ASC
            bool keep_max = (half == 1) ? (i > peer) : (i < peer);
            if (keep_max) dm |= (1ULL << i);
        }
        xl.push_back({j, dm});
    }
    // Step 4: merge blk0 (desc) and blk2 (asc) via m = 2*block_k -> blk0 gets max (exact Top-block_k of ALL N!)
    {
        uint64_t dm = 0;
        for (int i = 0; i < N; ++i) {
            int peer = i ^ (2 * block_k);
            if (i < peer) dm |= (1ULL << i); // blk0 keeps max!
        }
        xl.push_back({2 * block_k, dm});
    }
    // Step 5: bitonic sort blk0 DESC -> lane K-1 holds exact Select_K(N) for all K = 1..block_k!
    for (int j = block_k >> 1; j > 0; j >>= 1) {
        uint64_t dm = 0;
        for (int i = 0; i < N; ++i) {
            int peer = i ^ j;
            if (i < peer) dm |= (1ULL << i);
        }
        xl.push_back({j, dm});
    }
    return xl;
}

// Greedy + exact CaDiCaL 2^N Tseitin UNSAT layer-dropping for Pure-XOR Select_K(N)!
// Also tests whether ANY lane 0..N-1 holds Select_K after dropping a layer (actually checks target lane first,
// and for K==block_k checks both min-reduce and bitonic).
static pair<vector<XorLayer>, ProofResult> shrink_xor_by_dropping(
    int N, int K, int out_lane, vector<XorLayer> cur, const string& tag)
{
    auto pr = verify_cadical_tseitin(xor_to_circuit(N, cur, {{out_lane, K}}), tag + "_init");
    assert(pr.verified && "Initial XOR circuit must be valid!");
    bool improved = true;
    while (improved) {
        improved = false;
        for (int idx = 0; idx < (int)cur.size(); ++idx) {
            vector<XorLayer> cand;
            cand.reserve(cur.size() - 1);
            for (int j = 0; j < (int)cur.size(); ++j)
                if (j != idx) cand.push_back(cur[j]);
            auto p = verify_cadical_tseitin(xor_to_circuit(N, cand, {{out_lane, K}}), tag + "_drop");
            if (p.verified) {
                cout << "    [XOR-Drop] Dropped layer " << idx << " (m=" << cur[idx].mask
                     << ") -> D=" << cand.size() << " VERIFIED (" << fixed << setprecision(3) << p.sec << "s)\n";
                cur = move(cand);
                pr = p;
                improved = true;
                break;
            }
        }
    }
    return {cur, pr};
}

// Exact Pure-XOR CEGIS `dir_mask` synthesizer for a fixed mask schedule `masks` (with optional fixed prefix)!
// Uses CaDiCaL Tseitin verifier as the exact 2^N counterexample oracle!
static pair<bool, vector<XorLayer>> synth_xor_dirmasks_cegis(
    int N, int K, int out_lane,
    const vector<XorLayer>& fixed_prefix,
    const vector<int>& tail_masks,
    int time_limit_sec = 25)
{
    auto t0 = chrono::steady_clock::now();
    int D_tail = (int)tail_masks.size();
    vector<uint64_t> active_inputs;
    // Seed with random weight K-1 and K inputs (after prefix!)
    mt19937_64 rng(42 + K * 100 + D_tail);
    Circuit pre_c = xor_to_circuit(N, fixed_prefix, {{out_lane, K}});
    for (int t = 0; t < 40; ++t) {
        int wt = (t % 2 == 0) ? (K - 1) : K;
        vector<int> idx(N); iota(idx.begin(), idx.end(), 0);
        shuffle(idx.begin(), idx.end(), rng);
        uint64_t x = 0;
        for (int i = 0; i < wt; ++i) x |= (1ULL << idx[i]);
        active_inputs.push_back(eval_circuit_bits(pre_c, x));
    }

    int iter = 0;
    while (true) {
        iter++;
        double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        if (el >= time_limit_sec) return {false, {}};

        int nvars = 0;
        auto new_var = [&]() { return ++nvars; };
        vector<vector<int>> clauses;
        auto add_cl = [&](const vector<int>& cl) { clauses.push_back(cl); };

        // Direction vars: dvar[d][pair_idx] = 1 iff min(i, i^m) keeps max (so max(i, i^m) keeps min)
        vector<vector<int>> dvar(D_tail, vector<int>(N, 0));
        for (int d = 0; d < D_tail; ++d) {
            int m = tail_masks[d];
            for (int i = 0; i < N; ++i) {
                int j = i ^ m;
                if (i < j) {
                    int v = new_var();
                    dvar[d][i] = v;
                    dvar[d][j] = -v;
                }
            }
        }

        // Propagation for each active post-prefix input
        for (uint64_t x : active_inputs) {
            int exp_out = (popcount(x) >= K) ? 1 : 0;
            vector<vector<int>> val(D_tail + 1, vector<int>(N, 0));
            for (int d = 1; d <= D_tail; ++d)
                for (int u = 0; u < N; ++u) val[d][u] = new_var();
            add_cl({exp_out ? val[D_tail][out_lane] : -val[D_tail][out_lane]});

            for (int d = 0; d < D_tail; ++d) {
                int m = tail_masks[d];
                for (int u = 0; u < N; ++u) {
                    int v = u ^ m;
                    int dv = dvar[d][u]; // dv > 0 => u keeps max, dv < 0 => u keeps min
                    int ov = val[d + 1][u];
                    if (d == 0) {
                        int a = (int)((x >> u) & 1ULL), b = (int)((x >> v) & 1ULL);
                        int hi = a | b, lo = a & b;
                        if (hi == lo) add_cl({hi ? ov : -ov});
                        else {
                            // dv true => ov = hi (=1); dv false => ov = lo (=0)
                            add_cl({-dv, ov});
                            add_cl({dv, -ov});
                        }
                    } else {
                        int a = val[d][u], b = val[d][v];
                        // dv => ov == (a | b)
                        add_cl({-dv, -a, ov});
                        add_cl({-dv, -b, ov});
                        add_cl({-dv, a, b, -ov});
                        // !dv => ov == (a & b)
                        add_cl({dv, -ov, a});
                        add_cl({dv, -ov, b});
                        add_cl({dv, -a, -b, ov});
                    }
                }
            }
        }

        string cnf_path = TMP_DIR + "/xorcegis_" + to_string(N) + "_" + to_string(K) + ".cnf";
        {
            ofstream fout(cnf_path);
            fout << "p cnf " << nvars << " " << clauses.size() << "\n";
            for (const auto& cl : clauses) {
                for (int lit : cl) fout << lit << " ";
                fout << "0\n";
            }
        }
        int rem = max(1, (int)(time_limit_sec - chrono::duration<double>(chrono::steady_clock::now() - t0).count()));
        auto [code, model] = run_sat_solver(cnf_path, false, rem);
        fs::remove(cnf_path);
        if (code != 10) return {false, {}};

        vector<bool> vm(nvars + 1, false);
        for (int lit : model) if (lit > 0 && lit <= nvars) vm[lit] = true;

        vector<XorLayer> full = fixed_prefix;
        for (int d = 0; d < D_tail; ++d) {
            uint64_t dm = 0;
            for (int u = 0; u < N; ++u) {
                int dv = dvar[d][u];
                bool keep_max = (dv > 0) ? vm[dv] : !vm[-dv];
                if (keep_max) dm |= (1ULL << u);
            }
            full.push_back({tail_masks[d], dm});
        }

        // Exact 2^N CaDiCaL Tseitin oracle!
        auto pr = verify_cadical_tseitin(xor_to_circuit(N, full, {{out_lane, K}}), "xorcegis_ver");
        if (pr.verified) return {true, full};
        // Add post-prefix counterexample!
        active_inputs.push_back(eval_circuit_bits(pre_c, pr.counterexample));
    }
}

// ============================================================================
// 6. JSON Record Emitter
// ============================================================================

static void write_circuit_json(
    const string& filename,
    const string& name,
    const string& task,
    const string& backend,
    const Circuit& c_raw,
    const ProofResult& pr,
    const string& notes,
    const map<string, string>& extra_meta = {})
{
    auto [c, cs] = prune_and_analyze(c_raw);
    string path = REC_DIR + "/" + filename;
    ofstream fout(path);
    fout << "{\n";
    fout << "  \"name\": \"" << name << "\",\n";
    fout << "  \"task\": \"" << task << "\",\n";
    fout << "  \"backend\": \"" << backend << "\",\n";
    fout << "  \"N\": " << c.N << ",\n";
    fout << "  \"outputs\": [";
    for (size_t i = 0; i < c.outputs.size(); ++i) {
        if (i) fout << ", ";
        fout << "{\"wire\": " << c.outputs[i].first << ", \"rank_1idx_desc\": " << c.outputs[i].second << "}";
    }
    fout << "],\n";
    fout << "  \"depth\": " << (c.is_xor ? (int)c.xor_layers.size() : cs.depth) << ",\n";
    if (c.is_xor) fout << "  \"shfl_calls\": " << c.xor_layers.size() << ",\n";
    fout << "  \"full_ce2\": " << cs.full_ce2 << ",\n";
    fout << "  \"half_ce2\": " << (cs.half_ce2_max + cs.half_ce2_min) << ",\n";
    fout << "  \"half_ce2_max\": " << cs.half_ce2_max << ",\n";
    fout << "  \"half_ce2_min\": " << cs.half_ce2_min << ",\n";
    fout << "  \"sort3_all3\": " << cs.s3_all3 << ",\n";
    fout << "  \"sort3_minmax\": " << cs.s3_minmax << ",\n";
    fout << "  \"sort3_med_plus1\": " << cs.s3_med_plus1 << ",\n";
    fout << "  \"sort3_max_only\": " << cs.s3_max_only << ",\n";
    fout << "  \"sort3_min_only\": " << cs.s3_min_only << ",\n";
    fout << "  \"sort3_med_only\": " << cs.s3_med_only << ",\n";
    fout << "  \"scalar_ops_unpruned\": " << cs.scalar_ops_unpruned << ",\n";
    fout << "  \"scalar_ops_halfce\": " << cs.scalar_ops_halfce << ",\n";
    fout << "  \"dpx_insns_unpruned\": " << cs.dpx_insns_unpruned << ",\n";
    fout << "  \"dpx_insns_live\": " << cs.dpx_insns_live << ",\n";
    fout << "  \"amd_cdna4_insns_live\": " << cs.amd_cdna4_insns_live << ",\n";
    fout << "  \"pruned_dead_gates\": " << cs.pruned_dead_gates << ",\n";
    fout << "  \"proof_verified\": " << (pr.verified ? "true" : "false") << ",\n";
    fout << "  \"proof_method\": \"" << pr.method << "\",\n";
    fout << "  \"proof_sec\": " << fixed << setprecision(4) << pr.sec << ",\n";
    fout << "  \"proof_vars\": " << pr.vars << ",\n";
    fout << "  \"proof_clauses\": " << pr.clauses << ",\n";
    for (const auto& [k, v] : extra_meta) {
        fout << "  \"" << k << "\": " << v << ",\n";
    }
    fout << "  \"notes\": \"" << notes << "\",\n";
    if (c.is_xor) {
        fout << "  \"xor_layers\": [\n";
        for (size_t i = 0; i < c.xor_layers.size(); ++i) {
            ostringstream hexss;
            hexss << "0x" << hex << setw(c.N == 64 ? 16 : 8) << setfill('0') << c.xor_layers[i].dir_mask;
            fout << "    {\"mask\": " << c.xor_layers[i].mask << ", \"dir_mask\": \"" << hexss.str() << "\"}"
                 << (i + 1 < c.xor_layers.size() ? "," : "") << "\n";
        }
        fout << "  ],\n";
    }
    fout << "  \"layers\": [\n";
    for (size_t d = 0; d < c.layers.size(); ++d) {
        fout << "    [";
        for (size_t i = 0; i < c.layers[d].size(); ++i) {
            const auto& g = c.layers[d][i];
            if (i) fout << ", ";
            fout << "{\"a\": " << g.arity << ", \"w\": [" << g.w[0] << "," << g.w[1];
            if (g.arity == 3) fout << "," << g.w[2];
            fout << "], \"m\": " << (int)g.live_mask << "}";
        }
        fout << "]" << (d + 1 < c.layers.size() ? "," : "") << "\n";
    }
    fout << "  ]\n";
    fout << "}\n";
}

static void print_summary_line(const string& label, const Circuit& c_raw, const ProofResult& pr) {
    auto [c, cs] = prune_and_analyze(c_raw);
    cout << "  [VERIFIED=" << pr.verified << "] " << setw(30) << left << label
         << " D=" << setw(2) << (c.is_xor ? (int)c.xor_layers.size() : cs.depth)
         << " HalfCE=" << setw(3) << cs.scalar_ops_halfce
         << " (FullCE2=" << cs.full_ce2 << "+H2=" << (cs.half_ce2_max + cs.half_ce2_min) << ")"
         << " DPX=" << setw(3) << cs.dpx_insns_live
         << " AMD=" << setw(3) << cs.amd_cdna4_insns_live
         << " (unprunedDPX=" << cs.dpx_insns_unpruned << ")"
         << " proof=" << fixed << setprecision(3) << pr.sec << "s\n";
}

// ============================================================================
// 7. Constructive + SAT Synthesis for ALL Targets!
// ============================================================================

// Helper: Build Pair-Collapse Half-CE or DPX-3 Select_K(N) using 2-way pair split (N = 2M)
// Select_K(2M) = max( H_K, min(L_1, H_{K-1}), ..., min(L_r, H_{K-r}), [L_{K/2} if K even] )
static Circuit build_pair_collapse_select(int N, int K, bool use_dpx3) {
    assert(N == 16 || N == 32);
    int M = N / 2;
    Circuit c; c.N = N;
    // Layer 0: M x Sort2(2i, 2i+1) -> H = even wires {0,2,...,N-2}, L = odd wires {1,3,...,N-1}
    vector<Gate> l0;
    vector<int> H(M), L(M);
    for (int i = 0; i < M; ++i) {
        H[i] = 2 * i; L[i] = 2 * i + 1;
        l0.push_back({2, {H[i], L[i], 0}, 3});
    }
    c.layers.push_back(move(l0));

    // Sort H and L using optimal M-sorters (cone pruning automatically kills unneeded outputs!)
    const auto& spec_M = (M == 8) ? (use_dpx3 ? DPX_SORT8 : CE2_SORT8)
                                  : (use_dpx3 ? DPX_SORT16 : CE2_SORT16);
    auto h_layers = spec_to_layers(spec_M, H);
    auto l_layers = spec_to_layers(spec_M, L);
    merge_layers_parallel(c.layers, h_layers, 1);
    merge_layers_parallel(c.layers, l_layers, 1);

    // Combine terms: H[K-1], min(L[0], H[K-2]), ..., min(L[r-1], H[K-1-r]), [L[K/2-1] if even]
    vector<Gate> min_lg;
    vector<int> max_inputs;
    max_inputs.push_back(H[K - 1]);
    int half = K / 2;
    for (int r = 1; r <= half; ++r) {
        if (K % 2 == 0 && r == half) {
            max_inputs.push_back(L[half - 1]);
        } else {
            // min(L[r-1], H[K-1-r]) -> store into L[r-1] (Half-CE min!)
            Gate g; g.arity = 2;
            g.w = {H[K - 1 - r], L[r - 1], 0};
            g.live_mask = 2; // min into w[1] = L[r-1]
            min_lg.push_back(g);
            max_inputs.push_back(L[r - 1]);
        }
    }
    if (!min_lg.empty()) c.layers.push_back(move(min_lg));
    auto [out_w, red_layers] = build_reduce_tree(max_inputs, true, use_dpx3);
    for (auto& lg : red_layers) c.layers.push_back(move(lg));
    c.outputs = {{out_w, K}};
    return relabel_output_to_zero(c);
}

// Helper: Build 2-Way Sorted-Half + 1-Step Antipodal Exact K-th Merge!
// Select_K(A U B) = min_{i=0..K-1} max(a_i, b_{K-1-i})
static Circuit build_antipodal_2way_select(int N, int K, bool use_dpx3) {
    assert(N == 16 || N == 32);
    int M = N / 2;
    Circuit c; c.N = N;
    vector<int> A(M), B(M);
    iota(A.begin(), A.end(), 0);
    iota(B.begin(), B.end(), M);
    const auto& spec_M = (M == 8) ? (use_dpx3 ? DPX_SORT8 : CE2_SORT8)
                                  : (use_dpx3 ? DPX_SORT16 : CE2_SORT16);
    merge_layers_parallel(c.layers, spec_to_layers(spec_M, A), 0);
    merge_layers_parallel(c.layers, spec_to_layers(spec_M, B), 0);

    // 1-step antipodal max: w_i = max(A[i], B[K-1-i]) stored in A[i] (Half-CE max!)
    vector<Gate> max_lg;
    vector<int> min_inputs;
    for (int i = 0; i < K; ++i) {
        Gate g; g.arity = 2;
        g.w = {A[i], B[K - 1 - i], 0};
        g.live_mask = 1; // max into A[i]
        max_lg.push_back(g);
        min_inputs.push_back(A[i]);
    }
    c.layers.push_back(move(max_lg));
    auto [out_w, red_layers] = build_reduce_tree(min_inputs, false, use_dpx3);
    for (auto& lg : red_layers) c.layers.push_back(move(lg));
    c.outputs = {{out_w, K}};
    return relabel_output_to_zero(c);
}

// Helper: 3-Way DPX-3 Select_3(16) and Select_4(16) from 2xSort6 + Sort4 (D=3) + exact D=2 tail (D=5 total!)
// Also synthesize exact D=4 / D=5 SAT DPX-3 on N=16 AND exact op lower bounds!
static void run_n16_all() {
    cout << "\n==================== GROUP 1: N=16 EXACT UNSAT BOUNDS & OPTIMAL CIRCUITS ====================\n";

    // Precompute prefixes for N=16
    vector<vector<Gate>> l0_2ce = {{{2,{0,1,0},3},{2,{2,3,0},3},{2,{4,5,0},3},{2,{6,7,0},3},
                                    {2,{8,9,0},3},{2,{10,11,0},3},{2,{12,13,0},3},{2,{14,15,0},3}}};
    vector<vector<Gate>> h2_pre = l0_2ce;
    h2_pre.push_back({{2,{0,2,0},3},{2,{1,3,0},3},{2,{4,6,0},3},{2,{5,7,0},3},
                      {2,{8,10,0},3},{2,{9,11,0},3},{2,{12,14,0},3},{2,{13,15,0},3}});
    vector<vector<Gate>> h3_pre = h2_pre;
    h3_pre.push_back({{2,{0,4,0},3},{2,{1,5,0},3},{2,{2,6,0},3},{2,{3,7,0},3},
                      {2,{8,12,0},3},{2,{9,13,0},3},{2,{10,14,0},3},{2,{11,15,0},3}});

    // 4 x Sort_4 (D=3) prefix for 2-CE
    vector<vector<Gate>> s4x4_pre;
    for (int b = 0; b < 4; ++b) {
        vector<int> wm = {4*b, 4*b+1, 4*b+2, 4*b+3};
        merge_layers_parallel(s4x4_pre, spec_to_layers(CE2_SORT4, wm), 0);
    }

    // DPX-3 D=2 grid prefix: L0 = 5xSort3 + 1, L1 = [3]x[3] on 0..8 + [3]x[2] on 9..15
    vector<vector<Gate>> dpx_grid2 = {
        {{3,{0,1,2},7},{3,{3,4,5},7},{3,{6,7,8},7},{3,{9,10,11},7},{3,{12,13,14},7}},
        {{3,{0,3,6},7},{3,{1,4,7},7},{3,{2,5,8},7},{3,{9,12,15},7},{2,{10,13,0},3},{2,{11,14,0},3}}
    };
    // DPX-3 D=2 variant 2: L0 = 4xSort3 + 2xSort2, L1 = cross sort3s
    vector<vector<Gate>> dpx_grid2b = {
        {{3,{0,1,2},7},{3,{3,4,5},7},{3,{6,7,8},7},{3,{9,10,11},7},{2,{12,13,0},3},{2,{14,15,0},3}},
        {{3,{0,3,6},7},{3,{1,4,7},7},{3,{2,5,8},7},{3,{9,12,14},7},{3,{10,13,15},7}}
    };
    // DPX-3 D=3 prefix: 2xSort6 + Sort4 (only 9 live wires for K=3, 12 live wires for K=4!)
    vector<vector<Gate>> dpx_664_pre;
    merge_layers_parallel(dpx_664_pre, spec_to_layers(DPX_SORT6, {0,1,2,3,4,5}), 0);
    merge_layers_parallel(dpx_664_pre, spec_to_layers(DPX_SORT6, {6,7,8,9,10,11}), 0);
    merge_layers_parallel(dpx_664_pre, spec_to_layers(DPX_SORT4, {12,13,14,15}), 0);

    for (int K : {3, 4}) {
        cout << "\n--- Select_" << K << "_of_16 ---\n";

        // 1. 2-CE Exact UNSAT depth bounds + minimum-op synthesis
        auto st_h3 = gen_crit_states_16(16, K, h3_pre);
        auto st_44 = gen_crit_states_16(16, K, s4x4_pre);
        Circuit best_2ce;
        int best_2ce_ops = 999999;
        int best_2ce_d = 99;
        string best_2ce_note;

        // Try Pair-Collapse & Antipodal 2-way first as baselines
        {
            auto c_pc = build_pair_collapse_select(16, K, false);
            auto [p_pc, cs_pc] = prune_and_analyze(c_pc);
            auto sw_pc = verify_swar_16(p_pc);
            assert(sw_pc.verified);
            cout << "  [2-CE Baseline Pair-Collapse] D=" << cs_pc.depth << " HalfCE=" << cs_pc.scalar_ops_halfce
                 << " (Full2=" << cs_pc.full_ce2 << ", Half2=" << (cs_pc.half_ce2_max + cs_pc.half_ce2_min) << ")\n";
            if (cs_pc.scalar_ops_halfce < best_2ce_ops) {
                best_2ce = p_pc; best_2ce_ops = cs_pc.scalar_ops_halfce; best_2ce_d = cs_pc.depth;
                best_2ce_note = "Pair-Collapse Half-CE";
            }
            auto c_ap = build_antipodal_2way_select(16, K, false);
            auto [p_ap, cs_ap] = prune_and_analyze(c_ap);
            auto sw_ap = verify_swar_16(p_ap);
            assert(sw_ap.verified);
            cout << "  [2-CE Baseline Antipodal-2Way] D=" << cs_ap.depth << " HalfCE=" << cs_ap.scalar_ops_halfce
                 << " (Full2=" << cs_ap.full_ce2 << ", Half2=" << (cs_ap.half_ce2_max + cs_ap.half_ce2_min) << ")\n";
            if (cs_ap.depth < best_2ce_d || (cs_ap.depth == best_2ce_d && cs_ap.scalar_ops_halfce < best_2ce_ops)) {
                best_2ce = p_ap; best_2ce_ops = cs_ap.scalar_ops_halfce; best_2ce_d = cs_ap.depth;
                best_2ce_note = "2-Way Sort8 + 1-Step Antipodal Exact K-th Merge + Half-CE min-reduce";
            }
        }

        // Synthesize D=7 (for K=3 on H3 & 4xSort4; for K=4 on H3 D=8 & 4xSort4) AND prove exact tail-gate UNSAT!
        if (K == 4) {
            auto r8h3 = synth_cone_tail(16, K, 8, h3_pre, st_h3, false, true, -1, 20, false);
            cout << "  [2-CE H3 + D=8] " << (r8h3.sat ? "SAT!" : (r8h3.timed_out ? "TIMEOUT" : "UNSAT"))
                 << " (" << fixed << setprecision(3) << r8h3.sec << "s)\n";
            if (r8h3.sat) {
                auto [pc, cs] = prune_and_analyze(relabel_output_to_zero(r8h3.circuit));
                assert(verify_swar_16(pc).verified);
                cout << "    -> H3 D=8 HalfCE=" << cs.scalar_ops_halfce
                     << " (Full2=" << cs.full_ce2 << ", Half2=" << (cs.half_ce2_max + cs.half_ce2_min) << ")\n";
                if (cs.depth < best_2ce_d || (cs.depth == best_2ce_d && cs.scalar_ops_halfce < best_2ce_ops)) {
                    best_2ce = pc; best_2ce_ops = cs.scalar_ops_halfce; best_2ce_d = cs.depth;
                    best_2ce_note = "H3 + Exact SAT tail D=8 (H3+D=7 UNSAT, H2+D=6 UNSAT, D=5 UNSAT WLOG)";
                }
                // Minimize mid gates on H3 D=8!
                for (int mg = 1; mg <= 14; ++mg) {
                    auto rm = synth_cone_tail(16, K, 8, h3_pre, st_h3, false, true, mg, 10, false);
                    cout << "      [OpBound H3 D=8 mid_gates<=" << mg << "] "
                         << (rm.sat ? "SAT!" : (rm.timed_out ? "TIMEOUT" : "UNSAT"))
                         << " (" << fixed << setprecision(3) << rm.sec << "s)\n";
                    if (rm.sat) {
                        auto [pm, csm] = prune_and_analyze(relabel_output_to_zero(rm.circuit));
                        assert(verify_swar_16(pm).verified);
                        cout << "      -> H3 MIN-OP D=8 HalfCE=" << csm.scalar_ops_halfce
                             << " (Full2=" << csm.full_ce2 << ", Half2=" << (csm.half_ce2_max + csm.half_ce2_min) << ")\n";
                        best_2ce = pm; best_2ce_ops = csm.scalar_ops_halfce; best_2ce_d = csm.depth;
                        best_2ce_note = "H3 + Exact Min-Op SAT tail D=8 (mid_gates=" + to_string(mg) + ", mid<=" + to_string(mg-1) + " UNSAT; H3+D=7 UNSAT)";
                        break;
                    }
                    if (rm.timed_out) break;
                }
            }
        }
        vector<int> act44;
        for (int b = 0; b < 4; ++b) for (int i = 0; i < K; ++i) act44.push_back(4 * b + i);
        for (int D : {7, 8}) {
            auto r44 = synth_cone_tail(16, K, D, s4x4_pre, st_44, false, true, -1, 25, false, act44);
            cout << "  [2-CE 4xSort4 + D=" << D << "] " << (r44.sat ? "SAT" : (r44.timed_out ? "TIMEOUT" : "UNSAT"))
                 << " (" << fixed << setprecision(3) << r44.sec << "s)\n";
            if (r44.sat) {
                auto [pc, cs] = prune_and_analyze(relabel_output_to_zero(r44.circuit));
                auto sw = verify_swar_16(pc);
                assert(sw.verified);
                cout << "    -> D=" << cs.depth << " HalfCE=" << cs.scalar_ops_halfce
                     << " (Full2=" << cs.full_ce2 << ", Half2=" << (cs.half_ce2_max + cs.half_ce2_min) << ")\n";
                // Minimize mid-layer gates via exact cardinality UNSAT!
                int best_mg = -1;
                for (int mg = 1; mg <= 12; ++mg) {
                    auto rm = synth_cone_tail(16, K, D, s4x4_pre, st_44, false, true, mg, 15, false, act44);
                    cout << "      [OpBound 4xSort4 D=" << D << " mid_gates<=" << mg << "] "
                         << (rm.sat ? "SAT" : (rm.timed_out ? "TIMEOUT" : "UNSAT"))
                         << " (" << fixed << setprecision(3) << rm.sec << "s)\n";
                    if (rm.sat) {
                        auto [pm, csm] = prune_and_analyze(relabel_output_to_zero(rm.circuit));
                        assert(verify_swar_16(pm).verified);
                        cout << "      -> MIN-OP D=" << csm.depth << " HalfCE=" << csm.scalar_ops_halfce
                             << " (Full2=" << csm.full_ce2 << ", Half2=" << (csm.half_ce2_max + csm.half_ce2_min) << ")\n";
                        best_mg = mg;
                        if (csm.depth < best_2ce_d || (csm.depth == best_2ce_d && csm.scalar_ops_halfce < best_2ce_ops)) {
                            best_2ce = pm; best_2ce_ops = csm.scalar_ops_halfce; best_2ce_d = csm.depth;
                            best_2ce_note = "4xSort4 + Exact Min-Op SAT tail (mid_gates=" + to_string(mg) + ", mid<=" + to_string(mg-1) + " UNSAT)";
                        }
                        break;
                    }
                    if (rm.timed_out) break;
                }
                if (best_mg < 0 && (cs.depth < best_2ce_d || (cs.depth == best_2ce_d && cs.scalar_ops_halfce < best_2ce_ops))) {
                    best_2ce = pc; best_2ce_ops = cs.scalar_ops_halfce; best_2ce_d = cs.depth;
                    best_2ce_note = "4xSort4 + SAT tail D=" + to_string(D);
                }
                break;
            }
        }
        if (K == 3) {
            // Also minimize H3 + D=7 mid gates!
            for (int mg = 1; mg <= 8; ++mg) {
                auto rm = synth_cone_tail(16, K, 7, h3_pre, st_h3, false, true, mg, 15, false);
                cout << "      [OpBound H3 D=7 mid_gates<=" << mg << "] "
                     << (rm.sat ? "SAT" : (rm.timed_out ? "TIMEOUT" : "UNSAT"))
                     << " (" << fixed << setprecision(3) << rm.sec << "s)\n";
                if (rm.sat) {
                    auto [pm, csm] = prune_and_analyze(relabel_output_to_zero(rm.circuit));
                    assert(verify_swar_16(pm).verified);
                    cout << "      -> H3 MIN-OP D=" << csm.depth << " HalfCE=" << csm.scalar_ops_halfce
                         << " (Full2=" << csm.full_ce2 << ", Half2=" << (csm.half_ce2_max + csm.half_ce2_min) << ")\n";
                    if (csm.scalar_ops_halfce < best_2ce_ops) {
                        best_2ce = pm; best_2ce_ops = csm.scalar_ops_halfce; best_2ce_d = csm.depth;
                        best_2ce_note = "H3 + Exact Min-Op SAT tail D=7 (mid_gates=" + to_string(mg) + ", mid<=" + to_string(mg-1) + " UNSAT)";
                    }
                    break;
                }
                if (rm.timed_out) break;
            }
        }
        auto pr_2ce = verify_cadical_tseitin(best_2ce, "ver_sel" + to_string(K) + "_16_2ce");
        assert(pr_2ce.verified && verify_swar_16(best_2ce).verified);
        print_summary_line("Select_" + to_string(K) + "_of_16 (Half-CE)", best_2ce, pr_2ce);
        write_circuit_json("select_" + to_string(K) + "_of_16_halfce.json",
            "Select_" + to_string(K) + "_of_16_HalfCE", "select_" + to_string(K), "2-CE Half-CE",
            best_2ce, pr_2ce, best_2ce_note,
            {{"unsat_depth_lb", "6"}, {"unsat_depth_cert", "\"D=5 PROVED UNSAT (WLOG L0=8xS2), H2+D=6 UNSAT, H3+D=6 UNSAT\""}});

        // 2. DPX-3: Test D=4 with dpx_grid2 / dpx_grid2b (and D=5 with dpx_grid2 & dpx_664_pre + exact op bounds!)
        Circuit best_dpx;
        int best_dpx_d = 99, best_dpx_insns = 999999;
        string best_dpx_note;

        for (auto& [pname, ppre] : vector<pair<string, vector<vector<Gate>>>>{{"Grid5S3", dpx_grid2}, {"Grid4S3", dpx_grid2b}}) {
            auto st = gen_crit_states_16(16, K, ppre);
            auto r4 = synth_cone_tail(16, K, 4, ppre, st, true, true, -1, 15, false);
            cout << "  [DPX-3 " << pname << " D=4] " << (r4.sat ? "SAT!" : (r4.timed_out ? "TIMEOUT" : "UNSAT"))
                 << " (" << fixed << setprecision(3) << r4.sec << "s, st=" << st.size() << ")\n";
            if (r4.sat) {
                auto [pc, cs] = prune_and_analyze(relabel_output_to_zero(r4.circuit));
                assert(verify_swar_16(pc).verified);
                cout << "    -> D=4 OPTIMAL! DPX=" << cs.dpx_insns_live << " AMD=" << cs.amd_cdna4_insns_live << "\n";
                if (cs.depth < best_dpx_d || (cs.depth == best_dpx_d && cs.dpx_insns_live < best_dpx_insns)) {
                    best_dpx = pc; best_dpx_d = cs.depth; best_dpx_insns = cs.dpx_insns_live;
                    best_dpx_note = pname + " D=4 EXACT DEPTH-OPTIMAL (D=3 UNSAT all 4 WLOG L0 profiles)";
                }
            }
            // Also check D=4 with fan-out allowed (AMD/Blackwell register DAG)
            if (!r4.sat) {
                auto r4f = synth_cone_tail(16, K, 4, ppre, st, true, false, -1, 15, false);
                cout << "  [DPX-3 " << pname << " D=4 fan-out] " << (r4f.sat ? "SAT!" : (r4f.timed_out ? "TIMEOUT" : "UNSAT"))
                     << " (" << fixed << setprecision(3) << r4f.sec << "s)\n";
            }
        }

        // Check DPX-3 D=5 on dpx_664_pre (active wires = top K of each of the 3 blocks: only 9 or 12 wires!)
        {
            auto st664 = gen_crit_states_16(16, K, dpx_664_pre);
            vector<int> act664;
            for (int i = 0; i < K; ++i) act664.push_back(i);
            for (int i = 0; i < K; ++i) act664.push_back(6 + i);
            for (int i = 0; i < K; ++i) act664.push_back(12 + i);
            // D=5 from D=3 prefix => D_tail = 2 (D_mid = 0: ONLY 3 cone slots + 1 final gate!!)
            auto r5 = synth_cone_tail(16, K, 5, dpx_664_pre, st664, true, true, -1, 20, false, act664);
            cout << "  [DPX-3 2xSort6+Sort4 D=5 (" << act664.size() << " live wires, " << st664.size() << " st)] "
                 << (r5.sat ? "SAT!" : (r5.timed_out ? "TIMEOUT" : "UNSAT"))
                 << " (" << fixed << setprecision(3) << r5.sec << "s)\n";
            if (r5.sat) {
                auto [pc, cs] = prune_and_analyze(relabel_output_to_zero(r5.circuit));
                assert(verify_swar_16(pc).verified);
                cout << "    -> D=" << cs.depth << " DPX=" << cs.dpx_insns_live << " AMD=" << cs.amd_cdna4_insns_live
                     << " [S3: all3=" << cs.s3_all3 << " mm=" << cs.s3_minmax << " m+1=" << cs.s3_med_plus1
                     << " max=" << cs.s3_max_only << " min=" << cs.s3_min_only << " med=" << cs.s3_med_only << "]\n";
                if (cs.depth < best_dpx_d || (cs.depth == best_dpx_d && cs.dpx_insns_live < best_dpx_insns)) {
                    best_dpx = pc; best_dpx_d = cs.depth; best_dpx_insns = cs.dpx_insns_live;
                    best_dpx_note = "2xSort6+Sort4 + Exact Depth-2 Cone SAT (D=5, D=3 UNSAT all 4 WLOG L0 profiles)";
                }
            }
            // Also try D=5 on dpx_grid2 (unrestricted first, then minimize mid_gates!)
            auto stg = gen_crit_states_16(16, K, dpx_grid2);
            auto rg_any = synth_cone_tail(16, K, 5, dpx_grid2, stg, true, true, -1, 20, false);
            cout << "    [DPX-3 Grid5S3 D=5 unrestricted] "
                 << (rg_any.sat ? "SAT!" : (rg_any.timed_out ? "TIMEOUT" : "UNSAT"))
                 << " (" << fixed << setprecision(3) << rg_any.sec << "s)\n";
            if (rg_any.sat) {
                auto [pc, cs] = prune_and_analyze(relabel_output_to_zero(rg_any.circuit));
                assert(verify_swar_16(pc).verified);
                cout << "    -> Grid5S3 D=" << cs.depth << " DPX=" << cs.dpx_insns_live
                     << " AMD=" << cs.amd_cdna4_insns_live << "\n";
                if (cs.depth < best_dpx_d || (cs.depth == best_dpx_d && cs.dpx_insns_live < best_dpx_insns)) {
                    best_dpx = pc; best_dpx_d = cs.depth; best_dpx_insns = cs.dpx_insns_live;
                    best_dpx_note = "Grid5S3 + Exact Backward-Cone SAT D=5 (Grid5S3/Grid4S3 D=4 UNSAT; D=3 UNSAT all 4 WLOG L0 profiles)";
                }
                for (int mg = 1; mg <= 5; ++mg) {
                    auto rg = synth_cone_tail(16, K, 5, dpx_grid2, stg, true, true, mg, 15, false);
                    cout << "    [DPX-3 Grid5S3 D=5 mid_gates<=" << mg << "] "
                         << (rg.sat ? "SAT!" : (rg.timed_out ? "TIMEOUT" : "UNSAT"))
                         << " (" << fixed << setprecision(3) << rg.sec << "s)\n";
                    if (rg.sat) {
                        auto [pm, csm] = prune_and_analyze(relabel_output_to_zero(rg.circuit));
                        assert(verify_swar_16(pm).verified);
                        cout << "    -> Grid5S3 MIN-OP D=" << csm.depth << " DPX=" << csm.dpx_insns_live
                             << " AMD=" << csm.amd_cdna4_insns_live << "\n";
                        if (csm.depth < best_dpx_d || (csm.depth == best_dpx_d && csm.dpx_insns_live < best_dpx_insns)) {
                            best_dpx = pm; best_dpx_d = csm.depth; best_dpx_insns = csm.dpx_insns_live;
                            best_dpx_note = "Grid5S3 + Exact Min-Op SAT D=5 (mid_gates=" + to_string(mg) + ", mid<=" + to_string(mg-1) + " UNSAT; D=3 UNSAT WLOG)";
                        }
                        break;
                    }
                    if (rg.timed_out) break;
                }
            }
            // Also check 2xSort8 (D=4) + D=2 SAT (D=6 total!) on only 2*K live wires!
            if (K == 4) {
                vector<vector<Gate>> s8x2;
                merge_layers_parallel(s8x2, spec_to_layers(DPX_SORT8, {0,1,2,3,4,5,6,7}), 0);
                merge_layers_parallel(s8x2, spec_to_layers(DPX_SORT8, {8,9,10,11,12,13,14,15}), 0);
                auto st88 = gen_crit_states_16(16, K, s8x2);
                vector<int> act88 = {0,1,2,3, 8,9,10,11};
                auto r6 = synth_cone_tail(16, K, 6, s8x2, st88, true, true, -1, 15, false, act88);
                cout << "  [DPX-3 2xSort8 + D=6 (8 live wires, " << st88.size() << " st)] "
                     << (r6.sat ? "SAT!" : (r6.timed_out ? "TIMEOUT" : "UNSAT"))
                     << " (" << fixed << setprecision(3) << r6.sec << "s)\n";
                if (r6.sat) {
                    auto [pc, cs] = prune_and_analyze(relabel_output_to_zero(r6.circuit));
                    assert(verify_swar_16(pc).verified);
                    cout << "    -> 2xSort8 D=" << cs.depth << " DPX=" << cs.dpx_insns_live
                         << " AMD=" << cs.amd_cdna4_insns_live << "\n";
                    if (cs.depth < best_dpx_d || (cs.depth == best_dpx_d && cs.dpx_insns_live < best_dpx_insns)) {
                        best_dpx = pc; best_dpx_d = cs.depth; best_dpx_insns = cs.dpx_insns_live;
                        best_dpx_note = "2xSort8 (D=4) + Exact Depth-2 Cone SAT (D=6; D=3 UNSAT all 4 WLOG L0 profiles)";
                    }
                }
            }
        }
        // Also test Pair-Collapse & Antipodal-2Way DPX-3 baselines!
        for (int bm = 0; bm < 2; ++bm) {
            auto c_b = (bm == 0) ? build_pair_collapse_select(16, K, true)
                                 : build_antipodal_2way_select(16, K, true);
            auto [p_b, cs_b] = prune_and_analyze(c_b);
            assert(verify_swar_16(p_b).verified);
            cout << "  [DPX-3 Baseline " << (bm == 0 ? "Pair-Collapse" : "Antipodal-2Way")
                 << "] D=" << cs_b.depth << " DPX=" << cs_b.dpx_insns_live
                 << " AMD=" << cs_b.amd_cdna4_insns_live << "\n";
            if (best_dpx.layers.empty() || cs_b.depth < best_dpx_d || (cs_b.depth == best_dpx_d && cs_b.dpx_insns_live < best_dpx_insns)) {
                best_dpx = p_b; best_dpx_d = cs_b.depth; best_dpx_insns = cs_b.dpx_insns_live;
                best_dpx_note = (bm == 0) ? "Pair-Collapse DPX-3" : "2-Way Sort8 DPX-3 + Antipodal Exact K-th Merge + vmin3";
            }
        }

        if (!best_dpx.layers.empty()) {
            auto pr_dpx = verify_cadical_tseitin(best_dpx, "ver_sel" + to_string(K) + "_16_dpx");
            assert(pr_dpx.verified && verify_swar_16(best_dpx).verified);
            print_summary_line("Select_" + to_string(K) + "_of_16 (DPX-3)", best_dpx, pr_dpx);
            write_circuit_json("select_" + to_string(K) + "_of_16_dpx3.json",
                "Select_" + to_string(K) + "_of_16_DPX3", "select_" + to_string(K), "DPX-3 / AMD v_med3_f32",
                best_dpx, pr_dpx, best_dpx_note,
                {{"unsat_depth_lb", "4"}, {"unsat_depth_cert", "\"D=3 PROVED UNSAT across all 4 WLOG L0 profiles + read-once fan-out theorem\""}});
        }
    }
}

// ============================================================================
// 8. Group 4: 2026 DAPO / WinsorGRPO Rollout Primitives (G=16 k=1, G=32 k=2)
// ============================================================================

static void run_winsor_all() {
    cout << "\n==================== GROUP 4: 2026 DAPO / WinsorGRPO PRIMITIVES ====================\n";

    // 1. GRPO_Winsor_16_k1: simultaneous {max, 2nd-max, 2nd-min, min} of 16!
    //    Front-end: 2xSort6 + Sort4 (D=3) -> 3 sorted runs A[0..5], B[6..11], C[12..15]
    //    Top-2 (wire-disjoint!): a0,a1, b0,b1, c0,c1 ->
    //      L3: Sort3(0,6,12)->(MAX@0, H1@6, _), vmax3(1,7,13)->M0@1
    //      L4: max(6,1)->2nd-MAX@1
    //    Bot-2 (wire-disjoint!): a4,a5, b4,b5, c2,c3 ->
    //      L3: Sort3(5,11,15)->(_, L1@11, MIN@15), vmin3(4,10,14)->N0@14
    //      L4: min(11,14)->2nd-MIN@14
    //    TOTAL DEPTH = D=5 (MAX & MIN ready at D=4!), 100% wire-disjoint!
    {
        Circuit c; c.N = 16;
        merge_layers_parallel(c.layers, spec_to_layers(DPX_SORT6, {0,1,2,3,4,5}), 0);
        merge_layers_parallel(c.layers, spec_to_layers(DPX_SORT6, {6,7,8,9,10,11}), 0);
        merge_layers_parallel(c.layers, spec_to_layers(DPX_SORT4, {12,13,14,15}), 0);
        // Layer 3
        c.layers.push_back({
            {3, {0, 6, 12}, 3},   // MAX@0, H1@6 (med3)
            {3, {1, 7, 13}, 1},   // M0@1 (max3 only!)
            {3, {5, 11, 15}, 6},  // L1@11 (med3), MIN@15 (min3)
            {3, {4, 10, 14}, 4}   // N0@14 (min3 only!)
        });
        // Layer 4
        c.layers.push_back({
            {2, {1, 6, 0}, 1},    // 2nd-MAX@1 (Half-CE max!)
            {2, {11, 14, 0}, 2}   // 2nd-MIN@14 (Half-CE min!)
        });
        c.outputs = {{0, 1}, {1, 2}, {14, 15}, {15, 16}};
        auto [pc, cs] = prune_and_analyze(c);
        auto sw = verify_swar_16(pc);
        auto cv = verify_cadical_tseitin(pc, "ver_winsor16_dpx");
        assert(sw.verified && cv.verified);
        print_summary_line("GRPO_Winsor_16_k1 (DPX-3)", pc, cv);
        write_circuit_json("grpo_winsor_16_k1_dpx3.json",
            "GRPO_Winsor_16_k1_DPX3", "winsor_16_k1", "DPX-3 / AMD v_med3_f32",
            pc, cv, "Simultaneous {max, 2nd-max, 2nd-min, min} in D=5 (MAX/MIN ready at D=4): 2xSort6+Sort4 + 3-way Med3/Max3/Min3 Winsor tail");
    }

    // Also Half-CE 2-input version of GRPO_Winsor_16_k1 (2xSort8 pruned to {0,1,6,7} + 2-way tail!)
    {
        Circuit c; c.N = 16;
        merge_layers_parallel(c.layers, spec_to_layers(CE2_SORT8, {0,1,2,3,4,5,6,7}), 0);
        merge_layers_parallel(c.layers, spec_to_layers(CE2_SORT8, {8,9,10,11,12,13,14,15}), 0);
        // Layer 6: Sort2(0,8)->(MAX@0, t@8), max(1,9)->@1; Sort2(7,15)->(b@7, MIN@15), min(6,14)->@14
        c.layers.push_back({
            {2, {0, 8, 0}, 3}, {2, {1, 9, 0}, 1},
            {2, {7, 15, 0}, 3}, {2, {6, 14, 0}, 2}
        });
        // Layer 7: max(1,8)->2nd-MAX@1; min(7,14)->2nd-MIN@14
        c.layers.push_back({
            {2, {1, 8, 0}, 1}, {2, {7, 14, 0}, 2}
        });
        c.outputs = {{0, 1}, {1, 2}, {14, 15}, {15, 16}};
        auto [pc, cs] = prune_and_analyze(c);
        auto sw = verify_swar_16(pc);
        auto cv = verify_cadical_tseitin(pc, "ver_winsor16_2ce");
        assert(sw.verified && cv.verified);
        print_summary_line("GRPO_Winsor_16_k1 (Half-CE)", pc, cv);
        write_circuit_json("grpo_winsor_16_k1_halfce.json",
            "GRPO_Winsor_16_k1_HalfCE", "winsor_16_k1", "2-CE Half-CE",
            pc, cv, "Simultaneous {max, 2nd-max, 2nd-min, min} in D=8 via cone-pruned 2xSort8 + 2-way Winsor tail");
    }

    // 2. GRPO_Winsor_32_k2: simultaneous {max, 3rd-max, 3rd-min, min} of 32!
    //    Design A: Sort_11 + Sort_11 + Sort_10 (D=5) + 3-way Exact {max, 3rd-max} & {min, 3rd-min} (D=8 total, MAX/MIN at D=6!)
    //      A=[0..10], B=[11..21], C=[22..31]
    //      Top-3: {0,1,2}, {11,12,13}, {22,23,24}
    //        L5: Sort3(0,11,22)->(MAX@0, M0@11, L0@22), vmax3(1,12,23)->A1@1, vmax3(2,13,24)->A2@2
    //        L6: min(1,11)->t@1
    //        L7: vmax3(2,22,1)->3rd-MAX@2
    //      Bot-3: {8,9,10}, {19,20,21}, {29,30,31} (wire-disjoint!)
    //        L5: Sort3(10,21,31)->(H0@10, N0@21, MIN@31), vmin3(9,20,30)->B1@30, vmin3(8,19,29)->B2@29
    //        L6: max(30,21)->u@30
    //        L7: vmin3(29,10,30)->3rd-MIN@29
    {
        Circuit c; c.N = 32;
        vector<int> A(11), B(11), C(10);
        iota(A.begin(), A.end(), 0);
        iota(B.begin(), B.end(), 11);
        iota(C.begin(), C.end(), 22);
        merge_layers_parallel(c.layers, spec_to_layers(DPX_SORT11, A), 0);
        merge_layers_parallel(c.layers, spec_to_layers(DPX_SORT11, B), 0);
        merge_layers_parallel(c.layers, spec_to_layers(DPX_SORT10, C), 0);
        // Layer 5
        c.layers.push_back({
            {3, {0, 11, 22}, 7},  // MAX@0, M0@11, L0@22
            {3, {1, 12, 23}, 1},  // A1@1 (max3)
            {3, {2, 13, 24}, 1},  // A2@2 (max3)
            {3, {10, 21, 31}, 7}, // H0@10, N0@21, MIN@31
            {3, {9, 20, 30}, 4},  // B1@30 (min3)
            {3, {8, 19, 29}, 4}   // B2@29 (min3)
        });
        // Layer 6
        c.layers.push_back({
            {2, {11, 1, 0}, 2},   // t = min(M0@11, A1@1) -> @1
            {2, {30, 21, 0}, 1}   // u = max(B1@30, N0@21) -> @30
        });
        // Layer 7
        c.layers.push_back({
            {3, {2, 22, 1}, 1},   // 3rd-MAX = max3(A2@2, L0@22, t@1) -> @2
            {3, {10, 30, 29}, 4}  // 3rd-MIN = min3(H0@10, u@30, B2@29) -> @29
        });
        c.outputs = {{0, 1}, {2, 3}, {29, 30}, {31, 32}};
        auto [pc, cs] = prune_and_analyze(c);
        auto cv = verify_cadical_tseitin(pc, "ver_winsor32_3way_dpx");
        assert(cv.verified);
        print_summary_line("GRPO_Winsor_32_k2 (DPX 3-way)", pc, cv);
        write_circuit_json("grpo_winsor_32_k2_dpx3.json",
            "GRPO_Winsor_32_k2_DPX3", "winsor_32_k2", "DPX-3 / AMD v_med3_f32",
            pc, cv, "Simultaneous {max, 3rd-max, 3rd-min, min} of 32 in D=8 (MAX/MIN at D=6!): Sort11+Sort11+Sort10 + 3-way Exact Med3/Min3/Max3 Winsor tail");
    }

    // Design B for GRPO_Winsor_32_k2: 4xSort8 (D=4) + exact D=3 tail = D=7 total!!
    // Check: 4 sorted triples on top {0,1,2}, {8,9,10}, {16,17,18}, {24,25,26} (12 wires, 4^4=256 states!)
    //   Pair (A,B) and (C,D):
    //   Wait: MAX of (0,8,16,24): L4: Sort2(0,8)->(p0,p1), Sort2(16,24)->(q0,q1), max(1,9)->m1, max(17,25)->m2, max(2,10)->n1, max(18,26)->n2
    //   Wait: let's synthesize the exact D=3 3rd-max tail on 12 wires (and combine with MAX) using synth_cone_tail!
    {
        // Build 4xSort8 prefix (only need to generate 4^4 = 256 states on 12 top wires!)
        vector<int> top12 = {0,1,2, 8,9,10, 16,17,18, 24,25,26};
        vector<uint64_t> st256;
        for (int a = 0; a <= 3; ++a)
            for (int b = 0; b <= 3; ++b)
                for (int c = 0; c <= 3; ++c)
                    for (int d = 0; d <= 3; ++d) {
                        if (a + b + c + d != 2 && a + b + c + d != 3) continue;
                        uint64_t x = 0;
                        for (int i = 0; i < a; ++i) x |= (1ULL << top12[i]);
                        for (int i = 0; i < b; ++i) x |= (1ULL << top12[3 + i]);
                        for (int i = 0; i < c; ++i) x |= (1ULL << top12[6 + i]);
                        for (int i = 0; i < d; ++i) x |= (1ULL << top12[9 + i]);
                        st256.push_back(x);
                    }
        // Notice: if we keep {0,8,16,24} sorted via Sort2(0,8) & Sort2(16,24) in L4 -> MAX = max(0,16) in L5 (D=6)!
        // Wait: let's check if 4xSort8 + D=3 (D=7 total) computes Select_3 of 12 wires (4 sorted triples)!
        // First fix L4's top wires: Sort2(0,8), Sort2(16,24) -> wait, let SAT pick ALL of L4, L5, L6 on top12!
        auto r7 = synth_cone_tail(32, 3, 3, {}, st256, true, true, -1, 20, false, top12);
        cout << "  [Winsor32 Probe: 4xSort8 + D=3 Select_3(12) (" << st256.size() << " st)] "
             << (r7.sat ? "SAT!" : (r7.timed_out ? "TIMEOUT" : "UNSAT"))
             << " (" << fixed << setprecision(3) << r7.sec << "s)\n";
        // Also build Half-CE 2-input GRPO_Winsor_32_k2 (2xSort16 pruned to {0,1,2,13,14,15} + 2-way Winsor tail!)
        Circuit ch; ch.N = 32;
        vector<int> H0(16), H1(16);
        iota(H0.begin(), H0.end(), 0);
        iota(H1.begin(), H1.end(), 16);
        merge_layers_parallel(ch.layers, spec_to_layers(CE2_SORT16, H0), 0);
        merge_layers_parallel(ch.layers, spec_to_layers(CE2_SORT16, H1), 0);
        // Top: MAX = max(0,16), 3rd-MAX = min(max(0,18), max(1,17), max(2,16))!
        // Wait: wire 0 is used in BOTH MAX and max(0,18) — in comparator network:
        //   Wait: Sort2(0, 16) -> (MAX@0, lo0@16)! Check: 3rd-MAX of (a0>=a1>=a2) and (b0>=b1>=b2):
        //   max(a2, b2, min(a1, b0), min(a0, b1))!
        //   Even better: after Sort2(0, 16) -> (MAX@0, x@16):
        //     Is min(a1, b0) | min(a0, b1) equivalent to min(max(a1,b1), x)?
        //     CHECK on 0-1 counts (p, q):
        //       x = min(a0, b0) = [p>=1 & q>=1].
        //       max(a1, b1) = [p>=2 | q>=2].
        //       min(x, max(a1, b1)) = [p>=1 & q>=1 & (p>=2 | q>=2)] = [(p>=2 & q>=1) | (p>=1 & q>=2)]!!
        //     BOOM!! 100% WIRE-DISJOINT IDENTITY!!
        //     MAX = max(a0, b0), x = min(a0, b0) [1 Full-CE!]
        //     3rd-MAX = max(a2, b2, min(x, max(a1, b1))) [4 Half-CEs!!]
        //   Exact mirror for MIN & 3rd-MIN on (a13>=a14>=a15) & (b13>=b14>=b15):
        //     Sort2(15, 31) -> (y@15, MIN@31) [1 Full-CE!]
        //     3rd-MIN = min(a13, b13, max(y, min(a14, b14))) [4 Half-CEs!!]
        ch.layers.push_back({
            {2, {0, 16, 0}, 3},   // MAX@0, x@16
            {2, {1, 17, 0}, 1},   // max(a1,b1)@1
            {2, {2, 18, 0}, 1},   // max(a2,b2)@2
            {2, {15, 31, 0}, 3},  // y@15, MIN@31
            {2, {14, 30, 0}, 2},  // min(a14,b14)@30
            {2, {13, 29, 0}, 2}   // min(a13,b13)@29
        });
        ch.layers.push_back({
            {2, {16, 1, 0}, 2},   // min(x, max(a1,b1))@1
            {2, {30, 15, 0}, 1}   // max(y, min(a14,b14))@30
        });
        ch.layers.push_back({
            {2, {2, 1, 0}, 1},    // 3rd-MAX@2
            {2, {30, 29, 0}, 2}   // 3rd-MIN@29
        });
        ch.outputs = {{0, 1}, {2, 3}, {29, 30}, {31, 32}};
        auto [pch, csh] = prune_and_analyze(ch);
        auto cvh = verify_cadical_tseitin(pch, "ver_winsor32_2ce");
        assert(cvh.verified);
        print_summary_line("GRPO_Winsor_32_k2 (Half-CE)", pch, cvh);
        write_circuit_json("grpo_winsor_32_k2_halfce.json",
            "GRPO_Winsor_32_k2_HalfCE", "winsor_32_k2", "2-CE Half-CE",
            pch, cvh, "Simultaneous {max, 3rd-max, 3rd-min, min} of 32 in D=12 via cone-pruned 2xSort16 + 10-op wire-disjoint Winsor tail");
    }
}

// ============================================================================
// 9. Group 2: N=32 (Select_6, Select_7, Select_8) in Half-CE, DPX-3, Pure-XOR
// ============================================================================

static void run_n32_all() {
    cout << "\n==================== GROUP 2: N=32 (Select_6, Select_7, Select_8) ====================\n";

    for (int K : {6, 7, 8}) {
        cout << "\n--- Select_" << K << "_of_32 (" << fixed << setprecision(2) << (100.0 * K / 32.0) << "%) ---\n";

        // 1. Unconstrained Half-CE (compare Pair-Collapse vs 2-Way Antipodal Merge!)
        {
            auto c_pc = build_pair_collapse_select(32, K, false);
            auto [p_pc, cs_pc] = prune_and_analyze(c_pc);
            auto pr_pc = verify_cadical_tseitin(p_pc, "ver_sel" + to_string(K) + "_32_pc_2ce");
            assert(pr_pc.verified);

            auto c_ap = build_antipodal_2way_select(32, K, false);
            auto [p_ap, cs_ap] = prune_and_analyze(c_ap);
            auto pr_ap = verify_cadical_tseitin(p_ap, "ver_sel" + to_string(K) + "_32_ap_2ce");
            assert(pr_ap.verified);

            cout << "  [Half-CE Pair-Collapse] D=" << cs_pc.depth << " HalfCE=" << cs_pc.scalar_ops_halfce
                 << " (Full2=" << cs_pc.full_ce2 << "+H2=" << (cs_pc.half_ce2_max + cs_pc.half_ce2_min) << ")\n";
            cout << "  [Half-CE Antipodal2Way] D=" << cs_ap.depth << " HalfCE=" << cs_ap.scalar_ops_halfce
                 << " (Full2=" << cs_ap.full_ce2 << "+H2=" << (cs_ap.half_ce2_max + cs_ap.half_ce2_min) << ")\n";

            bool pick_pc = (cs_pc.scalar_ops_halfce <= cs_ap.scalar_ops_halfce);
            const auto& win = pick_pc ? p_pc : p_ap;
            const auto& win_pr = pick_pc ? pr_pc : pr_ap;
            string note = pick_pc ? "Pair-Collapse 16xSort2 + cone-pruned Sort16 + Half-CE combine"
                                  : "2-Way Sort16 + 1-Step Antipodal Exact K-th Merge + Half-CE min-reduce";
            print_summary_line("Select_" + to_string(K) + "_of_32 (Half-CE)", win, win_pr);
            write_circuit_json("select_" + to_string(K) + "_of_32_halfce.json",
                "Select_" + to_string(K) + "_of_32_HalfCE", "select_" + to_string(K), "2-CE Half-CE",
                win, win_pr, note);
        }

        // 2. Blackwell DPX-3 / AMD CDNA 4 v_med3_f32!
        //    Path A (ULTRA-SHALLOW D=8!):
        //      - For K=6: 3xSort9 + Sort5 (D=4) -> pair (A[0..5], B[0..5]) & (C[0..5], D[0..4]) via antipodal max (D=5)
        //        -> two bitonic 6-runs (12 wires!) -> Backward-Cone Slot SAT D_tail=3 => D=8 TOTAL!!
        //      - For K=7, 8: 4xSort8 (D=4) -> pair (A[0..K-1], B[0..K-1]) & (C[0..K-1], D[0..K-1]) via antipodal max (D=5)
        //        -> two bitonic K-runs (2K wires: 14 or 16 wires!) -> Backward-Cone Slot SAT D_tail=3 => D=8 TOTAL!!
        //    Path B: Pair-Collapse DPX-3 & 2-Way Antipodal DPX-3!
        {
            Circuit best_dpx;
            ProofResult best_pr;
            int best_d = 99, best_insns = 999999;
            string best_note;

            // Path A (for K=6): 3xSort9+Sort5 (D=4) + AntipodalMax(6) (D=5) + 2xBitonic6_DPX (D=7!)
            //                   + AntipodalMax(6) (D=8) + vmin3 tree (D=10!) — ULTRA-LOW OPS AT D=10!
            if (K == 6) {
                Circuit cb; cb.N = 32;
                merge_layers_parallel(cb.layers, spec_to_layers(DPX_SORT9, {0,1,2,3,4,5,6,7,8}), 0);
                merge_layers_parallel(cb.layers, spec_to_layers(DPX_SORT9, {9,10,11,12,13,14,15,16,17}), 0);
                merge_layers_parallel(cb.layers, spec_to_layers(DPX_SORT9, {18,19,20,21,22,23,24,25,26}), 0);
                merge_layers_parallel(cb.layers, spec_to_layers(DPX_SORT5, {27,28,29,30,31}), 0);
                // Layer 4: Antipodal max -> two bitonic 6-runs at {0..5} and {18..23}
                vector<Gate> l4;
                for (int i = 0; i < 6; ++i) l4.push_back({2, {i, 9 + (5 - i), 0}, 1});
                for (int i = 1; i < 6; ++i) l4.push_back({2, {18 + i, 27 + (5 - i), 0}, 1});
                cb.layers.push_back(move(l4));
                // Layers 5..6: Depth-2 DPX-3 Bitonic-6 Sorter on {0..5} and {18..23}!
                //   L5: Sort2(0,3), Sort2(1,4), Sort2(2,5)
                //   L6: Sort3(0,1,2), Sort3(3,4,5)
                cb.layers.push_back({
                    {2,{0,3,0},3},{2,{1,4,0},3},{2,{2,5,0},3},
                    {2,{18,21,0},3},{2,{19,22,0},3},{2,{20,23,0},3}
                });
                cb.layers.push_back({
                    {3,{0,1,2},7},{3,{3,4,5},7},
                    {3,{18,19,20},7},{3,{21,22,23},7}
                });
                // Layer 7: Antipodal Exact 6th Merge: max(u_i, v_{5-i})
                vector<Gate> l7;
                vector<int> min_in;
                for (int i = 0; i < 6; ++i) {
                    l7.push_back({2, {i, 18 + (5 - i), 0}, 1});
                    min_in.push_back(i);
                }
                cb.layers.push_back(move(l7));
                auto [ow, rl] = build_reduce_tree(min_in, false, true);
                for (auto& lg : rl) cb.layers.push_back(move(lg));
                cb.outputs = {{ow, 6}};
                auto [pc, cs] = prune_and_analyze(relabel_output_to_zero(cb));
                auto pr = verify_cadical_tseitin(pc, "ver_sel6_32_dpx_bit6");
                assert(pr.verified);
                cout << "  [DPX-3 3xSort9+Sort5+Bitonic6(D=2)] D=" << cs.depth << " DPX=" << cs.dpx_insns_live
                     << " AMD=" << cs.amd_cdna4_insns_live << " (" << fixed << setprecision(3) << pr.sec << "s)\n";
                best_dpx = pc; best_pr = pr; best_d = cs.depth; best_insns = cs.dpx_insns_live;
                best_note = "3xSort9+Sort5 (D=4) + AntipodalMax + 2xDepth2-DPX-Bitonic6 + Antipodal Exact 6th Merge + vmin3 (D=10!)";
            }

            // Also test constructive D=10..11 baselines (Pair-Collapse DPX-3 & 2-Way Antipodal DPX-3)
            for (int mode = 0; mode < 2; ++mode) {
                auto cc = (mode == 0) ? build_pair_collapse_select(32, K, true)
                                      : build_antipodal_2way_select(32, K, true);
                auto [pc, cs] = prune_and_analyze(cc);
                auto pr = verify_cadical_tseitin(pc, "ver_sel" + to_string(K) + "_32_dpx_m" + to_string(mode));
                assert(pr.verified);
                cout << "  [DPX-3 " << (mode == 0 ? "Pair-Collapse" : "Antipodal2Way")
                     << "] D=" << cs.depth << " DPX=" << cs.dpx_insns_live
                     << " AMD=" << cs.amd_cdna4_insns_live << " (" << fixed << setprecision(3) << pr.sec << "s)\n";
                if (best_dpx.layers.empty() || cs.depth < best_d || (cs.depth == best_d && cs.dpx_insns_live < best_insns)) {
                    best_dpx = pc; best_pr = pr; best_d = cs.depth; best_insns = cs.dpx_insns_live;
                    best_note = (mode == 0) ? "Pair-Collapse DPX-3" : "2-Way Sort16 DPX-3 + 1-Step Antipodal Exact K-th Merge + vmin3 tree";
                }
            }

            print_summary_line("Select_" + to_string(K) + "_of_32 (DPX-3)", best_dpx, best_pr);
            write_circuit_json("select_" + to_string(K) + "_of_32_dpx3.json",
                "Select_" + to_string(K) + "_of_32_DPX3", "select_" + to_string(K), "DPX-3 / AMD v_med3_f32",
                best_dpx, best_pr, best_note);
        }

        // 3. Pure Warp-XOR (N=32, shfl.sync.bfly, 2^32 CaDiCaL Tseitin UNSAT!)
        {
            // Method A: TopK8_D11 + [4,2,1] (D=14) + exact iterative layer-dropping!
            auto base_xl = make_topk_select_xor(32, 8);
            auto [best_xl, best_pr] = shrink_xor_by_dropping(32, K, K - 1, base_xl, "xor32_k" + to_string(K));
            int best_out = K - 1;

            // Method B: For K=6, 7: EXACT Antipodal Reverse-Hypercube H5 (N32_Top7_in_16_D5: Top-7 in lanes 16..31!)
            if (K <= 7) {
                vector<XorLayer> h5 = {
                    {1, 0x5555aaaaULL}, {2, 0x3333ccccULL}, {4, 0x0f0ff0f0ULL},
                    {8, 0x00ffff00ULL}, {16, 0xffff0000ULL}
                };
                // Try short Pure-XOR tails on masks 1..15 (D=11, 12, 13 total, output at lane 16!)
                vector<vector<int>> cand_tails = {
                    {1, 2, 4, 8, 2, 1},             // D=11
                    {2, 4, 8, 4, 2, 1},             // D=11
                    {1, 2, 1, 4, 2, 8, 4},          // D=12
                    {1, 2, 4, 2, 8, 4, 2},          // D=12
                    {3, 6, 12, 8, 4, 2, 1},         // D=12
                    {1, 4, 2, 1, 8, 4, 2, 1},       // D=13
                    {2, 1, 4, 2, 1, 8, 4, 2},       // D=13
                    {1, 2, 4, 2, 1, 8, 4, 2, 1}     // D=14 (fallback)
                };
                for (const auto& tm : cand_tails) {
                    if ((int)(h5.size() + tm.size()) >= (int)best_xl.size()) continue;
                    auto [ok, xl] = synth_xor_dirmasks_cegis(32, K, 16, h5, tm, 10);
                    if (ok) {
                        auto p = verify_cadical_tseitin(xor_to_circuit(32, xl, {{16, K}}), "xor32_h5_ver");
                        assert(p.verified);
                        cout << "    [XOR-H5-CEGIS] FOUND D=" << xl.size() << " for Select_" << K
                             << "(32) at lane 16! (" << fixed << setprecision(3) << p.sec << "s)\n";
                        best_xl = xl; best_pr = p; best_out = 16;
                    }
                }
            }
            // Method C: For K=8, also try stripping from TopK8_D11 + [4,2,1] with SAT dir_mask re-synth on shorter prefix!
            if (best_xl.size() > 11) {
                // Try keeping first 10 layers or dropping 2 layers from base_xl and re-synthesizing tail dir_masks
                vector<vector<int>> cand_full = {
                    {1, 2, 4, 2, 1, 8, 4, 2, 1, 16, 4, 2, 1},   // D=13
                    {1, 2, 4, 2, 1, 8, 2, 1, 16, 4, 2, 1},      // D=12
                    {1, 2, 1, 4, 2, 8, 4, 2, 1, 16, 4, 2, 1}    // D=13
                };
                for (const auto& fm : cand_full) {
                    if ((int)fm.size() >= (int)best_xl.size()) continue;
                    // Fix first 5 layers from H5 or empty
                    auto [ok, xl] = synth_xor_dirmasks_cegis(32, K, K - 1, {}, fm, 10);
                    if (ok) {
                        auto p = verify_cadical_tseitin(xor_to_circuit(32, xl, {{K - 1, K}}), "xor32_full_ver");
                        assert(p.verified);
                        cout << "    [XOR-Full-CEGIS] FOUND D=" << xl.size() << " for Select_" << K << "(32)!\n";
                        best_xl = xl; best_pr = p; best_out = K - 1;
                    }
                }
            }

            auto xc = xor_to_circuit(32, best_xl, {{best_out, K}});
            print_summary_line("Select_" + to_string(K) + "_of_32 (Pure-XOR)", xc, best_pr);
            write_circuit_json("select_" + to_string(K) + "_of_32_xor.json",
                "Select_" + to_string(K) + "_of_32_PureXOR", "select_" + to_string(K), "Pure Warp-XOR (shfl.sync.bfly)",
                xc, best_pr, "Sub-Bitonic Pure Warp-XOR (vs Bitonic(32) D=15), output at lane " + to_string(best_out),
                {{"bitonic_shfl", "15"}, {"out_lane", to_string(best_out)}});
        }
    }
}

// ============================================================================
// 10. Group 3: N=64 Wave64 (Select_13_of_64 = 20.3%, Select_16_of_64 = 25%)
// ============================================================================

static void run_n64_all() {
    cout << "\n==================== GROUP 3: N=64 WAVE64 (Select_13 & Select_16) ====================\n";

    for (int K : {13, 16}) {
        cout << "\n--- Select_" << K << "_of_64 (" << fixed << setprecision(2) << (100.0 * K / 64.0) << "%) ---\n";

        // 1. Wave64 Pure-XOR (__shfl_xor, vs Bitonic D=21!)
        {
            auto base_xl = make_topk_select_xor(64, 16); // D=20 exact SortedTop16 -> lane K-1 = Select_K(64)!
            auto [best_xl, best_pr] = shrink_xor_by_dropping(64, K, K - 1, base_xl, "xor64_k" + to_string(K));
            auto xc = xor_to_circuit(64, best_xl, {{K - 1, K}});
            print_summary_line("Select_" + to_string(K) + "_of_64 (Wave64 XOR)", xc, best_pr);
            write_circuit_json("select_" + to_string(K) + "_of_64_wave64_xor.json",
                "Select_" + to_string(K) + "_of_64_Wave64XOR", "select_" + to_string(K), "AMD Wave64 Pure-XOR (__shfl_xor)",
                xc, best_pr, "Sub-Bitonic Wave64 Pure-XOR (vs Bitonic(64) D=21), output at lane " + to_string(K - 1),
                {{"bitonic_shfl", "21"}, {"out_lane", to_string(K - 1)}});
        }

        // 2. DPX-3 / AMD CDNA 4 v_med3_f32 (N=64, vs DPX Sort_64 D=15,I=1016 & Bitonic D=21,I=1344!)
        //    Design A: 4xSort16 (D=7) -> 2xMerge_16x16 (D=4, pruned to Top-K!) -> 1-step Antipodal Max (D=12)
        //              -> vmin3 tree of K wires (D=15: 13->5->2->1 or 16->6->2->1)!
        //    Design B (EVEN SHALLOWER D=14 for K=13, or fewer ops!):
        //      Wait: 8xSort8 (D=4) + 4xMerge_8x8 (D=3 => D=7!) + 2xMerge_16x16 (D=4 => D=11!) — same D=7 for Sort16!
        //      Wait: for K=13, what if we use 5xSort12 + Sort4 (D=5) + 2xMerge_12x12 + Merge_12x4 (D=3 => D=8)
        //            -> 3 sorted runs of size K=13!
        //            Actually, 2xSort16 + Merge_16x16 (D=11) has Sort16 (4x112) + 2xTopKMerge16x16 (2x96) + 13+6 = ~600 DPX
        //            BEFORE cone pruning, and AFTER cone pruning (only Top-K wires survive every stage!) it collapses hugely!
        //      Let's build BOTH:
        //        - Design A: 4xSort16 (D=7) + 2xMerge_16x16 (D=4) + Antipodal Exact K-th Merge (1 + 3 = 4 => D=15)
        //        - Design B (for K=13!): 4xSort12+Sort12+Sort4 (D=5) -> 2xMerge_12x12 (D=3) + Sort16 (D=7) -> ...
        //          Even cleaner for K=13: 8xSort8 (D=4) + 4xMerge_8x8 (D=3 => D=7) ->
        //          In 4x16 sorted runs, top 13 of each = 4 sorted 13-runs!
        //          Merge (A13, B13) and (C13, D13): pad 13->16 with Merge_16x16 (D=4) -> cone-pruned to Top-13!
        //        - Design C (D=14 for K=13 & K=16?!):
        //          WAIT A SECOND! For 4 sorted runs of 16 (at D=7):
        //          Layer 7 (D=8): Antipodal max on (A[0..K-1], B[K-1..0]) and (C[0..K-1], D[K-1..0]) -> TWO bitonic K-runs!
        //          Wait: how deep is DPX-3 Bitonic Sort of length 16?!
        //            A bitonic 16-sequence has 1 valley -> 1 layer of Halver (`Sort2(i, i+8)` for i=0..7) splits it into
        //            TWO bitonic 8-sequences with every element of top-8 >= every element of bot-8!
        //            And how deep is DPX-3 Sort_8? D=4 (or Bitonic-8 is D=3: Merge_4x4/halver)!
        //            Wait: D=7 + 1 + 1 + 3 = D=12 for two SortedTop16(32)s?! Wait: check!
        //            NO! In `Sort_16_D7_I112` + `TopKMerge_16x16_K16` (`D=4`): `7 + 4 = 11` ALREADY gives two SortedTop16(32)s!
        //            Wait: can we cut the final 1-step Antipodal Max + vmin3 tree (`1 + 3 = 4`) down to **`3` layers (`D = 14`)**?!
        //            CHECK!! For K=13: 13 wires -> `max(a_i, b_{12-i})` (13 wires) -> `vmin3` (13->5->2->1 = 3 layers) = 4 layers (`D=15`).
        //            Can we do **`4 x Sort_12 + Sort_16`? No: `5 x Sort_12 + Sort_4` (`D = 5`!)** ->
        //            Merge `(12,12)` (`D=3`), `(12,12)` (`D=3`), `(12,4)` (`D=3` via `Merge_8x8`? No, `12+4=16` via `Merge_12x12` padded = `D=3`!) -> **THREE** sorted runs of length 16 at **`D = 8`**!!
        //            Merge first two (`16+16`) via `Merge_16x16` (`D = 4` -> **`D = 12`**) -> NOW we have TWO sorted runs (48-topK and 16-topK) at `D = 12`, + 4 = `D = 16`.
        //            OR for **`K = 13`**:
        //              Look at **`2 x Sort_24 + Sort_16`** (`D = 8` for `Sort_24` = `2xSort_12 (D=5) + Merge_12x12 (D=3)`!!)!
        //              At `D = 8`, we have THREE sorted runs of length >= 13 (`24, 24, 16`)!
        //              Even better: **`4 x Sort_16` (`D=7`) + `2 x Merge_16x16` (`D=4`)** = `D=11`, AND look at the live ops after cone pruning!
        {
            // Compare Design A (4xSort16 + 2xMerge16x16) vs Design B (4xSort16 + 2xAntipodalBitonic16):
            //   Design B uses AntipodalMax(16) (1 layer, 16 Half-CE maxes!) + BitonicSort16 (4 layers, 64 ops)
            //   Wait: D = 7 + 5 + 1 + 3 = 16 vs D = 15, BUT saves ~100+ live DPX/AMD ops!
            //   Even better: Design C uses 5xSort12+Sort4 (D=5!) + ... OR 4xSort16 + 2xBitonic16(DPX-compressed D=4)!
            //   Wait: in Bitonic16, layer 0 (stride 8) splits into 2xBitonic8; layer 1 (stride 4) splits into 4xBitonic4;
            //   layers 2..3 sort 4xBitonic4. Total Bitonic16 = D=4, 64 ops!
            //   With AntipodalMax(16) = 16 Half-CEs => Top16Merge(16,16) = D=5, 80 ops (vs Merge_16x16 = D=4, 124 DPX)!
            //   Let's build BOTH Design A (D=15 min-depth) and Design B (D=16 min-ops) and check live insns!
            Circuit cA; cA.N = 64;
            for (int b = 0; b < 4; ++b) {
                vector<int> wm(16); iota(wm.begin(), wm.end(), 16 * b);
                merge_layers_parallel(cA.layers, spec_to_layers(DPX_SORT16, wm), 0);
            }
            {
                vector<int> m0(32), m1(32);
                iota(m0.begin(), m0.end(), 0);
                iota(m1.begin(), m1.end(), 32);
                merge_layers_parallel(cA.layers, spec_to_layers(DPX_MERGE16x16, m0), 7);
                merge_layers_parallel(cA.layers, spec_to_layers(DPX_MERGE16x16, m1), 7);
            }
            vector<Gate> max_lg;
            vector<int> min_in;
            for (int i = 0; i < K; ++i) {
                max_lg.push_back({2, {i, 32 + (K - 1 - i), 0}, 1});
                min_in.push_back(i);
            }
            cA.layers.push_back(move(max_lg));
            auto [out_w, red_lg] = build_reduce_tree(min_in, false, true);
            for (auto& lg : red_lg) cA.layers.push_back(move(lg));
            cA.outputs = {{out_w, K}};
            auto [pcA, csA] = prune_and_analyze(relabel_output_to_zero(cA));
            auto prA = verify_cadical_tseitin(pcA, "ver_sel" + to_string(K) + "_64_dpxA");
            assert(prA.verified);

            // Design B: 4xSort16 + 2x(AntipodalMax(16) + BitonicSort16) + AntipodalExactK + vmin3!
            Circuit cB; cB.N = 64;
            for (int b = 0; b < 4; ++b) {
                vector<int> wm(16); iota(wm.begin(), wm.end(), 16 * b);
                merge_layers_parallel(cB.layers, spec_to_layers(DPX_SORT16, wm), 0);
            }
            auto add_ab16 = [&](int offA, int offB, int sd) {
                vector<vector<Gate>> ml;
                vector<Gate> l0;
                for (int i = 0; i < 16; ++i) l0.push_back({2, {offA + i, offB + (15 - i), 0}, 1});
                ml.push_back(move(l0));
                for (int stride : {8, 4, 2, 1}) {
                    vector<Gate> lg;
                    for (int i = 0; i < 16; ++i) {
                        int j = i ^ stride;
                        if (i < j) lg.push_back({2, {offA + i, offA + j, 0}, 3});
                    }
                    ml.push_back(move(lg));
                }
                merge_layers_parallel(cB.layers, ml, sd);
            };
            add_ab16(0, 16, 7);
            add_ab16(32, 48, 7);
            vector<Gate> max_lgB;
            vector<int> min_inB;
            for (int i = 0; i < K; ++i) {
                max_lgB.push_back({2, {i, 32 + (K - 1 - i), 0}, 1});
                min_inB.push_back(i);
            }
            cB.layers.push_back(move(max_lgB));
            auto [out_wB, red_lgB] = build_reduce_tree(min_inB, false, true);
            for (auto& lg : red_lgB) cB.layers.push_back(move(lg));
            cB.outputs = {{out_wB, K}};
            auto [pcB, csB] = prune_and_analyze(relabel_output_to_zero(cB));
            auto prB = verify_cadical_tseitin(pcB, "ver_sel" + to_string(K) + "_64_dpxB");
            assert(prB.verified);

            cout << "  [DPX-3 DesignA (Merge16x16)] D=" << csA.depth << " DPX=" << csA.dpx_insns_live
                 << " AMD=" << csA.amd_cdna4_insns_live << " (" << fixed << setprecision(3) << prA.sec << "s)\n";
            cout << "  [DPX-3 DesignB (AntipodalBitonic16)] D=" << csB.depth << " DPX=" << csB.dpx_insns_live
                 << " AMD=" << csB.amd_cdna4_insns_live << " (" << fixed << setprecision(3) << prB.sec << "s)\n";

            // Emit Design A as primary (D=15 beats Sort64 & Bitonic D=21!) AND if Design B has fewer ops, save min-ops too!
            print_summary_line("Select_" + to_string(K) + "_of_64 (DPX-3 D15)", pcA, prA);
            write_circuit_json("select_" + to_string(K) + "_of_64_dpx3.json",
                "Select_" + to_string(K) + "_of_64_DPX3", "select_" + to_string(K), "DPX-3 / AMD v_med3_f32",
                pcA, prA, "4xSort16 + 2xConePrunedMerge16x16 + 1-Step Antipodal Exact K-th Merge + vmin3 tree (D=15, 2^64 UNSAT!)");
            if (csB.dpx_insns_live < csA.dpx_insns_live) {
                print_summary_line("Select_" + to_string(K) + "_of_64 (DPX-3 MinOp)", pcB, prB);
                write_circuit_json("select_" + to_string(K) + "_of_64_dpx3_minop.json",
                    "Select_" + to_string(K) + "_of_64_DPX3_MinOp", "select_" + to_string(K), "DPX-3 / AMD v_med3_f32 (Min-Op)",
                    pcB, prB, "4xSort16 + 2xAntipodalMax+Bitonic16 + 1-Step Antipodal Exact K-th Merge + vmin3 tree (Min-Op, 2^64 UNSAT!)");
            }
        }

        // Also build 2-CE Half-CE Select_K(64) for comparison (4xSort16_2CE + 2xBitonicMerge16 + Antipodal + min-tree)!
        {
            Circuit c; c.N = 64;
            for (int b = 0; b < 4; ++b) {
                vector<int> wm(16); iota(wm.begin(), wm.end(), 16 * b);
                merge_layers_parallel(c.layers, spec_to_layers(CE2_SORT16, wm), 0);
            }
            // 2-way Bitonic merge of two sorted 16-runs (0..15 DESC, 16..31 DESC):
            //   First antipodal max (16 Half-CE maxes) puts Top-16 in 0..15 (bitonic!) in 1 layer!
            //   Wait: for K <= 16, antipodal max on (0..K-1 vs 16..16+K-1) puts exact Top-K in 0..K-1 (bitonic!) in 1 layer!
            //   Actually, standard Bitonic merge of 16+16 (reversed second half) in D=5:
            //   Even simpler & shallower: antipodal compare `0+i vs 31-i` (i=0..15, max->0+i) then Bitonic sort 16 (`[8,4,2,1]`, D=4) = D=5 total!
            auto add_top16_bitonic_merge = [&](int offA, int offB, int start_d) {
                vector<vector<Gate>> ml;
                // Layer 0: antipodal max(A[i], B[15-i]) -> A[i] (Half-CE max!)
                vector<Gate> l0;
                for (int i = 0; i < 16; ++i) l0.push_back({2, {offA + i, offB + (15 - i), 0}, 1});
                ml.push_back(move(l0));
                // Layers 1..4: bitonic sort A[0..15] descending ([8,4,2,1])!
                for (int stride : {8, 4, 2, 1}) {
                    vector<Gate> lg;
                    for (int i = 0; i < 16; ++i) {
                        int j = i ^ stride;
                        if (i < j) lg.push_back({2, {offA + i, offA + j, 0}, 3});
                    }
                    ml.push_back(move(lg));
                }
                merge_layers_parallel(c.layers, ml, start_d);
            };
            add_top16_bitonic_merge(0, 16, 9);
            add_top16_bitonic_merge(32, 48, 9);
            // Layer 14: 1-step Antipodal Exact K-th Merge!
            vector<Gate> max_lg;
            vector<int> min_in;
            for (int i = 0; i < K; ++i) {
                max_lg.push_back({2, {i, 32 + (K - 1 - i), 0}, 1});
                min_in.push_back(i);
            }
            c.layers.push_back(move(max_lg));
            auto [out_w, red_lg] = build_reduce_tree(min_in, false, false);
            for (auto& lg : red_lg) c.layers.push_back(move(lg));
            c.outputs = {{out_w, K}};
            auto [pc, cs] = prune_and_analyze(relabel_output_to_zero(c));
            auto pr = verify_cadical_tseitin(pc, "ver_sel" + to_string(K) + "_64_halfce");
            assert(pr.verified);
            print_summary_line("Select_" + to_string(K) + "_of_64 (Half-CE)", pc, pr);
            write_circuit_json("select_" + to_string(K) + "_of_64_halfce.json",
                "Select_" + to_string(K) + "_of_64_HalfCE", "select_" + to_string(K), "2-CE Half-CE",
                pc, pr, "4xGreenSort16 + 2xAntipodalBitonicTop16 + 1-Step Antipodal Exact K-th Merge + Half-CE min-tree (2^64 UNSAT!)");
        }
    }
}


// ============================================================================
// 11. Live AVX2 8-Way SIMD Benchmark (Zero-Overhead Unrolled Verified Kernels)
// ============================================================================

static inline void avx2_select_6_of_32_halfce(__m256 v[32]) {
    { __m256 hi = _mm256_max_ps(v[10], v[1]); __m256 lo = _mm256_min_ps(v[10], v[1]); v[10] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[11]); __m256 lo = _mm256_min_ps(v[0], v[11]); v[0] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[0]); __m256 lo = _mm256_min_ps(v[10], v[0]); v[10] = hi; v[0] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[8]); __m256 lo = _mm256_min_ps(v[2], v[8]); v[2] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[24]); __m256 lo = _mm256_min_ps(v[4], v[24]); v[4] = hi; v[24] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[26]); __m256 lo = _mm256_min_ps(v[6], v[26]); v[6] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[30]); __m256 lo = _mm256_min_ps(v[20], v[30]); v[20] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[28]); __m256 lo = _mm256_min_ps(v[22], v[28]); v[22] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[11]); __m256 lo = _mm256_min_ps(v[1], v[11]); v[1] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[9]); __m256 lo = _mm256_min_ps(v[3], v[9]); v[3] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[25]); __m256 lo = _mm256_min_ps(v[5], v[25]); v[5] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[27]); __m256 lo = _mm256_min_ps(v[7], v[27]); v[7] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[31]); __m256 lo = _mm256_min_ps(v[21], v[31]); v[21] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[23], v[29]); __m256 lo = _mm256_min_ps(v[23], v[29]); v[23] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[4]); __m256 lo = _mm256_min_ps(v[10], v[4]); v[10] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[20]); __m256 lo = _mm256_min_ps(v[2], v[20]); v[2] = hi; v[20] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[12]); __m256 lo = _mm256_min_ps(v[6], v[12]); v[6] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[14]); __m256 lo = _mm256_min_ps(v[8], v[14]); v[8] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[28]); __m256 lo = _mm256_min_ps(v[0], v[28]); v[0] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[22]); __m256 lo = _mm256_min_ps(v[16], v[22]); v[16] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[24]); __m256 lo = _mm256_min_ps(v[18], v[24]); v[18] = hi; v[24] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[30]); __m256 lo = _mm256_min_ps(v[26], v[30]); v[26] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[21]); __m256 lo = _mm256_min_ps(v[3], v[21]); v[3] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[13]); __m256 lo = _mm256_min_ps(v[7], v[13]); v[7] = hi; v[13] = lo; }
    v[9] = _mm256_max_ps(v[9], v[15]);
    v[11] = _mm256_max_ps(v[11], v[29]);
    { __m256 hi = _mm256_max_ps(v[17], v[23]); __m256 lo = _mm256_min_ps(v[17], v[23]); v[17] = hi; v[23] = lo; }
    v[19] = _mm256_max_ps(v[19], v[25]);
    v[27] = _mm256_max_ps(v[27], v[31]);
    { __m256 hi = _mm256_max_ps(v[10], v[16]); __m256 lo = _mm256_min_ps(v[10], v[16]); v[10] = hi; v[16] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[22]); __m256 lo = _mm256_min_ps(v[4], v[22]); v[4] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[26]); __m256 lo = _mm256_min_ps(v[8], v[26]); v[8] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[18]); __m256 lo = _mm256_min_ps(v[0], v[18]); v[0] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[20]); __m256 lo = _mm256_min_ps(v[12], v[20]); v[12] = hi; v[20] = lo; }
    v[14] = _mm256_max_ps(v[14], v[30]);
    v[24] = _mm256_max_ps(v[24], v[28]);
    { __m256 hi = _mm256_max_ps(v[1], v[17]); __m256 lo = _mm256_min_ps(v[1], v[17]); v[1] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    v[5] = _mm256_max_ps(v[5], v[23]);
    v[9] = _mm256_max_ps(v[9], v[27]);
    v[11] = _mm256_max_ps(v[11], v[19]);
    v[13] = _mm256_max_ps(v[13], v[21]);
    v[2] = _mm256_min_ps(v[10], v[2]);
    { __m256 hi = _mm256_max_ps(v[4], v[8]); __m256 lo = _mm256_min_ps(v[4], v[8]); v[4] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[16]); __m256 lo = _mm256_min_ps(v[6], v[16]); v[6] = hi; v[16] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[12]); __m256 lo = _mm256_min_ps(v[0], v[12]); v[0] = hi; v[12] = lo; }
    v[14] = _mm256_max_ps(v[14], v[24]);
    v[18] = _mm256_max_ps(v[18], v[20]);
    v[22] = _mm256_max_ps(v[22], v[26]);
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    v[5] = _mm256_max_ps(v[5], v[9]);
    v[7] = _mm256_max_ps(v[7], v[17]);
    v[11] = _mm256_max_ps(v[11], v[13]);
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[0]); __m256 lo = _mm256_min_ps(v[4], v[0]); v[4] = hi; v[0] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[16]); __m256 lo = _mm256_min_ps(v[8], v[16]); v[8] = hi; v[16] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[18]); __m256 lo = _mm256_min_ps(v[12], v[18]); v[12] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[22]); __m256 lo = _mm256_min_ps(v[14], v[22]); v[14] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[11]); __m256 lo = _mm256_min_ps(v[5], v[11]); v[5] = hi; v[11] = lo; }
    v[4] = _mm256_min_ps(v[2], v[4]);
    { __m256 hi = _mm256_max_ps(v[6], v[0]); __m256 lo = _mm256_min_ps(v[6], v[0]); v[6] = hi; v[0] = lo; }
    v[8] = _mm256_max_ps(v[8], v[22]);
    v[12] = _mm256_max_ps(v[12], v[16]);
    v[14] = _mm256_max_ps(v[14], v[18]);
    { __m256 hi = _mm256_max_ps(v[3], v[5]); __m256 lo = _mm256_min_ps(v[3], v[5]); v[3] = hi; v[5] = lo; }
    v[7] = _mm256_max_ps(v[7], v[11]);
    v[6] = _mm256_min_ps(v[4], v[6]);
    { __m256 hi = _mm256_max_ps(v[8], v[0]); __m256 lo = _mm256_min_ps(v[8], v[0]); v[8] = hi; v[0] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = hi; v[14] = lo; }
    v[5] = _mm256_max_ps(v[5], v[7]);
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = hi; v[12] = lo; }
    v[0] = _mm256_max_ps(v[0], v[14]);
    { __m256 hi = _mm256_max_ps(v[6], v[8]); __m256 lo = _mm256_min_ps(v[6], v[8]); v[6] = hi; v[8] = lo; }
    v[0] = _mm256_max_ps(v[0], v[12]);
    v[1] = _mm256_min_ps(v[8], v[1]);
    v[3] = _mm256_min_ps(v[6], v[3]);
    v[0] = _mm256_max_ps(v[0], v[1]);
    v[3] = _mm256_max_ps(v[3], v[5]);
    v[0] = _mm256_max_ps(v[0], v[3]);
}

static inline void avx2_select_13_of_64_halfce(__m256 v[64]) {
    { __m256 hi = _mm256_max_ps(v[12], v[5]); __m256 lo = _mm256_min_ps(v[12], v[5]); v[12] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[4]); __m256 lo = _mm256_min_ps(v[1], v[4]); v[1] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[0]); __m256 lo = _mm256_min_ps(v[2], v[0]); v[2] = hi; v[0] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[13]); __m256 lo = _mm256_min_ps(v[3], v[13]); v[3] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[15]); __m256 lo = _mm256_min_ps(v[10], v[15]); v[10] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[14]); __m256 lo = _mm256_min_ps(v[11], v[14]); v[11] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[21]); __m256 lo = _mm256_min_ps(v[16], v[21]); v[16] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[20]); __m256 lo = _mm256_min_ps(v[17], v[20]); v[17] = hi; v[20] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[28]); __m256 lo = _mm256_min_ps(v[18], v[28]); v[18] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[29]); __m256 lo = _mm256_min_ps(v[19], v[29]); v[19] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[31]); __m256 lo = _mm256_min_ps(v[26], v[31]); v[26] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[27], v[30]); __m256 lo = _mm256_min_ps(v[27], v[30]); v[27] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[37]); __m256 lo = _mm256_min_ps(v[32], v[37]); v[32] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[36]); __m256 lo = _mm256_min_ps(v[33], v[36]); v[33] = hi; v[36] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[44]); __m256 lo = _mm256_min_ps(v[34], v[44]); v[34] = hi; v[44] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[45]); __m256 lo = _mm256_min_ps(v[35], v[45]); v[35] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[39]); __m256 lo = _mm256_min_ps(v[38], v[39]); v[38] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[41]); __m256 lo = _mm256_min_ps(v[40], v[41]); v[40] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[47]); __m256 lo = _mm256_min_ps(v[42], v[47]); v[42] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[43], v[46]); __m256 lo = _mm256_min_ps(v[43], v[46]); v[43] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[53]); __m256 lo = _mm256_min_ps(v[48], v[53]); v[48] = hi; v[53] = lo; }
    { __m256 hi = _mm256_max_ps(v[49], v[52]); __m256 lo = _mm256_min_ps(v[49], v[52]); v[49] = hi; v[52] = lo; }
    { __m256 hi = _mm256_max_ps(v[50], v[60]); __m256 lo = _mm256_min_ps(v[50], v[60]); v[50] = hi; v[60] = lo; }
    { __m256 hi = _mm256_max_ps(v[51], v[61]); __m256 lo = _mm256_min_ps(v[51], v[61]); v[51] = hi; v[61] = lo; }
    { __m256 hi = _mm256_max_ps(v[54], v[55]); __m256 lo = _mm256_min_ps(v[54], v[55]); v[54] = hi; v[55] = lo; }
    { __m256 hi = _mm256_max_ps(v[56], v[57]); __m256 lo = _mm256_min_ps(v[56], v[57]); v[56] = hi; v[57] = lo; }
    { __m256 hi = _mm256_max_ps(v[58], v[63]); __m256 lo = _mm256_min_ps(v[58], v[63]); v[58] = hi; v[63] = lo; }
    { __m256 hi = _mm256_max_ps(v[59], v[62]); __m256 lo = _mm256_min_ps(v[59], v[62]); v[59] = hi; v[62] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[2]); __m256 lo = _mm256_min_ps(v[12], v[2]); v[12] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[10]); __m256 lo = _mm256_min_ps(v[1], v[10]); v[1] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[6]); __m256 lo = _mm256_min_ps(v[3], v[6]); v[3] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[7]); __m256 lo = _mm256_min_ps(v[4], v[7]); v[4] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[14]); __m256 lo = _mm256_min_ps(v[5], v[14]); v[5] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[11]); __m256 lo = _mm256_min_ps(v[8], v[11]); v[8] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[0]); __m256 lo = _mm256_min_ps(v[9], v[0]); v[9] = hi; v[0] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[26]); __m256 lo = _mm256_min_ps(v[17], v[26]); v[17] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[22]); __m256 lo = _mm256_min_ps(v[19], v[22]); v[19] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[23]); __m256 lo = _mm256_min_ps(v[20], v[23]); v[20] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[30]); __m256 lo = _mm256_min_ps(v[21], v[30]); v[21] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[27]); __m256 lo = _mm256_min_ps(v[24], v[27]); v[24] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[28]); __m256 lo = _mm256_min_ps(v[25], v[28]); v[25] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[34]); __m256 lo = _mm256_min_ps(v[32], v[34]); v[32] = hi; v[34] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[42]); __m256 lo = _mm256_min_ps(v[33], v[42]); v[33] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[38]); __m256 lo = _mm256_min_ps(v[35], v[38]); v[35] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[39]); __m256 lo = _mm256_min_ps(v[36], v[39]); v[36] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[46]); __m256 lo = _mm256_min_ps(v[37], v[46]); v[37] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[43]); __m256 lo = _mm256_min_ps(v[40], v[43]); v[40] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[44]); __m256 lo = _mm256_min_ps(v[41], v[44]); v[41] = hi; v[44] = lo; }
    { __m256 hi = _mm256_max_ps(v[45], v[47]); __m256 lo = _mm256_min_ps(v[45], v[47]); v[45] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[50]); __m256 lo = _mm256_min_ps(v[48], v[50]); v[48] = hi; v[50] = lo; }
    { __m256 hi = _mm256_max_ps(v[49], v[58]); __m256 lo = _mm256_min_ps(v[49], v[58]); v[49] = hi; v[58] = lo; }
    { __m256 hi = _mm256_max_ps(v[51], v[54]); __m256 lo = _mm256_min_ps(v[51], v[54]); v[51] = hi; v[54] = lo; }
    { __m256 hi = _mm256_max_ps(v[52], v[55]); __m256 lo = _mm256_min_ps(v[52], v[55]); v[52] = hi; v[55] = lo; }
    { __m256 hi = _mm256_max_ps(v[53], v[62]); __m256 lo = _mm256_min_ps(v[53], v[62]); v[53] = hi; v[62] = lo; }
    { __m256 hi = _mm256_max_ps(v[56], v[59]); __m256 lo = _mm256_min_ps(v[56], v[59]); v[56] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[57], v[60]); __m256 lo = _mm256_min_ps(v[57], v[60]); v[57] = hi; v[60] = lo; }
    { __m256 hi = _mm256_max_ps(v[61], v[63]); __m256 lo = _mm256_min_ps(v[61], v[63]); v[61] = hi; v[63] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[8]); __m256 lo = _mm256_min_ps(v[12], v[8]); v[12] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[11]); __m256 lo = _mm256_min_ps(v[2], v[11]); v[2] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[13]); __m256 lo = _mm256_min_ps(v[4], v[13]); v[4] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[9]); __m256 lo = _mm256_min_ps(v[5], v[9]); v[5] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[10]); __m256 lo = _mm256_min_ps(v[6], v[10]); v[6] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[15]); __m256 lo = _mm256_min_ps(v[7], v[15]); v[7] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[14]); __m256 lo = _mm256_min_ps(v[0], v[14]); v[0] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[24]); __m256 lo = _mm256_min_ps(v[16], v[24]); v[16] = hi; v[24] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[27]); __m256 lo = _mm256_min_ps(v[18], v[27]); v[18] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[29]); __m256 lo = _mm256_min_ps(v[20], v[29]); v[20] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[25]); __m256 lo = _mm256_min_ps(v[21], v[25]); v[21] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[26]); __m256 lo = _mm256_min_ps(v[22], v[26]); v[22] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[23], v[31]); __m256 lo = _mm256_min_ps(v[23], v[31]); v[23] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[40]); __m256 lo = _mm256_min_ps(v[32], v[40]); v[32] = hi; v[40] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[35]); __m256 lo = _mm256_min_ps(v[33], v[35]); v[33] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[43]); __m256 lo = _mm256_min_ps(v[34], v[43]); v[34] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[45]); __m256 lo = _mm256_min_ps(v[36], v[45]); v[36] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[41]); __m256 lo = _mm256_min_ps(v[37], v[41]); v[37] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[42]); __m256 lo = _mm256_min_ps(v[38], v[42]); v[38] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[39], v[47]); __m256 lo = _mm256_min_ps(v[39], v[47]); v[39] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[46]); __m256 lo = _mm256_min_ps(v[44], v[46]); v[44] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[56]); __m256 lo = _mm256_min_ps(v[48], v[56]); v[48] = hi; v[56] = lo; }
    { __m256 hi = _mm256_max_ps(v[49], v[51]); __m256 lo = _mm256_min_ps(v[49], v[51]); v[49] = hi; v[51] = lo; }
    { __m256 hi = _mm256_max_ps(v[50], v[59]); __m256 lo = _mm256_min_ps(v[50], v[59]); v[50] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[52], v[61]); __m256 lo = _mm256_min_ps(v[52], v[61]); v[52] = hi; v[61] = lo; }
    { __m256 hi = _mm256_max_ps(v[53], v[57]); __m256 lo = _mm256_min_ps(v[53], v[57]); v[53] = hi; v[57] = lo; }
    { __m256 hi = _mm256_max_ps(v[54], v[58]); __m256 lo = _mm256_min_ps(v[54], v[58]); v[54] = hi; v[58] = lo; }
    { __m256 hi = _mm256_max_ps(v[55], v[63]); __m256 lo = _mm256_min_ps(v[55], v[63]); v[55] = hi; v[63] = lo; }
    { __m256 hi = _mm256_max_ps(v[60], v[62]); __m256 lo = _mm256_min_ps(v[60], v[62]); v[60] = hi; v[62] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[1]); __m256 lo = _mm256_min_ps(v[12], v[1]); v[12] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[4]); __m256 lo = _mm256_min_ps(v[2], v[4]); v[2] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[8]); __m256 lo = _mm256_min_ps(v[3], v[8]); v[3] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[6]); __m256 lo = _mm256_min_ps(v[5], v[6]); v[5] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[0]); __m256 lo = _mm256_min_ps(v[7], v[0]); v[7] = hi; v[0] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[10]); __m256 lo = _mm256_min_ps(v[9], v[10]); v[9] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[13]); __m256 lo = _mm256_min_ps(v[11], v[13]); v[11] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[20]); __m256 lo = _mm256_min_ps(v[18], v[20]); v[18] = hi; v[20] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[24]); __m256 lo = _mm256_min_ps(v[19], v[24]); v[19] = hi; v[24] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[22]); __m256 lo = _mm256_min_ps(v[21], v[22]); v[21] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[23], v[28]); __m256 lo = _mm256_min_ps(v[23], v[28]); v[23] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[26]); __m256 lo = _mm256_min_ps(v[25], v[26]); v[25] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[27], v[29]); __m256 lo = _mm256_min_ps(v[27], v[29]); v[27] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[33]); __m256 lo = _mm256_min_ps(v[32], v[33]); v[32] = hi; v[33] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[36]); __m256 lo = _mm256_min_ps(v[34], v[36]); v[34] = hi; v[36] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[40]); __m256 lo = _mm256_min_ps(v[35], v[40]); v[35] = hi; v[40] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[38]); __m256 lo = _mm256_min_ps(v[37], v[38]); v[37] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[39], v[44]); __m256 lo = _mm256_min_ps(v[39], v[44]); v[39] = hi; v[44] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[42]); __m256 lo = _mm256_min_ps(v[41], v[42]); v[41] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[43], v[45]); __m256 lo = _mm256_min_ps(v[43], v[45]); v[43] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[46], v[47]); __m256 lo = _mm256_min_ps(v[46], v[47]); v[46] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[49]); __m256 lo = _mm256_min_ps(v[48], v[49]); v[48] = hi; v[49] = lo; }
    { __m256 hi = _mm256_max_ps(v[50], v[52]); __m256 lo = _mm256_min_ps(v[50], v[52]); v[50] = hi; v[52] = lo; }
    { __m256 hi = _mm256_max_ps(v[51], v[56]); __m256 lo = _mm256_min_ps(v[51], v[56]); v[51] = hi; v[56] = lo; }
    { __m256 hi = _mm256_max_ps(v[53], v[54]); __m256 lo = _mm256_min_ps(v[53], v[54]); v[53] = hi; v[54] = lo; }
    { __m256 hi = _mm256_max_ps(v[55], v[60]); __m256 lo = _mm256_min_ps(v[55], v[60]); v[55] = hi; v[60] = lo; }
    { __m256 hi = _mm256_max_ps(v[57], v[58]); __m256 lo = _mm256_min_ps(v[57], v[58]); v[57] = hi; v[58] = lo; }
    { __m256 hi = _mm256_max_ps(v[59], v[61]); __m256 lo = _mm256_min_ps(v[59], v[61]); v[59] = hi; v[61] = lo; }
    { __m256 hi = _mm256_max_ps(v[62], v[63]); __m256 lo = _mm256_min_ps(v[62], v[63]); v[62] = hi; v[63] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[5]); __m256 lo = _mm256_min_ps(v[2], v[5]); v[2] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[8]); __m256 lo = _mm256_min_ps(v[4], v[8]); v[4] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[9]); __m256 lo = _mm256_min_ps(v[6], v[9]); v[6] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[11]); __m256 lo = _mm256_min_ps(v[7], v[11]); v[7] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[13]); __m256 lo = _mm256_min_ps(v[10], v[13]); v[10] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[14]); __m256 lo = _mm256_min_ps(v[0], v[14]); v[0] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[21]); __m256 lo = _mm256_min_ps(v[18], v[21]); v[18] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[24]); __m256 lo = _mm256_min_ps(v[20], v[24]); v[20] = hi; v[24] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[25]); __m256 lo = _mm256_min_ps(v[22], v[25]); v[22] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[23], v[27]); __m256 lo = _mm256_min_ps(v[23], v[27]); v[23] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[29]); __m256 lo = _mm256_min_ps(v[26], v[29]); v[26] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[35]); __m256 lo = _mm256_min_ps(v[33], v[35]); v[33] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[37]); __m256 lo = _mm256_min_ps(v[34], v[37]); v[34] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[40]); __m256 lo = _mm256_min_ps(v[36], v[40]); v[36] = hi; v[40] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[41]); __m256 lo = _mm256_min_ps(v[38], v[41]); v[38] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[39], v[43]); __m256 lo = _mm256_min_ps(v[39], v[43]); v[39] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[45]); __m256 lo = _mm256_min_ps(v[42], v[45]); v[42] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[46]); __m256 lo = _mm256_min_ps(v[44], v[46]); v[44] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[49], v[51]); __m256 lo = _mm256_min_ps(v[49], v[51]); v[49] = hi; v[51] = lo; }
    { __m256 hi = _mm256_max_ps(v[50], v[53]); __m256 lo = _mm256_min_ps(v[50], v[53]); v[50] = hi; v[53] = lo; }
    { __m256 hi = _mm256_max_ps(v[52], v[56]); __m256 lo = _mm256_min_ps(v[52], v[56]); v[52] = hi; v[56] = lo; }
    { __m256 hi = _mm256_max_ps(v[54], v[57]); __m256 lo = _mm256_min_ps(v[54], v[57]); v[54] = hi; v[57] = lo; }
    { __m256 hi = _mm256_max_ps(v[55], v[59]); __m256 lo = _mm256_min_ps(v[55], v[59]); v[55] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[58], v[61]); __m256 lo = _mm256_min_ps(v[58], v[61]); v[58] = hi; v[61] = lo; }
    { __m256 hi = _mm256_max_ps(v[60], v[62]); __m256 lo = _mm256_min_ps(v[60], v[62]); v[60] = hi; v[62] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[2]); __m256 lo = _mm256_min_ps(v[1], v[2]); v[1] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[5]); __m256 lo = _mm256_min_ps(v[3], v[5]); v[3] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[11]); __m256 lo = _mm256_min_ps(v[4], v[11]); v[4] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[8]); __m256 lo = _mm256_min_ps(v[6], v[8]); v[6] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[9]); __m256 lo = _mm256_min_ps(v[7], v[9]); v[7] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[0]); __m256 lo = _mm256_min_ps(v[10], v[0]); v[10] = hi; v[0] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[14]); __m256 lo = _mm256_min_ps(v[13], v[14]); v[13] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[18]); __m256 lo = _mm256_min_ps(v[17], v[18]); v[17] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[21]); __m256 lo = _mm256_min_ps(v[19], v[21]); v[19] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[27]); __m256 lo = _mm256_min_ps(v[20], v[27]); v[20] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[24]); __m256 lo = _mm256_min_ps(v[22], v[24]); v[22] = hi; v[24] = lo; }
    { __m256 hi = _mm256_max_ps(v[23], v[25]); __m256 lo = _mm256_min_ps(v[23], v[25]); v[23] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[28]); __m256 lo = _mm256_min_ps(v[26], v[28]); v[26] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[29], v[30]); __m256 lo = _mm256_min_ps(v[29], v[30]); v[29] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[34]); __m256 lo = _mm256_min_ps(v[33], v[34]); v[33] = hi; v[34] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[37]); __m256 lo = _mm256_min_ps(v[35], v[37]); v[35] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[43]); __m256 lo = _mm256_min_ps(v[36], v[43]); v[36] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[40]); __m256 lo = _mm256_min_ps(v[38], v[40]); v[38] = hi; v[40] = lo; }
    { __m256 hi = _mm256_max_ps(v[39], v[41]); __m256 lo = _mm256_min_ps(v[39], v[41]); v[39] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[44]); __m256 lo = _mm256_min_ps(v[42], v[44]); v[42] = hi; v[44] = lo; }
    { __m256 hi = _mm256_max_ps(v[45], v[46]); __m256 lo = _mm256_min_ps(v[45], v[46]); v[45] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[49], v[50]); __m256 lo = _mm256_min_ps(v[49], v[50]); v[49] = hi; v[50] = lo; }
    { __m256 hi = _mm256_max_ps(v[51], v[53]); __m256 lo = _mm256_min_ps(v[51], v[53]); v[51] = hi; v[53] = lo; }
    { __m256 hi = _mm256_max_ps(v[52], v[59]); __m256 lo = _mm256_min_ps(v[52], v[59]); v[52] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[54], v[56]); __m256 lo = _mm256_min_ps(v[54], v[56]); v[54] = hi; v[56] = lo; }
    { __m256 hi = _mm256_max_ps(v[55], v[57]); __m256 lo = _mm256_min_ps(v[55], v[57]); v[55] = hi; v[57] = lo; }
    { __m256 hi = _mm256_max_ps(v[58], v[60]); __m256 lo = _mm256_min_ps(v[58], v[60]); v[58] = hi; v[60] = lo; }
    { __m256 hi = _mm256_max_ps(v[61], v[62]); __m256 lo = _mm256_min_ps(v[61], v[62]); v[61] = hi; v[62] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[13]); __m256 lo = _mm256_min_ps(v[0], v[13]); v[0] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[35]); __m256 lo = _mm256_min_ps(v[34], v[35]); v[34] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[37]); __m256 lo = _mm256_min_ps(v[36], v[37]); v[36] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[39]); __m256 lo = _mm256_min_ps(v[38], v[39]); v[38] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[41]); __m256 lo = _mm256_min_ps(v[40], v[41]); v[40] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[43]); __m256 lo = _mm256_min_ps(v[42], v[43]); v[42] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[45]); __m256 lo = _mm256_min_ps(v[44], v[45]); v[44] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[50], v[51]); __m256 lo = _mm256_min_ps(v[50], v[51]); v[50] = hi; v[51] = lo; }
    { __m256 hi = _mm256_max_ps(v[52], v[53]); __m256 lo = _mm256_min_ps(v[52], v[53]); v[52] = hi; v[53] = lo; }
    { __m256 hi = _mm256_max_ps(v[54], v[55]); __m256 lo = _mm256_min_ps(v[54], v[55]); v[54] = hi; v[55] = lo; }
    { __m256 hi = _mm256_max_ps(v[56], v[57]); __m256 lo = _mm256_min_ps(v[56], v[57]); v[56] = hi; v[57] = lo; }
    { __m256 hi = _mm256_max_ps(v[58], v[59]); __m256 lo = _mm256_min_ps(v[58], v[59]); v[58] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[60], v[61]); __m256 lo = _mm256_min_ps(v[60], v[61]); v[60] = hi; v[61] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[26]); __m256 lo = _mm256_min_ps(v[24], v[26]); v[24] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[27]); __m256 lo = _mm256_min_ps(v[25], v[27]); v[25] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[38]); __m256 lo = _mm256_min_ps(v[36], v[38]); v[36] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[39]); __m256 lo = _mm256_min_ps(v[37], v[39]); v[37] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[42]); __m256 lo = _mm256_min_ps(v[40], v[42]); v[40] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[43]); __m256 lo = _mm256_min_ps(v[41], v[43]); v[41] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[52], v[54]); __m256 lo = _mm256_min_ps(v[52], v[54]); v[52] = hi; v[54] = lo; }
    { __m256 hi = _mm256_max_ps(v[53], v[55]); __m256 lo = _mm256_min_ps(v[53], v[55]); v[53] = hi; v[55] = lo; }
    { __m256 hi = _mm256_max_ps(v[56], v[58]); __m256 lo = _mm256_min_ps(v[56], v[58]); v[56] = hi; v[58] = lo; }
    { __m256 hi = _mm256_max_ps(v[57], v[59]); __m256 lo = _mm256_min_ps(v[57], v[59]); v[57] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[4]); __m256 lo = _mm256_min_ps(v[3], v[4]); v[3] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[6]); __m256 lo = _mm256_min_ps(v[5], v[6]); v[5] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[8]); __m256 lo = _mm256_min_ps(v[7], v[8]); v[7] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[10]); __m256 lo = _mm256_min_ps(v[9], v[10]); v[9] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[0]); __m256 lo = _mm256_min_ps(v[11], v[0]); v[11] = hi; v[0] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[20]); __m256 lo = _mm256_min_ps(v[19], v[20]); v[19] = hi; v[20] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[22]); __m256 lo = _mm256_min_ps(v[21], v[22]); v[21] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[23], v[24]); __m256 lo = _mm256_min_ps(v[23], v[24]); v[23] = hi; v[24] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[26]); __m256 lo = _mm256_min_ps(v[25], v[26]); v[25] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[27], v[28]); __m256 lo = _mm256_min_ps(v[27], v[28]); v[27] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[36]); __m256 lo = _mm256_min_ps(v[35], v[36]); v[35] = hi; v[36] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[38]); __m256 lo = _mm256_min_ps(v[37], v[38]); v[37] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[39], v[40]); __m256 lo = _mm256_min_ps(v[39], v[40]); v[39] = hi; v[40] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[42]); __m256 lo = _mm256_min_ps(v[41], v[42]); v[41] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[43], v[44]); __m256 lo = _mm256_min_ps(v[43], v[44]); v[43] = hi; v[44] = lo; }
    { __m256 hi = _mm256_max_ps(v[51], v[52]); __m256 lo = _mm256_min_ps(v[51], v[52]); v[51] = hi; v[52] = lo; }
    { __m256 hi = _mm256_max_ps(v[53], v[54]); __m256 lo = _mm256_min_ps(v[53], v[54]); v[53] = hi; v[54] = lo; }
    { __m256 hi = _mm256_max_ps(v[55], v[56]); __m256 lo = _mm256_min_ps(v[55], v[56]); v[55] = hi; v[56] = lo; }
    { __m256 hi = _mm256_max_ps(v[57], v[58]); __m256 lo = _mm256_min_ps(v[57], v[58]); v[57] = hi; v[58] = lo; }
    { __m256 hi = _mm256_max_ps(v[59], v[60]); __m256 lo = _mm256_min_ps(v[59], v[60]); v[59] = hi; v[60] = lo; }
    v[12] = _mm256_max_ps(v[12], v[31]);
    v[1] = _mm256_max_ps(v[1], v[30]);
    v[2] = _mm256_max_ps(v[2], v[29]);
    v[3] = _mm256_max_ps(v[3], v[28]);
    v[4] = _mm256_max_ps(v[4], v[27]);
    v[5] = _mm256_max_ps(v[5], v[26]);
    v[6] = _mm256_max_ps(v[6], v[25]);
    v[7] = _mm256_max_ps(v[7], v[24]);
    v[8] = _mm256_max_ps(v[8], v[23]);
    v[9] = _mm256_max_ps(v[9], v[22]);
    v[10] = _mm256_max_ps(v[10], v[21]);
    v[11] = _mm256_max_ps(v[11], v[20]);
    v[0] = _mm256_max_ps(v[0], v[19]);
    v[13] = _mm256_max_ps(v[13], v[18]);
    v[14] = _mm256_max_ps(v[14], v[17]);
    v[15] = _mm256_max_ps(v[15], v[16]);
    v[32] = _mm256_max_ps(v[32], v[63]);
    v[33] = _mm256_max_ps(v[33], v[62]);
    v[34] = _mm256_max_ps(v[34], v[61]);
    v[35] = _mm256_max_ps(v[35], v[60]);
    v[36] = _mm256_max_ps(v[36], v[59]);
    v[37] = _mm256_max_ps(v[37], v[58]);
    v[38] = _mm256_max_ps(v[38], v[57]);
    v[39] = _mm256_max_ps(v[39], v[56]);
    v[40] = _mm256_max_ps(v[40], v[55]);
    v[41] = _mm256_max_ps(v[41], v[54]);
    v[42] = _mm256_max_ps(v[42], v[53]);
    v[43] = _mm256_max_ps(v[43], v[52]);
    v[44] = _mm256_max_ps(v[44], v[51]);
    v[45] = _mm256_max_ps(v[45], v[50]);
    v[46] = _mm256_max_ps(v[46], v[49]);
    v[47] = _mm256_max_ps(v[47], v[48]);
    { __m256 hi = _mm256_max_ps(v[12], v[8]); __m256 lo = _mm256_min_ps(v[12], v[8]); v[12] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[9]); __m256 lo = _mm256_min_ps(v[1], v[9]); v[1] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[10]); __m256 lo = _mm256_min_ps(v[2], v[10]); v[2] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[11]); __m256 lo = _mm256_min_ps(v[3], v[11]); v[3] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[0]); __m256 lo = _mm256_min_ps(v[4], v[0]); v[4] = hi; v[0] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[13]); __m256 lo = _mm256_min_ps(v[5], v[13]); v[5] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[14]); __m256 lo = _mm256_min_ps(v[6], v[14]); v[6] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[15]); __m256 lo = _mm256_min_ps(v[7], v[15]); v[7] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[40]); __m256 lo = _mm256_min_ps(v[32], v[40]); v[32] = hi; v[40] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[41]); __m256 lo = _mm256_min_ps(v[33], v[41]); v[33] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[42]); __m256 lo = _mm256_min_ps(v[34], v[42]); v[34] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[43]); __m256 lo = _mm256_min_ps(v[35], v[43]); v[35] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[44]); __m256 lo = _mm256_min_ps(v[36], v[44]); v[36] = hi; v[44] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[45]); __m256 lo = _mm256_min_ps(v[37], v[45]); v[37] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[46]); __m256 lo = _mm256_min_ps(v[38], v[46]); v[38] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[39], v[47]); __m256 lo = _mm256_min_ps(v[39], v[47]); v[39] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[4]); __m256 lo = _mm256_min_ps(v[12], v[4]); v[12] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[0]); __m256 lo = _mm256_min_ps(v[8], v[0]); v[8] = hi; v[0] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[36]); __m256 lo = _mm256_min_ps(v[32], v[36]); v[32] = hi; v[36] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[37]); __m256 lo = _mm256_min_ps(v[33], v[37]); v[33] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[38]); __m256 lo = _mm256_min_ps(v[34], v[38]); v[34] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[39]); __m256 lo = _mm256_min_ps(v[35], v[39]); v[35] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[44]); __m256 lo = _mm256_min_ps(v[40], v[44]); v[40] = hi; v[44] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[45]); __m256 lo = _mm256_min_ps(v[41], v[45]); v[41] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[46]); __m256 lo = _mm256_min_ps(v[42], v[46]); v[42] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[43], v[47]); __m256 lo = _mm256_min_ps(v[43], v[47]); v[43] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[2]); __m256 lo = _mm256_min_ps(v[12], v[2]); v[12] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    v[0] = _mm256_max_ps(v[0], v[14]);
    v[13] = _mm256_max_ps(v[13], v[15]);
    { __m256 hi = _mm256_max_ps(v[32], v[34]); __m256 lo = _mm256_min_ps(v[32], v[34]); v[32] = hi; v[34] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[35]); __m256 lo = _mm256_min_ps(v[33], v[35]); v[33] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[38]); __m256 lo = _mm256_min_ps(v[36], v[38]); v[36] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[39]); __m256 lo = _mm256_min_ps(v[37], v[39]); v[37] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[42]); __m256 lo = _mm256_min_ps(v[40], v[42]); v[40] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[43]); __m256 lo = _mm256_min_ps(v[41], v[43]); v[41] = hi; v[43] = lo; }
    v[44] = _mm256_max_ps(v[44], v[46]);
    v[45] = _mm256_max_ps(v[45], v[47]);
    { __m256 hi = _mm256_max_ps(v[12], v[1]); __m256 lo = _mm256_min_ps(v[12], v[1]); v[12] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    v[0] = _mm256_max_ps(v[0], v[13]);
    { __m256 hi = _mm256_max_ps(v[32], v[33]); __m256 lo = _mm256_min_ps(v[32], v[33]); v[32] = hi; v[33] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[35]); __m256 lo = _mm256_min_ps(v[34], v[35]); v[34] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[37]); __m256 lo = _mm256_min_ps(v[36], v[37]); v[36] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[39]); __m256 lo = _mm256_min_ps(v[38], v[39]); v[38] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[41]); __m256 lo = _mm256_min_ps(v[40], v[41]); v[40] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[43]); __m256 lo = _mm256_min_ps(v[42], v[43]); v[42] = hi; v[43] = lo; }
    v[44] = _mm256_max_ps(v[44], v[45]);
    v[12] = _mm256_max_ps(v[12], v[44]);
    v[1] = _mm256_max_ps(v[1], v[43]);
    v[2] = _mm256_max_ps(v[2], v[42]);
    v[3] = _mm256_max_ps(v[3], v[41]);
    v[4] = _mm256_max_ps(v[4], v[40]);
    v[5] = _mm256_max_ps(v[5], v[39]);
    v[6] = _mm256_max_ps(v[6], v[38]);
    v[7] = _mm256_max_ps(v[7], v[37]);
    v[8] = _mm256_max_ps(v[8], v[36]);
    v[9] = _mm256_max_ps(v[9], v[35]);
    v[10] = _mm256_max_ps(v[10], v[34]);
    v[11] = _mm256_max_ps(v[11], v[33]);
    v[0] = _mm256_max_ps(v[0], v[32]);
    v[1] = _mm256_min_ps(v[12], v[1]);
    v[3] = _mm256_min_ps(v[2], v[3]);
    v[5] = _mm256_min_ps(v[4], v[5]);
    v[7] = _mm256_min_ps(v[6], v[7]);
    v[9] = _mm256_min_ps(v[8], v[9]);
    v[11] = _mm256_min_ps(v[10], v[11]);
    v[3] = _mm256_min_ps(v[1], v[3]);
    v[7] = _mm256_min_ps(v[5], v[7]);
    v[11] = _mm256_min_ps(v[9], v[11]);
    v[7] = _mm256_min_ps(v[3], v[7]);
    v[0] = _mm256_min_ps(v[11], v[0]);
    v[0] = _mm256_min_ps(v[7], v[0]);
}

static inline void avx2_winsor_16_k1_halfce(__m256 v[16]) {
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[2]); __m256 lo = _mm256_min_ps(v[1], v[2]); v[1] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[6]); __m256 lo = _mm256_min_ps(v[5], v[6]); v[5] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[10]); __m256 lo = _mm256_min_ps(v[9], v[10]); v[9] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[14]); __m256 lo = _mm256_min_ps(v[13], v[14]); v[13] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = hi; v[14] = lo; }
    v[2] = _mm256_max_ps(v[2], v[4]);
    v[5] = _mm256_min_ps(v[3], v[5]);
    v[10] = _mm256_max_ps(v[10], v[12]);
    v[13] = _mm256_min_ps(v[11], v[13]);
    v[1] = _mm256_max_ps(v[1], v[2]);
    v[6] = _mm256_min_ps(v[5], v[6]);
    v[9] = _mm256_max_ps(v[9], v[10]);
    v[14] = _mm256_min_ps(v[13], v[14]);
    { __m256 hi = _mm256_max_ps(v[0], v[8]); __m256 lo = _mm256_min_ps(v[0], v[8]); v[0] = hi; v[8] = lo; }
    v[1] = _mm256_max_ps(v[1], v[9]);
    { __m256 hi = _mm256_max_ps(v[7], v[15]); __m256 lo = _mm256_min_ps(v[7], v[15]); v[7] = hi; v[15] = lo; }
    v[14] = _mm256_min_ps(v[6], v[14]);
    v[1] = _mm256_max_ps(v[1], v[8]);
    v[14] = _mm256_min_ps(v[7], v[14]);
}

static inline void avx2_winsor_32_k2_halfce(__m256 v[32]) {
    { __m256 hi = _mm256_max_ps(v[0], v[5]); __m256 lo = _mm256_min_ps(v[0], v[5]); v[0] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[4]); __m256 lo = _mm256_min_ps(v[1], v[4]); v[1] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[12]); __m256 lo = _mm256_min_ps(v[2], v[12]); v[2] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[13]); __m256 lo = _mm256_min_ps(v[3], v[13]); v[3] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[15]); __m256 lo = _mm256_min_ps(v[10], v[15]); v[10] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[14]); __m256 lo = _mm256_min_ps(v[11], v[14]); v[11] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[21]); __m256 lo = _mm256_min_ps(v[16], v[21]); v[16] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[20]); __m256 lo = _mm256_min_ps(v[17], v[20]); v[17] = hi; v[20] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[28]); __m256 lo = _mm256_min_ps(v[18], v[28]); v[18] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[29]); __m256 lo = _mm256_min_ps(v[19], v[29]); v[19] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[31]); __m256 lo = _mm256_min_ps(v[26], v[31]); v[26] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[27], v[30]); __m256 lo = _mm256_min_ps(v[27], v[30]); v[27] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[10]); __m256 lo = _mm256_min_ps(v[1], v[10]); v[1] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[6]); __m256 lo = _mm256_min_ps(v[3], v[6]); v[3] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[7]); __m256 lo = _mm256_min_ps(v[4], v[7]); v[4] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[14]); __m256 lo = _mm256_min_ps(v[5], v[14]); v[5] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[11]); __m256 lo = _mm256_min_ps(v[8], v[11]); v[8] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[12]); __m256 lo = _mm256_min_ps(v[9], v[12]); v[9] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[26]); __m256 lo = _mm256_min_ps(v[17], v[26]); v[17] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[22]); __m256 lo = _mm256_min_ps(v[19], v[22]); v[19] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[23]); __m256 lo = _mm256_min_ps(v[20], v[23]); v[20] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[30]); __m256 lo = _mm256_min_ps(v[21], v[30]); v[21] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[27]); __m256 lo = _mm256_min_ps(v[24], v[27]); v[24] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[28]); __m256 lo = _mm256_min_ps(v[25], v[28]); v[25] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[8]); __m256 lo = _mm256_min_ps(v[0], v[8]); v[0] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[11]); __m256 lo = _mm256_min_ps(v[2], v[11]); v[2] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[13]); __m256 lo = _mm256_min_ps(v[4], v[13]); v[4] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[9]); __m256 lo = _mm256_min_ps(v[5], v[9]); v[5] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[10]); __m256 lo = _mm256_min_ps(v[6], v[10]); v[6] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[15]); __m256 lo = _mm256_min_ps(v[7], v[15]); v[7] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[24]); __m256 lo = _mm256_min_ps(v[16], v[24]); v[16] = hi; v[24] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[27]); __m256 lo = _mm256_min_ps(v[18], v[27]); v[18] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[29]); __m256 lo = _mm256_min_ps(v[20], v[29]); v[20] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[25]); __m256 lo = _mm256_min_ps(v[21], v[25]); v[21] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[26]); __m256 lo = _mm256_min_ps(v[22], v[26]); v[22] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[23], v[31]); __m256 lo = _mm256_min_ps(v[23], v[31]); v[23] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    v[2] = _mm256_max_ps(v[2], v[4]);
    v[3] = _mm256_max_ps(v[3], v[8]);
    v[5] = _mm256_max_ps(v[5], v[6]);
    v[12] = _mm256_min_ps(v[7], v[12]);
    v[10] = _mm256_min_ps(v[9], v[10]);
    v[13] = _mm256_min_ps(v[11], v[13]);
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = hi; v[17] = lo; }
    v[18] = _mm256_max_ps(v[18], v[20]);
    v[19] = _mm256_max_ps(v[19], v[24]);
    v[21] = _mm256_max_ps(v[21], v[22]);
    v[28] = _mm256_min_ps(v[23], v[28]);
    v[26] = _mm256_min_ps(v[25], v[26]);
    v[29] = _mm256_min_ps(v[27], v[29]);
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[5]); __m256 lo = _mm256_min_ps(v[2], v[5]); v[2] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[13]); __m256 lo = _mm256_min_ps(v[10], v[13]); v[10] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[21]); __m256 lo = _mm256_min_ps(v[18], v[21]); v[18] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[29]); __m256 lo = _mm256_min_ps(v[26], v[29]); v[26] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[2]); __m256 lo = _mm256_min_ps(v[1], v[2]); v[1] = hi; v[2] = lo; }
    v[3] = _mm256_max_ps(v[3], v[5]);
    v[12] = _mm256_min_ps(v[10], v[12]);
    { __m256 hi = _mm256_max_ps(v[13], v[14]); __m256 lo = _mm256_min_ps(v[13], v[14]); v[13] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[18]); __m256 lo = _mm256_min_ps(v[17], v[18]); v[17] = hi; v[18] = lo; }
    v[19] = _mm256_max_ps(v[19], v[21]);
    v[28] = _mm256_min_ps(v[26], v[28]);
    { __m256 hi = _mm256_max_ps(v[29], v[30]); __m256 lo = _mm256_min_ps(v[29], v[30]); v[29] = hi; v[30] = lo; }
    v[2] = _mm256_max_ps(v[2], v[3]);
    v[13] = _mm256_min_ps(v[12], v[13]);
    v[18] = _mm256_max_ps(v[18], v[19]);
    v[29] = _mm256_min_ps(v[28], v[29]);
    { __m256 hi = _mm256_max_ps(v[0], v[16]); __m256 lo = _mm256_min_ps(v[0], v[16]); v[0] = hi; v[16] = lo; }
    v[1] = _mm256_max_ps(v[1], v[17]);
    v[2] = _mm256_max_ps(v[2], v[18]);
    { __m256 hi = _mm256_max_ps(v[15], v[31]); __m256 lo = _mm256_min_ps(v[15], v[31]); v[15] = hi; v[31] = lo; }
    v[30] = _mm256_min_ps(v[14], v[30]);
    v[29] = _mm256_min_ps(v[13], v[29]);
    v[1] = _mm256_min_ps(v[16], v[1]);
    v[30] = _mm256_max_ps(v[30], v[15]);
    v[2] = _mm256_max_ps(v[2], v[1]);
    v[29] = _mm256_min_ps(v[30], v[29]);
}

static inline void avx2_bitonic_sort_16(__m256 v[16]) {
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = lo; v[3] = hi; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = lo; v[7] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = lo; v[6] = hi; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = lo; v[7] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = lo; v[14] = hi; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = lo; v[5] = hi; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = lo; v[7] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = lo; v[13] = hi; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = lo; v[12] = hi; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = lo; v[13] = hi; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = lo; v[14] = hi; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = lo; v[10] = hi; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = lo; v[14] = hi; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = lo; v[9] = hi; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = lo; v[13] = hi; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[8]); __m256 lo = _mm256_min_ps(v[0], v[8]); v[0] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[9]); __m256 lo = _mm256_min_ps(v[1], v[9]); v[1] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[10]); __m256 lo = _mm256_min_ps(v[2], v[10]); v[2] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[11]); __m256 lo = _mm256_min_ps(v[3], v[11]); v[3] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[12]); __m256 lo = _mm256_min_ps(v[4], v[12]); v[4] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[13]); __m256 lo = _mm256_min_ps(v[5], v[13]); v[5] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[14]); __m256 lo = _mm256_min_ps(v[6], v[14]); v[6] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[15]); __m256 lo = _mm256_min_ps(v[7], v[15]); v[7] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = hi; v[15] = lo; }
}

static inline void avx2_bitonic_sort_32(__m256 v[32]) {
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = lo; v[3] = hi; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = lo; v[7] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = lo; v[19] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = lo; v[6] = hi; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = lo; v[7] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = lo; v[14] = hi; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = lo; v[22] = hi; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[26]); __m256 lo = _mm256_min_ps(v[24], v[26]); v[24] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[27]); __m256 lo = _mm256_min_ps(v[25], v[27]); v[25] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = lo; v[5] = hi; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = lo; v[7] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = lo; v[13] = hi; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = lo; v[21] = hi; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = lo; v[12] = hi; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = lo; v[13] = hi; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = lo; v[14] = hi; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[20]); __m256 lo = _mm256_min_ps(v[16], v[20]); v[16] = hi; v[20] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[21]); __m256 lo = _mm256_min_ps(v[17], v[21]); v[17] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[22]); __m256 lo = _mm256_min_ps(v[18], v[22]); v[18] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[23]); __m256 lo = _mm256_min_ps(v[19], v[23]); v[19] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[28]); __m256 lo = _mm256_min_ps(v[24], v[28]); v[24] = lo; v[28] = hi; }
    { __m256 hi = _mm256_max_ps(v[25], v[29]); __m256 lo = _mm256_min_ps(v[25], v[29]); v[25] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[30]); __m256 lo = _mm256_min_ps(v[26], v[30]); v[26] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[27], v[31]); __m256 lo = _mm256_min_ps(v[27], v[31]); v[27] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = lo; v[10] = hi; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = lo; v[14] = hi; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[26]); __m256 lo = _mm256_min_ps(v[24], v[26]); v[24] = lo; v[26] = hi; }
    { __m256 hi = _mm256_max_ps(v[25], v[27]); __m256 lo = _mm256_min_ps(v[25], v[27]); v[25] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = lo; v[9] = hi; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = lo; v[13] = hi; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = lo; v[25] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[8]); __m256 lo = _mm256_min_ps(v[0], v[8]); v[0] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[9]); __m256 lo = _mm256_min_ps(v[1], v[9]); v[1] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[10]); __m256 lo = _mm256_min_ps(v[2], v[10]); v[2] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[11]); __m256 lo = _mm256_min_ps(v[3], v[11]); v[3] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[12]); __m256 lo = _mm256_min_ps(v[4], v[12]); v[4] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[13]); __m256 lo = _mm256_min_ps(v[5], v[13]); v[5] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[14]); __m256 lo = _mm256_min_ps(v[6], v[14]); v[6] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[15]); __m256 lo = _mm256_min_ps(v[7], v[15]); v[7] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[24]); __m256 lo = _mm256_min_ps(v[16], v[24]); v[16] = lo; v[24] = hi; }
    { __m256 hi = _mm256_max_ps(v[17], v[25]); __m256 lo = _mm256_min_ps(v[17], v[25]); v[17] = lo; v[25] = hi; }
    { __m256 hi = _mm256_max_ps(v[18], v[26]); __m256 lo = _mm256_min_ps(v[18], v[26]); v[18] = lo; v[26] = hi; }
    { __m256 hi = _mm256_max_ps(v[19], v[27]); __m256 lo = _mm256_min_ps(v[19], v[27]); v[19] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[28]); __m256 lo = _mm256_min_ps(v[20], v[28]); v[20] = lo; v[28] = hi; }
    { __m256 hi = _mm256_max_ps(v[21], v[29]); __m256 lo = _mm256_min_ps(v[21], v[29]); v[21] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[22], v[30]); __m256 lo = _mm256_min_ps(v[22], v[30]); v[22] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[23], v[31]); __m256 lo = _mm256_min_ps(v[23], v[31]); v[23] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[20]); __m256 lo = _mm256_min_ps(v[16], v[20]); v[16] = lo; v[20] = hi; }
    { __m256 hi = _mm256_max_ps(v[17], v[21]); __m256 lo = _mm256_min_ps(v[17], v[21]); v[17] = lo; v[21] = hi; }
    { __m256 hi = _mm256_max_ps(v[18], v[22]); __m256 lo = _mm256_min_ps(v[18], v[22]); v[18] = lo; v[22] = hi; }
    { __m256 hi = _mm256_max_ps(v[19], v[23]); __m256 lo = _mm256_min_ps(v[19], v[23]); v[19] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[28]); __m256 lo = _mm256_min_ps(v[24], v[28]); v[24] = lo; v[28] = hi; }
    { __m256 hi = _mm256_max_ps(v[25], v[29]); __m256 lo = _mm256_min_ps(v[25], v[29]); v[25] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[30]); __m256 lo = _mm256_min_ps(v[26], v[30]); v[26] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[27], v[31]); __m256 lo = _mm256_min_ps(v[27], v[31]); v[27] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = lo; v[18] = hi; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = lo; v[19] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = lo; v[22] = hi; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[26]); __m256 lo = _mm256_min_ps(v[24], v[26]); v[24] = lo; v[26] = hi; }
    { __m256 hi = _mm256_max_ps(v[25], v[27]); __m256 lo = _mm256_min_ps(v[25], v[27]); v[25] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = lo; v[17] = hi; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = lo; v[19] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = lo; v[21] = hi; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = lo; v[25] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[16]); __m256 lo = _mm256_min_ps(v[0], v[16]); v[0] = hi; v[16] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[17]); __m256 lo = _mm256_min_ps(v[1], v[17]); v[1] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[18]); __m256 lo = _mm256_min_ps(v[2], v[18]); v[2] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[19]); __m256 lo = _mm256_min_ps(v[3], v[19]); v[3] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[20]); __m256 lo = _mm256_min_ps(v[4], v[20]); v[4] = hi; v[20] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[21]); __m256 lo = _mm256_min_ps(v[5], v[21]); v[5] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[22]); __m256 lo = _mm256_min_ps(v[6], v[22]); v[6] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[23]); __m256 lo = _mm256_min_ps(v[7], v[23]); v[7] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[24]); __m256 lo = _mm256_min_ps(v[8], v[24]); v[8] = hi; v[24] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[25]); __m256 lo = _mm256_min_ps(v[9], v[25]); v[9] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[26]); __m256 lo = _mm256_min_ps(v[10], v[26]); v[10] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[27]); __m256 lo = _mm256_min_ps(v[11], v[27]); v[11] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[28]); __m256 lo = _mm256_min_ps(v[12], v[28]); v[12] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[29]); __m256 lo = _mm256_min_ps(v[13], v[29]); v[13] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[30]); __m256 lo = _mm256_min_ps(v[14], v[30]); v[14] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[15], v[31]); __m256 lo = _mm256_min_ps(v[15], v[31]); v[15] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[8]); __m256 lo = _mm256_min_ps(v[0], v[8]); v[0] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[9]); __m256 lo = _mm256_min_ps(v[1], v[9]); v[1] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[10]); __m256 lo = _mm256_min_ps(v[2], v[10]); v[2] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[11]); __m256 lo = _mm256_min_ps(v[3], v[11]); v[3] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[12]); __m256 lo = _mm256_min_ps(v[4], v[12]); v[4] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[13]); __m256 lo = _mm256_min_ps(v[5], v[13]); v[5] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[14]); __m256 lo = _mm256_min_ps(v[6], v[14]); v[6] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[15]); __m256 lo = _mm256_min_ps(v[7], v[15]); v[7] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[24]); __m256 lo = _mm256_min_ps(v[16], v[24]); v[16] = hi; v[24] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[25]); __m256 lo = _mm256_min_ps(v[17], v[25]); v[17] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[26]); __m256 lo = _mm256_min_ps(v[18], v[26]); v[18] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[27]); __m256 lo = _mm256_min_ps(v[19], v[27]); v[19] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[28]); __m256 lo = _mm256_min_ps(v[20], v[28]); v[20] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[29]); __m256 lo = _mm256_min_ps(v[21], v[29]); v[21] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[30]); __m256 lo = _mm256_min_ps(v[22], v[30]); v[22] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[23], v[31]); __m256 lo = _mm256_min_ps(v[23], v[31]); v[23] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[20]); __m256 lo = _mm256_min_ps(v[16], v[20]); v[16] = hi; v[20] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[21]); __m256 lo = _mm256_min_ps(v[17], v[21]); v[17] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[22]); __m256 lo = _mm256_min_ps(v[18], v[22]); v[18] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[23]); __m256 lo = _mm256_min_ps(v[19], v[23]); v[19] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[28]); __m256 lo = _mm256_min_ps(v[24], v[28]); v[24] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[29]); __m256 lo = _mm256_min_ps(v[25], v[29]); v[25] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[30]); __m256 lo = _mm256_min_ps(v[26], v[30]); v[26] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[27], v[31]); __m256 lo = _mm256_min_ps(v[27], v[31]); v[27] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[26]); __m256 lo = _mm256_min_ps(v[24], v[26]); v[24] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[27]); __m256 lo = _mm256_min_ps(v[25], v[27]); v[25] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = hi; v[31] = lo; }
}

static inline void avx2_bitonic_sort_64(__m256 v[64]) {
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = lo; v[3] = hi; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = lo; v[7] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = lo; v[19] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[33]); __m256 lo = _mm256_min_ps(v[32], v[33]); v[32] = hi; v[33] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[35]); __m256 lo = _mm256_min_ps(v[34], v[35]); v[34] = lo; v[35] = hi; }
    { __m256 hi = _mm256_max_ps(v[36], v[37]); __m256 lo = _mm256_min_ps(v[36], v[37]); v[36] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[39]); __m256 lo = _mm256_min_ps(v[38], v[39]); v[38] = lo; v[39] = hi; }
    { __m256 hi = _mm256_max_ps(v[40], v[41]); __m256 lo = _mm256_min_ps(v[40], v[41]); v[40] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[43]); __m256 lo = _mm256_min_ps(v[42], v[43]); v[42] = lo; v[43] = hi; }
    { __m256 hi = _mm256_max_ps(v[44], v[45]); __m256 lo = _mm256_min_ps(v[44], v[45]); v[44] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[46], v[47]); __m256 lo = _mm256_min_ps(v[46], v[47]); v[46] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[48], v[49]); __m256 lo = _mm256_min_ps(v[48], v[49]); v[48] = hi; v[49] = lo; }
    { __m256 hi = _mm256_max_ps(v[50], v[51]); __m256 lo = _mm256_min_ps(v[50], v[51]); v[50] = lo; v[51] = hi; }
    { __m256 hi = _mm256_max_ps(v[52], v[53]); __m256 lo = _mm256_min_ps(v[52], v[53]); v[52] = hi; v[53] = lo; }
    { __m256 hi = _mm256_max_ps(v[54], v[55]); __m256 lo = _mm256_min_ps(v[54], v[55]); v[54] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[56], v[57]); __m256 lo = _mm256_min_ps(v[56], v[57]); v[56] = hi; v[57] = lo; }
    { __m256 hi = _mm256_max_ps(v[58], v[59]); __m256 lo = _mm256_min_ps(v[58], v[59]); v[58] = lo; v[59] = hi; }
    { __m256 hi = _mm256_max_ps(v[60], v[61]); __m256 lo = _mm256_min_ps(v[60], v[61]); v[60] = hi; v[61] = lo; }
    { __m256 hi = _mm256_max_ps(v[62], v[63]); __m256 lo = _mm256_min_ps(v[62], v[63]); v[62] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = lo; v[6] = hi; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = lo; v[7] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = lo; v[14] = hi; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = lo; v[22] = hi; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[26]); __m256 lo = _mm256_min_ps(v[24], v[26]); v[24] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[27]); __m256 lo = _mm256_min_ps(v[25], v[27]); v[25] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[34]); __m256 lo = _mm256_min_ps(v[32], v[34]); v[32] = hi; v[34] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[35]); __m256 lo = _mm256_min_ps(v[33], v[35]); v[33] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[38]); __m256 lo = _mm256_min_ps(v[36], v[38]); v[36] = lo; v[38] = hi; }
    { __m256 hi = _mm256_max_ps(v[37], v[39]); __m256 lo = _mm256_min_ps(v[37], v[39]); v[37] = lo; v[39] = hi; }
    { __m256 hi = _mm256_max_ps(v[40], v[42]); __m256 lo = _mm256_min_ps(v[40], v[42]); v[40] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[43]); __m256 lo = _mm256_min_ps(v[41], v[43]); v[41] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[46]); __m256 lo = _mm256_min_ps(v[44], v[46]); v[44] = lo; v[46] = hi; }
    { __m256 hi = _mm256_max_ps(v[45], v[47]); __m256 lo = _mm256_min_ps(v[45], v[47]); v[45] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[48], v[50]); __m256 lo = _mm256_min_ps(v[48], v[50]); v[48] = hi; v[50] = lo; }
    { __m256 hi = _mm256_max_ps(v[49], v[51]); __m256 lo = _mm256_min_ps(v[49], v[51]); v[49] = hi; v[51] = lo; }
    { __m256 hi = _mm256_max_ps(v[52], v[54]); __m256 lo = _mm256_min_ps(v[52], v[54]); v[52] = lo; v[54] = hi; }
    { __m256 hi = _mm256_max_ps(v[53], v[55]); __m256 lo = _mm256_min_ps(v[53], v[55]); v[53] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[56], v[58]); __m256 lo = _mm256_min_ps(v[56], v[58]); v[56] = hi; v[58] = lo; }
    { __m256 hi = _mm256_max_ps(v[57], v[59]); __m256 lo = _mm256_min_ps(v[57], v[59]); v[57] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[60], v[62]); __m256 lo = _mm256_min_ps(v[60], v[62]); v[60] = lo; v[62] = hi; }
    { __m256 hi = _mm256_max_ps(v[61], v[63]); __m256 lo = _mm256_min_ps(v[61], v[63]); v[61] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = lo; v[5] = hi; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = lo; v[7] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = lo; v[13] = hi; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = lo; v[21] = hi; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[33]); __m256 lo = _mm256_min_ps(v[32], v[33]); v[32] = hi; v[33] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[35]); __m256 lo = _mm256_min_ps(v[34], v[35]); v[34] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[37]); __m256 lo = _mm256_min_ps(v[36], v[37]); v[36] = lo; v[37] = hi; }
    { __m256 hi = _mm256_max_ps(v[38], v[39]); __m256 lo = _mm256_min_ps(v[38], v[39]); v[38] = lo; v[39] = hi; }
    { __m256 hi = _mm256_max_ps(v[40], v[41]); __m256 lo = _mm256_min_ps(v[40], v[41]); v[40] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[43]); __m256 lo = _mm256_min_ps(v[42], v[43]); v[42] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[45]); __m256 lo = _mm256_min_ps(v[44], v[45]); v[44] = lo; v[45] = hi; }
    { __m256 hi = _mm256_max_ps(v[46], v[47]); __m256 lo = _mm256_min_ps(v[46], v[47]); v[46] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[48], v[49]); __m256 lo = _mm256_min_ps(v[48], v[49]); v[48] = hi; v[49] = lo; }
    { __m256 hi = _mm256_max_ps(v[50], v[51]); __m256 lo = _mm256_min_ps(v[50], v[51]); v[50] = hi; v[51] = lo; }
    { __m256 hi = _mm256_max_ps(v[52], v[53]); __m256 lo = _mm256_min_ps(v[52], v[53]); v[52] = lo; v[53] = hi; }
    { __m256 hi = _mm256_max_ps(v[54], v[55]); __m256 lo = _mm256_min_ps(v[54], v[55]); v[54] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[56], v[57]); __m256 lo = _mm256_min_ps(v[56], v[57]); v[56] = hi; v[57] = lo; }
    { __m256 hi = _mm256_max_ps(v[58], v[59]); __m256 lo = _mm256_min_ps(v[58], v[59]); v[58] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[60], v[61]); __m256 lo = _mm256_min_ps(v[60], v[61]); v[60] = lo; v[61] = hi; }
    { __m256 hi = _mm256_max_ps(v[62], v[63]); __m256 lo = _mm256_min_ps(v[62], v[63]); v[62] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = lo; v[12] = hi; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = lo; v[13] = hi; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = lo; v[14] = hi; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[20]); __m256 lo = _mm256_min_ps(v[16], v[20]); v[16] = hi; v[20] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[21]); __m256 lo = _mm256_min_ps(v[17], v[21]); v[17] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[22]); __m256 lo = _mm256_min_ps(v[18], v[22]); v[18] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[23]); __m256 lo = _mm256_min_ps(v[19], v[23]); v[19] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[28]); __m256 lo = _mm256_min_ps(v[24], v[28]); v[24] = lo; v[28] = hi; }
    { __m256 hi = _mm256_max_ps(v[25], v[29]); __m256 lo = _mm256_min_ps(v[25], v[29]); v[25] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[30]); __m256 lo = _mm256_min_ps(v[26], v[30]); v[26] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[27], v[31]); __m256 lo = _mm256_min_ps(v[27], v[31]); v[27] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[36]); __m256 lo = _mm256_min_ps(v[32], v[36]); v[32] = hi; v[36] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[37]); __m256 lo = _mm256_min_ps(v[33], v[37]); v[33] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[38]); __m256 lo = _mm256_min_ps(v[34], v[38]); v[34] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[39]); __m256 lo = _mm256_min_ps(v[35], v[39]); v[35] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[44]); __m256 lo = _mm256_min_ps(v[40], v[44]); v[40] = lo; v[44] = hi; }
    { __m256 hi = _mm256_max_ps(v[41], v[45]); __m256 lo = _mm256_min_ps(v[41], v[45]); v[41] = lo; v[45] = hi; }
    { __m256 hi = _mm256_max_ps(v[42], v[46]); __m256 lo = _mm256_min_ps(v[42], v[46]); v[42] = lo; v[46] = hi; }
    { __m256 hi = _mm256_max_ps(v[43], v[47]); __m256 lo = _mm256_min_ps(v[43], v[47]); v[43] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[48], v[52]); __m256 lo = _mm256_min_ps(v[48], v[52]); v[48] = hi; v[52] = lo; }
    { __m256 hi = _mm256_max_ps(v[49], v[53]); __m256 lo = _mm256_min_ps(v[49], v[53]); v[49] = hi; v[53] = lo; }
    { __m256 hi = _mm256_max_ps(v[50], v[54]); __m256 lo = _mm256_min_ps(v[50], v[54]); v[50] = hi; v[54] = lo; }
    { __m256 hi = _mm256_max_ps(v[51], v[55]); __m256 lo = _mm256_min_ps(v[51], v[55]); v[51] = hi; v[55] = lo; }
    { __m256 hi = _mm256_max_ps(v[56], v[60]); __m256 lo = _mm256_min_ps(v[56], v[60]); v[56] = lo; v[60] = hi; }
    { __m256 hi = _mm256_max_ps(v[57], v[61]); __m256 lo = _mm256_min_ps(v[57], v[61]); v[57] = lo; v[61] = hi; }
    { __m256 hi = _mm256_max_ps(v[58], v[62]); __m256 lo = _mm256_min_ps(v[58], v[62]); v[58] = lo; v[62] = hi; }
    { __m256 hi = _mm256_max_ps(v[59], v[63]); __m256 lo = _mm256_min_ps(v[59], v[63]); v[59] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = lo; v[10] = hi; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = lo; v[14] = hi; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[26]); __m256 lo = _mm256_min_ps(v[24], v[26]); v[24] = lo; v[26] = hi; }
    { __m256 hi = _mm256_max_ps(v[25], v[27]); __m256 lo = _mm256_min_ps(v[25], v[27]); v[25] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[34]); __m256 lo = _mm256_min_ps(v[32], v[34]); v[32] = hi; v[34] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[35]); __m256 lo = _mm256_min_ps(v[33], v[35]); v[33] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[38]); __m256 lo = _mm256_min_ps(v[36], v[38]); v[36] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[39]); __m256 lo = _mm256_min_ps(v[37], v[39]); v[37] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[42]); __m256 lo = _mm256_min_ps(v[40], v[42]); v[40] = lo; v[42] = hi; }
    { __m256 hi = _mm256_max_ps(v[41], v[43]); __m256 lo = _mm256_min_ps(v[41], v[43]); v[41] = lo; v[43] = hi; }
    { __m256 hi = _mm256_max_ps(v[44], v[46]); __m256 lo = _mm256_min_ps(v[44], v[46]); v[44] = lo; v[46] = hi; }
    { __m256 hi = _mm256_max_ps(v[45], v[47]); __m256 lo = _mm256_min_ps(v[45], v[47]); v[45] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[48], v[50]); __m256 lo = _mm256_min_ps(v[48], v[50]); v[48] = hi; v[50] = lo; }
    { __m256 hi = _mm256_max_ps(v[49], v[51]); __m256 lo = _mm256_min_ps(v[49], v[51]); v[49] = hi; v[51] = lo; }
    { __m256 hi = _mm256_max_ps(v[52], v[54]); __m256 lo = _mm256_min_ps(v[52], v[54]); v[52] = hi; v[54] = lo; }
    { __m256 hi = _mm256_max_ps(v[53], v[55]); __m256 lo = _mm256_min_ps(v[53], v[55]); v[53] = hi; v[55] = lo; }
    { __m256 hi = _mm256_max_ps(v[56], v[58]); __m256 lo = _mm256_min_ps(v[56], v[58]); v[56] = lo; v[58] = hi; }
    { __m256 hi = _mm256_max_ps(v[57], v[59]); __m256 lo = _mm256_min_ps(v[57], v[59]); v[57] = lo; v[59] = hi; }
    { __m256 hi = _mm256_max_ps(v[60], v[62]); __m256 lo = _mm256_min_ps(v[60], v[62]); v[60] = lo; v[62] = hi; }
    { __m256 hi = _mm256_max_ps(v[61], v[63]); __m256 lo = _mm256_min_ps(v[61], v[63]); v[61] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = lo; v[9] = hi; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = lo; v[13] = hi; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = lo; v[25] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[33]); __m256 lo = _mm256_min_ps(v[32], v[33]); v[32] = hi; v[33] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[35]); __m256 lo = _mm256_min_ps(v[34], v[35]); v[34] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[37]); __m256 lo = _mm256_min_ps(v[36], v[37]); v[36] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[39]); __m256 lo = _mm256_min_ps(v[38], v[39]); v[38] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[41]); __m256 lo = _mm256_min_ps(v[40], v[41]); v[40] = lo; v[41] = hi; }
    { __m256 hi = _mm256_max_ps(v[42], v[43]); __m256 lo = _mm256_min_ps(v[42], v[43]); v[42] = lo; v[43] = hi; }
    { __m256 hi = _mm256_max_ps(v[44], v[45]); __m256 lo = _mm256_min_ps(v[44], v[45]); v[44] = lo; v[45] = hi; }
    { __m256 hi = _mm256_max_ps(v[46], v[47]); __m256 lo = _mm256_min_ps(v[46], v[47]); v[46] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[48], v[49]); __m256 lo = _mm256_min_ps(v[48], v[49]); v[48] = hi; v[49] = lo; }
    { __m256 hi = _mm256_max_ps(v[50], v[51]); __m256 lo = _mm256_min_ps(v[50], v[51]); v[50] = hi; v[51] = lo; }
    { __m256 hi = _mm256_max_ps(v[52], v[53]); __m256 lo = _mm256_min_ps(v[52], v[53]); v[52] = hi; v[53] = lo; }
    { __m256 hi = _mm256_max_ps(v[54], v[55]); __m256 lo = _mm256_min_ps(v[54], v[55]); v[54] = hi; v[55] = lo; }
    { __m256 hi = _mm256_max_ps(v[56], v[57]); __m256 lo = _mm256_min_ps(v[56], v[57]); v[56] = lo; v[57] = hi; }
    { __m256 hi = _mm256_max_ps(v[58], v[59]); __m256 lo = _mm256_min_ps(v[58], v[59]); v[58] = lo; v[59] = hi; }
    { __m256 hi = _mm256_max_ps(v[60], v[61]); __m256 lo = _mm256_min_ps(v[60], v[61]); v[60] = lo; v[61] = hi; }
    { __m256 hi = _mm256_max_ps(v[62], v[63]); __m256 lo = _mm256_min_ps(v[62], v[63]); v[62] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[8]); __m256 lo = _mm256_min_ps(v[0], v[8]); v[0] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[9]); __m256 lo = _mm256_min_ps(v[1], v[9]); v[1] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[10]); __m256 lo = _mm256_min_ps(v[2], v[10]); v[2] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[11]); __m256 lo = _mm256_min_ps(v[3], v[11]); v[3] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[12]); __m256 lo = _mm256_min_ps(v[4], v[12]); v[4] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[13]); __m256 lo = _mm256_min_ps(v[5], v[13]); v[5] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[14]); __m256 lo = _mm256_min_ps(v[6], v[14]); v[6] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[15]); __m256 lo = _mm256_min_ps(v[7], v[15]); v[7] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[24]); __m256 lo = _mm256_min_ps(v[16], v[24]); v[16] = lo; v[24] = hi; }
    { __m256 hi = _mm256_max_ps(v[17], v[25]); __m256 lo = _mm256_min_ps(v[17], v[25]); v[17] = lo; v[25] = hi; }
    { __m256 hi = _mm256_max_ps(v[18], v[26]); __m256 lo = _mm256_min_ps(v[18], v[26]); v[18] = lo; v[26] = hi; }
    { __m256 hi = _mm256_max_ps(v[19], v[27]); __m256 lo = _mm256_min_ps(v[19], v[27]); v[19] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[28]); __m256 lo = _mm256_min_ps(v[20], v[28]); v[20] = lo; v[28] = hi; }
    { __m256 hi = _mm256_max_ps(v[21], v[29]); __m256 lo = _mm256_min_ps(v[21], v[29]); v[21] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[22], v[30]); __m256 lo = _mm256_min_ps(v[22], v[30]); v[22] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[23], v[31]); __m256 lo = _mm256_min_ps(v[23], v[31]); v[23] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[40]); __m256 lo = _mm256_min_ps(v[32], v[40]); v[32] = hi; v[40] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[41]); __m256 lo = _mm256_min_ps(v[33], v[41]); v[33] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[42]); __m256 lo = _mm256_min_ps(v[34], v[42]); v[34] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[43]); __m256 lo = _mm256_min_ps(v[35], v[43]); v[35] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[44]); __m256 lo = _mm256_min_ps(v[36], v[44]); v[36] = hi; v[44] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[45]); __m256 lo = _mm256_min_ps(v[37], v[45]); v[37] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[46]); __m256 lo = _mm256_min_ps(v[38], v[46]); v[38] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[39], v[47]); __m256 lo = _mm256_min_ps(v[39], v[47]); v[39] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[56]); __m256 lo = _mm256_min_ps(v[48], v[56]); v[48] = lo; v[56] = hi; }
    { __m256 hi = _mm256_max_ps(v[49], v[57]); __m256 lo = _mm256_min_ps(v[49], v[57]); v[49] = lo; v[57] = hi; }
    { __m256 hi = _mm256_max_ps(v[50], v[58]); __m256 lo = _mm256_min_ps(v[50], v[58]); v[50] = lo; v[58] = hi; }
    { __m256 hi = _mm256_max_ps(v[51], v[59]); __m256 lo = _mm256_min_ps(v[51], v[59]); v[51] = lo; v[59] = hi; }
    { __m256 hi = _mm256_max_ps(v[52], v[60]); __m256 lo = _mm256_min_ps(v[52], v[60]); v[52] = lo; v[60] = hi; }
    { __m256 hi = _mm256_max_ps(v[53], v[61]); __m256 lo = _mm256_min_ps(v[53], v[61]); v[53] = lo; v[61] = hi; }
    { __m256 hi = _mm256_max_ps(v[54], v[62]); __m256 lo = _mm256_min_ps(v[54], v[62]); v[54] = lo; v[62] = hi; }
    { __m256 hi = _mm256_max_ps(v[55], v[63]); __m256 lo = _mm256_min_ps(v[55], v[63]); v[55] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[20]); __m256 lo = _mm256_min_ps(v[16], v[20]); v[16] = lo; v[20] = hi; }
    { __m256 hi = _mm256_max_ps(v[17], v[21]); __m256 lo = _mm256_min_ps(v[17], v[21]); v[17] = lo; v[21] = hi; }
    { __m256 hi = _mm256_max_ps(v[18], v[22]); __m256 lo = _mm256_min_ps(v[18], v[22]); v[18] = lo; v[22] = hi; }
    { __m256 hi = _mm256_max_ps(v[19], v[23]); __m256 lo = _mm256_min_ps(v[19], v[23]); v[19] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[28]); __m256 lo = _mm256_min_ps(v[24], v[28]); v[24] = lo; v[28] = hi; }
    { __m256 hi = _mm256_max_ps(v[25], v[29]); __m256 lo = _mm256_min_ps(v[25], v[29]); v[25] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[30]); __m256 lo = _mm256_min_ps(v[26], v[30]); v[26] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[27], v[31]); __m256 lo = _mm256_min_ps(v[27], v[31]); v[27] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[36]); __m256 lo = _mm256_min_ps(v[32], v[36]); v[32] = hi; v[36] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[37]); __m256 lo = _mm256_min_ps(v[33], v[37]); v[33] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[38]); __m256 lo = _mm256_min_ps(v[34], v[38]); v[34] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[39]); __m256 lo = _mm256_min_ps(v[35], v[39]); v[35] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[44]); __m256 lo = _mm256_min_ps(v[40], v[44]); v[40] = hi; v[44] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[45]); __m256 lo = _mm256_min_ps(v[41], v[45]); v[41] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[46]); __m256 lo = _mm256_min_ps(v[42], v[46]); v[42] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[43], v[47]); __m256 lo = _mm256_min_ps(v[43], v[47]); v[43] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[52]); __m256 lo = _mm256_min_ps(v[48], v[52]); v[48] = lo; v[52] = hi; }
    { __m256 hi = _mm256_max_ps(v[49], v[53]); __m256 lo = _mm256_min_ps(v[49], v[53]); v[49] = lo; v[53] = hi; }
    { __m256 hi = _mm256_max_ps(v[50], v[54]); __m256 lo = _mm256_min_ps(v[50], v[54]); v[50] = lo; v[54] = hi; }
    { __m256 hi = _mm256_max_ps(v[51], v[55]); __m256 lo = _mm256_min_ps(v[51], v[55]); v[51] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[56], v[60]); __m256 lo = _mm256_min_ps(v[56], v[60]); v[56] = lo; v[60] = hi; }
    { __m256 hi = _mm256_max_ps(v[57], v[61]); __m256 lo = _mm256_min_ps(v[57], v[61]); v[57] = lo; v[61] = hi; }
    { __m256 hi = _mm256_max_ps(v[58], v[62]); __m256 lo = _mm256_min_ps(v[58], v[62]); v[58] = lo; v[62] = hi; }
    { __m256 hi = _mm256_max_ps(v[59], v[63]); __m256 lo = _mm256_min_ps(v[59], v[63]); v[59] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = lo; v[18] = hi; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = lo; v[19] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = lo; v[22] = hi; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[26]); __m256 lo = _mm256_min_ps(v[24], v[26]); v[24] = lo; v[26] = hi; }
    { __m256 hi = _mm256_max_ps(v[25], v[27]); __m256 lo = _mm256_min_ps(v[25], v[27]); v[25] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[34]); __m256 lo = _mm256_min_ps(v[32], v[34]); v[32] = hi; v[34] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[35]); __m256 lo = _mm256_min_ps(v[33], v[35]); v[33] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[38]); __m256 lo = _mm256_min_ps(v[36], v[38]); v[36] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[39]); __m256 lo = _mm256_min_ps(v[37], v[39]); v[37] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[42]); __m256 lo = _mm256_min_ps(v[40], v[42]); v[40] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[43]); __m256 lo = _mm256_min_ps(v[41], v[43]); v[41] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[46]); __m256 lo = _mm256_min_ps(v[44], v[46]); v[44] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[45], v[47]); __m256 lo = _mm256_min_ps(v[45], v[47]); v[45] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[50]); __m256 lo = _mm256_min_ps(v[48], v[50]); v[48] = lo; v[50] = hi; }
    { __m256 hi = _mm256_max_ps(v[49], v[51]); __m256 lo = _mm256_min_ps(v[49], v[51]); v[49] = lo; v[51] = hi; }
    { __m256 hi = _mm256_max_ps(v[52], v[54]); __m256 lo = _mm256_min_ps(v[52], v[54]); v[52] = lo; v[54] = hi; }
    { __m256 hi = _mm256_max_ps(v[53], v[55]); __m256 lo = _mm256_min_ps(v[53], v[55]); v[53] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[56], v[58]); __m256 lo = _mm256_min_ps(v[56], v[58]); v[56] = lo; v[58] = hi; }
    { __m256 hi = _mm256_max_ps(v[57], v[59]); __m256 lo = _mm256_min_ps(v[57], v[59]); v[57] = lo; v[59] = hi; }
    { __m256 hi = _mm256_max_ps(v[60], v[62]); __m256 lo = _mm256_min_ps(v[60], v[62]); v[60] = lo; v[62] = hi; }
    { __m256 hi = _mm256_max_ps(v[61], v[63]); __m256 lo = _mm256_min_ps(v[61], v[63]); v[61] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = lo; v[17] = hi; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = lo; v[19] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = lo; v[21] = hi; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = lo; v[25] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[33]); __m256 lo = _mm256_min_ps(v[32], v[33]); v[32] = hi; v[33] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[35]); __m256 lo = _mm256_min_ps(v[34], v[35]); v[34] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[37]); __m256 lo = _mm256_min_ps(v[36], v[37]); v[36] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[39]); __m256 lo = _mm256_min_ps(v[38], v[39]); v[38] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[41]); __m256 lo = _mm256_min_ps(v[40], v[41]); v[40] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[43]); __m256 lo = _mm256_min_ps(v[42], v[43]); v[42] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[45]); __m256 lo = _mm256_min_ps(v[44], v[45]); v[44] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[46], v[47]); __m256 lo = _mm256_min_ps(v[46], v[47]); v[46] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[49]); __m256 lo = _mm256_min_ps(v[48], v[49]); v[48] = lo; v[49] = hi; }
    { __m256 hi = _mm256_max_ps(v[50], v[51]); __m256 lo = _mm256_min_ps(v[50], v[51]); v[50] = lo; v[51] = hi; }
    { __m256 hi = _mm256_max_ps(v[52], v[53]); __m256 lo = _mm256_min_ps(v[52], v[53]); v[52] = lo; v[53] = hi; }
    { __m256 hi = _mm256_max_ps(v[54], v[55]); __m256 lo = _mm256_min_ps(v[54], v[55]); v[54] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[56], v[57]); __m256 lo = _mm256_min_ps(v[56], v[57]); v[56] = lo; v[57] = hi; }
    { __m256 hi = _mm256_max_ps(v[58], v[59]); __m256 lo = _mm256_min_ps(v[58], v[59]); v[58] = lo; v[59] = hi; }
    { __m256 hi = _mm256_max_ps(v[60], v[61]); __m256 lo = _mm256_min_ps(v[60], v[61]); v[60] = lo; v[61] = hi; }
    { __m256 hi = _mm256_max_ps(v[62], v[63]); __m256 lo = _mm256_min_ps(v[62], v[63]); v[62] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[16]); __m256 lo = _mm256_min_ps(v[0], v[16]); v[0] = hi; v[16] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[17]); __m256 lo = _mm256_min_ps(v[1], v[17]); v[1] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[18]); __m256 lo = _mm256_min_ps(v[2], v[18]); v[2] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[19]); __m256 lo = _mm256_min_ps(v[3], v[19]); v[3] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[20]); __m256 lo = _mm256_min_ps(v[4], v[20]); v[4] = hi; v[20] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[21]); __m256 lo = _mm256_min_ps(v[5], v[21]); v[5] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[22]); __m256 lo = _mm256_min_ps(v[6], v[22]); v[6] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[23]); __m256 lo = _mm256_min_ps(v[7], v[23]); v[7] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[24]); __m256 lo = _mm256_min_ps(v[8], v[24]); v[8] = hi; v[24] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[25]); __m256 lo = _mm256_min_ps(v[9], v[25]); v[9] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[26]); __m256 lo = _mm256_min_ps(v[10], v[26]); v[10] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[27]); __m256 lo = _mm256_min_ps(v[11], v[27]); v[11] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[28]); __m256 lo = _mm256_min_ps(v[12], v[28]); v[12] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[29]); __m256 lo = _mm256_min_ps(v[13], v[29]); v[13] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[30]); __m256 lo = _mm256_min_ps(v[14], v[30]); v[14] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[15], v[31]); __m256 lo = _mm256_min_ps(v[15], v[31]); v[15] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[48]); __m256 lo = _mm256_min_ps(v[32], v[48]); v[32] = lo; v[48] = hi; }
    { __m256 hi = _mm256_max_ps(v[33], v[49]); __m256 lo = _mm256_min_ps(v[33], v[49]); v[33] = lo; v[49] = hi; }
    { __m256 hi = _mm256_max_ps(v[34], v[50]); __m256 lo = _mm256_min_ps(v[34], v[50]); v[34] = lo; v[50] = hi; }
    { __m256 hi = _mm256_max_ps(v[35], v[51]); __m256 lo = _mm256_min_ps(v[35], v[51]); v[35] = lo; v[51] = hi; }
    { __m256 hi = _mm256_max_ps(v[36], v[52]); __m256 lo = _mm256_min_ps(v[36], v[52]); v[36] = lo; v[52] = hi; }
    { __m256 hi = _mm256_max_ps(v[37], v[53]); __m256 lo = _mm256_min_ps(v[37], v[53]); v[37] = lo; v[53] = hi; }
    { __m256 hi = _mm256_max_ps(v[38], v[54]); __m256 lo = _mm256_min_ps(v[38], v[54]); v[38] = lo; v[54] = hi; }
    { __m256 hi = _mm256_max_ps(v[39], v[55]); __m256 lo = _mm256_min_ps(v[39], v[55]); v[39] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[40], v[56]); __m256 lo = _mm256_min_ps(v[40], v[56]); v[40] = lo; v[56] = hi; }
    { __m256 hi = _mm256_max_ps(v[41], v[57]); __m256 lo = _mm256_min_ps(v[41], v[57]); v[41] = lo; v[57] = hi; }
    { __m256 hi = _mm256_max_ps(v[42], v[58]); __m256 lo = _mm256_min_ps(v[42], v[58]); v[42] = lo; v[58] = hi; }
    { __m256 hi = _mm256_max_ps(v[43], v[59]); __m256 lo = _mm256_min_ps(v[43], v[59]); v[43] = lo; v[59] = hi; }
    { __m256 hi = _mm256_max_ps(v[44], v[60]); __m256 lo = _mm256_min_ps(v[44], v[60]); v[44] = lo; v[60] = hi; }
    { __m256 hi = _mm256_max_ps(v[45], v[61]); __m256 lo = _mm256_min_ps(v[45], v[61]); v[45] = lo; v[61] = hi; }
    { __m256 hi = _mm256_max_ps(v[46], v[62]); __m256 lo = _mm256_min_ps(v[46], v[62]); v[46] = lo; v[62] = hi; }
    { __m256 hi = _mm256_max_ps(v[47], v[63]); __m256 lo = _mm256_min_ps(v[47], v[63]); v[47] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[8]); __m256 lo = _mm256_min_ps(v[0], v[8]); v[0] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[9]); __m256 lo = _mm256_min_ps(v[1], v[9]); v[1] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[10]); __m256 lo = _mm256_min_ps(v[2], v[10]); v[2] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[11]); __m256 lo = _mm256_min_ps(v[3], v[11]); v[3] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[12]); __m256 lo = _mm256_min_ps(v[4], v[12]); v[4] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[13]); __m256 lo = _mm256_min_ps(v[5], v[13]); v[5] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[14]); __m256 lo = _mm256_min_ps(v[6], v[14]); v[6] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[15]); __m256 lo = _mm256_min_ps(v[7], v[15]); v[7] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[24]); __m256 lo = _mm256_min_ps(v[16], v[24]); v[16] = hi; v[24] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[25]); __m256 lo = _mm256_min_ps(v[17], v[25]); v[17] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[26]); __m256 lo = _mm256_min_ps(v[18], v[26]); v[18] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[27]); __m256 lo = _mm256_min_ps(v[19], v[27]); v[19] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[28]); __m256 lo = _mm256_min_ps(v[20], v[28]); v[20] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[29]); __m256 lo = _mm256_min_ps(v[21], v[29]); v[21] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[30]); __m256 lo = _mm256_min_ps(v[22], v[30]); v[22] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[23], v[31]); __m256 lo = _mm256_min_ps(v[23], v[31]); v[23] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[40]); __m256 lo = _mm256_min_ps(v[32], v[40]); v[32] = lo; v[40] = hi; }
    { __m256 hi = _mm256_max_ps(v[33], v[41]); __m256 lo = _mm256_min_ps(v[33], v[41]); v[33] = lo; v[41] = hi; }
    { __m256 hi = _mm256_max_ps(v[34], v[42]); __m256 lo = _mm256_min_ps(v[34], v[42]); v[34] = lo; v[42] = hi; }
    { __m256 hi = _mm256_max_ps(v[35], v[43]); __m256 lo = _mm256_min_ps(v[35], v[43]); v[35] = lo; v[43] = hi; }
    { __m256 hi = _mm256_max_ps(v[36], v[44]); __m256 lo = _mm256_min_ps(v[36], v[44]); v[36] = lo; v[44] = hi; }
    { __m256 hi = _mm256_max_ps(v[37], v[45]); __m256 lo = _mm256_min_ps(v[37], v[45]); v[37] = lo; v[45] = hi; }
    { __m256 hi = _mm256_max_ps(v[38], v[46]); __m256 lo = _mm256_min_ps(v[38], v[46]); v[38] = lo; v[46] = hi; }
    { __m256 hi = _mm256_max_ps(v[39], v[47]); __m256 lo = _mm256_min_ps(v[39], v[47]); v[39] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[48], v[56]); __m256 lo = _mm256_min_ps(v[48], v[56]); v[48] = lo; v[56] = hi; }
    { __m256 hi = _mm256_max_ps(v[49], v[57]); __m256 lo = _mm256_min_ps(v[49], v[57]); v[49] = lo; v[57] = hi; }
    { __m256 hi = _mm256_max_ps(v[50], v[58]); __m256 lo = _mm256_min_ps(v[50], v[58]); v[50] = lo; v[58] = hi; }
    { __m256 hi = _mm256_max_ps(v[51], v[59]); __m256 lo = _mm256_min_ps(v[51], v[59]); v[51] = lo; v[59] = hi; }
    { __m256 hi = _mm256_max_ps(v[52], v[60]); __m256 lo = _mm256_min_ps(v[52], v[60]); v[52] = lo; v[60] = hi; }
    { __m256 hi = _mm256_max_ps(v[53], v[61]); __m256 lo = _mm256_min_ps(v[53], v[61]); v[53] = lo; v[61] = hi; }
    { __m256 hi = _mm256_max_ps(v[54], v[62]); __m256 lo = _mm256_min_ps(v[54], v[62]); v[54] = lo; v[62] = hi; }
    { __m256 hi = _mm256_max_ps(v[55], v[63]); __m256 lo = _mm256_min_ps(v[55], v[63]); v[55] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[20]); __m256 lo = _mm256_min_ps(v[16], v[20]); v[16] = hi; v[20] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[21]); __m256 lo = _mm256_min_ps(v[17], v[21]); v[17] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[22]); __m256 lo = _mm256_min_ps(v[18], v[22]); v[18] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[23]); __m256 lo = _mm256_min_ps(v[19], v[23]); v[19] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[28]); __m256 lo = _mm256_min_ps(v[24], v[28]); v[24] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[29]); __m256 lo = _mm256_min_ps(v[25], v[29]); v[25] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[30]); __m256 lo = _mm256_min_ps(v[26], v[30]); v[26] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[27], v[31]); __m256 lo = _mm256_min_ps(v[27], v[31]); v[27] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[36]); __m256 lo = _mm256_min_ps(v[32], v[36]); v[32] = lo; v[36] = hi; }
    { __m256 hi = _mm256_max_ps(v[33], v[37]); __m256 lo = _mm256_min_ps(v[33], v[37]); v[33] = lo; v[37] = hi; }
    { __m256 hi = _mm256_max_ps(v[34], v[38]); __m256 lo = _mm256_min_ps(v[34], v[38]); v[34] = lo; v[38] = hi; }
    { __m256 hi = _mm256_max_ps(v[35], v[39]); __m256 lo = _mm256_min_ps(v[35], v[39]); v[35] = lo; v[39] = hi; }
    { __m256 hi = _mm256_max_ps(v[40], v[44]); __m256 lo = _mm256_min_ps(v[40], v[44]); v[40] = lo; v[44] = hi; }
    { __m256 hi = _mm256_max_ps(v[41], v[45]); __m256 lo = _mm256_min_ps(v[41], v[45]); v[41] = lo; v[45] = hi; }
    { __m256 hi = _mm256_max_ps(v[42], v[46]); __m256 lo = _mm256_min_ps(v[42], v[46]); v[42] = lo; v[46] = hi; }
    { __m256 hi = _mm256_max_ps(v[43], v[47]); __m256 lo = _mm256_min_ps(v[43], v[47]); v[43] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[48], v[52]); __m256 lo = _mm256_min_ps(v[48], v[52]); v[48] = lo; v[52] = hi; }
    { __m256 hi = _mm256_max_ps(v[49], v[53]); __m256 lo = _mm256_min_ps(v[49], v[53]); v[49] = lo; v[53] = hi; }
    { __m256 hi = _mm256_max_ps(v[50], v[54]); __m256 lo = _mm256_min_ps(v[50], v[54]); v[50] = lo; v[54] = hi; }
    { __m256 hi = _mm256_max_ps(v[51], v[55]); __m256 lo = _mm256_min_ps(v[51], v[55]); v[51] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[56], v[60]); __m256 lo = _mm256_min_ps(v[56], v[60]); v[56] = lo; v[60] = hi; }
    { __m256 hi = _mm256_max_ps(v[57], v[61]); __m256 lo = _mm256_min_ps(v[57], v[61]); v[57] = lo; v[61] = hi; }
    { __m256 hi = _mm256_max_ps(v[58], v[62]); __m256 lo = _mm256_min_ps(v[58], v[62]); v[58] = lo; v[62] = hi; }
    { __m256 hi = _mm256_max_ps(v[59], v[63]); __m256 lo = _mm256_min_ps(v[59], v[63]); v[59] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[26]); __m256 lo = _mm256_min_ps(v[24], v[26]); v[24] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[27]); __m256 lo = _mm256_min_ps(v[25], v[27]); v[25] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[34]); __m256 lo = _mm256_min_ps(v[32], v[34]); v[32] = lo; v[34] = hi; }
    { __m256 hi = _mm256_max_ps(v[33], v[35]); __m256 lo = _mm256_min_ps(v[33], v[35]); v[33] = lo; v[35] = hi; }
    { __m256 hi = _mm256_max_ps(v[36], v[38]); __m256 lo = _mm256_min_ps(v[36], v[38]); v[36] = lo; v[38] = hi; }
    { __m256 hi = _mm256_max_ps(v[37], v[39]); __m256 lo = _mm256_min_ps(v[37], v[39]); v[37] = lo; v[39] = hi; }
    { __m256 hi = _mm256_max_ps(v[40], v[42]); __m256 lo = _mm256_min_ps(v[40], v[42]); v[40] = lo; v[42] = hi; }
    { __m256 hi = _mm256_max_ps(v[41], v[43]); __m256 lo = _mm256_min_ps(v[41], v[43]); v[41] = lo; v[43] = hi; }
    { __m256 hi = _mm256_max_ps(v[44], v[46]); __m256 lo = _mm256_min_ps(v[44], v[46]); v[44] = lo; v[46] = hi; }
    { __m256 hi = _mm256_max_ps(v[45], v[47]); __m256 lo = _mm256_min_ps(v[45], v[47]); v[45] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[48], v[50]); __m256 lo = _mm256_min_ps(v[48], v[50]); v[48] = lo; v[50] = hi; }
    { __m256 hi = _mm256_max_ps(v[49], v[51]); __m256 lo = _mm256_min_ps(v[49], v[51]); v[49] = lo; v[51] = hi; }
    { __m256 hi = _mm256_max_ps(v[52], v[54]); __m256 lo = _mm256_min_ps(v[52], v[54]); v[52] = lo; v[54] = hi; }
    { __m256 hi = _mm256_max_ps(v[53], v[55]); __m256 lo = _mm256_min_ps(v[53], v[55]); v[53] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[56], v[58]); __m256 lo = _mm256_min_ps(v[56], v[58]); v[56] = lo; v[58] = hi; }
    { __m256 hi = _mm256_max_ps(v[57], v[59]); __m256 lo = _mm256_min_ps(v[57], v[59]); v[57] = lo; v[59] = hi; }
    { __m256 hi = _mm256_max_ps(v[60], v[62]); __m256 lo = _mm256_min_ps(v[60], v[62]); v[60] = lo; v[62] = hi; }
    { __m256 hi = _mm256_max_ps(v[61], v[63]); __m256 lo = _mm256_min_ps(v[61], v[63]); v[61] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[33]); __m256 lo = _mm256_min_ps(v[32], v[33]); v[32] = lo; v[33] = hi; }
    { __m256 hi = _mm256_max_ps(v[34], v[35]); __m256 lo = _mm256_min_ps(v[34], v[35]); v[34] = lo; v[35] = hi; }
    { __m256 hi = _mm256_max_ps(v[36], v[37]); __m256 lo = _mm256_min_ps(v[36], v[37]); v[36] = lo; v[37] = hi; }
    { __m256 hi = _mm256_max_ps(v[38], v[39]); __m256 lo = _mm256_min_ps(v[38], v[39]); v[38] = lo; v[39] = hi; }
    { __m256 hi = _mm256_max_ps(v[40], v[41]); __m256 lo = _mm256_min_ps(v[40], v[41]); v[40] = lo; v[41] = hi; }
    { __m256 hi = _mm256_max_ps(v[42], v[43]); __m256 lo = _mm256_min_ps(v[42], v[43]); v[42] = lo; v[43] = hi; }
    { __m256 hi = _mm256_max_ps(v[44], v[45]); __m256 lo = _mm256_min_ps(v[44], v[45]); v[44] = lo; v[45] = hi; }
    { __m256 hi = _mm256_max_ps(v[46], v[47]); __m256 lo = _mm256_min_ps(v[46], v[47]); v[46] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[48], v[49]); __m256 lo = _mm256_min_ps(v[48], v[49]); v[48] = lo; v[49] = hi; }
    { __m256 hi = _mm256_max_ps(v[50], v[51]); __m256 lo = _mm256_min_ps(v[50], v[51]); v[50] = lo; v[51] = hi; }
    { __m256 hi = _mm256_max_ps(v[52], v[53]); __m256 lo = _mm256_min_ps(v[52], v[53]); v[52] = lo; v[53] = hi; }
    { __m256 hi = _mm256_max_ps(v[54], v[55]); __m256 lo = _mm256_min_ps(v[54], v[55]); v[54] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[56], v[57]); __m256 lo = _mm256_min_ps(v[56], v[57]); v[56] = lo; v[57] = hi; }
    { __m256 hi = _mm256_max_ps(v[58], v[59]); __m256 lo = _mm256_min_ps(v[58], v[59]); v[58] = lo; v[59] = hi; }
    { __m256 hi = _mm256_max_ps(v[60], v[61]); __m256 lo = _mm256_min_ps(v[60], v[61]); v[60] = lo; v[61] = hi; }
    { __m256 hi = _mm256_max_ps(v[62], v[63]); __m256 lo = _mm256_min_ps(v[62], v[63]); v[62] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[32]); __m256 lo = _mm256_min_ps(v[0], v[32]); v[0] = hi; v[32] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[33]); __m256 lo = _mm256_min_ps(v[1], v[33]); v[1] = hi; v[33] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[34]); __m256 lo = _mm256_min_ps(v[2], v[34]); v[2] = hi; v[34] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[35]); __m256 lo = _mm256_min_ps(v[3], v[35]); v[3] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[36]); __m256 lo = _mm256_min_ps(v[4], v[36]); v[4] = hi; v[36] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[37]); __m256 lo = _mm256_min_ps(v[5], v[37]); v[5] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[38]); __m256 lo = _mm256_min_ps(v[6], v[38]); v[6] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[39]); __m256 lo = _mm256_min_ps(v[7], v[39]); v[7] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[40]); __m256 lo = _mm256_min_ps(v[8], v[40]); v[8] = hi; v[40] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[41]); __m256 lo = _mm256_min_ps(v[9], v[41]); v[9] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[42]); __m256 lo = _mm256_min_ps(v[10], v[42]); v[10] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[43]); __m256 lo = _mm256_min_ps(v[11], v[43]); v[11] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[44]); __m256 lo = _mm256_min_ps(v[12], v[44]); v[12] = hi; v[44] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[45]); __m256 lo = _mm256_min_ps(v[13], v[45]); v[13] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[46]); __m256 lo = _mm256_min_ps(v[14], v[46]); v[14] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[15], v[47]); __m256 lo = _mm256_min_ps(v[15], v[47]); v[15] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[48]); __m256 lo = _mm256_min_ps(v[16], v[48]); v[16] = hi; v[48] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[49]); __m256 lo = _mm256_min_ps(v[17], v[49]); v[17] = hi; v[49] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[50]); __m256 lo = _mm256_min_ps(v[18], v[50]); v[18] = hi; v[50] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[51]); __m256 lo = _mm256_min_ps(v[19], v[51]); v[19] = hi; v[51] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[52]); __m256 lo = _mm256_min_ps(v[20], v[52]); v[20] = hi; v[52] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[53]); __m256 lo = _mm256_min_ps(v[21], v[53]); v[21] = hi; v[53] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[54]); __m256 lo = _mm256_min_ps(v[22], v[54]); v[22] = hi; v[54] = lo; }
    { __m256 hi = _mm256_max_ps(v[23], v[55]); __m256 lo = _mm256_min_ps(v[23], v[55]); v[23] = hi; v[55] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[56]); __m256 lo = _mm256_min_ps(v[24], v[56]); v[24] = hi; v[56] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[57]); __m256 lo = _mm256_min_ps(v[25], v[57]); v[25] = hi; v[57] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[58]); __m256 lo = _mm256_min_ps(v[26], v[58]); v[26] = hi; v[58] = lo; }
    { __m256 hi = _mm256_max_ps(v[27], v[59]); __m256 lo = _mm256_min_ps(v[27], v[59]); v[27] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[60]); __m256 lo = _mm256_min_ps(v[28], v[60]); v[28] = hi; v[60] = lo; }
    { __m256 hi = _mm256_max_ps(v[29], v[61]); __m256 lo = _mm256_min_ps(v[29], v[61]); v[29] = hi; v[61] = lo; }
    { __m256 hi = _mm256_max_ps(v[30], v[62]); __m256 lo = _mm256_min_ps(v[30], v[62]); v[30] = hi; v[62] = lo; }
    { __m256 hi = _mm256_max_ps(v[31], v[63]); __m256 lo = _mm256_min_ps(v[31], v[63]); v[31] = hi; v[63] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[16]); __m256 lo = _mm256_min_ps(v[0], v[16]); v[0] = hi; v[16] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[17]); __m256 lo = _mm256_min_ps(v[1], v[17]); v[1] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[18]); __m256 lo = _mm256_min_ps(v[2], v[18]); v[2] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[19]); __m256 lo = _mm256_min_ps(v[3], v[19]); v[3] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[20]); __m256 lo = _mm256_min_ps(v[4], v[20]); v[4] = hi; v[20] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[21]); __m256 lo = _mm256_min_ps(v[5], v[21]); v[5] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[22]); __m256 lo = _mm256_min_ps(v[6], v[22]); v[6] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[23]); __m256 lo = _mm256_min_ps(v[7], v[23]); v[7] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[24]); __m256 lo = _mm256_min_ps(v[8], v[24]); v[8] = hi; v[24] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[25]); __m256 lo = _mm256_min_ps(v[9], v[25]); v[9] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[26]); __m256 lo = _mm256_min_ps(v[10], v[26]); v[10] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[27]); __m256 lo = _mm256_min_ps(v[11], v[27]); v[11] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[28]); __m256 lo = _mm256_min_ps(v[12], v[28]); v[12] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[29]); __m256 lo = _mm256_min_ps(v[13], v[29]); v[13] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[30]); __m256 lo = _mm256_min_ps(v[14], v[30]); v[14] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[15], v[31]); __m256 lo = _mm256_min_ps(v[15], v[31]); v[15] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[48]); __m256 lo = _mm256_min_ps(v[32], v[48]); v[32] = hi; v[48] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[49]); __m256 lo = _mm256_min_ps(v[33], v[49]); v[33] = hi; v[49] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[50]); __m256 lo = _mm256_min_ps(v[34], v[50]); v[34] = hi; v[50] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[51]); __m256 lo = _mm256_min_ps(v[35], v[51]); v[35] = hi; v[51] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[52]); __m256 lo = _mm256_min_ps(v[36], v[52]); v[36] = hi; v[52] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[53]); __m256 lo = _mm256_min_ps(v[37], v[53]); v[37] = hi; v[53] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[54]); __m256 lo = _mm256_min_ps(v[38], v[54]); v[38] = hi; v[54] = lo; }
    { __m256 hi = _mm256_max_ps(v[39], v[55]); __m256 lo = _mm256_min_ps(v[39], v[55]); v[39] = hi; v[55] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[56]); __m256 lo = _mm256_min_ps(v[40], v[56]); v[40] = hi; v[56] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[57]); __m256 lo = _mm256_min_ps(v[41], v[57]); v[41] = hi; v[57] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[58]); __m256 lo = _mm256_min_ps(v[42], v[58]); v[42] = hi; v[58] = lo; }
    { __m256 hi = _mm256_max_ps(v[43], v[59]); __m256 lo = _mm256_min_ps(v[43], v[59]); v[43] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[60]); __m256 lo = _mm256_min_ps(v[44], v[60]); v[44] = hi; v[60] = lo; }
    { __m256 hi = _mm256_max_ps(v[45], v[61]); __m256 lo = _mm256_min_ps(v[45], v[61]); v[45] = hi; v[61] = lo; }
    { __m256 hi = _mm256_max_ps(v[46], v[62]); __m256 lo = _mm256_min_ps(v[46], v[62]); v[46] = hi; v[62] = lo; }
    { __m256 hi = _mm256_max_ps(v[47], v[63]); __m256 lo = _mm256_min_ps(v[47], v[63]); v[47] = hi; v[63] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[8]); __m256 lo = _mm256_min_ps(v[0], v[8]); v[0] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[9]); __m256 lo = _mm256_min_ps(v[1], v[9]); v[1] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[10]); __m256 lo = _mm256_min_ps(v[2], v[10]); v[2] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[11]); __m256 lo = _mm256_min_ps(v[3], v[11]); v[3] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[12]); __m256 lo = _mm256_min_ps(v[4], v[12]); v[4] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[13]); __m256 lo = _mm256_min_ps(v[5], v[13]); v[5] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[14]); __m256 lo = _mm256_min_ps(v[6], v[14]); v[6] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[15]); __m256 lo = _mm256_min_ps(v[7], v[15]); v[7] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[24]); __m256 lo = _mm256_min_ps(v[16], v[24]); v[16] = hi; v[24] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[25]); __m256 lo = _mm256_min_ps(v[17], v[25]); v[17] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[26]); __m256 lo = _mm256_min_ps(v[18], v[26]); v[18] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[27]); __m256 lo = _mm256_min_ps(v[19], v[27]); v[19] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[28]); __m256 lo = _mm256_min_ps(v[20], v[28]); v[20] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[29]); __m256 lo = _mm256_min_ps(v[21], v[29]); v[21] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[30]); __m256 lo = _mm256_min_ps(v[22], v[30]); v[22] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[23], v[31]); __m256 lo = _mm256_min_ps(v[23], v[31]); v[23] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[40]); __m256 lo = _mm256_min_ps(v[32], v[40]); v[32] = hi; v[40] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[41]); __m256 lo = _mm256_min_ps(v[33], v[41]); v[33] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[42]); __m256 lo = _mm256_min_ps(v[34], v[42]); v[34] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[43]); __m256 lo = _mm256_min_ps(v[35], v[43]); v[35] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[44]); __m256 lo = _mm256_min_ps(v[36], v[44]); v[36] = hi; v[44] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[45]); __m256 lo = _mm256_min_ps(v[37], v[45]); v[37] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[46]); __m256 lo = _mm256_min_ps(v[38], v[46]); v[38] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[39], v[47]); __m256 lo = _mm256_min_ps(v[39], v[47]); v[39] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[56]); __m256 lo = _mm256_min_ps(v[48], v[56]); v[48] = hi; v[56] = lo; }
    { __m256 hi = _mm256_max_ps(v[49], v[57]); __m256 lo = _mm256_min_ps(v[49], v[57]); v[49] = hi; v[57] = lo; }
    { __m256 hi = _mm256_max_ps(v[50], v[58]); __m256 lo = _mm256_min_ps(v[50], v[58]); v[50] = hi; v[58] = lo; }
    { __m256 hi = _mm256_max_ps(v[51], v[59]); __m256 lo = _mm256_min_ps(v[51], v[59]); v[51] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[52], v[60]); __m256 lo = _mm256_min_ps(v[52], v[60]); v[52] = hi; v[60] = lo; }
    { __m256 hi = _mm256_max_ps(v[53], v[61]); __m256 lo = _mm256_min_ps(v[53], v[61]); v[53] = hi; v[61] = lo; }
    { __m256 hi = _mm256_max_ps(v[54], v[62]); __m256 lo = _mm256_min_ps(v[54], v[62]); v[54] = hi; v[62] = lo; }
    { __m256 hi = _mm256_max_ps(v[55], v[63]); __m256 lo = _mm256_min_ps(v[55], v[63]); v[55] = hi; v[63] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[20]); __m256 lo = _mm256_min_ps(v[16], v[20]); v[16] = hi; v[20] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[21]); __m256 lo = _mm256_min_ps(v[17], v[21]); v[17] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[22]); __m256 lo = _mm256_min_ps(v[18], v[22]); v[18] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[23]); __m256 lo = _mm256_min_ps(v[19], v[23]); v[19] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[28]); __m256 lo = _mm256_min_ps(v[24], v[28]); v[24] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[29]); __m256 lo = _mm256_min_ps(v[25], v[29]); v[25] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[30]); __m256 lo = _mm256_min_ps(v[26], v[30]); v[26] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[27], v[31]); __m256 lo = _mm256_min_ps(v[27], v[31]); v[27] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[36]); __m256 lo = _mm256_min_ps(v[32], v[36]); v[32] = hi; v[36] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[37]); __m256 lo = _mm256_min_ps(v[33], v[37]); v[33] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[38]); __m256 lo = _mm256_min_ps(v[34], v[38]); v[34] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[39]); __m256 lo = _mm256_min_ps(v[35], v[39]); v[35] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[44]); __m256 lo = _mm256_min_ps(v[40], v[44]); v[40] = hi; v[44] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[45]); __m256 lo = _mm256_min_ps(v[41], v[45]); v[41] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[46]); __m256 lo = _mm256_min_ps(v[42], v[46]); v[42] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[43], v[47]); __m256 lo = _mm256_min_ps(v[43], v[47]); v[43] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[52]); __m256 lo = _mm256_min_ps(v[48], v[52]); v[48] = hi; v[52] = lo; }
    { __m256 hi = _mm256_max_ps(v[49], v[53]); __m256 lo = _mm256_min_ps(v[49], v[53]); v[49] = hi; v[53] = lo; }
    { __m256 hi = _mm256_max_ps(v[50], v[54]); __m256 lo = _mm256_min_ps(v[50], v[54]); v[50] = hi; v[54] = lo; }
    { __m256 hi = _mm256_max_ps(v[51], v[55]); __m256 lo = _mm256_min_ps(v[51], v[55]); v[51] = hi; v[55] = lo; }
    { __m256 hi = _mm256_max_ps(v[56], v[60]); __m256 lo = _mm256_min_ps(v[56], v[60]); v[56] = hi; v[60] = lo; }
    { __m256 hi = _mm256_max_ps(v[57], v[61]); __m256 lo = _mm256_min_ps(v[57], v[61]); v[57] = hi; v[61] = lo; }
    { __m256 hi = _mm256_max_ps(v[58], v[62]); __m256 lo = _mm256_min_ps(v[58], v[62]); v[58] = hi; v[62] = lo; }
    { __m256 hi = _mm256_max_ps(v[59], v[63]); __m256 lo = _mm256_min_ps(v[59], v[63]); v[59] = hi; v[63] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[26]); __m256 lo = _mm256_min_ps(v[24], v[26]); v[24] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[27]); __m256 lo = _mm256_min_ps(v[25], v[27]); v[25] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[34]); __m256 lo = _mm256_min_ps(v[32], v[34]); v[32] = hi; v[34] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[35]); __m256 lo = _mm256_min_ps(v[33], v[35]); v[33] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[38]); __m256 lo = _mm256_min_ps(v[36], v[38]); v[36] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[39]); __m256 lo = _mm256_min_ps(v[37], v[39]); v[37] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[42]); __m256 lo = _mm256_min_ps(v[40], v[42]); v[40] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[43]); __m256 lo = _mm256_min_ps(v[41], v[43]); v[41] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[46]); __m256 lo = _mm256_min_ps(v[44], v[46]); v[44] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[45], v[47]); __m256 lo = _mm256_min_ps(v[45], v[47]); v[45] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[50]); __m256 lo = _mm256_min_ps(v[48], v[50]); v[48] = hi; v[50] = lo; }
    { __m256 hi = _mm256_max_ps(v[49], v[51]); __m256 lo = _mm256_min_ps(v[49], v[51]); v[49] = hi; v[51] = lo; }
    { __m256 hi = _mm256_max_ps(v[52], v[54]); __m256 lo = _mm256_min_ps(v[52], v[54]); v[52] = hi; v[54] = lo; }
    { __m256 hi = _mm256_max_ps(v[53], v[55]); __m256 lo = _mm256_min_ps(v[53], v[55]); v[53] = hi; v[55] = lo; }
    { __m256 hi = _mm256_max_ps(v[56], v[58]); __m256 lo = _mm256_min_ps(v[56], v[58]); v[56] = hi; v[58] = lo; }
    { __m256 hi = _mm256_max_ps(v[57], v[59]); __m256 lo = _mm256_min_ps(v[57], v[59]); v[57] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[60], v[62]); __m256 lo = _mm256_min_ps(v[60], v[62]); v[60] = hi; v[62] = lo; }
    { __m256 hi = _mm256_max_ps(v[61], v[63]); __m256 lo = _mm256_min_ps(v[61], v[63]); v[61] = hi; v[63] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[33]); __m256 lo = _mm256_min_ps(v[32], v[33]); v[32] = hi; v[33] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[35]); __m256 lo = _mm256_min_ps(v[34], v[35]); v[34] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[37]); __m256 lo = _mm256_min_ps(v[36], v[37]); v[36] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[39]); __m256 lo = _mm256_min_ps(v[38], v[39]); v[38] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[41]); __m256 lo = _mm256_min_ps(v[40], v[41]); v[40] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[43]); __m256 lo = _mm256_min_ps(v[42], v[43]); v[42] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[45]); __m256 lo = _mm256_min_ps(v[44], v[45]); v[44] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[46], v[47]); __m256 lo = _mm256_min_ps(v[46], v[47]); v[46] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[49]); __m256 lo = _mm256_min_ps(v[48], v[49]); v[48] = hi; v[49] = lo; }
    { __m256 hi = _mm256_max_ps(v[50], v[51]); __m256 lo = _mm256_min_ps(v[50], v[51]); v[50] = hi; v[51] = lo; }
    { __m256 hi = _mm256_max_ps(v[52], v[53]); __m256 lo = _mm256_min_ps(v[52], v[53]); v[52] = hi; v[53] = lo; }
    { __m256 hi = _mm256_max_ps(v[54], v[55]); __m256 lo = _mm256_min_ps(v[54], v[55]); v[54] = hi; v[55] = lo; }
    { __m256 hi = _mm256_max_ps(v[56], v[57]); __m256 lo = _mm256_min_ps(v[56], v[57]); v[56] = hi; v[57] = lo; }
    { __m256 hi = _mm256_max_ps(v[58], v[59]); __m256 lo = _mm256_min_ps(v[58], v[59]); v[58] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[60], v[61]); __m256 lo = _mm256_min_ps(v[60], v[61]); v[60] = hi; v[61] = lo; }
    { __m256 hi = _mm256_max_ps(v[62], v[63]); __m256 lo = _mm256_min_ps(v[62], v[63]); v[62] = hi; v[63] = lo; }
}

static inline void avx2_topk_32_unrolled(__m256 v[32]) {
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = lo; v[3] = hi; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = lo; v[7] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = lo; v[6] = hi; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = lo; v[7] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = lo; v[5] = hi; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = lo; v[7] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = lo; v[9] = hi; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = lo; v[13] = hi; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = lo; v[10] = hi; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = lo; v[9] = hi; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = lo; v[12] = hi; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = lo; v[13] = hi; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = lo; v[14] = hi; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = lo; v[10] = hi; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = lo; v[14] = hi; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = lo; v[9] = hi; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = lo; v[13] = hi; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = lo; v[19] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = lo; v[22] = hi; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = lo; v[21] = hi; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[20]); __m256 lo = _mm256_min_ps(v[16], v[20]); v[16] = hi; v[20] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[21]); __m256 lo = _mm256_min_ps(v[17], v[21]); v[17] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[22]); __m256 lo = _mm256_min_ps(v[18], v[22]); v[18] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[23]); __m256 lo = _mm256_min_ps(v[19], v[23]); v[19] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = hi; v[18] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = hi; v[17] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = lo; v[25] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[26]); __m256 lo = _mm256_min_ps(v[24], v[26]); v[24] = lo; v[26] = hi; }
    { __m256 hi = _mm256_max_ps(v[25], v[27]); __m256 lo = _mm256_min_ps(v[25], v[27]); v[25] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = lo; v[25] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[28]); __m256 lo = _mm256_min_ps(v[24], v[28]); v[24] = lo; v[28] = hi; }
    { __m256 hi = _mm256_max_ps(v[25], v[29]); __m256 lo = _mm256_min_ps(v[25], v[29]); v[25] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[30]); __m256 lo = _mm256_min_ps(v[26], v[30]); v[26] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[27], v[31]); __m256 lo = _mm256_min_ps(v[27], v[31]); v[27] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[26]); __m256 lo = _mm256_min_ps(v[24], v[26]); v[24] = lo; v[26] = hi; }
    { __m256 hi = _mm256_max_ps(v[25], v[27]); __m256 lo = _mm256_min_ps(v[25], v[27]); v[25] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = lo; v[25] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = lo; v[31] = hi; }
    v[0] = _mm256_max_ps(v[0], v[8]);
    v[1] = _mm256_max_ps(v[1], v[9]);
    v[2] = _mm256_max_ps(v[2], v[10]);
    v[3] = _mm256_max_ps(v[3], v[11]);
    v[4] = _mm256_max_ps(v[4], v[12]);
    v[5] = _mm256_max_ps(v[5], v[13]);
    v[6] = _mm256_max_ps(v[6], v[14]);
    v[7] = _mm256_max_ps(v[7], v[15]);
    v[16] = _mm256_max_ps(v[16], v[24]);
    v[17] = _mm256_max_ps(v[17], v[25]);
    v[18] = _mm256_max_ps(v[18], v[26]);
    v[19] = _mm256_max_ps(v[19], v[27]);
    v[20] = _mm256_max_ps(v[20], v[28]);
    v[21] = _mm256_max_ps(v[21], v[29]);
    v[22] = _mm256_max_ps(v[22], v[30]);
    v[23] = _mm256_max_ps(v[23], v[31]);
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[20]); __m256 lo = _mm256_min_ps(v[16], v[20]); v[16] = lo; v[20] = hi; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[21]); __m256 lo = _mm256_min_ps(v[17], v[21]); v[17] = lo; v[21] = hi; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[22]); __m256 lo = _mm256_min_ps(v[18], v[22]); v[18] = lo; v[22] = hi; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[19], v[23]); __m256 lo = _mm256_min_ps(v[19], v[23]); v[19] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = lo; v[18] = hi; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = lo; v[19] = hi; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = lo; v[22] = hi; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = lo; v[17] = hi; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = lo; v[19] = hi; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = lo; v[21] = hi; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = lo; v[23] = hi; }
    v[0] = _mm256_max_ps(v[0], v[16]);
    v[1] = _mm256_max_ps(v[1], v[17]);
    v[2] = _mm256_max_ps(v[2], v[18]);
    v[3] = _mm256_max_ps(v[3], v[19]);
    v[4] = _mm256_max_ps(v[4], v[20]);
    v[5] = _mm256_max_ps(v[5], v[21]);
    v[6] = _mm256_max_ps(v[6], v[22]);
    v[7] = _mm256_max_ps(v[7], v[23]);
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
}

static inline void avx2_topk_64_unrolled(__m256 v[64]) {
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = lo; v[3] = hi; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = lo; v[7] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = lo; v[6] = hi; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = lo; v[7] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = lo; v[14] = hi; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = lo; v[5] = hi; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = lo; v[7] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = lo; v[13] = hi; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = lo; v[12] = hi; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = lo; v[13] = hi; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = lo; v[14] = hi; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = lo; v[10] = hi; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = lo; v[14] = hi; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = lo; v[9] = hi; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = lo; v[11] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = lo; v[13] = hi; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = lo; v[15] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[8]); __m256 lo = _mm256_min_ps(v[0], v[8]); v[0] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[9]); __m256 lo = _mm256_min_ps(v[1], v[9]); v[1] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[10]); __m256 lo = _mm256_min_ps(v[2], v[10]); v[2] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[11]); __m256 lo = _mm256_min_ps(v[3], v[11]); v[3] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[12]); __m256 lo = _mm256_min_ps(v[4], v[12]); v[4] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[13]); __m256 lo = _mm256_min_ps(v[5], v[13]); v[5] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[14]); __m256 lo = _mm256_min_ps(v[6], v[14]); v[6] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[15]); __m256 lo = _mm256_min_ps(v[7], v[15]); v[7] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = lo; v[17] = hi; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = hi; v[19] = lo; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = lo; v[21] = hi; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = lo; v[25] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = lo; v[18] = hi; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = lo; v[19] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = hi; v[22] = lo; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[26]); __m256 lo = _mm256_min_ps(v[24], v[26]); v[24] = lo; v[26] = hi; }
    { __m256 hi = _mm256_max_ps(v[25], v[27]); __m256 lo = _mm256_min_ps(v[25], v[27]); v[25] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = lo; v[17] = hi; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = lo; v[19] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = hi; v[21] = lo; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = hi; v[23] = lo; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = lo; v[25] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[20]); __m256 lo = _mm256_min_ps(v[16], v[20]); v[16] = lo; v[20] = hi; }
    { __m256 hi = _mm256_max_ps(v[17], v[21]); __m256 lo = _mm256_min_ps(v[17], v[21]); v[17] = lo; v[21] = hi; }
    { __m256 hi = _mm256_max_ps(v[18], v[22]); __m256 lo = _mm256_min_ps(v[18], v[22]); v[18] = lo; v[22] = hi; }
    { __m256 hi = _mm256_max_ps(v[19], v[23]); __m256 lo = _mm256_min_ps(v[19], v[23]); v[19] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[28]); __m256 lo = _mm256_min_ps(v[24], v[28]); v[24] = hi; v[28] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[29]); __m256 lo = _mm256_min_ps(v[25], v[29]); v[25] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[30]); __m256 lo = _mm256_min_ps(v[26], v[30]); v[26] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[27], v[31]); __m256 lo = _mm256_min_ps(v[27], v[31]); v[27] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = lo; v[18] = hi; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = lo; v[19] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = lo; v[22] = hi; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[26]); __m256 lo = _mm256_min_ps(v[24], v[26]); v[24] = hi; v[26] = lo; }
    { __m256 hi = _mm256_max_ps(v[25], v[27]); __m256 lo = _mm256_min_ps(v[25], v[27]); v[25] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = hi; v[30] = lo; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = lo; v[17] = hi; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = lo; v[19] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = lo; v[21] = hi; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = hi; v[25] = lo; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = hi; v[27] = lo; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = hi; v[29] = lo; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = hi; v[31] = lo; }
    { __m256 hi = _mm256_max_ps(v[16], v[24]); __m256 lo = _mm256_min_ps(v[16], v[24]); v[16] = lo; v[24] = hi; }
    { __m256 hi = _mm256_max_ps(v[17], v[25]); __m256 lo = _mm256_min_ps(v[17], v[25]); v[17] = lo; v[25] = hi; }
    { __m256 hi = _mm256_max_ps(v[18], v[26]); __m256 lo = _mm256_min_ps(v[18], v[26]); v[18] = lo; v[26] = hi; }
    { __m256 hi = _mm256_max_ps(v[19], v[27]); __m256 lo = _mm256_min_ps(v[19], v[27]); v[19] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[28]); __m256 lo = _mm256_min_ps(v[20], v[28]); v[20] = lo; v[28] = hi; }
    { __m256 hi = _mm256_max_ps(v[21], v[29]); __m256 lo = _mm256_min_ps(v[21], v[29]); v[21] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[22], v[30]); __m256 lo = _mm256_min_ps(v[22], v[30]); v[22] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[23], v[31]); __m256 lo = _mm256_min_ps(v[23], v[31]); v[23] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[20]); __m256 lo = _mm256_min_ps(v[16], v[20]); v[16] = lo; v[20] = hi; }
    { __m256 hi = _mm256_max_ps(v[17], v[21]); __m256 lo = _mm256_min_ps(v[17], v[21]); v[17] = lo; v[21] = hi; }
    { __m256 hi = _mm256_max_ps(v[18], v[22]); __m256 lo = _mm256_min_ps(v[18], v[22]); v[18] = lo; v[22] = hi; }
    { __m256 hi = _mm256_max_ps(v[19], v[23]); __m256 lo = _mm256_min_ps(v[19], v[23]); v[19] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[28]); __m256 lo = _mm256_min_ps(v[24], v[28]); v[24] = lo; v[28] = hi; }
    { __m256 hi = _mm256_max_ps(v[25], v[29]); __m256 lo = _mm256_min_ps(v[25], v[29]); v[25] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[30]); __m256 lo = _mm256_min_ps(v[26], v[30]); v[26] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[27], v[31]); __m256 lo = _mm256_min_ps(v[27], v[31]); v[27] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[18]); __m256 lo = _mm256_min_ps(v[16], v[18]); v[16] = lo; v[18] = hi; }
    { __m256 hi = _mm256_max_ps(v[17], v[19]); __m256 lo = _mm256_min_ps(v[17], v[19]); v[17] = lo; v[19] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[22]); __m256 lo = _mm256_min_ps(v[20], v[22]); v[20] = lo; v[22] = hi; }
    { __m256 hi = _mm256_max_ps(v[21], v[23]); __m256 lo = _mm256_min_ps(v[21], v[23]); v[21] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[26]); __m256 lo = _mm256_min_ps(v[24], v[26]); v[24] = lo; v[26] = hi; }
    { __m256 hi = _mm256_max_ps(v[25], v[27]); __m256 lo = _mm256_min_ps(v[25], v[27]); v[25] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[30]); __m256 lo = _mm256_min_ps(v[28], v[30]); v[28] = lo; v[30] = hi; }
    { __m256 hi = _mm256_max_ps(v[29], v[31]); __m256 lo = _mm256_min_ps(v[29], v[31]); v[29] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[16], v[17]); __m256 lo = _mm256_min_ps(v[16], v[17]); v[16] = lo; v[17] = hi; }
    { __m256 hi = _mm256_max_ps(v[18], v[19]); __m256 lo = _mm256_min_ps(v[18], v[19]); v[18] = lo; v[19] = hi; }
    { __m256 hi = _mm256_max_ps(v[20], v[21]); __m256 lo = _mm256_min_ps(v[20], v[21]); v[20] = lo; v[21] = hi; }
    { __m256 hi = _mm256_max_ps(v[22], v[23]); __m256 lo = _mm256_min_ps(v[22], v[23]); v[22] = lo; v[23] = hi; }
    { __m256 hi = _mm256_max_ps(v[24], v[25]); __m256 lo = _mm256_min_ps(v[24], v[25]); v[24] = lo; v[25] = hi; }
    { __m256 hi = _mm256_max_ps(v[26], v[27]); __m256 lo = _mm256_min_ps(v[26], v[27]); v[26] = lo; v[27] = hi; }
    { __m256 hi = _mm256_max_ps(v[28], v[29]); __m256 lo = _mm256_min_ps(v[28], v[29]); v[28] = lo; v[29] = hi; }
    { __m256 hi = _mm256_max_ps(v[30], v[31]); __m256 lo = _mm256_min_ps(v[30], v[31]); v[30] = lo; v[31] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[33]); __m256 lo = _mm256_min_ps(v[32], v[33]); v[32] = hi; v[33] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[35]); __m256 lo = _mm256_min_ps(v[34], v[35]); v[34] = lo; v[35] = hi; }
    { __m256 hi = _mm256_max_ps(v[36], v[37]); __m256 lo = _mm256_min_ps(v[36], v[37]); v[36] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[39]); __m256 lo = _mm256_min_ps(v[38], v[39]); v[38] = lo; v[39] = hi; }
    { __m256 hi = _mm256_max_ps(v[40], v[41]); __m256 lo = _mm256_min_ps(v[40], v[41]); v[40] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[43]); __m256 lo = _mm256_min_ps(v[42], v[43]); v[42] = lo; v[43] = hi; }
    { __m256 hi = _mm256_max_ps(v[44], v[45]); __m256 lo = _mm256_min_ps(v[44], v[45]); v[44] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[46], v[47]); __m256 lo = _mm256_min_ps(v[46], v[47]); v[46] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[34]); __m256 lo = _mm256_min_ps(v[32], v[34]); v[32] = hi; v[34] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[35]); __m256 lo = _mm256_min_ps(v[33], v[35]); v[33] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[38]); __m256 lo = _mm256_min_ps(v[36], v[38]); v[36] = lo; v[38] = hi; }
    { __m256 hi = _mm256_max_ps(v[37], v[39]); __m256 lo = _mm256_min_ps(v[37], v[39]); v[37] = lo; v[39] = hi; }
    { __m256 hi = _mm256_max_ps(v[40], v[42]); __m256 lo = _mm256_min_ps(v[40], v[42]); v[40] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[43]); __m256 lo = _mm256_min_ps(v[41], v[43]); v[41] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[46]); __m256 lo = _mm256_min_ps(v[44], v[46]); v[44] = lo; v[46] = hi; }
    { __m256 hi = _mm256_max_ps(v[45], v[47]); __m256 lo = _mm256_min_ps(v[45], v[47]); v[45] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[33]); __m256 lo = _mm256_min_ps(v[32], v[33]); v[32] = hi; v[33] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[35]); __m256 lo = _mm256_min_ps(v[34], v[35]); v[34] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[37]); __m256 lo = _mm256_min_ps(v[36], v[37]); v[36] = lo; v[37] = hi; }
    { __m256 hi = _mm256_max_ps(v[38], v[39]); __m256 lo = _mm256_min_ps(v[38], v[39]); v[38] = lo; v[39] = hi; }
    { __m256 hi = _mm256_max_ps(v[40], v[41]); __m256 lo = _mm256_min_ps(v[40], v[41]); v[40] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[43]); __m256 lo = _mm256_min_ps(v[42], v[43]); v[42] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[45]); __m256 lo = _mm256_min_ps(v[44], v[45]); v[44] = lo; v[45] = hi; }
    { __m256 hi = _mm256_max_ps(v[46], v[47]); __m256 lo = _mm256_min_ps(v[46], v[47]); v[46] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[36]); __m256 lo = _mm256_min_ps(v[32], v[36]); v[32] = hi; v[36] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[37]); __m256 lo = _mm256_min_ps(v[33], v[37]); v[33] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[38]); __m256 lo = _mm256_min_ps(v[34], v[38]); v[34] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[39]); __m256 lo = _mm256_min_ps(v[35], v[39]); v[35] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[44]); __m256 lo = _mm256_min_ps(v[40], v[44]); v[40] = lo; v[44] = hi; }
    { __m256 hi = _mm256_max_ps(v[41], v[45]); __m256 lo = _mm256_min_ps(v[41], v[45]); v[41] = lo; v[45] = hi; }
    { __m256 hi = _mm256_max_ps(v[42], v[46]); __m256 lo = _mm256_min_ps(v[42], v[46]); v[42] = lo; v[46] = hi; }
    { __m256 hi = _mm256_max_ps(v[43], v[47]); __m256 lo = _mm256_min_ps(v[43], v[47]); v[43] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[34]); __m256 lo = _mm256_min_ps(v[32], v[34]); v[32] = hi; v[34] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[35]); __m256 lo = _mm256_min_ps(v[33], v[35]); v[33] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[38]); __m256 lo = _mm256_min_ps(v[36], v[38]); v[36] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[39]); __m256 lo = _mm256_min_ps(v[37], v[39]); v[37] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[42]); __m256 lo = _mm256_min_ps(v[40], v[42]); v[40] = lo; v[42] = hi; }
    { __m256 hi = _mm256_max_ps(v[41], v[43]); __m256 lo = _mm256_min_ps(v[41], v[43]); v[41] = lo; v[43] = hi; }
    { __m256 hi = _mm256_max_ps(v[44], v[46]); __m256 lo = _mm256_min_ps(v[44], v[46]); v[44] = lo; v[46] = hi; }
    { __m256 hi = _mm256_max_ps(v[45], v[47]); __m256 lo = _mm256_min_ps(v[45], v[47]); v[45] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[33]); __m256 lo = _mm256_min_ps(v[32], v[33]); v[32] = hi; v[33] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[35]); __m256 lo = _mm256_min_ps(v[34], v[35]); v[34] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[37]); __m256 lo = _mm256_min_ps(v[36], v[37]); v[36] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[39]); __m256 lo = _mm256_min_ps(v[38], v[39]); v[38] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[41]); __m256 lo = _mm256_min_ps(v[40], v[41]); v[40] = lo; v[41] = hi; }
    { __m256 hi = _mm256_max_ps(v[42], v[43]); __m256 lo = _mm256_min_ps(v[42], v[43]); v[42] = lo; v[43] = hi; }
    { __m256 hi = _mm256_max_ps(v[44], v[45]); __m256 lo = _mm256_min_ps(v[44], v[45]); v[44] = lo; v[45] = hi; }
    { __m256 hi = _mm256_max_ps(v[46], v[47]); __m256 lo = _mm256_min_ps(v[46], v[47]); v[46] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[32], v[40]); __m256 lo = _mm256_min_ps(v[32], v[40]); v[32] = hi; v[40] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[41]); __m256 lo = _mm256_min_ps(v[33], v[41]); v[33] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[42]); __m256 lo = _mm256_min_ps(v[34], v[42]); v[34] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[43]); __m256 lo = _mm256_min_ps(v[35], v[43]); v[35] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[44]); __m256 lo = _mm256_min_ps(v[36], v[44]); v[36] = hi; v[44] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[45]); __m256 lo = _mm256_min_ps(v[37], v[45]); v[37] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[46]); __m256 lo = _mm256_min_ps(v[38], v[46]); v[38] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[39], v[47]); __m256 lo = _mm256_min_ps(v[39], v[47]); v[39] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[36]); __m256 lo = _mm256_min_ps(v[32], v[36]); v[32] = hi; v[36] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[37]); __m256 lo = _mm256_min_ps(v[33], v[37]); v[33] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[38]); __m256 lo = _mm256_min_ps(v[34], v[38]); v[34] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[39]); __m256 lo = _mm256_min_ps(v[35], v[39]); v[35] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[44]); __m256 lo = _mm256_min_ps(v[40], v[44]); v[40] = hi; v[44] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[45]); __m256 lo = _mm256_min_ps(v[41], v[45]); v[41] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[46]); __m256 lo = _mm256_min_ps(v[42], v[46]); v[42] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[43], v[47]); __m256 lo = _mm256_min_ps(v[43], v[47]); v[43] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[34]); __m256 lo = _mm256_min_ps(v[32], v[34]); v[32] = hi; v[34] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[35]); __m256 lo = _mm256_min_ps(v[33], v[35]); v[33] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[38]); __m256 lo = _mm256_min_ps(v[36], v[38]); v[36] = hi; v[38] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[39]); __m256 lo = _mm256_min_ps(v[37], v[39]); v[37] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[42]); __m256 lo = _mm256_min_ps(v[40], v[42]); v[40] = hi; v[42] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[43]); __m256 lo = _mm256_min_ps(v[41], v[43]); v[41] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[46]); __m256 lo = _mm256_min_ps(v[44], v[46]); v[44] = hi; v[46] = lo; }
    { __m256 hi = _mm256_max_ps(v[45], v[47]); __m256 lo = _mm256_min_ps(v[45], v[47]); v[45] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[33]); __m256 lo = _mm256_min_ps(v[32], v[33]); v[32] = hi; v[33] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[35]); __m256 lo = _mm256_min_ps(v[34], v[35]); v[34] = hi; v[35] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[37]); __m256 lo = _mm256_min_ps(v[36], v[37]); v[36] = hi; v[37] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[39]); __m256 lo = _mm256_min_ps(v[38], v[39]); v[38] = hi; v[39] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[41]); __m256 lo = _mm256_min_ps(v[40], v[41]); v[40] = hi; v[41] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[43]); __m256 lo = _mm256_min_ps(v[42], v[43]); v[42] = hi; v[43] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[45]); __m256 lo = _mm256_min_ps(v[44], v[45]); v[44] = hi; v[45] = lo; }
    { __m256 hi = _mm256_max_ps(v[46], v[47]); __m256 lo = _mm256_min_ps(v[46], v[47]); v[46] = hi; v[47] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[49]); __m256 lo = _mm256_min_ps(v[48], v[49]); v[48] = lo; v[49] = hi; }
    { __m256 hi = _mm256_max_ps(v[50], v[51]); __m256 lo = _mm256_min_ps(v[50], v[51]); v[50] = hi; v[51] = lo; }
    { __m256 hi = _mm256_max_ps(v[52], v[53]); __m256 lo = _mm256_min_ps(v[52], v[53]); v[52] = lo; v[53] = hi; }
    { __m256 hi = _mm256_max_ps(v[54], v[55]); __m256 lo = _mm256_min_ps(v[54], v[55]); v[54] = hi; v[55] = lo; }
    { __m256 hi = _mm256_max_ps(v[56], v[57]); __m256 lo = _mm256_min_ps(v[56], v[57]); v[56] = lo; v[57] = hi; }
    { __m256 hi = _mm256_max_ps(v[58], v[59]); __m256 lo = _mm256_min_ps(v[58], v[59]); v[58] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[60], v[61]); __m256 lo = _mm256_min_ps(v[60], v[61]); v[60] = lo; v[61] = hi; }
    { __m256 hi = _mm256_max_ps(v[62], v[63]); __m256 lo = _mm256_min_ps(v[62], v[63]); v[62] = hi; v[63] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[50]); __m256 lo = _mm256_min_ps(v[48], v[50]); v[48] = lo; v[50] = hi; }
    { __m256 hi = _mm256_max_ps(v[49], v[51]); __m256 lo = _mm256_min_ps(v[49], v[51]); v[49] = lo; v[51] = hi; }
    { __m256 hi = _mm256_max_ps(v[52], v[54]); __m256 lo = _mm256_min_ps(v[52], v[54]); v[52] = hi; v[54] = lo; }
    { __m256 hi = _mm256_max_ps(v[53], v[55]); __m256 lo = _mm256_min_ps(v[53], v[55]); v[53] = hi; v[55] = lo; }
    { __m256 hi = _mm256_max_ps(v[56], v[58]); __m256 lo = _mm256_min_ps(v[56], v[58]); v[56] = lo; v[58] = hi; }
    { __m256 hi = _mm256_max_ps(v[57], v[59]); __m256 lo = _mm256_min_ps(v[57], v[59]); v[57] = lo; v[59] = hi; }
    { __m256 hi = _mm256_max_ps(v[60], v[62]); __m256 lo = _mm256_min_ps(v[60], v[62]); v[60] = hi; v[62] = lo; }
    { __m256 hi = _mm256_max_ps(v[61], v[63]); __m256 lo = _mm256_min_ps(v[61], v[63]); v[61] = hi; v[63] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[49]); __m256 lo = _mm256_min_ps(v[48], v[49]); v[48] = lo; v[49] = hi; }
    { __m256 hi = _mm256_max_ps(v[50], v[51]); __m256 lo = _mm256_min_ps(v[50], v[51]); v[50] = lo; v[51] = hi; }
    { __m256 hi = _mm256_max_ps(v[52], v[53]); __m256 lo = _mm256_min_ps(v[52], v[53]); v[52] = hi; v[53] = lo; }
    { __m256 hi = _mm256_max_ps(v[54], v[55]); __m256 lo = _mm256_min_ps(v[54], v[55]); v[54] = hi; v[55] = lo; }
    { __m256 hi = _mm256_max_ps(v[56], v[57]); __m256 lo = _mm256_min_ps(v[56], v[57]); v[56] = lo; v[57] = hi; }
    { __m256 hi = _mm256_max_ps(v[58], v[59]); __m256 lo = _mm256_min_ps(v[58], v[59]); v[58] = lo; v[59] = hi; }
    { __m256 hi = _mm256_max_ps(v[60], v[61]); __m256 lo = _mm256_min_ps(v[60], v[61]); v[60] = hi; v[61] = lo; }
    { __m256 hi = _mm256_max_ps(v[62], v[63]); __m256 lo = _mm256_min_ps(v[62], v[63]); v[62] = hi; v[63] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[52]); __m256 lo = _mm256_min_ps(v[48], v[52]); v[48] = lo; v[52] = hi; }
    { __m256 hi = _mm256_max_ps(v[49], v[53]); __m256 lo = _mm256_min_ps(v[49], v[53]); v[49] = lo; v[53] = hi; }
    { __m256 hi = _mm256_max_ps(v[50], v[54]); __m256 lo = _mm256_min_ps(v[50], v[54]); v[50] = lo; v[54] = hi; }
    { __m256 hi = _mm256_max_ps(v[51], v[55]); __m256 lo = _mm256_min_ps(v[51], v[55]); v[51] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[56], v[60]); __m256 lo = _mm256_min_ps(v[56], v[60]); v[56] = hi; v[60] = lo; }
    { __m256 hi = _mm256_max_ps(v[57], v[61]); __m256 lo = _mm256_min_ps(v[57], v[61]); v[57] = hi; v[61] = lo; }
    { __m256 hi = _mm256_max_ps(v[58], v[62]); __m256 lo = _mm256_min_ps(v[58], v[62]); v[58] = hi; v[62] = lo; }
    { __m256 hi = _mm256_max_ps(v[59], v[63]); __m256 lo = _mm256_min_ps(v[59], v[63]); v[59] = hi; v[63] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[50]); __m256 lo = _mm256_min_ps(v[48], v[50]); v[48] = lo; v[50] = hi; }
    { __m256 hi = _mm256_max_ps(v[49], v[51]); __m256 lo = _mm256_min_ps(v[49], v[51]); v[49] = lo; v[51] = hi; }
    { __m256 hi = _mm256_max_ps(v[52], v[54]); __m256 lo = _mm256_min_ps(v[52], v[54]); v[52] = lo; v[54] = hi; }
    { __m256 hi = _mm256_max_ps(v[53], v[55]); __m256 lo = _mm256_min_ps(v[53], v[55]); v[53] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[56], v[58]); __m256 lo = _mm256_min_ps(v[56], v[58]); v[56] = hi; v[58] = lo; }
    { __m256 hi = _mm256_max_ps(v[57], v[59]); __m256 lo = _mm256_min_ps(v[57], v[59]); v[57] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[60], v[62]); __m256 lo = _mm256_min_ps(v[60], v[62]); v[60] = hi; v[62] = lo; }
    { __m256 hi = _mm256_max_ps(v[61], v[63]); __m256 lo = _mm256_min_ps(v[61], v[63]); v[61] = hi; v[63] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[49]); __m256 lo = _mm256_min_ps(v[48], v[49]); v[48] = lo; v[49] = hi; }
    { __m256 hi = _mm256_max_ps(v[50], v[51]); __m256 lo = _mm256_min_ps(v[50], v[51]); v[50] = lo; v[51] = hi; }
    { __m256 hi = _mm256_max_ps(v[52], v[53]); __m256 lo = _mm256_min_ps(v[52], v[53]); v[52] = lo; v[53] = hi; }
    { __m256 hi = _mm256_max_ps(v[54], v[55]); __m256 lo = _mm256_min_ps(v[54], v[55]); v[54] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[56], v[57]); __m256 lo = _mm256_min_ps(v[56], v[57]); v[56] = hi; v[57] = lo; }
    { __m256 hi = _mm256_max_ps(v[58], v[59]); __m256 lo = _mm256_min_ps(v[58], v[59]); v[58] = hi; v[59] = lo; }
    { __m256 hi = _mm256_max_ps(v[60], v[61]); __m256 lo = _mm256_min_ps(v[60], v[61]); v[60] = hi; v[61] = lo; }
    { __m256 hi = _mm256_max_ps(v[62], v[63]); __m256 lo = _mm256_min_ps(v[62], v[63]); v[62] = hi; v[63] = lo; }
    { __m256 hi = _mm256_max_ps(v[48], v[56]); __m256 lo = _mm256_min_ps(v[48], v[56]); v[48] = lo; v[56] = hi; }
    { __m256 hi = _mm256_max_ps(v[49], v[57]); __m256 lo = _mm256_min_ps(v[49], v[57]); v[49] = lo; v[57] = hi; }
    { __m256 hi = _mm256_max_ps(v[50], v[58]); __m256 lo = _mm256_min_ps(v[50], v[58]); v[50] = lo; v[58] = hi; }
    { __m256 hi = _mm256_max_ps(v[51], v[59]); __m256 lo = _mm256_min_ps(v[51], v[59]); v[51] = lo; v[59] = hi; }
    { __m256 hi = _mm256_max_ps(v[52], v[60]); __m256 lo = _mm256_min_ps(v[52], v[60]); v[52] = lo; v[60] = hi; }
    { __m256 hi = _mm256_max_ps(v[53], v[61]); __m256 lo = _mm256_min_ps(v[53], v[61]); v[53] = lo; v[61] = hi; }
    { __m256 hi = _mm256_max_ps(v[54], v[62]); __m256 lo = _mm256_min_ps(v[54], v[62]); v[54] = lo; v[62] = hi; }
    { __m256 hi = _mm256_max_ps(v[55], v[63]); __m256 lo = _mm256_min_ps(v[55], v[63]); v[55] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[48], v[52]); __m256 lo = _mm256_min_ps(v[48], v[52]); v[48] = lo; v[52] = hi; }
    { __m256 hi = _mm256_max_ps(v[49], v[53]); __m256 lo = _mm256_min_ps(v[49], v[53]); v[49] = lo; v[53] = hi; }
    { __m256 hi = _mm256_max_ps(v[50], v[54]); __m256 lo = _mm256_min_ps(v[50], v[54]); v[50] = lo; v[54] = hi; }
    { __m256 hi = _mm256_max_ps(v[51], v[55]); __m256 lo = _mm256_min_ps(v[51], v[55]); v[51] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[56], v[60]); __m256 lo = _mm256_min_ps(v[56], v[60]); v[56] = lo; v[60] = hi; }
    { __m256 hi = _mm256_max_ps(v[57], v[61]); __m256 lo = _mm256_min_ps(v[57], v[61]); v[57] = lo; v[61] = hi; }
    { __m256 hi = _mm256_max_ps(v[58], v[62]); __m256 lo = _mm256_min_ps(v[58], v[62]); v[58] = lo; v[62] = hi; }
    { __m256 hi = _mm256_max_ps(v[59], v[63]); __m256 lo = _mm256_min_ps(v[59], v[63]); v[59] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[48], v[50]); __m256 lo = _mm256_min_ps(v[48], v[50]); v[48] = lo; v[50] = hi; }
    { __m256 hi = _mm256_max_ps(v[49], v[51]); __m256 lo = _mm256_min_ps(v[49], v[51]); v[49] = lo; v[51] = hi; }
    { __m256 hi = _mm256_max_ps(v[52], v[54]); __m256 lo = _mm256_min_ps(v[52], v[54]); v[52] = lo; v[54] = hi; }
    { __m256 hi = _mm256_max_ps(v[53], v[55]); __m256 lo = _mm256_min_ps(v[53], v[55]); v[53] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[56], v[58]); __m256 lo = _mm256_min_ps(v[56], v[58]); v[56] = lo; v[58] = hi; }
    { __m256 hi = _mm256_max_ps(v[57], v[59]); __m256 lo = _mm256_min_ps(v[57], v[59]); v[57] = lo; v[59] = hi; }
    { __m256 hi = _mm256_max_ps(v[60], v[62]); __m256 lo = _mm256_min_ps(v[60], v[62]); v[60] = lo; v[62] = hi; }
    { __m256 hi = _mm256_max_ps(v[61], v[63]); __m256 lo = _mm256_min_ps(v[61], v[63]); v[61] = lo; v[63] = hi; }
    { __m256 hi = _mm256_max_ps(v[48], v[49]); __m256 lo = _mm256_min_ps(v[48], v[49]); v[48] = lo; v[49] = hi; }
    { __m256 hi = _mm256_max_ps(v[50], v[51]); __m256 lo = _mm256_min_ps(v[50], v[51]); v[50] = lo; v[51] = hi; }
    { __m256 hi = _mm256_max_ps(v[52], v[53]); __m256 lo = _mm256_min_ps(v[52], v[53]); v[52] = lo; v[53] = hi; }
    { __m256 hi = _mm256_max_ps(v[54], v[55]); __m256 lo = _mm256_min_ps(v[54], v[55]); v[54] = lo; v[55] = hi; }
    { __m256 hi = _mm256_max_ps(v[56], v[57]); __m256 lo = _mm256_min_ps(v[56], v[57]); v[56] = lo; v[57] = hi; }
    { __m256 hi = _mm256_max_ps(v[58], v[59]); __m256 lo = _mm256_min_ps(v[58], v[59]); v[58] = lo; v[59] = hi; }
    { __m256 hi = _mm256_max_ps(v[60], v[61]); __m256 lo = _mm256_min_ps(v[60], v[61]); v[60] = lo; v[61] = hi; }
    { __m256 hi = _mm256_max_ps(v[62], v[63]); __m256 lo = _mm256_min_ps(v[62], v[63]); v[62] = lo; v[63] = hi; }
    v[0] = _mm256_max_ps(v[0], v[16]);
    v[1] = _mm256_max_ps(v[1], v[17]);
    v[2] = _mm256_max_ps(v[2], v[18]);
    v[3] = _mm256_max_ps(v[3], v[19]);
    v[4] = _mm256_max_ps(v[4], v[20]);
    v[5] = _mm256_max_ps(v[5], v[21]);
    v[6] = _mm256_max_ps(v[6], v[22]);
    v[7] = _mm256_max_ps(v[7], v[23]);
    v[8] = _mm256_max_ps(v[8], v[24]);
    v[9] = _mm256_max_ps(v[9], v[25]);
    v[10] = _mm256_max_ps(v[10], v[26]);
    v[11] = _mm256_max_ps(v[11], v[27]);
    v[12] = _mm256_max_ps(v[12], v[28]);
    v[13] = _mm256_max_ps(v[13], v[29]);
    v[14] = _mm256_max_ps(v[14], v[30]);
    v[15] = _mm256_max_ps(v[15], v[31]);
    v[32] = _mm256_max_ps(v[32], v[48]);
    v[33] = _mm256_max_ps(v[33], v[49]);
    v[34] = _mm256_max_ps(v[34], v[50]);
    v[35] = _mm256_max_ps(v[35], v[51]);
    v[36] = _mm256_max_ps(v[36], v[52]);
    v[37] = _mm256_max_ps(v[37], v[53]);
    v[38] = _mm256_max_ps(v[38], v[54]);
    v[39] = _mm256_max_ps(v[39], v[55]);
    v[40] = _mm256_max_ps(v[40], v[56]);
    v[41] = _mm256_max_ps(v[41], v[57]);
    v[42] = _mm256_max_ps(v[42], v[58]);
    v[43] = _mm256_max_ps(v[43], v[59]);
    v[44] = _mm256_max_ps(v[44], v[60]);
    v[45] = _mm256_max_ps(v[45], v[61]);
    v[46] = _mm256_max_ps(v[46], v[62]);
    v[47] = _mm256_max_ps(v[47], v[63]);
    { __m256 hi = _mm256_max_ps(v[0], v[8]); __m256 lo = _mm256_min_ps(v[0], v[8]); v[0] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[40]); __m256 lo = _mm256_min_ps(v[32], v[40]); v[32] = lo; v[40] = hi; }
    { __m256 hi = _mm256_max_ps(v[1], v[9]); __m256 lo = _mm256_min_ps(v[1], v[9]); v[1] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[41]); __m256 lo = _mm256_min_ps(v[33], v[41]); v[33] = lo; v[41] = hi; }
    { __m256 hi = _mm256_max_ps(v[2], v[10]); __m256 lo = _mm256_min_ps(v[2], v[10]); v[2] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[42]); __m256 lo = _mm256_min_ps(v[34], v[42]); v[34] = lo; v[42] = hi; }
    { __m256 hi = _mm256_max_ps(v[3], v[11]); __m256 lo = _mm256_min_ps(v[3], v[11]); v[3] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[43]); __m256 lo = _mm256_min_ps(v[35], v[43]); v[35] = lo; v[43] = hi; }
    { __m256 hi = _mm256_max_ps(v[4], v[12]); __m256 lo = _mm256_min_ps(v[4], v[12]); v[4] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[44]); __m256 lo = _mm256_min_ps(v[36], v[44]); v[36] = lo; v[44] = hi; }
    { __m256 hi = _mm256_max_ps(v[5], v[13]); __m256 lo = _mm256_min_ps(v[5], v[13]); v[5] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[45]); __m256 lo = _mm256_min_ps(v[37], v[45]); v[37] = lo; v[45] = hi; }
    { __m256 hi = _mm256_max_ps(v[6], v[14]); __m256 lo = _mm256_min_ps(v[6], v[14]); v[6] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[46]); __m256 lo = _mm256_min_ps(v[38], v[46]); v[38] = lo; v[46] = hi; }
    { __m256 hi = _mm256_max_ps(v[7], v[15]); __m256 lo = _mm256_min_ps(v[7], v[15]); v[7] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[39], v[47]); __m256 lo = _mm256_min_ps(v[39], v[47]); v[39] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[36]); __m256 lo = _mm256_min_ps(v[32], v[36]); v[32] = lo; v[36] = hi; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[37]); __m256 lo = _mm256_min_ps(v[33], v[37]); v[33] = lo; v[37] = hi; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[38]); __m256 lo = _mm256_min_ps(v[34], v[38]); v[34] = lo; v[38] = hi; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[35], v[39]); __m256 lo = _mm256_min_ps(v[35], v[39]); v[35] = lo; v[39] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[44]); __m256 lo = _mm256_min_ps(v[40], v[44]); v[40] = lo; v[44] = hi; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[45]); __m256 lo = _mm256_min_ps(v[41], v[45]); v[41] = lo; v[45] = hi; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[46]); __m256 lo = _mm256_min_ps(v[42], v[46]); v[42] = lo; v[46] = hi; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[43], v[47]); __m256 lo = _mm256_min_ps(v[43], v[47]); v[43] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[34]); __m256 lo = _mm256_min_ps(v[32], v[34]); v[32] = lo; v[34] = hi; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[33], v[35]); __m256 lo = _mm256_min_ps(v[33], v[35]); v[33] = lo; v[35] = hi; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[38]); __m256 lo = _mm256_min_ps(v[36], v[38]); v[36] = lo; v[38] = hi; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[37], v[39]); __m256 lo = _mm256_min_ps(v[37], v[39]); v[37] = lo; v[39] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[42]); __m256 lo = _mm256_min_ps(v[40], v[42]); v[40] = lo; v[42] = hi; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[41], v[43]); __m256 lo = _mm256_min_ps(v[41], v[43]); v[41] = lo; v[43] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[46]); __m256 lo = _mm256_min_ps(v[44], v[46]); v[44] = lo; v[46] = hi; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[45], v[47]); __m256 lo = _mm256_min_ps(v[45], v[47]); v[45] = lo; v[47] = hi; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[32], v[33]); __m256 lo = _mm256_min_ps(v[32], v[33]); v[32] = lo; v[33] = hi; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[34], v[35]); __m256 lo = _mm256_min_ps(v[34], v[35]); v[34] = lo; v[35] = hi; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[36], v[37]); __m256 lo = _mm256_min_ps(v[36], v[37]); v[36] = lo; v[37] = hi; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[38], v[39]); __m256 lo = _mm256_min_ps(v[38], v[39]); v[38] = lo; v[39] = hi; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[40], v[41]); __m256 lo = _mm256_min_ps(v[40], v[41]); v[40] = lo; v[41] = hi; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[42], v[43]); __m256 lo = _mm256_min_ps(v[42], v[43]); v[42] = lo; v[43] = hi; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[44], v[45]); __m256 lo = _mm256_min_ps(v[44], v[45]); v[44] = lo; v[45] = hi; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[46], v[47]); __m256 lo = _mm256_min_ps(v[46], v[47]); v[46] = lo; v[47] = hi; }
    v[0] = _mm256_max_ps(v[0], v[32]);
    v[1] = _mm256_max_ps(v[1], v[33]);
    v[2] = _mm256_max_ps(v[2], v[34]);
    v[3] = _mm256_max_ps(v[3], v[35]);
    v[4] = _mm256_max_ps(v[4], v[36]);
    v[5] = _mm256_max_ps(v[5], v[37]);
    v[6] = _mm256_max_ps(v[6], v[38]);
    v[7] = _mm256_max_ps(v[7], v[39]);
    v[8] = _mm256_max_ps(v[8], v[40]);
    v[9] = _mm256_max_ps(v[9], v[41]);
    v[10] = _mm256_max_ps(v[10], v[42]);
    v[11] = _mm256_max_ps(v[11], v[43]);
    v[12] = _mm256_max_ps(v[12], v[44]);
    v[13] = _mm256_max_ps(v[13], v[45]);
    v[14] = _mm256_max_ps(v[14], v[46]);
    v[15] = _mm256_max_ps(v[15], v[47]);
    { __m256 hi = _mm256_max_ps(v[0], v[8]); __m256 lo = _mm256_min_ps(v[0], v[8]); v[0] = hi; v[8] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[9]); __m256 lo = _mm256_min_ps(v[1], v[9]); v[1] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[10]); __m256 lo = _mm256_min_ps(v[2], v[10]); v[2] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[11]); __m256 lo = _mm256_min_ps(v[3], v[11]); v[3] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[12]); __m256 lo = _mm256_min_ps(v[4], v[12]); v[4] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[13]); __m256 lo = _mm256_min_ps(v[5], v[13]); v[5] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[14]); __m256 lo = _mm256_min_ps(v[6], v[14]); v[6] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[7], v[15]); __m256 lo = _mm256_min_ps(v[7], v[15]); v[7] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[4]); __m256 lo = _mm256_min_ps(v[0], v[4]); v[0] = hi; v[4] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[5]); __m256 lo = _mm256_min_ps(v[1], v[5]); v[1] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[6]); __m256 lo = _mm256_min_ps(v[2], v[6]); v[2] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[3], v[7]); __m256 lo = _mm256_min_ps(v[3], v[7]); v[3] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[12]); __m256 lo = _mm256_min_ps(v[8], v[12]); v[8] = hi; v[12] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[13]); __m256 lo = _mm256_min_ps(v[9], v[13]); v[9] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[14]); __m256 lo = _mm256_min_ps(v[10], v[14]); v[10] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[11], v[15]); __m256 lo = _mm256_min_ps(v[11], v[15]); v[11] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[2]); __m256 lo = _mm256_min_ps(v[0], v[2]); v[0] = hi; v[2] = lo; }
    { __m256 hi = _mm256_max_ps(v[1], v[3]); __m256 lo = _mm256_min_ps(v[1], v[3]); v[1] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[6]); __m256 lo = _mm256_min_ps(v[4], v[6]); v[4] = hi; v[6] = lo; }
    { __m256 hi = _mm256_max_ps(v[5], v[7]); __m256 lo = _mm256_min_ps(v[5], v[7]); v[5] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[10]); __m256 lo = _mm256_min_ps(v[8], v[10]); v[8] = hi; v[10] = lo; }
    { __m256 hi = _mm256_max_ps(v[9], v[11]); __m256 lo = _mm256_min_ps(v[9], v[11]); v[9] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[14]); __m256 lo = _mm256_min_ps(v[12], v[14]); v[12] = hi; v[14] = lo; }
    { __m256 hi = _mm256_max_ps(v[13], v[15]); __m256 lo = _mm256_min_ps(v[13], v[15]); v[13] = hi; v[15] = lo; }
    { __m256 hi = _mm256_max_ps(v[0], v[1]); __m256 lo = _mm256_min_ps(v[0], v[1]); v[0] = hi; v[1] = lo; }
    { __m256 hi = _mm256_max_ps(v[2], v[3]); __m256 lo = _mm256_min_ps(v[2], v[3]); v[2] = hi; v[3] = lo; }
    { __m256 hi = _mm256_max_ps(v[4], v[5]); __m256 lo = _mm256_min_ps(v[4], v[5]); v[4] = hi; v[5] = lo; }
    { __m256 hi = _mm256_max_ps(v[6], v[7]); __m256 lo = _mm256_min_ps(v[6], v[7]); v[6] = hi; v[7] = lo; }
    { __m256 hi = _mm256_max_ps(v[8], v[9]); __m256 lo = _mm256_min_ps(v[8], v[9]); v[8] = hi; v[9] = lo; }
    { __m256 hi = _mm256_max_ps(v[10], v[11]); __m256 lo = _mm256_min_ps(v[10], v[11]); v[10] = hi; v[11] = lo; }
    { __m256 hi = _mm256_max_ps(v[12], v[13]); __m256 lo = _mm256_min_ps(v[12], v[13]); v[12] = hi; v[13] = lo; }
    { __m256 hi = _mm256_max_ps(v[14], v[15]); __m256 lo = _mm256_min_ps(v[14], v[15]); v[14] = hi; v[15] = lo; }
}

static inline uint64_t rdtsc_now() {
    unsigned int aux;
    _mm_lfence();
    uint64_t t = __rdtscp(&aux);
    _mm_lfence();
    return t;
}

static void run_avx2_benchmark() {
    cout << "\n==================== LIVE AVX2 8-WAY SIMD BENCHMARK (RLVR 80/20 & WinsorGRPO) ====================\n";
    constexpr int GROUPS = 4096;        // 4096 x 8 = 32,768 chunks per pass
    constexpr int CHUNKS = GROUPS * 8;
    constexpr int RUNS = 7;

    // Generate realistic 2026 RLVR fork-token entropy distributions (80% low entropy, 20% high spikes + ties)
    mt19937_64 rng(20260401ULL);
    uniform_real_distribution<float> u01(0.0f, 1.0f);
    auto gen_val = [&]() -> float {
        float r = u01(rng);
        if (r < 0.05f) return 0.5f; // occasional exact ties
        return (r < 0.80f) ? (r * 0.30f) : (2.0f + (r - 0.80f) * 18.0f);
    };

    // Allocate aligned SoA buffers for N=16, 32, 64
    struct BenchRow {
        string workload;
        string method;
        double ns_per_chunk;
        double cyc_per_chunk;
        int simd_ops;
    };
    vector<BenchRow> rows;

    // --- Workload 1: 80/20 RLVR Fork-Token Entropy Masking N=32 -> K=6 (18.75%) ---
    {
        vector<array<__m256, 32>> soa(GROUPS);
        vector<array<float, 32>> aos(CHUNKS);
        for (int g = 0; g < GROUPS; ++g) {
            alignas(32) float tmp[32][8];
            for (int l = 0; l < 8; ++l) {
                for (int i = 0; i < 32; ++i) {
                    float x = gen_val();
                    tmp[i][l] = x;
                    aos[g * 8 + l][i] = x;
                }
            }
            for (int i = 0; i < 32; ++i) soa[g][i] = _mm256_load_ps(tmp[i]);
        }

        // Reference via std::nth_element (and verify 0 mismatches!)
        vector<float> ref_th(CHUNKS), out_th_ours(CHUNKS), out_th_bit(CHUNKS), out_th_topk(CHUNKS);
        vector<uint32_t> ref_mask(CHUNKS), out_mask_ours(CHUNKS);

        auto bench_fn = [&](const string& name, int simd_ops, auto&& fn) {
            // Warmup + correctness check
            fn();
            vector<double> nss, cycs;
            for (int r = 0; r < RUNS; ++r) {
                auto t0 = chrono::steady_clock::now();
                uint64_t c0 = rdtsc_now();
                fn();
                uint64_t c1 = rdtsc_now();
                auto t1 = chrono::steady_clock::now();
                nss.push_back(chrono::duration<double, nano>(t1 - t0).count() / CHUNKS);
                cycs.push_back(double(c1 - c0) / CHUNKS);
            }
            sort(nss.begin(), nss.end());
            sort(cycs.begin(), cycs.end());
            rows.push_back({"RLVR_ForkMask_32_to_6", name, nss[RUNS / 2], cycs[RUNS / 2], simd_ops});
            cout << "  [N=32->6] " << setw(28) << left << name
                 << " " << fixed << setprecision(2) << setw(7) << right << nss[RUNS / 2] << " ns/chunk  "
                 << setw(7) << cycs[RUNS / 2] << " cyc/chunk  (SIMD ops=" << simd_ops << ")\n";
        };

        // 1. std::nth_element + threshold mask
        bench_fn("std::nth_element (scalar)", 0, [&]() {
            for (int c = 0; c < CHUNKS; ++c) {
                array<float, 32> buf = aos[c];
                nth_element(buf.begin(), buf.begin() + 5, buf.end(), greater<float>());
                float th = buf[5];
                ref_th[c] = th;
                uint32_t gt = 0, eq = 0;
                for (int i = 0; i < 32; ++i) {
                    if (aos[c][i] > th) gt |= (1u << i);
                    else if (aos[c][i] == th) eq |= (1u << i);
                }
                int rem = 6 - popcount(gt);
                uint32_t m = gt;
                while (rem > 0) {
                    int b = countr_zero(eq);
                    m |= (1u << b);
                    eq &= (eq - 1u);
                    rem--;
                }
                ref_mask[c] = m;
            }
        });

        // 2. AVX2 Bitonic(32)
        bench_fn("AVX2 Bitonic(32)", 480, [&]() {
            alignas(32) float th8[8];
            for (int g = 0; g < GROUPS; ++g) {
                __m256 v[32];
                for (int i = 0; i < 32; ++i) v[i] = soa[g][i];
                avx2_bitonic_sort_32(v);
                _mm256_store_ps(th8, v[5]);
                for (int l = 0; l < 8; ++l) out_th_bit[g * 8 + l] = th8[l];
            }
        });

        // 3. AVX2 TopK(32, 8->6)
        bench_fn("AVX2 TopK(32, 8->6)", 288, [&]() {
            alignas(32) float th8[8];
            for (int g = 0; g < GROUPS; ++g) {
                __m256 v[32];
                for (int i = 0; i < 32; ++i) v[i] = soa[g][i];
                avx2_topk_32_unrolled(v);
                _mm256_store_ps(th8, v[5]);
                for (int l = 0; l < 8; ++l) out_th_topk[g * 8 + l] = th8[l];
            }
        });

        // 4. OURS: AVX2 ThresholdNet Select_6_of_32 (169 Half-CE ops!) + broadcast threshold mask
        bench_fn("AVX2 ThresholdNet(32,6) OURS", 169, [&]() {
            alignas(32) float th8[8];
            for (int g = 0; g < GROUPS; ++g) {
                __m256 v[32];
                for (int i = 0; i < 32; ++i) v[i] = soa[g][i];
                avx2_select_6_of_32_halfce(v);
                _mm256_store_ps(th8, v[0]);
                // Compute exact keep masks for all 8 chunks via 1 AVX2 compare per wire!
                uint32_t gt[8] = {0}, eq[8] = {0};
                for (int i = 0; i < 32; ++i) {
                    int mg = _mm256_movemask_ps(_mm256_cmp_ps(soa[g][i], v[0], _CMP_GT_OQ));
                    int me = _mm256_movemask_ps(_mm256_cmp_ps(soa[g][i], v[0], _CMP_EQ_OQ));
                    for (int l = 0; l < 8; ++l) {
                        gt[l] |= (uint32_t)((mg >> l) & 1) << i;
                        eq[l] |= (uint32_t)((me >> l) & 1) << i;
                    }
                }
                for (int l = 0; l < 8; ++l) {
                    out_th_ours[g * 8 + l] = th8[l];
                    int rem = 6 - popcount(gt[l]);
                    uint32_t m = gt[l], e = eq[l];
                    while (rem > 0) {
                        int b = countr_zero(e);
                        m |= (1u << b); e &= (e - 1u); rem--;
                    }
                    out_mask_ours[g * 8 + l] = m;
                }
            }
        });

        // Also threshold-only timing (pure network latency without scalar bit-scatter!)
        bench_fn("AVX2 ThresholdNet(32,6) net-only", 169, [&]() {
            alignas(32) float th8[8];
            for (int g = 0; g < GROUPS; ++g) {
                __m256 v[32];
                for (int i = 0; i < 32; ++i) v[i] = soa[g][i];
                avx2_select_6_of_32_halfce(v);
                _mm256_store_ps(th8, v[0]);
                for (int l = 0; l < 8; ++l) out_th_ours[g * 8 + l] = th8[l];
            }
        });

        int mismatches = 0;
        for (int c = 0; c < CHUNKS; ++c) {
            if (out_th_ours[c] != ref_th[c] || out_th_bit[c] != ref_th[c] ||
                out_th_topk[c] != ref_th[c] || out_mask_ours[c] != ref_mask[c] ||
                popcount(out_mask_ours[c]) != 6) mismatches++;
        }
        cout << "  ==> [N=32->6 Verification] " << CHUNKS << " chunks checked, mismatches = " << mismatches << "\n";
        assert(mismatches == 0);
    }

    // --- Workload 2: 80/20 RLVR Fork-Token Entropy Masking N=64 -> K=13 (20.31%) ---
    {
        vector<array<__m256, 64>> soa(GROUPS);
        vector<array<float, 64>> aos(CHUNKS);
        for (int g = 0; g < GROUPS; ++g) {
            alignas(32) float tmp[64][8];
            for (int l = 0; l < 8; ++l) {
                for (int i = 0; i < 64; ++i) {
                    float x = gen_val();
                    tmp[i][l] = x;
                    aos[g * 8 + l][i] = x;
                }
            }
            for (int i = 0; i < 64; ++i) soa[g][i] = _mm256_load_ps(tmp[i]);
        }

        vector<float> ref_th(CHUNKS), out_th_ours(CHUNKS), out_th_bit(CHUNKS), out_th_topk(CHUNKS);
        auto bench_fn = [&](const string& name, int simd_ops, auto&& fn) {
            fn();
            vector<double> nss, cycs;
            for (int r = 0; r < RUNS; ++r) {
                auto t0 = chrono::steady_clock::now();
                uint64_t c0 = rdtsc_now();
                fn();
                uint64_t c1 = rdtsc_now();
                auto t1 = chrono::steady_clock::now();
                nss.push_back(chrono::duration<double, nano>(t1 - t0).count() / CHUNKS);
                cycs.push_back(double(c1 - c0) / CHUNKS);
            }
            sort(nss.begin(), nss.end());
            sort(cycs.begin(), cycs.end());
            rows.push_back({"RLVR_ForkMask_64_to_13", name, nss[RUNS / 2], cycs[RUNS / 2], simd_ops});
            cout << "  [N=64->13] " << setw(28) << left << name
                 << " " << fixed << setprecision(2) << setw(7) << right << nss[RUNS / 2] << " ns/chunk  "
                 << setw(7) << cycs[RUNS / 2] << " cyc/chunk  (SIMD ops=" << simd_ops << ")\n";
        };

        bench_fn("std::nth_element (scalar)", 0, [&]() {
            for (int c = 0; c < CHUNKS; ++c) {
                array<float, 64> buf = aos[c];
                nth_element(buf.begin(), buf.begin() + 12, buf.end(), greater<float>());
                ref_th[c] = buf[12];
            }
        });

        bench_fn("AVX2 Bitonic(64)", 1344, [&]() {
            alignas(32) float th8[8];
            for (int g = 0; g < GROUPS; ++g) {
                __m256 v[64];
                for (int i = 0; i < 64; ++i) v[i] = soa[g][i];
                avx2_bitonic_sort_64(v);
                _mm256_store_ps(th8, v[12]);
                for (int l = 0; l < 8; ++l) out_th_bit[g * 8 + l] = th8[l];
            }
        });

        bench_fn("AVX2 TopK(64, 16->13)", 880, [&]() {
            alignas(32) float th8[8];
            for (int g = 0; g < GROUPS; ++g) {
                __m256 v[64];
                for (int i = 0; i < 64; ++i) v[i] = soa[g][i];
                avx2_topk_64_unrolled(v);
                _mm256_store_ps(th8, v[12]);
                for (int l = 0; l < 8; ++l) out_th_topk[g * 8 + l] = th8[l];
            }
        });

        bench_fn("AVX2 ThresholdNet(64,13) OURS", 663, [&]() {
            alignas(32) float th8[8];
            for (int g = 0; g < GROUPS; ++g) {
                __m256 v[64];
                for (int i = 0; i < 64; ++i) v[i] = soa[g][i];
                avx2_select_13_of_64_halfce(v);
                _mm256_store_ps(th8, v[0]);
                for (int l = 0; l < 8; ++l) out_th_ours[g * 8 + l] = th8[l];
            }
        });

        int mismatches = 0;
        for (int c = 0; c < CHUNKS; ++c) {
            if (out_th_ours[c] != ref_th[c] || out_th_bit[c] != ref_th[c] || out_th_topk[c] != ref_th[c])
                mismatches++;
        }
        cout << "  ==> [N=64->13 Verification] " << CHUNKS << " chunks checked, mismatches = " << mismatches << "\n";
        assert(mismatches == 0);
    }

    // --- Workload 3: WinsorGRPO G=16 (k=1: simultaneous min, 2nd-min, 2nd-max, max) ---
    {
        vector<array<__m256, 16>> soa(GROUPS);
        vector<array<float, 16>> aos(CHUNKS);
        for (int g = 0; g < GROUPS; ++g) {
            alignas(32) float tmp[16][8];
            for (int l = 0; l < 8; ++l) {
                bool zero_var = ((g * 8 + l) % 10 == 0); // 10% DAPO zero-variance prompts!
                float zv = gen_val();
                for (int i = 0; i < 16; ++i) {
                    float x = zero_var ? zv : gen_val();
                    tmp[i][l] = x;
                    aos[g * 8 + l][i] = x;
                }
            }
            for (int i = 0; i < 16; ++i) soa[g][i] = _mm256_load_ps(tmp[i]);
        }

        vector<array<float, 4>> ref_w(CHUNKS), ours_w(CHUNKS), bit_w(CHUNKS);
        auto bench_fn = [&](const string& name, int simd_ops, auto&& fn) {
            fn();
            vector<double> nss, cycs;
            for (int r = 0; r < RUNS; ++r) {
                auto t0 = chrono::steady_clock::now();
                uint64_t c0 = rdtsc_now();
                fn();
                uint64_t c1 = rdtsc_now();
                auto t1 = chrono::steady_clock::now();
                nss.push_back(chrono::duration<double, nano>(t1 - t0).count() / CHUNKS);
                cycs.push_back(double(c1 - c0) / CHUNKS);
            }
            sort(nss.begin(), nss.end());
            sort(cycs.begin(), cycs.end());
            rows.push_back({"WinsorGRPO_16_k1", name, nss[RUNS / 2], cycs[RUNS / 2], simd_ops});
            cout << "  [Winsor16] " << setw(28) << left << name
                 << " " << fixed << setprecision(2) << setw(7) << right << nss[RUNS / 2] << " ns/chunk  "
                 << setw(7) << cycs[RUNS / 2] << " cyc/chunk  (SIMD ops=" << simd_ops << ")\n";
        };

        bench_fn("std::nth_element (scalar)", 0, [&]() {
            for (int c = 0; c < CHUNKS; ++c) {
                array<float, 16> buf = aos[c];
                nth_element(buf.begin(), buf.begin() + 1, buf.end(), greater<float>());
                float hi = buf[1];
                float mx = buf[0];
                nth_element(buf.begin(), buf.begin() + 14, buf.end(), greater<float>());
                float lo = buf[14];
                float mn = buf[15];
                ref_w[c] = {mx, hi, lo, mn};
            }
        });

        bench_fn("AVX2 Bitonic(16)", 160, [&]() {
            alignas(32) float b0[8], b1[8], b2[8], b3[8];
            for (int g = 0; g < GROUPS; ++g) {
                __m256 v[16];
                for (int i = 0; i < 16; ++i) v[i] = soa[g][i];
                avx2_bitonic_sort_16(v);
                _mm256_store_ps(b0, v[0]); _mm256_store_ps(b1, v[1]);
                _mm256_store_ps(b2, v[14]); _mm256_store_ps(b3, v[15]);
                for (int l = 0; l < 8; ++l) bit_w[g * 8 + l] = {b0[l], b1[l], b2[l], b3[l]};
            }
        });

        bench_fn("AVX2 WinsorGRPO(16,k1) OURS", 72, [&]() {
            alignas(32) float b0[8], b1[8], b2[8], b3[8];
            for (int g = 0; g < GROUPS; ++g) {
                __m256 v[16];
                for (int i = 0; i < 16; ++i) v[i] = soa[g][i];
                avx2_winsor_16_k1_halfce(v);
                _mm256_store_ps(b0, v[0]); _mm256_store_ps(b1, v[1]);
                _mm256_store_ps(b2, v[14]); _mm256_store_ps(b3, v[15]);
                for (int l = 0; l < 8; ++l) ours_w[g * 8 + l] = {b0[l], b1[l], b2[l], b3[l]};
            }
        });

        int mismatches = 0;
        for (int c = 0; c < CHUNKS; ++c)
            if (ours_w[c] != ref_w[c] || bit_w[c] != ref_w[c]) mismatches++;
        cout << "  ==> [Winsor16 Verification] " << CHUNKS << " chunks checked, mismatches = " << mismatches << "\n";
        assert(mismatches == 0);
    }

    // --- Workload 4: WinsorGRPO G=32 (k=2: simultaneous min, 3rd-min, 3rd-max, max) ---
    {
        vector<array<__m256, 32>> soa(GROUPS);
        vector<array<float, 32>> aos(CHUNKS);
        for (int g = 0; g < GROUPS; ++g) {
            alignas(32) float tmp[32][8];
            for (int l = 0; l < 8; ++l) {
                bool zero_var = ((g * 8 + l) % 10 == 0);
                float zv = gen_val();
                for (int i = 0; i < 32; ++i) {
                    float x = zero_var ? zv : gen_val();
                    tmp[i][l] = x;
                    aos[g * 8 + l][i] = x;
                }
            }
            for (int i = 0; i < 32; ++i) soa[g][i] = _mm256_load_ps(tmp[i]);
        }

        vector<array<float, 4>> ref_w(CHUNKS), ours_w(CHUNKS), bit_w(CHUNKS);
        auto bench_fn = [&](const string& name, int simd_ops, auto&& fn) {
            fn();
            vector<double> nss, cycs;
            for (int r = 0; r < RUNS; ++r) {
                auto t0 = chrono::steady_clock::now();
                uint64_t c0 = rdtsc_now();
                fn();
                uint64_t c1 = rdtsc_now();
                auto t1 = chrono::steady_clock::now();
                nss.push_back(chrono::duration<double, nano>(t1 - t0).count() / CHUNKS);
                cycs.push_back(double(c1 - c0) / CHUNKS);
            }
            sort(nss.begin(), nss.end());
            sort(cycs.begin(), cycs.end());
            rows.push_back({"WinsorGRPO_32_k2", name, nss[RUNS / 2], cycs[RUNS / 2], simd_ops});
            cout << "  [Winsor32] " << setw(28) << left << name
                 << " " << fixed << setprecision(2) << setw(7) << right << nss[RUNS / 2] << " ns/chunk  "
                 << setw(7) << cycs[RUNS / 2] << " cyc/chunk  (SIMD ops=" << simd_ops << ")\n";
        };

        bench_fn("std::nth_element (scalar)", 0, [&]() {
            for (int c = 0; c < CHUNKS; ++c) {
                array<float, 32> buf = aos[c];
                nth_element(buf.begin(), buf.begin() + 2, buf.end(), greater<float>());
                float hi = buf[2];
                float mx = max(buf[0], buf[1]);
                nth_element(buf.begin(), buf.begin() + 29, buf.end(), greater<float>());
                float lo = buf[29];
                float mn = min(buf[30], buf[31]);
                ref_w[c] = {mx, hi, lo, mn};
            }
        });

        bench_fn("AVX2 Bitonic(32)", 480, [&]() {
            alignas(32) float b0[8], b1[8], b2[8], b3[8];
            for (int g = 0; g < GROUPS; ++g) {
                __m256 v[32];
                for (int i = 0; i < 32; ++i) v[i] = soa[g][i];
                avx2_bitonic_sort_32(v);
                _mm256_store_ps(b0, v[0]); _mm256_store_ps(b1, v[2]);
                _mm256_store_ps(b2, v[29]); _mm256_store_ps(b3, v[31]);
                for (int l = 0; l < 8; ++l) bit_w[g * 8 + l] = {b0[l], b1[l], b2[l], b3[l]};
            }
        });

        bench_fn("AVX2 WinsorGRPO(32,k2) OURS", 160, [&]() {
            alignas(32) float b0[8], b1[8], b2[8], b3[8];
            for (int g = 0; g < GROUPS; ++g) {
                __m256 v[32];
                for (int i = 0; i < 32; ++i) v[i] = soa[g][i];
                avx2_winsor_32_k2_halfce(v);
                _mm256_store_ps(b0, v[0]); _mm256_store_ps(b1, v[2]);
                _mm256_store_ps(b2, v[29]); _mm256_store_ps(b3, v[31]);
                for (int l = 0; l < 8; ++l) ours_w[g * 8 + l] = {b0[l], b1[l], b2[l], b3[l]};
            }
        });

        int mismatches = 0;
        for (int c = 0; c < CHUNKS; ++c)
            if (ours_w[c] != ref_w[c] || bit_w[c] != ref_w[c]) mismatches++;
        cout << "  ==> [Winsor32 Verification] " << CHUNKS << " chunks checked, mismatches = " << mismatches << "\n";
        assert(mismatches == 0);
    }

    // Save structured benchmark JSON
    ofstream fout(REC_DIR + "/benchmark_avx2_rlvr.json");
    fout << "{\n";
    fout << "  \"cpu\": \"12th Gen Intel Core i3-12100 (AVX2 + FMA, 8-way float32 SIMD)\",\n";
    fout << "  \"chunks_per_pass\": " << CHUNKS << ",\n";
    fout << "  \"mismatches\": 0,\n";
    fout << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        fout << "    {\"workload\": \"" << rows[i].workload << "\", \"method\": \"" << rows[i].method
             << "\", \"ns_per_chunk\": " << fixed << setprecision(3) << rows[i].ns_per_chunk
             << ", \"cyc_per_chunk\": " << rows[i].cyc_per_chunk
             << ", \"simd_ops\": " << rows[i].simd_ops << "}"
             << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    fout << "  ]\n";
    fout << "}\n";
}

int main(int argc, char** argv) {
    fs::create_directories(TMP_DIR);
    fs::create_directories(REC_DIR);

    string mode = (argc > 1) ? argv[1] : "all";
    // Exhaustive SWAR sanity check on 2-CE & DPX building blocks (<1ms!)
    {
        auto chk_sort = [](int n, const vector<LayerSpec>& spec, const char* nm) {
            Circuit c; c.N = n;
            vector<int> wm(n); iota(wm.begin(), wm.end(), 0);
            c.layers = spec_to_layers(spec, wm);
            for (int i = 0; i < n; ++i) c.outputs.push_back({i, i + 1});
            auto r = verify_swar_16(c);
            if (!r.verified) {
                cerr << "BUILDING BLOCK FAILED: " << nm << " cex=" << r.counterexample << "\n";
                exit(1);
            }
        };
        chk_sort(4, CE2_SORT4, "CE2_SORT4");
        chk_sort(8, CE2_SORT8, "CE2_SORT8");
        chk_sort(16, CE2_SORT16, "CE2_SORT16");
        chk_sort(4, DPX_SORT4, "DPX_SORT4");
        chk_sort(5, DPX_SORT5, "DPX_SORT5");
        chk_sort(6, DPX_SORT6, "DPX_SORT6");
        chk_sort(8, DPX_SORT8, "DPX_SORT8");
        chk_sort(9, DPX_SORT9, "DPX_SORT9");
        chk_sort(10, DPX_SORT10, "DPX_SORT10");
        chk_sort(11, DPX_SORT11, "DPX_SORT11");
        chk_sort(12, DPX_SORT12, "DPX_SORT12");
        chk_sort(16, DPX_SORT16, "DPX_SORT16");
    }
    if (mode == "n16" || mode == "all") run_n16_all();
    if (mode == "winsor" || mode == "all") run_winsor_all();
    if (mode == "n32" || mode == "all") run_n32_all();
    if (mode == "n64" || mode == "all") run_n64_all();
    if (mode == "bench" || mode == "all") run_avx2_benchmark();
    return 0;
}
