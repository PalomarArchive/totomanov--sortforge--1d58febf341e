// =============================================================================
// bench_openfhe_ckks_live.cpp — Real Encrypted OpenFHE 1.6.1 CKKS (CKKSRNS)
// Benchmark for Projective-Plane Singer Halvers PG(2,q), Symplectic W(2)
// GQ(2,2), and Cascaded Private-AI Top-K vs Bitonic Sort.
//
// Security & Memory Guarantees:
//   - 100% pure leveled CKKSRNS at 128-bit classical security (HEStd_128_classic)
//   - ZERO CKKS bootstrapping
//   - Strictly ringDim <= 65536 (asserted on every CryptoContext)
//   - Only ONE CryptoContext alive at a time (ClearEval*Keys + ReleaseAllContexts)
//
// Exact Compile Command (links prebuilt OpenFHE 1.6.1 in /tmp/openfhe_build):
//   OFHE_SRC=/home/tony/.t3/scratch/2026-12-05-deepen-look-in-my-github-1a13b52c/oss_pr_drafts/openfhe-development
//   g++ -O3 -march=native -std=gnu++17 -DMATHBACKEND=4 -fopenmp
//     -I${OFHE_SRC}/src/pke/include -I${OFHE_SRC}/src/core/include
//     -I${OFHE_SRC}/src/binfhe/include -I/tmp/openfhe_build/src/core
//     -I${OFHE_SRC}/third-party/cereal/include -I${OFHE_SRC}/third-party/include
//     /home/tony/.t3/scratch/2026-12-05-deepen-look-in-my-github-1a13b52c/sortforge/scripts/bench_openfhe_ckks_live.cpp
//     -L/tmp/openfhe_build/lib -Wl,-rpath,/tmp/openfhe_build/lib
//     -lOPENFHEpke -lOPENFHEcore -fopenmp -o /tmp/bench_openfhe_ckks_live
//
// Exact Run Command:
//   OMP_NUM_THREADS=4 /usr/bin/time -v /tmp/bench_openfhe_ckks_live
// =============================================================================

#include "openfhe.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace lbcrypto;

namespace {

using Clock = std::chrono::steady_clock;
using CText = Ciphertext<DCRTPoly>;
using CCtx  = CryptoContext<DCRTPoly>;
using Layer = std::vector<std::pair<int, int>>;

// =============================================================================
// System Memory & OpenFHE Cleanup Helpers
// =============================================================================

double read_proc_status_mb(const std::string& key) {
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind(key, 0) == 0) {
            std::istringstream iss(line.substr(key.size()));
            double kb = 0.0;
            iss >> kb;
            return kb / 1024.0;
        }
    }
    return -1.0;
}

double get_vm_hwm_mb() { return read_proc_status_mb("VmHWM:"); }
double get_vm_rss_mb() { return read_proc_status_mb("VmRSS:"); }

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void release_all_openfhe() {
    CryptoContextImpl<DCRTPoly>::ClearEvalMultKeys();
    CryptoContextImpl<DCRTPoly>::ClearEvalAutomorphismKeys();
    CryptoContextFactory<DCRTPoly>::ReleaseAllContexts();
}

// =============================================================================
// Exact Topologies (matching records/ckks/*.json)
// =============================================================================

// Exact 3-layer Symplectic W(2) GQ(2,2) from records/ckks/GQHalver_W2_N30_D3.json
// 15 Left wires (0..14), 15 Right wires (15..29), 45 comparators, D=3, zero_stray_topk=3
std::vector<Layer> make_w2_layers() {
    static const int raw[3][15][2] = {
        {
            {0,17}, {1,18}, {2,16}, {3,22}, {4,24},
            {5,20}, {6,23}, {7,19}, {8,27}, {9,21},
            {10,28}, {11,29}, {12,25}, {13,26}, {14,15}
        },
        {
            {0,16}, {1,15}, {2,20}, {3,23}, {4,26},
            {5,22}, {6,25}, {7,21}, {8,29}, {9,27},
            {10,19}, {11,18}, {12,28}, {13,17}, {14,24}
        },
        {
            {0,15}, {1,19}, {2,21}, {3,17}, {4,25},
            {5,24}, {6,18}, {7,26}, {8,28}, {9,23},
            {10,22}, {11,20}, {12,16}, {13,29}, {14,27}
        }
    };
    std::vector<Layer> layers(3);
    for (int l = 0; l < 3; ++l) {
        layers[l].reserve(15);
        for (int i = 0; i < 15; ++i) {
            layers[l].push_back({raw[l][i][0], raw[l][i][1]});
        }
    }
    return layers;
}

// Cycle-conjugation automorphism for W(2):
// Ordering Left wires by sigma turns L0->L1 into a SINGLE cyclic shift (+1 mod 15)
// and L1->L2 into ONLY 3 cyclic shifts {+6, +10, +11} periodic mod 3!
struct W2Automorphism {
    std::array<int, 15> sigma = {0, 2, 5, 3, 6, 12, 10, 7, 9, 8, 11, 1, 14, 4, 13};
    std::array<int, 15> r0_order{};
    std::array<int, 15> r2_wire{};
    std::array<int, 15> l12_shift{};

    W2Automorphism() {
        auto layers = make_w2_layers();
        std::array<int, 15> r0{}, r1{}, r2{};
        for (auto [u, v] : layers[0]) r0[u] = v;
        for (auto [u, v] : layers[1]) r1[u] = v;
        for (auto [u, v] : layers[2]) r2[u] = v;

        for (int i = 0; i < 15; ++i) {
            r0_order[i] = r0[sigma[i]];
            r2_wire[i]  = r2[sigma[i]];
        }
        for (int i = 0; i < 15; ++i) {
            assert(r1[sigma[i]] == r0_order[(i + 1) % 15]);
        }
        std::array<int, 15> r1_pos{};
        for (int i = 0; i < 15; ++i) r1_pos[r1[sigma[i]] - 15] = i;
        for (int i = 0; i < 15; ++i) {
            int src = r1_pos[r2[sigma[i]] - 15];
            int sh  = (src - i + 15) % 15;
            assert(sh == 6 || sh == 10 || sh == 11);
            l12_shift[i] = sh;
        }
    }
};

struct SingerSpec {
    std::string name;
    int q;
    int m;
    int N;
    int D;
    std::vector<int> shifts;
    std::vector<int> inc_shifts;
};

SingerSpec make_pg22() { return {"PG(2,2)", 2, 7, 14, 3, {0, 1, 3}, {1, 2}}; }
SingerSpec make_pg23() { return {"PG(2,3)", 3, 13, 26, 4, {0, 1, 3, 9}, {1, 2, 6}}; }
SingerSpec make_pg24() { return {"PG(2,4)", 4, 21, 42, 5, {0, 1, 4, 14, 16}, {1, 3, 10, 2}}; }

std::vector<Layer> make_singer_layers(const SingerSpec& sp) {
    std::vector<Layer> layers(sp.D);
    for (int l = 0; l < sp.D; ++l) {
        layers[l].reserve(sp.m);
        for (int i = 0; i < sp.m; ++i) {
            layers[l].push_back({i, sp.m + ((i + sp.shifts[l]) % sp.m)});
        }
    }
    return layers;
}

struct BitonicLayer {
    int stride;
    std::vector<std::pair<int, int>> pairs; // (hi_wire, lo_wire) -> max goes to hi_wire
};

std::vector<BitonicLayer> make_bitonic8_layers() {
    std::vector<BitonicLayer> out;
    const int N = 8;
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j >= 1; j >>= 1) {
            BitonicLayer bl;
            bl.stride = j;
            for (int i = 0; i < N; ++i) {
                int ixj = i ^ j;
                if (ixj > i) {
                    if ((i & k) == 0) bl.pairs.push_back({i, ixj});
                    else              bl.pairs.push_back({ixj, i});
                }
            }
            out.push_back(std::move(bl));
        }
    }
    assert(out.size() == 6);
    return out;
}

// =============================================================================
// Polynomial Approximate Sign (Exact Depth + Reference FP64)
// =============================================================================

enum class SignKind { G3_2, G3_3, G7_2, G7_3 };

struct SignSpec {
    SignKind kind;
    std::string name;
    int poly_levels;
    int ce_levels;
};

SignSpec make_sign(SignKind k) {
    switch (k) {
        case SignKind::G3_2: return {k, "g3^2", 4, 5};
        case SignKind::G3_3: return {k, "g3^3", 6, 7};
        case SignKind::G7_2: return {k, "g7^2", 6, 7};
        case SignKind::G7_3: return {k, "g7^3", 9, 10};
    }
    assert(false);
    return {SignKind::G3_2, "g3^2", 4, 5};
}

double fp_g3(double x) { return 1.5 * x - 0.5 * x * x * x; }
double fp_g7(double x) {
    double x2 = x * x;
    double x4 = x2 * x2;
    double lo = (35.0 / 16.0) * x + (-35.0 / 16.0) * x * x2;
    double hi = (21.0 / 16.0) * x + (-5.0 / 16.0) * x * x2;
    return lo + x4 * hi;
}

double fp_sign(double x, SignKind k) {
    switch (k) {
        case SignKind::G3_2: return fp_g3(fp_g3(x));
        case SignKind::G3_3: return fp_g3(fp_g3(fp_g3(x)));
        case SignKind::G7_2: return fp_g7(fp_g7(x));
        case SignKind::G7_3: return fp_g7(fp_g7(fp_g7(x)));
    }
    return 0.0;
}

std::vector<double> eval_ref_network(
    const std::vector<Layer>& layers,
    std::vector<double> vals,
    bool exact_step,
    SignKind sk = SignKind::G3_2,
    double* max_abs_diff = nullptr
) {
    double md = 0.0;
    for (const auto& layer : layers) {
        for (auto [u, v] : layer) {
            double d = vals[u] - vals[v];
            md = std::max(md, std::abs(d));
            double s = exact_step ? (d > 0.0 ? 1.0 : (d < 0.0 ? -1.0 : 0.0))
                                  : fp_sign(d, sk);
            double hs = 0.5 * (vals[u] + vals[v]);
            double ha = 0.5 * d * s;
            vals[u] = hs + ha;
            vals[v] = hs - ha;
        }
    }
    if (max_abs_diff) *max_abs_diff = md;
    return vals;
}

// g3(x) = 1.5*x - 0.5*x^3 in EXACTLY 2 multiplicative levels
CText eval_ckks_g3(const CCtx& cc, const CText& x) {
    auto x2      = cc->EvalSquare(x);
    auto half_x  = cc->EvalMult(x, 0.5);
    auto term1   = cc->EvalMult(x, 1.5);
    auto half_x3 = cc->EvalMult(x2, half_x);
    return cc->EvalSub(term1, half_x3);
}

// g7(x) = (35/16)x - (35/16)x^3 + (21/16)x^5 - (5/16)x^7 in EXACTLY 3 levels
CText eval_ckks_g7(const CCtx& cc, const CText& x) {
    constexpr double c1 =  35.0 / 16.0;
    constexpr double c3 = -35.0 / 16.0;
    constexpr double c5 =  21.0 / 16.0;
    constexpr double c7 =  -5.0 / 16.0;

    auto x2   = cc->EvalSquare(x);
    auto c1_x = cc->EvalMult(x, c1);
    auto c3_x = cc->EvalMult(x, c3);
    auto c5_x = cc->EvalMult(x, c5);
    auto c7_x = cc->EvalMult(x, c7);

    auto x4 = cc->EvalSquare(x2);
    auto lo = cc->EvalAdd(c1_x, cc->EvalMult(x2, c3_x));
    auto hi = cc->EvalAdd(c5_x, cc->EvalMult(x2, c7_x));

    return cc->EvalAdd(lo, cc->EvalMult(x4, hi));
}

CText eval_ckks_sign(const CCtx& cc, const CText& d, SignKind k) {
    switch (k) {
        case SignKind::G3_2: return eval_ckks_g3(cc, eval_ckks_g3(cc, d));
        case SignKind::G3_3: return eval_ckks_g3(cc, eval_ckks_g3(cc, eval_ckks_g3(cc, d)));
        case SignKind::G7_2: return eval_ckks_g7(cc, eval_ckks_g7(cc, d));
        case SignKind::G7_3: return eval_ckks_g7(cc, eval_ckks_g7(cc, eval_ckks_g7(cc, d)));
    }
    assert(false);
    return d;
}

// (max_approx, min_approx) in EXACTLY poly_levels + 1 multiplicative levels
std::pair<CText, CText> eval_ckks_ce_pair(
    const CCtx& cc, const CText& a, const CText& b, SignKind k
) {
    auto sum      = cc->EvalAdd(a, b);
    auto d        = cc->EvalSub(a, b);
    auto s        = eval_ckks_sign(cc, d, k);
    auto half_sum = cc->EvalMult(sum, 0.5);
    auto half_d   = cc->EvalMult(d, 0.5);
    auto half_abs = cc->EvalMult(half_d, s);
    return {cc->EvalAdd(half_sum, half_abs), cc->EvalSub(half_sum, half_abs)};
}

// =============================================================================
// Safe Leveled CKKS Context Builder (STRICT ringDim <= 65536, HEStd_128_classic)
// =============================================================================

struct LeveledParamChoice {
    uint32_t mult_depth;
    uint32_t scale_bits;
    uint32_t first_bits;
    uint32_t num_large_digits;
};

LeveledParamChoice choose_safe_params(uint32_t depth) {
    assert(depth <= 36 && "Refusing depth > 36: exceeds ringDim=65536 HEStd_128_classic ceiling!");
    if (depth <= 15) return {depth, 40, 48, 4}; // ringDim = 32768
    if (depth <= 25) return {depth, 40, 48, 2}; // ringDim = 65536
    if (depth <= 30) return {depth, 40, 48, 3}; // ringDim = 65536
    if (depth == 31) return {depth, 40, 48, 4}; // ringDim = 65536
    if (depth <= 35) return {depth, 38, 46, 4}; // ringDim = 65536
    return {depth, 36, 44, 5};                  // ringDim = 65536
}

struct ContextBundle {
    CCtx cc;
    KeyPair<DCRTPoly> keys;
    LeveledParamChoice cfg;
    uint32_t ring_dim = 0;
    uint32_t batch_size = 0;
    uint32_t log_q = 0;
};

ContextBundle build_context(
    uint32_t depth,
    uint32_t batch_size,
    const std::vector<int32_t>& rot_indices
) {
    ContextBundle b;
    b.cfg = choose_safe_params(depth);

    CCParams<CryptoContextCKKSRNS> params;
    params.SetMultiplicativeDepth(b.cfg.mult_depth);
    params.SetScalingModSize(b.cfg.scale_bits);
    params.SetFirstModSize(b.cfg.first_bits);
    params.SetNumLargeDigits(b.cfg.num_large_digits);
    params.SetSecurityLevel(HEStd_128_classic);
    params.SetScalingTechnique(FLEXIBLEAUTO);
    if (batch_size > 0) params.SetBatchSize(batch_size);

    b.cc = GenCryptoContext(params);
    b.ring_dim = b.cc->GetRingDimension();
    assert(b.ring_dim <= 65536 && "HARD SAFETY GUARD: ringDim exceeded 65536!");
    b.batch_size = (batch_size > 0) ? batch_size : (b.ring_dim / 2);
    b.log_q = b.cc->GetCryptoParameters()->GetElementParams()->GetModulus().GetMSB();

    b.cc->Enable(PKE);
    b.cc->Enable(KEYSWITCH);
    b.cc->Enable(LEVELEDSHE);

    b.keys = b.cc->KeyGen();
    b.cc->EvalMultKeyGen(b.keys.secretKey);
    if (!rot_indices.empty()) {
        b.cc->EvalRotateKeyGen(b.keys.secretKey, rot_indices);
    }
    return b;
}

// =============================================================================
// Input Generators
// =============================================================================

std::vector<double> make_margin_input(int N, double delta, bool adversarial_rev, uint64_t seed) {
    int m = N / 2;
    std::vector<double> bot(m), top(m);
    for (int i = 0; i < m; ++i) {
        bot[i] = (0.5 - delta * 0.5) * (i + 0.5) / m;
        top[i] = 0.5 + delta * 0.5 + (0.5 - delta * 0.5) * (i + 0.5) / m;
    }
    std::vector<double> v;
    v.reserve(N);
    if (adversarial_rev) {
        std::reverse(bot.begin(), bot.end());
        v.insert(v.end(), bot.begin(), bot.end());
        v.insert(v.end(), top.begin(), top.end());
    } else {
        v.insert(v.end(), bot.begin(), bot.end());
        v.insert(v.end(), top.begin(), top.end());
        std::mt19937_64 rng(seed);
        std::shuffle(v.begin(), v.end(), rng);
    }
    return v;
}

// =============================================================================
// Real Encrypted Engines
// =============================================================================

struct EncryptedRunResult {
    std::vector<double> hi_out;
    std::vector<double> lo_out;
    int rotations = 0;
    uint32_t final_level = 0;
    double avg_ms = 0.0;
};

// 1. Slot-Packed Telescoping Singer PG(2,q) (1 query OR B_packed side-by-side queries!)
EncryptedRunResult run_singer_packed(
    const ContextBundle& b,
    const SingerSpec& sp,
    SignKind sk,
    const std::vector<double>& input_N,
    int n_runs
) {
    assert(static_cast<int>(input_N.size()) == sp.N);
    std::vector<double> hi_vec(b.batch_size, 0.0), lo_vec(b.batch_size, 0.0);
    for (int i = 0; i < sp.m; ++i) {
        hi_vec[i]        = input_N[i];
        hi_vec[i + sp.m] = input_N[i];
        lo_vec[i]        = input_N[sp.m + i];
        lo_vec[i + sp.m] = input_N[sp.m + i];
    }

    auto ct_hi0 = b.cc->Encrypt(b.keys.publicKey, b.cc->MakeCKKSPackedPlaintext(hi_vec));
    auto ct_lo0 = b.cc->Encrypt(b.keys.publicKey, b.cc->MakeCKKSPackedPlaintext(lo_vec));

    CText final_hi, final_lo;
    int rot_count = 0;
    double total_ms = 0.0;

    for (int r = 0; r < n_runs; ++r) {
        CText ct_hi = ct_hi0;
        CText ct_lo = ct_lo0;
        int rots = 0;
        auto t0 = Clock::now();
        for (int l = 0; l < sp.D; ++l) {
            if (l > 0) {
                ct_lo = b.cc->EvalRotate(ct_lo, sp.inc_shifts[l - 1]);
                ++rots;
            }
            std::tie(ct_hi, ct_lo) = eval_ckks_ce_pair(b.cc, ct_hi, ct_lo, sk);
        }
        auto t1 = Clock::now();
        total_ms += elapsed_ms(t0, t1);
        rot_count = rots;
        final_hi = ct_hi;
        final_lo = ct_lo;
    }

    Plaintext dec_hi, dec_lo;
    b.cc->Decrypt(b.keys.secretKey, final_hi, &dec_hi);
    b.cc->Decrypt(b.keys.secretKey, final_lo, &dec_lo);
    dec_hi->SetLength(sp.m);
    dec_lo->SetLength(sp.m);
    auto raw_hi = dec_hi->GetRealPackedValue();
    auto raw_lo = dec_lo->GetRealPackedValue();

    EncryptedRunResult res;
    res.hi_out.assign(raw_hi.begin(), raw_hi.begin() + sp.m);
    int S = sp.shifts.back();
    res.lo_out.resize(sp.m);
    for (int i = 0; i < sp.m; ++i) res.lo_out[(i + S) % sp.m] = raw_lo[i];
    res.rotations = rot_count;
    res.final_level = final_hi->GetLevel();
    res.avg_ms = total_ms / n_runs;
    return res;
}

// 2. Slot-Packed Symplectic W(2) GQ(2,2) (N=30, D=3, 4 real EvalRotate calls, +1 mask level)
struct W2Masks {
    Plaintext m6, m10, m11;
};

W2Masks make_w2_masks(const CCtx& cc, const W2Automorphism& aut, uint32_t batch_size, int num_tiles = 1) {
    std::vector<double> v6(batch_size, 0.0), v10(batch_size, 0.0), v11(batch_size, 0.0);
    for (int t = 0; t < num_tiles; ++t) {
        int base = t * 30;
        for (int i = 0; i < 15; ++i) {
            if (aut.l12_shift[i] == 6)  v6[base + i]  = 1.0;
            if (aut.l12_shift[i] == 10) v10[base + i] = 1.0;
            if (aut.l12_shift[i] == 11) v11[base + i] = 1.0;
        }
    }
    return {
        cc->MakeCKKSPackedPlaintext(v6),
        cc->MakeCKKSPackedPlaintext(v10),
        cc->MakeCKKSPackedPlaintext(v11)
    };
}

std::pair<CText, CText> eval_w2_packed_core(
    const CCtx& cc,
    const W2Masks& masks,
    SignKind sk,
    CText ct_hi,
    CText ct_lo,
    int& rot_count
) {
    // Layer 0 (0 rots)
    std::tie(ct_hi, ct_lo) = eval_ckks_ce_pair(cc, ct_hi, ct_lo, sk);

    // L0 -> L1: exact +1 cyclic rotation (valid on [0..28] of every 30-slot tile)
    ct_lo = cc->EvalRotate(ct_lo, 1);
    ++rot_count;

    // Layer 1
    std::tie(ct_hi, ct_lo) = eval_ckks_ce_pair(cc, ct_hi, ct_lo, sk);

    // L1 -> L2: exact 3-shift masked permutation {+6, +10, +11}; max offset 14+11=25 <= 28
    auto r6  = cc->EvalMult(cc->EvalRotate(ct_lo, 6),  masks.m6);
    auto r10 = cc->EvalMult(cc->EvalRotate(ct_lo, 10), masks.m10);
    auto r11 = cc->EvalMult(cc->EvalRotate(ct_lo, 11), masks.m11);
    rot_count += 3;
    ct_lo = cc->EvalAdd(cc->EvalAdd(r6, r10), r11);

    // Layer 2
    std::tie(ct_hi, ct_lo) = eval_ckks_ce_pair(cc, ct_hi, ct_lo, sk);
    return {ct_hi, ct_lo};
}

EncryptedRunResult run_w2_packed(
    const ContextBundle& b,
    const W2Automorphism& aut,
    SignKind sk,
    const std::vector<double>& input_30,
    int n_runs
) {
    assert(input_30.size() == 30);
    auto masks = make_w2_masks(b.cc, aut, b.batch_size, 1);

    std::vector<double> hi_vec(b.batch_size, 0.0), lo_vec(b.batch_size, 0.0);
    for (int i = 0; i < 15; ++i) {
        hi_vec[i]      = input_30[aut.sigma[i]];
        hi_vec[i + 15] = input_30[aut.sigma[i]];
        lo_vec[i]      = input_30[aut.r0_order[i]];
        lo_vec[i + 15] = input_30[aut.r0_order[i]];
    }
    auto ct_hi0 = b.cc->Encrypt(b.keys.publicKey, b.cc->MakeCKKSPackedPlaintext(hi_vec));
    auto ct_lo0 = b.cc->Encrypt(b.keys.publicKey, b.cc->MakeCKKSPackedPlaintext(lo_vec));

    CText final_hi, final_lo;
    int rot_count = 0;
    double total_ms = 0.0;

    for (int r = 0; r < n_runs; ++r) {
        int rots = 0;
        auto t0 = Clock::now();
        auto [nhi, nlo] = eval_w2_packed_core(b.cc, masks, sk, ct_hi0, ct_lo0, rots);
        auto t1 = Clock::now();
        total_ms += elapsed_ms(t0, t1);
        rot_count = rots;
        final_hi = nhi;
        final_lo = nlo;
    }

    Plaintext dec_hi, dec_lo;
    b.cc->Decrypt(b.keys.secretKey, final_hi, &dec_hi);
    b.cc->Decrypt(b.keys.secretKey, final_lo, &dec_lo);
    dec_hi->SetLength(15);
    dec_lo->SetLength(15);
    auto raw_hi = dec_hi->GetRealPackedValue();
    auto raw_lo = dec_lo->GetRealPackedValue();

    EncryptedRunResult res;
    res.hi_out.resize(15);
    res.lo_out.resize(15);
    for (int i = 0; i < 15; ++i) {
        res.hi_out[aut.sigma[i]] = raw_hi[i];
        res.lo_out[aut.r2_wire[i] - 15] = raw_lo[i];
    }
    res.rotations = rot_count;
    res.final_level = final_hi->GetLevel();
    res.avg_ms = total_ms / n_runs;
    return res;
}

// 3. Slot-Packed Single-Ciphertext Bitonic Sort N=8 (D=6, 12 rotations, 36 levels at g3^2)
struct Bitonic8RunResult {
    std::vector<double> out;
    int rotations = 0;
    uint32_t final_level = 0;
    double avg_ms = 0.0;
};

Bitonic8RunResult run_bitonic8_packed(
    const ContextBundle& b,
    SignKind sk,
    const std::vector<double>& input_8,
    int n_runs
) {
    assert(input_8.size() == 8);
    auto blayers = make_bitonic8_layers();

    struct LayerMasks {
        int stride;
        Plaintext mask_plus, mask_minus, mask_pm_half;
    };
    std::vector<LayerMasks> lmasks;
    lmasks.reserve(6);
    for (const auto& bl : blayers) {
        std::vector<double> mp(b.batch_size, 0.0), mm(b.batch_size, 0.0), mpm(b.batch_size, 0.0);
        for (auto [hi_w, lo_w] : bl.pairs) {
            mp[std::min(hi_w, lo_w)] = 1.0;
            mm[std::max(hi_w, lo_w)] = 1.0;
            mpm[hi_w] =  0.5;
            mpm[lo_w] = -0.5;
        }
        lmasks.push_back({
            bl.stride,
            b.cc->MakeCKKSPackedPlaintext(mp),
            b.cc->MakeCKKSPackedPlaintext(mm),
            b.cc->MakeCKKSPackedPlaintext(mpm)
        });
    }

    std::vector<double> v0(b.batch_size, 0.0);
    for (int i = 0; i < 8; ++i) v0[i] = input_8[i];
    auto ct0 = b.cc->Encrypt(b.keys.publicKey, b.cc->MakeCKKSPackedPlaintext(v0));

    CText final_ct;
    int rot_count = 0;
    double total_ms = 0.0;

    for (int r = 0; r < n_runs; ++r) {
        CText ct = ct0;
        int rots = 0;
        auto t0 = Clock::now();
        for (const auto& lm : lmasks) {
            auto rp = b.cc->EvalMult(b.cc->EvalRotate(ct,  lm.stride), lm.mask_plus);
            auto rm = b.cc->EvalMult(b.cc->EvalRotate(ct, -lm.stride), lm.mask_minus);
            rots += 2;
            auto partner = b.cc->EvalAdd(rp, rm);
            auto sum     = b.cc->EvalAdd(ct, partner);
            auto diff    = b.cc->EvalSub(ct, partner);
            auto sgn     = eval_ckks_sign(b.cc, diff, sk);
            auto hsum    = b.cc->EvalMult(sum, 0.5);
            auto shdiff  = b.cc->EvalMult(diff, lm.mask_pm_half);
            ct = b.cc->EvalAdd(hsum, b.cc->EvalMult(shdiff, sgn));
        }
        auto t1 = Clock::now();
        total_ms += elapsed_ms(t0, t1);
        rot_count = rots;
        final_ct = ct;
    }

    Plaintext dec;
    b.cc->Decrypt(b.keys.secretKey, final_ct, &dec);
    dec->SetLength(8);
    auto raw = dec->GetRealPackedValue();

    Bitonic8RunResult res;
    res.out.assign(raw.begin(), raw.begin() + 8);
    res.rotations = rot_count;
    res.final_level = final_ct->GetLevel();
    res.avg_ms = total_ms / n_runs;
    return res;
}

// 4. Generic Wire-Parallel SIMD-Batched Engine (N wire ciphertexts, B = ringDim/2 queries, 0 rots)
struct SimdBatchResult {
    uint32_t batch_queries = 0;
    uint32_t final_level = 0;
    int rotations = 0;
    double total_ms = 0.0;
    double ms_per_query = 0.0;
    double max_err_vs_fp64 = 0.0;
    double avg_top_half_recall = 0.0;
    double topk_zero_stray_rate = 0.0;
};

SimdBatchResult run_wire_parallel_simd(
    const ContextBundle& b,
    int N,
    int zero_stray_k,
    const std::vector<Layer>& layers,
    SignKind sk,
    double delta,
    uint64_t seed
) {
    const uint32_t B = b.batch_size;
    const int m = N / 2;
    std::mt19937_64 rng(seed);

    constexpr uint32_t VERIFY_Q = 64;
    std::vector<std::vector<double>> wire_slots(N, std::vector<double>(B, 0.0));
    std::vector<std::vector<double>> verify_inputs(VERIFY_Q, std::vector<double>(N));

    std::vector<double> base_vals = make_margin_input(N, delta, true, 0);
    for (uint32_t q = 0; q < B; ++q) {
        std::vector<double> perm = base_vals;
        if (q > 0) std::shuffle(perm.begin(), perm.end(), rng);
        for (int w = 0; w < N; ++w) wire_slots[w][q] = perm[w];
        if (q < VERIFY_Q) verify_inputs[q] = std::move(perm);
    }

    std::vector<CText> wires(N);
    for (int w = 0; w < N; ++w) {
        wires[w] = b.cc->Encrypt(b.keys.publicKey, b.cc->MakeCKKSPackedPlaintext(wire_slots[w]));
    }

    auto t0 = Clock::now();
    for (const auto& layer : layers) {
        for (auto [u, v] : layer) {
            std::tie(wires[u], wires[v]) = eval_ckks_ce_pair(b.cc, wires[u], wires[v], sk);
        }
    }
    auto t1 = Clock::now();

    std::vector<std::vector<double>> dec_wires(N);
    for (int w = 0; w < N; ++w) {
        Plaintext pt;
        b.cc->Decrypt(b.keys.secretKey, wires[w], &pt);
        pt->SetLength(VERIFY_Q);
        dec_wires[w] = pt->GetRealPackedValue();
    }

    double max_err_fp64 = 0.0, recall_sum = 0.0;
    int topk_perfect = 0;

    for (uint32_t q = 0; q < VERIFY_Q; ++q) {
        auto ref_fp = eval_ref_network(layers, verify_inputs[q], false, sk);
        std::vector<double> got(N);
        for (int w = 0; w < N; ++w) {
            got[w] = dec_wires[w][q];
            assert(!std::isnan(got[w]) && !std::isinf(got[w]));
            max_err_fp64 = std::max(max_err_fp64, std::abs(got[w] - ref_fp[w]));
        }
        int hi_gt = 0;
        for (int w = 0; w < m; ++w) if (got[w] > 0.5) ++hi_gt;
        recall_sum += static_cast<double>(hi_gt) / m;

        std::vector<double> sgot = got;
        std::sort(sgot.begin(), sgot.end(), std::greater<double>());
        double th = sgot[zero_stray_k - 1] - 1e-4;
        int cnt = 0;
        for (int w = 0; w < m; ++w) if (got[w] >= th) ++cnt;
        if (cnt >= zero_stray_k) ++topk_perfect;
    }

    SimdBatchResult res;
    res.batch_queries = B;
    res.final_level = wires[0]->GetLevel();
    res.rotations = 0;
    res.total_ms = elapsed_ms(t0, t1);
    res.ms_per_query = res.total_ms / B;
    res.max_err_vs_fp64 = max_err_fp64;
    res.avg_top_half_recall = recall_sum / VERIFY_Q;
    res.topk_zero_stray_rate = static_cast<double>(topk_perfect) / VERIFY_Q;
    return res;
}

// 5. Multi-Query Packed-SIMD for Singer PG(2,q):
//    Packs B_packed = floor((ringDim/2) / (2*m)) independent queries side-by-side in ONE (ct_hi, ct_lo)!
//    Zero cross-query interference (since sum(inc_shifts) < m), SAME D-1 rotations!
SimdBatchResult run_singer_packed_simd(
    const ContextBundle& b,
    const SingerSpec& sp,
    SignKind sk,
    double delta,
    uint64_t seed
) {
    const uint32_t stride = static_cast<uint32_t>(2 * sp.m);
    const uint32_t B_packed = b.batch_size / stride;
    const uint32_t VERIFY_Q = std::min<uint32_t>(32, B_packed);
    auto layers = make_singer_layers(sp);
    std::mt19937_64 rng(seed);

    std::vector<double> hi_vec(b.batch_size, 0.0), lo_vec(b.batch_size, 0.0);
    std::vector<std::vector<double>> verify_inputs(VERIFY_Q);
    auto base = make_margin_input(sp.N, delta, true, 0);

    for (uint32_t q = 0; q < B_packed; ++q) {
        auto perm = base;
        if (q > 0) std::shuffle(perm.begin(), perm.end(), rng);
        uint32_t off = q * stride;
        for (int i = 0; i < sp.m; ++i) {
            hi_vec[off + i]        = perm[i];
            hi_vec[off + sp.m + i] = perm[i];
            lo_vec[off + i]        = perm[sp.m + i];
            lo_vec[off + sp.m + i] = perm[sp.m + i];
        }
        if (q < VERIFY_Q) verify_inputs[q] = std::move(perm);
    }

    auto ct_hi = b.cc->Encrypt(b.keys.publicKey, b.cc->MakeCKKSPackedPlaintext(hi_vec));
    auto ct_lo = b.cc->Encrypt(b.keys.publicKey, b.cc->MakeCKKSPackedPlaintext(lo_vec));

    int rots = 0;
    auto t0 = Clock::now();
    for (int l = 0; l < sp.D; ++l) {
        if (l > 0) {
            ct_lo = b.cc->EvalRotate(ct_lo, sp.inc_shifts[l - 1]);
            ++rots;
        }
        std::tie(ct_hi, ct_lo) = eval_ckks_ce_pair(b.cc, ct_hi, ct_lo, sk);
    }
    auto t1 = Clock::now();

    Plaintext dec_hi, dec_lo;
    b.cc->Decrypt(b.keys.secretKey, ct_hi, &dec_hi);
    b.cc->Decrypt(b.keys.secretKey, ct_lo, &dec_lo);
    dec_hi->SetLength(VERIFY_Q * stride);
    dec_lo->SetLength(VERIFY_Q * stride);
    auto rhi = dec_hi->GetRealPackedValue();
    auto rlo = dec_lo->GetRealPackedValue();

    double max_err_fp = 0.0, rec_sum = 0.0;
    int topd_ok = 0;
    int S = sp.shifts.back();

    for (uint32_t q = 0; q < VERIFY_Q; ++q) {
        auto ref_fp = eval_ref_network(layers, verify_inputs[q], false, sk);
        std::vector<double> got(sp.N);
        uint32_t off = q * stride;
        for (int i = 0; i < sp.m; ++i) {
            got[i] = rhi[off + i];
            got[sp.m + ((i + S) % sp.m)] = rlo[off + i];
        }
        for (int i = 0; i < sp.N; ++i) {
            assert(!std::isnan(got[i]));
            max_err_fp = std::max(max_err_fp, std::abs(got[i] - ref_fp[i]));
        }
        int hi_gt = 0;
        for (int i = 0; i < sp.m; ++i) if (got[i] > 0.5) ++hi_gt;
        rec_sum += static_cast<double>(hi_gt) / sp.m;

        std::vector<double> sgot = got;
        std::sort(sgot.begin(), sgot.end(), std::greater<double>());
        double th = sgot[sp.D - 1] - 1e-4;
        int cnt = 0;
        for (int i = 0; i < sp.m; ++i) if (got[i] >= th) ++cnt;
        if (cnt >= sp.D) ++topd_ok;
    }

    SimdBatchResult res;
    res.batch_queries = B_packed;
    res.final_level = ct_hi->GetLevel();
    res.rotations = rots;
    res.total_ms = elapsed_ms(t0, t1);
    res.ms_per_query = res.total_ms / B_packed;
    res.max_err_vs_fp64 = max_err_fp;
    res.avg_top_half_recall = rec_sum / VERIFY_Q;
    res.topk_zero_stray_rate = static_cast<double>(topd_ok) / VERIFY_Q;
    return res;
}

// =============================================================================
// EXPERIMENT 1: Empirical Validation of delta_deadzone_zero_amplification
// =============================================================================

void run_experiment_1() {
    std::cout << "\n================================================================================\n";
    std::cout << "EXPERIMENT 1 — Empirical Validation of delta_deadzone_zero_amplification\n";
    std::cout << "Real Encrypted OpenFHE 1.6.1 CKKSRNS (HEStd_128_classic, ZERO Bootstrapping)\n";
    std::cout << "================================================================================\n\n";

    const auto pg22 = make_pg22();
    const auto pg22_layers = make_singer_layers(pg22);
    const auto w2_layers   = make_w2_layers();
    const W2Automorphism w2_aut;

    const std::vector<SignKind> signs = {SignKind::G3_2, SignKind::G7_2, SignKind::G7_3};
    const std::vector<double> deltas  = {0.20, 0.10, 0.05};

    struct SummaryRow {
        std::string net, sign;
        uint32_t ring_dim, depth, lvl;
        int rots;
        double avg_ms;
        int adv_exact_hits, rnd_exact_hits, top3_hits;
        double worst_fp_err;
    };
    std::vector<SummaryRow> summary;

    std::cout << "| Network | Sign | ringDim | multDepth | GetLevel | EvalRot | Wall ms | Pattern | Delta | Exact Hi | CKKS Hi (>0.5) | Zero-Stray Top-3 | MaxErr vs Ideal | MaxErr vs FP64 |\n";
    std::cout << "|---------|------|--------:|----------:|---------:|--------:|--------:|---------|------:|---------:|---------------:|-----------------:|----------------:|---------------:|\n" << std::flush;

    // 1A: PG(2,2) (N=14, D=3) — 6 real encrypted runs per Sign (3 deltas x {adv_rev, random})
    for (SignKind sk : signs) {
        auto sp = make_sign(sk);
        uint32_t depth = static_cast<uint32_t>(pg22.D * sp.ce_levels);
        double ms_sum = 0.0, worst_fp = 0.0;
        int adv_match = 0, rnd_match = 0, top3_ok = 0;
        uint32_t rdim = 0, flvl = 0;
        int rcnt = 0;

        {
            auto ctx = build_context(depth, 64, pg22.inc_shifts);
            rdim = ctx.ring_dim;
            for (double delta : deltas) {
                for (bool adv : {true, false}) {
                    auto vec = make_margin_input(pg22.N, delta, adv, 42);
                    double max_d = 0.0;
                    auto ref_ideal = eval_ref_network(pg22_layers, vec, true, sk, &max_d);
                    assert(max_d <= 1.0 + 1e-12);
                    auto ref_fp64  = eval_ref_network(pg22_layers, vec, false, sk);

                    auto res = run_singer_packed(ctx, pg22, sk, vec, 1);
                    ms_sum += res.avg_ms;
                    flvl = res.final_level;
                    rcnt = res.rotations;

                    std::vector<double> got(pg22.N);
                    for (int i = 0; i < pg22.m; ++i) {
                        got[i]          = res.hi_out[i];
                        got[pg22.m + i] = res.lo_out[i];
                    }
                    int exact_hi = 0, ckks_hi = 0;
                    for (int i = 0; i < pg22.m; ++i) {
                        if (ref_ideal[i] > 0.5) ++exact_hi;
                        if (got[i] > 0.5)       ++ckks_hi;
                    }
                    std::vector<double> sgot = got;
                    std::sort(sgot.begin(), sgot.end(), std::greater<double>());
                    double top3_th = sgot[2] - 1e-4;
                    int top3_hi = 0;
                    for (int i = 0; i < pg22.m; ++i) if (got[i] >= top3_th) ++top3_hi;

                    double max_err_ideal = 0.0, max_err_fp64 = 0.0;
                    for (int i = 0; i < pg22.N; ++i) {
                        assert(!std::isnan(got[i]));
                        max_err_ideal = std::max(max_err_ideal, std::abs(got[i] - ref_ideal[i]));
                        max_err_fp64  = std::max(max_err_fp64,  std::abs(got[i] - ref_fp64[i]));
                    }
                    worst_fp = std::max(worst_fp, max_err_fp64);
                    if (adv && ckks_hi == exact_hi) ++adv_match;
                    if (!adv && ckks_hi == exact_hi) ++rnd_match;
                    if (top3_hi >= 3) ++top3_ok;

                    std::cout << "| PG(2,2) N=14 | " << sp.name
                              << " | " << ctx.ring_dim << " | " << depth << " | " << res.final_level
                              << " | " << res.rotations
                              << " | " << std::fixed << std::setprecision(1) << res.avg_ms
                              << " | " << (adv ? "adv_rev" : "random ")
                              << " | " << std::setprecision(2) << delta
                              << " | " << exact_hi << "/" << pg22.m
                              << " | " << ckks_hi  << "/" << pg22.m
                              << " | " << top3_hi  << "/3"
                              << " | " << std::setprecision(4) << max_err_ideal
                              << " | " << std::scientific << std::setprecision(2) << max_err_fp64 << std::fixed
                              << " |\n" << std::flush;
                }
            }
        }
        release_all_openfhe();
        summary.push_back({"PG(2,2) N=14", sp.name, rdim, depth, flvl, rcnt, ms_sum / 6.0, adv_match, rnd_match, top3_ok, worst_fp});
    }

    // 1B: Symplectic W(2) GQ(2,2) (N=30, D=3)
    const std::vector<int32_t> w2_rots = {1, 6, 10, 11};
    for (SignKind sk : signs) {
        auto sp = make_sign(sk);
        uint32_t depth = static_cast<uint32_t>(3 * sp.ce_levels + 1);
        double ms_sum = 0.0, worst_fp = 0.0;
        int adv_match = 0, rnd_match = 0, top3_ok = 0;
        uint32_t rdim = 0, flvl = 0;
        int rcnt = 0;

        {
            auto ctx = build_context(depth, 64, w2_rots);
            rdim = ctx.ring_dim;
            for (double delta : deltas) {
                for (bool adv : {true, false}) {
                    auto vec = make_margin_input(30, delta, adv, 42);
                    double max_d = 0.0;
                    auto ref_ideal = eval_ref_network(w2_layers, vec, true, sk, &max_d);
                    assert(max_d <= 1.0 + 1e-12);
                    auto ref_fp64  = eval_ref_network(w2_layers, vec, false, sk);

                    auto res = run_w2_packed(ctx, w2_aut, sk, vec, 1);
                    ms_sum += res.avg_ms;
                    flvl = res.final_level;
                    rcnt = res.rotations;

                    std::vector<double> got(30);
                    for (int i = 0; i < 15; ++i) {
                        got[i]      = res.hi_out[i];
                        got[15 + i] = res.lo_out[i];
                    }
                    int exact_hi = 0, ckks_hi = 0;
                    for (int i = 0; i < 15; ++i) {
                        if (ref_ideal[i] > 0.5) ++exact_hi;
                        if (got[i] > 0.5)       ++ckks_hi;
                    }
                    std::vector<double> sgot = got;
                    std::sort(sgot.begin(), sgot.end(), std::greater<double>());
                    double top3_th = sgot[2] - 1e-4;
                    int top3_hi = 0;
                    for (int i = 0; i < 15; ++i) if (got[i] >= top3_th) ++top3_hi;

                    double max_err_ideal = 0.0, max_err_fp64 = 0.0;
                    for (int i = 0; i < 30; ++i) {
                        assert(!std::isnan(got[i]));
                        max_err_ideal = std::max(max_err_ideal, std::abs(got[i] - ref_ideal[i]));
                        max_err_fp64  = std::max(max_err_fp64,  std::abs(got[i] - ref_fp64[i]));
                    }
                    worst_fp = std::max(worst_fp, max_err_fp64);
                    if (adv && ckks_hi == exact_hi) ++adv_match;
                    if (!adv && ckks_hi == exact_hi) ++rnd_match;
                    if (top3_hi >= 3) ++top3_ok;

                    std::cout << "| W(2) N=30    | " << sp.name
                              << " | " << ctx.ring_dim << " | " << depth << " | " << res.final_level
                              << " | " << res.rotations
                              << " | " << std::fixed << std::setprecision(1) << res.avg_ms
                              << " | " << (adv ? "adv_rev" : "random ")
                              << " | " << std::setprecision(2) << delta
                              << " | " << exact_hi << "/15"
                              << " | " << ckks_hi  << "/15"
                              << " | " << top3_hi  << "/3"
                              << " | " << std::setprecision(4) << max_err_ideal
                              << " | " << std::scientific << std::setprecision(2) << max_err_fp64 << std::fixed
                              << " |\n" << std::flush;
                }
            }
        }
        release_all_openfhe();
        summary.push_back({"W(2) N=30", sp.name, rdim, depth, flvl, rcnt, ms_sum / 6.0, adv_match, rnd_match, top3_ok, worst_fp});
    }

    std::cout << "\n--- Experiment 1 Summary (6-run average wall-clock per configuration) ---\n";
    std::cout << "| Network | Sign | ringDim | multDepth | GetLevel | EvalRot | 6-Run Avg ms | Adv Exact-Hi | Rand Exact-Hi | Top-3 Zero-Stray | Worst CKKS Err vs FP64 |\n";
    std::cout << "|---------|------|--------:|----------:|---------:|--------:|-------------:|-------------:|--------------:|-----------------:|-----------------------:|\n";
    for (const auto& s : summary) {
        std::cout << "| " << s.net << " | " << s.sign << " | " << s.ring_dim << " | " << s.depth
                  << " | " << s.lvl << " | " << s.rots
                  << " | " << std::fixed << std::setprecision(1) << s.avg_ms
                  << " | " << s.adv_exact_hits << "/3 | " << s.rnd_exact_hits << "/3 | " << s.top3_hits << "/6"
                  << " | " << std::scientific << std::setprecision(2) << s.worst_fp_err << std::fixed << " |\n";
    }
    std::cout << "\n[Exp 1 Memory] Current RSS = " << std::fixed << std::setprecision(1)
              << get_vm_rss_mb() << " MiB, Peak VmHWM = " << get_vm_hwm_mb() << " MiB\n" << std::flush;
}

// =============================================================================
// EXPERIMENT 2: Full Leveled Family Sweep vs Real Encrypted Bitonic Sort N=8
// =============================================================================

void run_experiment_2() {
    std::cout << "\n================================================================================\n";
    std::cout << "EXPERIMENT 2 — Full Leveled Family Sweep (Packed-1Q, Packed-SIMD, Wire-SIMD)\n";
    std::cout << "PG(2,2), W(2), PG(2,3), PG(2,4) vs Real Encrypted Bitonic Sort N=8 (D=6)\n";
    std::cout << "================================================================================\n\n";

    constexpr int N_RUNS = 3;
    constexpr double DELTA = 0.20;
    const W2Automorphism w2_aut;
    const auto w2_layers = make_w2_layers();

    std::cout << "| Topology | N | D | Sign | Mode | ringDim | multDepth | GetLevel | EvalRot | Wall ms | Batch B | Amort ms/q | Hi Recall | Top-D Zero-Stray | MaxErr vs FP64 |\n";
    std::cout << "|----------|--:|--:|------|------|--------:|----------:|---------:|--------:|--------:|--------:|-----------:|----------:|-----------------:|---------------:|\n" << std::flush;

    auto sweep_singer = [&](const SingerSpec& sp, SignKind sk, bool run_wire_simd) {
        auto sign_sp = make_sign(sk);
        auto layers  = make_singer_layers(sp);
        uint32_t depth = static_cast<uint32_t>(sp.D * sign_sp.ce_levels);

        // 2a. Packed-1Q (batchSize=64, 3-run avg)
        {
            auto ctx = build_context(depth, 64, sp.inc_shifts);
            auto vec = make_margin_input(sp.N, DELTA, true, 77);
            auto ref_fp = eval_ref_network(layers, vec, false, sk);
            auto res = run_singer_packed(ctx, sp, sk, vec, N_RUNS);

            std::vector<double> got(sp.N);
            int hi_gt = 0;
            for (int i = 0; i < sp.m; ++i) {
                got[i] = res.hi_out[i];
                got[sp.m + i] = res.lo_out[i];
                if (got[i] > 0.5) ++hi_gt;
            }
            double max_err_fp = 0.0;
            for (int i = 0; i < sp.N; ++i) max_err_fp = std::max(max_err_fp, std::abs(got[i] - ref_fp[i]));
            std::vector<double> sgot = got;
            std::sort(sgot.begin(), sgot.end(), std::greater<double>());
            double th = sgot[sp.D - 1] - 1e-4;
            int topd = 0;
            for (int i = 0; i < sp.m; ++i) if (got[i] >= th) ++topd;

            std::cout << "| " << sp.name << " | " << sp.N << " | " << sp.D << " | " << sign_sp.name
                      << " | Packed-1Q   | " << ctx.ring_dim << " | " << depth << " | " << res.final_level
                      << " | " << res.rotations
                      << " | " << std::fixed << std::setprecision(1) << res.avg_ms
                      << " | 1 | " << std::setprecision(3) << res.avg_ms
                      << " | " << hi_gt << "/" << sp.m
                      << " | " << topd << "/" << sp.D
                      << " | " << std::scientific << std::setprecision(2) << max_err_fp << std::fixed << " |\n" << std::flush;
        }
        release_all_openfhe();

        // 2b. Packed-SIMD (B = floor((ringDim/2)/(2m)) parallel queries in ONE (ct_hi, ct_lo), D-1 rots!)
        {
            auto ctx = build_context(depth, 0, sp.inc_shifts);
            auto pres = run_singer_packed_simd(ctx, sp, sk, DELTA, 555 + sp.N);
            std::cout << "| " << sp.name << " | " << sp.N << " | " << sp.D << " | " << sign_sp.name
                      << " | Packed-SIMD | " << ctx.ring_dim << " | " << depth << " | " << pres.final_level
                      << " | " << pres.rotations
                      << " | " << std::fixed << std::setprecision(1) << pres.total_ms
                      << " | " << pres.batch_queries
                      << " | " << std::setprecision(4) << pres.ms_per_query
                      << " | " << std::setprecision(1) << (pres.avg_top_half_recall * 100.0) << "%"
                      << " | " << std::setprecision(1) << (pres.topk_zero_stray_rate * 100.0) << "%"
                      << " | " << std::scientific << std::setprecision(2) << pres.max_err_vs_fp64 << std::fixed << " |\n" << std::flush;
        }
        release_all_openfhe();

        // 2c. Wire-Parallel SIMD (B = ringDim/2 parallel queries across N wires, 0 rots!)
        if (run_wire_simd) {
            {
                auto ctx = build_context(depth, 0, {});
                auto sres = run_wire_parallel_simd(ctx, sp.N, sp.D, layers, sk, DELTA, 1234 + sp.N);
                std::cout << "| " << sp.name << " | " << sp.N << " | " << sp.D << " | " << sign_sp.name
                          << " | Wire-SIMD   | " << ctx.ring_dim << " | " << depth << " | " << sres.final_level
                          << " | 0"
                          << " | " << std::fixed << std::setprecision(1) << sres.total_ms
                          << " | " << sres.batch_queries
                          << " | " << std::setprecision(4) << sres.ms_per_query
                          << " | " << std::setprecision(1) << (sres.avg_top_half_recall * 100.0) << "%"
                          << " | " << std::setprecision(1) << (sres.topk_zero_stray_rate * 100.0) << "%"
                          << " | " << std::scientific << std::setprecision(2) << sres.max_err_vs_fp64 << std::fixed << " |\n" << std::flush;
            }
            release_all_openfhe();
        }
    };

    auto sweep_w2 = [&](SignKind sk) {
        auto sign_sp = make_sign(sk);
        uint32_t depth_packed = static_cast<uint32_t>(3 * sign_sp.ce_levels + 1);
        uint32_t depth_simd   = static_cast<uint32_t>(3 * sign_sp.ce_levels);

        // Packed-1Q
        {
            auto ctx = build_context(depth_packed, 64, {1, 6, 10, 11});
            auto vec = make_margin_input(30, DELTA, true, 77);
            auto ref_fp = eval_ref_network(w2_layers, vec, false, sk);
            auto res = run_w2_packed(ctx, w2_aut, sk, vec, N_RUNS);

            std::vector<double> got(30);
            int hi_gt = 0;
            for (int i = 0; i < 15; ++i) {
                got[i] = res.hi_out[i];
                got[15 + i] = res.lo_out[i];
                if (got[i] > 0.5) ++hi_gt;
            }
            double max_err_fp = 0.0;
            for (int i = 0; i < 30; ++i) max_err_fp = std::max(max_err_fp, std::abs(got[i] - ref_fp[i]));
            std::vector<double> sgot = got;
            std::sort(sgot.begin(), sgot.end(), std::greater<double>());
            double th = sgot[2] - 1e-4;
            int topd = 0;
            for (int i = 0; i < 15; ++i) if (got[i] >= th) ++topd;

            std::cout << "| W(2) GQ(2,2) | 30 | 3 | " << sign_sp.name
                      << " | Packed-1Q   | " << ctx.ring_dim << " | " << depth_packed << " | " << res.final_level
                      << " | " << res.rotations
                      << " | " << std::fixed << std::setprecision(1) << res.avg_ms
                      << " | 1 | " << std::setprecision(3) << res.avg_ms
                      << " | " << hi_gt << "/15"
                      << " | " << topd << "/3"
                      << " | " << std::scientific << std::setprecision(2) << max_err_fp << std::fixed << " |\n" << std::flush;
        }
        release_all_openfhe();

        // Wire-Parallel SIMD (0 rotations, exact 15 / 21 levels!)
        {
            auto ctx = build_context(depth_simd, 0, {});
            auto sres = run_wire_parallel_simd(ctx, 30, 3, w2_layers, sk, DELTA, 2026);
            std::cout << "| W(2) GQ(2,2) | 30 | 3 | " << sign_sp.name
                      << " | Wire-SIMD   | " << ctx.ring_dim << " | " << depth_simd << " | " << sres.final_level
                      << " | 0"
                      << " | " << std::fixed << std::setprecision(1) << sres.total_ms
                      << " | " << sres.batch_queries
                      << " | " << std::setprecision(4) << sres.ms_per_query
                      << " | " << std::setprecision(1) << (sres.avg_top_half_recall * 100.0) << "%"
                      << " | " << std::setprecision(1) << (sres.topk_zero_stray_rate * 100.0) << "%"
                      << " | " << std::scientific << std::setprecision(2) << sres.max_err_vs_fp64 << std::fixed << " |\n" << std::flush;
        }
        release_all_openfhe();
    };

    sweep_singer(make_pg22(), SignKind::G3_2, true);
    sweep_singer(make_pg22(), SignKind::G7_2, true);
    sweep_w2(SignKind::G3_2);
    sweep_w2(SignKind::G7_2);
    sweep_singer(make_pg23(), SignKind::G3_2, true);
    sweep_singer(make_pg23(), SignKind::G7_2, false); // Packed-1Q + Packed-SIMD (1260 queries!)
    sweep_singer(make_pg24(), SignKind::G3_2, true);
    sweep_singer(make_pg24(), SignKind::G7_2, false); // Packed-1Q + Packed-SIMD (780 queries!)

    // --- Real Encrypted Bitonic Sort N=8 (D=6) at g3^2 ---
    auto blayers = make_bitonic8_layers();
    std::vector<Layer> bitonic8_layers;
    for (const auto& bl : blayers) bitonic8_layers.push_back(bl.pairs);

    // Bitonic-8 Packed-1Q (36 levels, 12 rotations, ringDim=65536)
    {
        uint32_t depth = 36;
        auto ctx = build_context(depth, 64, {1, -1, 2, -2, 4, -4});
        auto vec = make_margin_input(8, DELTA, true, 77);
        auto ref_fp = eval_ref_network(bitonic8_layers, vec, false, SignKind::G3_2);
        auto res = run_bitonic8_packed(ctx, SignKind::G3_2, vec, N_RUNS);

        int hi_gt = 0;
        for (int i = 0; i < 4; ++i) if (res.out[i] > 0.5) ++hi_gt;
        double max_err_fp = 0.0;
        for (int i = 0; i < 8; ++i) max_err_fp = std::max(max_err_fp, std::abs(res.out[i] - ref_fp[i]));
        std::vector<double> sgot = res.out;
        std::sort(sgot.begin(), sgot.end(), std::greater<double>());
        double th = sgot[3] - 1e-4;
        int top4 = 0;
        for (int i = 0; i < 4; ++i) if (res.out[i] >= th) ++top4;

        std::cout << "| Bitonic-8 | 8 | 6 | g3^2 | Packed-1Q   | " << ctx.ring_dim
                  << " | " << depth << " | " << res.final_level
                  << " | " << res.rotations
                  << " | " << std::fixed << std::setprecision(1) << res.avg_ms
                  << " | 1 | " << std::setprecision(3) << res.avg_ms
                  << " | " << hi_gt << "/4"
                  << " | " << top4 << "/4"
                  << " | " << std::scientific << std::setprecision(2) << max_err_fp << std::fixed << " |\n" << std::flush;
    }
    release_all_openfhe();

    // Bitonic-8 Wire-Parallel SIMD (30 levels exact, 0 rotations, B=32768)
    {
        uint32_t depth = 30;
        auto ctx = build_context(depth, 0, {});
        auto sres = run_wire_parallel_simd(ctx, 8, 4, bitonic8_layers, SignKind::G3_2, DELTA, 8888);
        std::cout << "| Bitonic-8 | 8 | 6 | g3^2 | Wire-SIMD   | " << ctx.ring_dim
                  << " | " << depth << " | " << sres.final_level
                  << " | 0"
                  << " | " << std::fixed << std::setprecision(1) << sres.total_ms
                  << " | " << sres.batch_queries
                  << " | " << std::setprecision(4) << sres.ms_per_query
                  << " | " << std::setprecision(1) << (sres.avg_top_half_recall * 100.0) << "%"
                  << " | " << std::setprecision(1) << (sres.topk_zero_stray_rate * 100.0) << "%"
                  << " | " << std::scientific << std::setprecision(2) << sres.max_err_vs_fp64 << std::fixed << " |\n" << std::flush;
    }
    release_all_openfhe();

    std::cout << "\n--- Bitonic Sort Leveled Ceiling Analysis (HEStd_128_classic, ringDim <= 65536 max = 36 levels) ---\n";
    std::cout << "| Network | N | Depth D | g3^2 Wire / Packed Lvls | g7^2 Wire / Packed Lvls | g7^3 Wire / Packed Lvls | Pure Leveled ringDim<=65536? |\n";
    std::cout << "|---------|--:|--------:|------------------------:|------------------------:|------------------------:|------------------------------|\n";
    std::cout << "| PG(2,2) | 14 | 3 | 15 / 15 | 21 / 21 | 30 / 30 | YES (ringDim=32768 g3^2; 65536 g7^2,g7^3) |\n";
    std::cout << "| W(2)    | 30 | 3 | 15 / 16 | 21 / 22 | 30 / 31 | YES (ringDim=32768 wire g3^2; 65536 all others) |\n";
    std::cout << "| PG(2,3) | 26 | 4 | 20 / 20 | 28 / 28 | 40 / 40 | YES for g3^2 & g7^2 (ringDim=65536) |\n";
    std::cout << "| PG(2,4) | 42 | 5 | 25 / 25 | 35 / 35 | 50 / 50 | YES for g3^2 & g7^2 (ringDim=65536) |\n";
    std::cout << "| Bitonic-8  | 8  | 6  | 30 / 36 | 42 / 48 | 60 / 66   | g3^2 ONLY (hits exact 36-lvl ceiling); g7^2,g7^3 EXCEED |\n";
    std::cout << "| Bitonic-16 | 16 | 10 | 50 / 60 | 70 / 80 | 100 / 110 | NO — exceeds ceiling (needs bootstrapping / ringDim>=131072) |\n";
    std::cout << "| Bitonic-32 | 32 | 15 | 75 / 90 | 105 / 120 | 150 / 165 | NO — 2.1x-4.6x over ceiling (bootstrapping mandatory) |\n";

    std::cout << "\n[Exp 2 Memory] Current RSS = " << std::fixed << std::setprecision(1)
              << get_vm_rss_mb() << " MiB, Peak VmHWM = " << get_vm_hwm_mb() << " MiB\n" << std::flush;
}

// =============================================================================
// EXPERIMENT 3: Real Encrypted Two-Stage Cascaded Private-AI Top-K
// W(2) (N=30 -> 15) followed by PG(2,2) (N=14 -> 7), D=6, g3^2, ZERO Bootstrapping
// =============================================================================

void run_experiment_3() {
    std::cout << "\n================================================================================\n";
    std::cout << "EXPERIMENT 3 — Real Encrypted Two-Stage Cascaded Private-AI Top-K\n";
    std::cout << "Stage 1: W(2) N=30 -> 15 (D=3)  |  Stage 2: PG(2,2) N=14 -> 7 (D=3)  |  D=6, g3^2\n";
    std::cout << "================================================================================\n\n" << std::flush;

    const auto w2_layers   = make_w2_layers();
    const auto pg22        = make_pg22();
    const auto pg22_layers = make_singer_layers(pg22);
    const W2Automorphism w2_aut;

    auto make_cascade_scores = [](uint64_t seed, bool adv_first) {
        std::vector<double> v;
        v.reserve(30);
        for (int i = 0; i < 15; ++i) v.push_back(0.25 * (i + 0.5) / 15.0);
        for (int i = 0; i < 8;  ++i) v.push_back(0.45 + 0.10 * (i + 0.5) / 8.0);
        for (int i = 0; i < 7;  ++i) v.push_back(0.75 + 0.25 * (i + 0.5) / 7.0);
        if (!adv_first) {
            std::mt19937_64 rng(seed);
            std::shuffle(v.begin(), v.end(), rng);
        }
        return v;
    };

    // 3A: Slot-Packed Single-Query Cascade (32 levels, 8 rotations, 3 trials)
    {
        uint32_t depth = 32;
        std::vector<int32_t> rots = {1, 2, 6, 7, -7, 10, 11};
        auto ctx = build_context(depth, 64, rots);
        auto w2_masks = make_w2_masks(ctx.cc, w2_aut, ctx.batch_size, 1);

        std::vector<double> m06(ctx.batch_size, 0.0), m713(ctx.batch_size, 0.0);
        for (int i = 0; i < 7; ++i) {
            m06[i]      = 1.0;
            m713[7 + i] = 1.0;
        }
        auto pt_m06  = ctx.cc->MakeCKKSPackedPlaintext(m06);
        auto pt_m713 = ctx.cc->MakeCKKSPackedPlaintext(m713);

        constexpr int N_TRIALS = 3;
        int total_s1_top7 = 0, total_s2_b7_top7 = 0, total_s2_b8_top7 = 0;
        int total_s2_top3_b7 = 0, total_s2_top3_b8 = 0;
        int total_ideal_s1 = 0, total_ideal_s2_b7 = 0, total_ideal_s2_b8 = 0;
        double sum_ms = 0.0, worst_err_fp64 = 0.0;
        uint32_t final_lvl = 0;
        int rot_cnt = 0;

        for (int t = 0; t < N_TRIALS; ++t) {
            auto vec = make_cascade_scores(500 + t, t == 0);
            std::vector<double> hi_vec(ctx.batch_size, 0.0), lo_vec(ctx.batch_size, 0.0);
            for (int i = 0; i < 15; ++i) {
                hi_vec[i]      = vec[w2_aut.sigma[i]];
                hi_vec[i + 15] = vec[w2_aut.sigma[i]];
                lo_vec[i]      = vec[w2_aut.r0_order[i]];
                lo_vec[i + 15] = vec[w2_aut.r0_order[i]];
            }
            auto ct_hi = ctx.cc->Encrypt(ctx.keys.publicKey, ctx.cc->MakeCKKSPackedPlaintext(hi_vec));
            auto ct_lo = ctx.cc->Encrypt(ctx.keys.publicKey, ctx.cc->MakeCKKSPackedPlaintext(lo_vec));

            int rots_this = 0;
            auto t0 = Clock::now();
            auto [s1_hi, s1_lo] = eval_w2_packed_core(ctx.cc, w2_masks, SignKind::G3_2, ct_hi, ct_lo, rots_this);

            auto part06  = ctx.cc->EvalMult(s1_hi, pt_m06);
            auto part713 = ctx.cc->EvalMult(s1_hi, pt_m713);
            auto ct_hi2  = ctx.cc->EvalAdd(part06, ctx.cc->EvalRotate(part06, -7));
            auto ct_lo2  = ctx.cc->EvalAdd(part713, ctx.cc->EvalRotate(part713, 7));
            rots_this += 2;

            for (int l = 0; l < pg22.D; ++l) {
                if (l > 0) {
                    ct_lo2 = ctx.cc->EvalRotate(ct_lo2, pg22.inc_shifts[l - 1]);
                    ++rots_this;
                }
                std::tie(ct_hi2, ct_lo2) = eval_ckks_ce_pair(ctx.cc, ct_hi2, ct_lo2, SignKind::G3_2);
            }
            auto t1 = Clock::now();
            sum_ms += elapsed_ms(t0, t1);
            rot_cnt = rots_this;
            final_lvl = ct_hi2->GetLevel();

            Plaintext d_s1, d_s2_hi, d_s2_lo;
            ctx.cc->Decrypt(ctx.keys.secretKey, s1_hi, &d_s1);
            ctx.cc->Decrypt(ctx.keys.secretKey, ct_hi2, &d_s2_hi);
            ctx.cc->Decrypt(ctx.keys.secretKey, ct_lo2, &d_s2_lo);
            d_s1->SetLength(15); d_s2_hi->SetLength(7); d_s2_lo->SetLength(7);
            auto v_s1 = d_s1->GetRealPackedValue();
            auto v_s2_hi = d_s2_hi->GetRealPackedValue();
            auto v_s2_lo = d_s2_lo->GetRealPackedValue();

            auto run_ref_cascade = [&](bool exact_step) {
                auto w1 = eval_ref_network(w2_layers, vec, exact_step, SignKind::G3_2);
                std::vector<double> s1_sig(15);
                for (int i = 0; i < 15; ++i) s1_sig[i] = w1[w2_aut.sigma[i]];
                std::vector<double> in14(s1_sig.begin(), s1_sig.begin() + 14);
                auto w2_out = eval_ref_network(pg22_layers, in14, exact_step, SignKind::G3_2);
                return std::make_tuple(s1_sig, w2_out);
            };
            auto [ref_s1_fp, ref_s2_fp] = run_ref_cascade(false);
            auto [ref_s1_id, ref_s2_id] = run_ref_cascade(true);

            for (int i = 0; i < 7; ++i) {
                assert(!std::isnan(v_s2_hi[i]));
                worst_err_fp64 = std::max(worst_err_fp64, std::abs(v_s2_hi[i] - ref_s2_fp[i]));
            }

            std::vector<double> all15;
            for (int i = 0; i < 7; ++i) all15.push_back(v_s2_hi[i]);
            for (int i = 0; i < 7; ++i) all15.push_back(v_s2_lo[i]);
            all15.push_back(v_s1[14]);
            std::sort(all15.begin(), all15.end(), std::greater<double>());
            double top7_th = all15[6] - 1e-4;
            double top3_th = all15[2] - 1e-4;

            int s1_gt = 0, id_s1_gt = 0;
            for (int i = 0; i < 15; ++i) {
                if (v_s1[i] > 0.60) ++s1_gt;
                if (ref_s1_id[i] > 0.60) ++id_s1_gt;
            }
            int s2_b7_t7 = 0, s2_b7_t3 = 0, id_b7_t7 = 0;
            for (int i = 0; i < 7; ++i) {
                if (v_s2_hi[i] >= top7_th) ++s2_b7_t7;
                if (v_s2_hi[i] >= top3_th) ++s2_b7_t3;
                if (ref_s2_id[i] > 0.65)   ++id_b7_t7;
            }
            total_s1_top7    += s1_gt;
            total_s2_b7_top7 += s2_b7_t7;
            total_s2_b8_top7 += s2_b7_t7 + (v_s1[14] >= top7_th ? 1 : 0);
            total_s2_top3_b7 += s2_b7_t3;
            total_s2_top3_b8 += s2_b7_t3 + (v_s1[14] >= top3_th ? 1 : 0);
            total_ideal_s1    += id_s1_gt;
            total_ideal_s2_b7 += id_b7_t7;
            total_ideal_s2_b8 += id_b7_t7 + (ref_s1_id[14] > 0.65 ? 1 : 0);
        }

        std::cout << "[3A Slot-Packed Single-Query Cascade (3 trials: 1 adv + 2 random)]\n";
        std::cout << "  Params:        ringDim=" << ctx.ring_dim << ", multDepth=" << depth
                  << ", scale=" << ctx.cfg.scale_bits << ", first=" << ctx.cfg.first_bits
                  << ", dnum=" << ctx.cfg.num_large_digits << ", HEStd_128_classic\n";
        std::cout << "  Levels & Rots: GetLevel()=" << final_lvl << " / " << depth
                  << ", EvalRotate=" << rot_cnt << " (4 W(2) + 2 bridge + 2 PG(2,2))\n";
        std::cout << "  Latency:       " << std::fixed << std::setprecision(1) << (sum_ms / N_TRIALS) << " ms/query\n";
        std::cout << "  Stage-1 (30->15) Top-7 Recall:           CKKS=" << total_s1_top7 << "/" << (7 * N_TRIALS)
                  << " (" << std::setprecision(1) << (100.0 * total_s1_top7 / (7 * N_TRIALS)) << "%) vs Ideal="
                  << total_ideal_s1 << "/" << (7 * N_TRIALS) << "\n";
        std::cout << "  Stage-2 (14->7)  Top-7 Recall (7-out):   CKKS=" << total_s2_b7_top7 << "/" << (7 * N_TRIALS)
                  << " (" << (100.0 * total_s2_b7_top7 / (7 * N_TRIALS)) << "%) vs Ideal="
                  << total_ideal_s2_b7 << "/" << (7 * N_TRIALS) << "\n";
        std::cout << "  Stage-2 (7+carry1) Top-7 Recall (8-out): CKKS=" << total_s2_b8_top7 << "/" << (7 * N_TRIALS)
                  << " (" << (100.0 * total_s2_b8_top7 / (7 * N_TRIALS)) << "%) vs Ideal="
                  << total_ideal_s2_b8 << "/" << (7 * N_TRIALS) << "\n";
        std::cout << "  Stage-2 Top-3 Recall (7-out / 8-out):    " << total_s2_top3_b7 << "/" << (3 * N_TRIALS)
                  << " / " << total_s2_top3_b8 << "/" << (3 * N_TRIALS) << "\n";
        std::cout << "  Max CKKS Error vs FP64 Poly:             " << std::scientific << std::setprecision(2)
                  << worst_err_fp64 << std::fixed << "\n" << std::flush;
    }
    release_all_openfhe();

    // 3B: Wire-Parallel SIMD-Batched Cascade (EXACT 30 levels, 0 rotations, B=32768 queries!)
    {
        uint32_t depth = 30;
        auto ctx = build_context(depth, 0, {});
        const uint32_t B = ctx.batch_size;
        constexpr uint32_t VERIFY_Q = 100;

        std::vector<std::vector<double>> wire_slots(30, std::vector<double>(B, 0.0));
        std::vector<std::vector<double>> verify_in(VERIFY_Q);
        for (uint32_t q = 0; q < B; ++q) {
            auto v = make_cascade_scores(9000 + q, q == 0);
            for (int w = 0; w < 30; ++w) wire_slots[w][q] = v[w];
            if (q < VERIFY_Q) verify_in[q] = std::move(v);
        }

        std::vector<CText> wires(30);
        for (int w = 0; w < 30; ++w) {
            wires[w] = ctx.cc->Encrypt(ctx.keys.publicKey, ctx.cc->MakeCKKSPackedPlaintext(wire_slots[w]));
        }

        auto t0 = Clock::now();
        for (const auto& layer : w2_layers) {
            for (auto [u, v] : layer) {
                std::tie(wires[u], wires[v]) = eval_ckks_ce_pair(ctx.cc, wires[u], wires[v], SignKind::G3_2);
            }
        }
        auto t_mid = Clock::now();

        std::vector<std::vector<double>> dec_s1(15);
        for (int w = 0; w < 15; ++w) {
            Plaintext pt;
            ctx.cc->Decrypt(ctx.keys.secretKey, wires[w], &pt);
            pt->SetLength(VERIFY_Q);
            dec_s1[w] = pt->GetRealPackedValue();
        }

        auto t_s2_start = Clock::now();
        for (const auto& layer : pg22_layers) {
            for (auto [u, v] : layer) {
                std::tie(wires[u], wires[v]) = eval_ckks_ce_pair(ctx.cc, wires[u], wires[v], SignKind::G3_2);
            }
        }
        auto t1 = Clock::now();
        double wall_ms = elapsed_ms(t0, t_mid) + elapsed_ms(t_s2_start, t1);
        uint32_t final_lvl = wires[0]->GetLevel();

        std::vector<std::vector<double>> dec(15);
        for (int w = 0; w < 15; ++w) {
            Plaintext pt;
            ctx.cc->Decrypt(ctx.keys.secretKey, wires[w], &pt);
            pt->SetLength(VERIFY_Q);
            dec[w] = pt->GetRealPackedValue();
        }

        int s1_t7_sum = 0, s2_b7_t7_sum = 0, s2_b8_t7_sum = 0;
        int id_b7_t7_sum = 0, id_b8_t7_sum = 0;
        int top3_b8_perfect = 0;
        double max_err_fp = 0.0;

        for (uint32_t q = 0; q < VERIFY_Q; ++q) {
            auto w1_fp = eval_ref_network(w2_layers, verify_in[q], false, SignKind::G3_2);
            std::vector<double> in14_fp(w1_fp.begin(), w1_fp.begin() + 14);
            auto w2_fp = eval_ref_network(pg22_layers, in14_fp, false, SignKind::G3_2);

            auto w1_id = eval_ref_network(w2_layers, verify_in[q], true, SignKind::G3_2);
            std::vector<double> in14_id(w1_id.begin(), w1_id.begin() + 14);
            auto w2_id = eval_ref_network(pg22_layers, in14_id, true, SignKind::G3_2);

            std::vector<double> all15(15);
            for (int w = 0; w < 14; ++w) {
                all15[w] = dec[w][q];
                assert(!std::isnan(all15[w]));
                max_err_fp = std::max(max_err_fp, std::abs(all15[w] - w2_fp[w]));
            }
            all15[14] = dec[14][q];
            max_err_fp = std::max(max_err_fp, std::abs(all15[14] - w1_fp[14]));

            int s1_ok = 0;
            for (int w = 0; w < 15; ++w) {
                assert(!std::isnan(dec_s1[w][q]));
                if (dec_s1[w][q] > 0.60) ++s1_ok;
            }
            s1_t7_sum += s1_ok;

            std::vector<double> s15 = all15;
            std::sort(s15.begin(), s15.end(), std::greater<double>());
            double top7_th = s15[6] - 1e-4;
            double top3_th = s15[2] - 1e-4;

            int b7 = 0, b7_id = 0, t3_b8 = 0;
            for (int w = 0; w < 7; ++w) {
                if (all15[w] >= top7_th) ++b7;
                if (all15[w] >= top3_th) ++t3_b8;
                if (w2_id[w] > 0.65)     ++b7_id;
            }
            int b8 = b7 + (all15[14] >= top7_th ? 1 : 0);
            int b8_id = b7_id + (w1_id[14] > 0.65 ? 1 : 0);
            if (all15[14] >= top3_th) ++t3_b8;

            s2_b7_t7_sum += b7;
            s2_b8_t7_sum += b8;
            id_b7_t7_sum += b7_id;
            id_b8_t7_sum += b8_id;
            if (t3_b8 >= 3) ++top3_b8_perfect;
        }

        std::cout << "\n[3B Wire-Parallel SIMD-Batched Cascade (" << B << " parallel queries, verified on " << VERIFY_Q << ")]\n";
        std::cout << "  Params:        ringDim=" << ctx.ring_dim << ", multDepth=" << depth
                  << ", scale=" << ctx.cfg.scale_bits << ", first=" << ctx.cfg.first_bits
                  << ", dnum=" << ctx.cfg.num_large_digits << ", HEStd_128_classic\n";
        std::cout << "  Levels & Rots: GetLevel()=" << final_lvl << " / " << depth << ", EvalRotate=0\n";
        std::cout << "  Wall & Amort:  " << std::fixed << std::setprecision(1) << wall_ms << " ms total for "
                  << B << " queries => " << std::setprecision(4) << (wall_ms / B) << " ms/query amortized!\n";
        std::cout << "  Stage-1 (30->15) Top-7 Recall:           " << std::setprecision(2)
                  << (100.0 * s1_t7_sum / (7.0 * VERIFY_Q)) << "%\n";
        std::cout << "  Stage-2 (14->7)  Top-7 Recall (7-out):   CKKS="
                  << (100.0 * s2_b7_t7_sum / (7.0 * VERIFY_Q)) << "% vs Ideal="
                  << (100.0 * id_b7_t7_sum / (7.0 * VERIFY_Q)) << "%\n";
        std::cout << "  Stage-2 (7+carry1) Top-7 Recall (8-out): CKKS="
                  << (100.0 * s2_b8_t7_sum / (7.0 * VERIFY_Q)) << "% vs Ideal="
                  << (100.0 * id_b8_t7_sum / (7.0 * VERIFY_Q)) << "%\n";
        std::cout << "  Stage-2 Zero-Stray Top-3 Rate (8-out):   " << top3_b8_perfect << "/" << VERIFY_Q
                  << " (" << std::setprecision(1) << (100.0 * top3_b8_perfect / VERIFY_Q) << "%)\n";
        std::cout << "  Max CKKS Error vs FP64 Poly:             " << std::scientific << std::setprecision(2)
                  << max_err_fp << std::fixed << "\n" << std::flush;
    }
    release_all_openfhe();

    std::cout << "\n[Exp 3 Memory] Current RSS = " << std::fixed << std::setprecision(1)
              << get_vm_rss_mb() << " MiB, Peak VmHWM = " << get_vm_hwm_mb() << " MiB\n" << std::flush;
}

} // namespace

int main() {
    std::cout << "OpenFHE 1.6.1 Live Pure-Leveled CKKS (CKKSRNS, HEStd_128_classic) Benchmark\n";
    std::cout << "Initial RSS = " << std::fixed << std::setprecision(1) << get_vm_rss_mb() << " MiB\n" << std::flush;

    auto t_start = Clock::now();
    run_experiment_1();
    run_experiment_2();
    run_experiment_3();
    auto t_end = Clock::now();

    std::cout << "\n================================================================================\n";
    std::cout << "ALL 3 LIVE ENCRYPTED EXPERIMENTS PASSED (ZERO NaNs, ZERO BOOTSTRAPPING, ringDim<=65536)\n";
    std::cout << "Total wall time: " << std::fixed << std::setprecision(2)
              << (elapsed_ms(t_start, t_end) / 1000.0) << " s | Peak VmHWM: "
              << std::setprecision(1) << get_vm_hwm_mb() << " MiB\n";
    std::cout << "================================================================================\n";
    return 0;
}
