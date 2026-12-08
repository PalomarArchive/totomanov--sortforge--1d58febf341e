// alphaevolve_hybrid_sorter.cpp
// Worker 1C: AlphaEvolve-Style Deterministic Parametric Hybrid Generator Search
// with 256-bit AVX2 Bit-Parallel Adversarial Evaluation, Co-Evolved Red-Team,
// and Exact CaDiCaL Tseitin SAT Verification.
//
// Compile:
//   g++ -O3 -march=native -std=c++20 -fopenmp -Wall -Wextra -o /tmp/monster_o1/alphaevolve_hybrid_sorter scripts/alphaevolve_hybrid_sorter.cpp

#include <immintrin.h>
#include <omp.h>
#include <sys/wait.h>

#include <algorithm>
#include <array>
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
#include <utility>
#include <vector>

namespace {

constexpr const char* CADICAL_BIN =
    "/home/tony/.t3/scratch/2026-12-05-deepen-look-in-my-github-1a13b52c/sortforge/third_party/cadical/build/cadical";
constexpr const char* TMP_DIR = "/tmp/monster_o1";

struct Gate {
    uint16_t i;
    uint16_t j;
};

// ============================================================================
// Baseline Exact Sorting Network Builders & Reference Formulas
// ============================================================================

// Canonical all-ascending-comparator Bitonic Sorter on [lo, lo + cnt), cnt = 2^p
// Every gate satisfies u < v. Exact size = cnt * p * (p + 1) / 4, depth = p*(p+1)/2.
void build_bitonic_block(std::vector<Gate>& g, int lo, int cnt) {
    for (int k = 2; k <= cnt; k <<= 1) {
        // First step of merging size-k block: mirror compare (i, k-1-i)
        for (int blk = 0; blk < cnt; blk += k) {
            for (int i = 0; i < k / 2; ++i) {
                g.push_back({uint16_t(lo + blk + i), uint16_t(lo + blk + k - 1 - i)});
            }
        }
        // Remaining merge steps: stride j = k/4, k/8, ..., 1
        for (int j = k >> 2; j > 0; j >>= 1) {
            for (int blk = 0; blk < cnt; blk += (j << 1)) {
                for (int i = 0; i < j; ++i) {
                    g.push_back({uint16_t(lo + blk + i), uint16_t(lo + blk + i + j)});
                }
            }
        }
    }
}

// Canonical Batcher Odd-Even Mergesort on [lo, lo + cnt), cnt = 2^p
// Every gate satisfies u < v. Exact size = cnt*(p^2 - p + 4)/4 - 1, depth = p*(p+1)/2.
void build_oddeven_block(std::vector<Gate>& g, int lo, int cnt) {
    for (int p = 1; p < cnt; p <<= 1) {
        for (int k = p; k >= 1; k >>= 1) {
            for (int j = k % p; j <= cnt - 1 - k; j += 2 * k) {
                for (int i = 0; i < std::min(k, cnt - j - k); ++i) {
                    if (((i + j) / (2 * p)) == ((i + j + k) / (2 * p))) {
                        g.push_back({uint16_t(lo + i + j), uint16_t(lo + i + j + k)});
                    }
                }
            }
        }
    }
}

int compute_depth(int N, const std::vector<Gate>& gates) {
    std::vector<int> wire_t(N, 0);
    int max_d = 0;
    for (const auto& gt : gates) {
        int t = std::max(wire_t[gt.i], wire_t[gt.j]) + 1;
        wire_t[gt.i] = t;
        wire_t[gt.j] = t;
        if (t > max_d) max_d = t;
    }
    return max_d;
}

int batcher_bitonic_size(int N) {
    int k = __builtin_ctz(N);
    return (N * k * (k + 1)) / 4;
}

int batcher_oddeven_size(int N) {
    int k = __builtin_ctz(N);
    return (N * (k * k - k + 4)) / 4 - 1;
}

int quarter_n_log2_sq(int N) {
    int k = __builtin_ctz(N);
    return (N * k * k) / 4;
}

int sortforge_periodic_record(int N) {
    switch (N) {
        case 256:  return 3639;
        case 512:  return 9327;
        case 1024: return 23093;
        case 2048: return 56139;
        case 4096: return 133581;
        default:   return batcher_oddeven_size(N);
    }
}

int next_pow2(int x) {
    int p = 1;
    while (p < x) p <<= 1;
    return p;
}

// ============================================================================
// Algebraic Tables: Quadratic Residues & PG(2, q) Singer Difference Sets
// ============================================================================

struct AlgebraicTables {
    // Indexed by exp = log2(m) for m = 2..4096 (exp = 1..12)
    std::array<std::vector<int>, 13> qr_shifts;
    std::array<std::vector<int>, 13> singer_shifts;

    static bool is_prime(int n) {
        if (n < 2) return false;
        for (int d = 2; d * d <= n; ++d)
            if (n % d == 0) return false;
        return true;
    }

    // Generate exact Singer difference set for PG(2, 2^e) using GF(2^{3e}) trace=0
    static std::vector<int> singer_pg2_pow2(int e) {
        int deg = 3 * e;
        // Primitive polynomials over GF(2) of degree 3, 6, 9, 12, 15, 18
        uint32_t prim_poly = 0;
        switch (deg) {
            case 3:  prim_poly = (1u << 3) | (1u << 1) | 1u; break;                 // x^3 + x + 1
            case 6:  prim_poly = (1u << 6) | (1u << 1) | 1u; break;                 // x^6 + x + 1
            case 9:  prim_poly = (1u << 9) | (1u << 4) | 1u; break;                 // x^9 + x^4 + 1
            case 12: prim_poly = (1u << 12) | (1u << 6) | (1u << 4) | (1u << 1) | 1u; break; // x^12+x^6+x^4+x+1
            case 15: prim_poly = (1u << 15) | (1u << 1) | 1u; break;                // x^15 + x + 1
            case 18: prim_poly = (1u << 18) | (1u << 7) | 1u; break;                // x^18 + x^7 + 1
            default: return {0, 1, 3};
        }
        int q = 1 << e;
        int v = q * q + q + 1;
        // Element alpha^k in GF(2^{3e}); a hyperplane is {k mod v : Tr_{GF(2^{3e})/GF(2^e)}(alpha^k) == 0}
        // Equivalently, using a non-zero GF(2)-linear functional on the e-dim quotient:
        // Wait: Tr_{GF(q^3)/GF(q)}(x) = x + x^q + x^{q^2}.
        // Since alpha^v is in GF(q)*, we can compute x^{q} by repeated squaring (e times) in GF(2^{3e})!
        auto mul_gf = [&](uint32_t a, uint32_t b) -> uint32_t {
            uint32_t res = 0;
            while (b) {
                if (b & 1u) res ^= a;
                a <<= 1;
                if (a & (1u << deg)) a ^= prim_poly;
                b >>= 1;
            }
            return res;
        };
        auto pow_gf = [&](uint32_t a, int pw) -> uint32_t {
            uint32_t r = 1;
            while (pw > 0) {
                if (pw & 1) r = mul_gf(r, a);
                a = mul_gf(a, a);
                pw >>= 1;
            }
            return r;
        };
        std::vector<int> ds;
        uint32_t cur = 1;
        for (int k = 0; k < v; ++k) {
            uint32_t c1 = pow_gf(cur, q);
            uint32_t c2 = pow_gf(c1, q);
            if ((cur ^ c1 ^ c2) == 0) {
                ds.push_back(k);
            }
            // cur *= x
            cur <<= 1;
            if (cur & (1u << deg)) cur ^= prim_poly;
        }
        if (ds.empty()) return {0, 1, 3};
        int shift0 = ds[0];
        for (int& d : ds) d = (d - shift0 + v) % v;
        return ds;
    }

    AlgebraicTables() {
        // Hardcoded exact odd-q Singer difference sets for intermediate sizes
        const std::vector<int> pg2_3  = {0, 1, 3, 9}; // v=13
        const std::vector<int> pg2_5  = {0, 1, 3, 8, 12, 18}; // v=31
        const std::vector<int> pg2_7  = {0, 1, 3, 13, 32, 36, 43, 52}; // v=57
        const std::vector<int> pg2_11 = {0, 1, 3, 12, 20, 34, 38, 81, 88, 94, 104, 109}; // v=133

        for (int exp = 1; exp <= 12; ++exp) {
            int m = 1 << exp;
            // Find prime p closest to m (prefer largest prime <= m, or 3 for m=2)
            int p = (m <= 2) ? 3 : m - 1;
            while (p > 3 && !is_prime(p)) --p;
            std::vector<int> seen(m, 0);
            std::vector<int> qrs;
            qrs.push_back(0);
            seen[0] = 1;
            for (int x = 1; x < p; ++x) {
                int r = (int)((1LL * x * x) % p) % m;
                if (!seen[r]) {
                    seen[r] = 1;
                    qrs.push_back(r);
                }
            }
            qr_shifts[exp] = qrs;

            // Singer difference set matched to m
            std::vector<int> ds;
            if (m <= 8)       ds = singer_pg2_pow2(1); // v=7
            else if (m == 16) ds = pg2_3;              // v=13
            else if (m == 32) ds = pg2_5;              // v=31
            else if (m == 64) ds = pg2_7;              // v=57
            else if (m == 128) ds = pg2_11;            // v=133
            else if (m == 256) ds = singer_pg2_pow2(4);// v=273
            else if (m == 512) ds = singer_pg2_pow2(4);// v=273 (scaled)
            else if (m == 1024) ds = singer_pg2_pow2(5);// v=1057
            else if (m == 2048) ds = singer_pg2_pow2(5);// v=1057
            else               ds = singer_pg2_pow2(6);// v=4161

            std::vector<int> mapped;
            for (int d : ds) mapped.push_back(d % m);
            singer_shifts[exp] = mapped;
        }
    }
};

const AlgebraicTables& get_tables() {
    static AlgebraicTables tbl;
    return tbl;
}

inline int bitrev_bits(int x, int bits) {
    int r = 0;
    for (int b = 0; b < bits; ++b) {
        r = (r << 1) | ((x >> b) & 1);
    }
    return r;
}

// ============================================================================
// Symbolic Parametric Generator Genome
// ============================================================================

enum Family : uint8_t {
    FAM_CYCLIC_AFFINE = 0,
    FAM_XOR_AFFINE    = 1,
    FAM_BITREV_SHIFT  = 2,
    FAM_QR_PALEY      = 3,
    FAM_PG2Q_SINGER   = 4,
    FAM_GQ_STRIDE     = 5,
    FAM_RAMANUJAN_LPS = 6,
    FAM_COUNT         = 7
};

const char* family_name(uint8_t f) {
    switch (f) {
        case FAM_CYCLIC_AFFINE: return "CYCLIC_AFFINE";
        case FAM_XOR_AFFINE:    return "XOR_AFFINE";
        case FAM_BITREV_SHIFT:  return "BITREV_SHIFT";
        case FAM_QR_PALEY:      return "QR_PALEY";
        case FAM_PG2Q_SINGER:   return "PG2Q_SINGER";
        case FAM_GQ_STRIDE:     return "GQ_STRIDE";
        case FAM_RAMANUJAN_LPS: return "RAMANUJAN_LPS";
        default:                return "UNKNOWN";
    }
}

enum SweepMode : uint8_t {
    SWEEP_ADJ_EVEN_ODD = 0,
    SWEEP_SHAKER_UP    = 1,
    SWEEP_SHAKER_DOWN  = 2,
    SWEEP_SHAKER_UD    = 3,
    SWEEP_HOP2         = 4,
    SWEEP_HOP3         = 5,
    SWEEP_HALVER_ONLY  = 6,
    SWEEP_COUNT        = 7
};

const char* sweep_name(uint8_t s) {
    switch (s) {
        case SWEEP_ADJ_EVEN_ODD: return "EVEN_ODD";
        case SWEEP_SHAKER_UP:    return "SHAKER_UP";
        case SWEEP_SHAKER_DOWN:  return "SHAKER_DN";
        case SWEEP_SHAKER_UD:    return "SHAKER_UD";
        case SWEEP_HOP2:         return "HOP2+ADJ";
        case SWEEP_HOP3:         return "HOP3+ADJ";
        case SWEEP_HALVER_ONLY:  return "HALVER";
        default:                 return "UNK";
    }
}

enum CleanupType : uint8_t {
    CLEANUP_NONE            = 0,
    CLEANUP_BITONIC_OVERLAP = 1,
    CLEANUP_ODDEVEN_OVERLAP = 2,
    CLEANUP_YOUNG_SHELL     = 3
};

const char* cleanup_name(uint8_t c) {
    switch (c) {
        case CLEANUP_NONE:            return "NONE";
        case CLEANUP_BITONIC_OVERLAP: return "BITONIC_2r";
        case CLEANUP_ODDEVEN_OVERLAP: return "ODDEVEN_2r";
        case CLEANUP_YOUNG_SHELL:     return "YOUNG_SHELL";
        default:                      return "UNK";
    }
}

struct LevelGene {
    uint8_t family = FAM_CYCLIC_AFFINE;
    uint8_t sweep  = SWEEP_ADJ_EVEN_ODD;
    uint8_t c_layers = 2;    // number of matching layers at this level (0..12)
    uint16_t a_param = 1;    // odd multiplier
    uint16_t b_param = 0;    // base shift
    uint16_t mask_param = 0; // XOR mask
    uint16_t step_param = 1; // per-layer shift increment
};

struct Genome {
    static constexpr int MAX_LVLS = 12; // supports up to N=4096
    int m_min_exp = 2;                  // stop at m = 2^m_min_exp (2..64)
    std::array<LevelGene, MAX_LVLS> lvls{};
    uint8_t cleanup_type = CLEANUP_ODDEVEN_OVERLAP;
    int cleanup_r_exp = 4;              // r = 2^cleanup_r_exp (4..64)
    // For YOUNG_SHELL cleanup:
    uint8_t shell_passes = 2;           // number of odd-even passes per stride (1..3)
    uint8_t shell_mode = 0;             // 0: pow2, 1: ciura-like, 2: 3-smooth Pratt-like
    int shell_max_stride = 16;          // starting stride
};

// Emit one deterministic bijective matching of size m between [baseA, baseA+m) and [baseB, baseB+m)
void emit_matching(std::vector<Gate>& g, int baseA, int baseB, int m,
                   const LevelGene& lg, int layer_idx) {
    const int exp = __builtin_ctz(m);
    const int mask_m = m - 1;
    const auto& tbl = get_tables();

    // Coprime odd multiplier
    int a = ((int(lg.a_param) + 2 * layer_idx * int(lg.step_param)) | 1) & mask_m;
    if (a == 0) a = 1;
    int b = (int(lg.b_param) + layer_idx * int(lg.step_param)) & mask_m;
    int xmask = (int(lg.mask_param) ^ (layer_idx * 0x5555)) & mask_m;

    switch (lg.family) {
        case FAM_CYCLIC_AFFINE: {
            // Mirror first layer (like bitonic) if layer_idx == 0 and a == 1? Keep pure affine:
            int mult = (int(lg.a_param) | 1) & mask_m;
            if (mult == 0) mult = 1;
            int shift = (int(lg.b_param) + layer_idx * int(lg.step_param)) & mask_m;
            for (int i = 0; i < m; ++i) {
                int j = (mult * i + shift) & mask_m;
                g.push_back({uint16_t(baseA + i), uint16_t(baseB + j)});
            }
            break;
        }
        case FAM_XOR_AFFINE: {
            int mult = (int(lg.a_param) | 1) & mask_m;
            if (mult == 0) mult = 1;
            for (int i = 0; i < m; ++i) {
                int j = (((mult * i + b) & mask_m) ^ xmask) & mask_m;
                g.push_back({uint16_t(baseA + i), uint16_t(baseB + j)});
            }
            break;
        }
        case FAM_BITREV_SHIFT: {
            for (int i = 0; i < m; ++i) {
                int j = (bitrev_bits(i, exp) + b) & mask_m;
                g.push_back({uint16_t(baseA + i), uint16_t(baseB + j)});
            }
            break;
        }
        case FAM_QR_PALEY: {
            const auto& qrs = tbl.qr_shifts[exp];
            int qshift = qrs[(int(lg.b_param) + layer_idx * std::max(1, int(lg.step_param))) % qrs.size()];
            int mult = (int(lg.a_param) | 1) & mask_m;
            if (mult == 0) mult = 1;
            for (int i = 0; i < m; ++i) {
                int j = (mult * i + qshift) & mask_m;
                g.push_back({uint16_t(baseA + i), uint16_t(baseB + j)});
            }
            break;
        }
        case FAM_PG2Q_SINGER: {
            const auto& ds = tbl.singer_shifts[exp];
            int sshift = ds[(int(lg.b_param) + layer_idx * std::max(1, int(lg.step_param))) % ds.size()];
            int mult = (int(lg.a_param) | 1) & mask_m;
            if (mult == 0) mult = 1;
            for (int i = 0; i < m; ++i) {
                int j = (mult * i + sshift) & mask_m;
                g.push_back({uint16_t(baseA + i), uint16_t(baseB + j)});
            }
            break;
        }
        case FAM_GQ_STRIDE: {
            // 2D-grid row-column transpose bijection
            int half_exp = exp / 2;
            int s1 = 1 << half_exp;
            int s2 = m >> half_exp; // s2 == s1 (even exp) or 2*s1 (odd exp)
            int s1_mask = s1 - 1;
            int aa = (int(lg.a_param) | 1) & s1_mask;
            if (aa == 0) aa = 1;
            int bb = (int(lg.mask_param) + layer_idx) & s1_mask;
            int dd = (int(lg.b_param) + layer_idx * int(lg.step_param)) & s1_mask;
            if (s1 == s2) {
                for (int i = 0; i < m; ++i) {
                    int r = i >> half_exp;
                    int c = i & s1_mask;
                    int r2 = c;
                    int c2 = (aa * r + bb * c + dd) & s1_mask;
                    int j = (r2 << half_exp) | c2;
                    g.push_back({uint16_t(baseA + i), uint16_t(baseB + j)});
                }
            } else {
                // s2 = 2 * s1
                for (int i = 0; i < m; ++i) {
                    int r = i / s2;
                    int c = i % s2;
                    int c_lo = c & s1_mask;
                    int c_hi = c >> half_exp;
                    int r2 = c_lo;
                    int c2_lo = (aa * r + bb * c_lo + dd) & s1_mask;
                    int c2_hi = c_hi ^ ((r + c_lo + layer_idx) & 1);
                    int j = r2 * s2 + (c2_hi << half_exp) + c2_lo;
                    g.push_back({uint16_t(baseA + i), uint16_t(baseB + j)});
                }
            }
            break;
        }
        case FAM_RAMANUJAN_LPS: {
            // Low-discrepancy / golden-ratio / Ramanujan-inspired coprime multipliers
            static constexpr uint32_t PRIMES[12] = {1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
            uint32_t g_k = (PRIMES[(layer_idx + lg.a_param) % 12] * 2654435761u) | 1u;
            int mult = int(g_k & mask_m);
            if (mult == 0) mult = 1;
            // Golden-ratio shift
            int shift = (int(std::llround(double(layer_idx + 1 + lg.b_param) * double(m) * 0.6180339887498949))) & mask_m;
            for (int i = 0; i < m; ++i) {
                int j = (mult * i + shift) & mask_m;
                g.push_back({uint16_t(baseA + i), uint16_t(baseB + j)});
            }
            break;
        }
        default: {
            for (int i = 0; i < m; ++i) {
                g.push_back({uint16_t(baseA + i), uint16_t(baseB + i)});
            }
            break;
        }
    }
}

// Build prefix gates for N (power of 2)
// Important: `c_layers` counts the number of region-compare layers of size <= N/2 at each level!
// So each single layer emits <= N/2 comparators.
std::vector<Gate> build_prefix(int N, const Genome& gen) {
    std::vector<Gate> g;
    int logN = __builtin_ctz(N);
    int m_min = 1 << std::clamp(gen.m_min_exp, 1, logN - 1);

    for (int lvl = 0; lvl < logN; ++lvl) {
        int m = N >> (lvl + 1);
        if (m < m_min) break;
        const auto& lg = gen.lvls[lvl];
        int c = lg.c_layers;
        if (c <= 0) continue;
        int B = N / m; // number of blocks of size m

        switch (lg.sweep) {
            case SWEEP_ADJ_EVEN_ODD: {
                // Alternate even pairs (0,1),(2,3),... and odd pairs (1,2),(3,4),...
                // Each step is 1 layer of <= N/2 comparators.
                for (int t = 0; t < c; ++t) {
                    int start = (B > 2) ? (t & 1) : 0;
                    for (int b = start; b + 1 < B; b += 2) {
                        emit_matching(g, b * m, (b + 1) * m, m, lg, t);
                    }
                }
                break;
            }
            case SWEEP_SHAKER_UP: {
                for (int t = 0; t < c; ++t) {
                    if (B == 2) {
                        emit_matching(g, 0, m, m, lg, t);
                    } else {
                        // Even then odd in upward order across layers
                        int start = t & 1;
                        for (int b = start; b + 1 < B; b += 2) {
                            emit_matching(g, b * m, (b + 1) * m, m, lg, t);
                        }
                    }
                }
                break;
            }
            case SWEEP_SHAKER_DOWN: {
                for (int t = 0; t < c; ++t) {
                    if (B == 2) {
                        emit_matching(g, 0, m, m, lg, t);
                    } else {
                        int start = (B - 2) - (t & 1);
                        for (int b = start; b >= 0; b -= 2) {
                            emit_matching(g, b * m, (b + 1) * m, m, lg, t);
                        }
                    }
                }
                break;
            }
            case SWEEP_SHAKER_UD: {
                // Sequential adjacent sweep (shaker)
                for (int t = 0; t < c; ++t) {
                    if (B == 2) {
                        emit_matching(g, 0, m, m, lg, t);
                    } else if ((t & 1) == 0) {
                        for (int b = 0; b + 1 < B; b += 2)
                            emit_matching(g, b * m, (b + 1) * m, m, lg, t);
                    } else {
                        for (int b = B - 3; b >= 1; b -= 2)
                            emit_matching(g, b * m, (b + 1) * m, m, lg, t);
                    }
                }
                break;
            }
            case SWEEP_HOP2: {
                for (int t = 0; t < c; ++t) {
                    if (B >= 4 && t == 0) {
                        // Hop-2 even phase: (0,2),(1,3),(4,6),(5,7)...
                        for (int b = 0; b + 2 < B; b += 4) {
                            emit_matching(g, b * m, (b + 2) * m, m, lg, t);
                            if (b + 3 < B)
                                emit_matching(g, (b + 1) * m, (b + 3) * m, m, lg, t);
                        }
                    } else if (B >= 6 && t == 1) {
                        // Hop-2 odd phase: (2,4),(3,5),...
                        for (int b = 2; b + 2 < B; b += 4) {
                            emit_matching(g, b * m, (b + 2) * m, m, lg, t);
                            if (b + 3 < B)
                                emit_matching(g, (b + 1) * m, (b + 3) * m, m, lg, t);
                        }
                    } else {
                        int start = (B > 2) ? (t & 1) : 0;
                        for (int b = start; b + 1 < B; b += 2) {
                            emit_matching(g, b * m, (b + 1) * m, m, lg, t);
                        }
                    }
                }
                break;
            }
            case SWEEP_HOP3: {
                for (int t = 0; t < c; ++t) {
                    if (B >= 6 && t == 0) {
                        for (int b = 0; b + 3 < B; b += 6) {
                            for (int d = 0; d < 3 && b + d + 3 < B; ++d)
                                emit_matching(g, (b + d) * m, (b + d + 3) * m, m, lg, t);
                        }
                    } else if (B >= 4 && t == 1) {
                        for (int b = 0; b + 2 < B; b += 4) {
                            emit_matching(g, b * m, (b + 2) * m, m, lg, t);
                            if (b + 3 < B)
                                emit_matching(g, (b + 1) * m, (b + 3) * m, m, lg, t);
                        }
                    } else {
                        int start = (B > 2) ? (t & 1) : 0;
                        for (int b = start; b + 1 < B; b += 2) {
                            emit_matching(g, b * m, (b + 1) * m, m, lg, t);
                        }
                    }
                }
                break;
            }
            case SWEEP_HALVER_ONLY: {
                for (int t = 0; t < c; ++t) {
                    for (int b = 0; b + 1 < B; b += 2) {
                        emit_matching(g, b * m, (b + 1) * m, m, lg, t);
                    }
                }
                break;
            }
            default: break;
        }
    }
    return g;
}

void append_cleanup(std::vector<Gate>& g, int N, const Genome& gen) {
    if (gen.cleanup_type == CLEANUP_NONE) return;
    if (gen.cleanup_type == CLEANUP_BITONIC_OVERLAP || gen.cleanup_type == CLEANUP_ODDEVEN_OVERLAP) {
        int r = 1 << std::clamp(gen.cleanup_r_exp, 1, __builtin_ctz(N) - 1);
        int w = 2 * r;
        auto sort_block = [&](int lo, int cnt) {
            if (gen.cleanup_type == CLEANUP_BITONIC_OVERLAP) build_bitonic_block(g, lo, cnt);
            else build_oddeven_block(g, lo, cnt);
        };
        // Even blocks [2kr, 2(k+1)r)
        for (int lo = 0; lo + w <= N; lo += w) {
            sort_block(lo, w);
        }
        // Odd half-shifted blocks [(2k+1)r, (2k+3)r)
        for (int lo = r; lo + w <= N; lo += w) {
            sort_block(lo, w);
        }
    } else if (gen.cleanup_type == CLEANUP_YOUNG_SHELL) {
        std::vector<int> strides;
        int smax = std::clamp(gen.shell_max_stride, 2, N / 2);
        if (gen.shell_mode == 0) {
            // Powers of 2
            for (int s = next_pow2(smax); s >= 1; s >>= 1) {
                if (s < N) strides.push_back(s);
            }
        } else if (gen.shell_mode == 1) {
            // Ciura-like / golden-ratio geometric strides
            static constexpr int CIURA[] = {701, 301, 132, 57, 23, 10, 4, 2, 1};
            for (int s : CIURA) {
                if (s <= smax && s < N) strides.push_back(s);
            }
            if (strides.empty() || strides.back() != 1) strides.push_back(1);
        } else {
            // 3-smooth Pratt numbers <= smax
            for (int p2 = 1; p2 <= smax; p2 *= 2) {
                for (int p3 = p2; p3 <= smax; p3 *= 3) {
                    if (p3 < N) strides.push_back(p3);
                }
            }
            std::sort(strides.begin(), strides.end(), std::greater<int>());
        }
        int passes = std::clamp<int>(gen.shell_passes, 1, 3);
        for (int s : strides) {
            for (int p = 0; p < passes; ++p) {
                // Zero-conflict odd-even stride-s layers:
                // Phase 0: blocks of size 2s, compare (base + r, base + r + s)
                for (int base = 0; base < N; base += 2 * s) {
                    for (int r = 0; r < s && base + r + s < N; ++r) {
                        g.push_back({uint16_t(base + r), uint16_t(base + r + s)});
                    }
                }
                // Phase 1: shifted by s
                for (int base = s; base < N; base += 2 * s) {
                    for (int r = 0; r < s && base + r + s < N; ++r) {
                        g.push_back({uint16_t(base + r), uint16_t(base + r + s)});
                    }
                }
            }
        }
    }
}

int overlap_cleanup_size(int N, int r_pow2, bool use_oddeven) {
    if (r_pow2 <= 0) return 0;
    int w = std::min(N, 2 * r_pow2);
    if (w <= 1) return 0;
    int block_sz = use_oddeven ? batcher_oddeven_size(w) : batcher_bitonic_size(w);
    int n_even = N / w;
    int n_odd  = (N >= w + r_pow2) ? (N - r_pow2) / w : 0;
    return (n_even + n_odd) * block_sz;
}

// ============================================================================
// 256-Bit AVX2 Bit-Parallel Adversarial Test Suite & Evaluator
// ============================================================================

struct alignas(32) Vec256 {
    __m256i v;
};

struct Pack256 {
    std::vector<Vec256> w;
    std::array<uint16_t, 256> zeros{}; // exact count of 0s in each of the 256 vectors

    explicit Pack256(int N = 0) : w(N, Vec256{_mm256_setzero_si256()}) {}

    void set_vector(int slot, const std::vector<uint8_t>& v) {
        int lane = slot >> 6;
        uint64_t bit = 1ULL << (slot & 63);
        int z = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            alignas(32) uint64_t tmp[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), w[i].v);
            if (v[i]) {
                tmp[lane] |= bit;
            } else {
                tmp[lane] &= ~bit;
                ++z;
            }
            w[i].v = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp));
        }
        zeros[slot] = uint16_t(z);
    }

    std::vector<uint8_t> get_vector(int slot) const {
        int lane = slot >> 6;
        uint64_t bit = 1ULL << (slot & 63);
        std::vector<uint8_t> v(w.size(), 0);
        for (size_t i = 0; i < w.size(); ++i) {
            alignas(32) uint64_t tmp[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), w[i].v);
            v[i] = (tmp[lane] & bit) ? 1 : 0;
        }
        return v;
    }
};

struct TestSuite {
    int N = 0;
    std::vector<Pack256> packs;
    int num_fixed_packs = 0; // fixed adversarial packs; remaining packs are co-evolved red-team

    int total_vectors() const { return int(packs.size()) * 256; }
};

TestSuite build_adversarial_suite(int N, int num_total_packs, int num_red_packs, uint64_t seed) {
    TestSuite ts;
    ts.N = N;
    ts.packs.resize(num_total_packs, Pack256(N));
    ts.num_fixed_packs = num_total_packs - num_red_packs;

    std::mt19937_64 rng(seed);
    int cur_vec = 0;
    const int max_fixed = ts.num_fixed_packs * 256;

    auto push_vec = [&](const std::vector<uint8_t>& v) {
        if (cur_vec >= max_fixed) return;
        ts.packs[cur_vec >> 8].set_vector(cur_vec & 255, v);
        ++cur_vec;
    };

    std::vector<uint8_t> v(N);
    int logN = __builtin_ctz(N);

    // 1. Reversed-threshold vectors (1..1 0..0) across all thresholds (sampled if N > 512)
    int step_t = std::max(1, N / 512);
    for (int t = 1; t < N && cur_vec < max_fixed; t += step_t) {
        for (int i = 0; i < N; ++i) v[i] = (i < t) ? 1 : 0;
        push_vec(v);
    }

    // 2. Dirty-band vectors (0..0 1..1 0..0 1..1) stressing block boundaries
    for (int blk : {4, 8, 16, 32, 64, 128}) {
        if (blk >= N) continue;
        for (int pos = 0; pos + 2 * blk <= N && cur_vec < max_fixed; pos += std::max(blk / 2, N / 64)) {
            for (int i = 0; i < N; ++i) {
                if (i < pos) v[i] = 0;
                else if (i < pos + blk) v[i] = 1;
                else if (i < pos + 2 * blk) v[i] = 0;
                else v[i] = 1;
            }
            push_vec(v);
        }
    }

    // 3. Strided / periodic 0-1 patterns across prime & pow2 periods and phases
    for (int p : {2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 15, 16, 17, 23, 31, 32, 33, 63, 64, 127, 128}) {
        if (p >= N) continue;
        int phases = std::min(p, 8);
        for (int ph = 0; ph < phases && cur_vec < max_fixed; ++ph) {
            for (int duty = 1; duty <= std::min(p - 1, 3); ++duty) {
                int thresh = (duty * p) / (std::min(p - 1, 3) + 1);
                if (thresh < 1) thresh = 1;
                for (int i = 0; i < N; ++i) v[i] = (((i + ph) % p) < thresh) ? 1 : 0;
                push_vec(v);
            }
        }
    }

    // 4. Bit-reversal & Gray-code threshold vectors
    for (int t = 1; t < N && cur_vec < max_fixed; t += std::max(1, N / 128)) {
        for (int i = 0; i < N; ++i) v[i] = (bitrev_bits(i, logN) < t) ? 1 : 0;
        push_vec(v);
        for (int i = 0; i < N; ++i) v[i] = ((i ^ (i >> 1)) >= t) ? 0 : 1;
        push_vec(v);
    }

    // 5. Antipodal & block-reversed vectors
    for (int k = 0; k < 256 && cur_vec < max_fixed; ++k) {
        for (int i = 0; i < N / 2; ++i) {
            uint8_t b = rng() & 1;
            v[i] = b;
            v[N - 1 - i] = b ^ 1;
        }
        push_vec(v);
    }

    // 6. Fill remaining fixed slots with balanced (k=N/2), near-balanced, and skewed random vectors
    while (cur_vec < max_fixed) {
        int mode = cur_vec % 5;
        if (mode == 0 || mode == 1) {
            // Exact k = N/2 balanced
            std::fill(v.begin(), v.begin() + N / 2, 0);
            std::fill(v.begin() + N / 2, v.end(), 1);
            std::shuffle(v.begin(), v.end(), rng);
        } else if (mode == 2) {
            // Random threshold p in [0.1, 0.9]
            uint32_t thr = 10 + (rng() % 81);
            for (int i = 0; i < N; ++i) v[i] = ((rng() % 100) < thr) ? 1 : 0;
        } else if (mode == 3) {
            // Block-permuted (hard for halvers)
            int bs = 1 << (2 + (rng() % std::max(1, logN - 3)));
            for (int i = 0; i < N; i += bs) {
                uint8_t val = rng() & 1;
                for (int j = 0; j < bs && i + j < N; ++j) v[i + j] = val;
            }
        } else {
            // Reversed-biased random (more 1s early, more 0s late)
            for (int i = 0; i < N; ++i) {
                double p1 = 0.85 - 0.70 * (double(i) / double(N - 1));
                v[i] = (std::generate_canonical<double, 24>(rng) < p1) ? 1 : 0;
            }
        }
        push_vec(v);
    }

    // Initialize red-team packs with hard reversed-biased & balanced random vectors
    for (int p = ts.num_fixed_packs; p < num_total_packs; ++p) {
        for (int s = 0; s < 256; ++s) {
            if (s < 128) {
                for (int i = 0; i < N; ++i) {
                    double p1 = 0.8 - 0.6 * (double(i) / double(N - 1));
                    v[i] = (std::generate_canonical<double, 24>(rng) < p1) ? 1 : 0;
                }
            } else {
                std::fill(v.begin(), v.begin() + N / 2, 0);
                std::fill(v.begin() + N / 2, v.end(), 1);
                std::shuffle(v.begin(), v.end(), rng);
            }
            ts.packs[p].set_vector(s, v);
        }
    }
    return ts;
}

struct EvalResult {
    int err_vecs = 0;
    int r_max = 0;
    int worst_pack = -1;
    int worst_slot = -1;
};

// Evaluate a single 256-pack through gates using AVX2; returns (unsorted_count, max_r, worst_slot)
inline void eval_pack_avx2(const Pack256& pk, const std::vector<Gate>& gates,
                           std::vector<Vec256>& buf, bool compute_rmax,
                           int& out_err, int& out_rmax, int& out_worst_slot) {
    const int N = int(pk.w.size());
    std::memcpy(buf.data(), pk.w.data(), size_t(N) * sizeof(Vec256));

    Vec256* __restrict__ w = buf.data();
    const Gate* __restrict__ gp = gates.data();
    const size_t ng = gates.size();
    for (size_t k = 0; k < ng; ++k) {
        int i = gp[k].i;
        int j = gp[k].j;
        __m256i a = w[i].v;
        __m256i b = w[j].v;
        w[i].v = _mm256_and_si256(a, b);
        w[j].v = _mm256_or_si256(a, b);
    }

    __m256i bad = _mm256_setzero_si256();
    for (int i = 0; i < N - 1; ++i) {
        bad = _mm256_or_si256(bad, _mm256_andnot_si256(w[i + 1].v, w[i].v));
    }
    alignas(32) uint64_t bad_lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(bad_lanes), bad);
    out_err = __builtin_popcountll(bad_lanes[0]) + __builtin_popcountll(bad_lanes[1]) +
              __builtin_popcountll(bad_lanes[2]) + __builtin_popcountll(bad_lanes[3]);
    out_rmax = 0;
    out_worst_slot = -1;

    if (!compute_rmax || out_err == 0) return;

    // Exact displacement radius r(v) = max(z - first_one, last_zero - z + 1)
    uint64_t seen_one[4] = {~bad_lanes[0], ~bad_lanes[1], ~bad_lanes[2], ~bad_lanes[3]};
    uint64_t seen_zero[4] = {~bad_lanes[0], ~bad_lanes[1], ~bad_lanes[2], ~bad_lanes[3]};
    uint16_t first_one[256];
    uint16_t last_zero[256];
    std::fill_n(first_one, 256, uint16_t(N));
    std::fill_n(last_zero, 256, uint16_t(0));

    // Forward scan for first 1
    for (int i = 0; i < N; ++i) {
        if ((seen_one[0] & seen_one[1] & seen_one[2] & seen_one[3]) == ~0ULL) break;
        alignas(32) uint64_t cur[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(cur), w[i].v);
        for (int l = 0; l < 4; ++l) {
            uint64_t m = cur[l] & ~seen_one[l];
            if (m) {
                seen_one[l] |= m;
                while (m) {
                    int b = __builtin_ctzll(m);
                    first_one[(l << 6) | b] = uint16_t(i);
                    m &= m - 1;
                }
            }
        }
    }
    // Backward scan for last 0
    for (int i = N - 1; i >= 0; --i) {
        if ((seen_zero[0] & seen_zero[1] & seen_zero[2] & seen_zero[3]) == ~0ULL) break;
        alignas(32) uint64_t cur[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(cur), w[i].v);
        for (int l = 0; l < 4; ++l) {
            uint64_t m = (~cur[l]) & ~seen_zero[l];
            if (m) {
                seen_zero[l] |= m;
                while (m) {
                    int b = __builtin_ctzll(m);
                    last_zero[(l << 6) | b] = uint16_t(i);
                    m &= m - 1;
                }
            }
        }
    }

    for (int l = 0; l < 4; ++l) {
        uint64_t m = bad_lanes[l];
        while (m) {
            int b = __builtin_ctzll(m);
            int slot = (l << 6) | b;
            int z = pk.zeros[slot];
            int r1 = (first_one[slot] < N) ? (z - int(first_one[slot])) : 0;
            int r2 = int(last_zero[slot]) - z + 1;
            int r = std::max(0, std::max(r1, r2));
            if (r > out_rmax) {
                out_rmax = r;
                out_worst_slot = slot;
            }
            m &= m - 1;
        }
    }
}

EvalResult eval_suite(const TestSuite& ts, const std::vector<Gate>& gates, bool compute_rmax) {
    EvalResult res;
    std::vector<Vec256> buf(ts.N);
    for (int p = 0; p < int(ts.packs.size()); ++p) {
        int err = 0, rm = 0, ws = -1;
        eval_pack_avx2(ts.packs[p], gates, buf, compute_rmax, err, rm, ws);
        res.err_vecs += err;
        if (rm > res.r_max) {
            res.r_max = rm;
            res.worst_pack = p;
            res.worst_slot = ws;
        }
    }
    return res;
}

// Single-vector exact simulation (for verifying SAT counterexamples and red-team hill-climbing)
std::pair<bool, int> eval_single_vector(int N, const std::vector<Gate>& gates, const std::vector<uint8_t>& in) {
    std::vector<uint8_t> v = in;
    int z = 0;
    for (uint8_t x : v) z += (x == 0);
    for (const auto& gt : gates) {
        uint8_t a = v[gt.i], b = v[gt.j];
        v[gt.i] = a & b;
        v[gt.j] = a | b;
    }
    bool sorted = true;
    int first_one = N, last_zero = -1;
    for (int i = 0; i < N; ++i) {
        if (v[i] == 1 && first_one == N) first_one = i;
        if (v[i] == 0) last_zero = i;
        if (i + 1 < N && v[i] == 1 && v[i + 1] == 0) sorted = false;
    }
    int r = 0;
    if (!sorted) {
        int r1 = (first_one < N) ? (z - first_one) : 0;
        int r2 = last_zero - z + 1;
        r = std::max(0, std::max(r1, r2));
    }
    return {sorted, r};
}

// ============================================================================
// Co-Evolved Adversarial Red-Team Attack (AVX2 Parallel Hill-Climbing)
// ============================================================================

// Mutates a Pack256 in-place using bit-flips, bit-swaps, and block-swaps to
// MAXIMIZE displacement radius r(v) on `target_gates`!
// Returns the worst r_max found and the number of failing vectors in the red-team pack.
std::pair<int, int> red_team_attack(TestSuite& ts, const std::vector<Gate>& target_gates,
                                    int rounds, uint64_t seed) {
    const int N = ts.N;
    if (ts.num_fixed_packs >= int(ts.packs.size())) return {0, 0};

    // Attack using the last red-team pack as working population
    int rp = int(ts.packs.size()) - 1;
    std::mt19937_64 rng(seed);

    std::vector<std::vector<uint8_t>> pop(256);
    std::vector<int> best_r(256, 0);
    for (int s = 0; s < 256; ++s) {
        pop[s] = ts.packs[rp].get_vector(s);
    }

    auto compute_all_r = [&](const Pack256& pk, std::vector<int>& out_r) {
        std::vector<Vec256> buf(N);
        std::memcpy(buf.data(), pk.w.data(), size_t(N) * sizeof(Vec256));
        Vec256* __restrict__ w = buf.data();
        for (const auto& gt : target_gates) {
            __m256i a = w[gt.i].v, b = w[gt.j].v;
            w[gt.i].v = _mm256_and_si256(a, b);
            w[gt.j].v = _mm256_or_si256(a, b);
        }
        std::fill(out_r.begin(), out_r.end(), 0);
        uint16_t first_one[256], last_zero[256];
        std::fill_n(first_one, 256, uint16_t(N));
        std::fill_n(last_zero, 256, uint16_t(0));
        uint64_t seen_one[4] = {0, 0, 0, 0};
        uint64_t seen_zero[4] = {0, 0, 0, 0};
        for (int i = 0; i < N; ++i) {
            if ((seen_one[0] & seen_one[1] & seen_one[2] & seen_one[3]) == ~0ULL) break;
            alignas(32) uint64_t cur[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(cur), w[i].v);
            for (int l = 0; l < 4; ++l) {
                uint64_t m = cur[l] & ~seen_one[l];
                if (m) {
                    seen_one[l] |= m;
                    while (m) {
                        int b = __builtin_ctzll(m);
                        first_one[(l << 6) | b] = uint16_t(i);
                        m &= m - 1;
                    }
                }
            }
        }
        for (int i = N - 1; i >= 0; --i) {
            if ((seen_zero[0] & seen_zero[1] & seen_zero[2] & seen_zero[3]) == ~0ULL) break;
            alignas(32) uint64_t cur[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(cur), w[i].v);
            for (int l = 0; l < 4; ++l) {
                uint64_t m = (~cur[l]) & ~seen_zero[l];
                if (m) {
                    seen_zero[l] |= m;
                    while (m) {
                        int b = __builtin_ctzll(m);
                        last_zero[(l << 6) | b] = uint16_t(i);
                        m &= m - 1;
                    }
                }
            }
        }
        for (int s = 0; s < 256; ++s) {
            int z = pk.zeros[s];
            if (z == 0 || z == N) { out_r[s] = 0; continue; }
            int r1 = (first_one[s] < N) ? (z - int(first_one[s])) : 0;
            int r2 = int(last_zero[s]) - z + 1;
            out_r[s] = std::max(0, std::max(r1, r2));
        }
    };

    compute_all_r(ts.packs[rp], best_r);
    Pack256 cand_pk(N);
    std::vector<std::vector<uint8_t>> cand_pop(256);
    std::vector<int> cand_r(256);

    for (int iter = 0; iter < rounds; ++iter) {
        // Find top elites to clone/mutate into weak slots
        int max_r = *std::max_element(best_r.begin(), best_r.end());
        std::vector<int> elites;
        for (int s = 0; s < 256; ++s) {
            if (best_r[s] >= std::max(1, max_r - 2)) elites.push_back(s);
        }

        for (int s = 0; s < 256; ++s) {
            if (!elites.empty() && (s % 4 == 0) && best_r[s] < max_r) {
                cand_pop[s] = pop[elites[rng() % elites.size()]];
            } else {
                cand_pop[s] = pop[s];
            }
            auto& v = cand_pop[s];
            int mut = rng() % 4;
            if (mut == 0) {
                // 1..3 bit flips
                int k = 1 + (rng() % 3);
                for (int t = 0; t < k; ++t) v[rng() % N] ^= 1;
            } else if (mut == 1) {
                // Pair bit swaps (Hamming-weight preserving!)
                int k = 1 + (rng() % 4);
                for (int t = 0; t < k; ++t) {
                    int a = rng() % N, b = rng() % N;
                    std::swap(v[a], v[b]);
                }
            } else if (mut == 2) {
                // Block swap or block reverse
                int blen = 2 + (rng() % std::max(2, N / 16));
                int a = rng() % (N - blen + 1);
                if (rng() & 1) {
                    std::reverse(v.begin() + a, v.begin() + a + blen);
                } else {
                    int b = rng() % (N - blen + 1);
                    for (int t = 0; t < blen; ++t) std::swap(v[a + t], v[b + t]);
                }
            } else {
                // Crossover with an elite
                if (!elites.empty()) {
                    const auto& e = pop[elites[rng() % elites.size()]];
                    int cut = rng() % N;
                    for (int i = cut; i < N; ++i) v[i] = e[i];
                }
                v[rng() % N] ^= 1;
            }
            cand_pk.set_vector(s, v);
        }

        compute_all_r(cand_pk, cand_r);
        for (int s = 0; s < 256; ++s) {
            if (cand_r[s] >= best_r[s]) {
                best_r[s] = cand_r[s];
                pop[s] = cand_pop[s];
            }
        }
    }

    int worst_r = 0, failing = 0;
    for (int s = 0; s < 256; ++s) {
        ts.packs[rp].set_vector(s, pop[s]);
        if (best_r[s] > worst_r) worst_r = best_r[s];
        if (best_r[s] > 0) ++failing;
    }
    return {worst_r, failing};
}

// ============================================================================
// Exact Tseitin CNF Encoder + CaDiCaL SAT Verification
// ============================================================================

enum class SatStatus { UNSAT, SAT, TIMEOUT, ERROR };

struct SatResult {
    SatStatus status = SatStatus::ERROR;
    double seconds = 0.0;
    int num_vars = 0;
    int num_clauses = 0;
    std::vector<uint8_t> counterexample; // populated if SAT
};

SatResult verify_network_sat(int N, const std::vector<Gate>& gates, int timeout_sec, const std::string& tag) {
    SatResult res;
    std::string cnf_path = std::string(TMP_DIR) + "/net_" + tag + ".cnf";
    std::string out_path = std::string(TMP_DIR) + "/net_" + tag + ".out";

    int num_gates = int(gates.size());
    int num_vars = N + 2 * num_gates + (N - 1);
    int num_clauses = 6 * num_gates + 2 * (N - 1) + 1;
    res.num_vars = num_vars;
    res.num_clauses = num_clauses;

    {
        std::ofstream ofs(cnf_path);
        if (!ofs) {
            res.status = SatStatus::ERROR;
            return res;
        }
        ofs << "p cnf " << num_vars << " " << num_clauses << "\n";
        std::vector<int> cur(N);
        for (int i = 0; i < N; ++i) cur[i] = i + 1;
        int next_var = N;

        for (const auto& gt : gates) {
            int a = cur[gt.i];
            int b = cur[gt.j];
            int lo = ++next_var; // a & b
            int hi = ++next_var; // a | b
            // lo <-> (a & b)
            ofs << -lo << " " << a << " 0\n";
            ofs << -lo << " " << b << " 0\n";
            ofs << lo << " " << -a << " " << -b << " 0\n";
            // hi <-> (a | b)
            ofs << -a << " " << hi << " 0\n";
            ofs << -b << " " << hi << " 0\n";
            ofs << -hi << " " << a << " " << b << " 0\n";
            cur[gt.i] = lo;
            cur[gt.j] = hi;
        }

        // Inversion detectors inv_i -> (cur[i] & ~cur[i+1])
        int first_inv = next_var + 1;
        for (int i = 0; i < N - 1; ++i) {
            int inv = ++next_var;
            ofs << -inv << " " << cur[i] << " 0\n";
            ofs << -inv << " " << -cur[i + 1] << " 0\n";
        }
        // At least one inversion
        for (int i = 0; i < N - 1; ++i) {
            ofs << (first_inv + i) << " ";
        }
        ofs << "0\n";
    }

    auto t0 = std::chrono::steady_clock::now();
    std::string cmd = "timeout " + std::to_string(timeout_sec) + " " +
                      std::string(CADICAL_BIN) + " --modelalllits=true -q " + cnf_path + " > " + out_path + " 2>/dev/null";
    int rc = std::system(cmd.c_str());
    auto t1 = std::chrono::steady_clock::now();
    res.seconds = std::chrono::duration<double>(t1 - t0).count();

    int code = WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
    if (code == 20) {
        res.status = SatStatus::UNSAT;
    } else if (code == 10) {
        res.status = SatStatus::SAT;
        res.counterexample.assign(N, 0);
        std::ifstream ifs(out_path);
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.size() >= 2 && line[0] == 'v' && line[1] == ' ') {
                std::istringstream iss(line.substr(2));
                int lit;
                while (iss >> lit) {
                    if (lit == 0) break;
                    int v = std::abs(lit);
                    if (v >= 1 && v <= N) {
                        res.counterexample[v - 1] = (lit > 0) ? 1 : 0;
                    }
                }
            }
        }
    } else if (code == 124 || code == 0) {
        res.status = SatStatus::TIMEOUT;
    } else {
        res.status = SatStatus::ERROR;
    }
    return res;
}

// ============================================================================
// AlphaEvolve Evolutionary Search Engine
// ============================================================================

struct Individual {
    Genome gen;
    int L_prefix = 0;
    int L_total = 0;
    int depth = 0;
    int err_vecs = 0;
    int r_max_prefix = 0;
    double fitness = 1e18;
};

Genome make_uniform_genome(int N, uint8_t fam, uint8_t sweep, int c_layers,
                           int m_min_exp, uint8_t cleanup, int r_exp, std::mt19937_64& rng) {
    Genome g;
    g.m_min_exp = m_min_exp;
    g.cleanup_type = cleanup;
    g.cleanup_r_exp = r_exp;
    g.shell_passes = 2;
    g.shell_mode = 1;
    g.shell_max_stride = 1 << std::clamp(r_exp, 2, 6);
    int logN = __builtin_ctz(N);
    for (int lvl = 0; lvl < logN; ++lvl) {
        auto& lg = g.lvls[lvl];
        lg.family = fam;
        lg.sweep = sweep;
        lg.c_layers = uint8_t(c_layers);
        lg.a_param = uint16_t(((rng() % 32) * 2) + 1);
        lg.b_param = uint16_t(rng() % 64);
        lg.mask_param = uint16_t(rng() % 64);
        lg.step_param = uint16_t(1 + (rng() % 15));
    }
    return g;
}

Genome mutate_genome(const Genome& parent, int N, std::mt19937_64& rng) {
    Genome g = parent;
    int logN = __builtin_ctz(N);
    int n_muts = 1 + (rng() % 3);
    for (int m = 0; m < n_muts; ++m) {
        int kind = rng() % 10;
        int lvl = rng() % logN;
        auto& lg = g.lvls[lvl];
        if (kind == 0) {
            lg.family = uint8_t(rng() % FAM_COUNT);
        } else if (kind == 1) {
            lg.sweep = uint8_t(rng() % SWEEP_COUNT);
        } else if (kind == 2 || kind == 3) {
            int delta = (rng() & 1) ? 1 : -1;
            int nc = std::clamp<int>(int(lg.c_layers) + delta, 0, 10);
            lg.c_layers = uint8_t(nc);
        } else if (kind == 4) {
            lg.a_param = uint16_t(((rng() % 64) * 2) + 1);
        } else if (kind == 5) {
            lg.b_param = uint16_t(rng() % std::max(2, N >> (lvl + 1)));
            lg.step_param = uint16_t(1 + (rng() % 31));
        } else if (kind == 6) {
            lg.mask_param = uint16_t(rng() % std::max(2, N >> (lvl + 1)));
        } else if (kind == 7) {
            g.m_min_exp = std::clamp(g.m_min_exp + ((rng() & 1) ? 1 : -1), 1, std::min(6, logN - 2));
        } else if (kind == 8) {
            // Mutate cleanup type or radius
            if (rng() & 1) {
                int choices[3] = {CLEANUP_BITONIC_OVERLAP, CLEANUP_ODDEVEN_OVERLAP, CLEANUP_YOUNG_SHELL};
                g.cleanup_type = uint8_t(choices[rng() % 3]);
            } else {
                g.cleanup_r_exp = std::clamp(g.cleanup_r_exp + ((rng() & 1) ? 1 : -1), 2, std::min(6, logN - 2));
            }
        } else {
            // Shell cleanup params or global c shift
            if (g.cleanup_type == CLEANUP_YOUNG_SHELL && (rng() & 1)) {
                g.shell_passes = uint8_t(1 + (rng() % 3));
                g.shell_mode = uint8_t(rng() % 3);
                g.shell_max_stride = 1 << (2 + (rng() % 5));
            } else {
                int delta = (rng() & 1) ? 1 : -1;
                for (int l = 0; l < logN; ++l) {
                    if (rng() & 1)
                        g.lvls[l].c_layers = uint8_t(std::clamp<int>(int(g.lvls[l].c_layers) + delta, 0, 10));
                }
            }
        }
    }
    return g;
}

Genome crossover_genome(const Genome& a, const Genome& b, int N, std::mt19937_64& rng) {
    Genome g = a;
    int logN = __builtin_ctz(N);
    for (int l = 0; l < logN; ++l) {
        if (rng() & 1) g.lvls[l] = b.lvls[l];
    }
    if (rng() & 1) g.m_min_exp = b.m_min_exp;
    if (rng() & 1) {
        g.cleanup_type = b.cleanup_type;
        g.cleanup_r_exp = b.cleanup_r_exp;
        g.shell_passes = b.shell_passes;
        g.shell_mode = b.shell_mode;
        g.shell_max_stride = b.shell_max_stride;
    }
    return g;
}

Individual evaluate_individual(int N, const Genome& gen, const TestSuite& ts, bool measure_prefix_r) {
    Individual ind;
    ind.gen = gen;
    auto prefix = build_prefix(N, gen);
    ind.L_prefix = int(prefix.size());

    if (measure_prefix_r) {
        auto pres = eval_suite(ts, prefix, true);
        ind.r_max_prefix = pres.r_max;
    }

    std::vector<Gate> full = prefix;
    append_cleanup(full, N, gen);
    ind.L_total = int(full.size());
    ind.depth = compute_depth(N, full);

    auto fres = eval_suite(ts, full, false);
    ind.err_vecs = fres.err_vecs;

    // Fitness: strictly prioritize 0 errors, then minimize L_total (+ tiny depth tie-breaker)
    if (ind.err_vecs == 0) {
        ind.fitness = double(ind.L_total) + 0.01 * double(ind.depth);
    } else {
        ind.fitness = 1e7 + double(ind.err_vecs) * 1e4 + double(ind.L_total);
    }
    return ind;
}

std::string summarize_genome(int N, const Genome& g) {
    int logN = __builtin_ctz(N);
    int m_min = 1 << std::clamp(g.m_min_exp, 1, logN - 1);
    std::ostringstream oss;
    oss << "m_min=" << m_min << " cleanup=" << cleanup_name(g.cleanup_type);
    if (g.cleanup_type == CLEANUP_BITONIC_OVERLAP || g.cleanup_type == CLEANUP_ODDEVEN_OVERLAP) {
        oss << "(r=" << (1 << g.cleanup_r_exp) << ")";
    } else if (g.cleanup_type == CLEANUP_YOUNG_SHELL) {
        oss << "(mode=" << int(g.shell_mode) << ",smax=" << g.shell_max_stride << ",p=" << int(g.shell_passes) << ")";
    }
    oss << " lvls=[";
    bool first = true;
    for (int l = 0; l < logN; ++l) {
        int m = N >> (l + 1);
        if (m < m_min) break;
        if (!first) oss << " ";
        first = false;
        oss << m << ":" << family_name(g.lvls[l].family)[0] << family_name(g.lvls[l].family)[1]
            << "/" << sweep_name(g.lvls[l].sweep)[0] << "x" << int(g.lvls[l].c_layers);
    }
    oss << "]";
    return oss.str();
}

// ============================================================================
// Experiment 1: Empirical (c, r) Displacement-Radius vs Layers-per-Level Curves
// ============================================================================

void run_experiment_1() {
    std::cout << "\n================================================================================\n";
    std::cout << "EXPERIMENT 1: Empirical (c, r) Displacement-Radius vs Layers-per-Level Curves\n";
    std::cout << "================================================================================\n";
    std::cout << "Prefix: top-down m = N/2 .. m_min=4, c layers (<= N/2 comps/layer) per level.\n";
    std::cout << "Adversarial r_max measured over fixed hard 0-1 suite + co-evolved red-team attack.\n";
    std::cout << "Lean-4 crossover: c_crit = 0.5 * (log2(N) + log2(r_pow2)) vs c.\n\n";

    const int Ns[] = {256, 512, 1024, 2048, 4096};
    const int Cs[] = {1, 2, 3, 4, 5, 6, 8};
    const uint8_t Fams[] = {FAM_CYCLIC_AFFINE, FAM_QR_PALEY, FAM_PG2Q_SINGER, FAM_XOR_AFFINE,
                            FAM_BITREV_SHIFT, FAM_GQ_STRIDE, FAM_RAMANUJAN_LPS};

    for (int N : Ns) {
        int logN = __builtin_ctz(N);
        int b_bit = batcher_bitonic_size(N);
        int b_oe  = batcher_oddeven_size(N);
        int q_nlog2 = quarter_n_log2_sq(N);
        int sf_rec = sortforge_periodic_record(N);

        int n_packs = (N <= 1024) ? 24 : 12; // 6144 or 3072 vectors (+ red team)
        auto ts_base = build_adversarial_suite(N, n_packs, 2, 1337ULL + N);

        std::cout << "--- N = " << N << " (log2 N = " << logN
                  << ") | Batcher-Bitonic=" << b_bit
                  << " | Batcher-OE=" << b_oe
                  << " | 0.25*N*lg^2=" << q_nlog2
                  << " | sortforge-periodic=" << sf_rec << " ---\n";
        std::cout << std::left
                  << std::setw(15) << "Family"
                  << std::setw(4)  << "c"
                  << std::setw(8)  << "L_pref"
                  << std::setw(7)  << "r_max"
                  << std::setw(7)  << "r_2"
                  << std::setw(7)  << "c_crit"
                  << std::setw(9)  << "L_tot_BT"
                  << std::setw(9)  << "L_tot_OE"
                  << std::setw(9)  << "vs_BOE%"
                  << std::setw(9)  << "vs_SF%"
                  << "\n";

        // For each c, test all 7 families in parallel and print key families + best
        for (int c : Cs) {
            struct Row {
                uint8_t fam;
                int L_pref;
                int r_max;
                int r_pow2;
                double c_crit;
                int L_tot_bt;
                int L_tot_oe;
            };
            std::vector<Row> rows(7);

            #pragma omp parallel for schedule(dynamic)
            for (int fi = 0; fi < 7; ++fi) {
                uint8_t fam = Fams[fi];
                std::mt19937_64 rng(424242ULL + N * 100 + c * 10 + fi);
                // Pick best of 3 random algebraic seeds for this (N, fam, c)
                int best_r = N;
                int best_Lp = 0;
                std::vector<Gate> best_gates;
                for (int trial = 0; trial < 3; ++trial) {
                    Genome g = make_uniform_genome(N, fam, SWEEP_ADJ_EVEN_ODD, c, 2, CLEANUP_NONE, 2, rng);
                    // Ensure good default shifts on trial 0
                    if (trial == 0) {
                        for (int l = 0; l < logN; ++l) {
                            g.lvls[l].a_param = (fam == FAM_CYCLIC_AFFINE) ? 3 : 1;
                            g.lvls[l].b_param = 0;
                            g.lvls[l].step_param = 1;
                            g.lvls[l].mask_param = (1 << std::max(0, (logN - l - 2))) | 1;
                        }
                    }
                    auto pref = build_prefix(N, g);
                    auto er = eval_suite(ts_base, pref, true);
                    if (er.r_max < best_r) {
                        best_r = er.r_max;
                        best_Lp = int(pref.size());
                        best_gates = std::move(pref);
                    }
                }
                // Run focused co-evolved red-team attack on the best prefix to expose true worst r_max!
                TestSuite ts_local = ts_base;
                int red_rounds = (N <= 1024) ? 25 : 10;
                auto [red_r, red_fail] = red_team_attack(ts_local, best_gates, red_rounds, 9999ULL + N + c * 7 + fi);
                (void)red_fail;
                int r_max = std::max(best_r, red_r);
                int r_pow2 = (r_max == 0) ? 0 : next_pow2(std::max(2, r_max));
                double c_crit = (r_pow2 > 0) ? 0.5 * (double(logN) + std::log2(double(r_pow2))) : 0.5 * double(logN);
                int l_bt = best_Lp + overlap_cleanup_size(N, r_pow2, false);
                int l_oe = best_Lp + overlap_cleanup_size(N, r_pow2, true);
                rows[fi] = {fam, best_Lp, r_max, r_pow2, c_crit, l_bt, l_oe};
            }

            // Print 4 representative families: CYCLIC_AFFINE, QR_PALEY, PG2Q_SINGER, XOR_AFFINE, plus BEST of all 7
            int best_idx = 0;
            for (int fi = 1; fi < 7; ++fi) {
                if (rows[fi].L_tot_oe < rows[best_idx].L_tot_oe) best_idx = fi;
            }
            for (int fi : {0, 1, 2, 3, 4, 5, 6}) {
                // To keep table scannable, print CYCLIC, QR_PALEY, PG2Q_SINGER, XOR_AFFINE, and whichever is best
                if (fi != 0 && fi != 1 && fi != 2 && fi != 3 && fi != best_idx) continue;
                const auto& r = rows[fi];
                double vs_boe = 100.0 * double(r.L_tot_oe) / double(b_oe);
                double vs_sf  = 100.0 * double(r.L_tot_oe) / double(sf_rec);
                std::string label = family_name(r.fam);
                if (fi == best_idx) label += "*";
                std::cout << std::left << std::setw(15) << label
                          << std::setw(4)  << c
                          << std::setw(8)  << r.L_pref
                          << std::setw(7)  << r.r_max
                          << std::setw(7)  << r.r_pow2
                          << std::setw(7)  << std::fixed << std::setprecision(1) << r.c_crit
                          << std::setw(9)  << r.L_tot_bt
                          << std::setw(9)  << r.L_tot_oe
                          << std::setw(9)  << std::fixed << std::setprecision(1) << vs_boe
                          << std::setw(9)  << std::fixed << std::setprecision(1) << vs_sf
                          << "\n";
            }
        }
        std::cout << "\n";
    }
}

// ============================================================================
// Experiment 2: AlphaEvolve Evolutionary Search + Exact CaDiCaL SAT Audit
// ============================================================================

struct ChampReport {
    int N = 0;
    Individual best;
    int audit_err = 0;
    int audit_total = 0;
    int red_err = 0;
    int red_rmax = 0;
    std::vector<Gate> gates;
};

ChampReport run_alphaevolve_for_N(int N, int pop_size, int gens, int train_packs, int audit_packs, uint64_t seed) {
    std::mt19937_64 rng(seed);
    int logN = __builtin_ctz(N);

    TestSuite ts_train = build_adversarial_suite(N, train_packs, 4, seed ^ 0xABCDEF123456789ULL);

    // Seed diverse initial population
    std::vector<Genome> pop_gen(pop_size);
    int idx = 0;
    for (uint8_t fam = 0; fam < FAM_COUNT && idx < pop_size; ++fam) {
        for (int c : {2, 3, 4, 5}) {
            if (idx >= pop_size) break;
            uint8_t sw = (idx % 3 == 0) ? SWEEP_ADJ_EVEN_ODD : ((idx % 3 == 1) ? SWEEP_HOP2 : SWEEP_SHAKER_UD);
            uint8_t cl = (idx % 4 == 0) ? CLEANUP_YOUNG_SHELL : ((idx % 4 == 1) ? CLEANUP_BITONIC_OVERLAP : CLEANUP_ODDEVEN_OVERLAP);
            int rexp = std::clamp(3 + (idx % 3), 2, std::min(5, logN - 2));
            pop_gen[idx++] = make_uniform_genome(N, fam, sw, c, std::max(2, rexp - 1), cl, rexp, rng);
        }
    }
    while (idx < pop_size) {
        uint8_t fam = uint8_t(rng() % FAM_COUNT);
        uint8_t sw = uint8_t(rng() % SWEEP_COUNT);
        int c = 2 + (rng() % 5);
        uint8_t cl = (rng() % 3 == 0) ? CLEANUP_YOUNG_SHELL : CLEANUP_ODDEVEN_OVERLAP;
        int rexp = std::clamp<int>(2 + (rng() % 4), 2, std::min(5, logN - 2));
        pop_gen[idx++] = make_uniform_genome(N, fam, sw, c, std::max(1, rexp - 1), cl, rexp, rng);
    }

    std::vector<Individual> pop(pop_size);
    auto eval_pop = [&]() {
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < pop_size; ++i) {
            pop[i] = evaluate_individual(N, pop_gen[i], ts_train, false);
        }
        std::sort(pop.begin(), pop.end(), [](const Individual& a, const Individual& b) {
            return a.fitness < b.fitness;
        });
    };

    eval_pop();

    for (int gen = 1; gen <= gens; ++gen) {
        // Co-evolve red-team every 5 generations against current champion!
        if (gen % 5 == 0) {
            auto champ_gates = build_prefix(N, pop[0].gen);
            append_cleanup(champ_gates, N, pop[0].gen);
            int rt_rounds = (N <= 512) ? 35 : ((N <= 1024) ? 20 : 10);
            auto [rt_r, rt_fail] = red_team_attack(ts_train, champ_gates, rt_rounds, seed + gen * 97ULL);
            if (rt_fail > 0) {
                // Re-evaluate population against the strengthened red-team suite
                eval_pop();
            }
            (void)rt_r;
        }

        // Elitism + tournament selection + mutation/crossover
        int elites = std::max(4, pop_size / 6);
        std::vector<Genome> next_gen(pop_size);
        for (int i = 0; i < elites; ++i) next_gen[i] = pop[i].gen;

        for (int i = elites; i < pop_size; ++i) {
            auto tourney = [&]() -> const Genome& {
                int a = rng() % pop_size;
                int b = rng() % pop_size;
                int c = rng() % pop_size;
                int best = std::min({a, b, c}); // sorted by fitness!
                return pop[best].gen;
            };
            if ((rng() % 100) < 35) {
                next_gen[i] = mutate_genome(crossover_genome(tourney(), tourney(), N, rng), N, rng);
            } else {
                next_gen[i] = mutate_genome(tourney(), N, rng);
            }
        }
        pop_gen = std::move(next_gen);
        eval_pop();
    }

    // Final full audit on independent large suite + intense red-team attack!
    ChampReport rep;
    rep.N = N;
    rep.best = evaluate_individual(N, pop[0].gen, ts_train, true);
    rep.gates = build_prefix(N, pop[0].gen);
    append_cleanup(rep.gates, N, pop[0].gen);

    TestSuite ts_audit = build_adversarial_suite(N, audit_packs, 4, seed ^ 0x9988776655443322ULL);
    auto ares = eval_suite(ts_audit, rep.gates, false);
    int red_rounds = (N <= 512) ? 60 : ((N <= 1024) ? 30 : 12);
    auto [red_r, red_fail] = red_team_attack(ts_audit, rep.gates, red_rounds, seed ^ 0x11223344ULL);

    rep.audit_err = ares.err_vecs;
    rep.audit_total = ts_audit.total_vectors();
    rep.red_err = red_fail;
    rep.red_rmax = red_r;
    return rep;
}

void run_sat_sanity_checks() {
    std::cout << "\n================================================================================\n";
    std::cout << "SAT ENCODER SANITY CHECKS (CaDiCaL Exact Tseitin Verifier)\n";
    std::cout << "================================================================================\n";

    // 1. Batcher Odd-Even N=64 -> MUST be UNSAT
    std::vector<Gate> b64;
    build_oddeven_block(b64, 0, 64);
    auto r1 = verify_network_sat(64, b64, 15, "sanity_b64_ok");
    std::cout << "[Sanity 1] Batcher-OE N=64 (L=" << b64.size() << ", vars=" << r1.num_vars
              << ", clauses=" << r1.num_clauses << "): "
              << (r1.status == SatStatus::UNSAT ? "UNSAT (PASS)" : "FAIL!")
              << " in " << std::fixed << std::setprecision(3) << r1.seconds << "s\n";
    if (r1.status != SatStatus::UNSAT) {
        std::cerr << "FATAL: Batcher N=64 did not return UNSAT!\n";
        std::exit(1);
    }

    // 2. Broken Batcher N=64 (drop last gate) -> MUST be SAT with verified counterexample
    std::vector<Gate> b64_bad = b64;
    b64_bad.pop_back();
    auto r2 = verify_network_sat(64, b64_bad, 15, "sanity_b64_bad");
    bool verified_ce = false;
    if (r2.status == SatStatus::SAT) {
        auto [sorted, r] = eval_single_vector(64, b64_bad, r2.counterexample);
        verified_ce = (!sorted);
        std::cout << "[Sanity 2] Broken Batcher-OE N=64 (L=" << b64_bad.size() << "): SAT in "
                  << std::fixed << std::setprecision(3) << r2.seconds
                  << "s | CE verified unsorted=" << (verified_ce ? "YES (PASS)" : "NO (FAIL)")
                  << " (r=" << r << ")\n";
    } else {
        std::cout << "[Sanity 2] Broken Batcher-OE N=64: FAIL (did not return SAT)\n";
        std::exit(1);
    }
    if (!verified_ce) {
        std::cerr << "FATAL: SAT counterexample did not fail the broken network!\n";
        std::exit(1);
    }

    // 3. Batcher Odd-Even N=128 -> MUST be UNSAT
    std::vector<Gate> b128;
    build_oddeven_block(b128, 0, 128);
    auto r3 = verify_network_sat(128, b128, 15, "sanity_b128_ok");
    std::cout << "[Sanity 3] Batcher-OE N=128 (L=" << b128.size() << ", vars=" << r3.num_vars
              << ", clauses=" << r3.num_clauses << "): "
              << (r3.status == SatStatus::UNSAT ? "UNSAT (PASS)" :
                  (r3.status == SatStatus::TIMEOUT ? "TIMEOUT" : "FAIL!"))
              << " in " << std::fixed << std::setprecision(3) << r3.seconds << "s\n";
}

void run_experiment_2() {
    std::cout << "\n================================================================================\n";
    std::cout << "EXPERIMENT 2: AlphaEvolve Evolutionary Search + Exact CaDiCaL SAT Verification\n";
    std::cout << "================================================================================\n";

    struct Config {
        int N;
        int pop;
        int gens;
        int train_packs;
        int audit_packs;
    };
    const Config cfgs[] = {
        {256,  48, 90, 48, 256}, // train = 12,288, audit = 65,536 vectors + intense red-team
        {512,  44, 70, 32, 128}, // train =  8,192, audit = 32,768 vectors + red-team
        {1024, 36, 55, 24,  64}, // train =  6,144, audit = 16,384 vectors + red-team
        {2048, 28, 35, 16,  32}, // train =  4,096, audit =  8,192 vectors + red-team
        {4096, 24, 25, 12,  16}, // train =  3,072, audit =  4,096 vectors + red-team
    };

    std::vector<ChampReport> reports;
    for (const auto& c : cfgs) {
        auto t0 = std::chrono::steady_clock::now();
        auto rep = run_alphaevolve_for_N(c.N, c.pop, c.gens, c.train_packs, c.audit_packs, 20261208ULL + c.N);
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();

        int b_oe = batcher_oddeven_size(c.N);
        int b_bt = batcher_bitonic_size(c.N);
        int sf   = sortforge_periodic_record(c.N);

        std::cout << "\n[N=" << c.N << "] (" << std::fixed << std::setprecision(1) << dt << "s) "
                  << "L_tot=" << rep.best.L_total
                  << " (pref=" << rep.best.L_prefix << ", clean=" << (rep.best.L_total - rep.best.L_prefix) << ")"
                  << " | Depth=" << rep.best.depth
                  << " | pref_r_max=" << rep.best.r_max_prefix
                  << " | AuditErr=" << rep.audit_err << "/" << rep.audit_total
                  << " | RedTeamErr=" << rep.red_err << "/256 (r=" << rep.red_rmax << ")\n";
        std::cout << "  Baselines: Batcher-Bitonic=" << b_bt
                  << " (" << std::setprecision(1) << (100.0 * rep.best.L_total / b_bt) << "%)"
                  << " | Batcher-OE=" << b_oe
                  << " (" << (100.0 * rep.best.L_total / b_oe) << "%)"
                  << " | sortforge-periodic=" << sf
                  << " (" << (100.0 * rep.best.L_total / sf) << "%)\n";
        std::cout << "  Genome: " << summarize_genome(c.N, rep.best.gen) << "\n";
        reports.push_back(std::move(rep));
    }

    // ========================================================================
    // EXACT SAT AUDIT ON N=256 CHAMPION (+ CEGAR & N=64/128 hybrid probe)
    // ========================================================================
    std::cout << "\n================================================================================\n";
    std::cout << "EXACT CaDiCaL SAT AUDIT OF ALPHAEVOLVE CHAMPIONS (100% Mathematical Honesty)\n";
    std::cout << "================================================================================\n";

    // Audit N=256 champion
    const auto& r256 = reports[0];
    std::cout << "\n[SAT Audit N=256 Champion] L=" << r256.gates.size()
              << ", Depth=" << r256.best.depth
              << ", AuditErr=" << r256.audit_err << "/" << r256.audit_total
              << ", RedTeamErr=" << r256.red_err << "/256\n";
    auto sat256 = verify_network_sat(256, r256.gates, 15, "champ_n256");
    if (sat256.status == SatStatus::UNSAT) {
        std::cout << "  => CaDiCaL RESULT: *** UNSAT *** in " << std::fixed << std::setprecision(3)
                  << sat256.seconds << "s! 100% MATHEMATICALLY PROVED SORTING NETWORK!\n";
    } else if (sat256.status == SatStatus::SAT) {
        auto [sorted, r_out] = eval_single_vector(256, r256.gates, sat256.counterexample);
        auto pref256 = build_prefix(256, r256.best.gen);
        auto [psorted, r_pref] = eval_single_vector(256, pref256, sat256.counterexample);
        int z = 0;
        for (uint8_t b : sat256.counterexample) z += (b == 0);
        std::cout << "  => CaDiCaL RESULT: *** SAT (FALSIFIED!) *** in " << std::fixed << std::setprecision(3)
                  << sat256.seconds << "s!\n";
        std::cout << "  => Exact counterexample verified unsorted=" << (!sorted ? "YES" : "NO")
                  << " | Hamming zeros z=" << z
                  << " | prefix displacement r_pref=" << r_pref
                  << " | post-cleanup r_out=" << r_out << "\n";
        std::cout << "  => Counterexample (first 64 bits): ";
        for (int i = 0; i < 64; ++i) std::cout << int(sat256.counterexample[i]);
        std::cout << "...\n";
        (void)psorted;

        // CEGAR test: what happens if we strengthen the same N=256 genome by +1 or +2 layers/level?
        std::cout << "\n[CEGAR Probe N=256] Testing strengthened variants of the N=256 champion (+1, +2, +3 layers/lvl):\n";
        for (int add_c : {1, 2, 3}) {
            Genome g2 = r256.best.gen;
            for (int l = 0; l < 8; ++l) {
                if (g2.lvls[l].c_layers > 0) g2.lvls[l].c_layers = uint8_t(g2.lvls[l].c_layers + add_c);
            }
            auto gates2 = build_prefix(256, g2);
            append_cleanup(gates2, 256, g2);
            auto [s2, r2] = eval_single_vector(256, gates2, sat256.counterexample);
            auto sat_p = verify_network_sat(256, gates2, 12, "cegar_n256_" + std::to_string(add_c));
            std::cout << "  +add_c=" << add_c << " (L=" << gates2.size() << ", D=" << compute_depth(256, gates2)
                      << ", fixes_prev_CE=" << (s2 ? "YES" : "NO") << "): ";
            if (sat_p.status == SatStatus::UNSAT) {
                std::cout << "UNSAT in " << std::setprecision(3) << sat_p.seconds << "s!\n";
            } else if (sat_p.status == SatStatus::SAT) {
                auto [s3, r3] = eval_single_vector(256, gates2, sat_p.counterexample);
                std::cout << "SAT (FALSIFIED, verified=" << (!s3 ? "YES" : "NO") << ", r_out=" << r3
                          << ") in " << std::setprecision(3) << sat_p.seconds << "s\n";
            } else {
                std::cout << "TIMEOUT (" << std::setprecision(1) << sat_p.seconds << "s)\n";
            }
        }
    } else {
        std::cout << "  => CaDiCaL RESULT: TIMEOUT after " << std::fixed << std::setprecision(1)
                  << sat256.seconds << "s (unproved — NOT claiming 100% sorter).\n";
    }

    // Also run a fast AlphaEvolve + SAT proof probe on N=64 (including a genuine UNSAT hybrid check)
    std::cout << "\n[SAT Proof Probe N=64] Running AlphaEvolve + CaDiCaL on N=64 (Batcher-OE=543, Batcher-Bitonic=672):\n";
    auto rep64 = run_alphaevolve_for_N(64, 48, 80, 48, 128, 646464ULL);
    std::cout << "  Best N=64: L=" << rep64.best.L_total << " (pref=" << rep64.best.L_prefix
              << "), Depth=" << rep64.best.depth << ", AuditErr=" << rep64.audit_err << "/" << rep64.audit_total
              << ", RedTeamErr=" << rep64.red_err << "/256\n";
    std::cout << "  Genome: " << summarize_genome(64, rep64.best.gen) << "\n";
    auto sat64 = verify_network_sat(64, rep64.gates, 15, "champ_n64");
    if (sat64.status == SatStatus::UNSAT) {
        std::cout << "  => CaDiCaL N=64: *** UNSAT (100% PROVED!) *** in " << std::setprecision(3)
                  << sat64.seconds << "s\n";
    } else if (sat64.status == SatStatus::SAT) {
        auto [s64, r64] = eval_single_vector(64, rep64.gates, sat64.counterexample);
        std::cout << "  => CaDiCaL N=64: *** SAT (FALSIFIED, verified=" << (!s64 ? "YES" : "NO")
                  << ", r_out=" << r64 << ") *** in " << std::setprecision(3) << sat64.seconds << "s\n";
        // Probe strengthened N=64 hybrid (+1, +2 layers) to find genuine UNSAT boundary!
        for (int add_c : {1, 2}) {
            Genome g64 = rep64.best.gen;
            for (int l = 0; l < 6; ++l) {
                if (g64.lvls[l].c_layers > 0) g64.lvls[l].c_layers = uint8_t(g64.lvls[l].c_layers + add_c);
            }
            auto gates64 = build_prefix(64, g64);
            append_cleanup(gates64, 64, g64);
            auto sp = verify_network_sat(64, gates64, 15, "cegar_n64_" + std::to_string(add_c));
            std::cout << "  N=64 +add_c=" << add_c << " (L=" << gates64.size() << ", D=" << compute_depth(64, gates64) << "): ";
            if (sp.status == SatStatus::UNSAT) {
                std::cout << "*** UNSAT (100% PROVED!) *** in " << std::setprecision(3) << sp.seconds << "s\n";
            } else if (sp.status == SatStatus::SAT) {
                auto [sx, rx] = eval_single_vector(64, gates64, sp.counterexample);
                std::cout << "SAT (FALSIFIED, verified=" << (!sx ? "YES" : "NO") << ", r_out=" << rx
                          << ") in " << std::setprecision(3) << sp.seconds << "s\n";
            } else {
                std::cout << "TIMEOUT (" << std::setprecision(1) << sp.seconds << "s)\n";
            }
        }
    } else {
        std::cout << "  => CaDiCaL N=64: TIMEOUT (" << sat64.seconds << "s)\n";
    }
}

} // namespace

int main() {
    auto t_start = std::chrono::steady_clock::now();
    std::cout << "AlphaEvolve-Style Deterministic Parametric Hybrid Generator Search\n";
    std::cout << "OpenMP threads: " << omp_get_max_threads() << " | AVX2 256-bit bit-parallel evaluator\n";

    run_sat_sanity_checks();
    run_experiment_1();
    run_experiment_2();

    auto t_end = std::chrono::steady_clock::now();
    double total_s = std::chrono::duration<double>(t_end - t_start).count();
    std::cout << "\nTotal runtime: " << std::fixed << std::setprecision(2) << total_s << "s\n";
    return 0;
}
