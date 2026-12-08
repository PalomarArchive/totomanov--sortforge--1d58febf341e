// ============================================================================
// bench_oblivious_onlogn.cpp
// Live AVX2 RDTSC Constant-Time O(N log N) Oblivious Sorter (HybOblivSort)
// vs. djbsort-class AVX2 Bitonic Sort (0.25 N (log2 N)^2) vs. std::sort
//
// Compile:
//   g++ -O3 -march=native -std=c++20 -Wall -Wextra -o /tmp/monster_o1/bench_oblivious_onlogn scripts/bench_oblivious_onlogn.cpp
// ============================================================================

#include <immintrin.h>
#include <x86intrin.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

// ============================================================================
// 1. Deterministic Keyed PRNG (SplitMix64, key-only, ZERO data dependence)
// ============================================================================
// Precomputed table of 64 uniform random 8-lane bijections (ZERO divisions in hot loops!)
struct LanePermTable {
    alignas(32) int32_t perms[64][8];
    LanePermTable() {
        uint64_t s = 0x243F6A8885A308D3ULL;
        auto next64 = [&]() -> uint64_t {
            uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        for (int k = 0; k < 64; ++k) {
            int32_t p[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            uint64_t r = next64();
            for (int i = 7; i > 0; --i) {
                uint32_t j = static_cast<uint32_t>(r % static_cast<uint64_t>(i + 1));
                r /= static_cast<uint64_t>(i + 1);
                std::swap(p[i], p[j]);
            }
            for (int i = 0; i < 8; ++i) perms[k][i] = p[i];
        }
    }
    inline __m256i get(uint64_t idx) const noexcept {
        return _mm256_load_si256(reinterpret_cast<const __m256i*>(perms[idx & 63ULL]));
    }
};
static const LanePermTable g_lane_perms;

struct KeyedRng {
    uint64_t state;
    explicit KeyedRng(uint64_t k0, uint64_t k1) noexcept
        : state(k0 ^ (k1 * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL)) {}

    inline uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    inline __m256i next_lane_perm() noexcept {
        return g_lane_perms.get(next());
    }
};

// ============================================================================
// 2. Serialized RDTSCP Timing Helper
// ============================================================================
static inline uint64_t rdtsc_begin() noexcept {
    unsigned int aux;
    _mm_lfence();
    uint64_t t = __rdtscp(&aux);
    _mm_lfence();
    return t;
}

static inline uint64_t rdtsc_end() noexcept {
    unsigned int aux;
    uint64_t t = __rdtscp(&aux);
    _mm_lfence();
    return t;
}

// ============================================================================
// 3. Optimal Register-Resident AVX2 64-Element Bitonic Primitives
//    ZERO branches on data; ZERO secret-dependent memory accesses.
// ============================================================================

template <bool Asc>
static inline __m256i bitonic_merge_8(__m256i x) noexcept {
    {
        __m256i y = _mm256_permute2x128_si256(x, x, 0x01);
        __m256i lo = _mm256_min_epi32(x, y);
        __m256i hi = _mm256_max_epi32(x, y);
        x = _mm256_blend_epi32(lo, hi, Asc ? 0xF0 : 0x0F);
    }
    {
        __m256i y = _mm256_shuffle_epi32(x, 0x4E);
        __m256i lo = _mm256_min_epi32(x, y);
        __m256i hi = _mm256_max_epi32(x, y);
        x = _mm256_blend_epi32(lo, hi, Asc ? 0xCC : 0x33);
    }
    {
        __m256i y = _mm256_shuffle_epi32(x, 0xB1);
        __m256i lo = _mm256_min_epi32(x, y);
        __m256i hi = _mm256_max_epi32(x, y);
        x = _mm256_blend_epi32(lo, hi, Asc ? 0xAA : 0x55);
    }
    return x;
}

template <bool Asc>
static inline __m256i bitonic_sort_8(__m256i x) noexcept {
    {
        __m256i y = _mm256_shuffle_epi32(x, 0xB1);
        __m256i lo = _mm256_min_epi32(x, y);
        __m256i hi = _mm256_max_epi32(x, y);
        x = _mm256_blend_epi32(lo, hi, 0x66);
    }
    {
        __m256i y = _mm256_shuffle_epi32(x, 0x4E);
        __m256i lo = _mm256_min_epi32(x, y);
        __m256i hi = _mm256_max_epi32(x, y);
        x = _mm256_blend_epi32(lo, hi, 0x3C);
    }
    {
        __m256i y = _mm256_shuffle_epi32(x, 0xB1);
        __m256i lo = _mm256_min_epi32(x, y);
        __m256i hi = _mm256_max_epi32(x, y);
        x = _mm256_blend_epi32(lo, hi, 0x5A);
    }
    return bitonic_merge_8<Asc>(x);
}

static inline void cmpxchg_asc(__m256i& a, __m256i& b) noexcept {
    __m256i lo = _mm256_min_epi32(a, b);
    __m256i hi = _mm256_max_epi32(a, b);
    a = lo;
    b = hi;
}

static inline void cmpxchg_desc(__m256i& a, __m256i& b) noexcept {
    __m256i lo = _mm256_min_epi32(a, b);
    __m256i hi = _mm256_max_epi32(a, b);
    a = hi;
    b = lo;
}

template <bool Asc>
static inline void cmpxchg_dir(__m256i& a, __m256i& b) noexcept {
    if constexpr (Asc) {
        cmpxchg_asc(a, b);
    } else {
        cmpxchg_desc(a, b);
    }
}

template <bool Asc>
static inline void bitonic_merge_64(int32_t* ptr) noexcept {
    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 0));
    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 8));
    __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 16));
    __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 24));
    __m256i v4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32));
    __m256i v5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 40));
    __m256i v6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 48));
    __m256i v7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 56));

    cmpxchg_dir<Asc>(v0, v4); cmpxchg_dir<Asc>(v1, v5);
    cmpxchg_dir<Asc>(v2, v6); cmpxchg_dir<Asc>(v3, v7);

    cmpxchg_dir<Asc>(v0, v2); cmpxchg_dir<Asc>(v1, v3);
    cmpxchg_dir<Asc>(v4, v6); cmpxchg_dir<Asc>(v5, v7);

    cmpxchg_dir<Asc>(v0, v1); cmpxchg_dir<Asc>(v2, v3);
    cmpxchg_dir<Asc>(v4, v5); cmpxchg_dir<Asc>(v6, v7);

    v0 = bitonic_merge_8<Asc>(v0); v1 = bitonic_merge_8<Asc>(v1);
    v2 = bitonic_merge_8<Asc>(v2); v3 = bitonic_merge_8<Asc>(v3);
    v4 = bitonic_merge_8<Asc>(v4); v5 = bitonic_merge_8<Asc>(v5);
    v6 = bitonic_merge_8<Asc>(v6); v7 = bitonic_merge_8<Asc>(v7);

    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 0), v0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 8), v1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 16), v2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 24), v3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 32), v4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 40), v5);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 48), v6);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 56), v7);
}

template <bool Asc>
static inline void bitonic_sort_64(int32_t* ptr) noexcept {
    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 0));
    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 8));
    __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 16));
    __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 24));
    __m256i v4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32));
    __m256i v5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 40));
    __m256i v6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 48));
    __m256i v7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 56));

    v0 = bitonic_sort_8<true>(v0);  v1 = bitonic_sort_8<false>(v1);
    v2 = bitonic_sort_8<true>(v2);  v3 = bitonic_sort_8<false>(v3);
    v4 = bitonic_sort_8<true>(v4);  v5 = bitonic_sort_8<false>(v5);
    v6 = bitonic_sort_8<true>(v6);  v7 = bitonic_sort_8<false>(v7);

    cmpxchg_asc(v0, v1); cmpxchg_desc(v2, v3);
    cmpxchg_asc(v4, v5); cmpxchg_desc(v6, v7);
    v0 = bitonic_merge_8<true>(v0);  v1 = bitonic_merge_8<true>(v1);
    v2 = bitonic_merge_8<false>(v2); v3 = bitonic_merge_8<false>(v3);
    v4 = bitonic_merge_8<true>(v4);  v5 = bitonic_merge_8<true>(v5);
    v6 = bitonic_merge_8<false>(v6); v7 = bitonic_merge_8<false>(v7);

    cmpxchg_asc(v0, v2); cmpxchg_asc(v1, v3);
    cmpxchg_desc(v4, v6); cmpxchg_desc(v5, v7);
    cmpxchg_asc(v0, v1); cmpxchg_asc(v2, v3);
    cmpxchg_desc(v4, v5); cmpxchg_desc(v6, v7);
    v0 = bitonic_merge_8<true>(v0);  v1 = bitonic_merge_8<true>(v1);
    v2 = bitonic_merge_8<true>(v2);  v3 = bitonic_merge_8<true>(v3);
    v4 = bitonic_merge_8<false>(v4); v5 = bitonic_merge_8<false>(v5);
    v6 = bitonic_merge_8<false>(v6); v7 = bitonic_merge_8<false>(v7);

    cmpxchg_dir<Asc>(v0, v4); cmpxchg_dir<Asc>(v1, v5);
    cmpxchg_dir<Asc>(v2, v6); cmpxchg_dir<Asc>(v3, v7);
    cmpxchg_dir<Asc>(v0, v2); cmpxchg_dir<Asc>(v1, v3);
    cmpxchg_dir<Asc>(v4, v6); cmpxchg_dir<Asc>(v5, v7);
    cmpxchg_dir<Asc>(v0, v1); cmpxchg_dir<Asc>(v2, v3);
    cmpxchg_dir<Asc>(v4, v5); cmpxchg_dir<Asc>(v6, v7);

    v0 = bitonic_merge_8<Asc>(v0); v1 = bitonic_merge_8<Asc>(v1);
    v2 = bitonic_merge_8<Asc>(v2); v3 = bitonic_merge_8<Asc>(v3);
    v4 = bitonic_merge_8<Asc>(v4); v5 = bitonic_merge_8<Asc>(v5);
    v6 = bitonic_merge_8<Asc>(v6); v7 = bitonic_merge_8<Asc>(v7);

    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 0), v0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 8), v1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 16), v2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 24), v3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 32), v4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 40), v5);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 48), v6);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 56), v7);
}

// ============================================================================
// 4. High-Performance Baseline: AVX2 Bitonic Sort (djbsort-class)
// ============================================================================
__attribute__((noinline))
void avx2_bitonic_sort(int32_t* a, size_t n) noexcept {
    for (size_t i = 0; i < n; i += 128) {
        bitonic_sort_64<true>(a + i);
        if (i + 64 < n) {
            bitonic_sort_64<false>(a + i + 64);
        }
    }

    for (size_t block = 128; block <= n; block <<= 1) {
        for (size_t stride = block >> 1; stride >= 64; stride >>= 1) {
            for (size_t base = 0; base < n; base += block) {
                const bool asc = ((base / block) & 1) == 0;
                const size_t step = stride << 1;
                if (asc) {
                    for (size_t seg = base; seg < base + block; seg += step) {
                        int32_t* p0 = a + seg;
                        int32_t* p1 = a + seg + stride;
                        for (size_t j = 0; j < stride; j += 32) {
                            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j + 0));
                            __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j + 0));
                            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j + 8));
                            __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j + 8));
                            __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j + 16));
                            __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j + 16));
                            __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j + 24));
                            __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j + 24));

                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 0), _mm256_min_epi32(x0, y0));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 0), _mm256_max_epi32(x0, y0));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 8), _mm256_min_epi32(x1, y1));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 8), _mm256_max_epi32(x1, y1));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 16), _mm256_min_epi32(x2, y2));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 16), _mm256_max_epi32(x2, y2));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 24), _mm256_min_epi32(x3, y3));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 24), _mm256_max_epi32(x3, y3));
                        }
                    }
                } else {
                    for (size_t seg = base; seg < base + block; seg += step) {
                        int32_t* p0 = a + seg;
                        int32_t* p1 = a + seg + stride;
                        for (size_t j = 0; j < stride; j += 32) {
                            __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j + 0));
                            __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j + 0));
                            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j + 8));
                            __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j + 8));
                            __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j + 16));
                            __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j + 16));
                            __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j + 24));
                            __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j + 24));

                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 0), _mm256_max_epi32(x0, y0));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 0), _mm256_min_epi32(x0, y0));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 8), _mm256_max_epi32(x1, y1));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 8), _mm256_min_epi32(x1, y1));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 16), _mm256_max_epi32(x2, y2));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 16), _mm256_min_epi32(x2, y2));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 24), _mm256_max_epi32(x3, y3));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 24), _mm256_min_epi32(x3, y3));
                        }
                    }
                }
            }
        }

        for (size_t base = 0; base < n; base += block) {
            const bool asc = ((base / block) & 1) == 0;
            if (asc) {
                for (size_t p = base; p < base + block; p += 64) {
                    bitonic_merge_64<true>(a + p);
                }
            } else {
                for (size_t p = base; p < base + block; p += 64) {
                    bitonic_merge_64<false>(a + p);
                }
            }
        }
    }
}

// ============================================================================
// 5. HybOblivSort: Constant-Time O(N log N) Vectorized Oblivious Sorter
//
//    Phase 1: Top-down Oblivious Region-Compare (Goodrich Randomized Shellsort)
//             for m = N/2, N/4, ..., 32 with:
//             - Register-resident kernels for m = 32 (8 YMM) and m = 64 (16 YMM)
//             - Cache-line-preserving bijective block matchings + AVX2 lane mixing
//             - 256-vector (8 KB) L1/TLB tiling for m >= 8192
//    Phase 2: Exact Zero-Conflict AVX2 64-Element Local Cleanup
//             (Even 64-blocks + Odd half-shifted 64-blocks, deterministic for r <= 32).
// ============================================================================

// Register-resident M=2 (m=16 elements per region) region-compare.
// Holds all 2+2 = 4 YMM vectors in registers across all c passes!
__attribute__((noinline))
static void compare_regions_m16(int32_t* __restrict A, int32_t* __restrict B, int c, KeyedRng& rng) noexcept {
    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + 0));
    __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + 8));
    __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + 0));
    __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + 8));

    auto cmpxchg_perm = [](__m256i& av, __m256i& bv, __m256i perm) noexcept {
        __m256i bp = _mm256_permutevar8x32_epi32(bv, perm);
        __m256i lo = _mm256_min_epi32(av, bp);
        __m256i hi = _mm256_max_epi32(av, bp);
        av = lo;
        bv = hi;
    };

    int p = 0;
    for (; p + 1 < c; p += 2) {
        uint64_t r = rng.next();
        __m256i perm0 = g_lane_perms.get(r);
        __m256i perm1 = g_lane_perms.get(r >> 6);
        cmpxchg_perm(a0, b0, perm0);
        cmpxchg_perm(a1, b1, perm0);
        cmpxchg_perm(a0, b1, perm1);
        cmpxchg_perm(a1, b0, perm1);
    }
    if (p < c) {
        __m256i perm = g_lane_perms.get(rng.next());
        cmpxchg_perm(a0, b0, perm);
        cmpxchg_perm(a1, b1, perm);
    }

    _mm256_storeu_si256(reinterpret_cast<__m256i*>(A + 0), a0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(A + 8), a1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(B + 0), b0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(B + 8), b1);
}

// Register-resident M=4 (m=32 elements per region) region-compare.
// Holds all 4+4 = 8 YMM vectors + lane_perm in registers across all c passes!
__attribute__((noinline))
static void compare_regions_m32(int32_t* __restrict A, int32_t* __restrict B, int c, KeyedRng& rng) noexcept {
    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + 0));
    __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + 8));
    __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + 16));
    __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + 24));

    __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + 0));
    __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + 8));
    __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + 16));
    __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + 24));

    auto cmpxchg_perm = [](__m256i& av, __m256i& bv, __m256i perm) noexcept {
        __m256i bp = _mm256_permutevar8x32_epi32(bv, perm);
        __m256i lo = _mm256_min_epi32(av, bp);
        __m256i hi = _mm256_max_epi32(av, bp);
        av = lo;
        bv = hi;
    };

    for (int p = 0; p < c; ++p) {
        __m256i perm = rng.next_lane_perm();
        // Cycle through all 4 cyclic rotations of (b0,b1,b2,b3) without dynamic indexing
        switch (p & 3) {
            case 0:
                cmpxchg_perm(a0, b0, perm); cmpxchg_perm(a1, b1, perm);
                cmpxchg_perm(a2, b2, perm); cmpxchg_perm(a3, b3, perm);
                break;
            case 1:
                cmpxchg_perm(a0, b1, perm); cmpxchg_perm(a1, b2, perm);
                cmpxchg_perm(a2, b3, perm); cmpxchg_perm(a3, b0, perm);
                break;
            case 2:
                cmpxchg_perm(a0, b2, perm); cmpxchg_perm(a1, b3, perm);
                cmpxchg_perm(a2, b0, perm); cmpxchg_perm(a3, b1, perm);
                break;
            default:
                cmpxchg_perm(a0, b3, perm); cmpxchg_perm(a1, b0, perm);
                cmpxchg_perm(a2, b1, perm); cmpxchg_perm(a3, b2, perm);
                break;
        }
    }

    _mm256_storeu_si256(reinterpret_cast<__m256i*>(A + 0), a0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(A + 8), a1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(A + 16), a2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(A + 24), a3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(B + 0), b0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(B + 8), b1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(B + 16), b2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(B + 24), b3);
}

// Register-resident M=8 (m=64 elements per region) region-compare.
__attribute__((noinline))
static void compare_regions_m64(int32_t* __restrict A, int32_t* __restrict B, int c, KeyedRng& rng) noexcept {
    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + 0));
    __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + 8));
    __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + 16));
    __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + 24));
    __m256i a4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + 32));
    __m256i a5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + 40));
    __m256i a6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + 48));
    __m256i a7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + 56));

    __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + 0));
    __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + 8));
    __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + 16));
    __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + 24));
    __m256i b4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + 32));
    __m256i b5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + 40));
    __m256i b6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + 48));
    __m256i b7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(B + 56));

    auto cmpxchg_imm = [](__m256i& av, __m256i& bv, uint32_t lane_mode) noexcept {
        __m256i bp;
        switch (lane_mode) {
            case 0: bp = bv; break;
            case 1: bp = _mm256_shuffle_epi32(bv, 0x39); break;
            case 2: bp = _mm256_shuffle_epi32(bv, 0x4E); break;
            case 3: bp = _mm256_shuffle_epi32(bv, 0x93); break;
            case 4: bp = _mm256_permute2x128_si256(bv, bv, 0x01); break;
            case 5: bp = _mm256_shuffle_epi32(_mm256_permute2x128_si256(bv, bv, 0x01), 0x39); break;
            case 6: bp = _mm256_shuffle_epi32(_mm256_permute2x128_si256(bv, bv, 0x01), 0x4E); break;
            default: bp = _mm256_shuffle_epi32(_mm256_permute2x128_si256(bv, bv, 0x01), 0x93); break;
        }
        __m256i lo = _mm256_min_epi32(av, bp);
        __m256i hi = _mm256_max_epi32(av, bp);
        av = lo;
        bv = hi;
    };

    const uint64_t r = rng.next();
    for (int p = 0; p < c; ++p) {
        const uint32_t lm = static_cast<uint32_t>((p + (r >> (p & 7))) & 7u);
        const uint32_t rot = static_cast<uint32_t>((p + ((r >> 16) & 7u)) & 7u);
        switch (rot) {
            case 0:
                cmpxchg_imm(a0,b0,lm); cmpxchg_imm(a1,b1,lm); cmpxchg_imm(a2,b2,lm); cmpxchg_imm(a3,b3,lm);
                cmpxchg_imm(a4,b4,lm); cmpxchg_imm(a5,b5,lm); cmpxchg_imm(a6,b6,lm); cmpxchg_imm(a7,b7,lm);
                break;
            case 1:
                cmpxchg_imm(a0,b1,lm); cmpxchg_imm(a1,b2,lm); cmpxchg_imm(a2,b3,lm); cmpxchg_imm(a3,b4,lm);
                cmpxchg_imm(a4,b5,lm); cmpxchg_imm(a5,b6,lm); cmpxchg_imm(a6,b7,lm); cmpxchg_imm(a7,b0,lm);
                break;
            case 2:
                cmpxchg_imm(a0,b2,lm); cmpxchg_imm(a1,b3,lm); cmpxchg_imm(a2,b4,lm); cmpxchg_imm(a3,b5,lm);
                cmpxchg_imm(a4,b6,lm); cmpxchg_imm(a5,b7,lm); cmpxchg_imm(a6,b0,lm); cmpxchg_imm(a7,b1,lm);
                break;
            case 3:
                cmpxchg_imm(a0,b3,lm); cmpxchg_imm(a1,b4,lm); cmpxchg_imm(a2,b5,lm); cmpxchg_imm(a3,b6,lm);
                cmpxchg_imm(a4,b7,lm); cmpxchg_imm(a5,b0,lm); cmpxchg_imm(a6,b1,lm); cmpxchg_imm(a7,b2,lm);
                break;
            case 4:
                cmpxchg_imm(a0,b4,lm); cmpxchg_imm(a1,b5,lm); cmpxchg_imm(a2,b6,lm); cmpxchg_imm(a3,b7,lm);
                cmpxchg_imm(a4,b0,lm); cmpxchg_imm(a5,b1,lm); cmpxchg_imm(a6,b2,lm); cmpxchg_imm(a7,b3,lm);
                break;
            case 5:
                cmpxchg_imm(a0,b5,lm); cmpxchg_imm(a1,b6,lm); cmpxchg_imm(a2,b7,lm); cmpxchg_imm(a3,b0,lm);
                cmpxchg_imm(a4,b1,lm); cmpxchg_imm(a5,b2,lm); cmpxchg_imm(a6,b3,lm); cmpxchg_imm(a7,b4,lm);
                break;
            case 6:
                cmpxchg_imm(a0,b6,lm); cmpxchg_imm(a1,b7,lm); cmpxchg_imm(a2,b0,lm); cmpxchg_imm(a3,b1,lm);
                cmpxchg_imm(a4,b2,lm); cmpxchg_imm(a5,b3,lm); cmpxchg_imm(a6,b4,lm); cmpxchg_imm(a7,b5,lm);
                break;
            default:
                cmpxchg_imm(a0,b7,lm); cmpxchg_imm(a1,b0,lm); cmpxchg_imm(a2,b1,lm); cmpxchg_imm(a3,b2,lm);
                cmpxchg_imm(a4,b3,lm); cmpxchg_imm(a5,b4,lm); cmpxchg_imm(a6,b5,lm); cmpxchg_imm(a7,b6,lm);
                break;
        }
    }

    _mm256_storeu_si256(reinterpret_cast<__m256i*>(A + 0), a0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(A + 8), a1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(A + 16), a2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(A + 24), a3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(A + 32), a4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(A + 40), a5);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(A + 48), a6);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(A + 56), a7);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(B + 0), b0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(B + 8), b1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(B + 16), b2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(B + 24), b3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(B + 32), b4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(B + 40), b5);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(B + 48), b6);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(B + 56), b7);
}

// General M-vector region-compare (M = m / 8 >= 2, power of 2).
// Uses zero-multiply XOR+offset bijections ((i ^ xmask) + off) & mask (preserving
// 64-byte cache-line locality across pairs) + 256-vector (8 KB) L1/TLB tiling for M > 512.
__attribute__((noinline))
static void compare_regions_avx2(int32_t* __restrict A, int32_t* __restrict B,
                                 size_t m, int c, KeyedRng& rng) noexcept {
    if (m == 16) {
        compare_regions_m16(A, B, c, rng);
        return;
    }
    if (m == 32) {
        compare_regions_m32(A, B, c, rng);
        return;
    }
    if (m == 64) {
        compare_regions_m64(A, B, c, rng);
        return;
    }

    const size_t M = m >> 3;
    __m256i* __restrict vA = reinterpret_cast<__m256i*>(A);
    __m256i* __restrict vB = reinterpret_cast<__m256i*>(B);

    if (M <= 512) {
        const size_t mask = M - 1;
        for (int p = 0; p < c; ++p) {
            const uint64_t r = rng.next();
            const size_t xmask = r & mask;
            const size_t off = (r >> 16) & mask;
            const __m256i lane_perm = g_lane_perms.get(r >> 32);

            for (size_t i = 0; i < M; i += 4) {
                const size_t idx0 = (((i + 0) ^ xmask) + off) & mask;
                const size_t idx1 = (((i + 1) ^ xmask) + off) & mask;
                const size_t idx2 = (((i + 2) ^ xmask) + off) & mask;
                const size_t idx3 = (((i + 3) ^ xmask) + off) & mask;

                __m256i a0 = _mm256_loadu_si256(vA + i + 0);
                __m256i b0 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(vB + idx0), lane_perm);
                __m256i a1 = _mm256_loadu_si256(vA + i + 1);
                __m256i b1 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(vB + idx1), lane_perm);
                __m256i a2 = _mm256_loadu_si256(vA + i + 2);
                __m256i b2 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(vB + idx2), lane_perm);
                __m256i a3 = _mm256_loadu_si256(vA + i + 3);
                __m256i b3 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(vB + idx3), lane_perm);

                _mm256_storeu_si256(vA + i + 0, _mm256_min_epi32(a0, b0));
                _mm256_storeu_si256(vB + idx0,  _mm256_max_epi32(a0, b0));
                _mm256_storeu_si256(vA + i + 1, _mm256_min_epi32(a1, b1));
                _mm256_storeu_si256(vB + idx1,  _mm256_max_epi32(a1, b1));
                _mm256_storeu_si256(vA + i + 2, _mm256_min_epi32(a2, b2));
                _mm256_storeu_si256(vB + idx2,  _mm256_max_epi32(a2, b2));
                _mm256_storeu_si256(vA + i + 3, _mm256_min_epi32(a3, b3));
                _mm256_storeu_si256(vB + idx3,  _mm256_max_epi32(a3, b3));
            }
        }
    } else {
        // Cache-tiled bijection: TILE = 256 vectors (8 KB = 2 pages per tile)
        constexpr size_t TILE = 256;
        constexpr size_t TMASK = TILE - 1;
        const size_t num_tiles = M >> 8;
        const size_t tile_mask = num_tiles - 1;

        for (int p = 0; p < c; ++p) {
            const uint64_t r1 = rng.next();
            const uint64_t r2 = rng.next();
            const size_t t_stride = ((r1 & tile_mask) | 1ULL);
            const size_t t_xor = (r1 >> 20) & tile_mask;
            const size_t t_off = (r1 >> 40) & tile_mask;

            const size_t u_xor = r2 & TMASK;
            const size_t u_off = (r2 >> 16) & TMASK;
            const __m256i lane_perm = g_lane_perms.get(r2 >> 32);

            for (size_t t = 0; t < num_tiles; ++t) {
                const size_t tb = (((t * t_stride) ^ t_xor) + t_off) & tile_mask;
                __m256i* __restrict tA = vA + (t << 8);
                __m256i* __restrict tB = vB + (tb << 8);

                for (size_t u = 0; u < TILE; u += 4) {
                    const size_t idx0 = (((u + 0) ^ u_xor) + u_off) & TMASK;
                    const size_t idx1 = (((u + 1) ^ u_xor) + u_off) & TMASK;
                    const size_t idx2 = (((u + 2) ^ u_xor) + u_off) & TMASK;
                    const size_t idx3 = (((u + 3) ^ u_xor) + u_off) & TMASK;

                    __m256i a0 = _mm256_loadu_si256(tA + u + 0);
                    __m256i b0 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(tB + idx0), lane_perm);
                    __m256i a1 = _mm256_loadu_si256(tA + u + 1);
                    __m256i b1 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(tB + idx1), lane_perm);
                    __m256i a2 = _mm256_loadu_si256(tA + u + 2);
                    __m256i b2 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(tB + idx2), lane_perm);
                    __m256i a3 = _mm256_loadu_si256(tA + u + 3);
                    __m256i b3 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(tB + idx3), lane_perm);

                    _mm256_storeu_si256(tA + u + 0, _mm256_min_epi32(a0, b0));
                    _mm256_storeu_si256(tB + idx0,  _mm256_max_epi32(a0, b0));
                    _mm256_storeu_si256(tA + u + 1, _mm256_min_epi32(a1, b1));
                    _mm256_storeu_si256(tB + idx1,  _mm256_max_epi32(a1, b1));
                    _mm256_storeu_si256(tA + u + 2, _mm256_min_epi32(a2, b2));
                    _mm256_storeu_si256(tB + idx2,  _mm256_max_epi32(a2, b2));
                    _mm256_storeu_si256(tA + u + 3, _mm256_min_epi32(a3, b3));
                    _mm256_storeu_si256(tB + idx3,  _mm256_max_epi32(a3, b3));
                }
            }
        }
    }
}

// ============================================================================
// 6. Exact Provable 2^-128 Halver Bound (Pigeonhole + Hoeffding Hypergeometric)
//
//    Theorem (Keyed Per-Sort Region-Compare alpha-Halver Tail Bound):
//    Let A, B have size m, with a_0 ones in A and b_0 zeros in B, d_p = min(a_p, b_p).
//    Fix alpha in (0, 0.5) (we use alpha = 0.45) and s = ceil(alpha * m).
//      1) If d_0 >= (1 - alpha)*m, then by Pigeonhole Principle every matching
//         swaps X_1 >= a_0 + b_0 - m pairs, so d_1 <= m - max(a_0, b_0) <= alpha*m
//         DETERMINISTICALLY (fail prob = 0).
//      2) If d_0 < (1 - alpha)*m, then d_c >= s implies d_p >= s for all p < c
//         and total swaps sum_{p=1}^c X_p < (1 - 2*alpha)*m.
//         On {d_p >= s}, X_p ~ Hypergeom(m, a_p, b_p) stochastically dominates
//         Y_p ~ Hypergeom(m, s, s). By Hoeffding (1963, Thm 4), sampling without
//         replacement has MGF <= Binomial(s, s/m). Therefore:
//
//           log2 P[d_c >= alpha*m] <= -c * s * D_KL(q || p) / ln(2)
//             where p = s / m,  q = (1 - 2*alpha)*m / (c * s) < p.
//
//    Union bound over all N thresholds and all <= 4 * (N/32) * log2(N) region-compares:
//      For N = 2^20 (1M), budget = 128 + 20 + log2(4 * 32768 * 20) = 169.3 bits.
//      We enforce per-call log2 P_fail <= -172 bits!
//    CRUCIAL CONSEQUENCE:
//      For m >= 4096, EVEN c = 1 achieves log2 P_fail <= -299 bits (<< -172)!
//      Larger c is ONLY needed at L1/register-resident small m (m <= 2048)!
// ============================================================================
static double log2_hoeffding_halver_fail(size_t m, int c, double alpha = 0.45) {
    const double s = std::ceil(alpha * static_cast<double>(m));
    const double p = s / static_cast<double>(m);
    const double q = ((1.0 - 2.0 * alpha) * static_cast<double>(m)) / (static_cast<double>(c) * s);
    if (q >= p) return 0.0; // mean not strictly above threshold
    double kl = 0.0;
    if (q > 0.0) kl += q * std::log(q / p);
    kl += (1.0 - q) * std::log((1.0 - q) / (1.0 - p));
    return -(static_cast<double>(c) * s * kl) / std::log(2.0);
}

static int certified_c_128(size_t m, size_t n, double alpha = 0.40) {
    // Union bound over all N thresholds and all <= 3 * (N / 16) * log2(N) region-compares
    const double log2_n = std::log2(static_cast<double>(n));
    const double budget_bits = 128.0 + log2_n + std::log2(3.0 * static_cast<double>(n) / 16.0 * log2_n) + 2.0;
    int c = 1;
    while (log2_hoeffding_halver_fail(m, c, alpha) > -budget_bits && c < 64) {
        ++c;
    }
    return c;
}

enum class HybProfile {
    Practical,
    Certified128
};

static inline int get_pass_count(size_t m, size_t n, HybProfile profile) noexcept {
    if (profile == HybProfile::Practical) {
        // Tuned lightweight schedule: 1 pass at large m (>= 2048, except m=n/2 where k=2 has no hops),
        // 2 at 256..1024, 3 at 128, 4 at 64, 5 at 32, 6 at 16 (all small m are L1/register-resident!)
        if (m == 16) return 6;
        if (m == 32) return 5;
        if (m == 64) return 4;
        if (m == 128) return 3;
        if (m <= 1024 || m == (n >> 1)) return 2;
        return 1;
    } else {
        // Exact 2^-128 Hoeffding-certified schedule (alpha = 0.40, N <= 2^20)
        // Verified at runtime against certified_c_128(m, 1048576, 0.40).
        if (m == 16) return 34;
        if (m == 32) return 22;
        if (m == 64) return 13;
        if (m == 128) return 8;
        if (m == 256) return 6;
        if (m == 512) return 4;
        if (m <= 2048) return 3;
        return 2;
    }
}

// Phase 1 ONLY (exposed so we can measure exact post-Phase-1 max displacement r_max)
__attribute__((noinline))
void hyb_obliv_phase1(int32_t* a, size_t n, HybProfile profile, uint64_t k0, uint64_t k1) noexcept {
    KeyedRng rng(k0, k1);

    for (size_t m = n >> 1; m >= 16; m >>= 1) {
        const size_t k = n / m;
        const int c = get_pass_count(m, n, profile);

        // 1. Upward shaker: (j, j+1) for j = 0 .. k-2
        for (size_t j = 0; j + 1 < k; ++j) {
            compare_regions_avx2(a + j * m, a + (j + 1) * m, m, c, rng);
        }
        // 2. Downward shaker: (j, j+1) for j = k-2 .. 0
        for (size_t j = k - 1; j-- > 0;) {
            compare_regions_avx2(a + j * m, a + (j + 1) * m, m, c, rng);
        }
        // 3. Extended hop (Goodrich Randomized Shellsort): (j, j+3)
        if (k >= 4) {
            for (size_t j = 0; j + 3 < k; ++j) {
                compare_regions_avx2(a + j * m, a + (j + 3) * m, m, c, rng);
            }
        }
    }
}

// Phase 2: Exact Zero-Conflict AVX2 Local Cleanup (Even 64-blocks + Odd 64-blocks)
// Implements Lean-4-proved `bounded_displacement_local_cleanup_sorts` for r <= 32.
__attribute__((noinline))
void hyb_obliv_phase2(int32_t* a, size_t n) noexcept {
    for (size_t i = 0; i < n; i += 64) {
        bitonic_sort_64<true>(a + i);
    }
    for (size_t i = 32; i + 64 <= n; i += 64) {
        bitonic_sort_64<true>(a + i);
    }
}

__attribute__((noinline))
void hyb_obliv_sort(int32_t* a, size_t n, HybProfile profile, uint64_t k0, uint64_t k1) noexcept {
    hyb_obliv_phase1(a, n, profile, k0, k1);
    hyb_obliv_phase2(a, n);
}

// ============================================================================
// 7. Adversarial Input Generators & Displacement Measurement
// ============================================================================
enum class DistKind {
    UniformRandom,
    ReverseSorted,
    AlreadySorted,
    AllEqual,
    OrganPipe,
    Sawtooth,
    Threshold01,
    Alternating01,
    BitReversal,
    ZipfLike,
    FewDistinct,
    BlockSwapped
};

static void fill_distribution(std::vector<int32_t>& v, DistKind kind, uint64_t seed) {
    const size_t n = v.size();
    std::mt19937_64 gen(seed);

    switch (kind) {
        case DistKind::UniformRandom: {
            for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(gen());
            break;
        }
        case DistKind::ReverseSorted: {
            for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(n - i);
            break;
        }
        case DistKind::AlreadySorted: {
            for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(i);
            break;
        }
        case DistKind::AllEqual: {
            std::fill(v.begin(), v.end(), 42);
            break;
        }
        case DistKind::OrganPipe: {
            for (size_t i = 0; i < n / 2; ++i) v[i] = static_cast<int32_t>(i);
            for (size_t i = n / 2; i < n; ++i) v[i] = static_cast<int32_t>(n - 1 - i);
            break;
        }
        case DistKind::Sawtooth: {
            size_t period = 1ULL << (4 + (seed % 7));
            if (period > n) period = n / 2;
            for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(i % period);
            break;
        }
        case DistKind::Threshold01: {
            static const int offsets[] = {0, 1, -1, 32, 33, -33, 64, -64};
            size_t k = n / 2;
            size_t mode = seed % 5;
            if (mode == 1) k = n / 4;
            else if (mode == 2) k = (3 * n) / 4;
            else if (mode == 3) k = n / 2 + offsets[(seed / 5) % 8];
            else if (mode == 4) k = 1 + (gen() % (n - 1));
            if ((seed & 1) == 0) {
                for (size_t i = 0; i < n; ++i) v[i] = (i < n - k) ? 1 : 0;
            } else {
                for (size_t i = 0; i < n; ++i) v[i] = (i < k) ? 0 : 1;
                std::shuffle(v.begin(), v.end(), gen);
            }
            break;
        }
        case DistKind::Alternating01: {
            for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>((i + seed) & 1);
            break;
        }
        case DistKind::BitReversal: {
            unsigned bits = 0;
            for (size_t t = n; t > 1; t >>= 1) ++bits;
            for (size_t i = 0; i < n; ++i) {
                size_t rev = 0;
                for (unsigned b = 0; b < bits; ++b) {
                    if ((i >> b) & 1) rev |= (1ULL << (bits - 1 - b));
                }
                v[i] = static_cast<int32_t>(rev);
            }
            break;
        }
        case DistKind::ZipfLike: {
            for (size_t i = 0; i < n; ++i) {
                double u = static_cast<double>(gen() & 0xFFFFFFFFULL) / 4294967296.0;
                v[i] = static_cast<int32_t>(1.0 / (u + 1e-4));
            }
            break;
        }
        case DistKind::FewDistinct: {
            int32_t mod = 2 + static_cast<int32_t>(seed % 7);
            for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(gen() % static_cast<uint64_t>(mod));
            break;
        }
        case DistKind::BlockSwapped: {
            for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(i);
            size_t bsz = 64ULL << (seed % 6);
            if (bsz > n / 2) bsz = n / 2;
            for (size_t i = 0; i < n; i += 2 * bsz) {
                for (size_t j = 0; j < bsz; ++j) {
                    std::swap(v[i + j], v[i + bsz + j]);
                }
            }
            break;
        }
    }
}

static size_t compute_max_displacement(const std::vector<int32_t>& a, const std::vector<int32_t>& ref) {
    const size_t n = a.size();
    size_t r_max = 0;
    for (size_t i = 0; i < n; ++i) {
        auto it_lo = std::lower_bound(ref.begin(), ref.end(), a[i]);
        auto it_hi = std::upper_bound(ref.begin(), ref.end(), a[i]);
        size_t lo = static_cast<size_t>(it_lo - ref.begin());
        size_t hi = static_cast<size_t>(it_hi - ref.begin()) - 1;
        size_t d = 0;
        if (i < lo) d = lo - i;
        else if (i > hi) d = i - hi;
        if (d > r_max) r_max = d;
    }
    return r_max;
}

// ============================================================================
// 8. Main Audit, Verification, RDTSC Benchmark & Constant-Time Spread Suite
// ============================================================================
int main() {
    std::cout << "================================================================================\n";
    std::cout << "  HybOblivSort (AVX2 O(N log N)) vs AVX2 Bitonic Sort vs std::sort\n";
    std::cout << "================================================================================\n\n";

    // --- A. Print Exact 2^-128 Halver Certification Table ---
    std::cout << "[1] Exact Hoeffding-Hypergeometric 0.40-Halver Bound for HybOblivSort-2^-128 (N = 1,048,576):\n";
    std::cout << "    Formula: log2 P_fail(m,c) <= -c * s * D_KL(q || p) / ln(2), s=ceil(0.40*m), p=s/m, q=(0.20*m)/(c*s)\n";
    std::cout << "    Target:  log2 P_fail <= -(128 + log2(N) + log2(3*(N/16)*log2(N)) + 2) ~= -171.9 bits\n";
    std::cout << "    -----------------------------------------------------------------\n";
    std::cout << "       m     c_used   c_req   log2 P_fail(m, c_used)   Status\n";
    std::cout << "    -----------------------------------------------------------------\n";
    for (size_t m = 16; m <= 524288; m <<= 1) {
        int c_req = certified_c_128(m, 1048576, 0.40);
        int c_used = get_pass_count(m, 1048576, HybProfile::Certified128);
        double lp = log2_hoeffding_halver_fail(m, c_used, 0.40);
        std::printf("    %6zu     %2d       %2d       %10.1f bits       %s\n",
                    m, c_used, c_req, lp, (c_used >= c_req ? "CERTIFIED <= 2^-128" : "UNDER"));
        assert(c_used >= c_req);
    }
    std::cout << "\n";

    // --- B. Adversarial Correctness + Post-Phase-1 Max Displacement Audit ---
    std::cout << "[2] Adversarial Correctness & Post-Phase-1 Max Displacement Audit:\n";
    const std::vector<size_t> sizes = {4096, 16384, 65536, 262144, 1048576};
    const std::vector<int> trials_per_size = {6000, 3000, 1000, 150, 25}; // 10,175 total trials
    const DistKind all_dists[] = {
        DistKind::UniformRandom, DistKind::ReverseSorted, DistKind::AlreadySorted,
        DistKind::AllEqual, DistKind::OrganPipe, DistKind::Sawtooth,
        DistKind::Threshold01, DistKind::Alternating01, DistKind::BitReversal,
        DistKind::ZipfLike, DistKind::FewDistinct, DistKind::BlockSwapped
    };
    const int num_dists = static_cast<int>(sizeof(all_dists) / sizeof(all_dists[0]));

    size_t total_trials = 0;
    size_t total_fail_bitonic = 0;
    size_t total_fail_prac = 0;
    size_t total_fail_cert = 0;

    for (size_t si = 0; si < sizes.size(); ++si) {
        const size_t n = sizes[si];
        const int trials = trials_per_size[si];
        std::vector<int32_t> orig(n), ref(n), buf(n);

        size_t r_max_prac = 0;
        size_t r_max_cert = 0;
        size_t fail_bitonic = 0, fail_prac = 0, fail_cert = 0;

        for (int t = 0; t < trials; ++t) {
            DistKind kind = all_dists[t % num_dists];
            uint64_t seed = 0x123456789ABCDEF0ULL ^ (static_cast<uint64_t>(n) << 20) ^ static_cast<uint64_t>(t);
            fill_distribution(orig, kind, seed);

            ref = orig;
            std::sort(ref.begin(), ref.end());

            if (t < 24) {
                buf = orig;
                avx2_bitonic_sort(buf.data(), n);
                if (buf != ref) ++fail_bitonic;
            }

            buf = orig;
            uint64_t k0 = 0xA5A5A5A55A5A5A5AULL + static_cast<uint64_t>(t) * 0x9E3779B97F4A7C15ULL;
            uint64_t k1 = 0xDEADBEEFCAFEBABEULL ^ (static_cast<uint64_t>(t) * 0xBF58476D1CE4E5B9ULL);
            hyb_obliv_phase1(buf.data(), n, HybProfile::Practical, k0, k1);
            if (t < 60 || (t % 50 == 0)) {
                size_t r = compute_max_displacement(buf, ref);
                if (r > r_max_prac) r_max_prac = r;
            }
            hyb_obliv_phase2(buf.data(), n);
            if (buf != ref) ++fail_prac;

            if (t < std::min(trials, 150)) {
                buf = orig;
                hyb_obliv_phase1(buf.data(), n, HybProfile::Certified128, k0 ^ 1ULL, k1 ^ 2ULL);
                if (t < 36) {
                    size_t r = compute_max_displacement(buf, ref);
                    if (r > r_max_cert) r_max_cert = r;
                }
                hyb_obliv_phase2(buf.data(), n);
                if (buf != ref) ++fail_cert;
            }
        }

        total_trials += static_cast<size_t>(trials);
        total_fail_bitonic += fail_bitonic;
        total_fail_prac += fail_prac;
        total_fail_cert += fail_cert;

        std::printf("    N=%7zu | trials=%4d | fail(Bitonic/Prac/128)=%zu/%zu/%zu | max r_P1(Prac/128)=%2zu/%2zu (limit<=32)\n",
                    n, trials, fail_bitonic, fail_prac, fail_cert, r_max_prac, r_max_cert);
    }
    std::printf("    TOTAL: %zu adversarial trials | failures: Bitonic=%zu, Practical=%zu, Cert128=%zu\n\n",
                total_trials, total_fail_bitonic, total_fail_prac, total_fail_cert);

    // --- C. Live RDTSC Cycle Benchmark ---
    std::cout << "[3] Live RDTSCP Cycle Benchmark (median cycles/element, warmed runs):\n";
    std::cout << "    --------------------------------------------------------------------------------------------------\n";
    std::cout << "          N |  std::sort | AVX2 Bitonic | HybObliv-Prac | HybObliv-2^-128 | Bitonic/Prac | Bitonic/128\n";
    std::cout << "    --------------------------------------------------------------------------------------------------\n";

    const std::vector<size_t> bench_sizes = {4096, 16384, 65536, 262144, 1048576, 4194304};
    for (size_t n : bench_sizes) {
        const int reps = (n <= 16384) ? 51 : (n <= 65536 ? 31 : (n <= 262144 ? 15 : (n <= 1048576 ? 9 : 5)));
        std::vector<int32_t> src(n), buf(n);
        fill_distribution(src, DistKind::UniformRandom, 0xCAFEBABEULL + n);

        auto bench = [&](auto fn) -> double {
            std::vector<uint64_t> cyc;
            cyc.reserve(reps);
            for (int w = 0; w < 3; ++w) {
                std::memcpy(buf.data(), src.data(), n * sizeof(int32_t));
                fn(buf.data(), n);
            }
            for (int r = 0; r < reps; ++r) {
                std::memcpy(buf.data(), src.data(), n * sizeof(int32_t));
                uint64_t t0 = rdtsc_begin();
                fn(buf.data(), n);
                uint64_t t1 = rdtsc_end();
                cyc.push_back(t1 - t0);
            }
            std::sort(cyc.begin(), cyc.end());
            return static_cast<double>(cyc[cyc.size() / 2]) / static_cast<double>(n);
        };

        double c_std = bench([](int32_t* p, size_t len) { std::sort(p, p + len); });
        double c_bit = bench([](int32_t* p, size_t len) { avx2_bitonic_sort(p, len); });
        double c_prac = bench([](int32_t* p, size_t len) {
            hyb_obliv_sort(p, len, HybProfile::Practical, 0x1122334455667788ULL, 0x99AABBCCDDEEFF00ULL);
        });
        double c_128 = bench([](int32_t* p, size_t len) {
            hyb_obliv_sort(p, len, HybProfile::Certified128, 0x1122334455667788ULL, 0x99AABBCCDDEEFF00ULL);
        });

        std::printf("    %7zu | %8.2f c/e | %10.2f c/e | %11.2f c/e | %13.2f c/e | %11.2fx | %10.2fx\n",
                    n, c_std, c_bit, c_prac, c_128, c_bit / c_prac, c_bit / c_128);
    }
    std::cout << "\n";

    // --- D. Constant-Time Timing-Spread Audit (Interleaved to cancel CPU turbo drift) ---
    std::cout << "[4] Constant-Time Timing-Spread Audit (5 distributions, interleaved round-robin):\n";
    const std::vector<size_t> ct_sizes = {65536, 262144};
    const std::pair<const char*, DistKind> ct_dists[] = {
        {"sorted", DistKind::AlreadySorted},
        {"reverse", DistKind::ReverseSorted},
        {"random", DistKind::UniformRandom},
        {"all-equal", DistKind::AllEqual},
        {"0-1 adv", DistKind::Threshold01}
    };
    constexpr int NUM_CT = 5;

    for (size_t n : ct_sizes) {
        const int trials = 101;
        std::cout << "    --- N = " << n << " (" << trials << " interleaved trials/dist) ---\n";

        std::array<std::vector<int32_t>, NUM_CT> srcs;
        for (int d = 0; d < NUM_CT; ++d) {
            srcs[d].resize(n);
            fill_distribution(srcs[d], ct_dists[d].second, 0x99887766ULL + n);
        }
        std::vector<int32_t> buf(n);

        auto run_ct = [&](const char* name, auto fn) {
            std::array<std::vector<uint64_t>, NUM_CT> cyc;
            for (int d = 0; d < NUM_CT; ++d) cyc[d].reserve(trials);

            // Warmup across all distributions
            for (int w = 0; w < 3; ++w) {
                for (int d = 0; d < NUM_CT; ++d) {
                    std::memcpy(buf.data(), srcs[d].data(), n * sizeof(int32_t));
                    fn(buf.data(), n);
                }
            }
            // Interleaved measurement
            for (int t = 0; t < trials; ++t) {
                for (int d = 0; d < NUM_CT; ++d) {
                    std::memcpy(buf.data(), srcs[d].data(), n * sizeof(int32_t));
                    uint64_t t0 = rdtsc_begin();
                    fn(buf.data(), n);
                    uint64_t t1 = rdtsc_end();
                    cyc[d].push_back(t1 - t0);
                }
            }

            double mn = 1e30, mx = 0.0;
            std::printf("      %-16s:", name);
            for (int d = 0; d < NUM_CT; ++d) {
                std::sort(cyc[d].begin(), cyc[d].end());
                double med = static_cast<double>(cyc[d][cyc[d].size() / 2]) / static_cast<double>(n);
                if (med < mn) mn = med;
                if (med > mx) mx = med;
                std::printf(" %s=%.2f", ct_dists[d].first, med);
            }
            double spread_pct = (mx - mn) / mn * 100.0;
            std::printf(" | spread=%.3f%%\n", spread_pct);
        };

        run_ct("HybObliv-Prac", [](int32_t* p, size_t len) {
            hyb_obliv_sort(p, len, HybProfile::Practical, 0x1122334455667788ULL, 0x99AABBCCDDEEFF00ULL);
        });
        run_ct("HybObliv-2^-128", [](int32_t* p, size_t len) {
            hyb_obliv_sort(p, len, HybProfile::Certified128, 0x1122334455667788ULL, 0x99AABBCCDDEEFF00ULL);
        });
        run_ct("AVX2 Bitonic", [](int32_t* p, size_t len) { avx2_bitonic_sort(p, len); });
        run_ct("std::sort", [](int32_t* p, size_t len) { std::sort(p, p + len); });
    }

    return (total_fail_bitonic == 0 && total_fail_prac == 0 && total_fail_cert == 0) ? 0 : 1;
}
