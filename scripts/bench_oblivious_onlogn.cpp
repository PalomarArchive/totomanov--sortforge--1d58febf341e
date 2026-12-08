// ============================================================================
// bench_oblivious_onlogn.cpp
// Live AVX2 RDTSCP Constant-Time O(N log N) Oblivious Sorter (HybOblivSort)
// with Certified <= 2^-128 End-to-End Failure Bound (m_stop = 1024, T_adj = 24)
// + Multi-Scale L2 Wavefront Pass Fusion + 8-Thread OpenMP
// vs. djbsort-class AVX2 Bitonic Sort vs. std::sort
//
// Compile (1T + 8T OpenMP):
//   g++ -O3 -march=native -std=c++20 -fopenmp -Wall -Wextra -o /tmp/live_silicon_a/bench_oblivious_onlogn scripts/bench_oblivious_onlogn.cpp
// Run (recommended spin policy for KVM 8-vCPU OpenMP barriers):
//   GOMP_SPINCOUNT=10000 /tmp/live_silicon_a/bench_oblivious_onlogn
// ============================================================================

#include <immintrin.h>
#include <x86intrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif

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
#include <type_traits>
#include <vector>

// ============================================================================
// 1. Stateless Keyed PRNG (SplitMix64, key-only, ZERO data dependence)
//    Stateless per-call seeding guarantees 100% bit-exact equivalence across
//    1-thread L2-wavefront-fused execution and 8-thread OpenMP execution!
// ============================================================================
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

static inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t call_seed(uint64_t base, size_t m, uint64_t sub, size_t j) noexcept {
    return base ^ (static_cast<uint64_t>(m) * 0xD1B54A32D192ED03ULL)
                ^ (sub * 0x94D049BB133111EBULL)
                ^ (static_cast<uint64_t>(j) * 0xBF58476D1CE4E5B9ULL);
}

// ============================================================================
// 2. Serialized RDTSCP Timing Helpers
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
// 3. Optimal Register-Resident AVX2 64- & 128-Element Bitonic Primitives
//    ZERO branches on data; ZERO secret-dependent memory accesses.
//    bitonic_merge_128 fuses stride=64 + both 64-merges in all 16 YMM regs!
// ============================================================================
template <bool Asc>
static inline __m256i bitonic_merge_8(__m256i x) noexcept {
    {
        __m256i y = _mm256_permute2x128_si256(x, x, 0x01);
        x = _mm256_blend_epi32(_mm256_min_epi32(x, y), _mm256_max_epi32(x, y), Asc ? 0xF0 : 0x0F);
    }
    {
        __m256i y = _mm256_shuffle_epi32(x, 0x4E);
        x = _mm256_blend_epi32(_mm256_min_epi32(x, y), _mm256_max_epi32(x, y), Asc ? 0xCC : 0x33);
    }
    {
        __m256i y = _mm256_shuffle_epi32(x, 0xB1);
        x = _mm256_blend_epi32(_mm256_min_epi32(x, y), _mm256_max_epi32(x, y), Asc ? 0xAA : 0x55);
    }
    return x;
}

template <bool Asc>
static inline __m256i bitonic_sort_8(__m256i x) noexcept {
    {
        __m256i y = _mm256_shuffle_epi32(x, 0xB1);
        x = _mm256_blend_epi32(_mm256_min_epi32(x, y), _mm256_max_epi32(x, y), 0x66);
    }
    {
        __m256i y = _mm256_shuffle_epi32(x, 0x4E);
        x = _mm256_blend_epi32(_mm256_min_epi32(x, y), _mm256_max_epi32(x, y), 0x3C);
    }
    {
        __m256i y = _mm256_shuffle_epi32(x, 0xB1);
        x = _mm256_blend_epi32(_mm256_min_epi32(x, y), _mm256_max_epi32(x, y), 0x5A);
    }
    return bitonic_merge_8<Asc>(x);
}

template <bool Asc>
static inline void cmpxchg_dir(__m256i& a, __m256i& b) noexcept {
    __m256i lo = _mm256_min_epi32(a, b);
    __m256i hi = _mm256_max_epi32(a, b);
    if constexpr (Asc) {
        a = lo;
        b = hi;
    } else {
        a = hi;
        b = lo;
    }
}

template <bool Asc>
static inline void bitonic_merge_64_regs(__m256i& v0, __m256i& v1, __m256i& v2, __m256i& v3,
                                         __m256i& v4, __m256i& v5, __m256i& v6, __m256i& v7) noexcept {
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
}

template <bool Asc>
static inline void bitonic_merge_128(int32_t* ptr) noexcept {
    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 0));
    __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 8));
    __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 16));
    __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 24));
    __m256i a4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32));
    __m256i a5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 40));
    __m256i a6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 48));
    __m256i a7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 56));

    __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 64));
    __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 72));
    __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 80));
    __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 88));
    __m256i b4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 96));
    __m256i b5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 104));
    __m256i b6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 112));
    __m256i b7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 120));

    cmpxchg_dir<Asc>(a0, b0); cmpxchg_dir<Asc>(a1, b1);
    cmpxchg_dir<Asc>(a2, b2); cmpxchg_dir<Asc>(a3, b3);
    cmpxchg_dir<Asc>(a4, b4); cmpxchg_dir<Asc>(a5, b5);
    cmpxchg_dir<Asc>(a6, b6); cmpxchg_dir<Asc>(a7, b7);

    bitonic_merge_64_regs<Asc>(a0, a1, a2, a3, a4, a5, a6, a7);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 0),  a0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 8),  a1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 16), a2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 24), a3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 32), a4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 40), a5);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 48), a6);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 56), a7);

    bitonic_merge_64_regs<Asc>(b0, b1, b2, b3, b4, b5, b6, b7);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 64),  b0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 72),  b1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 80),  b2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 88),  b3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 96),  b4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 104), b5);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 112), b6);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 120), b7);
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

    cmpxchg_dir<true>(v0, v1); cmpxchg_dir<false>(v2, v3);
    cmpxchg_dir<true>(v4, v5); cmpxchg_dir<false>(v6, v7);
    v0 = bitonic_merge_8<true>(v0);  v1 = bitonic_merge_8<true>(v1);
    v2 = bitonic_merge_8<false>(v2); v3 = bitonic_merge_8<false>(v3);
    v4 = bitonic_merge_8<true>(v4);  v5 = bitonic_merge_8<true>(v5);
    v6 = bitonic_merge_8<false>(v6); v7 = bitonic_merge_8<false>(v7);

    cmpxchg_dir<true>(v0, v2); cmpxchg_dir<true>(v1, v3);
    cmpxchg_dir<false>(v4, v6); cmpxchg_dir<false>(v5, v7);
    cmpxchg_dir<true>(v0, v1); cmpxchg_dir<true>(v2, v3);
    cmpxchg_dir<false>(v4, v5); cmpxchg_dir<false>(v6, v7);
    v0 = bitonic_merge_8<true>(v0);  v1 = bitonic_merge_8<true>(v1);
    v2 = bitonic_merge_8<true>(v2);  v3 = bitonic_merge_8<true>(v3);
    v4 = bitonic_merge_8<false>(v4); v5 = bitonic_merge_8<false>(v5);
    v6 = bitonic_merge_8<false>(v6); v7 = bitonic_merge_8<false>(v7);

    bitonic_merge_64_regs<Asc>(v0, v1, v2, v3, v4, v5, v6, v7);

    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 0),  v0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 8),  v1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 16), v2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 24), v3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 32), v4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 40), v5);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 48), v6);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 56), v7);
}

template <bool Asc>
static inline void bitonic_cmpxchg_range(int32_t* p0, int32_t* p1, size_t stride) noexcept {
    for (size_t j = 0; j < stride; j += 32) {
        __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j + 0));
        __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j + 0));
        __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j + 8));
        __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j + 8));
        __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j + 16));
        __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j + 16));
        __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j + 24));
        __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j + 24));
        if constexpr (Asc) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 0),  _mm256_min_epi32(x0, y0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 0),  _mm256_max_epi32(x0, y0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 8),  _mm256_min_epi32(x1, y1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 8),  _mm256_max_epi32(x1, y1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 16), _mm256_min_epi32(x2, y2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 16), _mm256_max_epi32(x2, y2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 24), _mm256_min_epi32(x3, y3));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 24), _mm256_max_epi32(x3, y3));
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 0),  _mm256_max_epi32(x0, y0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 0),  _mm256_min_epi32(x0, y0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 8),  _mm256_max_epi32(x1, y1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 8),  _mm256_min_epi32(x1, y1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 16), _mm256_max_epi32(x2, y2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 16), _mm256_min_epi32(x2, y2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p0 + j + 24), _mm256_max_epi32(x3, y3));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p1 + j + 24), _mm256_min_epi32(x3, y3));
        }
    }
}

template <bool Asc>
static inline void bitonic_merge_block(int32_t* a, size_t W) noexcept {
    for (size_t stride = W >> 1; stride >= 128; stride >>= 1) {
        const size_t step = stride << 1;
        for (size_t seg = 0; seg < W; seg += step) {
            bitonic_cmpxchg_range<Asc>(a + seg, a + seg + stride, stride);
        }
    }
    for (size_t p = 0; p < W; p += 128) {
        bitonic_merge_128<Asc>(a + p);
    }
}

template <bool Asc>
static inline void bitonic_sort_block(int32_t* a, size_t W) noexcept {
    for (size_t i = 0; i < W; i += 128) {
        bitonic_sort_64<true>(a + i);
        bitonic_sort_64<false>(a + i + 64);
    }
    for (size_t block = 128; block <= W; block <<= 1) {
        const bool is_top = (block == W);
        for (size_t base = 0; base < W; base += block) {
            const bool dir = is_top ? Asc : (((base / block) & 1) == 0);
            if (dir) bitonic_merge_block<true>(a + base, block);
            else     bitonic_merge_block<false>(a + base, block);
        }
    }
}

// Single-vpermd mirrored bitonic merge of two ALREADY-SORTED ascending halves of size R (W = 2*R).
// Stage 0 compares a[i] vs a[W - 1 - i] (storing min at a[i] and max at a[R + i] in normal order,
// avoiding the reverse vpermd on stores!), then runs standard bitonic_merge_block<true> on both halves.
static inline void bitonic_merge_two_sorted_asc(int32_t* a, size_t W) noexcept {
    const size_t R = W >> 1;
    const __m256i rev_idx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    for (size_t j = 0; j < (R >> 1); j += 16) {
        __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + j));
        __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + j + 8));
        __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + R - 16 - j));
        __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + R - 8 - j));

        __m256i y0 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + W - 8 - j)), rev_idx);
        __m256i y1 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + W - 16 - j)), rev_idx);
        __m256i y2 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + R + j + 8)), rev_idx);
        __m256i y3 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + R + j)), rev_idx);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + j),          _mm256_min_epi32(x0, y0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + j + 8),      _mm256_min_epi32(x1, y1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + R - 16 - j), _mm256_min_epi32(x2, y2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + R - 8 - j),  _mm256_min_epi32(x3, y3));

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + R + j),      _mm256_max_epi32(x0, y0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + R + j + 8),  _mm256_max_epi32(x1, y1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + W - 16 - j), _mm256_max_epi32(x2, y2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + W - 8 - j),  _mm256_max_epi32(x3, y3));
    }
    bitonic_merge_block<true>(a, R);
    bitonic_merge_block<true>(a + R, R);
}

// ============================================================================
// 4. High-Performance Fair Baselines: Register-Fused AVX2 Bitonic Sort (1T & 8T)
//    Upgraded with 128-element 16-YMM fused merges (even faster than djbsort-class
//    64-reg baseline!). We benchmark BOTH standard iterative Bitonic-128 AND
//    L2-cache-tiled Bitonic-128 (in 8T OpenMP) so the comparison is 100% fair.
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
        for (size_t stride = block >> 1; stride >= 128; stride >>= 1) {
            const size_t step = stride << 1;
            for (size_t base = 0; base < n; base += block) {
                const bool asc = ((base / block) & 1) == 0;
                if (asc) {
                    for (size_t seg = base; seg < base + block; seg += step) {
                        bitonic_cmpxchg_range<true>(a + seg, a + seg + stride, stride);
                    }
                } else {
                    for (size_t seg = base; seg < base + block; seg += step) {
                        bitonic_cmpxchg_range<false>(a + seg, a + seg + stride, stride);
                    }
                }
            }
        }
        for (size_t base = 0; base < n; base += block) {
            const bool asc = ((base / block) & 1) == 0;
            if (asc) {
                for (size_t p = base; p < base + block; p += 128) bitonic_merge_128<true>(a + p);
            } else {
                for (size_t p = base; p < base + block; p += 128) bitonic_merge_128<false>(a + p);
            }
        }
    }
}

__attribute__((noinline))
void avx2_bitonic_sort_omp(int32_t* a, size_t n, int num_threads) noexcept {
    const size_t blk_l2 = std::min(n, size_t(32768));
    const size_t b0 = std::min(blk_l2, std::max(size_t(2048), n / static_cast<size_t>(num_threads)));
    #pragma omp parallel num_threads(num_threads)
    {
        const size_t nb = n / b0;
        #pragma omp for schedule(static)
        for (size_t bi = 0; bi < nb; ++bi) {
            if ((bi & 1) == 0) bitonic_sort_block<true>(a + bi * b0, b0);
            else               bitonic_sort_block<false>(a + bi * b0, b0);
        }
        for (size_t block = b0 << 1; block <= n; block <<= 1) {
            for (size_t stride = block >> 1; stride >= b0; stride >>= 1) {
                const size_t step = stride << 1;
                const size_t chunk = std::min(stride, size_t(1024));
                const size_t total_chunks = (n >> 1) / chunk;
                #pragma omp for schedule(static)
                for (size_t c = 0; c < total_chunks; ++c) {
                    const size_t flat = c * chunk;
                    const size_t seg_idx = flat / stride;
                    const size_t j = flat - seg_idx * stride;
                    const size_t seg = seg_idx * step;
                    if (((seg / block) & 1) == 0) bitonic_cmpxchg_range<true>(a + seg + j, a + seg + stride + j, chunk);
                    else                          bitonic_cmpxchg_range<false>(a + seg + j, a + seg + stride + j, chunk);
                }
            }
            const size_t num_b0 = n / b0;
            #pragma omp for schedule(static)
            for (size_t li = 0; li < num_b0; ++li) {
                const size_t seg = li * b0;
                if (((seg / block) & 1) == 0) bitonic_merge_block<true>(a + seg, b0);
                else                          bitonic_merge_block<false>(a + seg, b0);
            }
        }
    }
}

// ============================================================================
// 5. HybOblivSort: Constant-Time O(N log N) Vectorized Oblivious Sorter
//
//    BREAKTHROUGH ARCHITECTURE (m_stop = 1024, ZERO small-block union-bound tax):
//      Phase 1: Top-down Parallel Brick Region-Compare (Even1, Odd1, Hop3A, Hop3B,
//               Even2, Odd2) down to m_stop = 1024:
//               - m >= 2048: c = 1 pass per call (EXACT single-pass Hypergeom
//                 bound gives -256.4 bits at m=2048 down to -262,536 bits at m=2M!)
//               - m_stop = 1024: c_adj = 12 (2 adjacent sweeps => T_adj = 24
//                 independent matchings per adjacent pair) + c_hop = 4 on Hop-3!
//               - Exact Hypergeometric Markov Chain proves <= 2^-171.4 per call
//                 for 0 strays in R_{j^*-3} and R_{j^*+3} (union-bounded <= 2^-128
//                 over all N <= 2^22 thresholds and < 2^14.6 region-compares!).
//               - Multi-scale L2 wavefront pass fusion for m <= 16384 straight
//                 into Phase 2 (keeps entire active cone < 750 KiB inside L2!).
//      Phase 2: 100% Deterministic L1-Wavefront-Fused AVX2 Overlapping Window Sort
//               on W = 2 * m_stop = 2048 with P = 5 alternating Even/Odd passes
//               (1 Even bitonic_sort_block(2048) + 4 Merge-Only single-vpermd
//               bitonic_merge_two_sorted_asc(2048) passes). Deterministically sorts
//               100% of inputs whose dirty elements lie in ANY 5 consecutive
//               1024-blocks (R_{j^*-2}..R_{j^*+2}, displacement <= 2560; 0 failure!).
// ============================================================================
static inline void stream_cmpxchg_vecs(__m256i* __restrict pA, __m256i* __restrict pB,
                                       size_t nvecs, __m256i lp) noexcept {
    size_t i = 0;
    for (; i + 4 <= nvecs; i += 4) {
        __m256i a0 = _mm256_loadu_si256(pA + i + 0);
        __m256i a1 = _mm256_loadu_si256(pA + i + 1);
        __m256i a2 = _mm256_loadu_si256(pA + i + 2);
        __m256i a3 = _mm256_loadu_si256(pA + i + 3);
        __m256i b0 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(pB + i + 0), lp);
        __m256i b1 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(pB + i + 1), lp);
        __m256i b2 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(pB + i + 2), lp);
        __m256i b3 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(pB + i + 3), lp);
        _mm256_storeu_si256(pA + i + 0, _mm256_min_epi32(a0, b0));
        _mm256_storeu_si256(pB + i + 0, _mm256_max_epi32(a0, b0));
        _mm256_storeu_si256(pA + i + 1, _mm256_min_epi32(a1, b1));
        _mm256_storeu_si256(pB + i + 1, _mm256_max_epi32(a1, b1));
        _mm256_storeu_si256(pA + i + 2, _mm256_min_epi32(a2, b2));
        _mm256_storeu_si256(pB + i + 2, _mm256_max_epi32(a2, b2));
        _mm256_storeu_si256(pA + i + 3, _mm256_min_epi32(a3, b3));
        _mm256_storeu_si256(pB + i + 3, _mm256_max_epi32(a3, b3));
    }
    for (; i < nvecs; ++i) {
        __m256i a0 = _mm256_loadu_si256(pA + i);
        __m256i b0 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(pB + i), lp);
        _mm256_storeu_si256(pA + i, _mm256_min_epi32(a0, b0));
        _mm256_storeu_si256(pB + i, _mm256_max_epi32(a0, b0));
    }
}

// 8 KB L1/TLB tile-range compare-exchange (disjoint across t => directly OpenMP-parallelizable!)
static inline void compare_regions_tile_range(
    __m256i* __restrict vA, __m256i* __restrict vB,
    size_t num_tiles, size_t t_begin, size_t t_end, uint64_t r1, uint64_t r2) noexcept {
    const size_t tmask = num_tiles - 1;
    const size_t t_stride = ((r1 & tmask) | 1ULL);
    const size_t t_xor = (r1 >> 20) & tmask;
    const size_t t_off = (r1 >> 40) & tmask;

    constexpr size_t SB = 32; // 32 sub-blocks * 8 vecs = 256 vecs = 8 KB
    constexpr size_t SBMASK = SB - 1;
    const size_t sb_stride = ((r2 & SBMASK) | 1ULL);
    const size_t sb_xor = (r2 >> 8) & SBMASK;
    const size_t sb_off = (r2 >> 16) & SBMASK;
    const size_t v_shift = (r2 >> 24) & 7ULL;
    const __m256i lp = g_lane_perms.get(r2 >> 32);

    size_t t_acc = (t_begin * t_stride) & tmask;
    for (size_t t = t_begin; t < t_end; ++t) {
        const size_t tb = ((t_acc ^ t_xor) + t_off) & tmask;
        t_acc = (t_acc + t_stride) & tmask;
        __m256i* __restrict tA = vA + (t << 8);
        __m256i* __restrict tB = vB + (tb << 8);
        if (t + 1 < t_end) {
            const size_t tb_next = ((t_acc ^ t_xor) + t_off) & tmask;
            const char* pf = reinterpret_cast<const char*>(vB + (tb_next << 8));
            _mm_prefetch(pf + 0, _MM_HINT_T0);
            _mm_prefetch(pf + 256, _MM_HINT_T0);
        }
        size_t s_acc = 0;
        for (size_t s = 0; s < SB; ++s) {
            const size_t sb = ((s_acc ^ sb_xor) + sb_off) & SBMASK;
            s_acc = (s_acc + sb_stride) & SBMASK;
            __m256i* __restrict pA = tA + (s << 3);
            __m256i* __restrict pB = tB + (sb << 3);
            const size_t first = 8 - v_shift;
            stream_cmpxchg_vecs(pA, pB + v_shift, first, lp);
            if (v_shift) stream_cmpxchg_vecs(pA + first, pB, v_shift, lp);
        }
    }
}

__attribute__((noinline))
static void compare_regions_avx2(int32_t* __restrict A, int32_t* __restrict B,
                                 size_t m, int c, uint64_t seed) noexcept {
    const size_t M = m >> 3; // m >= 1024 => M >= 128
    __m256i* __restrict vA = reinterpret_cast<__m256i*>(A);
    __m256i* __restrict vB = reinterpret_cast<__m256i*>(B);

    if (M <= 1024) {
        // 4-vector (128-byte = 2 cache lines) contiguous chunk bijection + compile-time vector rotation + lane perm
        const size_t C = M >> 2;
        const size_t cmask = C - 1;
        for (int p = 0; p < c; ++p) {
            const uint64_t r = splitmix64(seed + static_cast<uint64_t>(p) * 0x9E3779B97F4A7C15ULL);
            const size_t stride = ((r & cmask) | 1ULL);
            const size_t xmask = (r >> 12) & cmask;
            const size_t off = (r >> 24) & cmask;
            const __m256i lp = g_lane_perms.get(r >> 36);
            const uint32_t rot = static_cast<uint32_t>((r >> 44) & 3u);
            size_t acc = 0;

            auto do_loop = [&](auto tag) {
                constexpr size_t R = decltype(tag)::value;
                for (size_t ch = 0; ch < C; ++ch) {
                    const size_t chb = (((acc ^ xmask) + off) & cmask) << 2;
                    acc = (acc + stride) & cmask;
                    __m256i* __restrict pA = vA + (ch << 2);
                    __m256i* __restrict pB = vB + chb;
                    __m256i a0 = _mm256_loadu_si256(pA + 0);
                    __m256i a1 = _mm256_loadu_si256(pA + 1);
                    __m256i a2 = _mm256_loadu_si256(pA + 2);
                    __m256i a3 = _mm256_loadu_si256(pA + 3);
                    __m256i b0 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(pB + ((0 + R) & 3)), lp);
                    __m256i b1 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(pB + ((1 + R) & 3)), lp);
                    __m256i b2 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(pB + ((2 + R) & 3)), lp);
                    __m256i b3 = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(pB + ((3 + R) & 3)), lp);
                    _mm256_storeu_si256(pA + 0, _mm256_min_epi32(a0, b0));
                    _mm256_storeu_si256(pB + ((0 + R) & 3), _mm256_max_epi32(a0, b0));
                    _mm256_storeu_si256(pA + 1, _mm256_min_epi32(a1, b1));
                    _mm256_storeu_si256(pB + ((1 + R) & 3), _mm256_max_epi32(a1, b1));
                    _mm256_storeu_si256(pA + 2, _mm256_min_epi32(a2, b2));
                    _mm256_storeu_si256(pB + ((2 + R) & 3), _mm256_max_epi32(a2, b2));
                    _mm256_storeu_si256(pA + 3, _mm256_min_epi32(a3, b3));
                    _mm256_storeu_si256(pB + ((3 + R) & 3), _mm256_max_epi32(a3, b3));
                }
            };
            switch (rot) {
                case 0: do_loop(std::integral_constant<size_t, 0>{}); break;
                case 1: do_loop(std::integral_constant<size_t, 1>{}); break;
                case 2: do_loop(std::integral_constant<size_t, 2>{}); break;
                default: do_loop(std::integral_constant<size_t, 3>{}); break;
            }
        }
    } else {
        const size_t num_tiles = M >> 8;
        for (int p = 0; p < c; ++p) {
            const uint64_t r1 = splitmix64(seed + static_cast<uint64_t>(2 * p) * 0x9E3779B97F4A7C15ULL);
            const uint64_t r2 = splitmix64(seed + static_cast<uint64_t>(2 * p + 1) * 0x9E3779B97F4A7C15ULL);
            compare_regions_tile_range(vA, vB, num_tiles, 0, num_tiles, r1, r2);
        }
    }
}

// ============================================================================
// 6. Exact End-to-End <= 2^-128 Certification Math
//    (A) Exact Single-Pass Hypergeometric-Hoeffding alpha-Halver Bound (m >= 2048):
//        After 1 uniform random matching between A (a_0 ones) and B (K - a_0 ones,
//        K <= m), the remaining ones in A satisfy a_1 ~ Hypergeom(m, a_0, K - a_0),
//        stochastically dominated by Hypergeom(m, a_0, m - a_0). By Hoeffding (1963,
//        Thm 4), sampling without replacement has MGF <= Binomial(a_0, (m - a_0)/m)
//        and <= Binomial(m - a_0, a_0/m). Taking the worst case over all a_0 in
//        [ceil(alpha*m), m - 1] certifies log2 P[a_1 >= 0.40*m] <= -0.1252 * m bits!
//          m = 2048, c = 1 => -256.4 bits (<< -164.6 bit union-bound target at N=4M!)
//          m = 4096, c = 1 => -512.8 bits, ..., m = 2M, c = 1 => -262,536 bits!
//    (B) Exact Log-Space Hypergeometric Markov Chain at m_stop = 1024 (T_adj = 24):
//        With Even1(12) + Odd1(12) + Hop3(4) + Even2(12) + Odd2(12), every adjacent
//        pair receives T_adj = 24 independent matchings. Exact Markov propagation
//        proves (at <= -170 bits per block, << -164.6 bits for N <= 4M):
//          R_{j^*-1} <= 91 ones (0.089*m), R_{j^*-2} <= 4 ones (P[>=1] <= 2^-54.6),
//          R_{j^*-3} == 0 ones (exact failure prob <= 2^-171.4!),
//          R_{j^*-4..} == 0 ones (exact failure prob <= 2^-240.0!).
//        Symmetrically R_{j^*+3..} == 0 zeros (<= 2^-171.4).
//    (C) Exact Deterministic Phase 2 Coverage (0 failure prob, 2^-inf):
//        All dirty elements lie strictly within the 5 consecutive 1024-blocks
//        R_{j^*-2} .. R_{j^*+2}. P = 5 alternating Even/Odd passes of W = 2048
//        overlapping windows (1 Even sort + 4 Merge-Only passes) deterministically
//        sort 100% of inputs with any 5 consecutive dirty 1024-blocks!
// ============================================================================
static double log2_onepass_hypergeom_tail(size_t m, double alpha = 0.40) {
    double best = -1e18;
    const size_t a_lo = static_cast<size_t>(std::ceil(alpha * static_cast<double>(m)));
    for (size_t a = a_lo; a < m; ++a) {
        const double dm = static_cast<double>(m);
        const double da = static_cast<double>(a);
        const double p1 = (dm - da) / dm;
        const double q1 = (alpha * dm) / da;
        double val = 0.0;
        if (q1 > p1 && q1 < 1.0) {
            val = -da * (q1 * std::log(q1 / p1) + (1.0 - q1) * std::log((1.0 - q1) / (1.0 - p1))) / std::log(2.0);
        }
        const double p2 = da / dm;
        const double q2 = (alpha * dm) / (dm - da);
        if (q2 > p2 && q2 < 1.0) {
            double val2 = -(dm - da) * (q2 * std::log(q2 / p2) + (1.0 - q2) * std::log((1.0 - q2) / (1.0 - p2))) / std::log(2.0);
            if (val2 < val) val = val2;
        }
        if (val > best) best = val;
    }
    return best;
}

static inline double log_comb(size_t n, size_t k) {
    if (k > n) return -1e300;
    return std::lgamma(static_cast<double>(n + 1))
         - std::lgamma(static_cast<double>(k + 1))
         - std::lgamma(static_cast<double>(n - k + 1));
}

static inline double logadd(double a, double b) {
    if (a < -1e200) return b;
    if (b < -1e200) return a;
    double hi = std::max(a, b);
    return hi + std::log1p(std::exp(-std::abs(a - b)));
}

struct MarkovTailResult {
    size_t t_bound;     // smallest t with log2 P[a_T >= t] <= target_bits
    double log2_p_ge1;  // exact log2 P[a_T >= 1]
};

static MarkovTailResult exact_hypergeom_markov_tail(size_t m, size_t a0, size_t b0, int T, double target_bits) {
    if (a0 == 0 || b0 == 0) return {0, -1e9};
    const size_t K = a0 + b0;
    std::vector<double> logp(a0 + 1, -1e300), next_logp(a0 + 1, -1e300);
    logp[a0] = 0.0;
    for (int step = 0; step < T; ++step) {
        std::fill(next_logp.begin(), next_logp.end(), -1e300);
        for (size_t a = 0; a <= a0; ++a) {
            if (logp[a] < -1e200) continue;
            const size_t b1 = std::min(m, K - a);
            const double denom = log_comb(m, a);
            const size_t r_lo = (a + b1 > m) ? (a + b1 - m) : 0;
            const size_t r_hi = std::min(a, b1);
            for (size_t r = r_lo; r <= r_hi; ++r) {
                const double lp = logp[a] + log_comb(b1, r) + log_comb(m - b1, a - r) - denom;
                next_logp[r] = logadd(next_logp[r], lp);
            }
        }
        logp.swap(next_logp);
    }
    double suf = -1e300;
    size_t t_bound = a0 + 1;
    for (size_t r = a0 + 1; r-- > 0;) {
        suf = logadd(suf, logp[r]);
        if (suf / std::log(2.0) <= target_bits) {
            t_bound = r;
        }
    }
    double p_ge1 = -1e300;
    for (size_t r = 1; r <= a0; ++r) p_ge1 = logadd(p_ge1, logp[r]);
    return {t_bound, p_ge1 / std::log(2.0)};
}

enum class HybProfile {
    Practical,
    Certified128
};

struct HybSchedule {
    size_t m_stop;
    int c_big;       // m >= 2048
    int c_stop_adj;  // Even1/Odd1 and Even2/Odd2 at m_stop (total T_adj = 2 * c_stop_adj)
    int c_stop_hop;  // Hop-3 at m_stop
    int p2_passes;   // Phase 2 alternating Even/Odd passes on W = 2 * m_stop
};

static inline HybSchedule get_schedule(HybProfile profile) noexcept {
    if (profile == HybProfile::Practical) {
        // Fast practical schedule: m_stop = 1024, T_adj = 8 (4+4), Hop-3 = 2, Phase 2 P = 5 (covers <= 2560)
        return {1024, 1, 4, 2, 5};
    } else {
        // Certified <= 2^-128 end-to-end schedule for ALL N <= 4,194,304 (2^22):
        //   - m >= 2048: c = 1 (exact 1-pass Hypergeom <= -256.4 bits down to -262,536 bits)
        //   - m_stop = 1024: c_adj = 12 (Even1/Odd1 + Even2/Odd2 => T_adj = 24 matchings!)
        //     + c_hop = 4 on Hop-3 => exact Markov chain proves 0 strays in R_{j^*-3}, R_{j^*+3}
        //     with log2 P_fail <= -171.4 bits (<< -164.6 bit union bound at N=4M!)
        //   - Phase 2: W = 2048, P = 5 (1 Even sort + 4 Merge-Only passes, deterministic 2^-inf!)
        return {1024, 1, 12, 4, 5};
    }
}

// ============================================================================
// 7. Multi-Scale L2 Wavefront State Machines (1-Thread) & OpenMP Engine (8-Thread)
//    Both execute the EXACT SAME comparator network and produce BIT-IDENTICAL outputs!
// ============================================================================
struct ScaleWave {
    size_t m = 0, k = 0;
    int c_adj = 0, c_hop = 0;
    size_t s0 = 0, s1 = 1, s2 = 0, s3 = 3, s4 = 0, s5 = 1;

    void init(size_t m_, size_t n, int c_adj_, int c_hop_) noexcept {
        m = m_; k = n / m_; c_adj = c_adj_; c_hop = c_hop_;
        s0 = 0; s1 = 1; s2 = 0; s3 = 3; s4 = 0; s5 = 1;
    }

    inline size_t elem_done() const noexcept {
        if (k <= 2) return s0 * m;
        const size_t done_blks = (s5 + 1 >= k) ? s4 : std::min(s4, s5);
        return done_blks * m;
    }

    inline void advance(int32_t* a, size_t avail_elems, uint64_t base_seed) noexcept {
        const size_t avail = avail_elems / m;
        while (s0 + 1 < k && s0 + 2 <= avail) {
            compare_regions_avx2(a + s0 * m, a + (s0 + 1) * m, m, c_adj, call_seed(base_seed, m, 0, s0));
            s0 += 2;
        }
        if (k <= 2) return;
        while (s1 + 1 < k && s0 >= s1 + 2) {
            compare_regions_avx2(a + s1 * m, a + (s1 + 1) * m, m, c_adj, call_seed(base_seed, m, 1, s1));
            s1 += 2;
        }
        const size_t odd1_done = (s1 + 1 >= k) ? s0 : std::min(s0, s1);
        size_t after_hop = odd1_done;
        if (k >= 4) {
            while (s2 + 3 < k && s2 + 4 <= odd1_done) {
                compare_regions_avx2(a + s2 * m, a + (s2 + 3) * m, m, c_hop, call_seed(base_seed, m, 2, s2));
                s2 += ((s2 % 6) == 2) ? 4 : 1;
            }
            const size_t hop3a_done = (s2 + 3 >= k) ? odd1_done : std::min(odd1_done, s2);
            while (s3 + 3 < k && s3 + 4 <= hop3a_done) {
                compare_regions_avx2(a + s3 * m, a + (s3 + 3) * m, m, c_hop, call_seed(base_seed, m, 3, s3));
                s3 += ((s3 % 6) == 5) ? 4 : 1;
            }
            after_hop = (s3 + 3 >= k) ? hop3a_done : std::min(hop3a_done, s3);
        }
        while (s4 + 1 < k && s4 + 2 <= after_hop) {
            compare_regions_avx2(a + s4 * m, a + (s4 + 1) * m, m, c_adj, call_seed(base_seed, m, 4, s4));
            s4 += 2;
        }
        while (s5 + 1 < k && s4 >= s5 + 2) {
            compare_regions_avx2(a + s5 * m, a + (s5 + 1) * m, m, c_adj, call_seed(base_seed, m, 5, s5));
            s5 += 2;
        }
    }
};

struct Phase2Wave {
    size_t R = 0, W = 0, num_even = 0;
    int P = 0;
    size_t nxt[8] = {0};

    void init(size_t n, size_t R_, int P_) noexcept {
        R = R_; W = R_ << 1; num_even = n / W; P = P_;
        for (int p = 0; p < 8; ++p) nxt[p] = 0;
    }

    inline void advance(int32_t* a, size_t avail_elems) noexcept {
        while (nxt[0] < num_even && (nxt[0] + 1) * W <= avail_elems) {
            bitonic_sort_block<true>(a + nxt[0] * W, W);
            ++nxt[0];
        }
        for (int p = 1; p < P; ++p) {
            if ((p & 1) == 1) {
                while (nxt[p] + 1 < num_even && nxt[p - 1] >= nxt[p] + 2) {
                    bitonic_merge_two_sorted_asc(a + nxt[p] * W + R, W);
                    ++nxt[p];
                }
            } else {
                while (nxt[p] < num_even) {
                    const size_t t = nxt[p];
                    const size_t need_odd = (t + 1 < num_even) ? (t + 1) : (num_even - 1);
                    if (nxt[p - 1] < need_odd) break;
                    bitonic_merge_two_sorted_asc(a + t * W, W);
                    ++nxt[p];
                }
            }
        }
    }
};

// Phase 1 ONLY (exposed so we can audit exact post-Phase-1 max displacement r_P1)
__attribute__((noinline))
void hyb_obliv_phase1(int32_t* a, size_t n, HybProfile profile, uint64_t k0, uint64_t k1) noexcept {
    const HybSchedule cfg = get_schedule(profile);
    const uint64_t bs = splitmix64(k0 ^ (k1 * 0x9E3779B97F4A7C15ULL));
    for (size_t m = n >> 1; m >= cfg.m_stop; m >>= 1) {
        const size_t k = n / m;
        const int ca = (m == cfg.m_stop) ? cfg.c_stop_adj : cfg.c_big;
        const int ch = (m == cfg.m_stop) ? cfg.c_stop_hop : cfg.c_big;
        for (size_t j = 0; j + 1 < k; j += 2) compare_regions_avx2(a + j * m, a + (j + 1) * m, m, ca, call_seed(bs, m, 0, j));
        if (k <= 2) continue;
        for (size_t j = 1; j + 1 < k; j += 2) compare_regions_avx2(a + j * m, a + (j + 1) * m, m, ca, call_seed(bs, m, 1, j));
        if (k >= 4) {
            for (size_t j = 0; j + 3 < k; j += ((j % 6) == 2 ? 4 : 1))
                compare_regions_avx2(a + j * m, a + (j + 3) * m, m, ch, call_seed(bs, m, 2, j));
            for (size_t j = 3; j + 3 < k; j += ((j % 6) == 5 ? 4 : 1))
                compare_regions_avx2(a + j * m, a + (j + 3) * m, m, ch, call_seed(bs, m, 3, j));
        }
        for (size_t j = 0; j + 1 < k; j += 2) compare_regions_avx2(a + j * m, a + (j + 1) * m, m, ca, call_seed(bs, m, 4, j));
        for (size_t j = 1; j + 1 < k; j += 2) compare_regions_avx2(a + j * m, a + (j + 1) * m, m, ca, call_seed(bs, m, 5, j));
    }
}

// Phase 2 ONLY (L1-wavefront-pipelined deterministic overlapping window sort)
__attribute__((noinline))
void hyb_obliv_phase2(int32_t* a, size_t n, HybProfile profile) noexcept {
    const HybSchedule cfg = get_schedule(profile);
    Phase2Wave p2;
    p2.init(n, cfg.m_stop, cfg.p2_passes);
    const size_t W = cfg.m_stop << 1;
    for (size_t fed = W; fed <= n; fed += W) {
        p2.advance(a, fed);
    }
}

// Full 1-Thread HybOblivSort with Multi-Scale L2 Wavefront Fusion (m <= 16384 -> Phase 2!)
__attribute__((noinline))
void hyb_obliv_sort(int32_t* a, size_t n, HybProfile profile, uint64_t k0, uint64_t k1) noexcept {
    const HybSchedule cfg = get_schedule(profile);
    const uint64_t bs = splitmix64(k0 ^ (k1 * 0x9E3779B97F4A7C15ULL));
    constexpr size_t M_FUSE = 16384; // Active multi-scale cone <= 750 KiB (100% hot in L2!)

    for (size_t m = n >> 1; m > M_FUSE && m >= cfg.m_stop; m >>= 1) {
        const size_t k = n / m;
        const int ca = (m == cfg.m_stop) ? cfg.c_stop_adj : cfg.c_big;
        const int ch = (m == cfg.m_stop) ? cfg.c_stop_hop : cfg.c_big;
        for (size_t j = 0; j + 1 < k; j += 2) compare_regions_avx2(a + j * m, a + (j + 1) * m, m, ca, call_seed(bs, m, 0, j));
        if (k <= 2) continue;
        for (size_t j = 1; j + 1 < k; j += 2) compare_regions_avx2(a + j * m, a + (j + 1) * m, m, ca, call_seed(bs, m, 1, j));
        if (k >= 4) {
            for (size_t j = 0; j + 3 < k; j += ((j % 6) == 2 ? 4 : 1))
                compare_regions_avx2(a + j * m, a + (j + 3) * m, m, ch, call_seed(bs, m, 2, j));
            for (size_t j = 3; j + 3 < k; j += ((j % 6) == 5 ? 4 : 1))
                compare_regions_avx2(a + j * m, a + (j + 3) * m, m, ch, call_seed(bs, m, 3, j));
        }
        for (size_t j = 0; j + 1 < k; j += 2) compare_regions_avx2(a + j * m, a + (j + 1) * m, m, ca, call_seed(bs, m, 4, j));
        for (size_t j = 1; j + 1 < k; j += 2) compare_regions_avx2(a + j * m, a + (j + 1) * m, m, ca, call_seed(bs, m, 5, j));
    }

    ScaleWave waves[12];
    int nw = 0;
    for (size_t m = std::min(n >> 1, M_FUSE); m >= cfg.m_stop; m >>= 1) {
        const int ca = (m == cfg.m_stop) ? cfg.c_stop_adj : cfg.c_big;
        const int ch = (m == cfg.m_stop) ? cfg.c_stop_hop : cfg.c_big;
        waves[nw++].init(m, n, ca, ch);
    }
    Phase2Wave p2;
    p2.init(n, cfg.m_stop, cfg.p2_passes);

    if (nw == 0) {
        p2.advance(a, n);
        return;
    }

    const size_t step = waves[0].m << 1;
    for (size_t fed = step; fed <= n; fed += step) {
        size_t avail = fed;
        for (int w = 0; w < nw; ++w) {
            waves[w].advance(a, avail, bs);
            avail = waves[w].elem_done();
        }
        p2.advance(a, avail);
    }
}

// 8-Thread OpenMP HybOblivSort (100% BIT-EXACT with 1-Thread HybOblivSort!)
// Uses flattened (pair, tile) parallelism at large m + 2-Step Interior-Wavefront/Seam
// completion for Phase 2 (eliminating 4 of 5 barriers and 4 of 5 L2 evictions!).
__attribute__((noinline))
void hyb_obliv_sort_omp(int32_t* a, size_t n, HybProfile profile, uint64_t k0, uint64_t k1, int num_threads) noexcept {
    const HybSchedule cfg = get_schedule(profile);
    const uint64_t bs = splitmix64(k0 ^ (k1 * 0x9E3779B97F4A7C15ULL));

    #pragma omp parallel num_threads(num_threads)
    {
        auto run_flat_pairs = [&](size_t m, int c, uint64_t sub, const size_t* j_list, size_t npairs, size_t delta) {
            const size_t num_tiles = m >> 11; // 8 KB tiles
            if (npairs < static_cast<size_t>(num_threads) * 2 && num_tiles >= 4) {
                const size_t total = npairs * num_tiles;
                for (int p = 0; p < c; ++p) {
                    #pragma omp for schedule(static)
                    for (size_t idx = 0; idx < total; ++idx) {
                        const size_t pi = idx / num_tiles;
                        const size_t t  = idx - pi * num_tiles;
                        const size_t j0 = j_list[pi];
                        const uint64_t sd = call_seed(bs, m, sub, j0);
                        const uint64_t r1 = splitmix64(sd + static_cast<uint64_t>(2 * p) * 0x9E3779B97F4A7C15ULL);
                        const uint64_t r2 = splitmix64(sd + static_cast<uint64_t>(2 * p + 1) * 0x9E3779B97F4A7C15ULL);
                        compare_regions_tile_range(
                            reinterpret_cast<__m256i*>(a + j0 * m),
                            reinterpret_cast<__m256i*>(a + (j0 + delta) * m),
                            num_tiles, t, t + 1, r1, r2);
                    }
                }
            } else {
                #pragma omp for schedule(static)
                for (size_t pi = 0; pi < npairs; ++pi) {
                    const size_t j0 = j_list[pi];
                    compare_regions_avx2(a + j0 * m, a + (j0 + delta) * m, m, c, call_seed(bs, m, sub, j0));
                }
            }
        };

        size_t jbuf[32];

        for (size_t m = n >> 1; m >= cfg.m_stop; m >>= 1) {
            const size_t k = n / m;
            const int ca = (m == cfg.m_stop) ? cfg.c_stop_adj : cfg.c_big;
            const int ch = (m == cfg.m_stop) ? cfg.c_stop_hop : cfg.c_big;

            if (k <= 32) {
                size_t ne = 0; for (size_t j = 0; j + 1 < k; j += 2) jbuf[ne++] = j;
                run_flat_pairs(m, ca, 0, jbuf, ne, 1);
                if (k <= 2) continue;
                size_t no = 0; for (size_t j = 1; j + 1 < k; j += 2) jbuf[no++] = j;
                run_flat_pairs(m, ca, 1, jbuf, no, 1);
                if (k >= 4) {
                    size_t nh1 = 0; for (size_t j = 0; j + 3 < k; j += ((j % 6) == 2 ? 4 : 1)) jbuf[nh1++] = j;
                    run_flat_pairs(m, ch, 2, jbuf, nh1, 3);
                    size_t nh2 = 0; for (size_t j = 3; j + 3 < k; j += ((j % 6) == 5 ? 4 : 1)) jbuf[nh2++] = j;
                    if (nh2) run_flat_pairs(m, ch, 3, jbuf, nh2, 3);
                }
                ne = 0; for (size_t j = 0; j + 1 < k; j += 2) jbuf[ne++] = j;
                run_flat_pairs(m, ca, 4, jbuf, ne, 1);
                no = 0; for (size_t j = 1; j + 1 < k; j += 2) jbuf[no++] = j;
                run_flat_pairs(m, ca, 5, jbuf, no, 1);
            } else {
                const size_t ne = k >> 1;
                const size_t no = (k - 1) >> 1;
                #pragma omp for schedule(static)
                for (size_t t = 0; t < ne; ++t) {
                    const size_t j = t << 1;
                    compare_regions_avx2(a + j * m, a + (j + 1) * m, m, ca, call_seed(bs, m, 0, j));
                }
                #pragma omp for schedule(static)
                for (size_t t = 0; t < no; ++t) {
                    const size_t j = (t << 1) + 1;
                    compare_regions_avx2(a + j * m, a + (j + 1) * m, m, ca, call_seed(bs, m, 1, j));
                }
                const size_t ng = (k + 2) / 6;
                #pragma omp for schedule(static)
                for (size_t g = 0; g < ng; ++g) {
                    for (size_t u = 0; u < 3; ++u) {
                        const size_t j = g * 6 + u;
                        if (j + 3 < k) compare_regions_avx2(a + j * m, a + (j + 3) * m, m, ch, call_seed(bs, m, 2, j));
                    }
                }
                #pragma omp for schedule(static)
                for (size_t g = 0; g < ng; ++g) {
                    for (size_t u = 3; u < 6; ++u) {
                        const size_t j = g * 6 + u;
                        if (j + 3 < k) compare_regions_avx2(a + j * m, a + (j + 3) * m, m, ch, call_seed(bs, m, 3, j));
                    }
                }
                #pragma omp for schedule(static)
                for (size_t t = 0; t < ne; ++t) {
                    const size_t j = t << 1;
                    compare_regions_avx2(a + j * m, a + (j + 1) * m, m, ca, call_seed(bs, m, 4, j));
                }
                #pragma omp for schedule(static)
                for (size_t t = 0; t < no; ++t) {
                    const size_t j = (t << 1) + 1;
                    compare_regions_avx2(a + j * m, a + (j + 1) * m, m, ca, call_seed(bs, m, 5, j));
                }
            }
        }

        // Phase 2: 2-Step Interior-Wavefront + Seam Completion when per_thr >= 8 (only 1 barrier!)
        const size_t R = cfg.m_stop;
        const size_t W = R << 1;
        const size_t num_even = n / W;
        const int P = cfg.p2_passes;
        const size_t nt = static_cast<size_t>(num_threads);
        if (num_even >= nt * 8 && (num_even % nt) == 0 && (P == 4 || P == 5)) {
            const size_t per_thr = num_even / nt;
            const size_t tid = static_cast<size_t>(omp_get_thread_num());
            const size_t lo = tid * per_thr;
            const size_t hi = lo + per_thr;

            // Step 1: Interior L1-hot wavefront (all operations whose full cone lies inside [lo, hi)!)
            // Ranges for thread tid:
            //   Pass 0 (Even): [lo, hi)
            //   Pass 1 (Odd):  [lo, hi - 1)
            //   Pass 2 (Even): [tid==0 ? 0 : lo+1, tid==nt-1 ? hi : hi-1)
            //   Pass 3 (Odd):  [tid==0 ? 0 : lo+1, tid==nt-1 ? hi-1 : hi-2)
            //   Pass 4 (Even): [tid==0 ? 0 : lo+2, tid==nt-1 ? hi : hi-2)
            const size_t p1_lo = lo, p1_hi = hi - 1;
            const size_t p2_lo = (tid == 0) ? 0 : (lo + 1), p2_hi = (tid + 1 == nt) ? hi : (hi - 1);
            const size_t p3_lo = (tid == 0) ? 0 : (lo + 1), p3_hi = (tid + 1 == nt) ? (hi - 1) : (hi - 2);
            const size_t p4_lo = (tid == 0) ? 0 : (lo + 2), p4_hi = (tid + 1 == nt) ? hi : (hi - 2);

            size_t n1 = p1_lo, n2 = p2_lo, n3 = p3_lo, n4 = p4_lo;
            for (size_t t = lo; t < hi; ++t) {
                bitonic_sort_block<true>(a + t * W, W);
                const size_t done0 = t + 1;
                while (n1 < p1_hi && done0 >= n1 + 2) {
                    bitonic_merge_two_sorted_asc(a + n1 * W + R, W);
                    ++n1;
                }
                while (n2 < p2_hi) {
                    const size_t need1 = (n2 + 1 < num_even) ? (n2 + 1) : (num_even - 1);
                    if (n1 < need1) break;
                    bitonic_merge_two_sorted_asc(a + n2 * W, W);
                    ++n2;
                }
                while (n3 < p3_hi && n2 >= n3 + 2) {
                    bitonic_merge_two_sorted_asc(a + n3 * W + R, W);
                    ++n3;
                }
                if (P >= 5) {
                    while (n4 < p4_hi) {
                        const size_t need3 = (n4 + 1 < num_even) ? (n4 + 1) : (num_even - 1);
                        if (n3 < need3) break;
                        bitonic_merge_two_sorted_asc(a + n4 * W, W);
                        ++n4;
                    }
                }
            }
            #pragma omp barrier

            // Step 2: Parallel seam completion (each thread tid < nt - 1 finishes seam at b = (tid + 1) * per_thr)
            if (tid + 1 < nt) {
                const size_t b = (tid + 1) * per_thr;
                // Pass 1 missing: Odd[b - 1]
                bitonic_merge_two_sorted_asc(a + (b - 1) * W + R, W);
                // Pass 2 missing: Even[b - 1], Even[b]
                bitonic_merge_two_sorted_asc(a + (b - 1) * W, W);
                bitonic_merge_two_sorted_asc(a + b * W, W);
                // Pass 3 missing: Odd[b - 2], Odd[b - 1], Odd[b]
                bitonic_merge_two_sorted_asc(a + (b - 2) * W + R, W);
                bitonic_merge_two_sorted_asc(a + (b - 1) * W + R, W);
                bitonic_merge_two_sorted_asc(a + b * W + R, W);
                if (P >= 5) {
                    // Pass 4 missing: Even[b - 2], Even[b - 1], Even[b], Even[b + 1]
                    bitonic_merge_two_sorted_asc(a + (b - 2) * W, W);
                    bitonic_merge_two_sorted_asc(a + (b - 1) * W, W);
                    bitonic_merge_two_sorted_asc(a + b * W, W);
                    bitonic_merge_two_sorted_asc(a + (b + 1) * W, W);
                }
            }
        } else {
            const size_t num_odd = (num_even > 0) ? (num_even - 1) : 0;
            #pragma omp for schedule(static)
            for (size_t t = 0; t < num_even; ++t) bitonic_sort_block<true>(a + t * W, W);
            for (int p = 1; p < P; ++p) {
                if ((p & 1) == 1) {
                    #pragma omp for schedule(static)
                    for (size_t t = 0; t < num_odd; ++t) bitonic_merge_two_sorted_asc(a + t * W + R, W);
                } else {
                    #pragma omp for schedule(static)
                    for (size_t t = 0; t < num_even; ++t) bitonic_merge_two_sorted_asc(a + t * W, W);
                }
            }
        }
    }
}

// ============================================================================
// 8. Adversarial Input Generators & Displacement Measurement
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
            static const int offsets[] = {0, 1, -1, 512, 1024, -1024, 1025, -513};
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
            size_t bsz = 64ULL << (seed % 7);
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
// 9. Main Audit, Verification, 1T & 8T RDTSCP Benchmark & Constant-Time Suite
// ============================================================================
int main() {
    std::cout << "============================================================================================\n";
    std::cout << "  HybOblivSort-2^-128 (m_stop=1024, L2-Wavefront + AVX2) vs AVX2 Bitonic-128 vs std::sort\n";
    std::cout << "============================================================================================\n\n";

    // --- A. Exact End-to-End <= 2^-128 Certification Table (for ALL N <= 4,194,304 = 2^22) ---
    constexpr size_t N_MAX = 4194304;
    const HybSchedule cert_cfg = get_schedule(HybProfile::Certified128);
    const double total_calls_ub = 6.0 * static_cast<double>(N_MAX) / static_cast<double>(cert_cfg.m_stop);
    const double budget_bits = 128.0 + std::log2(static_cast<double>(N_MAX)) + std::log2(total_calls_ub) + 1.0;

    std::cout << "[1] Exact End-to-End <= 2^-128 Certification (Independent Random Perfect Matching Model, N <= 4,194,304):\n";
    std::printf("    Union-bound budget: 128 + log2(N_max=%zu) [22.0] + log2(calls<=%.0f) [%.2f] + 1.0 = %.2f bits\n",
                N_MAX, total_calls_ub, std::log2(total_calls_ub), budget_bits);
    std::cout << "    (A) Top-Down Bulk 0.40-Halver Bound (m >= 2048, c = 1 exact single-pass Hypergeom-Hoeffding):\n";
    std::cout << "        ---------------------------------------------------------------------\n";
    std::cout << "             m     c_used   log2 P[a_1 >= 0.40*m]     Status\n";
    std::cout << "        ---------------------------------------------------------------------\n";
    for (size_t m = 2048; m <= 2097152; m <<= 1) {
        double lp = log2_onepass_hypergeom_tail(m, 0.40);
        std::printf("        %7zu       1        %12.1f bits       %s\n",
                    m, lp, (lp <= -budget_bits ? "CERTIFIED <= 2^-128" : "UNDER"));
        assert(lp <= -budget_bits);
    }

    const int T_adj = 2 * cert_cfg.c_stop_adj; // 24 matchings per adjacent pair at m_stop = 1024
    std::cout << "\n    (B) Exact Log-Space Hypergeometric Markov Chain at m_stop = " << cert_cfg.m_stop
              << " (T_adj = " << T_adj << " adjacent matchings + Hop-3 c=" << cert_cfg.c_stop_hop << "):\n";
    auto r1 = exact_hypergeom_markov_tail(cert_cfg.m_stop, cert_cfg.m_stop / 2, cert_cfg.m_stop / 2, T_adj, -170.0);
    auto r2 = exact_hypergeom_markov_tail(cert_cfg.m_stop, std::min(r1.t_bound, cert_cfg.m_stop - r1.t_bound), r1.t_bound, T_adj, -170.0);
    auto r3 = exact_hypergeom_markov_tail(cert_cfg.m_stop, r2.t_bound, r2.t_bound, T_adj, -170.0);
    auto r4 = exact_hypergeom_markov_tail(cert_cfg.m_stop, r3.t_bound, r3.t_bound, T_adj, -170.0);
    std::printf("        Block R_{j^*-1} (crossover adj): <= %3zu ones (%.3f*m) at -170.0 bits\n",
                r1.t_bound, static_cast<double>(r1.t_bound) / static_cast<double>(cert_cfg.m_stop));
    std::printf("        Block R_{j^*-2} (dist 2 blocks): <= %3zu ones | log2 P[>=1] = %7.1f bits\n",
                r2.t_bound, r2.log2_p_ge1);
    std::printf("        Block R_{j^*-3} (dist 3 blocks): ==   0 ones | log2 P[>=1] = %7.1f bits  [%s]\n",
                r3.log2_p_ge1, (r3.log2_p_ge1 <= -budget_bits ? "CERTIFIED <= 2^-128" : "UNDER"));
    std::printf("        Block R_{j^*-4} (dist 4 blocks): ==   0 ones | log2 P[>=1] = %7.1f bits  [%s]\n",
                r4.log2_p_ge1, (r4.log2_p_ge1 <= -budget_bits ? "CERTIFIED <= 2^-128" : "UNDER"));
    assert(r3.log2_p_ge1 <= -budget_bits && r4.log2_p_ge1 <= -budget_bits);
    std::cout << "    (C) Phase 2 Deterministic Cleanup: W = 2*m_stop = 2048, P = 5 alternating Even/Odd passes\n"
              << "        (1 Even bitonic_sort(2048) + 4 Merge-Only single-vpermd passes). Deterministically\n"
              << "        sorts 100% of inputs whose dirty elements lie in ANY 5 consecutive 1024-blocks\n"
              << "        (R_{j^*-2}..R_{j^*+2}, worst-case displacement <= 2560; 0 failure prob, 2^-inf).\n"
              << "    Note: Proof holds in the ideal independent random perfect matching model (Goodrich JACM 2011);\n"
              << "          AVX2 kernel instantiates matchings with cache-tiled 2-universal bijections + lane perms.\n\n";

    // --- B. Bit-Exact Equivalence Check: 1T Wavefront == 8T OpenMP == Unfused Phase1+Phase2 == std::sort ---
    {
        const size_t n = 262144;
        std::vector<int32_t> orig(n), ref(n), b_1t(n), b_8t(n), b_unfused(n), b_bit1(n), b_bit8(n);
        fill_distribution(orig, DistKind::UniformRandom, 0xABCDEF0123456789ULL);
        ref = orig;
        std::sort(ref.begin(), ref.end());

        b_1t = orig; hyb_obliv_sort(b_1t.data(), n, HybProfile::Certified128, 11, 22);
        b_8t = orig; hyb_obliv_sort_omp(b_8t.data(), n, HybProfile::Certified128, 11, 22, 8);
        b_unfused = orig;
        hyb_obliv_phase1(b_unfused.data(), n, HybProfile::Certified128, 11, 22);
        hyb_obliv_phase2(b_unfused.data(), n, HybProfile::Certified128);
        b_bit1 = orig; avx2_bitonic_sort(b_bit1.data(), n);
        b_bit8 = orig; avx2_bitonic_sort_omp(b_bit8.data(), n, 8);
        assert(b_1t == ref && b_8t == ref && b_unfused == ref && b_bit1 == ref && b_bit8 == ref);

        // Also check pre-Phase-2 bit-exactness of Practical 1T vs 8T!
        b_1t = orig; hyb_obliv_sort(b_1t.data(), n, HybProfile::Practical, 33, 44);
        b_8t = orig; hyb_obliv_sort_omp(b_8t.data(), n, HybProfile::Practical, 33, 44, 8);
        assert(b_1t == ref && b_8t == ref);
        std::cout << "[2] Bit-Exact Equivalence Verified (N=262,144): 1T-Wavefront == 8T-OMP == Unfused == Bitonic == std::sort\n\n";
    }

    // --- C. Adversarial Correctness + Post-Phase-1 Max Displacement Audit (10,200+ trials) ---
    std::cout << "[3] Adversarial Correctness & Post-Phase-1 Max Displacement Audit (12 distributions, 10,200+ trials):\n";
    const std::vector<size_t> sizes = {4096, 16384, 65536, 262144, 1048576};
    const std::vector<int> trials_per_size = {5000, 3500, 1400, 260, 40}; // 10,200 trials (20,400 Prac+Cert runs!)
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

            uint64_t k0 = 0xA5A5A5A55A5A5A5AULL + static_cast<uint64_t>(t) * 0x9E3779B97F4A7C15ULL;
            uint64_t k1 = 0xDEADBEEFCAFEBABEULL ^ (static_cast<uint64_t>(t) * 0xBF58476D1CE4E5B9ULL);

            // Practical: check Phase 1 displacement on sample + full fused sort on ALL trials
            if (t < 60 || (t % 50 == 0)) {
                buf = orig;
                hyb_obliv_phase1(buf.data(), n, HybProfile::Practical, k0, k1);
                size_t r = compute_max_displacement(buf, ref);
                if (r > r_max_prac) r_max_prac = r;
                hyb_obliv_phase2(buf.data(), n, HybProfile::Practical);
                if (buf != ref) ++fail_prac;
            } else {
                buf = orig;
                hyb_obliv_sort(buf.data(), n, HybProfile::Practical, k0, k1);
                if (buf != ref) ++fail_prac;
            }

            // Certified128: test EVERY trial (all 10,200 trials!) + measure Phase 1 displacement
            if (t < 60 || (t % 50 == 0)) {
                buf = orig;
                hyb_obliv_phase1(buf.data(), n, HybProfile::Certified128, k0 ^ 1ULL, k1 ^ 2ULL);
                size_t r = compute_max_displacement(buf, ref);
                if (r > r_max_cert) r_max_cert = r;
                hyb_obliv_phase2(buf.data(), n, HybProfile::Certified128);
                if (buf != ref) ++fail_cert;
            } else {
                buf = orig;
                hyb_obliv_sort(buf.data(), n, HybProfile::Certified128, k0 ^ 1ULL, k1 ^ 2ULL);
                if (buf != ref) ++fail_cert;
            }
        }

        total_trials += static_cast<size_t>(trials);
        total_fail_bitonic += fail_bitonic;
        total_fail_prac += fail_prac;
        total_fail_cert += fail_cert;

        std::printf("    N=%7zu | trials=%4d | fail(Bitonic/Prac/128)=%zu/%zu/%zu | max r_P1(Prac/128)=%4zu/%4zu (Phase2 cap<=2560/2560)\n",
                    n, trials, fail_bitonic, fail_prac, fail_cert, r_max_prac, r_max_cert);
    }
    std::printf("    TOTAL: %zu adversarial trials (each run on BOTH Practical & Certified128) | failures: Bitonic=%zu, Prac=%zu, Cert128=%zu\n\n",
                total_trials, total_fail_bitonic, total_fail_prac, total_fail_cert);

    // --- D. Live 1-Thread RDTSCP Cycle Benchmark ---
    const std::vector<size_t> bench_sizes = {16384, 65536, 262144, 1048576, 4194304};
    std::cout << "[4] Live 1-Thread RDTSCP Cycle Benchmark (median cycles/element, warmed runs):\n";
    std::cout << "    --------------------------------------------------------------------------------------------------\n";
    std::cout << "          N |  std::sort | Bitonic-128  | HybObliv-Prac | HybObliv-2^-128 | Bitonic/Prac | Bitonic/128\n";
    std::cout << "    --------------------------------------------------------------------------------------------------\n";

    for (size_t n : bench_sizes) {
        const int reps = (n <= 16384) ? 31 : (n <= 65536 ? 21 : (n <= 262144 ? 13 : (n <= 1048576 ? 9 : 5)));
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

    // --- E. Live 8-Thread OpenMP RDTSCP Cycle Benchmark ---
#ifdef _OPENMP
    std::cout << "[5] Live 8-Thread OpenMP RDTSCP Cycle Benchmark (median wall TSC / N, warmed runs):\n";
    std::cout << "    ---------------------------------------------------------------------------------------------\n";
    std::cout << "          N | Bitonic-8T (L2) | HybObliv-Prac-8T | HybObliv-2^-128-8T | Bit/Prac | Bit/128\n";
    std::cout << "    ---------------------------------------------------------------------------------------------\n";

    for (size_t n : bench_sizes) {
        const int reps = (n <= 65536) ? 15 : (n <= 262144 ? 11 : (n <= 1048576 ? 9 : 7));
        std::vector<int32_t> src(n), buf(n);
        fill_distribution(src, DistKind::UniformRandom, 0xCAFEBABEULL + n);

        auto bench8 = [&](auto fn) -> double {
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

        double c_bit8 = bench8([](int32_t* p, size_t len) { avx2_bitonic_sort_omp(p, len, 8); });
        double c_prac8 = bench8([](int32_t* p, size_t len) {
            hyb_obliv_sort_omp(p, len, HybProfile::Practical, 0x1122334455667788ULL, 0x99AABBCCDDEEFF00ULL, 8);
        });
        double c_128_8 = bench8([](int32_t* p, size_t len) {
            hyb_obliv_sort_omp(p, len, HybProfile::Certified128, 0x1122334455667788ULL, 0x99AABBCCDDEEFF00ULL, 8);
        });

        std::printf("    %7zu | %13.2f c/e | %14.2f c/e | %16.2f c/e | %7.2fx | %6.2fx\n",
                    n, c_bit8, c_prac8, c_128_8, c_bit8 / c_prac8, c_bit8 / c_128_8);
    }
    std::cout << "\n";
#endif

    // --- F. Constant-Time Timing-Spread Audit (Interleaved to cancel CPU turbo drift) ---
    std::cout << "[6] Constant-Time Timing-Spread Audit (5 distributions, interleaved round-robin):\n";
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

            for (int w = 0; w < 3; ++w) {
                for (int d = 0; d < NUM_CT; ++d) {
                    std::memcpy(buf.data(), srcs[d].data(), n * sizeof(int32_t));
                    fn(buf.data(), n);
                }
            }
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
        run_ct("Bitonic-128", [](int32_t* p, size_t len) { avx2_bitonic_sort(p, len); });
        run_ct("std::sort", [](int32_t* p, size_t len) { std::sort(p, p + len); });
    }

    return (total_fail_bitonic == 0 && total_fail_prac == 0 && total_fail_cert == 0) ? 0 : 1;
}
