//! Universal Verified Codelet Compiler (`sortforge emit`) — Pillar 6C.
//!
//! Compiles any verified `sortforge` JSON network record (`optimal_sort`, `world_records`,
//! `dpx`, `warp/cagra`, `warp/ilp`, `wave64`, `stream`, `tier`, `crossbar`, `oblivious`,
//! `ckks`, `window`, `pqc`) into production, drop-in hardware & cryptographic codelets across
//! **11 target families (13 concrete targets)**:
//!
//! 1. `cuda-xor`    — NVIDIA CUDA Pure-XOR warp register kernel (`__shfl_xor_sync`, val & KV, ILP)
//! 2. `cuda-dpx` — NVIDIA Hopper/Blackwell (`sm_90+`) DPX `Sort3`/`Sort2` (`VIMNMX3` + `LOP3.LUT 0x96`,
//!    `int32`, `uint32`, IEEE-754 sortable `float`, packed `(fp16/bf16, uint16)` KV, `s16x2`)
//! 3. `triton` — OpenAI Triton (`@triton.jit`) algebraic lowering for `tl.topk` / `tl.sort` / Half-Mirror
//! 4. `metal` — Apple Silicon Metal Shading Language (`simd_shuffle_xor`, 32-lane SIMDgroup)
//! 5. `hip-wave64` — AMD ROCm/HIP 64-lane wavefront (`__shfl_xor(..., 64)`) for CDNA / MI300X
//! 6. `avx2` — Intel/AMD AVX2 256-bit SIMD (Zero-Blend Cayley Top-8, `1x8` minimal cross-lane,
//!    and zero-shuffle 8-lane transposed vertical networks)
//! 7. `avx512` — AVX-512 512-bit SIMD (Zero-Blend Cayley Top-16, masked `_mm512_mask_min_epi32`
//!    zero-blend Half-CE `1x16`, and `vpermt2d` `2x16` chains)
//! 8. `neon` — ARM64 AArch64 NEON (`vminq_s32`/`vmaxq_s32`/`vrev64q_s32`/`vextq_s32`/`vtrn`/`vzip`/`vuzp`)
//! 9. `scalar-cpp` / `scalar-rust` — AlphaDev-style branchless C++ & Rust with automatic Half-CE dead-output pruning
//! 10. `tfhe-rs` — Rust `tfhe::FheUint` codelet with automatic Half-CE dead-output pruning & exact CMUX accounting
//! 11. `ckks-heir` & `mp-spdz` — Constant-stride CKKS (Google HEIR MLIR `tensor_ext.rotate` + fused single-`EvalSign`
//!     AND OpenFHE/Lattigo Python) + MP-SPDZ Python Half-CE `cond_swap`/`min`/`max`
//!
//! Includes an exact **backward Half-CE dead-output liveness analyzer** that classifies every
//! comparator into `Full`, `MinOnly`, `MaxOnly`, or `Dead` and prunes dead gates completely.

mod cpu;
mod crypto;
mod gpu;
mod parse;

use std::fs;

use self::parse::ParsedRecord;

#[cfg(test)]
pub use self::parse::analyze_half_ce_liveness;

// ============================================================================
// Public Target & Options API
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EmitTarget {
    CudaXor,
    CudaDpx,
    Triton,
    Metal,
    HipWave64,
    Avx2,
    Avx512,
    Neon,
    ScalarCpp,
    ScalarRust,
    TfheRs,
    CkksHeir,
    MpSpdz,
}

impl EmitTarget {
    pub const ALL: &'static [EmitTarget] = &[
        EmitTarget::CudaXor,
        EmitTarget::CudaDpx,
        EmitTarget::Triton,
        EmitTarget::Metal,
        EmitTarget::HipWave64,
        EmitTarget::Avx2,
        EmitTarget::Avx512,
        EmitTarget::Neon,
        EmitTarget::ScalarCpp,
        EmitTarget::ScalarRust,
        EmitTarget::TfheRs,
        EmitTarget::CkksHeir,
        EmitTarget::MpSpdz,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            EmitTarget::CudaXor => "cuda-xor",
            EmitTarget::CudaDpx => "cuda-dpx",
            EmitTarget::Triton => "triton",
            EmitTarget::Metal => "metal",
            EmitTarget::HipWave64 => "hip-wave64",
            EmitTarget::Avx2 => "avx2",
            EmitTarget::Avx512 => "avx512",
            EmitTarget::Neon => "neon",
            EmitTarget::ScalarCpp => "scalar-cpp",
            EmitTarget::ScalarRust => "scalar-rust",
            EmitTarget::TfheRs => "tfhe-rs",
            EmitTarget::CkksHeir => "ckks-heir",
            EmitTarget::MpSpdz => "mp-spdz",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cuda-xor" | "cuda_xor" | "cuda" | "warp" => Ok(EmitTarget::CudaXor),
            "cuda-dpx" | "cuda_dpx" | "dpx" => Ok(EmitTarget::CudaDpx),
            "triton" => Ok(EmitTarget::Triton),
            "metal" | "msl" => Ok(EmitTarget::Metal),
            "hip-wave64" | "hip_wave64" | "hip" | "wave64" | "rocm" => Ok(EmitTarget::HipWave64),
            "avx2" => Ok(EmitTarget::Avx2),
            "avx512" | "avx-512" | "avx_512" => Ok(EmitTarget::Avx512),
            "neon" | "aarch64" | "arm64" => Ok(EmitTarget::Neon),
            "scalar-cpp" | "scalar_cpp" | "cpp" | "c++" => Ok(EmitTarget::ScalarCpp),
            "scalar-rust" | "scalar_rust" | "rust" | "rs" => Ok(EmitTarget::ScalarRust),
            "tfhe-rs" | "tfhe_rs" | "tfhe" => Ok(EmitTarget::TfheRs),
            "ckks-heir" | "ckks_heir" | "ckks" | "heir" | "mlir" => Ok(EmitTarget::CkksHeir),
            "mp-spdz" | "mp_spdz" | "mpspdz" | "spdz" => Ok(EmitTarget::MpSpdz),
            other => Err(format!(
                "unknown emit target '{other}' (expected one of: cuda-xor, cuda-dpx, triton, metal, \
                 hip-wave64, avx2, avx512, neon, scalar-cpp, scalar-rust, tfhe-rs, ckks-heir, mp-spdz)"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpxDataType {
    Int32,
    Uint32,
    Float32Sortable,
    PackedFp16Idx16,
    PackedBf16Idx16,
    S16x2,
}

impl DpxDataType {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "i32" | "int32" | "int32_t" => Ok(DpxDataType::Int32),
            "u32" | "uint32" | "uint32_t" => Ok(DpxDataType::Uint32),
            "f32" | "float" | "float32" | "sortable-float" => Ok(DpxDataType::Float32Sortable),
            "fp16-kv" | "f16-kv" | "fp16_idx16" | "half-kv" => Ok(DpxDataType::PackedFp16Idx16),
            "bf16-kv" | "bf16_idx16" => Ok(DpxDataType::PackedBf16Idx16),
            "s16x2" | "i16x2" => Ok(DpxDataType::S16x2),
            other => Err(format!(
                "unknown DPX data mode '{other}' (expected: i32, u32, f32, fp16-kv, bf16-kv, s16x2)"
            )),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            DpxDataType::Int32 => "int32_t",
            DpxDataType::Uint32 => "uint32_t",
            DpxDataType::Float32Sortable => "float (IEEE-754 order-preserving bitcast)",
            DpxDataType::PackedFp16Idx16 => "packed (fp16 score, uint16_t idx) in uint32_t",
            DpxDataType::PackedBf16Idx16 => "packed (bf16 score, uint16_t idx) in uint32_t",
            DpxDataType::S16x2 => "s16x2 dual-lane packed int16x2",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Avx2Mode {
    Auto,
    CayleyTop8,
    Transposed8,
    SingleReg1x8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CkksFormat {
    Both,
    HeirMlir,
    OpenFhePython,
}

#[derive(Clone, Debug)]
pub struct EmitOptions {
    pub fn_name: Option<String>,
    pub value_type: Option<String>,
    pub with_indices: bool,
    pub dpx_mode: DpxDataType,
    pub avx2_mode: Avx2Mode,
    pub ckks_format: CkksFormat,
    pub live_outputs: Option<Vec<usize>>,
    pub annotate_ilp: bool,
}

impl Default for EmitOptions {
    fn default() -> Self {
        Self {
            fn_name: None,
            value_type: None,
            with_indices: false,
            dpx_mode: DpxDataType::Int32,
            avx2_mode: Avx2Mode::Auto,
            ckks_format: CkksFormat::Both,
            live_outputs: None,
            annotate_ilp: true,
        }
    }
}

/// Top-level entry point: reads `json_path`, parses any verified `sortforge` JSON format,
/// runs automatic Half-CE dead-output liveness analysis where applicable, and emits a
/// ready-to-compile codelet for `target`.
pub fn emit_codelet(
    target: EmitTarget,
    json_path: &str,
    opts: EmitOptions,
) -> Result<String, String> {
    let json_src =
        fs::read_to_string(json_path).map_err(|e| format!("failed to read '{json_path}': {e}"))?;
    emit_codelet_from_str(target, &json_src, json_path, opts)
}

/// Same as [`emit_codelet`], operating on an in-memory JSON string and a provenance label.
pub fn emit_codelet_from_str(
    target: EmitTarget,
    json_src: &str,
    source_label: &str,
    opts: EmitOptions,
) -> Result<String, String> {
    let mut rec = parse::parse_record(json_src, source_label)?;
    if let Some(ref live) = opts.live_outputs {
        rec.live_outputs = live.clone();
    }
    let fn_name = opts
        .fn_name
        .clone()
        .unwrap_or_else(|| sanitize_ident(&rec.default_stem));

    match target {
        EmitTarget::CudaXor => gpu::emit_cuda_xor(&rec, &fn_name, &opts),
        EmitTarget::CudaDpx => gpu::emit_cuda_dpx(&rec, &fn_name, &opts),
        EmitTarget::Triton => gpu::emit_triton(&rec, &fn_name, &opts),
        EmitTarget::Metal => gpu::emit_metal(&rec, &fn_name, &opts),
        EmitTarget::HipWave64 => gpu::emit_hip_wave64(&rec, &fn_name, &opts),
        EmitTarget::Avx2 => cpu::emit_avx2(&rec, &fn_name, &opts),
        EmitTarget::Avx512 => cpu::emit_avx512(&rec, &fn_name, &opts),
        EmitTarget::Neon => cpu::emit_neon(&rec, &fn_name, &opts),
        EmitTarget::ScalarCpp => cpu::emit_scalar_cpp(&rec, &fn_name, &opts),
        EmitTarget::ScalarRust => cpu::emit_scalar_rust(&rec, &fn_name, &opts),
        EmitTarget::TfheRs => crypto::emit_tfhe_rs(&rec, &fn_name, &opts),
        EmitTarget::CkksHeir => crypto::emit_ckks_heir(&rec, &fn_name, &opts),
        EmitTarget::MpSpdz => crypto::emit_mp_spdz(&rec, &fn_name, &opts),
    }
}

// ============================================================================
// Unified Comparator Network IR + Half-CE Backward Liveness Analyzer
// ============================================================================

/// Directed comparator: wire `lo` receives `min(w[lo], w[hi])`, wire `hi` receives `max(w[lo], w[hi])`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DirCe {
    pub lo: usize,
    pub hi: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CeLiveness {
    Full,
    MinOnly,
    MaxOnly,
    Dead,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnnotatedCe {
    pub ce: DirCe,
    pub kind: CeLiveness,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct LivenessStats {
    pub total_input_ces: usize,
    pub full_ces: usize,
    pub half_min_ces: usize,
    pub half_max_ces: usize,
    pub dead_pruned_ces: usize,
    pub live_depth: usize,
}

impl LivenessStats {
    pub const fn half_ces(&self) -> usize {
        self.half_min_ces + self.half_max_ces
    }

    pub const fn live_ces(&self) -> usize {
        self.full_ces + self.half_ces()
    }

    /// Exact scalar `min`/`max` or FHE CMUX count (`2*F + H`).
    pub const fn ops_2f_plus_h(&self) -> usize {
        2 * self.full_ces + self.half_ces()
    }
}

fn sanitize_ident(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for (idx, ch) in s.chars().enumerate() {
        let c = if ch.is_ascii_alphanumeric() || ch == '_' {
            ch.to_ascii_lowercase()
        } else {
            '_'
        };
        if idx == 0 && c.is_ascii_digit() {
            out.push_str("sf_");
        }
        out.push(c);
    }
    if out.is_empty() {
        "sortforge_net".into()
    } else {
        out
    }
}

// ============================================================================
// Provenance Header Helpers
// ============================================================================

fn c_header(target: EmitTarget, rec: &ParsedRecord, cost_summary: &str) -> String {
    format!(
        "// ============================================================================\n\
         // Generated by `sortforge emit --target {}`\n\
         // Source : {} ({})\n\
         // Task   : {} | Model: {} | N = {}\n\
         // Cost   : {}\n\
         // Proof  : {}\n\
         // ============================================================================\n",
        target.name(),
        rec.source_path,
        rec.name,
        rec.task,
        rec.model,
        rec.n,
        cost_summary,
        rec.proof
    )
}

fn py_header(target: EmitTarget, rec: &ParsedRecord, cost_summary: &str) -> String {
    format!(
        "# ============================================================================\n\
         # Generated by `sortforge emit --target {}`\n\
         # Source : {} ({})\n\
         # Task   : {} | Model: {} | N = {}\n\
         # Cost   : {}\n\
         # Proof  : {}\n\
         # ============================================================================\n",
        target.name(),
        rec.source_path,
        rec.name,
        rec.task,
        rec.model,
        rec.n,
        cost_summary,
        rec.proof
    )
}

// ============================================================================
// Thorough Unit Tests (Liveness, Exact Algebra, Multi-Format Parsing, All 13 Targets)
// ============================================================================

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::crypto::decompose_ckks_layers;
    use super::parse::parse_record;
    use super::*;

    fn eval_classical(n: usize, gates: &[AnnotatedCe], input: &[i32]) -> Vec<i32> {
        let mut v = input.to_vec();
        assert_eq!(v.len(), n);
        for g in gates {
            let a = v[g.ce.lo];
            let b = v[g.ce.hi];
            match g.kind {
                CeLiveness::Full => {
                    v[g.ce.lo] = a.min(b);
                    v[g.ce.hi] = a.max(b);
                }
                CeLiveness::MinOnly => v[g.ce.lo] = a.min(b),
                CeLiveness::MaxOnly => v[g.ce.hi] = a.max(b),
                CeLiveness::Dead => {}
            }
        }
        v
    }

    #[test]
    fn test_half_ce_liveness_exact_median_11() {
        let path = "records/crossbar/halfce_median_11.json";
        if !Path::new(path).exists() {
            return;
        }
        let src = fs::read_to_string(path).unwrap();
        let rec = parse_record(&src, path).unwrap();
        assert_eq!(rec.n, 11);
        assert_eq!(rec.live_outputs, vec![5]);
        let (gates, _) = rec.to_classical_gates();
        let (ann, stats) = analyze_half_ce_liveness(11, &gates, &[5]);
        assert_eq!(stats.full_ces, 18);
        assert_eq!(stats.half_ces(), 10);
        assert_eq!(stats.ops_2f_plus_h(), 46);
        assert_eq!(stats.dead_pruned_ces, 0);

        // Exhaustive 2^11 = 2048 0-1 verification!
        for x in 0u32..(1u32 << 11) {
            let inp: Vec<i32> = (0..11).map(|i| ((x >> i) & 1) as i32).collect();
            let out = eval_classical(11, &ann, &inp);
            let want_med = i32::from(x.count_ones() >= 6);
            assert_eq!(out[5], want_med, "median mismatch on x={x:#x}");
        }
    }

    #[test]
    fn test_half_ce_pruning_window_record() {
        let path = "records/window/1D_W11_2new_L5_D3.json";
        if !Path::new(path).exists() {
            return;
        }
        let src = fs::read_to_string(path).unwrap();
        let rec = parse_record(&src, path).unwrap();
        let (_, stats) = rec.effective_liveness();
        assert_eq!(stats.full_ces, 1);
        assert_eq!(stats.half_ces(), 4);
        assert_eq!(stats.ops_2f_plus_h(), 6);
    }

    #[test]
    fn test_half_ce_prunes_dead_gates() {
        // 4-wire sort network, but only wire 0 (minimum) is live -> gates touching only {1,2,3} at the end become dead!
        let gates = vec![
            DirCe { lo: 0, hi: 1 },
            DirCe { lo: 2, hi: 3 },
            DirCe { lo: 0, hi: 2 },
            DirCe { lo: 1, hi: 3 }, // dead for wire 0!
            DirCe { lo: 1, hi: 2 }, // dead for wire 0!
        ];
        let (ann, stats) = analyze_half_ce_liveness(4, &gates, &[0]);
        assert_eq!(stats.dead_pruned_ces, 2);
        assert_eq!(stats.full_ces, 0);
        assert_eq!(stats.half_min_ces, 3);
        assert_eq!(stats.ops_2f_plus_h(), 3);
        for x in 0u32..16 {
            let inp: Vec<i32> = (0..4).map(|i| ((x >> i) & 1) as i32).collect();
            let out = eval_classical(4, &ann, &inp);
            let want_min = *inp.iter().min().unwrap();
            assert_eq!(out[0], want_min);
        }
    }

    #[test]
    fn test_ckks_swap_delta_exact_on_median_16() {
        let path = "records/ckks/Median_16_D8_R24_L50.json";
        if !Path::new(path).exists() {
            return;
        }
        let src = fs::read_to_string(path).unwrap();
        let rec = parse_record(&src, path).unwrap();
        let layers = rec.classical_layers();
        let (ckks_layers, total_rots, _) = decompose_ckks_layers(&layers);
        assert_eq!(ckks_layers.len(), 8);
        assert_eq!(total_rots, 24);

        // Verify exact CKKS swap_delta algebra on 200 pseudo-random float vectors (including ties & negatives)!
        let mut seed = 0x1234_5678_9abc_def1u64;
        for _ in 0..200 {
            let mut x = [0.0f64; 16];
            for slot in &mut x {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *slot = ((seed >> 40) as i32 % 17 - 8) as f64 * 0.25;
            }
            let mut sorted = x;
            sorted.sort_by(|a, b| a.total_cmp(b));

            let mut cur = x;
            for groups in &ckks_layers {
                let layer_in = cur;
                for grp in groups {
                    let d = grp.stride;
                    let mut swap_d = [0.0f64; 16];
                    for &i in &grp.asc_lo {
                        let diff = layer_in[i] - layer_in[(i + d) % 16];
                        let sgn = if diff >= 0.0 { 1.0 } else { 0.0 };
                        swap_d[i] = sgn * diff;
                    }
                    for &i in &grp.desc_lo {
                        let diff = layer_in[i] - layer_in[(i + d) % 16];
                        let sgn = if diff >= 0.0 { 1.0 } else { 0.0 };
                        swap_d[i] = (1.0 - sgn) * diff;
                    }
                    for i in 0..16 {
                        cur[i] = cur[i] - swap_d[i] + swap_d[(i + 16 - d) % 16];
                    }
                }
            }
            // Median_16 puts the two middle elements at wires 7 and 8 (in ascending order or set-equal)
            let mut med_pair = [cur[7], cur[8]];
            med_pair.sort_by(|a, b| a.total_cmp(b));
            assert_eq!(med_pair, [sorted[7], sorted[8]]);
        }
    }

    #[test]
    fn test_emit_all_13_targets_smoke() {
        let cases: &[(EmitTarget, &str)] = &[
            (
                EmitTarget::CudaXor,
                "records/warp/cagra/N16_Stream_Q8B8_Top4_in_8_D3.json",
            ),
            (
                EmitTarget::CudaXor,
                "records/warp/ilp/ilp_16x2_sort32_S10.json",
            ),
            (EmitTarget::CudaDpx, "records/dpx/Median_9_D3_I28.json"),
            (
                EmitTarget::Triton,
                "records/wave64/W64_MMerge_16x4_Top4_D10.json",
            ),
            (
                EmitTarget::Metal,
                "records/warp/cagra/N16_Stream_Q8B8_Top4_in_8_D3.json",
            ),
            (
                EmitTarget::HipWave64,
                "records/wave64/W64_MMerge_16x4_Top4_D10.json",
            ),
            (
                EmitTarget::Avx2,
                "records/tier/simd2_2x8_topk8_r8_1cross.json",
            ),
            (EmitTarget::Avx2, "records/tier/simd1_L8_sort_d6_c1.json"),
            (EmitTarget::Avx2, "records/optimal_sort/Sort_10_29_8.json"),
            (
                EmitTarget::Avx512,
                "records/tier/simd2_2x16_topk16_r16_3cross.json",
            ),
            (
                EmitTarget::Avx512,
                "records/crossbar/avx512_1x16_median_d10_c3.json",
            ),
            (
                EmitTarget::Avx512,
                "records/crossbar/avx512_2x16_sort32_d14_vpermt2d.json",
            ),
            (EmitTarget::Neon, "records/crossbar/neon_2x4_median_p6.json"),
            (EmitTarget::Neon, "records/crossbar/neon_4x4_topk8_p4.json"),
            (
                EmitTarget::ScalarCpp,
                "records/crossbar/halfce_median_11.json",
            ),
            (
                EmitTarget::ScalarRust,
                "records/crossbar/halfce_median_11.json",
            ),
            (EmitTarget::TfheRs, "records/crossbar/halfce_median_11.json"),
            (
                EmitTarget::CkksHeir,
                "records/ckks/Median_16_D8_R24_L50.json",
            ),
            (EmitTarget::MpSpdz, "records/crossbar/halfce_median_11.json"),
        ];

        for &(target, path) in cases {
            if !Path::new(path).exists() {
                continue;
            }
            let code = emit_codelet(target, path, EmitOptions::default())
                .unwrap_or_else(|e| panic!("failed emitting {:?} for {path}: {e}", target));
            assert!(
                code.contains("Generated by `sortforge emit"),
                "missing provenance header for {:?}",
                target
            );
            assert!(
                code.len() > 120,
                "codelet unexpectedly short for {:?}",
                target
            );
        }
    }

    #[test]
    fn test_dpx_all_modes_emit() {
        let path = "records/dpx/Median_9_D3_I28.json";
        if !Path::new(path).exists() {
            return;
        }
        for mode in [
            DpxDataType::Int32,
            DpxDataType::Uint32,
            DpxDataType::Float32Sortable,
            DpxDataType::PackedFp16Idx16,
            DpxDataType::PackedBf16Idx16,
            DpxDataType::S16x2,
        ] {
            let opts = EmitOptions {
                dpx_mode: mode,
                ..Default::default()
            };
            let code = emit_codelet(EmitTarget::CudaDpx, path, opts).unwrap();
            assert!(
                code.contains("sf_"),
                "missing helper for DPX mode {:?}",
                mode
            );
        }
    }

    #[test]
    fn test_emit_corpus_all_records() {
        fn walk(dir: &Path, ok: &mut usize) {
            for ent in fs::read_dir(dir).unwrap().flatten() {
                let p = ent.path();
                if p.is_dir() {
                    walk(&p, ok);
                } else if p.extension().and_then(|s| s.to_str()) == Some("json") {
                    let s = p.to_str().unwrap();
                    if s.contains("summary")
                        || s.contains("results")
                        || s.contains("/llm_gpu/")
                        || p.metadata().unwrap().len() > 200_000
                    {
                        continue;
                    }
                    let tgt = if s.contains("/dpx/") {
                        EmitTarget::CudaDpx
                    } else if s.contains("/ckks/") {
                        EmitTarget::CkksHeir
                    } else if s.contains("/wave64/")
                        || (s.contains("/stream/")
                            && (s.contains("4x16")
                                || s.contains("4x32")
                                || s.contains("8x16")
                                || s.contains("Q32")
                                || s.contains("4x8pB32")))
                    {
                        EmitTarget::HipWave64
                    } else if s.contains("/warp/") || s.contains("/stream/") {
                        EmitTarget::CudaXor
                    } else if s.contains("/oblivious/") {
                        EmitTarget::TfheRs
                    } else {
                        EmitTarget::ScalarCpp
                    };
                    match emit_codelet(tgt, s, EmitOptions::default()) {
                        Ok(code) => {
                            assert!(code.len() > 40, "empty codelet for {s}");
                            *ok += 1;
                        }
                        Err(e) if e.contains("unrecognized sortforge JSON schema") => {}
                        Err(e) => panic!("emit failed on {s}: {e}"),
                    }
                }
            }
        }
        let mut count = 0usize;
        walk(Path::new("records"), &mut count);
        assert!(count >= 600, "expected >=600 emitted records, got {count}");
    }
}
