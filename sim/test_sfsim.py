#!/usr/bin/env python3
"""Unit tests for sfsim (zero GPU or CUDA Toolkit required)."""
from __future__ import annotations

import ctypes
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sfsim


class TestSfsimCore(unittest.TestCase):
    def test_selftest_passes(self):
        self.assertEqual(sfsim.run_selftest(), 0)

    def test_credux_fp32_vs_int32_classification(self):
        self.assertEqual(sfsim.classify_inst_code("CREDUX.MIN.F32"), (sfsim.PIPE_REDUX_F, 1.0))
        self.assertEqual(sfsim.classify_inst_code("CREDUX.MIN.S32"), (sfsim.PIPE_REDUX_I, 1.0))
        self.assertEqual(sfsim.classify_inst_code("REDUX.MIN.S32"), (sfsim.PIPE_REDUX_I, 1.0))
        self.assertEqual(sfsim.classify_inst_code("DSETP.NAN.AND"), (sfsim.PIPE_FP64, 1.0))
        self.assertEqual(sfsim.classify_inst_code("F2FP.F16.F32.PACK_AB"), (sfsim.PIPE_MIO_MISC, 2.0))
        self.assertEqual(sfsim.classify_inst_code("I2FP.F32.S32"), (sfsim.PIPE_ALU, 1.0))
        self.assertEqual(sfsim.classify_inst_code("PRMT"), (sfsim.PIPE_ALU, 1.0))

    def test_blackwell_fp32_vs_int32_redux_speedup(self):
        rf = sfsim._SIM_INST_STRUCT.pack(sfsim.PIPE_REDUX_F, 2, 0, 7, 0x01, 0, 0, 1.0)
        ri = sfsim._SIM_INST_STRUCT.pack(sfsim.PIPE_REDUX_I, 2, 0, 7, 0x01, 0, 0, 1.0)
        alu = sfsim._SIM_INST_STRUCT.pack(sfsim.PIPE_ALU, 2, 7, 7, 0x00, 0, 0, 1.0)
        b_buf = (rf + alu) * 64
        o_buf = (ri + alu * 6) * 64
        core = sfsim.get_c_core()
        c_b3 = sfsim.get_c_arch(sfsim.B300)
        cb = core.simulate_sm_cycles(b_buf, 128, ctypes.byref(c_b3), 64, 8)
        co = core.simulate_sm_cycles(o_buf, 448, ctypes.byref(c_b3), 64, 8)
        ratio = cb / co
        self.assertGreater(ratio, 2.0, f"B300 CREDUX.F32->S32 should show >2x win, got {ratio:.2f}x")

    def test_bar_sync_across_subcores(self):
        # 8-warp CTA (2 warps per subcore) hitting BAR.SYNC should cost >= lat_bar
        nop = sfsim._SIM_INST_STRUCT.pack(sfsim.PIPE_ALU, 2, 7, 7, 0, 0, 0, 1.0)
        bar = sfsim._SIM_INST_STRUCT.pack(sfsim.PIPE_BAR, 1, 7, 7, 0, 0, 0, 1.0)
        buf = nop * 4 + bar + nop * 4
        core = sfsim.get_c_core()
        c_h1 = sfsim.get_c_arch(sfsim.H100)
        c_with_bar = core.simulate_sm_cycles(buf, 9, ctypes.byref(c_h1), 8, 8)
        c_no_bar = core.simulate_sm_cycles(nop * 8, 8, ctypes.byref(c_h1), 8, 8)
        self.assertGreaterEqual(c_with_bar - c_no_bar, sfsim.H100.lat_bar - 2.0)

    def test_smem_vector_swizzle_analysis(self):
        kb = sfsim.KernelBin(name="swizzle_test", insts=[
            sfsim.Inst(0x00, "S2R", "", "S2R R0, SR_TID.X"),
            sfsim.Inst(0x10, "SHF.L.U32", "", "SHF.L.U32 R1, R0, 0x2, RZ"),
            sfsim.Inst(0x20, "LDS", "", "LDS R2, [R1]"),
            sfsim.Inst(0x30, "SHF.L.U32", "", "SHF.L.U32 R3, R0, 0x4, RZ"),
            sfsim.Inst(0x40, "LDS", "", "LDS R4, [R3]"),
            sfsim.Inst(0x50, "EXIT", "", "EXIT"),
        ])
        sfsim.fix_cfg(kb)
        bc = sfsim.analyze_smem_bank_conflicts(kb)
        self.assertEqual(bc[2], 1.0)   # stride-4B (unit word stride) -> 1 wavefront
        self.assertEqual(bc[4], 4.0)   # stride-16B (4-way bank conflict) -> 4 wavefronts

    def test_batch_matches_single(self):
        inst = sfsim._SIM_INST_STRUCT.pack(sfsim.PIPE_FMA, 2, 7, 7, 0, 0, 0, 1.0)
        pk = sfsim.PackedKernel("btest", 32, 4096, 0, 0, False, "unrolled", inst * 128, 128)
        batch = sfsim.SimBatch()
        batch.queue_kernel(pk, sfsim.B200, 1024, 256)
        batch.run()
        r_batch = sfsim.predict_kernel_us(pk, sfsim.B200, 1024, 256, batch=batch)
        r_single = sfsim.predict_kernel_us(pk, sfsim.B200, 1024, 256, batch=None)
        self.assertAlmostEqual(r_batch["cycles"], r_single["cycles"], places=6)


if __name__ == "__main__":
    unittest.main()
