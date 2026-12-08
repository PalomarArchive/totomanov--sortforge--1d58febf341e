/*
 * sfsim_core.c (v2) — Ultra-Fast Compiled C (-O3 -march=native) Full 4-Subcore NVIDIA SM
 *                     Cycle-Level Discrete-Event Warp Scheduler Simulator.
 *
 * Uses fixed-point int32 half-cycles (1 cycle = 2 units) + early warp/sub-core skipping +
 * exact earliest_next time jumps -> ~0.1-0.5 ms per kernel (>50x faster than v1 double loop!).
 */
#include <stdint.h>
#include <limits.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_WARPS 64
#define MAX_CTAS  32
#define NUM_SUB   4
#define INF_CYC   0x3fffffff

enum PipeKind {
    PIPE_FMA      = 0,
    PIPE_IMAD     = 1,
    PIPE_ALU      = 2,
    PIPE_DPX      = 3,
    PIPE_FP64     = 4,
    PIPE_UDP      = 5,
    PIPE_SHFL     = 6,
    PIPE_VOTE     = 7,
    PIPE_REDUX_I  = 8,
    PIPE_REDUX_F  = 9,
    PIPE_MIO_MISC = 10,
    PIPE_SFU      = 11,
    PIPE_SMEM     = 12,
    PIPE_GMEM     = 13,
    PIPE_ATOM     = 14,
    PIPE_BAR      = 15,
    PIPE_CTRL     = 16
};

typedef struct {
    uint8_t pipe;
    uint8_t stall;
    uint8_t wr_bar;
    uint8_t rd_bar;
    uint8_t wait_mask;
    uint8_t flags;     /* bit0: pred_bar, bit1: div_bssy, bit2: is_sts */
    uint16_t pad;
    float aux;         /* SMEM bank wavefront cycles or GMEM mem_tx */
} SimInst;

typedef struct {
    float tp_fma;
    float tp_imad;
    float tp_alu;
    float tp_dpx;
    float tp_fp64;
    float tp_udp;
    float tp_shfl_sm;
    float tp_vote_sm;
    float tp_redux_i_sm;
    float tp_redux_f_sm;
    float tp_mio_misc;
    float tp_sfu;
    float tp_gmem_sm;
    float tp_atom_sm;
    float lat_shfl;
    float lat_vote;
    float lat_redux_i;
    float lat_redux_f;
    float lat_sfu;
    float lat_lds;
    float lat_ldg;
    float lat_atom;
    float lat_bar;
    float lat_fp64;
    int   fp64_shares_alu;
    int   imad_shares_alu;
} ArchParams;

static inline int32_t to_hc(float cyc) {
    int32_t v = (int32_t)(cyc * 2.0f + 0.5f);
    return v < 1 ? 1 : v;
}

double simulate_sm_cycles(
    const SimInst* __restrict__ trace,
    int n_inst,
    const ArchParams* __restrict__ ap,
    int warps_per_sm,
    int warps_per_cta
) {
    if (n_inst <= 0) return 1.0;

    int W = warps_per_sm;
    if (W < 1) W = 1;
    if (W > MAX_WARPS) W = MAX_WARPS;
    int W_cta = warps_per_cta;
    if (W_cta < 1) W_cta = 1;
    if (W_cta > W) W_cta = W;
    int n_ctas = (W + W_cta - 1) / W_cta;
    if (n_ctas > MAX_CTAS) n_ctas = MAX_CTAS;

    /* Pre-convert arch params to int32 half-cycles (2 units = 1.0 cycle) */
    const int32_t tp_fma      = to_hc(ap->tp_fma);
    const int32_t tp_imad     = to_hc(ap->tp_imad);
    const int32_t tp_alu      = to_hc(ap->tp_alu);
    const int32_t tp_dpx      = to_hc(ap->tp_dpx);
    const int32_t tp_fp64     = to_hc(ap->tp_fp64);
    const int32_t tp_udp      = to_hc(ap->tp_udp);
    const int32_t tp_shfl_sm  = to_hc(ap->tp_shfl_sm);
    const int32_t tp_vote_sm  = to_hc(ap->tp_vote_sm);
    const int32_t tp_red_i_sm = to_hc(ap->tp_redux_i_sm);
    const int32_t tp_red_f_sm = to_hc(ap->tp_redux_f_sm);
    const int32_t tp_mio_misc = to_hc(ap->tp_mio_misc);
    const int32_t tp_sfu      = to_hc(ap->tp_sfu);
    const int32_t tp_atom_sm  = to_hc(ap->tp_atom_sm);

    const int32_t lat_shfl    = to_hc(ap->lat_shfl);
    const int32_t lat_vote    = to_hc(ap->lat_vote);
    const int32_t lat_red_i   = to_hc(ap->lat_redux_i);
    const int32_t lat_red_f   = to_hc(ap->lat_redux_f);
    const int32_t lat_sfu     = to_hc(ap->lat_sfu);
    const int32_t lat_lds     = to_hc(ap->lat_lds);
    const int32_t lat_ldg     = to_hc(ap->lat_ldg);
    const int32_t lat_atom    = to_hc(ap->lat_atom);
    const int32_t lat_bar     = to_hc(ap->lat_bar);
    const int32_t lat_fp64    = to_hc(ap->lat_fp64);
    const int fp64_alu        = ap->fp64_shares_alu;
    const int imad_alu        = ap->imad_shares_alu;
    const float tp_gmem_sm_f  = ap->tp_gmem_sm;

    int pc[MAX_WARPS];
    int32_t w_ready[MAX_WARPS];
    int32_t w_min_t[MAX_WARPS];
    uint8_t w_pipe[MAX_WARPS];
    int32_t sb[MAX_WARPS][6];
    uint8_t at_bar[MAX_WARPS];
    int cta_of[MAX_WARPS];
    int sub_warps[NUM_SUB][MAX_WARPS];
    int sub_n[NUM_SUB] = {0, 0, 0, 0};
    int sub_done[NUM_SUB] = {0, 0, 0, 0};
    int sub_rr[NUM_SUB] = {0, 0, 0, 0};

    uint8_t p0_pipe = trace[0].pipe;
    for (int w = 0; w < W; ++w) {
        pc[w] = 0;
        w_ready[w] = 0;
        w_min_t[w] = 0;
        w_pipe[w] = p0_pipe;
        sb[w][0] = sb[w][1] = sb[w][2] = sb[w][3] = sb[w][4] = sb[w][5] = 0;
        at_bar[w] = 0;
        cta_of[w] = w / W_cta;
        int sc = w & 3;
        sub_warps[sc][sub_n[sc]++] = w;
    }

    int bar_arrived[MAX_CTAS];
    int32_t bar_max_cyc[MAX_CTAS];
    int cta_size[MAX_CTAS];
    for (int c = 0; c < n_ctas; ++c) {
        bar_arrived[c] = 0;
        bar_max_cyc[c] = 0;
        int rem = W - c * W_cta;
        cta_size[c] = rem < W_cta ? rem : W_cta;
    }

    int32_t issue_free[NUM_SUB] = {0, 0, 0, 0};
    int32_t fma_free[NUM_SUB]   = {0, 0, 0, 0};
    int32_t alu_free[NUM_SUB]   = {0, 0, 0, 0};
    int32_t fp64_free[NUM_SUB]  = {0, 0, 0, 0};
    int32_t sfu_free[NUM_SUB]   = {0, 0, 0, 0};
    int32_t udp_free[NUM_SUB]   = {0, 0, 0, 0};
    int32_t ctrl_free[NUM_SUB]  = {0, 0, 0, 0};

    int32_t smem_free = 0;
    int32_t mio_free  = 0;
    int32_t gmem_free = 0;

    int32_t cycle = 0;
    int done = 0;
    int sc_rot = 0;

    while (done < W) {
        int issued_any = 0;
        int32_t earliest_next = INF_CYC;

        for (int s_step = 0; s_step < NUM_SUB; ++s_step) {
            int sc = (sc_rot + s_step) & 3;
            int wn = sub_n[sc];
            if (sub_done[sc] >= wn) continue;

            int best_w = -1;
            int best_idx = -1;
            int rr = sub_rr[sc];
            int32_t sc_iss = issue_free[sc];

            for (int k = 0; k < wn; ++k) {
                int idx = rr + k;
                if (idx >= wn) idx -= wn;
                int w = sub_warps[sc][idx];
                int32_t t_w = w_min_t[w];
                /* Single-comparison fast skip: covers done, at_bar, stall cooldown, AND scoreboard waits! */
                if (t_w > cycle) {
                    if (t_w < earliest_next) earliest_next = t_w;
                    continue;
                }

                uint8_t p = w_pipe[w];
                int32_t t_elig = (p != PIPE_UDP && sc_iss > cycle) ? sc_iss : cycle;
                int32_t pf = 0;
                switch (p) {
                    case PIPE_FMA:      pf = fma_free[sc]; break;
                    case PIPE_IMAD:     pf = imad_alu ? alu_free[sc] : fma_free[sc]; break;
                    case PIPE_ALU:
                    case PIPE_DPX:      pf = alu_free[sc]; break;
                    case PIPE_FP64:     pf = fp64_alu ? alu_free[sc] : fp64_free[sc]; break;
                    case PIPE_UDP:      pf = udp_free[sc]; break;
                    case PIPE_SHFL:
                    case PIPE_VOTE:
                    case PIPE_REDUX_I:
                    case PIPE_REDUX_F:
                    case PIPE_MIO_MISC: pf = mio_free; break;
                    case PIPE_SFU:      pf = sfu_free[sc]; break;
                    case PIPE_SMEM:
                    case PIPE_ATOM:     pf = smem_free; break;
                    case PIPE_GMEM:     pf = gmem_free; break;
                    case PIPE_BAR:      pf = 0; break;
                    default:            pf = ctrl_free[sc]; break;
                }
                if (pf > t_elig) t_elig = pf;

                if (t_elig <= cycle) {
                    best_w = w;
                    best_idx = idx;
                    break;
                }
                if (t_elig < earliest_next) earliest_next = t_elig;
            }

            if (best_w < 0) continue;

            issued_any = 1;
            sub_rr[sc] = (best_idx + 1 == wn) ? 0 : (best_idx + 1);
            int w = best_w;
            int p_i = pc[w]++;
            const SimInst* ins = &trace[p_i];
            uint8_t p = ins->pipe;

            if (p == PIPE_BAR) {
                if (ins->flags & 1) {
                    w_ready[w] = cycle + 8; /* 4 cycles */
                    int np = pc[w];
                    if (np >= n_inst) { done++; sub_done[sc]++; w_min_t[w] = INF_CYC; }
                    else {
                        const SimInst* ni = &trace[np];
                        w_pipe[w] = ni->pipe;
                        int32_t mt = w_ready[w];
                        uint8_t nwm = ni->wait_mask;
                        if (nwm) {
                            const int32_t* sbw = sb[w];
                            if ((nwm & 0x01) && sbw[0] > mt) mt = sbw[0];
                            if ((nwm & 0x02) && sbw[1] > mt) mt = sbw[1];
                            if ((nwm & 0x04) && sbw[2] > mt) mt = sbw[2];
                            if ((nwm & 0x08) && sbw[3] > mt) mt = sbw[3];
                            if ((nwm & 0x10) && sbw[4] > mt) mt = sbw[4];
                            if ((nwm & 0x20) && sbw[5] > mt) mt = sbw[5];
                        }
                        w_min_t[w] = mt;
                    }
                } else {
                    int c = cta_of[w];
                    at_bar[w] = 1;
                    w_min_t[w] = INF_CYC;
                    bar_arrived[c]++;
                    if (cycle > bar_max_cyc[c]) bar_max_cyc[c] = cycle;
                    if (bar_arrived[c] >= cta_size[c]) {
                        int32_t rel = bar_max_cyc[c] + lat_bar;
                        bar_arrived[c] = 0;
                        bar_max_cyc[c] = 0;
                        int w0 = c * W_cta;
                        int w1 = w0 + cta_size[c];
                        for (int w2 = w0; w2 < w1; ++w2) {
                            at_bar[w2] = 0;
                            w_ready[w2] = rel;
                            int np2 = pc[w2];
                            if (np2 >= n_inst) {
                                w_min_t[w2] = INF_CYC;
                            } else {
                                const SimInst* ni2 = &trace[np2];
                                w_pipe[w2] = ni2->pipe;
                                int32_t mt2 = rel;
                                uint8_t nwm2 = ni2->wait_mask;
                                if (nwm2) {
                                    const int32_t* sbw2 = sb[w2];
                                    if ((nwm2 & 0x01) && sbw2[0] > mt2) mt2 = sbw2[0];
                                    if ((nwm2 & 0x02) && sbw2[1] > mt2) mt2 = sbw2[1];
                                    if ((nwm2 & 0x04) && sbw2[2] > mt2) mt2 = sbw2[2];
                                    if ((nwm2 & 0x08) && sbw2[3] > mt2) mt2 = sbw2[3];
                                    if ((nwm2 & 0x10) && sbw2[4] > mt2) mt2 = sbw2[4];
                                    if ((nwm2 & 0x20) && sbw2[5] > mt2) mt2 = sbw2[5];
                                }
                                w_min_t[w2] = mt2;
                            }
                        }
                    }
                    if (pc[w] >= n_inst) { done++; sub_done[sc]++; w_min_t[w] = INF_CYC; }
                }
                continue;
            }

            if (p != PIPE_UDP) {
                issue_free[sc] = cycle + 2; /* 1.0 cycle */
            }

            int32_t prod_lat = 8;
            int32_t rd_lat   = 8;
            int32_t* pf_ptr  = &ctrl_free[sc];
            int32_t tp_cyc   = 2;

            switch (p) {
                case PIPE_FMA:      pf_ptr = &fma_free[sc];  tp_cyc = tp_fma;      prod_lat = 8; break;
                case PIPE_IMAD:     pf_ptr = imad_alu ? &alu_free[sc] : &fma_free[sc];
                                    tp_cyc = tp_imad; prod_lat = 8; break;
                case PIPE_ALU:      pf_ptr = &alu_free[sc];  tp_cyc = tp_alu;      prod_lat = 8; break;
                case PIPE_DPX:      pf_ptr = &alu_free[sc];  tp_cyc = tp_dpx;      prod_lat = 8; break;
                case PIPE_FP64:     pf_ptr = fp64_alu ? &alu_free[sc] : &fp64_free[sc];
                                    tp_cyc = tp_fp64; prod_lat = lat_fp64; break;
                case PIPE_UDP:      pf_ptr = &udp_free[sc];  tp_cyc = tp_udp;      prod_lat = 4; break;
                case PIPE_SHFL:     pf_ptr = &mio_free;      tp_cyc = tp_shfl_sm;  prod_lat = lat_shfl;  rd_lat = 12; break;
                case PIPE_VOTE:     pf_ptr = &mio_free;      tp_cyc = tp_vote_sm;  prod_lat = lat_vote;  rd_lat = 8; break;
                case PIPE_REDUX_I:  pf_ptr = &mio_free;      tp_cyc = tp_red_i_sm; prod_lat = lat_red_i; rd_lat = 12; break;
                case PIPE_REDUX_F:  pf_ptr = &mio_free;      tp_cyc = tp_red_f_sm; prod_lat = lat_red_f; rd_lat = 12; break;
                case PIPE_MIO_MISC: pf_ptr = &mio_free;      tp_cyc = (ins->aux > 1.5f) ? (tp_mio_misc << 1) : tp_mio_misc; prod_lat = 24; rd_lat = 8; break;
                case PIPE_SFU:      pf_ptr = &sfu_free[sc];  tp_cyc = tp_sfu;      prod_lat = lat_sfu;   rd_lat = 12; break;
                case PIPE_SMEM: {
                    int32_t bc_hc = to_hc(ins->aux);
                    pf_ptr = &smem_free;
                    tp_cyc = bc_hc;
                    prod_lat = lat_lds + (bc_hc > 2 ? (bc_hc - 2) : 0);
                    rd_lat = (ins->flags & 4) ? (8 + bc_hc) : 8;
                    break;
                }
                case PIPE_GMEM: {
                    pf_ptr = &gmem_free;
                    tp_cyc = to_hc(tp_gmem_sm_f * ins->aux);
                    prod_lat = lat_ldg;
                    rd_lat = 16;
                    break;
                }
                case PIPE_ATOM:     pf_ptr = &smem_free; tp_cyc = tp_atom_sm; prod_lat = lat_atom; rd_lat = 16; break;
                default:
                    pf_ptr = &ctrl_free[sc];
                    tp_cyc = (ins->flags & 2) ? 6 : 2;
                    prod_lat = 4;
                    break;
            }

            int32_t base_t = (*pf_ptr > cycle) ? *pf_ptr : cycle;
            *pf_ptr = base_t + tp_cyc;

            int32_t stall_hc = ((int32_t)ins->stall << 1) + ((ins->flags & 2) ? 12 : 0);
            w_ready[w] = cycle + stall_hc;

            if (ins->wr_bar < 6) {
                int32_t comp = cycle + prod_lat;
                if (comp > sb[w][ins->wr_bar]) sb[w][ins->wr_bar] = comp;
            }
            if (ins->rd_bar < 6) {
                int32_t comp = cycle + rd_lat;
                if (comp > sb[w][ins->rd_bar]) sb[w][ins->rd_bar] = comp;
            }

            int np = pc[w];
            if (np >= n_inst) {
                done++;
                sub_done[sc]++;
                w_min_t[w] = INF_CYC;
            } else {
                const SimInst* ni = &trace[np];
                w_pipe[w] = ni->pipe;
                int32_t mt = w_ready[w];
                uint8_t nwm = ni->wait_mask;
                if (nwm) {
                    const int32_t* sbw = sb[w];
                    if ((nwm & 0x01) && sbw[0] > mt) mt = sbw[0];
                    if ((nwm & 0x02) && sbw[1] > mt) mt = sbw[1];
                    if ((nwm & 0x04) && sbw[2] > mt) mt = sbw[2];
                    if ((nwm & 0x08) && sbw[3] > mt) mt = sbw[3];
                    if ((nwm & 0x10) && sbw[4] > mt) mt = sbw[4];
                    if ((nwm & 0x20) && sbw[5] > mt) mt = sbw[5];
                }
                w_min_t[w] = mt;
            }
        }

        sc_rot = (sc_rot + 1) & 3;

        if (!issued_any) {
            if (earliest_next >= INF_CYC) {
                for (int w = 0; w < W; ++w) {
                    if (at_bar[w]) {
                        at_bar[w] = 0;
                        w_ready[w] = cycle + lat_bar;
                        int np = pc[w];
                        if (np < n_inst) {
                            w_pipe[w] = trace[np].pipe;
                            w_min_t[w] = w_ready[w];
                        }
                    }
                }
                for (int c = 0; c < n_ctas; ++c) bar_arrived[c] = 0;
            } else {
                cycle = earliest_next;
            }
        } else {
            int32_t nxt = cycle + 2; /* 1.0 cycle */
            if (earliest_next > cycle && earliest_next < nxt) nxt = earliest_next;
            cycle = nxt;
        }
    }

    int32_t end_hc = cycle;
    for (int w = 0; w < W; ++w) {
        if (w_ready[w] > end_hc) end_hc = w_ready[w];
    }
    return (double)end_hc * 0.5;
}

typedef struct {
    const SimInst* trace;
    int n_inst;
    const ArchParams* ap;
    int warps_per_sm;
    int warps_per_cta;
} SimJob;

void simulate_sm_batch(const SimJob* jobs, int n_jobs, double* out_cycles) {
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < n_jobs; ++i) {
        out_cycles[i] = simulate_sm_cycles(
            jobs[i].trace,
            jobs[i].n_inst,
            jobs[i].ap,
            jobs[i].warps_per_sm,
            jobs[i].warps_per_cta
        );
    }
}
