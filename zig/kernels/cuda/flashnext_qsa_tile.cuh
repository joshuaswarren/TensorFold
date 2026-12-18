// fn_qsa_scores' sums without shuffles: warp_sum's tree in the thread, leaves bit-reversed, R rows a block (same bits).
namespace qsa_tile {
constexpr int DI = 128;
__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ int rev5(int c) { return __brev(c) >> 27; }
// a binary counter of partial sums: level k holds a closed subtree of 2^k leaves until its sibling closes
struct Stack {
    float v[5];
    __device__ __forceinline__ void push(int c, float x) {
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            if (((c >> k) & 1) == 0) { v[k] = x; return; }
            x = v[k] + x;
        }
        v[0] = x;                                         // c == 31: the root, kept in v[0]
    }
};
// PAGED: POOLED is the arena's slot in page 0, a block's row in its page (fn_attn's Pg): one lookup a thread.
template <int R, int HI, bool PAGED>
__device__ __forceinline__ void scores_body(const __nv_bfloat16* IQ,
                                            const __nv_bfloat16* POOLED, const int* POS0,
                                            float* SC, int NB, int RATIO, int TOP, int rows,
                                            const Pg& pg) {
    __shared__ float4 qs[R][HI][DI / 4];
    const int r0 = blockIdx.x * R, b = blockIdx.y * 256 + threadIdx.x;
    const int pos0 = POS0[0];
    const int last = min(r0 + R, rows) - 1;
    const int cmax = (pos0 + last + 1) / RATIO;
    if (cmax <= TOP || blockIdx.y * 256 >= cmax) return;
    for (int e = threadIdx.x; e < R * HI * DI / 4; e += blockDim.x) {
        const int ri = e / (HI * DI / 4), rem = e % (HI * DI / 4), r = min(r0 + ri, rows - 1);
        const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(IQ + (static_cast<long long>(r) * HI * DI + rem * 4));
        const float2 a = __bfloat1622float2(src[0]), c = __bfloat1622float2(src[1]);
        reinterpret_cast<float4*>(qs)[e] = make_float4(a.x, a.y, c.x, c.y);
    }
    __syncthreads();
    if (b >= cmax) return;
    Stack st[R][HI];
    const __nv_bfloat16* kb = POOLED + (PAGED ? page_row(pg, b, pg.ptok / RATIO, DI) : static_cast<long long>(b) * DI);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float k[16][4];                                   // the 16 lanes l (bit 0 == half) a half's leaves read
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int l = rev5(c + 16 * half);
            const uint2 raw = *reinterpret_cast<const uint2*>(kb + 4 * l);
            const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
            for (int e = 0; e < 4; ++e) k[c][e] = __bfloat162float(p[e]);
        }
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int cc = c + 16 * half, l = rev5(cc);
#pragma unroll
            for (int ri = 0; ri < R; ++ri)
#pragma unroll
                for (int h = 0; h < HI; ++h) {
                    const float4 q4 = qs[ri][h][l];
                    float part = 0.0f;
                    part = __fmaf_rn(k[c][0], q4.x, part);
                    part = __fmaf_rn(k[c][1], q4.y, part);
                    part = __fmaf_rn(k[c][2], q4.z, part);
                    part = __fmaf_rn(k[c][3], q4.w, part);
                    st[ri][h].push(cc, part);
                }
        }
    }
    const float scale = __fsqrt_rn(static_cast<float>(DI));
#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        const int r = r0 + ri;
        if (r >= rows) break;
        const int complete = (pos0 + r + 1) / RATIO;
        if (complete <= TOP || b >= complete) continue;
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < HI; ++h) total = __fadd_rn(total, fmaxf(st[ri][h].v[0], 0.0f));
        SC[static_cast<long long>(r) * NB + b] = __fdiv_rn(total, scale);
    }
}
template <int R, int HI>
__global__ void __launch_bounds__(256) scores(const __nv_bfloat16* IQ,
                                              const __nv_bfloat16* POOLED, const int* POS0,
                                              float* SC, int NB, int RATIO, int TOP, int rows) { flashnext_pdl::enter();
    scores_body<R, HI, false>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, Pg{});
}
}  // namespace qsa_tile

namespace qsa_tile {
// scores_tc: the opt-in Tensor Core path (TF_FLASHNEXT_QSA_TC_INDEX=1): m16n8k16 BF16 MMA with FP32
// accumulators. Same formula as scores_body — sum_h max(q . k, 0) / sqrt(DI) — but the MMA's reduction
// order is not warp_sum's bit order, so its outputs are not bit-identical: it runs only when asked.
// One CTA stages a [BN][DI] pooled-block tile (XOR chunk-swizzled, conflict-free fragment reads) and
// every warp keeps its four queries' A fragments in registers for the whole tile (no query SMEM).
template <bool PAGED>
__device__ __forceinline__ void scores_tc_body(const __nv_bfloat16* IQ,
                                               const __nv_bfloat16* POOLED, const int* POS0,
                                               float* SC, int NB, int RATIO, int TOP, int rows,
                                               const Pg& pg) {
    constexpr int BM = 32;                                // 8 warps, 4 query rows a warp (m16 = 4 rows x HI)
    constexpr int BN = 64;                                // pooled blocks a CTA column tile, 8 n8 tiles a warp
    __shared__ __nv_bfloat16 sb[BN][DI];
    const int r0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int pos0 = POS0[0];
    const int last = min(r0 + BM, rows) - 1;
    const int cmax = (pos0 + last + 1) / RATIO;
    if (cmax <= TOP || n0 >= cmax) return;
    // stage the tile: 1024 16-byte chunks over 256 threads, physical chunk swizzled by row
    for (int e = threadIdx.x; e < BN * DI / 8; e += blockDim.x) {
        const int n = e / (DI / 8), c = e % (DI / 8);
        const int b = min(n0 + n, cmax - 1);
        const __nv_bfloat16* kb = POOLED + (PAGED ? page_row(pg, b, pg.ptok / RATIO, DI) : static_cast<long long>(b) * DI);
        tf_common::cp16(&sb[n][qmm_frag::swz<8>(n, c) * 8], kb + 8 * c);
    }
    qmm_frag::commit();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    // A fragments: m = query * HI + head; a lane holds rows gid and gid + 8, k pairs 2tig and 2tig + 8
    // a k16 step. Padded query rows re-read the last row's values; the epilogue never writes them.
    uint32_t qa[8][4];
    const __nv_bfloat16* ap0 = IQ + (static_cast<long long>(min(r0 + warp * 4 + (gid >> 2), rows - 1)) * 4 + (gid & 3)) * DI;
    const __nv_bfloat16* ap1 = IQ + (static_cast<long long>(min(r0 + warp * 4 + ((gid + 8) >> 2), rows - 1)) * 4 + (gid & 3)) * DI;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        qa[s][0] = *reinterpret_cast<const uint32_t*>(ap0 + 16 * s + 2 * tig);
        qa[s][1] = *reinterpret_cast<const uint32_t*>(ap1 + 16 * s + 2 * tig);
        qa[s][2] = *reinterpret_cast<const uint32_t*>(ap0 + 16 * s + 2 * tig + 8);
        qa[s][3] = *reinterpret_cast<const uint32_t*>(ap1 + 16 * s + 2 * tig + 8);
    }
    qmm_frag::wait<0>();
    __syncthreads();

    float d[BN / 8][4];
#pragma unroll
    for (int nt = 0; nt < BN / 8; ++nt)
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int n = nt * 8 + gid;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[n][qmm_frag::swz<8>(n, 2 * s) * 8 + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[n][qmm_frag::swz<8>(n, 2 * s + 1) * 8 + 2 * tig]);
            if (s == 0) qmm_frag::mma0(d[nt], qa[0], b0, b1);
            else qmm_frag::mma(d[nt], qa[s], b0, b1);
        }

    // relu the per-head dots, then sum each query's four heads: m rows 4q + h sit in lane bits 2,3.
    const float scale = __fsqrt_rn(static_cast<float>(DI));
#pragma unroll
    for (int nt = 0; nt < BN / 8; ++nt) {
        float lo0 = fmaxf(d[nt][0], 0.0f), lo1 = fmaxf(d[nt][1], 0.0f);
        float hi0 = fmaxf(d[nt][2], 0.0f), hi1 = fmaxf(d[nt][3], 0.0f);
        lo0 += __shfl_xor_sync(0xFFFFFFFFu, lo0, 4); lo0 += __shfl_xor_sync(0xFFFFFFFFu, lo0, 8);
        lo1 += __shfl_xor_sync(0xFFFFFFFFu, lo1, 4); lo1 += __shfl_xor_sync(0xFFFFFFFFu, lo1, 8);
        hi0 += __shfl_xor_sync(0xFFFFFFFFu, hi0, 4); hi0 += __shfl_xor_sync(0xFFFFFFFFu, hi0, 8);
        hi1 += __shfl_xor_sync(0xFFFFFFFFu, hi1, 4); hi1 += __shfl_xor_sync(0xFFFFFFFFu, hi1, 8);
        if ((gid & 3) != 0) continue;                    // one lane a (query, col pair) writes
        const int b = n0 + nt * 8 + 2 * tig;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = r0 + warp * 4 + (gid >> 2) + 2 * half;
            if (r >= rows) break;
            const int complete = (pos0 + r + 1) / RATIO;
            if (complete <= TOP) continue;
            const float v0 = half ? hi0 : lo0, v1 = half ? hi1 : lo1;
            if (b < complete) SC[static_cast<long long>(r) * NB + b] = __fdiv_rn(v0, scale);
            if (b + 1 < complete) SC[static_cast<long long>(r) * NB + b + 1] = __fdiv_rn(v1, scale);
        }
    }
}

}  // namespace qsa_tile
