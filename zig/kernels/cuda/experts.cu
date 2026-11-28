// Device code of src/tensorfold/cuda/experts.cu (lines 1-286, comments and ATen includes dropped).

#include <cuda_bf16.h>
#include <stdint.h>

#include "experts.cuh"
#include "common/glue_math.cuh"

namespace tf_experts {

__device__ __forceinline__ uint4 ld_w(const uint4* p) { return tf_common::ld_nc(p); }

__device__ __forceinline__ uint4 ld_x(const __nv_bfloat16* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }

template <int XV>
__device__ __forceinline__ float group_sum(const uint4 (&v)[XV]) {
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < XV; ++c)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t u = comp(v[c], i);
      s += lo_f(u);
      s += hi_f(u);
    }
  s += __shfl_xor_sync(0xffffffffu, s, 1);
  s += __shfl_xor_sync(0xffffffffu, s, 2);
  return s;
}

template <int GS, int M>
struct Stage {
  uint4 w[M][Geo<GS>::WV];
  uint4 sb[M][Geo<GS>::SBV];
  uint4 xa[Geo<GS>::XV];       // row gq of the tile: the lane's inputs of the group
  uint4 xb[Geo<GS>::XV];       // row gq + 8
};

template <int GS, int M>
__device__ __forceinline__ void load_stage(Stage<GS, M>& st, const uint4* blk, int g, int lane, int t,
                                           const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0, bool v1) {
  using G = Geo<GS>;
  const uint4* b = blk + (size_t)g * (M * G::BLOCK);
#pragma unroll
  for (int m = 0; m < M; ++m) {
#pragma unroll
    for (int c = 0; c < G::WV; ++c) st.w[m][c] = ld_w(b + m * G::BLOCK + c * 32 + lane);
#pragma unroll
    for (int c = 0; c < G::SBV; ++c) st.sb[m][c] = ld_w(b + m * G::BLOCK + 32 * G::WV + t * G::SBV + c);
  }
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  const int k0 = g * GS;
#pragma unroll
  for (int c = 0; c < G::XV; ++c) {
    st.xa[c] = v0 ? ld_x(x0 + k0 + 8 * c) : zero;
    st.xb[c] = v1 ? ld_x(x1 + k0 + 8 * c) : zero;
  }
}

template <int GS, int M>
__device__ __forceinline__ void compute_stage(float (&acc)[M][1][NTW][4], const Stage<GS, M>& st, bool hi) {
  using G = Geo<GS>;
  const float xsa = group_sum<G::XV>(st.xa);
  const float xsb = group_sum<G::XV>(st.xb);
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float p[NTW][4];
#pragma unroll
    for (int j = 0; j < NTW; ++j) p[j][0] = p[j][1] = p[j][2] = p[j][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < G::KS; ++ks) {
      const uint32_t a0 = comp(st.xa[ks >> 1], 2 * (ks & 1));
      const uint32_t a2 = comp(st.xa[ks >> 1], 2 * (ks & 1) + 1);
      const uint32_t a1 = comp(st.xb[ks >> 1], 2 * (ks & 1));
      const uint32_t a3 = comp(st.xb[ks >> 1], 2 * (ks & 1) + 1);
      const int sh = (ks & 1) ? 8 : 0;
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        const int wi = j * (GS / 32) + (ks >> 1);
        const uint32_t word = comp(st.w[m][wi >> 2], wi & 3);
        mma(p[j], a0, a1, a2, a3, nib2(word, sh), nib2(word, sh + 4));
      }
    }
#pragma unroll
    for (int j = 0; j < NTW; ++j) {
      const uint32_t sp = comp(st.sb[m][j >> 2], j & 3);
      const uint32_t bp = comp(st.sb[m][(NTW + j) >> 2], (NTW + j) & 3);
      const float s0 = lo_f(sp), s1 = hi_f(sp), b0 = lo_f(bp), b1 = hi_f(bp);
      float(&a)[4] = acc[m][0][j];
      a[0] = fmaf(xsa, b0, fmaf(p[j][0], s0, a[0]));
      a[1] = fmaf(xsa, b1, fmaf(p[j][1], s1, a[1]));
      if (hi) {
        a[2] = fmaf(xsb, b0, fmaf(p[j][2], s0, a[2]));
        a[3] = fmaf(xsb, b1, fmaf(p[j][3], s1, a[3]));
      }
    }
  }
}

template <int GS, int M, int D>
__device__ __forceinline__ void k_loop(float (&acc)[M][1][NTW][4], const uint4* blk, int KG, int lane, int t,
                                       const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0, bool v1) {
  Stage<GS, M> st[D];
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < KG) load_stage<GS, M>(st[d], blk, d, lane, t, x0, x1, v0, v1);
  for (int g0 = 0; g0 < KG; g0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int g = g0 + d;
      if (g < KG) {
        compute_stage<GS, M>(acc, st[d], v1);
        if (g + D < KG) load_stage<GS, M>(st[d], blk, g + D, lane, t, x0, x1, v0, v1);
      }
    }
  }
}

template <int GS, int M, int EPI, int D, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
    expert_kernel(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W, int KG,
                  int NB, const int* __restrict__ items, const int* __restrict__ counts,
                  const int* __restrict__ members, void* __restrict__ out, int N, float limit) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    const bool v0 = gq < cnt, v1 = gq + 8 < cnt;
    const int pr0 = v0 ? __ldg(members + first + gq) : 0;
    const int pr1 = v1 ? __ldg(members + first + gq + 8) : 0;
    const int r0 = slots ? pr0 / slots : pr0, r1 = slots ? pr1 / slots : pr1;
    const __nv_bfloat16* x0 = X + (size_t)r0 * x_stride + t * (GS / 4);
    const __nv_bfloat16* x1 = X + (size_t)r1 * x_stride + t * (GS / 4);
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * Geo<GS>::BLOCK);
    float acc[M][1][NTW][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
    k_loop<GS, M, D>(acc, blk, KG, lane, t, x0, x1, v0, v1);
    epilogue<EPI, M, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, limit);
  }
}

constexpr int PLAN_THREADS = 1024;
constexpr int EMAX = 1024;
constexpr int PSMALL = 1024;       // pairs the one-block plan takes; wider calls rank in blocks of PLAN_THREADS

__device__ int place_items(int c, int E, int T, int* __restrict__ items, int* __restrict__ counts) {
  __shared__ int wsum[3][32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int tiles = (c + T - 1) / T;
  int a = c, b = tiles, u = c > 0;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int ua = __shfl_up_sync(0xffffffffu, a, o), ub = __shfl_up_sync(0xffffffffu, b, o);
    const int uu = __shfl_up_sync(0xffffffffu, u, o);
    if (lane >= o) {
      a += ua;
      b += ub;
      u += uu;
    }
  }
  if (lane == 31) {
    wsum[0][warp] = a;
    wsum[1][warp] = b;
    wsum[2][warp] = u;
  }
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      int v = wsum[s][lane];
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int w = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += w;
      }
      wsum[s][lane] = v;
    }
  }
  __syncthreads();
  const int off = (warp ? wsum[0][warp - 1] : 0) + a - c;
  const int ioff = (warp ? wsum[1][warp - 1] : 0) + b - tiles;
  if (tid == 0) {
    counts[0] = wsum[1][31];
    counts[1] = wsum[2][31];
  }
  if (tid < E)
    for (int j = 0; j < tiles; ++j) {
      int* it = items + 3 * (ioff + j);
      it[0] = tid;
      it[1] = off + T * j;
      it[2] = min(T, c - T * j);
    }
  return off;
}

__global__ void __launch_bounds__(PLAN_THREADS)
    plan_kernel(const int* __restrict__ picks, int P, int E, int T, int* __restrict__ members,
                int* __restrict__ items, int* __restrict__ counts) {
  __shared__ int pk[PSMALL];
  __shared__ int cnt[EMAX];
  __shared__ int off[EMAX];
  const int tid = threadIdx.x;
  for (int e = tid; e < EMAX; e += PLAN_THREADS) cnt[e] = 0;
  __syncthreads();
  for (int p = tid; p < P; p += PLAN_THREADS) {
    const int e = picks[p];
    pk[p] = e;
    atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  const int o = place_items(tid < E ? cnt[tid] : 0, E, T, items, counts);
  if (tid < E) off[tid] = o;
  __syncthreads();
  for (int p = tid; p < P; p += PLAN_THREADS) {
    const int e = pk[p];
    int rank = 0;
    for (int q = 0; q < p; ++q) rank += pk[q] == e;
    members[off[e] + rank] = p;
  }
}

// plan_kernel over the first *rows rows' pairs (per a row): a captured bucket's padding rows get no items.
__global__ void __launch_bounds__(PLAN_THREADS)
    plan_rows(const int* __restrict__ picks, int P, int E, int T, int* __restrict__ members,
              int* __restrict__ items, int* __restrict__ counts, const int* __restrict__ rows, int per) {
  P = min(P, *rows * per);
  __shared__ int pk[PSMALL];
  __shared__ int cnt[EMAX];
  __shared__ int off[EMAX];
  const int tid = threadIdx.x;
  for (int e = tid; e < EMAX; e += PLAN_THREADS) cnt[e] = 0;
  __syncthreads();
  for (int p = tid; p < P; p += PLAN_THREADS) {
    const int e = picks[p];
    pk[p] = e;
    atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  const int o = place_items(tid < E ? cnt[tid] : 0, E, T, items, counts);
  if (tid < E) off[tid] = o;
  __syncthreads();
  for (int p = tid; p < P; p += PLAN_THREADS) {
    const int e = pk[p];
    int rank = 0;
    for (int q = 0; q < p; ++q) rank += pk[q] == e;
    members[off[e] + rank] = p;
  }
}

__device__ __forceinline__ void rank_pairs(const int* __restrict__ picks, int P, int E, int* __restrict__ rank,
                                           int* __restrict__ hist) {
  __shared__ int cnt[EMAX];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int e = tid; e < E; e += PLAN_THREADS) cnt[e] = 0;
  __syncthreads();
  const int p = blockIdx.x * PLAN_THREADS + tid;
  const bool ok = p < P;
  const int e = ok ? picks[p] : -1 - lane;
  const unsigned same = __match_any_sync(0xffffffffu, e);
  const int below = __popc(same & ((1u << lane) - 1u));
  for (int w = 0; w < PLAN_THREADS / 32; ++w) {
    if (warp == w) {
      const int base = ok ? cnt[e] : 0;
      __syncwarp();
      if (ok && below == 0) cnt[e] = base + __popc(same);
      if (ok) rank[p] = base + below;
    }
    __syncthreads();
  }
  for (int x = tid; x < E; x += PLAN_THREADS) hist[(size_t)blockIdx.x * E + x] = cnt[x];
}

__global__ void __launch_bounds__(PLAN_THREADS)
    plan_rank(const int* __restrict__ picks, int P, int E, int* __restrict__ rank, int* __restrict__ hist) {
  rank_pairs(picks, P, E, rank, hist);
}

// plan_rank over the first *rows rows' pairs (per a row): a captured bucket's padding pairs count nowhere.
__global__ void __launch_bounds__(PLAN_THREADS)
    plan_rank_rows(const int* __restrict__ picks, int P, int E, int* __restrict__ rank, int* __restrict__ hist,
                   const int* __restrict__ rows, int per) {
  rank_pairs(picks, min(P, *rows * per), E, rank, hist);
}

__global__ void __launch_bounds__(PLAN_THREADS)
    plan_offsets(int nblk, int E, int T, int* __restrict__ hist, int* __restrict__ items, int* __restrict__ counts) {
  const int tid = threadIdx.x;
  int c = 0;
  if (tid < E)
    for (int b = 0; b < nblk; ++b) {
      int* h = hist + (size_t)b * E + tid;
      const int v = *h;
      *h = c;
      c += v;
    }
  const int off = place_items(c, E, T, items, counts);
  if (tid < E)
    for (int b = 0; b < nblk; ++b) hist[(size_t)b * E + tid] += off;
}

__global__ void plan_scatter(const int* __restrict__ picks, int P, int E, const int* __restrict__ rank,
                             const int* __restrict__ hist, int* __restrict__ members) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < P) members[hist[(size_t)(p / PLAN_THREADS) * E + picks[p]] + rank[p]] = p;
}

// plan_scatter over the first *rows rows' pairs (per a row).
__global__ void plan_scatter_rows(const int* __restrict__ picks, int P, int E, const int* __restrict__ rank,
                                  const int* __restrict__ hist, int* __restrict__ members, const int* __restrict__ rows,
                                  int per) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < min(P, *rows * per)) members[hist[(size_t)(p / PLAN_THREADS) * E + picks[p]] + rank[p]] = p;
}

// ---- w91 MoE per-layer launch folds (TF_MOE_FOLD=1; decode-only; bit-exact reorders of the two-kernel forms) ----

constexpr int ROUTE_NT = 256;   // tf_lfm2m_route's block width
constexpr int ROUTE_RB = 8;     // router rows a block
constexpr int ROUTE_DMAX = 2048;
constexpr int ROUTE_E = 64;
constexpr int ROUTE_TOPK = 4;

__device__ __forceinline__ bool fold_beats(float v, int i, float w, int j) { return v > w || (v == w && i < j); }

// One warp reduces row r in fixed slot order: the exact per-element ops of tf_moe_combine (y fp32).
__device__ __forceinline__ void fold_combine(int r, int N, const void* out, const float* WT, __nv_bfloat16* OUT) {
  const int lane = threadIdx.x & 31;
  for (int d = lane; d < N; d += 32) {
    float acc = 0.0f;
    for (int s = 0; s < ROUTE_TOPK; ++s) {
      const size_t at = (static_cast<size_t>(r) * ROUTE_TOPK + s) * N + d;
      acc = __fmaf_rn(WT[r * ROUTE_TOPK + s], static_cast<const float*>(out)[at], acc);
    }
    OUT[static_cast<size_t>(r) * N + d] = __float2bfloat16_rn(acc);
  }
}

// Route phase of tf_lfm2m_route with hoisted barriers so one 1024-thread block can continue into the plan.
__device__ __forceinline__ void fold_route(const __nv_bfloat16* __restrict__ X, const float* __restrict__ W,
                                           const float* __restrict__ BIAS, int* __restrict__ PICK,
                                           float* __restrict__ WTS, int rows, int D, float scale) {
  __shared__ __align__(16) __nv_bfloat16 xs[ROUTE_RB][ROUTE_DMAX];
  __shared__ float lg[ROUTE_RB][ROUTE_E];
  const int t = threadIdx.x;
  const int row0 = 0, n = min(ROUTE_RB, rows);
  if (t < ROUTE_NT) {
    const int e = t / 4, q = t % 4;
    for (int i = t; i < n * D; i += ROUTE_NT) xs[i / D][i % D] = X[static_cast<int64_t>(row0 + i / D) * D + i % D];
    float acc[ROUTE_RB];
#pragma unroll
    for (int b = 0; b < ROUTE_RB; ++b) acc[b] = 0.0f;
    const int per = D / 4, k0 = q * per;
    const float* w = W + static_cast<int64_t>(e) * D + k0;
    for (int k = 0; k < per; ++k) {
      const float wk = w[k];
#pragma unroll
      for (int b = 0; b < ROUTE_RB; ++b) acc[b] = __fmaf_rn(tf_glue::bf(xs[b][k0 + k]), wk, acc[b]);
    }
#pragma unroll
    for (int b = 0; b < ROUTE_RB; ++b) {
      float v = __fadd_rn(acc[b], __shfl_xor_sync(0xffffffffu, acc[b], 1));
      v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
      if (q == 0) lg[b][e] = v;
    }
  }
  __syncthreads();
  const int b = t / 32, lane = t % 32;
  if (t < ROUTE_NT && b < n) {
    const int64_t r = row0 + b;
    float gate[2], sel[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float l = lg[b][lane + 32 * h];
      gate[h] = tf_glue::tf_sigmoid(l);
      const float v = __fadd_rn(gate[h], BIAS[lane + 32 * h]);
      sel[h] = v != v ? -INFINITY : v;
    }
    float total = 0.0f, mine = 0.0f;
    int pick = 0;
    for (int k = 0; k < ROUTE_TOPK; ++k) {
      float bv = -INFINITY;
      int bi = 0x7fffffff;
#pragma unroll
      for (int h = 0; h < 2; ++h)
        if (fold_beats(sel[h], lane + 32 * h, bv, bi)) bv = sel[h], bi = lane + 32 * h;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (fold_beats(ov, oi, bv, bi)) bv = ov, bi = oi;
      }
      float p = 0.0f;
#pragma unroll
      for (int h = 0; h < 2; ++h)
        if (bi == lane + 32 * h) p = gate[h], sel[h] = NAN;
      p = __shfl_sync(0xffffffffu, p, bi % 32);
      total = __fadd_rn(total, p);
      if (lane == k) mine = p, pick = bi;
    }
    if (lane < ROUTE_TOPK) {
      PICK[r * ROUTE_TOPK + lane] = pick;
      WTS[r * ROUTE_TOPK + lane] = __fmul_rn(__fdiv_rn(mine, __fadd_rn(total, 1e-6f)), scale);
    }
  }
}

// tf_lfm2m_route + plan_kernel in one 1024-thread launch (decode: one route block, pairs <= PSMALL).
extern "C" __global__ void __launch_bounds__(PLAN_THREADS)
    tf_lfm2m_route_plan(const __nv_bfloat16* __restrict__ X, const float* __restrict__ W,
                        const float* __restrict__ BIAS, int* __restrict__ PICK, float* __restrict__ WTS,
                        int rows, int D, float scale, int P, int E, int T, int* __restrict__ members,
                        int* __restrict__ items, int* __restrict__ counts) {
  fold_route(X, W, BIAS, PICK, WTS, rows, D, scale);
  __syncthreads();
  __shared__ int pk[PSMALL];
  __shared__ int cnt[EMAX];
  __shared__ int off[EMAX];
  const int tid = threadIdx.x;
  for (int e = tid; e < EMAX; e += PLAN_THREADS) cnt[e] = 0;
  __syncthreads();
  for (int p = tid; p < P; p += PLAN_THREADS) {
    const int e = PICK[p];
    pk[p] = e;
    atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  const int o = place_items(tid < E ? cnt[tid] : 0, E, T, items, counts);
  if (tid < E) off[tid] = o;
  __syncthreads();
  for (int p = tid; p < P; p += PLAN_THREADS) {
    const int e = pk[p];
    int rank = 0;
    for (int q = 0; q < p; ++q) rank += pk[q] == e;
    members[off[e] + rank] = p;
  }
}

// expert_kernel<64,1,0,2,4> with tf_moe_combine folded in: the warp whose arrival fills a row's
// 4*NB unit writes (threadfence + atomic chain, deterministic fixed slot order) reduces that row.
extern "C" __global__ void __launch_bounds__(128)
    tf_experts_down_fold(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                         int KG, int NB, const int* __restrict__ items, const int* __restrict__ counts,
                         const int* __restrict__ members, void* __restrict__ out, int N, float limit,
                         int* __restrict__ foldcnt, const float* __restrict__ WT, __nv_bfloat16* __restrict__ OUT) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  for (int unit = blockIdx.x * 4 + (threadIdx.x >> 5); unit < units; unit += gridDim.x * 4) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    const bool v0 = gq < cnt, v1 = gq + 8 < cnt;
    const int pr0 = v0 ? __ldg(members + first + gq) : 0;
    const int pr1 = v1 ? __ldg(members + first + gq + 8) : 0;
    const int r0 = pr0, r1 = pr1;
    const __nv_bfloat16* x0 = X + (size_t)r0 * x_stride + t * 16;
    const __nv_bfloat16* x1 = X + (size_t)r1 * x_stride + t * 16;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (Geo<64>::BLOCK);
    float acc[1][1][NTW][4];
#pragma unroll
    for (int j = 0; j < NTW; ++j) acc[0][0][j][0] = acc[0][0][j][1] = acc[0][0][j][2] = acc[0][0][j][3] = 0.f;
    k_loop<64, 1, 2>(acc, blk, KG, lane, t, x0, x1, v0, v1);
    epilogue<0, 1, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, limit);
    __syncwarp();
    __threadfence();
    if (t == 0) {
      const int target = 4 * NB - 1;
      if (v0) {
        const int r = pr0 / ROUTE_TOPK;
        if (atomicAdd(foldcnt + r, 1) == target) fold_combine(r, N, out, WT, OUT), foldcnt[r] = 0;
      }
      if (v1) {
        const int r = pr1 / ROUTE_TOPK;
        if (atomicAdd(foldcnt + r, 1) == target) fold_combine(r, N, out, WT, OUT), foldcnt[r] = 0;
      }
    }
  }
}

} // namespace tf_experts

// Decode form for groups of 64: up with relu^2 (epilogue 1), down to fp32 (epilogue 0).
#define TF_EXPERT(EPI) template __global__ void tf_experts::expert_kernel<64, 1, EPI, 2, 4>(const __nv_bfloat16* __restrict__, \
    int, int, const uint4* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float);
TF_EXPERT(1)
TF_EXPERT(0)
// Groups of 32: SwiGLU gate and up together (epilogue 2), and the down projection to fp32.
template __global__ void tf_experts::expert_kernel<32, 2, 2, 2, 4>(const __nv_bfloat16* __restrict__, int, int, \
    const uint4* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, \
    void* __restrict__, int, float);
template __global__ void tf_experts::expert_kernel<32, 1, 0, 2, 4>(const __nv_bfloat16* __restrict__, int, int, \
    const uint4* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, \
    void* __restrict__, int, float);

// Pair form: gate and up blocks interleaved per group (M = 2), SwiGLU in the epilogue (2) as fp8/nvfp4's up does.
#define TF_EXPERT_PAIR(EPI) template __global__ void tf_experts::expert_kernel<64, 2, EPI, 2, 4>(const __nv_bfloat16* __restrict__,     int, int, const uint4* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float);
TF_EXPERT_PAIR(2)
