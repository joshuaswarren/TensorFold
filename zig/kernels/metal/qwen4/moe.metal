#include <metal_stdlib>
using namespace metal;

struct Qwen4MoeArgs {
    uint rows;
    uint hidden;
    uint num_experts;
    uint top_k;
    uint moe_inter;
    uint has_shared;
    uint route_fused;
    uint den_k;
};

// Ordering key only, not invertible: -0 folds onto +0, every NaN maps to 0xffff, 0x0000 is below -INFINITY.
inline uint moe_pack_bf16(bfloat v, uint id) {
    ushort b = as_type<ushort>(v);
    ushort k;
    if ((b & 0x7fffu) > 0x7f80u) {
        k = 0xffffu;
    } else {
        if ((b & 0x7fffu) == 0u) b = 0u;
        k = (b & 0x8000u) ? ushort(~b) : ushort(b | 0x8000u);
    }
    return (uint(k) << 16) | (0xffffu - id);
}

#define MOE_CSWAP(a, b) do { uint hi_ = max((a), (b)); (b) = min((a), (b)); (a) = hi_; } while (0)

// Router logits [rows, num_experts] fp32 from bf16 x [rows, hidden] and bf16 gate [num_experts, hidden].
kernel void qwen4_moe_router_logits(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant Qwen4MoeArgs& a [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint expert = gid.x * 4u + sg;
    const uint row = gid.y;
    if (row >= a.rows || expert >= a.num_experts) return;
    const device bfloat* xr = x + (ulong)row * a.hidden;
    const device bfloat* wr = w + (ulong)expert * a.hidden;
    float acc = 0.0f;
    const uint h4 = a.hidden & ~3u;
    for (uint i = lane * 4u; i < h4; i += 128u) {
        acc += float(xr[i]) * float(wr[i]);
        acc += float(xr[i + 1u]) * float(wr[i + 1u]);
        acc += float(xr[i + 2u]) * float(wr[i + 2u]);
        acc += float(xr[i + 3u]) * float(wr[i + 3u]);
    }
    for (uint i = h4 + lane; i < a.hidden; i += 32u) {
        acc += float(xr[i]) * float(wr[i]);
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) {
        logits[(ulong)row * a.num_experts + expert] = sum;
    }
}

// Deterministic top-k softmax over fp32 router logits; ties select the lower expert index.
kernel void qwen4_moe_topk_softmax(
    const device float* logits [[buffer(0)]],
    device uint* picks [[buffer(1)]],
    device float* weights [[buffer(2)]],
    constant Qwen4MoeArgs& a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= a.rows) return;
    const device float* lr = logits + (ulong)row * a.num_experts;
    uint picked[32];
    float vals[32];
    const uint k = min(a.top_k, 32u);
    for (uint s = 0u; s < k; ++s) {
        float best_v = -INFINITY;
        uint best_e = 0xFFFFFFFFu;
        for (uint e = lane; e < a.num_experts; e += 32u) {
            bool taken = false;
            for (uint p = 0u; p < s; ++p) {
                if (picked[p] == e) {
                    taken = true;
                    break;
                }
            }
            if (taken) continue;
            const float v = lr[e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        for (ushort d = 16u; d > 0u; d >>= 1u) {
            const float ov = simd_shuffle_down(best_v, d);
            const uint oe = simd_shuffle_down(best_e, d);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        picked[s] = simd_broadcast(best_e, 0u);
        vals[s] = simd_broadcast(best_v, 0u);
    }
    if (lane == 0u) {
        const float top = vals[0];
        float total = 0.0f;
        float exs[32];
        for (uint s = 0u; s < k; ++s) {
            const float ex = exp(vals[s] - top);
            exs[s] = ex;
            total += ex;
        }
        const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
        const ulong base = (ulong)row * k;
        for (uint s = 0u; s < k; ++s) {
            picks[base + s] = picked[s];
            weights[base + s] = exs[s] * inv;
        }
    }
}

// Shared expert sigmoid gate: sigmoid(dot(x[r], shared_gate_w)) in fp32.
kernel void qwen4_moe_shared_gate(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device float* scales [[buffer(2)]],
    constant Qwen4MoeArgs& a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= a.rows) return;
    const device bfloat* xr = x + (ulong)row * a.hidden;
    float acc = 0.0f;
    const uint h4 = a.hidden & ~3u;
    for (uint i = lane * 4u; i < h4; i += 128u) {
        acc += float(xr[i]) * float(w[i]);
        acc += float(xr[i + 1u]) * float(w[i + 1u]);
        acc += float(xr[i + 2u]) * float(w[i + 2u]);
        acc += float(xr[i + 3u]) * float(w[i + 3u]);
    }
    for (uint i = h4 + lane; i < a.hidden; i += 32u) {
        acc += float(xr[i]) * float(w[i]);
    }
    const float dot = simd_sum(acc);
    if (lane == 0u) {
        scales[row] = 1.0f / (1.0f + exp(-dot));
    }
}

// Fused BF16 stacked gate_up_proj + SwiGLU for routed pairs [rows * top_k, moe_inter].
// When a.route_fused, simdgroup 0 of every group re-runs the q4_route packed-key
// selection over logits (num_experts <= 256), the (x0, k0) group also writes
// picks/weights, and each group takes its expert from the shared table instead of
// picks — folding the route dispatch into this one. den_k is the softmax
// denominator span (Eq. 4): the trained top-k when the routed k differs, else top_k.
kernel void qwen4_moe_bf16_gate_up_swiglu(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w_gu [[buffer(1)]],
    device uint* picks [[buffer(2)]],
    device bfloat* act [[buffer(3)]],
    constant Qwen4MoeArgs& a [[buffer(4)]],
    const device bfloat* logits [[buffer(5)]],
    device bfloat* weights [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint pairs = a.rows * a.top_k;
    const uint pair = gid.y;
    const uint col = gid.x * 4u + sg;
    if (pair >= pairs || col >= a.moe_inter) return;
    const uint row = pair / a.top_k;
    const uint k_slot = pair - row * a.top_k;
    threadgroup uint s_idx[32];
    uint expert;
    if (a.route_fused == 0u) {
        expert = picks[pair];
    } else {
        const uint den = a.den_k == 0u ? a.top_k : a.den_k;
        const uint sel = max(a.top_k, den);
        if (a.num_experts > 256u || sel > a.num_experts || sel > 32u) return;
        if (sg == 0u) {
            const device bfloat* src = logits + (ulong)row * a.num_experts;
            uint p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u, p6 = 0u, p7 = 0u;
            if (a.num_experts == 256u) {
                p0 = moe_pack_bf16(src[lane], lane);
                p1 = moe_pack_bf16(src[lane + 32], lane + 32);
                p2 = moe_pack_bf16(src[lane + 64], lane + 64);
                p3 = moe_pack_bf16(src[lane + 96], lane + 96);
                p4 = moe_pack_bf16(src[lane + 128], lane + 128);
                p5 = moe_pack_bf16(src[lane + 160], lane + 160);
                p6 = moe_pack_bf16(src[lane + 192], lane + 192);
                p7 = moe_pack_bf16(src[lane + 224], lane + 224);
            } else {
                if (lane < a.num_experts) p0 = moe_pack_bf16(src[lane], lane);
                if (lane + 32 < a.num_experts) p1 = moe_pack_bf16(src[lane + 32], lane + 32);
                if (lane + 64 < a.num_experts) p2 = moe_pack_bf16(src[lane + 64], lane + 64);
                if (lane + 96 < a.num_experts) p3 = moe_pack_bf16(src[lane + 96], lane + 96);
                if (lane + 128 < a.num_experts) p4 = moe_pack_bf16(src[lane + 128], lane + 128);
                if (lane + 160 < a.num_experts) p5 = moe_pack_bf16(src[lane + 160], lane + 160);
                if (lane + 192 < a.num_experts) p6 = moe_pack_bf16(src[lane + 192], lane + 192);
                if (lane + 224 < a.num_experts) p7 = moe_pack_bf16(src[lane + 224], lane + 224);
            }
            MOE_CSWAP(p0, p1); MOE_CSWAP(p2, p3); MOE_CSWAP(p4, p5); MOE_CSWAP(p6, p7);
            MOE_CSWAP(p0, p2); MOE_CSWAP(p1, p3); MOE_CSWAP(p4, p6); MOE_CSWAP(p5, p7);
            MOE_CSWAP(p1, p2); MOE_CSWAP(p5, p6);
            MOE_CSWAP(p0, p4); MOE_CSWAP(p1, p5); MOE_CSWAP(p2, p6); MOE_CSWAP(p3, p7);
            MOE_CSWAP(p2, p4); MOE_CSWAP(p3, p5);
            MOE_CSWAP(p1, p2); MOE_CSWAP(p3, p4); MOE_CSWAP(p5, p6);
            float mine_v = 0.0f;
            uint mine_id = 0u;
            for (uint j = 0u; j < sel; ++j) {
                const uint best = simd_max(p0);
                if (j == lane) mine_id = 0xffffu - (best & 0xffffu);
                if (p0 == best) {
                    p0 = p1; p1 = p2; p2 = p3; p3 = p4;
                    p4 = p5; p5 = p6; p6 = p7; p7 = 0u;
                }
            }
            if (lane < sel) mine_v = float(src[mine_id]);
            if (lane < sel) s_idx[lane] = mine_id;
            if (gid.x == 0u && k_slot == 0u) {
                const float hi = simd_shuffle(mine_v, 0);
                const float e = lane < sel ? precise::exp(mine_v - hi) : 0.0f;
                float sum = 0.0f;
                for (uint j = 0u; j < den; ++j) sum += simd_shuffle(e, j);
                if (lane < a.top_k) {
                    picks[(ulong)row * a.top_k + lane] = mine_id;
                    weights[(ulong)row * a.top_k + lane] = bfloat(e / sum);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        expert = s_idx[k_slot];
    }
    if (expert >= a.num_experts) return;
    const device bfloat* xr = x + (ulong)row * a.hidden;
    const ulong exp_base = (ulong)expert * (2u * a.moe_inter) * a.hidden;
    const device bfloat* wg = w_gu + exp_base + (ulong)col * a.hidden;
    const device bfloat* wu = w_gu + exp_base + (ulong)(a.moe_inter + col) * a.hidden;
    float ga = 0.0f;
    float ua = 0.0f;
    const uint h4 = a.hidden & ~3u;
    for (uint i = lane * 4u; i < h4; i += 128u) {
        const float x0 = float(xr[i]);
        const float x1 = float(xr[i + 1u]);
        const float x2 = float(xr[i + 2u]);
        const float x3 = float(xr[i + 3u]);
        ga += x0 * float(wg[i]) + x1 * float(wg[i + 1u]) + x2 * float(wg[i + 2u]) + x3 * float(wg[i + 3u]);
        ua += x0 * float(wu[i]) + x1 * float(wu[i + 1u]) + x2 * float(wu[i + 2u]) + x3 * float(wu[i + 3u]);
    }
    for (uint i = h4 + lane; i < a.hidden; i += 32u) {
        const float xv = float(xr[i]);
        ga += xv * float(wg[i]);
        ua += xv * float(wu[i]);
    }
    const float gsum = simd_sum(ga);
    const float usum = simd_sum(ua);
    if (lane == 0u) {
        const float gv = float(bfloat(gsum));
        const float uv = float(bfloat(usum));
        const float silu = float(bfloat(gv / (1.0f + exp(-gv))));
        act[(ulong)pair * a.moe_inter + col] = bfloat(silu * uv);
    }
}

// BF16 stacked down_proj for routed pairs [rows * top_k, hidden].
kernel void qwen4_moe_bf16_down(
    const device bfloat* act [[buffer(0)]],
    const device bfloat* w_down [[buffer(1)]],
    const device uint* picks [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Qwen4MoeArgs& a [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint pairs = a.rows * a.top_k;
    const uint pair = gid.y;
    const uint col = gid.x * 4u + sg;
    if (pair >= pairs || col >= a.hidden) return;
    const uint expert = picks[pair];
    if (expert >= a.num_experts) return;
    const device bfloat* ar = act + (ulong)pair * a.moe_inter;
    const device bfloat* wd = w_down + ((ulong)expert * a.hidden + col) * a.moe_inter;
    float acc = 0.0f;
    const uint k4 = a.moe_inter & ~3u;
    for (uint i = lane * 4u; i < k4; i += 128u) {
        acc += float(ar[i]) * float(wd[i]);
        acc += float(ar[i + 1u]) * float(wd[i + 1u]);
        acc += float(ar[i + 2u]) * float(wd[i + 2u]);
        acc += float(ar[i + 3u]) * float(wd[i + 3u]);
    }
    for (uint i = k4 + lane; i < a.moe_inter; i += 32u) {
        acc += float(ar[i]) * float(wd[i]);
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) {
        out[(ulong)pair * a.hidden + col] = bfloat(sum);
    }
}

// Weighted routed sum plus optional gated shared expert output into bf16 [rows, hidden].
kernel void qwen4_moe_combine(
    const device bfloat* down_out [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    const device bfloat* shared_out [[buffer(2)]],
    const device float* shared_scales [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant Qwen4MoeArgs& a [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= a.rows || col >= a.hidden) return;
    float acc = 0.0f;
    const ulong base = (ulong)row * a.top_k;
    for (uint s = 0u; s < a.top_k; ++s) {
        acc += weights[base + s] * float(down_out[(base + s) * a.hidden + col]);
    }
    if (a.has_shared != 0u) {
        acc += shared_scales[row] * float(shared_out[(ulong)row * a.hidden + col]);
    }
    out[(ulong)row * a.hidden + col] = bfloat(acc);
}
