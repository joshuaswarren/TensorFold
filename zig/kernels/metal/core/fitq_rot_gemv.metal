// Assemble after fitq_dequant.metal; all dispatches use 128 threads and disjoint input/output buffers.
inline uint tf_fitq_sign_word(const device uchar* p, ulong bit_base) {
    return reinterpret_cast<const device uint*>(p)[bit_base >> 5];
}

inline float tf_fitq_neg(float x, uint s) { return as_type<float>(as_type<uint>(x) ^ (s << 31)); }

inline float tf_fitq_root(uint b) {
    if (b == 128u) return as_type<float>(0x413504F3u);
    if (b == 256u) return 16.0f;
    if (b == 512u) return as_type<float>(0x41B504F3u);
    return 1.0f;
}

// First five ascending Sylvester butterfly stages (h = 1..16) inside one 32-lane simdgroup.
inline float tf_fitq_fwht32(float v, uint lane) {
    #pragma unroll
    for (uint h = 1u; h < 32u; h <<= 1) {
        const float o = simd_shuffle_xor(v, ushort(h));
        v = (lane & h) == 0u ? (v + o) : (o - v);
    }
    return v;
}

// Cross-simdgroup stages (h = 32, 64) for one 128-element slice of a Sylvester FWHT.
inline float tf_fitq_fwht_hi128(const threadgroup float* sm, uint lane, uint sg) {
    const float c0 = sm[lane], c1 = sm[32u + lane], c2 = sm[64u + lane], c3 = sm[96u + lane];
    const float b0 = (sg & 1u) == 0u ? (c0 + c1) : (c0 - c1);
    const float b1 = (sg & 1u) == 0u ? (c2 + c3) : (c2 - c3);
    return (sg & 2u) == 0u ? (b0 + b1) : (b0 - b1);
}

// Cross-simdgroup stages (h = 32..128) for a 256-element Sylvester FWHT.
inline float2 tf_fitq_fwht_hi256(const threadgroup float* sm, uint lane, uint sg) {
    const float d0 = tf_fitq_fwht_hi128(sm, lane, sg);
    const float d1 = tf_fitq_fwht_hi128(sm + 128u, lane, sg);
    return float2(d0 + d1, d0 - d1);
}

// Cross-simdgroup stages (h = 32..256) for a 512-element Sylvester FWHT.
inline float4 tf_fitq_fwht_hi512(const threadgroup float* sm, uint lane, uint sg) {
    const float d0 = tf_fitq_fwht_hi128(sm, lane, sg);
    const float d1 = tf_fitq_fwht_hi128(sm + 128u, lane, sg);
    const float d2 = tf_fitq_fwht_hi128(sm + 256u, lane, sg);
    const float d3 = tf_fitq_fwht_hi128(sm + 384u, lane, sg);
    const float e0 = d0 + d1, e1 = d0 - d1, e2 = d2 + d3, e3 = d2 - d3;
    return float4(e0 + e2, e1 + e3, e0 - e2, e1 - e3);
}

struct tf_fitq_rot_args { uint count, after; };

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq_rot_128(const device float* x [[buffer(0)]],
    const device uchar* s [[buffer(1)]], device float* y [[buffer(2)]],
    constant tf_fitq_rot_args& a [[buffer(3)]], uint g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
    threadgroup float sm[128];
    const ulong base = ulong(g) * 128u;
    if (base >= a.count) return;
    const uint lane = t & 31u, sg = t >> 5;
    const uint bit = (tf_fitq_sign_word(s, base + sg * 32u) >> lane) & 1u;
    sm[t] = tf_fitq_fwht32(tf_fitq_neg(x[base + t], a.after == 0u ? bit : 0u), lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = tf_fitq_fwht_hi128(sm, lane, sg) / tf_fitq_root(128u);
    y[base + t] = tf_fitq_neg(r, a.after != 0u ? bit : 0u);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq_rot_256(const device float* x [[buffer(0)]],
    const device uchar* s [[buffer(1)]], device float* y [[buffer(2)]],
    constant tf_fitq_rot_args& a [[buffer(3)]], uint g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
    threadgroup float sm[256];
    const ulong base = ulong(g) * 256u;
    if (base >= a.count) return;
    const uint lane = t & 31u, sg = t >> 5;
    const uint b0 = (tf_fitq_sign_word(s, base + sg * 32u) >> lane) & 1u;
    const uint b1 = (tf_fitq_sign_word(s, base + 128u + sg * 32u) >> lane) & 1u;
    sm[t] = tf_fitq_fwht32(tf_fitq_neg(x[base + t], a.after == 0u ? b0 : 0u), lane);
    sm[t + 128u] = tf_fitq_fwht32(tf_fitq_neg(x[base + t + 128u], a.after == 0u ? b1 : 0u), lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 r = tf_fitq_fwht_hi256(sm, lane, sg);
    const float root = tf_fitq_root(256u);
    y[base + t] = tf_fitq_neg(r.x / root, a.after != 0u ? b0 : 0u);
    y[base + t + 128u] = tf_fitq_neg(r.y / root, a.after != 0u ? b1 : 0u);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq_rot_512(const device float* x [[buffer(0)]],
    const device uchar* s [[buffer(1)]], device float* y [[buffer(2)]],
    constant tf_fitq_rot_args& a [[buffer(3)]], uint g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
    threadgroup float sm[512];
    const ulong base = ulong(g) * 512u;
    if (base >= a.count) return;
    const uint lane = t & 31u, sg = t >> 5;
    const uint b0 = (tf_fitq_sign_word(s, base + sg * 32u) >> lane) & 1u;
    const uint b1 = (tf_fitq_sign_word(s, base + 128u + sg * 32u) >> lane) & 1u;
    const uint b2 = (tf_fitq_sign_word(s, base + 256u + sg * 32u) >> lane) & 1u;
    const uint b3 = (tf_fitq_sign_word(s, base + 384u + sg * 32u) >> lane) & 1u;
    sm[t] = tf_fitq_fwht32(tf_fitq_neg(x[base + t], a.after == 0u ? b0 : 0u), lane);
    sm[t + 128u] = tf_fitq_fwht32(tf_fitq_neg(x[base + t + 128u], a.after == 0u ? b1 : 0u), lane);
    sm[t + 256u] = tf_fitq_fwht32(tf_fitq_neg(x[base + t + 256u], a.after == 0u ? b2 : 0u), lane);
    sm[t + 384u] = tf_fitq_fwht32(tf_fitq_neg(x[base + t + 384u], a.after == 0u ? b3 : 0u), lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 r = tf_fitq_fwht_hi512(sm, lane, sg);
    const float root = tf_fitq_root(512u);
    y[base + t] = tf_fitq_neg(r.x / root, a.after != 0u ? b0 : 0u);
    y[base + t + 128u] = tf_fitq_neg(r.y / root, a.after != 0u ? b1 : 0u);
    y[base + t + 256u] = tf_fitq_neg(r.z / root, a.after != 0u ? b2 : 0u);
    y[base + t + 384u] = tf_fitq_neg(r.w / root, a.after != 0u ? b3 : 0u);
}

inline ushort tf_fitq_bf16(float f) {
    const uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x40u);
    return ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline uint tf_fitq_ext32(uint w0, uint w1, uint w2, uint off) {
    if (off < 32u) return off == 0u ? w0 : ((w0 << off) | (w1 >> (32u - off)));
    const uint s = off - 32u;
    if (s < 32u) return s == 0u ? w1 : ((w1 << s) | (w2 >> (32u - s)));
    return w2;
}

inline uint tf_fitq_syav_word(uint x, uint k) {
    const uint m = x * k;
    return (m & 0x87878787u) * 0x11u + m;
}

inline uint tf_fitq_k01_word(uint x, uint k0, uint k1) {
    const uint m = x * k0;
    return (m & 0x0F0F0F0Fu) + ((m >> 4) & 0x0F0F0F0Fu) + ((x * k1) & 0x0F0F0F0Fu);
}

inline uint tf_fitq_k0_word(uint x, uint k0) {
    const uint m = x * k0;
    return (m & 0x0F0F0F0Fu) + ((m >> 4) & 0x0F0F0F0Fu);
}

inline float tf_fitq_acc4_scaled(float sum, uint q4, float centre, float unit, float scale, float4 x) {
    sum = sum + (((float(q4 & 0xFFu) - centre) * unit) * scale) * x.x;
    sum = sum + (((float((q4 >> 8) & 0xFFu) - centre) * unit) * scale) * x.y;
    sum = sum + (((float((q4 >> 16) & 0xFFu) - centre) * unit) * scale) * x.z;
    sum = sum + (((float(q4 >> 24) - centre) * unit) * scale) * x.w;
    return sum;
}

inline float tf_fitq_acc16_scaled(float sum, uint4 qv, float centre, float unit, float scale,
    float4 x0, float4 x1, float4 x2, float4 x3) {
    sum = tf_fitq_acc4_scaled(sum, qv.x, centre, unit, scale, x0);
    sum = tf_fitq_acc4_scaled(sum, qv.y, centre, unit, scale, x1);
    sum = tf_fitq_acc4_scaled(sum, qv.z, centre, unit, scale, x2);
    return tf_fitq_acc4_scaled(sum, qv.w, centre, unit, scale, x3);
}

inline float tf_fitq_acc16_plain8(float sum, uint4 qv, float scale,
    float4 x0, float4 x1, float4 x2, float4 x3) {
    sum = sum + ((float(qv.x & 0xFFu) - 128.0f) * scale) * x0.x;
    sum = sum + ((float((qv.x >> 8) & 0xFFu) - 128.0f) * scale) * x0.y;
    sum = sum + ((float((qv.x >> 16) & 0xFFu) - 128.0f) * scale) * x0.z;
    sum = sum + ((float(qv.x >> 24) - 128.0f) * scale) * x0.w;
    sum = sum + ((float(qv.y & 0xFFu) - 128.0f) * scale) * x1.x;
    sum = sum + ((float((qv.y >> 8) & 0xFFu) - 128.0f) * scale) * x1.y;
    sum = sum + ((float((qv.y >> 16) & 0xFFu) - 128.0f) * scale) * x1.z;
    sum = sum + ((float(qv.y >> 24) - 128.0f) * scale) * x1.w;
    sum = sum + ((float(qv.z & 0xFFu) - 128.0f) * scale) * x2.x;
    sum = sum + ((float((qv.z >> 8) & 0xFFu) - 128.0f) * scale) * x2.y;
    sum = sum + ((float((qv.z >> 16) & 0xFFu) - 128.0f) * scale) * x2.z;
    sum = sum + ((float(qv.z >> 24) - 128.0f) * scale) * x2.w;
    sum = sum + ((float(qv.w & 0xFFu) - 128.0f) * scale) * x3.x;
    sum = sum + ((float((qv.w >> 8) & 0xFFu) - 128.0f) * scale) * x3.y;
    sum = sum + ((float((qv.w >> 16) & 0xFFu) - 128.0f) * scale) * x3.z;
    return sum + ((float(qv.w >> 24) - 128.0f) * scale) * x3.w;
}

// Decodes all 16 weights of row lr inside one 16x16 packed FITQ tile into four packed u8 words.
template <uint CODE>
inline uint4 tf_fitq_dec16(const device uint* tp, uint lr, uint lane, bool shuf) {
    if (CODE == 0u || CODE >= 4u) {
        const uint w1 = tp[lr];
        const uint w0 = shuf ? simd_shuffle(w1, ushort((lane & 16u) | ((lr + 15u) & 15u))) : tp[(lr + 15u) & 15u];
        const uint x0 = (w0 << 8) | (w1 >> 24);
        const uint x1 = (w0 << 16) | (w1 >> 16);
        const uint x2 = (w0 << 24) | (w1 >> 8);
        const uint x3 = w1;
        if (CODE == 0u) {
            return uint4(
                tf_fitq_syav_word(x0, 0x229C08B7u),
                tf_fitq_syav_word(x1, 0x1721C301u),
                tf_fitq_syav_word(x2, 0x1CBE79B1u),
                tf_fitq_syav_word(x3, 0xEF93FDEDu));
        }
        uint q0 = tf_fitq_k01_word(x0, 0xA4B0A0D3u, 0xCA260199u);
        uint q1 = tf_fitq_k01_word(x1, 0x56A38BFBu, 0xE0A3BAE7u);
        uint q2 = tf_fitq_k01_word(x2, 0x67BC822Du, 0x30541CA5u);
        uint q3 = tf_fitq_k01_word(x3, 0xED744423u, 0x6764AA37u);
        const device uint* fine = tp + 16u;
        if (CODE == 4u) {
            const uint fw = fine[lr];
            return uint4(
                q0 + 4u * (fw & 0x03030303u),
                q1 + 4u * ((fw >> 2) & 0x03030303u),
                q2 + 4u * ((fw >> 4) & 0x03030303u),
                q3 + 4u * ((fw >> 6) & 0x03030303u));
        }
        if (CODE == 5u) {
            const uint g = 3u * (lr >> 1);
            const uint fa = fine[g], fb = fine[g + 1u];
            uint f0, f1, f2, f3;
            if ((lr & 1u) == 0u) {
                f0 = fa & 0x07070707u;
                f1 = (fa >> 3) & 0x07070707u;
                f2 = fb & 0x07070707u;
                f3 = (fb >> 3) & 0x07070707u;
            } else {
                const uint fc = fine[g + 2u];
                f0 = fc & 0x07070707u;
                f1 = (fc >> 3) & 0x07070707u;
                f2 = ((fa >> 6) & 0x03030303u) | ((fb >> 4) & 0x04040404u);
                f3 = ((fb >> 7) & 0x01010101u) | ((fc >> 5) & 0x06060606u);
            }
            return uint4(4u * q0 + 7u * f0, 4u * q1 + 7u * f1, 4u * q2 + 7u * f2, 4u * q3 + 7u * f3);
        }
        const uint fa = fine[2u * lr], fb = fine[2u * lr + 1u];
        return uint4(
            4u * q0 + 3u * (fa & 0x0F0F0F0Fu),
            4u * q1 + 3u * ((fa >> 4) & 0x0F0F0F0Fu),
            4u * q2 + 3u * (fb & 0x0F0F0F0Fu),
            4u * q3 + 3u * ((fb >> 4) & 0x0F0F0F0Fu));
    }
    constexpr uint step = CODE == 1u ? 10u : CODE == 2u ? 12u : 6u;
    constexpr uint wc = CODE == 1u ? 20u : CODE == 2u ? 24u : 12u;
    constexpr uint tb = wc * 32u;
    const uint end0 = (4u * lr + 1u) * step;
    const uint b0 = end0 >= 32u ? (end0 - 32u) : (end0 + tb - 32u);
    const uint j0 = b0 >> 5, r0 = b0 & 31u;
    const uint j1 = (j0 + 1u < wc) ? (j0 + 1u) : 0u;
    const uint j2 = (j1 + 1u < wc) ? (j1 + 1u) : 0u;
    const uint w0 = tp[j0], w1 = tp[j1], w2 = tp[j2];
    uint x0 = tf_fitq_ext32(w0, w1, w2, r0);
    uint x1 = tf_fitq_ext32(w0, w1, w2, r0 + step);
    uint x2 = tf_fitq_ext32(w0, w1, w2, r0 + 2u * step);
    uint x3 = tf_fitq_ext32(w0, w1, w2, r0 + 3u * step);
    if (CODE < 3u) {
        return uint4(
            tf_fitq_syav_word(x0, 0x229C08B7u),
            tf_fitq_syav_word(x1, 0x1721C301u),
            tf_fitq_syav_word(x2, 0x1CBE79B1u),
            tf_fitq_syav_word(x3, 0xEF93FDEDu));
    }
    x0 &= 0x00FFFFFFu; x1 &= 0x00FFFFFFu; x2 &= 0x00FFFFFFu; x3 &= 0x00FFFFFFu;
    const uint fw = tp[12u + lr];
    return uint4(
        tf_fitq_k0_word(x0, 0xA4B0A0D3u) + 4u * (fw & 0x03030303u),
        tf_fitq_k0_word(x1, 0x56A38BFBu) + 4u * ((fw >> 2) & 0x03030303u),
        tf_fitq_k0_word(x2, 0x67BC822Du) + 4u * ((fw >> 4) & 0x03030303u),
        tf_fitq_k0_word(x3, 0xED744423u) + 4u * ((fw >> 6) & 0x03030303u));
}

template <uint CODE>
inline void tf_fitq_gemv_chunk(const device uint* p32, const threadgroup float* input,
    ulong rt0, ulong rt_stride, uint col, uint chunk, uint n_rows, uint lr, uint lane, bool shuf,
    float unit, float sc0, float sc1, float sc2, float sc3,
    thread float& acc0, thread float& acc1, thread float& acc2, thread float& acc3) {
    constexpr uint words = CODE == 0u ? 16u : CODE == 1u ? 20u : CODE == 2u ? 24u :
        CODE == 3u ? 28u : CODE == 4u ? 32u : CODE == 5u ? 40u : 48u;
    constexpr float centre = CODE < 3u ? 126.35546875f : CODE == 3u ? 21.0f :
        CODE == 4u ? 28.5f : CODE == 5u ? 114.5f : 112.5f;
    const ulong tc_base = rt0 + ulong(col >> 4);
    for (uint j0 = 0u; j0 < chunk; j0 += 16u) {
        const threadgroup float4* in4 = reinterpret_cast<const threadgroup float4*>(input + j0);
        const float4 x0 = in4[0], x1 = in4[1], x2 = in4[2], x3 = in4[3];
        const ulong tc = tc_base + ulong(j0 >> 4);
        acc0 = tf_fitq_acc16_scaled(acc0, tf_fitq_dec16<CODE>(p32 + tc * words, lr, lane, shuf), centre, unit, sc0, x0, x1, x2, x3);
        if (n_rows > 1u)
            acc1 = tf_fitq_acc16_scaled(acc1, tf_fitq_dec16<CODE>(p32 + (tc + rt_stride) * words, lr, lane, shuf), centre, unit, sc1, x0, x1, x2, x3);
        if (n_rows > 2u) {
            acc2 = tf_fitq_acc16_scaled(acc2, tf_fitq_dec16<CODE>(p32 + (tc + 2u * rt_stride) * words, lr, lane, shuf), centre, unit, sc2, x0, x1, x2, x3);
            acc3 = tf_fitq_acc16_scaled(acc3, tf_fitq_dec16<CODE>(p32 + (tc + 3u * rt_stride) * words, lr, lane, shuf), centre, unit, sc3, x0, x1, x2, x3);
        }
    }
}

inline void tf_fitq_matvec(const device uchar* p, const device uchar* scales,
    const device uchar* si, const device uchar* so, const device ushort* x, device ushort* y,
    constant tf_fitq_args& a, uint rowblock, uint token, uint slot, uint expert, uint tid,
    threadgroup float* input, threadgroup float* output) {
    const uint b = a.rot_out, first = rowblock * b;
    const ulong dest = (ulong(token) * a.topk + slot) * a.n;
    if (expert >= a.experts) {
        for (uint j = tid; j < b; j += 128u) y[dest + first + j] = 0;
        return;
    }
    const uint lane = tid & 31u, sg = tid >> 5;
    si += ulong(expert) * ((ulong(a.k) + 31u) / 32u) * 4u;
    so += ulong(expert) * ((ulong(a.n) + 31u) / 32u) * 4u;
    const uint n_rows = b >= 128u ? (b >> 7) : (tid == 0u ? 1u : 0u);
    const uint lr = (first + tid) & 15u;
    const uint code = a.code;
    const float unit = a.unit;
    const ulong k_tiles = ulong(a.k >> 4);
    const ulong rt0 = (ulong(expert) * ulong(a.n >> 4) + ulong((first + tid) >> 4)) * k_tiles;
    const ulong rt_stride = 8u * k_tiles;
    const device uint* p32 = reinterpret_cast<const device uint*>(p);
    const device ushort* xrow = x + ulong(token) * a.k;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const ulong sbase = ulong(expert) * a.n + first + tid;
    const float sc0 = n_rows > 0u ? tf_fitq_half(scales, sbase) : 0.0f;
    const float sc1 = n_rows > 1u ? tf_fitq_half(scales, sbase + 128u) : 0.0f;
    const float sc2 = n_rows > 2u ? tf_fitq_half(scales, sbase + 256u) : 0.0f;
    const float sc3 = n_rows > 3u ? tf_fitq_half(scales, sbase + 384u) : 0.0f;
    const bool shuf = b >= 128u;
    const uint step_col = a.rot_in == 1u ? 512u : a.rot_in;

    for (uint col = 0u; col < a.k; col += step_col) {
        const uint chunk = a.rot_in == 1u ? min(512u, a.k - col) : a.rot_in;
        if (a.rot_in == 1u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = tid; j < chunk; j += 128u) input[j] = as_type<float>(uint(xrow[col + j]) << 16);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (a.rot_in == 128u) {
            const uint bit = (tf_fitq_sign_word(si, col + sg * 32u) >> lane) & 1u;
            output[tid] = tf_fitq_fwht32(tf_fitq_neg(as_type<float>(uint(xrow[col + tid]) << 16), bit), lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            input[tid] = tf_fitq_fwht_hi128(output, lane, sg) / tf_fitq_root(128u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (a.rot_in == 256u) {
            const uint b0 = (tf_fitq_sign_word(si, col + sg * 32u) >> lane) & 1u;
            const uint b1 = (tf_fitq_sign_word(si, col + 128u + sg * 32u) >> lane) & 1u;
            output[tid] = tf_fitq_fwht32(tf_fitq_neg(as_type<float>(uint(xrow[col + tid]) << 16), b0), lane);
            output[tid + 128u] = tf_fitq_fwht32(tf_fitq_neg(as_type<float>(uint(xrow[col + tid + 128u]) << 16), b1), lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float2 r = tf_fitq_fwht_hi256(output, lane, sg);
            const float rt = tf_fitq_root(256u);
            input[tid] = r.x / rt;
            input[tid + 128u] = r.y / rt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            const uint b0 = (tf_fitq_sign_word(si, col + sg * 32u) >> lane) & 1u;
            const uint b1 = (tf_fitq_sign_word(si, col + 128u + sg * 32u) >> lane) & 1u;
            const uint b2 = (tf_fitq_sign_word(si, col + 256u + sg * 32u) >> lane) & 1u;
            const uint b3 = (tf_fitq_sign_word(si, col + 384u + sg * 32u) >> lane) & 1u;
            output[tid] = tf_fitq_fwht32(tf_fitq_neg(as_type<float>(uint(xrow[col + tid]) << 16), b0), lane);
            output[tid + 128u] = tf_fitq_fwht32(tf_fitq_neg(as_type<float>(uint(xrow[col + tid + 128u]) << 16), b1), lane);
            output[tid + 256u] = tf_fitq_fwht32(tf_fitq_neg(as_type<float>(uint(xrow[col + tid + 256u]) << 16), b2), lane);
            output[tid + 384u] = tf_fitq_fwht32(tf_fitq_neg(as_type<float>(uint(xrow[col + tid + 384u]) << 16), b3), lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float4 r = tf_fitq_fwht_hi512(output, lane, sg);
            const float rt = tf_fitq_root(512u);
            input[tid] = r.x / rt;
            input[tid + 128u] = r.y / rt;
            input[tid + 256u] = r.z / rt;
            input[tid + 384u] = r.w / rt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (n_rows == 0u) continue;
        switch (code) {
            case 0u: tf_fitq_gemv_chunk<0u>(p32, input, rt0, rt_stride, col, chunk, n_rows, lr, lane, shuf, unit, sc0, sc1, sc2, sc3, acc0, acc1, acc2, acc3); break;
            case 1u: tf_fitq_gemv_chunk<1u>(p32, input, rt0, rt_stride, col, chunk, n_rows, lr, lane, shuf, unit, sc0, sc1, sc2, sc3, acc0, acc1, acc2, acc3); break;
            case 2u: tf_fitq_gemv_chunk<2u>(p32, input, rt0, rt_stride, col, chunk, n_rows, lr, lane, shuf, unit, sc0, sc1, sc2, sc3, acc0, acc1, acc2, acc3); break;
            case 3u: tf_fitq_gemv_chunk<3u>(p32, input, rt0, rt_stride, col, chunk, n_rows, lr, lane, shuf, unit, sc0, sc1, sc2, sc3, acc0, acc1, acc2, acc3); break;
            case 4u: tf_fitq_gemv_chunk<4u>(p32, input, rt0, rt_stride, col, chunk, n_rows, lr, lane, shuf, unit, sc0, sc1, sc2, sc3, acc0, acc1, acc2, acc3); break;
            case 5u: tf_fitq_gemv_chunk<5u>(p32, input, rt0, rt_stride, col, chunk, n_rows, lr, lane, shuf, unit, sc0, sc1, sc2, sc3, acc0, acc1, acc2, acc3); break;
            case 6u: tf_fitq_gemv_chunk<6u>(p32, input, rt0, rt_stride, col, chunk, n_rows, lr, lane, shuf, unit, sc0, sc1, sc2, sc3, acc0, acc1, acc2, acc3); break;
            default: {
                const ulong pr0 = (ulong(expert) * a.n + first + tid) * a.k + col;
                const ulong pr_stride = 128u * ulong(a.k);
                for (uint j0 = 0u; j0 < chunk; j0 += 16u) {
                    const threadgroup float4* in4 = reinterpret_cast<const threadgroup float4*>(input + j0);
                    const float4 x0 = in4[0], x1 = in4[1], x2 = in4[2], x3 = in4[3];
                    const ulong c_off = pr0 + j0;
                    acc0 = tf_fitq_acc16_plain8(acc0, *reinterpret_cast<const device uint4*>(p + c_off), sc0, x0, x1, x2, x3);
                    if (n_rows > 1u)
                        acc1 = tf_fitq_acc16_plain8(acc1, *reinterpret_cast<const device uint4*>(p + c_off + pr_stride), sc1, x0, x1, x2, x3);
                    if (n_rows > 2u) {
                        acc2 = tf_fitq_acc16_plain8(acc2, *reinterpret_cast<const device uint4*>(p + c_off + 2u * pr_stride), sc2, x0, x1, x2, x3);
                        acc3 = tf_fitq_acc16_plain8(acc3, *reinterpret_cast<const device uint4*>(p + c_off + 3u * pr_stride), sc3, x0, x1, x2, x3);
                    }
                }
                break;
            }
        }
    }

    if (b == 1u) {
        if (tid == 0u) y[dest + first] = tf_fitq_bf16(acc0);
    } else if (b == 128u) {
        output[tid] = tf_fitq_fwht32(acc0, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float v = tf_fitq_fwht_hi128(output, lane, sg) / tf_fitq_root(128u);
        const uint bit = (tf_fitq_sign_word(so, first + sg * 32u) >> lane) & 1u;
        y[dest + first + tid] = tf_fitq_bf16(tf_fitq_neg(v, bit));
    } else if (b == 256u) {
        output[tid] = tf_fitq_fwht32(acc0, lane);
        output[tid + 128u] = tf_fitq_fwht32(acc1, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float2 r = tf_fitq_fwht_hi256(output, lane, sg);
        const float rt = tf_fitq_root(256u);
        const uint b0 = (tf_fitq_sign_word(so, first + sg * 32u) >> lane) & 1u;
        const uint b1 = (tf_fitq_sign_word(so, first + 128u + sg * 32u) >> lane) & 1u;
        y[dest + first + tid] = tf_fitq_bf16(tf_fitq_neg(r.x / rt, b0));
        y[dest + first + tid + 128u] = tf_fitq_bf16(tf_fitq_neg(r.y / rt, b1));
    } else {
        output[tid] = tf_fitq_fwht32(acc0, lane);
        output[tid + 128u] = tf_fitq_fwht32(acc1, lane);
        output[tid + 256u] = tf_fitq_fwht32(acc2, lane);
        output[tid + 384u] = tf_fitq_fwht32(acc3, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 r = tf_fitq_fwht_hi512(output, lane, sg);
        const float rt = tf_fitq_root(512u);
        const uint b0 = (tf_fitq_sign_word(so, first + sg * 32u) >> lane) & 1u;
        const uint b1 = (tf_fitq_sign_word(so, first + 128u + sg * 32u) >> lane) & 1u;
        const uint b2 = (tf_fitq_sign_word(so, first + 256u + sg * 32u) >> lane) & 1u;
        const uint b3 = (tf_fitq_sign_word(so, first + 384u + sg * 32u) >> lane) & 1u;
        y[dest + first + tid] = tf_fitq_bf16(tf_fitq_neg(r.x / rt, b0));
        y[dest + first + tid + 128u] = tf_fitq_bf16(tf_fitq_neg(r.y / rt, b1));
        y[dest + first + tid + 256u] = tf_fitq_bf16(tf_fitq_neg(r.z / rt, b2));
        y[dest + first + tid + 384u] = tf_fitq_bf16(tf_fitq_neg(r.w / rt, b3));
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq_gemv_bf16(const device uchar* p [[buffer(0)]],
    const device uchar* scales [[buffer(1)]], const device uchar* si [[buffer(2)]],
    const device uchar* so [[buffer(3)]], const device ushort* x [[buffer(4)]],
    device ushort* y [[buffer(5)]], constant tf_fitq_args& a [[buffer(6)]],
    uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float input[512], output[512];
    if (g.x >= a.n / a.rot_out || g.y >= a.tokens) return;
    tf_fitq_matvec(p, scales, si, so, x, y, a, g.x, g.y, 0u, 0u, t, input, output);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq_moe_gemv_bf16(const device uchar* p [[buffer(0)]],
    const device uchar* scales [[buffer(1)]], const device uchar* si [[buffer(2)]],
    const device uchar* so [[buffer(3)]], const device ushort* x [[buffer(4)]],
    device ushort* y [[buffer(5)]], constant tf_fitq_args& a [[buffer(6)]],
    const device uint* routes [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
    threadgroup float input[512], output[512];
    if (g.x >= a.n / a.rot_out || g.y >= a.tokens || g.z >= a.topk) return;
    const uint e = routes[ulong(g.y) * a.topk + g.z];
    tf_fitq_matvec(p, scales, si, so, x, y, a, g.x, g.y, g.z, e, t, input, output);
}
