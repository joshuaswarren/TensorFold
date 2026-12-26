#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

struct tf_fitq_args {
    uint n, k, code, rot_in, rot_out, experts, tokens, topk;
    float unit;
};

constant uint tf_fitq_words[8] = {16, 20, 24, 28, 32, 40, 48, 64};
constant uint tf_fitq_step[7] = {8, 10, 12, 6, 8, 8, 8};
constant uint tf_fitq_fine[7] = {0, 0, 0, 2, 2, 3, 4};
constant uint tf_fitq_k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint tf_fitq_k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
constant uint tf_fitq_syav[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constant float tf_fitq_centre[8] = {
    126.35546875f, 126.35546875f, 126.35546875f, 21.0f, 28.5f, 114.5f, 112.5f, 128.0f
};

inline uint tf_fitq_u32(const device uchar* p, ulong i) {
    return reinterpret_cast<const device uint*>(p)[i];
}

inline float tf_fitq_half(const device uchar* p, ulong i) {
    return float(reinterpret_cast<const device half*>(p)[i]);
}

inline uint tf_fitq_window(const device uint* p, uint words, uint end) {
    const uint tb = words << 5;
    const uint b = end >= 32u ? (end - 32u) : (end + tb - 32u);
    const uint j = b >> 5, r = b & 31u;
    const uint a = p[j];
    if (r == 0u) return a;
    const uint j1 = (j + 1u < words) ? (j + 1u) : 0u;
    return (a << r) | (p[j1] >> (32u - r));
}

inline uint tf_fitq_fine_word(const device uint* p, uint t, uint bits) {
    if (bits == 2u) return (p[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    if (bits == 4u) return (p[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
    const uint g = 3u * (t >> 3), s = t & 7u;
    const uint a = p[g], b = p[g + 1u], c = p[g + 2u];
    switch (s) {
        case 0u: return a & 0x07070707u;
        case 1u: return (a >> 3) & 0x07070707u;
        case 2u: return b & 0x07070707u;
        case 3u: return (b >> 3) & 0x07070707u;
        case 4u: return c & 0x07070707u;
        case 5u: return (c >> 3) & 0x07070707u;
        case 6u: return ((a >> 6) & 0x03030303u) | ((b >> 4) & 0x04040404u);
        default: return ((b >> 7) & 0x01010101u) | ((c >> 5) & 0x06060606u);
    }
}

// Decodes one 4-column tuple of a 16x16 FITQ tile into four packed u8 codes.
inline uint tf_fitq_q4(const device uint* tile, uint code, uint t) {
    const uint words = tf_fitq_words[code], step = tf_fitq_step[code];
    const uint coarse = code < 3u ? words : (step << 1);
    uint x = tf_fitq_window(tile, coarse, (t + 1u) * step);
    if (code < 3u) {
        const uint m = x * tf_fitq_syav[t & 3u];
        return (m & 0x87878787u) * 0x11u + m;
    }
    if (code == 3u) x &= 0x00FFFFFFu;
    const uint m = x * tf_fitq_k0[t & 3u];
    uint q = (m & 0x0F0F0F0Fu) + ((m >> 4) & 0x0F0F0F0Fu);
    if (code != 3u) q += (x * tf_fitq_k1[t & 3u]) & 0x0F0F0F0Fu;
    const uint f = tf_fitq_fine_word(tile + coarse, t, tf_fitq_fine[code]);
    return (code >= 5u ? 4u : 1u) * q + (code == 5u ? 7u : code == 6u ? 3u : 4u) * f;
}

inline uchar tf_fitq_q(const device uchar* p, constant tf_fitq_args& a, uint e, uint r, uint c) {
    if (a.code == 7u) return p[(ulong(e) * a.n + r) * a.k + c];
    const uint words = tf_fitq_words[a.code];
    const uint v = (r & 15u) * 16u + (c & 15u);
    const device uint* tile = reinterpret_cast<const device uint*>(p) +
        (((ulong(e) * (a.n >> 4) + (r >> 4)) * (a.k >> 4)) + (c >> 4)) * words;
    return uchar(tf_fitq_q4(tile, a.code, v >> 2) >> (8u * (v & 3u)));
}

inline float tf_fitq_weight(const device uchar* p, const device uchar* scales,
                           constant tf_fitq_args& a, uint e, uint r, uint c) {
    const float q = float(tf_fitq_q(p, a, e, r, c)) - tf_fitq_centre[a.code];
    const float u = a.code == 7u ? q : q * a.unit;
    return u * tf_fitq_half(scales, ulong(e) * a.n + r);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq_dequant(const device uchar* p [[buffer(0)]],
    const device uchar* scales [[buffer(1)]], constant tf_fitq_args& a [[buffer(2)]],
    device uchar* q [[buffer(3)]], device float* w [[buffer(4)]], uint3 i [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const bool live = i.x < a.k && i.y < a.n && i.z < a.experts;
    float scale = 0.0f;
    if (lane == 0u && i.y < a.n && i.z < a.experts) scale = tf_fitq_half(scales, ulong(i.z) * a.n + i.y);
    scale = simd_broadcast_first(scale);
    uchar qv = 0u;
    if (a.code == 7u) {
        if (live) qv = p[(ulong(i.z) * a.n + i.y) * a.k + i.x];
    } else {
        uint q4 = 0u;
        if ((lane & 3u) == 0u && live) {
            const uint words = tf_fitq_words[a.code];
            const device uint* tile = reinterpret_cast<const device uint*>(p) +
                (((ulong(i.z) * (a.n >> 4) + (i.y >> 4)) * (a.k >> 4)) + (i.x >> 4)) * words;
            q4 = tf_fitq_q4(tile, a.code, ((i.y & 15u) << 2) | ((i.x & 15u) >> 2));
        }
        q4 = simd_shuffle(q4, ushort(lane & ~3u));
        qv = uchar(q4 >> (8u * (lane & 3u)));
    }
    if (!live) return;
    const ulong at = (ulong(i.z) * a.n + i.y) * a.k + i.x;
    q[at] = qv;
    const float qf = float(qv) - tf_fitq_centre[a.code];
    const float uf = a.code == 7u ? qf : qf * a.unit;
    w[at] = uf * scale;
}
