//! Causal Ling MLA mixer with F32 accumulators and BF16 activation boundaries, without a graphics backend.
const std = @import("std");
const rows_ = @import("cpu_rows.zig");
const lat: u32 = 512;
const rope_dim: u32 = 64;
const nope: u32 = 128;
const vd: u32 = 128;
const key: u32 = lat + rope_dim;
const qd: u32 = nope + rope_dim;
const nfreq: u32 = rope_dim / 2;
const round32 = rows_.round;
const sig = rows_.sigmoid;
const V4 = @Vector(4, f32);
const V8 = @Vector(8, f32);

pub const Shape = struct {
    heads: u32,
    eps: f32,
    theta: f64,
    pub fn scale(_: Shape) f32 {
        return 1 / @sqrt(@as(f32, qd));
    }
};

pub const Cache = struct {
    k_nope: []f32,
    value: []f32,
    rope: []f32,
    capacity: u32,
    position: u32 = 0,

    pub fn init(a: std.mem.Allocator, heads: u32, capacity: u32) !Cache {
        return .{
            .k_nope = try a.alloc(f32, @as(usize, capacity) * heads * nope),
            .value = try a.alloc(f32, @as(usize, capacity) * heads * vd),
            .rope = try a.alloc(f32, @as(usize, capacity) * rope_dim),
            .capacity = capacity,
        };
    }
};

/// Exact vector equivalent of `rows_.round` (BF16 round-to-nearest-even with NaN quieting).
inline fn round32Vec(comptime N: usize, v: @Vector(N, f32)) @Vector(N, f32) {
    const U = @Vector(N, u32);
    const u: U = @bitCast(v);
    const is_nan = (u & @as(U, @splat(0x7fff_ffff))) > @as(U, @splat(0x7f80_0000));
    const nan_bits = (u | @as(U, @splat(0x0040_0000))) & @as(U, @splat(0xffff_0000));
    const rounded = (u +% @as(U, @splat(0x7fff)) +% ((u >> @splat(16)) & @as(U, @splat(1)))) & @as(U, @splat(0xffff_0000));
    return @bitCast(@select(u32, is_nan, nan_bits, rounded));
}

inline fn transpose4x4(r: [4]V4) [4]V4 {
    const t0 = @shuffle(f32, r[0], r[1], [4]i32{ 0, -1, 1, -2 });
    const t1 = @shuffle(f32, r[0], r[1], [4]i32{ 2, -3, 3, -4 });
    const t2 = @shuffle(f32, r[2], r[3], [4]i32{ 0, -1, 1, -2 });
    const t3 = @shuffle(f32, r[2], r[3], [4]i32{ 2, -3, 3, -4 });
    return .{
        @shuffle(f32, t0, t2, [4]i32{ 0, 1, -1, -2 }),
        @shuffle(f32, t0, t2, [4]i32{ 2, 3, -3, -4 }),
        @shuffle(f32, t1, t3, [4]i32{ 0, 1, -1, -2 }),
        @shuffle(f32, t1, t3, [4]i32{ 2, 3, -3, -4 }),
    };
}

/// Apply precomputed GPT-J RoPE phases and BF16 rounding directly into `dst`.
fn rotateRounded(dst: []f32, src: []const f32, cs: *const [nfreq]f32, sn: *const [nfreq]f32) void {
    const even_mask = [8]i32{ 0, 2, 4, 6, -1, -3, -5, -7 };
    const odd_mask = [8]i32{ 1, 3, 5, 7, -2, -4, -6, -8 };
    inline for (0..nfreq / 8) |blk| {
        const a: V8 = src[blk * 16 ..][0..8].*;
        const b: V8 = src[blk * 16 + 8 ..][0..8].*;
        const even = @shuffle(f32, a, b, even_mask);
        const odd = @shuffle(f32, a, b, odd_mask);
        const cv: V8 = cs[blk * 8 ..][0..8].*;
        const sv: V8 = sn[blk * 8 ..][0..8].*;
        dst[blk * 8 ..][0..8].* = round32Vec(8, even * cv - odd * sv);
        dst[nfreq + blk * 8 ..][0..8].* = round32Vec(8, odd * cv + even * sv);
    }
}

/// Project one token's latent row into `dim` outputs (`nope` or `vd`), keeping each row's exact left-to-right sum.
fn projectKvbSingle(dst: []f32, x: *const [lat]f32, w_base: []const f32, comptime dim: usize) void {
    var d: usize = 0;
    while (d < dim) : (d += 16) {
        var acc: [4]V4 = @splat(@splat(0));
        var c: usize = 0;
        while (c < lat) : (c += 4) {
            const x0: V4 = @splat(x[c + 0]);
            const x1: V4 = @splat(x[c + 1]);
            const x2: V4 = @splat(x[c + 2]);
            const x3: V4 = @splat(x[c + 3]);
            inline for (0..4) |g_idx| {
                const row0 = d + g_idx * 4;
                const cols = transpose4x4(.{
                    w_base[(row0 + 0) * lat + c ..][0..4].*,
                    w_base[(row0 + 1) * lat + c ..][0..4].*,
                    w_base[(row0 + 2) * lat + c ..][0..4].*,
                    w_base[(row0 + 3) * lat + c ..][0..4].*,
                });
                acc[g_idx] = acc[g_idx] + x0 * cols[0];
                acc[g_idx] = acc[g_idx] + x1 * cols[1];
                acc[g_idx] = acc[g_idx] + x2 * cols[2];
                acc[g_idx] = acc[g_idx] + x3 * cols[3];
            }
        }
        inline for (0..4) |g_idx| dst[d + g_idx * 4 ..][0..4].* = round32Vec(4, acc[g_idx]);
    }
}

/// Project a packed batch of `cnt <= L` token latents across `dim` rows, preserving exact `c = 0..lat` order.
fn projectKvbBatch(
    comptime L: usize,
    dst: []f32,
    lat_blk: *const [lat]@Vector(L, f32),
    w_base: []const f32,
    past: usize,
    t0: usize,
    cnt: usize,
    H: usize,
    h: usize,
    comptime dim: usize,
) void {
    const V = @Vector(L, f32);
    var d: usize = 0;
    while (d < dim) : (d += 4) {
        const w0 = w_base[(d + 0) * lat ..][0..lat];
        const w1 = w_base[(d + 1) * lat ..][0..lat];
        const w2 = w_base[(d + 2) * lat ..][0..lat];
        const w3 = w_base[(d + 3) * lat ..][0..lat];
        var acc0: V = @splat(0);
        var acc1: V = @splat(0);
        var acc2: V = @splat(0);
        var acc3: V = @splat(0);
        for (0..lat) |c| {
            const xv = lat_blk[c];
            acc0 = acc0 + xv * @as(V, @splat(w0[c]));
            acc1 = acc1 + xv * @as(V, @splat(w1[c]));
            acc2 = acc2 + xv * @as(V, @splat(w2[c]));
            acc3 = acc3 + xv * @as(V, @splat(w3[c]));
        }
        const r0: [L]f32 = round32Vec(L, acc0);
        const r1: [L]f32 = round32Vec(L, acc1);
        const r2: [L]f32 = round32Vec(L, acc2);
        const r3: [L]f32 = round32Vec(L, acc3);
        for (0..cnt) |lane| {
            const out_base = ((past + t0 + lane) * H + h) * dim + d;
            dst[out_base + 0] = r0[lane];
            dst[out_base + 1] = r1[lane];
            dst[out_base + 2] = r2[lane];
            dst[out_base + 3] = r3[lane];
        }
    }
}

/// Score eight cached keys in two independent 4-key accumulators, preserving each key's exact serial sum order.
fn scoreEightKeys(
    q_nope: *const [nope]f32,
    q_rope: *const [rope_dim]f32,
    k_nope: []const f32,
    k_rope: []const f32,
    H: usize,
    h: usize,
    k: usize,
    sc: f32,
) [2]V4 {
    const stride = H * nope;
    const kn_base = k * stride + h * nope;
    var p0: V4 = @splat(0);
    var p1: V4 = @splat(0);
    var d: usize = 0;
    while (d < nope) : (d += 4) {
        const q0: V4 = @splat(q_nope[d + 0]);
        const q1: V4 = @splat(q_nope[d + 1]);
        const q2: V4 = @splat(q_nope[d + 2]);
        const q3: V4 = @splat(q_nope[d + 3]);
        const c0 = transpose4x4(.{
            k_nope[kn_base + 0 * stride + d ..][0..4].*,
            k_nope[kn_base + 1 * stride + d ..][0..4].*,
            k_nope[kn_base + 2 * stride + d ..][0..4].*,
            k_nope[kn_base + 3 * stride + d ..][0..4].*,
        });
        const c1 = transpose4x4(.{
            k_nope[kn_base + 4 * stride + d ..][0..4].*,
            k_nope[kn_base + 5 * stride + d ..][0..4].*,
            k_nope[kn_base + 6 * stride + d ..][0..4].*,
            k_nope[kn_base + 7 * stride + d ..][0..4].*,
        });
        p0 = p0 + q0 * c0[0];
        p1 = p1 + q0 * c1[0];
        p0 = p0 + q1 * c0[1];
        p1 = p1 + q1 * c1[1];
        p0 = p0 + q2 * c0[2];
        p1 = p1 + q2 * c1[2];
        p0 = p0 + q3 * c0[3];
        p1 = p1 + q3 * c1[3];
    }
    const kr_base = k * rope_dim;
    d = 0;
    while (d < rope_dim) : (d += 4) {
        const q0: V4 = @splat(q_rope[d + 0]);
        const q1: V4 = @splat(q_rope[d + 1]);
        const q2: V4 = @splat(q_rope[d + 2]);
        const q3: V4 = @splat(q_rope[d + 3]);
        const c0 = transpose4x4(.{
            k_rope[kr_base + 0 * rope_dim + d ..][0..4].*,
            k_rope[kr_base + 1 * rope_dim + d ..][0..4].*,
            k_rope[kr_base + 2 * rope_dim + d ..][0..4].*,
            k_rope[kr_base + 3 * rope_dim + d ..][0..4].*,
        });
        const c1 = transpose4x4(.{
            k_rope[kr_base + 4 * rope_dim + d ..][0..4].*,
            k_rope[kr_base + 5 * rope_dim + d ..][0..4].*,
            k_rope[kr_base + 6 * rope_dim + d ..][0..4].*,
            k_rope[kr_base + 7 * rope_dim + d ..][0..4].*,
        });
        p0 = p0 + q0 * c0[0];
        p1 = p1 + q0 * c1[0];
        p0 = p0 + q1 * c0[1];
        p1 = p1 + q1 * c1[1];
        p0 = p0 + q2 * c0[2];
        p1 = p1 + q2 * c1[2];
        p0 = p0 + q3 * c0[3];
        p1 = p1 + q3 * c1[3];
    }
    const scv: V4 = @splat(sc);
    return .{ p0 * scv, p1 * scv };
}

fn mixImpl(
    alloc: std.mem.Allocator,
    y: []f32,
    q: []const f32,
    kv: []const f32,
    w_rms: []const f32,
    kvb: []const f32,
    g: []const f32,
    s: Shape,
    rows: u32,
    pos0: u32,
    cache: ?*Cache,
) !void {
    const H: usize = s.heads;
    const T: usize = rows;
    const past: usize = if (cache) |c| c.position else 0;
    const total = past + T;
    if (cache) |c| if (past > c.capacity or T > c.capacity - past) return error.CpuContextCapacity;
    std.debug.assert(y.len == T * H * vd);
    std.debug.assert(q.len == T * H * qd);
    std.debug.assert(kv.len == T * key);
    std.debug.assert(w_rms.len == lat);
    std.debug.assert(kvb.len == H * (nope + vd) * lat);
    std.debug.assert(g.len == T * H);

    const lat_t = try alloc.alloc(f32, T * lat);
    defer alloc.free(lat_t);
    const krope = if (cache) |c| c.rope[0 .. total * rope_dim] else try alloc.alloc(f32, T * rope_dim);
    defer if (cache == null) alloc.free(krope);
    const qrope = try alloc.alloc(f32, T * H * rope_dim);
    defer alloc.free(qrope);
    const k_nope = if (cache) |c| c.k_nope[0 .. total * H * nope] else try alloc.alloc(f32, T * H * nope);
    defer if (cache == null) alloc.free(k_nope);
    const v = if (cache) |c| c.value[0 .. total * H * vd] else try alloc.alloc(f32, T * H * vd);
    defer if (cache == null) alloc.free(v);
    const row = try alloc.alloc(f32, total);
    defer alloc.free(row);

    var freq_div: [nfreq]f64 = undefined;
    for (0..nfreq) |i| freq_div[i] = std.math.pow(f64, s.theta, @as(f64, @floatFromInt(2 * i)) / rope_dim);

    const eps: f32 = s.eps;
    for (0..T) |t| {
        const kv_row = kv[t * key ..][0..key];
        var ss: f32 = 0;
        for (kv_row[0..lat]) |x| ss += x * x;
        const rstd: V8 = @splat(1.0 / @sqrt(ss / @as(f32, lat) + eps));
        const lat_out = lat_t[t * lat ..][0..lat];
        var i: usize = 0;
        while (i < lat) : (i += 8) {
            const xv: V8 = kv_row[i..][0..8].*;
            const wv: V8 = w_rms[i..][0..8].*;
            lat_out[i..][0..8].* = round32Vec(8, round32Vec(8, xv * rstd) * wv);
        }

        const pos_f: f64 = @floatFromInt(pos0 + @as(u32, @intCast(t)));
        var cs: [nfreq]f32 = undefined;
        var sn: [nfreq]f32 = undefined;
        for (0..nfreq) |f| {
            const angle = pos_f / freq_div[f];
            cs[f] = @floatCast(@cos(angle));
            sn[f] = @floatCast(@sin(angle));
        }
        rotateRounded(krope[(past + t) * rope_dim ..][0..rope_dim], kv_row[lat..][0..rope_dim], &cs, &sn);
        for (0..H) |h| {
            const q_src = q[(t * H + h) * qd + nope ..][0..rope_dim];
            rotateRounded(qrope[(t * H + h) * rope_dim ..][0..rope_dim], q_src, &cs, &sn);
        }
    }

    var t0: usize = 0;
    while (t0 < T) {
        const rem = T - t0;
        if (rem == 1) {
            const lat_row = lat_t[t0 * lat ..][0..lat];
            for (0..H) |h| {
                const h_w = kvb[h * (nope + vd) * lat ..];
                projectKvbSingle(k_nope[((past + t0) * H + h) * nope ..][0..nope], lat_row, h_w[0 .. nope * lat], nope);
                projectKvbSingle(v[((past + t0) * H + h) * vd ..][0..vd], lat_row, h_w[nope * lat ..][0 .. vd * lat], vd);
            }
            t0 += 1;
        } else if (rem <= 4) {
            var lat_blk: [lat]V4 = undefined;
            for (0..lat) |c| {
                var vec: [4]f32 = @splat(0);
                for (0..rem) |lane| vec[lane] = lat_t[(t0 + lane) * lat + c];
                lat_blk[c] = vec;
            }
            for (0..H) |h| {
                const h_w = kvb[h * (nope + vd) * lat ..];
                projectKvbBatch(4, k_nope, &lat_blk, h_w[0 .. nope * lat], past, t0, rem, H, h, nope);
                projectKvbBatch(4, v, &lat_blk, h_w[nope * lat ..][0 .. vd * lat], past, t0, rem, H, h, vd);
            }
            t0 += rem;
        } else {
            const cnt = @min(@as(usize, 8), rem);
            var lat_blk: [lat]V8 = undefined;
            for (0..lat) |c| {
                var vec: [8]f32 = @splat(0);
                for (0..cnt) |lane| vec[lane] = lat_t[(t0 + lane) * lat + c];
                lat_blk[c] = vec;
            }
            for (0..H) |h| {
                const h_w = kvb[h * (nope + vd) * lat ..];
                projectKvbBatch(8, k_nope, &lat_blk, h_w[0 .. nope * lat], past, t0, cnt, H, h, nope);
                projectKvbBatch(8, v, &lat_blk, h_w[nope * lat ..][0 .. vd * lat], past, t0, cnt, H, h, vd);
            }
            t0 += cnt;
        }
    }

    const sc = s.scale();
    for (0..H) |h| {
        for (0..T) |t| {
            const limit = past + t + 1;
            const q_nope = q[(t * H + h) * qd ..][0..nope];
            const q_rope = qrope[(t * H + h) * rope_dim ..][0..rope_dim];
            var m: f32 = -std.math.inf(f32);
            var k: usize = 0;
            while (k + 8 <= limit) : (k += 8) {
                const s8 = scoreEightKeys(q_nope, q_rope, k_nope, krope, H, h, k, sc);
                row[k..][0..4].* = s8[0];
                row[k + 4 ..][0..4].* = s8[1];
                m = @max(m, @reduce(.Max, @max(s8[0], s8[1])));
            }
            while (k < limit) : (k += 1) {
                var p: f32 = 0;
                const kb = (k * H + h) * nope;
                for (0..nope) |d| p += q_nope[d] * k_nope[kb + d];
                const kr = k * rope_dim;
                for (0..rope_dim) |d| p += q_rope[d] * krope[kr + d];
                const val = p * sc;
                row[k] = val;
                m = @max(m, val);
            }

            var den: f32 = 0;
            for (row[0..limit]) |*r_val| {
                const e = @exp(r_val.* - m);
                r_val.* = e;
                den += e;
            }

            var o: [vd / 8]V8 = @splat(@splat(0));
            const den4: V4 = @splat(den);
            k = 0;
            while (k + 4 <= limit) : (k += 4) {
                const av: V4 = @as(V4, row[k..][0..4].*) / den4;
                const a0: V8 = @splat(av[0]);
                const a1: V8 = @splat(av[1]);
                const a2: V8 = @splat(av[2]);
                const a3: V8 = @splat(av[3]);
                const v0 = v[((k + 0) * H + h) * vd ..][0..vd];
                const v1 = v[((k + 1) * H + h) * vd ..][0..vd];
                const v2 = v[((k + 2) * H + h) * vd ..][0..vd];
                const v3 = v[((k + 3) * H + h) * vd ..][0..vd];
                inline for (0..vd / 8) |blk| {
                    var acc = o[blk];
                    acc = acc + a0 * @as(V8, v0[blk * 8 ..][0..8].*);
                    acc = acc + a1 * @as(V8, v1[blk * 8 ..][0..8].*);
                    acc = acc + a2 * @as(V8, v2[blk * 8 ..][0..8].*);
                    acc = acc + a3 * @as(V8, v3[blk * 8 ..][0..8].*);
                    o[blk] = acc;
                }
            }
            while (k < limit) : (k += 1) {
                const a: V8 = @splat(row[k] / den);
                const vk = v[(k * H + h) * vd ..][0..vd];
                inline for (0..vd / 8) |blk| o[blk] = o[blk] + a * @as(V8, vk[blk * 8 ..][0..8].*);
            }

            const gate: V8 = @splat(round32(sig(g[t * H + h])));
            const y_out = y[(t * H + h) * vd ..][0..vd];
            inline for (0..vd / 8) |blk| y_out[blk * 8 ..][0..8].* = round32Vec(8, round32Vec(8, o[blk]) * gate);
        }
    }
    if (cache) |c| c.position = @intCast(total);
}

/// Initial-history reference path retained for direct comparison with persistent decode.
pub fn mix(a: std.mem.Allocator, y: []f32, q: []const f32, kv: []const f32, w: []const f32, b: []const f32, g: []const f32, shape: Shape, rows: u32, pos0: u32) !void {
    return mixImpl(a, y, q, kv, w, b, g, shape, rows, pos0, null);
}

/// Append only new K/V rows; old projections and attention state are never recomputed.
pub fn append(a: std.mem.Allocator, y: []f32, q: []const f32, kv: []const f32, w: []const f32, b: []const f32, g: []const f32, shape: Shape, rows: u32, cache: *Cache) !void {
    return mixImpl(a, y, q, kv, w, b, g, shape, rows, cache.position, cache);
}

fn refMixImpl(alloc: std.mem.Allocator, y: []f32, q: []const f32, kv: []const f32, w_rms: []const f32, kvb: []const f32, g: []const f32, s: Shape, rows: u32, pos0: u32, cache: ?*Cache) !void {
    const H = s.heads;
    const T = rows;
    const past = if (cache) |c| c.position else 0;
    const total = past + T;
    const lat_t = try alloc.alloc(f32, T * lat);
    defer alloc.free(lat_t);
    const krope = if (cache) |c| c.rope[0 .. total * rope_dim] else try alloc.alloc(f32, T * rope_dim);
    defer if (cache == null) alloc.free(krope);
    const qrope = try alloc.alloc(f32, T * H * rope_dim);
    defer alloc.free(qrope);
    const k_nope = if (cache) |c| c.k_nope[0 .. total * H * nope] else try alloc.alloc(f32, T * H * nope);
    defer if (cache == null) alloc.free(k_nope);
    const v = if (cache) |c| c.value[0 .. total * H * vd] else try alloc.alloc(f32, T * H * vd);
    defer if (cache == null) alloc.free(v);
    for (0..T) |t| {
        var ss: f32 = 0;
        for (0..lat) |i| ss += kv[t * key + i] * kv[t * key + i];
        const rstd = 1.0 / @sqrt(ss / @as(f32, lat) + s.eps);
        for (0..lat) |i| lat_t[t * lat + i] = round32(round32(kv[t * key + i] * rstd) * w_rms[i]);
        const pos = pos0 + @as(u32, @intCast(t));
        for (0..nfreq) |i| {
            const angle = @as(f64, @floatFromInt(pos)) / std.math.pow(f64, s.theta, @as(f64, @floatFromInt(2 * i)) / rope_dim);
            const c_f: f32 = @floatCast(@cos(angle));
            const sn_f: f32 = @floatCast(@sin(angle));
            const kz = kv[t * key + lat ..][0..rope_dim];
            krope[(past + t) * rope_dim + i] = round32(kz[2 * i] * c_f - kz[2 * i + 1] * sn_f);
            krope[(past + t) * rope_dim + nfreq + i] = round32(kz[2 * i + 1] * c_f + kz[2 * i] * sn_f);
            for (0..H) |h| {
                const qz = q[(t * H + h) * qd + nope ..][0..rope_dim];
                qrope[(t * H + h) * rope_dim + i] = round32(qz[2 * i] * c_f - qz[2 * i + 1] * sn_f);
                qrope[(t * H + h) * rope_dim + nfreq + i] = round32(qz[2 * i + 1] * c_f + qz[2 * i] * sn_f);
            }
        }
    }
    for (0..H) |h| for (0..T) |t| {
        for (0..nope) |d| {
            var acc: f32 = 0;
            for (0..lat) |c| acc += lat_t[t * lat + c] * kvb[(h * (nope + vd) + d) * lat + c];
            k_nope[((past + t) * H + h) * nope + d] = round32(acc);
        }
        for (0..vd) |d| {
            var acc: f32 = 0;
            for (0..lat) |c| acc += lat_t[t * lat + c] * kvb[(h * (nope + vd) + nope + d) * lat + c];
            v[((past + t) * H + h) * vd + d] = round32(acc);
        }
    };
    const sc = s.scale();
    const scores = try alloc.alloc(f32, H * T * total);
    defer alloc.free(scores);
    for (0..H) |h| for (0..T) |t| {
        var m: f32 = -std.math.inf(f32);
        const r = scores[(h * T + t) * total ..][0..total];
        for (0..past + t + 1) |k| {
            var p: f32 = 0;
            for (0..nope) |d| p += q[(t * H + h) * qd + d] * k_nope[(k * H + h) * nope + d];
            for (0..rope_dim) |d| p += qrope[(t * H + h) * rope_dim + d] * krope[k * rope_dim + d];
            r[k] = p * sc;
            m = @max(m, r[k]);
        }
        var den: f32 = 0;
        for (0..past + t + 1) |k| {
            r[k] = @exp(r[k] - m);
            den += r[k];
        }
        for (0..past + t + 1) |k| r[k] /= den;
        var o: [vd]f32 = @splat(0);
        for (0..past + t + 1) |k| for (0..vd) |d| {
            o[d] += r[k] * v[(k * H + h) * vd + d];
        };
        const gate = round32(sig(g[t * H + h]));
        for (0..vd) |d| y[(t * H + h) * vd + d] = round32(round32(o[d]) * gate);
    };
    if (cache) |c| c.position = total;
}

test "round32Vec matches scalar round32 on ties, signed zeros, infinities, NaN payloads, and random bits" {
    const edges = [_]u32{ 0, 0x8000_0000, 1, 0x007f_ffff, 0x3f80_7fff, 0x3f80_8000, 0x3f81_8000, 0xbf81_8000, 0x7f7f_8000, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0x7f80_0001, 0xff80_0123, 0x7fff_ffff, 0xffff_ffff };
    var idx: usize = 0;
    while (idx < edges.len) : (idx += 8) {
        var in: [8]f32 = undefined;
        for (0..8) |j| in[j] = @bitCast(edges[idx + j]);
        const got8: [8]f32 = round32Vec(8, in);
        const got4a: [4]f32 = round32Vec(4, in[0..4].*);
        const got4b: [4]f32 = round32Vec(4, in[4..8].*);
        for (0..8) |j| {
            const want: u32 = @bitCast(round32(in[j]));
            try std.testing.expectEqual(want, @as(u32, @bitCast(got8[j])));
            try std.testing.expectEqual(want, @as(u32, @bitCast(if (j < 4) got4a[j] else got4b[j - 4])));
        }
    }
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (0..2048) |_| {
        var in: [8]f32 = undefined;
        for (&in) |*x| x.* = @bitCast(rng.int(u32));
        const got: [8]f32 = round32Vec(8, in);
        for (in, got) |x, y_val| try std.testing.expectEqual(@as(u32, @bitCast(round32(x))), @as(u32, @bitCast(y_val)));
    }
}

test "vectorized MLA mix and append match the scalar reference bit for bit across batch and cache edges" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x18128);
    const rng = prng.random();
    const cases = [_]struct { heads: u32, past: u32, rows: u32, pos0: u32 }{
        .{ .heads = 2, .past = 0, .rows = 1, .pos0 = 0 },
        .{ .heads = 2, .past = 0, .rows = 3, .pos0 = 7 },
        .{ .heads = 3, .past = 0, .rows = 5, .pos0 = 13 },
        .{ .heads = 2, .past = 0, .rows = 9, .pos0 = 128 },
        .{ .heads = 2, .past = 1, .rows = 1, .pos0 = 0 },
        .{ .heads = 2, .past = 7, .rows = 3, .pos0 = 0 },
        .{ .heads = 2, .past = 9, .rows = 7, .pos0 = 0 },
        .{ .heads = 2, .past = 17, .rows = 1, .pos0 = 0 },
    };
    for (cases) |tc| {
        const H: usize = tc.heads;
        const T: usize = tc.rows;
        const shape = Shape{ .heads = tc.heads, .eps = 1e-6, .theta = 6_000_000.0 };
        const q = try a.alloc(f32, T * H * qd);
        defer a.free(q);
        const kv = try a.alloc(f32, T * key);
        defer a.free(kv);
        const w_rms = try a.alloc(f32, lat);
        defer a.free(w_rms);
        const kvb = try a.alloc(f32, H * (nope + vd) * lat);
        defer a.free(kvb);
        const g = try a.alloc(f32, T * H);
        defer a.free(g);
        const y_want = try a.alloc(f32, T * H * vd);
        defer a.free(y_want);
        const y_got = try a.alloc(f32, T * H * vd);
        defer a.free(y_got);
        for (q) |*x| x.* = round32((rng.float(f32) * 2 - 1) * 0.5);
        for (kv) |*x| x.* = round32((rng.float(f32) * 2 - 1) * 0.5);
        for (w_rms) |*x| x.* = round32(0.5 + rng.float(f32));
        for (kvb) |*x| x.* = round32((rng.float(f32) * 2 - 1) * 0.1);
        for (g) |*x| x.* = round32((rng.float(f32) * 2 - 1) * 1.5);
        if (tc.past == 0) {
            try refMixImpl(a, y_want, q, kv, w_rms, kvb, g, shape, tc.rows, tc.pos0, null);
            try mix(a, y_got, q, kv, w_rms, kvb, g, shape, tc.rows, tc.pos0);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(y_want), std.mem.sliceAsBytes(y_got));
        } else {
            const cap = tc.past + tc.rows + 2;
            var c_want = try Cache.init(a, tc.heads, cap);
            defer {
                a.free(c_want.k_nope);
                a.free(c_want.value);
                a.free(c_want.rope);
            }
            var c_got = try Cache.init(a, tc.heads, cap);
            defer {
                a.free(c_got.k_nope);
                a.free(c_got.value);
                a.free(c_got.rope);
            }
            for (c_want.k_nope) |*x| x.* = round32((rng.float(f32) * 2 - 1) * 0.5);
            for (c_want.value) |*x| x.* = round32((rng.float(f32) * 2 - 1) * 0.5);
            for (c_want.rope) |*x| x.* = round32((rng.float(f32) * 2 - 1) * 0.5);
            @memcpy(c_got.k_nope, c_want.k_nope);
            @memcpy(c_got.value, c_want.value);
            @memcpy(c_got.rope, c_want.rope);
            c_want.position = tc.past;
            c_got.position = tc.past;
            try refMixImpl(a, y_want, q, kv, w_rms, kvb, g, shape, tc.rows, c_want.position, &c_want);
            try append(a, y_got, q, kv, w_rms, kvb, g, shape, tc.rows, &c_got);
            try std.testing.expectEqual(c_want.position, c_got.position);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(y_want), std.mem.sliceAsBytes(y_got));
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(c_want.k_nope), std.mem.sliceAsBytes(c_got.k_nope));
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(c_want.value), std.mem.sliceAsBytes(c_got.value));
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(c_want.rope), std.mem.sliceAsBytes(c_got.rope));
        }
    }
}
