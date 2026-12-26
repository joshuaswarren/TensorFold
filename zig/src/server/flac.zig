//! A 16-bit FLAC stream of a speech take: STREAMINFO, 4096-sample frames, fixed-predictor subframes, Rice residuals.
const std = @import("std");
const builtin = @import("builtin");
const bits_mod = @import("flac_bits.zig");
const quantize16 = @import("audio_out.zig").quantize16;
const Allocator = std.mem.Allocator;

pub const block_size = 4096;
pub const Bits = bits_mod.Bits;
pub const putNumber = bits_mod.putNumber;
pub const crc8 = bits_mod.crc8;
pub const crc16 = bits_mod.crc16;

const FastBits = bits_mod.FastBits;
const V8f = @Vector(8, f32);
const V8i = @Vector(8, i32);
const V8u = @Vector(8, u32);
const V8s = @Vector(8, i16);

/// The frame header's rate code: a listed rate, else 16 bits of Hz or tens of Hz, else STREAMINFO's (0).
fn rateCode(rate: u32) u4 {
    return switch (rate) {
        88200 => 1,
        176400 => 2,
        192000 => 3,
        8000 => 4,
        16000 => 5,
        22050 => 6,
        24000 => 7,
        32000 => 8,
        44100 => 9,
        48000 => 10,
        96000 => 11,
        else => if (rate <= 0xFFFF) 13 else if (rate % 10 == 0 and rate / 10 <= 0xFFFF) 14 else 0,
    };
}

pub fn predict(s: []const i16, order: usize, i: usize) i64 {
    return switch (order) {
        0 => 0,
        1 => s[i - 1],
        2 => 2 * @as(i64, s[i - 1]) - s[i - 2],
        3 => 3 * @as(i64, s[i - 1]) - 3 * @as(i64, s[i - 2]) + s[i - 3],
        4 => 4 * @as(i64, s[i - 1]) - 6 * @as(i64, s[i - 2]) + 4 * @as(i64, s[i - 3]) - s[i - 4],
        else => unreachable,
    };
}

inline fn fold32(r: i32) u32 {
    return @bitCast((r << 1) ^ (r >> 31));
}

inline fn foldVec(r: V8i) V8u {
    return @bitCast((r << @as(V8i, @splat(1))) ^ (r >> @as(V8i, @splat(31))));
}

inline fn loadV8i(s: []const i16, i: usize) V8i {
    const raw: V8s = s[i..][0..8].*;
    return raw;
}

inline fn shiftIn(prev: i32, cur: V8i) V8i {
    const p: V8i = @splat(prev);
    return @shuffle(i32, p, cur, [8]i32{ 0, -1, -2, -3, -4, -5, -6, -7 });
}

inline fn sumLanes(v: V8u) u64 {
    var total: u64 = 0;
    inline for (0..8) |lane| total += v[lane];
    return total;
}

/// Exact sum of zigzag-folded residuals for every fixed predictor order 0..max_order in one cascaded pass.
fn cascadedResidualSums(s: []const i16, max_order: usize) [5]u64 {
    var sums: [5]u64 = @splat(0);
    var p = [4]i32{ 0, 0, 0, 0 };
    const head: usize = @min(s.len, 4);
    for (0..head) |i| {
        var r: i32 = s[i];
        sums[0] += fold32(r);
        inline for (0..3) |d| {
            const prev = p[d];
            p[d] = r;
            if (i <= d) break;
            r -= prev;
            sums[d + 1] += fold32(r);
            if (d == 2) p[3] = r;
        }
    }
    if (s.len <= 4) return sums;

    var vs: [5]V8u = @splat(@splat(0));
    var i: usize = 4;
    while (i + 8 <= s.len) : (i += 8) {
        const v0 = loadV8i(s, i);
        const v1 = v0 - shiftIn(p[0], v0);
        const v2 = v1 - shiftIn(p[1], v1);
        const v3 = v2 - shiftIn(p[2], v2);
        const v4 = v3 - shiftIn(p[3], v3);
        p = .{ v0[7], v1[7], v2[7], v3[7] };
        vs[0] += foldVec(v0);
        vs[1] += foldVec(v1);
        vs[2] += foldVec(v2);
        vs[3] += foldVec(v3);
        vs[4] += foldVec(v4);
    }
    for (0..max_order + 1) |o| sums[o] += sumLanes(vs[o]);
    while (i < s.len) : (i += 1) {
        const r0: i32 = s[i];
        const r1 = r0 - p[0];
        const r2 = r1 - p[1];
        const r3 = r2 - p[2];
        const r4 = r3 - p[3];
        p = .{ r0, r1, r2, r3 };
        sums[0] += fold32(r0);
        sums[1] += fold32(r1);
        sums[2] += fold32(r2);
        sums[3] += fold32(r3);
        sums[4] += fold32(r4);
    }
    return sums;
}

/// Exact lower bound on Rice bits from `sum_u`: S = 2^k Q + R with 0 <= R <= m * (2^k - 1).
inline fn minBitsForOrder(hdr: u64, m: u64, sum_u: u64, k: u5) u64 {
    const mask: u64 = (@as(u64, 1) << k) - 1;
    const max_rem = m * mask;
    const min_q = if (sum_u > max_rem) (sum_u - max_rem + mask) >> k else 0;
    return hdr + m * (1 + @as(u64, k)) + min_q;
}

/// Exact upper bound on Rice bits from `sum_u`: sum(u_i >> k) <= sum_u >> k.
inline fn maxBitsForOrder(hdr: u64, m: u64, sum_u: u64, k: u5) u64 {
    return hdr + m * (1 + @as(u64, k)) + (sum_u >> k);
}

inline fn residualVec(comptime order: usize, s: []const i16, pos: usize) V8i {
    const v0 = loadV8i(s, pos);
    return switch (order) {
        0 => v0,
        1 => v0 - loadV8i(s, pos - 1),
        2 => (v0 + loadV8i(s, pos - 2)) - (loadV8i(s, pos - 1) << @as(V8i, @splat(1))),
        3 => (v0 - loadV8i(s, pos - 3)) + @as(V8i, @splat(3)) * (loadV8i(s, pos - 2) - loadV8i(s, pos - 1)),
        4 => (v0 + loadV8i(s, pos - 4)) - ((loadV8i(s, pos - 1) + loadV8i(s, pos - 3)) << @as(V8i, @splat(2))) +
            @as(V8i, @splat(6)) * loadV8i(s, pos - 2),
        else => unreachable,
    };
}

/// Materializes folded residuals for `order` into `u_out` and sums exact quotients for k in [k_lo, k_hi] in one pass.
fn evalOrderComptime(comptime order: usize, s: []const i16, u_out: []u32, k_lo: u5, k_hi: u5, q_sums: *[15]u64) void {
    const m = s.len - order;
    const k_count: usize = @as(usize, k_hi) - k_lo + 1;
    const shift_lo: @Vector(8, u5) = @splat(k_lo);
    const ones: @Vector(8, u5) = @splat(1);
    var idx: usize = 0;
    switch (k_count) {
        inline 1...4 => |n_k| {
            var acc: [n_k]V8u = @splat(@splat(0));
            while (idx + 8 <= m) : (idx += 8) {
                const uv = foldVec(residualVec(order, s, order + idx));
                u_out[idx..][0..8].* = uv;
                var w = uv >> shift_lo;
                acc[0] += w;
                inline for (1..n_k) |j| {
                    w >>= ones;
                    acc[j] += w;
                }
            }
            inline for (0..n_k) |j| q_sums[j] = sumLanes(acc[j]);
        },
        else => {
            var acc: [15]V8u = @splat(@splat(0));
            while (idx + 8 <= m) : (idx += 8) {
                const uv = foldVec(residualVec(order, s, order + idx));
                u_out[idx..][0..8].* = uv;
                var w = uv >> shift_lo;
                acc[0] += w;
                for (1..k_count) |j| {
                    w >>= ones;
                    acc[j] += w;
                }
            }
            for (0..k_count) |j| q_sums[j] = sumLanes(acc[j]);
        },
    }
    while (idx < m) : (idx += 1) {
        const pos = order + idx;
        const uv = fold32(@as(i32, s[pos]) - @as(i32, @intCast(predict(s, order, pos))));
        u_out[idx] = uv;
        var w = uv >> k_lo;
        q_sums[0] += w;
        for (1..k_count) |j| {
            w >>= 1;
            q_sums[j] += w;
        }
    }
}

const SubframePlan = struct {
    mode: enum { constant, verbatim, fixed },
    bits: u64,
    order: usize = 0,
    k: u5 = 0,
    buf_idx: u1 = 0,
};

/// Selects constant, verbatim, or lowest-cost fixed predictor (exact lexicographic tie-breaking on order, then k).
fn planSubframe(s: []const i16, bufs: [2][]u32) SubframePlan {
    if (std.mem.allEqual(i16, s, s[0])) return .{ .mode = .constant, .bits = 24 };
    const max_order: usize = @min(4, s.len - 1);
    const sums = cascadedResidualSums(s, max_order);
    var order_list = [5]usize{ 0, 1, 2, 3, 4 };
    const count = max_order + 1;
    for (1..count) |i| {
        const cur = order_list[i];
        var j = i;
        while (j > 0 and sums[cur] < sums[order_list[j - 1]]) : (j -= 1) order_list[j] = order_list[j - 1];
        order_list[j] = cur;
    }

    var best: SubframePlan = .{ .mode = .verbatim, .bits = 8 + 16 * @as(u64, s.len) };
    var work_idx: u1 = 1;
    var q_sums: [15]u64 = undefined;
    for (order_list[0..count]) |order| {
        const m = s.len - order;
        const hdr: u64 = 8 + 16 * @as(u64, order) + 2 + 4 + 4;
        const allow_tie = best.mode == .fixed and order < best.order;
        var order_ub: u64 = std.math.maxInt(u64);
        for (0..15) |ki| order_ub = @min(order_ub, maxBitsForOrder(hdr, m, sums[order], @intCast(ki)));
        var k_lo: u5 = 15;
        var k_hi: u5 = 0;
        for (0..15) |ki| {
            const k: u5 = @intCast(ki);
            const lb = minBitsForOrder(hdr, m, sums[order], k);
            if (lb <= order_ub and (lb < best.bits or (allow_tie and lb == best.bits))) {
                if (k_lo == 15) k_lo = k;
                k_hi = k;
            }
        }
        if (k_lo == 15) continue;
        switch (order) {
            inline 0...4 => |o| evalOrderComptime(o, s, bufs[work_idx][0..m], k_lo, k_hi, &q_sums),
            else => unreachable,
        }
        var improved = false;
        for (@as(usize, k_lo)..@as(usize, k_hi) + 1) |ki| {
            const k: u5 = @intCast(ki);
            const bits = hdr + @as(u64, m) * (1 + @as(u64, k)) + q_sums[ki - k_lo];
            const better = bits < best.bits or (bits == best.bits and best.mode == .fixed and
                (order < best.order or (order == best.order and k < best.k)));
            if (better) {
                best = .{ .mode = .fixed, .bits = bits, .order = order, .k = k, .buf_idx = work_idx };
                improved = true;
            }
        }
        if (improved) work_idx ^= 1;
    }
    return best;
}

fn writeSubframe(w: *FastBits, s: []const i16, plan: SubframePlan, best_u: []const u32) void {
    switch (plan.mode) {
        .constant => {
            w.putSmall(0, 8);
            w.putSmall(@as(u16, @bitCast(s[0])), 16);
        },
        .verbatim => {
            std.debug.assert(w.used == 0);
            w.dst[w.pos] = 0b10;
            w.pos += 1;
            var i: usize = 0;
            while (i + 8 <= s.len) : (i += 8) {
                const raw: @Vector(8, u16) = @bitCast(s[i..][0..8].*);
                const be: @Vector(8, u16) = if (comptime builtin.cpu.arch.endian() == .little) @byteSwap(raw) else raw;
                w.dst[w.pos..][0..16].* = @as(@Vector(16, u8), @bitCast(be));
                w.pos += 16;
            }
            while (i < s.len) : (i += 1) {
                std.mem.writeInt(u16, w.dst[w.pos..][0..2], @bitCast(s[i]), .big);
                w.pos += 2;
            }
        },
        .fixed => {
            w.putSmall(@as(u64, 8 + plan.order) << 1, 8);
            for (s[0..plan.order]) |x| w.putSmall(@as(u16, @bitCast(x)), 16);
            w.putSmall(plan.k, 2 + 4 + 4); // Rice coding with 4-bit parameters, partition order 0
            w.flushBytes();
            const k = plan.k;
            const mask: u32 = (@as(u32, 1) << k) - 1;
            const tail_bits: u7 = @as(u7, 1) + k;
            const pair_q: u32 = 28 - tail_bits;
            const lead_bit: u64 = @as(u64, 1) << k;
            var buf = w.buf;
            var used = w.used;
            var pos = w.pos;
            const dst = w.dst;
            const residuals = best_u[0 .. s.len - plan.order];
            var i: usize = 0;
            while (i + 2 <= residuals.len) : (i += 2) {
                const r0 = residuals[i];
                const r1 = residuals[i + 1];
                const q0 = r0 >> k;
                const q1 = r1 >> k;
                if (q0 <= pair_q and q1 <= pair_q) {
                    const c0: u7 = @intCast(@as(u7, @intCast(q0)) + tail_bits);
                    const c1: u7 = @intCast(@as(u7, @intCast(q1)) + tail_bits);
                    buf |= (lead_bit | (r0 & mask)) << @intCast(64 - used - c0);
                    used += c0;
                    buf |= (lead_bit | (r1 & mask)) << @intCast(64 - used - c1);
                    used += c1;
                    std.mem.writeInt(u64, dst[pos..][0..8], buf, .big);
                    const bytes = used >> 3;
                    pos += bytes;
                    buf <<= @intCast(bytes << 3);
                    used &= 7;
                } else {
                    w.buf = buf;
                    w.used = used;
                    w.pos = pos;
                    w.putRice(r0, k, mask);
                    w.putRice(r1, k, mask);
                    w.flushBytes();
                    buf = w.buf;
                    used = w.used;
                    pos = w.pos;
                }
            }
            w.buf = buf;
            w.used = used;
            w.pos = pos;
            if (i < residuals.len) w.putRice(residuals[i], k, mask);
        },
    }
}

/// Quantizes `take` to 16-bit PCM matching `quantize16` and computes the interleaved little-endian MD5 digest.
fn quantizeAndHash(take: []const f32, s: []i16, channels: u8) [16]u8 {
    const lo: V8f = @splat(-1.0);
    const hi: V8f = @splat(1.0);
    const scale: V8f = @splat(32767.0);
    var i: usize = 0;
    while (i + 8 <= take.len) : (i += 8) {
        const q32: V8i = @intFromFloat(@max(lo, @min(@as(V8f, take[i..][0..8].*), hi)) * scale);
        const q16: V8s = @truncate(q32);
        s[i..][0..8].* = q16;
    }
    while (i < take.len) : (i += 1) s[i] = quantize16(take[i]);

    var md5 = std.crypto.hash.Md5.init(.{});
    if (comptime builtin.cpu.arch.endian() == .little) {
        if (channels == 1) {
            md5.update(std.mem.sliceAsBytes(s));
            return md5.finalResult();
        }
        if (channels == 2) {
            var buf: [2048]i16 = undefined;
            var at: usize = 0;
            while (at < s.len) {
                const take_n: usize = @min(1024, s.len - at);
                const src = s[at..][0..take_n];
                var j: usize = 0;
                while (j + 8 <= take_n) : (j += 8) {
                    const v: V8s = src[j..][0..8].*;
                    buf[2 * j ..][0..8].* = @shuffle(i16, v, undefined, [8]i32{ 0, 0, 1, 1, 2, 2, 3, 3 });
                    buf[2 * j + 8 ..][0..8].* = @shuffle(i16, v, undefined, [8]i32{ 4, 4, 5, 5, 6, 6, 7, 7 });
                }
                while (j < take_n) : (j += 1) buf[2 * j ..][0..2].* = .{ src[j], src[j] };
                md5.update(std.mem.sliceAsBytes(buf[0 .. take_n * 2]));
                at += take_n;
            }
            return md5.finalResult();
        }
    }
    var buf: [4096]u8 = undefined;
    var pos: usize = 0;
    for (s) |q| {
        if (pos + 2 * @as(usize, channels) > buf.len) {
            md5.update(buf[0..pos]);
            pos = 0;
        }
        const le = std.mem.toBytes(std.mem.nativeToLittle(i16, q));
        for (0..channels) |_| {
            buf[pos..][0..2].* = le;
            pos += 2;
        }
    }
    if (pos > 0) md5.update(buf[0..pos]);
    return md5.finalResult();
}

/// The take quantized as the WAV reply quantizes it, each sample on every channel, as a FLAC stream.
pub fn encode(a: Allocator, take: []const f32, rate: u32, channels: u8) Allocator.Error![]u8 {
    const s = try a.alloc(i16, take.len);
    defer a.free(s);
    const digest = quantizeAndHash(take, s, channels);

    const scratch_n: usize = @min(s.len, block_size);
    const u_scratch = try a.alloc(u32, 2 * scratch_n);
    defer a.free(u_scratch);
    const u_bufs = [2][]u32{ u_scratch[0..scratch_n], u_scratch[scratch_n .. 2 * scratch_n] };

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.ensureTotalCapacity(a, 42 + s.len * @as(usize, channels) + 64);

    // STREAMINFO metadata block: 42 bytes fixed (8-byte block header + 34-byte payload).
    out.appendSliceAssumeCapacity("fLaC\x80\x00\x00\x22");
    const most: u16 = @intCast(std.math.clamp(s.len, 16, block_size));
    {
        var head: FastBits = .{ .dst = out.allocatedSlice().ptr, .pos = out.items.len, .cap = out.capacity };
        head.putSmall(most, 16);
        head.putSmall(most, 16);
        head.putSmall(0, 24 + 24);
        head.putSmall(rate & 0xFFFFF, 20);
        head.putSmall((channels - 1) & 0x7, 3);
        head.putSmall(16 - 1, 5);
        head.putSmall(@as(u64, s.len) & 0xF_FFFF_FFFF, 36);
        out.items.len = head.finishByteAlign();
    }
    out.appendSliceAssumeCapacity(&digest);

    const code = rateCode(rate);
    var at: usize = 0;
    var number: u64 = 0;
    while (at < s.len) : (number += 1) {
        const n: usize = @min(block_size, s.len - at);
        const block = s[at..][0..n];
        const plan = planSubframe(block, u_bufs);
        const frame_need: usize = 16 + @as(usize, @intCast((plan.bits * @as(u64, channels) + 7) >> 3)) + 2 + 8;
        try out.ensureUnusedCapacity(a, frame_need);

        const start = out.items.len;
        var w: FastBits = .{ .dst = out.allocatedSlice().ptr, .pos = start, .cap = out.capacity };
        w.putSmall(0x3FFE << 2, 16);
        w.putSmall(if (n == block_size) 12 else 7, 4);
        w.putSmall(code, 4);
        w.putSmall((channels - 1) & 0xF, 4);
        w.putSmall(4 << 1, 4);
        w.putNumber(number);
        if (n != block_size) w.putSmall(n - 1, 16);
        if (code == 13) w.putSmall(rate & 0xFFFF, 16) else if (code == 14) w.putSmall((rate / 10) & 0xFFFF, 16);
        const hdr_end = w.finishByteAlign();
        w.dst[hdr_end] = crc8(w.dst[start..hdr_end]);
        w.pos = hdr_end + 1;
        const sub_start = w.pos;

        writeSubframe(&w, block, plan, u_bufs[plan.buf_idx]);
        if (channels > 1) {
            w.flushBytes();
            const full_bytes = w.pos - sub_start;
            const rem_bits = w.used;
            const tail_val: u64 = if (rem_bits > 0) w.buf >> @intCast(64 - rem_bits) else 0;
            for (1..channels) |_| w.appendBitRange(w.dst + sub_start, full_bytes, rem_bits, tail_val);
        }
        const body_end = w.finishByteAlign();
        std.mem.writeInt(u16, w.dst[body_end..][0..2], crc16(w.dst[start..body_end]), .big);
        out.items.len = body_end + 2;
        at += n;
    }
    return out.toOwnedSlice(a);
}

test {
    _ = @import("flac_test.zig");
}
