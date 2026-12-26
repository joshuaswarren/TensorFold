//! FLAC streams decoded back to their 16-bit samples by a reader of the format's own: headers, CRCs, MD5 and subframes.
const std = @import("std");
const flac = @import("flac.zig");
const quantize16 = @import("audio_out.zig").quantize16;
const Allocator = std.mem.Allocator;

const Reader = struct {
    bytes: []const u8,
    at: usize = 0, // in bits

    fn bits(r: *Reader, count: u7) !u64 {
        var v: u64 = 0;
        for (0..count) |_| {
            if (r.at >= 8 * r.bytes.len) return error.Short;
            v = (v << 1) | ((r.bytes[r.at / 8] >> @intCast(7 - r.at % 8)) & 1);
            r.at += 1;
        }
        return v;
    }

    fn unary(r: *Reader) !u64 {
        var q: u64 = 0;
        while (try r.bits(1) == 0) q += 1;
        return q;
    }

    fn signed(r: *Reader) !i16 {
        return @bitCast(@as(u16, @intCast(try r.bits(16))));
    }

    fn byte(r: *Reader) usize {
        std.debug.assert(r.at % 8 == 0);
        return r.at / 8;
    }
};

const Decoded = struct { rate: u32, channels: u8, samples: []i16 };

/// The interleaved samples of a stream `flac.encode` wrote, every check of the format applied on the way.
fn decode(a: Allocator, bytes: []const u8) !Decoded {
    if (bytes.len < 42 or !std.mem.eql(u8, bytes[0..8], "fLaC\x80\x00\x00\x22")) return error.BadStream;
    var r: Reader = .{ .bytes = bytes, .at = 8 * 8 };
    const smallest = try r.bits(16);
    const largest = try r.bits(16);
    _ = try r.bits(48);
    const rate: u32 = @intCast(try r.bits(20));
    const channels: u8 = @intCast(try r.bits(3) + 1);
    if (try r.bits(5) != 15) return error.BadStream;
    const total: usize = @intCast(try r.bits(36));
    const digest = bytes[r.byte()..][0..16];
    r.at += 16 * 8;
    const out = try a.alloc(i16, total * channels);
    errdefer a.free(out);
    const block = try a.alloc(i16, flac.block_size);
    defer a.free(block);
    var done: usize = 0;
    var number: u64 = 0;
    while (r.byte() < bytes.len) : (number += 1) {
        const start = r.byte();
        if (try r.bits(16) != 0xFFF8) return error.BadSync;
        const size_code = try r.bits(4);
        const rate_code = try r.bits(4);
        if (try r.bits(4) != channels - 1 or try r.bits(4) != 8) return error.BadFrame;
        const lead_byte = bytes[r.byte()];
        const length: usize = if (lead_byte < 0x80) 1 else @clz(~lead_byte);
        var got: u64 = try r.bits(8) & (if (length == 1) 0x7F else @as(u64, 0xFF) >> @intCast(length + 1));
        for (1..length) |_| {
            const next = try r.bits(8);
            if (next & 0xC0 != 0x80) return error.BadNumber;
            got = (got << 6) | (next & 0x3F);
        }
        const shortest: usize = if (got < 0x80) 1 else if (got < 0x800) 2 else if (got < 0x10000) 3 else if (got < 0x200000) 4 else 5;
        if (got != number or length != shortest) return error.BadNumber;
        const n: usize = switch (size_code) {
            12 => flac.block_size,
            7 => @intCast(try r.bits(16) + 1),
            else => return error.BadFrame,
        };
        if (rate_code == 13 or rate_code == 14) _ = try r.bits(16);
        if (try r.bits(8) != flac.crc8(bytes[start .. r.byte() - 1])) return error.BadCrc;
        for (0..channels) |c| {
            const head = try r.bits(8);
            const kind = head >> 1;
            const s = block[0..n];
            if (kind == 0) {
                @memset(s, try r.signed());
            } else if (kind == 1) {
                for (s) |*x| x.* = try r.signed();
            } else if (kind >= 8 and kind <= 12) {
                const order: usize = @intCast(kind - 8);
                for (s[0..order]) |*x| x.* = try r.signed();
                if (try r.bits(6) != 0) return error.BadResidual;
                const k: u7 = @intCast(try r.bits(4));
                for (order..n) |i| {
                    const u = (try r.unary() << @intCast(k)) | try r.bits(k);
                    const residual: i64 = if (u & 1 == 0) @intCast(u >> 1) else -@as(i64, @intCast(u >> 1)) - 1;
                    s[i] = @intCast(flac.predict(s, order, i) + residual);
                }
            } else return error.BadSubframe;
            for (s, 0..) |x, i| out[(done + i) * channels + c] = x;
        }
        r.at = (r.at + 7) / 8 * 8;
        if (try r.bits(16) != flac.crc16(bytes[start .. r.byte() - 2])) return error.BadCrc;
        if (n != flac.block_size and done + n != total) return error.BadFrame;
        if (n < smallest and done + n != total or n > largest) return error.BadFrame;
        done += n;
    }
    if (done != total) return error.BadFrame;
    var md5 = std.crypto.hash.Md5.init(.{});
    md5.update(std.mem.sliceAsBytes(out));
    var want: [16]u8 = undefined;
    md5.final(&want);
    if (!std.mem.eql(u8, &want, digest)) return error.BadDigest;
    return .{ .rate = rate, .channels = channels, .samples = out };
}

fn expectRoundTrip(take: []const f32, rate: u32, channels: u8) !void {
    const a = std.testing.allocator;
    const bytes = try flac.encode(a, take, rate, channels);
    defer a.free(bytes);
    const got = try decode(a, bytes);
    defer a.free(got.samples);
    try std.testing.expectEqual(rate, got.rate);
    try std.testing.expectEqual(channels, got.channels);
    try std.testing.expectEqual(take.len * channels, got.samples.len);
    for (take, 0..) |x, i| for (0..channels) |c| try std.testing.expectEqual(quantize16(x), got.samples[i * channels + c]);
}

test "flac: silence, a tone, full-scale square waves and noise decode to the WAV reply's samples" {
    const a = std.testing.allocator;
    const take = try a.alloc(f32, 3 * flac.block_size + 917);
    defer a.free(take);
    var prng: std.Random.DefaultPrng = .init(7);
    for (take, 0..) |*x, i| x.* = switch (i / 3000) {
        0 => if (i < 700) 0 else @floatCast(0.7 * @sin(0.05 * @as(f64, @floatFromInt(i)))),
        1 => if (i % 2 == 0) 1.0 else -1.0,
        2 => prng.random().float(f32) * 2 - 1,
        else => @floatCast(0.3 * @sin(0.001 * @as(f64, @floatFromInt(i)))),
    };
    for ([_]u8{ 1, 2 }) |channels| for ([_]u32{ 44100, 22050, 11025, 192000 }) |rate| try expectRoundTrip(take, rate, channels);
    try expectRoundTrip(take[0..1], 24000, 1);
    try expectRoundTrip(take[0..15], 24000, 2);
    try expectRoundTrip(take[0..flac.block_size], 48000, 1);
    try expectRoundTrip(take[0..0], 44100, 1);
    // the WAV reply's own samples: speech.zig's in-place quantization of the same take
    const bytes = try flac.encode(a, take, 44100, 1);
    defer a.free(bytes);
    const got = try decode(a, bytes);
    defer a.free(got.samples);
    const copy = try a.dupe(f32, take);
    defer a.free(copy);
    try std.testing.expectEqualSlices(u8, try @import("speech.zig").quantizeInPlace(copy), std.mem.sliceAsBytes(got.samples));
}

test "flac: frame numbers take the fewest bytes, as UTF-8 would" {
    const a = std.testing.allocator;
    for ([_]struct { u64, []const u8 }{
        .{ 0x7F, "\x7F" },                      .{ 0x80, "\xC2\x80" },                              .{ 0x7FF, "\xDF\xBF" },
        .{ 0x800, "\xE0\xA0\x80" },             .{ 0xFFFF, "\xEF\xBF\xBF" },                        .{ 0x10000, "\xF0\x90\x80\x80" },
        .{ 0x3FFFFFF, "\xFB\xBF\xBF\xBF\xBF" }, .{ (1 << 36) - 1, "\xFE\xBF\xBF\xBF\xBF\xBF\xBF" },
    }) |case| {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        var w: flac.Bits = .{ .out = &out, .a = a };
        try flac.putNumber(&w, case[0]);
        try std.testing.expectEqualSlices(u8, case[1], out.items);
    }
}

test "flac: a 30-second take at 44.1 kHz needs frame numbers past 0x7FF and still decodes" {
    const a = std.testing.allocator;
    const take = try a.alloc(f32, 0x801 * flac.block_size);
    defer a.free(take);
    for (take, 0..) |*x, i| x.* = @floatCast(0.25 * @sin(0.01 * @as(f64, @floatFromInt(i))));
    try expectRoundTrip(take, 44100, 1);
}

fn refCrc8(bytes: []const u8) u8 {
    var c: u8 = 0;
    for (bytes) |b| {
        c ^= b;
        for (0..8) |_| c = if (c & 0x80 != 0) (c << 1) ^ 0x07 else c << 1;
    }
    return c;
}

fn refCrc16(bytes: []const u8) u16 {
    var c: u16 = 0;
    for (bytes) |b| {
        c ^= @as(u16, b) << 8;
        for (0..8) |_| c = if (c & 0x8000 != 0) (c << 1) ^ 0x8005 else c << 1;
    }
    return c;
}

fn refFold(r: i64) u64 {
    return if (r >= 0) @intCast(2 * r) else @intCast(-2 * r - 1);
}

fn refRateCode(rate: u32) u4 {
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

/// Independent scalar FLAC encoder matching the original 75-pass bit-by-bit implementation byte for byte.
fn referenceEncode(a: Allocator, take: []const f32, rate: u32, channels: u8) Allocator.Error![]u8 {
    const s = try a.alloc(i16, take.len);
    defer a.free(s);
    var md5 = std.crypto.hash.Md5.init(.{});
    for (take, s) |x, *q| {
        q.* = quantize16(x);
        const le = std.mem.toBytes(std.mem.nativeToLittle(i16, q.*));
        for (0..channels) |_| md5.update(&le);
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var w: flac.Bits = .{ .out = &out, .a = a };
    try out.appendSlice(a, "fLaC\x80\x00\x00\x22");
    const most: u16 = @intCast(std.math.clamp(s.len, 16, flac.block_size));
    try w.put(most, 16);
    try w.put(most, 16);
    try w.put(0, 24 + 24);
    try w.put(rate, 20);
    try w.put(channels - 1, 3);
    try w.put(16 - 1, 5);
    try w.put(s.len, 36);
    try out.appendSlice(a, &md5.finalResult());
    var at: usize = 0;
    var number: u64 = 0;
    while (at < s.len) : (number += 1) {
        const n: usize = @min(flac.block_size, s.len - at);
        const start = out.items.len;
        const code = refRateCode(rate);
        try w.put(0x3FFE << 2, 16);
        try w.put(if (n == flac.block_size) 12 else 7, 4);
        try w.put(code, 4);
        try w.put(channels - 1, 4);
        try w.put(4 << 1, 4);
        try flac.putNumber(&w, number);
        if (n != flac.block_size) try w.put(n - 1, 16);
        if (code == 13) try w.put(rate, 16) else if (code == 14) try w.put(rate / 10, 16);
        try out.append(a, refCrc8(out.items[start..]));
        for (0..channels) |_| try refSubframe(&w, s[at..][0..n]);
        try w.flush();
        try out.appendSlice(a, &std.mem.toBytes(std.mem.nativeToBig(u16, refCrc16(out.items[start..]))));
        at += n;
    }
    return out.toOwnedSlice(a);
}

fn refSubframe(w: *flac.Bits, s: []const i16) Allocator.Error!void {
    if (std.mem.allEqual(i16, s, s[0])) {
        try w.put(0, 8);
        return w.put(@as(u16, @bitCast(s[0])), 16);
    }
    var best: struct { bits: u64, order: usize = 0, k: u6 = 0, fixed: bool = false } = .{ .bits = 8 + 16 * @as(u64, s.len) };
    for (0..@min(4, s.len - 1) + 1) |order| for (0..15) |k| {
        var bits: u64 = 8 + 16 * order + 2 + 4 + 4;
        for (order..s.len) |i| {
            bits += (refFold(s[i] - flac.predict(s, order, i)) >> @intCast(k)) + 1 + k;
            if (bits >= best.bits) break;
        }
        if (bits < best.bits) best = .{ .bits = bits, .order = order, .k = @intCast(k), .fixed = true };
    };
    if (!best.fixed) {
        try w.put(0b10, 8);
        for (s) |x| try w.put(@as(u16, @bitCast(x)), 16);
        return;
    }
    try w.put(@as(u64, 8 + best.order) << 1, 8);
    for (s[0..best.order]) |x| try w.put(@as(u16, @bitCast(x)), 16);
    try w.put(0, 2 + 4);
    try w.put(best.k, 4);
    for (best.order..s.len) |i| {
        const u = refFold(s[i] - flac.predict(s, best.order, i));
        try w.zeros(u >> best.k);
        try w.put(1, 1);
        try w.put(u, best.k);
    }
}

fn expectBitExact(a: Allocator, take: []const f32, rate: u32, channels: u8) !void {
    const want = try referenceEncode(a, take, rate, channels);
    defer a.free(want);
    const got = try flac.encode(a, take, rate, channels);
    defer a.free(got);
    try std.testing.expectEqualSlices(u8, want, got);
}

test "flac: table crc8 and slice-by-8 crc16 match bit-by-bit shift registers across all tails" {
    for (0..256) |b| {
        const one = [_]u8{@intCast(b)};
        try std.testing.expectEqual(refCrc8(&one), flac.crc8(&one));
        try std.testing.expectEqual(refCrc16(&one), flac.crc16(&one));
    }
    var prng: std.Random.DefaultPrng = .init(0xC8C16);
    var buf: [4099]u8 = undefined;
    prng.random().bytes(&buf);
    for (0..65) |len| {
        try std.testing.expectEqual(refCrc8(buf[0..len]), flac.crc8(buf[0..len]));
        try std.testing.expectEqual(refCrc16(buf[0..len]), flac.crc16(buf[0..len]));
    }
    for ([_]usize{ 255, 256, 257, 1023, 1024, 4096, 4099 }) |len| {
        try std.testing.expectEqual(refCrc8(buf[0..len]), flac.crc8(buf[0..len]));
        try std.testing.expectEqual(refCrc16(buf[0..len]), flac.crc16(buf[0..len]));
    }
}

test "flac: SIMD encoder is byte-for-byte identical to the scalar oracle across modes, edges, spikes and stereo alignments" {
    const a = std.testing.allocator;
    var prng: std.Random.DefaultPrng = .init(0xF1AC_01);
    const rnd = prng.random();

    // Cover every edge length around predictor orders, SIMD lanes, and block boundaries.
    const lens = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 31, 32, 33, 63, 64, 65, 4095, 4096, 4097 };
    const buf = try a.alloc(f32, 4097);
    defer a.free(buf);
    for (buf, 0..) |*x, i| {
        const t = @as(f64, @floatFromInt(i)) / 24000.0;
        x.* = @floatCast(0.5 * @sin(2.0 * std.math.pi * 220.0 * t) + 0.02 * (rnd.float(f32) * 2.0 - 1.0));
    }
    for (lens) |len| {
        try expectBitExact(a, buf[0..len], 24000, 1);
        try expectBitExact(a, buf[0..len], 44100, 2);
    }

    // Exercise constant, verbatim, fixed orders 0..4, clamp edges, and huge Rice quotients (q > 56).
    const special = try a.alloc(f32, 6 * flac.block_size);
    defer a.free(special);
    for (0..flac.block_size) |i| {
        special[i] = 0.25; // constant
        special[flac.block_size + i] = if (i % 2 == 0) 1.5 else -1.5; // clamped square -> verbatim, max d4
        special[2 * flac.block_size + i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) / 32767.0; // small order 0
        special[3 * flac.block_size + i] = if (i == 100 or i == 101 or i == 102) (if (i == 101) -1.0 else 1.0) else 0.0;
        const x = @as(f64, @floatFromInt(i)) / 4096.0;
        special[4 * flac.block_size + i] = @floatCast(0.8 * @sin(2.0 * std.math.pi * 3.0 * x)); // smooth -> high fixed order
        special[5 * flac.block_size + i] = switch (i % 8) {
            0 => -0.0,
            1 => 0.0,
            2 => 1.0 / 32767.0,
            3 => -1.0 / 32767.0,
            4 => 0.5 / 32767.0,
            5 => -0.5 / 32767.0,
            6 => 1.0,
            else => -1.0,
        };
    }
    try expectBitExact(a, special, 44100, 1);
    try expectBitExact(a, special, 44100, 2);

    // Rate codes: listed (8000), 16-bit Hz (11025, code 13), tens-of-Hz (100000, code 14), STREAMINFO-only (100001).
    for ([_]u32{ 8000, 11025, 100000, 100001 }) |rate| try expectBitExact(a, buf[0..137], rate, 2);

    // Stereo bit-alignment sweep + tie-breaking stress: 48 short blocks covering all 8 sub_bits % 8 offsets and ties.
    var short_buf: [64]f32 = undefined;
    for (0..48) |seed| {
        var r = std.Random.DefaultPrng.init(0x71E0 + seed);
        const len: usize = 5 + (seed % 59);
        const amp: f32 = if (seed % 3 == 0) 3.0 / 32767.0 else if (seed % 3 == 1) 0.05 else 1.0;
        for (short_buf[0..len]) |*v| v.* = (r.random().float(f32) * 2.0 - 1.0) * amp;
        try expectBitExact(a, short_buf[0..len], 24000, 2);
    }

    // Explicit tie-break witnesses: order 0 (k=1) ties order 1 (k=0) at 44 bits with sum_u[1] < sum_u[0].
    var ramp: [16]f32 = undefined;
    for (&ramp, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) / 32767.0;
    try expectBitExact(a, &ramp, 16000, 2);
    const tie_i16 = [_]i16{ -1, -1, -2, -2, -2, -3, -3, -4 };
    var tie_samples: [tie_i16.len]f32 = undefined;
    for (tie_i16, &tie_samples) |q, *dst| dst.* = (@as(f32, @floatFromInt(q)) + (if (q < 0) @as(f32, -0.25) else 0.25)) / 32767.0;
    try expectBitExact(a, &tie_samples, 16000, 1);
    try expectBitExact(a, &tie_samples, 16000, 2);
}

test "flac: all five fixed predictor orders and both aligned and shifted stereo bit-copies are exercised" {
    const a = std.testing.allocator;
    var saw_order = [5]bool{ false, false, false, false, false };
    var saw_aligned = false;
    var saw_shifted = false;
    var prng: std.Random.DefaultPrng = .init(0x5A11);
    var samples: [64]f32 = undefined;
    for (0..200) |case| {
        const len: usize = 8 + (case % 57);
        for (samples[0..len], 0..) |*v, i| {
            const x: f64 = @floatFromInt(i);
            v.* = switch (case % 5) {
                0 => @as(f32, @floatFromInt(prng.random().intRangeAtMost(i16, -2, 2))) / 32767.0,
                1 => @as(f32, @floatFromInt(@as(i32, @intCast((i / 4) * 50)))) / 32767.0,
                2 => @floatCast(0.001 * x),
                3 => @floatCast(0.0001 * x * x),
                else => @floatCast(0.00001 * x * x * x),
            };
        }
        const mono = try flac.encode(a, samples[0..len], 24000, 1);
        defer a.free(mono);
        const kind = mono[50] >> 1;
        if (kind >= 8 and kind <= 12) saw_order[kind - 8] = true;
        try expectBitExact(a, samples[0..len], 24000, 2);
        const stereo = try flac.encode(a, samples[0..len], 24000, 2);
        defer a.free(stereo);
        if (stereo.len - 52 == 2 * (mono.len - 52)) saw_aligned = true else saw_shifted = true;
    }
    for (saw_order) |ok| try std.testing.expect(ok);
    try std.testing.expect(saw_aligned and saw_shifted);
}
