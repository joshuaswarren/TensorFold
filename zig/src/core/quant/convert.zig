//! Host-side element conversions the Python loader does with torch: `.float()` and bf16 rounding.

const std = @import("std");
const st = @import("../safetensors.zig");
const bf16_round = @import("bf16_round");

const Tensor = st.Tensor;
const DType = st.DType;

pub const Error = error{ UnexpectedTensor, UnsupportedQuantization } || std.mem.Allocator.Error;

/// One element as fp32 (bf16 and fp16 widen exactly).
pub fn load(dtype: DType, bytes: []const u8, i: usize) f32 {
    return switch (dtype) {
        .f32 => @bitCast(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little)),
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, bytes[2 * i ..][0..2], .little)) << 16),
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[2 * i ..][0..2], .little)))),
        else => unreachable,
    };
}

pub fn isFloat(dtype: DType) bool {
    return switch (dtype) {
        .f16, .bf16, .f32, .f64 => true,
        else => false,
    };
}

/// The group-table dtypes the kernels read as stored.
pub fn tableDtype(dtype: DType) bool {
    return dtype == .f32 or dtype == .bf16 or dtype == .f16;
}

/// torch's fp32 -> bf16: round to nearest even, NaN stays a NaN.
pub const bf16 = bf16_round.bits;

/// Writes `src` as little-endian fp32 into `dst` (4 bytes an element).
pub fn widenInto(dst: []u8, src: Tensor) Error!void {
    const n = src.numel();
    if (dst.len != n * 4) return error.UnexpectedTensor;
    switch (src.dtype) {
        .bf16 => widenBf16(dst, src.bytes, n),
        .f32, .f16 => for (0..n) |i| std.mem.writeInt(u32, dst[4 * i ..][0..4], @bitCast(load(src.dtype, src.bytes, i)), .little),
        .f64 => for (0..n) |i| {
            const v: f64 = @bitCast(std.mem.readInt(u64, src.bytes[8 * i ..][0..8], .little));
            std.mem.writeInt(u32, dst[4 * i ..][0..4], @bitCast(@as(f32, @floatCast(v))), .little);
        },
        else => return error.UnexpectedTensor,
    }
}

fn widenBf16(dst: []u8, src: []const u8, n: usize) void {
    const lanes = 8;
    const zero: @Vector(2 * lanes, u8) = @splat(0);
    const mask = comptime blk: {
        var indices: @Vector(4 * lanes, i32) = undefined;
        for (0..lanes) |i| {
            indices[4 * i] = -1;
            indices[4 * i + 1] = -1;
            indices[4 * i + 2] = @intCast(2 * i);
            indices[4 * i + 3] = @intCast(2 * i + 1);
        }
        break :blk indices;
    };

    var i: usize = 0;
    while (i + lanes <= n) : (i += lanes) {
        const bytes: @Vector(2 * lanes, u8) = src[2 * i ..][0 .. 2 * lanes].*;
        dst[4 * i ..][0 .. 4 * lanes].* = @shuffle(u8, bytes, zero, mask);
    }
    for (i..n) |j| {
        const bits = std.mem.readInt(u16, src[2 * j ..][0..2], .little);
        std.mem.writeInt(u32, dst[4 * j ..][0..4], @as(u32, bits) << 16, .little);
    }
}

/// `.float().contiguous()` of a floating tensor into memory of `a` (an fp32 tensor is shared, not copied).
pub fn float32(a: std.mem.Allocator, src: Tensor) Error!Tensor {
    if (src.dtype == .f32) return src;
    const out = try a.alloc(u8, src.numel() * 4);
    try widenInto(out, src);
    return .{ .dtype = .f32, .rank = src.rank, .shape = src.shape, .bytes = out };
}

test "widenInto preserves all BF16 encodings and a partial vector on unaligned buffers" {
    const a = std.testing.allocator;
    const encodings = 1 << 16;
    const n = encodings + 7;
    const input = try a.alloc(u8, 2 * n + 1);
    defer a.free(input);
    const output = try a.alloc(u8, 4 * n + 2);
    defer a.free(output);
    for (0..n) |i| std.mem.writeInt(u16, input[2 * i + 1 ..][0..2], @truncate(i), .little);
    @memset(output, 0xa5);
    try widenInto(output[1 .. output.len - 1], .{
        .dtype = .bf16,
        .rank = 1,
        .shape = .{ n, 1, 1, 1, 1 },
        .bytes = input[1..],
    });
    for (0..n) |i| {
        const expected = @as(u32, @as(u16, @truncate(i))) << 16;
        try std.testing.expectEqual(expected, std.mem.readInt(u32, output[4 * i + 1 ..][0..4], .little));
    }
    try std.testing.expectEqual(@as(u8, 0xa5), output[0]);
    try std.testing.expectEqual(@as(u8, 0xa5), output[output.len - 1]);
}

test "bf16 rounds to nearest even" {
    try std.testing.expectEqual(@as(u16, 0x3F80), bf16(1.0));
    try std.testing.expectEqual(@as(u16, 0x3F80), bf16(@bitCast(@as(u32, 0x3F807FFF))));
    try std.testing.expectEqual(@as(u16, 0x3F82), bf16(@bitCast(@as(u32, 0x3F818000))));
    try std.testing.expectEqual(@as(u16, 0x3F80), bf16(@bitCast(@as(u32, 0x3F808000))));
    try std.testing.expect(std.math.isNan(@as(f32, @bitCast(@as(u32, bf16(std.math.nan(f32))) << 16))));
}

test "loader bf16: the old spelling's bits on every zero, subnormal, infinity, NaN and tie" {
    const old = struct {
        /// bf16 as it was spelled before it was core's bits(): the oracle for every input, NaN included.
        fn spelled(x: f32) u16 {
            const bits: u32 = @bitCast(x);
            if (std.math.isNan(x)) return @intCast((bits >> 16) | 0x40);
            return @intCast((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
        }

        fn kept(u: u32) !void {
            const v: f32 = @bitCast(u);
            const h = bf16(v);
            try std.testing.expectEqual(spelled(v), h);
            if (std.math.isNan(v)) try std.testing.expect(std.math.isNan(bf16_round.value(h)));
        }
    };
    for (0..1 << 25) |i| { // sign, exponent 0 or 255, every mantissa
        const top: u32 = if (i & 1 << 23 != 0) 0x7f80_0000 else 0;
        try old.kept(@as(u32, @intCast(i >> 24)) << 31 | top | @as(u32, @intCast(i & 0x7f_ffff)));
    }
    for (0..1 << 16) |hi| for ([_]u32{ 0, 1, 0x7fff, 0x8000, 0x8001, 0xffff }) |lo| try old.kept(@as(u32, @intCast(hi)) << 16 | lo);
    var prng = std.Random.DefaultPrng.init(1863);
    for (0..1 << 22) |_| try old.kept(prng.random().int(u32));
}
