//! MLX affine-g64 BF16 triplets: packed low nibble first, with an additive bias per group.
const std = @import("std");
const core = @import("core");
const st = core.safetensors;
const cfg = @import("config.zig");
pub const recipe: @import("quant.zig").Recipe = .{ .format = .mlx4, .group = 64 };
pub const parts = [_][]const u8{ "weight", "scales", "biases" };
pub const projections = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };

pub fn stem(buf: []u8, prefix: []const u8, layer: usize, projection: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}layers.{d}.mlp.switch_mlp.{s}", .{ prefix, layer, projections[projection] });
}

pub fn dims(c: *const cfg.Config, projection: usize) [3]usize {
    return if (projection == 2) .{ c.experts, c.hidden, c.intermediate } else .{ c.experts, c.intermediate, c.hidden };
}

pub fn headers(map: st.Header, name: []const u8, shape: []const usize, p: *cfg.Problem) !void {
    if ((shape.len != 2 and shape.len != 3) or shape[shape.len - 1] % 64 != 0) return p.reject(name);
    var key: [320]u8 = undefined;
    for (parts, 0..) |part, i| {
        const full = try std.fmt.bufPrint(&key, "{s}.{s}", .{ name, part });
        const e = map.get(full) orelse return p.reject(full);
        const dtype: st.DType = if (i == 0) .u32 else .bf16;
        if (e.dtype != dtype or e.rank != shape.len) return p.reject(full);
        var bytes = dtype.size();
        for (shape, 0..) |width, j| {
            const expected = if (j + 1 == shape.len) width / @as(usize, if (i == 0) 8 else 64) else width;
            if (expected == 0 or e.shape[j] != expected) return p.reject(full);
            bytes = std.math.mul(usize, bytes, expected) catch return p.reject(full);
        }
        if (e.end -| e.begin != bytes) return p.reject(full);
    }
}

pub fn walkExperts(c: *const cfg.Config, prefix: []const u8, map: st.Header, sink: anytype, p: *cfg.Problem) !void {
    for (0..c.layers) |i| for (0..projections.len) |j| {
        var buf: [256]u8 = undefined;
        const name = try stem(&buf, prefix, i, j);
        if (!std.meta.eql(recipe, try c.quant.of(name, p))) return p.reject(name);
        try headers(map, name, &dims(c, j), p);
        var key: [320]u8 = undefined;
        for (parts) |part| {
            const full = try std.fmt.bufPrint(&key, "{s}.{s}", .{ name, part });
            if (std.mem.eql(u8, part, "weight")) {
                const stored = map.keys()[map.getIndex(full).?];
                try sink.recordProjection(stored[0 .. stored.len - ".weight".len]);
            }
            try sink.mark(full);
        }
    };
}

pub fn decodeRow(codes: []const u8, scales: []const u8, biases: []const u8, out: []u16) !void {
    if (out.len % 64 != 0 or codes.len != out.len / 2 or scales.len != out.len / 32 or biases.len != scales.len)
        return error.Qwen4LookupShape;
    for (out, 0..) |*v, i| {
        const shift: u3 = if (i % 2 == 0) 0 else 4;
        const q: u4 = @truncate(codes[i / 2] >> shift);
        const at = i / 64 * 2;
        const scale: f32 = @bitCast(@as(u32, std.mem.readInt(u16, scales[at..][0..2], .little)) << 16);
        const bias: f32 = @bitCast(@as(u32, std.mem.readInt(u16, biases[at..][0..2], .little)) << 16);
        v.* = core.quant.convert.bf16(@mulAdd(f32, @floatFromInt(q), scale, bias));
    }
}

/// Take a row window of a validated affine part without expanding or reordering it.
pub fn slice(bytes: []const u8, stored_rows: usize, first: usize, n: usize) []const u8 {
    if (stored_rows == 0) return bytes;
    const stride = bytes.len / stored_rows;
    return bytes[first * stride ..][0 .. n * stride];
}
