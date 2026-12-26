//! Kolibri-1's RoPE tables with repeated NeoX halves.
const std = @import("std");
const cuda = @import("cuda");
const Model = @import("forward.zig").Model;

/// RoPE tables: angle p / theta^(2j / D) in float64, cos and sin rounded to fp32, the halves repeated (neox).
pub fn tables(m: *Model, s: cuda.Stream) !void {
    const dh = m.c.head_dim;
    if (m.planned != null) {
        m.cos = try m.alloc(m.context * dh * 4);
        m.sin = try m.alloc(m.context * dh * 4);
        return;
    }
    const cos = try m.gpa.alloc(f32, m.context * dh);
    defer m.gpa.free(cos);
    const sin = try m.gpa.alloc(f32, m.context * dh);
    defer m.gpa.free(sin);
    try fill(m.gpa, m.context, dh, m.c.rope_theta, cos, sin);
    m.cos = try m.alloc(cos.len * 4);
    m.sin = try m.alloc(sin.len * 4);
    try m.upload(s, m.cos, std.mem.sliceAsBytes(cos));
    try m.upload(s, m.sin, std.mem.sliceAsBytes(sin));
    try s.synchronize(); // the host tables are freed on return
}

pub fn fill(gpa: std.mem.Allocator, positions: usize, width: usize, theta: f64, cos: []f32, sin: []f32) !void {
    const divisors = try gpa.alloc(f64, width / 2);
    defer gpa.free(divisors);
    for (divisors, 0..) |*divisor, j| {
        const frac = @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(width));
        divisor.* = std.math.pow(f64, theta, frac);
    }
    for (0..positions) |p| {
        const pos: f64 = @floatFromInt(p);
        const cos_row = cos[p * width ..][0..width];
        const sin_row = sin[p * width ..][0..width];
        for (divisors, 0..) |divisor, j| {
            const angle = pos / divisor;
            const c: f32 = @floatCast(@cos(angle));
            const s: f32 = @floatCast(@sin(angle));
            cos_row[j] = c;
            cos_row[j + divisors.len] = c;
            sin_row[j] = s;
            sin_row[j + divisors.len] = s;
        }
    }
}

test "RoPE table matches the per-position formula in both halves" {
    const width = 128;
    const positions = 129;
    var cos: [positions * width]f32 = undefined;
    var sin: [positions * width]f32 = undefined;
    for ([_]f64{ 10_000, 500_000, 1_000_000 }) |theta| {
        try fill(std.testing.allocator, positions, width, theta, &cos, &sin);
        for (0..positions) |p| for (0..width) |col| {
            const frac = @as(f64, @floatFromInt(2 * (col % (width / 2)))) / width;
            const ang = @as(f64, @floatFromInt(p)) / std.math.pow(f64, theta, frac);
            const want_cos: f32 = @floatCast(@cos(ang));
            const want_sin: f32 = @floatCast(@sin(ang));
            try std.testing.expectEqual(@as(u32, @bitCast(want_cos)), @as(u32, @bitCast(cos[p * width + col])));
            try std.testing.expectEqual(@as(u32, @bitCast(want_sin)), @as(u32, @bitCast(sin[p * width + col])));
        };
    }
}
