//! The NaN-preserving clamps against the fminf/fmaxf forms they replace; nan_safety_tests.zig runs the kernels.
const std = @import("std");
const t = std.testing;
extern fn tf_clamp_hi_host(f32, f32) f32;
extern fn tf_clamp_lo_hi_host(f32, f32, f32) f32;
extern fn old_clamp_hi(f32, f32) f32;
extern fn old_clamp_lo_hi(f32, f32, f32) f32;
extern fn glm_swiglu_host(f32, f32, f32) f32;
extern fn ling_swiglu_host(f32, f32, f32) f32;
extern fn old_glm_swiglu(f32, f32, f32) f32;

test "GLM dense SwiGLU: a NaN gate or up value stays NaN at every limit, in GLM's and Ling's clamp order" {
    const nan = std.math.nan(f32);
    for ([_]f32{ 0.5, 10.0, std.math.inf(f32) }) |limit| {
        for ([_][2]f32{ .{ nan, 1 }, .{ 1, nan }, .{ nan, nan }, .{ -nan, -3 }, .{ -20, nan } }) |p| {
            try t.expect(std.math.isNan(glm_swiglu_host(p[0], p[1], limit)));
            try t.expect(std.math.isNan(ling_swiglu_host(p[0], p[1], limit)));
        }
        try t.expect(!std.math.isNan(old_glm_swiglu(nan, 1, limit)));
    }
}

test "GLM dense SwiGLU: every bf16 gate and up value that is not NaN keeps the bits the fminf/fmaxf clamps gave" {
    const others = [_]f32{ -std.math.inf(f32), -30, -10, -2.5, -0.0, 0.0, 1, 10, 30, std.math.inf(f32) };
    for ([_]f32{ 0.5, 10.0, std.math.inf(f32) }) |limit| for (0..1 << 16) |bits| {
        const v: f32 = @bitCast(@as(u32, @intCast(bits)) << 16);
        if (std.math.isNan(v)) continue;
        for (others) |o| for ([_][2]f32{ .{ v, o }, .{ o, v } }) |p| {
            const want = old_glm_swiglu(p[0], p[1], limit);
            const got = glm_swiglu_host(p[0], p[1], limit);
            if (std.math.isNan(want)) try t.expect(std.math.isNan(got)) else try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        };
    };
}

test "clamps: NaN passes through where fminf dropped it" {
    const nan = std.math.nan(f32);
    try t.expect(std.math.isNan(tf_clamp_hi_host(nan, 10.0)));
    try t.expect(std.math.isNan(tf_clamp_lo_hi_host(nan, -10.0, 10.0)));
    // The old forms silently returned the limit.
    try t.expectEqual(@as(f32, 10.0), old_clamp_hi(nan, 10.0));
    try t.expectEqual(@as(f32, -10.0), old_clamp_lo_hi(nan, -10.0, 10.0));
}

test "clamps: finite inputs identical to fminf/fmaxf forms" {
    const cases = [_]f32{ -1e30, -10.5, -10.0, -0.0, 0.0, 3.25, 10.0, 10.5, 1e30, std.math.inf(f32), -std.math.inf(f32) };
    for (cases) |v| {
        try t.expectEqual(old_clamp_hi(v, 10.0), tf_clamp_hi_host(v, 10.0));
        try t.expectEqual(old_clamp_lo_hi(v, -10.0, 10.0), tf_clamp_lo_hi_host(v, -10.0, 10.0));
    }
}
