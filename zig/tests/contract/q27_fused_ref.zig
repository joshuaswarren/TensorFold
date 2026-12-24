//! The bf16 rows tf_sq_glu and tf_sq_nrm stage, from float64, and how far fp32 roundings could move each element.
const std = @import("std");
const c = @import("contract").spec;

const unit = 0x1p-24;

/// A staged input and the distance to the farthest bf16 its fp32 evaluation may round to (0: every evaluation agrees).
pub const Staged = struct { x: u16, slack: f64 };

fn staged(v: f64, spread: f64) Staged {
    const x = c.toBf16(@floatCast(v));
    if (!std.math.isFinite(v)) return .{ .x = x, .slack = 0 };
    const mid: f64 = c.fromBf16(x);
    const lo: f64 = c.fromBf16(c.toBf16(@floatCast(v * (1 - spread))));
    const hi: f64 = c.fromBf16(c.toBf16(@floatCast(v * (1 + spread))));
    return .{ .x = x, .slack = @max(@abs(lo - mid), @abs(hi - mid)) };
}

/// exp's fast fp32 bound is 3 + |2g| ulp; the sum, the quotient and the product round once each.
pub fn gluSpread(gate: f64) f64 {
    return (2 * (3 + 2 * @abs(gate)) + 4) * unit;
}

/// bf16(silu(gate) * up).
pub fn glu(gate: u16, up: u16) Staged {
    const g64: f64 = c.fromBf16(gate);
    return staged(g64 / (1 + @exp(-g64)) * @as(f64, c.fromBf16(up)), gluSpread(g64));
}

/// The sum's chain (16 terms, 5 shuffles, k / 512 groups), its quotient, eps, rsqrt's 4 ulp, 1 + w and two products.
pub fn normSpread(k: usize) f64 {
    return (16 + 5 + @as(f64, @floatFromInt(k / 512)) + 2 + 8 + 3) * unit;
}

/// H + R as both kernels store it: an fp32 sum rounded to bf16.
pub fn combine(h: u16, r: u16) u16 {
    return c.toBf16(c.fromBf16(h) + c.fromBf16(r));
}

/// 1 / sqrt(mean(h^2) + eps) over a row of stored inputs.
pub fn inverse(h: []const u16, eps: f32) f64 {
    var sum: f64 = 0;
    for (h) |v| sum += @as(f64, c.fromBf16(v)) * c.fromBf16(v);
    return 1 / @sqrt(sum / @as(f64, @floatFromInt(h.len)) + eps);
}

/// bf16(w * (h * inv)), w as stored or one more than it.
pub fn norm(h: u16, w: u16, inv: f64, shift: bool, k: usize) Staged {
    const weight = @as(f64, c.fromBf16(w)) + @as(f64, if (shift) 1 else 0);
    return staged(weight * (@as(f64, c.fromBf16(h)) * inv), normSpread(k));
}

fn draw(rng: std.Random, scale: f32) u16 {
    return c.toBf16(@as(f32, @floatCast(rng.floatNorm(f64))) * scale);
}

test "qwen27 fused host: fp32 activations round within the slack, and only near a tie is there any" {
    var prng = std.Random.DefaultPrng.init(0x51d_0008);
    const rng = prng.random();
    var ties: usize = 0;
    for (0..200_000) |_| {
        const g = draw(rng, 2);
        const u = draw(rng, 1);
        const want = glu(g, u);
        const gate = c.fromBf16(g);
        const got = c.toBf16(gate / (1 + @exp(-gate)) * c.fromBf16(u));
        try std.testing.expect(@abs(@as(f64, c.fromBf16(got)) - c.fromBf16(want.x)) <= want.slack);
        ties += @intFromBool(want.slack != 0);
    }
    try std.testing.expect(ties > 0 and ties < 2_000);
}

test "qwen27 fused host: fp32 norm rows round within the slack and a wrong divisor leaves it" {
    var prng = std.Random.DefaultPrng.init(0x51d_0009);
    const rng = prng.random();
    for ([_]usize{ 512, 4096, 5120 }) |k| for ([_]bool{ false, true }) |shift| {
        var h: [5120]u16 = undefined;
        for (h[0..k]) |*v| v.* = combine(draw(rng, 3), draw(rng, 1));
        const inv = inverse(h[0..k], 1e-6);
        var total: f32 = 0;
        for (0..k / 16) |i| {
            var chain: f32 = 0;
            for (h[i * 16 ..][0..16]) |v| chain = @mulAdd(f32, c.fromBf16(v), c.fromBf16(v), chain);
            total += chain;
        }
        const width: f32 = @floatFromInt(k);
        var outside: usize = 0;
        for (h[0..k]) |v| {
            const w = draw(rng, 1);
            const want = norm(v, w, inv, shift, k);
            const weight = if (shift) 1 + c.fromBf16(w) else c.fromBf16(w);
            const good = c.toBf16(weight * (c.fromBf16(v) * (1 / @sqrt(total / width + 1e-6))));
            const bad = c.toBf16(weight * (c.fromBf16(v) * (1 / @sqrt(total / (width + 8) + 1e-6))));
            try std.testing.expect(@abs(@as(f64, c.fromBf16(good)) - c.fromBf16(want.x)) <= want.slack);
            outside += @intFromBool(@abs(@as(f64, c.fromBf16(bad)) - c.fromBf16(want.x)) > want.slack);
        }
        try std.testing.expect(outside > k / 100);
    };
}

test "qwen27 fused host: one ulp of the inverse norm changes too few rows for sampled inputs to show it" {
    var prng = std.Random.DefaultPrng.init(0x51d_000a);
    const rng = prng.random();
    var changed: usize = 0;
    const rows = 200;
    for (0..rows) |_| {
        const inv: f32 = 0.5 + rng.float(f32) * 0.5;
        const next: f32 = @bitCast(@as(u32, @bitCast(inv)) + 1);
        var differs = false;
        for (0..5120) |_| {
            const h = c.fromBf16(draw(rng, 1));
            const w = c.fromBf16(draw(rng, 1));
            differs = differs or c.toBf16(w * (h * inv)) != c.toBf16(w * (h * next));
        }
        changed += @intFromBool(differs);
    }
    try std.testing.expect(changed > 0 and changed < rows / 2);
}
