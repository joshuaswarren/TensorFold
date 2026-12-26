//! Deterministic keyed host sampler matching TensorFold's splitmix64 Gumbel-max contract with zero libc calls.
const std = @import("std");
const format = @import("format.zig");
const Allocator = std.mem.Allocator;

pub const Candidate = struct { value: f64, id: u32 };

fn byValueThenId(_: void, a: Candidate, b: Candidate) bool {
    return a.value > b.value or (a.value == b.value and a.id < b.id);
}

pub fn mix(v: u64) u64 {
    var x = v;
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

pub fn keyBase(seed: u64, position: u64) u64 {
    return mix(mix(seed +% 0x9E3779B97F4A7C15) ^ (position *% 0xD1B54A32D192ED03));
}

pub fn keyBits(seed: u64, position: u64, id: u64) u64 {
    return mix(keyBase(seed, position) ^ id);
}

/// Uniform (0, 1] double from the top 53 bits of splitmix64(seed, position, id).
pub fn uniform(seed: u64, position: u64, id: u64) f64 {
    return @as(f64, @floatFromInt(keyBits(seed, position, id) >> 11)) * 0x1p-53 + 0x1p-54;
}

/// Deterministic pairwise float64 sum matching TensorFold's host sampler reduction order.
pub fn pairwiseSum(a: []const f64) f64 {
    if (a.len < 8) {
        var res: f64 = -0.0;
        for (a) |v| res += v;
        return res;
    }
    if (a.len <= 128) {
        var r: [8]f64 = a[0..8].*;
        var i: usize = 8;
        while (i < a.len - (a.len % 8)) : (i += 8) {
            inline for (0..8) |j| r[j] += a[i + j];
        }
        var res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while (i < a.len) : (i += 1) res += a[i];
        return res;
    }
    var n2 = a.len / 2;
    n2 -= n2 % 8;
    return pairwiseSum(a[0..n2]) + pairwiseSum(a[n2..]);
}

fn score(scaled: f64, seed: u64, position: u64, id: u32) f64 {
    const u = uniform(seed, position, id);
    return scaled + -@log(-@log(u));
}

fn drawUntruncated(logits: []const f32, t: f64, seed: u64, position: u64) !u32 {
    var best: Candidate = .{ .value = -std.math.inf(f64), .id = 0 };
    var best_score = -std.math.inf(f64);
    for (logits, 0..) |v, i| {
        if (!std.math.isFinite(v)) return error.NonfiniteLogits;
        const candidate: Candidate = .{ .value = v, .id = @intCast(i) };
        const s = score(candidate.value / t, seed, position, candidate.id);
        // The sorted draw breaks score ties by logit, then token ID.
        if (s > best_score or (s == best_score and byValueThenId({}, candidate, best))) {
            best = candidate;
            best_score = s;
        }
    }
    return best.id;
}

/// Selects the next token deterministically from `logits` given `sampling` and token draw cursor `position`.
pub fn drawToken(gpa: Allocator, logits: []const f32, vocab_size: usize, sampling: format.SamplingState, position: u64) !u32 {
    const n = @min(logits.len, vocab_size);
    if (n == 0) return error.EmptyLogits;
    if (!sampling.enabled or sampling.temperature <= 0.0) {
        var best_id: u32 = 0;
        var best_val: f64 = -std.math.inf(f64);
        for (0..n) |i| {
            const v: f64 = logits[i];
            if (!std.math.isFinite(v)) return error.NonfiniteLogits;
            if (i == 0 or v > best_val) {
                best_val = v;
                best_id = @intCast(i);
            }
        }
        return best_id;
    }

    const k = if (sampling.top_k == 0) n else @min(sampling.top_k, n);
    const t = @max(sampling.temperature, 1e-6);
    const nucleus = sampling.top_p > 0.0 and sampling.top_p < 1.0;
    if (k == n and !nucleus and !(sampling.min_p > 0.0))
        return drawUntruncated(logits[0..n], t, sampling.seed, position);
    return drawSorted(gpa, logits[0..n], sampling, position, k, t, nucleus);
}

fn drawSorted(gpa: Allocator, logits: []const f32, sampling: format.SamplingState, position: u64, k: usize, t: f64, nucleus: bool) !u32 {
    const order = try gpa.alloc(Candidate, logits.len);
    defer gpa.free(order);
    for (logits, 0..) |v, i| {
        if (!std.math.isFinite(v)) return error.NonfiniteLogits;
        order[i] = .{ .value = v, .id = @intCast(i) };
    }
    std.mem.sort(Candidate, order, {}, byValueThenId);

    const scaled = try gpa.alloc(f64, k);
    defer gpa.free(scaled);
    for (scaled, order[0..k]) |*dst, c| dst.* = c.value / t;

    var keep = k;
    if (nucleus) {
        const probs = try gpa.alloc(f64, k);
        defer gpa.free(probs);
        for (probs, scaled) |*p, x| p.* = @exp(x - scaled[0]);
        const total = pairwiseSum(probs);
        var cum: f64 = 0.0;
        var below: usize = 0;
        for (probs) |*p| {
            p.* /= total;
            cum += p.*;
            if (cum < sampling.top_p) below += 1;
        }
        keep = @min(keep, below + 1);
    }
    if (sampling.min_p > 0.0) {
        const floor = scaled[0] + @log(sampling.min_p);
        var m: usize = 0;
        for (scaled[0..keep]) |x| {
            if (x >= floor) m += 1;
        }
        keep = @max(1, m);
    }

    var best_idx: usize = 0;
    var best_score: f64 = -std.math.inf(f64);
    for (0..keep) |j| {
        const s = score(scaled[j], sampling.seed, position, order[j].id);
        if (j == 0 or s > best_score) {
            best_idx = j;
            best_score = s;
        }
    }
    return order[best_idx].id;
}

test "untruncated draw matches sorted draw without allocating" {
    const rows = [_][6]f32{
        .{ 0, 1, -4, 1, -0.0, 2 },
        .{ -1e30, 1e30, 1e30, 1e30, 0, -1e30 },
        .{ 2, 2, 2, 2, 2, 2 },
    };
    for (&rows) |*row| {
        for ([_]f64{ 1e-6, 0.85, 2 }) |t| {
            for (0..128) |position| {
                const sampling: format.SamplingState = .{ .enabled = true, .temperature = t, .seed = 42 };
                const expected = try drawSorted(std.testing.allocator, row, sampling, position, row.len, t, false);
                try std.testing.expectEqual(expected, try drawToken(std.testing.failing_allocator, row, row.len, sampling, position));
            }
        }
    }
}

test "untruncated draw validates the last admitted logit" {
    const logits = [_]f32{ 10, std.math.nan(f32) };
    const sampling: format.SamplingState = .{ .enabled = true, .temperature = 1, .top_k = 2 };
    try std.testing.expectError(error.NonfiniteLogits, drawToken(std.testing.failing_allocator, &logits, 2, sampling, 0));
    try std.testing.expectEqual(0, try drawToken(std.testing.failing_allocator, &logits, 1, sampling, 0));
}
