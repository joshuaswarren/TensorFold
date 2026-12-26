//! A bounded list of legal vocabulary IDs from a staged grammar mask.
const std = @import("std");

pub const default_limit = 512;

pub fn capacity(enabled: bool, vocab: usize, threshold: usize) usize {
    return if (enabled) @min(threshold, vocab) else 0;
}

test "head subset switch and threshold" {
    try std.testing.expectEqual(0, capacity(false, 131072, default_limit));
    try std.testing.expectEqual(default_limit, capacity(true, 131072, default_limit));
    try std.testing.expectEqual(0, capacity(true, 131072, 0));
    try std.testing.expectEqual(31, capacity(true, 31, default_limit));
}

const mask_block_words = 8;

inline fn appendWord(word: u32, base: usize, ids: []u32, count: *usize) bool {
    var legal = word;
    while (legal != 0) : (legal &= legal - 1) {
        if (count.* == ids.len) return false;
        ids[count.*] = @intCast(base + @ctz(legal));
        count.* += 1;
    }
    return true;
}

/// Returns zero for a dead or over-limit row. The destination capacity is the threshold.
pub fn collect(bits: []const u32, vocab: usize, ids: []u32) usize {
    var count: usize = 0;
    const full_words = @min(bits.len, vocab / 32);
    var i: usize = 0;
    while (full_words - i >= mask_block_words) : (i += mask_block_words) {
        const words = bits[i..][0..mask_block_words];
        const block: @Vector(mask_block_words, u32) = words.*;
        if (@reduce(.Or, block) == 0) continue;
        for (words, i..) |word, w| if (!appendWord(word, w * 32, ids, &count)) return 0;
    }
    for (bits[i..full_words], i..) |word, w| if (!appendWord(word, w * 32, ids, &count)) return 0;
    if (full_words < bits.len and vocab % 32 != 0) {
        const mask = (@as(u32, 1) << @as(u5, @truncate(vocab))) - 1;
        if (!appendWord(bits[full_words] & mask, full_words * 32, ids, &count)) return 0;
    }
    return if (count == vocab) 0 else count;
}

test "legal head rows produce the same logits and mask bytes" {
    const vocab = 1031;
    const neg_inf = 0xff80;
    const x = [_]f32{ 0.25, -0.5, 0.75, 1 };
    const Ref = struct {
        fn dot(weights: [4]f32) u16 {
            var sum: f32 = 0;
            for (weights, x) |w, v| sum = @mulAdd(f32, w, v, sum);
            return @truncate(@as(u32, @bitCast(sum)) >> 16);
        }
    };
    var weights: [vocab][4]f32 = undefined;
    var full: [vocab]u16 = undefined;
    for (&weights, &full, 0..) |*w, *out, id| {
        w.* = .{ @floatFromInt(id % 7), @floatFromInt(id), -0.75, @floatFromInt(id % 23) };
        out.* = Ref.dot(w.*);
    }
    for ([_]usize{ 1, 7, 512 }) |legal| {
        var bits: [(vocab + 31) / 32]u32 = @splat(0);
        bits[bits.len - 1] = 0xffff_ff80; // outside this vocabulary
        for (0..legal) |i| {
            const id = vocab - 1 - i * 2;
            bits[id / 32] |= @as(u32, 1) << @as(u5, @truncate(id));
        }
        var ids: [default_limit]u32 = undefined;
        const count = collect(&bits, vocab, &ids);
        try std.testing.expectEqual(legal, count);
        var result: [vocab]u16 = @splat(neg_inf);
        for (ids[0..count]) |id| result[id] = Ref.dot(weights[id]);
        for (full, result, 0..) |expected, actual, id| {
            const allowed = bits[id / 32] & (@as(u32, 1) << @as(u5, @truncate(id))) != 0;
            try std.testing.expectEqual(if (allowed) expected else neg_inf, actual);
        }
        try std.testing.expectEqual(0, collect(&bits, vocab, ids[0 .. legal - 1]));
        try std.testing.expectEqual(legal, collect(&bits, vocab, ids[0..legal]));
    }
    var ids: [default_limit]u32 = undefined;
    try std.testing.expectEqual(0, collect(&.{0}, vocab, &ids));
    try std.testing.expectEqual(0, collect(&(@as([33]u32, @splat(0xffffffff))), vocab, &ids));
}

test "block skipping preserves the ordered ID plan and fallback across mask boundaries" {
    const reference = struct {
        fn collect(bits: []const u32, vocab: usize, ids: []u32) usize {
            var count: usize = 0;
            for (0..@min(vocab, bits.len * 32)) |id| {
                if (bits[id / 32] & (@as(u32, 1) << @as(u5, @truncate(id))) != 0) {
                    if (count == ids.len) return 0;
                    ids[count] = @intCast(id);
                    count += 1;
                }
            }
            return if (count == vocab) 0 else count;
        }
    }.collect;

    const candidates = [_]usize{ 0, 31, 32, 255, 256, 511, 512, 769, 1281 };
    var sparse: [43]u32 = @splat(0);
    for (candidates) |id| sparse[id / 32] |= @as(u32, 1) << @as(u5, @truncate(id));
    const empty: [sparse.len]u32 = @splat(0);
    const dense: [sparse.len]u32 = @splat(0xffff_ffff);
    for ([_][]const u32{ &empty, &sparse, &dense }) |bits| {
        for ([_]usize{ 0, 1, 8, 9, 16, 41, 43 }) |words| {
            for ([_]usize{ 0, 31, 32, 33, 255, 256, 257, 512, 513, 1282 }) |vocab| {
                for ([_]usize{ 0, 1, 3, 9, 512 }) |limit| {
                    var expected: [512]u32 = @splat(0xdead_beef);
                    var actual = expected;
                    try std.testing.expectEqual(
                        reference(bits[0..words], vocab, expected[0..limit]),
                        collect(bits[0..words], vocab, actual[0..limit]),
                    );
                    try std.testing.expectEqualSlices(u32, &expected, &actual);
                }
            }
        }
    }
}
