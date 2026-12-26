//! Block-FP8 checkpoints (128 x 128 e4m3 blocks, fp32 scale_inv) repacked for qmmf.zig as linear.py does.
const std = @import("std");
const qmmf = @import("qmmf.zig");

pub const block = 128; // a checkpoint scale's rows and inputs
pub const group = qmmf.group; // inputs a kernel stage reads, one column scale each

/// Rows padded to whole 128-row blocks, as the kernel's 64-column tiles read them.
pub fn padded(n: usize) usize {
    return (n + block - 1) / block * block;
}

/// The k of byte `byte` of `lane` in a k32 step (fragment_index's kin).
fn kin(lane: usize, byte: usize) usize {
    const p = 16 * (byte / 4) + 4 * (lane % 4) + byte % 4;
    return 16 * (p / 16) + 2 * ((p % 16) / 4) + p % 2 + 8 * ((p % 4) / 2);
}

/// e4m3 codes [n, k] in the kernel's order [npad/64][k/64][8][32][2][8], rows past n zero (linear._fragment_order).
pub fn packCodes(out: []u8, codes: []const u8, n: usize, k: usize) void {
    const npad = padded(n);
    std.debug.assert(out.len == npad * k and codes.len == n * k and k % group == 0);
    // One lane quad consumes one row: four adjacent byte pairs from each k32 half per lane.
    const pairs = comptime indices: {
        var perm: [32]i32 = undefined;
        for (&perm, 0..) |*index, i| {
            const pair: i32 = @intCast(kin(i / 8, 2 * (i % 4)) / 2);
            index.* = if ((i / 4) % 2 == 0) pair else ~pair;
        }
        break :indices perm;
    };
    const tile_bytes = 64 * group;
    const groups = k / group;
    for (0..npad / 64) |t| {
        const row0 = t * 64;
        const live: usize = @min(64, n -| row0);
        const tiles = out[row0 * k ..][0 .. 64 * k];
        const src_rows = codes[@min(row0, n) * k ..][0 .. live * k];
        var g: usize = 0;
        while (g < groups) : (g += 4) {
            const count: usize = @min(4, groups - g);
            for (0..live) |r| {
                const src = src_rows[r * k + g * group ..].ptr;
                const dst = tiles[g * tile_bytes + r * group ..].ptr;
                for (0..count) |j| {
                    const fragment = src + j * group;
                    const lo: @Vector(16, u16) = @as(*align(1) const [16]u16, @ptrCast(fragment)).*;
                    const hi: @Vector(16, u16) = @as(*align(1) const [16]u16, @ptrCast(fragment + 32)).*;
                    const pair_out: *align(1) [32]u16 = @ptrCast(dst + j * tile_bytes);
                    pair_out.* = @shuffle(u16, lo, hi, pairs);
                }
            }
        }
        for (0..groups) |group_index| @memset(tiles[group_index * tile_bytes ..][0..tile_bytes][live * group ..], 0);
    }
}

/// Block scales [ceil(n/128), ceil(k/128)] as kernel tiles [npad/64][k/64][64] of fp32, rows past n one (from_rows).
pub fn packScales(out: []f32, scale_inv: []const f32, n: usize, k: usize) void {
    packScalesAt(out, scale_inv, n, k, 0, 0, n, k);
}

/// packScales of rows [row0, row0+n) and inputs [k0, k0+k) of a rows x cols matrix, from the whole's block scales.
pub fn packScalesAt(out: []f32, scale_inv: []const f32, rows: usize, cols: usize, row0: usize, k0: usize, n: usize, k: usize) void {
    const npad = padded(n);
    const kg = k / group;
    const kb = (cols + block - 1) / block;
    std.debug.assert(out.len == npad * kg and scale_inv.len == ((rows + block - 1) / block) * kb);
    std.debug.assert(row0 + n <= rows and k0 + k <= cols and k0 % group == 0 and k % group == 0);
    for (0..npad / 64) |t| for (0..kg) |g| for (0..64) |c| {
        const row = t * 64 + c;
        out[(t * kg + g) * 64 + c] = if (row < n) scale_inv[((row0 + row) / block) * kb + (k0 + g * group) / block] else 1.0;
    };
}

/// The lane matmul's view of a packed block-FP8 projection.
pub fn weight(codes: u64, scales: u64, n: usize, k: usize) qmmf.Weight {
    return .{ .mode = .fp8g, .codes = codes, .scales = scales, .n = @intCast(n), .k = @intCast(k), .npad = @intCast(padded(n)) };
}

test "code repack matches every scalar fragment byte, including padding and unaligned buffers" {
    const gpa = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0xd7cc54d0);
    for ([_]usize{ 0, 1, 63, 64, 65, 128, 130 }) |n| {
        for ([_]usize{ 64, 192 }) |k| {
            const input = try gpa.alloc(u8, n * k + 1);
            defer gpa.free(input);
            const codes = input[1..];
            rng.random().bytes(codes);
            const storage = try gpa.alloc(u8, padded(n) * k + 2);
            defer gpa.free(storage);
            @memset(storage, 0xff);
            const out = storage[1 .. storage.len - 1];
            packCodes(out, codes, n, k);
            for (out, 0..) |got, i| {
                const t = i / (64 * k);
                const g = (i / (64 * group)) % (k / group);
                const a = (i / (32 * 2 * 8)) % 8;
                const lane = (i / (2 * 8)) % 32;
                const row = t * 64 + a * 8 + lane / 4;
                const col = g * group + (i / 8) % 2 * 32 + kin(lane, i % 8);
                try std.testing.expectEqual(if (row < n) codes[row * k + col] else 0, got);
            }
            try std.testing.expectEqual(@as(u8, 0xff), storage[0]);
            try std.testing.expectEqual(@as(u8, 0xff), storage[storage.len - 1]);
        }
    }
}

test "scale tiles: each 64-input group takes its 128 x 128 block's scale, padded rows one" {
    const n = 130;
    const k = 256;
    var inv: [2 * 2]f32 = .{ 1, 2, 3, 4 };
    var out: [256 * 4]f32 = undefined;
    packScales(&out, &inv, n, k);
    try std.testing.expectEqual(@as(f32, 2), out[(0 * 4 + 3) * 64 + 5]); // row 5, group 3 -> block (0, 1)
    try std.testing.expectEqual(@as(f32, 3), out[(2 * 4 + 0) * 64 + 1]); // row 129 -> block (1, 0)
    try std.testing.expectEqual(@as(f32, 1), out[(2 * 4 + 1) * 64 + 2]); // row 130: padding
}

/// packScalesAt of a share equals the share's range of the whole matrix's packScales, its padded rows one.
fn expectShare(rows: usize, cols: usize, row0: usize, k0: usize, n: usize, k: usize) !void {
    const gpa = std.testing.allocator;
    const inv = try gpa.alloc(f32, ((rows + block - 1) / block) * ((cols + block - 1) / block));
    defer gpa.free(inv);
    for (inv, 0..) |*s, i| s.* = @floatFromInt(i + 2);
    const whole = try gpa.alloc(f32, padded(rows) * (cols / group));
    defer gpa.free(whole);
    packScales(whole, inv, rows, cols);
    const share = try gpa.alloc(f32, padded(n) * (k / group));
    defer gpa.free(share);
    packScalesAt(share, inv, rows, cols, row0, k0, n, k);
    for (0..padded(n)) |r| for (0..k / group) |g| {
        const at = (r / 64 * (k / group) + g) * 64 + r % 64;
        const row = row0 + r;
        const want = if (r < n) whole[(row / 64 * (cols / group) + k0 / group + g) * 64 + row % 64] else 1.0;
        try std.testing.expectEqual(want, share[at]);
    };
}

test "a rank's scale tiles are the whole matrix's from its origins, inside a block too (TP=3 of 2,048)" {
    for ([_][2]usize{ .{ 0, 704 }, .{ 704, 704 }, .{ 1408, 640 } }) |s| {
        try expectShare(2048, 4096, s[0], 0, s[1], 4096); // the shared gate/up's output rows
        try expectShare(4096, 2048, 0, s[0], 4096, s[1]); // the shared down's inputs
    }
}
