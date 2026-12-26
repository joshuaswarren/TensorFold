//! Checkpoint schema and file-backed affine rows, without a Vulkan device.
const std = @import("std");
const cfg = @import("config.zig");
const format = @import("mlx_affine4.zig");
const fixture = @import("reader_fixture.zig");
const Reader = @import("reader.zig").Reader;
const t = std.testing;
const json = @embedFile("fixtures/mlx-community-35b-a3b-affine4.json");

// mlx-community/Qwen4-35B-A3B-4bit at 8f55c0174eea7d6ee46ccaefdc1b59b219800209.
test "Qwen4 MLX affine4: released config admits Vulkan geometry; wrong groups and bits do not" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, json, &p);
    defer c.deinit();
    try t.expect(c.mlxAffine4());
    try t.expect(c.vision and c.ple[1] and c.ple_count == 1);
    try t.expectEqual(@as(usize, 512), (try @import("native_admission.zig").check(&c, .vulkan, &p)).top);
    c.quant.default.group = 32;
    try t.expectError(error.UnsupportedQwen4, @import("native_admission.zig").check(&c, .vulkan, &p));
    c.quant.default = .{ .format = .mlx8, .group = 64 };
    try t.expectError(error.UnsupportedQwen4, @import("native_admission.zig").check(&c, .vulkan, &p));
    const flat = try std.json.Stringify.valueAlloc(t.allocator, std.json.Value{ .object = c.text }, .{});
    defer t.allocator.free(flat);
    const direct = try std.fmt.allocPrint(t.allocator, "{{\"quantization\":{{\"bits\":4,\"group_size\":64}}, {s}", .{flat[1..]});
    defer t.allocator.free(direct);
    var text = try cfg.parse(t.allocator, direct, &p);
    defer text.deinit();
    try t.expectEqual(c.experts, text.experts);
    try t.expect(text.mlxAffine4() and !text.vision);
    _ = try @import("native_admission.zig").check(&text, .vulkan, &p);
}

pub fn small(a: std.mem.Allocator, p: *cfg.Problem) !cfg.Config {
    var c = try cfg.parse(a, json, p);
    c.layers = 1;
    c.hidden = 64;
    c.vocab = 64;
    c.intermediate = 64;
    c.experts = 16;
    c.lowrank = 64;
    c.key_heads = 1;
    c.value_heads = 1;
    c.key_dim = 64;
    c.value_dim = 64;
    c.ple = @splat(false);
    c.ple[0] = true;
    c.ple_count = 1;
    c.ple_dim = 128;
    c.ngram_heads = 1;
    c.ngram_vocab = 17;
    c.ple_eos = 0;
    return c;
}

pub fn write(a: std.mem.Allocator, dir: std.Io.Dir, c: *const cfg.Config, broken: bool) !void {
    const list = try fixture.collect(a, c, .causal, .mlx_heads);
    var all: std.ArrayList(fixture.Item) = .empty;
    try all.appendSlice(a, list);
    for (0..format.projections.len) |j| for (format.parts, 0..) |part, i| {
        const dims = format.dims(c, j);
        const cols = dims[2] / @as(usize, if (i == 0) 8 else 64);
        const bytes = try a.alloc(u8, dims[0] * dims[1] * cols * @as(usize, if (i == 0) 4 else 2));
        if (i == 0) {
            @memset(bytes, switch (j) {
                0 => 0xff,
                1 => 0x11,
                else => 0,
            });
        } else for (0..dims[0]) |expert| {
            const value: f32 = if (i == 1 or j == 0) 1 else if (j == 1) 0 else @floatFromInt(expert + 1);
            const bits: u32 = @bitCast(value);
            const stride = dims[1] * cols * 2;
            for (0..stride / 2) |at| std.mem.writeInt(u16, bytes[expert * stride + 2 * at ..][0..2], @truncate(bits >> 16), .little);
        }
        var buf: [256]u8 = undefined;
        const name = try std.fmt.allocPrint(a, "{s}.{s}", .{ try format.stem(&buf, "model.", 0, j), part });
        if (broken and j == 2 and i == 2) continue;
        try all.append(a, .{ .name = name, .dtype = if (i == 0) "U32" else "BF16", .shape = .{ .rank = 3, .dims = .{ dims[0], dims[1], cols } }, .bytes = bytes });
    };
    try dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = try fixture.image(a, all.items, null) });
}

test "Qwen4 MLX affine4: mapped and lazy safetensors, expert axes and per-head row joins" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var p: cfg.Problem = .{};
    var c = try small(t.allocator, &p);
    defer c.deinit();
    try write(arena.allocator(), tmp.dir, &c, false);
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", arena.allocator());
    for ([_]bool{ false, true }) |lazy| {
        var r = try Reader.openMaps(t.allocator, t.io, path, &c, .safetensors, lazy, &p);
        defer r.close();
        const expert = try r.affine4Expert(&c, 0, 2, &p);
        try t.expect(expert[0].is(.u32, &.{ 16, 64, 8 }));
        try t.expect(expert[1].is(.bf16, &.{ 16, 64, 1 }));
        try t.expectEqual(@as(u16, 0x4180), std.mem.readInt(u16, expert[2].bytes[15 * 128 ..][0..2], .little));
        var row: [64]u16 = undefined;
        const table = "model.layers.0.ple.ple_embedding.ngram_embedding";
        try r.affine4Row(&c, table, 17, &row);
        try t.expectEqualSlices(u16, &(@as([64]u16, @splat(0x3f00))), &row);
        try t.expectError(error.TokenOutOfRange, r.affine4Row(&c, table, 36, &row));
    }
    try write(arena.allocator(), tmp.dir, &c, true);
    try t.expectError(error.UnsupportedQwen4, Reader.openMaps(t.allocator, t.io, path, &c, .safetensors, true, &p));
    try t.expectEqualStrings("model.layers.0.mlp.switch_mlp.down_proj.biases", p.name());
}

test "Qwen4 MLX affine4: low-first nibbles, signed bias, group boundary and exact BF16 rounding" {
    var codes: [64]u8 = @splat(0xf1);
    codes[31] = 0xe2;
    codes[32] = 0x30;
    const scales = [_]u8{ 0x00, 0x3f, 0x00, 0x40 };
    const biases = [_]u8{ 0x80, 0xbf, 0x80, 0x3f };
    var out: [128]u16 = undefined;
    try format.decodeRow(&codes, &scales, &biases, &out);
    try t.expectEqualSlices(u16, &.{ 0xbf00, 0x40d0 }, out[0..2]);
    try t.expectEqualSlices(u16, &.{ 0x0000, 0x40c0, 0x3f80, 0x40e0 }, out[62..66]);
    try t.expectError(error.Qwen4LookupShape, format.decodeRow(codes[0..63], &scales, &biases, &out));
    try t.expectEqualSlices(u8, &.{ 4, 5 }, format.slice(&.{ 0, 1, 2, 3, 4, 5 }, 3, 2, 1));
}
