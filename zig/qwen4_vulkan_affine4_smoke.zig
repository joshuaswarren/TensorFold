//! A file-backed MoE round trip through the same Vulkan dispatch used by standalone generation.
const std = @import("std");
const vk = @import("vulkan");
const fixture = @import("src/families/qwen4/mlx_affine4_test.zig");
const Reader = @import("src/families/qwen4/reader.zig").Reader;
const affine = @import("src/families/qwen4/vulkan_affine4.zig");
const Experts = @import("src/families/qwen4/vulkan_affine4_moe.zig").Experts;
const HC = @import("src/families/qwen4/vulkan_hc.zig");
const B = @import("src/families/qwen4/vulkan_storage.zig").Backend;
const Arena = @import("src/families/qwen4/arena.zig").Arena(B);
const t = std.testing;

pub fn run(images: @import("src/families/qwen4/vulkan_gpu.zig").Images) !void {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var p: @import("src/families/qwen4/config.zig").Problem = .{};
    var c = try fixture.small(t.allocator, &p);
    defer c.deinit();
    try fixture.write(arena.allocator(), tmp.dir, &c, false);
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", arena.allocator());
    var r = try Reader.openMaps(t.allocator, t.io, path, &c, .safetensors, true, &p);
    defer r.close();
    var runtime = try vk.Runtime.open();
    defer runtime.close();
    var dev = try vk.Device.openForShaderTest(&runtime, .{ .features = .{ .storage16 = true, .int16 = true } });
    defer dev.close();
    var commands = try vk.Commands.init(&dev);
    defer commands.deinit();
    var staging = try vk.Buffer.init(&dev, .staging, 1 << 16);
    defer staging.deinit();
    var b: B = .{ .dev = &dev, .commands = &commands, .staging = staging, .timeout_ns = 30 * std.time.ns_per_s };
    var pipe = try affine.init(&b, images.affine4);
    defer pipe.deinit();
    var hc: HC.Kernels = .{ .storage = &b, .geometry = .{ .hidden = c.hidden, .streams = c.streams }, .round_product = true };
    const swiglu = &hc.pipes[@backingInt(HC.Op.swiglu)];
    swiglu.* = try HC.initPipeline(&dev, .swiglu, images.hc.get(.swiglu));
    defer swiglu.deinit();
    var e = try Experts.init(t.allocator, &b, &r, &c, 2, images.experts, &p);
    defer e.deinitDrained();
    var scratch = try Arena.open(&b, 1 << 16, 1 << 16);
    defer scratch.releaseDrained();
    defer b.drain() catch @panic("Vulkan smoke could not drain");
    const x = try scratch.take(2, 64, .bf16);
    const lg = try scratch.take(2, 16, .bf16);
    const sg = try scratch.take(2, 1, .bf16);
    const shared = try scratch.take(2, 64, .bf16);
    const picks = try scratch.take(2, 8, .i32);
    const weights = try scratch.take(2, 8, .bf16);
    const acts = try scratch.take(2, 8 * 64, .bf16);
    const down = try scratch.take(2, 8 * 64, .bf16);
    const y = try scratch.take(2, 64, .bf16);
    var inputs: [128]u16 = @splat(0);
    inputs[0] = 0x3f80;
    inputs[64] = 0x3f80;
    try b.write(x.buffer, x.offset, std.mem.asBytes(&inputs));
    var logits: [32]u16 = @splat(0xc2f0);
    @memset(logits[0..8], 0);
    @memset(logits[24..32], 0);
    try b.write(lg.buffer, lg.offset, std.mem.asBytes(&logits));
    try b.zero(shared.buffer, shared.offset, 256);
    try b.zero(sg.buffer, sg.offset, 4);
    try e.forward(&pipe, &hc, 0, x, lg, sg, shared, picks, weights, acts, down, y);
    var out: [128]u16 = undefined;
    try vk.download(&commands, y.buffer, y.offset, staging, std.mem.asBytes(&out), b.timeout_ns);
    var ids: [16]i32 = undefined;
    try vk.download(&commands, picks.buffer, picks.offset, staging, std.mem.asBytes(&ids), b.timeout_ns);
    for (ids, 0..) |id, i| try t.expectEqual(@as(i32, @intCast(i)), id);
    // silu(16) rounds to 16, up=1. Each selected expert multiplies the 64 activations by its own id+1.
    for (out[0..64]) |v| try t.expectEqual(@as(u16, 0x4590), v); // 4608
    for (out[64..]) |v| try t.expectEqual(@as(u16, 0x4648), v); // 12800
}
