const std = @import("std");
const mtl = @import("metal");
const g = @import("contract").gates;

/// Runner-owned storage for the contexts and names borrowed by the registered kernels.
pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    cache: @import("metal_q27_qk_cache.zig").Suite,
    qk: @import("metal_q27_qk.zig").Suite,
    mixed: @import("metal_q27_mixed.zig").Suite,
    lfm3: @import("metal_lfm3_suite.zig").Suite,
    picks: @import("metal_tree_round_picks.zig").Suite = .{},
    stack: @import("metal_q27_stack.zig").Suite = .{},
    lfm2: @import("metal_lfm2_suite.zig").Suite,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel)) Suite {
        return .{
            .a = a,
            .device = device,
            .queue = queue,
            .kernels = kernels,
            .cache = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
            .qk = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
            .mixed = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
            .lfm3 = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
            .lfm2 = .{ .a = a, .device = device, .queue = queue, .kernels = kernels },
        };
    }

    pub fn collectMixed(s: *Suite, only: ?[]const u8) !void {
        try s.cache.collect(only);
        try s.qk.collect(only);
        try s.mixed.collect(only);
        try s.lfm3.collect(only);
    }

    pub fn collectStack(s: *Suite, only: ?[]const u8) !void {
        try s.picks.collect(s.a, s.device, s.queue, only, s.kernels);
        try s.stack.collect(s.a, s.device, s.queue, only, s.kernels);
        try s.lfm2.collect(only);
    }

    pub fn deinit(s: *Suite) void {
        s.lfm2.deinit();
        s.stack.deinit(s.a);
        s.picks.deinit(s.a);
        s.lfm3.deinit();
        s.mixed.deinit();
        s.qk.deinit();
        s.cache.deinit();
    }
};
