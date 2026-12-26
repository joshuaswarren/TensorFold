//! Time the host grammar subset planner and emit its exact output for comparison.
const std = @import("std");
const subset = @import("grammar_head_subset.zig");
const Fixture = enum { late, scattered, limit, dense, short };

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return error.ExpectedFixtureAndIterations;
    const fixture = std.meta.stringToEnum(Fixture, args[1]) orelse return error.UnknownFixture;
    const iterations = try std.fmt.parseInt(usize, args[2], 10);
    const vocab: usize = if (fixture == .short) 1031 else 131_072;
    var mask: [4096]u32 = @splat(0);
    const bits = mask[0 .. std.math.divCeil(usize, vocab, 32) catch unreachable];
    switch (fixture) {
        .late => set(bits, vocab - 1),
        .scattered => for (0..32) |i| set(bits, (i * 4087 + 17) % vocab),
        .limit => for (0..subset.default_limit) |i| set(bits, i * 255 + 47),
        .dense => @memset(bits, 0xffff_ffff),
        .short => {
            set(bits, 512);
            set(bits, vocab - 1);
        },
    }

    var ids: [subset.default_limit]u32 = @splat(0xdead_beef);
    const want = subset.collect(bits, vocab, &ids);
    const start = std.Io.Clock.awake.now(init.io);
    for (0..iterations) |_| {
        std.mem.doNotOptimizeAway(bits.ptr);
        const count = subset.collect(bits, vocab, &ids);
        if (count != want) return error.ChangedCount;
        std.mem.doNotOptimizeAway(&ids);
    }
    const elapsed = start.durationTo(std.Io.Clock.awake.now(init.io));
    std.debug.print("{d} {d} {d}\n", .{ elapsed.nanoseconds, vocab, want });
    const output = std.fmt.bytesToHex(std.mem.asBytes(&ids), .lower);
    std.debug.print("{s}\n", .{&output});
}

fn set(bits: []u32, id: usize) void {
    bits[id / 32] |= @as(u32, 1) << @as(u5, @truncate(id));
}
