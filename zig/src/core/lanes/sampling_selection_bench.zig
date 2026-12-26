//! Time host top-k selection and fingerprint ordered ids and logit bits.
const std = @import("std");
const selection = @import("sampling_selection.zig");
const Mode = enum { scattered, rising, tied };

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 5) return error.ExpectedModeWidthTopKIterations;
    const mode = std.meta.stringToEnum(Mode, args[1]) orelse return error.UnknownMode;
    const width = try std.fmt.parseInt(usize, args[2], 10);
    const k = try std.fmt.parseInt(usize, args[3], 10);
    const iterations = try std.fmt.parseInt(usize, args[4], 10);
    if (k == 0 or k > width or iterations == 0) return error.InvalidBenchmarkShape;
    const values = try a.alloc(f64, width);
    defer a.free(values);
    const ids = try a.alloc(u64, width);
    defer a.free(ids);
    var prng = std.Random.DefaultPrng.init(20261226);
    const random = prng.random();
    for (values, ids, 0..) |*value, *id, i| {
        value.* = switch (mode) {
            .scattered => @as(f64, @floatFromInt(random.int(u32))) * 0x1p-28 - 8,
            .rising => @floatFromInt(i),
            .tied => if (i % 2 == 0) 0.0 else -0.0,
        };
        id.* = if (mode == .tied) width - i else i;
    }

    const sample = (try selection.topK(a, values, ids, k)) orelse return error.UnexpectedNonfiniteInput;
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    for (sample) |item| {
        hash.update(std.mem.asBytes(&item.id));
        hash.update(std.mem.asBytes(&item.value));
    }
    const digest = hash.finalResult();
    a.free(sample);

    const start = std.Io.Clock.awake.now(io);
    for (0..iterations) |_| {
        const result = (try selection.topK(a, values, ids, k)) orelse return error.UnexpectedNonfiniteInput;
        std.mem.doNotOptimizeAway(result.ptr);
        a.free(result);
    }
    const ns = start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    std.debug.print("{d} {s}\n", .{ ns, &std.fmt.bytesToHex(digest, .lower) });
}
