//! Time recovery of a truncated Messages call and fingerprint its recovered JSON.
const std = @import("std");
const json = @import("json");
const args_close = @import("tool_args_close.zig");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return error.ExpectedInputAndIterations;
    const n = try std.fmt.parseInt(usize, args[2], 10);
    const input = try std.Io.Dir.cwd().readFileAlloc(io, args[1], init.arena.allocator(), .limited(1 << 20));
    var arena: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const value = (try args_close.close(a, input)) orelse return error.NoRecoveredObject;
    const bytes = try json.stringify(a, value, .{ .compact = true });
    const size = bytes.len;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    _ = arena.reset(.retain_capacity);
    const start = std.Io.Clock.awake.now(io);
    for (0..n) |_| {
        std.mem.doNotOptimizeAway((try args_close.close(a, input)) orelse return error.NoRecoveredObject);
        _ = arena.reset(.retain_capacity);
    }
    const ns = start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    std.debug.print("{d} {d} {s}\n", .{ ns, size, &std.fmt.bytesToHex(digest, .lower) });
}
