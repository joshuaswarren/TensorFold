const std = @import("std");
const json_copy = @import("json_copy.zig");

pub export fn main(argc: c_int, argv: [*]const [*:0]const u8) c_int {
    if (argc != 3) return 2;
    const case = std.fmt.parseInt(usize, std.mem.span(argv[1]), 10) catch return 2;
    const reps = std.fmt.parseInt(usize, std.mem.span(argv[2]), 10) catch return 2;
    run(case, reps) catch return 1;
    return 0;
}

fn run(case: usize, reps: usize) !void {
    const a = std.heap.c_allocator;
    const patterns = [_][]const u8{
        "The quick brown fox jumps over the lazy dog. ",
        "    const message = \"Hi, 世界!\";\n    const filename = \"a\\b\";\n",
        "\r\n\t\"\\",
    };
    if (case >= patterns.len or reps == 0) return error.InvalidBenchmark;
    const pattern = patterns[case];
    const input = try a.alloc(u8, 32768);
    defer a.free(input);
    for (input, 0..) |*byte, i| byte.* = pattern[i % pattern.len];
    const once = try json_copy.jsonEscape(a, input);
    defer a.free(once);
    const hash = std.hash.Wyhash.hash(0, once);
    for (0..64) |_| a.free(try json_copy.jsonEscape(a, input));
    const start = try cpuNs();
    for (0..reps) |_| {
        const result = try json_copy.jsonEscape(a, input);
        std.mem.doNotOptimizeAway(result);
        a.free(result);
    }
    const ns = (try cpuNs()) - start;
    _ = std.c.printf("%llu %llx %zu\n", ns, hash, once.len);
}

fn cpuNs() !u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.THREAD_CPUTIME_ID, &ts) != 0) return error.ClockUnavailable;
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}
