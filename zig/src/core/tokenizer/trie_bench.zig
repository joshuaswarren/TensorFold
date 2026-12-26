const std = @import("std");
const Trie = @import("trie.zig").Trie;

pub export fn main(argc: c_int, argv: [*]const [*:0]const u8) c_int {
    if (argc != 3) return 2;
    const case = std.fmt.parseInt(usize, std.mem.span(argv[1]), 10) catch return 2;
    const reps = std.fmt.parseInt(usize, std.mem.span(argv[2]), 10) catch return 2;
    run(case, reps) catch return 1;
    return 0;
}

fn run(case: usize, reps: usize) !void {
    const starts = [_]usize{ 1, 2, 4, 5, 4 };
    if (case >= starts.len or reps == 0) return error.InvalidBenchmark;
    const a = std.heap.c_allocator;
    var trie: Trie = .{};
    defer trie.edges.deinit(a);
    defer trie.ends.deinit(a);
    const names = [_][]const u8{ "<|assistant|>", "[INST]", "{role}", "(tool)", "#end" };
    for (names[0..starts[case]], 0..) |name, id| try trie.insert(a, name, @intCast(id));
    const input = try a.alloc(u8, 32768);
    defer a.free(input);
    const pattern = if (case == 4) "<[{(<[{(" else "A chat prompt with code `x < y` and [examples] and 世界.\n";
    for (input, 0..) |*byte, i| byte.* = pattern[i % pattern.len];
    for (0..32) |i| {
        const at = i * 1024 + 251;
        const name = names[i % starts[case]];
        @memcpy(input[at..][0..name.len], name);
    }
    const expected = scan(&trie, input);
    for (0..32) |_| std.mem.doNotOptimizeAway(scan(&trie, input));
    const start = try cpuNs();
    for (0..reps) |_| std.mem.doNotOptimizeAway(scan(&trie, input));
    const ns = (try cpuNs()) - start;
    _ = std.c.printf("%llu %llx %zu\n", ns, expected.digest, expected.count);
}

fn scan(trie: *const Trie, input: []const u8) struct { digest: u64, count: usize } {
    var at: usize = 0;
    var count: usize = 0;
    var hash = std.hash.Wyhash.init(0);
    while (trie.next(input, at)) |m| {
        hash.update(std.mem.asBytes(&m.start));
        hash.update(std.mem.asBytes(&m.end));
        hash.update(std.mem.asBytes(&m.token));
        at = m.end;
        count += 1;
    }
    return .{ .digest = hash.final(), .count = count };
}

fn cpuNs() !u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.THREAD_CPUTIME_ID, &ts) != 0) return error.ClockUnavailable;
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}
