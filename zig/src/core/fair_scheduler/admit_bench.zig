// Micro-bench: prints admits, ns/admit and a hash over (id, granted_tokens) so decisions compare exactly.
const std = @import("std");
const sched = @import("scheduler.zig");

pub fn main() !void {
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();
    const a = gpa.allocator();
    const threaded = try a.create(std.Io.Threaded);
    threaded.* = std.Io.Threaded.init(a, .{});
    const io = threaded.io();

    const N = 16384;
    const R = 32;
    const iters = 32;

    var s = try sched.FairScheduler.init(a, .{
        .max_queued = N,
        .max_running = R,
        .step_token_budget = 1 << 60,
        .max_vtime_lead = 1 << 60,
    });
    defer s.deinit();

    for (0..N) |i| {
        try s.enqueue(.{
            .id = @intCast(i + 1),
            .class = @fromBackingInt(@intCast(@as(u8, @intCast(i % 3)))),
            .prompt_tokens = 1 << 40,
            .block_tokens = 16,
            .prefix_hash = 0x9e3779b97f4a7c15 *% @as(u64, i + 1),
            .warm_prefix_tokens = 512,
        });
    }
    _ = try s.tick(3);

    var grant_buf: [R]sched.Admission = undefined;
    _ = try s.admitBatch(&grant_buf);

    var ring: [R]u64 = undefined;
    for (grant_buf, 0..) |adm, i| ring[i] = adm.id;
    var head: usize = 0;

    var seq: u64 = 0xcbf29ce484222325;
    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
    var admits: usize = 0;
    for (0..iters) |_| {
        const victim = ring[head];
        _ = try s.preempt(victim);
        const adm = (try s.admit()).?;
        seq = (seq ^ adm.id) *% 0x100000001b3;
        seq = (seq ^ adm.granted_tokens) *% 0x100000001b3;
        ring[head] = adm.id;
        head = (head + 1) % R;
        admits += 1;
    }
    const ns: u64 = @intCast(std.Io.Clock.awake.now(io).toNanoseconds() - t0);
    std.debug.print("admits={d} total_ns={d} ns_per_admit={d} seq={x}\n", .{ admits, ns, ns / admits, seq });
}
