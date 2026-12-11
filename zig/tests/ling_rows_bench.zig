//! Timed A/B of the Ling dense-row projection: exact path vs the TF_LING_SME2 arm.
//! One mode per process (the arm latches on first call); run twice for the pair.
//! usage: ling-rows-bench [ITERS]
const std = @import("std");
const cpu = @import("ling_cpu");

const Shape = struct { rows: usize, width: usize, outputs: usize };
const shapes = [_]Shape{
    .{ .rows = 1, .width = 2048, .outputs = 3072 }, // decode matvec
    .{ .rows = 32, .width = 2048, .outputs = 3072 }, // short prefill
    .{ .rows = 1, .width = 8192, .outputs = 8192 }, // wide decode
    .{ .rows = 64, .width = 8192, .outputs = 8192 }, // wide prefill
};

fn fill32(p: []u32, seed: *u64) void {
    for (p) |*v| {
        seed.* = seed.* *% 6364136223846793005 +% 1442695040888963407;
        v.* = @as(u32, @intCast((seed.* >> 40) & 0x7fffff)) | 0x3f700000; // ~[0.94, 1.0) f32 bits
    }
}
fn fill16(p: []u16, seed: *u64) void {
    for (p) |*v| {
        seed.* = seed.* *% 6364136223846793005 +% 1442695040888963407;
        v.* = @intCast(0x3b00 | ((seed.* >> 48) & 0x1ff)); // ~bf16 [0.0048, 0.0067]
    }
}

fn gops(rows: usize, width: usize, outputs: usize, ns: u64) f64 {
    return 2.0 * @as(f64, @floatFromInt(rows * outputs * width)) / @as(f64, @floatFromInt(@max(ns, 1)));
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    const iters: usize = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 20;
    var buf: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writerStreaming(init.io, &buf);
    const w = &out.interface;

    const sme2_env = @import("sys").environment.read(bool, "TF_LING_SME2", false) catch false;
    try w.print("ling-rows-bench aarch64={} iters={d} TF_LING_SME2={}\n", .{ @import("builtin").cpu.arch == .aarch64, iters, sme2_env });

    var seed: u64 = 0x9e3779b97f4a7c15;
    inline for (shapes) |s| {
        for ([_][]const u8{ "bf16", "f32" }) |dt| {
            const w_elems = s.outputs * s.width;
            const bytes = try a.alignedAlloc(u8, .of(u64), if (std.mem.eql(u8, dt, "bf16")) w_elems * 2 else w_elems * 4);
            if (std.mem.eql(u8, dt, "bf16")) {
                fill16(@ptrCast(bytes), &seed);
            } else {
                fill32(@ptrCast(bytes), &seed);
            }
            const x = try a.alloc(f32, s.rows * s.width);
            fill32(@ptrCast(std.mem.sliceAsBytes(x)), &seed);
            const y = try a.alloc(f32, s.rows * s.outputs);
            const t = cpu.rows.Tensor{
                .dtype = if (std.mem.eql(u8, dt, "bf16")) .bf16 else .f32,
                .rank = 2,
                .shape = .{ s.outputs, s.width, 1, 1, 1 },
                .bytes = bytes,
            };
            try cpu.rows.project(t, x, y, s.rows, s.width, s.outputs, false); // warm + arm latch
            var best: i96 = std.math.maxInt(i96);
            var total: i96 = 0;
            for (0..iters) |_| {
                const t0 = std.Io.Clock.awake.now(init.io);
                try cpu.rows.project(t, x, y, s.rows, s.width, s.outputs, false);
                const dt_ns = t0.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
                if (dt_ns < best) best = dt_ns;
                total += dt_ns;
            }
            const avg: u64 = @intCast(@divTrunc(total, @as(i96, @intCast(iters))));
            try w.print("{s} rows={d} width={d} outputs={d}: best {d} ns avg {d} ns -> {d:.2} GFLOP/s (best) checksum {e}\n", .{
                dt, s.rows, s.width, s.outputs, best, avg, gops(s.rows, s.width, s.outputs, @intCast(best)), checksum(y),
            });
            try w.flush();
        }
    }
    try w.flush();
}

fn checksum(y: []const f32) f64 {
    var acc: f64 = 0;
    for (y) |v| acc += @as(f64, v);
    return acc;
}
