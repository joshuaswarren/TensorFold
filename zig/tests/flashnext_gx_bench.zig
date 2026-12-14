//! Times the recorded 4/32 expert kernels against gx.zig's grouped launches on this GPU, 5 to 16 rows.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const Fixture = tf.flashnext_grouped_fixture.Fixture;

const widths = blk: {
    var out: [12]usize = undefined;
    for (&out, 5..) |*w, rows| w.* = rows;
    break :blk out;
};
const warm = 3;
const repeats = 31;
const seed = 0x2764;

const Arm = enum { recorded, grouped, grouped_mb2 };

fn run(p: *Fixture, arm: Arm) !f64 {
    _ = switch (arm) {
        .recorded => try p.run(false, false, false),
        .grouped => try p.run(true, false, false),
        .grouped_mb2 => try p.run(true, false, true),
    };
    return p.last_gpu;
}

pub fn main() !void {
    const a = std.heap.page_allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    std.debug.print("{s} (applegpu_g{d})\n", .{ std.mem.span(device.name()), device.generation() });
    for (widths) |rows| {
        const p = try Fixture.init(a, device, queue, rows, seed, false, true);
        defer p.deinit(a);
        var t: [3][repeats]f64 = undefined;
        for (0..warm) |_| {
            _ = try run(p, .recorded);
            _ = try run(p, .grouped);
            _ = try run(p, .grouped_mb2);
        }
        for (0..repeats) |i| for ([_]Arm{ .recorded, .grouped, .grouped_mb2 }, 0..) |arm, k| {
            t[k][i] = try run(p, arm);
        };
        var med: [3]f64 = undefined;
        for (&t, &med) |*s, *m| {
            std.mem.sort(f64, s, {}, std.sort.asc(f64));
            m.* = s[repeats / 2] * 1.0e6;
        }
        std.debug.print("GX_BENCH rows={d:>4} recorded_us={d:>9.1} grouped_us={d:>9.1} mb2_us={d:>9.1} saved_pct={d:>7.1} min_us={d:>9.1} {d:>9.1} {d:>9.1}\n", .{ rows, med[0], med[1], med[2], (med[0] - med[1]) / med[0] * 100, t[0][0] * 1.0e6, t[1][0] * 1.0e6, t[2][0] * 1.0e6 });
    }
}
