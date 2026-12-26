//! Standalone CPU benchmark for `zig/src/server/flac.zig`: timings, output size, and full SHA-256 digest.
const std = @import("std");
const builtin = @import("builtin");
const flac = @import("flac.zig");

const Workload = struct {
    name: []const u8,
    len: usize,
    rate: u32,
    channels: u8,
    kind: enum { speech, noise, mixed },
    default_iters: usize,
};

const workloads = [_]Workload{
    .{ .name = "short_1s_24k_mono", .len = 24_000, .rate = 24000, .channels = 1, .kind = .speech, .default_iters = 40 },
    .{ .name = "speech_10s_24k_mono", .len = 240_000, .rate = 24000, .channels = 1, .kind = .speech, .default_iters = 10 },
    .{ .name = "speech_10s_48k_stereo", .len = 480_000, .rate = 48000, .channels = 2, .kind = .speech, .default_iters = 5 },
    .{ .name = "speech_30s_44k_mono", .len = 1_323_000, .rate = 44100, .channels = 1, .kind = .speech, .default_iters = 3 },
    .{ .name = "speech_30s_44k_stereo", .len = 1_323_000, .rate = 44100, .channels = 2, .kind = .speech, .default_iters = 3 },
    .{ .name = "noise_10s_44k_mono", .len = 441_000, .rate = 44100, .channels = 1, .kind = .noise, .default_iters = 5 },
    .{ .name = "mixed_10s_44k_stereo", .len = 441_000, .rate = 44100, .channels = 2, .kind = .mixed, .default_iters = 5 },
};

fn monotonicNs(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).toNanoseconds();
}

fn processCpuNs(io: std.Io) i96 {
    if (comptime builtin.os.tag == .linux) {
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.PROCESS_CPUTIME_ID, &ts);
        return @as(i96, ts.sec) * 1_000_000_000 + @as(i96, ts.nsec);
    }
    return monotonicNs(io);
}

fn fillWorkload(take: []f32, w: Workload) void {
    var prng = std.Random.DefaultPrng.init(0xF1AC_18128);
    const rnd = prng.random();
    const rate_f: f64 = @floatFromInt(w.rate);
    for (take, 0..) |*x, i| {
        const t = @as(f64, @floatFromInt(i)) / rate_f;
        x.* = switch (w.kind) {
            .speech => blk: {
                const env = 0.5 + 0.5 * @sin(2.0 * std.math.pi * 3.1 * t);
                const voice = env * (0.45 * @sin(2.0 * std.math.pi * 165.0 * t) +
                    0.22 * @sin(2.0 * std.math.pi * 495.0 * t) +
                    0.12 * @sin(2.0 * std.math.pi * 1120.0 * t) +
                    0.05 * @sin(2.0 * std.math.pi * 2450.0 * t));
                break :blk @floatCast(voice + 0.015 * (rnd.float(f32) * 2.0 - 1.0));
            },
            .noise => rnd.float(f32) * 2.0 - 1.0,
            .mixed => switch ((i / flac.block_size) % 4) {
                0 => 0.0,
                1 => @floatCast(0.7 * @sin(2.0 * std.math.pi * 440.0 * t)),
                2 => if (i % 2 == 0) 1.0 else -1.0,
                else => rnd.float(f32) * 2.0 - 1.0,
            },
        };
    }
}

fn runWorkload(io: std.Io, gpa: std.mem.Allocator, w: Workload, iters: usize, flip_control: bool) !void {
    const take = try gpa.alloc(f32, w.len);
    defer gpa.free(take);
    fillWorkload(take, w);
    if (flip_control) take[w.len / 2] = if (take[w.len / 2] >= 0.0) -0.5 else 0.5;
    {
        const warm = try flac.encode(gpa, take, w.rate, w.channels);
        gpa.free(warm);
    }
    var digest: [32]u8 = undefined;
    var out_len: usize = 0;
    const w0 = monotonicNs(io);
    const c0 = processCpuNs(io);
    for (0..iters) |iter| {
        const out = try flac.encode(gpa, take, w.rate, w.channels);
        out_len = out.len;
        if (iter == 0) std.crypto.hash.sha2.Sha256.hash(out, &digest, .{});
        gpa.free(out);
    }
    const c1 = processCpuNs(io);
    const w1 = monotonicNs(io);
    std.debug.print("{s} {d} {d} {d} {d} {d} {x}\n", .{
        w.name, w.len * 2 * @as(usize, w.channels), out_len, iters, c1 - c0, w1 - w0, digest,
    });
}

pub fn main(init: std.process.Init) !void {
    const gpa = if (builtin.link_libc) std.heap.c_allocator else std.heap.page_allocator;
    var args = try init.minimal.args.iterateAllocator(gpa);
    defer args.deinit();
    _ = args.next();
    const filter = args.next() orelse "all";
    const iters_arg = args.next();
    const flip = if (args.next()) |flag| std.mem.eql(u8, flag, "--flip") else false;
    var ran = false;
    for (workloads) |w| {
        if (!std.mem.eql(u8, filter, "all") and !std.mem.eql(u8, filter, w.name)) continue;
        const iters = if (iters_arg) |s| try std.fmt.parseInt(usize, s, 10) else w.default_iters;
        try runWorkload(init.io, gpa, w, iters, flip);
        ran = true;
    }
    if (!ran) return error.UnknownWorkload;
}
