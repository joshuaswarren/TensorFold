const std = @import("std");
const c = @import("config.zig");
const mx = @import("cpu_mixers.zig");
const bf16 = @import("bf16_round").bits;

const Output = struct {
    q: [c.hidden]u16 = undefined,
    k: [c.hidden]u16 = undefined,
    v: [c.hidden]u16 = undefined,
    decay: [c.linear_heads]f32 = undefined,
    beta: [c.linear_heads]u16 = undefined,
    saved: [(c.conv_taps - 1) * c.conv_dim]u16 = undefined,
};

const Case = struct {
    input: mx.ConvInput,
    weights: [c.conv_dim * c.conv_taps]u16,
    a: [c.linear_heads]u16,
    b: [c.linear_heads]u16,
    a_log: [c.linear_heads]f32,
    bias: [c.linear_heads]u16,

    fn run(x: *const Case, row: usize, out: *Output) void {
        mx.gdnPre(x.input, row, &x.weights, &x.a, &x.b, &x.a_log, &x.bias, &out.q, &out.k, &out.v, &out.decay, &out.beta, &out.saved);
    }
};

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 3) return error.ExpectedRowsAndRepetitions;
    const rows = try std.fmt.parseInt(usize, args[1], 10);
    const reps = try std.fmt.parseInt(usize, args[2], 10);
    if (rows == 0 or reps == 0) return error.EmptyBenchmark;
    var seed = std.Random.DefaultPrng.init(18128);
    const rng = seed.random();
    const history = try a.alloc(u16, (c.conv_taps - 1) * c.conv_dim);
    const qkv = try a.alloc(u16, try std.math.mul(usize, rows, c.conv_dim));
    var x: Case = .{ .input = .{ .saved = history, .qkv = qkv }, .weights = undefined, .a = undefined, .b = undefined, .a_log = undefined, .bias = undefined };
    for ([_][]u16{ history, qkv, &x.weights, &x.a, &x.b, &x.bias }) |buf| {
        for (buf) |*word| word.* = bf16(rng.floatNorm(f32));
    }
    for (&x.a_log) |*value| value.* = rng.floatNorm(f32);
    const out = try a.alloc(Output, rows);
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    for (out, 0..) |*row, i| {
        x.run(i, row);
        inline for (.{ &row.q, &row.k, &row.v, &row.decay, &row.beta, &row.saved }) |field| {
            hash.update(std.mem.asBytes(field));
        }
    }
    const digest = hash.finalResult();
    const io = init.io;
    const t0 = std.Io.Clock.awake.now(io);
    for (0..reps) |_| {
        for (out, 0..) |*row, i| x.run(i, row);
        std.mem.doNotOptimizeAway(out.ptr);
    }
    const ns = t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    var buf: [256]u8 = undefined;
    try std.Io.File.stdout().writeStreamingAll(io, try std.fmt.bufPrint(&buf, "{d} {x}\n", .{ ns, &digest }));
}
