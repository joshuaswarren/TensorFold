//! Time exp_pack.decode and decodePage on deterministic KV fixtures and emit exact output SHA-256 digests.
const std = @import("std");
const kv = @import("root.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

const Fixture = enum {
    bf16_64k_mixed,
    bf16_64k_pos7b,
    fp16_64k_11b,
    fp16_64k_8b,
    bf16_4k_mixed,
    bf16_256b_tiny,
    bf16_64k_fib12,
};

const Mode = enum { exp_decode, decode_page };

const Rng = struct {
    state: u64,
    fn next(self: *Rng) u64 {
        var s = self.state;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.state = s;
        return s;
    }
    fn gaussian(self: *Rng) f64 {
        var sum: f64 = 0.0;
        for (0..12) |_| sum += @as(f64, @floatFromInt(self.next() >> 11)) * (1.0 / 9007199254740992.0);
        return sum - 6.0;
    }
};

fn fillGaussian(raw: []u8, dtype: kv.KvDtype, seed: u64, mask: u16, all_pos: bool) void {
    var rng: Rng = .{ .state = seed };
    for (0..raw.len / 2) |i| {
        var v = rng.gaussian();
        if (all_pos and v < 0.0) v = -v;
        const f: f32 = @floatCast(v);
        var w: u16 = if (dtype == .bf16) @truncate(@as(u32, @bitCast(f)) >> 16) else @bitCast(@as(f16, @floatCast(f)));
        w &= mask;
        std.mem.writeInt(u16, raw[2 * i ..][0..2], w, .little);
    }
}

fn fillFib12(raw: []u8) void {
    const count = raw.len / 2;
    var weights: [20]usize = undefined;
    weights[0] = 1;
    weights[1] = 1;
    for (2..weights.len) |i| weights[i] = weights[i - 1] + weights[i - 2];
    var at: usize = 0;
    for (weights, 0..) |w, sym| {
        const exp: u16 = @intCast(110 + sym);
        for (0..w) |j| {
            if (at >= count) break;
            const word: u16 = (@as(u16, @intCast(j & 1)) << 15) | (exp << 7) | @as(u16, @intCast((at * 37) & 0x7f));
            std.mem.writeInt(u16, raw[2 * at ..][0..2], word, .little);
            at += 1;
        }
    }
    while (at < count) : (at += 1) {
        const word: u16 = (@as(u16, @intCast(at & 1)) << 15) | (@as(u16, 129) << 7) | @as(u16, @intCast((at * 13) & 0x7f));
        std.mem.writeInt(u16, raw[2 * at ..][0..2], word, .little);
    }
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 4) return error.ExpectedModeFixtureAndIterations;
    const mode = std.meta.stringToEnum(Mode, args[1]) orelse return error.UnknownMode;
    const fixture = std.meta.stringToEnum(Fixture, args[2]) orelse return error.UnknownFixture;
    const iterations = try std.fmt.parseInt(usize, args[3], 10);

    var raw_buf: [kv.max_page_bytes]u8 = undefined;
    var payload_buf: [kv.max_page_bytes + 512]u8 = undefined;
    var encoded_buf: [kv.HEADER_BYTES + kv.max_page_bytes]u8 = undefined;
    var decoded_buf: [kv.max_page_bytes]u8 = undefined;

    const dtype: kv.KvDtype = switch (fixture) {
        .fp16_64k_11b, .fp16_64k_8b => .fp16,
        else => .bf16,
    };
    const raw_len: usize = switch (fixture) {
        .bf16_4k_mixed => 4096,
        .bf16_256b_tiny => 256,
        else => kv.max_page_bytes,
    };
    const raw = raw_buf[0..raw_len];
    const decoded = decoded_buf[0..raw_len];
    switch (fixture) {
        .bf16_64k_mixed => fillGaussian(raw, .bf16, 0x1001, 0xffff, false),
        .bf16_64k_pos7b => fillGaussian(raw, .bf16, 0x1002, 0xffff, true),
        .fp16_64k_11b => fillGaussian(raw, .fp16, 0x2001, 0xffff, false),
        .fp16_64k_8b => fillGaussian(raw, .fp16, 0x2002, 0xfff8, false),
        .bf16_4k_mixed => fillGaussian(raw, .bf16, 0x3001, 0xffff, false),
        .bf16_256b_tiny => fillGaussian(raw, .bf16, 0x4001, 0xffff, false),
        .bf16_64k_fib12 => fillFib12(raw),
    }

    const plan = kv.exp_pack.plan(raw, dtype);
    if (!kv.exp_pack.encode(raw, dtype, &plan, .{ .output = payload_buf[0..plan.payload_len] })) return error.EncodeFailed;
    const payload = payload_buf[0..plan.payload_len];
    const rcpt = try kv.encodePage(raw, dtype, 0x51a9c3e7, &encoded_buf);
    if (rcpt.mode != .exp_plane_pack) return error.UnexpectedCodecMode;
    const encoded = encoded_buf[0..rcpt.encoded_bytes];

    var max_len: u4 = 1;
    for (plan.lens[0..plan.num_syms]) |l| if (l > max_len) {
        max_len = l;
    };

    for (0..8) |_| {
        if (mode == .exp_decode) try kv.exp_pack.decode(payload, dtype, decoded) else _ = try kv.decodePage(encoded, dtype, 0x51a9c3e7, decoded);
    }
    if (!std.mem.eql(u8, raw, decoded)) return error.DecodedMismatch;

    const start = std.Io.Clock.awake.now(init.io);
    for (0..iterations) |_| {
        std.mem.doNotOptimizeAway(&payload_buf);
        if (mode == .exp_decode) {
            try kv.exp_pack.decode(payload, dtype, decoded);
        } else {
            _ = try kv.decodePage(encoded, dtype, 0x51a9c3e7, decoded);
        }
        std.mem.doNotOptimizeAway(&decoded_buf);
    }
    const elapsed = start.durationTo(std.Io.Clock.awake.now(init.io));
    if (!std.mem.eql(u8, raw, decoded)) return error.DecodedMismatch;

    var digest: [32]u8 = undefined;
    Sha256.hash(decoded, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    std.debug.print("{d} {d} {d} {d} {s}\n", .{ elapsed.nanoseconds, raw_len, payload.len, max_len, &hex });
}
