//! Device probe for issue #3622: runs the Ling bf16 Metal routed+shared expert path
//! (`families/ling/metal_moe.zig`) over a fabricated safetensors layer and prints wall
//! time plus an output hash. Shard bytes come from a fixed-seed PRNG, so a
//! serial-launch build and a grouped-launch build compare bit-for-bit on the same GPU.
//!
//! usage: tf-ling-moe-probe <ckpt_dir> <rows> <iters> [shared|spread|mixed]

const std = @import("std");
const mtl = @import("metal");
const ck = @import("ling_checkpoint");
const Rows = @import("ling_rows").Rows;
const Moe = @import("ling_moe").Moe;
const Ref = @import("kimi_kernels").Ref;

const hidden: u32 = 256;
const inter: u32 = 64;
const experts: u32 = 128;
const topk: u32 = 8;
const prefix = "model.layers.1.mlp.";

const Dist = enum { shared, spread, mixed };

fn bf16(value: f32) u16 {
    const u: u32 = @bitCast(value);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

const Prng = struct {
    s: u64,
    fn next(p: *Prng) u64 {
        p.s ^= p.s << 13;
        p.s ^= p.s >> 7;
        p.s ^= p.s << 17;
        return p.s;
    }
    fn f(p: *Prng) f32 {
        return @as(f32, @floatFromInt(@as(i32, @intCast(p.next() % 2001)) - 1000)) / 8000.0;
    }
};

/// Appends one tensor of PRNG bf16 rows to `blob`/`header`, records its name.
fn addWeight(a: std.mem.Allocator, prng: *Prng, header: *std.ArrayList(u8), blob: *std.ArrayList(u8), names: *std.ArrayList([]const u8), off: *usize, name: []const u8, rows_n: u32, cols: u32) !void {
    const start = blob.items.len;
    try blob.ensureUnusedCapacity(a, rows_n * cols * 2);
    for (0..rows_n * cols) |_| {
        var v = bf16(prng.f());
        blob.appendSliceAssumeCapacity(std.mem.asBytes(&v));
    }
    const frag = try std.fmt.allocPrint(a, "{s}\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ if (off.* == 0) "" else ",", name, rows_n, cols, off.*, off.* + blob.items.len - start });
    try header.appendSlice(a, frag);
    off.* += blob.items.len - start;
    try names.append(a, try a.dupe(u8, name));
}

/// Writes <dir>/model.safetensors with one MoE layer: router, expert bias
/// (`dist` steers the route picks), 128 experts, shared expert. Returns names.
fn writeShard(a: std.mem.Allocator, io: std.Io, dir_path: []const u8, dist: Dist) ![][]const u8 {
    var prng = Prng{ .s = 0x9e3779b97f4a7c15 };
    var header: std.ArrayList(u8) = .empty;
    var blob: std.ArrayList(u8) = .empty;
    var names: std.ArrayList([]const u8) = .empty;
    var off: usize = 0;
    var nb: [256]u8 = undefined;

    try header.append(a, '{');
    try addWeight(a, &prng, &header, &blob, &names, &off, prefix ++ "gate.weight", experts, hidden);
    // expert_bias, f32: written by hand since it is the only non-bf16 tensor.
    const bias_off = blob.items.len;
    try blob.ensureUnusedCapacity(a, experts * 4);
    for (0..experts) |e| {
        const v: f32 = switch (dist) {
            .shared => if (e < topk) 10.0 else 0.0,
            .spread => 0.0,
            .mixed => if (e < 4) 10.0 else 0.0,
        };
        blob.appendSliceAssumeCapacity(std.mem.asBytes(&v));
    }
    const bias_frag = try std.fmt.allocPrint(a, ",\"{s}gate.expert_bias\":{{\"dtype\":\"F32\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ prefix, experts, off, off + blob.items.len - bias_off });
    try header.appendSlice(a, bias_frag);
    off += blob.items.len - bias_off;
    try names.append(a, try a.dupe(u8, prefix ++ "gate.expert_bias"));
    for (0..experts) |e| {
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |p| {
            const down = std.mem.eql(u8, p, "down_proj");
            try addWeight(a, &prng, &header, &blob, &names, &off, try std.fmt.bufPrint(&nb, "{s}experts.{d}.{s}.weight", .{ prefix, e, p }), if (down) hidden else inter, if (down) inter else hidden);
        }
    }
    for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |p| {
        const down = std.mem.eql(u8, p, "down_proj");
        try addWeight(a, &prng, &header, &blob, &names, &off, try std.fmt.bufPrint(&nb, "{s}shared_experts.{s}.weight", .{ prefix, p }), if (down) hidden else inter, if (down) inter else hidden);
    }
    try header.append(a, '}');
    for (0..(8 - (8 + header.items.len) % 8) % 8) |_| try header.append(a, ' ');

    var bytes: std.ArrayList(u8) = .empty;
    var len8: [8]u8 = undefined;
    std.mem.writeInt(u64, &len8, header.items.len, .little);
    try bytes.appendSlice(a, &len8);
    try bytes.appendSlice(a, header.items);
    try bytes.appendSlice(a, blob.items);
    const full = try std.fs.path.join(a, &.{ dir_path, "model.safetensors" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = full, .data = bytes.items });
    return names.items;
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 4 or args.len > 5) return error.Usage;
    const dir_path = args[1];
    const n = try std.fmt.parseInt(u32, args[2], 10);
    const iters = try std.fmt.parseInt(u32, args[3], 10);
    const dist: Dist = if (args.len == 5) std.meta.stringToEnum(Dist, args[4]) orelse return error.Usage else .mixed;
    if (n == 0 or n > 128) return error.RowCapacity;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();

    try std.Io.Dir.cwd().createDirPath(init.io, dir_path);
    const names = try writeShard(init.gpa, init.io, dir_path, dist);

    var model = ck.Checkpoint{ .arena = std.heap.ArenaAllocator.init(init.gpa), .device = device };
    defer model.deinit();
    const a = model.arena.allocator();
    try model.files.append(a, .{ .path = try std.fs.path.joinZ(a, &.{ dir_path, "model.safetensors" }) });
    for (names) |name| try model.where.put(a, try a.dupe(u8, name), 0);

    var rows = try Rows.init(init.gpa, device, n);
    defer rows.deinit();
    var moe = try Moe.init(&rows, hidden, inter);

    const x = try rows.buffer(n * hidden * 2);
    var prng = Prng{ .s = 0xabcdef0123456789 };
    for (x.slice(u16, n * hidden)) |*v| v.* = bf16(prng.f());
    const out = try rows.buffer(n * hidden * 2);
    const ref: Ref = .{ .buf = x };
    const oref: Ref = .{ .buf = out };

    // One warmup interleaves and caches every used expert weight, then `iters` timed.
    try moe.forward(&rows, &model, prefix, ref, oref, n);
    const hash0 = std.hash.XxHash64.hash(0, out.slice(u8, n * hidden * 2));
    var best: u64 = std.math.maxInt(u64);
    var sum: u64 = 0;
    for (0..iters) |_| {
        const t0 = std.Io.Clock.awake.now(init.io);
        try moe.forward(&rows, &model, prefix, ref, oref, n);
        const took: u64 = @intCast(t0.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds());
        sum += took;
        best = @min(best, took);
    }
    const hash = std.hash.XxHash64.hash(0, out.slice(u8, n * hidden * 2));
    std.debug.print("rows={d} dist={s} iters={d} mean_ms={d:.3} best_ms={d:.3} out_xxh64={x} warmup_xxh64={x}\n", .{ n, @tagName(dist), iters, @as(f64, @floatFromInt(sum)) / @as(f64, @floatFromInt(iters)) / 1e6, @as(f64, @floatFromInt(best)) / 1e6, hash, hash0 });
}
