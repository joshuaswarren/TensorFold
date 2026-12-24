//! simd_qmm's 1-2 row scalar twin with its input made in the same dispatch: silu(gate) * up, or an RMS-normed row.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const sq = @import("simd_qmm.zig");

const s_values = [_]u32{ 8, 16, 32 };
const count = s_values.len * 2 * sq.max_scalar_rows;
const Set = [count]mtl.Pipeline;

/// The tiles' helpers, then the fused kernels; `width` compiles tf_sq_nrm too, dividing by that constant.
pub fn source(a: std.mem.Allocator, width: ?usize) ![]u8 {
    const w = width orelse return std.mem.concat(a, u8, &.{ sources.core_simd_qmm, "\n", sources.core_simd_qmm_fused });
    return std.fmt.allocPrint(a, "{s}\n#define TF_SQ_NRM_K {d}\n{s}", .{ sources.core_simd_qmm, w, sources.core_simd_qmm_fused });
}

fn at(s: usize, nr: usize, rows: usize) usize {
    return std.mem.indexOfScalar(u32, &s_values, @intCast(s)).? * 4 + (nr - 1) * 2 + rows - 1;
}

fn loadSet(device: mtl.Device, text: []const u8, prefix: []const u8) !Set {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
    defer lib.deinit();
    var set: Set = undefined;
    var made: usize = 0;
    errdefer for (set[0..made]) |p| p.deinit();
    for (s_values) |s| for ([_]usize{ 1, 2 }) |nr| for ([_]usize{ 1, 2 }) |rows| {
        var buf: [32]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}_{d}_{d}_{d}", .{ prefix, s, nr, rows });
        std.debug.assert(made == at(s, nr, rows));
        set[made] = try mtl.Pipeline.init(device, lib, name, false);
        made += 1;
    };
    return set;
}

/// tf_sq_glu: silu(gate) * up staged in place of X.
pub const Glu = struct {
    set: Set,

    pub fn load(a: std.mem.Allocator, device: mtl.Device) !Glu {
        const text = try source(a, null);
        defer a.free(text);
        return fromSource(device, text);
    }

    pub fn fromSource(device: mtl.Device, text: []const u8) !Glu {
        return .{ .set = try loadSet(device, text, "tf_sq_glu") };
    }

    pub fn deinit(p: *Glu) void {
        for (p.set) |x| x.deinit();
    }
};

/// tf_sq_nrm at one width: a norm_xs RMSNorm staged in place of X.
pub const Nrm = struct {
    set: Set,
    width: usize,

    pub fn load(a: std.mem.Allocator, device: mtl.Device, width: usize) !Nrm {
        const text = try source(a, width);
        defer a.free(text);
        return fromSource(device, text, width);
    }

    pub fn fromSource(device: mtl.Device, text: []const u8, width: usize) !Nrm {
        return .{ .set = try loadSet(device, text, "tf_sq_nrm"), .width = width };
    }

    pub fn deinit(p: *Nrm) void {
        for (p.set) |x| x.deinit();
    }
};

/// The scalar twin's launch (simd_qmm.call) for `n` outputs whose row is `whole` wide (0: `n`).
pub const Launch = struct { index: usize, groups: usize, threads: usize };

pub fn launch(n: usize, k: usize, rows: usize, whole: usize) !Launch {
    if (n == 0 or n % 8 != 0 or n > std.math.maxInt(i32) or k == 0 or k % 64 != 0 or k > std.math.maxInt(i32)) return error.UnsupportedSimdShape;
    const s = sq.chunks(n, whole);
    if (sq.scalarBlock(rows, s) == 0) return error.UnsupportedSimdShape;
    const nr: usize = if (n > 2048) 2 else 1;
    const slots = (32 / s) * nr;
    const sgs: usize = if (n > 2048) @max(1, 16 / slots) else 8;
    const per = sgs * slots;
    return .{ .index = at(s, nr, rows), .groups = (n + per - 1) / per, .threads = sgs * 32 };
}

/// `simd_qmm.call`'s scalar shape at 1-2 rows with silu(gate) * up as X: gate at 0, up at 6, row stride 2k elements.
pub fn callGlu(p: *const Glu, n: usize, k: usize, rows: usize, whole: usize) !sq.Call {
    const l = try launch(n, k, rows, whole);
    if (p.set[l.index].maxThreads() < l.threads) return error.SimdThreads;
    return .{ .pipeline = p.set[l.index], .args = .{ .k = @intCast(k), .n = @intCast(n), .r = @intCast(rows) }, .groups = .{ .width = l.groups }, .threads = l.threads };
}

/// `encode` with the gate|up row bound for a `callGlu` call: gate at 0 (as X), up at 6.
pub fn encodeGlu(e: mtl.ComputeEncoder, c: sq.Call, m: sq.Matrix, gate: mtl.Buffer, gate_off: usize, up: mtl.Buffer, up_off: usize, y: mtl.Buffer, y_off: usize) void {
    e.setBuffer(up, up_off, 6);
    sq.encode(e, c, m, gate, gate_off, y, y_off);
}

/// norm_xs's extra words: norm weight's +1 convention; has_r gates the R add, w_ho the HO write, yn the out stride.
pub const NrmArgs = extern struct { k: i32, n: i32, r: i32, one: f32 = 1.0, shift: u32, has_r: u32, yn: u32, w_ho: u32 };
pub const NrmCall = struct { pipeline: mtl.Pipeline, args: NrmArgs, groups: usize, threads: usize };

/// `callGlu`'s shape for a normed row: `k` is the pipelines' own width, a multiple of 512 up to 16384.
pub fn callNrm(p: *const Nrm, n: usize, k: usize, rows: usize, whole: usize, shift: bool, has_r: bool, yn: usize, w_ho: bool) !NrmCall {
    if (k != p.width or k % 512 != 0 or k > 16384) return error.UnsupportedSimdShape;
    const l = try launch(n, k, rows, whole);
    if (p.set[l.index].maxThreads() < l.threads) return error.SimdThreads;
    const args = NrmArgs{ .k = @intCast(k), .n = @intCast(n), .r = @intCast(rows), .shift = @intFromBool(shift), .has_r = @intFromBool(has_r), .yn = @intCast(yn), .w_ho = @intFromBool(w_ho) };
    return .{ .pipeline = p.set[l.index], .args = args, .groups = l.groups, .threads = l.threads };
}

/// `simd_qmm.encode`'s layout for a `callNrm` call: H at 0 (as X), R at 6, norm weight at 7, eps at 8, HO at 9.
pub fn encodeNrm(e: mtl.ComputeEncoder, c: NrmCall, m: sq.Matrix, h: mtl.Buffer, h_off: usize, y: mtl.Buffer, y_off: usize, r: mtl.Buffer, r_off: usize, wt: mtl.Buffer, wt_off: usize, eps: mtl.Buffer, eps_off: usize, ho: mtl.Buffer, ho_off: usize) void {
    e.setPipeline(c.pipeline);
    e.setBuffer(h, h_off, 0);
    e.setBuffer(m.w, m.w_off, 1);
    e.setBuffer(m.scales, m.s_off, 2);
    e.setBuffer(m.biases, m.b_off, 3);
    e.setValue(c.args, 4);
    e.setBuffer(y, y_off, 5);
    e.setBuffer(r, r_off, 6);
    e.setBuffer(wt, wt_off, 7);
    e.setBuffer(eps, eps_off, 8);
    e.setBuffer(ho, ho_off, 9);
    e.dispatchGroups(.{ .width = c.groups }, .{ .width = c.threads });
}

test "simd_qmm fused: a composite member launches its row's chunk count, not its own" {
    const own = try launch(2048, 5120, 1, 0);
    const member = try launch(2048, 5120, 1, 8192);
    try std.testing.expectEqual(at(16, 1, 1), own.index);
    try std.testing.expectEqual(at(8, 1, 1), member.index);
    try std.testing.expectEqual(@as(usize, 256), member.threads);
    try std.testing.expectEqual(Launch{ .index = at(8, 2, 2), .groups = 544, .threads = 64 }, try launch(8704, 5120, 2, 0));
    try std.testing.expectEqual(Launch{ .index = at(16, 2, 1), .groups = 320, .threads = 128 }, try launch(5120, 17408, 1, 0));
    try std.testing.expectError(error.UnsupportedSimdShape, launch(2048, 5120, 3, 0));
    try std.testing.expectError(error.UnsupportedSimdShape, launch(2044, 5120, 1, 0));
}

test "simd_qmm fused: the norm divides by the width it was compiled for, and the gate library leaves it out" {
    const a = std.testing.allocator;
    const nrm = try source(a, 5120);
    defer a.free(nrm);
    const glu = try source(a, null);
    defer a.free(glu);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, nrm, "#define TF_SQ_NRM_K 5120\n"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, nrm, "total / float(TF_SQ_NRM_K)"));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, nrm, "total / float(K)"));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, glu, "#define TF_SQ_NRM_K"));
}
