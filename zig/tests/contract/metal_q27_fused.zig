//! tf_sq_glu and tf_sq_nrm under the contract: float64 references, and the bits of the two dispatches each replaces.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const ref = @import("q27_fused_ref.zig");
const cases = @import("q27_fused_cases.zig");

const c = contract.spec;
const g = contract.gates;
const Affine = contract.affine.Affine;
const sq = tf.row_projection.simd;
const fused = tf.row_projection.simd_fused;
const quant = tf.qwen27.quant_gpu;

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    kern: quant.Kernels,
    v: cases.Variant,
    name: []const u8,
    tiles: ?sq.Pipelines = null,
    glu: ?fused.Glu = null,
    nrm: ?fused.Nrm = null,
    f: ?Affine = null, // its x is the staged row, so its float64 sums are the kernel's
    slack: []f64 = &.{},
    combined: []u16 = &.{},
    strided: std.ArrayList(u8) = .empty,
    h: rig_.Ref = undefined, // gate|up rows, or H
    r: rig_.Ref = undefined,
    wt: rig_.Ref = undefined,
    eps: rig_.Ref = undefined,
    dims: [2]rig_.Ref = undefined,
    w: rig_.Ref = undefined,
    s: rig_.Ref = undefined,
    b: rig_.Ref = undefined,
    row: rig_.Ref = undefined,
    sums: rig_.Ref = undefined,
    base: rig_.Ref = undefined,
    base_ho: rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: cases.Variant, name: []const u8) Probe {
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .kern = .{ .allocator = a, .device = device, .raw_tiles = !device.tensorUnits() }, .v = v, .name = name };
    }

    fn drop(p: *Probe) void {
        p.rig.reset();
        if (p.f) |f| f.deinit();
        p.f = null;
        p.a.free(p.slack);
        p.slack = &.{};
        p.a.free(p.combined);
        p.combined = &.{};
    }

    fn deinit(p: *Probe) void {
        p.drop();
        p.rig.deinit();
        p.strided.deinit(p.a);
        if (p.tiles) |*x| x.deinit();
        if (p.glu) |*x| x.deinit();
        if (p.nrm) |*x| x.deinit();
        p.kern.deinit();
    }

    fn kernel(p: *Probe) g.Kernel {
        return .{ .spec = cases.spec(p.v, p.name), .ctx = p, .vt = &vt, .control = if (p.v.fault == .none) null else .shapes };
    }

    /// Elements between output rows: a norm-fed member writes into its fused row, as nrmQuant binds it.
    fn stride(p: *const Probe) usize {
        return if (p.v.kind != .glu and p.v.whole != 0) p.v.whole else p.f.?.shape.n;
    }

    fn stored(p: *const Probe) usize {
        return if (p.v.kind == .norm) p.f.?.x.len else 0;
    }

    pub fn count(p: *Probe) usize {
        return p.f.?.shape.rows * p.stride() + p.stored();
    }

    fn load(p: *Probe, k: usize) !void {
        if (p.v.kind == .glu) {
            if (p.glu != null) return;
            const text = try cases.faulty(p.a, try fused.source(p.a, null), p.v.fault);
            defer p.a.free(text);
            p.glu = try fused.Glu.fromSource(p.rig.device, text);
            return;
        }
        if (p.nrm) |*old| {
            if (old.width == k) return;
            old.deinit();
            p.nrm = null;
        }
        const text = try cases.faulty(p.a, try fused.source(p.a, k), p.v.fault);
        defer p.a.free(text);
        p.nrm = try fused.Nrm.fromSource(p.rig.device, text, k);
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const step: usize = if (p.v.kind == .glu) 64 else 512;
        if (shape.rows == 0 or shape.n == 0 or shape.n % 8 != 0 or shape.k == 0 or shape.k % step != 0) return false;
        try p.load(shape.k);
        p.drop();
        p.f = try Affine.init(p.a, shape, 4, 64);
        const f = p.f.?;
        try f.fill(fill, seed);
        p.slack = try p.a.alloc(f64, f.x.len);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x51d_000b);
        if (p.v.kind == .glu) try p.gateRows(fill, prng.random()) else try p.normRows(fill, prng.random());
        const words = try p.a.alloc(u32, shape.n * shape.k / 8);
        defer p.a.free(words);
        f.words(words);
        p.w = try p.rig.input(std.mem.sliceAsBytes(words));
        p.s = try p.rig.input(std.mem.sliceAsBytes(f.scales));
        p.b = try p.rig.input(std.mem.sliceAsBytes(f.biases));
        for (&p.dims, 1..) |*d, rows| d.* = try p.rig.input(std.mem.asBytes(&[2]i32{ @intCast(rows), 16 }));
        p.row = try p.rig.scratch(2 * shape.k * 2);
        p.sums = try p.rig.scratch(16 * (shape.k / 64) * 4);
        p.base = try p.rig.scratch(shape.rows * shape.n * 2);
        p.base_ho = try p.rig.scratch(f.x.len * 2);
        p.out = try p.rig.output(p.count() * 2);
        return true;
    }

    /// Gate and up behind each staged value; gate 4 opens the gate (silu(32) is 32) so its integers survive.
    fn gateRows(p: *Probe, fill: g.Fill, rng: std.Random) !void {
        const f = p.f.?;
        const k = f.shape.k;
        const rows = try p.a.alloc(u16, 2 * f.x.len);
        defer p.a.free(rows);
        for (f.x, p.slack, 0..) |*x, *slack, i| {
            const planted = c.fromBf16(x.*);
            var pair = [2]u16{ c.toBf16(rng.float(f32) * 8 - 4), c.toBf16(rng.float(f32) * 4 - 2) };
            if (fill == .stress) pair = .{ c.toBf16(32), c.toBf16(planted / 32) };
            if (!std.math.isFinite(planted)) pair = .{ c.toBf16(1), x.* };
            rows[i / k * 2 * k + i % k] = pair[0];
            rows[(i / k * 2 + 1) * k + i % k] = pair[1];
            const one = ref.glu(pair[0], pair[1]);
            x.* = one.x;
            slack.* = one.slack;
        }
        p.h = try p.rig.input(std.mem.sliceAsBytes(rows));
    }

    /// H, R and the weight behind each staged value; gate 4 makes every H + R one, so the weight is the staged row.
    fn normRows(p: *Probe, fill: g.Fill, rng: std.Random) !void {
        const f = p.f.?;
        const k = f.shape.k;
        const has_r = p.v.kind == .norm;
        const one: f32 = if (p.v.shift) 1 else 0;
        const h = try p.a.alloc(u16, f.x.len);
        defer p.a.free(h);
        const r = try p.a.alloc(u16, f.x.len);
        defer p.a.free(r);
        const wt = try p.a.alloc(u16, k);
        defer p.a.free(wt);
        for (wt, f.x[0..k]) |*w, x| w.* = c.toBf16(if (fill == .stress) c.fromBf16(x) - one else rng.float(f32) * 2 - one);
        for (h, r, f.x) |*hv, *rv, x| {
            hv.* = c.toBf16(if (fill == .stress) (if (has_r) 0.5 else 1) else @floatCast(rng.floatNorm(f64) * 3));
            rv.* = c.toBf16(if (fill == .stress) 0.5 else @floatCast(rng.floatNorm(f64)));
            if (!std.math.isFinite(c.fromBf16(x))) hv.* = x;
        }
        p.combined = try p.a.alloc(u16, f.x.len);
        for (p.combined, h, r) |*v, hv, rv| v.* = if (has_r) ref.combine(hv, rv) else hv;
        const eps: f32 = 1e-6;
        for (0..f.shape.rows) |row| {
            const start = row * k;
            const inv = ref.inverse(p.combined[start..][0..k], eps);
            for (f.x[start..][0..k], p.slack[start..][0..k], p.combined[start..][0..k], wt) |*x, *slack, v, w| {
                const got = ref.norm(v, w, inv, p.v.shift, k);
                x.* = got.x;
                slack.* = got.slack;
            }
        }
        p.h = try p.rig.input(std.mem.sliceAsBytes(h));
        p.r = try p.rig.input(std.mem.sliceAsBytes(r));
        p.wt = try p.rig.input(std.mem.sliceAsBytes(wt));
        p.eps = try p.rig.input(std.mem.asBytes(&eps));
    }

    fn matrix(p: *const Probe) sq.Matrix {
        const s = p.f.?.shape;
        return .{ .w = p.w.buf, .w_off = p.w.off, .scales = p.s.buf, .s_off = p.s.off, .biases = p.b.buf, .b_off = p.b.off, .n = s.n, .k = s.k };
    }

    /// Two rows a launch, then an odd last one: the only windows the kernels take.
    fn encode(p: *Probe, e: mtl.ComputeEncoder) !void {
        const s = p.f.?.shape;
        const whole = if (p.v.fault == .chunks) 0 else p.v.whole;
        const has_r = p.v.kind == .norm;
        var first: usize = 0;
        while (first < s.rows) : (first += sq.max_scalar_rows) {
            const rows = @min(sq.max_scalar_rows, s.rows - first);
            const y = p.out.off + first * p.stride() * 2;
            const in = first * s.k * 2;
            if (p.v.kind == .glu) {
                const call = try fused.callGlu(&p.glu.?, s.n, s.k, rows, whole);
                fused.encodeGlu(e, call, p.matrix(), p.h.buf, p.h.off + 2 * in, p.h.buf, p.h.off + 2 * in + s.k * 2, p.out.buf, y);
                continue;
            }
            const call = try fused.callNrm(&p.nrm.?, s.n, s.k, rows, whole, p.v.shift, has_r, p.stride(), has_r);
            const ho = p.out.off + (if (has_r) s.rows * p.stride() * 2 + in else 0);
            fused.encodeNrm(e, call, p.matrix(), p.h.buf, p.h.off + in, p.out.buf, y, p.r.buf, p.r.off + in, p.wt.buf, p.wt.off, p.eps.buf, p.eps.off, p.out.buf, ho);
        }
    }

    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        p.encode(pass.e) catch |err| return p.rig.cancel(pass, err);
        try p.rig.finish(pass);
    }

    fn at(r: rig_.Ref, off: usize) quant.Ref {
        return .{ .buffer = r.buf, .offset = r.off + off };
    }

    /// The two dispatches the fused one replaces, window by window.
    fn encodeOld(p: *Probe, e: mtl.ComputeEncoder) !void {
        const s = p.f.?.shape;
        var first: usize = 0;
        while (first < s.rows) : (first += sq.max_scalar_rows) {
            const rows = @min(sq.max_scalar_rows, s.rows - first);
            const in = first * s.k * 2;
            const dims = at(p.dims[rows - 1], 0);
            const n: u32 = @intCast(rows);
            const k: u32 = @intCast(s.k);
            if (p.v.kind == .glu) {
                try p.kern.mlp(e, at(p.h, 2 * in), at(p.h, 2 * in + s.k * 2), dims, at(p.row, 0), at(p.sums, 0), k, n);
            } else {
                const r = if (p.v.kind == .norm) at(p.r, in) else null;
                try p.kern.normShift(e, at(p.h, in), r, at(p.wt, 0), at(p.eps, 0), dims, at(p.base_ho, in), at(p.row, 0), at(p.sums, 0), k, n, p.v.shift);
            }
            e.barrier();
            const call = try sq.call(&p.tiles.?, s.n, s.k, rows, true, false, p.v.whole);
            sq.encode(e, call, p.matrix(), p.row.buf, p.row.off, p.base.buf, p.base.off + first * s.n * 2);
            e.barrier();
        }
    }

    pub fn replaced(p: *Probe) ![]const u8 {
        if (p.tiles == null) p.tiles = try sq.Pipelines.load(p.rig.device);
        const pass = p.rig.begin();
        p.encodeOld(pass.e) catch |err| return p.rig.cancel(pass, err);
        try p.rig.finish(pass);
        const s = p.f.?.shape;
        try p.strided.resize(p.a, p.count() * 2);
        @memset(p.strided.items, 0xff);
        for (0..s.rows) |r| @memcpy(p.strided.items[r * p.stride() * 2 ..][0 .. s.n * 2], p.rig.bytes(p.base, s.rows * s.n * 2)[r * s.n * 2 ..][0 .. s.n * 2]);
        const ho = p.stored() * 2;
        @memcpy(p.strided.items[s.rows * p.stride() * 2 ..], p.rig.bytes(p.base_ho, ho));
        return p.strided.items;
    }

    /// `rows` tight rows of n into the output's layout: NaN between them (nothing is written there), then H + R.
    fn place(p: *Probe, tight: []const f64, out: []f64, gap: f64, tail: bool) void {
        const s = p.f.?.shape;
        @memset(out, gap);
        for (0..s.rows) |r| @memcpy(out[r * p.stride() ..][0..s.n], tight[r * s.n ..][0..s.n]);
        if (tail) for (out[s.rows * p.stride() ..], p.combined) |*o, v| {
            o.* = c.fromBf16(v);
        };
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        const n = p.f.?.outputs();
        const tight = try p.a.alloc(f64, 2 * n);
        defer p.a.free(tight);
        try p.f.?.reference(tight[0..n], tight[n..]);
        p.place(tight[0..n], want, std.math.nan(f64), p.stored() != 0);
        p.place(tight[n..], mag, 0, false);
    }

    /// The generic bound, plus each weight times what its staged input may have rounded away; H + R is exact.
    pub fn bounds(p: *Probe, want: []const f64, _: []const f64, allow: []f64) !void {
        const f = p.f.?;
        const s = f.shape;
        for (allow[0 .. s.rows * p.stride()], want[0 .. s.rows * p.stride()]) |*l, w| if (std.math.isNan(w)) {
            l.* = 0;
        };
        @memset(allow[s.rows * p.stride() ..], 0);
        for (p.slack, 0..) |slack, i| {
            if (slack == 0) continue;
            for (0..s.n) |j| {
                const group = j * (s.k / 64) + i % s.k / 64;
                const code: f64 = @floatFromInt(f.codes[j * s.k + i % s.k]);
                allow[i / s.k * p.stride() + j] += @abs(c.fromBf16(f.scales[group]) * code + c.fromBf16(f.biases[group])) * slack;
            }
        }
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        const tight = try p.a.alloc(f64, p.f.?.outputs());
        defer p.a.free(tight);
        try p.f.?.simulate(acc, order, tight);
        p.place(tight, out, std.math.nan(f64), p.stored() != 0);
    }
};

const vt = g.hooks(Probe);

pub fn collect(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, only: ?[]const u8, probes: *std.ArrayList(*Probe), kernels: *std.ArrayList(g.Kernel)) !void {
    for (cases.regs) |r| {
        if (only) |text| if (std.mem.indexOf(u8, r.name, text) == null) continue;
        const p = try a.create(Probe);
        errdefer a.destroy(p);
        p.* = Probe.init(a, device, queue, r.v, r.name);
        errdefer p.deinit();
        try kernels.append(a, p.kernel());
        errdefer _ = kernels.pop();
        try probes.append(a, p);
    }
}

pub fn release(a: std.mem.Allocator, probes: *std.ArrayList(*Probe)) void {
    for (probes.items) |p| {
        p.deinit();
        a.destroy(p);
    }
    probes.deinit(a);
}
