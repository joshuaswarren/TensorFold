//! SealKV sealed-block KV coding (arXiv:2612.02036): a per-block mean, then trellis or scalar residual coding.
const std = @import("std");
const bf16_round = @import("bf16_round.zig");

pub const Config = struct {
    dim: u32,
    block: u32 = 64,
    sink: u32 = 4,
    window: u32 = 32,
    bits: u5 = 4,
    mean_bits: u5 = 8,
};

/// A frame's regions for `pos` positions: sink and the open tail stay bf16; only completed middle blocks seal.
pub const Plan = struct {
    sink: u32,
    sealed: u32,
    open: u32,
    window: u32,
};

pub fn plan(cfg: Config, pos: u32) Plan {
    const live = cfg.sink + cfg.window;
    const sealed = if (pos <= live) 0 else (pos - live) / cfg.block * cfg.block;
    const sink = @min(pos, cfg.sink);
    const tail = pos - sink - sealed;
    const window = @min(tail, cfg.window);
    return .{ .sink = sink, .sealed = sealed, .open = tail - window, .window = window };
}

/// Bytes of one sealed block: a mean record then `block` per-token records.
pub fn blockBytes(cfg: Config) usize {
    std.debug.assert(cfg.mean_bits % 8 == 0);
    const mean_codes = @as(usize, cfg.dim) * cfg.mean_bits / 8;
    return 2 + mean_codes + cfg.block * (2 + codesBytes(cfg));
}

fn codesBytes(cfg: Config) usize {
    return (@as(usize, cfg.dim) * cfg.bits + 7) / 8;
}

const Header = struct { scale: u16, codes: usize };

fn putHeader(rec: []u8, scale: u16, dim: u32) Header {
    std.mem.writeInt(u16, rec[0..2], scale, .little);
    return .{ .scale = scale, .codes = @as(usize, dim) };
}
/// Per-channel means of `rows`, stored into `out` with their stored values into `mu`; returns the record's end.
fn writeMeans(cfg: Config, rows: []const u16, mu: []f32, out: []u8) usize {
    @memset(mu[0..cfg.dim], 0);
    for (0..cfg.block) |t| {
        for (0..cfg.dim) |d| mu[d] += bf16_round.value(rows[t * cfg.dim + d]);
    }
    var absmax: f32 = 0;
    for (0..cfg.dim) |d| {
        mu[d] /= @floatFromInt(cfg.block);
        absmax = @max(absmax, @abs(mu[d]));
    }
    const h = putHeader(out, bf16_round.bits(absmax), cfg.dim);
    const levels: f32 = @floatFromInt((@as(u32, 1) << cfg.mean_bits) - 1);
    const stored = bf16_round.value(h.scale);
    for (0..cfg.dim) |d| {
        const u: u8 = if (stored == 0) @intCast((@as(u32, 1) << cfg.mean_bits) / 2) else @intFromFloat(@round((mu[d] / stored + 1) * 0.5 * levels));
        out[2 + d] = u;
        mu[d] = stored * (@as(f32, @floatFromInt(u)) * 2 / levels - 1);
    }
    return 2 + @as(usize, cfg.dim) * cfg.mean_bits / 8;
}

/// The stored means of a sealed record into `mu`; returns the offset where the per-token records start.
fn readMeans(cfg: Config, rec: []const u8, mu: []f32) usize {
    const stored = bf16_round.value(std.mem.readInt(u16, rec[0..2], .little));
    const levels: f32 = @floatFromInt((@as(u32, 1) << cfg.mean_bits) - 1);
    for (0..cfg.dim) |d| mu[d] = stored * (@as(f32, @floatFromInt(rec[2 + d])) * 2 / levels - 1);
    return 2 + @as(usize, cfg.dim) * cfg.mean_bits / 8;
}

/// Per-channel means of `rows` ([b][dim] bf16), then the sealed record into `out` ([block][dim] coded).
pub fn sealBlock(cfg: Config, rows: []const u16, out: []u8) usize {
    std.debug.assert(rows.len == cfg.block * cfg.dim);
    std.debug.assert(out.len >= blockBytes(cfg));
    var mu: [4096]f32 = undefined;
    std.debug.assert(cfg.dim <= mu.len);
    var at = writeMeans(cfg, rows, &mu, out);
    for (0..cfg.block) |t| {
        var rmax: f32 = 0;
        for (0..cfg.dim) |d| rmax = @max(rmax, @abs(bf16_round.value(rows[t * cfg.dim + d]) - mu[d]));
        const sh = putHeader(out[at..], bf16_round.bits(rmax), 0);
        const s = bf16_round.value(sh.scale);
        const half = @as(usize, cfg.dim) / 2;
        for (0..half) |d| {
            const lo = nib(rows[t * cfg.dim + 2 * d], mu[2 * d], s);
            const hi = nib(rows[t * cfg.dim + 2 * d + 1], mu[2 * d + 1], s);
            out[at + 2 + d] = @as(u8, hi) << 4 | @as(u8, lo);
        }
        if (cfg.dim % 2 == 1) out[at + 2 + half] = nib(rows[t * cfg.dim + cfg.dim - 1], mu[cfg.dim - 1], s);
        at += 2 + codesBytes(cfg);
    }
    return at;
}

fn nib(row: u16, mu: f32, s: f32) u8 {
    if (s == 0) return 8;
    const q: i8 = @intFromFloat(@round((bf16_round.value(row) - mu) / s * 7));
    return @bitCast(std.math.clamp(q, -7, 7) & 0xf);
}

/// Inverse of `sealBlock`: the coded record back to [block][dim] bf16 rows.
pub fn unsealBlock(cfg: Config, rec: []const u8, out_rows: []u16) void {
    std.debug.assert(rec.len >= blockBytes(cfg));
    std.debug.assert(out_rows.len == cfg.block * cfg.dim);
    var mu: [4096]f32 = undefined;
    std.debug.assert(cfg.dim <= mu.len);
    var at = readMeans(cfg, rec, &mu);
    var t: usize = 0;
    while (t < cfg.block) : (t += 1) {
        const s = bf16_round.value(std.mem.readInt(u16, rec[at..][0..2], .little));
        const half = @as(usize, cfg.dim) / 2;
        for (0..half) |d| {
            const byte = rec[at + 2 + d];
            for (0..2) |k| {
                const raw: i8 = @intCast(if (k == 0) byte & 0xf else byte >> 4);
                const q: i8 = if (raw >= 8) raw - 16 else raw;
                out_rows[t * cfg.dim + 2 * d + k] = bf16_round.bits(bf16_round.round32(@as(f32, @floatFromInt(q)) / 7 * s + mu[2 * d + k]));
            }
        }
        if (cfg.dim % 2 == 1) {
            const raw: i8 = @intCast(rec[at + 2 + half]);
            const q: i8 = if (raw >= 8) raw - 16 else raw;
            out_rows[t * cfg.dim + cfg.dim - 1] = bf16_round.bits(bf16_round.round32(@as(f32, @floatFromInt(q)) / 7 * s + mu[cfg.dim - 1]));
        }
        at += 2 + codesBytes(cfg);
    }
}

/// A trellis fit: a reconstruction table for `window`-bit windows of `bits`-bit codes on a unit-variance Gaussian.
pub const Trellis = struct {
    cfg: Config,
    window: u5,
    table: []f32,
    dp: [2][]f32,
    back: []u16,
    best: []u16,

    pub fn init(allocator: std.mem.Allocator, cfg: Config, window: u5, seed: u64) !Trellis {
        std.debug.assert(window >= 2 * cfg.bits and window <= 12);
        const n = @as(usize, 1) << @intCast(window);
        const states = @as(usize, 1) << @intCast(window - cfg.bits);
        const table = try allocator.alloc(f32, n);
        errdefer allocator.free(table);
        const dp0 = try allocator.alloc(f32, states);
        errdefer allocator.free(dp0);
        const dp1 = try allocator.alloc(f32, states);
        errdefer allocator.free(dp1);
        const back = try allocator.alloc(u16, cfg.dim * states);
        errdefer allocator.free(back);
        const best = try allocator.alloc(u16, cfg.dim * states);
        errdefer allocator.free(best);
        var self = Trellis{ .cfg = cfg, .window = window, .table = table, .dp = .{ dp0, dp1 }, .back = back, .best = best };
        self.fit(seed);
        return self;
    }

    pub fn deinit(self: *const Trellis, allocator: std.mem.Allocator) void {
        allocator.free(self.table);
        allocator.free(self.dp[0]);
        allocator.free(self.dp[1]);
        allocator.free(self.back);
        allocator.free(self.best);
    }

    /// Quantile init on a fixed Gaussian sample, then fixed-pass Lloyd refits; both are deterministic in `seed`.
    fn fit(self: *Trellis, seed: u64) void {
        const n = self.table.len;
        const nlev = @as(usize, 1) << @intCast(self.cfg.bits);
        const states = self.dp[0].len;
        var raw: [4096]f32 = undefined;
        var sorted: [4096]f32 = undefined;
        var rng = std.Random.DefaultPrng.init(seed);
        for (&raw) |*s| s.* = rng.random().floatNorm(f32);
        @memcpy(&sorted, &raw);
        std.mem.sort(f32, &sorted, {}, std.sort.asc(f32));
        var levels: [256]f32 = undefined;
        for (0..nlev) |i| levels[i] = sorted[(i + 1) * sorted.len / nlev - 1];
        var iters: u32 = 0;
        while (iters < 30) : (iters += 1) {
            var sum: [256]f64 = @splat(0);
            var cnt: [256]u32 = @splat(0);
            var li: usize = 0;
            for (sorted) |x| {
                while (li + 1 < nlev and x >= (levels[li] + levels[li + 1]) / 2) li += 1;
                sum[li] += x;
                cnt[li] += 1;
            }
            for (0..nlev) |i| {
                if (cnt[i] > 0) levels[i] = @floatCast(sum[i] / @as(f64, cnt[i]));
            }
            std.mem.sort(f32, levels[0..nlev], {}, std.sort.asc(f32));
        }
        for (0..n) |w| self.table[w] = levels[((w >> @intCast(self.window - self.cfg.bits)) + (w & (states - 1))) % nlev];
        var sum: [4096]f32 = undefined;
        var cnt: [4096]u32 = undefined;
        const fit_len: usize = 512;
        const chunk = @min(self.cfg.dim, fit_len);
        const lam: f32 = 0.3;
        var pass: u32 = 0;
        while (pass < 25) : (pass += 1) {
            @memset(sum[0..n], 0);
            @memset(cnt[0..n], 0);
            var at: usize = 0;
            while (at + chunk <= fit_len) : (at += chunk) self.fitSeq(raw[at..][0..chunk], sum[0..n], cnt[0..n]);
            var energy: f64 = 0;
            for (0..n) |w| {
                if (cnt[w] > 0) self.table[w] = (1 - lam) * self.table[w] + lam * sum[w] / @as(f32, @floatFromInt(cnt[w]));
                energy += @as(f64, self.table[w]) * self.table[w];
            }
            const rms: f32 = @floatCast(@sqrt(energy / @as(f64, @floatFromInt(n))));
            if (rms > 0) {
                for (0..n) |w| self.table[w] /= rms;
            }
        }
    }

    /// One fit sequence from state 0, free end: the winning path's samples accumulate against their windows.
    fn fitSeq(self: *const Trellis, z: []const f32, sum: []f32, cnt: []u32) void {
        const b: u5 = self.cfg.bits;
        const states = self.dp[0].len;
        const cur = self.dpRun(z, 0);
        var best = std.math.inf(f32);
        var arg: usize = 0;
        for (0..states) |s| {
            if (self.dp[cur][s] < best) {
                best = self.dp[cur][s];
                arg = s;
            }
        }
        const mask_b: usize = (@as(usize, 1) << @intCast(b)) - 1;
        var s = arg;
        var d = z.len;
        while (d > 0) {
            d -= 1;
            const s_prev = self.back[d * states + s];
            const v: usize = (s >> @intCast(self.window - 2 * b)) & mask_b;
            const w = s_prev | (v << @intCast(self.window - b));
            sum[w] += z[d];
            cnt[w] += 1;
            s = s_prev;
        }
    }

    /// One Viterbi pass from `s0`: per-step winning branches into `self.back`, end costs into `self.dp[cur]`.
    fn dpRun(self: *const Trellis, z: []const f32, s0: usize) usize {
        const b: u5 = self.cfg.bits;
        const L = self.window;
        const states = self.dp[0].len;
        const mask_b: usize = (@as(usize, 1) << @intCast(b)) - 1;
        @memset(self.dp[0], std.math.inf(f32));
        @memset(self.dp[1], std.math.inf(f32));
        self.dp[0][s0] = 0;
        var cur: usize = 0;
        for (z, 0..) |zd, d| {
            const nxt = 1 - cur;
            @memset(self.dp[nxt], std.math.inf(f32));
            for (0..states) |s| {
                const c0 = self.dp[cur][s];
                if (c0 == std.math.inf(f32)) continue;
                for (0..@as(usize, 1) << @intCast(b)) |v| {
                    const w = s | (v << @intCast(L - b));
                    const ns = (s >> @intCast(b)) | ((v & mask_b) << @intCast(L - 2 * b));
                    const e = zd - self.table[w];
                    const c = c0 + e * e;
                    if (c < self.dp[nxt][ns]) {
                        self.dp[nxt][ns] = c;
                        self.back[d * states + ns] = @intCast(s);
                    }
                }
            }
            cur = nxt;
        }
        return cur;
    }

    /// Exact tail-biting search: one Viterbi pass per start state with the end state matched; packs the winning stream.
    fn encodeRow(self: *const Trellis, z: []const f32, codes: []u8) void {
        const cfg = self.cfg;
        const b: u5 = cfg.bits;
        const L = self.window;
        const states = self.dp[0].len;
        const tb = z.len * cfg.bits;
        var best = std.math.inf(f32);
        var best_s0: usize = 0;
        var cur: usize = 0;
        for (0..states) |s0| {
            cur = self.dpRun(z, s0);
            if (self.dp[cur][s0] < best) {
                best = self.dp[cur][s0];
                best_s0 = s0;
                @memcpy(self.best[0 .. z.len * states], self.back[0 .. z.len * states]);
            }
        }
        var v: [4096]u8 = undefined;
        std.debug.assert(z.len <= v.len);
        const mask_b: usize = (@as(usize, 1) << @intCast(b)) - 1;
        var s = best_s0;
        var d = z.len;
        while (d > 0) {
            d -= 1;
            const s_prev = self.best[d * states + s];
            v[d] = @intCast((s >> @intCast(L - 2 * b)) & mask_b);
            s = s_prev;
        }
        @memset(codes, 0);
        for (0..z.len) |td| {
            for (0..@as(usize, b)) |j| {
                if ((v[td] >> @intCast(j)) & 1 == 0) continue;
                const p = (td * @as(usize, b) + L - b + j) % tb;
                codes[p >> 3] |= @as(u8, 1) << @intCast(p & 7);
            }
        }
    }

    /// Phase 1's mean record, then each residual row coded through the trellis: a bf16 scale and packed window codes.
    pub fn sealBlockTrellis(self: *const Trellis, rows: []const u16, out: []u8) usize {
        const cfg = self.cfg;
        std.debug.assert(rows.len == cfg.block * cfg.dim);
        std.debug.assert(out.len >= blockBytes(cfg));
        var mu: [4096]f32 = undefined;
        var e: [4096]f32 = undefined;
        std.debug.assert(cfg.dim <= mu.len and cfg.dim <= e.len);
        var at = writeMeans(cfg, rows, &mu, out);
        const cb = codesBytes(cfg);
        for (0..cfg.block) |t| {
            var m2: f32 = 0;
            for (0..cfg.dim) |d| {
                e[d] = bf16_round.value(rows[t * cfg.dim + d]) - mu[d];
                m2 += e[d] * e[d];
            }
            const rho = @sqrt(m2 / @as(f32, @floatFromInt(cfg.dim)));
            const sh = putHeader(out[at..], bf16_round.bits(rho), 0);
            const s = bf16_round.value(sh.scale);
            if (s == 0) {
                @memset(out[at + 2 ..][0..cb], 0);
            } else {
                for (0..cfg.dim) |d| e[d] /= s;
                self.encodeRow(e[0..cfg.dim], out[at + 2 ..][0..cb]);
            }
            at += 2 + cb;
        }
        return at;
    }

    /// Inverse of `sealBlockTrellis`: the coded record back to [block][dim] bf16 rows.
    pub fn unsealBlockTrellis(self: *const Trellis, rec: []const u8, out_rows: []u16) void {
        const cfg = self.cfg;
        const b: u5 = cfg.bits;
        std.debug.assert(rec.len >= blockBytes(cfg));
        std.debug.assert(out_rows.len == cfg.block * cfg.dim);
        var mu: [4096]f32 = undefined;
        std.debug.assert(cfg.dim <= mu.len);
        var at = readMeans(cfg, rec, &mu);
        const cb = codesBytes(cfg);
        const tb = @as(usize, cfg.dim) * cfg.bits;
        for (0..cfg.block) |t| {
            const s = bf16_round.value(std.mem.readInt(u16, rec[at..][0..2], .little));
            for (0..cfg.dim) |d| {
                var w: usize = 0;
                for (0..@as(usize, self.window)) |j| {
                    const p = (d * @as(usize, b) + j) % tb;
                    w += @as(usize, (rec[at + 2 + (p >> 3)] >> @intCast(p & 7)) & 1) << @intCast(j);
                }
                out_rows[t * cfg.dim + d] = bf16_round.bits(bf16_round.round32(s * self.table[w] + mu[d]));
            }
            at += 2 + cb;
        }
    }
};
/// Frobenius reconstruction error of `got` against `want`, both [n] bf16.
pub fn froErr(want: []const u16, got: []const u16) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (want, got) |w, g| {
        const d = @as(f64, bf16_round.value(w)) - bf16_round.value(g);
        num += d * d;
        const a: f64 = bf16_round.value(w);
        den += a * a;
    }
    return if (den == 0) num else @sqrt(num / den);
}

test "seal: offset-heavy block reconstructs far under plain per-token coding" {
    const cfg: Config = .{ .dim = 64, .block = 16 };
    var rng = std.Random.DefaultPrng.init(0x5ea1);
    const r = rng.random();
    var offset: [64]f32 = undefined;
    for (&offset) |*o| o.* = r.floatNorm(f32) * 1.5;
    var rows: [16 * 64]u16 = undefined;
    for (0..16) |t| for (0..64) |d| {
        rows[t * 64 + d] = bf16_round.bits(offset[d] + r.floatNorm(f32) * 0.02);
    };
    var rec: [16 * 64]u8 = undefined;
    const n = sealBlock(cfg, &rows, &rec);
    try std.testing.expectEqual(blockBytes(cfg), n);
    var back: [16 * 64]u16 = undefined;
    unsealBlock(cfg, rec[0..n], &back);
    const sealed_err = froErr(&rows, &back);
    var plain: [16 * 64]u16 = undefined;
    for (0..16) |t| {
        var amax: f32 = 0;
        for (0..64) |d| amax = @max(amax, @abs(bf16_round.value(rows[t * 64 + d])));
        for (0..64) |d| {
            const q: i8 = @intFromFloat(@round(bf16_round.value(rows[t * 64 + d]) / amax * 7));
            plain[t * 64 + d] = bf16_round.bits(bf16_round.round32(@as(f32, @floatFromInt(std.math.clamp(q, -7, 7))) / 7 * amax));
        }
    }
    const plain_err = froErr(&rows, &plain);
    try std.testing.expect(sealed_err < plain_err * 0.1);
    try std.testing.expect(sealed_err < 0.02);
}

test "seal: deterministic bytes and zero blocks" {
    const cfg: Config = .{ .dim = 32, .block = 8 };
    var rows: [8 * 32]u16 = undefined;
    @memset(&rows, bf16_round.bits(0.25));
    var a: [8 * 32]u8 = undefined;
    var b: [8 * 32]u8 = undefined;
    _ = sealBlock(cfg, &rows, &a);
    _ = sealBlock(cfg, &rows, &b);
    try std.testing.expectEqualSlices(u8, a[0..blockBytes(cfg)], b[0..blockBytes(cfg)]);
    var back: [8 * 32]u16 = undefined;
    unsealBlock(cfg, &a, &back);
    try std.testing.expect(froErr(&rows, &back) < 0.05);
}

test "plan: sink, sealed blocks, open tail and window" {
    const cfg: Config = .{ .dim = 128 };
    try std.testing.expectEqual(Plan{ .sink = 4, .sealed = 0, .open = 0, .window = 24 }, plan(cfg, 28));
    try std.testing.expectEqual(Plan{ .sink = 4, .sealed = 0, .open = 0, .window = 32 }, plan(cfg, 36));
    try std.testing.expectEqual(Plan{ .sink = 4, .sealed = 64, .open = 0, .window = 32 }, plan(cfg, 100));
    try std.testing.expectEqual(Plan{ .sink = 4, .sealed = 64, .open = 5, .window = 32 }, plan(cfg, 105));
}
fn gaussRows(comptime n: usize, seed: u64, rows: *[n]u16) void {
    var rng = std.Random.DefaultPrng.init(seed);
    for (rows) |*x| x.* = bf16_round.bits(rng.random().floatNorm(f32));
}

test "trellis: gaussian rows beat the scalar path" {
    const cfg: Config = .{ .dim = 64, .block = 8 };
    const alloc = std.testing.allocator;
    const tr = try Trellis.init(alloc, cfg, 10, 0x5ea1);
    defer tr.deinit(alloc);
    var rows: [8 * 64]u16 = undefined;
    gaussRows(8 * 64, 0xc0ffee, &rows);
    var rec: [8 * 64]u8 = undefined;
    const n = tr.sealBlockTrellis(&rows, &rec);
    try std.testing.expectEqual(blockBytes(cfg), n);
    var back: [8 * 64]u16 = undefined;
    tr.unsealBlockTrellis(rec[0..n], &back);
    var num: f64 = 0;
    for (rows, back) |w, g| {
        const d = @as(f64, bf16_round.value(w)) - bf16_round.value(g);
        num += d * d;
    }
    const eff = -0.5 * @log2(num / rows.len);
    var rec2: [8 * 64]u8 = undefined;
    _ = sealBlock(cfg, &rows, &rec2);
    var back2: [8 * 64]u16 = undefined;
    unsealBlock(cfg, &rec2, &back2);
    const tre_err = froErr(&rows, &back);
    const sc_err = froErr(&rows, &back2);
    std.debug.print("trellis b=4: fro {d:.4} vs scalar {d:.4}, {d:.2} effective bits\n", .{ tre_err, sc_err, eff });
    try std.testing.expect(sc_err > 0.01 and sc_err < 0.1);
    try std.testing.expect(tre_err < 0.8 * sc_err);
}

test "trellis: offset-heavy blocks keep the mean record's gain" {
    const cfg: Config = .{ .dim = 64, .block = 8 };
    const alloc = std.testing.allocator;
    const tr = try Trellis.init(alloc, cfg, 10, 0x5ea1);
    defer tr.deinit(alloc);
    var rng = std.Random.DefaultPrng.init(0x5ea1);
    const r = rng.random();
    var offset: [64]f32 = undefined;
    for (&offset) |*o| o.* = r.floatNorm(f32) * 1.5;
    var rows: [8 * 64]u16 = undefined;
    for (0..8) |t| for (0..64) |d| {
        rows[t * 64 + d] = bf16_round.bits(offset[d] + r.floatNorm(f32) * 0.02);
    };
    var rec: [8 * 64]u8 = undefined;
    _ = tr.sealBlockTrellis(&rows, &rec);
    var back: [8 * 64]u16 = undefined;
    tr.unsealBlockTrellis(&rec, &back);
    var rec2: [8 * 64]u8 = undefined;
    _ = sealBlock(cfg, &rows, &rec2);
    var back2: [8 * 64]u16 = undefined;
    unsealBlock(cfg, &rec2, &back2);
    const tre_err = froErr(&rows, &back);
    const sc_err = froErr(&rows, &back2);
    std.debug.print("trellis b=4 offset-heavy: fro {d:.5} vs scalar {d:.5}\n", .{ tre_err, sc_err });
    try std.testing.expect(tre_err < sc_err);
    try std.testing.expect(tre_err < 0.01);
}

test "trellis: deterministic tables and bytes" {
    const cfg: Config = .{ .dim = 32, .block = 4 };
    const alloc = std.testing.allocator;
    const a = try Trellis.init(alloc, cfg, 10, 0xabcd);
    defer a.deinit(alloc);
    const b = try Trellis.init(alloc, cfg, 10, 0xabcd);
    defer b.deinit(alloc);
    const c = try Trellis.init(alloc, cfg, 10, 0xdbba);
    defer c.deinit(alloc);
    try std.testing.expectEqualSlices(f32, a.table, b.table);
    try std.testing.expect(!std.mem.eql(f32, a.table, c.table));
    var rows: [4 * 32]u16 = undefined;
    gaussRows(4 * 32, 7, &rows);
    var r1: [4 * 32]u8 = undefined;
    var r2: [4 * 32]u8 = undefined;
    try std.testing.expectEqual(blockBytes(cfg), a.sealBlockTrellis(&rows, &r1));
    _ = b.sealBlockTrellis(&rows, &r2);
    try std.testing.expectEqualSlices(u8, r1[0..blockBytes(cfg)], r2[0..blockBytes(cfg)]);
}

test "trellis: corrupted codes must hurt" {
    const cfg: Config = .{ .dim = 64, .block = 4 };
    const alloc = std.testing.allocator;
    const tr = try Trellis.init(alloc, cfg, 10, 0x5ea1);
    defer tr.deinit(alloc);
    var rows: [4 * 64]u16 = undefined;
    gaussRows(4 * 64, 99, &rows);
    var rec: [4 * 64]u8 = undefined;
    _ = tr.sealBlockTrellis(&rows, &rec);
    var back: [4 * 64]u16 = undefined;
    tr.unsealBlockTrellis(&rec, &back);
    const clean = froErr(&rows, &back);
    var bad: [4 * 64]u8 = undefined;
    @memcpy(&bad, &rec);
    const cb = codesBytes(cfg);
    const off = 2 + cfg.dim * cfg.mean_bits / 8 + (2 + cb) + 2;
    for (0..cb) |i| bad[off + i] ^= 0xff;
    var back2: [4 * 64]u16 = undefined;
    tr.unsealBlockTrellis(&bad, &back2);
    const hurt = froErr(&rows, &back2);
    try std.testing.expect(clean < 0.12);
    try std.testing.expect(hurt > clean * 1.5);
}

test "trellis: two-bit payloads" {
    const alloc = std.testing.allocator;
    const cfg2: Config = .{ .dim = 32, .block = 4, .bits = 2 };
    const cfg4: Config = .{ .dim = 32, .block = 4, .bits = 4 };
    const t2 = try Trellis.init(alloc, cfg2, 8, 0x5ea1);
    defer t2.deinit(alloc);
    const t4 = try Trellis.init(alloc, cfg4, 8, 0x5ea1);
    defer t4.deinit(alloc);
    var rows: [4 * 32]u16 = undefined;
    gaussRows(4 * 32, 1234, &rows);
    var rec2: [4 * 32]u8 = undefined;
    var rec4: [4 * 32]u8 = undefined;
    try std.testing.expectEqual(blockBytes(cfg2), t2.sealBlockTrellis(&rows, &rec2));
    _ = t4.sealBlockTrellis(&rows, &rec4);
    try std.testing.expect(blockBytes(cfg2) < blockBytes(cfg4));
    var back2: [4 * 32]u16 = undefined;
    var back4: [4 * 32]u16 = undefined;
    t2.unsealBlockTrellis(&rec2, &back2);
    t4.unsealBlockTrellis(&rec4, &back4);
    const e2 = froErr(&rows, &back2);
    const e4 = froErr(&rows, &back4);
    std.debug.print("trellis b=2 vs b=4: fro {d:.4} vs {d:.4}\n", .{ e2, e4 });
    try std.testing.expect(e2 > e4);
    try std.testing.expect(e2 < 0.45);
}
