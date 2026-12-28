//! Qwen4 MoE MLX affine-4 text weights. Admission reads headers, not tensor payloads.
const std = @import("std");
const core = @import("core");
const st = core.safetensors;
const Checkpoint = core.checkpoint.Checkpoint;
const cfg = @import("config.zig");
const weights = @import("weights.zig");
const ngram = @import("hybrid_ngram");
const parts = std.meta.fieldNames(Matrix);
const down = ".input_mix_weight_down";
const inject = ".block_inject_weight";

/// Translate the common graph's logical projections to the exporter's physical tensors.
pub fn walk(c: *const cfg.Config, sink: anytype, p: *cfg.Problem) !void {
    const Adapter = struct {
        target: @TypeOf(sink),
        streams: usize,
        pub fn take(self: *@This(), name: []const u8, logical: weights.Want) !void {
            var w = logical;
            switch (w.role) {
                .integer_vector, .bf16_table => return, // MLX derives offsets and stores each head separately.
                .conv => std.mem.swap(usize, &w.shape.dims[1], &w.shape.dims[2]),
                .matrix => {
                    if (std.mem.endsWith(u8, name, inject)) return;
                    if (std.mem.endsWith(u8, name, ".mlp.gate")) w.recipe = .{};
                    if (std.mem.startsWith(u8, name, "model.layers.") and std.mem.endsWith(u8, name, down))
                        w.shape.dims[0] = try std.math.add(usize, w.shape.dims[0], self.streams);
                },
                else => {},
            }
            try self.target.take(name, w);
        }
    };
    var adapter: Adapter = .{ .target = sink, .streams = c.streams };
    try weights.walkPacked(c, .causal, .bf16, &adapter, p);
    var buf: [256]u8 = undefined;
    var prime: u64 = c.ngram_vocab -| 1;
    for (0..c.layers) |layer| {
        for (@import("safetensors_moe.zig").projections, 0..) |part, j| {
            const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.switch_mlp.{s}", .{ layer, part });
            const n = if (j == 2) c.hidden else c.intermediate;
            const k = if (j == 2) c.intermediate else c.hidden;
            try sink.take(name, .{ .role = .matrix, .shape = .{ .rank = 3, .dims = .{ c.experts, n, k } }, .recipe = c.quant.default });
        }
        if (!c.ple[layer]) continue;
        const heads = (c.ngram - 1) * c.ngram_heads;
        for (0..heads) |head| {
            const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.ple.ple_embedding.ngram_embedding.{d}", .{ layer, head });
            prime = try ngram.nextPrime(prime);
            const rows = std.math.cast(usize, prime) orelse return p.reject(name);
            try sink.take(name, .{ .role = .embedding, .shape = .{ .rank = 2, .dims = .{ rows, c.ple_dim / heads, 1 } }, .recipe = c.quant.default });
        }
    }
}

const Admission = struct {
    remaining: st.Header = .empty,
    p: *cfg.Problem,

    pub fn take(self: *Admission, name: []const u8, w: weights.Want) !void {
        var buf: [320]u8 = undefined;
        if (w.recipe.format == .bf16) {
            try weights.headers(name, w, self.remaining, self.p);
            const key = if (w.role == .matrix) try std.fmt.bufPrint(&buf, "{s}.weight", .{name}) else name;
            _ = self.remaining.swapRemove(key);
            return;
        }
        var shape = w.shape;
        const last = shape.rank - 1;
        const k = shape.dims[last];
        if (k == 0 or k % 64 != 0) return self.p.reject(name);
        for (parts, 0..) |part, i| {
            const key = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ name, part });
            const e = (self.remaining.fetchSwapRemove(key) orelse return self.p.reject(key)).value;
            const dtype: st.DType = if (i == 0) .u32 else .bf16;
            shape.dims[last] = if (i == 0) k / 8 else k / 64;
            const dims = shape.dims[0..shape.rank];
            if (e.dtype != dtype or e.rank != shape.rank or !std.mem.eql(usize, dims, e.shape[0..e.rank])) return self.p.reject(key);
            var bytes = dtype.size();
            for (dims) |dim| bytes = std.math.mul(usize, bytes, dim) catch return self.p.reject(key);
            if (bytes == 0 or e.end -| e.begin != bytes) return self.p.reject(key);
        }
    }
};

pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, lazy: bool, p: *cfg.Problem) !Loader {
    if (c.experts == 0 or c.quant.mode != .mlx or c.quant.default.format != .mlx4 or c.quant.default.group != 64)
        return p.reject("quantization");
    // This export uses a uniform recipe, with the router alone stored in BF16.
    try c.quant.validateUsed(.empty, p);
    var ck = if (lazy) try Checkpoint.openModelLazy(a, io, dir) else try Checkpoint.openModel(a, io, dir);
    errdefer ck.close();
    var admission: Admission = .{ .p = p };
    defer admission.remaining.deinit(a);
    for (ck.files.items) |file| {
        var it = file.names.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            const slot = try admission.remaining.getOrPut(a, name);
            if (slot.found_existing) return p.reject(name);
            slot.value_ptr.* = entry.value_ptr.*;
        }
    }
    try walk(c, &admission, p);
    for (admission.remaining.keys()) |name| {
        if (c.vision and std.mem.startsWith(u8, name, "model.vision_tower.")) continue;
        if (c.mtp_layers > 0 and std.mem.startsWith(u8, name, "mtp.")) continue;
        return p.reject(name);
    }
    return .{ .checkpoint = ck, .lowrank = c.lowrank, .heads = (c.ngram -| 1) * c.ngram_heads };
}

pub const Matrix = struct { weight: st.Tensor, scales: st.Tensor, biases: st.Tensor };

pub const Loader = struct {
    checkpoint: Checkpoint,
    lowrank: usize,
    heads: usize,

    pub fn close(self: *Loader) void {
        self.checkpoint.close();
        self.* = undefined;
    }

    /// Borrow packed storage, including the leading expert axis. HC injection occupies the last rows of down.
    pub fn matrix(self: *Loader, name: []const u8) !Matrix {
        var stem_buf: [256]u8 = undefined;
        const layer = std.mem.startsWith(u8, name, "model.layers.");
        const injection = layer and std.mem.endsWith(u8, name, inject);
        const stem = if (injection) try std.fmt.bufPrint(&stem_buf, "{s}" ++ down, .{name[0 .. name.len - inject.len]}) else name;
        var buf: [320]u8 = undefined;
        var out: Matrix = undefined;
        if (std.mem.startsWith(u8, stem, "model.vision_tower.") or std.mem.startsWith(u8, stem, "mtp."))
            return error.MissingTensor;
        inline for (parts, 0..) |part, i| {
            const key = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ stem, part });
            var t = try self.checkpoint.get(key);
            if (i == 0 and t.dtype != .u32) return error.Qwen4LookupShape;
            if (layer and std.mem.endsWith(u8, stem, down)) {
                if (t.rank != 2 or t.shape[0] <= self.lowrank) return error.Qwen4LookupShape;
                const split = t.bytes.len / t.shape[0] * self.lowrank;
                t.bytes = if (injection) t.bytes[split..] else t.bytes[0..split];
                t.shape[0] = if (injection) t.shape[0] - self.lowrank else self.lowrank;
            }
            @field(out, part) = t;
        }
        return out;
    }

    fn entry(self: *const Loader, key: []const u8) !st.Entry {
        for (self.checkpoint.files.items) |file| if (file.names.get(key)) |e| return e;
        return error.MissingTensor;
    }

    /// Read just one row, without mapping an entire n-gram head on a lazy checkpoint.
    pub fn lookup(self: *const Loader, table: []const u8, id: usize, out: []u16) !void {
        var stem_buf: [256]u8 = undefined;
        var buf: [320]u8 = undefined;
        var stem = table;
        var row = id;
        if (std.mem.startsWith(u8, table, "model.layers.") and std.mem.endsWith(u8, table, ".ngram_embedding")) {
            for (0..self.heads) |head| {
                stem = try std.fmt.bufPrint(&stem_buf, "{s}.{d}", .{ table, head });
                const e = try self.entry(try std.fmt.bufPrint(&buf, "{s}.weight", .{stem}));
                if (row < e.shape[0]) break;
                row -= e.shape[0];
            } else return error.TokenOutOfRange;
        } else if (!std.mem.eql(u8, table, "model.embed_tokens")) return error.Qwen4LookupShape;
        if (out.len == 0 or out.len % 64 != 0) return error.Qwen4LookupShape;
        const size = try std.math.mul(usize, out.len / 64, 36);
        var scratch: [2048]u8 = undefined;
        const bytes = if (size <= scratch.len) scratch[0..size] else try self.checkpoint.gpa.alloc(u8, size);
        defer if (size > scratch.len) self.checkpoint.gpa.free(bytes);
        const codes = bytes[0 .. out.len / 2];
        const scales = bytes[codes.len..][0 .. out.len / 32];
        const biases = bytes[codes.len + scales.len ..];
        for (parts, [_][]u8{ codes, scales, biases }, 0..) |part, dest, i| {
            const key = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ stem, part });
            const e = try self.entry(key);
            const dtype: st.DType = if (i == 0) .u32 else .bf16;
            if (e.rank != 2 or e.dtype != dtype or e.shape[1] != dest.len / dtype.size()) return error.Qwen4LookupShape;
            if (row >= e.shape[0]) return error.TokenOutOfRange;
            try self.checkpoint.readAt(key, try std.math.mul(usize, row, dest.len), dest);
        }
        for (out, 0..) |*value, i| {
            const shift: u3 = if (i % 2 == 0) 0 else 4;
            const q: u4 = @truncate(codes[i / 2] >> shift);
            const scale = core.quant.convert.load(.bf16, scales, i / 64);
            const bias = core.quant.convert.load(.bf16, biases, i / 64);
            value.* = core.quant.convert.bf16(@mulAdd(f32, @floatFromInt(q), scale, bias));
        }
    }
};
