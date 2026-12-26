//! The single-device Vulkan owner for the shared Qwen4 Ultra forward graph.
const std = @import("std");
const vk = @import("vulkan");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const Projector = @import("vulkan_project.zig").Projector;
const HC = @import("vulkan_hc.zig");
const PLE = @import("vulkan_ple.zig");
const GDN = @import("vulkan_gdn.zig");
const QSA = @import("vulkan_qsa.zig");
const affine = @import("vulkan_affine4.zig");
const affine_moe = @import("vulkan_affine4_moe.zig");
const Reader = @import("reader.zig").Reader;
const Packed = @import("vulkan_experts.zig");
const B = @import("vulkan_storage.zig").Backend;
const Model = @import("model.zig").Model(B);
const Scratch = @import("arena.zig").Arena(B);
const Tensor = Scratch.Tensor;
const State = @import("state.zig").State(B);

pub const Images = struct {
    dense: []align(4) const u8,
    affine4: []align(4) const u8,
    hc: HC.Shaders,
    ple: PLE.Shaders,
    gdn: GDN.Shaders,
    qsa: QSA.Shaders,
    experts: Packed.Shaders,
    greedy: vk.greedy.Shaders,
};

pub const Gpu = struct {
    pub const Storage = B;
    pub const kind: admission.Backend = .vulkan;
    pub const Engine = @import("engine.zig").Engine(Gpu);

    verifier_plan: @import("verifier_plan.zig").Plan = .{},
    storage: *B,
    images: Images,
    dense: Projector,
    hc: HC.Kernels,
    ple_kernels: PLE.Kernels,
    gdn: GDN.Kernels,
    qsa: QSA.Kernels,
    greedy: vk.Greedy,
    experts: ?Packed.Experts = null,
    affine_pipe: ?vk.dispatch.Pipeline = null,
    affine_experts: ?affine_moe.Experts = null,
    c: *const cfg.Config,

    pub const Loader = struct {
        images: Images,

        pub fn load(l: Loader, _: std.mem.Allocator, b: *B, c: *const cfg.Config, p: *cfg.Problem) !Gpu {
            _ = try admission.check(c, .vulkan, p);
            var dense = try vk.qwen4_dense.Projection.init(b.dev, l.images.dense);
            errdefer dense.deinit();
            var hc = try HC.Kernels.init(b, .{ .hidden = c.hidden, .streams = c.streams }, true, l.images.hc);
            errdefer hc.deinitDrained();
            var ple_kernels = try PLE.Kernels.init(b, c, l.images.ple);
            errdefer ple_kernels.deinitDrained();
            var gdn = try GDN.Kernels.init(b, c, l.images.gdn, GDN.device_bytes);
            errdefer gdn.deinitDrained();
            var qsa = try QSA.Kernels.init(b, c, p, true, l.images.qsa);
            errdefer qsa.deinitDrained();
            var affine_pipe = if (c.mlxAffine4()) try affine.init(b, l.images.affine4) else null;
            errdefer if (affine_pipe) |*pipe| pipe.deinit();
            const greedy = try vk.Greedy.init(b.dev, l.images.greedy, c.vocab);
            return .{
                .storage = b,
                .c = c,
                .affine_pipe = affine_pipe,
                .images = l.images,
                .dense = .{ .storage = b, .kernels = dense },
                .hc = hc,
                .ple_kernels = ple_kernels,
                .gdn = gdn,
                .qsa = qsa,
                .greedy = greedy,
            };
        }
    };

    pub fn usesTfp6(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
        const first = std.fs.path.join(a, &.{ dir, "moe_L00.tffp6" }) catch return false;
        defer a.free(first);
        std.Io.Dir.cwd().access(io, first, .{}) catch return false;
        return true;
    }

    pub fn usesSafetensorsMoe(_: *const Reader, c: *const cfg.Config) bool {
        return c.mlxAffine4();
    }

    pub fn safetensorsMoeBytes(_: *Reader, c: *const cfg.Config, rows: usize, _: *cfg.Problem) !usize {
        return affine_moe.weightBytes(c, rows);
    }

    pub fn loadSafetensorsMoe(g: *Gpu, a: std.mem.Allocator, r: *Reader, rows: usize, _: bool, p: *cfg.Problem) !void {
        if (g.affine_experts != null or g.affine_pipe == null) return error.Qwen4RoutedLayer;
        g.affine_experts = try affine_moe.Experts.init(a, g.storage, r, g.c, rows, g.images.experts, p);
    }

    pub fn tfp6Bytes(_: anytype, a: std.mem.Allocator, io: std.Io, dir: []const u8, _: *const cfg.Config, _: usize, _: *cfg.Problem) !usize {
        const bytes = try @import("vulkan_tfp6.zig").weightBytes(a, io, dir);
        return std.math.add(usize, std.math.cast(usize, bytes) orelse return error.Qwen4VulkanAllocationRange, Packed.device_bytes);
    }

    pub fn planFor(b: *B, c: *const cfg.Config, weights: u64, options: admission.Options, p: *cfg.Problem) !admission.Plan {
        var plan = try admission.Plan.make(c, .vulkan, weights, options, p);
        const alignment = try b.scratchAlignment();
        if (alignment > 256 or !std.math.isPowerOfTwo(alignment)) return error.Qwen4VulkanStateAlignment;
        // Every live sub-row of QSA/GDN state under the admitted geometry starts on a 256-byte boundary.
        const pad = try std.math.mul(usize, alignment - 16, 128 + options.streams);
        const greedy = try vk.greedy.greedyPlan(c.vocab);
        const helpers = GDN.device_bytes + @as(usize, greedy.chunks) * 8 + 12;
        plan.auxiliary = try std.math.add(usize, plan.auxiliary, helpers);
        plan.scratch = try std.math.add(usize, plan.scratch, pad);
        plan.device = try std.math.add(u64, plan.device, try std.math.add(usize, pad, helpers));
        if (plan.device > options.budget) return error.Qwen4PathDoesNotFit;
        const public_limit = b.dev.properties.limits.maxStorageBufferRange;
        const head_bytes = try std.math.mul(u64, c.vocab, if (c.mlxAffine4()) c.hidden / 2 else c.hidden * 2);
        const largest_cache = try std.math.mul(u64, options.capacity, c.kv_heads * c.head_dim * 2);
        const weight_range = if (c.mlxAffine4()) c.experts * c.hidden * c.intermediate / 2 else head_bytes;
        if (@max(weight_range, largest_cache) > public_limit) return error.Qwen4VulkanDescriptorRange;
        const allocation_limit = @min(b.dev.v13.maxBufferSize, b.dev.v11.maxMemoryAllocationSize);
        if (@max(plan.state, plan.scratch, head_bytes) > allocation_limit) return error.Qwen4VulkanAllocationRange;
        return plan;
    }

    pub fn loadTfp6(g: *Gpu, a: std.mem.Allocator, io: std.Io, dir: []const u8, _: usize, budget: usize, _: *cfg.Problem) !void {
        if (g.experts != null) return error.Qwen4ExpertsAlreadyLoaded;
        g.experts = try Packed.Experts.init(a, io, g.storage, dir, budget, g.images.experts);
    }

    pub fn deinitDrained(g: *Gpu) void {
        if (g.affine_experts) |*e| e.deinitDrained();
        if (g.affine_pipe) |*pipe| pipe.deinit();
        if (g.experts) |*e| e.deinitDrained();
        g.greedy.deinit();
        g.qsa.deinitDrained();
        g.gdn.deinitDrained();
        g.ple_kernels.deinitDrained();
        g.hc.deinitDrained();
        g.dense.kernels.deinit();
    }

    pub fn begin(g: *Gpu) !void {
        _ = try g.storage.commands.begin();
    }

    pub fn submit(g: *Gpu) !void {
        try g.storage.drain();
    }

    pub fn discard(g: *Gpu) void {
        g.storage.commands.discard();
    }

    pub fn project(g: *Gpu, w: Model.Matrix, x: Tensor, y: Tensor) !void {
        if (w.params.format == .mlx4) {
            if (w.params.group != 64 or w.params.scale_kind != .bf16 or w.params.n <= 0 or w.params.k <= 0 or
                y.width != w.params.n or x.width != w.params.k) return error.Qwen4VulkanWeightFormat;
            const pipe = if (g.affine_pipe) |*pipe| pipe else return error.Qwen4VulkanWeightFormat;
            return affine.projection(g.storage, pipe, .{ .weight = w.weight, .scales = w.scales, .biases = w.biases }, x, y, null, 0, 1);
        }
        try g.dense.run(w, x, y);
    }

    pub fn hcNorm(g: *Gpu, n: Model.Norm, x: Tensor, sums: Tensor, y: Tensor, eps: f32) !void {
        try g.hc.hcNorm(n, x, sums, y, eps);
    }

    pub fn hcActivation(g: *Gpu, x: Tensor, y: Tensor, streams: usize, injection: bool) !void {
        try g.hc.hcActivation(x, y, streams, injection);
    }

    pub fn hcMix(g: *Gpu, up: Tensor, x: Tensor, y: Tensor, sums: Tensor) !void {
        try g.hc.hcMix(up, x, y, sums);
    }

    pub fn writeback(g: *Gpu, x: Tensor, branch: Tensor, injection: Tensor, y: Tensor) !void {
        try g.hc.writeback(x, branch, injection, y);
    }

    pub fn swiglu(g: *Gpu, gate: Tensor, up: Tensor, y: Tensor) !void {
        try g.hc.swiglu(gate, up, y);
    }

    pub fn delta(g: *Gpu, w: Model.Linear, state: *State, layer: usize, x: Tensor, y: Tensor, sums: Tensor) !void {
        try g.gdn.delta(w, state, layer, x, y, sums);
    }

    pub fn indexed(g: *Gpu, scratch: *Scratch, w: Model.Indexed, state: *State, layer: usize, x: Tensor, y: Tensor) !void {
        try g.qsa.indexed(scratch, w, state, layer, x, y);
    }

    pub fn ple(g: *Gpu, scratch: *Scratch, w: Model.Ple, state: *State, layer: usize, projections: Tensor, h: Tensor, gated: Tensor, normed: Tensor, cin: Tensor) !void {
        try g.ple_kernels.ple(scratch, w, state, layer, projections, h, gated, normed, cin);
    }

    pub fn sharedExpertForward(g: *Gpu, layer: usize, x: Tensor, acts: Tensor, y: Tensor) !void {
        const e = if (g.experts) |*e| e else return error.Qwen4RoutedLayer;
        try e.sharedExpertForward(layer, x, acts, y);
    }

    pub fn expertsForward(g: *Gpu, layer: usize, x: Tensor, logits: Tensor, shared_gate: Tensor, shared: Tensor, picks: Tensor, weights: Tensor, acts: Tensor, down: Tensor, y: Tensor) !void {
        if (g.affine_experts) |*e| {
            const pipe = if (g.affine_pipe) |*pipe| pipe else return error.Qwen4RoutedLayer;
            return e.forward(pipe, &g.hc, layer, x, logits, shared_gate, shared, picks, weights, acts, down, y);
        }
        const e = if (g.experts) |*e| e else return error.Qwen4RoutedLayer;
        try e.expertsForward(layer, x, logits, shared_gate, shared, picks, weights, acts, down, y);
    }

    pub fn selectLast(g: *Gpu, slot: *const Engine.Slot, vocab: usize) !u32 {
        if (!slot.leased or !slot.has_logits) return error.Qwen4VulkanLogitsUnavailable;
        const logits = try vk.tensor.View.init(&slot.last, .bf16, 0, vocab);
        return vk.orExit(g.greedy.select(g.storage.commands, g.storage.staging, logits, g.storage.timeout_ns));
    }
};
