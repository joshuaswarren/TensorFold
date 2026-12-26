//! MLX switch_mlp: route, gather packed projections, activate, project down and combine on-device.
const std = @import("std");
const vk = @import("vulkan");
const affine = @import("vulkan_affine4.zig");
const cfg = @import("config.zig");
const moe = @import("moe_geometry.zig");
const B = @import("vulkan_storage.zig").Backend;
const Tensor = @import("arena.zig").Arena(B).Tensor;
const Reader = @import("reader.zig").Reader;
const Packed = @import("vulkan_experts.zig");
const Layer = [3]affine.Parts;

pub fn weightBytes(c: *const cfg.Config, rows: usize) !usize {
    // Each projection holds one nibble and two BF16 group parameters per coefficient.
    const elements = try std.math.mul(usize, c.experts, try std.math.mul(usize, c.hidden, c.intermediate));
    const layer = try std.math.mul(usize, 3, elements / 2 + elements / 16);
    return std.math.add(usize, try std.math.mul(usize, c.layers, layer), 2 * try scratchBytes(rows, c.intermediate));
}

fn scratchBytes(rows: usize, inner: usize) !usize {
    return std.math.mul(usize, rows, moe.top * inner * 2);
}

pub const Experts = struct {
    b: *B,
    a: std.mem.Allocator,
    layers: []Layer,
    route: vk.dispatch.Pipeline,
    mix: vk.dispatch.Pipeline,
    scratch: [2]vk.Buffer,
    expert_count: u32,
    width: usize,
    inner: usize,

    pub fn init(a: std.mem.Allocator, b: *B, r: *Reader, c: *const cfg.Config, rows: usize, images: Packed.Shaders, p: *cfg.Problem) !Experts {
        const bytes = try scratchBytes(rows, c.intermediate);
        var route = try Packed.Experts.pipeline(b.dev, images.route, 32, .{ .bindings = 3, .push_bytes = @sizeOf(Packed.Route), .writes = 0b110 });
        errdefer route.deinit();
        var mix = try Packed.Experts.pipeline(b.dev, images.mix, 128, .{ .bindings = 5, .push_bytes = @sizeOf(Packed.Mix), .writes = 1 << 4 });
        errdefer mix.deinit();
        const gate = try b.allocate(bytes);
        errdefer b.release(gate);
        const up = try b.allocate(bytes);
        errdefer b.release(up);
        const layers = try a.alloc(Layer, c.layers);
        errdefer a.free(layers);
        var loaded: usize = 0;
        errdefer for (0..loaded) |i| release(b, &layers[i / 3][i % 3]);
        for (layers, 0..) |*l, i| for (l, 0..) |*projection, j| {
            const parts = try r.affine4Expert(c, i, j, p);
            projection.* = try upload(b, parts);
            loaded += 1;
            if (r.lazy) r.checkpoint.unmapLazy(0);
        };
        return .{
            .b = b,
            .a = a,
            .layers = layers,
            .route = route,
            .mix = mix,
            .scratch = .{ gate, up },
            .expert_count = @intCast(c.experts),
            .width = c.hidden,
            .inner = c.intermediate,
        };
    }

    fn upload(b: *B, parts: anytype) !affine.Parts {
        const w = try b.upload(parts[0].bytes);
        errdefer b.release(w);
        const s = try b.upload(parts[1].bytes);
        errdefer b.release(s);
        return .{ .weight = w, .scales = s, .biases = try b.upload(parts[2].bytes) };
    }

    fn release(b: *B, p: *const affine.Parts) void {
        b.release(p.biases);
        b.release(p.scales);
        b.release(p.weight);
    }

    pub fn deinitDrained(e: *Experts) void {
        for (e.layers) |*l| for (l) |*p| release(e.b, p);
        e.a.free(e.layers);
        for (e.scratch) |buf| e.b.release(buf);
        e.mix.deinit();
        e.route.deinit();
    }

    pub fn forward(e: *Experts, pipe: *vk.dispatch.Pipeline, hc: anytype, i: usize, x: Tensor, logits: Tensor, shared_gate: Tensor, shared: Tensor, picks: Tensor, weights: Tensor, acts: Tensor, down: Tensor, y: Tensor) !void {
        if (i >= e.layers.len or x.rows == 0 or x.rows > 128) return error.Qwen4RouterShape;
        const rows: u32 = @intCast(x.rows);
        const d = e.b.dev;
        const lg = try affine.view(&logits, rows, e.expert_count, .bf16, d);
        const id = try affine.view(&picks, rows, moe.top, .i32, d);
        const w = try affine.view(&weights, rows, moe.top, .bf16, d);
        const dn = try affine.view(&down, rows, moe.top * e.width, .bf16, d);
        const sh = try affine.view(&shared, rows, e.width, .bf16, d);
        const sg = try affine.view(&shared_gate, rows, 1, .bf16, d);
        const out = try affine.view(&y, rows, e.width, .bf16, d);
        _ = try affine.view(&acts, rows, moe.top * e.inner, .bf16, d);
        _ = try affine.view(&x, rows, e.width, .bf16, d);
        try e.mix.bind(&.{ dn.binding, w.binding, sh.binding, sg.binding, out.binding });
        try e.route.bind(&.{ lg.binding, id.binding, w.binding });
        const route: Packed.Route = .{ .rows = rows, .experts = e.expert_count, .logits = lg.element_offset, .picks = id.element_offset, .weights = w.element_offset };
        try vk.orExit(e.route.run(e.b.commands, std.mem.asBytes(&route), .{ (rows + 31) / 32, 1, 1 }, e.b.timeout_ns));
        const slots = rows * moe.top;
        const gate: Tensor = .{ .buffer = e.scratch[0], .offset = 0, .rows = rows, .width = moe.top * e.inner, .kind = .bf16, .allocation_bytes = try scratchBytes(rows, e.inner) };
        var up = gate;
        up.buffer = e.scratch[1];
        const l = e.layers[i];
        try affine.projection(e.b, pipe, l[0], x, flatten(gate, slots, e.inner), picks, e.expert_count, moe.top);
        try affine.projection(e.b, pipe, l[1], x, flatten(up, slots, e.inner), picks, e.expert_count, moe.top);
        try hc.swiglu(gate, up, acts);
        try affine.projection(e.b, pipe, l[2], flatten(acts, slots, e.inner), flatten(down, slots, e.width), picks, e.expert_count, 1);
        const mix: Packed.Mix = .{ .rows = rows, .width = @intCast(e.width), .down = dn.element_offset, .weights = w.element_offset, .shared = sh.element_offset, .gate = sg.element_offset, .output = out.element_offset };
        try vk.orExit(e.mix.run(e.b.commands, std.mem.asBytes(&mix), .{ @intCast((e.width + 127) / 128), rows, 1 }, e.b.timeout_ns));
    }
};

fn flatten(t: Tensor, rows: usize, width: usize) Tensor {
    var result = t;
    result.rows = rows;
    result.width = width;
    return result;
}
