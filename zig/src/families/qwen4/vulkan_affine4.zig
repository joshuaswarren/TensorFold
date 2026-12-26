//! Bind packed affine weight windows without materializing a dense GPU weight matrix.
const std = @import("std");
const vk = @import("vulkan");
const B = @import("vulkan_storage.zig").Backend;
const Tensor = @import("arena.zig").Arena(B).Tensor;
const Region = vk.tfq6_a8.Region;

pub const Parts = struct { weight: vk.Buffer, scales: vk.Buffer, biases: vk.Buffer };
const Push = extern struct {
    n: u32,
    k: u32,
    columns: u32,
    first_column: u32,
    experts: u32,
    slots: u32,
    input_divisor: u32,
    at: [6]u32 = @splat(0),
};

pub fn init(b: *B, image: []align(4) const u8) !vk.dispatch.Pipeline {
    if (!b.dev.features.storage16 or !b.dev.features.int16) return error.MissingFeature;
    if (!std.mem.eql(u32, &(try vk.dispatch.localSize(image)), &.{ 128, 1, 1 })) return error.BadWorkgroup;
    return vk.dispatch.Pipeline.init(b.dev, image, .{ .bindings = 6, .push_bytes = @sizeOf(Push), .writes = 1 << 5 });
}

pub fn region(t: *const Tensor) Region {
    return .{ .buffer = &t.buffer, .byte_offset = t.offset };
}

pub fn view(t: *const Tensor, rows: usize, width: usize, kind: @import("arena.zig").Kind, d: *const vk.Device) !Binding {
    if (t.rows != rows or t.width != width or t.kind != kind) return error.Qwen4ProjectionShape;
    const bound = try region(t).bind(d, try t.allocatedElements(t.buffer.len), @intCast(kind.bytes()));
    return .{ .binding = bound.binding, .element_offset = bound.element_offset };
}

pub const Binding = struct { binding: vk.dispatch.Binding, element_offset: u32 };

pub fn projection(b: *B, pipe: *vk.dispatch.Pipeline, m: Parts, x: Tensor, y: Tensor, picks: ?Tensor, experts: u32, divisor: u32) !void {
    const n = std.math.cast(u32, y.width) orelse return error.Qwen4ProjectionShape;
    const k = std.math.cast(u32, x.width) orelse return error.Qwen4ProjectionShape;
    const slots = std.math.cast(u32, y.rows) orelse return error.Qwen4ProjectionShape;
    if (n == 0 or k == 0 or k % 64 != 0 or slots == 0 or divisor == 0 or
        slots % divisor != 0 or x.rows != slots / divisor or ((picks == null) != (experts == 0)))
        return error.Qwen4ProjectionShape;
    const input = try view(&x, slots / divisor, k, .bf16, b.dev);
    const output = try view(&y, slots, n, .bf16, b.dev);
    const pick = if (picks) |ids|
        try region(&ids).bind(b.dev, try pickCount(ids, slots), 4)
    else
        try (Region{ .buffer = &m.weight }).bind(b.dev, 1, 4);
    // Dense output chunks share the same output row stride. Each expert dispatch binds the complete stack.
    const chunk = if (experts == 0) @min(n, 16384) else n;
    var col: u32 = 0;
    while (col < n) : (col += chunk) {
        const cols = @min(chunk, n - col);
        const count = try std.math.mul(u32, cols, @max(1, experts));
        const codes = try part(b, &m.weight, col, count, k / 8, 4);
        const scale = try part(b, &m.scales, col, count, k / 64, 2);
        const bias = try part(b, &m.biases, col, count, k / 64, 2);
        const p: Push = .{
            .n = n,
            .k = k,
            .columns = cols,
            .first_column = col,
            .experts = experts,
            .slots = slots,
            .input_divisor = divisor,
            .at = .{ input.element_offset, codes.element_offset, scale.element_offset, bias.element_offset, pick.element_offset, output.element_offset },
        };
        try pipe.bind(&.{ input.binding, codes.binding, scale.binding, bias.binding, pick.binding, output.binding });
        try vk.orExit(pipe.run(b.commands, std.mem.asBytes(&p), .{ (cols + 3) / 4, slots, 1 }, b.timeout_ns));
    }
}

fn pickCount(ids: Tensor, slots: u32) !u32 {
    if (ids.kind != .i32 or try ids.allocatedElements(ids.buffer.len) != slots) return error.Qwen4RouterShape;
    return slots;
}

fn part(b: *B, buf: *const vk.Buffer, col: u32, n: u32, stride: u32, elem: u8) !Binding {
    const r: Region = .{ .buffer = buf, .byte_offset = @as(u64, col) * stride * elem };
    const bound = try r.bind(b.dev, try std.math.mul(u32, n, stride), elem);
    return .{ .binding = bound.binding, .element_offset = bound.element_offset };
}
