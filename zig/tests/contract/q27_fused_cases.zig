//! tf_sq_glu's and tf_sq_nrm's contract cases: variants, served shapes and planted faults, with no device.
const std = @import("std");
const c = @import("contract").spec;

/// silu(gate) * up; an RMS norm of H + R that also stores H + R; an RMS norm of H alone.
pub const Kind = enum { glu, norm, input_norm };
/// A planted fault: a staged value left in fp32, a wrong divisor, or a member launched at its own width's chunks.
pub const Fault = enum { none, act_round, norm_round, divisor, chunks };
/// `whole`: the fused row a member belongs to (0: it is the row); `float64`: gate 3 against float64, not the old bits.
pub const Variant = struct { kind: Kind, shift: bool = false, whole: usize = 0, float64: bool = false, fault: Fault = .none };

const Reg = struct { v: Variant, name: []const u8 };
pub const regs = [_]Reg{
    .{ .v = .{ .kind = .glu }, .name = "metal simd_qmm fused glu q4 g64" },
    .{ .v = .{ .kind = .glu, .whole = 8192 }, .name = "metal simd_qmm fused glu q4 g64 member of a wider row" },
    .{ .v = .{ .kind = .glu, .float64 = true }, .name = "metal simd_qmm fused glu q4 g64 float64" },
    .{ .v = .{ .kind = .norm }, .name = "metal simd_qmm fused norm q4 g64" },
    .{ .v = .{ .kind = .norm, .shift = true }, .name = "metal simd_qmm fused norm q4 g64 shifted weight" },
    .{ .v = .{ .kind = .norm, .whole = 8192 }, .name = "metal simd_qmm fused norm q4 g64 member of a wider row" },
    .{ .v = .{ .kind = .norm, .float64 = true }, .name = "metal simd_qmm fused norm q4 g64 float64" },
    .{ .v = .{ .kind = .input_norm }, .name = "metal simd_qmm fused input norm q4 g64" },
    .{ .v = .{ .kind = .input_norm, .shift = true, .whole = 8192 }, .name = "metal simd_qmm fused input norm q4 g64 shifted weight, member of a wider row" },
    .{ .v = .{ .kind = .glu, .fault = .act_round }, .name = "control: metal simd_qmm fused glu, activation left in fp32" },
    .{ .v = .{ .kind = .glu, .whole = 8192, .fault = .chunks }, .name = "control: metal simd_qmm fused glu, a member at its own width's chunks" },
    .{ .v = .{ .kind = .norm, .fault = .norm_round }, .name = "control: metal simd_qmm fused norm, normed input left in fp32" },
    .{ .v = .{ .kind = .norm, .fault = .divisor }, .name = "control: metal simd_qmm fused norm, mean over eight inputs too many" },
    .{ .v = .{ .kind = .norm, .whole = 8192, .fault = .chunks }, .name = "control: metal simd_qmm fused norm, a member at its own width's chunks" },
};

/// The 27B's down projection, then each other launch: 32 chunks, 16 at two columns a lane, 8 at two, and an odd tail.
const glu_served = [_]c.Shape{ .{ .rows = 2, .n = 512, .k = 1024 }, .{ .rows = 2, .n = 5120, .k = 17408 }, .{ .rows = 1, .n = 64, .k = 1024 }, .{ .rows = 5, .n = 6208, .k = 512 } };
/// The 27B's gate|up and a 9B-width row, then each other launch.
const norm_served = [_]c.Shape{ .{ .rows = 2, .n = 512, .k = 5120 }, .{ .rows = 1, .n = 34816, .k = 5120 }, .{ .rows = 2, .n = 2560, .k = 4096 }, .{ .rows = 1, .n = 64, .k = 5120 }, .{ .rows = 5, .n = 6208, .k = 512 } };
/// Members of an 8,192-wide row: one and two columns a lane, at eight chunks.
const glu_members = [_]c.Shape{ .{ .rows = 2, .n = 1024, .k = 1024 }, .{ .rows = 2, .n = 4096, .k = 1024 } };
const norm_members = [_]c.Shape{ .{ .rows = 2, .n = 1024, .k = 5120 }, .{ .rows = 2, .n = 4096, .k = 5120 } };
const glu_float64 = [_]c.Shape{ .{ .rows = 2, .n = 512, .k = 1024 }, .{ .rows = 2, .n = 128, .k = 17408 } };
const norm_float64 = [_]c.Shape{ .{ .rows = 2, .n = 512, .k = 5120 }, .{ .rows = 1, .n = 128, .k = 4096 } };

/// A group's products, its sum, the groups a chunk takes, then the chunks' fixed tree (metal_affine's simdDepth).
fn depth(s: c.Shape) usize {
    return 64 + 11 + s.k / 64 + 8;
}

pub fn spec(v: Variant, name: []const u8) c.Spec {
    const is_glu = v.kind == .glu;
    const old: []const u8 = if (is_glu) "q27_mlp then tf_sq_scalar" else "q27_norm then tf_sq_scalar";
    const step: usize = if (is_glu) 64 else 512;
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .out = .bf16,
        .replaces = if (v.float64) null else old,
        .tiles = .{ .{ .size = 2 }, .{ .size = 32, .step = 8, .min = 8 }, .{ .size = 1024, .step = step, .min = step } },
        .served = if (v.float64) (if (is_glu) &glu_float64 else &norm_float64) else if (v.whole != 0) (if (is_glu) &glu_members else &norm_members) else if (is_glu) &glu_served else &norm_served,
    };
}

/// The production source `text`, which this owns now, or the same with one planted fault.
pub fn faulty(a: std.mem.Allocator, text: []u8, fault: Fault) ![]u8 {
    const swap: [2][]const u8 = switch (fault) {
        .none, .chunks => return text,
        .act_round => .{ "return float(bfloat(g / (1.0f + metal::exp(-g)) * u));", "return g / (1.0f + metal::exp(-g)) * u;" },
        .norm_round => .{ "xv[e] = float(bfloat(gw * (hv * inv[r])));", "xv[e] = gw * (hv * inv[r]);" },
        .divisor => .{ "total / float(TF_SQ_NRM_K)", "total / float(TF_SQ_NRM_K + 8)" },
    };
    defer a.free(text);
    if (std.mem.count(u8, text, swap[0]) != 1) return error.FaultNotPlanted;
    return std.mem.replaceOwned(u8, a, text, swap[0], swap[1]);
}

test "qwen27 fused host: every planted fault changes the production source once" {
    const fused = @import("simd_fused");
    const a = std.testing.allocator;
    for ([_]Fault{ .act_round, .norm_round, .divisor }) |fault| {
        const width: ?usize = if (fault == .act_round) null else 5120;
        const good = try fused.source(a, width);
        defer a.free(good);
        const bad = try faulty(a, try fused.source(a, width), fault);
        defer a.free(bad);
        try std.testing.expect(!std.mem.eql(u8, good, bad));
    }
}

test "qwen27 fused host: the served shapes reach every pipeline a launch can pick" {
    const fused = @import("simd_fused");
    var seen: [12]bool = @splat(false);
    for (regs) |r| {
        const list = try c.shapes(std.testing.allocator, spec(r.v, r.name));
        defer std.testing.allocator.free(list);
        for (list) |s| for (1..@min(s.rows, 2) + 1) |rows| {
            seen[(try fused.launch(s.n, s.k, rows, r.v.whole)).index] = true;
        };
    }
    // 32 chunks serve 64 columns at most, so its two-columns-a-lane pair is never launched
    for (seen, 0..) |hit, i| try std.testing.expectEqual(i != 10 and i != 11, hit);
}
