//! Opt-in tensor-core QSA indexer scores (TF_FLASHNEXT_QSA_TC_INDEX): measured nvcc 13.0 resources for all five SM targets.
const registry = @import("registry.zig");
pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "flashnext_attn fn_qsa_scores_tc", .symbol = "fn_qsa_scores_tc", .image = "flashnext_attn", .threads = 256, .opt_in = true }, .usage = .{ .{ .regs = 94, .static = 16384, .bound = 256 }, .{ .regs = 94, .static = 16384, .bound = 256 }, .{ .regs = 94, .static = 16384, .bound = 256 }, .{ .regs = 92, .static = 16384, .bound = 256 }, .{ .regs = 92, .static = 16384, .bound = 256 } } },
    .{ .launch = .{ .name = "flashnext_attn fn_qsa_scores_tc_paged", .symbol = "fn_qsa_scores_tc_paged", .image = "flashnext_attn", .threads = 256, .opt_in = true }, .usage = .{ .{ .regs = 80, .static = 16384, .bound = 256 }, .{ .regs = 80, .static = 16384, .bound = 256 }, .{ .regs = 80, .static = 16384, .bound = 256 }, .{ .regs = 80, .static = 16384, .bound = 256 }, .{ .regs = 80, .static = 16384, .bound = 256 } } },
    .{ .launch = .{ .name = "flashnext_attn fn_qsa_scores_tc_lanes", .symbol = "fn_qsa_scores_tc_lanes", .image = "flashnext_attn", .threads = 256, .opt_in = true }, .usage = .{ .{ .regs = 96, .static = 16384, .bound = 256 }, .{ .regs = 96, .static = 16384, .bound = 256 }, .{ .regs = 96, .static = 16384, .bound = 256 }, .{ .regs = 95, .static = 16384, .bound = 256 }, .{ .regs = 95, .static = 16384, .bound = 256 } } },
};
test "Flash Next tensor-core QSA score launches: measured resources satisfy every SM launch limit" {
    const t = @import("std").testing;
    for (records) |r| {
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{r}, true));
        for (r.usage) |u| {
            try t.expect(u.regs > 0);
            try t.expectEqual(r.launch.threads, u.bound);
        }
        for (registry.cuda) |measured| try t.expect(!@import("std").mem.eql(u8, r.launch.symbol, measured.launch.symbol));
    }
}
