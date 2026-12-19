//! Deterministic host tests for ESPA/LUMI aligned expert rows, inclusive cache, anchors, and wave prefill.

const std = @import("std");
const espa = @import("root.zig");

test "4 KiB-aligned expert row preserves native FP8/MXFP4 bytes and rejects corruption or misalignment" {
    const a = std.testing.allocator;
    const w_gate = [_]u8{ 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88 };
    const s_gate = [_]u8{ 0x7f, 0x80 };
    const w_down = [_]u8{ 0xaa, 0xbb, 0xcc, 0xdd };
    const banks = [_]espa.RawBankInput{
        .{ .name_hash = 1, .dtype = .f8_e4m3, .bytes = &w_gate },
        .{ .name_hash = 2, .dtype = .u8_packed, .bytes = &s_gate },
        .{ .name_hash = 3, .dtype = .u8_packed, .bytes = &w_down },
    };

    var packed_row = try espa.packExpertRow(a, 5, 17, 0, espa.page_align * 3, &banks);
    defer packed_row.deinit(a);

    try std.testing.expectEqual(@as(u64, 0), packed_row.entry.row_offset % espa.page_align);
    try std.testing.expectEqual(@as(u64, 0), packed_row.entry.row_nbytes % espa.page_align);
    try std.testing.expectEqual(@as(u64, 3 * espa.page_align), packed_row.entry.row_nbytes);
    for (packed_row.entry.banks[0..packed_row.entry.bank_count]) |b| {
        try std.testing.expectEqual(@as(u64, 0), b.offset_in_row % espa.page_align);
    }

    try std.testing.expectEqualSlices(u8, &w_gate, try espa.verifyAndExtractBank(&packed_row.entry, packed_row.bytes, 0));
    try std.testing.expectEqualSlices(u8, &s_gate, try espa.verifyAndExtractBank(&packed_row.entry, packed_row.bytes, 1));
    try std.testing.expectEqualSlices(u8, &w_down, try espa.verifyAndExtractBank(&packed_row.entry, packed_row.bytes, 2));

    packed_row.bytes[0] ^= 0xff;
    try std.testing.expectError(error.ChecksumMismatch, espa.verifyAndExtractBank(&packed_row.entry, packed_row.bytes, 0));
    try std.testing.expectError(error.UnalignedOffset, espa.packExpertRow(a, 0, 0, 0, 128, &banks));
}

test "inclusive GPU <= Host <= SSD cache uses zero-copy GPU eviction and Eq. 2 H2D/SSD overlap" {
    const a = std.testing.allocator;
    var cache = try espa.InclusiveExpertCache.init(a, .{
        .gpu_slots = 2,
        .host_slots = 6,
        .row_bytes = espa.page_align * 4,
        .anchor_per_layer = 0,
    });
    defer cache.deinit();

    var p0 = try cache.planDecodeStep(a, 0, &.{ 0, 1 });
    defer p0.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), p0.gpu_hits.len);
    try std.testing.expectEqual(@as(usize, 0), p0.host_hits.len);
    try std.testing.expectEqual(@as(usize, 2), p0.ssd_misses.len);
    try cache.admitSsdMissesToHost(0, p0.ssd_misses);
    try cache.completeH2dToGpu(0, p0.ssd_misses);
    cache.releaseStepPins(0, &.{ 0, 1 });
    cache.assertInvariants();

    var p1 = try cache.planDecodeStep(a, 0, &.{ 2, 3 });
    defer p1.deinit(a);
    try cache.admitSsdMissesToHost(0, p1.ssd_misses);
    try cache.completeH2dToGpu(0, p1.ssd_misses);
    cache.releaseStepPins(0, &.{ 2, 3 });
    cache.assertInvariants();

    try std.testing.expect(!cache.isGpuResident(0, 0));
    try std.testing.expect(cache.isHostResident(0, 0));
    try std.testing.expectEqual(@as(u64, 0), cache.stats.d2h_bytes);
    try std.testing.expectEqual(@as(u64, 2), cache.stats.gpu_evictions);
    try std.testing.expectEqual(@as(u64, 0), cache.stats.host_evictions);

    const ssd_before = cache.stats.ssd_read_bytes;
    var p2 = try cache.planDecodeStep(a, 0, &.{ 0, 4 });
    defer p2.deinit(a);
    try std.testing.expect(p2.overlapped_h2d_with_ssd);
    try std.testing.expectEqualSlices(u32, &.{0}, p2.host_hits);
    try std.testing.expectEqualSlices(u32, &.{4}, p2.ssd_misses);
    try cache.admitSsdMissesToHost(0, p2.ssd_misses);
    try cache.completeH2dToGpu(0, p2.host_hits);
    try cache.completeH2dToGpu(0, p2.ssd_misses);
    cache.releaseStepPins(0, &.{ 0, 4 });
    cache.assertInvariants();

    try std.testing.expectEqual(ssd_before + cache.row_bytes, cache.stats.ssd_read_bytes);
    try std.testing.expectEqual(@as(u64, 1), cache.stats.overlapped_steps);
}

test "1-anchor-slot-per-layer protects hot layer anchors from cross-layer cold sweeps" {
    const a = std.testing.allocator;
    var anchored = try espa.InclusiveExpertCache.init(a, .{
        .gpu_slots = 4,
        .host_slots = 12,
        .row_bytes = espa.page_align,
        .anchor_per_layer = 1,
    });
    defer anchored.deinit();

    var flat = try espa.InclusiveExpertCache.init(a, .{
        .gpu_slots = 4,
        .host_slots = 12,
        .row_bytes = espa.page_align,
        .anchor_per_layer = 0,
    });
    defer flat.deinit();

    const caches = [_]*espa.InclusiveExpertCache{ &anchored, &flat };
    for (caches) |c| {
        var rep: usize = 0;
        while (rep < 4) : (rep += 1) {
            for ([_]u32{ 0, 1, 2 }) |layer| {
                const picks = [_]u32{layer};
                var pl = try c.planDecodeStep(a, layer, &picks);
                defer pl.deinit(a);
                try c.admitSsdMissesToHost(layer, pl.ssd_misses);
                try c.completeH2dToGpu(layer, pl.host_hits);
                try c.completeH2dToGpu(layer, pl.ssd_misses);
                c.releaseStepPins(layer, &picks);
            }
        }
        for ([_]u32{ 3, 4, 5 }) |cold| {
            const picks = [_]u32{cold};
            var pl = try c.planDecodeStep(a, 2, &picks);
            defer pl.deinit(a);
            try c.admitSsdMissesToHost(2, pl.ssd_misses);
            try c.completeH2dToGpu(2, pl.host_hits);
            try c.completeH2dToGpu(2, pl.ssd_misses);
            c.releaseStepPins(2, &picks);
        }
        c.assertInvariants();
    }

    try std.testing.expect(anchored.isGpuResident(0, 0));
    try std.testing.expect(anchored.isGpuResident(1, 1));
    try std.testing.expect(anchored.isGpuResident(2, 2));
    try std.testing.expect(anchored.stats.anchor_protections > 0);
    try std.testing.expect(!flat.isGpuResident(0, 0));
    try std.testing.expect(!flat.isGpuResident(1, 1));
}

test "inflight H2D DMA refcount prevents host slot eviction during concurrent SSD miss admission" {
    const a = std.testing.allocator;
    var cache = try espa.InclusiveExpertCache.init(a, .{
        .gpu_slots = 2,
        .host_slots = 3,
        .row_bytes = espa.page_align,
        .anchor_per_layer = 0,
    });
    defer cache.deinit();

    for ([_][2]u32{ .{ 0, 1 }, .{ 1, 2 } }) |pair| {
        var pl = try cache.planDecodeStep(a, 0, &pair);
        defer pl.deinit(a);
        try cache.admitSsdMissesToHost(0, pl.ssd_misses);
        try cache.completeH2dToGpu(0, pl.host_hits);
        try cache.completeH2dToGpu(0, pl.ssd_misses);
        cache.releaseStepPins(0, &pair);
    }
    try std.testing.expect(!cache.isGpuResident(0, 0));
    try std.testing.expect(cache.isHostResident(0, 0));

    var overlap_plan = try cache.planDecodeStep(a, 0, &.{ 0, 3 });
    defer overlap_plan.deinit(a);
    try cache.admitSsdMissesToHost(0, overlap_plan.ssd_misses);
    try std.testing.expect(cache.isHostResident(0, 0));
    try cache.completeH2dToGpu(0, overlap_plan.host_hits);
    try cache.completeH2dToGpu(0, overlap_plan.ssd_misses);
    cache.releaseStepPins(0, &.{ 0, 3 });
    cache.assertInvariants();
}

test "wave prefill streams only routed experts with alternating A/B overlap fence" {
    const a = std.testing.allocator;
    const routes = [_]u32{ 5, 0, 1, 4, 2, 3, 0, 2, 4, 5, 3, 1 };
    var sched = try espa.planChunkWaves(a, &routes, 4, 2);
    defer sched.deinit(a);

    try std.testing.expectEqual(@as(usize, 6), sched.unique_experts.len);
    try std.testing.expectEqual(@as(usize, 3), sched.waves.len);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, sched.expertsOf(0));
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, sched.expertsOf(1));
    try std.testing.expectEqualSlices(u32, &.{ 4, 5 }, sched.expertsOf(2));

    var fence = espa.AlternatingFence{};
    try std.testing.expectEqual(@as(u1, 0), try fence.beginLoad(0));
    try std.testing.expectEqual(@as(u1, 1), try fence.beginLoad(1));
    try std.testing.expectError(error.SlotGroupBusy, fence.beginLoad(2));
    try fence.finishCompute(0);
    try std.testing.expectEqual(@as(u1, 0), try fence.beginLoad(2));
    try fence.finishCompute(1);
    try fence.finishCompute(2);

    try std.testing.expectEqual(@as(u64, 2), fence.overlapped_loads);
    try std.testing.expectEqual(@as(u64, 3), fence.completed_waves);
}
