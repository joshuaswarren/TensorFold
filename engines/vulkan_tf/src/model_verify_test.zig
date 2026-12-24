//! Standalone host safety tests for model_verify.zig: kept-row bounds and the
//! no-recurrent commit path, without creating a Vulkan device.
const std = @import("std");
const model = @import("model.zig");

const Model = model.Model;
const BufferRef = model.BufferRef;

fn bareModel() Model {
    // Only the fields commitVerified reads before any device call are
    // initialized; recurrent buffers stay zero-length (no rollback hardware
    // state) and taps stay absent.
    return .{
        .a = std.testing.allocator,
        .ctx = undefined,
        .c = undefined,
        .w = undefined,
        .p = undefined,
        .max_context = 4096,
        .max_rows = 256,
        .use_wmma = false,
    };
}

test "verify commit: a commit wider than the verify batch refuses before state moves" {
    var m = bareModel();
    var taps: [4]BufferRef = undefined;
    const last_tokens = [_]u32{ 11, 22, 33 };
    const kept = [_]u32{ 0, 1, 2, 3 };
    try std.testing.expectError(error.InvalidRow, m.commitVerified(&kept, &last_tokens, &taps));
    try std.testing.expectEqual(@as(u32, 0), m.pos);
}

test "verify commit: no-recurrent accept advances pos by kept rows only" {
    var m = bareModel();
    var taps: [4]BufferRef = undefined;
    const last_tokens = [_]u32{ 11, 22, 33, 44, 55 };

    const full = [_]u32{ 0, 1, 2, 3, 4 };
    try std.testing.expectEqual(@as(usize, 0), try m.commitVerified(&full, &last_tokens, &taps));
    try std.testing.expectEqual(@as(u32, 5), m.pos);

    m.pos = 0;
    const partial = [_]u32{ 0, 1 };
    try std.testing.expectEqual(@as(usize, 0), try m.commitVerified(&partial, &last_tokens, &taps));
    try std.testing.expectEqual(@as(u32, 2), m.pos);
}

test "verify commit: recurrent model refuses an out-of-range kept row before device state" {
    var m = bareModel();
    m.gdn_state_buf.len = 64; // has_rec: rollback path engages
    var taps: [4]BufferRef = undefined;
    const last_tokens = [_]u32{ 11, 22, 33, 44, 55 };
    const kept = [_]u32{ 0, 1, 99 };
    try std.testing.expectError(error.InvalidRow, m.commitVerified(&kept, &last_tokens, &taps));
    try std.testing.expectEqual(@as(u32, 0), m.pos);
}

test "verify commit: replay gather bound refuses past the scratch window" {
    var m = bareModel();
    m.gdn_state_buf.len = 64; // has_rec, but verify_gdn_qkv_buf is null: generic replay path
    var taps: [4]BufferRef = undefined;
    var last_tokens: [200]u32 = undefined;
    var kept: [129]u32 = undefined;
    for (&last_tokens, 0..) |*t, i| t.* = @intCast(i + 1);
    for (&kept, 0..) |*k, i| k.* = @intCast(i);
    try std.testing.expectError(error.BatchTooLarge, m.commitVerified(&kept, &last_tokens, &taps));
    try std.testing.expectEqual(@as(u32, 0), m.pos);
}
