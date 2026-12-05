//! #6193: --learn-gib counts a store's own identity directory only; --learn-reclaim-others counts others.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const Imprint = @import("prompt_imprint.zig").Imprint;
const Fake = @import("rows_fake.zig").Fake;
const learnOne = @import("learned_fault_test.zig").learnOne;
const t = std.testing;
const a = t.allocator;

fn sibling(root: []const u8, id: u64, bytes: u64) !void {
    var buf: [1200]u8 = undefined;
    const dir = try std.fmt.bufPrintSentinel(&buf, "{s}/{x:0>16}", .{ root, id }, 0);
    if (platform.c.mkdir(dir, 0o700) != 0) return error.TestDir;
    var file_buf: [1200]u8 = undefined;
    const f = try std.fmt.bufPrintSentinel(&file_buf, "{s}/blob", .{dir}, 0);
    const fd = platform.c.open(f, .{ .ACCMODE = .WRONLY, .CREAT = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return error.TestFile;
    defer _ = platform.c.close(fd);
    if (platform.c.ftruncate(fd, @intCast(bytes)) != 0) return error.TestFile;
}

fn present(root: []const u8, id: u64) bool {
    var buf: [1200]u8 = undefined;
    const dir = std.fmt.bufPrintSentinel(&buf, "{s}/{x:0>16}", .{ root, id }, 0) catch return false;
    const d = platform.c.opendir(dir) orelse return false;
    _ = platform.c.closedir(d);
    return true;
}

fn tmpRoot(tmp: *std.testing.TmpDir) ![:0]const u8 {
    return tmp.dir.realPathFileAlloc(t.io, ".", a);
}

test "room counts only the store's own identity directory: a sibling is neither charged nor removed" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer a.free(root);
    try sibling(root, 0xbeef, 600);
    var prompt: [64]u32 = undefined;
    var f: Fake = .{ .gpa = a, .prompt = &prompt };
    const r = try rows.Rows.open(a, f.snapshots(), .{ .root = root, .identity = 853, .cap = 500, .floor = 0, .daily = 1 << 30 });
    defer r.deinit();
    try t.expect(!r.reclaim_others);
    try t.expect(r.room(1)); // the sibling's 600 B do not count against the 500 B cap
    try t.expect(present(root, 0xbeef)); // and the sweep leaves it alone
    try t.expect(!r.room(600)); // the store's own cap is still enforced (an empty store has no victim)
    try t.expect(present(root, 0xbeef));
}

test "with reclaim_others the cap charges a sibling and making room removes it" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer a.free(root);
    try sibling(root, 0xbeef, 600);
    var prompt: [64]u32 = undefined;
    var f: Fake = .{ .gpa = a, .prompt = &prompt };
    const r = try rows.Rows.open(a, f.snapshots(), .{ .root = root, .identity = 853, .cap = 500, .floor = 0, .daily = 1 << 30, .reclaim_others = true });
    defer r.deinit();
    try t.expect(r.reclaim_others);
    try t.expect(r.room(1)); // 600 B charged: the sweep reclaims the sibling, then the save fits
    try t.expect(!present(root, 0xbeef));
}

test "an Imprint does not count or remove a sibling by default, and still learns" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer a.free(root);
    try sibling(root, 0xbeef, 600);
    var im = try Imprint.open(a, root, 1, 500);
    defer im.deinit();
    try t.expect(!im.reclaim_others);
    try t.expectEqual(@as(u64, 0), im.others); // not counted at open
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try learnOne(&im, &prompt); // its own 0-byte store is under the cap even beside a 600 B sibling
    try t.expect(present(root, 0xbeef));
}

test "with reclaim_others a learn charges the sibling and the planner removes it" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(&tmp);
    defer a.free(root);
    try sibling(root, 0xbeef, 600);
    var im = try Imprint.open(a, root, 1, 500);
    defer im.deinit();
    im.reclaim_others = true; // as --learn-reclaim-others sets it through the family's Learn
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try learnOne(&im, &prompt);
    try t.expect(!present(root, 0xbeef));
}
