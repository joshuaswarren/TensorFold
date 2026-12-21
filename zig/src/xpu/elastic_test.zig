//! elastic.Buf on a malloc-backed Level Zero virtual-memory table: commit on demand.
const std = @import("std");
const ze = @import("ze");
const fake = @import("ze_fake");
const elastic = @import("elastic.zig");
const t = std.testing;

const page: usize = 4096;

var maps: [32]struct { va: usize, n: usize, h: usize } = undefined;
var maps_n: usize = 0;
var unmaps: [32]usize = undefined;
var unmaps_n: usize = 0;
var phys_n: usize = 0;
var reserves: usize = 0;
var frees: usize = 0;

fn reset() void {
    maps_n = 0;
    unmaps_n = 0;
    phys_n = 0;
    reserves = 0;
    frees = 0;
}

fn queryPageSize(_: ze.H, _: ze.H, _: usize, p: *usize) callconv(.c) u32 {
    p.* = page;
    return 0;
}

fn vreserve(_: ze.H, _: ?*const anyopaque, n: usize, p: *?*anyopaque) callconv(.c) u32 {
    reserves += 1;
    p.* = std.c.calloc(1, @max(n, 1));
    return if (p.* == null) 1 else 0;
}

fn vfree(_: ze.H, p: ?*const anyopaque, _: usize) callconv(.c) u32 {
    frees += 1;
    std.c.free(@constCast(p.?));
    return 0;
}

fn physCreate(_: ze.H, _: ze.H, desc: *const ze.PhysicalMemDesc, h: *ze.H) callconv(.c) u32 {
    phys_n += 1;
    h.* = @ptrFromInt(phys_n);
    std.debug.assert(desc.size > 0);
    return 0;
}

fn physDestroy(_: ze.H, _: ze.H) callconv(.c) u32 {
    return 0;
}

fn vmap(_: ze.H, va: ?*const anyopaque, n: usize, h: ze.H, off: usize, access: u32) callconv(.c) u32 {
    std.debug.assert(off == 0);
    std.debug.assert(access == ze.mem_access_readwrite);
    std.debug.assert(maps_n < maps.len);
    maps[maps_n] = .{ .va = @intFromPtr(va.?), .n = n, .h = @intFromPtr(h) };
    maps_n += 1;
    return 0;
}

fn vunmap(_: ze.H, va: ?*const anyopaque, n: usize) callconv(.c) u32 {
    std.debug.assert(unmaps_n < unmaps.len);
    _ = n;
    unmaps[unmaps_n] = @intFromPtr(va.?);
    unmaps_n += 1;
    return 0;
}

fn vmem() ze.VmemApi {
    return .{
        .zeVirtualMemReserve = vreserve,
        .zeVirtualMemFree = vfree,
        .zeVirtualMemQueryPageSize = queryPageSize,
        .zeVirtualMemMap = vmap,
        .zeVirtualMemUnmap = vunmap,
        .zePhysicalMemCreate = physCreate,
        .zePhysicalMemDestroy = physDestroy,
    };
}

fn gpuWithVmem() ze.Gpu {
    var g = fake.gpu();
    g.vmem_api = vmem();
    return g;
}

test "xpu elastic kv: reserve answers null without virtual-memory entries" {
    reset();
    var g = fake.gpu();
    const b = try elastic.Buf.reserve(&g, std.heap.c_allocator, 1 << 20);
    try t.expect(b == null);
    try t.expectEqual(@as(usize, 0), reserves);
}

test "xpu elastic kv: ensure commits only the chunks a range touches" {
    reset();
    var g = gpuWithVmem();
    defer fake.release(&g);
    var b = (try elastic.Buf.reserve(&g, std.heap.c_allocator, 10 << 20)).?;
    defer b.deinit();
    try t.expectEqual(@as(usize, 1), reserves);
    try t.expectEqual(@as(usize, 0), phys_n);

    // chunk is 4 MiB: [0, 5 MiB) touches chunks 0 and 1
    try b.ensure(0, 5 << 20);
    try t.expectEqual(@as(usize, 2), phys_n);
    try t.expectEqual(@as(usize, 2), maps_n);
    try t.expectEqual(@intFromPtr(b.va), maps[0].va);
    try t.expectEqual(@as(usize, 4 << 20), maps[0].n);
    try t.expectEqual(@intFromPtr(b.va) + (4 << 20), maps[1].va);

    // the same range again commits nothing new
    try b.ensure(0, 5 << 20);
    try t.expectEqual(@as(usize, 2), phys_n);

    // growing into chunk 2 commits just that one
    try b.ensure(4 << 20, 5 << 20);
    try t.expectEqual(@as(usize, 3), phys_n);
    try t.expectEqual(@intFromPtr(b.va) + (8 << 20), maps[2].va);
    try t.expectEqual(@as(usize, 2 << 20), maps[2].n); // the tail chunk is short
}

test "xpu elastic kv: release frees only chunks fully inside the range" {
    reset();
    var g = gpuWithVmem();
    defer fake.release(&g);
    var b = (try elastic.Buf.reserve(&g, std.heap.c_allocator, 10 << 20)).?;
    defer b.deinit();
    try b.ensure(0, b.len);
    try t.expectEqual(@as(usize, 3), phys_n);

    // [1 MiB, 9 MiB): chunk 0 straddles the start, chunk 2 straddles the end
    b.release(1 << 20, 8 << 20);
    try t.expectEqual(@as(usize, 1), unmaps_n);
    try t.expectEqual(@intFromPtr(b.va) + (4 << 20), unmaps[0]);
    try t.expectEqual(@as(usize, 2), b.phys.count());

    // the kept chunks still answer ensure without new commits
    try b.ensure(0, 1 << 20);
    try b.ensure(8 << 20, 2 << 20);
    try t.expectEqual(@as(usize, 3), phys_n);
}

test "xpu elastic kv: ranges outside the reservation are refused" {
    reset();
    var g = gpuWithVmem();
    defer fake.release(&g);
    var b = (try elastic.Buf.reserve(&g, std.heap.c_allocator, 1 << 20)).?;
    defer b.deinit();
    try t.expectError(error.Invalid, b.ensure(b.len, 1));
    try t.expectError(error.Invalid, b.ensure(0, b.len + 1));
}

test "xpu elastic kv: deinit unmaps every chunk and frees the reservation" {
    reset();
    var g = gpuWithVmem();
    defer fake.release(&g);
    var b = (try elastic.Buf.reserve(&g, std.heap.c_allocator, 6 << 20)).?;
    try b.ensure(0, b.len);
    try t.expectEqual(@as(usize, 2), phys_n);
    b.deinit();
    try t.expectEqual(@as(usize, 2), unmaps_n);
    try t.expectEqual(@as(usize, 1), frees);
}
