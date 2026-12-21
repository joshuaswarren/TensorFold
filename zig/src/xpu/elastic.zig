//! Elastic device memory: a Level Zero virtual reservation committed in chunks on demand.

const std = @import("std");
const ze = @import("ze");

pub const Error = ze.Error || error{Invalid};

/// Commit granularity floor: a multiple of the device page size.
const chunk_floor: usize = 4 << 20;

/// A byte range inside the reservation.
pub const Range = struct { off: usize, len: usize };

/// The loader's virtual-memory entries, looked up once; null keeps the plain alloc path.
fn vmemApi(g: *ze.Gpu) ?ze.VmemApi {
    if (g.vmem_tried) return g.vmem_api;
    g.vmem_tried = true;
    var a: ze.VmemApi = undefined;
    inline for (@typeInfo(ze.VmemApi).@"struct".field_names, @typeInfo(ze.VmemApi).@"struct".field_types) |name, T| {
        @field(a, name) = g.lib.lookup(T, name) orelse return null;
    }
    g.vmem_api = a;
    return a;
}

pub const Buf = struct {
    g: *ze.Gpu,
    api: ze.VmemApi,
    va: *anyopaque,
    len: usize, // reserved bytes, page-aligned
    page: usize,
    chunk: usize, // commit unit, a multiple of page
    phys: std.AutoHashMapUnmanaged(u32, ze.H) = .empty, // chunk index -> physical handle
    gpa: std.mem.Allocator,

    fn at(b: *const Buf, off: usize) *anyopaque {
        return @ptrFromInt(@intFromPtr(b.va) + off);
    }

    /// Reserves `bytes` of device VA on `g`; null where the driver has no virtual-memory entries.
    pub fn reserve(g: *ze.Gpu, gpa: std.mem.Allocator, bytes: usize) Error!?Buf {
        const api = vmemApi(g) orelse return null;
        if (bytes == 0) return error.Invalid;
        var page: usize = 0;
        try ze.check(api.zeVirtualMemQueryPageSize(g.context, g.device, bytes, &page));
        if (page == 0) return error.Invalid;
        const len = std.mem.alignForward(usize, bytes, page);
        var va: ?*anyopaque = null;
        try ze.check(api.zeVirtualMemReserve(g.context, null, len, &va));
        const base = va orelse return error.Invalid;
        errdefer _ = api.zeVirtualMemFree(g.context, base, len);
        const chunk = std.mem.alignForward(usize, @max(page, chunk_floor), page);
        return .{
            .g = g,
            .api = api,
            .va = base,
            .len = len,
            .page = page,
            .chunk = chunk,
            .gpa = gpa,
        };
    }

    /// The device pointer kernels and copies use; valid for the whole reservation.
    pub fn ptr(b: *const Buf) *anyopaque {
        return b.va;
    }

    /// Commits every chunk touching `[off, off + len)`; committed chunks are kept.
    pub fn ensure(b: *Buf, off: usize, len: usize) Error!void {
        if (len == 0) return;
        if (off > b.len or len > b.len - off) return error.Invalid;
        const first = off / b.chunk;
        const last = (off + len + b.chunk - 1) / b.chunk;
        var i = first;
        while (i < last) : (i += 1) {
            const ci: u32 = @intCast(i);
            if (b.phys.contains(ci)) continue;
            const pos = i * b.chunk;
            const n = @min(b.chunk, b.len - pos);
            var h: ze.H = null;
            var desc: ze.PhysicalMemDesc = .{ .size = n };
            try ze.check(b.api.zePhysicalMemCreate(b.g.context, b.g.device, &desc, &h));
            const phys = h orelse return error.Invalid;
            const rc = b.api.zeVirtualMemMap(b.g.context, b.at(pos), n, phys, 0, ze.mem_access_readwrite);
            if (rc != 0) {
                _ = b.api.zePhysicalMemDestroy(b.g.context, phys);
                std.debug.print("Level Zero : 0x{x}\n", .{rc});
                return error.ZeFailed;
            }
            b.phys.put(b.gpa, ci, phys) catch {
                _ = b.api.zeVirtualMemUnmap(b.g.context, b.at(pos), n);
                _ = b.api.zePhysicalMemDestroy(b.g.context, phys);
                return error.OutOfMemory;
            };
        }
    }

    /// Releases chunks lying entirely inside `[off, off + len)`; straddlers stay committed.
    pub fn release(b: *Buf, off: usize, len: usize) void {
        if (len == 0) return;
        const end = off + len;
        var dead = std.ArrayList(u32).empty;
        defer dead.deinit(b.gpa);
        var it = b.phys.iterator();
        while (it.next()) |e| {
            const pos = @as(usize, e.key_ptr.*) * b.chunk;
            const n = @min(b.chunk, b.len - pos);
            if (pos >= off and pos + n <= end) dead.append(b.gpa, e.key_ptr.*) catch continue;
        }
        for (dead.items) |i| {
            const h = b.phys.get(i) orelse continue;
            const pos = @as(usize, i) * b.chunk;
            const n = @min(b.chunk, b.len - pos);
            _ = b.api.zeVirtualMemUnmap(b.g.context, b.at(pos), n);
            _ = b.api.zePhysicalMemDestroy(b.g.context, h);
            _ = b.phys.remove(i);
        }
    }

    /// Unmaps every chunk and frees the reservation.
    pub fn deinit(b: *Buf) void {
        var it = b.phys.iterator();
        while (it.next()) |e| {
            const pos = @as(usize, e.key_ptr.*) * b.chunk;
            const n = @min(b.chunk, b.len - pos);
            _ = b.api.zeVirtualMemUnmap(b.g.context, b.at(pos), n);
            _ = b.api.zePhysicalMemDestroy(b.g.context, e.value_ptr.*);
        }
        b.phys.deinit(b.gpa);
        _ = b.api.zeVirtualMemFree(b.g.context, b.va, b.len);
        b.* = undefined;
    }
};
