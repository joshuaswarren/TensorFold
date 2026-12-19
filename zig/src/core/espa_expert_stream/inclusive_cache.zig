//! Inclusive GPU <= Host <= SSD expert cache with 1-anchor-slot/layer eviction and Eq. 2 decode overlap.

const std = @import("std");
const aligned_row = @import("aligned_row.zig");

pub const CacheError = error{
    InvalidCapacity,
    InvalidRowSize,
    InvalidAnchorPolicy,
    RequestExceedsGpuSlots,
    GpuPoolExhausted,
    HostPoolExhausted,
    NotResident,
    OutOfMemory,
};

pub const ExpertKey = struct {
    layer: u32,
    expert: u32,

    pub fn eql(a: ExpertKey, b: ExpertKey) bool {
        return a.layer == b.layer and a.expert == b.expert;
    }
};

pub const Config = struct {
    gpu_slots: usize,
    host_slots: usize,
    row_bytes: u64,
    anchor_per_layer: u8 = 1,
    unified_memory: bool = false,

    pub fn validate(self: Config) CacheError!void {
        if (self.gpu_slots == 0 or self.host_slots == 0) return error.InvalidCapacity;
        if (self.row_bytes == 0 or self.row_bytes % aligned_row.page_align != 0) return error.InvalidRowSize;
        if (self.anchor_per_layer > 1) return error.InvalidAnchorPolicy;
    }
};

pub const HostSlot = struct {
    occupied: bool = false,
    key: ExpertKey = .{ .layer = 0, .expert = 0 },
    lru_tick: u64 = 0,
    gpu_resident: bool = false,
    inflight_h2d_refs: u32 = 0,
    step_pins: u32 = 0,
};

pub const GpuSlot = struct {
    occupied: bool = false,
    key: ExpertKey = .{ .layer = 0, .expert = 0 },
    lru_tick: u64 = 0,
    step_pins: u32 = 0,
};

pub const Stats = struct {
    gpu_hits: u64 = 0,
    host_hits: u64 = 0,
    ssd_misses: u64 = 0,
    gpu_evictions: u64 = 0,
    host_evictions: u64 = 0,
    d2h_bytes: u64 = 0,
    h2d_bytes: u64 = 0,
    ssd_read_bytes: u64 = 0,
    anchor_protections: u64 = 0,
    overlapped_steps: u64 = 0,
};

pub const DecodePlan = struct {
    layer: u32,
    gpu_hits: []u32,
    host_hits: []u32,
    ssd_misses: []u32,
    overlapped_h2d_with_ssd: bool,

    pub fn deinit(self: *DecodePlan, allocator: std.mem.Allocator) void {
        allocator.free(self.gpu_hits);
        allocator.free(self.host_hits);
        allocator.free(self.ssd_misses);
        self.* = undefined;
    }
};

/// Multi-layer inclusive GPU <= Host <= SSD expert cache without speculative prefetch or CPU fallback.
pub const InclusiveExpertCache = struct {
    allocator: std.mem.Allocator,
    gpu_slots: usize,
    host_slots: usize,
    row_bytes: u64,
    anchor_per_layer: u8,
    unified_memory: bool,
    gpu: []GpuSlot,
    host: []HostSlot,
    freq: std.AutoHashMapUnmanaged(ExpertKey, u64) = .empty,
    clock: u64 = 0,
    stats: Stats = .{},

    pub fn init(allocator: std.mem.Allocator, cfg: Config) CacheError!InclusiveExpertCache {
        try cfg.validate();
        const capped_gpu = @min(cfg.gpu_slots, cfg.host_slots);
        const gpu = try allocator.alloc(GpuSlot, capped_gpu);
        errdefer allocator.free(gpu);
        const host = try allocator.alloc(HostSlot, cfg.host_slots);
        errdefer allocator.free(host);
        @memset(gpu, .{});
        @memset(host, .{});
        return .{
            .allocator = allocator,
            .gpu_slots = capped_gpu,
            .host_slots = cfg.host_slots,
            .row_bytes = cfg.row_bytes,
            .anchor_per_layer = cfg.anchor_per_layer,
            .unified_memory = cfg.unified_memory,
            .gpu = gpu,
            .host = host,
        };
    }

    pub fn deinit(self: *InclusiveExpertCache) void {
        self.freq.deinit(self.allocator);
        self.allocator.free(self.gpu);
        self.allocator.free(self.host);
        self.* = undefined;
    }

    /// Classify unique routed experts into GPU hits, Host-only hits (pinned for H2D), and SSD misses.
    pub fn planDecodeStep(
        self: *InclusiveExpertCache,
        allocator: std.mem.Allocator,
        layer: u32,
        routed_experts: []const u32,
    ) CacheError!DecodePlan {
        var unique = std.ArrayList(u32).empty;
        defer unique.deinit(allocator);
        for (routed_experts) |e| {
            if (std.mem.indexOfScalar(u32, unique.items, e) == null) try unique.append(allocator, e);
        }
        std.sort.pdq(u32, unique.items, {}, std.sort.asc(u32));
        if (unique.items.len > self.gpu_slots) return error.RequestExceedsGpuSlots;

        var h1 = std.ArrayList(u32).empty;
        errdefer h1.deinit(allocator);
        var h2 = std.ArrayList(u32).empty;
        errdefer h2.deinit(allocator);
        var m = std.ArrayList(u32).empty;
        errdefer m.deinit(allocator);

        for (unique.items) |e| {
            const key = ExpertKey{ .layer = layer, .expert = e };
            try self.bumpAccess(key);
            if (self.findGpu(key)) |g_idx| {
                self.gpu[g_idx].lru_tick = self.clock;
                self.gpu[g_idx].step_pins += 1;
                if (self.findHost(key)) |h_idx| {
                    self.host[h_idx].lru_tick = self.clock;
                    self.host[h_idx].step_pins += 1;
                }
                try h1.append(allocator, e);
            } else if (self.findHost(key)) |h_idx| {
                self.host[h_idx].lru_tick = self.clock;
                self.host[h_idx].step_pins += 1;
                self.host[h_idx].inflight_h2d_refs += 1;
                try h2.append(allocator, e);
            } else {
                try m.append(allocator, e);
            }
        }

        const overlapped = h2.items.len > 0 and m.items.len > 0;
        self.stats.gpu_hits += h1.items.len;
        self.stats.host_hits += h2.items.len;
        self.stats.ssd_misses += m.items.len;
        if (overlapped) self.stats.overlapped_steps += 1;

        return .{
            .layer = layer,
            .gpu_hits = try h1.toOwnedSlice(allocator),
            .host_hits = try h2.toOwnedSlice(allocator),
            .ssd_misses = try m.toOwnedSlice(allocator),
            .overlapped_h2d_with_ssd = overlapped,
        };
    }

    /// Admit SSD-read misses into Host L2 while respecting GPU residency and in-flight H2D DMA pins.
    pub fn admitSsdMissesToHost(self: *InclusiveExpertCache, layer: u32, ssd_misses: []const u32) CacheError!void {
        for (ssd_misses) |e| {
            const key = ExpertKey{ .layer = layer, .expert = e };
            self.stats.ssd_read_bytes += self.row_bytes;
            if (self.findHost(key)) |h_idx| {
                self.host[h_idx].lru_tick = self.clock;
                self.host[h_idx].step_pins += 1;
                self.host[h_idx].inflight_h2d_refs += 1;
                continue;
            }
            const h_idx = try self.allocHostSlot();
            self.host[h_idx] = .{
                .occupied = true,
                .key = key,
                .lru_tick = self.clock,
                .gpu_resident = false,
                .inflight_h2d_refs = 1,
                .step_pins = 1,
            };
        }
    }

    /// Complete H2D transfers into GPU L1 (metadata-only GPU eviction, 0 D2H traffic) and drop DMA refs.
    pub fn completeH2dToGpu(self: *InclusiveExpertCache, layer: u32, transferred: []const u32) CacheError!void {
        for (transferred) |e| {
            const key = ExpertKey{ .layer = layer, .expert = e };
            const h_idx = self.findHost(key) orelse return error.NotResident;
            if (self.host[h_idx].inflight_h2d_refs > 0) self.host[h_idx].inflight_h2d_refs -= 1;
            if (!self.unified_memory) self.stats.h2d_bytes += self.row_bytes;
            if (self.findGpu(key)) |g_idx| {
                self.gpu[g_idx].lru_tick = self.clock;
                self.gpu[g_idx].step_pins += 1;
                self.host[h_idx].gpu_resident = true;
                continue;
            }
            const g_idx = try self.allocGpuSlot();
            self.gpu[g_idx] = .{
                .occupied = true,
                .key = key,
                .lru_tick = self.clock,
                .step_pins = 1,
            };
            self.host[h_idx].gpu_resident = true;
        }
    }

    /// Release step pins once GPU compute on this step or wave finishes.
    pub fn releaseStepPins(self: *InclusiveExpertCache, layer: u32, experts: []const u32) void {
        for (experts) |e| {
            const key = ExpertKey{ .layer = layer, .expert = e };
            if (self.findGpu(key)) |g_idx| {
                if (self.gpu[g_idx].step_pins > 0) self.gpu[g_idx].step_pins -= 1;
            }
            if (self.findHost(key)) |h_idx| {
                if (self.host[h_idx].step_pins > 0) self.host[h_idx].step_pins -= 1;
            }
        }
    }

    pub fn isGpuResident(self: *const InclusiveExpertCache, layer: u32, expert: u32) bool {
        return self.findGpu(.{ .layer = layer, .expert = expert }) != null;
    }

    pub fn isHostResident(self: *const InclusiveExpertCache, layer: u32, expert: u32) bool {
        return self.findHost(.{ .layer = layer, .expert = expert }) != null;
    }

    /// Verify strict inclusion (`GPU <= Host`), zero D2H traffic, and clean flag consistency.
    pub fn assertInvariants(self: *const InclusiveExpertCache) void {
        std.debug.assert(self.gpu_slots <= self.host_slots);
        std.debug.assert(self.stats.d2h_bytes == 0);
        var gpu_count: usize = 0;
        for (self.gpu) |gs| {
            if (!gs.occupied) continue;
            gpu_count += 1;
            const h_idx = self.findHost(gs.key) orelse unreachable;
            std.debug.assert(self.host[h_idx].gpu_resident);
        }
        var flagged_count: usize = 0;
        for (self.host) |hs| {
            if (!hs.occupied or !hs.gpu_resident) continue;
            flagged_count += 1;
            std.debug.assert(self.findGpu(hs.key) != null);
        }
        std.debug.assert(gpu_count == flagged_count);
    }

    fn bumpAccess(self: *InclusiveExpertCache, key: ExpertKey) !void {
        self.clock += 1;
        const gop = try self.freq.getOrPut(self.allocator, key);
        if (!gop.found_existing) gop.value_ptr.* = 0;
        gop.value_ptr.* += 1;
    }

    fn findGpu(self: *const InclusiveExpertCache, key: ExpertKey) ?usize {
        for (self.gpu, 0..) |gs, i| {
            if (gs.occupied and ExpertKey.eql(gs.key, key)) return i;
        }
        return null;
    }

    fn findHost(self: *const InclusiveExpertCache, key: ExpertKey) ?usize {
        for (self.host, 0..) |hs, i| {
            if (hs.occupied and ExpertKey.eql(hs.key, key)) return i;
        }
        return null;
    }

    fn isGpuLayerAnchor(self: *const InclusiveExpertCache, candidate_idx: usize) bool {
        if (self.anchor_per_layer == 0) return false;
        const cand = self.gpu[candidate_idx];
        const cand_freq = self.freq.get(cand.key) orelse 0;
        for (self.gpu, 0..) |other, i| {
            if (!other.occupied or i == candidate_idx or other.key.layer != cand.key.layer) continue;
            const other_freq = self.freq.get(other.key) orelse 0;
            if (other_freq > cand_freq or (other_freq == cand_freq and other.lru_tick > cand.lru_tick)) return false;
        }
        return true;
    }

    fn isHostLayerAnchor(self: *const InclusiveExpertCache, candidate_idx: usize) bool {
        if (self.anchor_per_layer == 0) return false;
        const cand = self.host[candidate_idx];
        const cand_freq = self.freq.get(cand.key) orelse 0;
        for (self.host, 0..) |other, i| {
            if (!other.occupied or i == candidate_idx or other.key.layer != cand.key.layer) continue;
            const other_freq = self.freq.get(other.key) orelse 0;
            if (other_freq > cand_freq or (other_freq == cand_freq and other.lru_tick > cand.lru_tick)) return false;
        }
        return true;
    }

    fn allocGpuSlot(self: *InclusiveExpertCache) CacheError!usize {
        for (self.gpu, 0..) |gs, i| {
            if (!gs.occupied) return i;
        }
        var best_non_anchor: ?usize = null;
        var best_any: ?usize = null;
        var skipped_anchor = false;
        for (self.gpu, 0..) |gs, i| {
            if (gs.step_pins > 0) continue;
            if (best_any == null or gs.lru_tick < self.gpu[best_any.?].lru_tick) best_any = i;
            if (self.isGpuLayerAnchor(i)) {
                skipped_anchor = true;
                continue;
            }
            if (best_non_anchor == null or gs.lru_tick < self.gpu[best_non_anchor.?].lru_tick) best_non_anchor = i;
        }
        const victim = best_non_anchor orelse best_any orelse return error.GpuPoolExhausted;
        if (best_non_anchor != null and skipped_anchor) self.stats.anchor_protections += 1;
        if (self.findHost(self.gpu[victim].key)) |h_idx| {
            self.host[h_idx].gpu_resident = false;
        }
        self.gpu[victim] = .{};
        self.stats.gpu_evictions += 1;
        return victim;
    }

    fn allocHostSlot(self: *InclusiveExpertCache) CacheError!usize {
        for (self.host, 0..) |hs, i| {
            if (!hs.occupied) return i;
        }
        if (self.selectHostVictim()) |victim| {
            self.host[victim] = .{};
            self.stats.host_evictions += 1;
            return victim;
        }
        const freed_gpu = self.allocGpuSlot() catch return error.HostPoolExhausted;
        _ = freed_gpu;
        const victim = self.selectHostVictim() orelse return error.HostPoolExhausted;
        self.host[victim] = .{};
        self.stats.host_evictions += 1;
        return victim;
    }

    fn selectHostVictim(self: *InclusiveExpertCache) ?usize {
        var best_non_anchor: ?usize = null;
        var best_any: ?usize = null;
        var skipped_anchor = false;
        for (self.host, 0..) |hs, i| {
            if (hs.gpu_resident or hs.inflight_h2d_refs > 0 or hs.step_pins > 0) continue;
            if (best_any == null or hs.lru_tick < self.host[best_any.?].lru_tick) best_any = i;
            if (self.isHostLayerAnchor(i)) {
                skipped_anchor = true;
                continue;
            }
            if (best_non_anchor == null or hs.lru_tick < self.host[best_non_anchor.?].lru_tick) best_non_anchor = i;
        }
        if (best_non_anchor != null and skipped_anchor) self.stats.anchor_protections += 1;
        return best_non_anchor orelse best_any;
    }
};
