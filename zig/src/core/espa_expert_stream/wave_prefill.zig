//! Demand-driven double-buffered alternating A/B wave prefill scheduler (ESPA/LUMI Appendix A.4).

const std = @import("std");

pub const WaveError = error{
    InvalidWaveSize,
    SlotGroupBusy,
    WaveNotActive,
    OutOfMemory,
};

pub const WaveSlice = struct {
    wave_idx: usize,
    slot_group: u1,
    start: usize,
    end: usize,
};

pub const WaveSchedule = struct {
    unique_experts: []u32,
    waves: []WaveSlice,
    wave_size: usize,

    pub fn deinit(self: *WaveSchedule, allocator: std.mem.Allocator) void {
        allocator.free(self.unique_experts);
        allocator.free(self.waves);
        self.* = undefined;
    }

    pub fn expertsOf(self: *const WaveSchedule, wave_idx: usize) []const u32 {
        const w = self.waves[wave_idx];
        return self.unique_experts[w.start..w.end];
    }
};

/// Partition only the chunk's routed unique experts into alternating A/B waves of size `<= wave_size`.
pub fn planChunkWaves(
    allocator: std.mem.Allocator,
    routed_indices: []const u32,
    gpu_slots: usize,
    requested_wave_size: ?usize,
) WaveError!WaveSchedule {
    if (gpu_slots == 0) return error.InvalidWaveSize;
    const default_half = @max(@as(usize, 1), gpu_slots / 2);
    const wave_size = if (requested_wave_size) |w| w else default_half;
    if (wave_size == 0 or wave_size > gpu_slots) return error.InvalidWaveSize;

    var unique = std.ArrayList(u32).empty;
    errdefer unique.deinit(allocator);
    for (routed_indices) |e| {
        if (std.mem.indexOfScalar(u32, unique.items, e) == null) try unique.append(allocator, e);
    }
    std.sort.pdq(u32, unique.items, {}, std.sort.asc(u32));

    var waves = std.ArrayList(WaveSlice).empty;
    errdefer waves.deinit(allocator);
    var offset: usize = 0;
    var w_idx: usize = 0;
    while (offset < unique.items.len) : (w_idx += 1) {
        const next_end = @min(offset + wave_size, unique.items.len);
        try waves.append(allocator, .{
            .wave_idx = w_idx,
            .slot_group = @intCast(w_idx & 1),
            .start = offset,
            .end = next_end,
        });
        offset = next_end;
    }

    return .{
        .unique_experts = try unique.toOwnedSlice(allocator),
        .waves = try waves.toOwnedSlice(allocator),
        .wave_size = wave_size,
    };
}

/// Alternating slot-group A/B fence preventing Wave `w + 2` from overwriting Wave `w`'s active compute slots.
pub const AlternatingFence = struct {
    group_busy: [2]bool = .{ false, false },
    group_wave: [2]?usize = .{ null, null },
    overlapped_loads: u64 = 0,
    completed_waves: u64 = 0,

    /// Acquire slot group `wave_idx % 2` for loading; refuses if prior wave on this group is still computing.
    pub fn beginLoad(self: *AlternatingFence, wave_idx: usize) WaveError!u1 {
        const g: u1 = @intCast(wave_idx & 1);
        if (self.group_busy[g]) return error.SlotGroupBusy;
        if (self.group_busy[1 - g]) self.overlapped_loads += 1;
        self.group_busy[g] = true;
        self.group_wave[g] = wave_idx;
        return g;
    }

    /// Release slot group `wave_idx % 2` after GPU compute on `wave_idx` finishes.
    pub fn finishCompute(self: *AlternatingFence, wave_idx: usize) WaveError!void {
        const g: u1 = @intCast(wave_idx & 1);
        if (!self.group_busy[g] or self.group_wave[g] != wave_idx) return error.WaveNotActive;
        self.group_busy[g] = false;
        self.group_wave[g] = null;
        self.completed_waves += 1;
    }
};
