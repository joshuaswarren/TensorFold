//! Byte ranges that dispatches in the open command buffer have read or written since the last barrier.
const std = @import("std");

/// A byte range of one buffer, by handle.
pub const Range = struct { buffer: usize, start: u64, end: u64 };

const max_written = 256;
const max_read = 1024;

const Bounds = struct {
    present: u16 = 0,
    starts: [16]u64 = undefined,
    ends: [16]u64 = undefined,

    fn bucket(buffer: usize) u4 {
        return @truncate(buffer ^ (buffer >> 4) ^ (buffer >> 12));
    }

    fn add(b: *Bounds, ranges: []const Range) void {
        for (ranges) |r| {
            const i = bucket(r.buffer);
            const bit = @as(u16, 1) << i;
            if (b.present & bit == 0) {
                b.present |= bit;
                b.starts[i] = r.start;
                b.ends[i] = r.end;
            } else {
                b.starts[i] = @min(b.starts[i], r.start);
                b.ends[i] = @max(b.ends[i], r.end);
            }
        }
    }

    /// Colliding buffers can widen the bounds, but only the exact scan decides whether to wait.
    fn mightHit(b: *const Bounds, r: Range) bool {
        const i = bucket(r.buffer);
        return b.present & (@as(u16, 1) << i) != 0 and b.starts[i] < r.end and r.start < b.ends[i];
    }
};

pub const Hazards = struct {
    written: [max_written]Range = undefined,
    read: [max_read]Range = undefined,
    n_written: usize = 0,
    n_read: usize = 0,
    write_bounds: Bounds = .{},
    read_bounds: Bounds = .{},
    /// A list ran out of room: the next dispatch waits, which covers everything not tracked.
    full: bool = false,

    pub fn clear(h: *Hazards) void {
        h.n_written = 0;
        h.n_read = 0;
        h.write_bounds.present = 0;
        h.read_bounds.present = 0;
        h.full = false;
    }

    pub fn empty(h: *const Hazards) bool {
        return h.n_written == 0 and h.n_read == 0 and !h.full;
    }

    /// True when a dispatch that reads `reads` and writes `writes` must wait for the dispatches tracked so far.
    pub fn conflicts(h: *const Hazards, reads: []const Range, writes: []const Range) bool {
        if (h.full) return true;
        for (reads) |r| if (h.write_bounds.mightHit(r) and hits(h.written[0..h.n_written], r)) return true;
        for (writes) |w| {
            if (h.write_bounds.mightHit(w) and hits(h.written[0..h.n_written], w)) return true;
            if (h.read_bounds.mightHit(w) and hits(h.read[0..h.n_read], w)) return true;
        }
        return false;
    }

    /// Tracks a dispatch that has been recorded without a barrier after it.
    pub fn add(h: *Hazards, reads: []const Range, writes: []const Range) void {
        if (h.n_read + reads.len > max_read or h.n_written + writes.len > max_written) {
            h.full = true;
            return;
        }
        @memcpy(h.read[h.n_read..][0..reads.len], reads);
        h.n_read += reads.len;
        @memcpy(h.written[h.n_written..][0..writes.len], writes);
        h.n_written += writes.len;
        h.read_bounds.add(reads);
        h.write_bounds.add(writes);
    }
};

fn hits(tracked: []const Range, r: Range) bool {
    for (tracked) |t| if (t.buffer == r.buffer and t.start < r.end and r.start < t.end) return true;
    return false;
}

const testing = std.testing;

fn span(buffer: usize, start: u64, end: u64) Range {
    return .{ .buffer = buffer, .start = start, .end = end };
}

test "a read of earlier writes, or a write over earlier reads or writes, waits; reads beside reads and other ranges do not" {
    var h: Hazards = .{};
    h.add(&.{span(1, 0, 64)}, &.{span(2, 0, 32)});
    try testing.expect(h.conflicts(&.{span(2, 16, 48)}, &.{}));
    try testing.expect(h.conflicts(&.{}, &.{span(2, 31, 40)}));
    try testing.expect(h.conflicts(&.{}, &.{span(1, 63, 80)}));
    try testing.expect(!h.conflicts(&.{span(1, 0, 64)}, &.{span(3, 0, 8)}));
    try testing.expect(!h.conflicts(&.{span(2, 32, 64)}, &.{span(1, 64, 128)}));
    try testing.expect(!h.conflicts(&.{span(4, 0, 64)}, &.{span(5, 0, 32)}));
}

test "hazard bounds preserve exact checks for colliding buffers, holes and touching edges" {
    var h: Hazards = .{};
    const a: usize = 1;
    const collision: usize = 0x101;
    try testing.expectEqual(Bounds.bucket(a), Bounds.bucket(collision));
    h.add(&.{span(a, 128, 256)}, &.{ span(a, 0, 16), span(a, 32, 64), span(collision, 64, 128) });
    try testing.expect(!h.conflicts(&.{span(a, 16, 32)}, &.{}));
    try testing.expect(!h.conflicts(&.{span(collision, 32, 64)}, &.{}));
    try testing.expect(h.conflicts(&.{span(a, 8, 9)}, &.{}));
    try testing.expect(h.conflicts(&.{}, &.{span(a, 192, 193)}));
    try testing.expect(!h.conflicts(&.{}, &.{span(a, 256, 320)}));
    h.clear();
    h.add(&.{span(collision, 256, 512)}, &.{span(a, 128, 192)});
    try testing.expect(!h.conflicts(&.{span(a, 8, 9)}, &.{span(a, 192, 193)}));
    try testing.expect(h.conflicts(&.{}, &.{span(collision, 511, 512)}));
}

test "a barrier clears the tracked ranges, and a full list makes the next dispatch wait" {
    var h: Hazards = .{};
    h.add(&.{}, &.{span(1, 0, 8)});
    try testing.expect(h.conflicts(&.{span(1, 0, 8)}, &.{}));
    h.clear();
    try testing.expect(!h.conflicts(&.{span(1, 0, 8)}, &.{}));
    var i: u64 = 0;
    while (i < 300) : (i += 1) h.add(&.{}, &.{span(1, i * 8, i * 8 + 8)});
    try testing.expect(h.conflicts(&.{span(9, 0, 8)}, &.{}));
    h.clear();
    try testing.expect(!h.conflicts(&.{span(9, 0, 8)}, &.{}));
}
