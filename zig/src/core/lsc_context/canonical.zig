//! Canonical JSON tool serialization, raw assistant replay checks, and frozen UTC timestamps for LSC.

const std = @import("std");

pub const max_json_depth: usize = 64;

pub const CanonicalError = error{
    InvalidJson,
    NonFiniteNumber,
    DepthExceeded,
    OutOfMemory,
};

pub const ReplayVerdict = union(enum) {
    byte_exact,
    drift: struct { first_diff_offset: usize },
};

/// Return the byte length of the longest common prefix shared by `a` and `b`.
pub fn longestCommonPrefixBytes(a: []const u8, b: []const u8) usize {
    const n = @min(a.len, b.len);
    var i: usize = 0;
    while (i < n and a[i] == b[i]) : (i += 1) {}
    return i;
}

/// Compare an emitted assistant reply against its replayed prompt bytes for byte-exact LSC compliance.
pub fn checkAssistantReplay(emitted_raw: []const u8, replayed_raw: []const u8) ReplayVerdict {
    const lcp = longestCommonPrefixBytes(emitted_raw, replayed_raw);
    if (lcp == emitted_raw.len and lcp == replayed_raw.len) return .byte_exact;
    return .{ .drift = .{ .first_diff_offset = lcp } };
}

/// Canonicalize a JSON payload with lexicographically sorted object keys and compact separators.
pub fn canonicalizeJson(allocator: std.mem.Allocator, input: []const u8) CanonicalError![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const parsed = std.json.parseFromSlice(std.json.Value, a, input, .{}) catch return error.InvalidJson;
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try writeCanonicalValue(allocator, a, &out, parsed.value, 0);
    return out.toOwnedSlice(allocator);
}

fn writeCanonicalValue(
    out_alloc: std.mem.Allocator,
    scratch: std.mem.Allocator,
    out: *std.ArrayList(u8),
    val: std.json.Value,
    depth: usize,
) CanonicalError!void {
    if (depth > max_json_depth) return error.DepthExceeded;
    switch (val) {
        .null => try out.appendSlice(out_alloc, "null"),
        .bool => |b| try out.appendSlice(out_alloc, if (b) "true" else "false"),
        .integer => |i| try out.print(out_alloc, "{d}", .{i}),
        .float => |f| {
            if (!std.math.isFinite(f)) return error.NonFiniteNumber;
            const norm: f64 = if (f == 0.0) 0.0 else f;
            try out.print(out_alloc, "{d}", .{norm});
        },
        .number_string => |s| {
            const parsed = std.fmt.parseFloat(f64, s) catch return error.InvalidJson;
            if (!std.math.isFinite(parsed)) return error.NonFiniteNumber;
            try out.appendSlice(out_alloc, s);
        },
        .string => |s| try writeJsonString(out_alloc, out, s),
        .array => |arr| {
            try out.append(out_alloc, '[');
            for (arr.items, 0..) |item, idx| {
                if (idx > 0) try out.append(out_alloc, ',');
                try writeCanonicalValue(out_alloc, scratch, out, item, depth + 1);
            }
            try out.append(out_alloc, ']');
        },
        .object => |obj| {
            const keys = try scratch.alloc([]const u8, obj.count());
            var it = obj.iterator();
            var k_idx: usize = 0;
            while (it.next()) |entry| : (k_idx += 1) keys[k_idx] = entry.key_ptr.*;
            std.sort.pdq([]const u8, keys, {}, struct {
                fn lessThan(_: void, lhs: []const u8, rhs: []const u8) bool {
                    return std.mem.order(u8, lhs, rhs) == .lt;
                }
            }.lessThan);
            try out.append(out_alloc, '{');
            for (keys, 0..) |k, idx| {
                if (idx > 0) try out.append(out_alloc, ',');
                try writeJsonString(out_alloc, out, k);
                try out.append(out_alloc, ':');
                try writeCanonicalValue(out_alloc, scratch, out, obj.get(k).?, depth + 1);
            }
            try out.append(out_alloc, '}');
        },
    }
}

fn writeJsonString(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |c| switch (c) {
        '"' => try out.appendSlice(allocator, "\\\""),
        '\\' => try out.appendSlice(allocator, "\\\\"),
        '\x08' => try out.appendSlice(allocator, "\\b"),
        '\x0c' => try out.appendSlice(allocator, "\\f"),
        '\n' => try out.appendSlice(allocator, "\\n"),
        '\r' => try out.appendSlice(allocator, "\\r"),
        '\t' => try out.appendSlice(allocator, "\\t"),
        0x00...0x07, 0x0b, 0x0e...0x1f => try out.print(allocator, "\\u{x:0>4}", .{c}),
        else => try out.append(allocator, c),
    };
    try out.append(allocator, '"');
}

/// Immutable per-conversation UTC timestamp preventing live clock drift from busting KV prefixes.
pub const FrozenClock = struct {
    frozen_unix_sec: i64,

    pub fn freeze(unix_sec: i64) !FrozenClock {
        if (unix_sec < 0) return error.InvalidTimestamp;
        return .{ .frozen_unix_sec = unix_sec };
    }

    /// Return the frozen Unix epoch seconds, ignoring any later wall-clock value.
    pub fn nowSeconds(self: FrozenClock, _: i64) i64 {
        return self.frozen_unix_sec;
    }

    /// Format the frozen UTC date as `YYYY-MM-DD`.
    pub fn formatUtcDate(self: FrozenClock, out: *[10]u8) void {
        const es = std.time.epoch.EpochSeconds{ .secs = @intCast(self.frozen_unix_sec) };
        const yd = es.getEpochDay().calculateYearDay();
        const md = yd.calculateMonthDay();
        _ = std.fmt.bufPrint(out, "{d:0>4}-{d:0>2}-{d:0>2}", .{
            yd.year,
            md.month.numeric(),
            @as(u8, md.day_index) + 1,
        }) catch unreachable;
    }

    /// Format the frozen UTC timestamp as `YYYY-MM-DDTHH:MM:SSZ`.
    pub fn formatUtcIso(self: FrozenClock, out: *[20]u8) void {
        const es = std.time.epoch.EpochSeconds{ .secs = @intCast(self.frozen_unix_sec) };
        const yd = es.getEpochDay().calculateYearDay();
        const md = yd.calculateMonthDay();
        const ds = es.getDaySeconds();
        _ = std.fmt.bufPrint(out, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{
            yd.year,
            md.month.numeric(),
            @as(u8, md.day_index) + 1,
            ds.getHoursIntoDay(),
            ds.getMinutesIntoHour(),
            ds.getSecondsIntoMinute(),
        }) catch unreachable;
    }
};
