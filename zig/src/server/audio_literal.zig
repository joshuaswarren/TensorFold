//! Hide literal audio prefixes from template parsing, then restore their bytes as ordinary request text.
const std = @import("std");
const json = @import("json");
const mt = @import("model_text.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub const View = struct {
    messages: Value,
    locator: []const u8,
    marker: ?[]const u8 = null,

    pub fn restore(v: View, a: Allocator, rendered: mt.Rendered) !mt.Rendered {
        const marker = v.marker orelse return rendered;
        if (marker.len == 0) return error.Template;
        var starts: std.ArrayList(usize) = .empty;
        defer starts.deinit(a);
        var from: usize = 0;
        while (std.mem.indexOfPos(u8, rendered.text, from, marker)) |at| {
            var plain = false;
            for (rendered.spans) |p| if (p[0] <= at and p[1] >= at + marker.len) {
                plain = true;
                break;
            };
            if (!plain) return error.Template;
            try starts.append(a, at);
            from = at + marker.len;
        }
        if (starts.items.len == 0) return rendered;
        const map: Replacement = .{ .starts = starts.items, .before = marker.len, .after = v.locator.len };
        const spans = try a.alloc(mt.Span, rendered.spans.len);
        errdefer a.free(spans);
        for (rendered.spans, spans) |p, *out| out.* = .{ try map.position(p[0]), try map.position(p[1]) };
        const segments = try a.alloc(mt.Segment, rendered.segments.len);
        errdefer a.free(segments);
        for (rendered.segments, segments) |p, *out| out.* = .{ .end = try map.position(p.end), .allow_special = p.allow_special };
        return .{ .text = try map.copy(a, rendered.text, v.locator), .spans = spans, .segments = segments };
    }
};

const Replacement = struct {
    starts: []const usize,
    before: usize,
    after: usize,

    fn position(m: Replacement, pos: usize) error{Template}!usize {
        var lo: usize = 0;
        var hi = m.starts.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (m.starts[mid] < pos) lo = mid + 1 else hi = mid;
        }
        if (lo != 0 and pos - m.starts[lo - 1] < m.before) return error.Template;
        return pos - lo * m.before + lo * m.after;
    }

    fn copy(m: Replacement, a: Allocator, text: []const u8, literal: []const u8) ![]u8 {
        const inserted = std.math.mul(usize, m.starts.len, m.after) catch return error.OutOfMemory;
        const len = std.math.add(usize, text.len - m.starts.len * m.before, inserted) catch return error.OutOfMemory;
        const out = try a.alloc(u8, len);
        var from: usize = 0;
        var written: usize = 0;
        for (m.starts) |at| {
            const plain = text[from..at];
            @memcpy(out[written..][0..plain.len], plain);
            written += plain.len;
            @memcpy(out[written..][0..literal.len], literal);
            written += literal.len;
            from = at + m.before;
        }
        @memcpy(out[written..], text[from..]);
        return out;
    }
};

fn contains(v: Value, needle: []const u8) bool {
    return switch (v) {
        .string => |s| std.mem.indexOf(u8, s, needle) != null,
        .array => |list| blk: {
            for (list) |item| if (contains(item, needle)) break :blk true;
            break :blk false;
        },
        .object => |o| blk: {
            for (o.keys(), o.values()) |key, item| if (std.mem.indexOf(u8, key, needle) != null or contains(item, needle)) break :blk true;
            break :blk false;
        },
        else => false,
    };
}

fn replace(a: Allocator, content: Value, locator: []const u8, marker: []const u8) !Value {
    if (content == .string) return .{ .string = try std.mem.replaceOwned(u8, a, content.string, locator, marker) };
    if (content != .array) return content;
    const parts = try a.dupe(Value, content.array);
    for (parts) |*p| if (p.typeIs("text")) {
        const text = p.get("text") orelse continue;
        const o = try json.copyObject(a, p.object);
        try o.put(a, "text", try replace(a, text, locator, marker));
        p.* = .{ .object = o };
    };
    return .{ .array = parts };
}

pub fn prepare(a: Allocator, messages: Value, locator: []const u8, text: mt.Text, options: mt.RenderOptions) !View {
    var out: View = .{ .messages = messages, .locator = locator };
    if (locator.len == 0 or messages != .array or !contains(messages, locator)) return out;
    var serial: usize = 0;
    const marker = while (true) : (serial += 1) {
        const candidate = try std.fmt.allocPrint(a, "___{d:0>16}___", .{serial});
        var collision = contains(messages, candidate) or contains(options.tools orelse .null, candidate) or
            contains(options.tool_choice orelse .null, candidate) or contains(options.response_format orelse .null, candidate) or
            contains(options.hidden_tools orelse .null, candidate) or std.mem.indexOf(u8, text.templateSource(), candidate) != null;
        if (text.templateParts()) |parts| for (parts) |part| {
            collision = collision or std.mem.indexOf(u8, part, candidate) != null;
        };
        if (!collision) break candidate;
        a.free(candidate);
    };
    const list = try a.dupe(Value, messages.array);
    for (list) |*m| {
        const content = m.get("content") orelse continue;
        const o = try json.copyObject(a, m.object);
        try o.put(a, "content", try replace(a, content, locator, marker));
        m.* = .{ .object = o };
    }
    out.messages = .{ .array = list };
    out.marker = marker;
    return out;
}

test "audio literal restore keeps adjacent marker edges and outside spans distinct" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const view: View = .{ .messages = .null, .locator = "<a>", .marker = "_mark_" };
    const rendered: mt.Rendered = .{
        .text = "A_mark__mark_Z",
        .spans = &.{ .{ 1, 7 }, .{ 7, 13 } },
        .segments = &.{ .{ .end = 1, .allow_special = true }, .{ .end = 7, .allow_special = false }, .{ .end = 13, .allow_special = false }, .{ .end = 14, .allow_special = true } },
    };
    const actual = try view.restore(a, rendered);
    try t.expectEqualStrings("A<a><a>Z", actual.text);
    try t.expectEqualSlices(mt.Span, &.{ .{ 1, 4 }, .{ 4, 7 } }, actual.spans);
    for (actual.segments, [_]usize{ 1, 4, 7, 8 }, rendered.segments) |s, end, original| {
        try t.expectEqual(end, s.end);
        try t.expectEqual(original.allow_special, s.allow_special);
    }
    var split = rendered;
    split.spans = &.{ .{ 1, 5 }, .{ 5, 13 } };
    try t.expectError(error.Template, view.restore(a, split));
    split = rendered;
    split.segments = &.{.{ .end = 8, .allow_special = false }};
    try t.expectError(error.Template, view.restore(a, split));
}
