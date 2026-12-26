//! A tool call's arguments that max_tokens cut, closed as far as written: a whole Messages reply needs an input object.
const std = @import("std");
const json = @import("json");
const Allocator = std.mem.Allocator;
const Value = json.Value;

const max_depth = 64;
const kept = 8; // the last points a cut may close at, newest first when tried

/// A place the text can be closed: its length, the closers it needs, a cut string to end first.
const Point = struct { len: usize, closers: [max_depth]u8 = undefined, n: usize = 0, string: bool = false };

/// `text`, a cut JSON object, closed where it parses: in its cut string value, else after its last whole member.
pub fn close(a: Allocator, text: []const u8) Allocator.Error!?Value {
    var stack: [max_depth]u8 = undefined;
    var keys: [max_depth]bool = undefined; // an object's next string is a key
    var depth: usize = 0;
    var in_string = false;
    var escape = false;
    var key_string = false;
    var ring: [kept]Point = undefined;
    var count: usize = 0;
    const start = std.mem.indexOfNone(u8, text, " \t\r\n") orelse return null;
    if (text[start] != '{') return null;
    var i = start;
    while (i < text.len) : (i += 1) {
        const ch = text[i];
        if (in_string) {
            if (escape) {
                escape = false;
            } else if (ch == '\\') {
                escape = true;
                continue;
            } else if (ch == '"') {
                in_string = false;
                if (!key_string) mark(&ring, &count, i + 1, stack[0..depth], false);
                continue;
            } else {
                const end = plainEnd(text, i + 1);
                if (!key_string) {
                    // No earlier cut in this run can survive the ring's last `kept` points.
                    const tail = @min(end - i, kept);
                    count += end - i - tail;
                    for (end - tail..end) |at| mark(&ring, &count, at + 1, stack[0..depth], true);
                }
                i = end - 1;
                continue;
            }
            if (!key_string) mark(&ring, &count, i + 1, stack[0..depth], true); // a cut escape or UTF-8 fails to parse
            continue;
        }
        switch (ch) {
            '{', '[' => {
                if (depth == max_depth) return null;
                stack[depth] = if (ch == '{') '}' else ']';
                keys[depth] = ch == '{';
                depth += 1;
                mark(&ring, &count, i + 1, stack[0..depth], false);
            },
            '}', ']' => {
                if (depth == 0) return null;
                depth -= 1;
                mark(&ring, &count, i + 1, stack[0..depth], false);
            },
            '"' => {
                in_string = true;
                key_string = depth > 0 and keys[depth - 1];
                if (!key_string) mark(&ring, &count, i + 1, stack[0..depth], true);
            },
            ':' => if (depth > 0) {
                keys[depth - 1] = false;
            },
            ',' => if (depth > 0) {
                mark(&ring, &count, i, stack[0..depth], false); // a whole member or element before it
                keys[depth - 1] = stack[depth - 1] == '}';
            },
            else => {},
        }
    }
    // Retries never lengthen the prefix, so the previous suffix never needs restoring.
    const longest = ring[(count - 1) % kept].len;
    const buf = try a.alloc(u8, longest + max_depth + 1);
    errdefer a.free(buf);
    @memcpy(buf[0..longest], text[0..longest]);
    for (0..@min(count, kept)) |tried| {
        const p = &ring[(count - 1 - tried) % kept];
        var end = p.len;
        if (p.string) {
            buf[end] = '"';
            end += 1;
        }
        for (0..p.n) |j| buf[end + j] = p.closers[p.n - 1 - j];
        switch (try json.parseText(a, buf[0 .. end + p.n])) {
            .ok => |v| if (v == .object) return v, // its strings may borrow buf
            .err => {},
        }
    }
    a.free(buf);
    return null;
}

fn plainEnd(text: []const u8, from: usize) usize {
    const Bytes = @Vector(16, u8);
    var i = from;
    while (text.len - i >= @sizeOf(Bytes)) : (i += @sizeOf(Bytes)) {
        const bytes: Bytes = text[i..][0..@sizeOf(Bytes)].*;
        const quote = bytes == @as(Bytes, @splat('"'));
        const slash = bytes == @as(Bytes, @splat('\\'));
        const hits = @select(bool, quote, quote, slash);
        if (std.simd.firstTrue(hits)) |at| return i + at;
    }
    return std.mem.findAnyPos(u8, text, i, "\"\\") orelse text.len;
}

fn mark(ring: *[kept]Point, count: *usize, len: usize, open: []const u8, string: bool) void {
    const p = &ring[count.* % kept];
    p.* = .{ .len = len, .n = open.len, .string = string };
    @memcpy(p.closers[0..open.len], open);
    count.* += 1;
}

fn expectClosed(want: ?[]const u8, text: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const got = try close(a, text);
    if (want == null) return std.testing.expect(got == null);
    try std.testing.expectEqualStrings(want.?, try json.stringify(a, got orelse return error.TestExpectedClosed, .{ .ascii = false, .compact = true }));
}

test "cut arguments close inside the cut string value, or after the last whole member" {
    try expectClosed("{\"path\":\"notes.txt\",\"content\":\"The history of\"}", "{\"path\": \"notes.txt\", \"content\": \"The history of");
    try expectClosed("{\"path\":\"notes.txt\"}", "{\"path\": \"notes.txt\", \"cont");
    try expectClosed("{\"path\":\"notes.txt\"}", "{\"path\": \"notes.txt\", \"content\":");
    try expectClosed("{\"path\":\"notes.txt\"}", "{\"path\": \"notes.txt\", \"n\": 12");
    try expectClosed("{\"a\":[1,{\"b\":\"x\"}]}", "{\"a\": [1, {\"b\": \"x\"}");
    try expectClosed("{\"a\":[1,2]}", "{\"a\": [1, 2, tr");
    try expectClosed("{\"s\":\"line\\n\"}", "{\"s\": \"line\\n\\");
    try expectClosed("{\"s\":\"x\"}", "{\"s\": \"x\\u00");
    try expectClosed("{}", "{");
    try expectClosed(null, "");
    try expectClosed(null, "[1, 2");
}

test "cut arguments keep the newest candidates across long runs and escape boundaries" {
    const key = "long_parameter_key_without_escapes";
    const text = "one ordinary run longer than sixteen bytes";
    const prefix = "{\"" ++ key ++ "\":[{\"text\":\"";
    const tail = "\"}]}";
    try expectClosed(prefix ++ text ++ tail, prefix ++ text);
    try expectClosed(prefix ++ text ++ tail, prefix ++ text ++ "\xe2\x98");
    try expectClosed(prefix ++ text ++ "\\n" ++ text ++ tail, prefix ++ text ++ "\\n" ++ text ++ "\\u00");
    try expectClosed(prefix ++ text ++ "\\\"" ++ text ++ tail, prefix ++ text ++ "\\\"" ++ text ++ tail);
    try expectClosed("{\"a\":1}", "{\"a\":1,\"" ++ key);
}
