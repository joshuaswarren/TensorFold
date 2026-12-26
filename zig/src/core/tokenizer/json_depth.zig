//! How deep a JSON text nests, read before any parse: each level costs std.json a stack entry, and the steps a frame.
const std = @import("std");

/// Past this a tokenizer.json is refused; real ones nest a handful of levels, and the server's JSON stops here too.
pub const max_depth = 900;

const width = 16;
const Block = @Vector(width, u8);

/// Whether arrays and objects in `json` nest deeper than `limit`; brackets inside strings and escapes do not count.
pub fn deeperThan(json: []const u8, limit: usize) bool {
    // Each byte can add at most one level.
    if (json.len <= limit) return false;
    var depth: usize = 0;
    var in_string = false;
    var escaped = false;
    var i: usize = 0;
    while (json.len - i >= width) : (i += width) {
        const block: Block = json[i..][0..width].*;
        var events: u16 = match(block, '"') | match(block, '\\') |
            match(block, '[') | match(block, '{') | match(block, ']') | match(block, '}');
        if (comptime @import("builtin").cpu.arch.endian() == .big) events = @bitReverse(events);
        if (escaped) {
            events &= ~@as(u16, 1);
            escaped = false;
        }
        while (events != 0) {
            const lane = @ctz(events);
            events &= events - 1;
            const ch = json[i + lane];
            if (in_string) {
                switch (ch) {
                    '"' => in_string = false,
                    '\\' => if (lane == width - 1) {
                        escaped = true;
                    } else {
                        events &= ~(@as(u16, 1) << @intCast(lane + 1));
                    },
                    else => {},
                }
                continue;
            }
            switch (ch) {
                '"' => in_string = true,
                '[', '{' => {
                    depth += 1;
                    if (depth > limit) return true;
                },
                ']', '}' => depth -|= 1,
                else => {},
            }
        }
    }
    return scanTail(json[i..], limit, depth, in_string, escaped);
}

inline fn match(block: Block, ch: u8) u16 {
    return @bitCast(block == @as(Block, @splat(ch)));
}

fn scanTail(json: []const u8, limit: usize, starting_depth: usize, starting_string: bool, starting_escape: bool) bool {
    var depth = starting_depth;
    var in_string = starting_string;
    var escaped = starting_escape;
    for (json) |ch| {
        if (in_string) {
            if (escaped) escaped = false else if (ch == '\\') escaped = true else if (ch == '"') in_string = false;
            continue;
        }
        switch (ch) {
            '"' => in_string = true,
            '[', '{' => {
                depth += 1;
                if (depth > limit) return true;
            },
            ']', '}' => depth -|= 1,
            else => {},
        }
    }
    return false;
}

test "nesting is counted outside strings only, escaped quotes included" {
    try std.testing.expect(!deeperThan("[[[]]]", 3));
    try std.testing.expect(deeperThan("[[[[]]]]", 3));
    try std.testing.expect(!deeperThan("[\"[[[[\\\"[[[[\"]", 1));
    try std.testing.expect(deeperThan("{\"a\":\"\\\\\",\"b\":[[]]}", 2));
}

test "byte count bounds nesting without changing the strict depth limit" {
    const opens: [max_depth + 1]u8 = @splat('[');
    try std.testing.expect(!deeperThan(opens[0..max_depth], max_depth));
    try std.testing.expect(deeperThan(&opens, max_depth));
}

test "block scanner matches scalar nesting at every alignment and truncation" {
    const cases = [_][]const u8{
        "}][[[{\"[ignored]\\\"[{\":\"\\\\\",\"a\":[{\"x\":[]}] }]]]",
        "[\"a\\\\\\\"{[😀]}\",\"abc\\z\",\"b\\\\\",{\"b\":[1.25e+9]}]",
        "{[[\"unterminated [text] \\",
    };
    var buf: [128]u8 = undefined;
    for (cases) |text| {
        for (0..width) |pad| {
            @memset(buf[0..pad], ' ');
            @memcpy(buf[pad..][0..text.len], text);
            for (0..pad + text.len + 1) |len| {
                for (0..9) |limit| {
                    const bytes = buf[0..len];
                    try std.testing.expectEqual(scanTail(bytes, limit, 0, false, false), deeperThan(bytes, limit));
                }
            }
        }
    }
}
