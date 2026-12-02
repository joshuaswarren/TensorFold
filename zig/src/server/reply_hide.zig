const std = @import("std");
const reply_text = @import("reply_text.zig");
const reply_code = @import("reply_code.zig");
const Allocator = std.mem.Allocator;

/// (opener, closer) of a tool call's markup: Qwen's, Gemma 4's, DeepSeek-V4's DSML block, LFM2's, V4.1's spaced DSML.
pub const calls = [_][2][]const u8{
    .{ "<tool_call>", "</tool_call>" },
    .{ "<|tool_call>", "<tool_call|>" },
    .{ "<\u{ff5c}DSML\u{ff5c}tool_calls>", "</\u{ff5c}DSML\u{ff5c}tool_calls>" },
    .{ "<|tool_call_start|>", "<|tool_call_end|>" },
    .{ "<\u{ff5c}DSML\u{ff5c} calls>", "</\u{ff5c}DSML\u{ff5c} calls>" },
    .{ "<｜DSML｜function_calls>", "</｜DSML｜function_calls>" },
};
/// Each opener's payload lead: Gemma 4's ``call:`` (26B: ``:``), DSML's invoke; the other openers have none.
const leads = [calls.len][]const []const u8{ &.{}, &.{ "call:", ":" }, &.{"<\u{ff5c}DSML\u{ff5c}invoke"}, &.{}, &.{"<\u{ff5c}DSML\u{ff5c} invoke"}, &.{"<｜DSML｜invoke"} };

/// The call openers a stream watches for, with their payload leads.
pub const Openers = struct { calls: []const [2][]const u8, leads: []const []const []const u8 };
pub const shared_openers: Openers = .{ .calls = &calls, .leads = &leads };
/// MiniMax-M3's servers also watch for its own block, which tool_minimax.zig rewrites as DSML once it closes.
const mm_calls = calls ++ [_][2][]const u8{.{ "]<]minimax[>[<tool_call>", "]<]minimax[>[</tool_call>" }};
const mm_leads = leads ++ [_][]const []const u8{&.{}};
const mm_openers: Openers = .{ .calls = &mm_calls, .leads = &mm_leads };

/// The openers for a server's markers: MiniMax-M3's block only where the markers are MiniMax-M3's.
pub fn openersOf(m: reply_text.Markers) Openers {
    return if (std.mem.eql(u8, m.close, reply_text.mm_markers.close)) mm_openers else shared_openers;
}

/// Whether the text after an opener is a call's payload, may still become one, or is prose that names the opener.
pub fn payloadOf(rest: []const u8, o: Openers, which: usize, finished: bool) enum { call, wait, prose } {
    if (o.leads[which].len == 0) return .call;
    const body = std.mem.trimStart(u8, rest, " \t\r\n");
    for (o.leads[which]) |lead| if (std.mem.startsWith(u8, body, lead)) return .call;
    if (!finished) for (o.leads[which]) |lead| if (std.mem.startsWith(u8, lead, body)) return .wait;
    return .prose;
}

/// Hides tool-call blocks and partial opening tags while streaming, so calls arrive as deltas instead.
pub fn hideToolCalls(a: Allocator, text: []const u8, finished: bool) Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    return hideInto(a, &out, text, finished, false, shared_openers);
}

/// ``hideIntoScan``'s scan state across chunks; ``epoch`` bumps when ``pos`` moves, so the prefix holds.
pub const HideScan = struct {
    pos: usize = 0,
    search: usize = 0,
    code: reply_code.Scanner = .{},
    next: [mm_calls.len]?usize = undefined, // each opener's next hit, or none found under ``from``
    from: [mm_calls.len]usize = undefined, // each opener's next hit cannot begin before here
    close_from: usize = 0,
    defer_at: usize = 0, // a hit the code scanner skipped: its skip end can move while its span stays open
    defer_which: u8 = 0,
    deferred: bool = false,
    epoch: usize = 0,
    seeded: bool = false,
};

/// ``hideToolCalls`` into ``out`` (cleared first) for openers ``o``; text without a call block is a slice of ``text``.
pub fn hideInto(a: Allocator, out: *std.ArrayList(u8), text: []const u8, finished: bool, defer_closed: bool, o: Openers) Allocator.Error![]const u8 {
    var scan: HideScan = .{};
    return hideIntoScan(a, out, text, finished, defer_closed, o, &scan);
}

/// ``hideInto`` resuming from ``scan``: text must only have grown since the scan's last call.
pub fn hideIntoScan(a: Allocator, out: *std.ArrayList(u8), text: []const u8, finished: bool, defer_closed: bool, o: Openers, s: *HideScan) Allocator.Error![]const u8 {
    out.clearRetainingCapacity();
    var pos: usize = s.pos;
    var search: usize = s.search;
    var code: reply_code.Scanner = s.code;
    const next = s.next[0..o.calls.len];
    const from = s.from[0..o.calls.len];
    if (!s.seeded) {
        s.seeded = true;
        @memset(next, null);
        @memset(from, 0);
    }
    while (true) {
        var start: ?usize = null;
        var which: usize = 0;
        var st: reply_code.Status = undefined;
        var checked = false;
        if (s.deferred) {
            // the skipped hit's region can grow: it is classified again each call, as a fresh scan does
            s.deferred = false;
            st = code.check(text, s.defer_at, finished);
            if (st == .skip) {
                s.deferred = code.open_kind != .none; // a closed span's end cannot move again
                search = st.skip;
            } else {
                start = s.defer_at;
                which = s.defer_which;
                checked = true;
            }
        }
        if (start == null) for (o.calls, next, from, 0..) |c, *n, *f, i| {
            if (n.* != null and n.*.? < search) n.* = null;
            if (n.* == null) {
                // ``f``: where this opener's next hit can begin, past a hit, or a miss's boundary tail.
                n.* = reply_text.findTag(text, @max(search, f.*), c[0]);
                f.* = if (n.*) |hit| hit + 1 else text.len -| (c[0].len - 1);
            }
            if (n.*) |at| if (start == null or at < start.?) {
                start = at;
                which = i;
            };
        };
        if (start == null) {
            const tail = text[@min(text.len, pos)..];
            var held: usize = 0;
            if (!finished) {
                const rest = text[@min(text.len, @max(pos, search))..];
                for (o.calls) |c| held = @max(held, reply_text.partialTag(rest, c[0]));
            }
            s.pos = pos;
            s.search = search;
            s.code = code;
            if (pos == 0) return text[0 .. text.len - held];
            try out.appendSlice(a, tail[0 .. tail.len - held]);
            return out.items;
        }
        if (!checked) st = code.check(text, start.?, finished);
        if (st == .skip) {
            s.deferred = code.open_kind != .none;
            s.defer_at = start.?;
            s.defer_which = @intCast(which);
            search = st.skip;
            continue;
        }
        const after = start.? + o.calls[which][0].len;
        switch (if (st == .pending) .wait else payloadOf(text[after..], o, which, finished)) {
            .call => {},
            .wait => {
                s.pos = pos;
                s.search = search;
                s.code = code;
                if (pos == 0) return text[0..start.?];
                try out.appendSlice(a, text[pos..start.?]);
                return out.items;
            },
            .prose => {
                search = after;
                continue;
            },
        }
        try out.appendSlice(a, text[pos..start.?]);
        const close = o.calls[which][1];
        const end = reply_text.findTag(text, @max(after, s.close_from -| (close.len - 1)), close) orelse {
            s.close_from = text.len;
            // a finished reply's envelope that never closed is text, as tool_parse.parse keeps it in the content
            if (finished) try out.appendSlice(a, text[start.?..]);
            s.pos = pos;
            s.search = search;
            s.code = code;
            return out.items;
        };
        s.close_from = end;
        // Final parsing may retain this envelope, so later prose must not overtake it.
        if (defer_closed) {
            s.pos = pos;
            s.search = search;
            s.code = code;
            return out.items;
        }
        pos = end + close.len;
        search = pos;
        code.jumpTo(pos);
        s.close_from = 0;
        s.deferred = false;
        s.epoch += 1;
    }
}

test "hideIntoScan equals hideInto on every growing prefix" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var out1: std.ArrayList(u8) = .empty;
    var out2: std.ArrayList(u8) = .empty;
    const replies = [_][]const u8{
        "<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"q\": \"a\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"q\": \"b\"}}\n</tool_call>",
        "note. <tool_call>\n{\"name\": \"x\", \"arguments\": {\"p\": 1}}\n</tool_call> tail <tool_call>\n{\"name\": \"y\"}\n</tool_call> done",
        "Example:\n```xml\n<tool_call>\n{\"name\": \"x\"}\n</tool_call>\n```\nthen prose <tool_call>\n{\"name\": \"x\"}\n</tool_call>",
        "one `tick` then <tool_call>\n{\"name\": \"x\"}\n</tool_call> end `a` more",
        "<\u{ff5c}DSML\u{ff5c}tool_calls>\n<\u{ff5c}DSML\u{ff5c}invoke name=\"x\">\n<\u{ff5c}DSML\u{ff5c}parameter name=\"p\" string=\"true\">v</\u{ff5c}DSML\u{ff5c}parameter>\n</\u{ff5c}DSML\u{ff5c}invoke>\n</\u{ff5c}DSML\u{ff5c}tool_calls> tail",
        "pre <tool_call>call:x{abc}</tool_call> mid <tool_call>call:y{def}</tool_call> post",
        "text with a near miss <tool_cal and a partial <\u{ff5c}DSML\u{ff5c}tool_c tail",
    };
    for (replies) |reply| {
        var scan: HideScan = .{};
        for (1..reply.len + 1) |n| {
            const got = try hideIntoScan(a, &out1, reply[0..n], false, true, shared_openers, &scan);
            const want = try hideInto(a, &out2, reply[0..n], false, true, shared_openers);
            std.testing.expectEqualStrings(want, got) catch |e| {
                std.debug.print("diverged at len {d} of reply {d}\nwant: '{s}'\ngot:  '{s}'\n", .{ n, reply.len, want, got });
                return e;
            };
        }
        // the finish path runs the same scan one last time with ``finished`` on
        const got = try hideIntoScan(a, &out1, reply, true, true, shared_openers, &scan);
        const want = try hideInto(a, &out2, reply, true, true, shared_openers);
        try std.testing.expectEqualStrings(want, got);
    }
    // MiniMax markers watch their own opener too: the same equivalence under mm_openers
    const mm_reply = "x ]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"x\">v]<]minimax[>[</invoke>]<]minimax[>[</tool_call> tail";
    var scan: HideScan = .{};
    for (1..mm_reply.len + 1) |n| {
        const got = try hideIntoScan(a, &out1, mm_reply[0..n], false, true, mm_openers, &scan);
        const want = try hideInto(a, &out2, mm_reply[0..n], false, true, mm_openers);
        try std.testing.expectEqualStrings(want, got);
    }
}
