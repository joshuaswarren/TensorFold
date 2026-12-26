//! Byte trie over added-token contents for leftmost-longest matching, like tokenizers' Aho-Corasick split.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Bytes = @Vector(16, u8);
const Prefix = struct {
    first: u8 = 0,
    second: ?u8 = null,

    fn filter(p: Prefix) Filter {
        return .{ .first = @splat(p.first), .second = @splat(p.second orelse 0), .any_second = if (p.second == null) 0xffff else 0 };
    }
};

const Filter = struct {
    first: Bytes,
    second: Bytes,
    any_second: u16,

    fn bits(f: Filter, first: Bytes, second: Bytes) u16 {
        return @as(u16, @bitCast(first == f.first)) & (f.any_second | @as(u16, @bitCast(second == f.second)));
    }
};

pub const MaskWork = struct { spans: usize = 0, matcher: usize = 0, masked: usize = 0 };

pub const Trie = struct {
    first: [256]u32 = @splat(0),
    first_count: u16 = 0,
    edges: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    ends: std.ArrayList(?u32) = .empty,
    prefixes: [4]Prefix = @splat(.{}),

    pub const Match = struct { start: usize, end: usize, token: u32 };

    pub fn insert(t: *Trie, a: Allocator, s: []const u8, token: u32) Allocator.Error!void {
        if (s.len == 0) return;
        const new_prefix = t.first[s[0]] == 0;
        if (t.ends.items.len == 0) try t.ends.append(a, null);
        var node: u32 = 0;
        for (s, 0..) |b, i| {
            const slot = if (i == 0) &t.first[b] else (try t.edges.getOrPutValue(a, @as(u64, node) << 8 | b, 0)).value_ptr;
            if (slot.* == 0) {
                try t.ends.append(a, null);
                slot.* = @intCast(t.ends.items.len - 1);
            }
            if (i == 0) t.recordPrefix(s[0], if (s.len > 1) s[1] else null, new_prefix);
            node = slot.*;
        }
        if (t.ends.items[node] == null) t.ends.items[node] = token;
    }

    fn recordPrefix(t: *Trie, first: u8, second: ?u8, new_prefix: bool) void {
        if (new_prefix) {
            if (t.first_count < t.prefixes.len) t.prefixes[t.first_count] = .{ .first = first, .second = second };
            t.first_count += 1;
        } else if (t.first_count <= t.prefixes.len) {
            for (t.prefixes[0..t.first_count]) |*p| {
                if (p.first == first and p.second != second) p.second = null;
            }
        }
    }

    pub fn next(t: *const Trie, s: []const u8, from: usize) ?Match {
        return t.nextCounted(s, from, null);
    }

    pub fn matchAt(t: *const Trie, s: []const u8, i: usize, work: ?*MaskWork) ?Match {
        const node = t.first[s[i]];
        if (node == 0) return null;
        return t.matchFrom(s, i, node, work);
    }

    fn matchFrom(t: *const Trie, s: []const u8, i: usize, first_node: u32, work: ?*MaskWork) ?Match {
        var node = first_node;
        var best: ?Match = null;
        var j = i + 1;
        while (true) {
            if (t.ends.items[node]) |token| best = .{ .start = i, .end = j, .token = token };
            if (j == s.len) break;
            if (work) |w| w.matcher += 1;
            node = t.edges.get(@as(u64, node) << 8 | s[j]) orelse break;
            j += 1;
        }
        return best;
    }

    pub fn nextCounted(t: *const Trie, s: []const u8, from: usize, work: ?*MaskWork) ?Match {
        if (t.ends.items.len == 0) return null;
        if (work == null and t.first_count == 1 and t.prefixes[0].second == null) {
            const fb = t.prefixes[0].first;
            var at = from;
            while (std.mem.indexOfScalarPos(u8, s, at, fb)) |i| : (at = i + 1) {
                if (t.matchAt(s, i, null)) |b| return b;
            }
            return null;
        }
        if (work == null and t.first_count <= t.prefixes.len) return t.nextWithFilters(s, from);
        for (from..s.len) |i| {
            if (work) |w| w.matcher += 1;
            const node = t.first[s[i]];
            if (node != 0) {
                if (t.matchFrom(s, i, node, work)) |b| return b;
            }
        }
        return null;
    }

    fn nextWithFilters(t: *const Trie, s: []const u8, from: usize) ?Match {
        const last = t.first_count - 1;
        const p0 = t.prefixes[0].filter();
        const p1 = t.prefixes[@min(last, 1)].filter();
        const p2 = t.prefixes[@min(last, 2)].filter();
        const p3 = t.prefixes[@min(last, 3)].filter();
        var at = from;
        while (s.len - at > 16) : (at += 16) {
            const first: Bytes = s[at..][0..16].*;
            const second: Bytes = s[at + 1 ..][0..16].*;
            const bits = p0.bits(first, second) | p1.bits(first, second) | p2.bits(first, second) | p3.bits(first, second);
            var candidates = if (builtin.cpu.arch.endian() == .little) bits else @bitReverse(bits);
            while (candidates != 0) : (candidates &= candidates - 1) {
                const i = at + @ctz(candidates);
                if (t.matchAt(s, i, null)) |b| return b;
            }
        }
        for (at..s.len) |i| if (t.matchAt(s, i, null)) |b| return b;
        return null;
    }
};

test "added token prefix scan agrees with the scalar matcher at every slice boundary" {
    const a = std.testing.allocator;
    var trie: Trie = .{};
    defer trie.edges.deinit(a);
    defer trie.ends.deinit(a);
    const names = [_][]const u8{ "<tool", "<tool_call>", "[INST]", "\x00tag", "\xc3\xa9nd", "[Other]", "\x00", "{fifth}" };
    const text = " prose <bad [miss .....<tool_call>...\x00no..\x00tag [INST] énd [Other] <tool {fifth}";
    for (names, 0..) |name, id| {
        try trie.insert(a, name, @intCast(id));
        for (0..text.len) |from| {
            for (from..text.len + 1) |end| {
                var work: MaskWork = .{};
                try std.testing.expectEqual(trie.nextCounted(text[0..end], from, &work), trie.next(text[0..end], from));
            }
        }
    }
}
