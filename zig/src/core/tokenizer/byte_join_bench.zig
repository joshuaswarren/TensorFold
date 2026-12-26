//! Time per-token ByteLevel byte appends and emit the exact joined bytes for comparison.
const std = @import("std");
const tokenizer = @import("tokenizer.zig");
const append = tokenizer.byte_join.append;
const Fixture = enum { prose, code, mixed, fallback };

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return error.ExpectedFixtureAndIterations;
    const fixture = std.meta.stringToEnum(Fixture, args[1]) orelse return error.UnknownFixture;
    const iterations = try std.fmt.parseInt(usize, args[2], 10);
    const pieces: []const []const u8 = switch (fixture) {
        .prose => &.{ "The", "Ġparser", "Ġreads", "Ġeach", "Ġtoken", ",", "Ġthen", "Ġwrites", "Ġthe", "Ġtext", "." },
        .code => &.{ "fn", "Ġupdate", "(", "state", ":", "Ġ*", "State", ")", "Ġ{", "Ċ", "ĠĠĠ", "Ġreturn", ";", "Ċ", "}" },
        .mixed => &.{ "A", "ĠcafÃ©", "Ġexample", "Ġwith", "Ġ", "ä½", "ł", "Ġand", "âĤ", "¬", ".", "Ċ", "<｜end▁of｜>" },
        .fallback => &.{ "cafÃ©", "ä½", "ł", "âĤ", "¬", "ĠĠ", "Ċ", "<｜end▁of｜>" },
    };
    var t = try tokenizer.parse(a,
        \\{"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","merges":[],"vocab":{"!":0}}}
    );
    defer t.deinit();
    for (pieces, 1..) |piece, id| try t.id_to_token.put(@intCast(id), piece);

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    for (1..pieces.len + 1) |id| try append(&t, &out, a, @intCast(id));
    const expected_len = out.items.len;
    const start = std.Io.Clock.awake.now(init.io);
    for (0..iterations) |_| {
        out.clearRetainingCapacity();
        for (1..pieces.len + 1) |id| try append(&t, &out, a, @intCast(id));
        if (out.items.len != expected_len) return error.ChangedLength;
        std.mem.doNotOptimizeAway(out.items);
    }
    const elapsed = start.durationTo(std.Io.Clock.awake.now(init.io));
    std.debug.print("{d} {d} {d}\n{s}", .{ elapsed.nanoseconds, pieces.len, expected_len, out.items });
}
