//! Time GGUF tokenizer construction and fingerprint its retained tables and sample encodings.
const std = @import("std");
const gguf = @import("gguf.zig");
const Tokenizer = gguf.tokenizer_codec.Tokenizer;
const Sha256 = std.crypto.hash.sha2.Sha256;

const Merge = struct {
    key: u64,
    val: gguf.tokenizer_codec.MergeVal,
    fn less(_: void, x: Merge, y: Merge) bool {
        return x.key < y.key;
    }
};

fn add(hash: *Sha256, value: anytype) void {
    hash.update(std.mem.asBytes(&value));
}

fn fingerprint(a: std.mem.Allocator, tok: *const Tokenizer) ![32]u8 {
    var hash = Sha256.init(.{});
    hash.update(&tok.digest);
    add(&hash, tok.pieces.len);
    add(&hash, tok.vocab.count());
    for (tok.pieces) |piece| {
        add(&hash, piece.len);
        hash.update(piece);
        add(&hash, tok.tokenId(piece) orelse return error.MissingToken);
    }
    hash.update(std.mem.sliceAsBytes(tok.scores));
    hash.update(std.mem.sliceAsBytes(tok.token_types));

    const merges = try a.alloc(Merge, tok.merges.count());
    defer a.free(merges);
    var entries = tok.merges.iterator();
    for (merges) |*merge| {
        const item = entries.next().?;
        merge.* = .{ .key = item.key_ptr.*, .val = item.value_ptr.* };
    }
    std.mem.sort(Merge, merges, {}, Merge.less);
    add(&hash, merges.len);
    for (merges) |merge| {
        add(&hash, merge.key);
        add(&hash, merge.val.rank);
        add(&hash, merge.val.id);
    }

    for ([_][]const u8{ "A tokenizer preserves spaces, words and punctuation.", "fn total(x: u32) u32 { return x + 1; }", "Héllo 世界" }) |prompt| {
        const ids = try tok.encodePlain(a, prompt);
        defer a.free(ids);
        const decoded = try tok.decode(a, ids, false);
        defer a.free(decoded);
        add(&hash, ids.len);
        hash.update(std.mem.sliceAsBytes(ids));
        add(&hash, decoded.len);
        hash.update(decoded);
    }
    return hash.finalResult();
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return error.ExpectedGgufPathAndIterationCount;
    const iterations = try std.fmt.parseInt(usize, args[2], 10);
    var file = try gguf.File.open(a, io, args[1], .{});
    defer file.close(io);
    const doc = &file.document;

    const digest = blk: {
        var tok = try Tokenizer.fromDocument(a, doc);
        defer tok.deinit();
        break :blk try fingerprint(a, &tok);
    };
    const start = std.Io.Clock.awake.now(io);
    for (0..iterations) |_| {
        var tok = try Tokenizer.fromDocument(a, doc);
        std.mem.doNotOptimizeAway(&tok.digest);
        tok.deinit();
    }
    const ns = start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    std.debug.print("{d} {s} {d}\n", .{ ns, &std.fmt.bytesToHex(digest, .lower), doc.data_offset });
}
