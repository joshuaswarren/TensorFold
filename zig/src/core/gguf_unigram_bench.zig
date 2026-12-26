//! Time native Unigram encoding with a GGUF tokenizer and fingerprint the complete token sequence.
const std = @import("std");
const gguf = @import("gguf.zig");

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 4) return error.ExpectedGgufPromptAndIterations;
    const iterations = try std.fmt.parseInt(usize, args[3], 10);
    var file = try gguf.File.open(a, io, args[1], .{});
    defer file.close(io);
    var tok = try gguf.tokenizer_codec.Tokenizer.fromDocument(a, &file.document);
    defer tok.deinit();
    if (tok.meta.model_kind != .t5) return error.ExpectedUnigram;
    const text = try std.Io.Dir.cwd().readFileAlloc(io, args[2], a, .limited(1 << 20));
    defer a.free(text);

    const sample = try tok.encodePlain(a, text);
    defer a.free(sample);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(sample), &digest, .{});
    const start = std.Io.Clock.awake.now(io);
    for (0..iterations) |_| {
        const ids = try tok.encodePlain(a, text);
        std.mem.doNotOptimizeAway(ids);
        a.free(ids);
    }
    const ns = start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    std.debug.print("{d} {d} {s}\n", .{ ns, sample.len, &std.fmt.bytesToHex(digest, .lower) });
}
