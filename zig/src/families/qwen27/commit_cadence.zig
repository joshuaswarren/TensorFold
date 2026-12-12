//! TF_Q27_COMMIT_EVERY=<n>: decode commit cadence sweeps without a rebuild (verify keeps prompts at commit_every).
const std = @import("std");
const decode_round = @import("decode_round.zig");

/// The env override, read once: nil or out-of-bounds values keep `decode_round.commit_every`. 0 commits once per token.
var env: ?usize = null;
var read = false;

pub fn parse(text: ?[]const u8) ?usize {
    const t = text orelse return null;
    const n = std.fmt.parseInt(usize, t, 10) catch return null;
    return if (n <= 64) n else null;
}

/// Layers a decode verify encodes before committing: the env override or the compiled-in `commit_every`.
pub fn every() usize {
    if (!read) {
        read = true;
        env = parse(if (std.c.getenv("TF_Q27_COMMIT_EVERY")) |v| std.mem.span(v) else null);
    }
    return env orelse decode_round.commit_every;
}

test "TF_Q27_COMMIT_EVERY parses bounded values" {
    try std.testing.expectEqual(@as(?usize, null), parse(null));
    try std.testing.expectEqual(@as(?usize, null), parse(""));
    try std.testing.expectEqual(@as(?usize, null), parse("abc"));
    try std.testing.expectEqual(@as(?usize, 0), parse("0"));
    try std.testing.expectEqual(@as(?usize, null), parse("65"));
    try std.testing.expectEqual(@as(?usize, null), parse("-1"));
    try std.testing.expectEqual(@as(?usize, 1), parse("1"));
    try std.testing.expectEqual(@as(?usize, 8), parse("8"));
    try std.testing.expectEqual(@as(?usize, 64), parse("64"));
}
