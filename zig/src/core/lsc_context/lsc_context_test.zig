//! Deterministic host tests for LSC hysteretic KV boundary trimming, canonical JSON, and frozen timestamps.

const std = @import("std");
const lsc = @import("root.zig");

test "hysteretic trimmer holds cut point fixed across turns and cuts to 0.6*B on overflow" {
    const a = std.testing.allocator;
    var trimmer = try lsc.HystereticTrimmer.init(.{
        .budget_tokens = 1000,
        .rho_num = 3,
        .rho_den = 5,
        .summary_tokens = 50,
        .pin_first_user_turn = true,
    });
    try std.testing.expectEqual(@as(u64, 600), trimmer.policy.targetTokens());
    try std.testing.expectEqual(@as(u64, 250), trimmer.policy.amortizedPrefillPerTurn(100));

    var msgs = std.ArrayList(lsc.Message).empty;
    defer msgs.deinit(a);

    try msgs.append(a, .{ .role = .system, .tokens = 100 });
    try msgs.append(a, .{ .role = .user, .tokens = 80 });
    try msgs.append(a, .{ .role = .assistant, .tokens = 70 });

    const p0 = try trimmer.plan(a, msgs.items);
    try std.testing.expectEqual(@as(usize, 3), p0.pinned_msg_end);
    try std.testing.expectEqual(@as(u64, 250), p0.active_tokens);
    try std.testing.expect(!p0.prefix_broken);

    var r: usize = 0;
    while (r < 7) : (r += 1) {
        try msgs.append(a, .{ .role = .user, .tokens = 40 });
        try msgs.append(a, .{ .role = .assistant, .tokens = 60 });
        const pr = try trimmer.plan(a, msgs.items);
        try std.testing.expect(!pr.prefix_broken);
        try std.testing.expectEqual(@as(usize, 0), pr.cut_round_idx);
        try std.testing.expectEqual(@as(u64, 250 + r * 100), pr.kv_reusable_tokens);
    }
    try std.testing.expectEqual(@as(u64, 0), trimmer.cuts_performed);

    try msgs.append(a, .{ .role = .user, .tokens = 40 });
    try msgs.append(a, .{ .role = .assistant, .tokens = 60 });
    const overflow = try trimmer.plan(a, msgs.items);
    try std.testing.expect(overflow.prefix_broken);
    try std.testing.expect(overflow.summary_inserted);
    try std.testing.expect(overflow.active_tokens <= 600);
    try std.testing.expectEqual(@as(usize, 3), overflow.pinned_msg_end);
    try std.testing.expectEqual(@as(u64, 1), trimmer.cuts_performed);
    const fixed_cut = overflow.cut_round_idx;
    try std.testing.expect(fixed_cut > 0);

    var follow: usize = 0;
    while (follow < 3) : (follow += 1) {
        const before_active = trimmer.prev_active_tokens;
        try msgs.append(a, .{ .role = .user, .tokens = 40 });
        try msgs.append(a, .{ .role = .assistant, .tokens = 60 });
        const pf = try trimmer.plan(a, msgs.items);
        try std.testing.expect(!pf.prefix_broken);
        try std.testing.expectEqual(fixed_cut, pf.cut_round_idx);
        try std.testing.expectEqual(before_active, pf.kv_reusable_tokens);
    }
    try std.testing.expectEqual(@as(u64, 1), trimmer.cuts_performed);
}

test "round boundary grouping never splits assistant tool calls from tool results" {
    const a = std.testing.allocator;
    const msgs = [_]lsc.Message{
        .{ .role = .system, .tokens = 100 },
        .{ .role = .user, .tokens = 50 },
        .{ .role = .assistant, .tokens = 50 },
        .{ .role = .user, .tokens = 100 },
        .{ .role = .assistant, .tokens = 150, .has_tool_calls = true },
        .{ .role = .tool, .tokens = 250 },
        .{ .role = .assistant, .tokens = 100 },
        .{ .role = .user, .tokens = 100 },
        .{ .role = .assistant, .tokens = 200 },
    };

    var trimmer = try lsc.HystereticTrimmer.init(.{
        .budget_tokens = 800,
        .rho_num = 3,
        .rho_den = 5,
        .summary_tokens = 40,
        .pin_first_user_turn = true,
    });
    const p = try trimmer.plan(a, &msgs);
    try std.testing.expect(p.prefix_broken);
    try std.testing.expectEqual(@as(usize, 3), p.pinned_msg_end);
    try std.testing.expectEqual(@as(usize, 7), p.kept_msg_start);
    try std.testing.expectEqual(lsc.Role.user, msgs[p.kept_msg_start].role);
    try std.testing.expectEqual(@as(u64, 540), p.active_tokens);
}

test "negative controls reject invalid hysteresis budgets, rho, and unpinnable prefixes" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidBudget, lsc.HystereticTrimmer.init(.{ .budget_tokens = 0 }));
    try std.testing.expectError(error.InvalidRho, lsc.HystereticTrimmer.init(.{ .budget_tokens = 100, .rho_num = 5, .rho_den = 5 }));
    try std.testing.expectError(error.InvalidRho, lsc.HystereticTrimmer.init(.{ .budget_tokens = 100, .rho_num = 0, .rho_den = 5 }));
    try std.testing.expectError(error.SummaryExceedsBudget, lsc.HystereticTrimmer.init(.{ .budget_tokens = 100, .summary_tokens = 100 }));

    var trimmer = try lsc.HystereticTrimmer.init(.{ .budget_tokens = 100 });
    const huge_pin = [_]lsc.Message{
        .{ .role = .system, .tokens = 120 },
        .{ .role = .user, .tokens = 10 },
    };
    try std.testing.expectError(error.PinnedExceedsBudget, trimmer.plan(a, &huge_pin));
}

test "canonical JSON produces byte-exact tool payloads regardless of key order or whitespace" {
    const a = std.testing.allocator;
    const raw1 = "{ \"b\" : 2 , \"a\" : { \"y\": true, \"x\": [1, 2, 3] } }";
    const raw2 = "{\"a\":{\"x\":[1,2,3],\"y\":true},\"b\":2}";
    const c1 = try lsc.canonicalizeJson(a, raw1);
    defer a.free(c1);
    const c2 = try lsc.canonicalizeJson(a, raw2);
    defer a.free(c2);

    try std.testing.expectEqualStrings("{\"a\":{\"x\":[1,2,3],\"y\":true},\"b\":2}", c1);
    try std.testing.expectEqualStrings(c1, c2);
    try std.testing.expectEqual(lsc.ReplayVerdict.byte_exact, lsc.checkAssistantReplay(c1, c2));

    const drifted = lsc.checkAssistantReplay("{\"a\":1,\"b\":2}", "{\"a\":1, \"b\":2}");
    try std.testing.expectEqual(@as(usize, 7), drifted.drift.first_diff_offset);
    try std.testing.expectError(error.InvalidJson, lsc.canonicalizeJson(a, "{broken"));
}

test "frozen clock stabilizes UTC dates and timestamps across advancing wall-clock ticks" {
    const clock = try lsc.FrozenClock.freeze(1_797_644_626);
    var d1: [10]u8 = undefined;
    var d2: [10]u8 = undefined;
    clock.formatUtcDate(&d1);
    _ = clock.nowSeconds(1_797_999_999);
    clock.formatUtcDate(&d2);
    try std.testing.expectEqualStrings(&d1, &d2);
    try std.testing.expectEqualStrings("2026-12-19", &d1);

    var iso: [20]u8 = undefined;
    clock.formatUtcIso(&iso);
    try std.testing.expectEqualStrings("2026-12-19T01:43:46Z", &iso);
    try std.testing.expectError(error.InvalidTimestamp, lsc.FrozenClock.freeze(-1));
}
