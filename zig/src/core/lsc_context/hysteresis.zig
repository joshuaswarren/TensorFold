//! Hysteretic round-boundary KV trimming state machine (ESPA Log-Structured Context, arXiv:2612.29160).

const std = @import("std");

pub const Role = enum {
    system,
    developer,
    user,
    assistant,
    tool,
};

pub const Message = struct {
    role: Role,
    tokens: u64,
    has_tool_calls: bool = false,
};

pub const Round = struct {
    msg_start: usize,
    msg_end: usize,
    tokens: u64,
};

pub const HysteresisError = error{
    InvalidBudget,
    InvalidRho,
    SummaryExceedsBudget,
    PinnedExceedsBudget,
    OutOfMemory,
};

pub const Policy = struct {
    budget_tokens: u64,
    rho_num: u64 = 3,
    rho_den: u64 = 5,
    summary_tokens: u64 = 0,
    pin_first_user_turn: bool = true,

    /// Validate pure-integer hysteresis parameters (`0 < rho < 1`, `summary < budget`).
    pub fn validate(self: Policy) HysteresisError!void {
        if (self.budget_tokens == 0) return error.InvalidBudget;
        if (self.rho_den == 0 or self.rho_num == 0 or self.rho_num >= self.rho_den) return error.InvalidRho;
        if (self.summary_tokens >= self.budget_tokens) return error.SummaryExceedsBudget;
    }

    /// Return the post-cut token watermark `floor(budget * rho_num / rho_den)`.
    pub fn targetTokens(self: Policy) u64 {
        return @intCast((@as(u128, self.budget_tokens) * @as(u128, self.rho_num)) / @as(u128, self.rho_den));
    }

    /// Return the Proposition 1 amortized prefill tokens per turn `ceil(delta / (1 - rho))`.
    pub fn amortizedPrefillPerTurn(self: Policy, delta_tokens: u64) u64 {
        const drop_num: u128 = @as(u128, self.rho_den) - @as(u128, self.rho_num);
        const num: u128 = @as(u128, delta_tokens) * @as(u128, self.rho_den);
        return @intCast((num + drop_num - 1) / drop_num);
    }
};

pub const TrimPlan = struct {
    pinned_msg_end: usize,
    kept_msg_start: usize,
    total_rounds: usize,
    cut_round_idx: usize,
    dropped_rounds: usize,
    active_tokens: u64,
    target_tokens: u64,
    summary_inserted: bool,
    prefix_broken: bool,
    kv_reusable_tokens: u64,
};

/// Count leading `system` and `developer` messages pinned at the start of the log.
pub fn leadingSystemEnd(messages: []const Message) usize {
    var i: usize = 0;
    while (i < messages.len and (messages[i].role == .system or messages[i].role == .developer)) : (i += 1) {}
    return i;
}

/// Partition non-system messages into atomic rounds starting at each `user` message.
pub fn collectRounds(allocator: std.mem.Allocator, messages: []const Message, start_idx: usize) ![]Round {
    var rounds = std.ArrayList(Round).empty;
    errdefer rounds.deinit(allocator);

    var i = start_idx;
    while (i < messages.len) {
        const r_start = i;
        var toks: u64 = messages[i].tokens;
        i += 1;
        while (i < messages.len and messages[i].role != .user) : (i += 1) {
            toks += messages[i].tokens;
        }
        try rounds.append(allocator, .{ .msg_start = r_start, .msg_end = i, .tokens = toks });
    }
    return rounds.toOwnedSlice(allocator);
}

/// Stateful LSC hysteretic trimmer holding `cut_round_idx` fixed between budget overflows.
pub const HystereticTrimmer = struct {
    policy: Policy,
    cut_round_idx: usize = 0,
    prev_active_tokens: u64 = 0,
    cuts_performed: u64 = 0,
    prefix_preserved_turns: u64 = 0,

    pub fn init(policy: Policy) HysteresisError!HystereticTrimmer {
        try policy.validate();
        return .{ .policy = policy };
    }

    /// Plan the active view for `messages`, cutting on complete round boundaries only when `> budget`.
    pub fn plan(self: *HystereticTrimmer, allocator: std.mem.Allocator, messages: []const Message) HysteresisError!TrimPlan {
        try self.policy.validate();
        const sys_end = leadingSystemEnd(messages);
        const all_rounds = try collectRounds(allocator, messages, sys_end);
        defer allocator.free(all_rounds);

        const pin_rounds: usize = if (self.policy.pin_first_user_turn and all_rounds.len > 0) 1 else 0;
        const pinned_msg_end = if (pin_rounds == 1) all_rounds[0].msg_end else sys_end;
        const trimmable = all_rounds[pin_rounds..];

        var pinned_tokens: u64 = 0;
        for (messages[0..pinned_msg_end]) |m| pinned_tokens += m.tokens;
        if (pinned_tokens > self.policy.budget_tokens) return error.PinnedExceedsBudget;

        if (self.cut_round_idx > trimmable.len) self.cut_round_idx = trimmable.len;
        const target = self.policy.targetTokens();

        var active = computeActiveTokens(pinned_tokens, trimmable, self.cut_round_idx, self.policy.summary_tokens);
        var prefix_broken = false;

        if (active > self.policy.budget_tokens) {
            if (pinned_tokens + self.policy.summary_tokens > self.policy.budget_tokens) {
                return error.PinnedExceedsBudget;
            }
            var new_cut = self.cut_round_idx;
            while (new_cut < trimmable.len) {
                const candidate = computeActiveTokens(pinned_tokens, trimmable, new_cut, self.policy.summary_tokens);
                if (candidate <= target) break;
                if (new_cut + 1 == trimmable.len and candidate <= self.policy.budget_tokens) break;
                new_cut += 1;
            }
            if (new_cut != self.cut_round_idx) {
                self.cut_round_idx = new_cut;
                self.cuts_performed += 1;
                prefix_broken = true;
            }
            active = computeActiveTokens(pinned_tokens, trimmable, self.cut_round_idx, self.policy.summary_tokens);
        }

        const reusable: u64 = if (prefix_broken) pinned_tokens else @min(self.prev_active_tokens, active);
        if (!prefix_broken and self.prev_active_tokens > 0) {
            self.prefix_preserved_turns += 1;
        }
        self.prev_active_tokens = active;

        const kept_msg_start = if (self.cut_round_idx < trimmable.len)
            trimmable[self.cut_round_idx].msg_start
        else
            messages.len;

        return .{
            .pinned_msg_end = pinned_msg_end,
            .kept_msg_start = kept_msg_start,
            .total_rounds = all_rounds.len,
            .cut_round_idx = self.cut_round_idx,
            .dropped_rounds = self.cut_round_idx,
            .active_tokens = active,
            .target_tokens = target,
            .summary_inserted = self.cut_round_idx > 0 and self.policy.summary_tokens > 0,
            .prefix_broken = prefix_broken,
            .kv_reusable_tokens = reusable,
        };
    }
};

fn computeActiveTokens(pinned_tokens: u64, trimmable: []const Round, cut_idx: usize, summary_tokens: u64) u64 {
    var total = pinned_tokens + (if (cut_idx > 0) summary_tokens else 0);
    for (trimmable[cut_idx..]) |r| total += r.tokens;
    return total;
}
