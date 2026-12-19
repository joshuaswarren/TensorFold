//! Byte-exact Log-Structured Context (LSC) canonicalization, frozen clock, and hysteretic KV boundary trimming.

pub const canonical = @import("canonical.zig");
pub const hysteresis = @import("hysteresis.zig");

pub const CanonicalError = canonical.CanonicalError;
pub const FrozenClock = canonical.FrozenClock;
pub const ReplayVerdict = canonical.ReplayVerdict;
pub const canonicalizeJson = canonical.canonicalizeJson;
pub const checkAssistantReplay = canonical.checkAssistantReplay;
pub const longestCommonPrefixBytes = canonical.longestCommonPrefixBytes;

pub const HysteresisError = hysteresis.HysteresisError;
pub const HystereticTrimmer = hysteresis.HystereticTrimmer;
pub const Message = hysteresis.Message;
pub const Policy = hysteresis.Policy;
pub const Role = hysteresis.Role;
pub const Round = hysteresis.Round;
pub const TrimPlan = hysteresis.TrimPlan;
pub const collectRounds = hysteresis.collectRounds;
pub const leadingSystemEnd = hysteresis.leadingSystemEnd;

test {
    _ = @import("lsc_context_test.zig");
}
