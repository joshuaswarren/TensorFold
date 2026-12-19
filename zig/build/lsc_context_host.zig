//! Host test build step for LSC hysteretic KV boundary trimming and canonical replay.

const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lsc_context/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const tests = b.addTest(.{ .root_module = module });
    const step = b.step(
        "test-lsc-context-host",
        "Deterministic LSC hysteretic KV boundary trimming and canonical tool/timestamp replay tests",
    );
    step.dependOn(&b.addRunArtifact(tests).step);
}
