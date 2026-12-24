//! Bounded native-source top-k fallback checks without CUDA initialization or shader compilation.
const std = @import("std");
pub fn steps(b: *std.Build, all: *std.Build.Step, cuda: *std.Build.Module) void {
    const options = b.addOptions();
    options.addOption(bool, "key_control", b.option(bool, "route-topk-key-control", "Test only: restore the old integer-key selection control") orelse false);
    const mod = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/route_topk_exceptional_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    mod.addOptions("test_options", options);
    mod.addImport("cuda", cuda);
    mod.addIncludePath(b.path("zig/kernels/cuda"));
    mod.addCSourceFile(.{ .file = b.path("zig/tests/cuda/route_topk_exceptional_host.cpp"), .flags = &.{ "-std=c++17", "-fno-exceptions", "-fno-rtti", "-fno-fast-math", "-ffp-contract=off" } });
    const test_ = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    b.step("test-route-topk-exceptional-host", "Native exceptional top-k fallback and padded block comparison without a GPU").dependOn(&test_.step);
    all.dependOn(&test_.step);

    const nan_mod = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/moe_nan_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    // The shipped glm_swiglu.cuh beside an empty glm_triton.cuh, whose PTX ops moe_nan_host.cpp defines for the host.
    const glm = b.addWriteFiles();
    for ([_][]const u8{ "glm_swiglu.cuh", "glm_pdl.cuh" }) |name| _ = glm.addCopyFile(b.path(b.pathJoin(&.{ "zig/kernels/cuda", name })), b.pathJoin(&.{ "glm_host", name }));
    _ = glm.add("glm_host/glm_triton.cuh", "");
    nan_mod.addIncludePath(glm.getDirectory());
    nan_mod.addIncludePath(b.path("zig/kernels/cuda"));
    nan_mod.addCSourceFile(.{ .file = b.path("zig/tests/cuda/moe_nan_host.cpp"), .flags = &.{ "-std=c++17", "-fno-exceptions", "-fno-rtti", "-fno-fast-math", "-ffp-contract=off" } });
    const nan_test = b.addRunArtifact(b.addTest(.{ .root_module = nan_mod }));
    b.step("test-moe-nan-host", "NaN-preserving SwiGLU clamps without a GPU").dependOn(&nan_test.step);
    all.dependOn(&nan_test.step);
}
