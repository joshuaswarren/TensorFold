//! The opt-in tensor-core paged score kernel (fn_qsa_scores_tc_paged) through the same independent Cases: its MMA
//! sums are not fn_qsa_scores' bits, so the table's proof is a wrong table visibly changing them, not equal bytes.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const family = @import("qwen4").family;
const common = family.qsa_scores_contract;
const layout = family.qsa_paged_layout;
const check = @import("check.zig");
/// A stream's page table as the twin reads it: its address, a page's bf16 elements and positions a page holds.
const Pg = extern struct { pt: u64, ps: i64, ptok: c_int };
const Backend = struct {
    pub const name = "cuda tc paged";
    pub const Rig = @import("contract_rig.zig").Rig;
    pub const served: []const core.contract.spec.Shape = &.{ .{ .rows = 1, .n = 129, .k = 128 }, .{ .rows = 128, .n = 129, .k = 128 }, .{ .rows = 8, .n = 513, .k = 128 }, .{ .rows = 1, .n = 4097, .k = 128 } };
    function: cuda.Function,
    input: [3]u64 = undefined,
    table: u64 = undefined,
    wrong: u64 = undefined,
    output: u64 = undefined,
    redirected: u64 = undefined,
    pub fn bind(b: *@This(), r: *Rig, f: common.Fixture, control: common.Control) !void {
        if (control != .production) return error.Qwen4ExistingKernelControl;
        const a = r.gpu.gpa;
        // logical page i lives at physical page pages - i (reversed, never page 0): pool page 0 stays unread
        const p = try layout.scatter(a, f.pooled, f.blocks, .reversed);
        defer p.deinit(a);
        const w = try layout.scatter(a, f.pooled, f.blocks, .wrong);
        defer w.deinit(a);
        b.input[0] = try r.input(std.mem.sliceAsBytes(f.query));
        b.input[1] = try r.input(std.mem.sliceAsBytes(p.pool));
        const positions = try a.alloc(i32, f.rows);
        defer a.free(positions);
        @memset(positions, @intCast(f.blocks * 8 - 1));
        b.input[2] = try r.input(std.mem.sliceAsBytes(positions));
        b.table = try r.input(std.mem.sliceAsBytes(p.table));
        b.wrong = try r.input(std.mem.sliceAsBytes(w.table));
        b.output = try r.output(f.rows * f.blocks * 4);
        b.redirected = try r.scratch(f.rows * f.blocks * 4);
    }
    pub fn launch(b: *@This(), r: *Rig, f: common.Fixture, repeat: u32) !void {
        _ = repeat;
        var args: cuda.Args = .{};
        for ([_]u64{ b.input[0], b.input[1] + layout.lead * 2, b.input[2], b.output }) |ptr| args.add(ptr);
        for ([_]usize{ f.blocks, layout.ratio, 128, f.rows }) |n| args.add(@as(c_int, @intCast(n)));
        args.add(Pg{ .pt = b.table, .ps = layout.page_elems, .ptok = layout.ptok });
        try cuda.launch.launch(b.function, .{ .grid = .{ .x = @intCast((f.rows + 31) / 32), .y = @intCast((f.blocks + 63) / 64) }, .block = .{ .x = 256 } }, r.s, &args);
        // a table naming the wrong page must change the stored scores: the twin really reads through the table
        var wrong_args: cuda.Args = .{};
        for ([_]u64{ b.input[0], b.input[1] + layout.lead * 2, b.input[2], b.redirected }) |ptr| wrong_args.add(ptr);
        for ([_]usize{ f.blocks, layout.ratio, 128, f.rows }) |n| wrong_args.add(@as(c_int, @intCast(n)));
        wrong_args.add(Pg{ .pt = b.wrong, .ps = layout.page_elems, .ptok = layout.ptok });
        try cuda.launch.launch(b.function, .{ .grid = .{ .x = @intCast((f.rows + 31) / 32), .y = @intCast((f.blocks + 63) / 64) }, .block = .{ .x = 256 } }, r.s, &wrong_args);
        try r.s.synchronize();
        // equal pooled rows legitimately read equal bytes through the wrong table: only distinct pages prove routing
        var identical = true;
        for (1..f.blocks) |blk| identical = identical and std.mem.eql(u16, f.pooled[0..128], f.pooled[blk * 128 ..][0..128]);
        if (!identical and std.mem.eql(u8, try r.bytes(b.output, f.rows * f.blocks * 4), try r.bytes(b.redirected, f.rows * f.blocks * 4))) return error.Qwen4TcPagedWrongPagePassed;
    }
};
pub const Case = common.Case(core.contract, Backend);
pub const Suite = struct {
    module: cuda.Module,
    case: Case,
    stream: cuda.Stream,
    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, out: *std.ArrayList(core.contract.gates.Kernel)) !*Suite {
        const s = try a.create(Suite);
        errdefer a.destroy(s);
        var module = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_attn);
        errdefer module.unload();
        const function = try module.function("fn_qsa_scores_tc_paged");
        if (try function.attribute(.max_threads_per_block) < 256) return error.Qwen4AttentionThreads;
        s.* = .{ .module = module, .stream = stream, .case = .{ .a = a, .rig = .{ .gpu = gpu, .s = stream }, .backend = .{ .function = function } } };
        try out.append(a, s.case.kernel());
        return s;
    }
    pub fn destroy(s: *Suite, a: std.mem.Allocator) void {
        s.stream.synchronize() catch return;
        s.case.deinit();
        s.module.unload();
        a.destroy(s);
    }
};
