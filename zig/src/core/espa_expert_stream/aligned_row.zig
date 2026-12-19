//! 4 KiB-aligned contiguous expert-row layout and SHA-256 verification for ESPA/LUMI MoE streaming.

const std = @import("std");

pub const page_align: u64 = 4096;
pub const max_banks: usize = 8;

pub const RowError = error{
    UnalignedOffset,
    UnalignedRowSize,
    InvalidPayloadSize,
    InvalidBankCount,
    UnalignedBankOffset,
    BankOutOfBounds,
    ChecksumMismatch,
    ShortRead,
    OutOfMemory,
};

pub const NativeDtype = enum(u8) {
    u8_packed,
    f8_e4m3,
    f8_e5m2,
    bf16,
    f16,
    f32,
    u32_words,
};

pub const BankDescriptor = struct {
    name_hash: u64,
    dtype: NativeDtype,
    offset_in_row: u64,
    nbytes: u64,
};

pub const RawBankInput = struct {
    name_hash: u64,
    dtype: NativeDtype,
    bytes: []const u8,
};

pub const ExpertRowEntry = struct {
    layer: u32,
    expert: u32,
    shard_index: u32,
    row_offset: u64,
    row_nbytes: u64,
    payload_nbytes: u64,
    sha256: [32]u8,
    bank_count: u8,
    banks: [max_banks]BankDescriptor,

    /// Verify strict 4 KiB alignment on row offset, row length, and every bank boundary.
    pub fn validate(self: *const ExpertRowEntry) RowError!void {
        if (self.row_offset % page_align != 0) return error.UnalignedOffset;
        if (self.row_nbytes == 0 or self.row_nbytes % page_align != 0) return error.UnalignedRowSize;
        if (self.payload_nbytes == 0 or self.payload_nbytes > self.row_nbytes) return error.InvalidPayloadSize;
        if (self.bank_count == 0 or self.bank_count > max_banks) return error.InvalidBankCount;
        for (self.banks[0..self.bank_count]) |b| {
            if (b.offset_in_row % page_align != 0) return error.UnalignedBankOffset;
            if (b.nbytes == 0 or b.offset_in_row + b.nbytes > self.row_nbytes) return error.BankOutOfBounds;
        }
    }
};

pub const PackedRow = struct {
    entry: ExpertRowEntry,
    bytes: []u8,

    pub fn deinit(self: *PackedRow, allocator: std.mem.Allocator) void {
        allocator.free(self.bytes);
        self.* = undefined;
    }
};

/// Round `n` up to the next multiple of `page_align` (4096 bytes).
pub fn alignUp(n: u64) u64 {
    return (n + page_align - 1) & ~(page_align - 1);
}

/// Pack native FP8/MXFP4 expert bank payloads verbatim into one 4 KiB-aligned contiguous row.
pub fn packExpertRow(
    allocator: std.mem.Allocator,
    layer: u32,
    expert: u32,
    shard_index: u32,
    row_offset: u64,
    raw_banks: []const RawBankInput,
) RowError!PackedRow {
    if (row_offset % page_align != 0) return error.UnalignedOffset;
    if (raw_banks.len == 0 or raw_banks.len > max_banks) return error.InvalidBankCount;

    var cursor: u64 = 0;
    var payload_total: u64 = 0;
    var descriptors: [max_banks]BankDescriptor = std.mem.zeroes([max_banks]BankDescriptor);
    for (raw_banks, 0..) |b, i| {
        if (b.bytes.len == 0) return error.InvalidPayloadSize;
        const off = alignUp(cursor);
        descriptors[i] = .{
            .name_hash = b.name_hash,
            .dtype = b.dtype,
            .offset_in_row = off,
            .nbytes = b.bytes.len,
        };
        cursor = off + b.bytes.len;
        payload_total += b.bytes.len;
    }

    const row_nbytes = alignUp(cursor);
    const buf = try allocator.alloc(u8, @intCast(row_nbytes));
    errdefer allocator.free(buf);
    @memset(buf, 0);

    for (raw_banks, 0..) |b, i| {
        const off: usize = @intCast(descriptors[i].offset_in_row);
        @memcpy(buf[off .. off + b.bytes.len], b.bytes);
    }

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(buf, &digest, .{});

    const entry = ExpertRowEntry{
        .layer = layer,
        .expert = expert,
        .shard_index = shard_index,
        .row_offset = row_offset,
        .row_nbytes = row_nbytes,
        .payload_nbytes = payload_total,
        .sha256 = digest,
        .bank_count = @intCast(raw_banks.len),
        .banks = descriptors,
    };
    try entry.validate();
    return .{ .entry = entry, .bytes = buf };
}

/// Verify full-row SHA-256 checksum and return the verbatim slice for `bank_idx`.
pub fn verifyAndExtractBank(entry: *const ExpertRowEntry, row_bytes: []const u8, bank_idx: usize) RowError![]const u8 {
    try entry.validate();
    if (row_bytes.len < entry.row_nbytes) return error.ShortRead;
    if (bank_idx >= entry.bank_count) return error.InvalidBankCount;

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(row_bytes[0..@intCast(entry.row_nbytes)], &digest, .{});
    if (!std.mem.eql(u8, &digest, &entry.sha256)) return error.ChecksumMismatch;

    const b = entry.banks[bank_idx];
    const start: usize = @intCast(b.offset_in_row);
    const len: usize = @intCast(b.nbytes);
    return row_bytes[start .. start + len];
}
