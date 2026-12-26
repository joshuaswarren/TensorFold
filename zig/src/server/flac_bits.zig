//! FLAC big-endian bit writers, UTF-8 frame-number encoding, and table-driven CRC-8 / slice-by-8 CRC-16.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// Big-endian bit packing into a growing byte list.
pub const Bits = struct {
    out: *std.ArrayList(u8),
    a: Allocator,
    byte: u8 = 0,
    used: u4 = 0,

    pub fn put(w: *Bits, value: u64, count: u7) Allocator.Error!void {
        var left = count;
        while (left > 0) {
            const take: u7 = @min(left, 8 - @as(u7, w.used));
            left -= take;
            const part: u8 = @truncate((value >> @intCast(left)) & ((@as(u64, 1) << @intCast(take)) - 1));
            w.byte = if (take == 8) part else (w.byte << @intCast(take)) | part;
            w.used += @intCast(take);
            if (w.used == 8) {
                try w.out.append(w.a, w.byte);
                w.byte = 0;
                w.used = 0;
            }
        }
    }

    pub fn zeros(w: *Bits, count: u64) Allocator.Error!void {
        var left = count;
        while (left > 0) {
            const n: u7 = @intCast(@min(left, 56));
            try w.put(0, n);
            left -= n;
        }
    }

    /// Pads the last byte with zero bits.
    pub fn flush(w: *Bits) Allocator.Error!void {
        if (w.used > 0) try w.put(0, 8 - @as(u7, w.used));
    }
};

/// MSB-first 64-bit writer targeting a caller-reserved slice with at least 8 bytes of trailing slack.
pub const FastBits = struct {
    dst: [*]u8,
    pos: usize,
    cap: usize,
    buf: u64 = 0,
    used: u7 = 0,

    pub inline fn flushBytes(self: *FastBits) void {
        std.debug.assert(self.pos + 8 <= self.cap);
        std.mem.writeInt(u64, self.dst[self.pos..][0..8], self.buf, .big);
        const bytes = self.used >> 3;
        self.pos += bytes;
        self.buf <<= @intCast(bytes << 3);
        self.used &= 7;
    }

    pub inline fn putSmall(self: *FastBits, value: u64, count: u7) void {
        std.debug.assert(count > 0 and count <= 56);
        if (self.used + count >= 64) self.flushBytes();
        self.buf |= value << @intCast(64 - self.used - count);
        self.used += count;
    }

    pub fn putNumber(self: *FastBits, n: u64) void {
        if (n < 0x80) return self.putSmall(n, 8);
        var extra: u6 = 1;
        while (n >> @intCast(5 * @as(u7, extra) + 6) != 0) extra += 1;
        const lead: u8 = @truncate(@as(u16, 0xFF00) >> @intCast(extra + 1));
        self.putSmall(lead | @as(u8, @intCast(n >> @intCast(6 * @as(u7, extra)))), 8);
        var i = extra;
        while (i > 0) {
            i -= 1;
            self.putSmall(0x80 | ((n >> @intCast(6 * @as(u7, i))) & 0x3F), 8);
        }
    }

    pub inline fn putRice(self: *FastBits, u: u32, k: u5, mask: u32) void {
        const q = u >> k;
        const tail_bits: u7 = @as(u7, 1) + k;
        const code: u64 = (@as(u64, 1) << k) | (u & mask);
        if (q <= 56 - tail_bits) {
            self.putSmall(code, @intCast(@as(u7, @intCast(q)) + tail_bits));
            return;
        }
        var left: u32 = q;
        while (left > 56 - tail_bits) {
            const take: u7 = @intCast(@min(left, 56));
            self.putSmall(0, take);
            left -= take;
        }
        self.putSmall(code, @intCast(@as(u7, @intCast(left)) + tail_bits));
    }

    pub fn appendBitRange(self: *FastBits, src: [*]const u8, full_bytes: usize, rem_bits: u7, tail_val: u64) void {
        self.flushBytes();
        if (self.used == 0) {
            @memcpy(self.dst[self.pos..][0..full_bytes], src[0..full_bytes]);
            self.pos += full_bytes;
        } else {
            const r: u6 = @intCast(self.used);
            const lshift: u6 = @intCast(64 - @as(u7, r));
            var buf = self.buf;
            var pos = self.pos;
            const dst = self.dst;
            var off: usize = 0;
            while (off + 8 <= full_bytes) : (off += 8) {
                const word = std.mem.readInt(u64, src[off..][0..8], .big);
                std.mem.writeInt(u64, dst[pos..][0..8], buf | (word >> r), .big);
                pos += 8;
                buf = word << lshift;
            }
            self.buf = buf;
            self.pos = pos;
            while (off < full_bytes) : (off += 1) self.putSmall(src[off], 8);
        }
        if (rem_bits > 0) self.putSmall(tail_val, rem_bits);
    }

    pub fn finishByteAlign(self: *FastBits) usize {
        if (self.used > 0) {
            std.debug.assert(self.pos + 8 <= self.cap);
            std.mem.writeInt(u64, self.dst[self.pos..][0..8], self.buf, .big);
            self.pos += (self.used + 7) >> 3;
            self.buf = 0;
            self.used = 0;
        }
        return self.pos;
    }
};

/// A frame number in FLAC's UTF-8-like coding, in the fewest bytes (1 to 7 for up to 36 bits).
pub fn putNumber(w: *Bits, n: u64) Allocator.Error!void {
    if (n < 0x80) return w.put(n, 8);
    var extra: u6 = 1; // continuation bytes; the lead byte keeps 6 - extra bits
    while (n >> @intCast(5 * @as(u7, extra) + 6) != 0) extra += 1;
    const lead: u8 = @truncate(@as(u16, 0xFF00) >> @intCast(extra + 1));
    try w.put(lead | @as(u8, @intCast(n >> @intCast(6 * @as(u7, extra)))), 8);
    var i = extra;
    while (i > 0) {
        i -= 1;
        try w.put(0x80 | ((n >> @intCast(6 * @as(u7, i))) & 0x3F), 8);
    }
}

const crc8_table: [256]u8 = blk: {
    @setEvalBranchQuota(10_000);
    var t: [256]u8 = undefined;
    for (0..256) |i| {
        var c: u8 = @intCast(i);
        for (0..8) |_| c = if (c & 0x80 != 0) (c << 1) ^ 0x07 else c << 1;
        t[i] = c;
    }
    break :blk t;
};

const crc16_tables: [8][256]u16 = blk: {
    @setEvalBranchQuota(40_000);
    var t: [8][256]u16 = undefined;
    for (0..256) |i| {
        var c: u16 = @as(u16, @intCast(i)) << 8;
        for (0..8) |_| c = if (c & 0x8000 != 0) (c << 1) ^ 0x8005 else c << 1;
        t[0][i] = c;
    }
    for (1..8) |k| for (0..256) |i| {
        const prev = t[k - 1][i];
        t[k][i] = (prev << 8) ^ t[0][prev >> 8];
    };
    break :blk t;
};

pub fn crc8(bytes: []const u8) u8 {
    var c: u8 = 0;
    for (bytes) |b| c = crc8_table[c ^ b];
    return c;
}

pub fn crc16(bytes: []const u8) u16 {
    var c: u16 = 0;
    var i: usize = 0;
    while (i + 8 <= bytes.len) : (i += 8) {
        const b = bytes[i..][0..8];
        c = crc16_tables[7][b[0] ^ @as(u8, @truncate(c >> 8))] ^
            crc16_tables[6][b[1] ^ @as(u8, @truncate(c))] ^
            crc16_tables[5][b[2]] ^ crc16_tables[4][b[3]] ^
            crc16_tables[3][b[4]] ^ crc16_tables[2][b[5]] ^
            crc16_tables[1][b[6]] ^ crc16_tables[0][b[7]];
    }
    while (i < bytes.len) : (i += 1) c = (c << 8) ^ crc16_tables[0][@as(u8, @truncate(c >> 8)) ^ bytes[i]];
    return c;
}
