//! BMP to RGB: uncompressed 24- and 32-bit BI_RGB rows, bottom-up or top-down.
const std = @import("std");
const Allocator = std.mem.Allocator;
const picture = @import("picture.zig");

fn le16(b: []const u8, off: usize) !u16 {
    if (off + 2 > b.len) return error.Invalid;
    return @as(u16, b[off]) | (@as(u16, b[off + 1]) << 8);
}

fn le32(b: []const u8, off: usize) !u32 {
    if (off + 4 > b.len) return error.Invalid;
    return @as(u32, b[off]) | (@as(u32, b[off + 1]) << 8) | (@as(u32, b[off + 2]) << 16) | (@as(u32, b[off + 3]) << 24);
}

pub fn decodeWithLimits(a: Allocator, bytes: []const u8, limits: picture.Limits) picture.Error!picture.Samples {
    if (bytes.len < 54 or !std.mem.startsWith(u8, bytes, "BM")) return error.Invalid;
    const pixel_off = try le32(bytes, 10);
    const dib = try le32(bytes, 14);
    if (dib < 40) return error.Invalid;
    const w = try le32(bytes, 18);
    const raw_h = try le32(bytes, 22);
    const planes = try le16(bytes, 26);
    const bpp = try le16(bytes, 28);
    const compression = try le32(bytes, 30);
    if (planes != 1 or compression != 0) return error.Invalid;
    if (bpp != 24 and bpp != 32) return error.Invalid;
    if (w == 0 or raw_h == 0) return error.Invalid;
    const top_down = (raw_h & 0x80000000) != 0;
    const h: u32 = if (top_down) ~raw_h +% 1 else raw_h;
    try limits.fits(w, h);
    const row = ((@as(usize, w) * bpp + 31) / 32) * 4;
    const need = std.math.mul(usize, row, h) catch return error.Invalid;
    if (pixel_off > bytes.len or need > bytes.len - pixel_off) return error.Invalid;
    const rgb_row = @as(usize, w) * 3;
    const out = try a.alloc(u8, rgb_row * h);
    for (0..h) |y| {
        const sy = if (top_down) y else h - 1 - y;
        const src = bytes[pixel_off + sy * row ..][0..row];
        const dst = out[y * rgb_row ..][0..rgb_row];
        if (bpp == 32) rgbRow(4, dst, src) else rgbRow(3, dst, src);
    }
    return .{ .width = w, .height = h, .channels = 3, .data = out, .orientation = 1 };
}

fn rgbRow(comptime stride: usize, dst: []u8, src: []const u8) void {
    const width = dst.len / 3;
    var x: usize = 0;
    if (stride == 4) {
        const Bytes = @Vector(16, u8);
        const Mask = @Vector(16, i32);
        while (x + 16 <= width) : (x += 16) {
            const block = src[x * 4 ..][0..64];
            const a: Bytes = block[0..16].*;
            const b: Bytes = block[16..32].*;
            const c: Bytes = block[32..48].*;
            const d: Bytes = block[48..64].*;
            const rgb = dst[x * 3 ..][0..48];
            // Each store packs 16 RGB bytes; negative lanes select bytes from the second input.
            rgb[0..16].* = @shuffle(u8, a, b, Mask{ 2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -3, -2, -1, -7 });
            rgb[16..32].* = @shuffle(u8, b, c, Mask{ 5, 4, 10, 9, 8, 14, 13, 12, -3, -2, -1, -7, -6, -5, -11, -10 });
            rgb[32..48].* = @shuffle(u8, c, d, Mask{ 8, 14, 13, 12, -3, -2, -1, -7, -6, -5, -11, -10, -9, -15, -14, -13 });
        }
    }
    while (x < width) : (x += 1) {
        const p = src[x * stride ..][0..3];
        dst[x * 3 ..][0..3].* = .{ p[2], p[1], p[0] };
    }
}

test "BMP row conversion preserves RGB across block tails, padding and row order" {
    const a = std.testing.allocator;
    const height = 3;
    const pixel_off = 55;
    var bytes: [pixel_off + 33 * height * 4]u8 = undefined;
    for ([_]usize{ 3, 4 }) |stride| {
        for (1..34) |width| {
            const row = std.mem.alignForward(usize, width * stride, 4);
            const image = bytes[0 .. pixel_off + row * height];
            @memset(image, 0);
            @memset(image[pixel_off..], 0xee);
            image[0..2].* = "BM".*;
            std.mem.writeInt(u32, image[10..14], pixel_off, .little);
            std.mem.writeInt(u32, image[14..18], 40, .little);
            std.mem.writeInt(u32, image[18..22], @intCast(width), .little);
            std.mem.writeInt(u16, image[26..28], 1, .little);
            std.mem.writeInt(u16, image[28..30], @intCast(stride * 8), .little);
            for (0..height) |y| {
                for (0..width) |x| {
                    const n: u8 = @intCast(y * width + x);
                    image[pixel_off + y * row + x * stride ..][0..3].* = .{ n, n + 60, n + 120 };
                }
            }
            for ([_]i32{ height, -height }) |signed_height| {
                std.mem.writeInt(i32, image[22..26], signed_height, .little);
                const result = try decodeWithLimits(a, image, .{});
                defer a.free(result.data);
                try std.testing.expectEqual(width * height * 3, result.data.len);
                for (0..height) |y| {
                    const sy = if (signed_height < 0) y else height - 1 - y;
                    for (0..width) |x| {
                        const n: u8 = @intCast(sy * width + x);
                        try std.testing.expectEqualSlices(u8, &.{ n + 120, n + 60, n }, result.data[(y * width + x) * 3 ..][0..3]);
                    }
                }
                try std.testing.expectError(error.Invalid, decodeWithLimits(a, image[0 .. image.len - 1], .{}));
            }
        }
    }
}
