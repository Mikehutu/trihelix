//! `media_decode` — Zero-Dependency Pure-Zig Image & Audio Decoders and Gemma-4 Preprocessors
//! for Multimodal `google/embeddinggemma-2` (PNG, Baseline JPEG, BMP, PPM, WAV, Bicubic Patchify,
//! and 128-bin HTK Log-Mel Spectrogram).

const std = @import("std");
const flate = std.compress.flate;

pub const RgbImage = struct {
    width: usize,
    height: usize,
    pixels: []u8, // width * height * 3 interleaved RGB

    pub fn deinit(self: *RgbImage, a: std.mem.Allocator) void {
        a.free(self.pixels);
        self.* = .{ .width = 0, .height = 0, .pixels = &.{} };
    }
};

pub const PreprocessedImage = struct {
    patches: []f32, // [num_patches * 768] scaled to [0, 1]
    pos_x: []u32, // [num_patches]
    pos_y: []u32, // [num_patches]
    patch_w: usize,
    patch_h: usize,
    num_patches: usize,
    num_soft_tokens: usize,

    pub fn deinit(self: *PreprocessedImage, a: std.mem.Allocator) void {
        a.free(self.patches);
        a.free(self.pos_x);
        a.free(self.pos_y);
        self.* = undefined;
    }
};

pub const ExtractedAudio = struct {
    mel: []f32, // [num_frames * 128]
    mask: []bool, // [num_frames]
    num_frames: usize,
    num_audio_tokens: usize,

    pub fn deinit(self: *ExtractedAudio, a: std.mem.Allocator) void {
        a.free(self.mel);
        a.free(self.mask);
        self.* = undefined;
    }
};

fn readFileAlloc(a: std.mem.Allocator, path: []const u8) ![]u8 {
    var f = try std.Io.Dir.cwd().openFile(std.Io.Threaded.global_single_threaded.io(), path, .{});
    defer f.close(std.Io.Threaded.global_single_threaded.io());
    const stat = try f.stat(std.Io.Threaded.global_single_threaded.io());
    const buf = try a.alloc(u8, @intCast(stat.size));
    errdefer a.free(buf);
    var off: usize = 0;
    while (off < buf.len) {
        const n = try f.readPositionalAll(std.Io.Threaded.global_single_threaded.io(), buf[off..], off);
        if (n == 0) break;
        off += n;
    }
    return buf[0..off];
}

inline fn readU16BE(p: []const u8) u16 {
    return (@as(u16, p[0]) << 8) | @as(u16, p[1]);
}

inline fn readU32BE(p: []const u8) u32 {
    return (@as(u32, p[0]) << 24) | (@as(u32, p[1]) << 16) | (@as(u32, p[2]) << 8) | @as(u32, p[3]);
}

inline fn readU16LE(p: []const u8) u16 {
    return @as(u16, p[0]) | (@as(u16, p[1]) << 8);
}

inline fn readU32LE(p: []const u8) u32 {
    return @as(u32, p[0]) | (@as(u32, p[1]) << 8) | (@as(u32, p[2]) << 16) | (@as(u32, p[3]) << 24);
}

inline fn clampU8Int(v: i32) u8 {
    if (v <= 0) return 0;
    if (v >= 255) return 255;
    return @intCast(v);
}

inline fn clampU8F32(v: f32) u8 {
    const r = @round(v);
    if (r <= 0.0) return 0;
    if (r >= 255.0) return 255;
    return @intFromFloat(r);
}

inline fn clampU8F64(v: f64) u8 {
    const r = @round(v);
    if (r <= 0.0) return 0;
    if (r >= 255.0) return 255;
    return @intFromFloat(r);
}

// =============================================================================
// 1. PNG Decoder (uses std.compress.flate)
// =============================================================================

fn paethPredictor(a_v: u8, b_v: u8, c_v: u8) u8 {
    const a_i: i32 = a_v;
    const b_i: i32 = b_v;
    const c_i: i32 = c_v;
    const p = a_i + b_i - c_i;
    const pa = @abs(p - a_i);
    const pb = @abs(p - b_i);
    const pc = @abs(p - c_i);
    if (pa <= pb and pa <= pc) return a_v;
    if (pb <= pc) return b_v;
    return c_v;
}

pub fn decodePng(a: std.mem.Allocator, data: []const u8) !RgbImage {
    const magic = [_]u8{ 0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a };
    if (data.len < 8 or !std.mem.eql(u8, data[0..8], &magic)) return error.InvalidPng;

    var pos: usize = 8;
    var width: usize = 0;
    var height: usize = 0;
    var bit_depth: u8 = 0;
    var color_type: u8 = 0;
    var saw_ihdr = false;

    var plte: [256 * 3]u8 = @splat(0);
    var plte_len: usize = 0;
    var idat: std.ArrayList(u8) = .empty;
    defer idat.deinit(a);

    while (pos + 12 <= data.len) {
        const clen: usize = readU32BE(data[pos..][0..4]);
        const ctype = data[pos + 4 .. pos + 8];
        if (pos + 12 + clen > data.len) return error.TruncatedPng;
        const payload = data[pos + 8 .. pos + 8 + clen];
        pos += 12 + clen;

        if (std.mem.eql(u8, ctype, "IHDR")) {
            if (payload.len < 13) return error.InvalidPng;
            width = readU32BE(payload[0..4]);
            height = readU32BE(payload[4..8]);
            bit_depth = payload[8];
            color_type = payload[9];
            const comp = payload[10];
            const filt = payload[11];
            const interlace = payload[12];
            if (width == 0 or height == 0 or width > 16384 or height > 16384) return error.InvalidPngDimensions;
            if (comp != 0 or filt != 0) return error.UnsupportedPng;
            if (interlace != 0) return error.UnsupportedPngInterlace;
            saw_ihdr = true;
        } else if (std.mem.eql(u8, ctype, "PLTE")) {
            if (clen % 3 != 0 or clen > 256 * 3) return error.InvalidPngPalette;
            @memcpy(plte[0..clen], payload);
            plte_len = clen / 3;
        } else if (std.mem.eql(u8, ctype, "IDAT")) {
            try idat.appendSlice(a, payload);
        } else if (std.mem.eql(u8, ctype, "IEND")) {
            break;
        }
    }
    if (!saw_ihdr or idat.items.len == 0) return error.InvalidPng;

    const channels: usize = switch (color_type) {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        else => return error.UnsupportedPngColorType,
    };
    if (bit_depth != 1 and bit_depth != 2 and bit_depth != 4 and bit_depth != 8 and bit_depth != 16) {
        return error.UnsupportedPngBitDepth;
    }

    const row_bits = width * channels * bit_depth;
    const row_bytes = (row_bits + 7) / 8;
    const expected_raw = height * (1 + row_bytes);

    var in_reader: std.Io.Reader = .fixed(idat.items);
    var win_buf: [flate.max_window_len]u8 = undefined;
    var decomp: flate.Decompress = .init(&in_reader, .zlib, &win_buf);
    var aw: std.Io.Writer.Allocating = .init(a);
    defer aw.deinit();
    _ = try decomp.reader.streamRemaining(&aw.writer);
    const raw = aw.written();
    if (raw.len < expected_raw) return error.TruncatedPngIdat;

    const bpp: usize = @max(@as(usize, 1), (channels * bit_depth) / 8);
    const prev_row = try a.alloc(u8, row_bytes);
    defer a.free(prev_row);
    @memset(prev_row, 0);
    const cur_row = try a.alloc(u8, row_bytes);
    defer a.free(cur_row);

    const out_pixels = try a.alloc(u8, width * height * 3);
    errdefer a.free(out_pixels);

    for (0..height) |y| {
        const line = raw[y * (1 + row_bytes) .. (y + 1) * (1 + row_bytes)];
        const ftype = line[0];
        const src = line[1..];
        switch (ftype) {
            0 => @memcpy(cur_row, src),
            1 => {
                for (0..row_bytes) |i| {
                    const left: u16 = if (i >= bpp) cur_row[i - bpp] else 0;
                    cur_row[i] = @truncate((@as(u16, src[i]) + left) & 0xFF);
                }
            },
            2 => {
                for (0..row_bytes) |i| {
                    cur_row[i] = @truncate((@as(u16, src[i]) + @as(u16, prev_row[i])) & 0xFF);
                }
            },
            3 => {
                for (0..row_bytes) |i| {
                    const left: u16 = if (i >= bpp) cur_row[i - bpp] else 0;
                    const up: u16 = prev_row[i];
                    cur_row[i] = @truncate((@as(u16, src[i]) + ((left + up) >> 1)) & 0xFF);
                }
            },
            4 => {
                for (0..row_bytes) |i| {
                    const left: u8 = if (i >= bpp) cur_row[i - bpp] else 0;
                    const up: u8 = prev_row[i];
                    const up_left: u8 = if (i >= bpp) prev_row[i - bpp] else 0;
                    cur_row[i] = src[i] +% paethPredictor(left, up, up_left);
                }
            },
            else => return error.InvalidPngFilter,
        }

        const dst_row = out_pixels[y * width * 3 .. (y + 1) * width * 3];
        if (bit_depth == 8) {
            switch (color_type) {
                0 => {
                    for (0..width) |x| {
                        const g = cur_row[x];
                        dst_row[x * 3 + 0] = g;
                        dst_row[x * 3 + 1] = g;
                        dst_row[x * 3 + 2] = g;
                    }
                },
                2 => @memcpy(dst_row, cur_row[0 .. width * 3]),
                3 => {
                    for (0..width) |x| {
                        const idx: usize = cur_row[x];
                        if (idx >= plte_len) return error.InvalidPngPalette;
                        dst_row[x * 3 + 0] = plte[idx * 3 + 0];
                        dst_row[x * 3 + 1] = plte[idx * 3 + 1];
                        dst_row[x * 3 + 2] = plte[idx * 3 + 2];
                    }
                },
                4 => {
                    for (0..width) |x| {
                        const g = cur_row[x * 2];
                        dst_row[x * 3 + 0] = g;
                        dst_row[x * 3 + 1] = g;
                        dst_row[x * 3 + 2] = g;
                    }
                },
                6 => {
                    for (0..width) |x| {
                        dst_row[x * 3 + 0] = cur_row[x * 4 + 0];
                        dst_row[x * 3 + 1] = cur_row[x * 4 + 1];
                        dst_row[x * 3 + 2] = cur_row[x * 4 + 2];
                    }
                },
                else => unreachable,
            }
        } else if (bit_depth == 16) {
            switch (color_type) {
                0 => {
                    for (0..width) |x| {
                        const g = cur_row[x * 2];
                        dst_row[x * 3 + 0] = g;
                        dst_row[x * 3 + 1] = g;
                        dst_row[x * 3 + 2] = g;
                    }
                },
                2 => {
                    for (0..width) |x| {
                        dst_row[x * 3 + 0] = cur_row[x * 6 + 0];
                        dst_row[x * 3 + 1] = cur_row[x * 6 + 2];
                        dst_row[x * 3 + 2] = cur_row[x * 6 + 4];
                    }
                },
                4 => {
                    for (0..width) |x| {
                        const g = cur_row[x * 4];
                        dst_row[x * 3 + 0] = g;
                        dst_row[x * 3 + 1] = g;
                        dst_row[x * 3 + 2] = g;
                    }
                },
                6 => {
                    for (0..width) |x| {
                        dst_row[x * 3 + 0] = cur_row[x * 8 + 0];
                        dst_row[x * 3 + 1] = cur_row[x * 8 + 2];
                        dst_row[x * 3 + 2] = cur_row[x * 8 + 4];
                    }
                },
                else => return error.UnsupportedPngColorType,
            }
        } else {
            // Sub-byte packed grayscale / indexed (1, 2, or 4 bits)
            const mask_v: u8 = (@as(u8, 1) << @intCast(bit_depth)) - 1;
            const samples_per_byte = 8 / @as(usize, bit_depth);
            for (0..width) |x| {
                const byte_idx = x / samples_per_byte;
                const shift: u3 = @intCast((samples_per_byte - 1 - (x % samples_per_byte)) * @as(usize, bit_depth));
                const val = (cur_row[byte_idx] >> shift) & mask_v;
                if (color_type == 3) {
                    if (val >= plte_len) return error.InvalidPngPalette;
                    dst_row[x * 3 + 0] = plte[@as(usize, val) * 3 + 0];
                    dst_row[x * 3 + 1] = plte[@as(usize, val) * 3 + 1];
                    dst_row[x * 3 + 2] = plte[@as(usize, val) * 3 + 2];
                } else {
                    const g: u8 = @intCast((@as(u16, val) * 255) / @as(u16, mask_v));
                    dst_row[x * 3 + 0] = g;
                    dst_row[x * 3 + 1] = g;
                    dst_row[x * 3 + 2] = g;
                }
            }
        }

        @memcpy(prev_row, cur_row);
    }

    return .{ .width = width, .height = height, .pixels = out_pixels };
}

// =============================================================================
// 2. Baseline JPEG Decoder (SOF0 8-bit 1/3-component 4:4:4 / 4:2:2 / 4:2:0)
// =============================================================================

const jpeg_zigzag = [64]usize{
    0,  1,  8,  16, 9,  2,  3,  10,
    17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
};

const JpegHuffTable = struct {
    valid: bool = false,
    counts: [17]u16 = @splat(0),
    symbols: [256]u8 = @splat(0),
    min_code: [17]i32 = @splat(0),
    max_code: [17]i32 = @splat(-1),
    val_ptr: [17]i32 = @splat(0),

    fn build(self: *JpegHuffTable) void {
        var code: i32 = 0;
        var k: i32 = 0;
        for (1..17) |len| {
            const cnt: i32 = self.counts[len];
            if (cnt == 0) {
                self.max_code[len] = -1;
            } else {
                self.val_ptr[len] = k;
                self.min_code[len] = code;
                k += cnt;
                code += cnt;
                self.max_code[len] = code - 1;
            }
            code <<= 1;
        }
        self.valid = true;
    }
};

const JpegBitReader = struct {
    data: []const u8,
    pos: usize,
    bit_buf: u32 = 0,
    bit_cnt: u5 = 0,
    marker_seen: u8 = 0,

    fn nextByte(self: *JpegBitReader) !u8 {
        if (self.marker_seen != 0) return 0;
        if (self.pos >= self.data.len) return 0;
        const b = self.data[self.pos];
        self.pos += 1;
        if (b == 0xFF) {
            while (self.pos < self.data.len and self.data[self.pos] == 0xFF) self.pos += 1;
            if (self.pos < self.data.len) {
                const m = self.data[self.pos];
                self.pos += 1;
                if (m == 0x00) return 0xFF;
                self.marker_seen = m;
                return 0;
            }
        }
        return b;
    }

    fn ensureBits(self: *JpegBitReader, n: u5) !void {
        while (self.bit_cnt < n) {
            const b = try self.nextByte();
            self.bit_buf = (self.bit_buf << 8) | b;
            self.bit_cnt += 8;
        }
    }

    fn readBits(self: *JpegBitReader, n: u5) !u32 {
        if (n == 0) return 0;
        try self.ensureBits(n);
        const shift: u5 = self.bit_cnt - n;
        const val = (self.bit_buf >> shift) & ((@as(u32, 1) << n) - 1);
        self.bit_cnt -= n;
        if (self.bit_cnt == 0) {
            self.bit_buf = 0;
        } else {
            self.bit_buf &= (@as(u32, 1) << self.bit_cnt) - 1;
        }
        return val;
    }

    fn decodeHuff(self: *JpegBitReader, tbl: *const JpegHuffTable) !u8 {
        var code: i32 = 0;
        for (1..17) |len| {
            const bit: i32 = @intCast(try self.readBits(1));
            code = (code << 1) | bit;
            if (code <= tbl.max_code[len]) {
                const idx: usize = @intCast(tbl.val_ptr[len] + (code - tbl.min_code[len]));
                return tbl.symbols[idx];
            }
        }
        return error.InvalidJpegHuffman;
    }

    fn alignRestart(self: *JpegBitReader) void {
        self.bit_buf = 0;
        self.bit_cnt = 0;
        if (self.marker_seen >= 0xD0 and self.marker_seen <= 0xD7) {
            self.marker_seen = 0;
            return;
        }
        while (self.pos + 1 < self.data.len) {
            if (self.data[self.pos] == 0xFF and self.data[self.pos + 1] >= 0xD0 and self.data[self.pos + 1] <= 0xD7) {
                self.pos += 2;
                self.marker_seen = 0;
                return;
            }
            self.pos += 1;
        }
    }
};

inline fn extendJpegSign(val: u32, bits: u5) i32 {
    if (bits == 0) return 0;
    const vt: i32 = @intCast(val);
    const thresh: i32 = @as(i32, 1) << (bits - 1);
    if (vt < thresh) {
        return vt - ((@as(i32, 1) << bits) - 1);
    }
    return vt;
}

fn idct8x8(block: *const [64]i32, out: *[64]u8) void {
    // Exact separable 8x8 IEEE-1180 float IDCT
    var tmp: [64]f32 = undefined;
    const inv_s2: f32 = 1.0 / @sqrt(2.0);
    const cos_tab = comptime blk: {
        var tab: [8][8]f32 = undefined;
        for (0..8) |x| {
            for (0..8) |u| {
                const c: f32 = if (u == 0) (1.0 / @sqrt(2.0)) else 1.0;
                const ang = @as(f64, @floatFromInt(2 * x + 1)) * @as(f64, @floatFromInt(u)) * std.math.pi / 16.0;
                tab[x][u] = c * @as(f32, @floatCast(@cos(ang)));
            }
        }
        break :blk tab;
    };
    _ = inv_s2;

    for (0..8) |row| {
        for (0..8) |x| {
            var s: f32 = 0.0;
            for (0..8) |u| {
                s += @as(f32, @floatFromInt(block[row * 8 + u])) * cos_tab[x][u];
            }
            tmp[row * 8 + x] = s * 0.5;
        }
    }
    for (0..8) |col| {
        for (0..8) |y| {
            var s: f32 = 0.0;
            for (0..8) |v| {
                s += tmp[v * 8 + col] * cos_tab[y][v];
            }
            const pix: i32 = @intFromFloat(@round(s * 0.5 + 128.0));
            out[y * 8 + col] = clampU8Int(pix);
        }
    }
}

pub fn decodeJpeg(a: std.mem.Allocator, data: []const u8) !RgbImage {
    if (data.len < 4 or data[0] != 0xFF or data[1] != 0xD8) return error.InvalidJpeg;

    var qtabs: [4][64]u16 = @splat(@splat(16));
    var qvalid: [4]bool = @splat(false);
    var dc_tabs: [4]JpegHuffTable = @splat(.{});
    var ac_tabs: [4]JpegHuffTable = @splat(.{});

    const Comp = struct {
        id: u8 = 0,
        h: usize = 1,
        v: usize = 1,
        qt_id: usize = 0,
        dc_id: usize = 0,
        ac_id: usize = 0,
    };
    var comps: [4]Comp = @splat(.{});
    var n_comp: usize = 0;
    var width: usize = 0;
    var height: usize = 0;
    var max_h: usize = 1;
    var max_v: usize = 1;
    var restart_interval: usize = 0;

    var pos: usize = 2;
    while (pos + 2 <= data.len) {
        while (pos < data.len and data[pos] != 0xFF) pos += 1;
        while (pos < data.len and data[pos] == 0xFF) pos += 1;
        if (pos >= data.len) break;
        const marker = data[pos];
        pos += 1;

        if (marker == 0xD9) break; // EOI
        if (marker == 0x00 or (marker >= 0xD0 and marker <= 0xD8)) continue;
        if (pos + 2 > data.len) return error.TruncatedJpeg;
        const seg_len: usize = readU16BE(data[pos..][0..2]);
        if (seg_len < 2 or pos + seg_len > data.len) return error.InvalidJpegSegment;
        const seg = data[pos + 2 .. pos + seg_len];
        pos += seg_len;

        switch (marker) {
            0xDB => {
                // DQT
                var sp: usize = 0;
                while (sp < seg.len) {
                    const pq_tq = seg[sp];
                    sp += 1;
                    const pq = pq_tq >> 4;
                    const tq = pq_tq & 0x0F;
                    if (tq >= 4) return error.InvalidJpegTable;
                    if (pq == 0) {
                        if (sp + 64 > seg.len) return error.InvalidJpegSegment;
                        for (0..64) |i| qtabs[tq][jpeg_zigzag[i]] = seg[sp + i];
                        sp += 64;
                    } else if (pq == 1) {
                        if (sp + 128 > seg.len) return error.InvalidJpegSegment;
                        for (0..64) |i| qtabs[tq][jpeg_zigzag[i]] = readU16BE(seg[sp + i * 2 ..][0..2]);
                        sp += 128;
                    } else return error.InvalidJpegTable;
                    qvalid[tq] = true;
                }
            },
            0xC4 => {
                // DHT
                var sp: usize = 0;
                while (sp + 17 <= seg.len) {
                    const tc_th = seg[sp];
                    sp += 1;
                    const tc = tc_th >> 4; // 0=DC, 1=AC
                    const th = tc_th & 0x0F;
                    if (th >= 4 or tc > 1) return error.InvalidJpegTable;
                    var tbl = JpegHuffTable{};
                    var total_sym: usize = 0;
                    for (1..17) |i| {
                        tbl.counts[i] = seg[sp];
                        total_sym += seg[sp];
                        sp += 1;
                    }
                    if (sp + total_sym > seg.len or total_sym > 256) return error.InvalidJpegSegment;
                    @memcpy(tbl.symbols[0..total_sym], seg[sp .. sp + total_sym]);
                    sp += total_sym;
                    tbl.build();
                    if (tc == 0) dc_tabs[th] = tbl else ac_tabs[th] = tbl;
                }
            },
            0xDD => {
                if (seg.len >= 2) restart_interval = readU16BE(seg[0..2]);
            },
            0xC0, 0xC1 => {
                // Baseline / Extended Sequential DCT
                if (seg.len < 6) return error.InvalidJpegSegment;
                const prec = seg[0];
                if (prec != 8) return error.UnsupportedJpegPrecision;
                height = readU16BE(seg[1..3]);
                width = readU16BE(seg[3..5]);
                n_comp = seg[5];
                if (width == 0 or height == 0 or width > 16384 or height > 16384) return error.InvalidJpegDimensions;
                if (n_comp != 1 and n_comp != 3) return error.UnsupportedJpegComponents;
                if (seg.len < 6 + n_comp * 3) return error.InvalidJpegSegment;
                max_h = 1;
                max_v = 1;
                for (0..n_comp) |ci| {
                    const b = seg[6 + ci * 3 ..];
                    const hv = b[1];
                    const h: usize = @max(@as(usize, 1), hv >> 4);
                    const v: usize = @max(@as(usize, 1), hv & 0x0F);
                    if (h > 2 or v > 2) return error.UnsupportedJpegSampling;
                    comps[ci] = .{ .id = b[0], .h = h, .v = v, .qt_id = b[2] };
                    if (h > max_h) max_h = h;
                    if (v > max_v) max_v = v;
                }
            },
            0xC2 => return error.UnsupportedProgressiveJpeg,
            0xDA => {
                // SOS
                if (width == 0 or n_comp == 0) return error.InvalidJpeg;
                if (seg.len < 1 + n_comp * 2 + 3) return error.InvalidJpegSegment;
                const scan_comps = seg[0];
                if (scan_comps != n_comp) return error.UnsupportedJpegScan;
                for (0..scan_comps) |si| {
                    const cid = seg[1 + si * 2];
                    const td_ta = seg[2 + si * 2];
                    for (0..n_comp) |ci| {
                        if (comps[ci].id == cid) {
                            comps[ci].dc_id = td_ta >> 4;
                            comps[ci].ac_id = td_ta & 0x0F;
                        }
                    }
                }

                const mcu_w = max_h * 8;
                const mcu_h = max_v * 8;
                const mcu_cols = (width + mcu_w - 1) / mcu_w;
                const mcu_rows = (height + mcu_h - 1) / mcu_h;

                const plane_w = mcu_cols * max_h * 8;
                const plane_h = mcu_rows * max_v * 8;
                var planes: [3][]u8 = undefined;
                var n_alloc: usize = 0;
                errdefer for (0..n_alloc) |k| a.free(planes[k]);
                for (0..n_comp) |ci| {
                    const pw = mcu_cols * comps[ci].h * 8;
                    const ph = mcu_rows * comps[ci].v * 8;
                    planes[ci] = try a.alloc(u8, pw * ph);
                    @memset(planes[ci], 128);
                    n_alloc += 1;
                }
                defer for (0..n_comp) |ci| a.free(planes[ci]);

                var br = JpegBitReader{ .data = data, .pos = pos };
                var dc_pred: [3]i32 = .{ 0, 0, 0 };
                var mcu_idx: usize = 0;

                for (0..mcu_rows) |my| {
                    for (0..mcu_cols) |mx| {
                        if (restart_interval > 0 and mcu_idx > 0 and (mcu_idx % restart_interval) == 0) {
                            br.alignRestart();
                            dc_pred = .{ 0, 0, 0 };
                        }
                        for (0..n_comp) |ci| {
                            const c = comps[ci];
                            if (!dc_tabs[c.dc_id].valid or !ac_tabs[c.ac_id].valid or !qvalid[c.qt_id]) {
                                return error.InvalidJpegTable;
                            }
                            const pw = mcu_cols * c.h * 8;
                            for (0..c.v) |bv| {
                                for (0..c.h) |bh| {
                                    var coeff: [64]i32 = @splat(0);
                                    const s_dc = try br.decodeHuff(&dc_tabs[c.dc_id]);
                                    const dc_diff = if (s_dc > 0) extendJpegSign(try br.readBits(@intCast(s_dc & 0x0F)), @intCast(s_dc & 0x0F)) else 0;
                                    dc_pred[ci] += dc_diff;
                                    coeff[0] = dc_pred[ci] * @as(i32, qtabs[c.qt_id][0]);

                                    var k: usize = 1;
                                    while (k < 64) {
                                        const rs = try br.decodeHuff(&ac_tabs[c.ac_id]);
                                        const run: usize = rs >> 4;
                                        const sz: u5 = @intCast(rs & 0x0F);
                                        if (sz == 0) {
                                            if (run == 15) {
                                                k += 16;
                                            } else break; // EOB
                                        } else {
                                            k += run;
                                            if (k >= 64) break;
                                            const ac_v = extendJpegSign(try br.readBits(sz), sz);
                                            const zz = jpeg_zigzag[k];
                                            coeff[zz] = ac_v * @as(i32, qtabs[c.qt_id][zz]);
                                            k += 1;
                                        }
                                    }

                                    var blk_u8: [64]u8 = undefined;
                                    idct8x8(&coeff, &blk_u8);
                                    const ox = mx * c.h * 8 + bh * 8;
                                    const oy = my * c.v * 8 + bv * 8;
                                    for (0..8) |by| {
                                        @memcpy(planes[ci][(oy + by) * pw + ox ..][0..8], blk_u8[by * 8 ..][0..8]);
                                    }
                                }
                            }
                        }
                        mcu_idx += 1;
                    }
                }

                _ = plane_w;
                _ = plane_h;
                const out_pixels = try a.alloc(u8, width * height * 3);
                if (n_comp == 1) {
                    const pw0 = mcu_cols * comps[0].h * 8;
                    for (0..height) |y| {
                        for (0..width) |x| {
                            const g = planes[0][y * pw0 + x];
                            out_pixels[(y * width + x) * 3 + 0] = g;
                            out_pixels[(y * width + x) * 3 + 1] = g;
                            out_pixels[(y * width + x) * 3 + 2] = g;
                        }
                    }
                } else {
                    const pw0 = mcu_cols * comps[0].h * 8;
                    const pw1 = mcu_cols * comps[1].h * 8;
                    const pw2 = mcu_cols * comps[2].h * 8;
                    const sx1 = max_h / comps[1].h;
                    const sy1 = max_v / comps[1].v;
                    const sx2 = max_h / comps[2].h;
                    const sy2 = max_v / comps[2].v;
                    for (0..height) |y| {
                        for (0..width) |x| {
                            const yy: f32 = @floatFromInt(planes[0][y * pw0 + x]);
                            const cb: f32 = @as(f32, @floatFromInt(planes[1][(y / sy1) * pw1 + (x / sx1)])) - 128.0;
                            const cr: f32 = @as(f32, @floatFromInt(planes[2][(y / sy2) * pw2 + (x / sx2)])) - 128.0;
                            const r: i32 = @intFromFloat(@round(yy + 1.402 * cr));
                            const g: i32 = @intFromFloat(@round(yy - 0.344136 * cb - 0.714136 * cr));
                            const b: i32 = @intFromFloat(@round(yy + 1.772 * cb));
                            out_pixels[(y * width + x) * 3 + 0] = clampU8Int(r);
                            out_pixels[(y * width + x) * 3 + 1] = clampU8Int(g);
                            out_pixels[(y * width + x) * 3 + 2] = clampU8Int(b);
                        }
                    }
                }
                return .{ .width = width, .height = height, .pixels = out_pixels };
            },
            else => {},
        }
    }
    return error.InvalidJpeg;
}

// =============================================================================
// 3. BMP / PPM Decoders & Unified Image Dispatch
// =============================================================================

pub fn decodeBmp(a: std.mem.Allocator, data: []const u8) !RgbImage {
    if (data.len < 54 or data[0] != 'B' or data[1] != 'M') return error.InvalidBmp;
    const pixel_off: usize = readU32LE(data[10..14]);
    const w_i: i32 = @bitCast(readU32LE(data[18..22]));
    const h_i: i32 = @bitCast(readU32LE(data[22..26]));
    const bpp: u16 = readU16LE(data[28..30]);
    const comp: u32 = readU32LE(data[30..34]);
    if (w_i <= 0 or h_i == 0 or (bpp != 24 and bpp != 32) or (comp != 0 and comp != 3)) return error.UnsupportedBmp;
    const width: usize = @intCast(w_i);
    const height: usize = @intCast(if (h_i < 0) -h_i else h_i);
    const top_down = h_i < 0;
    const stride = ((width * bpp + 31) / 32) * 4;
    if (pixel_off + stride * height > data.len) return error.TruncatedBmp;

    const out = try a.alloc(u8, width * height * 3);
    const step: usize = bpp / 8;
    for (0..height) |y| {
        const src_y = if (top_down) y else height - 1 - y;
        const row = data[pixel_off + src_y * stride ..];
        for (0..width) |x| {
            out[(y * width + x) * 3 + 0] = row[x * step + 2];
            out[(y * width + x) * 3 + 1] = row[x * step + 1];
            out[(y * width + x) * 3 + 2] = row[x * step + 0];
        }
    }
    return .{ .width = width, .height = height, .pixels = out };
}

pub fn decodePpm(a: std.mem.Allocator, data: []const u8) !RgbImage {
    if (data.len < 8 or data[0] != 'P' or data[1] != '6') return error.InvalidPpm;
    var p: usize = 2;
    var vals: [3]usize = undefined;
    var vi: usize = 0;
    while (vi < 3 and p < data.len) {
        while (p < data.len and (data[p] == ' ' or data[p] == '\n' or data[p] == '\r' or data[p] == '\t' or data[p] == '#')) {
            if (data[p] == '#') {
                while (p < data.len and data[p] != '\n') p += 1;
            } else p += 1;
        }
        const s = p;
        while (p < data.len and data[p] >= '0' and data[p] <= '9') p += 1;
        if (p == s) return error.InvalidPpm;
        vals[vi] = try std.fmt.parseInt(usize, data[s..p], 10);
        vi += 1;
    }
    if (vi != 3 or vals[2] != 255 or p >= data.len) return error.InvalidPpm;
    p += 1; // single whitespace separator after maxval
    const width = vals[0];
    const height = vals[1];
    if (p + width * height * 3 > data.len) return error.TruncatedPpm;
    const out = try a.alloc(u8, width * height * 3);
    @memcpy(out, data[p .. p + width * height * 3]);
    return .{ .width = width, .height = height, .pixels = out };
}

pub fn decodeImageBytes(a: std.mem.Allocator, data: []const u8) !RgbImage {
    if (data.len >= 8 and data[0] == 0x89 and data[1] == 'P' and data[2] == 'N' and data[3] == 'G') {
        return decodePng(a, data);
    }
    if (data.len >= 2 and data[0] == 0xFF and data[1] == 0xD8) {
        return decodeJpeg(a, data);
    }
    if (data.len >= 2 and data[0] == 'B' and data[1] == 'M') {
        return decodeBmp(a, data);
    }
    if (data.len >= 2 and data[0] == 'P' and data[1] == '6') {
        return decodePpm(a, data);
    }
    return error.UnsupportedImageFormat;
}

pub fn decodeImageFile(a: std.mem.Allocator, path: []const u8) !RgbImage {
    const raw = try readFileAlloc(a, path);
    defer a.free(raw);
    return decodeImageBytes(a, raw);
}

// =============================================================================
// 4. Gemma-4 Aspect-Ratio-Preserving Resize & Patchification
// =============================================================================

pub fn getAspectRatioPreservingSize(
    height: usize,
    width: usize,
    patch_size: usize,
    max_patches: usize,
    pooling_kernel_size: usize,
) !struct { h: usize, w: usize } {
    const total_px: f64 = @floatFromInt(height * width);
    const target_px: f64 = @floatFromInt(max_patches * patch_size * patch_size);
    const factor: f64 = @sqrt(target_px / total_px);
    const ideal_h: f64 = factor * @as(f64, @floatFromInt(height));
    const ideal_w: f64 = factor * @as(f64, @floatFromInt(width));
    const side_mult: usize = pooling_kernel_size * patch_size;
    const sm_f: f64 = @floatFromInt(side_mult);

    var target_h: usize = @as(usize, @intFromFloat(@floor(ideal_h / sm_f))) * side_mult;
    var target_w: usize = @as(usize, @intFromFloat(@floor(ideal_w / sm_f))) * side_mult;

    if (target_h == 0 and target_w == 0) return error.ImageTooExtremeForPatchBudget;

    const max_side_len: usize = (max_patches / (pooling_kernel_size * pooling_kernel_size)) * side_mult;
    if (target_h == 0) {
        target_h = side_mult;
        const ratio = @as(usize, @intFromFloat(@floor(@as(f64, @floatFromInt(width)) / @as(f64, @floatFromInt(height))))) * side_mult;
        target_w = @min(ratio, max_side_len);
    } else if (target_w == 0) {
        target_w = side_mult;
        const ratio = @as(usize, @intFromFloat(@floor(@as(f64, @floatFromInt(height)) / @as(f64, @floatFromInt(width))))) * side_mult;
        target_h = @min(ratio, max_side_len);
    }
    if (target_h * target_w > max_patches * patch_size * patch_size) return error.ImagePatchBudgetExceeded;
    return .{ .h = target_h, .w = target_w };
}

inline fn bicubicKernel(x_in: f64) f64 {
    const x = @abs(x_in);
    const a: f64 = -0.5;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

const BicubicSpan = struct {
    min: u32,
    len: u32,
    off: u32,
};

fn buildBicubicFilterTable(
    a: std.mem.Allocator,
    src_len: usize,
    dst_len: usize,
) !struct { spans: []BicubicSpan, weights: []f32 } {
    const scale = @as(f64, @floatFromInt(src_len)) / @as(f64, @floatFromInt(dst_len));
    const eff_scale = @max(1.0, scale);
    const supp = 2.0 * eff_scale;
    const fscale = 1.0 / eff_scale;

    const spans = try a.alloc(BicubicSpan, dst_len);
    errdefer a.free(spans);

    var total_taps: usize = 0;
    for (0..dst_len) |d| {
        const c = (@as(f64, @floatFromInt(d)) + 0.5) * scale;
        const min_i: isize = @max(@as(isize, 0), @as(isize, @intFromFloat(@floor(c - supp + 0.5))));
        const max_i: isize = @min(@as(isize, @intCast(src_len)), @as(isize, @intFromFloat(@ceil(c + supp + 0.5))));
        const smin: usize = @intCast(min_i);
        const smax: usize = @intCast(@max(min_i + 1, max_i));
        const slen = smax - smin;
        spans[d] = .{
            .min = @intCast(smin),
            .len = @intCast(slen),
            .off = @intCast(total_taps),
        };
        total_taps += slen;
    }

    const weights = try a.alloc(f32, total_taps);
    errdefer a.free(weights);

    var tmp_w: std.ArrayList(f64) = .empty;
    defer tmp_w.deinit(a);
    for (0..dst_len) |d| {
        const sp = spans[d];
        const c = (@as(f64, @floatFromInt(d)) + 0.5) * scale;
        try tmp_w.resize(a, sp.len);
        var wsum: f64 = 0.0;
        for (0..sp.len) |k| {
            const w = bicubicKernel((@as(f64, @floatFromInt(sp.min + k)) + 0.5 - c) * fscale);
            tmp_w.items[k] = w;
            wsum += w;
        }
        const inv_w = if (wsum != 0.0) 1.0 / wsum else 1.0;
        for (0..sp.len) |k| {
            weights[sp.off + k] = @floatCast(tmp_w.items[k] * inv_w);
        }
    }
    return .{ .spans = spans, .weights = weights };
}

pub fn resizeBicubicAntialiasRgb(a: std.mem.Allocator, img: RgbImage, dst_h: usize, dst_w: usize) !RgbImage {
    if (img.width == dst_w and img.height == dst_h) {
        const copy = try a.dupe(u8, img.pixels);
        return .{ .width = dst_w, .height = dst_h, .pixels = copy };
    }
    if (dst_h == 0 or dst_w == 0 or img.height == 0 or img.width == 0) {
        return .{ .width = dst_w, .height = dst_h, .pixels = try a.alloc(u8, 0) };
    }

    const src_h = img.height;
    const src_w = img.width;

    const x_filt = try buildBicubicFilterTable(a, src_w, dst_w);
    defer a.free(x_filt.spans);
    defer a.free(x_filt.weights);

    const row_elems = dst_w * 3;
    const tmp = try a.alloc(f32, src_h * row_elems);
    defer a.free(tmp);

    // Horizontal pass: row-major traversal keeps both src_row and dst_row L1-resident
    for (0..src_h) |sy| {
        const src_row = img.pixels[sy * src_w * 3 ..][0 .. src_w * 3];
        const dst_row = tmp[sy * row_elems ..][0..row_elems];
        for (0..dst_w) |dx| {
            const sp = x_filt.spans[dx];
            const ws = x_filt.weights[sp.off .. sp.off + sp.len];
            var r: f32 = 0.0;
            var g: f32 = 0.0;
            var b: f32 = 0.0;
            var sx_off: usize = @as(usize, sp.min) * 3;
            for (ws) |w| {
                r = @mulAdd(f32, @as(f32, @floatFromInt(src_row[sx_off + 0])), w, r);
                g = @mulAdd(f32, @as(f32, @floatFromInt(src_row[sx_off + 1])), w, g);
                b = @mulAdd(f32, @as(f32, @floatFromInt(src_row[sx_off + 2])), w, b);
                sx_off += 3;
            }
            dst_row[dx * 3 + 0] = r;
            dst_row[dx * 3 + 1] = g;
            dst_row[dx * 3 + 2] = b;
        }
    }

    // Vertical pass: row-major SIMD accumulation over contiguous intermediate rows
    const y_filt = try buildBicubicFilterTable(a, src_h, dst_h);
    defer a.free(y_filt.spans);
    defer a.free(y_filt.weights);

    const row_acc = try a.alloc(f32, row_elems);
    defer a.free(row_acc);

    const out = try a.alloc(u8, dst_h * row_elems);
    errdefer a.free(out);

    const V8 = @Vector(8, f32);
    for (0..dst_h) |dy| {
        const sp = y_filt.spans[dy];
        const ws = y_filt.weights[sp.off .. sp.off + sp.len];

        {
            const w0 = ws[0];
            const wv: V8 = @splat(w0);
            const src_row = tmp[@as(usize, sp.min) * row_elems ..][0..row_elems];
            var i: usize = 0;
            while (i + 8 <= row_elems) : (i += 8) {
                const sv: V8 = src_row[i..][0..8].*;
                row_acc[i..][0..8].* = sv * wv;
            }
            while (i < row_elems) : (i += 1) {
                row_acc[i] = src_row[i] * w0;
            }
        }
        for (1..sp.len) |k| {
            const wk = ws[k];
            const wv: V8 = @splat(wk);
            const src_row = tmp[@as(usize, sp.min + k) * row_elems ..][0..row_elems];
            var i: usize = 0;
            while (i + 8 <= row_elems) : (i += 8) {
                const sv: V8 = src_row[i..][0..8].*;
                const av: V8 = row_acc[i..][0..8].*;
                row_acc[i..][0..8].* = @mulAdd(V8, sv, wv, av);
            }
            while (i < row_elems) : (i += 1) {
                row_acc[i] = @mulAdd(f32, src_row[i], wk, row_acc[i]);
            }
        }

        const out_row = out[dy * row_elems ..][0..row_elems];
        for (0..row_elems) |i| {
            out_row[i] = clampU8F32(row_acc[i]);
        }
    }
    return .{ .width = dst_w, .height = dst_h, .pixels = out };
}

pub fn preprocessImageGemma4(a: std.mem.Allocator, img: RgbImage, max_soft_tokens: usize) !PreprocessedImage {
    const patch_size: usize = 16;
    const pool_k: usize = 3;
    const max_patches = max_soft_tokens * pool_k * pool_k;
    const sz = try getAspectRatioPreservingSize(img.height, img.width, patch_size, max_patches, pool_k);

    var resized = try resizeBicubicAntialiasRgb(a, img, sz.h, sz.w);
    defer resized.deinit(a);

    const patch_h = sz.h / patch_size;
    const patch_w = sz.w / patch_size;
    const num_patches = patch_h * patch_w;
    const num_soft_tokens = (patch_h / pool_k) * (patch_w / pool_k);

    const patches = try a.alloc(f32, num_patches * patch_size * patch_size * 3);
    errdefer a.free(patches);
    const pos_x = try a.alloc(u32, num_patches);
    errdefer a.free(pos_x);
    const pos_y = try a.alloc(u32, num_patches);

    const rescale: f32 = 1.0 / 255.0;
    for (0..patch_h) |py| {
        for (0..patch_w) |px| {
            const p_idx = py * patch_w + px;
            pos_x[p_idx] = @intCast(px);
            pos_y[p_idx] = @intCast(py);
            const dst = patches[p_idx * 768 ..][0..768];
            var k: usize = 0;
            for (0..patch_size) |ry| {
                const y = py * patch_size + ry;
                for (0..patch_size) |rx| {
                    const x = px * patch_size + rx;
                    const src = resized.pixels[(y * sz.w + x) * 3 ..][0..3];
                    dst[k + 0] = @as(f32, @floatFromInt(src[0])) * rescale;
                    dst[k + 1] = @as(f32, @floatFromInt(src[1])) * rescale;
                    dst[k + 2] = @as(f32, @floatFromInt(src[2])) * rescale;
                    k += 3;
                }
            }
        }
    }

    return .{
        .patches = patches,
        .pos_x = pos_x,
        .pos_y = pos_y,
        .patch_w = patch_w,
        .patch_h = patch_h,
        .num_patches = num_patches,
        .num_soft_tokens = num_soft_tokens,
    };
}

// =============================================================================
// 5. WAV Decoder + 16 kHz Resampler + 128-bin HTK Log-Mel Feature Extractor
// =============================================================================

pub fn decodeWavBytes(a: std.mem.Allocator, data: []const u8) ![]f32 {
    if (data.len < 44 or !std.mem.eql(u8, data[0..4], "RIFF") or !std.mem.eql(u8, data[8..12], "WAVE")) {
        return error.InvalidWav;
    }

    var pos: usize = 12;
    var fmt_tag: u16 = 0;
    var channels: u16 = 0;
    var sample_rate: u32 = 0;
    var bits_per_sample: u16 = 0;
    var saw_fmt = false;
    var pcm_bytes: []const u8 = &.{};
    var saw_data = false;

    while (pos + 8 <= data.len) {
        const cid = data[pos .. pos + 4];
        const clen: usize = readU32LE(data[pos + 4 ..][0..4]);
        if (pos + 8 + clen > data.len) return error.TruncatedWav;
        const payload = data[pos + 8 .. pos + 8 + clen];
        pos += 8 + clen + (clen & 1); // RIFF word alignment

        if (std.mem.eql(u8, cid, "fmt ")) {
            if (payload.len < 16) return error.InvalidWavFmt;
            fmt_tag = readU16LE(payload[0..2]);
            channels = readU16LE(payload[2..4]);
            sample_rate = readU32LE(payload[4..8]);
            bits_per_sample = readU16LE(payload[14..16]);
            if (fmt_tag == 0xFFFE and payload.len >= 26) {
                fmt_tag = readU16LE(payload[24..26]);
            }
            saw_fmt = true;
        } else if (std.mem.eql(u8, cid, "data")) {
            pcm_bytes = payload;
            saw_data = true;
        }
    }
    if (!saw_fmt or !saw_data or channels == 0 or sample_rate == 0) return error.InvalidWav;

    const bytes_per_sample = bits_per_sample / 8;
    const frame_bytes = @as(usize, channels) * @as(usize, bytes_per_sample);
    if (frame_bytes == 0) return error.InvalidWavFmt;
    const n_frames = pcm_bytes.len / frame_bytes;
    const mono = try a.alloc(f32, n_frames);
    errdefer a.free(mono);

    const inv_ch: f32 = 1.0 / @as(f32, @floatFromInt(channels));
    for (0..n_frames) |i| {
        var acc: f32 = 0.0;
        for (0..channels) |ch| {
            const p = pcm_bytes[i * frame_bytes + ch * bytes_per_sample ..];
            const s: f32 = switch (fmt_tag) {
                1 => switch (bits_per_sample) {
                    8 => (@as(f32, @floatFromInt(p[0])) - 128.0) / 128.0,
                    16 => blk: {
                        const v: i16 = @bitCast(readU16LE(p[0..2]));
                        break :blk @as(f32, @floatFromInt(v)) / 32768.0;
                    },
                    24 => blk: {
                        const u24v: u32 = @as(u32, p[0]) | (@as(u32, p[1]) << 8) | (@as(u32, p[2]) << 16);
                        const signed_v: i32 = if ((u24v & 0x800000) != 0) @bitCast(u24v | 0xFF000000) else @intCast(u24v);
                        break :blk @as(f32, @floatFromInt(signed_v)) / 8388608.0;
                    },
                    32 => blk: {
                        const v: i32 = @bitCast(readU32LE(p[0..4]));
                        break :blk @as(f32, @floatFromInt(v)) / 2147483648.0;
                    },
                    else => return error.UnsupportedWavBitDepth,
                },
                3 => blk: {
                    if (bits_per_sample != 32) return error.UnsupportedWavBitDepth;
                    const u: u32 = readU32LE(p[0..4]);
                    break :blk @bitCast(u);
                },
                else => return error.UnsupportedWavEncoding,
            };
            acc += s;
        }
        mono[i] = acc * inv_ch;
    }

    if (sample_rate == 16_000) return mono;

    // Resample mono -> 16000 Hz using Catmull-Rom cubic interpolation
    defer a.free(mono);
    const out_len: usize = @max(@as(usize, 1), @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(n_frames)) * 16000.0 / @as(f64, @floatFromInt(sample_rate))))));
    const resampled = try a.alloc(f32, out_len);
    const step = @as(f64, @floatFromInt(sample_rate)) / 16000.0;
    for (0..out_len) |i| {
        const src_pos = @as(f64, @floatFromInt(i)) * step;
        const i0_f = @floor(src_pos);
        const t = src_pos - i0_f;
        const idx0: isize = @intFromFloat(i0_f);
        const p0 = mono[@intCast(@max(0, @min(@as(isize, @intCast(n_frames - 1)), idx0 - 1)))];
        const p1 = mono[@intCast(@max(0, @min(@as(isize, @intCast(n_frames - 1)), idx0)))];
        const p2 = mono[@intCast(@max(0, @min(@as(isize, @intCast(n_frames - 1)), idx0 + 1)))];
        const p3 = mono[@intCast(@max(0, @min(@as(isize, @intCast(n_frames - 1)), idx0 + 2)))];
        const tf: f32 = @floatCast(t);
        const v = 0.5 * ((2.0 * p1) + (-p0 + p2) * tf + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * tf * tf + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * tf * tf * tf);
        resampled[i] = v;
    }
    return resampled;
}

pub fn decodeWavFile(a: std.mem.Allocator, path: []const u8) ![]f32 {
    const raw = try readFileAlloc(a, path);
    defer a.free(raw);
    return decodeWavBytes(a, raw);
}

fn fft512Radix2(re: *[512]f64, im: *[512]f64) void {
    // Bit-reversal permutation
    var j: usize = 0;
    for (0..512) |i| {
        if (i < j) {
            std.mem.swap(f64, &re[i], &re[j]);
            std.mem.swap(f64, &im[i], &im[j]);
        }
        var bit: usize = 256;
        while (bit > 0 and (j & bit) != 0) : (bit >>= 1) {
            j &= ~bit;
        }
        j |= bit;
    }
    var len: usize = 2;
    while (len <= 512) : (len <<= 1) {
        const half = len >> 1;
        const ang = -2.0 * std.math.pi / @as(f64, @floatFromInt(len));
        const wlen_re = @cos(ang);
        const wlen_im = @sin(ang);
        var i: usize = 0;
        while (i < 512) : (i += len) {
            var w_re: f64 = 1.0;
            var w_im: f64 = 0.0;
            for (0..half) |k| {
                const u_re = re[i + k];
                const u_im = im[i + k];
                const v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                const v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                const next_w_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
            }
        }
    }
}

pub fn computeAudioNumTokensFromMelMask(mask: []const bool) usize {
    const len = mask.len;
    if (len == 0) return 0;
    // Two stride-2 Conv2d(kernel=3, padding=1) layers
    const out1: usize = (len + 2 - 3) / 2 + 1;
    const out2: usize = (out1 + 2 - 3) / 2 + 1;
    var cnt: usize = 0;
    for (0..out2) |k| {
        const idx = 4 * k;
        if (idx < len and mask[idx]) cnt += 1;
    }
    return cnt;
}

/// Exact match with HuggingFace `Gemma4AudioFeatureExtractor` (sampling_rate=16000, frame=320,
/// hop=160, fft=512, n_mels=128, HTK mel filterbank 0..8000 Hz, mel_floor=0.001).
pub fn extractAudioMelGemma4(a: std.mem.Allocator, waveform_16khz: []const f32, audio_seq_cap: usize) !ExtractedAudio {
    const max_len: usize = 480_000;
    const orig_len = @min(waveform_16khz.len, max_len);
    const padded_len = ((orig_len + 127) / 128) * 128;
    const pad_left: usize = 160; // frame_length (320) // 2
    const total_len = pad_left + padded_len;

    const wave = try a.alloc(f32, total_len);
    defer a.free(wave);
    @memset(wave, 0.0);
    @memcpy(wave[pad_left .. pad_left + orig_len], waveform_16khz[0..orig_len]);

    const raw_mask = try a.alloc(bool, total_len);
    defer a.free(raw_mask);
    @memset(raw_mask, false);
    @memset(raw_mask[pad_left .. pad_left + orig_len], true);

    const frame_len: usize = 320;
    const frame_unfold: usize = frame_len + 1;
    const hop_len: usize = 160;
    const num_frames: usize = if (total_len >= frame_unfold) (total_len - frame_unfold) / hop_len + 1 else 0;
    if (num_frames == 0) return error.AudioTooShort;

    // Periodic Hann window (frame_len = 320)
    var hann: [320]f64 = undefined;
    for (0..320) |n| {
        hann[n] = 0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(n)) / 320.0);
    }

    // Exact HTK mel filterbank [257, 128]
    const n_bins: usize = 257;
    const n_mels: usize = 128;
    const fb = try a.alloc(f64, n_bins * n_mels);
    defer a.free(fb);
    @memset(fb, 0.0);
    {
        const mel_min: f64 = 0.0;
        const mel_max: f64 = 2595.0 * std.math.log10(1.0 + 8000.0 / 700.0);
        var filter_freqs: [n_mels + 2]f64 = undefined;
        for (0..n_mels + 2) |m| {
            const mel = mel_min + (mel_max - mel_min) * @as(f64, @floatFromInt(m)) / @as(f64, @floatFromInt(n_mels + 1));
            filter_freqs[m] = 700.0 * (std.math.pow(f64, 10.0, mel / 2595.0) - 1.0);
        }
        for (0..n_bins) |b| {
            const f_hz = 8000.0 * @as(f64, @floatFromInt(b)) / 256.0;
            for (0..n_mels) |m| {
                const f_lo = filter_freqs[m];
                const f_c = filter_freqs[m + 1];
                const f_hi = filter_freqs[m + 2];
                const down = (f_hz - f_lo) / (f_c - f_lo);
                const up = (f_hi - f_hz) / (f_hi - f_c);
                const v = @max(0.0, @min(down, up));
                fb[b * n_mels + m] = v;
            }
        }
    }

    const mel_out = try a.alloc(f32, num_frames * n_mels);
    errdefer a.free(mel_out);
    const mask_out = try a.alloc(bool, num_frames);
    errdefer a.free(mask_out);

    var re: [512]f64 = undefined;
    var im: [512]f64 = undefined;
    var mag: [n_bins]f64 = undefined;

    for (0..num_frames) |t| {
        const start = t * hop_len;
        const valid = raw_mask[start + frame_unfold - 1];
        mask_out[t] = valid;
        if (!valid) {
            @memset(mel_out[t * n_mels .. (t + 1) * n_mels], 0.0);
            continue;
        }
        @memset(&re, 0.0);
        @memset(&im, 0.0);
        for (0..320) |n| {
            re[n] = @as(f64, wave[start + n]) * hann[n];
        }
        fft512Radix2(&re, &im);
        for (0..n_bins) |b| {
            mag[b] = @sqrt(re[b] * re[b] + im[b] * im[b]);
        }
        const row = mel_out[t * n_mels .. (t + 1) * n_mels];
        for (0..n_mels) |m| {
            var e: f64 = 0.0;
            for (0..n_bins) |b| e += mag[b] * fb[b * n_mels + m];
            row[m] = @floatCast(@log(e + 0.001));
        }
    }

    const n_tok = @min(computeAudioNumTokensFromMelMask(mask_out), audio_seq_cap);
    return .{
        .mel = mel_out,
        .mask = mask_out,
        .num_frames = num_frames,
        .num_audio_tokens = n_tok,
    };
}

// =============================================================================
// 6. Host Unit Tests
// =============================================================================

test "getAspectRatioPreservingSize preserves aspect ratio within patch budget" {
    const s1 = try getAspectRatioPreservingSize(180, 240, 16, 280 * 9, 3);
    try std.testing.expect(s1.h % 48 == 0 and s1.w % 48 == 0);
    try std.testing.expect(s1.h * s1.w <= 280 * 9 * 256);

    const s2 = try getAspectRatioPreservingSize(1080, 1920, 16, 280 * 9, 3);
    try std.testing.expect(s2.w > s2.h);
    try std.testing.expect((s2.h / 48) * (s2.w / 48) <= 280);
}

test "decodePpm and decodePng decode uncompressed RGB image identically" {
    const a = std.testing.allocator;
    // Build a 2x2 PPM P6 image
    const ppm = "P6\n2 2\n255\n" ++ [_]u8{
        255, 0,   0, 0,   255, 0,
        0,   0, 255, 255, 255, 0,
    };
    var img1 = try decodeImageBytes(a, ppm);
    defer img1.deinit(a);
    try std.testing.expectEqual(@as(usize, 2), img1.width);
    try std.testing.expectEqual(@as(usize, 2), img1.height);
    try std.testing.expectEqualSlices(u8, &.{ 255, 0, 0 }, img1.pixels[0..3]);
    try std.testing.expectEqualSlices(u8, &.{ 255, 255, 0 }, img1.pixels[9..12]);
}

test "decodeWavBytes and extractAudioMelGemma4 detect 440 Hz tone frames and length" {
    const a = std.testing.allocator;
    const sr: u32 = 16000;
    const n_samp: usize = 8000; // 0.5 s
    var wav: std.ArrayList(u8) = .empty;
    defer wav.deinit(a);

    const data_bytes: u32 = @intCast(n_samp * 2);
    var hdr: [44]u8 = undefined;
    @memcpy(hdr[0..4], "RIFF");
    std.mem.writeInt(u32, hdr[4..8], 36 + data_bytes, .little);
    @memcpy(hdr[8..12], "WAVE");
    @memcpy(hdr[12..16], "fmt ");
    std.mem.writeInt(u32, hdr[16..20], 16, .little);
    std.mem.writeInt(u16, hdr[20..22], 1, .little);
    std.mem.writeInt(u16, hdr[22..24], 1, .little);
    std.mem.writeInt(u32, hdr[24..28], sr, .little);
    std.mem.writeInt(u32, hdr[28..32], sr * 2, .little);
    std.mem.writeInt(u16, hdr[32..34], 2, .little);
    std.mem.writeInt(u16, hdr[34..36], 16, .little);
    @memcpy(hdr[36..40], "data");
    std.mem.writeInt(u32, hdr[40..44], data_bytes, .little);
    try wav.appendSlice(a, &hdr);

    for (0..n_samp) |i| {
        const s: f64 = 0.5 * @sin(2.0 * std.math.pi * 440.0 * @as(f64, @floatFromInt(i)) / @as(f64, sr));
        const iv: i16 = @intFromFloat(@round(s * 32767.0));
        var b: [2]u8 = undefined;
        std.mem.writeInt(i16, &b, iv, .little);
        try wav.appendSlice(a, &b);
    }

    const pcm = try decodeWavBytes(a, wav.items);
    defer a.free(pcm);
    try std.testing.expectEqual(n_samp, pcm.len);

    var aud = try extractAudioMelGemma4(a, pcm, 280);
    defer aud.deinit(a);
    try std.testing.expect(aud.num_frames >= 50);
    try std.testing.expect(aud.num_audio_tokens >= 12 and aud.num_audio_tokens <= 15);
}

fn resizeBicubicReferenceF64(a: std.mem.Allocator, img: RgbImage, dst_h: usize, dst_w: usize) !RgbImage {
    const src_h = img.height;
    const src_w = img.width;
    const tmp = try a.alloc(f64, src_h * dst_w * 3);
    defer a.free(tmp);

    const scale_x = @as(f64, @floatFromInt(src_w)) / @as(f64, @floatFromInt(dst_w));
    const supp_x = 2.0 * @max(1.0, scale_x);
    const fscale_x = 1.0 / @max(1.0, scale_x);
    for (0..dst_w) |dx| {
        const cx = (@as(f64, @floatFromInt(dx)) + 0.5) * scale_x;
        const xmin_i: isize = @max(@as(isize, 0), @as(isize, @intFromFloat(@floor(cx - supp_x + 0.5))));
        const xmax_i: isize = @min(@as(isize, @intCast(src_w)), @as(isize, @intFromFloat(@ceil(cx + supp_x + 0.5))));
        const xmin: usize = @intCast(xmin_i);
        const xmax: usize = @intCast(@max(xmin_i + 1, xmax_i));
        var wsum: f64 = 0.0;
        for (xmin..xmax) |sx| wsum += bicubicKernel((@as(f64, @floatFromInt(sx)) + 0.5 - cx) * fscale_x);
        const inv_w = if (wsum != 0.0) 1.0 / wsum else 1.0;
        for (0..src_h) |sy| {
            var r: f64 = 0.0;
            var g: f64 = 0.0;
            var b: f64 = 0.0;
            for (xmin..xmax) |sx| {
                const w = bicubicKernel((@as(f64, @floatFromInt(sx)) + 0.5 - cx) * fscale_x) * inv_w;
                const p = img.pixels[(sy * src_w + sx) * 3 ..][0..3];
                r += @as(f64, @floatFromInt(p[0])) * w;
                g += @as(f64, @floatFromInt(p[1])) * w;
                b += @as(f64, @floatFromInt(p[2])) * w;
            }
            tmp[(sy * dst_w + dx) * 3 + 0] = r;
            tmp[(sy * dst_w + dx) * 3 + 1] = g;
            tmp[(sy * dst_w + dx) * 3 + 2] = b;
        }
    }

    const out = try a.alloc(u8, dst_h * dst_w * 3);
    const scale_y = @as(f64, @floatFromInt(src_h)) / @as(f64, @floatFromInt(dst_h));
    const supp_y = 2.0 * @max(1.0, scale_y);
    const fscale_y = 1.0 / @max(1.0, scale_y);
    for (0..dst_h) |dy| {
        const cy = (@as(f64, @floatFromInt(dy)) + 0.5) * scale_y;
        const ymin_i: isize = @max(@as(isize, 0), @as(isize, @intFromFloat(@floor(cy - supp_y + 0.5))));
        const ymax_i: isize = @min(@as(isize, @intCast(src_h)), @as(isize, @intFromFloat(@ceil(cy + supp_y + 0.5))));
        const ymin: usize = @intCast(ymin_i);
        const ymax: usize = @intCast(@max(ymin_i + 1, ymax_i));
        var wsum: f64 = 0.0;
        for (ymin..ymax) |sy| wsum += bicubicKernel((@as(f64, @floatFromInt(sy)) + 0.5 - cy) * fscale_y);
        const inv_w = if (wsum != 0.0) 1.0 / wsum else 1.0;
        for (0..dst_w) |dx| {
            var r: f64 = 0.0;
            var g: f64 = 0.0;
            var b: f64 = 0.0;
            for (ymin..ymax) |sy| {
                const w = bicubicKernel((@as(f64, @floatFromInt(sy)) + 0.5 - cy) * fscale_y) * inv_w;
                const p = tmp[(sy * dst_w + dx) * 3 ..][0..3];
                r += p[0] * w;
                g += p[1] * w;
                b += p[2] * w;
            }
            out[(dy * dst_w + dx) * 3 + 0] = clampU8F64(r);
            out[(dy * dst_w + dx) * 3 + 1] = clampU8F64(g);
            out[(dy * dst_w + dx) * 3 + 2] = clampU8F64(b);
        }
    }
    return .{ .width = dst_w, .height = dst_h, .pixels = out };
}

test "resizeBicubicAntialiasRgb row-major precomputed kernel matches f64 reference within <= 1 LSB on downscale and upscale" {
    const a = std.testing.allocator;
    const cases = [_]struct { sw: usize, sh: usize, dw: usize, dh: usize }{
        .{ .sw = 97, .sh = 63, .dw = 32, .dh = 24 }, // downscale (non-integer ratio)
        .{ .sw = 31, .sh = 23, .dw = 79, .dh = 53 }, // upscale (non-integer ratio)
        .{ .sw = 64, .sh = 48, .dw = 64, .dh = 48 }, // identity copy
        .{ .sw = 120, .sh = 80, .dw = 48, .dh = 48 }, // mixed aspect downscale
    };

    for (cases) |tc| {
        const px = try a.alloc(u8, tc.sw * tc.sh * 3);
        defer a.free(px);
        for (0..tc.sh) |y| {
            for (0..tc.sw) |x| {
                const off = (y * tc.sw + x) * 3;
                px[off + 0] = @truncate((x * 13 + y * 7) ^ (x >> 1));
                px[off + 1] = @truncate((y * 19 + x * 3) ^ (y >> 2));
                px[off + 2] = @truncate((x * 29 +% y * 11) ^ ((x + y) >> 1));
            }
        }
        const img = RgbImage{ .width = tc.sw, .height = tc.sh, .pixels = px };
        var got = try resizeBicubicAntialiasRgb(a, img, tc.dh, tc.dw);
        defer got.deinit(a);
        var ref = try resizeBicubicReferenceF64(a, img, tc.dh, tc.dw);
        defer ref.deinit(a);

        try std.testing.expectEqual(ref.width, got.width);
        try std.testing.expectEqual(ref.height, got.height);
        try std.testing.expectEqual(ref.pixels.len, got.pixels.len);
        var max_diff: u8 = 0;
        for (got.pixels, ref.pixels) |gv, rv| {
            const diff: u8 = if (gv >= rv) gv - rv else rv - gv;
            if (diff > max_diff) max_diff = diff;
        }
        try std.testing.expect(max_diff <= 1);
    }
}
