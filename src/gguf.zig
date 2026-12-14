//! Streaming pure-Zig GGUF v2/v3 reader + exact GGML block dequantizers.
//!
//! Zero external dependencies; 64-bit file offsets support multi-tens-of-GB models
//! (e.g., 23.66 GB Qwen4-35B-A3B + 21.76 GB Q8_0 Engram) with tiny streaming scratch RAM.
//! Supports: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS.

const std = @import("std");
const hrx = @import("hrx.zig");
const win = hrx.win;

pub const GgmlType = enum(u32) {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    IQ1_M = 29,
    BF16 = 30,
    _,

    pub fn blockElements(self: GgmlType) usize {
        return switch (self) {
            .F32, .F16, .BF16 => 1,
            .Q4_0, .Q4_1, .Q5_0, .Q5_1, .Q8_0, .Q8_1, .IQ4_NL => 32,
            .Q2_K, .Q3_K, .Q4_K, .Q5_K, .Q6_K, .Q8_K, .IQ4_XS => 256,
            else => 1,
        };
    }

    pub fn blockBytes(self: GgmlType) usize {
        return switch (self) {
            .F32 => 4,
            .F16, .BF16 => 2,
            .Q4_0, .IQ4_NL => 18,
            .Q4_1 => 20,
            .Q5_0 => 22,
            .Q5_1 => 24,
            .Q8_0 => 34,
            .Q4_K => 144,
            .Q5_K => 176,
            .Q6_K => 210,
            .IQ4_XS => 136,
            else => 0,
        };
    }

    pub fn rowBytes(self: GgmlType, ne0: usize) !usize {
        const be = self.blockElements();
        const bb = self.blockBytes();
        if (bb == 0 or ne0 % be != 0) return error.UnsupportedQuantType;
        return (ne0 / be) * bb;
    }

    pub fn name(self: GgmlType) []const u8 {
        return switch (self) {
            .F32 => "F32",
            .F16 => "F16",
            .Q4_0 => "Q4_0",
            .Q5_0 => "Q5_0",
            .Q8_0 => "Q8_0",
            .Q4_K => "Q4_K",
            .Q5_K => "Q5_K",
            .Q6_K => "Q6_K",
            .IQ4_NL => "IQ4_NL",
            .IQ4_XS => "IQ4_XS",
            .BF16 => "BF16",
            else => "OTHER",
        };
    }
};

pub const TensorInfo = struct {
    name: []u8,
    n_dims: u32,
    dims: [4]u64,
    ggml_type: GgmlType,
    data_offset: u64, // absolute byte offset in file

    pub fn ne0(self: TensorInfo) usize {
        return @intCast(self.dims[0]);
    }
    pub fn ne1(self: TensorInfo) usize {
        return if (self.n_dims > 1) @intCast(self.dims[1]) else 1;
    }
    pub fn ne2(self: TensorInfo) usize {
        return if (self.n_dims > 2) @intCast(self.dims[2]) else 1;
    }
};

const kvalues_iq4nl = [16]i8{
    -127, -104, -83, -65, -49, -35, -22, -10,
    1,    13,   25,  38,  53,  69,  89,  113,
};

pub inline fn f16ToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

inline fn readU16Le(p: [*]const u8) u16 {
    return std.mem.readInt(u16, p[0..2], .little);
}

inline fn readF32Le(p: [*]const u8) f32 {
    return @bitCast(std.mem.readInt(u32, p[0..4], .little));
}

inline fn getScaleMinK4(j: usize, q: [*]const u8) struct { sc: u8, m: u8 } {
    if (j < 4) {
        return .{ .sc = q[j] & 63, .m = q[j + 4] & 63 };
    }
    return .{
        .sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
        .m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
    };
}

/// Exact row dequantizer from raw GGML block bytes into `out[0..ne0]`.
pub fn dequantizeRow(ggml_type: GgmlType, src: []const u8, out: []f32) !void {
    const n = out.len;
    switch (ggml_type) {
        .F32 => {
            for (0..n) |i| out[i] = readF32Le(src.ptr + i * 4);
        },
        .F16 => {
            for (0..n) |i| out[i] = f16ToF32(readU16Le(src.ptr + i * 2));
        },
        .BF16 => {
            for (0..n) |i| out[i] = bf16ToF32(readU16Le(src.ptr + i * 2));
        },
        .Q4_0 => {
            const nb = n / 32;
            for (0..nb) |b| {
                const bp = src.ptr + b * 18;
                const d = f16ToF32(readU16Le(bp));
                const qs = bp + 2;
                const base = b * 32;
                for (0..16) |j| {
                    const x0: i32 = @as(i32, qs[j] & 0x0F) - 8;
                    const x1: i32 = @as(i32, qs[j] >> 4) - 8;
                    out[base + j] = d * @as(f32, @floatFromInt(x0));
                    out[base + j + 16] = d * @as(f32, @floatFromInt(x1));
                }
            }
        },
        .Q5_0 => {
            const nb = n / 32;
            for (0..nb) |b| {
                const bp = src.ptr + b * 22;
                const d = f16ToF32(readU16Le(bp));
                const qh = std.mem.readInt(u32, bp[2..6], .little);
                const qs = bp + 6;
                const base = b * 32;
                for (0..16) |j| {
                    const sh0: u5 = @intCast(j);
                    const sh1: u5 = @intCast(j + 12);
                    const xh0: u32 = ((qh >> sh0) << 4) & 0x10;
                    const xh1: u32 = (qh >> sh1) & 0x10;
                    const x0: i32 = @as(i32, @intCast((@as(u32, qs[j] & 0x0F) | xh0))) - 16;
                    const x1: i32 = @as(i32, @intCast((@as(u32, qs[j] >> 4) | xh1))) - 16;
                    out[base + j] = d * @as(f32, @floatFromInt(x0));
                    out[base + j + 16] = d * @as(f32, @floatFromInt(x1));
                }
            }
        },
        .Q8_0 => {
            const nb = n / 32;
            for (0..nb) |b| {
                const bp = src.ptr + b * 34;
                const d = f16ToF32(readU16Le(bp));
                const qs: [*]const i8 = @ptrCast(bp + 2);
                const base = b * 32;
                for (0..32) |i| out[base + i] = d * @as(f32, @floatFromInt(qs[i]));
            }
        },
        .IQ4_NL => {
            const nb = n / 32;
            for (0..nb) |b| {
                const bp = src.ptr + b * 18;
                const d = f16ToF32(readU16Le(bp));
                const qs = bp + 2;
                const base = b * 32;
                for (0..16) |j| {
                    out[base + j] = d * @as(f32, @floatFromInt(kvalues_iq4nl[qs[j] & 0x0F]));
                    out[base + j + 16] = d * @as(f32, @floatFromInt(kvalues_iq4nl[qs[j] >> 4]));
                }
            }
        },
        .IQ4_XS => {
            const nb = n / 256;
            for (0..nb) |b| {
                const bp = src.ptr + b * 136;
                const d = f16ToF32(readU16Le(bp));
                const scales_h = readU16Le(bp + 2);
                const scales_l = bp + 4;
                const qs = bp + 8;
                const base = b * 256;
                for (0..8) |ib| {
                    const sh: u3 = @intCast(4 * (ib & 1));
                    const sh2: u4 = @intCast(2 * ib);
                    const ls: i32 = @as(i32, ((scales_l[ib / 2] >> sh) & 0x0F) | (((scales_h >> sh2) & 3) << 4));
                    const dl = d * @as(f32, @floatFromInt(ls - 32));
                    const qsp = qs + ib * 16;
                    const ob = base + ib * 32;
                    for (0..16) |j| {
                        out[ob + j] = dl * @as(f32, @floatFromInt(kvalues_iq4nl[qsp[j] & 0x0F]));
                        out[ob + j + 16] = dl * @as(f32, @floatFromInt(kvalues_iq4nl[qsp[j] >> 4]));
                    }
                }
            }
        },
        .Q4_K => {
            const nb = n / 256;
            for (0..nb) |b| {
                const bp = src.ptr + b * 144;
                const d = f16ToF32(readU16Le(bp));
                const dmin = f16ToF32(readU16Le(bp + 2));
                const scales = bp + 4;
                var q = bp + 16;
                var y = b * 256;
                var is: usize = 0;
                for (0..4) |_| {
                    const sm1 = getScaleMinK4(is, scales);
                    const sm2 = getScaleMinK4(is + 1, scales);
                    const d1 = d * @as(f32, @floatFromInt(sm1.sc));
                    const m1 = dmin * @as(f32, @floatFromInt(sm1.m));
                    const d2 = d * @as(f32, @floatFromInt(sm2.sc));
                    const m2 = dmin * @as(f32, @floatFromInt(sm2.m));
                    for (0..32) |l| out[y + l] = d1 * @as(f32, @floatFromInt(q[l] & 0x0F)) - m1;
                    for (0..32) |l| out[y + 32 + l] = d2 * @as(f32, @floatFromInt(q[l] >> 4)) - m2;
                    q += 32;
                    y += 64;
                    is += 2;
                }
            }
        },
        .Q5_K => {
            const nb = n / 256;
            for (0..nb) |b| {
                const bp = src.ptr + b * 176;
                const d = f16ToF32(readU16Le(bp));
                const dmin = f16ToF32(readU16Le(bp + 2));
                const scales = bp + 4;
                const qh = bp + 16;
                var ql = bp + 48;
                var y = b * 256;
                var is: usize = 0;
                var m1_bit: u8 = 1;
                var m2_bit: u8 = 2;
                for (0..4) |_| {
                    const sm1 = getScaleMinK4(is, scales);
                    const sm2 = getScaleMinK4(is + 1, scales);
                    const d1 = d * @as(f32, @floatFromInt(sm1.sc));
                    const m1 = dmin * @as(f32, @floatFromInt(sm1.m));
                    const d2 = d * @as(f32, @floatFromInt(sm2.sc));
                    const m2 = dmin * @as(f32, @floatFromInt(sm2.m));
                    for (0..32) |l| {
                        const hi: u8 = if ((qh[l] & m1_bit) != 0) 16 else 0;
                        out[y + l] = d1 * @as(f32, @floatFromInt((ql[l] & 0x0F) + hi)) - m1;
                    }
                    for (0..32) |l| {
                        const hi: u8 = if ((qh[l] & m2_bit) != 0) 16 else 0;
                        out[y + 32 + l] = d2 * @as(f32, @floatFromInt((ql[l] >> 4) + hi)) - m2;
                    }
                    ql += 32;
                    y += 64;
                    is += 2;
                    m1_bit <<= 2;
                    m2_bit <<= 2;
                }
            }
        },
        .Q6_K => {
            const nb = n / 256;
            for (0..nb) |b| {
                const bp = src.ptr + b * 210;
                var ql = bp;
                var qh = bp + 128;
                var sc: [*]const i8 = @ptrCast(bp + 192);
                const d = f16ToF32(readU16Le(bp + 208));
                var y = b * 256;
                for (0..2) |_| {
                    for (0..32) |l| {
                        const is = l / 16;
                        const q1: i32 = @as(i32, (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const q2: i32 = @as(i32, (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const q3: i32 = @as(i32, (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const q4: i32 = @as(i32, (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        out[y + l + 0] = d * @as(f32, @floatFromInt(sc[is + 0])) * @as(f32, @floatFromInt(q1));
                        out[y + l + 32] = d * @as(f32, @floatFromInt(sc[is + 2])) * @as(f32, @floatFromInt(q2));
                        out[y + l + 64] = d * @as(f32, @floatFromInt(sc[is + 4])) * @as(f32, @floatFromInt(q3));
                        out[y + l + 96] = d * @as(f32, @floatFromInt(sc[is + 6])) * @as(f32, @floatFromInt(q4));
                    }
                    y += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
        },
        else => return error.UnsupportedQuantType,
    }
}

/// Buffered 64-bit Win32 file reader for fast GGUF header parsing & random tensor reads.
pub const FileReader = struct {
    handle: if (hrx.is_supported) win.HANDLE else void,
    pos: u64 = 0,
    buf: [65536]u8 = undefined,
    buf_start: u64 = 0,
    buf_len: usize = 0,

    pub fn open(path: [*:0]const u8) !FileReader {
        if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
        const h = win.CreateFileA(
            path,
            win.GENERIC_READ,
            win.FILE_SHARE_READ,
            null,
            win.OPEN_EXISTING,
            win.FILE_ATTRIBUTE_NORMAL,
            null,
        );
        if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
        return .{ .handle = h };
    }

    pub fn close(self: *FileReader) void {
        if (comptime hrx.is_supported) _ = win.CloseHandle(self.handle);
    }

    pub fn seekTo(self: *FileReader, offset: u64) !void {
        self.pos = offset;
        if (offset < self.buf_start or offset >= self.buf_start + self.buf_len) {
            if (comptime hrx.is_supported) {
                if (win.SetFilePointerEx(self.handle, @intCast(offset), null, win.FILE_BEGIN) == 0)
                    return error.IoFailed;
            }
            self.buf_start = offset;
            self.buf_len = 0;
        }
    }

    pub fn readExact(self: *FileReader, dst: []u8) !void {
        if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
        var out_off: usize = 0;
        while (out_off < dst.len) {
            if (self.pos >= self.buf_start and self.pos < self.buf_start + self.buf_len) {
                const avail_off: usize = @intCast(self.pos - self.buf_start);
                const take = @min(dst.len - out_off, self.buf_len - avail_off);
                @memcpy(dst[out_off .. out_off + take], self.buf[avail_off .. avail_off + take]);
                out_off += take;
                self.pos += take;
            } else if (dst.len - out_off >= self.buf.len) {
                // Direct large read bypassing scratch buffer
                if (win.SetFilePointerEx(self.handle, @intCast(self.pos), null, win.FILE_BEGIN) == 0)
                    return error.IoFailed;
                const chunk: win.DWORD = @intCast(@min(dst.len - out_off, 64 * 1024 * 1024));
                var got: win.DWORD = 0;
                if (win.ReadFile(self.handle, dst.ptr + out_off, chunk, &got, null) == 0 or got == 0)
                    return error.UnexpectedEof;
                out_off += got;
                self.pos += got;
                self.buf_start = self.pos;
                self.buf_len = 0;
            } else {
                if (win.SetFilePointerEx(self.handle, @intCast(self.pos), null, win.FILE_BEGIN) == 0)
                    return error.IoFailed;
                var got: win.DWORD = 0;
                if (win.ReadFile(self.handle, &self.buf, @intCast(self.buf.len), &got, null) == 0 or got == 0)
                    return error.UnexpectedEof;
                self.buf_start = self.pos;
                self.buf_len = got;
            }
        }
    }

    pub fn skip(self: *FileReader, n: u64) !void {
        try self.seekTo(self.pos + n);
    }

    pub fn readInt(self: *FileReader, comptime T: type) !T {
        var b: [@sizeOf(T)]u8 = undefined;
        try self.readExact(&b);
        return std.mem.readInt(T, &b, .little);
    }
};

fn ggufScalarSize(vtype: u32) !u64 {
    return switch (vtype) {
        0, 1, 7 => 1, // u8, i8, bool
        2, 3 => 2, // u16, i16
        4, 5, 6 => 4, // u32, i32, f32
        10, 11, 12 => 8, // u64, i64, f64
        else => error.InvalidGgufValueType,
    };
}

fn skipGgufValue(r: *FileReader, vtype: u32) !void {
    if (vtype == 8) {
        const len = try r.readInt(u64);
        try r.skip(len);
    } else if (vtype == 9) {
        const elem_type = try r.readInt(u32);
        const count = try r.readInt(u64);
        if (elem_type == 8 or elem_type == 9) {
            for (0..count) |_| try skipGgufValue(r, elem_type);
        } else {
            const esz = try ggufScalarSize(elem_type);
            try r.skip(esz * count);
        }
    } else {
        const sz = try ggufScalarSize(vtype);
        try r.skip(sz);
    }
}

pub const KvValue = union(enum) {
    u32_val: u32,
    i32_val: i32,
    f32_val: f32,
    u64_val: u64,
    str_val: []u8,
    u32_arr: []u32,
    i32_arr: []i32,
    u64_arr: []u64,
    str_arr: [][]u8,

    pub fn deinit(self: KvValue, a: std.mem.Allocator) void {
        switch (self) {
            .str_val => |s| a.free(s),
            .u32_arr => |arr| a.free(arr),
            .i32_arr => |arr| a.free(arr),
            .u64_arr => |arr| a.free(arr),
            .str_arr => |arr| {
                for (arr) |s| a.free(s);
                a.free(arr);
            },
            else => {},
        }
    }
};

pub const KvEntry = struct {
    key: []u8,
    val: KvValue,
};

fn shouldKeepKey(k: []const u8) bool {
    return std.mem.eql(u8, k, "general.architecture") or
        std.mem.eql(u8, k, "general.name") or
        std.mem.eql(u8, k, "general.alignment") or
        std.mem.eql(u8, k, "tokenizer.ggml.tokens") or
        std.mem.eql(u8, k, "tokenizer.ggml.merges") or
        std.mem.eql(u8, k, "tokenizer.ggml.token_type") or
        std.mem.eql(u8, k, "tokenizer.ggml.model") or
        std.mem.eql(u8, k, "tokenizer.ggml.pre") or
        std.mem.eql(u8, k, "tokenizer.ggml.bos_token_id") or
        std.mem.eql(u8, k, "tokenizer.ggml.eos_token_id") or
        std.mem.startsWith(u8, k, "qwen3.") or
        std.mem.startsWith(u8, k, "inkling2_loop.") or
        std.mem.startsWith(u8, k, "qwen4exp.");
}

fn readGgufValue(a: std.mem.Allocator, r: *FileReader, vtype: u32) !?KvValue {
    switch (vtype) {
        4 => return .{ .u32_val = try r.readInt(u32) },
        5 => return .{ .i32_val = try r.readInt(i32) },
        6 => return .{ .f32_val = @bitCast(try r.readInt(u32)) },
        10 => return .{ .u64_val = try r.readInt(u64) },
        8 => {
            const len = try r.readInt(u64);
            const buf = try a.alloc(u8, @intCast(len));
            errdefer a.free(buf);
            try r.readExact(buf);
            return .{ .str_val = buf };
        },
        9 => {
            const et = try r.readInt(u32);
            const cnt = try r.readInt(u64);
            if (et == 8) {
                const arr = try a.alloc([]u8, @intCast(cnt));
                var done: usize = 0;
                errdefer {
                    for (arr[0..done]) |s| a.free(s);
                    a.free(arr);
                }
                for (0..@intCast(cnt)) |i| {
                    const slen = try r.readInt(u64);
                    const sb = try a.alloc(u8, @intCast(slen));
                    errdefer a.free(sb);
                    try r.readExact(sb);
                    arr[i] = sb;
                    done += 1;
                }
                return .{ .str_arr = arr };
            } else if (et == 4) {
                const arr = try a.alloc(u32, @intCast(cnt));
                errdefer a.free(arr);
                for (0..@intCast(cnt)) |i| arr[i] = try r.readInt(u32);
                return .{ .u32_arr = arr };
            } else if (et == 5) {
                const arr = try a.alloc(i32, @intCast(cnt));
                errdefer a.free(arr);
                for (0..@intCast(cnt)) |i| arr[i] = try r.readInt(i32);
                return .{ .i32_arr = arr };
            } else if (et == 10) {
                const arr = try a.alloc(u64, @intCast(cnt));
                errdefer a.free(arr);
                for (0..@intCast(cnt)) |i| arr[i] = try r.readInt(u64);
                return .{ .u64_arr = arr };
            } else {
                if (et == 9) {
                    for (0..@intCast(cnt)) |_| try skipGgufValue(r, et);
                } else {
                    const esz = try ggufScalarSize(et);
                    try r.skip(esz * cnt);
                }
                return null;
            }
        },
        else => {
            try skipGgufValue(r, vtype);
            return null;
        },
    }
}

pub const GgufFile = struct {
    allocator: std.mem.Allocator,
    reader: FileReader,
    version: u32,
    alignment: u64,
    data_start: u64,
    tensors: []TensorInfo,
    kvs: std.ArrayList(KvEntry) = .empty,

    pub fn open(a: std.mem.Allocator, path: [*:0]const u8) !GgufFile {
        return openOpts(a, path, false);
    }

    pub fn openWithMeta(a: std.mem.Allocator, path: [*:0]const u8) !GgufFile {
        return openOpts(a, path, true);
    }

    fn openOpts(a: std.mem.Allocator, path: [*:0]const u8, keep_meta: bool) !GgufFile {
        var r = try FileReader.open(path);
        errdefer r.close();

        var magic: [4]u8 = undefined;
        try r.readExact(&magic);
        if (!std.mem.eql(u8, &magic, "GGUF")) return error.InvalidGgufMagic;

        const ver = try r.readInt(u32);
        if (ver < 2 or ver > 3) return error.UnsupportedGgufVersion;

        const n_tensors = try r.readInt(u64);
        const n_kv = try r.readInt(u64);

        var kvs: std.ArrayList(KvEntry) = .empty;
        errdefer {
            for (kvs.items) |kv| {
                a.free(kv.key);
                kv.val.deinit(a);
            }
            kvs.deinit(a);
        }

        var alignment: u64 = 32;
        var key_buf: [512]u8 = undefined;
        for (0..n_kv) |_| {
            const klen = try r.readInt(u64);
            var key_slice: []const u8 = "";
            if (klen <= key_buf.len) {
                try r.readExact(key_buf[0..@intCast(klen)]);
                key_slice = key_buf[0..@intCast(klen)];
            } else {
                try r.skip(klen);
            }
            const vtype = try r.readInt(u32);
            if (std.mem.eql(u8, key_slice, "general.alignment") and vtype == 4) {
                alignment = try r.readInt(u32);
            } else if (keep_meta and key_slice.len > 0 and shouldKeepKey(key_slice)) {
                if (try readGgufValue(a, &r, vtype)) |val| {
                    const kcopy = try a.dupe(u8, key_slice);
                    try kvs.append(a, .{ .key = kcopy, .val = val });
                }
            } else {
                try skipGgufValue(&r, vtype);
            }
        }

        const tensors = try a.alloc(TensorInfo, @intCast(n_tensors));
        var initialized: usize = 0;
        errdefer {
            for (tensors[0..initialized]) |t| a.free(t.name);
            a.free(tensors);
        }

        for (0..@intCast(n_tensors)) |i| {
            const nlen = try r.readInt(u64);
            const name_buf = try a.alloc(u8, @intCast(nlen));
            errdefer a.free(name_buf);
            try r.readExact(name_buf);

            const n_dims = try r.readInt(u32);
            var dims = [4]u64{ 1, 1, 1, 1 };
            for (0..@min(n_dims, 4)) |d| dims[d] = try r.readInt(u64);
            if (n_dims > 4) try r.skip((n_dims - 4) * 8);

            const ttype: GgmlType = @enumFromInt(try r.readInt(u32));
            const rel_off = try r.readInt(u64);

            tensors[i] = .{
                .name = name_buf,
                .n_dims = n_dims,
                .dims = dims,
                .ggml_type = ttype,
                .data_offset = rel_off,
            };
            initialized += 1;
        }

        const data_start = ((r.pos + alignment - 1) / alignment) * alignment;
        for (tensors) |*t| t.data_offset += data_start;

        return .{
            .allocator = a,
            .reader = r,
            .version = ver,
            .alignment = alignment,
            .data_start = data_start,
            .tensors = tensors,
            .kvs = kvs,
        };
    }

    pub fn close(self: *GgufFile) void {
        for (self.kvs.items) |kv| {
            self.allocator.free(kv.key);
            kv.val.deinit(self.allocator);
        }
        self.kvs.deinit(self.allocator);
        for (self.tensors) |t| self.allocator.free(t.name);
        self.allocator.free(self.tensors);
        self.reader.close();
    }

    pub fn getKv(self: *const GgufFile, key: []const u8) ?KvValue {
        for (self.kvs.items) |kv| {
            if (std.mem.eql(u8, kv.key, key)) return kv.val;
        }
        return null;
    }

    pub fn getU32(self: *const GgufFile, key: []const u8) ?u32 {
        const v = self.getKv(key) orelse return null;
        return switch (v) {
            .u32_val => |x| x,
            .i32_val => |x| @intCast(x),
            .u64_val => |x| @intCast(x),
            else => null,
        };
    }

    pub fn getF32(self: *const GgufFile, key: []const u8) ?f32 {
        const v = self.getKv(key) orelse return null;
        return switch (v) {
            .f32_val => |x| x,
            else => null,
        };
    }

    pub fn getStr(self: *const GgufFile, key: []const u8) ?[]const u8 {
        const v = self.getKv(key) orelse return null;
        return switch (v) {
            .str_val => |x| x,
            else => null,
        };
    }

    pub fn findTensor(self: *const GgufFile, name: []const u8) ?TensorInfo {
        for (self.tensors) |t| {
            if (std.mem.eql(u8, t.name, name)) return t;
        }
        return null;
    }

    /// Read and dequantize `n_rows` contiguous rows starting at `row_start` (for 2D `[ne0, ne1]`
    /// or 3D `[ne0, ne1, ne2]` where `row_start` is flat row index `expert * ne1 + r`).
    pub fn readRowsF32(
        self: *GgufFile,
        t: TensorInfo,
        row_start: usize,
        n_rows: usize,
        raw_scratch: []u8,
        out_f32: []f32,
    ) !void {
        const ne0 = t.ne0();
        const rb = try t.ggml_type.rowBytes(ne0);
        const total_raw = rb * n_rows;
        if (raw_scratch.len < total_raw) return error.ScratchTooSmall;
        if (out_f32.len < n_rows * ne0) return error.OutputTooSmall;

        const file_off = t.data_offset + @as(u64, row_start) * @as(u64, rb);
        try self.reader.seekTo(file_off);
        try self.reader.readExact(raw_scratch[0..total_raw]);

        for (0..n_rows) |r| {
            try dequantizeRow(
                t.ggml_type,
                raw_scratch[r * rb .. (r + 1) * rb],
                out_f32[r * ne0 .. (r + 1) * ne0],
            );
        }
    }
};

test "GGML exact block dequantizers (Q8_0, IQ4_NL, Q4_K, Q5_K, Q6_K)" {
    // 1. Q8_0
    var q8: [34]u8 = @splat(0);
    std.mem.writeInt(u16, q8[0..2], @bitCast(@as(f16, 0.5)), .little);
    for (0..32) |i| q8[2 + i] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(i)) - 16)));
    var out32: [32]f32 = undefined;
    try dequantizeRow(.Q8_0, &q8, &out32);
    try std.testing.expectApproxEqAbs(@as(f32, -8.0), out32[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), out32[16], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 7.5), out32[31], 1e-5);

    // 2. IQ4_NL
    var iq4: [18]u8 = @splat(0);
    std.mem.writeInt(u16, iq4[0..2], @bitCast(@as(f16, 1.0)), .little);
    iq4[2] = 0x80; // lo=0 (-127), hi=8 (1)
    try dequantizeRow(.IQ4_NL, &iq4, &out32);
    try std.testing.expectApproxEqAbs(@as(f32, -127.0), out32[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out32[16], 1e-5);

    // 3. Q4_K
    var q4k: [144]u8 = @splat(0);
    std.mem.writeInt(u16, q4k[0..2], @bitCast(@as(f16, 1.0)), .little); // d = 1
    std.mem.writeInt(u16, q4k[2..4], @bitCast(@as(f16, 0.5)), .little); // dmin = 0.5
    q4k[4] = 2; // sc[0] = 2
    q4k[8] = 4; // m[0] = 4 -> m1 = 2.0
    q4k[16] = 0x03; // lo = 3 -> 2*3 - 2 = 4.0
    var out256: [256]f32 = undefined;
    try dequantizeRow(.Q4_K, &q4k, &out256);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), out256[0], 1e-5);

    // 4. Q5_K (high bit adds +16)
    var q5k: [176]u8 = @splat(0);
    std.mem.writeInt(u16, q5k[0..2], @bitCast(@as(f16, 1.0)), .little);
    std.mem.writeInt(u16, q5k[2..4], @bitCast(@as(f16, 0.0)), .little);
    q5k[4] = 1; // sc[0] = 1
    q5k[16] = 1; // qh[0] bit 0 set -> +16
    q5k[48] = 5; // ql[0] lo = 5 -> 5 + 16 = 21
    try dequantizeRow(.Q5_K, &q5k, &out256);
    try std.testing.expectApproxEqAbs(@as(f32, 21.0), out256[0], 1e-5);

    // 5. Q6_K
    var q6k: [210]u8 = @splat(0);
    q6k[0] = 0x05; // ql[0] lo = 5
    q6k[128] = 0x02; // qh[0] bits 0..1 = 2 -> (2 << 4) | 5 = 37 -> 37 - 32 = 5
    q6k[192] = 3; // sc[0] = 3
    std.mem.writeInt(u16, q6k[208..210], @bitCast(@as(f16, 0.5)), .little); // d = 0.5
    try dequantizeRow(.Q6_K, &q6k, &out256);
    try std.testing.expectApproxEqAbs(@as(f32, 7.5), out256[0], 1e-5);
}
