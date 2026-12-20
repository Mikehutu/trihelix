//! Cross-platform zero-copy Safetensors reader and dequantizer.
//!
//! Supports:
//!   - Single-file `.safetensors` (any filename: `model.safetensors`, `weights.safetensors`, etc.)
//!   - Sharded `model.safetensors.index.json` (`weight_map` -> bounded-capacity LRU cache of open shard `mmap` views)
//!   - Windows (`CreateFileMappingA` + `MapViewOfFile` from offset 0 for 64 KiB granularity) & Linux POSIX `mmap` via `hrx.win`
//!   - Strict header, dtype, shape, bounds, and checked element-byte validation
//!   - Streaming FP32 dequantizers (`F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`)

const std = @import("std");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const xfmt = @import("xdna_format.zig");
const win = hrx.win;

pub const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_DIMS: usize = 8;
pub const DEFAULT_MAX_OPEN_SHARDS: usize = 4;
pub const XDNA_MAX_NAME_LEN: usize = 63; // `XdnaTensorEntry.name` is `[64]u8` null-terminated

pub const SafetensorsError = error{
    UnsupportedPlatform,
    FileNotFound,
    MmapFailed,
    IoFailed,
    UnexpectedEof,
    TruncatedHeader,
    HeaderTooLarge,
    InvalidHeaderJson,
    InvalidDtype,
    InvalidShape,
    TooManyDims,
    InvalidOffsets,
    OutOfBoundsOffset,
    ShapeByteMismatch,
    ArithmeticOverflow,
    InvalidIndexJson,
    EmptyWeightMap,
    InvalidShardPath,
    MissingTensorInShard,
    TensorNotFound,
    UnsupportedDtypeForFloat,
    InvalidMatrixShape,
    InvalidBufferSize,
};

pub const DType = enum {
    F32,
    F16,
    BF16,
    F8_E4M3,
    F8_E5M2,
    I64,
    I32,
    I16,
    I8,
    U8,
    BOOL,

    pub fn fromStr(s: []const u8) !DType {
        if (std.mem.eql(u8, s, "F32")) return .F32;
        if (std.mem.eql(u8, s, "F16")) return .F16;
        if (std.mem.eql(u8, s, "BF16")) return .BF16;
        if (std.mem.eql(u8, s, "F8_E4M3")) return .F8_E4M3;
        if (std.mem.eql(u8, s, "F8_E5M2")) return .F8_E5M2;
        if (std.mem.eql(u8, s, "I64")) return .I64;
        if (std.mem.eql(u8, s, "I32")) return .I32;
        if (std.mem.eql(u8, s, "I16")) return .I16;
        if (std.mem.eql(u8, s, "I8")) return .I8;
        if (std.mem.eql(u8, s, "U8")) return .U8;
        if (std.mem.eql(u8, s, "BOOL")) return .BOOL;
        return error.InvalidDtype;
    }

    pub fn name(self: DType) []const u8 {
        return switch (self) {
            .F32 => "F32",
            .F16 => "F16",
            .BF16 => "BF16",
            .F8_E4M3 => "F8_E4M3",
            .F8_E5M2 => "F8_E5M2",
            .I64 => "I64",
            .I32 => "I32",
            .I16 => "I16",
            .I8 => "I8",
            .U8 => "U8",
            .BOOL => "BOOL",
        };
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .F32, .I32 => 4,
            .F16, .BF16, .I16 => 2,
            .F8_E4M3, .F8_E5M2, .I8, .U8, .BOOL => 1,
            .I64 => 8,
        };
    }

    pub fn isFloat(self: DType) bool {
        return switch (self) {
            .F32, .F16, .BF16, .F8_E4M3, .F8_E5M2 => true,
            else => false,
        };
    }
};

pub const TensorMeta = struct {
    name: []u8,
    dtype: DType,
    ndim: u8,
    dims: [MAX_DIMS]u64,
    data_offset: u64, // offset from shard payload start (i.e. after `8 + hdr_len`)
    byte_len: u64,
    shard_idx: usize,

    pub fn shape(self: *const TensorMeta) []const u64 {
        return self.dims[0..self.ndim];
    }

    pub fn elemCount(self: *const TensorMeta) u64 {
        var prod: u64 = 1;
        for (self.dims[0..self.ndim]) |d| prod *%= d;
        return prod;
    }

    pub fn rows(self: *const TensorMeta) usize {
        if (self.ndim == 0) return 1;
        if (self.ndim == 1) return 1;
        var prod: u64 = 1;
        for (self.dims[0 .. self.ndim - 1]) |d| prod *%= d;
        return @intCast(prod);
    }

    pub fn cols(self: *const TensorMeta) usize {
        if (self.ndim == 0) return 1;
        return @intCast(self.dims[self.ndim - 1]);
    }
};

// =============================================================================
// Scalar & Slice Format Conversion Helpers
// =============================================================================

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16(v: f32) u16 {
    return iron.f32ToBf16(v);
}

pub inline fn f16ToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

pub inline fn f32ToF16(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

/// OCP FP8 E4M3FN (`S=1, E=4, M=3`, bias=7, `0x7F`/`0xFF` = NaN, max = 448.0) -> FP32 * `scale`.
pub inline fn f8E4M3ToF32(b: u8, scale: f32) f32 {
    const sign: u32 = (b >> 7) & 1;
    const exp: u32 = (b >> 3) & 0x0F;
    const mant: u32 = b & 0x07;
    if (exp == 15 and mant == 7) return std.math.nan(f32);
    if (exp == 0) {
        if (mant == 0) return @bitCast(sign << 31);
        const mag = (@as(f32, @floatFromInt(mant)) / 512.0) * scale;
        return if (sign != 0) -mag else mag;
    }
    const f_exp: u32 = exp + (127 - 7);
    const f_mant: u32 = mant << 20;
    const f_bits: u32 = (sign << 31) | (f_exp << 23) | f_mant;
    return @as(f32, @bitCast(f_bits)) * scale;
}

/// FP32 -> OCP FP8 E4M3FN (round-to-nearest-even, clamps magnitude to 448.0).
pub inline fn f32ToF8E4M3(v_in: f32) u8 {
    if (std.math.isNan(v_in)) return 0x7F;
    const s: u8 = if (std.math.signbit(v_in)) 0x80 else 0x00;
    const av = @abs(v_in);
    if (av == 0.0) return s;
    if (av >= 448.0) return s | 0x7E;
    if (av < (1.0 / 64.0)) {
        const q_f = @round(av * 512.0);
        const q_i: u32 = @intFromFloat(q_f);
        if (q_i >= 8) return s | 0x08; // smallest normal (exp=1, mant=0)
        return s | @as(u8, @intCast(q_i));
    }
    const bits: u32 = @bitCast(av);
    var e32: i32 = @as(i32, @intCast((bits >> 23) & 0xFF)) - 127;
    const m23: u32 = bits & 0x7F_FFFF;
    const m_round: u32 = m23 + 0x7FFFF + ((m23 >> 20) & 1);
    var m3: u32 = undefined;
    if (m_round >= (1 << 23)) {
        m3 = 0;
        e32 += 1;
    } else {
        m3 = m_round >> 20;
    }
    const e4: i32 = e32 + 7;
    if (e4 > 15 or (e4 == 15 and m3 > 6)) return s | 0x7E;
    return s | (@as(u8, @intCast(e4)) << 3) | @as(u8, @intCast(m3));
}

/// IEEE/OCP FP8 E5M2 (`S=1, E=5, M=2`, bias=15) -> FP32 * `scale`.
pub inline fn f8E5M2ToF32(b: u8, scale: f32) f32 {
    const sign: u32 = (b >> 7) & 1;
    const exp: u32 = (b >> 2) & 0x1F;
    const mant: u32 = b & 0x03;
    if (exp == 31) {
        if (mant != 0) return std.math.nan(f32);
        return if (sign != 0) -std.math.inf(f32) else std.math.inf(f32);
    }
    if (exp == 0) {
        if (mant == 0) return @bitCast(sign << 31);
        const mag = (@as(f32, @floatFromInt(mant)) / 65536.0) * scale;
        return if (sign != 0) -mag else mag;
    }
    const f_exp: u32 = exp + (127 - 15);
    const f_mant: u32 = mant << 21;
    const f_bits: u32 = (sign << 31) | (f_exp << 23) | f_mant;
    return @as(f32, @bitCast(f_bits)) * scale;
}

/// Convert `out.len` contiguous elements of `dtype` from `raw_bytes` into `out[0..n]`.
pub fn dequantizeElementsF32(dtype: DType, raw_bytes: []const u8, scale: f32, out: []f32) !void {
    const n = out.len;
    const need_bytes = std.math.mul(usize, n, dtype.byteSize()) catch return error.ArithmeticOverflow;
    if (raw_bytes.len < need_bytes) return error.OutOfBoundsOffset;
    switch (dtype) {
        .F32 => {
            for (0..n) |i| {
                const u = std.mem.readInt(u32, raw_bytes[i * 4 ..][0..4], .little);
                out[i] = @as(f32, @bitCast(u)) * scale;
            }
        },
        .F16 => {
            for (0..n) |i| {
                const h = std.mem.readInt(u16, raw_bytes[i * 2 ..][0..2], .little);
                out[i] = f16ToF32(h) * scale;
            }
        },
        .BF16 => {
            for (0..n) |i| {
                const b = std.mem.readInt(u16, raw_bytes[i * 2 ..][0..2], .little);
                out[i] = bf16ToF32(b) * scale;
            }
        },
        .F8_E4M3 => {
            for (0..n) |i| out[i] = f8E4M3ToF32(raw_bytes[i], scale);
        },
        .F8_E5M2 => {
            for (0..n) |i| out[i] = f8E5M2ToF32(raw_bytes[i], scale);
        },
        .I64 => {
            for (0..n) |i| {
                const v = std.mem.readInt(i64, raw_bytes[i * 8 ..][0..8], .little);
                out[i] = @as(f32, @floatFromInt(v)) * scale;
            }
        },
        .I32 => {
            for (0..n) |i| {
                const v = std.mem.readInt(i32, raw_bytes[i * 4 ..][0..4], .little);
                out[i] = @as(f32, @floatFromInt(v)) * scale;
            }
        },
        .I16 => {
            for (0..n) |i| {
                const v = std.mem.readInt(i16, raw_bytes[i * 2 ..][0..2], .little);
                out[i] = @as(f32, @floatFromInt(v)) * scale;
            }
        },
        .I8 => {
            for (0..n) |i| {
                const v: i8 = @bitCast(raw_bytes[i]);
                out[i] = @as(f32, @floatFromInt(v)) * scale;
            }
        },
        .U8 => {
            for (0..n) |i| out[i] = @as(f32, @floatFromInt(raw_bytes[i])) * scale;
        },
        .BOOL => {
            for (0..n) |i| out[i] = if (raw_bytes[i] != 0) scale else 0.0;
        },
    }
}

// =============================================================================
// 64-byte `.xdna` Name Validation & Deterministic Namespace Compaction
// =============================================================================

pub fn fitsXdnaName(name: []const u8) bool {
    return name.len > 0 and name.len <= XDNA_MAX_NAME_LEN;
}

/// Deterministically compact arbitrary HuggingFace Safetensors tensor names (which can reach 68+ bytes
/// on `ACE-Music-V1-Flash`, e.g. `lyrics_encoder.transformer.layers.23.post_attention_layernorm.weight`)
/// to fit cleanly inside `.xdna` v1's 64-byte null-terminated `XdnaTensorEntry.name` (`<= 63` bytes).
pub fn compactXdnaName(hf_name: []const u8, out_buf: *[XDNA_MAX_NAME_LEN]u8) []const u8 {
    if (hf_name.len <= XDNA_MAX_NAME_LEN) {
        @memcpy(out_buf[0..hf_name.len], hf_name);
        return out_buf[0..hf_name.len];
    }

    const Rule = struct { pat: []const u8, rep: []const u8 };
    const prefix_rules = [_]Rule{
        .{ .pat = "lyrics_encoder.transformer.layers.", .rep = "le." },
        .{ .pat = "prompt_encoder.transformer.layers.", .rep = "pe." },
        .{ .pat = "lyrics_encoder.", .rep = "le." },
        .{ .pat = "prompt_encoder.", .rep = "pe." },
        .{ .pat = "model.transformer.layers.", .rep = "dit." },
        .{ .pat = "model.layers.", .rep = "blk." },
        .{ .pat = "transformer.layers.", .rep = "tr." },
        .{ .pat = "layers.", .rep = "blk." },
    };
    const token_rules = [_]Rule{
        .{ .pat = "post_attention_layernorm", .rep = "post_norm" },
        .{ .pat = "pre_feedforward_layernorm", .rep = "pre_ffn_norm" },
        .{ .pat = "post_feedforward_layernorm", .rep = "post_ffn_norm" },
        .{ .pat = "input_layernorm", .rep = "in_norm" },
        .{ .pat = "self_attn.", .rep = "attn." },
        .{ .pat = "linear_attn.", .rep = "gdn." },
        .{ .pat = "cross_attn.", .rep = "xattn." },
        .{ .pat = "attention_conv.kernel_projection", .rep = "aconv_proj" },
        .{ .pat = "mlp_conv.kernel_projection", .rep = "fconv_proj" },
        .{ .pat = "candidate_selector.predecessor_codebook", .rep = "sel_pred" },
        .{ .pat = "candidate_selector.successor_codebook", .rep = "sel_succ" },
        .{ .pat = "candidate_selector.hidden_projection", .rep = "sel_hidden" },
        .{ .pat = ".weight", .rep = ".w" },
        .{ .pat = ".bias", .rep = ".b" },
    };

    var tmp: [512]u8 = undefined;
    var work: []const u8 = hf_name;
    var pos: usize = 0;

    // 1. Apply prefix compaction if matched
    var matched_prefix = false;
    for (prefix_rules) |pr| {
        if (std.mem.startsWith(u8, work, pr.pat)) {
            @memcpy(tmp[0..pr.rep.len], pr.rep);
            pos = pr.rep.len;
            work = work[pr.pat.len..];
            matched_prefix = true;
            break;
        }
    }
    if (!matched_prefix) pos = 0;

    // 2. Scan remainder applying token replacements
    var i: usize = 0;
    while (i < work.len) {
        var matched_tok = false;
        for (token_rules) |tr| {
            if (i + tr.pat.len <= work.len and std.mem.eql(u8, work[i .. i + tr.pat.len], tr.pat)) {
                if (pos + tr.rep.len <= tmp.len) {
                    @memcpy(tmp[pos .. pos + tr.rep.len], tr.rep);
                    pos += tr.rep.len;
                }
                i += tr.pat.len;
                matched_tok = true;
                break;
            }
        }
        if (!matched_tok) {
            if (pos < tmp.len) {
                tmp[pos] = work[i];
                pos += 1;
            }
            i += 1;
        }
    }

    if (pos > 0 and pos <= XDNA_MAX_NAME_LEN) {
        @memcpy(out_buf[0..pos], tmp[0..pos]);
        return out_buf[0..pos];
    }

    // 3. Deterministic collision-resistant fallback: 46-byte prefix + `~` + 16-hex FNV-1a-64 of full `hf_name`
    const h = xfmt.fnv1a64(xfmt.FNV_OFFSET_BASIS, hf_name);
    const keep = @min(pos, 46);
    @memcpy(out_buf[0..keep], tmp[0..keep]);
    out_buf[keep] = '~';
    const hex = "0123456789abcdef";
    var shift: u6 = 60;
    for (0..16) |k| {
        out_buf[keep + 1 + k] = hex[@intCast((h >> shift) & 0xF)];
        if (shift >= 4) shift -= 4;
    }
    return out_buf[0 .. keep + 17];
}

// =============================================================================
// Single-Shard Zero-Copy Safetensors Reader (`mmap` or In-Memory Slice)
// =============================================================================

pub const SafetensorsShard = struct {
    a: std.mem.Allocator,
    raw: []const u8,
    data_start: usize, // `8 + hdr_len`
    tensors: []TensorMeta,
    fhandle: ?win.HANDLE = null,
    mhandle: ?win.HANDLE = null,

    /// Parse & strictly validate a Safetensors buffer in memory (`raw` must outlive the shard).
    pub fn openSlice(a: std.mem.Allocator, raw: []const u8) !SafetensorsShard {
        const parsed = try parseAndValidateHeader(a, raw, 0);
        return .{
            .a = a,
            .raw = raw,
            .data_start = parsed.data_start,
            .tensors = parsed.tensors,
        };
    }

    /// Zero-copy `mmap` open (`CreateFileA` + `CreateFileMappingA` + `MapViewOfFile` on Windows;
    /// POSIX `open` + `mmap` via `hrx.win` on Linux). Always maps from file offset `0` to honor
    /// Windows 64 KiB `MapViewOfFile` allocation granularity.
    pub fn openMmap(a: std.mem.Allocator, path: [*:0]const u8) !SafetensorsShard {
        if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
        const mapped = try mmapReadOnlyFile(path);
        errdefer mapped.unmap();

        const parsed = try parseAndValidateHeader(a, mapped.raw, 0);
        return .{
            .a = a,
            .raw = mapped.raw,
            .data_start = parsed.data_start,
            .tensors = parsed.tensors,
            .fhandle = mapped.fh,
            .mhandle = mapped.mh,
        };
    }

    pub fn close(self: *SafetensorsShard) void {
        for (self.tensors) |t| self.a.free(t.name);
        self.a.free(self.tensors);
        if (comptime hrx.is_supported) {
            if (self.mhandle) |mh| {
                _ = win.UnmapViewOfFile(self.raw.ptr);
                _ = win.CloseHandle(mh);
            }
            if (self.fhandle) |fh| _ = win.CloseHandle(fh);
        }
    }

    pub fn findTensor(self: *const SafetensorsShard, name: []const u8) ?TensorMeta {
        for (self.tensors) |t| {
            if (std.mem.eql(u8, t.name, name)) return t;
        }
        return null;
    }

    /// Zero-copy byte slice into the `mmap`-ed shard (`8 + hdr_len + b0 .. 8 + hdr_len + b1`).
    pub fn tensorBytes(self: *const SafetensorsShard, meta: TensorMeta) []const u8 {
        const s0: usize = self.data_start + @as(usize, @intCast(meta.data_offset));
        const s1: usize = s0 + @as(usize, @intCast(meta.byte_len));
        return self.raw[s0..s1];
    }
};

const MappedRegion = struct {
    fh: win.HANDLE,
    mh: win.HANDLE,
    raw: []const u8,

    fn unmap(self: MappedRegion) void {
        if (comptime hrx.is_supported) {
            _ = win.UnmapViewOfFile(self.raw.ptr);
            _ = win.CloseHandle(self.mh);
            _ = win.CloseHandle(self.fh);
        }
    }
};

fn mmapReadOnlyFile(path: [*:0]const u8) !MappedRegion {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
    const fh = win.CreateFileA(
        path,
        win.GENERIC_READ,
        win.FILE_SHARE_READ,
        null,
        win.OPEN_EXISTING,
        win.FILE_ATTRIBUTE_NORMAL,
        null,
    );
    if (@intFromPtr(fh) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
    errdefer _ = win.CloseHandle(fh);

    var sz_i64: i64 = 0;
    if (win.GetFileSizeEx(fh, &sz_i64) == 0 or sz_i64 < 8) return error.TruncatedHeader;
    const fsz: usize = @intCast(sz_i64);

    const mh = win.CreateFileMappingA(fh, null, win.PAGE_READONLY, 0, 0, null) orelse return error.MmapFailed;
    errdefer _ = win.CloseHandle(mh);

    // Map from offset 0 (`dwFileOffsetHigh = 0, dwFileOffsetLow = 0`, size `0` = full file)
    // to obey Windows 64 KiB `MapViewOfFile` allocation granularity.
    const vp = win.MapViewOfFile(mh, win.FILE_MAP_READ, 0, 0, 0) orelse return error.MmapFailed;
    const ptr: [*]const u8 = @ptrCast(vp);
    return .{ .fh = fh, .mh = mh, .raw = ptr[0..fsz] };
}

fn readAllWinFile(a: std.mem.Allocator, path: [*:0]const u8, max_bytes: usize) ![]u8 {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
    const fh = win.CreateFileA(
        path,
        win.GENERIC_READ,
        win.FILE_SHARE_READ,
        null,
        win.OPEN_EXISTING,
        win.FILE_ATTRIBUTE_NORMAL,
        null,
    );
    if (@intFromPtr(fh) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
    defer _ = win.CloseHandle(fh);

    var sz_i64: i64 = 0;
    if (win.GetFileSizeEx(fh, &sz_i64) == 0 or sz_i64 <= 0) return error.IoFailed;
    const fsz: usize = @intCast(sz_i64);
    if (fsz > max_bytes) return error.HeaderTooLarge;

    const buf = try a.alloc(u8, fsz);
    errdefer a.free(buf);
    var total: usize = 0;
    while (total < fsz) {
        const chunk: win.DWORD = @intCast(@min(fsz - total, 16 * 1024 * 1024));
        var got: win.DWORD = 0;
        if (win.ReadFile(fh, buf.ptr + total, chunk, &got, null) == 0) return error.IoFailed;
        if (got == 0) return error.UnexpectedEof;
        total += got;
    }
    return buf;
}

const ParsedHeader = struct {
    data_start: usize,
    tensors: []TensorMeta,
};

fn parseAndValidateHeader(a: std.mem.Allocator, raw: []const u8, shard_idx: usize) !ParsedHeader {
    if (raw.len < 8) return error.TruncatedHeader;
    const hdr_len_u64 = std.mem.readInt(u64, raw[0..8], .little);
    if (hdr_len_u64 > MAX_HEADER_BYTES) return error.HeaderTooLarge;
    const file_size_u64: u64 = @intCast(raw.len);
    if (hdr_len_u64 == 0 or hdr_len_u64 > file_size_u64 - 8) return error.TruncatedHeader;

    const hdr_len: usize = @intCast(hdr_len_u64);
    const data_start: usize = 8 + hdr_len;
    const hdr_bytes = raw[8..data_start];

    var parsed = std.json.parseFromSlice(std.json.Value, a, hdr_bytes, .{}) catch return error.InvalidHeaderJson;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidHeaderJson;

    var list: std.ArrayList(TensorMeta) = .empty;
    errdefer {
        for (list.items) |t| a.free(t.name);
        list.deinit(a);
    }

    var it = parsed.value.object.iterator();
    while (it.next()) |kv| {
        const tname = kv.key_ptr.*;
        if (std.mem.eql(u8, tname, "__metadata__")) continue;
        if (kv.value_ptr.* != .object) return error.InvalidHeaderJson;
        const tobj = kv.value_ptr.*.object;

        const dt_val = tobj.get("dtype") orelse return error.InvalidDtype;
        if (dt_val != .string) return error.InvalidDtype;
        const dtype = try DType.fromStr(dt_val.string);

        const shape_val = tobj.get("shape") orelse return error.InvalidShape;
        if (shape_val != .array) return error.InvalidShape;
        const s_items = shape_val.array.items;
        if (s_items.len > MAX_DIMS) return error.TooManyDims;

        var dims: [MAX_DIMS]u64 = @splat(0);
        var elem_count: u64 = 1;
        for (s_items, 0..) |dv, idx| {
            if (dv != .integer or dv.integer < 0) return error.InvalidShape;
            const d_u64: u64 = @intCast(dv.integer);
            dims[idx] = d_u64;
            elem_count = std.math.mul(u64, elem_count, d_u64) catch return error.ShapeByteMismatch;
        }

        const off_val = tobj.get("data_offsets") orelse return error.InvalidOffsets;
        if (off_val != .array or off_val.array.items.len != 2) return error.InvalidOffsets;
        const o0 = off_val.array.items[0];
        const o1 = off_val.array.items[1];
        if (o0 != .integer or o1 != .integer or o0.integer < 0 or o1.integer < 0) return error.InvalidOffsets;
        const b0: u64 = @intCast(o0.integer);
        const b1: u64 = @intCast(o1.integer);
        if (b0 > b1) return error.OutOfBoundsOffset;

        const end_in_file = std.math.add(u64, @as(u64, @intCast(data_start)), b1) catch return error.OutOfBoundsOffset;
        if (end_in_file > file_size_u64) return error.OutOfBoundsOffset;

        const expected_bytes = std.math.mul(u64, elem_count, @as(u64, dtype.byteSize())) catch return error.ShapeByteMismatch;
        const byte_len = b1 - b0;
        if (expected_bytes != byte_len) return error.ShapeByteMismatch;

        const owned_name = try a.dupe(u8, tname);
        errdefer a.free(owned_name);

        try list.append(a, .{
            .name = owned_name,
            .dtype = dtype,
            .ndim = @intCast(s_items.len),
            .dims = dims,
            .data_offset = b0,
            .byte_len = byte_len,
            .shard_idx = shard_idx,
        });
    }

    return .{
        .data_start = data_start,
        .tensors = try list.toOwnedSlice(a),
    };
}

// =============================================================================
// Unified Single-File + Sharded (`index.json`) Reader with Bounded LRU Cache
// =============================================================================

pub const OpenOptions = struct {
    max_open_shards: usize = DEFAULT_MAX_OPEN_SHARDS,
};

pub const SafetensorsSet = struct {
    const ShardSource = struct {
        path_z: ?[:0]u8 = null,
        data_start: usize = 0,
        expected_min_size: u64 = 8,
    };

    const CacheSlot = struct {
        shard_idx: ?usize = null,
        last_used: u64 = 0,
        mapped: ?MappedRegion = null,
        inline_raw: ?[]const u8 = null,
    };

    a: std.mem.Allocator,
    shards: []ShardSource,
    cache_slots: []CacheSlot,
    tensors: []TensorMeta,
    name_to_idx: std.StringHashMap(usize),
    lru_clock: u64 = 0,
    cache_hits: u64 = 0,
    cache_misses: u64 = 0,
    evictions: u64 = 0,

    pub fn open(a: std.mem.Allocator, path: []const u8) !SafetensorsSet {
        return openWithOptions(a, path, .{});
    }

    /// Open either a single `.safetensors` file (arbitrary filename) OR a sharded `.index.json`
    /// (`weight_map` -> bounded-capacity LRU cache of open shard `mmap` views).
    pub fn openWithOptions(a: std.mem.Allocator, path: []const u8, opts: OpenOptions) !SafetensorsSet {
        if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
        if (std.ascii.endsWithIgnoreCase(path, ".json")) {
            return openIndex(a, path, opts);
        }
        return openSingleFile(a, path, opts);
    }

    /// Open an in-memory single-shard `.safetensors` slice (for tests/embedded blobs).
    pub fn openSingleSlice(a: std.mem.Allocator, raw: []const u8) !SafetensorsSet {
        const parsed = try parseAndValidateHeader(a, raw, 0);
        errdefer {
            for (parsed.tensors) |t| a.free(t.name);
            a.free(parsed.tensors);
        }

        const shards = try a.alloc(ShardSource, 1);
        errdefer a.free(shards);
        shards[0] = .{
            .path_z = null,
            .data_start = parsed.data_start,
            .expected_min_size = @intCast(raw.len),
        };

        const slots = try a.alloc(CacheSlot, 1);
        errdefer a.free(slots);
        slots[0] = .{
            .shard_idx = 0,
            .last_used = 1,
            .mapped = null,
            .inline_raw = raw,
        };

        var map = std.StringHashMap(usize).init(a);
        errdefer map.deinit();
        for (parsed.tensors, 0..) |t, idx| {
            try map.put(t.name, idx);
        }

        return .{
            .a = a,
            .shards = shards,
            .cache_slots = slots,
            .tensors = parsed.tensors,
            .name_to_idx = map,
            .lru_clock = 1,
        };
    }

    fn openSingleFile(a: std.mem.Allocator, path: []const u8, opts: OpenOptions) !SafetensorsSet {
        const path_z = try dupeZ(a, path);
        errdefer a.free(path_z);

        const mapped = try mmapReadOnlyFile(path_z);
        errdefer mapped.unmap();

        const parsed = try parseAndValidateHeader(a, mapped.raw, 0);
        errdefer {
            for (parsed.tensors) |t| a.free(t.name);
            a.free(parsed.tensors);
        }

        const shards = try a.alloc(ShardSource, 1);
        errdefer a.free(shards);
        shards[0] = .{
            .path_z = path_z,
            .data_start = parsed.data_start,
            .expected_min_size = @intCast(mapped.raw.len),
        };

        const cap = @max(@as(usize, 1), opts.max_open_shards);
        const slots = try a.alloc(CacheSlot, cap);
        errdefer a.free(slots);
        @memset(slots, .{});
        slots[0] = .{
            .shard_idx = 0,
            .last_used = 1,
            .mapped = mapped,
            .inline_raw = null,
        };

        var map = std.StringHashMap(usize).init(a);
        errdefer map.deinit();
        for (parsed.tensors, 0..) |t, idx| {
            try map.put(t.name, idx);
        }

        return .{
            .a = a,
            .shards = shards,
            .cache_slots = slots,
            .tensors = parsed.tensors,
            .name_to_idx = map,
            .lru_clock = 1,
        };
    }

    fn openIndex(a: std.mem.Allocator, index_path: []const u8, opts: OpenOptions) !SafetensorsSet {
        const idx_z = try dupeZ(a, index_path);
        defer a.free(idx_z);

        const idx_bytes = try readAllWinFile(a, idx_z, @intCast(MAX_HEADER_BYTES));
        defer a.free(idx_bytes);

        var parsed_idx = std.json.parseFromSlice(std.json.Value, a, idx_bytes, .{}) catch return error.InvalidIndexJson;
        defer parsed_idx.deinit();
        if (parsed_idx.value != .object) return error.InvalidIndexJson;

        const wm_val = parsed_idx.value.object.get("weight_map") orelse return error.InvalidIndexJson;
        if (wm_val != .object) return error.InvalidIndexJson;
        const wm = wm_val.object;
        if (wm.count() == 0) return error.EmptyWeightMap;

        const base_dir = dirName(index_path);

        // 1. Collect unique shard files referenced by `weight_map`.
        var shard_paths: std.ArrayList(ShardSource) = .empty;
        errdefer {
            for (shard_paths.items) |sp| if (sp.path_z) |pz| a.free(pz);
            shard_paths.deinit(a);
        }
        var rel_to_shard = std.StringHashMap(usize).init(a);
        defer rel_to_shard.deinit();

        var wm_it = wm.iterator();
        while (wm_it.next()) |kv| {
            if (kv.value_ptr.* != .string) return error.InvalidIndexJson;
            const rel = kv.value_ptr.*.string;
            if (!rel_to_shard.contains(rel)) {
                const full_z = try joinSafeShardPath(a, base_dir, rel);
                const s_idx = shard_paths.items.len;
                {
                    errdefer a.free(full_z);
                    try shard_paths.append(a, .{ .path_z = full_z });
                }
                try rel_to_shard.put(rel, s_idx);
            }
        }

        const cap = @max(@as(usize, 1), opts.max_open_shards);
        var self_owned = false;
        const slots = try a.alloc(CacheSlot, cap);
        @memset(slots, .{});
        errdefer if (!self_owned) a.free(slots);

        const shards_slice = try shard_paths.toOwnedSlice(a);
        errdefer if (!self_owned) {
            for (shards_slice) |sp| if (sp.path_z) |pz| a.free(pz);
            a.free(shards_slice);
        };

        var self = SafetensorsSet{
            .a = a,
            .shards = shards_slice,
            .cache_slots = slots,
            .tensors = &.{},
            .name_to_idx = std.StringHashMap(usize).init(a),
        };
        self_owned = true;
        errdefer self.close();

        // 2. Parse & validate every shard's header via the bounded LRU slot cache so we never
        //    hold more than `max_open_shards` open `mmap` views at any instant.
        const shard_metas = try a.alloc([]TensorMeta, self.shards.len);
        defer {
            for (shard_metas) |sm| {
                for (sm) |t| a.free(t.name);
                a.free(sm);
            }
            a.free(shard_metas);
        }
        @memset(shard_metas, &.{});

        var shard_maps = try a.alloc(std.StringHashMap(usize), self.shards.len);
        defer {
            for (shard_maps) |*sm| sm.deinit();
            a.free(shard_maps);
        }
        for (shard_maps) |*sm| sm.* = std.StringHashMap(usize).init(a);

        for (0..self.shards.len) |s_idx| {
            const raw = try self.getShardRawSlice(s_idx);
            const hdr = try parseAndValidateHeader(a, raw, s_idx);
            self.shards[s_idx].data_start = hdr.data_start;
            self.shards[s_idx].expected_min_size = @intCast(raw.len);
            shard_metas[s_idx] = hdr.tensors;
            for (hdr.tensors, 0..) |t, local_i| {
                try shard_maps[s_idx].put(t.name, local_i);
            }
        }

        // 3. Build unified tensor index matching `weight_map`.
        var all_tensors: std.ArrayList(TensorMeta) = .empty;
        errdefer {
            for (all_tensors.items) |t| a.free(t.name);
            all_tensors.deinit(a);
        }

        var wm_it2 = wm.iterator();
        while (wm_it2.next()) |kv| {
            const tname = kv.key_ptr.*;
            const rel = kv.value_ptr.*.string;
            const s_idx = rel_to_shard.get(rel).?;
            const local_i = shard_maps[s_idx].get(tname) orelse return error.MissingTensorInShard;
            const src_meta = shard_metas[s_idx][local_i];

            const owned_name = try a.dupe(u8, src_meta.name);
            const global_i = all_tensors.items.len;
            {
                errdefer a.free(owned_name);
                try all_tensors.append(a, .{
                    .name = owned_name,
                    .dtype = src_meta.dtype,
                    .ndim = src_meta.ndim,
                    .dims = src_meta.dims,
                    .data_offset = src_meta.data_offset,
                    .byte_len = src_meta.byte_len,
                    .shard_idx = s_idx,
                });
            }
            try self.name_to_idx.put(owned_name, global_i);
        }

        self.tensors = try all_tensors.toOwnedSlice(a);
        return self;
    }

    pub fn close(self: *SafetensorsSet) void {
        self.name_to_idx.deinit();
        for (self.tensors) |t| self.a.free(t.name);
        if (self.tensors.len > 0) self.a.free(self.tensors);
        for (self.cache_slots) |sl| {
            if (sl.mapped) |m| m.unmap();
        }
        self.a.free(self.cache_slots);
        for (self.shards) |sp| {
            if (sp.path_z) |pz| self.a.free(pz);
        }
        self.a.free(self.shards);
    }

    pub fn shardCount(self: *const SafetensorsSet) usize {
        return self.shards.len;
    }

    pub fn tensorCount(self: *const SafetensorsSet) usize {
        return self.tensors.len;
    }

    pub fn openShardCount(self: *const SafetensorsSet) usize {
        var cnt: usize = 0;
        for (self.cache_slots) |sl| {
            if (sl.shard_idx != null) cnt += 1;
        }
        return cnt;
    }

    pub fn findTensor(self: *const SafetensorsSet, name: []const u8) ?TensorMeta {
        const idx = self.name_to_idx.get(name) orelse return null;
        return self.tensors[idx];
    }

    pub fn getTensorMeta(self: *const SafetensorsSet, name: []const u8) !TensorMeta {
        return self.findTensor(name) orelse error.TensorNotFound;
    }

    fn getShardRawSlice(self: *SafetensorsSet, shard_idx: usize) ![]const u8 {
        // Check active cache slots first
        for (self.cache_slots) |*sl| {
            if (sl.shard_idx == shard_idx) {
                self.cache_hits += 1;
                self.lru_clock += 1;
                sl.last_used = self.lru_clock;
                if (sl.inline_raw) |ir| return ir;
                return sl.mapped.?.raw;
            }
        }

        // Cache miss: find free slot or evict least-recently-used slot
        self.cache_misses += 1;
        var victim: usize = 0;
        var found_empty = false;
        var min_used: u64 = std.math.maxInt(u64);
        for (self.cache_slots, 0..) |sl, i| {
            if (sl.shard_idx == null) {
                victim = i;
                found_empty = true;
                break;
            }
            if (sl.last_used < min_used) {
                min_used = sl.last_used;
                victim = i;
            }
        }
        if (!found_empty) {
            if (self.cache_slots[victim].mapped) |m| m.unmap();
            self.cache_slots[victim] = .{};
            self.evictions += 1;
        }

        const pz = self.shards[shard_idx].path_z orelse return error.InvalidShardPath;
        const mapped = try mmapReadOnlyFile(pz);
        if (mapped.raw.len < self.shards[shard_idx].expected_min_size) {
            mapped.unmap();
            return error.TruncatedHeader;
        }
        self.lru_clock += 1;
        self.cache_slots[victim] = .{
            .shard_idx = shard_idx,
            .last_used = self.lru_clock,
            .mapped = mapped,
            .inline_raw = null,
        };
        return mapped.raw;
    }

    /// Return a zero-copy byte slice to `meta`'s payload inside the currently cached shard `mmap`.
    ///
    /// Lifetime warning: The returned slice points directly into an LRU-cached `mmap` region and
    /// remains valid **only** while `meta.shard_idx` stays pinned in the cache — i.e., before any
    /// subsequent shard lookup that triggers LRU eviction (accessing `> max_open_shards` distinct
    /// shards) and before `close()`. Use `copyTensorBytesAlloc`, `readTensorAsF32Slice`, or
    /// `streamRowsF32` whenever data must outlive shard eviction.
    pub fn getTensorBytesPinned(self: *SafetensorsSet, meta: TensorMeta) ![]const u8 {
        const raw = try self.getShardRawSlice(meta.shard_idx);
        const ds = self.shards[meta.shard_idx].data_start;
        const s0 = ds + @as(usize, @intCast(meta.data_offset));
        const s1 = s0 + @as(usize, @intCast(meta.byte_len));
        if (s1 > raw.len) return error.OutOfBoundsOffset;
        return raw[s0..s1];
    }

    /// Copy raw tensor bytes into a newly allocated buffer (eviction-safe across any shard count).
    pub fn copyTensorBytesAlloc(self: *SafetensorsSet, a: std.mem.Allocator, name: []const u8) ![]u8 {
        const meta = try self.getTensorMeta(name);
        const src = try self.getTensorBytesPinned(meta);
        const out = try a.alloc(u8, src.len);
        @memcpy(out, src);
        return out;
    }

    /// Read an entire tensor as an allocated `[]f32` slice (supports `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, and integer dtypes).
    /// `scale_opt` applies a multiplicative dequant scale (useful for FP8 `weight_scale`, defaults to `1.0`).
    pub fn readTensorAsF32Slice(self: *SafetensorsSet, a: std.mem.Allocator, name: []const u8, scale_opt: ?f32) ![]f32 {
        const meta = try self.getTensorMeta(name);
        const raw = try self.getTensorBytesPinned(meta);
        const n: usize = @intCast(meta.elemCount());
        const out = try a.alloc(f32, n);
        errdefer a.free(out);
        try dequantizeElementsF32(meta.dtype, raw, scale_opt orelse 1.0, out);
        return out;
    }

    /// Stream rows `[row_start .. row_start + n_rows)` directly from the `mmap`-ed shard into caller-supplied
    /// `out_f32` (`out_f32.len >= n_rows * cols`), avoiding full-tensor F32 allocations.
    pub fn streamRowsF32(
        self: *SafetensorsSet,
        name: []const u8,
        row_start: usize,
        n_rows: usize,
        scale_opt: ?f32,
        out_f32: []f32,
    ) !void {
        const meta = try self.getTensorMeta(name);
        const total_rows = meta.rows();
        const n_cols = meta.cols();
        if (row_start > total_rows or n_rows > total_rows - row_start) return error.OutOfBoundsOffset;
        const need_elems = std.math.mul(usize, n_rows, n_cols) catch return error.ArithmeticOverflow;
        if (out_f32.len < need_elems) return error.InvalidBufferSize;

        const raw = try self.getTensorBytesPinned(meta);
        const elem_bytes = meta.dtype.byteSize();
        const row_bytes = std.math.mul(usize, n_cols, elem_bytes) catch return error.ArithmeticOverflow;
        const byte_off = std.math.mul(usize, row_start, row_bytes) catch return error.ArithmeticOverflow;
        const byte_len = std.math.mul(usize, n_rows, row_bytes) catch return error.ArithmeticOverflow;
        if (byte_off + byte_len > raw.len) return error.OutOfBoundsOffset;

        try dequantizeElementsF32(meta.dtype, raw[byte_off .. byte_off + byte_len], scale_opt orelse 1.0, out_f32[0..need_elems]);
    }
};

fn dupeZ(a: std.mem.Allocator, s: []const u8) ![:0]u8 {
    const out = try a.allocSentinel(u8, s.len, 0);
    @memcpy(out, s);
    return out;
}

fn dirName(path: []const u8) []const u8 {
    var i: usize = path.len;
    while (i > 0) {
        i -= 1;
        if (path[i] == '/' or path[i] == '\\') return path[0..i];
    }
    return "";
}

fn joinSafeShardPath(a: std.mem.Allocator, base_dir: []const u8, rel: []const u8) ![:0]u8 {
    if (rel.len == 0) return error.InvalidShardPath;
    if (rel[0] == '/' or rel[0] == '\\') return error.InvalidShardPath;
    if (rel.len >= 2 and rel[1] == ':') return error.InvalidShardPath;
    if (std.mem.indexOfScalar(u8, rel, 0) != null) return error.InvalidShardPath;

    // Reject `..` parent traversal segments
    var start: usize = 0;
    for (rel, 0..) |ch, idx| {
        if (ch == '/' or ch == '\\') {
            if (std.mem.eql(u8, rel[start..idx], "..")) return error.InvalidShardPath;
            start = idx + 1;
        }
    }
    if (std.mem.eql(u8, rel[start..], "..")) return error.InvalidShardPath;

    const total_len = if (base_dir.len > 0) base_dir.len + 1 + rel.len else rel.len;
    const out = try a.allocSentinel(u8, total_len, 0);
    var p: usize = 0;
    if (base_dir.len > 0) {
        for (base_dir) |ch| {
            out[p] = if (ch == '/' or ch == '\\') hrx.path_sep else ch;
            p += 1;
        }
        out[p] = hrx.path_sep;
        p += 1;
    }
    for (rel) |ch| {
        out[p] = if (ch == '/' or ch == '\\') hrx.path_sep else ch;
        p += 1;
    }
    return out;
}

// Synthetic `.safetensors` Writer Helpers (Tests)
// =============================================================================

pub const SyntheticTensorSpec = struct {
    name: []const u8,
    dtype: DType,
    dims: []const u64,
    data: []const u8,
};

fn writeJsonEscaped(al: std.mem.Allocator, buf: *std.ArrayList(u8), s: []const u8) !void {
    try buf.append(al, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try buf.appendSlice(al, "\\\""),
            '\\' => try buf.appendSlice(al, "\\\\"),
            '\n' => try buf.appendSlice(al, "\\n"),
            '\r' => try buf.appendSlice(al, "\\r"),
            '\t' => try buf.appendSlice(al, "\\t"),
            else => try buf.append(al, ch),
        }
    }
    try buf.append(al, '"');
}

/// Build an exact Safetensors binary buffer in memory (`8B hdr_len + JSON + packed payloads`).
pub fn buildSafetensorsBuffer(
    a: std.mem.Allocator,
    specs: []const SyntheticTensorSpec,
    metadata_format: ?[]const u8,
) ![]u8 {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);

    try hdr.append(a, '{');
    var need_comma = false;
    if (metadata_format) |fmt_str| {
        try hdr.appendSlice(a, "\"__metadata__\":{\"format\":");
        try writeJsonEscaped(a, &hdr, fmt_str);
        try hdr.append(a, '}');
        need_comma = true;
    }

    var cur_off: u64 = 0;
    var num_buf: [64]u8 = undefined;
    for (specs) |sp| {
        var elems: u64 = 1;
        for (sp.dims) |d| elems = std.math.mul(u64, elems, d) catch return error.ShapeByteMismatch;
        const exp_bytes = std.math.mul(u64, elems, @as(u64, sp.dtype.byteSize())) catch return error.ShapeByteMismatch;
        if (sp.data.len != exp_bytes) return error.ShapeByteMismatch;

        if (need_comma) try hdr.append(a, ',');
        need_comma = true;
        try writeJsonEscaped(a, &hdr, sp.name);
        try hdr.appendSlice(a, ":{\"dtype\":\"");
        try hdr.appendSlice(a, sp.dtype.name());
        try hdr.appendSlice(a, "\",\"shape\":[");
        for (sp.dims, 0..) |d, di| {
            if (di > 0) try hdr.append(a, ',');
            const ds = try std.fmt.bufPrint(&num_buf, "{d}", .{d});
            try hdr.appendSlice(a, ds);
        }
        try hdr.appendSlice(a, "],\"data_offsets\":[");
        const end_off = cur_off + exp_bytes;
        const os = try std.fmt.bufPrint(&num_buf, "{d},{d}", .{ cur_off, end_off });
        try hdr.appendSlice(a, os);
        try hdr.appendSlice(a, "]}");
        cur_off = end_off;
    }
    try hdr.append(a, '}');

    // Align JSON header to 8 bytes with trailing spaces (matching HuggingFace `safetensors` convention)
    while ((hdr.items.len % 8) != 0) try hdr.append(a, ' ');

    const total_len: usize = 8 + hdr.items.len + @as(usize, @intCast(cur_off));
    const out = try a.alloc(u8, total_len);
    std.mem.writeInt(u64, out[0..8], @as(u64, @intCast(hdr.items.len)), .little);
    @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);
    var p: usize = 8 + hdr.items.len;
    for (specs) |sp| {
        @memcpy(out[p .. p + sp.data.len], sp.data);
        p += sp.data.len;
    }
    return out;
}

fn writeWinFileBytes(path_z: [*:0]const u8, data: []const u8) !void {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
    const fh = win.CreateFileA(path_z, win.GENERIC_WRITE, 0, null, win.CREATE_ALWAYS, win.FILE_ATTRIBUTE_NORMAL, null);
    if (@intFromPtr(fh) == win.INVALID_HANDLE_VALUE) return error.IoFailed;
    defer _ = win.CloseHandle(fh);
    var off: usize = 0;
    while (off < data.len) {
        const chunk: win.DWORD = @intCast(@min(data.len - off, 64 * 1024 * 1024));
        var wr: win.DWORD = 0;
        if (win.WriteFile(fh, data.ptr + off, chunk, &wr, null) == 0 or wr == 0) return error.IoFailed;
        off += wr;
    }
}

pub fn writeSafetensorsFile(
    a: std.mem.Allocator,
    path: []const u8,
    specs: []const SyntheticTensorSpec,
    metadata_format: ?[]const u8,
) !void {
    const buf = try buildSafetensorsBuffer(a, specs, metadata_format);
    defer a.free(buf);
    const pz = try dupeZ(a, path);
    defer a.free(pz);
    try writeWinFileBytes(pz, buf);
}

/// Write a multi-shard Safetensors checkpoint (`{prefix}-00001-of-NNNNN.safetensors`, ...) +
/// `model.safetensors.index.json` into `dir_path`, returning the allocated index file path.
pub fn writeShardedSafetensorsSet(
    a: std.mem.Allocator,
    dir_path: []const u8,
    shard_prefix: []const u8,
    shard_specs: []const []const SyntheticTensorSpec,
    index_filename: []const u8,
) ![]u8 {
    var total_bytes: u64 = 0;
    var idx_json: std.ArrayList(u8) = .empty;
    defer idx_json.deinit(a);

    const n_shards = shard_specs.len;
    var rel_names = try a.alloc([]u8, n_shards);
    defer {
        for (rel_names) |rn| a.free(rn);
        a.free(rel_names);
    }

    for (shard_specs, 0..) |specs, si| {
        const rel = try std.fmt.allocPrint(a, "{s}-{d:0>5}-of-{d:0>5}.safetensors", .{ shard_prefix, si + 1, n_shards });
        rel_names[si] = rel;
        const full = try std.fmt.allocPrint(a, "{s}{c}{s}", .{ dir_path, hrx.path_sep, rel });
        defer a.free(full);
        try writeSafetensorsFile(a, full, specs, "pt");
        for (specs) |sp| total_bytes += sp.data.len;
    }

    var nbuf: [64]u8 = undefined;
    try idx_json.appendSlice(a, "{\"metadata\":{\"total_size\":");
    try idx_json.appendSlice(a, try std.fmt.bufPrint(&nbuf, "{d}", .{total_bytes}));
    try idx_json.appendSlice(a, "},\"weight_map\":{");
    var first = true;
    for (shard_specs, 0..) |specs, si| {
        for (specs) |sp| {
            if (!first) try idx_json.append(a, ',');
            first = false;
            try writeJsonEscaped(a, &idx_json, sp.name);
            try idx_json.append(a, ':');
            try writeJsonEscaped(a, &idx_json, rel_names[si]);
        }
    }
    try idx_json.appendSlice(a, "}}");

    const idx_path = try std.fmt.allocPrint(a, "{s}{c}{s}", .{ dir_path, hrx.path_sep, index_filename });
    errdefer a.free(idx_path);
    const idx_z = try dupeZ(a, idx_path);
    defer a.free(idx_z);
    try writeWinFileBytes(idx_z, idx_json.items);
    return idx_path;
}

// =============================================================================
// Unit & Integration Tests
// =============================================================================

test "Safetensors round-trip single-file BF16, F16, F32, F8_E4M3 via mmap" {
    if (comptime !hrx.is_supported) return;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_str = try std.fmt.allocPrint(a, ".zig-cache{c}tmp{c}{s}", .{ hrx.path_sep, hrx.path_sep, &tmp.sub_path });
    defer a.free(dir_str);
    // Arbitrary filename (e.g. `weights.safetensors`, matching `dit/` & `decoder/`)
    const file_path = try std.fmt.allocPrint(a, "{s}{c}weights.safetensors", .{ dir_str, hrx.path_sep });
    defer a.free(file_path);

    const ref_vals = [_]f32{ -1.5, -0.25, 0.0, 0.125, 0.75, 2.0, -3.5, 4.25 };
    var f32_bytes: [ref_vals.len * 4]u8 = undefined;
    var f16_bytes: [ref_vals.len * 2]u8 = undefined;
    var bf16_bytes: [ref_vals.len * 2]u8 = undefined;
    var f8_bytes: [ref_vals.len]u8 = undefined;
    for (ref_vals, 0..) |v, i| {
        std.mem.writeInt(u32, f32_bytes[i * 4 ..][0..4], @bitCast(v), .little);
        std.mem.writeInt(u16, f16_bytes[i * 2 ..][0..2], f32ToF16(v), .little);
        std.mem.writeInt(u16, bf16_bytes[i * 2 ..][0..2], f32ToBf16(v), .little);
        f8_bytes[i] = f32ToF8E4M3(v * 2.0); // scale=0.5 on read
    }
    var scalar_f32: [4]u8 = undefined;
    std.mem.writeInt(u32, &scalar_f32, @bitCast(@as(f32, 0.5)), .little);

    const specs = [_]SyntheticTensorSpec{
        .{ .name = "t.f32", .dtype = .F32, .dims = &.{ 2, 4 }, .data = &f32_bytes },
        .{ .name = "t.f16", .dtype = .F16, .dims = &.{ 2, 4 }, .data = &f16_bytes },
        .{ .name = "t.bf16", .dtype = .BF16, .dims = &.{ 2, 4 }, .data = &bf16_bytes },
        .{ .name = "t.f8", .dtype = .F8_E4M3, .dims = &.{ 2, 4 }, .data = &f8_bytes },
        .{ .name = "t.f8_scale", .dtype = .F32, .dims = &.{}, .data = &scalar_f32 },
    };
    try writeSafetensorsFile(a, file_path, &specs, "pt");

    var set = try SafetensorsSet.open(a, file_path);
    defer set.close();
    try std.testing.expectEqual(@as(usize, 1), set.shardCount());
    try std.testing.expectEqual(@as(usize, 5), set.tensorCount());

    const got_f32 = try set.readTensorAsF32Slice(a, "t.f32", null);
    defer a.free(got_f32);
    const got_f16 = try set.readTensorAsF32Slice(a, "t.f16", null);
    defer a.free(got_f16);
    const got_bf16 = try set.readTensorAsF32Slice(a, "t.bf16", null);
    defer a.free(got_bf16);
    const got_scale = try set.readTensorAsF32Slice(a, "t.f8_scale", null);
    defer a.free(got_scale);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), got_scale[0], 1e-6);

    const got_f8 = try set.readTensorAsF32Slice(a, "t.f8", got_scale[0]);
    defer a.free(got_f8);

    for (ref_vals, 0..) |rv, i| {
        try std.testing.expectApproxEqAbs(rv, got_f32[i], 1e-6);
        try std.testing.expectApproxEqAbs(rv, got_f16[i], 1e-3);
        try std.testing.expectApproxEqAbs(rv, got_bf16[i], 2e-2);
        try std.testing.expectApproxEqAbs(f8E4M3ToF32(f32ToF8E4M3(rv * 2.0), 0.5), got_f8[i], 1e-6);
        try std.testing.expectApproxEqAbs(rv, got_f8[i], 0.26);
    }
    // Verify FP8 E4M3FN subnormal, normal, and max (448.0) round-trip
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / 512.0), f8E4M3ToF32(f32ToF8E4M3(1.0 / 512.0), 1.0), 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 7.0 / 512.0), f8E4M3ToF32(f32ToF8E4M3(7.0 / 512.0), 1.0), 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, -448.0), f8E4M3ToF32(f32ToF8E4M3(-500.0), 1.0), 1e-6);
    try std.testing.expect(std.math.isNan(f8E4M3ToF32(0x7F, 1.0)));

    // Streaming row slice check (row 1 only = 4 elements)
    var row1: [4]f32 = undefined;
    try set.streamRowsF32("t.f32", 1, 1, null, &row1);
    for (0..4) |c| try std.testing.expectApproxEqAbs(ref_vals[4 + c], row1[c], 1e-6);
}

test "Safetensors sharded model.safetensors.index.json round-trip with max_open_shards=2 LRU eviction" {
    if (comptime !hrx.is_supported) return;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_str = try std.fmt.allocPrint(a, ".zig-cache{c}tmp{c}{s}", .{ hrx.path_sep, hrx.path_sep, &tmp.sub_path });
    defer a.free(dir_str);

    var w0_bf: [16 * 2]u8 = undefined;
    var w1_f16: [16 * 2]u8 = undefined;
    var w2_f8: [16]u8 = undefined;
    for (0..16) |i| {
        const fi: f32 = @floatFromInt(i + 1);
        std.mem.writeInt(u16, w0_bf[i * 2 ..][0..2], f32ToBf16(fi * 0.25), .little);
        std.mem.writeInt(u16, w1_f16[i * 2 ..][0..2], f32ToF16(-fi * 0.5), .little);
        w2_f8[i] = f32ToF8E4M3(fi * 0.125);
    }

    const s0 = [_]SyntheticTensorSpec{.{ .name = "blk.0.w", .dtype = .BF16, .dims = &.{ 2, 8 }, .data = &w0_bf }};
    const s1 = [_]SyntheticTensorSpec{.{ .name = "blk.1.w", .dtype = .F16, .dims = &.{ 2, 8 }, .data = &w1_f16 }};
    const s2 = [_]SyntheticTensorSpec{.{ .name = "blk.2.w", .dtype = .F8_E4M3, .dims = &.{ 2, 8 }, .data = &w2_f8 }};
    const shards = [_][]const SyntheticTensorSpec{ &s0, &s1, &s2 };

    const idx_path = try writeShardedSafetensorsSet(a, dir_str, "model", &shards, "model.safetensors.index.json");
    defer a.free(idx_path);

    var set = try SafetensorsSet.openWithOptions(a, idx_path, .{ .max_open_shards = 2 });
    defer set.close();

    try std.testing.expectEqual(@as(usize, 3), set.shardCount());
    try std.testing.expectEqual(@as(usize, 3), set.tensorCount());
    try std.testing.expect(set.openShardCount() <= 2);

    // Cycle across all 3 shards repeatedly to force bounded LRU eviction & clean remap
    for (0..2) |_| {
        const d0 = try set.readTensorAsF32Slice(a, "blk.0.w", null);
        defer a.free(d0);
        const d1 = try set.readTensorAsF32Slice(a, "blk.1.w", null);
        defer a.free(d1);
        const d2 = try set.readTensorAsF32Slice(a, "blk.2.w", null);
        defer a.free(d2);

        try std.testing.expect(set.openShardCount() <= 2);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), d0[3], 1e-2); // (3+1)*0.25
        try std.testing.expectApproxEqAbs(@as(f32, -2.0), d1[3], 1e-2); // -(3+1)*0.5
        try std.testing.expectApproxEqAbs(@as(f32, 0.5), d2[3], 1e-4); // (3+1)*0.125
    }
    try std.testing.expect(set.evictions >= 3);
}

test "Safetensors openIndex mid-load failure cleans up mapped shards without leaks or double-free" {
    if (comptime !hrx.is_supported) return;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_str = try std.fmt.allocPrint(a, ".zig-cache{c}tmp{c}{s}", .{ hrx.path_sep, hrx.path_sep, &tmp.sub_path });
    defer a.free(dir_str);

    // Valid shard 1
    var w0_f32: [4 * 4]u8 = undefined;
    @memset(&w0_f32, 0);
    const shard1_path = try std.fmt.allocPrint(a, "{s}{c}s-00001.safetensors", .{ dir_str, hrx.path_sep });
    defer a.free(shard1_path);
    try writeSafetensorsFile(a, shard1_path, &.{
        .{ .name = "blk.0.w", .dtype = .F32, .dims = &.{4}, .data = &w0_f32 },
    }, "pt");

    // Case A: shard 2 missing -> FileNotFound after shard 1 was already mmap'd
    {
        const idx_missing = try std.fmt.allocPrint(a, "{s}{c}missing.index.json", .{ dir_str, hrx.path_sep });
        defer a.free(idx_missing);
        const idx_z = try dupeZ(a, idx_missing);
        defer a.free(idx_z);
        try writeWinFileBytes(idx_z, "{\"weight_map\":{\"blk.0.w\":\"s-00001.safetensors\",\"blk.1.w\":\"s-00002-missing.safetensors\"}}");
        try std.testing.expectError(error.FileNotFound, SafetensorsSet.openWithOptions(a, idx_missing, .{ .max_open_shards = 2 }));
    }

    // Case B: shard 2 corrupt -> TruncatedHeader after shard 1 was mmap'd
    {
        const shard2_bad = try std.fmt.allocPrint(a, "{s}{c}s-00002-bad.safetensors", .{ dir_str, hrx.path_sep });
        defer a.free(shard2_bad);
        const s2_z = try dupeZ(a, shard2_bad);
        defer a.free(s2_z);
        var bad_hdr: [12]u8 = @splat(0);
        std.mem.writeInt(u64, bad_hdr[0..8], 1024, .little);
        try writeWinFileBytes(s2_z, &bad_hdr);

        const idx_corrupt = try std.fmt.allocPrint(a, "{s}{c}corrupt.index.json", .{ dir_str, hrx.path_sep });
        defer a.free(idx_corrupt);
        const idx_z = try dupeZ(a, idx_corrupt);
        defer a.free(idx_z);
        try writeWinFileBytes(idx_z, "{\"weight_map\":{\"blk.0.w\":\"s-00001.safetensors\",\"blk.1.w\":\"s-00002-bad.safetensors\"}}");
        try std.testing.expectError(error.TruncatedHeader, SafetensorsSet.openWithOptions(a, idx_corrupt, .{ .max_open_shards = 1 }));
    }

    // Case C: both shards valid, but weight_map names a tensor absent from shard 2 -> MissingTensorInShard mid-loop
    {
        const shard2_ok = try std.fmt.allocPrint(a, "{s}{c}s-00002-ok.safetensors", .{ dir_str, hrx.path_sep });
        defer a.free(shard2_ok);
        try writeSafetensorsFile(a, shard2_ok, &.{
            .{ .name = "blk.1.actual", .dtype = .F32, .dims = &.{4}, .data = &w0_f32 },
        }, "pt");

        const idx_miss_tensor = try std.fmt.allocPrint(a, "{s}{c}missing_tensor.index.json", .{ dir_str, hrx.path_sep });
        defer a.free(idx_miss_tensor);
        const idx_z = try dupeZ(a, idx_miss_tensor);
        defer a.free(idx_z);
        try writeWinFileBytes(idx_z, "{\"weight_map\":{\"blk.0.w\":\"s-00001.safetensors\",\"blk.1.ghost\":\"s-00002-ok.safetensors\"}}");
        try std.testing.expectError(error.MissingTensorInShard, SafetensorsSet.openWithOptions(a, idx_miss_tensor, .{ .max_open_shards = 2 }));
    }
}

test "Safetensors rejects corrupt headers (TruncatedHeader, HeaderTooLarge, OutOfBoundsOffset, ShapeByteMismatch, InvalidDtype)" {
    const a = std.testing.allocator;

    // 1. File < 8 bytes -> TruncatedHeader
    try std.testing.expectError(error.TruncatedHeader, SafetensorsShard.openSlice(a, "abc"));

    // 2. hdr_len > file_size - 8 -> TruncatedHeader
    var trunc_buf: [16]u8 = @splat(0);
    std.mem.writeInt(u64, trunc_buf[0..8], 64, .little);
    try std.testing.expectError(error.TruncatedHeader, SafetensorsShard.openSlice(a, &trunc_buf));

    // 3. hdr_len > 64 MiB -> HeaderTooLarge
    var huge_buf: [16]u8 = @splat(0);
    std.mem.writeInt(u64, huge_buf[0..8], MAX_HEADER_BYTES + 8, .little);
    try std.testing.expectError(error.HeaderTooLarge, SafetensorsShard.openSlice(a, &huge_buf));

    // 4. OutOfBoundsOffset (data_offsets end past file end)
    {
        const j = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,100]}}";
        var buf: [8 + j.len + 8]u8 = @splat(0);
        std.mem.writeInt(u64, buf[0..8], j.len, .little);
        @memcpy(buf[8 .. 8 + j.len], j);
        try std.testing.expectError(error.OutOfBoundsOffset, SafetensorsShard.openSlice(a, &buf));
    }

    // 5. ShapeByteMismatch (shape [2,2] F32 needs 16B, offsets give 8B)
    {
        const j = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,8]}}";
        var buf: [8 + j.len + 8]u8 = @splat(0);
        std.mem.writeInt(u64, buf[0..8], j.len, .little);
        @memcpy(buf[8 .. 8 + j.len], j);
        try std.testing.expectError(error.ShapeByteMismatch, SafetensorsShard.openSlice(a, &buf));
    }

    // 6. InvalidDtype
    {
        const j = "{\"w\":{\"dtype\":\"Q4_K\",\"shape\":[2],\"data_offsets\":[0,8]}}";
        var buf: [8 + j.len + 8]u8 = @splat(0);
        std.mem.writeInt(u64, buf[0..8], j.len, .little);
        @memcpy(buf[8 .. 8 + j.len], j);
        try std.testing.expectError(error.InvalidDtype, SafetensorsShard.openSlice(a, &buf));
    }

    // 7. InvalidHeaderJson
    {
        const j = "{not valid json";
        var buf: [8 + j.len]u8 = @splat(0);
        std.mem.writeInt(u64, buf[0..8], j.len, .little);
        @memcpy(buf[8..], j);
        try std.testing.expectError(error.InvalidHeaderJson, SafetensorsShard.openSlice(a, &buf));
    }

    // 8. TooManyDims (> 8 dims)
    {
        const j = "{\"w\":{\"dtype\":\"U8\",\"shape\":[1,1,1,1,1,1,1,1,1],\"data_offsets\":[0,1]}}";
        var buf: [8 + j.len + 1]u8 = @splat(0);
        std.mem.writeInt(u64, buf[0..8], j.len, .little);
        @memcpy(buf[8 .. 8 + j.len], j);
        try std.testing.expectError(error.TooManyDims, SafetensorsShard.openSlice(a, &buf));
    }
}

test "64-byte .xdna name check and deterministic ACE-Music namespace compaction without collision" {
    const long_le = "lyrics_encoder.transformer.layers.23.post_attention_layernorm.weight";
    const long_pe = "prompt_encoder.transformer.layers.23.post_attention_layernorm.weight";
    const long_le22 = "lyrics_encoder.transformer.layers.22.post_attention_layernorm.weight";
    const long_dit = "model.transformer.layers.23.linear_attn.attention_conv.kernel_projection.weight";
    const arbitrary_overlong = "very.long.custom.module.hierarchy.block.99.subcomponent.projection_alpha_beta_gamma.weight";

    try std.testing.expectEqual(@as(usize, 68), long_le.len);
    try std.testing.expect(!fitsXdnaName(long_le));
    try std.testing.expect(!fitsXdnaName(long_pe));
    try std.testing.expect(!fitsXdnaName(arbitrary_overlong));

    var b1: [XDNA_MAX_NAME_LEN]u8 = undefined;
    var b2: [XDNA_MAX_NAME_LEN]u8 = undefined;
    var b3: [XDNA_MAX_NAME_LEN]u8 = undefined;
    var b4: [XDNA_MAX_NAME_LEN]u8 = undefined;
    var b5: [XDNA_MAX_NAME_LEN]u8 = undefined;
    var b6: [XDNA_MAX_NAME_LEN]u8 = undefined;

    const c_le = compactXdnaName(long_le, &b1);
    const c_pe = compactXdnaName(long_pe, &b2);
    const c_le22 = compactXdnaName(long_le22, &b3);
    const c_dit = compactXdnaName(long_dit, &b4);
    const c_arb = compactXdnaName(arbitrary_overlong, &b5);
    const c_le_again = compactXdnaName(long_le, &b6);

    try std.testing.expect(fitsXdnaName(c_le));
    try std.testing.expect(fitsXdnaName(c_pe));
    try std.testing.expect(fitsXdnaName(c_le22));
    try std.testing.expect(fitsXdnaName(c_dit));
    try std.testing.expect(fitsXdnaName(c_arb));

    // Deterministic & collision-free
    try std.testing.expectEqualStrings(c_le, c_le_again);
    try std.testing.expect(!std.mem.eql(u8, c_le, c_pe));
    try std.testing.expect(!std.mem.eql(u8, c_le, c_le22));
    try std.testing.expect(!std.mem.eql(u8, c_le, c_dit));
    try std.testing.expect(!std.mem.eql(u8, c_dit, c_arb));
}
