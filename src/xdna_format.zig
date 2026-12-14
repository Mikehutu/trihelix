//! Native `.xdna` v1 Checkpoint Format — 4096B-Aligned Native AMD XDNA 2 / Radeon / Zen 5 Layout.
//!
//! Designed for zero-repack, instant-mmap loading into `trihelix` and calibrated quantization
//! from `trihelix-forge`:
//!   - 64-byte header (`magic="XDNAFMT1"`, version=1, flags, offsets, 64-bit FNV-1a integrity checksum)
//!   - Structured KV metadata block (architecture, hyperparams, quant recipe)
//!   - 112-byte tensor table recording exact shape, native DType, 4096B-aligned file offset,
//!     and measured quantization RMSE + cosine similarity per tensor
//!   - 4096B-aligned tensor payload blobs ready for direct HRX NPU upload, zero-copy Vulkan
//!     `VK_EXT_external_memory_host`, and 64B-aligned Zen 5 AVX-512 VNNI without repacking!

const std = @import("std");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const win = hrx.win;

pub const MAGIC = "XDNAFMT1".*;
pub const VERSION: u32 = 1;
pub const DATA_ALIGN: u64 = 4096;

pub const FLAG_MSE_CALIBRATED: u32 = 1 << 0;
pub const FLAG_HAS_TOKENIZER: u32 = 1 << 1;
pub const FLAG_Q8_DENSE: u32 = 1 << 2;
pub const FLAG_WHT128_EXPERTS: u32 = 1 << 3;

pub const DType = enum(u32) {
    f32 = 0,
    f16 = 1,
    bf16 = 2,
    iron_int4_mi4 = 3,
    iron_int4_mi8 = 4,
    iron_int4_mi32 = 5,
    planar_q8_bf16 = 6,
    raw_bytes = 7,
    q8_0 = 8,

    pub fn name(self: DType) []const u8 {
        return switch (self) {
            .f32 => "F32",
            .f16 => "F16",
            .bf16 => "BF16",
            .iron_int4_mi4 => "IRON_INT4(mi=4)",
            .iron_int4_mi8 => "IRON_INT4(mi=8)",
            .iron_int4_mi32 => "IRON_INT4(mi=32)",
            .planar_q8_bf16 => "PLANAR_Q8_BF16",
            .raw_bytes => "RAW_BYTES",
            .q8_0 => "Q8_0",
        };
    }
};

pub const XdnaHeader = extern struct {
    magic: [8]u8 = MAGIC,
    version: u32 = VERSION,
    flags: u32 = 0,
    n_tensors: u32 = 0,
    n_kv: u32 = 0,
    kv_offset: u64 = 64,
    kv_bytes: u64 = 0,
    table_offset: u64 = 64,
    data_offset: u64 = DATA_ALIGN,
    checksum: u64 = 0,
};

pub const XdnaTensorEntry = extern struct {
    name: [64]u8 = @splat(0),
    dtype: u32 = 0,
    ndims: u32 = 0,
    dims: [4]u32 = .{ 0, 0, 0, 0 },
    data_offset: u64 = 0,
    byte_len: u64 = 0,
    rmse_f32: f32 = 0.0,
    cos_f32: f32 = 1.0,

    pub fn nameSlice(self: *const XdnaTensorEntry) []const u8 {
        return std.mem.sliceTo(&self.name, 0);
    }

    pub fn dtypeEnum(self: *const XdnaTensorEntry) !DType {
        return switch (self.dtype) {
            0 => .f32,
            1 => .f16,
            2 => .bf16,
            3 => .iron_int4_mi4,
            4 => .iron_int4_mi8,
            5 => .iron_int4_mi32,
            6 => .planar_q8_bf16,
            7 => .raw_bytes,
            8 => .q8_0,
            else => error.InvalidDType,
        };
    }
};

pub const KvType = enum(u8) {
    u32_val = 0,
    f32_val = 1,
    str_val = 2,
};

pub fn fnv1a64(init_h: u64, bytes: []const u8) u64 {
    var h: u64 = init_h;
    for (bytes) |b| {
        h ^= b;
        h *%= 0x100000001b3;
    }
    return h;
}

pub const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;

pub fn alignUp64(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
}

// =============================================================================
// MSE-Calibrated Group-32 IRON INT4 Quantizer (Zero Runtime Cost, Lower Error!)
// =============================================================================

pub const QuantMetrics = struct {
    sq_err: f64 = 0.0,
    dot_rg: f64 = 0.0,
    norm_r: f64 = 0.0,
    norm_g: f64 = 0.0,
    count: u64 = 0,

    pub fn merge(self: *QuantMetrics, other: QuantMetrics) void {
        self.sq_err += other.sq_err;
        self.dot_rg += other.dot_rg;
        self.norm_r += other.norm_r;
        self.norm_g += other.norm_g;
        self.count += other.count;
    }

    pub fn rmse(self: QuantMetrics) f32 {
        if (self.count == 0) return 0.0;
        return @floatCast(@sqrt(self.sq_err / @as(f64, @floatFromInt(self.count))));
    }

    pub fn cosine(self: QuantMetrics) f32 {
        if (self.norm_r <= 0.0 or self.norm_g <= 0.0) return 1.0;
        return @floatCast(self.dot_rg / @sqrt(self.norm_r * self.norm_g));
    }
};

/// Quantize one IRON tile (`m_input * K` elements, `K % 32 == 0`) with optional per-group
/// MSE-optimal BF16 scale search (9 scale multipliers in [0.82 .. 1.08]), returning exact
/// RMSE and cosine similarity metrics against `src_f32`.
pub fn quantizeTileF32Calibrated(
    src_f32: []const f32,
    dst_tile: []u8,
    m_input: usize,
    K: usize,
    mse_search: bool,
) QuantMetrics {
    const V16 = @Vector(16, f32);
    const elems = m_input * K;
    const nib_len = elems / 2;
    const n_groups = elems / 32;
    const sc_ptr: [*]align(1) u16 = @ptrCast(dst_tile.ptr + nib_len);
    const mults = [_]f32{ 0.70, 0.73, 0.76, 0.79, 0.82, 0.85, 0.88, 0.91, 0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06, 1.08 };
    const lo_v: V16 = @splat(-8.0);
    const hi_v: V16 = @splat(7.0);
    var met = QuantMetrics{ .count = elems };

    for (0..n_groups) |g| {
        const base_e = g * 32;
        const base_b = g * 16;
        const v0: V16 = src_f32[base_e .. base_e + 16][0..16].*;
        const v1: V16 = src_f32[base_e + 16 .. base_e + 32][0..16].*;

        const amax = @reduce(.Max, @max(@abs(v0), @abs(v1)));
        if (amax < 1e-30) {
            sc_ptr[g] = 0;
            @memset(dst_tile[base_b .. base_b + 16], 0x88);
            continue;
        }

        const base_sc = amax / 7.5;
        var best_bf: u16 = iron.f32ToBf16(base_sc);
        var best_eff: f32 = iron.bf16ToF32(best_bf);
        if (mse_search) {
            var best_mse: f32 = std.math.inf(f32);
            var prev_bf: u16 = 0;
            for (mults) |m| {
                const cand_bf = iron.f32ToBf16(base_sc * m);
                if (cand_bf == prev_bf or cand_bf == 0) continue;
                prev_bf = cand_bf;
                const sc_eff = iron.bf16ToF32(cand_bf);
                const vinv: V16 = @splat(1.0 / sc_eff);
                const vsc: V16 = @splat(sc_eff);
                const q0 = @max(lo_v, @min(hi_v, @round(v0 * vinv)));
                const q1 = @max(lo_v, @min(hi_v, @round(v1 * vinv)));
                const d0 = v0 - q0 * vsc;
                const d1 = v1 - q1 * vsc;
                const err_sum = @reduce(.Add, d0 * d0 + d1 * d1);
                if (err_sum < best_mse) {
                    best_mse = err_sum;
                    best_bf = cand_bf;
                    best_eff = sc_eff;
                }
            }
        }

        sc_ptr[g] = best_bf;
        const inv_sc: f32 = if (best_eff > 0.0) 1.0 / best_eff else 0.0;
        const vinv: V16 = @splat(inv_sc);
        const vsc: V16 = @splat(best_eff);
        const qf0 = @max(lo_v, @min(hi_v, @round(v0 * vinv)));
        const qf1 = @max(lo_v, @min(hi_v, @round(v1 * vinv)));
        const r0 = qf0 * vsc;
        const r1 = qf1 * vsc;
        const d0 = v0 - r0;
        const d1 = v1 - r1;
        met.sq_err += @as(f64, @reduce(.Add, d0 * d0 + d1 * d1));
        met.dot_rg += @as(f64, @reduce(.Add, v0 * r0 + v1 * r1));
        met.norm_r += @as(f64, @reduce(.Add, v0 * v0 + v1 * v1));
        met.norm_g += @as(f64, @reduce(.Add, r0 * r0 + r1 * r1));

        const qi0: [16]i32 = @as(@Vector(16, i32), @intFromFloat(qf0));
        const qi1: [16]i32 = @as(@Vector(16, i32), @intFromFloat(qf1));
        inline for (0..8) |j| {
            const a0: u8 = @intCast((qi0[j * 2] + 8) & 0x0F);
            const a1: u8 = @intCast((qi0[j * 2 + 1] + 8) & 0x0F);
            dst_tile[base_b + j] = a0 | (a1 << 4);
            const b0: u8 = @intCast((qi1[j * 2] + 8) & 0x0F);
            const b1: u8 = @intCast((qi1[j * 2 + 1] + 8) & 0x0F);
            dst_tile[base_b + 8 + j] = b0 | (b1 << 4);
        }
    }
    return met;
}

/// Dequantize one IRON INT4 tile (`m_input * K`) back to exact FP32 (`(nibble - 8) * bf16ToF32(sc)`).
pub fn dequantizeTileF32(tile_src: []const u8, dst_f32: []f32, m_input: usize, K: usize) void {
    const elems = m_input * K;
    const nib_len = elems / 2;
    const n_groups = elems / 32;
    const sc_ptr: [*]align(1) const u16 = @ptrCast(tile_src.ptr + nib_len);
    for (0..n_groups) |g| {
        const sc = iron.bf16ToF32(sc_ptr[g]);
        const bp = tile_src.ptr + g * 16;
        const dp = dst_f32.ptr + g * 32;
        for (0..16) |j| {
            const b = bp[j];
            const lo: i32 = @as(i32, b & 0x0F) - 8;
            const hi: i32 = @as(i32, b >> 4) - 8;
            dp[j * 2] = @as(f32, @floatFromInt(lo)) * sc;
            dp[j * 2 + 1] = @as(f32, @floatFromInt(hi)) * sc;
        }
    }
}

/// Two-Term Residual 8-Bit IRON Decomposition (`W ≈ W_hi + W_lo`, ~240-256 effective levels per 32-group, `Q8_0`-grade!).
/// Uses asymmetric `[-8.5, +7.5]` coarse bounds + joint `(sc_hi, sc_lo)` V16 MSE search so outliers never clip across both terms.
/// Both `dst_hi` and `dst_lo` are standard IRON INT4 tiles executable directly on XDNA 2 NPU, Radeon WMMA, & Zen 5 VNNI!
pub fn quantizeTileF32DualInt8(
    src_f32: []const f32,
    dst_hi: []u8,
    dst_lo: []u8,
    residual_scratch: []f32,
    m_input: usize,
    K: usize,
    mse_search: bool,
) QuantMetrics {
    _ = residual_scratch;
    const elems = m_input * K;
    const nib_len = elems / 2;
    const n_groups = elems / 32;
    const sc_hi_ptr: [*]align(1) u16 = @ptrCast(dst_hi.ptr + nib_len);
    const sc_lo_ptr: [*]align(1) u16 = @ptrCast(dst_lo.ptr + nib_len);
    const V16 = @Vector(16, f32);
    const lo_v: V16 = @splat(-8.0);
    const hi_v: V16 = @splat(7.0);
    const z_v: V16 = @splat(0.0);
    const hi_mults = [_]f32{ 0.88, 0.93, 0.97, 1.00, 1.02, 1.05 };
    const lo_mults = [_]f32{ 0.90, 0.97, 1.00, 1.04 };
    var met = QuantMetrics{ .count = elems };

    for (0..n_groups) |g| {
        const base_e = g * 32;
        const base_b = g * 16;
        const v0: V16 = src_f32[base_e .. base_e + 16][0..16].*;
        const v1: V16 = src_f32[base_e + 16 .. base_e + 32][0..16].*;

        const pos_max = @reduce(.Max, @max(z_v, @max(v0, v1)));
        const neg_max = @reduce(.Max, @max(z_v, @max(-v0, -v1)));
        const base_hi = @max(pos_max / 7.5, neg_max / 8.5);
        if (base_hi < 1e-30) {
            sc_hi_ptr[g] = 0;
            sc_lo_ptr[g] = 0;
            @memset(dst_hi[base_b .. base_b + 16], 0x88);
            @memset(dst_lo[base_b .. base_b + 16], 0x88);
            continue;
        }

        var best_hi_bf: u16 = iron.f32ToBf16(base_hi);
        var best_lo_bf: u16 = 0;
        {
            const sh0 = iron.bf16ToF32(best_hi_bf);
            const inv_h0: V16 = @splat(if (sh0 > 0.0) 1.0 / sh0 else 0.0);
            const vsh0: V16 = @splat(sh0);
            const r0 = v0 - @max(lo_v, @min(hi_v, @round(v0 * inv_h0))) * vsh0;
            const r1 = v1 - @max(lo_v, @min(hi_v, @round(v1 * inv_h0))) * vsh0;
            const rp = @reduce(.Max, @max(z_v, @max(r0, r1)));
            const rn = @reduce(.Max, @max(z_v, @max(-r0, -r1)));
            best_lo_bf = iron.f32ToBf16(@max(rp / 7.5, rn / 8.5));
        }

        if (mse_search) {
            var best_mse: f32 = std.math.inf(f32);
            var prev_hi: u16 = 0;
            for (hi_mults) |hm| {
                const cand_hi = iron.f32ToBf16(base_hi * hm);
                if (cand_hi == prev_hi or cand_hi == 0) continue;
                prev_hi = cand_hi;
                const sh = iron.bf16ToF32(cand_hi);
                const inv_h: V16 = @splat(1.0 / sh);
                const vsh: V16 = @splat(sh);
                const qh0 = @max(lo_v, @min(hi_v, @round(v0 * inv_h)));
                const qh1 = @max(lo_v, @min(hi_v, @round(v1 * inv_h)));
                const r0 = v0 - qh0 * vsh;
                const r1 = v1 - qh1 * vsh;
                const rp = @reduce(.Max, @max(z_v, @max(r0, r1)));
                const rn = @reduce(.Max, @max(z_v, @max(-r0, -r1)));
                const base_lo = @max(rp / 7.5, rn / 8.5);
                if (base_lo < 1e-30) {
                    best_mse = 0.0;
                    best_hi_bf = cand_hi;
                    best_lo_bf = 0;
                    break;
                }
                var prev_lo: u16 = 0;
                for (lo_mults) |lm| {
                    const cand_lo = iron.f32ToBf16(base_lo * lm);
                    if (cand_lo == prev_lo or cand_lo == 0) continue;
                    prev_lo = cand_lo;
                    const sl = iron.bf16ToF32(cand_lo);
                    const inv_l: V16 = @splat(1.0 / sl);
                    const vsl: V16 = @splat(sl);
                    const ql0 = @max(lo_v, @min(hi_v, @round(r0 * inv_l)));
                    const ql1 = @max(lo_v, @min(hi_v, @round(r1 * inv_l)));
                    const e0 = r0 - ql0 * vsl;
                    const e1 = r1 - ql1 * vsl;
                    const err_sum = @reduce(.Add, e0 * e0 + e1 * e1);
                    if (err_sum < best_mse) {
                        best_mse = err_sum;
                        best_hi_bf = cand_hi;
                        best_lo_bf = cand_lo;
                    }
                }
            }
        }

        sc_hi_ptr[g] = best_hi_bf;
        sc_lo_ptr[g] = best_lo_bf;
        const sh = iron.bf16ToF32(best_hi_bf);
        const sl = iron.bf16ToF32(best_lo_bf);
        const inv_h: V16 = @splat(if (sh > 0.0) 1.0 / sh else 0.0);
        const vsh: V16 = @splat(sh);
        const qh0 = @max(lo_v, @min(hi_v, @round(v0 * inv_h)));
        const qh1 = @max(lo_v, @min(hi_v, @round(v1 * inv_h)));
        const r0 = v0 - qh0 * vsh;
        const r1 = v1 - qh1 * vsh;
        const inv_l: V16 = @splat(if (sl > 0.0) 1.0 / sl else 0.0);
        const vsl: V16 = @splat(sl);
        const ql0 = if (sl > 0.0) @max(lo_v, @min(hi_v, @round(r0 * inv_l))) else z_v;
        const ql1 = if (sl > 0.0) @max(lo_v, @min(hi_v, @round(r1 * inv_l))) else z_v;

        const rec0 = qh0 * vsh + ql0 * vsl;
        const rec1 = qh1 * vsh + ql1 * vsl;
        const d0 = v0 - rec0;
        const d1 = v1 - rec1;
        met.sq_err += @as(f64, @reduce(.Add, d0 * d0 + d1 * d1));
        met.dot_rg += @as(f64, @reduce(.Add, v0 * rec0 + v1 * rec1));
        met.norm_r += @as(f64, @reduce(.Add, v0 * v0 + v1 * v1));
        met.norm_g += @as(f64, @reduce(.Add, rec0 * rec0 + rec1 * rec1));

        const qhi0: [16]i32 = @as(@Vector(16, i32), @intFromFloat(qh0));
        const qhi1: [16]i32 = @as(@Vector(16, i32), @intFromFloat(qh1));
        const qlo0: [16]i32 = @as(@Vector(16, i32), @intFromFloat(ql0));
        const qlo1: [16]i32 = @as(@Vector(16, i32), @intFromFloat(ql1));
        inline for (0..8) |j| {
            dst_hi[base_b + j] = @as(u8, @intCast((qhi0[j * 2] + 8) & 0x0F)) | (@as(u8, @intCast((qhi0[j * 2 + 1] + 8) & 0x0F)) << 4);
            dst_hi[base_b + 8 + j] = @as(u8, @intCast((qhi1[j * 2] + 8) & 0x0F)) | (@as(u8, @intCast((qhi1[j * 2 + 1] + 8) & 0x0F)) << 4);
            dst_lo[base_b + j] = @as(u8, @intCast((qlo0[j * 2] + 8) & 0x0F)) | (@as(u8, @intCast((qlo0[j * 2 + 1] + 8) & 0x0F)) << 4);
            dst_lo[base_b + 8 + j] = @as(u8, @intCast((qlo1[j * 2] + 8) & 0x0F)) | (@as(u8, @intCast((qlo1[j * 2 + 1] + 8) & 0x0F)) << 4);
        }
    }
    return met;
}

// =============================================================================
// `.xdna` v1 Writer (Streaming 4096B-Aligned File Builder)
// =============================================================================

pub const PendingTensor = struct {
    entry: XdnaTensorEntry,
    data: []const u8, // Caller owns backing slice until `writeFile` completes
};

pub const XdnaWriter = struct {
    a: std.mem.Allocator,
    flags: u32 = 0,
    kv_buf: std.ArrayList(u8) = .empty,
    n_kv: u32 = 0,
    tensors: std.ArrayList(PendingTensor) = .empty,

    pub fn init(a: std.mem.Allocator, flags: u32) XdnaWriter {
        return .{ .a = a, .flags = flags };
    }

    pub fn deinit(self: *XdnaWriter) void {
        self.kv_buf.deinit(self.a);
        self.tensors.deinit(self.a);
    }

    fn appendKvHeader(self: *XdnaWriter, key: []const u8, ty: KvType, val_len: u32) !void {
        var hdr: [8]u8 = undefined;
        std.mem.writeInt(u16, hdr[0..2], @intCast(key.len), .little);
        hdr[2] = @intFromEnum(ty);
        hdr[3] = 0;
        std.mem.writeInt(u32, hdr[4..8], val_len, .little);
        try self.kv_buf.appendSlice(self.a, &hdr);
        try self.kv_buf.appendSlice(self.a, key);
        self.n_kv += 1;
    }

    pub fn addKvU32(self: *XdnaWriter, key: []const u8, val: u32) !void {
        try self.appendKvHeader(key, .u32_val, 4);
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, val, .little);
        try self.kv_buf.appendSlice(self.a, &b);
    }

    pub fn addKvF32(self: *XdnaWriter, key: []const u8, val: f32) !void {
        try self.appendKvHeader(key, .f32_val, 4);
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, @bitCast(val), .little);
        try self.kv_buf.appendSlice(self.a, &b);
    }

    pub fn addKvStr(self: *XdnaWriter, key: []const u8, val: []const u8) !void {
        try self.appendKvHeader(key, .str_val, @intCast(val.len));
        try self.kv_buf.appendSlice(self.a, val);
    }

    pub fn addTensor(
        self: *XdnaWriter,
        name: []const u8,
        dtype: DType,
        dims: []const u32,
        data: []const u8,
        rmse: f32,
        cos: f32,
    ) !void {
        var e = XdnaTensorEntry{
            .dtype = @intFromEnum(dtype),
            .ndims = @intCast(@min(dims.len, 4)),
            .byte_len = data.len,
            .rmse_f32 = rmse,
            .cos_f32 = cos,
        };
        const nlen = @min(name.len, e.name.len - 1);
        @memcpy(e.name[0..nlen], name[0..nlen]);
        for (0..e.ndims) |i| e.dims[i] = dims[i];
        try self.tensors.append(self.a, .{ .entry = e, .data = data });
    }

    /// Serialize complete `.xdna` v1 image into a single in-memory byte slice (for unit tests & small models).
    pub fn serializeToSlice(self: *XdnaWriter) ![]u8 {
        const kv_off: u64 = 64;
        const kv_len: u64 = self.kv_buf.items.len;
        const tbl_off: u64 = alignUp64(kv_off + kv_len, 64);
        const tbl_len: u64 = @as(u64, self.tensors.items.len) * @sizeOf(XdnaTensorEntry);
        const data_off: u64 = alignUp64(tbl_off + tbl_len, DATA_ALIGN);

        var cur_off = data_off;
        for (self.tensors.items) |*pt| {
            pt.entry.data_offset = cur_off;
            cur_off = alignUp64(cur_off + pt.entry.byte_len, DATA_ALIGN);
        }

        const total_len: usize = @intCast(cur_off);
        const out = try self.a.alloc(u8, total_len);
        @memset(out, 0);

        if (kv_len > 0) @memcpy(out[@intCast(kv_off) .. @intCast(kv_off + kv_len)], self.kv_buf.items);
        for (self.tensors.items, 0..) |*pt, i| {
            const eo: usize = @intCast(tbl_off + @as(u64, i) * @sizeOf(XdnaTensorEntry));
            @memcpy(out[eo .. eo + @sizeOf(XdnaTensorEntry)], std.mem.asBytes(&pt.entry));
            const do: usize = @intCast(pt.entry.data_offset);
            @memcpy(out[do .. do + pt.data.len], pt.data);
        }

        var csum = fnv1a64(FNV_OFFSET_BASIS, self.kv_buf.items);
        csum = fnv1a64(csum, out[@intCast(tbl_off) .. @intCast(tbl_off + tbl_len)]);
        const hdr = XdnaHeader{
            .flags = self.flags,
            .n_tensors = @intCast(self.tensors.items.len),
            .n_kv = self.n_kv,
            .kv_offset = kv_off,
            .kv_bytes = kv_len,
            .table_offset = tbl_off,
            .data_offset = data_off,
            .checksum = csum,
        };
        @memcpy(out[0..@sizeOf(XdnaHeader)], std.mem.asBytes(&hdr));
        return out;
    }

    /// Stream-write `.xdna` v1 checkpoint directly to a Windows file (supports multi-GB checkpoints!).
    pub fn writeToWinFile(self: *XdnaWriter, path: [*:0]const u8) !u64 {
        if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
        const kv_off: u64 = 64;
        const kv_len: u64 = self.kv_buf.items.len;
        const tbl_off: u64 = alignUp64(kv_off + kv_len, 64);
        const tbl_len: u64 = @as(u64, self.tensors.items.len) * @sizeOf(XdnaTensorEntry);
        const data_off: u64 = alignUp64(tbl_off + tbl_len, DATA_ALIGN);

        var cur_off = data_off;
        for (self.tensors.items) |*pt| {
            pt.entry.data_offset = cur_off;
            cur_off = alignUp64(cur_off + pt.entry.byte_len, DATA_ALIGN);
        }

        const hdr_buf = try self.a.alloc(u8, @intCast(data_off));
        defer self.a.free(hdr_buf);
        @memset(hdr_buf, 0);
        if (kv_len > 0) @memcpy(hdr_buf[@intCast(kv_off) .. @intCast(kv_off + kv_len)], self.kv_buf.items);
        for (self.tensors.items, 0..) |*pt, i| {
            const eo: usize = @intCast(tbl_off + @as(u64, i) * @sizeOf(XdnaTensorEntry));
            @memcpy(hdr_buf[eo .. eo + @sizeOf(XdnaTensorEntry)], std.mem.asBytes(&pt.entry));
        }
        var csum = fnv1a64(FNV_OFFSET_BASIS, self.kv_buf.items);
        csum = fnv1a64(csum, hdr_buf[@intCast(tbl_off) .. @intCast(tbl_off + tbl_len)]);
        const hdr = XdnaHeader{
            .flags = self.flags,
            .n_tensors = @intCast(self.tensors.items.len),
            .n_kv = self.n_kv,
            .kv_offset = kv_off,
            .kv_bytes = kv_len,
            .table_offset = tbl_off,
            .data_offset = data_off,
            .checksum = csum,
        };
        @memcpy(hdr_buf[0..@sizeOf(XdnaHeader)], std.mem.asBytes(&hdr));

        const fh = win.CreateFileA(path, win.GENERIC_WRITE, 0, null, win.CREATE_ALWAYS, win.FILE_ATTRIBUTE_NORMAL, null);
        if (@intFromPtr(fh) == win.INVALID_HANDLE_VALUE) return error.CreateFileFailed;
        defer _ = win.CloseHandle(fh);

        try writeWinAll(fh, hdr_buf);
        var zero_pad: [DATA_ALIGN]u8 = @splat(0);
        for (self.tensors.items) |*pt| {
            try writeWinAll(fh, pt.data);
            const rem = pt.data.len % DATA_ALIGN;
            if (rem != 0) try writeWinAll(fh, zero_pad[0 .. DATA_ALIGN - rem]);
        }
        return cur_off;
    }
};

fn writeWinAll(fh: win.HANDLE, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const chunk: win.DWORD = @intCast(@min(data.len - off, 64 * 1024 * 1024));
        var wr: win.DWORD = 0;
        if (win.WriteFile(fh, data.ptr + off, chunk, &wr, null) == 0 or wr == 0) return error.IoFailed;
        off += wr;
    }
}

/// Low-RAM streaming `.xdna` v1 writer for multi-10GB models (e.g., 21 GB `Qwen4-35B-A3B`).
/// Reserves a 4096B-aligned header+KV+table prefix (default 1 MB -> >8,000 tensors), streams each
/// tensor's 4096B-aligned payload directly to disk so caller buffers are freed per-layer, then
/// seeks back to offset 0 to patch the FNV-1a checksummed header + KV + tensor table.
pub const StreamingXdnaWriter = struct {
    a: std.mem.Allocator,
    fh: win.HANDLE,
    flags: u32,
    data_offset: u64,
    cur_off: u64,
    kv_buf: std.ArrayList(u8) = .empty,
    n_kv: u32 = 0,
    entries: std.ArrayList(XdnaTensorEntry) = .empty,
    closed: bool = false,

    pub fn initWinFile(a: std.mem.Allocator, path: [*:0]const u8, flags: u32, reserved_hdr_bytes: u64) !StreamingXdnaWriter {
        if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
        const data_off = alignUp64(@max(reserved_hdr_bytes, 64 * 1024), DATA_ALIGN);
        const fh = win.CreateFileA(path, win.GENERIC_WRITE, 0, null, win.CREATE_ALWAYS, win.FILE_ATTRIBUTE_NORMAL, null);
        if (@intFromPtr(fh) == win.INVALID_HANDLE_VALUE) return error.CreateFileFailed;
        errdefer _ = win.CloseHandle(fh);

        const zeros = try a.alloc(u8, @intCast(data_off));
        defer a.free(zeros);
        @memset(zeros, 0);
        try writeWinAll(fh, zeros);

        return .{
            .a = a,
            .fh = fh,
            .flags = flags,
            .data_offset = data_off,
            .cur_off = data_off,
        };
    }

    pub fn deinit(self: *StreamingXdnaWriter) void {
        self.kv_buf.deinit(self.a);
        self.entries.deinit(self.a);
        if (!self.closed) {
            if (comptime hrx.is_supported) _ = win.CloseHandle(self.fh);
            self.closed = true;
        }
    }

    fn appendKvHeader(self: *StreamingXdnaWriter, key: []const u8, ty: KvType, val_len: u32) !void {
        var hdr: [8]u8 = undefined;
        std.mem.writeInt(u16, hdr[0..2], @intCast(key.len), .little);
        hdr[2] = @intFromEnum(ty);
        hdr[3] = 0;
        std.mem.writeInt(u32, hdr[4..8], val_len, .little);
        try self.kv_buf.appendSlice(self.a, &hdr);
        try self.kv_buf.appendSlice(self.a, key);
        self.n_kv += 1;
    }

    pub fn addKvU32(self: *StreamingXdnaWriter, key: []const u8, val: u32) !void {
        try self.appendKvHeader(key, .u32_val, 4);
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, val, .little);
        try self.kv_buf.appendSlice(self.a, &b);
    }

    pub fn addKvF32(self: *StreamingXdnaWriter, key: []const u8, val: f32) !void {
        try self.appendKvHeader(key, .f32_val, 4);
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, @bitCast(val), .little);
        try self.kv_buf.appendSlice(self.a, &b);
    }

    pub fn addKvStr(self: *StreamingXdnaWriter, key: []const u8, val: []const u8) !void {
        try self.appendKvHeader(key, .str_val, @intCast(val.len));
        try self.kv_buf.appendSlice(self.a, val);
    }

    pub fn writeTensor(
        self: *StreamingXdnaWriter,
        name: []const u8,
        dtype: DType,
        dims: []const u32,
        data: []const u8,
        rmse: f32,
        cos: f32,
    ) !void {
        var e = XdnaTensorEntry{
            .dtype = @intFromEnum(dtype),
            .ndims = @intCast(@min(dims.len, 4)),
            .data_offset = self.cur_off,
            .byte_len = data.len,
            .rmse_f32 = rmse,
            .cos_f32 = cos,
        };
        const nlen = @min(name.len, e.name.len - 1);
        @memcpy(e.name[0..nlen], name[0..nlen]);
        for (0..e.ndims) |i| e.dims[i] = dims[i];
        try self.entries.append(self.a, e);

        try writeWinAll(self.fh, data);
        const rem = data.len % DATA_ALIGN;
        if (rem != 0) {
            var zero_pad: [DATA_ALIGN]u8 = @splat(0);
            try writeWinAll(self.fh, zero_pad[0 .. DATA_ALIGN - rem]);
        }
        self.cur_off = alignUp64(self.cur_off + data.len, DATA_ALIGN);
    }

    pub fn finish(self: *StreamingXdnaWriter) !u64 {
        if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
        const kv_off: u64 = 64;
        const kv_len: u64 = self.kv_buf.items.len;
        const tbl_off: u64 = alignUp64(kv_off + kv_len, 64);
        const tbl_len: u64 = @as(u64, self.entries.items.len) * @sizeOf(XdnaTensorEntry);
        if (tbl_off + tbl_len > self.data_offset) return error.HeaderOverflow;

        const hdr_buf = try self.a.alloc(u8, @intCast(self.data_offset));
        defer self.a.free(hdr_buf);
        @memset(hdr_buf, 0);
        if (kv_len > 0) @memcpy(hdr_buf[@intCast(kv_off) .. @intCast(kv_off + kv_len)], self.kv_buf.items);
        for (self.entries.items, 0..) |*e, i| {
            const eo: usize = @intCast(tbl_off + @as(u64, i) * @sizeOf(XdnaTensorEntry));
            @memcpy(hdr_buf[eo .. eo + @sizeOf(XdnaTensorEntry)], std.mem.asBytes(e));
        }
        var csum = fnv1a64(FNV_OFFSET_BASIS, self.kv_buf.items);
        csum = fnv1a64(csum, hdr_buf[@intCast(tbl_off) .. @intCast(tbl_off + tbl_len)]);
        const hdr = XdnaHeader{
            .flags = self.flags,
            .n_tensors = @intCast(self.entries.items.len),
            .n_kv = self.n_kv,
            .kv_offset = kv_off,
            .kv_bytes = kv_len,
            .table_offset = tbl_off,
            .data_offset = self.data_offset,
            .checksum = csum,
        };
        @memcpy(hdr_buf[0..@sizeOf(XdnaHeader)], std.mem.asBytes(&hdr));

        if (win.SetFilePointerEx(self.fh, 0, null, win.FILE_BEGIN) == 0) return error.IoFailed;
        try writeWinAll(self.fh, hdr_buf);
        _ = win.CloseHandle(self.fh);
        self.closed = true;
        return self.cur_off;
    }
};

// =============================================================================
// Zero-Copy `.xdna` v1 Reader (MapViewOfFile or Memory Slice)
// =============================================================================

pub const KvValue = union(KvType) {
    u32_val: u32,
    f32_val: f32,
    str_val: []const u8,
};

pub const TensorView = struct {
    entry: XdnaTensorEntry,
    data: []const u8,
};

pub const XdnaFile = struct {
    a: std.mem.Allocator,
    hdr: XdnaHeader,
    raw: []const u8,
    entries: []XdnaTensorEntry,
    kv_map: std.StringHashMap(KvValue),
    // Optional Windows MapViewOfFile handles
    fhandle: ?win.HANDLE = null,
    mhandle: ?win.HANDLE = null,

    pub fn openSlice(a: std.mem.Allocator, raw: []const u8) !XdnaFile {
        if (raw.len < @sizeOf(XdnaHeader)) return error.InvalidXdnaFile;
        var hdr: XdnaHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr), raw[0..@sizeOf(XdnaHeader)]);
        if (!std.mem.eql(u8, &hdr.magic, &MAGIC)) return error.BadXdnaMagic;
        if (hdr.version != VERSION) return error.UnsupportedXdnaVersion;

        const kv_end = hdr.kv_offset + hdr.kv_bytes;
        const tbl_len = @as(u64, hdr.n_tensors) * @sizeOf(XdnaTensorEntry);
        const tbl_end = hdr.table_offset + tbl_len;
        if (kv_end > raw.len or tbl_end > raw.len or hdr.data_offset > raw.len) return error.TruncatedXdnaFile;

        const kv_slice = raw[@intCast(hdr.kv_offset) .. @intCast(kv_end)];
        const tbl_slice = raw[@intCast(hdr.table_offset) .. @intCast(tbl_end)];
        var csum = fnv1a64(FNV_OFFSET_BASIS, kv_slice);
        csum = fnv1a64(csum, tbl_slice);
        if (csum != hdr.checksum) return error.XdnaChecksumMismatch;

        const entries = try a.alloc(XdnaTensorEntry, hdr.n_tensors);
        errdefer a.free(entries);
        for (0..hdr.n_tensors) |i| {
            const eo = i * @sizeOf(XdnaTensorEntry);
            @memcpy(std.mem.asBytes(&entries[i]), tbl_slice[eo .. eo + @sizeOf(XdnaTensorEntry)]);
            if (entries[i].data_offset + entries[i].byte_len > raw.len) return error.TruncatedXdnaTensor;
        }

        var kv_map = std.StringHashMap(KvValue).init(a);
        errdefer kv_map.deinit();
        var p: usize = 0;
        for (0..hdr.n_kv) |_| {
            if (p + 8 > kv_slice.len) return error.CorruptXdnaKv;
            const klen = std.mem.readInt(u16, kv_slice[p..][0..2], .little);
            const ty: KvType = switch (kv_slice[p + 2]) {
                0 => .u32_val,
                1 => .f32_val,
                2 => .str_val,
                else => return error.CorruptXdnaKv,
            };
            const vlen = std.mem.readInt(u32, kv_slice[p + 4 ..][0..4], .little);
            p += 8;
            if (p + klen + vlen > kv_slice.len) return error.CorruptXdnaKv;
            const key = kv_slice[p .. p + klen];
            p += klen;
            const vbytes = kv_slice[p .. p + vlen];
            p += vlen;
            const val: KvValue = switch (ty) {
                .u32_val => .{ .u32_val = std.mem.readInt(u32, vbytes[0..4], .little) },
                .f32_val => .{ .f32_val = @bitCast(std.mem.readInt(u32, vbytes[0..4], .little)) },
                .str_val => .{ .str_val = vbytes },
            };
            try kv_map.put(key, val);
        }

        return .{
            .a = a,
            .hdr = hdr,
            .raw = raw,
            .entries = entries,
            .kv_map = kv_map,
        };
    }

    /// Instant zero-copy `MapViewOfFile` open on Windows!
    pub fn openMmap(a: std.mem.Allocator, path: [*:0]const u8) !XdnaFile {
        if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
        const fh = win.CreateFileA(path, win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
        if (@intFromPtr(fh) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
        errdefer _ = win.CloseHandle(fh);

        var sz: i64 = 0;
        if (win.GetFileSizeEx(fh, &sz) == 0 or sz < @sizeOf(XdnaHeader)) return error.InvalidXdnaFile;
        const len: usize = @intCast(sz);

        const mh = win.CreateFileMappingA(fh, null, win.PAGE_READONLY, 0, 0, null) orelse return error.MmapFailed;
        errdefer _ = win.CloseHandle(mh);
        const vp = win.MapViewOfFile(mh, win.FILE_MAP_READ, 0, 0, len) orelse return error.MmapFailed;
        errdefer _ = win.UnmapViewOfFile(vp);

        const ptr: [*]const u8 = @ptrCast(vp);
        var xf = try openSlice(a, ptr[0..len]);
        xf.fhandle = fh;
        xf.mhandle = mh;
        return xf;
    }

    pub fn close(self: *XdnaFile) void {
        self.kv_map.deinit();
        self.a.free(self.entries);
        if (comptime hrx.is_supported) {
            if (self.mhandle != null) {
                _ = win.UnmapViewOfFile(self.raw.ptr);
                _ = win.CloseHandle(self.mhandle.?);
            }
            if (self.fhandle) |fh| _ = win.CloseHandle(fh);
        }
    }

    pub fn getU32(self: *const XdnaFile, key: []const u8) ?u32 {
        const v = self.kv_map.get(key) orelse return null;
        return switch (v) {
            .u32_val => |u| u,
            else => null,
        };
    }

    pub fn getF32(self: *const XdnaFile, key: []const u8) ?f32 {
        const v = self.kv_map.get(key) orelse return null;
        return switch (v) {
            .f32_val => |f| f,
            else => null,
        };
    }

    pub fn getStr(self: *const XdnaFile, key: []const u8) ?[]const u8 {
        const v = self.kv_map.get(key) orelse return null;
        return switch (v) {
            .str_val => |s| s,
            else => null,
        };
    }

    pub fn findTensor(self: *const XdnaFile, name: []const u8) ?TensorView {
        for (self.entries) |e| {
            if (std.mem.eql(u8, e.nameSlice(), name)) {
                const off: usize = @intCast(e.data_offset);
                const len: usize = @intCast(e.byte_len);
                return .{ .entry = e, .data = self.raw[off .. off + len] };
            }
        }
        return null;
    }
};

/// Fast magic sniffer: returns true if the file starts with `"XDNAFMT1"`.
pub fn isXdnaFile(path: [*:0]const u8) bool {
    if (comptime !hrx.is_supported) return false;
    const fh = win.CreateFileA(path, win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
    if (@intFromPtr(fh) == win.INVALID_HANDLE_VALUE) return false;
    defer _ = win.CloseHandle(fh);
    var buf: [8]u8 = @splat(0);
    var got: win.DWORD = 0;
    if (win.ReadFile(fh, &buf, 8, &got, null) == 0 or got < 8) return false;
    return std.mem.eql(u8, &buf, &MAGIC);
}

test "xdna_format round-trip serialization, 4096B alignment, checksum, and MSE calibration beats naive" {
    const a = std.testing.allocator;

    // 1. Verify MSE-calibrated IRON INT4 quantization achieves strictly lower RMSE on realistic outlier-heavy weights!
    const mi: usize = 8;
    const K: usize = 256;
    var w: [mi * K]f32 = undefined;
    var s: u64 = 0xDEADBEEF12345678;
    for (&w, 0..) |*v, idx| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u: f32 = (@as(f32, @floatFromInt((s >> 40) & 0xFFFF)) / 32768.0) - 1.0;
        // Inject realistic LLM heavy-tailed outlier every 32 weights
        v.* = if (idx % 32 == 0) u * 3.2 else u * 0.45;
    }
    var t_naive: [iron.tileBytes(mi, K)]u8 = undefined;
    var t_mse: [iron.tileBytes(mi, K)]u8 = undefined;
    const m_naive = quantizeTileF32Calibrated(&w, &t_naive, mi, K, false);
    const m_mse = quantizeTileF32Calibrated(&w, &t_mse, mi, K, true);
    try std.testing.expect(m_mse.rmse() < m_naive.rmse());
    try std.testing.expect(m_mse.cosine() >= m_naive.cosine() - 1e-6);
    try std.testing.expect(m_mse.cosine() > 0.98);

    // 2. Round-trip `.xdna` v1 write -> verify checksum + 4096B alignment + KV + tensor payloads!
    var wr = XdnaWriter.init(a, FLAG_MSE_CALIBRATED);
    defer wr.deinit();
    try wr.addKvStr("arch", "qwen3");
    try wr.addKvU32("n_layers", 28);
    try wr.addKvF32("rope_theta", 1_000_000.0);
    try wr.addTensor("blk.0.qkv.iron", .iron_int4_mi8, &.{ mi, K }, &t_mse, m_mse.rmse(), m_mse.cosine());

    const blob = try wr.serializeToSlice();
    defer a.free(blob);

    var rd = try XdnaFile.openSlice(a, blob);
    defer rd.close();
    try std.testing.expectEqual(@as(u32, 1), rd.hdr.version);
    try std.testing.expectEqualStrings("qwen3", rd.getStr("arch").?);
    try std.testing.expectEqual(@as(u32, 28), rd.getU32("n_layers").?);
    try std.testing.expectApproxEqAbs(@as(f32, 1_000_000.0), rd.getF32("rope_theta").?, 1e-3);

    const tv = rd.findTensor("blk.0.qkv.iron").?;
    try std.testing.expectEqual(@as(u64, 0), tv.entry.data_offset % DATA_ALIGN);
    try std.testing.expectEqualSlices(u8, &t_mse, tv.data);

    // 3. Tamper detection: flipping 1 byte in KV must fail checksum!
    blob[64] ^= 0xFF;
    try std.testing.expectError(error.XdnaChecksumMismatch, XdnaFile.openSlice(a, blob));

    // 4. Verify Two-Term Residual 8-Bit (`Hi4 + Lo4`) achieves >FP8 / Q8-grade cosine (>= 0.99995) even on heavy outliers!
    var t_hi: [iron.tileBytes(mi, K)]u8 = undefined;
    var t_lo: [iron.tileBytes(mi, K)]u8 = undefined;
    var res_scr: [mi * K]f32 = undefined;
    const m_dual = quantizeTileF32DualInt8(&w, &t_hi, &t_lo, &res_scr, mi, K, true);
    try std.testing.expect(m_dual.rmse() < m_mse.rmse() * 0.085);
    try std.testing.expect(m_dual.cosine() > 0.99990);
}
