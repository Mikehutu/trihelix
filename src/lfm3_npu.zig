//! `lfm3_npu` — End-to-End `LiquidAI/LFM3-1.7B` + `LiquidAI/LFM3-1.7B-DFlash2` Runtime
//! on AMD XDNA 2 (AIE2P) NPU + 16-Core Zen 5 AVX-512 VNNI (`0%` GPU).
//!
//! Architecture (`Lfm3ForCausalLM`: 24L `ccfcsfcscsfcsfcsfcsfcsfc`, H=2048, FF=7680, 16Q/4KV, V=128000):
//!   - 13 ShortConv (`L=7`, zero bias) + 6 Full Attention (NeoX partial=0.5 @ 1e6) + 5 Sliding Attention (w=256, NeoX @ 1e4).
//!   - Exact Sandwich RMSNorm + Per-Head Sigmoid Output Gate (`gate_proj`).
//!   - Reuses existing Single-PDI `universal_int4_b16.xclbin` & `universal_int4_b4.xclbin` kernels:
//!       * `proj_6144x2048` (`qkv.d8`, `ffn_gu1.iron`, `conv_in.iron`)
//!       * `proj_4096x2048` (`conv_out.d8`, `o.d8`)
//!       * `moe_gate_up_and_full_qgkv` (`ffn_gu0.iron`, `9216x2048`)
//!       * `gdn_qkvz` (`conv_in.d8`, DFlash2 `ffn_gu.iron`, `12288x2048`)
//!   - Zero-padding `WHT-128 Planar Q4_BF16` `w2` (`2048x7680`, single-read batched B<=16 on Zen 5 AVX-512).
//!   - `Lfm3DFlash2` (`5L`, `H=2048`, `FF=6144`, `B=16`, interleaved RoPE @ 1e6, non-causal block attn, 2-tap grouped conv,
//!     `dvocab=49152` batched LM head, `256`-rank trilinear candidate selector, `N=15`-node tree + bit-exact tree verify).

const std = @import("std");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const xfmt = @import("xdna_format.zig");
const tok_mod = @import("tokenizer.zig");
const q4 = @import("qwen4_ops.zig");
const kv_cache = @import("kv_cache.zig");
const c3 = @import("cascade3_npu.zig");
const sampling = @import("sampling.zig");
const vk_gpu = @import("vk_gpu.zig");
const win = hrx.win;

pub const HIDDEN: usize = 2048;
pub const FFN_DIM: usize = 7680;
pub const N_LAYERS: usize = 24;
pub const N_CONV: usize = 13;
pub const N_ATTN: usize = 11;
pub const N_HEADS: usize = 16;
pub const N_KV: usize = 4;
pub const HEAD_DIM: usize = 128;
pub const N_GQA: usize = N_HEADS / N_KV;
pub const Q_DIM: usize = N_HEADS * HEAD_DIM;
pub const KV_DIM: usize = N_KV * HEAD_DIM;
pub const QKV_DIM: usize = Q_DIM + 2 * KV_DIM;
pub const CONV_W: usize = 7;
pub const CONV_STATE_LEN: usize = CONV_W - 1; // 6
pub const SLIDING_WIN: usize = 256;

// DFlash2 Drafter constants
pub const DF_LAYERS: usize = 5;
pub const DF_FFN: usize = 6144;
pub const DF_B: usize = 16;
pub const DF_N: usize = 15;
pub const DF_GROUP: usize = 16;
pub const DF_GROUPS: usize = HIDDEN / DF_GROUP; // 128
pub const DF_COEF: usize = 4 * DF_GROUPS; // 512
pub const DF_WIN: usize = 2048;
pub const DF_RING: usize = DF_WIN + 64; // 2112
pub const DF_MASK_ID: u32 = 124893;
pub const SEL_RANK: usize = 256;
pub const SEL_TOPK: usize = 16;

const V8 = @Vector(8, f32);
const V16 = @Vector(16, f32);

const MAX_B4: usize = 4;
const B4_SLOT_I32: usize = 8208;
const C4_SLOT_BF16: usize = 128;

const B16_SLOT_I32: usize = 9232;
const B16_SLOT_BYTES: usize = B16_SLOT_I32 * 4;
const C16_SLOT_BF16: usize = 128;

pub const DEFAULT_PATTERN = "ccfcsfcscsfcsfcsfcsfcsfc";

pub const LayerKind = enum { conv, full_attn, sliding_attn };

fn writeStdout(s: []const u8) void {
    if (comptime hrx.is_supported) {
        if (win.GetStdHandle(win.STD_OUTPUT_HANDLE)) |h| {
            var w: win.DWORD = 0;
            _ = win.WriteFile(h, s.ptr, @intCast(s.len), &w, null);
        }
    }
}

fn printf(comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    writeStdout(s);
}

fn nowUs(freq: i64) f64 {
    var t: i64 = 0;
    if (comptime hrx.is_supported) _ = win.QueryPerformanceCounter(&t);
    return @as(f64, @floatFromInt(t)) * 1_000_000.0 / @as(f64, @floatFromInt(freq));
}

fn readEnvUsize(name: [*:0]const u8, default: usize) usize {
    var buf: [64]u8 = undefined;
    const s = hrx.getEnvCompat(name, &buf) orelse return default;
    return std.fmt.parseInt(usize, s, 10) catch default;
}

fn readFileAll(a: std.mem.Allocator, path: [*:0]const u8) ![]u8 {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
    const h = win.CreateFileA(path, win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
    if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
    defer _ = win.CloseHandle(h);
    var sz: i64 = 0;
    if (win.GetFileSizeEx(h, &sz) == 0 or sz <= 0) return error.EmptyFile;
    const len: usize = @intCast(sz);
    const buf = try a.alloc(u8, len);
    var off: usize = 0;
    while (off < len) {
        const chunk: win.DWORD = @intCast(@min(len - off, 64 * 1024 * 1024));
        var got: win.DWORD = 0;
        if (win.ReadFile(h, buf.ptr + off, chunk, &got, null) == 0 or got == 0) return error.IoFailed;
        off += got;
    }
    return buf;
}

// =============================================================================
// SIMD & Packing Primitives
// =============================================================================

pub fn initNeoxPartialInvFreq(inv_freqs: *[HEAD_DIM / 2]f32, theta: f32, partial: f32) void {
    const half = HEAD_DIM / 2;
    const active = @min(half, (@as(usize, @intFromFloat(@round(partial * @as(f32, @floatFromInt(HEAD_DIM)))))) / 2);
    for (0..active) |i| {
        const exp_arg = -2.0 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(HEAD_DIM));
        inv_freqs[i] = std.math.pow(f32, theta, exp_arg);
    }
    for (active..half) |i| inv_freqs[i] = 0.0;
}

pub fn applyRopeNeoxPartial(vec: []f32, n_heads: usize, pos: usize, inv_freqs: *const [HEAD_DIM / 2]f32, active_pairs: usize) void {
    const half = HEAD_DIM / 2;
    const fpos: f32 = @floatFromInt(pos);
    var cos_t: [half]f32 = undefined;
    var sin_t: [half]f32 = undefined;
    for (0..active_pairs) |i| {
        const ang = fpos * inv_freqs[i];
        cos_t[i] = @cos(ang);
        sin_t[i] = @sin(ang);
    }
    for (0..n_heads) |h| {
        const base = h * HEAD_DIM;
        for (0..active_pairs) |i| {
            const x0 = vec[base + i];
            const x1 = vec[base + i + half];
            vec[base + i] = x0 * cos_t[i] - x1 * sin_t[i];
            vec[base + i + half] = x1 * cos_t[i] + x0 * sin_t[i];
        }
    }
}

pub fn applyRopeInterleaved(vec: []f32, n_heads: usize, pos: usize, inv_freqs: *const [HEAD_DIM / 2]f32) void {
    const half = HEAD_DIM / 2;
    const fpos: f32 = @floatFromInt(pos);
    var cos_t: [half]f32 = undefined;
    var sin_t: [half]f32 = undefined;
    for (0..half) |i| {
        const ang = fpos * inv_freqs[i];
        cos_t[i] = @cos(ang);
        sin_t[i] = @sin(ang);
    }
    for (0..n_heads) |h| {
        const base = h * HEAD_DIM;
        for (0..half) |i| {
            const x0 = vec[base + 2 * i];
            const x1 = vec[base + 2 * i + 1];
            vec[base + 2 * i] = x0 * cos_t[i] - x1 * sin_t[i];
            vec[base + 2 * i + 1] = x1 * cos_t[i] + x0 * sin_t[i];
        }
    }
}

fn allocCopyBuf(ctx: *const hrx.Context, raw: []const u8) !hrx.Buffer {
    var bo = try ctx.allocBuffer(raw.len);
    errdefer bo.deinit();
    @memcpy(bo.bytes(), raw);
    try bo.flush();
    return bo;
}

fn fillUnivB4(buf_b: *hrx.Buffer, K: usize, mi: usize, M: usize, batch: usize, xs_flat: []const f32, x_stride: usize) void {
    const b_i32: [*]i32 = @ptrCast(@alignCast(buf_b.ptr));
    b_i32[0] = @intCast(K);
    b_i32[1] = @intCast(mi);
    b_i32[2] = @intCast((M / 32) / mi);
    b_i32[3] = @intCast(batch);
    const x_u16: [*]u16 = @ptrCast(@alignCast(b_i32 + 16));
    const U16V = @Vector(16, u32);
    const c7fff: U16V = @splat(0x7FFF);
    const one: U16V = @splat(1);
    const sh16: @Vector(16, u5) = @splat(16);
    for (0..batch) |t| {
        const src = xs_flat[t * x_stride .. t * x_stride + K];
        var k: usize = 0;
        while (k + 16 <= K) : (k += 16) {
            const bits: U16V = @bitCast(@as(V16, src[k..][0..16].*));
            const round = bits +% c7fff +% ((bits >> sh16) & one);
            const bf: @Vector(16, u16) = @truncate(round >> sh16);
            x_u16[t * K + k ..][0..16].* = bf;
        }
    }
}

fn unpackUnivC4(buf_c: *const hrx.Buffer, M: usize, mi: usize, batch: usize, out_stride: usize, out_flat: []f32) void {
    const y_u16: [*]const u16 = @ptrCast(@alignCast(buf_c.ptr));
    const n_chunks = M / mi;
    const sh16: @Vector(8, u5) = @splat(16);
    for (0..batch) |t| {
        const dst = out_flat[t * out_stride .. t * out_stride + M];
        const t_off = t * 32;
        if (mi == 8) {
            for (0..n_chunks) |ch| {
                const base_c = ch * C4_SLOT_BF16 + t_off;
                const u8v: @Vector(8, u16) = y_u16[base_c..][0..8].*;
                const f8v: V8 = @bitCast(@as(@Vector(8, u32), u8v) << sh16);
                dst[ch * 8 ..][0..8].* = f8v;
            }
        } else {
            for (0..n_chunks) |ch| {
                const base_c = ch * C4_SLOT_BF16 + t_off;
                const base_o = ch * mi;
                for (0..mi) |r| dst[base_o + r] = iron.bf16ToF32(y_u16[base_c + r]);
            }
        }
    }
}

fn fillUnivB16Slot(dst_ptr: [*]u8, M: usize, xs_flat: []const f32, x_stride: usize, n_valid_in: usize) void {
    var pkt: [B16_SLOT_I32]i32 align(64) = undefined;
    pkt[0] = @intCast(HIDDEN);
    pkt[1] = 8;
    pkt[2] = @intCast((M / 32) / 8);
    pkt[3] = 16;
    for (4..16) |i| pkt[i] = 0;

    const b_i8: [*]i8 = @ptrCast(&pkt[16]);
    const b_sc: [*]u16 = @ptrCast(@alignCast(&pkt[16 + 8192]));
    const b_bb: [*]i16 = @ptrCast(@alignCast(&pkt[16 + 8192 + 512]));
    const n_groups: usize = HIDDEN / 32;
    const n_valid: usize = @min(16, n_valid_in);
    const abs_lim: V16 = @splat(127.0);
    const neg_lim: V16 = @splat(-127.0);

    for (0..n_groups) |g| {
        const k0 = g * 32;
        for (0..n_valid) |t| {
            const s = xs_flat[t * x_stride + k0 ..][0..32];
            const v0: V16 = s[0..16].*;
            const v1: V16 = s[16..32].*;
            const amax = @reduce(.Max, @max(@abs(v0), @abs(v1)));
            const sc: f32 = amax / 127.0;
            const inv: f32 = if (amax > 1e-30) 127.0 / amax else 0.0;
            b_sc[g * 16 + t] = iron.f32ToBf16(sc);

            const vinv: V16 = @splat(inv);
            const q0: [16]i32 = @as(@Vector(16, i32), @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v0 * vinv)))));
            const q1: [16]i32 = @as(@Vector(16, i32), @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v1 * vinv)))));
            const th = t >> 3;
            const tl = t & 7;
            var sum_q: i32 = 0;
            const base0 = ((g * 2 + 0) * 2 + th) * 128;
            const base1 = ((g * 2 + 1) * 2 + th) * 128;
            inline for (0..16) |kl| {
                b_i8[base0 + kl * 8 + tl] = @intCast(q0[kl]);
                b_i8[base1 + kl * 8 + tl] = @intCast(q1[kl]);
                sum_q += q0[kl] + q1[kl];
            }
            b_bb[g * 16 + t] = @intCast(sum_q * 8);
        }
        for (n_valid..16) |t| {
            b_sc[g * 16 + t] = 0;
            b_bb[g * 16 + t] = 0;
            const th = t >> 3;
            const tl = t & 7;
            const base0 = ((g * 2 + 0) * 2 + th) * 128;
            const base1 = ((g * 2 + 1) * 2 + th) * 128;
            inline for (0..16) |kl| {
                b_i8[base0 + kl * 8 + tl] = 0;
                b_i8[base1 + kl * 8 + tl] = 0;
            }
        }
    }
    const src_bytes: [*]const u8 = @ptrCast(&pkt);
    @memcpy(dst_ptr[0..B16_SLOT_BYTES], src_bytes[0..B16_SLOT_BYTES]);
}

fn unpackUnivC16Slot(src_ptr: [*]const u8, M: usize, out_stride: usize, n_valid: usize, out_flat: []f32) void {
    const y_u16: [*]const u16 = @ptrCast(@alignCast(src_ptr));
    const n_chunks = M / 8;
    const nv = @min(16, n_valid);
    const sh16: @Vector(16, u5) = @splat(16);
    for (0..n_chunks) |ch| {
        const base_c = ch * C16_SLOT_BF16;
        const row0 = ch * 8;
        var blk: [8][16]f32 = undefined;
        inline for (0..8) |r| {
            const v16_u16: @Vector(16, u16) = y_u16[base_c + r * 16 ..][0..16].*;
            const v16_f32: V16 = @bitCast(@as(@Vector(16, u32), v16_u16) << sh16);
            blk[r] = v16_f32;
        }
        for (0..nv) |t| {
            const dst = out_flat[t * out_stride + row0 ..][0..8];
            inline for (0..8) |r| dst[r] = blk[r][t];
        }
    }
}

/// Branchless AVX-512 `exp(x)` for `V16` (clamped `[-88, 88]`, max rel error `< 2e-7` — FP32 machine epsilon).
inline fn fastExpV16(x_in: V16) V16 {
    const x = @max(@as(V16, @splat(-88.0)), @min(@as(V16, @splat(88.0)), x_in));
    const log2e: V16 = @splat(1.4426950408889634);
    const z = x * log2e;
    const n_f = @round(z);
    const f = z - n_f;
    const n_i: @Vector(16, i32) = @intFromFloat(n_f);
    const exp_bits: @Vector(16, u32) = @intCast(n_i + @as(@Vector(16, i32), @splat(127)));
    const pow2n: V16 = @bitCast(exp_bits << @as(@Vector(16, u5), @splat(23)));
    // Degree-6 Taylor of 2^f on [-0.5, 0.5]
    var p: V16 = @splat(0.0001540353039338161);
    p = @mulAdd(V16, p, f, @as(V16, @splat(0.0013333558146428443)));
    p = @mulAdd(V16, p, f, @as(V16, @splat(0.009618129107628477)));
    p = @mulAdd(V16, p, f, @as(V16, @splat(0.05550410866482158)));
    p = @mulAdd(V16, p, f, @as(V16, @splat(0.24022650695910071)));
    p = @mulAdd(V16, p, f, @as(V16, @splat(0.6931471805599453)));
    p = @mulAdd(V16, p, f, @as(V16, @splat(1.0)));
    return p * pow2n;
}

inline fn fastSiluMulV16(gate: V16, up: V16) V16 {
    const g = @max(@as(V16, @splat(-60.0)), @min(@as(V16, @splat(60.0)), gate));
    const one: V16 = @splat(1.0);
    return (g / (one + fastExpV16(-g))) * up;
}

/// Even/odd Q8_32 quantized input packed for 512-bit AVX-512 VNNI (`vpdpbusd`) over IRON INT4 tiles.
fn IronQuantX(comptime K: usize) type {
    return struct {
        qx_pairs: [K / 64]@Vector(64, i8),
        dx_pairs: [K / 64]@Vector(2, f32),
        b8_pairs: [K / 64]@Vector(2, f32),
    };
}

fn quantizeIronX(comptime K: usize, x: []const f32, out: *IronQuantX(K)) void {
    const abs_lim: V16 = @splat(127.0);
    const neg_lim: V16 = @splat(-127.0);
    const even_idx = @Vector(16, i32){ 0, 2, 4, 6, 8, 10, 12, 14, -1, -3, -5, -7, -9, -11, -13, -15 };
    const odd_idx = @Vector(16, i32){ 1, 3, 5, 7, 9, 11, 13, 15, -2, -4, -6, -8, -10, -12, -14, -16 };

    for (0..K / 64) |p| {
        const base = p * 64;
        // Group 0 (32 floats)
        const a0: V16 = x[base..][0..16].*;
        const a1: V16 = x[base + 16 ..][0..16].*;
        const e0: V16 = @shuffle(f32, a0, a1, even_idx);
        const o0: V16 = @shuffle(f32, a0, a1, odd_idx);
        const amax0 = @reduce(.Max, @max(@abs(e0), @abs(o0)));
        const d0: f32 = amax0 / 127.0;
        const inv0: V16 = @splat(if (amax0 > 1e-30) 127.0 / amax0 else 0.0);
        const qe0_i: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(e0 * inv0))));
        const qo0_i: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(o0 * inv0))));
        const b8_0: f32 = -8.0 * d0 * @as(f32, @floatFromInt(@reduce(.Add, qe0_i + qo0_i)));

        // Group 1 (32 floats)
        const b0: V16 = x[base + 32 ..][0..16].*;
        const b1: V16 = x[base + 48 ..][0..16].*;
        const e1: V16 = @shuffle(f32, b0, b1, even_idx);
        const o1: V16 = @shuffle(f32, b0, b1, odd_idx);
        const amax1 = @reduce(.Max, @max(@abs(e1), @abs(o1)));
        const d1: f32 = amax1 / 127.0;
        const inv1: V16 = @splat(if (amax1 > 1e-30) 127.0 / amax1 else 0.0);
        const qe1_i: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(e1 * inv1))));
        const qo1_i: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(o1 * inv1))));
        const b8_1: f32 = -8.0 * d1 * @as(f32, @floatFromInt(@reduce(.Add, qe1_i + qo1_i)));

        const qe0: @Vector(16, i8) = @truncate(qe0_i);
        const qe1: @Vector(16, i8) = @truncate(qe1_i);
        const qo0: @Vector(16, i8) = @truncate(qo0_i);
        const qo1: @Vector(16, i8) = @truncate(qo1_i);
        out.qx_pairs[p] = std.simd.join(std.simd.join(qe0, qe1), std.simd.join(qo0, qo1));
        out.dx_pairs[p] = .{ d0, d1 };
        out.b8_pairs[p] = .{ b8_0, b8_1 };
    }
}

/// CPU AVX-512 VNNI batched IRON INT4 matrix multiply using L1D-resident `4x4` 2D register tiling (`q4.ironTileMatvecVnni`).
/// Each `8`-row tile (`8.7 KB` at `K=2048`) fits 3.5x inside a single Zen 5 core's 32 KB L1D cache, so passes `b=4,8,12`
/// hit 100% in L1D (1x DRAM read) while running at `1.2+ TFLOP/s` (`~3x` faster than `1x16` and faster at `B=1` via `RT=4`)!
pub fn cpuIronMatmulBatch(
    pool: *q4.ThreadPool,
    data: []const u8,
    xs_flat: []const f32,
    x_stride: usize,
    out_flat: []f32,
    out_stride: usize,
    batch: usize,
    comptime M: usize,
    comptime K: usize,
    comptime mi: usize,
) void {
    if (batch == 0) return;
    const b_use = @min(batch, 16);
    var qe: [16][K / 2]i8 = undefined;
    var qo: [16][K / 2]i8 = undefined;
    var dx: [16][K / 32]f32 = undefined;
    var b8: [16][K / 32]f32 = undefined;
    var qrefs: [16]q4.QuantXIronRef = undefined;
    for (0..b_use) |t| {
        qrefs[t] = q4.quantizeXIron(xs_flat[t * x_stride .. t * x_stride + K], &qe[t], &qo[t], &dx[t], &b8[t]);
    }
    const n_tiles = M / mi;
    const tb = comptime iron.tileBytes(mi, K);

    const Ctx = struct {
        data: []const u8,
        qrefs: *const [16]q4.QuantXIronRef,
        out_flat: []f32,
        out_stride: usize,
        b_use: usize,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const b_n = c.b_use;
            for (t0..t1) |ti| {
                const tile = c.data[ti * tb .. (ti + 1) * tb];
                const row0 = ti * mi;
                var off: usize = 0;
                while (off + 4 <= b_n) : (off += 4) {
                    var to: [4][mi]f32 = undefined;
                    q4.ironTileMatvecVnni(4, tile, .{ c.qrefs[off], c.qrefs[off + 1], c.qrefs[off + 2], c.qrefs[off + 3] }, mi, K, &to);
                    inline for (0..4) |bi| @memcpy(c.out_flat[(off + bi) * c.out_stride + row0 ..][0..mi], &to[bi]);
                }
                switch (b_n - off) {
                    0 => {},
                    1 => {
                        var to: [1][mi]f32 = undefined;
                        q4.ironTileMatvecVnni(1, tile, .{c.qrefs[off]}, mi, K, &to);
                        @memcpy(c.out_flat[off * c.out_stride + row0 ..][0..mi], &to[0]);
                    },
                    2 => {
                        var to: [2][mi]f32 = undefined;
                        q4.ironTileMatvecVnni(2, tile, .{ c.qrefs[off], c.qrefs[off + 1] }, mi, K, &to);
                        inline for (0..2) |bi| @memcpy(c.out_flat[(off + bi) * c.out_stride + row0 ..][0..mi], &to[bi]);
                    },
                    else => {
                        var to: [3][mi]f32 = undefined;
                        q4.ironTileMatvecVnni(3, tile, .{ c.qrefs[off], c.qrefs[off + 1], c.qrefs[off + 2] }, mi, K, &to);
                        inline for (0..3) |bi| @memcpy(c.out_flat[(off + bi) * c.out_stride + row0 ..][0..mi], &to[bi]);
                    },
                }
            }
        }
    };
    const ctx = Ctx{ .data = data, .qrefs = &qrefs, .out_flat = out_flat, .out_stride = out_stride, .b_use = b_use };
    pool.parallelForStep(n_tiles, 4, Ctx.run, @ptrCast(&ctx));
}

/// Fused 2-matrix IRON INT4 batched GEMM sharing one input (`gu0` + `gu1`): quantizes `xs_flat` ONCE
/// and dispatches all `(M0 + M1) / mi` tiles in a single threadpool barrier!
pub fn cpuIronMatmulBatch2(
    pool: *q4.ThreadPool,
    data0: []const u8,
    out0: []f32,
    stride0: usize,
    comptime M0: usize,
    data1: []const u8,
    out1: []f32,
    stride1: usize,
    comptime M1: usize,
    xs_flat: []const f32,
    x_stride: usize,
    batch: usize,
    comptime K: usize,
    comptime mi: usize,
) void {
    if (batch == 0) return;
    const b_use = @min(batch, 16);
    var qe: [16][K / 2]i8 = undefined;
    var qo: [16][K / 2]i8 = undefined;
    var dx: [16][K / 32]f32 = undefined;
    var b8: [16][K / 32]f32 = undefined;
    var qrefs: [16]q4.QuantXIronRef = undefined;
    for (0..b_use) |t| {
        qrefs[t] = q4.quantizeXIron(xs_flat[t * x_stride .. t * x_stride + K], &qe[t], &qo[t], &dx[t], &b8[t]);
    }
    const nt0 = M0 / mi;
    const nt1 = M1 / mi;
    const tb = comptime iron.tileBytes(mi, K);

    const Ctx = struct {
        d0: []const u8,
        o0: []f32,
        s0: usize,
        d1: []const u8,
        o1: []f32,
        s1: usize,
        qrefs: *const [16]q4.QuantXIronRef,
        b_use: usize,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const b_n = c.b_use;
            for (t0..t1) |gi| {
                const is_second = gi >= nt0;
                const ti = if (is_second) gi - nt0 else gi;
                const tile = if (is_second) c.d1[ti * tb .. (ti + 1) * tb] else c.d0[ti * tb .. (ti + 1) * tb];
                const out_f = if (is_second) c.o1 else c.o0;
                const out_s = if (is_second) c.s1 else c.s0;
                const row0 = ti * mi;
                var off: usize = 0;
                while (off + 4 <= b_n) : (off += 4) {
                    var to: [4][mi]f32 = undefined;
                    q4.ironTileMatvecVnni(4, tile, .{ c.qrefs[off], c.qrefs[off + 1], c.qrefs[off + 2], c.qrefs[off + 3] }, mi, K, &to);
                    inline for (0..4) |bi| @memcpy(out_f[(off + bi) * out_s + row0 ..][0..mi], &to[bi]);
                }
                switch (b_n - off) {
                    0 => {},
                    1 => {
                        var to: [1][mi]f32 = undefined;
                        q4.ironTileMatvecVnni(1, tile, .{c.qrefs[off]}, mi, K, &to);
                        @memcpy(out_f[off * out_s + row0 ..][0..mi], &to[0]);
                    },
                    2 => {
                        var to: [2][mi]f32 = undefined;
                        q4.ironTileMatvecVnni(2, tile, .{ c.qrefs[off], c.qrefs[off + 1] }, mi, K, &to);
                        inline for (0..2) |bi| @memcpy(out_f[(off + bi) * out_s + row0 ..][0..mi], &to[bi]);
                    },
                    else => {
                        var to: [3][mi]f32 = undefined;
                        q4.ironTileMatvecVnni(3, tile, .{ c.qrefs[off], c.qrefs[off + 1], c.qrefs[off + 2] }, mi, K, &to);
                        inline for (0..3) |bi| @memcpy(out_f[(off + bi) * out_s + row0 ..][0..mi], &to[bi]);
                    },
                }
            }
        }
    };
    const ctx = Ctx{ .d0 = data0, .o0 = out0, .s0 = stride0, .d1 = data1, .o1 = out1, .s1 = stride1, .qrefs = &qrefs, .b_use = b_use };
    pool.parallelForStep(nt0 + nt1, 4, Ctx.run, @ptrCast(&ctx));
}

/// True single-read 1-row × B-token Split-64 Planar Q4_BF16 AVX-512 VNNI dot product (zero ZMM spills for B<=16!).
pub fn dotQ4Planar1xB(
    comptime B: usize,
    comptime K: usize,
    planar: []const u8,
    n_rows: usize,
    row: usize,
    qxs: [B]q4.QuantXQ8Ref,
) [B]f32 {
    const nb = K / 32;
    const half_k = K / 2;
    const wp = planar.ptr + row * half_k;
    const sp: [*]align(1) const u16 = @as([*]align(1) const u16, @ptrCast(planar.ptr + n_rows * half_k)) + row * nb;
    const sh16_2: @Vector(2, u5) = @splat(16);
    const mask_0f: @Vector(32, u8) = @splat(0x0F);
    const sh4: @Vector(32, u3) = @splat(4);
    const shuf_s = @Vector(16, i32){ 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1 };

    var facc: [B]V16 = @splat(@as(V16, @splat(0.0)));
    var bacc: [B]f32 = @splat(0.0);

    var blk: usize = 0;
    while (blk < nb) : (blk += 2) {
        const xoff = blk * 32;
        const boff = blk * 16;
        const w32: @Vector(32, u8) = wp[boff..][0..32].*;
        const w64: @Vector(64, u8) = std.simd.join(w32 & mask_0f, w32 >> sh4);
        const sc2: @Vector(2, u16) = sp[blk..][0..2].*;
        const dw2: @Vector(2, f32) = @bitCast(@as(@Vector(2, u32), sc2) << sh16_2);

        inline for (0..B) |t| {
            const qx64: @Vector(64, i8) = qxs[t].q[xoff..][0..64].*;
            const iacc = q4.vpdpbusd(@splat(0), w64, qx64);
            const dx2 = @Vector(2, f32){ qxs[t].dx[blk], qxs[t].dx[blk + 1] };
            const s2 = dw2 * dx2;
            const s16: V16 = @shuffle(f32, s2, s2, shuf_s);
            facc[t] = @mulAdd(V16, @as(V16, @floatFromInt(iacc)), s16, facc[t]);
            bacc[t] += (dw2[0] * qxs[t].bias128[blk] + dw2[1] * qxs[t].bias128[blk + 1]) * 0.0625;
        }
    }

    var out: [B]f32 = undefined;
    inline for (0..B) |t| out[t] = @reduce(.Add, facc[t]) + bacc[t];
    return out;
}

/// True single-read 1-row × B-token Split-64 Planar Q8_BF16 AVX-512 VNNI dot product (zero ZMM spills for B<=16!).
pub fn dotQ8Planar1xB(
    comptime B: usize,
    comptime K: usize,
    planar: []const u8,
    n_rows: usize,
    row: usize,
    qxs: [B]q4.QuantXQ8Ref,
) [B]f32 {
    const nb = K / 32;
    const wp = planar.ptr + row * K;
    const sp: [*]align(1) const u16 = @as([*]align(1) const u16, @ptrCast(planar.ptr + n_rows * K)) + row * nb;
    const sh16_2: @Vector(2, u5) = @splat(16);
    const shuf_s = @Vector(16, i32){ 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1 };

    var facc: [B]V16 = @splat(@as(V16, @splat(0.0)));
    var bacc: [B]f32 = @splat(0.0);

    var blk: usize = 0;
    while (blk < nb) : (blk += 2) {
        const xoff = blk * 32;
        const w64: @Vector(64, u8) = wp[xoff..][0..64].*;
        const sc2: @Vector(2, u16) = sp[blk..][0..2].*;
        const dw2: @Vector(2, f32) = @bitCast(@as(@Vector(2, u32), sc2) << sh16_2);

        inline for (0..B) |t| {
            const qx64: @Vector(64, i8) = qxs[t].q[xoff..][0..64].*;
            const iacc = q4.vpdpbusd(@splat(0), w64, qx64);
            const dx2 = @Vector(2, f32){ qxs[t].dx[blk], qxs[t].dx[blk + 1] };
            const s2 = dw2 * dx2;
            const s16: V16 = @shuffle(f32, s2, s2, shuf_s);
            facc[t] = @mulAdd(V16, @as(V16, @floatFromInt(iacc)), s16, facc[t]);
            bacc[t] += dw2[0] * qxs[t].bias128[blk] + dw2[1] * qxs[t].bias128[blk + 1];
        }
    }

    var out: [B]f32 = undefined;
    inline for (0..B) |t| out[t] = @reduce(.Add, facc[t]) + bacc[t];
    return out;
}

fn matmulQ4PlanarRange(
    comptime K: usize,
    pool: *q4.ThreadPool,
    w_planar: []const u8,
    n_rows: usize,
    row_start: usize,
    row_end: usize,
    qxs: []const q4.QuantXQ8Ref,
    outs: []const []f32,
) void {
    const B = qxs.len;
    if (B == 0 or row_start >= row_end) return;
    if (B == 1 and row_start == 0 and row_end == n_rows) {
        c3.matvecQ4Planar(K, false, pool, w_planar, n_rows, qxs[0], outs[0], false, 1.0);
        return;
    }
    // L1D-resident 4x4 2D AVX-512 VNNI tiling: 4 rows of K=7680 Q4_BF16 = 17.3 KB (< 32 KB L1D),
    // so all B/4 passes hit 100% in L1D (1x DRAM read) at 1.1+ TFLOP/s!
    const Ctx = struct {
        w: []const u8,
        nr: usize,
        rs: usize,
        qxs: []const q4.QuantXQ8Ref,
        outs: []const []f32,
        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const b_n = c.qxs.len;
            for (g0..g1) |g| {
                const r0 = c.rs + g * 4;
                var off: usize = 0;
                while (off + 4 <= b_n) : (off += 4) {
                    const d = c3.dotQ4Planar4xB(4, K, c.w, c.nr, r0, .{ c.qxs[off], c.qxs[off + 1], c.qxs[off + 2], c.qxs[off + 3] }, false);
                    inline for (0..4) |t| inline for (0..4) |ri| {
                        c.outs[off + t][r0 + ri] = d[ri][t];
                    };
                }
                switch (b_n - off) {
                    0 => {},
                    1 => {
                        const d = c3.dotQ4Planar4xB(1, K, c.w, c.nr, r0, .{c.qxs[off]}, false);
                        inline for (0..4) |ri| c.outs[off][r0 + ri] = d[ri][0];
                    },
                    2 => {
                        const d = c3.dotQ4Planar4xB(2, K, c.w, c.nr, r0, .{ c.qxs[off], c.qxs[off + 1] }, false);
                        inline for (0..2) |t| {
                            inline for (0..4) |ri| c.outs[off + t][r0 + ri] = d[ri][t];
                        }
                    },
                    else => {
                        const d = c3.dotQ4Planar4xB(3, K, c.w, c.nr, r0, .{ c.qxs[off], c.qxs[off + 1], c.qxs[off + 2] }, false);
                        inline for (0..3) |t| {
                            inline for (0..4) |ri| c.outs[off + t][r0 + ri] = d[ri][t];
                        }
                    },
                }
            }
        }
    };
    const ctx = Ctx{ .w = w_planar, .nr = n_rows, .rs = row_start, .qxs = qxs, .outs = outs };
    pool.parallelForStep((row_end - row_start) / 4, 8, Ctx.run, @ptrCast(&ctx));
}

fn matmulQ4PlanarSingleRead(
    comptime K: usize,
    pool: *q4.ThreadPool,
    w_planar: []const u8,
    n_rows: usize,
    qxs: []const q4.QuantXQ8Ref,
    outs: []const []f32,
) void {
    matmulQ4PlanarRange(K, pool, w_planar, n_rows, 0, n_rows, qxs, outs);
}

fn matmulQ8PlanarRange(
    comptime K: usize,
    pool: *q4.ThreadPool,
    w_planar: []const u8,
    n_rows: usize,
    row_start: usize,
    row_end: usize,
    qxs: []const q4.QuantXQ8Ref,
    outs: []const []f32,
) void {
    const B = qxs.len;
    if (B == 0 or row_start >= row_end) return;
    if (B == 1 and row_start == 0 and row_end == n_rows) {
        c3.matvecQ8Planar(K, pool, w_planar, n_rows, qxs[0], outs[0], false);
        return;
    }
    // L1D-resident 4x4 2D AVX-512 VNNI tiling: 4 rows of K=2048 Q8_BF16 = 8.7 KB (< 32 KB L1D),
    // keeping all B/4 passes 100% L1D-resident (1x DRAM read) at 1.2+ TFLOP/s!
    const Ctx = struct {
        w: []const u8,
        nr: usize,
        rs: usize,
        qxs: []const q4.QuantXQ8Ref,
        outs: []const []f32,
        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const b_n = c.qxs.len;
            for (g0..g1) |g| {
                const r0 = c.rs + g * 4;
                var off: usize = 0;
                while (off + 4 <= b_n) : (off += 4) {
                    const d = q4.dotQ8Planar4xB(4, K, c.w, c.nr, r0, .{ c.qxs[off], c.qxs[off + 1], c.qxs[off + 2], c.qxs[off + 3] });
                    inline for (0..4) |t| inline for (0..4) |ri| {
                        c.outs[off + t][r0 + ri] = d[ri][t];
                    };
                }
                switch (b_n - off) {
                    0 => {},
                    1 => {
                        const d = q4.dotQ8Planar4xB(1, K, c.w, c.nr, r0, .{c.qxs[off]});
                        inline for (0..4) |ri| c.outs[off][r0 + ri] = d[ri][0];
                    },
                    2 => {
                        const d = q4.dotQ8Planar4xB(2, K, c.w, c.nr, r0, .{ c.qxs[off], c.qxs[off + 1] });
                        inline for (0..2) |t| {
                            inline for (0..4) |ri| c.outs[off + t][r0 + ri] = d[ri][t];
                        }
                    },
                    else => {
                        const d = q4.dotQ8Planar4xB(3, K, c.w, c.nr, r0, .{ c.qxs[off], c.qxs[off + 1], c.qxs[off + 2] });
                        inline for (0..3) |t| {
                            inline for (0..4) |ri| c.outs[off + t][r0 + ri] = d[ri][t];
                        }
                    },
                }
            }
        }
    };
    const ctx = Ctx{ .w = w_planar, .nr = n_rows, .rs = row_start, .qxs = qxs, .outs = outs };
    pool.parallelForStep((row_end - row_start) / 4, 8, Ctx.run, @ptrCast(&ctx));
}

fn matmulQ8PlanarSingleRead(
    comptime K: usize,
    pool: *q4.ThreadPool,
    w_planar: []const u8,
    n_rows: usize,
    qxs: []const q4.QuantXQ8Ref,
    outs: []const []f32,
) void {
    matmulQ8PlanarRange(K, pool, w_planar, n_rows, 0, n_rows, qxs, outs);
}

fn lookupQ8pRow(q8p: []const u8, total_rows: usize, cols: usize, row_idx: usize, out: []f32) void {
    const row: usize = if (row_idx < total_rows) row_idx else 0;
    const nb = cols / 32;
    const wp = q8p.ptr + row * cols;
    const sc_base: [*]align(1) const u16 = @ptrCast(q8p.ptr + total_rows * cols);
    const sp = sc_base + row * nb;
    for (0..nb) |b| {
        const sc = iron.bf16ToF32(sp[b]);
        const base = b * 32;
        for (0..32) |j| {
            const qi: i8 = @bitCast(wp[base + j] ^ 0x80);
            out[base + j] = @as(f32, @floatFromInt(qi)) * sc;
        }
    }
}

/// Tree-aware ShortConv (`L=7`, `conv_bias=false`).
/// Computes `conv_y[r] = sum_{t=0..6} conv_w_t[t] * slot[t]` where `slot[6] = bx[r]` and `slot[5..0]`
/// walks `parent[]` ancestors up to root and reads pre-tree `conv_state` for earlier history.
pub fn shortConvStepTree(
    conv_w_t: *const [CONV_W][HIDDEN]f32,
    conv_state: *const [CONV_STATE_LEN][HIDDEN]f32,
    bx_tree: []const [HIDDEN]f32,
    c_rows: []const [HIDDEN]f32,
    parent: []const i8,
    out_flat: []f32,
    out_stride: usize,
) void {
    const B = parent.len;
    for (0..B) |r| {
        var slots: [CONV_W]*const [HIDDEN]f32 = undefined;
        slots[CONV_STATE_LEN] = &bx_tree[r];
        var walk: i32 = parent[r];
        var hist_back: usize = 0;
        var k: usize = 0;
        while (k < CONV_STATE_LEN) : (k += 1) {
            const slot_idx = CONV_STATE_LEN - 1 - k;
            if (walk >= 0) {
                const wu: usize = @intCast(walk);
                slots[slot_idx] = &bx_tree[wu];
                walk = parent[wu];
            } else {
                slots[slot_idx] = &conv_state[CONV_STATE_LEN - 1 - hist_back];
                hist_back += 1;
            }
        }
        const dst = out_flat[r * out_stride .. r * out_stride + HIDDEN];
        const cv = &c_rows[r];
        var i: usize = 0;
        while (i < HIDDEN) : (i += 16) {
            var acc: V16 = @splat(0.0);
            inline for (0..CONV_W) |tap| {
                const sv: V16 = slots[tap][i..][0..16].*;
                const wv: V16 = conv_w_t[tap][i..][0..16].*;
                acc = @mulAdd(V16, sv, wv, acc);
            }
            const cv_vec: V16 = cv[i..][0..16].*;
            dst[i..][0..16].* = acc * cv_vec;
        }
    }
}

pub fn commitShortConvPath(
    conv_state: *[CONV_STATE_LEN][HIDDEN]f32,
    bx_tree: []const [HIDDEN]f32,
    path_rows: []const usize,
) void {
    const k = path_rows.len;
    if (k == 0) return;
    if (k >= CONV_STATE_LEN) {
        const start = k - CONV_STATE_LEN;
        for (0..CONV_STATE_LEN) |s| {
            @memcpy(&conv_state[s], &bx_tree[path_rows[start + s]]);
        }
    } else {
        const keep = CONV_STATE_LEN - k;
        for (0..keep) |s| {
            @memcpy(&conv_state[s], &conv_state[s + k]);
        }
        for (0..k) |s| {
            @memcpy(&conv_state[keep + s], &bx_tree[path_rows[s]]);
        }
    }
}

// =============================================================================
// LFM3-1.7B Target Engine
// =============================================================================

const LayerWeights = struct {
    kind: LayerKind,
    op_norm: [HIDDEN]f32,
    post_op_norm: [HIDDEN]f32,
    ffn_norm: [HIDDEN]f32,
    post_ffn_norm: [HIDDEN]f32,

    // ShortConv weights
    conv_w_t: [CONV_W][HIDDEN]f32,
    conv_in_raw: []const u8 = &.{},
    conv_out_d8_raw: []const u8 = &.{},
    bo_conv_in: ?hrx.Buffer = null,
    bo_conv_out_d8: ?hrx.Buffer = null,

    // Attention weights
    q_norm: [HEAD_DIM]f32,
    k_norm: [HEAD_DIM]f32,
    gate_proj: [N_HEADS * HIDDEN]f32,
    qkv_d8_raw: []const u8 = &.{},
    o_d8_raw: []const u8 = &.{},
    bo_qkv_d8: ?hrx.Buffer = null,
    bo_o_d8: ?hrx.Buffer = null,

    // FFN weights
    gu0_raw: []const u8 = &.{},
    gu1_raw: []const u8 = &.{},
    dn_q4p: []const u8 = &.{},
    bo_gu0: ?hrx.Buffer = null,
    bo_gu1: ?hrx.Buffer = null,

    fn deinit(self: *LayerWeights) void {
        if (self.bo_conv_in) |*b| b.deinit();
        if (self.bo_conv_out_d8) |*b| b.deinit();
        if (self.bo_qkv_d8) |*b| b.deinit();
        if (self.bo_o_d8) |*b| b.deinit();
        if (self.bo_gu0) |*b| b.deinit();
        if (self.bo_gu1) |*b| b.deinit();
    }
};

pub const GenerateStats = struct {
    prompt_tokens: usize = 0,
    cached_tokens: usize = 0,
    gen_tokens: usize = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    draft_ms: f64 = 0.0,
    verify_ms: f64 = 0.0,
    lm_head_ms: f64 = 0.0,
    dflash_rounds: usize = 0,
    dflash_drafted: usize = 0,
    dflash_accepted: usize = 0,
    cancelled: bool = false,
};

pub const Lfm3Engine = struct {
    a: std.mem.Allocator,
    freq: i64,
    xf: xfmt.XdnaFile,
    tok: tok_mod.Tokenizer,
    pool: q4.ThreadPool,
    n_threads: usize,
    vocab_size: usize,
    rms_eps: f32,
    theta_full: f32,
    theta_sliding: f32,
    partial_rotary: f32,
    sliding_window: usize,
    wht128_ffn: bool,
    conv_in_int4: bool,
    fast_cpu_decode: bool,
    max_ctx: usize,
    kv_mode: kv_cache.KvQuantMode,

    bos_id: u32,
    eos_id: u32,
    eot_id: u32,
    pad_id: u32,

    inv_freq_full: [HEAD_DIM / 2]f32,
    inv_freq_sliding: [HEAD_DIM / 2]f32,
    emb_q8p: []const u8,
    emb_norm: [HIDDEN]f32,
    layers: []LayerWeights,
    conv_idx: [N_LAYERS]u8,
    attn_idx: [N_LAYERS]u8,

    // Runtime KV & ShortConv state
    conv_state: [][CONV_STATE_LEN][HIDDEN]f32,
    conv_bx_tree: [][DF_B][HIDDEN]f32,
    conv_c_tree: [DF_B][HIDDEN]f32,
    k_cache_f16: []f16,
    v_cache_f16: []f16,
    k_cache_q8: []i8,
    k_cache_sc: []f16,
    v_cache_q8: []i8,
    v_cache_sc: []f16,

    // Scratch buffers (up to B=16)
    x_buf: [DF_B * HIDDEN]f32,
    xn_buf: [DF_B * HIDDEN]f32,
    cin_buf: [DF_B * 12288]f32,
    cout_buf: [DF_B * 4096]f32,
    qkv_raw_buf: [DF_B * 6144]f32,
    qkv_buf: [DF_B * QKV_DIM]f32,
    attn_buf: [DF_B * HIDDEN]f32,
    o_raw_buf: [DF_B * 4096]f32,
    gu0_buf: [DF_B * 9216]f32,
    gu1_buf: [DF_B * 6144]f32,
    mid_buf: [DF_B][FFN_DIM]f32,
    dn_buf: [DF_B][HIDDEN]f32,
    logits_all: []f32, // DF_B * vocab_size
    logits: []f32, // alias to row 0

    // Tap buffers for DFlash2 [5] at [2, 6, 10, 18, 22]
    capture_taps: bool = false,
    tap_layers: [5]u32 = .{ 2, 6, 10, 18, 22 },
    taps_tree: [DF_B][5 * HIDDEN]f32 = undefined,

    // Prefix KV cache history for HTTP / repeated chats
    cached_tokens: std.ArrayList(u32) = .empty,

    // Optional micro-profiler (`TRIHELIX_LFM3_PROFILE=1`)
    prof_enabled: bool = false,
    prof_v_rounds: usize = 0,
    prof_v_npu_op_us: f64 = 0.0,
    prof_v_conv_attn_us: f64 = 0.0,
    prof_v_npu_ffn_us: f64 = 0.0,
    prof_v_swiglu_us: f64 = 0.0,
    prof_v_w2_us: f64 = 0.0,
    prof_v_lm_us: f64 = 0.0,
    prof_v_misc_us: f64 = 0.0,
    prof_d_rounds: usize = 0,
    prof_d_layers_us: f64 = 0.0,
    prof_d_lm_us: f64 = 0.0,
    prof_d_tree_us: f64 = 0.0,

    // Optional 2-stage Q4_BF16 coarse LM head -> exact Q8_BF16 Top-K rescore (`TRIHELIX_LFM3_LM_Q4_TOPK`, default 128)
    lm_q4p: []u8 = &.{},
    lm_q4_topk: usize = 0,

    // Optional Radeon iGPU Vulkan WMMA (`TRIHELIX_LFM3_VK=1`, default 0 = 0% GPU)
    vk_ctx: ?vk_gpu.VkContext = null,
    vk_runner: ?vk_gpu.VkQ8GemmRunner = null,

    // XDNA 2 NPU handles
    npu: ?*const hrx.Context = null,
    mexe_b4: ?hrx.MultiExecutable = null,
    mexe_b16: ?hrx.MultiExecutable = null,
    bo_b4: ?hrx.Buffer = null,
    bo_c4_4k: ?hrx.Buffer = null,
    bo_c4_6k: ?hrx.Buffer = null,
    bo_c4_9k: ?hrx.Buffer = null,
    bo_c4_12k: ?hrx.Buffer = null,
    bo_b16: ?hrx.Buffer = null,
    bo_b16_aux: ?hrx.Buffer = null,
    bo_c16_4k: ?hrx.Buffer = null,
    bo_c16_6k: ?hrx.Buffer = null,
    bo_c16_9k: ?hrx.Buffer = null,
    bo_c16_12k: ?hrx.Buffer = null,

    pub fn init(
        a: std.mem.Allocator,
        ctx_opt: ?*const hrx.Context,
        freq: i64,
        univ_dir: ?[]const u8,
        xdna_path: [*:0]const u8,
    ) !*Lfm3Engine {
        const t0 = nowUs(freq);
        const self = try a.create(Lfm3Engine);
        errdefer a.destroy(self);

        self.xf = try xfmt.XdnaFile.openMmap(a, xdna_path);
        errdefer self.xf.close();
        const arch = self.xf.getStr("arch") orelse "";
        if (!std.mem.eql(u8, arch, "lfm3")) return error.InvalidArch;

        self.a = a;
        self.freq = freq;
        self.vocab_size = self.xf.getU32("vocab_size") orelse 128000;
        self.rms_eps = self.xf.getF32("norm_eps") orelse 1e-5;
        self.theta_full = self.xf.getF32("theta_full") orelse 1_000_000.0;
        self.theta_sliding = self.xf.getF32("theta_sliding") orelse 10_000.0;
        self.partial_rotary = self.xf.getF32("partial_rotary_full") orelse 0.5;
        self.sliding_window = self.xf.getU32("sliding_window") orelse SLIDING_WIN;
        self.wht128_ffn = (self.xf.getU32("wht128_ffn") orelse 0) != 0 or (self.xf.hdr.flags & xfmt.FLAG_WHT128_EXPERTS) != 0;
        self.conv_in_int4 = (self.xf.getU32("conv_in_int4") orelse 0) != 0;
        self.fast_cpu_decode = readEnvUsize("TRIHELIX_LFM3_FAST_DECODE", 1) != 0;
        self.max_ctx = readEnvUsize("TRIHELIX_CTX", 8192);
        const default_threads: usize = if (comptime hrx.is_windows) 12 else 16;
        self.n_threads = readEnvUsize("TRIHELIX_THREADS", default_threads);
        self.kv_mode = if (readEnvUsize("TRIHELIX_KV_F16", 0) != 0) .f16 else .q8;

        self.bos_id = self.xf.getU32("bos_id") orelse 124894;
        self.eos_id = self.xf.getU32("eos_id") orelse 124900;
        self.eot_id = self.xf.getU32("eot_id") orelse 124895;
        self.pad_id = self.xf.getU32("pad_id") orelse 124893;

        initNeoxPartialInvFreq(&self.inv_freq_full, self.theta_full, self.partial_rotary);
        initNeoxPartialInvFreq(&self.inv_freq_sliding, self.theta_sliding, 1.0);

        const vb = self.xf.findTensor("tok.vocab") orelse return error.MissingTokenizer;
        const mb = self.xf.findTensor("tok.merges") orelse return error.MissingTokenizer;
        self.tok = try tok_mod.Tokenizer.loadFromBlobs(a, self.bos_id, self.eos_id, vb.data, mb.data);
        errdefer self.tok.deinit();
        self.tok.digit_group_3 = true;
        self.tok.im_start_id = self.tok.piece_to_id.get("<|im_start|>") orelse 124899;
        self.tok.im_end_id = self.tok.piece_to_id.get("<|im_end|>") orelse 124900;

        self.pool = .{};
        self.pool.init(self.n_threads);
        errdefer self.pool.deinit();

        self.emb_q8p = (self.xf.findTensor("token_embd.q8p") orelse return error.MissingEmbeddings).data;
        @memcpy(std.mem.sliceAsBytes(&self.emb_norm), (self.xf.findTensor("embedding_norm") orelse return error.MissingTensor).data);

        const lt_str = self.xf.getStr("layer_types") orelse DEFAULT_PATTERN;
        if (lt_str.len != N_LAYERS) return error.InvalidLayerPattern;

        self.npu = null;
        self.mexe_b4 = null;
        self.mexe_b16 = null;
        self.bo_b4 = null;
        self.bo_c4_4k = null;
        self.bo_c4_6k = null;
        self.bo_c4_9k = null;
        self.bo_c4_12k = null;
        self.bo_b16 = null;
        self.bo_c16_4k = null;
        self.bo_c16_6k = null;
        self.bo_c16_9k = null;
        self.bo_c16_12k = null;
        self.vk_ctx = null;
        self.vk_runner = null;
        self.lm_q4p = &.{};
        self.lm_q4_topk = @min(@as(usize, 512), readEnvUsize("TRIHELIX_LFM3_LM_Q4_TOPK", 128));
        if (self.lm_q4_topk > 0) {
            self.lm_q4p = try a.alloc(u8, c3.planarQ4Bytes(self.vocab_size, HIDDEN));
            c3.buildLmHeadQ4FromQ8(&self.pool, self.emb_q8p, self.lm_q4p, self.vocab_size, HIDDEN);
        }
        self.capture_taps = false;
        self.cached_tokens = .empty;
        self.prof_enabled = readEnvUsize("TRIHELIX_LFM3_PROFILE", 0) != 0;
        self.resetProf();

        // Zen 5 AVX-512 VNNI L1D-4x4 beats XDNA 2 NPU by ~1.63x on LFM3-1.7B (0.08s load, 0% NPU contention).
        // Set TRIHELIX_LFM3_USE_NPU=1 to opt into XDNA 2 NPU offload (e.g. to keep CPU cores idle).
        const use_npu_env = readEnvUsize("TRIHELIX_LFM3_USE_NPU", 0) != 0;
        if (use_npu_env and ctx_opt != null and univ_dir != null and !std.mem.eql(u8, univ_dir.?, "cpu")) {
            try self.initNpuKernels(ctx_opt.?, univ_dir.?);
        }

        self.layers = try a.alloc(LayerWeights, N_LAYERS);
        var loaded_l: usize = 0;
        errdefer {
            for (self.layers[0..loaded_l]) |*lw| lw.deinit();
            a.free(self.layers);
        }
        var c_cnt: u8 = 0;
        var a_cnt: u8 = 0;
        var nb: [64]u8 = undefined;
        var cw_tmp: [HIDDEN * CONV_W]f32 = undefined;

        for (0..N_LAYERS) |l| {
            var lw: LayerWeights = undefined;
            lw.bo_conv_in = null;
            lw.bo_conv_out_d8 = null;
            lw.bo_qkv_d8 = null;
            lw.bo_o_d8 = null;
            lw.bo_gu0 = null;
            lw.bo_gu1 = null;
            lw.kind = switch (lt_str[l]) {
                'c' => .conv,
                'f' => .full_attn,
                else => .sliding_attn,
            };

            @memcpy(std.mem.sliceAsBytes(&lw.op_norm), (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.op_norm", .{l})) orelse return error.MissingTensor).data);
            @memcpy(std.mem.sliceAsBytes(&lw.post_op_norm), (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.post_op_norm", .{l})) orelse return error.MissingTensor).data);
            @memcpy(std.mem.sliceAsBytes(&lw.ffn_norm), (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm", .{l})) orelse return error.MissingTensor).data);
            @memcpy(std.mem.sliceAsBytes(&lw.post_ffn_norm), (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.post_ffn_norm", .{l})) orelse return error.MissingTensor).data);

            if (lw.kind == .conv) {
                self.conv_idx[l] = c_cnt;
                self.attn_idx[l] = 0xFF;
                c_cnt += 1;
                @memcpy(std.mem.sliceAsBytes(&cw_tmp), (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.conv_w", .{l})) orelse return error.MissingTensor).data);
                for (0..HIDDEN) |ch| {
                    for (0..CONV_W) |tap| lw.conv_w_t[tap][ch] = cw_tmp[ch * CONV_W + tap];
                }
                if (self.conv_in_int4) {
                    lw.conv_in_raw = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.conv_in.iron", .{l})) orelse return error.MissingTensor).data;
                } else {
                    lw.conv_in_raw = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.conv_in.d8", .{l})) orelse return error.MissingTensor).data;
                }
                lw.conv_out_d8_raw = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.conv_out.d8", .{l})) orelse return error.MissingTensor).data;
                if (self.npu) |ctx| {
                    lw.bo_conv_in = try allocCopyBuf(ctx, lw.conv_in_raw);
                    lw.bo_conv_out_d8 = try allocCopyBuf(ctx, lw.conv_out_d8_raw);
                }
            } else {
                self.conv_idx[l] = 0xFF;
                self.attn_idx[l] = a_cnt;
                a_cnt += 1;
                @memcpy(std.mem.sliceAsBytes(&lw.q_norm), (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.q_norm", .{l})) orelse return error.MissingTensor).data);
                @memcpy(std.mem.sliceAsBytes(&lw.k_norm), (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.k_norm", .{l})) orelse return error.MissingTensor).data);
                @memcpy(std.mem.sliceAsBytes(&lw.gate_proj), (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.gate_proj", .{l})) orelse return error.MissingTensor).data);
                lw.qkv_d8_raw = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.qkv.d8", .{l})) orelse return error.MissingTensor).data;
                lw.o_d8_raw = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.o.d8", .{l})) orelse return error.MissingTensor).data;
                if (self.npu) |ctx| {
                    lw.bo_qkv_d8 = try allocCopyBuf(ctx, lw.qkv_d8_raw);
                    lw.bo_o_d8 = try allocCopyBuf(ctx, lw.o_d8_raw);
                }
            }

            lw.gu0_raw = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gu0.iron", .{l})) orelse return error.MissingTensor).data;
            lw.gu1_raw = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gu1.iron", .{l})) orelse return error.MissingTensor).data;
            lw.dn_q4p = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_dn.q4p", .{l})) orelse return error.MissingTensor).data;
            if (self.npu) |ctx| {
                lw.bo_gu0 = try allocCopyBuf(ctx, lw.gu0_raw);
                lw.bo_gu1 = try allocCopyBuf(ctx, lw.gu1_raw);
            }

            self.layers[l] = lw;
            loaded_l += 1;
        }
        if (c_cnt != N_CONV or a_cnt != N_ATTN) return error.InvalidLayerPattern;

        self.conv_state = try a.alloc([CONV_STATE_LEN][HIDDEN]f32, N_CONV);
        self.conv_bx_tree = try a.alloc([DF_B][HIDDEN]f32, N_CONV);
        const kv_elems = N_ATTN * self.max_ctx * KV_DIM;
        if (self.kv_mode == .q8) {
            self.k_cache_q8 = try a.alloc(i8, kv_elems);
            self.k_cache_sc = try a.alloc(f16, kv_elems / 32);
            self.v_cache_q8 = try a.alloc(i8, kv_elems);
            self.v_cache_sc = try a.alloc(f16, kv_elems / 32);
            self.k_cache_f16 = &.{};
            self.v_cache_f16 = &.{};
        } else {
            self.k_cache_f16 = try a.alloc(f16, kv_elems);
            self.v_cache_f16 = try a.alloc(f16, kv_elems);
            self.k_cache_q8 = &.{};
            self.k_cache_sc = &.{};
            self.v_cache_q8 = &.{};
            self.v_cache_sc = &.{};
        }
        self.logits_all = try a.alloc(f32, DF_B * self.vocab_size);
        self.logits = self.logits_all[0..self.vocab_size];
        self.resetState();

        if (readEnvUsize("TRIHELIX_LFM3_VK", 0) != 0 and !vk_gpu.envNoVk()) {
            if (vk_gpu.VkContext.init(a)) |vc| {
                self.vk_ctx = vc;
                self.vk_runner = vk_gpu.VkQ8GemmRunner.init(a, &(self.vk_ctx.?));
                const vr = &(self.vk_runner.?);
                _ = vr.getWeightAddr(self.emb_q8p) catch {};
            } else |_| {}
        }

        const el_s = (nowUs(freq) - t0) / 1_000_000.0;
        const vk_name: []const u8 = if (self.vk_ctx) |*vc| vc.deviceName() else "off";
        const vk_imp: usize = if (self.vk_runner) |*vr| vr.imported_cnt else 0;
        const vk_shd: usize = if (self.vk_runner) |*vr| vr.shadow_cnt else 0;
        printf("[lfm3] Loaded LFM3-1.7B (24L 13-ShortConv/11-Attn, npu={}, b16={}, vk={s}[{d}zc/{d}sh], wht128={}, conv_i4={}, fast_dec={}, KV={s}, T={d}) in {d:.2}s\n", .{
            self.npu != null, self.mexe_b16 != null, vk_name, vk_imp, vk_shd, self.wht128_ffn, self.conv_in_int4, self.fast_cpu_decode, @tagName(self.kv_mode), self.n_threads, el_s,
        });
        return self;
    }

    fn initNpuKernels(self: *Lfm3Engine, ctx: *const hrx.Context, udir: []const u8) !void {
        const a = self.a;
        self.npu = ctx;

        const ep_names = [4][*:0]const u8{ "p6k", "p4k", "f9k", "g12k" };
        var pb: [512]u8 = @splat(0);
        const ps = try std.fmt.bufPrint(pb[0..511], "{s}{c}universal_int4_b4.xclbin", .{ udir, hrx.path_sep });
        pb[ps.len] = 0;
        if (readFileAll(a, @ptrCast(&pb))) |xcl_b4| {
            defer a.free(xcl_b4);
            const b4_files = [4][]const u8{
                "txn_b4_proj_6144x2048.bin",
                "txn_b4_proj_4096x2048.bin",
                "txn_b4_moe_gate_up_and_full_qgkv.bin",
                "txn_b4_gdn_qkvz.bin",
            };
            var txns: [4][]u8 = undefined;
            var specs: [4]hrx.MultiExecutable.EntrySpec = undefined;
            var loaded4: usize = 0;
            var ok4 = true;
            for (0..4) |i| {
                var tb_p: [512]u8 = @splat(0);
                const ts = std.fmt.bufPrint(tb_p[0..511], "{s}{c}{s}", .{ udir, hrx.path_sep, b4_files[i] }) catch {
                    ok4 = false;
                    break;
                };
                tb_p[ts.len] = 0;
                txns[i] = readFileAll(a, @ptrCast(&tb_p)) catch {
                    ok4 = false;
                    break;
                };
                specs[i] = .{ .name = ep_names[i], .txn = txns[i] };
                loaded4 += 1;
            }
            defer for (0..loaded4) |i| a.free(txns[i]);
            if (ok4) {
                if (ctx.loadMultiExecutable(xcl_b4, &specs)) |me4| {
                    self.mexe_b4 = me4;
                    self.bo_b4 = try ctx.allocBuffer(B4_SLOT_I32 * 4);
                    self.bo_c4_4k = try ctx.allocBuffer(((4096 / 8) * C4_SLOT_BF16) * 2);
                    self.bo_c4_6k = try ctx.allocBuffer(((6144 / 8) * C4_SLOT_BF16) * 2);
                    self.bo_c4_9k = try ctx.allocBuffer(((9216 / 8) * C4_SLOT_BF16) * 2);
                    self.bo_c4_12k = try ctx.allocBuffer(((12288 / 8) * C4_SLOT_BF16) * 2);
                } else |_| {}
            }
        } else |_| {}

        // Optional B=16 universal kernels (direct udir, TRIHELIX_UNIV_B16_DIR, or sibling -b16 / ../kernels-b16)
        var b16_env: [512]u8 = undefined;
        var fb_cands: [4][512]u8 = undefined;
        var fb_slices: [4][]const u8 = undefined;
        var n_fb: usize = 0;
        if (hrx.getEnvCompat("TRIHELIX_UNIV_B16_DIR", &b16_env)) |b16_dir| {
            fb_slices[0] = b16_dir;
            n_fb = 1;
        } else {
            fb_slices[0] = udir;
            n_fb = 1;
            if (std.mem.endsWith(u8, udir, "-b4")) {
                const base = udir[0 .. udir.len - 3];
                if (std.fmt.bufPrint(&fb_cands[n_fb], "{s}-b16", .{base})) |s| {
                    fb_slices[n_fb] = s;
                    n_fb += 1;
                } else |_| {}
            }
            for ([_][]const u8{ "kernels-b16", "qwen4-npu-build-univ-b16" }) |sub| {
                if (std.fmt.bufPrint(&fb_cands[n_fb], "{s}{c}..{c}{s}", .{ udir, hrx.path_sep, hrx.path_sep, sub })) |s| {
                    fb_slices[n_fb] = s;
                    n_fb += 1;
                } else |_| {}
            }
        }
        for (fb_slices[0..n_fb]) |b16_dir| {
            var pb16: [512]u8 = @splat(0);
            const ps16 = std.fmt.bufPrint(pb16[0..511], "{s}{c}universal_int4_b16.xclbin", .{ b16_dir, hrx.path_sep }) catch continue;
            pb16[ps16.len] = 0;
            if (readFileAll(a, @ptrCast(&pb16))) |xcl16| {
                defer a.free(xcl16);
                const b16_files = [4][]const u8{
                    "txn_b16_proj_6144x2048.bin",
                    "txn_b16_proj_4096x2048.bin",
                    "txn_b16_moe_gate_up_and_full_qgkv.bin",
                    "txn_b16_gdn_qkvz.bin",
                };
                var t16: [4][]u8 = undefined;
                var sp16: [4]hrx.MultiExecutable.EntrySpec = undefined;
                var loaded16: usize = 0;
                var ok16 = true;
                for (0..4) |i| {
                    var tp: [512]u8 = @splat(0);
                    const ts = std.fmt.bufPrint(tp[0..511], "{s}{c}{s}", .{ b16_dir, hrx.path_sep, b16_files[i] }) catch {
                        ok16 = false;
                        break;
                    };
                    tp[ts.len] = 0;
                    t16[i] = readFileAll(a, @ptrCast(&tp)) catch {
                        ok16 = false;
                        break;
                    };
                    sp16[i] = .{ .name = ep_names[i], .txn = t16[i] };
                    loaded16 += 1;
                }
                defer for (0..loaded16) |i| a.free(t16[i]);
                if (ok16) {
                    if (ctx.loadMultiExecutable(xcl16, &sp16)) |me16| {
                        self.mexe_b16 = me16;
                        self.bo_b16 = try ctx.allocBuffer(B16_SLOT_BYTES);
                        self.bo_b16_aux = try ctx.allocBuffer(B16_SLOT_BYTES);
                        self.bo_c16_4k = try ctx.allocBuffer(((4096 / 8) * C16_SLOT_BF16) * 2);
                        self.bo_c16_6k = try ctx.allocBuffer(((6144 / 8) * C16_SLOT_BF16) * 2);
                        self.bo_c16_9k = try ctx.allocBuffer(((9216 / 8) * C16_SLOT_BF16) * 2);
                        self.bo_c16_12k = try ctx.allocBuffer(((12288 / 8) * C16_SLOT_BF16) * 2);
                        break;
                    } else |_| {}
                }
            } else |_| {}
        }
        if (self.mexe_b4 == null and self.mexe_b16 == null) return error.FileNotFound;
    }

    pub fn deinit(self: *Lfm3Engine) void {
        if (self.lm_q4p.len > 0) self.a.free(self.lm_q4p);
        self.cached_tokens.deinit(self.a);
        self.a.free(self.logits_all);
        if (self.kv_mode == .q8) {
            self.a.free(self.k_cache_q8);
            self.a.free(self.k_cache_sc);
            self.a.free(self.v_cache_q8);
            self.a.free(self.v_cache_sc);
        } else {
            self.a.free(self.k_cache_f16);
            self.a.free(self.v_cache_f16);
        }
        self.a.free(self.conv_bx_tree);
        self.a.free(self.conv_state);
        for (self.layers) |*lw| lw.deinit();
        self.a.free(self.layers);
        if (self.bo_b4) |*b| b.deinit();
        if (self.bo_c4_4k) |*b| b.deinit();
        if (self.bo_c4_6k) |*b| b.deinit();
        if (self.bo_c4_9k) |*b| b.deinit();
        if (self.bo_c4_12k) |*b| b.deinit();
        if (self.bo_b16) |*b| b.deinit();
        if (self.bo_b16_aux) |*b| b.deinit();
        if (self.bo_c16_4k) |*b| b.deinit();
        if (self.bo_c16_6k) |*b| b.deinit();
        if (self.bo_c16_9k) |*b| b.deinit();
        if (self.bo_c16_12k) |*b| b.deinit();
        if (self.mexe_b4) |*m| m.deinit();
        if (self.mexe_b16) |*m| m.deinit();
        if (self.vk_runner) |*vr| vr.deinit();
        if (self.vk_ctx) |*vc| vc.deinit();
        self.pool.deinit();
        self.tok.deinit();
        self.xf.close();
        self.a.destroy(self);
    }

    pub fn resetState(self: *Lfm3Engine) void {
        for (self.conv_state) |*cs| {
            for (cs) |*slot| @memset(slot, 0.0);
        }
        self.cached_tokens.clearRetainingCapacity();
    }

    fn runProjK2048(
        self: *Lfm3Engine,
        use_npu: bool,
        use_b16: bool,
        ep_idx: usize,
        bo_w: ?hrx.Buffer,
        raw_w: []const u8,
        xs_flat: []const f32,
        x_stride: usize,
        out_flat: []f32,
        out_stride: usize,
        B: usize,
        comptime M: usize,
    ) !void {
        if (use_npu) {
            const ctx = self.npu.?;
            if (use_b16) {
                const me = &self.mexe_b16.?;
                const ep = me.entry(ep_idx);
                const bo_c = switch (M) {
                    4096 => &self.bo_c16_4k.?,
                    6144 => &self.bo_c16_6k.?,
                    9216 => &self.bo_c16_9k.?,
                    12288 => &self.bo_c16_12k.?,
                    else => unreachable,
                };
                fillUnivB16Slot(self.bo_b16.?.ptr, M, xs_flat, x_stride, B);
                try self.bo_b16.?.flush();
                const refs = [3]hrx.BufferRef{ bo_w.?.ref(), self.bo_b16.?.ref(), bo_c.ref() };
                try ctx.recordDispatch(&ep, &refs);
                try ctx.synchronize();
                try bo_c.invalidate();
                unpackUnivC16Slot(bo_c.ptr, M, out_stride, B, out_flat);
            } else {
                const me = &self.mexe_b4.?;
                const ep = me.entry(ep_idx);
                const bo_c = switch (M) {
                    4096 => &self.bo_c4_4k.?,
                    6144 => &self.bo_c4_6k.?,
                    9216 => &self.bo_c4_9k.?,
                    12288 => &self.bo_c4_12k.?,
                    else => unreachable,
                };
                var done: usize = 0;
                while (done < B) {
                    const m = @min(MAX_B4, B - done);
                    fillUnivB4(&self.bo_b4.?, HIDDEN, 8, M, m, xs_flat[done * x_stride ..], x_stride);
                    try self.bo_b4.?.flush();
                    const refs = [3]hrx.BufferRef{ bo_w.?.ref(), self.bo_b4.?.ref(), bo_c.ref() };
                    try ctx.recordDispatch(&ep, &refs);
                    try ctx.synchronize();
                    try bo_c.invalidate();
                    unpackUnivC4(bo_c, M, 8, m, out_stride, out_flat[done * out_stride ..]);
                    done += m;
                }
            }
        } else {
            cpuIronMatmulBatch(&self.pool, raw_w, xs_flat, x_stride, out_flat, out_stride, B, M, HIDDEN, 8);
        }
    }

    fn attentionBatchOrTree(
        self: *Lfm3Engine,
        l: usize,
        a_i: usize,
        is_full: bool,
        pos0: usize,
        B: usize,
        parent: ?[]const i8,
        depth: []const u8,
        anc_mask: []const u32,
    ) void {
        const lw = &self.layers[l];
        const active_pairs: usize = if (is_full)
            @min(HEAD_DIM / 2, (@as(usize, @intFromFloat(@round(self.partial_rotary * @as(f32, HEAD_DIM))))) / 2)
        else
            HEAD_DIM / 2;
        const inv_f = if (is_full) &self.inv_freq_full else &self.inv_freq_sliding;
        const layer_base = a_i * self.max_ctx * KV_DIM;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));

        // 1. QK-Norm -> RoPE -> Write K,V to [pos0 .. pos0 + B)
        for (0..B) |t| {
            const qkv = self.qkv_buf[t * QKV_DIM .. (t + 1) * QKV_DIM];
            const q = qkv[0..Q_DIM];
            const k = qkv[Q_DIM .. Q_DIM + KV_DIM];
            const v = qkv[Q_DIM + KV_DIM .. QKV_DIM];
            const qpos = pos0 + depth[t];

            for (0..N_HEADS) |h| {
                const sl = q[h * HEAD_DIM .. (h + 1) * HEAD_DIM];
                q4.rmsNorm(sl, sl, &lw.q_norm, self.rms_eps);
            }
            for (0..N_KV) |h| {
                const sl = k[h * HEAD_DIM .. (h + 1) * HEAD_DIM];
                q4.rmsNorm(sl, sl, &lw.k_norm, self.rms_eps);
            }
            applyRopeNeoxPartial(q, N_HEADS, qpos, inv_f, active_pairs);
            applyRopeNeoxPartial(k, N_KV, qpos, inv_f, active_pairs);

            const kv_off = layer_base + (pos0 + t) * KV_DIM;
            if (self.kv_mode == .q8) {
                const sc_off = kv_off / 32;
                kv_cache.quantizeF32ToQ8Block32(self.k_cache_q8[kv_off..][0..KV_DIM], self.k_cache_sc[sc_off..][0 .. KV_DIM / 32], k);
                kv_cache.quantizeF32ToQ8Block32(self.v_cache_q8[kv_off..][0..KV_DIM], self.v_cache_sc[sc_off..][0 .. KV_DIM / 32], v);
            } else {
                q4.storeF32ToF16(self.k_cache_f16[kv_off..][0..KV_DIM], k);
                q4.storeF32ToF16(self.v_cache_f16[kv_off..][0..KV_DIM], v);
            }
        }

        // 2. Attention across committed history + tree ancestors (flattened B * N_HEADS across threads)
        const Ctx = struct {
            eng: *Lfm3Engine,
            layer_base: usize,
            pos0: usize,
            is_full: bool,
            is_tree: bool,
            anc_mask: []const u32,
            depth: []const u8,
            scale: f32,
            gate_w: []const f32,
            fn flushBlock(
                cc: *const @This(),
                kv_h: usize,
                dst_h: []f32,
                mr: *f32,
                lr: *f32,
                scs: []const f32,
                sls: []const usize,
                cnt: usize,
            ) void {
                if (cnt == 0) return;
                var bmax = scs[0];
                for (1..cnt) |j| {
                    if (scs[j] > bmax) bmax = scs[j];
                }
                const m_new = @max(mr.*, bmax);
                if (lr.* > 0.0 and m_new > mr.*) {
                    const alpha: V16 = @splat(@exp(mr.* - m_new));
                    lr.* *= alpha[0];
                    var d: usize = 0;
                    while (d < HEAD_DIM) : (d += 16) {
                        dst_h[d..][0..16].* = @as(V16, dst_h[d..][0..16].*) * alpha;
                    }
                }
                mr.* = m_new;
                for (0..cnt) |j| {
                    const w = @exp(scs[j] - mr.*);
                    lr.* += w;
                    const v_off = cc.layer_base + sls[j] * KV_DIM + kv_h * HEAD_DIM;
                    if (cc.eng.kv_mode == .q8) {
                        kv_cache.axpyQ8_32Batch(1, .{w}, cc.eng.v_cache_q8[v_off..][0..HEAD_DIM], cc.eng.v_cache_sc[v_off / 32 ..][0..HEAD_DIM / 32], .{dst_h});
                    } else {
                        q4.axpyF16Batch(1, .{dst_h}, .{w}, cc.eng.v_cache_f16[v_off..][0..HEAD_DIM]);
                    }
                }
            }
            fn run(idx0: usize, idx1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                const sc_per_head = HEAD_DIM / 32;
                for (idx0..idx1) |idx| {
                    const t = idx / N_HEADS;
                    const hd = idx % N_HEADS;
                    const kvh = hd / N_GQA;
                    const qpos = c.pos0 + c.depth[t];
                    const lo: usize = if (c.is_full) 0 else if (qpos >= c.eng.sliding_window) qpos - (c.eng.sliding_window - 1) else 0;
                    const qh = c.eng.qkv_buf[t * QKV_DIM + hd * HEAD_DIM ..][0..HEAD_DIM];
                    const xn_t = c.eng.xn_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                    const out_h = c.eng.attn_buf[t * HIDDEN + hd * HEAD_DIM ..][0..HEAD_DIM];
                    @memset(out_h, 0.0);

                    var m_run: f32 = -std.math.inf(f32);
                    var l_run: f32 = 0.0;
                    var scores: [64]f32 = undefined;
                    var slots: [64]usize = undefined;
                    var cnt: usize = 0;

                    const hist_end = if (c.is_tree) c.pos0 else (c.pos0 + t + 1);
                    if (lo < hist_end) {
                        var p = lo;
                        while (p < hist_end) : (p += 1) {
                            const k_off = c.layer_base + p * KV_DIM + kvh * HEAD_DIM;
                            const dot: f32 = if (c.eng.kv_mode == .q8)
                                kv_cache.dotF32Q8_32(qh, c.eng.k_cache_q8[k_off..][0..HEAD_DIM], c.eng.k_cache_sc[k_off / 32 ..][0..sc_per_head])
                            else
                                q4.dotF32F16(qh, c.eng.k_cache_f16[k_off..][0..HEAD_DIM]);
                            scores[cnt] = dot * c.scale;
                            slots[cnt] = p;
                            cnt += 1;
                            if (cnt == 64) {
                                c.flushBlock(kvh, out_h, &m_run, &l_run, &scores, &slots, cnt);
                                cnt = 0;
                            }
                        }
                    }
                    if (c.is_tree) {
                        const mask_t = c.anc_mask[t];
                        for (0..t + 1) |j| {
                            if ((mask_t & (@as(u32, 1) << @intCast(j))) == 0) continue;
                            if (c.pos0 + c.depth[j] < lo) continue;
                            const p = c.pos0 + j;
                            const k_off = c.layer_base + p * KV_DIM + kvh * HEAD_DIM;
                            const dot: f32 = if (c.eng.kv_mode == .q8)
                                kv_cache.dotF32Q8_32(qh, c.eng.k_cache_q8[k_off..][0..HEAD_DIM], c.eng.k_cache_sc[k_off / 32 ..][0..sc_per_head])
                            else
                                q4.dotF32F16(qh, c.eng.k_cache_f16[k_off..][0..HEAD_DIM]);
                            scores[cnt] = dot * c.scale;
                            slots[cnt] = p;
                            cnt += 1;
                            if (cnt == 64) {
                                c.flushBlock(kvh, out_h, &m_run, &l_run, &scores, &slots, cnt);
                                cnt = 0;
                            }
                        }
                    }
                    c.flushBlock(kvh, out_h, &m_run, &l_run, &scores, &slots, cnt);

                    const g_row = c.gate_w[hd * HIDDEN .. (hd + 1) * HIDDEN];
                    var gacc: V16 = @splat(0.0);
                    var gi: usize = 0;
                    while (gi < HIDDEN) : (gi += 16) {
                        const x16: V16 = xn_t[gi..][0..16].*;
                        const w16: V16 = g_row[gi..][0..16].*;
                        gacc = @mulAdd(V16, x16, w16, gacc);
                    }
                    const gdot = std.math.clamp(@reduce(.Add, gacc), -60.0, 60.0);
                    const gsig = 1.0 / (1.0 + @exp(-gdot));
                    if (l_run > 0.0) {
                        const sc_v: V16 = @splat(gsig / l_run);
                        var d: usize = 0;
                        while (d < HEAD_DIM) : (d += 16) {
                            out_h[d..][0..16].* = @as(V16, out_h[d..][0..16].*) * sc_v;
                        }
                    }
                }
            }
        };
        const ctx = Ctx{
            .eng = self,
            .layer_base = layer_base,
            .pos0 = pos0,
            .is_full = is_full,
            .is_tree = (parent != null),
            .anc_mask = anc_mask,
            .depth = depth,
            .scale = scale,
            .gate_w = &lw.gate_proj,
        };
        self.pool.parallelForStep(B * N_HEADS, 2, Ctx.run, @ptrCast(&ctx));
    }

    pub fn resetProf(self: *Lfm3Engine) void {
        self.prof_v_rounds = 0;
        self.prof_v_npu_op_us = 0.0;
        self.prof_v_conv_attn_us = 0.0;
        self.prof_v_npu_ffn_us = 0.0;
        self.prof_v_swiglu_us = 0.0;
        self.prof_v_w2_us = 0.0;
        self.prof_v_lm_us = 0.0;
        self.prof_v_misc_us = 0.0;
        self.prof_d_rounds = 0;
        self.prof_d_layers_us = 0.0;
        self.prof_d_lm_us = 0.0;
        self.prof_d_tree_us = 0.0;
    }

    pub fn printProf(self: *const Lfm3Engine, label: []const u8) void {
        if (!self.prof_enabled or self.prof_v_rounds == 0) return;
        const vr: f64 = @floatFromInt(self.prof_v_rounds);
        const dr: f64 = if (self.prof_d_rounds > 0) @floatFromInt(self.prof_d_rounds) else 1.0;
        printf("    [prof:{s}] verify/rnd (n={d}): npu_op={d:.1}ms conv_attn={d:.1}ms npu_ffn={d:.1}ms swiglu={d:.1}ms w2={d:.1}ms lm={d:.1}ms misc={d:.1}ms | draft/rnd: layers={d:.1}ms dvocab_lm={d:.1}ms tree={d:.1}ms\n", .{
            label,
            self.prof_v_rounds,
            self.prof_v_npu_op_us / 1000.0 / vr,
            self.prof_v_conv_attn_us / 1000.0 / vr,
            self.prof_v_npu_ffn_us / 1000.0 / vr,
            self.prof_v_swiglu_us / 1000.0 / vr,
            self.prof_v_w2_us / 1000.0 / vr,
            self.prof_v_lm_us / 1000.0 / vr,
            self.prof_v_misc_us / 1000.0 / vr,
            self.prof_d_layers_us / 1000.0 / dr,
            self.prof_d_lm_us / 1000.0 / dr,
            self.prof_d_tree_us / 1000.0 / dr,
        });
    }

    pub fn forwardChunkOrTree(
        self: *Lfm3Engine,
        tok_ids: []const u32,
        pos0: usize,
        parent_opt: ?[]const i8,
        depth_opt: ?[]const u8,
        anc_mask_opt: ?[]const u32,
        logits_mode: enum { none, last_only, all_rows },
    ) !void {
        const B = tok_ids.len;
        if (B == 0 or B > DF_B) return error.InvalidBatchSize;
        if (pos0 + B > self.max_ctx) return error.ContextOverflow;

        var seq_parent: [DF_B]i8 = undefined;
        var seq_depth: [DF_B]u8 = undefined;
        var seq_mask: [DF_B]u32 = undefined;
        if (parent_opt == null) {
            for (0..B) |t| {
                seq_parent[t] = if (t == 0) -1 else @intCast(t - 1);
                seq_depth[t] = @intCast(t);
                seq_mask[t] = if (t < 31) (@as(u32, 1) << @intCast(t + 1)) - 1 else std.math.maxInt(u32);
            }
        }
        const parent = parent_opt orelse seq_parent[0..B];
        const depth = depth_opt orelse seq_depth[0..B];
        const anc_mask = anc_mask_opt orelse seq_mask[0..B];

        // 1. Lookup tied Q8_BF16 embeddings
        for (0..B) |t| {
            lookupQ8pRow(self.emb_q8p, self.vocab_size, HIDDEN, tok_ids[t], self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN]);
        }

        const use_npu = (self.npu != null) and !(self.fast_cpu_decode and B == 1);
        const use_b16 = (use_npu and self.mexe_b16 != null and (B > MAX_B4 or self.mexe_b4 == null));
        const do_prof = self.prof_enabled and logits_mode == .all_rows;
        if (do_prof) self.prof_v_rounds += 1;

        var wq_q: [DF_B][FFN_DIM]i8 = undefined;
        var wq_dx: [DF_B][FFN_DIM / 32]f32 = undefined;
        var wq_b: [DF_B][FFN_DIM / 32]f32 = undefined;
        var qxs_w2: [DF_B]q4.QuantXQ8Ref = undefined;
        var outs_w2: [DF_B][]f32 = undefined;

        for (0..N_LAYERS) |l| {
            const lw = &self.layers[l];
            const tp0 = if (do_prof) nowUs(self.freq) else 0.0;

            // A. Operator RMSNorm
            for (0..B) |t| {
                q4.rmsNorm(self.xn_buf[t * HIDDEN .. (t + 1) * HIDDEN], self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN], &lw.op_norm, self.rms_eps);
            }
            const tp1 = if (do_prof) nowUs(self.freq) else 0.0;
            if (do_prof) self.prof_v_misc_us += tp1 - tp0;

            if (lw.kind == .conv) {
                const c_i = self.conv_idx[l];
                if (self.conv_in_int4) {
                    for (0..B) |t| {
                        const xt = self.xn_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                        var cb: usize = 0;
                        while (cb < HIDDEN) : (cb += 128) q4.fwht128(xt[cb..][0..128]);
                    }
                    try self.runProjK2048(use_npu, use_b16, 0, lw.bo_conv_in, lw.conv_in_raw, &self.xn_buf, HIDDEN, &self.cin_buf, 6144, B, 6144);
                    for (0..B) |t| {
                        const bcx = self.cin_buf[t * 6144 .. (t + 1) * 6144];
                        const bx_dst = &self.conv_bx_tree[c_i][t];
                        const c_dst = &self.conv_c_tree[t];
                        var i: usize = 0;
                        while (i < HIDDEN) : (i += 16) {
                            const bv: V16 = bcx[i..][0..16].*;
                            const cv: V16 = bcx[HIDDEN + i ..][0..16].*;
                            const xv: V16 = bcx[2 * HIDDEN + i ..][0..16].*;
                            bx_dst[i..][0..16].* = bv * xv;
                            c_dst[i..][0..16].* = cv;
                        }
                    }
                } else {
                    try self.runProjK2048(use_npu, use_b16, 3, lw.bo_conv_in, lw.conv_in_raw, &self.xn_buf, HIDDEN, &self.cin_buf, 12288, B, 12288);
                    for (0..B) |t| {
                        const raw = self.cin_buf[t * 12288 .. (t + 1) * 12288];
                        const bx_dst = &self.conv_bx_tree[c_i][t];
                        const c_dst = &self.conv_c_tree[t];
                        var i: usize = 0;
                        while (i < HIDDEN) : (i += 16) {
                            const bv: V16 = @as(V16, raw[i..][0..16].*) + @as(V16, raw[6144 + i ..][0..16].*);
                            const cv: V16 = @as(V16, raw[HIDDEN + i ..][0..16].*) + @as(V16, raw[6144 + HIDDEN + i ..][0..16].*);
                            const xv: V16 = @as(V16, raw[2 * HIDDEN + i ..][0..16].*) + @as(V16, raw[6144 + 2 * HIDDEN + i ..][0..16].*);
                            bx_dst[i..][0..16].* = bv * xv;
                            c_dst[i..][0..16].* = cv;
                        }
                    }
                }
                const tp2 = if (do_prof) nowUs(self.freq) else 0.0;
                if (do_prof) self.prof_v_npu_op_us += tp2 - tp1;

                shortConvStepTree(&lw.conv_w_t, &self.conv_state[c_i], self.conv_bx_tree[c_i][0..B], self.conv_c_tree[0..B], parent, &self.xn_buf, HIDDEN);
                if (parent_opt == null) {
                    var chain_rows: [DF_B]usize = undefined;
                    for (0..B) |r| chain_rows[r] = r;
                    commitShortConvPath(&self.conv_state[c_i], self.conv_bx_tree[c_i][0..B], chain_rows[0..B]);
                }
                const tp3 = if (do_prof) nowUs(self.freq) else 0.0;
                if (do_prof) self.prof_v_conv_attn_us += tp3 - tp2;

                try self.runProjK2048(use_npu, use_b16, 1, lw.bo_conv_out_d8, lw.conv_out_d8_raw, &self.xn_buf, HIDDEN, &self.cout_buf, 4096, B, 4096);
                for (0..B) |t| {
                    const raw = self.cout_buf[t * 4096 .. (t + 1) * 4096];
                    const dst = self.xn_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                    var i: usize = 0;
                    while (i < HIDDEN) : (i += 16) {
                        dst[i..][0..16].* = @as(V16, raw[i..][0..16].*) + @as(V16, raw[HIDDEN + i ..][0..16].*);
                    }
                }
                const tp4 = if (do_prof) nowUs(self.freq) else 0.0;
                if (do_prof) self.prof_v_npu_op_us += tp4 - tp3;
            } else {
                const a_i = self.attn_idx[l];
                const is_full = (lw.kind == .full_attn);
                try self.runProjK2048(use_npu, use_b16, 0, lw.bo_qkv_d8, lw.qkv_d8_raw, &self.xn_buf, HIDDEN, &self.qkv_raw_buf, 6144, B, 6144);
                for (0..B) |t| {
                    const raw = self.qkv_raw_buf[t * 6144 .. (t + 1) * 6144];
                    const dst = self.qkv_buf[t * QKV_DIM .. (t + 1) * QKV_DIM];
                    var i: usize = 0;
                    while (i < QKV_DIM) : (i += 16) {
                        dst[i..][0..16].* = @as(V16, raw[i..][0..16].*) + @as(V16, raw[QKV_DIM + i ..][0..16].*);
                    }
                }
                const tp2 = if (do_prof) nowUs(self.freq) else 0.0;
                if (do_prof) self.prof_v_npu_op_us += tp2 - tp1;

                self.attentionBatchOrTree(l, a_i, is_full, pos0, B, parent_opt, depth, anc_mask);
                const tp3 = if (do_prof) nowUs(self.freq) else 0.0;
                if (do_prof) self.prof_v_conv_attn_us += tp3 - tp2;

                try self.runProjK2048(use_npu, use_b16, 1, lw.bo_o_d8, lw.o_d8_raw, &self.attn_buf, HIDDEN, &self.o_raw_buf, 4096, B, 4096);
                for (0..B) |t| {
                    const raw = self.o_raw_buf[t * 4096 .. (t + 1) * 4096];
                    const dst = self.xn_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                    var i: usize = 0;
                    while (i < HIDDEN) : (i += 16) {
                        dst[i..][0..16].* = @as(V16, raw[i..][0..16].*) + @as(V16, raw[HIDDEN + i ..][0..16].*);
                    }
                }
                const tp4 = if (do_prof) nowUs(self.freq) else 0.0;
                if (do_prof) self.prof_v_npu_op_us += tp4 - tp3;
            }

            const tp5 = if (do_prof) nowUs(self.freq) else 0.0;
            // Sandwich post_op_norm + residual
            for (0..B) |t| {
                const op_n = self.xn_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                q4.rmsNorm(op_n, op_n, &lw.post_op_norm, self.rms_eps);
                const x_t = self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                var i: usize = 0;
                while (i < HIDDEN) : (i += 16) {
                    x_t[i..][0..16].* = @as(V16, x_t[i..][0..16].*) + @as(V16, op_n[i..][0..16].*);
                }
            }

            // B. FFN Norm (+ WHT-128) -> gu0 (9216x2048) + gu1 (6144x2048)
            for (0..B) |t| {
                const fn_t = self.xn_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                q4.rmsNorm(fn_t, self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN], &lw.ffn_norm, self.rms_eps);
                if (self.wht128_ffn) {
                    var cb: usize = 0;
                    while (cb < HIDDEN) : (cb += 128) q4.fwht128(fn_t[cb..][0..128]);
                }
            }
            const tp6 = if (do_prof) nowUs(self.freq) else 0.0;
            if (do_prof) self.prof_v_misc_us += tp6 - tp5;
            if (use_b16) {
                const ctx = self.npu.?;
                const me = &self.mexe_b16.?;
                const ep_f9k = me.entry(2);
                const ep_p6k = me.entry(0);
                fillUnivB16Slot(self.bo_b16.?.ptr, 9216, &self.xn_buf, HIDDEN, B);
                @memcpy(self.bo_b16_aux.?.bytes(), self.bo_b16.?.bytes());
                @as([*]i32, @ptrCast(@alignCast(self.bo_b16_aux.?.ptr)))[2] = (6144 / 32) / 8;
                try self.bo_b16.?.flush();
                try self.bo_b16_aux.?.flush();
                const r0 = [3]hrx.BufferRef{ lw.bo_gu0.?.ref(), self.bo_b16.?.ref(), self.bo_c16_9k.?.ref() };
                const r1 = [3]hrx.BufferRef{ lw.bo_gu1.?.ref(), self.bo_b16_aux.?.ref(), self.bo_c16_6k.?.ref() };
                try ctx.recordDispatch(&ep_f9k, &r0);
                try ctx.recordDispatch(&ep_p6k, &r1);
                try ctx.synchronize();
                try self.bo_c16_9k.?.invalidate();
                try self.bo_c16_6k.?.invalidate();
                unpackUnivC16Slot(self.bo_c16_9k.?.ptr, 9216, 9216, B, &self.gu0_buf);
                unpackUnivC16Slot(self.bo_c16_6k.?.ptr, 6144, 6144, B, &self.gu1_buf);
            } else if (!use_npu) {
                cpuIronMatmulBatch2(&self.pool, lw.gu0_raw, &self.gu0_buf, 9216, 9216, lw.gu1_raw, &self.gu1_buf, 6144, 6144, &self.xn_buf, HIDDEN, B, HIDDEN, 8);
            } else {
                try self.runProjK2048(use_npu, use_b16, 2, lw.bo_gu0, lw.gu0_raw, &self.xn_buf, HIDDEN, &self.gu0_buf, 9216, B, 9216);
                try self.runProjK2048(use_npu, use_b16, 0, lw.bo_gu1, lw.gu1_raw, &self.xn_buf, HIDDEN, &self.gu1_buf, 6144, B, 6144);
            }
            const tp7 = if (do_prof) nowUs(self.freq) else 0.0;
            if (do_prof) self.prof_v_npu_ffn_us += tp7 - tp6;

            // C. Parallel AVX-512 SwiGLU + WHT-128 + Q8 quant + Single-Read Planar Q4_BF16 w2
            const SwiCtx = struct {
                eng: *Lfm3Engine,
                need_q8: bool,
                wq_q: *[DF_B][FFN_DIM]i8,
                wq_dx: *[DF_B][FFN_DIM / 32]f32,
                wq_b: *[DF_B][FFN_DIM / 32]f32,
                qxs_w2: *[DF_B]q4.QuantXQ8Ref,
                outs_w2: *[DF_B][]f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (t0..t1) |t| {
                        const g0 = c.eng.gu0_buf[t * 9216 .. (t + 1) * 9216];
                        const g1 = c.eng.gu1_buf[t * 6144 .. (t + 1) * 6144];
                        const w1_s = g0[0..FFN_DIM];
                        const w3_lo = g0[FFN_DIM..9216];
                        const mid = &c.eng.mid_buf[t];
                        var i: usize = 0;
                        while (i < 1536) : (i += 16) {
                            mid[i..][0..16].* = fastSiluMulV16(w1_s[i..][0..16].*, w3_lo[i..][0..16].*);
                        }
                        i = 0;
                        while (i < 6144) : (i += 16) {
                            const idx = 1536 + i;
                            mid[idx..][0..16].* = fastSiluMulV16(w1_s[idx..][0..16].*, g1[i..][0..16].*);
                        }
                        if (c.eng.wht128_ffn) {
                            var cb: usize = 0;
                            while (cb < FFN_DIM) : (cb += 128) q4.fwht128(mid[cb..][0..128]);
                        }
                        if (c.need_q8) {
                            c.qxs_w2[t] = q4.quantizeXQ8(mid, &c.wq_q[t], &c.wq_dx[t], &c.wq_b[t]);
                            c.outs_w2[t] = &c.eng.dn_buf[t];
                        }
                    }
                }
            };
            const sw_ctx = SwiCtx{ .eng = self, .need_q8 = true, .wq_q = &wq_q, .wq_dx = &wq_dx, .wq_b = &wq_b, .qxs_w2 = &qxs_w2, .outs_w2 = &outs_w2 };
            if (B > 1) {
                self.pool.parallelForStep(B, 1, SwiCtx.run, @ptrCast(&sw_ctx));
            } else {
                SwiCtx.run(0, 1, @ptrCast(&sw_ctx));
            }
            const tp8 = if (do_prof) nowUs(self.freq) else 0.0;
            if (do_prof) self.prof_v_swiglu_us += tp8 - tp7;
            matmulQ4PlanarSingleRead(FFN_DIM, &self.pool, lw.dn_q4p, HIDDEN, qxs_w2[0..B], outs_w2[0..B]);
            const tp9 = if (do_prof) nowUs(self.freq) else 0.0;
            if (do_prof) self.prof_v_w2_us += tp9 - tp8;

            // D. Sandwich post_ffn_norm + residual + optional DFlash2 tap capture
            for (0..B) |t| {
                const dn_t = &self.dn_buf[t];
                q4.rmsNorm(dn_t, dn_t, &lw.post_ffn_norm, self.rms_eps);
                const x_t = self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                var i: usize = 0;
                while (i < HIDDEN) : (i += 16) {
                    x_t[i..][0..16].* = @as(V16, x_t[i..][0..16].*) + @as(V16, dn_t[i..][0..16].*);
                }
            }
            if (self.capture_taps) {
                for (self.tap_layers, 0..) |tl, s| {
                    if (tl == l) {
                        for (0..B) |t| {
                            @memcpy(self.taps_tree[t][s * HIDDEN .. (s + 1) * HIDDEN], self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN]);
                        }
                    }
                }
            }
            const tp10 = if (do_prof) nowUs(self.freq) else 0.0;
            if (do_prof) self.prof_v_misc_us += tp10 - tp9;
        }

        // 2. Final embedding_norm + Batched LM Head
        switch (logits_mode) {
            .none => {},
            .last_only => {
                const last_x = self.x_buf[(B - 1) * HIDDEN .. B * HIDDEN];
                q4.rmsNorm(self.xn_buf[0..HIDDEN], last_x, &self.emb_norm, self.rms_eps);
                const qx = q4.quantizeXQ8(self.xn_buf[0..HIDDEN], wq_q[0][0..HIDDEN], wq_dx[0][0 .. HIDDEN / 32], wq_b[0][0 .. HIDDEN / 32]);
                if (self.lm_q4_topk > 0 and self.lm_q4p.len > 0) {
                    c3.matvecQ4Planar(HIDDEN, false, &self.pool, self.lm_q4p, self.vocab_size, qx, self.logits, false, 1.0);
                    self.rescoreRowQ8(self.logits, qx, self.lm_q4_topk);
                } else {
                    c3.matvecQ8Planar(HIDDEN, &self.pool, self.emb_q8p, self.vocab_size, qx, self.logits, false);
                }
            },
            .all_rows => {
                const tp_lm0 = if (do_prof) nowUs(self.freq) else 0.0;
                var qxs_lm: [DF_B]q4.QuantXQ8Ref = undefined;
                var outs_lm: [DF_B][]f32 = undefined;
                for (0..B) |t| {
                    const xn = self.xn_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                    q4.rmsNorm(xn, self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN], &self.emb_norm, self.rms_eps);
                    qxs_lm[t] = q4.quantizeXQ8(xn, wq_q[t][0..HIDDEN], wq_dx[t][0 .. HIDDEN / 32], wq_b[t][0 .. HIDDEN / 32]);
                    outs_lm[t] = self.logits_all[t * self.vocab_size .. (t + 1) * self.vocab_size];
                }
                if (self.vk_runner != null and B >= 2) {
                    // Concurrent iGPU (62.5%) || Zen 5 CPU (37.5%) on 128K LM head!
                    const m_vk: usize = ((self.vocab_size * 5) / 8) & ~@as(usize, 63);
                    const vr = &(self.vk_runner.?);
                    try vr.beginGemmSplitAsync(&self.pool, .q8_planar, self.emb_q8p, &self.xn_buf, self.vocab_size, 0, m_vk, B, HIDDEN);
                    matmulQ8PlanarRange(HIDDEN, &self.pool, self.emb_q8p, self.vocab_size, m_vk, self.vocab_size, qxs_lm[0..B], outs_lm[0..B]);
                    try vr.finishGemmSplit(self.logits_all, self.vocab_size, 0, m_vk, B, false);
                } else {
                    // At B=16 (compute-bound), direct Q8_BF16 beats Q4_BF16 by ~25% (7.7ms vs 9.7ms, zero nibble unpack);
                    // Q4->Q8 Top-128 wins at B=1 (.last_only AR decode, bandwidth-bound: +5.6% AR speedup!).
                    matmulQ8PlanarSingleRead(HIDDEN, &self.pool, self.emb_q8p, self.vocab_size, qxs_lm[0..B], outs_lm[0..B]);
                }
                if (do_prof) self.prof_v_lm_us += nowUs(self.freq) - tp_lm0;
            },
        }
    }

    /// Stage-2 exact `Q8_BF16` rescoring of the top-`topk` coarse `Q4_BF16` logits in `logits_row`.
    fn rescoreRowQ8(self: *const Lfm3Engine, logits_row: []f32, qx: q4.QuantXQ8Ref, topk_in: usize) void {
        const topk = @min(topk_in, 512);
        var top_id: [512]u32 = @splat(0);
        var top_val: [512]f32 = @splat(-std.math.inf(f32));
        var mv: f32 = -std.math.inf(f32);
        var mi: usize = 0;
        for (logits_row[0..self.vocab_size], 0..) |v, row| {
            if (v <= mv) continue;
            top_id[mi] = @intCast(row);
            top_val[mi] = v;
            mv = top_val[0];
            mi = 0;
            for (1..topk) |i| {
                if (top_val[i] < mv) {
                    mv = top_val[i];
                    mi = i;
                }
            }
        }
        for (0..topk) |i| {
            const vid = top_id[i];
            logits_row[vid] = c3.dotQ8PlanarRow(HIDDEN, self.emb_q8p, self.vocab_size, vid, qx);
        }
    }

    pub fn commitTreePath(self: *Lfm3Engine, pos0: usize, path_rows: []const usize) void {
        const k = path_rows.len;
        if (k == 0) return;
        for (0..N_CONV) |c_i| {
            commitShortConvPath(&self.conv_state[c_i], &self.conv_bx_tree[c_i], path_rows);
        }
        for (0..N_ATTN) |a_i| {
            const layer_base = a_i * self.max_ctx * KV_DIM;
            for (path_rows, 0..) |src_r, step| {
                if (src_r == step) continue; // already in exact slot pos0 + step!
                const src_kv = layer_base + (pos0 + src_r) * KV_DIM;
                const dst_kv = layer_base + (pos0 + step) * KV_DIM;
                if (self.kv_mode == .q8) {
                    @memcpy(self.k_cache_q8[dst_kv..][0..KV_DIM], self.k_cache_q8[src_kv..][0..KV_DIM]);
                    @memcpy(self.v_cache_q8[dst_kv..][0..KV_DIM], self.v_cache_q8[src_kv..][0..KV_DIM]);
                    @memcpy(self.k_cache_sc[dst_kv / 32 ..][0 .. KV_DIM / 32], self.k_cache_sc[src_kv / 32 ..][0 .. KV_DIM / 32]);
                    @memcpy(self.v_cache_sc[dst_kv / 32 ..][0 .. KV_DIM / 32], self.v_cache_sc[src_kv / 32 ..][0 .. KV_DIM / 32]);
                } else {
                    @memcpy(self.k_cache_f16[dst_kv..][0..KV_DIM], self.k_cache_f16[src_kv..][0..KV_DIM]);
                    @memcpy(self.v_cache_f16[dst_kv..][0..KV_DIM], self.v_cache_f16[src_kv..][0..KV_DIM]);
                }
            }
        }
    }

    pub fn argmaxRow(self: *const Lfm3Engine, row: usize) u32 {
        const ls = self.logits_all[row * self.vocab_size .. (row + 1) * self.vocab_size];
        var best_id: usize = 0;
        var best_v: f32 = ls[0];
        for (1..ls.len) |i| {
            if (ls[i] > best_v) {
                best_v = ls[i];
                best_id = i;
            }
        }
        return @intCast(best_id);
    }

    fn sampleRow(self: *const Lfm3Engine, row: usize, recent: []const u32, sp: sampling.SamplingParams, rng: std.Random) u32 {
        if (sp.isPureGreedy()) return self.argmaxRow(row);
        const ls = self.logits_all[row * self.vocab_size .. (row + 1) * self.vocab_size];
        var top = sampling.TopK32{};
        for (0..self.vocab_size) |i| top.push(ls[i], @intCast(i));
        return sampling.sampleTopK32(&top, recent, sp, rng);
    }

    pub fn generate(
        self: *Lfm3Engine,
        prompt_ids: []const u32,
        max_tokens: usize,
        sp: sampling.SamplingParams,
        dflash_opt: ?*Lfm3DFlash2,
        df_state_opt: ?*Lfm3DFlash2State,
        user_ctx: *anyopaque,
        comptime on_token: fn (*anyopaque, u32, []const u8) bool,
    ) !GenerateStats {
        var gs = GenerateStats{ .prompt_tokens = prompt_ids.len };
        if (prompt_ids.len == 0 or max_tokens == 0) return gs;

        // Reuse exact multi-turn prefix KV + ShortConv + DFlash2 state when prompt extends cached_tokens
        var lcp: usize = 0;
        const can_reuse = self.cached_tokens.items.len > 0 and
            prompt_ids.len > self.cached_tokens.items.len and
            std.mem.eql(u32, prompt_ids[0..self.cached_tokens.items.len], self.cached_tokens.items) and
            (dflash_opt == null or (df_state_opt != null and df_state_opt.?.valid_end == self.cached_tokens.items.len));
        if (can_reuse) {
            lcp = self.cached_tokens.items.len;
            gs.cached_tokens = lcp;
            if (dflash_opt) |df| {
                self.capture_taps = true;
                self.tap_layers = df.target_layers;
            } else {
                self.capture_taps = false;
            }
        } else {
            self.resetState();
            if (dflash_opt) |df| {
                self.capture_taps = true;
                self.tap_layers = df.target_layers;
                if (df_state_opt) |ds| ds.reset();
            } else {
                self.capture_taps = false;
            }
        }

        const t_pf0 = nowUs(self.freq);
        var pos: usize = lcp;
        const chunk_max: usize = if (self.npu != null and self.mexe_b16 == null) 4 else 16;
        while (pos < prompt_ids.len) {
            const take = @min(chunk_max, prompt_ids.len - pos);
            const is_last = (pos + take == prompt_ids.len);
            try self.forwardChunkOrTree(prompt_ids[pos .. pos + take], pos, null, null, null, if (is_last) .last_only else .none);
            if (dflash_opt) |df| {
                if (df_state_opt) |ds| {
                    df.injectCommitted(&self.pool, ds, self.taps_tree[0..take], pos);
                }
            }
            try self.cached_tokens.appendSlice(self.a, prompt_ids[pos .. pos + take]);
            pos += take;
        }
        gs.prefill_ms = (nowUs(self.freq) - t_pf0) / 1000.0;

        var rng = std.Random.DefaultPrng.init(@as(u64, @truncate(@as(u96, @bitCast(std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .awake).nanoseconds)))) ^ 0x9E3779B97F4A7C15);
        var hist: std.ArrayList(u32) = .empty;
        defer hist.deinit(self.a);

        var anchor = self.sampleRow(0, hist.items, sp, rng.random());
        const t_dec0 = nowUs(self.freq);

        if (dflash_opt != null and df_state_opt != null and !sp.no_drafts) {
            const df = dflash_opt.?;
            const ds = df_state_opt.?;
            const pure_greedy = sp.isPureGreedy();
            const adaptive_park = readEnvUsize("TRIHELIX_LFM3_ADAPTIVE_PARK", 1) != 0;
            var parked = false;
            var tree: DFlash2Tree = undefined;
            var path_rows: [DF_B]usize = undefined;
            var round_toks: [DF_B]u32 = undefined;
            var recent_buf: [256 + DF_B]u32 = undefined;

            while (gs.gen_tokens < max_tokens and pos + DF_B <= self.max_ctx) {
                if (parked) {
                    if (anchor == self.eos_id or anchor == self.eot_id) {
                        try self.forwardChunkOrTree(&.{anchor}, pos, null, null, null, .none);
                        df.injectCommitted(&self.pool, ds, self.taps_tree[0..1], pos);
                        try self.cached_tokens.append(self.a, anchor);
                        pos += 1;
                        break;
                    }
                    try hist.append(self.a, anchor);
                    gs.gen_tokens += 1;
                    if (!on_token(user_ctx, anchor, self.tok.decodeToken(anchor))) {
                        gs.cancelled = true;
                        break;
                    }
                    if (gs.gen_tokens >= max_tokens) break;
                    try self.forwardChunkOrTree(&.{anchor}, pos, null, null, null, .last_only);
                    df.injectCommitted(&self.pool, ds, self.taps_tree[0..1], pos);
                    try self.cached_tokens.append(self.a, anchor);
                    pos += 1;
                    anchor = self.sampleRow(0, hist.items, sp, rng.random());
                    continue;
                }
                const t_dr0 = nowUs(self.freq);
                try df.proposeTree(&self.pool, self, ds, anchor, &tree);
                gs.draft_ms += (nowUs(self.freq) - t_dr0) / 1000.0;

                const t_vr0 = nowUs(self.freq);
                try self.forwardChunkOrTree(
                    tree.toks[0..tree.len],
                    pos,
                    tree.parent[0..tree.len],
                    tree.depth[0..tree.len],
                    tree.anc_mask[0..tree.len],
                    .all_rows,
                );
                gs.verify_ms += (nowUs(self.freq) - t_vr0) / 1000.0;

                var cur: usize = 0;
                var n_path: usize = 1;
                path_rows[0] = 0;
                round_toks[0] = tree.toks[0];
                var bonus_tok: u32 = 0;
                while (true) {
                    const want: u32 = if (pure_greedy)
                        self.argmaxRow(cur)
                    else blk_s: {
                        const rwin_max = @min(@as(usize, 256), sp.repeat_last_n);
                        const h_take = @min(hist.items.len, rwin_max);
                        const h_start = hist.items.len - h_take;
                        @memcpy(recent_buf[0..h_take], hist.items[h_start..]);
                        @memcpy(recent_buf[h_take .. h_take + n_path], round_toks[0..n_path]);
                        break :blk_s self.sampleRow(cur, recent_buf[0 .. h_take + n_path], sp, rng.random());
                    };
                    var matched: ?usize = null;
                    for (cur + 1..tree.len) |v| {
                        if (tree.parent[v] == @as(i8, @intCast(cur)) and tree.toks[v] == want) {
                            matched = v;
                            break;
                        }
                    }
                    if (matched) |v| {
                        path_rows[n_path] = v;
                        round_toks[n_path] = want;
                        n_path += 1;
                        cur = v;
                    } else {
                        bonus_tok = want;
                        break;
                    }
                }

                // Cap emission at remaining max_tokens budget or first EOS/EOT so cached_tokens stays exact
                var commit_n = @min(n_path, max_tokens - gs.gen_tokens);
                var stopped = false;
                for (0..commit_n) |ei| {
                    const tok = round_toks[ei];
                    if (tok == self.eos_id or tok == self.eot_id) {
                        commit_n = ei + 1;
                        stopped = true;
                        break;
                    }
                }
                self.commitTreePath(pos, path_rows[0..commit_n]);
                var commit_taps: [DF_B][5 * HIDDEN]f32 = undefined;
                for (0..commit_n) |ei| commit_taps[ei] = self.taps_tree[path_rows[ei]];
                df.injectCommitted(&self.pool, ds, commit_taps[0..commit_n], pos);
                try self.cached_tokens.appendSlice(self.a, round_toks[0..commit_n]);
                pos += commit_n;

                gs.dflash_rounds += 1;
                gs.dflash_drafted += tree.len - 1;
                gs.dflash_accepted += commit_n - 1;

                for (0..commit_n) |ei| {
                    const tok = round_toks[ei];
                    if (tok == self.eos_id or tok == self.eot_id) {
                        stopped = true;
                        break;
                    }
                    try hist.append(self.a, tok);
                    gs.gen_tokens += 1;
                    if (!on_token(user_ctx, tok, self.tok.decodeToken(tok))) {
                        gs.cancelled = true;
                        stopped = true;
                        break;
                    }
                    if (gs.gen_tokens >= max_tokens) {
                        stopped = true;
                        break;
                    }
                }
                if (stopped) break;
                if (adaptive_park and gs.dflash_rounds == 4) {
                    const avg_tpc = @as(f64, @floatFromInt(gs.gen_tokens)) / 4.0;
                    if (avg_tpc < 3.5) parked = true;
                }
                anchor = bonus_tok;
            }
        } else {
            while (gs.gen_tokens < max_tokens and pos < self.max_ctx) {
                if (anchor == self.eos_id or anchor == self.eot_id) {
                    // Commit terminal token into prefix state for clean multi-turn continuation
                    try self.forwardChunkOrTree(&.{anchor}, pos, null, null, null, .none);
                    if (dflash_opt) |df| {
                        if (df_state_opt) |ds| df.injectCommitted(&self.pool, ds, self.taps_tree[0..1], pos);
                    }
                    try self.cached_tokens.append(self.a, anchor);
                    pos += 1;
                    break;
                }
                try hist.append(self.a, anchor);
                gs.gen_tokens += 1;
                if (!on_token(user_ctx, anchor, self.tok.decodeToken(anchor))) {
                    gs.cancelled = true;
                    break;
                }
                if (gs.gen_tokens >= max_tokens) break;
                try self.forwardChunkOrTree(&.{anchor}, pos, null, null, null, .last_only);
                if (dflash_opt) |df| {
                    if (df_state_opt) |ds| df.injectCommitted(&self.pool, ds, self.taps_tree[0..1], pos);
                }
                try self.cached_tokens.append(self.a, anchor);
                pos += 1;
                anchor = self.sampleRow(0, hist.items, sp, rng.random());
            }
        }

        self.capture_taps = false;
        gs.decode_ms = (nowUs(self.freq) - t_dec0) / 1000.0;
        return gs;
    }
};

// =============================================================================
// LFM3-1.7B-DFlash2 Speculative Block-Diffusion Drafter
// =============================================================================

pub const DFlash2Tree = struct {
    len: usize = 1,
    toks: [DF_B]u32 = @splat(0),
    parent: [DF_B]i8 = @splat(-1),
    depth: [DF_B]u8 = @splat(0),
    anc_mask: [DF_B]u32 = @splat(0),
};

pub const DFlash2Layer = struct {
    in_norm: [HIDDEN]f32,
    post_norm: [HIDDEN]f32,
    q_norm: [HEAD_DIM]f32,
    k_norm: [HEAD_DIM]f32,
    aconv_base: [4 * HIDDEN]f32,
    mconv_base: [4 * HIDDEN]f32,
    aconv_proj_q8p: []const u8,
    mconv_proj_q8p: []const u8,
    qkv_d8_raw: []const u8,
    o_d8_raw: []const u8,
    ffn_gu_raw: []const u8,
    ffn_dn_q8p: []const u8,
    bo_qkv_d8: ?hrx.Buffer = null,
    bo_o_d8: ?hrx.Buffer = null,
    bo_ffn_gu: ?hrx.Buffer = null,

    fn deinit(self: *DFlash2Layer) void {
        if (self.bo_qkv_d8) |*b| b.deinit();
        if (self.bo_o_d8) |*b| b.deinit();
        if (self.bo_ffn_gu) |*b| b.deinit();
    }
};

pub const Lfm3DFlash2State = struct {
    a: std.mem.Allocator,
    k_ring: [DF_LAYERS][]f16,
    v_ring: [DF_LAYERS][]f16,
    valid_end: usize = 0,
    first_pos: usize = 0,

    pub fn init(a: std.mem.Allocator) !Lfm3DFlash2State {
        var st: Lfm3DFlash2State = undefined;
        st.a = a;
        st.valid_end = 0;
        st.first_pos = 0;
        var init_n: usize = 0;
        errdefer {
            for (0..init_n) |l| {
                a.free(st.k_ring[l]);
                a.free(st.v_ring[l]);
            }
        }
        for (0..DF_LAYERS) |l| {
            st.k_ring[l] = try a.alloc(f16, DF_RING * KV_DIM);
            st.v_ring[l] = try a.alloc(f16, DF_RING * KV_DIM);
            init_n += 1;
        }
        return st;
    }

    pub fn deinit(self: *Lfm3DFlash2State) void {
        for (0..DF_LAYERS) |l| {
            self.a.free(self.k_ring[l]);
            self.a.free(self.v_ring[l]);
        }
    }

    pub fn reset(self: *Lfm3DFlash2State) void {
        self.valid_end = 0;
        self.first_pos = 0;
    }
};

pub const Lfm3DFlash2 = struct {
    a: std.mem.Allocator,
    xf: xfmt.XdnaFile,
    vocab_size: usize,
    dvocab_len: usize,
    dvocab_ids: []const u32,
    dvocab_embd_q8p: []u8,
    owns_dvocab_ids: bool = false,
    owns_dvocab_embd: bool = false,

    mask_token_id: u32,
    rope_theta: f32,
    rms_eps: f32,
    wht128_mlp: bool,
    target_layers: [5]u32,
    inv_freq: [HEAD_DIM / 2]f32,

    fc_q8p: []const u8,
    hidden_norm: [HIDDEN]f32,
    out_norm: [HIDDEN]f32,
    sel_hidden: [SEL_RANK * HIDDEN]f32,
    sel_pred_q8p: []const u8,
    sel_succ_q8p: []const u8,
    layers: [DF_LAYERS]DFlash2Layer,

    // Scratch buffers for B=16 block-diffusion pass + candidate selection
    x_blk: [DF_B][HIDDEN]f32 = undefined,
    xn_blk: [DF_B][HIDDEN]f32 = undefined,
    hc_blk: [DF_B][HIDDEN]f32 = undefined,
    coef_blk: [DF_B][DF_COEF]f32 = undefined,
    qkv_raw: [DF_B][6144]f32 = undefined,
    q_blk: [DF_B][N_HEADS * HEAD_DIM]f32 = undefined,
    k_blk: [DF_B][N_KV * HEAD_DIM]f32 = undefined,
    v_blk: [DF_B][N_KV * HEAD_DIM]f32 = undefined,
    attn_blk: [DF_B][HIDDEN]f32 = undefined,
    o_raw: [DF_B][4096]f32 = undefined,
    y_blk: [DF_B][HIDDEN]f32 = undefined,
    gu_blk: [DF_B][12288]f32 = undefined,
    mid_blk: [DF_B][DF_FFN]f32 = undefined,
    df_logits: []f32, // [DF_N * dvocab_len]

    pub fn load(a: std.mem.Allocator, eng: *const Lfm3Engine, path: [*:0]const u8) !*Lfm3DFlash2 {
        const d = try a.create(Lfm3DFlash2);
        errdefer a.destroy(d);
        d.a = a;
        d.xf = try xfmt.XdnaFile.openMmap(a, path);
        errdefer d.xf.close();
        const arch = d.xf.getStr("arch") orelse "";
        if (!std.mem.eql(u8, arch, "lfm3_dflash2")) return error.InvalidDFlash2Arch;

        d.vocab_size = d.xf.getU32("vocab_size") orelse eng.vocab_size;
        d.mask_token_id = d.xf.getU32("mask_token_id") orelse DF_MASK_ID;
        d.rope_theta = d.xf.getF32("rope_theta") orelse 1_000_000.0;
        d.rms_eps = d.xf.getF32("rms_eps") orelse 1e-5;
        d.wht128_mlp = (d.xf.getU32("wht128_mlp") orelse 0) != 0 or (d.xf.hdr.flags & xfmt.FLAG_WHT128_EXPERTS) != 0;
        d.target_layers = .{
            d.xf.getU32("target_layer_0") orelse 2,
            d.xf.getU32("target_layer_1") orelse 6,
            d.xf.getU32("target_layer_2") orelse 10,
            d.xf.getU32("target_layer_3") orelse 18,
            d.xf.getU32("target_layer_4") orelse 22,
        };
        initNeoxPartialInvFreq(&d.inv_freq, d.rope_theta, 1.0);

        // Gather compact dvocab_49152 Planar Q8_BF16 embedding matrix (~107 MB) from target token_embd.q8p
        if (d.xf.findTensor("dvocab.i32")) |dv_tv| {
            d.dvocab_len = dv_tv.data.len / 4;
            d.dvocab_ids = std.mem.bytesAsSlice(u32, @as([]align(4) const u8, @alignCast(dv_tv.data)));
            d.owns_dvocab_ids = false;
            const q8_bytes = d.dvocab_len * (HIDDEN + (HIDDEN / 32) * 2);
            d.dvocab_embd_q8p = try a.alloc(u8, q8_bytes);
            d.owns_dvocab_embd = true;
            const src_sc = eng.emb_q8p.ptr + eng.vocab_size * HIDDEN;
            const dst_sc = d.dvocab_embd_q8p.ptr + d.dvocab_len * HIDDEN;
            const sc_rb = (HIDDEN / 32) * 2;
            for (d.dvocab_ids, 0..) |tid, i| {
                const tr: usize = if (tid < eng.vocab_size) @intCast(tid) else 0;
                @memcpy(d.dvocab_embd_q8p[i * HIDDEN .. (i + 1) * HIDDEN], eng.emb_q8p[tr * HIDDEN .. (tr + 1) * HIDDEN]);
                @memcpy(dst_sc[i * sc_rb .. (i + 1) * sc_rb], src_sc[tr * sc_rb .. (tr + 1) * sc_rb]);
            }
        } else {
            d.dvocab_len = eng.vocab_size;
            const ids = try a.alloc(u32, d.dvocab_len);
            for (0..d.dvocab_len) |i| ids[i] = @intCast(i);
            d.dvocab_ids = ids;
            d.owns_dvocab_ids = true;
            d.dvocab_embd_q8p = @constCast(eng.emb_q8p);
            d.owns_dvocab_embd = false;
        }
        errdefer {
            if (d.owns_dvocab_ids) a.free(@constCast(d.dvocab_ids));
            if (d.owns_dvocab_embd) a.free(d.dvocab_embd_q8p);
        }

        d.df_logits = try a.alloc(f32, DF_N * d.dvocab_len);
        errdefer a.free(d.df_logits);

        d.fc_q8p = (d.xf.findTensor("fc.q8p") orelse return error.MissingTensor).data;
        @memcpy(std.mem.sliceAsBytes(&d.hidden_norm), (d.xf.findTensor("hidden_norm") orelse return error.MissingTensor).data);
        @memcpy(std.mem.sliceAsBytes(&d.out_norm), (d.xf.findTensor("out_norm") orelse return error.MissingTensor).data);
        @memcpy(std.mem.sliceAsBytes(&d.sel_hidden), (d.xf.findTensor("sel.hidden") orelse return error.MissingTensor).data);
        d.sel_pred_q8p = (d.xf.findTensor("sel.pred.q8p") orelse return error.MissingTensor).data;
        d.sel_succ_q8p = (d.xf.findTensor("sel.succ.q8p") orelse return error.MissingTensor).data;

        var nb: [64]u8 = undefined;
        var init_l: usize = 0;
        errdefer for (0..init_l) |li| d.layers[li].deinit();
        for (0..DF_LAYERS) |l| {
            var lw: DFlash2Layer = undefined;
            lw.bo_qkv_d8 = null;
            lw.bo_o_d8 = null;
            lw.bo_ffn_gu = null;
            @memcpy(std.mem.sliceAsBytes(&lw.in_norm), (d.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.in_norm", .{l})) orelse return error.MissingTensor).data);
            @memcpy(std.mem.sliceAsBytes(&lw.post_norm), (d.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.post_norm", .{l})) orelse return error.MissingTensor).data);
            @memcpy(std.mem.sliceAsBytes(&lw.q_norm), (d.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.q_norm", .{l})) orelse return error.MissingTensor).data);
            @memcpy(std.mem.sliceAsBytes(&lw.k_norm), (d.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.k_norm", .{l})) orelse return error.MissingTensor).data);
            @memcpy(std.mem.sliceAsBytes(&lw.aconv_base), (d.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.aconv_base", .{l})) orelse return error.MissingTensor).data);
            @memcpy(std.mem.sliceAsBytes(&lw.mconv_base), (d.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.mconv_base", .{l})) orelse return error.MissingTensor).data);
            lw.aconv_proj_q8p = (d.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.aconv_proj.q8p", .{l})) orelse return error.MissingTensor).data;
            lw.mconv_proj_q8p = (d.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.mconv_proj.q8p", .{l})) orelse return error.MissingTensor).data;
            lw.qkv_d8_raw = (d.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.qkv.d8", .{l})) orelse return error.MissingTensor).data;
            lw.o_d8_raw = (d.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.o.d8", .{l})) orelse return error.MissingTensor).data;
            lw.ffn_gu_raw = (d.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gu.iron", .{l})) orelse return error.MissingTensor).data;
            lw.ffn_dn_q8p = (d.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_dn.q8p", .{l})) orelse return error.MissingTensor).data;
            if (eng.npu) |ctx| {
                lw.bo_qkv_d8 = try allocCopyBuf(ctx, lw.qkv_d8_raw);
                lw.bo_o_d8 = try allocCopyBuf(ctx, lw.o_d8_raw);
                lw.bo_ffn_gu = try allocCopyBuf(ctx, lw.ffn_gu_raw);
            }
            d.layers[l] = lw;
            init_l += 1;
        }
        printf("[lfm3-dflash2] Loaded B=16 N=15 Tree Drafter (dvocab={d}, wht128_mlp={}, npu_b16={})\n", .{
            d.dvocab_len, d.wht128_mlp, eng.mexe_b16 != null,
        });
        return d;
    }

    pub fn deinit(self: *Lfm3DFlash2) void {
        for (&self.layers) |*lw| lw.deinit();
        self.a.free(self.df_logits);
        if (self.owns_dvocab_ids) self.a.free(@constCast(self.dvocab_ids));
        if (self.owns_dvocab_embd) self.a.free(self.dvocab_embd_q8p);
        self.xf.close();
        self.a.destroy(self);
    }

    pub fn injectCommitted(
        self: *const Lfm3DFlash2,
        pool: *q4.ThreadPool,
        st: *Lfm3DFlash2State,
        feats: []const [5 * HIDDEN]f32,
        pos0: usize,
    ) void {
        const n = feats.len;
        if (n == 0) return;
        if (pos0 != st.valid_end and (pos0 < st.first_pos or pos0 < st.valid_end)) st.first_pos = pos0;

        const skip: usize = if (n > DF_WIN) n - DF_WIN else 0;
        if (skip > 0 and pos0 + skip > st.first_pos) st.first_pos = pos0 + skip;

        var fq_q: [DF_B][5 * HIDDEN]i8 = undefined;
        var fq_dx: [DF_B][(5 * HIDDEN) / 32]f32 = undefined;
        var fq_b: [DF_B][(5 * HIDDEN) / 32]f32 = undefined;
        var c_enc: [DF_B][HIDDEN]f32 = undefined;
        var cq_q: [DF_B][HIDDEN]i8 = undefined;
        var cq_dx: [DF_B][HIDDEN / 32]f32 = undefined;
        var cq_b: [DF_B][HIDDEN / 32]f32 = undefined;
        var kv_raw: [DF_B][1024]f32 = undefined;
        var k_vec: [KV_DIM]f32 = undefined;
        var v_vec: [KV_DIM]f32 = undefined;

        var done = skip;
        while (done < n) {
            const m = @min(DF_B, n - done);
            var f_refs: [DF_B]q4.QuantXQ8Ref = undefined;
            var c_outs: [DF_B][]f32 = undefined;
            for (0..m) |r| {
                f_refs[r] = q4.quantizeXQ8(&feats[done + r], &fq_q[r], &fq_dx[r], &fq_b[r]);
                c_outs[r] = &c_enc[r];
            }
            matmulQ8PlanarSingleRead(5 * HIDDEN, pool, self.fc_q8p, HIDDEN, f_refs[0..m], c_outs[0..m]);

            var c_refs: [DF_B]q4.QuantXQ8Ref = undefined;
            for (0..m) |r| {
                q4.rmsNorm(&c_enc[r], &c_enc[r], &self.hidden_norm, self.rms_eps);
                c_refs[r] = q4.quantizeXQ8(&c_enc[r], &cq_q[r], &cq_dx[r], &cq_b[r]);
            }

            // Compute k_proj (2048..2560) and v_proj (2560..3072) across Dual8 weights
            for (0..DF_LAYERS) |l| {
                const lw = &self.layers[l];
                // Project full QKV on CPU (tiny `[3072, 2048]` Dual8 -> ~0.3ms across all 5L for batched tokens)
                // Only compute K and V rows? On Dual8 tiles mi=8, tile 256..383 holds QKV rows 2048..3072 + lo half!
                // Even cleaner: run full 6144x2048 cpuIronMatmulBatch OR extract K/V tiles directly:
                // K+V hi = rows 2048..3072 (tiles 256..384), K+V lo = rows 5120..6144 (tiles 640..768)!
                const tb = comptime iron.tileBytes(8, HIDDEN);
                cpuIronMatmulBatch(pool, lw.qkv_d8_raw[256 * tb .. 384 * tb], @as([]const f32, @ptrCast(&c_enc)), HIDDEN, @as([]f32, @ptrCast(&kv_raw)), 1024, m, 1024, HIDDEN, 8);
                var kv_lo: [DF_B][1024]f32 = undefined;
                cpuIronMatmulBatch(pool, lw.qkv_d8_raw[640 * tb .. 768 * tb], @as([]const f32, @ptrCast(&c_enc)), HIDDEN, @as([]f32, @ptrCast(&kv_lo)), 1024, m, 1024, HIDDEN, 8);

                for (0..m) |r| {
                    const p = pos0 + done + r;
                    const slot = p % DF_RING;
                    for (0..KV_DIM) |j| {
                        k_vec[j] = kv_raw[r][j] + kv_lo[r][j];
                        v_vec[j] = kv_raw[r][KV_DIM + j] + kv_lo[r][KV_DIM + j];
                    }
                    for (0..N_KV) |kh| {
                        const kh_s = k_vec[kh * HEAD_DIM .. (kh + 1) * HEAD_DIM];
                        q4.rmsNorm(kh_s, kh_s, &lw.k_norm, self.rms_eps);
                    }
                    applyRopeInterleaved(&k_vec, N_KV, p, &self.inv_freq);
                    q4.storeF32ToF16(st.k_ring[l][slot * KV_DIM .. (slot + 1) * KV_DIM], &k_vec);
                    q4.storeF32ToF16(st.v_ring[l][slot * KV_DIM .. (slot + 1) * KV_DIM], &v_vec);
                }
            }
            done += m;
        }
        st.valid_end = pos0 + n;
    }

    inline fn dynConvSide0(
        x_in: *const [DF_B][HIDDEN]f32,
        coef: *const [DF_B][DF_COEF]f32,
        base_k: *const [4 * HIDDEN]f32,
        out: *[DF_B][HIDDEN]f32,
    ) void {
        const bk0 = base_k[0..HIDDEN];
        const bk1 = base_k[HIDDEN .. 2 * HIDDEN];
        for (0..DF_B) |r| {
            for (0..DF_GROUPS) |g| {
                const off = g * DF_GROUP;
                const c0: V16 = @as(V16, @splat(coef[r][g])) + bk0[off..][0..16].*;
                const x0: V16 = x_in[r][off..][0..16].*;
                var res = c0 * x0;
                if (r > 0) {
                    const c1: V16 = @as(V16, @splat(coef[r][DF_GROUPS + g])) + bk1[off..][0..16].*;
                    const x1: V16 = x_in[r - 1][off..][0..16].*;
                    res = @mulAdd(V16, c1, x1, res);
                }
                out[r][off..][0..16].* = res;
            }
        }
    }

    inline fn dynConvSide1(
        y_in: *const [DF_B][HIDDEN]f32,
        coef: *const [DF_B][DF_COEF]f32,
        base_k: *const [4 * HIDDEN]f32,
        out: *[DF_B][HIDDEN]f32,
    ) void {
        const bk0 = base_k[2 * HIDDEN .. 3 * HIDDEN];
        const bk1 = base_k[3 * HIDDEN .. 4 * HIDDEN];
        for (0..DF_B) |r| {
            for (0..DF_GROUPS) |g| {
                const off = g * DF_GROUP;
                const c0: V16 = @as(V16, @splat(coef[r][2 * DF_GROUPS + g])) + bk0[off..][0..16].*;
                const y0: V16 = y_in[r][off..][0..16].*;
                var res = c0 * y0;
                if (r > 0) {
                    const c1: V16 = @as(V16, @splat(coef[r][3 * DF_GROUPS + g])) + bk1[off..][0..16].*;
                    const y1: V16 = y_in[r - 1][off..][0..16].*;
                    res = @mulAdd(V16, c1, y1, res);
                }
                out[r][off..][0..16].* = res;
            }
        }
    }

    pub fn proposeTree(
        self: *Lfm3DFlash2,
        pool: *q4.ThreadPool,
        eng: *Lfm3Engine,
        st: *const Lfm3DFlash2State,
        anchor: u32,
        out_tree: *DFlash2Tree,
    ) !void {
        lookupQ8pRow(eng.emb_q8p, eng.vocab_size, HIDDEN, anchor, &self.x_blk[0]);
        var mask_e: [HIDDEN]f32 = undefined;
        lookupQ8pRow(eng.emb_q8p, eng.vocab_size, HIDDEN, self.mask_token_id, &mask_e);
        for (1..DF_B) |r| @memcpy(&self.x_blk[r], &mask_e);

        const use_npu = (eng.npu != null);
        const use_b16 = (use_npu and eng.mexe_b16 != null);
        const ctx_end = st.valid_end;
        const ctx_start = if (ctx_end > DF_WIN) @max(st.first_pos, ctx_end - DF_WIN) else st.first_pos;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));

        var xq_q: [DF_B][HIDDEN]i8 = undefined;
        var xq_dx: [DF_B][HIDDEN / 32]f32 = undefined;
        var xq_b: [DF_B][HIDDEN / 32]f32 = undefined;
        var m_q: [DF_B][DF_FFN]i8 = undefined;
        var m_dx: [DF_B][DF_FFN / 32]f32 = undefined;
        var m_b: [DF_B][DF_FFN / 32]f32 = undefined;
        var qxs: [DF_B]q4.QuantXQ8Ref = undefined;
        var outs: [DF_B][]f32 = undefined;

        const do_prof = eng.prof_enabled;
        const td0 = if (do_prof) nowUs(eng.freq) else 0.0;
        if (do_prof) eng.prof_d_rounds += 1;

        for (0..DF_LAYERS) |l| {
            const lw = &self.layers[l];

            // 1. Attn RMSNorm + Dynamic Conv Side0
            for (0..DF_B) |r| {
                q4.rmsNorm(&self.xn_blk[r], &self.x_blk[r], &lw.in_norm, self.rms_eps);
                qxs[r] = q4.quantizeXQ8(&self.xn_blk[r], &xq_q[r], &xq_dx[r], &xq_b[r]);
                outs[r] = &self.coef_blk[r];
            }
            matmulQ8PlanarSingleRead(HIDDEN, pool, lw.aconv_proj_q8p, DF_COEF, qxs[0..DF_B], outs[0..DF_B]);
            dynConvSide0(&self.xn_blk, &self.coef_blk, &lw.aconv_base, &self.hc_blk);

            // 2. QKV (6144x2048 Dual8) -> QK-Norm -> Interleaved RoPE -> Bidirectional Non-Causal Block Attn
            try eng.runProjK2048(use_npu, use_b16, 0, lw.bo_qkv_d8, lw.qkv_d8_raw, @as([]const f32, @ptrCast(&self.hc_blk)), HIDDEN, @as([]f32, @ptrCast(&self.qkv_raw)), 6144, DF_B, 6144);
            for (0..DF_B) |r| {
                const raw = &self.qkv_raw[r];
                var i: usize = 0;
                while (i < Q_DIM) : (i += 16) {
                    self.q_blk[r][i..][0..16].* = @as(V16, raw[i..][0..16].*) + @as(V16, raw[QKV_DIM + i ..][0..16].*);
                }
                i = 0;
                while (i < KV_DIM) : (i += 16) {
                    self.k_blk[r][i..][0..16].* = @as(V16, raw[Q_DIM + i ..][0..16].*) + @as(V16, raw[QKV_DIM + Q_DIM + i ..][0..16].*);
                    self.v_blk[r][i..][0..16].* = @as(V16, raw[Q_DIM + KV_DIM + i ..][0..16].*) + @as(V16, raw[QKV_DIM + Q_DIM + KV_DIM + i ..][0..16].*);
                }
                for (0..N_HEADS) |h| q4.rmsNorm(self.q_blk[r][h * HEAD_DIM .. (h + 1) * HEAD_DIM], self.q_blk[r][h * HEAD_DIM .. (h + 1) * HEAD_DIM], &lw.q_norm, self.rms_eps);
                for (0..N_KV) |h| q4.rmsNorm(self.k_blk[r][h * HEAD_DIM .. (h + 1) * HEAD_DIM], self.k_blk[r][h * HEAD_DIM .. (h + 1) * HEAD_DIM], &lw.k_norm, self.rms_eps);
                applyRopeInterleaved(&self.q_blk[r], N_HEADS, ctx_end + r, &self.inv_freq);
                applyRopeInterleaved(&self.k_blk[r], N_KV, ctx_end + r, &self.inv_freq);
            }

            // Bidirectional attention over [ctx_start .. ctx_end) + all 16 block rows [0 .. 16)
            const AttnCtx = struct {
                df: *Lfm3DFlash2,
                st: *const Lfm3DFlash2State,
                l: usize,
                ctx_start: usize,
                ctx_end: usize,
                scale: f32,
                fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const k_r = c.st.k_ring[c.l];
                    const v_r = c.st.v_ring[c.l];
                    for (h0..h1) |hd| {
                        const kvh = hd / N_GQA;
                        for (0..DF_B) |r| {
                            const qh = c.df.q_blk[r][hd * HEAD_DIM .. (hd + 1) * HEAD_DIM];
                            const out_h = c.df.attn_blk[r][hd * HEAD_DIM .. (hd + 1) * HEAD_DIM];
                            @memset(out_h, 0.0);
                            var m_run: f32 = -std.math.inf(f32);
                            var l_run: f32 = 0.0;
                            var scs: [64]f32 = undefined;
                            var sls: [64]usize = undefined;
                            var cnt: usize = 0;

                            // Context ring keys
                            var p = c.ctx_start;
                            while (p < c.ctx_end) : (p += 1) {
                                const slot = p % DF_RING;
                                const k_off = slot * KV_DIM + kvh * HEAD_DIM;
                                const s = q4.dotF32F16(qh, k_r[k_off..][0..HEAD_DIM]) * c.scale;
                                scs[cnt] = s;
                                sls[cnt] = slot;
                                cnt += 1;
                                if (cnt == 64 or p + 1 == c.ctx_end) {
                                    var bmax = scs[0];
                                    for (1..cnt) |j| if (scs[j] > bmax) {
                                        bmax = scs[j];
                                    };
                                    const m_new = @max(m_run, bmax);
                                    if (l_run > 0.0 and m_new > m_run) {
                                        const alpha: V16 = @splat(@exp(m_run - m_new));
                                        l_run *= alpha[0];
                                        var d: usize = 0;
                                        while (d < HEAD_DIM) : (d += 16) out_h[d..][0..16].* = @as(V16, out_h[d..][0..16].*) * alpha;
                                    }
                                    m_run = m_new;
                                    for (0..cnt) |j| {
                                        const w = @exp(scs[j] - m_run);
                                        l_run += w;
                                        const v_off = sls[j] * KV_DIM + kvh * HEAD_DIM;
                                        q4.axpyF16Batch(1, .{out_h}, .{w}, v_r[v_off..][0..HEAD_DIM]);
                                    }
                                    cnt = 0;
                                }
                            }

                            // Non-causal block keys [0..DF_B)
                            var bsc: [DF_B]f32 = undefined;
                            var bmax: f32 = -std.math.inf(f32);
                            for (0..DF_B) |j| {
                                const kh = c.df.k_blk[j][kvh * HEAD_DIM .. (kvh + 1) * HEAD_DIM];
                                var dot_v: V16 = @splat(0.0);
                                var d: usize = 0;
                                while (d < HEAD_DIM) : (d += 16) {
                                    dot_v = @mulAdd(V16, qh[d..][0..16].*, kh[d..][0..16].*, dot_v);
                                }
                                bsc[j] = @reduce(.Add, dot_v) * c.scale;
                                if (bsc[j] > bmax) bmax = bsc[j];
                            }
                            const m_new = @max(m_run, bmax);
                            if (l_run > 0.0 and m_new > m_run) {
                                const alpha: V16 = @splat(@exp(m_run - m_new));
                                l_run *= alpha[0];
                                var d: usize = 0;
                                while (d < HEAD_DIM) : (d += 16) out_h[d..][0..16].* = @as(V16, out_h[d..][0..16].*) * alpha;
                            }
                            m_run = m_new;
                            for (0..DF_B) |j| {
                                const w = @exp(bsc[j] - m_run);
                                l_run += w;
                                const vh = c.df.v_blk[j][kvh * HEAD_DIM .. (kvh + 1) * HEAD_DIM];
                                const wv: V16 = @splat(w);
                                var d: usize = 0;
                                while (d < HEAD_DIM) : (d += 16) {
                                    out_h[d..][0..16].* = @mulAdd(V16, wv, vh[d..][0..16].*, out_h[d..][0..16].*);
                                }
                            }
                            const inv_l: V16 = @splat(1.0 / l_run);
                            var d: usize = 0;
                            while (d < HEAD_DIM) : (d += 16) out_h[d..][0..16].* = @as(V16, out_h[d..][0..16].*) * inv_l;
                        }
                    }
                }
            };
            const actx = AttnCtx{ .df = self, .st = st, .l = l, .ctx_start = ctx_start, .ctx_end = ctx_end, .scale = scale };
            pool.parallelForStep(N_HEADS, 2, AttnCtx.run, @ptrCast(&actx));

            // 3. O_proj (4096x2048 Dual8) + Dynamic Conv Side1 + Residual
            try eng.runProjK2048(use_npu, use_b16, 1, lw.bo_o_d8, lw.o_d8_raw, @as([]const f32, @ptrCast(&self.attn_blk)), HIDDEN, @as([]f32, @ptrCast(&self.o_raw)), 4096, DF_B, 4096);
            for (0..DF_B) |r| {
                const raw = &self.o_raw[r];
                var i: usize = 0;
                while (i < HIDDEN) : (i += 16) {
                    self.y_blk[r][i..][0..16].* = @as(V16, raw[i..][0..16].*) + @as(V16, raw[HIDDEN + i ..][0..16].*);
                }
            }
            dynConvSide1(&self.y_blk, &self.coef_blk, &lw.aconv_base, &self.hc_blk);
            for (0..DF_B) |r| {
                var i: usize = 0;
                while (i < HIDDEN) : (i += 16) self.x_blk[r][i..][0..16].* = @as(V16, self.x_blk[r][i..][0..16].*) + @as(V16, self.hc_blk[r][i..][0..16].*);
            }

            // 4. MLP RMSNorm + Dynamic Conv Side0 -> WHT-128 -> ffn_gu (12288x2048) -> SwiGLU -> ffn_dn.q8p -> Side1 + Residual
            for (0..DF_B) |r| {
                q4.rmsNorm(&self.xn_blk[r], &self.x_blk[r], &lw.post_norm, self.rms_eps);
                qxs[r] = q4.quantizeXQ8(&self.xn_blk[r], &xq_q[r], &xq_dx[r], &xq_b[r]);
                outs[r] = &self.coef_blk[r];
            }
            matmulQ8PlanarSingleRead(HIDDEN, pool, lw.mconv_proj_q8p, DF_COEF, qxs[0..DF_B], outs[0..DF_B]);
            dynConvSide0(&self.xn_blk, &self.coef_blk, &lw.mconv_base, &self.hc_blk);
            if (self.wht128_mlp) {
                for (0..DF_B) |r| {
                    var cb: usize = 0;
                    while (cb < HIDDEN) : (cb += 128) q4.fwht128(self.hc_blk[r][cb..][0..128]);
                }
            }
            try eng.runProjK2048(use_npu, use_b16, 3, lw.bo_ffn_gu, lw.ffn_gu_raw, @as([]const f32, @ptrCast(&self.hc_blk)), HIDDEN, @as([]f32, @ptrCast(&self.gu_blk)), 12288, DF_B, 12288);
            const DSwiCtx = struct {
                df: *Lfm3DFlash2,
                need_q8: bool,
                m_q: *[DF_B][DF_FFN]i8,
                m_dx: *[DF_B][DF_FFN / 32]f32,
                m_b: *[DF_B][DF_FFN / 32]f32,
                qxs: *[DF_B]q4.QuantXQ8Ref,
                outs: *[DF_B][]f32,
                fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (r0..r1) |r| {
                        const gu = &c.df.gu_blk[r];
                        var i: usize = 0;
                        while (i < DF_FFN) : (i += 16) {
                            c.df.mid_blk[r][i..][0..16].* = fastSiluMulV16(gu[i..][0..16].*, gu[DF_FFN + i ..][0..16].*);
                        }
                        if (c.need_q8) {
                            c.qxs[r] = q4.quantizeXQ8(&c.df.mid_blk[r], &c.m_q[r], &c.m_dx[r], &c.m_b[r]);
                            c.outs[r] = &c.df.y_blk[r];
                        }
                    }
                }
            };
            const dsw = DSwiCtx{ .df = self, .need_q8 = true, .m_q = &m_q, .m_dx = &m_dx, .m_b = &m_b, .qxs = &qxs, .outs = &outs };
            pool.parallelForStep(DF_B, 1, DSwiCtx.run, @ptrCast(&dsw));
            matmulQ8PlanarSingleRead(DF_FFN, pool, lw.ffn_dn_q8p, HIDDEN, qxs[0..DF_B], outs[0..DF_B]);
            dynConvSide1(&self.y_blk, &self.coef_blk, &lw.mconv_base, &self.hc_blk);
            for (0..DF_B) |r| {
                var i: usize = 0;
                while (i < HIDDEN) : (i += 16) self.x_blk[r][i..][0..16].* = @as(V16, self.x_blk[r][i..][0..16].*) + @as(V16, self.hc_blk[r][i..][0..16].*);
            }
        }

        const td1 = if (do_prof) nowUs(eng.freq) else 0.0;
        if (do_prof) eng.prof_d_layers_us += td1 - td0;

        // 5. Final norm + Batched B=15 dvocab LM Head (concurrent iGPU || CPU when VK enabled!)
        for (0..DF_N) |k| {
            q4.rmsNorm(&self.xn_blk[k], &self.x_blk[k + 1], &self.out_norm, self.rms_eps);
            qxs[k] = q4.quantizeXQ8(&self.xn_blk[k], &xq_q[k], &xq_dx[k], &xq_b[k]);
            outs[k] = self.df_logits[k * self.dvocab_len .. (k + 1) * self.dvocab_len];
        }
        if (eng.vk_runner != null) {
            const m_vk: usize = ((self.dvocab_len * 5) / 8) & ~@as(usize, 63);
            const vr = &(eng.vk_runner.?);
            try vr.beginGemmSplitAsync(pool, .q8_planar, self.dvocab_embd_q8p, @as([]const f32, @ptrCast(&self.xn_blk)), self.dvocab_len, 0, m_vk, DF_N, HIDDEN);
            matmulQ8PlanarRange(HIDDEN, pool, self.dvocab_embd_q8p, self.dvocab_len, m_vk, self.dvocab_len, qxs[0..DF_N], outs[0..DF_N]);
            try vr.finishGemmSplit(self.df_logits, self.dvocab_len, 0, m_vk, DF_N, false);
        } else {
            matmulQ8PlanarSingleRead(HIDDEN, pool, self.dvocab_embd_q8p, self.dvocab_len, qxs[0..DF_N], outs[0..DF_N]);
        }
        const td2 = if (do_prof) nowUs(eng.freq) else 0.0;
        if (do_prof) eng.prof_d_lm_us += td2 - td1;

        // 6. Trilinear Candidate Selector + Best-First N=15 Tree Builder
        self.buildCandidateTree(pool, anchor, out_tree);
        if (do_prof) eng.prof_d_tree_us += nowUs(eng.freq) - td2;
    }

    fn buildCandidateTree(self: *const Lfm3DFlash2, pool: *q4.ThreadPool, anchor: u32, out_tree: *DFlash2Tree) void {
        var top_ids: [DF_N][SEL_TOPK]u32 = undefined;
        var cu: [DF_N][SEL_TOPK]f32 = undefined;
        var cm: [DF_N]f32 = undefined;
        var hp: [DF_N][SEL_RANK]f32 = undefined;
        var succ_vecs: [DF_N][SEL_TOPK][SEL_RANK]f32 = undefined;

        const SlotCtx = struct {
            df: *const Lfm3DFlash2,
            top_ids: *[DF_N][SEL_TOPK]u32,
            cu: *[DF_N][SEL_TOPK]f32,
            cm: *[DF_N]f32,
            hp: *[DF_N][SEL_RANK]f32,
            succ_vecs: *[DF_N][SEL_TOPK][SEL_RANK]f32,
            fn run(k0: usize, k1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                const df = c.df;
                for (k0..k1) |k| {
                    const ls = df.df_logits[k * df.dvocab_len .. (k + 1) * df.dvocab_len];
                    var max_l: f32 = -std.math.inf(f32);
                    var tk_vals: [SEL_TOPK]f32 = @splat(-std.math.inf(f32));
                    var tk_idx: [SEL_TOPK]usize = @splat(0);
                    var min_v: f32 = -std.math.inf(f32);
                    var min_p: usize = 0;

                    for (ls, 0..) |v, idx| {
                        if (v > max_l) max_l = v;
                        if (v > min_v) {
                            tk_vals[min_p] = v;
                            tk_idx[min_p] = idx;
                            var mv = tk_vals[0];
                            var mp: usize = 0;
                            for (1..SEL_TOPK) |ci| {
                                if (tk_vals[ci] < mv) {
                                    mv = tk_vals[ci];
                                    mp = ci;
                                }
                            }
                            min_v = mv;
                            min_p = mp;
                        }
                    }
                    var sum_v: V16 = @splat(0.0);
                    const vmax: V16 = @splat(max_l);
                    var li: usize = 0;
                    while (li + 16 <= ls.len) : (li += 16) {
                        sum_v += fastExpV16(@as(V16, ls[li..][0..16].*) - vmax);
                    }
                    var sum_all: f64 = @as(f64, @reduce(.Add, sum_v));
                    while (li < ls.len) : (li += 1) sum_all += @exp(@as(f64, ls[li] - max_l));
                    const lse_all: f32 = max_l + @as(f32, @floatCast(@log(sum_all)));

                    for (0..SEL_TOPK) |i| {
                        for (i + 1..SEL_TOPK) |j| {
                            if (tk_vals[j] > tk_vals[i]) {
                                const tv = tk_vals[i];
                                tk_vals[i] = tk_vals[j];
                                tk_vals[j] = tv;
                                const ti = tk_idx[i];
                                tk_idx[i] = tk_idx[j];
                                tk_idx[j] = ti;
                            }
                        }
                    }
                    var sum16: f64 = 0.0;
                    for (0..SEL_TOPK) |ci| sum16 += @exp(@as(f64, tk_vals[ci] - tk_vals[0]));
                    const lse16: f32 = tk_vals[0] + @as(f32, @floatCast(@log(sum16)));
                    c.cm[k] = lse16 - lse_all;
                    for (0..SEL_TOPK) |ci| {
                        c.cu[k][ci] = tk_vals[ci] - lse16;
                        const tok = df.dvocab_ids[tk_idx[ci]];
                        c.top_ids[k][ci] = tok;
                        lookupQ8pRow(df.sel_succ_q8p, df.vocab_size, SEL_RANK, tok, &c.succ_vecs[k][ci]);
                    }

                    const xv = &df.xn_blk[k];
                    for (0..SEL_RANK) |r| {
                        const w_row = df.sel_hidden[r * HIDDEN .. (r + 1) * HIDDEN];
                        var acc: V16 = @splat(0.0);
                        var i: usize = 0;
                        while (i < HIDDEN) : (i += 16) acc = @mulAdd(V16, xv[i..][0..16].*, w_row[i..][0..16].*, acc);
                        c.hp[k][r] = @reduce(.Add, acc);
                    }
                }
            }
        };
        const sctx = SlotCtx{ .df = self, .top_ids = &top_ids, .cu = &cu, .cm = &cm, .hp = &hp, .succ_vecs = &succ_vecs };
        pool.parallelForStep(DF_N, 1, SlotCtx.run, @ptrCast(&sctx));

        // Build best-first N=15 prefix tree
        out_tree.* = .{ .len = 1 };
        out_tree.toks[0] = anchor;
        out_tree.parent[0] = -1;
        out_tree.depth[0] = 0;
        out_tree.anc_mask[0] = 1;

        var node_scores: [DF_B]f32 = @splat(0.0);
        const Edge = struct { parent_idx: u8, child_tok: u32, score: f32, depth: u8 };
        var heap: [DF_B * SEL_TOPK]Edge = undefined;
        var heap_n: usize = 0;

        const expandNode = struct {
            fn go(
                dr: *const Lfm3DFlash2,
                node_idx: usize,
                node_tok: u32,
                node_sc: f32,
                slot_k: usize,
                cu_k: *const [SEL_TOPK]f32,
                cm_k: f32,
                hp_k: *const [SEL_RANK]f32,
                succ_k: *const [SEL_TOPK][SEL_RANK]f32,
                tids_k: *const [SEL_TOPK]u32,
                out_h: []Edge,
                hn: *usize,
            ) void {
                var p_vec: [SEL_RANK]f32 = undefined;
                lookupQ8pRow(dr.sel_pred_q8p, dr.vocab_size, SEL_RANK, node_tok, &p_vec);
                var ph: [SEL_RANK]f32 = undefined;
                var i: usize = 0;
                while (i < SEL_RANK) : (i += 16) ph[i..][0..16].* = @as(V16, p_vec[i..][0..16].*) * @as(V16, hp_k[i..][0..16].*);

                var raw_sc: [SEL_TOPK]f32 = undefined;
                var mx: f32 = -std.math.inf(f32);
                for (0..SEL_TOPK) |c| {
                    var acc: V16 = @splat(0.0);
                    i = 0;
                    while (i < SEL_RANK) : (i += 16) acc = @mulAdd(V16, ph[i..][0..16].*, succ_k[c][i..][0..16].*, acc);
                    raw_sc[c] = cu_k[c] + @reduce(.Add, acc);
                    if (raw_sc[c] > mx) mx = raw_sc[c];
                }
                var sum_e: f64 = 0.0;
                for (0..SEL_TOPK) |c| sum_e += @exp(@as(f64, raw_sc[c] - mx));
                const lse = mx + @as(f32, @floatCast(@log(sum_e)));
                for (0..SEL_TOPK) |c| {
                    const cond_lp = (raw_sc[c] - lse) + cm_k;
                    out_h[hn.*] = .{
                        .parent_idx = @intCast(node_idx),
                        .child_tok = tids_k[c],
                        .score = node_sc + cond_lp,
                        .depth = @intCast(slot_k + 1),
                    };
                    hn.* += 1;
                }
            }
        }.go;

        expandNode(self, 0, anchor, 0.0, 0, &cu[0], cm[0], &hp[0], &succ_vecs[0], &top_ids[0], &heap, &heap_n);
        while (out_tree.len < DF_B and heap_n > 0) {
            var best_i: usize = 0;
            for (1..heap_n) |hi| {
                if (heap[hi].score > heap[best_i].score) best_i = hi;
            }
            const best = heap[best_i];
            heap[best_i] = heap[heap_n - 1];
            heap_n -= 1;

            const v = out_tree.len;
            out_tree.toks[v] = best.child_tok;
            out_tree.parent[v] = @intCast(best.parent_idx);
            out_tree.depth[v] = best.depth;
            out_tree.anc_mask[v] = out_tree.anc_mask[best.parent_idx] | (@as(u32, 1) << @intCast(v));
            node_scores[v] = best.score;
            out_tree.len += 1;

            if (best.depth < DF_N) {
                const sk = @as(usize, best.depth);
                expandNode(self, v, best.child_tok, best.score, sk, &cu[sk], cm[sk], &hp[sk], &succ_vecs[sk], &top_ids[sk], &heap, &heap_n);
            }
        }
    }
};

// =============================================================================
// CLI Commands: `run-lfm3`, `eval-lfm3`, `bench-lfm3`
// =============================================================================

pub fn runLfm3Cli(
    a: std.mem.Allocator,
    ctx_opt: ?*const hrx.Context,
    freq: i64,
    univ_dir: ?[]const u8,
    xdna_path: [*:0]const u8,
    dflash_path: ?[*:0]const u8,
    prompt: []const u8,
    max_tokens: usize,
) !void {
    const eng = try Lfm3Engine.init(a, ctx_opt, freq, univ_dir, xdna_path);
    defer eng.deinit();

    var df: ?*Lfm3DFlash2 = null;
    var ds: ?Lfm3DFlash2State = null;
    if (dflash_path) |dp| {
        df = try Lfm3DFlash2.load(a, eng, dp);
        ds = try Lfm3DFlash2State.init(a);
    }
    defer if (ds) |*s| s.deinit();
    defer if (df) |d| d.deinit();

    const msgs = [_]tok_mod.Tokenizer.ChatMessage{.{ .role = "user", .content = prompt }};
    const pids = try eng.tok.encodeLfm3Messages(&msgs, false);
    defer a.free(pids);

    printf("[lfm3] prompt={d} tok | max_tokens={d} | dflash2={}\n", .{ pids.len, max_tokens, df != null });
    const Stream = struct {
        fn onTok(_: *anyopaque, _: u32, piece: []const u8) bool {
            writeStdout(piece);
            return true;
        }
    };
    var dummy: u8 = 0;
    const gs = try eng.generate(pids, max_tokens, .{}, df, if (ds) |*s| s else null, &dummy, Stream.onTok);
    writeStdout("\n");
    const dec_tps = if (gs.decode_ms > 0) @as(f64, @floatFromInt(gs.gen_tokens)) / (gs.decode_ms / 1000.0) else 0.0;
    const pf_tps = if (gs.prefill_ms > 0) @as(f64, @floatFromInt(gs.prompt_tokens)) / (gs.prefill_ms / 1000.0) else 0.0;
    if (gs.dflash_rounds > 0) {
        const tpc = @as(f64, @floatFromInt(gs.gen_tokens)) / @as(f64, @floatFromInt(gs.dflash_rounds));
        printf("[lfm3] prefill={d} tok in {d:.1} ms ({d:.1} tok/s) | gen={d} tok in {d:.1} ms ({d:.2} tok/s) | tree={d:.2} tok/cyc (acc={d}/{d}, draft={d:.1} ms, verify={d:.1} ms)\n", .{
            gs.prompt_tokens, gs.prefill_ms, pf_tps, gs.gen_tokens, gs.decode_ms, dec_tps, tpc, gs.dflash_accepted, gs.dflash_drafted, gs.draft_ms, gs.verify_ms,
        });
    } else {
        printf("[lfm3] prefill={d} tok in {d:.1} ms ({d:.1} tok/s) | gen={d} tok in {d:.1} ms ({d:.2} tok/s)\n", .{
            gs.prompt_tokens, gs.prefill_ms, pf_tps, gs.gen_tokens, gs.decode_ms, dec_tps,
        });
    }
}

fn cosineF32(a_s: []const f32, b_s: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a_s, b_s) |x, y| {
        const fx: f64 = x;
        const fy: f64 = y;
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    if (na <= 0.0 or nb <= 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

pub fn evalLfm3Oracle(
    a: std.mem.Allocator,
    ctx_opt: ?*const hrx.Context,
    freq: i64,
    univ_dir: ?[]const u8,
    xdna_path: [*:0]const u8,
    dflash_path: ?[*:0]const u8,
    oracle_json_path: []const u8,
) !void {
    const eng = try Lfm3Engine.init(a, ctx_opt, freq, univ_dir, xdna_path);
    defer eng.deinit();

    var df: ?*Lfm3DFlash2 = null;
    var ds: ?Lfm3DFlash2State = null;
    if (dflash_path) |dp| {
        df = try Lfm3DFlash2.load(a, eng, dp);
        ds = try Lfm3DFlash2State.init(a);
    }
    defer if (ds) |*s| s.deinit();
    defer if (df) |d| d.deinit();

    var io_t: std.Io.Threaded = .init(a, .{});
    defer io_t.deinit();
    const raw = try std.Io.Dir.cwd().readFileAlloc(io_t.io(), oracle_json_path, a, .limited(16 * 1024 * 1024));
    defer a.free(raw);

    var parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const prompts = parsed.value.object.get("prompts").?.array.items;

    for (prompts) |p_val| {
        const po = p_val.object;
        const prompt_s = po.get("prompt").?.string;
        const ids_arr = po.get("ids").?.array.items;
        const pids = try a.alloc(u32, ids_arr.len);
        defer a.free(pids);
        for (ids_arr, 0..) |iv, i| pids[i] = @intCast(iv.integer);

        eng.resetState();
        eng.capture_taps = true;
        eng.tap_layers = .{ 2, 6, 10, 18, 22 };
        try eng.forwardChunkOrTree(pids, 0, null, null, null, .last_only);

        // Compare tap cosine on last prompt token
        const taps_obj = po.get("taps").?.object;
        var tap_min_cos: f64 = 1.0;
        const last_r = pids.len - 1;
        for ([5][]const u8{ "2", "6", "10", "18", "22" }, 0..) |tname, s| {
            const tv = taps_obj.get(tname).?.array.items;
            var ref_v: [HIDDEN]f32 = undefined;
            for (0..HIDDEN) |i| ref_v[i] = @floatCast(switch (tv[i]) {
                .float => |f| f,
                .integer => |n| @as(f64, @floatFromInt(n)),
                else => 0.0,
            });
            const c = cosineF32(eng.taps_tree[last_r][s * HIDDEN .. (s + 1) * HIDDEN], &ref_v);
            if (c < tap_min_cos) tap_min_cos = c;
            printf("  tap[{s}] cos={d:.6}", .{ tname, c });
        }
        writeStdout("\n");

        const top16_arr = po.get("top16_ids").?.array.items;
        const top1_ref: u32 = @intCast(top16_arr[0].integer);
        const top1_got = eng.argmaxRow(0);

        const g8_arr = po.get("greedy8_ids").?.array.items;
        const n_cmp = g8_arr.len;
        const got_ar = try a.alloc(u32, n_cmp);
        defer a.free(got_ar);
        const Cap = struct {
            ids: []u32,
            idx: usize = 0,
            fn onTok(raw_p: *anyopaque, tid: u32, _: []const u8) bool {
                const c: *@This() = @ptrCast(@alignCast(raw_p));
                if (c.idx < c.ids.len) {
                    c.ids[c.idx] = tid;
                    c.idx += 1;
                }
                return true;
            }
        };
        var cap_ar = Cap{ .ids = got_ar };
        _ = try eng.generate(pids, n_cmp, .{}, null, null, &cap_ar, Cap.onTok);
        var match_ar: usize = 0;
        for (0..n_cmp) |i| if (i < cap_ar.idx and got_ar[i] == @as(u32, @intCast(g8_arr[i].integer))) {
            match_ar += 1;
        };

        printf("[eval-lfm3] \"{s}\" | min_tap_cos={d:.6} | top1={d}/{d} ({}) | greedy8_match={d}/{d}\n", .{
            prompt_s, tap_min_cos, top1_got, top1_ref, top1_got == top1_ref, match_ar, n_cmp,
        });

        // AR vs DFlash2 Tree Verify SHA-256 parity test on longer chat prompt (48 tok)
        if (df != null and ds != null) {
            const chat_msgs = [_]tok_mod.Tokenizer.ChatMessage{.{ .role = "user", .content = prompt_s }};
            const cpids = try eng.tok.encodeLfm3Messages(&chat_msgs, false);
            defer a.free(cpids);
            var ar48: [48]u32 = undefined;
            var df48: [48]u32 = undefined;
            var cap1 = Cap{ .ids = &ar48 };
            var cap2 = Cap{ .ids = &df48 };
            const g1 = try eng.generate(cpids, 48, .{}, null, null, &cap1, Cap.onTok);
            const g2 = try eng.generate(cpids, 48, .{}, df, if (ds) |*s| s else null, &cap2, Cap.onTok);
            const parity_ok = (cap1.idx == cap2.idx) and std.mem.eql(u32, ar48[0..cap1.idx], df48[0..cap2.idx]);
            const tpc = if (g2.dflash_rounds > 0) @as(f64, @floatFromInt(g2.gen_tokens)) / @as(f64, @floatFromInt(g2.dflash_rounds)) else 0.0;
            printf("[parity-48] \"{s}\" | ar={d} tok ({d:.1} tok/s) vs df2={d} tok ({d:.1} tok/s, {d:.2} tok/cyc) | BIT_EXACT={}\n", .{
                prompt_s,
                cap1.idx,
                if (g1.decode_ms > 0) @as(f64, @floatFromInt(g1.gen_tokens)) / (g1.decode_ms / 1000.0) else 0.0,
                cap2.idx,
                if (g2.decode_ms > 0) @as(f64, @floatFromInt(g2.gen_tokens)) / (g2.decode_ms / 1000.0) else 0.0,
                tpc,
                parity_ok,
            });
            if (!parity_ok) return error.GreedyParityMismatch;
        }
    }
}

pub fn benchLfm3Cli(
    a: std.mem.Allocator,
    ctx_opt: ?*const hrx.Context,
    freq: i64,
    univ_dir: ?[]const u8,
    xdna_path: [*:0]const u8,
    dflash_path: ?[*:0]const u8,
    gen_tokens: usize,
) !void {
    const t_load0 = nowUs(freq);
    const eng = try Lfm3Engine.init(a, ctx_opt, freq, univ_dir, xdna_path);
    defer eng.deinit();
    var df: ?*Lfm3DFlash2 = null;
    var ds: ?Lfm3DFlash2State = null;
    if (dflash_path) |dp| {
        df = try Lfm3DFlash2.load(a, eng, dp);
        ds = try Lfm3DFlash2State.init(a);
    }
    defer if (ds) |*s| s.deinit();
    defer if (df) |d| d.deinit();
    const load_s = (nowUs(freq) - t_load0) / 1_000_000.0;
    printf("[bench-lfm3] cold_load={d:.2}s | gen_tokens={d}\n", .{ load_s, gen_tokens });

    const domain_names = [4][]const u8{ "prose", "code", "json_tool", "math" };
    const domain_prompts = [4][]const u8{
        "Explain clearly in two short paragraphs how pipelining hides memory latency on modern NPUs.",
        "Write a clean Python implementation of binary search with edge-case tests and docstrings.",
        "Return a valid JSON object describing a server cluster with 3 nodes: hostname, cpu_cores, npu_tops, and status.",
        "Solve step by step: A train travels 180 km at 90 km/h, then 210 km at 70 km/h. What is its average speed?",
    };

    const Noop = struct {
        ids: std.ArrayList(u32),
        a_ref: std.mem.Allocator,
        fn onTok(raw: *anyopaque, tid: u32, _: []const u8) bool {
            const c: *@This() = @ptrCast(@alignCast(raw));
            c.ids.append(c.a_ref, tid) catch return false;
            return true;
        }
    };

    var sum_ar_tps: f64 = 0.0;
    var sum_df_tps: f64 = 0.0;
    var sum_tpc: f64 = 0.0;
    var all_exact = true;

    for (0..4) |di| {
        const msgs = [_]tok_mod.Tokenizer.ChatMessage{.{ .role = "user", .content = domain_prompts[di] }};
        const pids = try eng.tok.encodeLfm3Messages(&msgs, false);
        defer a.free(pids);

        var cap_ar = Noop{ .ids = .empty, .a_ref = a };
        defer cap_ar.ids.deinit(a);
        const gar = try eng.generate(pids, gen_tokens, .{}, null, null, &cap_ar, Noop.onTok);
        const ar_tps = if (gar.decode_ms > 0) @as(f64, @floatFromInt(gar.gen_tokens)) / (gar.decode_ms / 1000.0) else 0.0;
        const pf_tps = if (gar.prefill_ms > 0) @as(f64, @floatFromInt(gar.prompt_tokens)) / (gar.prefill_ms / 1000.0) else 0.0;
        sum_ar_tps += ar_tps;

        if (df != null and ds != null) {
            eng.resetProf();
            var cap_df = Noop{ .ids = .empty, .a_ref = a };
            defer cap_df.ids.deinit(a);
            const gdf = try eng.generate(pids, gen_tokens, .{}, df, if (ds) |*s| s else null, &cap_df, Noop.onTok);
            const df_tps = if (gdf.decode_ms > 0) @as(f64, @floatFromInt(gdf.gen_tokens)) / (gdf.decode_ms / 1000.0) else 0.0;
            const df_pf_tps = if (gdf.prefill_ms > 0) @as(f64, @floatFromInt(gdf.prompt_tokens)) / (gdf.prefill_ms / 1000.0) else 0.0;
            const tpc = if (gdf.dflash_rounds > 0) @as(f64, @floatFromInt(gdf.gen_tokens)) / @as(f64, @floatFromInt(gdf.dflash_rounds)) else 0.0;
            const exact = std.mem.eql(u32, cap_ar.ids.items, cap_df.ids.items);
            if (!exact) all_exact = false;
            sum_df_tps += df_tps;
            sum_tpc += tpc;
            printf("  [{s:<9}] prompt={d}t | pf={d:.1}->{d:.1} tok/s | AR={d:.2} tok/s | DFlash2={d:.2} tok/s ({d:.2} tok/cyc, draft={d:.0}ms, verify={d:.0}ms) | exact={}\n", .{
                domain_names[di], pids.len, pf_tps, df_pf_tps, ar_tps, df_tps, tpc, gdf.draft_ms, gdf.verify_ms, exact,
            });
            eng.printProf(domain_names[di]);
        } else {
            printf("  [{s:<9}] prompt={d}t | pf={d:.1} tok/s | AR={d:.2} tok/s ({d} tok)\n", .{
                domain_names[di], pids.len, pf_tps, ar_tps, gar.gen_tokens,
            });
        }
    }

    if (df != null) {
        printf("[bench-lfm3] MEAN: AR={d:.2} tok/s | DFlash2={d:.2} tok/s ({d:.2} tok/cyc) | greedy_parity_all4={}\n", .{
            sum_ar_tps / 4.0, sum_df_tps / 4.0, sum_tpc / 4.0, all_exact,
        });
    } else {
        printf("[bench-lfm3] MEAN AR={d:.2} tok/s\n", .{sum_ar_tps / 4.0});
    }
}

// =============================================================================
// Unit Tests
// =============================================================================

test "lfm3 partial NeoX RoPE (0.5 zero-tail) and DFlash2 interleaved RoPE" {
    var inv_p: [HEAD_DIM / 2]f32 = undefined;
    initNeoxPartialInvFreq(&inv_p, 1_000_000.0, 0.5);
    try std.testing.expect(inv_p[0] > 0.9);
    try std.testing.expectEqual(@as(f32, 0.0), inv_p[32]);
    try std.testing.expectEqual(@as(f32, 0.0), inv_p[63]);

    var v_neox: [HEAD_DIM]f32 = undefined;
    for (0..HEAD_DIM) |i| v_neox[i] = @as(f32, @floatFromInt(i + 1)) * 0.1;
    const orig = v_neox;
    applyRopeNeoxPartial(&v_neox, 1, 7, &inv_p, 32);
    // Rotated half (0..32 and 64..96) changed; zero-tail (32..64 and 96..128) bit-exact unchanged!
    try std.testing.expect(@abs(v_neox[0] - orig[0]) > 1e-4);
    for (32..64) |i| try std.testing.expectApproxEqAbs(orig[i], v_neox[i], 1e-6);
    for (96..128) |i| try std.testing.expectApproxEqAbs(orig[i], v_neox[i], 1e-6);

    var inv_f: [HEAD_DIM / 2]f32 = undefined;
    initNeoxPartialInvFreq(&inv_f, 1_000_000.0, 1.0);
    var v_il: [HEAD_DIM]f32 = orig;
    applyRopeInterleaved(&v_il, 1, 5, &inv_f);
    const exp0 = orig[0] * @cos(5.0 * inv_f[0]) - orig[1] * @sin(5.0 * inv_f[0]);
    const exp1 = orig[1] * @cos(5.0 * inv_f[0]) + orig[0] * @sin(5.0 * inv_f[0]);
    try std.testing.expectApproxEqAbs(exp0, v_il[0], 1e-5);
    try std.testing.expectApproxEqAbs(exp1, v_il[1], 1e-5);
}

test "lfm3 ShortConv L=7 tree parent-walk matches sequential execution" {
    var cw: [CONV_W][HIDDEN]f32 = undefined;
    for (0..CONV_W) |tap| {
        for (0..HIDDEN) |ch| cw[tap][ch] = 0.05 * @as(f32, @floatFromInt(tap + 1)) * @sin(@as(f32, @floatFromInt(ch + 1)));
    }
    var seq_state: [CONV_STATE_LEN][HIDDEN]f32 = @splat(@splat(0.0));
    var tree_state: [CONV_STATE_LEN][HIDDEN]f32 = @splat(@splat(0.0));

    // Seed 3 initial committed tokens
    var bx_seed: [1][HIDDEN]f32 = undefined;
    var c_seed: [1][HIDDEN]f32 = undefined;
    var out_seed: [HIDDEN]f32 = undefined;
    const p_root = [_]i8{-1};
    for (0..3) |step| {
        for (0..HIDDEN) |ch| {
            bx_seed[0][ch] = @cos(@as(f32, @floatFromInt(step * 17 + ch)));
            c_seed[0][ch] = 0.5 + 0.01 * @as(f32, @floatFromInt(step));
        }
        shortConvStepTree(&cw, &seq_state, &bx_seed, &c_seed, &p_root, &out_seed, HIDDEN);
        commitShortConvPath(&seq_state, &bx_seed, &.{0});
        shortConvStepTree(&cw, &tree_state, &bx_seed, &c_seed, &p_root, &out_seed, HIDDEN);
        commitShortConvPath(&tree_state, &bx_seed, &.{0});
    }

    // Compare branch [0 -> 1 -> 3] vs sequential [0, 1, 3] (while decoy sibling [2] attaches to [0])
    var bx_tree: [4][HIDDEN]f32 = undefined;
    var c_tree: [4][HIDDEN]f32 = undefined;
    for (0..4) |r| {
        for (0..HIDDEN) |ch| {
            bx_tree[r][ch] = @sin(@as(f32, @floatFromInt((r + 1) * 31 + ch)));
            c_tree[r][ch] = 0.25 * @as(f32, @floatFromInt(r + 1));
        }
    }
    const parent = [_]i8{ -1, 0, 0, 1 };
    var out_tree: [4 * HIDDEN]f32 = undefined;
    shortConvStepTree(&cw, &tree_state, &bx_tree, &c_tree, &parent, &out_tree, HIDDEN);

    var out_seq: [3][HIDDEN]f32 = undefined;
    for ([3]usize{ 0, 1, 3 }, 0..) |r, idx| {
        shortConvStepTree(&cw, &seq_state, bx_tree[r .. r + 1], c_tree[r .. r + 1], &p_root, &out_seq[idx], HIDDEN);
        commitShortConvPath(&seq_state, bx_tree[r .. r + 1], &.{0});
    }
    commitShortConvPath(&tree_state, &bx_tree, &.{ 0, 1, 3 });

    for ([3]usize{ 0, 1, 3 }, 0..) |r, idx| {
        for (0..HIDDEN) |ch| try std.testing.expectApproxEqAbs(out_seq[idx][ch], out_tree[r * HIDDEN + ch], 1e-5);
    }
    for (0..CONV_STATE_LEN) |s| {
        for (0..HIDDEN) |ch| try std.testing.expectApproxEqAbs(seq_state[s][ch], tree_state[s][ch], 1e-5);
    }
}

test "lfm3 fastExpV16 matches std exp to FP32 precision" {
    const xs = [_]f32{ -60.0, -20.0, -5.0, -1.5, -0.5, -0.1, 0.0, 0.1, 0.5, 1.5, 3.0, 10.0, 20.0, 40.0, -0.001, 0.001 };
    const got: [16]f32 = fastExpV16(xs);
    for (xs, 0..) |x, i| {
        const ref = @exp(x);
        const rel = @abs(got[i] - ref) / @max(ref, 1e-30);
        try std.testing.expect(rel < 1e-5);
    }
}

test "lfm3 cpuIronMatmulBatch AVX-512 VNNI matches dequantTile reference across B=1,4,16" {
    const a = std.testing.allocator;
    const M: usize = 32;
    const K: usize = 256;
    const mi: usize = 8;

    const w_f32 = try a.alloc(f32, M * K);
    defer a.free(w_f32);
    for (0..M * K) |i| w_f32[i] = @sin(@as(f32, @floatFromInt(i * 13 + 7)) * 0.017) * 0.8;

    const w_iron = try a.alloc(u8, iron.matrixBytes(M, K));
    defer a.free(w_iron);
    iron.quantizeMatrixF32(w_f32, w_iron, M, K, mi);

    const w_dq = try a.alloc(f32, M * K);
    defer a.free(w_dq);
    const tb = iron.tileBytes(mi, K);
    for (0..M / mi) |ti| {
        iron.dequantTile(w_iron[ti * tb .. (ti + 1) * tb], mi * K, w_dq[ti * mi * K .. (ti + 1) * mi * K]);
    }

    var pool: q4.ThreadPool = .{};
    pool.init(4);
    defer pool.deinit();

    const xs = try a.alloc(f32, 16 * K);
    defer a.free(xs);
    for (0..16 * K) |i| xs[i] = @cos(@as(f32, @floatFromInt(i * 29 + 3)) * 0.013);

    const out = try a.alloc(f32, 16 * M);
    defer a.free(out);

    for ([_]usize{ 1, 4, 16 }) |B| {
        @memset(out, 0.0);
        cpuIronMatmulBatch(&pool, w_iron, xs, K, out, M, B, M, K, mi);
        for (0..B) |t| {
            var ref_row: [M]f32 = undefined;
            for (0..M) |r| {
                var sum: f32 = 0.0;
                for (0..K) |k| sum += w_dq[r * K + k] * xs[t * K + k];
                ref_row[r] = sum;
            }
            const cos = cosineF32(out[t * M .. (t + 1) * M], &ref_row);
            try std.testing.expect(cos > 0.9997);
        }
    }
}
