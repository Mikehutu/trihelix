//! Pure-Zig AMD XDNA 2 (AIE2P) NPU Joint Decision-Model Engine for `Clef-Flash` (9.1B, `clef_qwen35`).
//!
//! 0% GPU, 0.00% idle CPU, zero MLIR-AIE kernel recompilation:
//!   - Zero-copy `mmap` loader for `clef_qwen35` `.xdna` checkpoints (100% power-of-two NPU tiles)
//!   - ~99% of 32-layer Qwen3.5 9B (`H=4096, FF=12288`) FLOPs execute directly on `universal_int4_b16.xclbin`
//!     (`b16_12k`, `b16_9k`, `b16_out`) via ONE shared PDI with zero odd `K=512` CPU tails,
//!     plus full Zen 5 AVX-512 VNNI `ironMatvecCpuSlice` CPU fallback (`cpu` mode)
//!   - 6-layer `1024`-d Joint Schema Cross-Attention Decoder
//!     (2 option-routing blocks + 4 joint field self+cross-attention blocks + 4096->1024->1 scorer MLP)
//!     evaluating ALL questions and ALL options jointly in ONE forward pass
//!   - Zero-downtime hot-reloadable `.chead` (`CHEAD001`) decision-head checkpoints (`POST /v1/reload-head`),
//!     plus `extract-clef-features` `.cfeat` exporter

const std = @import("std");
const builtin = @import("builtin");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const tok_mod = @import("tokenizer.zig");
const q4 = @import("qwen4_ops.zig");
const xfmt = @import("xdna_format.zig");
const kev_npu = @import("kev_npu.zig");
const win = hrx.win;

pub const N_LAYERS: usize = 32;
pub const N_GDN: usize = 24;
pub const N_FULL: usize = 8;
pub const HIDDEN: usize = 4096;
pub const FFN_DIM: usize = 12288;
pub const N_HEADS: usize = 16;
pub const N_KV: usize = 4;
pub const HEAD_DIM: usize = 256;
pub const N_ROT: usize = 64;
pub const N_ROUTING: usize = 2;
pub const N_JOINT: usize = 4;
pub const N_DEC_LAYERS: usize = 6;
pub const DEC_DIM: usize = 1024;
pub const DEC_FFN: usize = 4096;
pub const DEC_HEADS: usize = 16;
pub const DEC_HEAD_DIM: usize = 64;
pub const MAX_CTX: usize = 2048;
pub const PF_MAX: usize = 768;
pub const MAX_PREFIX_SLOTS: usize = 16;
pub const DEFAULT_PREFIX_SLOTS: usize = 8;
pub const RECENT_RING_LEN: usize = 8;
pub const MIN_LCP_GAIN: usize = 16;

fn readEnvUsize(name: [*:0]const u8, default_val: usize) usize {
    var buf: [64]u8 = undefined;
    const s = hrx.getEnvCompat(name, &buf) orelse return default_val;
    return std.fmt.parseInt(usize, s, 10) catch default_val;
}

const B16_SLOT_I32: usize = 9232;
const B16_SLOT_BYTES: usize = B16_SLOT_I32 * 4;
const C16_SLOT_BF16: usize = 128;
const C16_SLOT_BYTES_12K: usize = ((12288 / 8) * C16_SLOT_BF16) * 2;
const C16_SLOT_BYTES_9K: usize = ((9216 / 8) * C16_SLOT_BF16) * 2;
const C16_SLOT_BYTES_OUT: usize = ((2048 / 4) * C16_SLOT_BF16) * 2;
const PF_B16_SLOTS: usize = 48;
const V8 = @Vector(8, f32);
const V16 = @Vector(16, f32);

pub const CFEAT_MAGIC = "CFEAT001".*;
pub const CHEAD_MAGIC = "CHEAD001".*;

pub const CfeatHeader = extern struct {
    magic: [8]u8 = CFEAT_MAGIC,
    version: u32 = 1,
    feat_dim: u32 = 4 * DEC_DIM,
    n_examples: u32 = 0,
    n_options: u32 = 0,
    checksum: u64 = 0,
};

pub const CfeatExample = extern struct {
    opt_start: u32,
    n_options: u32,
    label_idx: u32,
    is_val: u32,
    weight: f32 = 1.0,
    reserved: u32 = 0,
};

pub const CfeatOptionMeta = extern struct {
    prior: f32,
    cosine: f32,
};

pub const CheadHeader = extern struct {
    magic: [8]u8 = CHEAD_MAGIC,
    version: u32 = 1,
    feat_dim: u32 = 4 * DEC_DIM,
    dec_dim: u32 = DEC_DIM,
    scales: [3]f32 = .{ 1.0, 1.0, 1.0 },
    val_ce: f32 = 0.0,
    val_brier: f32 = 0.0,
    val_acc: f32 = 0.0,
    steps_trained: u32 = 0,
    checksum: u64 = 0,
};

fn printf(comptime fmt: []const u8, args: anytype) void {
    if (comptime builtin.is_test) return;
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    if (comptime hrx.is_supported) {
        if (win.GetStdHandle(win.STD_OUTPUT_HANDLE)) |h| {
            var w: win.DWORD = 0;
            _ = win.WriteFile(h, s.ptr, @intCast(s.len), &w, null);
        }
    }
}

fn nowUs(freq: i64) f64 {
    if (comptime hrx.is_supported) {
        var t: i64 = 0;
        _ = win.QueryPerformanceCounter(&t);
        if (freq > 0) {
            return @as(f64, @floatFromInt(t)) * 1_000_000.0 / @as(f64, @floatFromInt(freq));
        }
    }
    return 0.0;
}

fn readFileAll(a: std.mem.Allocator, path: [*:0]const u8) ![]u8 {
    var io_threaded: std.Io.Threaded = .init(a, .{});
    defer io_threaded.deinit();
    const io = io_threaded.io();
    return std.Io.Dir.cwd().readFileAlloc(io, std.mem.span(path), a, .limited(512 * 1024 * 1024));
}

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

inline fn softplus(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

inline fn erfApprox(x: f32) f32 {
    const sign: f32 = if (x < 0.0) -1.0 else 1.0;
    const ax: f32 = @abs(x);
    const t: f32 = 1.0 / (1.0 + 0.3275911 * ax);
    const y: f32 = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * @exp(-ax * ax);
    return sign * y;
}

inline fn geluErf(x: f32) f32 {
    return 0.5 * x * (1.0 + erfApprox(x * 0.7071067811865475));
}

fn l2NormInPlace(v: []f32, eps: f32) void {
    var ss: f32 = 0.0;
    for (v) |x| ss += x * x;
    const inv = 1.0 / @sqrt(ss + eps);
    for (v) |*x| x.* *= inv;
}

fn layerNorm(out: []f32, x: []const f32, w: []const f32, b: []const f32, eps: f32) void {
    const n = x.len;
    var mean: f64 = 0.0;
    for (x) |v| mean += v;
    mean /= @as(f64, @floatFromInt(n));
    var vsum: f64 = 0.0;
    for (x) |v| {
        const d = @as(f64, v) - mean;
        vsum += d * d;
    }
    const inv_std: f32 = @floatCast(1.0 / @sqrt(vsum / @as(f64, @floatFromInt(n)) + @as(f64, eps)));
    const mf: f32 = @floatCast(mean);
    for (0..n) |i| {
        out[i] = (x[i] - mf) * inv_std * w[i] + b[i];
    }
}

fn applyPartialRope(x: []f32, n_heads: usize, head_dim: usize, n_rot: usize, pos: usize, theta: f32) void {
    const half = n_rot / 2;
    const fpos: f32 = @floatFromInt(pos);
    const frot: f32 = @floatFromInt(n_rot);
    for (0..half) |i| {
        const exp_v = -2.0 * @as(f32, @floatFromInt(i)) / frot;
        const angle = fpos * std.math.pow(f32, theta, exp_v);
        const ca = @cos(angle);
        const sa = @sin(angle);
        for (0..n_heads) |h| {
            const base = h * head_dim;
            const x0 = x[base + i];
            const x1 = x[base + i + half];
            x[base + i] = x0 * ca - x1 * sa;
            x[base + i + half] = x0 * sa + x1 * ca;
        }
    }
}

pub fn dequantQ8RowF32(src: []const u8, out: []f32) void {
    const nb = out.len / 32;
    for (0..nb) |b| {
        const bp = src.ptr + b * 34;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
        const qs: [*]const i8 = @ptrCast(bp + 2);
        const base = b * 32;
        for (0..32) |i| out[base + i] = d * @as(f32, @floatFromInt(qs[i]));
    }
}

// =============================================================================
// Universal B16 NPU Packet Builders (100% Power-of-Two Zero-Tail Execution!)
// =============================================================================

pub fn fillUnivB16K2kSlot(dst_ptr: [*]u8, M: usize, xs_flat: []const f32, in_stride: usize, k_off: usize, n_valid_in: usize) void {
    var pkt: [B16_SLOT_I32]i32 align(64) = undefined;
    pkt[0] = 2048;
    pkt[1] = 8;
    pkt[2] = @intCast((M / 32) / 8);
    pkt[3] = 16;
    for (4..16) |i| pkt[i] = 0;

    const b_i8: [*]i8 = @ptrCast(&pkt[16]);
    const b_sc: [*]u16 = @ptrCast(@alignCast(&pkt[16 + 8192]));
    const b_bb: [*]i16 = @ptrCast(@alignCast(&pkt[16 + 8192 + 512]));
    const n_groups: usize = 2048 / 32;
    const n_valid: usize = @min(16, n_valid_in);
    const abs_lim: V16 = @splat(127.0);
    const neg_lim: V16 = @splat(-127.0);

    for (0..n_groups) |g| {
        const k0 = k_off + g * 32;
        for (0..n_valid) |t| {
            const s = xs_flat[t * in_stride + k0 ..][0..32];
            const v0: V16 = s[0..16].*;
            const v1: V16 = s[16..32].*;
            const amax = @reduce(.Max, @max(@abs(v0), @abs(v1)));
            const sc: f32 = amax / 127.0;
            const inv: f32 = if (amax > 1e-30) 127.0 / amax else 0.0;
            b_sc[g * 16 + t] = iron.f32ToBf16(sc);

            const vinv: V16 = @splat(inv);
            const q0_v: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v0 * vinv))));
            const q1_v: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v1 * vinv))));
            const q0: [16]i32 = q0_v;
            const q1: [16]i32 = q1_v;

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

fn fillUnivB16K4kSlot(dst_ptr: [*]u8, xs_flat: []const f32, in_stride: usize, k_off: usize, n_valid_in: usize) void {
    var pkt: [B16_SLOT_I32]i32 align(64) = undefined;
    pkt[0] = 4096;
    pkt[1] = 4;
    pkt[2] = (2048 / 32) / 4;
    pkt[3] = 8;
    for (4..16) |i| pkt[i] = 0;

    const b_i8: [*]i8 = @ptrCast(&pkt[16]);
    const b_sc: [*]u16 = @ptrCast(@alignCast(&pkt[16 + 8192]));
    const b_bb: [*]i16 = @ptrCast(@alignCast(&pkt[16 + 8192 + 512]));
    const n_groups: usize = 4096 / 32;
    const n_valid: usize = @min(8, n_valid_in);
    const abs_lim: V16 = @splat(127.0);
    const neg_lim: V16 = @splat(-127.0);

    for (0..n_groups) |g| {
        const k0 = k_off + g * 32;
        const base0 = (g * 2 + 0) * 128;
        const base1 = (g * 2 + 1) * 128;
        for (0..n_valid) |t| {
            const s = xs_flat[t * in_stride + k0 ..][0..32];
            const v0: V16 = s[0..16].*;
            const v1: V16 = s[16..32].*;
            const amax = @reduce(.Max, @max(@abs(v0), @abs(v1)));
            const sc: f32 = amax / 127.0;
            const inv: f32 = if (amax > 1e-30) 127.0 / amax else 0.0;
            b_sc[g * 8 + t] = iron.f32ToBf16(sc);

            const vinv: V16 = @splat(inv);
            const q0_v: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v0 * vinv))));
            const q1_v: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v1 * vinv))));
            const q0: [16]i32 = q0_v;
            const q1: [16]i32 = q1_v;

            var sum_q: i32 = 0;
            inline for (0..16) |kl| {
                b_i8[base0 + kl * 8 + t] = @intCast(q0[kl]);
                b_i8[base1 + kl * 8 + t] = @intCast(q1[kl]);
                sum_q += q0[kl] + q1[kl];
            }
            b_bb[g * 8 + t] = @intCast(sum_q * 8);
        }
        for (n_valid..8) |t| {
            b_sc[g * 8 + t] = 0;
            b_bb[g * 8 + t] = 0;
            inline for (0..16) |kl| {
                b_i8[base0 + kl * 8 + t] = 0;
                b_i8[base1 + kl * 8 + t] = 0;
            }
        }
    }
    const src_bytes: [*]const u8 = @ptrCast(&pkt);
    @memcpy(dst_ptr[0..B16_SLOT_BYTES], src_bytes[0..B16_SLOT_BYTES]);
}

pub fn unpackUnivC16Slot(src_ptr: [*]const u8, M: usize, out_stride: usize, n_valid: usize, out_flat: []f32, accumulate: bool) void {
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
        if (accumulate) {
            for (0..nv) |t| {
                const dst = out_flat[t * out_stride + row0 ..][0..8];
                inline for (0..8) |r| dst[r] += blk[r][t];
            }
        } else {
            for (0..nv) |t| {
                const dst = out_flat[t * out_stride + row0 ..][0..8];
                inline for (0..8) |r| dst[r] = blk[r][t];
            }
        }
    }
}

fn unpackUnivC16K4kSlot(src_ptr: [*]const u8, out_stride: usize, row_off: usize, n_valid: usize, out_flat: []f32, accumulate: bool) void {
    const y_u16: [*]const u16 = @ptrCast(@alignCast(src_ptr));
    const n_chunks = 2048 / 4;
    const nv = @min(8, n_valid);
    const sh16: @Vector(8, u5) = @splat(16);
    for (0..n_chunks) |ch| {
        const base_c = ch * C16_SLOT_BF16;
        const row0 = row_off + ch * 4;
        var blk: [4][8]f32 = undefined;
        inline for (0..4) |r| {
            const v8_u16: @Vector(8, u16) = y_u16[base_c + r * 8 ..][0..8].*;
            const v8_f32: V8 = @bitCast(@as(@Vector(8, u32), v8_u16) << sh16);
            blk[r] = v8_f32;
        }
        if (accumulate) {
            for (0..nv) |t| {
                const dst = out_flat[t * out_stride + row0 ..][0..4];
                inline for (0..4) |r| dst[r] += blk[r][t];
            }
        } else {
            for (0..nv) |t| {
                const dst = out_flat[t * out_stride + row0 ..][0..4];
                inline for (0..4) |r| dst[r] = blk[r][t];
            }
        }
    }
}

fn runIronVnniBatch(
    comptime mi: usize,
    comptime K: usize,
    pool: *q4.ThreadPool,
    w_iron: []const u8,
    M: usize,
    xs_flat: []const f32,
    in_stride: usize,
    k_off: usize,
    n_tok: usize,
    out_flat: []f32,
    out_stride: usize,
    row_off: usize,
    q_qe: []i8,
    q_qo: []i8,
    q_dx: []f32,
    q_bias: []f32,
    qrefs: []q4.QuantXIronRef,
) void {
    const ng = K / 32;
    const half_k = K / 2;
    for (0..n_tok) |t| {
        qrefs[t] = q4.quantizeXIron(
            xs_flat[t * in_stride + k_off ..][0..K],
            q_qe[t * half_k .. (t + 1) * half_k],
            q_qo[t * half_k .. (t + 1) * half_k],
            q_dx[t * ng .. (t + 1) * ng],
            q_bias[t * ng .. (t + 1) * ng],
        );
    }
    const n_tiles = M / mi;
    const tb = iron.tileBytes(mi, K);
    const Ctx = struct {
        w: []const u8,
        qrefs: []const q4.QuantXIronRef,
        n_tok: usize,
        out: []f32,
        out_stride: usize,
        row_off: usize,
        tb: usize,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (t0..t1) |ti| {
                const tile = c.w[ti * c.tb .. (ti + 1) * c.tb];
                const rbase = c.row_off + ti * mi;
                var tok_i: usize = 0;
                while (tok_i + 4 <= c.n_tok) : (tok_i += 4) {
                    var y4: [4][mi]f32 = undefined;
                    q4.ironTileMatvecVnni(4, tile, c.qrefs[tok_i..][0..4].*, mi, K, &y4);
                    inline for (0..4) |b| @memcpy(c.out[(tok_i + b) * c.out_stride + rbase ..][0..mi], &y4[b]);
                }
                while (tok_i < c.n_tok) : (tok_i += 1) {
                    var y1: [1][mi]f32 = undefined;
                    q4.ironTileMatvecVnni(1, tile, .{c.qrefs[tok_i]}, mi, K, &y1);
                    @memcpy(c.out[tok_i * c.out_stride + rbase ..][0..mi], &y1[0]);
                }
            }
        }
    };
    const ctx = Ctx{ .w = w_iron, .qrefs = qrefs, .n_tok = n_tok, .out = out_flat, .out_stride = out_stride, .row_off = row_off, .tb = tb };
    pool.parallelForStep(n_tiles, 2, Ctx.run, @ptrCast(&ctx));
}

/// Parallel Q8_0 matmul over `n_rows` input vectors: `out[r, 0..M] = W_q8[M, K] @ x[r, 0..K] (+ bias)`.
fn matmulQ8Rows(
    pool: *q4.ThreadPool,
    w_q8: []const u8,
    bias: ?[]const f32,
    M: usize,
    K: usize,
    x_rows: []const f32,
    n_rows: usize,
    out_rows: []f32,
) void {
    const rb = (K / 32) * 34;
    const Ctx = struct {
        w: []const u8,
        b: ?[]const f32,
        M: usize,
        K: usize,
        rb: usize,
        x: []const f32,
        n_rows: usize,
        out: []f32,
        fn run(m0: usize, m1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            var m = m0;
            while (m + 4 <= m1) : (m += 4) {
                const w0 = c.w[m * c.rb .. (m + 1) * c.rb];
                const w1 = c.w[(m + 1) * c.rb .. (m + 2) * c.rb];
                const w2 = c.w[(m + 2) * c.rb .. (m + 3) * c.rb];
                const w3 = c.w[(m + 3) * c.rb .. (m + 4) * c.rb];
                for (0..c.n_rows) |r| {
                    const xr = c.x[r * c.K .. (r + 1) * c.K];
                    const orow = c.out[r * c.M .. (r + 1) * c.M];
                    const v4 = q4.dotQ8F32x4(w0, w1, w2, w3, xr);
                    if (c.b) |bp| {
                        orow[m + 0] = v4[0] + bp[m + 0];
                        orow[m + 1] = v4[1] + bp[m + 1];
                        orow[m + 2] = v4[2] + bp[m + 2];
                        orow[m + 3] = v4[3] + bp[m + 3];
                    } else {
                        orow[m + 0] = v4[0];
                        orow[m + 1] = v4[1];
                        orow[m + 2] = v4[2];
                        orow[m + 3] = v4[3];
                    }
                }
            }
            while (m < m1) : (m += 1) {
                const wm = c.w[m * c.rb .. (m + 1) * c.rb];
                const b_val: f32 = if (c.b) |bp| bp[m] else 0.0;
                for (0..c.n_rows) |r| {
                    const xr = c.x[r * c.K .. (r + 1) * c.K];
                    c.out[r * c.M + m] = q4.dotQ8F32(wm, xr) + b_val;
                }
            }
        }
    };
    const ctx = Ctx{ .w = w_q8, .b = bias, .M = M, .K = K, .rb = rb, .x = x_rows, .n_rows = n_rows, .out = out_rows };
    pool.parallelForStep(M, 16, Ctx.run, @ptrCast(&ctx));
}

// =============================================================================
// Exact Clef-Flash Joint Prompt Formatting (Sorted-Key Compact JSON!)
// =============================================================================

fn appendJsonStr(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(a, '"');
    var i: usize = 0;
    while (i < s.len) {
        if (i + 7 <= s.len and std.mem.eql(u8, s[i .. i + 7], "<<clef:")) {
            try out.appendSlice(a, "<<clef ");
            i += 7;
            continue;
        }
        const ch = s[i];
        i += 1;
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x08 => try out.appendSlice(a, "\\b"),
            0x0C => try out.appendSlice(a, "\\f"),
            else => {
                if (ch < 0x20) {
                    var ub: [6]u8 = undefined;
                    const us = std.fmt.bufPrint(&ub, "\\u{x:0>4}", .{ch}) catch unreachable;
                    try out.appendSlice(a, us);
                } else {
                    try out.append(a, ch);
                }
            },
        }
    }
    try out.append(a, '"');
}

fn appendSanitizedRawStr(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    var i: usize = 0;
    while (i < s.len) {
        if (i + 7 <= s.len and std.mem.eql(u8, s[i .. i + 7], "<<clef:")) {
            try out.appendSlice(a, "<<clef ");
            i += 7;
            continue;
        }
        try out.append(a, s[i]);
        i += 1;
    }
}

/// Serialize any JSON value compactly (`separators=[',', ':']`) with alphabetically sorted object keys.
pub fn writeSortedCompactJson(a: std.mem.Allocator, val: std.json.Value, out: *std.ArrayList(u8)) !void {
    switch (val) {
        .null => try out.appendSlice(a, "null"),
        .bool => |b| try out.appendSlice(a, if (b) "true" else "false"),
        .integer => |i| {
            var buf: [32]u8 = undefined;
            try out.appendSlice(a, std.fmt.bufPrint(&buf, "{d}", .{i}) catch unreachable);
        },
        .float => |f| {
            var buf: [64]u8 = undefined;
            try out.appendSlice(a, std.fmt.bufPrint(&buf, "{d}", .{f}) catch unreachable);
        },
        .number_string => |s| try out.appendSlice(a, s),
        .string => |s| try appendJsonStr(a, out, s),
        .array => |arr| {
            try out.append(a, '[');
            for (arr.items, 0..) |item, idx| {
                if (idx > 0) try out.append(a, ',');
                try writeSortedCompactJson(a, item, out);
            }
            try out.append(a, ']');
        },
        .object => |obj| {
            var keys: std.ArrayList([]const u8) = .empty;
            defer keys.deinit(a);
            var it = obj.iterator();
            while (it.next()) |e| try keys.append(a, e.key_ptr.*);
            std.mem.sort([]const u8, keys.items, {}, struct {
                fn lt(_: void, x: []const u8, y: []const u8) bool {
                    return std.mem.lessThan(u8, x, y);
                }
            }.lt);
            try out.append(a, '{');
            for (keys.items, 0..) |k, idx| {
                if (idx > 0) try out.append(a, ',');
                try appendJsonStr(a, out, k);
                try out.append(a, ':');
                try writeSortedCompactJson(a, obj.get(k).?, out);
            }
            try out.append(a, '}');
        },
    }
}

fn valueToClefText(a: std.mem.Allocator, val: std.json.Value) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    if (val == .string) {
        try appendSanitizedRawStr(a, &out, val.string);
    } else {
        try writeSortedCompactJson(a, val, &out);
    }
    return out.toOwnedSlice(a);
}

pub const ClefOptionSpec = struct {
    key: []u8,
    desc_raw: ?[]u8,
    json_piece: []u8,
};

pub const ClefQuestionSpec = struct {
    id: []u8,
    qtype: kev_npu.QuestionType,
    type_id: usize, // 0=noul, 1=choice, 2=score
    instructions_piece: []u8,
    options: []ClefOptionSpec,

    pub fn deinit(self: *ClefQuestionSpec, a: std.mem.Allocator) void {
        a.free(self.id);
        a.free(self.instructions_piece);
        for (self.options) |o| {
            a.free(o.key);
            if (o.desc_raw) |d| a.free(d);
            a.free(o.json_piece);
        }
        a.free(self.options);
    }
};

pub const ClefRequest = struct {
    state_piece: []u8,
    questions: []ClefQuestionSpec,

    pub fn deinit(self: *ClefRequest, a: std.mem.Allocator) void {
        a.free(self.state_piece);
        for (self.questions) |*q| q.deinit(a);
        a.free(self.questions);
    }
};

pub fn parseClefRequest(a: std.mem.Allocator, body: []const u8) !ClefRequest {
    var parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJson,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidRequest;
    const root = parsed.value.object;
    const state_val = root.get("state") orelse return error.MissingState;
    const qs_val = root.get("questions") orelse return error.MissingQuestions;
    if (qs_val != .object or qs_val.object.count() == 0) return error.InvalidQuestions;

    const state_piece = try valueToClefText(a, state_val);
    errdefer a.free(state_piece);

    var qlist: std.ArrayList(ClefQuestionSpec) = .empty;
    errdefer {
        for (qlist.items) |*q| q.deinit(a);
        qlist.deinit(a);
    }

    var qkeys: std.ArrayList([]const u8) = .empty;
    defer qkeys.deinit(a);
    {
        var qit = qs_val.object.iterator();
        while (qit.next()) |e| try qkeys.append(a, e.key_ptr.*);
        std.mem.sort([]const u8, qkeys.items, {}, struct {
            fn lt(_: void, x: []const u8, y: []const u8) bool {
                return std.mem.lessThan(u8, x, y);
            }
        }.lt);
    }

    for (qkeys.items) |qid| {
        const qv = qs_val.object.get(qid).?;
        if (qv != .object) return error.InvalidQuestion;
        const qobj = qv.object;
        const inst_val = qobj.get("instructions") orelse return error.MissingInstructions;
        if (inst_val == .null) return error.MissingInstructions;
        const type_val = qobj.get("type") orelse return error.MissingType;
        if (type_val != .string) return error.InvalidType;
        const tstr = type_val.string;

        var qtype: kev_npu.QuestionType = .choice;
        var type_id: usize = 1;
        if (std.mem.eql(u8, tstr, "noul")) {
            qtype = .noul;
            type_id = 0;
        } else if (std.mem.eql(u8, tstr, "choice")) {
            qtype = .choice;
            type_id = 1;
        } else if (std.mem.eql(u8, tstr, "score")) {
            qtype = .score;
            type_id = 2;
        } else return error.InvalidType;

        const crit_val = qobj.get("criteria") orelse std.json.Value{ .null = {} };
        var opts: std.ArrayList(ClefOptionSpec) = .empty;
        errdefer {
            for (opts.items) |o| {
                a.free(o.key);
                if (o.desc_raw) |d| a.free(d);
                a.free(o.json_piece);
            }
            opts.deinit(a);
        }

        const buildOpt = struct {
            fn make(alloc: std.mem.Allocator, qt: kev_npu.QuestionType, key_s: []const u8, desc_v: std.json.Value) !ClefOptionSpec {
                var desc_eff: ?[]u8 = null;
                if (desc_v != .null) {
                    desc_eff = try valueToClefText(alloc, desc_v);
                } else if (qt == .noul) {
                    desc_eff = try alloc.dupe(u8, if (std.mem.eql(u8, key_s, "true"))
                        "The proposition is true or the answer is yes."
                    else
                        "The proposition is false or the answer is no.");
                }
                errdefer if (desc_eff) |d| alloc.free(d);

                var jp: std.ArrayList(u8) = .empty;
                errdefer jp.deinit(alloc);
                try jp.append(alloc, '{');
                if (desc_v != .null) {
                    try jp.appendSlice(alloc, "\"description\":");
                    try writeSortedCompactJson(alloc, desc_v, &jp);
                    try jp.appendSlice(alloc, ",\"option_id\":");
                } else if (desc_eff) |d| {
                    try jp.appendSlice(alloc, "\"description\":");
                    try appendJsonStr(alloc, &jp, d);
                    try jp.appendSlice(alloc, ",\"option_id\":");
                } else {
                    try jp.appendSlice(alloc, "\"option_id\":");
                }
                try appendJsonStr(alloc, &jp, key_s);
                try jp.append(alloc, '}');
                return .{
                    .key = try alloc.dupe(u8, key_s),
                    .desc_raw = desc_eff,
                    .json_piece = try jp.toOwnedSlice(alloc),
                };
            }
        };

        switch (qtype) {
            .choice => {
                if (crit_val != .object or crit_val.object.count() == 0) return error.InvalidCriteria;
                var okeys: std.ArrayList([]const u8) = .empty;
                defer okeys.deinit(a);
                var oit = crit_val.object.iterator();
                while (oit.next()) |oe| try okeys.append(a, oe.key_ptr.*);
                std.mem.sort([]const u8, okeys.items, {}, struct {
                    fn lt(_: void, x: []const u8, y: []const u8) bool {
                        return std.mem.lessThan(u8, x, y);
                    }
                }.lt);
                for (okeys.items) |ok| {
                    try opts.append(a, try buildOpt.make(a, qtype, ok, crit_val.object.get(ok).?));
                }
            },
            .score => {
                if (crit_val != .array or crit_val.array.items.len < 2 or crit_val.array.items.len > 10) return error.InvalidCriteria;
                for (crit_val.array.items, 0..) |item, i| {
                    var kbuf: [16]u8 = undefined;
                    const ks = std.fmt.bufPrint(&kbuf, "{d}", .{i}) catch unreachable;
                    try opts.append(a, try buildOpt.make(a, qtype, ks, item));
                }
            },
            .noul => {
                for ([2][]const u8{ "false", "true" }) |k| {
                    const dv = if (crit_val == .object) (crit_val.object.get(k) orelse std.json.Value{ .null = {} }) else std.json.Value{ .null = {} };
                    try opts.append(a, try buildOpt.make(a, qtype, k, dv));
                }
            },
        }

        const q_id_dup = try a.dupe(u8, qid);
        errdefer a.free(q_id_dup);
        const inst_dup = try valueToClefText(a, inst_val);
        errdefer a.free(inst_dup);
        try qlist.append(a, .{
            .id = q_id_dup,
            .qtype = qtype,
            .type_id = type_id,
            .instructions_piece = inst_dup,
            .options = try opts.toOwnedSlice(a),
        });
    }

    return .{ .state_piece = state_piece, .questions = try qlist.toOwnedSlice(a) };
}

// =============================================================================
// General Multi-Slot Hit-Protected LRU LCP Prefix Cache (KV + GDN + Hidden)
// =============================================================================

pub const ClefPrefixSlot = struct {
    valid: bool = false,
    is_lcp: bool = false,
    hits: u64 = 0,
    last_tick: u64 = 0,
    tokens: std.ArrayList(u32) = .empty,
    cap_tok: usize = 0,
    hidden: []f32 = &.{},
    gdn_states: []f32 = &.{},
    gdn_convs: []f32 = &.{},
    kv_k: []f32 = &.{},
    kv_v: []f32 = &.{},

    fn deinit(self: *ClefPrefixSlot, a: std.mem.Allocator) void {
        self.tokens.deinit(a);
        if (self.hidden.len > 0) a.free(self.hidden);
        if (self.gdn_states.len > 0) a.free(self.gdn_states);
        if (self.gdn_convs.len > 0) a.free(self.gdn_convs);
        if (self.kv_k.len > 0) a.free(self.kv_k);
        if (self.kv_v.len > 0) a.free(self.kv_v);
    }
};

pub const ClefPrefixCache = struct {
    slots: [MAX_PREFIX_SLOTS]ClefPrefixSlot = @splat(.{}),
    max_slots: usize = DEFAULT_PREFIX_SLOTS,
    clock: u64 = 0,
    recent_tokens: [RECENT_RING_LEN]std.ArrayList(u32) = @splat(.empty),
    recent_head: usize = 0,

    pub fn init(max_slots_in: usize) ClefPrefixCache {
        return .{
            .max_slots = @min(MAX_PREFIX_SLOTS, max_slots_in),
        };
    }

    pub fn deinit(self: *ClefPrefixCache, a: std.mem.Allocator) void {
        for (&self.slots) |*sl| sl.deinit(a);
        for (&self.recent_tokens) |*rt| rt.deinit(a);
    }

    pub fn findLongestMatch(self: *const ClefPrefixCache, tokens: []const u32) ?usize {
        if (self.max_slots == 0) return null;
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (self.slots[0..self.max_slots], 0..) |*sl, i| {
            if (!sl.valid) continue;
            const n = sl.tokens.items.len;
            if (n <= best_len or n > tokens.len) continue;
            if (std.mem.eql(u32, tokens[0..n], sl.tokens.items)) {
                best_len = n;
                best_idx = i;
            }
        }
        return best_idx;
    }

    pub fn discoverLcpCheckpoint(self: *const ClefPrefixCache, tokens: []const u32, already_cached: usize) usize {
        if (self.max_slots == 0) return 0;
        var best_lcp: usize = 0;
        for (&self.recent_tokens) |*rt| {
            const prev = rt.items;
            if (prev.len == 0) continue;
            const limit = @min(tokens.len, prev.len);
            var lcp: usize = 0;
            while (lcp < limit and tokens[lcp] == prev[lcp]) : (lcp += 1) {}
            if (lcp > best_lcp) best_lcp = lcp;
        }
        if (best_lcp >= already_cached + MIN_LCP_GAIN and best_lcp <= tokens.len) {
            return best_lcp;
        }
        return 0;
    }

    pub fn recordRecent(self: *ClefPrefixCache, a: std.mem.Allocator, tokens: []const u32) !void {
        if (self.max_slots == 0 or tokens.len == 0) return;
        for (&self.recent_tokens) |*rt| {
            if (rt.items.len == tokens.len and std.mem.eql(u32, rt.items, tokens)) return;
        }
        var dst = &self.recent_tokens[self.recent_head];
        dst.clearRetainingCapacity();
        try dst.appendSlice(a, tokens);
        self.recent_head = (self.recent_head + 1) % RECENT_RING_LEN;
    }

    pub fn pickEvictSlot(self: *const ClefPrefixCache) usize {
        if (self.max_slots == 0) return 0;
        for (self.slots[0..self.max_slots], 0..) |*sl, i| {
            if (!sl.valid) return i;
        }
        var pick: ?usize = null;
        var min_tick: u64 = std.math.maxInt(u64);
        for (self.slots[0..self.max_slots], 0..) |*sl, i| {
            if (sl.hits == 0 and !sl.is_lcp and sl.last_tick < min_tick) {
                min_tick = sl.last_tick;
                pick = i;
            }
        }
        if (pick) |p| return p;
        min_tick = std.math.maxInt(u64);
        for (self.slots[0..self.max_slots], 0..) |*sl, i| {
            if (sl.hits == 0 and sl.last_tick < min_tick) {
                min_tick = sl.last_tick;
                pick = i;
            }
        }
        if (pick) |p| return p;
        var best: usize = 0;
        min_tick = std.math.maxInt(u64);
        for (self.slots[0..self.max_slots], 0..) |*sl, i| {
            if (sl.last_tick < min_tick) {
                min_tick = sl.last_tick;
                best = i;
            }
        }
        return best;
    }

    pub fn saveSlot(
        self: *ClefPrefixCache,
        a: std.mem.Allocator,
        tokens: []const u32,
        hidden_all: []const f32,
        gdn_states: []const f32,
        gdn_convs: []const f32,
        kv_k: []const f32,
        kv_v: []const f32,
        is_lcp: bool,
    ) !void {
        if (self.max_slots == 0 or tokens.len == 0) return;
        const len = tokens.len;
        if (len > MAX_CTX) return error.SequenceTooLong;
        const kv_stride = kv_k.len / N_FULL;
        if (kv_k.len != N_FULL * kv_stride or kv_v.len != N_FULL * kv_stride or len * 1024 > kv_stride or hidden_all.len < len * HIDDEN) {
            return error.SequenceTooLong;
        }
        for (self.slots[0..self.max_slots]) |*sl| {
            if (sl.valid and sl.tokens.items.len == len and std.mem.eql(u32, sl.tokens.items, tokens)) {
                self.clock += 1;
                sl.last_tick = self.clock;
                if (is_lcp) sl.is_lcp = true;
                return;
            }
        }
        const idx = self.pickEvictSlot();
        var sl = &self.slots[idx];
        sl.valid = false;
        if (sl.gdn_states.len == 0) {
            sl.gdn_states = try a.alloc(f32, gdn_states.len);
            errdefer {
                a.free(sl.gdn_states);
                sl.gdn_states = &.{};
            }
            sl.gdn_convs = try a.alloc(f32, gdn_convs.len);
        }
        if (len > sl.cap_tok) {
            const new_hidden = try a.alloc(f32, len * HIDDEN);
            errdefer a.free(new_hidden);
            const new_k = try a.alloc(f32, N_FULL * len * 1024);
            errdefer a.free(new_k);
            const new_v = try a.alloc(f32, N_FULL * len * 1024);
            if (sl.hidden.len > 0) a.free(sl.hidden);
            if (sl.kv_k.len > 0) a.free(sl.kv_k);
            if (sl.kv_v.len > 0) a.free(sl.kv_v);
            sl.hidden = new_hidden;
            sl.kv_k = new_k;
            sl.kv_v = new_v;
            sl.cap_tok = len;
        }
        @memcpy(sl.hidden[0 .. len * HIDDEN], hidden_all[0 .. len * HIDDEN]);
        @memcpy(sl.gdn_states, gdn_states);
        @memcpy(sl.gdn_convs, gdn_convs);
        for (0..N_FULL) |fi| {
            @memcpy(
                sl.kv_k[fi * len * 1024 .. (fi + 1) * len * 1024],
                kv_k[fi * kv_stride ..][0 .. len * 1024],
            );
            @memcpy(
                sl.kv_v[fi * len * 1024 .. (fi + 1) * len * 1024],
                kv_v[fi * kv_stride ..][0 .. len * 1024],
            );
        }
        sl.tokens.clearRetainingCapacity();
        try sl.tokens.appendSlice(a, tokens);
        self.clock += 1;
        sl.last_tick = self.clock;
        sl.hits = 0;
        sl.is_lcp = is_lcp;
        sl.valid = true;
    }
};

// =============================================================================
// Clef-Flash Weights & 6-Layer Joint Schema Decoder Structs
// =============================================================================

const ClefBackboneLayer = struct {
    is_full: bool,
    attn_norm: []const f32,
    post_norm: []const f32,

    // 100% power-of-two NPU BOs + mmap slice refs for CPU fallback
    bo_qkv_k0: ?hrx.Buffer = null,
    bo_qkv_k1: ?hrx.Buffer = null,
    qkv_k0: []const u8,
    qkv_k1: []const u8,
    v_k4096: []const u8 = &.{}, // Full-Attn only (Zen5 VNNI)
    bo_out_m0: ?hrx.Buffer = null,
    bo_out_m1: ?hrx.Buffer = null,
    out_m0: []const u8,
    out_m1: []const u8,

    ssm_ba: []const f32 = &.{},
    ssm_conv_w: []const f32 = &.{},
    ssm_dt: []const f32 = &.{},
    ssm_a: []const f32 = &.{},
    ssm_norm: []const f32 = &.{},
    q_norm: []const f32 = &.{},
    k_norm: []const f32 = &.{},

    bo_gate_k0: ?hrx.Buffer = null,
    bo_gate_k1: ?hrx.Buffer = null,
    gate_k0: []const u8,
    gate_k1: []const u8,
    bo_up_k0: ?hrx.Buffer = null,
    bo_up_k1: ?hrx.Buffer = null,
    up_k0: []const u8,
    up_k1: []const u8,
    bo_down_m0: [3]?hrx.Buffer = @splat(null),
    bo_down_m1: [3]?hrx.Buffer = @splat(null),
    down_m0: [3][]const u8,
    down_m1: [3][]const u8,

    fn deinit(self: *ClefBackboneLayer) void {
        for (0..3) |i| {
            if (self.bo_down_m1[i]) |*b| b.deinit();
            if (self.bo_down_m0[i]) |*b| b.deinit();
        }
        if (self.bo_up_k1) |*b| b.deinit();
        if (self.bo_up_k0) |*b| b.deinit();
        if (self.bo_gate_k1) |*b| b.deinit();
        if (self.bo_gate_k0) |*b| b.deinit();
        if (self.bo_out_m1) |*b| b.deinit();
        if (self.bo_out_m0) |*b| b.deinit();
        if (self.bo_qkv_k1) |*b| b.deinit();
        if (self.bo_qkv_k0) |*b| b.deinit();
    }
};

const DecNorm = struct { w: []const f32, b: []const f32 };
const DecAttn = struct {
    wq: []const u8,
    bq: []const f32,
    wk: []const u8,
    bk: []const f32,
    wv: []const u8,
    bv: []const f32,
    wo: []const u8,
    bo: []const f32,
};
const DecLayer = struct {
    is_routing: bool,
    cn_kv: DecNorm = undefined,
    sn: DecNorm = undefined,
    self_attn: DecAttn = undefined,
    cn: DecNorm,
    cross_attn: DecAttn,
    fn_norm: DecNorm,
    f_up_w: []const u8,
    f_up_b: []const f32,
    f_dn_w: []const u8,
    f_dn_b: []const f32,
};

fn asF32Slice(bytes: []const u8) []const f32 {
    return std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(bytes)));
}

pub fn uploadBo(ctx: *const hrx.Context, src: []const u8) !hrx.Buffer {
    var bo = try ctx.allocBuffer(src.len);
    errdefer bo.deinit();
    @memcpy(bo.bytes(), src);
    try bo.flush();
    return bo;
}

pub const Span = struct { start: usize, end: usize };

pub const ClefEngine = struct {
    a: std.mem.Allocator,
    ctx: ?*const hrx.Context,
    freq: i64,
    xf: xfmt.XdnaFile,
    tok: tok_mod.Tokenizer,
    pool: q4.ThreadPool,

    // Special tokens for ChatML / think tags
    tok_im_start: u32,
    tok_im_end: u32,
    tok_think_open: u32,
    tok_think_close: u32,

    // Shared single-PDI `universal_int4_b16.xclbin` + Dual-BO Fused Chaining Scratch (null in CPU-only mode)
    mexe_b16: ?hrx.MultiExecutable = null,
    exe_b16_12k: ?hrx.Executable = null,
    exe_b16_9k: ?hrx.Executable = null,
    exe_b16_out: ?hrx.Executable = null,
    bo_b16: ?hrx.Buffer = null,
    bo_b16_b: ?hrx.Buffer = null,
    bo_c16_12k: ?hrx.Buffer = null,
    bo_c16_12k_b: ?hrx.Buffer = null,
    bo_c16_9k: ?hrx.Buffer = null,
    bo_c16_9k_b: ?hrx.Buffer = null,
    bo_c16_out: ?hrx.Buffer = null,
    bo_c16_out_b: ?hrx.Buffer = null,

    // Per-request micro-profile accumulators (us)
    prof_pack_us: f64 = 0.0,
    prof_npu_us: f64 = 0.0,
    prof_mix_us: f64 = 0.0,

    // Backbone + Embeddings
    layers: [N_LAYERS]ClefBackboneLayer,
    token_embd_q8: []const u8,
    output_embd_q8: []const u8,
    output_norm: []const f32,
    rope_theta: f32,
    rms_eps: f32,
    ln_eps: f32,
    vocab_size: usize,

    // Joint Schema Decoder Head
    hidden_norm: DecNorm,
    opt_sum_norm: DecNorm,
    field_norm: DecNorm,
    opt_norm: DecNorm,
    proj_memory: []const u8,
    proj_question: []const u8,
    proj_opt_q: []const u8,
    proj_global: []const u8,
    proj_opt_ctx: []const u8,
    proj_opt_lex: []const u8,
    type_embd: []const f32, // [3 * 1024]
    dec_layers: [N_DEC_LAYERS]DecLayer,

    // Mutable scorer parameters for live zero-downtime `.chead` hot-reload
    scorer_w: []f32, // [1024 * 4096]
    scorer_b: []f32, // [1024]
    scorer_out_w: []f32, // [1024]
    scorer_out_b: f32,
    scales: [3]f32,
    head_tag: [128]u8,
    head_tag_len: usize,

    // Immutable system-prompt prefix cache (strictly causal Qwen3.5 backbone)
    sys_tokens: []u32,
    sys_hidden: []f32,
    sys_gdn_states: []f32,
    sys_gdn_convs: []f32,
    sys_kv_k: []f32,
    sys_kv_v: []f32,
    prefix_cache: ClefPrefixCache,

    // Hybrid XDNA 2 NPU + Zen 5 AVX-512 VNNI tuning
    cpu_split_enabled: bool = true,
    npu_pct_2k: usize = 55,
    npu_pct_4k: usize = 35,

    // Backbone state + prefill scratch
    gdn_states: []f32,
    gdn_convs: []f32,
    kv_k: []f32,
    kv_v: []f32,
    x_buf: []f32,
    xn_buf: []f32,
    qkvz_buf: []f32,
    v_full_buf: []f32,
    mix4k_buf: []f32,
    ffn_gate_buf: []f32,
    ffn_up_buf: []f32,
    proj_out_buf: []f32,
    gdn_betas: []f32,
    gdn_decays: []f32,
    q_qe: []i8,
    q_qo: []i8,
    q_dx: []f32,
    q_bias: []f32,
    q_refs: []q4.QuantXIronRef,

    pub fn init(
        a: std.mem.Allocator,
        ctx: ?*const hrx.Context,
        freq: i64,
        b16_dir: []const u8,
        xdna_path: [*:0]const u8,
        head_override_path: ?[*:0]const u8,
    ) !*ClefEngine {
        if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
        const t0 = nowUs(freq);
        const eng = try a.create(ClefEngine);
        errdefer a.destroy(eng);

        eng.a = a;
        eng.ctx = ctx;
        eng.freq = freq;
        eng.head_tag = @splat(0);
        const def_tag = "base";
        @memcpy(eng.head_tag[0..def_tag.len], def_tag);
        eng.head_tag_len = def_tag.len;

        eng.xf = try xfmt.XdnaFile.openMmap(a, xdna_path);
        errdefer eng.xf.close();
        const arch = eng.xf.getStr("arch") orelse "";
        if (!std.mem.eql(u8, arch, "clef_qwen35")) return error.NotClefXdnaCheckpoint;

        eng.rope_theta = eng.xf.getF32("rope_theta") orelse 10_000_000.0;
        eng.rms_eps = eng.xf.getF32("rms_eps") orelse 1e-6;
        eng.ln_eps = eng.xf.getF32("ln_eps") orelse 1e-5;
        eng.vocab_size = eng.xf.getU32("vocab_size") orelse 248320;

        const tv = eng.xf.findTensor("tok.vocab") orelse return error.MissingTokenizer;
        const tm = eng.xf.findTensor("tok.merges") orelse return error.MissingTokenizer;
        eng.tok = try tok_mod.Tokenizer.loadFromBlobs(
            a,
            eng.xf.getU32("bos_id") orelse 248044,
            eng.xf.getU32("eos_id") orelse 248044,
            tv.data,
            tm.data,
        );
        errdefer eng.tok.deinit();

        eng.tok_im_start = eng.tok.piece_to_id.get("<|im_start|>") orelse 248045;
        eng.tok_im_end = eng.tok.piece_to_id.get("<|im_end|>") orelse 248046;
        eng.tok_think_open = eng.tok.piece_to_id.get("<think>") orelse 248068;
        eng.tok_think_close = eng.tok.piece_to_id.get("</think>") orelse 248069;

        eng.mexe_b16 = null;
        eng.exe_b16_12k = null;
        eng.exe_b16_9k = null;
        eng.exe_b16_out = null;
        eng.bo_b16 = null;
        eng.bo_b16_b = null;
        eng.bo_c16_12k = null;
        eng.bo_c16_12k_b = null;
        eng.bo_c16_9k = null;
        eng.bo_c16_9k_b = null;
        eng.bo_c16_out = null;
        eng.bo_c16_out_b = null;
        errdefer {
            if (eng.bo_c16_out_b) |*b| b.deinit();
            if (eng.bo_c16_out) |*b| b.deinit();
            if (eng.bo_c16_9k_b) |*b| b.deinit();
            if (eng.bo_c16_9k) |*b| b.deinit();
            if (eng.bo_c16_12k_b) |*b| b.deinit();
            if (eng.bo_c16_12k) |*b| b.deinit();
            if (eng.bo_b16_b) |*b| b.deinit();
            if (eng.bo_b16) |*b| b.deinit();
            if (eng.mexe_b16) |*m| m.deinit();
        }

        // Load universal_int4_b16.xclbin (3 shapes, 1 shared PDI) when NPU context is active
        if (ctx) |c| {
            var xb: [512]u8 = @splat(0);
            const xs = try std.fmt.bufPrint(xb[0..511], "{s}{c}universal_int4_b16.xclbin", .{ b16_dir, hrx.path_sep });
            xb[xs.len] = 0;
            var b0: [512]u8 = @splat(0);
            const s0 = try std.fmt.bufPrint(b0[0..511], "{s}{c}txn_b16_gdn_qkvz.bin", .{ b16_dir, hrx.path_sep });
            b0[s0.len] = 0;
            var b1: [512]u8 = @splat(0);
            const s1 = try std.fmt.bufPrint(b1[0..511], "{s}{c}txn_b16_moe_gate_up_and_full_qgkv.bin", .{ b16_dir, hrx.path_sep });
            b1[s1.len] = 0;
            var b2: [512]u8 = @splat(0);
            const s2 = try std.fmt.bufPrint(b2[0..511], "{s}{c}txn_b16_attn_gdn_out.bin", .{ b16_dir, hrx.path_sep });
            b2[s2.len] = 0;

            const xcl_b = try readFileAll(a, @ptrCast(&xb));
            defer a.free(xcl_b);
            const t0_b = try readFileAll(a, @ptrCast(&b0));
            defer a.free(t0_b);
            const t1_b = try readFileAll(a, @ptrCast(&b1));
            defer a.free(t1_b);
            const t2_b = try readFileAll(a, @ptrCast(&b2));
            defer a.free(t2_b);

            const specs = [3]hrx.MultiExecutable.EntrySpec{
                .{ .name = "b16_12k", .txn = t0_b },
                .{ .name = "b16_9k", .txn = t1_b },
                .{ .name = "b16_out", .txn = t2_b },
            };
            eng.mexe_b16 = try c.loadMultiExecutable(xcl_b, &specs);
            eng.exe_b16_12k = eng.mexe_b16.?.entry(0);
            eng.exe_b16_9k = eng.mexe_b16.?.entry(1);
            eng.exe_b16_out = eng.mexe_b16.?.entry(2);

            eng.bo_b16 = try c.allocBuffer(PF_B16_SLOTS * B16_SLOT_BYTES);
            eng.bo_b16_b = try c.allocBuffer(PF_B16_SLOTS * B16_SLOT_BYTES);
            eng.bo_c16_12k = try c.allocBuffer(PF_B16_SLOTS * C16_SLOT_BYTES_12K);
            eng.bo_c16_12k_b = try c.allocBuffer(PF_B16_SLOTS * C16_SLOT_BYTES_12K);
            eng.bo_c16_9k = try c.allocBuffer(PF_B16_SLOTS * C16_SLOT_BYTES_9K);
            eng.bo_c16_9k_b = try c.allocBuffer(PF_B16_SLOTS * C16_SLOT_BYTES_9K);
            eng.bo_c16_out = try c.allocBuffer(PF_B16_SLOTS * C16_SLOT_BYTES_OUT);
            eng.bo_c16_out_b = try c.allocBuffer(PF_B16_SLOTS * C16_SLOT_BYTES_OUT);
        }
        eng.prof_pack_us = 0.0;
        eng.prof_npu_us = 0.0;
        eng.prof_mix_us = 0.0;

        // Bind/upload all 32 backbone layers (mmap refs for CPU fallback + HRX BOs when ctx != null)
        var nb: [128]u8 = undefined;
        var loaded_l: usize = 0;
        errdefer for (0..loaded_l) |i| eng.layers[i].deinit();

        for (0..N_LAYERS) |l| {
            const is_full = ((l + 1) % 4 == 0);
            const an = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_norm", .{l})) orelse return error.MissingTensor;
            const pn = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.post_norm", .{l})) orelse return error.MissingTensor;
            const out0 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.out.m0", .{l})) orelse return error.MissingTensor;
            const out1 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.out.m1", .{l})) orelse return error.MissingTensor;
            const fg0 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate.k0", .{l})) orelse return error.MissingTensor;
            const fg1 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate.k1", .{l})) orelse return error.MissingTensor;
            const fu0 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_up.k0", .{l})) orelse return error.MissingTensor;
            const fu1 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_up.k1", .{l})) orelse return error.MissingTensor;

            var layer = ClefBackboneLayer{
                .is_full = is_full,
                .attn_norm = asF32Slice(an.data),
                .post_norm = asF32Slice(pn.data),
                .qkv_k0 = &.{},
                .qkv_k1 = &.{},
                .out_m0 = out0.data,
                .out_m1 = out1.data,
                .gate_k0 = fg0.data,
                .gate_k1 = fg1.data,
                .up_k0 = fu0.data,
                .up_k1 = fu1.data,
                .down_m0 = .{ &.{}, &.{}, &.{} },
                .down_m1 = .{ &.{}, &.{}, &.{} },
            };
            errdefer layer.deinit();

            for (0..3) |ki| {
                const t0e = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down.m0.k{d}", .{ l, ki })) orelse return error.MissingTensor;
                const t1e = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down.m1.k{d}", .{ l, ki })) orelse return error.MissingTensor;
                layer.down_m0[ki] = t0e.data;
                layer.down_m1[ki] = t1e.data;
                if (ctx) |c| {
                    layer.bo_down_m0[ki] = try uploadBo(c, t0e.data);
                    layer.bo_down_m1[ki] = try uploadBo(c, t1e.data);
                }
            }

            if (is_full) {
                const qk0 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.qk.k0", .{l})) orelse return error.MissingTensor;
                const qk1 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.qk.k1", .{l})) orelse return error.MissingTensor;
                const vv = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.v.k4096", .{l})) orelse return error.MissingTensor;
                const qn = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.q_norm", .{l})) orelse return error.MissingTensor;
                const kn = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.k_norm", .{l})) orelse return error.MissingTensor;
                layer.qkv_k0 = qk0.data;
                layer.qkv_k1 = qk1.data;
                layer.v_k4096 = vv.data;
                layer.q_norm = asF32Slice(qn.data);
                layer.k_norm = asF32Slice(kn.data);
                if (ctx) |c| {
                    layer.bo_qkv_k0 = try uploadBo(c, qk0.data);
                    layer.bo_qkv_k1 = try uploadBo(c, qk1.data);
                }
            } else {
                const q0 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.qkvz.k0", .{l})) orelse return error.MissingTensor;
                const q1 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.qkvz.k1", .{l})) orelse return error.MissingTensor;
                const ba = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ssm_ba", .{l})) orelse return error.MissingTensor;
                const cw = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ssm_conv_w", .{l})) orelse return error.MissingTensor;
                const dt = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ssm_dt", .{l})) orelse return error.MissingTensor;
                const sa = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ssm_a", .{l})) orelse return error.MissingTensor;
                const sn = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ssm_norm", .{l})) orelse return error.MissingTensor;
                layer.qkv_k0 = q0.data;
                layer.qkv_k1 = q1.data;
                layer.ssm_ba = asF32Slice(ba.data);
                layer.ssm_conv_w = asF32Slice(cw.data);
                layer.ssm_dt = asF32Slice(dt.data);
                layer.ssm_a = asF32Slice(sa.data);
                layer.ssm_norm = asF32Slice(sn.data);
                if (ctx) |c| {
                    layer.bo_qkv_k0 = try uploadBo(c, q0.data);
                    layer.bo_qkv_k1 = try uploadBo(c, q1.data);
                }
            }

            if (ctx) |c| {
                layer.bo_out_m0 = try uploadBo(c, out0.data);
                layer.bo_out_m1 = try uploadBo(c, out1.data);
                layer.bo_gate_k0 = try uploadBo(c, fg0.data);
                layer.bo_gate_k1 = try uploadBo(c, fg1.data);
                layer.bo_up_k0 = try uploadBo(c, fu0.data);
                layer.bo_up_k1 = try uploadBo(c, fu1.data);
            }

            eng.layers[l] = layer;
            loaded_l += 1;
        }

        // Bind embeddings & joint decoder head zero-copy from mmap
        eng.token_embd_q8 = (eng.xf.findTensor("token_embd.q8") orelse return error.MissingTensor).data;
        eng.output_embd_q8 = (eng.xf.findTensor("output_embd.q8") orelse return error.MissingTensor).data;
        eng.output_norm = asF32Slice((eng.xf.findTensor("output_norm") orelse return error.MissingTensor).data);

        const loadNorm = struct {
            fn get(xfp: *const xfmt.XdnaFile, base: []const u8) !DecNorm {
                var nb1: [96]u8 = undefined;
                var nb2: [96]u8 = undefined;
                const w = xfp.findTensor(try std.fmt.bufPrint(&nb1, "{s}.w", .{base})) orelse return error.MissingTensor;
                const b = xfp.findTensor(try std.fmt.bufPrint(&nb2, "{s}.b", .{base})) orelse return error.MissingTensor;
                return .{ .w = asF32Slice(w.data), .b = asF32Slice(b.data) };
            }
        };
        const loadAttn = struct {
            fn get(xfp: *const xfmt.XdnaFile, dl: usize, prefix: []const u8) !DecAttn {
                var bn: [96]u8 = undefined;
                return .{
                    .wq = (xfp.findTensor(try std.fmt.bufPrint(&bn, "dec.{d}.{s}_q.q8", .{ dl, prefix })) orelse return error.MissingTensor).data,
                    .bq = asF32Slice((xfp.findTensor(try std.fmt.bufPrint(&bn, "dec.{d}.{s}_q.b", .{ dl, prefix })) orelse return error.MissingTensor).data),
                    .wk = (xfp.findTensor(try std.fmt.bufPrint(&bn, "dec.{d}.{s}_k.q8", .{ dl, prefix })) orelse return error.MissingTensor).data,
                    .bk = asF32Slice((xfp.findTensor(try std.fmt.bufPrint(&bn, "dec.{d}.{s}_k.b", .{ dl, prefix })) orelse return error.MissingTensor).data),
                    .wv = (xfp.findTensor(try std.fmt.bufPrint(&bn, "dec.{d}.{s}_v.q8", .{ dl, prefix })) orelse return error.MissingTensor).data,
                    .bv = asF32Slice((xfp.findTensor(try std.fmt.bufPrint(&bn, "dec.{d}.{s}_v.b", .{ dl, prefix })) orelse return error.MissingTensor).data),
                    .wo = (xfp.findTensor(try std.fmt.bufPrint(&bn, "dec.{d}.{s}_o.q8", .{ dl, prefix })) orelse return error.MissingTensor).data,
                    .bo = asF32Slice((xfp.findTensor(try std.fmt.bufPrint(&bn, "dec.{d}.{s}_o.b", .{ dl, prefix })) orelse return error.MissingTensor).data),
                };
            }
        };

        eng.hidden_norm = try loadNorm.get(&eng.xf, "dec.hidden_norm");
        eng.opt_sum_norm = try loadNorm.get(&eng.xf, "dec.opt_sum_norm");
        eng.field_norm = try loadNorm.get(&eng.xf, "dec.field_norm");
        eng.opt_norm = try loadNorm.get(&eng.xf, "dec.opt_norm");
        eng.proj_memory = (eng.xf.findTensor("dec.proj_memory.q8") orelse return error.MissingTensor).data;
        eng.proj_question = (eng.xf.findTensor("dec.proj_question.q8") orelse return error.MissingTensor).data;
        eng.proj_opt_q = (eng.xf.findTensor("dec.proj_opt_q.q8") orelse return error.MissingTensor).data;
        eng.proj_global = (eng.xf.findTensor("dec.proj_global.q8") orelse return error.MissingTensor).data;
        eng.proj_opt_ctx = (eng.xf.findTensor("dec.proj_opt_ctx.q8") orelse return error.MissingTensor).data;
        eng.proj_opt_lex = (eng.xf.findTensor("dec.proj_opt_lex.q8") orelse return error.MissingTensor).data;
        eng.type_embd = asF32Slice((eng.xf.findTensor("dec.type_embd") orelse return error.MissingTensor).data);

        for (0..N_DEC_LAYERS) |dl| {
            const is_r = dl < N_ROUTING;
            var pbuf: [64]u8 = undefined;
            eng.dec_layers[dl] = .{
                .is_routing = is_r,
                .cn_kv = if (is_r) try loadNorm.get(&eng.xf, try std.fmt.bufPrint(&pbuf, "dec.{d}.cn_kv", .{dl})) else undefined,
                .sn = if (!is_r) try loadNorm.get(&eng.xf, try std.fmt.bufPrint(&pbuf, "dec.{d}.sn", .{dl})) else undefined,
                .self_attn = if (!is_r) try loadAttn.get(&eng.xf, dl, "s") else undefined,
                .cn = try loadNorm.get(&eng.xf, try std.fmt.bufPrint(&pbuf, "dec.{d}.cn", .{dl})),
                .cross_attn = try loadAttn.get(&eng.xf, dl, "c"),
                .fn_norm = try loadNorm.get(&eng.xf, try std.fmt.bufPrint(&pbuf, "dec.{d}.fn", .{dl})),
                .f_up_w = (eng.xf.findTensor(try std.fmt.bufPrint(&nb, "dec.{d}.f_up.q8", .{dl})) orelse return error.MissingTensor).data,
                .f_up_b = asF32Slice((eng.xf.findTensor(try std.fmt.bufPrint(&nb, "dec.{d}.f_up.b", .{dl})) orelse return error.MissingTensor).data),
                .f_dn_w = (eng.xf.findTensor(try std.fmt.bufPrint(&nb, "dec.{d}.f_dn.q8", .{dl})) orelse return error.MissingTensor).data,
                .f_dn_b = asF32Slice((eng.xf.findTensor(try std.fmt.bufPrint(&nb, "dec.{d}.f_dn.b", .{dl})) orelse return error.MissingTensor).data),
            };
        }

        eng.scorer_w = try a.dupe(f32, asF32Slice((eng.xf.findTensor("dec.scorer.w") orelse return error.MissingTensor).data));
        errdefer a.free(eng.scorer_w);
        eng.scorer_b = try a.dupe(f32, asF32Slice((eng.xf.findTensor("dec.scorer.b") orelse return error.MissingTensor).data));
        errdefer a.free(eng.scorer_b);
        eng.scorer_out_w = try a.dupe(f32, asF32Slice((eng.xf.findTensor("dec.scorer_out.w") orelse return error.MissingTensor).data));
        errdefer a.free(eng.scorer_out_w);
        eng.scorer_out_b = asF32Slice((eng.xf.findTensor("dec.scorer_out.b") orelse return error.MissingTensor).data)[0];
        const sc_sl = asF32Slice((eng.xf.findTensor("dec.scales") orelse return error.MissingTensor).data);
        eng.scales = .{ sc_sl[0], sc_sl[1], sc_sl[2] };

        if (head_override_path) |hp| {
            try eng.reloadHead(hp);
        }

        // Scratch & state buffers
        eng.gdn_states = try a.alloc(f32, N_GDN * 32 * 128 * 128);
        errdefer a.free(eng.gdn_states);
        eng.gdn_convs = try a.alloc(f32, N_GDN * 3 * 8192);
        errdefer a.free(eng.gdn_convs);
        eng.kv_k = try a.alloc(f32, N_FULL * MAX_CTX * 1024);
        errdefer a.free(eng.kv_k);
        eng.kv_v = try a.alloc(f32, N_FULL * MAX_CTX * 1024);
        errdefer a.free(eng.kv_v);

        eng.x_buf = try a.alloc(f32, PF_MAX * HIDDEN);
        errdefer a.free(eng.x_buf);
        eng.xn_buf = try a.alloc(f32, PF_MAX * HIDDEN);
        errdefer a.free(eng.xn_buf);
        eng.qkvz_buf = try a.alloc(f32, PF_MAX * 12288);
        errdefer a.free(eng.qkvz_buf);
        eng.v_full_buf = try a.alloc(f32, PF_MAX * 1024);
        errdefer a.free(eng.v_full_buf);
        eng.mix4k_buf = try a.alloc(f32, PF_MAX * 4096);
        errdefer a.free(eng.mix4k_buf);
        eng.ffn_gate_buf = try a.alloc(f32, PF_MAX * FFN_DIM);
        errdefer a.free(eng.ffn_gate_buf);
        eng.ffn_up_buf = try a.alloc(f32, PF_MAX * FFN_DIM);
        errdefer a.free(eng.ffn_up_buf);
        eng.proj_out_buf = try a.alloc(f32, PF_MAX * HIDDEN);
        errdefer a.free(eng.proj_out_buf);
        eng.gdn_betas = try a.alloc(f32, PF_MAX * 32);
        errdefer a.free(eng.gdn_betas);
        eng.gdn_decays = try a.alloc(f32, PF_MAX * 32);
        errdefer a.free(eng.gdn_decays);
        eng.q_qe = try a.alloc(i8, PF_MAX * (HIDDEN / 2));
        errdefer a.free(eng.q_qe);
        eng.q_qo = try a.alloc(i8, PF_MAX * (HIDDEN / 2));
        errdefer a.free(eng.q_qo);
        eng.q_dx = try a.alloc(f32, PF_MAX * (HIDDEN / 32));
        errdefer a.free(eng.q_dx);
        eng.q_bias = try a.alloc(f32, PF_MAX * (HIDDEN / 32));
        errdefer a.free(eng.q_bias);
        eng.q_refs = try a.alloc(q4.QuantXIronRef, PF_MAX);
        errdefer a.free(eng.q_refs);

        eng.cpu_split_enabled = readEnvUsize("TRIHELIX_CLEF_CPU_SPLIT", 1) != 0;
        eng.npu_pct_2k = @min(100, readEnvUsize("TRIHELIX_CLEF_NPU_PCT_2K", 55));
        eng.npu_pct_4k = @min(100, readEnvUsize("TRIHELIX_CLEF_NPU_PCT_4K", 35));
        eng.prefix_cache = ClefPrefixCache.init(readEnvUsize("TRIHELIX_CLEF_CACHE_SLOTS", DEFAULT_PREFIX_SLOTS));
        errdefer eng.prefix_cache.deinit(a);

        const n_threads = std.math.clamp(readEnvUsize("TRIHELIX_THREADS", 16), 1, 64);
        eng.pool = .{};
        eng.pool.init(n_threads);
        errdefer eng.pool.deinit();

        // Precompute immutable causal system-prompt prefix cache ONCE at startup
        var sys_toks_list: std.ArrayList(u32) = .empty;
        errdefer sys_toks_list.deinit(a);
        try eng.encodePieceWithSpecials(a, CLEF_SYS_PREFIX, &sys_toks_list);
        eng.sys_tokens = try sys_toks_list.toOwnedSlice(a);
        errdefer a.free(eng.sys_tokens);
        const sys_len = eng.sys_tokens.len;
        eng.sys_hidden = try a.alloc(f32, sys_len * HIDDEN);
        errdefer a.free(eng.sys_hidden);
        eng.sys_gdn_states = try a.alloc(f32, N_GDN * 32 * 128 * 128);
        errdefer a.free(eng.sys_gdn_states);
        eng.sys_gdn_convs = try a.alloc(f32, N_GDN * 3 * 8192);
        errdefer a.free(eng.sys_gdn_convs);
        eng.sys_kv_k = try a.alloc(f32, N_FULL * sys_len * 1024);
        errdefer a.free(eng.sys_kv_k);
        eng.sys_kv_v = try a.alloc(f32, N_FULL * sys_len * 1024);
        errdefer a.free(eng.sys_kv_v);

        @memset(eng.gdn_states, 0.0);
        @memset(eng.gdn_convs, 0.0);
        try eng.prefillChunk(eng.sys_tokens, 0);
        for (0..sys_len) |t| {
            var tmp_rms: [HIDDEN]f32 = undefined;
            q4.rmsNorm(&tmp_rms, eng.x_buf[t * HIDDEN .. (t + 1) * HIDDEN], eng.output_norm, eng.rms_eps);
            layerNorm(eng.sys_hidden[t * HIDDEN .. (t + 1) * HIDDEN], &tmp_rms, eng.hidden_norm.w, eng.hidden_norm.b, eng.ln_eps);
        }
        @memcpy(eng.sys_gdn_states, eng.gdn_states);
        @memcpy(eng.sys_gdn_convs, eng.gdn_convs);
        for (0..N_FULL) |fi| {
            @memcpy(eng.sys_kv_k[fi * sys_len * 1024 .. (fi + 1) * sys_len * 1024], eng.kv_k[fi * MAX_CTX * 1024 ..][0 .. sys_len * 1024]);
            @memcpy(eng.sys_kv_v[fi * sys_len * 1024 .. (fi + 1) * sys_len * 1024], eng.kv_v[fi * MAX_CTX * 1024 ..][0 .. sys_len * 1024]);
        }

        const load_s = (nowUs(freq) - t0) / 1_000_000.0;
        const mode_str: []const u8 = if (ctx != null) "99% XDNA 2 NPU + Zen5 VNNI" else "CPU-only Zen5 VNNI";
        printf("[clef-npu] Loaded Clef-Flash 9.1B (32L H=4096 + 6L Joint Decoder, {s}, {d}T, sys_cache={d}tok, head={s}) in {d:.2} s\n", .{
            mode_str, n_threads, sys_len, eng.head_tag[0..eng.head_tag_len], load_s,
        });
        return eng;
    }

    pub fn deinit(self: *ClefEngine) void {
        self.pool.deinit();
        self.prefix_cache.deinit(self.a);
        self.a.free(self.sys_kv_v);
        self.a.free(self.sys_kv_k);
        self.a.free(self.sys_gdn_convs);
        self.a.free(self.sys_gdn_states);
        self.a.free(self.sys_hidden);
        self.a.free(self.sys_tokens);
        self.a.free(self.q_refs);
        self.a.free(self.q_bias);
        self.a.free(self.q_dx);
        self.a.free(self.q_qo);
        self.a.free(self.q_qe);
        self.a.free(self.gdn_decays);
        self.a.free(self.gdn_betas);
        self.a.free(self.proj_out_buf);
        self.a.free(self.ffn_up_buf);
        self.a.free(self.ffn_gate_buf);
        self.a.free(self.mix4k_buf);
        self.a.free(self.v_full_buf);
        self.a.free(self.qkvz_buf);
        self.a.free(self.xn_buf);
        self.a.free(self.x_buf);
        self.a.free(self.kv_v);
        self.a.free(self.kv_k);
        self.a.free(self.gdn_convs);
        self.a.free(self.gdn_states);
        self.a.free(self.scorer_out_w);
        self.a.free(self.scorer_b);
        self.a.free(self.scorer_w);
        for (&self.layers) |*l| l.deinit();
        if (self.bo_c16_out_b) |*b| b.deinit();
        if (self.bo_c16_out) |*b| b.deinit();
        if (self.bo_c16_9k_b) |*b| b.deinit();
        if (self.bo_c16_9k) |*b| b.deinit();
        if (self.bo_c16_12k_b) |*b| b.deinit();
        if (self.bo_c16_12k) |*b| b.deinit();
        if (self.bo_b16_b) |*b| b.deinit();
        if (self.bo_b16) |*b| b.deinit();
        if (self.mexe_b16) |*m| m.deinit();
        self.tok.deinit();
        self.xf.close();
        self.a.destroy(self);
    }

    pub fn reloadHead(self: *ClefEngine, path: [*:0]const u8) !void {
        const raw = try readFileAll(self.a, path);
        defer self.a.free(raw);
        if (raw.len < @sizeOf(CheadHeader)) return error.TruncatedChead;
        var hdr: CheadHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr), raw[0..@sizeOf(CheadHeader)]);
        if (!std.mem.eql(u8, &hdr.magic, &CHEAD_MAGIC) or hdr.version != 1) return error.InvalidCheadMagic;
        if (hdr.feat_dim != 4 * DEC_DIM or hdr.dec_dim != DEC_DIM) return error.InvalidCheadShape;
        const payload = raw[@sizeOf(CheadHeader)..];
        const w_elems = DEC_DIM * 4 * DEC_DIM;
        if (payload.len != (w_elems + DEC_DIM + DEC_DIM + 1) * 4) return error.TruncatedChead;
        if (xfmt.fnv1a64(xfmt.FNV_OFFSET_BASIS, payload) != hdr.checksum) return error.CheadChecksumMismatch;

        var off: usize = 0;
        @memcpy(std.mem.sliceAsBytes(self.scorer_w), payload[off .. off + w_elems * 4]);
        off += w_elems * 4;
        @memcpy(std.mem.sliceAsBytes(self.scorer_b), payload[off .. off + DEC_DIM * 4]);
        off += DEC_DIM * 4;
        @memcpy(std.mem.sliceAsBytes(self.scorer_out_w), payload[off .. off + DEC_DIM * 4]);
        off += DEC_DIM * 4;
        @memcpy(std.mem.asBytes(&self.scorer_out_b), payload[off .. off + 4]);
        self.scales = hdr.scales;

        const pspan = std.mem.span(path);
        const tag_s = std.fmt.bufPrint(&self.head_tag, "chead:step{d}({s})", .{
            hdr.steps_trained, std.fs.path.basename(pspan),
        }) catch "chead";
        self.head_tag_len = tag_s.len;
        printf("[clef-npu] Hot-reloaded .chead: {s} | val_ce={d:.4} val_brier={d:.4} val_acc={d:.1}%\n", .{
            pspan, hdr.val_ce, hdr.val_brier, hdr.val_acc * 100.0,
        });
    }

    fn packK2kParallel(self: *ClefEngine, dst_base: [*]u8, M: usize, xs_flat: []const f32, in_stride: usize, k_off: usize, n_tok: usize) void {
        const n_slots = (n_tok + 15) / 16;
        const Ctx = struct {
            dst: [*]u8,
            M: usize,
            xs: []const f32,
            stride: usize,
            k_off: usize,
            n_tok: usize,
            fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (s0..s1) |s| {
                    const t0 = s * 16;
                    const nv = @min(16, c.n_tok - t0);
                    fillUnivB16K2kSlot(c.dst + s * B16_SLOT_BYTES, c.M, c.xs[t0 * c.stride ..], c.stride, c.k_off, nv);
                }
            }
        };
        const ctx = Ctx{ .dst = dst_base, .M = M, .xs = xs_flat, .stride = in_stride, .k_off = k_off, .n_tok = n_tok };
        self.pool.parallelForStep(n_slots, 1, Ctx.run, @ptrCast(&ctx));
    }

    fn unpackK2kParallel(self: *ClefEngine, src_base: [*]const u8, c_slot_bytes: usize, M: usize, n_tok: usize, out_flat: []f32, out_stride: usize, accumulate: bool) void {
        const n_slots = (n_tok + 15) / 16;
        const Ctx = struct {
            src: [*]const u8,
            csb: usize,
            M: usize,
            n_tok: usize,
            out: []f32,
            stride: usize,
            acc: bool,
            fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (s0..s1) |s| {
                    const t0 = s * 16;
                    const nv = @min(16, c.n_tok - t0);
                    unpackUnivC16Slot(c.src + s * c.csb, c.M, c.stride, nv, c.out[t0 * c.stride ..], c.acc);
                }
            }
        };
        const ctx = Ctx{ .src = src_base, .csb = c_slot_bytes, .M = M, .n_tok = n_tok, .out = out_flat, .stride = out_stride, .acc = accumulate };
        self.pool.parallelForStep(n_slots, 1, Ctx.run, @ptrCast(&ctx));
    }

    fn quantizeXIronParallel(
        self: *ClefEngine,
        comptime K: usize,
        xs_flat: []const f32,
        in_stride: usize,
        k_off: usize,
        tok_start: usize,
        n_cpu: usize,
    ) void {
        const ng = K / 32;
        const half_k = K / 2;
        const Ctx = struct {
            xs: []const f32,
            stride: usize,
            k_off: usize,
            tok_start: usize,
            qe: []i8,
            qo: []i8,
            dx: []f32,
            bias: []f32,
            refs: []q4.QuantXIronRef,
            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (t0..t1) |ci| {
                    const t = c.tok_start + ci;
                    c.refs[ci] = q4.quantizeXIron(
                        c.xs[t * c.stride + c.k_off ..][0..K],
                        c.qe[ci * half_k .. (ci + 1) * half_k],
                        c.qo[ci * half_k .. (ci + 1) * half_k],
                        c.dx[ci * ng .. (ci + 1) * ng],
                        c.bias[ci * ng .. (ci + 1) * ng],
                    );
                }
            }
        };
        const ctx = Ctx{
            .xs = xs_flat,
            .stride = in_stride,
            .k_off = k_off,
            .tok_start = tok_start,
            .qe = self.q_qe,
            .qo = self.q_qo,
            .dx = self.q_dx,
            .bias = self.q_bias,
            .refs = self.q_refs,
        };
        self.pool.parallelForStep(n_cpu, 4, Ctx.run, @ptrCast(&ctx));
    }

    pub fn ironMatvecCpuSlice(
        comptime mi: usize,
        comptime K: usize,
        pool: *q4.ThreadPool,
        w_iron: []const u8,
        M: usize,
        qrefs: []const q4.QuantXIronRef,
        out_flat: []f32,
        out_stride: usize,
        tok_start: usize,
        row_off: usize,
        accumulate: bool,
    ) void {
        const n_tiles = M / mi;
        const G: usize = if (mi < 16) (16 / mi) else 1;
        const n_groups = n_tiles / G;
        const tb = iron.tileBytes(mi, K);
        const Ctx = struct {
            w: []const u8,
            q: []const q4.QuantXIronRef,
            out: []f32,
            stride: usize,
            tok_start: usize,
            row_off: usize,
            acc: bool,
            tb: usize,
            fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                const n = c.q.len;
                for (g0..g1) |gi| {
                    const t_base = gi * G;
                    for (0..G) |lt| {
                        const ti = t_base + lt;
                        const tile = c.w[ti * c.tb .. (ti + 1) * c.tb];
                        const rbase = c.row_off + ti * mi;
                        var off: usize = 0;
                        while (off + 4 <= n) : (off += 4) {
                            var to: [4][mi]f32 = undefined;
                            q4.ironTileMatvecVnni(4, tile, .{ c.q[off], c.q[off + 1], c.q[off + 2], c.q[off + 3] }, mi, K, &to);
                            if (c.acc) {
                                inline for (0..4) |k| {
                                    const dst = c.out[(c.tok_start + off + k) * c.stride + rbase ..][0..mi];
                                    inline for (0..mi) |ri| dst[ri] += to[k][ri];
                                }
                            } else {
                                inline for (0..4) |k| @memcpy(c.out[(c.tok_start + off + k) * c.stride + rbase ..][0..mi], &to[k]);
                            }
                        }
                        while (off < n) {
                            const rem = n - off;
                            switch (rem) {
                                3 => {
                                    var to: [3][mi]f32 = undefined;
                                    q4.ironTileMatvecVnni(3, tile, .{ c.q[off], c.q[off + 1], c.q[off + 2] }, mi, K, &to);
                                    if (c.acc) {
                                        inline for (0..3) |k| {
                                            const dst = c.out[(c.tok_start + off + k) * c.stride + rbase ..][0..mi];
                                            inline for (0..mi) |ri| dst[ri] += to[k][ri];
                                        }
                                    } else {
                                        inline for (0..3) |k| @memcpy(c.out[(c.tok_start + off + k) * c.stride + rbase ..][0..mi], &to[k]);
                                    }
                                    off += 3;
                                },
                                2 => {
                                    var to: [2][mi]f32 = undefined;
                                    q4.ironTileMatvecVnni(2, tile, .{ c.q[off], c.q[off + 1] }, mi, K, &to);
                                    if (c.acc) {
                                        inline for (0..2) |k| {
                                            const dst = c.out[(c.tok_start + off + k) * c.stride + rbase ..][0..mi];
                                            inline for (0..mi) |ri| dst[ri] += to[k][ri];
                                        }
                                    } else {
                                        inline for (0..2) |k| @memcpy(c.out[(c.tok_start + off + k) * c.stride + rbase ..][0..mi], &to[k]);
                                    }
                                    off += 2;
                                },
                                else => {
                                    var to: [1][mi]f32 = undefined;
                                    q4.ironTileMatvecVnni(1, tile, .{c.q[off]}, mi, K, &to);
                                    if (c.acc) {
                                        const dst = c.out[(c.tok_start + off) * c.stride + rbase ..][0..mi];
                                        inline for (0..mi) |ri| dst[ri] += to[0][ri];
                                    } else {
                                        @memcpy(c.out[(c.tok_start + off) * c.stride + rbase ..][0..mi], &to[0]);
                                    }
                                    off += 1;
                                },
                            }
                        }
                    }
                }
            }
        };
        const ctx = Ctx{ .w = w_iron, .q = qrefs, .out = out_flat, .stride = out_stride, .tok_start = tok_start, .row_off = row_off, .acc = accumulate, .tb = tb };
        pool.parallelForStep(n_groups, 1, Ctx.run, @ptrCast(&ctx));
    }

    fn computeNpuSplit2k(self: *const ClefEngine, n_tok: usize) usize {
        if (self.ctx == null) return 0;
        if (!self.cpu_split_enabled) return n_tok;
        if (n_tok < 32) return 0;
        const max_npu = @min(n_tok, PF_B16_SLOTS * 16);
        const rounded = ((n_tok * self.npu_pct_2k / 100 + 8) / 16) * 16;
        return @min(max_npu, rounded);
    }

    fn computeNpuSplit4k(self: *const ClefEngine, n_tok: usize) usize {
        if (self.ctx == null) return 0;
        if (!self.cpu_split_enabled) return n_tok;
        if (n_tok < 16) return 0;
        const max_npu = @min(n_tok, PF_B16_SLOTS * 8);
        const rounded = ((n_tok * self.npu_pct_4k / 100 + 4) / 8) * 8;
        return @min(max_npu, rounded);
    }

    /// Fused Dual-BO K-split matmul: computes `out = W_k0 @ X[:, 0..2048] + W_k1 @ X[:, 2048..4096]`
    /// concurrently across XDNA 2 NPU (`[0..n_npu)`) and Zen 5 AVX-512 VNNI (`[n_npu..n_tok)`),
    /// overlapping `lw.v_k4096` or `lw.ssm_ba` while NPU executes (or pure Zen 5 VNNI when `ctx == null`).
    fn runNpuK2kSum(
        self: *ClefEngine,
        bo_w0: *const ?hrx.Buffer,
        w0_cpu: []const u8,
        bo_w1: *const ?hrx.Buffer,
        w1_cpu: []const u8,
        exe: *const ?hrx.Executable,
        bo_c0: *?hrx.Buffer,
        bo_c1: *?hrx.Buffer,
        c_slot_bytes: usize,
        M: usize,
        xs_flat: []const f32,
        in_stride: usize,
        n_tok: usize,
        out_flat: []f32,
        out_stride: usize,
        lw_overlap: ?*const ClefBackboneLayer,
    ) !void {
        const n_npu = self.computeNpuSplit2k(n_tok);
        const n_cpu = n_tok - n_npu;
        const n_slots = (n_npu + 15) / 16;

        if (n_npu > 0) {
            const ctx = self.ctx.?;
            const w0_bo = bo_w0.*.?;
            const w1_bo = bo_w1.*.?;
            const exe_val = exe.*.?;
            var bo_b16 = &(self.bo_b16.?);
            var bo_b16_b = &(self.bo_b16_b.?);
            var bo_c0_ptr = &(bo_c0.*.?);
            var bo_c1_ptr = &(bo_c1.*.?);

            const tp0 = nowUs(self.freq);
            self.packK2kParallel(bo_b16.ptr, M, xs_flat, in_stride, 0, n_npu);
            self.packK2kParallel(bo_b16_b.ptr, M, xs_flat, in_stride, 2048, n_npu);
            self.prof_pack_us += nowUs(self.freq) - tp0;

            const tn0 = nowUs(self.freq);
            try bo_b16.flushRange(0, n_slots * B16_SLOT_BYTES);
            try bo_b16_b.flushRange(0, n_slots * B16_SLOT_BYTES);
            for (0..n_slots) |s| {
                const r0 = [3]hrx.BufferRef{
                    w0_bo.ref(),
                    bo_b16.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES),
                    bo_c0_ptr.refSlice(s * c_slot_bytes, c_slot_bytes),
                };
                try ctx.recordDispatch(&exe_val, &r0);
            }
            for (0..n_slots) |s| {
                const r1 = [3]hrx.BufferRef{
                    w1_bo.ref(),
                    bo_b16_b.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES),
                    bo_c1_ptr.refSlice(s * c_slot_bytes, c_slot_bytes),
                };
                try ctx.recordDispatch(&exe_val, &r1);
            }
            try ctx.flush();
            self.prof_npu_us += nowUs(self.freq) - tn0;
        }

        if (n_cpu > 0) {
            const tm0 = nowUs(self.freq);
            self.quantizeXIronParallel(2048, xs_flat, in_stride, 0, n_npu, n_cpu);
            ironMatvecCpuSlice(8, 2048, &self.pool, w0_cpu, M, self.q_refs[0..n_cpu], out_flat, out_stride, n_npu, 0, false);
            self.quantizeXIronParallel(2048, xs_flat, in_stride, 2048, n_npu, n_cpu);
            ironMatvecCpuSlice(8, 2048, &self.pool, w1_cpu, M, self.q_refs[0..n_cpu], out_flat, out_stride, n_npu, 0, true);
            self.prof_mix_us += nowUs(self.freq) - tm0;
        }

        if (lw_overlap) |lw| {
            const tm0 = nowUs(self.freq);
            if (lw.is_full) {
                runIronVnniBatch(8, HIDDEN, &self.pool, lw.v_k4096, 1024, xs_flat, in_stride, 0, n_tok, self.v_full_buf, 1024, 0, self.q_qe, self.q_qo, self.q_dx, self.q_bias, self.q_refs);
            } else {
                const BaCtx = struct {
                    xn: []const f32,
                    ssm_ba: []const f32,
                    ssm_a: []const f32,
                    ssm_dt: []const f32,
                    betas: []f32,
                    decays: []f32,
                    n_tok: usize,
                    fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (h0..h1) |h| {
                            const ba_b = c.ssm_ba[h * HIDDEN .. (h + 1) * HIDDEN];
                            const ba_a = c.ssm_ba[(32 + h) * HIDDEN .. (33 + h) * HIDDEN];
                            const s_a = c.ssm_a[h];
                            const s_dt = c.ssm_dt[h];
                            for (0..c.n_tok) |t| {
                                const xnt = c.xn[t * HIDDEN .. (t + 1) * HIDDEN];
                                c.betas[t * 32 + h] = sigmoid(q4.dotF32(ba_b, xnt));
                                c.decays[t * 32 + h] = @exp(s_a * softplus(q4.dotF32(ba_a, xnt) + s_dt));
                            }
                        }
                    }
                };
                const bctx = BaCtx{
                    .xn = xs_flat,
                    .ssm_ba = lw.ssm_ba,
                    .ssm_a = lw.ssm_a,
                    .ssm_dt = lw.ssm_dt,
                    .betas = self.gdn_betas,
                    .decays = self.gdn_decays,
                    .n_tok = n_tok,
                };
                self.pool.parallelForStep(32, 1, BaCtx.run, @ptrCast(&bctx));
            }
            self.prof_mix_us += nowUs(self.freq) - tm0;
        }

        if (n_npu > 0) {
            const ctx = self.ctx.?;
            var bo_c0_ptr = &(bo_c0.*.?);
            var bo_c1_ptr = &(bo_c1.*.?);

            const tn1 = nowUs(self.freq);
            try ctx.synchronize();
            try bo_c0_ptr.invalidateRange(0, n_slots * c_slot_bytes);
            try bo_c1_ptr.invalidateRange(0, n_slots * c_slot_bytes);
            self.prof_npu_us += nowUs(self.freq) - tn1;

            const tu0 = nowUs(self.freq);
            self.unpackK2kParallel(bo_c0_ptr.ptr, c_slot_bytes, M, n_npu, out_flat, out_stride, false);
            self.unpackK2kParallel(bo_c1_ptr.ptr, c_slot_bytes, M, n_npu, out_flat, out_stride, true);
            self.prof_pack_us += nowUs(self.freq) - tu0;
        }
    }

    /// Fused Dual-BO Shared-Input matmul: packs `X[:, k_off..k_off+2048]` ONCE, executes `W_a @ X` AND `W_b @ X`
    /// concurrently across XDNA 2 NPU (`[0..n_npu)`) and Zen 5 AVX-512 VNNI (`[n_npu..n_tok)`).
    fn runNpuK2kPair(
        self: *ClefEngine,
        bo_wa: *const ?hrx.Buffer,
        wa_cpu: []const u8,
        bo_wb: *const ?hrx.Buffer,
        wb_cpu: []const u8,
        exe: *const ?hrx.Executable,
        bo_ca: *?hrx.Buffer,
        bo_cb: *?hrx.Buffer,
        c_slot_bytes: usize,
        M: usize,
        xs_flat: []const f32,
        in_stride: usize,
        k_off: usize,
        n_tok: usize,
        out_a: []f32,
        out_b: []f32,
        out_stride: usize,
        accumulate: bool,
    ) !void {
        const n_npu = self.computeNpuSplit2k(n_tok);
        const n_cpu = n_tok - n_npu;
        const n_slots = (n_npu + 15) / 16;

        if (n_npu > 0) {
            const ctx = self.ctx.?;
            const wa_bo = bo_wa.*.?;
            const wb_bo = bo_wb.*.?;
            const exe_val = exe.*.?;
            var bo_b16 = &(self.bo_b16.?);
            var bo_ca_ptr = &(bo_ca.*.?);
            var bo_cb_ptr = &(bo_cb.*.?);

            const tp0 = nowUs(self.freq);
            self.packK2kParallel(bo_b16.ptr, M, xs_flat, in_stride, k_off, n_npu);
            self.prof_pack_us += nowUs(self.freq) - tp0;

            const tn0 = nowUs(self.freq);
            try bo_b16.flushRange(0, n_slots * B16_SLOT_BYTES);
            for (0..n_slots) |s| {
                const ra = [3]hrx.BufferRef{
                    wa_bo.ref(),
                    bo_b16.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES),
                    bo_ca_ptr.refSlice(s * c_slot_bytes, c_slot_bytes),
                };
                try ctx.recordDispatch(&exe_val, &ra);
            }
            for (0..n_slots) |s| {
                const rb = [3]hrx.BufferRef{
                    wb_bo.ref(),
                    bo_b16.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES),
                    bo_cb_ptr.refSlice(s * c_slot_bytes, c_slot_bytes),
                };
                try ctx.recordDispatch(&exe_val, &rb);
            }
            try ctx.flush();
            self.prof_npu_us += nowUs(self.freq) - tn0;
        }

        if (n_cpu > 0) {
            const tm0 = nowUs(self.freq);
            self.quantizeXIronParallel(2048, xs_flat, in_stride, k_off, n_npu, n_cpu);
            ironMatvecCpuSlice(8, 2048, &self.pool, wa_cpu, M, self.q_refs[0..n_cpu], out_a, out_stride, n_npu, 0, accumulate);
            ironMatvecCpuSlice(8, 2048, &self.pool, wb_cpu, M, self.q_refs[0..n_cpu], out_b, out_stride, n_npu, 0, accumulate);
            self.prof_mix_us += nowUs(self.freq) - tm0;
        }

        if (n_npu > 0) {
            const ctx = self.ctx.?;
            var bo_ca_ptr = &(bo_ca.*.?);
            var bo_cb_ptr = &(bo_cb.*.?);

            const tn1 = nowUs(self.freq);
            try ctx.synchronize();
            try bo_ca_ptr.invalidateRange(0, n_slots * c_slot_bytes);
            try bo_cb_ptr.invalidateRange(0, n_slots * c_slot_bytes);
            self.prof_npu_us += nowUs(self.freq) - tn1;

            const tu0 = nowUs(self.freq);
            self.unpackK2kParallel(bo_ca_ptr.ptr, c_slot_bytes, M, n_npu, out_a, out_stride, accumulate);
            self.unpackK2kParallel(bo_cb_ptr.ptr, c_slot_bytes, M, n_npu, out_b, out_stride, accumulate);
            self.prof_pack_us += nowUs(self.freq) - tu0;
        }
    }

    /// Fused Dual-BO `K=4096` matmul: packs `X[:, k_off..k_off+4096]` ONCE, executes `W_m0 @ X` AND `W_m1 @ X`
    /// concurrently across XDNA 2 NPU (`[0..n_npu)`) and Zen 5 AVX-512 VNNI (`[n_npu..n_tok)`).
    fn runNpuK4kPair(
        self: *ClefEngine,
        bo_w0: *const ?hrx.Buffer,
        w0_cpu: []const u8,
        bo_w1: *const ?hrx.Buffer,
        w1_cpu: []const u8,
        xs_flat: []const f32,
        in_stride: usize,
        k_off: usize,
        n_tok: usize,
        out_flat: []f32,
        out_stride: usize,
        accumulate: bool,
    ) !void {
        const n_npu = self.computeNpuSplit4k(n_tok);
        const n_cpu = n_tok - n_npu;

        // Fast path: when n_npu fits in one PF_B16_SLOTS * 8 = 384-token NPU chunk, overlap NPU with Zen 5
        if (n_npu <= PF_B16_SLOTS * 8) {
            const n_slots = (n_npu + 7) / 8;
            if (n_npu > 0) {
                const ctx = self.ctx.?;
                const w0_bo = bo_w0.*.?;
                const w1_bo = bo_w1.*.?;
                const exe_out = self.exe_b16_out.?;
                var bo_b16 = &(self.bo_b16.?);
                var bo_c16_out = &(self.bo_c16_out.?);
                var bo_c16_out_b = &(self.bo_c16_out_b.?);

                const tp0 = nowUs(self.freq);
                const PackCtx = struct {
                    dst: [*]u8,
                    xs: []const f32,
                    stride: usize,
                    k_off: usize,
                    end_t: usize,
                    fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (s0..s1) |s| {
                            const t0 = s * 8;
                            const nv = @min(8, c.end_t - t0);
                            fillUnivB16K4kSlot(c.dst + s * B16_SLOT_BYTES, c.xs[t0 * c.stride ..], c.stride, c.k_off, nv);
                        }
                    }
                };
                const pctx = PackCtx{ .dst = bo_b16.ptr, .xs = xs_flat, .stride = in_stride, .k_off = k_off, .end_t = n_npu };
                self.pool.parallelForStep(n_slots, 1, PackCtx.run, @ptrCast(&pctx));
                self.prof_pack_us += nowUs(self.freq) - tp0;

                const tn0 = nowUs(self.freq);
                try bo_b16.flushRange(0, n_slots * B16_SLOT_BYTES);
                for (0..n_slots) |s| {
                    const r0 = [3]hrx.BufferRef{
                        w0_bo.ref(),
                        bo_b16.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES),
                        bo_c16_out.refSlice(s * C16_SLOT_BYTES_OUT, C16_SLOT_BYTES_OUT),
                    };
                    try ctx.recordDispatch(&exe_out, &r0);
                }
                for (0..n_slots) |s| {
                    const r1 = [3]hrx.BufferRef{
                        w1_bo.ref(),
                        bo_b16.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES),
                        bo_c16_out_b.refSlice(s * C16_SLOT_BYTES_OUT, C16_SLOT_BYTES_OUT),
                    };
                    try ctx.recordDispatch(&exe_out, &r1);
                }
                try ctx.flush();
                self.prof_npu_us += nowUs(self.freq) - tn0;
            }

            if (n_cpu > 0) {
                const tm0 = nowUs(self.freq);
                self.quantizeXIronParallel(4096, xs_flat, in_stride, k_off, n_npu, n_cpu);
                ironMatvecCpuSlice(4, 4096, &self.pool, w0_cpu, 2048, self.q_refs[0..n_cpu], out_flat, out_stride, n_npu, 0, accumulate);
                ironMatvecCpuSlice(4, 4096, &self.pool, w1_cpu, 2048, self.q_refs[0..n_cpu], out_flat, out_stride, n_npu, 2048, accumulate);
                self.prof_mix_us += nowUs(self.freq) - tm0;
            }

            if (n_npu > 0) {
                const ctx = self.ctx.?;
                var bo_c16_out = &(self.bo_c16_out.?);
                var bo_c16_out_b = &(self.bo_c16_out_b.?);

                const tn1 = nowUs(self.freq);
                try ctx.synchronize();
                try bo_c16_out.invalidateRange(0, n_slots * C16_SLOT_BYTES_OUT);
                try bo_c16_out_b.invalidateRange(0, n_slots * C16_SLOT_BYTES_OUT);
                self.prof_npu_us += nowUs(self.freq) - tn1;

                const tu0 = nowUs(self.freq);
                const UnpackCtx = struct {
                    src0: [*]const u8,
                    src1: [*]const u8,
                    out: []f32,
                    stride: usize,
                    end_t: usize,
                    acc: bool,
                    fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (s0..s1) |s| {
                            const t0 = s * 8;
                            const nv = @min(8, c.end_t - t0);
                            unpackUnivC16K4kSlot(c.src0 + s * C16_SLOT_BYTES_OUT, c.stride, 0, nv, c.out[t0 * c.stride ..], c.acc);
                            unpackUnivC16K4kSlot(c.src1 + s * C16_SLOT_BYTES_OUT, c.stride, 2048, nv, c.out[t0 * c.stride ..], c.acc);
                        }
                    }
                };
                const uctx = UnpackCtx{ .src0 = bo_c16_out.ptr, .src1 = bo_c16_out_b.ptr, .out = out_flat, .stride = out_stride, .end_t = n_npu, .acc = accumulate };
                self.pool.parallelForStep(n_slots, 1, UnpackCtx.run, @ptrCast(&uctx));
                self.prof_pack_us += nowUs(self.freq) - tu0;
            }
            return;
        }

        // Pure-NPU chunked fallback when n_npu > PF_B16_SLOTS * 8 (e.g. CPU_SPLIT=0)
        const ctx = self.ctx.?;
        const w0_bo = bo_w0.*.?;
        const w1_bo = bo_w1.*.?;
        const exe_out = self.exe_b16_out.?;
        var bo_b16 = &(self.bo_b16.?);
        var bo_c16_out = &(self.bo_c16_out.?);
        var bo_c16_out_b = &(self.bo_c16_out_b.?);

        var base_t: usize = 0;
        while (base_t < n_npu) {
            const chunk_tok = @min(PF_B16_SLOTS * 8, n_npu - base_t);
            const n_slots = (chunk_tok + 7) / 8;

            const tp0 = nowUs(self.freq);
            const PackCtx = struct {
                dst: [*]u8,
                xs: []const f32,
                stride: usize,
                k_off: usize,
                base_t: usize,
                end_t: usize,
                fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (s0..s1) |s| {
                        const t0 = c.base_t + s * 8;
                        const nv = @min(8, c.end_t - t0);
                        fillUnivB16K4kSlot(c.dst + s * B16_SLOT_BYTES, c.xs[t0 * c.stride ..], c.stride, c.k_off, nv);
                    }
                }
            };
            const pctx = PackCtx{ .dst = bo_b16.ptr, .xs = xs_flat, .stride = in_stride, .k_off = k_off, .base_t = base_t, .end_t = base_t + chunk_tok };
            self.pool.parallelForStep(n_slots, 1, PackCtx.run, @ptrCast(&pctx));
            self.prof_pack_us += nowUs(self.freq) - tp0;

            const tn0 = nowUs(self.freq);
            try bo_b16.flushRange(0, n_slots * B16_SLOT_BYTES);
            for (0..n_slots) |s| {
                const r0 = [3]hrx.BufferRef{
                    w0_bo.ref(),
                    bo_b16.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES),
                    bo_c16_out.refSlice(s * C16_SLOT_BYTES_OUT, C16_SLOT_BYTES_OUT),
                };
                try ctx.recordDispatch(&exe_out, &r0);
            }
            for (0..n_slots) |s| {
                const r1 = [3]hrx.BufferRef{
                    w1_bo.ref(),
                    bo_b16.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES),
                    bo_c16_out_b.refSlice(s * C16_SLOT_BYTES_OUT, C16_SLOT_BYTES_OUT),
                };
                try ctx.recordDispatch(&exe_out, &r1);
            }
            try ctx.synchronize();
            try bo_c16_out.invalidateRange(0, n_slots * C16_SLOT_BYTES_OUT);
            try bo_c16_out_b.invalidateRange(0, n_slots * C16_SLOT_BYTES_OUT);
            self.prof_npu_us += nowUs(self.freq) - tn0;

            const tu0 = nowUs(self.freq);
            const UnpackCtx = struct {
                src0: [*]const u8,
                src1: [*]const u8,
                out: []f32,
                stride: usize,
                base_t: usize,
                end_t: usize,
                acc: bool,
                fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (s0..s1) |s| {
                        const t0 = c.base_t + s * 8;
                        const nv = @min(8, c.end_t - t0);
                        unpackUnivC16K4kSlot(c.src0 + s * C16_SLOT_BYTES_OUT, c.stride, 0, nv, c.out[t0 * c.stride ..], c.acc);
                        unpackUnivC16K4kSlot(c.src1 + s * C16_SLOT_BYTES_OUT, c.stride, 2048, nv, c.out[t0 * c.stride ..], c.acc);
                    }
                }
            };
            const uctx = UnpackCtx{ .src0 = bo_c16_out.ptr, .src1 = bo_c16_out_b.ptr, .out = out_flat, .stride = out_stride, .base_t = base_t, .end_t = base_t + chunk_tok, .acc = accumulate };
            self.pool.parallelForStep(n_slots, 1, UnpackCtx.run, @ptrCast(&uctx));
            self.prof_pack_us += nowUs(self.freq) - tu0;
            base_t += chunk_tok;
        }
    }

    fn prefillChunk(self: *ClefEngine, tokens: []const u32, start_pos: usize) !void {
        const n_tok = tokens.len;
        if (n_tok == 0 or n_tok > PF_MAX or start_pos + n_tok > MAX_CTX) return error.SequenceTooLong;

        const emb_rb = (HIDDEN / 32) * 34;
        for (tokens, 0..) |tid, t| {
            const cid: usize = if (tid < self.vocab_size) tid else 0;
            dequantQ8RowF32(self.token_embd_q8[cid * emb_rb .. (cid + 1) * emb_rb], self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN]);
        }

        var gdn_idx: usize = 0;
        var full_idx: usize = 0;

        for (&self.layers) |*lw| {
            const AnCtx = struct {
                x: []const f32,
                xn: []f32,
                w: []const f32,
                eps: f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (t0..t1) |t| {
                        q4.rmsNorm(c.xn[t * HIDDEN .. (t + 1) * HIDDEN], c.x[t * HIDDEN .. (t + 1) * HIDDEN], c.w, c.eps);
                    }
                }
            };
            const an_ctx = AnCtx{ .x = self.x_buf, .xn = self.xn_buf, .w = lw.attn_norm, .eps = self.rms_eps };
            self.pool.parallelForStep(n_tok, 8, AnCtx.run, @ptrCast(&an_ctx));

            if (lw.is_full) {
                try self.runNpuK2kSum(&lw.bo_qkv_k0, lw.qkv_k0, &lw.bo_qkv_k1, lw.qkv_k1, &self.exe_b16_9k, &self.bo_c16_9k, &self.bo_c16_9k_b, C16_SLOT_BYTES_9K, 9216, self.xn_buf, HIDDEN, n_tok, self.qkvz_buf, 9216, lw);
                const tm0 = nowUs(self.freq);

                const kv_stride = MAX_CTX * 1024;
                const lkk = self.kv_k[full_idx * kv_stride .. (full_idx + 1) * kv_stride];
                const lkv = self.kv_v[full_idx * kv_stride .. (full_idx + 1) * kv_stride];
                const inv_s: f32 = 1.0 / @sqrt(@as(f32, HEAD_DIM));

                const q_all = self.ffn_gate_buf[0 .. n_tok * 4096];
                const g_all = self.ffn_up_buf[0 .. n_tok * 4096];
                const PrepCtx = struct {
                    qkvz: []f32,
                    v_full: []const f32,
                    q_all: []f32,
                    g_all: []f32,
                    lkk: []f32,
                    lkv: []f32,
                    q_norm: []const f32,
                    k_norm: []const f32,
                    start_pos: usize,
                    rms_eps: f32,
                    rope_theta: f32,
                    fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (t0..t1) |t| {
                            const pos = c.start_pos + t;
                            const row9k = c.qkvz[t * 9216 .. (t + 1) * 9216];
                            const qt = c.q_all[t * 4096 .. (t + 1) * 4096];
                            const gt = c.g_all[t * 4096 .. (t + 1) * 4096];
                            for (0..N_HEADS) |h| {
                                @memcpy(qt[h * 256 .. (h + 1) * 256], row9k[h * 512 .. h * 512 + 256]);
                                @memcpy(gt[h * 256 .. (h + 1) * 256], row9k[h * 512 + 256 .. (h + 1) * 512]);
                                q4.rmsNorm(qt[h * 256 .. (h + 1) * 256], qt[h * 256 .. (h + 1) * 256], c.q_norm, c.rms_eps);
                            }
                            const k_vec = row9k[8192..9216];
                            for (0..N_KV) |h| q4.rmsNorm(k_vec[h * 256 .. (h + 1) * 256], k_vec[h * 256 .. (h + 1) * 256], c.k_norm, c.rms_eps);
                            applyPartialRope(qt, N_HEADS, HEAD_DIM, N_ROT, pos, c.rope_theta);
                            applyPartialRope(k_vec, N_KV, HEAD_DIM, N_ROT, pos, c.rope_theta);
                            @memcpy(c.lkk[pos * 1024 .. (pos + 1) * 1024], k_vec);
                            @memcpy(c.lkv[pos * 1024 .. (pos + 1) * 1024], c.v_full[t * 1024 .. (t + 1) * 1024]);
                        }
                    }
                };
                const prep = PrepCtx{
                    .qkvz = self.qkvz_buf,
                    .v_full = self.v_full_buf,
                    .q_all = q_all,
                    .g_all = g_all,
                    .lkk = lkk,
                    .lkv = lkv,
                    .q_norm = lw.q_norm,
                    .k_norm = lw.k_norm,
                    .start_pos = start_pos,
                    .rms_eps = self.rms_eps,
                    .rope_theta = self.rope_theta,
                };
                self.pool.parallelForStep(n_tok, 4, PrepCtx.run, @ptrCast(&prep));

                const AttnAllCtx = struct {
                    q_all: []const f32,
                    g_all: []const f32,
                    lkk_p: []const f32,
                    lkv_p: []const f32,
                    mo_all: []f32,
                    n_tok: usize,
                    start_pos: usize,
                    inv_s: f32,
                    fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        var sc: [MAX_CTX]f32 = undefined;
                        for (h0..h1) |h| {
                            const kvh = h >> 2;
                            for (0..c.n_tok) |t| {
                                const seq_len = c.start_pos + t + 1;
                                const qh = c.q_all[t * 4096 + h * 256 ..][0..256];
                                const gh = c.g_all[t * 4096 + h * 256 ..][0..256];
                                const oh = c.mo_all[t * 4096 + h * 256 ..][0..256];
                                var max_s: f32 = -std.math.inf(f32);
                                for (0..seq_len) |pt| {
                                    const kt = c.lkk_p[pt * 1024 + kvh * 256 ..][0..256];
                                    const s = q4.dotF32(qh, kt) * c.inv_s;
                                    sc[pt] = s;
                                    if (s > max_s) max_s = s;
                                }
                                var sum_e: f32 = 0.0;
                                for (0..seq_len) |pt| {
                                    const e = @exp(sc[pt] - max_s);
                                    sc[pt] = e;
                                    sum_e += e;
                                }
                                const inv_se = 1.0 / sum_e;
                                @memset(oh, 0.0);
                                for (0..seq_len) |pt| {
                                    const p: V16 = @splat(sc[pt] * inv_se);
                                    const vt = c.lkv_p[pt * 1024 + kvh * 256 ..][0..256];
                                    var i: usize = 0;
                                    while (i < 256) : (i += 16) {
                                        const cv: V16 = oh[i..][0..16].*;
                                        const vv: V16 = vt[i..][0..16].*;
                                        oh[i..][0..16].* = @mulAdd(V16, p, vv, cv);
                                    }
                                }
                                var gi: usize = 0;
                                while (gi < 256) : (gi += 16) {
                                    const ov: V16 = oh[gi..][0..16].*;
                                    const gv: V16 = gh[gi..][0..16].*;
                                    oh[gi..][0..16].* = ov * q4.fastSigmoidV16(gv);
                                }
                            }
                        }
                    }
                };
                const actx = AttnAllCtx{ .q_all = q_all, .g_all = g_all, .lkk_p = lkk, .lkv_p = lkv, .mo_all = self.mix4k_buf, .n_tok = n_tok, .start_pos = start_pos, .inv_s = inv_s };
                self.pool.parallelForStep(N_HEADS, 1, AttnAllCtx.run, @ptrCast(&actx));
                self.prof_mix_us += nowUs(self.freq) - tm0;
                full_idx += 1;
            } else {
                try self.runNpuK2kSum(&lw.bo_qkv_k0, lw.qkv_k0, &lw.bo_qkv_k1, lw.qkv_k1, &self.exe_b16_12k, &self.bo_c16_12k, &self.bo_c16_12k_b, C16_SLOT_BYTES_12K, 12288, self.xn_buf, HIDDEN, n_tok, self.qkvz_buf, 12288, lw);

                const tm0 = nowUs(self.freq);
                const chist = self.gdn_convs[gdn_idx * 3 * 8192 .. (gdn_idx + 1) * 3 * 8192];
                const st = self.gdn_states[gdn_idx * 32 * 128 * 128 .. (gdn_idx + 1) * 32 * 128 * 128];
                const inv_sq128: f32 = 1.0 / @sqrt(@as(f32, 128.0));

                const ConvCtx = struct {
                    qkvz: []f32,
                    chist: []f32,
                    cw: []const f32,
                    n_tok: usize,
                    fn run(blk0: usize, blk1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (blk0..blk1) |blk| {
                            const c_start = blk * 512;
                            const c_end = c_start + 512;
                            for (0..c.n_tok) |t| {
                                const qkvz_t = c.qkvz[t * 12288 .. (t + 1) * 12288];
                                var c_i = c_start;
                                while (c_i < c_end) : (c_i += 16) {
                                    var acc_arr: [16]f32 = undefined;
                                    inline for (0..16) |k| {
                                        const ch = c_i + k;
                                        const h0 = c.chist[ch];
                                        const h1 = c.chist[8192 + ch];
                                        const h2 = c.chist[2 * 8192 + ch];
                                        const x0 = qkvz_t[ch];
                                        const w = c.cw[ch * 4 .. ch * 4 + 4];
                                        acc_arr[k] = h0 * w[0] + h1 * w[1] + h2 * w[2] + x0 * w[3];
                                        c.chist[ch] = h1;
                                        c.chist[8192 + ch] = h2;
                                        c.chist[2 * 8192 + ch] = x0;
                                    }
                                    const av16: V16 = acc_arr;
                                    qkvz_t[c_i..][0..16].* = av16 * q4.fastSigmoidV16(av16);
                                }
                            }
                        }
                    }
                };
                const cctx = ConvCtx{ .qkvz = self.qkvz_buf, .chist = chist, .cw = lw.ssm_conv_w, .n_tok = n_tok };
                self.pool.parallelForStep(16, 1, ConvCtx.run, @ptrCast(&cctx));

                const QkNormCtx = struct {
                    qkvz: []f32,
                    eps: f32,
                    inv_sq128: f32,
                    fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (t0..t1) |t| {
                            const qkvz_t = c.qkvz[t * 12288 .. (t + 1) * 12288];
                            for (0..16) |h| {
                                const qh = qkvz_t[h * 128 .. (h + 1) * 128];
                                const kh = qkvz_t[2048 + h * 128 .. 2048 + (h + 1) * 128];
                                l2NormInPlace(qh, c.eps);
                                l2NormInPlace(kh, c.eps);
                                for (qh) |*v| v.* *= c.inv_sq128;
                            }
                        }
                    }
                };
                const qkctx = QkNormCtx{ .qkvz = self.qkvz_buf, .eps = self.rms_eps, .inv_sq128 = inv_sq128 };
                self.pool.parallelForStep(n_tok, 8, QkNormCtx.run, @ptrCast(&qkctx));

                const GdnAllCtx = struct {
                    qkvz: []const f32,
                    st_p: []f32,
                    mo_all: []f32,
                    betas: []const f32,
                    decays: []const f32,
                    snorm_p: []const f32,
                    eps_p: f32,
                    n_tok: usize,
                    fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        var q_blk: [32][128]f32 = undefined;
                        var k_blk: [32][128]f32 = undefined;
                        var v_blk: [32][128]f32 = undefined;
                        var o_blk: [32][128]f32 = undefined;
                        var d_blk: [32]f32 = undefined;
                        var b_blk: [32]f32 = undefined;
                        for (h0..h1) |h| {
                            const qkh = h & 15;
                            const Sh = c.st_p[h * 128 * 128 .. (h + 1) * 128 * 128];
                            var t0: usize = 0;
                            while (t0 < c.n_tok) {
                                const clen = @min(32, c.n_tok - t0);
                                for (0..clen) |j| {
                                    const t = t0 + j;
                                    const qkvz_t = c.qkvz[t * 12288 .. (t + 1) * 12288];
                                    @memcpy(&q_blk[j], qkvz_t[qkh * 128 .. (qkh + 1) * 128]);
                                    @memcpy(&k_blk[j], qkvz_t[2048 + qkh * 128 .. 2048 + (qkh + 1) * 128]);
                                    @memcpy(&v_blk[j], qkvz_t[4096 + h * 128 .. 4096 + (h + 1) * 128]);
                                    d_blk[j] = c.decays[t * 32 + h];
                                    b_blk[j] = c.betas[t * 32 + h];
                                }
                                q4.gdnChunkwise32(Sh, q_blk[0..clen], k_blk[0..clen], v_blk[0..clen], d_blk[0..clen], b_blk[0..clen], o_blk[0..clen]);
                                for (0..clen) |j| {
                                    const t = t0 + j;
                                    const qkvz_t = c.qkvz[t * 12288 .. (t + 1) * 12288];
                                    const zh = qkvz_t[8192 + h * 128 .. 8192 + (h + 1) * 128];
                                    const oh = c.mo_all[t * 4096 + h * 128 .. t * 4096 + (h + 1) * 128];
                                    q4.rmsNorm(oh, &o_blk[j], c.snorm_p, c.eps_p);
                                    var zi: usize = 0;
                                    while (zi < 128) : (zi += 16) {
                                        const ov: V16 = oh[zi..][0..16].*;
                                        const zv: V16 = zh[zi..][0..16].*;
                                        oh[zi..][0..16].* = ov * (zv * q4.fastSigmoidV16(zv));
                                    }
                                }
                                t0 += clen;
                            }
                        }
                    }
                };
                const gctx = GdnAllCtx{
                    .qkvz = self.qkvz_buf,
                    .st_p = st,
                    .mo_all = self.mix4k_buf,
                    .betas = self.gdn_betas,
                    .decays = self.gdn_decays,
                    .snorm_p = lw.ssm_norm,
                    .eps_p = self.rms_eps,
                    .n_tok = n_tok,
                };
                self.pool.parallelForStep(32, 1, GdnAllCtx.run, @ptrCast(&gctx));
                self.prof_mix_us += nowUs(self.freq) - tm0;
                gdn_idx += 1;
            }

            // Output Projection (`4096 x 4096`)
            try self.runNpuK4kPair(&lw.bo_out_m0, lw.out_m0, &lw.bo_out_m1, lw.out_m1, self.mix4k_buf, 4096, 0, n_tok, self.proj_out_buf, HIDDEN, false);

            const Res1Ctx = struct {
                x: []f32,
                pt: []const f32,
                xn: []f32,
                w: []const f32,
                eps: f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (t0..t1) |t| {
                        const xt = c.x[t * HIDDEN .. (t + 1) * HIDDEN];
                        const pt = c.pt[t * HIDDEN .. (t + 1) * HIDDEN];
                        var i: usize = 0;
                        while (i < HIDDEN) : (i += 16) {
                            const xv: V16 = xt[i..][0..16].*;
                            const pv: V16 = pt[i..][0..16].*;
                            xt[i..][0..16].* = xv + pv;
                        }
                        q4.rmsNorm(c.xn[t * HIDDEN .. (t + 1) * HIDDEN], xt, c.w, c.eps);
                    }
                }
            };
            const r1_ctx = Res1Ctx{ .x = self.x_buf, .pt = self.proj_out_buf, .xn = self.xn_buf, .w = lw.post_norm, .eps = self.rms_eps };
            self.pool.parallelForStep(n_tok, 8, Res1Ctx.run, @ptrCast(&r1_ctx));

            // Dense FFN Gate + Up
            try self.runNpuK2kPair(&lw.bo_gate_k0, lw.gate_k0, &lw.bo_up_k0, lw.up_k0, &self.exe_b16_12k, &self.bo_c16_12k, &self.bo_c16_12k_b, C16_SLOT_BYTES_12K, FFN_DIM, self.xn_buf, HIDDEN, 0, n_tok, self.ffn_gate_buf, self.ffn_up_buf, FFN_DIM, false);
            try self.runNpuK2kPair(&lw.bo_gate_k1, lw.gate_k1, &lw.bo_up_k1, lw.up_k1, &self.exe_b16_12k, &self.bo_c16_12k, &self.bo_c16_12k_b, C16_SLOT_BYTES_12K, FFN_DIM, self.xn_buf, HIDDEN, 2048, n_tok, self.ffn_gate_buf, self.ffn_up_buf, FFN_DIM, true);

            const SwiCtx = struct {
                g: []f32,
                u: []const f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (t0..t1) |t| {
                        const gt = c.g[t * FFN_DIM .. (t + 1) * FFN_DIM];
                        const ut = c.u[t * FFN_DIM .. (t + 1) * FFN_DIM];
                        q4.swiglu(gt, gt, ut);
                    }
                }
            };
            const sw_ctx = SwiCtx{ .g = self.ffn_gate_buf, .u = self.ffn_up_buf };
            self.pool.parallelForStep(n_tok, 8, SwiCtx.run, @ptrCast(&sw_ctx));

            // FFN Down (`4096 x 12288`)
            try self.runNpuK4kPair(&lw.bo_down_m0[0], lw.down_m0[0], &lw.bo_down_m1[0], lw.down_m1[0], self.ffn_gate_buf, FFN_DIM, 0, n_tok, self.proj_out_buf, HIDDEN, false);
            try self.runNpuK4kPair(&lw.bo_down_m0[1], lw.down_m0[1], &lw.bo_down_m1[1], lw.down_m1[1], self.ffn_gate_buf, FFN_DIM, 4096, n_tok, self.proj_out_buf, HIDDEN, true);
            try self.runNpuK4kPair(&lw.bo_down_m0[2], lw.down_m0[2], &lw.bo_down_m1[2], lw.down_m1[2], self.ffn_gate_buf, FFN_DIM, 8192, n_tok, self.proj_out_buf, HIDDEN, true);

            const Res2Ctx = struct {
                x: []f32,
                pt: []const f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (t0..t1) |t| {
                        const xt = c.x[t * HIDDEN .. (t + 1) * HIDDEN];
                        const pt = c.pt[t * HIDDEN .. (t + 1) * HIDDEN];
                        var i: usize = 0;
                        while (i < HIDDEN) : (i += 16) {
                            const xv: V16 = xt[i..][0..16].*;
                            const pv: V16 = pt[i..][0..16].*;
                            xt[i..][0..16].* = xv + pv;
                        }
                    }
                }
            };
            const r2_ctx = Res2Ctx{ .x = self.x_buf, .pt = self.proj_out_buf };
            self.pool.parallelForStep(n_tok, 8, Res2Ctx.run, @ptrCast(&r2_ctx));
        }
    }

    // =========================================================================
    // 6-Layer `1024`-d Joint Schema Cross-Attention Decoder
    // =========================================================================

    fn runDecAttn(self: *ClefEngine, a: std.mem.Allocator, q_in: []const f32, n_q: usize, kv_in: []const f32, n_kv: usize, attn: DecAttn, out: []f32) !void {
        const Q = try a.alloc(f32, n_q * DEC_DIM);
        defer a.free(Q);
        const K = try a.alloc(f32, n_kv * DEC_DIM);
        defer a.free(K);
        const V = try a.alloc(f32, n_kv * DEC_DIM);
        defer a.free(V);
        const ctx_buf = try a.alloc(f32, n_q * DEC_DIM);
        defer a.free(ctx_buf);

        matmulQ8Rows(&self.pool, attn.wq, attn.bq, DEC_DIM, DEC_DIM, q_in, n_q, Q);
        matmulQ8Rows(&self.pool, attn.wk, attn.bk, DEC_DIM, DEC_DIM, kv_in, n_kv, K);
        matmulQ8Rows(&self.pool, attn.wv, attn.bv, DEC_DIM, DEC_DIM, kv_in, n_kv, V);

        const inv_s: f32 = 1.0 / @sqrt(@as(f32, DEC_HEAD_DIM));
        const sc = try a.alloc(f32, n_kv);
        defer a.free(sc);

        for (0..n_q) |qi| {
            for (0..DEC_HEADS) |h| {
                const qh = Q[qi * DEC_DIM + h * DEC_HEAD_DIM ..][0..DEC_HEAD_DIM];
                const oh = ctx_buf[qi * DEC_DIM + h * DEC_HEAD_DIM ..][0..DEC_HEAD_DIM];
                var max_s: f32 = -std.math.inf(f32);
                for (0..n_kv) |ki| {
                    const kh = K[ki * DEC_DIM + h * DEC_HEAD_DIM ..][0..DEC_HEAD_DIM];
                    const s = q4.dotF32(qh, kh) * inv_s;
                    sc[ki] = s;
                    if (s > max_s) max_s = s;
                }
                var sum_e: f32 = 0.0;
                for (0..n_kv) |ki| {
                    const e = @exp(sc[ki] - max_s);
                    sc[ki] = e;
                    sum_e += e;
                }
                const inv_se = 1.0 / sum_e;
                @memset(oh, 0.0);
                for (0..n_kv) |ki| {
                    const p = sc[ki] * inv_se;
                    const vh = V[ki * DEC_DIM + h * DEC_HEAD_DIM ..][0..DEC_HEAD_DIM];
                    for (0..DEC_HEAD_DIM) |d| oh[d] += p * vh[d];
                }
            }
        }
        matmulQ8Rows(&self.pool, attn.wo, attn.bo, DEC_DIM, DEC_DIM, ctx_buf, n_q, out);
    }

    fn runDecFfn(self: *ClefEngine, a: std.mem.Allocator, x: []const f32, n_rows: usize, dl: DecLayer, out: []f32) !void {
        const xn = try a.alloc(f32, n_rows * DEC_DIM);
        defer a.free(xn);
        for (0..n_rows) |r| {
            layerNorm(xn[r * DEC_DIM .. (r + 1) * DEC_DIM], x[r * DEC_DIM .. (r + 1) * DEC_DIM], dl.fn_norm.w, dl.fn_norm.b, self.ln_eps);
        }
        const up = try a.alloc(f32, n_rows * DEC_FFN);
        defer a.free(up);
        matmulQ8Rows(&self.pool, dl.f_up_w, dl.f_up_b, DEC_FFN, DEC_DIM, xn, n_rows, up);
        for (up) |*v| v.* = geluErf(v.*);
        matmulQ8Rows(&self.pool, dl.f_dn_w, dl.f_dn_b, DEC_DIM, DEC_FFN, up, n_rows, out);
    }

    /// Encode text with special tokens `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`.
    fn encodePieceWithSpecials(self: *const ClefEngine, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        const tags = [_]struct { s: []const u8, id: u32 }{
            .{ .s = "<|im_start|>", .id = self.tok_im_start },
            .{ .s = "<|im_end|>", .id = self.tok_im_end },
            .{ .s = "<think>", .id = self.tok_think_open },
            .{ .s = "</think>", .id = self.tok_think_close },
        };
        var pos: usize = 0;
        while (pos < text.len) {
            var best_idx: usize = text.len;
            var best_tag: usize = 0;
            for (tags, 0..) |tg, ti| {
                if (std.mem.indexOfPos(u8, text, pos, tg.s)) |found| {
                    if (found < best_idx) {
                        best_idx = found;
                        best_tag = ti;
                    }
                }
            }
            if (best_idx > pos) {
                try self.tok.encodeText(text[pos..best_idx], out);
            }
            if (best_idx < text.len) {
                try out.append(a, tags[best_tag].id);
                pos = best_idx + tags[best_tag].s.len;
            } else break;
        }
    }

    pub const JointForwardOut = struct {
        scores: []f32, // [n_options]
        features: []f32, // [n_options * 4096]
        priors: []f32, // [n_options]
        cosines: []f32, // [n_options]
        n_tokens: usize,
        cached_tokens: usize,
        cache_hit: bool,

        pub fn deinit(self: *JointForwardOut, a: std.mem.Allocator) void {
            a.free(self.scores);
            a.free(self.features);
            a.free(self.priors);
            a.free(self.cosines);
        }
    };

    const CLEF_SYS_PREFIX = "<|im_start|>system\nRead the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.<|im_end|>\n<|im_start|>user\nSTATE:\n";

    /// Run complete Clef-Flash forward pass (32L backbone + 6L Joint Schema Decoder) over `req`.
    pub fn forwardJoint(self: *ClefEngine, a: std.mem.Allocator, req: *const ClefRequest) !JointForwardOut {
        const n_q = req.questions.len;
        var n_opt: usize = 0;
        for (req.questions) |q| n_opt += q.options.len;

        var tokens: std.ArrayList(u32) = .empty;
        defer tokens.deinit(a);
        const q_spans = try a.alloc(Span, n_q);
        defer a.free(q_spans);
        const o_spans = try a.alloc(Span, n_opt);
        defer a.free(o_spans);
        const o_owner = try a.alloc(usize, n_opt);
        defer a.free(o_owner);

        try tokens.appendSlice(a, self.sys_tokens);
        try self.encodePieceWithSpecials(a, req.state_piece, &tokens);
        const state_end = tokens.items.len;
        try self.encodePieceWithSpecials(a, "\n\nSCHEMA FIELDS:\n", &tokens);

        var oi_cur: usize = 0;
        var fbuf: [256]u8 = undefined;
        for (req.questions, 0..) |q, qi| {
            const tname = switch (q.qtype) {
                .choice => "choice",
                .score => "score",
                .noul => "noul",
            };
            const hdr_s = try std.fmt.bufPrint(&fbuf, "\nFIELD {d}\nID: {s}\nTYPE: {s}\nINSTRUCTION: ", .{ qi + 1, q.id, tname });
            try self.encodePieceWithSpecials(a, hdr_s, &tokens);

            const qs0 = tokens.items.len;
            try self.encodePieceWithSpecials(a, q.instructions_piece, &tokens);
            q_spans[qi] = .{ .start = qs0, .end = tokens.items.len };
            if (q_spans[qi].end <= q_spans[qi].start) return error.EmptyQuestionSpan;

            try self.encodePieceWithSpecials(a, "\nALLOWED OPTIONS:\n", &tokens);
            for (q.options, 0..) |o, ok| {
                const ohdr = try std.fmt.bufPrint(&fbuf, "OPTION {d}: ", .{ok + 1});
                try self.encodePieceWithSpecials(a, ohdr, &tokens);
                const os0 = tokens.items.len;
                try self.encodePieceWithSpecials(a, o.json_piece, &tokens);
                o_spans[oi_cur] = .{ .start = os0, .end = tokens.items.len };
                o_owner[oi_cur] = qi;
                if (o_spans[oi_cur].end <= o_spans[oi_cur].start) return error.EmptyOptionSpan;
                oi_cur += 1;
                try self.encodePieceWithSpecials(a, "\n", &tokens);
            }
            try self.encodePieceWithSpecials(a, "END FIELD\n", &tokens);
        }
        try self.encodePieceWithSpecials(a, "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:", &tokens);

        const n_tok = tokens.items.len;
        if (n_tok > MAX_CTX) return error.SequenceTooLong;

        self.prof_pack_us = 0.0;
        self.prof_npu_us = 0.0;
        self.prof_mix_us = 0.0;
        const sys_len = self.sys_tokens.len;
        const hidden_all = try a.alloc(f32, n_tok * HIDDEN);
        defer a.free(hidden_all);

        var cached_len: usize = sys_len;
        var cache_hit = false;
        if (self.prefix_cache.findLongestMatch(tokens.items)) |slot_idx| {
            var sl = &self.prefix_cache.slots[slot_idx];
            const sl_len = sl.tokens.items.len;
            if (sl_len > sys_len) {
                self.prefix_cache.clock += 1;
                sl.hits += 1;
                sl.last_tick = self.prefix_cache.clock;
                cached_len = sl_len;
                cache_hit = true;
                @memcpy(hidden_all[0 .. sl_len * HIDDEN], sl.hidden[0 .. sl_len * HIDDEN]);
                if (sl_len < n_tok) {
                    @memcpy(self.gdn_states, sl.gdn_states);
                    @memcpy(self.gdn_convs, sl.gdn_convs);
                    for (0..N_FULL) |fi| {
                        @memcpy(
                            self.kv_k[fi * MAX_CTX * 1024 ..][0 .. sl_len * 1024],
                            sl.kv_k[fi * sl_len * 1024 .. (fi + 1) * sl_len * 1024],
                        );
                        @memcpy(
                            self.kv_v[fi * MAX_CTX * 1024 ..][0 .. sl_len * 1024],
                            sl.kv_v[fi * sl_len * 1024 .. (fi + 1) * sl_len * 1024],
                        );
                    }
                }
            }
        }
        if (!cache_hit) {
            @memcpy(hidden_all[0 .. sys_len * HIDDEN], self.sys_hidden);
            if (sys_len < n_tok) {
                @memcpy(self.gdn_states, self.sys_gdn_states);
                @memcpy(self.gdn_convs, self.sys_gdn_convs);
                for (0..N_FULL) |fi| {
                    @memcpy(self.kv_k[fi * MAX_CTX * 1024 ..][0 .. sys_len * 1024], self.sys_kv_k[fi * sys_len * 1024 .. (fi + 1) * sys_len * 1024]);
                    @memcpy(self.kv_v[fi * MAX_CTX * 1024 ..][0 .. sys_len * 1024], self.sys_kv_v[fi * sys_len * 1024 .. (fi + 1) * sys_len * 1024]);
                }
            }
        }

        const lcp_cp = if (cached_len < n_tok) self.prefix_cache.discoverLcpCheckpoint(tokens.items, cached_len) else 0;
        const se_cp: usize = if (self.prefix_cache.max_slots > 0 and state_end > cached_len and state_end <= n_tok and state_end >= sys_len + MIN_LCP_GAIN and state_end != lcp_cp)
            state_end
        else
            0;
        var cp1: usize = 0;
        var cp2: usize = 0;
        if (lcp_cp > 0 and se_cp > 0) {
            cp1 = @min(lcp_cp, se_cp);
            cp2 = @max(lcp_cp, se_cp);
        } else {
            cp1 = @max(lcp_cp, se_cp);
        }

        var done: usize = cached_len;
        while (done < n_tok) {
            var next_stop: usize = n_tok;
            if (cp1 > done and cp1 < next_stop) next_stop = cp1;
            if (cp2 > done and cp2 < next_stop) next_stop = cp2;
            const n = @min(PF_MAX, next_stop - done);
            try self.prefillChunk(tokens.items[done .. done + n], done);
            const HnCtx = struct {
                x_buf: []const f32,
                out: []f32,
                out_norm: []const f32,
                hn_w: []const f32,
                hn_b: []const f32,
                rms_eps: f32,
                ln_eps: f32,
                done: usize,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    var tmp_rms: [HIDDEN]f32 = undefined;
                    for (t0..t1) |t| {
                        q4.rmsNorm(&tmp_rms, c.x_buf[t * HIDDEN .. (t + 1) * HIDDEN], c.out_norm, c.rms_eps);
                        layerNorm(c.out[(c.done + t) * HIDDEN .. (c.done + t + 1) * HIDDEN], &tmp_rms, c.hn_w, c.hn_b, c.ln_eps);
                    }
                }
            };
            const hn_ctx = HnCtx{
                .x_buf = self.x_buf,
                .out = hidden_all,
                .out_norm = self.output_norm,
                .hn_w = self.hidden_norm.w,
                .hn_b = self.hidden_norm.b,
                .rms_eps = self.rms_eps,
                .ln_eps = self.ln_eps,
                .done = done,
            };
            self.pool.parallelForStep(n, 4, HnCtx.run, @ptrCast(&hn_ctx));
            done += n;
            if (done == lcp_cp and self.prefix_cache.max_slots > 0) {
                try self.prefix_cache.saveSlot(self.a, tokens.items[0..done], hidden_all, self.gdn_states, self.gdn_convs, self.kv_k, self.kv_v, true);
            } else if (done == se_cp and self.prefix_cache.max_slots > 0) {
                try self.prefix_cache.saveSlot(self.a, tokens.items[0..done], hidden_all, self.gdn_states, self.gdn_convs, self.kv_k, self.kv_v, false);
            }
        }
        try self.prefix_cache.recordRecent(self.a, tokens.items);
        const t_dec0 = nowUs(self.freq);

        // 3. Joint Schema Decoder Head
        const memory = try a.alloc(f32, n_tok * DEC_DIM);
        defer a.free(memory);
        matmulQ8Rows(&self.pool, self.proj_memory, null, DEC_DIM, HIDDEN, hidden_all, n_tok, memory);

        const global = hidden_all[(n_tok - 1) * HIDDEN .. n_tok * HIDDEN];

        const q_pool = try a.alloc(f32, n_q * HIDDEN);
        defer a.free(q_pool);
        @memset(q_pool, 0.0);
        for (q_spans, 0..) |sp, qi| {
            const inv: f32 = 1.0 / @as(f32, @floatFromInt(sp.end - sp.start));
            const dst = q_pool[qi * HIDDEN .. (qi + 1) * HIDDEN];
            for (sp.start..sp.end) |ti| {
                const src = hidden_all[ti * HIDDEN .. (ti + 1) * HIDDEN];
                for (0..HIDDEN) |d| dst[d] += src[d] * inv;
            }
        }

        const opt_ctx = try a.alloc(f32, n_opt * HIDDEN);
        defer a.free(opt_ctx);
        @memset(opt_ctx, 0.0);
        const opt_lex = try a.alloc(f32, n_opt * HIDDEN);
        defer a.free(opt_lex);
        @memset(opt_lex, 0.0);
        const emb_rb = (HIDDEN / 32) * 34;
        var lex_tmp: [HIDDEN]f32 = undefined;
        for (o_spans, 0..) |sp, oi| {
            const inv: f32 = 1.0 / @as(f32, @floatFromInt(sp.end - sp.start));
            const dst_c = opt_ctx[oi * HIDDEN .. (oi + 1) * HIDDEN];
            const dst_l = opt_lex[oi * HIDDEN .. (oi + 1) * HIDDEN];
            for (sp.start..sp.end) |ti| {
                const src = hidden_all[ti * HIDDEN .. (ti + 1) * HIDDEN];
                for (0..HIDDEN) |d| dst_c[d] += src[d] * inv;
                const tid = if (tokens.items[ti] < self.vocab_size) tokens.items[ti] else 0;
                dequantQ8RowF32(self.output_embd_q8[tid * emb_rb .. (tid + 1) * emb_rb], &lex_tmp);
                for (0..HIDDEN) |d| dst_l[d] += lex_tmp[d] * inv;
            }
        }

        const options = try a.alloc(f32, n_opt * DEC_DIM);
        defer a.free(options);
        const tmp_opt_l = try a.alloc(f32, n_opt * DEC_DIM);
        defer a.free(tmp_opt_l);
        const tmp_opt_q = try a.alloc(f32, n_q * DEC_DIM);
        defer a.free(tmp_opt_q);
        matmulQ8Rows(&self.pool, self.proj_opt_ctx, null, DEC_DIM, HIDDEN, opt_ctx, n_opt, options);
        matmulQ8Rows(&self.pool, self.proj_opt_lex, null, DEC_DIM, HIDDEN, opt_lex, n_opt, tmp_opt_l);
        matmulQ8Rows(&self.pool, self.proj_opt_q, null, DEC_DIM, HIDDEN, q_pool, n_q, tmp_opt_q);
        for (0..n_opt) |oi| {
            const qrow = tmp_opt_q[o_owner[oi] * DEC_DIM .. (o_owner[oi] + 1) * DEC_DIM];
            const orow = options[oi * DEC_DIM .. (oi + 1) * DEC_DIM];
            const lrow = tmp_opt_l[oi * DEC_DIM .. (oi + 1) * DEC_DIM];
            for (0..DEC_DIM) |d| orow[d] += lrow[d] + qrow[d];
        }

        // 2 Option-Routing Cross-Attention Blocks (`dec.blk.0..1`)
        const opt_n = try a.alloc(f32, n_opt * DEC_DIM);
        defer a.free(opt_n);
        const mem_n = try a.alloc(f32, n_tok * DEC_DIM);
        defer a.free(mem_n);
        const opt_delta = try a.alloc(f32, n_opt * DEC_DIM);
        defer a.free(opt_delta);
        for (0..N_ROUTING) |dl| {
            const lay = self.dec_layers[dl];
            for (0..n_opt) |oi| layerNorm(opt_n[oi * DEC_DIM .. (oi + 1) * DEC_DIM], options[oi * DEC_DIM .. (oi + 1) * DEC_DIM], lay.cn.w, lay.cn.b, self.ln_eps);
            for (0..n_tok) |ti| layerNorm(mem_n[ti * DEC_DIM .. (ti + 1) * DEC_DIM], memory[ti * DEC_DIM .. (ti + 1) * DEC_DIM], lay.cn_kv.w, lay.cn_kv.b, self.ln_eps);
            try self.runDecAttn(a, opt_n, n_opt, mem_n, n_tok, lay.cross_attn, opt_delta);
            for (0..options.len) |i| options[i] += opt_delta[i];
            try self.runDecFfn(a, options, n_opt, lay, opt_delta);
            for (0..options.len) |i| options[i] += opt_delta[i];
        }

        // Field Initialization (`[n_q, 1024]`) + masked option summary + global + type_embd
        const fields = try a.alloc(f32, n_q * DEC_DIM);
        defer a.free(fields);
        matmulQ8Rows(&self.pool, self.proj_question, null, DEC_DIM, HIDDEN, q_pool, n_q, fields);
        var proj_glob: [DEC_DIM]f32 = undefined;
        matmulQ8Rows(&self.pool, self.proj_global, null, DEC_DIM, HIDDEN, global, 1, &proj_glob);

        const inv_sq_dec: f32 = 1.0 / @sqrt(@as(f32, DEC_DIM));
        const ow_buf = try a.alloc(f32, n_opt);
        defer a.free(ow_buf);
        var sum_vec: [DEC_DIM]f32 = undefined;
        var sum_normed: [DEC_DIM]f32 = undefined;

        for (0..n_q) |qi| {
            const fq = fields[qi * DEC_DIM .. (qi + 1) * DEC_DIM];
            var max_w: f32 = -std.math.inf(f32);
            for (0..n_opt) |oi| {
                if (o_owner[oi] == qi) {
                    const s = q4.dotF32(options[oi * DEC_DIM .. (oi + 1) * DEC_DIM], fq) * inv_sq_dec;
                    ow_buf[oi] = s;
                    if (s > max_w) max_w = s;
                }
            }
            var se: f32 = 0.0;
            for (0..n_opt) |oi| {
                if (o_owner[oi] == qi) {
                    const e = @exp(ow_buf[oi] - max_w);
                    ow_buf[oi] = e;
                    se += e;
                }
            }
            const inv_se = 1.0 / se;
            @memset(&sum_vec, 0.0);
            for (0..n_opt) |oi| {
                if (o_owner[oi] == qi) {
                    const p = ow_buf[oi] * inv_se;
                    const orow = options[oi * DEC_DIM .. (oi + 1) * DEC_DIM];
                    for (0..DEC_DIM) |d| sum_vec[d] += p * orow[d];
                }
            }
            layerNorm(&sum_normed, &sum_vec, self.opt_sum_norm.w, self.opt_sum_norm.b, self.ln_eps);
            const te = self.type_embd[req.questions[qi].type_id * DEC_DIM .. (req.questions[qi].type_id + 1) * DEC_DIM];
            for (0..DEC_DIM) |d| fq[d] += sum_normed[d] + proj_glob[d] + te[d];
        }

        // 4 Joint Field Self-Attn + Cross-Attn Blocks (`dec.blk.2..5`)
        const fld_n = try a.alloc(f32, n_q * DEC_DIM);
        defer a.free(fld_n);
        const fld_delta = try a.alloc(f32, n_q * DEC_DIM);
        defer a.free(fld_delta);
        for (N_ROUTING..N_DEC_LAYERS) |dl| {
            const lay = self.dec_layers[dl];
            for (0..n_q) |qi| layerNorm(fld_n[qi * DEC_DIM .. (qi + 1) * DEC_DIM], fields[qi * DEC_DIM .. (qi + 1) * DEC_DIM], lay.sn.w, lay.sn.b, self.ln_eps);
            try self.runDecAttn(a, fld_n, n_q, fld_n, n_q, lay.self_attn, fld_delta);
            for (0..fields.len) |i| fields[i] += fld_delta[i];

            for (0..n_q) |qi| layerNorm(fld_n[qi * DEC_DIM .. (qi + 1) * DEC_DIM], fields[qi * DEC_DIM .. (qi + 1) * DEC_DIM], lay.cn.w, lay.cn.b, self.ln_eps);
            try self.runDecAttn(a, fld_n, n_q, memory, n_tok, lay.cross_attn, fld_delta);
            for (0..fields.len) |i| fields[i] += fld_delta[i];

            try self.runDecFfn(a, fields, n_q, lay, fld_delta);
            for (0..fields.len) |i| fields[i] += fld_delta[i];
        }

        for (0..n_q) |qi| layerNorm(fields[qi * DEC_DIM .. (qi + 1) * DEC_DIM], fields[qi * DEC_DIM .. (qi + 1) * DEC_DIM], self.field_norm.w, self.field_norm.b, self.ln_eps);
        for (0..n_opt) |oi| layerNorm(options[oi * DEC_DIM .. (oi + 1) * DEC_DIM], options[oi * DEC_DIM .. (oi + 1) * DEC_DIM], self.opt_norm.w, self.opt_norm.b, self.ln_eps);

        // 4. Final Prior + Joint Cosine + Scorer MLP
        const scores = try a.alloc(f32, n_opt);
        errdefer a.free(scores);
        const features = try a.alloc(f32, n_opt * 4 * DEC_DIM);
        errdefer a.free(features);
        const priors = try a.alloc(f32, n_opt);
        errdefer a.free(priors);
        const cosines = try a.alloc(f32, n_opt);
        errdefer a.free(cosines);

        const ScorerCtx = struct {
            scorer_w: []const f32,
            scorer_b: []const f32,
            scorer_out_w: []const f32,
            scorer_out_b: f32,
            scales: [3]f32,
            q_pool: []const f32,
            global: []const f32,
            opt_lex: []const f32,
            fields: []const f32,
            options: []const f32,
            o_owner: []const usize,
            priors: []f32,
            cosines: []f32,
            features: []f32,
            scores: []f32,
            fn run(o0: usize, o1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                var anchor_buf: [HIDDEN]f32 = undefined;
                var lex_n: [HIDDEN]f32 = undefined;
                var f_l2: [DEC_DIM]f32 = undefined;
                var o_l2: [DEC_DIM]f32 = undefined;
                var sc_mid: [DEC_DIM]f32 = undefined;
                for (o0..o1) |oi| {
                    const qi = c.o_owner[oi];
                    const qp = c.q_pool[qi * HIDDEN .. (qi + 1) * HIDDEN];
                    for (0..HIDDEN) |d| anchor_buf[d] = qp[d] + c.global[d];
                    l2NormInPlace(&anchor_buf, 1e-12);
                    @memcpy(&lex_n, c.opt_lex[oi * HIDDEN .. (oi + 1) * HIDDEN]);
                    l2NormInPlace(&lex_n, 1e-12);
                    const prior = q4.dotF32(&lex_n, &anchor_buf);
                    c.priors[oi] = prior;

                    const fv = c.fields[qi * DEC_DIM .. (qi + 1) * DEC_DIM];
                    const ov = c.options[oi * DEC_DIM .. (oi + 1) * DEC_DIM];
                    @memcpy(&f_l2, fv);
                    @memcpy(&o_l2, ov);
                    l2NormInPlace(&f_l2, 1e-12);
                    l2NormInPlace(&o_l2, 1e-12);
                    const cos_v = q4.dotF32(&f_l2, &o_l2);
                    c.cosines[oi] = cos_v;

                    const feat = c.features[oi * 4 * DEC_DIM .. (oi + 1) * 4 * DEC_DIM];
                    for (0..DEC_DIM) |d| {
                        feat[d] = fv[d];
                        feat[DEC_DIM + d] = ov[d];
                        feat[2 * DEC_DIM + d] = fv[d] * ov[d];
                        feat[3 * DEC_DIM + d] = @abs(fv[d] - ov[d]);
                    }

                    for (0..DEC_DIM) |r| {
                        sc_mid[r] = geluErf(q4.dotF32(c.scorer_w[r * 4 * DEC_DIM .. (r + 1) * 4 * DEC_DIM], feat) + c.scorer_b[r]);
                    }
                    const residual = q4.dotF32(c.scorer_out_w, &sc_mid) + c.scorer_out_b;
                    c.scores[oi] = c.scales[0] * prior + c.scales[2] * (c.scales[1] * cos_v + residual);
                }
            }
        };
        const sc_ctx = ScorerCtx{
            .scorer_w = self.scorer_w,
            .scorer_b = self.scorer_b,
            .scorer_out_w = self.scorer_out_w,
            .scorer_out_b = self.scorer_out_b,
            .scales = self.scales,
            .q_pool = q_pool,
            .global = global,
            .opt_lex = opt_lex,
            .fields = fields,
            .options = options,
            .o_owner = o_owner,
            .priors = priors,
            .cosines = cosines,
            .features = features,
            .scores = scores,
        };
        self.pool.parallelForStep(n_opt, 1, ScorerCtx.run, @ptrCast(&sc_ctx));

        const dec_ms = (nowUs(self.freq) - t_dec0) / 1000.0;
        printf("[clef-npu] forwardJoint tok={d} (cached={d} eval={d}) q={d} opt={d} | pack={d:.0}ms npu={d:.0}ms mix={d:.0}ms dec={d:.0}ms\n", .{
            n_tok, cached_len, n_tok - cached_len, n_q, n_opt, self.prof_pack_us / 1000.0, self.prof_npu_us / 1000.0, self.prof_mix_us / 1000.0, dec_ms,
        });

        return .{
            .scores = scores,
            .features = features,
            .priors = priors,
            .cosines = cosines,
            .n_tokens = n_tok,
            .cached_tokens = cached_len,
            .cache_hit = cache_hit,
        };
    }

    pub fn evaluateSystemOneJson(self: *ClefEngine, a: std.mem.Allocator, body: []const u8, model_name: []const u8) !struct { json: []u8, total_tokens: usize, cached_tokens: usize, cache_hit: bool, elapsed_ms: f64 } {
        const t0 = nowUs(self.freq);
        var req = try parseClefRequest(a, body);
        defer req.deinit(a);

        var fwd = try self.forwardJoint(a, &req);
        defer fwd.deinit(a);

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.appendSlice(a, "{\"model\":\"");
        try out.appendSlice(a, model_name);
        try out.appendSlice(a, "\",\"answers\":{");

        var opt_off: usize = 0;
        for (req.questions, 0..) |q, qi| {
            if (qi > 0) try out.append(a, ',');
            const n_opt = q.options.len;
            const q_scores = fwd.scores[opt_off .. opt_off + n_opt];
            opt_off += n_opt;

            const probs = try a.alloc(f64, n_opt);
            defer a.free(probs);
            var max_s: f32 = -std.math.inf(f32);
            for (q_scores) |s| if (s > max_s) {
                max_s = s;
            };
            var sum_e: f64 = 0.0;
            for (q_scores, 0..) |s, k| {
                const e = @exp(@as(f64, s - max_s));
                probs[k] = e;
                sum_e += e;
            }
            for (0..n_opt) |k| probs[k] /= sum_e;

            try appendJsonStr(a, &out, q.id);
            try out.append(a, ':');
            switch (q.qtype) {
                .noul => {
                    var p_true: f64 = 0.5;
                    for (q.options, 0..) |o, k| if (std.mem.eql(u8, o.key, "true")) {
                        p_true = probs[k];
                    };
                    var buf: [128]u8 = undefined;
                    try out.appendSlice(a, std.fmt.bufPrint(&buf, "{{\"type\":\"noul\",\"noul\":{d:.12}}}", .{p_true}) catch unreachable);
                },
                .choice => {
                    var best: usize = 0;
                    for (1..n_opt) |k| if (probs[k] > probs[best]) {
                        best = k;
                    };
                    try out.appendSlice(a, "{\"type\":\"choice\",\"choice\":");
                    try appendJsonStr(a, &out, q.options[best].key);
                    try out.appendSlice(a, ",\"probabilities\":{");
                    for (q.options, 0..) |o, k| {
                        if (k > 0) try out.append(a, ',');
                        try appendJsonStr(a, &out, o.key);
                        var pb: [48]u8 = undefined;
                        try out.appendSlice(a, std.fmt.bufPrint(&pb, ":{d:.12}", .{probs[k]}) catch unreachable);
                    }
                    var cb: [64]u8 = undefined;
                    try out.appendSlice(a, std.fmt.bufPrint(&cb, "}},\"confidence\":{d:.12}}}", .{kev_npu.confidenceChoice(probs)}) catch unreachable);
                },
                .score => {
                    var expected: f64 = 0.0;
                    for (0..n_opt) |k| expected += @as(f64, @floatFromInt(k)) * probs[k];
                    var sb: [96]u8 = undefined;
                    try out.appendSlice(a, std.fmt.bufPrint(&sb, "{{\"type\":\"score\",\"score\":{d:.12},\"legend\":{{", .{expected}) catch unreachable);
                    for (q.options, 0..) |o, k| {
                        if (k > 0) try out.append(a, ',');
                        try appendJsonStr(a, &out, o.key);
                        try out.append(a, ':');
                        try appendJsonStr(a, &out, o.desc_raw orelse "");
                    }
                    try out.appendSlice(a, "},\"probabilities\":{");
                    for (q.options, 0..) |o, k| {
                        if (k > 0) try out.append(a, ',');
                        try appendJsonStr(a, &out, o.key);
                        var pb: [48]u8 = undefined;
                        try out.appendSlice(a, std.fmt.bufPrint(&pb, ":{d:.12}", .{probs[k]}) catch unreachable);
                    }
                    var cb: [64]u8 = undefined;
                    try out.appendSlice(a, std.fmt.bufPrint(&cb, "}},\"confidence\":{d:.12}}}", .{kev_npu.confidenceScore(probs)}) catch unreachable);
                },
            }
        }

        const dt_ms = (nowUs(self.freq) - t0) / 1000.0;
        var ub: [128]u8 = undefined;
        try out.appendSlice(a, std.fmt.bufPrint(&ub, "}},\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}}}}", .{fwd.n_tokens}) catch unreachable);
        return .{ .json = try out.toOwnedSlice(a), .total_tokens = fwd.n_tokens, .cached_tokens = fwd.cached_tokens, .cache_hit = fwd.cache_hit, .elapsed_ms = dt_ms };
    }
};

/// CLI helper: Extract Clef-Flash Joint-Scorer `4096`-d features + `(prior, cosine)` from labeled JSONL
/// into a checksummed `.cfeat` (`CFEAT001`) binary.
pub fn runExtractClefFeatures(
    a: std.mem.Allocator,
    ctx: ?*const hrx.Context,
    freq: i64,
    b16_dir: []const u8,
    xdna_path: [*:0]const u8,
    jsonl_path: [*:0]const u8,
    out_cfeat_path: [*:0]const u8,
) !void {
    const t0 = nowUs(freq);
    const eng = try ClefEngine.init(a, ctx, freq, b16_dir, xdna_path, null);
    defer eng.deinit();

    var io_threaded: std.Io.Threaded = .init(a, .{});
    defer io_threaded.deinit();
    const io = io_threaded.io();
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, std.mem.span(jsonl_path), a, .limited(512 * 1024 * 1024));
    defer a.free(raw);

    var examples: std.ArrayList(CfeatExample) = .empty;
    defer examples.deinit(a);
    var metas: std.ArrayList(CfeatOptionMeta) = .empty;
    defer metas.deinit(a);
    var feats: std.ArrayList(f32) = .empty;
    defer feats.deinit(a);

    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r\n");
        if (line.len == 0) continue;

        var parsed = try std.json.parseFromSlice(std.json.Value, a, line, .{});
        defer parsed.deinit();
        if (parsed.value != .object) continue;
        const obj = parsed.value.object;
        const label_val = obj.get("label_idx") orelse continue;
        const label_idx: u32 = switch (label_val) {
            .integer => |i| if (i >= 0) @intCast(i) else continue,
            else => continue,
        };
        const is_val: u32 = if (obj.get("is_val")) |v| (if (v == .bool and v.bool) 1 else 0) else 0;
        const weight: f32 = if (obj.get("weight")) |v| switch (v) {
            .float => |f| @floatCast(f),
            .integer => |i| @floatFromInt(i),
            else => 1.0,
        } else 1.0;

        var req_buf: std.ArrayList(u8) = .empty;
        defer req_buf.deinit(a);
        try req_buf.appendSlice(a, "{\"state\":");
        try writeSortedCompactJson(a, obj.get("state") orelse continue, &req_buf);
        try req_buf.appendSlice(a, ",\"questions\":{\"q\":{\"type\":");
        try writeSortedCompactJson(a, obj.get("type") orelse .{ .string = "choice" }, &req_buf);
        try req_buf.appendSlice(a, ",\"instructions\":");
        try writeSortedCompactJson(a, obj.get("instructions") orelse continue, &req_buf);
        try req_buf.appendSlice(a, ",\"criteria\":");
        try writeSortedCompactJson(a, obj.get("criteria") orelse .{ .null = {} }, &req_buf);
        try req_buf.appendSlice(a, "}}}");

        var req = try parseClefRequest(a, req_buf.items);
        defer req.deinit(a);
        if (req.questions.len == 0 or label_idx >= req.questions[0].options.len) continue;

        var fwd = try eng.forwardJoint(a, &req);
        defer fwd.deinit(a);
        const n_opt = req.questions[0].options.len;
        const opt_start: u32 = @intCast(metas.items.len);
        for (0..n_opt) |k| {
            try metas.append(a, .{ .prior = fwd.priors[k], .cosine = fwd.cosines[k] });
        }
        try feats.appendSlice(a, fwd.features);
        try examples.append(a, .{
            .opt_start = opt_start,
            .n_options = @intCast(n_opt),
            .label_idx = label_idx,
            .is_val = is_val,
            .weight = weight,
        });
    }

    const ex_b = std.mem.sliceAsBytes(examples.items);
    const om_b = std.mem.sliceAsBytes(metas.items);
    const ft_b = std.mem.sliceAsBytes(feats.items);
    const total = @sizeOf(CfeatHeader) + ex_b.len + om_b.len + ft_b.len;
    const out = try a.alloc(u8, total);
    defer a.free(out);
    const payload = out[@sizeOf(CfeatHeader)..];
    @memcpy(payload[0..ex_b.len], ex_b);
    @memcpy(payload[ex_b.len .. ex_b.len + om_b.len], om_b);
    @memcpy(payload[ex_b.len + om_b.len ..], ft_b);
    var hdr = CfeatHeader{
        .n_examples = @intCast(examples.items.len),
        .n_options = @intCast(metas.items.len),
        .checksum = xfmt.fnv1a64(xfmt.FNV_OFFSET_BASIS, payload),
    };
    @memcpy(out[0..@sizeOf(CfeatHeader)], std.mem.asBytes(&hdr));
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = std.mem.span(out_cfeat_path), .data = out });

    const dt_s = (nowUs(freq) - t0) / 1_000_000.0;
    printf("[clef-npu] Extracted {d} examples ({d} options, {d:.2} MB) -> {s} in {d:.2} s\n", .{
        examples.items.len, hdr.n_options, @as(f64, @floatFromInt(total)) / (1024.0 * 1024.0), std.fs.path.basename(std.mem.span(out_cfeat_path)), dt_s,
    });
}

test "writeSortedCompactJson sorts keys alphabetically and escapes clef markers" {
    const a = std.testing.allocator;
    const raw = "{\"z\":1,\"a\":\"hi <<clef:sep>>\",\"m\":{\"b\":true,\"a\":null}}";
    var parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try writeSortedCompactJson(a, parsed.value, &out);
    try std.testing.expectEqualStrings("{\"a\":\"hi <<clef sep>>\",\"m\":{\"a\":null,\"b\":true},\"z\":1}", out.items);
}

test "parseClefRequest parses choice, score, and noul schemas cleanly and rejects malformed payloads" {
    const a = std.testing.allocator;
    const body =
        \\{"state":{"z":2,"a":1},"questions":{
        \\  "q_score":{"type":"score","instructions":"Rate quality","criteria":["poor","good","great"]},
        \\  "q_choice":{"type":"choice","instructions":"Pick action","criteria":{"sell":"Exit","buy":"Enter"}},
        \\  "q_noul":{"type":"noul","instructions":"Is valid?"}
        \\}}
    ;
    var req = try parseClefRequest(a, body);
    defer req.deinit(a);

    try std.testing.expectEqualStrings("{\"a\":1,\"z\":2}", req.state_piece);
    try std.testing.expectEqual(@as(usize, 3), req.questions.len);

    // Question keys sorted alphabetically: q_choice, q_noul, q_score
    try std.testing.expectEqualStrings("q_choice", req.questions[0].id);
    try std.testing.expectEqual(kev_npu.QuestionType.choice, req.questions[0].qtype);
    try std.testing.expectEqual(@as(usize, 1), req.questions[0].type_id);
    try std.testing.expectEqual(@as(usize, 2), req.questions[0].options.len);
    try std.testing.expectEqualStrings("buy", req.questions[0].options[0].key);
    try std.testing.expectEqualStrings("{\"description\":\"Enter\",\"option_id\":\"buy\"}", req.questions[0].options[0].json_piece);
    try std.testing.expectEqualStrings("sell", req.questions[0].options[1].key);

    try std.testing.expectEqualStrings("q_noul", req.questions[1].id);
    try std.testing.expectEqual(kev_npu.QuestionType.noul, req.questions[1].qtype);
    try std.testing.expectEqual(@as(usize, 0), req.questions[1].type_id);
    try std.testing.expectEqual(@as(usize, 2), req.questions[1].options.len);
    try std.testing.expectEqualStrings("false", req.questions[1].options[0].key);
    try std.testing.expectEqualStrings("true", req.questions[1].options[1].key);

    try std.testing.expectEqualStrings("q_score", req.questions[2].id);
    try std.testing.expectEqual(kev_npu.QuestionType.score, req.questions[2].qtype);
    try std.testing.expectEqual(@as(usize, 2), req.questions[2].type_id);
    try std.testing.expectEqual(@as(usize, 3), req.questions[2].options.len);

    try std.testing.expectError(error.InvalidJson, parseClefRequest(a, "{bad"));
    try std.testing.expectError(error.InvalidJson, parseClefRequest(a, ""));
    try std.testing.expectError(error.MissingState, parseClefRequest(a, "{\"questions\":{\"q\":{\"type\":\"noul\",\"instructions\":\"x\"}}}"));
    try std.testing.expectError(error.MissingQuestions, parseClefRequest(a, "{\"state\":{}}"));
    try std.testing.expectError(error.InvalidQuestions, parseClefRequest(a, "{\"state\":{},\"questions\":{}}"));
    try std.testing.expectError(error.InvalidType, parseClefRequest(a, "{\"state\":{},\"questions\":{\"q\":{\"type\":\"bad\",\"instructions\":\"x\"}}}"));
    try std.testing.expectError(error.InvalidCriteria, parseClefRequest(a, "{\"state\":{},\"questions\":{\"q\":{\"type\":\"choice\",\"instructions\":\"x\",\"criteria\":{}}}}"));
}

test "ClefPrefixCache: multi-slot LCP discovery, hit-protected LRU, and full-sequence hit" {
    const a = std.testing.allocator;
    var cache = ClefPrefixCache.init(4);
    defer cache.deinit(a);

    const gdn_s = try a.alloc(f32, 4);
    defer a.free(gdn_s);
    const gdn_c = try a.alloc(f32, 4);
    defer a.free(gdn_c);
    const kv_k = try a.alloc(f32, N_FULL * MAX_CTX * 1024);
    defer a.free(kv_k);
    const kv_v = try a.alloc(f32, N_FULL * MAX_CTX * 1024);
    defer a.free(kv_v);
    @memset(gdn_s, 1.0);
    @memset(gdn_c, 2.0);
    @memset(kv_k, 0.5);
    @memset(kv_v, 0.25);

    const hidden = try a.alloc(f32, 80 * HIDDEN);
    defer a.free(hidden);
    for (0..hidden.len) |i| hidden[i] = @floatFromInt(i % 17);

    // 1. Cold miss + recordRecent for Entry #1 (prefix 0..48)
    var entry1: [64]u32 = undefined;
    for (0..64) |i| entry1[i] = @intCast(100 + i);
    try std.testing.expectEqual(@as(?usize, null), cache.findLongestMatch(&entry1));
    try std.testing.expectEqual(@as(usize, 0), cache.discoverLcpCheckpoint(&entry1, 10));
    try cache.recordRecent(a, &entry1);

    // 2. Entry #2 shares 0..48 with Entry #1 -> discovers LCP=48
    var entry2 = entry1;
    for (48..64) |i| entry2[i] = @intCast(500 + i);
    const lcp_en = cache.discoverLcpCheckpoint(&entry2, 10);
    try std.testing.expectEqual(@as(usize, 48), lcp_en);
    try cache.saveSlot(a, entry2[0..lcp_en], hidden, gdn_s, gdn_c, kv_k, kv_v, true);
    try cache.recordRecent(a, &entry2);

    // 3. Exit #1 & Exit #2 share 0..36 -> discovers LCP=36
    var exit1: [50]u32 = undefined;
    for (0..50) |i| exit1[i] = @intCast(900 + i);
    try cache.recordRecent(a, &exit1);
    var exit2 = exit1;
    for (36..50) |i| exit2[i] = @intCast(1200 + i);
    const lcp_ex = cache.discoverLcpCheckpoint(&exit2, 10);
    try std.testing.expectEqual(@as(usize, 36), lcp_ex);
    try cache.saveSlot(a, exit2[0..lcp_ex], hidden, gdn_s, gdn_c, kv_k, kv_v, true);

    // 4. Both Entry #3 and Exit #3 hit their respective slots
    var entry3 = entry1;
    entry3[50] = 7777;
    const m_en = cache.findLongestMatch(&entry3).?;
    try std.testing.expectEqual(@as(usize, 48), cache.slots[m_en].tokens.items.len);
    cache.slots[m_en].hits += 1;

    var exit3 = exit1;
    exit3[40] = 8888;
    const m_ex = cache.findLongestMatch(&exit3).?;
    try std.testing.expectEqual(@as(usize, 36), cache.slots[m_ex].tokens.items.len);
    cache.slots[m_ex].hits += 1;

    // 5. Stream 10 unique non-LCP state_end slots -> hit-protected Entry & Exit LCP slots survive
    for (0..10) |u| {
        var uniq: [40]u32 = undefined;
        for (0..40) |i| uniq[i] = @intCast(2000 + u * 100 + i);
        try cache.saveSlot(a, &uniq, hidden, gdn_s, gdn_c, kv_k, kv_v, false);
    }
    try std.testing.expectEqual(@as(usize, 48), cache.slots[cache.findLongestMatch(&entry3).?].tokens.items.len);
    try std.testing.expectEqual(@as(usize, 36), cache.slots[cache.findLongestMatch(&exit3).?].tokens.items.len);

    // 6. Exact full-sequence match returns full length
    try std.testing.expectEqual(@as(usize, 48), cache.slots[cache.findLongestMatch(entry2[0..48]).?].tokens.items.len);

    // 7. max_slots == 0 disables cache
    var disabled = ClefPrefixCache.init(0);
    defer disabled.deinit(a);
    try std.testing.expectEqual(@as(?usize, null), disabled.findLongestMatch(&entry1));
    try std.testing.expectEqual(@as(usize, 0), disabled.discoverLcpCheckpoint(&entry2, 10));
}
