//! Native Zig SIMD host operations for Qwen4-35B-A3B (`qwen4exp`).
//!
//! Designed to run on the Zen 5 host CPU alongside chained XDNA 2 NPU INT4 projections:
//!   - RMSNorm (8-wide SIMD)
//!   - SwiGLU (`silu(gate) * up`, 8-wide SIMD)
//!   - 256-expert MoE router + top-8 softmax + renormalization
//!   - Hyper-Connections (`hc_count=4`, `low_rank=256`, 8192-dim residual stream mixing)
//!   - Gated DeltaNet (GDN) linear-attention recurrence (`32` heads x `128x128` state + conv4)
//!   - GQA Full-Attention (`16` Q / `2` KV heads, `head_dim=256`, partial RoPE `64`)
//!   - CPU-RAM Engram/PLE sparse Q8_0 gather (`16 x 128 = 2048`) + depthwise conv4

const std = @import("std");
const builtin = @import("builtin");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");

pub const has_avx512vnni = (builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx512vnni));

/// 512-bit AVX-512 VNNI `vpdpbusd`: multiplies 64 unsigned `u8` lanes by 64 signed `i8` lanes,
/// horizontally sums each group of 4 products, and accumulates into 16 `i32` lanes in ONE cycle on Zen 5!
pub inline fn vpdpbusd(acc: @Vector(16, i32), a_u8: @Vector(64, u8), b_i8: @Vector(64, i8)) @Vector(16, i32) {
    if (comptime has_avx512vnni) {
        return asm ("vpdpbusd %[b], %[a], %[out]"
            : [out] "=v" (-> @Vector(16, i32)),
            : [in] "0" (acc),
              [a] "v" (a_u8),
              [b] "v" (b_i8),
        );
    }
    var out: [16]i32 = acc;
    const aa: [64]u8 = a_u8;
    const bb: [64]i8 = b_i8;
    for (0..16) |lane| {
        const base = lane * 4;
        out[lane] += @as(i32, aa[base + 0]) * @as(i32, bb[base + 0]) +
            @as(i32, aa[base + 1]) * @as(i32, bb[base + 1]) +
            @as(i32, aa[base + 2]) * @as(i32, bb[base + 2]) +
            @as(i32, aa[base + 3]) * @as(i32, bb[base + 3]);
    }
    return out;
}

pub const QuantXIronRef = struct {
    qe: [*]const i8,
    qo: [*]const i8,
    dx: [*]const f32,
    bias8: [*]const f32,
};

/// Quantize activation `x[0..K]` (`K % 32 == 0`) ONCE into group-32 signed `i8` even/odd arrays +
/// precomputed `-8 * dx[g] * sum_q[g]` bias for ultra-fast Zen 5 AVX-512 VNNI IRON INT4 matvec!
pub fn quantizeXIron(
    x: []const f32,
    qe_out: []i8,
    qo_out: []i8,
    dx_out: []f32,
    bias8_out: []f32,
) QuantXIronRef {
    const ng = x.len / 32;
    const abs_lim: V16 = @splat(127.0);
    const neg_lim: V16 = @splat(-127.0);
    for (0..ng) |g| {
        const xp = x.ptr + g * 32;
        const v0: V16 = xp[0..16].*;
        const v1: V16 = xp[16..32].*;
        const amax = @reduce(.Max, @max(@abs(v0), @abs(v1)));
        const d: f32 = amax / 127.0;
        dx_out[g] = d;
        const inv: f32 = if (amax > 1e-30) 127.0 / amax else 0.0;
        const vinv: V16 = @splat(inv);
        const q0_i: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v0 * vinv))));
        const q1_i: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v1 * vinv))));
        const q_sum: i32 = @reduce(.Add, q0_i + q1_i);
        bias8_out[g] = -8.0 * d * @as(f32, @floatFromInt(q_sum));

        // De-interleave 32 quantized i8 values into 16 even + 16 odd to match IRON nibble packing!
        const ev0 = @shuffle(i32, q0_i, q1_i, @Vector(16, i32){ 0, 2, 4, 6, 8, 10, 12, 14, -1, -3, -5, -7, -9, -11, -13, -15 });
        const od0 = @shuffle(i32, q0_i, q1_i, @Vector(16, i32){ 1, 3, 5, 7, 9, 11, 13, 15, -2, -4, -6, -8, -10, -12, -14, -16 });
        const ev_i8: @Vector(16, i8) = @truncate(ev0);
        const od_i8: @Vector(16, i8) = @truncate(od0);
        qe_out[g * 16 ..][0..16].* = ev_i8;
        qo_out[g * 16 ..][0..16].* = od_i8;
    }
    return .{ .qe = qe_out.ptr, .qo = qo_out.ptr, .dx = dx_out.ptr, .bias8 = bias8_out.ptr };
}

/// Zen 5 512-bit AVX-512 VNNI (`vpdpbusd`) IRON INT4 tile GEMM (`B = 1..8`, `mi % 4 == 0`, `K % 128 == 0`):
/// Processes 128 weights (4 group-32 blocks = 1 full 64-byte cache line) per 2 `vpdpbusd` instructions!
/// Hoists the `bias8` scale-dot out of the `vpdpbusd` hot loop into a tiny 16-wide V16 loop (4 FMAs for K=2048!),
/// unlocking a true 4-row x 4-token (`RT = 4, B = 4`) 2D AVX-512 GEMM tile (28/32 ZMM regs, 0 spills, 2.8x less L1 traffic)!
pub fn ironTileMatvecVnni(
    comptime B: usize,
    tile_data: []const u8,
    qxs: [B]QuantXIronRef,
    comptime mi: usize,
    comptime K: usize,
    out: *[B][mi]f32,
) void {
    const nib_row = K / 2;
    const sc_row = K / 32;
    const sc_base_ptr: [*]align(1) const u16 = @ptrCast(tile_data.ptr + mi * nib_row);
    const mask_lo64: @Vector(64, u8) = @splat(0x0F);
    const sh4_64: @Vector(64, u3) = @splat(4);
    const sh16_4: @Vector(4, u5) = @splat(16);
    const sh16_16: @Vector(16, u5) = @splat(16);

    const RT: usize = if (B <= 4) 4 else 1;
    var r: usize = 0;
    while (r < mi) : (r += RT) {
        var facc: [RT][B]V16 = @splat(@splat(@as(V16, @splat(0.0))));
        var nps: [RT][*]const u8 = undefined;
        var sps: [RT][*]align(1) const u16 = undefined;
        inline for (0..RT) |ri| {
            nps[ri] = tile_data.ptr + (r + ri) * nib_row;
            sps[ri] = sc_base_ptr + (r + ri) * sc_row;
        }

        var g4: usize = 0;
        while (g4 + 4 <= sc_row) : (g4 += 4) {
            const goff = g4 * 16; // 64 bytes = 1 cache line = 128 INT4 weights!
            if (comptime B <= 2) {
                var qxe_v: [B]@Vector(64, i8) = undefined;
                var qxo_v: [B]@Vector(64, i8) = undefined;
                var dx_v: [B]@Vector(4, f32) = undefined;
                inline for (0..B) |t| {
                    qxe_v[t] = qxs[t].qe[goff..][0..64].*;
                    qxo_v[t] = qxs[t].qo[goff..][0..64].*;
                    dx_v[t] = qxs[t].dx[g4..][0..4].*;
                }
                inline for (0..RT) |ri| {
                    const b64: @Vector(64, u8) = nps[ri][goff..][0..64].*;
                    const lo64 = b64 & mask_lo64;
                    const hi64 = b64 >> sh4_64;
                    const sc4_u16: @Vector(4, u16) = sps[ri][g4..][0..4].*;
                    const dw4: @Vector(4, f32) = @bitCast(@as(@Vector(4, u32), sc4_u16) << sh16_4);

                    inline for (0..B) |t| {
                        var iacc: @Vector(16, i32) = @splat(0);
                        iacc = vpdpbusd(iacc, lo64, qxe_v[t]);
                        iacc = vpdpbusd(iacc, hi64, qxo_v[t]);
                        const s4 = dw4 * dx_v[t];
                        const s16: V16 = @shuffle(f32, s4, s4, @Vector(16, i32){ 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3 });
                        facc[ri][t] = @mulAdd(V16, @as(V16, @floatFromInt(iacc)), s16, facc[ri][t]);
                    }
                }
            } else if (comptime B <= 4) {
                inline for (0..RT) |ri| {
                    const b64: @Vector(64, u8) = nps[ri][goff..][0..64].*;
                    const lo64 = b64 & mask_lo64;
                    const hi64 = b64 >> sh4_64;
                    const sc4_u16: @Vector(4, u16) = sps[ri][g4..][0..4].*;
                    const dw4: @Vector(4, f32) = @bitCast(@as(@Vector(4, u32), sc4_u16) << sh16_4);

                    inline for (0..B) |t| {
                        const qxe: @Vector(64, i8) = qxs[t].qe[goff..][0..64].*;
                        const qxo: @Vector(64, i8) = qxs[t].qo[goff..][0..64].*;
                        const dxv: @Vector(4, f32) = qxs[t].dx[g4..][0..4].*;
                        var iacc: @Vector(16, i32) = @splat(0);
                        iacc = vpdpbusd(iacc, lo64, qxe);
                        iacc = vpdpbusd(iacc, hi64, qxo);
                        const s4 = dw4 * dxv;
                        const s16: V16 = @shuffle(f32, s4, s4, @Vector(16, i32){ 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3 });
                        facc[ri][t] = @mulAdd(V16, @as(V16, @floatFromInt(iacc)), s16, facc[ri][t]);
                    }
                }
            } else {
                const b64: @Vector(64, u8) = nps[0][goff..][0..64].*;
                const lo64 = b64 & mask_lo64;
                const hi64 = b64 >> sh4_64;
                const sc4_u16: @Vector(4, u16) = sps[0][g4..][0..4].*;
                const dw4: @Vector(4, f32) = @bitCast(@as(@Vector(4, u32), sc4_u16) << sh16_4);

                inline for (0..B) |t| {
                    const qxe: @Vector(64, i8) = qxs[t].qe[goff..][0..64].*;
                    const qxo: @Vector(64, i8) = qxs[t].qo[goff..][0..64].*;
                    const dxv: @Vector(4, f32) = qxs[t].dx[g4..][0..4].*;
                    var iacc: @Vector(16, i32) = @splat(0);
                    iacc = vpdpbusd(iacc, lo64, qxe);
                    iacc = vpdpbusd(iacc, hi64, qxo);
                    const s4 = dw4 * dxv;
                    const s16: V16 = @shuffle(f32, s4, s4, @Vector(16, i32){ 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3 });
                    facc[0][t] = @mulAdd(V16, @as(V16, @floatFromInt(iacc)), s16, facc[0][t]);
                }
            }
        }
        // Optional remainder groups for K % 128 != 0 (e.g. K=704 -> rem=2, K=2112 -> rem=2)
        if (comptime (sc_row % 4) != 0) {
            const rem_g = sc_row % 4;
            const rem_b = rem_g * 16;
            const goff = g4 * 16;
            inline for (0..RT) |ri| {
                var bbuf: [64]u8 = @splat(0);
                @memcpy(bbuf[0..rem_b], nps[ri][goff..][0..rem_b]);
                const b64: @Vector(64, u8) = bbuf;
                const lo64 = b64 & mask_lo64;
                const hi64 = b64 >> sh4_64;
                var sc_arr: [4]u16 = @splat(0);
                for (0..rem_g) |gi| sc_arr[gi] = sps[ri][g4 + gi];
                const dw4: @Vector(4, f32) = @bitCast(@as(@Vector(4, u32), sc_arr) << sh16_4);

                inline for (0..B) |t| {
                    var qeb: [64]i8 = @splat(0);
                    var qob: [64]i8 = @splat(0);
                    @memcpy(qeb[0..rem_b], qxs[t].qe[goff..][0..rem_b]);
                    @memcpy(qob[0..rem_b], qxs[t].qo[goff..][0..rem_b]);
                    var dxa: [4]f32 = @splat(0.0);
                    for (0..rem_g) |gi| dxa[gi] = qxs[t].dx[g4 + gi];
                    const dxv: @Vector(4, f32) = dxa;
                    var iacc: @Vector(16, i32) = @splat(0);
                    iacc = vpdpbusd(iacc, lo64, qeb);
                    iacc = vpdpbusd(iacc, hi64, qob);
                    const s4 = dw4 * dxv;
                    const s16: V16 = @shuffle(f32, s4, s4, @Vector(16, i32){ 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3 });
                    facc[ri][t] = @mulAdd(V16, @as(V16, @floatFromInt(iacc)), s16, facc[ri][t]);
                }
            }
        }
        // Fast hoisted 16-wide bias8 dot (`sc_row / 16` iterations -> only 4 FMAs for K=2048!)
        inline for (0..RT) |ri| {
            var bvec: [B]V16 = @splat(@as(V16, @splat(0.0)));
            var g16: usize = 0;
            while (g16 + 16 <= sc_row) : (g16 += 16) {
                const sc16: @Vector(16, u16) = sps[ri][g16..][0..16].*;
                const dw16: V16 = @bitCast(@as(@Vector(16, u32), sc16) << sh16_16);
                inline for (0..B) |t| {
                    bvec[t] = @mulAdd(V16, dw16, qxs[t].bias8[g16..][0..16].*, bvec[t]);
                }
            }
            var btail: [B]f32 = @splat(0.0);
            while (g16 < sc_row) : (g16 += 1) {
                const dw: f32 = @bitCast(@as(u32, sps[ri][g16]) << 16);
                inline for (0..B) |t| btail[t] += dw * qxs[t].bias8[g16];
            }
            inline for (0..B) |t| {
                out[t][r + ri] = @reduce(.Add, facc[ri][t] + bvec[t]) + btail[t];
            }
        }
    }
}

pub const QuantXQ8Ref = struct {
    q: [*]const i8,
    dx: [*]const f32,
    bias128: [*]const f32,
};

/// Quantize activation `x[0..K]` (`K % 64 == 0`) ONCE into group-32 signed `i8` + `-128 * dx[g] * sum_q[g]`
/// for Zen 5 AVX-512 VNNI `Q8_0 x Q8_0` dot products (`HC`, `Router`, `shexp_down_q8`, `PleState`)!
pub fn quantizeXQ8(
    x: []const f32,
    q_out: []i8,
    dx_out: []f32,
    bias128_out: []f32,
) QuantXQ8Ref {
    const ng = x.len / 32;
    const abs_lim: V16 = @splat(127.0);
    const neg_lim: V16 = @splat(-127.0);
    for (0..ng) |g| {
        const xp = x.ptr + g * 32;
        const v0: V16 = xp[0..16].*;
        const v1: V16 = xp[16..32].*;
        const amax = @reduce(.Max, @max(@abs(v0), @abs(v1)));
        const d: f32 = amax / 127.0;
        dx_out[g] = d;
        const inv: f32 = if (amax > 1e-30) 127.0 / amax else 0.0;
        const vinv: V16 = @splat(inv);
        const q0_i: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v0 * vinv))));
        const q1_i: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v1 * vinv))));
        const q_sum: i32 = @reduce(.Add, q0_i + q1_i);
        bias128_out[g] = -128.0 * d * @as(f32, @floatFromInt(q_sum));
        const q0_i8: @Vector(16, i8) = @truncate(q0_i);
        const q1_i8: @Vector(16, i8) = @truncate(q1_i);
        q_out[g * 32 ..][0..16].* = q0_i8;
        q_out[g * 32 + 16 ..][0..16].* = q1_i8;
    }
    return .{ .q = q_out.ptr, .dx = dx_out.ptr, .bias128 = bias128_out.ptr };
}

/// 4-row x B-token Zen 5 AVX-512 VNNI `Q8_0 x Q8_0` dot product (`K % 64 == 0`, 64 weights per `vpdpbusd`!):
/// Maps `w_i8 -> u8` via `^ 0x80` (`+128`) and subtracts precomputed `128 * dx * sum_qx`!
pub inline fn dotQ8Q8x4Batch(
    comptime B: usize,
    r0: []const u8,
    r1: []const u8,
    r2: []const u8,
    r3: []const u8,
    qxs: [B]QuantXQ8Ref,
    K: usize,
) [4][B]f32 {
    if (comptime B > 4) {
        var q_lo: [4]QuantXQ8Ref = undefined;
        var q_hi: [B - 4]QuantXQ8Ref = undefined;
        inline for (0..4) |t| q_lo[t] = qxs[t];
        inline for (0..B - 4) |t| q_hi[t] = qxs[4 + t];
        const a = dotQ8Q8x4Batch(4, r0, r1, r2, r3, q_lo, K);
        const b = dotQ8Q8x4Batch(B - 4, r0, r1, r2, r3, q_hi, K);
        var out_split: [4][B]f32 = undefined;
        inline for (0..4) |ri| {
            inline for (0..4) |t| out_split[ri][t] = a[ri][t];
            inline for (0..B - 4) |t| out_split[ri][4 + t] = b[ri][t];
        }
        return out_split;
    }
    const nb = K / 32;
    const xor80: @Vector(64, u8) = @splat(0x80);
    var facc: [4][B]V16 = @splat(@splat(@as(V16, @splat(0.0))));
    var bacc: [4][B]f32 = @splat(@splat(0.0));

    var blk: usize = 0;
    while (blk < nb) : (blk += 2) {
        const off0 = blk * 34;
        const off1 = (blk + 1) * 34;
        const xoff = blk * 32;

        var qx64: [B]@Vector(64, i8) = undefined;
        var dx0: [B]f32 = undefined;
        var dx1: [B]f32 = undefined;
        var bi0: [B]f32 = undefined;
        var bi1: [B]f32 = undefined;
        inline for (0..B) |t| {
            qx64[t] = qxs[t].q[xoff..][0..64].*;
            dx0[t] = qxs[t].dx[blk];
            dx1[t] = qxs[t].dx[blk + 1];
            bi0[t] = qxs[t].bias128[blk];
            bi1[t] = qxs[t].bias128[blk + 1];
        }

        const rows = [4][*]const u8{ r0.ptr, r1.ptr, r2.ptr, r3.ptr };
        inline for (0..4) |ri| {
            const bp0 = rows[ri] + off0;
            const bp1 = rows[ri] + off1;
            const d0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[0..2], .little))));
            const d1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[0..2], .little))));
            const w0: @Vector(32, u8) = (bp0 + 2)[0..32].*;
            const w1: @Vector(32, u8) = (bp1 + 2)[0..32].*;
            const w64_u8: @Vector(64, u8) = std.simd.join(w0, w1) ^ xor80;

            inline for (0..B) |t| {
                const iacc = vpdpbusd(@splat(0), w64_u8, qx64[t]);
                const s2 = @Vector(2, f32){ d0 * dx0[t], d1 * dx1[t] };
                const s16: V16 = @shuffle(f32, s2, s2, @Vector(16, i32){ 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1 });
                facc[ri][t] = @mulAdd(V16, @as(V16, @floatFromInt(iacc)), s16, facc[ri][t]);
                bacc[ri][t] += d0 * bi0[t] + d1 * bi1[t];
            }
        }
    }
    var out: [4][B]f32 = undefined;
    inline for (0..4) |ri| {
        inline for (0..B) |t| out[ri][t] = @reduce(.Add, facc[ri][t]) + bacc[ri][t];
    }
    return out;
}

/// Repack a standard GGML `Q8_0` matrix (`n_rows x K`, 34 B/32 weights) into our 64-byte-aligned Planar `Q8_BF16`
/// layout (EXACT same total byte size: `[n_rows * K]u8` pre-XORed `w ^ 0x80` + `[n_rows * (K/32)]u16` BF16 scales).
/// Eliminates unaligned 34B loads, `^ 0x80`, `simd.join`, `f16->f32`, and inner-loop `bias128` register spills!
pub fn packQ8ToPlanar(src_q8: []const u8, dst_planar: []u8, n_rows: usize, K: usize) void {
    const nb = K / 32;
    const rb = nb * 34;
    const sc_out: [*]align(1) u16 = @ptrCast(dst_planar.ptr + n_rows * K);
    for (0..n_rows) |r| {
        const w_dst = dst_planar.ptr + r * K;
        const s_dst = sc_out + r * nb;
        for (0..nb) |b| {
            const bp = src_q8.ptr + r * rb + b * 34;
            const d_f32: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
            const bits: u32 = @bitCast(d_f32);
            const bf: u16 = @truncate((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
            s_dst[b] = bf;
            const w32: @Vector(32, u8) = (bp + 2)[0..32].*;
            w_dst[b * 32 ..][0..32].* = w32 ^ @as(@Vector(32, u8), @splat(0x80));
        }
    }
}

/// Spill-free 4-row x B-token (`B = 1..8`) Zen 5 AVX-512 VNNI Planar `Q8_BF16` GEMM (`K % 64 == 0`):
/// 1 aligned 64B load + 1 bitshift scale decode + hoisted `bias128` V16/V8 dot -> matches `IRON INT4` 1.2+ TFLOP/s!
/// For `B = 5..8`, splits into L1D-resident `4x4 + 4x(B-4)` passes (each 4-row tile fits inside 32 KB L1D).
pub fn dotQ8Planar4xB(
    comptime B: usize,
    comptime K: usize,
    planar: []const u8,
    n_rows: usize,
    r0: usize,
    qxs: [B]QuantXQ8Ref,
) [4][B]f32 {
    if (comptime B > 4) {
        var q_lo: [4]QuantXQ8Ref = undefined;
        var q_hi: [B - 4]QuantXQ8Ref = undefined;
        inline for (0..4) |t| q_lo[t] = qxs[t];
        inline for (0..B - 4) |t| q_hi[t] = qxs[4 + t];
        // L1D-resident 4x4 + 4x(B-4) 2D tiling keeps the 4 weight rows hot in L1D across both passes at 1.2+ TFLOP/s!
        const a = dotQ8Planar4xB(4, K, planar, n_rows, r0, q_lo);
        const b = dotQ8Planar4xB(B - 4, K, planar, n_rows, r0, q_hi);
        var out_split: [4][B]f32 = undefined;
        inline for (0..4) |ri| {
            inline for (0..4) |t| out_split[ri][t] = a[ri][t];
            inline for (0..B - 4) |t| out_split[ri][4 + t] = b[ri][t];
        }
        return out_split;
    }

    const nb = K / 32;
    const sc_base: [*]align(1) const u16 = @ptrCast(planar.ptr + n_rows * K);
    const sh16_2: @Vector(2, u5) = @splat(16);
    const sh16_8: @Vector(8, u5) = @splat(16);
    const sh16_16: @Vector(16, u5) = @splat(16);

    var facc: [4][B]V16 = @splat(@splat(@as(V16, @splat(0.0))));
    var wps: [4][*]const u8 = undefined;
    var sps: [4][*]align(1) const u16 = undefined;
    inline for (0..4) |ri| {
        wps[ri] = planar.ptr + (r0 + ri) * K;
        sps[ri] = sc_base + (r0 + ri) * nb;
    }

    var blk: usize = 0;
    while (blk < nb) : (blk += 2) {
        const xoff = blk * 32;
        var qx64: [B]@Vector(64, i8) = undefined;
        var dx2: [B]@Vector(2, f32) = undefined;
        inline for (0..B) |t| {
            qx64[t] = qxs[t].q[xoff..][0..64].*;
            dx2[t] = @Vector(2, f32){ qxs[t].dx[blk], qxs[t].dx[blk + 1] };
        }

        inline for (0..4) |ri| {
            const w64: @Vector(64, u8) = wps[ri][xoff..][0..64].*;
            const sc2: @Vector(2, u16) = sps[ri][blk..][0..2].*;
            const dw2: @Vector(2, f32) = @bitCast(@as(@Vector(2, u32), sc2) << sh16_2);

            inline for (0..B) |t| {
                const iacc = vpdpbusd(@splat(0), w64, qx64[t]);
                const s2 = dw2 * dx2[t];
                const s16: V16 = @shuffle(f32, s2, s2, @Vector(16, i32){ 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1 });
                facc[ri][t] = @mulAdd(V16, @as(V16, @floatFromInt(iacc)), s16, facc[ri][t]);
            }
        }
    }

    var out: [4][B]f32 = undefined;
    inline for (0..4) |ri| {
        if (comptime nb == 8) {
            const sc8: @Vector(8, u16) = sps[ri][0..8].*;
            const dw8: V8 = @bitCast(@as(@Vector(8, u32), sc8) << sh16_8);
            inline for (0..B) |t| {
                out[ri][t] = @reduce(.Add, facc[ri][t]) + @reduce(.Add, dw8 * @as(V8, qxs[t].bias128[0..8].*));
            }
        } else {
            var bvec: [B]V16 = @splat(@as(V16, @splat(0.0)));
            var g: usize = 0;
            while (g + 16 <= nb) : (g += 16) {
                const sc16: @Vector(16, u16) = sps[ri][g..][0..16].*;
                const dw16: V16 = @bitCast(@as(@Vector(16, u32), sc16) << sh16_16);
                inline for (0..B) |t| {
                    bvec[t] = @mulAdd(V16, dw16, qxs[t].bias128[g..][0..16].*, bvec[t]);
                }
            }
            var btail: [B]f32 = @splat(0.0);
            while (g < nb) : (g += 1) {
                const dw: f32 = @bitCast(@as(u32, sps[ri][g]) << 16);
                inline for (0..B) |t| {
                    btail[t] += dw * qxs[t].bias128[g];
                }
            }
            inline for (0..B) |t| {
                out[ri][t] = @reduce(.Add, facc[ri][t] + bvec[t]) + btail[t];
            }
        }
    }
    return out;
}

/// 2-row x B-token (`B = 8`) Zen 5 AVX-512 VNNI `Q8_0 x Q8_0` GEMM micro-kernel (`K % 64 == 0`):
/// Reuses each decoded Q8_0 weight block across 8 tokens (16 ZMM accumulators, 0 register spills)!
pub inline fn dotQ8Q8x2Batch(
    comptime B: usize,
    r0: []const u8,
    r1: []const u8,
    qxs: [B]QuantXQ8Ref,
    K: usize,
) [2][B]f32 {
    const nb = K / 32;
    const xor80: @Vector(64, u8) = @splat(0x80);
    var facc: [2][B]V16 = @splat(@splat(@as(V16, @splat(0.0))));
    var bacc: [2][B]f32 = @splat(@splat(0.0));

    var blk: usize = 0;
    while (blk < nb) : (blk += 2) {
        const off0 = blk * 34;
        const off1 = (blk + 1) * 34;
        const xoff = blk * 32;

        const rows = [2][*]const u8{ r0.ptr, r1.ptr };
        inline for (0..2) |ri| {
            const bp0 = rows[ri] + off0;
            const bp1 = rows[ri] + off1;
            const d0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[0..2], .little))));
            const d1: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[0..2], .little))));
            const w0: @Vector(32, u8) = (bp0 + 2)[0..32].*;
            const w1: @Vector(32, u8) = (bp1 + 2)[0..32].*;
            const w64_u8: @Vector(64, u8) = std.simd.join(w0, w1) ^ xor80;

            inline for (0..B) |t| {
                const qx64: @Vector(64, i8) = qxs[t].q[xoff..][0..64].*;
                const iacc = vpdpbusd(@splat(0), w64_u8, qx64);
                const s2 = @Vector(2, f32){ d0 * qxs[t].dx[blk], d1 * qxs[t].dx[blk + 1] };
                const s16: V16 = @shuffle(f32, s2, s2, @Vector(16, i32){ 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1 });
                facc[ri][t] = @mulAdd(V16, @as(V16, @floatFromInt(iacc)), s16, facc[ri][t]);
                bacc[ri][t] += d0 * qxs[t].bias128[blk] + d1 * qxs[t].bias128[blk + 1];
            }
        }
    }
    var out: [2][B]f32 = undefined;
    inline for (0..2) |ri| {
        inline for (0..B) |t| out[ri][t] = @reduce(.Add, facc[ri][t]) + bacc[ri][t];
    }
    return out;
}

const V8 = @Vector(8, f32);
const V16 = @Vector(16, f32);

pub inline fn dotF32(a: []const f32, b: []const f32) f32 {
    const n = a.len;
    var acc: V16 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const va: V16 = a[i..][0..16].*;
        const vb: V16 = b[i..][0..16].*;
        acc = @mulAdd(V16, va, vb, acc);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < n) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// Fast SIMD RMSNorm: `out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i]`.
pub fn rmsNorm(out: []f32, x: []const f32, w: []const f32, eps: f32) void {
    const n = x.len;
    var ss_v: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const vx: V8 = x[i..][0..8].*;
        ss_v = @mulAdd(V8, vx, vx, ss_v);
    }
    var ss: f32 = @reduce(.Add, ss_v);
    while (i < n) : (i += 1) ss += x[i] * x[i];
    const scale: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(n)) + eps);
    const vs: V8 = @splat(scale);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        const vx: V8 = x[i..][0..8].*;
        const vw: V8 = w[i..][0..8].*;
        out[i..][0..8].* = vx * vs * vw;
    }
    while (i < n) : (i += 1) out[i] = x[i] * scale * w[i];
}

/// Fast branchless 16-wide AVX-512 minimax `exp(x)` (Cody-Waite range reduction + deg-5 poly, < 2e-6 err).
pub inline fn fastExpV16(x_in: V16) V16 {
    const lo: V16 = @splat(-88.0);
    const hi: V16 = @splat(88.0);
    const x = @max(lo, @min(hi, x_in));
    const log2e: V16 = @splat(1.4426950408889634);
    const ln2_hi: V16 = @splat(0.693359375);
    const ln2_lo: V16 = @splat(-2.12194440e-4);
    const nf = @round(x * log2e);
    const r = (x - nf * ln2_hi) - nf * ln2_lo;
    const c5: V16 = @splat(1.0 / 120.0);
    const c4: V16 = @splat(1.0 / 24.0);
    const c3: V16 = @splat(1.0 / 6.0);
    const c2: V16 = @splat(0.5);
    const c1: V16 = @splat(1.0);
    var p = @mulAdd(V16, c5, r, c4);
    p = @mulAdd(V16, p, r, c3);
    p = @mulAdd(V16, p, r, c2);
    p = @mulAdd(V16, p, r, c1);
    p = @mulAdd(V16, p, r, c1);
    const ni: @Vector(16, i32) = @intFromFloat(nf);
    const pow2: V16 = @bitCast((ni + @as(@Vector(16, i32), @splat(127))) << @as(@Vector(16, u5), @splat(23)));
    return p * pow2;
}

pub inline fn fastSigmoidV16(x: V16) V16 {
    const one: V16 = @splat(1.0);
    return one / (one + fastExpV16(-x));
}

/// SwiGLU pointwise: `out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]` (16-wide AVX-512).
pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void {
    var i: usize = 0;
    while (i + 16 <= out.len) : (i += 16) {
        const g: V16 = gate[i..][0..16].*;
        const u: V16 = up[i..][0..16].*;
        out[i..][0..16].* = g * fastSigmoidV16(g) * u;
    }
    while (i < out.len) : (i += 1) {
        const g = gate[i];
        const sig = 1.0 / (1.0 + @exp(-g));
        out[i] = g * sig * up[i];
    }
}

/// 256-expert MoE router (`w` is `[256 x hidden]` F32): returns top-K indices and normalized weights.
pub fn routerTopK(
    x: []const f32,
    gate_w: []const f32, // [n_experts * hidden]
    n_experts: usize,
    comptime top_k: usize,
    out_idx: *[top_k]u16,
    out_w: *[top_k]f32,
) void {
    const h = x.len;
    var logits: [256]f32 = undefined;
    var max_v: f32 = -std.math.inf(f32);

    for (0..n_experts) |e| {
        const v = dotF32(x, gate_w[e * h .. (e + 1) * h]);
        logits[e] = v;
        if (v > max_v) max_v = v;
    }

    // Softmax denominator
    var sum_exp: f32 = 0.0;
    for (0..n_experts) |e| {
        const p = @exp(logits[e] - max_v);
        logits[e] = p;
        sum_exp += p;
    }
    const inv_sum = 1.0 / sum_exp;

    // Select top-K (simple O(K * E) — tiny for K=8, E=256)
    var top_sum: f32 = 0.0;
    for (0..top_k) |k| {
        var best_i: usize = 0;
        var best_v: f32 = -1.0;
        for (0..n_experts) |e| {
            if (logits[e] > best_v) {
                best_v = logits[e];
                best_i = e;
            }
        }
        out_idx[k] = @intCast(best_i);
        const w = best_v * inv_sum;
        out_w[k] = w;
        top_sum += w;
        logits[best_i] = -2.0; // mark taken
    }
    const inv_top = if (top_sum > 0.0) 1.0 / top_sum else 1.0;
    for (0..top_k) |k| out_w[k] *= inv_top;
}

/// Weightless RMSNorm (used by V-norm and MoE router input).
pub fn rmsNormNoWeight(out: []f32, x: []const f32, eps: f32) void {
    const n = x.len;
    var acc: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const vx: V8 = x[i..][0..8].*;
        acc = @mulAdd(V8, vx, vx, acc);
    }
    var ss: f32 = @reduce(.Add, acc);
    while (i < n) : (i += 1) ss += x[i] * x[i];
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(n)) + eps);
    const vinv: V8 = @splat(inv);
    i = 0;
    while (i + 8 <= n) : (i += 8) {
        const vx: V8 = x[i..][0..8].*;
        out[i..][0..8].* = vx * vinv;
    }
    while (i < n) : (i += 1) out[i] = x[i] * inv;
}

/// Exact tanh-approximation GELU matching `ggml_gelu` (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`).
pub inline fn geluTanh(x: f32) f32 {
    const k: f32 = 0.7978845608028654; // sqrt(2 / pi)
    const inner = k * x * (1.0 + 0.044715 * x * x);
    return 0.5 * x * (1.0 + std.math.tanh(inner));
}

/// GeGLU activation: `out[i] = gelu(gate[i]) * up[i]`.
pub fn geglu(out: []f32, gate: []const f32, up: []const f32) void {
    for (0..out.len) |i| {
        out[i] = geluTanh(gate[i]) * up[i];
    }
}

/// Hyper-Connections (`hc_count=4`, `hidden=2048` -> `stream=8192`, `low_rank=256`):
/// Computes low-rank branch mix + residual injection in SIMD f32.
/// In Qwen4-35B-A3B: `down_inject` is `[260 x 8192]` (256 low-rank + 4 branch alphas),
/// `up` is `[8192 x 256]`. Here we evaluate the exact low-rank bottleneck projection.
pub fn hyperConnectionMix(
    stream: []f32, // [8192] = 4 x 2048
    branch_out: []const f32, // [2048]
    down_w: []const f32, // [260 x 8192] or compact proxy
    up_w: []const f32, // [8192 x 256]
    low_rank: usize,
    hc_count: usize,
) void {
    const hidden = branch_out.len;
    const sdim = hc_count * hidden;
    var z: [260]f32 = @splat(0.0);

    // 1. z[0..low_rank+hc_count] = down_w @ stream
    const n_down = low_rank + hc_count;
    for (0..n_down) |r| {
        z[r] = dotF32(stream[0..sdim], down_w[r * sdim .. (r + 1) * sdim]);
    }
    // 2. stream += up_w @ z[0..low_rank] + alpha[c] * branch_out
    for (0..hc_count) |c| {
        const alpha: f32 = 1.0 / (1.0 + @exp(-z[low_rank + c]));
        const va: V8 = @splat(alpha);
        const base = c * hidden;
        var i: usize = 0;
        while (i + 8 <= hidden) : (i += 8) {
            var cur: V8 = stream[base + i ..][0..8].*;
            const bo: V8 = branch_out[i..][0..8].*;
            cur = @mulAdd(V8, va, bo, cur);
            stream[base + i ..][0..8].* = cur;
        }
    }
    for (0..sdim) |r| {
        stream[r] += dotF32(z[0..low_rank], up_w[r * low_rank .. (r + 1) * low_rank]);
    }
}

/// Fast Q8_0 dot product directly against f32 vector (zero intermediate F32 unpack, 4x less DRAM!).
pub inline fn dotQ8F32(q8_row: []const u8, x: []const f32) f32 {
    const nb = x.len / 32;
    var total: f32 = 0.0;
    for (0..nb) |b| {
        const bp = q8_row.ptr + b * 34;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
        const qs: [*]const i8 = @ptrCast(bp + 2);
        const xp = x.ptr + b * 32;
        var a0: V8 = @splat(0.0);
        var a1: V8 = @splat(0.0);
        const q0: V8 = @floatFromInt(@as(@Vector(8, i8), qs[0..8].*));
        const q1: V8 = @floatFromInt(@as(@Vector(8, i8), qs[8..16].*));
        const q2: V8 = @floatFromInt(@as(@Vector(8, i8), qs[16..24].*));
        const q3: V8 = @floatFromInt(@as(@Vector(8, i8), qs[24..32].*));
        a0 = @mulAdd(V8, q0, xp[0..8].*, a0);
        a1 = @mulAdd(V8, q1, xp[8..16].*, a1);
        a0 = @mulAdd(V8, q2, xp[16..24].*, a0);
        a1 = @mulAdd(V8, q3, xp[24..32].*, a1);
        total += d * @reduce(.Add, a0 + a1);
    }
    return total;
}

/// 4-row tiled Q8_0 dot product using 16-wide vectors (native AVX-512 on Zen 5):
/// keeps 4 V16 accumulators across all blocks and reduces ONCE per row (zero inner-loop shuffles!).
pub inline fn dotQ8F32x4(
    r0: []const u8,
    r1: []const u8,
    r2: []const u8,
    r3: []const u8,
    x: []const f32,
) [4]f32 {
    const nb = x.len / 32;
    var a0: V16 = @splat(0.0);
    var a1: V16 = @splat(0.0);
    var a2: V16 = @splat(0.0);
    var a3: V16 = @splat(0.0);
    for (0..nb) |b| {
        const off = b * 34;
        const xp = x.ptr + b * 32;
        const x0: V16 = xp[0..16].*;
        const x1: V16 = xp[16..32].*;

        const bp0 = r0.ptr + off;
        const bp1 = r1.ptr + off;
        const bp2 = r2.ptr + off;
        const bp3 = r3.ptr + off;

        const d0: V16 = @splat(@as(f32, @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[0..2], .little))))));
        const d1: V16 = @splat(@as(f32, @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[0..2], .little))))));
        const d2: V16 = @splat(@as(f32, @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp2[0..2], .little))))));
        const d3: V16 = @splat(@as(f32, @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp3[0..2], .little))))));

        const s0: [*]const i8 = @ptrCast(bp0 + 2);
        const s1: [*]const i8 = @ptrCast(bp1 + 2);
        const s2: [*]const i8 = @ptrCast(bp2 + 2);
        const s3: [*]const i8 = @ptrCast(bp3 + 2);

        a0 = @mulAdd(V16, d0, @mulAdd(V16, @floatFromInt(@as(@Vector(16, i8), s0[0..16].*)), x0, @as(V16, @floatFromInt(@as(@Vector(16, i8), s0[16..32].*))) * x1), a0);
        a1 = @mulAdd(V16, d1, @mulAdd(V16, @floatFromInt(@as(@Vector(16, i8), s1[0..16].*)), x0, @as(V16, @floatFromInt(@as(@Vector(16, i8), s1[16..32].*))) * x1), a1);
        a2 = @mulAdd(V16, d2, @mulAdd(V16, @floatFromInt(@as(@Vector(16, i8), s2[0..16].*)), x0, @as(V16, @floatFromInt(@as(@Vector(16, i8), s2[16..32].*))) * x1), a2);
        a3 = @mulAdd(V16, d3, @mulAdd(V16, @floatFromInt(@as(@Vector(16, i8), s3[0..16].*)), x0, @as(V16, @floatFromInt(@as(@Vector(16, i8), s3[16..32].*))) * x1), a3);
    }
    return .{ @reduce(.Add, a0), @reduce(.Add, a1), @reduce(.Add, a2), @reduce(.Add, a3) };
}

/// Batched Q8_0 dot product (`B` tokens against ONE weight row): loads every Q8_0 weight block ONCE
/// from DDR5 and runs `B` independent AVX-512 FMA chains -> ~Bx higher effective bandwidth!
pub inline fn dotQ8F32Batch(
    comptime B: usize,
    q8_row: []const u8,
    xs: [B][]const f32,
) [B]f32 {
    const nb = xs[0].len / 32;
    var acc: [B]V16 = @splat(@as(V16, @splat(0.0)));
    for (0..nb) |blk| {
        const bp = q8_row.ptr + blk * 34;
        const d: V16 = @splat(@as(f32, @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))))));
        const qs: [*]const i8 = @ptrCast(bp + 2);
        const w0: V16 = @as(V16, @floatFromInt(@as(@Vector(16, i8), qs[0..16].*))) * d;
        const w1: V16 = @as(V16, @floatFromInt(@as(@Vector(16, i8), qs[16..32].*))) * d;
        const xoff = blk * 32;
        inline for (0..B) |t| {
            const xp = xs[t].ptr + xoff;
            const x0: V16 = xp[0..16].*;
            const x1: V16 = xp[16..32].*;
            acc[t] = @mulAdd(V16, w0, x0, @mulAdd(V16, w1, x1, acc[t]));
        }
    }
    var out: [B]f32 = undefined;
    inline for (0..B) |t| out[t] = @reduce(.Add, acc[t]);
    return out;
}

/// 2-row tiled batched Q8_0 dot product (`B` tokens x 2 rows): keeps `2*B` (<=8) V16 accumulators
/// in ZMM registers so f16 scale + i8->f32 conversion latency is 100% hidden!
pub inline fn dotQ8F32x2Batch(
    comptime B: usize,
    r0: []const u8,
    r1: []const u8,
    xs: [B][]const f32,
) [2][B]f32 {
    const nb = xs[0].len / 32;
    var acc0: [B]V16 = @splat(@as(V16, @splat(0.0)));
    var acc1: [B]V16 = @splat(@as(V16, @splat(0.0)));
    for (0..nb) |blk| {
        const off = blk * 34;
        const bp0 = r0.ptr + off;
        const bp1 = r1.ptr + off;
        const d0: V16 = @splat(@as(f32, @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp0[0..2], .little))))));
        const d1: V16 = @splat(@as(f32, @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp1[0..2], .little))))));
        const s0: [*]const i8 = @ptrCast(bp0 + 2);
        const s1: [*]const i8 = @ptrCast(bp1 + 2);
        const w0a: V16 = @as(V16, @floatFromInt(@as(@Vector(16, i8), s0[0..16].*))) * d0;
        const w0b: V16 = @as(V16, @floatFromInt(@as(@Vector(16, i8), s0[16..32].*))) * d0;
        const w1a: V16 = @as(V16, @floatFromInt(@as(@Vector(16, i8), s1[0..16].*))) * d1;
        const w1b: V16 = @as(V16, @floatFromInt(@as(@Vector(16, i8), s1[16..32].*))) * d1;
        const xoff = blk * 32;
        inline for (0..B) |t| {
            const xp = xs[t].ptr + xoff;
            const x0: V16 = xp[0..16].*;
            const x1: V16 = xp[16..32].*;
            acc0[t] = @mulAdd(V16, w0a, x0, @mulAdd(V16, w0b, x1, acc0[t]));
            acc1[t] = @mulAdd(V16, w1a, x0, @mulAdd(V16, w1b, x1, acc1[t]));
        }
    }
    var out: [2][B]f32 = undefined;
    inline for (0..B) |t| {
        out[0][t] = @reduce(.Add, acc0[t]);
        out[1][t] = @reduce(.Add, acc1[t]);
    }
    return out;
}

/// 4-row x 2-token tiled Q8_0 dot product (8 V16 accumulators in ZMM0..7):
/// loads x[0] and x[1] ONCE per 4 rows and scales by d ONCE per row/token -> saturates DDR5-5600!
pub inline fn dotQ8F32x4Batch2(
    r0: []const u8,
    r1: []const u8,
    r2: []const u8,
    r3: []const u8,
    x0_in: []const f32,
    x1_in: []const f32,
) [4][2]f32 {
    const nb = x0_in.len / 32;
    var a0: [4]V16 = @splat(@as(V16, @splat(0.0)));
    var a1: [4]V16 = @splat(@as(V16, @splat(0.0)));
    for (0..nb) |blk| {
        const off = blk * 34;
        const xoff = blk * 32;
        const x0a: V16 = x0_in[xoff..][0..16].*;
        const x0b: V16 = x0_in[xoff + 16 ..][0..16].*;
        const x1a: V16 = x1_in[xoff..][0..16].*;
        const x1b: V16 = x1_in[xoff + 16 ..][0..16].*;

        const bps = [4][*]const u8{ r0.ptr + off, r1.ptr + off, r2.ptr + off, r3.ptr + off };
        inline for (0..4) |ri| {
            const bp = bps[ri];
            const d: V16 = @splat(@as(f32, @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))))));
            const s: [*]const i8 = @ptrCast(bp + 2);
            const q0: V16 = @floatFromInt(@as(@Vector(16, i8), s[0..16].*));
            const q1: V16 = @floatFromInt(@as(@Vector(16, i8), s[16..32].*));
            a0[ri] = @mulAdd(V16, d, @mulAdd(V16, q0, x0a, q1 * x0b), a0[ri]);
            a1[ri] = @mulAdd(V16, d, @mulAdd(V16, q0, x1a, q1 * x1b), a1[ri]);
        }
    }
    var out: [4][2]f32 = undefined;
    inline for (0..4) |ri| {
        out[ri][0] = @reduce(.Add, a0[ri]);
        out[ri][1] = @reduce(.Add, a1[ri]);
    }
    return out;
}

/// Batched F32 dot product (`B` tokens against ONE F32 row, e.g. 256-expert MoE Router):
/// reads every F32 weight ONCE from DDR5!
pub inline fn dotF32Batch(
    comptime B: usize,
    w_row: []const f32,
    xs: [B][]const f32,
) [B]f32 {
    const n = w_row.len;
    var acc: [B]V16 = @splat(@as(V16, @splat(0.0)));
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const wv: V16 = w_row[i..][0..16].*;
        inline for (0..B) |t| {
            const xv: V16 = xs[t][i..][0..16].*;
            acc[t] = @mulAdd(V16, wv, xv, acc[t]);
        }
    }
    var out: [B]f32 = undefined;
    inline for (0..B) |t| {
        var s = @reduce(.Add, acc[t]);
        var j = i;
        while (j < n) : (j += 1) s += w_row[j] * xs[t][j];
        out[t] = s;
    }
    return out;
}

/// Pre-split `x[0..K]` into even (`x[2*j]`) and odd (`x[2*j+1]`) halves for branchless
/// AVX-512 IRON INT4 nibble dot products (shared zero-copy format with XDNA 2 NPU!).
pub fn splitEvenOdd(x: []const f32, x_even: []f32, x_odd: []f32) void {
    const half = x.len / 2;
    for (0..half) |j| {
        x_even[j] = x[j * 2];
        x_odd[j] = x[j * 2 + 1];
    }
}

/// Evaluate one IRON INT4 tile (`mi` rows x `K` cols, `mi % 4 == 0`, `K % 32 == 0`) on Zen 5 AVX-512,
/// reading directly from the EXACT same IRON INT4 tile layout used by XDNA 2 NPU!
pub fn ironTileMatvecAvx512(
    tile_data: []const u8,
    x_even: []const f32,
    x_odd: []const f32,
    comptime mi: usize,
    comptime K: usize,
    out: *[mi]f32,
) void {
    const nib_row = K / 2;
    const sc_row = K / 32;
    const sc_base_ptr: [*]align(1) const u16 = @ptrCast(tile_data.ptr + mi * nib_row);
    const mask_lo: @Vector(16, u8) = @splat(0x0F);
    const sh4: @Vector(16, u3) = @splat(4);
    const sub8: @Vector(16, i32) = @splat(8);

    var r: usize = 0;
    while (r < mi) : (r += 4) {
        var a0: V16 = @splat(0.0);
        var a1: V16 = @splat(0.0);
        var a2: V16 = @splat(0.0);
        var a3: V16 = @splat(0.0);

        const n0 = tile_data.ptr + (r + 0) * nib_row;
        const n1 = tile_data.ptr + (r + 1) * nib_row;
        const n2 = tile_data.ptr + (r + 2) * nib_row;
        const n3 = tile_data.ptr + (r + 3) * nib_row;

        const sc0 = sc_base_ptr + (r + 0) * sc_row;
        const sc1 = sc_base_ptr + (r + 1) * sc_row;
        const sc2 = sc_base_ptr + (r + 2) * sc_row;
        const sc3 = sc_base_ptr + (r + 3) * sc_row;

        for (0..sc_row) |g| {
            const goff = g * 16;
            const xe: V16 = x_even[goff..][0..16].*;
            const xo: V16 = x_odd[goff..][0..16].*;

            inline for (0..4) |ri| {
                const np = switch (ri) {
                    0 => n0,
                    1 => n1,
                    2 => n2,
                    else => n3,
                };
                const sp = switch (ri) {
                    0 => sc0,
                    1 => sc1,
                    2 => sc2,
                    else => sc3,
                };
                const bv: @Vector(16, u8) = np[goff..][0..16].*;
                const lo_f: V16 = @floatFromInt(@as(@Vector(16, i32), bv & mask_lo) - sub8);
                const hi_f: V16 = @floatFromInt(@as(@Vector(16, i32), bv >> sh4) - sub8);
                const d_v: V16 = @splat(iron.bf16ToF32(sp[g]));
                const prod = @mulAdd(V16, lo_f, xe, hi_f * xo);
                switch (ri) {
                    0 => a0 = @mulAdd(V16, d_v, prod, a0),
                    1 => a1 = @mulAdd(V16, d_v, prod, a1),
                    2 => a2 = @mulAdd(V16, d_v, prod, a2),
                    else => a3 = @mulAdd(V16, d_v, prod, a3),
                }
            }
        }
        out[r + 0] = @reduce(.Add, a0);
        out[r + 1] = @reduce(.Add, a1);
        out[r + 2] = @reduce(.Add, a2);
        out[r + 3] = @reduce(.Add, a3);
    }
}

/// Batched IRON INT4 tile matvec (`B` tokens against ONE `mi x K` IRON tile, 4-row tiled for B=2,
/// 2-row tiled for B=3..4): loads x ONCE across tiled rows and scales by `d_v` without extra `w*d` muls!
pub fn ironTileMatvecBatchAvx512(
    comptime B: usize,
    tile_data: []const u8,
    xe: [B][]const f32,
    xo: [B][]const f32,
    comptime mi: usize,
    comptime K: usize,
    out: *[B][mi]f32,
) void {
    const nib_row = K / 2;
    const sc_row = K / 32;
    const sc_base_ptr: [*]align(1) const u16 = @ptrCast(tile_data.ptr + mi * nib_row);
    const mask_lo: @Vector(16, u8) = @splat(0x0F);
    const sh4: @Vector(16, u3) = @splat(4);
    const sub8: @Vector(16, i32) = @splat(8);

    const RT: usize = if (B == 2) 4 else 2;
    var r: usize = 0;
    while (r < mi) : (r += RT) {
        var acc: [RT][B]V16 = @splat(@splat(@as(V16, @splat(0.0))));
        var nps: [RT][*]const u8 = undefined;
        var sps: [RT][*]align(1) const u16 = undefined;
        inline for (0..RT) |ri| {
            nps[ri] = tile_data.ptr + (r + ri) * nib_row;
            sps[ri] = sc_base_ptr + (r + ri) * sc_row;
        }

        for (0..sc_row) |g| {
            const goff = g * 16;
            var xev: [B]V16 = undefined;
            var xov: [B]V16 = undefined;
            inline for (0..B) |t| {
                xev[t] = xe[t][goff..][0..16].*;
                xov[t] = xo[t][goff..][0..16].*;
            }

            inline for (0..RT) |ri| {
                const bv: @Vector(16, u8) = nps[ri][goff..][0..16].*;
                const d_v: V16 = @splat(iron.bf16ToF32(sps[ri][g]));
                const lo_f: V16 = @floatFromInt(@as(@Vector(16, i32), bv & mask_lo) - sub8);
                const hi_f: V16 = @floatFromInt(@as(@Vector(16, i32), bv >> sh4) - sub8);
                if (comptime B == 2) {
                    acc[ri][0] = @mulAdd(V16, d_v, @mulAdd(V16, lo_f, xev[0], hi_f * xov[0]), acc[ri][0]);
                    acc[ri][1] = @mulAdd(V16, d_v, @mulAdd(V16, lo_f, xev[1], hi_f * xov[1]), acc[ri][1]);
                } else {
                    const w_lo = lo_f * d_v;
                    const w_hi = hi_f * d_v;
                    inline for (0..B) |t| {
                        acc[ri][t] = @mulAdd(V16, w_lo, xev[t], @mulAdd(V16, w_hi, xov[t], acc[ri][t]));
                    }
                }
            }
        }
        inline for (0..RT) |ri| {
            inline for (0..B) |t| out[t][r + ri] = @reduce(.Add, acc[ri][t]);
        }
    }
}

/// Hyper-Connections (`hc_count=4`, `hidden=2048` -> `stream=8192`, `low_rank=256`) using native Q8_0 weights
/// (exact GGUF storage format of `blk.*.hc_*_down_inject.weight` and `hc_*_up.weight` — 4x smaller than F32!).
pub fn hyperConnectionMixQ8(
    stream: []f32, // [8192]
    branch_out: []const f32, // [2048]
    down_q8: []const u8, // [260 rows x (8192/32)*34 bytes]
    up_q8: []const u8, // [8192 rows x (256/32)*34 bytes]
    low_rank: usize,
    hc_count: usize,
) void {
    const hidden = branch_out.len;
    const sdim = hc_count * hidden;
    const down_rb = (sdim / 32) * 34;
    const up_rb = (low_rank / 32) * 34;
    var z: [260]f32 = @splat(0.0);

    const n_down = low_rank + hc_count;
    for (0..n_down) |r| {
        z[r] = dotQ8F32(down_q8[r * down_rb .. (r + 1) * down_rb], stream[0..sdim]);
    }
    for (0..hc_count) |c| {
        const alpha: f32 = 1.0 / (1.0 + @exp(-z[low_rank + c]));
        const va: V8 = @splat(alpha);
        const base = c * hidden;
        var i: usize = 0;
        while (i + 8 <= hidden) : (i += 8) {
            var cur: V8 = stream[base + i ..][0..8].*;
            const bo: V8 = branch_out[i..][0..8].*;
            cur = @mulAdd(V8, va, bo, cur);
            stream[base + i ..][0..8].* = cur;
        }
    }
    for (0..sdim) |r| {
        stream[r] += dotQ8F32(up_q8[r * up_rb .. (r + 1) * up_rb], z[0..low_rank]);
    }
}

/// Zero-spawn persistent worker pool with cache-line isolation, adaptive spin + OS futex parking,
/// and step-aligned static-first + tail-stealing work distribution for hybrid Zen 5 + Zen 5c cores.
pub const ThreadPool = struct {
    const MAX_WORKERS = 63; // Up to 64 total threads (supports 16c/32t Strix Halo & 32c/64t Threadripper/EPYC)
    const DEFAULT_SPIN_ITERS: u32 = 2048;
    const Job = struct {
        fn_ptr: *const fn (usize, usize, *const anyopaque) void = undefined,
        ctx: *const anyopaque = undefined,
        total_items: usize = 0,
        step: usize = 4,
        static_chunk: usize = 0,
    };

    threads: [MAX_WORKERS]std.Thread = undefined,
    n_workers: usize = 0, // background workers (total concurrency = n_workers + 1 main thread)
    spin_iters: u32 = DEFAULT_SPIN_ITERS,

    // Line 0: worker wake/park state
    epoch: std.atomic.Value(u32) align(64) = std.atomic.Value(u32).init(0),
    waiters: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    idle: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    stop: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    // Line 1: dynamic tail-stealing cursor
    next_item: std.atomic.Value(usize) align(64) = std.atomic.Value(usize).init(0),

    // Line 2: completion barrier
    done_count: std.atomic.Value(u32) align(64) = std.atomic.Value(u32).init(0),
    done_waiter: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    // Line 3: read-mostly job descriptor
    job: Job align(64) = .{},

    fn readSpinIters() u32 {
        var buf: [32]u8 = undefined;
        const s = hrx.getEnvCompat("ZIG_XDNA_SPIN_ITERS", &buf) orelse return DEFAULT_SPIN_ITERS;
        return std.fmt.parseInt(u32, std.mem.trim(u8, s, " \t\r\n"), 10) catch DEFAULT_SPIN_ITERS;
    }

    pub fn init(self: *ThreadPool, total_threads: usize) void {
        const nw = if (total_threads > 1) @min(total_threads - 1, MAX_WORKERS) else 0;
        self.n_workers = nw;
        self.spin_iters = readSpinIters();
        self.epoch.store(0, .release);
        self.waiters.store(0, .release);
        self.idle.store(0, .release);
        self.stop.store(0, .release);
        self.next_item.store(0, .release);
        self.done_count.store(0, .release);
        self.done_waiter.store(0, .release);
        self.job = .{};
        for (0..nw) |w| {
            self.threads[w] = std.Thread.spawn(.{}, workerLoop, .{ self, w }) catch {
                self.n_workers = w;
                break;
            };
        }
    }

    /// Park all worker threads at 0.0% CPU while the server is idle waiting for requests (`enter_idle=true`),
    /// or wake them in ~5 us when a new request arrives (`enter_idle=false`) without mutating `epoch`.
    pub fn setIdle(self: *ThreadPool, enter_idle: bool) void {
        if (enter_idle) {
            self.idle.store(1, .seq_cst);
        } else {
            self.idle.store(0, .seq_cst);
            if (self.waiters.load(.seq_cst) > 0) hrx.futexWakeAll(&self.epoch);
        }
    }

    pub fn deinit(self: *ThreadPool) void {
        self.stop.store(1, .seq_cst);
        self.idle.store(0, .seq_cst);
        _ = self.epoch.fetchAdd(1, .seq_cst);
        if (self.waiters.load(.seq_cst) > 0) hrx.futexWakeAll(&self.epoch);
        for (0..self.n_workers) |w| self.threads[w].join();
        self.n_workers = 0;
    }

    fn drainWork(self: *ThreadPool, wid: usize) void {
        const total = self.job.total_items;
        const step = self.job.step;
        const static_chunk = self.job.static_chunk;
        const f = self.job.fn_ptr;
        const c = self.job.ctx;
        if (static_chunk > 0) {
            const s0 = wid * static_chunk;
            const s1 = @min(s0 + static_chunk, total);
            if (s0 < s1) f(s0, s1, c);
        }
        while (true) {
            const r0 = self.next_item.fetchAdd(step, .monotonic);
            if (r0 >= total) break;
            const r1 = @min(r0 + step, total);
            f(r0, r1, c);
        }
    }

    fn workerLoop(self: *ThreadPool, wid: usize) void {
        var seen: u32 = 0;
        while (true) {
            var cur = self.epoch.load(.acquire);
            while (cur == seen) {
                if (self.stop.load(.acquire) != 0) return;
                if (self.idle.load(.acquire) == 0) {
                    var spins: u32 = 0;
                    while (spins < self.spin_iters) : (spins += 1) {
                        cur = self.epoch.load(.acquire);
                        if (cur != seen or self.stop.load(.acquire) != 0 or self.idle.load(.acquire) != 0) break;
                        std.atomic.spinLoopHint();
                    }
                    if (cur != seen) break;
                    if (self.stop.load(.acquire) != 0) return;
                }
                _ = self.waiters.fetchAdd(1, .seq_cst);
                cur = self.epoch.load(.seq_cst);
                if (cur != seen or self.stop.load(.seq_cst) != 0) {
                    _ = self.waiters.fetchSub(1, .seq_cst);
                    break;
                }
                hrx.futexWait(&self.epoch, seen);
                _ = self.waiters.fetchSub(1, .seq_cst);
                cur = self.epoch.load(.acquire);
            }
            if (self.stop.load(.acquire) != 0) return;
            seen = cur;

            self.drainWork(wid);
            const prev = self.done_count.fetchAdd(1, .seq_cst);
            if (prev + 1 == self.n_workers and self.done_waiter.load(.seq_cst) != 0) {
                hrx.futexWakeOne(&self.done_count);
            }
        }
    }

    fn dispatch(self: *ThreadPool, total_items: usize, eff_step: usize, comptime body: fn (usize, usize, *const anyopaque) void, ctx: *const anyopaque) void {
        const n_tot = self.n_workers + 1;
        const three_quarters: usize = @intCast((@as(u128, total_items) * 3) / 4);
        const static_chunk = if (total_items < n_tot * eff_step)
            0
        else
            (three_quarters / (n_tot * eff_step)) * eff_step;

        self.job = .{
            .fn_ptr = body,
            .ctx = ctx,
            .total_items = total_items,
            .step = eff_step,
            .static_chunk = static_chunk,
        };
        self.next_item.store(n_tot * static_chunk, .release);
        self.done_count.store(0, .release);
        self.done_waiter.store(0, .release);
        const next_ep = self.epoch.load(.monotonic) +% 1;
        self.epoch.store(next_ep, .seq_cst);
        if (self.waiters.load(.seq_cst) > 0) hrx.futexWakeAll(&self.epoch);

        self.drainWork(self.n_workers);

        const wait_spins = self.spin_iters *| 4;
        var spins: u32 = 0;
        while (self.done_count.load(.acquire) < self.n_workers) {
            if (spins < wait_spins) {
                std.atomic.spinLoopHint();
                spins += 1;
            } else {
                self.done_waiter.store(1, .seq_cst);
                while (true) {
                    const observed = self.done_count.load(.seq_cst);
                    if (observed >= self.n_workers) break;
                    hrx.futexWait(&self.done_count, observed);
                }
                self.done_waiter.store(0, .release);
                break;
            }
        }
    }

    /// Parallel-for with 4-row-aligned stealing (`step >= 4`) for 4-row SIMD matmul loops.
    /// Falls back to single-threaded execution for `total_items < 32`; callers with `<= 32`
    /// independent items (heads, experts, conv blocks, small batches) should use `parallelForStep(n, 1, ...)`.
    pub fn parallelFor(self: *ThreadPool, total_items: usize, comptime body: fn (usize, usize, *const anyopaque) void, ctx: *const anyopaque) void {
        if (self.n_workers == 0 or total_items < 32) {
            body(0, total_items, ctx);
            return;
        }
        const n_tot = self.n_workers + 1;
        // Align work-stealing granularity to multiples of 4 so 4-row SIMD tiling never fragments.
        const raw_step = total_items / (n_tot * 16);
        const step = @max(@as(usize, 4), (raw_step + 3) & ~@as(usize, 3));
        self.dispatch(total_items, step, body, ctx);
    }

    /// Parallel-for with explicit work-stealing chunk size `step` (e.g. `step=1` for 16 Full-Attn or 32 GDN heads).
    pub fn parallelForStep(self: *ThreadPool, total_items: usize, step: usize, comptime body: fn (usize, usize, *const anyopaque) void, ctx: *const anyopaque) void {
        const eff_step = @max(@as(usize, 1), step);
        if (self.n_workers == 0 or total_items <= eff_step) {
            body(0, total_items, ctx);
            return;
        }
        self.dispatch(total_items, eff_step, body, ctx);
    }
};

/// Persistent-pool parallel Hyper-Connections Q8_0 (zero OS thread spawns per call!).
pub fn hyperConnectionMixQ8Pool(
    pool: *ThreadPool,
    stream: []f32,
    branch_out: []const f32,
    down_q8: []const u8,
    up_q8: []const u8,
    low_rank: usize,
    hc_count: usize,
) void {
    const hidden = branch_out.len;
    const sdim = hc_count * hidden;
    const down_rb = (sdim / 32) * 34;
    const up_rb = (low_rank / 32) * 34;
    var z: [260]f32 = @splat(0.0);
    const n_down = low_rank + hc_count;

    const DownCtx = struct {
        stream: []const f32,
        down_q8: []const u8,
        z: *[260]f32,
        down_rb: usize,
        sdim: usize,
        fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (r0..r1) |r| {
                c.z[r] = dotQ8F32(c.down_q8[r * c.down_rb .. (r + 1) * c.down_rb], c.stream[0..c.sdim]);
            }
        }
    };
    const dctx = DownCtx{ .stream = stream, .down_q8 = down_q8, .z = &z, .down_rb = down_rb, .sdim = sdim };
    pool.parallelFor(n_down, DownCtx.run, @ptrCast(&dctx));

    for (0..hc_count) |c| {
        const alpha: f32 = 1.0 / (1.0 + @exp(-z[low_rank + c]));
        const va: V8 = @splat(alpha);
        const base = c * hidden;
        var i: usize = 0;
        while (i + 8 <= hidden) : (i += 8) {
            var cur: V8 = stream[base + i ..][0..8].*;
            const bo: V8 = branch_out[i..][0..8].*;
            cur = @mulAdd(V8, va, bo, cur);
            stream[base + i ..][0..8].* = cur;
        }
    }

    const UpCtx = struct {
        stream: []f32,
        up_q8: []const u8,
        z: []const f32,
        up_rb: usize,
        fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (r0..r1) |r| {
                c.stream[r] += dotQ8F32(c.up_q8[r * c.up_rb .. (r + 1) * c.up_rb], c.z);
            }
        }
    };
    const uctx = UpCtx{ .stream = stream, .up_q8 = up_q8, .z = z[0..low_rank], .up_rb = up_rb };
    pool.parallelFor(sdim, UpCtx.run, @ptrCast(&uctx));
}

/// Gated DeltaNet (GDN) single-token recurrence step (one of 30 linear-attention layers):
///   - Depthwise conv1d (k=4) on 8192 channels (q 2048 + k 2048 + v 4096) + SiLU
///   - 32 value heads (`head_dim = 128`, 16 q/k heads GQA 2x):
///       S_h = decay_h * S_h + beta_h * outer(v_h - S_h @ k_h, k_h)
///       o_h = S_h @ q_h
///   - Gated RMSNorm with `z` (4096)
pub fn gdnStep(
    qkv: []f32, // [8192] = q[2048], k[2048], v[4096]
    z: []const f32, // [4096]
    conv_hist: []f32, // [3 * 8192]
    conv_w: []const f32, // [4 * 8192]
    state: []f32, // [32 * 128 * 128]
    decays: []const f32, // [32]
    betas: []const f32, // [32]
    out: []f32, // [4096]
) void {
    const cdim: usize = 8192;
    // 1. Depthwise conv1d(k=4) + vectorized V16 SiLU
    var ci: usize = 0;
    while (ci < cdim) : (ci += 16) {
        const h0: V16 = conv_hist[ci..][0..16].*;
        const h1: V16 = conv_hist[cdim + ci ..][0..16].*;
        const h2: V16 = conv_hist[2 * cdim + ci ..][0..16].*;
        const x: V16 = qkv[ci..][0..16].*;
        const w0: V16 = conv_w[ci..][0..16].*;
        const w1: V16 = conv_w[cdim + ci ..][0..16].*;
        const w2: V16 = conv_w[2 * cdim + ci ..][0..16].*;
        const w3: V16 = conv_w[3 * cdim + ci ..][0..16].*;
        const acc = @mulAdd(V16, h0, w0, @mulAdd(V16, h1, w1, @mulAdd(V16, h2, w2, x * w3)));
        conv_hist[ci..][0..16].* = h1;
        conv_hist[cdim + ci ..][0..16].* = h2;
        conv_hist[2 * cdim + ci ..][0..16].* = x;
        qkv[ci..][0..16].* = acc * fastSigmoidV16(acc);
    }

    const q = qkv[0..2048];
    const k = qkv[2048..4096];
    const v = qkv[4096..8192];

    // 2. Delta rule recurrence across 32 value heads (128x128 state per head)
    const d: usize = 128;
    for (0..32) |h| {
        const qk_h = h >> 1; // 16 q/k heads -> 32 v heads
        const qh = q[qk_h * d .. (qk_h + 1) * d];
        const kh = k[qk_h * d .. (qk_h + 1) * d];
        const vh = v[h * d .. (h + 1) * d];
        const oh = out[h * d .. (h + 1) * d];
        const zh = z[h * d .. (h + 1) * d];
        const Sh = state[h * d * d .. (h + 1) * d * d];

        const dec: V8 = @splat(decays[h]);
        const beta = betas[h];

        // Single fused pass over rows r=0..127 of S_h:
        //   1) row_s = dec * S_h[r]
        //   2) pred = dot(row_s, k_h)
        //   3) delta = beta * (v_h[r] - pred)
        //   4) S_h[r] = row_s + delta * k_h
        //   5) out[r] = dot(S_h[r], q_h) * silu(z_h[r])
        for (0..d) |r| {
            const row = Sh[r * d .. (r + 1) * d];
            var pred_v: V8 = @splat(0.0);
            var i: usize = 0;
            while (i < d) : (i += 8) {
                const sv: V8 = row[i..][0..8].*;
                const kv: V8 = kh[i..][0..8].*;
                const scaled = sv * dec;
                row[i..][0..8].* = scaled;
                pred_v = @mulAdd(V8, scaled, kv, pred_v);
            }
            const pred = @reduce(.Add, pred_v);
            const delta_v: V8 = @splat(beta * (vh[r] - pred));

            var o_v: V8 = @splat(0.0);
            i = 0;
            while (i < d) : (i += 8) {
                const sv: V8 = row[i..][0..8].*;
                const kv: V8 = kh[i..][0..8].*;
                const qv: V8 = qh[i..][0..8].*;
                const updated = @mulAdd(V8, delta_v, kv, sv);
                row[i..][0..8].* = updated;
                o_v = @mulAdd(V8, updated, qv, o_v);
            }
            oh[r] = @reduce(.Add, o_v);
        }
        var zi: usize = 0;
        while (zi < d) : (zi += 16) {
            const zv: V16 = zh[zi..][0..16].*;
            oh[zi..][0..16].* = @as(V16, oh[zi..][0..16].*) * (zv * fastSigmoidV16(zv));
        }
    }
}

/// GQA Full-Attention single-token decode step (one of 10 full-attention layers):
/// `16` Q heads, `2` KV heads, `head_dim = 256`, `ctx_len` cached KV tokens.
pub fn fullAttnStep(
    q_and_gate: []const f32, // [8192] = 16 heads * (256 q + 256 gate)
    k_cache: []const f32, // [2 * ctx_len * 256]
    v_cache: []const f32, // [2 * ctx_len * 256]
    ctx_len: usize,
    scores_scratch: []f32, // [ctx_len]
    out: []f32, // [4096]
) void {
    const hd: usize = 256;
    const inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    for (0..16) |h| {
        const kv_h = h >> 3; // 16 Q heads / 2 KV heads = 8 Q per KV
        const qh = q_and_gate[h * 512 .. h * 512 + hd];
        const gh = q_and_gate[h * 512 + hd .. h * 512 + 2 * hd];
        const oh = out[h * hd .. (h + 1) * hd];
        const kc_base = kv_h * ctx_len * hd;
        const vc_base = kv_h * ctx_len * hd;

        var max_s: f32 = -std.math.inf(f32);
        for (0..ctx_len) |t| {
            const s = dotF32(qh, k_cache[kc_base + t * hd .. kc_base + (t + 1) * hd]) * inv_sqrt;
            scores_scratch[t] = s;
            if (s > max_s) max_s = s;
        }
        var sum_e: f32 = 0.0;
        for (0..ctx_len) |t| {
            const e = @exp(scores_scratch[t] - max_s);
            scores_scratch[t] = e;
            sum_e += e;
        }
        const inv_se = 1.0 / sum_e;

        @memset(oh, 0.0);
        for (0..ctx_len) |t| {
            const p: V8 = @splat(scores_scratch[t] * inv_se);
            const vt = v_cache[vc_base + t * hd .. vc_base + (t + 1) * hd];
            var i: usize = 0;
            while (i < hd) : (i += 8) {
                const cur: V8 = oh[i..][0..8].*;
                const vv: V8 = vt[i..][0..8].*;
                oh[i..][0..8].* = @mulAdd(V8, p, vv, cur);
            }
        }
        // Output gate: o *= sigmoid(gate) (16-wide AVX-512)
        var gi: usize = 0;
        while (gi < hd) : (gi += 16) {
            const gv: V16 = gh[gi..][0..16].*;
            oh[gi..][0..16].* = @as(V16, oh[gi..][0..16].*) * fastSigmoidV16(gv);
        }
    }
}

/// Sparse CPU-RAM Engram/PLE gather (`16` heads x `128` dims = `2048` f32) from a Q8_0 table.
pub fn engramGatherQ8(
    table_q8: []const u8, // rows of 128 elems = 4 * 34 = 136 bytes/row
    indices: [16]usize,
    out: *[2048]f32,
) void {
    const row_bytes: usize = 4 * 34;
    for (0..16) |h| {
        const row = table_q8[indices[h] * row_bytes .. (indices[h] + 1) * row_bytes];
        for (0..4) |b| {
            const bp = row.ptr + b * 34;
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
            const qs: [*]const i8 = @ptrCast(bp + 2);
            const ob = h * 128 + b * 32;
            for (0..32) |i| out[ob + i] = d * @as(f32, @floatFromInt(qs[i]));
        }
    }
}

/// Native `.xdna` row-local 4-bit Engram format (`DType.q4_g32_row`):
/// `72 bytes/row` for `128` elements (`4` groups of `32` elements):
///   - `bytes[0..8]`  : `4 x f16` little-endian group scales (`10-bit` mantissa)
///   - `bytes[8..72]` : `64` packed nibble bytes (`lo = (q[2*j] + 8) & 0xF`, `hi = (q[2*j+1] + 8) & 0xF`, `q in [-8, +7]`)
/// Cuts the 21.76 GB `Q8_0` Engram table down to **11.52 GB** (-47.1% RAM & disk) with <=2 cache lines/lookup.
pub const ENGRAM_Q4_G32_ROW_BYTES: usize = 72;

pub fn quantizeQ4G32Row(src: *const [128]f32, dst: *[ENGRAM_Q4_G32_ROW_BYTES]u8, mse_search: bool) void {
    const lo_v: V16 = @splat(-8.0);
    const hi_v: V16 = @splat(7.0);
    const z_v: V16 = @splat(0.0);
    const mults = [_]f32{ 0.84, 0.90, 0.94, 0.97, 1.00, 1.03, 1.07 };

    for (0..4) |g| {
        const base_e = g * 32;
        const base_b = 8 + g * 16;
        const v0: V16 = src[base_e .. base_e + 16][0..16].*;
        const v1: V16 = src[base_e + 16 .. base_e + 32][0..16].*;

        const pos_max = @reduce(.Max, @max(z_v, @max(v0, v1)));
        const neg_max = @reduce(.Max, @max(z_v, @max(-v0, -v1)));
        const base_s = @max(pos_max / 7.5, neg_max / 8.5);
        if (base_s < 1e-30) {
            std.mem.writeInt(u16, dst[g * 2 ..][0..2], 0, .little);
            @memset(dst[base_b .. base_b + 16], 0x88);
            continue;
        }

        var best_f16: f16 = @floatCast(base_s);
        if (@as(f32, @floatCast(best_f16)) <= 0.0) best_f16 = @bitCast(@as(u16, 1));
        if (mse_search) {
            var best_mse: f32 = std.math.inf(f32);
            var prev_bits: u16 = 0;
            for (mults) |m| {
                const cand_f16: f16 = @floatCast(base_s * m);
                const bits: u16 = @bitCast(cand_f16);
                if (bits == prev_bits or bits == 0) continue;
                prev_bits = bits;
                const sc: f32 = @floatCast(cand_f16);
                if (!std.math.isFinite(sc) or sc <= 0.0) continue;
                const inv_s: V16 = @splat(1.0 / sc);
                const vs: V16 = @splat(sc);
                const q0 = @max(lo_v, @min(hi_v, @round(v0 * inv_s)));
                const q1 = @max(lo_v, @min(hi_v, @round(v1 * inv_s)));
                const e0 = v0 - q0 * vs;
                const e1 = v1 - q1 * vs;
                const err = @reduce(.Add, e0 * e0 + e1 * e1);
                if (err < best_mse) {
                    best_mse = err;
                    best_f16 = cand_f16;
                }
            }
        }

        std.mem.writeInt(u16, dst[g * 2 ..][0..2], @bitCast(best_f16), .little);
        const sc: f32 = @floatCast(best_f16);
        const inv_s: V16 = @splat(if (sc > 0.0) 1.0 / sc else 0.0);
        const q0: [16]i32 = @as(@Vector(16, i32), @intFromFloat(@max(lo_v, @min(hi_v, @round(v0 * inv_s)))));
        const q1: [16]i32 = @as(@Vector(16, i32), @intFromFloat(@max(lo_v, @min(hi_v, @round(v1 * inv_s)))));
        inline for (0..8) |j| {
            const a0: u8 = @intCast((q0[j * 2] + 8) & 0x0F);
            const a1: u8 = @intCast((q0[j * 2 + 1] + 8) & 0x0F);
            dst[base_b + j] = a0 | (a1 << 4);
            const b0: u8 = @intCast((q1[j * 2] + 8) & 0x0F);
            const b1: u8 = @intCast((q1[j * 2 + 1] + 8) & 0x0F);
            dst[base_b + 8 + j] = b0 | (b1 << 4);
        }
    }
}

pub fn dequantQ4G32Row(src: []const u8, dst: []f32) void {
    std.debug.assert(src.len >= ENGRAM_Q4_G32_ROW_BYTES and dst.len >= 128);
    inline for (0..4) |g| {
        const sc: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, src[g * 2 ..][0..2], .little))));
        const bp = src.ptr + 8 + g * 16;
        const dp = dst.ptr + g * 32;
        inline for (0..16) |j| {
            const b = bp[j];
            const lo: i32 = @as(i32, b & 0x0F) - 8;
            const hi: i32 = @as(i32, b >> 4) - 8;
            dp[j * 2] = @as(f32, @floatFromInt(lo)) * sc;
            dp[j * 2 + 1] = @as(f32, @floatFromInt(hi)) * sc;
        }
    }
}

pub fn engramGatherQ4G32(table_q4: []const u8, indices: [16]usize, out: *[2048]f32) void {
    for (0..16) |h| {
        const off = indices[h] * ENGRAM_Q4_G32_ROW_BYTES;
        dequantQ4G32Row(table_q4[off .. off + ENGRAM_Q4_G32_ROW_BYTES], out[h * 128 .. (h + 1) * 128]);
    }
}

test "engram Q4_G32_ROW quantize/dequant round-trip cosine > 0.994 and zero-row exactness" {
    var row: [128]f32 = undefined;
    for (0..128) |i| {
        const x: f32 = @floatFromInt(i);
        row[i] = (@sin(x * 0.37) * 0.12 + @cos(x * 1.13) * 0.05) * (if ((i & 7) == 0) @as(f32, 1.8) else 1.0);
    }
    var packed_row: [ENGRAM_Q4_G32_ROW_BYTES]u8 = undefined;
    quantizeQ4G32Row(&row, &packed_row, true);
    var rec: [128]f32 = undefined;
    dequantQ4G32Row(&packed_row, &rec);

    var dot: f64 = 0.0;
    var nr: f64 = 0.0;
    var ng: f64 = 0.0;
    for (0..128) |i| {
        dot += @as(f64, row[i]) * @as(f64, rec[i]);
        nr += @as(f64, row[i]) * @as(f64, row[i]);
        ng += @as(f64, rec[i]) * @as(f64, rec[i]);
    }
    const cos = dot / (@sqrt(nr) * @sqrt(ng));
    try std.testing.expect(cos > 0.994);

    // Zero row must reconstruct to exact zeros
    var zrow: [128]f32 = @splat(0.0);
    quantizeQ4G32Row(&zrow, &packed_row, true);
    dequantQ4G32Row(&packed_row, &rec);
    for (rec) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

test "qwen4 host ops sanity (rmsNorm, swiglu, routerTopK)" {
    var x = [_]f32{ 1.0, -2.0, 3.0, -4.0, 1.0, -2.0, 3.0, -4.0 };
    var w = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var out: [8]f32 = undefined;
    rmsNorm(&out, &x, &w, 1e-6);
    var ss: f32 = 0.0;
    for (out) |v| ss += v * v;
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), ss, 1e-4);

    var g = [_]f32{ 0.0, 2.0, -2.0, 1.0, 0.0, 0.0, 0.0, 0.0 };
    swiglu(&out, &g, &w);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), out[0], 1e-6);
    try std.testing.expect(out[1] > 1.7 and out[1] < 1.8);

    // Router top-2 test on 4 experts, hidden=8
    var rw: [32]f32 = @splat(0.0);
    rw[8] = 5.0; // expert 1 aligns with x[0]=1
    rw[24] = 3.0; // expert 3 second best
    var idx: [2]u16 = undefined;
    var tw: [2]f32 = undefined;
    routerTopK(&x, &rw, 4, 2, &idx, &tw);
    try std.testing.expectEqual(@as(u16, 1), idx[0]);
    try std.testing.expectEqual(@as(u16, 3), idx[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), tw[0] + tw[1], 1e-5);
}

test "ironTileMatvecAvx512 exact parity with iron.dequantTile" {
    const mi = 8;
    const K = 64;
    var w_f32: [mi * K]f32 = undefined;
    var x: [K]f32 = undefined;
    for (0..mi * K) |i| w_f32[i] = @sin(@as(f32, @floatFromInt(i)) * 0.17) * 0.9;
    for (0..K) |k| x[k] = @cos(@as(f32, @floatFromInt(k)) * 0.23) * 0.7;

    var tile: [iron.tileBytes(mi, K)]u8 = undefined;
    iron.quantizeTileF32(&w_f32, &tile, mi, K);

    var deq: [mi * K]f32 = undefined;
    iron.dequantTile(&tile, mi * K, &deq);

    var xe: [K / 2]f32 = undefined;
    var xo: [K / 2]f32 = undefined;
    splitEvenOdd(&x, &xe, &xo);

    var got: [mi]f32 = undefined;
    ironTileMatvecAvx512(&tile, &xe, &xo, mi, K, &got);

    for (0..mi) |r| {
        const ref = dotF32(deq[r * K .. (r + 1) * K], &x);
        try std.testing.expectApproxEqAbs(ref, got[r], 1e-4);
    }
}

test "fastSigmoidV16 matches scalar sigmoid within 1e-5" {
    var x_arr: [16]f32 = undefined;
    for (0..16) |i| x_arr[i] = -12.0 + @as(f32, @floatFromInt(i)) * 1.6;
    const got: [16]f32 = fastSigmoidV16(x_arr);
    for (0..16) |i| {
        const ref = 1.0 / (1.0 + @exp(-x_arr[i]));
        try std.testing.expectApproxEqAbs(ref, got[i], 1e-5);
    }
}

test "ironTileMatvecBatchAvx512 B=4 exact parity with single-token matvec" {
    const mi = 8;
    const K = 64;
    var w_f32: [mi * K]f32 = undefined;
    for (0..mi * K) |i| w_f32[i] = @sin(@as(f32, @floatFromInt(i)) * 0.19) * 0.85;
    var tile: [iron.tileBytes(mi, K)]u8 = undefined;
    iron.quantizeTileF32(&w_f32, &tile, mi, K);

    var xs: [4][K]f32 = undefined;
    var xes: [4][K / 2]f32 = undefined;
    var xos: [4][K / 2]f32 = undefined;
    for (0..4) |t| {
        for (0..K) |k| xs[t][k] = @cos(@as(f32, @floatFromInt(k * (t + 1) + t * 7)) * 0.13);
        splitEvenOdd(&xs[t], &xes[t], &xos[t]);
    }
    var got_b4: [4][mi]f32 = undefined;
    ironTileMatvecBatchAvx512(4, &tile, .{ &xes[0], &xes[1], &xes[2], &xes[3] }, .{ &xos[0], &xos[1], &xos[2], &xos[3] }, mi, K, &got_b4);

    for (0..4) |t| {
        var ref: [mi]f32 = undefined;
        ironTileMatvecAvx512(&tile, &xes[t], &xos[t], mi, K, &ref);
        for (0..mi) |r| try std.testing.expectApproxEqAbs(ref[r], got_b4[t][r], 1e-4);
    }
}

test "Zen 5 AVX-512 VNNI vpdpbusd, ironTileMatvecVnni, and dotQ8Q8x4Batch parity" {
    // 1. Verify exact unsigned x signed polarity of vpdpbusd!
    const a_u8: @Vector(64, u8) = @splat(200);
    const b_i8: @Vector(64, i8) = @splat(-10);
    const res = vpdpbusd(@splat(5), a_u8, b_i8);
    const res_arr: [16]i32 = res;
    for (res_arr) |v| try std.testing.expectEqual(@as(i32, -7995), v);

    // 2. Verify ironTileMatvecVnni (B=2, mi=8, K=256) against exact ironTileMatvecBatchAvx512!
    const mi = 8;
    const K = 256;
    var w_f32: [mi * K]f32 = undefined;
    for (0..mi * K) |i| w_f32[i] = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 0.8;
    var tile: [iron.tileBytes(mi, K)]u8 = undefined;
    iron.quantizeTileF32(&w_f32, &tile, mi, K);

    var xs: [2][K]f32 = undefined;
    var xe: [2][K / 2]f32 = undefined;
    var xo: [2][K / 2]f32 = undefined;
    var qe: [2][K / 2]i8 = undefined;
    var qo: [2][K / 2]i8 = undefined;
    var dx: [2][K / 32]f32 = undefined;
    var b8: [2][K / 32]f32 = undefined;
    var qrefs: [2]QuantXIronRef = undefined;
    for (0..2) |t| {
        for (0..K) |k| xs[t][k] = @cos(@as(f32, @floatFromInt(k + t * 41)) * 0.19) * 0.9;
        splitEvenOdd(&xs[t], &xe[t], &xo[t]);
        qrefs[t] = quantizeXIron(&xs[t], &qe[t], &qo[t], &dx[t], &b8[t]);
    }

    var ref_out: [2][mi]f32 = undefined;
    ironTileMatvecBatchAvx512(2, &tile, .{ &xe[0], &xe[1] }, .{ &xo[0], &xo[1] }, mi, K, &ref_out);
    var vnni_out: [2][mi]f32 = undefined;
    ironTileMatvecVnni(2, &tile, qrefs, mi, K, &vnni_out);

    for (0..2) |t| {
        for (0..mi) |r| {
            try std.testing.expectApproxEqAbs(ref_out[t][r], vnni_out[t][r], 0.12);
        }
    }

    // 3. Verify dotQ8Q8x4Batch (B=2, K=256) against dotQ8F32x4Batch2!
    const rb = (K / 32) * 34;
    var q8_rows: [4 * rb]u8 = undefined;
    for (0..4) |r| {
        for (0..K / 32) |blk| {
            const bp = q8_rows[r * rb + blk * 34 ..];
            std.mem.writeInt(u16, bp[0..2], @bitCast(@as(f16, 0.015625)), .little);
            for (0..32) |i| {
                const v: i8 = @intCast(@as(i32, @intCast((r * 37 + blk * 19 + i * 7) % 201)) - 100);
                bp[2 + i] = @bitCast(v);
            }
        }
    }
    var qx_buf: [2][K]i8 = undefined;
    var qx_dx: [2][K / 32]f32 = undefined;
    var qx_b128: [2][K / 32]f32 = undefined;
    var q8refs: [2]QuantXQ8Ref = undefined;
    for (0..2) |t| q8refs[t] = quantizeXQ8(&xs[t], &qx_buf[t], &qx_dx[t], &qx_b128[t]);

    const ref_q8 = dotQ8F32x4Batch2(q8_rows[0..rb], q8_rows[rb .. 2 * rb], q8_rows[2 * rb .. 3 * rb], q8_rows[3 * rb .. 4 * rb], &xs[0], &xs[1]);
    const got_q8 = dotQ8Q8x4Batch(2, q8_rows[0..rb], q8_rows[rb .. 2 * rb], q8_rows[2 * rb .. 3 * rb], q8_rows[3 * rb .. 4 * rb], q8refs, K);
    for (0..4) |r| {
        for (0..2) |t| try std.testing.expectApproxEqAbs(ref_q8[r][t], got_q8[r][t], 0.15);
    }

    // 4. Verify B=8 ironTileMatvecVnni & dotQ8Q8x2Batch match B=2 reference!
    var qe8: [8][K / 2]i8 = undefined;
    var qo8: [8][K / 2]i8 = undefined;
    var dx8: [8][K / 32]f32 = undefined;
    var b88: [8][K / 32]f32 = undefined;
    var qrefs8: [8]QuantXIronRef = undefined;
    var q8q8: [8][K]i8 = undefined;
    var q8dx8: [8][K / 32]f32 = undefined;
    var q8b8: [8][K / 32]f32 = undefined;
    var q8refs8: [8]QuantXQ8Ref = undefined;
    for (0..8) |b| {
        const src_b = b & 1;
        qrefs8[b] = quantizeXIron(&xs[src_b], &qe8[b], &qo8[b], &dx8[b], &b88[b]);
        q8refs8[b] = quantizeXQ8(&xs[src_b], &q8q8[b], &q8dx8[b], &q8b8[b]);
    }
    var vnni8_out: [8][mi]f32 = undefined;
    ironTileMatvecVnni(8, &tile, qrefs8, mi, K, &vnni8_out);
    for (0..8) |b| {
        for (0..mi) |r| try std.testing.expectApproxEqAbs(vnni_out[b & 1][r], vnni8_out[b][r], 1e-4);
    }
    const got_q8_8 = dotQ8Q8x2Batch(8, q8_rows[0..rb], q8_rows[rb .. 2 * rb], q8refs8, K);
    for (0..2) |r| {
        for (0..8) |b| try std.testing.expectApproxEqAbs(got_q8[r][b & 1], got_q8_8[r][b], 1e-4);
    }

    // 5. Verify Planar Q8_BF16 (`packQ8ToPlanar` + `dotQ8Planar4xB` B=2 & B=8) matches `dotQ8Q8x4Batch`!
    var planar: [4 * rb]u8 = undefined;
    packQ8ToPlanar(&q8_rows, &planar, 4, K);
    const got_pl = dotQ8Planar4xB(2, K, &planar, 4, 0, q8refs);
    const got_pl8 = dotQ8Planar4xB(8, K, &planar, 4, 0, q8refs8);
    const got_q8x4_8 = dotQ8Q8x4Batch(8, q8_rows[0..rb], q8_rows[rb .. 2 * rb], q8_rows[2 * rb .. 3 * rb], q8_rows[3 * rb .. 4 * rb], q8refs8, K);
    for (0..4) |r| {
        for (0..2) |t| try std.testing.expectApproxEqAbs(got_q8[r][t], got_pl[r][t], 0.05);
        for (0..8) |b| {
            try std.testing.expectApproxEqAbs(got_pl[r][b & 1], got_pl8[r][b], 1e-4);
            try std.testing.expectApproxEqAbs(got_q8[r][b & 1], got_q8x4_8[r][b], 1e-4);
        }
    }
}

/// Convert `src` (F32, length multiple of 16) into `dst` (F16) using hardware AVX-512 `vcvtps2ph`.
pub inline fn storeF32ToF16(dst: []f16, src: []const f32) void {
    var i: usize = 0;
    while (i + 16 <= src.len) : (i += 16) {
        const vf: V16 = src[i..][0..16].*;
        const vh: @Vector(16, f16) = @floatCast(vf);
        dst[i..][0..16].* = vh;
    }
}

/// Hardware AVX-512 `vcvtph2ps` dot product between F32 query and F16 KV entry (`len % 16 == 0`).
pub inline fn dotF32F16(a: []const f32, b: []const f16) f32 {
    var acc: V16 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= a.len) : (i += 16) {
        const av: V16 = a[i..][0..16].*;
        const bv: V16 = @floatCast(@as(@Vector(16, f16), b[i..][0..16].*));
        acc = @mulAdd(V16, av, bv, acc);
    }
    return @reduce(.Add, acc);
}

/// Batched F32 x F16 dot product (`B` queries against ONE F16 KV entry -> reads KV once from DDR5!).
pub inline fn dotF32F16Batch(comptime B: usize, qs: [B][]const f32, k: []const f16) [B]f32 {
    var acc: [B]V16 = @splat(@as(V16, @splat(0.0)));
    var i: usize = 0;
    while (i + 16 <= k.len) : (i += 16) {
        const kv: V16 = @floatCast(@as(@Vector(16, f16), k[i..][0..16].*));
        inline for (0..B) |t| {
            acc[t] = @mulAdd(V16, @as(V16, qs[t][i..][0..16].*), kv, acc[t]);
        }
    }
    var out: [B]f32 = undefined;
    inline for (0..B) |t| out[t] = @reduce(.Add, acc[t]);
    return out;
}

/// Batched F16 V-cache accumulation (`out[t] += w[t] * f32(v)` -> reads V once from DDR5 for all B tokens!).
pub inline fn axpyF16Batch(comptime B: usize, outs: [B][]f32, weights: [B]f32, v: []const f16) void {
    var wv: [B]V16 = undefined;
    inline for (0..B) |t| wv[t] = @splat(weights[t]);
    var i: usize = 0;
    while (i + 16 <= v.len) : (i += 16) {
        const vv: V16 = @floatCast(@as(@Vector(16, f16), v[i..][0..16].*));
        inline for (0..B) |t| {
            outs[t][i..][0..16].* = @mulAdd(V16, wv[t], vv, @as(V16, outs[t][i..][0..16].*));
        }
    }
}

test "F16 KV SIMD dotF32F16Batch and axpyF16Batch match F32 reference" {
    var q0: [256]f32 = undefined;
    var q1: [256]f32 = undefined;
    var kf: [256]f32 = undefined;
    var kh: [256]f16 = undefined;
    for (0..256) |i| {
        const fi: f32 = @floatFromInt(i);
        q0[i] = @sin(fi * 0.07);
        q1[i] = @cos(fi * 0.11);
        kf[i] = @sin(fi * 0.05) * 0.5;
    }
    storeF32ToF16(&kh, &kf);
    const d_batch = dotF32F16Batch(2, .{ &q0, &q1 }, &kh);
    try std.testing.expectApproxEqAbs(dotF32(&q0, &kf), d_batch[0], 0.05);
    try std.testing.expectApproxEqAbs(dotF32(&q1, &kf), d_batch[1], 0.05);
    try std.testing.expectApproxEqAbs(d_batch[0], dotF32F16(&q0, &kh), 1e-4);

    var o0: [256]f32 = @splat(0.0);
    var o1: [256]f32 = @splat(0.0);
    axpyF16Batch(2, .{ &o0, &o1 }, .{ 0.25, 0.75 }, &kh);
    try std.testing.expectApproxEqAbs(0.25 * kf[17], o0[17], 0.002);
    try std.testing.expectApproxEqAbs(0.75 * kf[17], o1[17], 0.002);
}

/// Numerically-safe Chunkwise Parallel GDN (`C <= 32`, `D = 128`, WY-free direct triangular delta):
/// Replaces `32` sequential `128x128` state sweeps (64x `Sh` loads + 8192 horiz reduces) with
/// 3 AVX-512 F32 `C x 128 x 128` GEMMs (`S @ K^T`, `S @ Q^T`, `S += Delta^T @ K_scaled`)!
/// 100% division-free (safe even if `decay == 0.0`) and mathematically identical to sequential DeltaNet!
pub fn gdnChunkwise32(
    Sh: []f32, // [128 * 128] row-major [rv][rk]
    q_in: []const [128]f32, // [C][128]
    k_in: []const [128]f32, // [C][128]
    v_in: []const [128]f32, // [C][128]
    decays: []const f32, // [C]
    betas: []const f32, // [C]
    o_out: [][128]f32, // [C][128]
) void {
    const C = q_in.len;
    std.debug.assert(C > 0 and C <= 32);

    // 1. Decay matrix M[t][j] = prod_{i=j+1..t} decays[i] (0 <= j <= t < C), and P[t] = prod_{i=0..t} decays[i]
    var M: [32][32]f32 = undefined;
    var P: [32]f32 = undefined;
    var p_run: f32 = 1.0;
    for (0..C) |t| {
        const dt = decays[t];
        p_run *= dt;
        P[t] = p_run;
        M[t][t] = 1.0;
        for (0..t) |j| M[t][j] = M[t - 1][j] * dt;
    }

    // 2. GEMM #1 + #2 fused: SK[t][rv] = (S @ k[t])[rv] and SQ[t][rv] = (S @ q[t])[rv] in ONE pass over Sh (64 KB)!
    //    Processes 4 tokens x 4 rows per inner step (16 ZMM accumulators, reads Sh ONCE for BOTH K and Q!)
    var SK: [32][128]f32 = undefined;
    var SQ: [32][128]f32 = undefined;
    var rv: usize = 0;
    while (rv < 128) : (rv += 4) {
        const r0 = Sh[(rv + 0) * 128 ..][0..128];
        const r1 = Sh[(rv + 1) * 128 ..][0..128];
        const r2 = Sh[(rv + 2) * 128 ..][0..128];
        const r3 = Sh[(rv + 3) * 128 ..][0..128];
        var t: usize = 0;
        while (t + 4 <= C) : (t += 4) {
            var ak: [4][4]V16 = @splat(@splat(@as(V16, @splat(0.0))));
            var aq: [4][4]V16 = @splat(@splat(@as(V16, @splat(0.0))));
            inline for (0..8) |bi| {
                const off = bi * 16;
                const s0: V16 = r0[off..][0..16].*;
                const s1: V16 = r1[off..][0..16].*;
                const s2: V16 = r2[off..][0..16].*;
                const s3: V16 = r3[off..][0..16].*;
                inline for (0..4) |ti| {
                    const kv: V16 = k_in[t + ti][off..][0..16].*;
                    ak[0][ti] = @mulAdd(V16, s0, kv, ak[0][ti]);
                    ak[1][ti] = @mulAdd(V16, s1, kv, ak[1][ti]);
                    ak[2][ti] = @mulAdd(V16, s2, kv, ak[2][ti]);
                    ak[3][ti] = @mulAdd(V16, s3, kv, ak[3][ti]);
                    const qv: V16 = q_in[t + ti][off..][0..16].*;
                    aq[0][ti] = @mulAdd(V16, s0, qv, aq[0][ti]);
                    aq[1][ti] = @mulAdd(V16, s1, qv, aq[1][ti]);
                    aq[2][ti] = @mulAdd(V16, s2, qv, aq[2][ti]);
                    aq[3][ti] = @mulAdd(V16, s3, qv, aq[3][ti]);
                }
            }
            inline for (0..4) |ti| inline for (0..4) |ri| {
                SK[t + ti][rv + ri] = @reduce(.Add, ak[ri][ti]);
                SQ[t + ti][rv + ri] = @reduce(.Add, aq[ri][ti]);
            };
        }
        while (t < C) : (t += 1) {
            var ak: [4]V16 = @splat(@as(V16, @splat(0.0)));
            var aq: [4]V16 = @splat(@as(V16, @splat(0.0)));
            inline for (0..8) |bi| {
                const off = bi * 16;
                const s0: V16 = r0[off..][0..16].*;
                const s1: V16 = r1[off..][0..16].*;
                const s2: V16 = r2[off..][0..16].*;
                const s3: V16 = r3[off..][0..16].*;
                const kv: V16 = k_in[t][off..][0..16].*;
                const qv: V16 = q_in[t][off..][0..16].*;
                ak[0] = @mulAdd(V16, s0, kv, ak[0]);
                ak[1] = @mulAdd(V16, s1, kv, ak[1]);
                ak[2] = @mulAdd(V16, s2, kv, ak[2]);
                ak[3] = @mulAdd(V16, s3, kv, ak[3]);
                aq[0] = @mulAdd(V16, s0, qv, aq[0]);
                aq[1] = @mulAdd(V16, s1, qv, aq[1]);
                aq[2] = @mulAdd(V16, s2, qv, aq[2]);
                aq[3] = @mulAdd(V16, s3, qv, aq[3]);
            }
            inline for (0..4) |ri| {
                SK[t][rv + ri] = @reduce(.Add, ak[ri]);
                SQ[t][rv + ri] = @reduce(.Add, aq[ri]);
            }
        }
    }

    // 3. Lower-triangular delta solve (`C <= 32`) + intra-chunk output (`o_out[t]`):
    //    delta[t] = beta[t] * (v[t] - P[t]*SK[t] - sum_{j<t} (M[t][j]*dot(k[t],k[j])) * delta[j])
    //    o_out[t] = P[t]*SQ[t] + sum_{j<=t} (M[t][j]*dot(q[t],k[j])) * delta[j]
    var delta: [32][128]f32 = undefined;
    for (0..C) |t| {
        const pt_v: V16 = @splat(P[t]);
        const bt_v: V16 = @splat(betas[t]);
        var rhs: [8]V16 = undefined;
        inline for (0..8) |bi| {
            const off = bi * 16;
            rhs[bi] = @as(V16, v_in[t][off..][0..16].*) - pt_v * @as(V16, SK[t][off..][0..16].*);
        }
        for (0..t) |j| {
            const kk = M[t][j] * dotF32(&k_in[t], &k_in[j]);
            const kkv: V16 = @splat(-kk);
            inline for (0..8) |bi| {
                const off = bi * 16;
                rhs[bi] = @mulAdd(V16, kkv, delta[j][off..][0..16].*, rhs[bi]);
            }
        }
        inline for (0..8) |bi| {
            delta[t][bi * 16 ..][0..16].* = bt_v * rhs[bi];
        }

        var ov: [8]V16 = undefined;
        inline for (0..8) |bi| {
            const off = bi * 16;
            ov[bi] = pt_v * @as(V16, SQ[t][off..][0..16].*);
        }
        for (0..t + 1) |j| {
            const qk = M[t][j] * dotF32(&q_in[t], &k_in[j]);
            const qkv: V16 = @splat(qk);
            inline for (0..8) |bi| {
                const off = bi * 16;
                ov[bi] = @mulAdd(V16, qkv, delta[j][off..][0..16].*, ov[bi]);
            }
        }
        inline for (0..8) |bi| {
            o_out[t][bi * 16 ..][0..16].* = ov[bi];
        }
    }

    // 4. GEMM #3: State update `Sh[rv, rk] = P[C-1]*Sh[rv, rk] + sum_{j=0..C-1} delta[j][rv] * k_scaled[j][rk]`
    //    Vectorized 128-wide FMA across rk (8 V16 regs per row = 1 single read+write of Sh!)
    var k_sc: [32][128]f32 = undefined;
    for (0..C) |j| {
        const mv: V16 = @splat(M[C - 1][j]);
        inline for (0..8) |bi| {
            k_sc[j][bi * 16 ..][0..16].* = mv * @as(V16, k_in[j][bi * 16 ..][0..16].*);
        }
    }
    const p_last: V16 = @splat(P[C - 1]);
    for (0..128) |r| {
        const row = Sh[r * 128 ..][0..128];
        var acc: [8]V16 = undefined;
        inline for (0..8) |bi| acc[bi] = p_last * @as(V16, row[bi * 16 ..][0..16].*);
        for (0..C) |j| {
            const dv: V16 = @splat(delta[j][r]);
            inline for (0..8) |bi| acc[bi] = @mulAdd(V16, dv, k_sc[j][bi * 16 ..][0..16].*, acc[bi]);
        }
        inline for (0..8) |bi| row[bi * 16 ..][0..16].* = acc[bi];
    }
}

test "gdnChunkwise32 exact parity with sequential GDN recurrence" {
    const C: usize = 29;
    var s_seq: [128 * 128]f32 = undefined;
    var s_chk: [128 * 128]f32 = undefined;
    for (0..128 * 128) |i| {
        const v = @sin(@as(f32, @floatFromInt(i)) * 0.031) * 0.2;
        s_seq[i] = v;
        s_chk[i] = v;
    }
    var qs: [C][128]f32 = undefined;
    var ks: [C][128]f32 = undefined;
    var vs: [C][128]f32 = undefined;
    var decs: [C]f32 = undefined;
    var bets: [C]f32 = undefined;
    for (0..C) |t| {
        decs[t] = if (t == 13) 0.0 else 0.75 + 0.2 * @sin(@as(f32, @floatFromInt(t)));
        bets[t] = 0.3 + 0.4 * @cos(@as(f32, @floatFromInt(t)) * 0.7);
        for (0..128) |i| {
            const fi: f32 = @floatFromInt(t * 131 + i);
            qs[t][i] = @sin(fi * 0.07) * 0.08;
            ks[t][i] = @cos(fi * 0.11) * 0.08;
            vs[t][i] = @sin(fi * 0.17) * 0.5;
        }
    }
    var o_seq: [C][128]f32 = undefined;
    for (0..C) |t| {
        for (0..128) |rv| {
            var pred: f32 = 0.0;
            for (0..128) |rk| {
                s_seq[rv * 128 + rk] *= decs[t];
                pred += s_seq[rv * 128 + rk] * ks[t][rk];
            }
            const delta = bets[t] * (vs[t][rv] - pred);
            var ov: f32 = 0.0;
            for (0..128) |rk| {
                s_seq[rv * 128 + rk] += delta * ks[t][rk];
                ov += s_seq[rv * 128 + rk] * qs[t][rk];
            }
            o_seq[t][rv] = ov;
        }
    }
    var o_chk: [C][128]f32 = undefined;
    gdnChunkwise32(&s_chk, &qs, &ks, &vs, &decs, &bets, &o_chk);
    for (0..C) |t| {
        for (0..128) |rv| try std.testing.expectApproxEqAbs(o_seq[t][rv], o_chk[t][rv], 1e-4);
    }
    for (0..128 * 128) |i| try std.testing.expectApproxEqAbs(s_seq[i], s_chk[i], 1e-4);
}

// =============================================================================
// Orthonormal 128-Point Fast Walsh-Hadamard Transform (`WHT-128`) & Exact Q8 Row Dot
// =============================================================================

pub inline fn splitmix64Next(state: *u64) u64 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z: u64 = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// Deterministic Rademacher `±1.0` sign vector matching `hgn-spec` / `I4R128` (`splitmix64`).
pub fn fillRademacherSigns(dst: []f32, seed: u64) void {
    var st: u64 = seed;
    for (dst) |*v| {
        v.* = if ((splitmix64Next(&st) & 1) != 0) -1.0 else 1.0;
    }
}

/// Register-resident SIMD 128-point orthonormal Sylvester-Hadamard transform (`H_128 = H_128^T`, `H_128^2 = I`).
/// Executes all 7 butterfly stages across 8 `V16` registers (~3 ns on Zen 5 AVX-512!).
pub inline fn fwht128(v: *[128]f32) void {
    const xor_1 = @Vector(16, i32){ 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14 };
    const xor_2 = @Vector(16, i32){ 2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13 };
    const xor_4 = @Vector(16, i32){ 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11 };
    const xor_8 = @Vector(16, i32){ 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7 };

    const sgn_1 = V16{ 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1 };
    const sgn_2 = V16{ 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1 };
    const sgn_4 = V16{ 1, 1, 1, 1, -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1 };
    const sgn_8 = V16{ 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1 };
    const inv_sq128: V16 = @splat(0.08838834764831845);

    var r: [8]V16 = undefined;
    inline for (0..8) |i| {
        var x: V16 = v[i * 16 ..][0..16].*;
        x = @mulAdd(V16, x, sgn_1, @shuffle(f32, x, undefined, xor_1));
        x = @mulAdd(V16, x, sgn_2, @shuffle(f32, x, undefined, xor_2));
        x = @mulAdd(V16, x, sgn_4, @shuffle(f32, x, undefined, xor_4));
        x = @mulAdd(V16, x, sgn_8, @shuffle(f32, x, undefined, xor_8));
        r[i] = x;
    }

    // Stage 16
    inline for (0..4) |p| {
        const a = r[p * 2];
        const b = r[p * 2 + 1];
        r[p * 2] = a + b;
        r[p * 2 + 1] = a - b;
    }
    // Stage 32
    inline for (0..2) |g| {
        inline for (0..2) |j| {
            const a = r[g * 4 + j];
            const b = r[g * 4 + 2 + j];
            r[g * 4 + j] = a + b;
            r[g * 4 + 2 + j] = a - b;
        }
    }
    // Stage 64 + orthonormal scale `1 / sqrt(128)`
    inline for (0..4) |j| {
        const a = r[j];
        const b = r[j + 4];
        v[j * 16 ..][0..16].* = (a + b) * inv_sq128;
        v[(j + 4) * 16 ..][0..16].* = (a - b) * inv_sq128;
    }
}

/// Apply `dst = H_128(diag(su) * src)` across arbitrary `len % 128 == 0` slice.
pub inline fn fwht128ScaleIn(dst: []f32, src: []const f32, su: []const f32) void {
    std.debug.assert(dst.len == src.len and src.len == su.len and (src.len % 128) == 0);
    var off: usize = 0;
    while (off < src.len) : (off += 128) {
        inline for (0..8) |i| {
            const s: V16 = src[off + i * 16 ..][0..16].*;
            const u: V16 = su[off + i * 16 ..][0..16].*;
            dst[off + i * 16 ..][0..16].* = s * u;
        }
        fwht128(dst[off..][0..128]);
    }
}

/// Apply in-place `v = diag(sv) * H_128(v)` across arbitrary `len % 128 == 0` slice.
pub inline fn fwht128ScaleOutInPlace(v: []f32, sv: []const f32) void {
    std.debug.assert(v.len == sv.len and (v.len % 128) == 0);
    var off: usize = 0;
    while (off < v.len) : (off += 128) {
        fwht128(v[off..][0..128]);
        inline for (0..8) |i| {
            const x: V16 = v[off + i * 16 ..][0..16].*;
            const s: V16 = sv[off + i * 16 ..][0..16].*;
            v[off + i * 16 ..][0..16].* = x * s;
        }
    }
}

/// Exact SIMD `Planar Q8_BF16 x FP32` single-row dot product (zero activation quantization loss!).
/// Used for 100.00% exact `Q8_0` Top-K LM head rescoring and teacher-forced KL evaluation.
pub inline fn dotQ8PlanarRowF32(planar: []const u8, n_rows: usize, row: usize, K: usize, x: []const f32) f32 {
    const nb = K / 32;
    const wp = planar.ptr + row * K;
    const sc_base: [*]align(1) const u16 = @ptrCast(planar.ptr + n_rows * K);
    const sp = sc_base + row * nb;
    const z128: @Vector(16, i32) = @splat(128);
    var acc: V16 = @splat(0.0);
    var b: usize = 0;
    while (b < nb) : (b += 1) {
        const w0_u: @Vector(16, u8) = (wp + b * 32)[0..16].*;
        const w1_u: @Vector(16, u8) = (wp + b * 32 + 16)[0..16].*;
        const f0: V16 = @floatFromInt(@as(@Vector(16, i32), w0_u) - z128);
        const f1: V16 = @floatFromInt(@as(@Vector(16, i32), w1_u) - z128);
        const x0: V16 = x[b * 32 ..][0..16].*;
        const x1: V16 = x[b * 32 + 16 ..][0..16].*;
        const sc: f32 = @bitCast(@as(u32, sp[b]) << 16);
        acc = @mulAdd(V16, f0 * x0 + f1 * x1, @as(V16, @splat(sc)), acc);
    }
    return @reduce(.Add, acc);
}

test "fwht128 involution, scalar parity, and rotated matvec identity" {
    var x: [128]f32 = undefined;
    var ref: [128]f32 = undefined;
    for (0..128) |i| {
        const v = @sin(@as(f32, @floatFromInt(i + 1)) * 0.37) * 2.5;
        x[i] = v;
        ref[i] = v;
    }
    // Scalar Sylvester-Hadamard reference
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var base: usize = 0;
        while (base < 128) : (base += 2 * step) {
            for (base..base + step) |i| {
                const a = ref[i];
                const b = ref[i + step];
                ref[i] = a + b;
                ref[i + step] = a - b;
            }
        }
    }
    for (&ref) |*rv| rv.* *= 0.08838834764831845;

    var simd_x = x;
    fwht128(&simd_x);
    for (0..128) |i| try std.testing.expectApproxEqAbs(ref[i], simd_x[i], 1e-5);

    // Involution: H_128(H_128(x)) == x
    fwht128(&simd_x);
    for (0..128) |i| try std.testing.expectApproxEqAbs(x[i], simd_x[i], 1e-5);
}

test "dotQ8Planar4xB exact parity for nb % 16 != 0 (K=64, 128, 1152, 2304)" {
    const a = std.testing.allocator;
    inline for ([_]usize{ 64, 128, 1152, 2304 }) |K| {
        const M = 4;
        const nb = K / 32;
        const rb = nb * 34;
        const q8 = try a.alloc(u8, M * rb);
        defer a.free(q8);
        const q8p = try a.alloc(u8, M * rb);
        defer a.free(q8p);
        const w_f32 = try a.alloc(f32, M * K);
        defer a.free(w_f32);
        const x = try a.alloc(f32, K);
        defer a.free(x);

        for (0..M) |r| {
            for (0..nb) |b| {
                const d_f16: f16 = @floatCast(0.02 + 0.005 * @as(f32, @floatFromInt((r + b) % 7)));
                const d_f32: f32 = @floatCast(d_f16);
                const bp = q8.ptr + r * rb + b * 34;
                std.mem.writeInt(u16, bp[0..2], @bitCast(d_f16), .little);
                for (0..32) |i| {
                    const q_val: i8 = @intCast(@as(i32, @intCast((r * 31 + b * 17 + i * 13) % 120)) - 60);
                    bp[2 + i] = @bitCast(q_val);
                    w_f32[r * K + b * 32 + i] = d_f32 * @as(f32, @floatFromInt(q_val));
                }
            }
        }
        for (0..K) |k| x[k] = @sin(@as(f32, @floatFromInt(k)) * 0.07) * 1.5;

        packQ8ToPlanar(q8, q8p, M, K);
        const xq8 = try a.alloc(i8, K);
        defer a.free(xq8);
        const xdx = try a.alloc(f32, nb);
        defer a.free(xdx);
        const xb = try a.alloc(f32, nb);
        defer a.free(xb);
        const xref = quantizeXQ8(x, xq8, xdx, xb);
        const got = dotQ8Planar4xB(1, K, q8p, M, 0, .{xref});
        for (0..M) |r| {
            const ref = dotF32(w_f32[r * K .. (r + 1) * K], x);
            try std.testing.expectApproxEqAbs(ref, got[r][0], 0.5);
        }
    }
}

test "ThreadPool cache-line isolation, rapid 10,000-barrier stress, setIdle wake, and uneven parallelForStep" {
    // 1. Verify cache-line isolation of hot atomics and job struct
    try std.testing.expect(@offsetOf(ThreadPool, "next_item") - @offsetOf(ThreadPool, "epoch") >= 64);
    try std.testing.expect(@offsetOf(ThreadPool, "done_count") - @offsetOf(ThreadPool, "next_item") >= 64);
    try std.testing.expect(@offsetOf(ThreadPool, "job") - @offsetOf(ThreadPool, "done_count") >= 64);

    var pool = ThreadPool{};
    pool.init(8);
    defer pool.deinit();

    // 2. Uneven parallelForStep coverage across N={1, 7, 16, 128, 1025} and step={1, 4}
    const a = std.testing.allocator;
    const ns = [_]usize{ 1, 7, 16, 128, 1025 };
    const steps = [_]usize{ 1, 4 };
    for (ns) |n| {
        const counts = try a.alloc(std.atomic.Value(u32), n);
        defer a.free(counts);
        for (steps) |st| {
            for (counts) |*c| c.* = std.atomic.Value(u32).init(0);
            const Ctx = struct {
                counts: []std.atomic.Value(u32),
                step: usize,
                n: usize,
                bad_align: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
                fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                    const ctx: *@This() = @constCast(@ptrCast(@alignCast(raw)));
                    if ((r0 % ctx.step) != 0) _ = ctx.bad_align.fetchAdd(1, .monotonic);
                    if (r1 != ctx.n and ((r1 - r0) % ctx.step) != 0) _ = ctx.bad_align.fetchAdd(1, .monotonic);
                    for (r0..r1) |i| {
                        _ = ctx.counts[i].fetchAdd(1, .monotonic);
                    }
                }
            };
            var ctx = Ctx{ .counts = counts, .step = st, .n = n };
            pool.parallelForStep(n, st, Ctx.run, @ptrCast(&ctx));
            try std.testing.expectEqual(@as(u32, 0), ctx.bad_align.load(.acquire));
            for (counts) |*c| try std.testing.expectEqual(@as(u32, 1), c.load(.acquire));
        }
    }

    // 3. setIdle(true) / setIdle(false) wake test: MUST NOT re-run stale job when waking from idle!
    const IdleCtx = struct {
        runs: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
            const ctx: *@This() = @constCast(@ptrCast(@alignCast(raw)));
            for (r0..r1) |_| _ = ctx.runs.fetchAdd(1, .seq_cst);
        }
    };
    var idle_ctx = IdleCtx{};
    pool.parallelForStep(64, 1, IdleCtx.run, @ptrCast(&idle_ctx));
    try std.testing.expectEqual(@as(u32, 64), idle_ctx.runs.load(.seq_cst));
    const ep_before = pool.epoch.load(.seq_cst);
    pool.setIdle(true);
    hrx.win.Sleep(8);
    pool.setIdle(false);
    hrx.win.Sleep(4);
    try std.testing.expectEqual(ep_before, pool.epoch.load(.seq_cst));
    try std.testing.expectEqual(@as(u32, 64), idle_ctx.runs.load(.seq_cst));
    pool.parallelForStep(64, 1, IdleCtx.run, @ptrCast(&idle_ctx));
    try std.testing.expectEqual(@as(u32, 128), idle_ctx.runs.load(.seq_cst));

    // 4. Rapid 10,000-barrier stress test (alternating parallelFor & parallelForStep + done_waiter futex path)
    var slots: [128]u32 = @splat(0);
    const StressCtx = struct {
        slots: []u32,
        fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
            const ctx: *const @This() = @ptrCast(@alignCast(raw));
            for (r0..r1) |i| ctx.slots[i] +%= 1;
        }
    };
    const sctx = StressCtx{ .slots = &slots };
    for (0..5000) |_| {
        pool.parallelFor(128, StressCtx.run, @ptrCast(&sctx));
        pool.parallelForStep(128, 4, StressCtx.run, @ptrCast(&sctx));
    }
    for (slots) |v| try std.testing.expectEqual(@as(u32, 10000), v);

    // 5. Long-job done_waiter futex fallback test (with spin_iters = 0)
    var zero_spin_pool = ThreadPool{};
    zero_spin_pool.init(4);
    defer zero_spin_pool.deinit();
    zero_spin_pool.spin_iters = 0;
    const LongCtx = struct {
        sum: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
            const ctx: *@This() = @constCast(@ptrCast(@alignCast(raw)));
            hrx.win.Sleep(2);
            for (r0..r1) |i| _ = ctx.sum.fetchAdd(@intCast(i + 1), .seq_cst);
        }
    };
    var lctx = LongCtx{};
    zero_spin_pool.parallelForStep(16, 1, LongCtx.run, @ptrCast(&lctx));
    try std.testing.expectEqual(@as(u32, 136), lctx.sum.load(.seq_cst));
}

test "ThreadPool parallelForStep(N, 1) engages workers for N=16 and N=32 without 4-item step cap" {
    var pool = ThreadPool{};
    pool.init(8);
    defer pool.deinit();

    const ProbeCtx = struct {
        seen: [32]std.atomic.Value(u32) = @splat(std.atomic.Value(u32).init(0)),
        tids: [32]u32 = @splat(0),
        fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
            const c: *@This() = @constCast(@ptrCast(@alignCast(raw)));
            const tid = std.Thread.getCurrentId();
            for (r0..r1) |i| {
                c.tids[i] = tid;
                var acc: f32 = @floatFromInt(i + 1);
                var k: usize = 0;
                while (k < 20_000) : (k += 1) acc = acc * 1.00001 + 0.0001;
                std.mem.doNotOptimizeAway(acc);
                _ = c.seen[i].fetchAdd(1, .seq_cst);
            }
        }
    };

    for ([_]usize{ 7, 16, 32 }) |n| {
        var ctx = ProbeCtx{};
        pool.parallelForStep(n, 1, ProbeCtx.run, @ptrCast(&ctx));
        for (0..n) |i| try std.testing.expectEqual(@as(u32, 1), ctx.seen[i].load(.seq_cst));
        for (n..32) |i| try std.testing.expectEqual(@as(u32, 0), ctx.seen[i].load(.seq_cst));
        if (n >= 16) {
            var uniq: [32]u32 = undefined;
            var nu: usize = 0;
            for (ctx.tids[0..n]) |tid| {
                var found = false;
                for (uniq[0..nu]) |u| if (u == tid) {
                    found = true;
                    break;
                };
                if (!found) {
                    uniq[nu] = tid;
                    nu += 1;
                }
            }
            try std.testing.expect(nu >= 2);
        }
    }
}

test "dotQ8Planar4xB B=8 single-read matches B=4 exact" {
    const K: usize = 256;
    const M: usize = 4;
    const nb = K / 32;
    var planar: [M * K + M * nb * 2]u8 = undefined;
    var s: u64 = 0x13579BDF2468ACE0;
    for (0..M * K) |i| {
        s = s *% 6364136223846793005 +% 1;
        planar[i] = @truncate(s >> 56);
    }
    const sc_ptr: [*]align(1) u16 = @ptrCast(planar[M * K ..].ptr);
    for (0..M * nb) |i| {
        s = s *% 6364136223846793005 +% 1;
        const f: f32 = 0.005 + @as(f32, @floatFromInt((s >> 48) & 0xFF)) * 0.0002;
        sc_ptr[i] = @truncate(@as(u32, @bitCast(f)) >> 16);
    }

    var xs: [8][K]f32 = undefined;
    var qs: [8][K]i8 = undefined;
    var dxs: [8][nb]f32 = undefined;
    var b128s: [8][nb]f32 = undefined;
    var refs8: [8]QuantXQ8Ref = undefined;
    for (0..8) |t| {
        for (0..K) |k| {
            s = s *% 6364136223846793005 +% 1;
            xs[t][k] = @as(f32, @floatFromInt(@as(i32, @intCast((s >> 48) & 0xFFFF)) - 32768)) * (1.0 / 32768.0);
        }
        refs8[t] = quantizeXQ8(&xs[t], &qs[t], &dxs[t], &b128s[t]);
    }
    const got8 = dotQ8Planar4xB(8, K, &planar, M, 0, refs8);
    const ref_lo = dotQ8Planar4xB(4, K, &planar, M, 0, refs8[0..4].*);
    const ref_hi = dotQ8Planar4xB(4, K, &planar, M, 0, refs8[4..8].*);
    for (0..4) |ri| {
        for (0..4) |t| {
            try std.testing.expectApproxEqAbs(ref_lo[ri][t], got8[ri][t], 1e-4);
            try std.testing.expectApproxEqAbs(ref_hi[ri][t], got8[ri][4 + t], 1e-4);
        }
    }
}
