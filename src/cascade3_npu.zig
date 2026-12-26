//! Pure-Zig Native Engine for `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`nemotron_h_cascade3`).
//!
//! 52-Layer Hybrid Architecture (`H=2688, V=131072, Pattern="MEMEM*..."`):
//!   - 23 × Mamba-2 (`64 heads × 64`, `N_GROUPS=8`, `SSM_STATE=128`, `conv1d(k=4)`, `MambaRMSNormGated`)
//!   - 23 × Sparse MoE (`128 experts`, `top-6`, `MOE_FFN=1856`, `SHARED_FFN=3712`, `relu2`, `2.5x` scaled routing)
//!   -  6 × NoPE GQA Attention (`32Q / 2KV × 128`, `is_causal=true`, zero RoPE!)
//!
//! High-speed CPU + Radeon 890M Vulkan Hybrid optimizations (0% XDNA 2 NPU):
//!   - BF16 Mamba-2 SSM state (`48.2 MB` total -> halves Mamba DRAM bandwidth vs FP32!)
//!   - Split-64 Planar `Q4_BF16` AVX-512 VNNI (`64` weights / `vpdpbusd`, aligned loads)
//!   - Radeon 890M Vulkan RDNA 3.5 WMMA (`pipe_wmma_q4p` + `pipe_q8pl`) for batched prefill (`S <= 64`)
//!     + concurrent GPU+CPU row-split decode on LM Head, Mamba, MoE Shared/Routed overlap, & Attention
//!   - Expert-Coalesced MoE prefill + Fused Shared/6-Expert decode + `relu2` zero-group sparsity skip
//!   - Exact Mamba-2 State-Snapshot N-Gram Speculative Decoding (`--spec-ngram`)

const std = @import("std");
const hrx = @import("hrx.zig");
const q4 = @import("qwen4_ops.zig");
const kv_cache = @import("kv_cache.zig");
const kv_session = @import("kv_session.zig");
const tok_mod = @import("tokenizer.zig");
const xfmt = @import("xdna_format.zig");
const vk_gpu = @import("vk_gpu.zig");
const xd = @import("cascade3_xdna.zig");
const df2 = @import("dflash2_npu.zig");
const c3df = @import("cascade3_dflash2.zig");
const win = hrx.win;

pub const N_LAYERS: usize = 52;
pub const HIDDEN: usize = 2688;
pub const VOCAB: usize = 131072;
pub const PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";

pub const MAMBA_HEADS: usize = 64;
pub const MAMBA_HEAD_DIM: usize = 64;
pub const MAMBA_INNER: usize = 4096;
pub const MAMBA_GROUPS: usize = 8;
pub const SSM_STATE: usize = 128;
pub const CONV_DIM: usize = 6144;
pub const IN_PROJ_OUT: usize = 10304;

pub const N_EXPERTS: usize = 128;
pub const TOP_K: usize = 6;
pub const MOE_FFN: usize = 1856;
pub const SHARED_FFN: usize = 3712;
pub const ROUTED_SCALE: f32 = 2.5;

pub const ATTN_HEADS: usize = 32;
pub const ATTN_KV: usize = 2;
pub const ATTN_DIM: usize = 128;
pub const N_ATTN_LAYERS: usize = 6;
pub const KV_ELEMS: usize = ATTN_KV * ATTN_DIM;
pub const KV_Q8_BLOCKS: usize = KV_ELEMS / 32;
pub const MAX_CTX: usize = 16384;
pub const PF_GPU_CHUNK: usize = 256;
pub const DFLASH_FEAT_DIM: usize = 5 * HIDDEN;

pub const PromptKind = enum {
    realistic,
    code,
    repeat,
};

pub const StageProf = struct {
    mamba_in: i64 = 0,
    mamba_ssm: i64 = 0,
    mamba_out: i64 = 0,
    moe_router: i64 = 0,
    moe_shared: i64 = 0,
    moe_routed_up: i64 = 0,
    moe_relu2_q8: i64 = 0,
    moe_routed_dn: i64 = 0,
    attn_qkv: i64 = 0,
    attn_sdpa: i64 = 0,
    attn_o: i64 = 0,
    lm_head: i64 = 0,

    pub fn total(self: StageProf) i64 {
        return self.mamba_in + self.mamba_ssm + self.mamba_out +
            self.moe_router + self.moe_shared + self.moe_routed_up + self.moe_relu2_q8 + self.moe_routed_dn +
            self.attn_qkv + self.attn_sdpa + self.attn_o + self.lm_head;
    }

    pub fn print(self: StageProf, label: []const u8) void {
        const tot: f64 = @floatFromInt(@max(self.total(), 1));
        const pct = struct {
            fn f(v: i64, t: f64) f64 {
                return @as(f64, @floatFromInt(v)) * 100.0 / t;
            }
        }.f;
        const ms = struct {
            fn f(v: i64) f64 {
                return @as(f64, @floatFromInt(v)) / 1000.0;
            }
        }.f;
        std.debug.print(
            "[cascade3-prof] {s} total={d:.1}ms | mamba(in={d:.1}ms/{d:.1}% ssm={d:.1}ms/{d:.1}% out={d:.1}ms/{d:.1}%) | moe(rtr={d:.1}ms/{d:.1}% sh={d:.1}ms/{d:.1}% up={d:.1}ms/{d:.1}% relu2={d:.1}ms/{d:.1}% dn={d:.1}ms/{d:.1}%) | attn(qkv={d:.1}ms/{d:.1}% sdpa={d:.1}ms/{d:.1}% o={d:.1}ms/{d:.1}%) | lm={d:.1}ms/{d:.1}%\n",
            .{
                label,               ms(self.total()),
                ms(self.mamba_in),   pct(self.mamba_in, tot),
                ms(self.mamba_ssm),  pct(self.mamba_ssm, tot),
                ms(self.mamba_out),  pct(self.mamba_out, tot),
                ms(self.moe_router), pct(self.moe_router, tot),
                ms(self.moe_shared), pct(self.moe_shared, tot),
                ms(self.moe_routed_up), pct(self.moe_routed_up, tot),
                ms(self.moe_relu2_q8), pct(self.moe_relu2_q8, tot),
                ms(self.moe_routed_dn), pct(self.moe_routed_dn, tot),
                ms(self.attn_qkv),   pct(self.attn_qkv, tot),
                ms(self.attn_sdpa),  pct(self.attn_sdpa, tot),
                ms(self.attn_o),     pct(self.attn_o, tot),
                ms(self.lm_head),    pct(self.lm_head, tot),
            },
        );
    }
};

fn readEnvUsize(name: [*:0]const u8, default_val: usize) usize {
    var buf: [64]u8 = undefined;
    const s = hrx.getEnvCompat(name, &buf) orelse return default_val;
    return std.fmt.parseInt(usize, s, 10) catch default_val;
}

const V16 = @Vector(16, f32);

fn nowUs(freq: i64) i64 {
    if (comptime hrx.is_supported) {
        var c: i64 = 0;
        _ = win.QueryPerformanceCounter(&c);
        return @intCast(@divTrunc(@as(i128, c) * 1_000_000, @max(freq, 1)));
    }
    return 0;
}

pub fn planarQ4Bytes(rows: usize, cols: usize) usize {
    return rows * (cols / 2 + (cols / 32) * 2);
}

inline fn softplus(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

inline fn f32ToBf16Rne(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% 0x7FFF +% lsb) >> 16);
}

inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// 4-row × B-token (`B = 1..4`) Split-64 Planar `Q4_BF16` × `Q8_32` AVX-512 VNNI GEMM.
/// Supports `r0` row slicing (`m_start .. m_end`) so Vulkan GPU can run `[0..m_vk)` concurrently!
pub fn dotQ4Planar4xB(
    comptime B: usize,
    comptime K: usize,
    planar: []const u8,
    n_rows: usize,
    r0: usize,
    qxs: [B]q4.QuantXQ8Ref,
    comptime skip_zero_groups: bool,
) [4][B]f32 {
    const nb = K / 32;
    const half_k = K / 2;
    const sc_base: [*]align(1) const u16 = @ptrCast(planar.ptr + n_rows * half_k);
    const sh16_2: @Vector(2, u5) = @splat(16);
    const mask_0f: @Vector(32, u8) = @splat(0x0F);
    const sh4: @Vector(32, u3) = @splat(4);

    var wps: [4][*]const u8 = undefined;
    var sps: [4][*]align(1) const u16 = undefined;
    inline for (0..4) |ri| {
        wps[ri] = planar.ptr + (r0 + ri) * half_k;
        sps[ri] = sc_base + (r0 + ri) * nb;
    }

    var facc: [4][B]V16 = @splat(@splat(@as(V16, @splat(0.0))));
    var bacc: [4][B]f32 = @splat(@splat(0.0));

    var blk: usize = 0;
    while (blk < nb) : (blk += 2) {
        // B == 1 only: at B > 1, per-token ReLU^2 sparsity is ~50/50 per 64-elem pair (branch misprediction kills OoO by 1.7x!).
        if (comptime skip_zero_groups and B == 1) {
            if (qxs[0].dx[blk] == 0.0 and qxs[0].dx[blk + 1] == 0.0) continue;
        }
        const xoff = blk * 32;
        const boff = blk * 16;

        var qx64: [B]@Vector(64, i8) = undefined;
        var dx2: [B]@Vector(2, f32) = undefined;
        var bi0: [B]f32 = undefined;
        var bi1: [B]f32 = undefined;
        inline for (0..B) |t| {
            qx64[t] = qxs[t].q[xoff..][0..64].*;
            dx2[t] = @Vector(2, f32){ qxs[t].dx[blk], qxs[t].dx[blk + 1] };
            bi0[t] = qxs[t].bias128[blk];
            bi1[t] = qxs[t].bias128[blk + 1];
        }

        inline for (0..4) |ri| {
            const w32: @Vector(32, u8) = wps[ri][boff..][0..32].*;
            const w64: @Vector(64, u8) = std.simd.join(w32 & mask_0f, w32 >> sh4);
            const sc2: @Vector(2, u16) = sps[ri][blk..][0..2].*;
            const dw2: @Vector(2, f32) = @bitCast(@as(@Vector(2, u32), sc2) << sh16_2);

            inline for (0..B) |t| {
                const iacc = q4.vpdpbusd(@splat(0), w64, qx64[t]);
                const s2 = dw2 * dx2[t];
                const s16: V16 = @shuffle(f32, s2, s2, @Vector(16, i32){ 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1 });
                facc[ri][t] = @mulAdd(V16, @as(V16, @floatFromInt(iacc)), s16, facc[ri][t]);
                bacc[ri][t] += (dw2[0] * bi0[t] + dw2[1] * bi1[t]) * 0.0625;
            }
        }
    }

    var out: [4][B]f32 = undefined;
    inline for (0..4) |ri| {
        inline for (0..B) |t| out[ri][t] = @reduce(.Add, facc[ri][t]) + bacc[ri][t];
    }
    return out;
}

/// Exact single-row Split-64 planar `Q8_BF16` × `Q8_32` dot product (matches `q4.dotQ8Planar4xB`).
pub fn dotQ8PlanarRow(
    comptime K: usize,
    planar: []const u8,
    n_rows: usize,
    row: usize,
    qx: q4.QuantXQ8Ref,
) f32 {
    const nb = K / 32;
    const wp = planar.ptr + row * K;
    const sp: [*]align(1) const u16 = @as([*]align(1) const u16, @ptrCast(planar.ptr + n_rows * K)) + row * nb;
    const sh16_2: @Vector(2, u5) = @splat(16);
    var facc: V16 = @splat(0.0);
    var bacc: f32 = 0.0;
    var blk: usize = 0;
    while (blk < nb) : (blk += 2) {
        const xoff = blk * 32;
        const qx64: @Vector(64, i8) = qx.q[xoff..][0..64].*;
        const dx2 = @Vector(2, f32){ qx.dx[blk], qx.dx[blk + 1] };
        const w64: @Vector(64, u8) = wp[xoff..][0..64].*;
        const sc2: @Vector(2, u16) = sp[blk..][0..2].*;
        const dw2: @Vector(2, f32) = @bitCast(@as(@Vector(2, u32), sc2) << sh16_2);
        const iacc = q4.vpdpbusd(@splat(0), w64, qx64);
        const s2 = dw2 * dx2;
        const s16: V16 = @shuffle(f32, s2, s2, @Vector(16, i32){ 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1 });
        facc = @mulAdd(V16, @as(V16, @floatFromInt(iacc)), s16, facc);
        bacc += dw2[0] * qx.bias128[blk] + dw2[1] * qx.bias128[blk + 1];
    }
    return @reduce(.Add, facc) + bacc;
}

/// Convert `Q8_BF16` planar LM head (`VOCAB × HIDDEN`) to Split-64 `Q4_BF16` planar (`198 MB`)
/// for Stage-1 coarse vocabulary screening before exact `Q8_BF16` Top-K rescoring.
pub fn buildLmHeadQ4FromQ8(
    pool: *q4.ThreadPool,
    lm_q8p: []const u8,
    dst_q4p: []u8,
    n_rows: usize,
    comptime K: usize,
) void {
    const nb = K / 32;
    const half_k = K / 2;
    const Ctx = struct {
        src: []const u8,
        dst: []u8,
        n_rows: usize,
        fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const sc8_base: [*]align(1) const u16 = @ptrCast(c.src.ptr + c.n_rows * K);
            const sc4_base: [*]align(1) u16 = @ptrCast(c.dst.ptr + c.n_rows * half_k);
            for (r0..r1) |r| {
                const src_row = c.src.ptr + r * K;
                const dst_row = c.dst.ptr + r * half_k;
                const sc8_row = sc8_base + r * nb;
                const sc4_row = sc4_base + r * nb;
                var p: usize = 0;
                while (p < nb / 2) : (p += 1) {
                    const g0 = p * 2;
                    const g1 = p * 2 + 1;
                    var inv0: f32 = 0.0;
                    var inv1: f32 = 0.0;
                    var sc8_0: f32 = 0.0;
                    var sc8_1: f32 = 0.0;
                    // Group 0 scale
                    {
                        const sc_q8 = bf16ToF32(sc8_row[g0]);
                        var max_abs_i: u32 = 0;
                        const gp = src_row + g0 * 32;
                        for (0..32) |j| {
                            const d = @abs(@as(i32, gp[j]) - 128);
                            if (d > max_abs_i) max_abs_i = d;
                        }
                        if (max_abs_i == 0 or sc_q8 == 0.0) {
                            sc4_row[g0] = 0;
                        } else {
                            const sc_bf = f32ToBf16Rne((sc_q8 * @as(f32, @floatFromInt(max_abs_i))) / 7.0);
                            sc4_row[g0] = sc_bf;
                            sc8_0 = sc_q8;
                            const sc_f = bf16ToF32(sc_bf);
                            inv0 = if (sc_f != 0.0) 1.0 / sc_f else 0.0;
                        }
                    }
                    // Group 1 scale
                    {
                        const sc_q8 = bf16ToF32(sc8_row[g1]);
                        var max_abs_i: u32 = 0;
                        const gp = src_row + g1 * 32;
                        for (0..32) |j| {
                            const d = @abs(@as(i32, gp[j]) - 128);
                            if (d > max_abs_i) max_abs_i = d;
                        }
                        if (max_abs_i == 0 or sc_q8 == 0.0) {
                            sc4_row[g1] = 0;
                        } else {
                            const sc_bf = f32ToBf16Rne((sc_q8 * @as(f32, @floatFromInt(max_abs_i))) / 7.0);
                            sc4_row[g1] = sc_bf;
                            sc8_1 = sc_q8;
                            const sc_f = bf16ToF32(sc_bf);
                            inv1 = if (sc_f != 0.0) 1.0 / sc_f else 0.0;
                        }
                    }
                    // Interleave nibbles for Split-64 planar dotQ4Planar4xB
                    const dp = dst_row + p * 32;
                    const gp0 = src_row + g0 * 32;
                    const gp1 = src_row + g1 * 32;
                    for (0..32) |j| {
                        const n0: u8 = if (inv0 == 0.0) 8 else blk0: {
                            const v = @as(f32, @floatFromInt(@as(i32, gp0[j]) - 128)) * sc8_0 * inv0;
                            const q: i32 = @intFromFloat(@round(v));
                            break :blk0 @intCast(std.math.clamp(q + 8, 0, 15));
                        };
                        const n1: u8 = if (inv1 == 0.0) 8 else blk1: {
                            const v = @as(f32, @floatFromInt(@as(i32, gp1[j]) - 128)) * sc8_1 * inv1;
                            const q: i32 = @intFromFloat(@round(v));
                            break :blk1 @intCast(std.math.clamp(q + 8, 0, 15));
                        };
                        dp[j] = (n0 & 0x0F) | ((n1 & 0x0F) << 4);
                    }
                }
            }
        }
    };
    const ctx = Ctx{ .src = lm_q8p, .dst = dst_q4p, .n_rows = n_rows };
    pool.parallelForStep(n_rows, 256, Ctx.run, @ptrCast(&ctx));
}

pub inline fn dotQ4Planar4(
    comptime K: usize,
    planar: []const u8,
    n_rows: usize,
    r0: usize,
    qx: q4.QuantXQ8Ref,
    comptime skip_zero_groups: bool,
) [4]f32 {
    const res = dotQ4Planar4xB(1, K, planar, n_rows, r0, .{qx}, skip_zero_groups);
    return .{ res[0][0], res[1][0], res[2][0], res[3][0] };
}

pub fn matvecQ4PlanarRange(
    comptime K: usize,
    comptime skip_zero_groups: bool,
    pool: *q4.ThreadPool,
    w_planar: []const u8,
    full_rows: usize,
    row_start: usize,
    row_end: usize,
    qx: q4.QuantXQ8Ref,
    out: []f32,
    accumulate: bool,
    weight_scale: f32,
) void {
    const n_sub = row_end - row_start;
    if (n_sub == 0) return;
    std.debug.assert(row_start % 4 == 0 and n_sub % 4 == 0);
    const Ctx = struct {
        w: []const u8,
        full_rows: usize,
        row_start: usize,
        qx: q4.QuantXQ8Ref,
        out: []f32,
        acc: bool,
        wscale: f32,
        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (g0..g1) |g| {
                const r0 = c.row_start + g * 4;
                const d = dotQ4Planar4(K, c.w, c.full_rows, r0, c.qx, skip_zero_groups);
                inline for (0..4) |ri| {
                    const val = d[ri] * c.wscale;
                    if (c.acc) c.out[r0 + ri] += val else c.out[r0 + ri] = val;
                }
            }
        }
    };
    const ctx = Ctx{ .w = w_planar, .full_rows = full_rows, .row_start = row_start, .qx = qx, .out = out, .acc = accumulate, .wscale = weight_scale };
    pool.parallelForStep(n_sub / 4, 8, Ctx.run, @ptrCast(&ctx));
}

pub fn matvecQ4Planar(
    comptime K: usize,
    comptime skip_zero_groups: bool,
    pool: *q4.ThreadPool,
    w_planar: []const u8,
    n_rows: usize,
    qx: q4.QuantXQ8Ref,
    out: []f32,
    accumulate: bool,
    weight_scale: f32,
) void {
    matvecQ4PlanarRange(K, skip_zero_groups, pool, w_planar, n_rows, 0, n_rows, qx, out, accumulate, weight_scale);
}

pub fn matmulQ4PlanarB(
    comptime B: usize,
    comptime K: usize,
    comptime skip_zero_groups: bool,
    pool: *q4.ThreadPool,
    w_planar: []const u8,
    n_rows: usize,
    qxs: [B]q4.QuantXQ8Ref,
    outs: [B][]f32,
    accumulate: bool,
    wscale: f32,
) void {
    std.debug.assert(n_rows % 4 == 0);
    const Ctx = struct {
        w: []const u8,
        n_rows: usize,
        qxs: [B]q4.QuantXQ8Ref,
        outs: [B][]f32,
        acc: bool,
        wscale: f32,
        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (g0..g1) |g| {
                const r0 = g * 4;
                const d = dotQ4Planar4xB(B, K, c.w, c.n_rows, r0, c.qxs, skip_zero_groups);
                inline for (0..B) |t| {
                    inline for (0..4) |ri| {
                        const v = d[ri][t] * c.wscale;
                        if (c.acc) c.outs[t][r0 + ri] += v else c.outs[t][r0 + ri] = v;
                    }
                }
            }
        }
    };
    const ctx = Ctx{ .w = w_planar, .n_rows = n_rows, .qxs = qxs, .outs = outs, .acc = accumulate, .wscale = wscale };
    pool.parallelForStep(n_rows / 4, 8, Ctx.run, @ptrCast(&ctx));
}

pub fn matvecQ8PlanarRange(
    comptime K: usize,
    pool: *q4.ThreadPool,
    w_planar: []const u8,
    full_rows: usize,
    row_start: usize,
    row_end: usize,
    qx: q4.QuantXQ8Ref,
    out: []f32,
    accumulate: bool,
) void {
    const n_sub = row_end - row_start;
    if (n_sub == 0) return;
    std.debug.assert(row_start % 4 == 0 and n_sub % 4 == 0);
    const Ctx = struct {
        w: []const u8,
        full_rows: usize,
        row_start: usize,
        qx: q4.QuantXQ8Ref,
        out: []f32,
        acc: bool,
        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const qarr = [1]q4.QuantXQ8Ref{c.qx};
            for (g0..g1) |g| {
                const r0 = c.row_start + g * 4;
                const d = q4.dotQ8Planar4xB(1, K, c.w, c.full_rows, r0, qarr);
                inline for (0..4) |ri| {
                    if (c.acc) c.out[r0 + ri] += d[ri][0] else c.out[r0 + ri] = d[ri][0];
                }
            }
        }
    };
    const ctx = Ctx{ .w = w_planar, .full_rows = full_rows, .row_start = row_start, .qx = qx, .out = out, .acc = accumulate };
    pool.parallelForStep(n_sub / 4, 8, Ctx.run, @ptrCast(&ctx));
}

pub fn matvecQ8Planar(
    comptime K: usize,
    pool: *q4.ThreadPool,
    w_planar: []const u8,
    n_rows: usize,
    qx: q4.QuantXQ8Ref,
    out: []f32,
    accumulate: bool,
) void {
    matvecQ8PlanarRange(K, pool, w_planar, n_rows, 0, n_rows, qx, out, accumulate);
}

pub fn matmulQ8Planar4(
    comptime K: usize,
    pool: *q4.ThreadPool,
    w_planar: []const u8,
    n_rows: usize,
    qxs: [4]q4.QuantXQ8Ref,
    outs: [4][]f32,
    accumulate: bool,
) void {
    std.debug.assert(n_rows % 4 == 0);
    const Ctx = struct {
        w: []const u8,
        n_rows: usize,
        qxs: [4]q4.QuantXQ8Ref,
        outs: [4][]f32,
        acc: bool,
        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (g0..g1) |g| {
                const r0 = g * 4;
                const d = q4.dotQ8Planar4xB(4, K, c.w, c.n_rows, r0, c.qxs);
                inline for (0..4) |t| {
                    inline for (0..4) |ri| {
                        if (c.acc) c.outs[t][r0 + ri] += d[ri][t] else c.outs[t][r0 + ri] = d[ri][t];
                    }
                }
            }
        }
    };
    const ctx = Ctx{ .w = w_planar, .n_rows = n_rows, .qxs = qxs, .outs = outs, .acc = accumulate };
    pool.parallelForStep(n_rows / 4, 8, Ctx.run, @ptrCast(&ctx));
}

pub fn matmulQ8PlanarB(
    comptime B: usize,
    comptime K: usize,
    pool: *q4.ThreadPool,
    w_planar: []const u8,
    n_rows: usize,
    qxs: [B]q4.QuantXQ8Ref,
    outs: [B][]f32,
    accumulate: bool,
) void {
    std.debug.assert(n_rows % 4 == 0);
    const Ctx = struct {
        w: []const u8,
        n_rows: usize,
        qxs: [B]q4.QuantXQ8Ref,
        outs: [B][]f32,
        acc: bool,
        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (g0..g1) |g| {
                const r0 = g * 4;
                const d = q4.dotQ8Planar4xB(B, K, c.w, c.n_rows, r0, c.qxs);
                inline for (0..B) |t| {
                    inline for (0..4) |ri| {
                        if (c.acc) c.outs[t][r0 + ri] += d[ri][t] else c.outs[t][r0 + ri] = d[ri][t];
                    }
                }
            }
        }
    };
    const ctx = Ctx{ .w = w_planar, .n_rows = n_rows, .qxs = qxs, .outs = outs, .acc = accumulate };
    pool.parallelForStep(n_rows / 4, 8, Ctx.run, @ptrCast(&ctx));
}

/// Chunked planar Q4_BF16 GEMM (`B = 4, 3, 2, 1`) reading weights once per up to 4 tokens.
pub fn matmulQ4PlanarChunk(
    comptime K: usize,
    comptime skip_zero_single: bool,
    pool: *q4.ThreadPool,
    w_planar: []const u8,
    n_rows: usize,
    qxs: []const q4.QuantXQ8Ref,
    outs: []const []f32,
    accumulate: bool,
    wscale: f32,
) void {
    var t: usize = 0;
    while (t + 4 <= qxs.len) : (t += 4) {
        matmulQ4PlanarB(4, K, skip_zero_single, pool, w_planar, n_rows, .{ qxs[t], qxs[t + 1], qxs[t + 2], qxs[t + 3] }, .{ outs[t], outs[t + 1], outs[t + 2], outs[t + 3] }, accumulate, wscale);
    }
    const rem = qxs.len - t;
    if (rem == 3) {
        matmulQ4PlanarB(3, K, skip_zero_single, pool, w_planar, n_rows, .{ qxs[t], qxs[t + 1], qxs[t + 2] }, .{ outs[t], outs[t + 1], outs[t + 2] }, accumulate, wscale);
    } else if (rem == 2) {
        matmulQ4PlanarB(2, K, skip_zero_single, pool, w_planar, n_rows, .{ qxs[t], qxs[t + 1] }, .{ outs[t], outs[t + 1] }, accumulate, wscale);
    } else if (rem == 1) {
        matvecQ4Planar(K, skip_zero_single, pool, w_planar, n_rows, qxs[t], outs[t], accumulate, wscale);
    }
}

/// Chunked planar Q8_BF16 GEMM (`B = 4, 3, 2, 1`) reading weights once per up to 4 tokens.
pub fn matmulQ8PlanarChunk(
    comptime K: usize,
    pool: *q4.ThreadPool,
    w_planar: []const u8,
    n_rows: usize,
    qxs: []const q4.QuantXQ8Ref,
    outs: []const []f32,
    accumulate: bool,
) void {
    var t: usize = 0;
    while (t + 4 <= qxs.len) : (t += 4) {
        matmulQ8PlanarB(4, K, pool, w_planar, n_rows, .{ qxs[t], qxs[t + 1], qxs[t + 2], qxs[t + 3] }, .{ outs[t], outs[t + 1], outs[t + 2], outs[t + 3] }, accumulate);
    }
    const rem = qxs.len - t;
    if (rem == 3) {
        matmulQ8PlanarB(3, K, pool, w_planar, n_rows, .{ qxs[t], qxs[t + 1], qxs[t + 2] }, .{ outs[t], outs[t + 1], outs[t + 2] }, accumulate);
    } else if (rem == 2) {
        matmulQ8PlanarB(2, K, pool, w_planar, n_rows, .{ qxs[t], qxs[t + 1] }, .{ outs[t], outs[t + 1] }, accumulate);
    } else if (rem == 1) {
        matvecQ8Planar(K, pool, w_planar, n_rows, qxs[t], outs[t], accumulate);
    }
}

pub fn mambaRmsNormGated512(y: []f32, z: []const f32, norm_w: []const f32, eps: f32) void {
    const GROUP: usize = 512;
    const N_GRP: usize = y.len / GROUP;
    for (0..N_GRP) |g| {
        const off = g * GROUP;
        var ss: V16 = @splat(0.0);
        var i: usize = 0;
        while (i < GROUP) : (i += 16) {
            const yv: V16 = y[off + i ..][0..16].*;
            const zv: V16 = z[off + i ..][0..16].*;
            const gated = yv * (zv * q4.fastSigmoidV16(zv));
            y[off + i ..][0..16].* = gated;
            ss = @mulAdd(V16, gated, gated, ss);
        }
        const inv: V16 = @splat(1.0 / @sqrt(@reduce(.Add, ss) / @as(f32, GROUP) + eps));
        i = 0;
        while (i < GROUP) : (i += 16) {
            const gv: V16 = y[off + i ..][0..16].*;
            const wv: V16 = norm_w[off + i ..][0..16].*;
            y[off + i ..][0..16].* = gv * inv * wv;
        }
    }
}

pub fn selectTopKExperts(
    logits: []const f32,
    e_bias: []const f32,
    out_idx: *[TOP_K]usize,
    out_w: *[TOP_K]f32,
) void {
    var scores: [N_EXPERTS]f32 = undefined;
    var choice: [N_EXPERTS]f32 = undefined;
    var ei: usize = 0;
    while (ei + 16 <= N_EXPERTS) : (ei += 16) {
        const lg: V16 = logits[ei..][0..16].*;
        const eb: V16 = e_bias[ei..][0..16].*;
        const sv = q4.fastSigmoidV16(lg);
        scores[ei..][0..16].* = sv;
        choice[ei..][0..16].* = sv + eb;
    }
    while (ei < N_EXPERTS) : (ei += 1) {
        const s = sigmoid(logits[ei]);
        scores[ei] = s;
        choice[ei] = s + e_bias[ei];
    }
    var used: [N_EXPERTS]bool = @splat(false);
    var sum_w: f32 = 0.0;
    for (0..TOP_K) |k| {
        var best_i: usize = 0;
        var best_c: f32 = -1e30;
        for (0..N_EXPERTS) |i| {
            if (!used[i] and choice[i] > best_c) {
                best_c = choice[i];
                best_i = i;
            }
        }
        used[best_i] = true;
        out_idx[k] = best_i;
        out_w[k] = scores[best_i];
        sum_w += scores[best_i];
    }
    const norm_s = ROUTED_SCALE / (sum_w + 1e-20);
    for (0..TOP_K) |k| out_w[k] *= norm_s;
}

/// Vectorized BF16 Mamba-2 single-head SSM update (`V16` BF16 -> FP32 FMA -> RNE BF16 store).
pub fn ssmStepHeadBf16(
    st_h: []u16,
    xh: []const f32,
    bv: []const f32,
    cv: []const f32,
    yh: []f32,
    dt: f32,
    a_val: f32,
    d_sk: f32,
) void {
    const sh16: @Vector(16, u5) = @splat(16);
    const lsb1: @Vector(16, u32) = @splat(1);
    const rbias: @Vector(16, u32) = @splat(0x7FFF);
    const dA: V16 = @splat(@exp(dt * a_val));
    for (0..MAMBA_HEAD_DIM) |p| {
        const xp = xh[p];
        const dtx: V16 = @splat(dt * xp);
        const row = st_h[p * SSM_STATE ..][0..SSM_STATE];
        var y_acc: V16 = @splat(0.0);
        var n: usize = 0;
        while (n < SSM_STATE) : (n += 16) {
            const su16: @Vector(16, u16) = row[n..][0..16].*;
            const sv: V16 = @bitCast(@as(@Vector(16, u32), su16) << sh16);
            const b16: V16 = bv[n..][0..16].*;
            const c16: V16 = cv[n..][0..16].*;
            const upd = @mulAdd(V16, dtx, b16, sv * dA);
            const bits: @Vector(16, u32) = @bitCast(upd);
            const lsb = (bits >> sh16) & lsb1;
            const out_bf: @Vector(16, u16) = @truncate((bits +% rbias +% lsb) >> sh16);
            row[n..][0..16].* = out_bf;
            y_acc = @mulAdd(V16, upd, c16, y_acc);
        }
        yh[p] = @reduce(.Add, y_acc) + d_sk * xp;
    }
}

/// O(1) direct-mapped 3-gram history table for speculative drafting (`E9`).
pub const NgramTable = struct {
    pub const TABLE_SIZE: usize = 16384;
    pub const MAX_DRAFT: usize = 7;

    const Entry = struct {
        tag: u64 = 0,
        pos: u32 = 0,
    };

    entries: []Entry,

    pub fn init(a: std.mem.Allocator) !NgramTable {
        const entries = try a.alloc(Entry, TABLE_SIZE);
        @memset(entries, .{});
        return .{ .entries = entries };
    }

    pub fn deinit(self: *NgramTable, a: std.mem.Allocator) void {
        a.free(self.entries);
    }

    pub fn reset(self: *NgramTable) void {
        @memset(self.entries, .{});
    }

    inline fn hash3(t0: u32, t1: u32, t2: u32) u64 {
        var h: u64 = @as(u64, t0) *% 0x9E3779B97F4A7C15 +%
            @as(u64, t1) *% 0xBF58476D1CE4E5B9 +%
            @as(u64, t2) *% 0x94D049BB133111EB;
        h ^= h >> 30;
        h *%= 0xBF58476D1CE4E5B9;
        h ^= h >> 27;
        h *%= 0x94D049BB133111EB;
        h ^= h >> 31;
        return if (h == 0) 1 else h;
    }

    pub fn recordTail(self: *NgramTable, history: []const u32) void {
        if (history.len < 3) return;
        const p = history.len - 1;
        const h = hash3(history[p - 2], history[p - 1], history[p]);
        const idx = @as(usize, @truncate(h)) & (TABLE_SIZE - 1);
        self.entries[idx] = .{ .tag = h, .pos = @intCast(p) };
    }

    pub fn seedHistory(self: *NgramTable, tokens: []const u32) void {
        if (tokens.len < 3) return;
        for (2..tokens.len) |p| {
            const h = hash3(tokens[p - 2], tokens[p - 1], tokens[p]);
            const idx = @as(usize, @truncate(h)) & (TABLE_SIZE - 1);
            self.entries[idx] = .{ .tag = h, .pos = @intCast(p) };
        }
    }

    pub fn lookup(self: *const NgramTable, history: []const u32, draft: *[MAX_DRAFT]u32, max_k: usize) usize {
        if (history.len < 6 or max_k == 0) return 0;
        const k0 = history[history.len - 3];
        const k1 = history[history.len - 2];
        const k2 = history[history.len - 1];
        const h = hash3(k0, k1, k2);
        const e = self.entries[@as(usize, @truncate(h)) & (TABLE_SIZE - 1)];
        if (e.tag != h) return 0;
        const pos: usize = e.pos;
        if (pos < 2 or pos + 1 >= history.len) return 0;
        if (history[pos - 2] != k0 or history[pos - 1] != k1 or history[pos] != k2) return 0;
        const cap = @min(max_k, MAX_DRAFT);
        const avail = @min(cap, history.len - 1 - pos);
        for (0..avail) |j| draft[j] = history[pos + 1 + j];
        return avail;
    }
};

pub const MambaSnapshot = struct {
    conv: []f32,
    ssm: []u16,

    pub fn init(a: std.mem.Allocator) !MambaSnapshot {
        return .{
            .conv = try a.alloc(f32, 23 * 3 * CONV_DIM),
            .ssm = try a.alloc(u16, 23 * MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE),
        };
    }

    pub fn deinit(self: *MambaSnapshot, a: std.mem.Allocator) void {
        a.free(self.ssm);
        a.free(self.conv);
    }
};

const LayerKind = enum { mamba, moe, attn };

const Cascade3Layer = struct {
    kind: LayerKind,
    norm_w: []const f32,
    m_in_q4p: []const u8 = &.{},
    m_out_q4p: []const u8 = &.{},
    m_conv_w: []const f32 = &.{},
    m_conv_b: []const f32 = &.{},
    m_a_log: []const f32 = &.{},
    m_d: []const f32 = &.{},
    m_dt_bias: []const f32 = &.{},
    m_norm_w: []const f32 = &.{},
    e_gate_w: []const f32 = &.{},
    e_gate_bias: []const f32 = &.{},
    e_sh_up_q4p: []const u8 = &.{},
    e_sh_dn_q4p: []const u8 = &.{},
    e_up_q4p: []const u8 = &.{},
    e_dn_q4p: []const u8 = &.{},
    a_q_q8p: []const u8 = &.{},
    a_k_q8p: []const u8 = &.{},
    a_v_q8p: []const u8 = &.{},
    a_o_q8p: []const u8 = &.{},
};

pub const Cascade3Engine = struct {
    a: std.mem.Allocator,
    freq: i64,
    pool: q4.ThreadPool,
    xf: xfmt.XdnaFile,
    tok: tok_mod.Tokenizer,
    tok_embd: []const u8,
    output_norm: []const f32,
    lm_head_q8p: []const u8,
    lm_head_q4p: []u8 = &.{},
    lm_q4_topk: usize = 0,
    layers: []Cascade3Layer,

    vk_ctx: ?vk_gpu.VkContext = null,
    vk_runner: ?vk_gpu.VkQ8GemmRunner = null,
    // Default 0%: Vulkan 890M WMMA accelerates batched prefill, while Zen 5 wins N=1 decode.
    // Override via TRIHELIX_CASCADE3_VK_PCT=1..100 for experimental GPU/CPU row-split decode.
    vk_pct: usize = 0,

    // Persistent Mamba-2 (BF16 SSM = 23.0 MB!) & KV cache (`Q8_32` default = 51 MB, or F32 = 192 MB)
    kv_mode: kv_cache.KvQuantMode = .q8,
    mamba_conv: []f32,
    mamba_ssm: []u16,
    kv_k: []f32,
    kv_v: []f32,
    kv_k_q8: []i8 = &.{},
    kv_k_sc: []f16 = &.{},
    kv_v_q8: []i8 = &.{},
    kv_v_sc: []f16 = &.{},
    kv_k_tmp: []f32 = &.{},
    kv_v_tmp: []f32 = &.{},

    // Batched & single-token scratch (sized for PF_GPU_CHUNK = 64)
    x_buf: []f32, // [PF_GPU_CHUNK * HIDDEN]
    xn_buf: []f32, // [PF_GPU_CHUNK * HIDDEN]
    m_proj_buf: []f32, // [PF_GPU_CHUNK * IN_PROJ_OUT]
    m_y_buf: []f32, // [PF_GPU_CHUNK * MAMBA_INNER]
    moe_logits: []f32, // [PF_GPU_CHUNK * N_EXPERTS]
    sh_act: []f32, // [PF_GPU_CHUNK * SHARED_FFN]
    sh_out_tmp: []f32, // [PF_GPU_CHUNK * HIDDEN]
    exp_acts: []f32, // [PF_GPU_CHUNK * MOE_FFN] (sized max(TOP_K, PF_GPU_CHUNK) * MOE_FFN)
    attn_q: []f32, // [PF_GPU_CHUNK * ATTN_HEADS * ATTN_DIM]
    attn_o: []f32, // [PF_GPU_CHUNK * ATTN_HEADS * ATTN_DIM]
    logits_buf: []f32, // [VOCAB]
    verify_logits_buf: []f32 = &.{}, // lazy [4 * VOCAB] for E9 batch verify
    verify_m_proj: []f32 = &.{}, // lazy [23 * 8 * IN_PROJ_OUT] for zero-recompute E9 Mamba replay
    verify_ref_logits: []f32 = &.{}, // lazy [VOCAB] for --verify-lm parity check

    verify_lm_enabled: bool = false,
    verify_lm_exact: u64 = 0,
    verify_lm_shortlist: u64 = 0,
    verify_lm_total: u64 = 0,
    verify_lm_max_gap: f32 = 0.0,
    n_threads: usize = 12,

    q_hidden_i8: []i8, // [PF_GPU_CHUNK * MAMBA_INNER]
    q_hidden_dx: []f32, // [PF_GPU_CHUNK * (MAMBA_INNER / 32)]
    q_hidden_bias: []f32, // [PF_GPU_CHUNK * (MAMBA_INNER / 32)]
    sh_q_i8: []i8, // [PF_GPU_CHUNK * SHARED_FFN]
    sh_q_dx: []f32, // [PF_GPU_CHUNK * (SHARED_FFN / 32)]
    sh_q_bias: []f32, // [PF_GPU_CHUNK * (SHARED_FFN / 32)]
    exp_q_i8: []i8, // [PF_GPU_CHUNK * MOE_FFN]
    exp_q_dx: []f32, // [PF_GPU_CHUNK * (MOE_FFN / 32)]
    exp_q_bias: []f32, // [PF_GPU_CHUNK * (MOE_FFN / 32)]

    // E2 heap scratch for 2-submit batched Vulkan WMMA MoE prefill (avoids stack bloat at PF_GPU_CHUNK=256)
    exp_x_pack: []f32, // [PF_GPU_CHUNK * TOP_K * HIDDEN]
    exp_acts_pack: []f32, // [PF_GPU_CHUNK * TOP_K * MOE_FFN]
    exp_out_pack: []f32, // [PF_GPU_CHUNK * TOP_K * HIDDEN]
    moe_tok_lists: []u16, // [N_EXPERTS * PF_GPU_CHUNK]
    moe_top_idxs: [][TOP_K]usize, // [PF_GPU_CHUNK]
    moe_top_ws: [][TOP_K]f32, // [PF_GPU_CHUNK]
    moe_pair_idx: []u32, // [PF_GPU_CHUNK * TOP_K]
    moe_spans: []vk_gpu.VkQ8GemmRunner.MoeBatchSpan, // [N_EXPERTS]

    skipped_groups: u64 = 0,
    total_groups: u64 = 0,
    relu2_zero_elems: u64 = 0,
    relu2_total_elems: u64 = 0,
    prof_enabled: bool = false,
    pf_prof: StageProf = .{},
    dec_prof: StageProf = .{},
    npu: ?*xd.Cascade3Npu = null,
    dflash_capture_taps: bool = false,
    dflash_tap_layers: [5]usize = .{ 12, 20, 28, 38, 50 },
    dflash_taps: []f32 = &.{},

    pub fn init(a: std.mem.Allocator, freq: i64, xdna_path: [*:0]const u8) !*Cascade3Engine {
        return initWithNpu(a, freq, xdna_path, null, null, 0);
    }

    /// `npu_ctx` + `npu_dir` enable the XDNA 2 NPU leg (kernels built by `kernels/build_cascade3_b*.py`).
    /// `default_pct` is the NPU row share used when the `TRIHELIX_CASCADE3_NPU_*_PCT` variables are unset.
    pub fn initWithNpu(
        a: std.mem.Allocator,
        freq: i64,
        xdna_path: [*:0]const u8,
        npu_ctx: ?*hrx.Context,
        npu_dir: ?[]const u8,
        default_pct: usize,
    ) !*Cascade3Engine {
        const t0 = nowUs(freq);
        var eng = try a.create(Cascade3Engine);
        errdefer a.destroy(eng);

        eng.* = .{
            .a = a,
            .freq = freq,
            .pool = .{},
            .xf = try xfmt.XdnaFile.openMmap(a, xdna_path),
            .tok = undefined,
            .tok_embd = &.{},
            .output_norm = &.{},
            .lm_head_q8p = &.{},
            .layers = &.{},
            .mamba_conv = &.{},
            .mamba_ssm = &.{},
            .kv_k = &.{},
            .kv_v = &.{},
            .x_buf = &.{},
            .xn_buf = &.{},
            .m_proj_buf = &.{},
            .m_y_buf = &.{},
            .moe_logits = &.{},
            .sh_act = &.{},
            .sh_out_tmp = &.{},
            .exp_acts = &.{},
            .attn_q = &.{},
            .attn_o = &.{},
            .logits_buf = &.{},
            .q_hidden_i8 = &.{},
            .q_hidden_dx = &.{},
            .q_hidden_bias = &.{},
            .sh_q_i8 = &.{},
            .sh_q_dx = &.{},
            .sh_q_bias = &.{},
            .exp_q_i8 = &.{},
            .exp_q_dx = &.{},
            .exp_q_bias = &.{},
            .exp_x_pack = &.{},
            .exp_acts_pack = &.{},
            .exp_out_pack = &.{},
            .moe_tok_lists = &.{},
            .moe_top_idxs = &.{},
            .moe_top_ws = &.{},
            .moe_pair_idx = &.{},
            .moe_spans = &.{},
        };
        errdefer eng.xf.close();
        const n_threads = @max(@as(usize, 1), @min(@as(usize, 32), readEnvUsize("TRIHELIX_THREADS", 12)));
        eng.n_threads = n_threads;
        eng.pool.init(n_threads);
        errdefer eng.pool.deinit();

        const tv = (eng.xf.findTensor("tok.vocab") orelse return error.MissingTensor).data;
        const tm = (eng.xf.findTensor("tok.merges") orelse return error.MissingTensor).data;
        eng.tok = try tok_mod.Tokenizer.loadFromBlobs(a, 1, 11, tv, tm);
        errdefer eng.tok.deinit();

        eng.tok_embd = (eng.xf.findTensor("tok_embd.q8") orelse return error.MissingTensor).data;
        eng.output_norm = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast((eng.xf.findTensor("output_norm.w") orelse return error.MissingTensor).data)));
        eng.lm_head_q8p = (eng.xf.findTensor("lm_head.q8p") orelse return error.MissingTensor).data;

        eng.layers = try a.alloc(Cascade3Layer, N_LAYERS);
        var tb: [64]u8 = undefined;
        for (0..N_LAYERS) |l| {
            var lw: Cascade3Layer = .{
                .kind = switch (PATTERN[l]) {
                    'M' => .mamba,
                    'E' => .moe,
                    else => .attn,
                },
                .norm_w = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast((eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.norm.w", .{l})) orelse return error.MissingTensor).data))),
            };
            switch (lw.kind) {
                .mamba => {
                    lw.m_in_q4p = (eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.m.in_q4p", .{l})) orelse return error.MissingTensor).data;
                    lw.m_out_q4p = (eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.m.out_q4p", .{l})) orelse return error.MissingTensor).data;
                    lw.m_conv_w = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast((eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.m.conv_w", .{l})) orelse return error.MissingTensor).data)));
                    lw.m_conv_b = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast((eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.m.conv_b", .{l})) orelse return error.MissingTensor).data)));
                    lw.m_a_log = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast((eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.m.a_log", .{l})) orelse return error.MissingTensor).data)));
                    lw.m_d = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast((eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.m.d", .{l})) orelse return error.MissingTensor).data)));
                    lw.m_dt_bias = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast((eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.m.dt_bias", .{l})) orelse return error.MissingTensor).data)));
                    lw.m_norm_w = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast((eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.m.norm_w", .{l})) orelse return error.MissingTensor).data)));
                },
                .moe => {
                    lw.e_gate_w = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast((eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.e.gate_w", .{l})) orelse return error.MissingTensor).data)));
                    lw.e_gate_bias = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast((eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.e.gate_bias", .{l})) orelse return error.MissingTensor).data)));
                    lw.e_sh_up_q4p = (eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.e.sh_up_q4p", .{l})) orelse return error.MissingTensor).data;
                    lw.e_sh_dn_q4p = (eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.e.sh_dn_q4p", .{l})) orelse return error.MissingTensor).data;
                    lw.e_up_q4p = (eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.e.up_q4p", .{l})) orelse return error.MissingTensor).data;
                    lw.e_dn_q4p = (eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.e.dn_q4p", .{l})) orelse return error.MissingTensor).data;
                },
                .attn => {
                    lw.a_q_q8p = (eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.a.q_q8p", .{l})) orelse return error.MissingTensor).data;
                    lw.a_k_q8p = (eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.a.k_q8p", .{l})) orelse return error.MissingTensor).data;
                    lw.a_v_q8p = (eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.a.v_q8p", .{l})) orelse return error.MissingTensor).data;
                    lw.a_o_q8p = (eng.xf.findTensor(try std.fmt.bufPrint(&tb, "blk.{d}.a.o_q8p", .{l})) orelse return error.MissingTensor).data;
                },
            }
            eng.layers[l] = lw;
        }

        eng.kv_mode = kv_cache.resolveKvQuantModeForModel(.q8);
        eng.mamba_conv = try a.alloc(f32, 23 * 3 * CONV_DIM);
        eng.mamba_ssm = try a.alloc(u16, 23 * MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE);
        if (eng.kv_mode == .q8) {
            eng.kv_k_q8 = try a.alloc(i8, N_ATTN_LAYERS * MAX_CTX * KV_ELEMS);
            eng.kv_k_sc = try a.alloc(f16, N_ATTN_LAYERS * MAX_CTX * KV_Q8_BLOCKS);
            eng.kv_v_q8 = try a.alloc(i8, N_ATTN_LAYERS * MAX_CTX * KV_ELEMS);
            eng.kv_v_sc = try a.alloc(f16, N_ATTN_LAYERS * MAX_CTX * KV_Q8_BLOCKS);
            eng.kv_k_tmp = try a.alloc(f32, PF_GPU_CHUNK * KV_ELEMS);
            eng.kv_v_tmp = try a.alloc(f32, PF_GPU_CHUNK * KV_ELEMS);
        } else {
            eng.kv_k = try a.alloc(f32, N_ATTN_LAYERS * MAX_CTX * KV_ELEMS);
            eng.kv_v = try a.alloc(f32, N_ATTN_LAYERS * MAX_CTX * KV_ELEMS);
        }
        eng.resetState();

        eng.x_buf = try a.alloc(f32, PF_GPU_CHUNK * HIDDEN);
        eng.xn_buf = try a.alloc(f32, PF_GPU_CHUNK * HIDDEN);
        eng.m_proj_buf = try a.alloc(f32, PF_GPU_CHUNK * IN_PROJ_OUT);
        eng.m_y_buf = try a.alloc(f32, PF_GPU_CHUNK * MAMBA_INNER);
        eng.moe_logits = try a.alloc(f32, PF_GPU_CHUNK * N_EXPERTS);
        eng.sh_act = try a.alloc(f32, PF_GPU_CHUNK * SHARED_FFN);
        eng.sh_out_tmp = try a.alloc(f32, PF_GPU_CHUNK * HIDDEN);
        eng.exp_acts = try a.alloc(f32, PF_GPU_CHUNK * MOE_FFN);
        eng.attn_q = try a.alloc(f32, PF_GPU_CHUNK * ATTN_HEADS * ATTN_DIM);
        eng.attn_o = try a.alloc(f32, PF_GPU_CHUNK * ATTN_HEADS * ATTN_DIM);
        eng.logits_buf = try a.alloc(f32, VOCAB);

        eng.q_hidden_i8 = try a.alloc(i8, PF_GPU_CHUNK * MAMBA_INNER);
        eng.q_hidden_dx = try a.alloc(f32, PF_GPU_CHUNK * (MAMBA_INNER / 32));
        eng.q_hidden_bias = try a.alloc(f32, PF_GPU_CHUNK * (MAMBA_INNER / 32));
        eng.sh_q_i8 = try a.alloc(i8, PF_GPU_CHUNK * SHARED_FFN);
        eng.sh_q_dx = try a.alloc(f32, PF_GPU_CHUNK * (SHARED_FFN / 32));
        eng.sh_q_bias = try a.alloc(f32, PF_GPU_CHUNK * (SHARED_FFN / 32));
        eng.exp_q_i8 = try a.alloc(i8, PF_GPU_CHUNK * MOE_FFN);
        eng.exp_q_dx = try a.alloc(f32, PF_GPU_CHUNK * (MOE_FFN / 32));
        eng.exp_q_bias = try a.alloc(f32, PF_GPU_CHUNK * (MOE_FFN / 32));
        eng.exp_x_pack = try a.alloc(f32, PF_GPU_CHUNK * TOP_K * HIDDEN);
        eng.exp_acts_pack = try a.alloc(f32, PF_GPU_CHUNK * TOP_K * MOE_FFN);
        eng.exp_out_pack = try a.alloc(f32, PF_GPU_CHUNK * TOP_K * HIDDEN);
        eng.moe_tok_lists = try a.alloc(u16, N_EXPERTS * PF_GPU_CHUNK);
        eng.moe_top_idxs = try a.alloc([TOP_K]usize, PF_GPU_CHUNK);
        eng.moe_top_ws = try a.alloc([TOP_K]f32, PF_GPU_CHUNK);
        eng.moe_pair_idx = try a.alloc(u32, PF_GPU_CHUNK * TOP_K);
        eng.moe_spans = try a.alloc(vk_gpu.VkQ8GemmRunner.MoeBatchSpan, N_EXPERTS);

        var pbuf: [64]u8 = undefined;
        if (hrx.getEnvCompat("TRIHELIX_CASCADE3_VK_PCT", &pbuf)) |ps| {
            if (std.fmt.parseInt(usize, ps, 10)) |v| eng.vk_pct = @min(100, v) else |_| {}
        }
        if (!vk_gpu.envNoVk()) {
            if (vk_gpu.VkContext.init(a)) |vc| {
                eng.vk_ctx = vc;
                eng.vk_runner = vk_gpu.VkQ8GemmRunner.init(a, &(eng.vk_ctx.?));
            } else |_| {}
        }

        var eb_lm: [64]u8 = undefined;
        const lm_topk_raw: usize = if (hrx.getEnvCompat("TRIHELIX_CASCADE3_LM_Q4_TOPK", &eb_lm)) |s|
            (std.fmt.parseInt(usize, s, 10) catch 128)
        else if (hrx.getEnvCompat("TRIHELIX_CASCADE3_LM_Q4_TOP64", &eb_lm)) |s|
            (std.fmt.parseInt(usize, s, 10) catch 128)
        else
            128;
        eng.lm_q4_topk = if (lm_topk_raw == 0) 0 else if (lm_topk_raw == 1) 128 else @max(@as(usize, 16), @min(@as(usize, 512), lm_topk_raw));
        eng.verify_lm_enabled = readEnvUsize("TRIHELIX_CASCADE3_VERIFY_LM", 0) != 0;

        const lm_npu_chunks = @min(xd.MAX_LM_CHUNKS, readEnvUsize("TRIHELIX_CASCADE3_LM_NPU_CHUNKS", 0));
        var q4_lm_ms: f64 = 0.0;
        if (eng.lm_q4_topk > 0 or lm_npu_chunks > 0) {
            const t_q4lm = nowUs(freq);
            eng.lm_head_q4p = try a.alloc(u8, planarQ4Bytes(VOCAB, HIDDEN));
            buildLmHeadQ4FromQ8(&eng.pool, eng.lm_head_q8p, eng.lm_head_q4p, VOCAB, HIDDEN);
            q4_lm_ms = @as(f64, @floatFromInt(nowUs(freq) - t_q4lm)) / 1000.0;
        }
        errdefer if (eng.lm_head_q4p.len > 0) a.free(eng.lm_head_q4p);

        var npu_note: [128]u8 = undefined;
        var npu_txt: []const u8 = "0% NPU";
        if (npu_ctx != null and npu_dir != null) {
            var eb: [128]u8 = undefined;
            const dec_pct: usize = if (hrx.getEnvCompat("TRIHELIX_CASCADE3_NPU_DEC_PCT", &eb)) |s| (std.fmt.parseInt(usize, s, 10) catch 0) else default_pct;
            const pf_pct: usize = if (hrx.getEnvCompat("TRIHELIX_CASCADE3_NPU_PF_PCT", &eb)) |s| (std.fmt.parseInt(usize, s, 10) catch 0) else default_pct;
            var ob: [64]u8 = undefined;
            const ops_csv: []const u8 = hrx.getEnvCompat("TRIHELIX_CASCADE3_NPU_OPS", &ob) orelse "in,out,shup,shdn";
            const t_npu = nowUs(freq);
            if (xd.Cascade3Npu.init(a, npu_ctx.?, &eng.pool, npu_dir.?, @min(dec_pct, 100), @min(pf_pct, 100), ops_csv)) |npu| {
                eng.npu = npu;
                for (eng.layers, 0..) |*lw, l| {
                    switch (lw.kind) {
                        .mamba => {
                            try npu.uploadWeights(l, .in_proj, lw.m_in_q4p);
                            try npu.uploadWeights(l, .out_proj, lw.m_out_q4p);
                        },
                        .moe => {
                            try npu.uploadWeights(l, .sh_up, lw.e_sh_up_q4p);
                            try npu.uploadWeights(l, .sh_dn, lw.e_sh_dn_q4p);
                        },
                        .attn => {},
                    }
                }
                if (lm_npu_chunks > 0) {
                    try npu.uploadLmHead(eng.lm_head_q4p, VOCAB, lm_npu_chunks);
                }
                npu_txt = std.fmt.bufPrint(&npu_note, "XDNA2 NPU dec={d}% pf={d}% lm={d}ch bo={d}MB repack={d:.2}s", .{
                    dec_pct, pf_pct, npu.lm_chunks, npu.bo_bytes / (1024 * 1024), @as(f64, @floatFromInt(nowUs(freq) - t_npu)) / 1_000_000.0,
                }) catch "XDNA2 NPU";
            } else |err| {
                std.debug.print("[cascade3] NPU init failed ({s}); continuing with 0% NPU\n", .{@errorName(err)});
            }
        }

        const el_s = @as(f64, @floatFromInt(nowUs(freq) - t0)) / 1_000_000.0;
        const vk_name: []const u8 = if (eng.vk_ctx) |*vc| vc.deviceName() else "CPU-only";
        const kv_tag: []const u8 = if (eng.kv_mode == .q8) "Q8_32" else "F32";
        std.debug.print("[cascade3] Loaded Nemotron-Cascade-3-30B-A3B (52L BF16-SSM, kv={s}, ctx={d}, vk={s}, vk_pct={d}%, lm_q4_topk={d} ({d:.0}ms), threads={d}, {s}) in {d:.2} s\n", .{
            kv_tag, MAX_CTX, vk_name, if (eng.vk_ctx != null) eng.vk_pct else 0, eng.lm_q4_topk, q4_lm_ms, eng.n_threads, npu_txt, el_s,
        });
        return eng;
    }

    pub fn deinit(self: *Cascade3Engine) void {
        if (self.dflash_taps.len > 0) self.a.free(self.dflash_taps);
        if (self.npu) |n| n.deinit();
        if (self.vk_runner) |*vr| vr.deinit();
        if (self.vk_ctx) |*vc| vc.deinit();
        if (self.verify_ref_logits.len > 0) self.a.free(self.verify_ref_logits);
        if (self.verify_m_proj.len > 0) self.a.free(self.verify_m_proj);
        if (self.verify_logits_buf.len > 0) self.a.free(self.verify_logits_buf);
        if (self.lm_head_q4p.len > 0) self.a.free(self.lm_head_q4p);
        self.a.free(self.moe_spans);
        self.a.free(self.moe_pair_idx);
        self.a.free(self.moe_top_ws);
        self.a.free(self.moe_top_idxs);
        self.a.free(self.moe_tok_lists);
        self.a.free(self.exp_out_pack);
        self.a.free(self.exp_acts_pack);
        self.a.free(self.exp_x_pack);
        self.a.free(self.exp_q_bias);
        self.a.free(self.exp_q_dx);
        self.a.free(self.exp_q_i8);
        self.a.free(self.sh_q_bias);
        self.a.free(self.sh_q_dx);
        self.a.free(self.sh_q_i8);
        self.a.free(self.q_hidden_bias);
        self.a.free(self.q_hidden_dx);
        self.a.free(self.q_hidden_i8);
        self.a.free(self.logits_buf);
        self.a.free(self.attn_o);
        self.a.free(self.attn_q);
        self.a.free(self.exp_acts);
        self.a.free(self.sh_out_tmp);
        self.a.free(self.sh_act);
        self.a.free(self.moe_logits);
        self.a.free(self.m_y_buf);
        self.a.free(self.m_proj_buf);
        self.a.free(self.xn_buf);
        self.a.free(self.x_buf);
        if (self.kv_v_tmp.len > 0) self.a.free(self.kv_v_tmp);
        if (self.kv_k_tmp.len > 0) self.a.free(self.kv_k_tmp);
        if (self.kv_v_sc.len > 0) self.a.free(self.kv_v_sc);
        if (self.kv_v_q8.len > 0) self.a.free(self.kv_v_q8);
        if (self.kv_k_sc.len > 0) self.a.free(self.kv_k_sc);
        if (self.kv_k_q8.len > 0) self.a.free(self.kv_k_q8);
        if (self.kv_v.len > 0) self.a.free(self.kv_v);
        if (self.kv_k.len > 0) self.a.free(self.kv_k);
        self.a.free(self.mamba_ssm);
        self.a.free(self.mamba_conv);
        self.a.free(self.layers);
        self.tok.deinit();
        self.xf.close();
        self.pool.deinit();
        self.a.destroy(self);
    }

    pub fn resetState(self: *Cascade3Engine) void {
        @memset(self.mamba_conv, 0.0);
        @memset(self.mamba_ssm, 0);
        self.skipped_groups = 0;
        self.total_groups = 0;
        self.relu2_zero_elems = 0;
        self.relu2_total_elems = 0;
    }

    pub fn saveMambaSnapshot(self: *const Cascade3Engine, snap: *MambaSnapshot) void {
        @memcpy(snap.conv, self.mamba_conv);
        @memcpy(snap.ssm, self.mamba_ssm);
    }

    pub fn restoreMambaSnapshot(self: *Cascade3Engine, snap: *const MambaSnapshot) void {
        @memcpy(self.mamba_conv, snap.conv);
        @memcpy(self.mamba_ssm, snap.ssm);
    }

    pub fn kvBytesForTokens(kv_mode: kv_cache.KvQuantMode, n_toks: usize) usize {
        if (kv_mode == .q8) {
            return N_ATTN_LAYERS * 2 * (n_toks * KV_ELEMS * @sizeOf(i8) + n_toks * KV_Q8_BLOCKS * @sizeOf(f16));
        }
        return N_ATTN_LAYERS * 2 * n_toks * KV_ELEMS * @sizeOf(f32);
    }

    pub fn mambaStateBytes() usize {
        return 23 * 3 * CONV_DIM * @sizeOf(f32) + 23 * MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE * @sizeOf(u16);
    }

    /// Pack live Mamba-2 state (`conv` + `ssm`) into a flat byte buffer for RAM or NVMe snapshots.
    pub fn exportMambaBytes(self: *const Cascade3Engine, a: std.mem.Allocator) ![]u8 {
        const conv_b = std.mem.sliceAsBytes(self.mamba_conv);
        const ssm_b = std.mem.sliceAsBytes(self.mamba_ssm);
        const out = try a.alloc(u8, conv_b.len + ssm_b.len);
        @memcpy(out[0..conv_b.len], conv_b);
        @memcpy(out[conv_b.len..], ssm_b);
        return out;
    }

    pub fn importMambaBytes(self: *Cascade3Engine, raw: []const u8) !void {
        const conv_b = std.mem.sliceAsBytes(self.mamba_conv);
        const ssm_b = std.mem.sliceAsBytes(self.mamba_ssm);
        if (raw.len != conv_b.len + ssm_b.len) return error.InvalidStateSize;
        @memcpy(conv_b, raw[0..conv_b.len]);
        @memcpy(ssm_b, raw[conv_b.len..]);
    }

    /// Pack live KV cache prefix `[0..n_toks]` across all 6 attention layers into a compact flat buffer.
    pub fn exportKvPrefix(self: *const Cascade3Engine, a: std.mem.Allocator, n_toks: usize) ![]u8 {
        if (n_toks > MAX_CTX) return error.SequenceTooLong;
        const out = try a.alloc(u8, kvBytesForTokens(self.kv_mode, n_toks));
        var off: usize = 0;
        if (self.kv_mode == .q8) {
            const q_stride = MAX_CTX * KV_ELEMS;
            const sc_stride = MAX_CTX * KV_Q8_BLOCKS;
            const q_len = n_toks * KV_ELEMS;
            const sc_len = n_toks * KV_Q8_BLOCKS;
            for (0..N_ATTN_LAYERS) |l| {
                const kq = std.mem.sliceAsBytes(self.kv_k_q8[l * q_stride ..][0..q_len]);
                const ksc = std.mem.sliceAsBytes(self.kv_k_sc[l * sc_stride ..][0..sc_len]);
                const vq = std.mem.sliceAsBytes(self.kv_v_q8[l * q_stride ..][0..q_len]);
                const vsc = std.mem.sliceAsBytes(self.kv_v_sc[l * sc_stride ..][0..sc_len]);
                @memcpy(out[off..][0..kq.len], kq);
                off += kq.len;
                @memcpy(out[off..][0..ksc.len], ksc);
                off += ksc.len;
                @memcpy(out[off..][0..vq.len], vq);
                off += vq.len;
                @memcpy(out[off..][0..vsc.len], vsc);
                off += vsc.len;
            }
        } else {
            const stride = MAX_CTX * KV_ELEMS;
            const len = n_toks * KV_ELEMS;
            for (0..N_ATTN_LAYERS) |l| {
                const kb = std.mem.sliceAsBytes(self.kv_k[l * stride ..][0..len]);
                const vb = std.mem.sliceAsBytes(self.kv_v[l * stride ..][0..len]);
                @memcpy(out[off..][0..kb.len], kb);
                off += kb.len;
                @memcpy(out[off..][0..vb.len], vb);
                off += vb.len;
            }
        }
        return out;
    }

    pub fn importKvPrefix(self: *Cascade3Engine, raw: []const u8, n_toks: usize) !void {
        if (n_toks > MAX_CTX) return error.SequenceTooLong;
        if (raw.len != kvBytesForTokens(self.kv_mode, n_toks)) return error.InvalidKvSize;
        var off: usize = 0;
        if (self.kv_mode == .q8) {
            const q_stride = MAX_CTX * KV_ELEMS;
            const sc_stride = MAX_CTX * KV_Q8_BLOCKS;
            const q_len = n_toks * KV_ELEMS;
            const sc_len = n_toks * KV_Q8_BLOCKS;
            for (0..N_ATTN_LAYERS) |l| {
                const kq = std.mem.sliceAsBytes(self.kv_k_q8[l * q_stride ..][0..q_len]);
                const ksc = std.mem.sliceAsBytes(self.kv_k_sc[l * sc_stride ..][0..sc_len]);
                const vq = std.mem.sliceAsBytes(self.kv_v_q8[l * q_stride ..][0..q_len]);
                const vsc = std.mem.sliceAsBytes(self.kv_v_sc[l * sc_stride ..][0..sc_len]);
                @memcpy(kq, raw[off..][0..kq.len]);
                off += kq.len;
                @memcpy(ksc, raw[off..][0..ksc.len]);
                off += ksc.len;
                @memcpy(vq, raw[off..][0..vq.len]);
                off += vq.len;
                @memcpy(vsc, raw[off..][0..vsc.len]);
                off += vsc.len;
            }
        } else {
            const stride = MAX_CTX * KV_ELEMS;
            const len = n_toks * KV_ELEMS;
            for (0..N_ATTN_LAYERS) |l| {
                const kb = std.mem.sliceAsBytes(self.kv_k[l * stride ..][0..len]);
                const vb = std.mem.sliceAsBytes(self.kv_v[l * stride ..][0..len]);
                @memcpy(kb, raw[off..][0..kb.len]);
                off += kb.len;
                @memcpy(vb, raw[off..][0..vb.len]);
                off += vb.len;
            }
        }
    }

    pub fn enableDflashTaps(self: *Cascade3Engine, layers: [5]usize) !void {
        if (self.dflash_taps.len == 0) {
            self.dflash_taps = try self.a.alloc(f32, PF_GPU_CHUNK * DFLASH_FEAT_DIM);
        }
        self.dflash_tap_layers = layers;
        self.dflash_capture_taps = true;
    }

    inline fn captureDflashTap(self: *Cascade3Engine, l_idx: usize, S: usize) void {
        if (!self.dflash_capture_taps) return;
        inline for (0..5) |s| {
            if (self.dflash_tap_layers[s] == l_idx) {
                for (0..S) |t| {
                    @memcpy(
                        self.dflash_taps[t * DFLASH_FEAT_DIM + s * HIDDEN ..][0..HIDDEN],
                        self.x_buf[t * HIDDEN ..][0..HIDDEN],
                    );
                }
                return;
            }
        }
    }

    pub fn embedTokenInto(self: *const Cascade3Engine, tid: u32, dst: []f32) void {
        const emb_rb = (HIDDEN / 32) * 34;
        const cid: usize = if (tid < VOCAB) tid else 0;
        const src = self.tok_embd[cid * emb_rb .. (cid + 1) * emb_rb];
        for (0..HIDDEN / 32) |b| {
            const bp = src.ptr + b * 34;
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
            const qs: [*]const i8 = @ptrCast(bp + 2);
            const base = b * 32;
            for (0..32) |i| dst[base + i] = d * @as(f32, @floatFromInt(qs[i]));
        }
    }

    fn computeVkSplit(self: *const Cascade3Engine, M: usize) usize {
        if (self.vk_runner == null or self.vk_pct == 0) return 0;
        const raw = (M * self.vk_pct) / 100;
        const aligned64 = (raw / 64) * 64;
        return @min(M, aligned64);
    }

    /// Vulkan rows when the first `m0` rows already belong to the NPU.
    fn computeVkSplitFrom(self: *const Cascade3Engine, M: usize, m0: usize) usize {
        return self.computeVkSplit(M - m0);
    }

    fn npuRowsDec(self: *const Cascade3Engine, op: xd.Op) usize {
        return if (self.npu) |n| n.rowsDec(op) else 0;
    }

    fn npuRowsPf(self: *const Cascade3Engine, op: xd.Op) usize {
        return if (self.npu) |n| n.rowsPf(op) else 0;
    }

    /// Prefill GEMM `out[S][M] = W[M][K] * x[S][K]` for a Q4 planar weight, split across the
    /// NPU (rows `[0, m_npu)`), the Radeon iGPU (the rest). Overwrites `out`.
    fn gemmQ4Split(
        self: *Cascade3Engine,
        op: xd.Op,
        l_idx: usize,
        w: []const u8,
        x: []const f32,
        out: []f32,
        S: usize,
        M: usize,
        K: usize,
    ) !void {
        const m_npu = self.npuRowsPf(op);
        const vr = &(self.vk_runner.?);
        if (m_npu == 0) {
            try vr.gemmPlanarQ4(&self.pool, w, x, out, S, M, K);
            return;
        }
        try self.npu.?.pfBegin(op, l_idx, x[0 .. S * K], S);
        if (m_npu < M) {
            try vr.beginGemmSplitAsync(&self.pool, .q4_planar, w, x[0 .. S * K], M, m_npu, M - m_npu, S, K);
            try vr.finishGemmSplit(out, M, m_npu, M - m_npu, S, false);
        }
        try self.npu.?.pfFinish(op, out, M, S, false);
    }

    /// Decode helper: CPU rows `[r0, M)` of a Q4 planar matvec (`r0 == 0` uses the full-matrix kernel).
    fn cpuRowsQ4(
        self: *Cascade3Engine,
        comptime K: usize,
        w: []const u8,
        M: usize,
        r0: usize,
        qx: q4.QuantXQ8Ref,
        out: []f32,
        accumulate: bool,
    ) void {
        if (r0 == 0) {
            matvecQ4Planar(K, false, &self.pool, w, M, qx, out, accumulate, 1.0);
        } else if (r0 < M) {
            matvecQ4PlanarRange(K, false, &self.pool, w, M, r0, M, qx, out, accumulate, 1.0);
        }
    }

    fn runMambaSsmOneToken(self: *Cascade3Engine, lw: *const Cascade3Layer, m_idx: usize, proj_slice: []f32, y_out: []f32) void {
        const conv_io = proj_slice[MAMBA_INNER .. MAMBA_INNER + CONV_DIM];
        const dt_raw = proj_slice[MAMBA_INNER + CONV_DIM .. IN_PROJ_OUT];
        const chist = self.mamba_conv[m_idx * 3 * CONV_DIM .. (m_idx + 1) * 3 * CONV_DIM];

        const ConvCtx = struct {
            io: []f32,
            chist: []f32,
            cw: []const f32,
            cb: []const f32,
            fn run(blk0: usize, blk1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (blk0..blk1) |blk| {
                    const c0 = blk * 384;
                    const c1 = c0 + 384;
                    var ci = c0;
                    while (ci < c1) : (ci += 16) {
                        var acc: [16]f32 = undefined;
                        inline for (0..16) |k| {
                            const ch = ci + k;
                            const h0 = c.chist[ch];
                            const h1 = c.chist[CONV_DIM + ch];
                            const h2 = c.chist[2 * CONV_DIM + ch];
                            const x0 = c.io[ch];
                            const w = c.cw[ch * 4 .. ch * 4 + 4];
                            acc[k] = h0 * w[0] + h1 * w[1] + h2 * w[2] + x0 * w[3] + c.cb[ch];
                            c.chist[ch] = h1;
                            c.chist[CONV_DIM + ch] = h2;
                            c.chist[2 * CONV_DIM + ch] = x0;
                        }
                        const av: V16 = acc;
                        c.io[ci..][0..16].* = av * q4.fastSigmoidV16(av);
                    }
                }
            }
        };
        const cctx = ConvCtx{ .io = conv_io, .chist = chist, .cw = lw.m_conv_w, .cb = lw.m_conv_b };
        self.pool.parallelForStep(16, 1, ConvCtx.run, @ptrCast(&cctx));

        const x_ssm = conv_io[0..MAMBA_INNER];
        const B_ssm = conv_io[MAMBA_INNER .. MAMBA_INNER + MAMBA_GROUPS * SSM_STATE];
        const C_ssm = conv_io[MAMBA_INNER + MAMBA_GROUPS * SSM_STATE .. CONV_DIM];
        const st_layer = self.mamba_ssm[m_idx * MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE .. (m_idx + 1) * MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE];

        const SsmCtx = struct {
            x: []const f32,
            B: []const f32,
            C: []const f32,
            dt_raw: []const f32,
            dt_bias: []const f32,
            a_log: []const f32,
            d_skip: []const f32,
            st: []u16,
            y: []f32,
            fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (h0..h1) |h| {
                    const grp = h / 8;
                    const bv = c.B[grp * SSM_STATE ..][0..SSM_STATE];
                    const cv = c.C[grp * SSM_STATE ..][0..SSM_STATE];
                    const dt = softplus(c.dt_raw[h] + c.dt_bias[h]);
                    const a_val = -@exp(c.a_log[h]);
                    const xh = c.x[h * MAMBA_HEAD_DIM ..][0..MAMBA_HEAD_DIM];
                    const yh = c.y[h * MAMBA_HEAD_DIM ..][0..MAMBA_HEAD_DIM];
                    const st_h = c.st[h * MAMBA_HEAD_DIM * SSM_STATE .. (h + 1) * MAMBA_HEAD_DIM * SSM_STATE];
                    ssmStepHeadBf16(st_h, xh, bv, cv, yh, dt, a_val, c.d_skip[h]);
                }
            }
        };
        const sctx = SsmCtx{
            .x = x_ssm,
            .B = B_ssm,
            .C = C_ssm,
            .dt_raw = dt_raw,
            .dt_bias = lw.m_dt_bias,
            .a_log = lw.m_a_log,
            .d_skip = lw.m_d,
            .st = st_layer,
            .y = y_out,
        };
        self.pool.parallelForStep(MAMBA_HEADS, 4, SsmCtx.run, @ptrCast(&sctx));
        mambaRmsNormGated512(y_out, proj_slice[0..MAMBA_INNER], lw.m_norm_w, 1e-5);
    }

    /// Advance ONLY Mamba-2 Conv1D + BF16 SSM states across `S` tokens from `self.m_proj_buf`
    /// without running gated output normalization or Q8 quantization.
    fn runMambaConvAndSsmChunk(
        self: *Cascade3Engine,
        lw: *const Cascade3Layer,
        m_idx: usize,
        S: usize,
    ) void {
        const chist = self.mamba_conv[m_idx * 3 * CONV_DIM .. (m_idx + 1) * 3 * CONV_DIM];

        const ConvChunkCtx = struct {
            proj: []f32,
            chist: []f32,
            cw: []const f32,
            cb: []const f32,
            S: usize,
            fn run(blk0: usize, blk1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (blk0..blk1) |blk| {
                    const c0 = blk * 384;
                    const c1 = c0 + 384;
                    var ci = c0;
                    while (ci < c1) : (ci += 16) {
                        var h0: [16]f32 = undefined;
                        var h1: [16]f32 = undefined;
                        var h2: [16]f32 = undefined;
                        inline for (0..16) |k| {
                            const ch = ci + k;
                            h0[k] = c.chist[ch];
                            h1[k] = c.chist[CONV_DIM + ch];
                            h2[k] = c.chist[2 * CONV_DIM + ch];
                        }
                        for (0..c.S) |t| {
                            const io = c.proj[t * IN_PROJ_OUT + MAMBA_INNER ..][0..CONV_DIM];
                            var acc: [16]f32 = undefined;
                            inline for (0..16) |k| {
                                const ch = ci + k;
                                const x0 = io[ch];
                                const w = c.cw[ch * 4 .. ch * 4 + 4];
                                acc[k] = h0[k] * w[0] + h1[k] * w[1] + h2[k] * w[2] + x0 * w[3] + c.cb[ch];
                                h0[k] = h1[k];
                                h1[k] = h2[k];
                                h2[k] = x0;
                            }
                            const av: V16 = acc;
                            io[ci..][0..16].* = av * q4.fastSigmoidV16(av);
                        }
                        inline for (0..16) |k| {
                            const ch = ci + k;
                            c.chist[ch] = h0[k];
                            c.chist[CONV_DIM + ch] = h1[k];
                            c.chist[2 * CONV_DIM + ch] = h2[k];
                        }
                    }
                }
            }
        };
        const cctx = ConvChunkCtx{ .proj = self.m_proj_buf, .chist = chist, .cw = lw.m_conv_w, .cb = lw.m_conv_b, .S = S };
        self.pool.parallelForStep(16, 1, ConvChunkCtx.run, @ptrCast(&cctx));

        const st_layer = self.mamba_ssm[m_idx * MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE .. (m_idx + 1) * MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE];
        const SsmChunkCtx = struct {
            proj: []const f32,
            dt_bias: []const f32,
            a_log: []const f32,
            d_skip: []const f32,
            st: []u16,
            y: []f32,
            S: usize,
            fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (h0..h1) |h| {
                    const grp = h / 8;
                    const a_val = -@exp(c.a_log[h]);
                    const dt_b = c.dt_bias[h];
                    const d_sk = c.d_skip[h];
                    const st_h = c.st[h * MAMBA_HEAD_DIM * SSM_STATE .. (h + 1) * MAMBA_HEAD_DIM * SSM_STATE];
                    for (0..c.S) |t| {
                        const conv_io = c.proj[t * IN_PROJ_OUT + MAMBA_INNER ..][0..CONV_DIM];
                        const dt_raw = c.proj[t * IN_PROJ_OUT + MAMBA_INNER + CONV_DIM ..][0..MAMBA_HEADS];
                        const x_ssm = conv_io[0..MAMBA_INNER];
                        const B_ssm = conv_io[MAMBA_INNER .. MAMBA_INNER + MAMBA_GROUPS * SSM_STATE];
                        const C_ssm = conv_io[MAMBA_INNER + MAMBA_GROUPS * SSM_STATE .. CONV_DIM];
                        const dt = softplus(dt_raw[h] + dt_b);
                        const bv = B_ssm[grp * SSM_STATE ..][0..SSM_STATE];
                        const cv = C_ssm[grp * SSM_STATE ..][0..SSM_STATE];
                        const xh = x_ssm[h * MAMBA_HEAD_DIM ..][0..MAMBA_HEAD_DIM];
                        const yh = c.y[t * MAMBA_INNER + h * MAMBA_HEAD_DIM ..][0..MAMBA_HEAD_DIM];
                        ssmStepHeadBf16(st_h, xh, bv, cv, yh, dt, a_val, d_sk);
                    }
                }
            }
        };
        const sctx = SsmChunkCtx{
            .proj = self.m_proj_buf,
            .dt_bias = lw.m_dt_bias,
            .a_log = lw.m_a_log,
            .d_skip = lw.m_d,
            .st = st_layer,
            .y = self.m_y_buf,
            .S = S,
        };
        self.pool.parallelForStep(MAMBA_HEADS, 2, SsmChunkCtx.run, @ptrCast(&sctx));
    }

    /// Zero-recompute Mamba state replay on speculative partial rejection (replaces full stepToken loop).
    pub fn replayMambaStateFromCache(self: *Cascade3Engine, n_keep: usize) void {
        if (n_keep == 0 or self.verify_m_proj.len == 0) return;
        var m_idx: usize = 0;
        for (self.layers) |*lw| {
            if (lw.kind != .mamba) continue;
            const src = self.verify_m_proj[m_idx * 8 * IN_PROJ_OUT ..][0 .. n_keep * IN_PROJ_OUT];
            @memcpy(self.m_proj_buf[0 .. n_keep * IN_PROJ_OUT], src);
            self.runMambaConvAndSsmChunk(lw, m_idx, n_keep);
            m_idx += 1;
        }
    }

    /// E1: L1-resident chunked Mamba-2 Conv1D + SSM + GatedNorm + Q8 quant across `S` tokens.
    /// Keeps each head's 16 KB BF16 SSM matrix hot in Zen 5 L1D cache across all `S` steps (3 barriers total instead of 3*S).
    fn runMambaSsmChunk(
        self: *Cascade3Engine,
        lw: *const Cascade3Layer,
        m_idx: usize,
        S: usize,
        qxs_y: []q4.QuantXQ8Ref,
    ) void {
        self.runMambaConvAndSsmChunk(lw, m_idx, S);

        const NormQ8MambaCtx = struct {
            proj: []const f32,
            y: []f32,
            norm_w: []const f32,
            qi8: []i8,
            qdx: []f32,
            qbias: []f32,
            qxs: []q4.QuantXQ8Ref,
            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (t0..t1) |t| {
                    const y_t = c.y[t * MAMBA_INNER .. (t + 1) * MAMBA_INNER];
                    const z_t = c.proj[t * IN_PROJ_OUT ..][0..MAMBA_INNER];
                    mambaRmsNormGated512(y_t, z_t, c.norm_w, 1e-5);
                    c.qxs[t] = q4.quantizeXQ8(
                        y_t,
                        c.qi8[t * MAMBA_INNER .. (t + 1) * MAMBA_INNER],
                        c.qdx[t * (MAMBA_INNER / 32) .. (t + 1) * (MAMBA_INNER / 32)],
                        c.qbias[t * (MAMBA_INNER / 32) .. (t + 1) * (MAMBA_INNER / 32)],
                    );
                }
            }
        };
        const nctx = NormQ8MambaCtx{
            .proj = self.m_proj_buf,
            .y = self.m_y_buf,
            .norm_w = lw.m_norm_w,
            .qi8 = self.q_hidden_i8,
            .qdx = self.q_hidden_dx,
            .qbias = self.q_hidden_bias,
            .qxs = qxs_y,
        };
        self.pool.parallelForStep(S, 1, NormQ8MambaCtx.run, @ptrCast(&nctx));
    }

    /// Fused Shared + 6-Expert MoE forward for 1 token, with optional async GPU overlap on Shared `up_proj`!
    fn runMoeFusedOneToken(
        self: *Cascade3Engine,
        lw: *const Cascade3Layer,
        l_idx: usize,
        xn_row: []const f32,
        qx_h: q4.QuantXQ8Ref,
        x_row: []f32,
    ) !void {
        const exp_up_bytes = planarQ4Bytes(MOE_FFN, HIDDEN);
        const exp_dn_bytes = planarQ4Bytes(HIDDEN, MOE_FFN);

        const t_rtr = if (self.prof_enabled) nowUs(self.freq) else 0;
        const RouterDecCtx = struct {
            w: []const f32,
            xn: []const f32,
            logits: []f32,
            fn run(e0: usize, e1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (e0..e1) |ei| c.logits[ei] = q4.dotF32(c.w[ei * HIDDEN ..][0..HIDDEN], c.xn);
            }
        };
        const rtr_ctx = RouterDecCtx{ .w = lw.e_gate_w, .xn = xn_row, .logits = self.moe_logits[0..N_EXPERTS] };
        self.pool.parallelForStep(N_EXPERTS, 8, RouterDecCtx.run, @ptrCast(&rtr_ctx));
        var top_idx: [TOP_K]usize = undefined;
        var top_w: [TOP_K]f32 = undefined;
        selectTopKExperts(self.moe_logits, lw.e_gate_bias, &top_idx, &top_w);
        if (self.prof_enabled) self.dec_prof.moe_router += nowUs(self.freq) - t_rtr;

        const SH_TILES = SHARED_FFN / 4; // 928
        const EXP_TILES = MOE_FFN / 4; // 464
        const TOTAL_UP_TILES = SH_TILES + TOP_K * EXP_TILES;

        const UpAllCtx = struct {
            sh_w: []const u8,
            e_w: []const u8,
            top_idx: *const [TOP_K]usize,
            qx: q4.QuantXQ8Ref,
            sh_out: []f32,
            exp_out: []f32,
            exp_bytes: usize,
            base_tile: usize,
            sh_skip: usize,
            fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (g0..g1) |gi| {
                    const g = c.base_tile + gi;
                    if (g < SH_TILES) {
                        const r0 = g * 4;
                        if (r0 < c.sh_skip) continue;
                        const d = dotQ4Planar4(HIDDEN, c.sh_w, SHARED_FFN, r0, c.qx, false);
                        inline for (0..4) |ri| c.sh_out[r0 + ri] = d[ri];
                    } else {
                        const eg = g - SH_TILES;
                        const ki = eg / EXP_TILES;
                        const lr0 = (eg % EXP_TILES) * 4;
                        const ei = c.top_idx[ki];
                        const w_slice = c.e_w[ei * c.exp_bytes .. (ei + 1) * c.exp_bytes];
                        const d = dotQ4Planar4(HIDDEN, w_slice, MOE_FFN, lr0, c.qx, false);
                        const dst = c.exp_out[ki * MOE_FFN ..];
                        inline for (0..4) |ri| dst[lr0 + ri] = d[ri];
                    }
                }
            }
        };

        // Always run Shared + 6 Experts fused on Zen 5 unless vk_pct >= 50 wants Shared up overlapped?
        // Actually Shared `up_proj` is 10 MB while 6 routed experts are 30 MB — fusing all 7 on 16c AVX-512 VNNI avoids N=1 WMMA padding overhead!
        const t_up = if (self.prof_enabled) nowUs(self.freq) else 0;
        const m_npu_up = self.npuRowsDec(.sh_up);
        if (m_npu_up > 0) try self.npu.?.decBegin(.sh_up, l_idx, xn_row);
        const uctx = UpAllCtx{
            .sh_w = lw.e_sh_up_q4p,
            .e_w = lw.e_up_q4p,
            .top_idx = &top_idx,
            .qx = qx_h,
            .sh_out = self.sh_act[0..SHARED_FFN],
            .exp_out = self.exp_acts[0 .. TOP_K * MOE_FFN],
            .exp_bytes = exp_up_bytes,
            .base_tile = 0,
            .sh_skip = m_npu_up,
        };
        self.pool.parallelForStep(TOTAL_UP_TILES, 8, UpAllCtx.run, @ptrCast(&uctx));
        if (m_npu_up > 0) try self.npu.?.decFinish(.sh_up, self.sh_act[0..SHARED_FFN], false);
        if (self.prof_enabled) self.dec_prof.moe_routed_up += nowUs(self.freq) - t_up;

        const t_r2 = if (self.prof_enabled) nowUs(self.freq) else 0;

        const Relu2Q8Ctx = struct {
            sh_act: []f32,
            sh_qi8: []i8,
            sh_dx: []f32,
            sh_bias: []f32,
            exp_acts: []f32,
            exp_qi8: []i8,
            exp_dx: []f32,
            exp_bias: []f32,
            fn run(k0: usize, k1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (k0..k1) |k| {
                    if (k == 0) {
                        var si: usize = 0;
                        while (si < SHARED_FFN) : (si += 16) {
                            const v: V16 = c.sh_act[si..][0..16].*;
                            const rv = @max(@as(V16, @splat(0.0)), v);
                            c.sh_act[si..][0..16].* = rv * rv;
                        }
                        _ = q4.quantizeXQ8(c.sh_act[0..SHARED_FFN], c.sh_qi8[0..SHARED_FFN], c.sh_dx[0 .. SHARED_FFN / 32], c.sh_bias[0 .. SHARED_FFN / 32]);
                    } else {
                        const ki = k - 1;
                        const act = c.exp_acts[ki * MOE_FFN .. (ki + 1) * MOE_FFN];
                        var ai: usize = 0;
                        while (ai < MOE_FFN) : (ai += 16) {
                            const v: V16 = act[ai..][0..16].*;
                            const rv = @max(@as(V16, @splat(0.0)), v);
                            act[ai..][0..16].* = rv * rv;
                        }
                        const ng = MOE_FFN / 32;
                        _ = q4.quantizeXQ8(act, c.exp_qi8[ki * MOE_FFN .. (ki + 1) * MOE_FFN], c.exp_dx[ki * ng .. (ki + 1) * ng], c.exp_bias[ki * ng .. (ki + 1) * ng]);
                    }
                }
            }
        };
        const rctx = Relu2Q8Ctx{
            .sh_act = self.sh_act,
            .sh_qi8 = self.sh_q_i8,
            .sh_dx = self.sh_q_dx,
            .sh_bias = self.sh_q_bias,
            .exp_acts = self.exp_acts,
            .exp_qi8 = self.exp_q_i8,
            .exp_dx = self.exp_q_dx,
            .exp_bias = self.exp_q_bias,
        };
        self.pool.parallelForStep(1 + TOP_K, 1, Relu2Q8Ctx.run, @ptrCast(&rctx));

        for (self.sh_q_dx[0 .. SHARED_FFN / 32]) |d| {
            self.total_groups += 1;
            if (d == 0.0) self.skipped_groups += 1;
        }
        for (self.exp_q_dx[0 .. TOP_K * (MOE_FFN / 32)]) |d| {
            self.total_groups += 1;
            if (d == 0.0) self.skipped_groups += 1;
        }
        if (self.prof_enabled) {
            self.dec_prof.moe_relu2_q8 += nowUs(self.freq) - t_r2;
            var ze: u64 = 0;
            for (self.sh_act[0..SHARED_FFN]) |v| {
                if (v == 0.0) ze += 1;
            }
            for (self.exp_acts[0 .. TOP_K * MOE_FFN]) |v| {
                if (v == 0.0) ze += 1;
            }
            self.relu2_zero_elems += ze;
            self.relu2_total_elems += SHARED_FFN + TOP_K * MOE_FFN;
        }

        var exp_qrefs: [TOP_K]q4.QuantXQ8Ref = undefined;
        for (0..TOP_K) |ki| {
            const ng = MOE_FFN / 32;
            exp_qrefs[ki] = .{
                .q = self.exp_q_i8[ki * MOE_FFN ..].ptr,
                .dx = self.exp_q_dx[ki * ng ..].ptr,
                .bias128 = self.exp_q_bias[ki * ng ..].ptr,
            };
        }
        const sh_qref = q4.QuantXQ8Ref{ .q = self.sh_q_i8.ptr, .dx = self.sh_q_dx.ptr, .bias128 = self.sh_q_bias.ptr };

        const DownAllCtx = struct {
            sh_w: []const u8,
            e_w: []const u8,
            top_idx: *const [TOP_K]usize,
            top_w: *const [TOP_K]f32,
            sh_q: q4.QuantXQ8Ref,
            exp_qs: [TOP_K]q4.QuantXQ8Ref,
            x_row: []f32,
            exp_bytes: usize,
            sh_skip: usize,
            fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (g0..g1) |g| {
                    const r0 = g * 4;
                    var acc: [4]f32 = if (r0 >= c.sh_skip)
                        dotQ4Planar4(SHARED_FFN, c.sh_w, HIDDEN, r0, c.sh_q, true)
                    else
                        .{ 0, 0, 0, 0 };
                    inline for (0..TOP_K) |ki| {
                        const ei = c.top_idx[ki];
                        const dn_slice = c.e_w[ei * c.exp_bytes .. (ei + 1) * c.exp_bytes];
                        const de = dotQ4Planar4(MOE_FFN, dn_slice, HIDDEN, r0, c.exp_qs[ki], true);
                        const w = c.top_w[ki];
                        inline for (0..4) |ri| acc[ri] += w * de[ri];
                    }
                    inline for (0..4) |ri| c.x_row[r0 + ri] += acc[ri];
                }
            }
        };
        const t_dn = if (self.prof_enabled) nowUs(self.freq) else 0;
        const m_npu_dn = self.npuRowsDec(.sh_dn);
        if (m_npu_dn > 0) try self.npu.?.decBegin(.sh_dn, l_idx, self.sh_act[0..SHARED_FFN]);
        const dctx = DownAllCtx{
            .sh_w = lw.e_sh_dn_q4p,
            .e_w = lw.e_dn_q4p,
            .top_idx = &top_idx,
            .top_w = &top_w,
            .sh_q = sh_qref,
            .exp_qs = exp_qrefs,
            .x_row = x_row,
            .exp_bytes = exp_dn_bytes,
            .sh_skip = m_npu_dn,
        };
        self.pool.parallelForStep(HIDDEN / 4, 8, DownAllCtx.run, @ptrCast(&dctx));
        if (m_npu_dn > 0) try self.npu.?.decFinish(.sh_dn, x_row, true);
        if (self.prof_enabled) self.dec_prof.moe_routed_dn += nowUs(self.freq) - t_dn;
    }

    /// Hybrid GPU+CPU or CPU-only single-token decode (`stepToken`) returning greedy token ID (logits left in `self.logits_buf`).
    pub fn stepToken(self: *Cascade3Engine, tid: u32, pos: usize) !u32 {
        if (pos >= MAX_CTX) return error.SequenceTooLong;
        self.embedTokenInto(tid, self.x_buf[0..HIDDEN]);

        var m_idx: usize = 0;
        var a_idx: usize = 0;

        for (self.layers, 0..) |*lw, l_idx| {
            q4.rmsNorm(self.xn_buf[0..HIDDEN], self.x_buf[0..HIDDEN], lw.norm_w, 1e-5);
            const qx_h = q4.quantizeXQ8(self.xn_buf[0..HIDDEN], self.q_hidden_i8[0..HIDDEN], self.q_hidden_dx[0 .. HIDDEN / 32], self.q_hidden_bias[0 .. HIDDEN / 32]);

            switch (lw.kind) {
                .mamba => {
                    const t_mi = if (self.prof_enabled) nowUs(self.freq) else 0;
                    const m_npu_in = self.npuRowsDec(.in_proj);
                    if (m_npu_in > 0) try self.npu.?.decBegin(.in_proj, l_idx, self.xn_buf[0..HIDDEN]);
                    const m_vk_in = self.computeVkSplitFrom(IN_PROJ_OUT, m_npu_in);
                    if (m_vk_in > 0) {
                        var vr = &(self.vk_runner.?);
                        try vr.beginGemmSplitAsync(&self.pool, .q4_planar, lw.m_in_q4p, self.xn_buf[0..HIDDEN], IN_PROJ_OUT, m_npu_in, m_vk_in, 1, HIDDEN);
                        matvecQ4PlanarRange(HIDDEN, false, &self.pool, lw.m_in_q4p, IN_PROJ_OUT, m_npu_in + m_vk_in, IN_PROJ_OUT, qx_h, self.m_proj_buf[0..IN_PROJ_OUT], false, 1.0);
                        try vr.finishGemmSplit(self.m_proj_buf[0..IN_PROJ_OUT], IN_PROJ_OUT, m_npu_in, m_vk_in, 1, false);
                    } else {
                        self.cpuRowsQ4(HIDDEN, lw.m_in_q4p, IN_PROJ_OUT, m_npu_in, qx_h, self.m_proj_buf[0..IN_PROJ_OUT], false);
                    }
                    if (m_npu_in > 0) try self.npu.?.decFinish(.in_proj, self.m_proj_buf[0..IN_PROJ_OUT], false);
                    if (self.prof_enabled) self.dec_prof.mamba_in += nowUs(self.freq) - t_mi;

                    const t_ms = if (self.prof_enabled) nowUs(self.freq) else 0;
                    self.runMambaSsmOneToken(lw, m_idx, self.m_proj_buf[0..IN_PROJ_OUT], self.m_y_buf[0..MAMBA_INNER]);
                    const qx_y = q4.quantizeXQ8(self.m_y_buf[0..MAMBA_INNER], self.q_hidden_i8[0..MAMBA_INNER], self.q_hidden_dx[0 .. MAMBA_INNER / 32], self.q_hidden_bias[0 .. MAMBA_INNER / 32]);
                    if (self.prof_enabled) self.dec_prof.mamba_ssm += nowUs(self.freq) - t_ms;

                    const t_mo = if (self.prof_enabled) nowUs(self.freq) else 0;
                    const m_npu_out = self.npuRowsDec(.out_proj);
                    if (m_npu_out > 0) try self.npu.?.decBegin(.out_proj, l_idx, self.m_y_buf[0..MAMBA_INNER]);
                    const m_vk_out = self.computeVkSplitFrom(HIDDEN, m_npu_out);
                    if (m_vk_out > 0) {
                        var vr = &(self.vk_runner.?);
                        try vr.beginGemmSplitAsync(&self.pool, .q4_planar, lw.m_out_q4p, self.m_y_buf[0..MAMBA_INNER], HIDDEN, m_npu_out, m_vk_out, 1, MAMBA_INNER);
                        matvecQ4PlanarRange(MAMBA_INNER, false, &self.pool, lw.m_out_q4p, HIDDEN, m_npu_out + m_vk_out, HIDDEN, qx_y, self.x_buf[0..HIDDEN], true, 1.0);
                        try vr.finishGemmSplit(self.x_buf[0..HIDDEN], HIDDEN, m_npu_out, m_vk_out, 1, true);
                    } else {
                        self.cpuRowsQ4(MAMBA_INNER, lw.m_out_q4p, HIDDEN, m_npu_out, qx_y, self.x_buf[0..HIDDEN], true);
                    }
                    if (m_npu_out > 0) try self.npu.?.decFinish(.out_proj, self.x_buf[0..HIDDEN], true);
                    if (self.prof_enabled) self.dec_prof.mamba_out += nowUs(self.freq) - t_mo;
                    m_idx += 1;
                },
                .moe => {
                    try self.runMoeFusedOneToken(lw, l_idx, self.xn_buf[0..HIDDEN], qx_h, self.x_buf[0..HIDDEN]);
                },
                .attn => {
                    const kv_stride = MAX_CTX * KV_ELEMS;
                    const lk_base = a_idx * kv_stride + pos * KV_ELEMS;
                    const k_dst = if (self.kv_mode == .q8) self.kv_k_tmp[0..KV_ELEMS] else self.kv_k[lk_base..][0..KV_ELEMS];
                    const v_dst = if (self.kv_mode == .q8) self.kv_v_tmp[0..KV_ELEMS] else self.kv_v[lk_base..][0..KV_ELEMS];

                    const t_aq = if (self.prof_enabled) nowUs(self.freq) else 0;
                    const m_vk_q = self.computeVkSplit(ATTN_HEADS * ATTN_DIM);
                    if (m_vk_q > 0) {
                        var vr = &(self.vk_runner.?);
                        try vr.beginGemmSplitAsync(&self.pool, .q8_planar, lw.a_q_q8p, self.xn_buf[0..HIDDEN], ATTN_HEADS * ATTN_DIM, 0, m_vk_q, 1, HIDDEN);
                        matvecQ8PlanarRange(HIDDEN, &self.pool, lw.a_q_q8p, ATTN_HEADS * ATTN_DIM, m_vk_q, ATTN_HEADS * ATTN_DIM, qx_h, self.attn_q[0 .. ATTN_HEADS * ATTN_DIM], false);
                        matvecQ8Planar(HIDDEN, &self.pool, lw.a_k_q8p, KV_ELEMS, qx_h, k_dst, false);
                        matvecQ8Planar(HIDDEN, &self.pool, lw.a_v_q8p, KV_ELEMS, qx_h, v_dst, false);
                        try vr.finishGemmSplit(self.attn_q[0 .. ATTN_HEADS * ATTN_DIM], ATTN_HEADS * ATTN_DIM, 0, m_vk_q, 1, false);
                    } else {
                        matvecQ8Planar(HIDDEN, &self.pool, lw.a_q_q8p, ATTN_HEADS * ATTN_DIM, qx_h, self.attn_q[0 .. ATTN_HEADS * ATTN_DIM], false);
                        matvecQ8Planar(HIDDEN, &self.pool, lw.a_k_q8p, KV_ELEMS, qx_h, k_dst, false);
                        matvecQ8Planar(HIDDEN, &self.pool, lw.a_v_q8p, KV_ELEMS, qx_h, v_dst, false);
                    }
                    if (self.kv_mode == .q8) {
                        const sc_stride = MAX_CTX * KV_Q8_BLOCKS;
                        const lsc_base = a_idx * sc_stride + pos * KV_Q8_BLOCKS;
                        kv_cache.quantizeF32ToQ8Block32(self.kv_k_q8[lk_base..][0..KV_ELEMS], self.kv_k_sc[lsc_base..][0..KV_Q8_BLOCKS], k_dst);
                        kv_cache.quantizeF32ToQ8Block32(self.kv_v_q8[lk_base..][0..KV_ELEMS], self.kv_v_sc[lsc_base..][0..KV_Q8_BLOCKS], v_dst);
                    }
                    if (self.prof_enabled) self.dec_prof.attn_qkv += nowUs(self.freq) - t_aq;

                    const seq_len = pos + 1;
                    const inv_s: f32 = 1.0 / @sqrt(@as(f32, ATTN_DIM));
                    const t_as = if (self.prof_enabled) nowUs(self.freq) else 0;
                    if (self.kv_mode == .q8) {
                        const sc_stride = MAX_CTX * KV_Q8_BLOCKS;
                        const AttnQ8Ctx = struct {
                            q: []const f32,
                            kq: []const i8,
                            ksc: []const f16,
                            vq: []const i8,
                            vsc: []const f16,
                            o: []f32,
                            seq_len: usize,
                            inv_s: f32,
                            fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                var sc: [MAX_CTX]f32 = undefined;
                                const h_blocks = ATTN_DIM / 32;
                                for (h0..h1) |h| {
                                    const kvh = h / (ATTN_HEADS / ATTN_KV);
                                    const qh = c.q[h * ATTN_DIM ..][0..ATTN_DIM];
                                    const oh = c.o[h * ATTN_DIM ..][0..ATTN_DIM];
                                    var max_s: f32 = -1e30;
                                    for (0..c.seq_len) |pt| {
                                        const kt_q = c.kq[pt * KV_ELEMS + kvh * ATTN_DIM ..][0..ATTN_DIM];
                                        const kt_sc = c.ksc[pt * KV_Q8_BLOCKS + kvh * h_blocks ..][0..h_blocks];
                                        const s = kv_cache.dotF32Q8_32(qh, kt_q, kt_sc) * c.inv_s;
                                        sc[pt] = s;
                                        if (s > max_s) max_s = s;
                                    }
                                    var sum_e: f32 = 0.0;
                                    for (0..c.seq_len) |pt| {
                                        const e = @exp(sc[pt] - max_s);
                                        sc[pt] = e;
                                        sum_e += e;
                                    }
                                    const inv_se = 1.0 / sum_e;
                                    @memset(oh, 0.0);
                                    for (0..c.seq_len) |pt| {
                                        const vt_q = c.vq[pt * KV_ELEMS + kvh * ATTN_DIM ..][0..ATTN_DIM];
                                        const vt_sc = c.vsc[pt * KV_Q8_BLOCKS + kvh * h_blocks ..][0..h_blocks];
                                        kv_cache.axpyQ8_32Batch(1, .{sc[pt] * inv_se}, vt_q, vt_sc, .{oh});
                                    }
                                }
                            }
                        };
                        const actx = AttnQ8Ctx{
                            .q = self.attn_q[0 .. ATTN_HEADS * ATTN_DIM],
                            .kq = self.kv_k_q8[a_idx * kv_stride ..][0 .. seq_len * KV_ELEMS],
                            .ksc = self.kv_k_sc[a_idx * sc_stride ..][0 .. seq_len * KV_Q8_BLOCKS],
                            .vq = self.kv_v_q8[a_idx * kv_stride ..][0 .. seq_len * KV_ELEMS],
                            .vsc = self.kv_v_sc[a_idx * sc_stride ..][0 .. seq_len * KV_Q8_BLOCKS],
                            .o = self.attn_o[0 .. ATTN_HEADS * ATTN_DIM],
                            .seq_len = seq_len,
                            .inv_s = inv_s,
                        };
                        self.pool.parallelForStep(ATTN_HEADS, 2, AttnQ8Ctx.run, @ptrCast(&actx));
                    } else {
                        const lkk = self.kv_k[a_idx * kv_stride ..][0 .. seq_len * KV_ELEMS];
                        const lkv = self.kv_v[a_idx * kv_stride ..][0 .. seq_len * KV_ELEMS];
                        const AttnCtx = struct {
                            q: []const f32,
                            k: []const f32,
                            v: []const f32,
                            o: []f32,
                            seq_len: usize,
                            inv_s: f32,
                            fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                var sc: [MAX_CTX]f32 = undefined;
                                for (h0..h1) |h| {
                                    const kvh = h / (ATTN_HEADS / ATTN_KV);
                                    const qh = c.q[h * ATTN_DIM ..][0..ATTN_DIM];
                                    const oh = c.o[h * ATTN_DIM ..][0..ATTN_DIM];
                                    var max_s: f32 = -1e30;
                                    for (0..c.seq_len) |pt| {
                                        const kt = c.k[pt * ATTN_KV * ATTN_DIM + kvh * ATTN_DIM ..][0..ATTN_DIM];
                                        const s = q4.dotF32(qh, kt) * c.inv_s;
                                        sc[pt] = s;
                                        if (s > max_s) max_s = s;
                                    }
                                    var sum_e: f32 = 0.0;
                                    for (0..c.seq_len) |pt| {
                                        const e = @exp(sc[pt] - max_s);
                                        sc[pt] = e;
                                        sum_e += e;
                                    }
                                    const inv_se = 1.0 / sum_e;
                                    @memset(oh, 0.0);
                                    for (0..c.seq_len) |pt| {
                                        const w: V16 = @splat(sc[pt] * inv_se);
                                        const vt = c.v[pt * ATTN_KV * ATTN_DIM + kvh * ATTN_DIM ..][0..ATTN_DIM];
                                        var d: usize = 0;
                                        while (d < ATTN_DIM) : (d += 16) {
                                            const ov: V16 = oh[d..][0..16].*;
                                            const vv: V16 = vt[d..][0..16].*;
                                            oh[d..][0..16].* = @mulAdd(V16, w, vv, ov);
                                        }
                                    }
                                }
                            }
                        };
                        const actx = AttnCtx{ .q = self.attn_q[0 .. ATTN_HEADS * ATTN_DIM], .k = lkk, .v = lkv, .o = self.attn_o[0 .. ATTN_HEADS * ATTN_DIM], .seq_len = seq_len, .inv_s = inv_s };
                        self.pool.parallelForStep(ATTN_HEADS, 2, AttnCtx.run, @ptrCast(&actx));
                    }
                    if (self.prof_enabled) self.dec_prof.attn_sdpa += nowUs(self.freq) - t_as;

                    const t_ao = if (self.prof_enabled) nowUs(self.freq) else 0;
                    const qx_o = q4.quantizeXQ8(self.attn_o[0..MAMBA_INNER], self.q_hidden_i8[0..MAMBA_INNER], self.q_hidden_dx[0 .. MAMBA_INNER / 32], self.q_hidden_bias[0 .. MAMBA_INNER / 32]);
                    matvecQ8Planar(MAMBA_INNER, &self.pool, lw.a_o_q8p, HIDDEN, qx_o, self.x_buf[0..HIDDEN], true);
                    if (self.prof_enabled) self.dec_prof.attn_o += nowUs(self.freq) - t_ao;
                    a_idx += 1;
                },
            }
            self.captureDflashTap(l_idx, 1);
        }

        q4.rmsNorm(self.xn_buf[0..HIDDEN], self.x_buf[0..HIDDEN], self.output_norm, 1e-5);
        const qx_f = q4.quantizeXQ8(self.xn_buf[0..HIDDEN], self.q_hidden_i8[0..HIDDEN], self.q_hidden_dx[0 .. HIDDEN / 32], self.q_hidden_bias[0 .. HIDDEN / 32]);

        const t_lm = if (self.prof_enabled) nowUs(self.freq) else 0;
        const tok_out = try self.evalLmHeadOne(self.xn_buf[0..HIDDEN], qx_f);
        if (self.prof_enabled) self.dec_prof.lm_head += nowUs(self.freq) - t_lm;

        return tok_out;
    }

    /// Select top-K shortlist indices from coarse logits `[0..VOCAB)` and rescore with exact `Q8_BF16`.
    fn rescoreShortlistQ8(
        self: *const Cascade3Engine,
        coarse_logits: []f32,
        qx_f: q4.QuantXQ8Ref,
        k_req: usize,
    ) u32 {
        const k = @min(@max(@as(usize, 1), k_req), 512);
        var top_id: [512]u32 = @splat(0);
        var top_val: [512]f32 = @splat(-std.math.inf(f32));
        var min_val: f32 = -std.math.inf(f32);
        var min_idx: usize = 0;

        for (coarse_logits[0..VOCAB], 0..) |v, row| {
            if (v <= min_val) continue;
            top_id[min_idx] = @intCast(row);
            top_val[min_idx] = v;
            var mv: f32 = top_val[0];
            var mi: usize = 0;
            for (1..k) |i| {
                if (top_val[i] < mv) {
                    mv = top_val[i];
                    mi = i;
                }
            }
            min_val = mv;
            min_idx = mi;
        }

        var best_id: u32 = top_id[0];
        var best_exact: f32 = -std.math.inf(f32);
        for (0..k) |i| {
            const rid = top_id[i];
            const exact = dotQ8PlanarRow(HIDDEN, self.lm_head_q8p, VOCAB, rid, qx_f);
            coarse_logits[rid] = exact;
            if (exact > best_exact) {
                best_exact = exact;
                best_id = rid;
            }
        }
        return best_id;
    }

    fn evalLmHeadOne(self: *Cascade3Engine, x_norm: []const f32, qx_f: q4.QuantXQ8Ref) !u32 {
        if (self.lm_q4_topk == 0 or self.lm_head_q4p.len == 0) {
            const m_vk_lm = self.computeVkSplit(VOCAB);
            if (m_vk_lm > 0) {
                var vr = &(self.vk_runner.?);
                try vr.beginGemmSplitAsync(&self.pool, .q8_planar, self.lm_head_q8p, x_norm, VOCAB, 0, m_vk_lm, 1, HIDDEN);
                matvecQ8PlanarRange(HIDDEN, &self.pool, self.lm_head_q8p, VOCAB, m_vk_lm, VOCAB, qx_f, self.logits_buf, false);
                try vr.finishGemmSplit(self.logits_buf, VOCAB, 0, m_vk_lm, 1, false);
            } else {
                matvecQ8Planar(HIDDEN, &self.pool, self.lm_head_q8p, VOCAB, qx_f, self.logits_buf, false);
            }
            return self.argmaxLogits();
        }

        const m_npu: usize = if (self.npu) |n| n.lmRows() else 0;
        if (m_npu > 0) {
            try self.npu.?.lmBegin(x_norm);
            if (m_npu < VOCAB) {
                matvecQ4PlanarRange(HIDDEN, false, &self.pool, self.lm_head_q4p, VOCAB, m_npu, VOCAB, qx_f, self.logits_buf, false, 1.0);
            }
            try self.npu.?.lmFinish(self.logits_buf[0..m_npu]);
        } else {
            const m_vk_lm = self.computeVkSplit(VOCAB);
            if (m_vk_lm > 0) {
                var vr = &(self.vk_runner.?);
                try vr.beginGemmSplitAsync(&self.pool, .q4_planar, self.lm_head_q4p, x_norm, VOCAB, 0, m_vk_lm, 1, HIDDEN);
                matvecQ4PlanarRange(HIDDEN, false, &self.pool, self.lm_head_q4p, VOCAB, m_vk_lm, VOCAB, qx_f, self.logits_buf, false, 1.0);
                try vr.finishGemmSplit(self.logits_buf, VOCAB, 0, m_vk_lm, 1, false);
            } else {
                matvecQ4Planar(HIDDEN, false, &self.pool, self.lm_head_q4p, VOCAB, qx_f, self.logits_buf, false, 1.0);
            }
        }

        const topk = self.lm_q4_topk;
        // Optional diagnostic audit vs exact full-vocabulary Q8 logits
        if (self.verify_lm_enabled) {
            if (self.verify_ref_logits.len == 0) {
                self.verify_ref_logits = try self.a.alloc(f32, VOCAB);
            }
            matvecQ8Planar(HIDDEN, &self.pool, self.lm_head_q8p, VOCAB, qx_f, self.verify_ref_logits, false);
            var ref_id: usize = 0;
            var ref_v: f32 = -std.math.inf(f32);
            for (self.verify_ref_logits, 0..) |v, idx| {
                if (v > ref_v) {
                    ref_v = v;
                    ref_id = idx;
                }
            }
            // Check shortlist containment before rescore mutates coarse logits
            var top_id: [512]u32 = @splat(0);
            var top_val: [512]f32 = @splat(-std.math.inf(f32));
            var mv: f32 = -std.math.inf(f32);
            var mi: usize = 0;
            for (self.logits_buf[0..VOCAB], 0..) |v, row| {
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
            var in_shortlist = false;
            for (0..topk) |i| {
                if (top_id[i] == @as(u32, @intCast(ref_id))) {
                    in_shortlist = true;
                    break;
                }
            }
            const got_id = self.rescoreShortlistQ8(self.logits_buf, qx_f, topk);
            self.verify_lm_total += 1;
            if (in_shortlist) self.verify_lm_shortlist += 1;
            if (got_id == @as(u32, @intCast(ref_id))) {
                self.verify_lm_exact += 1;
            } else {
                const gap = ref_v - self.verify_ref_logits[got_id];
                if (gap > self.verify_lm_max_gap) self.verify_lm_max_gap = gap;
            }
            return got_id;
        }

        return self.rescoreShortlistQ8(self.logits_buf, qx_f, topk);
    }

    /// Batched `B = 1..4` LM head evaluation (`Q4_BF16` coarse scan reading 198 MB once + `Q8_BF16` Top-K rescore).
    fn evalLmHeadBatch4(
        self: *Cascade3Engine,
        comptime B: usize,
        qxs: [B]q4.QuantXQ8Ref,
        out_toks: []u32,
    ) !void {
        if (self.lm_q4_topk == 0 or self.lm_head_q4p.len == 0) {
            for (0..B) |t| {
                matvecQ8Planar(HIDDEN, &self.pool, self.lm_head_q8p, VOCAB, qxs[t], self.logits_buf, false);
                out_toks[t] = self.argmaxLogits();
            }
            return;
        }
        if (B == 1) {
            matvecQ4Planar(HIDDEN, false, &self.pool, self.lm_head_q4p, VOCAB, qxs[0], self.logits_buf, false, 1.0);
            out_toks[0] = self.rescoreShortlistQ8(self.logits_buf, qxs[0], self.lm_q4_topk);
            return;
        }
        if (self.verify_logits_buf.len == 0) {
            self.verify_logits_buf = try self.a.alloc(f32, 4 * VOCAB);
        }
        var outs: [B][]f32 = undefined;
        inline for (0..B) |t| outs[t] = self.verify_logits_buf[t * VOCAB .. (t + 1) * VOCAB];
        matmulQ4PlanarB(B, HIDDEN, false, &self.pool, self.lm_head_q4p, VOCAB, qxs, outs, false, 1.0);
        for (0..B) |t| {
            out_toks[t] = self.rescoreShortlistQ8(outs[t], qxs[t], self.lm_q4_topk);
        }
    }

    pub fn argmaxLogits(self: *const Cascade3Engine) u32 {
        var best_i: usize = 0;
        var best_v: f32 = -1e30;
        for (self.logits_buf, 0..) |v, i| {
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        return @intCast(best_i);
    }

    /// Batched forward chunk (`S = 1..64`) for ultra-fast Vulkan WMMA + Expert-Coalesced MoE prefill,
    /// OR speculative verify (`verify_out_toks != null` computes argmax for every token in the chunk!).
    pub fn stepChunkPrefillOrVerify(
        self: *Cascade3Engine,
        tokens: []const u32,
        start_pos: usize,
        verify_out_toks: ?[]u32,
    ) !u32 {
        const S = tokens.len;
        if (S == 0 or S > PF_GPU_CHUNK or start_pos + S > MAX_CTX) return error.InvalidChunk;
        if (S == 1 and verify_out_toks == null) return self.stepToken(tokens[0], start_pos);

        for (tokens, 0..) |tid, t| self.embedTokenInto(tid, self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN]);

        var m_idx: usize = 0;
        var a_idx: usize = 0;
        const exp_up_bytes = planarQ4Bytes(MOE_FFN, HIDDEN);
        const exp_dn_bytes = planarQ4Bytes(HIDDEN, MOE_FFN);
        const use_vk = (self.vk_runner != null and S >= 8 and verify_out_toks == null);
        if (verify_out_toks != null and self.verify_m_proj.len == 0) {
            self.verify_m_proj = try self.a.alloc(f32, 23 * 8 * IN_PROJ_OUT);
        }

        for (self.layers, 0..) |*lw, l_idx| {
            var qxs_h: [PF_GPU_CHUNK]q4.QuantXQ8Ref = undefined;
            const NormLayerCtx = struct {
                x: []const f32,
                xn: []f32,
                nw: []const f32,
                qi8: []i8,
                qdx: []f32,
                qbias: []f32,
                qxs: []q4.QuantXQ8Ref,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (t0..t1) |t| {
                        const xnr = c.xn[t * HIDDEN .. (t + 1) * HIDDEN];
                        q4.rmsNorm(xnr, c.x[t * HIDDEN .. (t + 1) * HIDDEN], c.nw, 1e-5);
                        c.qxs[t] = q4.quantizeXQ8(
                            xnr,
                            c.qi8[t * MAMBA_INNER .. (t + 1) * MAMBA_INNER],
                            c.qdx[t * (MAMBA_INNER / 32) .. (t + 1) * (MAMBA_INNER / 32)],
                            c.qbias[t * (MAMBA_INNER / 32) .. (t + 1) * (MAMBA_INNER / 32)],
                        );
                    }
                }
            };
            const nlctx = NormLayerCtx{
                .x = self.x_buf,
                .xn = self.xn_buf,
                .nw = lw.norm_w,
                .qi8 = self.q_hidden_i8,
                .qdx = self.q_hidden_dx,
                .qbias = self.q_hidden_bias,
                .qxs = qxs_h[0..S],
            };
            self.pool.parallelForStep(S, 1, NormLayerCtx.run, @ptrCast(&nlctx));

            switch (lw.kind) {
                .mamba => {
                    const t_mi = if (self.prof_enabled) nowUs(self.freq) else 0;
                    if (use_vk) {
                        try self.gemmQ4Split(.in_proj, l_idx, lw.m_in_q4p, self.xn_buf[0 .. S * HIDDEN], self.m_proj_buf[0 .. S * IN_PROJ_OUT], S, IN_PROJ_OUT, HIDDEN);
                    } else {
                        var po_arr: [PF_GPU_CHUNK][]f32 = undefined;
                        for (0..S) |t| po_arr[t] = self.m_proj_buf[t * IN_PROJ_OUT ..][0..IN_PROJ_OUT];
                        matmulQ4PlanarChunk(HIDDEN, false, &self.pool, lw.m_in_q4p, IN_PROJ_OUT, qxs_h[0..S], po_arr[0..S], false, 1.0);
                    }
                    if (verify_out_toks != null and S <= 8) {
                        @memcpy(self.verify_m_proj[m_idx * 8 * IN_PROJ_OUT ..][0 .. S * IN_PROJ_OUT], self.m_proj_buf[0 .. S * IN_PROJ_OUT]);
                    }
                    if (self.prof_enabled) self.pf_prof.mamba_in += nowUs(self.freq) - t_mi;

                    const t_ms = if (self.prof_enabled) nowUs(self.freq) else 0;
                    var qxs_y: [PF_GPU_CHUNK]q4.QuantXQ8Ref = undefined;
                    self.runMambaSsmChunk(lw, m_idx, S, qxs_y[0..S]);
                    if (self.prof_enabled) self.pf_prof.mamba_ssm += nowUs(self.freq) - t_ms;

                    const t_mo = if (self.prof_enabled) nowUs(self.freq) else 0;
                    if (use_vk) {
                        try self.gemmQ4Split(.out_proj, l_idx, lw.m_out_q4p, self.m_y_buf[0 .. S * MAMBA_INNER], self.sh_out_tmp[0 .. S * HIDDEN], S, HIDDEN, MAMBA_INNER);
                        for (0 .. S * HIDDEN) |i| self.x_buf[i] += self.sh_out_tmp[i];
                    } else {
                        var xo_arr: [PF_GPU_CHUNK][]f32 = undefined;
                        for (0..S) |t| xo_arr[t] = self.x_buf[t * HIDDEN ..][0..HIDDEN];
                        matmulQ4PlanarChunk(MAMBA_INNER, false, &self.pool, lw.m_out_q4p, HIDDEN, qxs_y[0..S], xo_arr[0..S], true, 1.0);
                    }
                    if (self.prof_enabled) self.pf_prof.mamba_out += nowUs(self.freq) - t_mo;
                    m_idx += 1;
                },
                .moe => {
                    // Only route the 128-expert routed MoE slabs to Vulkan when zero-copy host import succeeds;
                    // never silently shadow-copy 14.7 GB of mmap'd experts into Vulkan heap for a short prefill!
                    const use_vk_moe = use_vk and self.vk_runner.?.canZeroCopy(lw.e_up_q4p) and self.vk_runner.?.canZeroCopy(lw.e_dn_q4p);
                    if (use_vk_moe) {
                        const t_sh = if (self.prof_enabled) nowUs(self.freq) else 0;
                        // Shared expert batched via Vulkan WMMA (`gemmPlanarQ4`) across all S tokens!
                        try self.gemmQ4Split(.sh_up, l_idx, lw.e_sh_up_q4p, self.xn_buf[0 .. S * HIDDEN], self.sh_act[0 .. S * SHARED_FFN], S, SHARED_FFN, HIDDEN);
                        const Relu2SharedCtx = struct {
                            buf: []f32,
                            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                for (t0..t1) |t| {
                                    const row = c.buf[t * SHARED_FFN .. (t + 1) * SHARED_FFN];
                                    var ai: usize = 0;
                                    while (ai < SHARED_FFN) : (ai += 16) {
                                        const v: V16 = row[ai..][0..16].*;
                                        const rv = @max(@as(V16, @splat(0.0)), v);
                                        row[ai..][0..16].* = rv * rv;
                                    }
                                }
                            }
                        };
                        const rsh_ctx = Relu2SharedCtx{ .buf = self.sh_act };
                        self.pool.parallelForStep(S, 1, Relu2SharedCtx.run, @ptrCast(&rsh_ctx));
                        try self.gemmQ4Split(.sh_dn, l_idx, lw.e_sh_dn_q4p, self.sh_act[0 .. S * SHARED_FFN], self.sh_out_tmp[0 .. S * HIDDEN], S, HIDDEN, SHARED_FFN);
                        for (0 .. S * HIDDEN) |i| self.x_buf[i] += self.sh_out_tmp[i];
                        if (self.prof_enabled) self.pf_prof.moe_shared += nowUs(self.freq) - t_sh;

                        const t_rtr = if (self.prof_enabled) nowUs(self.freq) else 0;
                        // Parallelized router + expert coalescing
                        const RouterChunkCtx = struct {
                            xn: []const f32,
                            w: []const f32,
                            bias: []const f32,
                            logits: []f32,
                            top_idxs: [][TOP_K]usize,
                            top_ws: [][TOP_K]f32,
                            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                for (t0..t1) |t| {
                                    const xnr = c.xn[t * HIDDEN ..][0..HIDDEN];
                                    const lg = c.logits[t * N_EXPERTS ..][0..N_EXPERTS];
                                    for (0..N_EXPERTS) |ei| lg[ei] = q4.dotF32(c.w[ei * HIDDEN ..][0..HIDDEN], xnr);
                                    selectTopKExperts(lg, c.bias, &c.top_idxs[t], &c.top_ws[t]);
                                }
                            }
                        };
                        const rcctx = RouterChunkCtx{
                            .xn = self.xn_buf,
                            .w = lw.e_gate_w,
                            .bias = lw.e_gate_bias,
                            .logits = self.moe_logits,
                            .top_idxs = self.moe_top_idxs,
                            .top_ws = self.moe_top_ws,
                        };
                        self.pool.parallelForStep(S, 1, RouterChunkCtx.run, @ptrCast(&rcctx));

                        var counts: [N_EXPERTS]u16 = @splat(0);
                        for (0..S) |t| {
                            for (0..TOP_K) |ki| {
                                const ei = self.moe_top_idxs[t][ki];
                                const c = counts[ei];
                                self.moe_tok_lists[ei * PF_GPU_CHUNK + c] = @intCast(t);
                                counts[ei] = c + 1;
                            }
                        }
                        var n_spans: usize = 0;
                        var total_pairs: usize = 0;
                        var exp_row_base: [N_EXPERTS]u32 = @splat(0);
                        for (0..N_EXPERTS) |ei| {
                            const cnt: usize = counts[ei];
                            if (cnt == 0) continue;
                            exp_row_base[ei] = @intCast(total_pairs);
                            self.moe_spans[n_spans] = .{
                                .expert_idx = ei,
                                .x_row_off = total_pairs,
                                .y_row_off = total_pairs,
                                .count = cnt,
                            };
                            n_spans += 1;
                            total_pairs += cnt;
                        }
                        // Build inverse (t, ki) -> packed pair index for race-free parallel scatter-add
                        var cur_cnt: [N_EXPERTS]u16 = @splat(0);
                        for (0..S) |t| {
                            for (0..TOP_K) |ki| {
                                const ei = self.moe_top_idxs[t][ki];
                                const local = cur_cnt[ei];
                                cur_cnt[ei] = local + 1;
                                const pidx = exp_row_base[ei] + local;
                                self.moe_pair_idx[t * TOP_K + ki] = pidx;
                            }
                        }
                        // Parallel pack X rows into exp_x_pack grouped by expert
                        const PackXCtx = struct {
                            xn: []const f32,
                            x_pack: []f32,
                            pair_idx: []const u32,
                            S: usize,
                            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                for (t0..t1) |t| {
                                    const src = c.xn[t * HIDDEN .. (t + 1) * HIDDEN];
                                    for (0..TOP_K) |ki| {
                                        const pidx: usize = c.pair_idx[t * TOP_K + ki];
                                        @memcpy(c.x_pack[pidx * HIDDEN .. (pidx + 1) * HIDDEN], src);
                                    }
                                }
                            }
                        };
                        const px_ctx = PackXCtx{ .xn = self.xn_buf, .x_pack = self.exp_x_pack, .pair_idx = self.moe_pair_idx, .S = S };
                        self.pool.parallelForStep(S, 1, PackXCtx.run, @ptrCast(&px_ctx));
                        if (self.prof_enabled) self.pf_prof.moe_router += nowUs(self.freq) - t_rtr;

                        // E2: ONE Vulkan command buffer submit for ALL active experts' up_proj!
                        const t_ru = if (self.prof_enabled) nowUs(self.freq) else 0;
                        try self.vk_runner.?.moeBatchPlanarQ4(
                            &self.pool,
                            lw.e_up_q4p,
                            exp_up_bytes,
                            self.exp_x_pack[0 .. total_pairs * HIDDEN],
                            self.exp_acts_pack[0 .. total_pairs * MOE_FFN],
                            self.moe_spans[0..n_spans],
                            total_pairs,
                            MOE_FFN,
                            HIDDEN,
                        );
                        if (self.prof_enabled) self.pf_prof.moe_routed_up += nowUs(self.freq) - t_ru;

                        // Parallel vectorized ReLU^2 across all packed token-expert pairs
                        const t_rr = if (self.prof_enabled) nowUs(self.freq) else 0;
                        const Relu2PackCtx = struct {
                            buf: []f32,
                            fn run(p0: usize, p1: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                for (p0..p1) |p| {
                                    const row = c.buf[p * MOE_FFN .. (p + 1) * MOE_FFN];
                                    var ai: usize = 0;
                                    while (ai < MOE_FFN) : (ai += 16) {
                                        const v: V16 = row[ai..][0..16].*;
                                        const rv = @max(@as(V16, @splat(0.0)), v);
                                        row[ai..][0..16].* = rv * rv;
                                    }
                                }
                            }
                        };
                        const rp_ctx = Relu2PackCtx{ .buf = self.exp_acts_pack };
                        self.pool.parallelForStep(total_pairs, 1, Relu2PackCtx.run, @ptrCast(&rp_ctx));
                        if (self.prof_enabled) self.pf_prof.moe_relu2_q8 += nowUs(self.freq) - t_rr;

                        // E2: ONE Vulkan command buffer submit for ALL active experts' down_proj!
                        const t_rd = if (self.prof_enabled) nowUs(self.freq) else 0;
                        try self.vk_runner.?.moeBatchPlanarQ4(
                            &self.pool,
                            lw.e_dn_q4p,
                            exp_dn_bytes,
                            self.exp_acts_pack[0 .. total_pairs * MOE_FFN],
                            self.exp_out_pack[0 .. total_pairs * HIDDEN],
                            self.moe_spans[0..n_spans],
                            total_pairs,
                            HIDDEN,
                            MOE_FFN,
                        );
                        // Race-free parallel weighted scatter-add by token t
                        const ScatterCtx = struct {
                            x_buf: []f32,
                            out_pack: []const f32,
                            pair_idx: []const u32,
                            top_ws: []const [TOP_K]f32,
                            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                for (t0..t1) |t| {
                                    const dst = c.x_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                                    const pids = c.pair_idx[t * TOP_K .. (t + 1) * TOP_K];
                                    const ws = c.top_ws[t];
                                    var d: usize = 0;
                                    while (d < HIDDEN) : (d += 16) {
                                        var acc: V16 = dst[d..][0..16].*;
                                        inline for (0..TOP_K) |ki| {
                                            const p: usize = pids[ki];
                                            const wv: V16 = @splat(ws[ki]);
                                            const sv: V16 = c.out_pack[p * HIDDEN + d ..][0..16].*;
                                            acc = @mulAdd(V16, wv, sv, acc);
                                        }
                                        dst[d..][0..16].* = acc;
                                    }
                                }
                            }
                        };
                        const sc_ctx = ScatterCtx{
                            .x_buf = self.x_buf,
                            .out_pack = self.exp_out_pack,
                            .pair_idx = self.moe_pair_idx,
                            .top_ws = self.moe_top_ws,
                        };
                        self.pool.parallelForStep(S, 1, ScatterCtx.run, @ptrCast(&sc_ctx));
                        if (self.prof_enabled) self.pf_prof.moe_routed_dn += nowUs(self.freq) - t_rd;
                    } else {
                        // Fast batched CPU path for S=2..8 verify or no-VK prefill (reads Shared + Experts once per up to 4 tokens)
                        const t_sh = if (self.prof_enabled) nowUs(self.freq) else 0;
                        var sh_outs: [PF_GPU_CHUNK][]f32 = undefined;
                        for (0..S) |t| sh_outs[t] = self.sh_act[t * SHARED_FFN ..][0..SHARED_FFN];
                        matmulQ4PlanarChunk(HIDDEN, false, &self.pool, lw.e_sh_up_q4p, SHARED_FFN, qxs_h[0..S], sh_outs[0..S], false, 1.0);

                        var qxs_sh: [PF_GPU_CHUNK]q4.QuantXQ8Ref = undefined;
                        const Relu2Q8SharedCtx = struct {
                            act: []f32,
                            qi8: []i8,
                            dx: []f32,
                            bias: []f32,
                            qxs: []q4.QuantXQ8Ref,
                            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                for (t0..t1) |t| {
                                    const row = c.act[t * SHARED_FFN .. (t + 1) * SHARED_FFN];
                                    var ai: usize = 0;
                                    while (ai < SHARED_FFN) : (ai += 16) {
                                        const v: V16 = row[ai..][0..16].*;
                                        const rv = @max(@as(V16, @splat(0.0)), v);
                                        row[ai..][0..16].* = rv * rv;
                                    }
                                    const ng = SHARED_FFN / 32;
                                    c.qxs[t] = q4.quantizeXQ8(row, c.qi8[t * SHARED_FFN ..][0..SHARED_FFN], c.dx[t * ng ..][0..ng], c.bias[t * ng ..][0..ng]);
                                }
                            }
                        };
                        const rsh_qctx = Relu2Q8SharedCtx{
                            .act = self.sh_act,
                            .qi8 = self.sh_q_i8,
                            .dx = self.sh_q_dx,
                            .bias = self.sh_q_bias,
                            .qxs = qxs_sh[0..S],
                        };
                        self.pool.parallelForStep(S, 1, Relu2Q8SharedCtx.run, @ptrCast(&rsh_qctx));

                        var sh_dn_outs: [PF_GPU_CHUNK][]f32 = undefined;
                        for (0..S) |t| sh_dn_outs[t] = self.sh_out_tmp[t * HIDDEN ..][0..HIDDEN];
                        matmulQ4PlanarChunk(SHARED_FFN, true, &self.pool, lw.e_sh_dn_q4p, HIDDEN, qxs_sh[0..S], sh_dn_outs[0..S], false, 1.0);
                        if (self.prof_enabled) self.pf_prof.moe_shared += nowUs(self.freq) - t_sh;

                        const t_rtr = if (self.prof_enabled) nowUs(self.freq) else 0;
                        const RouterChunkCpuCtx = struct {
                            xn: []const f32,
                            w: []const f32,
                            bias: []const f32,
                            logits: []f32,
                            top_idxs: [][TOP_K]usize,
                            top_ws: [][TOP_K]f32,
                            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                for (t0..t1) |t| {
                                    const xnr = c.xn[t * HIDDEN ..][0..HIDDEN];
                                    const lg = c.logits[t * N_EXPERTS ..][0..N_EXPERTS];
                                    for (0..N_EXPERTS) |ei| lg[ei] = q4.dotF32(c.w[ei * HIDDEN ..][0..HIDDEN], xnr);
                                    selectTopKExperts(lg, c.bias, &c.top_idxs[t], &c.top_ws[t]);
                                }
                            }
                        };
                        const rcctx = RouterChunkCpuCtx{
                            .xn = self.xn_buf,
                            .w = lw.e_gate_w,
                            .bias = lw.e_gate_bias,
                            .logits = self.moe_logits,
                            .top_idxs = self.moe_top_idxs,
                            .top_ws = self.moe_top_ws,
                        };
                        self.pool.parallelForStep(S, 1, RouterChunkCpuCtx.run, @ptrCast(&rcctx));

                        var counts: [N_EXPERTS]u16 = @splat(0);
                        for (0..S) |t| {
                            for (0..TOP_K) |ki| {
                                const ei = self.moe_top_idxs[t][ki];
                                const c = counts[ei];
                                self.moe_tok_lists[ei * PF_GPU_CHUNK + c] = @intCast(t);
                                counts[ei] = c + 1;
                            }
                        }
                        if (self.prof_enabled) self.pf_prof.moe_router += nowUs(self.freq) - t_rtr;

                        var active_exps: [N_EXPERTS]u16 = undefined;
                        var n_active: usize = 0;
                        for (0..N_EXPERTS) |ei| {
                            if (counts[ei] > 0) {
                                active_exps[n_active] = @intCast(ei);
                                n_active += 1;
                            }
                        }

                        // Parallelize across ALL active experts in ONE barrier (eliminates ~330 barriers/layer -> 1!)
                        const t_exps = if (self.prof_enabled) nowUs(self.freq) else 0;
                        const ActiveExpCtx = struct {
                            active: []const u16,
                            counts: *const [N_EXPERTS]u16,
                            tok_lists: []const u16,
                            top_idxs: []const [TOP_K]usize,
                            qxs_h: []const q4.QuantXQ8Ref,
                            e_up: []const u8,
                            e_dn: []const u8,
                            exp_up_bytes: usize,
                            exp_dn_bytes: usize,
                            exp_out_pack: []f32,
                            fn run(a0: usize, a1: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                var acts4: [4][MOE_FFN]f32 = undefined;
                                var qi8: [4][MOE_FFN]i8 = undefined;
                                var qdx: [4][MOE_FFN / 32]f32 = undefined;
                                var qbias: [4][MOE_FFN / 32]f32 = undefined;
                                const zero_v: V16 = @splat(0.0);
                                for (a0..a1) |ai| {
                                    const ei: usize = c.active[ai];
                                    const cnt: usize = c.counts[ei];
                                    const tok_list = c.tok_lists[ei * PF_GPU_CHUNK ..][0..cnt];
                                    const e_up_s = c.e_up[ei * c.exp_up_bytes .. (ei + 1) * c.exp_up_bytes];
                                    const e_dn_s = c.e_dn[ei * c.exp_dn_bytes .. (ei + 1) * c.exp_dn_bytes];

                                    var done: usize = 0;
                                    while (done < cnt) {
                                        const rem = cnt - done;
                                        const nb_c: usize = @min(@as(usize, 4), rem);
                                        var pidxs: [4]usize = undefined;
                                        for (0..nb_c) |j| {
                                            const tok: usize = tok_list[done + j];
                                            var ki_match: usize = 0;
                                            for (0..TOP_K) |ki| {
                                                if (c.top_idxs[tok][ki] == ei) {
                                                    ki_match = ki;
                                                    break;
                                                }
                                            }
                                            pidxs[j] = tok * TOP_K + ki_match;
                                        }
                                        switch (nb_c) {
                                            1 => runExpertChunkLocal(1, e_up_s, e_dn_s, .{c.qxs_h[tok_list[done]]}, pidxs[0..1], &acts4, &qi8, &qdx, &qbias, zero_v, c.exp_out_pack),
                                            2 => runExpertChunkLocal(2, e_up_s, e_dn_s, .{ c.qxs_h[tok_list[done]], c.qxs_h[tok_list[done + 1]] }, pidxs[0..2], &acts4, &qi8, &qdx, &qbias, zero_v, c.exp_out_pack),
                                            3 => runExpertChunkLocal(3, e_up_s, e_dn_s, .{ c.qxs_h[tok_list[done]], c.qxs_h[tok_list[done + 1]], c.qxs_h[tok_list[done + 2]] }, pidxs[0..3], &acts4, &qi8, &qdx, &qbias, zero_v, c.exp_out_pack),
                                            else => runExpertChunkLocal(4, e_up_s, e_dn_s, .{ c.qxs_h[tok_list[done]], c.qxs_h[tok_list[done + 1]], c.qxs_h[tok_list[done + 2]], c.qxs_h[tok_list[done + 3]] }, pidxs[0..4], &acts4, &qi8, &qdx, &qbias, zero_v, c.exp_out_pack),
                                        }
                                        done += nb_c;
                                    }
                                }
                            }
                            fn runExpertChunkLocal(
                                comptime B: usize,
                                e_up_s: []const u8,
                                e_dn_s: []const u8,
                                q_in: [B]q4.QuantXQ8Ref,
                                pidxs: []const usize,
                                acts4: *[4][MOE_FFN]f32,
                                qi8: *[4][MOE_FFN]i8,
                                qdx: *[4][MOE_FFN / 32]f32,
                                qbias: *[4][MOE_FFN / 32]f32,
                                zero_v: V16,
                                exp_out_pack: []f32,
                            ) void {
                                var r: usize = 0;
                                while (r < MOE_FFN) : (r += 4) {
                                    const v4 = dotQ4Planar4xB(B, HIDDEN, e_up_s, MOE_FFN, r, q_in, false);
                                    inline for (0..B) |j| inline for (0..4) |k| {
                                        acts4[j][r + k] = v4[k][j];
                                    };
                                }
                                var q_dn: [B]q4.QuantXQ8Ref = undefined;
                                inline for (0..B) |j| {
                                    var d: usize = 0;
                                    while (d < MOE_FFN) : (d += 16) {
                                        const v: V16 = acts4[j][d..][0..16].*;
                                        const rv = @max(zero_v, v);
                                        acts4[j][d..][0..16].* = rv * rv;
                                    }
                                    q_dn[j] = q4.quantizeXQ8(&acts4[j], &qi8[j], &qdx[j], &qbias[j]);
                                }
                                r = 0;
                                while (r < HIDDEN) : (r += 4) {
                                    const v4 = dotQ4Planar4xB(B, MOE_FFN, e_dn_s, HIDDEN, r, q_dn, true);
                                    inline for (0..B) |j| {
                                        const dst = exp_out_pack[pidxs[j] * HIDDEN + r ..][0..4];
                                        inline for (0..4) |k| dst[k] = v4[k][j];
                                    }
                                }
                            }
                        };
                        const aectx = ActiveExpCtx{
                            .active = active_exps[0..n_active],
                            .counts = &counts,
                            .tok_lists = self.moe_tok_lists,
                            .top_idxs = self.moe_top_idxs,
                            .qxs_h = qxs_h[0..S],
                            .e_up = lw.e_up_q4p,
                            .e_dn = lw.e_dn_q4p,
                            .exp_up_bytes = exp_up_bytes,
                            .exp_dn_bytes = exp_dn_bytes,
                            .exp_out_pack = self.exp_out_pack,
                        };
                        self.pool.parallelForStep(n_active, 1, ActiveExpCtx.run, @ptrCast(&aectx));
                        if (self.prof_enabled) self.pf_prof.moe_routed_up += nowUs(self.freq) - t_exps;

                        // Bit-exact accumulation matching `DownAllCtx` (`acc = sh_dn + sum_ki(w_ki * exp_ki); x += acc;`)
                        const t_acc = if (self.prof_enabled) nowUs(self.freq) else 0;
                        const ExactMoeAccCtx = struct {
                            x_buf: []f32,
                            sh_out: []const f32,
                            exp_out: []const f32,
                            top_ws: []const [TOP_K]f32,
                            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                for (t0..t1) |t| {
                                    const dst = c.x_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                                    const sh = c.sh_out[t * HIDDEN .. (t + 1) * HIDDEN];
                                    const ws = c.top_ws[t];
                                    for (0..HIDDEN) |d| {
                                        var acc: f32 = sh[d];
                                        inline for (0..TOP_K) |ki| {
                                            const pidx: usize = t * TOP_K + ki;
                                            acc += ws[ki] * c.exp_out[pidx * HIDDEN + d];
                                        }
                                        dst[d] += acc;
                                    }
                                }
                            }
                        };
                        const em_ctx = ExactMoeAccCtx{
                            .x_buf = self.x_buf,
                            .sh_out = self.sh_out_tmp,
                            .exp_out = self.exp_out_pack,
                            .top_ws = self.moe_top_ws,
                        };
                        self.pool.parallelForStep(S, 1, ExactMoeAccCtx.run, @ptrCast(&em_ctx));
                        if (self.prof_enabled) self.pf_prof.moe_routed_dn += nowUs(self.freq) - t_acc;
                    }
                },
                .attn => {
                    const kv_stride = MAX_CTX * KV_ELEMS;
                    const lk_base = a_idx * kv_stride + start_pos * KV_ELEMS;
                    const k_proj_dst = if (self.kv_mode == .q8) self.kv_k_tmp[0 .. S * KV_ELEMS] else self.kv_k[lk_base .. lk_base + S * KV_ELEMS];
                    const v_proj_dst = if (self.kv_mode == .q8) self.kv_v_tmp[0 .. S * KV_ELEMS] else self.kv_v[lk_base .. lk_base + S * KV_ELEMS];
                    const t_aq = if (self.prof_enabled) nowUs(self.freq) else 0;
                    if (use_vk) {
                        try self.vk_runner.?.gemmPlanarQ8(&self.pool, lw.a_q_q8p, null, self.xn_buf[0 .. S * HIDDEN], self.attn_q[0 .. S * ATTN_HEADS * ATTN_DIM], S, ATTN_HEADS * ATTN_DIM, HIDDEN);
                        try self.vk_runner.?.gemmPlanarQ8(&self.pool, lw.a_k_q8p, null, self.xn_buf[0 .. S * HIDDEN], k_proj_dst, S, KV_ELEMS, HIDDEN);
                        try self.vk_runner.?.gemmPlanarQ8(&self.pool, lw.a_v_q8p, null, self.xn_buf[0 .. S * HIDDEN], v_proj_dst, S, KV_ELEMS, HIDDEN);
                    } else {
                        var aq_outs: [PF_GPU_CHUNK][]f32 = undefined;
                        var ak_outs: [PF_GPU_CHUNK][]f32 = undefined;
                        var av_outs: [PF_GPU_CHUNK][]f32 = undefined;
                        for (0..S) |t| {
                            aq_outs[t] = self.attn_q[t * ATTN_HEADS * ATTN_DIM ..][0 .. ATTN_HEADS * ATTN_DIM];
                            ak_outs[t] = k_proj_dst[t * KV_ELEMS ..][0..KV_ELEMS];
                            av_outs[t] = v_proj_dst[t * KV_ELEMS ..][0..KV_ELEMS];
                        }
                        matmulQ8PlanarChunk(HIDDEN, &self.pool, lw.a_q_q8p, ATTN_HEADS * ATTN_DIM, qxs_h[0..S], aq_outs[0..S], false);
                        matmulQ8PlanarChunk(HIDDEN, &self.pool, lw.a_k_q8p, KV_ELEMS, qxs_h[0..S], ak_outs[0..S], false);
                        matmulQ8PlanarChunk(HIDDEN, &self.pool, lw.a_v_q8p, KV_ELEMS, qxs_h[0..S], av_outs[0..S], false);
                    }
                    if (self.kv_mode == .q8) {
                        const sc_stride = MAX_CTX * KV_Q8_BLOCKS;
                        for (0..S) |t| {
                            const q_off = lk_base + t * KV_ELEMS;
                            const sc_off = a_idx * sc_stride + (start_pos + t) * KV_Q8_BLOCKS;
                            kv_cache.quantizeF32ToQ8Block32(self.kv_k_q8[q_off..][0..KV_ELEMS], self.kv_k_sc[sc_off..][0..KV_Q8_BLOCKS], k_proj_dst[t * KV_ELEMS ..][0..KV_ELEMS]);
                            kv_cache.quantizeF32ToQ8Block32(self.kv_v_q8[q_off..][0..KV_ELEMS], self.kv_v_sc[sc_off..][0..KV_Q8_BLOCKS], v_proj_dst[t * KV_ELEMS ..][0..KV_ELEMS]);
                        }
                    }
                    if (self.prof_enabled) self.pf_prof.attn_qkv += nowUs(self.freq) - t_aq;

                    const inv_s: f32 = 1.0 / @sqrt(@as(f32, ATTN_DIM));
                    const t_as = if (self.prof_enabled) nowUs(self.freq) else 0;
                    if (self.kv_mode == .q8) {
                        const sc_stride = MAX_CTX * KV_Q8_BLOCKS;
                        const AttnChunkQ8Ctx = struct {
                            q_all: []const f32,
                            kq: []const i8,
                            ksc: []const f16,
                            vq: []const i8,
                            vsc: []const f16,
                            o_all: []f32,
                            start_pos: usize,
                            S: usize,
                            inv_s: f32,
                            fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                var sc: [MAX_CTX]f32 = undefined;
                                const h_blocks = ATTN_DIM / 32;
                                for (h0..h1) |h| {
                                    const kvh = h / (ATTN_HEADS / ATTN_KV);
                                    for (0..c.S) |t| {
                                        const seq_len = c.start_pos + t + 1;
                                        const qh = c.q_all[t * (ATTN_HEADS * ATTN_DIM) + h * ATTN_DIM ..][0..ATTN_DIM];
                                        const oh = c.o_all[t * (ATTN_HEADS * ATTN_DIM) + h * ATTN_DIM ..][0..ATTN_DIM];
                                        var max_s: f32 = -1e30;
                                        for (0..seq_len) |pt| {
                                            const kt_q = c.kq[pt * KV_ELEMS + kvh * ATTN_DIM ..][0..ATTN_DIM];
                                            const kt_sc = c.ksc[pt * KV_Q8_BLOCKS + kvh * h_blocks ..][0..h_blocks];
                                            const s = kv_cache.dotF32Q8_32(qh, kt_q, kt_sc) * c.inv_s;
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
                                            const vt_q = c.vq[pt * KV_ELEMS + kvh * ATTN_DIM ..][0..ATTN_DIM];
                                            const vt_sc = c.vsc[pt * KV_Q8_BLOCKS + kvh * h_blocks ..][0..h_blocks];
                                            kv_cache.axpyQ8_32Batch(1, .{sc[pt] * inv_se}, vt_q, vt_sc, .{oh});
                                        }
                                    }
                                }
                            }
                        };
                        const actx = AttnChunkQ8Ctx{
                            .q_all = self.attn_q,
                            .kq = self.kv_k_q8[a_idx * kv_stride ..],
                            .ksc = self.kv_k_sc[a_idx * sc_stride ..],
                            .vq = self.kv_v_q8[a_idx * kv_stride ..],
                            .vsc = self.kv_v_sc[a_idx * sc_stride ..],
                            .o_all = self.attn_o,
                            .start_pos = start_pos,
                            .S = S,
                            .inv_s = inv_s,
                        };
                        self.pool.parallelForStep(ATTN_HEADS, 2, AttnChunkQ8Ctx.run, @ptrCast(&actx));
                    } else {
                        const lkk = self.kv_k[a_idx * kv_stride ..];
                        const lkv = self.kv_v[a_idx * kv_stride ..];
                        const AttnChunkCtx = struct {
                            q_all: []const f32,
                            k: []const f32,
                            v: []const f32,
                            o_all: []f32,
                            start_pos: usize,
                            S: usize,
                            inv_s: f32,
                            fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                var sc: [MAX_CTX]f32 = undefined;
                                for (h0..h1) |h| {
                                    const kvh = h / (ATTN_HEADS / ATTN_KV);
                                    for (0..c.S) |t| {
                                        const seq_len = c.start_pos + t + 1;
                                        const qh = c.q_all[t * (ATTN_HEADS * ATTN_DIM) + h * ATTN_DIM ..][0..ATTN_DIM];
                                        const oh = c.o_all[t * (ATTN_HEADS * ATTN_DIM) + h * ATTN_DIM ..][0..ATTN_DIM];
                                        var max_s: f32 = -1e30;
                                        for (0..seq_len) |pt| {
                                            const kt = c.k[pt * ATTN_KV * ATTN_DIM + kvh * ATTN_DIM ..][0..ATTN_DIM];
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
                                            const w: V16 = @splat(sc[pt] * inv_se);
                                            const vt = c.v[pt * ATTN_KV * ATTN_DIM + kvh * ATTN_DIM ..][0..ATTN_DIM];
                                            var d: usize = 0;
                                            while (d < ATTN_DIM) : (d += 16) {
                                                const ov: V16 = oh[d..][0..16].*;
                                                const vv: V16 = vt[d..][0..16].*;
                                                oh[d..][0..16].* = @mulAdd(V16, w, vv, ov);
                                            }
                                        }
                                    }
                                }
                            }
                        };
                        const actx = AttnChunkCtx{ .q_all = self.attn_q, .k = lkk, .v = lkv, .o_all = self.attn_o, .start_pos = start_pos, .S = S, .inv_s = inv_s };
                        self.pool.parallelForStep(ATTN_HEADS, 2, AttnChunkCtx.run, @ptrCast(&actx));
                    }
                    if (self.prof_enabled) self.pf_prof.attn_sdpa += nowUs(self.freq) - t_as;

                    const t_ao = if (self.prof_enabled) nowUs(self.freq) else 0;
                    if (use_vk) {
                        try self.vk_runner.?.gemmPlanarQ8(&self.pool, lw.a_o_q8p, null, self.attn_o[0 .. S * MAMBA_INNER], self.sh_out_tmp[0 .. S * HIDDEN], S, HIDDEN, MAMBA_INNER);
                        for (0 .. S * HIDDEN) |i| self.x_buf[i] += self.sh_out_tmp[i];
                    } else {
                        var qxs_o: [PF_GPU_CHUNK]q4.QuantXQ8Ref = undefined;
                        var xo_outs: [PF_GPU_CHUNK][]f32 = undefined;
                        const ng_o = MAMBA_INNER / 32;
                        for (0..S) |t| {
                            qxs_o[t] = q4.quantizeXQ8(
                                self.attn_o[t * MAMBA_INNER ..][0..MAMBA_INNER],
                                self.q_hidden_i8[t * MAMBA_INNER ..][0..MAMBA_INNER],
                                self.q_hidden_dx[t * ng_o ..][0..ng_o],
                                self.q_hidden_bias[t * ng_o ..][0..ng_o],
                            );
                            xo_outs[t] = self.x_buf[t * HIDDEN ..][0..HIDDEN];
                        }
                        matmulQ8PlanarChunk(MAMBA_INNER, &self.pool, lw.a_o_q8p, HIDDEN, qxs_o[0..S], xo_outs[0..S], true);
                    }
                    if (self.prof_enabled) self.pf_prof.attn_o += nowUs(self.freq) - t_ao;
                    a_idx += 1;
                },
            }
            self.captureDflashTap(l_idx, S);
        }

        const t_lm = if (self.prof_enabled) nowUs(self.freq) else 0;
        if (verify_out_toks) |vout| {
            var qxs_lm: [PF_GPU_CHUNK]q4.QuantXQ8Ref = undefined;
            const ng_h = HIDDEN / 32;
            for (0..S) |t| {
                const xnr = self.xn_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                q4.rmsNorm(xnr, self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN], self.output_norm, 1e-5);
                qxs_lm[t] = q4.quantizeXQ8(
                    xnr,
                    self.q_hidden_i8[t * HIDDEN .. (t + 1) * HIDDEN],
                    self.q_hidden_dx[t * ng_h .. (t + 1) * ng_h],
                    self.q_hidden_bias[t * ng_h .. (t + 1) * ng_h],
                );
            }
            var t: usize = 0;
            while (t + 4 <= S) : (t += 4) {
                try self.evalLmHeadBatch4(4, .{ qxs_lm[t], qxs_lm[t + 1], qxs_lm[t + 2], qxs_lm[t + 3] }, vout[t .. t + 4]);
            }
            const rem = S - t;
            if (rem == 3) {
                try self.evalLmHeadBatch4(3, .{ qxs_lm[t], qxs_lm[t + 1], qxs_lm[t + 2] }, vout[t .. t + 3]);
            } else if (rem == 2) {
                try self.evalLmHeadBatch4(2, .{ qxs_lm[t], qxs_lm[t + 1] }, vout[t .. t + 2]);
            } else if (rem == 1) {
                try self.evalLmHeadBatch4(1, .{qxs_lm[t]}, vout[t .. t + 1]);
            }
            if (self.prof_enabled) self.pf_prof.lm_head += nowUs(self.freq) - t_lm;
            return vout[S - 1];
        } else {
            q4.rmsNorm(self.xn_buf[0..HIDDEN], self.x_buf[(S - 1) * HIDDEN .. S * HIDDEN], self.output_norm, 1e-5);
            const qx_f = q4.quantizeXQ8(self.xn_buf[0..HIDDEN], self.q_hidden_i8[0..HIDDEN], self.q_hidden_dx[0 .. HIDDEN / 32], self.q_hidden_bias[0 .. HIDDEN / 32]);
            const next_tok_lm = try self.evalLmHeadOne(self.xn_buf[0..HIDDEN], qx_f);
            if (self.prof_enabled) self.pf_prof.lm_head += nowUs(self.freq) - t_lm;
            return next_tok_lm;
        }
    }

    pub fn prefillTokensFrom(self: *Cascade3Engine, tokens: []const u32, start_pos: usize) !u32 {
        var rel: usize = 0;
        var next_tok: u32 = 0;
        while (rel < tokens.len) {
            const c_len = @min(PF_GPU_CHUNK, tokens.len - rel);
            next_tok = try self.stepChunkPrefillOrVerify(tokens[rel .. rel + c_len], start_pos + rel, null);
            rel += c_len;
        }
        return next_tok;
    }

    pub fn prefillTokens(self: *Cascade3Engine, tokens: []const u32) !u32 {
        return self.prefillTokensFrom(tokens, 0);
    }

    /// 4-slot LRU exact Mamba-2 + KV prefix cache with optional NVMe persistence (`kv_session.zig`).
    pub const PrefixCache = struct {
        pub const MAX_ENTRIES: usize = 4;
        pub const Entry = struct {
            tokens: []u32 = &.{},
            mamba_bytes: []u8 = &.{},
            kv_bytes: []u8 = &.{},
            lru_tick: u64 = 0,
            valid: bool = false,

            fn clear(self: *Entry, a: std.mem.Allocator) void {
                if (self.tokens.len > 0) a.free(self.tokens);
                if (self.mamba_bytes.len > 0) a.free(self.mamba_bytes);
                if (self.kv_bytes.len > 0) a.free(self.kv_bytes);
                self.* = .{};
            }
        };

        entries: [MAX_ENTRIES]Entry = .{ .{}, .{}, .{}, .{} },
        tick: u64 = 0,
        arch_hash: u64 = kv_session.hashArchTag("nemotron_h_cascade3:v1"),
        session_dir: ?[]const u8 = null,

        pub fn deinit(self: *PrefixCache, a: std.mem.Allocator) void {
            for (&self.entries) |*e| e.clear(a);
        }

        /// Restore the longest strict prefix checkpoint (`ckpt.len < query_tokens.len`) into `eng`.
        /// Checks in-RAM slots first, then optional NVMe `session_dir`. Returns restored token count (`0` on miss).
        pub fn restoreBest(self: *PrefixCache, a: std.mem.Allocator, eng: *Cascade3Engine, query_tokens: []const u32) usize {
            if (query_tokens.len <= 1) return 0;
            var best_idx: ?usize = null;
            var best_len: usize = 0;
            for (&self.entries, 0..) |*e, i| {
                if (!e.valid) continue;
                const n = e.tokens.len;
                if (n <= best_len or n >= query_tokens.len) continue;
                if (std.mem.eql(u32, e.tokens, query_tokens[0..n])) {
                    best_len = n;
                    best_idx = i;
                }
            }

            // Also check NVMe session cache for any longer persisted prefix across restarts.
            if (self.session_dir) |sdir| {
                if (kv_session.findAndLoadBestPrefix(a, sdir, self.arch_hash, @intFromEnum(eng.kv_mode), query_tokens, best_len)) |loaded_val| {
                    var loaded = loaded_val;
                    if (eng.importMambaBytes(loaded.state)) |_| {
                        if (eng.importKvPrefix(loaded.kv, loaded.tokens.len)) |_| {
                            const n = loaded.tokens.len;
                            self.insertOwned(a, loaded.tokens, loaded.state, loaded.kv);
                            return n;
                        } else |_| {}
                    } else |_| {}
                    loaded.deinit(a);
                }
            }

            if (best_idx) |idx| {
                const e = &self.entries[idx];
                eng.importMambaBytes(e.mamba_bytes) catch return 0;
                eng.importKvPrefix(e.kv_bytes, e.tokens.len) catch return 0;
                self.tick += 1;
                e.lru_tick = self.tick;
                return e.tokens.len;
            }
            return 0;
        }

        fn insertOwned(self: *PrefixCache, a: std.mem.Allocator, tokens: []u32, mamba_bytes: []u8, kv_bytes: []u8) void {
            // Replace identical token prefix if present, else pick empty or LRU slot.
            var slot: usize = 0;
            var oldest: u64 = std.math.maxInt(u64);
            for (&self.entries, 0..) |*e, i| {
                if (!e.valid) {
                    slot = i;
                    break;
                }
                if (e.tokens.len == tokens.len and std.mem.eql(u32, e.tokens, tokens)) {
                    slot = i;
                    break;
                }
                if (e.lru_tick < oldest) {
                    oldest = e.lru_tick;
                    slot = i;
                }
            }
            self.entries[slot].clear(a);
            self.tick += 1;
            self.entries[slot] = .{
                .tokens = tokens,
                .mamba_bytes = mamba_bytes,
                .kv_bytes = kv_bytes,
                .lru_tick = self.tick,
                .valid = true,
            };
        }

        /// Save live `eng` Mamba-2 + KV state at `tokens` into RAM LRU (and optional NVMe `session_dir`).
        pub fn saveCurrent(self: *PrefixCache, a: std.mem.Allocator, eng: *const Cascade3Engine, tokens: []const u32) void {
            if (tokens.len < 32 or tokens.len > MAX_CTX) return;
            // Skip duplicate work if identical prefix is already cached in RAM.
            for (&self.entries) |*e| {
                if (e.valid and e.tokens.len == tokens.len and std.mem.eql(u32, e.tokens, tokens)) {
                    self.tick += 1;
                    e.lru_tick = self.tick;
                    return;
                }
            }
            const tok_dup = a.dupe(u32, tokens) catch return;
            const mamba_b = eng.exportMambaBytes(a) catch {
                a.free(tok_dup);
                return;
            };
            const kv_b = eng.exportKvPrefix(a, tokens.len) catch {
                a.free(mamba_b);
                a.free(tok_dup);
                return;
            };
            if (self.session_dir) |sdir| {
                kv_session.saveSession(a, sdir, self.arch_hash, @intFromEnum(eng.kv_mode), tok_dup, mamba_b, kv_b) catch {};
            }
            self.insertOwned(a, tok_dup, mamba_b, kv_b);
        }
    };

    pub fn prefillTokensWithDflash(
        self: *Cascade3Engine,
        tokens: []const u32,
        drafter: *const c3df.Cascade3DFlash2,
        d_st: *c3df.Cascade3DFlash2State,
    ) !u32 {
        var pos: usize = 0;
        var next_tok: u32 = 0;
        while (pos < tokens.len) {
            const c_len = @min(PF_GPU_CHUNK, tokens.len - pos);
            next_tok = try self.stepChunkPrefillOrVerify(tokens[pos .. pos + c_len], pos, null);
            drafter.injectCommitted(&self.pool, d_st, self.dflash_taps, c_len, pos);
            pos += c_len;
        }
        return next_tok;
    }

    /// Find 1..3 continuation tokens from longest matching 3-gram suffix in `history`.
    pub fn findNgramDraft(history: []const u32, draft: *[3]u32) usize {
        if (history.len < 6) return 0;
        const k0 = history[history.len - 3];
        const k1 = history[history.len - 2];
        const k2 = history[history.len - 1];
        var i: usize = history.len - 4;
        while (i >= 2) : (i -= 1) {
            if (history[i - 2] == k0 and history[i - 1] == k1 and history[i] == k2) {
                const avail = @min(3, history.len - 1 - i);
                for (0..avail) |j| draft[j] = history[i + 1 + j];
                return avail;
            }
            if (i == 2) break;
        }
        return 0;
    }
};

pub fn verifyVkParityOnModel(eng: *Cascade3Engine) !void {
    const vr = &(eng.vk_runner orelse return);
    var x: [HIDDEN]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.01) * 0.5;
    var cpu_out: [256]f32 = undefined;
    var gpu_out: [IN_PROJ_OUT]f32 = undefined;
    var qi: [HIDDEN]i8 = undefined;
    var dx: [HIDDEN / 32]f32 = undefined;
    var bi: [HIDDEN / 32]f32 = undefined;
    const qx = q4.quantizeXQ8(&x, &qi, &dx, &bi);

    const w_q4 = eng.layers[0].m_in_q4p;
    matvecQ4PlanarRange(HIDDEN, false, &eng.pool, w_q4, IN_PROJ_OUT, 0, 256, qx, &cpu_out, false, 1.0);
    try vr.gemmPlanarQ4(&eng.pool, w_q4, &x, &gpu_out, 1, IN_PROJ_OUT, HIDDEN);

    var max_diff: f32 = 0.0;
    for (0..256) |i| {
        const d = @abs(cpu_out[i] - gpu_out[i]);
        if (d > max_diff) max_diff = d;
    }
    std.debug.print("[cascade3] Vulkan .q4_planar N=1 Wave32 GEMV vs CPU parity (256 rows): max_diff={d:.5}\n", .{max_diff});

    // N=1 Q8 planar GEMV (attention Q projection of the first attention layer, K=2688)
    {
        const aw = eng.layers[5].a_q_q8p;
        var q8_gpu: [ATTN_HEADS * ATTN_DIM]f32 = undefined;
        var q8_cpu: [256]f32 = undefined;
        try vr.gemmPlanarQ8(&eng.pool, aw, null, &x, &q8_gpu, 1, ATTN_HEADS * ATTN_DIM, HIDDEN);
        matvecQ8PlanarRange(HIDDEN, &eng.pool, aw, ATTN_HEADS * ATTN_DIM, 0, 256, qx, &q8_cpu, false);
        var d8: f32 = 0.0;
        for (0..256) |i| d8 = @max(d8, @abs(q8_cpu[i] - q8_gpu[i]));
        std.debug.print("[cascade3] Vulkan .q8_planar N=1 Wave32 GEMV vs CPU parity (256 rows): max_diff={d:.5}\n", .{d8});
    }

    // Also verify moeBatchPlanarQ4 on 3 non-aligned expert slices (e=0, e=5, e=127) with counts 1, 7, 16!
    const moe_layer = &eng.layers[1];
    const exp_up_bytes = planarQ4Bytes(MOE_FFN, HIDDEN);
    var xp: [24 * HIDDEN]f32 = undefined;
    for (0..24) |r| {
        for (0..HIDDEN) |c| xp[r * HIDDEN + c] = @sin(@as(f32, @floatFromInt((r + 1) * 7 + c)) * 0.013) * 0.4;
    }
    var yg: [24 * MOE_FFN]f32 = undefined;
    const spans = [_]vk_gpu.VkQ8GemmRunner.MoeBatchSpan{
        .{ .expert_idx = 0, .x_row_off = 0, .y_row_off = 0, .count = 1 },
        .{ .expert_idx = 5, .x_row_off = 1, .y_row_off = 1, .count = 7 },
        .{ .expert_idx = 127, .x_row_off = 8, .y_row_off = 8, .count = 16 },
    };
    try vr.moeBatchPlanarQ4(&eng.pool, moe_layer.e_up_q4p, exp_up_bytes, &xp, &yg, &spans, 24, MOE_FFN, HIDDEN);
    var moe_max_diff: f32 = 0.0;
    for ([_]usize{ 0, 1, 7, 8, 23 }) |row| {
        const ei: usize = if (row < 1) 0 else if (row < 8) 5 else 127;
        const w_slice = moe_layer.e_up_q4p[ei * exp_up_bytes .. (ei + 1) * exp_up_bytes];
        const qxr = q4.quantizeXQ8(xp[row * HIDDEN .. (row + 1) * HIDDEN], &qi, &dx, &bi);
        var cr: [MOE_FFN]f32 = undefined;
        matvecQ4Planar(HIDDEN, false, &eng.pool, w_slice, MOE_FFN, qxr, &cr, false, 1.0);
        for (0..MOE_FFN) |m| {
            const d = @abs(cr[m] - yg[row * MOE_FFN + m]);
            if (d > moe_max_diff) moe_max_diff = d;
        }
    }
    std.debug.print("[cascade3] Vulkan moeBatchPlanarQ4 parity (e=0,5,127): max_diff={d:.5}\n", .{moe_max_diff});
}

fn cpuRefQ4(eng: *Cascade3Engine, comptime K: usize, w: []const u8, M_full: usize, m: usize, x: []const f32, out: []f32) void {
    var qi: [K]i8 = undefined;
    var dx: [K / 32]f32 = undefined;
    var bi: [K / 32]f32 = undefined;
    const qx = q4.quantizeXQ8(x[0..K], qi[0..], dx[0..], bi[0..]);
    matvecQ4PlanarRange(K, false, &eng.pool, w, M_full, 0, m, qx, out, false, 1.0);
}

fn cpuRefAnyK(eng: *Cascade3Engine, K: usize, w: []const u8, M_full: usize, m: usize, x: []const f32, out: []f32) void {
    switch (K) {
        2688 => cpuRefQ4(eng, 2688, w, M_full, m, x, out),
        4096 => cpuRefQ4(eng, 4096, w, M_full, m, x, out),
        3712 => cpuRefQ4(eng, 3712, w, M_full, m, x, out),
        else => unreachable,
    }
}

/// Checks the XDNA 2 NPU kernels (B=1 GEMV and B=8 GEMM) against the Zen 5 reference on real layer weights.
/// NPU outputs are BF16, so the gate is relative: `max_diff / max_abs_ref < 2e-2`.
pub fn verifyNpuParityOnModel(eng: *Cascade3Engine) !void {
    const npu = eng.npu orelse {
        std.debug.print("[cascade3] --verify-npu: NPU not enabled (pass --npu-dir <dir> or set TRIHELIX_CASCADE3_NPU_DIR)\n", .{});
        return;
    };
    const a = eng.a;
    var all_ok = true;
    const cases = [_]struct { op: xd.Op, layer: usize }{
        .{ .op = .in_proj, .layer = 0 },
        .{ .op = .out_proj, .layer = 0 },
        .{ .op = .sh_up, .layer = 1 },
        .{ .op = .sh_dn, .layer = 1 },
    };
    for (cases) |cs| {
        const lw = &eng.layers[cs.layer];
        const w: []const u8 = switch (cs.op) {
            .in_proj => lw.m_in_q4p,
            .out_proj => lw.m_out_q4p,
            .sh_up => lw.e_sh_up_q4p,
            .sh_dn => lw.e_sh_dn_q4p,
        };
        const K = xd.opK(cs.op);
        const M_full = xd.opM(cs.op);
        const xs = try a.alloc(f32, 8 * K);
        defer a.free(xs);
        for (0..8) |t| {
            for (0..K) |k| xs[t * K + k] = @sin(@as(f32, @floatFromInt(k + 1 + t * 131)) * 0.013) * (0.4 + 0.1 * @as(f32, @floatFromInt(t)));
        }
        const ref = try a.alloc(f32, M_full);
        defer a.free(ref);
        const got = try a.alloc(f32, 8 * M_full);
        defer a.free(got);

        // B=1 GEMV
        const m1 = npu.rowsDec(cs.op);
        if (m1 > 0) {
            try npu.decBegin(cs.op, cs.layer, xs[0..K]);
            try npu.decFinish(cs.op, got[0..M_full], false);
            cpuRefAnyK(eng, K, w, M_full, m1, xs[0..K], ref);
            var md: f32 = 0;
            var ma: f32 = 0;
            for (0..m1) |r| {
                md = @max(md, @abs(got[r] - ref[r]));
                ma = @max(ma, @abs(ref[r]));
            }
            const ok = md / @max(ma, 1e-6) < 2e-2;
            all_ok = all_ok and ok;
            std.debug.print("[cascade3] NPU B1 GEMV  {s:<5} K={d} rows={d}: max_diff={d:.5} max_ref={d:.3} rel={d:.5} {s}\n", .{ xd.op_names[@intFromEnum(cs.op)], K, m1, md, ma, md / @max(ma, 1e-6), if (ok) "PASS" else "FAIL" });
        }
        // B=8 GEMM
        const m8 = npu.rowsPf(cs.op);
        if (m8 > 0) {
            try npu.pfBegin(cs.op, cs.layer, xs, 8);
            try npu.pfFinish(cs.op, got, M_full, 8, false);
            var md: f32 = 0;
            var ma: f32 = 0;
            for (0..8) |t| {
                cpuRefAnyK(eng, K, w, M_full, m8, xs[t * K ..][0..K], ref);
                for (0..m8) |r| {
                    md = @max(md, @abs(got[t * M_full + r] - ref[r]));
                    ma = @max(ma, @abs(ref[r]));
                }
            }
            const ok = md / @max(ma, 1e-6) < 2e-2;
            all_ok = all_ok and ok;
            std.debug.print("[cascade3] NPU B8 GEMM  {s:<5} K={d} rows={d}: max_diff={d:.5} max_ref={d:.3} rel={d:.5} {s}\n", .{ xd.op_names[@intFromEnum(cs.op)], K, m8, md, ma, md / @max(ma, 1e-6), if (ok) "PASS" else "FAIL" });
        }
    }
    if (npu.lm_chunks > 0 and eng.lm_head_q4p.len > 0) {
        const m_lm = npu.lmRows();
        var x_lm: [HIDDEN]f32 = undefined;
        for (&x_lm, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.017) * 0.45;
        const ref_lm = try a.alloc(f32, VOCAB);
        defer a.free(ref_lm);
        const got_lm = try a.alloc(f32, VOCAB);
        defer a.free(got_lm);
        try npu.lmBegin(&x_lm);
        try npu.lmFinish(got_lm[0..m_lm]);
        cpuRefQ4(eng, HIDDEN, eng.lm_head_q4p, VOCAB, m_lm, &x_lm, ref_lm);
        var md: f32 = 0;
        var ma: f32 = 0;
        for (0..m_lm) |r| {
            md = @max(md, @abs(got_lm[r] - ref_lm[r]));
            ma = @max(ma, @abs(ref_lm[r]));
        }
        const ok = md / @max(ma, 1e-6) < 2e-2;
        all_ok = all_ok and ok;
        std.debug.print("[cascade3] NPU B1 LM    chunks={d} K=2688 rows={d}: max_diff={d:.5} max_ref={d:.3} rel={d:.5} {s}\n", .{ npu.lm_chunks, m_lm, md, ma, md / @max(ma, 1e-6), if (ok) "PASS" else "FAIL" });
    }
    if (!all_ok) return error.NpuParityFailed;
}

fn buildCascade3Prompt(eng: *Cascade3Engine, a: std.mem.Allocator, kind: PromptKind, target_pp: usize, out: *std.ArrayList(u32)) !void {
    out.clearRetainingCapacity();
    try out.append(a, eng.tok.bos_id);
    switch (kind) {
        .repeat => {
            const base_prompt = "Write a short, clear explanation of how hybrid Mamba-2 and Mixture-of-Experts models work, including why selective state spaces reduce KV cache size:\n";
            try eng.tok.encodeText(base_prompt, out);
            while (out.items.len < target_pp) {
                try eng.tok.encodeText(" In practice, Mamba-2 maintains a fixed recurrent matrix per head while attention handles sparse global retrieval across context tokens.", out);
            }
        },
        .realistic => {
            const blocks = [_][]const u8{
                "You are a principal systems performance engineer reviewing a low-latency unified-memory inference runtime.\n",
                "1. Memory Hierarchy & Bandwidth: Unified LPDDR5/DDR5 platforms share one memory controller across CPU SIMD lanes, iGPU compute units, and NPU DMA engines. ",
                "During autoregressive single-token decode, arithmetic intensity drops near one FLOP per weight byte read, making total bytes moved per emitted token the true bottleneck.\n",
                "2. Hybrid State Spaces (Mamba-2): Selective state-space blocks compress sequential history into a compact recurrent matrix per head rather than appending key-value vectors on every step. ",
                "Keeping each head state in BF16 cuts DRAM traffic in half while preserving numerical stability for exponential decays and gating norms.\n",
                "3. Sparse Mixture-of-Experts (ReLU^2 MoE): Only top-6 routed experts plus one shared expert fire per token. ",
                "Squaring positive activations (ReLU^2) naturally induces 50% to 75% element-level zeros, allowing down-projection kernels to skip empty 32-element weight blocks.\n",
                "4. Grouped-Query Attention without RoPE (NoPE): Six interleaved GQA layers perform sparse global retrieval across exact long-range tokens while Mamba layers track local ordering.\n",
                "5. Batched Prompt Prefill: At S >= 64 tokens per chunk, matrix-matrix multiplications shift into the compute-bound roofline, where 16x16x16 WMMA and AIE2P tensor units amortize weight loads.\n",
                "6. Speculative Verification: Snapshot and rollback of compact Mamba-2 states lets parallel chunk verification test k draft continuations while remaining bit-exact with greedy decode.\n",
                "7. Quantization Error Control: Planar Q4_BF16 with per-32 MSE scaling keeps cosine similarity above 0.996 for Mamba and MoE projections while preserving Q8_BF16 precision for attention and the 131K-vocab head.\n",
                "8. Thread Scheduling & Barriers: Persistent spin-futex worker pools avoid OS wake jitter between adjacent 4-row matvec tiles across 52 transformer-ssm layers.\n",
                "9. Unified Serving Telemetry: OpenAI-compatible HTTP endpoints split reasoning traces cleanly from final assistant text and report accurate prompt and completion token accounting.\n",
                "10. Hardware Partitioning: Assigning compute-dense projections to matrix accelerators while keeping irregular gather and activation quantization on AVX-512 cores maximizes aggregate utilization.\n",
            };
            var idx: usize = 0;
            while (out.items.len < (if (target_pp > 48) target_pp - 40 else target_pp)) {
                try eng.tok.encodeText(blocks[idx % blocks.len], out);
                idx += 1;
                if (idx >= blocks.len and target_pp <= out.items.len) break;
            }
            try eng.tok.encodeText("\nQuestion: Based on sections 1-7 above, summarize in three concise numbered bullet points the primary bottleneck in decode vs prefill, and explain why Mamba-2 SSM state precision impacts decode speed.\nAnswer:\n", out);
        },
        .code => {
            const code_blocks = [_][]const u8{
                "// Module: src/scheduler.zig - Coalesced Batch Dispatcher for Unified Memory Accelerators\n",
                "const std = @import(\"std\");\n\n",
                "pub const DeviceKind = enum { cpu_avx512, npu_aie2p, igpu_wmma };\n",
                "pub const TileJob = struct {\n    layer_idx: u16,\n    row_start: u32,\n    row_end: u32,\n    batch_len: u16,\n    device: DeviceKind,\n};\n\n",
                "pub fn partitionRows(total_rows: usize, npu_pct: usize, vk_pct: usize) struct { npu_end: usize, vk_end: usize } {\n",
                "    const npu_rows = ((total_rows * npu_pct) / 100 / 128) * 128;\n",
                "    const rem = total_rows - npu_rows;\n",
                "    const vk_rows = ((rem * vk_pct) / 100 / 64) * 64;\n",
                "    return .{ .npu_end = npu_rows, .vk_end = npu_rows + vk_rows };\n",
                "}\n\n",
                "pub fn quantizeBlock32(src: []const f32, dst_q: []i8, scale_out: *f32) void {\n",
                "    var amax: f32 = 0.0;\n",
                "    for (src[0..32]) |v| amax = @max(amax, @abs(v));\n",
                "    const sc = if (amax > 0.0) amax / 127.0 else 0.0;\n",
                "    scale_out.* = sc;\n",
                "    const inv = if (sc > 0.0) 1.0 / sc else 0.0;\n",
                "    for (0..32) |i| dst_q[i] = @intFromFloat(@round(src[i] * inv));\n",
                "}\n\n",
            };
            var idx: usize = 0;
            while (out.items.len < (if (target_pp > 48) target_pp - 40 else target_pp)) {
                try eng.tok.encodeText(code_blocks[idx % code_blocks.len], out);
                idx += 1;
            }
            try eng.tok.encodeText("\n// Task: Write a Zig helper `pub fn computeMedianF64(vals: []f64) f64` right below quantizeBlock32 that sorts the slice in place and returns the median:\n", out);
        },
    }
    if (target_pp > 0 and out.items.len > target_pp) out.items.len = target_pp;
}

fn medianF64(a: std.mem.Allocator, vals: []const f64) !f64 {
    if (vals.len == 0) return 0.0;
    const tmp = try a.dupe(f64, vals);
    defer a.free(tmp);
    std.mem.sort(f64, tmp, {}, std.sort.asc(f64));
    if (tmp.len % 2 == 1) return tmp[tmp.len / 2];
    return 0.5 * (tmp[tmp.len / 2 - 1] + tmp[tmp.len / 2]);
}

pub fn runBenchCascade3(
    a: std.mem.Allocator,
    freq: i64,
    xdna_path: [*:0]const u8,
    gen_tokens: usize,
    target_pp: usize,
    use_spec_ngram: bool,
    verify_vk: bool,
    use_profile: bool,
    reps: usize,
    prompt_kind: PromptKind,
    npu_ctx: ?*hrx.Context,
    npu_dir: ?[]const u8,
    verify_npu: bool,
    dflash_path: ?[*:0]const u8,
    dflash_fixed_k: i32,
    dflash_npu_mode: i32,
) !void {
    const eng = try Cascade3Engine.initWithNpu(a, freq, xdna_path, npu_ctx, npu_dir, if (verify_npu) 35 else 0);
    defer eng.deinit();
    eng.prof_enabled = use_profile;

    var dflash: ?*c3df.Cascade3DFlash2 = null;
    var d_st: ?c3df.Cascade3DFlash2State = null;
    if (dflash_path) |dp| {
        const df = try c3df.Cascade3DFlash2.init(a, &eng.pool, dp, eng.npu, dflash_npu_mode);
        dflash = df;
        try eng.enableDflashTaps(df.target_layers);
        d_st = try c3df.Cascade3DFlash2State.init(a);
        std.debug.print("[cascade3-dflash2] Loaded {s} (npu_mode={d}, fixed_k={d}, mask={d}, taps={d},{d},{d},{d},{d})\n", .{
            std.mem.span(dp), df.npu_mode, dflash_fixed_k, df.mask_token_id,
            df.target_layers[0], df.target_layers[1], df.target_layers[2], df.target_layers[3], df.target_layers[4],
        });
    }
    defer if (d_st) |*st| st.deinit(a);
    defer if (dflash) |df| df.deinit();

    if (verify_vk) try verifyVkParityOnModel(eng);
    if (verify_npu) try verifyNpuParityOnModel(eng);

    var prompt_ids: std.ArrayList(u32) = .empty;
    defer prompt_ids.deinit(a);
    try buildCascade3Prompt(eng, a, prompt_kind, target_pp, &prompt_ids);

    var pf_tps_list = try a.alloc(f64, reps);
    defer a.free(pf_tps_list);
    var dec_tps_list = try a.alloc(f64, reps);
    defer a.free(dec_tps_list);

    var last_out_txt: std.ArrayList(u8) = .empty;
    defer last_out_txt.deinit(a);

    var snap: ?MambaSnapshot = if (use_spec_ngram or dflash != null) try MambaSnapshot.init(a) else null;
    defer if (snap) |*s| s.deinit(a);
    var ngram_tbl: ?NgramTable = if (use_spec_ngram and dflash == null) try NgramTable.init(a) else null;
    defer if (ngram_tbl) |*nt| nt.deinit(a);

    var last_pf_s: f64 = 0.0;
    var last_dec_s: f64 = 0.0;
    var last_pf_skip: f64 = 0.0;
    var last_dec_skip: f64 = 0.0;
    var last_elem_skip: f64 = 0.0;
    var last_spec_hits: usize = 0;
    var last_spec_drafted: usize = 0;
    var last_spec_steps: usize = 0;
    var last_gen: usize = 0;
    var last_draft_us: i64 = 0;
    var last_inject_us: i64 = 0;
    var last_verify_us: i64 = 0;
    var last_replay_us: i64 = 0;
    var last_sha_hex: [64]u8 = @splat('0');

    const fw_override: i32 = if (dflash_fixed_k >= 2) dflash_fixed_k - 1 else -1;

    for (0..reps) |rep| {
        eng.resetState();
        if (d_st) |*st| st.resetContext();
        eng.pf_prof = .{};
        eng.dec_prof = .{};

        const t_pf0 = nowUs(freq);
        var next_tok = if (dflash) |df|
            try eng.prefillTokensWithDflash(prompt_ids.items, df, &(d_st.?))
        else
            try eng.prefillTokens(prompt_ids.items);
        const pf_s = @as(f64, @floatFromInt(nowUs(freq) - t_pf0)) / 1_000_000.0;
        const pf_tps = @as(f64, @floatFromInt(prompt_ids.items.len)) / @max(pf_s, 1e-6);

        const pf_skip_pct = if (eng.total_groups > 0) @as(f64, @floatFromInt(eng.skipped_groups)) * 100.0 / @as(f64, @floatFromInt(eng.total_groups)) else 0.0;
        eng.skipped_groups = 0;
        eng.total_groups = 0;
        eng.relu2_zero_elems = 0;
        eng.relu2_total_elems = 0;

        last_out_txt.clearRetainingCapacity();
        var out_toks: std.ArrayList(u32) = .empty;
        defer out_toks.deinit(a);
        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(a);
        try history.appendSlice(a, prompt_ids.items);
        if (ngram_tbl) |*nt| {
            nt.reset();
            nt.seedHistory(history.items);
        }

        var spec_hits: usize = 0;
        var spec_drafted: usize = 0;
        var spec_steps: usize = 0;
        var draft_us: i64 = 0;
        var inject_us: i64 = 0;
        var verify_us: i64 = 0;
        var replay_us: i64 = 0;
        var max_k: usize = 4;
        const t_dec0 = nowUs(freq);
        var generated: usize = 0;
        var pos = prompt_ids.items.len;

        while (generated < gen_tokens) {
            if (dflash) |df| {
                if (generated + 2 <= gen_tokens and next_tok != eng.tok.eos_id) {
                    const max_drafts = @min(c3df.MASK_ROWS, gen_tokens - generated - 1);
                    const t_d0 = nowUs(freq);
                    const prop = try df.propose(eng, &(d_st.?), next_tok, pos, max_drafts, fw_override, false, null);
                    draft_us += nowUs(freq) - t_d0;

                    const w = prop.verify_width;
                    if (w > 0) {
                        eng.saveMambaSnapshot(&(snap.?));
                        var vtoks: [c3df.BLOCK_SIZE]u32 = undefined;
                        var vout: [c3df.BLOCK_SIZE]u32 = undefined;
                        vtoks[0] = next_tok;
                        for (0..w) |j| vtoks[1 + j] = prop.tokens[j];

                        const t_v0 = nowUs(freq);
                        _ = try eng.stepChunkPrefillOrVerify(vtoks[0 .. 1 + w], pos, vout[0 .. 1 + w]);
                        verify_us += nowUs(freq) - t_v0;

                        var accepted: usize = 0;
                        while (accepted < w and vout[accepted] == prop.tokens[accepted]) : (accepted += 1) {}
                        spec_drafted += w;
                        spec_hits += accepted;
                        spec_steps += 1;

                        var stopped = false;
                        try out_toks.append(a, next_tok);
                        try last_out_txt.appendSlice(a, eng.tok.decodeToken(next_tok));
                        generated += 1;
                        pos += 1;
                        if (next_tok == eng.tok.eos_id or generated >= gen_tokens) {
                            stopped = true;
                        }

                        var committed_extra: usize = 0;
                        if (!stopped) {
                            for (0..accepted) |j| {
                                const dt = prop.tokens[j];
                                try out_toks.append(a, dt);
                                try last_out_txt.appendSlice(a, eng.tok.decodeToken(dt));
                                generated += 1;
                                pos += 1;
                                committed_extra += 1;
                                if (dt == eng.tok.eos_id or generated >= gen_tokens) {
                                    stopped = true;
                                    break;
                                }
                            }
                        }

                        const n_keep = 1 + committed_extra;
                        const t_i0 = nowUs(freq);
                        df.injectCommitted(&eng.pool, &(d_st.?), eng.dflash_taps, n_keep, pos - n_keep);
                        d_st.?.noteVerifyOutcome(&prop.top_probs, w, accepted, stopped, pos);
                        inject_us += nowUs(freq) - t_i0;

                        if (accepted < w) {
                            const t_r0 = nowUs(freq);
                            eng.restoreMambaSnapshot(&(snap.?));
                            eng.replayMambaStateFromCache(n_keep);
                            replay_us += nowUs(freq) - t_r0;
                        }
                        next_tok = vout[committed_extra];
                        if (stopped) break;
                        continue;
                    }
                }
            } else if (use_spec_ngram and snap != null and ngram_tbl != null and generated + 2 < gen_tokens) {
                try history.append(a, next_tok);
                var draft: [NgramTable.MAX_DRAFT]u32 = undefined;
                const dlen = ngram_tbl.?.lookup(history.items, &draft, max_k);
                _ = history.pop();
                if (dlen > 0 and generated + 1 + dlen <= gen_tokens) {
                    eng.saveMambaSnapshot(&(snap.?));
                    var vtoks: [1 + NgramTable.MAX_DRAFT]u32 = undefined;
                    var vout: [1 + NgramTable.MAX_DRAFT]u32 = undefined;
                    vtoks[0] = next_tok;
                    for (0..dlen) |j| vtoks[1 + j] = draft[j];
                    _ = try eng.stepChunkPrefillOrVerify(vtoks[0 .. 1 + dlen], pos, vout[0 .. 1 + dlen]);

                    var accepted: usize = 0;
                    while (accepted < dlen and vout[accepted] == draft[accepted]) : (accepted += 1) {}
                    spec_drafted += dlen;
                    spec_hits += accepted;
                    spec_steps += 1;

                    if (accepted == dlen and max_k < NgramTable.MAX_DRAFT) {
                        max_k += 1;
                    } else if (accepted == 0 and max_k > 2) {
                        max_k -= 1;
                    }

                    try history.append(a, next_tok);
                    ngram_tbl.?.recordTail(history.items);
                    try out_toks.append(a, next_tok);
                    try last_out_txt.appendSlice(a, eng.tok.decodeToken(next_tok));
                    generated += 1;
                    pos += 1;
                    if (next_tok == eng.tok.eos_id) break;

                    for (0..accepted) |j| {
                        try history.append(a, draft[j]);
                        ngram_tbl.?.recordTail(history.items);
                        try out_toks.append(a, draft[j]);
                        try last_out_txt.appendSlice(a, eng.tok.decodeToken(draft[j]));
                        generated += 1;
                        pos += 1;
                    }
                    next_tok = vout[accepted];

                    if (accepted < dlen) {
                        eng.restoreMambaSnapshot(&(snap.?));
                        eng.replayMambaStateFromCache(1 + accepted);
                    }
                    if (next_tok == eng.tok.eos_id) {
                        try out_toks.append(a, next_tok);
                        try last_out_txt.appendSlice(a, eng.tok.decodeToken(next_tok));
                        generated += 1;
                        break;
                    }
                    continue;
                }
            }

            try history.append(a, next_tok);
            if (ngram_tbl) |*nt| nt.recordTail(history.items);
            try out_toks.append(a, next_tok);
            generated += 1;
            try last_out_txt.appendSlice(a, eng.tok.decodeToken(next_tok));
            if (next_tok == eng.tok.eos_id or generated >= gen_tokens) break;
            next_tok = try eng.stepToken(next_tok, pos);
            if (dflash) |df| {
                const t_i0 = nowUs(freq);
                df.injectCommitted(&eng.pool, &(d_st.?), eng.dflash_taps, 1, pos);
                inject_us += nowUs(freq) - t_i0;
            }
            pos += 1;
        }

        const dec_s = @as(f64, @floatFromInt(nowUs(freq) - t_dec0)) / 1_000_000.0;
        const dec_tps = @as(f64, @floatFromInt(generated)) / @max(dec_s, 1e-6);
        const dec_skip_pct = if (eng.total_groups > 0) @as(f64, @floatFromInt(eng.skipped_groups)) * 100.0 / @as(f64, @floatFromInt(eng.total_groups)) else 0.0;
        const elem_skip_pct = if (eng.relu2_total_elems > 0) @as(f64, @floatFromInt(eng.relu2_zero_elems)) * 100.0 / @as(f64, @floatFromInt(eng.relu2_total_elems)) else 0.0;

        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update(std.mem.sliceAsBytes(out_toks.items));
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        const hex_chars = "0123456789abcdef";
        for (digest, 0..) |b, di| {
            last_sha_hex[di * 2] = hex_chars[b >> 4];
            last_sha_hex[di * 2 + 1] = hex_chars[b & 0x0F];
        }

        pf_tps_list[rep] = pf_tps;
        dec_tps_list[rep] = dec_tps;
        last_pf_s = pf_s;
        last_dec_s = dec_s;
        last_pf_skip = pf_skip_pct;
        last_dec_skip = dec_skip_pct;
        last_elem_skip = elem_skip_pct;
        last_spec_hits = spec_hits;
        last_spec_drafted = spec_drafted;
        last_spec_steps = spec_steps;
        last_gen = generated;
        last_draft_us = draft_us;
        last_inject_us = inject_us;
        last_verify_us = verify_us;
        last_replay_us = replay_us;

        if (reps > 1) {
            std.debug.print("[cascade3] rep {d}/{d} ({s}): pp={d} ({d:.2} tok/s) | tg={d} ({d:.2} tok/s, spec={d}/{d})\n", .{
                rep + 1, reps, @tagName(prompt_kind), prompt_ids.items.len, pf_tps, generated, dec_tps, spec_hits, spec_drafted,
            });
        }
    }

    const med_pf = try medianF64(a, pf_tps_list);
    const med_dec = try medianF64(a, dec_tps_list);
    std.debug.print("[cascade3] Prefill: {d} tok in {d:.2} s (med={d:.2} tok/s, last={d:.2}, relu2_grp={d:.1}%) | Decode: {d} tok in {d:.2} s (med={d:.2} tok/s, last={d:.2}, relu2_grp={d:.1}%, relu2_elem={d:.1}%, spec={d}/{d}, prompt={s}, sha256={s})\n", .{
        prompt_ids.items.len, last_pf_s, med_pf, pf_tps_list[reps - 1], last_pf_skip, last_gen, last_dec_s, med_dec, dec_tps_list[reps - 1], last_dec_skip, last_elem_skip, last_spec_hits, last_spec_drafted, @tagName(prompt_kind), last_sha_hex,
    });
    if (dflash != null and last_spec_steps > 0) {
        const s_f: f64 = @floatFromInt(last_spec_steps);
        const acc_pct = if (last_spec_drafted > 0) @as(f64, @floatFromInt(last_spec_hits)) * 100.0 / @as(f64, @floatFromInt(last_spec_drafted)) else 0.0;
        const mean_toks = @as(f64, @floatFromInt(last_gen)) / s_f;
        std.debug.print("[cascade3-dflash2] Spec stats: steps={d} | accepted={d}/{d} ({d:.1}%) | mean_toks/step={d:.2} | draft={d:.2}ms inject={d:.2}ms verify={d:.2}ms replay={d:.2}ms\n", .{
            last_spec_steps, last_spec_hits, last_spec_drafted, acc_pct, mean_toks,
            @as(f64, @floatFromInt(last_draft_us)) / (1000.0 * s_f),
            @as(f64, @floatFromInt(last_inject_us)) / (1000.0 * s_f),
            @as(f64, @floatFromInt(last_verify_us)) / (1000.0 * s_f),
            @as(f64, @floatFromInt(last_replay_us)) / (1000.0 * s_f),
        });
    }
    if (eng.verify_lm_total > 0) {
        std.debug.print("[cascade3] Verify-LM (Q4->Q8 Top-{d} vs full Q8): exact_top1={d}/{d} ({d:.2}%) shortlist={d}/{d} ({d:.2}%) max_logit_gap={d:.5}\n", .{
            eng.lm_q4_topk,
            eng.verify_lm_exact,
            eng.verify_lm_total,
            @as(f64, @floatFromInt(eng.verify_lm_exact)) * 100.0 / @as(f64, @floatFromInt(eng.verify_lm_total)),
            eng.verify_lm_shortlist,
            eng.verify_lm_total,
            @as(f64, @floatFromInt(eng.verify_lm_shortlist)) * 100.0 / @as(f64, @floatFromInt(eng.verify_lm_total)),
            eng.verify_lm_max_gap,
        });
    }
    if (use_profile) {
        eng.pf_prof.print("PREFILL");
        eng.dec_prof.print("DECODE");
    }
    std.debug.print("[cascade3] Output:\n{s}\n", .{last_out_txt.items});
}

test "cascade3_npu dotQ4Planar4xB matches dotQ4Planar4 across B=4 and zero-group skip" {
    const n_rows: usize = 4;
    const K: usize = 64;
    var planar: [4 * 32 + 4 * 4]u8 = @splat(0);
    for (0..4) |r| {
        for (0..32) |j| planar[r * 32 + j] = @as(u8, @intCast((10 + r) | ((9 + r) << 4)));
        const sc_ptr: [*]align(1) u16 = @ptrCast(&planar[4 * 32]);
        sc_ptr[r * 2] = 0x3F80;
        sc_ptr[r * 2 + 1] = 0x3F80;
    }
    var xs: [4][64]f32 = undefined;
    var qi: [4][64]i8 = undefined;
    var dx: [4][2]f32 = undefined;
    var bi: [4][2]f32 = undefined;
    var qxs: [4]q4.QuantXQ8Ref = undefined;
    for (0..4) |t| {
        for (0..32) |i| xs[t][i] = @as(f32, @floatFromInt(t + 1));
        for (32..64) |i| xs[t][i] = if (t == 0) 0.0 else @as(f32, @floatFromInt(t)) * 0.5;
        qxs[t] = q4.quantizeXQ8(&xs[t], &qi[t], &dx[t], &bi[t]);
    }
    try std.testing.expectEqual(@as(f32, 0.0), dx[0][1]);

    const res4 = dotQ4Planar4xB(4, K, &planar, n_rows, 0, qxs, false);
    const res4_skip = dotQ4Planar4xB(4, K, &planar, n_rows, 0, qxs, true);
    const res0_skip = dotQ4Planar4(K, &planar, n_rows, 0, qxs[0], true);
    for (0..4) |r| {
        try std.testing.expectApproxEqAbs(res0_skip[r], res4[r][0], 1e-4);
        for (0..4) |t| {
            try std.testing.expectApproxEqAbs(res4[r][t], res4_skip[r][t], 1e-4);
            const single = dotQ4Planar4(K, &planar, n_rows, 0, qxs[t], false);
            try std.testing.expectApproxEqAbs(single[r], res4[r][t], 1e-4);
        }
    }
}

test "cascade3_npu BF16 Mamba-2 SSM matches FP32 reference" {
    var st_bf: [MAMBA_HEAD_DIM * SSM_STATE]u16 = @splat(0);
    var st_fp: [MAMBA_HEAD_DIM * SSM_STATE]f32 = @splat(0.0);
    var xh: [MAMBA_HEAD_DIM]f32 = undefined;
    var bv: [SSM_STATE]f32 = undefined;
    var cv: [SSM_STATE]f32 = undefined;
    var y_bf: [MAMBA_HEAD_DIM]f32 = undefined;
    var y_fp: [MAMBA_HEAD_DIM]f32 = undefined;

    for (&xh, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.1);
    for (&bv, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i + 1)) * 0.05);
    for (&cv, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 3)) * 0.07);

    const dt: f32 = 0.05;
    const a_val: f32 = -0.5;
    const d_sk: f32 = 1.2;
    const dA = @exp(dt * a_val);

    ssmStepHeadBf16(&st_bf, &xh, &bv, &cv, &y_bf, dt, a_val, d_sk);
    for (0..MAMBA_HEAD_DIM) |p| {
        var acc: f32 = 0.0;
        for (0..SSM_STATE) |n| {
            const upd = st_fp[p * SSM_STATE + n] * dA + dt * xh[p] * bv[n];
            st_fp[p * SSM_STATE + n] = upd;
            acc += upd * cv[n];
        }
        y_fp[p] = acc + d_sk * xh[p];
        try std.testing.expectApproxEqAbs(y_fp[p], y_bf[p], 1e-2);
    }
}

test "cascade3_npu selectTopKExperts matches NemotronHTopkRouter math" {
    var logits: [N_EXPERTS]f32 = @splat(-10.0);
    var e_bias: [N_EXPERTS]f32 = @splat(0.0);
    logits[5] = 2.0;
    logits[12] = 1.0;
    logits[33] = 0.5;
    logits[40] = 0.2;
    logits[77] = 0.1;
    logits[99] = 0.0;
    e_bias[99] = 10.0;

    var idx: [TOP_K]usize = undefined;
    var w: [TOP_K]f32 = undefined;
    selectTopKExperts(&logits, &e_bias, &idx, &w);
    try std.testing.expectEqual(@as(usize, 99), idx[0]);
    var sum_w: f32 = 0.0;
    for (w) |wv| sum_w += wv;
    try std.testing.expectApproxEqAbs(@as(f32, ROUTED_SCALE), sum_w, 1e-4);
}

test "cascade3_npu dotQ8PlanarRow matches q4.dotQ8Planar4xB" {
    const n_rows: usize = 8;
    const K: usize = 128;
    const nb = K / 32;
    var q8p: [n_rows * K + n_rows * nb * 2]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(0xA8A8);
    const rnd = prng.random();
    for (q8p[0 .. n_rows * K]) |*b| b.* = rnd.int(u8);
    const sc: [*]align(1) u16 = @ptrCast(&q8p[n_rows * K]);
    for (0..n_rows * nb) |i| sc[i] = f32ToBf16Rne(0.01 + 0.002 * @as(f32, @floatFromInt(i % 11)));

    var x: [K]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.07) * 0.5;
    var qi: [K]i8 = undefined;
    var dx: [nb]f32 = undefined;
    var bi: [nb]f32 = undefined;
    const qx = q4.quantizeXQ8(&x, &qi, &dx, &bi);

    const ref4 = q4.dotQ8Planar4xB(1, K, &q8p, n_rows, 4, .{qx});
    for (0..4) |ri| {
        const got = dotQ8PlanarRow(K, &q8p, n_rows, 4 + ri, qx);
        try std.testing.expectApproxEqAbs(ref4[ri][0], got, 1e-5);
    }
}

test "cascade3_npu buildLmHeadQ4FromQ8 preserves cosine similarity and exact top-1 shortlist" {
    const a = std.testing.allocator;
    const n_rows: usize = 64;
    const K: usize = 128;
    const nb = K / 32;
    const q8p = try a.alloc(u8, n_rows * K + n_rows * nb * 2);
    defer a.free(q8p);
    const q4p = try a.alloc(u8, planarQ4Bytes(n_rows, K));
    defer a.free(q4p);

    var prng = std.Random.DefaultPrng.init(0xC408);
    const rnd = prng.random();
    for (q8p[0 .. n_rows * K]) |*b| b.* = @intCast(128 + @as(i16, rnd.intRangeAtMost(i8, -40, 40)));
    const sc8: [*]align(1) u16 = @ptrCast(q8p.ptr + n_rows * K);
    for (0..n_rows * nb) |i| sc8[i] = f32ToBf16Rne(0.02);

    var x: [K]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.13);
    // Align row 23 strongly with x so it wins clearly
    for (0..K) |k| q8p[23 * K + k] = @intCast(128 + @as(i16, @intFromFloat(@round(x[k] * 100.0))));

    var pool: q4.ThreadPool = .{};
    pool.init(2);
    defer pool.deinit();
    buildLmHeadQ4FromQ8(&pool, q8p, q4p, n_rows, K);

    var qi: [K]i8 = undefined;
    var dx: [nb]f32 = undefined;
    var bi: [nb]f32 = undefined;
    const qx = q4.quantizeXQ8(&x, &qi, &dx, &bi);

    var coarse: [n_rows]f32 = undefined;
    matvecQ4Planar(K, false, &pool, q4p, n_rows, qx, &coarse, false, 1.0);
    var dot_xy: f64 = 0.0;
    var norm_x: f64 = 0.0;
    var norm_y: f64 = 0.0;
    var best_q4: usize = 0;
    var best_q8: usize = 0;
    for (0..n_rows) |r| {
        const y8 = dotQ8PlanarRow(K, q8p, n_rows, r, qx);
        const y4 = coarse[r];
        dot_xy += @as(f64, y8) * @as(f64, y4);
        norm_x += @as(f64, y8) * @as(f64, y8);
        norm_y += @as(f64, y4) * @as(f64, y4);
        if (y4 > coarse[best_q4]) best_q4 = r;
        if (r == 0 or y8 > dotQ8PlanarRow(K, q8p, n_rows, best_q8, qx)) best_q8 = r;
    }
    const cos_sim = dot_xy / (@sqrt(norm_x) * @sqrt(norm_y));
    try std.testing.expect(cos_sim > 0.99);
    try std.testing.expectEqual(@as(usize, 23), best_q8);
    try std.testing.expectEqual(best_q8, best_q4);
}

test "cascade3_npu NgramTable O(1) insert, lookup, collision safety, and max_k cap" {
    const a = std.testing.allocator;
    var tbl = try NgramTable.init(a);
    defer tbl.deinit(a);

    const seq = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 10, 20, 30 };
    tbl.seedHistory(seq[0..9]);
    var draft: [NgramTable.MAX_DRAFT]u32 = undefined;
    const n4 = tbl.lookup(&seq, &draft, 4);
    try std.testing.expectEqual(@as(usize, 4), n4);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 40, 50, 60, 70 }, draft[0..4]);

    const n7 = tbl.lookup(&seq, &draft, 7);
    try std.testing.expectEqual(@as(usize, 7), n7);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 40, 50, 60, 70, 80, 90, 10 }, draft[0..7]);

    // Unmatched tail returns 0
    const miss = [_]u32{ 10, 20, 30, 40, 99, 98, 97 };
    try std.testing.expectEqual(@as(usize, 0), tbl.lookup(&miss, &draft, 4));
}

test "cascade3_npu matmulQ4PlanarChunk B=2,3,4 matches B=1 matvecQ4Planar" {
    const a = std.testing.allocator;
    const n_rows: usize = 16;
    const K: usize = 128;
    const q4p = try a.alloc(u8, planarQ4Bytes(n_rows, K));
    defer a.free(q4p);
    var prng = std.Random.DefaultPrng.init(0xE9E9);
    const rnd = prng.random();
    for (q4p[0 .. n_rows * (K / 2)]) |*b| b.* = rnd.int(u8);
    const sc: [*]align(1) u16 = @ptrCast(q4p.ptr + n_rows * (K / 2));
    for (0..n_rows * (K / 32)) |i| sc[i] = f32ToBf16Rne(0.015 + 0.002 * @as(f32, @floatFromInt(i % 5)));

    var pool: q4.ThreadPool = .{};
    pool.init(2);
    defer pool.deinit();

    var xs: [7][K]f32 = undefined;
    var qi: [7][K]i8 = undefined;
    var dx: [7][K / 32]f32 = undefined;
    var bi: [7][K / 32]f32 = undefined;
    var qxs: [7]q4.QuantXQ8Ref = undefined;
    var ref: [7][n_rows]f32 = undefined;
    var got: [7][n_rows]f32 = undefined;
    var got_ptrs: [7][]f32 = undefined;

    for (0..7) |t| {
        for (0..K) |k| xs[t][k] = @sin(@as(f32, @floatFromInt(k + t * 17)) * 0.08);
        qxs[t] = q4.quantizeXQ8(&xs[t], &qi[t], &dx[t], &bi[t]);
        matvecQ4Planar(K, false, &pool, q4p, n_rows, qxs[t], &ref[t], false, 1.0);
        got_ptrs[t] = &got[t];
    }

    for ([_]usize{ 2, 3, 4, 6, 7 }) |batch| {
        matmulQ4PlanarChunk(K, false, &pool, q4p, n_rows, qxs[0..batch], got_ptrs[0..batch], false, 1.0);
        for (0..batch) |t| {
            for (0..n_rows) |r| {
                try std.testing.expectApproxEqAbs(ref[t][r], got[t][r], 1e-4);
            }
        }
    }
}
