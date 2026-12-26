//! Full 40-layer Qwen4-35B-A3B (`qwen4exp`) Batched `B=1..4` Universal Single-PDI + Built-In `blk.40` MTP Engine.
//!
//! Breakthrough architecture combining:
//!   - **Universal `B=1..4` Batched Single-PDI (`universal_int4_b4.xclbin`, `pdi_ordinal=0`):**
//!     Reads each INT4 weight matrix ONCE from DDR5 for up to 4 tokens (`102.5 GB/s` eff raw INT4 /
//!     `364 GB/s` FP16-eq on 32-core XDNA 2 NPU!), accelerating BOTH `B=4` prompt prefill AND `B=4`
//!     speculative verification of 3 drafted tokens + 1 base token.
//!   - **Batched `B=1..4` Zen 5 AVX-512 (`dotQ8F32Batch`, `ironTileMatvecBatchAvx512`, `dotF32Batch`):**
//!     Reads Hyper-Connections (`81x Q8_0`), Output projections (`40x`), Router (`40x`), and
//!     deduplicated MoE experts ONCE across all `B` batch tokens over the exact same unified IRON INT4 BOs!
//!   - **Built-In `blk.40` (`nextn`) MTP Speculative Drafter + `O(1)` Pointer-Swap GDN Rollback:**
//!     Auto-loads the 1-layer Full-Attention + MoE `blk.40.nextn` drafter directly from the main GGUF
//!     and performs mathematically lossless greedy verification (bit-identical output to `B=1` decode!).
//!
//! Environment tuning knobs:
//!   - `ZIG_XDNA_THREADS`       (default 12) : Zen 5 dynamic work-stealing thread pool size
//!   - `ZIG_XDNA_MTP_K`         (default 3)  : Draft tokens per step (`0` = disable MTP, `1..3` = B=2..4 verify)
//!   - `ZIG_XDNA_MTP_LM_CHUNKS` (default 21) : Draft LM-head chunks (`21` = full 248,320 vocab; e.g. `8` = fast draft shortlist w/ 100% lossless full-vocab verify!)

const std = @import("std");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const gguf = @import("gguf.zig");
const xfmt = @import("xdna_format.zig");
const q4 = @import("qwen4_ops.zig");
const kv_cache = @import("kv_cache.zig");
const kv_session = @import("kv_session.zig");
const tok_mod = @import("tokenizer.zig");
const samp = @import("sampling.zig");
const vk_gpu = @import("vk_gpu.zig");
const vk_spv = @import("vk_spv.zig");
const df2 = @import("dflash2_npu.zig");
const win = hrx.win;

const V8 = @Vector(8, f32);
const V16 = @Vector(16, f32);

const B4_SLOT_I32: usize = 4112;
const C4_SLOT_BF16: usize = 128;
const MAX_B: usize = 8;

const N_LAYERS: usize = 40;
const HIDDEN: usize = 2048;
const HC: usize = 4;
const HC_DIM: usize = HC * HIDDEN; // 8192
const HC_LR: usize = 256;
const N_EXP: usize = 256;
const TOP_K: usize = 8;
const EXP_FF: usize = 512;
const EXP_SLAB_BYTES: usize = iron.matrixBytes(EXP_FF, HIDDEN); // 589,824 B

fn readEnvUsize(name: [*:0]const u8, default_val: usize) usize {
    var buf: [64]u8 = undefined;
    const s = hrx.getEnvCompat(name, &buf) orelse return default_val;
    return std.fmt.parseInt(usize, s, 10) catch default_val;
}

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
    _ = win.QueryPerformanceCounter(&t);
    return @as(f64, @floatFromInt(t)) * 1_000_000.0 / @as(f64, @floatFromInt(freq));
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

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

inline fn softplus(x: f32) f32 {
    if (x > 20.0) return x;
    return @log(1.0 + @exp(x));
}

fn l2NormInPlace(v: []f32, eps: f32) void {
    var ss: f32 = 0.0;
    for (v) |x| ss += x * x;
    const inv = 1.0 / @sqrt(ss + eps);
    for (v) |*x| x.* *= inv;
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

/// Fill Universal `B=1..4` NPU input BO (`b_hdr[0..3]` + vectorized AVX-512 BF16 activations).
fn fillUnivB4(buf_b: *hrx.Buffer, K: usize, mi: usize, M: usize, batch: usize, xs: *const [MAX_B][HIDDEN]f32) void {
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
        var k: usize = 0;
        while (k + 16 <= K) : (k += 16) {
            const bits: U16V = @bitCast(@as(V16, xs[t][k..][0..16].*));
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

const B16_SLOT_I32: usize = 9232;
const C16_SLOT_BF16: usize = 128;
const PF_B16_SLOTS: usize = 32;
const PF_MAX: usize = 1024; // 1024 tokens/chunk -> halves 17.34 GB MoE reads & fills 100% of BN=32 WMMA tiles!
const B16_SLOT_BYTES: usize = B16_SLOT_I32 * 4;
const C16_SLOT_BYTES_12K: usize = ((12288 / 8) * C16_SLOT_BF16) * 2;
const C16_SLOT_BYTES_9K: usize = ((9216 / 8) * C16_SLOT_BF16) * 2;
const C16_SLOT_BYTES_OUT: usize = ((2048 / 4) * C16_SLOT_BF16) * 2;

/// Quantize & pack up to 8 activation vectors (`K=4096`, `m_input=4`, `M=2048`) into an L1-hot stack buffer,
/// then copy sequentially into DMA BO `dst_ptr` for `txn_b16_attn_gdn_out.bin`!
fn fillUnivB16K4kSlot(dst_ptr: [*]u8, xs_flat: []const f32, n_valid_in: usize) void {
    var pkt: [B16_SLOT_I32]i32 align(64) = undefined;
    pkt[0] = 4096;
    pkt[1] = 4;
    pkt[2] = (HIDDEN / 32) / 4;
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
        const k0 = g * 32;
        const base0 = (g * 2 + 0) * 128;
        const base1 = (g * 2 + 1) * 128;
        for (0..n_valid) |t| {
            const s = xs_flat[t * 4096 + k0 ..][0..32];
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

/// SIMD 8-wide BF16->F32 unpack from DMA BO `src_ptr` for `K=4096, m_input=4, B=8` (`M=2048`).
fn unpackUnivC16K4kSlot(src_ptr: [*]const u8, n_valid: usize, out_rows: [][HIDDEN]f32) void {
    const y_u16: [*]const u16 = @ptrCast(@alignCast(src_ptr));
    const n_chunks = HIDDEN / 4;
    const nv = @min(8, n_valid);
    const sh16: @Vector(8, u5) = @splat(16);
    for (0..n_chunks) |ch| {
        const base_c = ch * C16_SLOT_BF16;
        const row0 = ch * 4;
        var blk: [4][8]f32 = undefined;
        inline for (0..4) |r| {
            const v8_u16: @Vector(8, u16) = y_u16[base_c + r * 8 ..][0..8].*;
            const v8_f32: V8 = @bitCast(@as(@Vector(8, u32), v8_u16) << sh16);
            blk[r] = v8_f32;
        }
        for (0..nv) |t| {
            const dst = out_rows[t][row0..][0..4];
            inline for (0..4) |r| dst[r] = blk[r][t];
        }
    }
}

/// Quantize & pack up to 16 activation vectors (`K=2048`) into an L1-hot stack buffer,
/// then copy once sequentially into Write-Combining DMA memory `dst_ptr` (avoids 32K strided byte writes to WC RAM!).
fn fillUnivB16Slot(dst_ptr: [*]u8, M: usize, xs: []const [HIDDEN]f32) void {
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
    const n_valid: usize = @min(16, xs.len);
    const abs_lim: V16 = @splat(127.0);
    const neg_lim: V16 = @splat(-127.0);

    for (0..n_groups) |g| {
        const k0 = g * 32;
        for (0..n_valid) |t| {
            const s = xs[t][k0 .. k0 + 32];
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

/// SIMD 16-wide BF16->F32 unpack from DMA BO `src_ptr` with 8-row L1 transpose (eliminates 48KB strided stores!).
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

const UniqExpN = struct {
    eid: u16 = 0,
    cnt: u16 = 0,
    toks: [PF_MAX]u16 = undefined,
    slots: [PF_MAX]u8 = undefined,
};

const PrefillProf = struct {
    enabled: bool = false,
    ple_us: f64 = 0,
    hc_us: f64 = 0,
    npu_qkv_us: f64 = 0,
    gdn_attn_us: f64 = 0,
    out_us: f64 = 0,
    router_us: f64 = 0,
    moe_gu_us: f64 = 0,
    moe_dn_us: f64 = 0,
    moe_sh_us: f64 = 0,
    mtp_kv_us: f64 = 0,
};

/// Pre-allocated zero-malloc scratch buffers for compute-bound `B <= 256` prefill (`~78 MB` total).
const PrefillScratch = struct {
    rhc: [][HC_DIM]f32,
    cur: [][HIDDEN]f32,
    inj: [][HC]f32,
    bout: [][HIDDEN]f32,
    qkv: []f32, // PF_MAX * 12288
    mo4k: []f32, // PF_MAX * 4096
    q_all: [][4096]f32,
    g_all: [][4096]f32,
    ba_out: []f32, // PF_MAX * 64
    betas: [][32]f32,
    decays: [][32]f32,

    hc_xn: [][HC_DIM]f32,
    hc_lo: []f32, // PF_MAX * (HC_LR + HC)
    hc_gate: []f32, // PF_MAX * HC_DIM

    q8_8k_q: [][HC_DIM]i8,
    q8_8k_dx: [][HC_DIM / 32]f32,
    q8_8k_b: [][HC_DIM / 32]f32,
    q8_refs: []q4.QuantXQ8Ref,

    i4_4k_qe: [][4096 / 2]i8,
    i4_4k_qo: [][4096 / 2]i8,
    i4_4k_dx: [][4096 / 32]f32,
    i4_4k_b8: [][4096 / 32]f32,
    i4_refs: []q4.QuantXIronRef,

    ulist: []UniqExpN,
    router_logits: []f32, // PF_MAX * N_EXP
    top_idx: [][TOP_K]u16,
    top_w: [][TOP_K]f32,
    mid_qe: [][TOP_K][EXP_FF / 2]i8,
    mid_qo: [][TOP_K][EXP_FF / 2]i8,
    mid_dx: [][TOP_K][EXP_FF / 32]f32,
    mid_b8: [][TOP_K][EXP_FF / 32]f32,
    mid_qrefs: [][TOP_K]q4.QuantXIronRef,
    smid: [][EXP_FF]f32,
    sh_gates: []f32,

    mtp_eh_qe: [][HC][2048]i8,
    mtp_eh_qo: [][HC][2048]i8,
    mtp_eh_dx: [][HC][4096 / 32]f32,
    mtp_eh_b8: [][HC][4096 / 32]f32,
    mtp_eh_refs: []q4.QuantXIronRef,
    mtp_rhc: [][HC_DIM]f32,
    mtp_kv: []f32,
    dflash_taps: [][df2.FEAT_DIM]f32,

    fn init(a: std.mem.Allocator) !PrefillScratch {
        return .{
            .rhc = try a.alloc([HC_DIM]f32, PF_MAX),
            .cur = try a.alloc([HIDDEN]f32, PF_MAX),
            .inj = try a.alloc([HC]f32, PF_MAX),
            .bout = try a.alloc([HIDDEN]f32, PF_MAX),
            .qkv = try a.alloc(f32, PF_MAX * 12288),
            .mo4k = try a.alloc(f32, PF_MAX * 4096),
            .q_all = try a.alloc([4096]f32, PF_MAX),
            .g_all = try a.alloc([4096]f32, PF_MAX),
            .ba_out = try a.alloc(f32, PF_MAX * 64),
            .betas = try a.alloc([32]f32, PF_MAX),
            .decays = try a.alloc([32]f32, PF_MAX),
            .hc_xn = try a.alloc([HC_DIM]f32, PF_MAX),
            .hc_lo = try a.alloc(f32, PF_MAX * (HC_LR + HC)),
            .hc_gate = try a.alloc(f32, PF_MAX * HC_DIM),
            .q8_8k_q = try a.alloc([HC_DIM]i8, PF_MAX),
            .q8_8k_dx = try a.alloc([HC_DIM / 32]f32, PF_MAX),
            .q8_8k_b = try a.alloc([HC_DIM / 32]f32, PF_MAX),
            .q8_refs = try a.alloc(q4.QuantXQ8Ref, PF_MAX),
            .i4_4k_qe = try a.alloc([4096 / 2]i8, PF_MAX),
            .i4_4k_qo = try a.alloc([4096 / 2]i8, PF_MAX),
            .i4_4k_dx = try a.alloc([4096 / 32]f32, PF_MAX),
            .i4_4k_b8 = try a.alloc([4096 / 32]f32, PF_MAX),
            .i4_refs = try a.alloc(q4.QuantXIronRef, PF_MAX),
            .ulist = try a.alloc(UniqExpN, N_EXP + 1),
            .router_logits = try a.alloc(f32, PF_MAX * N_EXP),
            .top_idx = try a.alloc([TOP_K]u16, PF_MAX),
            .top_w = try a.alloc([TOP_K]f32, PF_MAX),
            .mid_qe = try a.alloc([TOP_K][EXP_FF / 2]i8, PF_MAX),
            .mid_qo = try a.alloc([TOP_K][EXP_FF / 2]i8, PF_MAX),
            .mid_dx = try a.alloc([TOP_K][EXP_FF / 32]f32, PF_MAX),
            .mid_b8 = try a.alloc([TOP_K][EXP_FF / 32]f32, PF_MAX),
            .mid_qrefs = try a.alloc([TOP_K]q4.QuantXIronRef, PF_MAX),
            .smid = try a.alloc([EXP_FF]f32, PF_MAX),
            .sh_gates = try a.alloc(f32, PF_MAX),
            .mtp_eh_qe = try a.alloc([HC][2048]i8, PF_MAX),
            .mtp_eh_qo = try a.alloc([HC][2048]i8, PF_MAX),
            .mtp_eh_dx = try a.alloc([HC][4096 / 32]f32, PF_MAX),
            .mtp_eh_b8 = try a.alloc([HC][4096 / 32]f32, PF_MAX),
            .mtp_eh_refs = try a.alloc(q4.QuantXIronRef, PF_MAX * HC),
            .mtp_rhc = try a.alloc([HC_DIM]f32, PF_MAX),
            .mtp_kv = try a.alloc(f32, PF_MAX * 1024),
            .dflash_taps = try a.alloc([df2.FEAT_DIM]f32, PF_MAX),
        };
    }

    fn deinit(self: *PrefillScratch, a: std.mem.Allocator) void {
        a.free(self.dflash_taps);
        a.free(self.mtp_kv);
        a.free(self.mtp_rhc);
        a.free(self.mtp_eh_refs);
        a.free(self.mtp_eh_b8);
        a.free(self.mtp_eh_dx);
        a.free(self.mtp_eh_qo);
        a.free(self.mtp_eh_qe);
        a.free(self.sh_gates);
        a.free(self.smid);
        a.free(self.mid_qrefs);
        a.free(self.mid_b8);
        a.free(self.mid_dx);
        a.free(self.mid_qo);
        a.free(self.mid_qe);
        a.free(self.top_w);
        a.free(self.top_idx);
        a.free(self.router_logits);
        a.free(self.ulist);
        a.free(self.i4_refs);
        a.free(self.i4_4k_b8);
        a.free(self.i4_4k_dx);
        a.free(self.i4_4k_qo);
        a.free(self.i4_4k_qe);
        a.free(self.q8_refs);
        a.free(self.q8_8k_b);
        a.free(self.q8_8k_dx);
        a.free(self.q8_8k_q);
        a.free(self.hc_gate);
        a.free(self.hc_lo);
        a.free(self.hc_xn);
        a.free(self.decays);
        a.free(self.betas);
        a.free(self.ba_out);
        a.free(self.g_all);
        a.free(self.q_all);
        a.free(self.mo4k);
        a.free(self.qkv);
        a.free(self.bout);
        a.free(self.inj);
        a.free(self.cur);
        a.free(self.rhc);
    }
};

/// Single-pass `B=N` Q8_0 x Q8_0 VNNI 4x4 GEMM (`n_rows % 4 == 0`, `K % 64 == 0`):
/// Uses 16-row (64B aligned) groups for large matrices (`>=1024`) and 4-row groups for small matrices (`<=260`)!
fn matvecQ8PrefillN(
    pool: *q4.ThreadPool,
    w_q8: []const u8,
    n_rows: usize,
    K: usize,
    qxs: []const q4.QuantXQ8Ref,
    out_flat: []f32,
    out_stride: usize,
) void {
    const rb = (K / 32) * 34;
    const grp: usize = if (n_rows >= 1024) 16 else 4;
    const n_groups = (n_rows + grp - 1) / grp;
    const Ctx = struct {
        w: []const u8,
        q: []const q4.QuantXQ8Ref,
        out: []f32,
        n_rows: usize,
        grp: usize,
        stride: usize,
        rb: usize,
        K: usize,
        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const n = c.q.len;
            for (g0..g1) |gi| {
                const r_start = gi * c.grp;
                const r_end = @min(r_start + c.grp, c.n_rows);
                var r = r_start;
                while (r + 4 <= r_end) : (r += 4) {
                    const r0 = c.w[r * c.rb .. (r + 1) * c.rb];
                    const r1 = c.w[(r + 1) * c.rb .. (r + 2) * c.rb];
                    const r2 = c.w[(r + 2) * c.rb .. (r + 3) * c.rb];
                    const r3 = c.w[(r + 3) * c.rb .. (r + 4) * c.rb];
                    var t: usize = 0;
                    while (t + 4 <= n) : (t += 4) {
                        const v = q4.dotQ8Q8x4Batch(4, r0, r1, r2, r3, .{ c.q[t], c.q[t + 1], c.q[t + 2], c.q[t + 3] }, c.K);
                        inline for (0..4) |k| inline for (0..4) |j| {
                            c.out[(t + k) * c.stride + r + j] = v[j][k];
                        };
                    }
                    while (t + 2 <= n) : (t += 2) {
                        const v = q4.dotQ8Q8x4Batch(2, r0, r1, r2, r3, .{ c.q[t], c.q[t + 1] }, c.K);
                        inline for (0..2) |k| inline for (0..4) |j| {
                            c.out[(t + k) * c.stride + r + j] = v[j][k];
                        };
                    }
                    if (t < n) {
                        const v = q4.dotQ8Q8x4Batch(1, r0, r1, r2, r3, .{c.q[t]}, c.K);
                        inline for (0..4) |j| c.out[t * c.stride + r + j] = v[j][0];
                    }
                }
            }
        }
    };
    const ctx = Ctx{ .w = w_q8, .q = qxs, .out = out_flat, .n_rows = n_rows, .grp = grp, .stride = out_stride, .rb = rb, .K = K };
    pool.parallelForStep(n_groups, 1, Ctx.run, @ptrCast(&ctx));
}

/// Single-pass `B=N` 64B-aligned Planar `Q8_BF16` VNNI 4x4 GEMM (`n_rows % 4 == 0`, `comptime K % 64 == 0`):
fn matvecQ8PlanarPrefillN(
    comptime K: usize,
    pool: *q4.ThreadPool,
    w_pl: []const u8,
    n_rows: usize,
    qxs: []const q4.QuantXQ8Ref,
    out_flat: []f32,
    out_stride: usize,
) void {
    const grp: usize = if (n_rows >= 1024) 16 else 4;
    const n_groups = (n_rows + grp - 1) / grp;
    const Ctx = struct {
        w: []const u8,
        q: []const q4.QuantXQ8Ref,
        out: []f32,
        n_rows: usize,
        grp: usize,
        stride: usize,
        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const n = c.q.len;
            for (g0..g1) |gi| {
                const r_start = gi * c.grp;
                const r_end = @min(r_start + c.grp, c.n_rows);
                var r = r_start;
                while (r + 4 <= r_end) : (r += 4) {
                    var t: usize = 0;
                    while (t + 4 <= n) : (t += 4) {
                        const v = q4.dotQ8Planar4xB(4, K, c.w, c.n_rows, r, .{ c.q[t], c.q[t + 1], c.q[t + 2], c.q[t + 3] });
                        inline for (0..4) |k| inline for (0..4) |j| {
                            c.out[(t + k) * c.stride + r + j] = v[j][k];
                        };
                    }
                    while (t + 2 <= n) : (t += 2) {
                        const v = q4.dotQ8Planar4xB(2, K, c.w, c.n_rows, r, .{ c.q[t], c.q[t + 1] });
                        inline for (0..2) |k| inline for (0..4) |j| {
                            c.out[(t + k) * c.stride + r + j] = v[j][k];
                        };
                    }
                    if (t < n) {
                        const v = q4.dotQ8Planar4xB(1, K, c.w, c.n_rows, r, .{c.q[t]});
                        inline for (0..4) |j| c.out[t * c.stride + r + j] = v[j][0];
                    }
                }
            }
        }
    };
    const ctx = Ctx{ .w = w_pl, .q = qxs, .out = out_flat, .n_rows = n_rows, .grp = grp, .stride = out_stride };
    pool.parallelForStep(n_groups, 1, Ctx.run, @ptrCast(&ctx));
}

/// Single-pass `B=N` IRON INT4 x INT8 VNNI 4x4 GEMM:
/// Reads each `mi x K` IRON tile ONCE from DDR5 across ALL `n` tokens using true `RT=4, B=4` 2D AVX-512 GEMM!
fn ironMatvecPrefillN(
    comptime mi: usize,
    comptime K: usize,
    pool: *q4.ThreadPool,
    iron_b: []const u8,
    n_tiles: usize,
    qxs: []const q4.QuantXIronRef,
    out_flat: []f32,
    out_stride: usize,
) void {
    // Group tiles into >=64-byte aligned blocks to eliminate cross-core L1 cache-line false sharing!
    const G: usize = if (mi < 16) (16 / mi) else 1;
    const n_groups = n_tiles / G;
    const Ctx = struct {
        w: []const u8,
        q: []const q4.QuantXIronRef,
        out: []f32,
        stride: usize,
        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const tb = iron.tileBytes(mi, K);
            const n = c.q.len;
            for (g0..g1) |gi| {
                const t_base = gi * G;
                for (0..G) |lt| {
                    const ti = t_base + lt;
                    const tile = c.w[ti * tb .. (ti + 1) * tb];
                    var off: usize = 0;
                    while (off + 4 <= n) : (off += 4) {
                        var to: [4][mi]f32 = undefined;
                        q4.ironTileMatvecVnni(4, tile, .{ c.q[off], c.q[off + 1], c.q[off + 2], c.q[off + 3] }, mi, K, &to);
                        inline for (0..4) |k| @memcpy(c.out[(off + k) * c.stride + ti * mi ..][0..mi], &to[k]);
                    }
                    while (off < n) {
                        const rem = n - off;
                        switch (rem) {
                            3 => {
                                var to: [3][mi]f32 = undefined;
                                q4.ironTileMatvecVnni(3, tile, .{ c.q[off], c.q[off + 1], c.q[off + 2] }, mi, K, &to);
                                inline for (0..3) |k| @memcpy(c.out[(off + k) * c.stride + ti * mi ..][0..mi], &to[k]);
                                off += 3;
                            },
                            2 => {
                                var to: [2][mi]f32 = undefined;
                                q4.ironTileMatvecVnni(2, tile, .{ c.q[off], c.q[off + 1] }, mi, K, &to);
                                inline for (0..2) |k| @memcpy(c.out[(off + k) * c.stride + ti * mi ..][0..mi], &to[k]);
                                off += 2;
                            },
                            else => {
                                var to: [1][mi]f32 = undefined;
                                q4.ironTileMatvecVnni(1, tile, .{c.q[off]}, mi, K, &to);
                                @memcpy(c.out[off * c.stride + ti * mi ..][0..mi], &to[0]);
                                off += 1;
                            },
                        }
                    }
                }
            }
        }
    };
    const ctx = Ctx{ .w = iron_b, .q = qxs, .out = out_flat, .stride = out_stride };
    pool.parallelForStep(n_groups, 1, Ctx.run, @ptrCast(&ctx));
}

/// Accumulating `B=N` IRON INT4 x INT8 VNNI 4x4 GEMM (`out_flat += W_lo @ x`) for `.xdna` v2 Two-Term 8-Bit Dense!
fn ironMatvecAddPrefillN(
    comptime mi: usize,
    comptime K: usize,
    pool: *q4.ThreadPool,
    iron_b: []const u8,
    n_tiles: usize,
    qxs: []const q4.QuantXIronRef,
    out_flat: []f32,
    out_stride: usize,
) void {
    const G: usize = if (mi < 16) (16 / mi) else 1;
    const n_groups = n_tiles / G;
    const Ctx = struct {
        w: []const u8,
        q: []const q4.QuantXIronRef,
        out: []f32,
        stride: usize,
        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const tb = iron.tileBytes(mi, K);
            const n = c.q.len;
            for (g0..g1) |gi| {
                const t_base = gi * G;
                for (0..G) |lt| {
                    const ti = t_base + lt;
                    const tile = c.w[ti * tb .. (ti + 1) * tb];
                    var off: usize = 0;
                    while (off + 4 <= n) : (off += 4) {
                        var to: [4][mi]f32 = undefined;
                        q4.ironTileMatvecVnni(4, tile, .{ c.q[off], c.q[off + 1], c.q[off + 2], c.q[off + 3] }, mi, K, &to);
                        inline for (0..4) |k| {
                            const dst = c.out[(off + k) * c.stride + ti * mi ..][0..mi];
                            inline for (0..mi) |ri| dst[ri] += to[k][ri];
                        }
                    }
                    while (off < n) : (off += 1) {
                        var to: [1][mi]f32 = undefined;
                        q4.ironTileMatvecVnni(1, tile, .{c.q[off]}, mi, K, &to);
                        const dst = c.out[off * c.stride + ti * mi ..][0..mi];
                        inline for (0..mi) |ri| dst[ri] += to[0][ri];
                    }
                }
            }
        }
    };
    const ctx = Ctx{ .w = iron_b, .q = qxs, .out = out_flat, .stride = out_stride };
    pool.parallelForStep(n_groups, 1, Ctx.run, @ptrCast(&ctx));
}

/// Single-pass `B=N` Hyper-Connections mix reading `w_down_q8` & `w_up_q8` ONCE across ALL `n <= PF_MAX` tokens!
fn hcMixQ8PrefillN(
    n: usize,
    pool: *q4.ThreadPool,
    pf: *PrefillScratch,
    res_hc: []const [HC_DIM]f32,
    w_norm: *const [HC_DIM]f32,
    w_down_q8: []const u8,
    w_up_q8: []const u8,
    eps: f32,
    mixed_out: [][HIDDEN]f32,
    inject_out: ?[][HC]f32,
) void {
    const n_down: usize = if (inject_out != null) HC_LR + HC else HC_LR;
    const NormQ8Ctx = struct {
        rhc: []const [HC_DIM]f32,
        wn: *const [HC_DIM]f32,
        pf: *PrefillScratch,
        eps: f32,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (t0..t1) |t| {
                for (0..HC) |ch| {
                    q4.rmsNorm(
                        c.pf.hc_xn[t][ch * HIDDEN .. (ch + 1) * HIDDEN],
                        c.rhc[t][ch * HIDDEN .. (ch + 1) * HIDDEN],
                        c.wn[ch * HIDDEN .. (ch + 1) * HIDDEN],
                        c.eps,
                    );
                }
                c.pf.q8_refs[t] = q4.quantizeXQ8(&c.pf.hc_xn[t], &c.pf.q8_8k_q[t], &c.pf.q8_8k_dx[t], &c.pf.q8_8k_b[t]);
            }
        }
    };
    const nqctx = NormQ8Ctx{ .rhc = res_hc, .wn = w_norm, .pf = pf, .eps = eps };
    pool.parallelForStep(n, 1, NormQ8Ctx.run, @ptrCast(&nqctx));

    matvecQ8PlanarPrefillN(HC_DIM, pool, w_down_q8, n_down, pf.q8_refs[0..n], pf.hc_lo[0 .. n * n_down], n_down);

    const SiluQ8Ctx = struct {
        pf: *PrefillScratch,
        inj: ?[][HC]f32,
        n_down: usize,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (t0..t1) |t| {
                const row = c.pf.hc_lo[t * c.n_down .. (t + 1) * c.n_down];
                if (c.inj) |io| {
                    for (0..HC) |ch| io[t][ch] = row[HC_LR + ch];
                }
                var lo_tmp: [HC_LR]f32 = undefined;
                for (0..HC_LR) |i| lo_tmp[i] = silu(row[i] * 0.25);
                c.pf.q8_refs[t] = q4.quantizeXQ8(&lo_tmp, c.pf.q8_8k_q[t][0..HC_LR], c.pf.q8_8k_dx[t][0 .. HC_LR / 32], c.pf.q8_8k_b[t][0 .. HC_LR / 32]);
            }
        }
    };
    const sqctx = SiluQ8Ctx{ .pf = pf, .inj = inject_out, .n_down = n_down };
    pool.parallelForStep(n, 1, SiluQ8Ctx.run, @ptrCast(&sqctx));

    // Fused HC_up (8192x256) + OutMix (sigmoid gate * xn * 0.25):
    // Eliminates the 16 MB `pf.hc_gate` DRAM write+read (2.56 GB/prefill!) and keeps each core's 17.4 KB slice of w_up L1-hot!
    const FusedUpMixCtx = struct {
        w_up: []const u8,
        qxs: []const q4.QuantXQ8Ref,
        xn: []const [HC_DIM]f32,
        out: [][HIDDEN]f32,
        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const n_tok = c.qxs.len;
            const qtr: V16 = @splat(0.25);
            for (g0..g1) |gi| {
                const col0 = gi * 16;
                var t: usize = 0;
                while (t + 4 <= n_tok) : (t += 4) {
                    const q4_b = [4]q4.QuantXQ8Ref{ c.qxs[t], c.qxs[t + 1], c.qxs[t + 2], c.qxs[t + 3] };
                    var acc: [4]V16 = @splat(@as(V16, @splat(0.0)));
                    inline for (0..HC) |ch| {
                        const base_r = ch * HIDDEN + col0;
                        const v0 = q4.dotQ8Planar4xB(4, HC_LR, c.w_up, HC_DIM, base_r + 0, q4_b);
                        const v1 = q4.dotQ8Planar4xB(4, HC_LR, c.w_up, HC_DIM, base_r + 4, q4_b);
                        const v2 = q4.dotQ8Planar4xB(4, HC_LR, c.w_up, HC_DIM, base_r + 8, q4_b);
                        const v3 = q4.dotQ8Planar4xB(4, HC_LR, c.w_up, HC_DIM, base_r + 12, q4_b);
                        inline for (0..4) |k| {
                            const gv: V16 = .{
                                v0[0][k], v0[1][k], v0[2][k], v0[3][k],
                                v1[0][k], v1[1][k], v1[2][k], v1[3][k],
                                v2[0][k], v2[1][k], v2[2][k], v2[3][k],
                                v3[0][k], v3[1][k], v3[2][k], v3[3][k],
                            };
                            acc[k] = @mulAdd(V16, @as(V16, c.xn[t + k][base_r..][0..16].*), q4.fastSigmoidV16(gv), acc[k]);
                        }
                    }
                    inline for (0..4) |k| c.out[t + k][col0..][0..16].* = acc[k] * qtr;
                }
                while (t < n_tok) : (t += 1) {
                    const q1_b = [1]q4.QuantXQ8Ref{c.qxs[t]};
                    var acc: V16 = @splat(0.0);
                    inline for (0..HC) |ch| {
                        const base_r = ch * HIDDEN + col0;
                        const v0 = q4.dotQ8Planar4xB(1, HC_LR, c.w_up, HC_DIM, base_r + 0, q1_b);
                        const v1 = q4.dotQ8Planar4xB(1, HC_LR, c.w_up, HC_DIM, base_r + 4, q1_b);
                        const v2 = q4.dotQ8Planar4xB(1, HC_LR, c.w_up, HC_DIM, base_r + 8, q1_b);
                        const v3 = q4.dotQ8Planar4xB(1, HC_LR, c.w_up, HC_DIM, base_r + 12, q1_b);
                        const gv: V16 = .{
                            v0[0][0], v0[1][0], v0[2][0], v0[3][0],
                            v1[0][0], v1[1][0], v1[2][0], v1[3][0],
                            v2[0][0], v2[1][0], v2[2][0], v2[3][0],
                            v3[0][0], v3[1][0], v3[2][0], v3[3][0],
                        };
                        acc = @mulAdd(V16, @as(V16, c.xn[t][base_r..][0..16].*), q4.fastSigmoidV16(gv), acc);
                    }
                    c.out[t][col0..][0..16].* = acc * qtr;
                }
            }
        }
    };
    const fuctx = FusedUpMixCtx{ .w_up = w_up_q8, .qxs = pf.q8_refs[0..n], .xn = pf.hc_xn[0..n], .out = mixed_out };
    pool.parallelForStep(HIDDEN / 16, 1, FusedUpMixCtx.run, @ptrCast(&fuctx));
}

fn hcMixPrefillN(
    n: usize,
    pool: *q4.ThreadPool,
    pf: *PrefillScratch,
    res_hc: []const [HC_DIM]f32,
    w_norm: *const [HC_DIM]f32,
    hcw: *const HcWeights,
    eps: f32,
    mixed_out: [][HIDDEN]f32,
    inject_out: ?[][HC]f32,
) void {
    if (!hcw.use_int4) {
        hcMixQ8PrefillN(n, pool, pf, res_hc, w_norm, hcw.down_q8, hcw.up_q8, eps, mixed_out, inject_out);
        return;
    }
    // Single-pass B=N IRON INT4 Hyper-Connections (reuses pf.hc_xn & pf.q8_8k_q as 4KB qe/qo scratch -> 0 allocs!):
    const NormI4Ctx = struct {
        rhc: []const [HC_DIM]f32,
        wn: *const [HC_DIM]f32,
        inj_q8: []const u8,
        inj_out: ?[][HC]f32,
        pf: *PrefillScratch,
        eps: f32,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const down_rb = (HC_DIM / 32) * 34;
            for (t0..t1) |t| {
                for (0..HC) |ch| {
                    q4.rmsNorm(c.pf.hc_xn[t][ch * HIDDEN .. (ch + 1) * HIDDEN], c.rhc[t][ch * HIDDEN .. (ch + 1) * HIDDEN], c.wn[ch * HIDDEN .. (ch + 1) * HIDDEN], c.eps);
                }
                if (c.inj_out) |io| {
                    const v4 = q4.dotQ8F32x4(
                        c.inj_q8[0..down_rb], c.inj_q8[down_rb .. 2 * down_rb],
                        c.inj_q8[2 * down_rb .. 3 * down_rb], c.inj_q8[3 * down_rb .. 4 * down_rb],
                        &c.pf.hc_xn[t],
                    );
                    inline for (0..HC) |ch| io[t][ch] = v4[ch];
                }
                c.pf.i4_refs[t] = q4.quantizeXIron(
                    &c.pf.hc_xn[t],
                    c.pf.q8_8k_q[t][0 .. HC_DIM / 2],
                    c.pf.q8_8k_q[t][HC_DIM / 2 .. HC_DIM],
                    &c.pf.q8_8k_dx[t],
                    &c.pf.q8_8k_b[t],
                );
            }
        }
    };
    const nic = NormI4Ctx{ .rhc = res_hc, .wn = w_norm, .inj_q8 = hcw.inj_q8, .inj_out = inject_out, .pf = pf, .eps = eps };
    pool.parallelForStep(n, 1, NormI4Ctx.run, @ptrCast(&nic));

    ironMatvecPrefillN(8, HC_DIM, pool, hcw.down_iron, HC_LR / 8, pf.i4_refs[0..n], pf.hc_lo[0 .. n * HC_LR], HC_LR);

    const SiluI4Ctx = struct {
        pf: *PrefillScratch,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (t0..t1) |t| {
                var lo_tmp: [HC_LR]f32 = undefined;
                const row = c.pf.hc_lo[t * HC_LR .. (t + 1) * HC_LR];
                for (0..HC_LR) |i| lo_tmp[i] = silu(row[i] * 0.25);
                c.pf.i4_refs[t] = q4.quantizeXIron(
                    &lo_tmp,
                    c.pf.q8_8k_q[t][0 .. HC_LR / 2],
                    c.pf.q8_8k_q[t][HC_LR / 2 .. HC_LR],
                    c.pf.q8_8k_dx[t][0 .. HC_LR / 32],
                    c.pf.q8_8k_b[t][0 .. HC_LR / 32],
                );
            }
        }
    };
    const sic = SiluI4Ctx{ .pf = pf };
    pool.parallelForStep(n, 1, SiluI4Ctx.run, @ptrCast(&sic));

    const FusedI4UpCtx = struct {
        up_iron: []const u8,
        qxs: []const q4.QuantXIronRef,
        xn: []const [HC_DIM]f32,
        out: [][HIDDEN]f32,
        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const tb = iron.tileBytes(8, HC_LR);
            const n_tok = c.qxs.len;
            const qtr: V16 = @splat(0.25);
            for (g0..g1) |gi| {
                const col0 = gi * 16;
                var t: usize = 0;
                while (t + 4 <= n_tok) : (t += 4) {
                    const q4_b = [4]q4.QuantXIronRef{ c.qxs[t], c.qxs[t + 1], c.qxs[t + 2], c.qxs[t + 3] };
                    var acc: [4]V16 = @splat(@as(V16, @splat(0.0)));
                    inline for (0..HC) |ch| {
                        const base_r = ch * HIDDEN + col0;
                        const t_idx = base_r / 8;
                        var to0: [4][8]f32 = undefined;
                        var to1: [4][8]f32 = undefined;
                        q4.ironTileMatvecVnni(4, c.up_iron[t_idx * tb ..][0..tb], q4_b, 8, HC_LR, &to0);
                        q4.ironTileMatvecVnni(4, c.up_iron[(t_idx + 1) * tb ..][0..tb], q4_b, 8, HC_LR, &to1);
                        inline for (0..4) |k| {
                            const gv: V16 = std.simd.join(@as(V8, to0[k]), @as(V8, to1[k]));
                            acc[k] = @mulAdd(V16, @as(V16, c.xn[t + k][base_r..][0..16].*), q4.fastSigmoidV16(gv), acc[k]);
                        }
                    }
                    inline for (0..4) |k| c.out[t + k][col0..][0..16].* = acc[k] * qtr;
                }
                while (t < n_tok) : (t += 1) {
                    const q1_b = [1]q4.QuantXIronRef{c.qxs[t]};
                    var acc: V16 = @splat(0.0);
                    inline for (0..HC) |ch| {
                        const base_r = ch * HIDDEN + col0;
                        const t_idx = base_r / 8;
                        var to0: [1][8]f32 = undefined;
                        var to1: [1][8]f32 = undefined;
                        q4.ironTileMatvecVnni(1, c.up_iron[t_idx * tb ..][0..tb], q1_b, 8, HC_LR, &to0);
                        q4.ironTileMatvecVnni(1, c.up_iron[(t_idx + 1) * tb ..][0..tb], q1_b, 8, HC_LR, &to1);
                        const gv: V16 = std.simd.join(@as(V8, to0[0]), @as(V8, to1[0]));
                        acc = @mulAdd(V16, @as(V16, c.xn[t][base_r..][0..16].*), q4.fastSigmoidV16(gv), acc);
                    }
                    c.out[t][col0..][0..16].* = acc * qtr;
                }
            }
        }
    };
    const fiuc = FusedI4UpCtx{ .up_iron = hcw.up_iron, .qxs = pf.i4_refs[0..n], .xn = pf.hc_xn[0..n], .out = mixed_out };
    pool.parallelForStep(HIDDEN / 16, 1, FusedI4UpCtx.run, @ptrCast(&fiuc));
}

// One-shot proof that the Vulkan flash-attention path actually dispatched (prof-gated, no spam).
var g_vk_attn_logged: bool = false;

const VkPrefillScratch = struct {
    x_f16: vk_gpu.VkBufferObj = .{},
    y_f32: vk_gpu.VkBufferObj = .{},
    hc_lo_f32: vk_gpu.VkBufferObj = .{},
    hc_lo_f16: vk_gpu.VkBufferObj = .{},
    hc_inj_f32: vk_gpu.VkBufferObj = .{},
    moe_gu: vk_gpu.VkBufferObj = .{},
    moe_mid: vk_gpu.VkBufferObj = .{},
    moe_dn: vk_gpu.VkBufferObj = .{},
    moe_jobs: vk_gpu.VkBufferObj = .{},
    moe_pairs: vk_gpu.VkBufferObj = .{},
    moe_sw: vk_gpu.VkBufferObj = .{},
    moe_bout: vk_gpu.VkBufferObj = .{},
    pf_qkv_imp: vk_gpu.VkBufferObj = .{},
    pf_cur_imp: vk_gpu.VkBufferObj = .{},
    pf_bout_imp: vk_gpu.VkBufferObj = .{},
    // Flash-attention zero-copy imports (q_all / g_all / mo4k host scratch + KV cache halves)
    pf_q_imp: vk_gpu.VkBufferObj = .{},
    pf_g_imp: vk_gpu.VkBufferObj = .{},
    pf_mo4k_imp: vk_gpu.VkBufferObj = .{},
    kv_k_imp: vk_gpu.VkBufferObj = .{},
    kv_v_imp: vk_gpu.VkBufferObj = .{},
    kv_k_sc_imp: vk_gpu.VkBufferObj = .{},
    kv_v_sc_imp: vk_gpu.VkBufferObj = .{},

    fn init(vk: *vk_gpu.VkContext) !VkPrefillScratch {
        var s = VkPrefillScratch{};
        errdefer s.deinit(vk);
        s.x_f16 = try vk.allocHostBuffer(PF_MAX * HC_DIM * 2, false);
        s.y_f32 = try vk.allocHostBuffer(PF_MAX * 12288 * 4, true);
        s.hc_lo_f32 = try vk.allocHostBuffer(PF_MAX * (HC_LR + HC) * 4, false);
        s.hc_lo_f16 = try vk.allocHostBuffer(PF_MAX * HC_LR * 2, false);
        s.hc_inj_f32 = try vk.allocHostBuffer(PF_MAX * HC * 4, true);
        s.moe_gu = try vk.allocHostBuffer(PF_MAX * TOP_K * (2 * EXP_FF) * 4, true);
        s.moe_mid = try vk.allocHostBuffer(PF_MAX * TOP_K * EXP_FF * 2, false);
        s.moe_dn = try vk.allocHostBuffer(PF_MAX * TOP_K * HIDDEN * 4, false);
        // Zero-init moe_dn once so 0.0 * finite is guaranteed NaN-free for CPU-assigned slots
        @memset(s.moe_dn.ptr.?[0..s.moe_dn.len], 0);
        s.moe_jobs = try vk.allocHostBuffer(N_EXP * 16, false);
        s.moe_pairs = try vk.allocHostBuffer(PF_MAX * TOP_K * 4, false);
        s.moe_sw = try vk.allocHostBuffer(PF_MAX * TOP_K * 4, false);
        s.moe_bout = try vk.allocHostBuffer(PF_MAX * HIDDEN * 4, true);
        return s;
    }

    fn deinit(self: *VkPrefillScratch, vk: *vk_gpu.VkContext) void {
        vk.freeBuffer(&self.kv_v_sc_imp);
        vk.freeBuffer(&self.kv_k_sc_imp);
        vk.freeBuffer(&self.kv_v_imp);
        vk.freeBuffer(&self.kv_k_imp);
        vk.freeBuffer(&self.pf_mo4k_imp);
        vk.freeBuffer(&self.pf_g_imp);
        vk.freeBuffer(&self.pf_q_imp);
        vk.freeBuffer(&self.pf_bout_imp);
        vk.freeBuffer(&self.pf_cur_imp);
        vk.freeBuffer(&self.pf_qkv_imp);
        vk.freeBuffer(&self.moe_bout);
        vk.freeBuffer(&self.moe_sw);
        vk.freeBuffer(&self.moe_pairs);
        vk.freeBuffer(&self.moe_jobs);
        vk.freeBuffer(&self.moe_dn);
        vk.freeBuffer(&self.moe_mid);
        vk.freeBuffer(&self.moe_gu);
        vk.freeBuffer(&self.hc_inj_f32);
        vk.freeBuffer(&self.hc_lo_f16);
        vk.freeBuffer(&self.hc_lo_f32);
        vk.freeBuffer(&self.y_f32);
        vk.freeBuffer(&self.x_f16);
    }
};

fn vkImportOrShadow(vk: *vk_gpu.VkContext, slice: []const u8) !vk_gpu.VkBufferObj {
    if (vk.tryImportHostMemory(slice.ptr, slice.len)) |imp| return imp;
    var b = try vk.allocHostBuffer(slice.len, false);
    @memcpy(b.ptr.?[0..slice.len], slice);
    return b;
}

fn hcMixVkPrefillN(
    n: usize,
    vk: *vk_gpu.VkContext,
    vpf: *VkPrefillScratch,
    pool: *q4.ThreadPool,
    pf: *PrefillScratch,
    res_hc: []const [HC_DIM]f32,
    w_norm: *const [HC_DIM]f32,
    hcw: *const HcWeights,
    vk_dn: u64,
    vk_up: u64,
    eps: f32,
    mixed_out: [][HIDDEN]f32,
    inject_out: ?[][HC]f32,
) !void {
    const n_down: usize = if (!hcw.use_int4 and inject_out != null) HC_LR + HC else HC_LR;
    const x_f16_all: [*]f16 = @ptrCast(@alignCast(vpf.x_f16.ptr.?));

    // 1. L1-stack RMSNorm -> direct AVX-512 f32->f16 into vk_x_f16 (eliminates 2.32 GB dead pf.hc_xn DRAM writes!)
    const NormVkCtx = struct {
        rhc: []const [HC_DIM]f32,
        wn: *const [HC_DIM]f32,
        xf16: [*]f16,
        use_i4: bool,
        inj_q8: []const u8,
        inj_out: ?[][HC]f32,
        eps: f32,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const down_rb = (HC_DIM / 32) * 34;
            var xn_tmp: [HC_DIM]f32 = undefined;
            for (t0..t1) |t| {
                for (0..HC) |ch| {
                    const ch_s = xn_tmp[ch * HIDDEN .. (ch + 1) * HIDDEN];
                    q4.rmsNorm(ch_s, c.rhc[t][ch * HIDDEN .. (ch + 1) * HIDDEN], c.wn[ch * HIDDEN .. (ch + 1) * HIDDEN], c.eps);
                    q4.storeF32ToF16(c.xf16[t * HC_DIM + ch * HIDDEN .. t * HC_DIM + (ch + 1) * HIDDEN], ch_s);
                }
                if (c.use_i4) {
                    if (c.inj_out) |io| {
                        const v4 = q4.dotQ8F32x4(
                            c.inj_q8[0..down_rb], c.inj_q8[down_rb .. 2 * down_rb],
                            c.inj_q8[2 * down_rb .. 3 * down_rb], c.inj_q8[3 * down_rb .. 4 * down_rb],
                            &xn_tmp,
                        );
                        inline for (0..HC) |ch| io[t][ch] = v4[ch];
                    }
                }
            }
        }
    };
    const nvc = NormVkCtx{
        .rhc = res_hc, .wn = w_norm, .xf16 = x_f16_all,
        .use_i4 = hcw.use_int4, .inj_q8 = hcw.inj_q8, .inj_out = inject_out, .eps = eps,
    };
    pool.parallelForStep(n, 1, NormVkCtx.run, @ptrCast(&nvc));

    // 2. SINGLE-SUBMIT FUSED GPU HC: HC_down -> SiLU -> HC_up -> OutMix directly into pf.cur (zero-copy when imported!)
    const kind: vk_spv.WeightKind = if (hcw.use_int4) .iron_int4 else .q8_planar;
    const extract_inj: u32 = if (!hcw.use_int4 and inject_out != null) 1 else 0;
    const direct_cur = (vpf.pf_cur_imp.gpu_addr != 0 and @intFromPtr(mixed_out.ptr) == @intFromPtr(pf.cur.ptr));
    const cur_gpu_addr = if (direct_cur) vpf.pf_cur_imp.gpu_addr else vpf.moe_bout.gpu_addr;
    try vk.begin();
    vk.recordWmmaGemm(kind, .{
        .w_addr = vk_dn,
        .x_addr = vpf.x_f16.gpu_addr,
        .y_addr = vpf.hc_lo_f32.gpu_addr,
        .M = @intCast(n_down),
        .N = @intCast(n),
        .K = HC_DIM,
        .param = if (hcw.use_int4) 8 else @intCast(n_down),
        .y_stride = @intCast(n_down),
        .m_off = 0,
    });
    vk.recordBarrier();
    vk.recordHcSilu(.{
        .lo_f32_addr = vpf.hc_lo_f32.gpu_addr,
        .lo_f16_addr = vpf.hc_lo_f16.gpu_addr,
        .inj_f32_addr = vpf.hc_inj_f32.gpu_addr,
        .N = @intCast(n),
        .n_down = @intCast(n_down),
        .extract_inj = extract_inj,
    });
    vk.recordBarrier();
    vk.recordWmmaGemm(kind, .{
        .w_addr = vk_up,
        .x_addr = vpf.hc_lo_f16.gpu_addr,
        .y_addr = vpf.y_f32.gpu_addr,
        .M = HC_DIM,
        .N = @intCast(n),
        .K = HC_LR,
        .param = if (hcw.use_int4) 8 else HC_DIM,
        .y_stride = HC_DIM,
        .m_off = 0,
    });
    vk.recordBarrier();
    vk.recordHcOutMix(.{
        .xn_f16_addr = vpf.x_f16.gpu_addr,
        .gate_f32_addr = vpf.y_f32.gpu_addr,
        .cur_f32_addr = cur_gpu_addr,
        .N = @intCast(n),
        .hidden = HIDDEN,
    });
    try vk.submitAsync();
    try vk.waitIdle();

    if (!direct_cur) {
        const cur_src: [*]const f32 = @ptrCast(@alignCast(vpf.moe_bout.ptr.?));
        const CopyCurCtx = struct {
            src: [*]const f32,
            out: [][HIDDEN]f32,
            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (t0..t1) |t| @memcpy(&c.out[t], c.src[t * HIDDEN .. (t + 1) * HIDDEN]);
            }
        };
        const ccc = CopyCurCtx{ .src = cur_src, .out = mixed_out };
        pool.parallelForStep(n, 1, CopyCurCtx.run, @ptrCast(&ccc));
    }
    if (extract_inj != 0) {
        if (inject_out) |io| {
            const ij_src: [*]const f32 = @ptrCast(@alignCast(vpf.hc_inj_f32.ptr.?));
            for (0..n) |t| @memcpy(&io[t], ij_src[t * HC .. (t + 1) * HC]);
        }
    }
}

fn hcCombinePrefillN(n: usize, pool: *q4.ThreadPool, res_hc: [][HC_DIM]f32, bout: []const [HIDDEN]f32, inj: []const [HC]f32) void {
    const Ctx = struct {
        rhc: [][HC_DIM]f32,
        bo: []const [HIDDEN]f32,
        ij: []const [HC]f32,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (t0..t1) |t| {
                for (0..HC) |ch| {
                    const vw: V16 = @splat(2.0 * sigmoid(c.ij[t][ch] * 0.25));
                    const base = ch * HIDDEN;
                    var i: usize = 0;
                    while (i < HIDDEN) : (i += 16) {
                        c.rhc[t][base + i ..][0..16].* = @mulAdd(V16, vw, @as(V16, c.bo[t][i..][0..16].*), @as(V16, c.rhc[t][base + i ..][0..16].*));
                    }
                }
            }
        }
    };
    const ctx = Ctx{ .rhc = res_hc, .bo = bout, .ij = inj };
    pool.parallelForStep(n, 1, Ctx.run, @ptrCast(&ctx));
}

/// Quantize `n_rows x K` F32 tensor into GGML `Q8_0` blocks (used once at load for `blk.40` Q5_K HC tensors).
fn quantizeF32ToQ8(src: []const f32, dst: []u8, n_rows: usize, K: usize) void {
    const nb = K / 32;
    const rb = nb * 34;
    for (0..n_rows) |r| {
        for (0..nb) |b| {
            const s = src[r * K + b * 32 .. r * K + (b + 1) * 32];
            var amax: f32 = 0.0;
            for (s) |v| {
                const a = @abs(v);
                if (a > amax) amax = a;
            }
            const d: f32 = amax / 127.0;
            const d_f16: f16 = @floatCast(d);
            const bp = dst.ptr + r * rb + b * 34;
            std.mem.writeInt(u16, bp[0..2], @bitCast(d_f16), .little);
            const inv: f32 = if (amax > 1e-30) 127.0 / amax else 0.0;
            const qs: [*]i8 = @ptrCast(bp + 2);
            for (0..32) |i| {
                const q = std.math.clamp(@as(i32, @intFromFloat(@round(s[i] * inv))), -127, 127);
                qs[i] = @intCast(q);
            }
        }
    }
}

fn loadTensorAsQ8(a: std.mem.Allocator, gf: *gguf.GgufFile, name: []const u8, n_rows: usize, K: usize) ![]u8 {
    const ti = gf.findTensor(name) orelse return error.TensorNotFound;
    const rb = (K / 32) * 34;
    const dst = try a.alloc(u8, n_rows * rb);
    errdefer a.free(dst);
    if (ti.ggml_type == .Q8_0) {
        try gf.reader.seekTo(ti.data_offset);
        try gf.reader.readExact(dst);
        return dst;
    }
    const raw_row = try a.alloc(u8, try ti.ggml_type.rowBytes(K));
    defer a.free(raw_row);
    const f32_row = try a.alloc(f32, K);
    defer a.free(f32_row);
    for (0..n_rows) |r| {
        try gf.readRowsF32(ti, r, 1, raw_row, f32_row);
        quantizeF32ToQ8(f32_row, dst[r * rb .. (r + 1) * rb], 1, K);
    }
    return dst;
}

fn loadTensorAsQ8Planar(a: std.mem.Allocator, gf: *gguf.GgufFile, name: []const u8, n_rows: usize, K: usize) ![]u8 {
    const tmp = try loadTensorAsQ8(a, gf, name, n_rows, K);
    defer a.free(tmp);
    const dst = try a.alloc(u8, tmp.len);
    q4.packQ8ToPlanar(tmp, dst, n_rows, K);
    return dst;
}

const HcWeights = struct {
    use_int4: bool = false,
    down_q8: []u8 = &.{}, // Planar Q8_BF16 [HC_LR(+HC) x HC_DIM] when !use_int4
    up_q8: []u8 = &.{}, // Planar Q8_BF16 [HC_DIM x HC_LR] when !use_int4
    down_iron: []u8 = &.{}, // IRON INT4 (mi=8) [HC_LR x HC_DIM] when use_int4
    inj_q8: []u8 = &.{}, // Q8_0 [HC x HC_DIM] when use_int4 and has_inject
    up_iron: []u8 = &.{}, // IRON INT4 (mi=8) [HC_DIM x HC_LR] when use_int4

    fn load(
        a: std.mem.Allocator,
        gf: *gguf.GgufFile,
        down_name: []const u8,
        up_name: []const u8,
        has_inject: bool,
        use_int4: bool,
        raw_scratch: []u8,
        f32_tile: []f32,
    ) !HcWeights {
        const n_down: usize = if (has_inject) HC_LR + HC else HC_LR;
        if (!use_int4) {
            return .{
                .use_int4 = false,
                .down_q8 = try loadTensorAsQ8Planar(a, gf, down_name, n_down, HC_DIM),
                .up_q8 = try loadTensorAsQ8Planar(a, gf, up_name, HC_DIM, HC_LR),
            };
        }
        var w = HcWeights{ .use_int4 = true };
        errdefer w.deinit(a);
        const ti_d = gf.findTensor(down_name) orelse return error.TensorNotFound;
        const ti_u = gf.findTensor(up_name) orelse return error.TensorNotFound;
        w.down_iron = try a.alloc(u8, iron.matrixBytes(HC_LR, HC_DIM));
        try packGgufRowsToIron(gf, ti_d, 0, HC_LR, HC_DIM, 8, raw_scratch, f32_tile, w.down_iron);
        if (has_inject) {
            const rb = (HC_DIM / 32) * 34;
            w.inj_q8 = try a.alloc(u8, HC * rb);
            for (0..HC) |c| {
                try gf.readRowsF32(ti_d, HC_LR + c, 1, raw_scratch, f32_tile[0..HC_DIM]);
                quantizeF32ToQ8(f32_tile[0..HC_DIM], w.inj_q8[c * rb .. (c + 1) * rb], 1, HC_DIM);
            }
        }
        w.up_iron = try a.alloc(u8, iron.matrixBytes(HC_DIM, HC_LR));
        try packGgufRowsToIron(gf, ti_u, 0, HC_DIM, HC_LR, 8, raw_scratch, f32_tile, w.up_iron);
        return w;
    }

    fn deinit(self: *HcWeights, a: std.mem.Allocator) void {
        if (self.down_q8.len > 0) a.free(self.down_q8);
        if (self.up_q8.len > 0) a.free(self.up_q8);
        if (self.down_iron.len > 0) a.free(self.down_iron);
        if (self.inj_q8.len > 0) a.free(self.inj_q8);
        if (self.up_iron.len > 0) a.free(self.up_iron);
    }

    fn loadFromPlanarQ8(
        a: std.mem.Allocator,
        dn_planar: []const u8,
        up_planar: []const u8,
        use_int4: bool,
    ) !HcWeights {
        if (!use_int4) {
            const dq = try a.alloc(u8, dn_planar.len);
            errdefer a.free(dq);
            @memcpy(dq, dn_planar);
            const uq = try a.alloc(u8, up_planar.len);
            @memcpy(uq, up_planar);
            return .{ .use_int4 = false, .down_q8 = dq, .up_q8 = uq };
        }
        var w = HcWeights{ .use_int4 = true };
        errdefer w.deinit(a);
        const n_dn_total: usize = HC_LR + HC;
        w.down_iron = try a.alloc(u8, iron.matrixBytes(HC_LR, HC_DIM));
        w.up_iron = try a.alloc(u8, iron.matrixBytes(HC_DIM, HC_LR));
        const rb = (HC_DIM / 32) * 34;
        w.inj_q8 = try a.alloc(u8, HC * rb);

        const f32_tile = try a.alloc(f32, 8 * HC_DIM);
        defer a.free(f32_tile);

        // Down: 256 x 8192 -> IRON INT4 (mi=8), plus 4 inject rows -> Q8_0
        const dn_sc: [*]align(1) const u16 = @ptrCast(dn_planar.ptr + n_dn_total * HC_DIM);
        const tb_dn = iron.tileBytes(8, HC_DIM);
        for (0..HC_LR / 8) |t| {
            for (0..8) |ri| {
                const r = t * 8 + ri;
                for (0..HC_DIM / 32) |b| {
                    const sc = iron.bf16ToF32(dn_sc[r * (HC_DIM / 32) + b]);
                    const wp = dn_planar.ptr + r * HC_DIM + b * 32;
                    for (0..32) |i| {
                        const qi: i32 = @as(i32, wp[i]) - 128;
                        f32_tile[ri * HC_DIM + b * 32 + i] = @as(f32, @floatFromInt(qi)) * sc;
                    }
                }
            }
            iron.quantizeTileF32(f32_tile[0 .. 8 * HC_DIM], w.down_iron[t * tb_dn .. (t + 1) * tb_dn], 8, HC_DIM);
        }
        for (0..HC) |c| {
            const r = HC_LR + c;
            for (0..HC_DIM / 32) |b| {
                const sc = iron.bf16ToF32(dn_sc[r * (HC_DIM / 32) + b]);
                const wp = dn_planar.ptr + r * HC_DIM + b * 32;
                for (0..32) |i| {
                    const qi: i32 = @as(i32, wp[i]) - 128;
                    f32_tile[b * 32 + i] = @as(f32, @floatFromInt(qi)) * sc;
                }
            }
            quantizeF32ToQ8(f32_tile[0..HC_DIM], w.inj_q8[c * rb .. (c + 1) * rb], 1, HC_DIM);
        }

        // Up: 8192 x 256 -> IRON INT4 (mi=8)
        const up_sc: [*]align(1) const u16 = @ptrCast(up_planar.ptr + HC_DIM * HC_LR);
        const tb_up = iron.tileBytes(8, HC_LR);
        for (0..HC_DIM / 8) |t| {
            for (0..8) |ri| {
                const r = t * 8 + ri;
                for (0..HC_LR / 32) |b| {
                    const sc = iron.bf16ToF32(up_sc[r * (HC_LR / 32) + b]);
                    const wp = up_planar.ptr + r * HC_LR + b * 32;
                    for (0..32) |i| {
                        const qi: i32 = @as(i32, wp[i]) - 128;
                        f32_tile[ri * HC_LR + b * 32 + i] = @as(f32, @floatFromInt(qi)) * sc;
                    }
                }
            }
            iron.quantizeTileF32(f32_tile[0 .. 8 * HC_LR], w.up_iron[t * tb_up .. (t + 1) * tb_up], 8, HC_LR);
        }
        return w;
    }
};

/// Batched `B=1..4` Hyper-Connections mix (`qwen4exp.cpp::build_hc_mix`) supporting BOTH Q8_0 and IRON INT4!
fn hcMixBatch(
    comptime B: usize,
    pool: *q4.ThreadPool,
    res_hc: *const [MAX_B][HC_DIM]f32,
    w_norm: *const [HC_DIM]f32,
    hcw: *const HcWeights,
    eps: f32,
    mixed_out: *[MAX_B][HIDDEN]f32,
    inject_out: ?*[MAX_B][HC]f32,
) void {
    if (!hcw.use_int4) {
        hcMixQ8Batch(B, pool, res_hc, w_norm, hcw.down_q8, hcw.up_q8, eps, mixed_out, inject_out);
        return;
    }
    var xn: [B][HC_DIM]f32 = undefined;
    var xn_qe: [B][HC_DIM / 2]i8 = undefined;
    var xn_qo: [B][HC_DIM / 2]i8 = undefined;
    var xn_dx: [B][HC_DIM / 32]f32 = undefined;
    var xn_b8: [B][HC_DIM / 32]f32 = undefined;
    var xn_qrefs: [B]q4.QuantXIronRef = undefined;
    var xn_slices: [B][]const f32 = undefined;
    if (comptime B >= 4) {
        const NormI4Ctx = struct {
            rhc: *const [MAX_B][HC_DIM]f32,
            wn: *const [HC_DIM]f32,
            eps: f32,
            xn: *[B][HC_DIM]f32,
            qe: *[B][HC_DIM / 2]i8,
            qo: *[B][HC_DIM / 2]i8,
            dx: *[B][HC_DIM / 32]f32,
            b8: *[B][HC_DIM / 32]f32,
            qrefs: *[B]q4.QuantXIronRef,
            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (t0..t1) |t| {
                    for (0..HC) |ch| {
                        q4.rmsNorm(
                            c.xn[t][ch * HIDDEN .. (ch + 1) * HIDDEN],
                            c.rhc[t][ch * HIDDEN .. (ch + 1) * HIDDEN],
                            c.wn[ch * HIDDEN .. (ch + 1) * HIDDEN],
                            c.eps,
                        );
                    }
                    c.qrefs[t] = q4.quantizeXIron(&c.xn[t], &c.qe[t], &c.qo[t], &c.dx[t], &c.b8[t]);
                }
            }
        };
        const nctx = NormI4Ctx{
            .rhc = res_hc, .wn = w_norm, .eps = eps, .xn = &xn,
            .qe = &xn_qe, .qo = &xn_qo, .dx = &xn_dx, .b8 = &xn_b8, .qrefs = &xn_qrefs,
        };
        pool.parallelForStep(B, 1, NormI4Ctx.run, @ptrCast(&nctx));
        inline for (0..B) |t| xn_slices[t] = &xn[t];
    } else {
        inline for (0..B) |t| {
            for (0..HC) |c| {
                q4.rmsNorm(
                    xn[t][c * HIDDEN .. (c + 1) * HIDDEN],
                    res_hc[t][c * HIDDEN .. (c + 1) * HIDDEN],
                    w_norm[c * HIDDEN .. (c + 1) * HIDDEN],
                    eps,
                );
            }
            xn_qrefs[t] = q4.quantizeXIron(&xn[t], &xn_qe[t], &xn_qo[t], &xn_dx[t], &xn_b8[t]);
            xn_slices[t] = &xn[t];
        }
    }

    var lo: [B][HC_LR]f32 = undefined;
    {
        const DownI4Ctx = struct {
            iron_b: []const u8,
            qxs: [B]q4.QuantXIronRef,
            out_lo: *[B][HC_LR]f32,
            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                const tb = iron.tileBytes(8, HC_DIM);
                for (t0..t1) |lt| {
                    const tile = c.iron_b[lt * tb .. (lt + 1) * tb];
                    var to: [B][8]f32 = undefined;
                    q4.ironTileMatvecVnni(B, tile, c.qxs, 8, HC_DIM, &to);
                    inline for (0..B) |bi| @memcpy(c.out_lo[bi][lt * 8 .. (lt + 1) * 8], &to[bi]);
                }
            }
        };
        const dctx = DownI4Ctx{ .iron_b = hcw.down_iron, .qxs = xn_qrefs, .out_lo = &lo };
        pool.parallelForStep(HC_LR / 8, 1, DownI4Ctx.run, @ptrCast(&dctx));
    }

    if (inject_out) |inj| {
        const down_rb = (HC_DIM / 32) * 34;
        if (comptime B == 1) {
            const v4 = q4.dotQ8F32x4(
                hcw.inj_q8[0..down_rb],
                hcw.inj_q8[down_rb .. 2 * down_rb],
                hcw.inj_q8[2 * down_rb .. 3 * down_rb],
                hcw.inj_q8[3 * down_rb .. 4 * down_rb],
                xn_slices[0],
            );
            inline for (0..HC) |c| inj[0][c] = v4[c];
        } else if (comptime B == 2) {
            const v4 = q4.dotQ8F32x4Batch2(
                hcw.inj_q8[0..down_rb],
                hcw.inj_q8[down_rb .. 2 * down_rb],
                hcw.inj_q8[2 * down_rb .. 3 * down_rb],
                hcw.inj_q8[3 * down_rb .. 4 * down_rb],
                xn_slices[0],
                xn_slices[1],
            );
            inline for (0..HC) |c| {
                inj[0][c] = v4[c][0];
                inj[1][c] = v4[c][1];
            }
        } else {
            for (0..HC) |c| {
                const vb = q4.dotQ8F32Batch(B, hcw.inj_q8[c * down_rb .. (c + 1) * down_rb], xn_slices);
                inline for (0..B) |t| inj[t][c] = vb[t];
            }
        }
    }

    var lo_qe: [B][HC_LR / 2]i8 = undefined;
    var lo_qo: [B][HC_LR / 2]i8 = undefined;
    var lo_dx: [B][HC_LR / 32]f32 = undefined;
    var lo_b8: [B][HC_LR / 32]f32 = undefined;
    var lo_qrefs: [B]q4.QuantXIronRef = undefined;
    const qtr_lo: V16 = @splat(0.25);
    inline for (0..B) |t| {
        var i: usize = 0;
        while (i < HC_LR) : (i += 16) {
            const v: V16 = @as(V16, lo[t][i..][0..16].*) * qtr_lo;
            lo[t][i..][0..16].* = v * q4.fastSigmoidV16(v);
        }
        lo_qrefs[t] = q4.quantizeXIron(&lo[t], &lo_qe[t], &lo_qo[t], &lo_dx[t], &lo_b8[t]);
    }

    var gate: [B][HC_DIM]f32 = undefined;
    {
        const UpI4Ctx = struct {
            iron_b: []const u8,
            qxs: [B]q4.QuantXIronRef,
            out_g: *[B][HC_DIM]f32,
            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                const tb = iron.tileBytes(8, HC_LR);
                for (t0..t1) |lt| {
                    const tile = c.iron_b[lt * tb .. (lt + 1) * tb];
                    var to: [B][8]f32 = undefined;
                    q4.ironTileMatvecVnni(B, tile, c.qxs, 8, HC_LR, &to);
                    inline for (0..B) |bi| @memcpy(c.out_g[bi][lt * 8 .. (lt + 1) * 8], &to[bi]);
                }
            }
        };
        const uctx = UpI4Ctx{ .iron_b = hcw.up_iron, .qxs = lo_qrefs, .out_g = &gate };
        pool.parallelFor(HC_DIM / 8, UpI4Ctx.run, @ptrCast(&uctx));
    }

    if (comptime B >= 4) {
        const MixI4Ctx = struct {
            xn: *const [B][HC_DIM]f32,
            gate: *const [B][HC_DIM]f32,
            out: *[MAX_B][HIDDEN]f32,
            fn run(c0: usize, c1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                const qtr: V16 = @splat(0.25);
                for (c0..c1) |chunk| {
                    const t = chunk >> 1;
                    const d0 = (chunk & 1) * (HIDDEN / 2);
                    const d1 = d0 + (HIDDEN / 2);
                    var i = d0;
                    while (i < d1) : (i += 16) {
                        var acc: V16 = @splat(0.0);
                        inline for (0..HC) |ch| {
                            const idx = ch * HIDDEN + i;
                            const xv: V16 = c.xn[t][idx..][0..16].*;
                            const gv: V16 = c.gate[t][idx..][0..16].*;
                            acc = @mulAdd(V16, xv, q4.fastSigmoidV16(gv), acc);
                        }
                        c.out[t][i..][0..16].* = acc * qtr;
                    }
                }
            }
        };
        const mctx = MixI4Ctx{ .xn = &xn, .gate = &gate, .out = mixed_out };
        pool.parallelForStep(B * 2, 1, MixI4Ctx.run, @ptrCast(&mctx));
    } else {
        const qtr: V16 = @splat(0.25);
        inline for (0..B) |t| {
            var i: usize = 0;
            while (i < HIDDEN) : (i += 16) {
                var acc: V16 = @splat(0.0);
                inline for (0..HC) |c| {
                    const idx = c * HIDDEN + i;
                    const xv: V16 = xn[t][idx..][0..16].*;
                    const gv: V16 = gate[t][idx..][0..16].*;
                    acc = @mulAdd(V16, xv, q4.fastSigmoidV16(gv), acc);
                }
                mixed_out[t][i..][0..16].* = acc * qtr;
            }
        }
    }
}

/// Batched `B=1..4` Hyper-Connections mix (`qwen4exp.cpp::build_hc_mix`) reading each Q8_0 weight ONCE!
fn hcMixQ8Batch(
    comptime B: usize,
    pool: *q4.ThreadPool,
    res_hc: *const [MAX_B][HC_DIM]f32,
    w_norm: *const [HC_DIM]f32,
    w_down_q8: []const u8,
    w_up_q8: []const u8,
    eps: f32,
    mixed_out: *[MAX_B][HIDDEN]f32,
    inject_out: ?*[MAX_B][HC]f32,
) void {
    const down_rb = (HC_DIM / 32) * 34;
    const up_rb = (HC_LR / 32) * 34;
    const n_down: usize = if (inject_out != null) HC_LR + HC else HC_LR;

    var xn: [B][HC_DIM]f32 = undefined;
    var xn_q: [B][HC_DIM]i8 = undefined;
    var xn_dx: [B][HC_DIM / 32]f32 = undefined;
    var xn_b128: [B][HC_DIM / 32]f32 = undefined;
    var xn_qrefs: [B]q4.QuantXQ8Ref = undefined;
    inline for (0..B) |t| {
        for (0..HC) |c| {
            q4.rmsNorm(
                xn[t][c * HIDDEN .. (c + 1) * HIDDEN],
                res_hc[t][c * HIDDEN .. (c + 1) * HIDDEN],
                w_norm[c * HIDDEN .. (c + 1) * HIDDEN],
                eps,
            );
        }
        xn_qrefs[t] = q4.quantizeXQ8(&xn[t], &xn_q[t], &xn_dx[t], &xn_b128[t]);
    }

    var lo_inj: [B][HC_LR + HC]f32 = undefined;
    const DownCtx = struct {
        qxs: [B]q4.QuantXQ8Ref,
        w_pl: []const u8,
        n_rows: usize,
        out: *[B][HC_LR + HC]f32,
        fn run(q0: usize, q1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (q0..q1) |qi| {
                const r = qi * 4;
                const v4 = q4.dotQ8Planar4xB(B, HC_DIM, c.w_pl, c.n_rows, r, c.qxs);
                inline for (0..4) |j| inline for (0..B) |t| {
                    c.out[t][r + j] = v4[j][t];
                };
            }
        }
    };
    const dctx = DownCtx{ .qxs = xn_qrefs, .w_pl = w_down_q8, .n_rows = n_down, .out = &lo_inj };
    pool.parallelFor(n_down / 4, DownCtx.run, @ptrCast(&dctx));

    if (inject_out) |inj| {
        inline for (0..B) |t| {
            for (0..HC) |c| inj[t][c] = lo_inj[t][HC_LR + c];
        }
    }

    var lo: [B][HC_LR]f32 = undefined;
    var lo_q: [B][HC_LR]i8 = undefined;
    var lo_dx: [B][HC_LR / 32]f32 = undefined;
    var lo_b128: [B][HC_LR / 32]f32 = undefined;
    var lo_qrefs: [B]q4.QuantXQ8Ref = undefined;
    const qtr_lo: V16 = @splat(0.25);
    inline for (0..B) |t| {
        var i: usize = 0;
        while (i < HC_LR) : (i += 16) {
            const v: V16 = @as(V16, lo_inj[t][i..][0..16].*) * qtr_lo;
            lo[t][i..][0..16].* = v * q4.fastSigmoidV16(v);
        }
        lo_qrefs[t] = q4.quantizeXQ8(&lo[t], &lo_q[t], &lo_dx[t], &lo_b128[t]);
    }

    var gate: [B][HC_DIM]f32 = undefined;
    const UpCtx = struct {
        qxs: [B]q4.QuantXQ8Ref,
        w_pl: []const u8,
        out: *[B][HC_DIM]f32,
        fn run(q0: usize, q1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (q0..q1) |qi| {
                const r = qi * 4;
                const v4 = q4.dotQ8Planar4xB(B, HC_LR, c.w_pl, HC_DIM, r, c.qxs);
                inline for (0..4) |j| inline for (0..B) |t| {
                    c.out[t][r + j] = v4[j][t];
                };
            }
        }
    };
    const uctx = UpCtx{ .qxs = lo_qrefs, .w_pl = w_up_q8, .out = &gate };
    pool.parallelFor(HC_DIM / 4, UpCtx.run, @ptrCast(&uctx));
    _ = down_rb;
    _ = up_rb;

    const qtr: V16 = @splat(0.25);
    inline for (0..B) |t| {
        var i: usize = 0;
        while (i < HIDDEN) : (i += 16) {
            var acc: V16 = @splat(0.0);
            inline for (0..HC) |c| {
                const idx = c * HIDDEN + i;
                const xv: V16 = xn[t][idx..][0..16].*;
                const gv: V16 = gate[t][idx..][0..16].*;
                acc = @mulAdd(V16, xv, q4.fastSigmoidV16(gv), acc);
            }
            mixed_out[t][i..][0..16].* = acc * qtr;
        }
    }
}

fn hcCombineBatchPool(comptime B: usize, pool: *q4.ThreadPool, res_hc: *[MAX_B][HC_DIM]f32, bout: *const [MAX_B][HIDDEN]f32, inj: *const [MAX_B][HC]f32) void {
    _ = pool;
    hcCombineBatch(B, res_hc, bout, inj);
}

fn hcCombineBatch(comptime B: usize, res_hc: *[MAX_B][HC_DIM]f32, bout: *const [MAX_B][HIDDEN]f32, inj: *const [MAX_B][HC]f32) void {
    inline for (0..B) |t| {
        for (0..HC) |c| {
            const w: f32 = 2.0 * sigmoid(inj[t][c] * 0.25);
            const vw: V16 = @splat(w);
            const base = c * HIDDEN;
            var i: usize = 0;
            while (i < HIDDEN) : (i += 16) {
                const cur: V16 = res_hc[t][base + i ..][0..16].*;
                const bo: V16 = bout[t][i..][0..16].*;
                res_hc[t][base + i ..][0..16].* = @mulAdd(V16, vw, bo, cur);
            }
        }
    }
}

fn packGgufRowsToIron(
    gf: *gguf.GgufFile,
    ti: gguf.TensorInfo,
    row_start: usize,
    n_rows: usize,
    K: usize,
    mi: usize,
    raw_scratch: []u8,
    f32_scratch: []f32,
    dst: []u8,
) !void {
    const t_bytes = iron.tileBytes(mi, K);
    var done: usize = 0;
    var tile_idx: usize = 0;
    while (done < n_rows) {
        const batch = @min(mi, n_rows - done);
        if (batch == mi) {
            try gf.readRowsF32(ti, row_start + done, mi, raw_scratch, f32_scratch[0 .. mi * K]);
        } else {
            @memset(f32_scratch[0 .. mi * K], 0.0);
            try gf.readRowsF32(ti, row_start + done, batch, raw_scratch, f32_scratch[0 .. batch * K]);
        }
        iron.quantizeTileF32(f32_scratch[0 .. mi * K], dst[tile_idx * t_bytes .. (tile_idx + 1) * t_bytes], mi, K);
        done += batch;
        tile_idx += 1;
    }
}

fn quantizeRawBufferToIron(
    ggml_type: gguf.GgmlType,
    raw_bytes: []const u8,
    n_rows: usize,
    K: usize,
    mi: usize,
    f32_scratch: []f32,
    dst: []u8,
) !void {
    const rb = try ggml_type.rowBytes(K);
    const t_bytes = iron.tileBytes(mi, K);
    const n_tiles = n_rows / mi;
    for (0..n_tiles) |t| {
        for (0..mi) |r| {
            const g_r = t * mi + r;
            try gguf.dequantizeRow(ggml_type, raw_bytes[g_r * rb .. (g_r + 1) * rb], f32_scratch[r * K .. (r + 1) * K]);
        }
        iron.quantizeTileF32(f32_scratch[0 .. mi * K], dst[t * t_bytes .. (t + 1) * t_bytes], mi, K);
    }
}

fn quantizeExpertsStrided(
    pool: *q4.ThreadPool,
    ggml_type: gguf.GgmlType,
    raw_all: []const u8,
    M_exp: usize,
    K: usize,
    mi: usize,
    dst_all: []u8,
    dst_stride: usize,
    dst_offset: usize,
) !void {
    const rb = try ggml_type.rowBytes(K);
    const exp_raw_bytes = M_exp * rb;
    const Ctx = struct {
        gt: gguf.GgmlType,
        raw: []const u8,
        dst: []u8,
        exp_raw: usize,
        M_exp: usize,
        K: usize,
        mi: usize,
        stride: usize,
        off: usize,
        fn run(e0: usize, e1: usize, p: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(p));
            var f32_tile: [16384]f32 = undefined;
            for (e0..e1) |e| {
                const d0 = e * c.stride + c.off;
                quantizeRawBufferToIron(
                    c.gt,
                    c.raw[e * c.exp_raw .. (e + 1) * c.exp_raw],
                    c.M_exp,
                    c.K,
                    c.mi,
                    &f32_tile,
                    c.dst[d0 .. d0 + EXP_SLAB_BYTES],
                ) catch unreachable;
            }
        }
    };
    const qctx = Ctx{
        .gt = ggml_type, .raw = raw_all, .dst = dst_all, .exp_raw = exp_raw_bytes,
        .M_exp = M_exp, .K = K, .mi = mi, .stride = dst_stride, .off = dst_offset,
    };
    pool.parallelFor(N_EXP, Ctx.run, @ptrCast(&qctx));
}

const PleSnap = struct {
    prev_tok_id: u32 = 0,
    prev2_tok_id: u32 = 0,
    has_prev: bool = false,
    has_prev2: bool = false,
    conv_hist: []f32 = &.{},
};

const PleState = struct {
    active: bool = false,
    layer_idx: usize = 1,
    eos_id: u32 = 248044,
    mults: [3]u64 = .{ 0, 0, 0 },
    offsets: [16]u64 = @splat(0),
    vocabs: [16]u64 = @splat(1),
    ple_key_q8: []u8 = &.{},
    ple_value_q8: []u8 = &.{},
    norm_key: [HC_DIM]f32 = @splat(1.0),
    norm_query: [HC_DIM]f32 = @splat(1.0),
    norm_conv: [HC_DIM]f32 = @splat(1.0),
    conv_w: [HC_DIM * 4]f32 = @splat(0.0),
    conv_hist: []f32 = &.{},
    prev_tok_id: u32 = 0,
    prev2_tok_id: u32 = 0,
    has_prev: bool = false,
    has_prev2: bool = false,
    engram_kind: EngramKind = .none,
    engram_row_bytes: usize = 0,
    engram_xdna: ?xfmt.XdnaFile = null,
    engram_gf: ?gguf.GgufFile = null,
    engram_ti: ?gguf.TensorInfo = null,
    engram_fhandle: ?win.HANDLE = null,
    engram_mhandle: ?win.HANDLE = null,
    engram_mmap: ?[*]const u8 = null,
    engram_data: ?[*]const u8 = null, // Direct tensor base pointer for BOTH .xdna and .gguf mmap

    const EngramKind = enum { none, gguf_typed, xdna_q8_0, xdna_q4_g32 };

    fn hasEngram(self: *const PleState) bool {
        return self.engram_kind != .none;
    }

    fn engramLabel(self: *const PleState) []const u8 {
        return switch (self.engram_kind) {
            .none => "OFF",
            .gguf_typed => "GGUF-Q8_0",
            .xdna_q8_0 => "XDNA-Q8_0",
            .xdna_q4_g32 => "XDNA-Q4_G32",
        };
    }

    fn openEngram(self: *PleState, a: std.mem.Allocator, ep: [*:0]const u8) !void {
        if (xfmt.isXdnaFile(ep)) {
            var xf = try xfmt.XdnaFile.openMmap(a, ep);
            errdefer xf.close();
            const tv = xf.findTensor("per_layer_token_embd.weight") orelse return error.TensorNotFound;
            const dt = try tv.entry.dtypeEnum();
            switch (dt) {
                .q8_0 => {
                    self.engram_kind = .xdna_q8_0;
                    self.engram_row_bytes = 136;
                },
                .q4_g32_row => {
                    self.engram_kind = .xdna_q4_g32;
                    self.engram_row_bytes = q4.ENGRAM_Q4_G32_ROW_BYTES;
                },
                else => return error.UnsupportedDType,
            }
            self.engram_data = tv.data.ptr;
            self.engram_xdna = xf;
            return;
        }
        // Silent `.gguf` fallback for legacy `engram-Q8_0.gguf_file`
        self.engram_gf = try gguf.GgufFile.open(a, ep);
        const ti = self.engram_gf.?.findTensor("per_layer_token_embd.weight") orelse return error.TensorNotFound;
        self.engram_ti = ti;
        self.engram_row_bytes = try ti.ggml_type.rowBytes(128);
        self.engram_kind = .gguf_typed;
        if (comptime hrx.is_supported) {
            const fh = win.CreateFileA(ep, win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
            if (@intFromPtr(fh) != win.INVALID_HANDLE_VALUE) {
                if (win.CreateFileMappingA(fh, null, win.PAGE_READONLY, 0, 0, null)) |mh| {
                    if (win.MapViewOfFile(mh, win.FILE_MAP_READ, 0, 0, 0)) |vp| {
                        self.engram_fhandle = fh;
                        self.engram_mhandle = mh;
                        const mp: [*]const u8 = @ptrCast(vp);
                        self.engram_mmap = mp;
                        self.engram_data = mp + @as(usize, @intCast(ti.data_offset));
                    } else {
                        _ = win.CloseHandle(mh);
                        _ = win.CloseHandle(fh);
                    }
                } else {
                    _ = win.CloseHandle(fh);
                }
            }
        }
    }

    inline fn readEngramRow(self: *PleState, idx: usize, dst: []f32) !void {
        const rb = self.engram_row_bytes;
        const byte_off: u64 = @as(u64, idx) * @as(u64, rb);
        switch (self.engram_kind) {
            .none => return,
            .xdna_q4_g32 => {
                const base = self.engram_data orelse return error.MmapFailed;
                q4.dequantQ4G32Row(base[@intCast(byte_off)..][0..rb], dst);
            },
            .xdna_q8_0 => {
                const base = self.engram_data orelse return error.MmapFailed;
                try gguf.dequantizeRow(.Q8_0, base[@intCast(byte_off)..][0..rb], dst);
            },
            .gguf_typed => {
                const ti = self.engram_ti.?;
                if (self.engram_data) |base| {
                    try gguf.dequantizeRow(ti.ggml_type, base[@intCast(byte_off)..][0..rb], dst);
                } else {
                    var raw_row: [160]u8 = undefined;
                    const gf = &self.engram_gf.?;
                    try gf.reader.seekTo(ti.data_offset + byte_off);
                    try gf.reader.readExact(raw_row[0..rb]);
                    try gguf.dequantizeRow(ti.ggml_type, raw_row[0..rb], dst);
                }
            },
        }
    }

    fn deinit(self: *PleState, a: std.mem.Allocator) void {
        if (self.ple_key_q8.len > 0) a.free(self.ple_key_q8);
        if (self.ple_value_q8.len > 0) a.free(self.ple_value_q8);
        if (self.conv_hist.len > 0) a.free(self.conv_hist);
        if (self.engram_xdna) |*ex| ex.close();
        if (comptime hrx.is_supported) {
            if (self.engram_mmap) |p| _ = win.UnmapViewOfFile(@ptrCast(p));
            if (self.engram_mhandle) |mh| _ = win.CloseHandle(mh);
            if (self.engram_fhandle) |fh| _ = win.CloseHandle(fh);
        }
        if (self.engram_gf) |*eg| eg.close();
    }

    fn saveSnap(self: *const PleState, snap: *PleSnap) void {
        snap.prev_tok_id = self.prev_tok_id;
        snap.prev2_tok_id = self.prev2_tok_id;
        snap.has_prev = self.has_prev;
        snap.has_prev2 = self.has_prev2;
        if (self.conv_hist.len > 0 and snap.conv_hist.len == self.conv_hist.len) {
            @memcpy(snap.conv_hist, self.conv_hist);
        }
    }

    fn loadSnap(self: *PleState, snap: *const PleSnap) void {
        self.prev_tok_id = snap.prev_tok_id;
        self.prev2_tok_id = snap.prev2_tok_id;
        self.has_prev = snap.has_prev;
        self.has_prev2 = snap.has_prev2;
        if (self.conv_hist.len > 0 and snap.conv_hist.len == self.conv_hist.len) {
            @memcpy(self.conv_hist, snap.conv_hist);
        }
    }

    fn copySnap(dst: *PleSnap, src: *const PleSnap) void {
        dst.prev_tok_id = src.prev_tok_id;
        dst.prev2_tok_id = src.prev2_tok_id;
        dst.has_prev = src.has_prev;
        dst.has_prev2 = src.has_prev2;
        if (dst.conv_hist.len > 0 and dst.conv_hist.len == src.conv_hist.len) {
            @memcpy(dst.conv_hist, src.conv_hist);
        }
    }

    fn prefetchBatch(self: *const PleState, comptime B: usize, tok_ids: [B]u32) void {
        if (comptime !hrx.is_supported) return;
        if (!self.active or self.engram_data == null or self.engram_row_bytes == 0) return;
        const base = self.engram_data.?;
        const rb = self.engram_row_bytes;
        var p1 = self.prev_tok_id;
        var p2 = self.prev2_tok_id;
        var hp1 = self.has_prev;
        var hp2 = self.has_prev2;
        var ranges: [MAX_B * 16]win.WIN32_MEMORY_RANGE_ENTRY = undefined;
        var cnt: usize = 0;
        inline for (0..B) |t| {
            const tid = tok_ids[t];
            const t0: u64 = tid;
            const t1: u64 = if (hp1) p1 else self.eos_id;
            const t2: u64 = if (hp2) p2 else self.eos_id;
            p2 = p1;
            hp2 = hp1;
            p1 = tid;
            hp1 = true;
            for (0..16) |h| {
                var hash: u64 = t0 *% self.mults[0] ^ t1 *% self.mults[1];
                if (h >= 8) hash ^= t2 *% self.mults[2];
                const idx: usize = @intCast(self.offsets[h] + (hash % self.vocabs[h]));
                const off: usize = @intCast(@as(u64, idx) * @as(u64, rb));
                ranges[cnt] = .{ .VirtualAddress = @ptrCast(@constCast(base + off)), .NumberOfBytes = rb };
                cnt += 1;
            }
        }
        _ = win.PrefetchVirtualMemory(win.GetCurrentProcess(), cnt, &ranges, 0);
    }

    fn prefetchPrefillN(self: *const PleState, tok_ids: []const u32) void {
        if (comptime !hrx.is_supported) return;
        if (!self.active or self.engram_data == null or self.engram_row_bytes == 0) return;
        const base = self.engram_data.?;
        const rb = self.engram_row_bytes;
        var p1 = self.prev_tok_id;
        var p2 = self.prev2_tok_id;
        var hp1 = self.has_prev;
        var hp2 = self.has_prev2;
        const n_pf = @min(tok_ids.len, 128);
        var ranges: [64 * 16]win.WIN32_MEMORY_RANGE_ENTRY = undefined;
        var cnt: usize = 0;
        for (tok_ids[0..n_pf]) |tid| {
            const t0: u64 = tid;
            const t1: u64 = if (hp1) p1 else self.eos_id;
            const t2: u64 = if (hp2) p2 else self.eos_id;
            p2 = p1;
            hp2 = hp1;
            p1 = tid;
            hp1 = true;
            for (0..16) |h| {
                var hash: u64 = t0 *% self.mults[0] ^ t1 *% self.mults[1];
                if (h >= 8) hash ^= t2 *% self.mults[2];
                const idx: usize = @intCast(self.offsets[h] + (hash % self.vocabs[h]));
                const off: usize = @intCast(@as(u64, idx) * @as(u64, rb));
                ranges[cnt] = .{ .VirtualAddress = @ptrCast(@constCast(base + off)), .NumberOfBytes = rb };
                cnt += 1;
            }
            if (cnt == ranges.len) {
                _ = win.PrefetchVirtualMemory(win.GetCurrentProcess(), cnt, &ranges, 0);
                cnt = 0;
            }
        }
        if (cnt > 0) _ = win.PrefetchVirtualMemory(win.GetCurrentProcess(), cnt, &ranges, 0);
    }

    fn applyBatch(
        self: *PleState,
        comptime B: usize,
        pool: *q4.ThreadPool,
        tok_ids: [B]u32,
        res_hc: *[MAX_B][HC_DIM]f32,
        snap_p: *[MAX_B - 1]PleSnap,
        save_snaps: bool,
        eps: f32,
    ) !void {
        @setEvalBranchQuota(32768);
        if (!self.active or !self.hasEngram()) return;

        var embs: [B][HIDDEN]f32 = undefined;
        var emb_slices: [B][]const f32 = undefined;
        var tok_prev: [B]u32 = undefined;
        var tok_prev2: [B]u32 = undefined;
        var tok_hp: [B]bool = undefined;
        var tok_hp2: [B]bool = undefined;

        inline for (0..B) |t| {
            const tid = tok_ids[t];
            const t0: u64 = tid;
            const t1: u64 = if (self.has_prev) self.prev_tok_id else self.eos_id;
            const t2: u64 = if (self.has_prev2) self.prev2_tok_id else self.eos_id;
            self.prev2_tok_id = self.prev_tok_id;
            self.has_prev2 = self.has_prev;
            self.prev_tok_id = tid;
            self.has_prev = true;
            tok_prev[t] = self.prev_tok_id;
            tok_prev2[t] = self.prev2_tok_id;
            tok_hp[t] = self.has_prev;
            tok_hp2[t] = self.has_prev2;

            for (0..16) |h| {
                var hash: u64 = t0 *% self.mults[0] ^ t1 *% self.mults[1];
                if (h >= 8) hash ^= t2 *% self.mults[2];
                const idx: usize = @intCast(self.offsets[h] + (hash % self.vocabs[h]));
                try self.readEngramRow(idx, embs[t][h * 128 .. (h + 1) * 128]);
            }
            emb_slices[t] = &embs[t];
        }

        // ONE batched Zen 5 VNNI Q8_0 matvec for ple_key (8192x2048) + ple_value (2048x2048)!
        var emb_q: [B][HIDDEN]i8 = undefined;
        var emb_dx: [B][HIDDEN / 32]f32 = undefined;
        var emb_b128: [B][HIDDEN / 32]f32 = undefined;
        var emb_qrefs: [B]q4.QuantXQ8Ref = undefined;
        inline for (0..B) |t| emb_qrefs[t] = q4.quantizeXQ8(&embs[t], &emb_q[t], &emb_dx[t], &emb_b128[t]);
        var keys: [B][HC_DIM]f32 = undefined;
        var vals: [B][HIDDEN]f32 = undefined;
        const q8_rb = (HIDDEN / 32) * 34;
        const PleCtx = struct {
            xs: [B][]const f32,
            qxs: [B]q4.QuantXQ8Ref,
            pk_q8: []const u8,
            pv_q8: []const u8,
            keys_o: *[B][HC_DIM]f32,
            vals_o: *[B][HIDDEN]f32,
            rb_q8: usize,
            fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                var r = r0;
                while (r < r1) {
                    if (r + 4 <= r1 and r + 4 <= HC_DIM) {
                        const v4 = q4.dotQ8Q8x4Batch(
                            B,
                            c.pk_q8[r * c.rb_q8 .. (r + 1) * c.rb_q8],
                            c.pk_q8[(r + 1) * c.rb_q8 .. (r + 2) * c.rb_q8],
                            c.pk_q8[(r + 2) * c.rb_q8 .. (r + 3) * c.rb_q8],
                            c.pk_q8[(r + 3) * c.rb_q8 .. (r + 4) * c.rb_q8],
                            c.qxs,
                            HIDDEN,
                        );
                        inline for (0..4) |j| inline for (0..B) |t| {
                            c.keys_o[t][r + j] = v4[j][t];
                        };
                        r += 4;
                    } else if (r >= HC_DIM and r + 4 <= r1) {
                        const vr = r - HC_DIM;
                        const v4 = q4.dotQ8Q8x4Batch(
                            B,
                            c.pv_q8[vr * c.rb_q8 .. (vr + 1) * c.rb_q8],
                            c.pv_q8[(vr + 1) * c.rb_q8 .. (vr + 2) * c.rb_q8],
                            c.pv_q8[(vr + 2) * c.rb_q8 .. (vr + 3) * c.rb_q8],
                            c.pv_q8[(vr + 3) * c.rb_q8 .. (vr + 4) * c.rb_q8],
                            c.qxs,
                            HIDDEN,
                        );
                        inline for (0..4) |j| inline for (0..B) |t| {
                            c.vals_o[t][vr + j] = v4[j][t];
                        };
                        r += 4;
                    } else if (r < HC_DIM) {
                        const vb = q4.dotQ8F32Batch(B, c.pk_q8[r * c.rb_q8 .. (r + 1) * c.rb_q8], c.xs);
                        inline for (0..B) |t| c.keys_o[t][r] = vb[t];
                        r += 1;
                    } else {
                        const vr = r - HC_DIM;
                        const vb = q4.dotQ8F32Batch(B, c.pv_q8[vr * c.rb_q8 .. (vr + 1) * c.rb_q8], c.xs);
                        inline for (0..B) |t| c.vals_o[t][vr] = vb[t];
                        r += 1;
                    }
                }
            }
        };
        const pctx = PleCtx{
            .xs = emb_slices, .qxs = emb_qrefs, .pk_q8 = self.ple_key_q8, .pv_q8 = self.ple_value_q8,
            .keys_o = &keys, .vals_o = &vals, .rb_q8 = q8_rb,
        };
        pool.parallelFor(HC_DIM + HIDDEN, PleCtx.run, @ptrCast(&pctx));

        const inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HIDDEN)));
        inline for (0..B) |t| {
            var gated: [HC_DIM]f32 = undefined;
            for (0..HC) |c| {
                var kn: [HIDDEN]f32 = undefined;
                var qn: [HIDDEN]f32 = undefined;
                q4.rmsNorm(&kn, keys[t][c * HIDDEN .. (c + 1) * HIDDEN], self.norm_key[c * HIDDEN .. (c + 1) * HIDDEN], eps);
                q4.rmsNorm(&qn, res_hc[t][c * HIDDEN .. (c + 1) * HIDDEN], self.norm_query[c * HIDDEN .. (c + 1) * HIDDEN], eps);
                const g = q4.dotF32(&qn, &kn) * inv_sqrt;
                const sgn: f32 = if (g > 0.0) 1.0 else if (g < 0.0) -1.0 else 0.0;
                const gate_val = sigmoid(sgn * @sqrt(@abs(g) + 1e-6));
                const gv: V16 = @splat(gate_val);
                var i: usize = 0;
                while (i < HIDDEN) : (i += 16) {
                    gated[c * HIDDEN + i ..][0..16].* = gv * @as(V16, vals[t][i..][0..16].*);
                }
            }

            var normed: [HC_DIM]f32 = undefined;
            for (0..HC) |c| {
                q4.rmsNorm(
                    normed[c * HIDDEN .. (c + 1) * HIDDEN],
                    gated[c * HIDDEN .. (c + 1) * HIDDEN],
                    self.norm_conv[c * HIDDEN .. (c + 1) * HIDDEN],
                    eps,
                );
            }
            if (self.conv_hist.len > 0) {
                var ch: usize = 0;
                while (ch < HC_DIM) : (ch += 16) {
                    var acc_arr: [16]f32 = undefined;
                    inline for (0..16) |k| {
                        const ci = ch + k;
                        const w0 = self.conv_w[ci * 4 + 0];
                        const w1 = self.conv_w[ci * 4 + 1];
                        const w2 = self.conv_w[ci * 4 + 2];
                        const w3 = self.conv_w[ci * 4 + 3];
                        acc_arr[k] =
                            self.conv_hist[0 * HC_DIM + ci] * w0 +
                            self.conv_hist[3 * HC_DIM + ci] * w1 +
                            self.conv_hist[6 * HC_DIM + ci] * w2 +
                            normed[ci] * w3;
                        inline for (0..8) |h_i| self.conv_hist[h_i * HC_DIM + ci] = self.conv_hist[(h_i + 1) * HC_DIM + ci];
                        self.conv_hist[8 * HC_DIM + ci] = normed[ci];
                    }
                    const av16: V16 = acc_arr;
                    const silu_v = av16 * q4.fastSigmoidV16(av16);
                    res_hc[t][ch..][0..16].* = @as(V16, res_hc[t][ch..][0..16].*) + @as(V16, gated[ch..][0..16].*) + silu_v;
                }
            }
            if (comptime B > 1) {
                if (save_snaps and t + 1 < B) {
                    snap_p[t].prev_tok_id = tok_prev[t];
                    snap_p[t].prev2_tok_id = tok_prev2[t];
                    snap_p[t].has_prev = tok_hp[t];
                    snap_p[t].has_prev2 = tok_hp2[t];
                    if (self.conv_hist.len > 0 and snap_p[t].conv_hist.len == self.conv_hist.len) {
                        @memcpy(snap_p[t].conv_hist, self.conv_hist);
                    }
                }
            }
        }
    }

    /// Multi-slot `B = 1..4` PLE / Engram application across `B` independent concurrent requests:
    /// gathers each slot's 3-gram Engram row, executes ONE shared `B`-wide VNNI Q8_0 GEMM over
    /// `ple_key_q8` + `ple_value_q8`, and updates each slot's private `conv_hist` in place!
    fn applyMultiSlot(
        self: *PleState,
        comptime B: usize,
        pool: *q4.ThreadPool,
        tok_ids: [B]u32,
        slot_snaps: [B]*PleSnap,
        res_hc: *[MAX_B][HC_DIM]f32,
        eps: f32,
    ) !void {
        @setEvalBranchQuota(32768);
        if (!self.active or !self.hasEngram()) return;

        var embs: [B][HIDDEN]f32 = undefined;
        var emb_slices: [B][]const f32 = undefined;

        inline for (0..B) |t| {
            const sn = slot_snaps[t];
            const tid = tok_ids[t];
            const t0: u64 = tid;
            const t1: u64 = if (sn.has_prev) sn.prev_tok_id else self.eos_id;
            const t2: u64 = if (sn.has_prev2) sn.prev2_tok_id else self.eos_id;
            sn.prev2_tok_id = sn.prev_tok_id;
            sn.has_prev2 = sn.has_prev;
            sn.prev_tok_id = tid;
            sn.has_prev = true;

            for (0..16) |h| {
                var hash: u64 = t0 *% self.mults[0] ^ t1 *% self.mults[1];
                if (h >= 8) hash ^= t2 *% self.mults[2];
                const idx: usize = @intCast(self.offsets[h] + (hash % self.vocabs[h]));
                try self.readEngramRow(idx, embs[t][h * 128 .. (h + 1) * 128]);
            }
            emb_slices[t] = &embs[t];
        }

        var emb_q: [B][HIDDEN]i8 = undefined;
        var emb_dx: [B][HIDDEN / 32]f32 = undefined;
        var emb_b128: [B][HIDDEN / 32]f32 = undefined;
        var emb_qrefs: [B]q4.QuantXQ8Ref = undefined;
        inline for (0..B) |t| emb_qrefs[t] = q4.quantizeXQ8(&embs[t], &emb_q[t], &emb_dx[t], &emb_b128[t]);
        var keys: [B][HC_DIM]f32 = undefined;
        var vals: [B][HIDDEN]f32 = undefined;
        const q8_rb = (HIDDEN / 32) * 34;
        const PleCtx = struct {
            xs: [B][]const f32,
            qxs: [B]q4.QuantXQ8Ref,
            pk_q8: []const u8,
            pv_q8: []const u8,
            keys_o: *[B][HC_DIM]f32,
            vals_o: *[B][HIDDEN]f32,
            rb_q8: usize,
            fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                var r = r0;
                while (r < r1) {
                    if (r + 4 <= r1 and r + 4 <= HC_DIM) {
                        const v4 = q4.dotQ8Q8x4Batch(
                            B,
                            c.pk_q8[r * c.rb_q8 .. (r + 1) * c.rb_q8],
                            c.pk_q8[(r + 1) * c.rb_q8 .. (r + 2) * c.rb_q8],
                            c.pk_q8[(r + 2) * c.rb_q8 .. (r + 3) * c.rb_q8],
                            c.pk_q8[(r + 3) * c.rb_q8 .. (r + 4) * c.rb_q8],
                            c.qxs,
                            HIDDEN,
                        );
                        inline for (0..4) |j| inline for (0..B) |t| {
                            c.keys_o[t][r + j] = v4[j][t];
                        };
                        r += 4;
                    } else if (r >= HC_DIM and r + 4 <= r1) {
                        const vr = r - HC_DIM;
                        const v4 = q4.dotQ8Q8x4Batch(
                            B,
                            c.pv_q8[vr * c.rb_q8 .. (vr + 1) * c.rb_q8],
                            c.pv_q8[(vr + 1) * c.rb_q8 .. (vr + 2) * c.rb_q8],
                            c.pv_q8[(vr + 2) * c.rb_q8 .. (vr + 3) * c.rb_q8],
                            c.pv_q8[(vr + 3) * c.rb_q8 .. (vr + 4) * c.rb_q8],
                            c.qxs,
                            HIDDEN,
                        );
                        inline for (0..4) |j| inline for (0..B) |t| {
                            c.vals_o[t][vr + j] = v4[j][t];
                        };
                        r += 4;
                    } else if (r < HC_DIM) {
                        const vb = q4.dotQ8F32Batch(B, c.pk_q8[r * c.rb_q8 .. (r + 1) * c.rb_q8], c.xs);
                        inline for (0..B) |t| c.keys_o[t][r] = vb[t];
                        r += 1;
                    } else {
                        const vr = r - HC_DIM;
                        const vb = q4.dotQ8F32Batch(B, c.pv_q8[vr * c.rb_q8 .. (vr + 1) * c.rb_q8], c.xs);
                        inline for (0..B) |t| c.vals_o[t][vr] = vb[t];
                        r += 1;
                    }
                }
            }
        };
        const pctx = PleCtx{
            .xs = emb_slices, .qxs = emb_qrefs, .pk_q8 = self.ple_key_q8, .pv_q8 = self.ple_value_q8,
            .keys_o = &keys, .vals_o = &vals, .rb_q8 = q8_rb,
        };
        pool.parallelFor(HC_DIM + HIDDEN, PleCtx.run, @ptrCast(&pctx));

        const inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HIDDEN)));
        inline for (0..B) |t| {
            const sn = slot_snaps[t];
            var gated: [HC_DIM]f32 = undefined;
            for (0..HC) |c| {
                var kn: [HIDDEN]f32 = undefined;
                var qn: [HIDDEN]f32 = undefined;
                q4.rmsNorm(&kn, keys[t][c * HIDDEN .. (c + 1) * HIDDEN], self.norm_key[c * HIDDEN .. (c + 1) * HIDDEN], eps);
                q4.rmsNorm(&qn, res_hc[t][c * HIDDEN .. (c + 1) * HIDDEN], self.norm_query[c * HIDDEN .. (c + 1) * HIDDEN], eps);
                const g = q4.dotF32(&qn, &kn) * inv_sqrt;
                const sgn: f32 = if (g > 0.0) 1.0 else if (g < 0.0) -1.0 else 0.0;
                const gate_val = sigmoid(sgn * @sqrt(@abs(g) + 1e-6));
                const gv: V16 = @splat(gate_val);
                var i: usize = 0;
                while (i < HIDDEN) : (i += 16) {
                    gated[c * HIDDEN + i ..][0..16].* = gv * @as(V16, vals[t][i..][0..16].*);
                }
            }

            var normed: [HC_DIM]f32 = undefined;
            for (0..HC) |c| {
                q4.rmsNorm(
                    normed[c * HIDDEN .. (c + 1) * HIDDEN],
                    gated[c * HIDDEN .. (c + 1) * HIDDEN],
                    self.norm_conv[c * HIDDEN .. (c + 1) * HIDDEN],
                    eps,
                );
            }
            if (sn.conv_hist.len >= 9 * HC_DIM) {
                var ch: usize = 0;
                while (ch < HC_DIM) : (ch += 16) {
                    var acc_arr: [16]f32 = undefined;
                    inline for (0..16) |k| {
                        const ci = ch + k;
                        const w0 = self.conv_w[ci * 4 + 0];
                        const w1 = self.conv_w[ci * 4 + 1];
                        const w2 = self.conv_w[ci * 4 + 2];
                        const w3 = self.conv_w[ci * 4 + 3];
                        acc_arr[k] =
                            sn.conv_hist[0 * HC_DIM + ci] * w0 +
                            sn.conv_hist[3 * HC_DIM + ci] * w1 +
                            sn.conv_hist[6 * HC_DIM + ci] * w2 +
                            normed[ci] * w3;
                        inline for (0..8) |h_i| sn.conv_hist[h_i * HC_DIM + ci] = sn.conv_hist[(h_i + 1) * HC_DIM + ci];
                        sn.conv_hist[8 * HC_DIM + ci] = normed[ci];
                    }
                    const av16: V16 = acc_arr;
                    const silu_v = av16 * q4.fastSigmoidV16(av16);
                    res_hc[t][ch..][0..16].* = @as(V16, res_hc[t][ch..][0..16].*) + @as(V16, gated[ch..][0..16].*) + silu_v;
                }
            }
        }
    }

    /// Paired multi-slot PLE / Engram (`P = 1..2` concurrent streams x `2` sequential `[cur, draft]` tokens = `B = P * 2`):
    /// runs ONE shared `B`-wide VNNI Q8_0 GEMM over `ple_key_q8` + `ple_value_q8`, and snapshots each slot's
    /// post-`tok0` `PleSnap` into `undo_snaps[p]` before advancing `tok1` so draft rejection rolls back in <6 us!
    fn applyMultiSlotPairs(
        self: *PleState,
        comptime P: usize,
        pool: *q4.ThreadPool,
        tok_ids: [P * 2]u32,
        slot_snaps: [P]*PleSnap,
        undo_snaps: *[MAX_B - 1]PleSnap,
        res_hc: *[MAX_B][HC_DIM]f32,
        eps: f32,
    ) !void {
        @setEvalBranchQuota(32768);
        const B: usize = P * 2;
        if (!self.active or !self.hasEngram()) return;

        var embs: [B][HIDDEN]f32 = undefined;
        var emb_slices: [B][]const f32 = undefined;

        inline for (0..P) |p| {
            const sn = slot_snaps[p];
            inline for (0..2) |step| {
                const lane = p * 2 + step;
                const tid = tok_ids[lane];
                const t0: u64 = tid;
                const t1: u64 = if (sn.has_prev) sn.prev_tok_id else self.eos_id;
                const t2: u64 = if (sn.has_prev2) sn.prev2_tok_id else self.eos_id;
                sn.prev2_tok_id = sn.prev_tok_id;
                sn.has_prev2 = sn.has_prev;
                sn.prev_tok_id = tid;
                sn.has_prev = true;
                if (step == 0) {
                    undo_snaps[p].prev_tok_id = sn.prev_tok_id;
                    undo_snaps[p].prev2_tok_id = sn.prev2_tok_id;
                    undo_snaps[p].has_prev = sn.has_prev;
                    undo_snaps[p].has_prev2 = sn.has_prev2;
                }

                for (0..16) |h| {
                    var hash: u64 = t0 *% self.mults[0] ^ t1 *% self.mults[1];
                    if (h >= 8) hash ^= t2 *% self.mults[2];
                    const idx: usize = @intCast(self.offsets[h] + (hash % self.vocabs[h]));
                    try self.readEngramRow(idx, embs[lane][h * 128 .. (h + 1) * 128]);
                }
                emb_slices[lane] = &embs[lane];
            }
        }

        var emb_q: [B][HIDDEN]i8 = undefined;
        var emb_dx: [B][HIDDEN / 32]f32 = undefined;
        var emb_b128: [B][HIDDEN / 32]f32 = undefined;
        var emb_qrefs: [B]q4.QuantXQ8Ref = undefined;
        inline for (0..B) |t| emb_qrefs[t] = q4.quantizeXQ8(&embs[t], &emb_q[t], &emb_dx[t], &emb_b128[t]);
        var keys: [B][HC_DIM]f32 = undefined;
        var vals: [B][HIDDEN]f32 = undefined;
        const q8_rb = (HIDDEN / 32) * 34;
        const PlePairCtx = struct {
            xs: [B][]const f32,
            qxs: [B]q4.QuantXQ8Ref,
            pk_q8: []const u8,
            pv_q8: []const u8,
            keys_o: *[B][HC_DIM]f32,
            vals_o: *[B][HIDDEN]f32,
            rb_q8: usize,
            fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                var r = r0;
                while (r < r1) {
                    if (r + 4 <= r1 and r + 4 <= HC_DIM) {
                        const v4 = q4.dotQ8Q8x4Batch(
                            B,
                            c.pk_q8[r * c.rb_q8 .. (r + 1) * c.rb_q8],
                            c.pk_q8[(r + 1) * c.rb_q8 .. (r + 2) * c.rb_q8],
                            c.pk_q8[(r + 2) * c.rb_q8 .. (r + 3) * c.rb_q8],
                            c.pk_q8[(r + 3) * c.rb_q8 .. (r + 4) * c.rb_q8],
                            c.qxs,
                            HIDDEN,
                        );
                        inline for (0..4) |j| inline for (0..B) |t| {
                            c.keys_o[t][r + j] = v4[j][t];
                        };
                        r += 4;
                    } else if (r >= HC_DIM and r + 4 <= r1) {
                        const vr = r - HC_DIM;
                        const v4 = q4.dotQ8Q8x4Batch(
                            B,
                            c.pv_q8[vr * c.rb_q8 .. (vr + 1) * c.rb_q8],
                            c.pv_q8[(vr + 1) * c.rb_q8 .. (vr + 2) * c.rb_q8],
                            c.pv_q8[(vr + 2) * c.rb_q8 .. (vr + 3) * c.rb_q8],
                            c.pv_q8[(vr + 3) * c.rb_q8 .. (vr + 4) * c.rb_q8],
                            c.qxs,
                            HIDDEN,
                        );
                        inline for (0..4) |j| inline for (0..B) |t| {
                            c.vals_o[t][vr + j] = v4[j][t];
                        };
                        r += 4;
                    } else if (r < HC_DIM) {
                        const vb = q4.dotQ8F32Batch(B, c.pk_q8[r * c.rb_q8 .. (r + 1) * c.rb_q8], c.xs);
                        inline for (0..B) |t| c.keys_o[t][r] = vb[t];
                        r += 1;
                    } else {
                        const vr = r - HC_DIM;
                        const vb = q4.dotQ8F32Batch(B, c.pv_q8[vr * c.rb_q8 .. (vr + 1) * c.rb_q8], c.xs);
                        inline for (0..B) |t| c.vals_o[t][vr] = vb[t];
                        r += 1;
                    }
                }
            }
        };
        const pctx = PlePairCtx{
            .xs = emb_slices, .qxs = emb_qrefs, .pk_q8 = self.ple_key_q8, .pv_q8 = self.ple_value_q8,
            .keys_o = &keys, .vals_o = &vals, .rb_q8 = q8_rb,
        };
        pool.parallelFor(HC_DIM + HIDDEN, PlePairCtx.run, @ptrCast(&pctx));

        const inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HIDDEN)));
        inline for (0..P) |p| {
            const sn = slot_snaps[p];
            inline for (0..2) |step| {
                const lane = p * 2 + step;
                var gated: [HC_DIM]f32 = undefined;
                for (0..HC) |c| {
                    var kn: [HIDDEN]f32 = undefined;
                    var qn: [HIDDEN]f32 = undefined;
                    q4.rmsNorm(&kn, keys[lane][c * HIDDEN .. (c + 1) * HIDDEN], self.norm_key[c * HIDDEN .. (c + 1) * HIDDEN], eps);
                    q4.rmsNorm(&qn, res_hc[lane][c * HIDDEN .. (c + 1) * HIDDEN], self.norm_query[c * HIDDEN .. (c + 1) * HIDDEN], eps);
                    const g = q4.dotF32(&qn, &kn) * inv_sqrt;
                    const sgn: f32 = if (g > 0.0) 1.0 else if (g < 0.0) -1.0 else 0.0;
                    const gate_val = sigmoid(sgn * @sqrt(@abs(g) + 1e-6));
                    const gv: V16 = @splat(gate_val);
                    var i: usize = 0;
                    while (i < HIDDEN) : (i += 16) {
                        gated[c * HIDDEN + i ..][0..16].* = gv * @as(V16, vals[lane][i..][0..16].*);
                    }
                }

                var normed: [HC_DIM]f32 = undefined;
                for (0..HC) |c| {
                    q4.rmsNorm(
                        normed[c * HIDDEN .. (c + 1) * HIDDEN],
                        gated[c * HIDDEN .. (c + 1) * HIDDEN],
                        self.norm_conv[c * HIDDEN .. (c + 1) * HIDDEN],
                        eps,
                    );
                }
                if (sn.conv_hist.len >= 9 * HC_DIM) {
                    var ch: usize = 0;
                    while (ch < HC_DIM) : (ch += 16) {
                        var acc_arr: [16]f32 = undefined;
                        inline for (0..16) |k| {
                            const ci = ch + k;
                            const w0 = self.conv_w[ci * 4 + 0];
                            const w1 = self.conv_w[ci * 4 + 1];
                            const w2 = self.conv_w[ci * 4 + 2];
                            const w3 = self.conv_w[ci * 4 + 3];
                            acc_arr[k] =
                                sn.conv_hist[0 * HC_DIM + ci] * w0 +
                                sn.conv_hist[3 * HC_DIM + ci] * w1 +
                                sn.conv_hist[6 * HC_DIM + ci] * w2 +
                                normed[ci] * w3;
                            inline for (0..8) |h_i| sn.conv_hist[h_i * HC_DIM + ci] = sn.conv_hist[(h_i + 1) * HC_DIM + ci];
                            sn.conv_hist[8 * HC_DIM + ci] = normed[ci];
                        }
                        const av16: V16 = acc_arr;
                        const silu_v = av16 * q4.fastSigmoidV16(av16);
                        res_hc[lane][ch..][0..16].* = @as(V16, res_hc[lane][ch..][0..16].*) + @as(V16, gated[ch..][0..16].*) + silu_v;
                    }
                    if (step == 0 and undo_snaps[p].conv_hist.len == sn.conv_hist.len) {
                        @memcpy(undo_snaps[p].conv_hist, sn.conv_hist);
                    }
                }
            }
        }
    }

    /// Single-pass `B=N` PLE / Engram application: reads `ple_key_q8` (17 MB) + `ple_value_q8` (4.3 MB) ONCE for all `n` tokens!
    fn applyPrefillN(
        self: *PleState,
        pool: *q4.ThreadPool,
        pf: *PrefillScratch,
        tok_ids: []const u32,
        res_hc: [][HC_DIM]f32,
        eps: f32,
    ) !void {
        if (!self.active or !self.hasEngram()) return;
        const n = tok_ids.len;

        // 1. Lookup Engram hashes -> pf.cur[0..n]
        for (0..n) |t| {
            const tid = tok_ids[t];
            const t0: u64 = tid;
            const t1: u64 = if (self.has_prev) self.prev_tok_id else self.eos_id;
            const t2: u64 = if (self.has_prev2) self.prev2_tok_id else self.eos_id;
            self.prev2_tok_id = self.prev_tok_id;
            self.has_prev2 = self.has_prev;
            self.prev_tok_id = tid;
            self.has_prev = true;

            for (0..16) |h| {
                var hash: u64 = t0 *% self.mults[0] ^ t1 *% self.mults[1];
                if (h >= 8) hash ^= t2 *% self.mults[2];
                const idx: usize = @intCast(self.offsets[h] + (hash % self.vocabs[h]));
                try self.readEngramRow(idx, pf.cur[t][h * 128 .. (h + 1) * 128]);
            }
            pf.q8_refs[t] = q4.quantizeXQ8(&pf.cur[t], pf.q8_8k_q[t][0..HIDDEN], pf.q8_8k_dx[t][0 .. HIDDEN / 32], pf.q8_8k_b[t][0 .. HIDDEN / 32]);
        }

        // 2. Single-pass Q8 VNNI GEMM: keys -> pf.hc_xn (n x 8192), vals -> pf.bout (n x 2048)
        matvecQ8PrefillN(pool, self.ple_key_q8, HC_DIM, HIDDEN, pf.q8_refs[0..n], @as([*]f32, @ptrCast(pf.hc_xn.ptr))[0 .. n * HC_DIM], HC_DIM);
        matvecQ8PrefillN(pool, self.ple_value_q8, HIDDEN, HIDDEN, pf.q8_refs[0..n], @as([*]f32, @ptrCast(pf.bout.ptr))[0 .. n * HIDDEN], HIDDEN);

        // 3. Parallel gating + norm_conv -> pf.hc_gate (gated) & pf.hc_xn (normed, in-place overwrite after reading keys!)
        const GateCtx = struct {
            ple: *const PleState,
            pf: *PrefillScratch,
            rhc: []const [HC_DIM]f32,
            eps: f32,
            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                const inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HIDDEN)));
                for (t0..t1) |t| {
                    const gated = c.pf.hc_gate[t * HC_DIM .. (t + 1) * HC_DIM];
                    for (0..HC) |ch| {
                        var kn: [HIDDEN]f32 = undefined;
                        var qn: [HIDDEN]f32 = undefined;
                        q4.rmsNorm(&kn, c.pf.hc_xn[t][ch * HIDDEN .. (ch + 1) * HIDDEN], c.ple.norm_key[ch * HIDDEN .. (ch + 1) * HIDDEN], c.eps);
                        q4.rmsNorm(&qn, c.rhc[t][ch * HIDDEN .. (ch + 1) * HIDDEN], c.ple.norm_query[ch * HIDDEN .. (ch + 1) * HIDDEN], c.eps);
                        const g = q4.dotF32(&qn, &kn) * inv_sqrt;
                        const sgn: f32 = if (g > 0.0) 1.0 else if (g < 0.0) -1.0 else 0.0;
                        const gv: V16 = @splat(sigmoid(sgn * @sqrt(@abs(g) + 1e-6)));
                        var i: usize = 0;
                        while (i < HIDDEN) : (i += 16) {
                            gated[ch * HIDDEN + i ..][0..16].* = gv * @as(V16, c.pf.bout[t][i..][0..16].*);
                        }
                    }
                    for (0..HC) |ch| {
                        q4.rmsNorm(
                            c.pf.hc_xn[t][ch * HIDDEN .. (ch + 1) * HIDDEN],
                            gated[ch * HIDDEN .. (ch + 1) * HIDDEN],
                            c.ple.norm_conv[ch * HIDDEN .. (ch + 1) * HIDDEN],
                            c.eps,
                        );
                    }
                }
            }
        };
        const gctx = GateCtx{ .ple = self, .pf = pf, .rhc = res_hc, .eps = eps };
        pool.parallelForStep(n, 1, GateCtx.run, @ptrCast(&gctx));

        // 4. Single-barrier channel-parallel 9-tap dilated Conv1D across all `n` tokens!
        if (self.conv_hist.len > 0) {
            const ConvPleCtx = struct {
                ple: *PleState,
                pf: *const PrefillScratch,
                rhc: [][HC_DIM]f32,
                n: usize,
                fn run(b0: usize, b1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (b0..b1) |bi| {
                        const ch = bi * 16;
                        var hist: [9][16]f32 = undefined;
                        inline for (0..9) |h_i| {
                            @memcpy(&hist[h_i], c.ple.conv_hist[h_i * HC_DIM + ch ..][0..16]);
                        }
                        var w0: [16]f32 = undefined;
                        var w1: [16]f32 = undefined;
                        var w2: [16]f32 = undefined;
                        var w3: [16]f32 = undefined;
                        inline for (0..16) |k| {
                            const ci = ch + k;
                            w0[k] = c.ple.conv_w[ci * 4 + 0];
                            w1[k] = c.ple.conv_w[ci * 4 + 1];
                            w2[k] = c.ple.conv_w[ci * 4 + 2];
                            w3[k] = c.ple.conv_w[ci * 4 + 3];
                        }
                        const vw0: V16 = w0;
                        const vw1: V16 = w1;
                        const vw2: V16 = w2;
                        const vw3: V16 = w3;
                        for (0..c.n) |t| {
                            const x_v: V16 = c.pf.hc_xn[t][ch..][0..16].*;
                            const acc: V16 = @as(V16, hist[0]) * vw0 + @as(V16, hist[3]) * vw1 + @as(V16, hist[6]) * vw2 + x_v * vw3;
                            inline for (0..8) |h_i| hist[h_i] = hist[h_i + 1];
                            hist[8] = x_v;
                            const silu_v = acc * q4.fastSigmoidV16(acc);
                            const gv: V16 = c.pf.hc_gate[t * HC_DIM + ch ..][0..16].*;
                            c.rhc[t][ch..][0..16].* = @as(V16, c.rhc[t][ch..][0..16].*) + gv + silu_v;
                        }
                        inline for (0..9) |h_i| {
                            @memcpy(c.ple.conv_hist[h_i * HC_DIM + ch ..][0..16], &hist[h_i]);
                        }
                    }
                }
            };
            const cctx = ConvPleCtx{ .ple = self, .pf = pf, .rhc = res_hc, .n = n };
            pool.parallelForStep(HC_DIM / 16, 16, ConvPleCtx.run, @ptrCast(&cctx));
        }
    }
};

const Qwen4Layer = struct {
    is_full: bool,
    hc_attn_norm: [HC_DIM]f32,
    hc_attn: HcWeights,
    hc_ffn_norm: [HC_DIM]f32,
    hc_ffn: HcWeights,

    bo_qkv: hrx.Buffer,
    qkv_lo_iron: []u8 = &.{}, // Optional `.xdna` v2 `Lo4` residual for full 8-bit QKV (`Hi4 + Lo4`, cos >= 0.999984)
    bo_out: ?hrx.Buffer = null, // Optional persistent HRX BO for Out (2048x4096, mi=4) concurrent NPU prefill!
    out_iron: []u8, // 2048x4096 IRON INT4 (mi=4) (points into bo_out when present, else heap slice)
    out_lo_iron: []u8 = &.{}, // Optional `.xdna` v2 `Lo4` residual for full 8-bit Out (`Hi4 + Lo4`)

    ssm_ba_q8: []u8 = &.{},
    ssm_conv_w: []f32 = &.{},
    ssm_dt: [32]f32 = @splat(0.0),
    ssm_a: [32]f32 = @splat(0.0),
    ssm_norm: [128]f32 = @splat(1.0),

    q_norm: [256]f32 = @splat(1.0),
    k_norm: [256]f32 = @splat(1.0),

    router_q8: []u8,
    router_f32: []f32 = &.{}, // Optional `.xdna` v2 exact FP32 router (`256 x 2048`, zero routing flips!)
    shexp_gate_inp: [HIDDEN]f32,
    shexp_gu_q8: []u8 = &.{}, // Optional `.xdna` v2 lossless Planar Q8_BF16 shared expert `Gate+Up` (`1024 x 2048`)
    shexp_down_q8: []u8,
    exp_rot: ?*[5632]f32 = null, // Optional `.xdna` v2 WHT-128 Rademacher signs (`su_exp, sv_gate, sv_up, su_dn, sv_dn`)
    bo_exp_gu: ?hrx.Buffer = null, // Optional persistent NPU BO backing exp_gu_iron (zero extra RAM!)
    exp_gu_iron: []u8, // 257 x 2 * EXP_SLAB_BYTES (unified IRON INT4!)
    exp_dn_iron: []u8, // 256 x EXP_SLAB_BYTES
    exp_is_mmap: bool = false, // True when backed by zero-copy MapViewOfFile pack cache
    exp_va_base: ?*anyopaque = null, // Optional VirtualAlloc backing for zero-copy Vulkan MoE import

    // Optional Radeon 890M Vulkan zero-copy/shadow weight handles for Tri-Engine prefill
    vk_qkv: vk_gpu.VkBufferObj = .{},
    vk_qkv_lo: vk_gpu.VkBufferObj = .{},
    vk_out: vk_gpu.VkBufferObj = .{},
    vk_out_lo: vk_gpu.VkBufferObj = .{},
    vk_hc_attn_dn: vk_gpu.VkBufferObj = .{},
    vk_hc_attn_up: vk_gpu.VkBufferObj = .{},
    vk_hc_ffn_dn: vk_gpu.VkBufferObj = .{},
    vk_hc_ffn_up: vk_gpu.VkBufferObj = .{},
    vk_moe: vk_gpu.VkBufferObj = .{},
    vk_moe_dn_addr: u64 = 0,

    fn freeVk(self: *Qwen4Layer, vk: *vk_gpu.VkContext) void {
        vk.freeBuffer(&self.vk_moe);
        vk.freeBuffer(&self.vk_hc_ffn_up);
        vk.freeBuffer(&self.vk_hc_ffn_dn);
        vk.freeBuffer(&self.vk_hc_attn_up);
        vk.freeBuffer(&self.vk_hc_attn_dn);
        vk.freeBuffer(&self.vk_out_lo);
        vk.freeBuffer(&self.vk_out);
        vk.freeBuffer(&self.vk_qkv_lo);
        vk.freeBuffer(&self.vk_qkv);
        self.vk_moe_dn_addr = 0;
    }

    fn deinit(self: *Qwen4Layer, a: std.mem.Allocator) void {
        self.hc_attn.deinit(a);
        self.hc_ffn.deinit(a);
        self.bo_qkv.deinit();
        if (self.qkv_lo_iron.len > 0) a.free(self.qkv_lo_iron);
        if (self.bo_out) |*b| b.deinit() else a.free(self.out_iron);
        if (self.out_lo_iron.len > 0) a.free(self.out_lo_iron);
        if (self.ssm_ba_q8.len > 0) a.free(self.ssm_ba_q8);
        if (self.ssm_conv_w.len > 0) a.free(self.ssm_conv_w);
        a.free(self.router_q8);
        if (self.router_f32.len > 0) a.free(self.router_f32);
        if (self.shexp_gu_q8.len > 0) a.free(self.shexp_gu_q8);
        a.free(self.shexp_down_q8);
        if (self.exp_rot) |rp| a.destroy(rp);
        if (self.exp_va_base) |vp| {
            if (comptime hrx.is_supported) _ = win.VirtualFree(vp, 0, win.MEM_RELEASE);
        } else {
            if (self.bo_exp_gu) |*bo| {
                bo.deinit();
            } else if (!self.exp_is_mmap) {
                a.free(self.exp_gu_iron);
            }
            if (!self.exp_is_mmap) a.free(self.exp_dn_iron);
        }
    }
};

/// Unified token embedding source supporting zero-copy mmap `.xdna` F16, unmapped file-read `.xdna` F16, or GGUF.
const EmbedSource = struct {
    gf: ?*gguf.GgufFile = null,
    embd_ti: gguf.TensorInfo = undefined,
    raw_s: []u8 = &.{},
    emb_f16: ?[*]const f16 = null,
    emb_fh: ?win.HANDLE = null,
    emb_file_off: u64 = 0,

    fn readRow(self: *const EmbedSource, tok_id: u32, dst: *[HIDDEN]f32) !void {
        if (self.emb_f16) |ptr| {
            const row = ptr + @as(usize, tok_id) * HIDDEN;
            var i: usize = 0;
            while (i < HIDDEN) : (i += 16) {
                const vf16: @Vector(16, f16) = row[i..][0..16].*;
                dst[i..][0..16].* = @as(V16, @floatCast(vf16));
            }
            return;
        }
        if (comptime hrx.is_supported) {
            if (self.emb_fh) |fh| {
                var row_f16: [HIDDEN]f16 align(64) = undefined;
                const off: i64 = @intCast(self.emb_file_off + @as(u64, tok_id) * HIDDEN * 2);
                if (win.SetFilePointerEx(fh, off, null, win.FILE_BEGIN) == 0) return error.IoFailed;
                var got: win.DWORD = 0;
                if (win.ReadFile(fh, @ptrCast(&row_f16), HIDDEN * 2, &got, null) == 0 or got != HIDDEN * 2) return error.IoFailed;
                var i: usize = 0;
                while (i < HIDDEN) : (i += 16) {
                    const vf16: @Vector(16, f16) = row_f16[i..][0..16].*;
                    dst[i..][0..16].* = @as(V16, @floatCast(vf16));
                }
                return;
            }
        }
        try self.gf.?.readRowsF32(self.embd_ti, tok_id, 1, self.raw_s, dst);
    }
};

fn dupXdnaBytes(a: std.mem.Allocator, xf: *const xfmt.XdnaFile, name: []const u8) ![]u8 {
    const tv = xf.findTensor(name) orelse return error.TensorNotFound;
    const out = try a.alloc(u8, tv.data.len);
    @memcpy(out, tv.data);
    return out;
}

fn copyXdnaF32(xf: *const xfmt.XdnaFile, name: []const u8, dst: []f32) !void {
    const tv = xf.findTensor(name) orelse return error.TensorNotFound;
    if (tv.data.len < dst.len * 4) return error.TruncatedXdnaTensor;
    @memcpy(std.mem.sliceAsBytes(dst), tv.data[0 .. dst.len * 4]);
}

fn readWinExactAt(fh: win.HANDLE, file_off: u64, dst: []u8) !void {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
    if (win.SetFilePointerEx(fh, @intCast(file_off), null, win.FILE_BEGIN) == 0) return error.IoFailed;
    var off: usize = 0;
    while (off < dst.len) {
        const chunk: win.DWORD = @intCast(@min(dst.len - off, 64 * 1024 * 1024));
        var got: win.DWORD = 0;
        if (win.ReadFile(fh, dst.ptr + off, chunk, &got, null) == 0 or got == 0) return error.IoFailed;
        off += got;
    }
}

/// Built-in 1-layer Full-Attention + MoE `blk.40` (`nextn`) MTP drafter loaded directly from main GGUF or `.xdna` v1.
const MtpBlock = struct {
    active: bool = false,
    enorm: [HIDDEN]f32 = @splat(1.0),
    hnorm: [HC_DIM]f32 = @splat(1.0),
    eh_iron: []u8 = &.{}, // 2048x4096 IRON INT4 (mi=4)
    eh_lo_iron: []u8 = &.{}, // optional 8-bit residual IRON (mi=4)

    hc_attn_norm: [HC_DIM]f32 = @splat(1.0),
    hc_attn_down_q8: []u8 = &.{},
    hc_attn_up_q8: []u8 = &.{},
    hc_ffn_norm: [HC_DIM]f32 = @splat(1.0),
    hc_ffn_down_q8: []u8 = &.{},
    hc_ffn_up_q8: []u8 = &.{},
    hc_head_norm: [HC_DIM]f32 = @splat(1.0),
    hc_head_down_q8: []u8 = &.{},
    hc_head_up_q8: []u8 = &.{},

    qkv_iron: []u8 = &.{}, // 9216x2048 IRON INT4 (mi=8) -> ~0.25 ms on 12c Zen 5 (zero KMD sync!)
    qkv_lo_iron: []u8 = &.{}, // optional 8-bit residual IRON (mi=8)
    out_iron: []u8 = &.{}, // 2048x4096 IRON INT4 (mi=4)
    out_lo_iron: []u8 = &.{}, // optional 8-bit residual IRON (mi=4)
    q_norm: [256]f32 = @splat(1.0),
    k_norm: [256]f32 = @splat(1.0),

    router_w: []f32 = &.{},
    shexp_gate_inp: [HIDDEN]f32 = @splat(0.0),
    shexp_gu_q8p: []u8 = &.{}, // optional Planar Q8_BF16 (1024x2048)
    shexp_down_q8: []u8 = &.{},
    exp_gu_iron: []u8 = &.{},
    exp_dn_iron: []u8 = &.{},
    exp_is_mmap: bool = false,
    dense_only: bool = false,
    overlay_loaded: bool = false,
    has_spec_cost: bool = false,
    cal_g: [50]f32 = @splat(0.75),
    abar_g: [8]f32 = .{ 0.0, 0.72, 0.65, 0.58, 0.52, 0.57, 0.65, 0.51 },
    cal_s: [50]f32 = @splat(0.75),
    abar_s: [8]f32 = .{ 0.0, 0.76, 0.64, 0.60, 0.55, 0.60, 0.48, 0.50 },
    cost_t: [2]f32 = .{ 9.0, 9.26 },

    kv_mode: kv_cache.KvQuantMode = .q8,
    kk: []f16 = &.{},
    kv: []f16 = &.{},
    kk_q8: []i8 = &.{},
    kk_sc: []f16 = &.{},
    kv_q8: []i8 = &.{},
    kv_sc: []f16 = &.{},

    fn deinit(self: *MtpBlock, a: std.mem.Allocator) void {
        if (!self.active) return;
        a.free(self.eh_iron);
        if (self.eh_lo_iron.len > 0) a.free(self.eh_lo_iron);
        a.free(self.hc_attn_down_q8);
        a.free(self.hc_attn_up_q8);
        a.free(self.hc_ffn_down_q8);
        a.free(self.hc_ffn_up_q8);
        a.free(self.hc_head_down_q8);
        a.free(self.hc_head_up_q8);
        a.free(self.qkv_iron);
        if (self.qkv_lo_iron.len > 0) a.free(self.qkv_lo_iron);
        a.free(self.out_iron);
        if (self.out_lo_iron.len > 0) a.free(self.out_lo_iron);
        a.free(self.router_w);
        if (self.shexp_gu_q8p.len > 0) a.free(self.shexp_gu_q8p);
        a.free(self.shexp_down_q8);
        if (!self.exp_is_mmap) {
            a.free(self.exp_gu_iron);
            a.free(self.exp_dn_iron);
        }
        if (self.kk.len > 0) a.free(self.kk);
        if (self.kv.len > 0) a.free(self.kv);
        if (self.kk_q8.len > 0) a.free(self.kk_q8);
        if (self.kk_sc.len > 0) a.free(self.kk_sc);
        if (self.kv_q8.len > 0) a.free(self.kv_q8);
        if (self.kv_sc.len > 0) a.free(self.kv_sc);
    }

    inline fn calibratedProb(self: *const MtpBlock, raw_p: f32, is_sampled: bool) f32 {
        if (!self.has_spec_cost) return std.math.clamp(raw_p, 0.0, 1.0);
        const bin = std.math.clamp(@as(usize, @intFromFloat(@max(0.0, raw_p) * 50.0)), 0, 49);
        return (if (is_sampled) self.cal_s else self.cal_g)[bin];
    }

    fn applyOverlay(self: *MtpBlock, a: std.mem.Allocator, path: [*:0]const u8) !void {
        var oxf = try xfmt.XdnaFile.openMmap(a, path);
        defer oxf.close();
        if (!std.mem.eql(u8, oxf.getStr("arch") orelse "", "qwen4_mtp_overlay")) return error.InvalidMtpOverlay;

        try copyXdnaF32(&oxf, "mtp.enorm", &self.enorm);
        try copyXdnaF32(&oxf, "mtp.hnorm", &self.hnorm);
        try copyXdnaF32(&oxf, "mtp.hc_attn_norm", &self.hc_attn_norm);
        try copyXdnaF32(&oxf, "mtp.hc_ffn_norm", &self.hc_ffn_norm);
        try copyXdnaF32(&oxf, "mtp.hc_head_norm", &self.hc_head_norm);
        try copyXdnaF32(&oxf, "mtp.q_norm", &self.q_norm);
        try copyXdnaF32(&oxf, "mtp.k_norm", &self.k_norm);
        try copyXdnaF32(&oxf, "mtp.router_w", self.router_w);

        const copyExact = struct {
            fn f(xf_p: *const xfmt.XdnaFile, name: []const u8, dst: []u8) !void {
                const tv = xf_p.findTensor(name) orelse return error.TensorNotFound;
                if (tv.data.len != dst.len) return error.ShapeMismatch;
                @memcpy(dst, tv.data);
            }
        }.f;
        try copyExact(&oxf, "mtp.eh.iron", self.eh_iron);
        try copyExact(&oxf, "mtp.qkv.iron", self.qkv_iron);
        try copyExact(&oxf, "mtp.out.iron", self.out_iron);
        try copyExact(&oxf, "mtp.shexp_dn.q8", self.shexp_down_q8);
        try copyExact(&oxf, "mtp.hc_attn_up.q8p", self.hc_attn_up_q8);
        try copyExact(&oxf, "mtp.hc_ffn_up.q8p", self.hc_ffn_up_q8);
        try copyExact(&oxf, "mtp.hc_head_dn.q8p", self.hc_head_down_q8);
        try copyExact(&oxf, "mtp.hc_head_up.q8p", self.hc_head_up_q8);

        // Splice 256-row input_mix_weight_down into 260-row Planar Q8_BF16 buffer, preserving rows 256..260 (block_inject)!
        const spliceDn256 = struct {
            fn f(xf_p: *const xfmt.XdnaFile, name: []const u8, dst: []u8) !void {
                const tv = xf_p.findTensor(name) orelse return error.TensorNotFound;
                const w256: usize = HC_LR * HC_DIM;
                const sc256: usize = HC_LR * (HC_DIM / 32) * 2;
                const sc_off: usize = (HC_LR + HC) * HC_DIM;
                if (tv.data.len != w256 + sc256 or dst.len < sc_off + sc256) return error.ShapeMismatch;
                @memcpy(dst[0..w256], tv.data[0..w256]);
                @memcpy(dst[sc_off .. sc_off + sc256], tv.data[w256 .. w256 + sc256]);
            }
        }.f;
        try spliceDn256(&oxf, "mtp.hc_attn_dn256.q8p", self.hc_attn_down_q8);
        try spliceDn256(&oxf, "mtp.hc_ffn_dn256.q8p", self.hc_ffn_down_q8);

        if (self.eh_lo_iron.len > 0) a.free(self.eh_lo_iron);
        self.eh_lo_iron = try dupXdnaBytes(a, &oxf, "mtp.eh_lo.iron");
        if (self.qkv_lo_iron.len > 0) a.free(self.qkv_lo_iron);
        self.qkv_lo_iron = try dupXdnaBytes(a, &oxf, "mtp.qkv_lo.iron");
        if (self.out_lo_iron.len > 0) a.free(self.out_lo_iron);
        self.out_lo_iron = try dupXdnaBytes(a, &oxf, "mtp.out_lo.iron");
        if (self.shexp_gu_q8p.len > 0) a.free(self.shexp_gu_q8p);
        self.shexp_gu_q8p = try dupXdnaBytes(a, &oxf, "mtp.shexp_gu.q8p");

        if (oxf.findTensor("mtp.spec_cost.cal_g") != null) {
            try copyXdnaF32(&oxf, "mtp.spec_cost.cal_g", &self.cal_g);
            try copyXdnaF32(&oxf, "mtp.spec_cost.abar_g", &self.abar_g);
            try copyXdnaF32(&oxf, "mtp.spec_cost.cal_s", &self.cal_s);
            try copyXdnaF32(&oxf, "mtp.spec_cost.abar_s", &self.abar_s);
            try copyXdnaF32(&oxf, "mtp.spec_cost.t", &self.cost_t);
            self.has_spec_cost = true;
        }
        self.overlay_loaded = true;
    }

    /// Run `blk.40` MTP forward for 1 token at KV position `pos`:
    /// updates `h_io` in-place to the new `blk.40` residual (`t_h_nextn`) and optionally outputs `head_cur`!
    /// When `kv_only == true`, only updates `self.kk[pos]` and `self.kv[pos]` (10x faster lossless catchup/warmup!).
    fn stepOne(
        self: *MtpBlock,
        emb_src: *const EmbedSource,
        pool: *q4.ThreadPool,
        tok_id: u32,
        pos: usize,
        kv_base: usize,
        h_in: *const [HC_DIM]f32,
        h_out: *[HC_DIM]f32,
        head_cur_out: ?*[HIDDEN]f32,
        kv_only: bool,
        rope_theta: f32,
        n_rot: usize,
        eps: f32,
    ) !void {
        const kk_s: []f16 = if (self.kv_mode == .f16) self.kk[kv_base * 512 ..] else &.{};
        const kv_s: []f16 = if (self.kv_mode == .f16) self.kv[kv_base * 512 ..] else &.{};
        const kk_q8_s: []i8 = if (self.kv_mode == .q8) self.kk_q8[kv_base * 512 ..] else &.{};
        const kk_sc_s: []f16 = if (self.kv_mode == .q8) self.kk_sc[kv_base * 16 ..] else &.{};
        const kv_q8_s: []i8 = if (self.kv_mode == .q8) self.kv_q8[kv_base * 512 ..] else &.{};
        const kv_sc_s: []f16 = if (self.kv_mode == .q8) self.kv_sc[kv_base * 16 ..] else &.{};
        var emb: [HIDDEN]f32 = undefined;
        try emb_src.readRow(tok_id, &emb);
        var e_norm: [HIDDEN]f32 = undefined;
        q4.rmsNorm(&e_norm, &emb, &self.enorm, eps);

        // 1. [e_norm(2048); h_norm[c](2048)] -> eh_proj(2048x4096) batched across ALL 4 HC streams via Zen 5 VNNI!
        var eh_qe: [HC][2048]i8 = undefined;
        var eh_qo: [HC][2048]i8 = undefined;
        var eh_dx: [HC][4096 / 32]f32 = undefined;
        var eh_b8: [HC][4096 / 32]f32 = undefined;
        var eh_qrefs: [HC]q4.QuantXIronRef = undefined;
        var eh_in: [4096]f32 = undefined;
        @memcpy(eh_in[0..HIDDEN], &e_norm);
        for (0..HC) |c| {
            q4.rmsNorm(eh_in[HIDDEN..4096], h_in[c * HIDDEN .. (c + 1) * HIDDEN], self.hnorm[c * HIDDEN .. (c + 1) * HIDDEN], eps);
            eh_qrefs[c] = q4.quantizeXIron(&eh_in, &eh_qe[c], &eh_qo[c], &eh_dx[c], &eh_b8[c]);
        }
        var res_hc: [MAX_B][HC_DIM]f32 = undefined;
        {
            const EhCtx = struct {
                iron_b: []const u8,
                lo_b: []const u8,
                qxs: [HC]q4.QuantXIronRef,
                out_hc: *[HC_DIM]f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tb = iron.tileBytes(4, 4096);
                    const has_lo = c.lo_b.len > 0;
                    for (t0..t1) |t| {
                        var to: [HC][4]f32 = undefined;
                        q4.ironTileMatvecVnni(HC, c.iron_b[t * tb .. (t + 1) * tb], c.qxs, 4, 4096, &to);
                        if (has_lo) {
                            var tl: [HC][4]f32 = undefined;
                            q4.ironTileMatvecVnni(HC, c.lo_b[t * tb .. (t + 1) * tb], c.qxs, 4, 4096, &tl);
                            inline for (0..HC) |s| inline for (0..4) |r| {
                                to[s][r] += tl[s][r];
                            };
                        }
                        inline for (0..HC) |s| @memcpy(c.out_hc[s * HIDDEN + t * 4 .. s * HIDDEN + (t + 1) * 4], &to[s]);
                    }
                }
            };
            const ectx = EhCtx{ .iron_b = self.eh_iron, .lo_b = self.eh_lo_iron, .qxs = eh_qrefs, .out_hc = &res_hc[0] };
            pool.parallelFor(HIDDEN / 4, EhCtx.run, @ptrCast(&ectx));
        }

        // 2. Full Attention (`blk.40`, 9216x2048 QKV + 16Q/2KV GQA + 2048x4096 Out)
        var cur: [MAX_B][HIDDEN]f32 = undefined;
        var inj: [MAX_B][HC]f32 = undefined;
        hcMixQ8Batch(1, pool, &res_hc, &self.hc_attn_norm, self.hc_attn_down_q8, self.hc_attn_up_q8, eps, &cur, if (kv_only) null else &inj);

        var cur_qe: [HIDDEN / 2]i8 = undefined;
        var cur_qo: [HIDDEN / 2]i8 = undefined;
        var cur_dx: [HIDDEN / 32]f32 = undefined;
        var cur_b8: [HIDDEN / 32]f32 = undefined;
        const cur_qref = q4.quantizeXIron(&cur[0], &cur_qe, &cur_qo, &cur_dx, &cur_b8);

        if (kv_only) {
            var kv_vec: [1024]f32 = undefined;
            const KvOnlyCtx = struct {
                iron_b: []const u8,
                lo_b: []const u8,
                qx: q4.QuantXIronRef,
                out_p: *[1024]f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tb = iron.tileBytes(8, 2048);
                    const base_tile = 8192 / 8;
                    const has_lo = c.lo_b.len > 0;
                    for (t0..t1) |t| {
                        var to: [1][8]f32 = undefined;
                        q4.ironTileMatvecVnni(1, c.iron_b[(base_tile + t) * tb .. (base_tile + t + 1) * tb], .{c.qx}, 8, 2048, &to);
                        if (has_lo) {
                            var tl: [1][8]f32 = undefined;
                            q4.ironTileMatvecVnni(1, c.lo_b[(base_tile + t) * tb .. (base_tile + t + 1) * tb], .{c.qx}, 8, 2048, &tl);
                            inline for (0..8) |r| to[0][r] += tl[0][r];
                        }
                        @memcpy(c.out_p[t * 8 .. (t + 1) * 8], &to[0]);
                    }
                }
            };
            const kctx = KvOnlyCtx{ .iron_b = self.qkv_iron, .lo_b = self.qkv_lo_iron, .qx = cur_qref, .out_p = &kv_vec };
            pool.parallelFor(1024 / 8, KvOnlyCtx.run, @ptrCast(&kctx));
            const k_vec = kv_vec[0..512];
            const v_vec = kv_vec[512..1024];
            for (0..2) |h| q4.rmsNorm(k_vec[h * 256 .. (h + 1) * 256], k_vec[h * 256 .. (h + 1) * 256], &self.k_norm, eps);
            applyPartialRope(k_vec, 2, 256, n_rot, pos, rope_theta);
            if (self.kv_mode == .q8) {
                kv_cache.quantizeF32ToQ8Block32(kk_q8_s[pos * 512 ..][0..512], kk_sc_s[pos * 16 ..][0..16], k_vec);
                kv_cache.quantizeF32ToQ8Block32(kv_q8_s[pos * 512 ..][0..512], kv_sc_s[pos * 16 ..][0..16], v_vec);
            } else {
                q4.storeF32ToF16(kk_s[pos * 512 .. (pos + 1) * 512], k_vec);
                q4.storeF32ToF16(kv_s[pos * 512 .. (pos + 1) * 512], v_vec);
            }
            return;
        }

        var fqkv: [9216]f32 = undefined;
        {
            const QkvCtx = struct {
                iron_b: []const u8,
                lo_b: []const u8,
                qx: q4.QuantXIronRef,
                out_p: *[9216]f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tb = iron.tileBytes(8, 2048);
                    const has_lo = c.lo_b.len > 0;
                    for (t0..t1) |t| {
                        var to: [1][8]f32 = undefined;
                        q4.ironTileMatvecVnni(1, c.iron_b[t * tb .. (t + 1) * tb], .{c.qx}, 8, 2048, &to);
                        if (has_lo) {
                            var tl: [1][8]f32 = undefined;
                            q4.ironTileMatvecVnni(1, c.lo_b[t * tb .. (t + 1) * tb], .{c.qx}, 8, 2048, &tl);
                            inline for (0..8) |r| to[0][r] += tl[0][r];
                        }
                        @memcpy(c.out_p[t * 8 .. (t + 1) * 8], &to[0]);
                    }
                }
            };
            const qctx = QkvCtx{ .iron_b = self.qkv_iron, .lo_b = self.qkv_lo_iron, .qx = cur_qref, .out_p = &fqkv };
            pool.parallelFor(9216 / 8, QkvCtx.run, @ptrCast(&qctx));
        }

        var q_buf: [4096]f32 = undefined;
        var g_buf: [4096]f32 = undefined;
        for (0..16) |h| {
            @memcpy(q_buf[h * 256 .. (h + 1) * 256], fqkv[h * 512 .. h * 512 + 256]);
            @memcpy(g_buf[h * 256 .. (h + 1) * 256], fqkv[h * 512 + 256 .. (h + 1) * 512]);
            q4.rmsNorm(q_buf[h * 256 .. (h + 1) * 256], q_buf[h * 256 .. (h + 1) * 256], &self.q_norm, eps);
        }
        const k_vec = fqkv[8192..8704];
        const v_vec = fqkv[8704..9216];
        for (0..2) |h| q4.rmsNorm(k_vec[h * 256 .. (h + 1) * 256], k_vec[h * 256 .. (h + 1) * 256], &self.k_norm, eps);
        applyPartialRope(&q_buf, 16, 256, n_rot, pos, rope_theta);
        applyPartialRope(k_vec, 2, 256, n_rot, pos, rope_theta);
        if (self.kv_mode == .q8) {
            kv_cache.quantizeF32ToQ8Block32(kk_q8_s[pos * 512 ..][0..512], kk_sc_s[pos * 16 ..][0..16], k_vec);
            kv_cache.quantizeF32ToQ8Block32(kv_q8_s[pos * 512 ..][0..512], kv_sc_s[pos * 16 ..][0..16], v_vec);
        } else {
            q4.storeF32ToF16(kk_s[pos * 512 .. (pos + 1) * 512], k_vec);
            q4.storeF32ToF16(kv_s[pos * 512 .. (pos + 1) * 512], v_vec);
        }

        // 16-head parallel Windowed-MTP Flash-Attention (`MTP_WIN = 2048` -> <0.4 ms even at 256K ctx!)
        var mo4k: [4096]f32 = undefined;
        const seq_len = pos + 1;
        const MTP_WIN: usize = 2048;
        const t_start: usize = if (seq_len > MTP_WIN) seq_len - MTP_WIN else 0;
        const inv_s: f32 = 1.0 / @sqrt(@as(f32, 256.0));
        {
            const MtpAttnCtx = struct {
                q_all: *const [4096]f32,
                g_all: *const [4096]f32,
                kv_mode: kv_cache.KvQuantMode,
                kk_l: []const f16,
                kv_l: []const f16,
                kk_q8: []const i8,
                kk_sc: []const f16,
                kv_q8: []const i8,
                kv_sc: []const f16,
                mo: *[4096]f32,
                t0: usize,
                t1: usize,
                invs: f32,
                fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (h0..h1) |h| {
                        const kvh = h >> 3;
                        const qh = c.q_all[h * 256 .. (h + 1) * 256];
                        const oh = c.mo[h * 256 .. (h + 1) * 256];
                        @memset(oh, 0.0);
                        var m_run: f32 = -std.math.inf(f32);
                        var l_run: f32 = 0.0;
                        var tb = c.t0;
                        while (tb < c.t1) : (tb += 16) {
                            const tend = @min(tb + 16, c.t1);
                            const blen = tend - tb;
                            var bs: [16]f32 = undefined;
                            var bmax: f32 = -std.math.inf(f32);
                            for (0..blen) |j| {
                                const ti = tb + j;
                                const dot_v: f32 = if (c.kv_mode == .q8)
                                    kv_cache.dotF32Q8_32(qh, c.kk_q8[ti * 512 + kvh * 256 ..][0..256], c.kk_sc[ti * 16 + kvh * 8 ..][0..8])
                                else
                                    q4.dotF32F16(qh, c.kk_l[ti * 512 + kvh * 256 .. ti * 512 + (kvh + 1) * 256]);
                                const s = dot_v * c.invs;
                                bs[j] = s;
                                if (s > bmax) bmax = s;
                            }
                            const new_m = @max(m_run, bmax);
                            if (l_run > 0.0 and new_m > m_run) {
                                const alpha: f32 = @exp(m_run - new_m);
                                const av: V16 = @splat(alpha);
                                l_run *= alpha;
                                var i: usize = 0;
                                while (i < 256) : (i += 16) oh[i..][0..16].* = @as(V16, oh[i..][0..16].*) * av;
                            }
                            m_run = new_m;
                            for (0..blen) |j| {
                                const p: f32 = @exp(bs[j] - m_run);
                                l_run += p;
                                const ti = tb + j;
                                if (c.kv_mode == .q8) {
                                    kv_cache.axpyQ8_32Batch(1, .{p}, c.kv_q8[ti * 512 + kvh * 256 ..][0..256], c.kv_sc[ti * 16 + kvh * 8 ..][0..8], .{oh});
                                } else {
                                    q4.axpyF16Batch(1, .{oh}, .{p}, c.kv_l[ti * 512 + kvh * 256 .. ti * 512 + (kvh + 1) * 256]);
                                }
                            }
                        }
                        const inv_l: V16 = @splat(1.0 / l_run);
                        const gh = c.g_all[h * 256 .. (h + 1) * 256];
                        var gi: usize = 0;
                        while (gi < 256) : (gi += 16) {
                            oh[gi..][0..16].* = @as(V16, oh[gi..][0..16].*) * inv_l * q4.fastSigmoidV16(gh[gi..][0..16].*);
                        }
                    }
                }
            };
            const mactx = MtpAttnCtx{
                .q_all = &q_buf, .g_all = &g_buf,
                .kv_mode = self.kv_mode,
                .kk_l = kk_s, .kv_l = kv_s,
                .kk_q8 = kk_q8_s, .kk_sc = kk_sc_s,
                .kv_q8 = kv_q8_s, .kv_sc = kv_sc_s,
                .mo = &mo4k, .t0 = t_start, .t1 = seq_len, .invs = inv_s,
            };
            pool.parallelForStep(16, 1, MtpAttnCtx.run, @ptrCast(&mactx));
        }

        var bout: [MAX_B][HIDDEN]f32 = undefined;
        {
            var qe4: [2048]i8 = undefined;
            var qo4: [2048]i8 = undefined;
            var dx4: [4096 / 32]f32 = undefined;
            var b84: [4096 / 32]f32 = undefined;
            const qref4 = q4.quantizeXIron(&mo4k, &qe4, &qo4, &dx4, &b84);
            const OutCtx = struct {
                iron_b: []const u8,
                lo_b: []const u8,
                qx: q4.QuantXIronRef,
                out_p: *[HIDDEN]f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tb = iron.tileBytes(4, 4096);
                    const has_lo = c.lo_b.len > 0;
                    for (t0..t1) |t| {
                        var to: [1][4]f32 = undefined;
                        q4.ironTileMatvecVnni(1, c.iron_b[t * tb .. (t + 1) * tb], .{c.qx}, 4, 4096, &to);
                        if (has_lo) {
                            var tl: [1][4]f32 = undefined;
                            q4.ironTileMatvecVnni(1, c.lo_b[t * tb .. (t + 1) * tb], .{c.qx}, 4, 4096, &tl);
                            inline for (0..4) |r| to[0][r] += tl[0][r];
                        }
                        @memcpy(c.out_p[t * 4 .. (t + 1) * 4], &to[0]);
                    }
                }
            };
            const octx = OutCtx{ .iron_b = self.out_iron, .lo_b = self.out_lo_iron, .qx = qref4, .out_p = &bout[0] };
            pool.parallelFor(HIDDEN / 4, OutCtx.run, @ptrCast(&octx));
        }
        hcCombineBatch(1, &res_hc, &bout, &inj);

        // 3. MoE (`blk.40` 256 experts top-8 + shared, or `dense_only` shared-expert-only!)
        hcMixQ8Batch(1, pool, &res_hc, &self.hc_ffn_norm, self.hc_ffn_down_q8, self.hc_ffn_up_q8, eps, &cur, &inj);

        const use_q8_sh = (self.shexp_gu_q8p.len > 0);
        const do_routed = !self.dense_only;

        var top_idx: [TOP_K]u16 = undefined;
        var top_w: [TOP_K]f32 = undefined;
        if (do_routed) {
            var logits256: [N_EXP]f32 = undefined;
            const RCtx = struct {
                x: *const [HIDDEN]f32,
                rw: []const f32,
                out: *[N_EXP]f32,
                fn run(e0: usize, e1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (e0..e1) |e| c.out[e] = q4.dotF32(c.x, c.rw[e * HIDDEN .. (e + 1) * HIDDEN]);
                }
            };
            const rctx = RCtx{ .x = &cur[0], .rw = self.router_w, .out = &logits256 };
            pool.parallelFor(N_EXP, RCtx.run, @ptrCast(&rctx));
            selectTopK(&logits256, &top_idx, &top_w);
        }

        var mgu: [9216]f32 = undefined;
        var smid: [EXP_FF]f32 = undefined;
        if (use_q8_sh) {
            var sh_q: [HIDDEN]i8 = undefined;
            var sh_dx: [HIDDEN / 32]f32 = undefined;
            var sh_b128: [HIDDEN / 32]f32 = undefined;
            const sh_qref = q4.quantizeXQ8(&cur[0], &sh_q, &sh_dx, &sh_b128);
            var sh_gu: [2 * EXP_FF]f32 = undefined;
            for (0..(2 * EXP_FF) / 4) |qi| {
                const i = qi * 4;
                const s4 = q4.dotQ8Planar4xB(1, HIDDEN, self.shexp_gu_q8p, 2 * EXP_FF, i, .{sh_qref});
                inline for (0..4) |j| sh_gu[i + j] = s4[j][0];
            }
            q4.swiglu(&smid, sh_gu[0..EXP_FF], sh_gu[EXP_FF .. 2 * EXP_FF]);
        }

        var md8: [TOP_K * HIDDEN]f32 = undefined;
        if (do_routed) {
            const n_gu_e: usize = if (use_q8_sh) TOP_K else TOP_K + 1;
            var eids: [TOP_K + 1]usize = undefined;
            for (0..TOP_K) |k| eids[k] = top_idx[k];
            eids[TOP_K] = N_EXP;
            {
                var qe: [HIDDEN / 2]i8 = undefined;
                var qo: [HIDDEN / 2]i8 = undefined;
                var dx: [HIDDEN / 32]f32 = undefined;
                var b8: [HIDDEN / 32]f32 = undefined;
                const qref = q4.quantizeXIron(&cur[0], &qe, &qo, &dx, &b8);
                const GuCtx = struct {
                    iron_b: []const u8,
                    eids: [TOP_K + 1]usize,
                    qx: q4.QuantXIronRef,
                    out_all: *[9216]f32,
                    fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        const tb = iron.tileBytes(8, HIDDEN);
                        for (t0..t1) |gt| {
                            const k = gt / 128;
                            const lt = gt % 128;
                            const base = c.eids[k] * (2 * EXP_SLAB_BYTES) + lt * tb;
                            var to: [1][8]f32 = undefined;
                            q4.ironTileMatvecVnni(1, c.iron_b[base .. base + tb], .{c.qx}, 8, HIDDEN, &to);
                            @memcpy(c.out_all[k * 1024 + lt * 8 .. k * 1024 + (lt + 1) * 8], &to[0]);
                        }
                    }
                };
                const gctx = GuCtx{ .iron_b = self.exp_gu_iron, .eids = eids, .qx = qref, .out_all = &mgu };
                pool.parallelFor(n_gu_e * 128, GuCtx.run, @ptrCast(&gctx));
            }

            var mm8: [TOP_K * EXP_FF]f32 = undefined;
            for (0..TOP_K) |k| q4.swiglu(mm8[k * EXP_FF .. (k + 1) * EXP_FF], mgu[k * 1024 .. k * 1024 + EXP_FF], mgu[k * 1024 + EXP_FF .. (k + 1) * 1024]);
            if (!use_q8_sh) q4.swiglu(&smid, mgu[TOP_K * 1024 .. TOP_K * 1024 + EXP_FF], mgu[TOP_K * 1024 + EXP_FF .. (TOP_K + 1) * 1024]);

            {
                var qe_dn: [TOP_K][EXP_FF / 2]i8 = undefined;
                var qo_dn: [TOP_K][EXP_FF / 2]i8 = undefined;
                var dx_dn: [TOP_K][EXP_FF / 32]f32 = undefined;
                var b8_dn: [TOP_K][EXP_FF / 32]f32 = undefined;
                var qrefs_dn: [TOP_K]q4.QuantXIronRef = undefined;
                for (0..TOP_K) |k| qrefs_dn[k] = q4.quantizeXIron(mm8[k * EXP_FF .. (k + 1) * EXP_FF], &qe_dn[k], &qo_dn[k], &dx_dn[k], &b8_dn[k]);
                const DnCtx = struct {
                    iron_b: []const u8,
                    tidx: [TOP_K]u16,
                    qxs: *const [TOP_K]q4.QuantXIronRef,
                    out_all: *[TOP_K * HIDDEN]f32,
                    fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        const tb = iron.tileBytes(32, EXP_FF);
                        for (t0..t1) |gt| {
                            const k = gt / 64;
                            const lt = gt % 64;
                            const base = @as(usize, c.tidx[k]) * EXP_SLAB_BYTES + lt * tb;
                            var to: [1][32]f32 = undefined;
                            q4.ironTileMatvecVnni(1, c.iron_b[base .. base + tb], .{c.qxs[k]}, 32, EXP_FF, &to);
                            @memcpy(c.out_all[k * HIDDEN + lt * 32 .. k * HIDDEN + (lt + 1) * 32], &to[0]);
                        }
                    }
                };
                const dctx = DnCtx{ .iron_b = self.exp_dn_iron, .tidx = top_idx, .qxs = &qrefs_dn, .out_all = &md8 };
                pool.parallelFor(TOP_K * 64, DnCtx.run, @ptrCast(&dctx));
            }
        }

        const sh_gate = sigmoid(q4.dotF32(&self.shexp_gate_inp, &cur[0]));
        const sh_rb = (EXP_FF / 32) * 34;
        {
            const ShCtx = struct {
                bout_p: *[HIDDEN]f32,
                sh_q8: []const u8,
                smid_p: *const [EXP_FF]f32,
                sh_g: f32,
                rb: usize,
                fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    var i = r0;
                    while (i + 4 <= r1) : (i += 4) {
                        const s4 = q4.dotQ8F32x4(
                            c.sh_q8[i * c.rb .. (i + 1) * c.rb],
                            c.sh_q8[(i + 1) * c.rb .. (i + 2) * c.rb],
                            c.sh_q8[(i + 2) * c.rb .. (i + 3) * c.rb],
                            c.sh_q8[(i + 3) * c.rb .. (i + 4) * c.rb],
                            c.smid_p,
                        );
                        inline for (0..4) |j| c.bout_p[i + j] = c.sh_g * s4[j];
                    }
                    while (i < r1) : (i += 1) c.bout_p[i] = c.sh_g * q4.dotQ8F32(c.sh_q8[i * c.rb .. (i + 1) * c.rb], c.smid_p);
                }
            };
            const sctx = ShCtx{ .bout_p = &bout[0], .sh_q8 = self.shexp_down_q8, .smid_p = &smid, .sh_g = sh_gate, .rb = sh_rb };
            pool.parallelFor(HIDDEN, ShCtx.run, @ptrCast(&sctx));
        }
        if (do_routed) {
            var i: usize = 0;
            while (i < HIDDEN) : (i += 16) {
                var sum: V16 = bout[0][i..][0..16].*;
                inline for (0..TOP_K) |k| {
                    sum = @mulAdd(V16, @as(V16, @splat(top_w[k])), md8[k * HIDDEN + i ..][0..16].*, sum);
                }
                bout[0][i..][0..16].* = sum;
            }
        }
        hcCombineBatch(1, &res_hc, &bout, &inj);
        @memcpy(h_out, &res_hc[0]);

        if (head_cur_out) |hco| {
            var h_cur_arr: [MAX_B][HIDDEN]f32 = undefined;
            hcMixQ8Batch(1, pool, &res_hc, &self.hc_head_norm, self.hc_head_down_q8, self.hc_head_up_q8, eps, &h_cur_arr, null);
            @memcpy(hco, &h_cur_arr[0]);
        }
    }

    /// Batched `P = 1..2` Multi-Slot `blk.40` MTP drafter: reads `eh_iron`, `qkv_iron`, `out_iron`,
    /// `shexp_down_q8`, and deduplicated `exp_gu`/`exp_dn` ONCE across `P` concurrent requests!
    fn stepMultiSlot(
        self: *MtpBlock,
        comptime P: usize,
        emb_src: *const EmbedSource,
        pool: *q4.ThreadPool,
        tok_ids: [P]u32,
        poss: [P]usize,
        kv_bases: [P]usize,
        h_ins: [P]*const [HC_DIM]f32,
        head_cur_out: *[MAX_B][HIDDEN]f32,
        rope_theta: f32,
        n_rot: usize,
        eps: f32,
    ) !void {
        var eh_qe: [P][HC][2048]i8 = undefined;
        var eh_qo: [P][HC][2048]i8 = undefined;
        var eh_dx: [P][HC][4096 / 32]f32 = undefined;
        var eh_b8: [P][HC][4096 / 32]f32 = undefined;
        var eh_qrefs: [P][HC]q4.QuantXIronRef = undefined;
        inline for (0..P) |p| {
            var emb: [HIDDEN]f32 = undefined;
            try emb_src.readRow(tok_ids[p], &emb);
            var eh_in: [4096]f32 = undefined;
            q4.rmsNorm(eh_in[0..HIDDEN], &emb, &self.enorm, eps);
            for (0..HC) |c| {
                q4.rmsNorm(eh_in[HIDDEN..4096], h_ins[p][c * HIDDEN .. (c + 1) * HIDDEN], self.hnorm[c * HIDDEN .. (c + 1) * HIDDEN], eps);
                eh_qrefs[p][c] = q4.quantizeXIron(&eh_in, &eh_qe[p][c], &eh_qo[p][c], &eh_dx[p][c], &eh_b8[p][c]);
            }
        }

        var res_hc: [MAX_B][HC_DIM]f32 = undefined;
        {
            const EhMultiCtx = struct {
                iron_b: []const u8,
                lo_b: []const u8,
                qxs: *const [P][HC]q4.QuantXIronRef,
                out_hc: *[MAX_B][HC_DIM]f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tb = iron.tileBytes(4, 4096);
                    const has_lo = c.lo_b.len > 0;
                    for (t0..t1) |t| {
                        const tile = c.iron_b[t * tb .. (t + 1) * tb];
                        inline for (0..P) |p| {
                            var to: [HC][4]f32 = undefined;
                            q4.ironTileMatvecVnni(HC, tile, c.qxs[p], 4, 4096, &to);
                            if (has_lo) {
                                var tl: [HC][4]f32 = undefined;
                                q4.ironTileMatvecVnni(HC, c.lo_b[t * tb .. (t + 1) * tb], c.qxs[p], 4, 4096, &tl);
                                inline for (0..HC) |s| inline for (0..4) |r| {
                                    to[s][r] += tl[s][r];
                                };
                            }
                            inline for (0..HC) |s| @memcpy(c.out_hc[p][s * HIDDEN + t * 4 .. s * HIDDEN + (t + 1) * 4], &to[s]);
                        }
                    }
                }
            };
            const ectx = EhMultiCtx{ .iron_b = self.eh_iron, .lo_b = self.eh_lo_iron, .qxs = &eh_qrefs, .out_hc = &res_hc };
            pool.parallelFor(HIDDEN / 4, EhMultiCtx.run, @ptrCast(&ectx));
        }

        var cur: [MAX_B][HIDDEN]f32 = undefined;
        var inj: [MAX_B][HC]f32 = undefined;
        hcMixQ8Batch(P, pool, &res_hc, &self.hc_attn_norm, self.hc_attn_down_q8, self.hc_attn_up_q8, eps, &cur, &inj);

        var fqkv: [P][9216]f32 = undefined;
        {
            var cur_qe: [P][HIDDEN / 2]i8 = undefined;
            var cur_qo: [P][HIDDEN / 2]i8 = undefined;
            var cur_dx: [P][HIDDEN / 32]f32 = undefined;
            var cur_b8: [P][HIDDEN / 32]f32 = undefined;
            var cur_qrefs: [P]q4.QuantXIronRef = undefined;
            inline for (0..P) |p| cur_qrefs[p] = q4.quantizeXIron(&cur[p], &cur_qe[p], &cur_qo[p], &cur_dx[p], &cur_b8[p]);
            const QkvMultiCtx = struct {
                iron_b: []const u8,
                lo_b: []const u8,
                qxs: [P]q4.QuantXIronRef,
                out_p: *[P][9216]f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tb = iron.tileBytes(8, 2048);
                    const has_lo = c.lo_b.len > 0;
                    for (t0..t1) |t| {
                        var to: [P][8]f32 = undefined;
                        q4.ironTileMatvecVnni(P, c.iron_b[t * tb .. (t + 1) * tb], c.qxs, 8, 2048, &to);
                        if (has_lo) {
                            var tl: [P][8]f32 = undefined;
                            q4.ironTileMatvecVnni(P, c.lo_b[t * tb .. (t + 1) * tb], c.qxs, 8, 2048, &tl);
                            inline for (0..P) |p| inline for (0..8) |r| {
                                to[p][r] += tl[p][r];
                            };
                        }
                        inline for (0..P) |p| @memcpy(c.out_p[p][t * 8 .. (t + 1) * 8], &to[p]);
                    }
                }
            };
            const qctx = QkvMultiCtx{ .iron_b = self.qkv_iron, .lo_b = self.qkv_lo_iron, .qxs = cur_qrefs, .out_p = &fqkv };
            pool.parallelFor(9216 / 8, QkvMultiCtx.run, @ptrCast(&qctx));
        }

        var q_buf: [P][4096]f32 = undefined;
        var g_buf: [P][4096]f32 = undefined;
        var kk_slices: [P][]const f16 = @splat(&.{});
        var kv_slices: [P][]const f16 = @splat(&.{});
        var kk_q8_slices: [P][]const i8 = @splat(&.{});
        var kk_sc_slices: [P][]const f16 = @splat(&.{});
        var kv_q8_slices: [P][]const i8 = @splat(&.{});
        var kv_sc_slices: [P][]const f16 = @splat(&.{});
        var t_starts: [P]usize = undefined;
        var seq_lens: [P]usize = undefined;
        const MTP_WIN: usize = 2048;
        inline for (0..P) |p| {
            const pos = poss[p];
            const kb = kv_bases[p];
            for (0..16) |h| {
                @memcpy(q_buf[p][h * 256 .. (h + 1) * 256], fqkv[p][h * 512 .. h * 512 + 256]);
                @memcpy(g_buf[p][h * 256 .. (h + 1) * 256], fqkv[p][h * 512 + 256 .. (h + 1) * 512]);
                q4.rmsNorm(q_buf[p][h * 256 .. (h + 1) * 256], q_buf[p][h * 256 .. (h + 1) * 256], &self.q_norm, eps);
            }
            const k_vec = fqkv[p][8192..8704];
            const v_vec = fqkv[p][8704..9216];
            for (0..2) |h| q4.rmsNorm(k_vec[h * 256 .. (h + 1) * 256], k_vec[h * 256 .. (h + 1) * 256], &self.k_norm, eps);
            applyPartialRope(&q_buf[p], 16, 256, n_rot, pos, rope_theta);
            applyPartialRope(k_vec, 2, 256, n_rot, pos, rope_theta);
            if (self.kv_mode == .q8) {
                const kk_q = self.kk_q8[kb * 512 ..];
                const kk_s = self.kk_sc[kb * 16 ..];
                const kv_q = self.kv_q8[kb * 512 ..];
                const kv_s = self.kv_sc[kb * 16 ..];
                kv_cache.quantizeF32ToQ8Block32(kk_q[pos * 512 ..][0..512], kk_s[pos * 16 ..][0..16], k_vec);
                kv_cache.quantizeF32ToQ8Block32(kv_q[pos * 512 ..][0..512], kv_s[pos * 16 ..][0..16], v_vec);
                kk_q8_slices[p] = kk_q;
                kk_sc_slices[p] = kk_s;
                kv_q8_slices[p] = kv_q;
                kv_sc_slices[p] = kv_s;
            } else {
                const kk_s = self.kk[kb * 512 ..];
                const kv_s = self.kv[kb * 512 ..];
                q4.storeF32ToF16(kk_s[pos * 512 .. (pos + 1) * 512], k_vec);
                q4.storeF32ToF16(kv_s[pos * 512 .. (pos + 1) * 512], v_vec);
                kk_slices[p] = kk_s;
                kv_slices[p] = kv_s;
            }
            const slen = pos + 1;
            seq_lens[p] = slen;
            t_starts[p] = if (slen > MTP_WIN) slen - MTP_WIN else 0;
        }

        var mo4k: [P][4096]f32 = undefined;
        const inv_s: f32 = 1.0 / @sqrt(@as(f32, 256.0));
        {
            const MtpMultiAttnCtx = struct {
                qs: *const [P][4096]f32,
                gs: *const [P][4096]f32,
                kv_mode: kv_cache.KvQuantMode,
                kks: [P][]const f16,
                kvs: [P][]const f16,
                kk_q8s: [P][]const i8,
                kk_scs: [P][]const f16,
                kv_q8s: [P][]const i8,
                kv_scs: [P][]const f16,
                mo: *[P][4096]f32,
                t0s: [P]usize,
                t1s: [P]usize,
                invs: f32,
                fn run(w0: usize, w1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (w0..w1) |wi| {
                        const p = wi >> 4;
                        const h = wi & 15;
                        const kvh = h >> 3;
                        const qh = c.qs[p][h * 256 .. (h + 1) * 256];
                        const oh = c.mo[p][h * 256 .. (h + 1) * 256];
                        @memset(oh, 0.0);
                        var m_run: f32 = -std.math.inf(f32);
                        var l_run: f32 = 0.0;
                        var tb = c.t0s[p];
                        const t1 = c.t1s[p];
                        while (tb < t1) : (tb += 16) {
                            const tend = @min(tb + 16, t1);
                            const blen = tend - tb;
                            var bs: [16]f32 = undefined;
                            var bmax: f32 = -std.math.inf(f32);
                            for (0..blen) |j| {
                                const ti = tb + j;
                                const dot_v: f32 = if (c.kv_mode == .q8)
                                    kv_cache.dotF32Q8_32(qh, c.kk_q8s[p][ti * 512 + kvh * 256 ..][0..256], c.kk_scs[p][ti * 16 + kvh * 8 ..][0..8])
                                else
                                    q4.dotF32F16(qh, c.kks[p][ti * 512 + kvh * 256 .. ti * 512 + (kvh + 1) * 256]);
                                const s = dot_v * c.invs;
                                bs[j] = s;
                                if (s > bmax) bmax = s;
                            }
                            const new_m = @max(m_run, bmax);
                            if (l_run > 0.0 and new_m > m_run) {
                                const alpha: f32 = @exp(m_run - new_m);
                                const av: V16 = @splat(alpha);
                                l_run *= alpha;
                                var i: usize = 0;
                                while (i < 256) : (i += 16) oh[i..][0..16].* = @as(V16, oh[i..][0..16].*) * av;
                            }
                            m_run = new_m;
                            for (0..blen) |j| {
                                const pv: f32 = @exp(bs[j] - m_run);
                                l_run += pv;
                                const ti = tb + j;
                                if (c.kv_mode == .q8) {
                                    kv_cache.axpyQ8_32Batch(1, .{pv}, c.kv_q8s[p][ti * 512 + kvh * 256 ..][0..256], c.kv_scs[p][ti * 16 + kvh * 8 ..][0..8], .{oh});
                                } else {
                                    q4.axpyF16Batch(1, .{oh}, .{pv}, c.kvs[p][ti * 512 + kvh * 256 .. ti * 512 + (kvh + 1) * 256]);
                                }
                            }
                        }
                        const inv_l: V16 = @splat(1.0 / l_run);
                        const gh = c.gs[p][h * 256 .. (h + 1) * 256];
                        var gi: usize = 0;
                        while (gi < 256) : (gi += 16) {
                            oh[gi..][0..16].* = @as(V16, oh[gi..][0..16].*) * inv_l * q4.fastSigmoidV16(gh[gi..][0..16].*);
                        }
                    }
                }
            };
            const mactx = MtpMultiAttnCtx{
                .qs = &q_buf, .gs = &g_buf,
                .kv_mode = self.kv_mode,
                .kks = kk_slices, .kvs = kv_slices,
                .kk_q8s = kk_q8_slices, .kk_scs = kk_sc_slices,
                .kv_q8s = kv_q8_slices, .kv_scs = kv_sc_slices,
                .mo = &mo4k, .t0s = t_starts, .t1s = seq_lens, .invs = inv_s,
            };
            pool.parallelForStep(P * 16, 1, MtpMultiAttnCtx.run, @ptrCast(&mactx));
        }

        var bout: [MAX_B][HIDDEN]f32 = undefined;
        {
            var qe4: [P][2048]i8 = undefined;
            var qo4: [P][2048]i8 = undefined;
            var dx4: [P][4096 / 32]f32 = undefined;
            var b84: [P][4096 / 32]f32 = undefined;
            var qrefs4: [P]q4.QuantXIronRef = undefined;
            inline for (0..P) |p| qrefs4[p] = q4.quantizeXIron(&mo4k[p], &qe4[p], &qo4[p], &dx4[p], &b84[p]);
            const OutMultiCtx = struct {
                iron_b: []const u8,
                lo_b: []const u8,
                qxs: [P]q4.QuantXIronRef,
                out_p: *[MAX_B][HIDDEN]f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tb = iron.tileBytes(4, 4096);
                    const has_lo = c.lo_b.len > 0;
                    for (t0..t1) |t| {
                        var to: [P][4]f32 = undefined;
                        q4.ironTileMatvecVnni(P, c.iron_b[t * tb .. (t + 1) * tb], c.qxs, 4, 4096, &to);
                        if (has_lo) {
                            var tl: [P][4]f32 = undefined;
                            q4.ironTileMatvecVnni(P, c.lo_b[t * tb .. (t + 1) * tb], c.qxs, 4, 4096, &tl);
                            inline for (0..P) |p| inline for (0..4) |r| {
                                to[p][r] += tl[p][r];
                            };
                        }
                        inline for (0..P) |p| @memcpy(c.out_p[p][t * 4 .. (t + 1) * 4], &to[p]);
                    }
                }
            };
            const octx = OutMultiCtx{ .iron_b = self.out_iron, .lo_b = self.out_lo_iron, .qxs = qrefs4, .out_p = &bout };
            pool.parallelFor(HIDDEN / 4, OutMultiCtx.run, @ptrCast(&octx));
        }
        hcCombineBatch(P, &res_hc, &bout, &inj);
        hcMixQ8Batch(P, pool, &res_hc, &self.hc_ffn_norm, self.hc_ffn_down_q8, self.hc_ffn_up_q8, eps, &cur, &inj);

        const use_q8_sh = (self.shexp_gu_q8p.len > 0);
        const do_routed = !self.dense_only;

        var top_idx: [P][TOP_K]u16 = undefined;
        var top_w: [P][TOP_K]f32 = undefined;
        var smid: [P][EXP_FF]f32 = undefined;
        var smid_slices: [P][]const f32 = undefined;
        var dn_out: [P][TOP_K][HIDDEN]f32 = undefined;

        if (use_q8_sh) {
            var sh_q: [P][HIDDEN]i8 = undefined;
            var sh_dx: [P][HIDDEN / 32]f32 = undefined;
            var sh_b128: [P][HIDDEN / 32]f32 = undefined;
            var sh_qrefs: [P]q4.QuantXQ8Ref = undefined;
            inline for (0..P) |p| sh_qrefs[p] = q4.quantizeXQ8(&cur[p], &sh_q[p], &sh_dx[p], &sh_b128[p]);
            var sh_gu: [P][2 * EXP_FF]f32 = undefined;
            for (0..(2 * EXP_FF) / 4) |qi| {
                const i = qi * 4;
                const s4 = q4.dotQ8Planar4xB(P, HIDDEN, self.shexp_gu_q8p, 2 * EXP_FF, i, sh_qrefs);
                inline for (0..4) |j| inline for (0..P) |p| {
                    sh_gu[p][i + j] = s4[j][p];
                };
            }
            inline for (0..P) |p| {
                q4.swiglu(&smid[p], sh_gu[p][0..EXP_FF], sh_gu[p][EXP_FF .. 2 * EXP_FF]);
                smid_slices[p] = &smid[p];
            }
        }

        if (do_routed) {
            {
                var logits_p: [P][N_EXP]f32 = undefined;
                const RMultiCtx = struct {
                    xs: *const [MAX_B][HIDDEN]f32,
                    rw: []const f32,
                    out: *[P][N_EXP]f32,
                    fn run(e0: usize, e1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        const wrow = c.rw;
                        for (e0..e1) |e| {
                            const er = wrow[e * HIDDEN .. (e + 1) * HIDDEN];
                            inline for (0..P) |p| c.out[p][e] = q4.dotF32(&c.xs[p], er);
                        }
                    }
                };
                const rctx = RMultiCtx{ .xs = &cur, .rw = self.router_w, .out = &logits_p };
                pool.parallelFor(N_EXP, RMultiCtx.run, @ptrCast(&rctx));
                inline for (0..P) |p| selectTopK(&logits_p[p], &top_idx[p], &top_w[p]);
            }

            // Deduplicated MoE across P streams!
            const UniqueMtpExp = struct {
                eid: usize,
                cnt: u8,
                toks: [MAX_B]u8,
                slots: [MAX_B]u8,
            };
            var ulist: [P * TOP_K + 1]UniqueMtpExp = undefined;
            var n_uniq: usize = 0;
            if (!use_q8_sh) {
                var sh_toks: [MAX_B]u8 = @splat(0);
                var sh_slots: [MAX_B]u8 = @splat(TOP_K);
                inline for (0..P) |p| {
                    sh_toks[p] = @intCast(p);
                    sh_slots[p] = TOP_K;
                }
                ulist[0] = .{ .eid = N_EXP, .cnt = P, .toks = sh_toks, .slots = sh_slots };
                n_uniq = 1;
            }
            const r_start: usize = n_uniq;
            for (0..P) |p| {
                for (0..TOP_K) |k| {
                    const e: usize = top_idx[p][k];
                    var found: ?usize = null;
                    for (r_start..n_uniq) |u| {
                        if (ulist[u].eid == e) {
                            found = u;
                            break;
                        }
                    }
                    if (found) |u| {
                        const ci = ulist[u].cnt;
                        ulist[u].toks[ci] = @intCast(p);
                        ulist[u].slots[ci] = @intCast(k);
                        ulist[u].cnt = ci + 1;
                    } else {
                        var nu = UniqueMtpExp{ .eid = e, .cnt = 1, .toks = @splat(0), .slots = @splat(0) };
                        nu.toks[0] = @intCast(p);
                        nu.slots[0] = @intCast(k);
                        ulist[n_uniq] = nu;
                        n_uniq += 1;
                    }
                }
            }

            var qe_gu: [P][HIDDEN / 2]i8 = undefined;
            var qo_gu: [P][HIDDEN / 2]i8 = undefined;
            var dx_gu: [P][HIDDEN / 32]f32 = undefined;
            var b8_gu: [P][HIDDEN / 32]f32 = undefined;
            var qrefs_gu: [P]q4.QuantXIronRef = undefined;
            inline for (0..P) |p| qrefs_gu[p] = q4.quantizeXIron(&cur[p], &qe_gu[p], &qo_gu[p], &dx_gu[p], &b8_gu[p]);

            var gu_out: [P][TOP_K + 1][1024]f32 = undefined;
            {
                const GuMultiCtx = struct {
                    iron_b: []const u8,
                    ul: []const UniqueMtpExp,
                    qxs: [P]q4.QuantXIronRef,
                    out_all: *[P][TOP_K + 1][1024]f32,
                    fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        const tb = iron.tileBytes(8, HIDDEN);
                        for (t0..t1) |gt| {
                            const ui = gt / 128;
                            const lt = gt % 128;
                            const u = c.ul[ui];
                            const base = u.eid * (2 * EXP_SLAB_BYTES) + lt * tb;
                            const tile = c.iron_b[base .. base + tb];
                            switch (u.cnt) {
                                1 => {
                                    const tk = u.toks[0];
                                    const sl = u.slots[0];
                                    var to: [1][8]f32 = undefined;
                                    q4.ironTileMatvecVnni(1, tile, .{c.qxs[tk]}, 8, HIDDEN, &to);
                                    @memcpy(c.out_all[tk][sl][lt * 8 .. (lt + 1) * 8], &to[0]);
                                },
                                2 => {
                                    const t0i = u.toks[0];
                                    const t1i = u.toks[1];
                                    var to: [2][8]f32 = undefined;
                                    q4.ironTileMatvecVnni(2, tile, .{ c.qxs[t0i], c.qxs[t1i] }, 8, HIDDEN, &to);
                                    @memcpy(c.out_all[t0i][u.slots[0]][lt * 8 .. (lt + 1) * 8], &to[0]);
                                    @memcpy(c.out_all[t1i][u.slots[1]][lt * 8 .. (lt + 1) * 8], &to[1]);
                                },
                                3 => {
                                    const t0i = u.toks[0];
                                    const t1i = u.toks[1];
                                    const t2i = u.toks[2];
                                    var to: [3][8]f32 = undefined;
                                    q4.ironTileMatvecVnni(3, tile, .{ c.qxs[t0i], c.qxs[t1i], c.qxs[t2i] }, 8, HIDDEN, &to);
                                    @memcpy(c.out_all[t0i][u.slots[0]][lt * 8 .. (lt + 1) * 8], &to[0]);
                                    @memcpy(c.out_all[t1i][u.slots[1]][lt * 8 .. (lt + 1) * 8], &to[1]);
                                    @memcpy(c.out_all[t2i][u.slots[2]][lt * 8 .. (lt + 1) * 8], &to[2]);
                                },
                                else => {
                                    const t0i = u.toks[0];
                                    const t1i = u.toks[1];
                                    const t2i = u.toks[2];
                                    const t3i = u.toks[3];
                                    var to: [4][8]f32 = undefined;
                                    q4.ironTileMatvecVnni(4, tile, .{ c.qxs[t0i], c.qxs[t1i], c.qxs[t2i], c.qxs[t3i] }, 8, HIDDEN, &to);
                                    @memcpy(c.out_all[t0i][u.slots[0]][lt * 8 .. (lt + 1) * 8], &to[0]);
                                    @memcpy(c.out_all[t1i][u.slots[1]][lt * 8 .. (lt + 1) * 8], &to[1]);
                                    @memcpy(c.out_all[t2i][u.slots[2]][lt * 8 .. (lt + 1) * 8], &to[2]);
                                    @memcpy(c.out_all[t3i][u.slots[3]][lt * 8 .. (lt + 1) * 8], &to[3]);
                                },
                            }
                        }
                    }
                };
                const gctx = GuMultiCtx{ .iron_b = self.exp_gu_iron, .ul = ulist[0..n_uniq], .qxs = qrefs_gu, .out_all = &gu_out };
                pool.parallelFor(n_uniq * 128, GuMultiCtx.run, @ptrCast(&gctx));
            }

            var mid_qe: [P][TOP_K][EXP_FF / 2]i8 = undefined;
            var mid_qo: [P][TOP_K][EXP_FF / 2]i8 = undefined;
            var mid_dx: [P][TOP_K][EXP_FF / 32]f32 = undefined;
            var mid_b8: [P][TOP_K][EXP_FF / 32]f32 = undefined;
            var mid_qrefs: [P][TOP_K]q4.QuantXIronRef = undefined;
            inline for (0..P) |p| {
                if (!use_q8_sh) {
                    q4.swiglu(&smid[p], gu_out[p][TOP_K][0..EXP_FF], gu_out[p][TOP_K][EXP_FF..1024]);
                    smid_slices[p] = &smid[p];
                }
                for (0..TOP_K) |k| {
                    var tmp: [EXP_FF]f32 = undefined;
                    q4.swiglu(&tmp, gu_out[p][k][0..EXP_FF], gu_out[p][k][EXP_FF..1024]);
                    mid_qrefs[p][k] = q4.quantizeXIron(&tmp, &mid_qe[p][k], &mid_qo[p][k], &mid_dx[p][k], &mid_b8[p][k]);
                }
            }

            if (n_uniq > r_start) {
                const DnMultiCtx = struct {
                    iron_b: []const u8,
                    ul: []const UniqueMtpExp,
                    qxs: *const [P][TOP_K]q4.QuantXIronRef,
                    out_all: *[P][TOP_K][HIDDEN]f32,
                    fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        const tb = iron.tileBytes(32, EXP_FF);
                        for (t0..t1) |gt| {
                            const ui = gt / 64;
                            const lt = gt % 64;
                            const u = c.ul[ui];
                            const base = u.eid * EXP_SLAB_BYTES + lt * tb;
                            const tile = c.iron_b[base .. base + tb];
                            switch (u.cnt) {
                                1 => {
                                    const tk = u.toks[0];
                                    const sl = u.slots[0];
                                    var to: [1][32]f32 = undefined;
                                    q4.ironTileMatvecVnni(1, tile, .{c.qxs[tk][sl]}, 32, EXP_FF, &to);
                                    @memcpy(c.out_all[tk][sl][lt * 32 .. (lt + 1) * 32], &to[0]);
                                },
                                2 => {
                                    const t0i = u.toks[0];
                                    const s0 = u.slots[0];
                                    const t1i = u.toks[1];
                                    const s1 = u.slots[1];
                                    var to: [2][32]f32 = undefined;
                                    q4.ironTileMatvecVnni(2, tile, .{ c.qxs[t0i][s0], c.qxs[t1i][s1] }, 32, EXP_FF, &to);
                                    @memcpy(c.out_all[t0i][s0][lt * 32 .. (lt + 1) * 32], &to[0]);
                                    @memcpy(c.out_all[t1i][s1][lt * 32 .. (lt + 1) * 32], &to[1]);
                                },
                                3 => {
                                    const t0i = u.toks[0];
                                    const s0 = u.slots[0];
                                    const t1i = u.toks[1];
                                    const s1 = u.slots[1];
                                    const t2i = u.toks[2];
                                    const s2 = u.slots[2];
                                    var to: [3][32]f32 = undefined;
                                    q4.ironTileMatvecVnni(3, tile, .{ c.qxs[t0i][s0], c.qxs[t1i][s1], c.qxs[t2i][s2] }, 32, EXP_FF, &to);
                                    @memcpy(c.out_all[t0i][s0][lt * 32 .. (lt + 1) * 32], &to[0]);
                                    @memcpy(c.out_all[t1i][s1][lt * 32 .. (lt + 1) * 32], &to[1]);
                                    @memcpy(c.out_all[t2i][s2][lt * 32 .. (lt + 1) * 32], &to[2]);
                                },
                                else => {
                                    const t0i = u.toks[0];
                                    const s0 = u.slots[0];
                                    const t1i = u.toks[1];
                                    const s1 = u.slots[1];
                                    const t2i = u.toks[2];
                                    const s2 = u.slots[2];
                                    const t3i = u.toks[3];
                                    const s3 = u.slots[3];
                                    var to: [4][32]f32 = undefined;
                                    q4.ironTileMatvecVnni(4, tile, .{ c.qxs[t0i][s0], c.qxs[t1i][s1], c.qxs[t2i][s2], c.qxs[t3i][s3] }, 32, EXP_FF, &to);
                                    @memcpy(c.out_all[t0i][s0][lt * 32 .. (lt + 1) * 32], &to[0]);
                                    @memcpy(c.out_all[t1i][s1][lt * 32 .. (lt + 1) * 32], &to[1]);
                                    @memcpy(c.out_all[t2i][s2][lt * 32 .. (lt + 1) * 32], &to[2]);
                                    @memcpy(c.out_all[t3i][s3][lt * 32 .. (lt + 1) * 32], &to[3]);
                                },
                            }
                        }
                    }
                };
                const dctx = DnMultiCtx{ .iron_b = self.exp_dn_iron, .ul = ulist[r_start..n_uniq], .qxs = &mid_qrefs, .out_all = &dn_out };
                pool.parallelFor((n_uniq - r_start) * 64, DnMultiCtx.run, @ptrCast(&dctx));
            }
        }

        var sh_gates: [P]f32 = undefined;
        inline for (0..P) |p| sh_gates[p] = sigmoid(q4.dotF32(&self.shexp_gate_inp, &cur[p]));
        const sh_rb = (EXP_FF / 32) * 34;
        {
            const ShMultiCtx = struct {
                bout_p: *[MAX_B][HIDDEN]f32,
                sh_q8: []const u8,
                smids: [P][]const f32,
                sh_g: [P]f32,
                rb: usize,
                fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (r0..r1) |i| {
                        const s = q4.dotQ8F32Batch(P, c.sh_q8[i * c.rb .. (i + 1) * c.rb], c.smids);
                        inline for (0..P) |p| c.bout_p[p][i] = c.sh_g[p] * s[p];
                    }
                }
            };
            const sctx = ShMultiCtx{ .bout_p = &bout, .sh_q8 = self.shexp_down_q8, .smids = smid_slices, .sh_g = sh_gates, .rb = sh_rb };
            pool.parallelFor(HIDDEN, ShMultiCtx.run, @ptrCast(&sctx));
        }

        if (do_routed) {
            inline for (0..P) |p| {
                var i: usize = 0;
                while (i < HIDDEN) : (i += 16) {
                    var sum: V16 = bout[p][i..][0..16].*;
                    inline for (0..TOP_K) |k| {
                        sum = @mulAdd(V16, @as(V16, @splat(top_w[p][k])), dn_out[p][k][i..][0..16].*, sum);
                    }
                    bout[p][i..][0..16].* = sum;
                }
            }
        }
        hcCombineBatch(P, &res_hc, &bout, &inj);
        hcMixQ8Batch(P, pool, &res_hc, &self.hc_head_norm, self.hc_head_down_q8, self.hc_head_up_q8, eps, head_cur_out, null);
    }

    /// Single-pass `B=N` KV-only MTP prefill: reads `eh_iron`, `hc_attn`, and `qkv_iron[8192..9216]` ONCE
    /// across ALL `n <= PF_MAX` prompt tokens instead of `n` separate `B=1` calls (up to 128x less DDR5 traffic!).
    fn stepKvOnlyPrefillN(
        self: *MtpBlock,
        emb_src: *const EmbedSource,
        pool: *q4.ThreadPool,
        pf: *PrefillScratch,
        tok_ids: []const u32,
        pos0: usize,
        kv_base: usize,
        h_first: *const [HC_DIM]f32,
        h_rest: []const [HC_DIM]f32,
        rope_theta: f32,
        n_rot: usize,
        eps: f32,
    ) !void {
        const n = tok_ids.len;
        // 1. Read embeddings into pf.bout[0..n]
        for (0..n) |t| {
            try emb_src.readRow(tok_ids[t], &pf.bout[t]);
        }

        // 2. Parallel rmsNorm(enorm) + rmsNorm(hnorm) + quantizeXIron across all n * 4 HC streams!
        const PrepCtx = struct {
            mtp: *const MtpBlock,
            pf: *PrefillScratch,
            h0: *const [HC_DIM]f32,
            hr: []const [HC_DIM]f32,
            eps: f32,
            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (t0..t1) |t| {
                    var eh_in: [4096]f32 = undefined;
                    q4.rmsNorm(eh_in[0..HIDDEN], &c.pf.bout[t], &c.mtp.enorm, c.eps);
                    const h_in: *const [HC_DIM]f32 = if (t == 0) c.h0 else &c.hr[t - 1];
                    for (0..HC) |ch| {
                        q4.rmsNorm(eh_in[HIDDEN..4096], h_in[ch * HIDDEN .. (ch + 1) * HIDDEN], c.mtp.hnorm[ch * HIDDEN .. (ch + 1) * HIDDEN], c.eps);
                        c.pf.mtp_eh_refs[t * HC + ch] = q4.quantizeXIron(
                            &eh_in,
                            &c.pf.mtp_eh_qe[t][ch],
                            &c.pf.mtp_eh_qo[t][ch],
                            &c.pf.mtp_eh_dx[t][ch],
                            &c.pf.mtp_eh_b8[t][ch],
                        );
                    }
                }
            }
        };
        const pctx = PrepCtx{ .mtp = self, .pf = pf, .h0 = h_first, .hr = h_rest, .eps = eps };
        pool.parallelForStep(n, 1, PrepCtx.run, @ptrCast(&pctx));

        // 3. Single-pass eh_proj (2048 x 4096) for all n * 4 streams directly into pf.mtp_rhc[0..n]!
        const mtp_rhc_flat: []f32 = @as([*]f32, @ptrCast(pf.mtp_rhc.ptr))[0 .. n * HC_DIM];
        ironMatvecPrefillN(4, 4096, pool, self.eh_iron, HIDDEN / 4, pf.mtp_eh_refs[0 .. n * HC], mtp_rhc_flat, HIDDEN);
        if (self.eh_lo_iron.len > 0) {
            ironMatvecAddPrefillN(4, 4096, pool, self.eh_lo_iron, HIDDEN / 4, pf.mtp_eh_refs[0 .. n * HC], mtp_rhc_flat, HIDDEN);
        }

        // 4. Single-pass hc_attn mix (inject_out = null) -> pf.cur[0..n]
        hcMixQ8PrefillN(n, pool, pf, pf.mtp_rhc[0..n], &self.hc_attn_norm, self.hc_attn_down_q8, self.hc_attn_up_q8, eps, pf.cur[0..n], null);

        // 5. Quantize pf.cur[0..n] + single-pass kv_proj (1024 x 2048) -> pf.mtp_kv[0 .. n * 1024]
        const QCurCtx = struct {
            pf: *PrefillScratch,
            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (t0..t1) |t| {
                    c.pf.i4_refs[t] = q4.quantizeXIron(
                        &c.pf.cur[t],
                        c.pf.i4_4k_qe[t][0 .. HIDDEN / 2],
                        c.pf.i4_4k_qo[t][0 .. HIDDEN / 2],
                        c.pf.i4_4k_dx[t][0 .. HIDDEN / 32],
                        c.pf.i4_4k_b8[t][0 .. HIDDEN / 32],
                    );
                }
            }
        };
        const qctx = QCurCtx{ .pf = pf };
        pool.parallelForStep(n, 1, QCurCtx.run, @ptrCast(&qctx));

        const tb_qkv = iron.tileBytes(8, 2048);
        ironMatvecPrefillN(8, 2048, pool, self.qkv_iron[(8192 / 8) * tb_qkv ..], 1024 / 8, pf.i4_refs[0..n], pf.mtp_kv[0 .. n * 1024], 1024);
        if (self.qkv_lo_iron.len > 0) {
            ironMatvecAddPrefillN(8, 2048, pool, self.qkv_lo_iron[(8192 / 8) * tb_qkv ..], 1024 / 8, pf.i4_refs[0..n], pf.mtp_kv[0 .. n * 1024], 1024);
        }

        // 6. Parallel k_norm + RoPE + F16 KV store!
        const StoreKvCtx = struct {
            mtp: *MtpBlock,
            kv_flat: []f32,
            pos0: usize,
            kv_base: usize,
            rope_theta: f32,
            n_rot: usize,
            eps: f32,
            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (t0..t1) |t| {
                    const pos = c.pos0 + t;
                    const kv_idx = c.kv_base + pos;
                    const kv_t = c.kv_flat[t * 1024 .. (t + 1) * 1024];
                    const k_vec = kv_t[0..512];
                    const v_vec = kv_t[512..1024];
                    for (0..2) |h| q4.rmsNorm(k_vec[h * 256 .. (h + 1) * 256], k_vec[h * 256 .. (h + 1) * 256], &c.mtp.k_norm, c.eps);
                    applyPartialRope(k_vec, 2, 256, c.n_rot, pos, c.rope_theta);
                    if (c.mtp.kv_mode == .q8) {
                        kv_cache.quantizeF32ToQ8Block32(c.mtp.kk_q8[kv_idx * 512 ..][0..512], c.mtp.kk_sc[kv_idx * 16 ..][0..16], k_vec);
                        kv_cache.quantizeF32ToQ8Block32(c.mtp.kv_q8[kv_idx * 512 ..][0..512], c.mtp.kv_sc[kv_idx * 16 ..][0..16], v_vec);
                    } else {
                        q4.storeF32ToF16(c.mtp.kk[kv_idx * 512 .. (kv_idx + 1) * 512], k_vec);
                        q4.storeF32ToF16(c.mtp.kv[kv_idx * 512 .. (kv_idx + 1) * 512], v_vec);
                    }
                }
            }
        };
        const sctx = StoreKvCtx{ .mtp = self, .kv_flat = pf.mtp_kv, .pos0 = pos0, .kv_base = kv_base, .rope_theta = rope_theta, .n_rot = n_rot, .eps = eps };
        pool.parallelForStep(n, 1, StoreKvCtx.run, @ptrCast(&sctx));
    }
};

fn selectTopK(logits256: *[N_EXP]f32, top_idx: *[TOP_K]u16, top_w: *[TOP_K]f32) void {
    var max_v: f32 = -std.math.inf(f32);
    for (logits256.*) |v| if (v > max_v) {
        max_v = v;
    };
    var sum_e: f32 = 0.0;
    for (logits256) |*v| {
        v.* = @exp(v.* - max_v);
        sum_e += v.*;
    }
    const inv_se = 1.0 / sum_e;
    var tsum: f32 = 0.0;
    for (0..TOP_K) |k| {
        var bi: usize = 0;
        var bv: f32 = -1.0;
        for (0..N_EXP) |e| {
            if (logits256[e] > bv) {
                bv = logits256[e];
                bi = e;
            }
        }
        top_idx[k] = @intCast(bi);
        top_w[k] = bv * inv_se;
        tsum += top_w[k];
        logits256[bi] = -2.0;
    }
    const inv_ts = if (tsum > 0.0) 1.0 / tsum else 1.0;
    for (0..TOP_K) |k| top_w[k] *= inv_ts;
}

/// Deduplicated batched MoE (`B=1..8`) with `.xdna` v2 WHT-128 rotated experts + Planar Q8 shared expert
/// + CONCURRENT XDNA 2 NPU + Zen 5 AVX-512 co-execution!
fn runBatchedMoe(
    comptime B: usize,
    ctx_p: *const hrx.Context,
    pool: *q4.ThreadPool,
    lw: *const Qwen4Layer,
    e_sgu: *const hrx.Executable,
    bo_b4: *hrx.Buffer,
    bo_moe_c: *hrx.Buffer,
    moe_c_stride: usize,
    moe_npu_req: usize,
    cur: *const [MAX_B][HIDDEN]f32,
    top_idx: *const [MAX_B][TOP_K]u16,
    top_w: *const [MAX_B][TOP_K]f32,
    bout: *[MAX_B][HIDDEN]f32,
) !void {
    const UniqueExp = struct {
        eid: usize,
        cnt: u8,
        toks: [MAX_B]u8,
        slots: [MAX_B]u8,
    };
    var ulist: [MAX_B * TOP_K + 1]UniqueExp = undefined;
    var n_uniq: usize = 0;

    const use_q8_shexp = (lw.shexp_gu_q8.len > 0);
    if (!use_q8_shexp) {
        var sh_u = UniqueExp{ .eid = N_EXP, .cnt = B, .toks = @splat(0), .slots = @splat(TOP_K) };
        inline for (0..B) |t| sh_u.toks[t] = @intCast(t);
        ulist[0] = sh_u;
        n_uniq = 1;
    }

    const r_start: usize = n_uniq;
    for (0..B) |t| {
        for (0..TOP_K) |k| {
            const e: usize = top_idx[t][k];
            var found: ?usize = null;
            for (r_start..n_uniq) |u| {
                if (ulist[u].eid == e) {
                    found = u;
                    break;
                }
            }
            if (found) |u| {
                const ci = ulist[u].cnt;
                ulist[u].toks[ci] = @intCast(t);
                ulist[u].slots[ci] = @intCast(k);
                ulist[u].cnt = ci + 1;
            } else {
                var nu = UniqueExp{ .eid = e, .cnt = 1, .toks = @splat(0), .slots = @splat(0) };
                nu.toks[0] = @intCast(t);
                nu.slots[0] = @intCast(k);
                ulist[n_uniq] = nu;
                n_uniq += 1;
            }
        }
    }

    if (comptime B > 1) {
        var ins: usize = r_start;
        for (r_start..n_uniq) |u| {
            if (ulist[u].cnt >= 2) {
                if (u != ins) std.mem.swap(UniqueExp, &ulist[ins], &ulist[u]);
                ins += 1;
            }
        }
    }

    // Prepare rotated input `cur_rot = H_128(diag(su_exp) * cur)` when `.xdna` v2 WHT-128 signs are present!
    var cur_rot_buf: [MAX_B][HIDDEN]f32 = undefined;
    const cur_for_exp: *const [MAX_B][HIDDEN]f32 = if (lw.exp_rot) |rot| blk_rot: {
        const su_exp = rot[0..HIDDEN];
        inline for (0..B) |t| q4.fwht128ScaleIn(&cur_rot_buf[t], &cur[t], su_exp);
        break :blk_rot &cur_rot_buf;
    } else cur;

    const n_npu: usize = if (B <= 4 and lw.bo_exp_gu != null and moe_npu_req > 0) @min(moe_npu_req, n_uniq) else 0;

    if (n_npu > 0) {
        const bo_gu = &lw.bo_exp_gu.?;
        fillUnivB4(bo_b4, HIDDEN, 8, 1024, B, cur_for_exp);
        try bo_b4.flushRange(0, 64 + B * HIDDEN * 2);
        for (0..n_npu) |u| {
            const off = ulist[u].eid * (2 * EXP_SLAB_BYTES);
            const refs = [3]hrx.BufferRef{
                bo_gu.refSlice(off, 2 * EXP_SLAB_BYTES),
                bo_b4.ref(),
                bo_moe_c.refSlice(u * moe_c_stride, moe_c_stride),
            };
            try ctx_p.recordDispatch(e_sgu, &refs);
            if (u + 1 < n_npu) try ctx_p.recordBarrier();
        }
        try ctx_p.flush();
    }

    var qe_gu: [B][HIDDEN / 2]i8 = undefined;
    var qo_gu: [B][HIDDEN / 2]i8 = undefined;
    var dx_gu: [B][HIDDEN / 32]f32 = undefined;
    var b8_gu: [B][HIDDEN / 32]f32 = undefined;
    var qrefs_gu: [B]q4.QuantXIronRef = undefined;
    inline for (0..B) |t| qrefs_gu[t] = q4.quantizeXIron(&cur_for_exp[t], &qe_gu[t], &qo_gu[t], &dx_gu[t], &b8_gu[t]);

    var gu_out: [B][TOP_K + 1][1024]f32 = undefined;
    var mid_qe: [B][TOP_K][EXP_FF / 2]i8 = undefined;
    var mid_qo: [B][TOP_K][EXP_FF / 2]i8 = undefined;
    var mid_dx: [B][TOP_K][EXP_FF / 32]f32 = undefined;
    var mid_b8: [B][TOP_K][EXP_FF / 32]f32 = undefined;
    var mid_qrefs: [B][TOP_K]q4.QuantXIronRef = undefined;
    var smid: [B][EXP_FF]f32 = undefined;
    var dn_out: [B][TOP_K][HIDDEN]f32 = undefined;

    // Lossless Planar Q8_BF16 Shared Expert Gate+Up (`1024 x 2048`) when `.xdna` v2 `shexp_gu_q8` is present!
    if (use_q8_shexp) {
        var sq_q: [B][HIDDEN]i8 = undefined;
        var sq_dx: [B][HIDDEN / 32]f32 = undefined;
        var sq_b: [B][HIDDEN / 32]f32 = undefined;
        var sq_refs: [B]q4.QuantXQ8Ref = undefined;
        inline for (0..B) |t| sq_refs[t] = q4.quantizeXQ8(&cur[t], &sq_q[t], &sq_dx[t], &sq_b[t]);
        const ShGuQ8Ctx = struct {
            w_pl: []const u8,
            qxs: [B]q4.QuantXQ8Ref,
            out_all: *[B][TOP_K + 1][1024]f32,
            fn run(q0: usize, q1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (q0..q1) |qi| {
                    const r = qi * 4;
                    const v4 = q4.dotQ8Planar4xB(B, HIDDEN, c.w_pl, 1024, r, c.qxs);
                    inline for (0..4) |j| inline for (0..B) |t| {
                        c.out_all[t][TOP_K][r + j] = v4[j][t];
                    };
                }
            }
        };
        const shgu_c = ShGuQ8Ctx{ .w_pl = lw.shexp_gu_q8, .qxs = sq_refs, .out_all = &gu_out };
        pool.parallelFor(1024 / 4, ShGuQ8Ctx.run, @ptrCast(&shgu_c));
        inline for (0..B) |t| q4.swiglu(&smid[t], gu_out[t][TOP_K][0..EXP_FF], gu_out[t][TOP_K][EXP_FF..1024]);
    }

    const GuCtx = struct {
        iron_b: []const u8,
        ul: []const UniqueExp,
        qxs: [B]q4.QuantXIronRef,
        out_all: *[B][TOP_K + 1][1024]f32,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const tb = iron.tileBytes(8, HIDDEN);
            for (t0..t1) |gt| {
                const ui = gt / 128;
                const lt = gt % 128;
                const u = c.ul[ui];
                const base = u.eid * (2 * EXP_SLAB_BYTES) + lt * tb;
                const tile = c.iron_b[base .. base + tb];
                var off: usize = 0;
                const cnt: usize = u.cnt;
                while (off + 4 <= cnt) : (off += 4) {
                    const t0i = u.toks[off];
                    const t1i = u.toks[off + 1];
                    const t2i = u.toks[off + 2];
                    const t3i = u.toks[off + 3];
                    var to: [4][8]f32 = undefined;
                    q4.ironTileMatvecVnni(4, tile, .{ c.qxs[t0i], c.qxs[t1i], c.qxs[t2i], c.qxs[t3i] }, 8, HIDDEN, &to);
                    @memcpy(c.out_all[t0i][u.slots[off]][lt * 8 .. (lt + 1) * 8], &to[0]);
                    @memcpy(c.out_all[t1i][u.slots[off + 1]][lt * 8 .. (lt + 1) * 8], &to[1]);
                    @memcpy(c.out_all[t2i][u.slots[off + 2]][lt * 8 .. (lt + 1) * 8], &to[2]);
                    @memcpy(c.out_all[t3i][u.slots[off + 3]][lt * 8 .. (lt + 1) * 8], &to[3]);
                }
                switch (cnt - off) {
                    0 => {},
                    1 => {
                        const tk = u.toks[off];
                        var to: [1][8]f32 = undefined;
                        q4.ironTileMatvecVnni(1, tile, .{c.qxs[tk]}, 8, HIDDEN, &to);
                        @memcpy(c.out_all[tk][u.slots[off]][lt * 8 .. (lt + 1) * 8], &to[0]);
                    },
                    2 => {
                        const t0i = u.toks[off];
                        const t1i = u.toks[off + 1];
                        var to: [2][8]f32 = undefined;
                        q4.ironTileMatvecVnni(2, tile, .{ c.qxs[t0i], c.qxs[t1i] }, 8, HIDDEN, &to);
                        @memcpy(c.out_all[t0i][u.slots[off]][lt * 8 .. (lt + 1) * 8], &to[0]);
                        @memcpy(c.out_all[t1i][u.slots[off + 1]][lt * 8 .. (lt + 1) * 8], &to[1]);
                    },
                    else => {
                        const t0i = u.toks[off];
                        const t1i = u.toks[off + 1];
                        const t2i = u.toks[off + 2];
                        var to: [3][8]f32 = undefined;
                        q4.ironTileMatvecVnni(3, tile, .{ c.qxs[t0i], c.qxs[t1i], c.qxs[t2i] }, 8, HIDDEN, &to);
                        @memcpy(c.out_all[t0i][u.slots[off]][lt * 8 .. (lt + 1) * 8], &to[0]);
                        @memcpy(c.out_all[t1i][u.slots[off + 1]][lt * 8 .. (lt + 1) * 8], &to[1]);
                        @memcpy(c.out_all[t2i][u.slots[off + 2]][lt * 8 .. (lt + 1) * 8], &to[2]);
                    },
                }
            }
        }
    };

    const DnCtx = struct {
        iron_b: []const u8,
        ul: []const UniqueExp,
        qxs: *const [B][TOP_K]q4.QuantXIronRef,
        out_all: *[B][TOP_K][HIDDEN]f32,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const tb = iron.tileBytes(32, EXP_FF);
            for (t0..t1) |gt| {
                const ui = gt / 64;
                const lt = gt % 64;
                const u = c.ul[ui];
                const base = u.eid * EXP_SLAB_BYTES + lt * tb;
                const tile = c.iron_b[base .. base + tb];
                var off: usize = 0;
                const cnt: usize = u.cnt;
                while (off + 4 <= cnt) : (off += 4) {
                    const t0i = u.toks[off];
                    const s0 = u.slots[off];
                    const t1i = u.toks[off + 1];
                    const s1 = u.slots[off + 1];
                    const t2i = u.toks[off + 2];
                    const s2 = u.slots[off + 2];
                    const t3i = u.toks[off + 3];
                    const s3 = u.slots[off + 3];
                    var to: [4][32]f32 = undefined;
                    q4.ironTileMatvecVnni(4, tile, .{ c.qxs[t0i][s0], c.qxs[t1i][s1], c.qxs[t2i][s2], c.qxs[t3i][s3] }, 32, EXP_FF, &to);
                    @memcpy(c.out_all[t0i][s0][lt * 32 .. (lt + 1) * 32], &to[0]);
                    @memcpy(c.out_all[t1i][s1][lt * 32 .. (lt + 1) * 32], &to[1]);
                    @memcpy(c.out_all[t2i][s2][lt * 32 .. (lt + 1) * 32], &to[2]);
                    @memcpy(c.out_all[t3i][s3][lt * 32 .. (lt + 1) * 32], &to[3]);
                }
                switch (cnt - off) {
                    0 => {},
                    1 => {
                        const tk = u.toks[off];
                        const sl = u.slots[off];
                        var to: [1][32]f32 = undefined;
                        q4.ironTileMatvecVnni(1, tile, .{c.qxs[tk][sl]}, 32, EXP_FF, &to);
                        @memcpy(c.out_all[tk][sl][lt * 32 .. (lt + 1) * 32], &to[0]);
                    },
                    2 => {
                        const t0i = u.toks[off];
                        const s0 = u.slots[off];
                        const t1i = u.toks[off + 1];
                        const s1 = u.slots[off + 1];
                        var to: [2][32]f32 = undefined;
                        q4.ironTileMatvecVnni(2, tile, .{ c.qxs[t0i][s0], c.qxs[t1i][s1] }, 32, EXP_FF, &to);
                        @memcpy(c.out_all[t0i][s0][lt * 32 .. (lt + 1) * 32], &to[0]);
                        @memcpy(c.out_all[t1i][s1][lt * 32 .. (lt + 1) * 32], &to[1]);
                    },
                    else => {
                        const t0i = u.toks[off];
                        const s0 = u.slots[off];
                        const t1i = u.toks[off + 1];
                        const s1 = u.slots[off + 1];
                        const t2i = u.toks[off + 2];
                        const s2 = u.slots[off + 2];
                        var to: [3][32]f32 = undefined;
                        q4.ironTileMatvecVnni(3, tile, .{ c.qxs[t0i][s0], c.qxs[t1i][s1], c.qxs[t2i][s2] }, 32, EXP_FF, &to);
                        @memcpy(c.out_all[t0i][s0][lt * 32 .. (lt + 1) * 32], &to[0]);
                        @memcpy(c.out_all[t1i][s1][lt * 32 .. (lt + 1) * 32], &to[1]);
                        @memcpy(c.out_all[t2i][s2][lt * 32 .. (lt + 1) * 32], &to[2]);
                    },
                }
            }
        }
    };

    const n_cpu_u = n_uniq - n_npu;
    if (n_cpu_u > 0) {
        const gctx = GuCtx{ .iron_b = lw.exp_gu_iron, .ul = ulist[n_npu..n_uniq], .qxs = qrefs_gu, .out_all = &gu_out };
        pool.parallelFor(n_cpu_u * 128, GuCtx.run, @ptrCast(&gctx));

        const MidRotCtx = struct {
            ul: []const UniqueExp,
            gu: *[B][TOP_K + 1][1024]f32,
            smid: *[B][EXP_FF]f32,
            rot: ?*const [5632]f32,
            mqe: *[B][TOP_K][EXP_FF / 2]i8,
            mqo: *[B][TOP_K][EXP_FF / 2]i8,
            mdx: *[B][TOP_K][EXP_FF / 32]f32,
            mb8: *[B][TOP_K][EXP_FF / 32]f32,
            mqr: *[B][TOP_K]q4.QuantXIronRef,
            fn run(u0_i: usize, u1_i: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (u0_i..u1_i) |ui_l| {
                    const u = c.ul[ui_l];
                    if (u.eid == N_EXP) {
                        inline for (0..B) |t| q4.swiglu(&c.smid[t], c.gu[t][TOP_K][0..EXP_FF], c.gu[t][TOP_K][EXP_FF..1024]);
                    } else {
                        for (0..u.cnt) |ci| {
                            const tk = u.toks[ci];
                            const sl = u.slots[ci];
                            var tmp: [EXP_FF]f32 = undefined;
                            if (c.rot) |rot| {
                                q4.fwht128ScaleOutInPlace(c.gu[tk][sl][0..EXP_FF], rot[HIDDEN .. HIDDEN + EXP_FF]);
                                q4.fwht128ScaleOutInPlace(c.gu[tk][sl][EXP_FF..1024], rot[HIDDEN + EXP_FF .. HIDDEN + 2 * EXP_FF]);
                                var swi: [EXP_FF]f32 = undefined;
                                q4.swiglu(&swi, c.gu[tk][sl][0..EXP_FF], c.gu[tk][sl][EXP_FF..1024]);
                                q4.fwht128ScaleIn(&tmp, &swi, rot[HIDDEN + 2 * EXP_FF .. HIDDEN + 3 * EXP_FF]);
                            } else {
                                q4.swiglu(&tmp, c.gu[tk][sl][0..EXP_FF], c.gu[tk][sl][EXP_FF..1024]);
                            }
                            c.mqr[tk][sl] = q4.quantizeXIron(&tmp, &c.mqe[tk][sl], &c.mqo[tk][sl], &c.mdx[tk][sl], &c.mb8[tk][sl]);
                        }
                    }
                }
            }
        };
        const mrc = MidRotCtx{
            .ul = ulist[n_npu..n_uniq], .gu = &gu_out, .smid = &smid, .rot = lw.exp_rot,
            .mqe = &mid_qe, .mqo = &mid_qo, .mdx = &mid_dx, .mb8 = &mid_b8, .mqr = &mid_qrefs,
        };
        pool.parallelForStep(n_cpu_u, 1, MidRotCtx.run, @ptrCast(&mrc));

        const cpu_dn_start: usize = @max(r_start, n_npu);
        if (cpu_dn_start < n_uniq) {
            const dctx = DnCtx{ .iron_b = lw.exp_dn_iron, .ul = ulist[cpu_dn_start..n_uniq], .qxs = &mid_qrefs, .out_all = &dn_out };
            pool.parallelFor((n_uniq - cpu_dn_start) * 64, DnCtx.run, @ptrCast(&dctx));
        }
    }

    if (n_npu > 0) {
        try ctx_p.synchronize();
        try bo_moe_c.invalidateRange(0, n_npu * moe_c_stride);
        const sh16: @Vector(8, u5) = @splat(16);
        for (0..n_npu) |ui| {
            const u = ulist[ui];
            const y_u16: [*]const u16 = @ptrCast(@alignCast(bo_moe_c.ptr + ui * moe_c_stride));
            for (0..u.cnt) |ci| {
                const tk = u.toks[ci];
                const sl = u.slots[ci];
                const t_off = @as(usize, tk) * 32;
                const dst = &gu_out[tk][sl];
                for (0..128) |ch| {
                    const bc = ch * C4_SLOT_BF16 + t_off;
                    const u8v: @Vector(8, u16) = y_u16[bc..][0..8].*;
                    dst[ch * 8 ..][0..8].* = @bitCast(@as(@Vector(8, u32), u8v) << sh16);
                }
            }
            if (u.eid == N_EXP) {
                inline for (0..B) |t| q4.swiglu(&smid[t], gu_out[t][TOP_K][0..EXP_FF], gu_out[t][TOP_K][EXP_FF..1024]);
            } else {
                for (0..u.cnt) |ci| {
                    const tk = u.toks[ci];
                    const sl = u.slots[ci];
                    var tmp: [EXP_FF]f32 = undefined;
                    if (lw.exp_rot) |rot| {
                        q4.fwht128ScaleOutInPlace(gu_out[tk][sl][0..EXP_FF], rot[HIDDEN .. HIDDEN + EXP_FF]);
                        q4.fwht128ScaleOutInPlace(gu_out[tk][sl][EXP_FF..1024], rot[HIDDEN + EXP_FF .. HIDDEN + 2 * EXP_FF]);
                        var swi: [EXP_FF]f32 = undefined;
                        q4.swiglu(&swi, gu_out[tk][sl][0..EXP_FF], gu_out[tk][sl][EXP_FF..1024]);
                        q4.fwht128ScaleIn(&tmp, &swi, rot[HIDDEN + 2 * EXP_FF .. HIDDEN + 3 * EXP_FF]);
                    } else {
                        q4.swiglu(&tmp, gu_out[tk][sl][0..EXP_FF], gu_out[tk][sl][EXP_FF..1024]);
                    }
                    mid_qrefs[tk][sl] = q4.quantizeXIron(&tmp, &mid_qe[tk][sl], &mid_qo[tk][sl], &mid_dx[tk][sl], &mid_b8[tk][sl]);
                }
            }
        }
        const npu_dn_start: usize = @min(r_start, n_npu);
        if (n_npu > npu_dn_start) {
            const dctx = DnCtx{ .iron_b = lw.exp_dn_iron, .ul = ulist[npu_dn_start..n_npu], .qxs = &mid_qrefs, .out_all = &dn_out };
            pool.parallelFor((n_npu - npu_dn_start) * 64, DnCtx.run, @ptrCast(&dctx));
        }
    }

    var sh_gates: [B]f32 = undefined;
    var sh_q: [B][EXP_FF]i8 = undefined;
    var sh_dx: [B][EXP_FF / 32]f32 = undefined;
    var sh_b128: [B][EXP_FF / 32]f32 = undefined;
    var sh_qrefs: [B]q4.QuantXQ8Ref = undefined;
    inline for (0..B) |t| {
        sh_gates[t] = sigmoid(q4.dotF32(&lw.shexp_gate_inp, &cur[t]));
        sh_qrefs[t] = q4.quantizeXQ8(&smid[t], &sh_q[t], &sh_dx[t], &sh_b128[t]);
    }
    {
        const ShCtx = struct {
            bout_p: *[MAX_B][HIDDEN]f32,
            sh_pl: []const u8,
            qxs: [B]q4.QuantXQ8Ref,
            sh_g: [B]f32,
            fn run(q0: usize, q1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (q0..q1) |qi| {
                    const i = qi * 4;
                    const s4 = q4.dotQ8Planar4xB(B, EXP_FF, c.sh_pl, HIDDEN, i, c.qxs);
                    inline for (0..4) |j| inline for (0..B) |t| {
                        c.bout_p[t][i + j] = c.sh_g[t] * s4[j][t];
                    };
                }
            }
        };
        const sctx = ShCtx{ .bout_p = bout, .sh_pl = lw.shexp_down_q8, .qxs = sh_qrefs, .sh_g = sh_gates };
        pool.parallelFor(HIDDEN / 4, ShCtx.run, @ptrCast(&sctx));
    }

    if (lw.exp_rot) |rot| {
        // Linearity of WHT-128: sum weighted routed outputs FIRST, then apply `diag(sv_down) * H_128` ONCE per token!
        const sv_down = rot[HIDDEN + 3 * EXP_FF .. HIDDEN + 3 * EXP_FF + HIDDEN];
        inline for (0..B) |t| {
            var rsum: [HIDDEN]f32 = undefined;
            var i: usize = 0;
            while (i < HIDDEN) : (i += 16) {
                var s: V16 = @splat(0.0);
                inline for (0..TOP_K) |k| {
                    s = @mulAdd(V16, @as(V16, @splat(top_w[t][k])), dn_out[t][k][i..][0..16].*, s);
                }
                rsum[i..][0..16].* = s;
            }
            q4.fwht128ScaleOutInPlace(&rsum, sv_down);
            i = 0;
            while (i < HIDDEN) : (i += 16) {
                bout[t][i..][0..16].* = @as(V16, bout[t][i..][0..16].*) + @as(V16, rsum[i..][0..16].*);
            }
        }
    } else {
        inline for (0..B) |t| {
            var i: usize = 0;
            while (i < HIDDEN) : (i += 16) {
                var sum: V16 = bout[t][i..][0..16].*;
                inline for (0..TOP_K) |k| {
                    sum = @mulAdd(V16, @as(V16, @splat(top_w[t][k])), dn_out[t][k][i..][0..16].*, sum);
                }
                bout[t][i..][0..16].* = sum;
            }
        }
    }
}

const GdnUndo = struct {
    inv_d: f32,
    delta: [128]f32,
    k: [128]f32,
};

pub const Prof = struct {
    verify_steps: usize = 0,
    draft_us: f64 = 0,
    catchup_us: f64 = 0,
    npu_qkv_us: f64 = 0,
    out_cpu_us: f64 = 0,
    hc_us: f64 = 0,
    gdn_attn_us: f64 = 0,
    router_us: f64 = 0,
    moe_us: f64 = 0,
    lm_us: f64 = 0,
    ple_us: f64 = 0,
};

pub const GenResult = struct {
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    ttft_ms: f64,
    decode_ms: f64,
    decode_tps: f64,
    pf_tps: f64,
    accepted: usize,
    drafted: usize,
    suffix_accepted: usize = 0,
    suffix_drafted: usize = 0,
    prof: Prof,
    finish_reason: []const u8,
};

pub const TokenCallback = *const fn (user_ctx: *anyopaque, token_id: u32, piece: []const u8) bool;

const KvSlice = struct {
    mode: kv_cache.KvQuantMode,
    kk_f16: []const f16 = &.{},
    kv_f16: []const f16 = &.{},
    kk_q8: []const i8 = &.{},
    kk_sc: []const f16 = &.{},
    kv_q8: []const i8 = &.{},
    kv_sc: []const f16 = &.{},
    // Optional threshold-gated DcBox16(256) sparse attention for >32K context decode
    dc_boxes: []const kv_cache.DcBox16(256) = &.{},
    dc_box_stride: usize = 0,
    dc_cold_blocks: usize = 0,
    dc_min_ctx: usize = 0,
    dc_budget_ub: usize = 64,
    dc_budget_mid: usize = 64,
};

/// Batched 16-head F16 / Q8_32 Chunked Flash-Attention (`B = 1..8`): reads each K and V entry ONCE from DDR5
/// across all `B` tokens simultaneously (up to 4x-8x less KV traffic, zero `scores` buffer!).
fn runF16GqaFlash(
    comptime B: usize,
    pool: *q4.ThreadPool,
    q_all: *const [B][4096]f32,
    g_all: *const [B][4096]f32,
    kv_view: KvSlice,
    mo_flat: []f32,
    pos0: usize,
    inv_s: f32,
) void {
    const Ctx = struct {
        qs: *const [B][4096]f32,
        gs: *const [B][4096]f32,
        kv_view: KvSlice,
        mo: []f32,
        p0: usize,
        invs: f32,
        fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (h0..h1) |h| {
                Qwen4MtpEngine.flashAttnHeadBlock(B, h, c.qs[0..B], c.gs[0..B], c.kv_view, c.mo, c.p0, c.invs);
            }
        }
    };
    const actx = Ctx{ .qs = q_all, .gs = g_all, .kv_view = kv_view, .mo = mo_flat, .p0 = pos0, .invs = inv_s };
    pool.parallelForStep(16, 1, Ctx.run, @ptrCast(&actx));
}

pub const SamplingParams = samp.SamplingParams;
const TOP_CANDS = samp.TOP_CANDS;
const TopK32 = samp.TopK32;
pub const Dist32 = samp.Dist32;
pub const sampleTopK32 = samp.sampleTopK32;
pub const SuffixProposal = samp.SuffixProposal;
pub const SuffixIndex = samp.SuffixIndex;
pub const SpecAdaptTracker = samp.SpecAdaptTracker;

const LM_CHUNK: usize = 12288;
const PREFIX_SLOTS: usize = 16;
const PACK_CACHE_HDR_BYTES: usize = 4096;

const PackCacheHeader = extern struct {
    magic: [8]u8 = "ZXDNM008".*,
    version: u32 = 1,
    n_layers: u32 = N_LAYERS,
    has_mtp: u32 = 1,
    _pad0: u32 = 0,
    gu_bytes: u64 = 0,
    dn_bytes: u64 = 0,
    vocab_size: u64 = 0,
    _pad1: [16]u8 = @splat(0),
};

fn writeWinExact(h: win.HANDLE, data: []const u8) !void {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
    var off: usize = 0;
    while (off < data.len) {
        const chunk: win.DWORD = @intCast(@min(data.len - off, 64 * 1024 * 1024));
        var wr: win.DWORD = 0;
        if (win.WriteFile(h, data.ptr + off, chunk, &wr, null) == 0 or wr != chunk) return error.IoFailed;
        off += wr;
    }
}

const PrefixSlot = struct {
    valid: bool = false,
    has_kv_copy: bool = false, // True for backed-up system prompt; false for zero-copy in-place KV turn checkpoints!
    is_lcp: bool = false,
    hits: u64 = 0,
    last_tick: u64 = 0,
    last_pred_tok: u32 = 0,
    has_last_pred: bool = false,
    tokens: std.ArrayList(u32) = .empty,
    gdn_states: []f32 = &.{},
    gdn_convs: []f32 = &.{},
    kv_len: usize = 0,
    kv_k: []f16 = &.{}, // Optional backup (F16): 10 * kv_len * 512
    kv_v: []f16 = &.{}, // Optional backup (F16): 10 * kv_len * 512
    kv_k_q8: []i8 = &.{}, // Optional backup (Q8_32): 10 * kv_len * 512
    kv_k_sc: []f16 = &.{}, // Optional backup (Q8_32): 10 * kv_len * 16
    kv_v_q8: []i8 = &.{}, // Optional backup (Q8_32): 10 * kv_len * 512
    kv_v_sc: []f16 = &.{}, // Optional backup (Q8_32): 10 * kv_len * 16
    mtp_kk: []f16 = &.{}, // Optional backup (F16): kv_len * 512
    mtp_kv: []f16 = &.{}, // Optional backup (F16): kv_len * 512
    mtp_kk_q8: []i8 = &.{}, // Optional backup (Q8_32): kv_len * 512
    mtp_kk_sc: []f16 = &.{}, // Optional backup (Q8_32): kv_len * 16
    mtp_kv_q8: []i8 = &.{}, // Optional backup (Q8_32): kv_len * 512
    mtp_kv_sc: []f16 = &.{}, // Optional backup (Q8_32): kv_len * 16
    dflash_first: usize = 0,
    dflash_valid: usize = 0,
    dflash_k: [df2.N_LAYERS][]f16 = @splat(&.{}),
    dflash_v: [df2.N_LAYERS][]f16 = @splat(&.{}),
    ple_snap: PleSnap = .{},
    pending_h: [HC_DIM]f32 = @splat(0.0),

    fn deinit(self: *PrefixSlot, a: std.mem.Allocator) void {
        self.tokens.deinit(a);
        if (self.gdn_states.len > 0) a.free(self.gdn_states);
        if (self.gdn_convs.len > 0) a.free(self.gdn_convs);
        if (self.kv_k.len > 0) a.free(self.kv_k);
        if (self.kv_v.len > 0) a.free(self.kv_v);
        if (self.kv_k_q8.len > 0) a.free(self.kv_k_q8);
        if (self.kv_k_sc.len > 0) a.free(self.kv_k_sc);
        if (self.kv_v_q8.len > 0) a.free(self.kv_v_q8);
        if (self.kv_v_sc.len > 0) a.free(self.kv_v_sc);
        if (self.mtp_kk.len > 0) a.free(self.mtp_kk);
        if (self.mtp_kv.len > 0) a.free(self.mtp_kv);
        if (self.mtp_kk_q8.len > 0) a.free(self.mtp_kk_q8);
        if (self.mtp_kk_sc.len > 0) a.free(self.mtp_kk_sc);
        if (self.mtp_kv_q8.len > 0) a.free(self.mtp_kv_q8);
        if (self.mtp_kv_sc.len > 0) a.free(self.mtp_kv_sc);
        for (0..df2.N_LAYERS) |dl| {
            if (self.dflash_k[dl].len > 0) a.free(self.dflash_k[dl]);
            if (self.dflash_v[dl].len > 0) a.free(self.dflash_v[dl]);
        }
        if (self.ple_snap.conv_hist.len > 0) a.free(self.ple_snap.conv_hist);
    }
};

pub const MAX_PINNED_DRAFT_TILES: usize = 64;
pub const MAX_DYN_DRAFT_TILES: usize = 192;
pub const MAX_DRAFT_TAIL_TILES: usize = MAX_PINNED_DRAFT_TILES + MAX_DYN_DRAFT_TILES;

fn isControlLikePiece(piece: []const u8) bool {
    return std.mem.startsWith(u8, piece, "<|") or
        std.mem.startsWith(u8, piece, "<think") or
        std.mem.startsWith(u8, piece, "</think") or
        std.mem.startsWith(u8, piece, "<tool") or
        std.mem.startsWith(u8, piece, "</tool") or
        std.mem.startsWith(u8, piece, "<function") or
        std.mem.startsWith(u8, piece, "</function") or
        std.mem.startsWith(u8, piece, "<parameter") or
        std.mem.startsWith(u8, piece, "</parameter");
}

/// Zero-copy 8-row IRON tile shortlist tail for `draft_LM` (`id >= draft_lm_chunks * LM_CHUNK`).
/// Permanently pins special/control tokens (`<|im_end|>`, `<think>`, `<tool_call>`, XML tags) and
/// maintains a rolling deduplicated ring of rare prompt/generated vocabulary tiles (`< 0.03 ms` VNNI!).
pub const DraftTailTracker = struct {
    min_tile: u32 = 0,
    max_tile: u32 = 0,
    pinned: [MAX_PINNED_DRAFT_TILES]u32 = @splat(0),
    n_pinned: usize = 0,
    dyn: [MAX_DYN_DRAFT_TILES]u32 = @splat(0),
    n_dyn: usize = 0,
    dyn_cursor: usize = 0,

    pub fn init(draft_lm_chunks: usize, vocab_size: usize) DraftTailTracker {
        const max_t: u32 = @intCast((vocab_size + 7) / 8);
        const min_t: u32 = @intCast(@min((draft_lm_chunks * LM_CHUNK) / 8, @as(usize, max_t)));
        return .{ .min_tile = min_t, .max_tile = max_t };
    }

    pub fn pinToken(self: *DraftTailTracker, tok_id: u32) void {
        const gt = tok_id >> 3;
        if (gt < self.min_tile or gt >= self.max_tile) return;
        for (self.pinned[0..self.n_pinned]) |pt| {
            if (pt == gt) return;
        }
        if (self.n_pinned < MAX_PINNED_DRAFT_TILES) {
            self.pinned[self.n_pinned] = gt;
            self.n_pinned += 1;
        }
    }

    pub fn resetDynamic(self: *DraftTailTracker) void {
        self.n_dyn = 0;
        self.dyn_cursor = 0;
    }

    pub fn noteToken(self: *DraftTailTracker, tok_id: u32) void {
        const gt = tok_id >> 3;
        if (gt < self.min_tile or gt >= self.max_tile) return;
        for (self.pinned[0..self.n_pinned]) |pt| {
            if (pt == gt) return;
        }
        for (self.dyn[0..self.n_dyn]) |dt| {
            if (dt == gt) return;
        }
        if (self.n_dyn < MAX_DYN_DRAFT_TILES) {
            self.dyn[self.n_dyn] = gt;
            self.n_dyn += 1;
        } else {
            self.dyn[self.dyn_cursor] = gt;
            self.dyn_cursor = (self.dyn_cursor + 1) % MAX_DYN_DRAFT_TILES;
        }
    }

    pub fn noteSlice(self: *DraftTailTracker, ids: []const u32) void {
        for (ids) |tid| self.noteToken(tid);
    }

    pub fn exportActiveTiles(self: *const DraftTailTracker, n_chunks: usize, out: *[MAX_DRAFT_TAIL_TILES]u32) usize {
        const cutoff_tile_usize = (n_chunks * LM_CHUNK) / 8;
        if (cutoff_tile_usize >= self.max_tile) return 0;
        const cutoff_tile: u32 = @intCast(cutoff_tile_usize);
        var cnt: usize = 0;
        for (self.pinned[0..self.n_pinned]) |pt| {
            if (pt >= cutoff_tile and pt < self.max_tile) {
                out[cnt] = pt;
                cnt += 1;
            }
        }
        for (self.dyn[0..self.n_dyn]) |dt| {
            if (dt >= cutoff_tile and dt < self.max_tile) {
                out[cnt] = dt;
                cnt += 1;
            }
        }
        return cnt;
    }
};

pub const MAX_CONC_SLOTS: usize = 4;

pub const ConcSlot = struct {
    active: bool = false,
    kv_base: usize = 0,
    slot_max_ctx: usize = 0,
    gdn_states: []f32 = &.{},
    gdn_convs: []f32 = &.{},
    ple_snap: PleSnap = .{},
    fed_ids: std.ArrayList(u32) = .empty,
    sampling: SamplingParams = .{},
    pos: usize = 0,
    cur_tok: u32 = 0,
    prompt_tokens: usize = 0,
    cached_tokens: usize = 0,
    generated: usize = 0,
    max_new_tokens: usize = 0,
    ttft_ms: f64 = 0.0,
    t_dec0: f64 = 0.0,
    t_dec_end: f64 = 0.0,
    finish_reason: []const u8 = "length",
    cb_ctx: ?*anyopaque = null,
    on_token: ?TokenCallback = null,
    user_job: ?*anyopaque = null,
    pending_h: [HC_DIM]f32 = @splat(0.0),
    mtp_synced: bool = false,
    drafted: usize = 0,
    accepted: usize = 0,

    fn deinit(self: *ConcSlot, a: std.mem.Allocator) void {
        self.fed_ids.deinit(a);
        if (self.gdn_states.len > 0) a.free(self.gdn_states);
        if (self.gdn_convs.len > 0) a.free(self.gdn_convs);
        if (self.ple_snap.conv_hist.len > 0) a.free(self.ple_snap.conv_hist);
    }
};

/// Persistent loaded `Qwen4-35B-A3B` v0.5 engine (`B=1..4` + compute-bound `B=16` AIE2P `mmul` Universal Single-PDI +
/// built-in `blk.40` MTP + Zen 5 512-bit AVX-512 VNNI + zero-syscall `MapViewOfFile` Engram + 4-slot LRU prefix cache).
/// Heap-allocated (`!*Qwen4MtpEngine`) so the internal `ThreadPool` pointer stays pinned for its lifetime.
pub const Qwen4MtpEngine = struct {
    a: std.mem.Allocator,
    ctx: *const hrx.Context,
    freq: i64,
    max_ctx: usize,
    load_s: f64,

    is_xdna: bool,
    gf: gguf.GgufFile,
    xdna: xfmt.XdnaFile,
    emb_f16: ?[*]const f16,
    emb_fh: ?win.HANDLE,
    emb_file_off: u64,
    tok: tok_mod.Tokenizer,
    embd_ti: gguf.TensorInfo,
    vocab_size: usize,
    rms_eps: f32,
    rope_theta: f32,
    n_rot: usize,

    n_threads: usize,
    mtp_k: usize,
    moe_npu_req: usize,
    hc_int4: bool,
    qkv_mode: usize,
    draft_lm_chunks: usize,
    use_draft_tail: bool,
    draft_tail: DraftTailTracker,
    pool: q4.ThreadPool,

    mexe: hrx.MultiExecutable,
    exe_12288: hrx.Executable,
    exe_6144: hrx.Executable,
    exe_4096: hrx.Executable,
    exe_sgu: hrx.Executable,

    // Optional compute-bound B=16 INT4xINT8 AIE2P mmul<4,16,8> Universal Single-PDI (32 chained slots = B=512 prefill!)
    has_b16: bool,
    has_b16_out: bool,
    mexe_b16: hrx.MultiExecutable,
    exe_b16_12k: hrx.Executable,
    exe_b16_9k: hrx.Executable,
    exe_b16_out: hrx.Executable,
    bo_b16: hrx.Buffer,
    bo_c16: hrx.Buffer,
    pf: PrefillScratch,
    pf_prof: PrefillProf,
    pf_npu_pct: usize,
    pf_out_npu_pct: usize,

    // Optional Radeon 890M Vulkan WMMA Tri-Engine Prefill (0% GPU during decode; ZIG_XDNA_VK_PREFILL=0 forces 0% GPU always!)
    vk_enabled: bool,
    vk_attn_mode: usize = 1, // 0=off, 1=auto (default), 2=force GPU for all prefill chunks
    vk_attn_pct: usize = 80, // % of prefill full-attention tokens on GPU; remainder overlaps on Zen 5 CPU
    vk: vk_gpu.VkContext,
    vk_pf: VkPrefillScratch,
    vk_qkv_pct: usize,
    vk_out_pct: usize,
    vk_moe_pct: usize,

    ple: PleState,
    layers: []Qwen4Layer,
    mtp: MtpBlock,
    dense_q8: bool,
    lm_head_q8p: []u8,
    dflash: ?*df2.DFlash2Drafter,
    dflash_state: df2.DFlash2State,
    dflash_taps: [MAX_B][df2.FEAT_DIM]f32,
    out_hc_norm: [HC_DIM]f32,
    out_hc_down_q8: []u8,
    out_hc_up_q8: []u8,
    lm_bos: []hrx.Buffer,

    raw_scratch: []u8,
    bo_b4: hrx.Buffer,
    bo_c6k: hrx.Buffer,
    bo_c4k: hrx.Buffer,
    moe_c_stride: usize,
    bo_moe_c: hrx.Buffer,
    lm_c_stride: usize,
    bo_lm_c_all: hrx.Buffer,

    gdn_states: []f32,
    gdn_convs: []f32,
    gdn_undos: [MAX_B - 1][]GdnUndo,
    snap_gdn_states: [MAX_B - 1][]f32,
    snap_gdn_convs: [MAX_B - 1][]f32,
    snap_ple: [MAX_B - 1]PleSnap,

    kv_mode: kv_cache.KvQuantMode,
    kv_k: []f16,
    kv_v: []f16,
    kv_k_q8: []i8,
    kv_k_sc: []f16,
    kv_v_q8: []i8,
    kv_v_sc: []f16,
    qkvz_flat: []f32,
    fqkv_flat: []f32,
    mo4k_flat: []f32,
    logits_flat: []f32,

    // Exact multi-turn + 16-slot Zero-Copy Hybrid prefix cache + anti-loop sampling + O(1) SuffixIndex + MoE mmap cache
    pending_h: [HC_DIM]f32,
    fed_ids: std.ArrayList(u32),
    kv_resident_ids: std.ArrayList(u32),
    prefix_slots: [PREFIX_SLOTS]PrefixSlot,
    prefix_clock: u64,
    recent_tokens: [8]std.ArrayList(u32),
    recent_head: usize,
    last_pred_tok: u32,
    has_last_pred_tok: bool,
    lm_npu_chunks: usize,
    sampling: SamplingParams,
    prng: std.Random.DefaultPrng,
    suffix_idx: SuffixIndex,
    use_suffix_draft: bool,
    spec_adapt: SpecAdaptTracker,
    mtp_gate_enabled: bool,
    mtp_gate_thresh: f32,
    snap3_enabled: bool,
    lw_evict: bool,
    eos_guard: bool,
    think_answer_room: bool,
    vk_decode: bool,
    gather_early: bool,
    moe_cache_fhandle: ?win.HANDLE,
    moe_cache_mhandle: ?win.HANDLE,
    moe_cache_mmap: ?[*]u8,
    cur_kv_base: usize,
    use_conc_mtp: bool,
    conc_slots: [MAX_CONC_SLOTS]ConcSlot,
    session_dir_buf: [512]u8 = @splat(0),
    session_dir_len: usize = 0,
    dcbox_min_ctx: usize = 32768,
    dc_boxes: []kv_cache.DcBox16(256) = &.{},
    dc_boxes_built: [10]usize = @splat(0),
    dc_boxes_kv_base: [10]usize = @splat(std.math.maxInt(usize)),

    pub fn init(
        a: std.mem.Allocator,
        ctx: *const hrx.Context,
        freq: i64,
        univ_b4_dir: []const u8,
        gguf_path: [*:0]const u8,
        engram_path: ?[*:0]const u8,
        default_max_ctx: usize,
    ) !*Qwen4MtpEngine {
        const t_load0 = nowUs(freq);
        const eng = try a.create(Qwen4MtpEngine);
        errdefer a.destroy(eng);

        const max_ctx = readEnvUsize("ZIG_XDNA_CTX", default_max_ctx);
        eng.a = a;
        eng.ctx = ctx;
        eng.freq = freq;
        eng.max_ctx = max_ctx;
        eng.pending_h = @splat(0.0);
        eng.fed_ids = .empty;
        eng.kv_resident_ids = .empty;
        for (&eng.prefix_slots) |*sl| sl.* = .{};
        eng.prefix_clock = 0;
        eng.recent_tokens = @splat(.empty);
        eng.recent_head = 0;
        eng.last_pred_tok = 0;
        eng.has_last_pred_tok = false;
        eng.lm_npu_chunks = readEnvUsize("ZIG_XDNA_LM_NPU_CHUNKS", 10);
        eng.sampling = .{};
        eng.prng = std.Random.DefaultPrng.init(0x5A16_7D4A_1234_5678);
        eng.suffix_idx = try SuffixIndex.init(a);
        errdefer eng.suffix_idx.deinit();
        eng.use_suffix_draft = readEnvUsize("ZIG_XDNA_SUFFIX_DRAFT", 1) != 0;
        eng.spec_adapt = .{
            .enabled = readEnvUsize("ZIG_XDNA_SPEC_ADAPT", 1) != 0,
        };
        eng.mtp_gate_enabled = readEnvUsize("ZIG_XDNA_MTP_GATE", 1) != 0;
        eng.mtp_gate_thresh = @as(f32, @floatFromInt(@min(100, readEnvUsize("ZIG_XDNA_MTP_GATE_PCT", 55)))) / 100.0;
        eng.snap3_enabled = readEnvUsize("ZIG_XDNA_SNAP3", 1) != 0;
        eng.lw_evict = readEnvUsize("ZIG_XDNA_CACHE_EVICT", 2) >= 2;
        eng.eos_guard = readEnvUsize("ZIG_XDNA_EOS_GUARD", 1) != 0;
        eng.think_answer_room = readEnvUsize("ZIG_XDNA_THINK_ROOM", 1) != 0;
        eng.vk_decode = (comptime hrx.is_supported) and readEnvUsize("ZIG_XDNA_VK_DECODE", 0) != 0;
        eng.gather_early = readEnvUsize("ZIG_XDNA_GATHER_EARLY", 1) != 0;
        eng.moe_cache_fhandle = null;
        eng.moe_cache_mhandle = null;
        eng.moe_cache_mmap = null;
        eng.cur_kv_base = 0;
        eng.use_conc_mtp = readEnvUsize("ZIG_XDNA_CONC_MTP", 1) != 0;
        for (&eng.conc_slots, 0..) |*cs, si| {
            const s_ctx = max_ctx / MAX_CONC_SLOTS;
            cs.* = .{
                .kv_base = si * s_ctx,
                .slot_max_ctx = s_ctx,
            };
        }
        eng.has_b16 = false;
        eng.has_b16_out = false;
        eng.vk_enabled = false;
        eng.vk = .{};
        eng.vk_pf = .{};
        eng.vk_qkv_pct = 0;
        eng.vk_out_pct = 0;
        eng.vk_moe_pct = 0;
        eng.is_xdna = xfmt.isXdnaFile(gguf_path);
        eng.emb_f16 = null;
        eng.emb_fh = null;
        eng.emb_file_off = 0;
        eng.dense_q8 = readEnvUsize("ZIG_XDNA_DENSE_Q8", 1) != 0;
        eng.kv_mode = kv_cache.resolveKvQuantModeForModel(.f16);
        eng.kv_k = &.{};
        eng.kv_v = &.{};
        eng.kv_k_q8 = &.{};
        eng.kv_k_sc = &.{};
        eng.kv_v_q8 = &.{};
        eng.kv_v_sc = &.{};
        eng.session_dir_buf = @splat(0);
        eng.session_dir_len = 0;
        eng.dcbox_min_ctx = readEnvUsize("TRIHELIX_DCBOX_MIN_CTX", 32768);
        eng.dc_boxes = &.{};
        eng.dc_boxes_built = @splat(0);
        eng.dc_boxes_kv_base = @splat(std.math.maxInt(usize));
        eng.lm_head_q8p = &.{};
        eng.dflash = null;
        eng.dflash_state = try df2.DFlash2State.init(a);
        errdefer eng.dflash_state.deinit(a);
        eng.dflash_taps = @splat(@splat(0.0));

        if (comptime hrx.is_supported) {
            if (readEnvUsize("ZIG_XDNA_VK_PREFILL", 1) != 0 or eng.vk_decode) {
                if (vk_gpu.VkContext.init(a)) |vk_ctx| {
                    eng.vk = vk_ctx;
                    if (VkPrefillScratch.init(&eng.vk)) |vpf| {
                        eng.vk_pf = vpf;
                        eng.vk_enabled = true;
                        eng.vk_qkv_pct = @min(100, readEnvUsize("ZIG_XDNA_VK_QKV_PCT", 88));
                        eng.vk_out_pct = @min(100, readEnvUsize("ZIG_XDNA_VK_OUT_PCT", 88));
                        const raw_vk_moe = @min(100, readEnvUsize("ZIG_XDNA_VK_MOE_PCT", 72));
                        eng.vk_moe_pct = if (eng.vk_decode) @max(raw_vk_moe, 72) else raw_vk_moe;
                        printf("  [vk-prefill] Enabled Tri-Engine GPU ({s}, ext_host={}, QKV={d}%% Out={d}%% MoE={d}%%, vk_decode={})\n", .{
                            eng.vk.deviceName(), eng.vk.has_ext_host, eng.vk_qkv_pct, eng.vk_out_pct, eng.vk_moe_pct, eng.vk_decode,
                        });
                    } else |_| {
                        eng.vk.deinit();
                    }
                } else |_| {}
            }
        }

        if (eng.is_xdna) {
            eng.xdna = try xfmt.XdnaFile.openMmap(a, gguf_path);
        } else {
            eng.gf = try gguf.GgufFile.openWithMeta(a, gguf_path);
        }
        errdefer {
            if (eng.is_xdna) eng.xdna.close() else eng.gf.close();
        }

        if (eng.is_xdna) {
            eng.rms_eps = eng.xdna.getF32("rms_eps") orelse 1e-6;
            eng.rope_theta = eng.xdna.getF32("rope_theta") orelse 10_000_000.0;
            eng.n_rot = eng.xdna.getU32("n_rot") orelse 64;
            const bos_id = eng.xdna.getU32("bos_id") orelse 248044;
            const eos_id = eng.xdna.getU32("eos_id") orelse 248046;
            const tv_v = eng.xdna.findTensor("tok.vocab") orelse return error.MissingTokenizer;
            const tv_m = eng.xdna.findTensor("tok.merges") orelse return error.MissingTokenizer;
            eng.tok = try tok_mod.Tokenizer.loadFromBlobs(a, bos_id, eos_id, tv_v.data, tv_m.data);
            const tv_emb = eng.xdna.findTensor("token_embd.f16") orelse return error.MissingEmbeddings;
            eng.emb_f16 = @ptrCast(@alignCast(tv_emb.data.ptr));
            eng.emb_file_off = tv_emb.entry.data_offset;
        } else {
            eng.rms_eps = eng.gf.getF32("qwen4exp.attention.layer_norm_rms_epsilon") orelse 1e-6;
            eng.rope_theta = eng.gf.getF32("qwen4exp.rope.freq_base") orelse 10_000_000.0;
            eng.n_rot = eng.gf.getU32("qwen4exp.rope.dimension_count") orelse 64;
            eng.tok = try tok_mod.Tokenizer.loadFromGguf(a, &eng.gf);
        }
        errdefer eng.tok.deinit();
        eng.vocab_size = eng.tok.vocab_size;

        eng.n_threads = readEnvUsize("ZIG_XDNA_THREADS", 16);
        const mtp_k_req: usize = @min(readEnvUsize("ZIG_XDNA_MTP_K", 1), 3);
        eng.moe_npu_req = readEnvUsize("ZIG_XDNA_MTP_MOE_NPU", 0);
        eng.hc_int4 = readEnvUsize("ZIG_XDNA_HC_INT4", if (eng.is_xdna) 0 else 1) != 0;
        eng.qkv_mode = readEnvUsize("ZIG_XDNA_QKV_MODE", 2);
        eng.pool = .{};
        eng.pool.init(eng.n_threads);
        errdefer eng.pool.deinit();

        // 1. Load ONE Universal B=4 Single-PDI executable (`universal_int4_b4.xclbin`, pdi_ordinal=0)
        var xb: [512]u8 = @splat(0);
        const xs = try std.fmt.bufPrint(xb[0..511], "{s}\\universal_int4_b4.xclbin", .{univ_b4_dir});
        xb[xs.len] = 0;
        const xcl = try readFileAll(a, @ptrCast(&xb));
        defer a.free(xcl);

        const role_names = [5][]const u8{
            "gdn_qkvz",
            "proj_6144x2048",
            "proj_4096x2048",
            "moe_single_gu",
            "moe_shared_down",
        };
        const ep_names = [5][*:0]const u8{ "b4_12k", "b4_6k", "b4_4k", "b4_sgu", "b4_dn" };
        var txns: [5][]u8 = undefined;
        var specs: [5]hrx.MultiExecutable.EntrySpec = undefined;
        for (0..5) |i| {
            var bb: [512]u8 = @splat(0);
            const bs = try std.fmt.bufPrint(bb[0..511], "{s}\\txn_b4_{s}.bin", .{ univ_b4_dir, role_names[i] });
            bb[bs.len] = 0;
            txns[i] = try readFileAll(a, @ptrCast(&bb));
            specs[i] = .{ .name = ep_names[i], .txn = txns[i] };
        }
        defer for (txns) |t| a.free(t);

        eng.mexe = try ctx.loadMultiExecutable(xcl, &specs);
        errdefer eng.mexe.deinit();
        eng.exe_12288 = eng.mexe.entry(0);
        eng.exe_6144 = eng.mexe.entry(1);
        eng.exe_4096 = eng.mexe.entry(2);
        eng.exe_sgu = eng.mexe.entry(3);

        // 1b. Optional compute-bound B=16 INT4xINT8 AIE2P mmul<4,16,8> Universal Single-PDI (`universal_int4_b16.xclbin`)
        {
            var b16_dir_buf: [512]u8 = @splat(0);
            var b16_dir_slice: ?[]const u8 = null;
            if (comptime hrx.is_supported) {
                if (hrx.getEnvCompat("TRIHELIX_UNIV_B16_DIR", &b16_dir_buf)) |s| {
                    b16_dir_buf[s.len] = 0;
                    b16_dir_slice = b16_dir_buf[0..s.len];
                }
            }
            var fallback_cands: [3][512]u8 = undefined;
            var fallback_slices: [3][]const u8 = undefined;
            var n_fb: usize = 0;
            if (b16_dir_slice) |s| {
                fallback_slices[0] = s;
                n_fb = 1;
            } else {
                if (std.mem.endsWith(u8, univ_b4_dir, "-b4")) {
                    const base = univ_b4_dir[0 .. univ_b4_dir.len - 3];
                    if (std.fmt.bufPrint(&fallback_cands[n_fb], "{s}-b16", .{base})) |s| {
                        fallback_slices[n_fb] = s;
                        n_fb += 1;
                    } else |_| {}
                }
                for ([_][]const u8{ "kernels-b16", "qwen4-npu-build-univ-b16" }) |sub| {
                    if (std.fmt.bufPrint(&fallback_cands[n_fb], "{s}{c}..{c}{s}", .{ univ_b4_dir, hrx.path_sep, hrx.path_sep, sub })) |s| {
                        fallback_slices[n_fb] = s;
                        n_fb += 1;
                    } else |_| {}
                }
            }
            for (fallback_slices[0..n_fb]) |b16_dir| {
                var xb16: [512]u8 = @splat(0);
                if (std.fmt.bufPrint(xb16[0..511], "{s}{c}universal_int4_b16.xclbin", .{ b16_dir, hrx.path_sep })) |xs16| {
                    xb16[xs16.len] = 0;
                    if (readFileAll(a, @ptrCast(&xb16))) |xcl16| {
                        defer a.free(xcl16);
                        var bb0: [512]u8 = @splat(0);
                        var bb1: [512]u8 = @splat(0);
                        var bb2: [512]u8 = @splat(0);
                        const bs0 = std.fmt.bufPrint(bb0[0..511], "{s}{c}txn_b16_gdn_qkvz.bin", .{ b16_dir, hrx.path_sep }) catch "";
                        const bs1 = std.fmt.bufPrint(bb1[0..511], "{s}{c}txn_b16_moe_gate_up_and_full_qgkv.bin", .{ b16_dir, hrx.path_sep }) catch "";
                        const bs2 = std.fmt.bufPrint(bb2[0..511], "{s}{c}txn_b16_attn_gdn_out.bin", .{ b16_dir, hrx.path_sep }) catch "";
                        bb0[bs0.len] = 0;
                        bb1[bs1.len] = 0;
                        bb2[bs2.len] = 0;
                        if (readFileAll(a, @ptrCast(&bb0))) |t0_b| {
                            defer a.free(t0_b);
                            if (readFileAll(a, @ptrCast(&bb1))) |t1_b| {
                                defer a.free(t1_b);
                                const t2_opt: ?[]u8 = readFileAll(a, @ptrCast(&bb2)) catch null;
                                defer if (t2_opt) |t2_b| a.free(t2_b);
                                if (t2_opt) |t2_b| {
                                    const sp16_3 = [3]hrx.MultiExecutable.EntrySpec{
                                        .{ .name = "b16_12k", .txn = t0_b },
                                        .{ .name = "b16_9k", .txn = t1_b },
                                        .{ .name = "b16_out", .txn = t2_b },
                                    };
                                    if (ctx.loadMultiExecutable(xcl16, &sp16_3)) |me16| {
                                        eng.mexe_b16 = me16;
                                        eng.exe_b16_12k = eng.mexe_b16.entry(0);
                                        eng.exe_b16_9k = eng.mexe_b16.entry(1);
                                        eng.exe_b16_out = eng.mexe_b16.entry(2);
                                        eng.bo_b16 = try ctx.allocBuffer(PF_B16_SLOTS * B16_SLOT_BYTES);
                                        eng.bo_c16 = try ctx.allocBuffer(PF_B16_SLOTS * C16_SLOT_BYTES_12K);
                                        eng.has_b16 = true;
                                        eng.has_b16_out = true;
                                        break;
                                    } else |_| {}
                                } else {
                                    const sp16 = [2]hrx.MultiExecutable.EntrySpec{
                                        .{ .name = "b16_12k", .txn = t0_b },
                                        .{ .name = "b16_9k", .txn = t1_b },
                                    };
                                    if (ctx.loadMultiExecutable(xcl16, &sp16)) |me16| {
                                        eng.mexe_b16 = me16;
                                        eng.exe_b16_12k = eng.mexe_b16.entry(0);
                                        eng.exe_b16_9k = eng.mexe_b16.entry(1);
                                        eng.bo_b16 = try ctx.allocBuffer(PF_B16_SLOTS * B16_SLOT_BYTES);
                                        eng.bo_c16 = try ctx.allocBuffer(PF_B16_SLOTS * C16_SLOT_BYTES_12K);
                                        eng.has_b16 = true;
                                        break;
                                    } else |_| {}
                                }
                            } else |_| {}
                        } else |_| {}
                    } else |_| {}
                } else |_| {}
            }
        }

        // 2. Load PLE / Engram metadata + blk.1 weights + zero-syscall MapViewOfFile on 21.76 GB Q8_0 file
        eng.ple = .{};
        errdefer eng.ple.deinit(a);
        const has_ple = if (eng.is_xdna) ((eng.xdna.getU32("has_ple") orelse 0) != 0) else (eng.gf.getKv("qwen4exp.ple.layer_multipliers") != null);
        if (has_ple) {
            eng.ple.active = true;
            if (eng.is_xdna) {
                eng.ple.eos_id = eng.xdna.getU32("ple_eos_id") orelse 248044;
                if (eng.xdna.findTensor("ple.meta")) |tv_pm| {
                    var pm: [35]u64 = @splat(0);
                    @memcpy(std.mem.sliceAsBytes(&pm), tv_pm.data[0..@min(tv_pm.data.len, 35 * 8)]);
                    for (0..3) |i| eng.ple.mults[i] = pm[i];
                    for (0..16) |i| eng.ple.offsets[i] = pm[3 + i];
                    for (0..16) |i| eng.ple.vocabs[i] = pm[19 + i];
                }
                eng.ple.ple_key_q8 = try dupXdnaBytes(a, &eng.xdna, "ple.key.q8");
                eng.ple.ple_value_q8 = try dupXdnaBytes(a, &eng.xdna, "ple.value.q8");
                try copyXdnaF32(&eng.xdna, "ple.norm_key", &eng.ple.norm_key);
                try copyXdnaF32(&eng.xdna, "ple.norm_query", &eng.ple.norm_query);
                try copyXdnaF32(&eng.xdna, "ple.norm_conv", &eng.ple.norm_conv);
                try copyXdnaF32(&eng.xdna, "ple.conv_w", &eng.ple.conv_w);
            } else {
                eng.ple.eos_id = eng.gf.getU32("qwen4exp.ple.eos_token_id") orelse 248044;
                if (eng.gf.getKv("qwen4exp.ple.layer_multipliers")) |mkv| switch (mkv) {
                    .u64_arr => |arr| for (0..@min(3, arr.len)) |i| {
                        eng.ple.mults[i] = arr[i];
                    },
                    else => {},
                };
                if (eng.gf.getKv("qwen4exp.ple.head_offsets")) |okv| switch (okv) {
                    .u64_arr => |arr| for (0..@min(16, arr.len)) |i| {
                        eng.ple.offsets[i] = arr[i];
                    },
                    else => {},
                };
                if (eng.gf.getKv("qwen4exp.ple.head_vocab_sizes")) |vkv| switch (vkv) {
                    .u64_arr => |arr| for (0..@min(16, arr.len)) |i| {
                        eng.ple.vocabs[i] = arr[i];
                    },
                    else => {},
                };
                const ple_raw = try a.alloc(u8, HC_DIM * HIDDEN * 2);
                defer a.free(ple_raw);
                eng.ple.ple_key_q8 = try loadTensorAsQ8(a, &eng.gf, "blk.1.ple_key.weight", HC_DIM, HIDDEN);
                eng.ple.ple_value_q8 = try loadTensorAsQ8(a, &eng.gf, "blk.1.ple_value.weight", HIDDEN, HIDDEN);
                try eng.gf.readRowsF32(eng.gf.findTensor("blk.1.ple_norm_key.weight").?, 0, 1, ple_raw, &eng.ple.norm_key);
                try eng.gf.readRowsF32(eng.gf.findTensor("blk.1.ple_norm_query.weight").?, 0, 1, ple_raw, &eng.ple.norm_query);
                try eng.gf.readRowsF32(eng.gf.findTensor("blk.1.ple_norm_conv.weight").?, 0, 1, ple_raw, &eng.ple.norm_conv);
                try eng.gf.readRowsF32(eng.gf.findTensor("blk.1.ple_conv1d.weight").?, 0, HC_DIM, ple_raw, &eng.ple.conv_w);
            }
            eng.ple.conv_hist = try a.alloc(f32, 9 * HC_DIM);
            @memset(eng.ple.conv_hist, 0.0);

            if (engram_path) |ep| {
                try eng.ple.openEngram(a, ep);
            }
        }

        // 3. Stream & repack all 40 layers (or zero-repack from `.xdna` v1 / MapViewOfFile MoE pack cache!)
        const gu_bytes = (N_EXP + 1) * 2 * EXP_SLAB_BYTES;
        const dn_bytes = N_EXP * EXP_SLAB_BYTES;
        const has_mtp_u32: u32 = if (mtp_k_req == 0)
            0
        else if (eng.is_xdna)
            (eng.xdna.getU32("has_mtp") orelse 0)
        else if (eng.gf.findTensor("blk.40.nextn.eh_proj.weight") != null)
            1
        else
            0;
        const expected_cache_sz: usize = PACK_CACHE_HDR_BYTES + (@as(usize, N_LAYERS) + has_mtp_u32) * (gu_bytes + dn_bytes);
        var pack_cache_path_buf: [512]u8 = @splat(0);
        var pack_cache_path: ?[:0]const u8 = null;
        var moe_cache_hit = false;
        if (comptime hrx.is_supported) {
            if (!eng.is_xdna and eng.moe_npu_req == 0) {
                if (hrx.getEnvCompat("TRIHELIX_PACK_CACHE", &pack_cache_path_buf)) |pc_s| {
                    pack_cache_path_buf[pc_s.len] = 0;
                    pack_cache_path = pack_cache_path_buf[0..pc_s.len :0];
                    const fh = win.CreateFileA(pack_cache_path.?.ptr, win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
                    if (@intFromPtr(fh) != win.INVALID_HANDLE_VALUE) {
                        var fsz: i64 = 0;
                        if (win.GetFileSizeEx(fh, &fsz) != 0 and fsz == @as(i64, @intCast(expected_cache_sz))) {
                            if (win.CreateFileMappingA(fh, null, win.PAGE_READONLY, 0, 0, null)) |mh| {
                                if (win.MapViewOfFile(mh, win.FILE_MAP_READ, 0, 0, 0)) |vp| {
                                    const hdr: *const PackCacheHeader = @ptrCast(@alignCast(vp));
                                    if (std.mem.eql(u8, &hdr.magic, "ZXDNM008") and hdr.version == 1 and
                                        hdr.n_layers == N_LAYERS and hdr.has_mtp == has_mtp_u32 and
                                        hdr.gu_bytes == gu_bytes and hdr.dn_bytes == dn_bytes and hdr.vocab_size == eng.vocab_size)
                                    {
                                        eng.moe_cache_fhandle = fh;
                                        eng.moe_cache_mhandle = mh;
                                        eng.moe_cache_mmap = @ptrCast(vp);
                                        moe_cache_hit = true;
                                    } else {
                                        _ = win.UnmapViewOfFile(vp);
                                        _ = win.CloseHandle(mh);
                                        _ = win.CloseHandle(fh);
                                    }
                                } else {
                                    _ = win.CloseHandle(mh);
                                    _ = win.CloseHandle(fh);
                                }
                            } else {
                                _ = win.CloseHandle(fh);
                            }
                        } else {
                            _ = win.CloseHandle(fh);
                        }
                    }
                }
            }
        }
        printf("Loading Qwen4-35B-A3B v0.13.4 ({s}, 40L + blk.40 MTP, B=4/B=16 Universal Single-PDI + Engram, ctx={d}, pack_cache={s})...\n", .{
            if (eng.is_xdna) ".xdna v1 ZERO-REPACK" else "GGUF",
            max_ctx,
            if (eng.is_xdna) "NATIVE-XDNA" else if (moe_cache_hit) "HIT-MMAP" else if (pack_cache_path != null) "BUILD" else "off",
        });
        eng.layers = try a.alloc(Qwen4Layer, N_LAYERS);
        var loaded_layers: usize = 0;
        errdefer {
            for (eng.layers[0..loaded_layers]) |*lw| lw.deinit(a);
            a.free(eng.layers);
        }

        eng.raw_scratch = try a.alloc(u8, 256 * 8192 * 4);
        errdefer a.free(eng.raw_scratch);
        const need_gguf_exp_buf = !eng.is_xdna and !moe_cache_hit;
        const exp_raw_buf: []u8 = if (!need_gguf_exp_buf) &.{} else try a.alloc(u8, 540 * 1024 * 1024);
        defer if (need_gguf_exp_buf) a.free(exp_raw_buf);
        const f32_tile = try a.alloc(f32, 65536);
        defer a.free(f32_tile);

        var nb: [128]u8 = undefined;
        var nb2: [128]u8 = undefined;
        var moe_npu_bos_ok: usize = 0;
        for (0..N_LAYERS) |l| {
            const is_full = ((l + 1) % 4 == 0);
            const out_bytes = iron.matrixBytes(HIDDEN, 4096);
            const bo_out_opt: ?hrx.Buffer = if (eng.has_b16_out) (ctx.allocBuffer(out_bytes) catch null) else null;
            const out_slice: []u8 = if (bo_out_opt) |b| b.bytes() else try a.alloc(u8, out_bytes);

            if (eng.is_xdna) {
                const tv_gu = eng.xdna.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.exp_gu.iron", .{l}) catch unreachable) orelse return error.TensorNotFound;
                const tv_dn = eng.xdna.findTensor(std.fmt.bufPrint(&nb2, "blk.{d}.exp_dn.iron", .{l}) catch unreachable) orelse return error.TensorNotFound;
                var bo_gu_opt: ?hrx.Buffer = null;
                var va_base_opt: ?*anyopaque = null;
                var gu_sl: []u8 = @constCast(tv_gu.data);
                var dn_sl: []u8 = @constCast(tv_dn.data);
                var is_mmap_moe = true;
                var vk_moe_imp: vk_gpu.VkBufferObj = .{};
                var vk_moe_dn_a: u64 = 0;

                if (eng.moe_npu_req > 0) {
                    if (ctx.allocBuffer(gu_bytes)) |bo| {
                        bo_gu_opt = bo;
                        @memcpy(bo_gu_opt.?.bytes(), tv_gu.data);
                        try bo_gu_opt.?.flush();
                        gu_sl = bo_gu_opt.?.bytes();
                        moe_npu_bos_ok += 1;
                    } else |_| {}
                } else if (comptime hrx.is_supported) {
                    // Direct ReadFile -> VirtualAlloc (+ optional zero-copy Vulkan import): zero mmap page-table churn, keeps Engram hot at 0.7ms!
                    const want_vk_moe = (eng.vk_enabled and eng.vk_moe_pct > 0);
                    const pin_moe = want_vk_moe or (readEnvUsize("ZIG_XDNA_PIN_MOE", 1) != 0);
                    if (pin_moe and eng.xdna.fhandle != null) {
                        const tot_moe = gu_bytes + dn_bytes;
                        if (win.VirtualAlloc(null, tot_moe, win.MEM_COMMIT | win.MEM_RESERVE, win.PAGE_READWRITE)) |vp| {
                            const dst_p: [*]u8 = @ptrCast(vp);
                            const fh = eng.xdna.fhandle.?;
                            if (tv_dn.entry.data_offset == tv_gu.entry.data_offset + gu_bytes) {
                                try readWinExactAt(fh, tv_gu.entry.data_offset, dst_p[0..tot_moe]);
                            } else {
                                try readWinExactAt(fh, tv_gu.entry.data_offset, dst_p[0..gu_bytes]);
                                try readWinExactAt(fh, tv_dn.entry.data_offset, dst_p[gu_bytes..tot_moe]);
                            }
                            if (want_vk_moe) {
                                if (eng.vk.tryImportHostMemory(dst_p, tot_moe)) |imp| {
                                    va_base_opt = vp;
                                    gu_sl = dst_p[0..gu_bytes];
                                    dn_sl = dst_p[gu_bytes..tot_moe];
                                    is_mmap_moe = false;
                                    vk_moe_imp = imp;
                                    vk_moe_dn_a = imp.gpu_addr + gu_bytes;
                                } else {
                                    _ = win.VirtualFree(vp, 0, win.MEM_RELEASE);
                                }
                            } else {
                                va_base_opt = vp;
                                gu_sl = dst_p[0..gu_bytes];
                                dn_sl = dst_p[gu_bytes..tot_moe];
                                is_mmap_moe = false;
                            }
                        }
                    }
                }
                const tv_had = eng.xdna.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_dn.q8p", .{l}) catch unreachable) orelse return error.TensorNotFound;
                const tv_hau = eng.xdna.findTensor(std.fmt.bufPrint(&nb2, "blk.{d}.hc_attn_up.q8p", .{l}) catch unreachable) orelse return error.TensorNotFound;
                const hc_attn_w = try HcWeights.loadFromPlanarQ8(a, tv_had.data, tv_hau.data, eng.hc_int4);
                errdefer {
                    var tmp_hc = hc_attn_w;
                    tmp_hc.deinit(a);
                }
                const tv_hfd = eng.xdna.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_dn.q8p", .{l}) catch unreachable) orelse return error.TensorNotFound;
                const tv_hfu = eng.xdna.findTensor(std.fmt.bufPrint(&nb2, "blk.{d}.hc_ffn_up.q8p", .{l}) catch unreachable) orelse return error.TensorNotFound;
                const hc_ffn_w = try HcWeights.loadFromPlanarQ8(a, tv_hfd.data, tv_hfu.data, eng.hc_int4);

                var lw = Qwen4Layer{
                    .is_full = is_full,
                    .hc_attn_norm = undefined,
                    .hc_attn = hc_attn_w,
                    .hc_ffn_norm = undefined,
                    .hc_ffn = hc_ffn_w,
                    .bo_qkv = undefined,
                    .bo_out = bo_out_opt,
                    .out_iron = out_slice,
                    .router_q8 = try dupXdnaBytes(a, &eng.xdna, std.fmt.bufPrint(&nb, "blk.{d}.router.q8p", .{l}) catch unreachable),
                    .shexp_gate_inp = undefined,
                    .shexp_down_q8 = try dupXdnaBytes(a, &eng.xdna, std.fmt.bufPrint(&nb, "blk.{d}.shexp_dn.q8p", .{l}) catch unreachable),
                    .bo_exp_gu = bo_gu_opt,
                    .exp_gu_iron = gu_sl,
                    .exp_dn_iron = dn_sl,
                    .exp_is_mmap = is_mmap_moe,
                    .exp_va_base = va_base_opt,
                    .vk_moe = vk_moe_imp,
                    .vk_moe_dn_addr = vk_moe_dn_a,
                };
                try copyXdnaF32(&eng.xdna, std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_norm", .{l}) catch unreachable, &lw.hc_attn_norm);
                try copyXdnaF32(&eng.xdna, std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_norm", .{l}) catch unreachable, &lw.hc_ffn_norm);
                try copyXdnaF32(&eng.xdna, std.fmt.bufPrint(&nb, "blk.{d}.shexp_gate_inp", .{l}) catch unreachable, &lw.shexp_gate_inp);

                const tv_qkv = eng.xdna.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.qkv.iron", .{l}) catch unreachable) orelse return error.TensorNotFound;
                lw.bo_qkv = try ctx.allocBuffer(tv_qkv.data.len);
                @memcpy(lw.bo_qkv.bytes(), tv_qkv.data);
                try lw.bo_qkv.flush();
                if (eng.dense_q8) {
                    if (eng.xdna.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.qkv.lo.iron", .{l}) catch unreachable)) |tv_qlo| {
                        lw.qkv_lo_iron = try a.alloc(u8, tv_qlo.data.len);
                        @memcpy(lw.qkv_lo_iron, tv_qlo.data);
                    }
                }

                const tv_out = eng.xdna.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.out.iron", .{l}) catch unreachable) orelse return error.TensorNotFound;
                @memcpy(lw.out_iron, tv_out.data);
                if (lw.bo_out) |*bo| try bo.flush();
                if (eng.dense_q8) {
                    if (eng.xdna.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.out.lo.iron", .{l}) catch unreachable)) |tv_olo| {
                        lw.out_lo_iron = try a.alloc(u8, tv_olo.data.len);
                        @memcpy(lw.out_lo_iron, tv_olo.data);
                    }
                }

                if (eng.xdna.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.router.f32", .{l}) catch unreachable)) |tv_rf| {
                    if (tv_rf.data.len == N_EXP * HIDDEN * 4) {
                        lw.router_f32 = try a.alloc(f32, N_EXP * HIDDEN);
                        @memcpy(std.mem.sliceAsBytes(lw.router_f32), tv_rf.data);
                    }
                }
                if (eng.xdna.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.shexp_gu.q8p", .{l}) catch unreachable)) |tv_sgu| {
                    lw.shexp_gu_q8 = try a.alloc(u8, tv_sgu.data.len);
                    @memcpy(lw.shexp_gu_q8, tv_sgu.data);
                }
                if (eng.xdna.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.exp_rot.f32", .{l}) catch unreachable)) |tv_rot| {
                    if (tv_rot.data.len == 5632 * 4) {
                        const rp = try a.create([5632]f32);
                        @memcpy(std.mem.sliceAsBytes(rp[0..]), tv_rot.data);
                        lw.exp_rot = rp;
                    }
                }

                if (is_full) {
                    try copyXdnaF32(&eng.xdna, std.fmt.bufPrint(&nb, "blk.{d}.q_norm", .{l}) catch unreachable, &lw.q_norm);
                    try copyXdnaF32(&eng.xdna, std.fmt.bufPrint(&nb, "blk.{d}.k_norm", .{l}) catch unreachable, &lw.k_norm);
                } else {
                    lw.ssm_ba_q8 = try dupXdnaBytes(a, &eng.xdna, std.fmt.bufPrint(&nb, "blk.{d}.ssm_ba.q8", .{l}) catch unreachable);
                    lw.ssm_conv_w = try a.alloc(f32, 8192 * 4);
                    try copyXdnaF32(&eng.xdna, std.fmt.bufPrint(&nb, "blk.{d}.ssm_conv_w", .{l}) catch unreachable, lw.ssm_conv_w);
                    try copyXdnaF32(&eng.xdna, std.fmt.bufPrint(&nb, "blk.{d}.ssm_dt", .{l}) catch unreachable, &lw.ssm_dt);
                    try copyXdnaF32(&eng.xdna, std.fmt.bufPrint(&nb, "blk.{d}.ssm_a", .{l}) catch unreachable, &lw.ssm_a);
                    try copyXdnaF32(&eng.xdna, std.fmt.bufPrint(&nb, "blk.{d}.ssm_norm", .{l}) catch unreachable, &lw.ssm_norm);
                }
                eng.layers[l] = lw;
                loaded_layers += 1;
                continue;
            }

            var bo_gu_opt: ?hrx.Buffer = null;
            if (!moe_cache_hit and eng.moe_npu_req > 0) {
                if (ctx.allocBuffer(gu_bytes)) |bo| {
                    bo_gu_opt = bo;
                    moe_npu_bos_ok += 1;
                } else |_| {}
            }
            const layer_cache_off = PACK_CACHE_HDR_BYTES + l * (gu_bytes + dn_bytes);
            const gu_slice = if (moe_cache_hit)
                eng.moe_cache_mmap.?[layer_cache_off .. layer_cache_off + gu_bytes]
            else if (bo_gu_opt) |*bo|
                bo.bytes()
            else
                try a.alloc(u8, gu_bytes);
            const dn_slice = if (moe_cache_hit)
                eng.moe_cache_mmap.?[layer_cache_off + gu_bytes .. layer_cache_off + gu_bytes + dn_bytes]
            else
                try a.alloc(u8, dn_bytes);
            var lw = Qwen4Layer{
                .is_full = is_full,
                .hc_attn_norm = undefined,
                .hc_attn = try HcWeights.load(
                    a, &eng.gf,
                    std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_down_inject.weight", .{l}) catch unreachable,
                    std.fmt.bufPrint(&nb2, "blk.{d}.hc_attn_up.weight", .{l}) catch unreachable,
                    true, eng.hc_int4, eng.raw_scratch, f32_tile,
                ),
                .hc_ffn_norm = undefined,
                .hc_ffn = try HcWeights.load(
                    a, &eng.gf,
                    std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_down_inject.weight", .{l}) catch unreachable,
                    std.fmt.bufPrint(&nb2, "blk.{d}.hc_ffn_up.weight", .{l}) catch unreachable,
                    true, eng.hc_int4, eng.raw_scratch, f32_tile,
                ),
                .bo_qkv = undefined,
                .bo_out = bo_out_opt,
                .out_iron = out_slice,
                .router_q8 = try loadTensorAsQ8Planar(a, &eng.gf, std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp.weight", .{l}) catch unreachable, N_EXP, HIDDEN),
                .shexp_gate_inp = undefined,
                .shexp_down_q8 = try loadTensorAsQ8Planar(a, &eng.gf, std.fmt.bufPrint(&nb, "blk.{d}.ffn_down_shexp.weight", .{l}) catch unreachable, HIDDEN, EXP_FF),
                .bo_exp_gu = bo_gu_opt,
                .exp_gu_iron = gu_slice,
                .exp_dn_iron = dn_slice,
                .exp_is_mmap = moe_cache_hit,
            };
            try eng.gf.readRowsF32(eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_norm.weight", .{l}) catch unreachable).?, 0, 1, eng.raw_scratch, &lw.hc_attn_norm);
            try eng.gf.readRowsF32(eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_norm.weight", .{l}) catch unreachable).?, 0, 1, eng.raw_scratch, &lw.hc_ffn_norm);
            try eng.gf.readRowsF32(eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}) catch unreachable).?, 0, 1, eng.raw_scratch, &lw.shexp_gate_inp);

            if (is_full) {
                lw.bo_qkv = try ctx.allocBuffer(iron.matrixBytes(9216, HIDDEN));
                const qb = iron.matrixBytes(8192, HIDDEN);
                const kb = iron.matrixBytes(512, HIDDEN);
                try packGgufRowsToIron(&eng.gf, eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_q.weight", .{l}) catch unreachable).?, 0, 8192, HIDDEN, 8, eng.raw_scratch, f32_tile, lw.bo_qkv.bytes()[0..qb]);
                try packGgufRowsToIron(&eng.gf, eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_k.weight", .{l}) catch unreachable).?, 0, 512, HIDDEN, 8, eng.raw_scratch, f32_tile, lw.bo_qkv.bytes()[qb .. qb + kb]);
                try packGgufRowsToIron(&eng.gf, eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_v.weight", .{l}) catch unreachable).?, 0, 512, HIDDEN, 8, eng.raw_scratch, f32_tile, lw.bo_qkv.bytes()[qb + kb ..]);
                try lw.bo_qkv.flush();
                try packGgufRowsToIron(&eng.gf, eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_output.weight", .{l}) catch unreachable).?, 0, HIDDEN, 4096, 4, eng.raw_scratch, f32_tile, lw.out_iron);
                if (lw.bo_out) |*bo| try bo.flush();
                try eng.gf.readRowsF32(eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_q_norm.weight", .{l}) catch unreachable).?, 0, 1, eng.raw_scratch, &lw.q_norm);
                try eng.gf.readRowsF32(eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_k_norm.weight", .{l}) catch unreachable).?, 0, 1, eng.raw_scratch, &lw.k_norm);
            } else {
                lw.bo_qkv = try ctx.allocBuffer(iron.matrixBytes(12288, HIDDEN));
                try packGgufRowsToIron(&eng.gf, eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_qkv_gate.weight", .{l}) catch unreachable).?, 0, 12288, HIDDEN, 8, eng.raw_scratch, f32_tile, lw.bo_qkv.bytes());
                try lw.bo_qkv.flush();
                try packGgufRowsToIron(&eng.gf, eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ssm_out.weight", .{l}) catch unreachable).?, 0, HIDDEN, 4096, 4, eng.raw_scratch, f32_tile, lw.out_iron);
                if (lw.bo_out) |*bo| try bo.flush();

                lw.ssm_ba_q8 = try loadTensorAsQ8(a, &eng.gf, std.fmt.bufPrint(&nb, "blk.{d}.ssm_beta_alpha.weight", .{l}) catch unreachable, 64, HIDDEN);
                lw.ssm_conv_w = try a.alloc(f32, 8192 * 4);
                try eng.gf.readRowsF32(eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ssm_conv1d.weight", .{l}) catch unreachable).?, 0, 8192, eng.raw_scratch, lw.ssm_conv_w);
                try eng.gf.readRowsF32(eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ssm_dt.bias", .{l}) catch unreachable).?, 0, 1, eng.raw_scratch, &lw.ssm_dt);
                try eng.gf.readRowsF32(eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ssm_a", .{l}) catch unreachable).?, 0, 1, eng.raw_scratch, &lw.ssm_a);
                try eng.gf.readRowsF32(eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ssm_norm.weight", .{l}) catch unreachable).?, 0, 1, eng.raw_scratch, &lw.ssm_norm);
            }

            if (!moe_cache_hit) {
                const sh_base = N_EXP * 2 * EXP_SLAB_BYTES;
                try packGgufRowsToIron(&eng.gf, eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_shexp.weight", .{l}) catch unreachable).?, 0, EXP_FF, HIDDEN, 8, eng.raw_scratch, f32_tile, lw.exp_gu_iron[sh_base .. sh_base + EXP_SLAB_BYTES]);
                try packGgufRowsToIron(&eng.gf, eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_up_shexp.weight", .{l}) catch unreachable).?, 0, EXP_FF, HIDDEN, 8, eng.raw_scratch, f32_tile, lw.exp_gu_iron[sh_base + EXP_SLAB_BYTES .. sh_base + 2 * EXP_SLAB_BYTES]);
                {
                    const tg = eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_exps.weight", .{l}) catch unreachable).?;
                    const sz = (try tg.ggml_type.rowBytes(HIDDEN)) * EXP_FF * N_EXP;
                    try eng.gf.reader.seekTo(tg.data_offset);
                    try eng.gf.reader.readExact(exp_raw_buf[0..sz]);
                    try quantizeExpertsStrided(&eng.pool, tg.ggml_type, exp_raw_buf[0..sz], EXP_FF, HIDDEN, 8, lw.exp_gu_iron, 2 * EXP_SLAB_BYTES, 0);
                }
                {
                    const tu = eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_up_exps.weight", .{l}) catch unreachable).?;
                    const sz = (try tu.ggml_type.rowBytes(HIDDEN)) * EXP_FF * N_EXP;
                    try eng.gf.reader.seekTo(tu.data_offset);
                    try eng.gf.reader.readExact(exp_raw_buf[0..sz]);
                    try quantizeExpertsStrided(&eng.pool, tu.ggml_type, exp_raw_buf[0..sz], EXP_FF, HIDDEN, 8, lw.exp_gu_iron, 2 * EXP_SLAB_BYTES, EXP_SLAB_BYTES);
                }
                {
                    const td = eng.gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_down_exps.weight", .{l}) catch unreachable).?;
                    const sz = (try td.ggml_type.rowBytes(EXP_FF)) * HIDDEN * N_EXP;
                    try eng.gf.reader.seekTo(td.data_offset);
                    try eng.gf.reader.readExact(exp_raw_buf[0..sz]);
                    try quantizeExpertsStrided(&eng.pool, td.ggml_type, exp_raw_buf[0..sz], HIDDEN, EXP_FF, 32, lw.exp_dn_iron, EXP_SLAB_BYTES, 0);
                }
                if (lw.bo_exp_gu) |*bo| try bo.flush();
            }

            eng.layers[l] = lw;
            loaded_layers += 1;
            if ((l + 1) % 10 == 0) {
                printf("  packed {d}/40 layers ({d:.1} s)...\n", .{ l + 1, (nowUs(freq) - t_load0) / 1_000_000.0 });
            }
        }

        // 4. Auto-load built-in `blk.40` (`nextn`) MTP drafter
        eng.mtp = .{};
        errdefer eng.mtp.deinit(a);
        if (has_mtp_u32 != 0 and eng.is_xdna) {
            eng.mtp.active = true;
            try copyXdnaF32(&eng.xdna, "mtp.enorm", &eng.mtp.enorm);
            try copyXdnaF32(&eng.xdna, "mtp.hnorm", &eng.mtp.hnorm);
            eng.mtp.eh_iron = try dupXdnaBytes(a, &eng.xdna, "mtp.eh.iron");
            try copyXdnaF32(&eng.xdna, "mtp.hc_attn_norm", &eng.mtp.hc_attn_norm);
            try copyXdnaF32(&eng.xdna, "mtp.hc_ffn_norm", &eng.mtp.hc_ffn_norm);
            try copyXdnaF32(&eng.xdna, "mtp.hc_head_norm", &eng.mtp.hc_head_norm);
            eng.mtp.hc_attn_down_q8 = try dupXdnaBytes(a, &eng.xdna, "mtp.hc_attn_dn.q8p");
            eng.mtp.hc_attn_up_q8 = try dupXdnaBytes(a, &eng.xdna, "mtp.hc_attn_up.q8p");
            eng.mtp.hc_ffn_down_q8 = try dupXdnaBytes(a, &eng.xdna, "mtp.hc_ffn_dn.q8p");
            eng.mtp.hc_ffn_up_q8 = try dupXdnaBytes(a, &eng.xdna, "mtp.hc_ffn_up.q8p");
            eng.mtp.hc_head_down_q8 = try dupXdnaBytes(a, &eng.xdna, "mtp.hc_head_dn.q8p");
            eng.mtp.hc_head_up_q8 = try dupXdnaBytes(a, &eng.xdna, "mtp.hc_head_up.q8p");
            eng.mtp.qkv_iron = try dupXdnaBytes(a, &eng.xdna, "mtp.qkv.iron");
            eng.mtp.out_iron = try dupXdnaBytes(a, &eng.xdna, "mtp.out.iron");
            try copyXdnaF32(&eng.xdna, "mtp.q_norm", &eng.mtp.q_norm);
            try copyXdnaF32(&eng.xdna, "mtp.k_norm", &eng.mtp.k_norm);
            eng.mtp.router_w = try a.alloc(f32, N_EXP * HIDDEN);
            try copyXdnaF32(&eng.xdna, "mtp.router_w", eng.mtp.router_w);
            try copyXdnaF32(&eng.xdna, "mtp.shexp_gate_inp", &eng.mtp.shexp_gate_inp);
            eng.mtp.shexp_down_q8 = try dupXdnaBytes(a, &eng.xdna, "mtp.shexp_dn.q8");
            const tv_mgu = eng.xdna.findTensor("mtp.exp_gu.iron") orelse return error.TensorNotFound;
            const tv_mdn = eng.xdna.findTensor("mtp.exp_dn.iron") orelse return error.TensorNotFound;
            eng.mtp.exp_gu_iron = @constCast(tv_mgu.data);
            eng.mtp.exp_dn_iron = @constCast(tv_mdn.data);
            eng.mtp.exp_is_mmap = true;
            if (eng.xdna.findTensor("mtp.eh_lo.iron") != null) {
                eng.mtp.eh_lo_iron = try dupXdnaBytes(a, &eng.xdna, "mtp.eh_lo.iron");
                eng.mtp.qkv_lo_iron = try dupXdnaBytes(a, &eng.xdna, "mtp.qkv_lo.iron");
                eng.mtp.out_lo_iron = try dupXdnaBytes(a, &eng.xdna, "mtp.out_lo.iron");
                eng.mtp.shexp_gu_q8p = try dupXdnaBytes(a, &eng.xdna, "mtp.shexp_gu.q8p");
            }
            eng.mtp.kv_mode = eng.kv_mode;
            if (eng.kv_mode == .q8) {
                eng.mtp.kk_q8 = try a.alloc(i8, max_ctx * 512);
                eng.mtp.kk_sc = try a.alloc(f16, max_ctx * 16);
                eng.mtp.kv_q8 = try a.alloc(i8, max_ctx * 512);
                eng.mtp.kv_sc = try a.alloc(f16, max_ctx * 16);
            } else {
                eng.mtp.kk = try a.alloc(f16, max_ctx * 512);
                eng.mtp.kv = try a.alloc(f16, max_ctx * 512);
            }
        } else if (has_mtp_u32 != 0) {
            eng.mtp.active = true;
            try eng.gf.readRowsF32(eng.gf.findTensor("blk.40.nextn.enorm.weight").?, 0, 1, eng.raw_scratch, &eng.mtp.enorm);
            try eng.gf.readRowsF32(eng.gf.findTensor("blk.40.nextn.hnorm.weight").?, 0, 1, eng.raw_scratch, &eng.mtp.hnorm);
            eng.mtp.eh_iron = try a.alloc(u8, iron.matrixBytes(HIDDEN, 4096));
            try packGgufRowsToIron(&eng.gf, eng.gf.findTensor("blk.40.nextn.eh_proj.weight").?, 0, HIDDEN, 4096, 4, eng.raw_scratch, f32_tile, eng.mtp.eh_iron);

            try eng.gf.readRowsF32(eng.gf.findTensor("blk.40.hc_attn_norm.weight").?, 0, 1, eng.raw_scratch, &eng.mtp.hc_attn_norm);
            try eng.gf.readRowsF32(eng.gf.findTensor("blk.40.hc_ffn_norm.weight").?, 0, 1, eng.raw_scratch, &eng.mtp.hc_ffn_norm);
            try eng.gf.readRowsF32(eng.gf.findTensor("blk.40.nextn.hc_head_norm.weight").?, 0, 1, eng.raw_scratch, &eng.mtp.hc_head_norm);
            eng.mtp.hc_attn_down_q8 = try loadTensorAsQ8Planar(a, &eng.gf, "blk.40.hc_attn_down_inject.weight", HC_LR + HC, HC_DIM);
            eng.mtp.hc_attn_up_q8 = try loadTensorAsQ8Planar(a, &eng.gf, "blk.40.hc_attn_up.weight", HC_DIM, HC_LR);
            eng.mtp.hc_ffn_down_q8 = try loadTensorAsQ8Planar(a, &eng.gf, "blk.40.hc_ffn_down_inject.weight", HC_LR + HC, HC_DIM);
            eng.mtp.hc_ffn_up_q8 = try loadTensorAsQ8Planar(a, &eng.gf, "blk.40.hc_ffn_up.weight", HC_DIM, HC_LR);
            eng.mtp.hc_head_down_q8 = try loadTensorAsQ8Planar(a, &eng.gf, "blk.40.nextn.hc_head_down.weight", HC_LR, HC_DIM);
            eng.mtp.hc_head_up_q8 = try loadTensorAsQ8Planar(a, &eng.gf, "blk.40.nextn.hc_head_up.weight", HC_DIM, HC_LR);

            eng.mtp.qkv_iron = try a.alloc(u8, iron.matrixBytes(9216, HIDDEN));
            const qb = iron.matrixBytes(8192, HIDDEN);
            const kb = iron.matrixBytes(512, HIDDEN);
            try packGgufRowsToIron(&eng.gf, eng.gf.findTensor("blk.40.attn_q.weight").?, 0, 8192, HIDDEN, 8, eng.raw_scratch, f32_tile, eng.mtp.qkv_iron[0..qb]);
            try packGgufRowsToIron(&eng.gf, eng.gf.findTensor("blk.40.attn_k.weight").?, 0, 512, HIDDEN, 8, eng.raw_scratch, f32_tile, eng.mtp.qkv_iron[qb .. qb + kb]);
            try packGgufRowsToIron(&eng.gf, eng.gf.findTensor("blk.40.attn_v.weight").?, 0, 512, HIDDEN, 8, eng.raw_scratch, f32_tile, eng.mtp.qkv_iron[qb + kb ..]);
            eng.mtp.out_iron = try a.alloc(u8, iron.matrixBytes(HIDDEN, 4096));
            try packGgufRowsToIron(&eng.gf, eng.gf.findTensor("blk.40.attn_output.weight").?, 0, HIDDEN, 4096, 4, eng.raw_scratch, f32_tile, eng.mtp.out_iron);
            try eng.gf.readRowsF32(eng.gf.findTensor("blk.40.attn_q_norm.weight").?, 0, 1, eng.raw_scratch, &eng.mtp.q_norm);
            try eng.gf.readRowsF32(eng.gf.findTensor("blk.40.attn_k_norm.weight").?, 0, 1, eng.raw_scratch, &eng.mtp.k_norm);

            eng.mtp.router_w = try a.alloc(f32, N_EXP * HIDDEN);
            try eng.gf.readRowsF32(eng.gf.findTensor("blk.40.ffn_gate_inp.weight").?, 0, N_EXP, eng.raw_scratch, eng.mtp.router_w);
            try eng.gf.readRowsF32(eng.gf.findTensor("blk.40.ffn_gate_inp_shexp.weight").?, 0, 1, eng.raw_scratch, &eng.mtp.shexp_gate_inp);
            eng.mtp.shexp_down_q8 = try loadTensorAsQ8(a, &eng.gf, "blk.40.ffn_down_shexp.weight", HIDDEN, EXP_FF);

            if (moe_cache_hit) {
                const mtp_off = PACK_CACHE_HDR_BYTES + N_LAYERS * (gu_bytes + dn_bytes);
                eng.mtp.exp_gu_iron = eng.moe_cache_mmap.?[mtp_off .. mtp_off + gu_bytes];
                eng.mtp.exp_dn_iron = eng.moe_cache_mmap.?[mtp_off + gu_bytes .. mtp_off + gu_bytes + dn_bytes];
                eng.mtp.exp_is_mmap = true;
            if (eng.xdna.findTensor("mtp.eh_lo.iron") != null) {
                eng.mtp.eh_lo_iron = try dupXdnaBytes(a, &eng.xdna, "mtp.eh_lo.iron");
                eng.mtp.qkv_lo_iron = try dupXdnaBytes(a, &eng.xdna, "mtp.qkv_lo.iron");
                eng.mtp.out_lo_iron = try dupXdnaBytes(a, &eng.xdna, "mtp.out_lo.iron");
                eng.mtp.shexp_gu_q8p = try dupXdnaBytes(a, &eng.xdna, "mtp.shexp_gu.q8p");
            }
            } else {
                eng.mtp.exp_gu_iron = try a.alloc(u8, gu_bytes);
                eng.mtp.exp_dn_iron = try a.alloc(u8, dn_bytes);
                const sh_base = N_EXP * 2 * EXP_SLAB_BYTES;
                try packGgufRowsToIron(&eng.gf, eng.gf.findTensor("blk.40.ffn_gate_shexp.weight").?, 0, EXP_FF, HIDDEN, 8, eng.raw_scratch, f32_tile, eng.mtp.exp_gu_iron[sh_base .. sh_base + EXP_SLAB_BYTES]);
                try packGgufRowsToIron(&eng.gf, eng.gf.findTensor("blk.40.ffn_up_shexp.weight").?, 0, EXP_FF, HIDDEN, 8, eng.raw_scratch, f32_tile, eng.mtp.exp_gu_iron[sh_base + EXP_SLAB_BYTES .. sh_base + 2 * EXP_SLAB_BYTES]);
                {
                    const tg = eng.gf.findTensor("blk.40.ffn_gate_exps.weight").?;
                    const sz = (try tg.ggml_type.rowBytes(HIDDEN)) * EXP_FF * N_EXP;
                    try eng.gf.reader.seekTo(tg.data_offset);
                    try eng.gf.reader.readExact(exp_raw_buf[0..sz]);
                    try quantizeExpertsStrided(&eng.pool, tg.ggml_type, exp_raw_buf[0..sz], EXP_FF, HIDDEN, 8, eng.mtp.exp_gu_iron, 2 * EXP_SLAB_BYTES, 0);
                }
                {
                    const tu = eng.gf.findTensor("blk.40.ffn_up_exps.weight").?;
                    const sz = (try tu.ggml_type.rowBytes(HIDDEN)) * EXP_FF * N_EXP;
                    try eng.gf.reader.seekTo(tu.data_offset);
                    try eng.gf.reader.readExact(exp_raw_buf[0..sz]);
                    try quantizeExpertsStrided(&eng.pool, tu.ggml_type, exp_raw_buf[0..sz], EXP_FF, HIDDEN, 8, eng.mtp.exp_gu_iron, 2 * EXP_SLAB_BYTES, EXP_SLAB_BYTES);
                }
                {
                    const td = eng.gf.findTensor("blk.40.ffn_down_exps.weight").?;
                    const sz = (try td.ggml_type.rowBytes(EXP_FF)) * HIDDEN * N_EXP;
                    try eng.gf.reader.seekTo(td.data_offset);
                    try eng.gf.reader.readExact(exp_raw_buf[0..sz]);
                    try quantizeExpertsStrided(&eng.pool, td.ggml_type, exp_raw_buf[0..sz], HIDDEN, EXP_FF, 32, eng.mtp.exp_dn_iron, EXP_SLAB_BYTES, 0);
                }
            }
            eng.mtp.kv_mode = eng.kv_mode;
            if (eng.kv_mode == .q8) {
                eng.mtp.kk_q8 = try a.alloc(i8, max_ctx * 512);
                eng.mtp.kk_sc = try a.alloc(f16, max_ctx * 16);
                eng.mtp.kv_q8 = try a.alloc(i8, max_ctx * 512);
                eng.mtp.kv_sc = try a.alloc(f16, max_ctx * 16);
            } else {
                eng.mtp.kk = try a.alloc(f16, max_ctx * 512);
                eng.mtp.kv = try a.alloc(f16, max_ctx * 512);
            }
        }

        // 4b. Persist pre-packed IRON INT4 MoE experts atomically on first miss -> next boot is ~3s via MapViewOfFile!
        if (comptime hrx.is_supported) {
            if (!moe_cache_hit and pack_cache_path != null) {
                const t_c0 = nowUs(freq);
                var tmp_buf: [520]u8 = @splat(0);
                if (std.fmt.bufPrint(tmp_buf[0..518], "{s}.tmp", .{pack_cache_path.?})) |ts| {
                    tmp_buf[ts.len] = 0;
                    const wh = win.CreateFileA(@ptrCast(&tmp_buf), win.GENERIC_WRITE, 0, null, win.CREATE_ALWAYS, win.FILE_ATTRIBUTE_NORMAL, null);
                    if (@intFromPtr(wh) != win.INVALID_HANDLE_VALUE) {
                        var hdr_page: [PACK_CACHE_HDR_BYTES]u8 = @splat(0);
                        const hdr = PackCacheHeader{
                            .has_mtp = has_mtp_u32,
                            .gu_bytes = gu_bytes,
                            .dn_bytes = dn_bytes,
                            .vocab_size = eng.vocab_size,
                        };
                        @memcpy(hdr_page[0..@sizeOf(PackCacheHeader)], std.mem.asBytes(&hdr));
                        var ok = true;
                        writeWinExact(wh, &hdr_page) catch { ok = false; };
                        if (ok) {
                            for (eng.layers) |*lw| {
                                writeWinExact(wh, lw.exp_gu_iron) catch { ok = false; break; };
                                writeWinExact(wh, lw.exp_dn_iron) catch { ok = false; break; };
                            }
                        }
                        if (ok and has_mtp_u32 == 1) {
                            writeWinExact(wh, eng.mtp.exp_gu_iron) catch { ok = false; };
                            if (ok) writeWinExact(wh, eng.mtp.exp_dn_iron) catch { ok = false; };
                        }
                        _ = win.CloseHandle(wh);
                        if (ok) {
                            _ = win.MoveFileExA(@ptrCast(&tmp_buf), pack_cache_path.?.ptr, win.MOVEFILE_REPLACE_EXISTING);
                            printf("  [pack_cache] Saved {d:.2} GB pre-packed MoE IRON cache in {d:.2}s (next boot: ~3s!)\n", .{
                                @as(f64, @floatFromInt(expected_cache_sz)) / (1024.0 * 1024.0 * 1024.0),
                                (nowUs(freq) - t_c0) / 1_000_000.0,
                            });
                        }
                    }
                } else |_| {}
            }
        }

        // 5. Final Output HC + 21-chunk LM head on B=4 Universal Single-PDI
        const n_lm_chunks = (eng.vocab_size + LM_CHUNK - 1) / LM_CHUNK;
        eng.draft_lm_chunks = @min(n_lm_chunks, @max(@as(usize, 1), readEnvUsize("ZIG_XDNA_MTP_LM_CHUNKS", 8)));
        eng.lm_bos = try a.alloc(hrx.Buffer, n_lm_chunks);
        const lm_chunk_bytes = iron.matrixBytes(LM_CHUNK, HIDDEN);
        if (eng.is_xdna) {
            try copyXdnaF32(&eng.xdna, "out_hc_norm", &eng.out_hc_norm);
            eng.out_hc_down_q8 = try dupXdnaBytes(a, &eng.xdna, "out_hc_dn.q8p");
            eng.out_hc_up_q8 = try dupXdnaBytes(a, &eng.xdna, "out_hc_up.q8p");
            for (0..n_lm_chunks) |c| {
                eng.lm_bos[c] = try ctx.allocBuffer(lm_chunk_bytes);
                const tv_lm = eng.xdna.findTensor(std.fmt.bufPrint(&nb, "lm_head.chunk.{d}", .{c}) catch unreachable) orelse return error.TensorNotFound;
                @memcpy(eng.lm_bos[c].bytes(), tv_lm.data);
                try eng.lm_bos[c].flush();
            }
            if (eng.xdna.findTensor("lm_head.q8p")) |tv_lmq8| {
                eng.lm_head_q8p = try a.alloc(u8, tv_lmq8.data.len);
                @memcpy(eng.lm_head_q8p, tv_lmq8.data);
            }
        } else {
            try eng.gf.readRowsF32(eng.gf.findTensor("output_hc_norm.weight").?, 0, 1, eng.raw_scratch, &eng.out_hc_norm);
            eng.out_hc_down_q8 = try loadTensorAsQ8Planar(a, &eng.gf, "output_hc_down.weight", HC_LR, HC_DIM);
            eng.out_hc_up_q8 = try loadTensorAsQ8Planar(a, &eng.gf, "output_hc_up.weight", HC_DIM, HC_LR);

            eng.embd_ti = eng.gf.findTensor("token_embd.weight").?;
            const lm_ti = eng.gf.findTensor("output.weight").?;
            for (0..n_lm_chunks) |c| {
                eng.lm_bos[c] = try ctx.allocBuffer(lm_chunk_bytes);
                const r0 = c * LM_CHUNK;
                const n_real = @min(LM_CHUNK, eng.vocab_size - r0);
                if (n_real < LM_CHUNK) iron.fillConstantTiles(eng.lm_bos[c].bytes(), LM_CHUNK, HIDDEN, 8, 0, 0.0);
                try packGgufRowsToIron(&eng.gf, lm_ti, r0, n_real, HIDDEN, 8, eng.raw_scratch, f32_tile, eng.lm_bos[c].bytes());
                try eng.lm_bos[c].flush();
            }
        }

        eng.mtp_k = if (eng.mtp.active) mtp_k_req else 0;
        if (eng.mtp.active) {
            eng.mtp.dense_only = readEnvUsize("ZIG_XDNA_MTP_DENSE_ONLY", 0) != 0;
            var ov_buf: [512]u8 = @splat(0);
            var ov_path_opt: ?[*:0]const u8 = null;
            var ov_disabled = false;
            if (comptime hrx.is_supported) {
                if (hrx.getEnvCompat("TRIHELIX_MTP_OVERLAY", &ov_buf)) |ov_s| {
                    ov_buf[ov_s.len] = 0;
                    if (std.mem.eql(u8, ov_s, "0") or std.mem.eql(u8, ov_s, "off") or std.mem.eql(u8, ov_s, "none")) {
                        ov_disabled = true;
                    } else {
                        ov_path_opt = @ptrCast(&ov_buf);
                    }
                }
            }
            if (!ov_disabled and ov_path_opt == null) {
                const gspan = std.mem.span(gguf_path);
                if (std.mem.lastIndexOfAny(u8, gspan, "\\/")) |sep| {
                    if (std.fmt.bufPrint(ov_buf[0..510], "{s}\\Qwen4-MTP-v1.xdna", .{gspan[0..sep]})) |cand| {
                        ov_buf[cand.len] = 0;
                        const cp: [*:0]const u8 = @ptrCast(&ov_buf);
                        if (xfmt.isXdnaFile(cp)) ov_path_opt = cp;
                    } else |_| {}
                }
            }
            if (!ov_disabled) {
                if (ov_path_opt) |ovp| {
                    if (eng.mtp.applyOverlay(a, ovp)) |_| {
                        printf("  [mtp-overlay] Loaded 8-bit Dual-IRON + PlanarQ8 MTP sidecar ({s}, dense_only={}, spec_cost={})\n", .{
                            std.mem.span(ovp), eng.mtp.dense_only, eng.mtp.has_spec_cost,
                        });
                    } else |err| {
                        printf("  [mtp-overlay] Skip {s}: {s}\n", .{ std.mem.span(ovp), @errorName(err) });
                    }
                }
            }
        }
        eng.use_draft_tail = readEnvUsize("ZIG_XDNA_DRAFT_TAIL", 1) != 0;
        eng.draft_tail = DraftTailTracker.init(eng.draft_lm_chunks, eng.vocab_size);
        if (eng.use_draft_tail and eng.draft_lm_chunks < n_lm_chunks) {
            eng.draft_tail.pinToken(eng.tok.bos_id);
            eng.draft_tail.pinToken(eng.tok.eos_id);
            if (eng.tok.im_start_id) |id| eng.draft_tail.pinToken(id);
            if (eng.tok.im_end_id) |id| eng.draft_tail.pinToken(id);
            const ctrl_tail_start = if (eng.vocab_size > 384) eng.vocab_size - 384 else 0;
            for (ctrl_tail_start..eng.vocab_size) |id| eng.draft_tail.pinToken(@intCast(id));
            const scan_start = @min(eng.draft_lm_chunks * LM_CHUNK, ctrl_tail_start);
            for (scan_start..ctrl_tail_start) |id| {
                if (eng.draft_tail.n_pinned >= MAX_PINNED_DRAFT_TILES) break;
                if (id < eng.tok.id_to_bytes.len and isControlLikePiece(eng.tok.id_to_bytes[id])) {
                    eng.draft_tail.pinToken(@intCast(id));
                }
            }
        }
        eng.pf = try PrefillScratch.init(a);
        eng.pf_prof = .{ .enabled = readEnvUsize("ZIG_XDNA_PREFILL_PROF", 0) != 0 };
        eng.vk_attn_mode = readEnvUsize("ZIG_XDNA_VK_ATTN", 1);
        eng.vk_attn_pct = @min(100, readEnvUsize("ZIG_XDNA_VK_ATTN_PCT", 80));
        eng.pf_npu_pct = @min(100, readEnvUsize("ZIG_XDNA_PF_NPU_PCT", if (eng.vk_enabled) 0 else 55));
        eng.pf_out_npu_pct = @min(100, readEnvUsize("ZIG_XDNA_PF_OUT_NPU_PCT", if (eng.vk_enabled) 0 else 35));

        // Bind all 40 layers + prefill scratch outputs into Radeon 890M Vulkan (zero-copy VK_EXT_external_memory_host!)
        if (eng.vk_enabled) {
            if (eng.vk.tryImportHostMemory(@ptrCast(eng.pf.qkv.ptr), eng.pf.qkv.len * 4)) |imp| eng.vk_pf.pf_qkv_imp = imp;
            if (eng.vk.tryImportHostMemory(@ptrCast(eng.pf.cur.ptr), eng.pf.cur.len * HIDDEN * 4)) |imp| eng.vk_pf.pf_cur_imp = imp;
            if (eng.vk.tryImportHostMemory(@ptrCast(eng.pf.bout.ptr), eng.pf.bout.len * HIDDEN * 4)) |imp| eng.vk_pf.pf_bout_imp = imp;
            if (eng.vk.tryImportHostMemory(@ptrCast(eng.pf.q_all.ptr), eng.pf.q_all.len * 4096 * 4)) |imp| eng.vk_pf.pf_q_imp = imp;
            if (eng.vk.tryImportHostMemory(@ptrCast(eng.pf.g_all.ptr), eng.pf.g_all.len * 4096 * 4)) |imp| eng.vk_pf.pf_g_imp = imp;
            if (eng.vk.tryImportHostMemory(@ptrCast(eng.pf.mo4k.ptr), eng.pf.mo4k.len * 4)) |imp| eng.vk_pf.pf_mo4k_imp = imp;
            const t_vk0 = nowUs(freq);
            var n_zero_copy_moe: usize = 0;
            var n_va_moe: usize = 0;
            var n_zero_copy_dense: usize = 0;
            var mmap_can_import = true;
            for (eng.layers) |*lw| {
                lw.vk_qkv = try vkImportOrShadow(&eng.vk, lw.bo_qkv.bytes());
                if (lw.vk_qkv.imported) n_zero_copy_dense += 1;
                if (lw.qkv_lo_iron.len > 0) lw.vk_qkv_lo = try vkImportOrShadow(&eng.vk, lw.qkv_lo_iron);
                lw.vk_out = try vkImportOrShadow(&eng.vk, lw.out_iron);
                if (lw.out_lo_iron.len > 0) lw.vk_out_lo = try vkImportOrShadow(&eng.vk, lw.out_lo_iron);
                const adn = if (lw.hc_attn.use_int4) lw.hc_attn.down_iron else lw.hc_attn.down_q8;
                const aup = if (lw.hc_attn.use_int4) lw.hc_attn.up_iron else lw.hc_attn.up_q8;
                const fdn = if (lw.hc_ffn.use_int4) lw.hc_ffn.down_iron else lw.hc_ffn.down_q8;
                const fup = if (lw.hc_ffn.use_int4) lw.hc_ffn.up_iron else lw.hc_ffn.up_q8;
                lw.vk_hc_attn_dn = try vkImportOrShadow(&eng.vk, adn);
                lw.vk_hc_attn_up = try vkImportOrShadow(&eng.vk, aup);
                lw.vk_hc_ffn_dn = try vkImportOrShadow(&eng.vk, fdn);
                lw.vk_hc_ffn_up = try vkImportOrShadow(&eng.vk, fup);

                // MoE (433 MB/L): try zero-copy import directly on exp_gu+exp_dn; if MapViewOfFile isn't importable
                // by WDDM, promote into VirtualAlloc (zero extra RAM vs mmap once unmapped) and zero-copy import!
                if (eng.vk_moe_pct > 0) {
                    if (lw.vk_moe.gpu_addr != 0) {
                        n_va_moe += 1;
                    } else {
                        const tot_moe = gu_bytes + dn_bytes;
                    const contiguous = (@intFromPtr(lw.exp_dn_iron.ptr) == @intFromPtr(lw.exp_gu_iron.ptr) + gu_bytes);
                    if (contiguous and mmap_can_import) {
                        if (eng.vk.tryImportHostMemory(lw.exp_gu_iron.ptr, tot_moe)) |imp| {
                            lw.vk_moe = imp;
                            lw.vk_moe_dn_addr = imp.gpu_addr + gu_bytes;
                            n_zero_copy_moe += 1;
                        } else {
                            mmap_can_import = false;
                        }
                    }
                    if (lw.vk_moe.gpu_addr == 0) {
                        if (comptime hrx.is_supported) {
                            if (win.VirtualAlloc(null, tot_moe, win.MEM_COMMIT | win.MEM_RESERVE, win.PAGE_READWRITE)) |vp| {
                                const dst: [*]u8 = @ptrCast(vp);
                                // Parallel 16-thread copy cuts 17.34 GB MoE bind time from 11.9s -> ~2.5s!
                                const ParCopyCtx = struct {
                                    src_gu: []const u8,
                                    src_dn: []const u8,
                                    dst: [*]u8,
                                    gu_b: usize,
                                    tot_b: usize,
                                    fn run(c0: usize, c1: usize, raw: *const anyopaque) void {
                                        const c: *const @This() = @ptrCast(@alignCast(raw));
                                        const step: usize = 4 * 1024 * 1024;
                                        for (c0..c1) |ci| {
                                            const b0 = ci * step;
                                            if (b0 >= c.tot_b) continue;
                                            const b1 = @min(b0 + step, c.tot_b);
                                            if (b1 <= c.gu_b) {
                                                @memcpy(c.dst[b0..b1], c.src_gu[b0..b1]);
                                            } else if (b0 >= c.gu_b) {
                                                @memcpy(c.dst[b0..b1], c.src_dn[b0 - c.gu_b .. b1 - c.gu_b]);
                                            } else {
                                                @memcpy(c.dst[b0..c.gu_b], c.src_gu[b0..c.gu_b]);
                                                @memcpy(c.dst[c.gu_b..b1], c.src_dn[0 .. b1 - c.gu_b]);
                                            }
                                        }
                                    }
                                };
                                const pcc = ParCopyCtx{ .src_gu = lw.exp_gu_iron, .src_dn = lw.exp_dn_iron, .dst = dst, .gu_b = gu_bytes, .tot_b = tot_moe };
                                eng.pool.parallelForStep((tot_moe + 4 * 1024 * 1024 - 1) / (4 * 1024 * 1024), 1, ParCopyCtx.run, @ptrCast(&pcc));
                                if (eng.vk.tryImportHostMemory(dst, tot_moe)) |imp| {
                                    // Free old heap slices if not mmap/BO
                                    if (!lw.exp_is_mmap) {
                                        if (lw.bo_exp_gu == null) a.free(lw.exp_gu_iron);
                                        a.free(lw.exp_dn_iron);
                                    }
                                    lw.exp_va_base = vp;
                                    lw.exp_gu_iron = dst[0..gu_bytes];
                                    lw.exp_dn_iron = dst[gu_bytes..tot_moe];
                                    lw.exp_is_mmap = false;
                                    lw.vk_moe = imp;
                                    lw.vk_moe_dn_addr = imp.gpu_addr + gu_bytes;
                                    n_va_moe += 1;
                                } else {
                                    _ = win.VirtualFree(vp, 0, win.MEM_RELEASE);
                                }
                            }
                        }
                    }
                    }
                }
            }
            // Release 17.34 GB MapViewOfFile pack cache once all 40L moved into VirtualAlloc (copy 433 MB blk.40 MTP first!)
            if (n_va_moe == eng.layers.len) {
                if (eng.mtp.active and eng.mtp.exp_is_mmap) {
                    const mtp_gu = try a.alloc(u8, eng.mtp.exp_gu_iron.len);
                    const mtp_dn = try a.alloc(u8, eng.mtp.exp_dn_iron.len);
                    @memcpy(mtp_gu, eng.mtp.exp_gu_iron);
                    @memcpy(mtp_dn, eng.mtp.exp_dn_iron);
                    eng.mtp.exp_gu_iron = mtp_gu;
                    eng.mtp.exp_dn_iron = mtp_dn;
                    eng.mtp.exp_is_mmap = false;
                }
                if (comptime hrx.is_supported) {
                    if (eng.moe_cache_mmap) |p| {
                        _ = win.UnmapViewOfFile(p);
                        eng.moe_cache_mmap = null;
                    }
                    if (eng.moe_cache_mhandle) |mh| {
                        _ = win.CloseHandle(mh);
                        eng.moe_cache_mhandle = null;
                    }
                    if (eng.moe_cache_fhandle) |fh| {
                        _ = win.CloseHandle(fh);
                        eng.moe_cache_fhandle = null;
                    }
                    if (eng.is_xdna and eng.xdna.mhandle != null) {
                        _ = win.UnmapViewOfFile(eng.xdna.raw.ptr);
                        _ = win.CloseHandle(eng.xdna.mhandle.?);
                        eng.xdna.mhandle = null;
                        eng.emb_f16 = null;
                        eng.emb_fh = eng.xdna.fhandle;
                    }
                }
            }
            printf("  [vk-prefill] Bound 40L in {d:.2}s (dense_zc={d}/40, moe_va_zc={d}/40, pf_zc={}/{}/{})\n", .{
                (nowUs(freq) - t_vk0) / 1_000_000.0, n_zero_copy_dense, n_va_moe,
                eng.vk_pf.pf_qkv_imp.gpu_addr != 0, eng.vk_pf.pf_cur_imp.gpu_addr != 0, eng.vk_pf.pf_bout_imp.gpu_addr != 0,
            });
        }

        // 5b. Auto-load `RadixArk/Qwen4-35B-A3B-Dflash2` (`Qwen4-DFlash2.xdna`) B=8 NPU speculative drafter!
        {
            var df_buf: [512]u8 = @splat(0);
            var df_path_opt: ?[*:0]const u8 = null;
            var df_disabled = false;
            if (comptime hrx.is_supported) {
                if (hrx.getEnvCompat("TRIHELIX_DFLASH", &df_buf)) |s_df| {
                    df_buf[s_df.len] = 0;
                    if (std.mem.eql(u8, s_df, "0") or std.mem.eql(u8, s_df, "off") or std.mem.eql(u8, s_df, "none")) {
                        df_disabled = true;
                    } else {
                        df_path_opt = @ptrCast(&df_buf);
                    }
                }
            }
            if (!df_disabled and df_path_opt == null) {
                const gspan = std.mem.span(gguf_path);
                if (std.mem.lastIndexOfAny(u8, gspan, "\\/")) |sep| {
                    for ([_][]const u8{ "Qwen4-DFlash2-Hutubro-K8.xdna", "Qwen4-DFlash2.xdna" }) |df_name| {
                        if (std.fmt.bufPrint(df_buf[0..510], "{s}{c}{s}", .{ gspan[0..sep], hrx.path_sep, df_name })) |cand| {
                            df_buf[cand.len] = 0;
                            const cp: [*:0]const u8 = @ptrCast(&df_buf);
                            if (xfmt.isXdnaFile(cp)) {
                                df_path_opt = cp;
                                break;
                            }
                        } else |_| {}
                    }
                }
            }
            if (!df_disabled) {
                if (df_path_opt) |dfp| {
                    var mask_emb: [HIDDEN]f32 = undefined;
                    const esrc_init = eng.embedSource();
                    if (esrc_init.readRow(248077, &mask_emb)) |_| {
                        if (df2.DFlash2Drafter.load(a, ctx, dfp, &mask_emb, n_lm_chunks)) |d_ptr| {
                            eng.dflash = d_ptr;
                            printf("  [dflash2] Loaded RadixArk Qwen4-DFlash2 B=8 NPU Drafter ({s}, lm_chunks={d}/{d})\n", .{
                                std.mem.span(dfp), d_ptr.lm_chunks, n_lm_chunks,
                            });
                        } else |err| {
                            printf("  [dflash2] Skip {s}: {s}\n", .{ std.mem.span(dfp), @errorName(err) });
                        }
                    } else |_| {}
                }
            }
        }

        const is_v2 = eng.layers[0].qkv_lo_iron.len > 0 or eng.layers[0].exp_rot != null;
        eng.load_s = (nowUs(freq) - t_load0) / 1_000_000.0;
        printf("Loaded Qwen4-35B-A3B v0.13.4 (40L {s}, DFlash2={s}, MTP={s} K={d}, LM={s}, prefill={s}, decode={s}, KV={s}, HC={s}, Engram={s}, ctx={d}, slots={d}, T={d}) in {d:.2} s\n", .{
            if (is_v2) ".xdna-v2(Q8-Dense+F32-Router+WHT128)" else if (eng.is_xdna) ".xdna-v1" else "GGUF",
            if (eng.dflash != null) "ON(B=8-NPU)" else "OFF",
            if (eng.mtp.active and eng.mtp.overlay_loaded) "ON(8b-Overlay)" else if (eng.mtp.active) "ON" else "OFF", eng.mtp_k,
            if (eng.lm_head_q8p.len > 0) "Q8_BF16-ExactTop64" else "INT4",
            if (eng.vk_enabled and eng.has_b16) "TRI-ENGINE(NPU+890M+Zen5)" else if (eng.vk_enabled) "VK-890M+Zen5" else if (eng.has_b16) "NPU-B512-mmul" else "CPU-B512-VNNI",
            if (eng.vk_decode and eng.vk_enabled) "VK-WMMA" else "NPU+Zen5(0%-GPU)",
            if (eng.kv_mode == .q8) "Q8_32-Flash" else "F16-Flash",
            if (eng.hc_int4) "INT4" else "Q8_0",
            eng.ple.engramLabel(), max_ctx, MAX_CONC_SLOTS, eng.n_threads, eng.load_s,
        });

        // 6. Reusable B=4 NPU IO BOs + GDN/KV/Snapshot States
        eng.bo_b4 = try ctx.allocBuffer(B4_SLOT_I32 * 4);
        eng.bo_c6k = try ctx.allocBuffer(((6144 / 8) * C4_SLOT_BF16) * 2);
        eng.bo_c4k = try ctx.allocBuffer(((4096 / 8) * C4_SLOT_BF16) * 2);
        eng.moe_c_stride = ((1024 / 8) * C4_SLOT_BF16) * 2;
        eng.bo_moe_c = try ctx.allocBuffer((MAX_B * TOP_K + 1) * eng.moe_c_stride);
        eng.lm_c_stride = ((LM_CHUNK / 8) * C4_SLOT_BF16) * 2;
        eng.bo_lm_c_all = try ctx.allocBuffer(n_lm_chunks * eng.lm_c_stride);

        const gdn_state_len: usize = 30 * 32 * 128 * 128;
        const gdn_conv_len: usize = 30 * 3 * 8192;
        eng.gdn_states = try a.alloc(f32, gdn_state_len);
        @memset(eng.gdn_states, 0.0);
        eng.gdn_convs = try a.alloc(f32, gdn_conv_len);
        @memset(eng.gdn_convs, 0.0);

        for (0..MAX_B - 1) |s| {
            eng.gdn_undos[s] = try a.alloc(GdnUndo, 30 * 32);
            eng.snap_gdn_states[s] = try a.alloc(f32, gdn_state_len);
            eng.snap_gdn_convs[s] = try a.alloc(f32, gdn_conv_len);
            eng.snap_ple[s] = .{ .conv_hist = if (eng.ple.conv_hist.len > 0) try a.alloc(f32, eng.ple.conv_hist.len) else &.{} };
        }

        if (eng.kv_mode == .q8) {
            eng.kv_k_q8 = try a.alloc(i8, 10 * max_ctx * 512);
            eng.kv_k_sc = try a.alloc(f16, 10 * max_ctx * 16);
            eng.kv_v_q8 = try a.alloc(i8, 10 * max_ctx * 512);
            eng.kv_v_sc = try a.alloc(f16, 10 * max_ctx * 16);
            // Zero-copy Q8_32 KV cache + block-32 scales for Vulkan WMMA flash-attention.
            if (eng.vk_enabled and eng.vk.supports_wmma and eng.vk.pipe_flash_attn_q8 != vk_gpu.VK_NULL_HANDLE) {
                if (eng.vk.tryImportHostMemory(@ptrCast(eng.kv_k_q8.ptr), eng.kv_k_q8.len)) |imp| eng.vk_pf.kv_k_imp = imp;
                if (eng.vk.tryImportHostMemory(@ptrCast(eng.kv_v_q8.ptr), eng.kv_v_q8.len)) |imp| eng.vk_pf.kv_v_imp = imp;
                if (eng.vk.tryImportHostMemory(@ptrCast(eng.kv_k_sc.ptr), eng.kv_k_sc.len * 2)) |imp| eng.vk_pf.kv_k_sc_imp = imp;
                if (eng.vk.tryImportHostMemory(@ptrCast(eng.kv_v_sc.ptr), eng.kv_v_sc.len * 2)) |imp| eng.vk_pf.kv_v_sc_imp = imp;
            }
        } else {
            eng.kv_k = try a.alloc(f16, 10 * max_ctx * 512);
            eng.kv_v = try a.alloc(f16, 10 * max_ctx * 512);
            // Zero-copy KV cache halves for the Vulkan flash-attention kernel (f16 = 2 bytes/elem).
            if (eng.vk_enabled and eng.vk.pipe_flash_attn != vk_gpu.VK_NULL_HANDLE) {
                if (eng.vk.tryImportHostMemory(@ptrCast(eng.kv_k.ptr), eng.kv_k.len * 2)) |imp| eng.vk_pf.kv_k_imp = imp;
                if (eng.vk.tryImportHostMemory(@ptrCast(eng.kv_v.ptr), eng.kv_v.len * 2)) |imp| eng.vk_pf.kv_v_imp = imp;
            }
        }
        if (eng.pf_prof.enabled) {
            printf("[vk-attn] mode={s} imports: q={} g={} mo4k={} kv_k={} kv_v={} kv_k_sc={} kv_v_sc={} | pipe_f16={} pipe_q8={} wmma={} | attn_enabled={}\n", .{
                if (eng.kv_mode == .q8) "Q8_32" else "F16",
                eng.vk_pf.pf_q_imp.gpu_addr != 0, eng.vk_pf.pf_g_imp.gpu_addr != 0, eng.vk_pf.pf_mo4k_imp.gpu_addr != 0,
                eng.vk_pf.kv_k_imp.gpu_addr != 0, eng.vk_pf.kv_v_imp.gpu_addr != 0,
                eng.vk_pf.kv_k_sc_imp.gpu_addr != 0, eng.vk_pf.kv_v_sc_imp.gpu_addr != 0,
                eng.vk.pipe_flash_attn != vk_gpu.VK_NULL_HANDLE,
                eng.vk.pipe_flash_attn_q8 != vk_gpu.VK_NULL_HANDLE,
                eng.vk.supports_wmma,
                eng.vk_attn_mode,
            });
        }
        eng.qkvz_flat = try a.alloc(f32, MAX_B * 12288);
        eng.fqkv_flat = try a.alloc(f32, MAX_B * 9216);
        eng.mo4k_flat = try a.alloc(f32, MAX_B * 4096);
        eng.logits_flat = try a.alloc(f32, MAX_B * LM_CHUNK);

        if (hrx.getEnvCompat("TRIHELIX_SESSION_DIR", &eng.session_dir_buf)) |sdir| {
            if (sdir.len > 0) {
                eng.session_dir_len = sdir.len;
                printf("  [kv-session] Persistent NVMe session cache enabled: {s}\n", .{sdir});
            }
        }

        return eng;
    }

    pub fn deinit(self: *Qwen4MtpEngine) void {
        const a = self.a;
        for (&self.conc_slots) |*cs| cs.deinit(a);
        for (&self.prefix_slots) |*sl| sl.deinit(a);
        for (&self.recent_tokens) |*rt| rt.deinit(a);
        if (self.dflash) |df| df.deinit();
        self.dflash_state.deinit(a);
        if (self.lm_head_q8p.len > 0) a.free(self.lm_head_q8p);
        self.suffix_idx.deinit();
        self.kv_resident_ids.deinit(a);
        self.fed_ids.deinit(a);
        // Release Vulkan imported-buffer objects BEFORE the host allocations they alias
        // (pf.q_all/g_all/mo4k, kv_k/kv_v). freeBuffer is idempotent, so a second call is harmless.
        if (self.vk_enabled) self.vk_pf.deinit(&self.vk);
        self.pf.deinit(a);
        if (self.has_b16) {
            self.bo_c16.deinit();
            self.bo_b16.deinit();
            self.mexe_b16.deinit();
        }
        a.free(self.logits_flat);
        a.free(self.mo4k_flat);
        a.free(self.fqkv_flat);
        a.free(self.qkvz_flat);
        if (self.kv_v.len > 0) a.free(self.kv_v);
        if (self.kv_k.len > 0) a.free(self.kv_k);
        if (self.kv_v_sc.len > 0) a.free(self.kv_v_sc);
        if (self.kv_k_sc.len > 0) a.free(self.kv_k_sc);
        if (self.kv_v_q8.len > 0) a.free(self.kv_v_q8);
        if (self.kv_k_q8.len > 0) a.free(self.kv_k_q8);
        if (self.dc_boxes.len > 0) a.free(self.dc_boxes);
        for (0..MAX_B - 1) |s| {
            a.free(self.gdn_undos[s]);
            a.free(self.snap_gdn_states[s]);
            a.free(self.snap_gdn_convs[s]);
            if (self.snap_ple[s].conv_hist.len > 0) a.free(self.snap_ple[s].conv_hist);
        }
        a.free(self.gdn_convs);
        a.free(self.gdn_states);
        self.bo_lm_c_all.deinit();
        self.bo_moe_c.deinit();
        self.bo_c4k.deinit();
        self.bo_c6k.deinit();
        self.bo_b4.deinit();
        for (self.lm_bos) |*b| b.deinit();
        a.free(self.lm_bos);
        a.free(self.out_hc_up_q8);
        a.free(self.out_hc_down_q8);
        self.mtp.deinit(a);
        a.free(self.raw_scratch);
        if (self.vk_enabled) {
            for (self.layers) |*lw| lw.freeVk(&self.vk);
            self.vk.deinit();
        }
        for (self.layers) |*lw| lw.deinit(a);
        a.free(self.layers);
        self.ple.deinit(a);
        self.mexe.deinit();
        self.pool.deinit();
        self.tok.deinit();
        if (self.is_xdna) self.xdna.close() else self.gf.close();
        if (comptime hrx.is_supported) {
            if (self.moe_cache_mmap) |p| _ = win.UnmapViewOfFile(@ptrCast(p));
            if (self.moe_cache_mhandle) |mh| _ = win.CloseHandle(mh);
            if (self.moe_cache_fhandle) |fh| _ = win.CloseHandle(fh);
        }
        a.destroy(self);
    }

    fn embedSource(self: *Qwen4MtpEngine) EmbedSource {
        return .{
            .gf = if (self.is_xdna) null else &self.gf,
            .embd_ti = self.embd_ti,
            .raw_s = self.raw_scratch,
            .emb_f16 = self.emb_f16,
            .emb_fh = self.emb_fh,
            .emb_file_off = self.emb_file_off,
        };
    }

    pub fn resetState(self: *Qwen4MtpEngine) void {
        @memset(self.gdn_states, 0.0);
        @memset(self.gdn_convs, 0.0);
        if (self.ple.conv_hist.len > 0) @memset(self.ple.conv_hist, 0.0);
        self.ple.has_prev = false;
        self.ple.has_prev2 = false;
        self.ple.prev_tok_id = 0;
        self.ple.prev2_tok_id = 0;
        self.pending_h = @splat(0.0);
        self.has_last_pred_tok = false;
        self.fed_ids.clearRetainingCapacity();
        self.kv_resident_ids.clearRetainingCapacity();
        self.suffix_idx.reset();
        self.dflash_state.resetContext();
        self.dc_boxes_built = @splat(0);
        self.dc_boxes_kv_base = @splat(std.math.maxInt(usize));
    }

    fn runLmHead(self: *Qwen4MtpEngine, xs_in: *const [MAX_B][HIDDEN]f32, batch: usize, n_chunks: usize, out_ids: *[MAX_B]u32, out_dists: ?*[MAX_B]Dist32) !void {
        return self.runLmHeadEx(xs_in, batch, n_chunks, out_ids, out_dists, null, null, null);
    }

    fn runLmHeadEx(
        self: *Qwen4MtpEngine,
        xs_in: *const [MAX_B][HIDDEN]f32,
        batch: usize,
        n_chunks: usize,
        out_ids: *[MAX_B]u32,
        out_dists: ?*[MAX_B]Dist32,
        slot_samps: ?*const [MAX_B]SamplingParams,
        slot_feds: ?*const [MAX_B][]const u32,
        out_top1_probs: ?*[MAX_B]f32,
    ) !void {
        const lm_npu_full = @min(n_chunks, self.lm_npu_chunks);
        const raw_npu_c: usize = if (n_chunks >= 16) lm_npu_full else if (n_chunks >= 6) (n_chunks + 1) / 2 else n_chunks;
        const use_b16_lm = (self.has_b16 and raw_npu_c <= PF_B16_SLOTS and (batch > 4 or self.dflash != null));
        const npu_chunks: usize = if (batch <= 4 or use_b16_lm) raw_npu_c else 0;
        const cpu_chunks: usize = n_chunks - npu_chunks;
        const use_sampling = if (slot_samps) |ss| blk: {
            var any_s = false;
            for (0..batch) |t| {
                if (!ss[t].isPureGreedy()) any_s = true;
            }
            break :blk any_s;
        } else !self.sampling.isPureGreedy();
        const use_q8_rescore = (self.lm_head_q8p.len > 0);
        const need_shortlist = (use_sampling or use_q8_rescore);

        const Cand64 = struct { val: f32 = -std.math.inf(f32), id: u32 = 0 };
        const Short64 = struct {
            items: [64]Cand64 = @splat(.{}),
            min_val: f32 = -std.math.inf(f32),
            min_idx: usize = 0,
            inline fn push(s: *@This(), v: f32, id: u32) void {
                if (v <= s.min_val) return;
                s.items[s.min_idx] = .{ .val = v, .id = id };
                var mv: f32 = s.items[0].val;
                var mi: usize = 0;
                for (1..64) |i| {
                    if (s.items[i].val < mv) {
                        mv = s.items[i].val;
                        mi = i;
                    }
                }
                s.min_val = mv;
                s.min_idx = mi;
            }
            fn mergeFrom(s: *@This(), o: *const @This()) void {
                for (o.items) |it| {
                    if (it.val > s.min_val) s.push(it.val, it.id);
                }
            }
        };

        var tail_tiles: [MAX_DRAFT_TAIL_TILES]u32 = undefined;
        const n_tail_tiles: usize = if (n_chunks < self.lm_bos.len and self.use_draft_tail)
            self.draft_tail.exportActiveTiles(n_chunks, &tail_tiles)
        else
            0;

        if (npu_chunks > 0) {
            if (use_b16_lm) {
                fillUnivB16Slot(self.bo_b16.ptr, LM_CHUNK, xs_in[0..batch]);
                try self.bo_b16.flushRange(0, B16_SLOT_BYTES);
                for (0..npu_chunks) |c| {
                    const rlm = [3]hrx.BufferRef{
                        self.lm_bos[c].ref(),
                        self.bo_b16.refSlice(0, B16_SLOT_BYTES),
                        self.bo_c16.refSlice(c * C16_SLOT_BYTES_12K, C16_SLOT_BYTES_12K),
                    };
                    try self.ctx.recordDispatch(&self.exe_b16_12k, &rlm);
                    if (c + 1 < npu_chunks) try self.ctx.recordBarrier();
                }
            } else {
                fillUnivB4(&self.bo_b4, HIDDEN, 8, LM_CHUNK, batch, xs_in);
                try self.bo_b4.flushRange(0, 64 + batch * HIDDEN * 2);
                for (0..npu_chunks) |c| {
                    const rlm = [3]hrx.BufferRef{ self.lm_bos[c].ref(), self.bo_b4.ref(), self.bo_lm_c_all.refSlice(c * self.lm_c_stride, self.lm_c_stride) };
                    try self.ctx.recordDispatch(&self.exe_12288, &rlm);
                    if (c + 1 < npu_chunks) try self.ctx.recordBarrier();
                }
            }
            if (cpu_chunks > 0 or n_tail_tiles > 0) try self.ctx.flush();
        }

        var best_val: [MAX_B]f32 = @splat(-std.math.inf(f32));
        for (0..batch) |t| out_ids[t] = 0;
        var short_all: [MAX_B]Short64 = @splat(.{});

        if (cpu_chunks > 0 or n_tail_tiles > 0) {
            var qe_lm: [MAX_B][HIDDEN / 2]i8 = undefined;
            var qo_lm: [MAX_B][HIDDEN / 2]i8 = undefined;
            var dx_lm: [MAX_B][HIDDEN / 32]f32 = undefined;
            var b8_lm: [MAX_B][HIDDEN / 32]f32 = undefined;
            var qrefs_lm: [MAX_B]q4.QuantXIronRef = undefined;
            for (0..batch) |t| qrefs_lm[t] = q4.quantizeXIron(&xs_in[t], &qe_lm[t], &qo_lm[t], &dx_lm[t], &b8_lm[t]);
            const n_tiles_per_chunk = LM_CHUNK / 8;
            const total_cpu_tiles = cpu_chunks * n_tiles_per_chunk;
            const total_work_tiles = total_cpu_tiles + n_tail_tiles;
            const n_blocks: usize = 64;
            const active_blocks: usize = @min(n_blocks, total_work_tiles);
            var blk_val: [n_blocks][MAX_B]f32 = @splat(@splat(-std.math.inf(f32)));
            var blk_id: [n_blocks][MAX_B]u32 = @splat(@splat(0));
            var blk_short: [n_blocks][MAX_B]Short64 = undefined;
            if (need_shortlist) {
                for (0..active_blocks) |bi| for (0..batch) |t| {
                    blk_short[bi][t] = .{};
                };
            }

            const LmCpuCtx = struct {
                bos: []hrx.Buffer,
                c0: usize,
                cpu_tiles: usize,
                tail_p: []const u32,
                batch_n: usize,
                vn: usize,
                qxs: [MAX_B]q4.QuantXIronRef,
                bval: *[n_blocks][MAX_B]f32,
                bid: *[n_blocks][MAX_B]u32,
                bsh: *[n_blocks][MAX_B]Short64,
                do_sh: bool,
                tot_tiles: usize,
                n_blks: usize,
                fn run(bi0: usize, bi1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tb = iron.tileBytes(8, HIDDEN);
                    const tiles_per_blk = (c.tot_tiles + c.n_blks - 1) / c.n_blks;
                    for (bi0..bi1) |bi| {
                        const gt0 = bi * tiles_per_blk;
                        if (gt0 >= c.tot_tiles) continue;
                        const gt1 = @min(gt0 + tiles_per_blk, c.tot_tiles);
                        var bv: [MAX_B]f32 = @splat(-std.math.inf(f32));
                        var bid_l: [MAX_B]u32 = @splat(0);
                        for (gt0..gt1) |w_idx| {
                            const global_tile: usize = if (w_idx < c.cpu_tiles)
                                c.c0 * (LM_CHUNK / 8) + w_idx
                            else
                                c.tail_p[w_idx - c.cpu_tiles];
                            const ci = global_tile / (LM_CHUNK / 8);
                            const lt = global_tile % (LM_CHUNK / 8);
                            const row0 = global_tile * 8;
                            if (row0 >= c.vn) continue;
                            const n_r = @min(@as(usize, 8), c.vn - row0);
                            const tile = c.bos[ci].bytes()[lt * tb .. (lt + 1) * tb];
                            var off: usize = 0;
                            while (off + 4 <= c.batch_n) : (off += 4) {
                                var to: [4][8]f32 = undefined;
                                q4.ironTileMatvecVnni(4, tile, .{ c.qxs[off], c.qxs[off + 1], c.qxs[off + 2], c.qxs[off + 3] }, 8, HIDDEN, &to);
                                inline for (0..4) |k| {
                                    const t = off + k;
                                    for (0..n_r) |r| {
                                        const v = to[k][r];
                                        const id: u32 = @intCast(row0 + r);
                                        if (c.do_sh) c.bsh[bi][t].push(v, id) else if (v > bv[t]) {
                                            bv[t] = v;
                                            bid_l[t] = id;
                                        }
                                    }
                                }
                            }
                            switch (c.batch_n - off) {
                                0 => {},
                                1 => {
                                    var to: [1][8]f32 = undefined;
                                    q4.ironTileMatvecVnni(1, tile, .{c.qxs[off]}, 8, HIDDEN, &to);
                                    for (0..n_r) |r| {
                                        const v = to[0][r];
                                        const id: u32 = @intCast(row0 + r);
                                        if (c.do_sh) c.bsh[bi][off].push(v, id) else if (v > bv[off]) {
                                            bv[off] = v;
                                            bid_l[off] = id;
                                        }
                                    }
                                },
                                2 => {
                                    var to: [2][8]f32 = undefined;
                                    q4.ironTileMatvecVnni(2, tile, .{ c.qxs[off], c.qxs[off + 1] }, 8, HIDDEN, &to);
                                    inline for (0..2) |k| {
                                        const t = off + k;
                                        for (0..n_r) |r| {
                                            const v = to[k][r];
                                            const id: u32 = @intCast(row0 + r);
                                            if (c.do_sh) c.bsh[bi][t].push(v, id) else if (v > bv[t]) {
                                                bv[t] = v;
                                                bid_l[t] = id;
                                            }
                                        }
                                    }
                                },
                                else => {
                                    var to: [3][8]f32 = undefined;
                                    q4.ironTileMatvecVnni(3, tile, .{ c.qxs[off], c.qxs[off + 1], c.qxs[off + 2] }, 8, HIDDEN, &to);
                                    inline for (0..3) |k| {
                                        const t = off + k;
                                        for (0..n_r) |r| {
                                            const v = to[k][r];
                                            const id: u32 = @intCast(row0 + r);
                                            if (c.do_sh) c.bsh[bi][t].push(v, id) else if (v > bv[t]) {
                                                bv[t] = v;
                                                bid_l[t] = id;
                                            }
                                        }
                                    }
                                },
                            }
                        }
                        if (!c.do_sh) {
                            c.bval[bi] = bv;
                            c.bid[bi] = bid_l;
                        }
                    }
                }
            };
            const lctx = LmCpuCtx{
                .bos = self.lm_bos, .c0 = npu_chunks, .cpu_tiles = total_cpu_tiles, .tail_p = tail_tiles[0..n_tail_tiles],
                .batch_n = batch, .vn = self.vocab_size, .qxs = qrefs_lm, .bval = &blk_val, .bid = &blk_id, .bsh = &blk_short,
                .do_sh = need_shortlist, .tot_tiles = total_work_tiles, .n_blks = active_blocks,
            };
            self.pool.parallelFor(active_blocks, LmCpuCtx.run, @ptrCast(&lctx));
            for (0..active_blocks) |bi| {
                for (0..batch) |t| {
                    if (need_shortlist) {
                        short_all[t].mergeFrom(&blk_short[bi][t]);
                    } else if (blk_val[bi][t] > best_val[t]) {
                        best_val[t] = blk_val[bi][t];
                        out_ids[t] = blk_id[bi][t];
                    }
                }
            }
        }

        if (npu_chunks > 0) {
            try self.ctx.synchronize();
            if (use_b16_lm) {
                try self.bo_c16.invalidateRange(0, npu_chunks * C16_SLOT_BYTES_12K);
                for (0..npu_chunks) |c| {
                    const r0 = c * LM_CHUNK;
                    const n_real = @min(LM_CHUNK, self.vocab_size - r0);
                    unpackUnivC16Slot(self.bo_c16.ptr + c * C16_SLOT_BYTES_12K, LM_CHUNK, LM_CHUNK, batch, self.logits_flat);
                    for (0..batch) |t| {
                        const dst = self.logits_flat[t * LM_CHUNK .. t * LM_CHUNK + LM_CHUNK];
                        if (need_shortlist) {
                            for (0..n_real) |i| {
                                if (dst[i] > short_all[t].min_val) short_all[t].push(dst[i], @intCast(r0 + i));
                            }
                        } else {
                            var bv = best_val[t];
                            var bi = out_ids[t];
                            for (0..n_real) |i| {
                                if (dst[i] > bv) {
                                    bv = dst[i];
                                    bi = @intCast(r0 + i);
                                }
                            }
                            best_val[t] = bv;
                            out_ids[t] = bi;
                        }
                    }
                }
            } else {
                try self.bo_lm_c_all.invalidateRange(0, npu_chunks * self.lm_c_stride);
                const sh16: @Vector(8, u5) = @splat(16);
                for (0..npu_chunks) |c| {
                    const r0 = c * LM_CHUNK;
                    const n_real = @min(LM_CHUNK, self.vocab_size - r0);
                    const y_u16: [*]const u16 = @ptrCast(@alignCast(self.bo_lm_c_all.ptr + c * self.lm_c_stride));
                    for (0..batch) |t| {
                        const dst = self.logits_flat[t * LM_CHUNK .. t * LM_CHUNK + LM_CHUNK];
                        const t_off = t * 32;
                        for (0..LM_CHUNK / 8) |ch| {
                            const bc = ch * C4_SLOT_BF16 + t_off;
                            const u8v: @Vector(8, u16) = y_u16[bc..][0..8].*;
                            dst[ch * 8 ..][0..8].* = @bitCast(@as(@Vector(8, u32), u8v) << sh16);
                        }
                        if (need_shortlist) {
                            for (0..n_real) |i| {
                                if (dst[i] > short_all[t].min_val) short_all[t].push(dst[i], @intCast(r0 + i));
                            }
                        } else {
                            var bv = best_val[t];
                            var bi = out_ids[t];
                            for (0..n_real) |i| {
                                if (dst[i] > bv) {
                                    bv = dst[i];
                                    bi = @intCast(r0 + i);
                                }
                            }
                            best_val[t] = bv;
                            out_ids[t] = bi;
                        }
                    }
                }
            }
        }

        if (need_shortlist) {
            const rng = self.prng.random();
            for (0..batch) |t| {
                var topk = TopK32{};
                var bv: f32 = -std.math.inf(f32);
                var bid: u32 = 0;
                var rescored: [64]f32 = @splat(-std.math.inf(f32));
                for (short_all[t].items, 0..) |it, si| {
                    if (!std.math.isFinite(it.val) or it.id >= self.vocab_size) continue;
                    const exact_v = if (use_q8_rescore)
                        q4.dotQ8PlanarRowF32(self.lm_head_q8p, self.vocab_size, it.id, HIDDEN, &xs_in[t])
                    else
                        it.val;
                    rescored[si] = exact_v;
                    if (use_sampling) {
                        topk.push(exact_v, it.id);
                    } else if (exact_v > bv) {
                        bv = exact_v;
                        bid = it.id;
                    }
                }
                if (out_top1_probs) |otp| {
                    var sum_e: f32 = 0.0;
                    if (std.math.isFinite(bv)) {
                        for (rescored) |rv| {
                            if (std.math.isFinite(rv)) sum_e += @exp(rv - bv);
                        }
                    }
                    otp[t] = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
                }
                if (use_sampling) {
                    const sp = if (slot_samps) |ss| ss[t] else self.sampling;
                    const fed = if (slot_feds) |sf| sf[t] else self.fed_ids.items;
                    const dist = Dist32.buildFromTopK(&topk, fed, sp);
                    if (out_dists) |od| od[t] = dist;
                    out_ids[t] = dist.sample(rng);
                } else {
                    out_ids[t] = bid;
                    if (out_dists) |od| od[t] = Dist32.fromDeterministic(bid);
                }
            }
        } else if (out_dists) |od| {
            for (0..batch) |t| od[t] = Dist32.fromDeterministic(out_ids[t]);
        }
    }

    inline fn ironTileMatvecB1To8(
        comptime B: usize,
        comptime mi: usize,
        comptime K: usize,
        tile: []const u8,
        qxs: [B]q4.QuantXIronRef,
        out: *[B][mi]f32,
    ) void {
        if (comptime B <= 4) {
            q4.ironTileMatvecVnni(B, tile, qxs, mi, K, out);
        } else {
            var q0: [4]q4.QuantXIronRef = undefined;
            var q1: [B - 4]q4.QuantXIronRef = undefined;
            inline for (0..4) |t| q0[t] = qxs[t];
            inline for (0..B - 4) |t| q1[t] = qxs[4 + t];
            var o0: [4][mi]f32 = undefined;
            var o1: [B - 4][mi]f32 = undefined;
            q4.ironTileMatvecVnni(4, tile, q0, mi, K, &o0);
            q4.ironTileMatvecVnni(B - 4, tile, q1, mi, K, &o1);
            inline for (0..4) |t| out[t] = o0[t];
            inline for (0..B - 4) |t| out[4 + t] = o1[t];
        }
    }

    fn computeLayerQkvBatch(
        self: *Qwen4MtpEngine,
        comptime B: usize,
        lw: *const Qwen4Layer,
        cur: *const [MAX_B][HIDDEN]f32,
        force_npu_b2: bool,
        out_flat: []f32,
        betas_opt: ?*[B][32]f32,
        decays_opt: ?*[B][32]f32,
    ) !void {
        const M: usize = if (lw.is_full) 9216 else 12288;
        const has_lo = self.dense_q8 and lw.qkv_lo_iron.len > 0;
        if (self.vk_decode and self.vk_enabled and lw.vk_qkv.gpu_addr != 0) {
            const xf16: [*]f16 = @ptrCast(@alignCast(self.vk_pf.x_f16.ptr.?));
            inline for (0..B) |t| q4.storeF32ToF16(xf16[t * HIDDEN .. (t + 1) * HIDDEN], &cur[t]);
            try self.vk.begin();
            self.vk.recordWmmaGemm(.iron_int4, .{
                .w_addr = lw.vk_qkv.gpu_addr,
                .x_addr = self.vk_pf.x_f16.gpu_addr,
                .y_addr = self.vk_pf.y_f32.gpu_addr,
                .M = @intCast(M),
                .N = @intCast(B),
                .K = HIDDEN,
                .param = 8,
                .y_stride = @intCast(M),
                .m_off = 0,
            });
            const do_lo = (has_lo and lw.vk_qkv_lo.gpu_addr != 0);
            if (do_lo) {
                self.vk.recordWmmaGemm(.iron_int4, .{
                    .w_addr = lw.vk_qkv_lo.gpu_addr,
                    .x_addr = self.vk_pf.x_f16.gpu_addr,
                    .y_addr = self.vk_pf.y_f32.gpu_addr + @as(u64, B * M * 4),
                    .M = @intCast(M),
                    .N = @intCast(B),
                    .K = HIDDEN,
                    .param = 8,
                    .y_stride = @intCast(M),
                    .m_off = 0,
                });
            }
            try self.vk.submitAsync();
            if (!lw.is_full) {
                const betas = betas_opt.?;
                const decays = decays_opt.?;
                const ba_rb = (HIDDEN / 32) * 34;
                var cur_slices: [B][]const f32 = undefined;
                inline for (0..B) |t| cur_slices[t] = &cur[t];
                for (0..32) |h| {
                    const bvs = q4.dotQ8F32Batch(B, lw.ssm_ba_q8[h * ba_rb .. (h + 1) * ba_rb], cur_slices);
                    const avs = q4.dotQ8F32Batch(B, lw.ssm_ba_q8[(32 + h) * ba_rb .. (33 + h) * ba_rb], cur_slices);
                    inline for (0..B) |t| {
                        betas[t][h] = sigmoid(bvs[t]);
                        decays[t][h] = @exp(lw.ssm_a[h] * softplus(avs[t] + lw.ssm_dt[h]));
                    }
                }
            }
            try self.vk.waitIdle();
            const y_f32: [*]const f32 = @ptrCast(@alignCast(self.vk_pf.y_f32.ptr.?));
            if (do_lo) {
                const y_lo = y_f32 + B * M;
                var i: usize = 0;
                while (i < B * M) : (i += 16) {
                    out_flat[i..][0..16].* = @as(V16, y_f32[i..][0..16].*) + @as(V16, y_lo[i..][0..16].*);
                }
            } else {
                @memcpy(out_flat[0 .. B * M], y_f32[0 .. B * M]);
            }
            return;
        }
        const use_b16_hi = self.has_b16 and (self.qkv_mode == 3 or (self.qkv_mode != 2 and B > 4));

        if (use_b16_hi) {
            const c_bytes: usize = if (lw.is_full) C16_SLOT_BYTES_9K else C16_SLOT_BYTES_12K;
            fillUnivB16Slot(self.bo_b16.ptr, M, cur[0..B]);
            try self.bo_b16.flushRange(0, B16_SLOT_BYTES);
            const exe = if (lw.is_full) &self.exe_b16_9k else &self.exe_b16_12k;
            const r = [3]hrx.BufferRef{ lw.bo_qkv.ref(), self.bo_b16.refSlice(0, B16_SLOT_BYTES), self.bo_c16.refSlice(0, c_bytes) };
            try self.ctx.recordDispatch(exe, &r);
            try self.ctx.flush();

            if (has_lo) {
                var qe: [B][HIDDEN / 2]i8 = undefined;
                var qo: [B][HIDDEN / 2]i8 = undefined;
                var dx: [B][HIDDEN / 32]f32 = undefined;
                var b8: [B][HIDDEN / 32]f32 = undefined;
                var qrefs: [B]q4.QuantXIronRef = undefined;
                inline for (0..B) |t| qrefs[t] = q4.quantizeXIron(&cur[t], &qe[t], &qo[t], &dx[t], &b8[t]);
                const LoCtx = struct {
                    lo_b: []const u8,
                    qxs: [B]q4.QuantXIronRef,
                    out_f: []f32,
                    stride: usize,
                    fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        const tb = iron.tileBytes(8, HIDDEN);
                        for (t0..t1) |lt| {
                            var to: [B][8]f32 = undefined;
                            ironTileMatvecB1To8(B, 8, HIDDEN, c.lo_b[lt * tb .. (lt + 1) * tb], c.qxs, &to);
                            const row = lt * 8;
                            inline for (0..B) |bi| @memcpy(c.out_f[bi * c.stride + row ..][0..8], &to[bi]);
                        }
                    }
                };
                const lctx = LoCtx{ .lo_b = lw.qkv_lo_iron, .qxs = qrefs, .out_f = out_flat, .stride = M };
                self.pool.parallelFor(M / 8, LoCtx.run, @ptrCast(&lctx));
            }

            if (!lw.is_full) {
                const betas = betas_opt.?;
                const decays = decays_opt.?;
                const ba_rb = (HIDDEN / 32) * 34;
                var cur_slices: [B][]const f32 = undefined;
                inline for (0..B) |t| cur_slices[t] = &cur[t];
                for (0..32) |h| {
                    const bvs = q4.dotQ8F32Batch(B, lw.ssm_ba_q8[h * ba_rb .. (h + 1) * ba_rb], cur_slices);
                    const avs = q4.dotQ8F32Batch(B, lw.ssm_ba_q8[(32 + h) * ba_rb .. (33 + h) * ba_rb], cur_slices);
                    inline for (0..B) |t| {
                        betas[t][h] = sigmoid(bvs[t]);
                        decays[t][h] = @exp(lw.ssm_a[h] * softplus(avs[t] + lw.ssm_dt[h]));
                    }
                }
            }

            try self.ctx.synchronize();
            try self.bo_c16.invalidateRange(0, c_bytes);
            if (has_lo) {
                const y_u16: [*]const u16 = @ptrCast(@alignCast(self.bo_c16.ptr));
                const sh16: @Vector(16, u5) = @splat(16);
                for (0..M / 8) |ch| {
                    const base_c = ch * C16_SLOT_BF16;
                    const row0 = ch * 8;
                    var blk: [8][16]f32 = undefined;
                    inline for (0..8) |ri| {
                        const u16v: @Vector(16, u16) = y_u16[base_c + ri * 16 ..][0..16].*;
                        blk[ri] = @as(V16, @bitCast(@as(@Vector(16, u32), u16v) << sh16));
                    }
                    inline for (0..B) |t| {
                        const dst = out_flat[t * M + row0 ..][0..8];
                        inline for (0..8) |ri| dst[ri] += blk[ri][t];
                    }
                }
            } else {
                unpackUnivC16Slot(self.bo_c16.ptr, M, M, B, out_flat);
            }
            return;
        }

        const npu_rows: usize = if (B > 4)
            0
        else if (lw.is_full)
            (if (force_npu_b2 and B >= 2) @as(usize, 4096) else if (self.qkv_mode == 2) @as(usize, 0) else @as(usize, 4096))
        else
            (if (force_npu_b2 and B >= 2) @as(usize, 6144) else if (self.qkv_mode == 2) @as(usize, 0) else if (self.qkv_mode == 1) @as(usize, 4096) else @as(usize, 6144));
        const npu_bytes = iron.matrixBytes(npu_rows, HIDDEN);
        if (npu_rows > 0) {
            fillUnivB4(&self.bo_b4, HIDDEN, 8, npu_rows, B, cur);
            try self.bo_b4.flushRange(0, 64 + B * HIDDEN * 2);
            const c_out = if (npu_rows == 4096) &self.bo_c4k else &self.bo_c6k;
            const e_g = if (npu_rows == 4096) &self.exe_4096 else &self.exe_6144;
            const r = [3]hrx.BufferRef{ lw.bo_qkv.refSlice(0, npu_bytes), self.bo_b4.ref(), c_out.ref() };
            try self.ctx.recordDispatch(e_g, &r);
            try self.ctx.flush();
        }

        var qe: [B][HIDDEN / 2]i8 = undefined;
        var qo: [B][HIDDEN / 2]i8 = undefined;
        var dx: [B][HIDDEN / 32]f32 = undefined;
        var b8: [B][HIDDEN / 32]f32 = undefined;
        var qrefs: [B]q4.QuantXIronRef = undefined;
        inline for (0..B) |t| qrefs[t] = q4.quantizeXIron(&cur[t], &qe[t], &qo[t], &dx[t], &b8[t]);
        const fuse_lo_in_tail = (has_lo and npu_rows == 0);
        {
            const TailCtx = struct {
                iron_b: []const u8,
                lo_b: []const u8,
                fuse_lo: bool,
                row0: usize,
                stride: usize,
                qxs: [B]q4.QuantXIronRef,
                out_f: []f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tb = iron.tileBytes(8, HIDDEN);
                    for (t0..t1) |lt| {
                        var to: [B][8]f32 = undefined;
                        ironTileMatvecB1To8(B, 8, HIDDEN, c.iron_b[lt * tb .. (lt + 1) * tb], c.qxs, &to);
                        const row = c.row0 + lt * 8;
                        if (c.fuse_lo) {
                            var tlo: [B][8]f32 = undefined;
                            ironTileMatvecB1To8(B, 8, HIDDEN, c.lo_b[lt * tb .. (lt + 1) * tb], c.qxs, &tlo);
                            inline for (0..B) |bi| inline for (0..8) |ri| {
                                c.out_f[bi * c.stride + row + ri] = to[bi][ri] + tlo[bi][ri];
                            };
                        } else {
                            inline for (0..B) |bi| @memcpy(c.out_f[bi * c.stride + row ..][0..8], &to[bi]);
                        }
                    }
                }
            };
            const qctx = TailCtx{
                .iron_b = lw.bo_qkv.bytes()[npu_bytes..], .lo_b = lw.qkv_lo_iron, .fuse_lo = fuse_lo_in_tail,
                .row0 = npu_rows, .stride = M, .qxs = qrefs, .out_f = out_flat,
            };
            self.pool.parallelForStep((M - npu_rows) / 8, 8, TailCtx.run, @ptrCast(&qctx));
        }

        if (!lw.is_full) {
            const betas = betas_opt.?;
            const decays = decays_opt.?;
            const ba_rb = (HIDDEN / 32) * 34;
            var cur_slices: [B][]const f32 = undefined;
            inline for (0..B) |t| cur_slices[t] = &cur[t];
            for (0..32) |h| {
                const bvs = q4.dotQ8F32Batch(B, lw.ssm_ba_q8[h * ba_rb .. (h + 1) * ba_rb], cur_slices);
                const avs = q4.dotQ8F32Batch(B, lw.ssm_ba_q8[(32 + h) * ba_rb .. (33 + h) * ba_rb], cur_slices);
                inline for (0..B) |t| {
                    betas[t][h] = sigmoid(bvs[t]);
                    decays[t][h] = @exp(lw.ssm_a[h] * softplus(avs[t] + lw.ssm_dt[h]));
                }
            }
        }

        if (npu_rows > 0) {
            const c_out = if (npu_rows == 4096) &self.bo_c4k else &self.bo_c6k;
            try self.ctx.synchronize();
            try c_out.invalidate();
            unpackUnivC4(c_out, npu_rows, 8, B, M, out_flat);
        }

        if (has_lo and !fuse_lo_in_tail) {
            const AddLoCtx = struct {
                lo_b: []const u8,
                stride: usize,
                qxs: [B]q4.QuantXIronRef,
                out_f: []f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tb = iron.tileBytes(8, HIDDEN);
                    for (t0..t1) |lt| {
                        var to: [B][8]f32 = undefined;
                        ironTileMatvecB1To8(B, 8, HIDDEN, c.lo_b[lt * tb .. (lt + 1) * tb], c.qxs, &to);
                        const row = lt * 8;
                        inline for (0..B) |bi| {
                            const dst = c.out_f[bi * c.stride + row ..][0..8];
                            inline for (0..8) |ri| dst[ri] += to[bi][ri];
                        }
                    }
                }
            };
            const actx = AddLoCtx{ .lo_b = lw.qkv_lo_iron, .stride = M, .qxs = qrefs, .out_f = out_flat };
            self.pool.parallelForStep(M / 8, 8, AddLoCtx.run, @ptrCast(&actx));
        }
    }

    fn computeLayerOutBatch(
        self: *Qwen4MtpEngine,
        comptime B: usize,
        lw: *const Qwen4Layer,
        mo4k: []const f32,
        bout: *[MAX_B][HIDDEN]f32,
    ) !void {
        const has_lo = self.dense_q8 and lw.out_lo_iron.len > 0;
        if (self.vk_decode and self.vk_enabled and lw.vk_out.gpu_addr != 0) {
            const xf16: [*]f16 = @ptrCast(@alignCast(self.vk_pf.x_f16.ptr.?));
            inline for (0..B) |t| q4.storeF32ToF16(xf16[t * 4096 .. (t + 1) * 4096], mo4k[t * 4096 .. (t + 1) * 4096]);
            try self.vk.begin();
            self.vk.recordWmmaGemm(.iron_int4, .{
                .w_addr = lw.vk_out.gpu_addr,
                .x_addr = self.vk_pf.x_f16.gpu_addr,
                .y_addr = self.vk_pf.y_f32.gpu_addr,
                .M = HIDDEN,
                .N = @intCast(B),
                .K = 4096,
                .param = 4,
                .y_stride = HIDDEN,
                .m_off = 0,
            });
            const do_lo = (has_lo and lw.vk_out_lo.gpu_addr != 0);
            if (do_lo) {
                self.vk.recordWmmaGemm(.iron_int4, .{
                    .w_addr = lw.vk_out_lo.gpu_addr,
                    .x_addr = self.vk_pf.x_f16.gpu_addr,
                    .y_addr = self.vk_pf.y_f32.gpu_addr + @as(u64, B * HIDDEN * 4),
                    .M = HIDDEN,
                    .N = @intCast(B),
                    .K = 4096,
                    .param = 4,
                    .y_stride = HIDDEN,
                    .m_off = 0,
                });
            }
            try self.vk.submitAsync();
            try self.vk.waitIdle();
            const y_f32: [*]const f32 = @ptrCast(@alignCast(self.vk_pf.y_f32.ptr.?));
            const y_lo = y_f32 + B * HIDDEN;
            inline for (0..B) |t| {
                if (do_lo) {
                    var i: usize = 0;
                    while (i < HIDDEN) : (i += 16) {
                        bout[t][i..][0..16].* = @as(V16, y_f32[t * HIDDEN + i ..][0..16].*) + @as(V16, y_lo[t * HIDDEN + i ..][0..16].*);
                    }
                } else {
                    @memcpy(&bout[t], y_f32[t * HIDDEN .. (t + 1) * HIDDEN]);
                }
            }
            return;
        }
        const use_npu_hi = self.has_b16_out and lw.bo_out != null and has_lo and (self.qkv_mode == 3);

        if (use_npu_hi) {
            fillUnivB16K4kSlot(self.bo_b16.ptr, mo4k[0 .. B * 4096], B);
            try self.bo_b16.flushRange(0, B16_SLOT_BYTES);
            const r = [3]hrx.BufferRef{
                lw.bo_out.?.ref(),
                self.bo_b16.refSlice(0, B16_SLOT_BYTES),
                self.bo_c16.refSlice(0, C16_SLOT_BYTES_OUT),
            };
            try self.ctx.recordDispatch(&self.exe_b16_out, &r);
            try self.ctx.flush();
        }

        var qe4: [B][2048]i8 = undefined;
        var qo4: [B][2048]i8 = undefined;
        var dx4: [B][4096 / 32]f32 = undefined;
        var b84: [B][4096 / 32]f32 = undefined;
        var qrefs4: [B]q4.QuantXIronRef = undefined;
        inline for (0..B) |t| qrefs4[t] = q4.quantizeXIron(mo4k[t * 4096 .. (t + 1) * 4096], &qe4[t], &qo4[t], &dx4[t], &b84[t]);

        const OutCpuCtx = struct {
            hi_b: []const u8,
            lo_b: []const u8,
            do_hi: bool,
            do_lo: bool,
            qxs: [B]q4.QuantXIronRef,
            out_p: *[MAX_B][HIDDEN]f32,
            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                const tb = iron.tileBytes(4, 4096);
                for (t0..t1) |t| {
                    if (c.do_hi and c.do_lo) {
                        var th: [B][4]f32 = undefined;
                        var tl: [B][4]f32 = undefined;
                        ironTileMatvecB1To8(B, 4, 4096, c.hi_b[t * tb .. (t + 1) * tb], c.qxs, &th);
                        ironTileMatvecB1To8(B, 4, 4096, c.lo_b[t * tb .. (t + 1) * tb], c.qxs, &tl);
                        inline for (0..B) |bi| inline for (0..4) |ri| {
                            c.out_p[bi][t * 4 + ri] = th[bi][ri] + tl[bi][ri];
                        };
                    } else if (c.do_lo) {
                        var tl: [B][4]f32 = undefined;
                        ironTileMatvecB1To8(B, 4, 4096, c.lo_b[t * tb .. (t + 1) * tb], c.qxs, &tl);
                        inline for (0..B) |bi| @memcpy(c.out_p[bi][t * 4 .. (t + 1) * 4], &tl[bi]);
                    } else {
                        var th: [B][4]f32 = undefined;
                        ironTileMatvecB1To8(B, 4, 4096, c.hi_b[t * tb .. (t + 1) * tb], c.qxs, &th);
                        inline for (0..B) |bi| @memcpy(c.out_p[bi][t * 4 .. (t + 1) * 4], &th[bi]);
                    }
                }
            }
        };
        const octx = OutCpuCtx{
            .hi_b = lw.out_iron, .lo_b = lw.out_lo_iron,
            .do_hi = !use_npu_hi, .do_lo = has_lo, .qxs = qrefs4, .out_p = bout,
        };
        self.pool.parallelForStep(HIDDEN / 4, 16, OutCpuCtx.run, @ptrCast(&octx));

        if (use_npu_hi) {
            try self.ctx.synchronize();
            try self.bo_c16.invalidateRange(0, C16_SLOT_BYTES_OUT);
            const y_u16: [*]const u16 = @ptrCast(@alignCast(self.bo_c16.ptr));
            const sh16: @Vector(8, u5) = @splat(16);
            for (0..HIDDEN / 4) |ch| {
                const base_c = ch * C16_SLOT_BF16;
                const row0 = ch * 4;
                var blk: [4][8]f32 = undefined;
                inline for (0..4) |r| {
                    const v8_u16: @Vector(8, u16) = y_u16[base_c + r * 8 ..][0..8].*;
                    blk[r] = @as(V8, @bitCast(@as(@Vector(8, u32), v8_u16) << sh16));
                }
                inline for (0..B) |t| {
                    inline for (0..4) |r| bout[t][row0 + r] += blk[r][t];
                }
            }
        }
    }

    fn computeLayerMoeBatch(
        self: *Qwen4MtpEngine,
        comptime B: usize,
        lw: *const Qwen4Layer,
        cur: *const [MAX_B][HIDDEN]f32,
        top_idx: *const [MAX_B][TOP_K]u16,
        top_w: *const [MAX_B][TOP_K]f32,
        bout: *[MAX_B][HIDDEN]f32,
    ) !void {
        if (!(self.vk_decode and self.vk_enabled and lw.vk_moe.gpu_addr != 0 and lw.shexp_gu_q8.len > 0)) {
            return runBatchedMoe(B, self.ctx, &self.pool, lw, &self.exe_sgu, &self.bo_b4, &self.bo_moe_c, self.moe_c_stride, self.moe_npu_req, cur, top_idx, top_w, bout);
        }
        const UniqueVkExp = struct { eid: usize, cnt: u8, toks: [MAX_B]u8, slots: [MAX_B]u8 };
        var ulist: [MAX_B * TOP_K]UniqueVkExp = undefined;
        var n_uniq: usize = 0;
        for (0..B) |t| {
            for (0..TOP_K) |k| {
                const e: usize = top_idx[t][k];
                var found: ?usize = null;
                for (0..n_uniq) |u| {
                    if (ulist[u].eid == e) {
                        found = u;
                        break;
                    }
                }
                if (found) |u| {
                    const ci = ulist[u].cnt;
                    ulist[u].toks[ci] = @intCast(t);
                    ulist[u].slots[ci] = @intCast(k);
                    ulist[u].cnt = ci + 1;
                } else {
                    var nu = UniqueVkExp{ .eid = e, .cnt = 1, .toks = @splat(0), .slots = @splat(0) };
                    nu.toks[0] = @intCast(t);
                    nu.slots[0] = @intCast(k);
                    ulist[n_uniq] = nu;
                    n_uniq += 1;
                }
            }
        }

        const xf16: [*]f16 = @ptrCast(@alignCast(self.vk_pf.x_f16.ptr.?));
        if (lw.exp_rot) |rot| {
            const su_exp = rot[0..HIDDEN];
            var cur_rot: [HIDDEN]f32 = undefined;
            inline for (0..B) |t| {
                q4.fwht128ScaleIn(&cur_rot, &cur[t], su_exp);
                q4.storeF32ToF16(xf16[t * HIDDEN .. (t + 1) * HIDDEN], &cur_rot);
            }
        } else {
            inline for (0..B) |t| q4.storeF32ToF16(xf16[t * HIDDEN .. (t + 1) * HIDDEN], &cur[t]);
        }

        const jobs: [*][4]u32 = @ptrCast(@alignCast(self.vk_pf.moe_jobs.ptr.?));
        const pairs: [*]u32 = @ptrCast(@alignCast(self.vk_pf.moe_pairs.ptr.?));
        const sw: [*]f32 = @ptrCast(@alignCast(self.vk_pf.moe_sw.ptr.?));
        @memset(sw[0 .. B * TOP_K], 0.0);
        var p_off: u32 = 0;
        var max_cnt: u32 = 1;
        for (0..n_uniq) |ji| {
            const u = &ulist[ji];
            const cnt: u32 = u.cnt;
            if (cnt > max_cnt) max_cnt = cnt;
            jobs[ji] = .{ @intCast(u.eid), p_off, cnt, 0 };
            for (0..u.cnt) |k| {
                const tok = u.toks[k];
                const sl = u.slots[k];
                const pair_idx: u32 = @as(u32, tok) * @as(u32, TOP_K) + @as(u32, sl);
                pairs[p_off + @as(u32, @intCast(k))] = pair_idx;
                sw[pair_idx] = top_w[tok][sl];
            }
            p_off += cnt;
        }

        try self.vk.begin();
        self.vk.recordMoeWmma(false, .{
            .w_base_addr = lw.vk_moe.gpu_addr,
            .x_addr = self.vk_pf.x_f16.gpu_addr,
            .y_addr = self.vk_pf.moe_gu.gpu_addr,
            .jobs_addr = self.vk_pf.moe_jobs.gpu_addr,
            .pairs_addr = self.vk_pf.moe_pairs.gpu_addr,
            .M = 2 * EXP_FF,
            .K = HIDDEN,
            .mi = 8,
            .exp_stride_bytes = @intCast(2 * EXP_SLAB_BYTES),
        }, @intCast(n_uniq), max_cnt);
        try self.vk.submitAsync();

        // Overlap Planar Q8 shared expert on Zen 5 while GPU computes GU!
        var sh_gates: [B]f32 = undefined;
        var sh_out: [B][HIDDEN]f32 = undefined;
        {
            var sh_q_in: [B][HIDDEN]i8 = undefined;
            var sh_dx_in: [B][HIDDEN / 32]f32 = undefined;
            var sh_b_in: [B][HIDDEN / 32]f32 = undefined;
            var sh_qrefs_in: [B]q4.QuantXQ8Ref = undefined;
            inline for (0..B) |t| {
                sh_gates[t] = sigmoid(q4.dotF32(&lw.shexp_gate_inp, &cur[t]));
                sh_qrefs_in[t] = q4.quantizeXQ8(&cur[t], &sh_q_in[t], &sh_dx_in[t], &sh_b_in[t]);
            }
            var sh_gu: [B][2 * EXP_FF]f32 = undefined;
            for (0..(2 * EXP_FF) / 4) |qi| {
                const i = qi * 4;
                const s4 = q4.dotQ8Planar4xB(B, HIDDEN, lw.shexp_gu_q8, 2 * EXP_FF, i, sh_qrefs_in);
                inline for (0..4) |j| inline for (0..B) |t| {
                    sh_gu[t][i + j] = s4[j][t];
                };
            }
            var smid: [B][EXP_FF]f32 = undefined;
            var sh_q: [B][EXP_FF]i8 = undefined;
            var sh_dx: [B][EXP_FF / 32]f32 = undefined;
            var sh_b128: [B][EXP_FF / 32]f32 = undefined;
            var sh_qrefs: [B]q4.QuantXQ8Ref = undefined;
            inline for (0..B) |t| {
                q4.swiglu(&smid[t], sh_gu[t][0..EXP_FF], sh_gu[t][EXP_FF .. 2 * EXP_FF]);
                sh_qrefs[t] = q4.quantizeXQ8(&smid[t], &sh_q[t], &sh_dx[t], &sh_b128[t]);
            }
            for (0..HIDDEN / 4) |qi| {
                const i = qi * 4;
                const s4 = q4.dotQ8Planar4xB(B, EXP_FF, lw.shexp_down_q8, HIDDEN, i, sh_qrefs);
                inline for (0..4) |j| inline for (0..B) |t| {
                    sh_out[t][i + j] = sh_gates[t] * s4[j][t];
                };
            }
        }

        try self.vk.waitIdle();
        if (lw.exp_rot) |rot| {
            const gu_f32: [*]const f32 = @ptrCast(@alignCast(self.vk_pf.moe_gu.ptr.?));
            const mid_f16: [*]f16 = @ptrCast(@alignCast(self.vk_pf.moe_mid.ptr.?));
            var gl: [EXP_FF]f32 = undefined;
            var ul_v: [EXP_FF]f32 = undefined;
            var swi_v: [EXP_FF]f32 = undefined;
            var mr: [EXP_FF]f32 = undefined;
            for (0..@as(usize, p_off)) |pi| {
                const pidx: usize = pairs[pi];
                @memcpy(&gl, gu_f32[pidx * 1024 .. pidx * 1024 + EXP_FF]);
                @memcpy(&ul_v, gu_f32[pidx * 1024 + EXP_FF .. (pidx + 1) * 1024]);
                q4.fwht128ScaleOutInPlace(&gl, rot[HIDDEN .. HIDDEN + EXP_FF]);
                q4.fwht128ScaleOutInPlace(&ul_v, rot[HIDDEN + EXP_FF .. HIDDEN + 2 * EXP_FF]);
                q4.swiglu(&swi_v, &gl, &ul_v);
                q4.fwht128ScaleIn(&mr, &swi_v, rot[HIDDEN + 2 * EXP_FF .. HIDDEN + 3 * EXP_FF]);
                q4.storeF32ToF16(mid_f16[pidx * EXP_FF .. (pidx + 1) * EXP_FF], &mr);
            }
        }

        try self.vk.begin();
        if (lw.exp_rot == null) {
            self.vk.recordMoeSwiglu(.{
                .gu_addr = self.vk_pf.moe_gu.gpu_addr,
                .mid_addr = self.vk_pf.moe_mid.gpu_addr,
                .total_pairs = @intCast(B * TOP_K),
                .exp_ff = EXP_FF,
            });
            self.vk.recordBarrier();
        }
        self.vk.recordMoeWmma(true, .{
            .w_base_addr = lw.vk_moe_dn_addr,
            .x_addr = self.vk_pf.moe_mid.gpu_addr,
            .y_addr = self.vk_pf.moe_dn.gpu_addr,
            .jobs_addr = self.vk_pf.moe_jobs.gpu_addr,
            .pairs_addr = self.vk_pf.moe_pairs.gpu_addr,
            .M = HIDDEN,
            .K = EXP_FF,
            .mi = 32,
            .exp_stride_bytes = @intCast(EXP_SLAB_BYTES),
        }, @intCast(n_uniq), max_cnt);
        self.vk.recordBarrier();
        self.vk.recordMoeReduce(.{
            .dn_addr = self.vk_pf.moe_dn.gpu_addr,
            .slot_w_addr = self.vk_pf.moe_sw.gpu_addr,
            .bout_addr = self.vk_pf.moe_bout.gpu_addr,
            .N = @intCast(B),
            .hidden = HIDDEN,
        });
        try self.vk.submitAsync();
        try self.vk.waitIdle();

        const vk_bo: [*]const f32 = @ptrCast(@alignCast(self.vk_pf.moe_bout.ptr.?));
        inline for (0..B) |t| {
            @memcpy(&bout[t], vk_bo[t * HIDDEN .. (t + 1) * HIDDEN]);
            if (lw.exp_rot) |rot| q4.fwht128ScaleOutInPlace(&bout[t], rot[HIDDEN + 3 * EXP_FF .. HIDDEN + 3 * EXP_FF + HIDDEN]);
            var i: usize = 0;
            while (i < HIDDEN) : (i += 16) {
                bout[t][i..][0..16].* = @as(V16, bout[t][i..][0..16].*) + @as(V16, sh_out[t][i..][0..16].*);
            }
        }
    }

    fn computeLayerRouterBatch(
        self: *Qwen4MtpEngine,
        comptime B: usize,
        lw: *const Qwen4Layer,
        cur: *const [MAX_B][HIDDEN]f32,
        top_idx: *[MAX_B][TOP_K]u16,
        top_w: *[MAX_B][TOP_K]f32,
    ) void {
        var logits_b: [B][N_EXP]f32 = undefined;
        if (lw.router_f32.len == N_EXP * HIDDEN) {
            var cur_s: [B][]const f32 = undefined;
            inline for (0..B) |t| cur_s[t] = &cur[t];
            const RfCtx = struct {
                rw: []const f32,
                xs: [B][]const f32,
                out: *[B][N_EXP]f32,
                fn run(e0: usize, e1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (e0..e1) |e| {
                        const vb = q4.dotF32Batch(B, c.rw[e * HIDDEN .. (e + 1) * HIDDEN], c.xs);
                        inline for (0..B) |t| c.out[t][e] = vb[t];
                    }
                }
            };
            const rfctx = RfCtx{ .rw = lw.router_f32, .xs = cur_s, .out = &logits_b };
            self.pool.parallelFor(N_EXP, RfCtx.run, @ptrCast(&rfctx));
        } else {
            var cur_q: [B][HIDDEN]i8 = undefined;
            var cur_dx: [B][HIDDEN / 32]f32 = undefined;
            var cur_b128: [B][HIDDEN / 32]f32 = undefined;
            var cur_qrefs: [B]q4.QuantXQ8Ref = undefined;
            inline for (0..B) |t| cur_qrefs[t] = q4.quantizeXQ8(&cur[t], &cur_q[t], &cur_dx[t], &cur_b128[t]);
            const RCtx = struct {
                qxs: [B]q4.QuantXQ8Ref,
                rw_pl: []const u8,
                out: *[B][N_EXP]f32,
                fn run(q0: usize, q1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (q0..q1) |qi| {
                        const e = qi * 4;
                        const v4 = q4.dotQ8Planar4xB(B, HIDDEN, c.rw_pl, N_EXP, e, c.qxs);
                        inline for (0..4) |j| inline for (0..B) |t| {
                            c.out[t][e + j] = v4[j][t];
                        };
                    }
                }
            };
            const rctx = RCtx{ .qxs = cur_qrefs, .rw_pl = lw.router_q8, .out = &logits_b };
            self.pool.parallelFor(N_EXP / 4, RCtx.run, @ptrCast(&rctx));
        }
        inline for (0..B) |t| selectTopK(&logits_b[t], &top_idx[t], &top_w[t]);
    }

    fn stepForwardBatch(
        self: *Qwen4MtpEngine,
        comptime B: usize,
        tok_ids: [B]u32,
        pos0: usize,
        save_snaps: bool,
        compute_logits: bool,
        out_h: *[MAX_B][HC_DIM]f32,
        out_preds: *[MAX_B]u32,
        out_dists: ?*[MAX_B]Dist32,
        prof: ?*Prof,
    ) !void {
        @setEvalBranchQuota(32768);
        var ts: f64 = 0;
        var rhc: [MAX_B][HC_DIM]f32 = undefined;
        var cur: [MAX_B][HIDDEN]f32 = undefined;
        var inj: [MAX_B][HC]f32 = undefined;
        var bout: [MAX_B][HIDDEN]f32 = undefined;

        var emb: [HIDDEN]f32 = undefined;
        const esrc = self.embedSource();
        inline for (0..B) |t| {
            try esrc.readRow(tok_ids[t], &emb);
            for (0..HC) |c| @memcpy(rhc[t][c * HIDDEN .. (c + 1) * HIDDEN], &emb);
        }

        var gdn_idx: usize = 0;
        var full_idx: usize = 0;

        if (self.gather_early) self.ple.prefetchBatch(B, tok_ids);
        for (self.layers, 0..) |*lw, l| {
            if (l == self.ple.layer_idx) {
                if (prof != null) ts = nowUs(self.freq);
                try self.ple.applyBatch(B, &self.pool, tok_ids, &rhc, &self.snap_ple, save_snaps, self.rms_eps);
                if (prof) |p| p.ple_us += nowUs(self.freq) - ts;
            }

            if (prof != null) ts = nowUs(self.freq);
            hcMixBatch(B, &self.pool, &rhc, &lw.hc_attn_norm, &lw.hc_attn, self.rms_eps, &cur, &inj);
            if (self.dflash) |df| {
                if (df.tapSlotForLayer(l)) |tslot| {
                    inline for (0..B) |t| @memcpy(self.dflash_taps[t][tslot * HIDDEN .. (tslot + 1) * HIDDEN], &cur[t]);
                }
            }
            if (prof) |p| p.hc_us += nowUs(self.freq) - ts;

            if (lw.is_full) {
                if (prof != null) ts = nowUs(self.freq);
                try self.computeLayerQkvBatch(B, lw, &cur, false, self.fqkv_flat, null, null);
                if (prof) |p| p.npu_qkv_us += nowUs(self.freq) - ts;

                if (prof != null) ts = nowUs(self.freq);
                const kv_stride = self.max_ctx * 512;
                const kv_off = full_idx * kv_stride + self.cur_kv_base * 512;
                const kv_rem = self.max_ctx - self.cur_kv_base;
                const sc_off = kv_off / 32;
                var kv_view: KvSlice = if (self.kv_mode == .q8) .{
                    .mode = .q8,
                    .kk_q8 = self.kv_k_q8[kv_off .. kv_off + kv_rem * 512],
                    .kk_sc = self.kv_k_sc[sc_off .. sc_off + kv_rem * 16],
                    .kv_q8 = self.kv_v_q8[kv_off .. kv_off + kv_rem * 512],
                    .kv_sc = self.kv_v_sc[sc_off .. sc_off + kv_rem * 16],
                } else .{
                    .mode = .f16,
                    .kk_f16 = self.kv_k[kv_off .. kv_off + kv_rem * 512],
                    .kv_f16 = self.kv_v[kv_off .. kv_off + kv_rem * 512],
                };
                const inv_s: f32 = 1.0 / @sqrt(@as(f32, 256.0));
                var q_all: [B][4096]f32 = undefined;
                var g_all: [B][4096]f32 = undefined;
                inline for (0..B) |t| {
                    const fqkv_v = self.fqkv_flat[t * 9216 .. (t + 1) * 9216];
                    const pos = pos0 + t;
                    for (0..16) |h| {
                        @memcpy(q_all[t][h * 256 .. (h + 1) * 256], fqkv_v[h * 512 .. h * 512 + 256]);
                        @memcpy(g_all[t][h * 256 .. (h + 1) * 256], fqkv_v[h * 512 + 256 .. (h + 1) * 512]);
                        q4.rmsNorm(q_all[t][h * 256 .. (h + 1) * 256], q_all[t][h * 256 .. (h + 1) * 256], &lw.q_norm, self.rms_eps);
                    }
                    const k_vec = fqkv_v[8192..8704];
                    const v_vec = fqkv_v[8704..9216];
                    for (0..2) |h| q4.rmsNorm(k_vec[h * 256 .. (h + 1) * 256], k_vec[h * 256 .. (h + 1) * 256], &lw.k_norm, self.rms_eps);
                    applyPartialRope(&q_all[t], 16, 256, self.n_rot, pos, self.rope_theta);
                    applyPartialRope(k_vec, 2, 256, self.n_rot, pos, self.rope_theta);
                    if (self.kv_mode == .q8) {
                        kv_cache.quantizeF32ToQ8Block32(self.kv_k_q8[kv_off + pos * 512 ..][0..512], self.kv_k_sc[sc_off + pos * 16 ..][0..16], k_vec);
                        kv_cache.quantizeF32ToQ8Block32(self.kv_v_q8[kv_off + pos * 512 ..][0..512], self.kv_v_sc[sc_off + pos * 16 ..][0..16], v_vec);
                    } else {
                        q4.storeF32ToF16(self.kv_k[kv_off + pos * 512 ..][0..512], k_vec);
                        q4.storeF32ToF16(self.kv_v[kv_off + pos * 512 ..][0..512], v_vec);
                    }
                }
                const dc_hot_tokens: usize = 512;
                if (self.dcbox_min_ctx > 0 and pos0 >= self.dcbox_min_ctx and pos0 > dc_hot_tokens + 32) {
                    const cold_blocks = (pos0 - dc_hot_tokens) / kv_cache.DC_BOX_BLOCK_TOKENS;
                    const boxes = self.ensureDcBoxes(full_idx, self.cur_kv_base, cold_blocks);
                    if (boxes.len > 0) {
                        kv_view.dc_boxes = boxes;
                        kv_view.dc_box_stride = self.max_ctx / kv_cache.DC_BOX_BLOCK_TOKENS;
                        kv_view.dc_cold_blocks = cold_blocks;
                        kv_view.dc_min_ctx = self.dcbox_min_ctx;
                    }
                }
                runF16GqaFlash(B, &self.pool, &q_all, &g_all, kv_view, self.mo4k_flat, pos0, inv_s);
                full_idx += 1;
                if (prof) |p| p.gdn_attn_us += nowUs(self.freq) - ts;
            } else {
                if (prof != null) ts = nowUs(self.freq);
                var betas: [B][32]f32 = undefined;
                var decays: [B][32]f32 = undefined;
                try self.computeLayerQkvBatch(B, lw, &cur, false, self.qkvz_flat, &betas, &decays);
                if (prof) |p| p.npu_qkv_us += nowUs(self.freq) - ts;

                if (prof != null) ts = nowUs(self.freq);
                const chist = self.gdn_convs[gdn_idx * 3 * 8192 .. (gdn_idx + 1) * 3 * 8192];
                const inv_sq128: f32 = 1.0 / @sqrt(@as(f32, 128.0));
                // Single channel-parallel barrier across all B tokens (eliminates 210 barriers/step + 20 MB serial memcpy
                // and keeps conv_w & conv_hist 100% register/L1D-resident across B=8!)
                const ConvBatchCtx = struct {
                    qkvz_all: []f32,
                    ch: []f32,
                    cw: []const f32,
                    snaps: *const [MAX_B - 1][]f32,
                    g_off: usize,
                    do_snap: bool,
                    fn run(b0: usize, b1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (b0..b1) |bi| {
                            const c_i = bi * 16;
                            var w0_a: [16]f32 = undefined;
                            var w1_a: [16]f32 = undefined;
                            var w2_a: [16]f32 = undefined;
                            var w3_a: [16]f32 = undefined;
                            inline for (0..16) |k| {
                                const w = c.cw[(c_i + k) * 4 ..][0..4];
                                w0_a[k] = w[0];
                                w1_a[k] = w[1];
                                w2_a[k] = w[2];
                                w3_a[k] = w[3];
                            }
                            const w0: V16 = w0_a;
                            const w1: V16 = w1_a;
                            const w2: V16 = w2_a;
                            const w3: V16 = w3_a;
                            var h0: V16 = c.ch[c_i..][0..16].*;
                            var h1: V16 = c.ch[8192 + c_i ..][0..16].*;
                            var h2: V16 = c.ch[2 * 8192 + c_i ..][0..16].*;
                            inline for (0..B) |t| {
                                const qv = c.qkvz_all[t * 12288 .. (t + 1) * 12288];
                                const x0: V16 = qv[c_i..][0..16].*;
                                const acc = @mulAdd(V16, h0, w0, @mulAdd(V16, h1, w1, @mulAdd(V16, h2, w2, x0 * w3)));
                                h0 = h1;
                                h1 = h2;
                                h2 = x0;
                                qv[c_i..][0..16].* = acc * q4.fastSigmoidV16(acc);
                                if (comptime B > 1) {
                                    if (c.do_snap and t + 1 < B) {
                                        const sn = c.snaps[t][c.g_off .. c.g_off + 3 * 8192];
                                        sn[c_i..][0..16].* = h0;
                                        sn[8192 + c_i ..][0..16].* = h1;
                                        sn[2 * 8192 + c_i ..][0..16].* = h2;
                                    }
                                }
                            }
                            c.ch[c_i..][0..16].* = h0;
                            c.ch[8192 + c_i ..][0..16].* = h1;
                            c.ch[2 * 8192 + c_i ..][0..16].* = h2;
                        }
                    }
                };
                const cvctx = ConvBatchCtx{
                    .qkvz_all = self.qkvz_flat,
                    .ch = chist,
                    .cw = lw.ssm_conv_w,
                    .snaps = &self.snap_gdn_convs,
                    .g_off = gdn_idx * 3 * 8192,
                    .do_snap = save_snaps,
                };
                self.pool.parallelForStep(8192 / 16, 16, ConvBatchCtx.run, @ptrCast(&cvctx));
                inline for (0..B) |t| {
                    const qkvz_v = self.qkvz_flat[t * 12288 .. (t + 1) * 12288];
                    for (0..16) |h| {
                        const qh = qkvz_v[h * 128 .. (h + 1) * 128];
                        const kh = qkvz_v[2048 + h * 128 .. 2048 + (h + 1) * 128];
                        l2NormInPlace(qh, self.rms_eps);
                        l2NormInPlace(kh, self.rms_eps);
                        for (qh) |*v| v.* *= inv_sq128;
                    }
                }

                const st_off = gdn_idx * 32 * 128 * 128;
                const g_layer_idx = gdn_idx;
                const GdnBatchCtx = struct {
                    qkvz_all: []const f32,
                    st_live: []f32,
                    undos: *const [MAX_B - 1][]GdnUndo,
                    snaps: *const [MAX_B - 1][]f32,
                    g_l: usize,
                    st_base: usize,
                    do_snap: bool,
                    mo_all: []f32,
                    dec_p: *const [B][32]f32,
                    bet_p: *const [B][32]f32,
                    snorm_p: *const [128]f32,
                    eps_p: f32,
                    fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (h0..h1) |h| {
                            const qkh = h & 15;
                            const h_off = h * 128 * 128;
                            const Sh = c.st_live[c.st_base + h_off .. c.st_base + h_off + 128 * 128];
                            const u_idx = c.g_l * 32 + h;
                            inline for (0..B) |t| {
                                const qkvz_t = c.qkvz_all[t * 12288 .. (t + 1) * 12288];
                                const qh = qkvz_t[qkh * 128 .. (qkh + 1) * 128];
                                const kh = qkvz_t[2048 + qkh * 128 .. 2048 + (qkh + 1) * 128];
                                const vh = qkvz_t[4096 + h * 128 .. 4096 + (h + 1) * 128];
                                const zh = qkvz_t[8192 + h * 128 .. 8192 + (h + 1) * 128];
                                const oh = c.mo_all[t * 4096 + h * 128 .. t * 4096 + (h + 1) * 128];
                                const dec_s = c.dec_p[t][h];
                                const dec_v: V16 = @splat(dec_s);
                                const beta = c.bet_p[t][h];

                                if (comptime B > 1) {
                                    if (c.do_snap and t >= 1) {
                                        var ur = &c.undos[t - 1][u_idx];
                                        if (dec_s >= 0.05) {
                                            ur.inv_d = 1.0 / dec_s;
                                            @memcpy(&ur.k, kh);
                                        } else {
                                            ur.inv_d = 0.0;
                                            @memcpy(c.snaps[t - 1][c.st_base + h_off .. c.st_base + h_off + 128 * 128], Sh);
                                        }
                                    }
                                }

                                for (0..128) |rv| {
                                    const row = Sh[rv * 128 .. (rv + 1) * 128];
                                    var pred_v: V16 = @splat(0.0);
                                    var i: usize = 0;
                                    while (i < 128) : (i += 16) {
                                        const sc_s = @as(V16, row[i..][0..16].*) * dec_v;
                                        row[i..][0..16].* = sc_s;
                                        pred_v = @mulAdd(V16, sc_s, kh[i..][0..16].*, pred_v);
                                    }
                                    const delta_s = beta * (vh[rv] - @reduce(.Add, pred_v));
                                    if (comptime B > 1) {
                                        if (c.do_snap and t >= 1) c.undos[t - 1][u_idx].delta[rv] = delta_s;
                                    }
                                    const delta_v: V16 = @splat(delta_s);
                                    var ov_v: V16 = @splat(0.0);
                                    i = 0;
                                    while (i < 128) : (i += 16) {
                                        const upd = @mulAdd(V16, delta_v, kh[i..][0..16].*, row[i..][0..16].*);
                                        row[i..][0..16].* = upd;
                                        ov_v = @mulAdd(V16, upd, qh[i..][0..16].*, ov_v);
                                    }
                                    oh[rv] = @reduce(.Add, ov_v);
                                }
                                q4.rmsNorm(oh, oh, c.snorm_p, c.eps_p);
                                var zi: usize = 0;
                                while (zi < 128) : (zi += 16) {
                                    oh[zi..][0..16].* = @as(V16, oh[zi..][0..16].*) * q4.fastSigmoidV16(zh[zi..][0..16].*);
                                }
                            }
                        }
                    }
                };
                const gctx = GdnBatchCtx{
                    .qkvz_all = self.qkvz_flat, .st_live = self.gdn_states, .undos = &self.gdn_undos,
                    .snaps = &self.snap_gdn_states, .g_l = g_layer_idx, .st_base = st_off,
                    .do_snap = save_snaps, .mo_all = self.mo4k_flat, .dec_p = &decays, .bet_p = &betas,
                    .snorm_p = &lw.ssm_norm, .eps_p = self.rms_eps,
                };
                self.pool.parallelForStep(32, 1, GdnBatchCtx.run, @ptrCast(&gctx));
                gdn_idx += 1;
                if (prof) |p| p.gdn_attn_us += nowUs(self.freq) - ts;
            }

            if (prof != null) ts = nowUs(self.freq);
            try self.computeLayerOutBatch(B, lw, self.mo4k_flat, &bout);
            if (prof) |p| p.out_cpu_us += nowUs(self.freq) - ts;

            if (prof != null) ts = nowUs(self.freq);
            hcCombineBatchPool(B, &self.pool, &rhc, &bout, &inj);
            hcMixBatch(B, &self.pool, &rhc, &lw.hc_ffn_norm, &lw.hc_ffn, self.rms_eps, &cur, &inj);
            if (prof) |p| p.hc_us += nowUs(self.freq) - ts;

            if (prof != null) ts = nowUs(self.freq);
            var top_idx: [MAX_B][TOP_K]u16 = undefined;
            var top_w: [MAX_B][TOP_K]f32 = undefined;
            self.computeLayerRouterBatch(B, lw, &cur, &top_idx, &top_w);
            if (prof) |p| p.router_us += nowUs(self.freq) - ts;

            if (prof != null) ts = nowUs(self.freq);
            try self.computeLayerMoeBatch(B, lw, &cur, &top_idx, &top_w, &bout);
            hcCombineBatchPool(B, &self.pool, &rhc, &bout, &inj);
            if (prof) |p| p.moe_us += nowUs(self.freq) - ts;
        }

        inline for (0..B) |t| @memcpy(&out_h[t], &rhc[t]);
        if (!compute_logits) return;

        if (prof != null) ts = nowUs(self.freq);
        hcMixQ8Batch(B, &self.pool, &rhc, &self.out_hc_norm, self.out_hc_down_q8, self.out_hc_up_q8, self.rms_eps, &cur, null);
        try self.runLmHead(&cur, B, self.lm_bos.len, out_preds, out_dists);
        if (prof) |p| {
            p.lm_us += nowUs(self.freq) - ts;
            p.verify_steps += 1;
        }
    }

    fn discoverLcpCheckpoint(self: *const Qwen4MtpEngine, prompt_ids: []const u32, already_cached: usize) usize {
        var best_lcp: usize = 0;
        for (&self.recent_tokens) |*rt| {
            const prev = rt.items;
            if (prev.len == 0) continue;
            const limit = @min(prompt_ids.len, prev.len);
            var lcp: usize = 0;
            while (lcp < limit and prompt_ids[lcp] == prev[lcp]) : (lcp += 1) {}
            if (lcp > best_lcp) best_lcp = lcp;
        }
        if (best_lcp >= already_cached + 32 and best_lcp <= prompt_ids.len) return best_lcp;
        return 0;
    }

    fn recordRecentPrompt(self: *Qwen4MtpEngine, prompt_ids: []const u32) !void {
        if (prompt_ids.len == 0) return;
        for (&self.recent_tokens) |*rt| {
            if (rt.items.len == prompt_ids.len and std.mem.eql(u32, rt.items, prompt_ids)) return;
        }
        var dst = &self.recent_tokens[self.recent_head];
        dst.clearRetainingCapacity();
        try dst.appendSlice(self.a, prompt_ids);
        self.recent_head = (self.recent_head + 1) % self.recent_tokens.len;
    }

    /// Save the current engine state into one of 16 LRU prefix slots.
    /// Zero-Copy Hybrid mode (`backup_kv=false`): reuses live F16 KV in-place (ZERO KV bytes allocated/copied!),
    /// snapshotting only the tiny O(1) GDN states + conv history + PLE (<1.5 ms).
    /// Set `backup_kv=true` on shared system+tools / LCP boundaries so concurrent slots and new chats hit cache!
    fn savePrefixSlot(
        self: *Qwen4MtpEngine,
        tokens: []const u32,
        backup_kv: bool,
        kv_base: usize,
        is_lcp: bool,
        last_pred: ?u32,
    ) !void {
        if (tokens.len < 32) return;
        for (&self.prefix_slots) |*sl| {
            if (sl.valid and sl.tokens.items.len == tokens.len and std.mem.eql(u32, sl.tokens.items, tokens)) {
                if (!backup_kv or sl.has_kv_copy) {
                    self.prefix_clock += 1;
                    sl.last_tick = self.prefix_clock;
                    if (is_lcp) sl.is_lcp = true;
                    if (last_pred) |lp| {
                        sl.last_pred_tok = lp;
                        sl.has_last_pred = true;
                    }
                    return;
                }
            }
        }
        // Pick an empty slot or evict by 3-tier hit-protected LRU (0: !valid, 1: hits==0 && !is_lcp, 2: hits==0, 3: oldest)
        var pick: usize = 0;
        var found_empty = false;
        for (&self.prefix_slots, 0..) |*sl, i| {
            if (!sl.valid) {
                pick = i;
                found_empty = true;
                break;
            }
        }
        if (!found_empty) {
            var tier_pick: ?usize = null;
            var min_tick: u64 = std.math.maxInt(u64);
            for (&self.prefix_slots, 0..) |*sl, i| {
                if (sl.hits == 0 and !sl.is_lcp and sl.last_tick < min_tick) {
                    min_tick = sl.last_tick;
                    tier_pick = i;
                }
            }
            if (tier_pick == null) {
                min_tick = std.math.maxInt(u64);
                for (&self.prefix_slots, 0..) |*sl, i| {
                    if (sl.hits == 0 and sl.last_tick < min_tick) {
                        min_tick = sl.last_tick;
                        tier_pick = i;
                    }
                }
            }
            if (tier_pick == null) {
                min_tick = std.math.maxInt(u64);
                for (&self.prefix_slots, 0..) |*sl, i| {
                    if (sl.last_tick < min_tick) {
                        min_tick = sl.last_tick;
                        tier_pick = i;
                    }
                }
            }
            pick = tier_pick orelse 0;
        }
        var sl = &self.prefix_slots[pick];
        sl.valid = false;
        if (sl.gdn_states.len == 0) {
            sl.gdn_states = try self.a.alloc(f32, self.gdn_states.len);
            sl.gdn_convs = try self.a.alloc(f32, self.gdn_convs.len);
            if (self.ple.conv_hist.len > 0) sl.ple_snap.conv_hist = try self.a.alloc(f32, self.ple.conv_hist.len);
        }
        const n = tokens.len;
        @memcpy(sl.gdn_states, self.gdn_states);
        @memcpy(sl.gdn_convs, self.gdn_convs);
        sl.kv_len = n;
        if (backup_kv) {
            sl.has_kv_copy = false;
            if (self.kv_mode == .q8) {
                if (sl.kv_k.len > 0) {
                    self.a.free(sl.kv_k);
                    sl.kv_k = &.{};
                }
                if (sl.kv_v.len > 0) {
                    self.a.free(sl.kv_v);
                    sl.kv_v = &.{};
                }
                if (sl.mtp_kk.len > 0) {
                    self.a.free(sl.mtp_kk);
                    sl.mtp_kk = &.{};
                }
                if (sl.mtp_kv.len > 0) {
                    self.a.free(sl.mtp_kv);
                    sl.mtp_kv = &.{};
                }
                if (sl.kv_k_q8.len != 10 * n * 512 or (self.mtp_k > 0 and sl.mtp_kk_q8.len != n * 512)) {
                    if (sl.kv_k_q8.len > 0) {
                        self.a.free(sl.kv_k_q8);
                        sl.kv_k_q8 = &.{};
                    }
                    if (sl.kv_k_sc.len > 0) {
                        self.a.free(sl.kv_k_sc);
                        sl.kv_k_sc = &.{};
                    }
                    if (sl.kv_v_q8.len > 0) {
                        self.a.free(sl.kv_v_q8);
                        sl.kv_v_q8 = &.{};
                    }
                    if (sl.kv_v_sc.len > 0) {
                        self.a.free(sl.kv_v_sc);
                        sl.kv_v_sc = &.{};
                    }
                    if (sl.mtp_kk_q8.len > 0) {
                        self.a.free(sl.mtp_kk_q8);
                        sl.mtp_kk_q8 = &.{};
                    }
                    if (sl.mtp_kk_sc.len > 0) {
                        self.a.free(sl.mtp_kk_sc);
                        sl.mtp_kk_sc = &.{};
                    }
                    if (sl.mtp_kv_q8.len > 0) {
                        self.a.free(sl.mtp_kv_q8);
                        sl.mtp_kv_q8 = &.{};
                    }
                    if (sl.mtp_kv_sc.len > 0) {
                        self.a.free(sl.mtp_kv_sc);
                        sl.mtp_kv_sc = &.{};
                    }
                    sl.kv_k_q8 = try self.a.alloc(i8, 10 * n * 512);
                    sl.kv_k_sc = try self.a.alloc(f16, 10 * n * 16);
                    sl.kv_v_q8 = try self.a.alloc(i8, 10 * n * 512);
                    sl.kv_v_sc = try self.a.alloc(f16, 10 * n * 16);
                    if (self.mtp_k > 0) {
                        sl.mtp_kk_q8 = try self.a.alloc(i8, n * 512);
                        sl.mtp_kk_sc = try self.a.alloc(f16, n * 16);
                        sl.mtp_kv_q8 = try self.a.alloc(i8, n * 512);
                        sl.mtp_kv_sc = try self.a.alloc(f16, n * 16);
                    }
                }
                for (0..10) |fl| {
                    const src_base = fl * self.max_ctx * 512 + kv_base * 512;
                    const dst_base = fl * n * 512;
                    const src_sc_base = fl * self.max_ctx * 16 + kv_base * 16;
                    const dst_sc_base = fl * n * 16;
                    @memcpy(sl.kv_k_q8[dst_base .. dst_base + n * 512], self.kv_k_q8[src_base .. src_base + n * 512]);
                    @memcpy(sl.kv_k_sc[dst_sc_base .. dst_sc_base + n * 16], self.kv_k_sc[src_sc_base .. src_sc_base + n * 16]);
                    @memcpy(sl.kv_v_q8[dst_base .. dst_base + n * 512], self.kv_v_q8[src_base .. src_base + n * 512]);
                    @memcpy(sl.kv_v_sc[dst_sc_base .. dst_sc_base + n * 16], self.kv_v_sc[src_sc_base .. src_sc_base + n * 16]);
                }
                if (self.mtp_k > 0) {
                    @memcpy(sl.mtp_kk_q8, self.mtp.kk_q8[kv_base * 512 ..][0 .. n * 512]);
                    @memcpy(sl.mtp_kk_sc, self.mtp.kk_sc[kv_base * 16 ..][0 .. n * 16]);
                    @memcpy(sl.mtp_kv_q8, self.mtp.kv_q8[kv_base * 512 ..][0 .. n * 512]);
                    @memcpy(sl.mtp_kv_sc, self.mtp.kv_sc[kv_base * 16 ..][0 .. n * 16]);
                }
            } else {
                if (sl.kv_k_q8.len > 0) {
                    self.a.free(sl.kv_k_q8);
                    sl.kv_k_q8 = &.{};
                }
                if (sl.kv_k_sc.len > 0) {
                    self.a.free(sl.kv_k_sc);
                    sl.kv_k_sc = &.{};
                }
                if (sl.kv_v_q8.len > 0) {
                    self.a.free(sl.kv_v_q8);
                    sl.kv_v_q8 = &.{};
                }
                if (sl.kv_v_sc.len > 0) {
                    self.a.free(sl.kv_v_sc);
                    sl.kv_v_sc = &.{};
                }
                if (sl.mtp_kk_q8.len > 0) {
                    self.a.free(sl.mtp_kk_q8);
                    sl.mtp_kk_q8 = &.{};
                }
                if (sl.mtp_kk_sc.len > 0) {
                    self.a.free(sl.mtp_kk_sc);
                    sl.mtp_kk_sc = &.{};
                }
                if (sl.mtp_kv_q8.len > 0) {
                    self.a.free(sl.mtp_kv_q8);
                    sl.mtp_kv_q8 = &.{};
                }
                if (sl.mtp_kv_sc.len > 0) {
                    self.a.free(sl.mtp_kv_sc);
                    sl.mtp_kv_sc = &.{};
                }
                if (sl.kv_k.len != 10 * n * 512 or (self.mtp_k > 0 and sl.mtp_kk.len != n * 512)) {
                    if (sl.kv_k.len > 0) {
                        self.a.free(sl.kv_k);
                        sl.kv_k = &.{};
                    }
                    if (sl.kv_v.len > 0) {
                        self.a.free(sl.kv_v);
                        sl.kv_v = &.{};
                    }
                    if (sl.mtp_kk.len > 0) {
                        self.a.free(sl.mtp_kk);
                        sl.mtp_kk = &.{};
                    }
                    if (sl.mtp_kv.len > 0) {
                        self.a.free(sl.mtp_kv);
                        sl.mtp_kv = &.{};
                    }
                    sl.kv_k = try self.a.alloc(f16, 10 * n * 512);
                    sl.kv_v = try self.a.alloc(f16, 10 * n * 512);
                    if (self.mtp_k > 0) {
                        sl.mtp_kk = try self.a.alloc(f16, n * 512);
                        sl.mtp_kv = try self.a.alloc(f16, n * 512);
                    }
                }
                for (0..10) |fl| {
                    const src_base = fl * self.max_ctx * 512 + kv_base * 512;
                    const dst_base = fl * n * 512;
                    @memcpy(sl.kv_k[dst_base .. dst_base + n * 512], self.kv_k[src_base .. src_base + n * 512]);
                    @memcpy(sl.kv_v[dst_base .. dst_base + n * 512], self.kv_v[src_base .. src_base + n * 512]);
                }
                if (self.mtp_k > 0) {
                    @memcpy(sl.mtp_kk, self.mtp.kk[kv_base * 512 ..][0 .. n * 512]);
                    @memcpy(sl.mtp_kv, self.mtp.kv[kv_base * 512 ..][0 .. n * 512]);
                }
            }
            sl.has_kv_copy = true;
        } else {
            // Zero-copy turn checkpoint: free any old KV backup if this slot previously held one
            if (sl.kv_k.len > 0) {
                self.a.free(sl.kv_k);
                sl.kv_k = &.{};
            }
            if (sl.kv_v.len > 0) {
                self.a.free(sl.kv_v);
                sl.kv_v = &.{};
            }
            if (sl.kv_k_q8.len > 0) {
                self.a.free(sl.kv_k_q8);
                sl.kv_k_q8 = &.{};
            }
            if (sl.kv_k_sc.len > 0) {
                self.a.free(sl.kv_k_sc);
                sl.kv_k_sc = &.{};
            }
            if (sl.kv_v_q8.len > 0) {
                self.a.free(sl.kv_v_q8);
                sl.kv_v_q8 = &.{};
            }
            if (sl.kv_v_sc.len > 0) {
                self.a.free(sl.kv_v_sc);
                sl.kv_v_sc = &.{};
            }
            if (sl.mtp_kk.len > 0) {
                self.a.free(sl.mtp_kk);
                sl.mtp_kk = &.{};
            }
            if (sl.mtp_kv.len > 0) {
                self.a.free(sl.mtp_kv);
                sl.mtp_kv = &.{};
            }
            if (sl.mtp_kk_q8.len > 0) {
                self.a.free(sl.mtp_kk_q8);
                sl.mtp_kk_q8 = &.{};
            }
            if (sl.mtp_kk_sc.len > 0) {
                self.a.free(sl.mtp_kk_sc);
                sl.mtp_kk_sc = &.{};
            }
            if (sl.mtp_kv_q8.len > 0) {
                self.a.free(sl.mtp_kv_q8);
                sl.mtp_kv_q8 = &.{};
            }
            if (sl.mtp_kv_sc.len > 0) {
                self.a.free(sl.mtp_kv_sc);
                sl.mtp_kv_sc = &.{};
            }
            sl.has_kv_copy = false;
        }
        sl.ple_snap.prev_tok_id = self.ple.prev_tok_id;
        sl.ple_snap.prev2_tok_id = self.ple.prev2_tok_id;
        sl.ple_snap.has_prev = self.ple.has_prev;
        sl.ple_snap.has_prev2 = self.ple.has_prev2;
        if (self.ple.conv_hist.len > 0) @memcpy(sl.ple_snap.conv_hist, self.ple.conv_hist);
        if (self.dflash != null) {
            const rlen = df2.RING_CAP * df2.KV_DIM;
            for (0..df2.N_LAYERS) |dl| {
                if (sl.dflash_k[dl].len != rlen) {
                    if (sl.dflash_k[dl].len > 0) {
                        self.a.free(sl.dflash_k[dl]);
                        sl.dflash_k[dl] = &.{};
                    }
                    if (sl.dflash_v[dl].len > 0) {
                        self.a.free(sl.dflash_v[dl]);
                        sl.dflash_v[dl] = &.{};
                    }
                    sl.dflash_k[dl] = try self.a.alloc(f16, rlen);
                    sl.dflash_v[dl] = try self.a.alloc(f16, rlen);
                }
                @memcpy(sl.dflash_k[dl], self.dflash_state.k_ring[dl]);
                @memcpy(sl.dflash_v[dl], self.dflash_state.v_ring[dl]);
            }
            sl.dflash_first = self.dflash_state.first_pos;
            sl.dflash_valid = self.dflash_state.valid_end;
        }
        @memcpy(&sl.pending_h, &self.pending_h);
        sl.tokens.clearRetainingCapacity();
        try sl.tokens.appendSlice(self.a, tokens);
        self.prefix_clock += 1;
        sl.last_tick = self.prefix_clock;
        sl.hits = 0;
        sl.is_lcp = is_lcp;
        if (last_pred) |lp| {
            sl.last_pred_tok = lp;
            sl.has_last_pred = true;
        } else {
            sl.has_last_pred = false;
        }
        sl.valid = true;
        if (backup_kv and sl.has_kv_copy and self.session_dir_len > 0 and sl.tokens.items.len >= 32) {
            self.persistPrefixSlotToNvme(sl);
        }
    }

    fn sessionArchHash(self: *const Qwen4MtpEngine) u64 {
        var h = kv_session.hashArchTag("qwen4_35b_a3b:v1");
        const meta = [4]u64{
            if (self.mtp_k > 0) 1 else 0,
            if (self.dflash != null) 1 else 0,
            self.ple.conv_hist.len,
            self.gdn_states.len,
        };
        h = kv_session.fnv1a64Update(h, std.mem.sliceAsBytes(&meta));
        return h;
    }

    fn qwen4SessionStateBytes(self: *const Qwen4MtpEngine) usize {
        var n: usize = self.gdn_states.len * @sizeOf(f32) +
            self.gdn_convs.len * @sizeOf(f32) +
            16 + // ple_snap scalar meta
            self.ple.conv_hist.len * @sizeOf(f32) +
            HC_DIM * @sizeOf(f32);
        if (self.dflash != null) {
            n += 16 + df2.N_LAYERS * 2 * df2.RING_CAP * df2.KV_DIM * @sizeOf(f16);
        }
        return n;
    }

    fn qwen4SessionKvBytes(self: *const Qwen4MtpEngine, n_toks: usize) usize {
        if (self.kv_mode == .q8) {
            var n: usize = 10 * 2 * (n_toks * 512 * @sizeOf(i8) + n_toks * 16 * @sizeOf(f16));
            if (self.mtp_k > 0) {
                n += 2 * (n_toks * 512 * @sizeOf(i8) + n_toks * 16 * @sizeOf(f16));
            }
            return n;
        }
        var n: usize = 10 * 2 * n_toks * 512 * @sizeOf(f16);
        if (self.mtp_k > 0) {
            n += 2 * n_toks * 512 * @sizeOf(f16);
        }
        return n;
    }

    fn persistPrefixSlotToNvme(self: *const Qwen4MtpEngine, sl: *const PrefixSlot) void {
        if (self.session_dir_len == 0 or !sl.valid or !sl.has_kv_copy or sl.kv_len == 0) return;
        const sdir = self.session_dir_buf[0..self.session_dir_len];
        const a = self.a;
        const state_len = self.qwen4SessionStateBytes();
        const kv_len_bytes = self.qwen4SessionKvBytes(sl.kv_len);

        const state_buf = a.alloc(u8, state_len) catch return;
        defer a.free(state_buf);
        const kv_buf = a.alloc(u8, kv_len_bytes) catch return;
        defer a.free(kv_buf);

        var off: usize = 0;
        const gs = std.mem.sliceAsBytes(sl.gdn_states);
        @memcpy(state_buf[off..][0..gs.len], gs);
        off += gs.len;
        const gc = std.mem.sliceAsBytes(sl.gdn_convs);
        @memcpy(state_buf[off..][0..gc.len], gc);
        off += gc.len;
        const ple_meta = [4]u32{
            sl.ple_snap.prev_tok_id,
            sl.ple_snap.prev2_tok_id,
            (@as(u32, if (sl.ple_snap.has_prev) 1 else 0)) | (@as(u32, if (sl.ple_snap.has_prev2) 2 else 0)),
            0,
        };
        const pm_b = std.mem.sliceAsBytes(&ple_meta);
        @memcpy(state_buf[off..][0..pm_b.len], pm_b);
        off += pm_b.len;
        if (self.ple.conv_hist.len > 0) {
            const pc = std.mem.sliceAsBytes(sl.ple_snap.conv_hist);
            @memcpy(state_buf[off..][0..pc.len], pc);
            off += pc.len;
        }
        const ph = std.mem.sliceAsBytes(&sl.pending_h);
        @memcpy(state_buf[off..][0..ph.len], ph);
        off += ph.len;
        if (self.dflash != null) {
            const df_meta = [2]u64{ @intCast(sl.dflash_first), @intCast(sl.dflash_valid) };
            const dfm_b = std.mem.sliceAsBytes(&df_meta);
            @memcpy(state_buf[off..][0..dfm_b.len], dfm_b);
            off += dfm_b.len;
            for (0..df2.N_LAYERS) |dl| {
                const dk = std.mem.sliceAsBytes(sl.dflash_k[dl]);
                const dv = std.mem.sliceAsBytes(sl.dflash_v[dl]);
                @memcpy(state_buf[off..][0..dk.len], dk);
                off += dk.len;
                @memcpy(state_buf[off..][0..dv.len], dv);
                off += dv.len;
            }
        }

        var koff: usize = 0;
        if (self.kv_mode == .q8) {
            const parts = [_][]const u8{
                std.mem.sliceAsBytes(sl.kv_k_q8),
                std.mem.sliceAsBytes(sl.kv_k_sc),
                std.mem.sliceAsBytes(sl.kv_v_q8),
                std.mem.sliceAsBytes(sl.kv_v_sc),
            };
            for (parts) |p| {
                @memcpy(kv_buf[koff..][0..p.len], p);
                koff += p.len;
            }
            if (self.mtp_k > 0) {
                const mparts = [_][]const u8{
                    std.mem.sliceAsBytes(sl.mtp_kk_q8),
                    std.mem.sliceAsBytes(sl.mtp_kk_sc),
                    std.mem.sliceAsBytes(sl.mtp_kv_q8),
                    std.mem.sliceAsBytes(sl.mtp_kv_sc),
                };
                for (mparts) |p| {
                    @memcpy(kv_buf[koff..][0..p.len], p);
                    koff += p.len;
                }
            }
        } else {
            const k1 = std.mem.sliceAsBytes(sl.kv_k);
            const v1 = std.mem.sliceAsBytes(sl.kv_v);
            @memcpy(kv_buf[koff..][0..k1.len], k1);
            koff += k1.len;
            @memcpy(kv_buf[koff..][0..v1.len], v1);
            koff += v1.len;
            if (self.mtp_k > 0) {
                const mk = std.mem.sliceAsBytes(sl.mtp_kk);
                const mv = std.mem.sliceAsBytes(sl.mtp_kv);
                @memcpy(kv_buf[koff..][0..mk.len], mk);
                koff += mk.len;
                @memcpy(kv_buf[koff..][0..mv.len], mv);
                koff += mv.len;
            }
        }

        kv_session.saveSession(a, sdir, self.sessionArchHash(), @intFromEnum(self.kv_mode), sl.tokens.items, state_buf, kv_buf) catch {};
    }

    fn loadNvmePrefixIntoSlot(self: *Qwen4MtpEngine, prompt_ids: []const u32, best_len: usize, max_len: usize) ?usize {
        if (self.session_dir_len == 0) return null;
        const sdir = self.session_dir_buf[0..self.session_dir_len];
        var loaded = kv_session.findAndLoadBestPrefix(self.a, sdir, self.sessionArchHash(), @intFromEnum(self.kv_mode), prompt_ids, best_len) orelse return null;
        defer loaded.deinit(self.a);

        const n = loaded.tokens.len;
        if (n == 0 or n >= max_len) return null;
        if (loaded.state.len != self.qwen4SessionStateBytes()) return null;
        if (loaded.kv.len != self.qwen4SessionKvBytes(n)) return null;

        // Pick an empty or oldest PrefixSlot.
        var pick: usize = 0;
        var min_tick: u64 = std.math.maxInt(u64);
        for (&self.prefix_slots, 0..) |*sl, i| {
            if (!sl.valid) {
                pick = i;
                break;
            }
            if (sl.last_tick < min_tick) {
                min_tick = sl.last_tick;
                pick = i;
            }
        }

        var sl = &self.prefix_slots[pick];
        sl.valid = false;
        if (sl.gdn_states.len == 0) {
            sl.gdn_states = self.a.alloc(f32, self.gdn_states.len) catch return null;
            sl.gdn_convs = self.a.alloc(f32, self.gdn_convs.len) catch return null;
            if (self.ple.conv_hist.len > 0) sl.ple_snap.conv_hist = self.a.alloc(f32, self.ple.conv_hist.len) catch return null;
        }

        var off: usize = 0;
        const gs = std.mem.sliceAsBytes(sl.gdn_states);
        @memcpy(gs, loaded.state[off..][0..gs.len]);
        off += gs.len;
        const gc = std.mem.sliceAsBytes(sl.gdn_convs);
        @memcpy(gc, loaded.state[off..][0..gc.len]);
        off += gc.len;
        var ple_meta: [4]u32 = undefined;
        @memcpy(std.mem.sliceAsBytes(&ple_meta), loaded.state[off..][0..16]);
        off += 16;
        sl.ple_snap.prev_tok_id = ple_meta[0];
        sl.ple_snap.prev2_tok_id = ple_meta[1];
        sl.ple_snap.has_prev = (ple_meta[2] & 1) != 0;
        sl.ple_snap.has_prev2 = (ple_meta[2] & 2) != 0;
        if (self.ple.conv_hist.len > 0) {
            const pc = std.mem.sliceAsBytes(sl.ple_snap.conv_hist);
            @memcpy(pc, loaded.state[off..][0..pc.len]);
            off += pc.len;
        }
        const ph = std.mem.sliceAsBytes(&sl.pending_h);
        @memcpy(ph, loaded.state[off..][0..ph.len]);
        off += ph.len;
        if (self.dflash != null) {
            var df_meta: [2]u64 = undefined;
            @memcpy(std.mem.sliceAsBytes(&df_meta), loaded.state[off..][0..16]);
            off += 16;
            sl.dflash_first = @intCast(df_meta[0]);
            sl.dflash_valid = @intCast(df_meta[1]);
            const rlen = df2.RING_CAP * df2.KV_DIM;
            for (0..df2.N_LAYERS) |dl| {
                if (sl.dflash_k[dl].len != rlen) {
                    if (sl.dflash_k[dl].len > 0) self.a.free(sl.dflash_k[dl]);
                    if (sl.dflash_v[dl].len > 0) self.a.free(sl.dflash_v[dl]);
                    sl.dflash_k[dl] = self.a.alloc(f16, rlen) catch return null;
                    sl.dflash_v[dl] = self.a.alloc(f16, rlen) catch return null;
                }
                const dk = std.mem.sliceAsBytes(sl.dflash_k[dl]);
                const dv = std.mem.sliceAsBytes(sl.dflash_v[dl]);
                @memcpy(dk, loaded.state[off..][0..dk.len]);
                off += dk.len;
                @memcpy(dv, loaded.state[off..][0..dv.len]);
                off += dv.len;
            }
        }

        // Unpack KV payload
        var koff: usize = 0;
        if (self.kv_mode == .q8) {
            if (sl.kv_k_q8.len != 10 * n * 512) {
                if (sl.kv_k_q8.len > 0) self.a.free(sl.kv_k_q8);
                if (sl.kv_k_sc.len > 0) self.a.free(sl.kv_k_sc);
                if (sl.kv_v_q8.len > 0) self.a.free(sl.kv_v_q8);
                if (sl.kv_v_sc.len > 0) self.a.free(sl.kv_v_sc);
                sl.kv_k_q8 = self.a.alloc(i8, 10 * n * 512) catch return null;
                sl.kv_k_sc = self.a.alloc(f16, 10 * n * 16) catch return null;
                sl.kv_v_q8 = self.a.alloc(i8, 10 * n * 512) catch return null;
                sl.kv_v_sc = self.a.alloc(f16, 10 * n * 16) catch return null;
            }
            const dsts = [_][]u8{
                std.mem.sliceAsBytes(sl.kv_k_q8),
                std.mem.sliceAsBytes(sl.kv_k_sc),
                std.mem.sliceAsBytes(sl.kv_v_q8),
                std.mem.sliceAsBytes(sl.kv_v_sc),
            };
            for (dsts) |d| {
                @memcpy(d, loaded.kv[koff..][0..d.len]);
                koff += d.len;
            }
            if (self.mtp_k > 0) {
                if (sl.mtp_kk_q8.len != n * 512) {
                    if (sl.mtp_kk_q8.len > 0) self.a.free(sl.mtp_kk_q8);
                    if (sl.mtp_kk_sc.len > 0) self.a.free(sl.mtp_kk_sc);
                    if (sl.mtp_kv_q8.len > 0) self.a.free(sl.mtp_kv_q8);
                    if (sl.mtp_kv_sc.len > 0) self.a.free(sl.mtp_kv_sc);
                    sl.mtp_kk_q8 = self.a.alloc(i8, n * 512) catch return null;
                    sl.mtp_kk_sc = self.a.alloc(f16, n * 16) catch return null;
                    sl.mtp_kv_q8 = self.a.alloc(i8, n * 512) catch return null;
                    sl.mtp_kv_sc = self.a.alloc(f16, n * 16) catch return null;
                }
                const mdsts = [_][]u8{
                    std.mem.sliceAsBytes(sl.mtp_kk_q8),
                    std.mem.sliceAsBytes(sl.mtp_kk_sc),
                    std.mem.sliceAsBytes(sl.mtp_kv_q8),
                    std.mem.sliceAsBytes(sl.mtp_kv_sc),
                };
                for (mdsts) |d| {
                    @memcpy(d, loaded.kv[koff..][0..d.len]);
                    koff += d.len;
                }
            }
        } else {
            if (sl.kv_k.len != 10 * n * 512) {
                if (sl.kv_k.len > 0) self.a.free(sl.kv_k);
                if (sl.kv_v.len > 0) self.a.free(sl.kv_v);
                sl.kv_k = self.a.alloc(f16, 10 * n * 512) catch return null;
                sl.kv_v = self.a.alloc(f16, 10 * n * 512) catch return null;
            }
            const k1 = std.mem.sliceAsBytes(sl.kv_k);
            const v1 = std.mem.sliceAsBytes(sl.kv_v);
            @memcpy(k1, loaded.kv[koff..][0..k1.len]);
            koff += k1.len;
            @memcpy(v1, loaded.kv[koff..][0..v1.len]);
            koff += v1.len;
            if (self.mtp_k > 0) {
                if (sl.mtp_kk.len != n * 512) {
                    if (sl.mtp_kk.len > 0) self.a.free(sl.mtp_kk);
                    if (sl.mtp_kv.len > 0) self.a.free(sl.mtp_kv);
                    sl.mtp_kk = self.a.alloc(f16, n * 512) catch return null;
                    sl.mtp_kv = self.a.alloc(f16, n * 512) catch return null;
                }
                const mk = std.mem.sliceAsBytes(sl.mtp_kk);
                const mv = std.mem.sliceAsBytes(sl.mtp_kv);
                @memcpy(mk, loaded.kv[koff..][0..mk.len]);
                koff += mk.len;
                @memcpy(mv, loaded.kv[koff..][0..mv.len]);
                koff += mv.len;
            }
        }

        sl.kv_len = n;
        sl.has_kv_copy = true;
        sl.tokens.clearRetainingCapacity();
        sl.tokens.appendSlice(self.a, loaded.tokens) catch return null;
        self.prefix_clock += 1;
        sl.last_tick = self.prefix_clock;
        sl.hits = 0;
        sl.is_lcp = true;
        sl.has_last_pred = false;
        sl.valid = true;
        return pick;
    }

    /// Restore the longest matching slot (zero-copy in-place KV whenever resident, else backed-up KV).
    fn restoreLongestPrefixSlot(self: *Qwen4MtpEngine, prompt_ids: []const u32, out_pred: *u32, out_has_pred: *bool) !usize {
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        const kv_res = self.kv_resident_ids.items;
        for (&self.prefix_slots, 0..) |*sl, i| {
            if (!sl.valid) continue;
            const n = sl.tokens.items.len;
            if (n <= best_len or n > prompt_ids.len) continue;
            if (n == prompt_ids.len and !sl.has_last_pred) continue;
            if (!std.mem.eql(u32, prompt_ids[0..n], sl.tokens.items)) continue;
            const kv_in_place = (n <= kv_res.len and std.mem.eql(u32, kv_res[0..n], sl.tokens.items));
            if (kv_in_place or sl.has_kv_copy) {
                best_len = n;
                best_idx = i;
            }
        }
        if (self.session_dir_len > 0) {
            if (self.loadNvmePrefixIntoSlot(prompt_ids, best_len, self.max_ctx)) |nvme_idx| {
                best_idx = nvme_idx;
                best_len = self.prefix_slots[nvme_idx].kv_len;
            }
        }
        const idx = best_idx orelse return 0;
        var sl = &self.prefix_slots[idx];
        const n = sl.kv_len;
        @memcpy(self.gdn_states, sl.gdn_states);
        @memcpy(self.gdn_convs, sl.gdn_convs);
        const kv_in_place = (n <= kv_res.len and std.mem.eql(u32, kv_res[0..n], sl.tokens.items));
        if (!kv_in_place) {
            if (self.kv_mode == .q8) {
                for (0..10) |fl| {
                    const dst_base = fl * self.max_ctx * 512;
                    const src_base = fl * n * 512;
                    const dst_sc_base = fl * self.max_ctx * 16;
                    const src_sc_base = fl * n * 16;
                    @memcpy(self.kv_k_q8[dst_base .. dst_base + n * 512], sl.kv_k_q8[src_base .. src_base + n * 512]);
                    @memcpy(self.kv_k_sc[dst_sc_base .. dst_sc_base + n * 16], sl.kv_k_sc[src_sc_base .. src_sc_base + n * 16]);
                    @memcpy(self.kv_v_q8[dst_base .. dst_base + n * 512], sl.kv_v_q8[src_base .. src_base + n * 512]);
                    @memcpy(self.kv_v_sc[dst_sc_base .. dst_sc_base + n * 16], sl.kv_v_sc[src_sc_base .. src_sc_base + n * 16]);
                }
                if (self.mtp_k > 0 and sl.mtp_kk_q8.len == n * 512) {
                    @memcpy(self.mtp.kk_q8[0 .. n * 512], sl.mtp_kk_q8);
                    @memcpy(self.mtp.kk_sc[0 .. n * 16], sl.mtp_kk_sc);
                    @memcpy(self.mtp.kv_q8[0 .. n * 512], sl.mtp_kv_q8);
                    @memcpy(self.mtp.kv_sc[0 .. n * 16], sl.mtp_kv_sc);
                }
            } else {
                for (0..10) |fl| {
                    const dst_base = fl * self.max_ctx * 512;
                    const src_base = fl * n * 512;
                    @memcpy(self.kv_k[dst_base .. dst_base + n * 512], sl.kv_k[src_base .. src_base + n * 512]);
                    @memcpy(self.kv_v[dst_base .. dst_base + n * 512], sl.kv_v[src_base .. src_base + n * 512]);
                }
                if (self.mtp_k > 0 and sl.mtp_kk.len == n * 512) {
                    @memcpy(self.mtp.kk[0 .. n * 512], sl.mtp_kk);
                    @memcpy(self.mtp.kv[0 .. n * 512], sl.mtp_kv);
                }
            }
            self.kv_resident_ids.clearRetainingCapacity();
            try self.kv_resident_ids.appendSlice(self.a, sl.tokens.items);
        } else {
            // ZERO-COPY KV HIT: F16/Q8_32 KV [0..n) is already resident in-place!
            self.kv_resident_ids.shrinkRetainingCapacity(n);
        }
        self.ple.loadSnap(&sl.ple_snap);
        if (self.dflash != null and sl.dflash_k[0].len == df2.RING_CAP * df2.KV_DIM) {
            for (0..df2.N_LAYERS) |dl| {
                @memcpy(self.dflash_state.k_ring[dl], sl.dflash_k[dl]);
                @memcpy(self.dflash_state.v_ring[dl], sl.dflash_v[dl]);
            }
            self.dflash_state.first_pos = sl.dflash_first;
            self.dflash_state.valid_end = sl.dflash_valid;
        }
        @memcpy(&self.pending_h, &sl.pending_h);
        self.fed_ids.clearRetainingCapacity();
        try self.fed_ids.appendSlice(self.a, sl.tokens.items);
        self.dc_boxes_built = @splat(0);
        self.dc_boxes_kv_base = @splat(std.math.maxInt(usize));
        self.suffix_idx.reset();
        try self.suffix_idx.appendSlice(sl.tokens.items);
        self.prefix_clock += 1;
        sl.last_tick = self.prefix_clock;
        sl.hits += 1;
        if (n == prompt_ids.len and sl.has_last_pred) {
            out_pred.* = sl.last_pred_tok;
            out_has_pred.* = true;
        }
        return n;
    }

    /// Lazily allocate and incrementally build `DcBox16(256)` bounding boxes for cold KV blocks
    /// (`0..cold_blocks`) of full-attention layer `full_idx`. Zero memory and zero CPU work below `dcbox_min_ctx`.
    fn ensureDcBoxes(self: *Qwen4MtpEngine, full_idx: usize, kv_base: usize, cold_blocks: usize) []const kv_cache.DcBox16(256) {
        const max_blocks = self.max_ctx / kv_cache.DC_BOX_BLOCK_TOKENS;
        if (cold_blocks == 0 or max_blocks == 0) return &.{};
        const target = @min(cold_blocks, max_blocks);
        if (self.dc_boxes.len == 0) {
            self.dc_boxes = self.a.alloc(kv_cache.DcBox16(256), 10 * 2 * max_blocks) catch return &.{};
        }
        if (self.dc_boxes_kv_base[full_idx] != kv_base) {
            self.dc_boxes_built[full_idx] = 0;
            self.dc_boxes_kv_base[full_idx] = kv_base;
        }
        const layer_boxes = self.dc_boxes[full_idx * 2 * max_blocks .. (full_idx + 1) * 2 * max_blocks];
        const built = self.dc_boxes_built[full_idx];
        if (built < target) {
            const kv_stride = self.max_ctx * 512;
            const kv_off = full_idx * kv_stride + kv_base * 512;
            const sc_off = kv_off / 32;
            var tmp_keys: [kv_cache.DC_BOX_BLOCK_TOKENS * 256]f32 = undefined;
            for (0..2) |kvh| {
                for (built..target) |bi| {
                    for (0..kv_cache.DC_BOX_BLOCK_TOKENS) |j| {
                        const ti = bi * kv_cache.DC_BOX_BLOCK_TOKENS + j;
                        const dst = tmp_keys[j * 256 ..][0..256];
                        if (self.kv_mode == .q8) {
                            const kq = self.kv_k_q8[kv_off + ti * 512 + kvh * 256 ..][0..256];
                            const ks = self.kv_k_sc[sc_off + ti * 16 + kvh * 8 ..][0..8];
                            for (0..8) |sb| {
                                const sc: f32 = @floatCast(ks[sb]);
                                for (0..32) |r| {
                                    dst[sb * 32 + r] = @as(f32, @floatFromInt(kq[sb * 32 + r])) * sc;
                                }
                            }
                        } else {
                            const kf = self.kv_k[kv_off + ti * 512 + kvh * 256 ..][0..256];
                            for (0..256) |d| dst[d] = @floatCast(kf[d]);
                        }
                    }
                    layer_boxes[kvh * max_blocks + bi] = kv_cache.DcBox16(256).buildFromKeys(&tmp_keys, kv_cache.DC_BOX_BLOCK_TOKENS);
                }
            }
            self.dc_boxes_built[full_idx] = target;
        }
        return layer_boxes;
    }

    fn attendKvBlock16(
        comptime B: usize,
        kvh: usize,
        qhs: [B][]const f32,
        ohs: [B][]f32,
        kv_view: KvSlice,
        p0: usize,
        invs: f32,
        tb: usize,
        tend: usize,
        m_run: *[B]f32,
        l_run: *[B]f32,
    ) void {
        const blen = tend - tb;
        var bs: [B][16]f32 = undefined;
        var bmax: [B]f32 = @splat(-std.math.inf(f32));
        for (0..blen) |j| {
            const ti = tb + j;
            const ds = if (kv_view.mode == .q8)
                kv_cache.dotF32Q8_32Batch(B, qhs, kv_view.kk_q8[ti * 512 + kvh * 256 ..][0..256], kv_view.kk_sc[ti * 16 + kvh * 8 ..][0..8])
            else
                q4.dotF32F16Batch(B, qhs, kv_view.kk_f16[ti * 512 + kvh * 256 .. ti * 512 + (kvh + 1) * 256]);
            inline for (0..B) |t| {
                const s = if (ti <= p0 + t) ds[t] * invs else -std.math.inf(f32);
                bs[t][j] = s;
                if (s > bmax[t]) bmax[t] = s;
            }
        }
        inline for (0..B) |t| {
            const new_m = @max(m_run[t], bmax[t]);
            if (l_run[t] > 0.0 and new_m > m_run[t]) {
                const alpha: f32 = @exp(m_run[t] - new_m);
                const av: V16 = @splat(alpha);
                l_run[t] *= alpha;
                var i: usize = 0;
                while (i < 256) : (i += 16) ohs[t][i..][0..16].* = @as(V16, ohs[t][i..][0..16].*) * av;
            }
            m_run[t] = new_m;
        }
        for (0..blen) |j| {
            const ti = tb + j;
            var ps: [B]f32 = undefined;
            inline for (0..B) |t| {
                const p: f32 = if (ti <= p0 + t) @exp(bs[t][j] - m_run[t]) else 0.0;
                ps[t] = p;
                l_run[t] += p;
            }
            if (kv_view.mode == .q8) {
                kv_cache.axpyQ8_32Batch(B, ps, kv_view.kv_q8[ti * 512 + kvh * 256 ..][0..256], kv_view.kv_sc[ti * 16 + kvh * 8 ..][0..8], ohs);
            } else {
                q4.axpyF16Batch(B, ohs, ps, kv_view.kv_f16[ti * 512 + kvh * 256 .. ti * 512 + (kvh + 1) * 256]);
            }
        }
    }

    inline fn flashAttnHeadBlock(
        comptime B: usize,
        h: usize,
        q_slice: []const [4096]f32,
        g_slice: []const [4096]f32,
        kv_view: KvSlice,
        mo_slice: []f32,
        p0: usize,
        invs: f32,
    ) void {
        const kvh = h >> 3;
        const max_len = p0 + B;
        var qhs: [B][]const f32 = undefined;
        var ohs: [B][]f32 = undefined;
        inline for (0..B) |t| {
            qhs[t] = q_slice[t][h * 256 .. (h + 1) * 256];
            ohs[t] = mo_slice[t * 4096 + h * 256 .. t * 4096 + (h + 1) * 256];
            @memset(ohs[t], 0.0);
        }
        var m_run: [B]f32 = @splat(-std.math.inf(f32));
        var l_run: [B]f32 = @splat(0.0);

        const max_sel = kv_view.dc_budget_ub + kv_view.dc_budget_mid;
        const use_dcbox = (kv_view.dc_min_ctx > 0 and p0 >= kv_view.dc_min_ctx and
            kv_view.dc_box_stride > 0 and
            kv_view.dc_boxes.len >= 2 * kv_view.dc_box_stride and
            kv_view.dc_cold_blocks > max_sel + 2 and
            kv_view.dc_cold_blocks <= kv_view.dc_box_stride);

        if (use_dcbox) {
            // 1. Attention sink (block 0: tokens 0..16)
            attendKvBlock16(B, kvh, qhs, ohs, kv_view, p0, invs, 0, @min(16, max_len), &m_run, &l_run);

            // 2. Top-K cold blocks via exact DcBox16 upper bound + midpoint centroid
            const head_boxes = kv_view.dc_boxes[kvh * kv_view.dc_box_stride ..][0..kv_view.dc_cold_blocks];
            var sel_buf: [256]usize = undefined;
            const cap = @min(max_sel, sel_buf.len);
            const n_sel = kv_cache.selectTopDcBoxBlocks(
                256,
                qhs[0],
                head_boxes[1..kv_view.dc_cold_blocks],
                kv_view.dc_budget_ub,
                kv_view.dc_budget_mid,
                sel_buf[0..cap],
            );
            for (sel_buf[0..n_sel]) |rel_bi| {
                const tb = (rel_bi + 1) * 16;
                attendKvBlock16(B, kvh, qhs, ohs, kv_view, p0, invs, tb, @min(tb + 16, max_len), &m_run, &l_run);
            }

            // 3. Hot tail (dense local window up to max_len)
            var tb: usize = kv_view.dc_cold_blocks * 16;
            while (tb < max_len) : (tb += 16) {
                attendKvBlock16(B, kvh, qhs, ohs, kv_view, p0, invs, tb, @min(tb + 16, max_len), &m_run, &l_run);
            }
        } else {
            var tb: usize = 0;
            while (tb < max_len) : (tb += 16) {
                attendKvBlock16(B, kvh, qhs, ohs, kv_view, p0, invs, tb, @min(tb + 16, max_len), &m_run, &l_run);
            }
        }
        inline for (0..B) |t| {
            const inv_l: V16 = @splat(if (l_run[t] > 0.0) 1.0 / l_run[t] else 0.0);
            const gh = g_slice[t][h * 256 .. (h + 1) * 256];
            var gi: usize = 0;
            while (gi < 256) : (gi += 16) {
                ohs[t][gi..][0..16].* = @as(V16, ohs[t][gi..][0..16].*) * inv_l * q4.fastSigmoidV16(gh[gi..][0..16].*);
            }
        }
    }

    /// Shared-prefix batched flash attention across `P` concurrent agents (`S = 1` decode or `S = 2` MTP verify, `B = P * S`):
    /// reads `shared_kv[0..shared_len)` ONCE from DDR5 across all `B` query rows simultaneously (2x–4x less KV bandwidth!),
    /// then continues each agent's exact running softmax over its private tail `[shared_len .. pos0s[p] + S)`.
    fn flashAttnSharedPrefixBlock(
        comptime P: usize,
        comptime S: usize,
        h: usize,
        q_slice: []const [4096]f32,
        g_slice: []const [4096]f32,
        shared_kv: KvSlice,
        shared_len: usize,
        tail_kvs: [P]KvSlice,
        pos0s: [P]usize,
        mo_slice: []f32,
        invs: f32,
    ) void {
        const B: usize = P * S;
        const kvh = h >> 3;
        var qhs: [B][]const f32 = undefined;
        var ohs: [B][]f32 = undefined;
        inline for (0..B) |t| {
            qhs[t] = q_slice[t][h * 256 .. (h + 1) * 256];
            ohs[t] = mo_slice[t * 4096 + h * 256 .. t * 4096 + (h + 1) * 256];
            @memset(ohs[t], 0.0);
        }
        var m_run: [B]f32 = @splat(-std.math.inf(f32));
        var l_run: [B]f32 = @splat(0.0);

        // Phase 1: Shared prefix [0..shared_len) — single DDR5 pass across all B query rows!
        var tb: usize = 0;
        while (tb < shared_len) : (tb += 16) {
            attendKvBlock16(B, kvh, qhs, ohs, shared_kv, shared_len, invs, tb, @min(tb + 16, shared_len), &m_run, &l_run);
        }

        // Phase 2: Each slot's private tail [shared_len .. pos0s[p] + S) continuing the exact online softmax.
        inline for (0..P) |p| {
            const max_len = pos0s[p] + S;
            var sq: [S][]const f32 = undefined;
            var so: [S][]f32 = undefined;
            var sm: [S]f32 = undefined;
            var sl: [S]f32 = undefined;
            inline for (0..S) |s| {
                sq[s] = qhs[p * S + s];
                so[s] = ohs[p * S + s];
                sm[s] = m_run[p * S + s];
                sl[s] = l_run[p * S + s];
            }
            var t_tail: usize = shared_len;
            while (t_tail < max_len) : (t_tail += 16) {
                attendKvBlock16(S, kvh, sq, so, tail_kvs[p], pos0s[p], invs, t_tail, @min(t_tail + 16, max_len), &sm, &sl);
            }
            inline for (0..S) |s| {
                m_run[p * S + s] = sm[s];
                l_run[p * S + s] = sl[s];
            }
        }

        // Phase 3: Final softmax normalization + gated sigmoid output.
        inline for (0..B) |t| {
            const inv_l: V16 = @splat(if (l_run[t] > 0.0) 1.0 / l_run[t] else 0.0);
            const gh = g_slice[t][h * 256 .. (h + 1) * 256];
            var gi: usize = 0;
            while (gi < 256) : (gi += 16) {
                ohs[t][gi..][0..16].* = @as(V16, ohs[t][gi..][0..16].*) * inv_l * q4.fastSigmoidV16(gh[gi..][0..16].*);
            }
        }
    }

    fn computeSharedSlotPrefixLen(self: *const Qwen4MtpEngine, comptime P: usize, slot_idxs: [P]usize, pos0s: [P]usize) usize {
        if (P < 2) return 0;
        var limit: usize = @min(self.conc_slots[slot_idxs[0]].fed_ids.items.len, pos0s[0]);
        inline for (1..P) |p| {
            limit = @min(limit, @min(self.conc_slots[slot_idxs[p]].fed_ids.items.len, pos0s[p]));
        }
        if (limit < 32) return 0;
        const ref = self.conc_slots[slot_idxs[0]].fed_ids.items[0..limit];
        var lcp: usize = limit;
        inline for (1..P) |p| {
            const other = self.conc_slots[slot_idxs[p]].fed_ids.items[0..lcp];
            var i: usize = 0;
            while (i < lcp and ref[i] == other[i]) : (i += 1) {}
            lcp = i;
            if (lcp < 32) return 0;
        }
        return lcp;
    }

    /// Compute-bound dynamic `B = 8..256` zero-alloc Prefill forward pass:
    /// - Chains up to 16 `B=16` NPU `mmul<4,16,8>` dispatches per layer in ONE `ERT_CMD_CHAIN` (overlapped with `ssm_ba`!).
    /// - Reads `HC`, `Out`, `Router`, `Shared Down`, and grouped `MoE` experts ONCE per chunk with `B=8` Zen 5 VNNI GEMM!
    fn stepForwardPrefillN(
        self: *Qwen4MtpEngine,
        tok_ids: []const u32,
        pos0: usize,
        compute_logits: bool,
        out_pred_last: *u32,
    ) !void {
        const n = tok_ids.len;
        const pf = &self.pf;
        const rhc = pf.rhc[0..n];
        const cur = pf.cur[0..n];
        const inj = pf.inj[0..n];
        const bout = pf.bout[0..n];
        const prof_on = self.pf_prof.enabled;
        // Only dispatch Radeon WDDM Vulkan WMMA on chunks >= 160 tokens (where 120 GPU submits amortize cleanly at 280+ tok/s);
        // short prompts (< 160 tok) run on zero-WDDM XDNA 2 B=16 mmul + Zen 5 VNNI (0% GPU, >2x lower TTFT, zero sPPT power steal!).
        const use_vk = self.vk_enabled and n >= 160;
        const eff_pf_npu: usize = if (use_vk) self.pf_npu_pct else if (self.pf_npu_pct > 0) self.pf_npu_pct else 55;
        const eff_out_npu: usize = if (use_vk) self.pf_out_npu_pct else if (self.pf_out_npu_pct > 0) self.pf_out_npu_pct else 35;

        var emb: [HIDDEN]f32 = undefined;
        const esrc = self.embedSource();
        for (0..n) |t| {
            try esrc.readRow(tok_ids[t], &emb);
            for (0..HC) |c| @memcpy(rhc[t][c * HIDDEN .. (c + 1) * HIDDEN], &emb);
        }

        var gdn_idx: usize = 0;
        var full_idx: usize = 0;

        if (self.gather_early) self.ple.prefetchPrefillN(tok_ids);
        for (self.layers, 0..) |*lw, l| {
            if (l == self.ple.layer_idx) {
                const t0 = if (prof_on) nowUs(self.freq) else 0.0;
                try self.ple.applyPrefillN(&self.pool, pf, tok_ids, rhc, self.rms_eps);
                if (prof_on) self.pf_prof.ple_us += nowUs(self.freq) - t0;
            }

            {
                const t0 = if (prof_on) nowUs(self.freq) else 0.0;
                if (use_vk and lw.vk_hc_attn_dn.gpu_addr != 0) {
                    try hcMixVkPrefillN(n, &self.vk, &self.vk_pf, &self.pool, pf, rhc, &lw.hc_attn_norm, &lw.hc_attn, lw.vk_hc_attn_dn.gpu_addr, lw.vk_hc_attn_up.gpu_addr, self.rms_eps, cur, inj);
                } else {
                    hcMixPrefillN(n, &self.pool, pf, rhc, &lw.hc_attn_norm, &lw.hc_attn, self.rms_eps, cur, inj);
                }
                if (self.dflash) |df| {
                    if (df.tapSlotForLayer(l)) |tslot| {
                        for (0..n) |t| @memcpy(pf.dflash_taps[t][tslot * HIDDEN .. (tslot + 1) * HIDDEN], &cur[t]);
                    }
                }
                if (prof_on) self.pf_prof.hc_us += nowUs(self.freq) - t0;
            }

            // 1. QKVZ (12288x2048) or QGKV (9216x2048): TRI-ENGINE CONCURRENT XDNA 2 NPU + Radeon 890M WMMA + Zen 5 VNNI + ssm_ba!
            const qkv_m: usize = if (lw.is_full) 9216 else 12288;
            {
                const t0 = if (prof_on) nowUs(self.freq) else 0.0;
                const has_qkv_lo = self.dense_q8 and lw.qkv_lo_iron.len > 0;
                const n_npu_raw: usize = if (self.has_b16 and eff_pf_npu > 0) (n * eff_pf_npu) / 100 else 0;
                const n_g: usize = if (n_npu_raw >= 16) @min(PF_B16_SLOTS, (n_npu_raw + 15) / 16) else if (self.has_b16 and eff_pf_npu == 100) @min(PF_B16_SLOTS, (n + 15) / 16) else 0;
                const n_npu_tok: usize = @min(n, n_g * 16);
                const c_slot_b: usize = if (lw.is_full) C16_SLOT_BYTES_9K else C16_SLOT_BYTES_12K;

                const rem_after_npu = n - n_npu_tok;
                const n_vk_tok: usize = if (use_vk and self.vk_qkv_pct > 0 and lw.vk_qkv.gpu_addr != 0 and rem_after_npu >= 16)
                    @min(rem_after_npu, (n * self.vk_qkv_pct) / 100)
                else
                    0;
                const cpu_base = n_npu_tok + n_vk_tok;
                const direct_qkv = (self.vk_pf.pf_qkv_imp.gpu_addr != 0);
                const vk_did_qkv_lo = (n_vk_tok > 0 and has_qkv_lo and direct_qkv and lw.vk_qkv_lo.gpu_addr != 0);

                if (n_g > 0) {
                    const PackB16Ctx = struct {
                        dst: [*]u8,
                        xs: []const [HIDDEN]f32,
                        M: usize,
                        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (g0..g1) |g| {
                                const s0 = g * 16;
                                const s1 = @min(s0 + 16, c.xs.len);
                                fillUnivB16Slot(c.dst + g * B16_SLOT_BYTES, c.M, c.xs[s0..s1]);
                            }
                        }
                    };
                    const pbctx = PackB16Ctx{ .dst = self.bo_b16.ptr, .xs = cur[0..n_npu_tok], .M = qkv_m };
                    self.pool.parallelForStep(n_g, 1, PackB16Ctx.run, @ptrCast(&pbctx));
                    try self.bo_b16.flushRange(0, n_g * B16_SLOT_BYTES);

                    const exe_b16 = if (lw.is_full) &self.exe_b16_9k else &self.exe_b16_12k;
                    for (0..n_g) |g| {
                        const r = [3]hrx.BufferRef{
                            lw.bo_qkv.ref(),
                            self.bo_b16.refSlice(g * B16_SLOT_BYTES, B16_SLOT_BYTES),
                            self.bo_c16.refSlice(g * c_slot_b, c_slot_b),
                        };
                        try self.ctx.recordDispatch(exe_b16, &r);
                    }
                    try self.ctx.flush();
                }

                // OVERLAPPED WITH NPU: Launch Radeon 890M WMMA ASYNC for [n_npu_tok .. n_npu_tok + n_vk_tok]!
                if (n_vk_tok > 0) {
                    const xf16: [*]f16 = @ptrCast(@alignCast(self.vk_pf.x_f16.ptr.?));
                    const PackVkQkvCtx = struct {
                        cur: []const [HIDDEN]f32,
                        dst: [*]f16,
                        base: usize,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |ti| {
                                q4.storeF32ToF16(c.dst[ti * HIDDEN .. (ti + 1) * HIDDEN], &c.cur[c.base + ti]);
                            }
                        }
                    };
                    const pvqc = PackVkQkvCtx{ .cur = cur, .dst = xf16, .base = n_npu_tok };
                    self.pool.parallelForStep(n_vk_tok, 1, PackVkQkvCtx.run, @ptrCast(&pvqc));
                    const qkv_y_addr = if (direct_qkv)
                        self.vk_pf.pf_qkv_imp.gpu_addr + @as(u64, n_npu_tok * qkv_m * 4)
                    else
                        self.vk_pf.y_f32.gpu_addr;
                    try self.vk.begin();
                    self.vk.recordWmmaGemm(.iron_int4, .{
                        .w_addr = lw.vk_qkv.gpu_addr,
                        .x_addr = self.vk_pf.x_f16.gpu_addr,
                        .y_addr = qkv_y_addr,
                        .M = @intCast(qkv_m),
                        .N = @intCast(n_vk_tok),
                        .K = HIDDEN,
                        .param = 8,
                        .y_stride = @intCast(qkv_m),
                        .m_off = 0,
                    });
                    if (vk_did_qkv_lo) {
                        self.vk.recordWmmaGemm(.iron_int4, .{
                            .w_addr = lw.vk_qkv_lo.gpu_addr,
                            .x_addr = self.vk_pf.x_f16.gpu_addr,
                            .y_addr = self.vk_pf.y_f32.gpu_addr,
                            .M = @intCast(qkv_m),
                            .N = @intCast(n_vk_tok),
                            .K = HIDDEN,
                            .param = 8,
                            .y_stride = @intCast(qkv_m),
                            .m_off = 0,
                        });
                    }
                    try self.vk.submitAsync();
                }

                // OVERLAPPED WITH BOTH NPU AND GPU: Zen 5 computes remaining QKV tokens [cpu_base..n] + ssm_ba simultaneously!
                if (cpu_base < n) {
                    const n_cpu = n - cpu_base;
                    const QCurI4Ctx = struct {
                        cur: []const [HIDDEN]f32,
                        pf: *PrefillScratch,
                        base: usize,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |ti| {
                                const t = c.base + ti;
                                c.pf.i4_refs[ti] = q4.quantizeXIron(
                                    &c.cur[t],
                                    c.pf.i4_4k_qe[t][0 .. HIDDEN / 2],
                                    c.pf.i4_4k_qo[t][0 .. HIDDEN / 2],
                                    c.pf.i4_4k_dx[t][0 .. HIDDEN / 32],
                                    c.pf.i4_4k_b8[t][0 .. HIDDEN / 32],
                                );
                            }
                        }
                    };
                    const qctx = QCurI4Ctx{ .cur = cur, .pf = pf, .base = cpu_base };
                    self.pool.parallelForStep(n_cpu, 1, QCurI4Ctx.run, @ptrCast(&qctx));
                    ironMatvecPrefillN(8, HIDDEN, &self.pool, lw.bo_qkv.bytes(), qkv_m / 8, pf.i4_refs[0..n_cpu], pf.qkv[cpu_base * qkv_m .. n * qkv_m], qkv_m);
                    if (has_qkv_lo) {
                        ironMatvecAddPrefillN(8, HIDDEN, &self.pool, lw.qkv_lo_iron, qkv_m / 8, pf.i4_refs[0..n_cpu], pf.qkv[cpu_base * qkv_m .. n * qkv_m], qkv_m);
                    }
                }

                if (!lw.is_full) {
                    const QBaCtx = struct {
                        cur: []const [HIDDEN]f32,
                        pf: *PrefillScratch,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |t| {
                                c.pf.q8_refs[t] = q4.quantizeXQ8(&c.cur[t], c.pf.q8_8k_q[t][0..HIDDEN], c.pf.q8_8k_dx[t][0 .. HIDDEN / 32], c.pf.q8_8k_b[t][0 .. HIDDEN / 32]);
                            }
                        }
                    };
                    const qbctx = QBaCtx{ .cur = cur, .pf = pf };
                    self.pool.parallelForStep(n, 1, QBaCtx.run, @ptrCast(&qbctx));
                    matvecQ8PrefillN(&self.pool, lw.ssm_ba_q8, 64, HIDDEN, pf.q8_refs[0..n], pf.ba_out[0 .. n * 64], 64);
                    for (0..n) |t| {
                        const ba_t = pf.ba_out[t * 64 .. (t + 1) * 64];
                        for (0..32) |h| {
                            pf.betas[t][h] = sigmoid(ba_t[h]);
                            pf.decays[t][h] = @exp(lw.ssm_a[h] * softplus(ba_t[32 + h] + lw.ssm_dt[h]));
                        }
                    }
                }

                if (n_vk_tok > 0) {
                    try self.vk.waitIdle();
                    if (!direct_qkv) {
                        const y_src: [*]const f32 = @ptrCast(@alignCast(self.vk_pf.y_f32.ptr.?));
                        const CopyVkQkvCtx = struct {
                            src: [*]const f32,
                            dst: []f32,
                            M: usize,
                            base: usize,
                            fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                for (t0_i..t1_i) |ti| {
                                    @memcpy(c.dst[(c.base + ti) * c.M .. (c.base + ti + 1) * c.M], c.src[ti * c.M .. (ti + 1) * c.M]);
                                }
                            }
                        };
                        const cvqc = CopyVkQkvCtx{ .src = y_src, .dst = pf.qkv, .M = qkv_m, .base = n_npu_tok };
                        self.pool.parallelForStep(n_vk_tok, 1, CopyVkQkvCtx.run, @ptrCast(&cvqc));
                    } else if (vk_did_qkv_lo) {
                        const y_lo: [*]const f32 = @ptrCast(@alignCast(self.vk_pf.y_f32.ptr.?));
                        const AddVkQkvLoCtx = struct {
                            src: [*]const f32,
                            dst: []f32,
                            M: usize,
                            base: usize,
                            fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                for (t0_i..t1_i) |ti| {
                                    const d = c.dst[(c.base + ti) * c.M .. (c.base + ti + 1) * c.M];
                                    const s = c.src + ti * c.M;
                                    var i: usize = 0;
                                    while (i < c.M) : (i += 16) d[i..][0..16].* = @as(V16, d[i..][0..16].*) + @as(V16, s[i..][0..16].*);
                                }
                            }
                        };
                        const avql = AddVkQkvLoCtx{ .src = y_lo, .dst = pf.qkv, .M = qkv_m, .base = n_npu_tok };
                        self.pool.parallelForStep(n_vk_tok, 1, AddVkQkvLoCtx.run, @ptrCast(&avql));
                    }
                }

                if (n_g > 0) {
                    try self.ctx.synchronize();
                    try self.bo_c16.invalidateRange(0, n_g * c_slot_b);

                    const UnpackC16Ctx = struct {
                        src: [*]const u8,
                        out: []f32,
                        M: usize,
                        c_slot_b: usize,
                        n_npu: usize,
                        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (g0..g1) |g| {
                                const s0 = g * 16;
                                const nv = @min(16, c.n_npu - s0);
                                unpackUnivC16Slot(c.src + g * c.c_slot_b, c.M, c.M, nv, c.out[s0 * c.M ..]);
                            }
                        }
                    };
                    const ucctx = UnpackC16Ctx{ .src = self.bo_c16.ptr, .out = pf.qkv, .M = qkv_m, .c_slot_b = c_slot_b, .n_npu = n_npu_tok };
                    self.pool.parallelForStep(n_g, 1, UnpackC16Ctx.run, @ptrCast(&ucctx));
                }

                const qkv_lo_rem: usize = if (!has_qkv_lo) 0 else if (vk_did_qkv_lo) n_npu_tok else cpu_base;
                if (qkv_lo_rem > 0) {
                    const QRemCtx = struct {
                        cur: []const [HIDDEN]f32,
                        pf: *PrefillScratch,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |t| {
                                c.pf.i4_refs[t] = q4.quantizeXIron(&c.cur[t], c.pf.i4_4k_qe[t][0 .. HIDDEN / 2], c.pf.i4_4k_qo[t][0 .. HIDDEN / 2], c.pf.i4_4k_dx[t][0 .. HIDDEN / 32], c.pf.i4_4k_b8[t][0 .. HIDDEN / 32]);
                            }
                        }
                    };
                    const qrctx_lo = QRemCtx{ .cur = cur, .pf = pf };
                    self.pool.parallelForStep(qkv_lo_rem, 1, QRemCtx.run, @ptrCast(&qrctx_lo));
                    ironMatvecAddPrefillN(8, HIDDEN, &self.pool, lw.qkv_lo_iron, qkv_m / 8, pf.i4_refs[0..qkv_lo_rem], pf.qkv[0 .. qkv_lo_rem * qkv_m], qkv_m);
                }
                if (prof_on) self.pf_prof.npu_qkv_us += nowUs(self.freq) - t0;
            }

            // 2. Full Attention (B=8 parallel Flash-Attention) OR GDN (single-barrier Conv1D + L2-hot state recurrence)
            {
                const t0 = if (prof_on) nowUs(self.freq) else 0.0;
                if (lw.is_full) {
                    const kv_stride = self.max_ctx * 512;
                    const kv_off = full_idx * kv_stride + self.cur_kv_base * 512;
                    const kv_rem = self.max_ctx - self.cur_kv_base;
                    const sc_off = kv_off / 32;
                    const lkk: []f16 = if (self.kv_mode == .f16) self.kv_k[kv_off .. kv_off + kv_rem * 512] else &.{};
                    const lkv: []f16 = if (self.kv_mode == .f16) self.kv_v[kv_off .. kv_off + kv_rem * 512] else &.{};
                    const lkk_q8: []i8 = if (self.kv_mode == .q8) self.kv_k_q8[kv_off .. kv_off + kv_rem * 512] else &.{};
                    const lkk_sc: []f16 = if (self.kv_mode == .q8) self.kv_k_sc[sc_off .. sc_off + kv_rem * 16] else &.{};
                    const lkv_q8: []i8 = if (self.kv_mode == .q8) self.kv_v_q8[kv_off .. kv_off + kv_rem * 512] else &.{};
                    const lkv_sc: []f16 = if (self.kv_mode == .q8) self.kv_v_sc[sc_off .. sc_off + kv_rem * 16] else &.{};
                    const PrepAttnCtx = struct {
                        qkv: []f32,
                        q_all: [][4096]f32,
                        g_all: [][4096]f32,
                        kv_mode: kv_cache.KvQuantMode,
                        lkk: []f16,
                        lkv: []f16,
                        lkk_q8: []i8,
                        lkk_sc: []f16,
                        lkv_q8: []i8,
                        lkv_sc: []f16,
                        q_norm: *const [256]f32,
                        k_norm: *const [256]f32,
                        pos0: usize,
                        n_rot: usize,
                        rope_theta: f32,
                        eps: f32,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |t| {
                                const pos = c.pos0 + t;
                                const fqkv_t = c.qkv[t * 9216 .. (t + 1) * 9216];
                                for (0..16) |h| {
                                    @memcpy(c.q_all[t][h * 256 .. (h + 1) * 256], fqkv_t[h * 512 .. h * 512 + 256]);
                                    @memcpy(c.g_all[t][h * 256 .. (h + 1) * 256], fqkv_t[h * 512 + 256 .. (h + 1) * 512]);
                                    q4.rmsNorm(c.q_all[t][h * 256 .. (h + 1) * 256], c.q_all[t][h * 256 .. (h + 1) * 256], c.q_norm, c.eps);
                                }
                                const k_vec = fqkv_t[8192..8704];
                                const v_vec = fqkv_t[8704..9216];
                                for (0..2) |h| q4.rmsNorm(k_vec[h * 256 .. (h + 1) * 256], k_vec[h * 256 .. (h + 1) * 256], c.k_norm, c.eps);
                                applyPartialRope(&c.q_all[t], 16, 256, c.n_rot, pos, c.rope_theta);
                                applyPartialRope(k_vec, 2, 256, c.n_rot, pos, c.rope_theta);
                                if (c.kv_mode == .q8) {
                                    kv_cache.quantizeF32ToQ8Block32(c.lkk_q8[pos * 512 ..][0..512], c.lkk_sc[pos * 16 ..][0..16], k_vec);
                                    kv_cache.quantizeF32ToQ8Block32(c.lkv_q8[pos * 512 ..][0..512], c.lkv_sc[pos * 16 ..][0..16], v_vec);
                                } else {
                                    q4.storeF32ToF16(c.lkk[pos * 512 .. (pos + 1) * 512], k_vec);
                                    q4.storeF32ToF16(c.lkv[pos * 512 .. (pos + 1) * 512], v_vec);
                                }
                            }
                        }
                    };
                    const pactx = PrepAttnCtx{
                        .qkv = pf.qkv, .q_all = pf.q_all[0..n], .g_all = pf.g_all[0..n],
                        .kv_mode = self.kv_mode,
                        .lkk = lkk, .lkv = lkv,
                        .lkk_q8 = lkk_q8, .lkk_sc = lkk_sc,
                        .lkv_q8 = lkv_q8, .lkv_sc = lkv_sc,
                        .q_norm = &lw.q_norm, .k_norm = &lw.k_norm,
                        .pos0 = pos0, .n_rot = self.n_rot, .rope_theta = self.rope_theta, .eps = self.rms_eps,
                    };
                    self.pool.parallelForStep(n, 1, PrepAttnCtx.run, @ptrCast(&pactx));

                    const inv_s: f32 = 1.0 / @sqrt(@as(f32, 256.0));
                    const kv_view = KvSlice{
                        .mode = self.kv_mode,
                        .kk_f16 = lkk,
                        .kv_f16 = lkv,
                        .kk_q8 = lkk_q8,
                        .kk_sc = lkk_sc,
                        .kv_q8 = lkv_q8,
                        .kv_sc = lkv_sc,
                    };
                    const vk_attn_pipe_ok = if (self.kv_mode == .q8)
                        (self.vk.supports_wmma and self.vk.pipe_flash_attn_q8 != vk_gpu.VK_NULL_HANDLE and
                            self.vk_pf.kv_k_sc_imp.gpu_addr != 0 and self.vk_pf.kv_v_sc_imp.gpu_addr != 0)
                    else
                        (self.vk.pipe_flash_attn != vk_gpu.VK_NULL_HANDLE);
                    const can_vk_attn = self.vk_enabled and self.vk_attn_mode != 0 and
                        vk_attn_pipe_ok and
                        self.vk_pf.pf_q_imp.gpu_addr != 0 and
                        self.vk_pf.pf_g_imp.gpu_addr != 0 and
                        self.vk_pf.pf_mo4k_imp.gpu_addr != 0 and
                        self.vk_pf.kv_k_imp.gpu_addr != 0 and
                        self.vk_pf.kv_v_imp.gpu_addr != 0 and
                        (self.vk_attn_mode >= 2 or use_vk or (n >= 16 and pos0 + n >= 1024));
                    const FlashNCtx = struct {
                        q_all: []const [4096]f32,
                        g_all: []const [4096]f32,
                        kv_view: KvSlice,
                        mo: []f32,
                        pos0: usize,
                        n: usize,
                        n_qb: usize,
                        invs: f32,
                        fn run(w0: usize, w1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (w0..w1) |wi| {
                                const h = wi / c.n_qb;
                                const qb = wi % c.n_qb;
                                const q0 = qb * 8;
                                const q_rem = @min(8, c.n - q0);
                                if (q_rem == 8) {
                                    flashAttnHeadBlock(8, h, c.q_all[q0 .. q0 + 8], c.g_all[q0 .. q0 + 8], c.kv_view, c.mo[q0 * 4096 ..], c.pos0 + q0, c.invs);
                                } else {
                                    var off: usize = 0;
                                    while (off < q_rem) {
                                        const rem = q_rem - off;
                                        if (rem >= 4) {
                                            flashAttnHeadBlock(4, h, c.q_all[q0 + off ..][0..4], c.g_all[q0 + off ..][0..4], c.kv_view, c.mo[(q0 + off) * 4096 ..], c.pos0 + q0 + off, c.invs);
                                            off += 4;
                                        } else if (rem >= 2) {
                                            flashAttnHeadBlock(2, h, c.q_all[q0 + off ..][0..2], c.g_all[q0 + off ..][0..2], c.kv_view, c.mo[(q0 + off) * 4096 ..], c.pos0 + q0 + off, c.invs);
                                            off += 2;
                                        } else {
                                            flashAttnHeadBlock(1, h, c.q_all[q0 + off ..][0..1], c.g_all[q0 + off ..][0..1], c.kv_view, c.mo[(q0 + off) * 4096 ..], c.pos0 + q0 + off, c.invs);
                                            off += 1;
                                        }
                                    }
                                }
                            }
                        }
                    };
                    if (can_vk_attn) {
                        const n_vk: usize = if (n >= 64 and self.vk_attn_pct < 100 and self.vk_attn_pct > 0)
                            @max(@as(usize, 8), ((n * self.vk_attn_pct) / 100) & ~@as(usize, 7))
                        else if (self.vk_attn_pct == 0)
                            0
                        else
                            n;
                        const n_cpu: usize = n - n_vk;
                        if (!g_vk_attn_logged and self.pf_prof.enabled) {
                            g_vk_attn_logged = true;
                            printf("[vk-attn] GPU flash-attention active ({s}): first dispatch n={d} (gpu={d} cpu={d}) pos0={d}\n", .{
                                if (self.kv_mode == .q8) "Q8_32" else "F16", n, n_vk, n_cpu, pos0,
                            });
                        }
                        if (n_vk > 0) {
                            // GPU causal flash-attention over [n_cpu..n) while Zen 5 computes [0..n_cpu) in parallel!
                            const tok_bytes: u64 = @as(u64, n_cpu) * 4096 * 4;
                            const is_q8 = (self.kv_mode == .q8);
                            try self.vk.begin();
                            self.vk.recordFlashAttn(.{
                                .q_addr = self.vk_pf.pf_q_imp.gpu_addr + tok_bytes,
                                .g_addr = self.vk_pf.pf_g_imp.gpu_addr + tok_bytes,
                                .kk_addr = self.vk_pf.kv_k_imp.gpu_addr + if (is_q8) @as(u64, kv_off) else @as(u64, kv_off) * 2,
                                .kv_addr = self.vk_pf.kv_v_imp.gpu_addr + if (is_q8) @as(u64, kv_off) else @as(u64, kv_off) * 2,
                                .mo_addr = self.vk_pf.pf_mo4k_imp.gpu_addr + tok_bytes,
                                .kk_sc_addr = if (is_q8) self.vk_pf.kv_k_sc_imp.gpu_addr + @as(u64, kv_off / 16) else 0,
                                .kv_sc_addr = if (is_q8) self.vk_pf.kv_v_sc_imp.gpu_addr + @as(u64, kv_off / 16) else 0,
                                .n = @intCast(n_vk),
                                .pos0 = @intCast(pos0 + n_cpu),
                                .invs = inv_s,
                                .kv_mode = @intFromEnum(self.kv_mode),
                            });
                            try self.vk.submitAsync();
                        }
                        if (n_cpu > 0) {
                            const n_qb = (n_cpu + 7) / 8;
                            const fnctx = FlashNCtx{
                                .q_all = pf.q_all[0..n_cpu], .g_all = pf.g_all[0..n_cpu], .kv_view = kv_view,
                                .mo = pf.mo4k, .pos0 = pos0, .n = n_cpu, .n_qb = n_qb, .invs = inv_s,
                            };
                            self.pool.parallelForStep(16 * n_qb, 1, FlashNCtx.run, @ptrCast(&fnctx));
                        }
                        if (n_vk > 0) try self.vk.waitIdle();
                    } else {
                        const n_qb = (n + 7) / 8;
                        const fnctx = FlashNCtx{
                            .q_all = pf.q_all[0..n], .g_all = pf.g_all[0..n], .kv_view = kv_view,
                            .mo = pf.mo4k, .pos0 = pos0, .n = n, .n_qb = n_qb, .invs = inv_s,
                        };
                        self.pool.parallelForStep(16 * n_qb, 1, FlashNCtx.run, @ptrCast(&fnctx));
                    }
                    full_idx += 1;
                } else {
                    // Single-barrier channel-parallel Conv1D (keeps h0, h1, h2 in registers across all `n` tokens!)
                    const chist = self.gdn_convs[gdn_idx * 3 * 8192 .. (gdn_idx + 1) * 3 * 8192];
                    const ConvNCtx = struct {
                        qkv: []f32,
                        ch: []f32,
                        cw: []const f32,
                        n: usize,
                        fn run(b0: usize, b1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (b0..b1) |bi| {
                                const c_i = bi * 16;
                                var h0: V16 = c.ch[c_i..][0..16].*;
                                var h1: V16 = c.ch[8192 + c_i ..][0..16].*;
                                var h2: V16 = c.ch[2 * 8192 + c_i ..][0..16].*;
                                var w0_a: [16]f32 = undefined;
                                var w1_a: [16]f32 = undefined;
                                var w2_a: [16]f32 = undefined;
                                var w3_a: [16]f32 = undefined;
                                inline for (0..16) |k| {
                                    const ci = c_i + k;
                                    w0_a[k] = c.cw[ci * 4 + 0];
                                    w1_a[k] = c.cw[ci * 4 + 1];
                                    w2_a[k] = c.cw[ci * 4 + 2];
                                    w3_a[k] = c.cw[ci * 4 + 3];
                                }
                                const vw0: V16 = w0_a;
                                const vw1: V16 = w1_a;
                                const vw2: V16 = w2_a;
                                const vw3: V16 = w3_a;
                                for (0..c.n) |t| {
                                    const qv = c.qkv[t * 12288 + c_i ..][0..16];
                                    const x0: V16 = qv.*;
                                    const acc: V16 = h0 * vw0 + h1 * vw1 + h2 * vw2 + x0 * vw3;
                                    h0 = h1;
                                    h1 = h2;
                                    h2 = x0;
                                    qv.* = acc * q4.fastSigmoidV16(acc);
                                }
                                c.ch[c_i..][0..16].* = h0;
                                c.ch[8192 + c_i ..][0..16].* = h1;
                                c.ch[2 * 8192 + c_i ..][0..16].* = h2;
                            }
                        }
                    };
                    const cvctx = ConvNCtx{ .qkv = pf.qkv, .ch = chist, .cw = lw.ssm_conv_w, .n = n };
                    self.pool.parallelForStep(8192 / 16, 16, ConvNCtx.run, @ptrCast(&cvctx));

                    // Fused L2Norm inside L1-hot GdnPfNCtx (eliminates full 43 MB x 30L = 1.29 GB DRAM sweep + 30 barriers!)
                    const st_off = gdn_idx * 32 * 128 * 128;
                    const GdnPfNCtx = struct {
                        qkvz_all: []const f32,
                        st_live: []f32,
                        st_base: usize,
                        mo_all: []f32,
                        dec_p: []const [32]f32,
                        bet_p: []const [32]f32,
                        snorm_p: *const [128]f32,
                        eps_p: f32,
                        n: usize,
                        fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            const inv_sq128: f32 = 1.0 / @sqrt(@as(f32, 128.0));
                            for (h0..h1) |h| {
                                const qkh = h & 15;
                                const h_off = h * 128 * 128;
                                const Sh = c.st_live[c.st_base + h_off .. c.st_base + h_off + 128 * 128];
                                var q_blk: [32][128]f32 = undefined;
                                var k_blk: [32][128]f32 = undefined;
                                var v_blk: [32][128]f32 = undefined;
                                var o_blk: [32][128]f32 = undefined;
                                var d_blk: [32]f32 = undefined;
                                var b_blk: [32]f32 = undefined;
                                var t0_c: usize = 0;
                                while (t0_c < c.n) {
                                    const clen = @min(32, c.n - t0_c);
                                    for (0..clen) |j| {
                                        const t = t0_c + j;
                                        const qkvz_t = c.qkvz_all[t * 12288 .. (t + 1) * 12288];
                                        @memcpy(&q_blk[j], qkvz_t[qkh * 128 .. (qkh + 1) * 128]);
                                        @memcpy(&k_blk[j], qkvz_t[2048 + qkh * 128 .. 2048 + (qkh + 1) * 128]);
                                        l2NormInPlace(&q_blk[j], c.eps_p);
                                        l2NormInPlace(&k_blk[j], c.eps_p);
                                        for (&q_blk[j]) |*qv_e| qv_e.* *= inv_sq128;
                                        @memcpy(&v_blk[j], qkvz_t[4096 + h * 128 .. 4096 + (h + 1) * 128]);
                                        d_blk[j] = c.dec_p[t][h];
                                        b_blk[j] = c.bet_p[t][h];
                                    }
                                    q4.gdnChunkwise32(Sh, q_blk[0..clen], k_blk[0..clen], v_blk[0..clen], d_blk[0..clen], b_blk[0..clen], o_blk[0..clen]);
                                    for (0..clen) |j| {
                                        const t = t0_c + j;
                                        const zh = c.qkvz_all[t * 12288 + 8192 + h * 128 .. t * 12288 + 8192 + (h + 1) * 128];
                                        const oh = c.mo_all[t * 4096 + h * 128 .. t * 4096 + (h + 1) * 128];
                                        q4.rmsNorm(oh, &o_blk[j], c.snorm_p, c.eps_p);
                                        var zi: usize = 0;
                                        while (zi < 128) : (zi += 16) {
                                            oh[zi..][0..16].* = @as(V16, oh[zi..][0..16].*) * q4.fastSigmoidV16(zh[zi..][0..16].*);
                                        }
                                    }
                                    t0_c += clen;
                                }
                            }
                        }
                    };
                    const gctx = GdnPfNCtx{
                        .qkvz_all = pf.qkv, .st_live = self.gdn_states, .st_base = st_off,
                        .mo_all = pf.mo4k, .dec_p = pf.decays[0..n], .bet_p = pf.betas[0..n],
                        .snorm_p = &lw.ssm_norm, .eps_p = self.rms_eps, .n = n,
                    };
                    self.pool.parallelForStep(32, 1, GdnPfNCtx.run, @ptrCast(&gctx));
                    gdn_idx += 1;
                }
                if (prof_on) self.pf_prof.gdn_attn_us += nowUs(self.freq) - t0;
            }

            // 3. Single-pass B=N Out (2048x4096): TRI-ENGINE CONCURRENT XDNA 2 NPU + Radeon 890M WMMA + Zen 5 VNNI!
            {
                const t0 = if (prof_on) nowUs(self.freq) else 0.0;
                const has_out_lo = self.dense_q8 and lw.out_lo_iron.len > 0;
                const n_out_raw: usize = if (self.has_b16_out and lw.bo_out != null and eff_out_npu > 0) (n * eff_out_npu) / 100 else 0;
                const n_og: usize = if (n_out_raw >= 8) @min(PF_B16_SLOTS, (n_out_raw + 7) / 8) else 0;
                const n_out_npu: usize = @min(n, n_og * 8);
                const rem_out = n - n_out_npu;
                const n_out_vk: usize = if (use_vk and self.vk_out_pct > 0 and lw.vk_out.gpu_addr != 0 and rem_out >= 16)
                    @min(rem_out, (n * self.vk_out_pct) / 100)
                else
                    0;
                const out_cpu_base = n_out_npu + n_out_vk;
                const direct_out = (self.vk_pf.pf_bout_imp.gpu_addr != 0);
                const vk_did_out_lo = (n_out_vk > 0 and has_out_lo and direct_out and lw.vk_out_lo.gpu_addr != 0);

                if (n_og > 0) {
                    const PackOutCtx = struct {
                        dst: [*]u8,
                        mo: []const f32,
                        n_npu: usize,
                        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (g0..g1) |g| {
                                const s0 = g * 8;
                                const nv = @min(8, c.n_npu - s0);
                                fillUnivB16K4kSlot(c.dst + g * B16_SLOT_BYTES, c.mo[s0 * 4096 ..], nv);
                            }
                        }
                    };
                    const poctx = PackOutCtx{ .dst = self.bo_b16.ptr, .mo = pf.mo4k, .n_npu = n_out_npu };
                    self.pool.parallelForStep(n_og, 1, PackOutCtx.run, @ptrCast(&poctx));
                    try self.bo_b16.flushRange(0, n_og * B16_SLOT_BYTES);

                    const bo_out_ref = lw.bo_out.?.ref();
                    for (0..n_og) |g| {
                        const r = [3]hrx.BufferRef{
                            bo_out_ref,
                            self.bo_b16.refSlice(g * B16_SLOT_BYTES, B16_SLOT_BYTES),
                            self.bo_c16.refSlice(g * C16_SLOT_BYTES_OUT, C16_SLOT_BYTES_OUT),
                        };
                        try self.ctx.recordDispatch(&self.exe_b16_out, &r);
                    }
                    try self.ctx.flush();
                }

                // OVERLAPPED WITH NPU: Launch Radeon 890M WMMA ASYNC for [n_out_npu .. out_cpu_base]!
                if (n_out_vk > 0) {
                    const xf16: [*]f16 = @ptrCast(@alignCast(self.vk_pf.x_f16.ptr.?));
                    const PackVkOutCtx = struct {
                        mo: []const f32,
                        dst: [*]f16,
                        base: usize,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |ti| {
                                const t = c.base + ti;
                                q4.storeF32ToF16(c.dst[ti * 4096 .. (ti + 1) * 4096], c.mo[t * 4096 .. (t + 1) * 4096]);
                            }
                        }
                    };
                    const pvoc = PackVkOutCtx{ .mo = pf.mo4k, .dst = xf16, .base = n_out_npu };
                    self.pool.parallelForStep(n_out_vk, 1, PackVkOutCtx.run, @ptrCast(&pvoc));
                    const out_y_addr = if (direct_out)
                        self.vk_pf.pf_bout_imp.gpu_addr + @as(u64, n_out_npu * HIDDEN * 4)
                    else
                        self.vk_pf.y_f32.gpu_addr;
                    try self.vk.begin();
                    self.vk.recordWmmaGemm(.iron_int4, .{
                        .w_addr = lw.vk_out.gpu_addr,
                        .x_addr = self.vk_pf.x_f16.gpu_addr,
                        .y_addr = out_y_addr,
                        .M = HIDDEN,
                        .N = @intCast(n_out_vk),
                        .K = 4096,
                        .param = 4,
                        .y_stride = HIDDEN,
                        .m_off = 0,
                    });
                    if (vk_did_out_lo) {
                        self.vk.recordWmmaGemm(.iron_int4, .{
                            .w_addr = lw.vk_out_lo.gpu_addr,
                            .x_addr = self.vk_pf.x_f16.gpu_addr,
                            .y_addr = self.vk_pf.y_f32.gpu_addr,
                            .M = HIDDEN,
                            .N = @intCast(n_out_vk),
                            .K = 4096,
                            .param = 4,
                            .y_stride = HIDDEN,
                            .m_off = 0,
                        });
                    }
                    try self.vk.submitAsync();
                }

                // OVERLAPPED WITH BOTH NPU AND GPU: Zen 5 VNNI computes remaining Out tokens [out_cpu_base..n]!
                if (out_cpu_base < n) {
                    const n_cpu = n - out_cpu_base;
                    const QMoCtx = struct {
                        mo: []const f32,
                        pf: *PrefillScratch,
                        base: usize,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |ti| {
                                const t = c.base + ti;
                                c.pf.i4_refs[ti] = q4.quantizeXIron(
                                    c.mo[t * 4096 .. (t + 1) * 4096],
                                    &c.pf.i4_4k_qe[t],
                                    &c.pf.i4_4k_qo[t],
                                    &c.pf.i4_4k_dx[t],
                                    &c.pf.i4_4k_b8[t],
                                );
                            }
                        }
                    };
                    const qmctx = QMoCtx{ .mo = pf.mo4k, .pf = pf, .base = out_cpu_base };
                    self.pool.parallelForStep(n_cpu, 1, QMoCtx.run, @ptrCast(&qmctx));
                    ironMatvecPrefillN(4, 4096, &self.pool, lw.out_iron, HIDDEN / 4, pf.i4_refs[0..n_cpu], @as([*]f32, @ptrCast(bout[out_cpu_base..n].ptr))[0 .. n_cpu * HIDDEN], HIDDEN);
                    if (has_out_lo) {
                        ironMatvecAddPrefillN(4, 4096, &self.pool, lw.out_lo_iron, HIDDEN / 4, pf.i4_refs[0..n_cpu], @as([*]f32, @ptrCast(bout[out_cpu_base..n].ptr))[0 .. n_cpu * HIDDEN], HIDDEN);
                    }
                }

                if (n_out_vk > 0) {
                    try self.vk.waitIdle();
                    if (!direct_out) {
                        const y_src: [*]const f32 = @ptrCast(@alignCast(self.vk_pf.y_f32.ptr.?));
                        const CopyVkOutCtx = struct {
                            src: [*]const f32,
                            out: [][HIDDEN]f32,
                            base: usize,
                            fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                for (t0_i..t1_i) |ti| {
                                    @memcpy(&c.out[c.base + ti], c.src[ti * HIDDEN .. (ti + 1) * HIDDEN]);
                                }
                            }
                        };
                        const cvoc = CopyVkOutCtx{ .src = y_src, .out = bout, .base = n_out_npu };
                        self.pool.parallelForStep(n_out_vk, 1, CopyVkOutCtx.run, @ptrCast(&cvoc));
                    } else if (vk_did_out_lo) {
                        const y_lo: [*]const f32 = @ptrCast(@alignCast(self.vk_pf.y_f32.ptr.?));
                        const AddVkOutLoCtx = struct {
                            src: [*]const f32,
                            out: [][HIDDEN]f32,
                            base: usize,
                            fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                for (t0_i..t1_i) |ti| {
                                    const d = &c.out[c.base + ti];
                                    const s = c.src + ti * HIDDEN;
                                    var i: usize = 0;
                                    while (i < HIDDEN) : (i += 16) d[i..][0..16].* = @as(V16, d[i..][0..16].*) + @as(V16, s[i..][0..16].*);
                                }
                            }
                        };
                        const avol = AddVkOutLoCtx{ .src = y_lo, .out = bout, .base = n_out_npu };
                        self.pool.parallelForStep(n_out_vk, 1, AddVkOutLoCtx.run, @ptrCast(&avol));
                    }
                }

                if (n_og > 0) {
                    try self.ctx.synchronize();
                    try self.bo_c16.invalidateRange(0, n_og * C16_SLOT_BYTES_OUT);
                    const UnpackOutCtx = struct {
                        src: [*]const u8,
                        out: [][HIDDEN]f32,
                        n_npu: usize,
                        fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (g0..g1) |g| {
                                const s0 = g * 8;
                                const nv = @min(8, c.n_npu - s0);
                                unpackUnivC16K4kSlot(c.src + g * C16_SLOT_BYTES_OUT, nv, c.out[s0 .. s0 + nv]);
                            }
                        }
                    };
                    const uoctx = UnpackOutCtx{ .src = self.bo_c16.ptr, .out = bout[0..n_out_npu], .n_npu = n_out_npu };
                    self.pool.parallelForStep(n_og, 1, UnpackOutCtx.run, @ptrCast(&uoctx));
                }

                const out_lo_rem: usize = if (!has_out_lo) 0 else if (vk_did_out_lo) n_out_npu else out_cpu_base;
                if (out_lo_rem > 0) {
                    const QMoRemCtx = struct {
                        mo: []const f32,
                        pf: *PrefillScratch,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |t| {
                                c.pf.i4_refs[t] = q4.quantizeXIron(c.mo[t * 4096 .. (t + 1) * 4096], &c.pf.i4_4k_qe[t], &c.pf.i4_4k_qo[t], &c.pf.i4_4k_dx[t], &c.pf.i4_4k_b8[t]);
                            }
                        }
                    };
                    const qmr = QMoRemCtx{ .mo = pf.mo4k, .pf = pf };
                    self.pool.parallelForStep(out_lo_rem, 1, QMoRemCtx.run, @ptrCast(&qmr));
                    ironMatvecAddPrefillN(4, 4096, &self.pool, lw.out_lo_iron, HIDDEN / 4, pf.i4_refs[0..out_lo_rem], @as([*]f32, @ptrCast(bout[0..out_lo_rem].ptr))[0 .. out_lo_rem * HIDDEN], HIDDEN);
                }
                if (prof_on) self.pf_prof.out_us += nowUs(self.freq) - t0;
            }

            {
                const t0 = if (prof_on) nowUs(self.freq) else 0.0;
                hcCombinePrefillN(n, &self.pool, rhc, bout, inj);
                if (use_vk and lw.vk_hc_ffn_dn.gpu_addr != 0) {
                    try hcMixVkPrefillN(n, &self.vk, &self.vk_pf, &self.pool, pf, rhc, &lw.hc_ffn_norm, &lw.hc_ffn, lw.vk_hc_ffn_dn.gpu_addr, lw.vk_hc_ffn_up.gpu_addr, self.rms_eps, cur, inj);
                } else {
                    hcMixPrefillN(n, &self.pool, pf, rhc, &lw.hc_ffn_norm, &lw.hc_ffn, self.rms_eps, cur, inj);
                }
                if (prof_on) self.pf_prof.hc_us += nowUs(self.freq) - t0;
            }

            // 4. Single-pass B=N Router (256x2048): exact FP32 `router_f32` when `.xdna` v2 is loaded, else B=8 VNNI Q8!
            {
                const t0 = if (prof_on) nowUs(self.freq) else 0.0;
                if (lw.router_f32.len == N_EXP * HIDDEN) {
                    const RfPfCtx = struct {
                        rw: []const f32,
                        cur: []const [HIDDEN]f32,
                        out: []f32,
                        n: usize,
                        fn run(e0: usize, e1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (e0..e1) |e| {
                                const w_row = c.rw[e * HIDDEN .. (e + 1) * HIDDEN];
                                var t: usize = 0;
                                while (t + 4 <= c.n) : (t += 4) {
                                    const v4 = q4.dotF32Batch(4, w_row, .{ &c.cur[t], &c.cur[t + 1], &c.cur[t + 2], &c.cur[t + 3] });
                                    inline for (0..4) |k| c.out[(t + k) * N_EXP + e] = v4[k];
                                }
                                while (t < c.n) : (t += 1) {
                                    c.out[t * N_EXP + e] = q4.dotF32(w_row, &c.cur[t]);
                                }
                            }
                        }
                    };
                    const rfp = RfPfCtx{ .rw = lw.router_f32, .cur = cur, .out = pf.router_logits, .n = n };
                    self.pool.parallelForStep(N_EXP, 4, RfPfCtx.run, @ptrCast(&rfp));
                } else {
                    const QRCtx = struct {
                        cur: []const [HIDDEN]f32,
                        pf: *PrefillScratch,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |t| {
                                c.pf.q8_refs[t] = q4.quantizeXQ8(&c.cur[t], c.pf.q8_8k_q[t][0..HIDDEN], c.pf.q8_8k_dx[t][0 .. HIDDEN / 32], c.pf.q8_8k_b[t][0 .. HIDDEN / 32]);
                            }
                        }
                    };
                    const qrctx = QRCtx{ .cur = cur, .pf = pf };
                    self.pool.parallelForStep(n, 1, QRCtx.run, @ptrCast(&qrctx));
                    matvecQ8PlanarPrefillN(HIDDEN, &self.pool, lw.router_q8, N_EXP, pf.q8_refs[0..n], pf.router_logits[0 .. n * N_EXP], N_EXP);
                }
                const TopKCtx = struct {
                    logits: []f32,
                    top_idx: [][TOP_K]u16,
                    top_w: [][TOP_K]f32,
                    fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (t0_i..t1_i) |t| {
                            const lp: *[N_EXP]f32 = @ptrCast(c.logits[t * N_EXP .. (t + 1) * N_EXP].ptr);
                            selectTopK(lp, &c.top_idx[t], &c.top_w[t]);
                        }
                    }
                };
                const tkctx = TopKCtx{ .logits = pf.router_logits, .top_idx = pf.top_idx[0..n], .top_w = pf.top_w[0..n] };
                self.pool.parallelForStep(n, 1, TopKCtx.run, @ptrCast(&tkctx));
                if (prof_on) self.pf_prof.router_us += nowUs(self.freq) - t0;
            }

            // 5. B=N Expert-Grouped MoE (supports `.xdna` v2 Q8 Shared Expert + WHT-128 Rotated Experts across GPU WMMA + Zen 5 VNNI!)
            {
                const t_gu0 = if (prof_on) nowUs(self.freq) else 0.0;
                const ulist = pf.ulist;
                var eid_to_ui: [N_EXP]u16 = @splat(0xFFFF);
                ulist[0] = .{ .eid = N_EXP, .cnt = @intCast(n) };
                for (0..n) |t| {
                    ulist[0].toks[t] = @intCast(t);
                    ulist[0].slots[t] = TOP_K;
                }
                var n_uniq: usize = 1;
                for (0..n) |t| {
                    for (0..TOP_K) |k| {
                        const eid = pf.top_idx[t][k];
                        const mapped = eid_to_ui[eid];
                        if (mapped != 0xFFFF) {
                            const ui: usize = mapped;
                            const ci = ulist[ui].cnt;
                            ulist[ui].toks[ci] = @intCast(t);
                            ulist[ui].slots[ci] = @intCast(k);
                            ulist[ui].cnt = ci + 1;
                        } else {
                            eid_to_ui[eid] = @intCast(n_uniq);
                            ulist[n_uniq] = .{ .eid = eid, .cnt = 1 };
                            ulist[n_uniq].toks[0] = @intCast(t);
                            ulist[n_uniq].slots[0] = @intCast(k);
                            n_uniq += 1;
                        }
                    }
                }

                // Pre-rotate `cur` -> `pf.hc_xn[0..n][0..HIDDEN]` when `.xdna` v2 WHT-128 routed experts are active!
                if (lw.exp_rot) |rot| {
                    const RotInCtx = struct {
                        cur: []const [HIDDEN]f32,
                        su: []const f32,
                        xn: [][HC_DIM]f32,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |t| q4.fwht128ScaleIn(c.xn[t][0..HIDDEN], &c.cur[t], c.su);
                        }
                    };
                    const rictx = RotInCtx{ .cur = cur, .su = rot[0..HIDDEN], .xn = pf.hc_xn[0..n] };
                    self.pool.parallelForStep(n, 1, RotInCtx.run, @ptrCast(&rictx));
                }

                const n_routed_u: usize = if (n_uniq > 1) n_uniq - 1 else 0;
                const n_vk_u: usize = if (use_vk and self.vk_moe_pct > 0 and lw.vk_moe.gpu_addr != 0 and n_routed_u > 0)
                    (n_routed_u * self.vk_moe_pct) / 100
                else
                    0;
                var p_off: u32 = 0;
                var max_cnt: u32 = 0;

                if (n_vk_u > 0) {
                    const xf16: [*]f16 = @ptrCast(@alignCast(self.vk_pf.x_f16.ptr.?));
                    const PackVkMoeCtx = struct {
                        cur: []const [HIDDEN]f32,
                        xn: []const [HC_DIM]f32,
                        use_rot: bool,
                        dst: [*]f16,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |t| {
                                const src = if (c.use_rot) c.xn[t][0..HIDDEN] else &c.cur[t];
                                q4.storeF32ToF16(c.dst[t * HIDDEN .. (t + 1) * HIDDEN], src);
                            }
                        }
                    };
                    const pvmc = PackVkMoeCtx{ .cur = cur, .xn = pf.hc_xn[0..n], .use_rot = lw.exp_rot != null, .dst = xf16 };
                    self.pool.parallelForStep(n, 1, PackVkMoeCtx.run, @ptrCast(&pvmc));

                    const jobs: [*][4]u32 = @ptrCast(@alignCast(self.vk_pf.moe_jobs.ptr.?));
                    const pairs: [*]u32 = @ptrCast(@alignCast(self.vk_pf.moe_pairs.ptr.?));
                    const sw: [*]f32 = @ptrCast(@alignCast(self.vk_pf.moe_sw.ptr.?));
                    @memset(sw[0 .. n * TOP_K], 0.0);

                    for (0..n_vk_u) |ji| {
                        const u = &ulist[1 + ji];
                        const cnt: u32 = u.cnt;
                        if (cnt > max_cnt) max_cnt = cnt;
                        jobs[ji] = .{ u.eid, p_off, cnt, 0 };
                        for (0..u.cnt) |k| {
                            const tok = u.toks[k];
                            const sl = u.slots[k];
                            const pair_idx: u32 = @as(u32, tok) * @as(u32, TOP_K) + @as(u32, sl);
                            pairs[p_off + @as(u32, @intCast(k))] = pair_idx;
                            sw[pair_idx] = pf.top_w[tok][sl];
                        }
                        p_off += cnt;
                    }

                    try self.vk.begin();
                    self.vk.recordMoeWmma(false, .{
                        .w_base_addr = lw.vk_moe.gpu_addr,
                        .x_addr = self.vk_pf.x_f16.gpu_addr,
                        .y_addr = self.vk_pf.moe_gu.gpu_addr,
                        .jobs_addr = self.vk_pf.moe_jobs.gpu_addr,
                        .pairs_addr = self.vk_pf.moe_pairs.gpu_addr,
                        .M = 2 * EXP_FF,
                        .K = HIDDEN,
                        .mi = 8,
                        .exp_stride_bytes = @intCast(2 * EXP_SLAB_BYTES),
                    }, @intCast(n_vk_u), max_cnt);
                    if (lw.exp_rot == null) {
                        self.vk.recordBarrier();
                        self.vk.recordMoeSwiglu(.{
                            .gu_addr = self.vk_pf.moe_gu.gpu_addr,
                            .mid_addr = self.vk_pf.moe_mid.gpu_addr,
                            .total_pairs = @intCast(n * TOP_K),
                            .exp_ff = EXP_FF,
                        });
                        self.vk.recordBarrier();
                        self.vk.recordMoeWmma(true, .{
                            .w_base_addr = lw.vk_moe_dn_addr,
                            .x_addr = self.vk_pf.moe_mid.gpu_addr,
                            .y_addr = self.vk_pf.moe_dn.gpu_addr,
                            .jobs_addr = self.vk_pf.moe_jobs.gpu_addr,
                            .pairs_addr = self.vk_pf.moe_pairs.gpu_addr,
                            .M = HIDDEN,
                            .K = EXP_FF,
                            .mi = 32,
                            .exp_stride_bytes = @intCast(EXP_SLAB_BYTES),
                        }, @intCast(n_vk_u), max_cnt);
                        self.vk.recordBarrier();
                        self.vk.recordMoeReduce(.{
                            .dn_addr = self.vk_pf.moe_dn.gpu_addr,
                            .slot_w_addr = self.vk_pf.moe_sw.gpu_addr,
                            .bout_addr = self.vk_pf.moe_bout.gpu_addr,
                            .N = @intCast(n),
                            .hidden = HIDDEN,
                        });
                    }
                    try self.vk.submitAsync();
                }

                const QCurMoECtx = struct {
                    cur: []const [HIDDEN]f32,
                    xn: []const [HC_DIM]f32,
                    use_rot: bool,
                    pf: *PrefillScratch,
                    fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (t0_i..t1_i) |t| {
                            const src = if (c.use_rot) c.xn[t][0..HIDDEN] else &c.cur[t];
                            c.pf.i4_refs[t] = q4.quantizeXIron(
                                src,
                                c.pf.i4_4k_qe[t][0 .. HIDDEN / 2],
                                c.pf.i4_4k_qo[t][0 .. HIDDEN / 2],
                                c.pf.i4_4k_dx[t][0 .. HIDDEN / 32],
                                c.pf.i4_4k_b8[t][0 .. HIDDEN / 32],
                            );
                        }
                    }
                };
                const qmctx = QCurMoECtx{ .cur = cur, .xn = pf.hc_xn[0..n], .use_rot = lw.exp_rot != null, .pf = pf };
                self.pool.parallelForStep(n, 1, QCurMoECtx.run, @ptrCast(&qmctx));

                // A. Shared expert (`shexp_gu_q8` Planar Q8_BF16 on `.xdna` v2, else `exp_gu_iron` slot 256!)
                if (lw.shexp_gu_q8.len > 0) {
                    const QShInCtx = struct {
                        cur: []const [HIDDEN]f32,
                        pf: *PrefillScratch,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |t| {
                                c.pf.q8_refs[t] = q4.quantizeXQ8(&c.cur[t], c.pf.q8_8k_q[t][0..HIDDEN], c.pf.q8_8k_dx[t][0 .. HIDDEN / 32], c.pf.q8_8k_b[t][0 .. HIDDEN / 32]);
                            }
                        }
                    };
                    const qsin = QShInCtx{ .cur = cur, .pf = pf };
                    self.pool.parallelForStep(n, 1, QShInCtx.run, @ptrCast(&qsin));
                    matvecQ8PlanarPrefillN(HIDDEN, &self.pool, lw.shexp_gu_q8, 2 * EXP_FF, pf.q8_refs[0..n], pf.qkv[0 .. n * 1024], 1024);
                    const ShSwiCtx = struct {
                        gu_flat: []const f32,
                        cur: []const [HIDDEN]f32,
                        sh_gate_w: *const [HIDDEN]f32,
                        pf: *PrefillScratch,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |t| {
                                const gr = c.gu_flat[t * 1024 .. t * 1024 + EXP_FF];
                                const ur = c.gu_flat[t * 1024 + EXP_FF .. (t + 1) * 1024];
                                q4.swiglu(&c.pf.smid[t], gr, ur);
                                c.pf.sh_gates[t] = sigmoid(q4.dotF32(c.sh_gate_w, &c.cur[t]));
                                c.pf.q8_refs[t] = q4.quantizeXQ8(&c.pf.smid[t], c.pf.q8_8k_q[t][0..EXP_FF], c.pf.q8_8k_dx[t][0 .. EXP_FF / 32], c.pf.q8_8k_b[t][0 .. EXP_FF / 32]);
                            }
                        }
                    };
                    const shsw = ShSwiCtx{ .gu_flat = pf.qkv, .cur = cur, .sh_gate_w = &lw.shexp_gate_inp, .pf = pf };
                    self.pool.parallelForStep(n, 1, ShSwiCtx.run, @ptrCast(&shsw));
                } else {
                    const n_sh_blk = (n + 31) / 32;
                    const ShGuFusedCtx = struct {
                        iron_b: []const u8,
                        qxs: []const q4.QuantXIronRef,
                        cur: []const [HIDDEN]f32,
                        sh_gate_w: *const [HIDDEN]f32,
                        pf: *PrefillScratch,
                        n: usize,
                        fn run(b0: usize, b1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            const tb = iron.tileBytes(8, HIDDEN);
                            const exp_base = @as(usize, N_EXP) * 2 * EXP_SLAB_BYTES;
                            var g_buf: [32][EXP_FF]f32 = undefined;
                            var u_buf: [32][EXP_FF]f32 = undefined;
                            for (b0..b1) |bi_blk| {
                                const t0_b = bi_blk * 32;
                                const cnt = @min(32, c.n - t0_b);
                                for (0..128) |ti| {
                                    const tile = c.iron_b[exp_base + ti * tb ..][0..tb];
                                    const is_up = (ti >= 64);
                                    const ch_off = (ti & 63) * 8;
                                    var off: usize = 0;
                                    while (off + 4 <= cnt) : (off += 4) {
                                        var to: [4][8]f32 = undefined;
                                        q4.ironTileMatvecVnni(4, tile, .{
                                            c.qxs[t0_b + off], c.qxs[t0_b + off + 1], c.qxs[t0_b + off + 2], c.qxs[t0_b + off + 3],
                                        }, 8, HIDDEN, &to);
                                        if (!is_up) {
                                            inline for (0..4) |k| @memcpy(g_buf[off + k][ch_off..][0..8], &to[k]);
                                        } else {
                                            inline for (0..4) |k| @memcpy(u_buf[off + k][ch_off..][0..8], &to[k]);
                                        }
                                    }
                                    while (off < cnt) {
                                        const rem = cnt - off;
                                        switch (rem) {
                                            3 => {
                                                var to: [3][8]f32 = undefined;
                                                q4.ironTileMatvecVnni(3, tile, .{ c.qxs[t0_b + off], c.qxs[t0_b + off + 1], c.qxs[t0_b + off + 2] }, 8, HIDDEN, &to);
                                                if (!is_up) {
                                                    inline for (0..3) |k| @memcpy(g_buf[off + k][ch_off..][0..8], &to[k]);
                                                } else {
                                                    inline for (0..3) |k| @memcpy(u_buf[off + k][ch_off..][0..8], &to[k]);
                                                }
                                                off += 3;
                                            },
                                            2 => {
                                                var to: [2][8]f32 = undefined;
                                                q4.ironTileMatvecVnni(2, tile, .{ c.qxs[t0_b + off], c.qxs[t0_b + off + 1] }, 8, HIDDEN, &to);
                                                if (!is_up) {
                                                    inline for (0..2) |k| @memcpy(g_buf[off + k][ch_off..][0..8], &to[k]);
                                                } else {
                                                    inline for (0..2) |k| @memcpy(u_buf[off + k][ch_off..][0..8], &to[k]);
                                                }
                                                off += 2;
                                            },
                                            else => {
                                                var to: [1][8]f32 = undefined;
                                                q4.ironTileMatvecVnni(1, tile, .{c.qxs[t0_b + off]}, 8, HIDDEN, &to);
                                                if (!is_up) {
                                                    @memcpy(g_buf[off][ch_off..][0..8], &to[0]);
                                                } else {
                                                    @memcpy(u_buf[off][ch_off..][0..8], &to[0]);
                                                }
                                                off += 1;
                                            },
                                        }
                                    }
                                }
                                for (0..cnt) |k| {
                                    const t = t0_b + k;
                                    q4.swiglu(&c.pf.smid[t], &g_buf[k], &u_buf[k]);
                                    c.pf.sh_gates[t] = sigmoid(q4.dotF32(c.sh_gate_w, &c.cur[t]));
                                    c.pf.q8_refs[t] = q4.quantizeXQ8(&c.pf.smid[t], c.pf.q8_8k_q[t][0..EXP_FF], c.pf.q8_8k_dx[t][0 .. EXP_FF / 32], c.pf.q8_8k_b[t][0 .. EXP_FF / 32]);
                                }
                            }
                        }
                    };
                    const shgu_ctx = ShGuFusedCtx{ .iron_b = lw.exp_gu_iron, .qxs = pf.i4_refs[0..n], .cur = cur, .sh_gate_w = &lw.shexp_gate_inp, .pf = pf, .n = n };
                    self.pool.parallelForStep(n_sh_blk, 1, ShGuFusedCtx.run, @ptrCast(&shgu_ctx));
                }

                // B. Expert-parallel FUSED Routed Gate+Up + (optional WHT-128) + SwiGLU + quantizeXIron!
                const GuFusedCtx = struct {
                    iron_b: []const u8,
                    ul: []const UniqExpN,
                    qxs: []const q4.QuantXIronRef,
                    rot_p: ?*const [5632]f32,
                    pf: *PrefillScratch,
                    fn run(e0: usize, e1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        const tb = iron.tileBytes(8, HIDDEN);
                        var g_buf: [32][EXP_FF]f32 = undefined;
                        var u_buf: [32][EXP_FF]f32 = undefined;
                        var swi: [EXP_FF]f32 = undefined;
                        var tmp: [EXP_FF]f32 = undefined;
                        for (e0..e1) |ui| {
                            const u = &c.ul[ui];
                            const exp_base = @as(usize, u.eid) * 2 * EXP_SLAB_BYTES;
                            var blk_off: usize = 0;
                            while (blk_off < u.cnt) {
                                const cnt = @min(32, u.cnt - blk_off);
                                for (0..128) |ti| {
                                    const tile = c.iron_b[exp_base + ti * tb ..][0..tb];
                                    const is_up = (ti >= 64);
                                    const ch_off = (ti & 63) * 8;
                                    var off: usize = 0;
                                    while (off + 4 <= cnt) : (off += 4) {
                                        var to: [4][8]f32 = undefined;
                                        q4.ironTileMatvecVnni(4, tile, .{
                                            c.qxs[u.toks[blk_off + off]],     c.qxs[u.toks[blk_off + off + 1]],
                                            c.qxs[u.toks[blk_off + off + 2]], c.qxs[u.toks[blk_off + off + 3]],
                                        }, 8, HIDDEN, &to);
                                        if (!is_up) {
                                            inline for (0..4) |k| @memcpy(g_buf[off + k][ch_off..][0..8], &to[k]);
                                        } else {
                                            inline for (0..4) |k| @memcpy(u_buf[off + k][ch_off..][0..8], &to[k]);
                                        }
                                    }
                                    while (off < cnt) {
                                        const rem = cnt - off;
                                        switch (rem) {
                                            3 => {
                                                var to: [3][8]f32 = undefined;
                                                q4.ironTileMatvecVnni(3, tile, .{
                                                    c.qxs[u.toks[blk_off + off]], c.qxs[u.toks[blk_off + off + 1]], c.qxs[u.toks[blk_off + off + 2]],
                                                }, 8, HIDDEN, &to);
                                                if (!is_up) {
                                                    inline for (0..3) |k| @memcpy(g_buf[off + k][ch_off..][0..8], &to[k]);
                                                } else {
                                                    inline for (0..3) |k| @memcpy(u_buf[off + k][ch_off..][0..8], &to[k]);
                                                }
                                                off += 3;
                                            },
                                            2 => {
                                                var to: [2][8]f32 = undefined;
                                                q4.ironTileMatvecVnni(2, tile, .{
                                                    c.qxs[u.toks[blk_off + off]], c.qxs[u.toks[blk_off + off + 1]],
                                                }, 8, HIDDEN, &to);
                                                if (!is_up) {
                                                    inline for (0..2) |k| @memcpy(g_buf[off + k][ch_off..][0..8], &to[k]);
                                                } else {
                                                    inline for (0..2) |k| @memcpy(u_buf[off + k][ch_off..][0..8], &to[k]);
                                                }
                                                off += 2;
                                            },
                                            else => {
                                                var to: [1][8]f32 = undefined;
                                                q4.ironTileMatvecVnni(1, tile, .{c.qxs[u.toks[blk_off + off]]}, 8, HIDDEN, &to);
                                                if (!is_up) {
                                                    @memcpy(g_buf[off][ch_off..][0..8], &to[0]);
                                                } else {
                                                    @memcpy(u_buf[off][ch_off..][0..8], &to[0]);
                                                }
                                                off += 1;
                                            },
                                        }
                                    }
                                }
                                for (0..cnt) |k| {
                                    const tok = u.toks[blk_off + k];
                                    const sl = u.slots[blk_off + k];
                                    if (c.rot_p) |rot| {
                                        q4.fwht128ScaleOutInPlace(&g_buf[k], rot[HIDDEN .. HIDDEN + EXP_FF]);
                                        q4.fwht128ScaleOutInPlace(&u_buf[k], rot[HIDDEN + EXP_FF .. HIDDEN + 2 * EXP_FF]);
                                        q4.swiglu(&swi, &g_buf[k], &u_buf[k]);
                                        q4.fwht128ScaleIn(&tmp, &swi, rot[HIDDEN + 2 * EXP_FF .. HIDDEN + 3 * EXP_FF]);
                                    } else {
                                        q4.swiglu(&tmp, &g_buf[k], &u_buf[k]);
                                    }
                                    c.pf.mid_qrefs[tok][sl] = q4.quantizeXIron(&tmp, &c.pf.mid_qe[tok][sl], &c.pf.mid_qo[tok][sl], &c.pf.mid_dx[tok][sl], &c.pf.mid_b8[tok][sl]);
                                }
                                blk_off += cnt;
                            }
                        }
                    }
                };
                const cpu_u_start: usize = 1 + n_vk_u;
                if (cpu_u_start < n_uniq) {
                    const guctx = GuFusedCtx{ .iron_b = lw.exp_gu_iron, .ul = ulist[cpu_u_start..n_uniq], .qxs = pf.i4_refs[0..n], .rot_p = lw.exp_rot, .pf = pf };
                    self.pool.parallelForStep(n_uniq - cpu_u_start, 1, GuFusedCtx.run, @ptrCast(&guctx));
                }

                // If Vulkan WMMA ran rotated `GU`, apply `WHT-128 + SwiGLU + WHT-128` on Zen 5 (<0.12 ms!) and launch async GPU `DN + Reduce`!
                if (n_vk_u > 0) {
                    if (lw.exp_rot) |rot| {
                        try self.vk.waitIdle();
                        const gu_f32: [*]const f32 = @ptrCast(@alignCast(self.vk_pf.moe_gu.ptr.?));
                        const mid_f16: [*]f16 = @ptrCast(@alignCast(self.vk_pf.moe_mid.ptr.?));
                        const pairs: [*]const u32 = @ptrCast(@alignCast(self.vk_pf.moe_pairs.ptr.?));
                        const VkRotMidCtx = struct {
                            gu: [*]const f32,
                            mid: [*]f16,
                            pairs: [*]const u32,
                            rot: *const [5632]f32,
                            fn run(p0: usize, p1: usize, raw: *const anyopaque) void {
                                const c: *const @This() = @ptrCast(@alignCast(raw));
                                var gl: [EXP_FF]f32 = undefined;
                                var ul_v: [EXP_FF]f32 = undefined;
                                var swi_v: [EXP_FF]f32 = undefined;
                                var mr: [EXP_FF]f32 = undefined;
                                for (p0..p1) |pi| {
                                    const pidx: usize = c.pairs[pi];
                                    @memcpy(&gl, c.gu[pidx * 1024 .. pidx * 1024 + EXP_FF]);
                                    @memcpy(&ul_v, c.gu[pidx * 1024 + EXP_FF .. (pidx + 1) * 1024]);
                                    q4.fwht128ScaleOutInPlace(&gl, c.rot[HIDDEN .. HIDDEN + EXP_FF]);
                                    q4.fwht128ScaleOutInPlace(&ul_v, c.rot[HIDDEN + EXP_FF .. HIDDEN + 2 * EXP_FF]);
                                    q4.swiglu(&swi_v, &gl, &ul_v);
                                    q4.fwht128ScaleIn(&mr, &swi_v, c.rot[HIDDEN + 2 * EXP_FF .. HIDDEN + 3 * EXP_FF]);
                                    q4.storeF32ToF16(c.mid[pidx * EXP_FF .. (pidx + 1) * EXP_FF], &mr);
                                }
                            }
                        };
                        const vrmc = VkRotMidCtx{ .gu = gu_f32, .mid = mid_f16, .pairs = pairs, .rot = rot };
                        self.pool.parallelForStep(@intCast(p_off), 8, VkRotMidCtx.run, @ptrCast(&vrmc));

                        try self.vk.begin();
                        self.vk.recordMoeWmma(true, .{
                            .w_base_addr = lw.vk_moe_dn_addr,
                            .x_addr = self.vk_pf.moe_mid.gpu_addr,
                            .y_addr = self.vk_pf.moe_dn.gpu_addr,
                            .jobs_addr = self.vk_pf.moe_jobs.gpu_addr,
                            .pairs_addr = self.vk_pf.moe_pairs.gpu_addr,
                            .M = HIDDEN,
                            .K = EXP_FF,
                            .mi = 32,
                            .exp_stride_bytes = @intCast(EXP_SLAB_BYTES),
                        }, @intCast(n_vk_u), max_cnt);
                        self.vk.recordBarrier();
                        self.vk.recordMoeReduce(.{
                            .dn_addr = self.vk_pf.moe_dn.gpu_addr,
                            .slot_w_addr = self.vk_pf.moe_sw.gpu_addr,
                            .bout_addr = self.vk_pf.moe_bout.gpu_addr,
                            .N = @intCast(n),
                            .hidden = HIDDEN,
                        });
                        try self.vk.submitAsync();
                    }
                }
                if (prof_on) self.pf_prof.moe_gu_us += nowUs(self.freq) - t_gu0;
                const t_dn0 = if (prof_on) nowUs(self.freq) else 0.0;

                const t_sh0 = if (prof_on) nowUs(self.freq) else 0.0;
                if (lw.exp_rot == null) {
                    matvecQ8PlanarPrefillN(EXP_FF, &self.pool, lw.shexp_down_q8, HIDDEN, pf.q8_refs[0..n], @as([*]f32, @ptrCast(bout.ptr))[0 .. n * HIDDEN], HIDDEN);
                    const ScaleShCtx = struct {
                        bout: [][HIDDEN]f32,
                        sh_gates: []const f32,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |t| {
                                const sg: V16 = @splat(c.sh_gates[t]);
                                var i: usize = 0;
                                while (i < HIDDEN) : (i += 16) {
                                    c.bout[t][i..][0..16].* = @as(V16, c.bout[t][i..][0..16].*) * sg;
                                }
                            }
                        }
                    };
                    const sshctx = ScaleShCtx{ .bout = bout, .sh_gates = pf.sh_gates[0..n] };
                    self.pool.parallelForStep(n, 1, ScaleShCtx.run, @ptrCast(&sshctx));
                } else {
                    @memset(@as([*]f32, @ptrCast(bout.ptr))[0 .. n * HIDDEN], 0.0);
                }
                if (prof_on) self.pf_prof.moe_sh_us += nowUs(self.freq) - t_sh0;

                // 2. Output-tile-parallel FUSED Routed Down: 64 tiles x 32 floats (128 B = 2 cache lines each)
                const t_dn_gemm = if (prof_on) nowUs(self.freq) else 0.0;
                const DnFusedCtx = struct {
                    iron_b: []const u8,
                    ul: []const UniqExpN,
                    qxs: []const [TOP_K]q4.QuantXIronRef,
                    top_w: []const [TOP_K]f32,
                    bout: [][HIDDEN]f32,
                    fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        const tb = iron.tileBytes(32, EXP_FF);
                        // Expert-outer, tile-inner (`t0_i..t1_i` = 4 contiguous tiles = 36 KB/expert):
                        // Keeps each expert's `mid_qrefs` hot in L1 across all 4 tiles & streams 36KB contiguously!
                        for (c.ul) |*u| {
                            const exp_base = @as(usize, u.eid) * EXP_SLAB_BYTES;
                            for (t0_i..t1_i) |ti| {
                                const ch0 = ti * 32;
                                const tile = c.iron_b[exp_base + ti * tb ..][0..tb];
                                var off: usize = 0;
                                while (off + 4 <= u.cnt) : (off += 4) {
                                    var to: [4][32]f32 = undefined;
                                    q4.ironTileMatvecVnni(4, tile, .{
                                        c.qxs[u.toks[off]][u.slots[off]],         c.qxs[u.toks[off + 1]][u.slots[off + 1]],
                                        c.qxs[u.toks[off + 2]][u.slots[off + 2]], c.qxs[u.toks[off + 3]][u.slots[off + 3]],
                                    }, 32, EXP_FF, &to);
                                    inline for (0..4) |bi| {
                                        const tok = u.toks[off + bi];
                                        const wv: V16 = @splat(c.top_w[tok][u.slots[off + bi]]);
                                        const dst = c.bout[tok][ch0..][0..32];
                                        dst[0..16].* = @mulAdd(V16, wv, to[bi][0..16].*, dst[0..16].*);
                                        dst[16..32].* = @mulAdd(V16, wv, to[bi][16..32].*, dst[16..32].*);
                                    }
                                }
                                while (off < u.cnt) {
                                    const rem = u.cnt - off;
                                    switch (rem) {
                                        3 => {
                                            var to: [3][32]f32 = undefined;
                                            q4.ironTileMatvecVnni(3, tile, .{
                                                c.qxs[u.toks[off]][u.slots[off]],
                                                c.qxs[u.toks[off + 1]][u.slots[off + 1]],
                                                c.qxs[u.toks[off + 2]][u.slots[off + 2]],
                                            }, 32, EXP_FF, &to);
                                            inline for (0..3) |bi| {
                                                const tok = u.toks[off + bi];
                                                const wv: V16 = @splat(c.top_w[tok][u.slots[off + bi]]);
                                                const dst = c.bout[tok][ch0..][0..32];
                                                dst[0..16].* = @mulAdd(V16, wv, to[bi][0..16].*, dst[0..16].*);
                                                dst[16..32].* = @mulAdd(V16, wv, to[bi][16..32].*, dst[16..32].*);
                                            }
                                            off += 3;
                                        },
                                        2 => {
                                            var to: [2][32]f32 = undefined;
                                            q4.ironTileMatvecVnni(2, tile, .{
                                                c.qxs[u.toks[off]][u.slots[off]],
                                                c.qxs[u.toks[off + 1]][u.slots[off + 1]],
                                            }, 32, EXP_FF, &to);
                                            inline for (0..2) |bi| {
                                                const tok = u.toks[off + bi];
                                                const wv: V16 = @splat(c.top_w[tok][u.slots[off + bi]]);
                                                const dst = c.bout[tok][ch0..][0..32];
                                                dst[0..16].* = @mulAdd(V16, wv, to[bi][0..16].*, dst[0..16].*);
                                                dst[16..32].* = @mulAdd(V16, wv, to[bi][16..32].*, dst[16..32].*);
                                            }
                                            off += 2;
                                        },
                                        else => {
                                            var to: [1][32]f32 = undefined;
                                            q4.ironTileMatvecVnni(1, tile, .{c.qxs[u.toks[off]][u.slots[off]]}, 32, EXP_FF, &to);
                                            const tok = u.toks[off];
                                            const wv: V16 = @splat(c.top_w[tok][u.slots[off]]);
                                            const dst = c.bout[tok][ch0..][0..32];
                                            dst[0..16].* = @mulAdd(V16, wv, to[0][0..16].*, dst[0..16].*);
                                            dst[16..32].* = @mulAdd(V16, wv, to[0][16..32].*, dst[16..32].*);
                                            off += 1;
                                        },
                                    }
                                }
                            }
                        }
                    }
                };
                if (cpu_u_start < n_uniq) {
                    const dnctx = DnFusedCtx{ .iron_b = lw.exp_dn_iron, .ul = ulist[cpu_u_start..n_uniq], .qxs = pf.mid_qrefs[0..n], .top_w = pf.top_w[0..n], .bout = bout };
                    self.pool.parallelForStep(64, 4, DnFusedCtx.run, @ptrCast(&dnctx));
                }
                if (lw.exp_rot != null) {
                    const t_sh1 = if (prof_on) nowUs(self.freq) else 0.0;
                    matvecQ8PlanarPrefillN(EXP_FF, &self.pool, lw.shexp_down_q8, HIDDEN, pf.q8_refs[0..n], pf.qkv[0 .. n * HIDDEN], HIDDEN);
                    if (prof_on) self.pf_prof.moe_sh_us += nowUs(self.freq) - t_sh1;
                }
                if (n_vk_u > 0) {
                    try self.vk.waitIdle();
                }
                if (lw.exp_rot) |rot| {
                    const sv_dn = rot[HIDDEN + 3 * EXP_FF .. HIDDEN + 3 * EXP_FF + HIDDEN];
                    const vk_bo: ?[*]const f32 = if (n_vk_u > 0) @ptrCast(@alignCast(self.vk_pf.moe_bout.ptr.?)) else null;
                    const FusedRotFinCtx = struct {
                        bout: [][HIDDEN]f32,
                        vk_src: ?[*]const f32,
                        sv: []const f32,
                        sh_dn: []const f32,
                        sh_gates: []const f32,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |t| {
                                if (c.vk_src) |vs| {
                                    const s = vs + t * HIDDEN;
                                    var i: usize = 0;
                                    while (i < HIDDEN) : (i += 16) {
                                        c.bout[t][i..][0..16].* = @as(V16, c.bout[t][i..][0..16].*) + @as(V16, s[i..][0..16].*);
                                    }
                                }
                                q4.fwht128ScaleOutInPlace(&c.bout[t], c.sv);
                                const sg: V16 = @splat(c.sh_gates[t]);
                                const sd = c.sh_dn[t * HIDDEN .. (t + 1) * HIDDEN];
                                var j: usize = 0;
                                while (j < HIDDEN) : (j += 16) {
                                    c.bout[t][j..][0..16].* = @mulAdd(V16, sg, sd[j..][0..16].*, @as(V16, c.bout[t][j..][0..16].*));
                                }
                            }
                        }
                    };
                    const frfc = FusedRotFinCtx{ .bout = bout, .vk_src = vk_bo, .sv = sv_dn, .sh_dn = pf.qkv, .sh_gates = pf.sh_gates[0..n] };
                    self.pool.parallelForStep(n, 1, FusedRotFinCtx.run, @ptrCast(&frfc));
                } else if (n_vk_u > 0) {
                    const vk_bo: [*]const f32 = @ptrCast(@alignCast(self.vk_pf.moe_bout.ptr.?));
                    const AddVkBoCtx = struct {
                        src: [*]const f32,
                        dst: [][HIDDEN]f32,
                        fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (t0_i..t1_i) |t| {
                                const s = c.src + t * HIDDEN;
                                var i: usize = 0;
                                while (i < HIDDEN) : (i += 16) {
                                    c.dst[t][i..][0..16].* = @as(V16, c.dst[t][i..][0..16].*) + @as(V16, s[i..][0..16].*);
                                }
                            }
                        }
                    };
                    const avbc = AddVkBoCtx{ .src = vk_bo, .dst = bout };
                    self.pool.parallelForStep(n, 1, AddVkBoCtx.run, @ptrCast(&avbc));
                }
                if (prof_on) self.pf_prof.moe_dn_us += (nowUs(self.freq) - t_dn_gemm) + (t_sh0 - t_dn0);
            }

            {
                const t0 = if (prof_on) nowUs(self.freq) else 0.0;
                hcCombinePrefillN(n, &self.pool, rhc, bout, inj);
                if (prof_on) self.pf_prof.hc_us += nowUs(self.freq) - t0;
            }
        }

        if (!compute_logits) return;

        var last_rhc: [MAX_B][HC_DIM]f32 = undefined;
        @memcpy(&last_rhc[0], &rhc[n - 1]);
        var last_cur: [MAX_B][HIDDEN]f32 = undefined;
        var last_pred: [MAX_B]u32 = undefined;
        hcMixQ8Batch(1, &self.pool, &last_rhc, &self.out_hc_norm, self.out_hc_down_q8, self.out_hc_up_q8, self.rms_eps, &last_cur, null);
        try self.runLmHead(&last_cur, 1, self.lm_bos.len, &last_pred, null);
        out_pred_last.* = last_pred[0];
    }

    /// Generate up to `max_new_tokens` from `prompt_ids`, streaming every token piece to `on_token`,
    /// accelerating prefill with compute-bound `B=16` AIE2P `mmul` on XDNA 2 NPU, and reusing the 4-slot LRU prefix cache!
    pub fn generate(
        self: *Qwen4MtpEngine,
        prompt_ids_in: []const u32,
        max_new_tokens: usize,
        cb_ctx: ?*anyopaque,
        on_token: ?TokenCallback,
    ) !GenResult {
        if (prompt_ids_in.len == 0) return error.EmptyPrompt;
        errdefer self.resetState();
        self.cur_kv_base = 0;
        const max_prompt = if (self.max_ctx > MAX_B + 1) self.max_ctx - MAX_B - 1 else 1;
        const prompt_ids = if (prompt_ids_in.len > max_prompt) prompt_ids_in[prompt_ids_in.len - max_prompt ..] else prompt_ids_in;

        // 1. Live exact continuation check -> else 16-slot LRU prefix checkpoint restore -> else fresh reset
        var pf_pos: usize = 0;
        var cur_tok: u32 = 0;
        var has_cached_pred = false;
        const fed_len = self.fed_ids.items.len;
        if (fed_len > 0 and (prompt_ids.len > fed_len or (prompt_ids.len == fed_len and self.has_last_pred_tok)) and std.mem.eql(u32, prompt_ids[0..fed_len], self.fed_ids.items)) {
            pf_pos = fed_len;
            if (fed_len == prompt_ids.len) {
                cur_tok = self.last_pred_tok;
                has_cached_pred = true;
            }
        } else {
            const restored = try self.restoreLongestPrefixSlot(prompt_ids, &cur_tok, &has_cached_pred);
            if (restored > 0) {
                pf_pos = restored;
            } else {
                self.resetState();
                pf_pos = 0;
            }
        }
        const cached_tokens = pf_pos;
        const new_pf_tokens = prompt_ids.len - pf_pos;
        if (cached_tokens == 0) self.draft_tail.resetDynamic();
        self.draft_tail.noteSlice(prompt_ids);

        // Locate natural conversation checkpoint boundaries + adaptive recent_tokens LCP
        var cp1: usize = 0;
        var cp2: usize = 0;
        var cp3: usize = 0;
        const lcp_cp = if (pf_pos < prompt_ids.len) self.discoverLcpCheckpoint(prompt_ids, pf_pos) else 0;
        if (self.tok.im_end_id) |im_e| {
            var last_end: usize = 0;
            for (prompt_ids, 0..) |tid, idx| {
                if (tid == im_e and idx + 1 < prompt_ids.len) {
                    const bnd = idx + 1;
                    if (cp1 == 0 and bnd >= 64 and bnd + 8 < prompt_ids.len) cp1 = bnd;
                    if (bnd + 4 < prompt_ids.len) last_end = bnd;
                }
            }
            if (last_end > cp1 and last_end >= 64) cp2 = last_end;
        }
        if (self.snap3_enabled) {
            const tail_start = if (cp2 > 0) cp2 else cp1;
            if (prompt_ids.len > tail_start + 256) {
                const cand = tail_start + (((prompt_ids.len - tail_start - 64) / 128) * 128);
                if (cand > tail_start + 64 and cand + 16 < prompt_ids.len) cp3 = cand;
            }
        }

        const t_pf0 = nowUs(self.freq);
        if (self.pf_prof.enabled) self.pf_prof = .{ .enabled = true };
        var out_h: [MAX_B][HC_DIM]f32 = undefined;
        var out_preds: [MAX_B]u32 = undefined;
        var mtp_h_dummy: [HC_DIM]f32 = undefined;

        while (pf_pos < prompt_ids.len) {
            // Stop cleanly at upcoming prefix checkpoint boundaries so we snapshot exact turn states!
            var seg_end: usize = prompt_ids.len;
            if (cp1 > pf_pos and cp1 < seg_end) seg_end = cp1;
            if (cp2 > pf_pos and cp2 < seg_end) seg_end = cp2;
            if (cp3 > pf_pos and cp3 < seg_end) seg_end = cp3;
            if (lcp_cp > pf_pos and lcp_cp < seg_end) seg_end = lcp_cp;
            const seg_rem = seg_end - pf_pos;

            if (seg_rem >= 8) {
                const chunk_n: usize = @min(seg_rem, PF_MAX);
                const chunk_ids = prompt_ids[pf_pos .. pf_pos + chunk_n];
                const is_last = (pf_pos + chunk_n == prompt_ids.len);
                var pred_last: u32 = 0;
                try self.stepForwardPrefillN(chunk_ids, pf_pos, is_last, &pred_last);
                if (self.dflash) |df| {
                    const t_m0 = if (self.pf_prof.enabled) nowUs(self.freq) else 0.0;
                    df.injectCommitted(&self.pool, &self.dflash_state, self.pf.dflash_taps[0..chunk_n], pf_pos);
                    if (self.pf_prof.enabled) self.pf_prof.mtp_kv_us += nowUs(self.freq) - t_m0;
                } else if (self.mtp_k > 0) {
                    const c_end = pf_pos + chunk_n;
                    const need_mtp = (c_end + 2048 >= prompt_ids.len) or
                        (cp1 > 0 and c_end > (cp1 -| 2048) and pf_pos < cp1) or
                        (cp2 > 0 and c_end > (cp2 -| 2048) and pf_pos < cp2) or
                        (cp3 > 0 and c_end > (cp3 -| 2048) and pf_pos < cp3) or
                        (lcp_cp > 0 and c_end > (lcp_cp -| 2048) and pf_pos < lcp_cp);
                    if (need_mtp) {
                        const t_m0 = if (self.pf_prof.enabled) nowUs(self.freq) else 0.0;
                        const esrc = self.embedSource();
                        try self.mtp.stepKvOnlyPrefillN(&esrc, &self.pool, &self.pf, chunk_ids, pf_pos, 0, &self.pending_h, self.pf.rhc[0..chunk_n], self.rope_theta, self.n_rot, self.rms_eps);
                        if (self.pf_prof.enabled) self.pf_prof.mtp_kv_us += nowUs(self.freq) - t_m0;
                    }
                }
                @memcpy(&self.pending_h, &self.pf.rhc[chunk_n - 1]);
                try self.fed_ids.appendSlice(self.a, chunk_ids);
                try self.kv_resident_ids.appendSlice(self.a, chunk_ids);
                try self.suffix_idx.appendSlice(chunk_ids);
                pf_pos += chunk_n;
                if (is_last) cur_tok = pred_last;
            } else {
                const step_b: usize = seg_rem;
                const is_last = (pf_pos + step_b == prompt_ids.len);
                switch (step_b) {
                    7 => try self.stepForwardBatch(7, prompt_ids[pf_pos..][0..7].*, pf_pos, false, is_last, &out_h, &out_preds, null, null),
                    6 => try self.stepForwardBatch(6, prompt_ids[pf_pos..][0..6].*, pf_pos, false, is_last, &out_h, &out_preds, null, null),
                    5 => try self.stepForwardBatch(5, prompt_ids[pf_pos..][0..5].*, pf_pos, false, is_last, &out_h, &out_preds, null, null),
                    4 => try self.stepForwardBatch(4, prompt_ids[pf_pos..][0..4].*, pf_pos, false, is_last, &out_h, &out_preds, null, null),
                    3 => try self.stepForwardBatch(3, prompt_ids[pf_pos..][0..3].*, pf_pos, false, is_last, &out_h, &out_preds, null, null),
                    2 => try self.stepForwardBatch(2, prompt_ids[pf_pos..][0..2].*, pf_pos, false, is_last, &out_h, &out_preds, null, null),
                    else => try self.stepForwardBatch(1, .{prompt_ids[pf_pos]}, pf_pos, false, is_last, &out_h, &out_preds, null, null),
                }
                if (self.dflash) |df| {
                    const t_m0 = if (self.pf_prof.enabled) nowUs(self.freq) else 0.0;
                    df.injectCommitted(&self.pool, &self.dflash_state, self.dflash_taps[0..step_b], pf_pos);
                    if (self.pf_prof.enabled) self.pf_prof.mtp_kv_us += nowUs(self.freq) - t_m0;
                } else if (self.mtp_k > 0) {
                    const t_m0 = if (self.pf_prof.enabled) nowUs(self.freq) else 0.0;
                    const esrc = self.embedSource();
                    for (0..step_b) |t| {
                        const h_prev: *const [HC_DIM]f32 = if (t == 0) &self.pending_h else &out_h[t - 1];
                        try self.mtp.stepOne(&esrc, &self.pool, prompt_ids[pf_pos + t], pf_pos + t, 0, h_prev, &mtp_h_dummy, null, true, self.rope_theta, self.n_rot, self.rms_eps);
                    }
                    if (self.pf_prof.enabled) self.pf_prof.mtp_kv_us += nowUs(self.freq) - t_m0;
                }
                @memcpy(&self.pending_h, &out_h[step_b - 1]);
                try self.fed_ids.appendSlice(self.a, prompt_ids[pf_pos .. pf_pos + step_b]);
                try self.kv_resident_ids.appendSlice(self.a, prompt_ids[pf_pos .. pf_pos + step_b]);
                try self.suffix_idx.appendSlice(prompt_ids[pf_pos .. pf_pos + step_b]);
                pf_pos += step_b;
                if (is_last) cur_tok = out_preds[step_b - 1];
            }

            if (cp1 > 0 and pf_pos == cp1) {
                try self.savePrefixSlot(prompt_ids[0..pf_pos], true, 0, true, null);
            } else if (lcp_cp > 0 and pf_pos == lcp_cp) {
                try self.savePrefixSlot(prompt_ids[0..pf_pos], lcp_cp <= 8192, 0, true, null);
            } else if (cp2 > 0 and pf_pos == cp2) {
                try self.savePrefixSlot(prompt_ids[0..pf_pos], cp2 <= 8192, 0, false, null);
            } else if (cp3 > 0 and pf_pos == cp3) {
                try self.savePrefixSlot(prompt_ids[0..pf_pos], cp3 <= 8192, 0, false, null);
            }
        }
        if (new_pf_tokens > 0) {
            self.last_pred_tok = cur_tok;
            self.has_last_pred_tok = true;
        }
        self.recordRecentPrompt(prompt_ids) catch {};
        const ttft_ms = (nowUs(self.freq) - t_pf0) / 1000.0;
        if (self.pf_prof.enabled and new_pf_tokens > 0) {
            const p = self.pf_prof;
            printf("[pf-prof] N={d} | total={d:.1}ms ({d:.1} tok/s) | PLE={d:.1} HC={d:.1} NPU_QKV={d:.1} GDN+Attn={d:.1} Out={d:.1} Router={d:.1} MoE_GU={d:.1} MoE_DN={d:.1} MoE_SH={d:.1} MTP_KV={d:.1}\n", .{
                new_pf_tokens, ttft_ms, @as(f64, @floatFromInt(new_pf_tokens)) * 1000.0 / ttft_ms,
                p.ple_us / 1000.0, p.hc_us / 1000.0, p.npu_qkv_us / 1000.0, p.gdn_attn_us / 1000.0,
                p.out_us / 1000.0, p.router_us / 1000.0, p.moe_gu_us / 1000.0, p.moe_dn_us / 1000.0,
                p.moe_sh_us / 1000.0, p.mtp_kv_us / 1000.0,
            });
        }

        var prof = Prof{};
        var generated: usize = 0;
        var total_drafted: usize = 0;
        var total_accepted: usize = 0;
        var total_suffix_drafted: usize = 0;
        var total_suffix_accepted: usize = 0;
        var finish_reason: []const u8 = "length";
        const t_dec0 = nowUs(self.freq);
        var pos = prompt_ids.len;
        self.spec_adapt.reset();

        const think_open_id = self.tok.piece_to_id.get("<think>");
        const think_close_id = self.tok.piece_to_id.get("</think>");
        var in_think: bool = false;
        {
            const scan_start = if (prompt_ids.len > 16) prompt_ids.len - 16 else 0;
            for (prompt_ids[scan_start..]) |ptid| {
                if (self.tok.im_start_id != null and ptid == self.tok.im_start_id.?) in_think = false;
                if (think_open_id != null and ptid == think_open_id.?) in_think = true;
                if (think_close_id != null and ptid == think_close_id.?) in_think = false;
            }
        }
        var eos_kept: u8 = 0;
        const updateThinkState = struct {
            fn f(tid: u32, piece: []const u8, open_id: ?u32, close_id: ?u32, state: *bool) void {
                if (open_id != null and tid == open_id.?) {
                    state.* = true;
                    return;
                }
                if (close_id != null and tid == close_id.?) {
                    state.* = false;
                    return;
                }
                if (std.mem.indexOf(u8, piece, "</think>") != null) {
                    state.* = false;
                } else if (std.mem.indexOf(u8, piece, "<think>") != null) {
                    state.* = true;
                }
            }
        }.f;

        while (generated < max_new_tokens and pos + MAX_B < self.max_ctx) {
            // THINKING_ANSWER_ROOM: reserve >= 15% (up to 1024 tok) so open <think> closes cleanly and produces an answer!
            if (self.think_answer_room and in_think and max_new_tokens >= 128) {
                const room = @min(@as(usize, 1024), (max_new_tokens * 3) / 20);
                if (generated + room >= max_new_tokens and generated + 4 < max_new_tokens and pos + 5 < self.max_ctx) {
                    var close_ids_buf: [8]u32 = undefined;
                    var close_len: usize = 0;
                    if (think_close_id) |tcid| {
                        var nl_list: std.ArrayList(u32) = .empty;
                        defer nl_list.deinit(self.a);
                        try self.tok.encodeText("\n", &nl_list);
                        for (nl_list.items) |ntid| {
                            if (close_len < 4) {
                                close_ids_buf[close_len] = ntid;
                                close_len += 1;
                            }
                        }
                        if (close_len < 6) {
                            close_ids_buf[close_len] = tcid;
                            close_len += 1;
                        }
                        nl_list.clearRetainingCapacity();
                        try self.tok.encodeText("\n\n", &nl_list);
                        for (nl_list.items) |ntid| {
                            if (close_len < 7) {
                                close_ids_buf[close_len] = ntid;
                                close_len += 1;
                            }
                        }
                    } else {
                        var cl_list: std.ArrayList(u32) = .empty;
                        defer cl_list.deinit(self.a);
                        try self.tok.encodeText("\n</think>\n\n", &cl_list);
                        close_len = @min(cl_list.items.len, 7);
                        @memcpy(close_ids_buf[0..close_len], cl_list.items[0..close_len]);
                    }
                    if (close_len > 0) {
                        in_think = false;
                        for (close_ids_buf[0..close_len]) |ctid| {
                            const cp = self.tok.decodeToken(ctid);
                            generated += 1;
                            if (on_token) |cb| {
                                if (!cb(cb_ctx.?, ctid, cp)) break;
                            }
                        }
                        switch (close_len) {
                            7 => try self.stepForwardBatch(7, close_ids_buf[0..7].*, pos, false, true, &out_h, &out_preds, null, &prof),
                            6 => try self.stepForwardBatch(6, close_ids_buf[0..6].*, pos, false, true, &out_h, &out_preds, null, &prof),
                            5 => try self.stepForwardBatch(5, close_ids_buf[0..5].*, pos, false, true, &out_h, &out_preds, null, &prof),
                            4 => try self.stepForwardBatch(4, close_ids_buf[0..4].*, pos, false, true, &out_h, &out_preds, null, &prof),
                            3 => try self.stepForwardBatch(3, close_ids_buf[0..3].*, pos, false, true, &out_h, &out_preds, null, &prof),
                            2 => try self.stepForwardBatch(2, close_ids_buf[0..2].*, pos, false, true, &out_h, &out_preds, null, &prof),
                            else => try self.stepForwardBatch(1, .{close_ids_buf[0]}, pos, false, true, &out_h, &out_preds, null, &prof),
                        }
                        if (self.dflash) |df| {
                            df.injectCommitted(&self.pool, &self.dflash_state, self.dflash_taps[0..close_len], pos);
                        } else if (self.mtp_k > 0) {
                            const esrc = self.embedSource();
                            for (0..close_len) |t| {
                                const h_prev: *const [HC_DIM]f32 = if (t == 0) &self.pending_h else &out_h[t - 1];
                                try self.mtp.stepOne(&esrc, &self.pool, close_ids_buf[t], pos + t, 0, h_prev, &mtp_h_dummy, null, true, self.rope_theta, self.n_rot, self.rms_eps);
                            }
                        }
                        try self.fed_ids.appendSlice(self.a, close_ids_buf[0..close_len]);
                        try self.kv_resident_ids.appendSlice(self.a, close_ids_buf[0..close_len]);
                        try self.suffix_idx.appendSlice(close_ids_buf[0..close_len]);
                        self.draft_tail.noteSlice(close_ids_buf[0..close_len]);
                        cur_tok = out_preds[close_len - 1];
                        self.draft_tail.noteToken(cur_tok);
                        @memcpy(&self.pending_h, &out_h[close_len - 1]);
                        pos += close_len;
                        continue;
                    }
                }
            }

            if (cur_tok == self.tok.eos_id or (self.tok.im_end_id != null and cur_tok == self.tok.im_end_id.?)) {
                if (self.eos_guard and in_think and eos_kept < 4) {
                    eos_kept += 1;
                } else {
                    finish_reason = "stop";
                    break;
                }
            }
            const piece0 = self.tok.decodeToken(cur_tok);
            updateThinkState(cur_tok, piece0, think_open_id, think_close_id, &in_think);
            generated += 1;
            if (on_token) |cb| {
                if (!cb(cb_ctx.?, cur_tok, piece0)) {
                    finish_reason = "stop";
                    break;
                }
            }
            if (generated >= max_new_tokens) break;

            const rem_gen = max_new_tokens - generated;
            // A. Priority 1: zero-cost O(1) SuffixIndex n-gram draft (`2..7` tokens -> `B = 3..8` in ONE verify pass!)
            //    Priority 2: `RadixArk/Qwen4-35B-A3B-Dflash2` `B=8` block-diffusion NPU drafter (`1..7` adaptive tokens!)
            //    Priority 3: built-in `blk.40` MTP drafter (`1..3` tokens)
            const spec_allowed = !self.sampling.no_drafts;
            const sprop = if (spec_allowed and self.use_suffix_draft and rem_gen >= 2)
                self.suffix_idx.propose(cur_tok, @min(MAX_B - 1, rem_gen))
            else
                SuffixProposal{};
            const used_suffix = (sprop.len >= 2 and sprop.match_len >= 5);
            const allow_neural = spec_allowed and self.spec_adapt.allowNeuralDraft();
            var used_dflash = false;
            var dprop = df2.DFlash2Proposal{};
            var k_cur: usize = 0;

            if (used_suffix) {
                k_cur = sprop.len;
            } else if (allow_neural and self.dflash != null) {
                const df = self.dflash.?;
                const t_d0 = nowUs(self.freq);
                const esrc = self.embedSource();
                var anchor_emb: [HIDDEN]f32 = undefined;
                try esrc.readRow(cur_tok, &anchor_emb);
                var tail_tiles: [MAX_DRAFT_TAIL_TILES]u32 = undefined;
                const n_tail: usize = if (df.lm_chunks < self.lm_bos.len and self.use_draft_tail)
                    self.draft_tail.exportActiveTiles(df.lm_chunks, &tail_tiles)
                else
                    0;
                dprop = try df.propose(
                    self.ctx,
                    &self.pool,
                    if (self.has_b16) &self.exe_b16_12k else null,
                    if (self.has_b16_out) &self.exe_b16_out else null,
                    if (self.has_b16) &self.bo_b16 else null,
                    if (self.has_b16) &self.bo_c16 else null,
                    self.lm_bos,
                    self.lm_head_q8p,
                    tail_tiles[0..n_tail],
                    &self.dflash_state,
                    cur_tok,
                    &anchor_emb,
                    pos,
                    @min(df2.MASK_ROWS, rem_gen),
                    self.sampling.temperature > 0.01,
                    self.sampling,
                    self.fed_ids.items,
                    self.prng.random(),
                );
                prof.draft_us += nowUs(self.freq) - t_d0;
                used_dflash = true;
                k_cur = dprop.verify_width;
            } else if (allow_neural and self.mtp_k > 0) {
                k_cur = @min(self.mtp_k, rem_gen);
            }

            if (k_cur == 0) {
                self.spec_adapt.tickCooldown(1);
                try self.stepForwardBatch(1, .{cur_tok}, pos, false, true, &out_h, &out_preds, null, &prof);
                if (self.dflash) |df| {
                    const t_c0 = nowUs(self.freq);
                    df.injectCommitted(&self.pool, &self.dflash_state, self.dflash_taps[0..1], pos);
                    if (used_dflash) self.dflash_state.noteVerifyOutcome(&dprop.top_probs, 0, 0, false, pos, self.sampling.temperature > 0.01);
                    prof.catchup_us += nowUs(self.freq) - t_c0;
                } else if (self.mtp_k > 0) {
                    const esrc = self.embedSource();
                    try self.mtp.stepOne(&esrc, &self.pool, cur_tok, pos, 0, &self.pending_h, &mtp_h_dummy, null, true, self.rope_theta, self.n_rot, self.rms_eps);
                }
                try self.fed_ids.append(self.a, cur_tok);
                try self.kv_resident_ids.append(self.a, cur_tok);
                try self.suffix_idx.append(cur_tok);
                self.draft_tail.noteToken(cur_tok);
                cur_tok = out_preds[0];
                self.draft_tail.noteToken(cur_tok);
                @memcpy(&self.pending_h, &out_h[0]);
                pos += 1;
                continue;
            }

            var draft_toks: [MAX_B]u32 = undefined;
            var draft_dists: [MAX_B]Dist32 = undefined;
            draft_toks[0] = cur_tok;

            if (used_suffix) {
                for (0..k_cur) |d| {
                    draft_toks[d + 1] = sprop.tokens[d];
                    draft_dists[d] = Dist32.fromDeterministic(sprop.tokens[d]);
                }
                total_suffix_drafted += k_cur;
            } else if (used_dflash) {
                for (0..k_cur) |d| {
                    draft_toks[d + 1] = dprop.tokens[d];
                    draft_dists[d] = dprop.dists[d];
                }
            } else {
                // Draft `k_cur` candidate tokens with built-in `blk.40` MTP
                const t_d0 = nowUs(self.freq);
                var h_mtp_cur: [HC_DIM]f32 = self.pending_h;
                var h_mtp_nxt: [HC_DIM]f32 = undefined;
                var head_cur_b: [MAX_B][HIDDEN]f32 = undefined;
                var d_pred: [MAX_B]u32 = undefined;
                var d_dist: [MAX_B]Dist32 = undefined;

                const esrc = self.embedSource();
                const is_stoch_draft = (self.sampling.temperature > 0.01);
                var surv: f32 = 1.0;
                var actual_k: usize = 0;
                for (0..k_cur) |d| {
                    try self.mtp.stepOne(
                        &esrc, &self.pool, draft_toks[d], pos + d, 0,
                        &h_mtp_cur, &h_mtp_nxt, &head_cur_b[0], false, self.rope_theta, self.n_rot, self.rms_eps,
                    );
                    var d_top1_p: [MAX_B]f32 = @splat(1.0);
                    try self.runLmHeadEx(&head_cur_b, 1, self.draft_lm_chunks, &d_pred, &d_dist, null, null, &d_top1_p);
                    draft_toks[d + 1] = d_pred[0];
                    draft_dists[d] = d_dist[0];
                    h_mtp_cur = h_mtp_nxt;
                    actual_k = d + 1;
                    surv *= self.mtp.calibratedProb(d_top1_p[0], is_stoch_draft);
                    if (self.mtp_gate_enabled and actual_k < k_cur) {
                        const next_abar = (if (is_stoch_draft) self.mtp.abar_s else self.mtp.abar_g)[@min(actual_k + 1, 7)];
                        if (surv * next_abar < self.mtp_gate_thresh * 0.65) {
                            k_cur = actual_k;
                            break;
                        }
                    }
                }
                prof.draft_us += nowUs(self.freq) - t_d0;
            }
            total_drafted += k_cur;

            // B. Single Batched Verify Pass (`B = k_cur + 1`, `2..8` tokens!)
            var target_dists: [MAX_B]Dist32 = undefined;
            const ver_b = k_cur + 1;
            switch (ver_b) {
                8 => try self.stepForwardBatch(8, draft_toks[0..8].*, pos, true, true, &out_h, &out_preds, &target_dists, &prof),
                7 => try self.stepForwardBatch(7, draft_toks[0..7].*, pos, true, true, &out_h, &out_preds, &target_dists, &prof),
                6 => try self.stepForwardBatch(6, draft_toks[0..6].*, pos, true, true, &out_h, &out_preds, &target_dists, &prof),
                5 => try self.stepForwardBatch(5, draft_toks[0..5].*, pos, true, true, &out_h, &out_preds, &target_dists, &prof),
                4 => try self.stepForwardBatch(4, draft_toks[0..4].*, pos, true, true, &out_h, &out_preds, &target_dists, &prof),
                3 => try self.stepForwardBatch(3, draft_toks[0..3].*, pos, true, true, &out_h, &out_preds, &target_dists, &prof),
                else => try self.stepForwardBatch(2, draft_toks[0..2].*, pos, true, true, &out_h, &out_preds, &target_dists, &prof),
            }

            // C. Lossless Verification: exact greedy (temp<=0.01) OR exact Leviathan/Chen rejection sampling (temp>0.01)!
            var n_acc: usize = 0;
            var hit_eos = false;
            var cb_stopped = false;
            var next_tok: u32 = out_preds[0];
            const use_stochastic = (self.sampling.temperature > 0.01);
            const rng = self.prng.random();
            while (n_acc < k_cur) {
                const d_tok = draft_toks[n_acc + 1];
                const accept = if (!use_stochastic)
                    (out_preds[n_acc] == d_tok)
                else blk: {
                    const px = target_dists[n_acc].probOf(d_tok);
                    const qx = draft_dists[n_acc].probOf(d_tok);
                    break :blk (qx > 0.0 and (px >= qx or rng.float(f32) * qx < px));
                };
                if (!accept) {
                    next_tok = if (!use_stochastic)
                        out_preds[n_acc]
                    else
                        Dist32.sampleResidual(&target_dists[n_acc], &draft_dists[n_acc], rng);
                    break;
                }
                if (d_tok == self.tok.eos_id or (self.tok.im_end_id != null and d_tok == self.tok.im_end_id.?)) {
                    if (self.eos_guard and in_think and eos_kept < 4) {
                        eos_kept += 1;
                    } else {
                        hit_eos = true;
                        break;
                    }
                }
                const piece_a = self.tok.decodeToken(d_tok);
                updateThinkState(d_tok, piece_a, think_open_id, think_close_id, &in_think);
                generated += 1;
                n_acc += 1;
                if (on_token) |cb| {
                    if (!cb(cb_ctx.?, d_tok, piece_a)) {
                        cb_stopped = true;
                        break;
                    }
                }
                if (generated >= max_new_tokens) break;
            }
            if (n_acc == k_cur) next_tok = out_preds[k_cur];
            total_accepted += n_acc;
            if (used_suffix) {
                total_suffix_accepted += n_acc;
            } else {
                self.spec_adapt.recordRound(k_cur, n_acc);
            }

            if (n_acc < k_cur) {
                const UndoCtx = struct {
                    st: []f32,
                    undos: *const [MAX_B - 1][]GdnUndo,
                    snaps: *const [MAX_B - 1][]f32,
                    from_t: usize,
                    to_t: usize,
                    fn run(idx0: usize, idx1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (idx0..idx1) |u_idx| {
                            const off = u_idx * 128 * 128;
                            const Sh = c.st[off .. off + 128 * 128];
                            var t = c.from_t;
                            while (t > c.to_t) : (t -= 1) {
                                const ur = &c.undos[t - 1][u_idx];
                                if (ur.inv_d != 0.0) {
                                    const inv_v: V16 = @splat(ur.inv_d);
                                    for (0..128) |rv| {
                                        const row = Sh[rv * 128 .. (rv + 1) * 128];
                                        const neg_d: V16 = @splat(-ur.delta[rv]);
                                        var i: usize = 0;
                                        while (i < 128) : (i += 16) {
                                            const kv_u: V16 = ur.k[i..][0..16].*;
                                            const sub_v = @mulAdd(V16, neg_d, kv_u, row[i..][0..16].*);
                                            row[i..][0..16].* = sub_v * inv_v;
                                        }
                                    }
                                } else {
                                    @memcpy(Sh, c.snaps[t - 1][off .. off + 128 * 128]);
                                }
                            }
                        }
                    }
                };
                const uctx = UndoCtx{
                    .st = self.gdn_states, .undos = &self.gdn_undos, .snaps = &self.snap_gdn_states,
                    .from_t = k_cur, .to_t = n_acc,
                };
                self.pool.parallelFor(30 * 32, UndoCtx.run, @ptrCast(&uctx));
                std.mem.swap([]f32, &self.gdn_convs, &self.snap_gdn_convs[n_acc]);
                self.ple.loadSnap(&self.snap_ple[n_acc]);
            }

            if (self.dflash) |df| {
                const t_c0 = nowUs(self.freq);
                df.injectCommitted(&self.pool, &self.dflash_state, self.dflash_taps[0 .. n_acc + 1], pos);
                if (used_dflash) {
                    self.dflash_state.noteVerifyOutcome(
                        &dprop.top_probs,
                        k_cur,
                        n_acc,
                        hit_eos or cb_stopped or generated >= max_new_tokens,
                        pos,
                        use_stochastic,
                    );
                }
                prof.catchup_us += nowUs(self.freq) - t_c0;
            } else if (self.mtp_k > 0) {
                const c_start: usize = if (used_suffix) 0 else 1;
                if (c_start <= n_acc) {
                    const t_c0 = nowUs(self.freq);
                    const esrc = self.embedSource();
                    for (c_start..n_acc + 1) |t| {
                        const h_prev: *const [HC_DIM]f32 = if (t == 0) &self.pending_h else &out_h[t - 1];
                        try self.mtp.stepOne(
                            &esrc, &self.pool, draft_toks[t], pos + t, 0,
                            h_prev, &mtp_h_dummy, null, true, self.rope_theta, self.n_rot, self.rms_eps,
                        );
                    }
                    prof.catchup_us += nowUs(self.freq) - t_c0;
                }
            }

            try self.fed_ids.appendSlice(self.a, draft_toks[0 .. n_acc + 1]);
            try self.kv_resident_ids.appendSlice(self.a, draft_toks[0 .. n_acc + 1]);
            try self.suffix_idx.appendSlice(draft_toks[0 .. n_acc + 1]);
            self.draft_tail.noteSlice(draft_toks[0 .. n_acc + 1]);
            self.draft_tail.noteToken(next_tok);
            @memcpy(&self.pending_h, &out_h[n_acc]);
            cur_tok = next_tok;
            pos += n_acc + 1;

            if (hit_eos or cb_stopped) {
                finish_reason = "stop";
                break;
            }
        }

        // Save zero-copy turn-end checkpoint so multi-turn follow-ups or retries hit in <1.5 ms!
        if (self.fed_ids.items.len >= 64) {
            self.savePrefixSlot(self.fed_ids.items, false, 0, false, null) catch {};
        }

        const dec_ms = (nowUs(self.freq) - t_dec0) / 1000.0;
        const dec_tps = if (dec_ms > 0.0) @as(f64, @floatFromInt(generated)) * 1000.0 / dec_ms else 0.0;
        const pf_tps = if (ttft_ms > 0.0) @as(f64, @floatFromInt(new_pf_tokens)) * 1000.0 / ttft_ms else 0.0;
        return .{
            .prompt_tokens = prompt_ids.len,
            .cached_tokens = cached_tokens,
            .completion_tokens = generated,
            .ttft_ms = ttft_ms,
            .decode_ms = dec_ms,
            .decode_tps = dec_tps,
            .pf_tps = pf_tps,
            .accepted = total_accepted,
            .drafted = total_drafted,
            .suffix_accepted = total_suffix_accepted,
            .suffix_drafted = total_suffix_drafted,
            .prof = prof,
            .finish_reason = finish_reason,
        };
    }

    /// Prefill one of the 4 concurrent continuous-batching slots (`slot_idx` in `0..3`) at full
    /// Tri-Engine `PF_MAX` speed (`280+ tok/s`), emit token #1 immediately for low TTFT, and mark
    /// the slot ready for `stepActiveConcSlots()`.
    pub fn prefillConcSlot(
        self: *Qwen4MtpEngine,
        slot_idx: usize,
        prompt_ids_in: []const u32,
        max_new_tokens: usize,
        sampling: SamplingParams,
        cb_ctx: ?*anyopaque,
        on_token: ?TokenCallback,
        user_job: ?*anyopaque,
    ) !void {
        if (prompt_ids_in.len == 0) return error.EmptyPrompt;
        std.debug.assert(slot_idx < MAX_CONC_SLOTS);
        var sl = &self.conc_slots[slot_idx];

        if (sl.gdn_states.len == 0) {
            sl.gdn_states = try self.a.alloc(f32, self.gdn_states.len);
            sl.gdn_convs = try self.a.alloc(f32, self.gdn_convs.len);
            if (self.ple.conv_hist.len > 0) {
                sl.ple_snap.conv_hist = try self.a.alloc(f32, self.ple.conv_hist.len);
            }
        }
        @memset(sl.gdn_states, 0.0);
        @memset(sl.gdn_convs, 0.0);
        if (sl.ple_snap.conv_hist.len > 0) @memset(sl.ple_snap.conv_hist, 0.0);
        sl.ple_snap.has_prev = false;
        sl.ple_snap.has_prev2 = false;
        sl.ple_snap.prev_tok_id = 0;
        sl.ple_snap.prev2_tok_id = 0;

        // Invalidate single-stream in-place KV markers so a later `c=1` call never reads multi-slot KV.
        self.kv_resident_ids.clearRetainingCapacity();
        self.fed_ids.clearRetainingCapacity();

        const max_prompt = if (sl.slot_max_ctx > 8) sl.slot_max_ctx - 8 else 1;
        const prompt_ids = if (prompt_ids_in.len > max_prompt) prompt_ids_in[prompt_ids_in.len - max_prompt ..] else prompt_ids_in;

        // Check backed-up PrefixSlots for a reusable prefix before zeroing state!
        var matched_idx: ?usize = null;
        var matched_len: usize = 0;
        for (&self.prefix_slots, 0..) |*ps, pi| {
            if (!ps.valid or !ps.has_kv_copy) continue;
            const n = ps.tokens.items.len;
            if (n <= matched_len or n >= prompt_ids.len or n >= sl.slot_max_ctx) continue;
            if (std.mem.eql(u32, prompt_ids[0..n], ps.tokens.items)) {
                matched_len = n;
                matched_idx = pi;
            }
        }
        if (self.session_dir_len > 0) {
            if (self.loadNvmePrefixIntoSlot(prompt_ids, matched_len, sl.slot_max_ctx)) |nvme_idx| {
                matched_idx = nvme_idx;
                matched_len = self.prefix_slots[nvme_idx].kv_len;
            }
        }

        sl.fed_ids.clearRetainingCapacity();
        errdefer {
            sl.active = false;
            sl.fed_ids.clearRetainingCapacity();
        }
        try sl.fed_ids.appendSlice(self.a, prompt_ids);
        self.draft_tail.noteSlice(prompt_ids);
        sl.sampling = sampling;
        sl.prompt_tokens = prompt_ids.len;
        sl.cached_tokens = matched_len;
        sl.generated = 0;
        sl.drafted = 0;
        sl.accepted = 0;
        sl.mtp_synced = false;
        sl.max_new_tokens = max_new_tokens;
        sl.finish_reason = "length";
        sl.cb_ctx = cb_ctx;
        sl.on_token = on_token;
        sl.user_job = user_job;
        sl.active = false;

        if (matched_idx) |mi| {
            var ps = &self.prefix_slots[mi];
            const n = ps.kv_len;
            @memcpy(sl.gdn_states, ps.gdn_states);
            @memcpy(sl.gdn_convs, ps.gdn_convs);
            if (self.kv_mode == .q8) {
                for (0..10) |fl| {
                    const dst_base = fl * self.max_ctx * 512 + sl.kv_base * 512;
                    const src_base = fl * n * 512;
                    const dst_sc_base = fl * self.max_ctx * 16 + sl.kv_base * 16;
                    const src_sc_base = fl * n * 16;
                    @memcpy(self.kv_k_q8[dst_base .. dst_base + n * 512], ps.kv_k_q8[src_base .. src_base + n * 512]);
                    @memcpy(self.kv_k_sc[dst_sc_base .. dst_sc_base + n * 16], ps.kv_k_sc[src_sc_base .. src_sc_base + n * 16]);
                    @memcpy(self.kv_v_q8[dst_base .. dst_base + n * 512], ps.kv_v_q8[src_base .. src_base + n * 512]);
                    @memcpy(self.kv_v_sc[dst_sc_base .. dst_sc_base + n * 16], ps.kv_v_sc[src_sc_base .. src_sc_base + n * 16]);
                }
                if (self.mtp_k > 0 and ps.mtp_kk_q8.len == n * 512) {
                    @memcpy(self.mtp.kk_q8[sl.kv_base * 512 ..][0 .. n * 512], ps.mtp_kk_q8);
                    @memcpy(self.mtp.kk_sc[sl.kv_base * 16 ..][0 .. n * 16], ps.mtp_kk_sc);
                    @memcpy(self.mtp.kv_q8[sl.kv_base * 512 ..][0 .. n * 512], ps.mtp_kv_q8);
                    @memcpy(self.mtp.kv_sc[sl.kv_base * 16 ..][0 .. n * 16], ps.mtp_kv_sc);
                }
            } else {
                for (0..10) |fl| {
                    const dst_base = fl * self.max_ctx * 512 + sl.kv_base * 512;
                    const src_base = fl * n * 512;
                    @memcpy(self.kv_k[dst_base .. dst_base + n * 512], ps.kv_k[src_base .. src_base + n * 512]);
                    @memcpy(self.kv_v[dst_base .. dst_base + n * 512], ps.kv_v[src_base .. src_base + n * 512]);
                }
                if (self.mtp_k > 0 and ps.mtp_kk.len == n * 512) {
                    @memcpy(self.mtp.kk[sl.kv_base * 512 ..][0 .. n * 512], ps.mtp_kk);
                    @memcpy(self.mtp.kv[sl.kv_base * 512 ..][0 .. n * 512], ps.mtp_kv);
                }
            }
            self.ple.loadSnap(&ps.ple_snap);
            @memcpy(&sl.pending_h, &ps.pending_h);
            self.prefix_clock += 1;
            ps.last_tick = self.prefix_clock;
            ps.hits += 1;
        } else {
            // Reset temporary PLE state
            if (self.ple.conv_hist.len > 0) @memset(self.ple.conv_hist, 0.0);
            self.ple.has_prev = false;
            self.ple.has_prev2 = false;
            self.ple.prev_tok_id = 0;
            self.ple.prev2_tok_id = 0;
            sl.pending_h = @splat(0.0);
        }

        const saved_sampling = self.sampling;
        self.sampling = sampling;
        self.cur_kv_base = sl.kv_base;
        errdefer self.resetState();
        std.mem.swap([]f32, &self.gdn_states, &sl.gdn_states);
        std.mem.swap([]f32, &self.gdn_convs, &sl.gdn_convs);
        std.mem.swap(std.ArrayList(u32), &self.fed_ids, &sl.fed_ids);
        defer {
            std.mem.swap(std.ArrayList(u32), &self.fed_ids, &sl.fed_ids);
            std.mem.swap([]f32, &self.gdn_convs, &sl.gdn_convs);
            std.mem.swap([]f32, &self.gdn_states, &sl.gdn_states);
            self.cur_kv_base = 0;
            self.sampling = saved_sampling;
        }

        const t_pf0 = nowUs(self.freq);
        var pf_pos: usize = matched_len;
        var out_h: [MAX_B][HC_DIM]f32 = undefined;
        var out_preds: [MAX_B]u32 = undefined;
        var mtp_h_dummy: [HC_DIM]f32 = undefined;
        var cur_tok: u32 = 0;

        while (pf_pos < prompt_ids.len) {
            const rem = prompt_ids.len - pf_pos;
            if (rem >= 8) {
                const chunk_n: usize = @min(rem, PF_MAX);
                const chunk_ids = prompt_ids[pf_pos .. pf_pos + chunk_n];
                const is_last = (pf_pos + chunk_n == prompt_ids.len);
                var pred_last: u32 = 0;
                try self.stepForwardPrefillN(chunk_ids, pf_pos, is_last, &pred_last);
                if (self.mtp_k > 0 and pf_pos + chunk_n + 2048 >= prompt_ids.len) {
                    const esrc = self.embedSource();
                    try self.mtp.stepKvOnlyPrefillN(&esrc, &self.pool, &self.pf, chunk_ids, pf_pos, sl.kv_base, &sl.pending_h, self.pf.rhc[0..chunk_n], self.rope_theta, self.n_rot, self.rms_eps);
                }
                @memcpy(&sl.pending_h, &self.pf.rhc[chunk_n - 1]);
                pf_pos += chunk_n;
                if (is_last) cur_tok = pred_last;
            } else {
                const step_b: usize = if (rem >= 4) 4 else rem;
                const is_last = (pf_pos + step_b == prompt_ids.len);
                switch (step_b) {
                    4 => try self.stepForwardBatch(4, .{ prompt_ids[pf_pos], prompt_ids[pf_pos + 1], prompt_ids[pf_pos + 2], prompt_ids[pf_pos + 3] }, pf_pos, false, is_last, &out_h, &out_preds, null, null),
                    3 => try self.stepForwardBatch(3, .{ prompt_ids[pf_pos], prompt_ids[pf_pos + 1], prompt_ids[pf_pos + 2] }, pf_pos, false, is_last, &out_h, &out_preds, null, null),
                    2 => try self.stepForwardBatch(2, .{ prompt_ids[pf_pos], prompt_ids[pf_pos + 1] }, pf_pos, false, is_last, &out_h, &out_preds, null, null),
                    else => try self.stepForwardBatch(1, .{prompt_ids[pf_pos]}, pf_pos, false, is_last, &out_h, &out_preds, null, null),
                }
                if (self.mtp_k > 0) {
                    const esrc = self.embedSource();
                    for (0..step_b) |t| {
                        const h_prev: *const [HC_DIM]f32 = if (t == 0) &sl.pending_h else &out_h[t - 1];
                        try self.mtp.stepOne(&esrc, &self.pool, prompt_ids[pf_pos + t], pf_pos + t, sl.kv_base, h_prev, &mtp_h_dummy, null, true, self.rope_theta, self.n_rot, self.rms_eps);
                    }
                }
                @memcpy(&sl.pending_h, &out_h[step_b - 1]);
                pf_pos += step_b;
                if (is_last) cur_tok = out_preds[step_b - 1];
            }
        }

        self.ple.saveSnap(&sl.ple_snap);
        sl.mtp_synced = (self.mtp_k > 0);
        self.draft_tail.noteToken(cur_tok);
        sl.ttft_ms = (nowUs(self.freq) - t_pf0) / 1000.0;
        sl.pos = prompt_ids.len;
        sl.cur_tok = cur_tok;
        sl.t_dec0 = nowUs(self.freq);

        if (max_new_tokens == 0) {
            sl.t_dec_end = sl.t_dec0;
            sl.active = false;
            return;
        }
        if (cur_tok == self.tok.eos_id or (self.tok.im_end_id != null and cur_tok == self.tok.im_end_id.?)) {
            sl.finish_reason = "stop";
            sl.t_dec_end = sl.t_dec0;
            sl.active = false;
            return;
        }

        const piece0 = self.tok.decodeToken(cur_tok);
        sl.generated = 1;
        var keep = true;
        if (sl.on_token) |cb| {
            if (!cb(sl.cb_ctx.?, cur_tok, piece0)) {
                sl.finish_reason = "stop";
                keep = false;
            }
        }
        if (!keep or sl.generated >= max_new_tokens or sl.pos + 2 >= sl.slot_max_ctx) {
            sl.t_dec_end = nowUs(self.freq);
            sl.active = false;
        } else {
            sl.active = true;
        }
    }

    /// Execute ONE unified `B = 1..4` 40-layer + 248K LM-head pass (`0%` GPU!) across `B` active concurrent slots!
    /// Reads all 19.7 GB active weights ONCE across all `B` users (`universal_int4_b4` NPU + Zen 5 AVX-512 VNNI).
    fn stepMultiSlotDecode(self: *Qwen4MtpEngine, comptime B: usize, slot_idxs: [B]usize) !void {
        var rhc: [MAX_B][HC_DIM]f32 = undefined;
        var cur: [MAX_B][HIDDEN]f32 = undefined;
        var inj: [MAX_B][HC]f32 = undefined;
        var bout: [MAX_B][HIDDEN]f32 = undefined;

        var tok_ids: [B]u32 = undefined;
        var slot_snaps: [B]*PleSnap = undefined;
        var emb: [HIDDEN]f32 = undefined;
        const esrc = self.embedSource();
        inline for (0..B) |t| {
            const sl = &self.conc_slots[slot_idxs[t]];
            tok_ids[t] = sl.cur_tok;
            slot_snaps[t] = &sl.ple_snap;
            try esrc.readRow(tok_ids[t], &emb);
            for (0..HC) |c| @memcpy(rhc[t][c * HIDDEN .. (c + 1) * HIDDEN], &emb);
        }

        var gdn_idx: usize = 0;
        var full_idx: usize = 0;

        for (self.layers, 0..) |*lw, l| {
            if (l == self.ple.layer_idx) {
                try self.ple.applyMultiSlot(B, &self.pool, tok_ids, slot_snaps, &rhc, self.rms_eps);
            }

            hcMixBatch(B, &self.pool, &rhc, &lw.hc_attn_norm, &lw.hc_attn, self.rms_eps, &cur, &inj);

            if (lw.is_full) {
                try self.computeLayerQkvBatch(B, lw, &cur, true, self.fqkv_flat, null, null);

                const kv_stride = self.max_ctx * 512;
                const inv_s: f32 = 1.0 / @sqrt(@as(f32, 256.0));
                var q_all: [B][4096]f32 = undefined;
                var g_all: [B][4096]f32 = undefined;
                var kv_views: [B]KvSlice = undefined;
                var poss: [B]usize = undefined;
                inline for (0..B) |t| {
                    const sl = &self.conc_slots[slot_idxs[t]];
                    const pos = sl.pos;
                    poss[t] = pos;
                    const kv_off = full_idx * kv_stride + sl.kv_base * 512;
                    const sc_off = kv_off / 32;
                    const fqkv_v = self.fqkv_flat[t * 9216 .. (t + 1) * 9216];
                    for (0..16) |h| {
                        @memcpy(q_all[t][h * 256 .. (h + 1) * 256], fqkv_v[h * 512 .. h * 512 + 256]);
                        @memcpy(g_all[t][h * 256 .. (h + 1) * 256], fqkv_v[h * 512 + 256 .. (h + 1) * 512]);
                        q4.rmsNorm(q_all[t][h * 256 .. (h + 1) * 256], q_all[t][h * 256 .. (h + 1) * 256], &lw.q_norm, self.rms_eps);
                    }
                    const k_vec = fqkv_v[8192..8704];
                    const v_vec = fqkv_v[8704..9216];
                    for (0..2) |h| q4.rmsNorm(k_vec[h * 256 .. (h + 1) * 256], k_vec[h * 256 .. (h + 1) * 256], &lw.k_norm, self.rms_eps);
                    applyPartialRope(&q_all[t], 16, 256, self.n_rot, pos, self.rope_theta);
                    applyPartialRope(k_vec, 2, 256, self.n_rot, pos, self.rope_theta);
                    if (self.kv_mode == .q8) {
                        const lkk_q8 = self.kv_k_q8[kv_off .. kv_off + sl.slot_max_ctx * 512];
                        const lkk_sc = self.kv_k_sc[sc_off .. sc_off + sl.slot_max_ctx * 16];
                        const lkv_q8 = self.kv_v_q8[kv_off .. kv_off + sl.slot_max_ctx * 512];
                        const lkv_sc = self.kv_v_sc[sc_off .. sc_off + sl.slot_max_ctx * 16];
                        kv_cache.quantizeF32ToQ8Block32(lkk_q8[pos * 512 ..][0..512], lkk_sc[pos * 16 ..][0..16], k_vec);
                        kv_cache.quantizeF32ToQ8Block32(lkv_q8[pos * 512 ..][0..512], lkv_sc[pos * 16 ..][0..16], v_vec);
                        kv_views[t] = .{ .mode = .q8, .kk_q8 = lkk_q8, .kk_sc = lkk_sc, .kv_q8 = lkv_q8, .kv_sc = lkv_sc };
                    } else {
                        const lkk = self.kv_k[kv_off .. kv_off + sl.slot_max_ctx * 512];
                        const lkv = self.kv_v[kv_off .. kv_off + sl.slot_max_ctx * 512];
                        q4.storeF32ToF16(lkk[pos * 512 .. (pos + 1) * 512], k_vec);
                        q4.storeF32ToF16(lkv[pos * 512 .. (pos + 1) * 512], v_vec);
                        kv_views[t] = .{ .mode = .f16, .kk_f16 = lkk, .kv_f16 = lkv };
                    }
                }
                const shared_pfx = self.computeSharedSlotPrefixLen(B, slot_idxs, poss);
                if (B >= 2 and shared_pfx >= 32) {
                    const SharedFlashCtx = struct {
                        qs: *const [B][4096]f32,
                        gs: *const [B][4096]f32,
                        kvs: [B]KvSlice,
                        shared_len: usize,
                        mo: []f32,
                        poss: [B]usize,
                        invs: f32,
                        fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (h0..h1) |h| {
                                flashAttnSharedPrefixBlock(B, 1, h, c.qs[0..B], c.gs[0..B], c.kvs[0], c.shared_len, c.kvs, c.poss, c.mo, c.invs);
                            }
                        }
                    };
                    const sfctx = SharedFlashCtx{ .qs = &q_all, .gs = &g_all, .kvs = kv_views, .shared_len = shared_pfx, .mo = self.mo4k_flat, .poss = poss, .invs = inv_s };
                    self.pool.parallelForStep(16, 1, SharedFlashCtx.run, @ptrCast(&sfctx));
                } else {
                    const MultiFlashCtx = struct {
                        qs: *const [B][4096]f32,
                        gs: *const [B][4096]f32,
                        kvs: [B]KvSlice,
                        mo: []f32,
                        poss: [B]usize,
                        invs: f32,
                        fn run(w0: usize, w1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (w0..w1) |wi| {
                                const t = wi >> 4;
                                const h = wi & 15;
                                flashAttnHeadBlock(1, h, c.qs[t .. t + 1], c.gs[t .. t + 1], c.kvs[t], c.mo[t * 4096 .. (t + 1) * 4096], c.poss[t], c.invs);
                            }
                        }
                    };
                    const mfctx = MultiFlashCtx{ .qs = &q_all, .gs = &g_all, .kvs = kv_views, .mo = self.mo4k_flat, .poss = poss, .invs = inv_s };
                    self.pool.parallelForStep(B * 16, 1, MultiFlashCtx.run, @ptrCast(&mfctx));
                }
                full_idx += 1;
            } else {
                var betas: [B][32]f32 = undefined;
                var decays: [B][32]f32 = undefined;
                try self.computeLayerQkvBatch(B, lw, &cur, true, self.qkvz_flat, &betas, &decays);

                var chs: [B][]f32 = undefined;
                var sts: [B][]f32 = undefined;
                inline for (0..B) |t| {
                    const sl = &self.conc_slots[slot_idxs[t]];
                    chs[t] = sl.gdn_convs[gdn_idx * 3 * 8192 .. (gdn_idx + 1) * 3 * 8192];
                    sts[t] = sl.gdn_states;
                }
                const ConvMultiCtx = struct {
                    qkvz_all: []f32,
                    chs: [B][]f32,
                    cw: []const f32,
                    fn run(w0: usize, w1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (w0..w1) |wi| {
                            const t = wi >> 9;
                            const bi = wi & 511;
                            const c_i = bi * 16;
                            const qv = c.qkvz_all[t * 12288 .. (t + 1) * 12288];
                            const ch = c.chs[t];
                            var acc_arr: [16]f32 = undefined;
                            inline for (0..16) |k| {
                                const ch_i = c_i + k;
                                const h0 = ch[ch_i];
                                const h1 = ch[8192 + ch_i];
                                const h2 = ch[2 * 8192 + ch_i];
                                const x0 = qv[ch_i];
                                const w = c.cw[ch_i * 4 .. ch_i * 4 + 4];
                                acc_arr[k] = h0 * w[0] + h1 * w[1] + h2 * w[2] + x0 * w[3];
                                ch[ch_i] = h1;
                                ch[8192 + ch_i] = h2;
                                ch[2 * 8192 + ch_i] = x0;
                            }
                            const av16: V16 = acc_arr;
                            qv[c_i..][0..16].* = av16 * q4.fastSigmoidV16(av16);
                        }
                    }
                };
                const cmctx = ConvMultiCtx{ .qkvz_all = self.qkvz_flat, .chs = chs, .cw = lw.ssm_conv_w };
                self.pool.parallelForStep(B * (8192 / 16), 16, ConvMultiCtx.run, @ptrCast(&cmctx));

                const inv_sq128: f32 = 1.0 / @sqrt(@as(f32, 128.0));
                inline for (0..B) |t| {
                    const qkvz_v = self.qkvz_flat[t * 12288 .. (t + 1) * 12288];
                    for (0..16) |h| {
                        const qh = qkvz_v[h * 128 .. (h + 1) * 128];
                        const kh = qkvz_v[2048 + h * 128 .. 2048 + (h + 1) * 128];
                        l2NormInPlace(qh, self.rms_eps);
                        l2NormInPlace(kh, self.rms_eps);
                        for (qh) |*v| v.* *= inv_sq128;
                    }
                }

                const st_off = gdn_idx * 32 * 128 * 128;
                const GdnMultiCtx = struct {
                    qkvz_all: []const f32,
                    sts: [B][]f32,
                    st_base: usize,
                    mo_all: []f32,
                    dec_p: *const [B][32]f32,
                    bet_p: *const [B][32]f32,
                    snorm_p: *const [128]f32,
                    eps_p: f32,
                    fn run(w0: usize, w1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (w0..w1) |wi| {
                            const t = wi >> 5;
                            const h = wi & 31;
                            const qkh = h & 15;
                            const h_off = h * 128 * 128;
                            const Sh = c.sts[t][c.st_base + h_off .. c.st_base + h_off + 128 * 128];
                            const qkvz_t = c.qkvz_all[t * 12288 .. (t + 1) * 12288];
                            const qh = qkvz_t[qkh * 128 .. (qkh + 1) * 128];
                            const kh = qkvz_t[2048 + qkh * 128 .. 2048 + (qkh + 1) * 128];
                            const vh = qkvz_t[4096 + h * 128 .. 4096 + (h + 1) * 128];
                            const zh = qkvz_t[8192 + h * 128 .. 8192 + (h + 1) * 128];
                            const oh = c.mo_all[t * 4096 + h * 128 .. t * 4096 + (h + 1) * 128];
                            const dec_v: V16 = @splat(c.dec_p[t][h]);
                            const beta = c.bet_p[t][h];

                            for (0..128) |rv| {
                                const row = Sh[rv * 128 .. (rv + 1) * 128];
                                var pred_v: V16 = @splat(0.0);
                                var i: usize = 0;
                                while (i < 128) : (i += 16) {
                                    const sc_s = @as(V16, row[i..][0..16].*) * dec_v;
                                    row[i..][0..16].* = sc_s;
                                    pred_v = @mulAdd(V16, sc_s, kh[i..][0..16].*, pred_v);
                                }
                                const delta_v: V16 = @splat(beta * (vh[rv] - @reduce(.Add, pred_v)));
                                var ov_v: V16 = @splat(0.0);
                                i = 0;
                                while (i < 128) : (i += 16) {
                                    const upd = @mulAdd(V16, delta_v, kh[i..][0..16].*, row[i..][0..16].*);
                                    row[i..][0..16].* = upd;
                                    ov_v = @mulAdd(V16, upd, qh[i..][0..16].*, ov_v);
                                }
                                oh[rv] = @reduce(.Add, ov_v);
                            }
                            q4.rmsNorm(oh, oh, c.snorm_p, c.eps_p);
                            var zi: usize = 0;
                            while (zi < 128) : (zi += 16) {
                                oh[zi..][0..16].* = @as(V16, oh[zi..][0..16].*) * q4.fastSigmoidV16(zh[zi..][0..16].*);
                            }
                        }
                    }
                };
                const gmctx = GdnMultiCtx{
                    .qkvz_all = self.qkvz_flat, .sts = sts, .st_base = st_off,
                    .mo_all = self.mo4k_flat, .dec_p = &decays, .bet_p = &betas,
                    .snorm_p = &lw.ssm_norm, .eps_p = self.rms_eps,
                };
                self.pool.parallelForStep(B * 32, 1, GdnMultiCtx.run, @ptrCast(&gmctx));
                gdn_idx += 1;
            }

            try self.computeLayerOutBatch(B, lw, self.mo4k_flat, &bout);
            hcCombineBatch(B, &rhc, &bout, &inj);
            hcMixBatch(B, &self.pool, &rhc, &lw.hc_ffn_norm, &lw.hc_ffn, self.rms_eps, &cur, &inj);

            var top_idx: [MAX_B][TOP_K]u16 = undefined;
            var top_w: [MAX_B][TOP_K]f32 = undefined;
            self.computeLayerRouterBatch(B, lw, &cur, &top_idx, &top_w);

            try self.computeLayerMoeBatch(B, lw, &cur, &top_idx, &top_w, &bout);
            hcCombineBatch(B, &rhc, &bout, &inj);
        }

        hcMixQ8Batch(B, &self.pool, &rhc, &self.out_hc_norm, self.out_hc_down_q8, self.out_hc_up_q8, self.rms_eps, &cur, null);

        var out_preds: [MAX_B]u32 = @splat(0);
        var slot_samps: [MAX_B]SamplingParams = @splat(.{});
        var slot_feds: [MAX_B][]const u32 = @splat(&.{});
        inline for (0..B) |t| {
            const sl = &self.conc_slots[slot_idxs[t]];
            slot_samps[t] = sl.sampling;
            slot_feds[t] = sl.fed_ids.items;
        }
        try self.runLmHeadEx(&cur, B, self.lm_bos.len, &out_preds, null, &slot_samps, &slot_feds, null);

        var mtp_h_dummy: [HC_DIM]f32 = undefined;
        inline for (0..B) |t| {
            const sl = &self.conc_slots[slot_idxs[t]];
            const fed_tok = sl.cur_tok;
            const fed_pos = sl.pos;
            try sl.fed_ids.append(self.a, fed_tok);
            sl.pos += 1;
            const next_tok = out_preds[t];
            self.draft_tail.noteToken(next_tok);
            if (next_tok == self.tok.eos_id or (self.tok.im_end_id != null and next_tok == self.tok.im_end_id.?)) {
                sl.finish_reason = "stop";
                sl.t_dec_end = nowUs(self.freq);
                sl.active = false;
            } else {
                const piece = self.tok.decodeToken(next_tok);
                sl.generated += 1;
                var keep = true;
                if (sl.on_token) |cb| {
                    if (!cb(sl.cb_ctx.?, next_tok, piece)) {
                        sl.finish_reason = "stop";
                        keep = false;
                    }
                }
                if (!keep or sl.generated >= sl.max_new_tokens or sl.pos + 2 >= sl.slot_max_ctx) {
                    sl.t_dec_end = nowUs(self.freq);
                    sl.active = false;
                } else {
                    if (self.mtp_k > 0 and sl.mtp_synced) {
                        try self.mtp.stepOne(&esrc, &self.pool, fed_tok, fed_pos, sl.kv_base, &sl.pending_h, &mtp_h_dummy, null, true, self.rope_theta, self.n_rot, self.rms_eps);
                        @memcpy(&sl.pending_h, &rhc[t]);
                    }
                    sl.cur_tok = next_tok;
                }
            }
        }
    }

    /// Batched Speculative Decode across `P = 1..2` concurrent requests (`B = P * 2` = `2` or `4`!):
    /// 1. Batched `P`-stream `blk.40` MTP drafter + `draft_LM` (with control + rare-token tail).
    /// 2. Single unified `B = P * 2` 40-layer + full 248K LM-Head verify pass on `universal_int4_b4` NPU + Zen 5 VNNI.
    /// 3. Exact per-slot greedy or Leviathan/Chen rejection sampling with instant Rank-1 GDN/PLE undo on rejection!
    fn stepMultiSlotMtp(self: *Qwen4MtpEngine, comptime P: usize, slot_idxs: [P]usize) !void {
        const B: usize = P * 2;
        var can_spec = self.use_conc_mtp and self.mtp_k > 0;
        if (can_spec) {
            inline for (0..P) |p| {
                const sl = &self.conc_slots[slot_idxs[p]];
                if (sl.sampling.no_drafts) can_spec = false;
                if (!sl.mtp_synced or sl.pos + 3 >= sl.slot_max_ctx) can_spec = false;
            }
        }
        if (!can_spec) {
            return self.stepMultiSlotDecode(P, slot_idxs);
        }

        const esrc = self.embedSource();

        // A. Batched `P`-stream `blk.40` MTP draft + shortlist `runLmHeadEx` (`batch = P`)
        var draft_in_toks: [P]u32 = undefined;
        var draft_in_pos: [P]usize = undefined;
        var draft_kv_bases: [P]usize = undefined;
        var draft_h_ins: [P]*const [HC_DIM]f32 = undefined;
        var draft_samps: [MAX_B]SamplingParams = @splat(.{});
        var draft_feds: [MAX_B][]const u32 = @splat(&.{});
        var fed_wins: [P][130]u32 = undefined;
        var fed_win_len0: [P]usize = undefined;

        inline for (0..P) |p| {
            const sl = &self.conc_slots[slot_idxs[p]];
            draft_in_toks[p] = sl.cur_tok;
            draft_in_pos[p] = sl.pos;
            draft_kv_bases[p] = sl.kv_base;
            draft_h_ins[p] = &sl.pending_h;
            draft_samps[p] = sl.sampling;
            const flen = sl.fed_ids.items.len;
            const w0 = if (flen > 128) flen - 128 else 0;
            const n_hist = flen - w0;
            @memcpy(fed_wins[p][0..n_hist], sl.fed_ids.items[w0..flen]);
            fed_wins[p][n_hist] = sl.cur_tok;
            fed_win_len0[p] = n_hist + 1;
            draft_feds[p] = fed_wins[p][0 .. n_hist + 1];
        }

        var head_cur_b: [MAX_B][HIDDEN]f32 = undefined;
        var d_preds: [MAX_B]u32 = @splat(0);
        var d_dists: [MAX_B]Dist32 = undefined;
        try self.mtp.stepMultiSlot(P, &esrc, &self.pool, draft_in_toks, draft_in_pos, draft_kv_bases, draft_h_ins, &head_cur_b, self.rope_theta, self.n_rot, self.rms_eps);
        try self.runLmHeadEx(&head_cur_b, P, self.draft_lm_chunks, &d_preds, &d_dists, &draft_samps, &draft_feds, null);

        // B. Unified `B = P * 2` (`2` or `4`) 40-Layer + Full 248K LM-Head Verify Pass (`0%` GPU!)
        var tok_ids: [B]u32 = undefined;
        var slot_snaps: [P]*PleSnap = undefined;
        var ver_samps: [MAX_B]SamplingParams = @splat(.{});
        var ver_feds: [MAX_B][]const u32 = @splat(&.{});
        var rhc: [MAX_B][HC_DIM]f32 = undefined;
        var cur: [MAX_B][HIDDEN]f32 = undefined;
        var inj: [MAX_B][HC]f32 = undefined;
        var bout: [MAX_B][HIDDEN]f32 = undefined;
        var emb: [HIDDEN]f32 = undefined;

        inline for (0..P) |p| {
            const sl = &self.conc_slots[slot_idxs[p]];
            const d_tok = d_preds[p];
            tok_ids[p * 2] = sl.cur_tok;
            tok_ids[p * 2 + 1] = d_tok;
            slot_snaps[p] = &sl.ple_snap;
            ver_samps[p * 2] = sl.sampling;
            ver_samps[p * 2 + 1] = sl.sampling;
            const l0 = fed_win_len0[p];
            fed_wins[p][l0] = d_tok;
            ver_feds[p * 2] = fed_wins[p][0..l0];
            ver_feds[p * 2 + 1] = fed_wins[p][0 .. l0 + 1];

            inline for (0..2) |step| {
                const lane = p * 2 + step;
                try esrc.readRow(tok_ids[lane], &emb);
                for (0..HC) |c| @memcpy(rhc[lane][c * HIDDEN .. (c + 1) * HIDDEN], &emb);
            }
        }

        var gdn_idx: usize = 0;
        var full_idx: usize = 0;

        for (self.layers, 0..) |*lw, l| {
            if (l == self.ple.layer_idx) {
                try self.ple.applyMultiSlotPairs(P, &self.pool, tok_ids, slot_snaps, &self.snap_ple, &rhc, self.rms_eps);
            }

            hcMixBatch(B, &self.pool, &rhc, &lw.hc_attn_norm, &lw.hc_attn, self.rms_eps, &cur, &inj);

            if (lw.is_full) {
                try self.computeLayerQkvBatch(B, lw, &cur, true, self.fqkv_flat, null, null);

                const kv_stride = self.max_ctx * 512;
                const inv_s: f32 = 1.0 / @sqrt(@as(f32, 256.0));
                var q_all: [B][4096]f32 = undefined;
                var g_all: [B][4096]f32 = undefined;
                var kv_views: [P]KvSlice = undefined;
                var pos0s: [P]usize = undefined;

                inline for (0..P) |p| {
                    const sl = &self.conc_slots[slot_idxs[p]];
                    const pos0 = sl.pos;
                    pos0s[p] = pos0;
                    const kv_off = full_idx * kv_stride + sl.kv_base * 512;
                    const sc_off = kv_off / 32;
                    if (self.kv_mode == .q8) {
                        kv_views[p] = .{
                            .mode = .q8,
                            .kk_q8 = self.kv_k_q8[kv_off .. kv_off + sl.slot_max_ctx * 512],
                            .kk_sc = self.kv_k_sc[sc_off .. sc_off + sl.slot_max_ctx * 16],
                            .kv_q8 = self.kv_v_q8[kv_off .. kv_off + sl.slot_max_ctx * 512],
                            .kv_sc = self.kv_v_sc[sc_off .. sc_off + sl.slot_max_ctx * 16],
                        };
                    } else {
                        kv_views[p] = .{
                            .mode = .f16,
                            .kk_f16 = self.kv_k[kv_off .. kv_off + sl.slot_max_ctx * 512],
                            .kv_f16 = self.kv_v[kv_off .. kv_off + sl.slot_max_ctx * 512],
                        };
                    }
                    inline for (0..2) |step| {
                        const lane = p * 2 + step;
                        const pos = pos0 + step;
                        const fqkv_v = self.fqkv_flat[lane * 9216 .. (lane + 1) * 9216];
                        for (0..16) |h| {
                            @memcpy(q_all[lane][h * 256 .. (h + 1) * 256], fqkv_v[h * 512 .. h * 512 + 256]);
                            @memcpy(g_all[lane][h * 256 .. (h + 1) * 256], fqkv_v[h * 512 + 256 .. (h + 1) * 512]);
                            q4.rmsNorm(q_all[lane][h * 256 .. (h + 1) * 256], q_all[lane][h * 256 .. (h + 1) * 256], &lw.q_norm, self.rms_eps);
                        }
                        const k_vec = fqkv_v[8192..8704];
                        const v_vec = fqkv_v[8704..9216];
                        for (0..2) |h| q4.rmsNorm(k_vec[h * 256 .. (h + 1) * 256], k_vec[h * 256 .. (h + 1) * 256], &lw.k_norm, self.rms_eps);
                        applyPartialRope(&q_all[lane], 16, 256, self.n_rot, pos, self.rope_theta);
                        applyPartialRope(k_vec, 2, 256, self.n_rot, pos, self.rope_theta);
                        if (self.kv_mode == .q8) {
                            kv_cache.quantizeF32ToQ8Block32(self.kv_k_q8[kv_off + pos * 512 ..][0..512], self.kv_k_sc[sc_off + pos * 16 ..][0..16], k_vec);
                            kv_cache.quantizeF32ToQ8Block32(self.kv_v_q8[kv_off + pos * 512 ..][0..512], self.kv_v_sc[sc_off + pos * 16 ..][0..16], v_vec);
                        } else {
                            q4.storeF32ToF16(self.kv_k[kv_off + pos * 512 ..][0..512], k_vec);
                            q4.storeF32ToF16(self.kv_v[kv_off + pos * 512 ..][0..512], v_vec);
                        }
                    }
                }

                // Reads each slot's F16/Q8_32 KV cache ONCE across its `[cur, draft]` token pair!
                const shared_pfx = self.computeSharedSlotPrefixLen(P, slot_idxs, pos0s);
                if (P >= 2 and shared_pfx >= 32) {
                    const SharedPairFlashCtx = struct {
                        qs: *const [B][4096]f32,
                        gs: *const [B][4096]f32,
                        kvs: [P]KvSlice,
                        shared_len: usize,
                        mo: []f32,
                        p0s: [P]usize,
                        invs: f32,
                        fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (h0..h1) |h| {
                                flashAttnSharedPrefixBlock(P, 2, h, c.qs[0..B], c.gs[0..B], c.kvs[0], c.shared_len, c.kvs, c.p0s, c.mo, c.invs);
                            }
                        }
                    };
                    const spctx = SharedPairFlashCtx{ .qs = &q_all, .gs = &g_all, .kvs = kv_views, .shared_len = shared_pfx, .mo = self.mo4k_flat, .p0s = pos0s, .invs = inv_s };
                    self.pool.parallelForStep(16, 1, SharedPairFlashCtx.run, @ptrCast(&spctx));
                } else {
                    const MultiPairFlashCtx = struct {
                        qs: *const [B][4096]f32,
                        gs: *const [B][4096]f32,
                        kvs: [P]KvSlice,
                        mo: []f32,
                        p0s: [P]usize,
                        invs: f32,
                        fn run(w0: usize, w1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (w0..w1) |wi| {
                                const p = wi >> 4;
                                const h = wi & 15;
                                flashAttnHeadBlock(2, h, c.qs[p * 2 ..][0..2], c.gs[p * 2 ..][0..2], c.kvs[p], c.mo[p * 2 * 4096 ..], c.p0s[p], c.invs);
                            }
                        }
                    };
                    const mpctx = MultiPairFlashCtx{ .qs = &q_all, .gs = &g_all, .kvs = kv_views, .mo = self.mo4k_flat, .p0s = pos0s, .invs = inv_s };
                    self.pool.parallelForStep(P * 16, 1, MultiPairFlashCtx.run, @ptrCast(&mpctx));
                }
                full_idx += 1;
            } else {
                var betas: [B][32]f32 = undefined;
                var decays: [B][32]f32 = undefined;
                try self.computeLayerQkvBatch(B, lw, &cur, true, self.qkvz_flat, &betas, &decays);

                var chs: [P][]f32 = undefined;
                var snap_chs: [P][]f32 = undefined;
                var sts: [P][]f32 = undefined;
                inline for (0..P) |p| {
                    const sl = &self.conc_slots[slot_idxs[p]];
                    chs[p] = sl.gdn_convs[gdn_idx * 3 * 8192 .. (gdn_idx + 1) * 3 * 8192];
                    snap_chs[p] = self.snap_gdn_convs[p][gdn_idx * 3 * 8192 .. (gdn_idx + 1) * 3 * 8192];
                    sts[p] = sl.gdn_states;
                }

                const ConvPairCtx = struct {
                    qkvz_all: []f32,
                    chs: [P][]f32,
                    snaps: [P][]f32,
                    cw: []const f32,
                    fn run(w0: usize, w1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (w0..w1) |wi| {
                            const p = wi >> 9;
                            const bi = wi & 511;
                            const c_i = bi * 16;
                            const ch = c.chs[p];
                            const sn = c.snaps[p];
                            inline for (0..2) |step| {
                                const lane = p * 2 + step;
                                const qv = c.qkvz_all[lane * 12288 .. (lane + 1) * 12288];
                                var acc_arr: [16]f32 = undefined;
                                inline for (0..16) |k| {
                                    const ch_i = c_i + k;
                                    const h0 = ch[ch_i];
                                    const h1 = ch[8192 + ch_i];
                                    const h2 = ch[2 * 8192 + ch_i];
                                    const x0 = qv[ch_i];
                                    const w = c.cw[ch_i * 4 .. ch_i * 4 + 4];
                                    acc_arr[k] = h0 * w[0] + h1 * w[1] + h2 * w[2] + x0 * w[3];
                                    ch[ch_i] = h1;
                                    ch[8192 + ch_i] = h2;
                                    ch[2 * 8192 + ch_i] = x0;
                                    if (step == 0) {
                                        sn[ch_i] = h1;
                                        sn[8192 + ch_i] = h2;
                                        sn[2 * 8192 + ch_i] = x0;
                                    }
                                }
                                const av16: V16 = acc_arr;
                                qv[c_i..][0..16].* = av16 * q4.fastSigmoidV16(av16);
                            }
                        }
                    }
                };
                const cpctx = ConvPairCtx{ .qkvz_all = self.qkvz_flat, .chs = chs, .snaps = snap_chs, .cw = lw.ssm_conv_w };
                self.pool.parallelForStep(P * (8192 / 16), 16, ConvPairCtx.run, @ptrCast(&cpctx));

                const inv_sq128: f32 = 1.0 / @sqrt(@as(f32, 128.0));
                inline for (0..B) |t| {
                    const qkvz_v = self.qkvz_flat[t * 12288 .. (t + 1) * 12288];
                    for (0..16) |h| {
                        const qh = qkvz_v[h * 128 .. (h + 1) * 128];
                        const kh = qkvz_v[2048 + h * 128 .. 2048 + (h + 1) * 128];
                        l2NormInPlace(qh, self.rms_eps);
                        l2NormInPlace(kh, self.rms_eps);
                        for (qh) |*v| v.* *= inv_sq128;
                    }
                }

                const st_off = gdn_idx * 32 * 128 * 128;
                const g_layer_idx = gdn_idx;
                const GdnPairCtx = struct {
                    qkvz_all: []const f32,
                    sts: [P][]f32,
                    undos: *const [MAX_B - 1][]GdnUndo,
                    snaps: *const [MAX_B - 1][]f32,
                    g_l: usize,
                    st_base: usize,
                    mo_all: []f32,
                    dec_p: *const [B][32]f32,
                    bet_p: *const [B][32]f32,
                    snorm_p: *const [128]f32,
                    eps_p: f32,
                    fn run(w0: usize, w1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (w0..w1) |wi| {
                            const p = wi >> 5;
                            const h = wi & 31;
                            const qkh = h & 15;
                            const h_off = h * 128 * 128;
                            const Sh = c.sts[p][c.st_base + h_off .. c.st_base + h_off + 128 * 128];
                            const u_idx = c.g_l * 32 + h;
                            inline for (0..2) |step| {
                                const lane = p * 2 + step;
                                const qkvz_t = c.qkvz_all[lane * 12288 .. (lane + 1) * 12288];
                                const qh = qkvz_t[qkh * 128 .. (qkh + 1) * 128];
                                const kh = qkvz_t[2048 + qkh * 128 .. 2048 + (qkh + 1) * 128];
                                const vh = qkvz_t[4096 + h * 128 .. 4096 + (h + 1) * 128];
                                const zh = qkvz_t[8192 + h * 128 .. 8192 + (h + 1) * 128];
                                const oh = c.mo_all[lane * 4096 + h * 128 .. lane * 4096 + (h + 1) * 128];
                                const dec_s = c.dec_p[lane][h];
                                const dec_v: V16 = @splat(dec_s);
                                const beta = c.bet_p[lane][h];

                                if (step == 1) {
                                    var ur = &c.undos[p][u_idx];
                                    if (dec_s >= 0.05) {
                                        ur.inv_d = 1.0 / dec_s;
                                        @memcpy(&ur.k, kh);
                                    } else {
                                        ur.inv_d = 0.0;
                                        @memcpy(c.snaps[p][c.st_base + h_off .. c.st_base + h_off + 128 * 128], Sh);
                                    }
                                }

                                for (0..128) |rv| {
                                    const row = Sh[rv * 128 .. (rv + 1) * 128];
                                    var pred_v: V16 = @splat(0.0);
                                    var i: usize = 0;
                                    while (i < 128) : (i += 16) {
                                        const sc_s = @as(V16, row[i..][0..16].*) * dec_v;
                                        row[i..][0..16].* = sc_s;
                                        pred_v = @mulAdd(V16, sc_s, kh[i..][0..16].*, pred_v);
                                    }
                                    const delta_s = beta * (vh[rv] - @reduce(.Add, pred_v));
                                    if (step == 1) c.undos[p][u_idx].delta[rv] = delta_s;
                                    const delta_v: V16 = @splat(delta_s);
                                    var ov_v: V16 = @splat(0.0);
                                    i = 0;
                                    while (i < 128) : (i += 16) {
                                        const upd = @mulAdd(V16, delta_v, kh[i..][0..16].*, row[i..][0..16].*);
                                        row[i..][0..16].* = upd;
                                        ov_v = @mulAdd(V16, upd, qh[i..][0..16].*, ov_v);
                                    }
                                    oh[rv] = @reduce(.Add, ov_v);
                                }
                                q4.rmsNorm(oh, oh, c.snorm_p, c.eps_p);
                                var zi: usize = 0;
                                while (zi < 128) : (zi += 16) {
                                    oh[zi..][0..16].* = @as(V16, oh[zi..][0..16].*) * q4.fastSigmoidV16(zh[zi..][0..16].*);
                                }
                            }
                        }
                    }
                };
                const gpctx = GdnPairCtx{
                    .qkvz_all = self.qkvz_flat, .sts = sts, .undos = &self.gdn_undos,
                    .snaps = &self.snap_gdn_states, .g_l = g_layer_idx, .st_base = st_off,
                    .mo_all = self.mo4k_flat, .dec_p = &decays, .bet_p = &betas,
                    .snorm_p = &lw.ssm_norm, .eps_p = self.rms_eps,
                };
                self.pool.parallelForStep(P * 32, 1, GdnPairCtx.run, @ptrCast(&gpctx));
                gdn_idx += 1;
            }

            try self.computeLayerOutBatch(B, lw, self.mo4k_flat, &bout);
            hcCombineBatch(B, &rhc, &bout, &inj);
            hcMixBatch(B, &self.pool, &rhc, &lw.hc_ffn_norm, &lw.hc_ffn, self.rms_eps, &cur, &inj);

            var top_idx: [MAX_B][TOP_K]u16 = undefined;
            var top_w: [MAX_B][TOP_K]f32 = undefined;
            self.computeLayerRouterBatch(B, lw, &cur, &top_idx, &top_w);

            try self.computeLayerMoeBatch(B, lw, &cur, &top_idx, &top_w, &bout);
            hcCombineBatch(B, &rhc, &bout, &inj);
        }

        var out_h: [MAX_B][HC_DIM]f32 = undefined;
        inline for (0..B) |t| @memcpy(&out_h[t], &rhc[t]);

        hcMixQ8Batch(B, &self.pool, &rhc, &self.out_hc_norm, self.out_hc_down_q8, self.out_hc_up_q8, self.rms_eps, &cur, null);
        var out_preds: [MAX_B]u32 = @splat(0);
        var target_dists: [MAX_B]Dist32 = undefined;
        try self.runLmHeadEx(&cur, B, self.lm_bos.len, &out_preds, &target_dists, &ver_samps, &ver_feds, null);

        // C. Independent Exact Lossless Verification & State Commit/Rollback per Slot!
        const rng = self.prng.random();
        var mtp_h_dummy: [HC_DIM]f32 = undefined;

        inline for (0..P) |p| {
            const sl = &self.conc_slots[slot_idxs[p]];
            const lane0 = p * 2;
            const lane1 = p * 2 + 1;
            const d_tok = d_preds[p];
            const use_stoch = (sl.sampling.temperature > 0.01);
            sl.drafted += 1;

            const accept = if (!use_stoch)
                (out_preds[lane0] == d_tok)
            else blk: {
                const px = target_dists[lane0].probOf(d_tok);
                const qx = d_dists[p].probOf(d_tok);
                break :blk (qx > 0.0 and (px >= qx or rng.float(f32) * qx < px));
            };

            if (!accept) {
                // Roll back slot `p` GDN + Conv + PLE from `pos + 1` back to `pos`!
                const UndoPairCtx = struct {
                    st: []f32,
                    undo_s: []const GdnUndo,
                    snap_s: []const f32,
                    fn run(idx0: usize, idx1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (idx0..idx1) |u_idx| {
                            const off = u_idx * 128 * 128;
                            const Sh = c.st[off .. off + 128 * 128];
                            const ur = &c.undo_s[u_idx];
                            if (ur.inv_d != 0.0) {
                                const inv_v: V16 = @splat(ur.inv_d);
                                for (0..128) |rv| {
                                    const row = Sh[rv * 128 .. (rv + 1) * 128];
                                    const neg_d: V16 = @splat(-ur.delta[rv]);
                                    var i: usize = 0;
                                    while (i < 128) : (i += 16) {
                                        const kv_u: V16 = ur.k[i..][0..16].*;
                                        const sub_v = @mulAdd(V16, neg_d, kv_u, row[i..][0..16].*);
                                        row[i..][0..16].* = sub_v * inv_v;
                                    }
                                }
                            } else {
                                @memcpy(Sh, c.snap_s[off .. off + 128 * 128]);
                            }
                        }
                    }
                };
                const upctx = UndoPairCtx{
                    .st = sl.gdn_states,
                    .undo_s = self.gdn_undos[p],
                    .snap_s = self.snap_gdn_states[p],
                };
                self.pool.parallelFor(30 * 32, UndoPairCtx.run, @ptrCast(&upctx));
                std.mem.swap([]f32, &sl.gdn_convs, &self.snap_gdn_convs[p]);
                PleState.copySnap(&sl.ple_snap, &self.snap_ple[p]);

                const corr_tok = if (!use_stoch)
                    out_preds[lane0]
                else
                    Dist32.sampleResidual(&target_dists[lane0], &d_dists[p], rng);

                try sl.fed_ids.append(self.a, sl.cur_tok);
                self.draft_tail.noteToken(corr_tok);
                @memcpy(&sl.pending_h, &out_h[lane0]);
                sl.pos += 1;

                if (corr_tok == self.tok.eos_id or (self.tok.im_end_id != null and corr_tok == self.tok.im_end_id.?)) {
                    sl.finish_reason = "stop";
                    sl.t_dec_end = nowUs(self.freq);
                    sl.active = false;
                } else {
                    const piece = self.tok.decodeToken(corr_tok);
                    sl.generated += 1;
                    var keep = true;
                    if (sl.on_token) |cb| {
                        if (!cb(sl.cb_ctx.?, corr_tok, piece)) {
                            sl.finish_reason = "stop";
                            keep = false;
                        }
                    }
                    if (!keep or sl.generated >= sl.max_new_tokens or sl.pos + 3 >= sl.slot_max_ctx) {
                        sl.t_dec_end = nowUs(self.freq);
                        sl.active = false;
                    } else {
                        sl.cur_tok = corr_tok;
                    }
                }
            } else {
                sl.accepted += 1;
                if (d_tok == self.tok.eos_id or (self.tok.im_end_id != null and d_tok == self.tok.im_end_id.?)) {
                    try sl.fed_ids.append(self.a, sl.cur_tok);
                    sl.pos += 1;
                    sl.finish_reason = "stop";
                    sl.t_dec_end = nowUs(self.freq);
                    sl.active = false;
                } else {
                    const piece_d = self.tok.decodeToken(d_tok);
                    sl.generated += 1;
                    self.draft_tail.noteToken(d_tok);
                    var keep = true;
                    if (sl.on_token) |cb| {
                        if (!cb(sl.cb_ctx.?, d_tok, piece_d)) {
                            sl.finish_reason = "stop";
                            keep = false;
                        }
                    }
                    if (!keep or sl.generated >= sl.max_new_tokens) {
                        try sl.fed_ids.append(self.a, sl.cur_tok);
                        sl.pos += 1;
                        sl.t_dec_end = nowUs(self.freq);
                        sl.active = false;
                    } else {
                        // Draft accepted AND user wants >= 1 more token -> commit both tokens + emit bonus token!
                        const bonus_tok = out_preds[lane1];
                        const fed_pair = [2]u32{ sl.cur_tok, d_tok };
                        try sl.fed_ids.appendSlice(self.a, &fed_pair);
                        const pos0 = sl.pos;
                        sl.pos += 2;

                        if (bonus_tok == self.tok.eos_id or (self.tok.im_end_id != null and bonus_tok == self.tok.im_end_id.?)) {
                            sl.finish_reason = "stop";
                            sl.t_dec_end = nowUs(self.freq);
                            sl.active = false;
                        } else {
                            const piece_b = self.tok.decodeToken(bonus_tok);
                            sl.generated += 1;
                            self.draft_tail.noteToken(bonus_tok);
                            if (sl.on_token) |cb| {
                                if (!cb(sl.cb_ctx.?, bonus_tok, piece_b)) {
                                    sl.finish_reason = "stop";
                                    keep = false;
                                }
                            }
                            if (!keep or sl.generated >= sl.max_new_tokens or sl.pos + 3 >= sl.slot_max_ctx) {
                                sl.t_dec_end = nowUs(self.freq);
                                sl.active = false;
                            } else {
                                try self.mtp.stepOne(&esrc, &self.pool, d_tok, pos0 + 1, sl.kv_base, &out_h[lane0], &mtp_h_dummy, null, true, self.rope_theta, self.n_rot, self.rms_eps);
                                @memcpy(&sl.pending_h, &out_h[lane1]);
                                sl.cur_tok = bonus_tok;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Step all currently active concurrent slots (`1..4`) in ONE lockstep batched pass!
    pub fn stepActiveConcSlots(self: *Qwen4MtpEngine) !usize {
        errdefer self.resetState();
        var idxs: [MAX_CONC_SLOTS]usize = @splat(0);
        var cnt: usize = 0;
        for (0..MAX_CONC_SLOTS) |si| {
            if (self.conc_slots[si].active) {
                idxs[cnt] = si;
                cnt += 1;
            }
        }
        switch (cnt) {
            0 => return 0,
            1 => try self.stepMultiSlotMtp(1, .{idxs[0]}),
            2 => try self.stepMultiSlotMtp(2, .{ idxs[0], idxs[1] }),
            3 => try self.stepMultiSlotMtp(3, .{ idxs[0], idxs[1], idxs[2] }),
            else => try self.stepMultiSlotMtp(4, .{ idxs[0], idxs[1], idxs[2], idxs[3] }),
        }
        return cnt;
    }

    pub fn slotGenResult(self: *const Qwen4MtpEngine, slot_idx: usize) GenResult {
        const sl = &self.conc_slots[slot_idx];
        const dec_ms = @max(0.0, (sl.t_dec_end - sl.t_dec0) / 1000.0);
        const dec_tps = if (dec_ms > 0.0) @as(f64, @floatFromInt(sl.generated)) * 1000.0 / dec_ms else 0.0;
        const pf_tps = if (sl.ttft_ms > 0.0) @as(f64, @floatFromInt(sl.prompt_tokens)) * 1000.0 / sl.ttft_ms else 0.0;
        return .{
            .prompt_tokens = sl.prompt_tokens,
            .cached_tokens = sl.cached_tokens,
            .completion_tokens = sl.generated,
            .ttft_ms = sl.ttft_ms,
            .decode_ms = dec_ms,
            .decode_tps = dec_tps,
            .pf_tps = pf_tps,
            .accepted = sl.accepted,
            .drafted = sl.drafted,
            .prof = .{},
            .finish_reason = sl.finish_reason,
        };
    }
};

fn cliStdoutCallback(_: *anyopaque, _: u32, piece: []const u8) bool {
    writeStdout(piece);
    return true;
}

pub fn runQwen4Mtp(
    a: std.mem.Allocator,
    ctx: *const hrx.Context,
    freq: i64,
    univ_b4_dir: []const u8,
    gguf_path: [*:0]const u8,
    engram_path: ?[*:0]const u8,
    prompt: []const u8,
    max_new_tokens: usize,
    no_think: bool,
) !void {
    const eng = try Qwen4MtpEngine.init(a, ctx, freq, univ_b4_dir, gguf_path, engram_path, 512);
    defer eng.deinit();

    const prompt_ids = try eng.tok.encodeQwenChat(prompt, no_think);
    defer a.free(prompt_ids);
    printf("Prompt ({d} tokens, no_think={s}): \"{s}\"\n---\n", .{
        prompt_ids.len, if (no_think) "true" else "false", prompt,
    });

    var dummy: u8 = 0;
    const res = try eng.generate(prompt_ids, max_new_tokens, @ptrCast(&dummy), cliStdoutCallback);
    const acc_pct = if (res.drafted > 0) 100.0 * @as(f64, @floatFromInt(res.accepted)) / @as(f64, @floatFromInt(res.drafted)) else 0.0;
    const mean_len = if (res.prof.verify_steps > 0) @as(f64, @floatFromInt(res.completion_tokens)) / @as(f64, @floatFromInt(res.prof.verify_steps)) else 1.0;

    printf("\n---\n[Qwen4-35B-A3B v0.13.4 TriHelix v2.2 (XDNA 2 NPU + {s} + Engram)] load={d:.2}s | prompt={d} tok (TTFT={d:.1} ms, {d:.2} tok/s) | decode={d} tok ({d:.1} ms, {d:.2} tok/s)\n", .{
        if (eng.dflash != null) "DFlash2 B=8" else "B=4 MTP",
        eng.load_s, res.prompt_tokens, res.ttft_ms, res.pf_tps, res.completion_tokens, res.decode_ms, res.decode_tps,
    });
    printf("  Spec stats: steps={d} | accepted={d}/{d} ({d:.1}%) | suffix={d}/{d} | mean_toks/step={d:.2}\n", .{
        res.prof.verify_steps, res.accepted, res.drafted, acc_pct, res.suffix_accepted, res.suffix_drafted, mean_len,
    });
    if (res.prof.verify_steps > 0) {
        const d: f64 = @as(f64, @floatFromInt(res.prof.verify_steps)) * 1000.0;
        printf("  Per-step ms: Draft={d:.1} | Catchup={d:.1} | NPU_QKV={d:.1} | Out={d:.1} | MoE={d:.1} | LM_NPU={d:.1} | HC={d:.1} | GDN+Attn={d:.1} | Router={d:.1} | Engram={d:.2}\n", .{
            res.prof.draft_us / d, res.prof.catchup_us / d, res.prof.npu_qkv_us / d, res.prof.out_cpu_us / d,
            res.prof.moe_us / d, res.prof.lm_us / d, res.prof.hc_us / d, res.prof.gdn_attn_us / d,
            res.prof.router_us / d, res.prof.ple_us / d,
        });
    }
}

test "DraftTailTracker pins control tiles, deduplicates 8-row tiles, and wraps dynamic ring" {
    var dt = DraftTailTracker.init(8, 248320); // cutoff = 98,304 -> min_tile = 12,288, max_tile = 31,040
    try std.testing.expectEqual(@as(u32, 12288), dt.min_tile);
    try std.testing.expectEqual(@as(u32, 31040), dt.max_tile);

    // Tokens below cutoff (e.g. 98,303) or out of bounds are ignored
    dt.pinToken(98303);
    dt.noteToken(12345);
    dt.noteToken(248320);
    try std.testing.expectEqual(@as(usize, 0), dt.n_pinned);
    try std.testing.expectEqual(@as(usize, 0), dt.n_dyn);

    // Pin Qwen4 control tokens sharing an 8-row tile -> deduplicated to 1 tile
    dt.pinToken(248044); // tile 31005
    dt.pinToken(248047); // same tile 31005
    dt.pinToken(248048); // tile 31006
    try std.testing.expectEqual(@as(usize, 2), dt.n_pinned);

    // Dynamic tokens in an already-pinned tile are skipped; rare prompt tokens are deduplicated
    dt.noteToken(248045); // already pinned in tile 31005
    dt.noteToken(150000); // tile 18750
    dt.noteToken(150003); // same tile 18750
    try std.testing.expectEqual(@as(usize, 1), dt.n_dyn);

    // Fill dynamic ring past MAX_DYN_DRAFT_TILES and verify disjointness
    for (0..MAX_DYN_DRAFT_TILES + 10) |i| {
        dt.noteToken(@intCast(100000 + i * 8));
    }
    try std.testing.expectEqual(MAX_DYN_DRAFT_TILES, dt.n_dyn);

    var exported: [MAX_DRAFT_TAIL_TILES]u32 = undefined;
    const n_exp = dt.exportActiveTiles(8, &exported);
    try std.testing.expectEqual(@as(usize, 2 + MAX_DYN_DRAFT_TILES), n_exp);
    for (0..n_exp) |i| {
        try std.testing.expect(exported[i] >= 12288 and exported[i] < 31040);
        for (i + 1..n_exp) |j| {
            try std.testing.expect(exported[i] != exported[j]);
        }
    }
    // Full-vocab verify (`n_chunks = 21`) exports 0 tail tiles so TopK32 never sees duplicates
    try std.testing.expectEqual(@as(usize, 0), dt.exportActiveTiles(21, &exported));
}

const KL_EVAL_PROMPTS = [4][]const u8{
    "Theorem (Euler-Fermat & Chinese Remainder): Let m = p * q where p and q are distinct odd primes, and let gcd(a, m) = 1. By Euler's totient theorem, phi(m) = (p - 1)(q - 1) and a^phi(m) = 1 (mod m). Using the extended Euclidean algorithm to solve p * u + q * v = 1 over Z, the unique residue x modulo m satisfying x = r_1 (mod p) and x = r_2 (mod q) is x = (r_1 * q * v + r_2 * p * u) mod m.",
    "from collections import OrderedDict\nimport time\n\nclass TTLLRUCache:\n    def __init__(self, capacity: int, ttl: float) -> None:\n        self.capacity = capacity\n        self.ttl = ttl\n        self._store: OrderedDict[str, tuple[object, float]] = OrderedDict()\n\n    def get(self, key: str, default: object = None) -> object:\n        item = self._store.get(key)\n        if item is None:\n            return default\n        val, exp = item\n        if time.monotonic() >= exp:\n            del self._store[key]\n            return default\n        self._store.move_to_end(key)\n        return val\n",
    "Architecture note: On unified-memory APUs such as AMD Ryzen AI Max+ 395 (Strix Halo, 256-bit LPDDR5X-8000 at 256 GB/s) and Ryzen AI 9 HX 370, autoregressive MoE decode is memory-bandwidth bound on active parameters (~3B of 35B per token), whereas multi-token speculative verification (B=8 causal DFlash2 blocks) amortizes every weight fetch across 8 positions simultaneously while keeping the GPU at 0% utilization.",
    "In statistical mechanics and information theory, the Kullback-Leibler divergence D_KL(P || Q) = sum_x P(x) log(P(x) / Q(x)) measures the expected excess nats required when coding samples from true distribution P using approximate distribution Q. By Gibbs' inequality D_KL(P || Q) >= 0 with equality if and only if P = Q almost everywhere, and cross-entropy decomposes as H(P, Q) = H(P) + D_KL(P || Q), yielding perplexity PPL(Q) = exp(NLL).",
};

const KlRefHeader = extern struct {
    magic: [8]u8 = "KLREF001".*,
    n_prompts: u32,
    n_preds: u32,
    vocab_size: u32,
    total_toks: u32,
    plens: [4]u32,
};

fn readGgufFullF32(gf: *gguf.GgufFile, name: []const u8, n_rows: usize, K: usize, raw_s: []u8, dst: []f32) !void {
    const ti = gf.findTensor(name) orelse return error.TensorNotFound;
    var done: usize = 0;
    const step: usize = 256;
    while (done < n_rows) {
        const b = @min(step, n_rows - done);
        try gf.readRowsF32(ti, done, b, raw_s, dst[done * K .. (done + b) * K]);
        done += b;
    }
}

fn matvecExactF32All(pool: *q4.ThreadPool, w: []const f32, M: usize, K: usize, xs: []const [HIDDEN]f32, out_flat: []f32, out_stride: usize, row_off: usize) void {
    const Ctx = struct {
        w: []const f32,
        K: usize,
        xs: []const [HIDDEN]f32,
        out: []f32,
        stride: usize,
        roff: usize,
        fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const n = c.xs.len;
            for (r0..r1) |r| {
                const wr = c.w[r * c.K .. (r + 1) * c.K];
                var t: usize = 0;
                while (t + 4 <= n) : (t += 4) {
                    const v4 = q4.dotF32Batch(4, wr, .{ &c.xs[t], &c.xs[t + 1], &c.xs[t + 2], &c.xs[t + 3] });
                    inline for (0..4) |k| c.out[(t + k) * c.stride + c.roff + r] = v4[k];
                }
                while (t < n) : (t += 1) c.out[t * c.stride + c.roff + r] = q4.dotF32(wr, &c.xs[t]);
            }
        }
    };
    const ctx = Ctx{ .w = w, .K = K, .xs = xs, .out = out_flat, .stride = out_stride, .roff = row_off };
    pool.parallelForStep(M, 8, Ctx.run, @ptrCast(&ctx));
}

fn hcMixExactF32All(
    n: usize,
    pool: *q4.ThreadPool,
    rhc: []const [HC_DIM]f32,
    w_norm: *const [HC_DIM]f32,
    w_dn: []const f32,
    w_up: []const f32,
    eps: f32,
    xn_buf: [][HC_DIM]f32,
    mixed_out: [][HIDDEN]f32,
    inject_out: ?[][HC]f32,
) void {
    const n_dn: usize = if (inject_out != null) HC_LR + HC else HC_LR;
    for (0..n) |t| {
        for (0..HC) |ch| {
            q4.rmsNorm(xn_buf[t][ch * HIDDEN .. (ch + 1) * HIDDEN], rhc[t][ch * HIDDEN .. (ch + 1) * HIDDEN], w_norm[ch * HIDDEN .. (ch + 1) * HIDDEN], eps);
        }
    }
    const Ctx = struct {
        xn: []const [HC_DIM]f32,
        w_dn: []const f32,
        w_up: []const f32,
        n_dn: usize,
        out: [][HIDDEN]f32,
        inj: ?[][HC]f32,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const qtr: V16 = @splat(0.25);
            for (t0..t1) |t| {
                var lo: [HC_LR]f32 = undefined;
                for (0..HC_LR) |r| lo[r] = silu(q4.dotF32(c.w_dn[r * HC_DIM .. (r + 1) * HC_DIM], &c.xn[t]) * 0.25);
                if (c.inj) |io| {
                    for (0..HC) |ch| io[t][ch] = q4.dotF32(c.w_dn[(HC_LR + ch) * HC_DIM .. (HC_LR + ch + 1) * HC_DIM], &c.xn[t]);
                }
                var gate: [HC_DIM]f32 = undefined;
                for (0..HC_DIM) |r| gate[r] = q4.dotF32(c.w_up[r * HC_LR .. (r + 1) * HC_LR], &lo);
                var i: usize = 0;
                while (i < HIDDEN) : (i += 16) {
                    var acc: V16 = @splat(0.0);
                    inline for (0..HC) |ch| {
                        const idx = ch * HIDDEN + i;
                        acc = @mulAdd(V16, @as(V16, c.xn[t][idx..][0..16].*), q4.fastSigmoidV16(gate[idx..][0..16].*), acc);
                    }
                    c.out[t][i..][0..16].* = acc * qtr;
                }
            }
        }
    };
    const ctx = Ctx{ .xn = xn_buf[0..n], .w_dn = w_dn, .w_up = w_up, .n_dn = n_dn, .out = mixed_out, .inj = inject_out };
    pool.parallelForStep(n, 1, Ctx.run, @ptrCast(&ctx));
}

fn evalKlSaveGgufRef(
    a: std.mem.Allocator,
    freq: i64,
    gguf_path: [*:0]const u8,
    engram_path: ?[*:0]const u8,
    ref_path: [*:0]const u8,
) !void {
    const t0_all = nowUs(freq);
    var gf = try gguf.GgufFile.openWithMeta(a, gguf_path);
    defer gf.close();
    var tok = try tok_mod.Tokenizer.loadFromGguf(a, &gf);
    defer tok.deinit();

    const rms_eps = gf.getF32("qwen4exp.attention.layer_norm_rms_epsilon") orelse 1e-6;
    const rope_theta = gf.getF32("qwen4exp.rope.freq_base") orelse 10_000_000.0;
    const n_rot: usize = gf.getU32("qwen4exp.rope.dimension_count") orelse 64;
    const vocab_size = tok.vocab_size;

    var plens: [4]u32 = @splat(0);
    var p_offs: [4]usize = @splat(0);
    var all_ids_list: std.ArrayList(u32) = .empty;
    defer all_ids_list.deinit(a);
    var n_preds: usize = 0;
    for (0..4) |p| {
        p_offs[p] = all_ids_list.items.len;
        try tok.encodeText(KL_EVAL_PROMPTS[p], &all_ids_list);
        const plen = all_ids_list.items.len - p_offs[p];
        if (plen < 16 or plen > PF_MAX) return error.InvalidEvalPromptLen;
        plens[p] = @intCast(plen);
        n_preds += plen - 1;
    }
    const total_toks = all_ids_list.items.len;
    printf("[eval-kl] Saving EXACT FP32 dequantized GGUF reference ({d} prompts, {d} tokens, {d} target preds x {d} vocab)...\n", .{
        @as(usize, 4), total_toks, n_preds, vocab_size,
    });

    var pool = q4.ThreadPool{};
    pool.init(readEnvUsize("ZIG_XDNA_THREADS", 16));
    defer pool.deinit();

    const raw_s = try a.alloc(u8, 16 * 1024 * 1024);
    defer a.free(raw_s);
    const rhc = try a.alloc([HC_DIM]f32, total_toks);
    defer a.free(rhc);
    const xn_buf = try a.alloc([HC_DIM]f32, total_toks);
    defer a.free(xn_buf);
    const cur = try a.alloc([HIDDEN]f32, total_toks);
    defer a.free(cur);
    const inj = try a.alloc([HC]f32, total_toks);
    defer a.free(inj);
    const bout = try a.alloc([HIDDEN]f32, total_toks);
    defer a.free(bout);
    const qkv_all = try a.alloc(f32, total_toks * 12288);
    defer a.free(qkv_all);
    const mo4k_all = try a.alloc([4096]f32, total_toks);
    defer a.free(mo4k_all);

    // Reusable dense F32 weight buffers (max 12288 x 2048 = 96 MB)
    const w_dense = try a.alloc(f32, 12288 * HIDDEN);
    defer a.free(w_dense);
    const w_hc_dn = try a.alloc(f32, (HC_LR + HC) * HC_DIM);
    defer a.free(w_hc_dn);
    const w_hc_up = try a.alloc(f32, HC_DIM * HC_LR);
    defer a.free(w_hc_up);
    const exp_raw_g = try a.alloc(u8, 540 * 1024 * 1024);
    defer a.free(exp_raw_g);
    const exp_raw_u = try a.alloc(u8, 540 * 1024 * 1024);
    defer a.free(exp_raw_u);
    const exp_raw_d = try a.alloc(u8, 540 * 1024 * 1024);
    defer a.free(exp_raw_d);
    const n_exp_blks: usize = 16;
    const blk_exp_f32 = try a.alloc(f32, n_exp_blks * 3 * EXP_FF * HIDDEN);
    defer a.free(blk_exp_f32);
    const exp_dn_pairs = try a.alloc([HIDDEN]f32, total_toks * TOP_K);
    defer a.free(exp_dn_pairs);
    const top_idx = try a.alloc([TOP_K]u16, total_toks);
    defer a.free(top_idx);
    const top_w = try a.alloc([TOP_K]f32, total_toks);
    defer a.free(top_w);

    const emb_ti = gf.findTensor("token_embd.weight") orelse return error.TensorNotFound;
    for (0..total_toks) |t| {
        var emb: [HIDDEN]f32 = undefined;
        try gf.readRowsF32(emb_ti, all_ids_list.items[t], 1, raw_s, &emb);
        for (0..HC) |c| @memcpy(rhc[t][c * HIDDEN .. (c + 1) * HIDDEN], &emb);
    }

    var nb: [128]u8 = undefined;
    const gdn_st = try a.alloc(f32, 32 * 128 * 128);
    defer a.free(gdn_st);
    const ssm_conv_w = try a.alloc(f32, 8192 * 4);
    defer a.free(ssm_conv_w);

    for (0..N_LAYERS) |l| {
        // Exact FP32 PLE / Engram at layer 1 (resetting 3-gram & conv_hist per prompt!)
        if (l == 1 and gf.getKv("qwen4exp.ple.layer_multipliers") != null and engram_path != null) {
            var egf = try gguf.GgufFile.open(a, engram_path.?);
            defer egf.close();
            const eti = egf.findTensor("per_layer_token_embd.weight") orelse return error.TensorNotFound;
            const erb = try eti.ggml_type.rowBytes(128);
            const ple_eos: u32 = gf.getU32("qwen4exp.ple.eos_token_id") orelse 248044;
            var mults: [3]u64 = @splat(0);
            var offs: [16]u64 = @splat(0);
            var vocs: [16]u64 = @splat(1);
            if (gf.getKv("qwen4exp.ple.layer_multipliers")) |kv| switch (kv) {
                .u64_arr => |arr| for (0..@min(3, arr.len)) |i| { mults[i] = arr[i]; },
                else => {},
            };
            if (gf.getKv("qwen4exp.ple.head_offsets")) |kv| switch (kv) {
                .u64_arr => |arr| for (0..@min(16, arr.len)) |i| { offs[i] = arr[i]; },
                else => {},
            };
            if (gf.getKv("qwen4exp.ple.head_vocab_sizes")) |kv| switch (kv) {
                .u64_arr => |arr| for (0..@min(16, arr.len)) |i| { vocs[i] = arr[i]; },
                else => {},
            };
            var norm_k: [HC_DIM]f32 = undefined;
            var norm_q: [HC_DIM]f32 = undefined;
            var norm_c: [HC_DIM]f32 = undefined;
            var conv_w: [HC_DIM * 4]f32 = undefined;
            try gf.readRowsF32(gf.findTensor("blk.1.ple_norm_key.weight").?, 0, 1, raw_s, &norm_k);
            try gf.readRowsF32(gf.findTensor("blk.1.ple_norm_query.weight").?, 0, 1, raw_s, &norm_q);
            try gf.readRowsF32(gf.findTensor("blk.1.ple_norm_conv.weight").?, 0, 1, raw_s, &norm_c);
            try readGgufFullF32(&gf, "blk.1.ple_conv1d.weight", HC_DIM, 4, raw_s, &conv_w);

            var raw_row: [160]u8 = undefined;
            for (0..4) |p| {
                const p0 = p_offs[p];
                const plen: usize = plens[p];
                var prev: u32 = 0;
                var prev2: u32 = 0;
                var hp = false;
                var hp2 = false;
                for (0..plen) |ti_l| {
                    const gt = p0 + ti_l;
                    const tid = all_ids_list.items[gt];
                    const t0_u: u64 = tid;
                    const t1_u: u64 = if (hp) prev else ple_eos;
                    const t2_u: u64 = if (hp2) prev2 else ple_eos;
                    prev2 = prev;
                    hp2 = hp;
                    prev = tid;
                    hp = true;
                    for (0..16) |h| {
                        var hsh: u64 = t0_u *% mults[0] ^ t1_u *% mults[1];
                        if (h >= 8) hsh ^= t2_u *% mults[2];
                        const idx: usize = @intCast(offs[h] + (hsh % vocs[h]));
                        try egf.reader.seekTo(eti.data_offset + @as(u64, idx) * @as(u64, erb));
                        try egf.reader.readExact(raw_row[0..erb]);
                        try gguf.dequantizeRow(eti.ggml_type, raw_row[0..erb], cur[gt][h * 128 .. (h + 1) * 128]);
                    }
                }
            }
            try readGgufFullF32(&gf, "blk.1.ple_key.weight", HC_DIM, HIDDEN, raw_s, w_dense[0 .. HC_DIM * HIDDEN]);
            matvecExactF32All(&pool, w_dense[0 .. HC_DIM * HIDDEN], HC_DIM, HIDDEN, cur, @as([*]f32, @ptrCast(xn_buf.ptr))[0 .. total_toks * HC_DIM], HC_DIM, 0);
            try readGgufFullF32(&gf, "blk.1.ple_value.weight", HIDDEN, HIDDEN, raw_s, w_dense[0 .. HIDDEN * HIDDEN]);
            matvecExactF32All(&pool, w_dense[0 .. HIDDEN * HIDDEN], HIDDEN, HIDDEN, cur, @as([*]f32, @ptrCast(bout.ptr))[0 .. total_toks * HIDDEN], HIDDEN, 0);

            const chist_ple = try a.alloc(f32, 9 * HC_DIM);
            defer a.free(chist_ple);
            const inv_sq: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HIDDEN)));
            for (0..4) |p| {
                @memset(chist_ple, 0.0);
                const p0 = p_offs[p];
                const plen: usize = plens[p];
                for (0..plen) |ti_l| {
                    const gt = p0 + ti_l;
                    var gated: [HC_DIM]f32 = undefined;
                    var normed: [HC_DIM]f32 = undefined;
                    for (0..HC) |c| {
                        var kn: [HIDDEN]f32 = undefined;
                        var qn: [HIDDEN]f32 = undefined;
                        q4.rmsNorm(&kn, xn_buf[gt][c * HIDDEN .. (c + 1) * HIDDEN], norm_k[c * HIDDEN .. (c + 1) * HIDDEN], rms_eps);
                        q4.rmsNorm(&qn, rhc[gt][c * HIDDEN .. (c + 1) * HIDDEN], norm_q[c * HIDDEN .. (c + 1) * HIDDEN], rms_eps);
                        const g = q4.dotF32(&qn, &kn) * inv_sq;
                        const sgn: f32 = if (g > 0.0) 1.0 else if (g < 0.0) -1.0 else 0.0;
                        const gv = sigmoid(sgn * @sqrt(@abs(g) + 1e-6));
                        for (0..HIDDEN) |i| gated[c * HIDDEN + i] = gv * bout[gt][i];
                        q4.rmsNorm(normed[c * HIDDEN .. (c + 1) * HIDDEN], gated[c * HIDDEN .. (c + 1) * HIDDEN], norm_c[c * HIDDEN .. (c + 1) * HIDDEN], rms_eps);
                    }
                    for (0..HC_DIM) |ci| {
                        const acc = chist_ple[0 * HC_DIM + ci] * conv_w[ci * 4 + 0] +
                            chist_ple[3 * HC_DIM + ci] * conv_w[ci * 4 + 1] +
                            chist_ple[6 * HC_DIM + ci] * conv_w[ci * 4 + 2] +
                            normed[ci] * conv_w[ci * 4 + 3];
                        for (0..8) |hi| chist_ple[hi * HC_DIM + ci] = chist_ple[(hi + 1) * HC_DIM + ci];
                        chist_ple[8 * HC_DIM + ci] = normed[ci];
                        rhc[gt][ci] += gated[ci] + silu(acc);
                    }
                }
            }
        }

        const is_full = ((l + 1) % 4 == 0);
        var hc_norm: [HC_DIM]f32 = undefined;
        try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_norm.weight", .{l}) catch unreachable).?, 0, 1, raw_s, &hc_norm);
        try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_down_inject.weight", .{l}) catch unreachable, HC_LR + HC, HC_DIM, raw_s, w_hc_dn);
        try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_up.weight", .{l}) catch unreachable, HC_DIM, HC_LR, raw_s, w_hc_up);
        hcMixExactF32All(total_toks, &pool, rhc, &hc_norm, w_hc_dn, w_hc_up, rms_eps, xn_buf, cur, inj);

        if (is_full) {
            try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.attn_q.weight", .{l}) catch unreachable, 8192, HIDDEN, raw_s, w_dense[0 .. 8192 * HIDDEN]);
            matvecExactF32All(&pool, w_dense[0 .. 8192 * HIDDEN], 8192, HIDDEN, cur, qkv_all, 9216, 0);
            try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.attn_k.weight", .{l}) catch unreachable, 512, HIDDEN, raw_s, w_dense[0 .. 512 * HIDDEN]);
            matvecExactF32All(&pool, w_dense[0 .. 512 * HIDDEN], 512, HIDDEN, cur, qkv_all, 9216, 8192);
            try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.attn_v.weight", .{l}) catch unreachable, 512, HIDDEN, raw_s, w_dense[0 .. 512 * HIDDEN]);
            matvecExactF32All(&pool, w_dense[0 .. 512 * HIDDEN], 512, HIDDEN, cur, qkv_all, 9216, 8704);

            var q_norm: [256]f32 = undefined;
            var k_norm: [256]f32 = undefined;
            try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_q_norm.weight", .{l}) catch unreachable).?, 0, 1, raw_s, &q_norm);
            try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_k_norm.weight", .{l}) catch unreachable).?, 0, 1, raw_s, &k_norm);
            const inv_s: f32 = 1.0 / @sqrt(@as(f32, 256.0));
            for (0..4) |p| {
                const p0 = p_offs[p];
                const plen: usize = plens[p];
                for (0..plen) |pos| {
                    const fq = qkv_all[(p0 + pos) * 9216 .. (p0 + pos + 1) * 9216];
                    for (0..16) |h| q4.rmsNorm(fq[h * 512 .. h * 512 + 256], fq[h * 512 .. h * 512 + 256], &q_norm, rms_eps);
                    for (0..2) |h| q4.rmsNorm(fq[8192 + h * 256 .. 8192 + (h + 1) * 256], fq[8192 + h * 256 .. 8192 + (h + 1) * 256], &k_norm, rms_eps);
                    // Apply RoPE to each Q head (stride 512 in fq!) and K (contiguous 2x256)
                    for (0..16) |h| applyPartialRope(fq[h * 512 .. h * 512 + 256], 1, 256, n_rot, pos, rope_theta);
                    applyPartialRope(fq[8192..8704], 2, 256, n_rot, pos, rope_theta);
                }
                for (0..plen) |pos| {
                    const fq_q = qkv_all[(p0 + pos) * 9216 .. (p0 + pos + 1) * 9216];
                    for (0..16) |h| {
                        const kvh = h >> 3;
                        const qh = fq_q[h * 512 .. h * 512 + 256];
                        const gh = fq_q[h * 512 + 256 .. (h + 1) * 512];
                        var scores_l: [PF_MAX]f32 = undefined;
                        var m_v: f32 = -std.math.inf(f32);
                        for (0..pos + 1) | j | {
                            const kh = qkv_all[(p0 + j) * 9216 + 8192 + kvh * 256 ..][0..256];
                            const s = q4.dotF32(qh, kh) * inv_s;
                            scores_l[j] = s;
                            if (s > m_v) m_v = s;
                        }
                        var l_sum: f32 = 0.0;
                        for (0..pos + 1) |j| {
                            scores_l[j] = @exp(scores_l[j] - m_v);
                            l_sum += scores_l[j];
                        }
                        const inv_l = 1.0 / l_sum;
                        const oh = mo4k_all[p0 + pos][h * 256 .. (h + 1) * 256];
                        @memset(oh, 0.0);
                        for (0..pos + 1) |j| {
                            const vh = qkv_all[(p0 + j) * 9216 + 8704 + kvh * 256 ..][0..256];
                            const pw: V16 = @splat(scores_l[j] * inv_l);
                            var i: usize = 0;
                            while (i < 256) : (i += 16) oh[i..][0..16].* = @mulAdd(V16, pw, vh[i..][0..16].*, @as(V16, oh[i..][0..16].*));
                        }
                        for (0..256) |i| oh[i] *= sigmoid(gh[i]);
                    }
                }
            }
            try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.attn_output.weight", .{l}) catch unreachable, HIDDEN, 4096, raw_s, w_dense[0 .. HIDDEN * 4096]);
        } else {
            try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.attn_qkv_gate.weight", .{l}) catch unreachable, 12288, HIDDEN, raw_s, w_dense[0 .. 12288 * HIDDEN]);
            matvecExactF32All(&pool, w_dense[0 .. 12288 * HIDDEN], 12288, HIDDEN, cur, qkv_all, 12288, 0);

            const w_ba = try a.alloc(f32, 64 * HIDDEN);
            defer a.free(w_ba);
            var ssm_dt: [32]f32 = undefined;
            var ssm_a: [32]f32 = undefined;
            var ssm_norm: [128]f32 = undefined;
            try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.ssm_beta_alpha.weight", .{l}) catch unreachable, 64, HIDDEN, raw_s, w_ba);
            try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.ssm_conv1d.weight", .{l}) catch unreachable, 8192, 4, raw_s, ssm_conv_w);
            try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ssm_dt.bias", .{l}) catch unreachable).?, 0, 1, raw_s, &ssm_dt);
            try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ssm_a", .{l}) catch unreachable).?, 0, 1, raw_s, &ssm_a);
            try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ssm_norm.weight", .{l}) catch unreachable).?, 0, 1, raw_s, &ssm_norm);

            const ch_gdn = try a.alloc(f32, 3 * 8192);
            defer a.free(ch_gdn);
            const inv_sq128: f32 = 1.0 / @sqrt(@as(f32, 128.0));
            for (0..4) |p| {
                @memset(ch_gdn, 0.0);
                @memset(gdn_st, 0.0);
                const p0 = p_offs[p];
                const plen: usize = plens[p];
                for (0..plen) |ti_l| {
                    const gt = p0 + ti_l;
                    const qv = qkv_all[gt * 12288 .. (gt + 1) * 12288];
                    for (0..8192) |ci| {
                        const x0 = qv[ci];
                        const acc = ch_gdn[ci] * ssm_conv_w[ci * 4 + 0] + ch_gdn[8192 + ci] * ssm_conv_w[ci * 4 + 1] + ch_gdn[2 * 8192 + ci] * ssm_conv_w[ci * 4 + 2] + x0 * ssm_conv_w[ci * 4 + 3];
                        ch_gdn[ci] = ch_gdn[8192 + ci];
                        ch_gdn[8192 + ci] = ch_gdn[2 * 8192 + ci];
                        ch_gdn[2 * 8192 + ci] = x0;
                        qv[ci] = silu(acc);
                    }
                    for (0..32) |h| {
                        const beta = sigmoid(q4.dotF32(w_ba[h * HIDDEN .. (h + 1) * HIDDEN], &cur[gt]));
                        const dec_s = @exp(ssm_a[h] * softplus(q4.dotF32(w_ba[(32 + h) * HIDDEN .. (33 + h) * HIDDEN], &cur[gt]) + ssm_dt[h]));
                        const dec_v: V16 = @splat(dec_s);
                        const qkh = h & 15;
                        var qh: [128]f32 = undefined;
                        var kh: [128]f32 = undefined;
                        @memcpy(&qh, qv[qkh * 128 .. (qkh + 1) * 128]);
                        @memcpy(&kh, qv[2048 + qkh * 128 .. 2048 + (qkh + 1) * 128]);
                        l2NormInPlace(&qh, rms_eps);
                        l2NormInPlace(&kh, rms_eps);
                        for (&qh) |*qe| qe.* *= inv_sq128;
                        const vh = qv[4096 + h * 128 .. 4096 + (h + 1) * 128];
                        const zh = qv[8192 + h * 128 .. 8192 + (h + 1) * 128];
                        const Sh = gdn_st[h * 128 * 128 .. (h + 1) * 128 * 128];
                        const oh = mo4k_all[gt][h * 128 .. (h + 1) * 128];
                        for (0..128) |rv| {
                            const row = Sh[rv * 128 .. (rv + 1) * 128];
                            var pred_v: V16 = @splat(0.0);
                            var i: usize = 0;
                            while (i < 128) : (i += 16) {
                                const sc_s = @as(V16, row[i..][0..16].*) * dec_v;
                                row[i..][0..16].* = sc_s;
                                pred_v = @mulAdd(V16, sc_s, kh[i..][0..16].*, pred_v);
                            }
                            const delta_v: V16 = @splat(beta * (vh[rv] - @reduce(.Add, pred_v)));
                            var ov_v: V16 = @splat(0.0);
                            i = 0;
                            while (i < 128) : (i += 16) {
                                const upd = @mulAdd(V16, delta_v, kh[i..][0..16].*, row[i..][0..16].*);
                                row[i..][0..16].* = upd;
                                ov_v = @mulAdd(V16, upd, qh[i..][0..16].*, ov_v);
                            }
                            oh[rv] = @reduce(.Add, ov_v);
                        }
                        q4.rmsNorm(oh, oh, &ssm_norm, rms_eps);
                        for (0..128) |zi| oh[zi] *= sigmoid(zh[zi]);
                    }
                }
            }
            try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.ssm_out.weight", .{l}) catch unreachable, HIDDEN, 4096, raw_s, w_dense[0 .. HIDDEN * 4096]);
        }

        // Exact FP32 Out projection (2048 x 4096)
        {
            const OutF32Ctx = struct {
                w: []const f32,
                mo: []const [4096]f32,
                bout: [][HIDDEN]f32,
                fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (r0..r1) |r| {
                        const wr = c.w[r * 4096 .. (r + 1) * 4096];
                        for (0..c.mo.len) |t| c.bout[t][r] = q4.dotF32(wr, &c.mo[t]);
                    }
                }
            };
            const octx = OutF32Ctx{ .w = w_dense[0 .. HIDDEN * 4096], .mo = mo4k_all, .bout = bout };
            pool.parallelForStep(HIDDEN, 8, OutF32Ctx.run, @ptrCast(&octx));
        }
        hcCombinePrefillN(total_toks, &pool, rhc, bout, inj);

        try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_norm.weight", .{l}) catch unreachable).?, 0, 1, raw_s, &hc_norm);
        try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_down_inject.weight", .{l}) catch unreachable, HC_LR + HC, HC_DIM, raw_s, w_hc_dn);
        try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_up.weight", .{l}) catch unreachable, HC_DIM, HC_LR, raw_s, w_hc_up);
        hcMixExactF32All(total_toks, &pool, rhc, &hc_norm, w_hc_dn, w_hc_up, rms_eps, xn_buf, cur, inj);

        // Exact FP32 Router + Shared Expert + Routed Experts
        try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp.weight", .{l}) catch unreachable, N_EXP, HIDDEN, raw_s, w_dense[0 .. N_EXP * HIDDEN]);
        for (0..total_toks) |t| {
            var rl: [N_EXP]f32 = undefined;
            for (0..N_EXP) |e| rl[e] = q4.dotF32(w_dense[e * HIDDEN .. (e + 1) * HIDDEN], &cur[t]);
            selectTopK(&rl, &top_idx[t], &top_w[t]);
        }

        var sh_ginp: [HIDDEN]f32 = undefined;
        try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}) catch unreachable).?, 0, 1, raw_s, &sh_ginp);
        try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_shexp.weight", .{l}) catch unreachable, EXP_FF, HIDDEN, raw_s, w_dense[0 .. EXP_FF * HIDDEN]);
        try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.ffn_up_shexp.weight", .{l}) catch unreachable, EXP_FF, HIDDEN, raw_s, w_dense[EXP_FF * HIDDEN .. 2 * EXP_FF * HIDDEN]);
        try readGgufFullF32(&gf, std.fmt.bufPrint(&nb, "blk.{d}.ffn_down_shexp.weight", .{l}) catch unreachable, HIDDEN, EXP_FF, raw_s, w_dense[2 * EXP_FF * HIDDEN .. 3 * EXP_FF * HIDDEN]);
        for (0..total_toks) |t| {
            const sg = sigmoid(q4.dotF32(&sh_ginp, &cur[t]));
            var sg_v: [EXP_FF]f32 = undefined;
            var su_v: [EXP_FF]f32 = undefined;
            var sm_v: [EXP_FF]f32 = undefined;
            for (0..EXP_FF) |r| {
                sg_v[r] = q4.dotF32(w_dense[r * HIDDEN .. (r + 1) * HIDDEN], &cur[t]);
                su_v[r] = q4.dotF32(w_dense[(EXP_FF + r) * HIDDEN .. (EXP_FF + r + 1) * HIDDEN], &cur[t]);
            }
            q4.swiglu(&sm_v, &sg_v, &su_v);
            const dn_base = 2 * EXP_FF * HIDDEN;
            for (0..HIDDEN) |r| bout[t][r] = sg * q4.dotF32(w_dense[dn_base + r * EXP_FF .. dn_base + (r + 1) * EXP_FF], &sm_v);
        }

        const tg = gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_exps.weight", .{l}) catch unreachable).?;
        const tu = gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_up_exps.weight", .{l}) catch unreachable).?;
        const td = gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_down_exps.weight", .{l}) catch unreachable).?;
        const rb_g = try tg.ggml_type.rowBytes(HIDDEN);
        const rb_u = try tu.ggml_type.rowBytes(HIDDEN);
        const rb_d = try td.ggml_type.rowBytes(EXP_FF);
        try gf.reader.seekTo(tg.data_offset);
        try gf.reader.readExact(exp_raw_g[0 .. rb_g * EXP_FF * N_EXP]);
        try gf.reader.seekTo(tu.data_offset);
        try gf.reader.readExact(exp_raw_u[0 .. rb_u * EXP_FF * N_EXP]);
        try gf.reader.seekTo(td.data_offset);
        try gf.reader.readExact(exp_raw_d[0 .. rb_d * HIDDEN * N_EXP]);

        var act_eids: [N_EXP]u16 = undefined;
        var seen_e: [N_EXP]bool = @splat(false);
        var n_act: usize = 0;
        for (0..total_toks) |t| for (0..TOP_K) |k| {
            const eid = top_idx[t][k];
            if (!seen_e[eid]) {
                seen_e[eid] = true;
                act_eids[n_act] = eid;
                n_act += 1;
            }
        };

        const ExpExactCtx = struct {
            eids: []const u16,
            gt_g: gguf.GgmlType,
            gt_u: gguf.GgmlType,
            gt_d: gguf.GgmlType,
            rb_g: usize,
            rb_u: usize,
            rb_d: usize,
            rg: []const u8,
            ru: []const u8,
            rd: []const u8,
            cur: []const [HIDDEN]f32,
            tidx: []const [TOP_K]u16,
            scratch: []f32,
            out_pairs: [][HIDDEN]f32,
            n_blks: usize,
            fn run(b0: usize, b1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                const per_blk = (c.eids.len + c.n_blks - 1) / c.n_blks;
                for (b0..b1) |bi| {
                    const idx0 = bi * per_blk;
                    if (idx0 >= c.eids.len) continue;
                    const idx1 = @min(idx0 + per_blk, c.eids.len);
                    const s_base = bi * 3 * EXP_FF * HIDDEN;
                    const wg = c.scratch[s_base .. s_base + EXP_FF * HIDDEN];
                    const wu = c.scratch[s_base + EXP_FF * HIDDEN .. s_base + 2 * EXP_FF * HIDDEN];
                    const wd = c.scratch[s_base + 2 * EXP_FF * HIDDEN .. s_base + 3 * EXP_FF * HIDDEN];
                    for (idx0..idx1) |ui| {
                        const eid: usize = c.eids[ui];
                        const g_off = eid * EXP_FF * c.rb_g;
                        const u_off = eid * EXP_FF * c.rb_u;
                        const d_off = eid * HIDDEN * c.rb_d;
                        for (0..EXP_FF) |r| {
                            gguf.dequantizeRow(c.gt_g, c.rg[g_off + r * c.rb_g ..][0..c.rb_g], wg[r * HIDDEN .. (r + 1) * HIDDEN]) catch unreachable;
                            gguf.dequantizeRow(c.gt_u, c.ru[u_off + r * c.rb_u ..][0..c.rb_u], wu[r * HIDDEN .. (r + 1) * HIDDEN]) catch unreachable;
                        }
                        for (0..HIDDEN) |r| {
                            gguf.dequantizeRow(c.gt_d, c.rd[d_off + r * c.rb_d ..][0..c.rb_d], wd[r * EXP_FF .. (r + 1) * EXP_FF]) catch unreachable;
                        }
                        for (0..c.cur.len) |t| for (0..TOP_K) |k| {
                            if (c.tidx[t][k] == eid) {
                                var gv: [EXP_FF]f32 = undefined;
                                var uv: [EXP_FF]f32 = undefined;
                                var mv: [EXP_FF]f32 = undefined;
                                for (0..EXP_FF) |r| {
                                    gv[r] = q4.dotF32(wg[r * HIDDEN .. (r + 1) * HIDDEN], &c.cur[t]);
                                    uv[r] = q4.dotF32(wu[r * HIDDEN .. (r + 1) * HIDDEN], &c.cur[t]);
                                }
                                q4.swiglu(&mv, &gv, &uv);
                                const dst = &c.out_pairs[t * TOP_K + k];
                                for (0..HIDDEN) |r| dst[r] = q4.dotF32(wd[r * EXP_FF .. (r + 1) * EXP_FF], &mv);
                            }
                        };
                    }
                }
            }
        };
        const ectx = ExpExactCtx{
            .eids = act_eids[0..n_act], .gt_g = tg.ggml_type, .gt_u = tu.ggml_type, .gt_d = td.ggml_type,
            .rb_g = rb_g, .rb_u = rb_u, .rb_d = rb_d, .rg = exp_raw_g, .ru = exp_raw_u, .rd = exp_raw_d,
            .cur = cur, .tidx = top_idx, .scratch = blk_exp_f32, .out_pairs = exp_dn_pairs, .n_blks = n_exp_blks,
        };
        pool.parallelForStep(n_exp_blks, 1, ExpExactCtx.run, @ptrCast(&ectx));

        for (0..total_toks) |t| {
            for (0..TOP_K) |k| {
                const wv: V16 = @splat(top_w[t][k]);
                const src = &exp_dn_pairs[t * TOP_K + k];
                var i: usize = 0;
                while (i < HIDDEN) : (i += 16) bout[t][i..][0..16].* = @mulAdd(V16, wv, src[i..][0..16].*, @as(V16, bout[t][i..][0..16].*));
            }
        }
        hcCombinePrefillN(total_toks, &pool, rhc, bout, inj);
        if ((l + 1) % 10 == 0) printf("  [eval-kl ref] streamed {d}/40 exact FP32 layers ({d:.1} s)...\n", .{ l + 1, (nowUs(freq) - t0_all) / 1e6 });
    }

    // Final Output HC + Exact FP32 248K `output.weight`
    const pred_rhc = try a.alloc([HC_DIM]f32, n_preds);
    defer a.free(pred_rhc);
    const pred_h = try a.alloc([HIDDEN]f32, n_preds);
    defer a.free(pred_h);
    const target_ids = try a.alloc(u32, n_preds);
    defer a.free(target_ids);
    {
        var pi: usize = 0;
        for (0..4) |p| {
            const p0 = p_offs[p];
            const plen: usize = plens[p];
            for (0..plen - 1) |ti_l| {
                pred_rhc[pi] = rhc[p0 + ti_l];
                target_ids[pi] = all_ids_list.items[p0 + ti_l + 1];
                pi += 1;
            }
        }
    }
    var out_hc_norm: [HC_DIM]f32 = undefined;
    try gf.readRowsF32(gf.findTensor("output_hc_norm.weight").?, 0, 1, raw_s, &out_hc_norm);
    try readGgufFullF32(&gf, "output_hc_down.weight", HC_LR, HC_DIM, raw_s, w_hc_dn[0 .. HC_LR * HC_DIM]);
    try readGgufFullF32(&gf, "output_hc_up.weight", HC_DIM, HC_LR, raw_s, w_hc_up);
    hcMixExactF32All(n_preds, &pool, pred_rhc, &out_hc_norm, w_hc_dn[0 .. HC_LR * HC_DIM], w_hc_up, rms_eps, xn_buf[0..n_preds], pred_h, null);

    const ref_logits = try a.alloc(f32, n_preds * vocab_size);
    defer a.free(ref_logits);
    const lm_ti = gf.findTensor("output.weight") orelse return error.TensorNotFound;
    var r_done: usize = 0;
    while (r_done < vocab_size) {
        const chunk_r = @min(@as(usize, 2048), vocab_size - r_done);
        var sub: usize = 0;
        while (sub < chunk_r) {
            const sb = @min(@as(usize, 256), chunk_r - sub);
            try gf.readRowsF32(lm_ti, r_done + sub, sb, raw_s, w_dense[sub * HIDDEN .. (sub + sb) * HIDDEN]);
            sub += sb;
        }
        matvecExactF32All(&pool, w_dense[0 .. chunk_r * HIDDEN], chunk_r, HIDDEN, pred_h, ref_logits, vocab_size, r_done);
        r_done += chunk_r;
    }

    var nll_sum: f64 = 0.0;
    for (0..n_preds) |pi| {
        const row = ref_logits[pi * vocab_size .. (pi + 1) * vocab_size];
        var m_v: f64 = -std.math.inf(f64);
        for (row) |v| {
            const vf: f64 = v;
            if (vf > m_v) m_v = vf;
        }
        var z_sum: f64 = 0.0;
        for (row) |v| z_sum += @exp(@as(f64, v) - m_v);
        const log_z = m_v + @log(z_sum);
        nll_sum += log_z - @as(f64, row[target_ids[pi]]);
    }
    const mean_nll = nll_sum / @as(f64, @floatFromInt(n_preds));
    const ppl = @exp(mean_nll);

    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
    const wh = win.CreateFileA(ref_path, win.GENERIC_WRITE, 0, null, win.CREATE_ALWAYS, win.FILE_ATTRIBUTE_NORMAL, null);
    if (@intFromPtr(wh) == win.INVALID_HANDLE_VALUE) return error.FileOpenFailed;
    defer _ = win.CloseHandle(wh);
    const hdr = KlRefHeader{
        .n_prompts = 4,
        .n_preds = @intCast(n_preds),
        .vocab_size = @intCast(vocab_size),
        .total_toks = @intCast(total_toks),
        .plens = plens,
    };
    try writeWinExact(wh, std.mem.asBytes(&hdr));
    try writeWinExact(wh, std.mem.sliceAsBytes(all_ids_list.items));
    try writeWinExact(wh, std.mem.sliceAsBytes(ref_logits));

    printf("[eval-kl] Saved EXACT FP32 GGUF reference -> {s} in {d:.2}s | n_preds={d} | Mean NLL={d:.6} | PPL={d:.6}\n", .{
        std.mem.span(ref_path), (nowUs(freq) - t0_all) / 1e6, n_preds, mean_nll, ppl,
    });
}

fn findTop5Ids(logits: []const f32) [5]u32 {
    var best_v: [5]f32 = @splat(-std.math.inf(f32));
    var best_i: [5]u32 = @splat(0);
    for (logits, 0..) |v, idx| {
        if (v > best_v[4]) {
            var pos: usize = 4;
            while (pos > 0 and v > best_v[pos - 1]) : (pos -= 1) {
                best_v[pos] = best_v[pos - 1];
                best_i[pos] = best_i[pos - 1];
            }
            best_v[pos] = v;
            best_i[pos] = @intCast(idx);
        }
    }
    return best_i;
}

fn evalKlCompareRef(
    a: std.mem.Allocator,
    ctx: *const hrx.Context,
    freq: i64,
    univ_b4_dir: []const u8,
    model_path: [*:0]const u8,
    engram_path: ?[*:0]const u8,
    ref_path: [*:0]const u8,
) !void {
    const t0_all = nowUs(freq);
    const ref_bytes = try readFileAll(a, ref_path);
    defer a.free(ref_bytes);
    if (ref_bytes.len < @sizeOf(KlRefHeader)) return error.InvalidKlRef;
    const hdr: *align(1) const KlRefHeader = @ptrCast(ref_bytes.ptr);
    if (!std.mem.eql(u8, &hdr.magic, "KLREF001")) return error.InvalidKlRef;
    const n_prompts: usize = hdr.n_prompts;
    const n_preds: usize = hdr.n_preds;
    const vocab_size: usize = hdr.vocab_size;
    const total_toks: usize = hdr.total_toks;
    const ids_off = @sizeOf(KlRefHeader);
    const logits_off = ids_off + total_toks * 4;
    if (ref_bytes.len < logits_off + n_preds * vocab_size * 4) return error.TruncatedKlRef;

    const all_ids = try a.alloc(u32, total_toks);
    defer a.free(all_ids);
    @memcpy(std.mem.sliceAsBytes(all_ids), ref_bytes[ids_off..logits_off]);

    const ref_logits = try a.alloc(f32, n_preds * vocab_size);
    defer a.free(ref_logits);
    @memcpy(std.mem.sliceAsBytes(ref_logits), ref_bytes[logits_off .. logits_off + n_preds * vocab_size * 4]);

    const eng = try Qwen4MtpEngine.init(a, ctx, freq, univ_b4_dir, model_path, engram_path, 512);
    defer eng.deinit();
    if (eng.vocab_size != vocab_size) return error.VocabSizeMismatch;

    const use_pf_path = readEnvUsize("ZIG_XDNA_EVAL_PREFILL_PATH", 0) != 0;
    const pred_rhc = try a.alloc([HC_DIM]f32, n_preds);
    defer a.free(pred_rhc);
    const pred_h = try a.alloc([HIDDEN]f32, n_preds);
    defer a.free(pred_h);
    const target_ids = try a.alloc(u32, n_preds);
    defer a.free(target_ids);
    const live_top1 = try a.alloc(u32, n_preds);
    defer a.free(live_top1);

    var p_cursor: usize = 0;
    var pi: usize = 0;
    for (0..n_prompts) |p| {
        const plen: usize = hdr.plens[p];
        const p_ids = all_ids[p_cursor .. p_cursor + plen];
        p_cursor += plen;
        eng.resetState();

        if (use_pf_path) {
            var dummy: u32 = 0;
            try eng.stepForwardPrefillN(p_ids, 0, false, &dummy);
            for (0..plen - 1) |ti_l| {
                pred_rhc[pi + ti_l] = eng.pf.rhc[ti_l];
                target_ids[pi + ti_l] = p_ids[ti_l + 1];
            }
            // Also run live `runLmHead` in batches of 4 to verify Short64 shortlist exactness
            var off: usize = 0;
            while (off < plen - 1) {
                const sb = @min(@as(usize, 4), (plen - 1) - off);
                var rhc_b: [MAX_B][HC_DIM]f32 = undefined;
                var cur_b: [MAX_B][HIDDEN]f32 = undefined;
                var out_p: [MAX_B]u32 = @splat(0);
                for (0..sb) |k| rhc_b[k] = pred_rhc[pi + off + k];
                switch (sb) {
                    4 => hcMixQ8Batch(4, &eng.pool, &rhc_b, &eng.out_hc_norm, eng.out_hc_down_q8, eng.out_hc_up_q8, eng.rms_eps, &cur_b, null),
                    3 => hcMixQ8Batch(3, &eng.pool, &rhc_b, &eng.out_hc_norm, eng.out_hc_down_q8, eng.out_hc_up_q8, eng.rms_eps, &cur_b, null),
                    2 => hcMixQ8Batch(2, &eng.pool, &rhc_b, &eng.out_hc_norm, eng.out_hc_down_q8, eng.out_hc_up_q8, eng.rms_eps, &cur_b, null),
                    else => hcMixQ8Batch(1, &eng.pool, &rhc_b, &eng.out_hc_norm, eng.out_hc_down_q8, eng.out_hc_up_q8, eng.rms_eps, &cur_b, null),
                }
                try eng.runLmHead(&cur_b, sb, eng.lm_bos.len, &out_p, null);
                for (0..sb) |k| live_top1[pi + off + k] = out_p[k];
                off += sb;
            }
        } else {
            var pos: usize = 0;
            var out_h: [MAX_B][HC_DIM]f32 = undefined;
            var out_p: [MAX_B]u32 = @splat(0);
            while (pos < plen - 1) {
                const sb = @min(@as(usize, 4), (plen - 1) - pos);
                switch (sb) {
                    4 => try eng.stepForwardBatch(4, p_ids[pos..][0..4].*, pos, false, true, &out_h, &out_p, null, null),
                    3 => try eng.stepForwardBatch(3, p_ids[pos..][0..3].*, pos, false, true, &out_h, &out_p, null, null),
                    2 => try eng.stepForwardBatch(2, p_ids[pos..][0..2].*, pos, false, true, &out_h, &out_p, null, null),
                    else => try eng.stepForwardBatch(1, p_ids[pos..][0..1].*, pos, false, true, &out_h, &out_p, null, null),
                }
                for (0..sb) |k| {
                    pred_rhc[pi + pos + k] = out_h[k];
                    target_ids[pi + pos + k] = p_ids[pos + k + 1];
                    live_top1[pi + pos + k] = out_p[k];
                }
                pos += sb;
            }
        }
        pi += plen - 1;
    }

    {
        var c_off: usize = 0;
        while (c_off < n_preds) {
            const cb = @min(PF_MAX, n_preds - c_off);
            hcMixQ8PrefillN(cb, &eng.pool, &eng.pf, pred_rhc[c_off .. c_off + cb], &eng.out_hc_norm, eng.out_hc_down_q8, eng.out_hc_up_q8, eng.rms_eps, pred_h[c_off .. c_off + cb], null);
            c_off += cb;
        }
    }

    const cand_logits = try a.alloc(f32, n_preds * vocab_size);
    defer a.free(cand_logits);
    {
        var c_off: usize = 0;
        while (c_off < n_preds) {
            const cb = @min(PF_MAX, n_preds - c_off);
            const logits_sub = cand_logits[c_off * vocab_size .. (c_off + cb) * vocab_size];
            if (eng.lm_head_q8p.len > 0) {
                for (0..cb) |i| {
                    eng.pf.q8_refs[i] = q4.quantizeXQ8(&pred_h[c_off + i], eng.pf.q8_8k_q[i][0..HIDDEN], eng.pf.q8_8k_dx[i][0 .. HIDDEN / 32], eng.pf.q8_8k_b[i][0 .. HIDDEN / 32]);
                }
                matvecQ8PlanarPrefillN(HIDDEN, &eng.pool, eng.lm_head_q8p, vocab_size, eng.pf.q8_refs[0..cb], logits_sub, vocab_size);
            } else {
                for (0..cb) |i| {
                    eng.pf.i4_refs[i] = q4.quantizeXIron(&pred_h[c_off + i], eng.pf.i4_4k_qe[i][0 .. HIDDEN / 2], eng.pf.i4_4k_qo[i][0 .. HIDDEN / 2], eng.pf.i4_4k_dx[i][0 .. HIDDEN / 32], eng.pf.i4_4k_b8[i][0 .. HIDDEN / 32]);
                }
                for (0..eng.lm_bos.len) |c| {
                    const r0 = c * LM_CHUNK;
                    const n_real = @min(LM_CHUNK, vocab_size - r0);
                    ironMatvecPrefillN(8, HIDDEN, &eng.pool, eng.lm_bos[c].bytes(), n_real / 8, eng.pf.i4_refs[0..cb], logits_sub[r0..], vocab_size);
                }
            }
            c_off += cb;
        }
    }

    const kld_arr = try a.alloc(f64, n_preds);
    defer a.free(kld_arr);
    var ref_nll_sum: f64 = 0.0;
    var cand_nll_sum: f64 = 0.0;
    var kl_sum: f64 = 0.0;
    var top1_agree: usize = 0;
    var live_top1_agree: usize = 0;
    var shortlist_exact: usize = 0;
    var top5_hits: usize = 0;

    for (0..n_preds) |i| {
        const r_row = ref_logits[i * vocab_size .. (i + 1) * vocab_size];
        const c_row = cand_logits[i * vocab_size .. (i + 1) * vocab_size];

        const r_top5 = findTop5Ids(r_row);
        const c_top5 = findTop5Ids(c_row);
        if (c_top5[0] == r_top5[0]) top1_agree += 1;
        if (live_top1[i] == r_top5[0]) live_top1_agree += 1;
        if (live_top1[i] == c_top5[0]) shortlist_exact += 1;
        for (r_top5) |rid| {
            for (c_top5) |cid| {
                if (rid == cid) {
                    top5_hits += 1;
                    break;
                }
            }
        }

        var mr: f64 = -std.math.inf(f64);
        var mc: f64 = -std.math.inf(f64);
        for (0..vocab_size) |v| {
            const rv: f64 = r_row[v];
            const cv: f64 = c_row[v];
            if (rv > mr) mr = rv;
            if (cv > mc) mc = cv;
        }
        var zr: f64 = 0.0;
        var zc: f64 = 0.0;
        for (0..vocab_size) |v| {
            zr += @exp(@as(f64, r_row[v]) - mr);
            zc += @exp(@as(f64, c_row[v]) - mc);
        }
        const log_zr = mr + @log(zr);
        const log_zc = mc + @log(zc);
        const tgt = target_ids[i];
        ref_nll_sum += log_zr - @as(f64, r_row[tgt]);
        cand_nll_sum += log_zc - @as(f64, c_row[tgt]);

        var kl_i: f64 = 0.0;
        for (0..vocab_size) |v| {
            const log_p = @as(f64, r_row[v]) - log_zr;
            if (log_p > -40.0) {
                const p_v = @exp(log_p);
                const log_q = @as(f64, c_row[v]) - log_zc;
                kl_i += p_v * (log_p - log_q);
            }
        }
        if (kl_i < 0.0) kl_i = 0.0;
        kld_arr[i] = kl_i;
        kl_sum += kl_i;
    }

    std.mem.sort(f64, kld_arr, {}, std.sort.asc(f64));
    const nf: f64 = @floatFromInt(n_preds);
    const ref_nll = ref_nll_sum / nf;
    const cand_nll = cand_nll_sum / nf;
    const ref_ppl = @exp(ref_nll);
    const cand_ppl = @exp(cand_nll);
    const dppl = cand_ppl - ref_ppl;
    const dppl_pct = 100.0 * dppl / ref_ppl;
    const mean_kl = kl_sum / nf;
    const med_kl = kld_arr[n_preds / 2];
    const p95_kl = kld_arr[@min(n_preds - 1, (n_preds * 95) / 100)];
    const max_kl = kld_arr[n_preds - 1];

    printf("\n=== [eval-kl] Exact 248,320-Vocab Teacher-Forced Quality Report ===\n", .{});
    printf("  Model          : {s}\n", .{std.mem.span(model_path)});
    printf("  Exec Path      : {s} | Dense8={s} | LMHead={s} | Total={d:.2}s\n", .{
        if (use_pf_path) "Prefill (Tri-Engine)" else "Decode/Verify (B=4 XDNA2+Zen5)",
        if (eng.dense_q8 and eng.layers[0].qkv_lo_iron.len > 0) "ON (Hi4+Lo4)" else "OFF (4-bit)",
        if (eng.lm_head_q8p.len > 0) "Planar Q8_BF16 (248K)" else "IRON INT4 (248K)",
        (nowUs(freq) - t0_all) / 1e6,
    });
    printf("  Ref (GGUF FP32): Mean NLL = {d:.6} | PPL = {d:.6} ({d} preds)\n", .{ ref_nll, ref_ppl, n_preds });
    const dppl_sign: []const u8 = if (dppl >= 0.0) "+" else "";
    printf("  Candidate      : Mean NLL = {d:.6} | PPL = {d:.6} (dPPL = {s}{d:.6}, {s}{d:.3}%)\n", .{
        cand_nll, cand_ppl, dppl_sign, dppl, dppl_sign, dppl_pct,
    });
    printf("  KL(P_ref||Q)   : Mean = {d:.6} nats | Median = {d:.6} | P95 = {d:.6} | Max = {d:.6}\n", .{ mean_kl, med_kl, p95_kl, max_kl });
    printf("  Agreement      : Top-1 = {d}/{d} ({d:.2}%) | Live runLmHead Top-1 = {d}/{d} ({d:.2}%, shortlist_exact={d:.2}%) | Top-5 Overlap = {d:.2}%\n", .{
        top1_agree, n_preds, 100.0 * @as(f64, @floatFromInt(top1_agree)) / nf,
        live_top1_agree, n_preds, 100.0 * @as(f64, @floatFromInt(live_top1_agree)) / nf,
        100.0 * @as(f64, @floatFromInt(shortlist_exact)) / nf,
        100.0 * @as(f64, @floatFromInt(top5_hits)) / (5.0 * nf),
    });
}

pub fn runEvalKl(
    a: std.mem.Allocator,
    ctx: *const hrx.Context,
    freq: i64,
    univ_b4_dir: []const u8,
    model_path: [*:0]const u8,
    engram_path: ?[*:0]const u8,
    mode_flag: []const u8,
    ref_path: [*:0]const u8,
) !void {
    if (std.mem.eql(u8, mode_flag, "--save-ref")) {
        try evalKlSaveGgufRef(a, freq, model_path, engram_path, ref_path);
    } else if (std.mem.eql(u8, mode_flag, "--compare-ref")) {
        try evalKlCompareRef(a, ctx, freq, univ_b4_dir, model_path, engram_path, ref_path);
    } else {
        printf("Unknown eval-kl mode '{s}' (expected --save-ref or --compare-ref)\n", .{mode_flag});
        return error.InvalidArguments;
    }
}




test "flashAttnHeadBlock matches f64 softmax attention reference" {
    const a = std.testing.allocator;
    const p0: usize = 40;
    const B = 8;
    const max_len = p0 + B;
    const q = try a.alloc([4096]f32, B);
    defer a.free(q);
    const g = try a.alloc([4096]f32, B);
    defer a.free(g);
    const kk = try a.alloc(f16, max_len * 512);
    defer a.free(kk);
    const kv = try a.alloc(f16, max_len * 512);
    defer a.free(kv);
    const mo = try a.alloc(f32, B * 4096);
    defer a.free(mo);

    var s: u32 = 12345;
    const Lcg = struct {
        fn next(st: *u32) f32 {
            st.* = st.* *% 1664525 +% 1013904223;
            return @as(f32, @floatFromInt(st.* >> 8)) / 16777216.0;
        }
    };
    for (q) |*row| for (row) |*x| {
        x.* = (Lcg.next(&s) * 2.0 - 1.0) * 1.5;
    };
    for (g) |*row| for (row) |*x| {
        x.* = Lcg.next(&s) * 4.0 - 2.0;
    };
    for (kk) |*x| x.* = @floatCast((Lcg.next(&s) * 2.0 - 1.0) * 1.5);
    for (kv) |*x| x.* = @floatCast(Lcg.next(&s) * 2.0 - 1.0);

    const invs: f32 = 1.0 / @sqrt(@as(f32, 256.0));
    const heads = [_]usize{ 3, 12 };
    for (heads) |h| {
        flashAttnHeadBlockForTest(B, h, q, g, kk, kv, mo, p0, invs);
        const kvh = h >> 3;
        for (0..B) |t| {
            const n_keys = p0 + t + 1;
            var scores: [64]f64 = undefined;
            var mx: f64 = -std.math.inf(f64);
            for (0..n_keys) |ti| {
                var d: f64 = 0.0;
                for (0..256) |i| d += @as(f64, q[t][h * 256 + i]) * @as(f64, @floatCast(kk[ti * 512 + kvh * 256 + i]));
                scores[ti] = d * @as(f64, invs);
                if (scores[ti] > mx) mx = scores[ti];
            }
            var den: f64 = 0.0;
            for (0..n_keys) |ti| {
                scores[ti] = @exp(scores[ti] - mx);
                den += scores[ti];
            }
            for (0..256) |i| {
                var acc: f64 = 0.0;
                for (0..n_keys) |ti| acc += scores[ti] * @as(f64, @floatCast(kv[ti * 512 + kvh * 256 + i]));
                const gate = 1.0 / (1.0 + @exp(-@as(f64, g[t][h * 256 + i])));
                const want: f32 = @floatCast(acc / den * gate);
                try std.testing.expectApproxEqAbs(want, mo[t * 4096 + h * 256 + i], 5e-3);
            }
        }
    }
}

fn flashAttnHeadBlockForTest(
    comptime B: usize,
    h: usize,
    q: []const [4096]f32,
    g: []const [4096]f32,
    kk: []const f16,
    kv: []const f16,
    mo: []f32,
    p0: usize,
    invs: f32,
) void {
    Qwen4MtpEngine.flashAttnHeadBlock(B, h, q[0..B], g[0..B], .{
        .mode = .f16,
        .kk_f16 = kk,
        .kv_f16 = kv,
    }, mo, p0, invs);
}

test "flashAttnHeadBlock Q8_32 matches f64 softmax attention reference and FlashAttnPushConstants offsets" {
    const a = std.testing.allocator;
    const p0: usize = 40;
    const B = 8;
    const max_len = p0 + B;
    const q = try a.alloc([4096]f32, B);
    defer a.free(q);
    const g = try a.alloc([4096]f32, B);
    defer a.free(g);
    const kk_f32 = try a.alloc(f32, max_len * 512);
    defer a.free(kk_f32);
    const kv_f32 = try a.alloc(f32, max_len * 512);
    defer a.free(kv_f32);
    const kk_q8 = try a.alloc(i8, max_len * 512);
    defer a.free(kk_q8);
    const kk_sc = try a.alloc(f16, max_len * 16);
    defer a.free(kk_sc);
    const kv_q8 = try a.alloc(i8, max_len * 512);
    defer a.free(kv_q8);
    const kv_sc = try a.alloc(f16, max_len * 16);
    defer a.free(kv_sc);
    const mo = try a.alloc(f32, B * 4096);
    defer a.free(mo);

    var s: u32 = 54321;
    const Lcg = struct {
        fn next(st: *u32) f32 {
            st.* = st.* *% 1664525 +% 1013904223;
            return @as(f32, @floatFromInt(st.* >> 8)) / 16777216.0;
        }
    };
    for (q) |*row| for (row) |*x| {
        x.* = (Lcg.next(&s) * 2.0 - 1.0) * 1.5;
    };
    for (g) |*row| for (row) |*x| {
        x.* = Lcg.next(&s) * 4.0 - 2.0;
    };
    for (kk_f32) |*x| x.* = (Lcg.next(&s) * 2.0 - 1.0) * 1.5;
    for (kv_f32) |*x| x.* = Lcg.next(&s) * 2.0 - 1.0;

    for (0..max_len) |ti| {
        kv_cache.quantizeF32ToQ8Block32(kk_q8[ti * 512 ..][0..512], kk_sc[ti * 16 ..][0..16], kk_f32[ti * 512 ..][0..512]);
        kv_cache.quantizeF32ToQ8Block32(kv_q8[ti * 512 ..][0..512], kv_sc[ti * 16 ..][0..16], kv_f32[ti * 512 ..][0..512]);
    }

    const invs: f32 = 1.0 / @sqrt(@as(f32, 256.0));
    const heads = [_]usize{ 2, 11 };
    for (heads) |h| {
        Qwen4MtpEngine.flashAttnHeadBlock(B, h, q[0..B], g[0..B], .{
            .mode = .q8,
            .kk_q8 = kk_q8,
            .kk_sc = kk_sc,
            .kv_q8 = kv_q8,
            .kv_sc = kv_sc,
        }, mo, p0, invs);
        const kvh = h >> 3;
        for (0..B) |t| {
            const n_keys = p0 + t + 1;
            var scores: [64]f64 = undefined;
            var mx: f64 = -std.math.inf(f64);
            for (0..n_keys) |ti| {
                var d: f64 = 0.0;
                for (0..256) |i| d += @as(f64, q[t][h * 256 + i]) * @as(f64, kk_f32[ti * 512 + kvh * 256 + i]);
                scores[ti] = d * @as(f64, invs);
                if (scores[ti] > mx) mx = scores[ti];
            }
            var den: f64 = 0.0;
            for (0..n_keys) |ti| {
                scores[ti] = @exp(scores[ti] - mx);
                den += scores[ti];
            }
            for (0..256) |i| {
                var acc: f64 = 0.0;
                for (0..n_keys) |ti| acc += scores[ti] * @as(f64, kv_f32[ti * 512 + kvh * 256 + i]);
                const gate = 1.0 / (1.0 + @exp(-@as(f64, g[t][h * 256 + i])));
                const want: f32 = @floatCast(acc / den * gate);
                try std.testing.expectApproxEqAbs(want, mo[t * 4096 + h * 256 + i], 1.5e-2);
            }
        }
    }

    // Verify Q8_32 byte-offset calculation for FlashAttnPushConstants across layer & slot base.
    const max_ctx: usize = 2048;
    const full_idx: usize = 7;
    const cur_kv_base: usize = 512;
    const kv_off: usize = full_idx * (max_ctx * 512) + cur_kv_base * 512;
    const sc_elem_off: usize = full_idx * (max_ctx * 16) + cur_kv_base * 16;
    try std.testing.expectEqual(sc_elem_off * 2, kv_off / 16);
}

test "PrefixSlot resize is OOM-safe (no dangling slice double-free on deinit)" {
    const base_a = std.testing.allocator;
    // Simulate reallocating a PrefixSlot from n=32 to n=64 under FailingAllocator OOM.
    for (0..12) |fail_idx| {
        var sl = PrefixSlot{};
        defer sl.deinit(base_a);

        // Initial backup of n=32 under base_a
        sl.kv_k = try base_a.alloc(f16, 10 * 32 * 512);
        sl.kv_v = try base_a.alloc(f16, 10 * 32 * 512);
        sl.mtp_kk = try base_a.alloc(f16, 32 * 512);
        sl.mtp_kv = try base_a.alloc(f16, 32 * 512);
        sl.kv_k_q8 = try base_a.alloc(i8, 10 * 32 * 512);
        sl.kv_k_sc = try base_a.alloc(f16, 10 * 32 * 16);
        sl.kv_v_q8 = try base_a.alloc(i8, 10 * 32 * 512);
        sl.kv_v_sc = try base_a.alloc(f16, 10 * 32 * 16);

        var failing = std.testing.FailingAllocator.init(base_a, .{ .fail_index = fail_idx });
        const fa = failing.allocator();
        const resizeRes = struct {
            fn go(slot: *PrefixSlot, alloc: std.mem.Allocator, n: usize) !void {
                if (slot.kv_k.len > 0) {
                    alloc.free(slot.kv_k);
                    slot.kv_k = &.{};
                }
                if (slot.kv_v.len > 0) {
                    alloc.free(slot.kv_v);
                    slot.kv_v = &.{};
                }
                if (slot.mtp_kk.len > 0) {
                    alloc.free(slot.mtp_kk);
                    slot.mtp_kk = &.{};
                }
                if (slot.mtp_kv.len > 0) {
                    alloc.free(slot.mtp_kv);
                    slot.mtp_kv = &.{};
                }
                if (slot.kv_k_q8.len > 0) {
                    alloc.free(slot.kv_k_q8);
                    slot.kv_k_q8 = &.{};
                }
                if (slot.kv_k_sc.len > 0) {
                    alloc.free(slot.kv_k_sc);
                    slot.kv_k_sc = &.{};
                }
                if (slot.kv_v_q8.len > 0) {
                    alloc.free(slot.kv_v_q8);
                    slot.kv_v_q8 = &.{};
                }
                if (slot.kv_v_sc.len > 0) {
                    alloc.free(slot.kv_v_sc);
                    slot.kv_v_sc = &.{};
                }
                slot.kv_k = try alloc.alloc(f16, 10 * n * 512);
                slot.kv_v = try alloc.alloc(f16, 10 * n * 512);
                slot.mtp_kk = try alloc.alloc(f16, n * 512);
                slot.mtp_kv = try alloc.alloc(f16, n * 512);
                slot.kv_k_q8 = try alloc.alloc(i8, 10 * n * 512);
                slot.kv_k_sc = try alloc.alloc(f16, 10 * n * 16);
                slot.kv_v_q8 = try alloc.alloc(i8, 10 * n * 512);
                slot.kv_v_sc = try alloc.alloc(f16, 10 * n * 16);
            }
        }.go;

        if (fail_idx < 8) {
            try std.testing.expectError(error.OutOfMemory, resizeRes(&sl, fa, 64));
        } else {
            try resizeRes(&sl, fa, 64);
        }
    }
}

test "flashAttnHeadBlock DcBox16 sparse decode preserves sink, planted needle, and hot tail" {
    const a = std.testing.allocator;
    const ctx_len: usize = 1024; // 64 blocks of 16 tokens
    const cold_blocks: usize = 48; // tokens 0..768 cold, 768..1024 hot
    const p0: usize = ctx_len - 1;
    const invs: f32 = 1.0 / @sqrt(@as(f32, 256.0));

    var prng = std.Random.DefaultPrng.init(0xDC0B_2026);
    const rng = prng.random();

    const kk = try a.alloc(f16, ctx_len * 512);
    defer a.free(kk);
    const kv = try a.alloc(f16, ctx_len * 512);
    defer a.free(kv);
    for (0..ctx_len * 512) |i| {
        kk[i] = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.25);
        kv[i] = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.5);
    }

    var q: [1][4096]f32 = @splat(@splat(0.0));
    var g: [1][4096]f32 = @splat(@splat(1.0));
    for (0..256) |d| {
        q[0][d] = if (d % 2 == 0) 1.0 else -1.0;
    }

    // Plant a strong 1-token needle in cold block 17 (token 277) with a distinct value payload.
    const needle_tok: usize = 17 * 16 + 5;
    for (0..256) |d| {
        kk[needle_tok * 512 + d] = @floatCast(q[0][d] * 1.4);
        kv[needle_tok * 512 + d] = @floatCast(if (d < 128) @as(f32, 4.0) else @as(f32, -4.0));
    }

    // Build DcBox16(256) for both KV heads across cold_blocks.
    const boxes = try a.alloc(kv_cache.DcBox16(256), 2 * cold_blocks);
    defer a.free(boxes);
    var tmp_keys: [16 * 256]f32 = undefined;
    for (0..2) |kvh| {
        for (0..cold_blocks) |bi| {
            for (0..16) |j| {
                const ti = bi * 16 + j;
                for (0..256) |d| tmp_keys[j * 256 + d] = @floatCast(kk[ti * 512 + kvh * 256 + d]);
            }
            boxes[kvh * cold_blocks + bi] = kv_cache.DcBox16(256).buildFromKeys(&tmp_keys, 16);
        }
    }

    var mo_dense: [4096]f32 = @splat(0.0);
    var mo_sparse: [4096]f32 = @splat(0.0);

    Qwen4MtpEngine.flashAttnHeadBlock(1, 0, q[0..1], g[0..1], .{
        .mode = .f16,
        .kk_f16 = kk,
        .kv_f16 = kv,
    }, &mo_dense, p0, invs);

    Qwen4MtpEngine.flashAttnHeadBlock(1, 0, q[0..1], g[0..1], .{
        .mode = .f16,
        .kk_f16 = kk,
        .kv_f16 = kv,
        .dc_boxes = boxes,
        .dc_box_stride = cold_blocks,
        .dc_cold_blocks = cold_blocks,
        .dc_min_ctx = 512,
        .dc_budget_ub = 4,
        .dc_budget_mid = 4,
    }, &mo_sparse, p0, invs);

    // Because the needle dominates softmax weight, sparse DcBox16 attention must match dense closely.
    var max_diff: f32 = 0.0;
    for (0..256) |d| {
        max_diff = @max(max_diff, @abs(mo_dense[d] - mo_sparse[d]));
    }
    try std.testing.expect(max_diff < 1e-2);
}

test "flashAttnSharedPrefixBlock matches independent per-slot attention across P=4 S=1 and P=2 S=2" {
    const a = std.testing.allocator;
    const shared_len: usize = 73; // intentionally non-multiple of 16 to test boundary handoff
    const max_pos: usize = 128;
    const invs: f32 = 1.0 / @sqrt(@as(f32, 256.0));
    var prng = std.Random.DefaultPrng.init(0x5A12_B100);
    const rng = prng.random();

    // Shared prefix KV [0..shared_len) + distinct per-slot private tails [shared_len..max_pos)
    var kk_slots: [4][]f16 = undefined;
    var kv_slots: [4][]f16 = undefined;
    for (0..4) |p| {
        kk_slots[p] = try a.alloc(f16, max_pos * 512);
        kv_slots[p] = try a.alloc(f16, max_pos * 512);
    }
    defer for (0..4) |p| {
        a.free(kk_slots[p]);
        a.free(kv_slots[p]);
    };

    for (0..shared_len * 512) |i| {
        const kv_k_val: f16 = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.5);
        const kv_v_val: f16 = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (0..4) |p| {
            kk_slots[p][i] = kv_k_val;
            kv_slots[p][i] = kv_v_val;
        }
    }
    for (0..4) |p| {
        for (shared_len * 512 .. max_pos * 512) |i| {
            kk_slots[p][i] = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.6);
            kv_slots[p][i] = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.6);
        }
    }

    var q_all: [4][4096]f32 = undefined;
    var g_all: [4][4096]f32 = undefined;
    for (0..4) |t| {
        for (0..4096) |i| {
            q_all[t][i] = (rng.float(f32) * 2.0 - 1.0) * 0.8;
            g_all[t][i] = (rng.float(f32) * 2.0 - 1.0) * 1.2;
        }
    }

    var kvs4: [4]KvSlice = undefined;
    for (0..4) |p| kvs4[p] = .{ .mode = .f16, .kk_f16 = kk_slots[p], .kv_f16 = kv_slots[p] };

    // Case 1: P=4 concurrent decode agents (S=1), different tail lengths
    const poss4 = [4]usize{ 80, 95, 111, 120 };
    var mo_ref: [4 * 4096]f32 = @splat(0.0);
    var mo_shared: [4 * 4096]f32 = @splat(0.0);
    for (0..16) |h| {
        for (0..4) |p| {
            Qwen4MtpEngine.flashAttnHeadBlock(1, h, q_all[p .. p + 1], g_all[p .. p + 1], kvs4[p], mo_ref[p * 4096 .. (p + 1) * 4096], poss4[p], invs);
        }
        Qwen4MtpEngine.flashAttnSharedPrefixBlock(4, 1, h, q_all[0..4], g_all[0..4], kvs4[0], shared_len, kvs4, poss4, &mo_shared, invs);
    }
    for (0..4 * 4096) |i| {
        try std.testing.expectApproxEqAbs(mo_ref[i], mo_shared[i], 1e-4);
    }

    // Case 2: P=2 concurrent MTP verify agents (S=2 tokens each -> B=4)
    const poss2 = [2]usize{ 88, 105 };
    const kvs2 = [2]KvSlice{ kvs4[0], kvs4[1] };
    @memset(&mo_ref, 0.0);
    @memset(&mo_shared, 0.0);
    for (0..16) |h| {
        for (0..2) |p| {
            Qwen4MtpEngine.flashAttnHeadBlock(2, h, q_all[p * 2 ..][0..2], g_all[p * 2 ..][0..2], kvs2[p], mo_ref[p * 2 * 4096 ..], poss2[p], invs);
        }
        Qwen4MtpEngine.flashAttnSharedPrefixBlock(2, 2, h, q_all[0..4], g_all[0..4], kvs2[0], shared_len, kvs2, poss2, &mo_shared, invs);
    }
    for (0..4 * 4096) |i| {
        try std.testing.expectApproxEqAbs(mo_ref[i], mo_shared[i], 1e-4);
    }
}
