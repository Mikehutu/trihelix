//! `inkling2_npu` — Pure-Zig XDNA 2 NPU + Zen 5 AVX-512 VNNI runtime for `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`).
//!
//! Architecture:
//!   - 24 physical layers (`0..5` prelude, `6..17` looped 3x -> 36 visits, `18..23` tail = 48 total visits & KV/conv slots)
//!   - `H=2304`, `N_HEAD=24`, `N_KV=8`, `HD=128`, `D_REL=16`, `REL_EXTENT=1024`, `SWA_WIN=1024`, `CONV_L=4`, `ATTN_RES_BLOCK=6`
//!   - `128` experts/layer (`top-8` sigmoid + bias, `FF=1152`, `SiTU(4.0, 25.0)`, `route_scale=8.0`):
//!     - Layers `0..19`: WHT-128 rotated IRON INT4 on XDNA 2 NPU (`K=2048` / `K=512x2`) + `Planar Q8_BF16` tails
//!     - Layers `20..23`: 100% lossless `Planar Q8_BF16`
//!   - `200,058` unpadded vocab `Planar Q8_BF16` LM head + `30.0 * tanh(logit / 30.0)` softcap.

const std = @import("std");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const gguf = @import("gguf.zig");
const xfmt = @import("xdna_format.zig");
const tok_mod = @import("tokenizer.zig");
const q4 = @import("qwen4_ops.zig");
const kv_cache = @import("kv_cache.zig");
const win = hrx.win;

pub const N_PHYS: usize = 24;
pub const N_SLOTS: usize = 48;
pub const CORE_START: usize = 6;
pub const CORE_END: usize = 18;
pub const N_PASSES: usize = 3;
pub const HIDDEN: usize = 2304;
pub const N_HEAD: usize = 24;
pub const N_KV: usize = 8;
pub const HD: usize = 128;
pub const KV_DIM: usize = N_KV * HD; // 1024
pub const Q_DIM: usize = N_HEAD * HD; // 3072
pub const D_REL: usize = 16;
pub const REL_DIM: usize = N_HEAD * D_REL; // 384
pub const REL_EXTENT: usize = 1024;
pub const SWA_WIN: usize = 1024;
pub const CONV_L: usize = 4;
pub const ATTN_RES_BLOCK: usize = 6;
pub const GATE_RANK: usize = 64;
pub const N_EXP: usize = 128;
pub const TOP_K: usize = 8;
pub const EXP_FF: usize = 1152;
pub const VOCAB_UNPADDED: usize = 200058;
pub const DFLASH_FEAT_DIM: usize = 4 * HIDDEN; // 9216 (visits 5, 23, 41, 48)

pub const QK_CLIP: f32 = 22.627416610717773;
pub const REL_CLIP: f32 = 8.0;
pub const LOG_FLOOR: f32 = 8192.0;
pub const LOG_ALPHA: f32 = 0.1;
pub const SITU_BETA: f32 = 4.0;
pub const SITU_LB: f32 = 25.0;
pub const ROUTE_SCALE: f32 = 8.0;
pub const FINAL_SOFTCAP: f32 = 30.0;

const V16 = @Vector(16, f32);

fn printf(comptime fmt: []const u8, args: anytype) void {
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
    var t: i64 = 0;
    if (comptime hrx.is_supported) _ = win.QueryPerformanceCounter(&t);
    return @as(f64, @floatFromInt(t)) * 1_000_000.0 / @as(f64, @floatFromInt(freq));
}

pub inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

pub inline fn situElem(g: f32, u: f32) f32 {
    const a = SITU_BETA * std.math.tanh(g / SITU_BETA) * sigmoid(g);
    const b = SITU_LB * std.math.tanh(u / SITU_LB);
    return a * b;
}

pub inline fn tanhVec16(x: V16) V16 {
    const cx = @max(@as(V16, @splat(-9.0)), @min(@as(V16, @splat(9.0)), x));
    const e2 = @exp(@as(V16, @splat(2.0)) * cx);
    return (e2 - @as(V16, @splat(1.0))) / (e2 + @as(V16, @splat(1.0)));
}

pub inline fn sigmoidVec16(x: V16) V16 {
    const cx = @max(@as(V16, @splat(-20.0)), @min(@as(V16, @splat(20.0)), x));
    return @as(V16, @splat(1.0)) / (@as(V16, @splat(1.0)) + @exp(-cx));
}

pub inline fn situVec16(g: V16, u: V16) V16 {
    const a = @as(V16, @splat(SITU_BETA)) * tanhVec16(g * @as(V16, @splat(1.0 / SITU_BETA))) * sigmoidVec16(g);
    const b = @as(V16, @splat(SITU_LB)) * tanhVec16(u * @as(V16, @splat(1.0 / SITU_LB)));
    return a * b;
}

pub fn rmsNormNoGamma(dst: []f32, src: []const f32, eps: f32) void {
    var ss: f32 = 0.0;
    var i: usize = 0;
    while (i + 16 <= src.len) : (i += 16) {
        const v: V16 = src[i..][0..16].*;
        ss += @reduce(.Add, v * v);
    }
    while (i < src.len) : (i += 1) ss += src[i] * src[i];
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(src.len)) + eps);
    const iv: V16 = @splat(inv);
    i = 0;
    while (i + 16 <= src.len) : (i += 16) dst[i..][0..16].* = @as(V16, src[i..][0..16].*) * iv;
    while (i < src.len) : (i += 1) dst[i] = src[i] * inv;
}

/// Scale each head vector `v[0..D]` down to L2 norm <= `thresh` after optional per-element `scale`.
pub fn clipVec(v: []f32, scale: ?[]const f32, thresh: f32) void {
    if (scale) |sc| {
        for (v, sc) |*x, s| x.* *= s;
    }
    var ss: f32 = 0.0;
    for (v) |x| ss += x * x;
    const norm = @sqrt(ss);
    if (norm > thresh) {
        const inv = thresh / norm;
        for (v) |*x| x.* *= inv;
    }
}

/// Depth-attention `mix(blocks, cur, queries)`:
/// Normalizes each `[HIDDEN]` vector in `[blocks, cur]`, scores against `queries[n_q][HIDDEN]`,
/// and returns `n_q` weighted sums of the normalized states.
pub fn mixDepth(
    blocks: []const [HIDDEN]f32,
    cur: *const [HIDDEN]f32,
    queries: []const f32,
    n_q: usize,
    eps: f32,
    out: [][HIDDEN]f32,
) void {
    const n_states = blocks.len + 1;
    var norm_buf: [16][HIDDEN]f32 = undefined;
    std.debug.assert(n_states <= 16);
    for (blocks, 0..) |*b, idx| {
        rmsNormNoGamma(&norm_buf[blocks.len - 1 - idx], b, eps);
    }
    // Order: [cur, b_{n-1}, ..., b_0] — softmax is permutation-invariant!
    rmsNormNoGamma(&norm_buf[blocks.len], cur, eps);

    const inv_sq: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HIDDEN)));
    for (0..n_q) |qi| {
        const q = queries[qi * HIDDEN .. (qi + 1) * HIDDEN];
        var sc: [16]f32 = undefined;
        var mx: f32 = -std.math.inf(f32);
        for (0..n_states) |si| {
            const s = q4.dotF32(&norm_buf[si], q) * inv_sq;
            sc[si] = s;
            if (s > mx) mx = s;
        }
        var sum: f32 = 0.0;
        for (0..n_states) |si| {
            sc[si] = @exp(sc[si] - mx);
            sum += sc[si];
        }
        const inv_sum = 1.0 / sum;
        @memset(&out[qi], 0.0);
        for (0..n_states) |si| {
            const wv: V16 = @splat(sc[si] * inv_sum);
            var i: usize = 0;
            while (i < HIDDEN) : (i += 16) {
                out[qi][i..][0..16].* = @mulAdd(V16, wv, norm_buf[si][i..][0..16].*, @as(V16, out[qi][i..][0..16].*));
            }
        }
    }
}

/// Causal 4-tap short convolution with 3-slot history (`[t-3, t-2, t-1]`) + optional per-head dynamic taps.
pub fn convolve1d(
    cur: []const f32,
    w: []const f32, // [n_ch * 4]
    dyn: ?[]const f32, // [n_heads * 4]
    n_heads: usize,
    hist: []f32, // [n_ch * 3]
    out: []f32,
) void {
    const n_ch = cur.len;
    const hd = if (n_heads > 0) n_ch / n_heads else n_ch;
    for (0..n_ch) |c| {
        const h0 = hist[c * 3 + 0];
        const h1 = hist[c * 3 + 1];
        const h2 = hist[c * 3 + 2];
        const x3 = cur[c];
        var acc = h0 * w[c * 4 + 0] + h1 * w[c * 4 + 1] + h2 * w[c * 4 + 2] + x3 * w[c * 4 + 3];
        if (dyn) |d| {
            const h = c / hd;
            acc += x3 * d[h * 4 + 0] + h2 * d[h * 4 + 1] + h1 * d[h * 4 + 2] + h0 * d[h * 4 + 3];
        }
        hist[c * 3 + 0] = h1;
        hist[c * 3 + 1] = h2;
        hist[c * 3 + 2] = x3;
        const scale: f32 = if (dyn != null) 1.0 / 3.0 else 1.0 / @sqrt(@as(f32, 5.0));
        out[c] = (x3 + acc) * scale;
    }
}

fn matvecQ8PlanarPreQuant(w_q8p: []const u8, xref: q4.QuantXQ8Ref, y: []f32, M: usize, comptime K: usize) void {
    std.debug.assert(M % 4 == 0);
    var r: usize = 0;
    while (r < M) : (r += 4) {
        const res = q4.dotQ8Planar4xB(1, K, w_q8p, M, r, .{xref});
        for (0..4) |k| y[r + k] = res[k][0];
    }
}

fn matvecQ8Planar(w_q8p: []const u8, x: []const f32, y: []f32, M: usize, comptime K: usize) void {
    std.debug.assert(M % 4 == 0);
    const nb = K / 32;
    var x_q8_buf: [8192]i8 = undefined;
    var x_sc_buf: [256]f32 = undefined;
    var x_b128_buf: [256]f32 = undefined;
    const xref = q4.quantizeXQ8(x[0..K], x_q8_buf[0..K], x_sc_buf[0..nb], x_b128_buf[0..nb]);
    matvecQ8PlanarPreQuant(w_q8p, xref, y, M, K);
}

fn matvecQ8PlanarPool(pool: *q4.ThreadPool, w_q8p: []const u8, x: []const f32, y: []f32, M: usize, comptime K: usize) void {
    std.debug.assert(M % 4 == 0);
    const nb = K / 32;
    var x_q8_buf: [8192]i8 = undefined;
    var x_sc_buf: [256]f32 = undefined;
    var x_b128_buf: [256]f32 = undefined;
    const xref = q4.quantizeXQ8(x[0..K], x_q8_buf[0..K], x_sc_buf[0..nb], x_b128_buf[0..nb]);
    const Ctx = struct {
        w: []const u8,
        y: []f32,
        M: usize,
        xref: q4.QuantXQ8Ref,
        fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            var r = r0;
            while (r < r1) : (r += 4) {
                const res = q4.dotQ8Planar4xB(1, K, c.w, c.M, r, .{c.xref});
                for (0..4) |k| c.y[r + k] = res[k][0];
            }
        }
    };
    const ctx = Ctx{ .w = w_q8p, .y = y, .M = M, .xref = xref };
    if (M >= 32) {
        pool.parallelFor(M, Ctx.run, @ptrCast(&ctx));
    } else {
        pool.parallelForStep(M, 4, Ctx.run, @ptrCast(&ctx));
    }
}

fn matvecQ8PlanarPoolBatch(
    comptime B: usize,
    pool: *q4.ThreadPool,
    w_q8p: []const u8,
    xs: [B][]const f32,
    ys: [B][]f32,
    M: usize,
    comptime K: usize,
) void {
    std.debug.assert(M % 4 == 0);
    const nb = K / 32;
    var x_q8_buf: [B][8192]i8 = undefined;
    var x_sc_buf: [B][256]f32 = undefined;
    var x_b128_buf: [B][256]f32 = undefined;
    var qxs: [B]q4.QuantXQ8Ref = undefined;
    inline for (0..B) |t| {
        qxs[t] = q4.quantizeXQ8(xs[t][0..K], x_q8_buf[t][0..K], x_sc_buf[t][0..nb], x_b128_buf[t][0..nb]);
    }
    const Ctx = struct {
        w: []const u8,
        ys: [B][]f32,
        M: usize,
        qxs: [B]q4.QuantXQ8Ref,
        fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            var r = r0;
            while (r < r1) : (r += 4) {
                const res = q4.dotQ8Planar4xB(B, K, c.w, c.M, r, c.qxs);
                inline for (0..4) |k| {
                    inline for (0..B) |t| c.ys[t][r + k] = res[k][t];
                }
            }
        }
    };
    const ctx = Ctx{ .w = w_q8p, .ys = ys, .M = M, .qxs = qxs };
    if (M >= 32) {
        pool.parallelFor(M, Ctx.run, @ptrCast(&ctx));
    } else {
        pool.parallelForStep(M, 4, Ctx.run, @ptrCast(&ctx));
    }
}

fn matvecIronVnni(w_iron: []const u8, x: []const f32, y: []f32, M: usize, comptime K: usize, comptime mi: usize) void {
    var qe: [K / 2]i8 = undefined;
    var qo: [K / 2]i8 = undefined;
    var dx: [K / 32]f32 = undefined;
    var b8: [K / 32]f32 = undefined;
    const qref = q4.quantizeXIron(x[0..K], &qe, &qo, &dx, &b8);
    const tb = iron.tileBytes(mi, K);
    const n_tiles = M / mi;
    for (0..n_tiles) |t| {
        var out_t: [1][mi]f32 = undefined;
        q4.ironTileMatvecVnni(1, w_iron[t * tb .. (t + 1) * tb], .{qref}, mi, K, &out_t);
        @memcpy(y[t * mi .. (t + 1) * mi], &out_t[0]);
    }
}

fn matvecIronVnniBatch(
    comptime B: usize,
    w_iron: []const u8,
    qxs: [B]q4.QuantXIronRef,
    ys: [B][]f32,
    M: usize,
    comptime K: usize,
    comptime mi: usize,
) void {
    const tb = iron.tileBytes(mi, K);
    const n_tiles = M / mi;
    if (comptime B <= 4) {
        for (0..n_tiles) |t| {
            var out_t: [B][mi]f32 = undefined;
            q4.ironTileMatvecVnni(B, w_iron[t * tb .. (t + 1) * tb], qxs, mi, K, &out_t);
            inline for (0..B) |bi| @memcpy(ys[bi][t * mi .. (t + 1) * mi], &out_t[bi]);
        }
    } else {
        var q_lo: [4]q4.QuantXIronRef = undefined;
        var q_hi: [B - 4]q4.QuantXIronRef = undefined;
        inline for (0..4) |bi| q_lo[bi] = qxs[bi];
        inline for (0..B - 4) |bi| q_hi[bi] = qxs[4 + bi];
        for (0..n_tiles) |t| {
            var out_lo: [4][mi]f32 = undefined;
            var out_hi: [B - 4][mi]f32 = undefined;
            q4.ironTileMatvecVnni(4, w_iron[t * tb .. (t + 1) * tb], q_lo, mi, K, &out_lo);
            q4.ironTileMatvecVnni(B - 4, w_iron[t * tb .. (t + 1) * tb], q_hi, mi, K, &out_hi);
            inline for (0..4) |bi| @memcpy(ys[bi][t * mi .. (t + 1) * mi], &out_lo[bi]);
            inline for (0..B - 4) |bi| @memcpy(ys[4 + bi][t * mi .. (t + 1) * mi], &out_hi[bi]);
        }
    }
}

const B4_SLOT_I32: usize = 4112;
const C4_SLOT_BF16: usize = 128;

const NpuAccel = struct {
    ctx: *const hrx.Context,
    exe_9k: hrx.Executable,
    bo_a: hrx.Buffer,
    bo_b: hrx.Buffer,
    bo_c: hrx.Buffer,

    fn init(a: std.mem.Allocator, ctx: *const hrx.Context, univ_b4_dir: []const u8) !NpuAccel {
        var xb: [512]u8 = @splat(0);
        var bb: [512]u8 = @splat(0);
        const xs = try std.fmt.bufPrint(xb[0..511], "{s}\\universal_int4_b4.xclbin", .{univ_b4_dir});
        xb[xs.len] = 0;
        const bs = try std.fmt.bufPrint(bb[0..511], "{s}\\txn_b4_moe_gate_up_and_full_qgkv.bin", .{univ_b4_dir});
        bb[bs.len] = 0;

        const readAll = struct {
            fn f(alloc: std.mem.Allocator, p: [*:0]const u8) ![]u8 {
                if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
                const h = win.CreateFileA(p, win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
                if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
                defer _ = win.CloseHandle(h);
                var sz: i64 = 0;
                if (win.GetFileSizeEx(h, &sz) == 0 or sz <= 0) return error.EmptyFile;
                const buf = try alloc.alloc(u8, @intCast(sz));
                var got: win.DWORD = 0;
                if (win.ReadFile(h, buf.ptr, @intCast(sz), &got, null) == 0 or got != sz) return error.IoFailed;
                return buf;
            }
        }.f;

        const xcl = try readAll(a, @ptrCast(&xb));
        defer a.free(xcl);
        const txn = try readAll(a, @ptrCast(&bb));
        defer a.free(txn);

        var exe_9k = try ctx.loadExecutable(xcl, txn, "b4_9k");
        errdefer exe_9k.deinit();

        const a_bytes = iron.matrixBytes(9216, 2048);
        var bo_a = try ctx.allocBuffer(a_bytes);
        errdefer bo_a.deinit();
        var bo_b = try ctx.allocBuffer(B4_SLOT_I32 * 4);
        errdefer bo_b.deinit();
        var bo_c = try ctx.allocBuffer((9216 / 8) * C4_SLOT_BF16 * 2);
        errdefer bo_c.deinit();

        return .{
            .ctx = ctx,
            .exe_9k = exe_9k,
            .bo_a = bo_a,
            .bo_b = bo_b,
            .bo_c = bo_c,
        };
    }

    fn deinit(self: *NpuAccel) void {
        self.bo_c.deinit();
        self.bo_b.deinit();
        self.bo_a.deinit();
        self.exe_9k.deinit();
    }
};

fn sliceAs(comptime T: type, tv: xfmt.TensorView) []const T {
    return std.mem.bytesAsSlice(T, @as([]align(@alignOf(T)) const u8, @alignCast(tv.data)));
}

const CtrlWeights = struct {
    down: []const u8,
    gain: []const u8,
    forget: []const u8,
};

const PhysLayer = struct {
    is_swa: bool,
    attn_q_clip: []const f32,
    attn_rel_clip: []const f32,
    attn_rel_bias: []const f32,
    attn_k_conv: []const f32,
    attn_v_conv: []const f32,
    attn_post_conv: []const f32,
    ffn_post_conv: []const f32,
    ffn_norm: []const f32,
    router_f32: []const f32,
    exp_probs_b: []const f32,
    ffn_res_query: []const f32,
    attn_res_query: ?[]const f32,
    attn_norm: ?[]const f32,
    attn_q_inp_norm: ?[]const f32,
    attn_k_inp_norm: ?[]const f32,
    attn_v_inp_norm: ?[]const f32,
    attn_k_conv_proj: ?[]const u8,
    attn_v_conv_proj: ?[]const u8,

    attn_q: []const u8,
    attn_gate: []const u8,
    attn_k: []const u8,
    attn_v: []const u8,
    attn_output: []const u8,
    attn_rel: []const u8,
    attn_sink: []const u8,

    loop_msg_query: ?[]const f32,
    ctrls: [4]?CtrlWeights,

    // Experts: either lossless Q8 (layers 20..23) or WHT-128 IRON + Q8 tail (layers 0..19)
    exp_gu_q8p: ?[]const u8,
    exp_dn_q8p: ?[]const u8,
    exp_rot: ?[]const f32,
    exp_gu_k0: ?[]const u8,
    exp_gu_k1: ?[]const u8,
    exp_dn_k0: ?[]const u8,
    exp_dn_k1: ?[]const u8,
    exp_dn_k2: ?[]const u8,
};

pub const Inkling2Engine = struct {
    a: std.mem.Allocator,
    xr: xfmt.XdnaFile,
    tok: tok_mod.Tokenizer,
    pool: q4.ThreadPool,
    rms_eps: f32,
    vocab_size: usize,
    vocab_unpadded: usize,
    lm_head_rows: usize,
    eos_id: u32,

    emb_f16: []const f16,
    emb_norm: []const f32,
    out_norm: []const f32,
    out_res_query: []const f32,
    lm_head_q8p: []const u8,
    layers: [N_PHYS]PhysLayer,

    // Per-slot (48 slots) KV + conv history state
    max_ctx: usize,
    kv_mode: kv_cache.KvQuantMode,
    k_cache_f16: []f16 = &.{}, // [N_SLOTS * max_ctx * KV_DIM]
    v_cache_f16: []f16 = &.{}, // [N_SLOTS * max_ctx * KV_DIM]
    k_cache_q8: []i8 = &.{}, // [N_SLOTS * max_ctx * KV_DIM]
    k_cache_sc: []f16 = &.{}, // [N_SLOTS * max_ctx * (KV_DIM / 32)]
    v_cache_q8: []i8 = &.{}, // [N_SLOTS * max_ctx * KV_DIM]
    v_cache_sc: []f16 = &.{}, // [N_SLOTS * max_ctx * (KV_DIM / 32)]
    conv_k: []f32, // [N_SLOTS * KV_DIM * 3]
    conv_v: []f32, // [N_SLOTS * KV_DIM * 3]
    conv_attn_post: []f32, // [N_SLOTS * HIDDEN * 3]
    conv_ffn_post: []f32, // [N_SLOTS * HIDDEN * 3]
    conv_k_snaps: [8][]f32 = @splat(&.{}),
    conv_v_snaps: [8][]f32 = @splat(&.{}),
    conv_ap_snaps: [8][]f32 = @splat(&.{}),
    conv_fp_snaps: [8][]f32 = @splat(&.{}),
    logits_pad: []f32 = &.{},
    prof_on: bool = false,
    prof_freq: i64 = 1,
    us_qkv: f64 = 0.0,
    us_ctrl: f64 = 0.0,
    us_attn: f64 = 0.0,
    us_out: f64 = 0.0,
    us_router: f64 = 0.0,
    us_moe: f64 = 0.0,
    us_lm: f64 = 0.0,
    us_misc: f64 = 0.0,
    prof_toks: usize = 0,
    npu: ?NpuAccel = null,

    pub fn init(a: std.mem.Allocator, xdna_path: [*:0]const u8, max_ctx: usize) !*Inkling2Engine {
        return initWithNpu(a, xdna_path, max_ctx, null, null);
    }

    pub fn initWithNpu(
        a: std.mem.Allocator,
        xdna_path: [*:0]const u8,
        max_ctx: usize,
        npu_ctx: ?*const hrx.Context,
        univ_b4_dir: ?[]const u8,
    ) !*Inkling2Engine {
        var xr = try xfmt.XdnaFile.openMmap(a, xdna_path);
        errdefer xr.close();

        const eos_id = xr.getU32("eos_id") orelse 200006;
        var tok = try tok_mod.Tokenizer.loadFromBlobs(a, 0, eos_id, xr.findTensor("tok.vocab").?.data, xr.findTensor("tok.merges").?.data);
        errdefer tok.deinit();

        const self = try a.create(Inkling2Engine);
        errdefer a.destroy(self);
        const lm_tv = xr.findTensor("lm_head.q8p").?;
        const kv_mode = kv_cache.resolveKvQuantModeForModel(.f16);
        self.* = .{
            .a = a,
            .xr = xr,
            .tok = tok,
            .pool = .{},
            .rms_eps = xr.getF32("rms_eps") orelse 1e-6,
            .vocab_size = xr.getU32("vocab_size") orelse 201024,
            .vocab_unpadded = xr.getU32("vocab_unpadded") orelse VOCAB_UNPADDED,
            .lm_head_rows = xr.getU32("lm_head_rows") orelse ((VOCAB_UNPADDED + 3) / 4) * 4,
            .eos_id = xr.getU32("eos_id") orelse 200006,
            .emb_f16 = sliceAs(f16, xr.findTensor("token_embd.f16").?),
            .emb_norm = sliceAs(f32, xr.findTensor("token_embd_norm").?),
            .out_norm = sliceAs(f32, xr.findTensor("output_norm").?),
            .out_res_query = sliceAs(f32, xr.findTensor("output_res_query").?),
            .lm_head_q8p = lm_tv.data,
            .layers = undefined,
            .max_ctx = max_ctx,
            .kv_mode = kv_mode,
            .conv_k = try a.alloc(f32, N_SLOTS * KV_DIM * 3),
            .conv_v = try a.alloc(f32, N_SLOTS * KV_DIM * 3),
            .conv_attn_post = try a.alloc(f32, N_SLOTS * HIDDEN * 3),
            .conv_ffn_post = try a.alloc(f32, N_SLOTS * HIDDEN * 3),
        };
        const total_kv = N_SLOTS * max_ctx * KV_DIM;
        if (kv_mode == .q8) {
            self.k_cache_q8 = try a.alloc(i8, total_kv);
            self.k_cache_sc = try a.alloc(f16, total_kv / 32);
            self.v_cache_q8 = try a.alloc(i8, total_kv);
            self.v_cache_sc = try a.alloc(f16, total_kv / 32);
        } else {
            self.k_cache_f16 = try a.alloc(f16, total_kv);
            self.v_cache_f16 = try a.alloc(f16, total_kv);
        }
        self.logits_pad = try a.alloc(f32, 8 * self.lm_head_rows);
        var n_threads: usize = 8;
        {
            var tb: [32]u8 = undefined;
            if (hrx.getEnvCompat("ZIG_XDNA_THREADS", &tb)) |ts| {
                if (std.fmt.parseInt(usize, ts, 10)) |tv| {
                    n_threads = std.math.clamp(tv, 1, 24);
                } else |_| {}
            }
            if (hrx.getEnvCompat("ZIG_XDNA_INKLING_PROFILE", &tb)) |ps| {
                if (ps.len > 0 and ps[0] == '1') {
                    self.prof_on = true;
                    if (comptime hrx.is_supported) _ = win.QueryPerformanceFrequency(&self.prof_freq);
                }
            }
        }
        self.pool.init(n_threads);
        for (0..8) |si| {
            self.conv_k_snaps[si] = try a.alloc(f32, N_SLOTS * KV_DIM * 3);
            self.conv_v_snaps[si] = try a.alloc(f32, N_SLOTS * KV_DIM * 3);
            self.conv_ap_snaps[si] = try a.alloc(f32, N_SLOTS * HIDDEN * 3);
            self.conv_fp_snaps[si] = try a.alloc(f32, N_SLOTS * HIDDEN * 3);
        }
        self.resetState();
        if (npu_ctx != null and univ_b4_dir != null and !std.mem.eql(u8, univ_b4_dir.?, "cpu")) {
            self.npu = NpuAccel.init(a, npu_ctx.?, univ_b4_dir.?) catch null;
        }

        var nb: [96]u8 = undefined;
        for (0..N_PHYS) |l| {
            const is_swa = ((l + 1) % 6 != 0);
            var lw: PhysLayer = .{
                .is_swa = is_swa,
                .attn_q_clip = sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_q_clip", .{l}) catch unreachable).?),
                .attn_rel_clip = sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_rel_clip", .{l}) catch unreachable).?),
                .attn_rel_bias = sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_rel_bias", .{l}) catch unreachable).?),
                .attn_k_conv = sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_k_conv", .{l}) catch unreachable).?),
                .attn_v_conv = sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_v_conv", .{l}) catch unreachable).?),
                .attn_post_conv = sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_post_conv", .{l}) catch unreachable).?),
                .ffn_post_conv = sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_post_conv", .{l}) catch unreachable).?),
                .ffn_norm = sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm", .{l}) catch unreachable).?),
                .router_f32 = sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.router.f32", .{l}) catch unreachable).?),
                .exp_probs_b = sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.exp_probs_b", .{l}) catch unreachable).?),
                .ffn_res_query = sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_res_query", .{l}) catch unreachable).?),
                .attn_res_query = if (l > 0) sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_res_query", .{l}) catch unreachable).?) else null,
                .attn_norm = if (is_swa) sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_norm", .{l}) catch unreachable).?) else null,
                .attn_q_inp_norm = if (!is_swa) sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_q_inp_norm", .{l}) catch unreachable).?) else null,
                .attn_k_inp_norm = if (!is_swa) sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_k_inp_norm", .{l}) catch unreachable).?) else null,
                .attn_v_inp_norm = if (!is_swa) sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_v_inp_norm", .{l}) catch unreachable).?) else null,
                .attn_k_conv_proj = if (!is_swa) xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_k_conv_proj.q8p", .{l}) catch unreachable).?.data else null,
                .attn_v_conv_proj = if (!is_swa) xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_v_conv_proj.q8p", .{l}) catch unreachable).?.data else null,
                .attn_q = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_q.q8p", .{l}) catch unreachable).?.data,
                .attn_gate = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_gate.q8p", .{l}) catch unreachable).?.data,
                .attn_k = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_k.q8p", .{l}) catch unreachable).?.data,
                .attn_v = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_v.q8p", .{l}) catch unreachable).?.data,
                .attn_output = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_output.q8p", .{l}) catch unreachable).?.data,
                .attn_rel = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_rel.q8p", .{l}) catch unreachable).?.data,
                .attn_sink = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_sink.q8p", .{l}) catch unreachable).?.data,
                .loop_msg_query = null,
                .ctrls = .{ null, null, null, null },
                .exp_gu_q8p = null,
                .exp_dn_q8p = null,
                .exp_rot = null,
                .exp_gu_k0 = null,
                .exp_gu_k1 = null,
                .exp_dn_k0 = null,
                .exp_dn_k1 = null,
                .exp_dn_k2 = null,
            };
            if (l >= CORE_START and l < CORE_END) {
                lw.loop_msg_query = sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.loop_msg_query", .{l}) catch unreachable).?);
                const cnames = [_][]const u8{ "q", "k", "v", "ffn" };
                for (cnames, 0..) |cn, ci| {
                    lw.ctrls[ci] = .{
                        .down = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.loop_{s}_ctrl_down.q8p", .{ l, cn }) catch unreachable).?.data,
                        .gain = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.loop_{s}_ctrl_gain.q8p", .{ l, cn }) catch unreachable).?.data,
                        .forget = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.loop_{s}_ctrl_forget.q8p", .{ l, cn }) catch unreachable).?.data,
                    };
                }
            }
            if (l >= 20) {
                lw.exp_gu_q8p = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.exp_gu.q8p", .{l}) catch unreachable).?.data;
                lw.exp_dn_q8p = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.exp_dn.q8p", .{l}) catch unreachable).?.data;
            } else {
                lw.exp_rot = sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.exp_rot.f32", .{l}) catch unreachable).?);
                lw.exp_gu_k0 = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.exp_gu_k0.iron", .{l}) catch unreachable).?.data;
                lw.exp_gu_k1 = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.exp_gu_k1.q8p", .{l}) catch unreachable).?.data;
                lw.exp_dn_k0 = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.exp_dn_k0.iron", .{l}) catch unreachable).?.data;
                lw.exp_dn_k1 = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.exp_dn_k1.iron", .{l}) catch unreachable).?.data;
                lw.exp_dn_k2 = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.exp_dn_k2.q8p", .{l}) catch unreachable).?.data;
            }
            self.layers[l] = lw;
        }
        return self;
    }

    pub fn deinit(self: *Inkling2Engine) void {
        if (self.npu) |*n| n.deinit();
        self.pool.deinit();
        for (0..8) |si| {
            if (self.conv_k_snaps[si].len > 0) self.a.free(self.conv_k_snaps[si]);
            if (self.conv_v_snaps[si].len > 0) self.a.free(self.conv_v_snaps[si]);
            if (self.conv_ap_snaps[si].len > 0) self.a.free(self.conv_ap_snaps[si]);
            if (self.conv_fp_snaps[si].len > 0) self.a.free(self.conv_fp_snaps[si]);
        }
        if (self.logits_pad.len > 0) self.a.free(self.logits_pad);
        if (self.v_cache_sc.len > 0) self.a.free(self.v_cache_sc);
        if (self.v_cache_q8.len > 0) self.a.free(self.v_cache_q8);
        if (self.k_cache_sc.len > 0) self.a.free(self.k_cache_sc);
        if (self.k_cache_q8.len > 0) self.a.free(self.k_cache_q8);
        if (self.v_cache_f16.len > 0) self.a.free(self.v_cache_f16);
        if (self.k_cache_f16.len > 0) self.a.free(self.k_cache_f16);
        self.a.free(self.conv_k);
        self.a.free(self.conv_v);
        self.a.free(self.conv_attn_post);
        self.a.free(self.conv_ffn_post);
        self.tok.deinit();
        self.xr.close();
        self.a.destroy(self);
    }

    /// Store one token's K/V into the slot cache in either `Q8_32` or `F16` format.
    inline fn storeKvSlot(self: *Inkling2Engine, slot_idx: usize, pos: usize, k_vec: []const f32, v_vec: []const f32) void {
        const kv_slot_off = slot_idx * self.max_ctx * KV_DIM + pos * KV_DIM;
        if (self.kv_mode == .q8) {
            const sc_off = kv_slot_off / 32;
            kv_cache.quantizeF32ToQ8Block32(
                self.k_cache_q8[kv_slot_off .. kv_slot_off + KV_DIM],
                self.k_cache_sc[sc_off .. sc_off + KV_DIM / 32],
                k_vec,
            );
            kv_cache.quantizeF32ToQ8Block32(
                self.v_cache_q8[kv_slot_off .. kv_slot_off + KV_DIM],
                self.v_cache_sc[sc_off .. sc_off + KV_DIM / 32],
                v_vec,
            );
        } else {
            q4.storeF32ToF16(self.k_cache_f16[kv_slot_off .. kv_slot_off + KV_DIM], k_vec);
            q4.storeF32ToF16(self.v_cache_f16[kv_slot_off .. kv_slot_off + KV_DIM], v_vec);
        }
    }

    /// Unbounded-context V16 tiled online-softmax SDPA with virtual sink token (`m_init = 0.0, l_init = 1.0`),
    /// supporting arbitrary `n_kv_ctx` (`8K`/`32K+`) in both `Q8_32` and `F16` modes.
    fn runSdpaParallel(
        pool: *q4.ThreadPool,
        kv_mode: kv_cache.KvQuantMode,
        q_buf: *const [Q_DIM]f32,
        r_buf: *const [REL_DIM]f32,
        sink_buf: *const [N_HEAD]f32,
        rel_bias: []const f32,
        kc_f16: []const f16,
        vc_f16: []const f16,
        kc_q8: []const i8,
        kc_sc: []const f16,
        vc_q8: []const i8,
        vc_sc: []const f16,
        kv_base: usize,
        start_pos: usize,
        n_kv_ctx: usize,
        pos: usize,
        kq_scale: f32,
        out: *[Q_DIM]f32,
    ) void {
        const SdpaCtx = struct {
            kv_mode: kv_cache.KvQuantMode,
            q_buf: *const [Q_DIM]f32,
            r_buf: *const [REL_DIM]f32,
            sink_buf: *const [N_HEAD]f32,
            rel_bias: []const f32,
            kc_f16: []const f16,
            vc_f16: []const f16,
            kc_q8: []const i8,
            kc_sc: []const f16,
            vc_q8: []const i8,
            vc_sc: []const f16,
            kv_base: usize,
            start_pos: usize,
            n_kv_ctx: usize,
            pos: usize,
            kq_scale: f32,
            out: *[Q_DIM]f32,
            fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                const sc_per_head = HD / 32;
                for (h0..h1) |h| {
                    const kvh = h / (N_HEAD / N_KV);
                    const qh = c.q_buf[h * HD .. (h + 1) * HD];
                    const rh = c.r_buf[h * D_REL .. (h + 1) * D_REL];
                    const sink_h = c.sink_buf[h];
                    const oh = c.out[h * HD .. (h + 1) * HD];
                    @memset(oh, 0.0);

                    // Virtual 0-value attention sink at score 0.0: mx_init = 0.0, sum_init = exp(0 - 0) = 1.0
                    var m_run: f32 = 0.0;
                    var l_run: f32 = 1.0;

                    var tb: usize = 0;
                    while (tb < c.n_kv_ctx) : (tb += 16) {
                        const blen = @min(@as(usize, 16), c.n_kv_ctx - tb);
                        var bs: [16]f32 = undefined;
                        var bmax: f32 = -std.math.inf(f32);
                        for (0..blen) |j| {
                            const kp = c.start_pos + tb + j;
                            const koff = c.kv_base + kp * KV_DIM + kvh * HD;
                            const k_dot: f32 = if (c.kv_mode == .q8)
                                kv_cache.dotF32Q8_32(qh, c.kc_q8[koff .. koff + HD], c.kc_sc[koff / 32 ..][0..sc_per_head])
                            else
                                q4.dotF32F16(qh, c.kc_f16[koff .. koff + HD]);
                            const dist = c.pos - kp;
                            const rel_b: f32 = if (dist < REL_EXTENT) q4.dotF32(c.rel_bias[dist * D_REL .. (dist + 1) * D_REL], rh) else 0.0;
                            const s = k_dot * c.kq_scale + rel_b - sink_h;
                            bs[j] = s;
                            if (s > bmax) bmax = s;
                        }
                        const m_new = @max(m_run, bmax);
                        if (m_new > m_run) {
                            const alpha = @exp(m_run - m_new);
                            const av: V16 = @splat(alpha);
                            l_run *= alpha;
                            var d: usize = 0;
                            while (d < HD) : (d += 16) {
                                oh[d..][0..16].* = @as(V16, oh[d..][0..16].*) * av;
                            }
                            m_run = m_new;
                        }
                        for (0..blen) |j| {
                            const p = @exp(bs[j] - m_run);
                            l_run += p;
                            const voff = c.kv_base + (c.start_pos + tb + j) * KV_DIM + kvh * HD;
                            if (c.kv_mode == .q8) {
                                kv_cache.axpyQ8_32Batch(1, .{p}, c.vc_q8[voff .. voff + HD], c.vc_sc[voff / 32 ..][0..sc_per_head], .{oh});
                            } else {
                                q4.axpyF16Batch(1, .{oh}, .{p}, c.vc_f16[voff .. voff + HD]);
                            }
                        }
                    }

                    const inv_l: V16 = @splat(1.0 / l_run);
                    var d: usize = 0;
                    while (d < HD) : (d += 16) {
                        oh[d..][0..16].* = @as(V16, oh[d..][0..16].*) * inv_l;
                    }
                }
            }
        };
        const sctx = SdpaCtx{
            .kv_mode = kv_mode,
            .q_buf = q_buf,
            .r_buf = r_buf,
            .sink_buf = sink_buf,
            .rel_bias = rel_bias,
            .kc_f16 = kc_f16,
            .vc_f16 = vc_f16,
            .kc_q8 = kc_q8,
            .kc_sc = kc_sc,
            .vc_q8 = vc_q8,
            .vc_sc = vc_sc,
            .kv_base = kv_base,
            .start_pos = start_pos,
            .n_kv_ctx = n_kv_ctx,
            .pos = pos,
            .kq_scale = kq_scale,
            .out = out,
        };
        pool.parallelForStep(N_HEAD, 2, SdpaCtx.run, @ptrCast(&sctx));
    }

    pub fn resetState(self: *Inkling2Engine) void {
        @memset(self.conv_k, 0.0);
        @memset(self.conv_v, 0.0);
        @memset(self.conv_attn_post, 0.0);
        @memset(self.conv_ffn_post, 0.0);
    }

    pub fn rollbackConv(self: *Inkling2Engine, n_keep: usize) void {
        std.debug.assert(n_keep >= 1 and n_keep <= 8);
        const idx = n_keep - 1;
        @memcpy(self.conv_k, self.conv_k_snaps[idx]);
        @memcpy(self.conv_v, self.conv_v_snaps[idx]);
        @memcpy(self.conv_attn_post, self.conv_ap_snaps[idx]);
        @memcpy(self.conv_ffn_post, self.conv_fp_snaps[idx]);
    }

    pub fn embedTokenNormed(self: *const Inkling2Engine, tok_id: u32, out: *[HIDDEN]f32) void {
        const emb_row = self.emb_f16[tok_id * HIDDEN .. (tok_id + 1) * HIDDEN];
        for (0..HIDDEN) |i| out[i] = @floatCast(emb_row[i]);
        q4.rmsNorm(out, out, self.emb_norm, self.rms_eps);
    }

    pub fn embedTokenRaw(self: *const Inkling2Engine, tok_id: u32, out: *[HIDDEN]f32) void {
        const emb_row = self.emb_f16[tok_id * HIDDEN .. (tok_id + 1) * HIDDEN];
        for (0..HIDDEN) |i| out[i] = @floatCast(emb_row[i]);
    }

    fn applyControl(self: *Inkling2Engine, cur: *const [HIDDEN]f32, msg: *const [HIDDEN]f32, cw: CtrlWeights, out: *[HIDDEN]f32) void {
        _ = self;
        var gate_in: [2 * HIDDEN]f32 = undefined;
        rmsNormNoGamma(gate_in[0..HIDDEN], cur, 1e-6);
        rmsNormNoGamma(gate_in[HIDDEN .. 2 * HIDDEN], msg, 1e-6);
        var h: [GATE_RANK]f32 = undefined;
        matvecQ8Planar(cw.down, &gate_in, &h, GATE_RANK, 2 * HIDDEN);
        var gain: [HIDDEN]f32 = undefined;
        var forget: [HIDDEN]f32 = undefined;
        matvecQ8Planar(cw.gain, &h, &gain, HIDDEN, GATE_RANK);
        matvecQ8Planar(cw.forget, &h, &forget, HIDDEN, GATE_RANK);
        var i: usize = 0;
        while (i < HIDDEN) : (i += 16) {
            const g = tanhVec16(gain[i..][0..16].*);
            const f = tanhVec16(forget[i..][0..16].*);
            const c: V16 = cur[i..][0..16].*;
            const m: V16 = msg[i..][0..16].*;
            out[i..][0..16].* = (@as(V16, @splat(1.0)) - f) * c + g * m;
        }
    }

    fn applyControlPool(self: *Inkling2Engine, cur: *const [HIDDEN]f32, msg: *const [HIDDEN]f32, cw: CtrlWeights, out: *[HIDDEN]f32) void {
        var gate_in: [2 * HIDDEN]f32 = undefined;
        rmsNormNoGamma(gate_in[0..HIDDEN], cur, 1e-6);
        rmsNormNoGamma(gate_in[HIDDEN .. 2 * HIDDEN], msg, 1e-6);
        var h: [GATE_RANK]f32 = undefined;
        matvecQ8Planar(cw.down, &gate_in, &h, GATE_RANK, 2 * HIDDEN);
        var hq: [GATE_RANK]i8 = undefined;
        var hd: [GATE_RANK / 32]f32 = undefined;
        var hz: [GATE_RANK / 32]f32 = undefined;
        const href = q4.quantizeXQ8(&h, &hq, &hd, &hz);
        var gain: [HIDDEN]f32 = undefined;
        var forget: [HIDDEN]f32 = undefined;
        const Ctx = struct {
            wg: []const u8,
            wf: []const u8,
            href: q4.QuantXQ8Ref,
            go: *[HIDDEN]f32,
            fo: *[HIDDEN]f32,
            fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                var r = r0;
                while (r < r1) : (r += 4) {
                    if (r < HIDDEN) {
                        const res = q4.dotQ8Planar4xB(1, GATE_RANK, c.wg, HIDDEN, r, .{c.href});
                        for (0..4) |k| c.go[r + k] = res[k][0];
                    } else {
                        const rr = r - HIDDEN;
                        const res = q4.dotQ8Planar4xB(1, GATE_RANK, c.wf, HIDDEN, rr, .{c.href});
                        for (0..4) |k| c.fo[rr + k] = res[k][0];
                    }
                }
            }
        };
        const ctx = Ctx{ .wg = cw.gain, .wf = cw.forget, .href = href, .go = &gain, .fo = &forget };
        self.pool.parallelFor(2 * HIDDEN, Ctx.run, @ptrCast(&ctx));
        var i: usize = 0;
        while (i < HIDDEN) : (i += 16) {
            const g = tanhVec16(gain[i..][0..16].*);
            const f = tanhVec16(forget[i..][0..16].*);
            const c: V16 = cur[i..][0..16].*;
            const m: V16 = msg[i..][0..16].*;
            out[i..][0..16].* = (@as(V16, @splat(1.0)) - f) * c + g * m;
        }
    }

    fn applyControlBatch(
        self: *Inkling2Engine,
        comptime B: usize,
        cur_in: *const [B][HIDDEN]f32,
        msg_in: *const [B][HIDDEN]f32,
        cw: CtrlWeights,
        out: *[B][HIDDEN]f32,
    ) void {
        var gate_in: [B][2 * HIDDEN]f32 = undefined;
        var gq_b: [B][2 * HIDDEN]i8 = undefined;
        var gq_d: [B][(2 * HIDDEN) / 32]f32 = undefined;
        var gq_z: [B][(2 * HIDDEN) / 32]f32 = undefined;
        var gq: [B]q4.QuantXQ8Ref = undefined;
        for (0..B) |t| {
            rmsNormNoGamma(gate_in[t][0..HIDDEN], &cur_in[t], 1e-6);
            rmsNormNoGamma(gate_in[t][HIDDEN .. 2 * HIDDEN], &msg_in[t], 1e-6);
            gq[t] = q4.quantizeXQ8(&gate_in[t], &gq_b[t], &gq_d[t], &gq_z[t]);
        }
        var h: [B][GATE_RANK]f32 = undefined;
        {
            const DownCtx = struct {
                w: []const u8,
                gq: [B]q4.QuantXQ8Ref,
                ho: *[B][GATE_RANK]f32,
                fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    var r = r0;
                    while (r < r1) : (r += 4) {
                        const res = q4.dotQ8Planar4xB(B, 2 * HIDDEN, c.w, GATE_RANK, r, c.gq);
                        inline for (0..4) |k| inline for (0..B) |t| { c.ho[t][r + k] = res[k][t]; };
                    }
                }
            };
            const dctx = DownCtx{ .w = cw.down, .gq = gq, .ho = &h };
            self.pool.parallelFor(GATE_RANK, DownCtx.run, @ptrCast(&dctx));
        }
        var hq_b: [B][GATE_RANK]i8 = undefined;
        var hq_d: [B][GATE_RANK / 32]f32 = undefined;
        var hq_z: [B][GATE_RANK / 32]f32 = undefined;
        var hq: [B]q4.QuantXQ8Ref = undefined;
        inline for (0..B) |t| {
            hq[t] = q4.quantizeXQ8(&h[t], &hq_b[t], &hq_d[t], &hq_z[t]);
        }
        var gain: [B][HIDDEN]f32 = undefined;
        var forget: [B][HIDDEN]f32 = undefined;
        {
            const GfCtx = struct {
                wg: []const u8,
                wf: []const u8,
                hq: [B]q4.QuantXQ8Ref,
                go: *[B][HIDDEN]f32,
                fo: *[B][HIDDEN]f32,
                fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    var r = r0;
                    while (r < r1) : (r += 4) {
                        if (r < HIDDEN) {
                            const res = q4.dotQ8Planar4xB(B, GATE_RANK, c.wg, HIDDEN, r, c.hq);
                            inline for (0..4) |k| inline for (0..B) |t| { c.go[t][r + k] = res[k][t]; };
                        } else {
                            const rr = r - HIDDEN;
                            const res = q4.dotQ8Planar4xB(B, GATE_RANK, c.wf, HIDDEN, rr, c.hq);
                            inline for (0..4) |k| inline for (0..B) |t| { c.fo[t][rr + k] = res[k][t]; };
                        }
                    }
                }
            };
            const gfctx = GfCtx{ .wg = cw.gain, .wf = cw.forget, .hq = hq, .go = &gain, .fo = &forget };
            self.pool.parallelFor(2 * HIDDEN, GfCtx.run, @ptrCast(&gfctx));
        }
        for (0..B) |t| {
            var i: usize = 0;
            while (i < HIDDEN) : (i += 16) {
                const g = tanhVec16(gain[t][i..][0..16].*);
                const f = tanhVec16(forget[t][i..][0..16].*);
                const c: V16 = cur_in[t][i..][0..16].*;
                const m: V16 = msg_in[t][i..][0..16].*;
                out[t][i..][0..16].* = (@as(V16, @splat(1.0)) - f) * c + g * m;
            }
        }
    }

    fn runLayerVisit(
        self: *Inkling2Engine,
        slot_idx: usize,
        phys_idx: usize,
        pos: usize,
        cur: *[HIDDEN]f32,
        blocks: *[16][HIDDEN]f32,
        n_blocks: *usize,
        messages: ?*const [4][HIDDEN]f32,
    ) void {
        const lw = &self.layers[phys_idx];
        const inpSA = cur.*;

        var inputs: [3][HIDDEN]f32 = .{ cur.*, cur.*, cur.* };
        if (lw.attn_res_query) |arq| {
            const n_q: usize = if (lw.is_swa) 1 else 3;
            mixDepth(blocks[0..n_blocks.*], cur, arq, n_q, self.rms_eps, inputs[0..n_q]);
            if (lw.is_swa) {
                inputs[1] = inputs[0];
                inputs[2] = inputs[0];
            }
        }
        if (messages) |msgs| {
            const t_c0 = if (self.prof_on) nowUs(self.prof_freq) else 0.0;
            const Ctrl3Ctx = struct {
                eng: *Inkling2Engine,
                ins: *[3][HIDDEN]f32,
                msgs: *const [4][HIDDEN]f32,
                ctrls: *const [4]?CtrlWeights,
                fn run(j0: usize, j1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (j0..j1) |j| {
                        var tmp: [HIDDEN]f32 = undefined;
                        c.eng.applyControl(&c.ins[j], &c.msgs[j], c.ctrls[j].?, &tmp);
                        c.ins[j] = tmp;
                    }
                }
            };
            const c3 = Ctrl3Ctx{ .eng = self, .ins = &inputs, .msgs = msgs, .ctrls = &lw.ctrls };
            self.pool.parallelForStep(3, 1, Ctrl3Ctx.run, @ptrCast(&c3));
            if (self.prof_on) self.us_ctrl += (nowUs(self.prof_freq) - t_c0);
        }
        if (lw.is_swa and messages != null) {
            for (0..3) |j| {
                var tmp: [HIDDEN]f32 = undefined;
                q4.rmsNorm(&tmp, &inputs[j], lw.attn_norm.?, self.rms_eps);
                inputs[j] = tmp;
            }
        } else if (lw.is_swa) {
            var tmp: [HIDDEN]f32 = undefined;
            q4.rmsNorm(&tmp, &inputs[0], lw.attn_norm.?, self.rms_eps);
            inputs[0] = tmp;
            inputs[1] = tmp;
            inputs[2] = tmp;
        } else {
            var t0: [HIDDEN]f32 = undefined;
            var t1: [HIDDEN]f32 = undefined;
            var t2: [HIDDEN]f32 = undefined;
            q4.rmsNorm(&t0, &inputs[0], lw.attn_q_inp_norm.?, self.rms_eps);
            q4.rmsNorm(&t1, &inputs[1], lw.attn_k_inp_norm.?, self.rms_eps);
            q4.rmsNorm(&t2, &inputs[2], lw.attn_v_inp_norm.?, self.rms_eps);
            inputs[0] = t0;
            inputs[1] = t1;
            inputs[2] = t2;
        }

        var q_buf: [Q_DIM]f32 = undefined;
        var k_raw: [KV_DIM]f32 = undefined;
        var v_raw: [KV_DIM]f32 = undefined;
        var r_buf: [REL_DIM]f32 = undefined;
        var sink_buf: [N_HEAD]f32 = undefined;
        var gate_buf: [Q_DIM]f32 = undefined;

        const t_p0 = if (self.prof_on) nowUs(self.prof_freq) else 0.0;
        {
            const nb = HIDDEN / 32;
            var q0_b: [HIDDEN]i8 = undefined;
            var q0_d: [nb]f32 = undefined;
            var q0_z: [nb]f32 = undefined;
            const q0 = q4.quantizeXQ8(&inputs[0], &q0_b, &q0_d, &q0_z);
            var q1_b: [HIDDEN]i8 = undefined;
            var q1_d: [nb]f32 = undefined;
            var q1_z: [nb]f32 = undefined;
            var q2_b: [HIDDEN]i8 = undefined;
            var q2_d: [nb]f32 = undefined;
            var q2_z: [nb]f32 = undefined;
            const same_qkv = (lw.is_swa and messages == null);
            const q1 = if (same_qkv) q0 else q4.quantizeXQ8(&inputs[1], &q1_b, &q1_d, &q1_z);
            const q2 = if (same_qkv) q0 else q4.quantizeXQ8(&inputs[2], &q2_b, &q2_d, &q2_z);

            const QkvFusedCtx = struct {
                wq: []const u8,
                wg: []const u8,
                wk: []const u8,
                wv: []const u8,
                wr: []const u8,
                q0: q4.QuantXQ8Ref,
                q1: q4.QuantXQ8Ref,
                q2: q4.QuantXQ8Ref,
                qo: *[Q_DIM]f32,
                go: *[Q_DIM]f32,
                ko: *[KV_DIM]f32,
                vo: *[KV_DIM]f32,
                ro: *[REL_DIM]f32,
                fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    var r = r0;
                    while (r < r1) : (r += 4) {
                        if (r < Q_DIM) {
                            const res = q4.dotQ8Planar4xB(1, HIDDEN, c.wq, Q_DIM, r, .{c.q0});
                            for (0..4) |k| c.qo[r + k] = res[k][0];
                        } else if (r < 2 * Q_DIM) {
                            const rr = r - Q_DIM;
                            const res = q4.dotQ8Planar4xB(1, HIDDEN, c.wg, Q_DIM, rr, .{c.q0});
                            for (0..4) |k| c.go[rr + k] = res[k][0];
                        } else if (r < 2 * Q_DIM + KV_DIM) {
                            const rr = r - 2 * Q_DIM;
                            const res = q4.dotQ8Planar4xB(1, HIDDEN, c.wk, KV_DIM, rr, .{c.q1});
                            for (0..4) |k| c.ko[rr + k] = res[k][0];
                        } else if (r < 2 * Q_DIM + 2 * KV_DIM) {
                            const rr = r - (2 * Q_DIM + KV_DIM);
                            const res = q4.dotQ8Planar4xB(1, HIDDEN, c.wv, KV_DIM, rr, .{c.q2});
                            for (0..4) |k| c.vo[rr + k] = res[k][0];
                        } else {
                            const rr = r - (2 * Q_DIM + 2 * KV_DIM);
                            const res = q4.dotQ8Planar4xB(1, HIDDEN, c.wr, REL_DIM, rr, .{c.q0});
                            for (0..4) |k| c.ro[rr + k] = res[k][0];
                        }
                    }
                }
            };
            const qctx = QkvFusedCtx{
                .wq = lw.attn_q, .wg = lw.attn_gate, .wk = lw.attn_k, .wv = lw.attn_v, .wr = lw.attn_rel,
                .q0 = q0, .q1 = q1, .q2 = q2,
                .qo = &q_buf, .go = &gate_buf, .ko = &k_raw, .vo = &v_raw, .ro = &r_buf,
            };
            self.pool.parallelFor(2 * Q_DIM + 2 * KV_DIM + REL_DIM, QkvFusedCtx.run, @ptrCast(&qctx));
            matvecQ8PlanarPreQuant(lw.attn_sink, q0, &sink_buf, N_HEAD, HIDDEN);
            if (!lw.is_swa) {
                // k_dyn/v_dyn computed below using q1/q2? Wait: k_dyn/v_dyn are outside this block, compute here!
            }
        }
        var k_dyn: [32]f32 = undefined;
        var v_dyn: [32]f32 = undefined;
        if (!lw.is_swa) {
            matvecQ8Planar(lw.attn_k_conv_proj.?, &inputs[1], &k_dyn, 32, HIDDEN);
            matvecQ8Planar(lw.attn_v_conv_proj.?, &inputs[2], &v_dyn, 32, HIDDEN);
        }
        const t_p1 = if (self.prof_on) nowUs(self.prof_freq) else 0.0;
        if (self.prof_on) self.us_qkv += (t_p1 - t_p0);

        var k_buf: [KV_DIM]f32 = undefined;
        var v_buf: [KV_DIM]f32 = undefined;
        convolve1d(&k_raw, lw.attn_k_conv, if (lw.is_swa) null else &k_dyn, N_KV, self.conv_k[slot_idx * KV_DIM * 3 .. (slot_idx + 1) * KV_DIM * 3], &k_buf);
        convolve1d(&v_raw, lw.attn_v_conv, if (lw.is_swa) null else &v_dyn, N_KV, self.conv_v[slot_idx * KV_DIM * 3 .. (slot_idx + 1) * KV_DIM * 3], &v_buf);

        const tau: f32 = if (!lw.is_swa) 1.0 + LOG_ALPHA * @log(@max(@as(f32, 1.0), (@as(f32, @floatFromInt(pos + 1))) / LOG_FLOOR)) else 1.0;
        for (0..N_HEAD) |h| {
            clipVec(q_buf[h * HD .. (h + 1) * HD], lw.attn_q_clip[h * HD .. (h + 1) * HD], QK_CLIP);
            clipVec(r_buf[h * D_REL .. (h + 1) * D_REL], lw.attn_rel_clip[h * D_REL .. (h + 1) * D_REL], REL_CLIP);
            if (!lw.is_swa) {
                for (q_buf[h * HD .. (h + 1) * HD]) |*x| x.* *= tau;
                for (r_buf[h * D_REL .. (h + 1) * D_REL]) |*x| x.* *= tau;
            }
        }
        for (0..N_KV) |kvh| {
            clipVec(k_buf[kvh * HD .. (kvh + 1) * HD], null, QK_CLIP);
            rmsNormNoGamma(v_buf[kvh * HD .. (kvh + 1) * HD], v_buf[kvh * HD .. (kvh + 1) * HD], self.rms_eps);
        }

        // Store K/V into slot cache
        self.storeKvSlot(slot_idx, pos, &k_buf, &v_buf);

        // Attention over [start_pos .. pos] (parallelized across 24 heads)
        const start_pos: usize = if (lw.is_swa and pos >= SWA_WIN) pos - SWA_WIN + 1 else 0;
        const n_kv_ctx = pos - start_pos + 1;
        const kq_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));
        var attn_out_heads: [Q_DIM]f32 = undefined;
        runSdpaParallel(
            &self.pool,
            self.kv_mode,
            &q_buf,
            &r_buf,
            &sink_buf,
            lw.attn_rel_bias,
            self.k_cache_f16,
            self.v_cache_f16,
            self.k_cache_q8,
            self.k_cache_sc,
            self.v_cache_q8,
            self.v_cache_sc,
            slot_idx * self.max_ctx * KV_DIM,
            start_pos,
            n_kv_ctx,
            pos,
            kq_scale,
            &attn_out_heads,
        );
        const t_p2 = if (self.prof_on) nowUs(self.prof_freq) else 0.0;
        if (self.prof_on) self.us_attn += (t_p2 - t_p1);

        for (0..Q_DIM) |i| attn_out_heads[i] *= sigmoid(gate_buf[i]);
        var attn_proj: [HIDDEN]f32 = undefined;
        matvecQ8PlanarPool(&self.pool, lw.attn_output, &attn_out_heads, &attn_proj, HIDDEN, Q_DIM);
        const t_p3 = if (self.prof_on) nowUs(self.prof_freq) else 0.0;
        if (self.prof_on) self.us_out += (t_p3 - t_p2);
        var attn_conv_out: [HIDDEN]f32 = undefined;
        convolve1d(&attn_proj, lw.attn_post_conv, null, 0, self.conv_attn_post[slot_idx * HIDDEN * 3 .. (slot_idx + 1) * HIDDEN * 3], &attn_conv_out);

        if (phys_idx % ATTN_RES_BLOCK == 0) {
            blocks[n_blocks.*] = inpSA;
            n_blocks.* += 1;
            cur.* = attn_conv_out;
        } else {
            for (0..HIDDEN) |i| cur[i] = inpSA[i] + attn_conv_out[i];
        }
        const ffn_inp = cur.*;

        var ffn_mixed: [1][HIDDEN]f32 = undefined;
        mixDepth(blocks[0..n_blocks.*], cur, lw.ffn_res_query, 1, self.rms_eps, &ffn_mixed);
        if (messages) |msgs| {
            const t_c0 = if (self.prof_on) nowUs(self.prof_freq) else 0.0;
            self.applyControlPool(&ffn_mixed[0], &msgs[3], lw.ctrls[3].?, cur);
            if (self.prof_on) self.us_ctrl += (nowUs(self.prof_freq) - t_c0);
        } else {
            cur.* = ffn_mixed[0];
        }
        var ffn_normed: [HIDDEN]f32 = undefined;
        q4.rmsNorm(&ffn_normed, cur, lw.ffn_norm, self.rms_eps);

        const t_p4 = if (self.prof_on) nowUs(self.prof_freq) else 0.0;
        if (self.prof_on) self.us_misc += (t_p4 - t_p3);
        // Exact F32 Router (128 experts, top-8 sigmoid + bias) — parallelized across 128 experts
        var r_probs: [N_EXP]f32 = undefined;
        var r_scores: [N_EXP]f32 = undefined;
        {
            const RtrCtx = struct {
                w: []const u8,
                _pad: usize = 0,
                wf: []const f32,
                eb: []const f32,
                x: *const [HIDDEN]f32,
                rp: *[N_EXP]f32,
                rs: *[N_EXP]f32,
                fn run(e0: usize, e1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (e0..e1) |e| {
                        const p = sigmoid(q4.dotF32(c.wf[e * HIDDEN .. (e + 1) * HIDDEN], c.x));
                        c.rp[e] = p;
                        c.rs[e] = p + c.eb[e];
                    }
                }
            };
            const rctx = RtrCtx{ .w = &.{}, .wf = lw.router_f32, .eb = lw.exp_probs_b, .x = &ffn_normed, .rp = &r_probs, .rs = &r_scores };
            self.pool.parallelForStep(N_EXP, 16, RtrCtx.run, @ptrCast(&rctx));
        }
        var top_idx: [TOP_K]usize = undefined;
        var top_w: [TOP_K]f32 = undefined;
        var w_sum: f32 = 0.0;
        for (0..TOP_K) |k| {
            var best_e: usize = 0;
            var best_s: f32 = -std.math.inf(f32);
            for (0..N_EXP) |e| {
                if (r_scores[e] > best_s) {
                    best_s = r_scores[e];
                    best_e = e;
                }
            }
            top_idx[k] = best_e;
            r_scores[best_e] = -std.math.inf(f32);
            top_w[k] = r_probs[best_e];
            w_sum += top_w[k];
        }
        const w_inv = ROUTE_SCALE / (w_sum + 1e-20);
        for (0..TOP_K) |k| top_w[k] *= w_inv;
        const t_p5 = if (self.prof_on) nowUs(self.prof_freq) else 0.0;
        if (self.prof_on) self.us_router += (t_p5 - t_p4);

        var moe_sum: [HIDDEN]f32 = @splat(0.0);
        var exp_outs: [TOP_K][HIDDEN]f32 = undefined;
        if (phys_idx >= 20) {
            var fnm_q8: [HIDDEN]i8 = undefined;
            var fnm_dx: [HIDDEN / 32]f32 = undefined;
            var fnm_b: [HIDDEN / 32]f32 = undefined;
            const fnm_ref = q4.quantizeXQ8(&ffn_normed, &fnm_q8, &fnm_dx, &fnm_b);
            const Ctx = struct {
                gu: []const u8,
                dn: []const u8,
                x_ref: q4.QuantXQ8Ref,
                tids: *const [TOP_K]usize,
                outs: *[TOP_K][HIDDEN]f32,
                fn run(k0: usize, k1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const gu_stride = (2 * EXP_FF) * (HIDDEN / 32) * 34;
                    const dn_stride = HIDDEN * (EXP_FF / 32) * 34;
                    for (k0..k1) |k| {
                        const eid = c.tids[k];
                        var gu_out: [2 * EXP_FF]f32 = undefined;
                        matvecQ8PlanarPreQuant(c.gu[eid * gu_stride .. (eid + 1) * gu_stride], c.x_ref, &gu_out, 2 * EXP_FF, HIDDEN);
                        var act: [EXP_FF]f32 = undefined;
                        var i: usize = 0;
                        while (i < EXP_FF) : (i += 16) {
                            act[i..][0..16].* = situVec16(gu_out[i..][0..16].*, gu_out[EXP_FF + i ..][0..16].*);
                        }
                        matvecQ8Planar(c.dn[eid * dn_stride .. (eid + 1) * dn_stride], &act, &c.outs[k], HIDDEN, EXP_FF);
                    }
                }
            };
            const ctx = Ctx{ .gu = lw.exp_gu_q8p.?, .dn = lw.exp_dn_q8p.?, .x_ref = fnm_ref, .tids = &top_idx, .outs = &exp_outs };
            self.pool.parallelForStep(TOP_K, 1, Ctx.run, @ptrCast(&ctx));
            for (0..TOP_K) |k| {
                for (0..HIDDEN) |i| moe_sum[i] += top_w[k] * exp_outs[k][i];
            }
        } else {
            const rot = lw.exp_rot.?;
            const su_gu = rot[0..HIDDEN];
            const sv_gu = rot[HIDDEN .. HIDDEN + 2 * EXP_FF];
            const su_dn = rot[HIDDEN + 2 * EXP_FF .. HIDDEN + 2 * EXP_FF + EXP_FF];
            const sv_dn = rot[HIDDEN + 2 * EXP_FF + EXP_FF ..];

            var x_rot: [HIDDEN]f32 = undefined;
            for (0..HIDDEN) |i| x_rot[i] = ffn_normed[i] * su_gu[i];
            var cb: usize = 0;
            while (cb < HIDDEN) : (cb += 128) q4.fwht128(x_rot[cb..][0..128]);

            const gu_k0_sb = iron.matrixBytes(2 * EXP_FF, 2048);
            const gu_k1_sb = (2 * EXP_FF) * (256 / 32) * 34;

            if (self.npu) |*npu| {
                // Pack 4 experts (4 x 2304 = 9216 rows x 2048) into bo_a and x_rot[0..2048] into bo_b (batch=1)
                for (0..4) |k| {
                    const eid = top_idx[k];
                    @memcpy(npu.bo_a.bytes()[k * gu_k0_sb .. (k + 1) * gu_k0_sb], lw.exp_gu_k0.?[eid * gu_k0_sb .. (eid + 1) * gu_k0_sb]);
                }
                const b_i32: [*]i32 = @ptrCast(@alignCast(npu.bo_b.ptr));
                @memset(b_i32[0..B4_SLOT_I32], 0);
                b_i32[0] = 2048;
                b_i32[1] = 8;
                b_i32[2] = (9216 / 32) / 8;
                b_i32[3] = 1;
                const x_u16: [*]u16 = @ptrCast(@alignCast(b_i32 + 16));
                for (0..2048) |i| x_u16[i] = iron.f32ToBf16(x_rot[i]);
                npu.bo_a.flush() catch {};
                npu.bo_b.flush() catch {};
                const refs = [3]hrx.BufferRef{ npu.bo_a.ref(), npu.bo_b.ref(), npu.bo_c.ref() };
                npu.ctx.recordDispatch(&npu.exe_9k, &refs) catch {};
                npu.ctx.flush() catch {};

                var gu_tails_03: [4][2 * EXP_FF]f32 = undefined;
                const ConcCtx = struct {
                    lw: *const PhysLayer,
                    x_rot: *const [HIDDEN]f32,
                    sv_gu: []const f32,
                    su_dn: []const f32,
                    sv_dn: []const f32,
                    tids: *const [TOP_K]usize,
                    tails: *[4][2 * EXP_FF]f32,
                    outs: *[TOP_K][HIDDEN]f32,
                    fn run(k0: usize, k1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        const g0_sb = iron.matrixBytes(2 * EXP_FF, 2048);
                        const g1_sb = (2 * EXP_FF) * (256 / 32) * 34;
                        const d0_sb = iron.matrixBytes(HIDDEN, 512);
                        const d2_sb = HIDDEN * (128 / 32) * 34;
                        for (k0..k1) |k| {
                            const eid = c.tids[k];
                            if (k < 4) {
                                matvecQ8Planar(c.lw.exp_gu_k1.?[eid * g1_sb .. (eid + 1) * g1_sb], c.x_rot[2048..2304], &c.tails[k], 2 * EXP_FF, 256);
                            } else {
                                var gu_out: [2 * EXP_FF]f32 = undefined;
                                var gu_tail: [2 * EXP_FF]f32 = undefined;
                                matvecIronVnni(c.lw.exp_gu_k0.?[eid * g0_sb .. (eid + 1) * g0_sb], c.x_rot[0..2048], &gu_out, 2 * EXP_FF, 2048, 8);
                                matvecQ8Planar(c.lw.exp_gu_k1.?[eid * g1_sb .. (eid + 1) * g1_sb], c.x_rot[2048..2304], &gu_tail, 2 * EXP_FF, 256);
                                for (0..2 * EXP_FF) |i| gu_out[i] += gu_tail[i];
                                var rb_i: usize = 0;
                                while (rb_i < 2 * EXP_FF) : (rb_i += 128) q4.fwht128(gu_out[rb_i..][0..128]);
                                for (0..2 * EXP_FF) |i| gu_out[i] *= c.sv_gu[i];
                                var act: [EXP_FF]f32 = undefined;
                                for (0..EXP_FF) |i| act[i] = situElem(gu_out[i], gu_out[EXP_FF + i]) * c.su_dn[i];
                                var cb2: usize = 0;
                                while (cb2 < EXP_FF) : (cb2 += 128) q4.fwht128(act[cb2..][0..128]);
                                var dn_out: [HIDDEN]f32 = undefined;
                                var dn_t1: [HIDDEN]f32 = undefined;
                                var dn_t2: [HIDDEN]f32 = undefined;
                                matvecIronVnni(c.lw.exp_dn_k0.?[eid * d0_sb .. (eid + 1) * d0_sb], act[0..512], &dn_out, HIDDEN, 512, 32);
                                matvecIronVnni(c.lw.exp_dn_k1.?[eid * d0_sb .. (eid + 1) * d0_sb], act[512..1024], &dn_t1, HIDDEN, 512, 32);
                                matvecQ8Planar(c.lw.exp_dn_k2.?[eid * d2_sb .. (eid + 1) * d2_sb], act[1024..1152], &dn_t2, HIDDEN, 128);
                                for (0..HIDDEN) |i| dn_out[i] += dn_t1[i] + dn_t2[i];
                                rb_i = 0;
                                while (rb_i < HIDDEN) : (rb_i += 128) q4.fwht128(dn_out[rb_i..][0..128]);
                                for (0..HIDDEN) |i| c.outs[k][i] = dn_out[i] * c.sv_dn[i];
                            }
                        }
                    }
                };
                const cctx = ConcCtx{ .lw = lw, .x_rot = &x_rot, .sv_gu = sv_gu, .su_dn = su_dn, .sv_dn = sv_dn, .tids = &top_idx, .tails = &gu_tails_03, .outs = &exp_outs };
                self.pool.parallelForStep(TOP_K, 1, ConcCtx.run, @ptrCast(&cctx));

                npu.ctx.synchronize() catch {};
                npu.bo_c.invalidate() catch {};

                const Finish03Ctx = struct {
                    lw: *const PhysLayer,
                    y_u16: [*]const u16,
                    sv_gu: []const f32,
                    su_dn: []const f32,
                    sv_dn: []const f32,
                    tids: *const [TOP_K]usize,
                    tails: *const [4][2 * EXP_FF]f32,
                    outs: *[TOP_K][HIDDEN]f32,
                    fn run(k0: usize, k1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        const d0_sb = iron.matrixBytes(HIDDEN, 512);
                        const d2_sb = HIDDEN * (128 / 32) * 34;
                        for (k0..k1) |k| {
                            const eid = c.tids[k];
                            var gu_out: [2 * EXP_FF]f32 = undefined;
                            const row_base = k * (2 * EXP_FF);
                            for (0..2 * EXP_FF) |i| {
                                const row = row_base + i;
                                gu_out[i] = iron.bf16ToF32(c.y_u16[(row / 8) * C4_SLOT_BF16 + (row % 8)]) + c.tails[k][i];
                            }
                            var rb_i: usize = 0;
                            while (rb_i < 2 * EXP_FF) : (rb_i += 128) q4.fwht128(gu_out[rb_i..][0..128]);
                            for (0..2 * EXP_FF) |i| gu_out[i] *= c.sv_gu[i];
                            var act: [EXP_FF]f32 = undefined;
                            for (0..EXP_FF) |i| act[i] = situElem(gu_out[i], gu_out[EXP_FF + i]) * c.su_dn[i];
                            var cb2: usize = 0;
                            while (cb2 < EXP_FF) : (cb2 += 128) q4.fwht128(act[cb2..][0..128]);
                            var dn_out: [HIDDEN]f32 = undefined;
                            var dn_t1: [HIDDEN]f32 = undefined;
                            var dn_t2: [HIDDEN]f32 = undefined;
                            matvecIronVnni(c.lw.exp_dn_k0.?[eid * d0_sb .. (eid + 1) * d0_sb], act[0..512], &dn_out, HIDDEN, 512, 32);
                            matvecIronVnni(c.lw.exp_dn_k1.?[eid * d0_sb .. (eid + 1) * d0_sb], act[512..1024], &dn_t1, HIDDEN, 512, 32);
                            matvecQ8Planar(c.lw.exp_dn_k2.?[eid * d2_sb .. (eid + 1) * d2_sb], act[1024..1152], &dn_t2, HIDDEN, 128);
                            for (0..HIDDEN) |i| dn_out[i] += dn_t1[i] + dn_t2[i];
                            rb_i = 0;
                            while (rb_i < HIDDEN) : (rb_i += 128) q4.fwht128(dn_out[rb_i..][0..128]);
                            for (0..HIDDEN) |i| c.outs[k][i] = dn_out[i] * c.sv_dn[i];
                        }
                    }
                };
                const y_u16: [*]const u16 = @ptrCast(@alignCast(npu.bo_c.ptr));
                const fctx = Finish03Ctx{ .lw = lw, .y_u16 = y_u16, .sv_gu = sv_gu, .su_dn = su_dn, .sv_dn = sv_dn, .tids = &top_idx, .tails = &gu_tails_03, .outs = &exp_outs };
                self.pool.parallelForStep(4, 1, Finish03Ctx.run, @ptrCast(&fctx));
            } else {
                var xr_qe: [1024]i8 = undefined;
                var xr_qo: [1024]i8 = undefined;
                var xr_dx: [64]f32 = undefined;
                var xr_b8: [64]f32 = undefined;
                const xr_i4 = q4.quantizeXIron(x_rot[0..2048], &xr_qe, &xr_qo, &xr_dx, &xr_b8);
                var xt_q8: [256]i8 = undefined;
                var xt_dx: [8]f32 = undefined;
                var xt_b: [8]f32 = undefined;
                const xt_q8_ref = q4.quantizeXQ8(x_rot[2048..2304], &xt_q8, &xt_dx, &xt_b);

                // Stage 1: 16-way split (8 experts x 2 halves of 1152 rows) for gu_k0 + gu_k1 + fwht128 + sv_gu
                var gu_bufs: [TOP_K][2 * EXP_FF]f32 = undefined;
                {
                    const Gu16Ctx = struct {
                        lw: *const PhysLayer,
                        xr_i4: q4.QuantXIronRef,
                        xt_q8: q4.QuantXQ8Ref,
                        sv_gu: []const f32,
                        tids: *const [TOP_K]usize,
                        gu_bufs: *[TOP_K][2 * EXP_FF]f32,
                        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            const g0_sb = iron.matrixBytes(2 * EXP_FF, 2048);
                            const g0_half = iron.matrixBytes(EXP_FF, 2048);
                            const g1_sb = (2 * EXP_FF) * (256 / 32) * 34;
                            const g1_half_w = EXP_FF * 256;
                            const g1_half_s = EXP_FF * (256 / 32) * 2;
                            for (t0..t1) |tid| {
                                const k = tid / 2;
                                const half = tid % 2;
                                const row0 = half * EXP_FF;
                                const eid = c.tids[k];
                                const g0_e = c.lw.exp_gu_k0.?[eid * g0_sb + half * g0_half ..][0..g0_half];
                                var out_h: [EXP_FF]f32 = undefined;
                                const out_s = [1][]f32{&out_h};
                                matvecIronVnniBatch(1, g0_e, .{c.xr_i4}, out_s, EXP_FF, 2048, 8);

                                const g1_e = c.lw.exp_gu_k1.?[eid * g1_sb .. (eid + 1) * g1_sb];
                                const w_ptr = g1_e.ptr + half * g1_half_w;
                                const sc_ptr = g1_e.ptr + (2 * EXP_FF) * 256 + half * g1_half_s;
                                var r: usize = 0;
                                while (r < EXP_FF) : (r += 4) {
                                    // dotQ8Planar4xB expects w_base + sc_base at n_rows * K; for half=0/1 we can index directly!
                                    const res = q4.dotQ8Planar4xB(1, 256, g1_e, 2 * EXP_FF, row0 + r, .{c.xt_q8});
                                    for (0..4) |j| out_h[r + j] += res[j][0];
                                }
                                _ = .{ w_ptr, sc_ptr };
                                var rb_i: usize = 0;
                                while (rb_i < EXP_FF) : (rb_i += 128) q4.fwht128(out_h[rb_i..][0..128]);
                                const sv_h = c.sv_gu[row0 .. row0 + EXP_FF];
                                var i: usize = 0;
                                while (i < EXP_FF) : (i += 16) {
                                    c.gu_bufs[k][row0 + i ..][0..16].* = @as(V16, out_h[i..][0..16].*) * @as(V16, sv_h[i..][0..16].*);
                                }
                            }
                        }
                    };
                    const gctx = Gu16Ctx{ .lw = lw, .xr_i4 = xr_i4, .xt_q8 = xt_q8_ref, .sv_gu = sv_gu, .tids = &top_idx, .gu_bufs = &gu_bufs };
                    self.pool.parallelForStep(16, 1, Gu16Ctx.run, @ptrCast(&gctx));
                }

                // Stage 2: 8-way vectorized SiTU + su_dn + fwht128 + quantize act for dn
                var act_qe: [TOP_K][512]i8 = undefined;
                var act_qo: [TOP_K][512]i8 = undefined;
                var act_dx: [TOP_K][32]f32 = undefined;
                var act_b8: [TOP_K][32]f32 = undefined;
                var dn0_i4: [TOP_K]q4.QuantXIronRef = undefined;
                var dn1_i4: [TOP_K]q4.QuantXIronRef = undefined;
                var t2_q8: [TOP_K][128]i8 = undefined;
                var t2_dx: [TOP_K][4]f32 = undefined;
                var t2_b: [TOP_K][4]f32 = undefined;
                var dn2_q8: [TOP_K]q4.QuantXQ8Ref = undefined;
                {
                    const Act8Ctx = struct {
                        gu_bufs: *const [TOP_K][2 * EXP_FF]f32,
                        su_dn: []const f32,
                        qe: *[TOP_K][512]i8,
                        qo: *[TOP_K][512]i8,
                        dx: *[TOP_K][32]f32,
                        b8: *[TOP_K][32]f32,
                        dn0: *[TOP_K]q4.QuantXIronRef,
                        dn1: *[TOP_K]q4.QuantXIronRef,
                        t2q: *[TOP_K][128]i8,
                        t2d: *[TOP_K][4]f32,
                        t2b: *[TOP_K][4]f32,
                        dn2: *[TOP_K]q4.QuantXQ8Ref,
                        fn run(k0: usize, k1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (k0..k1) |k| {
                                var act: [EXP_FF]f32 = undefined;
                                var i: usize = 0;
                                while (i < EXP_FF) : (i += 16) {
                                    const s = situVec16(c.gu_bufs[k][i..][0..16].*, c.gu_bufs[k][EXP_FF + i ..][0..16].*);
                                    act[i..][0..16].* = s * @as(V16, c.su_dn[i..][0..16].*);
                                }
                                var cb2: usize = 0;
                                while (cb2 < EXP_FF) : (cb2 += 128) q4.fwht128(act[cb2..][0..128]);
                                c.dn0[k] = q4.quantizeXIron(act[0..512], c.qe[k][0..256], c.qo[k][0..256], c.dx[k][0..16], c.b8[k][0..16]);
                                c.dn1[k] = q4.quantizeXIron(act[512..1024], c.qe[k][256..512], c.qo[k][256..512], c.dx[k][16..32], c.b8[k][16..32]);
                                c.dn2[k] = q4.quantizeXQ8(act[1024..1152], &c.t2q[k], &c.t2d[k], &c.t2b[k]);
                            }
                        }
                    };
                    const actx = Act8Ctx{
                        .gu_bufs = &gu_bufs, .su_dn = su_dn,
                        .qe = &act_qe, .qo = &act_qo, .dx = &act_dx, .b8 = &act_b8,
                        .dn0 = &dn0_i4, .dn1 = &dn1_i4,
                        .t2q = &t2_q8, .t2d = &t2_dx, .t2b = &t2_b, .dn2 = &dn2_q8,
                    };
                    self.pool.parallelForStep(TOP_K, 1, Act8Ctx.run, @ptrCast(&actx));
                }

                // Stage 3: 16-way split (8 experts x 2 halves of 1152 rows) for dn_k0 + dn_k1 + dn_k2 + fwht128 + sv_dn
                {
                    const Dn16Ctx = struct {
                        lw: *const PhysLayer,
                        dn0: *const [TOP_K]q4.QuantXIronRef,
                        dn1: *const [TOP_K]q4.QuantXIronRef,
                        dn2: *const [TOP_K]q4.QuantXQ8Ref,
                        sv_dn: []const f32,
                        tids: *const [TOP_K]usize,
                        outs: *[TOP_K][HIDDEN]f32,
                        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            const d0_sb = iron.matrixBytes(HIDDEN, 512);
                            const d0_half = iron.matrixBytes(HIDDEN / 2, 512);
                            const d2_sb = HIDDEN * (128 / 32) * 34;
                            const HALF_H = HIDDEN / 2; // 1152
                            for (t0..t1) |tid| {
                                const k = tid / 2;
                                const half = tid % 2;
                                const row0 = half * HALF_H;
                                const eid = c.tids[k];
                                var dn_h: [HALF_H]f32 = undefined;
                                var dn_t1: [HALF_H]f32 = undefined;
                                const s0 = [1][]f32{&dn_h};
                                const s1 = [1][]f32{&dn_t1};
                                matvecIronVnniBatch(1, c.lw.exp_dn_k0.?[eid * d0_sb + half * d0_half ..][0..d0_half], .{c.dn0[k]}, s0, HALF_H, 512, 32);
                                matvecIronVnniBatch(1, c.lw.exp_dn_k1.?[eid * d0_sb + half * d0_half ..][0..d0_half], .{c.dn1[k]}, s1, HALF_H, 512, 32);
                                const d2_e = c.lw.exp_dn_k2.?[eid * d2_sb .. (eid + 1) * d2_sb];
                                var r: usize = 0;
                                while (r < HALF_H) : (r += 4) {
                                    const res = q4.dotQ8Planar4xB(1, 128, d2_e, HIDDEN, row0 + r, .{c.dn2[k]});
                                    for (0..4) |j| dn_h[r + j] += dn_t1[r + j] + res[j][0];
                                }
                                var rb_i: usize = 0;
                                while (rb_i < HALF_H) : (rb_i += 128) q4.fwht128(dn_h[rb_i..][0..128]);
                                const sv_h = c.sv_dn[row0 .. row0 + HALF_H];
                                var i: usize = 0;
                                while (i < HALF_H) : (i += 16) {
                                    c.outs[k][row0 + i ..][0..16].* = @as(V16, dn_h[i..][0..16].*) * @as(V16, sv_h[i..][0..16].*);
                                }
                            }
                        }
                    };
                    const dctx = Dn16Ctx{
                        .lw = lw, .dn0 = &dn0_i4, .dn1 = &dn1_i4, .dn2 = &dn2_q8,
                        .sv_dn = sv_dn, .tids = &top_idx, .outs = &exp_outs,
                    };
                    self.pool.parallelForStep(16, 1, Dn16Ctx.run, @ptrCast(&dctx));
                }
            }
            _ = .{ gu_k0_sb, gu_k1_sb };
            for (0..TOP_K) |k| {
                for (0..HIDDEN) |i| moe_sum[i] += top_w[k] * exp_outs[k][i];
            }
        }
        if (self.prof_on) self.us_moe += (nowUs(self.prof_freq) - t_p5);

        var ffn_conv_out: [HIDDEN]f32 = undefined;
        convolve1d(&moe_sum, lw.ffn_post_conv, null, 0, self.conv_ffn_post[slot_idx * HIDDEN * 3 .. (slot_idx + 1) * HIDDEN * 3], &ffn_conv_out);
        for (0..HIDDEN) |i| cur[i] = ffn_inp[i] + ffn_conv_out[i];
    }

    pub fn stepToken(self: *Inkling2Engine, tok_id: u32, pos: usize, out_logits: ?[]f32) u32 {
        var cur: [HIDDEN]f32 = undefined;
        const emb_row = self.emb_f16[tok_id * HIDDEN .. (tok_id + 1) * HIDDEN];
        for (0..HIDDEN) |i| cur[i] = @floatCast(emb_row[i]);
        q4.rmsNorm(&cur, &cur, self.emb_norm, self.rms_eps);

        var blocks: [16][HIDDEN]f32 = undefined;
        var n_blocks: usize = 0;
        var slot: usize = 0;

        for (0..CORE_START) |il| {
            self.runLayerVisit(slot, il, pos, &cur, &blocks, &n_blocks, null);
            slot += 1;
        }

        const prelude = cur;
        const prelude_n_blocks = n_blocks;
        const prelude_blocks = blocks;

        for (0..N_PASSES) |pass| {
            var bank: [16][HIDDEN]f32 = undefined;
            var n_bank: usize = 0;
            var bank_out: [HIDDEN]f32 = undefined;
            if (pass > 0) {
                const start_b = prelude_n_blocks + 1;
                if (n_blocks > start_b) {
                    n_bank = n_blocks - start_b;
                    for (0..n_bank) |bi| bank[bi] = blocks[start_b + bi];
                }
                bank_out = cur;
                cur = prelude;
                n_blocks = prelude_n_blocks;
                blocks = prelude_blocks;
            }
            for (CORE_START..CORE_END) |ip| {
                const visit_slot = if (pass == 0) ip else N_PHYS + (pass - 1) * (CORE_END - CORE_START) + (ip - CORE_START);
                if (pass == 0) {
                    self.runLayerVisit(visit_slot, ip, pos, &cur, &blocks, &n_blocks, null);
                } else {
                    var msgs: [4][HIDDEN]f32 = undefined;
                    mixDepth(bank[0..n_bank], &bank_out, self.layers[ip].loop_msg_query.?, 4, self.rms_eps, &msgs);
                    self.runLayerVisit(visit_slot, ip, pos, &cur, &blocks, &n_blocks, &msgs);
                }
            }
        }

        for (CORE_END..N_PHYS) |il| {
            self.runLayerVisit(il, il, pos, &cur, &blocks, &n_blocks, null);
        }

        var out_mixed: [1][HIDDEN]f32 = undefined;
        mixDepth(blocks[0..n_blocks], &cur, self.out_res_query, 1, self.rms_eps, &out_mixed);
        var final_h: [HIDDEN]f32 = undefined;
        q4.rmsNorm(&final_h, &out_mixed[0], self.out_norm, self.rms_eps);

        const t_lm0 = if (self.prof_on) nowUs(self.prof_freq) else 0.0;
        var best_id: u32 = 0;
        if (out_logits) |ol| {
            const logits_pad = self.logits_pad[0..self.lm_head_rows];
            matvecQ8PlanarPool(&self.pool, self.lm_head_q8p, &final_h, logits_pad, self.lm_head_rows, HIDDEN);
            var best_v: f32 = -std.math.inf(f32);
            for (0..self.vocab_unpadded) |i| {
                const v = FINAL_SOFTCAP * std.math.tanh(logits_pad[i] / FINAL_SOFTCAP);
                ol[i] = v;
                if (v > best_v) {
                    best_v = v;
                    best_id = @intCast(i);
                }
            }
        } else {
            const nb = HIDDEN / 32;
            var fq: [HIDDEN]i8 = undefined;
            var fd: [nb]f32 = undefined;
            var fz: [nb]f32 = undefined;
            const fref = q4.quantizeXQ8(&final_h, &fq, &fd, &fz);
            const n_blks: usize = 24;
            var blk_best_v: [n_blks]f32 = @splat(-std.math.inf(f32));
            var blk_best_id: [n_blks]u32 = @splat(0);
            const LmArgmaxCtx = struct {
                w: []const u8,
                lm_rows: usize,
                v_unpad: usize,
                fref: q4.QuantXQ8Ref,
                bv: *[n_blks]f32,
                bi: *[n_blks]u32,
                fn run(b0: usize, b1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tot_g = (c.v_unpad + 3) / 4;
                    const per = (tot_g + n_blks - 1) / n_blks;
                    for (b0..b1) |bi| {
                        const g0 = bi * per;
                        if (g0 >= tot_g) continue;
                        const g1 = @min(g0 + per, tot_g);
                        var mv: f32 = -std.math.inf(f32);
                        var mi: u32 = 0;
                        for (g0..g1) |gi| {
                            const r0 = gi * 4;
                            const res = q4.dotQ8Planar4xB(1, HIDDEN, c.w, c.lm_rows, r0, .{c.fref});
                            inline for (0..4) |j| {
                                const tid = r0 + j;
                                if (tid < c.v_unpad and res[j][0] > mv) {
                                    mv = res[j][0];
                                    mi = @intCast(tid);
                                }
                            }
                        }
                        c.bv[bi] = mv;
                        c.bi[bi] = mi;
                    }
                }
            };
            const lctx = LmArgmaxCtx{
                .w = self.lm_head_q8p, .lm_rows = self.lm_head_rows, .v_unpad = self.vocab_unpadded,
                .fref = fref, .bv = &blk_best_v, .bi = &blk_best_id,
            };
            self.pool.parallelForStep(n_blks, 1, LmArgmaxCtx.run, @ptrCast(&lctx));
            var best_v: f32 = -std.math.inf(f32);
            for (0..n_blks) |bi| {
                if (blk_best_v[bi] > best_v) {
                    best_v = blk_best_v[bi];
                    best_id = blk_best_id[bi];
                }
            }
        }
        if (self.prof_on) {
            self.us_lm += (nowUs(self.prof_freq) - t_lm0);
            self.prof_toks += 1;
        }
        return best_id;
    }

    fn runLayerVisitBatch(
        self: *Inkling2Engine,
        comptime B: usize,
        slot_idx: usize,
        phys_idx: usize,
        pos0: usize,
        cur: *[B][HIDDEN]f32,
        blocks: *[16][B][HIDDEN]f32,
        n_blocks: *usize,
        messages: ?*const [B][4][HIDDEN]f32,
        save_snaps: bool,
    ) void {
        const lw = &self.layers[phys_idx];
        const inpSA = cur.*;

        var inputs: [B][3][HIDDEN]f32 = undefined;
        for (0..B) |t| inputs[t] = .{ cur[t], cur[t], cur[t] };

        if (lw.attn_res_query) |arq| {
            const n_q: usize = if (lw.is_swa) 1 else 3;
            var blk_t: [16][HIDDEN]f32 = undefined;
            for (0..B) |t| {
                for (0..n_blocks.*) |bi| blk_t[bi] = blocks[bi][t];
                mixDepth(blk_t[0..n_blocks.*], &cur[t], arq, n_q, self.rms_eps, inputs[t][0..n_q]);
                if (lw.is_swa) {
                    inputs[t][1] = inputs[t][0];
                    inputs[t][2] = inputs[t][0];
                }
            }
        }
        if (messages) |msgs| {
            for (0..3) |j| {
                var cur_j: [B][HIDDEN]f32 = undefined;
                var msg_j: [B][HIDDEN]f32 = undefined;
                var out_j: [B][HIDDEN]f32 = undefined;
                for (0..B) |t| {
                    cur_j[t] = inputs[t][j];
                    msg_j[t] = msgs[t][j];
                }
                self.applyControlBatch(B, &cur_j, &msg_j, lw.ctrls[j].?, &out_j);
                for (0..B) |t| inputs[t][j] = out_j[t];
            }
        }
        if (lw.is_swa and messages != null) {
            for (0..B) |t| {
                for (0..3) |j| {
                    var tmp: [HIDDEN]f32 = undefined;
                    q4.rmsNorm(&tmp, &inputs[t][j], lw.attn_norm.?, self.rms_eps);
                    inputs[t][j] = tmp;
                }
            }
        } else if (lw.is_swa) {
            for (0..B) |t| {
                var tmp: [HIDDEN]f32 = undefined;
                q4.rmsNorm(&tmp, &inputs[t][0], lw.attn_norm.?, self.rms_eps);
                inputs[t][0] = tmp;
                inputs[t][1] = tmp;
                inputs[t][2] = tmp;
            }
        } else {
            for (0..B) |t| {
                var t0: [HIDDEN]f32 = undefined;
                var t1: [HIDDEN]f32 = undefined;
                var t2: [HIDDEN]f32 = undefined;
                q4.rmsNorm(&t0, &inputs[t][0], lw.attn_q_inp_norm.?, self.rms_eps);
                q4.rmsNorm(&t1, &inputs[t][1], lw.attn_k_inp_norm.?, self.rms_eps);
                q4.rmsNorm(&t2, &inputs[t][2], lw.attn_v_inp_norm.?, self.rms_eps);
                inputs[t][0] = t0;
                inputs[t][1] = t1;
                inputs[t][2] = t2;
            }
        }

        var q_buf: [B][Q_DIM]f32 = undefined;
        var k_raw: [B][KV_DIM]f32 = undefined;
        var v_raw: [B][KV_DIM]f32 = undefined;
        var r_buf: [B][REL_DIM]f32 = undefined;
        var sink_buf: [B][N_HEAD]f32 = undefined;
        var gate_buf: [B][Q_DIM]f32 = undefined;

        {
            const nb = HIDDEN / 32;
            var q0_b: [B][HIDDEN]i8 = undefined;
            var q0_d: [B][nb]f32 = undefined;
            var q0_z: [B][nb]f32 = undefined;
            var q1_b: [B][HIDDEN]i8 = undefined;
            var q1_d: [B][nb]f32 = undefined;
            var q1_z: [B][nb]f32 = undefined;
            var q2_b: [B][HIDDEN]i8 = undefined;
            var q2_d: [B][nb]f32 = undefined;
            var q2_z: [B][nb]f32 = undefined;
            var q0: [B]q4.QuantXQ8Ref = undefined;
            var q1: [B]q4.QuantXQ8Ref = undefined;
            var q2: [B]q4.QuantXQ8Ref = undefined;
            const same_qkv = (lw.is_swa and messages == null);
            inline for (0..B) |t| {
                q0[t] = q4.quantizeXQ8(&inputs[t][0], &q0_b[t], &q0_d[t], &q0_z[t]);
                if (same_qkv) {
                    q1[t] = q0[t];
                    q2[t] = q0[t];
                } else {
                    q1[t] = q4.quantizeXQ8(&inputs[t][1], &q1_b[t], &q1_d[t], &q1_z[t]);
                    q2[t] = q4.quantizeXQ8(&inputs[t][2], &q2_b[t], &q2_d[t], &q2_z[t]);
                }
            }

            const QkvFusedBatchCtx = struct {
                wq: []const u8,
                wg: []const u8,
                wk: []const u8,
                wv: []const u8,
                wr: []const u8,
                q0: [B]q4.QuantXQ8Ref,
                q1: [B]q4.QuantXQ8Ref,
                q2: [B]q4.QuantXQ8Ref,
                qo: *[B][Q_DIM]f32,
                go: *[B][Q_DIM]f32,
                ko: *[B][KV_DIM]f32,
                vo: *[B][KV_DIM]f32,
                ro: *[B][REL_DIM]f32,
                fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    var r = r0;
                    while (r < r1) : (r += 4) {
                        if (r < Q_DIM) {
                            const res = q4.dotQ8Planar4xB(B, HIDDEN, c.wq, Q_DIM, r, c.q0);
                            inline for (0..4) |k| inline for (0..B) |t| { c.qo[t][r + k] = res[k][t]; };
                        } else if (r < 2 * Q_DIM) {
                            const rr = r - Q_DIM;
                            const res = q4.dotQ8Planar4xB(B, HIDDEN, c.wg, Q_DIM, rr, c.q0);
                            inline for (0..4) |k| inline for (0..B) |t| { c.go[t][rr + k] = res[k][t]; };
                        } else if (r < 2 * Q_DIM + KV_DIM) {
                            const rr = r - 2 * Q_DIM;
                            const res = q4.dotQ8Planar4xB(B, HIDDEN, c.wk, KV_DIM, rr, c.q1);
                            inline for (0..4) |k| inline for (0..B) |t| { c.ko[t][rr + k] = res[k][t]; };
                        } else if (r < 2 * Q_DIM + 2 * KV_DIM) {
                            const rr = r - (2 * Q_DIM + KV_DIM);
                            const res = q4.dotQ8Planar4xB(B, HIDDEN, c.wv, KV_DIM, rr, c.q2);
                            inline for (0..4) |k| inline for (0..B) |t| { c.vo[t][rr + k] = res[k][t]; };
                        } else {
                            const rr = r - (2 * Q_DIM + 2 * KV_DIM);
                            const res = q4.dotQ8Planar4xB(B, HIDDEN, c.wr, REL_DIM, rr, c.q0);
                            inline for (0..4) |k| inline for (0..B) |t| { c.ro[t][rr + k] = res[k][t]; };
                        }
                    }
                }
            };
            const qctx = QkvFusedBatchCtx{
                .wq = lw.attn_q, .wg = lw.attn_gate, .wk = lw.attn_k, .wv = lw.attn_v, .wr = lw.attn_rel,
                .q0 = q0, .q1 = q1, .q2 = q2,
                .qo = &q_buf, .go = &gate_buf, .ko = &k_raw, .vo = &v_raw, .ro = &r_buf,
            };
            self.pool.parallelFor(2 * Q_DIM + 2 * KV_DIM + REL_DIM, QkvFusedBatchCtx.run, @ptrCast(&qctx));
            for (0..B) |t| {
                matvecQ8PlanarPreQuant(lw.attn_sink, q0[t], &sink_buf[t], N_HEAD, HIDDEN);
            }
        }

        var k_dyn: [B][32]f32 = undefined;
        var v_dyn: [B][32]f32 = undefined;
        if (!lw.is_swa) {
            for (0..B) |t| {
                matvecQ8Planar(lw.attn_k_conv_proj.?, &inputs[t][1], &k_dyn[t], 32, HIDDEN);
                matvecQ8Planar(lw.attn_v_conv_proj.?, &inputs[t][2], &v_dyn[t], 32, HIDDEN);
            }
        }

        var attn_out_heads: [B][Q_DIM]f32 = undefined;
        const kq_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));
        for (0..B) |t| {
            const pos = pos0 + t;
            var k_buf: [KV_DIM]f32 = undefined;
            var v_buf: [KV_DIM]f32 = undefined;
            const ck_slice = self.conv_k[slot_idx * KV_DIM * 3 .. (slot_idx + 1) * KV_DIM * 3];
            const cv_slice = self.conv_v[slot_idx * KV_DIM * 3 .. (slot_idx + 1) * KV_DIM * 3];
            convolve1d(&k_raw[t], lw.attn_k_conv, if (lw.is_swa) null else &k_dyn[t], N_KV, ck_slice, &k_buf);
            convolve1d(&v_raw[t], lw.attn_v_conv, if (lw.is_swa) null else &v_dyn[t], N_KV, cv_slice, &v_buf);
            if (save_snaps) {
                @memcpy(self.conv_k_snaps[t][slot_idx * KV_DIM * 3 .. (slot_idx + 1) * KV_DIM * 3], ck_slice);
                @memcpy(self.conv_v_snaps[t][slot_idx * KV_DIM * 3 .. (slot_idx + 1) * KV_DIM * 3], cv_slice);
            }

            const tau: f32 = if (!lw.is_swa) 1.0 + LOG_ALPHA * @log(@max(@as(f32, 1.0), (@as(f32, @floatFromInt(pos + 1))) / LOG_FLOOR)) else 1.0;
            for (0..N_HEAD) |h| {
                clipVec(q_buf[t][h * HD .. (h + 1) * HD], lw.attn_q_clip[h * HD .. (h + 1) * HD], QK_CLIP);
                clipVec(r_buf[t][h * D_REL .. (h + 1) * D_REL], lw.attn_rel_clip[h * D_REL .. (h + 1) * D_REL], REL_CLIP);
                if (!lw.is_swa) {
                    for (q_buf[t][h * HD .. (h + 1) * HD]) |*x| x.* *= tau;
                    for (r_buf[t][h * D_REL .. (h + 1) * D_REL]) |*x| x.* *= tau;
                }
            }
            for (0..N_KV) |kvh| {
                clipVec(k_buf[kvh * HD .. (kvh + 1) * HD], null, QK_CLIP);
                rmsNormNoGamma(v_buf[kvh * HD .. (kvh + 1) * HD], v_buf[kvh * HD .. (kvh + 1) * HD], self.rms_eps);
            }

            self.storeKvSlot(slot_idx, pos, &k_buf, &v_buf);

            const start_pos: usize = if (lw.is_swa and pos >= SWA_WIN) pos - SWA_WIN + 1 else 0;
            const n_kv_ctx = pos - start_pos + 1;
            runSdpaParallel(
                &self.pool,
                self.kv_mode,
                &q_buf[t],
                &r_buf[t],
                &sink_buf[t],
                lw.attn_rel_bias,
                self.k_cache_f16,
                self.v_cache_f16,
                self.k_cache_q8,
                self.k_cache_sc,
                self.v_cache_q8,
                self.v_cache_sc,
                slot_idx * self.max_ctx * KV_DIM,
                start_pos,
                n_kv_ctx,
                pos,
                kq_scale,
                &attn_out_heads[t],
            );
            for (0..Q_DIM) |i| attn_out_heads[t][i] *= sigmoid(gate_buf[t][i]);
        }

        var attn_proj: [B][HIDDEN]f32 = undefined;
        var ao_s: [B][]const f32 = undefined;
        var ap_s: [B][]f32 = undefined;
        inline for (0..B) |t| {
            ao_s[t] = &attn_out_heads[t];
            ap_s[t] = &attn_proj[t];
        }
        matvecQ8PlanarPoolBatch(B, &self.pool, lw.attn_output, ao_s, ap_s, HIDDEN, Q_DIM);

        for (0..B) |t| {
            var attn_conv_out: [HIDDEN]f32 = undefined;
            const cap_slice = self.conv_attn_post[slot_idx * HIDDEN * 3 .. (slot_idx + 1) * HIDDEN * 3];
            convolve1d(&attn_proj[t], lw.attn_post_conv, null, 0, cap_slice, &attn_conv_out);
            if (save_snaps) {
                @memcpy(self.conv_ap_snaps[t][slot_idx * HIDDEN * 3 .. (slot_idx + 1) * HIDDEN * 3], cap_slice);
            }
            if (phys_idx % ATTN_RES_BLOCK == 0) {
                cur[t] = attn_conv_out;
            } else {
                for (0..HIDDEN) |i| cur[t][i] = inpSA[t][i] + attn_conv_out[i];
            }
        }
        if (phys_idx % ATTN_RES_BLOCK == 0) {
            blocks[n_blocks.*] = inpSA;
            n_blocks.* += 1;
        }
        const ffn_inp = cur.*;

        {
            var blk_t: [16][HIDDEN]f32 = undefined;
            var ffn_mixed: [B][HIDDEN]f32 = undefined;
            for (0..B) |t| {
                for (0..n_blocks.*) |bi| blk_t[bi] = blocks[bi][t];
                mixDepth(blk_t[0..n_blocks.*], &cur[t], lw.ffn_res_query, 1, self.rms_eps, ffn_mixed[t .. t + 1]);
            }
            if (messages) |msgs| {
                var msg_f: [B][HIDDEN]f32 = undefined;
                for (0..B) |t| msg_f[t] = msgs[t][3];
                self.applyControlBatch(B, &ffn_mixed, &msg_f, lw.ctrls[3].?, cur);
            } else {
                for (0..B) |t| cur[t] = ffn_mixed[t];
            }
        }

        var ffn_normed: [B][HIDDEN]f32 = undefined;
        for (0..B) |t| q4.rmsNorm(&ffn_normed[t], &cur[t], lw.ffn_norm, self.rms_eps);

        // Router + Group by active expert
        var top_idx: [B][TOP_K]usize = undefined;
        var top_w: [B][TOP_K]f32 = undefined;
        var exp_counts: [N_EXP]usize = @splat(0);
        var exp_toks: [N_EXP][B]usize = undefined;
        var exp_weights: [N_EXP][B]f32 = undefined;
        var active_exps: [B * TOP_K]usize = undefined;
        var n_active: usize = 0;

        var r_probs_b: [B][N_EXP]f32 = undefined;
        var r_scores_b: [B][N_EXP]f32 = undefined;
        {
            const RtrBatchCtx = struct {
                wf: []const f32,
                eb: []const f32,
                xs: *const [B][HIDDEN]f32,
                rp: *[B][N_EXP]f32,
                rs: *[B][N_EXP]f32,
                fn run(e0: usize, e1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (e0..e1) |e| {
                        const wr = c.wf[e * HIDDEN .. (e + 1) * HIDDEN];
                        const eb = c.eb[e];
                        for (0..B) |t| {
                            const p = sigmoid(q4.dotF32(wr, &c.xs[t]));
                            c.rp[t][e] = p;
                            c.rs[t][e] = p + eb;
                        }
                    }
                }
            };
            const rbctx = RtrBatchCtx{ .wf = lw.router_f32, .eb = lw.exp_probs_b, .xs = &ffn_normed, .rp = &r_probs_b, .rs = &r_scores_b };
            self.pool.parallelForStep(N_EXP, 16, RtrBatchCtx.run, @ptrCast(&rbctx));
        }

        var exp_ai: [N_EXP]usize = undefined;
        var tok_ci: [B][TOP_K]usize = undefined;
        for (0..B) |t| {
            var w_sum: f32 = 0.0;
            for (0..TOP_K) |k| {
                var best_e: usize = 0;
                var best_s: f32 = -std.math.inf(f32);
                for (0..N_EXP) |e| {
                    if (r_scores_b[t][e] > best_s) {
                        best_s = r_scores_b[t][e];
                        best_e = e;
                    }
                }
                top_idx[t][k] = best_e;
                r_scores_b[t][best_e] = -std.math.inf(f32);
                top_w[t][k] = r_probs_b[t][best_e];
                w_sum += top_w[t][k];
            }
            const w_inv = ROUTE_SCALE / (w_sum + 1e-20);
            for (0..TOP_K) |k| {
                top_w[t][k] *= w_inv;
                const eid = top_idx[t][k];
                if (exp_counts[eid] == 0) {
                    exp_ai[eid] = n_active;
                    active_exps[n_active] = eid;
                    n_active += 1;
                }
                const ci = exp_counts[eid];
                tok_ci[t][k] = ci;
                exp_toks[eid][ci] = t;
                exp_weights[eid][ci] = top_w[t][k];
                exp_counts[eid] = ci + 1;
            }
        }

        var moe_sum: [B][HIDDEN]f32 = @splat(@splat(0.0));
        var act_outs: [B * TOP_K][B][HIDDEN]f32 = undefined;

        if (phys_idx >= 20) {
            var fnm_q8: [B][HIDDEN]i8 = undefined;
            var fnm_dx: [B][HIDDEN / 32]f32 = undefined;
            var fnm_b: [B][HIDDEN / 32]f32 = undefined;
            var fnm_refs: [B]q4.QuantXQ8Ref = undefined;
            for (0..B) |t| fnm_refs[t] = q4.quantizeXQ8(&ffn_normed[t], &fnm_q8[t], &fnm_dx[t], &fnm_b[t]);

            const Ctx = struct {
                gu: []const u8,
                dn: []const u8,
                fnm_refs: *const [B]q4.QuantXQ8Ref,
                aexps: *const [B * TOP_K]usize,
                ecnt: *const [N_EXP]usize,
                etoks: *const [N_EXP][B]usize,
                outs: *[B * TOP_K][B][HIDDEN]f32,
                fn runG(comptime G: usize, gu_e: []const u8, dn_e: []const u8, q_in: [G]q4.QuantXQ8Ref, out_g: *[B][HIDDEN]f32) void {
                    var gu_outs: [G][2 * EXP_FF]f32 = undefined;
                    var r: usize = 0;
                    while (r < 2 * EXP_FF) : (r += 4) {
                        const res = q4.dotQ8Planar4xB(G, HIDDEN, gu_e, 2 * EXP_FF, r, q_in);
                        inline for (0..4) |j| inline for (0..G) |ci| {
                            gu_outs[ci][r + j] = res[j][ci];
                        };
                    }
                    var act_q8: [G][EXP_FF]i8 = undefined;
                    var act_dx: [G][EXP_FF / 32]f32 = undefined;
                    var act_b: [G][EXP_FF / 32]f32 = undefined;
                    var act_refs: [G]q4.QuantXQ8Ref = undefined;
                    inline for (0..G) |ci| {
                        var act: [EXP_FF]f32 = undefined;
                        var i: usize = 0;
                        while (i < EXP_FF) : (i += 16) {
                            act[i..][0..16].* = situVec16(gu_outs[ci][i..][0..16].*, gu_outs[ci][EXP_FF + i ..][0..16].*);
                        }
                        act_refs[ci] = q4.quantizeXQ8(&act, &act_q8[ci], &act_dx[ci], &act_b[ci]);
                    }
                    r = 0;
                    while (r < HIDDEN) : (r += 4) {
                        const res = q4.dotQ8Planar4xB(G, EXP_FF, dn_e, HIDDEN, r, act_refs);
                        inline for (0..4) |j| inline for (0..G) |ci| {
                            out_g[ci][r + j] = res[j][ci];
                        };
                    }
                }
                fn run(ai0: usize, ai1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const gu_stride = (2 * EXP_FF) * (HIDDEN / 32) * 34;
                    const dn_stride = HIDDEN * (EXP_FF / 32) * 34;
                    for (ai0..ai1) |ai| {
                        const eid = c.aexps[ai];
                        const cnt = c.ecnt[eid];
                        const gu_e = c.gu[eid * gu_stride .. (eid + 1) * gu_stride];
                        const dn_e = c.dn[eid * dn_stride .. (eid + 1) * dn_stride];
                        if (cnt == 1) {
                            runG(1, gu_e, dn_e, .{c.fnm_refs[c.etoks[eid][0]]}, &c.outs[ai]);
                        } else if (comptime B >= 2 and false) {} else if (cnt == 2 and B >= 2) {
                            runG(2, gu_e, dn_e, .{ c.fnm_refs[c.etoks[eid][0]], c.fnm_refs[c.etoks[eid][1]] }, &c.outs[ai]);
                        } else if (cnt == 3 and B >= 3) {
                            runG(3, gu_e, dn_e, .{ c.fnm_refs[c.etoks[eid][0]], c.fnm_refs[c.etoks[eid][1]], c.fnm_refs[c.etoks[eid][2]] }, &c.outs[ai]);
                        } else if (cnt == 4 and B >= 4) {
                            runG(4, gu_e, dn_e, .{ c.fnm_refs[c.etoks[eid][0]], c.fnm_refs[c.etoks[eid][1]], c.fnm_refs[c.etoks[eid][2]], c.fnm_refs[c.etoks[eid][3]] }, &c.outs[ai]);
                        } else {
                            for (0..cnt) |ci| {
                                runG(1, gu_e, dn_e, .{c.fnm_refs[c.etoks[eid][ci]]}, @ptrCast(&c.outs[ai][ci]));
                            }
                        }
                    }
                }
            };
            const ctx = Ctx{
                .gu = lw.exp_gu_q8p.?, .dn = lw.exp_dn_q8p.?, .fnm_refs = &fnm_refs,
                .aexps = &active_exps, .ecnt = &exp_counts, .etoks = &exp_toks, .outs = &act_outs,
            };
            self.pool.parallelForStep(n_active, 1, Ctx.run, @ptrCast(&ctx));
        } else {
            const rot = lw.exp_rot.?;
            const su_gu = rot[0..HIDDEN];
            const sv_gu = rot[HIDDEN .. HIDDEN + 2 * EXP_FF];
            const su_dn = rot[HIDDEN + 2 * EXP_FF .. HIDDEN + 2 * EXP_FF + EXP_FF];
            const sv_dn = rot[HIDDEN + 2 * EXP_FF + EXP_FF ..];

            var x_rot: [B][HIDDEN]f32 = undefined;
            var xr_qe: [B][1024]i8 = undefined;
            var xr_qo: [B][1024]i8 = undefined;
            var xr_dx: [B][64]f32 = undefined;
            var xr_b8: [B][64]f32 = undefined;
            var xr_i4_refs: [B]q4.QuantXIronRef = undefined;

            var xt_q8: [B][256]i8 = undefined;
            var xt_dx: [B][8]f32 = undefined;
            var xt_b: [B][8]f32 = undefined;
            var xt_q8_refs: [B]q4.QuantXQ8Ref = undefined;

            for (0..B) |t| {
                for (0..HIDDEN) |i| x_rot[t][i] = ffn_normed[t][i] * su_gu[i];
                var cb: usize = 0;
                while (cb < HIDDEN) : (cb += 128) q4.fwht128(x_rot[t][cb..][0..128]);
                xr_i4_refs[t] = q4.quantizeXIron(x_rot[t][0..2048], &xr_qe[t], &xr_qo[t], &xr_dx[t], &xr_b8[t]);
                xt_q8_refs[t] = q4.quantizeXQ8(x_rot[t][2048..2304], &xt_q8[t], &xt_dx[t], &xt_b[t]);
            }

            const Ctx = struct {
                lw: *const PhysLayer,
                xr_i4: *const [B]q4.QuantXIronRef,
                xt_q8: *const [B]q4.QuantXQ8Ref,
                sv_gu: []const f32,
                su_dn: []const f32,
                sv_dn: []const f32,
                aexps: *const [B * TOP_K]usize,
                ecnt: *const [N_EXP]usize,
                etoks: *const [N_EXP][B]usize,
                outs: *[B * TOP_K][B][HIDDEN]f32,
                fn runG(
                    comptime G: usize,
                    c: *const @This(),
                    eid: usize,
                    qi4: [G]q4.QuantXIronRef,
                    qq8: [G]q4.QuantXQ8Ref,
                    out_g: *[B][HIDDEN]f32,
                ) void {
                    const g0_sb = iron.matrixBytes(2 * EXP_FF, 2048);
                    const g1_sb = (2 * EXP_FF) * (256 / 32) * 34;
                    const d0_sb = iron.matrixBytes(HIDDEN, 512);
                    const d2_sb = HIDDEN * (128 / 32) * 34;

                    var gu_outs: [G][2 * EXP_FF]f32 = undefined;
                    var gu_s: [G][]f32 = undefined;
                    inline for (0..G) |ci| gu_s[ci] = &gu_outs[ci];
                    matvecIronVnniBatch(G, c.lw.exp_gu_k0.?[eid * g0_sb .. (eid + 1) * g0_sb], qi4, gu_s, 2 * EXP_FF, 2048, 8);

                    const gu_k1_e = c.lw.exp_gu_k1.?[eid * g1_sb .. (eid + 1) * g1_sb];
                    var r: usize = 0;
                    while (r < 2 * EXP_FF) : (r += 4) {
                        const res = q4.dotQ8Planar4xB(G, 256, gu_k1_e, 2 * EXP_FF, r, qq8);
                        inline for (0..4) |j| inline for (0..G) |ci| {
                            gu_outs[ci][r + j] += res[j][ci];
                        };
                    }

                    var act_qe: [G][EXP_FF / 2]i8 = undefined;
                    var act_qo: [G][EXP_FF / 2]i8 = undefined;
                    var act_dx: [G][EXP_FF / 32]f32 = undefined;
                    var act_b8: [G][EXP_FF / 32]f32 = undefined;
                    var dn0_i4: [G]q4.QuantXIronRef = undefined;
                    var dn1_i4: [G]q4.QuantXIronRef = undefined;

                    var t2_q8: [G][128]i8 = undefined;
                    var t2_dx: [G][4]f32 = undefined;
                    var t2_b: [G][4]f32 = undefined;
                    var dn2_q8: [G]q4.QuantXQ8Ref = undefined;

                    inline for (0..G) |ci| {
                        var rb_i: usize = 0;
                        while (rb_i < 2 * EXP_FF) : (rb_i += 128) q4.fwht128(gu_outs[ci][rb_i..][0..128]);
                        for (0..2 * EXP_FF) |i| gu_outs[ci][i] *= c.sv_gu[i];

                        var act: [EXP_FF]f32 = undefined;
                        var i: usize = 0;
                        while (i < EXP_FF) : (i += 16) {
                            const s = situVec16(gu_outs[ci][i..][0..16].*, gu_outs[ci][EXP_FF + i ..][0..16].*);
                            act[i..][0..16].* = s * @as(V16, c.su_dn[i..][0..16].*);
                        }
                        var cb2: usize = 0;
                        while (cb2 < EXP_FF) : (cb2 += 128) q4.fwht128(act[cb2..][0..128]);

                        dn0_i4[ci] = q4.quantizeXIron(act[0..512], act_qe[ci][0..256], act_qo[ci][0..256], act_dx[ci][0..16], act_b8[ci][0..16]);
                        dn1_i4[ci] = q4.quantizeXIron(act[512..1024], act_qe[ci][256..512], act_qo[ci][256..512], act_dx[ci][16..32], act_b8[ci][16..32]);
                        dn2_q8[ci] = q4.quantizeXQ8(act[1024..1152], &t2_q8[ci], &t2_dx[ci], &t2_b[ci]);
                    }

                    var dn_outs: [G][HIDDEN]f32 = undefined;
                    var dn_t1s: [G][HIDDEN]f32 = undefined;
                    var dn_s0: [G][]f32 = undefined;
                    var dn_s1: [G][]f32 = undefined;
                    inline for (0..G) |ci| {
                        dn_s0[ci] = &dn_outs[ci];
                        dn_s1[ci] = &dn_t1s[ci];
                    }
                    matvecIronVnniBatch(G, c.lw.exp_dn_k0.?[eid * d0_sb .. (eid + 1) * d0_sb], dn0_i4, dn_s0, HIDDEN, 512, 32);
                    matvecIronVnniBatch(G, c.lw.exp_dn_k1.?[eid * d0_sb .. (eid + 1) * d0_sb], dn1_i4, dn_s1, HIDDEN, 512, 32);

                    const dn_k2_e = c.lw.exp_dn_k2.?[eid * d2_sb .. (eid + 1) * d2_sb];
                    r = 0;
                    while (r < HIDDEN) : (r += 4) {
                        const res = q4.dotQ8Planar4xB(G, 128, dn_k2_e, HIDDEN, r, dn2_q8);
                        inline for (0..4) |j| inline for (0..G) |ci| {
                            dn_outs[ci][r + j] += dn_t1s[ci][r + j] + res[j][ci];
                        };
                    }
                    inline for (0..G) |ci| {
                        var rb_i: usize = 0;
                        while (rb_i < HIDDEN) : (rb_i += 128) q4.fwht128(dn_outs[ci][rb_i..][0..128]);
                        for (0..HIDDEN) |i| out_g[ci][i] = dn_outs[ci][i] * c.sv_dn[i];
                    }
                }
                fn run(ai0: usize, ai1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (ai0..ai1) |ai| {
                        const eid = c.aexps[ai];
                        const cnt = c.ecnt[eid];
                        if (cnt == 1) {
                            runG(1, c, eid, .{c.xr_i4[c.etoks[eid][0]]}, .{c.xt_q8[c.etoks[eid][0]]}, &c.outs[ai]);
                        } else if (cnt == 2 and B >= 2) {
                            runG(2, c, eid, .{ c.xr_i4[c.etoks[eid][0]], c.xr_i4[c.etoks[eid][1]] }, .{ c.xt_q8[c.etoks[eid][0]], c.xt_q8[c.etoks[eid][1]] }, &c.outs[ai]);
                        } else if (cnt == 3 and B >= 3) {
                            runG(3, c, eid, .{ c.xr_i4[c.etoks[eid][0]], c.xr_i4[c.etoks[eid][1]], c.xr_i4[c.etoks[eid][2]] }, .{ c.xt_q8[c.etoks[eid][0]], c.xt_q8[c.etoks[eid][1]], c.xt_q8[c.etoks[eid][2]] }, &c.outs[ai]);
                        } else if (cnt == 4 and B >= 4) {
                            runG(4, c, eid, .{ c.xr_i4[c.etoks[eid][0]], c.xr_i4[c.etoks[eid][1]], c.xr_i4[c.etoks[eid][2]], c.xr_i4[c.etoks[eid][3]] }, .{ c.xt_q8[c.etoks[eid][0]], c.xt_q8[c.etoks[eid][1]], c.xt_q8[c.etoks[eid][2]], c.xt_q8[c.etoks[eid][3]] }, &c.outs[ai]);
                        } else {
                            for (0..cnt) |ci| {
                                runG(1, c, eid, .{c.xr_i4[c.etoks[eid][ci]]}, .{c.xt_q8[c.etoks[eid][ci]]}, @ptrCast(&c.outs[ai][ci]));
                            }
                        }
                    }
                }
            };
            const ctx = Ctx{
                .lw = lw, .xr_i4 = &xr_i4_refs, .xt_q8 = &xt_q8_refs, .sv_gu = sv_gu, .su_dn = su_dn, .sv_dn = sv_dn,
                .aexps = &active_exps, .ecnt = &exp_counts, .etoks = &exp_toks, .outs = &act_outs,
            };
            self.pool.parallelForStep(n_active, 1, Ctx.run, @ptrCast(&ctx));
        }

        for (0..B) |t| {
            for (0..TOP_K) |k| {
                const eid = top_idx[t][k];
                const ai = exp_ai[eid];
                const ci = tok_ci[t][k];
                const w = top_w[t][k];
                for (0..HIDDEN) |i| moe_sum[t][i] += w * act_outs[ai][ci][i];
            }
        }

        for (0..B) |t| {
            var ffn_conv_out: [HIDDEN]f32 = undefined;
            const cfp_slice = self.conv_ffn_post[slot_idx * HIDDEN * 3 .. (slot_idx + 1) * HIDDEN * 3];
            convolve1d(&moe_sum[t], lw.ffn_post_conv, null, 0, cfp_slice, &ffn_conv_out);
            if (save_snaps) {
                @memcpy(self.conv_fp_snaps[t][slot_idx * HIDDEN * 3 .. (slot_idx + 1) * HIDDEN * 3], cfp_slice);
            }
            for (0..HIDDEN) |i| cur[t][i] = ffn_inp[t][i] + ffn_conv_out[i];
        }
    }

    fn stepBatchImpl(
        self: *Inkling2Engine,
        comptime B: usize,
        tok_ids: []const u32,
        pos0: usize,
        out_logits: ?[]f32,
        out_feats: ?[][DFLASH_FEAT_DIM]f32,
        save_snaps: bool,
        out_argmax: []u32,
    ) void {
        var cur: [B][HIDDEN]f32 = undefined;
        for (0..B) |t| self.embedTokenNormed(tok_ids[t], &cur[t]);

        var blocks: [16][B][HIDDEN]f32 = undefined;
        var n_blocks: usize = 0;
        var visit: usize = 0;

        var feat_post_visit = true;
        {
            var eb: [16]u8 = undefined;
            if (hrx.getEnvCompat("ZIG_XDNA_INKLING_DF_POST", &eb)) |es| {
                if (es.len > 0 and es[0] == '0') feat_post_visit = false;
            }
        }

        for (0..CORE_START) |il| {
            if (out_feats) |feats| {
                if (!feat_post_visit and visit == 5) {
                    for (0..B) |t| @memcpy(feats[t][0..HIDDEN], &cur[t]);
                }
            }
            self.runLayerVisitBatch(B, il, il, pos0, &cur, &blocks, &n_blocks, null, save_snaps);
            if (out_feats) |feats| {
                if (feat_post_visit and visit == 5) {
                    for (0..B) |t| @memcpy(feats[t][0..HIDDEN], &cur[t]);
                }
            }
            visit += 1;
        }

        const prelude = cur;
        const prelude_n_blocks = n_blocks;
        const prelude_blocks = blocks;

        for (0..N_PASSES) |pass| {
            var bank: [16][B][HIDDEN]f32 = undefined;
            var n_bank: usize = 0;
            var bank_out: [B][HIDDEN]f32 = undefined;
            if (pass > 0) {
                const start_b = prelude_n_blocks + 1;
                if (n_blocks > start_b) {
                    n_bank = n_blocks - start_b;
                    for (0..n_bank) |bi| bank[bi] = blocks[start_b + bi];
                }
                bank_out = cur;
                cur = prelude;
                n_blocks = prelude_n_blocks;
                blocks = prelude_blocks;
            }
            for (CORE_START..CORE_END) |ip| {
                if (out_feats) |feats| {
                    if (!feat_post_visit) {
                        if (visit == 23) {
                            for (0..B) |t| @memcpy(feats[t][HIDDEN .. 2 * HIDDEN], &cur[t]);
                        } else if (visit == 41) {
                            for (0..B) |t| @memcpy(feats[t][2 * HIDDEN .. 3 * HIDDEN], &cur[t]);
                        }
                    }
                }
                const visit_slot = if (pass == 0) ip else N_PHYS + (pass - 1) * (CORE_END - CORE_START) + (ip - CORE_START);
                if (pass == 0) {
                    self.runLayerVisitBatch(B, visit_slot, ip, pos0, &cur, &blocks, &n_blocks, null, save_snaps);
                } else {
                    var msgs: [B][4][HIDDEN]f32 = undefined;
                    var blk_t: [16][HIDDEN]f32 = undefined;
                    for (0..B) |t| {
                        for (0..n_bank) |bi| blk_t[bi] = bank[bi][t];
                        mixDepth(blk_t[0..n_bank], &bank_out[t], self.layers[ip].loop_msg_query.?, 4, self.rms_eps, &msgs[t]);
                    }
                    self.runLayerVisitBatch(B, visit_slot, ip, pos0, &cur, &blocks, &n_blocks, &msgs, save_snaps);
                }
                if (out_feats) |feats| {
                    if (feat_post_visit) {
                        if (visit == 23) {
                            for (0..B) |t| @memcpy(feats[t][HIDDEN .. 2 * HIDDEN], &cur[t]);
                        } else if (visit == 41) {
                            for (0..B) |t| @memcpy(feats[t][2 * HIDDEN .. 3 * HIDDEN], &cur[t]);
                        }
                    }
                }
                visit += 1;
            }
        }

        for (CORE_END..N_PHYS) |il| {
            self.runLayerVisitBatch(B, il, il, pos0, &cur, &blocks, &n_blocks, null, save_snaps);
            visit += 1;
        }

        var final_h: [B][HIDDEN]f32 = undefined;
        {
            var blk_t: [16][HIDDEN]f32 = undefined;
            var out_mixed: [1][HIDDEN]f32 = undefined;
            for (0..B) |t| {
                for (0..n_blocks) |bi| blk_t[bi] = blocks[bi][t];
                mixDepth(blk_t[0..n_blocks], &cur[t], self.out_res_query, 1, self.rms_eps, &out_mixed);
                q4.rmsNorm(&final_h[t], &out_mixed[0], self.out_norm, self.rms_eps);
                if (out_feats) |feats| {
                    @memcpy(feats[t][3 * HIDDEN .. 4 * HIDDEN], &final_h[t]);
                }
            }
        }

        if (out_logits == null and out_argmax.len == 0) return;

        if (out_logits) |ol| {
            const logits_pad = self.logits_pad[0 .. B * self.lm_head_rows];
            var fh_s: [B][]const f32 = undefined;
            var lp_s: [B][]f32 = undefined;
            inline for (0..B) |t| {
                fh_s[t] = &final_h[t];
                lp_s[t] = logits_pad[t * self.lm_head_rows .. (t + 1) * self.lm_head_rows];
            }
            matvecQ8PlanarPoolBatch(B, &self.pool, self.lm_head_q8p, fh_s, lp_s, self.lm_head_rows, HIDDEN);

            for (0..B) |t| {
                var best_id: u32 = 0;
                var best_v: f32 = -std.math.inf(f32);
                const row = lp_s[t];
                for (0..self.vocab_unpadded) |i| {
                    const v = FINAL_SOFTCAP * std.math.tanh(row[i] / FINAL_SOFTCAP);
                    ol[t * self.vocab_unpadded + i] = v;
                    if (v > best_v) {
                        best_v = v;
                        best_id = @intCast(i);
                    }
                }
                out_argmax[t] = best_id;
            }
        } else {
            const nb = HIDDEN / 32;
            var fq: [B][HIDDEN]i8 = undefined;
            var fd: [B][nb]f32 = undefined;
            var fz: [B][nb]f32 = undefined;
            var frefs: [B]q4.QuantXQ8Ref = undefined;
            inline for (0..B) |t| {
                frefs[t] = q4.quantizeXQ8(&final_h[t], &fq[t], &fd[t], &fz[t]);
            }
            const n_blks: usize = 24;
            var blk_best_v: [n_blks][B]f32 = @splat(@splat(-std.math.inf(f32)));
            var blk_best_id: [n_blks][B]u32 = @splat(@splat(0));
            const LmArgmaxBatchCtx = struct {
                w: []const u8,
                lm_rows: usize,
                v_unpad: usize,
                frefs: [B]q4.QuantXQ8Ref,
                bv: *[n_blks][B]f32,
                bi: *[n_blks][B]u32,
                fn run(b0: usize, b1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tot_g = (c.v_unpad + 3) / 4;
                    const per = (tot_g + n_blks - 1) / n_blks;
                    for (b0..b1) |bi| {
                        const g0 = bi * per;
                        if (g0 >= tot_g) continue;
                        const g1 = @min(g0 + per, tot_g);
                        var mv: [B]f32 = @splat(-std.math.inf(f32));
                        var mi: [B]u32 = @splat(0);
                        for (g0..g1) |gi| {
                            const r0 = gi * 4;
                            const res = q4.dotQ8Planar4xB(B, HIDDEN, c.w, c.lm_rows, r0, c.frefs);
                            inline for (0..4) |j| {
                                const tid = r0 + j;
                                if (tid < c.v_unpad) {
                                    inline for (0..B) |t| {
                                        if (res[j][t] > mv[t]) {
                                            mv[t] = res[j][t];
                                            mi[t] = @intCast(tid);
                                        }
                                    }
                                }
                            }
                        }
                        c.bv[bi] = mv;
                        c.bi[bi] = mi;
                    }
                }
            };
            const lctx = LmArgmaxBatchCtx{
                .w = self.lm_head_q8p, .lm_rows = self.lm_head_rows, .v_unpad = self.vocab_unpadded,
                .frefs = frefs, .bv = &blk_best_v, .bi = &blk_best_id,
            };
            self.pool.parallelForStep(n_blks, 1, LmArgmaxBatchCtx.run, @ptrCast(&lctx));
            for (0..B) |t| {
                var best_v: f32 = -std.math.inf(f32);
                var best_id: u32 = 0;
                for (0..n_blks) |bi| {
                    if (blk_best_v[bi][t] > best_v) {
                        best_v = blk_best_v[bi][t];
                        best_id = blk_best_id[bi][t];
                    }
                }
                out_argmax[t] = best_id;
            }
        }
    }

    pub fn stepBatch(
        self: *Inkling2Engine,
        tok_ids: []const u32,
        pos0: usize,
        out_logits: ?[]f32,
        out_feats: ?[][DFLASH_FEAT_DIM]f32,
        save_snaps: bool,
        out_argmax: []u32,
    ) void {
        std.debug.assert(tok_ids.len >= 1 and tok_ids.len <= 8);
        switch (tok_ids.len) {
            1 => self.stepBatchImpl(1, tok_ids, pos0, out_logits, out_feats, save_snaps, out_argmax),
            2 => self.stepBatchImpl(2, tok_ids, pos0, out_logits, out_feats, save_snaps, out_argmax),
            3 => self.stepBatchImpl(3, tok_ids, pos0, out_logits, out_feats, save_snaps, out_argmax),
            4 => self.stepBatchImpl(4, tok_ids, pos0, out_logits, out_feats, save_snaps, out_argmax),
            5 => self.stepBatchImpl(5, tok_ids, pos0, out_logits, out_feats, save_snaps, out_argmax),
            6 => self.stepBatchImpl(6, tok_ids, pos0, out_logits, out_feats, save_snaps, out_argmax),
            7 => self.stepBatchImpl(7, tok_ids, pos0, out_logits, out_feats, save_snaps, out_argmax),
            8 => self.stepBatchImpl(8, tok_ids, pos0, out_logits, out_feats, save_snaps, out_argmax),
            else => unreachable,
        }
    }
};

pub fn runInkling2Cli(
    a: std.mem.Allocator,
    npu_ctx: ?*const hrx.Context,
    freq: i64,
    xdna_path: [*:0]const u8,
    prompt: []const u8,
    max_tokens: usize,
    univ_b4_dir: ?[]const u8,
) !void {
    const t0 = nowUs(freq);
    var eng = try Inkling2Engine.initWithNpu(a, xdna_path, 2048, npu_ctx, univ_b4_dir);
    defer eng.deinit();
    const load_s = (nowUs(freq) - t0) / 1e6;

    const id_sys = eng.tok.piece_to_id.get("<|message_system|>") orelse return error.MissingSpecialToken;
    const id_usr = eng.tok.piece_to_id.get("<|message_user|>") orelse return error.MissingSpecialToken;
    const id_mdl = eng.tok.piece_to_id.get("<|message_model|>") orelse return error.MissingSpecialToken;
    const id_txt = eng.tok.piece_to_id.get("<|content_text|>") orelse return error.MissingSpecialToken;
    const id_end = eng.tok.piece_to_id.get("<|end_message|>") orelse return error.MissingSpecialToken;

    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(a);
    try ids.append(a, id_sys);
    try ids.append(a, id_txt);
    try eng.tok.encodeText("Thinking effort level: 0", &ids);
    try ids.append(a, id_end);
    try ids.append(a, id_usr);
    try ids.append(a, id_txt);
    try eng.tok.encodeText(prompt, &ids);
    try ids.append(a, id_end);
    try ids.append(a, id_mdl);
    try ids.append(a, id_txt);

    const t_pf0 = nowUs(freq);
    var next_tok: u32 = 0;
    var pf_pos: usize = 0;
    while (pf_pos < ids.items.len) {
        const chunk = @min(@as(usize, 8), ids.items.len - pf_pos);
        const is_last = (pf_pos + chunk == ids.items.len);
        var argmax_buf: [8]u32 = undefined;
        eng.stepBatch(ids.items[pf_pos .. pf_pos + chunk], pf_pos, null, null, false, if (is_last) argmax_buf[0..chunk] else &.{});
        if (is_last) next_tok = argmax_buf[chunk - 1];
        pf_pos += chunk;
    }
    const pf_ms = (nowUs(freq) - t_pf0) / 1000.0;

    const t_dec0 = nowUs(freq);
    var gen: usize = 0;
    var pos = ids.items.len;
    while (gen < max_tokens) : (gen += 1) {
        if (next_tok == eng.eos_id or next_tok == id_end) break;
        const piece = eng.tok.decodeToken(next_tok);
        printf("{s}", .{piece});
        next_tok = eng.stepToken(next_tok, pos, null);
        pos += 1;
    }
    const dec_ms = (nowUs(freq) - t_dec0) / 1000.0;
    printf("\n---\n[Inkling-2-Mini TriHelix v2.2] load={d:.2}s | pp={d} tok ({d:.1} ms) | dec={d} tok ({d:.1} ms, {d:.2} tok/s)\n", .{
        load_s, ids.items.len, pf_ms, gen, dec_ms, if (dec_ms > 0) @as(f64, @floatFromInt(gen)) / (dec_ms / 1000.0) else 0.0,
    });
    if (eng.prof_on and eng.prof_toks > 0) {
        const pt: f64 = @floatFromInt(eng.prof_toks);
        printf("[profile ms/tok] qkv={d:.2} ctrl={d:.2} attn={d:.2} out={d:.2} router={d:.2} moe={d:.2} lm={d:.2} misc={d:.2}\n", .{
            eng.us_qkv / (1000.0 * pt),
            eng.us_ctrl / (1000.0 * pt),
            eng.us_attn / (1000.0 * pt),
            eng.us_out / (1000.0 * pt),
            eng.us_router / (1000.0 * pt),
            eng.us_moe / (1000.0 * pt),
            eng.us_lm / (1000.0 * pt),
            eng.us_misc / (1000.0 * pt),
        });
    }
}

test "Inkling2 math primitives (situ, clipVec, mixDepth, convolve1d)" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), situElem(0.0, 1.0), 1e-6);
    var g16_a: [16]f32 = undefined;
    var u16_a: [16]f32 = undefined;
    for (0..16) |i| {
        g16_a[i] = -32.0 + @as(f32, @floatFromInt(i)) * 4.5;
        u16_a[i] = -40.0 + @as(f32, @floatFromInt(i)) * 5.5;
    }
    const sv16: [16]f32 = situVec16(g16_a, u16_a);
    for (0..16) |i| {
        try std.testing.expectApproxEqAbs(situElem(g16_a[i], u16_a[i]), sv16[i], 1e-5);
    }
    var v = [_]f32{ 3.0, 4.0, 0.0, 0.0 };
    clipVec(&v, null, 2.5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), v[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), v[1], 1e-5);

    var hist: [12]f32 = @splat(0.0);
    const cur = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const w = [_]f32{
        0, 0, 0, 1,
        0, 0, 0, 1,
        0, 0, 0, 1,
        0, 0, 0, 1,
    };
    var out: [4]f32 = undefined;
    convolve1d(&cur, &w, null, 0, &hist, &out);
    try std.testing.expectApproxEqAbs(2.0 / @sqrt(5.0), out[0], 1e-5);
}

test "Inkling2Engine runSdpaParallel supports >4096 context with sink softmax in F16 and Q8_32" {
    const a = std.testing.allocator;
    const n_ctx: usize = 4200; // exceeds legacy 4096 stack buffer
    const pos: usize = n_ctx - 1;
    const kq_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));

    var pool = q4.ThreadPool{};
    pool.init(4);
    defer pool.deinit();

    const k_f32 = try a.alloc(f32, n_ctx * KV_DIM);
    defer a.free(k_f32);
    const v_f32 = try a.alloc(f32, n_ctx * KV_DIM);
    defer a.free(v_f32);
    for (0..n_ctx * KV_DIM) |i| {
        const fi: f32 = @floatFromInt(i + 1);
        k_f32[i] = @sin(fi * 0.019) * 0.6;
        v_f32[i] = @cos(fi * 0.031) * 0.8;
    }

    var q_buf: [Q_DIM]f32 = undefined;
    for (0..Q_DIM) |i| q_buf[i] = @sin(@as(f32, @floatFromInt(i + 5)) * 0.067) * 0.7;
    var r_buf: [REL_DIM]f32 = undefined;
    for (0..REL_DIM) |i| r_buf[i] = @cos(@as(f32, @floatFromInt(i + 1)) * 0.13) * 0.4;
    var sink_buf: [N_HEAD]f32 = undefined;
    for (0..N_HEAD) |h| sink_buf[h] = -0.3 + 0.05 * @as(f32, @floatFromInt(h));
    const rel_bias = try a.alloc(f32, REL_EXTENT * D_REL);
    defer a.free(rel_bias);
    for (0..REL_EXTENT * D_REL) |i| rel_bias[i] = @sin(@as(f32, @floatFromInt(i)) * 0.023) * 0.2;

    // Exact F32 reference with virtual sink at 0.0
    var ref_out: [Q_DIM]f32 = @splat(0.0);
    const scores_ref = try a.alloc(f32, n_ctx);
    defer a.free(scores_ref);
    for (0..N_HEAD) |h| {
        const kvh = h / (N_HEAD / N_KV);
        const qh = q_buf[h * HD .. (h + 1) * HD];
        const rh = r_buf[h * D_REL .. (h + 1) * D_REL];
        const sink_h = sink_buf[h];
        var mx: f32 = 0.0;
        for (0..n_ctx) |kp| {
            var dot: f32 = 0.0;
            const koff = kp * KV_DIM + kvh * HD;
            for (0..HD) |d| dot += qh[d] * k_f32[koff + d];
            const dist = pos - kp;
            const rel_b: f32 = if (dist < REL_EXTENT) q4.dotF32(rel_bias[dist * D_REL .. (dist + 1) * D_REL], rh) else 0.0;
            const s = dot * kq_scale + rel_b - sink_h;
            scores_ref[kp] = s;
            if (s > mx) mx = s;
        }
        var sum_e: f32 = @exp(0.0 - mx);
        for (0..n_ctx) |kp| {
            scores_ref[kp] = @exp(scores_ref[kp] - mx);
            sum_e += scores_ref[kp];
        }
        const oh = ref_out[h * HD .. (h + 1) * HD];
        for (0..n_ctx) |kp| {
            const w = scores_ref[kp] / sum_e;
            const voff = kp * KV_DIM + kvh * HD;
            for (0..HD) |d| oh[d] += w * v_f32[voff + d];
        }
    }

    // F16 mode
    const k_f16 = try a.alloc(f16, n_ctx * KV_DIM);
    defer a.free(k_f16);
    const v_f16 = try a.alloc(f16, n_ctx * KV_DIM);
    defer a.free(v_f16);
    for (0..n_ctx) |p| {
        q4.storeF32ToF16(k_f16[p * KV_DIM ..][0..KV_DIM], k_f32[p * KV_DIM ..][0..KV_DIM]);
        q4.storeF32ToF16(v_f16[p * KV_DIM ..][0..KV_DIM], v_f32[p * KV_DIM ..][0..KV_DIM]);
    }
    var out_f16: [Q_DIM]f32 = undefined;
    Inkling2Engine.runSdpaParallel(&pool, .f16, &q_buf, &r_buf, &sink_buf, rel_bias, k_f16, v_f16, &.{}, &.{}, &.{}, &.{}, 0, 0, n_ctx, pos, kq_scale, &out_f16);
    for (0..Q_DIM) |i| try std.testing.expectApproxEqAbs(ref_out[i], out_f16[i], 2e-3);

    // Q8_32 mode
    const k_q8 = try a.alloc(i8, n_ctx * KV_DIM);
    defer a.free(k_q8);
    const k_sc = try a.alloc(f16, (n_ctx * KV_DIM) / 32);
    defer a.free(k_sc);
    const v_q8 = try a.alloc(i8, n_ctx * KV_DIM);
    defer a.free(v_q8);
    const v_sc = try a.alloc(f16, (n_ctx * KV_DIM) / 32);
    defer a.free(v_sc);
    for (0..n_ctx) |p| {
        kv_cache.quantizeF32ToQ8Block32(k_q8[p * KV_DIM ..][0..KV_DIM], k_sc[(p * KV_DIM) / 32 ..][0 .. KV_DIM / 32], k_f32[p * KV_DIM ..][0..KV_DIM]);
        kv_cache.quantizeF32ToQ8Block32(v_q8[p * KV_DIM ..][0..KV_DIM], v_sc[(p * KV_DIM) / 32 ..][0 .. KV_DIM / 32], v_f32[p * KV_DIM ..][0..KV_DIM]);
    }
    var out_q8: [Q_DIM]f32 = undefined;
    Inkling2Engine.runSdpaParallel(&pool, .q8, &q_buf, &r_buf, &sink_buf, rel_bias, &.{}, &.{}, k_q8, k_sc, v_q8, v_sc, 0, 0, n_ctx, pos, kq_scale, &out_q8);
    for (0..Q_DIM) |i| try std.testing.expectApproxEqAbs(ref_out[i], out_q8[i], 8e-3);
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

fn matvecExactF32Pool(pool: *q4.ThreadPool, w: []const f32, M: usize, K: usize, xs: []const f32, out_flat: []f32, n_toks: usize) void {
    const Ctx = struct {
        w: []const f32,
        K: usize,
        xs: []const f32,
        out: []f32,
        M: usize,
        n: usize,
        fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (r0..r1) |r| {
                const wr = c.w[r * c.K .. (r + 1) * c.K];
                for (0..c.n) |t| {
                    c.out[t * c.M + r] = q4.dotF32(wr, c.xs[t * c.K .. (t + 1) * c.K]);
                }
            }
        }
    };
    const ctx = Ctx{ .w = w, .K = K, .xs = xs, .out = out_flat, .M = M, .n = n_toks };
    pool.parallelForStep(M, 4, Ctx.run, @ptrCast(&ctx));
}

fn applyControlExactF32(
    pool: *q4.ThreadPool,
    n_toks: usize,
    cur: [][HIDDEN]f32,
    msg: [][HIDDEN]f32,
    w_dn: []const f32,
    w_gn: []const f32,
    w_fg: []const f32,
    out: [][HIDDEN]f32,
) void {
    const gate_in = std.heap.c_allocator.alloc(f32, n_toks * 2 * HIDDEN) catch unreachable;
    defer std.heap.c_allocator.free(gate_in);
    for (0..n_toks) |t| {
        rmsNormNoGamma(gate_in[t * 2 * HIDDEN .. t * 2 * HIDDEN + HIDDEN], &cur[t], 1e-6);
        rmsNormNoGamma(gate_in[t * 2 * HIDDEN + HIDDEN .. (t + 1) * 2 * HIDDEN], &msg[t], 1e-6);
    }
    const h = std.heap.c_allocator.alloc(f32, n_toks * GATE_RANK) catch unreachable;
    defer std.heap.c_allocator.free(h);
    matvecExactF32Pool(pool, w_dn, GATE_RANK, 2 * HIDDEN, gate_in, h, n_toks);
    const gain = std.heap.c_allocator.alloc(f32, n_toks * HIDDEN) catch unreachable;
    defer std.heap.c_allocator.free(gain);
    const forget = std.heap.c_allocator.alloc(f32, n_toks * HIDDEN) catch unreachable;
    defer std.heap.c_allocator.free(forget);
    matvecExactF32Pool(pool, w_gn, HIDDEN, GATE_RANK, h, gain, n_toks);
    matvecExactF32Pool(pool, w_fg, HIDDEN, GATE_RANK, h, forget, n_toks);
    for (0..n_toks) |t| {
        for (0..HIDDEN) |i| {
            const g = std.math.tanh(gain[t * HIDDEN + i]);
            const f = std.math.tanh(forget[t * HIDDEN + i]);
            out[t][i] = (1.0 - f) * cur[t][i] + g * msg[t][i];
        }
    }
}

fn runExactLayerVisitF32(
    a: std.mem.Allocator,
    pool: *q4.ThreadPool,
    gf: *gguf.GgufFile,
    raw_s: []u8,
    phys_idx: usize,
    rms_eps: f32,
    plens: [4]usize,
    total_toks: usize,
    cur: [][HIDDEN]f32,
    blocks: *[16][][HIDDEN]f32,
    n_blocks: *usize,
    messages: ?[]const [4][HIDDEN]f32,
) !void {
    const is_swa = ((phys_idx + 1) % 6 != 0);
    var nb: [96]u8 = undefined;

    const inpSA = try a.alloc([HIDDEN]f32, total_toks);
    defer a.free(inpSA);
    @memcpy(inpSA, cur);

    const inputs = try a.alloc([3][HIDDEN]f32, total_toks);
    defer a.free(inputs);
    for (0..total_toks) |t| {
        inputs[t] = .{ cur[t], cur[t], cur[t] };
    }

    if (phys_idx > 0) {
        const rq_rows: usize = if (is_swa) 1 else 3;
        const arq = try a.alloc(f32, rq_rows * HIDDEN);
        defer a.free(arq);
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_res_query.weight", .{phys_idx}), rq_rows, HIDDEN, raw_s, arq);
        var blk_t: [16][HIDDEN]f32 = undefined;
        var out_t: [3][HIDDEN]f32 = undefined;
        for (0..total_toks) |t| {
            for (0..n_blocks.*) |bi| blk_t[bi] = blocks[bi][t];
            mixDepth(blk_t[0..n_blocks.*], &cur[t], arq, rq_rows, rms_eps, out_t[0..rq_rows]);
            if (is_swa) {
                inputs[t] = .{ out_t[0], out_t[0], out_t[0] };
            } else {
                inputs[t] = out_t;
            }
        }
    }

    if (messages) |msgs| {
        const w_dn = try a.alloc(f32, GATE_RANK * 2 * HIDDEN);
        defer a.free(w_dn);
        const w_gn = try a.alloc(f32, HIDDEN * GATE_RANK);
        defer a.free(w_gn);
        const w_fg = try a.alloc(f32, HIDDEN * GATE_RANK);
        defer a.free(w_fg);
        const c_in = try a.alloc([HIDDEN]f32, total_toks);
        defer a.free(c_in);
        const c_msg = try a.alloc([HIDDEN]f32, total_toks);
        defer a.free(c_msg);
        const c_out = try a.alloc([HIDDEN]f32, total_toks);
        defer a.free(c_out);
        const cnames = [_][]const u8{ "q", "k", "v" };
        for (cnames, 0..) |cn, j| {
            try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.loop_{s}_ctrl_down.weight", .{ phys_idx, cn }), GATE_RANK, 2 * HIDDEN, raw_s, w_dn);
            try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.loop_{s}_ctrl_gain.weight", .{ phys_idx, cn }), HIDDEN, GATE_RANK, raw_s, w_gn);
            try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.loop_{s}_ctrl_forget.weight", .{ phys_idx, cn }), HIDDEN, GATE_RANK, raw_s, w_fg);
            for (0..total_toks) |t| {
                c_in[t] = inputs[t][j];
                c_msg[t] = msgs[t][j];
            }
            applyControlExactF32(pool, total_toks, c_in, c_msg, w_dn, w_gn, w_fg, c_out);
            for (0..total_toks) |t| inputs[t][j] = c_out[t];
        }
    }

    const inp0 = try a.alloc(f32, total_toks * HIDDEN);
    defer a.free(inp0);
    const inp1 = try a.alloc(f32, total_toks * HIDDEN);
    defer a.free(inp1);
    const inp2 = try a.alloc(f32, total_toks * HIDDEN);
    defer a.free(inp2);

    if (is_swa) {
        var anorm: [HIDDEN]f32 = undefined;
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_norm.weight", .{phys_idx}), 1, HIDDEN, raw_s, &anorm);
        for (0..total_toks) |t| {
            q4.rmsNorm(inp0[t * HIDDEN .. (t + 1) * HIDDEN], &inputs[t][0], &anorm, rms_eps);
            if (messages != null) {
                q4.rmsNorm(inp1[t * HIDDEN .. (t + 1) * HIDDEN], &inputs[t][1], &anorm, rms_eps);
                q4.rmsNorm(inp2[t * HIDDEN .. (t + 1) * HIDDEN], &inputs[t][2], &anorm, rms_eps);
            } else {
                @memcpy(inp1[t * HIDDEN .. (t + 1) * HIDDEN], inp0[t * HIDDEN .. (t + 1) * HIDDEN]);
                @memcpy(inp2[t * HIDDEN .. (t + 1) * HIDDEN], inp0[t * HIDDEN .. (t + 1) * HIDDEN]);
            }
        }
    } else {
        var qn: [HIDDEN]f32 = undefined;
        var kn: [HIDDEN]f32 = undefined;
        var vn: [HIDDEN]f32 = undefined;
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_q_inp_norm.weight", .{phys_idx}), 1, HIDDEN, raw_s, &qn);
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_k_inp_norm.weight", .{phys_idx}), 1, HIDDEN, raw_s, &kn);
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_v_inp_norm.weight", .{phys_idx}), 1, HIDDEN, raw_s, &vn);
        for (0..total_toks) |t| {
            q4.rmsNorm(inp0[t * HIDDEN .. (t + 1) * HIDDEN], &inputs[t][0], &qn, rms_eps);
            q4.rmsNorm(inp1[t * HIDDEN .. (t + 1) * HIDDEN], &inputs[t][1], &kn, rms_eps);
            q4.rmsNorm(inp2[t * HIDDEN .. (t + 1) * HIDDEN], &inputs[t][2], &vn, rms_eps);
        }
    }

    const q_all = try a.alloc(f32, total_toks * Q_DIM);
    defer a.free(q_all);
    const k_raw = try a.alloc(f32, total_toks * KV_DIM);
    defer a.free(k_raw);
    const v_raw = try a.alloc(f32, total_toks * KV_DIM);
    defer a.free(v_raw);
    const r_all = try a.alloc(f32, total_toks * REL_DIM);
    defer a.free(r_all);
    const sink_all = try a.alloc(f32, total_toks * N_HEAD);
    defer a.free(sink_all);
    const gate_all = try a.alloc(f32, total_toks * Q_DIM);
    defer a.free(gate_all);

    {
        const w_q = try a.alloc(f32, Q_DIM * HIDDEN);
        defer a.free(w_q);
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_q.weight", .{phys_idx}), Q_DIM, HIDDEN, raw_s, w_q);
        matvecExactF32Pool(pool, w_q, Q_DIM, HIDDEN, inp0, q_all, total_toks);

        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_gate.weight", .{phys_idx}), Q_DIM, HIDDEN, raw_s, w_q);
        matvecExactF32Pool(pool, w_q, Q_DIM, HIDDEN, inp0, gate_all, total_toks);
    }
    {
        const w_kv = try a.alloc(f32, KV_DIM * HIDDEN);
        defer a.free(w_kv);
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_k.weight", .{phys_idx}), KV_DIM, HIDDEN, raw_s, w_kv);
        matvecExactF32Pool(pool, w_kv, KV_DIM, HIDDEN, inp1, k_raw, total_toks);

        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_v.weight", .{phys_idx}), KV_DIM, HIDDEN, raw_s, w_kv);
        matvecExactF32Pool(pool, w_kv, KV_DIM, HIDDEN, inp2, v_raw, total_toks);
    }
    {
        const w_rel = try a.alloc(f32, REL_DIM * HIDDEN);
        defer a.free(w_rel);
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_rel.weight", .{phys_idx}), REL_DIM, HIDDEN, raw_s, w_rel);
        matvecExactF32Pool(pool, w_rel, REL_DIM, HIDDEN, inp0, r_all, total_toks);

        const w_sk = try a.alloc(f32, N_HEAD * HIDDEN);
        defer a.free(w_sk);
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_sink_proj.weight", .{phys_idx}), N_HEAD, HIDDEN, raw_s, w_sk);
        matvecExactF32Pool(pool, w_sk, N_HEAD, HIDDEN, inp0, sink_all, total_toks);
    }

    const k_dyn_all = try a.alloc(f32, total_toks * 32);
    defer a.free(k_dyn_all);
    const v_dyn_all = try a.alloc(f32, total_toks * 32);
    defer a.free(v_dyn_all);
    if (!is_swa) {
        const w_cp = try a.alloc(f32, 32 * HIDDEN);
        defer a.free(w_cp);
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_k_conv_proj.weight", .{phys_idx}), 32, HIDDEN, raw_s, w_cp);
        matvecExactF32Pool(pool, w_cp, 32, HIDDEN, inp1, k_dyn_all, total_toks);
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_v_conv_proj.weight", .{phys_idx}), 32, HIDDEN, raw_s, w_cp);
        matvecExactF32Pool(pool, w_cp, 32, HIDDEN, inp2, v_dyn_all, total_toks);
    }

    const w_kc = try a.alloc(f32, KV_DIM * 4);
    defer a.free(w_kc);
    const w_vc = try a.alloc(f32, KV_DIM * 4);
    defer a.free(w_vc);
    try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_k_conv.weight", .{phys_idx}), KV_DIM, 4, raw_s, w_kc);
    try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_v_conv.weight", .{phys_idx}), KV_DIM, 4, raw_s, w_vc);

    const k_all = try a.alloc(f32, total_toks * KV_DIM);
    defer a.free(k_all);
    const v_all = try a.alloc(f32, total_toks * KV_DIM);
    defer a.free(v_all);
    const hist_kv = try a.alloc(f32, KV_DIM * 3);
    defer a.free(hist_kv);

    const q_clip = try a.alloc(f32, N_HEAD * HD);
    defer a.free(q_clip);
    const r_clip = try a.alloc(f32, N_HEAD * D_REL);
    defer a.free(r_clip);
    const rel_bias = try a.alloc(f32, REL_EXTENT * D_REL);
    defer a.free(rel_bias);
    try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_q_clip.weight", .{phys_idx}), N_HEAD, HD, raw_s, q_clip);
    try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_rel_clip.weight", .{phys_idx}), N_HEAD, D_REL, raw_s, r_clip);
    try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_rel_bias.weight", .{phys_idx}), REL_EXTENT, D_REL, raw_s, rel_bias);

    const attn_out_all = try a.alloc(f32, total_toks * Q_DIM);
    defer a.free(attn_out_all);
    const kq_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));

    var tok_base: usize = 0;
    for (plens) |plen| {
        @memset(hist_kv, 0.0);
        for (0..plen) |pos| {
            const gt = tok_base + pos;
            convolve1d(k_raw[gt * KV_DIM .. (gt + 1) * KV_DIM], w_kc, if (is_swa) null else k_dyn_all[gt * 32 .. (gt + 1) * 32], N_KV, hist_kv, k_all[gt * KV_DIM .. (gt + 1) * KV_DIM]);
        }
        @memset(hist_kv, 0.0);
        for (0..plen) |pos| {
            const gt = tok_base + pos;
            convolve1d(v_raw[gt * KV_DIM .. (gt + 1) * KV_DIM], w_vc, if (is_swa) null else v_dyn_all[gt * 32 .. (gt + 1) * 32], N_KV, hist_kv, v_all[gt * KV_DIM .. (gt + 1) * KV_DIM]);
        }
        for (0..plen) |pos| {
            const gt = tok_base + pos;
            const tau: f32 = if (!is_swa) 1.0 + LOG_ALPHA * @log(@max(@as(f32, 1.0), (@as(f32, @floatFromInt(pos + 1))) / LOG_FLOOR)) else 1.0;
            for (0..N_HEAD) |h| {
                clipVec(q_all[gt * Q_DIM + h * HD .. gt * Q_DIM + (h + 1) * HD], q_clip[h * HD .. (h + 1) * HD], QK_CLIP);
                clipVec(r_all[gt * REL_DIM + h * D_REL .. gt * REL_DIM + (h + 1) * D_REL], r_clip[h * D_REL .. (h + 1) * D_REL], REL_CLIP);
                if (!is_swa) {
                    for (q_all[gt * Q_DIM + h * HD .. gt * Q_DIM + (h + 1) * HD]) |*x| x.* *= tau;
                    for (r_all[gt * REL_DIM + h * D_REL .. gt * REL_DIM + (h + 1) * D_REL]) |*x| x.* *= tau;
                }
            }
            for (0..N_KV) |kvh| {
                clipVec(k_all[gt * KV_DIM + kvh * HD .. gt * KV_DIM + (kvh + 1) * HD], null, QK_CLIP);
                rmsNormNoGamma(v_all[gt * KV_DIM + kvh * HD .. gt * KV_DIM + (kvh + 1) * HD], v_all[gt * KV_DIM + kvh * HD .. gt * KV_DIM + (kvh + 1) * HD], rms_eps);
            }
        }
        for (0..plen) |pos| {
            const gt = tok_base + pos;
            const start_pos: usize = if (is_swa and pos >= SWA_WIN) pos - SWA_WIN + 1 else 0;
            const n_kv_ctx = pos - start_pos + 1;
            for (0..N_HEAD) |h| {
                const kvh = h / (N_HEAD / N_KV);
                const qh = q_all[gt * Q_DIM + h * HD .. gt * Q_DIM + (h + 1) * HD];
                const rh = r_all[gt * REL_DIM + h * D_REL .. gt * REL_DIM + (h + 1) * D_REL];
                const sink_h = sink_all[gt * N_HEAD + h];
                var scores: [1024]f32 = undefined;
                var mx: f32 = 0.0;
                for (0..n_kv_ctx) |ti| {
                    const kp = start_pos + ti;
                    const gkp = tok_base + kp;
                    var s = q4.dotF32(qh, k_all[gkp * KV_DIM + kvh * HD .. gkp * KV_DIM + (kvh + 1) * HD]) * kq_scale;
                    const dist = pos - kp;
                    const rel_b: f32 = if (dist < REL_EXTENT) q4.dotF32(rel_bias[dist * D_REL .. (dist + 1) * D_REL], rh) else 0.0;
                    s += rel_b - sink_h;
                    scores[ti] = s;
                    if (s > mx) mx = s;
                }
                var sum: f32 = @exp(0.0 - mx);
                for (0..n_kv_ctx) |ti| {
                    scores[ti] = @exp(scores[ti] - mx);
                    sum += scores[ti];
                }
                const inv_sum = 1.0 / sum;
                const oh = attn_out_all[gt * Q_DIM + h * HD .. gt * Q_DIM + (h + 1) * HD];
                @memset(oh, 0.0);
                for (0..n_kv_ctx) |ti| {
                    const w = scores[ti] * inv_sum;
                    const gkp = tok_base + start_pos + ti;
                    const vh = v_all[gkp * KV_DIM + kvh * HD .. gkp * KV_DIM + (kvh + 1) * HD];
                    for (0..HD) |d| oh[d] += w * vh[d];
                }
            }
        }
        tok_base += plen;
    }

    for (0..total_toks * Q_DIM) |i| attn_out_all[i] *= sigmoid(gate_all[i]);
    const attn_proj_all = try a.alloc(f32, total_toks * HIDDEN);
    defer a.free(attn_proj_all);
    {
        const w_o = try a.alloc(f32, HIDDEN * Q_DIM);
        defer a.free(w_o);
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_output.weight", .{phys_idx}), HIDDEN, Q_DIM, raw_s, w_o);
        matvecExactF32Pool(pool, w_o, HIDDEN, Q_DIM, attn_out_all, attn_proj_all, total_toks);
    }
    const w_pc = try a.alloc(f32, HIDDEN * 4);
    defer a.free(w_pc);
    try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_post_conv.weight", .{phys_idx}), HIDDEN, 4, raw_s, w_pc);
    const hist_h = try a.alloc(f32, HIDDEN * 3);
    defer a.free(hist_h);

    tok_base = 0;
    for (plens) |plen| {
        @memset(hist_h, 0.0);
        for (0..plen) |pos| {
            const gt = tok_base + pos;
            var conv_out: [HIDDEN]f32 = undefined;
            convolve1d(attn_proj_all[gt * HIDDEN .. (gt + 1) * HIDDEN], w_pc, null, 0, hist_h, &conv_out);
            if (phys_idx % ATTN_RES_BLOCK == 0) {
                cur[gt] = conv_out;
            } else {
                for (0..HIDDEN) |i| cur[gt][i] = inpSA[gt][i] + conv_out[i];
            }
        }
        tok_base += plen;
    }
    if (phys_idx % ATTN_RES_BLOCK == 0) {
        @memcpy(blocks[n_blocks.*], inpSA);
        n_blocks.* += 1;
    }

    const ffn_inp = try a.alloc([HIDDEN]f32, total_toks);
    defer a.free(ffn_inp);
    @memcpy(ffn_inp, cur);

    {
        var frq: [HIDDEN]f32 = undefined;
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_res_query.weight", .{phys_idx}), 1, HIDDEN, raw_s, &frq);
        var blk_t: [16][HIDDEN]f32 = undefined;
        var out_t: [1][HIDDEN]f32 = undefined;
        for (0..total_toks) |t| {
            for (0..n_blocks.*) |bi| blk_t[bi] = blocks[bi][t];
            mixDepth(blk_t[0..n_blocks.*], &cur[t], &frq, 1, rms_eps, &out_t);
            cur[t] = out_t[0];
        }
    }

    if (messages) |msgs| {
        const w_dn = try a.alloc(f32, GATE_RANK * 2 * HIDDEN);
        defer a.free(w_dn);
        const w_gn = try a.alloc(f32, HIDDEN * GATE_RANK);
        defer a.free(w_gn);
        const w_fg = try a.alloc(f32, HIDDEN * GATE_RANK);
        defer a.free(w_fg);
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.loop_ffn_ctrl_down.weight", .{phys_idx}), GATE_RANK, 2 * HIDDEN, raw_s, w_dn);
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.loop_ffn_ctrl_gain.weight", .{phys_idx}), HIDDEN, GATE_RANK, raw_s, w_gn);
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.loop_ffn_ctrl_forget.weight", .{phys_idx}), HIDDEN, GATE_RANK, raw_s, w_fg);
        const c_msg = try a.alloc([HIDDEN]f32, total_toks);
        defer a.free(c_msg);
        for (0..total_toks) |t| c_msg[t] = msgs[t][3];
        applyControlExactF32(pool, total_toks, cur, c_msg, w_dn, w_gn, w_fg, cur);
    }

    const ffn_normed = try a.alloc([HIDDEN]f32, total_toks);
    defer a.free(ffn_normed);
    {
        var fnw: [HIDDEN]f32 = undefined;
        try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.weight", .{phys_idx}), 1, HIDDEN, raw_s, &fnw);
        for (0..total_toks) |t| q4.rmsNorm(&ffn_normed[t], &cur[t], &fnw, rms_eps);
    }

    // Router
    const r_w = try a.alloc(f32, N_EXP * HIDDEN);
    defer a.free(r_w);
    try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp.weight", .{phys_idx}), N_EXP, HIDDEN, raw_s, r_w);
    var epb: [N_EXP]f32 = undefined;
    try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.exp_probs_b.bias", .{phys_idx}), 1, N_EXP, raw_s, &epb);

    const top_idx = try a.alloc([TOP_K]usize, total_toks);
    defer a.free(top_idx);
    const top_w = try a.alloc([TOP_K]f32, total_toks);
    defer a.free(top_w);
    var exp_used: [N_EXP]bool = @splat(false);

    for (0..total_toks) |t| {
        var r_probs: [N_EXP]f32 = undefined;
        var r_scores: [N_EXP]f32 = undefined;
        for (0..N_EXP) |e| {
            const p = sigmoid(q4.dotF32(r_w[e * HIDDEN .. (e + 1) * HIDDEN], &ffn_normed[t]));
            r_probs[e] = p;
            r_scores[e] = p + epb[e];
        }
        var w_sum: f32 = 0.0;
        for (0..TOP_K) |k| {
            var best_e: usize = 0;
            var best_s: f32 = -std.math.inf(f32);
            for (0..N_EXP) |e| {
                if (r_scores[e] > best_s) {
                    best_s = r_scores[e];
                    best_e = e;
                }
            }
            top_idx[t][k] = best_e;
            exp_used[best_e] = true;
            r_scores[best_e] = -std.math.inf(f32);
            top_w[t][k] = r_probs[best_e];
            w_sum += top_w[t][k];
        }
        const w_inv = ROUTE_SCALE / (w_sum + 1e-20);
        for (0..TOP_K) |k| top_w[t][k] *= w_inv;
    }

    const moe_sum = try a.alloc([HIDDEN]f32, total_toks);
    defer a.free(moe_sum);
    for (moe_sum) |*m| m.* = @splat(0.0);

    const tgu = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_up_exps.weight", .{phys_idx})).?;
    const tdn = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down_exps.weight", .{phys_idx})).?;
    const gu_w = try a.alloc(f32, 2 * EXP_FF * HIDDEN);
    defer a.free(gu_w);
    const dn_w = try a.alloc(f32, HIDDEN * EXP_FF);
    defer a.free(dn_w);

    for (0..N_EXP) |e| {
        if (!exp_used[e]) continue;
        try gf.readRowsF32(tgu, e * (2 * EXP_FF), 2 * EXP_FF, raw_s, gu_w);
        try gf.readRowsF32(tdn, e * HIDDEN, HIDDEN, raw_s, dn_w);

        for (0..total_toks) |t| {
            var matched_w: ?f32 = null;
            for (0..TOP_K) |k| {
                if (top_idx[t][k] == e) {
                    matched_w = top_w[t][k];
                    break;
                }
            }
            if (matched_w) |mw| {
                var act: [EXP_FF]f32 = undefined;
                for (0..EXP_FF) |i| {
                    const g = q4.dotF32(gu_w[i * HIDDEN .. (i + 1) * HIDDEN], &ffn_normed[t]);
                    const u = q4.dotF32(gu_w[(EXP_FF + i) * HIDDEN .. (EXP_FF + i + 1) * HIDDEN], &ffn_normed[t]);
                    act[i] = situElem(g, u);
                }
                for (0..HIDDEN) |i| {
                    moe_sum[t][i] += mw * q4.dotF32(dn_w[i * EXP_FF .. (i + 1) * EXP_FF], &act);
                }
            }
        }
    }

    try readGgufFullF32(gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_post_conv.weight", .{phys_idx}), HIDDEN, 4, raw_s, w_pc);
    tok_base = 0;
    for (plens) |plen| {
        @memset(hist_h, 0.0);
        for (0..plen) |pos| {
            const gt = tok_base + pos;
            var conv_out: [HIDDEN]f32 = undefined;
            convolve1d(&moe_sum[gt], w_pc, null, 0, hist_h, &conv_out);
            for (0..HIDDEN) |i| cur[gt][i] = ffn_inp[gt][i] + conv_out[i];
        }
        tok_base += plen;
    }
}

fn evalKlSaveGgufRefInkling2(a: std.mem.Allocator, freq: i64, gguf_path: [*:0]const u8, ref_path: [*:0]const u8) !void {
    const t0 = nowUs(freq);
    var gf = try gguf.GgufFile.openWithMeta(a, gguf_path);
    defer gf.close();
    var tok = try tok_mod.Tokenizer.loadFromGguf(a, &gf);
    defer tok.deinit();

    const rms_eps: f32 = gf.getF32("inkling2_loop.attention.layer_norm_rms_epsilon") orelse 1e-6;
    const vocab_unpadded: usize = gf.getU32("inkling2_loop.vocab_size_unpadded") orelse VOCAB_UNPADDED;

    var all_ids = std.ArrayList(u32).empty;
    defer all_ids.deinit(a);
    var plens: [4]usize = undefined;
    for (KL_EVAL_PROMPTS, 0..) |pr, pi| {
        const s0 = all_ids.items.len;
        try tok.encodeText(pr, &all_ids);
        plens[pi] = all_ids.items.len - s0;
    }
    const total_toks = all_ids.items.len;
    const n_preds = total_toks - 4;
    printf("[eval-kl-inkling2] Computing exact FP32 reference from GGUF ({d} toks, {d} preds, V={d})...\n", .{
        total_toks, n_preds, vocab_unpadded,
    });

    var pool = q4.ThreadPool{};
    pool.init(16);
    defer pool.deinit();

    const raw_s = try a.alloc(u8, 64 * 1024 * 1024);
    defer a.free(raw_s);

    const cur = try a.alloc([HIDDEN]f32, total_toks);
    defer a.free(cur);
    {
        const emb_ti = gf.findTensor("token_embd.weight") orelse return error.MissingEmbeddings;
        var emb_norm: [HIDDEN]f32 = undefined;
        try readGgufFullF32(&gf, "token_embd_norm.weight", 1, HIDDEN, raw_s, &emb_norm);
        var tmp_row: [HIDDEN]f32 = undefined;
        for (all_ids.items, 0..) |tid, t| {
            try gf.readRowsF32(emb_ti, tid, 1, raw_s, &tmp_row);
            q4.rmsNorm(&cur[t], &tmp_row, &emb_norm, rms_eps);
        }
    }

    var blocks: [16][][HIDDEN]f32 = undefined;
    for (0..16) |bi| blocks[bi] = try a.alloc([HIDDEN]f32, total_toks);
    defer for (0..16) |bi| a.free(blocks[bi]);
    var n_blocks: usize = 0;

    for (0..CORE_START) |il| {
        try runExactLayerVisitF32(a, &pool, &gf, raw_s, il, rms_eps, plens, total_toks, cur, &blocks, &n_blocks, null);
    }

    const prelude = try a.alloc([HIDDEN]f32, total_toks);
    defer a.free(prelude);
    @memcpy(prelude, cur);
    const prelude_n_blocks = n_blocks;
    var prelude_blocks: [16][][HIDDEN]f32 = undefined;
    for (0..16) |bi| {
        prelude_blocks[bi] = try a.alloc([HIDDEN]f32, total_toks);
        if (bi < prelude_n_blocks) @memcpy(prelude_blocks[bi], blocks[bi]);
    }
    defer for (0..16) |bi| a.free(prelude_blocks[bi]);

    const bank_out = try a.alloc([HIDDEN]f32, total_toks);
    defer a.free(bank_out);
    const msgs = try a.alloc([4][HIDDEN]f32, total_toks);
    defer a.free(msgs);
    var bank: [16][][HIDDEN]f32 = undefined;
    for (0..16) |bi| bank[bi] = try a.alloc([HIDDEN]f32, total_toks);
    defer for (0..16) |bi| a.free(bank[bi]);

    for (0..N_PASSES) |pass| {
        var n_bank: usize = 0;
        if (pass > 0) {
            const start_b = prelude_n_blocks + 1;
            if (n_blocks > start_b) {
                n_bank = n_blocks - start_b;
                for (0..n_bank) |bi| @memcpy(bank[bi], blocks[start_b + bi]);
            }
            @memcpy(bank_out, cur);
            @memcpy(cur, prelude);
            n_blocks = prelude_n_blocks;
            for (0..n_blocks) |bi| @memcpy(blocks[bi], prelude_blocks[bi]);
        }
        for (CORE_START..CORE_END) |ip| {
            if (pass == 0) {
                try runExactLayerVisitF32(a, &pool, &gf, raw_s, ip, rms_eps, plens, total_toks, cur, &blocks, &n_blocks, null);
            } else {
                var nb: [96]u8 = undefined;
                var mq: [4 * HIDDEN]f32 = undefined;
                try readGgufFullF32(&gf, try std.fmt.bufPrint(&nb, "blk.{d}.loop_msg_query.weight", .{ip}), 4, HIDDEN, raw_s, &mq);
                var blk_t: [16][HIDDEN]f32 = undefined;
                for (0..total_toks) |t| {
                    for (0..n_bank) |bi| blk_t[bi] = bank[bi][t];
                    mixDepth(blk_t[0..n_bank], &bank_out[t], &mq, 4, rms_eps, &msgs[t]);
                }
                try runExactLayerVisitF32(a, &pool, &gf, raw_s, ip, rms_eps, plens, total_toks, cur, &blocks, &n_blocks, msgs);
            }
        }
        printf("  exact FP32 pass {d}/{d} done ({d:.1} s)...\n", .{ pass + 1, N_PASSES, (nowUs(freq) - t0) / 1e6 });
    }

    for (CORE_END..N_PHYS) |il| {
        try runExactLayerVisitF32(a, &pool, &gf, raw_s, il, rms_eps, plens, total_toks, cur, &blocks, &n_blocks, null);
    }

    // Final output norm & LM head
    var out_rq: [HIDDEN]f32 = undefined;
    var out_nw: [HIDDEN]f32 = undefined;
    try readGgufFullF32(&gf, "output_res_query.weight", 1, HIDDEN, raw_s, &out_rq);
    try readGgufFullF32(&gf, "output_norm.weight", 1, HIDDEN, raw_s, &out_nw);

    const pred_h = try a.alloc([HIDDEN]f32, n_preds);
    defer a.free(pred_h);
    {
        var p_idx: usize = 0;
        var tok_base: usize = 0;
        var blk_t: [16][HIDDEN]f32 = undefined;
        var out_m: [1][HIDDEN]f32 = undefined;
        for (plens) |plen| {
            for (0..plen - 1) |pos| {
                const gt = tok_base + pos;
                for (0..n_blocks) |bi| blk_t[bi] = blocks[bi][gt];
                mixDepth(blk_t[0..n_blocks], &cur[gt], &out_rq, 1, rms_eps, &out_m);
                q4.rmsNorm(&pred_h[p_idx], &out_m[0], &out_nw, rms_eps);
                p_idx += 1;
            }
            tok_base += plen;
        }
    }

    const ref_logp = try a.alloc(f32, n_preds * vocab_unpadded);
    defer a.free(ref_logp);
    {
        const lm_ti = gf.findTensor("output.weight") orelse gf.findTensor("token_embd.weight").?;
        const chunk_rows: usize = 2048;
        const lm_w = try a.alloc(f32, chunk_rows * HIDDEN);
        defer a.free(lm_w);
        const logits_chunk = try a.alloc(f32, n_preds * chunk_rows);
        defer a.free(logits_chunk);

        var r0: usize = 0;
        while (r0 < vocab_unpadded) {
            const nr = @min(chunk_rows, vocab_unpadded - r0);
            try gf.readRowsF32(lm_ti, r0, nr, raw_s, lm_w[0 .. nr * HIDDEN]);
            const Ctx = struct {
                w: []const f32,
                ph: []const [HIDDEN]f32,
                out: []f32,
                nr: usize,
                fn run(ri0: usize, ri1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (ri0..ri1) |ri| {
                        const wr = c.w[ri * HIDDEN .. (ri + 1) * HIDDEN];
                        for (c.ph, 0..) |*h, pi| {
                            const v = q4.dotF32(wr, h);
                            c.out[pi * c.nr + ri] = FINAL_SOFTCAP * std.math.tanh(v / FINAL_SOFTCAP);
                        }
                    }
                }
            };
            const ctx = Ctx{ .w = lm_w[0 .. nr * HIDDEN], .ph = pred_h, .out = logits_chunk, .nr = nr };
            pool.parallelForStep(nr, 8, Ctx.run, @ptrCast(&ctx));
            for (0..n_preds) |pi| {
                @memcpy(ref_logp[pi * vocab_unpadded + r0 .. pi * vocab_unpadded + r0 + nr], logits_chunk[pi * nr .. (pi + 1) * nr]);
            }
            r0 += nr;
        }
    }

    var nll_sum: f64 = 0.0;
    {
        var p_idx: usize = 0;
        var tok_base: usize = 0;
        for (plens) |plen| {
            for (0..plen - 1) |pos| {
                const target_id = all_ids.items[tok_base + pos + 1];
                const row = ref_logp[p_idx * vocab_unpadded .. (p_idx + 1) * vocab_unpadded];
                var mx: f32 = -std.math.inf(f32);
                for (row) |v| {
                    if (v > mx) mx = v;
                }
                var sum_exp: f64 = 0.0;
                for (row) |v| sum_exp += @exp(@as(f64, v - mx));
                const log_z: f32 = mx + @as(f32, @floatCast(@log(sum_exp)));
                for (row) |*v| v.* -= log_z;
                nll_sum -= @as(f64, row[target_id]);
                p_idx += 1;
            }
            tok_base += plen;
        }
    }
    const ref_ppl = @exp(nll_sum / @as(f64, @floatFromInt(n_preds)));

    const hdr = KlRefHeader{
        .n_prompts = 4,
        .n_preds = @intCast(n_preds),
        .vocab_size = @intCast(vocab_unpadded),
        .total_toks = @intCast(total_toks),
        .plens = .{ @intCast(plens[0]), @intCast(plens[1]), @intCast(plens[2]), @intCast(plens[3]) },
    };
    const fh = win.CreateFileA(ref_path, win.GENERIC_WRITE, 0, null, win.CREATE_ALWAYS, win.FILE_ATTRIBUTE_NORMAL, null);
    if (@intFromPtr(fh) == win.INVALID_HANDLE_VALUE) return error.IoFailed;
    defer _ = win.CloseHandle(fh);
    var wr: win.DWORD = 0;
    _ = win.WriteFile(fh, @ptrCast(&hdr), @sizeOf(KlRefHeader), &wr, null);
    _ = win.WriteFile(fh, @ptrCast(all_ids.items.ptr), @intCast(total_toks * 4), &wr, null);
    const lp_bytes = std.mem.sliceAsBytes(ref_logp);
    var off: usize = 0;
    while (off < lp_bytes.len) {
        const chunk: win.DWORD = @intCast(@min(lp_bytes.len - off, 64 * 1024 * 1024));
        _ = win.WriteFile(fh, lp_bytes.ptr + off, chunk, &wr, null);
        off += chunk;
    }

    printf("[eval-kl-inkling2] Saved exact FP32 reference in {d:.1} s | Ref PPL={d:.4} ({d} preds)\n", .{
        (nowUs(freq) - t0) / 1e6, ref_ppl, n_preds,
    });
}

fn evalKlCompareRefInkling2(a: std.mem.Allocator, npu_ctx: ?*const hrx.Context, freq: i64, xdna_path: [*:0]const u8, ref_path: [*:0]const u8, univ_b4_dir: ?[]const u8) !void {
    const fh = win.CreateFileA(ref_path, win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
    if (@intFromPtr(fh) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
    defer _ = win.CloseHandle(fh);

    var hdr: KlRefHeader = undefined;
    var rd: win.DWORD = 0;
    if (win.ReadFile(fh, @ptrCast(&hdr), @sizeOf(KlRefHeader), &rd, null) == 0 or rd != @sizeOf(KlRefHeader)) return error.IoFailed;
    if (!std.mem.eql(u8, &hdr.magic, "KLREF001")) return error.InvalidKlRef;

    const all_ids = try a.alloc(u32, hdr.total_toks);
    defer a.free(all_ids);
    _ = win.ReadFile(fh, @ptrCast(all_ids.ptr), @intCast(hdr.total_toks * 4), &rd, null);

    const ref_logp = try a.alloc(f32, @as(usize, hdr.n_preds) * hdr.vocab_size);
    defer a.free(ref_logp);
    const lp_bytes = std.mem.sliceAsBytes(ref_logp);
    var off: usize = 0;
    while (off < lp_bytes.len) {
        const chunk: win.DWORD = @intCast(@min(lp_bytes.len - off, 64 * 1024 * 1024));
        _ = win.ReadFile(fh, lp_bytes.ptr + off, chunk, &rd, null);
        off += chunk;
    }

    const t0 = nowUs(freq);
    var eng = try Inkling2Engine.initWithNpu(a, xdna_path, 256, npu_ctx, univ_b4_dir);
    defer eng.deinit();

    const logits = try a.alloc(f32, eng.vocab_unpadded);
    defer a.free(logits);
    const kls = try a.alloc(f64, hdr.n_preds);
    defer a.free(kls);

    var p_idx: usize = 0;
    var tok_base: usize = 0;
    var ref_nll: f64 = 0.0;
    var cand_nll: f64 = 0.0;
    var top1_hits: usize = 0;
    var top5_hits: usize = 0;

    for (hdr.plens, 0..) |plen_u32, pi| {
        const plen: usize = plen_u32;
        eng.resetState();
        for (0..plen) |pos| {
            const tid = all_ids[tok_base + pos];
            const cand_top1 = eng.stepToken(tid, pos, logits);
            if (pos + 1 < plen) {
                const target_id = all_ids[tok_base + pos + 1];
                const r_row = ref_logp[p_idx * hdr.vocab_size .. (p_idx + 1) * hdr.vocab_size];

                var mx: f32 = -std.math.inf(f32);
                for (logits) |v| {
                    if (v > mx) mx = v;
                }
                var sum_exp: f64 = 0.0;
                for (logits) |v| sum_exp += @exp(@as(f64, v - mx));
                const log_z: f32 = mx + @as(f32, @floatCast(@log(sum_exp)));

                var kl: f64 = 0.0;
                var ref_best: u32 = 0;
                var ref_best_v: f32 = -std.math.inf(f32);
                for (0..hdr.vocab_size) |v| {
                    const lr = r_row[v];
                    if (lr > ref_best_v) {
                        ref_best_v = lr;
                        ref_best = @intCast(v);
                    }
                    const lc = logits[v] - log_z;
                    const p = @exp(@as(f64, lr));
                    if (p > 1e-12) kl += p * @as(f64, lr - lc);
                }
                kls[p_idx] = @max(0.0, kl);
                ref_nll -= @as(f64, r_row[target_id]);
                cand_nll -= @as(f64, logits[target_id] - log_z);
                if (cand_top1 == ref_best) top1_hits += 1;

                // Top-5 overlap check
                var rank_gt: usize = 0;
                const cand_score_of_ref = logits[ref_best] - log_z;
                for (0..hdr.vocab_size) |v| {
                    if ((logits[v] - log_z) > cand_score_of_ref) rank_gt += 1;
                }
                if (rank_gt < 5) top5_hits += 1;

                p_idx += 1;
            }
        }
        tok_base += plen;
        printf("  [eval-kl-inkling2] prompt {d}/4 done ({d} toks, {d:.1} s)\n", .{ pi + 1, plen, (nowUs(freq) - t0) / 1e6 });
    }

    var kl_sum: f64 = 0.0;
    for (kls) |k| kl_sum += k;
    std.mem.sort(f64, kls, {}, std.sort.asc(f64));
    const nf: f64 = @floatFromInt(hdr.n_preds);
    const ref_ppl = @exp(ref_nll / nf);
    const cand_ppl = @exp(cand_nll / nf);
    printf(
        \\[eval-kl-inkling2] {s} ({d:.1} s, {d} preds):
        \\  Mean KL   = {d:.6} nats | Median = {d:.6} | P95 = {d:.6} | Max = {d:.6}
        \\  Ref PPL   = {d:.4}     | Cand PPL = {d:.4} (dPPL = {d:.4})
        \\  Top-1 Agr = {d:.2}%     | Top-5 Agr = {d:.2}%
        \\
    , .{
        std.mem.span(xdna_path),
        (nowUs(freq) - t0) / 1e6,
        hdr.n_preds,
        kl_sum / nf,
        kls[hdr.n_preds / 2],
        kls[(hdr.n_preds * 95) / 100],
        kls[hdr.n_preds - 1],
        ref_ppl,
        cand_ppl,
        cand_ppl - ref_ppl,
        100.0 * @as(f64, @floatFromInt(top1_hits)) / nf,
        100.0 * @as(f64, @floatFromInt(top5_hits)) / nf,
    });
}

pub fn runEvalKlInkling2(a: std.mem.Allocator, npu_ctx: ?*const hrx.Context, freq: i64, model_path: [*:0]const u8, mode_flag: []const u8, ref_path: [*:0]const u8, univ_b4_dir: ?[]const u8) !void {
    if (std.mem.eql(u8, mode_flag, "--save-ref")) {
        try evalKlSaveGgufRefInkling2(a, freq, model_path, ref_path);
    } else if (std.mem.eql(u8, mode_flag, "--compare-ref")) {
        try evalKlCompareRefInkling2(a, npu_ctx, freq, model_path, ref_path, univ_b4_dir);
    } else {
        printf("Unknown eval-kl-inkling2 mode '{s}' (expected --save-ref or --compare-ref)\n", .{mode_flag});
        return error.InvalidArguments;
    }
}
