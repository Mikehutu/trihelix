//! Full end-to-end `hunyuan-dense` (Tencent Hy-MT3-1.8B / Hy-MT2-1.8B / HY-MT1.5-1.8B)
//! inference engine on AMD XDNA 2 (AIE2P) NPU + Zen 5 AVX-512 VNNI.
//!
//! Architecture (`HunYuanDenseV1ForCausalLM`, 32L, H=2048, FF=6144, 16Q/4KV, head_dim=128):
//!   - Runs 100% of linear projections across all 32 layers on existing Universal Single-PDI
//!     XDNA 2 kernels (`build-univ-b4` for B=1..4, optional `build-univ-b16` for B=16 prefill)
//!     with ZERO padding and ZERO GPU usage:
//!       * QKV (3072x2048) -> Dual8 (6144x2048, mi=8) -> `txn_b4/b16_proj_6144x2048.bin`
//!       * O   (2048x2048) -> Dual8 (4096x2048, mi=8) -> `txn_b4/b16_proj_4096x2048.bin`
//!       * GU  (12288x2048) -> MSE IRON INT4 (mi=8)   -> `txn_b4/b16_gdn_qkvz.bin`
//!       * Down_lo (2048x4096) -> MSE IRON INT4 (mi=4) -> `txn_b4/b16_attn_gdn_out.bin`
//!       * Down_hi (2048x2048) -> Dual8 (4096x2048)   -> `txn_b4/b16_proj_4096x2048.bin`
//!   - Tied `token_embd.q8p` (`Planar Q8_BF16`, ~263 MB) serves both embedding lookup and
//!     lossless 8-bit LM head across all 120,818 multilingual tokens on Zen 5 AVX-512 VNNI.
//!   - Exact HunYuanDense attention order: NeoX RoPE (`rope_theta=11158840`) BEFORE per-head QK-Norm!
//!   - Also supports pure-CPU AVX-512 fallback (`univ_dir = "cpu"`) on Linux/Windows without `/dev/accel`.

const std = @import("std");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const gguf = @import("gguf.zig");
const xfmt = @import("xdna_format.zig");
const tok_mod = @import("tokenizer.zig");
const q4 = @import("qwen4_ops.zig");
const kv_cache = @import("kv_cache.zig");
const sampling = @import("sampling.zig");
const win = hrx.win;

pub const HIDDEN: usize = 2048;
pub const FFN_DIM: usize = 6144;
pub const N_HEADS: usize = 16;
pub const N_KV: usize = 4;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = N_HEADS * HEAD_DIM; // 2048
pub const KV_DIM: usize = N_KV * HEAD_DIM; // 512
pub const QKV_DIM: usize = Q_DIM + 2 * KV_DIM; // 3072
pub const N_GQA: usize = N_HEADS / N_KV; // 4

const V8 = @Vector(8, f32);
const V16 = @Vector(16, f32);

const MAX_B4: usize = 4;
const B4_SLOT_I32: usize = 8208; // 16 hdr + 4*4096 bf16 = 32832 bytes
const C4_SLOT_BF16: usize = 128;

const B16_SLOT_I32: usize = 9232;
const B16_SLOT_BYTES: usize = B16_SLOT_I32 * 4;
const C16_SLOT_BF16: usize = 128;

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

fn rmsNorm(out: []f32, x: []const f32, w: []const f32, eps: f32) void {
    var ss: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: V8 = x[i..][0..8].*;
        ss = @mulAdd(V8, v, v, ss);
    }
    var sum = @reduce(.Add, ss);
    while (i < x.len) : (i += 1) sum += x[i] * x[i];
    const inv = 1.0 / @sqrt(sum / @as(f32, @floatFromInt(x.len)) + eps);
    const vinv: V8 = @splat(inv);
    i = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const xv: V8 = x[i..][0..8].*;
        const wv: V8 = w[i..][0..8].*;
        out[i..][0..8].* = xv * vinv * wv;
    }
    while (i < x.len) : (i += 1) out[i] = x[i] * inv * w[i];
}

/// NeoX half-split RoPE in-place for `n_heads` heads of `HEAD_DIM` (128).
fn applyRopeNeox(vec: []f32, n_heads: usize, pos: usize, inv_freqs: *const [HEAD_DIM / 2]f32) void {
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
            const x0 = vec[base + i];
            const x1 = vec[base + i + half];
            vec[base + i] = x0 * cos_t[i] - x1 * sin_t[i];
            vec[base + i + half] = x0 * sin_t[i] + x1 * cos_t[i];
        }
    }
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

fn fillUnivB16K4kSlot(dst_ptr: [*]u8, xs_flat: []const f32, x_stride: usize, n_valid_in: usize) void {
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
            const s = xs_flat[t * x_stride + k0 ..][0..32];
            const v0: V16 = s[0..16].*;
            const v1: V16 = s[16..32].*;
            const amax = @reduce(.Max, @max(@abs(v0), @abs(v1)));
            const sc: f32 = amax / 127.0;
            const inv: f32 = if (amax > 1e-30) 127.0 / amax else 0.0;
            b_sc[g * 8 + t] = iron.f32ToBf16(sc);
            const vinv: V16 = @splat(inv);
            const q0: [16]i32 = @as(@Vector(16, i32), @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v0 * vinv)))));
            const q1: [16]i32 = @as(@Vector(16, i32), @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v1 * vinv)))));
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

fn unpackUnivC16K4kSlot(src_ptr: [*]const u8, n_valid: usize, out_stride: usize, out_flat: []f32) void {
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
            const dst = out_flat[t * out_stride + row0 ..][0..4];
            inline for (0..4) |r| dst[r] = blk[r][t];
        }
    }
}

/// CPU AVX-512 IRON INT4 matrix-vector multiply over `pool` (`M x K`, `mi` rows/tile).
fn cpuIronMatvec(
    pool: *q4.ThreadPool,
    data: []const u8,
    x: []const f32,
    out: []f32,
    comptime M: usize,
    comptime K: usize,
    comptime mi: usize,
) void {
    var xe: [K / 2]f32 = undefined;
    var xo: [K / 2]f32 = undefined;
    for (0..K / 2) |i| {
        xe[i] = x[i * 2];
        xo[i] = x[i * 2 + 1];
    }
    const n_tiles = M / mi;
    const tb = comptime iron.tileBytes(mi, K);
    const Ctx = struct {
        data: []const u8,
        xe: []const f32,
        xo: []const f32,
        out: []f32,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (t0..t1) |ti| {
                var tmp: [mi]f32 = undefined;
                q4.ironTileMatvecAvx512(c.data[ti * tb .. (ti + 1) * tb], c.xe, c.xo, mi, K, &tmp);
                @memcpy(c.out[ti * mi .. (ti + 1) * mi], &tmp);
            }
        }
    };
    const ctx = Ctx{ .data = data, .xe = &xe, .xo = &xo, .out = out };
    pool.parallelForStep(n_tiles, 4, Ctx.run, @ptrCast(&ctx));
}

/// Dequantize one embedding row from `token_embd.q8p` (`Planar Q8_BF16`, `vocab_pad4 x HIDDEN`).
pub fn lookupEmbdQ8p(emb_q8p: []const u8, vocab_pad4: usize, tok_id: u32, out: *[HIDDEN]f32) void {
    const row: usize = if (tok_id < vocab_pad4) @intCast(tok_id) else 0;
    const nb = HIDDEN / 32;
    const wp = emb_q8p.ptr + row * HIDDEN;
    const sc_base: [*]align(1) const u16 = @ptrCast(emb_q8p.ptr + vocab_pad4 * HIDDEN);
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

const LayerWeights = struct {
    attn_norm: [HIDDEN]f32,
    ffn_norm: [HIDDEN]f32,
    q_norm: [HEAD_DIM]f32,
    k_norm: [HEAD_DIM]f32,
    // Raw mmap slices (for CPU mode)
    qkv_d8_raw: []const u8,
    o_d8_raw: []const u8,
    gu_raw: []const u8,
    dlo_raw: []const u8, // either 1x (INT4) or 2x (Dual8: hi || lo)
    dlo_is_dual8: bool = false,
    dhi_d8_raw: []const u8,
    // Optional NPU BOs (populated when npu != null)
    bo_qkv_d8: ?hrx.Buffer = null,
    bo_o_d8: ?hrx.Buffer = null,
    bo_gu: ?hrx.Buffer = null,
    bo_dlo: ?hrx.Buffer = null,
    bo_dlo_lo: ?hrx.Buffer = null,
    bo_dhi_d8: ?hrx.Buffer = null,

    fn deinit(self: *LayerWeights) void {
        if (self.bo_qkv_d8) |*b| b.deinit();
        if (self.bo_o_d8) |*b| b.deinit();
        if (self.bo_gu) |*b| b.deinit();
        if (self.bo_dlo) |*b| b.deinit();
        if (self.bo_dlo_lo) |*b| b.deinit();
        if (self.bo_dhi_d8) |*b| b.deinit();
    }
};

pub const HyMtEngine = struct {
    a: std.mem.Allocator,
    xf: xfmt.XdnaFile,
    tok: tok_mod.Tokenizer,
    pool: q4.ThreadPool,
    n_layers: usize,
    vocab_size: usize,
    vocab_pad4: usize,
    max_ctx: usize,
    rope_theta: f32,
    rms_eps: f32,
    inv_freqs: [HEAD_DIM / 2]f32,
    eos_id: u32,
    eot_id: u32,
    eos_alt_id: u32,
    gu_wht128: bool = false,
    fast_cpu_decode: bool = false,

    emb_q8p: []const u8,
    out_norm: [HIDDEN]f32,
    layers: []LayerWeights,

    // KV cache (Q8_32 or F16)
    kv_mode: kv_cache.KvQuantMode,
    k_cache_f16: []f16 = &.{},
    v_cache_f16: []f16 = &.{},
    k_cache_q8: []i8 = &.{},
    k_cache_sc: []f16 = &.{},
    v_cache_q8: []i8 = &.{},
    v_cache_sc: []f16 = &.{},
    cached_ids: std.ArrayList(u32),

    // Scratch buffers
    x_buf: []f32, // [16 * HIDDEN]
    xn_buf: []f32, // [16 * HIDDEN]
    qkv_raw_buf: []f32, // [16 * 6144]
    qkv_buf: []f32, // [16 * QKV_DIM]
    attn_buf: []f32, // [16 * HIDDEN]
    o_raw_buf: []f32, // [16 * 4096]
    gu_buf: []f32, // [16 * 12288]
    mid_buf: []f32, // [16 * FFN_DIM]
    dlo_buf: []f32, // [16 * HIDDEN]
    dlo_lo_buf: []f32, // [16 * HIDDEN]
    dhi_raw_buf: []f32, // [16 * 4096]
    logits: []f32, // [vocab_pad4]

    // Optional XDNA 2 NPU state
    npu: ?*const hrx.Context = null,
    mexe_b4: ?hrx.MultiExecutable = null,
    mexe_b16: ?hrx.MultiExecutable = null,
    bo_b4_0: ?hrx.Buffer = null,
    bo_b4_1: ?hrx.Buffer = null,
    bo_b4_2: ?hrx.Buffer = null,
    bo_c4_6k: ?hrx.Buffer = null,
    bo_c4_4k: ?hrx.Buffer = null,
    bo_c4_12k: ?hrx.Buffer = null,
    bo_c4_dlo: ?hrx.Buffer = null,
    bo_c4_dlo2: ?hrx.Buffer = null,
    bo_c4_dlo_lo: ?hrx.Buffer = null,
    bo_c4_dlo_lo2: ?hrx.Buffer = null,
    bo_b16_0: ?hrx.Buffer = null,
    bo_b16_1: ?hrx.Buffer = null,
    bo_b16_2: ?hrx.Buffer = null,
    bo_c16_6k: ?hrx.Buffer = null,
    bo_c16_4k: ?hrx.Buffer = null,
    bo_c16_12k: ?hrx.Buffer = null,
    bo_c16_dlo0: ?hrx.Buffer = null,
    bo_c16_dlo1: ?hrx.Buffer = null,
    bo_c16_dlo_lo0: ?hrx.Buffer = null,
    bo_c16_dlo_lo1: ?hrx.Buffer = null,

    pub fn init(
        a: std.mem.Allocator,
        ctx_opt: ?*const hrx.Context,
        freq: i64,
        univ_b4_dir: ?[]const u8,
        xdna_path: [*:0]const u8,
    ) !*HyMtEngine {
        const t0 = nowUs(freq);
        const self = try a.create(HyMtEngine);
        errdefer a.destroy(self);

        self.a = a;
        self.xf = try xfmt.XdnaFile.openMmap(a, xdna_path);
        errdefer self.xf.close();

        self.n_layers = self.xf.getU32("n_layers") orelse 32;
        self.vocab_size = self.xf.getU32("vocab_size") orelse 120818;
        self.vocab_pad4 = self.xf.getU32("vocab_pad4") orelse ((self.vocab_size + 3) & ~@as(usize, 3));
        self.rope_theta = self.xf.getF32("rope_theta") orelse 11158840.0;
        self.rms_eps = self.xf.getF32("rms_eps") orelse 1e-5;
        self.gu_wht128 = (self.xf.hdr.flags & xfmt.FLAG_WHT128_EXPERTS) != 0;
        self.fast_cpu_decode = readEnvUsize("TRIHELIX_HYMT_FAST_DECODE", 1) != 0;
        self.max_ctx = readEnvUsize("TRIHELIX_CTX", 8192);
        const default_threads: usize = if (comptime hrx.is_windows) 12 else 16;
        const n_threads = readEnvUsize("TRIHELIX_THREADS", default_threads);

        for (0..HEAD_DIM / 2) |i| {
            const exp_arg = -2.0 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(HEAD_DIM));
            self.inv_freqs[i] = std.math.pow(f32, self.rope_theta, exp_arg);
        }

        const vb = self.xf.findTensor("tok.vocab") orelse return error.MissingTokenizer;
        const mb = self.xf.findTensor("tok.merges") orelse return error.MissingTokenizer;
        self.tok = try tok_mod.Tokenizer.loadFromBlobs(
            a,
            self.xf.getU32("bos_id") orelse 120000,
            self.xf.getU32("eos_id") orelse 120020,
            vb.data,
            mb.data,
        );
        errdefer self.tok.deinit();
        self.eos_id = self.tok.piece_to_id.get("<｜hy_place▁holder▁no▁2｜>") orelse self.tok.eos_id;
        self.eos_alt_id = self.tok.piece_to_id.get("<｜hy_end▁of▁sentence｜>") orelse 120001;
        self.eot_id = self.tok.piece_to_id.get("<｜hy_EOT｜>") orelse 120008;

        self.pool = .{};
        self.pool.init(n_threads);
        errdefer self.pool.deinit();

        self.emb_q8p = (self.xf.findTensor("token_embd.q8p") orelse return error.MissingEmbeddings).data;
        @memcpy(std.mem.sliceAsBytes(&self.out_norm), (self.xf.findTensor("output_norm") orelse return error.MissingTensor).data);

        self.npu = null;
        self.mexe_b4 = null;
        self.mexe_b16 = null;
        self.bo_b4_0 = null;
        self.bo_b4_1 = null;
        self.bo_b4_2 = null;
        self.bo_c4_6k = null;
        self.bo_c4_4k = null;
        self.bo_c4_12k = null;
        self.bo_c4_dlo = null;
        self.bo_c4_dlo2 = null;
        self.bo_c4_dlo_lo = null;
        self.bo_c4_dlo_lo2 = null;
        self.bo_b16_0 = null;
        self.bo_b16_1 = null;
        self.bo_b16_2 = null;
        self.bo_c16_6k = null;
        self.bo_c16_4k = null;
        self.bo_c16_12k = null;
        self.bo_c16_dlo0 = null;
        self.bo_c16_dlo1 = null;
        self.bo_c16_dlo_lo0 = null;
        self.bo_c16_dlo_lo1 = null;

        // Optional XDNA 2 NPU init
        if (ctx_opt != null and univ_b4_dir != null and !std.mem.eql(u8, univ_b4_dir.?, "cpu")) {
            const ctx = ctx_opt.?;
            const udir = univ_b4_dir.?;
            self.npu = ctx;

            var pb: [512]u8 = @splat(0);
            const ps = try std.fmt.bufPrint(pb[0..511], "{s}{c}universal_int4_b4.xclbin", .{ udir, hrx.path_sep });
            pb[ps.len] = 0;
            const xcl_b4 = try readFileAll(a, @ptrCast(&pb));
            defer a.free(xcl_b4);

            const txn_files = [4][]const u8{
                "txn_b4_proj_6144x2048.bin", // 0: QKV Dual8 (6144x2048, mi=8)
                "txn_b4_proj_4096x2048.bin", // 1: O Dual8 & Down_hi Dual8 (4096x2048, mi=8)
                "txn_b4_gdn_qkvz.bin", // 2: Gate+Up (12288x2048, mi=8)
                "txn_b4_attn_gdn_out.bin", // 3: Down_lo (2048x4096, mi=4)
            };
            const ep_names = [4][*:0]const u8{ "qkv6k", "od4k", "gu12k", "dlo4k" };
            var txns: [4][]u8 = undefined;
            var specs: [4]hrx.MultiExecutable.EntrySpec = undefined;
            for (0..4) |i| {
                var tb_p: [512]u8 = @splat(0);
                const ts = try std.fmt.bufPrint(tb_p[0..511], "{s}{c}{s}", .{ udir, hrx.path_sep, txn_files[i] });
                tb_p[ts.len] = 0;
                txns[i] = try readFileAll(a, @ptrCast(&tb_p));
                specs[i] = .{ .name = ep_names[i], .txn = txns[i] };
            }
            defer for (txns) |t| a.free(t);
            self.mexe_b4 = try ctx.loadMultiExecutable(xcl_b4, &specs);

            self.bo_b4_0 = try ctx.allocBuffer(B4_SLOT_I32 * 4);
            self.bo_b4_1 = try ctx.allocBuffer(B4_SLOT_I32 * 4);
            self.bo_b4_2 = try ctx.allocBuffer(B4_SLOT_I32 * 4);
            self.bo_c4_6k = try ctx.allocBuffer(((6144 / 8) * C4_SLOT_BF16) * 2);
            self.bo_c4_4k = try ctx.allocBuffer(((4096 / 8) * C4_SLOT_BF16) * 2);
            self.bo_c4_12k = try ctx.allocBuffer(((12288 / 8) * C4_SLOT_BF16) * 2);
            self.bo_c4_dlo = try ctx.allocBuffer(((2048 / 4) * C4_SLOT_BF16) * 2);
            self.bo_c4_dlo2 = try ctx.allocBuffer(((2048 / 4) * C4_SLOT_BF16) * 2);
            self.bo_c4_dlo_lo = try ctx.allocBuffer(((2048 / 4) * C4_SLOT_BF16) * 2);
            self.bo_c4_dlo_lo2 = try ctx.allocBuffer(((2048 / 4) * C4_SLOT_BF16) * 2);

            // Optional B16 batched prefill kernels (TRIHELIX_UNIV_B16_DIR / ZIG_XDNA_UNIV_B16_DIR or sibling -b16)
            var b16_env: [512]u8 = undefined;
            var fb_cands: [3][512]u8 = undefined;
            var fb_slices: [3][]const u8 = undefined;
            var n_fb: usize = 0;
            if (hrx.getEnvCompat("TRIHELIX_UNIV_B16_DIR", &b16_env)) |b16_dir| {
                fb_slices[0] = b16_dir;
                n_fb = 1;
            } else {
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
                const ps16 = try std.fmt.bufPrint(pb16[0..511], "{s}{c}universal_int4_b16.xclbin", .{ b16_dir, hrx.path_sep });
                pb16[ps16.len] = 0;
                if (readFileAll(a, @ptrCast(&pb16))) |xcl_b16| {
                    defer a.free(xcl_b16);
                    const b16_txns = [4][]const u8{
                        "txn_b16_proj_6144x2048.bin",
                        "txn_b16_proj_4096x2048.bin",
                        "txn_b16_gdn_qkvz.bin",
                        "txn_b16_attn_gdn_out.bin",
                    };
                    var t16: [4][]u8 = undefined;
                    var sp16: [4]hrx.MultiExecutable.EntrySpec = undefined;
                    var ok16 = true;
                    var loaded16: usize = 0;
                    for (0..4) |i| {
                        var tp: [512]u8 = @splat(0);
                        const ts = std.fmt.bufPrint(tp[0..511], "{s}{c}{s}", .{ b16_dir, hrx.path_sep, b16_txns[i] }) catch {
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
                        if (ctx.loadMultiExecutable(xcl_b16, &sp16)) |me16| {
                            self.mexe_b16 = me16;
                            self.bo_b16_0 = try ctx.allocBuffer(B16_SLOT_BYTES);
                            self.bo_b16_1 = try ctx.allocBuffer(B16_SLOT_BYTES);
                            self.bo_b16_2 = try ctx.allocBuffer(B16_SLOT_BYTES);
                            self.bo_c16_6k = try ctx.allocBuffer(((6144 / 8) * C16_SLOT_BF16) * 2);
                            self.bo_c16_4k = try ctx.allocBuffer(((4096 / 8) * C16_SLOT_BF16) * 2);
                            self.bo_c16_12k = try ctx.allocBuffer(((12288 / 8) * C16_SLOT_BF16) * 2);
                            self.bo_c16_dlo0 = try ctx.allocBuffer(((2048 / 4) * C16_SLOT_BF16) * 2);
                            self.bo_c16_dlo1 = try ctx.allocBuffer(((2048 / 4) * C16_SLOT_BF16) * 2);
                            self.bo_c16_dlo_lo0 = try ctx.allocBuffer(((2048 / 4) * C16_SLOT_BF16) * 2);
                            self.bo_c16_dlo_lo1 = try ctx.allocBuffer(((2048 / 4) * C16_SLOT_BF16) * 2);
                            break;
                        } else |_| {}
                    }
                } else |_| {}
            }
        }

        // Load all 32 layers from .xdna mmap (into persistent HRX BOs if NPU enabled)
        self.layers = try a.alloc(LayerWeights, self.n_layers);
        var loaded_l: usize = 0;
        errdefer {
            for (self.layers[0..loaded_l]) |*lw| lw.deinit();
            a.free(self.layers);
        }

        var nb: [96]u8 = undefined;
        for (0..self.n_layers) |l| {
            const dlo_d8_opt = self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.down_lo_dual8.iron", .{l}));
            const dlo_slice = if (dlo_d8_opt) |tv| tv.data else (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.down_lo.iron", .{l})) orelse return error.MissingTensor).data;
            var lw: LayerWeights = .{
                .attn_norm = undefined,
                .ffn_norm = undefined,
                .q_norm = undefined,
                .k_norm = undefined,
                .qkv_d8_raw = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.qkv_dual8.iron", .{l})) orelse return error.MissingTensor).data,
                .o_d8_raw = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.o_dual8.iron", .{l})) orelse return error.MissingTensor).data,
                .gu_raw = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.gu.iron", .{l})) orelse return error.MissingTensor).data,
                .dlo_raw = dlo_slice,
                .dlo_is_dual8 = dlo_d8_opt != null,
                .dhi_d8_raw = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.down_hi_dual8.iron", .{l})) orelse return error.MissingTensor).data,
            };
            @memcpy(std.mem.sliceAsBytes(&lw.attn_norm), (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_norm", .{l})) orelse return error.MissingTensor).data);
            @memcpy(std.mem.sliceAsBytes(&lw.ffn_norm), (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm", .{l})) orelse return error.MissingTensor).data);
            @memcpy(std.mem.sliceAsBytes(&lw.q_norm), (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.q_norm", .{l})) orelse return error.MissingTensor).data);
            @memcpy(std.mem.sliceAsBytes(&lw.k_norm), (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.k_norm", .{l})) orelse return error.MissingTensor).data);

            if (self.npu) |ctx| {
                lw.bo_qkv_d8 = try ctx.allocBuffer(lw.qkv_d8_raw.len);
                @memcpy(lw.bo_qkv_d8.?.bytes(), lw.qkv_d8_raw);
                try lw.bo_qkv_d8.?.flush();

                lw.bo_o_d8 = try ctx.allocBuffer(lw.o_d8_raw.len);
                @memcpy(lw.bo_o_d8.?.bytes(), lw.o_d8_raw);
                try lw.bo_o_d8.?.flush();

                lw.bo_gu = try ctx.allocBuffer(lw.gu_raw.len);
                @memcpy(lw.bo_gu.?.bytes(), lw.gu_raw);
                try lw.bo_gu.?.flush();

                if (lw.dlo_is_dual8) {
                    const half = lw.dlo_raw.len / 2;
                    lw.bo_dlo = try ctx.allocBuffer(half);
                    @memcpy(lw.bo_dlo.?.bytes(), lw.dlo_raw[0..half]);
                    try lw.bo_dlo.?.flush();
                    lw.bo_dlo_lo = try ctx.allocBuffer(half);
                    @memcpy(lw.bo_dlo_lo.?.bytes(), lw.dlo_raw[half..]);
                    try lw.bo_dlo_lo.?.flush();
                } else {
                    lw.bo_dlo = try ctx.allocBuffer(lw.dlo_raw.len);
                    @memcpy(lw.bo_dlo.?.bytes(), lw.dlo_raw);
                    try lw.bo_dlo.?.flush();
                }

                lw.bo_dhi_d8 = try ctx.allocBuffer(lw.dhi_d8_raw.len);
                @memcpy(lw.bo_dhi_d8.?.bytes(), lw.dhi_d8_raw);
                try lw.bo_dhi_d8.?.flush();
            }

            self.layers[l] = lw;
            loaded_l += 1;
        }

        // KV cache & scratch allocations
        self.kv_mode = kv_cache.resolveKvQuantModeForModel(.f16);
        self.k_cache_f16 = &.{};
        self.v_cache_f16 = &.{};
        self.k_cache_q8 = &.{};
        self.k_cache_sc = &.{};
        self.v_cache_q8 = &.{};
        self.v_cache_sc = &.{};
        const total_kv = self.n_layers * self.max_ctx * KV_DIM;
        if (self.kv_mode == .q8) {
            self.k_cache_q8 = try a.alloc(i8, total_kv);
            self.k_cache_sc = try a.alloc(f16, total_kv / 32);
            self.v_cache_q8 = try a.alloc(i8, total_kv);
            self.v_cache_sc = try a.alloc(f16, total_kv / 32);
        } else {
            self.k_cache_f16 = try a.alloc(f16, total_kv);
            self.v_cache_f16 = try a.alloc(f16, total_kv);
        }
        self.cached_ids = .empty;
        self.x_buf = try a.alloc(f32, 16 * HIDDEN);
        self.xn_buf = try a.alloc(f32, 16 * HIDDEN);
        self.qkv_raw_buf = try a.alloc(f32, 16 * 6144);
        self.qkv_buf = try a.alloc(f32, 16 * QKV_DIM);
        self.attn_buf = try a.alloc(f32, 16 * HIDDEN);
        self.o_raw_buf = try a.alloc(f32, 16 * 4096);
        self.gu_buf = try a.alloc(f32, 16 * 12288);
        self.mid_buf = try a.alloc(f32, 16 * FFN_DIM);
        self.dlo_buf = try a.alloc(f32, 16 * HIDDEN);
        self.dlo_lo_buf = try a.alloc(f32, 16 * HIDDEN);
        self.dhi_raw_buf = try a.alloc(f32, 16 * 4096);
        self.logits = try a.alloc(f32, self.vocab_pad4);

        const load_s = (nowUs(freq) - t0) / 1_000_000.0;
        printf("[trihelix] Loaded Hy-MT3-1.8B ({d}L, V={d}, ctx={d}, kv={s}, backend={s}, b16={s}) in {d:.2} s\n", .{
            self.n_layers,
            self.vocab_size,
            self.max_ctx,
            if (self.kv_mode == .q8) "Q8_32" else "F16",
            if (self.npu != null) "XDNA2-NPU" else "CPU-AVX512",
            if (self.mexe_b16 != null) "ON" else "OFF",
            load_s,
        });
        return self;
    }

    pub fn deinit(self: *HyMtEngine) void {
        self.a.free(self.logits);
        self.a.free(self.dhi_raw_buf);
        self.a.free(self.dlo_lo_buf);
        self.a.free(self.dlo_buf);
        self.a.free(self.mid_buf);
        self.a.free(self.gu_buf);
        self.a.free(self.o_raw_buf);
        self.a.free(self.attn_buf);
        self.a.free(self.qkv_buf);
        self.a.free(self.qkv_raw_buf);
        self.a.free(self.xn_buf);
        self.a.free(self.x_buf);
        self.cached_ids.deinit(self.a);
        if (self.v_cache_sc.len > 0) self.a.free(self.v_cache_sc);
        if (self.v_cache_q8.len > 0) self.a.free(self.v_cache_q8);
        if (self.k_cache_sc.len > 0) self.a.free(self.k_cache_sc);
        if (self.k_cache_q8.len > 0) self.a.free(self.k_cache_q8);
        if (self.v_cache_f16.len > 0) self.a.free(self.v_cache_f16);
        if (self.k_cache_f16.len > 0) self.a.free(self.k_cache_f16);
        for (self.layers) |*lw| lw.deinit();
        self.a.free(self.layers);
        if (self.bo_c16_dlo_lo1) |*b| b.deinit();
        if (self.bo_c16_dlo_lo0) |*b| b.deinit();
        if (self.bo_c16_dlo1) |*b| b.deinit();
        if (self.bo_c16_dlo0) |*b| b.deinit();
        if (self.bo_c16_12k) |*b| b.deinit();
        if (self.bo_c16_4k) |*b| b.deinit();
        if (self.bo_c16_6k) |*b| b.deinit();
        if (self.bo_b16_2) |*b| b.deinit();
        if (self.bo_b16_1) |*b| b.deinit();
        if (self.bo_b16_0) |*b| b.deinit();
        if (self.bo_c4_dlo_lo2) |*b| b.deinit();
        if (self.bo_c4_dlo_lo) |*b| b.deinit();
        if (self.bo_c4_dlo2) |*b| b.deinit();
        if (self.bo_c4_dlo) |*b| b.deinit();
        if (self.bo_c4_12k) |*b| b.deinit();
        if (self.bo_c4_4k) |*b| b.deinit();
        if (self.bo_c4_6k) |*b| b.deinit();
        if (self.bo_b4_2) |*b| b.deinit();
        if (self.bo_b4_1) |*b| b.deinit();
        if (self.bo_b4_0) |*b| b.deinit();
        if (self.mexe_b16) |*m| m.deinit();
        if (self.mexe_b4) |*m| m.deinit();
        self.pool.deinit();
        self.tok.deinit();
        self.xf.close();
        self.a.destroy(self);
    }

    pub fn isStopToken(self: *const HyMtEngine, id: u32) bool {
        return id == self.eos_id or id == self.eos_alt_id or id == self.eot_id;
    }

    /// Compute 120,818-vocab LM head logits from `xn` (`[HIDDEN]f32`) via parallel Zen 5 AVX-512 Planar Q8.
    fn computeLmHead(self: *HyMtEngine, xn: []const f32) void {
        var qx_q: [HIDDEN]i8 align(64) = undefined;
        var qx_dx: [HIDDEN / 32]f32 align(64) = undefined;
        var qx_bias: [HIDDEN / 32]f32 align(64) = undefined;
        const qx_ref = q4.quantizeXQ8(xn[0..HIDDEN], &qx_q, &qx_dx, &qx_bias);

        const Ctx = struct {
            emb_q8p: []const u8,
            vocab_pad4: usize,
            qx: q4.QuantXQ8Ref,
            logits: []f32,
            fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                var r = r0;
                while (r < r1) : (r += 4) {
                    const v4 = q4.dotQ8Planar4xB(1, HIDDEN, c.emb_q8p, c.vocab_pad4, r, .{c.qx});
                    c.logits[r + 0] = v4[0][0];
                    c.logits[r + 1] = v4[1][0];
                    c.logits[r + 2] = v4[2][0];
                    c.logits[r + 3] = v4[3][0];
                }
            }
        };
        const ctx = Ctx{ .emb_q8p = self.emb_q8p, .vocab_pad4 = self.vocab_pad4, .qx = qx_ref, .logits = self.logits };
        self.pool.parallelForStep(self.vocab_pad4, 64, Ctx.run, @ptrCast(&ctx));
    }

    /// Lock-free, multi-threaded V16 tiled online-softmax causal GQA attention across all `N_HEADS`.
    fn runGqaAttentionParallel(
        pool: *q4.ThreadPool,
        kv_mode: kv_cache.KvQuantMode,
        k_f16: []const f16,
        v_f16: []const f16,
        k_q8: []const i8,
        k_sc: []const f16,
        v_q8: []const i8,
        v_sc: []const f16,
        layer_base: usize,
        seq_len: usize,
        scale: f32,
        q: []const f32,
        attn_out: []f32,
    ) void {
        const AttnCtx = struct {
            kv_mode: kv_cache.KvQuantMode,
            k_f16: []const f16,
            v_f16: []const f16,
            k_q8: []const i8,
            k_sc: []const f16,
            v_q8: []const i8,
            v_sc: []const f16,
            layer_base: usize,
            seq_len: usize,
            scale: f32,
            q: []const f32,
            out: []f32,
            fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                const sc_per_head = HEAD_DIM / 32;
                for (h0..h1) |h| {
                    const kvh = h / N_GQA;
                    const qh = c.q[h * HEAD_DIM ..][0..HEAD_DIM];
                    const out_h = c.out[h * HEAD_DIM ..][0..HEAD_DIM];
                    @memset(out_h, 0.0);

                    var m_run: f32 = -std.math.inf(f32);
                    var l_run: f32 = 0.0;

                    var tb: usize = 0;
                    while (tb < c.seq_len) : (tb += 16) {
                        const blen = @min(@as(usize, 16), c.seq_len - tb);
                        var bs: [16]f32 = undefined;
                        var bmax: f32 = -std.math.inf(f32);
                        for (0..blen) |j| {
                            const p = tb + j;
                            const k_off = c.layer_base + p * KV_DIM + kvh * HEAD_DIM;
                            const dot: f32 = if (c.kv_mode == .q8)
                                kv_cache.dotF32Q8_32(
                                    qh,
                                    c.k_q8[k_off..][0..HEAD_DIM],
                                    c.k_sc[k_off / 32 ..][0..sc_per_head],
                                )
                            else
                                q4.dotF32F16(qh, c.k_f16[k_off..][0..HEAD_DIM]);
                            const s = dot * c.scale;
                            bs[j] = s;
                            if (s > bmax) bmax = s;
                        }
                        const m_new = @max(m_run, bmax);
                        if (l_run > 0.0 and m_new > m_run) {
                            const alpha = @exp(m_run - m_new);
                            const av: V16 = @splat(alpha);
                            l_run *= alpha;
                            var d: usize = 0;
                            while (d < HEAD_DIM) : (d += 16) {
                                out_h[d..][0..16].* = @as(V16, out_h[d..][0..16].*) * av;
                            }
                        }
                        m_run = m_new;
                        for (0..blen) |j| {
                            const p = tb + j;
                            const w = @exp(bs[j] - m_run);
                            l_run += w;
                            const v_off = c.layer_base + p * KV_DIM + kvh * HEAD_DIM;
                            if (c.kv_mode == .q8) {
                                kv_cache.axpyQ8_32Batch(
                                    1,
                                    .{w},
                                    c.v_q8[v_off..][0..HEAD_DIM],
                                    c.v_sc[v_off / 32 ..][0..sc_per_head],
                                    .{out_h},
                                );
                            } else {
                                q4.axpyF16Batch(1, .{out_h}, .{w}, c.v_f16[v_off..][0..HEAD_DIM]);
                            }
                        }
                    }
                    if (l_run > 0.0) {
                        const inv_l: V16 = @splat(1.0 / l_run);
                        var d: usize = 0;
                        while (d < HEAD_DIM) : (d += 16) {
                            out_h[d..][0..16].* = @as(V16, out_h[d..][0..16].*) * inv_l;
                        }
                    }
                }
            }
        };
        const ctx = AttnCtx{
            .kv_mode = kv_mode,
            .k_f16 = k_f16,
            .v_f16 = v_f16,
            .k_q8 = k_q8,
            .k_sc = k_sc,
            .v_q8 = v_q8,
            .v_sc = v_sc,
            .layer_base = layer_base,
            .seq_len = seq_len,
            .scale = scale,
            .q = q,
            .out = attn_out,
        };
        pool.parallelForStep(N_HEADS, 2, AttnCtx.run, @ptrCast(&ctx));
    }

    /// Run causal GQA attention for one token at `pos` on layer `l`.
    fn attentionStep(self: *HyMtEngine, l: usize, pos: usize, qkv: []f32, attn_out: []f32) void {
        const lw = &self.layers[l];
        const q = qkv[0..Q_DIM];
        const k = qkv[Q_DIM .. Q_DIM + KV_DIM];
        const v = qkv[Q_DIM + KV_DIM .. QKV_DIM];

        // HunYuanDenseV1 order: NeoX RoPE FIRST, then per-head QK-Norm!
        applyRopeNeox(q, N_HEADS, pos, &self.inv_freqs);
        applyRopeNeox(k, N_KV, pos, &self.inv_freqs);
        for (0..N_HEADS) |h| {
            const sl = q[h * HEAD_DIM .. (h + 1) * HEAD_DIM];
            rmsNorm(sl, sl, &lw.q_norm, self.rms_eps);
        }
        for (0..N_KV) |h| {
            const sl = k[h * HEAD_DIM .. (h + 1) * HEAD_DIM];
            rmsNorm(sl, sl, &lw.k_norm, self.rms_eps);
        }

        // Write K, V into Q8_32 or F16 KV cache
        const layer_base = l * self.max_ctx * KV_DIM;
        const kv_off = layer_base + pos * KV_DIM;
        if (self.kv_mode == .q8) {
            const sc_off = kv_off / 32;
            kv_cache.quantizeF32ToQ8Block32(self.k_cache_q8[kv_off..][0..KV_DIM], self.k_cache_sc[sc_off..][0 .. KV_DIM / 32], k);
            kv_cache.quantizeF32ToQ8Block32(self.v_cache_q8[kv_off..][0..KV_DIM], self.v_cache_sc[sc_off..][0 .. KV_DIM / 32], v);
        } else {
            q4.storeF32ToF16(self.k_cache_f16[kv_off..][0..KV_DIM], k);
            q4.storeF32ToF16(self.v_cache_f16[kv_off..][0..KV_DIM], v);
        }

        // Causal GQA attention over 0..=pos (lock-free parallel V16 online softmax)
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));
        runGqaAttentionParallel(
            &self.pool,
            self.kv_mode,
            self.k_cache_f16,
            self.v_cache_f16,
            self.k_cache_q8,
            self.k_cache_sc,
            self.v_cache_q8,
            self.v_cache_sc,
            layer_base,
            pos + 1,
            scale,
            q,
            attn_out,
        );
    }

    /// Forward a chunk of `B` tokens (`1 <= B <= 4` on `b4` or `1 <= B <= 16` on `b16`),
    /// writing the last token's logits into `self.logits` when `compute_last_logits` is true.
    pub fn forwardChunk(self: *HyMtEngine, tok_ids: []const u32, start_pos: usize, compute_last_logits: bool) !void {
        const B = tok_ids.len;
        if (B == 0) return;
        if (start_pos + B > self.max_ctx) return error.ContextOverflow;

        // 1. Lookup embeddings for all B tokens
        for (0..B) |t| {
            var tmp: [HIDDEN]f32 = undefined;
            lookupEmbdQ8p(self.emb_q8p, self.vocab_pad4, tok_ids[t], &tmp);
            @memcpy(self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN], &tmp);
        }

        const use_npu = (self.npu != null) and !(self.fast_cpu_decode and B == 1);
        const use_b16 = (use_npu and self.mexe_b16 != null and B > MAX_B4);

        for (0..self.n_layers) |l| {
            const lw = &self.layers[l];

            // 2. Attn RMSNorm
            for (0..B) |t| {
                rmsNorm(self.xn_buf[t * HIDDEN .. (t + 1) * HIDDEN], self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN], &lw.attn_norm, self.rms_eps);
            }

            // 3. QKV Dual8 projection (6144 x 2048 -> sum hi+lo into 3072)
            if (use_npu) {
                const ctx = self.npu.?;
                if (use_b16) {
                    const me = &self.mexe_b16.?;
                    fillUnivB16Slot(self.bo_b16_0.?.ptr, 6144, self.xn_buf, HIDDEN, B);
                    try self.bo_b16_0.?.flush();
                    const refs = [3]hrx.BufferRef{ lw.bo_qkv_d8.?.ref(), self.bo_b16_0.?.ref(), self.bo_c16_6k.?.ref() };
                    const ep = me.entry(0);
                    try ctx.recordDispatch(&ep, &refs);
                    try ctx.synchronize();
                    try self.bo_c16_6k.?.invalidate();
                    unpackUnivC16Slot(self.bo_c16_6k.?.ptr, 6144, 6144, B, self.qkv_raw_buf);
                } else {
                    const me = &self.mexe_b4.?;
                    fillUnivB4(&self.bo_b4_0.?, HIDDEN, 8, 6144, B, self.xn_buf, HIDDEN);
                    try self.bo_b4_0.?.flush();
                    const refs = [3]hrx.BufferRef{ lw.bo_qkv_d8.?.ref(), self.bo_b4_0.?.ref(), self.bo_c4_6k.?.ref() };
                    const ep = me.entry(0);
                    try ctx.recordDispatch(&ep, &refs);
                    try ctx.synchronize();
                    try self.bo_c4_6k.?.invalidate();
                    unpackUnivC4(&self.bo_c4_6k.?, 6144, 8, B, 6144, self.qkv_raw_buf);
                }
            } else {
                for (0..B) |t| {
                    cpuIronMatvec(&self.pool, lw.qkv_d8_raw, self.xn_buf[t * HIDDEN .. (t + 1) * HIDDEN], self.qkv_raw_buf[t * 6144 .. (t + 1) * 6144], 6144, HIDDEN, 8);
                }
            }
            for (0..B) |t| {
                const raw = self.qkv_raw_buf[t * 6144 .. (t + 1) * 6144];
                const dst = self.qkv_buf[t * QKV_DIM .. (t + 1) * QKV_DIM];
                var i: usize = 0;
                while (i + 8 <= QKV_DIM) : (i += 8) {
                    const hi: V8 = raw[i..][0..8].*;
                    const lo: V8 = raw[QKV_DIM + i ..][0..8].*;
                    dst[i..][0..8].* = hi + lo;
                }
            }

            // 4. Causal GQA Attention (RoPE BEFORE QK-Norm!)
            for (0..B) |t| {
                self.attentionStep(l, start_pos + t, self.qkv_buf[t * QKV_DIM .. (t + 1) * QKV_DIM], self.attn_buf[t * HIDDEN .. (t + 1) * HIDDEN]);
            }

            // 5. O Dual8 projection (4096 x 2048 -> sum hi+lo into 2048) + residual add
            if (use_npu) {
                const ctx = self.npu.?;
                if (use_b16) {
                    const me = &self.mexe_b16.?;
                    fillUnivB16Slot(self.bo_b16_0.?.ptr, 4096, self.attn_buf, HIDDEN, B);
                    try self.bo_b16_0.?.flush();
                    const refs = [3]hrx.BufferRef{ lw.bo_o_d8.?.ref(), self.bo_b16_0.?.ref(), self.bo_c16_4k.?.ref() };
                    const ep = me.entry(1);
                    try ctx.recordDispatch(&ep, &refs);
                    try ctx.synchronize();
                    try self.bo_c16_4k.?.invalidate();
                    unpackUnivC16Slot(self.bo_c16_4k.?.ptr, 4096, 4096, B, self.o_raw_buf);
                } else {
                    const me = &self.mexe_b4.?;
                    fillUnivB4(&self.bo_b4_0.?, HIDDEN, 8, 4096, B, self.attn_buf, HIDDEN);
                    try self.bo_b4_0.?.flush();
                    const refs = [3]hrx.BufferRef{ lw.bo_o_d8.?.ref(), self.bo_b4_0.?.ref(), self.bo_c4_4k.?.ref() };
                    const ep = me.entry(1);
                    try ctx.recordDispatch(&ep, &refs);
                    try ctx.synchronize();
                    try self.bo_c4_4k.?.invalidate();
                    unpackUnivC4(&self.bo_c4_4k.?, 4096, 8, B, 4096, self.o_raw_buf);
                }
            } else {
                for (0..B) |t| {
                    cpuIronMatvec(&self.pool, lw.o_d8_raw, self.attn_buf[t * HIDDEN .. (t + 1) * HIDDEN], self.o_raw_buf[t * 4096 .. (t + 1) * 4096], 4096, HIDDEN, 8);
                }
            }
            for (0..B) |t| {
                const raw = self.o_raw_buf[t * 4096 .. (t + 1) * 4096];
                const xv = self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                var i: usize = 0;
                while (i + 8 <= HIDDEN) : (i += 8) {
                    const hi: V8 = raw[i..][0..8].*;
                    const lo: V8 = raw[HIDDEN + i ..][0..8].*;
                    const cur: V8 = xv[i..][0..8].*;
                    xv[i..][0..8].* = cur + hi + lo;
                }
            }

            // 6. FFN RMSNorm (+ orthonormal WHT-128 rotation when enabled)
            for (0..B) |t| {
                const xn_t = self.xn_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                rmsNorm(xn_t, self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN], &lw.ffn_norm, self.rms_eps);
                if (self.gu_wht128) {
                    var cb: usize = 0;
                    while (cb < HIDDEN) : (cb += 128) q4.fwht128(xn_t[cb..][0..128]);
                }
            }

            // 7. Fused Gate+Up (12288 x 2048) + SwiGLU -> mid (6144)
            if (use_npu) {
                const ctx = self.npu.?;
                if (use_b16) {
                    const me = &self.mexe_b16.?;
                    fillUnivB16Slot(self.bo_b16_0.?.ptr, 12288, self.xn_buf, HIDDEN, B);
                    try self.bo_b16_0.?.flush();
                    const refs = [3]hrx.BufferRef{ lw.bo_gu.?.ref(), self.bo_b16_0.?.ref(), self.bo_c16_12k.?.ref() };
                    const ep = me.entry(2);
                    try ctx.recordDispatch(&ep, &refs);
                    try ctx.synchronize();
                    try self.bo_c16_12k.?.invalidate();
                    unpackUnivC16Slot(self.bo_c16_12k.?.ptr, 12288, 12288, B, self.gu_buf);
                } else {
                    const me = &self.mexe_b4.?;
                    fillUnivB4(&self.bo_b4_0.?, HIDDEN, 8, 12288, B, self.xn_buf, HIDDEN);
                    try self.bo_b4_0.?.flush();
                    const refs = [3]hrx.BufferRef{ lw.bo_gu.?.ref(), self.bo_b4_0.?.ref(), self.bo_c4_12k.?.ref() };
                    const ep = me.entry(2);
                    try ctx.recordDispatch(&ep, &refs);
                    try ctx.synchronize();
                    try self.bo_c4_12k.?.invalidate();
                    unpackUnivC4(&self.bo_c4_12k.?, 12288, 8, B, 12288, self.gu_buf);
                }
            } else {
                for (0..B) |t| {
                    cpuIronMatvec(&self.pool, lw.gu_raw, self.xn_buf[t * HIDDEN .. (t + 1) * HIDDEN], self.gu_buf[t * 12288 .. (t + 1) * 12288], 12288, HIDDEN, 8);
                }
            }
            for (0..B) |t| {
                const gu = self.gu_buf[t * 12288 .. (t + 1) * 12288];
                const mid = self.mid_buf[t * FFN_DIM .. (t + 1) * FFN_DIM];
                for (0..FFN_DIM) |i| {
                    const g = gu[i];
                    mid[i] = (g / (1.0 + @exp(-g))) * gu[FFN_DIM + i];
                }
            }

            // 8. Down split (down_lo 2048x4096 [INT4 or Dual8] + down_hi Dual8 4096x2048) chained in ONE sync!
            // Note: `txn_b4_attn_gdn_out` (K=4096) has B_L3L1=4112xi32 -> max batch=2 per call!
            //       `txn_b16_attn_gdn_out` (K=4096) has max batch=8 per call!
            @memset(self.dlo_lo_buf[0 .. B * HIDDEN], 0.0);
            if (use_npu) {
                const ctx = self.npu.?;
                if (use_b16) {
                    const me = &self.mexe_b16.?;
                    fillUnivB16K4kSlot(self.bo_b16_0.?.ptr, self.mid_buf, FFN_DIM, @min(8, B));
                    try self.bo_b16_0.?.flush();
                    for (0..B) |t| {
                        @memcpy(self.xn_buf[t * HIDDEN .. (t + 1) * HIDDEN], self.mid_buf[t * FFN_DIM + 4096 .. t * FFN_DIM + FFN_DIM]);
                    }
                    fillUnivB16Slot(self.bo_b16_2.?.ptr, 4096, self.xn_buf, HIDDEN, B);
                    try self.bo_b16_2.?.flush();
                    if (B > 8) {
                        fillUnivB16K4kSlot(self.bo_b16_1.?.ptr, self.mid_buf[8 * FFN_DIM ..], FFN_DIM, B - 8);
                        try self.bo_b16_1.?.flush();
                    }

                    const ep3 = me.entry(3);
                    const ep1 = me.entry(1);
                    const r0 = [3]hrx.BufferRef{ lw.bo_dlo.?.ref(), self.bo_b16_0.?.ref(), self.bo_c16_dlo0.?.ref() };
                    try ctx.recordDispatch(&ep3, &r0);
                    if (B > 8) {
                        try ctx.recordBarrier();
                        const r1 = [3]hrx.BufferRef{ lw.bo_dlo.?.ref(), self.bo_b16_1.?.ref(), self.bo_c16_dlo1.?.ref() };
                        try ctx.recordDispatch(&ep3, &r1);
                    }
                    if (lw.dlo_is_dual8) {
                        try ctx.recordBarrier();
                        const r0l = [3]hrx.BufferRef{ lw.bo_dlo_lo.?.ref(), self.bo_b16_0.?.ref(), self.bo_c16_dlo_lo0.?.ref() };
                        try ctx.recordDispatch(&ep3, &r0l);
                        if (B > 8) {
                            try ctx.recordBarrier();
                            const r1l = [3]hrx.BufferRef{ lw.bo_dlo_lo.?.ref(), self.bo_b16_1.?.ref(), self.bo_c16_dlo_lo1.?.ref() };
                            try ctx.recordDispatch(&ep3, &r1l);
                        }
                    }
                    try ctx.recordBarrier();
                    const r2 = [3]hrx.BufferRef{ lw.bo_dhi_d8.?.ref(), self.bo_b16_2.?.ref(), self.bo_c16_4k.?.ref() };
                    try ctx.recordDispatch(&ep1, &r2);
                    try ctx.synchronize();

                    try self.bo_c16_dlo0.?.invalidate();
                    unpackUnivC16K4kSlot(self.bo_c16_dlo0.?.ptr, @min(8, B), HIDDEN, self.dlo_buf);
                    if (B > 8) {
                        try self.bo_c16_dlo1.?.invalidate();
                        unpackUnivC16K4kSlot(self.bo_c16_dlo1.?.ptr, B - 8, HIDDEN, self.dlo_buf[8 * HIDDEN ..]);
                    }
                    if (lw.dlo_is_dual8) {
                        try self.bo_c16_dlo_lo0.?.invalidate();
                        unpackUnivC16K4kSlot(self.bo_c16_dlo_lo0.?.ptr, @min(8, B), HIDDEN, self.dlo_lo_buf);
                        if (B > 8) {
                            try self.bo_c16_dlo_lo1.?.invalidate();
                            unpackUnivC16K4kSlot(self.bo_c16_dlo_lo1.?.ptr, B - 8, HIDDEN, self.dlo_lo_buf[8 * HIDDEN ..]);
                        }
                    }
                    try self.bo_c16_4k.?.invalidate();
                    unpackUnivC16Slot(self.bo_c16_4k.?.ptr, 4096, 4096, B, self.dhi_raw_buf);
                } else {
                    const me = &self.mexe_b4.?;
                    const b0 = @min(2, B);
                    fillUnivB4(&self.bo_b4_0.?, 4096, 4, HIDDEN, b0, self.mid_buf, FFN_DIM);
                    try self.bo_b4_0.?.flush();
                    if (B > 2) {
                        fillUnivB4(&self.bo_b4_2.?, 4096, 4, HIDDEN, B - 2, self.mid_buf[2 * FFN_DIM ..], FFN_DIM);
                        try self.bo_b4_2.?.flush();
                    }
                    fillUnivB4(&self.bo_b4_1.?, HIDDEN, 8, 4096, B, self.mid_buf[4096..], FFN_DIM);
                    try self.bo_b4_1.?.flush();

                    const ep3 = me.entry(3);
                    const ep1 = me.entry(1);
                    const r0 = [3]hrx.BufferRef{ lw.bo_dlo.?.ref(), self.bo_b4_0.?.ref(), self.bo_c4_dlo.?.ref() };
                    try ctx.recordDispatch(&ep3, &r0);
                    if (B > 2) {
                        try ctx.recordBarrier();
                        const r0b = [3]hrx.BufferRef{ lw.bo_dlo.?.ref(), self.bo_b4_2.?.ref(), self.bo_c4_dlo2.?.ref() };
                        try ctx.recordDispatch(&ep3, &r0b);
                    }
                    if (lw.dlo_is_dual8) {
                        try ctx.recordBarrier();
                        const r0l = [3]hrx.BufferRef{ lw.bo_dlo_lo.?.ref(), self.bo_b4_0.?.ref(), self.bo_c4_dlo_lo.?.ref() };
                        try ctx.recordDispatch(&ep3, &r0l);
                        if (B > 2) {
                            try ctx.recordBarrier();
                            const r0lb = [3]hrx.BufferRef{ lw.bo_dlo_lo.?.ref(), self.bo_b4_2.?.ref(), self.bo_c4_dlo_lo2.?.ref() };
                            try ctx.recordDispatch(&ep3, &r0lb);
                        }
                    }
                    try ctx.recordBarrier();
                    const r1 = [3]hrx.BufferRef{ lw.bo_dhi_d8.?.ref(), self.bo_b4_1.?.ref(), self.bo_c4_4k.?.ref() };
                    try ctx.recordDispatch(&ep1, &r1);
                    try ctx.synchronize();

                    try self.bo_c4_dlo.?.invalidate();
                    unpackUnivC4(&self.bo_c4_dlo.?, HIDDEN, 4, b0, HIDDEN, self.dlo_buf);
                    if (B > 2) {
                        try self.bo_c4_dlo2.?.invalidate();
                        unpackUnivC4(&self.bo_c4_dlo2.?, HIDDEN, 4, B - 2, HIDDEN, self.dlo_buf[2 * HIDDEN ..]);
                    }
                    if (lw.dlo_is_dual8) {
                        try self.bo_c4_dlo_lo.?.invalidate();
                        unpackUnivC4(&self.bo_c4_dlo_lo.?, HIDDEN, 4, b0, HIDDEN, self.dlo_lo_buf);
                        if (B > 2) {
                            try self.bo_c4_dlo_lo2.?.invalidate();
                            unpackUnivC4(&self.bo_c4_dlo_lo2.?, HIDDEN, 4, B - 2, HIDDEN, self.dlo_lo_buf[2 * HIDDEN ..]);
                        }
                    }
                    try self.bo_c4_4k.?.invalidate();
                    unpackUnivC4(&self.bo_c4_4k.?, 4096, 8, B, 4096, self.dhi_raw_buf);
                }
            } else {
                const half = if (lw.dlo_is_dual8) lw.dlo_raw.len / 2 else lw.dlo_raw.len;
                for (0..B) |t| {
                    cpuIronMatvec(&self.pool, lw.dlo_raw[0..half], self.mid_buf[t * FFN_DIM .. t * FFN_DIM + 4096], self.dlo_buf[t * HIDDEN .. (t + 1) * HIDDEN], HIDDEN, 4096, 4);
                    if (lw.dlo_is_dual8) {
                        cpuIronMatvec(&self.pool, lw.dlo_raw[half..], self.mid_buf[t * FFN_DIM .. t * FFN_DIM + 4096], self.dlo_lo_buf[t * HIDDEN .. (t + 1) * HIDDEN], HIDDEN, 4096, 4);
                    }
                    cpuIronMatvec(&self.pool, lw.dhi_d8_raw, self.mid_buf[t * FFN_DIM + 4096 .. (t + 1) * FFN_DIM], self.dhi_raw_buf[t * 4096 .. (t + 1) * 4096], 4096, HIDDEN, 8);
                }
            }
            for (0..B) |t| {
                const dlo = self.dlo_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                const dlo_lo = self.dlo_lo_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                const dhi = self.dhi_raw_buf[t * 4096 .. (t + 1) * 4096];
                const xv = self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN];
                var i: usize = 0;
                while (i + 8 <= HIDDEN) : (i += 8) {
                    const cur: V8 = xv[i..][0..8].*;
                    const v_lo: V8 = dlo[i..][0..8].*;
                    const v_lol: V8 = dlo_lo[i..][0..8].*;
                    const v_h0: V8 = dhi[i..][0..8].*;
                    const v_h1: V8 = dhi[HIDDEN + i ..][0..8].*;
                    xv[i..][0..8].* = cur + v_lo + v_lol + v_h0 + v_h1;
                }
            }
        }

        if (compute_last_logits) {
            const last_x = self.x_buf[(B - 1) * HIDDEN .. B * HIDDEN];
            rmsNorm(self.xn_buf[0..HIDDEN], last_x, &self.out_norm, self.rms_eps);
            self.computeLmHead(self.xn_buf[0..HIDDEN]);
        }
    }

    pub const GenStats = struct {
        prompt_tokens: usize = 0,
        cached_tokens: usize = 0,
        gen_tokens: usize = 0,
        prefill_ms: f64 = 0.0,
        decode_ms: f64 = 0.0,
        cancelled: bool = false,
    };

    pub const TokenCallback = *const fn (ctx: *anyopaque, token_id: u32, piece: []const u8) bool;

    /// Generate up to `max_new_tokens` from `prompt_ids` with exact prefix caching,
    /// streaming callback (return `false` to cancel on client disconnect), and sampling.
    pub fn generate(
        self: *HyMtEngine,
        freq: i64,
        prompt_ids: []const u32,
        max_new_tokens: usize,
        samp: sampling.SamplingParams,
        cb_ctx: ?*anyopaque,
        cb_fn: ?TokenCallback,
    ) !GenStats {
        var st = GenStats{ .prompt_tokens = prompt_ids.len };
        if (prompt_ids.len == 0) return st;

        // 1. Exact prefix cache hit length (always re-evaluate at least the final prompt token for logits)
        var common: usize = 0;
        const max_common = @min(self.cached_ids.items.len, prompt_ids.len -| 1);
        while (common < max_common and self.cached_ids.items[common] == prompt_ids[common]) : (common += 1) {}
        st.cached_tokens = common;
        self.cached_ids.shrinkRetainingCapacity(common);

        // 2. Prefill remaining prompt tokens in B16 (if loaded) or B4 chunks
        const t_pf0 = nowUs(freq);
        const pf_chunk: usize = if (self.mexe_b16 != null) 16 else MAX_B4;
        var pos: usize = common;
        while (pos < prompt_ids.len) {
            const rem = prompt_ids.len - pos;
            const step = @min(pf_chunk, rem);
            const is_last = (pos + step == prompt_ids.len);
            try self.forwardChunk(prompt_ids[pos .. pos + step], pos, is_last);
            try self.cached_ids.appendSlice(self.a, prompt_ids[pos .. pos + step]);
            pos += step;
        }
        st.prefill_ms = (nowUs(freq) - t_pf0) / 1000.0;

        // 3. Autoregressive decode loop
        const t_dec0 = nowUs(freq);
        var prng = std.Random.DefaultPrng.init(@as(u64, @intFromFloat(@max(1.0, t_dec0))));
        const rng = prng.random();
        var hist: std.ArrayList(u32) = .empty;
        defer hist.deinit(self.a);
        try hist.appendSlice(self.a, prompt_ids);

        var tok_buf: [1]u32 = undefined;
        for (0..max_new_tokens) |_| {
            const next_id: u32 = if (samp.isPureGreedy()) blk: {
                var best_v: f32 = -std.math.inf(f32);
                var best_i: usize = 0;
                for (0..self.vocab_size) |vi| {
                    if (self.logits[vi] > best_v) {
                        best_v = self.logits[vi];
                        best_i = vi;
                    }
                }
                break :blk @intCast(best_i);
            } else blk: {
                var tk = sampling.TopK32{};
                for (0..self.vocab_size) |vi| tk.push(self.logits[vi], @intCast(vi));
                const dist = sampling.Dist32.buildFromTopK(&tk, hist.items, samp);
                break :blk dist.sample(rng);
            };
            if (self.isStopToken(next_id)) break;
            st.gen_tokens += 1;
            try hist.append(self.a, next_id);

            if (cb_fn) |f| {
                const piece = self.tok.decodeToken(next_id);
                if (!f(cb_ctx.?, next_id, piece)) {
                    st.cancelled = true;
                    break;
                }
            }

            if (pos >= self.max_ctx) break;
            tok_buf[0] = next_id;
            try self.forwardChunk(&tok_buf, pos, true);
            try self.cached_ids.append(self.a, next_id);
            pos += 1;
        }
        st.decode_ms = (nowUs(freq) - t_dec0) / 1000.0;
        return st;
    }
};

/// CLI command: `trihelix run-hymt <univ_b4_dir|cpu> <Hy-MT3.xdna> [prompt] [max_tokens=128]`
pub fn runHyMtCli(
    a: std.mem.Allocator,
    ctx_opt: ?*const hrx.Context,
    freq: i64,
    univ_b4_dir: []const u8,
    xdna_path: [*:0]const u8,
    prompt: []const u8,
    max_new_tokens: usize,
) !void {
    const eng = try HyMtEngine.init(a, ctx_opt, freq, univ_b4_dir, xdna_path);
    defer eng.deinit();

    const msgs = [1]tok_mod.Tokenizer.ChatMessage{.{ .role = "user", .content = prompt }};
    const prompt_ids = try eng.tok.encodeHunyuanMessages(&msgs);
    defer a.free(prompt_ids);

    printf("Prompt ({d} tokens):\n{s}\n---\n", .{ prompt_ids.len, prompt });
    const Cb = struct {
        fn onTok(_: *anyopaque, _: u32, piece: []const u8) bool {
            writeStdout(piece);
            return true;
        }
    };
    var dummy: u8 = 0;
    const st = try eng.generate(freq, prompt_ids, max_new_tokens, .{ .temperature = 0.0 }, &dummy, Cb.onTok);
    const pf_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prompt_tokens)) / (st.prefill_ms / 1000.0) else 0.0;
    const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.gen_tokens)) / (st.decode_ms / 1000.0) else 0.0;
    printf("\n---\n[Hy-MT3] prefill={d} tok in {d:.1} ms ({d:.1} tok/s) | decode={d} tok in {d:.1} ms ({d:.2} tok/s)\n", .{
        st.prompt_tokens, st.prefill_ms, pf_tps, st.gen_tokens, st.decode_ms, dec_tps,
    });
}

// =============================================================================
// Exact FP32 GGUF Reference vs `.xdna` Teacher-Forced Logit KL-Divergence Eval
// =============================================================================

const KL_REF_MAGIC = "KLREF01\x00".*;

const EVAL_PROMPTS = [_][]const u8{
    "Translate the following text into Finnish. Note that you should only output the translated result without any additional explanation:\n\nThe local neural processing unit runs machine translation offline at low power while keeping the GPU completely free for rendering and coding tools.",
    "Translate the following text into English. Note that you should only output the translated result without any additional explanation:\n\nPaikallinen neuroverkkosuoritin kääntää verkkosivut ilman pilvipalvelua ja pitää näytönohjaimen täysin vapaana muuhun työhön.",
    "Translate the following text into English. Note that you should only output the translated result without any additional explanation:\n\n本地神经网络处理器可以在完全离线的情况下高效运行大语言模型翻译，既保护用户隐私，又显著降低笔记本电脑的功耗。",
    "Translate the following text into German. Note that you should only output the translated result without any additional explanation:\n\nOpen-source browser extensions let developers inspect every request, customize domain glossaries, and connect to any local OpenAI-compatible server.",
};

/// Parallel FP32 reference matvec over a preloaded matrix in RAM for fast exact KL eval.
fn refMatvecF32Pool(pool: *q4.ThreadPool, mat_f32: []const f32, M: usize, K: usize, x: []const f32, out: []f32) void {
    const Ctx = struct {
        mat: []const f32,
        K: usize,
        x: []const f32,
        out: []f32,
        fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (r0..r1) |r| {
                const row = c.mat[r * c.K .. (r + 1) * c.K];
                var acc: V8 = @splat(0.0);
                var k: usize = 0;
                while (k + 8 <= c.K) : (k += 8) {
                    const rv: V8 = row[k..][0..8].*;
                    const xv: V8 = c.x[k..][0..8].*;
                    acc = @mulAdd(V8, rv, xv, acc);
                }
                var sum = @reduce(.Add, acc);
                while (k < c.K) : (k += 1) sum += row[k] * c.x[k];
                c.out[r] = sum;
            }
        }
    };
    const ctx = Ctx{ .mat = mat_f32, .K = K, .x = x, .out = out };
    pool.parallelForStep(M, 32, Ctx.run, @ptrCast(&ctx));
}

fn evalGgufExactLogits(
    a: std.mem.Allocator,
    gguf_path: [*:0]const u8,
    out_ref_path: [*:0]const u8,
) !void {
    var gf = try gguf.GgufFile.openWithMeta(a, gguf_path);
    defer gf.close();
    var tok = try tok_mod.Tokenizer.loadFromGguf(a, &gf);
    defer tok.deinit();

    const n_layers: usize = gf.getU32("hunyuan-dense.block_count") orelse 32;
    const rope_theta: f32 = gf.getF32("hunyuan-dense.rope.freq_base") orelse 11158840.0;
    const rms_eps: f32 = gf.getF32("hunyuan-dense.attention.layer_norm_rms_epsilon") orelse 1e-5;
    const embd_ti = gf.findTensor("token_embd.weight") orelse return error.MissingEmbeddings;
    const vocab_size: usize = @intCast(embd_ti.dims[1]);

    var inv_freqs: [HEAD_DIM / 2]f32 = undefined;
    for (0..HEAD_DIM / 2) |i| {
        inv_freqs[i] = std.math.pow(f32, rope_theta, -2.0 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(HEAD_DIM)));
    }

    var all_ids: std.ArrayList(u32) = .empty;
    defer all_ids.deinit(a);
    for (EVAL_PROMPTS) |p| {
        const msgs = [1]tok_mod.Tokenizer.ChatMessage{.{ .role = "user", .content = p }};
        const ids = try tok.encodeHunyuanMessages(&msgs);
        defer a.free(ids);
        try all_ids.appendSlice(a, ids);
    }
    const n_toks = all_ids.items.len;
    const n_preds = n_toks - 1;
    printf("[eval-kl-hymt] Computing EXACT FP32 Q8_0 reference on {d} tokens ({d} predictions, V={d})...\n", .{
        n_toks, n_preds, vocab_size,
    });

    var pool = q4.ThreadPool{};
    pool.init(16);
    defer pool.deinit();

    const raw_scr = try a.alloc(u8, 64 * 1024 * 1024);
    defer a.free(raw_scr);

    // Layer-first exact FP32 pass: read each layer's weights from GGUF ONCE for all `n_preds` tokens!
    const h_all = try a.alloc(f32, n_preds * HIDDEN);
    defer a.free(h_all);
    for (0..n_preds) |pos| {
        try gf.readRowsF32(embd_ti, all_ids.items[pos], 1, raw_scr, h_all[pos * HIDDEN .. (pos + 1) * HIDDEN]);
    }

    const q_w = try a.alloc(f32, Q_DIM * HIDDEN);
    defer a.free(q_w);
    const k_w = try a.alloc(f32, KV_DIM * HIDDEN);
    defer a.free(k_w);
    const v_w = try a.alloc(f32, KV_DIM * HIDDEN);
    defer a.free(v_w);
    const o_w = try a.alloc(f32, HIDDEN * HIDDEN);
    defer a.free(o_w);
    const g_w = try a.alloc(f32, FFN_DIM * HIDDEN);
    defer a.free(g_w);
    const u_w = try a.alloc(f32, FFN_DIM * HIDDEN);
    defer a.free(u_w);
    const d_w = try a.alloc(f32, HIDDEN * FFN_DIM);
    defer a.free(d_w);

    const k_all = try a.alloc(f32, n_preds * KV_DIM);
    defer a.free(k_all);
    const v_all = try a.alloc(f32, n_preds * KV_DIM);
    defer a.free(v_all);
    const scores = try a.alloc(f32, n_preds);
    defer a.free(scores);

    var xn: [HIDDEN]f32 = undefined;
    var q: [Q_DIM]f32 = undefined;
    var attn_out: [HIDDEN]f32 = undefined;
    var o_out: [HIDDEN]f32 = undefined;
    var gate: [FFN_DIM]f32 = undefined;
    var up: [FFN_DIM]f32 = undefined;
    var mid: [FFN_DIM]f32 = undefined;
    var down: [HIDDEN]f32 = undefined;
    var an: [HIDDEN]f32 = undefined;
    var fn_w: [HIDDEN]f32 = undefined;
    var qn: [HEAD_DIM]f32 = undefined;
    var kn: [HEAD_DIM]f32 = undefined;
    var nb: [96]u8 = undefined;

    for (0..n_layers) |l| {
        try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_norm.weight", .{l})).?, 0, 1, raw_scr, &an);
        try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.weight", .{l})).?, 0, 1, raw_scr, &fn_w);
        try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_q_norm.weight", .{l})).?, 0, 1, raw_scr, &qn);
        try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_k_norm.weight", .{l})).?, 0, 1, raw_scr, &kn);
        try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_q.weight", .{l})).?, 0, Q_DIM, raw_scr, q_w);
        try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_k.weight", .{l})).?, 0, KV_DIM, raw_scr, k_w);
        try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_v.weight", .{l})).?, 0, KV_DIM, raw_scr, v_w);
        try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_output.weight", .{l})).?, 0, HIDDEN, raw_scr, o_w);
        try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate.weight", .{l})).?, 0, FFN_DIM, raw_scr, g_w);
        try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_up.weight", .{l})).?, 0, FFN_DIM, raw_scr, u_w);
        try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down.weight", .{l})).?, 0, HIDDEN, raw_scr, d_w);

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));
        for (0..n_preds) |pos| {
            const x = h_all[pos * HIDDEN .. (pos + 1) * HIDDEN];
            rmsNorm(&xn, x, &an, rms_eps);
            refMatvecF32Pool(&pool, q_w, Q_DIM, HIDDEN, &xn, &q);
            const kp_cur = k_all[pos * KV_DIM .. (pos + 1) * KV_DIM];
            const vp_cur = v_all[pos * KV_DIM .. (pos + 1) * KV_DIM];
            refMatvecF32Pool(&pool, k_w, KV_DIM, HIDDEN, &xn, kp_cur);
            refMatvecF32Pool(&pool, v_w, KV_DIM, HIDDEN, &xn, vp_cur);

            applyRopeNeox(&q, N_HEADS, pos, &inv_freqs);
            applyRopeNeox(kp_cur, N_KV, pos, &inv_freqs);
            for (0..N_HEADS) |h| rmsNorm(q[h * HEAD_DIM ..][0..HEAD_DIM], q[h * HEAD_DIM ..][0..HEAD_DIM], &qn, rms_eps);
            for (0..N_KV) |h| rmsNorm(kp_cur[h * HEAD_DIM ..][0..HEAD_DIM], kp_cur[h * HEAD_DIM ..][0..HEAD_DIM], &kn, rms_eps);

            for (0..N_HEADS) |h| {
                const kvh = h / N_GQA;
                const qh = q[h * HEAD_DIM ..][0..HEAD_DIM];
                var max_s: f32 = -std.math.inf(f32);
                for (0..pos + 1) |p| {
                    const kp = k_all[p * KV_DIM + kvh * HEAD_DIM ..][0..HEAD_DIM];
                    var dot: f32 = 0.0;
                    for (0..HEAD_DIM) |d| dot += qh[d] * kp[d];
                    scores[p] = dot * scale;
                    if (scores[p] > max_s) max_s = scores[p];
                }
                var se: f32 = 0.0;
                for (0..pos + 1) |p| {
                    scores[p] = @exp(scores[p] - max_s);
                    se += scores[p];
                }
                const out_h = attn_out[h * HEAD_DIM ..][0..HEAD_DIM];
                @memset(out_h, 0.0);
                for (0..pos + 1) |p| {
                    const w = scores[p] / se;
                    const vp = v_all[p * KV_DIM + kvh * HEAD_DIM ..][0..HEAD_DIM];
                    for (0..HEAD_DIM) |d| out_h[d] += w * vp[d];
                }
            }
            refMatvecF32Pool(&pool, o_w, HIDDEN, HIDDEN, &attn_out, &o_out);
            for (0..HIDDEN) |i| x[i] += o_out[i];

            rmsNorm(&xn, x, &fn_w, rms_eps);
            refMatvecF32Pool(&pool, g_w, FFN_DIM, HIDDEN, &xn, &gate);
            refMatvecF32Pool(&pool, u_w, FFN_DIM, HIDDEN, &xn, &up);
            for (0..FFN_DIM) |i| mid[i] = (gate[i] / (1.0 + @exp(-gate[i]))) * up[i];
            refMatvecF32Pool(&pool, d_w, HIDDEN, FFN_DIM, &mid, &down);
            for (0..HIDDEN) |i| x[i] += down[i];
        }
        if ((l + 1) % 8 == 0 or l + 1 == n_layers) {
            printf("  [eval-kl-hymt] ref layer {d}/{d}\n", .{ l + 1, n_layers });
        }
    }

    var out_norm: [HIDDEN]f32 = undefined;
    try gf.readRowsF32(gf.findTensor("output_norm.weight").?, 0, 1, raw_scr, &out_norm);
    for (0..n_preds) |pos| {
        const x = h_all[pos * HIDDEN .. (pos + 1) * HIDDEN];
        rmsNorm(x, x, &out_norm, rms_eps);
    }

    const ref_logits = try a.alloc(f32, n_preds * vocab_size);
    defer a.free(ref_logits);
    const lm_chunk: usize = 4096;
    const lm_w = try a.alloc(f32, lm_chunk * HIDDEN);
    defer a.free(lm_w);
    var r0: usize = 0;
    while (r0 < vocab_size) {
        const nr = @min(lm_chunk, vocab_size - r0);
        try gf.readRowsF32(embd_ti, r0, nr, raw_scr, lm_w[0 .. nr * HIDDEN]);
        for (0..n_preds) |pos| {
            refMatvecF32Pool(&pool, lm_w[0 .. nr * HIDDEN], nr, HIDDEN, h_all[pos * HIDDEN .. (pos + 1) * HIDDEN], ref_logits[pos * vocab_size + r0 .. pos * vocab_size + r0 + nr]);
        }
        r0 += nr;
    }

    // Write compact reference binary: magic(8) + n_preds(u32) + vocab(u32) + ids(n_toks*u32) + logits(f16)
    const fh = win.CreateFileA(out_ref_path, win.GENERIC_WRITE, 0, null, win.CREATE_ALWAYS, win.FILE_ATTRIBUTE_NORMAL, null);
    if (@intFromPtr(fh) == win.INVALID_HANDLE_VALUE) return error.CreateFailed;
    defer _ = win.CloseHandle(fh);
    const writeAll = struct {
        fn f(h: win.HANDLE, data: []const u8) !void {
            var off: usize = 0;
            while (off < data.len) {
                const ch: win.DWORD = @intCast(@min(data.len - off, 64 * 1024 * 1024));
                var w: win.DWORD = 0;
                if (win.WriteFile(h, data.ptr + off, ch, &w, null) == 0 or w == 0) return error.IoFailed;
                off += w;
            }
        }
    }.f;

    var hdr: [16]u8 = undefined;
    @memcpy(hdr[0..8], &KL_REF_MAGIC);
    std.mem.writeInt(u32, hdr[8..12], @intCast(n_preds), .little);
    std.mem.writeInt(u32, hdr[12..16], @intCast(vocab_size), .little);
    try writeAll(fh, &hdr);
    try writeAll(fh, std.mem.sliceAsBytes(all_ids.items));
    const f16_buf = try a.alloc(f16, n_preds * vocab_size);
    defer a.free(f16_buf);
    q4.storeF32ToF16(f16_buf, ref_logits);
    try writeAll(fh, std.mem.sliceAsBytes(f16_buf));
    printf("[eval-kl-hymt] Saved exact FP32 Q8_0 reference ({d} preds x {d} vocab) -> {s}\n", .{
        n_preds, vocab_size, std.mem.span(out_ref_path),
    });
}

pub fn evalKlHyMt(
    a: std.mem.Allocator,
    ctx_opt: ?*const hrx.Context,
    freq: i64,
    model_path: [*:0]const u8,
    save_ref: bool,
    ref_path: [*:0]const u8,
    univ_b4_dir: []const u8,
) !void {
    if (save_ref) {
        return evalGgufExactLogits(a, model_path, ref_path);
    }

    // Compare `.xdna` candidate against saved FP32 reference!
    const ref_bytes = try readFileAll(a, ref_path);
    defer a.free(ref_bytes);
    if (ref_bytes.len < 16 or !std.mem.eql(u8, ref_bytes[0..8], &KL_REF_MAGIC)) return error.InvalidKlRef;
    const n_preds: usize = std.mem.readInt(u32, ref_bytes[8..12], .little);
    const vocab_size: usize = std.mem.readInt(u32, ref_bytes[12..16], .little);
    const n_toks = n_preds + 1;
    const ids_ptr: [*]align(1) const u32 = @ptrCast(ref_bytes.ptr + 16);
    const ids = try a.alloc(u32, n_toks);
    defer a.free(ids);
    for (0..n_toks) |i| ids[i] = ids_ptr[i];
    const ref_f16_ptr: [*]align(1) const f16 = @ptrCast(ref_bytes.ptr + 16 + n_toks * 4);

    const eng = try HyMtEngine.init(a, ctx_opt, freq, univ_b4_dir, model_path);
    defer eng.deinit();

    const kls = try a.alloc(f64, n_preds);
    defer a.free(kls);
    var ref_nll_sum: f64 = 0.0;
    var cand_nll_sum: f64 = 0.0;
    var top1_hits: usize = 0;
    var top5_overlap_sum: f64 = 0.0;

    const p_buf = try a.alloc(f64, vocab_size);
    defer a.free(p_buf);
    const logq_buf = try a.alloc(f64, vocab_size);
    defer a.free(logq_buf);

    for (0..n_preds) |pos| {
        const tok_arr = [1]u32{ids[pos]};
        try eng.forwardChunk(&tok_arr, pos, true);

        const ref_row = ref_f16_ptr + pos * vocab_size;
        const cand_row = eng.logits[0..vocab_size];

        var rmax: f64 = -std.math.inf(f64);
        var cmax: f64 = -std.math.inf(f64);
        var r_top1: usize = 0;
        var c_top1: usize = 0;
        for (0..vocab_size) |v| {
            const rv: f64 = @floatCast(ref_row[v]);
            const cv: f64 = @floatCast(cand_row[v]);
            if (rv > rmax) {
                rmax = rv;
                r_top1 = v;
            }
            if (cv > cmax) {
                cmax = cv;
                c_top1 = v;
            }
        }
        if (r_top1 == c_top1) top1_hits += 1;

        var r_sum_e: f64 = 0.0;
        var c_sum_e: f64 = 0.0;
        for (0..vocab_size) |v| {
            const re = @exp(@as(f64, @floatCast(ref_row[v])) - rmax);
            const ce = @exp(@as(f64, @floatCast(cand_row[v])) - cmax);
            p_buf[v] = re;
            logq_buf[v] = ce;
            r_sum_e += re;
            c_sum_e += ce;
        }
        const log_rz = rmax + @log(r_sum_e);
        const log_cz = cmax + @log(c_sum_e);
        var kl: f64 = 0.0;
        for (0..vocab_size) |v| {
            const p = p_buf[v] / r_sum_e;
            if (p > 1e-15) {
                const logp = @as(f64, @floatCast(ref_row[v])) - log_rz;
                const logq = @as(f64, @floatCast(cand_row[v])) - log_cz;
                kl += p * (logp - logq);
            }
        }
        kls[pos] = kl;

        const target: usize = @intCast(ids[pos + 1]);
        ref_nll_sum += -( @as(f64, @floatCast(ref_row[target])) - log_rz );
        cand_nll_sum += -( @as(f64, @floatCast(cand_row[target])) - log_cz );

        // Top-5 overlap
        var r_top5: [5]usize = .{ 0, 0, 0, 0, 0 };
        var r_val5: [5]f32 = @splat(-std.math.inf(f32));
        var c_top5: [5]usize = .{ 0, 0, 0, 0, 0 };
        var c_val5: [5]f32 = @splat(-std.math.inf(f32));
        for (0..vocab_size) |v| {
            const rv: f32 = @floatCast(ref_row[v]);
            if (rv > r_val5[4]) {
                var j: usize = 4;
                while (j > 0 and rv > r_val5[j - 1]) : (j -= 1) {
                    r_val5[j] = r_val5[j - 1];
                    r_top5[j] = r_top5[j - 1];
                }
                r_val5[j] = rv;
                r_top5[j] = v;
            }
            const cv: f32 = cand_row[v];
            if (cv > c_val5[4]) {
                var j: usize = 4;
                while (j > 0 and cv > c_val5[j - 1]) : (j -= 1) {
                    c_val5[j] = c_val5[j - 1];
                    c_top5[j] = c_top5[j - 1];
                }
                c_val5[j] = cv;
                c_top5[j] = v;
            }
        }
        var ov: usize = 0;
        for (r_top5) |ri| {
            for (c_top5) |ci| {
                if (ri == ci) {
                    ov += 1;
                    break;
                }
            }
        }
        top5_overlap_sum += @as(f64, @floatFromInt(ov)) / 5.0;
    }

    var kl_mean: f64 = 0.0;
    var kl_max: f64 = 0.0;
    for (kls) |v| {
        kl_mean += v;
        if (v > kl_max) kl_max = v;
    }
    kl_mean /= @as(f64, @floatFromInt(n_preds));
    std.mem.sort(f64, kls, {}, std.sort.asc(f64));
    const kl_med = kls[n_preds / 2];
    const kl_p95 = kls[(n_preds * 95) / 100];
    const ref_ppl = @exp(ref_nll_sum / @as(f64, @floatFromInt(n_preds)));
    const cand_ppl = @exp(cand_nll_sum / @as(f64, @floatFromInt(n_preds)));

    printf("\n=== Hy-MT3-1.8B Exact Logit KL-Divergence ({d} preds x {d} vocab) ===\n", .{ n_preds, vocab_size });
    printf("  Ref PPL (Q8_0 FP32) : {d:.6}\n", .{ref_ppl});
    printf("  Cand PPL (.xdna v2) : {d:.6} (dPPL = {d:.4})\n", .{ cand_ppl, cand_ppl - ref_ppl });
    printf("  Mean KL(P||Q)       : {d:.6} nats\n", .{kl_mean});
    printf("  Median KL           : {d:.6} nats\n", .{kl_med});
    printf("  P95 KL / Max KL     : {d:.6} / {d:.6} nats\n", .{ kl_p95, kl_max });
    printf("  Top-1 Agreement     : {d}/{d} ({d:.2}%)\n", .{
        top1_hits, n_preds, 100.0 * @as(f64, @floatFromInt(top1_hits)) / @as(f64, @floatFromInt(n_preds)),
    });
    printf("  Top-5 Overlap       : {d:.2}%\n", .{
        100.0 * top5_overlap_sum / @as(f64, @floatFromInt(n_preds)),
    });
}

test "HyMtEngine runGqaAttentionParallel matches F32 reference for F16 and Q8_32" {
    const a = std.testing.allocator;
    const seq_len: usize = 67; // tests multiple 16-key tiles + partial tail
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));

    var pool = q4.ThreadPool{};
    pool.init(4);
    defer pool.deinit();

    const k_f32 = try a.alloc(f32, seq_len * KV_DIM);
    defer a.free(k_f32);
    const v_f32 = try a.alloc(f32, seq_len * KV_DIM);
    defer a.free(v_f32);
    for (0..seq_len * KV_DIM) |i| {
        const fi: f32 = @floatFromInt(i + 1);
        k_f32[i] = @sin(fi * 0.037) * 0.9;
        v_f32[i] = @cos(fi * 0.053) * 0.7;
    }

    var q: [Q_DIM]f32 = undefined;
    for (0..Q_DIM) |i| q[i] = @sin(@as(f32, @floatFromInt(i + 3)) * 0.071) * 0.8;

    // Exact F32 reference
    var ref_out: [Q_DIM]f32 = @splat(0.0);
    var scores_ref: [seq_len]f32 = undefined;
    for (0..N_HEADS) |h| {
        const kvh = h / N_GQA;
        const qh = q[h * HEAD_DIM ..][0..HEAD_DIM];
        var mx: f32 = -std.math.inf(f32);
        for (0..seq_len) |p| {
            var dot: f32 = 0.0;
            const kp = k_f32[p * KV_DIM + kvh * HEAD_DIM ..][0..HEAD_DIM];
            for (0..HEAD_DIM) |d| dot += qh[d] * kp[d];
            scores_ref[p] = dot * scale;
            if (scores_ref[p] > mx) mx = scores_ref[p];
        }
        var sum_e: f32 = 0.0;
        for (0..seq_len) |p| {
            scores_ref[p] = @exp(scores_ref[p] - mx);
            sum_e += scores_ref[p];
        }
        const oh = ref_out[h * HEAD_DIM ..][0..HEAD_DIM];
        for (0..seq_len) |p| {
            const w = scores_ref[p] / sum_e;
            const vp = v_f32[p * KV_DIM + kvh * HEAD_DIM ..][0..HEAD_DIM];
            for (0..HEAD_DIM) |d| oh[d] += w * vp[d];
        }
    }

    // F16 path
    const k_f16 = try a.alloc(f16, seq_len * KV_DIM);
    defer a.free(k_f16);
    const v_f16 = try a.alloc(f16, seq_len * KV_DIM);
    defer a.free(v_f16);
    for (0..seq_len) |p| {
        q4.storeF32ToF16(k_f16[p * KV_DIM ..][0..KV_DIM], k_f32[p * KV_DIM ..][0..KV_DIM]);
        q4.storeF32ToF16(v_f16[p * KV_DIM ..][0..KV_DIM], v_f32[p * KV_DIM ..][0..KV_DIM]);
    }
    var out_f16: [Q_DIM]f32 = undefined;
    HyMtEngine.runGqaAttentionParallel(&pool, .f16, k_f16, v_f16, &.{}, &.{}, &.{}, &.{}, 0, seq_len, scale, &q, &out_f16);
    for (0..Q_DIM) |i| try std.testing.expectApproxEqAbs(ref_out[i], out_f16[i], 2e-3);

    // Q8_32 path
    const k_q8 = try a.alloc(i8, seq_len * KV_DIM);
    defer a.free(k_q8);
    const k_sc = try a.alloc(f16, (seq_len * KV_DIM) / 32);
    defer a.free(k_sc);
    const v_q8 = try a.alloc(i8, seq_len * KV_DIM);
    defer a.free(v_q8);
    const v_sc = try a.alloc(f16, (seq_len * KV_DIM) / 32);
    defer a.free(v_sc);
    for (0..seq_len) |p| {
        kv_cache.quantizeF32ToQ8Block32(k_q8[p * KV_DIM ..][0..KV_DIM], k_sc[(p * KV_DIM) / 32 ..][0 .. KV_DIM / 32], k_f32[p * KV_DIM ..][0..KV_DIM]);
        kv_cache.quantizeF32ToQ8Block32(v_q8[p * KV_DIM ..][0..KV_DIM], v_sc[(p * KV_DIM) / 32 ..][0 .. KV_DIM / 32], v_f32[p * KV_DIM ..][0..KV_DIM]);
    }
    var out_q8: [Q_DIM]f32 = undefined;
    HyMtEngine.runGqaAttentionParallel(&pool, .q8, &.{}, &.{}, k_q8, k_sc, v_q8, v_sc, 0, seq_len, scale, &q, &out_q8);
    for (0..Q_DIM) |i| try std.testing.expectApproxEqAbs(ref_out[i], out_q8[i], 8e-3);
}
