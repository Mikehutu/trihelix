//! `embedding_gemma2` — Pure-Zig Zen 5 AVX-512 VNNI Runtime for `google/embeddinggemma-2`
//! (Apache-2.0, 270M text backbone, 24L bidirectional Gemma-4 encoder + PLE,
//! 768-d Matryoshka `128/256/512/768`).

const std = @import("std");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const q4 = @import("qwen4_ops.zig");
const tok_mod = @import("tokenizer.zig");
const xfmt = @import("xdna_format.zig");
const vis_mod = @import("embedding_gemma2_vision.zig");
const aud_mod = @import("embedding_gemma2_audio.zig");
const media = @import("media_decode.zig");
const win = hrx.win;

const V8 = @Vector(8, f32);
const V16 = @Vector(16, f32);

pub const HIDDEN: usize = 512;
pub const FF_DIM: usize = 2048;
pub const EMBED_DIM: usize = 768;
pub const N_LAYERS: usize = 24;
pub const N_HEADS: usize = 4;
pub const VOCAB_SIZE: usize = 262_144;
pub const SLIDING_WINDOW: usize = 512;
pub const RMS_EPS: f32 = 1e-6;
pub const BOS_ID: u32 = 2;
pub const EOS_ID: u32 = 1;
pub const BOI_ID: u32 = 255999;
pub const IMAGE_ID: u32 = 258880;
pub const EOI_ID: u32 = 258882;
pub const BOA_ID: u32 = 256000;
pub const AUDIO_ID: u32 = 258881;
pub const EOA_ID: u32 = 258883;
pub const VIDEO_ID: u32 = 258884;

pub inline fn isFullLayer(layer_idx: usize) bool {
    return layer_idx == 5 or layer_idx == 11 or layer_idx == 17 or layer_idx == 23;
}

pub inline fn layerHeadDim(layer_idx: usize) usize {
    return if (isFullLayer(layer_idx)) 512 else 256;
}

pub inline fn layerNumKv(layer_idx: usize) usize {
    return if (isFullLayer(layer_idx)) 1 else 2;
}

pub fn promptPrefix(name: []const u8) ?[]const u8 {
    const map = [_]struct { k: []const u8, v: []const u8 }{
        .{ .k = "query", .v = "task: search result | query: " },
        .{ .k = "Retrieval-query", .v = "task: search result | query: " },
        .{ .k = "SearchQuery", .v = "task: search result | query: " },
        .{ .k = "Retrieval", .v = "task: search result | query: " },
        .{ .k = "Reranking", .v = "task: search result | query: " },
        .{ .k = "BitextMining", .v = "task: search result | query: " },
        .{ .k = "FactChecking", .v = "task: fact checking | query: " },
        .{ .k = "QuestionAnswering", .v = "task: question answering | query: " },
        .{ .k = "document", .v = "title: none | text: " },
        .{ .k = "Retrieval-document", .v = "title: none | text: " },
        .{ .k = "Document", .v = "title: none | text: " },
        .{ .k = "Classification", .v = "task: classification | query: " },
        .{ .k = "MultilabelClassification", .v = "task: classification | query: " },
        .{ .k = "Clustering", .v = "task: clustering | query: " },
        .{ .k = "CodeRetrieval", .v = "task: code retrieval | query: " },
        .{ .k = "InstructionRetrieval", .v = "task: code retrieval | query: " },
        .{ .k = "STS", .v = "task: sentence similarity | query: " },
        .{ .k = "SentenceSimilarity", .v = "task: sentence similarity | query: " },
        .{ .k = "PairClassification", .v = "task: sentence similarity | query: " },
        .{ .k = "Summarization", .v = "task: sentence similarity | query: " },
    };
    for (map) |kv| {
        if (std.mem.eql(u8, kv.k, name)) return kv.v;
    }
    return null;
}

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
    if (comptime hrx.is_supported) {
        var t: i64 = 0;
        _ = win.QueryPerformanceCounter(&t);
        if (freq > 0) return @as(f64, @floatFromInt(t)) * 1_000_000.0 / @as(f64, @floatFromInt(freq));
    }
    return 0.0;
}

fn defaultThreads() usize {
    var buf: [32]u8 = undefined;
    if (hrx.getEnvCompat("TRIHELIX_THREADS", &buf)) |s| {
        const parsed = std.fmt.parseInt(usize, std.mem.trim(u8, s, " \t\r\n"), 10) catch 0;
        if (parsed >= 1) return @min(parsed, 64);
    }
    return 12;
}

fn readFileAlloc(a: std.mem.Allocator, path: []const u8) ![]u8 {
    var f = try std.Io.Dir.cwd().openFile(std.Io.Threaded.global_single_threaded.io(), path, .{});
    defer f.close(std.Io.Threaded.global_single_threaded.io());
    const stat = try f.stat(std.Io.Threaded.global_single_threaded.io());
    const buf = try a.alloc(u8, @intCast(stat.size));
    errdefer a.free(buf);
    var off: usize = 0;
    while (off < buf.len) {
        const n = try f.readPositionalAll(std.Io.Threaded.global_single_threaded.io(), buf[off..], off);
        if (n == 0) break;
        off += n;
    }
    return buf[0..off];
}

// =============================================================================
// Pure-Zig Zen 5 AVX-512 VNNI Inference Engine
// =============================================================================

pub const LayerWeights = struct {
    q: []const u8,
    k: []const u8,
    v: []const u8,
    o: []const u8,
    gate: []const u8,
    up: []const u8,
    down: []const u8,
    ple_gate: []const u8,
    ple_proj: []const u8,

    in_norm: []const f32,
    q_norm: []const f32,
    k_norm: []const f32,
    post_attn_norm: []const f32,
    pre_ff_norm: []const f32,
    post_ff_norm: []const f32,
    ple_norm: []const f32,
    scalar: f32,
};

pub fn requireTensor(xf: *const xfmt.XdnaFile, name: []const u8) !xfmt.TensorView {
    return xf.findTensor(name) orelse return error.MissingXdnaTensor;
}

pub fn requireF32Slice(xf: *const xfmt.XdnaFile, name: []const u8, expected_elems: usize) ![]const f32 {
    const tv = try requireTensor(xf, name);
    if (tv.entry.dtype != @intFromEnum(xfmt.DType.f32) or tv.data.len < expected_elems * 4) {
        return error.InvalidTensorFormat;
    }
    const ptr: [*]const f32 = @ptrCast(@alignCast(tv.data.ptr));
    return ptr[0..expected_elems];
}

/// Exact PyTorch `nn.GELU(approximate='tanh')`:
/// Uses exact identity `0.5 * x * (1 + tanh(z)) == x * sigmoid(2 * z)` with 16-wide AVX-512 `fastSigmoidV16`.
pub fn geluTanhSlice(vals: []f32) void {
    const k_sqrt_2_over_pi: V16 = @splat(0.7978845608028654);
    const k_coeff: V16 = @splat(0.044715);
    const vtwo: V16 = @splat(2.0);
    var i: usize = 0;
    while (i + 16 <= vals.len) : (i += 16) {
        const x: V16 = vals[i..][0..16].*;
        const inner = k_sqrt_2_over_pi * (x + k_coeff * x * x * x);
        vals[i..][0..16].* = x * q4.fastSigmoidV16(vtwo * inner);
    }
    const k_s: f32 = 0.7978845608028654;
    const k_c: f32 = 0.044715;
    while (i < vals.len) : (i += 1) {
        const x = vals[i];
        const inner = k_s * (x + k_c * x * x * x);
        vals[i] = 0.5 * x * (1.0 + std.math.tanh(inner));
    }
}

/// Fused `gate[i] = geluTanh(gate[i]) * up[i]` in 16-wide AVX-512 with zero extra pass.
pub fn geluTanhMulInPlace(gate: []f32, up: []const f32) void {
    const k_sqrt_2_over_pi: V16 = @splat(0.7978845608028654);
    const k_coeff: V16 = @splat(0.044715);
    const vtwo: V16 = @splat(2.0);
    var i: usize = 0;
    while (i + 16 <= gate.len) : (i += 16) {
        const x: V16 = gate[i..][0..16].*;
        const u: V16 = up[i..][0..16].*;
        const inner = k_sqrt_2_over_pi * (x + k_coeff * x * x * x);
        gate[i..][0..16].* = x * q4.fastSigmoidV16(vtwo * inner) * u;
    }
    const k_s: f32 = 0.7978845608028654;
    const k_c: f32 = 0.044715;
    while (i < gate.len) : (i += 1) {
        const x = gate[i];
        const inner = k_s * (x + k_c * x * x * x);
        gate[i] = 0.5 * x * (1.0 + std.math.tanh(inner)) * up[i];
    }
}

/// RMSNorm matching `EmbeddingGemma2RMSNorm` (`weight_opt == null` -> `with_scale=False`).
pub fn rmsNormMaybeScale(out: []f32, x: []const f32, weight_opt: ?[]const f32, eps: f32) void {
    const n = x.len;
    var ss_v: V8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const vx: V8 = x[i..][0..8].*;
        ss_v = @mulAdd(V8, vx, vx, ss_v);
    }
    var ss: f32 = @reduce(.Add, ss_v);
    while (i < n) : (i += 1) ss += x[i] * x[i];
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(n)) + eps);
    const vinv: V8 = @splat(inv);
    i = 0;
    if (weight_opt) |w| {
        while (i + 8 <= n) : (i += 8) {
            const vx: V8 = x[i..][0..8].*;
            const vw: V8 = w[i..][0..8].*;
            out[i..][0..8].* = vx * vinv * vw;
        }
        while (i < n) : (i += 1) out[i] = x[i] * inv * w[i];
    } else {
        while (i + 8 <= n) : (i += 8) {
            const vx: V8 = x[i..][0..8].*;
            out[i..][0..8].* = vx * vinv;
        }
        while (i < n) : (i += 1) out[i] = x[i] * inv;
    }
}

/// Decode row `row_idx` of a `Planar Q8_BF16` matrix into `out_f32[0..K]`.
fn decodePlanarQ8Row(planar: []const u8, total_rows: usize, row_idx: usize, K: usize, out_f32: []f32) void {
    const nb = K / 32;
    const sc_base: [*]align(1) const u16 = @ptrCast(planar.ptr + total_rows * K);
    const w_row = planar.ptr + row_idx * K;
    const sc_row = sc_base + row_idx * nb;
    for (0..nb) |b| {
        const sc = iron.bf16ToF32(sc_row[b]);
        const vsc: V16 = @splat(sc);
        const base = b * 32;
        inline for (0..2) |half| {
            const u16v: @Vector(16, u8) = (w_row + base + half * 16)[0..16].*;
            const i8v: @Vector(16, i8) = @bitCast(u16v ^ @as(@Vector(16, u8), @splat(0x80)));
            const f16v: V16 = @floatFromInt(@as(@Vector(16, i32), i8v));
            out_f32[base + half * 16 ..][0..16].* = f16v * vsc;
        }
    }
}

fn runRowTilesForTokens(
    comptime B: usize,
    comptime K: usize,
    w: []const u8,
    M: usize,
    r: usize,
    t: usize,
    qxs: [B]q4.QuantXQ8Ref,
    out: []f32,
) void {
    const res = q4.dotQ8Planar4xB(B, K, w, M, r, qxs);
    inline for (0..B) |ti| {
        inline for (0..4) |ri| {
            out[(t + ti) * M + r + ri] = res[ri][ti];
        }
    }
}

pub const ProjSpec = struct {
    w: []const u8,
    M: usize,
    out: []f32,
};

fn runMultiMatmulBlock(
    comptime N: usize,
    comptime K: usize,
    specs: [N]ProjSpec,
    n4_offsets: [N + 1]usize,
    bi: usize,
    refs: []const q4.QuantXQ8Ref,
    T: usize,
) void {
    var spec_idx: usize = 0;
    inline for (0..N) |si| {
        if (bi >= n4_offsets[si] and bi < n4_offsets[si + 1]) spec_idx = si;
    }
    const sp = specs[spec_idx];
    const r = (bi - n4_offsets[spec_idx]) * 4;
    var t: usize = 0;
    while (t + 4 <= T) : (t += 4) {
        runRowTilesForTokens(4, K, sp.w, sp.M, r, t, .{ refs[t], refs[t + 1], refs[t + 2], refs[t + 3] }, sp.out);
    }
    switch (T - t) {
        0 => {},
        1 => runRowTilesForTokens(1, K, sp.w, sp.M, r, t, .{refs[t]}, sp.out),
        2 => runRowTilesForTokens(2, K, sp.w, sp.M, r, t, .{ refs[t], refs[t + 1] }, sp.out),
        3 => runRowTilesForTokens(3, K, sp.w, sp.M, r, t, .{ refs[t], refs[t + 1], refs[t + 2] }, sp.out),
        else => unreachable,
    }
}

/// Fuses 1..N projections sharing the same quantized activation `refs` (e.g., Q+K+V or gate+up)
/// into ONE `parallelForStep` barrier while keeping each 4-row weight block L1/L2-resident across all `T` tokens.
pub fn matmulPlanarQ8MultiRefs(
    comptime N: usize,
    comptime K: usize,
    pool: *q4.ThreadPool,
    specs: [N]ProjSpec,
    refs: []const q4.QuantXQ8Ref,
    T: usize,
) void {
    var n4_offsets: [N + 1]usize = undefined;
    n4_offsets[0] = 0;
    inline for (0..N) |si| {
        std.debug.assert(specs[si].M % 4 == 0);
        n4_offsets[si + 1] = n4_offsets[si] + specs[si].M / 4;
    }
    const total_n4 = n4_offsets[N];
    const Ctx = struct {
        specs: [N]ProjSpec,
        n4_offsets: [N + 1]usize,
        T: usize,
        refs: []const q4.QuantXQ8Ref,

        fn run(bi0: usize, bi1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (bi0..bi1) |bi| {
                runMultiMatmulBlock(N, K, c.specs, c.n4_offsets, bi, c.refs, c.T);
            }
        }
    };
    const ctx = Ctx{ .specs = specs, .n4_offsets = n4_offsets, .T = T, .refs = refs };
    if (total_n4 >= 16 and (total_n4 * T >= 512 or total_n4 >= 64)) {
        pool.parallelForStep(total_n4, 4, Ctx.run, @ptrCast(&ctx));
    } else {
        Ctx.run(0, total_n4, @ptrCast(&ctx));
    }
}

/// Batched matrix multiply `[T, K] @ W[M, K]^T -> [T, M]` using `dotQ8Planar4xB`.
pub fn matmulPlanarQ8BatchRefs(
    pool: *q4.ThreadPool,
    w_q8p: []const u8,
    M: usize,
    comptime K: usize,
    refs: []const q4.QuantXQ8Ref,
    T: usize,
    out: []f32, // [T * M]
) void {
    matmulPlanarQ8MultiRefs(1, K, pool, .{.{ .w = w_q8p, .M = M, .out = out }}, refs, T);
}

pub fn quantizeBatchTokens(
    comptime K: usize,
    x_in: []const f32,
    T: usize,
    q_buf: []i8,
    dx_buf: []f32,
    b128_buf: []f32,
    refs: []q4.QuantXQ8Ref,
) void {
    const nb = K / 32;
    for (0..T) |t| {
        refs[t] = q4.quantizeXQ8(
            x_in[t * K .. (t + 1) * K],
            q_buf[t * K .. (t + 1) * K],
            dx_buf[t * nb .. (t + 1) * nb],
            b128_buf[t * nb .. (t + 1) * nb],
        );
    }
}

fn matmulDispatchKScratch(
    pool: *q4.ThreadPool,
    w_q8p: []const u8,
    M: usize,
    K: usize,
    x_in: []const f32,
    T: usize,
    out: []f32,
    q_buf: []i8,
    dx_buf: []f32,
    b128_buf: []f32,
    refs: []q4.QuantXQ8Ref,
) !void {
    switch (K) {
        512 => {
            quantizeBatchTokens(512, x_in, T, q_buf, dx_buf, b128_buf, refs);
            matmulPlanarQ8BatchRefs(pool, w_q8p, M, 512, refs, T, out);
        },
        1024 => {
            quantizeBatchTokens(1024, x_in, T, q_buf, dx_buf, b128_buf, refs);
            matmulPlanarQ8BatchRefs(pool, w_q8p, M, 1024, refs, T, out);
        },
        2048 => {
            quantizeBatchTokens(2048, x_in, T, q_buf, dx_buf, b128_buf, refs);
            matmulPlanarQ8BatchRefs(pool, w_q8p, M, 2048, refs, T, out);
        },
        else => return error.UnsupportedKDim,
    }
}

pub fn applySplitHalfRope(vec: []f32, cos_row: []const f32, sin_row: []const f32) void {
    const half = vec.len / 2;
    var i: usize = 0;
    while (i + 8 <= half) : (i += 8) {
        const x0: V8 = vec[i..][0..8].*;
        const x1: V8 = vec[half + i ..][0..8].*;
        const c0: V8 = cos_row[i..][0..8].*;
        const c1: V8 = cos_row[half + i ..][0..8].*;
        const s0: V8 = sin_row[i..][0..8].*;
        const s1: V8 = sin_row[half + i ..][0..8].*;
        vec[i..][0..8].* = x0 * c0 + (-x1) * s0;
        vec[half + i ..][0..8].* = x1 * c1 + x0 * s1;
    }
    while (i < half) : (i += 1) {
        const x0 = vec[i];
        const x1 = vec[half + i];
        vec[i] = x0 * cos_row[i] - x1 * sin_row[i];
        vec[half + i] = x1 * cos_row[half + i] + x0 * sin_row[half + i];
    }
}

pub inline fn bidirectionalMaskAllows(q_idx: usize, k_idx: usize, is_full: bool, sliding_window: usize) bool {
    if (is_full) return true;
    const diff = if (q_idx >= k_idx) q_idx - k_idx else k_idx - q_idx;
    return diff <= sliding_window;
}

/// Truncate to `dim` (`1..EMBED_DIM`, Matryoshka) and L2-normalize in place.
pub fn truncateAndNormalize(full_emb: []const f32, dim: usize, out: []f32) void {
    const d = @min(dim, full_emb.len);
    var sq: f64 = 0.0;
    for (0..d) |i| {
        const v: f64 = full_emb[i];
        sq += v * v;
    }
    const inv: f32 = if (sq > 0.0) @floatCast(1.0 / @sqrt(sq)) else 0.0;
    for (0..d) |i| out[i] = full_emb[i] * inv;
}

pub const EmbedResult = struct {
    embedding: []f32,
    prompt_tokens: usize,
    elapsed_ms: f64,
};

pub const EmbedWorkspace = struct {
    cap_t: usize = 0,
    h: []f32 = &.{},
    ple_all: []f32 = &.{},
    cos_slide: []f32 = &.{},
    sin_slide: []f32 = &.{},
    cos_full: []f32 = &.{},
    sin_full: []f32 = &.{},
    hn: []f32 = &.{},
    q_buf: []f32 = &.{},
    k_buf: []f32 = &.{},
    v_buf: []f32 = &.{},
    attn_out: []f32 = &.{},
    proj_tmp: []f32 = &.{},
    gate_buf: []f32 = &.{},
    up_buf: []f32 = &.{},
    ple_tmp: []f32 = &.{},
    q2048_buf: []i8 = &.{},
    dx2048_buf: []f32 = &.{},
    b2048_buf: []f32 = &.{},
    refs: []q4.QuantXQ8Ref = &.{},

    pub fn deinit(self: *EmbedWorkspace, a: std.mem.Allocator) void {
        if (self.cap_t == 0) return;
        a.free(self.h);
        a.free(self.ple_all);
        a.free(self.cos_slide);
        a.free(self.sin_slide);
        a.free(self.cos_full);
        a.free(self.sin_full);
        a.free(self.hn);
        a.free(self.q_buf);
        a.free(self.k_buf);
        a.free(self.v_buf);
        a.free(self.attn_out);
        a.free(self.proj_tmp);
        a.free(self.gate_buf);
        a.free(self.up_buf);
        a.free(self.ple_tmp);
        a.free(self.q2048_buf);
        a.free(self.dx2048_buf);
        a.free(self.b2048_buf);
        a.free(self.refs);
        self.* = .{};
    }

    pub fn ensure(self: *EmbedWorkspace, a: std.mem.Allocator, T: usize) !void {
        if (T <= self.cap_t) return;
        self.deinit(a);
        const cap = @max(T, 128);
        self.h = try a.alloc(f32, cap * HIDDEN);
        errdefer self.deinit(a);
        self.ple_all = try a.alloc(f32, cap * N_LAYERS * HIDDEN);
        self.cos_slide = try a.alloc(f32, cap * 256);
        self.sin_slide = try a.alloc(f32, cap * 256);
        self.cos_full = try a.alloc(f32, cap * 512);
        self.sin_full = try a.alloc(f32, cap * 512);
        self.hn = try a.alloc(f32, cap * HIDDEN);
        self.q_buf = try a.alloc(f32, cap * 2048);
        self.k_buf = try a.alloc(f32, cap * 512);
        self.v_buf = try a.alloc(f32, cap * 512);
        self.attn_out = try a.alloc(f32, cap * 2048);
        self.proj_tmp = try a.alloc(f32, cap * HIDDEN);
        self.gate_buf = try a.alloc(f32, cap * FF_DIM);
        self.up_buf = try a.alloc(f32, cap * FF_DIM);
        self.ple_tmp = try a.alloc(f32, cap * HIDDEN);
        self.q2048_buf = try a.alloc(i8, cap * 2048);
        self.dx2048_buf = try a.alloc(f32, cap * (2048 / 32));
        self.b2048_buf = try a.alloc(f32, cap * (2048 / 32));
        self.refs = try a.alloc(q4.QuantXQ8Ref, cap);
        self.cap_t = cap;
    }
};

pub const MultimodalPart = union(enum) {
    text: []const u8,
    image_bytes: []const u8,
    audio_wav_bytes: []const u8,
    video_frames_bytes: []const []const u8,
};

pub const EmbeddingGemma2Engine = struct {
    a: std.mem.Allocator,
    freq: i64,
    xf: xfmt.XdnaFile,
    tok: tok_mod.Tokenizer,
    pool: q4.ThreadPool,
    ws: EmbedWorkspace = .{},
    vocab_size: usize,
    sliding_window: usize,
    rms_eps: f32,

    embed_w: []const u8,
    ple_proj_w: []const u8,
    ple_norm_w: []const f32,
    final_norm_w: []const f32,
    emb_proj_w: []const f32,
    layers: [N_LAYERS]LayerWeights,
    vision: ?vis_mod.VisionWeights = null,
    audio: ?aud_mod.AudioWeights = null,
    boi_id: u32 = BOI_ID,
    image_id: u32 = IMAGE_ID,
    eoi_id: u32 = EOI_ID,
    boa_id: u32 = BOA_ID,
    audio_id: u32 = AUDIO_ID,
    eoa_id: u32 = EOA_ID,
    video_id: u32 = VIDEO_ID,

    pub fn init(a: std.mem.Allocator, freq: i64, xdna_path: [*:0]const u8) !*EmbeddingGemma2Engine {
        var xf = try xfmt.XdnaFile.openMmap(a, xdna_path);
        errdefer xf.close();

        if (xf.getStr("arch")) |arch| {
            if (!std.mem.eql(u8, arch, "embedding_gemma2")) return error.UnexpectedModelArch;
        }
        const vocab_size: usize = @intCast(xf.getU32("vocab_size") orelse VOCAB_SIZE);
        const sliding_window: usize = @intCast(xf.getU32("sliding_window") orelse SLIDING_WINDOW);
        const rms_eps: f32 = xf.getF32("rms_norm_eps") orelse RMS_EPS;
        const bos_id: u32 = xf.getU32("bos_id") orelse BOS_ID;
        const eos_id: u32 = xf.getU32("eos_id") orelse EOS_ID;

        const tv_v = try requireTensor(&xf, "tok_vocab");
        const tv_m = try requireTensor(&xf, "tok_merges");
        var tok = try tok_mod.Tokenizer.loadFromBlobsGemmaSpm(a, bos_id, eos_id, tv_v.data, tv_m.data);
        errdefer tok.deinit();

        const embed_tv = try requireTensor(&xf, "embed");
        const ple_proj_tv = try requireTensor(&xf, "ple_proj");
        const ple_norm_w = try requireF32Slice(&xf, "ple_norm", HIDDEN);
        const final_norm_w = try requireF32Slice(&xf, "norm", HIDDEN);
        const emb_proj_w = try requireF32Slice(&xf, "emb_proj", EMBED_DIM * HIDDEN);

        var layers: [N_LAYERS]LayerWeights = undefined;
        for (0..N_LAYERS) |li| {
            const hd = layerHeadDim(li);
            var nb: [32]u8 = undefined;
            layers[li] = .{
                .q = (try requireTensor(&xf, try std.fmt.bufPrint(&nb, "l{d}.q", .{li}))).data,
                .k = (try requireTensor(&xf, try std.fmt.bufPrint(&nb, "l{d}.k", .{li}))).data,
                .v = (try requireTensor(&xf, try std.fmt.bufPrint(&nb, "l{d}.v", .{li}))).data,
                .o = (try requireTensor(&xf, try std.fmt.bufPrint(&nb, "l{d}.o", .{li}))).data,
                .gate = (try requireTensor(&xf, try std.fmt.bufPrint(&nb, "l{d}.gate", .{li}))).data,
                .up = (try requireTensor(&xf, try std.fmt.bufPrint(&nb, "l{d}.up", .{li}))).data,
                .down = (try requireTensor(&xf, try std.fmt.bufPrint(&nb, "l{d}.down", .{li}))).data,
                .ple_gate = (try requireTensor(&xf, try std.fmt.bufPrint(&nb, "l{d}.ple_gate", .{li}))).data,
                .ple_proj = (try requireTensor(&xf, try std.fmt.bufPrint(&nb, "l{d}.ple_proj", .{li}))).data,
                .in_norm = try requireF32Slice(&xf, try std.fmt.bufPrint(&nb, "l{d}.in_norm", .{li}), HIDDEN),
                .q_norm = try requireF32Slice(&xf, try std.fmt.bufPrint(&nb, "l{d}.q_norm", .{li}), hd),
                .k_norm = try requireF32Slice(&xf, try std.fmt.bufPrint(&nb, "l{d}.k_norm", .{li}), hd),
                .post_attn_norm = try requireF32Slice(&xf, try std.fmt.bufPrint(&nb, "l{d}.post_attn_norm", .{li}), HIDDEN),
                .pre_ff_norm = try requireF32Slice(&xf, try std.fmt.bufPrint(&nb, "l{d}.pre_ff_norm", .{li}), HIDDEN),
                .post_ff_norm = try requireF32Slice(&xf, try std.fmt.bufPrint(&nb, "l{d}.post_ff_norm", .{li}), HIDDEN),
                .ple_norm = try requireF32Slice(&xf, try std.fmt.bufPrint(&nb, "l{d}.ple_norm", .{li}), HIDDEN),
                .scalar = (try requireF32Slice(&xf, try std.fmt.bufPrint(&nb, "l{d}.scalar", .{li}), 1))[0],
            };
        }

        const vision = try vis_mod.VisionWeights.tryLoad(&xf);
        const audio = try aud_mod.AudioWeights.tryLoad(&xf);

        const self = try a.create(EmbeddingGemma2Engine);
        self.* = .{
            .a = a,
            .freq = freq,
            .xf = xf,
            .tok = tok,
            .pool = undefined,
            .vocab_size = vocab_size,
            .sliding_window = sliding_window,
            .rms_eps = rms_eps,
            .embed_w = embed_tv.data,
            .ple_proj_w = ple_proj_tv.data,
            .ple_norm_w = ple_norm_w,
            .final_norm_w = final_norm_w,
            .emb_proj_w = emb_proj_w,
            .layers = layers,
            .vision = vision,
            .audio = audio,
            .boi_id = xf.getU32("boi_id") orelse BOI_ID,
            .image_id = xf.getU32("image_id") orelse IMAGE_ID,
            .eoi_id = xf.getU32("eoi_id") orelse EOI_ID,
            .boa_id = xf.getU32("boa_id") orelse BOA_ID,
            .audio_id = xf.getU32("audio_id") orelse AUDIO_ID,
            .eoa_id = xf.getU32("eoa_id") orelse EOA_ID,
            .video_id = xf.getU32("video_id") orelse VIDEO_ID,
        };
        self.pool.init(defaultThreads());
        return self;
    }

    pub fn deinit(self: *EmbeddingGemma2Engine) void {
        self.ws.deinit(self.a);
        self.pool.deinit();
        self.tok.deinit();
        self.xf.close();
        self.a.destroy(self);
    }

    pub fn hasVision(self: *const EmbeddingGemma2Engine) bool {
        return self.vision != null;
    }

    pub fn hasAudio(self: *const EmbeddingGemma2Engine) bool {
        return self.audio != null;
    }

    pub fn setIdle(self: *EmbeddingGemma2Engine, idle: bool) void {
        self.pool.setIdle(idle);
    }

    pub fn embedText(self: *EmbeddingGemma2Engine, text: []const u8, prompt_name_opt: ?[]const u8, out_dim: usize) !EmbedResult {
        const t0 = nowUs(self.freq);
        var full_text = text;
        var joined_buf: ?[]u8 = null;
        defer if (joined_buf) |jb| self.a.free(jb);

        if (prompt_name_opt) |pname| {
            if (promptPrefix(pname)) |pfx| {
                joined_buf = try std.fmt.allocPrint(self.a, "{s}{s}", .{ pfx, text });
                full_text = joined_buf.?;
            }
        }
        const ids = try self.tok.encodeGemmaSpm(full_text, true);
        defer self.a.free(ids);

        var emb = try self.embedTokensRaw(ids, out_dim);
        emb.elapsed_ms = (nowUs(self.freq) - t0) / 1000.0;
        return emb;
    }

    /// Encode arbitrary sequence of text, image (PNG/JPEG/BMP/PPM), audio (WAV), and video frames.
    pub fn embedMultimodal(
        self: *EmbeddingGemma2Engine,
        parts: []const MultimodalPart,
        prompt_name_opt: ?[]const u8,
        out_dim: usize,
    ) !EmbedResult {
        const t0 = nowUs(self.freq);
        if (parts.len == 0) return error.EmptyInput;

        var toks: std.ArrayList(u32) = .empty;
        defer toks.deinit(self.a);
        try toks.append(self.a, self.tok.bos_id);

        // Optional prompt prefix applied to text (or leading if first non-empty part)
        var prefix_used = false;
        const pfx_opt = if (prompt_name_opt) |pn| promptPrefix(pn) else null;

        const SoftSpan = struct {
            offset: usize, // token index in toks
            count: usize,
            data: []f32, // [count * HIDDEN]
        };
        var spans: std.ArrayList(SoftSpan) = .empty;
        defer {
            for (spans.items) |sp| self.a.free(sp.data);
            spans.deinit(self.a);
        }

        for (parts) |part| {
            switch (part) {
                .text => |txt| {
                    var full_txt = txt;
                    var joined: ?[]u8 = null;
                    defer if (joined) |jb| self.a.free(jb);
                    if (!prefix_used) {
                        if (pfx_opt) |pfx| {
                            joined = try std.fmt.allocPrint(self.a, "{s}{s}", .{ pfx, txt });
                            full_txt = joined.?;
                            prefix_used = true;
                        }
                    }
                    if (full_txt.len > 0) {
                        const sub_ids = try self.tok.encodeGemmaSpm(full_txt, false);
                        defer self.a.free(sub_ids);
                        try toks.appendSlice(self.a, sub_ids);
                    }
                },
                .image_bytes => |img_bytes| {
                    const vw = &(self.vision orelse return error.VisionNotInXdna);
                    if (!prefix_used and pfx_opt != null) {
                        const p_ids = try self.tok.encodeGemmaSpm(pfx_opt.?, false);
                        defer self.a.free(p_ids);
                        try toks.appendSlice(self.a, p_ids);
                        prefix_used = true;
                    }
                    var rgb = try media.decodeImageBytes(self.a, img_bytes);
                    defer rgb.deinit(self.a);
                    var pre = try media.preprocessImageGemma4(self.a, rgb, 280);
                    defer pre.deinit(self.a);
                    const soft = try vis_mod.encodePatches(self.a, &self.pool, vw, &pre);
                    errdefer self.a.free(soft);

                    try toks.append(self.a, self.boi_id);
                    const start_off = toks.items.len;
                    for (0..pre.num_soft_tokens) |_| try toks.append(self.a, self.image_id);
                    try toks.append(self.a, self.eoi_id);
                    try spans.append(self.a, .{ .offset = start_off, .count = pre.num_soft_tokens, .data = soft });
                },
                .video_frames_bytes => |frames| {
                    const vw = &(self.vision orelse return error.VisionNotInXdna);
                    if (frames.len == 0) return error.EmptyInput;
                    if (!prefix_used and pfx_opt != null) {
                        const p_ids = try self.tok.encodeGemmaSpm(pfx_opt.?, false);
                        defer self.a.free(p_ids);
                        try toks.appendSlice(self.a, p_ids);
                        prefix_used = true;
                    }
                    const n_frames = @min(frames.len, 32);
                    for (frames[0..n_frames]) |fbytes| {
                        var rgb = try media.decodeImageBytes(self.a, fbytes);
                        defer rgb.deinit(self.a);
                        var pre = try media.preprocessImageGemma4(self.a, rgb, 140);
                        defer pre.deinit(self.a);
                        const soft = try vis_mod.encodePatches(self.a, &self.pool, vw, &pre);
                        errdefer self.a.free(soft);

                        try toks.append(self.a, self.boi_id);
                        const start_off = toks.items.len;
                        for (0..pre.num_soft_tokens) |_| try toks.append(self.a, self.video_id);
                        try toks.append(self.a, self.eoi_id);
                        try spans.append(self.a, .{ .offset = start_off, .count = pre.num_soft_tokens, .data = soft });
                    }
                },
                .audio_wav_bytes => |wav_bytes| {
                    const aw = &(self.audio orelse return error.AudioNotInXdna);
                    if (!prefix_used and pfx_opt != null) {
                        const p_ids = try self.tok.encodeGemmaSpm(pfx_opt.?, false);
                        defer self.a.free(p_ids);
                        try toks.appendSlice(self.a, p_ids);
                        prefix_used = true;
                    }
                    const pcm = try media.decodeWavBytes(self.a, wav_bytes);
                    defer self.a.free(pcm);
                    var ext = try media.extractAudioMelGemma4(self.a, pcm, 280);
                    defer ext.deinit(self.a);
                    const soft = try aud_mod.encodeMel(self.a, &self.pool, aw, &ext);
                    errdefer self.a.free(soft);

                    try toks.append(self.a, self.boa_id);
                    const start_off = toks.items.len;
                    for (0..ext.num_audio_tokens) |_| try toks.append(self.a, self.audio_id);
                    try toks.append(self.a, self.eoa_id);
                    try spans.append(self.a, .{ .offset = start_off, .count = ext.num_audio_tokens, .data = soft });
                },
            }
        }
        try toks.append(self.a, self.tok.eos_id);

        const T = toks.items.len;
        const embed_scale = iron.bf16ToF32(iron.f32ToBf16(@sqrt(@as(f32, @floatFromInt(HIDDEN)))));
        try self.ws.ensure(self.a, T);
        const h = self.ws.h[0 .. T * HIDDEN];
        for (toks.items, 0..) |tid, t| {
            const safe_id = if (tid < self.vocab_size) tid else 0;
            const row = h[t * HIDDEN .. (t + 1) * HIDDEN];
            decodePlanarQ8Row(self.embed_w, self.vocab_size, safe_id, HIDDEN, row);
            for (row) |*v| v.* *= embed_scale;
        }
        for (spans.items) |sp| {
            @memcpy(h[sp.offset * HIDDEN .. (sp.offset + sp.count) * HIDDEN], sp.data);
        }

        var emb = try self.embedWorkspaceInitialized(T, out_dim);
        emb.elapsed_ms = (nowUs(self.freq) - t0) / 1000.0;
        return emb;
    }

    pub fn embedTokensRaw(self: *EmbeddingGemma2Engine, token_ids: []const u32, out_dim: usize) !EmbedResult {
        const t0 = nowUs(self.freq);
        const T = token_ids.len;
        if (T == 0) return error.EmptyInput;

        try self.ws.ensure(self.a, T);
        const h = self.ws.h[0 .. T * HIDDEN];
        // Match HuggingFace BF16 buffer embed_scale (`torch.tensor(sqrt(512), dtype=bfloat16)` = 22.625)
        const embed_scale = iron.bf16ToF32(iron.f32ToBf16(@sqrt(@as(f32, @floatFromInt(HIDDEN)))));

        for (token_ids, 0..) |tid, t| {
            const safe_id = if (tid < self.vocab_size) tid else 0;
            const row = h[t * HIDDEN .. (t + 1) * HIDDEN];
            decodePlanarQ8Row(self.embed_w, self.vocab_size, safe_id, HIDDEN, row);
            for (row) |*v| v.* *= embed_scale;
        }

        var res = try self.embedWorkspaceInitialized(T, out_dim);
        res.elapsed_ms = (nowUs(self.freq) - t0) / 1000.0;
        return res;
    }

    fn embedWorkspaceInitialized(self: *EmbeddingGemma2Engine, T: usize, out_dim: usize) !EmbedResult {
        const t0 = nowUs(self.freq);
        const dim = @max(@as(usize, 1), @min(out_dim, EMBED_DIM));

        const h = self.ws.h[0 .. T * HIDDEN];
        const ple_all = self.ws.ple_all[0 .. T * N_LAYERS * HIDDEN];
        const cos_slide = self.ws.cos_slide[0 .. T * 256];
        const sin_slide = self.ws.sin_slide[0 .. T * 256];
        const cos_full = self.ws.cos_full[0 .. T * 512];
        const sin_full = self.ws.sin_full[0 .. T * 512];
        const hn = self.ws.hn[0 .. T * HIDDEN];
        const q_buf = self.ws.q_buf;
        const k_buf = self.ws.k_buf;
        const v_buf = self.ws.v_buf;
        const attn_out = self.ws.attn_out;
        const proj_tmp = self.ws.proj_tmp[0 .. T * HIDDEN];
        const gate_buf = self.ws.gate_buf[0 .. T * FF_DIM];
        const up_buf = self.ws.up_buf[0 .. T * FF_DIM];
        const ple_tmp = self.ws.ple_tmp[0 .. T * HIDDEN];
        const q2048_buf = self.ws.q2048_buf;
        const dx2048_buf = self.ws.dx2048_buf;
        const b2048_buf = self.ws.b2048_buf;
        const refs = self.ws.refs[0..T];

        // Compute projection-only PLE inputs: [T, N_LAYERS * HIDDEN]
        quantizeBatchTokens(HIDDEN, h, T, q2048_buf, dx2048_buf, b2048_buf, refs);
        matmulPlanarQ8BatchRefs(&self.pool, self.ple_proj_w, N_LAYERS * HIDDEN, HIDDEN, refs, T, ple_all);
        const ple_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HIDDEN)));
        for (0..T * N_LAYERS) |blk| {
            const s = ple_all[blk * HIDDEN .. (blk + 1) * HIDDEN];
            for (s) |*v| v.* *= ple_scale;
            rmsNormMaybeScale(s, s, self.ple_norm_w, self.rms_eps);
        }

        // Precompute RoPE cos/sin tables for sliding (dim=256, theta=10k) and full (dim=512, theta=1M)
        fillRopeTable(cos_slide, sin_slide, T, 256, 10_000.0);
        fillRopeTable(cos_full, sin_full, T, 512, 1_000_000.0);

        for (0..N_LAYERS) |li| {
            const lw = &self.layers[li];
            const is_full = isFullLayer(li);
            const hd = layerHeadDim(li);
            const n_kv = layerNumKv(li);
            const q_dim = N_HEADS * hd;
            const kv_dim = n_kv * hd;
            const n_rep = N_HEADS / n_kv;
            const cos_tab = if (is_full) cos_full else cos_slide;
            const sin_tab = if (is_full) sin_full else sin_slide;

            // 1. Bidirectional Attention (1 barrier for fused Q+K+V)
            for (0..T) |t| {
                rmsNormMaybeScale(hn[t * HIDDEN .. (t + 1) * HIDDEN], h[t * HIDDEN .. (t + 1) * HIDDEN], lw.in_norm, self.rms_eps);
            }
            quantizeBatchTokens(HIDDEN, hn, T, q2048_buf, dx2048_buf, b2048_buf, refs);
            matmulPlanarQ8MultiRefs(3, HIDDEN, &self.pool, .{
                .{ .w = lw.q, .M = q_dim, .out = q_buf[0 .. T * q_dim] },
                .{ .w = lw.k, .M = kv_dim, .out = k_buf[0 .. T * kv_dim] },
                .{ .w = lw.v, .M = kv_dim, .out = v_buf[0 .. T * kv_dim] },
            }, refs, T);

            for (0..T) |t| {
                const crow = cos_tab[t * hd .. (t + 1) * hd];
                const srow = sin_tab[t * hd .. (t + 1) * hd];
                for (0..N_HEADS) |hq| {
                    const qv = q_buf[t * q_dim + hq * hd ..][0..hd];
                    rmsNormMaybeScale(qv, qv, lw.q_norm, self.rms_eps);
                    applySplitHalfRope(qv, crow, srow);
                }
                for (0..n_kv) |hk| {
                    const kv = k_buf[t * kv_dim + hk * hd ..][0..hd];
                    rmsNormMaybeScale(kv, kv, lw.k_norm, self.rms_eps);
                    applySplitHalfRope(kv, crow, srow);
                    const vv = v_buf[t * kv_dim + hk * hd ..][0..hd];
                    rmsNormMaybeScale(vv, vv, null, self.rms_eps);
                }
            }

            // Attention scores & weighted V sum parallelized across query tokens x heads
            const AttnCtx = struct {
                q_buf: []const f32,
                k_buf: []const f32,
                v_buf: []const f32,
                attn_out: []f32,
                T: usize,
                hd: usize,
                q_dim: usize,
                kv_dim: usize,
                n_rep: usize,
                is_full: bool,
                sw: usize,

                fn run(job0: usize, job1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    var scores_stack: [2048]f32 = undefined;
                    const use_heap = c.T > scores_stack.len;
                    const scores: []f32 = if (use_heap)
                        std.heap.c_allocator.alloc(f32, c.T) catch return
                    else
                        scores_stack[0..c.T];
                    defer if (use_heap) std.heap.c_allocator.free(scores);

                    for (job0..job1) |job| {
                        const qt = job / N_HEADS;
                        const hq = job % N_HEADS;
                        const hk = hq / c.n_rep;
                        const qv = c.q_buf[qt * c.q_dim + hq * c.hd ..][0..c.hd];

                        var max_s: f32 = -std.math.inf(f32);
                        for (0..c.T) |kt| {
                            if (!bidirectionalMaskAllows(qt, kt, c.is_full, c.sw)) {
                                scores[kt] = -std.math.inf(f32);
                                continue;
                            }
                            const kv = c.k_buf[kt * c.kv_dim + hk * c.hd ..][0..c.hd];
                            const sc = q4.dotF32(qv, kv); // scaling = 1.0!
                            scores[kt] = sc;
                            if (sc > max_s) max_s = sc;
                        }
                        var sum_e: f32 = 0.0;
                        for (0..c.T) |kt| {
                            if (!bidirectionalMaskAllows(qt, kt, c.is_full, c.sw)) {
                                scores[kt] = 0.0;
                                continue;
                            }
                            const e = @exp(scores[kt] - max_s);
                            scores[kt] = e;
                            sum_e += e;
                        }
                        const inv_e: f32 = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
                        const out_slice = c.attn_out[qt * c.q_dim + hq * c.hd ..][0..c.hd];
                        @memset(out_slice, 0.0);
                        for (0..c.T) |kt| {
                            const p = scores[kt] * inv_e;
                            if (p == 0.0) continue;
                            const vp: V16 = @splat(p);
                            const vv = c.v_buf[kt * c.kv_dim + hk * c.hd ..][0..c.hd];
                            var d: usize = 0;
                            while (d + 16 <= c.hd) : (d += 16) {
                                const cur: V16 = out_slice[d..][0..16].*;
                                const v16: V16 = vv[d..][0..16].*;
                                out_slice[d..][0..16].* = @mulAdd(V16, vp, v16, cur);
                            }
                        }
                    }
                }
            };
            const actx = AttnCtx{
                .q_buf = q_buf[0 .. T * q_dim],
                .k_buf = k_buf[0 .. T * kv_dim],
                .v_buf = v_buf[0 .. T * kv_dim],
                .attn_out = attn_out[0 .. T * q_dim],
                .T = T,
                .hd = hd,
                .q_dim = q_dim,
                .kv_dim = kv_dim,
                .n_rep = n_rep,
                .is_full = is_full,
                .sw = self.sliding_window,
            };
            if (T * N_HEADS >= 16) {
                self.pool.parallelForStep(T * N_HEADS, 4, AttnCtx.run, @ptrCast(&actx));
            } else {
                AttnCtx.run(0, T * N_HEADS, @ptrCast(&actx));
            }

            try matmulDispatchKScratch(&self.pool, lw.o, HIDDEN, q_dim, attn_out[0 .. T * q_dim], T, proj_tmp, q2048_buf, dx2048_buf, b2048_buf, refs);
            for (0..T) |t| {
                const pt = proj_tmp[t * HIDDEN .. (t + 1) * HIDDEN];
                const hr = h[t * HIDDEN .. (t + 1) * HIDDEN];
                rmsNormMaybeScale(pt, pt, lw.post_attn_norm, self.rms_eps);
                for (hr, pt) |*dst, addv| dst.* += addv;
            }

            // 2. MLP (`gelu_pytorch_tanh`; 1 barrier for fused gate + up, SIMD fastSigmoidV16 GELU)
            for (0..T) |t| {
                rmsNormMaybeScale(hn[t * HIDDEN .. (t + 1) * HIDDEN], h[t * HIDDEN .. (t + 1) * HIDDEN], lw.pre_ff_norm, self.rms_eps);
            }
            quantizeBatchTokens(HIDDEN, hn, T, q2048_buf, dx2048_buf, b2048_buf, refs);
            matmulPlanarQ8MultiRefs(2, HIDDEN, &self.pool, .{
                .{ .w = lw.gate, .M = FF_DIM, .out = gate_buf },
                .{ .w = lw.up, .M = FF_DIM, .out = up_buf },
            }, refs, T);
            geluTanhMulInPlace(gate_buf, up_buf);
            quantizeBatchTokens(FF_DIM, gate_buf, T, q2048_buf, dx2048_buf, b2048_buf, refs);
            matmulPlanarQ8BatchRefs(&self.pool, lw.down, HIDDEN, FF_DIM, refs, T, proj_tmp);
            for (0..T) |t| {
                const pt = proj_tmp[t * HIDDEN .. (t + 1) * HIDDEN];
                const hr = h[t * HIDDEN .. (t + 1) * HIDDEN];
                rmsNormMaybeScale(pt, pt, lw.post_ff_norm, self.rms_eps);
                for (hr, pt) |*dst, addv| dst.* += addv;
            }

            // 3. PLE 3rd residual sub-block + layer_scalar
            quantizeBatchTokens(HIDDEN, h, T, q2048_buf, dx2048_buf, b2048_buf, refs);
            matmulPlanarQ8BatchRefs(&self.pool, lw.ple_gate, HIDDEN, HIDDEN, refs, T, ple_tmp);
            geluTanhSlice(ple_tmp);
            for (0..T) |t| {
                const pg = ple_tmp[t * HIDDEN .. (t + 1) * HIDDEN];
                const pli = ple_all[(t * N_LAYERS + li) * HIDDEN ..][0..HIDDEN];
                for (pg, pli) |*g, pv| g.* *= pv;
            }
            quantizeBatchTokens(HIDDEN, ple_tmp, T, q2048_buf, dx2048_buf, b2048_buf, refs);
            matmulPlanarQ8BatchRefs(&self.pool, lw.ple_proj, HIDDEN, HIDDEN, refs, T, proj_tmp);
            const lsc = lw.scalar;
            for (0..T) |t| {
                const pt = proj_tmp[t * HIDDEN .. (t + 1) * HIDDEN];
                const hr = h[t * HIDDEN .. (t + 1) * HIDDEN];
                rmsNormMaybeScale(pt, pt, lw.ple_norm, self.rms_eps);
                for (hr, pt) |*dst, addv| dst.* = (dst.* + addv) * lsc;
            }
        }

        // Final norm -> per-token embedding_projection -> mean pool -> MRL truncate -> L2 normalize
        var pooled_512: [HIDDEN]f32 = @splat(0.0);
        for (0..T) |t| {
            rmsNormMaybeScale(hn[0..HIDDEN], h[t * HIDDEN .. (t + 1) * HIDDEN], self.final_norm_w, self.rms_eps);
            for (0..HIDDEN) |d| pooled_512[d] += hn[d];
        }
        const inv_T: f32 = 1.0 / @as(f32, @floatFromInt(T));
        for (&pooled_512) |*v| v.* *= inv_T;

        var full_768: [EMBED_DIM]f32 = undefined;
        for (0..EMBED_DIM) |r| {
            full_768[r] = q4.dotF32(&pooled_512, self.emb_proj_w[r * HIDDEN .. (r + 1) * HIDDEN]);
        }

        const out_emb = try self.a.alloc(f32, dim);
        truncateAndNormalize(&full_768, dim, out_emb);
        return .{
            .embedding = out_emb,
            .prompt_tokens = T,
            .elapsed_ms = (nowUs(self.freq) - t0) / 1000.0,
        };
    }
};

fn fillRopeTable(cos_out: []f32, sin_out: []f32, seq_len: usize, dim: usize, theta: f32) void {
    const half = dim / 2;
    for (0..seq_len) |pos| {
        const p_f: f64 = @floatFromInt(pos);
        for (0..half) |i| {
            const exp_v: f64 = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(dim));
            const inv_freq: f64 = 1.0 / std.math.pow(f64, @as(f64, theta), exp_v);
            const ang = p_f * inv_freq;
            const c: f32 = @floatCast(@cos(ang));
            const s: f32 = @floatCast(@sin(ang));
            cos_out[pos * dim + i] = c;
            cos_out[pos * dim + half + i] = c;
            sin_out[pos * dim + i] = s;
            sin_out[pos * dim + half + i] = s;
        }
    }
}

fn cosineF32(a_vec: []const f32, b_vec: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a_vec, b_vec) |av, bv| {
        const af: f64 = av;
        const bf: f64 = bv;
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    const den = @sqrt(na) * @sqrt(nb);
    return if (den > 0.0) dot / den else 0.0;
}

// =============================================================================
// 3. CLI Helpers (`embed`, `eval-embed`, `bench-embed`)
// =============================================================================

pub fn runEmbedCliArgs(
    a: std.mem.Allocator,
    freq: i64,
    xdna_path: [*:0]const u8,
    cli_args: []const []const u8,
) !void {
    var prompt_name_opt: ?[]const u8 = null;
    var dim: usize = EMBED_DIM;
    var json_out = false;

    var parts: std.ArrayList(MultimodalPart) = .empty;
    defer parts.deinit(a);
    var owned_bufs: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_bufs.items) |b| a.free(b);
        owned_bufs.deinit(a);
    }
    var owned_frame_lists: std.ArrayList([][]const u8) = .empty;
    defer {
        for (owned_frame_lists.items) |fl| a.free(fl);
        owned_frame_lists.deinit(a);
    }

    var i: usize = 0;
    while (i < cli_args.len) : (i += 1) {
        const arg = cli_args[i];
        if (std.mem.eql(u8, arg, "--prompt-name") and i + 1 < cli_args.len) {
            i += 1;
            prompt_name_opt = cli_args[i];
        } else if (std.mem.eql(u8, arg, "--dim") and i + 1 < cli_args.len) {
            i += 1;
            dim = std.fmt.parseInt(usize, cli_args[i], 10) catch EMBED_DIM;
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_out = true;
        } else if (std.mem.eql(u8, arg, "--image") and i + 1 < cli_args.len) {
            i += 1;
            const b = try readFileAlloc(a, cli_args[i]);
            try owned_bufs.append(a, b);
            try parts.append(a, .{ .image_bytes = b });
        } else if (std.mem.eql(u8, arg, "--audio") and i + 1 < cli_args.len) {
            i += 1;
            const b = try readFileAlloc(a, cli_args[i]);
            try owned_bufs.append(a, b);
            try parts.append(a, .{ .audio_wav_bytes = b });
        } else if (std.mem.eql(u8, arg, "--video") and i + 1 < cli_args.len) {
            i += 1;
            var flist: std.ArrayList([]const u8) = .empty;
            defer flist.deinit(a);
            var it = std.mem.splitScalar(u8, cli_args[i], ',');
            while (it.next()) |fp| {
                if (fp.len == 0) continue;
                const b = try readFileAlloc(a, fp);
                try owned_bufs.append(a, b);
                try flist.append(a, b);
            }
            const fl_owned = try flist.toOwnedSlice(a);
            try owned_frame_lists.append(a, fl_owned);
            try parts.append(a, .{ .video_frames_bytes = fl_owned });
        } else {
            try parts.append(a, .{ .text = arg });
        }
    }
    if (parts.items.len == 0) return error.InvalidArgs;

    const t_load0 = nowUs(freq);
    const eng = try EmbeddingGemma2Engine.init(a, freq, xdna_path);
    defer eng.deinit();
    const load_ms = (nowUs(freq) - t_load0) / 1000.0;

    const res = if (parts.items.len == 1 and parts.items[0] == .text)
        try eng.embedText(parts.items[0].text, prompt_name_opt, dim)
    else
        try eng.embedMultimodal(parts.items, prompt_name_opt, dim);
    defer a.free(res.embedding);

    if (json_out) {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        try out.appendSlice(a, "{\"embedding\":[");
        for (res.embedding, 0..) |fv, fi| {
            if (fi > 0) try out.append(a, ',');
            var fb: [32]u8 = undefined;
            try out.appendSlice(a, std.fmt.bufPrint(&fb, "{d:.7}", .{fv}) catch "0");
        }
        var tb: [128]u8 = undefined;
        try out.appendSlice(a, std.fmt.bufPrint(&tb, "],\"prompt_tokens\":{d},\"elapsed_ms\":{d:.2}}}\n", .{ res.prompt_tokens, res.elapsed_ms }) catch "}\n");
        if (comptime hrx.is_supported) {
            if (win.GetStdHandle(win.STD_OUTPUT_HANDLE)) |h| {
                var w: win.DWORD = 0;
                _ = win.WriteFile(h, out.items.ptr, @intCast(out.items.len), &w, null);
            }
        }
    } else {
        printf(
            "[embed] load={d:.1} ms | tokens={d} | time={d:.2} ms ({d:.1} tok/s) | dim={d} | vec[0..6]=[{d:.5}, {d:.5}, {d:.5}, {d:.5}, {d:.5}, {d:.5}]\n",
            .{
                load_ms,
                res.prompt_tokens,
                res.elapsed_ms,
                @as(f64, @floatFromInt(res.prompt_tokens)) / @max(res.elapsed_ms / 1000.0, 1e-6),
                res.embedding.len,
                res.embedding[0],
                res.embedding[1],
                res.embedding[2],
                res.embedding[3],
                res.embedding[4],
                res.embedding[5],
            },
        );
    }
}

pub fn runEvalEmbed(
    a: std.mem.Allocator,
    freq: i64,
    xdna_path: [*:0]const u8,
    golden_json_path: []const u8,
) !void {
    const eng = try EmbeddingGemma2Engine.init(a, freq, xdna_path);
    defer eng.deinit();

    const json_bytes = try readFileAlloc(a, golden_json_path);
    defer a.free(json_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json_bytes, .{});
    defer parsed.deinit();

    const cases = parsed.value.object.get("cases").?.array.items;
    var min_cos: f64 = 1.0;
    var tok_matches: usize = 0;
    var tok_checked: usize = 0;
    var cos_pass: usize = 0;

    printf("[eval-embed] Verifying {d} PyTorch BF16 golden cases...\n", .{cases.len});
    for (cases) |c_val| {
        const obj = c_val.object;
        const name = obj.get("name").?.string;
        const ref_toks_opt = obj.get("token_ids");

        var tok_ok = true;
        var got_len: usize = 0;
        var ref_len: usize = 0;
        var res: EmbedResult = undefined;

        if (obj.get("parts")) |parts_val| {
            var parts: std.ArrayList(MultimodalPart) = .empty;
            defer parts.deinit(a);
            var bufs: std.ArrayList([]u8) = .empty;
            defer {
                for (bufs.items) |b| a.free(b);
                bufs.deinit(a);
            }
            var flists: std.ArrayList([][]const u8) = .empty;
            defer {
                for (flists.items) |fl| a.free(fl);
                flists.deinit(a);
            }
            for (parts_val.array.items) |pv| {
                const po = pv.object;
                const pty = po.get("type").?.string;
                if (std.mem.eql(u8, pty, "text")) {
                    try parts.append(a, .{ .text = po.get("text").?.string });
                } else if (std.mem.eql(u8, pty, "image")) {
                    const b = try readFileAlloc(a, po.get("path").?.string);
                    try bufs.append(a, b);
                    try parts.append(a, .{ .image_bytes = b });
                } else if (std.mem.eql(u8, pty, "audio")) {
                    const b = try readFileAlloc(a, po.get("path").?.string);
                    try bufs.append(a, b);
                    try parts.append(a, .{ .audio_wav_bytes = b });
                } else if (std.mem.eql(u8, pty, "video")) {
                    var fl: std.ArrayList([]const u8) = .empty;
                    defer fl.deinit(a);
                    for (po.get("paths").?.array.items) |fpv| {
                        const b = try readFileAlloc(a, fpv.string);
                        try bufs.append(a, b);
                        try fl.append(a, b);
                    }
                    const owned_fl = try fl.toOwnedSlice(a);
                    try flists.append(a, owned_fl);
                    try parts.append(a, .{ .video_frames_bytes = owned_fl });
                }
            }
            const pn_opt: ?[]const u8 = if (obj.get("prompt_name")) |pnv| (if (pnv == .string) pnv.string else null) else null;
            res = try eng.embedMultimodal(parts.items, pn_opt, EMBED_DIM);
            got_len = res.prompt_tokens;
            if (ref_toks_opt) |rtv| {
                ref_len = rtv.array.items.len;
                tok_ok = (got_len == ref_len);
                tok_checked += 1;
                if (tok_ok) tok_matches += 1;
            }
        } else {
            const text = obj.get("text").?.string;
            const ref_toks_val = ref_toks_opt.?.array.items;
            const got_toks = try eng.tok.encodeGemmaSpm(text, true);
            defer a.free(got_toks);

            got_len = got_toks.len;
            ref_len = ref_toks_val.len;
            tok_checked += 1;
            tok_ok = (got_toks.len == ref_toks_val.len);
            if (tok_ok) {
                for (got_toks, ref_toks_val) |g, r| {
                    if (g != @as(u32, @intCast(r.integer))) {
                        tok_ok = false;
                        break;
                    }
                }
            }
            if (tok_ok) tok_matches += 1;
            res = try eng.embedTokensRaw(got_toks, EMBED_DIM);
        }
        defer a.free(res.embedding);

        const dims = [_]struct { key: []const u8, d: usize }{
            .{ .key = "emb_768", .d = 768 },
            .{ .key = "emb_512", .d = 512 },
            .{ .key = "emb_256", .d = 256 },
            .{ .key = "emb_128", .d = 128 },
        };
        var cos_768: f64 = 0.0;
        var case_min_cos: f64 = 1.0;
        var all_dims_ok = true;
        var cand_dim: [768]f32 = undefined;
        var ref_dim: [768]f32 = undefined;
        for (dims) |dm| {
            const ref_arr = obj.get(dm.key).?.array.items;
            for (0..dm.d) |i| {
                ref_dim[i] = @floatCast(switch (ref_arr[i]) {
                    .float => |f| f,
                    .integer => |iv| @as(f64, @floatFromInt(iv)),
                    else => 0.0,
                });
            }
            truncateAndNormalize(res.embedding, dm.d, cand_dim[0..dm.d]);
            const c = cosineF32(cand_dim[0..dm.d], ref_dim[0..dm.d]);
            if (dm.d == 768) cos_768 = c;
            if (c < case_min_cos) case_min_cos = c;
            if (c < min_cos) min_cos = c;
            if (c < 0.999) all_dims_ok = false;
        }
        if (all_dims_ok) cos_pass += 1;
        printf(
            "  {s:16} | tok={s} ({d}/{d}) | cos768={d:.6} | min_mrl={d:.6} | {d:.2} ms\n",
            .{ name, if (tok_ok) "EXACT" else "DIFF ", got_len, ref_len, cos_768, case_min_cos, res.elapsed_ms },
        );
    }
    printf(
        "[eval-embed] Summary: token_exact={d}/{d} | all_MRL_cos>=0.999={d}/{d} | global_min_cos={d:.6}\n",
        .{ tok_matches, tok_checked, cos_pass, cases.len, min_cos },
    );
    if (tok_matches != tok_checked or cos_pass != cases.len) return error.EvalParityFailed;
}

pub fn runBenchEmbedArgs(
    a: std.mem.Allocator,
    freq: i64,
    xdna_path: [*:0]const u8,
    cli_args: []const []const u8,
) !void {
    var seq_len: usize = 128;
    var reps: usize = 10;
    var image_path_opt: ?[]const u8 = null;
    var audio_path_opt: ?[]const u8 = null;
    var pos_idx: usize = 0;

    var i: usize = 0;
    while (i < cli_args.len) : (i += 1) {
        const arg = cli_args[i];
        if (std.mem.eql(u8, arg, "--image") and i + 1 < cli_args.len) {
            i += 1;
            image_path_opt = cli_args[i];
        } else if (std.mem.eql(u8, arg, "--audio") and i + 1 < cli_args.len) {
            i += 1;
            audio_path_opt = cli_args[i];
        } else {
            if (pos_idx == 0) {
                seq_len = std.fmt.parseInt(usize, arg, 10) catch seq_len;
            } else if (pos_idx == 1) {
                reps = std.fmt.parseInt(usize, arg, 10) catch reps;
            }
            pos_idx += 1;
        }
    }

    const t_load0 = nowUs(freq);
    const eng = try EmbeddingGemma2Engine.init(a, freq, xdna_path);
    defer eng.deinit();
    const load_ms = (nowUs(freq) - t_load0) / 1000.0;

    if (image_path_opt) |ip| {
        const img_bytes = try readFileAlloc(a, ip);
        defer a.free(img_bytes);
        const parts = [_]MultimodalPart{.{ .image_bytes = img_bytes }};
        const warm = try eng.embedMultimodal(&parts, null, EMBED_DIM);
        const toks = warm.prompt_tokens;
        a.free(warm.embedding);

        const times = try a.alloc(f64, reps);
        defer a.free(times);
        for (0..reps) |r| {
            const res = try eng.embedMultimodal(&parts, null, EMBED_DIM);
            times[r] = res.elapsed_ms;
            a.free(res.embedding);
        }
        std.mem.sort(f64, times, {}, std.sort.asc(f64));
        printf("[bench-embed] IMAGE load={d:.1} ms | tokens={d} | reps={d} | med={d:.2} ms | min={d:.2} ms | threads={d}\n", .{
            load_ms, toks, reps, times[times.len / 2], times[0], eng.pool.n_workers + 1,
        });
        return;
    }

    if (audio_path_opt) |ap| {
        const wav_bytes = try readFileAlloc(a, ap);
        defer a.free(wav_bytes);
        const parts = [_]MultimodalPart{.{ .audio_wav_bytes = wav_bytes }};
        const warm = try eng.embedMultimodal(&parts, null, EMBED_DIM);
        const toks = warm.prompt_tokens;
        a.free(warm.embedding);

        const times = try a.alloc(f64, reps);
        defer a.free(times);
        for (0..reps) |r| {
            const res = try eng.embedMultimodal(&parts, null, EMBED_DIM);
            times[r] = res.elapsed_ms;
            a.free(res.embedding);
        }
        std.mem.sort(f64, times, {}, std.sort.asc(f64));
        printf("[bench-embed] AUDIO load={d:.1} ms | tokens={d} | reps={d} | med={d:.2} ms | min={d:.2} ms | threads={d}\n", .{
            load_ms, toks, reps, times[times.len / 2], times[0], eng.pool.n_workers + 1,
        });
        return;
    }

    const toks = try a.alloc(u32, seq_len);
    defer a.free(toks);
    toks[0] = BOS_ID;
    for (1..seq_len - 1) |ti| toks[ti] = @intCast(500 + (ti % 1000));
    toks[seq_len - 1] = EOS_ID;

    const warm = try eng.embedTokensRaw(toks, EMBED_DIM);
    a.free(warm.embedding);

    const times = try a.alloc(f64, reps);
    defer a.free(times);
    for (0..reps) |r| {
        const res = try eng.embedTokensRaw(toks, EMBED_DIM);
        times[r] = res.elapsed_ms;
        a.free(res.embedding);
    }
    std.mem.sort(f64, times, {}, std.sort.asc(f64));
    const med_ms = times[times.len / 2];
    const min_ms = times[0];
    const tps_med = @as(f64, @floatFromInt(seq_len)) / (med_ms / 1000.0);
    const tps_peak = @as(f64, @floatFromInt(seq_len)) / (min_ms / 1000.0);
    printf(
        "[bench-embed] load={d:.1} ms | seq={d} tok | reps={d} | med={d:.2} ms ({d:.1} tok/s) | min={d:.2} ms ({d:.1} tok/s) | threads={d}\n",
        .{ load_ms, seq_len, reps, med_ms, tps_med, min_ms, tps_peak, eng.pool.n_workers + 1 },
    );
}

// =============================================================================
// 4. Host Unit Tests
// =============================================================================

test "geluTanhSlice matches PyTorch approximate tanh GELU" {
    var vals = [_]f32{ -2.0, -1.0, 0.0, 1.0, 2.0 };
    geluTanhSlice(&vals);
    try std.testing.expectApproxEqAbs(@as(f32, -0.045402), vals[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, -0.158808), vals[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), vals[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.841192), vals[3], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.954598), vals[4], 1e-4);
}

test "rmsNormMaybeScale supports scaled and unscaled v_norm" {
    const x = [_]f32{ 3.0, -3.0, 3.0, -3.0, 3.0, -3.0, 3.0, -3.0 };
    var out: [8]f32 = undefined;
    rmsNormMaybeScale(&out, &x, null, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), out[1], 1e-5);

    const w = [_]f32{ 2.0, 0.5, 2.0, 0.5, 2.0, 0.5, 2.0, 0.5 };
    rmsNormMaybeScale(&out, &x, &w, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), out[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), out[1], 1e-5);
}

test "bidirectionalMaskAllows enforces inclusive sliding_window=512 and global full layers" {
    try std.testing.expect(bidirectionalMaskAllows(0, 512, false, 512));
    try std.testing.expect(!bidirectionalMaskAllows(0, 513, false, 512));
    try std.testing.expect(bidirectionalMaskAllows(513, 1, false, 512));
    try std.testing.expect(!bidirectionalMaskAllows(513, 0, false, 512));
    try std.testing.expect(bidirectionalMaskAllows(0, 999, true, 512));
}

test "truncateAndNormalize yields unit L2 Matryoshka slice" {
    const full = [_]f32{ 3.0, 4.0, 10.0, 20.0 };
    var out: [2]f32 = undefined;
    truncateAndNormalize(&full, 2, &out);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), out[1], 1e-6);
}
