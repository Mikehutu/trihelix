//! Full 40-layer end-to-end autoregressive Qwen4-35B-A3B (`qwen4exp`) engine on AMD XDNA 2 NPU.
//!
//! Architecture (exact match to llama.cpp `src/models/qwen4exp.cpp`):
//!   - 40 layers (30 GDN linear-attention + 10 Full-Attention GQA, 3:1 cadence)
//!   - Hyper-Connections (`hc=4, low_rank=256`, native Q8_0 weights on 8T persistent Zen 5 SIMD pool)
//!   - `blk.1` Engram / PLE n-gram hash table (`21.76 GB` Q8_0 lazy-gathered from CPU RAM / OS page cache)
//!   - 256 routed experts (top-8 active) + 1 sigmoid-gated shared expert
//!   - 100% of heavy linear projections + 248,320-vocab LM head run on ONE Universal Single-PDI
//!     (`universal_int4.xclbin`, 5 entry points sharing `pdi_ordinal=0`, zero PDI reload!)

const std = @import("std");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const gguf = @import("gguf.zig");
const xfmt = @import("xdna_format.zig");
const tok_mod = @import("tokenizer.zig");
const q4 = @import("qwen4_ops.zig");
const win = hrx.win;

const B_SLOT_I32: usize = 2064;
const C_SLOT_BF16: usize = 32;
const V8 = @Vector(8, f32);
const V16 = @Vector(16, f32);

fn readEnvUsize(name: [*:0]const u8, default_val: usize) usize {
    var buf: [64]u8 = undefined;
    const s = hrx.getEnvCompat(name, &buf) orelse return default_val;
    return std.fmt.parseInt(usize, s, 10) catch default_val;
}

const N_LAYERS: usize = 40;
const HIDDEN: usize = 2048;
const HC: usize = 4;
const HC_DIM: usize = HC * HIDDEN; // 8192
const HC_LR: usize = 256;
const N_EXP: usize = 256;
const TOP_K: usize = 8;
const EXP_FF: usize = 512;
const EXP_SLAB_BYTES: usize = 589_824; // 512x2048 (mi=8) == 2048x512 (mi=32) == 64 tiles x 9216 B!

fn readFileAll(a: std.mem.Allocator, path: [*:0]const u8) ![]u8 {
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

fn nowUs(freq: i64) f64 {
    var t: i64 = 0;
    _ = win.QueryPerformanceCounter(&t);
    return @as(f64, @floatFromInt(t)) * 1_000_000.0 / @as(f64, @floatFromInt(freq));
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

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

inline fn softplus(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

inline fn fillUnivB(buf_b: *hrx.Buffer, K: usize, mi: usize, M: usize, x: []const f32) void {
    const b_i32: [*]i32 = @ptrCast(@alignCast(buf_b.ptr));
    b_i32[0] = @intCast(K);
    b_i32[1] = @intCast(mi);
    b_i32[2] = @intCast((M / 32) / mi);
    const x_u16: [*]u16 = @ptrCast(@alignCast(b_i32 + 16));
    for (0..K) |k| x_u16[k] = iron.f32ToBf16(x[k]);
}

inline fn fillUnivBlockB(buf_b: *hrx.Buffer, K: usize, mi: usize, M: usize, x_8exp: []const f32) void {
    const b_i32: [*]i32 = @ptrCast(@alignCast(buf_b.ptr));
    const c_iters: i32 = @intCast((M / 32) / mi);
    for (0..8) |col| {
        const slot = b_i32 + col * B_SLOT_I32;
        slot[0] = @intCast(K);
        slot[1] = @intCast(mi);
        slot[2] = c_iters;
        const x_u16: [*]u16 = @ptrCast(@alignCast(slot + 16));
        const xs = x_8exp[col * K .. (col + 1) * K];
        for (0..K) |k| x_u16[k] = iron.f32ToBf16(xs[k]);
    }
}

inline fn unpackUnivC(buf_c: *const hrx.Buffer, M: usize, mi: usize, out: []f32) void {
    const y_u16: [*]const u16 = @ptrCast(@alignCast(buf_c.ptr));
    const n_chunks = M / mi;
    for (0..n_chunks) |ch| {
        const src_base = ch * C_SLOT_BF16;
        const dst_base = ch * mi;
        for (0..mi) |i| out[dst_base + i] = iron.bf16ToF32(y_u16[src_base + i]);
    }
}

fn l2NormInPlace(v: []f32, eps: f32) void {
    var ss: f32 = 0.0;
    for (v) |x| ss += x * x;
    const inv = 1.0 / @sqrt(ss + eps);
    for (v) |*x| x.* *= inv;
}

/// Partial NeoX half-split RoPE on first `n_rot` dims of each head (exact IMRoPE for text).
fn applyPartialRope(vec: []f32, n_heads: usize, head_dim: usize, n_rot: usize, pos: usize, theta: f32) void {
    const half = n_rot / 2;
    const fpos: f32 = @floatFromInt(pos);
    for (0..half) |i| {
        const exp_arg = -2.0 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n_rot));
        const freq = std.math.pow(f32, theta, exp_arg);
        const angle = fpos * freq;
        const ca = @cos(angle);
        const sa = @sin(angle);
        for (0..n_heads) |h| {
            const base = h * head_dim;
            const x0 = vec[base + i];
            const x1 = vec[base + i + half];
            vec[base + i] = x0 * ca - x1 * sa;
            vec[base + i + half] = x0 * sa + x1 * ca;
        }
    }
}

/// Exact `qwen4exp.cpp::build_hc_mix` using Q8_0 weights on persistent `ThreadPool`.
fn hcMixQ8(
    pool: *q4.ThreadPool,
    res_hc: []const f32, // [4 * 2048]
    w_norm: []const f32, // [4 * 2048]
    w_down_inject_q8: []const u8, // [260 rows] or [256 rows] if inject_out == null
    w_up_q8: []const u8, // [8192 rows x 256]
    eps: f32,
    mixed_out: *[HIDDEN]f32,
    inject_out: ?*[HC]f32,
) void {
    // 1. Grouped RMSNorm: norm each 2048 stream independently, scale by w_norm[c]
    var xn: [HC_DIM]f32 = undefined;
    for (0..HC) |c| {
        const base = c * HIDDEN;
        q4.rmsNorm(xn[base .. base + HIDDEN], res_hc[base .. base + HIDDEN], w_norm[base .. base + HIDDEN], eps);
    }

    const down_rb = (HC_DIM / 32) * 34;
    const up_rb = (HC_LR / 32) * 34;
    const n_down: usize = if (inject_out != null) HC_LR + HC else HC_LR;
    var lo_and_inj: [HC_LR + HC]f32 = @splat(0.0);

    // 2. Parallel 4-row tiled lo = down @ xn (+ inject if requested)
    const DownCtx = struct {
        xn: *const [HC_DIM]f32,
        w_q8: []const u8,
        out: *[HC_LR + HC]f32,
        rb: usize,
        fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            var r = r0;
            while (r + 4 <= r1) : (r += 4) {
                const v4 = q4.dotQ8F32x4(
                    c.w_q8[r * c.rb .. (r + 1) * c.rb],
                    c.w_q8[(r + 1) * c.rb .. (r + 2) * c.rb],
                    c.w_q8[(r + 2) * c.rb .. (r + 3) * c.rb],
                    c.w_q8[(r + 3) * c.rb .. (r + 4) * c.rb],
                    c.xn,
                );
                c.out[r + 0] = v4[0];
                c.out[r + 1] = v4[1];
                c.out[r + 2] = v4[2];
                c.out[r + 3] = v4[3];
            }
            while (r < r1) : (r += 1) {
                c.out[r] = q4.dotQ8F32(c.w_q8[r * c.rb .. (r + 1) * c.rb], c.xn);
            }
        }
    };
    const dctx = DownCtx{ .xn = &xn, .w_q8 = w_down_inject_q8, .out = &lo_and_inj, .rb = down_rb };
    pool.parallelFor(n_down, DownCtx.run, @ptrCast(&dctx));

    if (inject_out) |inj| {
        for (0..HC) |c| inj[c] = lo_and_inj[HC_LR + c];
    }

    // lo = silu(lo * 0.25)
    var lo: [HC_LR]f32 = undefined;
    for (0..HC_LR) |i| lo[i] = silu(lo_and_inj[i] * 0.25);

    // 3. Parallel 4-row tiled gate = up @ lo (8192 rows)
    var gate: [HC_DIM]f32 = undefined;
    const UpCtx = struct {
        lo: *const [HC_LR]f32,
        w_q8: []const u8,
        gate: *[HC_DIM]f32,
        rb: usize,
        fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            var r = r0;
            while (r + 4 <= r1) : (r += 4) {
                const v4 = q4.dotQ8F32x4(
                    c.w_q8[r * c.rb .. (r + 1) * c.rb],
                    c.w_q8[(r + 1) * c.rb .. (r + 2) * c.rb],
                    c.w_q8[(r + 2) * c.rb .. (r + 3) * c.rb],
                    c.w_q8[(r + 3) * c.rb .. (r + 4) * c.rb],
                    c.lo,
                );
                c.gate[r + 0] = v4[0];
                c.gate[r + 1] = v4[1];
                c.gate[r + 2] = v4[2];
                c.gate[r + 3] = v4[3];
            }
            while (r < r1) : (r += 1) {
                c.gate[r] = q4.dotQ8F32(c.w_q8[r * c.rb .. (r + 1) * c.rb], c.lo);
            }
        }
    };
    const uctx = UpCtx{ .lo = &lo, .w_q8 = w_up_q8, .gate = &gate, .rb = up_rb };
    pool.parallelFor(HC_DIM, UpCtx.run, @ptrCast(&uctx));

    // 4. Vectorized AVX-512 sigmoid-gated reduction across 4 HC streams (replaces 663k scalar expf/tok!)
    const qtr: V16 = @splat(0.25);
    var i: usize = 0;
    while (i < HIDDEN) : (i += 16) {
        var acc: V16 = @splat(0.0);
        inline for (0..HC) |c| {
            const idx = c * HIDDEN + i;
            const xv: V16 = xn[idx..][0..16].*;
            const gv: V16 = gate[idx..][0..16].*;
            acc = @mulAdd(V16, xv, q4.fastSigmoidV16(gv), acc);
        }
        mixed_out[i..][0..16].* = acc * qtr;
    }
}

/// Exact `qwen4exp.cpp::build_hc_combine`: `res_hc[c] += 2 * sigmoid(inject[c] / 4) * block_out`.
fn hcCombine(res_hc: []f32, block_out: []const f32, inject: [HC]f32) void {
    for (0..HC) |c| {
        const w: f32 = 2.0 * sigmoid(inject[c] * 0.25);
        const vw: V8 = @splat(w);
        const base = c * HIDDEN;
        var i: usize = 0;
        while (i < HIDDEN) : (i += 8) {
            const cur: V8 = res_hc[base + i ..][0..8].*;
            const bo: V8 = block_out[i..][0..8].*;
            res_hc[base + i ..][0..8].* = @mulAdd(V8, vw, bo, cur);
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

/// Quantize raw GGML bytes already in memory (`n_rows x K`) into IRON INT4 tiles.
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

const PleState = struct {
    active: bool = false,
    layer_idx: usize = 1,
    eos_id: u32 = 248044,
    mults: [3]u64 = .{ 0, 0, 0 },
    offsets: [16]u64 = @splat(0),
    vocabs: [16]u64 = @splat(1),
    // Weights (blk.1)
    ple_key: []f32 = &.{}, // [8192 x 2048]
    ple_value: []f32 = &.{}, // [2048 x 2048]
    norm_key: [HC_DIM]f32 = undefined,
    norm_query: [HC_DIM]f32 = undefined,
    norm_conv: [HC_DIM]f32 = undefined,
    conv_w: [4 * HC_DIM]f32 = undefined, // [8192 channels x 4 taps]
    conv_hist: [9 * HC_DIM]f32 = @splat(0.0), // hist = (4-1)*3 = 9 tokens
    prev_toks: [2]i64 = .{ -1, -1 }, // [t-1, t-2]
    engram_xdna: ?xfmt.XdnaFile = null,
    engram_xdna_data: ?[]const u8 = null,
    engram_xdna_is_q4: bool = false,
    engram_gf: ?gguf.GgufFile = null,
    engram_ti: ?gguf.TensorInfo = null,

    fn deinit(self: *PleState, a: std.mem.Allocator) void {
        if (self.ple_key.len > 0) a.free(self.ple_key);
        if (self.ple_value.len > 0) a.free(self.ple_value);
        if (self.engram_xdna) |*ex| ex.close();
        if (self.engram_gf) |*egf| egf.close();
    }

    fn apply(self: *PleState, pool: *q4.ThreadPool, tok_id: u32, res_hc: *[HC_DIM]f32, eps: f32) !void {
        if (!self.active) return;

        // 1. Compute 16 n-gram hash rows (exact qwen4exp.cpp:1265-1291)
        var ctx_toks: [3]i64 = .{ @intCast(tok_id), 0, 0 };
        var cut = false;
        for (1..3) |s| {
            const pt = if (cut) @as(i64, -1) else self.prev_toks[s - 1];
            cut = cut or pt < 0 or pt == @as(i64, @intCast(self.eos_id));
            ctx_toks[s] = if (cut) @as(i64, @intCast(self.eos_id)) else pt;
        }
        // Update history for next token
        self.prev_toks[1] = self.prev_toks[0];
        self.prev_toks[0] = @intCast(tok_id);

        var rows16: [16]usize = undefined;
        for (2..4) |n| {
            var mixed: u64 = @as(u64, @intCast(ctx_toks[0])) *% self.mults[0];
            for (1..n) |j| {
                mixed ^= @as(u64, @intCast(ctx_toks[j])) *% self.mults[j];
            }
            const base = (n - 2) * 8;
            for (0..8) |g| {
                const hi = base + g;
                rows16[hi] = @intCast((mixed % self.vocabs[hi]) + self.offsets[hi]);
            }
        }

        // 2. Gather 16 x 128 = 2048 floats from native engram.xdna (Q4_G32 / Q8_0) or fallback GGUF
        var emb: [HIDDEN]f32 = @splat(0.0);
        if (self.engram_xdna_data) |edata| {
            const rb: usize = if (self.engram_xdna_is_q4) q4.ENGRAM_Q4_G32_ROW_BYTES else 136;
            for (0..16) |h| {
                const off = rows16[h] * rb;
                if (self.engram_xdna_is_q4) {
                    q4.dequantQ4G32Row(edata[off .. off + rb], emb[h * 128 .. (h + 1) * 128]);
                } else {
                    try gguf.dequantizeRow(.Q8_0, edata[off .. off + rb], emb[h * 128 .. (h + 1) * 128]);
                }
            }
        } else if (self.engram_gf != null and self.engram_ti != null) {
            var raw136: [136]u8 = undefined;
            for (0..16) |h| {
                try self.engram_gf.?.readRowsF32(self.engram_ti.?, rows16[h], 1, &raw136, emb[h * 128 .. (h + 1) * 128]);
            }
        }

        // 3. key = ple_key @ emb (8192), value = ple_value @ emb (2048) on pool
        var key: [HC_DIM]f32 = undefined;
        var val: [HIDDEN]f32 = undefined;
        const MatCtx = struct {
            w: []const f32,
            x: *const [HIDDEN]f32,
            out: []f32,
            fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (r0..r1) |r| c.out[r] = q4.dotF32(c.w[r * HIDDEN .. (r + 1) * HIDDEN], c.x);
            }
        };
        const kctx = MatCtx{ .w = self.ple_key, .x = &emb, .out = &key };
        pool.parallelFor(HC_DIM, MatCtx.run, @ptrCast(&kctx));
        const vctx = MatCtx{ .w = self.ple_value, .x = &emb, .out = &val };
        pool.parallelFor(HIDDEN, MatCtx.run, @ptrCast(&vctx));

        // 4. Grouped RMSNorm on key and query (res_hc), per-stream signed-sqrt sigmoid gate
        var query: [HC_DIM]f32 = undefined;
        var gated: [HC_DIM]f32 = undefined;
        const inv_sqrt_h: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HIDDEN)));
        for (0..HC) |c| {
            const b = c * HIDDEN;
            q4.rmsNorm(key[b .. b + HIDDEN], key[b .. b + HIDDEN], self.norm_key[b .. b + HIDDEN], eps);
            q4.rmsNorm(query[b .. b + HIDDEN], res_hc[b .. b + HIDDEN], self.norm_query[b .. b + HIDDEN], eps);
            const s = q4.dotF32(key[b .. b + HIDDEN], query[b .. b + HIDDEN]) * inv_sqrt_h;
            const sgn: f32 = if (s > 0.0) 1.0 else if (s < 0.0) -1.0 else 0.0;
            const gate = sigmoid(sgn * @sqrt(@max(@abs(s), 1e-6)));
            for (0..HIDDEN) |i| gated[b + i] = val[i] * gate;
        }

        // 5. Grouped RMSNorm -> dilated causal conv1d (kern=4, dil=3 -> taps at t-9, t-6, t-3, t) -> silu
        var normed: [HC_DIM]f32 = undefined;
        for (0..HC) |c| {
            const b = c * HIDDEN;
            q4.rmsNorm(normed[b .. b + HIDDEN], gated[b .. b + HIDDEN], self.norm_conv[b .. b + HIDDEN], eps);
        }

        for (0..HC_DIM) |ch| {
            const w0 = self.conv_w[ch * 4 + 0];
            const w1 = self.conv_w[ch * 4 + 1];
            const w2 = self.conv_w[ch * 4 + 2];
            const w3 = self.conv_w[ch * 4 + 3];
            // hist[0] is t-9 (oldest), hist[3] is t-6, hist[6] is t-3, normed is t
            const acc = self.conv_hist[0 * HC_DIM + ch] * w0 +
                self.conv_hist[3 * HC_DIM + ch] * w1 +
                self.conv_hist[6 * HC_DIM + ch] * w2 +
                normed[ch] * w3;
            // Shift conv_hist left by 1 token
            inline for (0..8) |h_i| self.conv_hist[h_i * HC_DIM + ch] = self.conv_hist[(h_i + 1) * HC_DIM + ch];
            self.conv_hist[8 * HC_DIM + ch] = normed[ch];
            res_hc[ch] += gated[ch] + silu(acc);
        }
    }
};

const Qwen4Layer = struct {
    is_full: bool,
    // Hyper-Connections (raw Q8_0 weights!)
    hc_attn_norm: [HC_DIM]f32,
    hc_attn_down_q8: []u8, // 260 rows
    hc_attn_up_q8: []u8, // 8192 rows
    hc_ffn_norm: [HC_DIM]f32,
    hc_ffn_down_q8: []u8,
    hc_ffn_up_q8: []u8,

    // Persistent NPU BOs for dense projections
    bo_qkv: hrx.Buffer, // GDN: 12288x2048 (14.16 MB) | Full: 9216x2048 (10.62 MB)
    bo_out: hrx.Buffer, // 2048x4096 (4.72 MB)

    // GDN-specific small CPU weights
    ssm_ba_q8: []u8 = &.{}, // 64 rows x 2048 Q8_0
    ssm_conv_w: []f32 = &.{}, // 8192 x 4 F32
    ssm_dt: [32]f32 = @splat(0.0),
    ssm_a: [32]f32 = @splat(0.0),
    ssm_norm: [128]f32 = @splat(1.0),

    // Full-Attn-specific small CPU weights
    q_norm: [256]f32 = @splat(1.0),
    k_norm: [256]f32 = @splat(1.0),

    // MoE Router + Zero-Copy Persistent HRX Expert Banks (flushed ONCE at load!)
    router_w: []f32, // 256 x 2048 F32
    shexp_gate_inp: [HIDDEN]f32, // F32
    shexp_down_q8: []u8, // 2048 x 512 Q8_0 (CPU 8T 4-row tiled SIMD)
    bo_exp_gu: hrx.Buffer, // 257 x (2 * 589,824 B) = 303 MB (256 routed + slot 256 shared)
    bo_exp_dn: hrx.Buffer, // 256 x 589,824 B = 151 MB (256 routed down)

    fn deinit(self: *Qwen4Layer, a: std.mem.Allocator) void {
        a.free(self.hc_attn_down_q8);
        a.free(self.hc_attn_up_q8);
        a.free(self.hc_ffn_down_q8);
        a.free(self.hc_ffn_up_q8);
        self.bo_qkv.deinit();
        self.bo_out.deinit();
        if (self.ssm_ba_q8.len > 0) a.free(self.ssm_ba_q8);
        if (self.ssm_conv_w.len > 0) a.free(self.ssm_conv_w);
        a.free(self.router_w);
        a.free(self.shexp_down_q8);
        self.bo_exp_gu.deinit();
        self.bo_exp_dn.deinit();
    }
};

fn readRawTensor(gf: *gguf.GgufFile, name: []const u8, dst: []u8) !void {
    const ti = gf.findTensor(name) orelse return error.TensorNotFound;
    try gf.reader.seekTo(ti.data_offset);
    try gf.reader.readExact(dst);
}

/// Parallel 8-thread quantization of a 3D expert tensor `[K, M_exp, 256]` into strided destination slabs
/// (`dst_stride` bytes per expert, writing `EXP_SLAB_BYTES` at `e * dst_stride + dst_offset`).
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
        .gt = ggml_type,
        .raw = raw_all,
        .dst = dst_all,
        .exp_raw = exp_raw_bytes,
        .M_exp = M_exp,
        .K = K,
        .mi = mi,
        .stride = dst_stride,
        .off = dst_offset,
    };
    pool.parallelFor(N_EXP, Ctx.run, @ptrCast(&qctx));
}

pub fn runQwen4(
    a: std.mem.Allocator,
    ctx: *const hrx.Context,
    freq: i64,
    univ_dir: []const u8,
    gguf_path: [*:0]const u8,
    engram_path: ?[*:0]const u8,
    prompt: []const u8,
    max_new_tokens: usize,
    no_think: bool,
) !void {
    const t_load0 = nowUs(freq);

    var gf = try gguf.GgufFile.openWithMeta(a, gguf_path);
    defer gf.close();

    const rms_eps: f32 = gf.getF32("qwen4exp.attention.layer_norm_rms_epsilon") orelse 1e-6;
    const rope_theta: f32 = gf.getF32("qwen4exp.rope.freq_base") orelse 10_000_000.0;
    const n_rot: usize = gf.getU32("qwen4exp.rope.dimension_count") orelse 64;

    var tok = try tok_mod.Tokenizer.loadFromGguf(a, &gf);
    defer tok.deinit();
    const vocab_size = tok.vocab_size;

    const n_threads: usize = readEnvUsize("ZIG_XDNA_THREADS", 12);
    var pool = q4.ThreadPool{};
    pool.init(n_threads);
    defer pool.deinit();

    // 1. Load ONE Universal Single-PDI executable (all 6 Qwen4 entry points, 0 ms PDI reload!)
    var xb: [512]u8 = @splat(0);
    const xs = try std.fmt.bufPrint(xb[0..511], "{s}\\universal_int4.xclbin", .{univ_dir});
    xb[xs.len] = 0;
    const xcl = try readFileAll(a, @ptrCast(&xb));
    defer a.free(xcl);

    const role_names = [6][]const u8{
        "moe_gate_up_and_full_qgkv", // 0: 9216x2048 (Full-Attn QKV)
        "moe_single_gu", // 1: 1024x2048 (Zero-copy per-expert Gate+Up!)
        "moe_shared_down", // 2: 2048x512 (Zero-copy per-expert Down!)
        "gdn_qkvz", // 3: 12288x2048 & LM-head chunks
        "attn_gdn_out", // 4: 2048x4096
        "moe_routed_down_8exp", // 5: 16384x512 (kept available)
    };
    const ep_names = [6][*:0]const u8{ "fqkv", "sgu", "sdn", "gdn_lm", "out4k", "mdn8" };
    var txns: [6][]u8 = undefined;
    var specs: [6]hrx.MultiExecutable.EntrySpec = undefined;
    for (0..6) |i| {
        var bb: [512]u8 = @splat(0);
        const bs = try std.fmt.bufPrint(bb[0..511], "{s}\\txn_{s}.bin", .{ univ_dir, role_names[i] });
        bb[bs.len] = 0;
        txns[i] = try readFileAll(a, @ptrCast(&bb));
        specs[i] = .{ .name = ep_names[i], .txn = txns[i] };
    }
    defer for (txns) |t| a.free(t);

    var mexe = try ctx.loadMultiExecutable(xcl, &specs);
    defer mexe.deinit();
    const exe_9216 = mexe.entry(0);
    const exe_sgu = mexe.entry(1);
    const exe_sdn = mexe.entry(2);
    const exe_12288 = mexe.entry(3);
    const exe_out4k = mexe.entry(4);

    // 2. Load PLE / Engram metadata + blk.1 weights + lazy 21.76 GB Q8_0 file handle
    var ple = PleState{};
    defer ple.deinit(a);
    if (gf.getKv("qwen4exp.ple.layer_multipliers")) |mkv| {
        ple.active = true;
        ple.eos_id = gf.getU32("qwen4exp.ple.eos_token_id") orelse 248044;
        switch (mkv) {
            .u64_arr => |arr| for (0..@min(3, arr.len)) |i| { ple.mults[i] = arr[i]; },
            else => {},
        }
        if (gf.getKv("qwen4exp.ple.head_offsets")) |okv| switch (okv) {
            .u64_arr => |arr| for (0..@min(16, arr.len)) |i| { ple.offsets[i] = arr[i]; },
            else => {},
        };
        if (gf.getKv("qwen4exp.ple.head_vocab_sizes")) |vkv| switch (vkv) {
            .u64_arr => |arr| for (0..@min(16, arr.len)) |i| { ple.vocabs[i] = arr[i]; },
            else => {},
        };
        const ple_raw = try a.alloc(u8, HC_DIM * HIDDEN * 2);
        defer a.free(ple_raw);
        ple.ple_key = try a.alloc(f32, HC_DIM * HIDDEN);
        ple.ple_value = try a.alloc(f32, HIDDEN * HIDDEN);
        try gf.readRowsF32(gf.findTensor("blk.1.ple_key.weight").?, 0, HC_DIM, ple_raw, ple.ple_key);
        try gf.readRowsF32(gf.findTensor("blk.1.ple_value.weight").?, 0, HIDDEN, ple_raw, ple.ple_value);
        try gf.readRowsF32(gf.findTensor("blk.1.ple_norm_key.weight").?, 0, 1, ple_raw, &ple.norm_key);
        try gf.readRowsF32(gf.findTensor("blk.1.ple_norm_query.weight").?, 0, 1, ple_raw, &ple.norm_query);
        try gf.readRowsF32(gf.findTensor("blk.1.ple_norm_conv.weight").?, 0, 1, ple_raw, &ple.norm_conv);
        try gf.readRowsF32(gf.findTensor("blk.1.ple_conv1d.weight").?, 0, HC_DIM, ple_raw, &ple.conv_w);

        if (engram_path) |ep| {
            if (xfmt.isXdnaFile(ep)) {
                var xf = try xfmt.XdnaFile.openMmap(a, ep);
                errdefer xf.close();
                const tv = xf.findTensor("per_layer_token_embd.weight") orelse return error.TensorNotFound;
                const dt = try tv.entry.dtypeEnum();
                ple.engram_xdna_is_q4 = switch (dt) {
                    .q4_g32_row => true,
                    .q8_0 => false,
                    else => return error.UnsupportedDType,
                };
                ple.engram_xdna_data = tv.data;
                ple.engram_xdna = xf;
            } else {
                ple.engram_gf = try gguf.GgufFile.open(a, ep);
                ple.engram_ti = ple.engram_gf.?.findTensor("per_layer_token_embd.weight");
            }
        }
    }

    // 3. Stream & repack all 40 layers (parallel 8T quantization of routed experts!)
    printf("Loading Qwen4-35B-A3B (40L, 256 exp/L, Universal Single-PDI + CPU-RAM Engram)...\n", .{});
    const layers = try a.alloc(Qwen4Layer, N_LAYERS);
    var loaded_layers: usize = 0;
    defer {
        for (layers[0..loaded_layers]) |*lw| lw.deinit(a);
        a.free(layers);
    }

    const raw_scratch = try a.alloc(u8, 256 * 2048 * 4); // 2 MB scratch for small tensors
    defer a.free(raw_scratch);
    const exp_raw_buf = try a.alloc(u8, 256 * 1024 * 1024); // 256 MB reusable buffer for reading 3D expert slabs
    defer a.free(exp_raw_buf);
    const f32_tile = try a.alloc(f32, 16384);
    defer a.free(f32_tile);

    const hc_down_bytes = (HC_DIM / 32) * 34 * (HC_LR + HC);
    const hc_up_bytes = (HC_LR / 32) * 34 * HC_DIM;
    const ba_bytes = (HIDDEN / 32) * 34 * 64;
    const shexp_down_bytes = (EXP_FF / 32) * 34 * HIDDEN;
    var nb: [128]u8 = undefined;

    for (0..N_LAYERS) |l| {
        const is_full = ((l + 1) % 4 == 0);
        var lw = Qwen4Layer{
            .is_full = is_full,
            .hc_attn_norm = undefined,
            .hc_attn_down_q8 = try a.alloc(u8, hc_down_bytes),
            .hc_attn_up_q8 = try a.alloc(u8, hc_up_bytes),
            .hc_ffn_norm = undefined,
            .hc_ffn_down_q8 = try a.alloc(u8, hc_down_bytes),
            .hc_ffn_up_q8 = try a.alloc(u8, hc_up_bytes),
            .bo_qkv = undefined,
            .bo_out = undefined,
            .router_w = try a.alloc(f32, N_EXP * HIDDEN),
            .shexp_gate_inp = undefined,
            .shexp_down_q8 = try a.alloc(u8, shexp_down_bytes),
            .bo_exp_gu = try ctx.allocBuffer((N_EXP + 1) * 2 * EXP_SLAB_BYTES),
            .bo_exp_dn = try ctx.allocBuffer(N_EXP * EXP_SLAB_BYTES),
        };

        // Hyper-Connections
        try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_norm.weight", .{l}) catch unreachable).?, 0, 1, raw_scratch, &lw.hc_attn_norm);
        try readRawTensor(&gf, std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_down_inject.weight", .{l}) catch unreachable, lw.hc_attn_down_q8);
        try readRawTensor(&gf, std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_up.weight", .{l}) catch unreachable, lw.hc_attn_up_q8);
        try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_norm.weight", .{l}) catch unreachable).?, 0, 1, raw_scratch, &lw.hc_ffn_norm);
        try readRawTensor(&gf, std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_down_inject.weight", .{l}) catch unreachable, lw.hc_ffn_down_q8);
        try readRawTensor(&gf, std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_up.weight", .{l}) catch unreachable, lw.hc_ffn_up_q8);

        if (is_full) {
            // Full-Attention Q(8192)+K(512)+V(512) = 9216 x 2048 persistent NPU BO
            lw.bo_qkv = try ctx.allocBuffer(iron.matrixBytes(9216, 2048));
            const qb = iron.matrixBytes(8192, 2048);
            const kb = iron.matrixBytes(512, 2048);
            try packGgufRowsToIron(&gf, gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_q.weight", .{l}) catch unreachable).?, 0, 8192, 2048, 8, raw_scratch, f32_tile, lw.bo_qkv.bytes()[0..qb]);
            try packGgufRowsToIron(&gf, gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_k.weight", .{l}) catch unreachable).?, 0, 512, 2048, 8, raw_scratch, f32_tile, lw.bo_qkv.bytes()[qb .. qb + kb]);
            try packGgufRowsToIron(&gf, gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_v.weight", .{l}) catch unreachable).?, 0, 512, 2048, 8, raw_scratch, f32_tile, lw.bo_qkv.bytes()[qb + kb ..]);
            try lw.bo_qkv.flush();

            lw.bo_out = try ctx.allocBuffer(iron.matrixBytes(2048, 4096));
            try packGgufRowsToIron(&gf, gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_output.weight", .{l}) catch unreachable).?, 0, 2048, 4096, 4, raw_scratch, f32_tile, lw.bo_out.bytes());
            try lw.bo_out.flush();

            try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_q_norm.weight", .{l}) catch unreachable).?, 0, 1, raw_scratch, &lw.q_norm);
            try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_k_norm.weight", .{l}) catch unreachable).?, 0, 1, raw_scratch, &lw.k_norm);
        } else {
            // GDN QKVZ 12288 x 2048 persistent NPU BO
            lw.bo_qkv = try ctx.allocBuffer(iron.matrixBytes(12288, 2048));
            try packGgufRowsToIron(&gf, gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.attn_qkv_gate.weight", .{l}) catch unreachable).?, 0, 12288, 2048, 8, raw_scratch, f32_tile, lw.bo_qkv.bytes());
            try lw.bo_qkv.flush();

            lw.bo_out = try ctx.allocBuffer(iron.matrixBytes(2048, 4096));
            try packGgufRowsToIron(&gf, gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ssm_out.weight", .{l}) catch unreachable).?, 0, 2048, 4096, 4, raw_scratch, f32_tile, lw.bo_out.bytes());
            try lw.bo_out.flush();

            lw.ssm_ba_q8 = try a.alloc(u8, ba_bytes);
            try readRawTensor(&gf, std.fmt.bufPrint(&nb, "blk.{d}.ssm_beta_alpha.weight", .{l}) catch unreachable, lw.ssm_ba_q8);
            lw.ssm_conv_w = try a.alloc(f32, 4 * 8192);
            try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ssm_conv1d.weight", .{l}) catch unreachable).?, 0, 8192, raw_scratch, lw.ssm_conv_w);
            try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ssm_dt.bias", .{l}) catch unreachable).?, 0, 1, raw_scratch, &lw.ssm_dt);
            try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ssm_a", .{l}) catch unreachable).?, 0, 1, raw_scratch, &lw.ssm_a);
            try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ssm_norm.weight", .{l}) catch unreachable).?, 0, 1, raw_scratch, &lw.ssm_norm);
        }

        // MoE Router + Zero-Copy Persistent HRX Expert Banks (256 routed + slot 256 shared!)
        try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp.weight", .{l}) catch unreachable).?, 0, N_EXP, raw_scratch, lw.router_w);
        try gf.readRowsF32(gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}) catch unreachable).?, 0, 1, raw_scratch, &lw.shexp_gate_inp);
        const sh_base = N_EXP * 2 * EXP_SLAB_BYTES;
        try packGgufRowsToIron(&gf, gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_shexp.weight", .{l}) catch unreachable).?, 0, EXP_FF, HIDDEN, 8, raw_scratch, f32_tile, lw.bo_exp_gu.bytes()[sh_base .. sh_base + EXP_SLAB_BYTES]);
        try packGgufRowsToIron(&gf, gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_up_shexp.weight", .{l}) catch unreachable).?, 0, EXP_FF, HIDDEN, 8, raw_scratch, f32_tile, lw.bo_exp_gu.bytes()[sh_base + EXP_SLAB_BYTES .. sh_base + 2 * EXP_SLAB_BYTES]);
        try readRawTensor(&gf, std.fmt.bufPrint(&nb, "blk.{d}.ffn_down_shexp.weight", .{l}) catch unreachable, lw.shexp_down_q8);

        // Routed Experts: bulk-read raw + parallel 8T IRON INT4 directly into persistent HRX BOs (flushed ONCE!)
        {
            const tg = gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_exps.weight", .{l}) catch unreachable).?;
            const sz = (try tg.ggml_type.rowBytes(HIDDEN)) * EXP_FF * N_EXP;
            try gf.reader.seekTo(tg.data_offset);
            try gf.reader.readExact(exp_raw_buf[0..sz]);
            try quantizeExpertsStrided(&pool, tg.ggml_type, exp_raw_buf[0..sz], EXP_FF, HIDDEN, 8, lw.bo_exp_gu.bytes(), 2 * EXP_SLAB_BYTES, 0);
        }
        {
            const tu = gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_up_exps.weight", .{l}) catch unreachable).?;
            const sz = (try tu.ggml_type.rowBytes(HIDDEN)) * EXP_FF * N_EXP;
            try gf.reader.seekTo(tu.data_offset);
            try gf.reader.readExact(exp_raw_buf[0..sz]);
            try quantizeExpertsStrided(&pool, tu.ggml_type, exp_raw_buf[0..sz], EXP_FF, HIDDEN, 8, lw.bo_exp_gu.bytes(), 2 * EXP_SLAB_BYTES, EXP_SLAB_BYTES);
        }
        try lw.bo_exp_gu.flush();
        {
            const td = gf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.ffn_down_exps.weight", .{l}) catch unreachable).?;
            const sz = (try td.ggml_type.rowBytes(EXP_FF)) * HIDDEN * N_EXP;
            try gf.reader.seekTo(td.data_offset);
            try gf.reader.readExact(exp_raw_buf[0..sz]);
            try quantizeExpertsStrided(&pool, td.ggml_type, exp_raw_buf[0..sz], HIDDEN, EXP_FF, 32, lw.bo_exp_dn.bytes(), EXP_SLAB_BYTES, 0);
        }
        try lw.bo_exp_dn.flush();

        layers[l] = lw;
        loaded_layers += 1;
        if ((l + 1) % 10 == 0) {
            printf("  packed {d}/40 layers ({d:.1} s)...\n", .{ l + 1, (nowUs(freq) - t_load0) / 1_000_000.0 });
        }
    }

    // 4. Final output Hyper-Connection mixer + 21-chunk LM head (248,320 x 2048 -> 21 x 12288 on NPU!)
    var out_hc_norm: [HC_DIM]f32 = undefined;
    try gf.readRowsF32(gf.findTensor("output_hc_norm.weight").?, 0, 1, raw_scratch, &out_hc_norm);
    const out_hc_down_q8 = try a.alloc(u8, (HC_DIM / 32) * 34 * HC_LR);
    defer a.free(out_hc_down_q8);
    const out_hc_up_q8 = try a.alloc(u8, hc_up_bytes);
    defer a.free(out_hc_up_q8);
    try readRawTensor(&gf, "output_hc_down.weight", out_hc_down_q8);
    try readRawTensor(&gf, "output_hc_up.weight", out_hc_up_q8);

    const embd_ti = gf.findTensor("token_embd.weight").?;
    const lm_ti = gf.findTensor("output.weight").?;
    const LM_CHUNK: usize = 12288;
    const n_lm_chunks = (vocab_size + LM_CHUNK - 1) / LM_CHUNK; // 21 chunks
    const lm_bos = try a.alloc(hrx.Buffer, n_lm_chunks);
    var lm_loaded: usize = 0;
    defer {
        for (lm_bos[0..lm_loaded]) |*b| b.deinit();
        a.free(lm_bos);
    }
    const lm_chunk_bytes = iron.matrixBytes(LM_CHUNK, HIDDEN);
    for (0..n_lm_chunks) |c| {
        lm_bos[c] = try ctx.allocBuffer(lm_chunk_bytes);
        const r0 = c * LM_CHUNK;
        const n_real = @min(LM_CHUNK, vocab_size - r0);
        if (n_real < LM_CHUNK) iron.fillConstantTiles(lm_bos[c].bytes(), LM_CHUNK, HIDDEN, 8, 0, 0.0);
        try packGgufRowsToIron(&gf, lm_ti, r0, n_real, HIDDEN, 8, raw_scratch, f32_tile, lm_bos[c].bytes());
        try lm_bos[c].flush();
        lm_loaded += 1;
    }

    const moe_npu_count: usize = readEnvUsize("ZIG_XDNA_MOE_NPU", 0);
    const out_on_cpu: bool = readEnvUsize("ZIG_XDNA_OUT_CPU", 1) != 0;
    const load_s = (nowUs(freq) - t_load0) / 1_000_000.0;
    printf("Loaded Qwen4-35B-A3B (40L, 256 exp/L, {d} LM chunks, Engram={s}, MoE_NPU={d}/9, Out={s}, T={d}) in {d:.2} s\n", .{
        n_lm_chunks, if (ple.engram_xdna != null) (if (ple.engram_xdna_is_q4) "XDNA-Q4_G32" else "XDNA-Q8_0") else if (ple.engram_gf != null) "GGUF-Q8_0" else "OFF", moe_npu_count,
        if (out_on_cpu) "CPU" else "NPU", n_threads, load_s,
    });

    // 5. Allocate coalesced reusable NPU IO BOs (1 flush/invalidate per MoE phase instead of 25!)
    var bo_b1 = try ctx.allocBuffer(B_SLOT_I32 * 4);
    defer bo_b1.deinit();
    const b_dn_stride: usize = B_SLOT_I32 * 4;
    var bo_b_dn_all = try ctx.allocBuffer(TOP_K * b_dn_stride);
    defer bo_b_dn_all.deinit();

    var bo_c12k = try ctx.allocBuffer(((12288 / 8) * C_SLOT_BF16) * 2);
    defer bo_c12k.deinit();
    var bo_c9k = try ctx.allocBuffer(((9216 / 8) * C_SLOT_BF16) * 2);
    defer bo_c9k.deinit();
    var bo_c4k = try ctx.allocBuffer(((2048 / 4) * C_SLOT_BF16) * 2);
    defer bo_c4k.deinit();

    const c_sgu_stride: usize = ((1024 / 8) * C_SLOT_BF16) * 2;
    var bo_c_sgu_all = try ctx.allocBuffer((TOP_K + 1) * c_sgu_stride);
    defer bo_c_sgu_all.deinit();

    const c_sdn_stride: usize = ((2048 / 32) * C_SLOT_BF16) * 2;
    var bo_c_sdn_all = try ctx.allocBuffer(TOP_K * c_sdn_stride);
    defer bo_c_sdn_all.deinit();

    const lm_c_bos = try a.alloc(hrx.Buffer, n_lm_chunks);
    for (0..n_lm_chunks) |c| lm_c_bos[c] = try ctx.allocBuffer(((LM_CHUNK / 8) * C_SLOT_BF16) * 2);
    defer {
        for (lm_c_bos) |*b| b.deinit();
        a.free(lm_c_bos);
    }

    // 30 GDN recurrent states + 10 Full-Attn KV caches
    const max_ctx: usize = 512;
    const gdn_states = try a.alloc(f32, 30 * 32 * 128 * 128);
    defer a.free(gdn_states);
    @memset(gdn_states, 0.0);
    const gdn_convs = try a.alloc(f32, 30 * 3 * 8192);
    defer a.free(gdn_convs);
    @memset(gdn_convs, 0.0);

    const kv_k = try a.alloc(f32, 10 * max_ctx * 2 * 256);
    defer a.free(kv_k);
    const kv_v = try a.alloc(f32, 10 * max_ctx * 2 * 256);
    defer a.free(kv_v);
    const scores = try a.alloc(f32, max_ctx);
    defer a.free(scores);

    // Per-step scratch buffers
    var emb_tok: [HIDDEN]f32 = undefined;
    var res_hc: [HC_DIM]f32 = undefined;
    var cur: [HIDDEN]f32 = undefined;
    var inj: [HC]f32 = undefined;
    var qkvz: [12288]f32 = undefined;
    var fqkv: [9216]f32 = undefined;
    var mix_out4k: [4096]f32 = undefined;
    var block_out: [HIDDEN]f32 = undefined;
    var mgu_out: [9216]f32 = undefined;
    var moe_mid8: [8 * EXP_FF]f32 = undefined;
    var shexp_mid: [EXP_FF]f32 = undefined;
    var mdown_out: [16384]f32 = undefined;
    const logits_buf = try a.alloc(f32, LM_CHUNK);
    defer a.free(logits_buf);

    // 6. Tokenize prompt
    const prompt_ids = try tok.encodeQwenChat(prompt, no_think);
    defer a.free(prompt_ids);
    printf("Prompt ({d} tokens, no_think={s}): \"{s}\"\n---\n", .{
        prompt_ids.len, if (no_think) "true" else "false", prompt,
    });

    const ProfileStats = struct {
        ple_us: f64 = 0,
        hc_us: f64 = 0,
        npu_dense_us: f64 = 0,
        gdn_attn_us: f64 = 0,
        router_us: f64 = 0,
        stage_copy_us: f64 = 0,
        stage_flush_us: f64 = 0,
        npu_moe_us: f64 = 0,
        shexp_comb_us: f64 = 0,
        lm_us: f64 = 0,
        tokens: usize = 0,
    };

    const stepForward = struct {
        fn run(
            gf_p: *gguf.GgufFile,
            embd_t: gguf.TensorInfo,
            raw_s: []u8,
            ctx_p: *const hrx.Context,
            pool_p: *q4.ThreadPool,
            ple_p: *PleState,
            layers_p: []Qwen4Layer,
            ohc_norm: *const [HC_DIM]f32,
            ohc_down: []const u8,
            ohc_up: []const u8,
            lm_bos_p: []hrx.Buffer,
            lm_c_p: []hrx.Buffer,
            e_9216: *const hrx.Executable,
            e_sgu: *const hrx.Executable,
            e_sdn: *const hrx.Executable,
            e_12288: *const hrx.Executable,
            e_out4k: *const hrx.Executable,
            b1: *hrx.Buffer,
            b_dn_all: *hrx.Buffer,
            c12k: *hrx.Buffer,
            c9k: *hrx.Buffer,
            c4k: *hrx.Buffer,
            c_sgu_all: *hrx.Buffer,
            c_sdn_all: *hrx.Buffer,
            g_states: []f32,
            g_convs: []f32,
            kk: []f32,
            kv: []f32,
            sc: []f32,
            emb_v: *[HIDDEN]f32,
            rhc: *[HC_DIM]f32,
            cur_v: *[HIDDEN]f32,
            inj_v: *[HC]f32,
            qkvz_v: *[12288]f32,
            fqkv_v: *[9216]f32,
            mo4k: *[4096]f32,
            bout: *[HIDDEN]f32,
            mgu: *[9216]f32,
            mm8: *[8 * EXP_FF]f32,
            smid: *[EXP_FF]f32,
            md8: *[16384]f32,
            lbuf: []f32,
            tok_id: u32,
            pos: usize,
            vocab_n: usize,
            r_theta: f32,
            n_rot_p: usize,
            eps: f32,
            compute_logits: bool,
            moe_npu_n: usize,
            out_cpu: bool,
            prof: ?*ProfileStats,
            freq_p: i64,
        ) !u32 {
            var ts: f64 = 0;
            // 1. Token embedding -> replicate across 4 HC streams
            try gf_p.readRowsF32(embd_t, tok_id, 1, raw_s, emb_v);
            for (0..HC) |c| @memcpy(rhc[c * HIDDEN .. (c + 1) * HIDDEN], emb_v);

            var gdn_idx: usize = 0;
            var full_idx: usize = 0;

            for (layers_p, 0..) |*lw, l| {
                // Engram / PLE at blk.1
                if (l == ple_p.layer_idx) {
                    if (prof != null) ts = nowUs(freq_p);
                    try ple_p.apply(pool_p, tok_id, rhc, eps);
                    if (prof) |p| p.ple_us += nowUs(freq_p) - ts;
                }

                // --- Pre-Attention Hyper-Connection mix ---
                if (prof != null) ts = nowUs(freq_p);
                hcMixQ8(pool_p, rhc, &lw.hc_attn_norm, lw.hc_attn_down_q8, lw.hc_attn_up_q8, eps, cur_v, inj_v);
                if (prof) |p| p.hc_us += nowUs(freq_p) - ts;

                if (lw.is_full) {
                    // Full Attention Q(8192)+K(512)+V(512) on NPU (9216 x 2048)
                    if (prof != null) ts = nowUs(freq_p);
                    fillUnivB(b1, 2048, 8, 9216, cur_v);
                    try b1.flush();
                    const r = [3]hrx.BufferRef{ lw.bo_qkv.ref(), b1.ref(), c9k.ref() };
                    try ctx_p.recordDispatch(e_9216, &r);
                    try ctx_p.synchronize();
                    try c9k.invalidate();
                    unpackUnivC(c9k, 9216, 8, fqkv_v);
                    if (prof) |p| p.npu_dense_us += nowUs(freq_p) - ts;

                    if (prof != null) ts = nowUs(freq_p);
                    // De-interleave Q (16 heads x 256) and Gate (16 heads x 256) from fqkv_v[0..8192]
                    var q_buf: [4096]f32 = undefined;
                    var g_buf: [4096]f32 = undefined;
                    for (0..16) |h| {
                        @memcpy(q_buf[h * 256 .. (h + 1) * 256], fqkv_v[h * 512 .. h * 512 + 256]);
                        @memcpy(g_buf[h * 256 .. (h + 1) * 256], fqkv_v[h * 512 + 256 .. (h + 1) * 512]);
                        q4.rmsNorm(q_buf[h * 256 .. (h + 1) * 256], q_buf[h * 256 .. (h + 1) * 256], &lw.q_norm, eps);
                    }
                    const k_vec = fqkv_v[8192..8704];
                    const v_vec = fqkv_v[8704..9216];
                    for (0..2) |h| q4.rmsNorm(k_vec[h * 256 .. (h + 1) * 256], k_vec[h * 256 .. (h + 1) * 256], &lw.k_norm, eps);

                    // Partial IMRoPE (64 dims)
                    applyPartialRope(&q_buf, 16, 256, n_rot_p, pos, r_theta);
                    applyPartialRope(k_vec, 2, 256, n_rot_p, pos, r_theta);

                    const kv_stride = max_ctx * 512;
                    const lkk = kk[full_idx * kv_stride .. (full_idx + 1) * kv_stride];
                    const lkv = kv[full_idx * kv_stride .. (full_idx + 1) * kv_stride];
                    @memcpy(lkk[pos * 512 .. (pos + 1) * 512], k_vec);
                    @memcpy(lkv[pos * 512 .. (pos + 1) * 512], v_vec);

                    const seq_len = pos + 1;
                    const inv_s: f32 = 1.0 / @sqrt(@as(f32, 256.0));
                    for (0..16) |h| {
                        const kvh = h >> 3;
                        const qh = q_buf[h * 256 .. (h + 1) * 256];
                        const oh = mo4k[h * 256 .. (h + 1) * 256];
                        var max_s: f32 = -std.math.inf(f32);
                        for (0..seq_len) |t| {
                            const kt = lkk[t * 512 + kvh * 256 .. t * 512 + (kvh + 1) * 256];
                            const s = q4.dotF32(qh, kt) * inv_s;
                            sc[t] = s;
                            if (s > max_s) max_s = s;
                        }
                        var sum_e: f32 = 0.0;
                        for (0..seq_len) |t| {
                            const e = @exp(sc[t] - max_s);
                            sc[t] = e;
                            sum_e += e;
                        }
                        const inv_se = 1.0 / sum_e;
                        @memset(oh, 0.0);
                        for (0..seq_len) |t| {
                            const p: V8 = @splat(sc[t] * inv_se);
                            const vt = lkv[t * 512 + kvh * 256 .. t * 512 + (kvh + 1) * 256];
                            var i: usize = 0;
                            while (i < 256) : (i += 8) {
                                const cv: V8 = oh[i..][0..8].*;
                                const vv: V8 = vt[i..][0..8].*;
                                oh[i..][0..8].* = @mulAdd(V8, p, vv, cv);
                            }
                        }
                        const gh = g_buf[h * 256 .. (h + 1) * 256];
                        var gi: usize = 0;
                        while (gi < 256) : (gi += 16) {
                            const ov: V16 = oh[gi..][0..16].*;
                            const gv: V16 = gh[gi..][0..16].*;
                            oh[gi..][0..16].* = ov * q4.fastSigmoidV16(gv);
                        }
                    }
                    full_idx += 1;
                    if (prof) |p| p.gdn_attn_us += nowUs(freq_p) - ts;
                } else {
                    // GDN QKVZ (12288 x 2048) on NPU (single KMD sync!)
                    if (prof != null) ts = nowUs(freq_p);
                    fillUnivB(b1, 2048, 8, 12288, cur_v);
                    try b1.flush();
                    const r = [3]hrx.BufferRef{ lw.bo_qkv.ref(), b1.ref(), c12k.ref() };
                    try ctx_p.recordDispatch(e_12288, &r);
                    try ctx_p.synchronize();
                    try c12k.invalidate();
                    unpackUnivC(c12k, 12288, 8, qkvz_v);
                    if (prof) |p| p.npu_dense_us += nowUs(freq_p) - ts;

                    if (prof != null) ts = nowUs(freq_p);
                    // Beta [0..31] & Alpha [32..63] from ssm_beta_alpha Q8_0
                    const ba_rb = (HIDDEN / 32) * 34;
                    var betas: [32]f32 = undefined;
                    var decays: [32]f32 = undefined;
                    for (0..32) |h| {
                        const bv = q4.dotQ8F32(lw.ssm_ba_q8[h * ba_rb .. (h + 1) * ba_rb], cur_v);
                        const av = q4.dotQ8F32(lw.ssm_ba_q8[(32 + h) * ba_rb .. (33 + h) * ba_rb], cur_v);
                        betas[h] = sigmoid(bv);
                        const gate = lw.ssm_a[h] * softplus(av + lw.ssm_dt[h]);
                        decays[h] = @exp(gate);
                    }

                    // Depthwise causal conv1d(k=4) + AVX-512 SiLU on qkv[0..8192]
                    const chist = g_convs[gdn_idx * 3 * 8192 .. (gdn_idx + 1) * 3 * 8192];
                    var c_i: usize = 0;
                    while (c_i < 8192) : (c_i += 16) {
                        var acc_arr: [16]f32 = undefined;
                        inline for (0..16) |k| {
                            const c = c_i + k;
                            const h0 = chist[c];
                            const h1 = chist[8192 + c];
                            const h2 = chist[2 * 8192 + c];
                            const x0 = qkvz_v[c];
                            const w = lw.ssm_conv_w[c * 4 .. c * 4 + 4];
                            acc_arr[k] = h0 * w[0] + h1 * w[1] + h2 * w[2] + x0 * w[3];
                            chist[c] = h1;
                            chist[8192 + c] = h2;
                            chist[2 * 8192 + c] = x0;
                        }
                        const av16: V16 = acc_arr;
                        qkvz_v[c_i..][0..16].* = av16 * q4.fastSigmoidV16(av16);
                    }

                    // L2-norm Q (16 x 128) & K (16 x 128), scale Q by 1/sqrt(128)
                    const q_ptr = qkvz_v[0..2048];
                    const k_ptr = qkvz_v[2048..4096];
                    const v_ptr = qkvz_v[4096..8192];
                    const z_ptr = qkvz_v[8192..12288];
                    const inv_sq128: f32 = 1.0 / @sqrt(@as(f32, 128.0));
                    for (0..16) |h| {
                        const qh = q_ptr[h * 128 .. (h + 1) * 128];
                        const kh = k_ptr[h * 128 .. (h + 1) * 128];
                        l2NormInPlace(qh, eps);
                        l2NormInPlace(kh, eps);
                        for (qh) |*v| v.* *= inv_sq128;
                    }

                    // Parallel 32-head Delta Rule + sigmoid-gated RMSNorm on 8T pool!
                    // NOTE: llama.cpp converter (_LinearAttentionVReorderBase) reorders V heads to
                    // tiled order [K0..K15, K0..K15], so V head `h` pairs with Q/K head `h & 15`!
                    const st = g_states[gdn_idx * 32 * 128 * 128 .. (gdn_idx + 1) * 32 * 128 * 128];
                    const GdnCtx = struct {
                        q_p: []const f32,
                        k_p: []const f32,
                        v_p: []const f32,
                        z_p: []const f32,
                        st_p: []f32,
                        mo_p: []f32,
                        dec_p: *const [32]f32,
                        bet_p: *const [32]f32,
                        snorm_p: *const [128]f32,
                        eps_p: f32,
                        fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (h0..h1) |h| {
                                const qkh = h & 15;
                                const qh = c.q_p[qkh * 128 .. (qkh + 1) * 128];
                                const kh = c.k_p[qkh * 128 .. (qkh + 1) * 128];
                                const vh = c.v_p[h * 128 .. (h + 1) * 128];
                                const zh = c.z_p[h * 128 .. (h + 1) * 128];
                                const oh = c.mo_p[h * 128 .. (h + 1) * 128];
                                const Sh = c.st_p[h * 128 * 128 .. (h + 1) * 128 * 128];
                                const dec_v: V16 = @splat(c.dec_p[h]);
                                const beta = c.bet_p[h];

                                for (0..128) |rv| {
                                    const row = Sh[rv * 128 .. (rv + 1) * 128];
                                    var pred_v: V16 = @splat(0.0);
                                    var i: usize = 0;
                                    while (i < 128) : (i += 16) {
                                        const sv: V16 = row[i..][0..16].*;
                                        const k_vec16: V16 = kh[i..][0..16].*;
                                        const sc_s = sv * dec_v;
                                        row[i..][0..16].* = sc_s;
                                        pred_v = @mulAdd(V16, sc_s, k_vec16, pred_v);
                                    }
                                    const delta_v: V16 = @splat(beta * (vh[rv] - @reduce(.Add, pred_v)));
                                    var ov_v: V16 = @splat(0.0);
                                    i = 0;
                                    while (i < 128) : (i += 16) {
                                        const sv: V16 = row[i..][0..16].*;
                                        const k_vec16: V16 = kh[i..][0..16].*;
                                        const qv_v: V16 = qh[i..][0..16].*;
                                        const upd = @mulAdd(V16, delta_v, k_vec16, sv);
                                        row[i..][0..16].* = upd;
                                        ov_v = @mulAdd(V16, upd, qv_v, ov_v);
                                    }
                                    oh[rv] = @reduce(.Add, ov_v);
                                }
                                q4.rmsNorm(oh, oh, c.snorm_p, c.eps_p);
                                var zi: usize = 0;
                                while (zi < 128) : (zi += 16) {
                                    const ov: V16 = oh[zi..][0..16].*;
                                    const zv: V16 = zh[zi..][0..16].*;
                                    oh[zi..][0..16].* = ov * q4.fastSigmoidV16(zv);
                                }
                            }
                        }
                    };
                    const gctx = GdnCtx{
                        .q_p = q_ptr, .k_p = k_ptr, .v_p = v_ptr, .z_p = z_ptr,
                        .st_p = st, .mo_p = mo4k, .dec_p = &decays, .bet_p = &betas,
                        .snorm_p = &lw.ssm_norm, .eps_p = eps,
                    };
                    pool_p.parallelForStep(32, 1, GdnCtx.run, @ptrCast(&gctx));
                    gdn_idx += 1;
                    if (prof) |p| p.gdn_attn_us += nowUs(freq_p) - ts;
                }

                // Output projection (`ssm_out` or `attn_output`: 2048 x 4096) on NPU or AVX-512!
                if (prof != null) ts = nowUs(freq_p);
                if (!out_cpu) {
                    fillUnivB(b1, 4096, 4, 2048, mo4k);
                    try b1.flush();
                    const rout = [3]hrx.BufferRef{ lw.bo_out.ref(), b1.ref(), c4k.ref() };
                    try ctx_p.recordDispatch(e_out4k, &rout);
                    try ctx_p.synchronize();
                    try c4k.invalidate();
                    unpackUnivC(c4k, 2048, 4, bout);
                } else {
                    var xe4k: [2048]f32 = undefined;
                    var xo4k: [2048]f32 = undefined;
                    q4.splitEvenOdd(mo4k, &xe4k, &xo4k);
                    const OutCpuCtx = struct {
                        bo_bytes: []const u8,
                        xe: *const [2048]f32,
                        xo: *const [2048]f32,
                        out_p: *[HIDDEN]f32,
                        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            const t_bytes = iron.tileBytes(4, 4096);
                            for (t0..t1) |t| {
                                var to: [4]f32 = undefined;
                                q4.ironTileMatvecAvx512(c.bo_bytes[t * t_bytes .. (t + 1) * t_bytes], c.xe, c.xo, 4, 4096, &to);
                                @memcpy(c.out_p[t * 4 .. (t + 1) * 4], &to);
                            }
                        }
                    };
                    const octx = OutCpuCtx{ .bo_bytes = lw.bo_out.bytes(), .xe = &xe4k, .xo = &xo4k, .out_p = bout };
                    pool_p.parallelFor(2048 / 4, OutCpuCtx.run, @ptrCast(&octx));
                }
                if (prof) |p| p.npu_dense_us += nowUs(freq_p) - ts;

                // Post-Attention Hyper-Connection combine + Pre-FFN Hyper-Connection mix
                if (prof != null) ts = nowUs(freq_p);
                hcCombine(rhc, bout, inj_v.*);
                hcMixQ8(pool_p, rhc, &lw.hc_ffn_norm, lw.hc_ffn_down_q8, lw.hc_ffn_up_q8, eps, cur_v, inj_v);
                if (prof) |p| p.hc_us += nowUs(freq_p) - ts;

                // Parallel 8T Router top-8 over 256 experts
                if (prof != null) ts = nowUs(freq_p);
                var top_idx: [TOP_K]u16 = undefined;
                var top_w: [TOP_K]f32 = undefined;
                {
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
                    const rctx = RCtx{ .x = cur_v, .rw = lw.router_w, .out = &logits256 };
                    pool_p.parallelFor(N_EXP, RCtx.run, @ptrCast(&rctx));

                    var max_v: f32 = -std.math.inf(f32);
                    for (logits256) |v| if (v > max_v) { max_v = v; };
                    var sum_e: f32 = 0.0;
                    for (&logits256) |*v| {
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
                if (prof) |p| p.router_us += nowUs(freq_p) - ts;

                // HETEROGENEOUS ZERO-COPY Gate+Up: `n_gu_npu` experts async on XDNA 2 NPU via stream_flush(),
                // while `9 - n_gu_npu` experts run SIMULTANEOUSLY on 12 Zen 5 AVX-512 cores over the EXACT same IRON INT4 BO!
                if (prof != null) ts = nowUs(freq_p);
                const gu_slab = 2 * EXP_SLAB_BYTES;
                const csgu_s: usize = ((1024 / 8) * C_SLOT_BF16) * 2;
                const n_gu_npu = @min(moe_npu_n, TOP_K + 1);
                var gu_exp_ids: [TOP_K + 1]usize = undefined;
                for (0..TOP_K) |k| gu_exp_ids[k] = top_idx[k];
                gu_exp_ids[TOP_K] = N_EXP; // shared expert slot

                if (n_gu_npu > 0) {
                    fillUnivB(b1, 2048, 8, 1024, cur_v);
                    try b1.flush();
                    for (0..n_gu_npu) |k| {
                        const e = gu_exp_ids[k];
                        const r = [3]hrx.BufferRef{ lw.bo_exp_gu.refSlice(e * gu_slab, gu_slab), b1.ref(), c_sgu_all.refSlice(k * csgu_s, csgu_s) };
                        try ctx_p.recordDispatch(e_sgu, &r);
                        if (k + 1 < n_gu_npu) try ctx_p.recordBarrier();
                    }
                    try ctx_p.flush();
                }

                // Concurrent Zen 5 AVX-512 over remaining `n_gu_npu .. 9` experts!
                const n_gu_cpu = (TOP_K + 1) - n_gu_npu;
                if (n_gu_cpu > 0) {
                    var xe2k: [HIDDEN / 2]f32 = undefined;
                    var xo2k: [HIDDEN / 2]f32 = undefined;
                    q4.splitEvenOdd(cur_v, &xe2k, &xo2k);
                    const GuCpuCtx = struct {
                        bo_bytes: []const u8,
                        eids: [TOP_K + 1]usize,
                        start_k: usize,
                        xe: *const [HIDDEN / 2]f32,
                        xo: *const [HIDDEN / 2]f32,
                        out_all: *[9216]f32,
                        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            const t_bytes = iron.tileBytes(8, HIDDEN);
                            for (t0..t1) |gt| {
                                const rel_k = gt / 128;
                                const lt = gt % 128;
                                const k = c.start_k + rel_k;
                                const e = c.eids[k];
                                const base = e * (2 * EXP_SLAB_BYTES) + lt * t_bytes;
                                var tile_out: [8]f32 = undefined;
                                q4.ironTileMatvecAvx512(c.bo_bytes[base .. base + t_bytes], c.xe, c.xo, 8, HIDDEN, &tile_out);
                                @memcpy(c.out_all[k * 1024 + lt * 8 .. k * 1024 + (lt + 1) * 8], &tile_out);
                            }
                        }
                    };
                    const gctx_cpu = GuCpuCtx{
                        .bo_bytes = lw.bo_exp_gu.bytes(),
                        .eids = gu_exp_ids,
                        .start_k = n_gu_npu,
                        .xe = &xe2k,
                        .xo = &xo2k,
                        .out_all = mgu,
                    };
                    pool_p.parallelFor(n_gu_cpu * 128, GuCpuCtx.run, @ptrCast(&gctx_cpu));
                }

                if (n_gu_npu > 0) {
                    try ctx_p.synchronize();
                    try c_sgu_all.invalidateRange(0, n_gu_npu * csgu_s);
                    for (0..n_gu_npu) |k| {
                        const y_ptr: [*]const u16 = @ptrCast(@alignCast(c_sgu_all.ptr + k * csgu_s));
                        const dst = mgu[k * 1024 .. (k + 1) * 1024];
                        for (0..128) |ch| {
                            for (0..8) |mi| dst[ch * 8 + mi] = iron.bf16ToF32(y_ptr[ch * C_SLOT_BF16 + mi]);
                        }
                    }
                }

                for (0..TOP_K) |k| {
                    const src = mgu[k * 1024 .. (k + 1) * 1024];
                    q4.swiglu(mm8[k * EXP_FF .. (k + 1) * EXP_FF], src[0..EXP_FF], src[EXP_FF..1024]);
                }
                {
                    const src = mgu[TOP_K * 1024 .. (TOP_K + 1) * 1024];
                    q4.swiglu(smid, src[0..EXP_FF], src[EXP_FF..1024]);
                }

                // HETEROGENEOUS ZERO-COPY Routed Down: `n_dn_npu` experts async on XDNA 2 NPU via stream_flush(),
                // while `8 - n_dn_npu` routed experts + `shexp_down` run SIMULTANEOUSLY on 12 Zen 5 AVX-512 cores!
                const bdn_s: usize = B_SLOT_I32 * 4;
                const csdn_s: usize = ((2048 / 32) * C_SLOT_BF16) * 2;
                const n_dn_npu = @min(moe_npu_n, TOP_K);

                if (n_dn_npu > 0) {
                    for (0..n_dn_npu) |k| {
                        const b_i32: [*]i32 = @ptrCast(@alignCast(b_dn_all.ptr + k * bdn_s));
                        b_i32[0] = 512;
                        b_i32[1] = 32;
                        b_i32[2] = (2048 / 32) / 32;
                        const x_u16: [*]u16 = @ptrCast(@alignCast(b_i32 + 16));
                        const src = mm8[k * EXP_FF .. (k + 1) * EXP_FF];
                        for (0..EXP_FF) |j| x_u16[j] = iron.f32ToBf16(src[j]);
                    }
                    try b_dn_all.flushRange(0, n_dn_npu * bdn_s);
                    for (0..n_dn_npu) |k| {
                        const e: usize = top_idx[k];
                        const r = [3]hrx.BufferRef{
                            lw.bo_exp_dn.refSlice(e * EXP_SLAB_BYTES, EXP_SLAB_BYTES),
                            b_dn_all.refSlice(k * bdn_s, bdn_s),
                            c_sdn_all.refSlice(k * csdn_s, csdn_s),
                        };
                        try ctx_p.recordDispatch(e_sdn, &r);
                        if (k + 1 < n_dn_npu) try ctx_p.recordBarrier();
                    }
                    try ctx_p.flush();
                }

                const n_dn_cpu = TOP_K - n_dn_npu;
                if (n_dn_cpu > 0) {
                    var xe_dn: [TOP_K][EXP_FF / 2]f32 = undefined;
                    var xo_dn: [TOP_K][EXP_FF / 2]f32 = undefined;
                    for (n_dn_npu..TOP_K) |k| {
                        q4.splitEvenOdd(mm8[k * EXP_FF .. (k + 1) * EXP_FF], &xe_dn[k], &xo_dn[k]);
                    }
                    const DnCpuCtx = struct {
                        bo_bytes: []const u8,
                        tidx: [TOP_K]u16,
                        start_k: usize,
                        xe: *const [TOP_K][EXP_FF / 2]f32,
                        xo: *const [TOP_K][EXP_FF / 2]f32,
                        out_all: *[16384]f32,
                        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            const t_bytes = iron.tileBytes(32, EXP_FF);
                            for (t0..t1) |gt| {
                                const rel_k = gt / 64;
                                const lt = gt % 64;
                                const k = c.start_k + rel_k;
                                const e: usize = c.tidx[k];
                                const base = e * EXP_SLAB_BYTES + lt * t_bytes;
                                var tile_out: [32]f32 = undefined;
                                q4.ironTileMatvecAvx512(c.bo_bytes[base .. base + t_bytes], &c.xe[k], &c.xo[k], 32, EXP_FF, &tile_out);
                                @memcpy(c.out_all[k * HIDDEN + lt * 32 .. k * HIDDEN + (lt + 1) * 32], &tile_out);
                            }
                        }
                    };
                    const dctx_cpu = DnCpuCtx{
                        .bo_bytes = lw.bo_exp_dn.bytes(),
                        .tidx = top_idx,
                        .start_k = n_dn_npu,
                        .xe = &xe_dn,
                        .xo = &xo_dn,
                        .out_all = md8,
                    };
                    pool_p.parallelFor(n_dn_cpu * 64, DnCpuCtx.run, @ptrCast(&dctx_cpu));
                }

                // Compute shared expert down (`shexp_down`, Q8_0) BEFORE sync so it overlaps with NPU!
                const sh_gate = sigmoid(q4.dotF32(&lw.shexp_gate_inp, cur_v));
                const sh_rb = (EXP_FF / 32) * 34;
                {
                    const ShOnlyCtx = struct {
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
                            while (i < r1) : (i += 1) {
                                c.bout_p[i] = c.sh_g * q4.dotQ8F32(c.sh_q8[i * c.rb .. (i + 1) * c.rb], c.smid_p);
                            }
                        }
                    };
                    const sctx = ShOnlyCtx{
                        .bout_p = bout, .sh_q8 = lw.shexp_down_q8, .smid_p = smid, .sh_g = sh_gate, .rb = sh_rb,
                    };
                    pool_p.parallelFor(HIDDEN, ShOnlyCtx.run, @ptrCast(&sctx));
                }

                if (n_dn_npu > 0) {
                    try ctx_p.synchronize();
                    try c_sdn_all.invalidateRange(0, n_dn_npu * csdn_s);
                    for (0..n_dn_npu) |k| {
                        const y_ptr: [*]const u16 = @ptrCast(@alignCast(c_sdn_all.ptr + k * csdn_s));
                        const dst = md8[k * HIDDEN .. (k + 1) * HIDDEN];
                        for (0..64) |ch| {
                            for (0..32) |mi| dst[ch * 32 + mi] = iron.bf16ToF32(y_ptr[ch * C_SLOT_BF16 + mi]);
                        }
                    }
                }
                if (prof) |p| p.npu_moe_us += nowUs(freq_p) - ts;

                // Weighted accumulate all 8 routed experts + HC combine (AVX-512 V16!)
                if (prof != null) ts = nowUs(freq_p);
                {
                    var i: usize = 0;
                    while (i < HIDDEN) : (i += 16) {
                        var sum: V16 = bout[i..][0..16].*;
                        inline for (0..TOP_K) |k| {
                            const wv: V16 = @splat(top_w[k]);
                            const ev: V16 = md8[k * HIDDEN + i ..][0..16].*;
                            sum = @mulAdd(V16, wv, ev, sum);
                        }
                        bout[i..][0..16].* = sum;
                    }
                }
                hcCombine(rhc, bout, inj_v.*);
                if (prof) |p| p.shexp_comb_us += nowUs(freq_p) - ts;
            }

            if (!compute_logits) return 0;

            if (prof != null) ts = nowUs(freq_p);
            // Final Hyper-Connection head mixer (replaces output_norm in qwen4exp!)
            hcMixQ8(pool_p, rhc, ohc_norm, ohc_down, ohc_up, eps, cur_v, null);

            // ALL 21 LM-head chunks (`248,320 x 2048`) chained in ONE ERT_CMD_CHAIN on XDNA 2 NPU!
            fillUnivB(b1, 2048, 8, LM_CHUNK, cur_v);
            try b1.flush();
            for (0..lm_bos_p.len) |c| {
                const rlm = [3]hrx.BufferRef{ lm_bos_p[c].ref(), b1.ref(), lm_c_p[c].ref() };
                try ctx_p.recordDispatch(e_12288, &rlm);
                if (c + 1 < lm_bos_p.len) try ctx_p.recordBarrier();
            }
            try ctx_p.synchronize();

            var best_id: u32 = 0;
            var best_val: f32 = -std.math.inf(f32);
            for (0..lm_bos_p.len) |c| {
                try lm_c_p[c].invalidate();
                unpackUnivC(&lm_c_p[c], LM_CHUNK, 8, lbuf);
                const r0 = c * LM_CHUNK;
                const n_real = @min(LM_CHUNK, vocab_n - r0);
                for (0..n_real) |i| {
                    if (lbuf[i] > best_val) {
                        best_val = lbuf[i];
                        best_id = @intCast(r0 + i);
                    }
                }
            }
            if (prof) |p| {
                p.lm_us += nowUs(freq_p) - ts;
                p.tokens += 1;
            }
            return best_id;
        }
    }.run;

    // 7. Prefill prompt tokens
    const t_pf0 = nowUs(freq);
    var next_tok: u32 = 0;
    for (prompt_ids, 0..) |pid, pos| {
        const is_last = (pos + 1 == prompt_ids.len);
        next_tok = try stepForward(
            &gf, embd_ti, raw_scratch, ctx, &pool, &ple, layers,
            &out_hc_norm, out_hc_down_q8, out_hc_up_q8, lm_bos, lm_c_bos,
            &exe_9216, &exe_sgu, &exe_sdn, &exe_12288, &exe_out4k,
            &bo_b1, &bo_b_dn_all, &bo_c12k, &bo_c9k, &bo_c4k, &bo_c_sgu_all, &bo_c_sdn_all,
            gdn_states, gdn_convs, kv_k, kv_v, scores,
            &emb_tok, &res_hc, &cur, &inj, &qkvz, &fqkv, &mix_out4k, &block_out, &mgu_out, &moe_mid8, &shexp_mid, &mdown_out, logits_buf,
            pid, pos, vocab_size, rope_theta, n_rot, rms_eps, is_last, moe_npu_count, out_on_cpu, null, freq,
        );
    }
    const ttft_ms = (nowUs(freq) - t_pf0) / 1000.0;

    // 8. Autoregressive decode loop (greedy argmax, streaming real Qwen4-35B-A3B tokens live!)
    var prof = ProfileStats{};
    var generated: usize = 0;
    const t_dec0 = nowUs(freq);
    var pos = prompt_ids.len;
    while (generated < max_new_tokens and pos < max_ctx) : (generated += 1) {
        if (next_tok == tok.eos_id or (tok.im_end_id != null and next_tok == tok.im_end_id.?)) break;
        writeStdout(tok.decodeToken(next_tok));
        next_tok = try stepForward(
            &gf, embd_ti, raw_scratch, ctx, &pool, &ple, layers,
            &out_hc_norm, out_hc_down_q8, out_hc_up_q8, lm_bos, lm_c_bos,
            &exe_9216, &exe_sgu, &exe_sdn, &exe_12288, &exe_out4k,
            &bo_b1, &bo_b_dn_all, &bo_c12k, &bo_c9k, &bo_c4k, &bo_c_sgu_all, &bo_c_sdn_all,
            gdn_states, gdn_convs, kv_k, kv_v, scores,
            &emb_tok, &res_hc, &cur, &inj, &qkvz, &fqkv, &mix_out4k, &block_out, &mgu_out, &moe_mid8, &shexp_mid, &mdown_out, logits_buf,
            next_tok, pos, vocab_size, rope_theta, n_rot, rms_eps, true, moe_npu_count, out_on_cpu, &prof, freq,
        );
        pos += 1;
    }
    const dec_ms = (nowUs(freq) - t_dec0) / 1000.0;
    const dec_tps = if (dec_ms > 0.0) @as(f64, @floatFromInt(generated)) * 1000.0 / dec_ms else 0.0;
    const pf_tps = if (ttft_ms > 0.0) @as(f64, @floatFromInt(prompt_ids.len)) * 1000.0 / ttft_ms else 0.0;

    printf("\n---\n[Qwen4-35B-A3B LIVE XDNA 2 NPU + CPU-RAM Engram] load={d:.2}s | prompt={d} tok (TTFT={d:.1} ms, {d:.2} tok/s) | decode={d} tok ({d:.1} ms, {d:.2} tok/s)\n", .{
        load_s, prompt_ids.len, ttft_ms, pf_tps, generated, dec_ms, dec_tps,
    });
    if (prof.tokens > 0) {
        const d: f64 = @as(f64, @floatFromInt(prof.tokens)) * 1000.0;
        printf("  Per-token ms: Dense={d:.1} | MoE={d:.1} | LM_NPU={d:.1} | HC={d:.1} | GDN+Attn={d:.1} | Router={d:.1} | Comb={d:.1} | Engram={d:.2}\n", .{
            prof.npu_dense_us / d, prof.npu_moe_us / d, prof.lm_us / d,
            prof.hc_us / d, prof.gdn_attn_us / d, prof.router_us / d,
            prof.shexp_comb_us / d, prof.ple_us / d,
        });
    }
}
