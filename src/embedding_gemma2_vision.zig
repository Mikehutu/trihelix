//! `embedding_gemma2_vision` — Pure-Zig Zen 5 AVX-512 VNNI Runtime for `Gemma4VisionModel`
//! (`google/embeddinggemma-2`, 16L ViT, H=768, FF=3072, 12 heads, head_dim=64, 2D axial RoPE,
//! `3x3` spatial pooler, `embed_vision` projection -> `512`-d text space).

const std = @import("std");
const iron = @import("iron_int4.zig");
const q4 = @import("qwen4_ops.zig");
const xfmt = @import("xdna_format.zig");
const eg2 = @import("embedding_gemma2.zig");
const media = @import("media_decode.zig");

const V8 = @Vector(8, f32);

pub const V_HIDDEN: usize = 768;
pub const V_FF: usize = 3072;
pub const V_LAYERS: usize = 16;
pub const V_HEADS: usize = 12;
pub const V_HEAD_DIM: usize = 64;
pub const V_POS_SIZE: usize = 10240;
pub const V_POOL_K: usize = 3;
pub const V_ROPE_THETA: f64 = 100.0;
pub const V_RMS_EPS: f32 = 1e-6;
pub const TEXT_HIDDEN: usize = 512;

pub const VisionLayerWeights = struct {
    q: []const u8,
    k: []const u8,
    v: []const u8,
    o: []const u8,
    gate: []const u8,
    up: []const u8,
    down: []const u8,
    in_norm: []const f32,
    q_norm: []const f32,
    k_norm: []const f32,
    post_attn_norm: []const f32,
    pre_ff_norm: []const f32,
    post_ff_norm: []const f32,
};

pub const VisionWeights = struct {
    in_proj: []const u8, // Planar Q8 [768, 768]
    pos_emb: []const u16, // BF16 [2, 10240, 768]
    emb_proj: []const f32, // F32 [512, 768]
    layers: [V_LAYERS]VisionLayerWeights,

    pub fn tryLoad(xf: *const xfmt.XdnaFile) !?VisionWeights {
        if (xf.findTensor("v.in_proj") == null) return null;

        const in_proj = (try eg2.requireTensor(xf, "v.in_proj")).data;
        const pos_tv = try eg2.requireTensor(xf, "v.pos_emb");
        const expected_pos_bytes = 2 * V_POS_SIZE * V_HIDDEN * 2;
        if (pos_tv.entry.dtype != @intFromEnum(xfmt.DType.bf16) or pos_tv.data.len < expected_pos_bytes) {
            return error.InvalidTensorFormat;
        }
        const pos_ptr: [*]const u16 = @ptrCast(@alignCast(pos_tv.data.ptr));
        const emb_proj = try eg2.requireF32Slice(xf, "v.emb_proj", TEXT_HIDDEN * V_HIDDEN);

        var layers: [V_LAYERS]VisionLayerWeights = undefined;
        for (0..V_LAYERS) |li| {
            var nb: [32]u8 = undefined;
            layers[li] = .{
                .q = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "v{d}.q", .{li}))).data,
                .k = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "v{d}.k", .{li}))).data,
                .v = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "v{d}.v", .{li}))).data,
                .o = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "v{d}.o", .{li}))).data,
                .gate = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "v{d}.gate", .{li}))).data,
                .up = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "v{d}.up", .{li}))).data,
                .down = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "v{d}.down", .{li}))).data,
                .in_norm = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "v{d}.in_norm", .{li}), V_HIDDEN),
                .q_norm = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "v{d}.q_norm", .{li}), V_HEAD_DIM),
                .k_norm = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "v{d}.k_norm", .{li}), V_HEAD_DIM),
                .post_attn_norm = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "v{d}.post_attn_norm", .{li}), V_HIDDEN),
                .pre_ff_norm = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "v{d}.pre_ff_norm", .{li}), V_HIDDEN),
                .post_ff_norm = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "v{d}.post_ff_norm", .{li}), V_HIDDEN),
            };
        }

        return .{
            .in_proj = in_proj,
            .pos_emb = pos_ptr[0 .. 2 * V_POS_SIZE * V_HIDDEN],
            .emb_proj = emb_proj,
            .layers = layers,
        };
    }
};

fn fillAxialRope2D(
    cos_tab: []f32,
    sin_tab: []f32,
    pos_x: []const u32,
    pos_y: []const u32,
) void {
    // 64-d head split into [0..32] (x) and [32..64] (y), each half split into 16 freqs repeated [0..16, 16..32].
    var inv_freq: [16]f64 = undefined;
    for (0..16) |i| {
        inv_freq[i] = 1.0 / std.math.pow(f64, V_ROPE_THETA, @as(f64, @floatFromInt(2 * i)) / 32.0);
    }
    const N = pos_x.len;
    for (0..N) |p| {
        const xf: f64 = @floatFromInt(pos_x[p]);
        const yf: f64 = @floatFromInt(pos_y[p]);
        const crow = cos_tab[p * V_HEAD_DIM .. (p + 1) * V_HEAD_DIM];
        const srow = sin_tab[p * V_HEAD_DIM .. (p + 1) * V_HEAD_DIM];
        for (0..16) |i| {
            const ax = xf * inv_freq[i];
            const cx: f32 = @floatCast(@cos(ax));
            const sx: f32 = @floatCast(@sin(ax));
            crow[i] = cx;
            crow[16 + i] = cx;
            srow[i] = sx;
            srow[16 + i] = sx;

            const ay = yf * inv_freq[i];
            const cy: f32 = @floatCast(@cos(ay));
            const sy: f32 = @floatCast(@sin(ay));
            crow[32 + i] = cy;
            crow[48 + i] = cy;
            srow[32 + i] = sy;
            srow[48 + i] = sy;
        }
    }
}

/// Encode preprocessed image patches `[N_real, 768]` into `embed_vision` soft tokens `[N_soft, 512]`.
pub fn encodePatches(
    a: std.mem.Allocator,
    pool: *q4.ThreadPool,
    vw: *const VisionWeights,
    pre: *const media.PreprocessedImage,
) ![]f32 {
    const N = pre.num_patches;
    if (N == 0) return error.EmptyImagePatches;

    const scaled_px = try a.alloc(f32, N * V_HIDDEN);
    defer a.free(scaled_px);
    for (pre.patches, 0..) |pv, idx| {
        scaled_px[idx] = 2.0 * (pv - 0.5);
    }

    const q_scratch = try a.alloc(i8, N * V_FF);
    defer a.free(q_scratch);
    const dx_scratch = try a.alloc(f32, N * (V_FF / 32));
    defer a.free(dx_scratch);
    const b_scratch = try a.alloc(f32, N * (V_FF / 32));
    defer a.free(b_scratch);
    const refs = try a.alloc(q4.QuantXQ8Ref, N);
    defer a.free(refs);

    const h = try a.alloc(f32, N * V_HIDDEN);
    defer a.free(h);
    eg2.quantizeBatchTokens(V_HIDDEN, scaled_px, N, q_scratch, dx_scratch, b_scratch, refs);
    eg2.matmulPlanarQ8BatchRefs(pool, vw.in_proj, V_HIDDEN, V_HIDDEN, refs, N, h);

    // Add 2D patch position embeddings from [2, 10240, 768] BF16 table
    const x_tab = vw.pos_emb[0 .. V_POS_SIZE * V_HIDDEN];
    const y_tab = vw.pos_emb[V_POS_SIZE * V_HIDDEN .. 2 * V_POS_SIZE * V_HIDDEN];
    for (0..N) |p| {
        const px: usize = @min(@as(usize, pre.pos_x[p]), V_POS_SIZE - 1);
        const py: usize = @min(@as(usize, pre.pos_y[p]), V_POS_SIZE - 1);
        const xr = x_tab[px * V_HIDDEN .. (px + 1) * V_HIDDEN];
        const yr = y_tab[py * V_HIDDEN .. (py + 1) * V_HIDDEN];
        const dst = h[p * V_HIDDEN .. (p + 1) * V_HIDDEN];
        for (0..V_HIDDEN) |d| {
            dst[d] += iron.bf16ToF32(xr[d]) + iron.bf16ToF32(yr[d]);
        }
    }

    const cos_tab = try a.alloc(f32, N * V_HEAD_DIM);
    defer a.free(cos_tab);
    const sin_tab = try a.alloc(f32, N * V_HEAD_DIM);
    defer a.free(sin_tab);
    fillAxialRope2D(cos_tab, sin_tab, pre.pos_x, pre.pos_y);

    const hn = try a.alloc(f32, N * V_HIDDEN);
    defer a.free(hn);
    const q_buf = try a.alloc(f32, N * V_HIDDEN);
    defer a.free(q_buf);
    const k_buf = try a.alloc(f32, N * V_HIDDEN);
    defer a.free(k_buf);
    const v_buf = try a.alloc(f32, N * V_HIDDEN);
    defer a.free(v_buf);
    const attn_out = try a.alloc(f32, N * V_HIDDEN);
    defer a.free(attn_out);
    const proj_tmp = try a.alloc(f32, N * V_HIDDEN);
    defer a.free(proj_tmp);
    const gate_buf = try a.alloc(f32, N * V_FF);
    defer a.free(gate_buf);
    const up_buf = try a.alloc(f32, N * V_FF);
    defer a.free(up_buf);

    for (0..V_LAYERS) |li| {
        const lw = &vw.layers[li];

        for (0..N) |t| {
            eg2.rmsNormMaybeScale(hn[t * V_HIDDEN .. (t + 1) * V_HIDDEN], h[t * V_HIDDEN .. (t + 1) * V_HIDDEN], lw.in_norm, V_RMS_EPS);
        }
        eg2.quantizeBatchTokens(V_HIDDEN, hn, N, q_scratch, dx_scratch, b_scratch, refs);
        eg2.matmulPlanarQ8MultiRefs(3, V_HIDDEN, pool, .{
            .{ .w = lw.q, .M = V_HIDDEN, .out = q_buf },
            .{ .w = lw.k, .M = V_HIDDEN, .out = k_buf },
            .{ .w = lw.v, .M = V_HIDDEN, .out = v_buf },
        }, refs, N);

        for (0..N) |t| {
            const crow = cos_tab[t * V_HEAD_DIM .. (t + 1) * V_HEAD_DIM];
            const srow = sin_tab[t * V_HEAD_DIM .. (t + 1) * V_HEAD_DIM];
            for (0..V_HEADS) |hq| {
                const off = t * V_HIDDEN + hq * V_HEAD_DIM;
                const qv = q_buf[off..][0..V_HEAD_DIM];
                eg2.rmsNormMaybeScale(qv, qv, lw.q_norm, V_RMS_EPS);
                eg2.applySplitHalfRope(qv[0..32], crow[0..32], srow[0..32]);
                eg2.applySplitHalfRope(qv[32..64], crow[32..64], srow[32..64]);

                const kv = k_buf[off..][0..V_HEAD_DIM];
                eg2.rmsNormMaybeScale(kv, kv, lw.k_norm, V_RMS_EPS);
                eg2.applySplitHalfRope(kv[0..32], crow[0..32], srow[0..32]);
                eg2.applySplitHalfRope(kv[32..64], crow[32..64], srow[32..64]);

                const vv = v_buf[off..][0..V_HEAD_DIM];
                eg2.rmsNormMaybeScale(vv, vv, null, V_RMS_EPS);
            }
        }

        const AttnCtx = struct {
            q_buf: []const f32,
            k_buf: []const f32,
            v_buf: []const f32,
            attn_out: []f32,
            N: usize,

            fn run(job0: usize, job1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                var scores_stack: [4096]f32 = undefined;
                const use_heap = c.N > scores_stack.len;
                const scores: []f32 = if (use_heap)
                    std.heap.c_allocator.alloc(f32, c.N) catch return
                else
                    scores_stack[0..c.N];
                defer if (use_heap) std.heap.c_allocator.free(scores);

                for (job0..job1) |job| {
                    const qt = job / V_HEADS;
                    const hq = job % V_HEADS;
                    const qv = c.q_buf[qt * V_HIDDEN + hq * V_HEAD_DIM ..][0..V_HEAD_DIM];
                    var max_s: f32 = -std.math.inf(f32);
                    for (0..c.N) |kt| {
                        const kv = c.k_buf[kt * V_HIDDEN + hq * V_HEAD_DIM ..][0..V_HEAD_DIM];
                        const sc = q4.dotF32(qv, kv); // scaling = 1.0!
                        scores[kt] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    var sum_e: f32 = 0.0;
                    for (0..c.N) |kt| {
                        const e = @exp(scores[kt] - max_s);
                        scores[kt] = e;
                        sum_e += e;
                    }
                    const inv_e: f32 = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
                    const out_slice = c.attn_out[qt * V_HIDDEN + hq * V_HEAD_DIM ..][0..V_HEAD_DIM];
                    @memset(out_slice, 0.0);
                    for (0..c.N) |kt| {
                        const vp: @Vector(16, f32) = @splat(scores[kt] * inv_e);
                        const vv = c.v_buf[kt * V_HIDDEN + hq * V_HEAD_DIM ..][0..V_HEAD_DIM];
                        var d: usize = 0;
                        while (d < V_HEAD_DIM) : (d += 16) {
                            const cur: @Vector(16, f32) = out_slice[d..][0..16].*;
                            const v16: @Vector(16, f32) = vv[d..][0..16].*;
                            out_slice[d..][0..16].* = @mulAdd(@Vector(16, f32), vp, v16, cur);
                        }
                    }
                }
            }
        };
        const actx = AttnCtx{ .q_buf = q_buf, .k_buf = k_buf, .v_buf = v_buf, .attn_out = attn_out, .N = N };
        pool.parallelForStep(N * V_HEADS, 12, AttnCtx.run, @ptrCast(&actx));

        eg2.quantizeBatchTokens(V_HIDDEN, attn_out, N, q_scratch, dx_scratch, b_scratch, refs);
        eg2.matmulPlanarQ8BatchRefs(pool, lw.o, V_HIDDEN, V_HIDDEN, refs, N, proj_tmp);
        for (0..N) |t| {
            const pt = proj_tmp[t * V_HIDDEN .. (t + 1) * V_HIDDEN];
            const hr = h[t * V_HIDDEN .. (t + 1) * V_HIDDEN];
            eg2.rmsNormMaybeScale(pt, pt, lw.post_attn_norm, V_RMS_EPS);
            for (hr, pt) |*dst, addv| dst.* += addv;
        }

        // MLP (`gelu_pytorch_tanh`)
        for (0..N) |t| {
            eg2.rmsNormMaybeScale(hn[t * V_HIDDEN .. (t + 1) * V_HIDDEN], h[t * V_HIDDEN .. (t + 1) * V_HIDDEN], lw.pre_ff_norm, V_RMS_EPS);
        }
        eg2.quantizeBatchTokens(V_HIDDEN, hn, N, q_scratch, dx_scratch, b_scratch, refs);
        eg2.matmulPlanarQ8MultiRefs(2, V_HIDDEN, pool, .{
            .{ .w = lw.gate, .M = V_FF, .out = gate_buf },
            .{ .w = lw.up, .M = V_FF, .out = up_buf },
        }, refs, N);
        eg2.geluTanhMulInPlace(gate_buf, up_buf);
        eg2.quantizeBatchTokens(V_FF, gate_buf, N, q_scratch, dx_scratch, b_scratch, refs);
        eg2.matmulPlanarQ8BatchRefs(pool, lw.down, V_HIDDEN, V_FF, refs, N, proj_tmp);
        for (0..N) |t| {
            const pt = proj_tmp[t * V_HIDDEN .. (t + 1) * V_HIDDEN];
            const hr = h[t * V_HIDDEN .. (t + 1) * V_HIDDEN];
            eg2.rmsNormMaybeScale(pt, pt, lw.post_ff_norm, V_RMS_EPS);
            for (hr, pt) |*dst, addv| dst.* += addv;
        }
    }

    // 3x3 spatial pooler + sqrt(768) scaling
    const n_soft = pre.num_soft_tokens;
    const pool_w = pre.patch_w / V_POOL_K;
    const pooled = try a.alloc(f32, n_soft * V_HIDDEN);
    defer a.free(pooled);
    @memset(pooled, 0.0);

    const pool_scale: f32 = @sqrt(@as(f32, @floatFromInt(V_HIDDEN))) / @as(f32, @floatFromInt(V_POOL_K * V_POOL_K));
    for (0..N) |p| {
        const sx = pre.pos_x[p] / V_POOL_K;
        const sy = pre.pos_y[p] / V_POOL_K;
        const s_idx = sy * pool_w + sx;
        const src = h[p * V_HIDDEN .. (p + 1) * V_HIDDEN];
        const dst = pooled[s_idx * V_HIDDEN .. (s_idx + 1) * V_HIDDEN];
        for (0..V_HIDDEN) |d| dst[d] += src[d];
    }
    for (pooled) |*v| v.* *= pool_scale;

    // embed_vision: unscaled RMSNorm(768, 1e-6) -> emb_proj [512, 768]
    const out_soft = try a.alloc(f32, n_soft * TEXT_HIDDEN);
    var normed: [V_HIDDEN]f32 = undefined;
    for (0..n_soft) |s| {
        eg2.rmsNormMaybeScale(&normed, pooled[s * V_HIDDEN .. (s + 1) * V_HIDDEN], null, V_RMS_EPS);
        const dst = out_soft[s * TEXT_HIDDEN .. (s + 1) * TEXT_HIDDEN];
        for (0..TEXT_HIDDEN) |r| {
            dst[r] = q4.dotF32(&normed, vw.emb_proj[r * V_HIDDEN .. (r + 1) * V_HIDDEN]);
        }
    }
    return out_soft;
}

test "fillAxialRope2D matches split [x, y] layout" {
    const px = [_]u32{ 0, 2 };
    const py = [_]u32{ 0, 3 };
    var cos_t: [2 * 64]f32 = undefined;
    var sin_t: [2 * 64]f32 = undefined;
    fillAxialRope2D(&cos_t, &sin_t, &px, &py);
    // Patch 0 at (0, 0) -> cos = 1.0, sin = 0.0
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), cos_t[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), sin_t[63], 1e-6);
    // Repeated X half [0..16] == [16..32]
    try std.testing.expectApproxEqAbs(cos_t[64 + 5], cos_t[64 + 21], 1e-6);
    try std.testing.expectApproxEqAbs(sin_t[64 + 5], sin_t[64 + 21], 1e-6);
    // Repeated Y half [32..48] == [48..64]
    try std.testing.expectApproxEqAbs(cos_t[64 + 37], cos_t[64 + 53], 1e-6);
}
