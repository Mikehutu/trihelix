//! `embedding_gemma2_audio` — Pure-Zig Zen 5 AVX-512 VNNI Runtime for `Gemma4AudioModel`
//! (`google/embeddinggemma-2`, 12L Conformer, H=1024, FF=4096, 8 heads, head_dim=128,
//! 2D subsampling Conv, clipped linears, chunked local rel-pos attention with logit softcap=50,
//! causal depthwise LightConv1d, `output_proj` 1536, `embed_audio` projection -> `512`-d text space).

const std = @import("std");
const q4 = @import("qwen4_ops.zig");
const xfmt = @import("xdna_format.zig");
const eg2 = @import("embedding_gemma2.zig");
const media = @import("media_decode.zig");

const V8 = @Vector(8, f32);
const V16 = @Vector(16, f32);

pub const A_HIDDEN: usize = 1024;
pub const A_FF: usize = 4096;
pub const A_LAYERS: usize = 12;
pub const A_HEADS: usize = 8;
pub const A_HEAD_DIM: usize = 128;
pub const A_OUT_DIM: usize = 1536;
pub const A_CONV_K: usize = 5;
pub const A_CTX_LEFT: usize = 13; // max_past_horizon = 12; window dist < 12 -> 0..11
pub const A_REL_LEN: usize = 13;
pub const A_SOFTCAP: f32 = 50.0;
pub const A_RES_WEIGHT: f32 = 0.5;
pub const A_GRAD_CLIP: f32 = 1.0e10;
pub const A_RMS_EPS: f32 = 1e-6;
pub const TEXT_HIDDEN: usize = 512;

// Clip index mapping in `a{li}.clips` (10 x 4 f32 = 40 floats)
pub const CLIP_FF1_L1: usize = 0;
pub const CLIP_FF1_L2: usize = 1;
pub const CLIP_FF2_L1: usize = 2;
pub const CLIP_FF2_L2: usize = 3;
pub const CLIP_Q: usize = 4;
pub const CLIP_K: usize = 5;
pub const CLIP_V: usize = 6;
pub const CLIP_POST: usize = 7;
pub const CLIP_LC_START: usize = 8;
pub const CLIP_LC_END: usize = 9;

pub const AudioLayerWeights = struct {
    ff1_l1: []const u8, // [4096, 1024]
    ff1_l2: []const u8, // [1024, 4096]
    ff1_pre_n: []const f32,
    ff1_post_n: []const f32,

    ff2_l1: []const u8, // [4096, 1024]
    ff2_l2: []const u8, // [1024, 4096]
    ff2_pre_n: []const f32,
    ff2_post_n: []const f32,

    q: []const u8, // [1024, 1024]
    k: []const u8, // [1024, 1024]
    v: []const u8, // [1024, 1024]
    post: []const u8, // [1024, 1024]
    rel_k: []const u8, // [1024, 1024]
    per_dim_scale: []const f32, // [128]
    pre_attn_n: []const f32,
    post_attn_n: []const f32,
    out_n: []const f32,

    lc_start: []const u8, // [2048, 1024]
    lc_end: []const u8, // [1024, 1024]
    lc_dw: []const f32, // [1024, 5]
    lc_pre_n: []const f32,
    lc_conv_n: []const f32,

    clips: []const f32, // [40] = 10 * [in_min, in_max, out_min, out_max]
};

pub const AudioWeights = struct {
    conv0_w: []const f32, // [128, 1, 3, 3]
    conv0_n: []const f32, // [128]
    conv1_w: []const f32, // [32, 128, 3, 3]
    conv1_n: []const f32, // [32]
    in_proj: []const u8, // Planar Q8 [1024, 1024]
    out_proj_w: []const u8, // Planar Q8 [1536, 1024]
    out_proj_b: []const f32, // [1536]
    emb_proj: []const f32, // [512, 1536]
    layers: [A_LAYERS]AudioLayerWeights,

    pub fn tryLoad(xf: *const xfmt.XdnaFile) !?AudioWeights {
        if (xf.findTensor("a.conv0") == null) return null;

        const conv0_w = try eg2.requireF32Slice(xf, "a.conv0", 128 * 1 * 3 * 3);
        const conv0_n = try eg2.requireF32Slice(xf, "a.conv0_n", 128);
        const conv1_w = try eg2.requireF32Slice(xf, "a.conv1", 32 * 128 * 3 * 3);
        const conv1_n = try eg2.requireF32Slice(xf, "a.conv1_n", 32);
        const in_proj = (try eg2.requireTensor(xf, "a.in_proj")).data;
        const out_proj_w = (try eg2.requireTensor(xf, "a.out_proj_w")).data;
        const out_proj_b = try eg2.requireF32Slice(xf, "a.out_proj_b", A_OUT_DIM);
        const emb_proj = try eg2.requireF32Slice(xf, "a.emb_proj", TEXT_HIDDEN * A_OUT_DIM);

        var layers: [A_LAYERS]AudioLayerWeights = undefined;
        for (0..A_LAYERS) |li| {
            var nb: [32]u8 = undefined;
            layers[li] = .{
                .ff1_l1 = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "a{d}.ff1_l1", .{li}))).data,
                .ff1_l2 = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "a{d}.ff1_l2", .{li}))).data,
                .ff1_pre_n = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "a{d}.ff1_pre_n", .{li}), A_HIDDEN),
                .ff1_post_n = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "a{d}.ff1_post_n", .{li}), A_HIDDEN),
                .ff2_l1 = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "a{d}.ff2_l1", .{li}))).data,
                .ff2_l2 = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "a{d}.ff2_l2", .{li}))).data,
                .ff2_pre_n = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "a{d}.ff2_pre_n", .{li}), A_HIDDEN),
                .ff2_post_n = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "a{d}.ff2_post_n", .{li}), A_HIDDEN),
                .q = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "a{d}.q", .{li}))).data,
                .k = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "a{d}.k", .{li}))).data,
                .v = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "a{d}.v", .{li}))).data,
                .post = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "a{d}.post", .{li}))).data,
                .rel_k = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "a{d}.rel_k", .{li}))).data,
                .per_dim_scale = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "a{d}.pds", .{li}), A_HEAD_DIM),
                .pre_attn_n = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "a{d}.pre_attn_n", .{li}), A_HIDDEN),
                .post_attn_n = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "a{d}.post_attn_n", .{li}), A_HIDDEN),
                .out_n = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "a{d}.out_n", .{li}), A_HIDDEN),
                .lc_start = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "a{d}.lc_start", .{li}))).data,
                .lc_end = (try eg2.requireTensor(xf, try std.fmt.bufPrint(&nb, "a{d}.lc_end", .{li}))).data,
                .lc_dw = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "a{d}.lc_dw", .{li}), A_HIDDEN * A_CONV_K),
                .lc_pre_n = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "a{d}.lc_pre_n", .{li}), A_HIDDEN),
                .lc_conv_n = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "a{d}.lc_conv_n", .{li}), A_HIDDEN),
                .clips = try eg2.requireF32Slice(xf, try std.fmt.bufPrint(&nb, "a{d}.clips", .{li}), 40),
            };
        }

        return .{
            .conv0_w = conv0_w,
            .conv0_n = conv0_n,
            .conv1_w = conv1_w,
            .conv1_n = conv1_n,
            .in_proj = in_proj,
            .out_proj_w = out_proj_w,
            .out_proj_b = out_proj_b,
            .emb_proj = emb_proj,
            .layers = layers,
        };
    }
};

fn clampSlice(vals: []f32, lo: f32, hi: f32) void {
    const vlo: V16 = @splat(lo);
    const vhi: V16 = @splat(hi);
    var i: usize = 0;
    while (i + 16 <= vals.len) : (i += 16) {
        const vx: V16 = vals[i..][0..16].*;
        vals[i..][0..16].* = @max(vlo, @min(vhi, vx));
    }
    while (i < vals.len) : (i += 1) {
        vals[i] = @max(lo, @min(hi, vals[i]));
    }
}

fn clampCopy(dst: []f32, src: []const f32, lo: f32, hi: f32) void {
    const vlo: V16 = @splat(lo);
    const vhi: V16 = @splat(hi);
    var i: usize = 0;
    while (i + 16 <= src.len) : (i += 16) {
        const vx: V16 = src[i..][0..16].*;
        dst[i..][0..16].* = @max(vlo, @min(vhi, vx));
    }
    while (i < src.len) : (i += 1) {
        dst[i] = @max(lo, @min(hi, src[i]));
    }
}

fn siluInPlace(vals: []f32) void {
    var i: usize = 0;
    while (i + 16 <= vals.len) : (i += 16) {
        const vx: V16 = vals[i..][0..16].*;
        vals[i..][0..16].* = vx * q4.fastSigmoidV16(vx);
    }
    while (i < vals.len) : (i += 1) {
        const x = vals[i];
        vals[i] = x / (1.0 + @exp(-x));
    }
}

/// `nn.LayerNorm(C, eps=eps, bias=False)` + ReLU over `[T, W, C]`.
fn layerNormRelu(buf: []f32, C: usize, weight: []const f32, eps: f32) void {
    const n_vec = buf.len / C;
    const inv_c: f32 = 1.0 / @as(f32, @floatFromInt(C));
    for (0..n_vec) |vi| {
        const row = buf[vi * C .. (vi + 1) * C];
        var sum: f32 = 0.0;
        for (row) |x| sum += x;
        const mean = sum * inv_c;
        var sq: f32 = 0.0;
        for (row) |x| {
            const d = x - mean;
            sq += d * d;
        }
        const inv_std = 1.0 / @sqrt(sq * inv_c + eps);
        for (0..C) |c| {
            const y = (row[c] - mean) * inv_std * weight[c];
            row[c] = if (y > 0.0) y else 0.0;
        }
    }
}

fn conv2dStride2Pad1NHWC(
    in: []const f32, // [T_in, W_in, C_in]
    in_mask: []const bool,
    T_in: usize,
    W_in: usize,
    C_in: usize,
    w: []const f32, // [C_out, C_in, 3, 3]
    out: []f32, // [T_out, W_out, C_out]
    T_out: usize,
    W_out: usize,
    C_out: usize,
) void {
    for (0..T_out) |to| {
        for (0..W_out) |wo| {
            const dst = out[(to * W_out + wo) * C_out ..][0..C_out];
            for (0..C_out) |oc| {
                var acc: f32 = 0.0;
                for (0..3) |ky| {
                    const ti_i: isize = @as(isize, @intCast(to * 2)) + @as(isize, @intCast(ky)) - 1;
                    if (ti_i < 0 or ti_i >= @as(isize, @intCast(T_in))) continue;
                    const ti: usize = @intCast(ti_i);
                    if (!in_mask[ti]) continue;
                    for (0..3) |kx| {
                        const wi_i: isize = @as(isize, @intCast(wo * 2)) + @as(isize, @intCast(kx)) - 1;
                        if (wi_i < 0 or wi_i >= @as(isize, @intCast(W_in))) continue;
                        const wi: usize = @intCast(wi_i);
                        const in_px = in[(ti * W_in + wi) * C_in ..][0..C_in];
                        for (0..C_in) |ic| {
                            acc += in_px[ic] * w[((oc * C_in + ic) * 3 + ky) * 3 + kx];
                        }
                    }
                }
                dst[oc] = acc;
            }
        }
    }
}

fn fillAudioRelPosEnc(out: []f32) void {
    // [13, 1024] for pos_ids = 12, 11, ..., 0; [sin(0..512), cos(0..512)]
    const half: usize = A_HIDDEN / 2;
    const log_inc: f64 = @log(10000.0) / @as(f64, @floatFromInt(half - 1));
    var inv_ts: [half]f64 = undefined;
    for (0..half) |i| {
        inv_ts[i] = @exp(-@as(f64, @floatFromInt(i)) * log_inc);
    }
    for (0..A_REL_LEN) |ri| {
        const pos_id: f64 = @floatFromInt(A_REL_LEN - 1 - ri);
        const row = out[ri * A_HIDDEN .. (ri + 1) * A_HIDDEN];
        for (0..half) |i| {
            const ang = pos_id * inv_ts[i];
            row[i] = @floatCast(@sin(ang));
            row[half + i] = @floatCast(@cos(ang));
        }
    }
}

fn clipLinear(
    comptime K: usize,
    pool: *q4.ThreadPool,
    w: []const u8,
    M: usize,
    clips_all: []const f32,
    clip_idx: usize,
    x_in: []const f32,
    clamp_tmp: []f32,
    T: usize,
    out: []f32,
    q_scratch: []i8,
    dx_scratch: []f32,
    b_scratch: []f32,
    refs: []q4.QuantXQ8Ref,
) void {
    const c = clips_all[clip_idx * 4 ..][0..4];
    clampCopy(clamp_tmp[0 .. T * K], x_in[0 .. T * K], c[0], c[1]);
    eg2.quantizeBatchTokens(K, clamp_tmp[0 .. T * K], T, q_scratch, dx_scratch, b_scratch, refs);
    eg2.matmulPlanarQ8BatchRefs(pool, w, M, K, refs, T, out[0 .. T * M]);
    clampSlice(out[0 .. T * M], c[2], c[3]);
}

/// Encode mel spectrogram `[T0, 128]` with `mask0 [T0]` into `embed_audio` soft tokens `[T_valid, 512]`.
pub fn encodeMel(
    a: std.mem.Allocator,
    pool: *q4.ThreadPool,
    aw: *const AudioWeights,
    ext: *const media.ExtractedAudio,
) ![]f32 {
    const T0 = ext.num_frames;
    if (T0 == 0 or ext.num_audio_tokens == 0) return error.EmptyAudioFrames;

    // 1. SubSampleConvProjection: 2x stride-2 Conv2d
    const T1: usize = (T0 + 2 - 3) / 2 + 1;
    const W1: usize = 64;
    const mask1 = try a.alloc(bool, T1);
    defer a.free(mask1);
    for (0..T1) |t| mask1[t] = (2 * t < T0) and ext.mask[2 * t];

    const c0_out = try a.alloc(f32, T1 * W1 * 128);
    defer a.free(c0_out);
    conv2dStride2Pad1NHWC(ext.mel, ext.mask, T0, 128, 1, aw.conv0_w, c0_out, T1, W1, 128);
    layerNormRelu(c0_out, 128, aw.conv0_n, A_RMS_EPS);

    const T2: usize = (T1 + 2 - 3) / 2 + 1;
    const W2: usize = 32;
    const mask2 = try a.alloc(bool, T2);
    defer a.free(mask2);
    for (0..T2) |t| mask2[t] = (2 * t < T1) and mask1[2 * t];

    const c1_out = try a.alloc(f32, T2 * W2 * 32);
    defer a.free(c1_out);
    conv2dStride2Pad1NHWC(c0_out, mask1, T1, W1, 128, aw.conv1_w, c1_out, T2, W2, 32);
    layerNormRelu(c1_out, 32, aw.conv1_n, A_RMS_EPS);

    const max_T = @max(T2, A_REL_LEN);
    const q_scratch = try a.alloc(i8, max_T * A_FF);
    defer a.free(q_scratch);
    const dx_scratch = try a.alloc(f32, max_T * (A_FF / 32));
    defer a.free(dx_scratch);
    const b_scratch = try a.alloc(f32, max_T * (A_FF / 32));
    defer a.free(b_scratch);
    const refs = try a.alloc(q4.QuantXQ8Ref, max_T);
    defer a.free(refs);

    // c1_out is [T2, W2=32, C=32] -> [T2, 1024] == permute(0, 2, 3, 1).reshape(B, T2, 1024)
    const h = try a.alloc(f32, T2 * A_HIDDEN);
    defer a.free(h);
    eg2.quantizeBatchTokens(A_HIDDEN, c1_out, T2, q_scratch, dx_scratch, b_scratch, refs[0..T2]);
    eg2.matmulPlanarQ8BatchRefs(pool, aw.in_proj, A_HIDDEN, A_HIDDEN, refs[0..T2], T2, h);

    // Precompute RelPositionalEncoding [13, 1024] into dedicated non-aliased scratch
    const rel_pos = try a.alloc(f32, A_REL_LEN * A_HIDDEN);
    defer a.free(rel_pos);
    fillAudioRelPosEnc(rel_pos);

    var rel_q: [A_REL_LEN * A_HIDDEN]i8 align(64) = undefined;
    var rel_dx: [A_REL_LEN * (A_HIDDEN / 32)]f32 = undefined;
    var rel_b: [A_REL_LEN * (A_HIDDEN / 32)]f32 = undefined;
    var rel_refs: [A_REL_LEN]q4.QuantXQ8Ref = undefined;
    eg2.quantizeBatchTokens(A_HIDDEN, rel_pos, A_REL_LEN, &rel_q, &rel_dx, &rel_b, &rel_refs);

    const clamp_tmp = try a.alloc(f32, T2 * A_FF);
    defer a.free(clamp_tmp);
    const hn = try a.alloc(f32, T2 * A_HIDDEN);
    defer a.free(hn);
    const ff_mid = try a.alloc(f32, T2 * A_FF);
    defer a.free(ff_mid);
    const proj_tmp = try a.alloc(f32, T2 * A_HIDDEN);
    defer a.free(proj_tmp);
    const q_buf = try a.alloc(f32, T2 * A_HIDDEN);
    defer a.free(q_buf);
    const k_buf = try a.alloc(f32, T2 * A_HIDDEN);
    defer a.free(k_buf);
    const v_buf = try a.alloc(f32, T2 * A_HIDDEN);
    defer a.free(v_buf);
    const rel_k_buf = try a.alloc(f32, A_REL_LEN * A_HIDDEN);
    defer a.free(rel_k_buf);
    const attn_out = try a.alloc(f32, T2 * A_HIDDEN);
    defer a.free(attn_out);
    const glu_buf = try a.alloc(f32, T2 * 2048);
    defer a.free(glu_buf);
    const lc_mid = try a.alloc(f32, T2 * A_HIDDEN);
    defer a.free(lc_mid);
    const lc_dw_out = try a.alloc(f32, T2 * A_HIDDEN);
    defer a.free(lc_dw_out);

    const q_scale_base: f32 = (1.0 / @sqrt(@as(f32, @floatFromInt(A_HEAD_DIM)))) / @log(@as(f32, 2.0));
    const k_scale: f32 = @log(@as(f32, 1.0) + std.math.e) / @log(@as(f32, 2.0));

    for (0..A_LAYERS) |li| {
        const lw = &aw.layers[li];

        // 1. feed_forward1 (residual_weight = 0.5)
        clampCopy(hn, h, -A_GRAD_CLIP, A_GRAD_CLIP);
        for (0..T2) |t| eg2.rmsNormMaybeScale(hn[t * A_HIDDEN ..][0..A_HIDDEN], hn[t * A_HIDDEN ..][0..A_HIDDEN], lw.ff1_pre_n, A_RMS_EPS);
        clipLinear(A_HIDDEN, pool, lw.ff1_l1, A_FF, lw.clips, CLIP_FF1_L1, hn, clamp_tmp, T2, ff_mid, q_scratch, dx_scratch, b_scratch, refs[0..T2]);
        siluInPlace(ff_mid);
        clipLinear(A_FF, pool, lw.ff1_l2, A_HIDDEN, lw.clips, CLIP_FF1_L2, ff_mid, clamp_tmp, T2, proj_tmp, q_scratch, dx_scratch, b_scratch, refs[0..T2]);
        clampSlice(proj_tmp, -A_GRAD_CLIP, A_GRAD_CLIP);
        for (0..T2) |t| {
            const pt = proj_tmp[t * A_HIDDEN ..][0..A_HIDDEN];
            const hr = h[t * A_HIDDEN ..][0..A_HIDDEN];
            eg2.rmsNormMaybeScale(pt, pt, lw.ff1_post_n, A_RMS_EPS);
            for (hr, pt) |*dst, addv| dst.* += A_RES_WEIGHT * addv;
        }

        // 2. self_attn (chunked causal window dist < 12, softcap = 50.0, rel_k)
        clampCopy(hn, h, -A_GRAD_CLIP, A_GRAD_CLIP);
        for (0..T2) |t| eg2.rmsNormMaybeScale(hn[t * A_HIDDEN ..][0..A_HIDDEN], hn[t * A_HIDDEN ..][0..A_HIDDEN], lw.pre_attn_n, A_RMS_EPS);
        clipLinear(A_HIDDEN, pool, lw.q, A_HIDDEN, lw.clips, CLIP_Q, hn, clamp_tmp, T2, q_buf, q_scratch, dx_scratch, b_scratch, refs[0..T2]);
        clipLinear(A_HIDDEN, pool, lw.k, A_HIDDEN, lw.clips, CLIP_K, hn, clamp_tmp, T2, k_buf, q_scratch, dx_scratch, b_scratch, refs[0..T2]);
        clipLinear(A_HIDDEN, pool, lw.v, A_HIDDEN, lw.clips, CLIP_V, hn, clamp_tmp, T2, v_buf, q_scratch, dx_scratch, b_scratch, refs[0..T2]);

        // Scale Q by q_scale * softplus(per_dim_scale) and K by k_scale
        var q_scales: [A_HEAD_DIM]f32 = undefined;
        for (0..A_HEAD_DIM) |d| {
            const x = lw.per_dim_scale[d];
            const sp: f32 = if (x > 20.0) x else @log(1.0 + @exp(x));
            q_scales[d] = q_scale_base * sp;
        }
        for (0..T2) |t| {
            for (0..A_HEADS) |hq| {
                const qv = q_buf[t * A_HIDDEN + hq * A_HEAD_DIM ..][0..A_HEAD_DIM];
                const kv = k_buf[t * A_HIDDEN + hq * A_HEAD_DIM ..][0..A_HEAD_DIM];
                for (0..A_HEAD_DIM) |d| {
                    qv[d] *= q_scales[d];
                    kv[d] *= k_scale;
                }
            }
        }

        // Compute relative_k_proj on rel_pos [13, 1024] -> [13, 8, 128]
        eg2.matmulPlanarQ8BatchRefs(pool, lw.rel_k, A_HIDDEN, A_HIDDEN, &rel_refs, A_REL_LEN, rel_k_buf);

        const AudAttnCtx = struct {
            q_buf: []const f32,
            k_buf: []const f32,
            v_buf: []const f32,
            rel_k: []const f32,
            mask2: []const bool,
            attn_out: []f32,
            T2: usize,

            fn run(job0: usize, job1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                var scores: [12]f32 = undefined;
                for (job0..job1) |job| {
                    const qt = job / A_HEADS;
                    const hq = job % A_HEADS;
                    const qv = c.q_buf[qt * A_HIDDEN + hq * A_HEAD_DIM ..][0..A_HEAD_DIM];
                    const out_slice = c.attn_out[qt * A_HIDDEN + hq * A_HEAD_DIM ..][0..A_HEAD_DIM];
                    @memset(out_slice, 0.0);

                    // Valid window: k <= qt and qt - k < 12 -> dist in 0..min(qt, 11)
                    const max_dist = @min(qt, 11);
                    var max_s: f32 = -std.math.inf(f32);
                    var any_valid = false;
                    for (0..max_dist + 1) |dist| {
                        const kt = qt - dist;
                        if (!c.mask2[kt]) {
                            scores[dist] = -1.0e9;
                            continue;
                        }
                        const kv = c.k_buf[kt * A_HIDDEN + hq * A_HEAD_DIM ..][0..A_HEAD_DIM];
                        // rel_pos index for dist = 12 - dist
                        const rv = c.rel_k[(12 - dist) * A_HIDDEN + hq * A_HEAD_DIM ..][0..A_HEAD_DIM];
                        const ac = q4.dotF32(qv, kv);
                        const bd = q4.dotF32(qv, rv);
                        const sc = A_SOFTCAP * std.math.tanh((ac + bd) / A_SOFTCAP);
                        scores[dist] = sc;
                        if (sc > max_s) max_s = sc;
                        any_valid = true;
                    }
                    if (!any_valid) continue;

                    var sum_e: f32 = 0.0;
                    for (0..max_dist + 1) |dist| {
                        if (!c.mask2[qt - dist]) {
                            scores[dist] = 0.0;
                            continue;
                        }
                        const e = @exp(scores[dist] - max_s);
                        scores[dist] = e;
                        sum_e += e;
                    }
                    const inv_e: f32 = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
                    for (0..max_dist + 1) |dist| {
                        const p = scores[dist] * inv_e;
                        if (p == 0.0) continue;
                        const vp: V16 = @splat(p);
                        const vv = c.v_buf[(qt - dist) * A_HIDDEN + hq * A_HEAD_DIM ..][0..A_HEAD_DIM];
                        var d: usize = 0;
                        while (d < A_HEAD_DIM) : (d += 16) {
                            const cur: V16 = out_slice[d..][0..16].*;
                            const v16: V16 = vv[d..][0..16].*;
                            out_slice[d..][0..16].* = @mulAdd(V16, vp, v16, cur);
                        }
                    }
                }
            }
        };
        const aactx = AudAttnCtx{
            .q_buf = q_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .rel_k = rel_k_buf,
            .mask2 = mask2,
            .attn_out = attn_out,
            .T2 = T2,
        };
        pool.parallelForStep(T2 * A_HEADS, 8, AudAttnCtx.run, @ptrCast(&aactx));

        clipLinear(A_HIDDEN, pool, lw.post, A_HIDDEN, lw.clips, CLIP_POST, attn_out, clamp_tmp, T2, proj_tmp, q_scratch, dx_scratch, b_scratch, refs[0..T2]);
        clampSlice(proj_tmp, -A_GRAD_CLIP, A_GRAD_CLIP);
        for (0..T2) |t| {
            const pt = proj_tmp[t * A_HIDDEN ..][0..A_HIDDEN];
            const hr = h[t * A_HIDDEN ..][0..A_HIDDEN];
            eg2.rmsNormMaybeScale(pt, pt, lw.post_attn_n, A_RMS_EPS);
            for (hr, pt) |*dst, addv| dst.* += addv;
        }

        // 3. lconv1d: pre_norm -> clipped linear_start(2048) -> GLU -> causal dw conv1d(k=5) -> clamp -> conv_norm -> silu -> clipped linear_end -> += res
        for (0..T2) |t| eg2.rmsNormMaybeScale(hn[t * A_HIDDEN ..][0..A_HIDDEN], h[t * A_HIDDEN ..][0..A_HIDDEN], lw.lc_pre_n, A_RMS_EPS);
        clipLinear(A_HIDDEN, pool, lw.lc_start, 2048, lw.clips, CLIP_LC_START, hn, clamp_tmp, T2, glu_buf, q_scratch, dx_scratch, b_scratch, refs[0..T2]);
        for (0..T2) |t| {
            const a_half = glu_buf[t * 2048 ..][0..A_HIDDEN];
            const b_half = glu_buf[t * 2048 + A_HIDDEN ..][0..A_HIDDEN];
            const dst = lc_mid[t * A_HIDDEN ..][0..A_HIDDEN];
            var d: usize = 0;
            while (d + 16 <= A_HIDDEN) : (d += 16) {
                const va: V16 = a_half[d..][0..16].*;
                const vb: V16 = b_half[d..][0..16].*;
                dst[d..][0..16].* = va * q4.fastSigmoidV16(vb);
            }
        }
        // Causal depthwise Conv1d (left_pad = 4) with transposed [1024, 5] weights
        for (0..T2) |t| {
            const dst = lc_dw_out[t * A_HIDDEN ..][0..A_HIDDEN];
            @memset(dst, 0.0);
            for (0..A_CONV_K) |k| {
                const src_t_i: isize = @as(isize, @intCast(t)) + @as(isize, @intCast(k)) - 4;
                if (src_t_i < 0) continue;
                const src_t: usize = @intCast(src_t_i);
                const src = lc_mid[src_t * A_HIDDEN ..][0..A_HIDDEN];
                for (0..A_HIDDEN) |c| {
                    dst[c] += src[c] * lw.lc_dw[c * A_CONV_K + k];
                }
            }
        }
        clampSlice(lc_dw_out, -A_GRAD_CLIP, A_GRAD_CLIP);
        for (0..T2) |t| eg2.rmsNormMaybeScale(lc_dw_out[t * A_HIDDEN ..][0..A_HIDDEN], lc_dw_out[t * A_HIDDEN ..][0..A_HIDDEN], lw.lc_conv_n, A_RMS_EPS);
        siluInPlace(lc_dw_out);
        clipLinear(A_HIDDEN, pool, lw.lc_end, A_HIDDEN, lw.clips, CLIP_LC_END, lc_dw_out, clamp_tmp, T2, proj_tmp, q_scratch, dx_scratch, b_scratch, refs[0..T2]);
        for (0..T2 * A_HIDDEN) |i| h[i] += proj_tmp[i];

        // 4. feed_forward2 (residual_weight = 0.5)
        clampCopy(hn, h, -A_GRAD_CLIP, A_GRAD_CLIP);
        for (0..T2) |t| eg2.rmsNormMaybeScale(hn[t * A_HIDDEN ..][0..A_HIDDEN], hn[t * A_HIDDEN ..][0..A_HIDDEN], lw.ff2_pre_n, A_RMS_EPS);
        clipLinear(A_HIDDEN, pool, lw.ff2_l1, A_FF, lw.clips, CLIP_FF2_L1, hn, clamp_tmp, T2, ff_mid, q_scratch, dx_scratch, b_scratch, refs[0..T2]);
        siluInPlace(ff_mid);
        clipLinear(A_FF, pool, lw.ff2_l2, A_HIDDEN, lw.clips, CLIP_FF2_L2, ff_mid, clamp_tmp, T2, proj_tmp, q_scratch, dx_scratch, b_scratch, refs[0..T2]);
        clampSlice(proj_tmp, -A_GRAD_CLIP, A_GRAD_CLIP);
        for (0..T2) |t| {
            const pt = proj_tmp[t * A_HIDDEN ..][0..A_HIDDEN];
            const hr = h[t * A_HIDDEN ..][0..A_HIDDEN];
            eg2.rmsNormMaybeScale(pt, pt, lw.ff2_post_n, A_RMS_EPS);
            for (hr, pt) |*dst, addv| dst.* += A_RES_WEIGHT * addv;
        }

        // 5. norm_out
        clampSlice(h, -A_GRAD_CLIP, A_GRAD_CLIP);
        for (0..T2) |t| eg2.rmsNormMaybeScale(h[t * A_HIDDEN ..][0..A_HIDDEN], h[t * A_HIDDEN ..][0..A_HIDDEN], lw.out_n, A_RMS_EPS);
    }

    // Output projection: Planar Q8 [1536, 1024] + bias [1536]
    const out_1536 = try a.alloc(f32, T2 * A_OUT_DIM);
    defer a.free(out_1536);
    eg2.quantizeBatchTokens(A_HIDDEN, h, T2, q_scratch, dx_scratch, b_scratch, refs[0..T2]);
    eg2.matmulPlanarQ8BatchRefs(pool, aw.out_proj_w, A_OUT_DIM, A_HIDDEN, refs[0..T2], T2, out_1536);
    for (0..T2) |t| {
        const row = out_1536[t * A_OUT_DIM ..][0..A_OUT_DIM];
        for (0..A_OUT_DIM) |d| row[d] += aw.out_proj_b[d];
    }

    // Keep only real frames (mask2 == true, capped at ext.num_audio_tokens), then embed_audio:
    // unscaled RMSNorm(1536, 1e-6) -> emb_proj [512, 1536]
    const n_out = ext.num_audio_tokens;
    const out_soft = try a.alloc(f32, n_out * TEXT_HIDDEN);
    var normed: [A_OUT_DIM]f32 = undefined;
    var written: usize = 0;
    for (0..T2) |t| {
        if (!mask2[t] or written >= n_out) continue;
        eg2.rmsNormMaybeScale(&normed, out_1536[t * A_OUT_DIM ..][0..A_OUT_DIM], null, A_RMS_EPS);
        const dst = out_soft[written * TEXT_HIDDEN ..][0..TEXT_HIDDEN];
        for (0..TEXT_HIDDEN) |r| {
            dst[r] = q4.dotF32(&normed, aw.emb_proj[r * A_OUT_DIM ..][0..A_OUT_DIM]);
        }
        written += 1;
    }
    std.debug.assert(written == n_out);
    return out_soft;
}

test "fillAudioRelPosEnc builds [12..0] sin/cos table" {
    var tab: [A_REL_LEN * A_HIDDEN]f32 = undefined;
    fillAudioRelPosEnc(&tab);
    // Row 12 is pos_id = 0 -> sin = 0.0, cos = 1.0
    const row0 = tab[12 * A_HIDDEN .. 13 * A_HIDDEN];
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), row0[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), row0[512], 1e-6);
    // Row 11 is pos_id = 1 -> sin(1.0) at dim 0
    const row1 = tab[11 * A_HIDDEN .. 12 * A_HIDDEN];
    try std.testing.expectApproxEqAbs(@as(f32, @sin(1.0)), row1[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, @cos(1.0)), row1[512], 1e-5);
}
