//! `ace_dspark_npu` — Pure-Zig XDNA 2 NPU + Zen 5 AVX-512 VNNI runtime for
//! `ACE-Music/ACE-Music-V1-Flash` DSpark 5L Block-Diffusion Speculative Drafter.
//!
//! Shares `embed_tokens.q8p` with `AceMusicLmEngine` (zero duplicated embedding/head RAM).

const std = @import("std");
const iron = @import("iron_int4.zig");
const q4 = @import("qwen4_ops.zig");
const xfmt = @import("xdna_format.zig");
const alm = @import("ace_lm_npu.zig");

pub const N_LAYERS: usize = 5;
pub const HIDDEN: usize = 2048;
pub const FF_DIM: usize = 6144;
pub const N_HEADS: usize = 8;
pub const N_KV: usize = 2;
pub const HEAD_DIM: usize = 256;
pub const KV_DIM: usize = N_KV * HEAD_DIM; // 512
pub const BLOCK_SIZE: usize = 8;
pub const MASK_TOKEN_ID: u32 = 248077;
pub const MARKOV_RANK: usize = 256;
pub const N_MUSIC_ROWS: usize = 32769; // 32768 music + EOS

pub const DraftLayer = struct {
    in_norm: []const f32,
    post_norm: []const f32,
    q_norm: []const f32,
    k_norm: []const f32,
    q_q8p: []const u8,
    kv_q8p: []const u8,
    o_q8p: []const u8,
    mlp_gu: alm.Dual8OrIron,
    mlp_dn0: alm.Dual8OrIron,
    mlp_dn1_q8p: []const u8,
};

pub const AceDsparkDrafter = struct {
    a: std.mem.Allocator,
    xf: xfmt.XdnaFile,
    max_ctx: usize,
    context: usize = 0,
    music_first: u32,
    eos_id: u32,
    rope_theta: f32,
    rms_eps: f32,

    fc_q8p: []const u8,
    hidden_norm: []const f32,
    norm: []const f32,
    markov_w1_f16: []align(1) const u16,
    markov_w2_f16: []align(1) const u16,
    layers: [N_LAYERS]DraftLayer,

    k_cache: [N_LAYERS][]u16,
    v_cache: [N_LAYERS][]u16,

    // Scratch for B=8 block
    blk_hidden: []f32, // [8 * HIDDEN]
    blk_xnorm: []f32, // [8 * HIDDEN]
    blk_logits: []f32, // [8 * N_MUSIC_ROWS]

    pub fn init(a: std.mem.Allocator, xdna_path_z: [*:0]const u8, max_ctx: usize) !*AceDsparkDrafter {
        var xf = try xfmt.XdnaFile.openMmap(a, xdna_path_z);
        errdefer xf.close();

        const use_int4 = (xf.getU32("quant_int4") orelse 0) != 0;
        const self = try a.create(AceDsparkDrafter);
        errdefer a.destroy(self);

        self.* = .{
            .a = a,
            .xf = xf,
            .max_ctx = max_ctx,
            .context = 0,
            .music_first = xf.getU32("music_token_first") orelse 248078,
            .eos_id = xf.getU32("eos_token_id") orelse 248044,
            .rope_theta = xf.getF32("rope_theta") orelse 10_000_000.0,
            .rms_eps = xf.getF32("rms_eps") orelse 1e-6,
            .fc_q8p = getBytes(&xf, "fc.q8p") orelse return error.MissingTensor,
            .hidden_norm = getF32(&xf, "hidden_norm.f32") orelse return error.MissingTensor,
            .norm = getF32(&xf, "norm.f32") orelse return error.MissingTensor,
            .markov_w1_f16 = @ptrCast(@alignCast(getBytes(&xf, "markov_w1.f16") orelse return error.MissingTensor)),
            .markov_w2_f16 = @ptrCast(@alignCast(getBytes(&xf, "markov_w2_music.f16") orelse return error.MissingTensor)),
            .layers = undefined,
            .k_cache = undefined,
            .v_cache = undefined,
            .blk_hidden = try a.alloc(f32, BLOCK_SIZE * HIDDEN),
            .blk_xnorm = try a.alloc(f32, BLOCK_SIZE * HIDDEN),
            .blk_logits = try a.alloc(f32, BLOCK_SIZE * N_MUSIC_ROWS),
        };

        var nbuf: [64]u8 = undefined;
        for (0..N_LAYERS) |li| {
            const gu = if (use_int4)
                alm.Dual8OrIron{ .is_int4 = true, .hi = getBytes(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.mlp_gu.iron", .{li})) orelse return error.MissingTensor }
            else
                alm.Dual8OrIron{
                    .is_int4 = false,
                    .hi = getBytes(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.mlp_gu.hi", .{li})) orelse return error.MissingTensor,
                    .lo = getBytes(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.mlp_gu.lo", .{li})) orelse return error.MissingTensor,
                };
            const dn0 = if (use_int4)
                alm.Dual8OrIron{ .is_int4 = true, .hi = getBytes(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.mlp_dn0.iron", .{li})) orelse return error.MissingTensor }
            else
                alm.Dual8OrIron{
                    .is_int4 = false,
                    .hi = getBytes(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.mlp_dn0.hi", .{li})) orelse return error.MissingTensor,
                    .lo = getBytes(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.mlp_dn0.lo", .{li})) orelse return error.MissingTensor,
                };
            self.layers[li] = .{
                .in_norm = getF32(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.in_norm", .{li})) orelse return error.MissingTensor,
                .post_norm = getF32(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.post_norm", .{li})) orelse return error.MissingTensor,
                .q_norm = getF32(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.q_norm", .{li})) orelse return error.MissingTensor,
                .k_norm = getF32(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.k_norm", .{li})) orelse return error.MissingTensor,
                .q_q8p = getBytes(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.q.q8p", .{li})) orelse return error.MissingTensor,
                .kv_q8p = getBytes(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.kv.q8p", .{li})) orelse return error.MissingTensor,
                .o_q8p = getBytes(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.o.q8p", .{li})) orelse return error.MissingTensor,
                .mlp_gu = gu,
                .mlp_dn0 = dn0,
                .mlp_dn1_q8p = getBytes(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.mlp_dn1.q8p", .{li})) orelse return error.MissingTensor,
            };
            self.k_cache[li] = try a.alloc(u16, max_ctx * KV_DIM);
            self.v_cache[li] = try a.alloc(u16, max_ctx * KV_DIM);
        }
        return self;
    }

    pub fn deinit(self: *AceDsparkDrafter) void {
        for (0..N_LAYERS) |li| {
            self.a.free(self.k_cache[li]);
            self.a.free(self.v_cache[li]);
        }
        self.a.free(self.blk_hidden);
        self.a.free(self.blk_xnorm);
        self.a.free(self.blk_logits);
        self.xf.close();
        self.a.destroy(self);
    }

    pub fn reset(self: *AceDsparkDrafter) void {
        self.context = 0;
    }

    /// Append `n_pos` committed tap vectors (`[n_pos, 5 * HIDDEN]`) into the 5-layer F16 KV cache.
    pub fn append(self: *AceDsparkDrafter, pool: *q4.ThreadPool, taps: []const f32, n_pos: usize) void {
        var proj: [HIDDEN]f32 = undefined;
        var norm_h: [HIDDEN]f32 = undefined;
        var xnorm: [HIDDEN]f32 = undefined;
        var kv_buf: [1024]f32 = undefined;

        for (0..n_pos) |p| {
            const pos = self.context + p;
            if (pos >= self.max_ctx) break;
            alm.matvecPlanarQ8Slice(pool, self.fc_q8p, HIDDEN, 0, HIDDEN, taps[p * 5 * HIDDEN .. (p + 1) * 5 * HIDDEN], &proj);
            q4.rmsNorm(&norm_h, &proj, self.hidden_norm, self.rms_eps);

            for (0..N_LAYERS) |li| {
                const dl = &self.layers[li];
                q4.rmsNorm(&xnorm, &norm_h, dl.in_norm, self.rms_eps);
                alm.matvecPlanarQ8Slice(pool, dl.kv_q8p, 1024, 0, 1024, &xnorm, &kv_buf);
                for (0..N_KV) |kh| {
                    var k_h: [HEAD_DIM]f32 = undefined;
                    q4.rmsNorm(&k_h, kv_buf[kh * HEAD_DIM .. (kh + 1) * HEAD_DIM], dl.k_norm, self.rms_eps);
                    alm.applyHalfRope(&k_h, pos, HEAD_DIM, self.rope_theta);
                    for (0..HEAD_DIM) |d| {
                        self.k_cache[li][pos * KV_DIM + kh * HEAD_DIM + d] = f32ToF16(k_h[d]);
                        self.v_cache[li][pos * KV_DIM + kh * HEAD_DIM + d] = f32ToF16(kv_buf[KV_DIM + kh * HEAD_DIM + d]);
                    }
                }
            }
        }
        self.context = @min(self.context + n_pos, self.max_ctx);
    }

    /// Propose `count` (<= 8) music tokens after `anchor` using non-causal 5L attention + Markov head.
    pub fn draftGreedy(
        self: *AceDsparkDrafter,
        lm: *alm.AceMusicLmEngine,
        anchor: u32,
        count: usize,
        out_tokens: []u32,
    ) void {
        const c = @min(count, BLOCK_SIZE);
        for (0..c) |r| {
            const tid = if (r == 0) anchor else MASK_TOKEN_ID;
            lm.embedRow(tid, self.blk_xnorm[r * HIDDEN .. (r + 1) * HIDDEN]);
            q4.rmsNorm(self.blk_hidden[r * HIDDEN .. (r + 1) * HIDDEN], self.blk_xnorm[r * HIDDEN .. (r + 1) * HIDDEN], self.hidden_norm, self.rms_eps);
        }

        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));
        const gqa = N_HEADS / N_KV;

        for (0..N_LAYERS) |li| {
            const dl = &self.layers[li];
            var q_all: [BLOCK_SIZE][N_HEADS][HEAD_DIM]f32 = undefined;
            var k_anc: [N_KV][HEAD_DIM]f32 = undefined;
            var v_anc: [N_KV][HEAD_DIM]f32 = undefined;

            for (0..c) |r| {
                const xn = self.blk_xnorm[r * HIDDEN .. (r + 1) * HIDDEN];
                q4.rmsNorm(xn, self.blk_hidden[r * HIDDEN .. (r + 1) * HIDDEN], dl.in_norm, self.rms_eps);
                var q_flat: [HIDDEN]f32 = undefined;
                alm.matvecPlanarQ8Slice(&lm.pool, dl.q_q8p, HIDDEN, 0, HIDDEN, xn, &q_flat);
                for (0..N_HEADS) |h| {
                    q4.rmsNorm(&q_all[r][h], q_flat[h * HEAD_DIM .. (h + 1) * HEAD_DIM], dl.q_norm, self.rms_eps);
                    alm.applyHalfRope(&q_all[r][h], self.context + r, HEAD_DIM, self.rope_theta);
                }
                if (r == 0) {
                    var kv_flat: [1024]f32 = undefined;
                    alm.matvecPlanarQ8Slice(&lm.pool, dl.kv_q8p, 1024, 0, 1024, xn, &kv_flat);
                    for (0..N_KV) |kh| {
                        q4.rmsNorm(&k_anc[kh], kv_flat[kh * HEAD_DIM .. (kh + 1) * HEAD_DIM], dl.k_norm, self.rms_eps);
                        alm.applyHalfRope(&k_anc[kh], self.context, HEAD_DIM, self.rope_theta);
                        @memcpy(&v_anc[kh], kv_flat[KV_DIM + kh * HEAD_DIM .. KV_DIM + (kh + 1) * HEAD_DIM]);
                    }
                }
            }

            // Non-causal attention over cache[:context] + anchor_kv
            for (0..c) |r| {
                var attn_flat: [HIDDEN]f32 = undefined;
                for (0..N_HEADS) |h| {
                    const kh = h / gqa;
                    var m_i: f32 = -std.math.inf(f32);
                    var l_i: f32 = 0.0;
                    var acc: [HEAD_DIM]f32 = @splat(0.0);
                    for (0..self.context + 1) |t| {
                        var dot: f32 = 0.0;
                        if (t < self.context) {
                            const kr = self.k_cache[li][t * KV_DIM + kh * HEAD_DIM .. t * KV_DIM + (kh + 1) * HEAD_DIM];
                            for (0..HEAD_DIM) |d| dot += q_all[r][h][d] * f16ToF32(kr[d]);
                        } else {
                            for (0..HEAD_DIM) |d| dot += q_all[r][h][d] * k_anc[kh][d];
                        }
                        const s = dot * scale;
                        const m_new = @max(m_i, s);
                        const alpha = @exp(m_i - m_new);
                        const p = @exp(s - m_new);
                        l_i = l_i * alpha + p;
                        if (t < self.context) {
                            const vr = self.v_cache[li][t * KV_DIM + kh * HEAD_DIM .. t * KV_DIM + (kh + 1) * HEAD_DIM];
                            for (0..HEAD_DIM) |d| acc[d] = acc[d] * alpha + p * f16ToF32(vr[d]);
                        } else {
                            for (0..HEAD_DIM) |d| acc[d] = acc[d] * alpha + p * v_anc[kh][d];
                        }
                        m_i = m_new;
                    }
                    const inv_l = 1.0 / l_i;
                    for (0..HEAD_DIM) |d| attn_flat[h * HEAD_DIM + d] = acc[d] * inv_l;
                }
                var o_out: [HIDDEN]f32 = undefined;
                alm.matvecPlanarQ8Slice(&lm.pool, dl.o_q8p, HIDDEN, 0, HIDDEN, &attn_flat, &o_out);
                const hr = self.blk_hidden[r * HIDDEN .. (r + 1) * HIDDEN];
                for (0..HIDDEN) |d| hr[d] += o_out[d];

                // MLP
                const xn = self.blk_xnorm[r * HIDDEN .. (r + 1) * HIDDEN];
                q4.rmsNorm(xn, hr, dl.post_norm, self.rms_eps);
                var gu: [2 * FF_DIM]f32 = undefined;
                alm.matvecDual8OrIron(&lm.pool, dl.mlp_gu, xn, &gu, 2 * FF_DIM, HIDDEN, 8);
                for (0..FF_DIM) |i| {
                    const g = gu[i];
                    gu[i] = (g / (1.0 + @exp(-g))) * gu[FF_DIM + i];
                }
                var dn0: [HIDDEN]f32 = undefined;
                var dn1: [HIDDEN]f32 = undefined;
                alm.matvecDual8OrIron(&lm.pool, dl.mlp_dn0, gu[0..4096], &dn0, HIDDEN, 4096, 4);
                alm.matvecPlanarQ8Slice(&lm.pool, dl.mlp_dn1_q8p, HIDDEN, 0, HIDDEN, gu[4096..6144], &dn1);
                for (0..HIDDEN) |d| hr[d] += dn0[d] + dn1[d];
            }
        }

        // Score music rows + EOS, then sequential Markov chain
        var prev: u32 = anchor;
        for (0..c) |r| {
            const xn = self.blk_xnorm[r * HIDDEN .. (r + 1) * HIDDEN];
            q4.rmsNorm(xn, self.blk_hidden[r * HIDDEN .. (r + 1) * HIDDEN], self.norm, self.rms_eps);
            const row_logits = self.blk_logits[r * N_MUSIC_ROWS .. (r + 1) * N_MUSIC_ROWS];
            alm.matvecPlanarQ8Slice(&lm.pool, lm.embed_q8p, lm.vocab_size, self.music_first, 32768, xn, row_logits[0..32768]);
            alm.matvecPlanarQ8Slice(&lm.pool, lm.embed_q8p, lm.vocab_size, self.eos_id, 1, xn, row_logits[32768..32769]);

            const w1_row = self.markov_w1_f16[@as(usize, prev) * MARKOV_RANK .. (@as(usize, prev) + 1) * MARKOV_RANK];
            var w1_f: [MARKOV_RANK]f32 align(64) = undefined;
            for (0..MARKOV_RANK) |k| w1_f[k] = f16ToF32(w1_row[k]);

            var scores: [N_MUSIC_ROWS]f32 = undefined;
            const MCtx = struct {
                w2: []align(1) const u16,
                w1: *const [MARKOV_RANK]f32,
                logits: []const f32,
                scores: []f32,
                fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                    const mc: *const @This() = @ptrCast(@alignCast(raw));
                    const V16 = @Vector(16, f32);
                    for (r0..r1) |m_idx| {
                        const w2_row = mc.w2[m_idx * MARKOV_RANK .. (m_idx + 1) * MARKOV_RANK];
                        var acc: V16 = @splat(0.0);
                        var k: usize = 0;
                        while (k < MARKOV_RANK) : (k += 16) {
                            var w2v: V16 = undefined;
                            inline for (0..16) |j| w2v[j] = f16ToF32(w2_row[k + j]);
                            acc = @mulAdd(V16, w2v, @as(V16, mc.w1[k..][0..16].*), acc);
                        }
                        mc.scores[m_idx] = mc.logits[m_idx] + @reduce(.Add, acc);
                    }
                }
            };
            const mctx = MCtx{ .w2 = self.markov_w2_f16[0 .. N_MUSIC_ROWS * MARKOV_RANK], .w1 = &w1_f, .logits = row_logits, .scores = &scores };
            lm.pool.parallelForStep(N_MUSIC_ROWS, 256, MCtx.run, @ptrCast(&mctx));

            var best_idx: usize = 0;
            var best_val: f32 = -std.math.inf(f32);
            for (0..N_MUSIC_ROWS) |m_idx| {
                if (scores[m_idx] > best_val) {
                    best_val = scores[m_idx];
                    best_idx = m_idx;
                }
            }
            const tok_id: u32 = if (best_idx == 32768) self.eos_id else self.music_first + @as(u32, @intCast(best_idx));
            out_tokens[r] = tok_id;
            prev = tok_id;
        }
    }

    /// Propose `count` (<= 8) music tokens stochastically using `buildFilteredDist` + `sampleFromDist`.
    pub fn draftStochastic(
        self: *AceDsparkDrafter,
        lm: *alm.AceMusicLmEngine,
        anchor: u32,
        count: usize,
        rng: *std.Random.DefaultPrng,
        hist: []const u32,
        temp: f32,
        top_k: usize,
        top_p: f32,
        penalty: f32,
        window: usize,
        out_tokens: []u32,
        out_dists: []SparseProbDist,
    ) void {
        const c = @min(count, BLOCK_SIZE);
        for (0..c) |r| {
            const tid = if (r == 0) anchor else MASK_TOKEN_ID;
            lm.embedRow(tid, self.blk_xnorm[r * HIDDEN .. (r + 1) * HIDDEN]);
            q4.rmsNorm(self.blk_hidden[r * HIDDEN .. (r + 1) * HIDDEN], self.blk_xnorm[r * HIDDEN .. (r + 1) * HIDDEN], self.hidden_norm, self.rms_eps);
        }

        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));
        const gqa = N_HEADS / N_KV;

        for (0..N_LAYERS) |li| {
            const dl = &self.layers[li];
            var q_all: [BLOCK_SIZE][N_HEADS][HEAD_DIM]f32 = undefined;
            var k_anc: [N_KV][HEAD_DIM]f32 = undefined;
            var v_anc: [N_KV][HEAD_DIM]f32 = undefined;

            for (0..c) |r| {
                const xn = self.blk_xnorm[r * HIDDEN .. (r + 1) * HIDDEN];
                q4.rmsNorm(xn, self.blk_hidden[r * HIDDEN .. (r + 1) * HIDDEN], dl.in_norm, self.rms_eps);
                var q_flat: [HIDDEN]f32 = undefined;
                alm.matvecPlanarQ8Slice(&lm.pool, dl.q_q8p, HIDDEN, 0, HIDDEN, xn, &q_flat);
                for (0..N_HEADS) |h| {
                    q4.rmsNorm(&q_all[r][h], q_flat[h * HEAD_DIM .. (h + 1) * HEAD_DIM], dl.q_norm, self.rms_eps);
                    alm.applyHalfRope(&q_all[r][h], self.context + r, HEAD_DIM, self.rope_theta);
                }
                if (r == 0) {
                    var kv_flat: [1024]f32 = undefined;
                    alm.matvecPlanarQ8Slice(&lm.pool, dl.kv_q8p, 1024, 0, 1024, xn, &kv_flat);
                    for (0..N_KV) |kh| {
                        q4.rmsNorm(&k_anc[kh], kv_flat[kh * HEAD_DIM .. (kh + 1) * HEAD_DIM], dl.k_norm, self.rms_eps);
                        alm.applyHalfRope(&k_anc[kh], self.context, HEAD_DIM, self.rope_theta);
                        @memcpy(&v_anc[kh], kv_flat[KV_DIM + kh * HEAD_DIM .. KV_DIM + (kh + 1) * HEAD_DIM]);
                    }
                }
            }

            for (0..c) |r| {
                var attn_flat: [HIDDEN]f32 = undefined;
                for (0..N_HEADS) |h| {
                    const kh = h / gqa;
                    var m_i: f32 = -std.math.inf(f32);
                    var l_i: f32 = 0.0;
                    var acc: [HEAD_DIM]f32 = @splat(0.0);
                    for (0..self.context + 1) |t| {
                        var dot: f32 = 0.0;
                        if (t < self.context) {
                            const kr = self.k_cache[li][t * KV_DIM + kh * HEAD_DIM .. t * KV_DIM + (kh + 1) * HEAD_DIM];
                            for (0..HEAD_DIM) |d| dot += q_all[r][h][d] * f16ToF32(kr[d]);
                        } else {
                            for (0..HEAD_DIM) |d| dot += q_all[r][h][d] * k_anc[kh][d];
                        }
                        const s = dot * scale;
                        const m_new = @max(m_i, s);
                        const alpha = @exp(m_i - m_new);
                        const p = @exp(s - m_new);
                        l_i = l_i * alpha + p;
                        if (t < self.context) {
                            const vr = self.v_cache[li][t * KV_DIM + kh * HEAD_DIM .. t * KV_DIM + (kh + 1) * HEAD_DIM];
                            for (0..HEAD_DIM) |d| acc[d] = acc[d] * alpha + p * f16ToF32(vr[d]);
                        } else {
                            for (0..HEAD_DIM) |d| acc[d] = acc[d] * alpha + p * v_anc[kh][d];
                        }
                        m_i = m_new;
                    }
                    const inv_l = 1.0 / l_i;
                    for (0..HEAD_DIM) |d| attn_flat[h * HEAD_DIM + d] = acc[d] * inv_l;
                }
                var o_out: [HIDDEN]f32 = undefined;
                alm.matvecPlanarQ8Slice(&lm.pool, dl.o_q8p, HIDDEN, 0, HIDDEN, &attn_flat, &o_out);
                const hr = self.blk_hidden[r * HIDDEN .. (r + 1) * HIDDEN];
                for (0..HIDDEN) |d| hr[d] += o_out[d];

                const xn = self.blk_xnorm[r * HIDDEN .. (r + 1) * HIDDEN];
                q4.rmsNorm(xn, hr, dl.post_norm, self.rms_eps);
                var gu: [2 * FF_DIM]f32 = undefined;
                alm.matvecDual8OrIron(&lm.pool, dl.mlp_gu, xn, &gu, 2 * FF_DIM, HIDDEN, 8);
                for (0..FF_DIM) |i| {
                    const g = gu[i];
                    gu[i] = (g / (1.0 + @exp(-g))) * gu[FF_DIM + i];
                }
                var dn0: [HIDDEN]f32 = undefined;
                var dn1: [HIDDEN]f32 = undefined;
                alm.matvecDual8OrIron(&lm.pool, dl.mlp_dn0, gu[0..4096], &dn0, HIDDEN, 4096, 4);
                alm.matvecPlanarQ8Slice(&lm.pool, dl.mlp_dn1_q8p, HIDDEN, 0, HIDDEN, gu[4096..6144], &dn1);
                for (0..HIDDEN) |d| hr[d] += dn0[d] + dn1[d];
            }
        }

        var prev: u32 = anchor;
        var temp_hist: [64]u32 = undefined;
        const h_tail = @min(hist.len, 50);
        if (h_tail > 0) @memcpy(temp_hist[0..h_tail], hist[hist.len - h_tail ..]);

        for (0..c) |r| {
            const xn = self.blk_xnorm[r * HIDDEN .. (r + 1) * HIDDEN];
            q4.rmsNorm(xn, self.blk_hidden[r * HIDDEN .. (r + 1) * HIDDEN], self.norm, self.rms_eps);
            const row_logits = self.blk_logits[r * N_MUSIC_ROWS .. (r + 1) * N_MUSIC_ROWS];
            alm.matvecPlanarQ8Slice(&lm.pool, lm.embed_q8p, lm.vocab_size, self.music_first, 32768, xn, row_logits[0..32768]);
            alm.matvecPlanarQ8Slice(&lm.pool, lm.embed_q8p, lm.vocab_size, self.eos_id, 1, xn, row_logits[32768..32769]);

            const w1_row = self.markov_w1_f16[@as(usize, prev) * MARKOV_RANK .. (@as(usize, prev) + 1) * MARKOV_RANK];
            var w1_f: [MARKOV_RANK]f32 align(64) = undefined;
            for (0..MARKOV_RANK) |k| w1_f[k] = f16ToF32(w1_row[k]);

            var scores: [N_MUSIC_ROWS]f32 = undefined;
            const MCtx = struct {
                w2: []align(1) const u16,
                w1: *const [MARKOV_RANK]f32,
                logits: []const f32,
                scores: []f32,
                fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                    const mc: *const @This() = @ptrCast(@alignCast(raw));
                    const V16 = @Vector(16, f32);
                    for (r0..r1) |m_idx| {
                        const w2_row = mc.w2[m_idx * MARKOV_RANK .. (m_idx + 1) * MARKOV_RANK];
                        var acc: V16 = @splat(0.0);
                        var k: usize = 0;
                        while (k < MARKOV_RANK) : (k += 16) {
                            var w2v: V16 = undefined;
                            inline for (0..16) |j| w2v[j] = f16ToF32(w2_row[k + j]);
                            acc = @mulAdd(V16, w2v, @as(V16, mc.w1[k..][0..16].*), acc);
                        }
                        mc.scores[m_idx] = mc.logits[m_idx] + @reduce(.Add, acc);
                    }
                }
            };
            const mctx = MCtx{ .w2 = self.markov_w2_f16[0 .. N_MUSIC_ROWS * MARKOV_RANK], .w1 = &w1_f, .logits = row_logits, .scores = &scores };
            lm.pool.parallelForStep(N_MUSIC_ROWS, 256, MCtx.run, @ptrCast(&mctx));

            out_dists[r] = buildFilteredDist(&scores, self.music_first, self.eos_id, temp_hist[0 .. h_tail + r], temp, top_k, top_p, penalty, window);
            const tok_id = sampleFromDist(rng, &out_dists[r]);
            out_tokens[r] = tok_id;
            if (h_tail + r < temp_hist.len) temp_hist[h_tail + r] = tok_id;
            prev = tok_id;
        }
    }
};

pub const SparseProbDist = struct {
    ids: [128]u32 = @splat(0),
    probs: [128]f32 = @splat(0.0),
    len: usize = 0,

    pub fn probOf(self: *const SparseProbDist, id: u32) f32 {
        for (0..self.len) |i| {
            if (self.ids[i] == id) return self.probs[i];
        }
        return 0.0;
    }
};

pub fn buildFilteredDist(
    logits_music_eos: []const f32,
    music_first: u32,
    eos_id: u32,
    hist: []const u32,
    temp: f32,
    top_k: usize,
    top_p: f32,
    penalty: f32,
    window: usize,
) SparseProbDist {
    const k = @min(@max(top_k, 1), 128);
    const inv_t: f32 = if (temp > 1e-4) 1.0 / temp else 1.0;

    const Cand = struct { id: u32, v: f32 };
    var top: [128]Cand = undefined;
    var n_top: usize = 0;
    var min_pos: usize = 0;
    var min_val: f32 = std.math.inf(f32);

    const h_start = if (window > 0 and hist.len > window) hist.len - window else 0;
    const h_slice = hist[h_start..];

    for (logits_music_eos, 0..) |raw_v, idx| {
        const tid: u32 = if (idx == logits_music_eos.len - 1) eos_id else music_first + @as(u32, @intCast(idx));
        var v = raw_v;
        if (penalty > 1.0001) {
            for (h_slice) |ht| {
                if (ht == tid) {
                    v = if (v > 0.0) v / penalty else v * penalty;
                    break;
                }
            }
        }
        v *= inv_t;
        if (n_top < k) {
            top[n_top] = .{ .id = tid, .v = v };
            if (v < min_val) {
                min_val = v;
                min_pos = n_top;
            }
            n_top += 1;
        } else if (v > min_val) {
            top[min_pos] = .{ .id = tid, .v = v };
            min_val = top[0].v;
            min_pos = 0;
            for (1..n_top) |j| {
                if (top[j].v < min_val) {
                    min_val = top[j].v;
                    min_pos = j;
                }
            }
        }
    }

    std.sort.block(Cand, top[0..n_top], {}, struct {
        fn lessThan(_: void, ca: Cand, cb: Cand) bool {
            return ca.v > cb.v;
        }
    }.lessThan);

    var dist = SparseProbDist{};
    const max_v = top[0].v;
    var sum: f32 = 0.0;
    for (0..n_top) |i| {
        const p = @exp(top[i].v - max_v);
        dist.ids[i] = top[i].id;
        dist.probs[i] = p;
        sum += p;
    }
    const inv_sum = 1.0 / @max(sum, 1e-12);
    var cum: f32 = 0.0;
    var keep: usize = 0;
    for (0..n_top) |i| {
        dist.probs[i] *= inv_sum;
        cum += dist.probs[i];
        keep += 1;
        if (cum >= top_p) break;
    }
    var renorm: f32 = 0.0;
    for (0..keep) |i| renorm += dist.probs[i];
    const inv_r = 1.0 / @max(renorm, 1e-12);
    for (0..keep) |i| dist.probs[i] *= inv_r;
    dist.len = keep;
    return dist;
}

pub fn sampleFromDist(rng: *std.Random.DefaultPrng, dist: *const SparseProbDist) u32 {
    if (dist.len == 0) return 0;
    var r = rng.random().float(f32);
    for (0..dist.len) |i| {
        r -= dist.probs[i];
        if (r <= 0.0) return dist.ids[i];
    }
    return dist.ids[dist.len - 1];
}

pub fn sampleResidual(rng: *std.Random.DefaultPrng, p: *const SparseProbDist, q: *const SparseProbDist) u32 {
    var res_p: [128]f32 = undefined;
    var sum: f32 = 0.0;
    for (0..p.len) |i| {
        const diff = @max(@as(f32, 0.0), p.probs[i] - q.probOf(p.ids[i]));
        res_p[i] = diff;
        sum += diff;
    }
    if (sum <= 1e-12) return sampleFromDist(rng, p);
    var r = rng.random().float(f32) * sum;
    for (0..p.len) |i| {
        r -= res_p[i];
        if (r <= 0.0) return p.ids[i];
    }
    return p.ids[p.len - 1];
}

pub const SpeculativeStats = struct {
    accepted: usize = 0,
    drafted: usize = 0,
    rounds: usize = 0,
};

pub const SpeculativeProgressCb = *const fn (ctx: ?*anyopaque, generated: usize, total: usize) void;

pub fn generateMusicTokensSpeculative(
    a: std.mem.Allocator,
    lm: *alm.AceMusicLmEngine,
    drafter: *AceDsparkDrafter,
    pos_ptr: *usize,
    max_music: usize,
    rng: *std.Random.DefaultPrng,
    mus_hist: *std.ArrayList(u32),
    mus_ids: *std.ArrayList(u32),
    temp: f32,
    top_k: usize,
    top_p: f32,
    penalty: f32,
    window: usize,
    prog_cb: ?SpeculativeProgressCb,
    prog_ctx: ?*anyopaque,
) !SpeculativeStats {
    var stats = SpeculativeStats{};
    if (max_music == 0) return stats;

    var lm_scores: [N_MUSIC_ROWS]f32 = undefined;
    const extractLmScores = struct {
        fn f(l: *alm.AceMusicLmEngine, out: *[N_MUSIC_ROWS]f32) void {
            @memcpy(out[0..32768], l.logits[l.music_first .. l.music_first + 32768]);
            out[32768] = l.logits[l.eos_id];
        }
    }.f;

    // 1. Sample initial anchor from Stage-2 prefill hidden state
    lm.computeLogits(lm.cur[0..2048], true);
    extractLmScores(lm, &lm_scores);
    const d0 = buildFilteredDist(&lm_scores, lm.music_first, lm.eos_id, mus_hist.items, temp, top_k, top_p, penalty, window);
    var anchor = sampleFromDist(rng, &d0);
    if (anchor == lm.eos_id) return stats;
    try mus_hist.append(a, anchor);
    if (anchor >= lm.music_first and anchor <= lm.music_last) try mus_ids.append(a, anchor - lm.music_first);
    if (prog_cb) |cb| cb(prog_ctx, mus_ids.items.len, max_music);

    var hidden_b: [4 * HIDDEN]f32 = undefined;
    var drafts: [3]u32 = undefined;
    var draft_dists: [3]SparseProbDist = undefined;

    while (mus_ids.items.len < max_music and anchor != lm.eos_id) {
        const c: usize = @min(@as(usize, 3), max_music - mus_ids.items.len);
        drafter.draftStochastic(lm, anchor, c, rng, mus_hist.items, temp, top_k, top_p, penalty, window, drafts[0..c], draft_dists[0..c]);

        var verify_toks: [4]u32 = .{ anchor, anchor, anchor, anchor };
        for (0..c) |r| verify_toks[r + 1] = drafts[r];

        lm.snapshotState();
        lm.stepVerifyB(&verify_toks, pos_ptr.*, lm.taps_buf[0 .. 4 * 5 * HIDDEN], &hidden_b);

        var acc: usize = 0;
        var next_anchor: u32 = lm.eos_id;
        var hit_eos = false;

        var temp_hist: [64]u32 = undefined;
        const h_tail = @min(mus_hist.items.len, 50);
        if (h_tail > 0) @memcpy(temp_hist[0..h_tail], mus_hist.items[mus_hist.items.len - h_tail ..]);

        const c_end: usize = c + 1;
        for (0..c_end) |r| {
            lm.computeLogits(hidden_b[r * HIDDEN .. (r + 1) * HIDDEN], true);
            extractLmScores(lm, &lm_scores);
            const p_r = buildFilteredDist(&lm_scores, lm.music_first, lm.eos_id, temp_hist[0 .. h_tail + r], temp, top_k, top_p, penalty, window);
            if (r < c) {
                const d_tok = drafts[r];
                const p_x = p_r.probOf(d_tok);
                const q_x = draft_dists[r].probOf(d_tok);
                const u = rng.random().float(f32);
                if (q_x > 0.0 and u * q_x < p_x) {
                    acc += 1;
                    if (h_tail + r < temp_hist.len) temp_hist[h_tail + r] = d_tok;
                    if (d_tok == lm.eos_id) {
                        hit_eos = true;
                        break;
                    }
                } else {
                    next_anchor = sampleResidual(rng, &p_r, &draft_dists[r]);
                    break;
                }
            } else {
                next_anchor = sampleFromDist(rng, &p_r);
            }
        }

        if (acc < 3) {
            lm.restoreState(pos_ptr.*);
            for (0..acc + 1) |r| {
                lm.stepToken(verify_toks[r], pos_ptr.* + r, lm.taps_buf[r * 5 * HIDDEN .. (r + 1) * 5 * HIDDEN]);
            }
        }
        drafter.append(&lm.pool, lm.taps_buf[0 .. (acc + 1) * 5 * HIDDEN], acc + 1);
        pos_ptr.* += acc + 1;

        for (0..acc) |r| {
            const tid = drafts[r];
            if (tid == lm.eos_id) {
                hit_eos = true;
                break;
            }
            try mus_hist.append(a, tid);
            if (tid >= lm.music_first and tid <= lm.music_last) try mus_ids.append(a, tid - lm.music_first);
        }
        if (!hit_eos and mus_ids.items.len < max_music and next_anchor != lm.eos_id) {
            try mus_hist.append(a, next_anchor);
            if (next_anchor >= lm.music_first and next_anchor <= lm.music_last) try mus_ids.append(a, next_anchor - lm.music_first);
        }

        stats.drafted += c;
        stats.accepted += acc;
        stats.rounds += 1;
        anchor = next_anchor;
        if (prog_cb) |cb| cb(prog_ctx, mus_ids.items.len, max_music);
        if (hit_eos) break;
    }
    return stats;
}

fn getBytes(xf: *const xfmt.XdnaFile, name: []const u8) ?[]const u8 {
    const tv = xf.findTensor(name) orelse return null;
    return tv.data;
}
fn getF32(xf: *const xfmt.XdnaFile, name: []const u8) ?[]const f32 {
    const tv = xf.findTensor(name) orelse return null;
    const fp: [*]const f32 = @ptrCast(@alignCast(tv.data.ptr));
    return fp[0 .. tv.data.len / 4];
}

inline fn f32ToF16(x: f32) u16 { return @bitCast(@as(f16, @floatCast(x))); }

inline fn f16ToF32(u: u16) f32 { return @floatCast(@as(f16, @bitCast(u))); }

test "buildFilteredDist sums to 1 and applies penalty" {
    var logits: [8]f32 = @splat(0.0);
    logits[0] = 5.0;
    logits[1] = 4.5;
    logits[2] = 4.0;
    const hist = [_]u32{100};
    const d = buildFilteredDist(&logits, 100, 999, &hist, 1.0, 4, 0.99, 2.0, 10);
    try std.testing.expect(d.len >= 2);
    var sum: f32 = 0.0;
    for (0..d.len) |i| sum += d.probs[i];
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-4);
    try std.testing.expect(d.probOf(101) > d.probOf(100));
}

test "sampleResidual handles identical and disjoint distributions" {
    var rng = std.Random.DefaultPrng.init(123);
    var p = SparseProbDist{ .len = 2 };
    p.ids[0] = 10;
    p.ids[1] = 20;
    p.probs[0] = 0.7;
    p.probs[1] = 0.3;

    // Identical p == q -> residual is zero, falls back to p
    const s1 = sampleResidual(&rng, &p, &p);
    try std.testing.expect(s1 == 10 or s1 == 20);

    // Disjoint q -> always samples from p's support
    var q = SparseProbDist{ .len = 1 };
    q.ids[0] = 30;
    q.probs[0] = 1.0;
    for (0..10) |_| {
        const s2 = sampleResidual(&rng, &p, &q);
        try std.testing.expect(s2 == 10 or s2 == 20);
    }
}
