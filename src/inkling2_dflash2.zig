//! `inkling2_dflash2` — `incoai/Inkling-2-Mini-DFlash2` (`arch="inkling2_dflash2"`) `B=8`
//! Block-Diffusion Speculative Drafter + Verification Engine for `Inkling-2-Mini`.
//!
//! Architecture:
//!   - 5 bidirectional GQA layers (`H=2304, FF=6912, 32Q/8KV, head_dim=128, sliding_window=2048, is_causal=false, B=8`).
//!   - Context injection from target visits `{5, 23, 41, 48}` (`9216`-dim -> `fc.q8p` -> `enc_norm` -> `2112`-row F16 ring).
//!   - 2-tap grouped dynamic causal convolutions (`group=16`, `side=0` in, `side=1` residual+norm).
//!   - `selector_softcap_mode = "after_correction"` (`30.0 * tanh((u + edge) / 30.0)`), `TOP_K=16`, `RANK=256`.

const std = @import("std");
const hrx = @import("hrx.zig");
const xfmt = @import("xdna_format.zig");
const q4 = @import("qwen4_ops.zig");
const samp = @import("sampling.zig");
const df2 = @import("dflash2_npu.zig");
const ink = @import("inkling2_npu.zig");
const win = hrx.win;

const V8 = @Vector(8, f32);
const V16 = @Vector(16, f32);

pub const HIDDEN: usize = 2304;
pub const FF_DIM: usize = 6912;
pub const N_LAYERS: usize = 5;
pub const N_HEADS: usize = 32;
pub const N_KV: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = N_HEADS * HEAD_DIM; // 4096
pub const KV_DIM: usize = N_KV * HEAD_DIM; // 1024
pub const QKV_ROWS: usize = Q_DIM + 2 * KV_DIM; // 6144
pub const BLOCK_SIZE: usize = 8;
pub const MASK_ROWS: usize = 7;
pub const MASK_TOK: u32 = 200056;
pub const CONV_GROUP: usize = 16;
pub const GROUPS: usize = HIDDEN / CONV_GROUP; // 144
pub const CONV_COEF: usize = 4 * GROUPS; // 576
pub const FEAT_DIM: usize = 4 * HIDDEN; // 9216
pub const SEL_RANK: usize = 256;
pub const SEL_TOPK: usize = 16;
pub const WINDOW: usize = 2048;
pub const RING_CAP: usize = WINDOW + 64; // 2112
pub const ROPE_THETA: f32 = 10000.0;
pub const VOCAB_UNPADDED: usize = 200058;
pub const FINAL_SOFTCAP: f32 = 30.0;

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

fn sliceAs(comptime T: type, tv: xfmt.TensorView) []const T {
    return std.mem.bytesAsSlice(T, @as([]align(@alignOf(T)) const u8, @alignCast(tv.data)));
}

pub const Inkling2DFlash2Layer = struct {
    in_norm: [HIDDEN]f32,
    post_norm: [HIDDEN]f32,
    q_norm: [HEAD_DIM]f32,
    k_norm: [HEAD_DIM]f32,
    aconv_base: [4 * HIDDEN]f32,
    aconv_proj_q8p: []const u8,
    qkv_q8p: []const u8,
    wo_q8p: []const u8,
    fconv_base: [4 * HIDDEN]f32,
    fconv_proj_q8p: []const u8,
    mlp_gu_q8p: []const u8,
    mlp_dn_q8p: []const u8,
};

pub const Inkling2DFlash2State = struct {
    k_ring: [N_LAYERS][]f16 = @splat(&.{}),
    v_ring: [N_LAYERS][]f16 = @splat(&.{}),
    first_pos: usize = 0,
    valid_end: usize = 0,
    costs: df2.Dflash2Costs = .{},
    cal_greedy: df2.Dflash2Calibration = df2.Dflash2Calibration.init(false),
    cal_sampled: df2.Dflash2Calibration = df2.Dflash2Calibration.init(true),
    rate_greedy: df2.Dflash2Rate = undefined,
    rate_sampled: df2.Dflash2Rate = undefined,

    pub fn init(a: std.mem.Allocator) !Inkling2DFlash2State {
        var costs = df2.Dflash2Costs.initFromEnv();
        costs.draft_ms = 22.0;
        costs.one = .{ 0.0, 90.0, 145.0, 175.0, 200.0, 250.0, 300.0, 345.0, 385.0 };
        var st = Inkling2DFlash2State{
            .costs = costs,
            .rate_greedy = df2.Dflash2Rate.init(costs),
            .rate_sampled = df2.Dflash2Rate.init(costs),
        };
        errdefer st.deinit(a);
        for (0..N_LAYERS) |l| {
            st.k_ring[l] = try a.alloc(f16, RING_CAP * KV_DIM);
            @memset(st.k_ring[l], 0.0);
            st.v_ring[l] = try a.alloc(f16, RING_CAP * KV_DIM);
            @memset(st.v_ring[l], 0.0);
        }
        return st;
    }

    pub fn deinit(self: *Inkling2DFlash2State, a: std.mem.Allocator) void {
        for (0..N_LAYERS) |l| {
            if (self.k_ring[l].len > 0) a.free(self.k_ring[l]);
            if (self.v_ring[l].len > 0) a.free(self.v_ring[l]);
            self.k_ring[l] = &.{};
            self.v_ring[l] = &.{};
        }
    }

    pub fn resetContext(self: *Inkling2DFlash2State) void {
        self.first_pos = 0;
        self.valid_end = 0;
        self.cal_sampled = df2.Dflash2Calibration.init(true);
        self.rate_sampled = df2.Dflash2Rate.init(self.costs);
    }

    pub fn chooseDraftWidth(self: *const Inkling2DFlash2State, top_probs: *const [MASK_ROWS]f32, max_drafts: usize, context_pos: usize, sampled: bool) usize {
        const n = @min(MASK_ROWS, max_drafts);
        if (n == 0) return 0;
        if (comptime hrx.is_supported) {
            var buf: [32]u8 = undefined;
            const en = win.GetEnvironmentVariableA("TRIHELIX_DFLASH_FIXED_W", &buf, 31);
            if (en > 0 and en < 31) {
                if (std.fmt.parseInt(usize, buf[0..en], 10)) |fw| {
                    if (fw >= 1 and fw <= n) return fw;
                } else |_| {}
            }
        }
        const cal = if (sampled) &self.cal_sampled else &self.cal_greedy;
        const rate = if (sampled) self.rate_sampled.rate else self.rate_greedy.rate;
        return df2.chooseWidthAtRate(top_probs, n, cal, &self.costs, context_pos, rate, true);
    }

    pub fn noteVerifyOutcome(self: *Inkling2DFlash2State, top_probs: *const [MASK_ROWS]f32, verified_w: usize, accepted_n: usize, stopped_on_eos: bool, context_pos: usize, sampled: bool) void {
        const keep = accepted_n + 1;
        if (self.valid_end > context_pos + keep) self.valid_end = context_pos + keep;
        if (verified_w == 0) return;
        const cal = if (sampled) &self.cal_sampled else &self.cal_greedy;
        const lim = @min(verified_w, accepted_n);
        for (0..lim) |i| cal.observe(top_probs[i], true);
        if (accepted_n < verified_w and !stopped_on_eos) cal.observe(top_probs[accepted_n], false);
        const rate_obj = if (sampled) &self.rate_sampled else &self.rate_greedy;
        rate_obj.observe(keep, verified_w, context_pos);
    }
};

pub const Inkling2DFlash2 = struct {
    a: std.mem.Allocator,
    xr: xfmt.XdnaFile,
    rms_eps: f32,
    vocab_pad4: usize,
    fc_q8p: []const u8,
    enc_norm: [HIDDEN]f32,
    out_norm: [HIDDEN]f32,
    sel_hidden_q8p: []const u8,
    sel_pred_q8p: []const u8,
    sel_succ_q8p: []const u8,
    layers: [N_LAYERS]Inkling2DFlash2Layer,
    mask_emb: [HIDDEN]f32,
    inv_freq: [HEAD_DIM / 2]f32,

    pub fn init(a: std.mem.Allocator, xdna_path: [*:0]const u8, target_eng: *const ink.Inkling2Engine) !*Inkling2DFlash2 {
        var xr = try xfmt.XdnaFile.openMmap(a, xdna_path);
        errdefer xr.close();

        const self = try a.create(Inkling2DFlash2);
        errdefer a.destroy(self);
        self.* = .{
            .a = a,
            .xr = xr,
            .rms_eps = xr.getF32("rms_eps") orelse 1e-6,
            .vocab_pad4 = 200060,
            .fc_q8p = xr.findTensor("fc.q8p").?.data,
            .enc_norm = undefined,
            .out_norm = undefined,
            .sel_hidden_q8p = xr.findTensor("sel_hidden.q8p").?.data,
            .sel_pred_q8p = xr.findTensor("pred_cb.q8p").?.data,
            .sel_succ_q8p = xr.findTensor("succ_cb.q8p").?.data,
            .layers = undefined,
            .mask_emb = undefined,
            .inv_freq = undefined,
        };
        @memcpy(&self.enc_norm, sliceAs(f32, xr.findTensor("enc_norm").?));
        @memcpy(&self.out_norm, sliceAs(f32, xr.findTensor("out_norm").?));
        target_eng.embedTokenNormed(MASK_TOK, &self.mask_emb);

        for (0..HEAD_DIM / 2) |i| {
            self.inv_freq[i] = 1.0 / std.math.pow(f32, ROPE_THETA, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(HEAD_DIM)));
        }

        var nb: [64]u8 = undefined;
        for (0..N_LAYERS) |l| {
            var lw: Inkling2DFlash2Layer = undefined;
            @memcpy(&lw.in_norm, sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.in_norm", .{l}) catch unreachable).?));
            @memcpy(&lw.post_norm, sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.post_norm", .{l}) catch unreachable).?));
            @memcpy(&lw.q_norm, sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.q_norm", .{l}) catch unreachable).?));
            @memcpy(&lw.k_norm, sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.k_norm", .{l}) catch unreachable).?));
            @memcpy(&lw.aconv_base, sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.aconv_base", .{l}) catch unreachable).?));
            lw.aconv_proj_q8p = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.aconv_proj.q8p", .{l}) catch unreachable).?.data;
            lw.qkv_q8p = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.qkv.q8p", .{l}) catch unreachable).?.data;
            lw.wo_q8p = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.wo.q8p", .{l}) catch unreachable).?.data;
            @memcpy(&lw.fconv_base, sliceAs(f32, xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.fconv_base", .{l}) catch unreachable).?));
            lw.fconv_proj_q8p = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.fconv_proj.q8p", .{l}) catch unreachable).?.data;
            lw.mlp_gu_q8p = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.mlp_gu.q8p", .{l}) catch unreachable).?.data;
            lw.mlp_dn_q8p = xr.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.mlp_dn.q8p", .{l}) catch unreachable).?.data;
            self.layers[l] = lw;
        }
        return self;
    }

    pub fn deinit(self: *Inkling2DFlash2) void {
        self.xr.close();
        self.a.destroy(self);
    }

    inline fn applyNeoxRope128(self: *const Inkling2DFlash2, x: *[HEAD_DIM]f32, pos: usize) void {
        const pf: f32 = @floatFromInt(pos);
        for (0..HEAD_DIM / 2) |i| {
            const ang = pf * self.inv_freq[i];
            const c = @cos(ang);
            const s = @sin(ang);
            const x0 = x[i];
            const x1 = x[HEAD_DIM / 2 + i];
            x[i] = x0 * c - x1 * s;
            x[HEAD_DIM / 2 + i] = x0 * s + x1 * c;
        }
    }

    pub fn injectCommitted(self: *const Inkling2DFlash2, pool: *q4.ThreadPool, st: *Inkling2DFlash2State, feats: []const [FEAT_DIM]f32, pos0: usize) void {
        const n = feats.len;
        if (n == 0) return;
        if (pos0 != st.valid_end and (pos0 < st.first_pos or pos0 < st.valid_end)) st.first_pos = pos0;
        const skip: usize = if (n > WINDOW) n - WINDOW else 0;
        var done: usize = skip;
        if (skip > 0 and pos0 + skip > st.first_pos) st.first_pos = pos0 + skip;

        var fq_q: [8][FEAT_DIM]i8 = undefined;
        var fq_dx: [8][FEAT_DIM / 32]f32 = undefined;
        var fq_b: [8][FEAT_DIM / 32]f32 = undefined;
        var c_enc: [8][HIDDEN]f32 = undefined;
        var cq_q: [8][HIDDEN]i8 = undefined;
        var cq_dx: [8][HIDDEN / 32]f32 = undefined;
        var cq_b: [8][HIDDEN / 32]f32 = undefined;

        while (done < n) {
            const m = @min(8, n - done);
            const p_base = pos0 + done;
            var f_refs: [8]q4.QuantXQ8Ref = undefined;
            for (0..m) |r| f_refs[r] = q4.quantizeXQ8(&feats[done + r], &fq_q[r], &fq_dx[r], &fq_b[r]);
            for (m..8) |r| f_refs[r] = f_refs[0];

            const FcCtx = struct {
                w_pl: []const u8,
                qxs: [8]q4.QuantXQ8Ref,
                m: usize,
                out: *[8][HIDDEN]f32,
                fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (g0..g1) |gi| {
                        const r0 = gi * 4;
                        const v8 = q4.dotQ8Planar4xB(8, FEAT_DIM, c.w_pl, HIDDEN, r0, c.qxs);
                        for (0..c.m) |t| inline for (0..4) |j| {
                            c.out[t][r0 + j] = v8[j][t];
                        };
                    }
                }
            };
            const fctx = FcCtx{ .w_pl = self.fc_q8p, .qxs = f_refs, .m = m, .out = &c_enc };
            pool.parallelFor(HIDDEN / 4, FcCtx.run, @ptrCast(&fctx));

            var c_refs: [8]q4.QuantXQ8Ref = undefined;
            for (0..m) |r| {
                q4.rmsNorm(&c_enc[r], &c_enc[r], &self.enc_norm, self.rms_eps);
                c_refs[r] = q4.quantizeXQ8(&c_enc[r], &cq_q[r], &cq_dx[r], &cq_b[r]);
            }
            for (m..8) |r| c_refs[r] = c_refs[0];

            const Kv5Ctx = struct {
                dr: *const Inkling2DFlash2,
                st: *Inkling2DFlash2State,
                qxs: [8]q4.QuantXQ8Ref,
                m: usize,
                p0: usize,
                fn run(l0: usize, l1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    var kv_raw: [8][2 * KV_DIM]f32 = undefined;
                    for (l0..l1) |l| {
                        const lw = &c.dr.layers[l];
                        var r: usize = 0;
                        while (r < 2 * KV_DIM) : (r += 4) {
                            const v8 = q4.dotQ8Planar4xB(8, HIDDEN, lw.qkv_q8p, QKV_ROWS, Q_DIM + r, c.qxs);
                            for (0..c.m) |t| inline for (0..4) |j| {
                                kv_raw[t][r + j] = v8[j][t];
                            };
                        }
                        for (0..c.m) |t| {
                            const pos = c.p0 + t;
                            const slot = pos % RING_CAP;
                            const k_vec = kv_raw[t][0..KV_DIM];
                            const v_vec = kv_raw[t][KV_DIM .. 2 * KV_DIM];
                            for (0..N_KV) |kh| {
                                const kh_s = k_vec[kh * HEAD_DIM .. (kh + 1) * HEAD_DIM];
                                q4.rmsNorm(kh_s, kh_s, &lw.k_norm, c.dr.rms_eps);
                                c.dr.applyNeoxRope128(kh_s[0..HEAD_DIM], pos);
                            }
                            q4.storeF32ToF16(c.st.k_ring[l][slot * KV_DIM .. (slot + 1) * KV_DIM], k_vec);
                            q4.storeF32ToF16(c.st.v_ring[l][slot * KV_DIM .. (slot + 1) * KV_DIM], v_vec);
                        }
                    }
                }
            };
            const kvctx = Kv5Ctx{ .dr = self, .st = st, .qxs = c_refs, .m = m, .p0 = p_base };
            pool.parallelForStep(N_LAYERS, 1, Kv5Ctx.run, @ptrCast(&kvctx));
            done += m;
        }
        st.valid_end = pos0 + n;
    }

    inline fn dynConvSide0(x_in: *const [BLOCK_SIZE][HIDDEN]f32, coef: *const [BLOCK_SIZE][CONV_COEF]f32, base_k: *const [4 * HIDDEN]f32, out: *[BLOCK_SIZE][HIDDEN]f32) void {
        const bk0 = base_k[0..HIDDEN];
        const bk1 = base_k[HIDDEN .. 2 * HIDDEN];
        for (0..BLOCK_SIZE) |r| {
            for (0..GROUPS) |g| {
                const w0_d: V16 = @splat(coef[r][0 * GROUPS + g]);
                const w1_d: V16 = @splat(coef[r][1 * GROUPS + g]);
                const col = g * 16;
                const w0 = @as(V16, bk0[col..][0..16].*) + w0_d;
                const w1 = @as(V16, bk1[col..][0..16].*) + w1_d;
                const xc: V16 = x_in[r][col..][0..16].*;
                if (r == 0) {
                    out[r][col..][0..16].* = w0 * xc;
                } else {
                    const xp: V16 = x_in[r - 1][col..][0..16].*;
                    out[r][col..][0..16].* = @mulAdd(V16, w0, xc, w1 * xp);
                }
            }
        }
    }

    inline fn convAddNormSide1(y_in: *const [BLOCK_SIZE][HIDDEN]f32, coef: *const [BLOCK_SIZE][CONV_COEF]f32, base_k: *const [4 * HIDDEN]f32, x_res: *[BLOCK_SIZE][HIDDEN]f32, norm_w: *const [HIDDEN]f32, eps: f32, h_out: *[BLOCK_SIZE][HIDDEN]f32) void {
        const bk2 = base_k[2 * HIDDEN .. 3 * HIDDEN];
        const bk3 = base_k[3 * HIDDEN .. 4 * HIDDEN];
        for (0..BLOCK_SIZE) |r| {
            for (0..GROUPS) |g| {
                const w0_d: V16 = @splat(coef[r][2 * GROUPS + g]);
                const w1_d: V16 = @splat(coef[r][3 * GROUPS + g]);
                const col = g * 16;
                const w0 = @as(V16, bk2[col..][0..16].*) + w0_d;
                const w1 = @as(V16, bk3[col..][0..16].*) + w1_d;
                const yc: V16 = y_in[r][col..][0..16].*;
                const cval: V16 = if (r == 0) w0 * yc else @mulAdd(V16, w0, yc, w1 * @as(V16, y_in[r - 1][col..][0..16].*));
                x_res[r][col..][0..16].* = @as(V16, x_res[r][col..][0..16].*) + cval;
            }
            q4.rmsNorm(&h_out[r], &x_res[r], norm_w, eps);
        }
    }

    fn dequantPlanarQ8Row256(planar: []const u8, n_rows: usize, row: usize, out: *[SEL_RANK]f32) void {
        const nb = SEL_RANK / 32; // 8
        const w_ptr = planar.ptr + row * SEL_RANK;
        const sc_ptr: [*]align(1) const u16 = @ptrCast(planar.ptr + n_rows * SEL_RANK + row * nb * 2);
        const xor80: @Vector(32, u8) = @splat(0x80);
        for (0..nb) |b| {
            const d: f32 = @bitCast(@as(u32, sc_ptr[b]) << 16);
            const dv: V16 = @splat(d);
            const w32: @Vector(32, u8) = w_ptr[b * 32 ..][0..32].* ^ xor80;
            const w_i8: @Vector(32, i8) = @bitCast(w32);
            const lo16: @Vector(16, i32) = @as(@Vector(16, i8), @shuffle(i8, w_i8, w_i8, @Vector(16, i32){ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }));
            const hi16: @Vector(16, i32) = @as(@Vector(16, i8), @shuffle(i8, w_i8, w_i8, @Vector(16, i32){ 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 }));
            out[b * 32 ..][0..16].* = @as(V16, @floatFromInt(lo16)) * dv;
            out[b * 32 + 16 ..][0..16].* = @as(V16, @floatFromInt(hi16)) * dv;
        }
    }

    pub fn propose(
        self: *const Inkling2DFlash2,
        pool: *q4.ThreadPool,
        target_eng: *const ink.Inkling2Engine,
        st: *Inkling2DFlash2State,
        anchor_tok: u32,
        pos: usize,
        max_drafts: usize,
        sampled: bool,
        sampling: samp.SamplingParams,
        fed_ids: []const u32,
        rng: std.Random,
    ) df2.DFlash2Proposal {
        const want_max = @min(MASK_ROWS, max_drafts);
        if (want_max == 0) return .{};

        var x: [BLOCK_SIZE][HIDDEN]f32 = undefined;
        var h: [BLOCK_SIZE][HIDDEN]f32 = undefined;
        var hc: [BLOCK_SIZE][HIDDEN]f32 = undefined;
        var coef: [BLOCK_SIZE][CONV_COEF]f32 = undefined;
        var qkv_out: [BLOCK_SIZE][QKV_ROWS]f32 = undefined;
        var attn_out: [BLOCK_SIZE][Q_DIM]f32 = undefined;
        var y: [BLOCK_SIZE][HIDDEN]f32 = undefined;
        var gu_flat: [BLOCK_SIZE * 2 * FF_DIM]f32 = undefined;
        var act: [BLOCK_SIZE][FF_DIM]f32 = undefined;

        var raw_emb = false;
        var lm_limit: usize = VOCAB_UNPADDED;
        var edge_w: f32 = 1.0;
        if (comptime hrx.is_supported) {
            var eb: [32]u8 = undefined;
            if (win.GetEnvironmentVariableA("TRIHELIX_INKLING_DF_RAW_EMB", &eb, 31) > 0 and eb[0] == '1') raw_emb = true;
            const ln = win.GetEnvironmentVariableA("TRIHELIX_DFLASH_LM_LIMIT", &eb, 31);
            if (ln > 0 and ln < 31) {
                if (std.fmt.parseInt(usize, eb[0..ln], 10)) |lv| {
                    if (lv >= 4096 and lv <= VOCAB_UNPADDED) lm_limit = lv;
                } else |_| {}
            }
            const en = win.GetEnvironmentVariableA("TRIHELIX_DFLASH_EDGE_W", &eb, 31);
            if (en > 0 and en < 31) {
                if (std.fmt.parseFloat(f32, eb[0..en])) |ew| {
                    edge_w = std.math.clamp(ew, 0.0, 5.0);
                } else |_| {}
            }
        }
        if (raw_emb) {
            target_eng.embedTokenRaw(anchor_tok, &x[0]);
            target_eng.embedTokenRaw(MASK_TOK, &x[1]);
            for (2..BLOCK_SIZE) |r| x[r] = x[1];
        } else {
            target_eng.embedTokenNormed(anchor_tok, &x[0]);
            for (1..BLOCK_SIZE) |r| x[r] = self.mask_emb;
        }
        for (0..BLOCK_SIZE) |r| q4.rmsNorm(&h[r], &x[r], &self.layers[0].in_norm, self.rms_eps);

        var q8_q: [BLOCK_SIZE][HIDDEN]i8 = undefined;
        var q8_dx: [BLOCK_SIZE][HIDDEN / 32]f32 = undefined;
        var q8_b: [BLOCK_SIZE][HIDDEN / 32]f32 = undefined;
        var q8_refs: [BLOCK_SIZE]q4.QuantXQ8Ref = undefined;

        var q4_q: [BLOCK_SIZE][Q_DIM]i8 = undefined;
        var q4_dx: [BLOCK_SIZE][Q_DIM / 32]f32 = undefined;
        var q4_b: [BLOCK_SIZE][Q_DIM / 32]f32 = undefined;

        var f_q: [BLOCK_SIZE][FF_DIM]i8 = undefined;
        var f_dx: [BLOCK_SIZE][FF_DIM / 32]f32 = undefined;
        var f_b: [BLOCK_SIZE][FF_DIM / 32]f32 = undefined;

        const win_m1: usize = WINDOW - 1;
        const lo_ctx: usize = @max(st.first_pos, if (pos > win_m1) pos - win_m1 else 0);
        const nctx: usize = if (pos > lo_ctx) pos - lo_ctx else 0;
        const inv_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));

        for (0..N_LAYERS) |l| {
            const lw = &self.layers[l];
            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&h[r], &q8_q[r], &q8_dx[r], &q8_b[r]);

            // aconv_proj (576 x 2304)
            {
                const Ctx = struct {
                    w: []const u8, qxs: [BLOCK_SIZE]q4.QuantXQ8Ref, out: *[BLOCK_SIZE][CONV_COEF]f32,
                    fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (g0..g1) |gi| {
                            const r0 = gi * 4;
                            const v8 = q4.dotQ8Planar4xB(BLOCK_SIZE, HIDDEN, c.w, CONV_COEF, r0, c.qxs);
                            inline for (0..4) |j| inline for (0..BLOCK_SIZE) |t| { c.out[t][r0 + j] = v8[j][t]; };
                        }
                    }
                };
                const ctx = Ctx{ .w = lw.aconv_proj_q8p, .qxs = q8_refs, .out = &coef };
                pool.parallelFor(CONV_COEF / 4, Ctx.run, @ptrCast(&ctx));
            }
            dynConvSide0(&h, &coef, &lw.aconv_base, &hc);

            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&hc[r], &q8_q[r], &q8_dx[r], &q8_b[r]);
            {
                const Ctx = struct {
                    w: []const u8, qxs: [BLOCK_SIZE]q4.QuantXQ8Ref, out: *[BLOCK_SIZE][QKV_ROWS]f32,
                    fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (g0..g1) |gi| {
                            const r0 = gi * 4;
                            const v8 = q4.dotQ8Planar4xB(BLOCK_SIZE, HIDDEN, c.w, QKV_ROWS, r0, c.qxs);
                            inline for (0..4) |j| inline for (0..BLOCK_SIZE) |t| { c.out[t][r0 + j] = v8[j][t]; };
                        }
                    }
                };
                const ctx = Ctx{ .w = lw.qkv_q8p, .qxs = q8_refs, .out = &qkv_out };
                pool.parallelFor(QKV_ROWS / 4, Ctx.run, @ptrCast(&ctx));
            }

            for (0..BLOCK_SIZE) |r| {
                const p_abs = pos + r;
                for (0..N_HEADS) |qh_i| {
                    const qs = qkv_out[r][qh_i * HEAD_DIM .. (qh_i + 1) * HEAD_DIM];
                    q4.rmsNorm(qs, qs, &lw.q_norm, self.rms_eps);
                    self.applyNeoxRope128(qs[0..HEAD_DIM], p_abs);
                }
                for (0..N_KV) |kh_i| {
                    const ks = qkv_out[r][Q_DIM + kh_i * HEAD_DIM .. Q_DIM + (kh_i + 1) * HEAD_DIM];
                    q4.rmsNorm(ks, ks, &lw.k_norm, self.rms_eps);
                    self.applyNeoxRope128(ks[0..HEAD_DIM], p_abs);
                }
            }

            var k_blk_f16: [BLOCK_SIZE][KV_DIM]f16 = undefined;
            var v_blk_f16: [BLOCK_SIZE][KV_DIM]f16 = undefined;
            for (0..BLOCK_SIZE) |r| {
                q4.storeF32ToF16(&k_blk_f16[r], qkv_out[r][Q_DIM .. Q_DIM + KV_DIM]);
                q4.storeF32ToF16(&v_blk_f16[r], qkv_out[r][Q_DIM + KV_DIM .. QKV_ROWS]);
            }

            {
                const AttnCtx = struct {
                    qkv: *const [BLOCK_SIZE][QKV_ROWS]f32,
                    kc: []const f16, vc: []const f16,
                    kb: *const [BLOCK_SIZE][KV_DIM]f16, vb: *const [BLOCK_SIZE][KV_DIM]f16,
                    out: *[BLOCK_SIZE][Q_DIM]f32,
                    lo: usize, nctx: usize, invs: f32,
                    fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (h0..h1) |qh_i| {
                            const kvh = qh_i / (N_HEADS / N_KV);
                            var qhs: [BLOCK_SIZE][]const f32 = undefined;
                            var ohs: [BLOCK_SIZE][]f32 = undefined;
                            inline for (0..BLOCK_SIZE) |r| {
                                qhs[r] = c.qkv[r][qh_i * HEAD_DIM .. (qh_i + 1) * HEAD_DIM];
                                ohs[r] = c.out[r][qh_i * HEAD_DIM .. (qh_i + 1) * HEAD_DIM];
                                @memset(ohs[r], 0.0);
                            }
                            var m_run: [BLOCK_SIZE]f32 = @splat(-std.math.inf(f32));
                            var l_run: [BLOCK_SIZE]f32 = @splat(0.0);

                            for (0..c.nctx) |ci| {
                                const slot = (c.lo + ci) % RING_CAP;
                                const kv = c.kc[slot * KV_DIM + kvh * HEAD_DIM ..][0..HEAD_DIM];
                                const vv = c.vc[slot * KV_DIM + kvh * HEAD_DIM ..][0..HEAD_DIM];
                                const s_b = q4.dotF32F16Batch(BLOCK_SIZE, qhs, kv);
                                inline for (0..BLOCK_SIZE) |r| {
                                    const s = s_b[r] * c.invs;
                                    const m_new = @max(m_run[r], s);
                                    const alpha = if (m_new > m_run[r]) @exp(m_run[r] - m_new) else 1.0;
                                    const p = @exp(s - m_new);
                                    l_run[r] = l_run[r] * alpha + p;
                                    m_run[r] = m_new;
                                    for (0..HEAD_DIM) |d| ohs[r][d] = ohs[r][d] * alpha + p * @as(f32, @floatCast(vv[d]));
                                }
                            }

                            var bs_b: [BLOCK_SIZE][BLOCK_SIZE]f32 = undefined;
                            for (0..BLOCK_SIZE) |bk| {
                                const kv = c.kb[bk][kvh * HEAD_DIM .. (kvh + 1) * HEAD_DIM];
                                const s_b = q4.dotF32F16Batch(BLOCK_SIZE, qhs, kv);
                                inline for (0..BLOCK_SIZE) |r| {
                                    const s = s_b[r] * c.invs;
                                    bs_b[r][bk] = s;
                                    if (s > m_run[r]) {
                                        const alpha = @exp(m_run[r] - s);
                                        l_run[r] *= alpha;
                                        m_run[r] = s;
                                        for (ohs[r]) |*x_o| x_o.* *= alpha;
                                    }
                                }
                            }
                            for (0..BLOCK_SIZE) |bk| {
                                const vv = c.vb[bk][kvh * HEAD_DIM .. (kvh + 1) * HEAD_DIM];
                                var ps: [BLOCK_SIZE]f32 = undefined;
                                inline for (0..BLOCK_SIZE) |r| {
                                    const p = @exp(bs_b[r][bk] - m_run[r]);
                                    ps[r] = p;
                                    l_run[r] += p;
                                }
                                q4.axpyF16Batch(BLOCK_SIZE, ohs, ps, vv);
                            }
                            inline for (0..BLOCK_SIZE) |r| {
                                const inv_l: V16 = @splat(if (l_run[r] > 0.0) 1.0 / l_run[r] else 0.0);
                                var d: usize = 0;
                                while (d < HEAD_DIM) : (d += 16) ohs[r][d..][0..16].* = @as(V16, ohs[r][d..][0..16].*) * inv_l;
                            }
                        }
                    }
                };
                const actx = AttnCtx{
                    .qkv = &qkv_out, .kc = st.k_ring[l], .vc = st.v_ring[l], .kb = &k_blk_f16, .vb = &v_blk_f16,
                    .out = &attn_out, .lo = lo_ctx, .nctx = nctx, .invs = inv_scale,
                };
                pool.parallelForStep(N_HEADS, 1, AttnCtx.run, @ptrCast(&actx));
            }

            // wo (2304 x 4096)
            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&attn_out[r], &q4_q[r], &q4_dx[r], &q4_b[r]);
            {
                const Ctx = struct {
                    w: []const u8, qxs: [BLOCK_SIZE]q4.QuantXQ8Ref, out: *[BLOCK_SIZE][HIDDEN]f32,
                    fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (g0..g1) |gi| {
                            const r0 = gi * 4;
                            const v8 = q4.dotQ8Planar4xB(BLOCK_SIZE, Q_DIM, c.w, HIDDEN, r0, c.qxs);
                            inline for (0..4) |j| inline for (0..BLOCK_SIZE) |t| { c.out[t][r0 + j] = v8[j][t]; };
                        }
                    }
                };
                const ctx = Ctx{ .w = lw.wo_q8p, .qxs = q8_refs, .out = &y };
                pool.parallelFor(HIDDEN / 4, Ctx.run, @ptrCast(&ctx));
            }
            convAddNormSide1(&y, &coef, &lw.aconv_base, &x, &lw.post_norm, self.rms_eps, &h);

            // fconv_proj (576 x 2304)
            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&h[r], &q8_q[r], &q8_dx[r], &q8_b[r]);
            {
                const Ctx = struct {
                    w: []const u8, qxs: [BLOCK_SIZE]q4.QuantXQ8Ref, out: *[BLOCK_SIZE][CONV_COEF]f32,
                    fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (g0..g1) |gi| {
                            const r0 = gi * 4;
                            const v8 = q4.dotQ8Planar4xB(BLOCK_SIZE, HIDDEN, c.w, CONV_COEF, r0, c.qxs);
                            inline for (0..4) |j| inline for (0..BLOCK_SIZE) |t| { c.out[t][r0 + j] = v8[j][t]; };
                        }
                    }
                };
                const ctx = Ctx{ .w = lw.fconv_proj_q8p, .qxs = q8_refs, .out = &coef };
                pool.parallelFor(CONV_COEF / 4, Ctx.run, @ptrCast(&ctx));
            }
            dynConvSide0(&h, &coef, &lw.fconv_base, &hc);

            // mlp_gu (13824 x 2304)
            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&hc[r], &q8_q[r], &q8_dx[r], &q8_b[r]);
            {
                const Ctx = struct {
                    w: []const u8, qxs: [BLOCK_SIZE]q4.QuantXQ8Ref, out_f: *[BLOCK_SIZE * 2 * FF_DIM]f32,
                    fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (g0..g1) |gi| {
                            const r0 = gi * 4;
                            const v8 = q4.dotQ8Planar4xB(BLOCK_SIZE, HIDDEN, c.w, 2 * FF_DIM, r0, c.qxs);
                            inline for (0..4) |j| inline for (0..BLOCK_SIZE) |t| { c.out_f[t * (2 * FF_DIM) + r0 + j] = v8[j][t]; };
                        }
                    }
                };
                const ctx = Ctx{ .w = lw.mlp_gu_q8p, .qxs = q8_refs, .out_f = &gu_flat };
                pool.parallelFor((2 * FF_DIM) / 4, Ctx.run, @ptrCast(&ctx));
            }
            for (0..BLOCK_SIZE) |r| {
                const gr = gu_flat[r * 2 * FF_DIM .. r * 2 * FF_DIM + FF_DIM];
                const ur = gu_flat[r * 2 * FF_DIM + FF_DIM .. (r + 1) * 2 * FF_DIM];
                q4.swiglu(&act[r], gr, ur);
            }

            // mlp_dn (2304 x 6912)
            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&act[r], &f_q[r], &f_dx[r], &f_b[r]);
            {
                const Ctx = struct {
                    w: []const u8, qxs: [BLOCK_SIZE]q4.QuantXQ8Ref, out: *[BLOCK_SIZE][HIDDEN]f32,
                    fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (g0..g1) |gi| {
                            const r0 = gi * 4;
                            const v8 = q4.dotQ8Planar4xB(BLOCK_SIZE, FF_DIM, c.w, HIDDEN, r0, c.qxs);
                            inline for (0..4) |j| inline for (0..BLOCK_SIZE) |t| { c.out[t][r0 + j] = v8[j][t]; };
                        }
                    }
                };
                const ctx = Ctx{ .w = lw.mlp_dn_q8p, .qxs = q8_refs, .out = &y };
                pool.parallelFor(HIDDEN / 4, Ctx.run, @ptrCast(&ctx));
            }
            const next_norm: *const [HIDDEN]f32 = if (l + 1 < N_LAYERS) &self.layers[l + 1].in_norm else &self.out_norm;
            convAddNormSide1(&y, &coef, &lw.fconv_base, &x, next_norm, self.rms_eps, &h);
        }

        // 2. Score `want_max` mask rows (`h[1..1+want_max]`) against target `lm_head_q8p` -> Top-16 per row
        // Use B=4 when want_max <= 4 to cut VNNI work in half!
        var sel_hid: [MASK_ROWS][SEL_RANK]f32 = undefined;
        for (0..want_max) |r| q8_refs[r] = q4.quantizeXQ8(&h[1 + r], &q8_q[r], &q8_dx[r], &q8_b[r]);
        for (want_max..BLOCK_SIZE) |r| q8_refs[r] = q8_refs[0];

        if (want_max <= 4) {
            var q4_refs: [4]q4.QuantXQ8Ref = undefined;
            inline for (0..4) |r| q4_refs[r] = q8_refs[r];
            const Ctx = struct {
                w: []const u8, qxs: [4]q4.QuantXQ8Ref, n_r: usize, out: *[MASK_ROWS][SEL_RANK]f32,
                fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (g0..g1) |gi| {
                        const r0 = gi * 4;
                        const v4 = q4.dotQ8Planar4xB(4, HIDDEN, c.w, SEL_RANK, r0, c.qxs);
                        inline for (0..4) |j| for (0..c.n_r) |r| { c.out[r][r0 + j] = v4[j][r]; };
                    }
                }
            };
            const ctx = Ctx{ .w = self.sel_hidden_q8p, .qxs = q4_refs, .n_r = want_max, .out = &sel_hid };
            pool.parallelFor(SEL_RANK / 4, Ctx.run, @ptrCast(&ctx));
        } else {
            const Ctx = struct {
                w: []const u8, qxs: [BLOCK_SIZE]q4.QuantXQ8Ref, n_r: usize, out: *[MASK_ROWS][SEL_RANK]f32,
                fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (g0..g1) |gi| {
                        const r0 = gi * 4;
                        const v8 = q4.dotQ8Planar4xB(BLOCK_SIZE, HIDDEN, c.w, SEL_RANK, r0, c.qxs);
                        inline for (0..4) |j| for (0..c.n_r) |r| { c.out[r][r0 + j] = v8[j][r]; };
                    }
                }
            };
            const ctx = Ctx{ .w = self.sel_hidden_q8p, .qxs = q8_refs, .n_r = want_max, .out = &sel_hid };
            pool.parallelFor(SEL_RANK / 4, Ctx.run, @ptrCast(&ctx));
        }

        const Top16 = struct {
            ids: [SEL_TOPK]u32 = @splat(0),
            vals: [SEL_TOPK]f32 = @splat(-std.math.inf(f32)),
            min_i: usize = 0,
            min_v: f32 = -std.math.inf(f32),
            inline fn push(s: *@This(), v: f32, id: u32) void {
                if (v <= s.min_v) return;
                s.vals[s.min_i] = v;
                s.ids[s.min_i] = id;
                var mi: usize = 0;
                var mv: f32 = s.vals[0];
                for (1..SEL_TOPK) |k| {
                    if (s.vals[k] < mv) {
                        mv = s.vals[k];
                        mi = k;
                    }
                }
                s.min_i = mi;
                s.min_v = mv;
            }
        };
        const n_blks: usize = 48;
        var blk_top: [n_blks][MASK_ROWS]Top16 = @splat(@splat(.{}));
        if (want_max <= 4) {
            var q4_refs: [4]q4.QuantXQ8Ref = undefined;
            inline for (0..4) |r| q4_refs[r] = q8_refs[r];
            const Ctx = struct {
                w: []const u8, lm_rows: usize, lm_lim: usize, n_r: usize, qxs: [4]q4.QuantXQ8Ref, btop: *[n_blks][MASK_ROWS]Top16,
                fn run(b0: usize, b1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tot_g = (c.lm_lim + 3) / 4;
                    const per = (tot_g + n_blks - 1) / n_blks;
                    for (b0..b1) |bi| {
                        const g0 = bi * per;
                        if (g0 >= tot_g) continue;
                        const g1 = @min(g0 + per, tot_g);
                        for (g0..g1) |gi| {
                            const r0 = gi * 4;
                            const v4 = q4.dotQ8Planar4xB(4, HIDDEN, c.w, c.lm_rows, r0, c.qxs);
                            inline for (0..4) |j| {
                                const tid = r0 + j;
                                if (tid < c.lm_lim) {
                                    for (0..c.n_r) |r| c.btop[bi][r].push(v4[j][r], @intCast(tid));
                                }
                            }
                        }
                    }
                }
            };
            const ctx = Ctx{ .w = target_eng.lm_head_q8p, .lm_rows = target_eng.lm_head_rows, .lm_lim = lm_limit, .n_r = want_max, .qxs = q4_refs, .btop = &blk_top };
            pool.parallelForStep(n_blks, 1, Ctx.run, @ptrCast(&ctx));
        } else {
            const Ctx = struct {
                w: []const u8, lm_rows: usize, lm_lim: usize, n_r: usize, qxs: [BLOCK_SIZE]q4.QuantXQ8Ref, btop: *[n_blks][MASK_ROWS]Top16,
                fn run(b0: usize, b1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tot_g = (c.lm_lim + 3) / 4;
                    const per = (tot_g + n_blks - 1) / n_blks;
                    for (b0..b1) |bi| {
                        const g0 = bi * per;
                        if (g0 >= tot_g) continue;
                        const g1 = @min(g0 + per, tot_g);
                        for (g0..g1) |gi| {
                            const r0 = gi * 4;
                            const v8 = q4.dotQ8Planar4xB(BLOCK_SIZE, HIDDEN, c.w, c.lm_rows, r0, c.qxs);
                            inline for (0..4) |j| {
                                const tid = r0 + j;
                                if (tid < c.lm_lim) {
                                    for (0..c.n_r) |r| c.btop[bi][r].push(v8[j][r], @intCast(tid));
                                }
                            }
                        }
                    }
                }
            };
            const ctx = Ctx{ .w = target_eng.lm_head_q8p, .lm_rows = target_eng.lm_head_rows, .lm_lim = lm_limit, .n_r = want_max, .qxs = q8_refs, .btop = &blk_top };
            pool.parallelForStep(n_blks, 1, Ctx.run, @ptrCast(&ctx));
        }

        var cand_ids: [MASK_ROWS][SEL_TOPK]u32 = @splat(@splat(0));
        var cand_vals: [MASK_ROWS][SEL_TOPK]f32 = @splat(@splat(-std.math.inf(f32)));
        for (0..want_max) |r| {
            var merged = blk_top[0][r];
            for (1..n_blks) |bi| {
                for (0..SEL_TOPK) |k| merged.push(blk_top[bi][r].vals[k], blk_top[bi][r].ids[k]);
            }
            for (0..SEL_TOPK) |k| {
                var bi: usize = k;
                var bv: f32 = merged.vals[k];
                for (k + 1..SEL_TOPK) |j| {
                    if (merged.vals[j] > bv) {
                        bv = merged.vals[j];
                        bi = j;
                    }
                }
                if (bi != k) {
                    std.mem.swap(f32, &merged.vals[k], &merged.vals[bi]);
                    std.mem.swap(u32, &merged.ids[k], &merged.ids[bi]);
                }
                cand_ids[r][k] = merged.ids[k];
                cand_vals[r][k] = merged.vals[k];
            }
        }
        _ = .{ sampling, fed_ids };

        // 3. Trilinear codebook backward DP (`selector_softcap_mode = "after_correction"`)
        var pred_root: [SEL_RANK]f32 = @splat(0.0);
        if (anchor_tok < VOCAB_UNPADDED) dequantPlanarQ8Row256(self.sel_pred_q8p, self.vocab_pad4, anchor_tok, &pred_root);
        var pred_cands: [MASK_ROWS][SEL_TOPK][SEL_RANK]f32 = undefined;
        var succ_cands: [MASK_ROWS][SEL_TOPK][SEL_RANK]f32 = undefined;
        for (0..want_max) |r| {
            for (0..SEL_TOPK) |k| {
                const tid = cand_ids[r][k];
                dequantPlanarQ8Row256(self.sel_pred_q8p, self.vocab_pad4, tid, &pred_cands[r][k]);
                dequantPlanarQ8Row256(self.sel_succ_q8p, self.vocab_pad4, tid, &succ_cands[r][k]);
            }
        }

        var dp: [MASK_ROWS + 1][SEL_TOPK]f64 = @splat(@splat(0.0));
        var choice: [MASK_ROWS][SEL_TOPK]u8 = @splat(@splat(0));
        var chosen_prob: [MASK_ROWS][SEL_TOPK]f32 = @splat(@splat(0.0));

        var r_rev: usize = want_max;
        while (r_rev > 0) {
            r_rev -= 1;
            const n_prev: usize = if (r_rev == 0) 1 else SEL_TOPK;
            for (0..n_prev) |pi| {
                const prow: *const [SEL_RANK]f32 = if (r_rev == 0) &pred_root else &pred_cands[r_rev - 1][pi];
                var ph: [SEL_RANK]f32 = undefined;
                inline for (0..SEL_RANK / 16) |bi| {
                    ph[bi * 16 ..][0..16].* = @as(V16, prow[bi * 16 ..][0..16].*) * @as(V16, sel_hid[r_rev][bi * 16 ..][0..16].*);
                }
                var sc: [SEL_TOPK]f64 = @splat(-std.math.inf(f64));
                var max_s: f64 = -std.math.inf(f64);
                for (0..SEL_TOPK) |ci| {
                    const u = cand_vals[r_rev][ci];
                    if (!std.math.isFinite(u)) continue;
                    const edge = q4.dotF32(&ph, &succ_cands[r_rev][ci]);
                    const raw_s = u + edge_w * edge;
                    const s: f64 = @floatCast(FINAL_SOFTCAP * std.math.tanh(raw_s / FINAL_SOFTCAP));
                    sc[ci] = s;
                    if (s > max_s) max_s = s;
                }
                var denom: f64 = 0.0;
                var probs: [SEL_TOPK]f64 = @splat(0.0);
                if (std.math.isFinite(max_s)) {
                    for (0..SEL_TOPK) |ci| {
                        if (!std.math.isFinite(sc[ci])) continue;
                        const e = @exp(sc[ci] - max_s);
                        probs[ci] = e;
                        denom += e;
                    }
                }
                const inv_d: f64 = if (denom > 0.0) 1.0 / denom else 0.0;
                var best_ci: usize = 0;
                var best_val: f64 = -1.0;
                var best_p: f32 = 0.0;
                for (0..SEL_TOPK) |ci| {
                    if (!std.math.isFinite(sc[ci])) continue;
                    const p = probs[ci] * inv_d;
                    const expected = p * (1.0 + dp[r_rev + 1][ci]);
                    if (expected > best_val) {
                        best_val = expected;
                        best_ci = ci;
                        best_p = @floatCast(p);
                    }
                }
                dp[r_rev][pi] = if (best_val > 0.0) best_val else 0.0;
                choice[r_rev][pi] = @intCast(best_ci);
                chosen_prob[r_rev][pi] = best_p;
            }
        }

        var prop = df2.DFlash2Proposal{ .raw_len = want_max };
        var cur: usize = 0;
        for (0..want_max) |step| {
            const pick: usize = choice[step][cur];
            prop.tokens[step] = cand_ids[step][pick];
            prop.top_probs[step] = chosen_prob[step][cur];
            prop.dists[step] = samp.Dist32.fromDeterministic(prop.tokens[step]);
            cur = pick;
        }
        _ = sampled;
        _ = rng;
        return prop;
    }
};

pub const GenStats = struct {
    prompt_tokens: usize = 0,
    gen_tokens: usize = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    draft_ms: f64 = 0.0,
    verify_ms: f64 = 0.0,
    inject_ms: f64 = 0.0,
    draft_steps: usize = 0,
    drafted_total: usize = 0,
    accepted_total: usize = 0,
};

pub const TokenCallback = *const fn (ctx: *anyopaque, piece: []const u8) void;

pub fn generateInkling2Mtp(
    a: std.mem.Allocator,
    freq: i64,
    eng: *ink.Inkling2Engine,
    drafter: ?*const Inkling2DFlash2,
    st: ?*Inkling2DFlash2State,
    prompt_ids: []const u32,
    max_tokens: usize,
    stop_id: u32,
    cb_ctx: ?*anyopaque,
    cb: ?TokenCallback,
) !GenStats {
    _ = a;
    eng.resetState();
    if (st) |s| s.resetContext();

    var prng = std.Random.DefaultPrng.init(0x5A16_7D4A_1234_5678);
    const rng = prng.random();
    const t_pf0 = nowUs(freq);
    var anchor_tok: u32 = 0;
    var pf_pos: usize = 0;
    var feats_buf: [8][FEAT_DIM]f32 = undefined;
    var argmax_buf: [8]u32 = undefined;

    while (pf_pos < prompt_ids.len) {
        const chunk = @min(@as(usize, 8), prompt_ids.len - pf_pos);
        const is_last = (pf_pos + chunk == prompt_ids.len);
        eng.stepBatch(
            prompt_ids[pf_pos .. pf_pos + chunk],
            pf_pos,
            null,
            if (drafter != null) feats_buf[0..chunk] else null,
            false,
            if (is_last) argmax_buf[0..chunk] else &.{},
        );
        if (drafter) |dr| dr.injectCommitted(&eng.pool, st.?, feats_buf[0..chunk], pf_pos);
        if (is_last) anchor_tok = argmax_buf[chunk - 1];
        pf_pos += chunk;
    }
    const pf_ms = (nowUs(freq) - t_pf0) / 1000.0;

    var debug_df = false;
    var max_w: usize = 3;
    if (comptime hrx.is_supported) {
        var db: [32]u8 = undefined;
        if (win.GetEnvironmentVariableA("TRIHELIX_DFLASH_DEBUG", &db, 15) > 0 and db[0] == '1') debug_df = true;
        const mn = win.GetEnvironmentVariableA("TRIHELIX_DFLASH_MAX_W", &db, 31);
        if (mn > 0 and mn < 31) {
            if (std.fmt.parseInt(usize, db[0..mn], 10)) |mv| {
                max_w = std.math.clamp(mv, 1, MASK_ROWS);
            } else |_| {}
        }
        const fn_ = win.GetEnvironmentVariableA("TRIHELIX_DFLASH_FIXED_W", &db, 31);
        if (fn_ > 0 and fn_ < 31) {
            if (std.fmt.parseInt(usize, db[0..fn_], 10)) |fv| {
                if (fv >= 1 and fv <= MASK_ROWS) max_w = @max(max_w, fv);
            } else |_| {}
        }
    }

    const t_dec0 = nowUs(freq);
    var gen: usize = 0;
    var pos = prompt_ids.len;
    var draft_steps: usize = 0;
    var drafted_total: usize = 0;
    var accepted_total: usize = 0;
    var draft_ms: f64 = 0.0;
    var verify_ms: f64 = 0.0;
    var inject_ms: f64 = 0.0;

    while (gen < max_tokens) {
        if (anchor_tok == eng.eos_id or anchor_tok == stop_id) break;
        const piece0 = eng.tok.decodeToken(anchor_tok);
        if (cb) |f| f(cb_ctx.?, piece0) else printf("{s}", .{piece0});
        gen += 1;
        if (gen >= max_tokens) break;

        if (drafter == null or st == null or (max_tokens - gen) < 2) {
            eng.stepBatch(&.{anchor_tok}, pos, null, if (drafter != null) feats_buf[0..1] else null, false, argmax_buf[0..1]);
            if (drafter) |dr| dr.injectCommitted(&eng.pool, st.?, feats_buf[0..1], pos);
            anchor_tok = argmax_buf[0];
            pos += 1;
            continue;
        }

        const dr = drafter.?;
        const dst = st.?;
        const rem = max_tokens - gen;
        const td0 = nowUs(freq);
        const prop = dr.propose(&eng.pool, eng, dst, anchor_tok, pos, @min(max_w, rem), false, .{}, prompt_ids, rng);
        const w = dst.chooseDraftWidth(&prop.top_probs, @min(prop.raw_len, rem), pos, false);
        draft_ms += (nowUs(freq) - td0) / 1000.0;

        var verify_ids: [BLOCK_SIZE]u32 = undefined;
        verify_ids[0] = anchor_tok;
        for (0..w) |i| verify_ids[1 + i] = prop.tokens[i];
        const v_len = 1 + w;

        const tv0 = nowUs(freq);
        eng.stepBatch(verify_ids[0..v_len], pos, null, feats_buf[0..v_len], w > 0, argmax_buf[0..v_len]);
        verify_ms += (nowUs(freq) - tv0) / 1000.0;

        var n_acc: usize = 0;
        var stopped_eos = false;
        while (n_acc < w) : (n_acc += 1) {
            if (argmax_buf[n_acc] != prop.tokens[n_acc]) break;
            const tok = prop.tokens[n_acc];
            if (tok == eng.eos_id or tok == stop_id) {
                stopped_eos = true;
                break;
            }
            const p = eng.tok.decodeToken(tok);
            if (cb) |f| f(cb_ctx.?, p) else printf("{s}", .{p});
            gen += 1;
        }

        if (debug_df and draft_steps < 5) {
            printf("\n  [df step={d} pos={d} w={d} acc={d}] draft={any} tgt={any}\n", .{
                draft_steps, pos, w, n_acc, prop.tokens[0..w], argmax_buf[0..w],
            });
        }

        const keep = n_acc + 1;
        if (w > 0 and keep < v_len) eng.rollbackConv(keep);
        const ti0 = nowUs(freq);
        dr.injectCommitted(&eng.pool, dst, feats_buf[0..keep], pos);
        inject_ms += (nowUs(freq) - ti0) / 1000.0;
        dst.noteVerifyOutcome(&prop.top_probs, w, n_acc, stopped_eos, pos, false);

        draft_steps += 1;
        drafted_total += w;
        accepted_total += n_acc;
        pos += keep;
        anchor_tok = argmax_buf[n_acc];
        if (stopped_eos) break;
    }

    const dec_ms = (nowUs(freq) - t_dec0) / 1000.0;
    return .{
        .prompt_tokens = prompt_ids.len,
        .gen_tokens = gen,
        .prefill_ms = pf_ms,
        .decode_ms = dec_ms,
        .draft_ms = draft_ms,
        .verify_ms = verify_ms,
        .inject_ms = inject_ms,
        .draft_steps = draft_steps,
        .drafted_total = drafted_total,
        .accepted_total = accepted_total,
    };
}

pub fn runInkling2MtpCli(
    a: std.mem.Allocator,
    npu_ctx: ?*const hrx.Context,
    freq: i64,
    univ_b4_dir: ?[]const u8,
    xdna_path: [*:0]const u8,
    dflash_path_opt: ?[*:0]const u8,
    prompt: []const u8,
    max_tokens: usize,
) !void {
    const t0 = nowUs(freq);
    var eng = try ink.Inkling2Engine.initWithNpu(a, xdna_path, 2048, npu_ctx, univ_b4_dir);
    defer eng.deinit();

    var drafter: ?*Inkling2DFlash2 = null;
    var d_st: ?Inkling2DFlash2State = null;
    if (dflash_path_opt) |dp| {
        drafter = try Inkling2DFlash2.init(a, dp, eng);
        d_st = try Inkling2DFlash2State.init(a);
    }
    defer if (drafter) |d| d.deinit();
    defer if (d_st) |*s| s.deinit(a);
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

    const gs = try generateInkling2Mtp(a, freq, eng, drafter, if (d_st != null) &d_st.? else null, ids.items, max_tokens, id_end, null, null);
    const dec_tps = if (gs.decode_ms > 0) @as(f64, @floatFromInt(gs.gen_tokens)) / (gs.decode_ms / 1000.0) else 0.0;
    const alpha = if (gs.draft_steps > 0) @as(f64, @floatFromInt(gs.accepted_total)) / @as(f64, @floatFromInt(gs.draft_steps)) else 0.0;
    const avg_w = if (gs.draft_steps > 0) @as(f64, @floatFromInt(gs.drafted_total)) / @as(f64, @floatFromInt(gs.draft_steps)) else 0.0;
    printf("\n---\n[Inkling-2-Mini DFlash2 TriHelix v2.2] load={d:.2}s | pp={d} tok ({d:.1} ms) | dec={d} tok ({d:.1} ms, {d:.2} tok/s) | steps={d} avg_w={d:.2} acc={d} (alpha={d:.2}) | draft={d:.1}ms verify={d:.1}ms inject={d:.1}ms\n", .{
        load_s, gs.prompt_tokens, gs.prefill_ms, gs.gen_tokens, gs.decode_ms, dec_tps, gs.draft_steps, avg_w, gs.accepted_total, alpha, gs.draft_ms, gs.verify_ms, gs.inject_ms,
    });
}

test "Inkling2DFlash2State chooseDraftWidth respects max_drafts" {
    var st = try Inkling2DFlash2State.init(std.testing.allocator);
    defer st.deinit(std.testing.allocator);
    const probs = [_]f32{ 0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50 };
    const w = st.chooseDraftWidth(&probs, 3, 64, false);
    try std.testing.expect(w >= 1 and w <= 3);
}
