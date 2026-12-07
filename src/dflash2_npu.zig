//! `RadixArk/Qwen4-35B-A3B-Dflash2` (`arch="qwen4_dflash2"`) `B=8` Block-Diffusion Speculative Drafter
//! running on 32-core AMD XDNA 2 NPU (`universal_int4_b16.xclbin`: `exe_b16_12k` & `exe_b16_out`) +
//! 16-core Zen 5 AVX-512 VNNI (`0%` GPU, zero GPU MALL cache eviction!).
//!
//! Architecture & Exact Equations (`RadixArk/Qwen4-35B-A3B-Dflash2`):
//!   - 5 GQA layers (`H=2048, FF=6144, 16Q/2KV, head_dim=128, sliding_window=2048, is_causal=true, B=8`).
//!   - Context injection: taps committed `hc_mixed` (`cur` entering target layers `{20, 24, 28, 32, 36}`),
//!     projects `c = enc_norm(fc . f)` (`2048 x 10240`), and writes `K = NeoX_RoPE(k_norm(W_k c))` + `V = W_v c`
//!     into a `2112`-row F16 sliding-window ring per layer (zero rollback needed on rejected drafts!).
//!   - Proposal pass (`B=8`: `[embed(anchor), embed(mask=248077) x 7]`):
//!     Each sublayer is wrapped in a 2-tap grouped dynamic causal convolution (`group=16`, `side=0` in, `side=1` residual+norm).
//!     Heavy MLPs (`mlp_gu` `12288x2048` & `mlp_dn0` `2048x4096`) execute in Two-Term Residual 8-Bit (`Hi4 + Lo4`):
//!     `Hi4` runs on 32-core XDNA 2 NPU `exe_b16_12k` / `exe_b16_out` CONCURRENTLY with `Lo4` + `mlp_dn1.q8p` on Zen 5 VNNI!
//!   - Candidate selection & Dinkelbach adaptive width (`1..7` drafts):
//!     Scores 7 mask rows against the target LM head (`Top-64` shortlist -> exact `lm_head.q8p` `Q8_BF16 x FP32` rescore -> `Top-16`),
//!     runs the 256-rank trilinear predecessor/successor codebook backward DP (`selectBestChain`), and selects optimal verify width
//!     `W in 0..7` via `ChooseDflash2WidthAtRate` (Dinkelbach long-run rate maximization).

const std = @import("std");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const xfmt = @import("xdna_format.zig");
const q4 = @import("qwen4_ops.zig");
const samp = @import("sampling.zig");
const win = hrx.win;

const V8 = @Vector(8, f32);
const V16 = @Vector(16, f32);

pub const HIDDEN: usize = 2048;
pub const FF_DIM: usize = 6144;
pub const N_LAYERS: usize = 5;
pub const N_HEADS: usize = 16;
pub const N_KV: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = N_HEADS * HEAD_DIM; // 2048
pub const KV_DIM: usize = N_KV * HEAD_DIM; // 256
pub const QKV_ROWS: usize = Q_DIM + 2 * KV_DIM; // 2560
pub const BLOCK_SIZE: usize = 8;
pub const MASK_ROWS: usize = 7;
pub const CONV_GROUP: usize = 16;
pub const GROUPS: usize = HIDDEN / CONV_GROUP; // 128
pub const CONV_COEF: usize = 4 * GROUPS; // 512
pub const FEAT_DIM: usize = 5 * HIDDEN; // 10240
pub const SEL_RANK: usize = 256;
pub const SEL_TOPK: usize = 16;
pub const SHORTLIST: usize = 64;
pub const WINDOW: usize = 2048;
pub const RING_CAP: usize = WINDOW + 64; // 2112
pub const LM_CHUNK: usize = 12288;

const B16_SLOT_I32: usize = 9232;
const B16_SLOT_BYTES: usize = B16_SLOT_I32 * 4;
const C16_SLOT_BF16: usize = 128;
const C16_SLOT_BYTES_12K: usize = ((12288 / 8) * C16_SLOT_BF16) * 2;
const C16_SLOT_BYTES_OUT: usize = ((2048 / 4) * C16_SLOT_BF16) * 2;

fn readEnvF64(name: [*:0]const u8, default_val: f64) f64 {
    if (comptime hrx.is_windows) {
        var buf: [64]u8 = undefined;
        const n = win.GetEnvironmentVariableA(name, &buf, 63);
        if (n > 0 and n < 63) {
            return std.fmt.parseFloat(f64, buf[0..n]) catch default_val;
        }
    }
    return default_val;
}

fn readEnvI32(name: [*:0]const u8, default_val: i32) i32 {
    if (comptime hrx.is_windows) {
        var buf: [64]u8 = undefined;
        const n = win.GetEnvironmentVariableA(name, &buf, 63);
        if (n > 0 and n < 63) {
            return std.fmt.parseInt(i32, buf[0..n], 10) catch default_val;
        }
    }
    return default_val;
}

// =============================================================================
// Dinkelbach Adaptive Verification Width Policy (`ChooseDflash2WidthAtRate`)
// =============================================================================

pub const Dflash2Calibration = struct {
    pub const BINS: usize = 14;
    pub const PRIOR_WEIGHT: f64 = 8.0;

    pub const GREEDY_PRIOR = [BINS]f64{
        0.05, 0.08, 0.08, 0.21, 0.26, 0.35, 0.46, 0.55, 0.66, 0.80, 0.84, 0.92, 0.97, 0.994,
    };
    pub const SAMPLED_PRIOR = [BINS]f64{
        0.03, 0.03, 0.03, 0.08, 0.18, 0.27, 0.30, 0.34, 0.34, 0.34, 0.45, 0.55, 0.65, 0.79,
    };

    seen: [BINS]f64,
    hit: [BINS]f64,

    pub fn init(sampled: bool) Dflash2Calibration {
        const pr = if (sampled) SAMPLED_PRIOR else GREEDY_PRIOR;
        var s: [BINS]f64 = undefined;
        var h: [BINS]f64 = undefined;
        for (0..BINS) |b| {
            s[b] = PRIOR_WEIGHT;
            h[b] = PRIOR_WEIGHT * pr[b];
        }
        return .{ .seen = s, .hit = h };
    }

    pub fn estimate(self: *const Dflash2Calibration, p_in: f32) f64 {
        const p = std.math.clamp(@as(f64, p_in), 0.0, 1.0);
        const x = p * @as(f64, @floatFromInt(BINS - 1));
        const b0: usize = @min(BINS - 1, @as(usize, @intFromFloat(@floor(x))));
        const b1: usize = @min(BINS - 1, b0 + 1);
        const frac = x - @as(f64, @floatFromInt(b0));
        const r0 = self.hit[b0] / self.seen[b0];
        const r1 = self.hit[b1] / self.seen[b1];
        return std.math.clamp(r0 + frac * (r1 - r0), 0.01, 0.998);
    }

    pub fn observe(self: *Dflash2Calibration, p_in: f32, accepted: bool) void {
        const p = std.math.clamp(@as(f64, p_in), 0.0, 1.0);
        const b: usize = @min(BINS - 1, @as(usize, @intFromFloat(@round(p * @as(f64, @floatFromInt(BINS - 1))))));
        self.seen[b] += 1.0;
        if (accepted) self.hit[b] += 1.0;
    }
};

pub const Dflash2Costs = struct {
    // Normalized cycle costs (scale-invariant under Dinkelbach's `rate * delta_cost` rule!)
    one: [9]f64 = .{ 0.0, 17.52, 20.30, 23.05, 25.70, 28.30, 30.80, 33.55, 36.80 },
    draft_ms: f64 = 1.80,
    row_scale: f64 = 1.0,

    pub fn initFromEnv() Dflash2Costs {
        return .{
            .row_scale = std.math.clamp(readEnvF64("ZIG_XDNA_DFLASH_ROW_SCALE", 1.0), 0.1, 4.0),
        };
    }

    pub fn verify(self: *const Dflash2Costs, rows_in: usize, context: usize) f64 {
        const rows = std.math.clamp(rows_in, 1, 8);
        var ms = self.one[1] + (self.one[rows] - self.one[1]) * self.row_scale;
        const k = @min(@as(f64, @floatFromInt(context)), 262144.0) / 4096.0;
        ms += k * (0.1 + 0.02 * @as(f64, @floatFromInt(rows - 1)));
        return ms;
    }
};

pub const Dflash2Rate = struct {
    costs: Dflash2Costs,
    rate: f64,

    pub fn init(costs: Dflash2Costs) Dflash2Rate {
        return .{
            .costs = costs,
            .rate = 2.0 / (costs.draft_ms + costs.verify(2, 0)),
        };
    }

    pub fn observe(self: *Dflash2Rate, emitted: usize, verified: usize, context: usize) void {
        const ms = self.costs.draft_ms + self.costs.verify(1 + verified, context);
        self.rate += 0.05 * ((@as(f64, @floatFromInt(emitted)) / ms) - self.rate);
    }
};

/// Dinkelbach long-run rate maximizer: draft `w` pays when `P(survive_w) > rate * (Verify(w+1) - Verify(w))`.
pub fn chooseWidthAtRate(
    p: []const f32,
    n: usize,
    cal: *const Dflash2Calibration,
    costs: *const Dflash2Costs,
    context: usize,
    rate: f64,
    lookahead: bool,
) usize {
    var survive: f64 = 1.0;
    var gain: f64 = 0.0;
    var best_gain: f64 = 0.0;
    var best: usize = 0;
    for (1..n + 1) |w| {
        survive *= cal.estimate(p[w - 1]);
        gain += survive - rate * (costs.verify(w + 1, context) - costs.verify(w, context));
        if (gain > best_gain) {
            best_gain = gain;
            best = w;
        } else if (!lookahead) {
            break;
        }
    }
    return best;
}

// =============================================================================
// Per-Session Sliding-Window KV Ring & Policy State
// =============================================================================

pub const DFlash2State = struct {
    k_ring: [N_LAYERS][]f16 = @splat(&.{}), // Each [RING_CAP * KV_DIM]
    v_ring: [N_LAYERS][]f16 = @splat(&.{}), // Each [RING_CAP * KV_DIM]
    first_pos: usize = 0,
    valid_end: usize = 0,
    costs: Dflash2Costs = .{},
    cal_greedy: Dflash2Calibration = Dflash2Calibration.init(false),
    cal_sampled: Dflash2Calibration = Dflash2Calibration.init(true),
    rate_greedy: Dflash2Rate = undefined,
    rate_sampled: Dflash2Rate = undefined,

    pub fn init(a: std.mem.Allocator) !DFlash2State {
        const costs = Dflash2Costs.initFromEnv();
        var st = DFlash2State{
            .costs = costs,
            .rate_greedy = Dflash2Rate.init(costs),
            .rate_sampled = Dflash2Rate.init(costs),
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

    pub fn deinit(self: *DFlash2State, a: std.mem.Allocator) void {
        for (0..N_LAYERS) |l| {
            if (self.k_ring[l].len > 0) a.free(self.k_ring[l]);
            if (self.v_ring[l].len > 0) a.free(self.v_ring[l]);
            self.k_ring[l] = &.{};
            self.v_ring[l] = &.{};
        }
    }

    pub fn resetContext(self: *DFlash2State) void {
        self.first_pos = 0;
        self.valid_end = 0;
        self.cal_sampled = Dflash2Calibration.init(true);
        self.rate_sampled = Dflash2Rate.init(self.costs);
    }

    pub fn noteVerifyOutcome(
        self: *DFlash2State,
        top_probs: *const [MASK_ROWS]f32,
        verified_w: usize,
        accepted_n: usize,
        stopped_on_eos: bool,
        context_pos: usize,
        sampled: bool,
    ) void {
        const keep = accepted_n + 1;
        const seen = @min(verified_w, accepted_n + (if (stopped_on_eos) @as(usize, 0) else @as(usize, 1)));
        var cal = if (sampled) &self.cal_sampled else &self.cal_greedy;
        for (0..seen) |j| {
            cal.observe(top_probs[j], j < accepted_n);
        }
        var rt = if (sampled) &self.rate_sampled else &self.rate_greedy;
        rt.observe(keep, verified_w, context_pos);
    }
};

// =============================================================================
// NPU B=16 / B=8 Pack & Unpack Helpers (Matching `universal_int4_b16.xclbin`)
// =============================================================================

fn fillB16Slot2k(dst_ptr: [*]u8, M: usize, xs: []const [HIDDEN]f32) void {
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

fn unpackC16SlotAdd(src_ptr: [*]const u8, M: usize, out_stride: usize, n_valid: usize, out_flat: []f32) void {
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
            blk[r] = @as(V16, @bitCast(@as(@Vector(16, u32), v16_u16) << sh16));
        }
        for (0..nv) |t| {
            const dst = out_flat[t * out_stride + row0 ..][0..8];
            inline for (0..8) |r| dst[r] += blk[r][t];
        }
    }
}

fn fillB16Slot4k(dst_ptr: [*]u8, xs: *const [BLOCK_SIZE][FF_DIM]f32) void {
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
    const abs_lim: V16 = @splat(127.0);
    const neg_lim: V16 = @splat(-127.0);

    for (0..n_groups) |g| {
        const k0 = g * 32;
        const base0 = (g * 2 + 0) * 128;
        const base1 = (g * 2 + 1) * 128;
        for (0..BLOCK_SIZE) |t| {
            const s = xs[t][k0 .. k0 + 32];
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
    }
    const src_bytes: [*]const u8 = @ptrCast(&pkt);
    @memcpy(dst_ptr[0..B16_SLOT_BYTES], src_bytes[0..B16_SLOT_BYTES]);
}

fn unpackC16Slot4kAdd(src_ptr: [*]const u8, out_rows: *[BLOCK_SIZE][HIDDEN]f32) void {
    const y_u16: [*]const u16 = @ptrCast(@alignCast(src_ptr));
    const n_chunks = HIDDEN / 4;
    const sh16: @Vector(8, u5) = @splat(16);
    for (0..n_chunks) |ch| {
        const base_c = ch * C16_SLOT_BF16;
        const row0 = ch * 4;
        var blk: [4][8]f32 = undefined;
        inline for (0..4) |r| {
            const v8_u16: @Vector(8, u16) = y_u16[base_c + r * 8 ..][0..8].*;
            blk[r] = @as(V8, @bitCast(@as(@Vector(8, u32), v8_u16) << sh16));
        }
        for (0..BLOCK_SIZE) |t| {
            inline for (0..4) |r| out_rows[t][row0 + r] += blk[r][t];
        }
    }
}

/// Dequantize a single 256-dim row from a `Planar Q8_BF16` codebook (`[vocab_size x 256]`) into `dst[0..256]`.
inline fn dequantPlanarQ8Row256(planar: []const u8, n_rows: usize, row: usize, dst: *[SEL_RANK]f32) void {
    const nb = SEL_RANK / 32; // 8
    const wp = planar.ptr + row * SEL_RANK;
    const sc_base: [*]align(1) const u16 = @ptrCast(planar.ptr + n_rows * SEL_RANK);
    const sp = sc_base + row * nb;
    const z128: @Vector(16, i32) = @splat(128);
    inline for (0..nb) |b| {
        const w0_u: @Vector(16, u8) = (wp + b * 32)[0..16].*;
        const w1_u: @Vector(16, u8) = (wp + b * 32 + 16)[0..16].*;
        const f0: V16 = @floatFromInt(@as(@Vector(16, i32), w0_u) - z128);
        const f1: V16 = @floatFromInt(@as(@Vector(16, i32), w1_u) - z128);
        const sc: V16 = @splat(@as(f32, @bitCast(@as(u32, sp[b]) << 16)));
        dst[b * 32 ..][0..16].* = f0 * sc;
        dst[b * 32 + 16 ..][0..16].* = f1 * sc;
    }
}

const ShortCand = struct {
    val: f32 = -std.math.inf(f32),
    id: u32 = 0,
};

const Shortlist64 = struct {
    items: [SHORTLIST]ShortCand = @splat(.{}),
    min_val: f32 = -std.math.inf(f32),
    min_idx: usize = 0,

    inline fn push(self: *Shortlist64, v: f32, id: u32) void {
        if (v <= self.min_val) return;
        self.items[self.min_idx] = .{ .val = v, .id = id };
        var mv: f32 = self.items[0].val;
        var mi: usize = 0;
        for (1..SHORTLIST) |i| {
            if (self.items[i].val < mv) {
                mv = self.items[i].val;
                mi = i;
            }
        }
        self.min_val = mv;
        self.min_idx = mi;
    }

    fn mergeFrom(self: *Shortlist64, other: *const Shortlist64) void {
        for (other.items) |it| {
            if (it.val > self.min_val) self.push(it.val, it.id);
        }
    }
};

pub const DFlash2Layer = struct {
    in_norm: [HIDDEN]f32,
    post_norm: [HIDDEN]f32,
    q_norm: [HEAD_DIM]f32,
    k_norm: [HEAD_DIM]f32,
    aconv_base: [4 * HIDDEN]f32,
    fconv_base: [4 * HIDDEN]f32,
    aconv_proj_q8p: []const u8,
    fconv_proj_q8p: []const u8,
    qkv_q8p: []const u8,
    wo_q8p: []const u8,
    bo_mlp_gu: ?hrx.Buffer = null,
    mlp_gu_hi: []const u8,
    mlp_gu_lo: []const u8,
    bo_mlp_dn0: ?hrx.Buffer = null,
    mlp_dn0_hi: []const u8,
    mlp_dn0_lo: []const u8,
    mlp_dn1_q8p: []const u8,

    fn deinit(self: *DFlash2Layer) void {
        if (self.bo_mlp_gu) |*b| b.deinit();
        if (self.bo_mlp_dn0) |*b| b.deinit();
    }
};

pub const DFlash2Proposal = struct {
    tokens: [MASK_ROWS]u32 = @splat(0),
    top_probs: [MASK_ROWS]f32 = @splat(0.0),
    dists: [MASK_ROWS]samp.Dist32 = undefined,
    verify_width: usize = 0,
    raw_len: usize = 0,
};

pub const DFlash2Drafter = struct {
    a: std.mem.Allocator,
    xf: xfmt.XdnaFile,
    vocab_size: usize,
    mask_token_id: u32,
    is_causal: bool,
    rope_theta: f32,
    rms_eps: f32,
    tau: f64,
    edge_w: f64,
    fixed_width: i32,
    lm_chunks: usize,
    use_npu_mlp: bool,
    target_layers: [5]u32,
    inv_freq: [HEAD_DIM / 2]f32,
    mask_emb: [HIDDEN]f32,

    fc_q8p: []const u8,
    enc_norm: [HIDDEN]f32,
    out_norm: [HIDDEN]f32,
    sel_hidden_q8p: []const u8,
    sel_pred_q8p: []const u8,
    sel_succ_q8p: []const u8,
    layers: [N_LAYERS]DFlash2Layer,

    pub fn load(
        a: std.mem.Allocator,
        ctx: *const hrx.Context,
        path: [*:0]const u8,
        mask_emb: *const [HIDDEN]f32,
        n_target_lm_chunks: usize,
    ) !*DFlash2Drafter {
        const d = try a.create(DFlash2Drafter);
        errdefer a.destroy(d);
        d.a = a;
        d.xf = try xfmt.XdnaFile.openMmap(a, path);
        errdefer d.xf.close();

        const arch = d.xf.getStr("arch") orelse "";
        if (!std.mem.eql(u8, arch, "qwen4_dflash2")) return error.InvalidDFlash2Arch;

        d.vocab_size = d.xf.getU32("vocab_size") orelse 248320;
        d.mask_token_id = d.xf.getU32("mask_token_id") orelse 248077;
        d.is_causal = (d.xf.getU32("is_causal") orelse 1) != 0;
        d.rope_theta = d.xf.getF32("rope_theta") orelse 10_000_000.0;
        d.rms_eps = d.xf.getF32("rms_eps") orelse 1e-6;
        d.tau = std.math.clamp(readEnvF64("ZIG_XDNA_DFLASH_TAU", 1.0), 0.1, 5.0);
        d.edge_w = std.math.clamp(readEnvF64("ZIG_XDNA_DFLASH_EDGE_W", 1.0), 0.0, 5.0);
        d.fixed_width = readEnvI32("ZIG_XDNA_DFLASH_FIXED_W", -1);
        d.use_npu_mlp = readEnvI32("ZIG_XDNA_DFLASH_NPU_MLP", 0) > 0;
        const def_lm_c: usize = @min(n_target_lm_chunks, @as(usize, @intCast(std.math.clamp(readEnvI32("ZIG_XDNA_DFLASH_LM_CHUNKS", 8), 1, 21))));
        d.lm_chunks = def_lm_c;
        d.mask_emb = mask_emb.*;

        d.target_layers = .{
            d.xf.getU32("target_layer_0") orelse 20,
            d.xf.getU32("target_layer_1") orelse 24,
            d.xf.getU32("target_layer_2") orelse 28,
            d.xf.getU32("target_layer_3") orelse 32,
            d.xf.getU32("target_layer_4") orelse 36,
        };
        for (0..HEAD_DIM / 2) |i| {
            d.inv_freq[i] = 1.0 / std.math.pow(f32, d.rope_theta, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(HEAD_DIM)));
        }

        const copyF32 = struct {
            fn f(xf: *const xfmt.XdnaFile, name: []const u8, dst: []f32) !void {
                const tv = xf.findTensor(name) orelse return error.TensorNotFound;
                if (tv.data.len != dst.len * 4) return error.TensorSizeMismatch;
                @memcpy(std.mem.sliceAsBytes(dst), tv.data);
            }
        }.f;

        d.fc_q8p = (d.xf.findTensor("fc.q8p") orelse return error.TensorNotFound).data;
        try copyF32(&d.xf, "enc_norm.f32", &d.enc_norm);
        try copyF32(&d.xf, "out_norm.f32", &d.out_norm);
        d.sel_hidden_q8p = (d.xf.findTensor("sel_hidden.q8p") orelse return error.TensorNotFound).data;
        d.sel_pred_q8p = (d.xf.findTensor("sel_pred.q8p") orelse return error.TensorNotFound).data;
        d.sel_succ_q8p = (d.xf.findTensor("sel_succ.q8p") orelse return error.TensorNotFound).data;

        var nb: [96]u8 = undefined;
        var initialized_l: usize = 0;
        errdefer {
            for (0..initialized_l) |li| d.layers[li].deinit();
        }
        for (0..N_LAYERS) |l| {
            var lw: DFlash2Layer = undefined;
            lw.bo_mlp_gu = null;
            lw.bo_mlp_dn0 = null;
            try copyF32(&d.xf, std.fmt.bufPrint(&nb, "blk.{d}.in_norm.f32", .{l}) catch unreachable, &lw.in_norm);
            try copyF32(&d.xf, std.fmt.bufPrint(&nb, "blk.{d}.post_norm.f32", .{l}) catch unreachable, &lw.post_norm);
            try copyF32(&d.xf, std.fmt.bufPrint(&nb, "blk.{d}.q_norm.f32", .{l}) catch unreachable, &lw.q_norm);
            try copyF32(&d.xf, std.fmt.bufPrint(&nb, "blk.{d}.k_norm.f32", .{l}) catch unreachable, &lw.k_norm);
            try copyF32(&d.xf, std.fmt.bufPrint(&nb, "blk.{d}.aconv_base.f32", .{l}) catch unreachable, &lw.aconv_base);
            try copyF32(&d.xf, std.fmt.bufPrint(&nb, "blk.{d}.fconv_base.f32", .{l}) catch unreachable, &lw.fconv_base);

            lw.aconv_proj_q8p = (d.xf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.aconv_proj.q8p", .{l}) catch unreachable) orelse return error.TensorNotFound).data;
            lw.fconv_proj_q8p = (d.xf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.fconv_proj.q8p", .{l}) catch unreachable) orelse return error.TensorNotFound).data;
            lw.qkv_q8p = (d.xf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.qkv.q8p", .{l}) catch unreachable) orelse return error.TensorNotFound).data;
            lw.wo_q8p = (d.xf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.wo.q8p", .{l}) catch unreachable) orelse return error.TensorNotFound).data;

            lw.mlp_gu_hi = (d.xf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.mlp_gu.iron", .{l}) catch unreachable) orelse return error.TensorNotFound).data;
            lw.mlp_gu_lo = (d.xf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.mlp_gu.lo.iron", .{l}) catch unreachable) orelse return error.TensorNotFound).data;
            lw.mlp_dn0_hi = (d.xf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.mlp_dn0.iron", .{l}) catch unreachable) orelse return error.TensorNotFound).data;
            lw.mlp_dn0_lo = (d.xf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.mlp_dn0.lo.iron", .{l}) catch unreachable) orelse return error.TensorNotFound).data;
            lw.mlp_dn1_q8p = (d.xf.findTensor(std.fmt.bufPrint(&nb, "blk.{d}.mlp_dn1.q8p", .{l}) catch unreachable) orelse return error.TensorNotFound).data;

            if (ctx.allocBuffer(lw.mlp_gu_hi.len)) |b_gu| {
                var bm = b_gu;
                @memcpy(bm.bytes(), lw.mlp_gu_hi);
                if (bm.flush()) |_| {
                    lw.bo_mlp_gu = bm;
                } else |_| {
                    bm.deinit();
                }
            } else |_| {}
            if (ctx.allocBuffer(lw.mlp_dn0_hi.len)) |b_dn| {
                var bm = b_dn;
                @memcpy(bm.bytes(), lw.mlp_dn0_hi);
                if (bm.flush()) |_| {
                    lw.bo_mlp_dn0 = bm;
                } else |_| {
                    bm.deinit();
                }
            } else |_| {}

            d.layers[l] = lw;
            initialized_l += 1;
        }
        return d;
    }

    pub fn deinit(self: *DFlash2Drafter) void {
        for (&self.layers) |*lw| lw.deinit();
        self.xf.close();
        self.a.destroy(self);
    }

    /// Return `0..4` if `layer_idx` is one of DFlash2's 5 target feature tap layers (`{20, 24, 28, 32, 36}`), else `null`.
    pub inline fn tapSlotForLayer(self: *const DFlash2Drafter, layer_idx: usize) ?usize {
        inline for (0..5) |s| {
            if (self.target_layers[s] == layer_idx) return s;
        }
        return null;
    }

    inline fn applyNeoxRope128(self: *const DFlash2Drafter, vec: *[HEAD_DIM]f32, pos: usize) void {
        const fpos: f32 = @floatFromInt(pos);
        const half = HEAD_DIM / 2; // 64
        for (0..half) |i| {
            const ang = fpos * self.inv_freq[i];
            const cs = @cos(ang);
            const sn = @sin(ang);
            const v0 = vec[i];
            const v1 = vec[i + half];
            vec[i] = v0 * cs - v1 * sn;
            vec[i + half] = v1 * cs + v0 * sn;
        }
    }

    /// Encode & inject `feats` (`[n][10240]` committed target `hc_mixed` features at positions `[pos0 .. pos0 + n)`)
    /// into all 5 layers' `2112`-row F16 sliding-window KV rings!
    pub fn injectCommitted(
        self: *const DFlash2Drafter,
        pool: *q4.ThreadPool,
        st: *DFlash2State,
        feats: []const [FEAT_DIM]f32,
        pos0: usize,
    ) void {
        const n = feats.len;
        if (n == 0) return;

        // If positions jumped or rewound (any pos0 < valid_end), reset `first_pos` so stale ring rows cannot be attended
        if (pos0 != st.valid_end) {
            if (pos0 < st.first_pos or pos0 < st.valid_end) {
                st.first_pos = pos0;
            }
        }

        // Only the last `WINDOW` positions can ever be attended to!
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

            // 1. `c_enc = rms_norm(fc . feats, enc_norm)` (`2048 x 10240` Planar Q8_BF16)
            const FcCtx = struct {
                w_pl: []const u8,
                qxs: [8]q4.QuantXQ8Ref,
                m: usize,
                out: *[8][HIDDEN]f32,
                fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (g0..g1) |gi| {
                        const r0 = gi * 4;
                        if (c.m <= 4) {
                            var ql: [4]q4.QuantXQ8Ref = undefined;
                            inline for (0..4) |t| ql[t] = c.qxs[t];
                            const v4 = q4.dotQ8Planar4xB(4, FEAT_DIM, c.w_pl, HIDDEN, r0, ql);
                            for (0..c.m) |t| inline for (0..4) |j| {
                                c.out[t][r0 + j] = v4[j][t];
                            };
                        } else {
                            const v8 = q4.dotQ8Planar4xB(8, FEAT_DIM, c.w_pl, HIDDEN, r0, c.qxs);
                            for (0..c.m) |t| inline for (0..4) |j| {
                                c.out[t][r0 + j] = v8[j][t];
                            };
                        }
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

            // 2. Compute `wk . c` + `wv . c` (`512` rows in `qkv.q8p[2048..2560]`) + `k_norm` + NeoX RoPE across all 5 layers in parallel!
            const Kv5Ctx = struct {
                dr: *const DFlash2Drafter,
                st: *DFlash2State,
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
                            if (c.m <= 4) {
                                var ql: [4]q4.QuantXQ8Ref = undefined;
                                inline for (0..4) |t| ql[t] = c.qxs[t];
                                const v4 = q4.dotQ8Planar4xB(4, HIDDEN, lw.qkv_q8p, QKV_ROWS, Q_DIM + r, ql);
                                for (0..c.m) |t| inline for (0..4) |j| {
                                    kv_raw[t][r + j] = v4[j][t];
                                };
                            } else {
                                const v8 = q4.dotQ8Planar4xB(8, HIDDEN, lw.qkv_q8p, QKV_ROWS, Q_DIM + r, c.qxs);
                                for (0..c.m) |t| inline for (0..4) |j| {
                                    kv_raw[t][r + j] = v8[j][t];
                                };
                            }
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

    inline fn dynConvSide0(
        x_in: *const [BLOCK_SIZE][HIDDEN]f32,
        coef: *const [BLOCK_SIZE][CONV_COEF]f32,
        base_k: *const [4 * HIDDEN]f32,
        out: *[BLOCK_SIZE][HIDDEN]f32,
    ) void {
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

    inline fn convAddNormSide1(
        y_in: *const [BLOCK_SIZE][HIDDEN]f32,
        coef: *const [BLOCK_SIZE][CONV_COEF]f32,
        base_k: *const [4 * HIDDEN]f32,
        x_res: *[BLOCK_SIZE][HIDDEN]f32,
        norm_w: *const [HIDDEN]f32,
        eps: f32,
        h_out: *[BLOCK_SIZE][HIDDEN]f32,
    ) void {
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
                const cval: V16 = if (r == 0)
                    w0 * yc
                else
                    @mulAdd(V16, w0, yc, w1 * @as(V16, y_in[r - 1][col..][0..16].*));
                x_res[r][col..][0..16].* = @as(V16, x_res[r][col..][0..16].*) + cval;
            }
            q4.rmsNorm(&h_out[r], &x_res[r], norm_w, eps);
        }
    }

    /// Propose up to `max_drafts` (`1..7`) tokens in ONE `B=8` parallel NPU+Zen5 pass!
    pub fn propose(
        self: *const DFlash2Drafter,
        ctx: *const hrx.Context,
        pool: *q4.ThreadPool,
        exe_b16_12k: ?*const hrx.Executable,
        exe_b16_out: ?*const hrx.Executable,
        bo_b16: ?*hrx.Buffer,
        bo_c16: ?*hrx.Buffer,
        lm_bos: []hrx.Buffer,
        lm_head_q8p: []const u8,
        tail_tiles: []const u32,
        st: *DFlash2State,
        anchor_tok: u32,
        anchor_emb: *const [HIDDEN]f32,
        pos: usize,
        max_drafts: usize,
        sampled: bool,
        sampling: samp.SamplingParams,
        fed_ids: []const u32,
        rng: std.Random,
    ) !DFlash2Proposal {
        const want_max = @min(MASK_ROWS, max_drafts);
        if (want_max == 0) return .{};

        var x: [BLOCK_SIZE][HIDDEN]f32 = undefined;
        var h: [BLOCK_SIZE][HIDDEN]f32 = undefined;
        var hc: [BLOCK_SIZE][HIDDEN]f32 = undefined;
        var coef: [BLOCK_SIZE][CONV_COEF]f32 = undefined;
        var qkv_out: [BLOCK_SIZE][QKV_ROWS]f32 = undefined;
        var attn_out: [BLOCK_SIZE][HIDDEN]f32 = undefined;
        var y: [BLOCK_SIZE][HIDDEN]f32 = undefined;
        var gu_flat: [BLOCK_SIZE * 2 * FF_DIM]f32 = undefined;
        var act: [BLOCK_SIZE][FF_DIM]f32 = undefined;

        x[0] = anchor_emb.*;
        for (1..BLOCK_SIZE) |r| x[r] = self.mask_emb;
        for (0..BLOCK_SIZE) |r| q4.rmsNorm(&h[r], &x[r], &self.layers[0].in_norm, self.rms_eps);

        var q8_q: [BLOCK_SIZE][HIDDEN]i8 = undefined;
        var q8_dx: [BLOCK_SIZE][HIDDEN / 32]f32 = undefined;
        var q8_b: [BLOCK_SIZE][HIDDEN / 32]f32 = undefined;
        var q8_refs: [BLOCK_SIZE]q4.QuantXQ8Ref = undefined;

        var i4_qe: [BLOCK_SIZE][4096 / 2]i8 = undefined;
        var i4_qo: [BLOCK_SIZE][4096 / 2]i8 = undefined;
        var i4_dx: [BLOCK_SIZE][4096 / 32]f32 = undefined;
        var i4_b8: [BLOCK_SIZE][4096 / 32]f32 = undefined;
        var i4_refs: [BLOCK_SIZE]q4.QuantXIronRef = undefined;

        const win_m1: usize = WINDOW - 1;
        const lo_ctx: usize = @max(st.first_pos, if (pos > win_m1) pos - win_m1 else 0);
        const nctx: usize = if (pos > lo_ctx) pos - lo_ctx else 0;
        const inv_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));

        // 1. Run all 5 DFlash2 layers at B = 8!
        for (0..N_LAYERS) |l| {
            const lw = &self.layers[l];

            // 1a. `aconv_proj.q8p` (`512 x 2048`) + `DynConv(side=0)`
            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&h[r], &q8_q[r], &q8_dx[r], &q8_b[r]);
            {
                const Proj512Ctx = struct {
                    w_pl: []const u8,
                    qxs: [BLOCK_SIZE]q4.QuantXQ8Ref,
                    out: *[BLOCK_SIZE][CONV_COEF]f32,
                    fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (g0..g1) |gi| {
                            const r0 = gi * 4;
                            const v8 = q4.dotQ8Planar4xB(BLOCK_SIZE, HIDDEN, c.w_pl, CONV_COEF, r0, c.qxs);
                            inline for (0..4) |j| inline for (0..BLOCK_SIZE) |t| {
                                c.out[t][r0 + j] = v8[j][t];
                            };
                        }
                    }
                };
                const pctx = Proj512Ctx{ .w_pl = lw.aconv_proj_q8p, .qxs = q8_refs, .out = &coef };
                pool.parallelFor(CONV_COEF / 4, Proj512Ctx.run, @ptrCast(&pctx));
            }
            dynConvSide0(&h, &coef, &lw.aconv_base, &hc);

            // 1b. `qkv.q8p` (`2560 x 2048` Planar Q8_BF16 at B = 8)
            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&hc[r], &q8_q[r], &q8_dx[r], &q8_b[r]);
            {
                const QkvCtx = struct {
                    w_pl: []const u8,
                    qxs: [BLOCK_SIZE]q4.QuantXQ8Ref,
                    out: *[BLOCK_SIZE][QKV_ROWS]f32,
                    fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (g0..g1) |gi| {
                            const r0 = gi * 4;
                            const v8 = q4.dotQ8Planar4xB(BLOCK_SIZE, HIDDEN, c.w_pl, QKV_ROWS, r0, c.qxs);
                            inline for (0..4) |j| inline for (0..BLOCK_SIZE) |t| {
                                c.out[t][r0 + j] = v8[j][t];
                            };
                        }
                    }
                };
                const qctx = QkvCtx{ .w_pl = lw.qkv_q8p, .qxs = q8_refs, .out = &qkv_out };
                pool.parallelFor(QKV_ROWS / 4, QkvCtx.run, @ptrCast(&qctx));
            }

            // 1c. `QkNormRope` (NeoX half-split `[0..64, 64..128]`) + Block F16 KV
            var k_blk_f16: [BLOCK_SIZE][KV_DIM]f16 = undefined;
            var v_blk_f16: [BLOCK_SIZE][KV_DIM]f16 = undefined;
            for (0..BLOCK_SIZE) |r| {
                const p_cur = pos + r;
                for (0..N_HEADS) |qh| {
                    const qs = qkv_out[r][qh * HEAD_DIM .. (qh + 1) * HEAD_DIM];
                    q4.rmsNorm(qs, qs, &lw.q_norm, self.rms_eps);
                    self.applyNeoxRope128(qs[0..HEAD_DIM], p_cur);
                }
                for (0..N_KV) |kh| {
                    const ks = qkv_out[r][Q_DIM + kh * HEAD_DIM .. Q_DIM + (kh + 1) * HEAD_DIM];
                    q4.rmsNorm(ks, ks, &lw.k_norm, self.rms_eps);
                    self.applyNeoxRope128(ks[0..HEAD_DIM], p_cur);
                }
                q4.storeF32ToF16(&k_blk_f16[r], qkv_out[r][Q_DIM .. Q_DIM + KV_DIM]);
                q4.storeF32ToF16(&v_blk_f16[r], qkv_out[r][Q_DIM + KV_DIM .. QKV_ROWS]);
            }

            // 1d. 16-head parallel Block-Causal + Sliding-Window F16 Flash-Attention (`reads K/V ring ONCE for all 8 rows!`)
            {
                const AttnCtx = struct {
                    qkv: *const [BLOCK_SIZE][QKV_ROWS]f32,
                    kc: []const f16,
                    vc: []const f16,
                    kb: *const [BLOCK_SIZE][KV_DIM]f16,
                    vb: *const [BLOCK_SIZE][KV_DIM]f16,
                    out: *[BLOCK_SIZE][HIDDEN]f32,
                    lo: usize,
                    nctx: usize,
                    causal: bool,
                    invs: f32,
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

                            // Context keys `[lo .. lo + nctx)` (seen by ALL 8 block rows!)
                            var tb: usize = 0;
                            while (tb < c.nctx) : (tb += 16) {
                                const tend = @min(tb + 16, c.nctx);
                                const blen = tend - tb;
                                var bs: [BLOCK_SIZE][16]f32 = undefined;
                                var bmax: [BLOCK_SIZE]f32 = @splat(-std.math.inf(f32));
                                for (0..blen) |j| {
                                    const slot = (c.lo + tb + j) % RING_CAP;
                                    const kk = c.kc[slot * KV_DIM + kvh * HEAD_DIM ..][0..HEAD_DIM];
                                    const ds = q4.dotF32F16Batch(BLOCK_SIZE, qhs, kk);
                                    inline for (0..BLOCK_SIZE) |r| {
                                        const s = ds[r] * c.invs;
                                        bs[r][j] = s;
                                        if (s > bmax[r]) bmax[r] = s;
                                    }
                                }
                                inline for (0..BLOCK_SIZE) |r| {
                                    const nm = @max(m_run[r], bmax[r]);
                                    if (l_run[r] > 0.0 and nm > m_run[r]) {
                                        const al = @exp(m_run[r] - nm);
                                        const av: V16 = @splat(al);
                                        l_run[r] *= al;
                                        var d: usize = 0;
                                        while (d < HEAD_DIM) : (d += 16) ohs[r][d..][0..16].* = @as(V16, ohs[r][d..][0..16].*) * av;
                                    }
                                    m_run[r] = nm;
                                }
                                for (0..blen) |j| {
                                    const slot = (c.lo + tb + j) % RING_CAP;
                                    const vv = c.vc[slot * KV_DIM + kvh * HEAD_DIM ..][0..HEAD_DIM];
                                    var ps: [BLOCK_SIZE]f32 = undefined;
                                    inline for (0..BLOCK_SIZE) |r| {
                                        const p = @exp(bs[r][j] - m_run[r]);
                                        ps[r] = p;
                                        l_run[r] += p;
                                    }
                                    q4.axpyF16Batch(BLOCK_SIZE, ohs, ps, vv);
                                }
                            }

                            // Block keys `0..7` (`causal`: row `r` sees block keys `0..r`!)
                            var bs_b: [BLOCK_SIZE][BLOCK_SIZE]f32 = undefined;
                            var bmax_b: [BLOCK_SIZE]f32 = @splat(-std.math.inf(f32));
                            for (0..BLOCK_SIZE) |bk| {
                                const kk = c.kb[bk][kvh * HEAD_DIM .. (kvh + 1) * HEAD_DIM];
                                const ds = q4.dotF32F16Batch(BLOCK_SIZE, qhs, kk);
                                inline for (0..BLOCK_SIZE) |r| {
                                    const seen = !c.causal or bk <= r;
                                    const s = if (seen) ds[r] * c.invs else -std.math.inf(f32);
                                    bs_b[r][bk] = s;
                                    if (s > bmax_b[r]) bmax_b[r] = s;
                                }
                            }
                            inline for (0..BLOCK_SIZE) |r| {
                                const nm = @max(m_run[r], bmax_b[r]);
                                if (l_run[r] > 0.0 and nm > m_run[r]) {
                                    const al = @exp(m_run[r] - nm);
                                    const av: V16 = @splat(al);
                                    l_run[r] *= al;
                                    var d: usize = 0;
                                    while (d < HEAD_DIM) : (d += 16) ohs[r][d..][0..16].* = @as(V16, ohs[r][d..][0..16].*) * av;
                                }
                                m_run[r] = nm;
                            }
                            for (0..BLOCK_SIZE) |bk| {
                                const vv = c.vb[bk][kvh * HEAD_DIM .. (kvh + 1) * HEAD_DIM];
                                var ps: [BLOCK_SIZE]f32 = undefined;
                                inline for (0..BLOCK_SIZE) |r| {
                                    const seen = !c.causal or bk <= r;
                                    const p: f32 = if (seen) @exp(bs_b[r][bk] - m_run[r]) else 0.0;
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
                    .out = &attn_out, .lo = lo_ctx, .nctx = nctx, .causal = self.is_causal, .invs = inv_scale,
                };
                pool.parallelForStep(N_HEADS, 1, AttnCtx.run, @ptrCast(&actx));
            }

            // 1e. `wo.q8p` (`2048 x 2048` Planar Q8_BF16 at B = 8) + `ConvAddNorm(side=1)`
            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&attn_out[r], &q8_q[r], &q8_dx[r], &q8_b[r]);
            {
                const WoCtx = struct {
                    w_pl: []const u8,
                    qxs: [BLOCK_SIZE]q4.QuantXQ8Ref,
                    out: *[BLOCK_SIZE][HIDDEN]f32,
                    fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (g0..g1) |gi| {
                            const r0 = gi * 4;
                            const v8 = q4.dotQ8Planar4xB(BLOCK_SIZE, HIDDEN, c.w_pl, HIDDEN, r0, c.qxs);
                            inline for (0..4) |j| inline for (0..BLOCK_SIZE) |t| {
                                c.out[t][r0 + j] = v8[j][t];
                            };
                        }
                    }
                };
                const wctx = WoCtx{ .w_pl = lw.wo_q8p, .qxs = q8_refs, .out = &y };
                pool.parallelFor(HIDDEN / 4, WoCtx.run, @ptrCast(&wctx));
            }
            convAddNormSide1(&y, &coef, &lw.aconv_base, &x, &lw.post_norm, self.rms_eps, &h);

            // 1f. `fconv_proj.q8p` (`512 x 2048`) + `DynConv(side=0)`
            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&h[r], &q8_q[r], &q8_dx[r], &q8_b[r]);
            {
                const FProjCtx = struct {
                    w_pl: []const u8,
                    qxs: [BLOCK_SIZE]q4.QuantXQ8Ref,
                    out: *[BLOCK_SIZE][CONV_COEF]f32,
                    fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (g0..g1) |gi| {
                            const r0 = gi * 4;
                            const v8 = q4.dotQ8Planar4xB(BLOCK_SIZE, HIDDEN, c.w_pl, CONV_COEF, r0, c.qxs);
                            inline for (0..4) |j| inline for (0..BLOCK_SIZE) |t| {
                                c.out[t][r0 + j] = v8[j][t];
                            };
                        }
                    }
                };
                const fpctx = FProjCtx{ .w_pl = lw.fconv_proj_q8p, .qxs = q8_refs, .out = &coef };
                pool.parallelFor(CONV_COEF / 4, FProjCtx.run, @ptrCast(&fpctx));
            }
            dynConvSide0(&h, &coef, &lw.fconv_base, &hc);

            // 1g. MLP Gate+Up (`12288 x 2048` Dual 8-Bit: fused Zen 5 VNNI or optional XDNA 2 NPU `exe_b16_12k`)
            const use_npu_gu = (self.use_npu_mlp and exe_b16_12k != null and bo_b16 != null and bo_c16 != null and lw.bo_mlp_gu != null);
            if (use_npu_gu) {
                fillB16Slot2k(bo_b16.?.ptr, 2 * FF_DIM, &hc);
                try bo_b16.?.flushRange(0, B16_SLOT_BYTES);
                const refs = [3]hrx.BufferRef{
                    lw.bo_mlp_gu.?.ref(),
                    bo_b16.?.refSlice(0, B16_SLOT_BYTES),
                    bo_c16.?.refSlice(0, C16_SLOT_BYTES_12K),
                };
                try ctx.recordDispatch(exe_b16_12k.?, &refs);
                try ctx.flush();
            }

            for (0..BLOCK_SIZE) |r| {
                i4_refs[r] = q4.quantizeXIron(&hc[r], i4_qe[r][0 .. HIDDEN / 2], i4_qo[r][0 .. HIDDEN / 2], i4_dx[r][0 .. HIDDEN / 32], i4_b8[r][0 .. HIDDEN / 32]);
            }
            {
                const GuCpuCtx = struct {
                    hi_b: []const u8,
                    lo_b: []const u8,
                    do_hi: bool,
                    qxs: [BLOCK_SIZE]q4.QuantXIronRef,
                    out_f: *[BLOCK_SIZE * 2 * FF_DIM]f32,
                    fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        const tb = iron.tileBytes(8, HIDDEN);
                        var q_lo: [4]q4.QuantXIronRef = undefined;
                        var q_hi: [4]q4.QuantXIronRef = undefined;
                        inline for (0..4) |t| {
                            q_lo[t] = c.qxs[t];
                            q_hi[t] = c.qxs[4 + t];
                        }
                        for (t0..t1) |lt| {
                            const row = lt * 8;
                            var lo0: [4][8]f32 = undefined;
                            var lo1: [4][8]f32 = undefined;
                            q4.ironTileMatvecVnni(4, c.lo_b[lt * tb .. (lt + 1) * tb], q_lo, 8, HIDDEN, &lo0);
                            q4.ironTileMatvecVnni(4, c.lo_b[lt * tb .. (lt + 1) * tb], q_hi, 8, HIDDEN, &lo1);
                            if (c.do_hi) {
                                var hi0: [4][8]f32 = undefined;
                                var hi1: [4][8]f32 = undefined;
                                q4.ironTileMatvecVnni(4, c.hi_b[lt * tb .. (lt + 1) * tb], q_lo, 8, HIDDEN, &hi0);
                                q4.ironTileMatvecVnni(4, c.hi_b[lt * tb .. (lt + 1) * tb], q_hi, 8, HIDDEN, &hi1);
                                inline for (0..4) |bi| inline for (0..8) |ri| {
                                    c.out_f[bi * (2 * FF_DIM) + row + ri] = hi0[bi][ri] + lo0[bi][ri];
                                    c.out_f[(4 + bi) * (2 * FF_DIM) + row + ri] = hi1[bi][ri] + lo1[bi][ri];
                                };
                            } else {
                                inline for (0..4) |bi| {
                                    @memcpy(c.out_f[bi * (2 * FF_DIM) + row ..][0..8], &lo0[bi]);
                                    @memcpy(c.out_f[(4 + bi) * (2 * FF_DIM) + row ..][0..8], &lo1[bi]);
                                }
                            }
                        }
                    }
                };
                const gctx = GuCpuCtx{ .hi_b = lw.mlp_gu_hi, .lo_b = lw.mlp_gu_lo, .do_hi = !use_npu_gu, .qxs = i4_refs, .out_f = &gu_flat };
                pool.parallelForStep((2 * FF_DIM) / 8, 8, GuCpuCtx.run, @ptrCast(&gctx));
            }
            if (use_npu_gu) {
                try ctx.synchronize();
                try bo_c16.?.invalidateRange(0, C16_SLOT_BYTES_12K);
                unpackC16SlotAdd(bo_c16.?.ptr, 2 * FF_DIM, 2 * FF_DIM, BLOCK_SIZE, &gu_flat);
            }
            for (0..BLOCK_SIZE) |r| {
                const gr = gu_flat[r * 2 * FF_DIM .. r * 2 * FF_DIM + FF_DIM];
                const ur = gu_flat[r * 2 * FF_DIM + FF_DIM .. (r + 1) * 2 * FF_DIM];
                q4.swiglu(&act[r], gr, ur);
            }

            // 1h. MLP Down (`2048 x 6144` = `4096` Dual 8-Bit IRON + `2048` Planar Q8)
            const use_npu_dn = (self.use_npu_mlp and exe_b16_out != null and bo_b16 != null and bo_c16 != null and lw.bo_mlp_dn0 != null);
            if (use_npu_dn) {
                fillB16Slot4k(bo_b16.?.ptr, &act);
                try bo_b16.?.flushRange(0, B16_SLOT_BYTES);
                const refs = [3]hrx.BufferRef{
                    lw.bo_mlp_dn0.?.ref(),
                    bo_b16.?.refSlice(0, B16_SLOT_BYTES),
                    bo_c16.?.refSlice(0, C16_SLOT_BYTES_OUT),
                };
                try ctx.recordDispatch(exe_b16_out.?, &refs);
                try ctx.flush();
            }

            for (0..BLOCK_SIZE) |r| {
                i4_refs[r] = q4.quantizeXIron(act[r][0..4096], &i4_qe[r], &i4_qo[r], &i4_dx[r], &i4_b8[r]);
                q8_refs[r] = q4.quantizeXQ8(act[r][4096..FF_DIM], &q8_q[r], &q8_dx[r], &q8_b[r]);
            }
            {
                const DnCpuCtx = struct {
                    hi_b: []const u8,
                    lo_b: []const u8,
                    dn1_pl: []const u8,
                    do_hi: bool,
                    i4s: [BLOCK_SIZE]q4.QuantXIronRef,
                    q8s: [BLOCK_SIZE]q4.QuantXQ8Ref,
                    out: *[BLOCK_SIZE][HIDDEN]f32,
                    fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        const tb4 = iron.tileBytes(4, 4096);
                        var i4_lo: [4]q4.QuantXIronRef = undefined;
                        var i4_hi: [4]q4.QuantXIronRef = undefined;
                        inline for (0..4) |t| {
                            i4_lo[t] = c.i4s[t];
                            i4_hi[t] = c.i4s[4 + t];
                        }
                        for (t0..t1) |lt| {
                            const r0 = lt * 4;
                            var lo0: [4][4]f32 = undefined;
                            var lo1: [4][4]f32 = undefined;
                            q4.ironTileMatvecVnni(4, c.lo_b[lt * tb4 .. (lt + 1) * tb4], i4_lo, 4, 4096, &lo0);
                            q4.ironTileMatvecVnni(4, c.lo_b[lt * tb4 .. (lt + 1) * tb4], i4_hi, 4, 4096, &lo1);
                            const v8_q8 = q4.dotQ8Planar4xB(BLOCK_SIZE, 2048, c.dn1_pl, HIDDEN, r0, c.q8s);
                            if (c.do_hi) {
                                var hi0: [4][4]f32 = undefined;
                                var hi1: [4][4]f32 = undefined;
                                q4.ironTileMatvecVnni(4, c.hi_b[lt * tb4 .. (lt + 1) * tb4], i4_lo, 4, 4096, &hi0);
                                q4.ironTileMatvecVnni(4, c.hi_b[lt * tb4 .. (lt + 1) * tb4], i4_hi, 4, 4096, &hi1);
                                inline for (0..4) |bi| inline for (0..4) |ri| {
                                    c.out[bi][r0 + ri] = hi0[bi][ri] + lo0[bi][ri] + v8_q8[ri][bi];
                                    c.out[4 + bi][r0 + ri] = hi1[bi][ri] + lo1[bi][ri] + v8_q8[ri][4 + bi];
                                };
                            } else {
                                inline for (0..4) |bi| inline for (0..4) |ri| {
                                    c.out[bi][r0 + ri] = lo0[bi][ri] + v8_q8[ri][bi];
                                    c.out[4 + bi][r0 + ri] = lo1[bi][ri] + v8_q8[ri][4 + bi];
                                };
                            }
                        }
                    }
                };
                const dctx = DnCpuCtx{
                    .hi_b = lw.mlp_dn0_hi, .lo_b = lw.mlp_dn0_lo, .dn1_pl = lw.mlp_dn1_q8p,
                    .do_hi = !use_npu_dn, .i4s = i4_refs, .q8s = q8_refs, .out = &y,
                };
                pool.parallelForStep(HIDDEN / 4, 16, DnCpuCtx.run, @ptrCast(&dctx));
            }
            if (use_npu_dn) {
                try ctx.synchronize();
                try bo_c16.?.invalidateRange(0, C16_SLOT_BYTES_OUT);
                unpackC16Slot4kAdd(bo_c16.?.ptr, &y);
            }

            const next_norm: *const [HIDDEN]f32 = if (l + 1 < N_LAYERS) &self.layers[l + 1].in_norm else &self.out_norm;
            convAddNormSide1(&y, &coef, &lw.fconv_base, &x, next_norm, self.rms_eps, &h);
        }

        // 2. Score 7 mask rows (`h[1..8]`) against target LM head (NPU `exe_b16_12k` + Zen 5 VNNI -> Top-64 -> exact `lm_head.q8p` rescore -> Top-16!)
        const n_chunks = @min(lm_bos.len, self.lm_chunks);
        const npu_c: usize = if (exe_b16_12k != null and bo_b16 != null and bo_c16 != null) n_chunks / 2 else 0;
        const cpu_c: usize = n_chunks - npu_c;
        const n_tail = if (n_chunks < lm_bos.len) tail_tiles.len else 0;

        if (npu_c > 0) {
            fillB16Slot2k(bo_b16.?.ptr, LM_CHUNK, h[1..BLOCK_SIZE]);
            try bo_b16.?.flushRange(0, B16_SLOT_BYTES);
            for (0..npu_c) |c| {
                const refs = [3]hrx.BufferRef{
                    lm_bos[c].ref(),
                    bo_b16.?.refSlice(0, B16_SLOT_BYTES),
                    bo_c16.?.refSlice(c * C16_SLOT_BYTES_12K, C16_SLOT_BYTES_12K),
                };
                try ctx.recordDispatch(exe_b16_12k.?, &refs);
                if (c + 1 < npu_c) try ctx.recordBarrier();
            }
            try ctx.flush();
        }

        // Project `sel_hidden.q8p` (`256 x 2048`) + scan CPU LM chunks & tail tiles concurrently with NPU!
        var sel_hid: [MASK_ROWS][SEL_RANK]f32 = undefined;
        for (0..MASK_ROWS) |r| {
            q8_refs[r] = q4.quantizeXQ8(&h[1 + r], &q8_q[r], &q8_dx[r], &q8_b[r]);
            i4_refs[r] = q4.quantizeXIron(&h[1 + r], i4_qe[r][0 .. HIDDEN / 2], i4_qo[r][0 .. HIDDEN / 2], i4_dx[r][0 .. HIDDEN / 32], i4_b8[r][0 .. HIDDEN / 32]);
        }
        q8_refs[7] = q8_refs[0];
        i4_refs[7] = i4_refs[0];

        {
            const SelHidCtx = struct {
                w_pl: []const u8,
                qxs: [BLOCK_SIZE]q4.QuantXQ8Ref,
                out: *[MASK_ROWS][SEL_RANK]f32,
                fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (g0..g1) |gi| {
                        const r0 = gi * 4;
                        const v8 = q4.dotQ8Planar4xB(BLOCK_SIZE, HIDDEN, c.w_pl, SEL_RANK, r0, c.qxs);
                        inline for (0..4) |j| inline for (0..MASK_ROWS) |r| {
                            c.out[r][r0 + j] = v8[j][r];
                        };
                    }
                }
            };
            const sctx = SelHidCtx{ .w_pl = self.sel_hidden_q8p, .qxs = q8_refs, .out = &sel_hid };
            pool.parallelFor(SEL_RANK / 4, SelHidCtx.run, @ptrCast(&sctx));
        }

        var top64: [MASK_ROWS]Shortlist64 = @splat(.{});
        const total_cpu_tiles = cpu_c * (LM_CHUNK / 8) + n_tail;
        if (total_cpu_tiles > 0) {
            const n_blks: usize = 32;
            const act_blks = @min(n_blks, total_cpu_tiles);
            var blk_top: [n_blks][MASK_ROWS]Shortlist64 = @splat(@splat(.{}));
            const LmScanCtx = struct {
                bos: []hrx.Buffer,
                c0: usize,
                cpu_t: usize,
                tail_p: []const u32,
                vn: usize,
                i4s: [BLOCK_SIZE]q4.QuantXIronRef,
                btop: *[n_blks][MASK_ROWS]Shortlist64,
                tot_t: usize,
                nb: usize,
                fn run(b0: usize, b1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tb = iron.tileBytes(8, HIDDEN);
                    const per = (c.tot_t + c.nb - 1) / c.nb;
                    var q_lo: [4]q4.QuantXIronRef = undefined;
                    var q_hi: [3]q4.QuantXIronRef = undefined;
                    inline for (0..4) |t| q_lo[t] = c.i4s[t];
                    inline for (0..3) |t| q_hi[t] = c.i4s[4 + t];
                    for (b0..b1) |bi| {
                        const gt0 = bi * per;
                        if (gt0 >= c.tot_t) continue;
                        const gt1 = @min(gt0 + per, c.tot_t);
                        for (gt0..gt1) |wi| {
                            const gtile: usize = if (wi < c.cpu_t)
                                c.c0 * (LM_CHUNK / 8) + wi
                            else
                                c.tail_p[wi - c.cpu_t];
                            const row0 = gtile * 8;
                            if (row0 >= c.vn) continue;
                            const nr = @min(@as(usize, 8), c.vn - row0);
                            const ci = gtile / (LM_CHUNK / 8);
                            const lt = gtile % (LM_CHUNK / 8);
                            const tile = c.bos[ci].bytes()[lt * tb .. (lt + 1) * tb];
                            var to0: [4][8]f32 = undefined;
                            var to1: [3][8]f32 = undefined;
                            q4.ironTileMatvecVnni(4, tile, q_lo, 8, HIDDEN, &to0);
                            q4.ironTileMatvecVnni(3, tile, q_hi, 8, HIDDEN, &to1);
                            inline for (0..4) |t| for (0..nr) |ri| {
                                c.btop[bi][t].push(to0[t][ri], @intCast(row0 + ri));
                            };
                            inline for (0..3) |t| for (0..nr) |ri| {
                                c.btop[bi][4 + t].push(to1[t][ri], @intCast(row0 + ri));
                            };
                        }
                    }
                }
            };
            const lctx = LmScanCtx{
                .bos = lm_bos, .c0 = npu_c, .cpu_t = cpu_c * (LM_CHUNK / 8), .tail_p = tail_tiles[0..n_tail],
                .vn = self.vocab_size, .i4s = i4_refs, .btop = &blk_top, .tot_t = total_cpu_tiles, .nb = act_blks,
            };
            pool.parallelFor(act_blks, LmScanCtx.run, @ptrCast(&lctx));
            for (0..act_blks) |bi| {
                for (0..MASK_ROWS) |r| top64[r].mergeFrom(&blk_top[bi][r]);
            }
        }

        if (npu_c > 0) {
            try ctx.synchronize();
            try bo_c16.?.invalidateRange(0, npu_c * C16_SLOT_BYTES_12K);
            const n_nblks: usize = 16;
            var npu_btop: [n_nblks][MASK_ROWS]Shortlist64 = @splat(@splat(.{}));
            const tot_npu_ch = npu_c * (LM_CHUNK / 8);
            const NpuUnpackCtx = struct {
                ptr: [*]const u8,
                vn: usize,
                tot_ch: usize,
                btop: *[n_nblks][MASK_ROWS]Shortlist64,
                fn run(b0: usize, b1: usize, raw: *const anyopaque) void {
                    const uc: *const @This() = @ptrCast(@alignCast(raw));
                    const per = (uc.tot_ch + n_nblks - 1) / n_nblks;
                    const sh16: @Vector(16, u5) = @splat(16);
                    for (b0..b1) |bi| {
                        const g0 = bi * per;
                        if (g0 >= uc.tot_ch) continue;
                        const g1 = @min(g0 + per, uc.tot_ch);
                        for (g0..g1) |gch| {
                            const c = gch / (LM_CHUNK / 8);
                            const ch = gch % (LM_CHUNK / 8);
                            const row0 = c * LM_CHUNK + ch * 8;
                            if (row0 >= uc.vn) continue;
                            const nr = @min(@as(usize, 8), uc.vn - row0);
                            const y_u16: [*]const u16 = @ptrCast(@alignCast(uc.ptr + c * C16_SLOT_BYTES_12K));
                            const bc = ch * C16_SLOT_BF16;
                            var blk: [8][16]f32 = undefined;
                            inline for (0..8) |ri| {
                                const u16v: @Vector(16, u16) = y_u16[bc + ri * 16 ..][0..16].*;
                                blk[ri] = @as(V16, @bitCast(@as(@Vector(16, u32), u16v) << sh16));
                            }
                            for (0..MASK_ROWS) |t| {
                                for (0..nr) |ri| uc.btop[bi][t].push(blk[ri][t], @intCast(row0 + ri));
                            }
                        }
                    }
                }
            };
            const nuctx = NpuUnpackCtx{ .ptr = bo_c16.?.ptr, .vn = self.vocab_size, .tot_ch = tot_npu_ch, .btop = &npu_btop };
            pool.parallelFor(n_nblks, NpuUnpackCtx.run, @ptrCast(&nuctx));
            for (0..n_nblks) |bi| {
                for (0..MASK_ROWS) |r| top64[r].mergeFrom(&npu_btop[bi][r]);
            }
        }

        // 3. Exact `Q8_BF16 x FP32` rescoring of Top-64 -> sorted Top-16 per mask row!
        var cand_ids: [MASK_ROWS][SEL_TOPK]u32 = @splat(@splat(0));
        var cand_vals: [MASK_ROWS][SEL_TOPK]f32 = @splat(@splat(-std.math.inf(f32)));
        const apply_rep = (sampling.repeat_penalty > 1.001 and fed_ids.len > 0);
        const rwin_start = if (apply_rep and fed_ids.len > sampling.repeat_last_n) fed_ids.len - sampling.repeat_last_n else 0;
        const rwin = if (apply_rep) fed_ids[rwin_start..] else &[_]u32{};
        for (0..MASK_ROWS) |r| {
            var rescored: [SHORTLIST]ShortCand = top64[r].items;
            if (lm_head_q8p.len > 0) {
                for (&rescored) |*it| {
                    if (std.math.isFinite(it.val) and it.id < self.vocab_size) {
                        it.val = q4.dotQ8PlanarRowF32(lm_head_q8p, self.vocab_size, it.id, HIDDEN, &h[1 + r]);
                    }
                }
            }
            if (apply_rep) {
                for (&rescored) |*it| {
                    if (!std.math.isFinite(it.val)) continue;
                    var seen = false;
                    for (rwin) |rt| {
                        if (rt == it.id) {
                            seen = true;
                            break;
                        }
                    }
                    if (seen) {
                        it.val = if (it.val > 0.0) it.val / sampling.repeat_penalty else it.val * sampling.repeat_penalty;
                    }
                }
            }
            for (0..SEL_TOPK) |k| {
                var bi: usize = k;
                var bv: f32 = rescored[k].val;
                for (k + 1..SHORTLIST) |j| {
                    if (rescored[j].val > bv) {
                        bv = rescored[j].val;
                        bi = j;
                    }
                }
                if (bi != k) std.mem.swap(ShortCand, &rescored[k], &rescored[bi]);
                cand_ids[r][k] = rescored[k].id;
                cand_vals[r][k] = rescored[k].val;
            }
        }

        // 4. Decode only the `1 + 7 * 16 = 113` codebook rows (`< 6 us`) & run trilinear backward DP!
        var pred_root: [SEL_RANK]f32 = @splat(0.0);
        if (anchor_tok < self.vocab_size) {
            dequantPlanarQ8Row256(self.sel_pred_q8p, self.vocab_size, anchor_tok, &pred_root);
        }
        var pred_cands: [MASK_ROWS][SEL_TOPK][SEL_RANK]f32 = undefined;
        var succ_cands: [MASK_ROWS][SEL_TOPK][SEL_RANK]f32 = undefined;
        for (0..MASK_ROWS) |r| {
            for (0..SEL_TOPK) |k| {
                const tid = cand_ids[r][k];
                if (tid < self.vocab_size) {
                    dequantPlanarQ8Row256(self.sel_pred_q8p, self.vocab_size, tid, &pred_cands[r][k]);
                    dequantPlanarQ8Row256(self.sel_succ_q8p, self.vocab_size, tid, &succ_cands[r][k]);
                } else {
                    pred_cands[r][k] = @splat(0.0);
                    succ_cands[r][k] = @splat(0.0);
                }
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
                    const s = (@as(f64, u) + self.edge_w * @as(f64, edge)) / self.tau;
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

        var prop = DFlash2Proposal{ .raw_len = want_max };
        if (!sampled) {
            var cur: usize = 0;
            for (0..want_max) |step| {
                const pick: usize = choice[step][cur];
                prop.tokens[step] = cand_ids[step][pick];
                prop.top_probs[step] = chosen_prob[step][cur];
                prop.dists[step] = samp.Dist32.fromDeterministic(prop.tokens[step]);
                cur = pick;
            }
        } else {
            // Exact proposal distributions for Leviathan/Chen rejection sampling (`px / qx` lossless!)
            var cur: usize = 0;
            for (0..want_max) |step| {
                const prow: *const [SEL_RANK]f32 = if (step == 0) &pred_root else &pred_cands[step - 1][cur];
                var ph: [SEL_RANK]f32 = undefined;
                inline for (0..SEL_RANK / 16) |bi| {
                    ph[bi * 16 ..][0..16].* = @as(V16, prow[bi * 16 ..][0..16].*) * @as(V16, sel_hid[step][bi * 16 ..][0..16].*);
                }
                var topk_s = samp.TopK32{};
                for (0..SEL_TOPK) |ci| {
                    const u = cand_vals[step][ci];
                    if (!std.math.isFinite(u)) continue;
                    const edge = q4.dotF32(&ph, &succ_cands[step][ci]);
                    const s: f32 = @floatCast((@as(f64, u) + self.edge_w * @as(f64, edge)) / self.tau);
                    topk_s.push(s, cand_ids[step][ci]);
                }
                var sp_norep = sampling;
                sp_norep.repeat_penalty = 1.0;
                const dist = samp.Dist32.buildFromTopK(&topk_s, fed_ids, sp_norep);
                var max_p: f32 = 0.0;
                for (0..dist.len) |di| {
                    if (dist.probs[di] > max_p) max_p = dist.probs[di];
                }
                const drawn = dist.sample(rng);
                prop.tokens[step] = drawn;
                prop.top_probs[step] = max_p;
                prop.dists[step] = dist;
                var matched_ci: usize = 0;
                for (0..SEL_TOPK) |ci| {
                    if (cand_ids[step][ci] == drawn) {
                        matched_ci = ci;
                        break;
                    }
                }
                cur = matched_ci;
            }
        }

        if (self.fixed_width >= 0) {
            prop.verify_width = @min(want_max, @as(usize, @intCast(self.fixed_width)));
        } else {
            const cal = if (sampled) &st.cal_sampled else &st.cal_greedy;
            const rt = if (sampled) &st.rate_sampled else &st.rate_greedy;
            const w = chooseWidthAtRate(prop.top_probs[0..want_max], want_max, cal, &st.costs, pos, rt.rate, !sampled);
            // Always verify at least 1 draft when greedy (`B=2` costs only ~14% more than `B=1` on XDNA 2!)
            prop.verify_width = if (!sampled and w == 0) 1 else w;
        }
        return prop;
    }
};

test "Dinkelbach chooseWidthAtRate monotonic acceptance & sampled prefix causality" {
    const costs = Dflash2Costs{};
    const cal_g = Dflash2Calibration.init(false);
    const cal_s = Dflash2Calibration.init(true);
    const rt = Dflash2Rate.init(costs);

    // High confidence drafts -> verifies full 7-draft block!
    const high_p = [7]f32{ 0.99, 0.98, 0.96, 0.95, 0.92, 0.90, 0.88 };
    const w_hi = chooseWidthAtRate(&high_p, 7, &cal_g, &costs, 256, rt.rate, true);
    try std.testing.expectEqual(@as(usize, 7), w_hi);

    // Low tail confidence -> trims weak tail drafts!
    const mid_p = [7]f32{ 0.98, 0.95, 0.91, 0.12, 0.08, 0.05, 0.04 };
    const w_mid = chooseWidthAtRate(&mid_p, 7, &cal_g, &costs, 256, rt.rate, true);
    try std.testing.expect(w_mid >= 2 and w_mid <= 4);

    // Sampled causal rule (`lookahead = false`): changing p[w_s + 1 .. 7] MUST NOT alter width!
    var a_p = [7]f32{ 0.98, 0.95, 0.04, 0.99, 0.99, 0.99, 0.99 };
    var b_p = a_p;
    const w_s = chooseWidthAtRate(&a_p, 7, &cal_s, &costs, 256, rt.rate, false);
    for (w_s + 1..7) |i| b_p[i] = 0.01;
    try std.testing.expectEqual(w_s, chooseWidthAtRate(&b_p, 7, &cal_s, &costs, 256, rt.rate, false));
}
