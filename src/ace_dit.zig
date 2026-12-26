//! Pure-Zig ACE-Music-V1-Flash DiT (24L bidirectional Qwen3.5 + 2x 0.8B text encoders + AB3/midpoint flow solver).
//! Uses Planar Q8_BF16 AVX-512 VNNI GEMM + Zen 5 ThreadPool.

const std = @import("std");
const math = std.math;
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const q4 = @import("qwen4_ops.zig");
const tok_mod = @import("tokenizer.zig");
const vk_gpu = @import("vk_gpu.zig");
const xfmt = @import("xdna_format.zig");

const V16 = @Vector(16, f32);
pub const EOS_TOKEN_ID: u32 = 248044;

pub const Sampler = enum {
    midpoint,
    ab3,
    euler,
};

fn getF32(xf: *const xfmt.XdnaFile, name: []const u8) ![]const f32 {
    const tv = xf.findTensor(name) orelse return error.MissingTensor;
    return @alignCast(std.mem.bytesAsSlice(f32, tv.data));
}

fn getBytes(xf: *const xfmt.XdnaFile, name: []const u8) ![]const u8 {
    const tv = xf.findTensor(name) orelse return error.MissingTensor;
    return tv.data;
}

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn gemmPlanarQ8Comptime(
    comptime K: usize,
    pool: *q4.ThreadPool,
    a: std.mem.Allocator,
    w_q8p: []const u8,
    bias: ?[]const f32,
    x: []const f32, // [S, K]
    out: []f32, // [S, M]
    S: usize,
    M: usize,
) !void {
    const nb = K / 32;
    const q_buf = try a.alloc(i8, S * K);
    defer a.free(q_buf);
    const dx_buf = try a.alloc(f32, S * nb);
    defer a.free(dx_buf);
    const b8_buf = try a.alloc(f32, S * nb);
    defer a.free(b8_buf);
    const qxs = try a.alloc(q4.QuantXQ8Ref, S);
    defer a.free(qxs);

    for (0..S) |s| {
        qxs[s] = q4.quantizeXQ8(
            x[s * K ..][0..K],
            q_buf[s * K ..][0..K],
            dx_buf[s * nb ..][0..nb],
            b8_buf[s * nb ..][0..nb],
        );
    }

    const n4 = M / 4;
    const Ctx = struct {
        w: []const u8,
        bias: ?[]const f32,
        qxs: []const q4.QuantXQ8Ref,
        out: []f32,
        S: usize,
        M: usize,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (t0..t1) |bi| {
                const r0 = bi * 4;
                const b0: f32 = if (c.bias) |b| b[r0 + 0] else 0.0;
                const b1: f32 = if (c.bias) |b| b[r0 + 1] else 0.0;
                const b2: f32 = if (c.bias) |b| b[r0 + 2] else 0.0;
                const b3: f32 = if (c.bias) |b| b[r0 + 3] else 0.0;
                var s: usize = 0;
                while (s + 4 <= c.S) : (s += 4) {
                    const q4x: [4]q4.QuantXQ8Ref = .{ c.qxs[s], c.qxs[s + 1], c.qxs[s + 2], c.qxs[s + 3] };
                    const res = q4.dotQ8Planar4xB(4, K, c.w, c.M, r0, q4x);
                    inline for (0..4) |ti| {
                        c.out[(s + ti) * c.M + r0 + 0] = res[0][ti] + b0;
                        c.out[(s + ti) * c.M + r0 + 1] = res[1][ti] + b1;
                        c.out[(s + ti) * c.M + r0 + 2] = res[2][ti] + b2;
                        c.out[(s + ti) * c.M + r0 + 3] = res[3][ti] + b3;
                    }
                }
                while (s < c.S) : (s += 1) {
                    const q1x: [1]q4.QuantXQ8Ref = .{c.qxs[s]};
                    const res = q4.dotQ8Planar4xB(1, K, c.w, c.M, r0, q1x);
                    c.out[s * c.M + r0 + 0] = res[0][0] + b0;
                    c.out[s * c.M + r0 + 1] = res[1][0] + b1;
                    c.out[s * c.M + r0 + 2] = res[2][0] + b2;
                    c.out[s * c.M + r0 + 3] = res[3][0] + b3;
                }
            }
        }
    };
    const ctx = Ctx{ .w = w_q8p, .bias = bias, .qxs = qxs, .out = out, .S = S, .M = M };
    if (n4 >= 8) {
        pool.parallelForStep(n4, 4, Ctx.run, @ptrCast(&ctx));
    } else {
        Ctx.run(0, n4, @ptrCast(&ctx));
    }
}

fn gemmPlanarQ8(
    pool: *q4.ThreadPool,
    vk_opt: ?*vk_gpu.VkQ8GemmRunner,
    a: std.mem.Allocator,
    w_q8p: []const u8,
    bias: ?[]const f32,
    x: []const f32,
    out: []f32,
    S: usize,
    M: usize,
    K: usize,
) !void {
    if (vk_opt) |vk| {
        if (S >= 4 and (M % 16 == 0) and (K % 32 == 0)) {
            try vk.gemmPlanarQ8(pool, w_q8p, bias, x, out, S, M, K);
            return;
        }
    }
    switch (K) {
        1024 => try gemmPlanarQ8Comptime(1024, pool, a, w_q8p, bias, x, out, S, M),
        2048 => try gemmPlanarQ8Comptime(2048, pool, a, w_q8p, bias, x, out, S, M),
        3584 => try gemmPlanarQ8Comptime(3584, pool, a, w_q8p, bias, x, out, S, M),
        6144 => try gemmPlanarQ8Comptime(6144, pool, a, w_q8p, bias, x, out, S, M),
        8192 => try gemmPlanarQ8Comptime(8192, pool, a, w_q8p, bias, x, out, S, M),
        else => return error.UnsupportedK,
    }
}

fn matmulF32(pool: *q4.ThreadPool, x: []const f32, w: []const f32, bias: ?[]const f32, out: []f32, S: usize, M: usize, K: usize) void {
    const Ctx = struct {
        x: []const f32,
        w: []const f32,
        bias: ?[]const f32,
        out: []f32,
        M: usize,
        K: usize,
        fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (s0..s1) |s| {
                const xr = c.x[s * c.K ..][0..c.K];
                const orow = c.out[s * c.M ..][0..c.M];
                for (0..c.M) |m| {
                    const wr = c.w[m * c.K ..][0..c.K];
                    var acc: f32 = if (c.bias) |b| b[m] else 0.0;
                    var k: usize = 0;
                    if (c.K >= 16) {
                        var vacc: V16 = @splat(0.0);
                        while (k + 16 <= c.K) : (k += 16) {
                            vacc = @mulAdd(V16, @as(V16, xr[k..][0..16].*), @as(V16, wr[k..][0..16].*), vacc);
                        }
                        acc += @reduce(.Add, vacc);
                    }
                    while (k < c.K) : (k += 1) acc += xr[k] * wr[k];
                    orow[m] = acc;
                }
            }
        }
    };
    const ctx = Ctx{ .x = x, .w = w, .bias = bias, .out = out, .M = M, .K = K };
    if (S >= 8) {
        pool.parallelForStep(S, 1, Ctx.run, @ptrCast(&ctx));
    } else {
        Ctx.run(0, S, @ptrCast(&ctx));
    }
}

fn rmsNormBatch(pool: *q4.ThreadPool, dst: []f32, src: []const f32, w: []const f32, S: usize, H: usize, eps: f32) void {
    const Ctx = struct {
        dst: []f32,
        src: []const f32,
        w: []const f32,
        H: usize,
        eps: f32,
        fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (s0..s1) |s| {
                q4.rmsNorm(c.dst[s * c.H ..][0..c.H], c.src[s * c.H ..][0..c.H], c.w, c.eps);
            }
        }
    };
    const ctx = Ctx{ .dst = dst, .src = src, .w = w, .H = H, .eps = eps };
    if (S >= 8) {
        pool.parallelForStep(S, 1, Ctx.run, @ptrCast(&ctx));
    } else {
        Ctx.run(0, S, @ptrCast(&ctx));
    }
}

fn applyPartialRope(x: []f32, pos: usize, head_dim: usize, rot_dim: usize, theta: f32) void {
    _ = head_dim;
    const half = rot_dim / 2;
    const p_f: f64 = @floatFromInt(pos);
    const th_f: f64 = @floatCast(theta);
    for (0..half) |d| {
        const exp_v = @as(f64, @floatFromInt(2 * d)) / @as(f64, @floatFromInt(rot_dim));
        const freq = 1.0 / math.pow(f64, th_f, exp_v);
        const ang = p_f * freq;
        const c: f32 = @floatCast(@cos(ang));
        const s: f32 = @floatCast(@sin(ang));
        const x0 = x[d];
        const x1 = x[d + half];
        x[d] = x0 * c - x1 * s;
        x[d + half] = x1 * c + x0 * s;
    }
}

fn reverseRows(buf: []f32, S: usize, row_dim: usize) void {
    var lo: usize = 0;
    var hi: usize = S - 1;
    while (lo < hi) {
        const r_lo = buf[lo * row_dim ..][0..row_dim];
        const r_hi = buf[hi * row_dim ..][0..row_dim];
        for (0..row_dim) |i| {
            const tmp = r_lo[i];
            r_lo[i] = r_hi[i];
            r_hi[i] = tmp;
        }
        lo += 1;
        hi -= 1;
    }
}

fn runTower(
    pool: *q4.ThreadPool,
    vk_opt: ?*vk_gpu.VkQ8GemmRunner,
    a: std.mem.Allocator,
    xf: *const xfmt.XdnaFile,
    prefix: []const u8,
    hidden: []f32, // [S, H], modified in-place
    S: usize,
    H: usize,
    FF: usize,
    bidirectional: bool,
    has_refiner: bool,
    audio_start: usize,
) !void {
    const n_layers: usize = 24;
    const rope_theta: f32 = 10_000_000.0;
    const rot_dim: usize = 64; // 0.25 * 256
    const eps: f32 = 1e-6;

    const xnorm = try a.alloc(f32, S * H);
    defer a.free(xnorm);
    const mixed = try a.alloc(f32, S * H);
    defer a.free(mixed);

    // Scratch buffers sized for max dims
    const qkv_buf = try a.alloc(f32, S * 6144);
    defer a.free(qkv_buf);
    const z_buf = try a.alloc(f32, S * 2048);
    defer a.free(z_buf);
    const a_buf = try a.alloc(f32, S * 16);
    defer a.free(a_buf);
    const b_buf = try a.alloc(f32, S * 16);
    defer a.free(b_buf);
    const gdn_out = try a.alloc(f32, S * 2048);
    defer a.free(gdn_out);
    const q_full = try a.alloc(f32, S * 4096);
    defer a.free(q_full);
    const k_full = try a.alloc(f32, S * 512);
    defer a.free(k_full);
    const v_full = try a.alloc(f32, S * 512);
    defer a.free(v_full);
    const attn_o = try a.alloc(f32, S * 2048);
    defer a.free(attn_o);
    const ref_q = try a.alloc(f32, S * 2048);
    defer a.free(ref_q);
    const mlp_gate = try a.alloc(f32, S * FF);
    defer a.free(mlp_gate);
    const mlp_up = try a.alloc(f32, S * FF);
    defer a.free(mlp_up);

    // GDN per-head state [16, 128, 128] + pre-allocated conv_tmp
    const gdn_state = try a.alloc(f32, 16 * 128 * 128);
    defer a.free(gdn_state);
    const conv_tmp = try a.alloc(f32, S * 6144);
    defer a.free(conv_tmp);

    var nbuf: [64]u8 = undefined;

    for (0..n_layers) |l| {
        const in_ln = try getF32(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.in_ln", .{ prefix, l }));
        rmsNormBatch(pool, xnorm, hidden, in_ln, S, H, eps);

        const is_full = (l % 4 == 3);
        const is_rev = bidirectional and !is_full and (l % 2 == 1);

        if (!is_full) {
            if (is_rev) reverseRows(xnorm, S, H);

            const qkv_w = try getBytes(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.qkv", .{ prefix, l }));
            const z_w = try getBytes(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.z", .{ prefix, l }));
            const out_w = try getBytes(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.out", .{ prefix, l }));
            const a_w = try getF32(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.a", .{ prefix, l }));
            const b_w = try getF32(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.b", .{ prefix, l }));
            const conv_w = try getF32(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.conv", .{ prefix, l }));
            const a_log = try getF32(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.a_log", .{ prefix, l }));
            const dt_bias = try getF32(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.dt", .{ prefix, l }));
            const gnorm = try getF32(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.gnorm", .{ prefix, l }));

            if (vk_opt) |vk| {
                if (S >= 8) {
                    try vk.gemmPair(pool, qkv_w, qkv_buf, 6144, z_w, z_buf, 2048, xnorm, S, H);
                } else {
                    try gemmPlanarQ8(pool, vk_opt, a, qkv_w, null, xnorm, qkv_buf, S, 6144, H);
                    try gemmPlanarQ8(pool, vk_opt, a, z_w, null, xnorm, z_buf, S, 2048, H);
                }
            } else {
                try gemmPlanarQ8(pool, vk_opt, a, qkv_w, null, xnorm, qkv_buf, S, 6144, H);
                try gemmPlanarQ8(pool, vk_opt, a, z_w, null, xnorm, z_buf, S, 2048, H);
            }
            matmulF32(pool, xnorm, a_w, null, a_buf, S, 16, H);
            matmulF32(pool, xnorm, b_w, null, b_buf, S, 16, H);

            // Parallel causal depthwise conv1d (k=4) + SiLU
            const ConvCtx = struct {
                qkv_buf: []const f32,
                conv_w: []const f32,
                conv_tmp: []f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const cc: *const @This() = @ptrCast(@alignCast(raw));
                    for (t0..t1) |t| {
                        for (0..6144) |c| {
                            const w = cc.conv_w[c * 4 ..][0..4];
                            var sum: f32 = 0.0;
                            inline for (0..4) |k| {
                                if (t + k >= 3) {
                                    sum += w[k] * cc.qkv_buf[(t + k - 3) * 6144 + c];
                                }
                            }
                            cc.conv_tmp[t * 6144 + c] = silu(sum);
                        }
                    }
                }
            };
            const conv_ctx = ConvCtx{ .qkv_buf = qkv_buf, .conv_w = conv_w, .conv_tmp = conv_tmp };
            pool.parallelForStep(S, 1, ConvCtx.run, @ptrCast(&conv_ctx));
            @memcpy(qkv_buf, conv_tmp);

            if (has_refiner and l >= 18) {
                for (0..S) |t| @memcpy(ref_q[t * 2048 ..][0..2048], qkv_buf[t * 6144 ..][0..2048]);
                if (is_rev) reverseRows(ref_q, S, 2048);
            }

            // Parallel 16-head V16-vectorized GDN recurrence
            @memset(gdn_state, 0.0);
            const gdn_scale: f32 = 1.0 / @sqrt(128.0);
            const GdnCtx = struct {
                S: usize,
                qkv_buf: []const f32,
                z_buf: []const f32,
                a_buf: []const f32,
                b_buf: []const f32,
                a_log: []const f32,
                dt_bias: []const f32,
                gnorm: []const f32,
                gdn_state: []f32,
                gdn_out: []f32,
                gdn_scale: f32,
                eps: f32,
                fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                    const gc: *const @This() = @ptrCast(@alignCast(raw));
                    for (h0..h1) |h| {
                        const Hmat = gc.gdn_state[h * 128 * 128 ..][0 .. 128 * 128];
                        for (0..gc.S) |t| {
                            const q = gc.qkv_buf[t * 6144 + h * 128 ..][0..128];
                            const k = gc.qkv_buf[t * 6144 + 2048 + h * 128 ..][0..128];
                            const v = gc.qkv_buf[t * 6144 + 4096 + h * 128 ..][0..128];
                            const zh = gc.z_buf[t * 2048 + h * 128 ..][0..128];

                            var qn_v: V16 = @splat(0.0);
                            var kn_v: V16 = @splat(0.0);
                            var d: usize = 0;
                            while (d < 128) : (d += 16) {
                                const qv: V16 = q[d..][0..16].*;
                                const kv: V16 = k[d..][0..16].*;
                                qn_v = @mulAdd(V16, qv, qv, qn_v);
                                kn_v = @mulAdd(V16, kv, kv, kn_v);
                            }
                            const iq_v: V16 = @splat(gc.gdn_scale / @sqrt(@reduce(.Add, qn_v) + gc.eps));
                            const ik_v: V16 = @splat(1.0 / @sqrt(@reduce(.Add, kn_v) + gc.eps));
                            var qn_b: [128]f32 align(64) = undefined;
                            var kn_b: [128]f32 align(64) = undefined;
                            d = 0;
                            while (d < 128) : (d += 16) {
                                qn_b[d..][0..16].* = @as(V16, q[d..][0..16].*) * iq_v;
                                kn_b[d..][0..16].* = @as(V16, k[d..][0..16].*) * ik_v;
                            }

                            const x_dt = gc.a_buf[t * 16 + h] + gc.dt_bias[h];
                            const sp = if (x_dt > 20.0) x_dt else @log(1.0 + @exp(x_dt));
                            const g_v: V16 = @splat(@exp(-@exp(gc.a_log[h]) * sp));
                            const beta = sigmoid(gc.b_buf[t * 16 + h]);

                            var oh: [128]f32 align(64) = undefined;
                            for (0..128) |vi| {
                                const row = Hmat[vi * 128 ..][0..128];
                                var pred_v: V16 = @splat(0.0);
                                d = 0;
                                while (d < 128) : (d += 16) {
                                    const scaled = @as(V16, row[d..][0..16].*) * g_v;
                                    row[d..][0..16].* = scaled;
                                    pred_v = @mulAdd(V16, scaled, @as(V16, kn_b[d..][0..16].*), pred_v);
                                }
                                const delta_v: V16 = @splat((v[vi] - @reduce(.Add, pred_v)) * beta);
                                var o_v: V16 = @splat(0.0);
                                d = 0;
                                while (d < 128) : (d += 16) {
                                    const updated = @mulAdd(V16, delta_v, @as(V16, kn_b[d..][0..16].*), @as(V16, row[d..][0..16].*));
                                    row[d..][0..16].* = updated;
                                    o_v = @mulAdd(V16, updated, @as(V16, qn_b[d..][0..16].*), o_v);
                                }
                                oh[vi] = @reduce(.Add, o_v);
                            }

                            var ss_v: V16 = @splat(0.0);
                            d = 0;
                            while (d < 128) : (d += 16) {
                                const ov: V16 = oh[d..][0..16].*;
                                ss_v = @mulAdd(V16, ov, ov, ss_v);
                            }
                            const inv_rms = 1.0 / @sqrt(@reduce(.Add, ss_v) / 128.0 + gc.eps);
                            const out_t = gc.gdn_out[t * 2048 + h * 128 ..][0..128];
                            for (0..128) |di| {
                                out_t[di] = (oh[di] * inv_rms) * gc.gnorm[di] * silu(zh[di]);
                            }
                        }
                    }
                }
            };
            const gdn_ctx = GdnCtx{
                .S = S,
                .qkv_buf = qkv_buf,
                .z_buf = z_buf,
                .a_buf = a_buf,
                .b_buf = b_buf,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .gnorm = gnorm,
                .gdn_state = gdn_state,
                .gdn_out = gdn_out,
                .gdn_scale = gdn_scale,
                .eps = eps,
            };
            pool.parallelForStep(16, 1, GdnCtx.run, @ptrCast(&gdn_ctx));

            try gemmPlanarQ8(pool, vk_opt, a, out_w, null, gdn_out, mixed, S, H, 2048);
            if (is_rev) reverseRows(mixed, S, H);
        } else {
            const q_w = try getBytes(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.q", .{ prefix, l }));
            const k_w = try getBytes(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.k", .{ prefix, l }));
            const v_w = try getBytes(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.v", .{ prefix, l }));
            const o_w = try getBytes(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.o", .{ prefix, l }));
            const qn = try getF32(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.qn", .{ prefix, l }));
            const kn = try getF32(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.kn", .{ prefix, l }));

            if (vk_opt) |vk| {
                if (S >= 8) {
                    try vk.gemmTriple(pool, q_w, q_full, 4096, k_w, k_full, 512, v_w, v_full, 512, xnorm, S, H);
                } else {
                    try gemmPlanarQ8(pool, vk_opt, a, q_w, null, xnorm, q_full, S, 4096, H);
                    try gemmPlanarQ8(pool, vk_opt, a, k_w, null, xnorm, k_full, S, 512, H);
                    try gemmPlanarQ8(pool, vk_opt, a, v_w, null, xnorm, v_full, S, 512, H);
                }
            } else {
                try gemmPlanarQ8(pool, vk_opt, a, q_w, null, xnorm, q_full, S, 4096, H);
                try gemmPlanarQ8(pool, vk_opt, a, k_w, null, xnorm, k_full, S, 512, H);
                try gemmPlanarQ8(pool, vk_opt, a, v_w, null, xnorm, v_full, S, 512, H);
            }

            // q_norm + RoPE on q_full [S, 8, 512] (first 256 is q, second 256 is gate)
            for (0..S) |t| {
                for (0..8) |h| {
                    const qh = q_full[t * 4096 + h * 512 ..][0..256];
                    q4.rmsNorm(qh, qh, qn, eps);
                    applyPartialRope(qh, t, 256, rot_dim, rope_theta);
                    if (has_refiner and l >= 18) {
                        @memcpy(ref_q[t * 2048 + h * 256 ..][0..256], qh);
                    }
                }
                for (0..2) |kvh| {
                    const kh = k_full[t * 512 + kvh * 256 ..][0..256];
                    q4.rmsNorm(kh, kh, kn, eps);
                    applyPartialRope(kh, t, 256, rot_dim, rope_theta);
                }
            }

            // Parallel V16-vectorized SDPA: 8 Q heads, 2 KV heads (GQA 4:1)
            const AttnCtx = struct {
                S: usize,
                bidirectional: bool,
                q_full: []const f32,
                k_full: []const f32,
                v_full: []const f32,
                attn_o: []f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const ac: *const @This() = @ptrCast(@alignCast(raw));
                    const attn_scale: f32 = 1.0 / 16.0;
                    var scores_buf: [8192]f32 = undefined;
                    for (t0..t1) |t| {
                        const k_end = @min(if (ac.bidirectional) ac.S else t + 1, scores_buf.len);
                        for (0..8) |h| {
                            const kvh = h / 4;
                            const qh = ac.q_full[t * 4096 + h * 512 ..][0..256];
                            const gate = ac.q_full[t * 4096 + h * 512 + 256 ..][0..256];
                            var max_s: f32 = -1e30;
                            for (0..k_end) |k_idx| {
                                const kh = ac.k_full[k_idx * 512 + kvh * 256 ..][0..256];
                                var dv: V16 = @splat(0.0);
                                var d: usize = 0;
                                while (d < 256) : (d += 16) {
                                    dv = @mulAdd(V16, @as(V16, qh[d..][0..16].*), @as(V16, kh[d..][0..16].*), dv);
                                }
                                const s_val = @reduce(.Add, dv) * attn_scale;
                                scores_buf[k_idx] = s_val;
                                if (s_val > max_s) max_s = s_val;
                            }
                            var sum_exp: f32 = 0.0;
                            for (0..k_end) |k_idx| {
                                scores_buf[k_idx] = @exp(scores_buf[k_idx] - max_s);
                                sum_exp += scores_buf[k_idx];
                            }
                            const inv_sum = 1.0 / sum_exp;
                            const oh = ac.attn_o[t * 2048 + h * 256 ..][0..256];
                            @memset(oh, 0.0);
                            for (0..k_end) |k_idx| {
                                const pv: V16 = @splat(scores_buf[k_idx] * inv_sum);
                                const vh = ac.v_full[k_idx * 512 + kvh * 256 ..][0..256];
                                var d: usize = 0;
                                while (d < 256) : (d += 16) {
                                    oh[d..][0..16].* = @mulAdd(V16, pv, @as(V16, vh[d..][0..16].*), @as(V16, oh[d..][0..16].*));
                                }
                            }
                            for (0..256) |d| oh[d] *= sigmoid(gate[d]);
                        }
                    }
                }
            };
            const attn_ctx = AttnCtx{
                .S = S,
                .bidirectional = bidirectional,
                .q_full = q_full,
                .k_full = k_full,
                .v_full = v_full,
                .attn_o = attn_o,
            };
            pool.parallelForStep(S, 1, AttnCtx.run, @ptrCast(&attn_ctx));

            try gemmPlanarQ8(pool, vk_opt, a, o_w, null, attn_o, mixed, S, H, 2048);
        }

        // Refiner attention on audio rows for dt layers 18..23
        if (has_refiner and l >= 18) {
            const rk = try getF32(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.rk", .{ prefix, l }));
            const rv = try getF32(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.rv", .{ prefix, l }));
            const rs = try getF32(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.rs", .{ prefix, l }));
            const r_scale = rs[0];
            const heads: usize = if (is_full) 8 else 16;
            const dim: usize = if (is_full) 256 else 128;
            const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));

            for (audio_start..S) |pos| {
                for (0..heads) |h| {
                    const qh = ref_q[pos * 2048 + h * dim ..][0..dim];
                    var r_scores: [16]f32 = undefined;
                    var max_s: f32 = -1e30;
                    for (0..16) |r| {
                        const kh = rk[r * 2048 + h * dim ..][0..dim];
                        var dot: f32 = 0.0;
                        for (0..dim) |d| dot += qh[d] * kh[d];
                        r_scores[r] = dot * q_scale;
                        if (r_scores[r] > max_s) max_s = r_scores[r];
                    }
                    var sum_e: f32 = 0.0;
                    for (0..16) |r| {
                        r_scores[r] = @exp(r_scores[r] - max_s);
                        sum_e += r_scores[r];
                    }
                    const inv_e = 1.0 / sum_e;
                    const m_dst = mixed[pos * H + h * dim ..][0..dim];
                    for (0..dim) |d| {
                        var upd: f32 = 0.0;
                        for (0..16) |r| {
                            upd += (r_scores[r] * inv_e) * rv[r * 2048 + h * dim + d];
                        }
                        m_dst[d] += r_scale * upd;
                    }
                }
            }
        }

        // Residual 1
        for (0..S * H) |i| hidden[i] += mixed[i];

        // MLP
        const post_ln = try getF32(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.post_ln", .{ prefix, l }));
        rmsNormBatch(pool, xnorm, hidden, post_ln, S, H, eps);

        const gate_w = try getBytes(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.gate", .{ prefix, l }));
        const up_w = try getBytes(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.up", .{ prefix, l }));
        const down_w = try getBytes(xf, try std.fmt.bufPrint(&nbuf, "{s}.l{d}.down", .{ prefix, l }));

        if (vk_opt) |vk| {
            if (S >= 8) {
                try vk.gemmFusedMlp(pool, gate_w, up_w, down_w, xnorm, mixed, S, H, FF);
            } else {
                try gemmPlanarQ8(pool, vk_opt, a, gate_w, null, xnorm, mlp_gate, S, FF, H);
                try gemmPlanarQ8(pool, vk_opt, a, up_w, null, xnorm, mlp_up, S, FF, H);
                for (0..S * FF) |i| mlp_gate[i] = silu(mlp_gate[i]) * mlp_up[i];
                try gemmPlanarQ8(pool, vk_opt, a, down_w, null, mlp_gate, mixed, S, H, FF);
            }
        } else {
            try gemmPlanarQ8(pool, vk_opt, a, gate_w, null, xnorm, mlp_gate, S, FF, H);
            try gemmPlanarQ8(pool, vk_opt, a, up_w, null, xnorm, mlp_up, S, FF, H);
            for (0..S * FF) |i| mlp_gate[i] = silu(mlp_gate[i]) * mlp_up[i];
            try gemmPlanarQ8(pool, vk_opt, a, down_w, null, mlp_gate, mixed, S, H, FF);
        }

        for (0..S * H) |i| hidden[i] += mixed[i];
    }

    const final_norm = try getF32(xf, try std.fmt.bufPrint(&nbuf, "{s}.norm", .{prefix}));
    for (0..S) |s| q4.rmsNorm(hidden[s * H ..][0..H], hidden[s * H ..][0..H], final_norm, eps);
}

/// Threefry2x32-20 + erfinv * sqrt(2) matching `dit_noise.py`
pub fn seededNoise(a: std.mem.Allocator, frames: usize, seed: u64) ![]f32 {
    const n = frames * 128;
    const half = n / 2;
    const key_hi: u32 = @truncate(seed >> 32);
    const key_lo: u32 = @truncate(seed & 0xFFFF_FFFF);
    const keys = [3]u32{ key_hi, key_lo, key_hi ^ key_lo ^ 0x1BD11BDA };
    const rot = [2][4]u5{ .{ 13, 15, 26, 6 }, .{ 17, 29, 16, 24 } };

    const out = try a.alloc(f32, n);
    const one_minus_eps: f32 = @bitCast(@as(u32, 0x3F7FFFFF));

    for (0..half) |i| {
        var left: u32 = @as(u32, @truncate(i)) +% key_hi;
        var right: u32 = @as(u32, @truncate(half + i)) +% key_lo;
        for (0..5) |block| {
            inline for (0..4) |r| {
                const sh = rot[block % 2][r];
                left +%= right;
                right = left ^ math.rotl(u32, right, sh);
            }
            left +%= keys[(block + 1) % 3];
            right +%= keys[(block + 2) % 3] +% @as(u32, @truncate(block + 1));
        }
        inline for (.{ .{ i, left }, .{ half + i, right } }) |pair| {
            var u: f32 = @as(f32, @floatFromInt(pair[1])) * @as(f32, 2.3283064365386963e-10);
            if (u > one_minus_eps) u = one_minus_eps;
            u = u * 2.0 - one_minus_eps;
            out[pair[0]] = @floatCast(erfinvF64(@floatCast(u)) * @sqrt(2.0));
        }
    }
    return out;
}

/// Rational approximation + 2 Newton steps for erfinv(x) to ~1e-15 accuracy.
fn erfinvF64(x: f64) f64 {
    if (x == 0.0) return 0.0;
    const sgn: f64 = if (x < 0.0) -1.0 else 1.0;
    const ax = @abs(x);
    if (ax >= 1.0) return sgn * 8.0;
    const w = -@log((1.0 - ax) * (1.0 + ax));
    var p: f64 = undefined;
    if (w < 5.0) {
        const w2 = w - 2.5;
        p = 2.81022636e-08;
        p = 3.43273939e-07 + p * w2;
        p = -3.5233877e-06 + p * w2;
        p = -4.39150654e-06 + p * w2;
        p = 0.00021858087 + p * w2;
        p = -0.00125372503 + p * w2;
        p = -0.00417768164 + p * w2;
        p = 0.246640727 + p * w2;
        p = 1.50140941 + p * w2;
    } else {
        const w2 = @sqrt(w) - 3.0;
        p = -0.000200214257;
        p = 0.000100950558 + p * w2;
        p = 0.00134934322 + p * w2;
        p = -0.00367342844 + p * w2;
        p = 0.00573950773 + p * w2;
        p = -0.0076224613 + p * w2;
        p = 0.00943887047 + p * w2;
        p = 1.00167406 + p * w2;
        p = 2.83297682 + p * w2;
    }
    var y = sgn * p * ax;
    // 2 Newton-Raphson steps: y -= (erf(y) - x) / (2/sqrt(pi) * exp(-y^2))
    const two_over_sqrt_pi = 1.1283791670955126;
    for (0..2) |_| {
        const err = erfF64(y) - x;
        y -= err / (two_over_sqrt_pi * @exp(-y * y));
    }
    return y;
}

fn erfF64(x: f64) f64 {
    const sgn: f64 = if (x < 0.0) -1.0 else 1.0;
    const ax = @abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * @exp(-ax * ax);
    return sgn * y;
}

pub fn sinusoidEmbedding256(t: f32, out: *[256]f32) void {
    const half = 128;
    const log_max = @log(@as(f64, 10000.0));
    for (0..half) |i| {
        const freq: f32 = @floatCast(@exp(-log_max * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(half))));
        const arg = t * freq;
        out[i] = @cos(arg);
        out[half + i] = @sin(arg);
    }
}

pub fn abWeights(nodes: []const f64, start: f64, end: f64, out_w: []f64) void {
    const mid = (start + end) * 0.5;
    const half = (start - end) * 0.5;
    const inv_s3 = 1.0 / @sqrt(3.0);
    const pts = [2]f64{ mid - half * inv_s3, mid + half * inv_s3 };
    for (0..nodes.len) |idx| {
        var sum: f64 = 0.0;
        for (pts) |pt| {
            var prod: f64 = 1.0;
            for (0..nodes.len) |j| {
                if (j != idx) prod *= (pt - nodes[j]) / (nodes[idx] - nodes[j]);
            }
            sum += prod;
        }
        out_w[idx] = sum * 0.5;
    }
}

pub fn computeMidpointState(state: []const f32, t_cur: f32, t_mid: f32, v1: []const f32, out_mid: []f32) void {
    for (0..state.len) |i| {
        const mx0 = state[i] - t_cur * v1[i];
        const meps = state[i] + (1.0 - t_cur) * v1[i];
        out_mid[i] = (1.0 - t_mid) * mx0 + t_mid * meps;
    }
}

pub fn applyFlowStep(state: []const f32, t_cur: f32, vel: []const f32, x0: []f32, eps: []f32) void {
    for (0..state.len) |i| {
        x0[i] = state[i] - t_cur * vel[i];
        eps[i] = state[i] + (1.0 - t_cur) * vel[i];
    }
}

pub const ConditionMeta = struct {
    caption: []const u8,
    lyrics: []const u8 = "",
    bpm: []const u8 = "N/A",
    timesignature: []const u8 = "N/A",
    keyscale: []const u8 = "N/A",
    vocal_language: []const u8 = "zxx",
    duration_seconds: f64 = 0.0,
};

pub const ProgressCb = *const fn (ctx: ?*anyopaque, step: usize, total: usize) void;

pub const AceDitEngine = struct {
    a: std.mem.Allocator,
    xf: xfmt.XdnaFile,
    tok: tok_mod.Tokenizer,
    pool: q4.ThreadPool,
    vk_ctx: ?vk_gpu.VkContext = null,
    vk_runner: ?vk_gpu.VkQ8GemmRunner = null,
    backend_name: []const u8 = "Zen 5 AVX-512",

    pub fn init(a: std.mem.Allocator, dit_xdna_path: []const u8) !*AceDitEngine {
        const self = try a.create(AceDitEngine);
        errdefer a.destroy(self);

        const path_z = try a.allocSentinel(u8, dit_xdna_path.len, 0);
        defer a.free(path_z);
        @memcpy(path_z, dit_xdna_path);

        var xf = try xfmt.XdnaFile.openMmap(a, path_z);
        errdefer xf.close();

        var tok = try tok_mod.Tokenizer.loadFromBlobs(a, EOS_TOKEN_ID, EOS_TOKEN_ID, try getBytes(&xf, "tok.vocab"), try getBytes(&xf, "tok.merges"));
        errdefer tok.deinit();

        self.* = .{
            .a = a,
            .xf = xf,
            .tok = tok,
            .pool = .{},
        };
        self.pool.init(16);

        if (!vk_gpu.envNoVk()) {
            if (vk_gpu.VkContext.init(a)) |vk| {
                if (vk.supports_wmma) {
                    self.vk_ctx = vk;
                    self.vk_runner = vk_gpu.VkQ8GemmRunner.init(a, &self.vk_ctx.?);
                    self.backend_name = "Radeon Vulkan WMMA";
                } else {
                    var vk_mut = vk;
                    vk_mut.deinit();
                }
            } else |_| {}
        }
        return self;
    }

    pub fn deinit(self: *AceDitEngine) void {
        if (self.vk_runner) |*r| r.deinit();
        if (self.vk_ctx) |*c| c.deinit();
        self.pool.deinit();
        self.tok.deinit();
        self.xf.close();
        self.a.destroy(self);
    }

    pub fn generateLatentWithProgress(
        self: *AceDitEngine,
        music_tokens: []const u32,
        cond: ConditionMeta,
        sampler: Sampler,
        steps: usize,
        seed: u64,
        external_noise: ?[]const f32,
        prog_cb: ?ProgressCb,
        prog_ctx: ?*anyopaque,
    ) ![]f32 {
        const a = self.a;
        const vk_opt: ?*vk_gpu.VkQ8GemmRunner = if (self.vk_runner) |*r| r else null;

    const frames = music_tokens.len;
    const raw_dur = if (cond.duration_seconds > 0.0) cond.duration_seconds else @as(f64, @floatFromInt(frames)) / 25.0;
    const dur_ceil: u32 = @intFromFloat(@ceil(raw_dur));

    // Format condition strings matching conditions.py
    const prompt_str = try std.fmt.allocPrint(a,
        \\# Instruction
        \\Generate audio semantic tokens based on the given conditions:
        \\
        \\# Caption
        \\{s}
        \\
        \\# Metas
        \\- bpm: {s}
        \\- timesignature: {s}
        \\- keyscale: {s}
        \\- duration: {d} seconds
        \\
    , .{ cond.caption, cond.bpm, cond.timesignature, cond.keyscale, dur_ceil });
    defer a.free(prompt_str);

    const lang = if (cond.lyrics.len == 0 or std.mem.eql(u8, cond.lyrics, "[Instrumental]")) "zxx" else cond.vocal_language;
    const lyric_text = if (std.mem.eql(u8, cond.lyrics, "[Instrumental]")) "" else cond.lyrics;
    const lyric_str = try std.fmt.allocPrint(a,
        \\# Languages
        \\{s}
        \\
        \\# Lyric
        \\{s}
    , .{ lang, lyric_text });
    defer a.free(lyric_str);

    var p_list: std.ArrayList(u32) = .empty;
    defer p_list.deinit(a);
    try self.tok.encodeText(prompt_str, &p_list);
    try p_list.append(a, EOS_TOKEN_ID);
    const p_ids = p_list.items;

    var l_list: std.ArrayList(u32) = .empty;
    defer l_list.deinit(a);
    try self.tok.encodeText(lyric_str, &l_list);
    try l_list.append(a, EOS_TOKEN_ID);
    const l_ids = l_list.items;

    // Encode prompt & lyrics
    const pe_emb: [*]align(1) const u16 = @ptrCast((try getBytes(&self.xf, "pe.emb")).ptr);
    const pe_h = try a.alloc(f32, p_ids.len * 1024);
    defer a.free(pe_h);
    for (p_ids, 0..) |id, i| {
        for (0..1024) |d| pe_h[i * 1024 + d] = iron.bf16ToF32(pe_emb[@as(usize, id) * 1024 + d]);
    }
    try runTower(&self.pool, vk_opt, a, &self.xf, "pe", pe_h, p_ids.len, 1024, 3584, false, false, 0);

    const le_emb: [*]align(1) const u16 = @ptrCast((try getBytes(&self.xf, "le.emb")).ptr);
    const le_h = try a.alloc(f32, l_ids.len * 1024);
    defer a.free(le_h);
    for (l_ids, 0..) |id, i| {
        for (0..1024) |d| le_h[i * 1024 + d] = iron.bf16ToF32(le_emb[@as(usize, id) * 1024 + d]);
    }
    try runTower(&self.pool, vk_opt, a, &self.xf, "le", le_h, l_ids.len, 1024, 3584, false, false, 0);

    // Prefix = [pproj(pe_h), lproj(le_h), vref_null]
    const prefix_len = p_ids.len + l_ids.len + 1;
    const prefix_h = try a.alloc(f32, prefix_len * 2048);
    defer a.free(prefix_h);
    try gemmPlanarQ8(&self.pool, vk_opt, a, try getBytes(&self.xf, "dt.pproj_w"), try getF32(&self.xf, "dt.pproj_b"), pe_h, prefix_h[0 .. p_ids.len * 2048], p_ids.len, 2048, 1024);
    try gemmPlanarQ8(&self.pool, vk_opt, a, try getBytes(&self.xf, "dt.lproj_w"), try getF32(&self.xf, "dt.lproj_b"), le_h, prefix_h[p_ids.len * 2048 .. (p_ids.len + l_ids.len) * 2048], l_ids.len, 2048, 1024);
    @memcpy(prefix_h[(p_ids.len + l_ids.len) * 2048 ..][0..2048], try getF32(&self.xf, "dt.vref_null"));

    // Static tail [frames, 6144] = [src_proj(silence), mask_emb[1], time_emb[marks]]
    const silence = try getF32(&self.xf, "dt.silence");
    const src_w = try getF32(&self.xf, "dt.src_w");
    const src_b = try getF32(&self.xf, "dt.src_b");
    const mask_emb = try getF32(&self.xf, "dt.mask_emb");
    const time_emb = try getF32(&self.xf, "dt.time_emb");
    const src_proj = try a.alloc(f32, frames * 2048);
    defer a.free(src_proj);
    matmulF32(&self.pool, silence[0 .. frames * 128], src_w, src_b, src_proj, frames, 2048, 128);

    const static_tail = try a.alloc(f32, frames * 6144);
    defer a.free(static_tail);
    for (0..frames) |f| {
        const mark: usize = if (f % 5 == 0) @min(f / 5 + 1, 4095) else 0;
        const dst = static_tail[f * 6144 ..][0..6144];
        @memcpy(dst[0..2048], src_proj[f * 2048 ..][0..2048]);
        @memcpy(dst[2048..4096], mask_emb[2048..4096]);
        @memcpy(dst[4096..6144], time_emb[mark * 2048 ..][0..2048]);
    }

    // music_h [frames, 2048]
    const mus_emb: [*]align(1) const u16 = @ptrCast((try getBytes(&self.xf, "dt.mus_emb")).ptr);
    const mus_proj = try getF32(&self.xf, "dt.mus_proj");
    const mus_raw = try a.alloc(f32, frames * 512);
    defer a.free(mus_raw);
    for (music_tokens, 0..) |mt, f| {
        for (0..512) |d| mus_raw[f * 512 + d] = iron.bf16ToF32(mus_emb[@as(usize, mt) * 512 + d]);
    }
    const music_h = try a.alloc(f32, frames * 2048);
    defer a.free(music_h);
    matmulF32(&self.pool, mus_raw, mus_proj, null, music_h, frames, 2048, 512);

    // Noise
    const noise = if (external_noise) |en|
        try a.dupe(f32, en[0 .. frames * 128])
    else
        try seededNoise(a, frames, seed);
    defer a.free(noise);

    const x0 = try a.alloc(f32, frames * 128);
    @memset(x0, 0.0);
    const eps = try a.dupe(f32, noise);
    defer a.free(eps);

    // Scratch for ODE eval
    const total_len = prefix_len + 1 + frames;
    const audio_start = prefix_len + 1;
    const packed_buf = try a.alloc(f32, total_len * 2048);
    defer a.free(packed_buf);
    const tgt_out = try a.alloc(f32, frames * 2048);
    defer a.free(tgt_out);
    const audio_4d = try a.alloc(f32, frames * 8192);
    defer a.free(audio_4d);
    const depatched = try a.alloc(f32, frames * 2048);
    defer a.free(depatched);

    const tgt_w = try getF32(&self.xf, "dt.tgt_w");
    const tgt_b = try getF32(&self.xf, "dt.tgt_b");
    const pin_w = try getBytes(&self.xf, "dt.pin_w");
    const pin_b = try getF32(&self.xf, "dt.pin_b");
    const pout_w = try getBytes(&self.xf, "dt.pout_w");
    const pout_b = try getF32(&self.xf, "dt.pout_b");
    const fh_w = try getF32(&self.xf, "dt.fh_w");
    const fh_b = try getF32(&self.xf, "dt.fh_b");
    const t0_w = try getF32(&self.xf, "dt.t0_w");
    const t0_b = try getF32(&self.xf, "dt.t0_b");
    const t2_w = try getBytes(&self.xf, "dt.t2_w");
    const t2_b = try getF32(&self.xf, "dt.t2_b");

    const EvalCtx = struct {
        fn eval(
            p: *q4.ThreadPool,
            vk: ?*vk_gpu.VkQ8GemmRunner,
            alloc: std.mem.Allocator,
            xfile: *const xfmt.XdnaFile,
            val: []const f32,
            raw_t: f32,
            vel_out: []f32,
            fr: usize,
            plen: usize,
            astart: usize,
            tlen: usize,
            ph: []const f32,
            stail: []const f32,
            mh: []const f32,
            pk: []f32,
            to: []f32,
            a4: []f32,
            dp: []f32,
            tw: []const f32,
            tb: []const f32,
            piw: []const u8,
            pib: []const f32,
            pow: []const u8,
            pob: []const f32,
            fw: []const f32,
            fb: []const f32,
            t0w: []const f32,
            t0b: []const f32,
            t2w: []const u8,
            t2b: []const f32,
        ) !void {
            matmulF32(p, val, tw, tb, to, fr, 2048, 128);
            for (0..fr) |f| {
                const dst = a4[f * 8192 ..][0..8192];
                @memcpy(dst[0..2048], to[f * 2048 ..][0..2048]);
                @memcpy(dst[2048..8192], stail[f * 6144 ..][0..6144]);
            }
            @memcpy(pk[0 .. plen * 2048], ph);

            var sin_t: [256]f32 = undefined;
            sinusoidEmbedding256(raw_t, &sin_t);
            var t_mid: [2048]f32 = undefined;
            matmulF32(p, &sin_t, t0w, t0b, &t_mid, 1, 2048, 256);
            for (&t_mid) |*v| v.* = silu(v.*);
            try gemmPlanarQ8(p, vk, alloc, t2w, t2b, &t_mid, pk[plen * 2048 ..][0..2048], 1, 2048, 2048);

            const ah = pk[astart * 2048 ..][0 .. fr * 2048];
            try gemmPlanarQ8(p, vk, alloc, piw, pib, a4, ah, fr, 2048, 8192);
            for (0..fr * 2048) |i| ah[i] += mh[i];

            try runTower(p, vk, alloc, xfile, "dt", pk, tlen, 2048, 6144, true, true, astart);
            try gemmPlanarQ8(p, vk, alloc, pow, pob, pk[astart * 2048 ..][0 .. fr * 2048], dp, fr, 2048, 2048);
            matmulF32(p, dp, fw, fb, vel_out, fr, 128, 2048);
        }
    };

    const grid_n = if (sampler == .ab3) steps - 1 else steps;
    const times = try a.alloc(f32, grid_n + 1);
    defer a.free(times);
    for (0..grid_n + 1) |i| {
        times[i] = 1.0 - @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(grid_n));
    }

    const state = try a.alloc(f32, frames * 128);
    defer a.free(state);
    const v1 = try a.alloc(f32, frames * 128);
    defer a.free(v1);
    const v2 = try a.alloc(f32, frames * 128);
    defer a.free(v2);

    var hist_t: [3]f64 = undefined;
    var hist_v: [3][]f32 = .{
        try a.alloc(f32, frames * 128),
        try a.alloc(f32, frames * 128),
        try a.alloc(f32, frames * 128),
    };
    defer for (hist_v) |hv| a.free(hv);
    var hist_len: usize = 0;

    for (0..grid_n) |idx| {
        const t_cur = times[idx];
        const t_next = times[idx + 1];
        const h_step = t_cur - t_next;
        for (0..frames * 128) |i| state[i] = (1.0 - t_cur) * x0[i] + t_cur * eps[i];

        try EvalCtx.eval(&self.pool, vk_opt, a, &self.xf, state, t_cur, v1, frames, prefix_len, audio_start, total_len, prefix_h, static_tail, music_h, packed_buf, tgt_out, audio_4d, depatched, tgt_w, tgt_b, pin_w, pin_b, pout_w, pout_b, fh_w, fh_b, t0_w, t0_b, t2_w, t2_b);

        if (sampler == .midpoint or (sampler == .ab3 and idx == 0)) {
            if (sampler == .ab3) {
                @memcpy(hist_v[0], v1);
                hist_t[0] = t_cur;
                hist_len = 1;
            }
            const t_mid_f = t_cur - h_step * 0.5;
            computeMidpointState(state, t_cur, t_mid_f, v1, v2);
            try EvalCtx.eval(&self.pool, vk_opt, a, &self.xf, v2, t_mid_f, v1, frames, prefix_len, audio_start, total_len, prefix_h, static_tail, music_h, packed_buf, tgt_out, audio_4d, depatched, tgt_w, tgt_b, pin_w, pin_b, pout_w, pout_b, fh_w, fh_b, t0_w, t0_b, t2_w, t2_b);
            applyFlowStep(state, t_cur, v1, x0, eps);
        } else if (sampler == .ab3) {
            if (hist_len == 3) {
                const tmp = hist_v[2];
                hist_v[2] = hist_v[1];
                hist_v[1] = hist_v[0];
                hist_v[0] = tmp;
                hist_t[2] = hist_t[1];
                hist_t[1] = hist_t[0];
            } else {
                var k: usize = hist_len;
                while (k > 0) : (k -= 1) {
                    @memcpy(hist_v[k], hist_v[k - 1]);
                    hist_t[k] = hist_t[k - 1];
                }
                hist_len += 1;
            }
            @memcpy(hist_v[0], v1);
            hist_t[0] = t_cur;

            var w_ab: [3]f64 = undefined;
            abWeights(hist_t[0..hist_len], t_cur, t_next, w_ab[0..hist_len]);
            for (0..frames * 128) |i| {
                var inc: f64 = 0.0;
                for (0..hist_len) |j| inc += w_ab[j] * @as(f64, hist_v[j][i]);
                const inc_f: f32 = @floatCast(inc);
                x0[i] = state[i] - t_cur * inc_f;
                eps[i] = state[i] + (1.0 - t_cur) * inc_f;
            }
        } else {
            applyFlowStep(state, t_cur, v1, x0, eps);
        }
        if (prog_cb) |cb| cb(prog_ctx, idx + 1, grid_n);
    }

    if (vk_opt) |vk| {
        std.debug.print("ace_dit: vk_weights imported={d} shadow={d}\n", .{ vk.imported_cnt, vk.shadow_cnt });
    }
    return x0;
    }
};

pub fn generateLatent(
    a: std.mem.Allocator,
    dit_xdna_path: []const u8,
    music_tokens: []const u32,
    cond: ConditionMeta,
    sampler: Sampler,
    steps: usize,
    seed: u64,
    external_noise: ?[]const f32,
) ![]f32 {
    var eng = try AceDitEngine.init(a, dit_xdna_path);
    defer eng.deinit();
    return eng.generateLatentWithProgress(music_tokens, cond, sampler, steps, seed, external_noise, null, null);
}

test "seededNoise deterministic" {
    const a = std.testing.allocator;
    const n1 = try seededNoise(a, 4, 42);
    defer a.free(n1);
    const n2 = try seededNoise(a, 4, 42);
    defer a.free(n2);
    try std.testing.expectEqualSlices(f32, n1, n2);
    try std.testing.expect(math.isFinite(n1[0]));
}

test "abWeights sum to 1" {
    var w: [3]f64 = undefined;
    abWeights(&.{ 0.8, 0.9, 1.0 }, 0.8, 0.7, &w);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), w[0] + w[1] + w[2], 1e-9);
}

test "sinusoidEmbedding256 t=0" {
    var out: [256]f32 = undefined;
    sinusoidEmbedding256(0.0, &out);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), out[128], 1e-6);
}

test "euler vs midpoint step produces distinct outputs" {
    const state = [_]f32{ 0.4, -0.6, 1.2, 0.1 };
    const t_cur: f32 = 0.8;
    const h_step: f32 = 0.2;
    const t_mid: f32 = t_cur - h_step * 0.5;

    // Non-constant linear velocity field v(x, t) = 0.5 * x - 0.3 * t
    var v_euler: [4]f32 = undefined;
    for (0..4) |i| v_euler[i] = 0.5 * state[i] - 0.3 * t_cur;

    var x0_euler: [4]f32 = undefined;
    var eps_euler: [4]f32 = undefined;
    applyFlowStep(&state, t_cur, &v_euler, &x0_euler, &eps_euler);

    var state_mid: [4]f32 = undefined;
    computeMidpointState(&state, t_cur, t_mid, &v_euler, &state_mid);
    var v_mid: [4]f32 = undefined;
    for (0..4) |i| v_mid[i] = 0.5 * state_mid[i] - 0.3 * t_mid;

    var x0_mid: [4]f32 = undefined;
    var eps_mid: [4]f32 = undefined;
    applyFlowStep(&state, t_cur, &v_mid, &x0_mid, &eps_mid);

    var max_diff: f32 = 0.0;
    for (0..4) |i| {
        max_diff = @max(max_diff, @abs(x0_euler[i] - x0_mid[i]));
        max_diff = @max(max_diff, @abs(eps_euler[i] - eps_mid[i]));
    }
    try std.testing.expect(max_diff > 1e-3);
    try std.testing.expect(@intFromEnum(Sampler.euler) != @intFromEnum(Sampler.midpoint));
    try std.testing.expect(@intFromEnum(Sampler.ab3) != @intFromEnum(Sampler.euler));
}
