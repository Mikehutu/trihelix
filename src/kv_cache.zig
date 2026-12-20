//! Shared `Q8_32` KV-cache quantization and SIMD AVX2/AVX-512 attention kernels.
//!
//! Layout is SoA (Structure of Arrays) so data (`[]i8`, `KV_DIM` bytes/token) and per-32-dim
//! symmetric scales (`[]f16`, `KV_DIM / 32` `f16`s/token) maintain power-of-2 alignment for
//! cache lines and Vulkan `VK_EXT_external_memory_host`.

const std = @import("std");
const hrx = @import("hrx.zig");

const V16 = @Vector(16, f32);

pub const KvQuantMode = enum(u32) {
    f16 = 0,
    q8 = 1,
};

/// Resolve KV cache quantization mode from `TRIHELIX_KV_QUANT` (with silent `ZIG_XDNA_KV_QUANT` fallback),
/// defaulting to `.f16`.
pub fn resolveKvQuantMode() KvQuantMode {
    return resolveKvQuantModeForModel(.f16);
}

/// Resolve KV cache quantization mode from `TRIHELIX_KV_QUANT` (with silent `ZIG_XDNA_KV_QUANT` fallback),
/// returning `default_mode` when unset or unrecognized.
pub fn resolveKvQuantModeForModel(default_mode: KvQuantMode) KvQuantMode {
    var buf: [32]u8 = undefined;
    const raw = hrx.getEnvCompat("ZIG_XDNA_KV_QUANT", &buf) orelse return default_mode;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(trimmed, "q8")) return .q8;
    if (std.ascii.eqlIgnoreCase(trimmed, "f16")) return .f16;
    return default_mode;
}

/// Quantize `src` (`src.len % 32 == 0`) into per-32-element symmetric `Q8_32` SoA buffers:
/// `dst_sc[blk] = max(|x|) / 127.0` (`f16`, `0.0` for zero/underflow blocks) and
/// `dst_q[i] = clamp(round(x[i] / f32(dst_sc[blk])), -127, 127)`.
pub fn quantizeF32ToQ8Block32(dst_q: []i8, dst_sc: []f16, src: []const f32) void {
    std.debug.assert(src.len % 32 == 0);
    const nb = src.len / 32;
    std.debug.assert(dst_q.len >= src.len);
    std.debug.assert(dst_sc.len >= nb);

    const abs_lim: V16 = @splat(127.0);
    const neg_lim: V16 = @splat(-127.0);
    const max_f16: f32 = std.math.floatMax(f16);

    for (0..nb) |blk| {
        const off = blk * 32;
        const v0: V16 = src[off..][0..16].*;
        const v1: V16 = src[off + 16 ..][0..16].*;
        const has_nan = @reduce(.Or, v0 != v0) or @reduce(.Or, v1 != v1);
        if (has_nan) {
            dst_sc[blk] = 0.0;
            dst_q[off..][0..32].* = @splat(0);
            continue;
        }
        const amax = @reduce(.Max, @max(@abs(v0), @abs(v1)));
        const sc_f16: f16 = @floatCast(@min(amax / 127.0, max_f16));
        const sc_f32: f32 = @floatCast(sc_f16);
        dst_sc[blk] = sc_f16;

        if (sc_f32 <= 0.0 or !std.math.isFinite(sc_f32)) {
            dst_sc[blk] = 0.0;
            dst_q[off..][0..32].* = @splat(0);
            continue;
        }

        const vinv: V16 = @splat(1.0 / sc_f32);
        const q0_i: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v0 * vinv))));
        const q1_i: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v1 * vinv))));
        dst_q[off..][0..16].* = @as(@Vector(16, i8), @truncate(q0_i));
        dst_q[off + 16 ..][0..16].* = @as(@Vector(16, i8), @truncate(q1_i));
    }
}

/// Vectorized `F32 x Q8_32` dot product (`a.len % 32 == 0`), multiplying once by `b_sc[blk]` per 32 MACs.
pub inline fn dotF32Q8_32(a: []const f32, b_q: []const i8, b_sc: []const f16) f32 {
    return dotF32Q8_32Batch(1, .{a}, b_q, b_sc)[0];
}

/// Batched `F32 x Q8_32` dot product (`N` queries against ONE `Q8_32` key vector — single DRAM read of `b_q`/`b_sc`).
pub inline fn dotF32Q8_32Batch(comptime N: usize, a: [N][]const f32, b_q: []const i8, b_sc: []const f16) [N]f32 {
    const n_elem = b_q.len;
    std.debug.assert(n_elem % 32 == 0);
    const nb = n_elem / 32;
    std.debug.assert(b_sc.len >= nb);
    inline for (0..N) |r| {
        std.debug.assert(a[r].len >= n_elem);
    }

    var acc: [N]V16 = @splat(@as(V16, @splat(0.0)));
    for (0..nb) |blk| {
        const off = blk * 32;
        const sc: V16 = @splat(@as(f32, @floatCast(b_sc[blk])));
        const q0: V16 = @floatFromInt(@as(@Vector(16, i8), b_q[off..][0..16].*));
        const q1: V16 = @floatFromInt(@as(@Vector(16, i8), b_q[off + 16 ..][0..16].*));
        inline for (0..N) |r| {
            const a0: V16 = a[r][off..][0..16].*;
            const a1: V16 = a[r][off + 16 ..][0..16].*;
            const p = @mulAdd(V16, q0, a0, q1 * a1);
            acc[r] = @mulAdd(V16, p, sc, acc[r]);
        }
    }
    var out: [N]f32 = undefined;
    inline for (0..N) |r| out[r] = @reduce(.Add, acc[r]);
    return out;
}

/// Batched `Q8_32` V-cache accumulation: `out[r] += w[r] * dequant(v_q, v_sc)` with a single read of `v_q`/`v_sc`.
pub inline fn axpyQ8_32Batch(comptime N: usize, w: [N]f32, v_q: []const i8, v_sc: []const f16, out: [N][]f32) void {
    const n_elem = v_q.len;
    std.debug.assert(n_elem % 32 == 0);
    const nb = n_elem / 32;
    std.debug.assert(v_sc.len >= nb);
    inline for (0..N) |r| {
        std.debug.assert(out[r].len >= n_elem);
    }

    for (0..nb) |blk| {
        const off = blk * 32;
        const d: f32 = @floatCast(v_sc[blk]);
        const q0: V16 = @floatFromInt(@as(@Vector(16, i8), v_q[off..][0..16].*));
        const q1: V16 = @floatFromInt(@as(@Vector(16, i8), v_q[off + 16 ..][0..16].*));
        inline for (0..N) |r| {
            const ws: V16 = @splat(w[r] * d);
            out[r][off..][0..16].* = @mulAdd(V16, ws, q0, @as(V16, out[r][off..][0..16].*));
            out[r][off + 16 ..][0..16].* = @mulAdd(V16, ws, q1, @as(V16, out[r][off + 16 ..][0..16].*));
        }
    }
}

/// Dequantize `Q8_32` SoA buffers into packed `f16` (`src_q.len % 32 == 0`).
pub fn dequantQ8_32ToF16(dst: []f16, src_q: []const i8, src_sc: []const f16) void {
    std.debug.assert(src_q.len % 32 == 0);
    const nb = src_q.len / 32;
    std.debug.assert(dst.len >= src_q.len);
    std.debug.assert(src_sc.len >= nb);

    for (0..nb) |blk| {
        const off = blk * 32;
        const sc: V16 = @splat(@as(f32, @floatCast(src_sc[blk])));
        const q0: V16 = @floatFromInt(@as(@Vector(16, i8), src_q[off..][0..16].*));
        const q1: V16 = @floatFromInt(@as(@Vector(16, i8), src_q[off + 16 ..][0..16].*));
        dst[off..][0..16].* = @as(@Vector(16, f16), @floatCast(q0 * sc));
        dst[off + 16 ..][0..16].* = @as(@Vector(16, f16), @floatCast(q1 * sc));
    }
}

// =============================================================================
// Unit Tests
// =============================================================================

test "resolveKvQuantModeForModel honors fallback default when env unset" {
    // Unless TRIHELIX_KV_QUANT / ZIG_XDNA_KV_QUANT is explicitly set in the test process,
    // resolveKvQuantModeForModel should preserve the caller's default_mode.
    var buf: [32]u8 = undefined;
    if (hrx.getEnvCompat("ZIG_XDNA_KV_QUANT", &buf) == null) {
        try std.testing.expectEqual(KvQuantMode.f16, resolveKvQuantMode());
        try std.testing.expectEqual(KvQuantMode.f16, resolveKvQuantModeForModel(.f16));
        try std.testing.expectEqual(KvQuantMode.q8, resolveKvQuantModeForModel(.q8));
    }
}

test "Q8_32 quantizeF32ToQ8Block32 rejects all-NaN and mixed-NaN blocks cleanly" {
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);

    // 1. All-NaN block
    {
        var src: [32]f32 = @splat(nan);
        var q: [32]i8 = @splat(42);
        var sc: [1]f16 = .{1.0};
        quantizeF32ToQ8Block32(&q, &sc, &src);
        try std.testing.expectEqual(@as(f16, 0.0), sc[0]);
        for (q) |qi| try std.testing.expectEqual(@as(i8, 0), qi);
    }

    // 2. Mixed-NaN in first half (src[0] = NaN, src[1..32] = 1.0)
    {
        var src: [32]f32 = @splat(1.0);
        src[0] = nan;
        var q: [32]i8 = @splat(42);
        var sc: [1]f16 = .{1.0};
        quantizeF32ToQ8Block32(&q, &sc, &src);
        try std.testing.expectEqual(@as(f16, 0.0), sc[0]);
        for (q) |qi| try std.testing.expectEqual(@as(i8, 0), qi);
    }

    // 3. Mixed-NaN in second half (src[0..31] = 1.0, src[31] = NaN)
    {
        var src: [32]f32 = @splat(1.0);
        src[31] = nan;
        var q: [32]i8 = @splat(42);
        var sc: [1]f16 = .{1.0};
        quantizeF32ToQ8Block32(&q, &sc, &src);
        try std.testing.expectEqual(@as(f16, 0.0), sc[0]);
        for (q) |qi| try std.testing.expectEqual(@as(i8, 0), qi);
    }

    // 4. +/-Inf without NaN still saturates cleanly to +/-127 with max_f16 scale
    {
        var src: [32]f32 = @splat(0.0);
        src[0] = inf;
        src[17] = -inf;
        var q: [32]i8 = undefined;
        var sc: [1]f16 = undefined;
        quantizeF32ToQ8Block32(&q, &sc, &src);
        try std.testing.expectEqual(@as(f16, std.math.floatMax(f16)), sc[0]);
        try std.testing.expectEqual(@as(i8, 127), q[0]);
        try std.testing.expectEqual(@as(i8, -127), q[17]);
    }
}

test "Q8_32 quantize round-trip, zero-block handling, and dequantQ8_32ToF16" {
    const D: usize = 128;
    const NB: usize = D / 32;
    var src: [D]f32 = undefined;
    for (0..D) |i| {
        if (i >= 32 and i < 64) {
            src[i] = 0.0; // exact zero block
        } else if (i >= 64 and i < 96) {
            src[i] = 1e-12 * @sin(@as(f32, @floatFromInt(i))); // subnormal-underflow block
        } else {
            src[i] = 2.5 * @sin(@as(f32, @floatFromInt(i)) * 0.17 + 0.3);
        }
    }

    var q: [D]i8 = undefined;
    var sc: [NB]f16 = undefined;
    quantizeF32ToQ8Block32(&q, &sc, &src);

    // Zero block & underflow block must produce exact 0 scale and 0 quantized elements.
    try std.testing.expectEqual(@as(f16, 0.0), sc[1]);
    try std.testing.expectEqual(@as(f16, 0.0), sc[2]);
    for (32..96) |i| try std.testing.expectEqual(@as(i8, 0), q[i]);

    // Check dequantized round-trip against src.
    var deq_f16: [D]f16 = undefined;
    dequantQ8_32ToF16(&deq_f16, &q, &sc);
    for (0..D) |i| {
        const ref = src[i];
        const got: f32 = @floatCast(deq_f16[i]);
        try std.testing.expect(std.math.isFinite(got));
        if (i < 32 or i >= 96) {
            const sc_f: f32 = @floatCast(sc[i / 32]);
            try std.testing.expectApproxEqAbs(ref, got, sc_f * 0.6 + 5e-3);
        } else {
            try std.testing.expectEqual(@as(f32, 0.0), got);
        }
    }
}

test "dotF32Q8_32, dotF32Q8_32Batch, and axpyQ8_32Batch match scalar F32 reference (< 1.5% rel_err)" {
    const D: usize = 256;
    const NB: usize = D / 32;
    const B: usize = 8;

    var qs: [B][D]f32 = undefined;
    for (0..B) |r| {
        for (0..D) |i| {
            const fi: f32 = @floatFromInt(i + 1);
            qs[r][i] = @sin(fi * (0.07 + 0.013 * @as(f32, @floatFromInt(r)))) * 1.4;
        }
    }

    var k_f32: [D]f32 = undefined;
    var v_f32: [D]f32 = undefined;
    for (0..D) |i| {
        const fi: f32 = @floatFromInt(i + 1);
        k_f32[i] = if (i >= 64 and i < 96) 0.0 else @cos(fi * 0.11 + 0.2) * 2.0;
        v_f32[i] = if (i >= 128 and i < 160) 0.0 else @sin(fi * 0.09 - 0.4) * 1.8;
    }

    var k_q: [D]i8 = undefined;
    var k_sc: [NB]f16 = undefined;
    var v_q: [D]i8 = undefined;
    var v_sc: [NB]f16 = undefined;
    quantizeF32ToQ8Block32(&k_q, &k_sc, &k_f32);
    quantizeF32ToQ8Block32(&v_q, &v_sc, &v_f32);

    var q_ptrs: [B][]const f32 = undefined;
    for (0..B) |r| q_ptrs[r] = &qs[r];

    const got_b = dotF32Q8_32Batch(B, q_ptrs, &k_q, &k_sc);
    for (0..B) |r| {
        const single = dotF32Q8_32(&qs[r], &k_q, &k_sc);
        try std.testing.expectApproxEqAbs(single, got_b[r], 1e-4);

        var ref_dot: f32 = 0.0;
        var norm_ref: f32 = 0.0;
        for (0..D) |i| {
            ref_dot += qs[r][i] * k_f32[i];
            norm_ref += @abs(qs[r][i] * k_f32[i]);
        }
        const rel_err = @abs(got_b[r] - ref_dot) / @max(norm_ref, 1e-6);
        try std.testing.expect(rel_err < 0.015);
    }

    // Verify N=1, 2, 4 batch sizes also match N=8 exactly.
    const got_2 = dotF32Q8_32Batch(2, .{ q_ptrs[0], q_ptrs[1] }, &k_q, &k_sc);
    try std.testing.expectApproxEqAbs(got_b[0], got_2[0], 1e-4);
    try std.testing.expectApproxEqAbs(got_b[1], got_2[1], 1e-4);

    const got_4 = dotF32Q8_32Batch(4, .{ q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3] }, &k_q, &k_sc);
    for (0..4) |r| try std.testing.expectApproxEqAbs(got_b[r], got_4[r], 1e-4);

    // Verify axpyQ8_32Batch against scalar F32 reference.
    var w: [B]f32 = undefined;
    var out_q8: [B][D]f32 = undefined;
    var out_ref: [B][D]f32 = undefined;
    var out_ptrs: [B][]f32 = undefined;
    for (0..B) |r| {
        w[r] = 0.1 + 0.15 * @as(f32, @floatFromInt(r));
        for (0..D) |i| {
            const init_v = 0.25 * @cos(@as(f32, @floatFromInt(r * 17 + i)));
            out_q8[r][i] = init_v;
            out_ref[r][i] = init_v + w[r] * v_f32[i];
        }
        out_ptrs[r] = &out_q8[r];
    }

    axpyQ8_32Batch(B, w, &v_q, &v_sc, out_ptrs);

    for (0..B) |r| {
        var err_l2: f32 = 0.0;
        var ref_l2: f32 = 0.0;
        for (0..D) |i| {
            const diff = out_q8[r][i] - out_ref[r][i];
            err_l2 += diff * diff;
            ref_l2 += out_ref[r][i] * out_ref[r][i];
        }
        const rel_l2 = @sqrt(err_l2) / @max(@sqrt(ref_l2), 1e-6);
        try std.testing.expect(rel_l2 < 0.015);
    }
}
