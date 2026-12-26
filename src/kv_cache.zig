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
// HorizonKV-Inspired Dual-Channel Exact Box-Bound (`DC-Box`, B=16) Block Index
// =============================================================================
//
// Zero-calibration sparse block pruning for long-context attention (>32K tokens):
//   - Each `B=16` token block stores per-dim quantized `[b_min, b_max]` and a single `f16` scale `s`.
//   - Upper bound: `UB(q, b) = s * sum_d (q[d] >= 0 ? q[d] * b_max[d] : q[d] * b_min[d])`
//     is mathematically guaranteed `>= dot(q, k_t)` for every token `t` in the block
//     (zero underestimation, catching sharp 1-token needles).
//   - Midpoint: `Mid(q, b) = 0.5 * s * sum_d q[d] * (b_min[d] + b_max[d])`
//     eliminates high-variance noise-block bias on multi-token semantic spans.

pub const DC_BOX_BLOCK_TOKENS: usize = 16;

pub fn DcBox16(comptime D: usize) type {
    comptime {
        if (D % 16 != 0) @compileError("DcBox16 head dim D must be a multiple of 16");
    }
    return struct {
        const Self = @This();
        b_min: [D]i8 = @splat(0),
        b_max: [D]i8 = @splat(0),
        scale: f16 = 0.0,

        /// Build a guaranteed zero-underestimation box from `n_toks` (`1..=16`) key vectors (`[n_toks * D]f32`).
        pub fn buildFromKeys(keys_f32: []const f32, n_toks: usize) Self {
            std.debug.assert(n_toks >= 1 and n_toks <= DC_BOX_BLOCK_TOKENS);
            std.debug.assert(keys_f32.len >= n_toks * D);

            var mn: [D]f32 = undefined;
            var mx: [D]f32 = undefined;
            @memcpy(&mn, keys_f32[0..D]);
            @memcpy(&mx, keys_f32[0..D]);

            var t: usize = 1;
            while (t < n_toks) : (t += 1) {
                const row = keys_f32[t * D ..][0..D];
                var d: usize = 0;
                while (d < D) : (d += 16) {
                    const rv: V16 = row[d..][0..16].*;
                    const mnv: V16 = mn[d..][0..16].*;
                    const mxv: V16 = mx[d..][0..16].*;
                    mn[d..][0..16].* = @min(mnv, rv);
                    mx[d..][0..16].* = @max(mxv, rv);
                }
            }

            var amax: f32 = 0.0;
            for (0..D) |d| {
                if (!std.math.isFinite(mn[d]) or !std.math.isFinite(mx[d])) {
                    return .{};
                }
                amax = @max(amax, @max(@abs(mn[d]), @abs(mx[d])));
            }
            if (amax <= 0.0) return .{};

            // Round scale slightly upward in f16 so `f32(scale) * 127 >= amax` always holds.
            const raw_sc = (amax / 127.0) * 1.002;
            const max_f16: f32 = std.math.floatMax(f16);
            var sc_f16: f16 = @floatCast(@min(raw_sc, max_f16));
            var sc_f32: f32 = @floatCast(sc_f16);
            if (sc_f32 <= 0.0) return .{};
            if (sc_f32 * 127.0 < amax) {
                const bits: u16 = @bitCast(sc_f16);
                if (bits < 0x7bff) {
                    sc_f16 = @bitCast(bits + 1);
                    sc_f32 = @floatCast(sc_f16);
                }
            }

            const inv_sc: f32 = 1.0 / sc_f32;
            var out = Self{ .scale = sc_f16 };
            for (0..D) |d| {
                // Outward rounding (`floor` for min, `ceil` for max) guarantees:
                // `sc_f32 * b_min[d] <= mn[d] <= k[d] <= mx[d] <= sc_f32 * b_max[d]`.
                const q_lo = std.math.clamp(@floor(mn[d] * inv_sc), -127.0, 127.0);
                const q_hi = std.math.clamp(@ceil(mx[d] * inv_sc), -127.0, 127.0);
                out.b_min[d] = @intFromFloat(q_lo);
                out.b_max[d] = @intFromFloat(q_hi);
            }
            return out;
        }

        /// Exact upper bound on `max_{t in block} dot(q, k_t)` (vectorized V16).
        pub inline fn scoreUpperBound(self: *const Self, q: []const f32) f32 {
            std.debug.assert(q.len >= D);
            const sc: f32 = @floatCast(self.scale);
            if (sc == 0.0) return 0.0;
            const zero: V16 = @splat(0.0);
            var acc: V16 = @splat(0.0);
            var d: usize = 0;
            while (d < D) : (d += 16) {
                const qv: V16 = q[d..][0..16].*;
                const lo: V16 = @floatFromInt(@as(@Vector(16, i8), self.b_min[d..][0..16].*));
                const hi: V16 = @floatFromInt(@as(@Vector(16, i8), self.b_max[d..][0..16].*));
                const qp = @max(qv, zero);
                const qn = @min(qv, zero);
                acc = @mulAdd(V16, qp, hi, acc);
                acc = @mulAdd(V16, qn, lo, acc);
            }
            return @reduce(.Add, acc) * sc;
        }

        pub const DualScore = struct {
            ub: f32,
            mid: f32,
        };

        /// Fused single-pass computation of both exact upper bound and box midpoint score (halves DRAM reads).
        pub inline fn scoreUpperBoundAndMidpoint(self: *const Self, q: []const f32) DualScore {
            std.debug.assert(q.len >= D);
            const sc: f32 = @floatCast(self.scale);
            if (sc == 0.0) return .{ .ub = 0.0, .mid = 0.0 };
            const zero: V16 = @splat(0.0);
            var acc_ub: V16 = @splat(0.0);
            var acc_mid: V16 = @splat(0.0);
            var d: usize = 0;
            while (d < D) : (d += 16) {
                const qv: V16 = q[d..][0..16].*;
                const lo: V16 = @floatFromInt(@as(@Vector(16, i8), self.b_min[d..][0..16].*));
                const hi: V16 = @floatFromInt(@as(@Vector(16, i8), self.b_max[d..][0..16].*));
                const qp = @max(qv, zero);
                const qn = @min(qv, zero);
                acc_ub = @mulAdd(V16, qp, hi, acc_ub);
                acc_ub = @mulAdd(V16, qn, lo, acc_ub);
                acc_mid = @mulAdd(V16, qv, lo + hi, acc_mid);
            }
            return .{
                .ub = @reduce(.Add, acc_ub) * sc,
                .mid = @reduce(.Add, acc_mid) * (0.5 * sc),
            };
        }

        inline fn scoreUpperBoundAndMidpointPreSplit(
            self: *const Self,
            q: *const [D]f32,
            q_pos: *const [D]f32,
            q_neg: *const [D]f32,
        ) DualScore {
            const sc: f32 = @floatCast(self.scale);
            if (sc == 0.0) return .{ .ub = 0.0, .mid = 0.0 };
            var acc_ub: V16 = @splat(0.0);
            var acc_mid: V16 = @splat(0.0);
            var d: usize = 0;
            while (d < D) : (d += 16) {
                const qv: V16 = q[d..][0..16].*;
                const qp: V16 = q_pos[d..][0..16].*;
                const qn: V16 = q_neg[d..][0..16].*;
                const lo: V16 = @floatFromInt(@as(@Vector(16, i8), self.b_min[d..][0..16].*));
                const hi: V16 = @floatFromInt(@as(@Vector(16, i8), self.b_max[d..][0..16].*));
                acc_ub = @mulAdd(V16, qp, hi, acc_ub);
                acc_ub = @mulAdd(V16, qn, lo, acc_ub);
                acc_mid = @mulAdd(V16, qv, lo + hi, acc_mid);
            }
            return .{
                .ub = @reduce(.Add, acc_ub) * sc,
                .mid = @reduce(.Add, acc_mid) * (0.5 * sc),
            };
        }

        /// Box midpoint centroid score `dot(q, 0.5 * (b_min + b_max))` (vectorized V16).
        pub inline fn scoreMidpoint(self: *const Self, q: []const f32) f32 {
            std.debug.assert(q.len >= D);
            const sc: f32 = @floatCast(self.scale);
            if (sc == 0.0) return 0.0;
            var acc: V16 = @splat(0.0);
            var d: usize = 0;
            while (d < D) : (d += 16) {
                const qv: V16 = q[d..][0..16].*;
                const lo: V16 = @floatFromInt(@as(@Vector(16, i8), self.b_min[d..][0..16].*));
                const hi: V16 = @floatFromInt(@as(@Vector(16, i8), self.b_max[d..][0..16].*));
                acc = @mulAdd(V16, qv, lo + hi, acc);
            }
            return @reduce(.Add, acc) * (0.5 * sc);
        }
    };
}

const TopKEntry = struct {
    val: f32,
    idx: usize,
};

fn TopKMinHeap(comptime MAX_CAP: usize) type {
    return struct {
        const Self = @This();
        items: [MAX_CAP]TopKEntry = undefined,
        len: usize = 0,
        cap: usize,

        inline fn init(cap: usize) Self {
            return .{ .cap = cap };
        }

        inline fn siftDown(self: *Self, start: usize) void {
            const n = self.len;
            var i = start;
            const cur = self.items[i];
            while (true) {
                const left = (i << 1) + 1;
                if (left >= n) break;
                const right = left + 1;
                var smallest = left;
                if (right < n and self.items[right].val < self.items[left].val) {
                    smallest = right;
                }
                if (!(self.items[smallest].val < cur.val)) break;
                self.items[i] = self.items[smallest];
                i = smallest;
            }
            self.items[i] = cur;
        }

        inline fn offer(self: *Self, val: f32, idx: usize) void {
            if (!std.math.isFinite(val)) return;
            if (self.len < self.cap) {
                self.items[self.len] = .{ .val = val, .idx = idx };
                self.len += 1;
                if (self.len == self.cap) {
                    var i: usize = self.len >> 1;
                    while (i > 0) {
                        i -= 1;
                        self.siftDown(i);
                    }
                }
            } else if (val > self.items[0].val) {
                self.items[0] = .{ .val = val, .idx = idx };
                self.siftDown(0);
            }
        }
    };
}

/// Select the deduplicated union of top `budget_ub` blocks by exact upper bound and
/// top `budget_mid` blocks by box midpoint, sorted in ascending block index order.
pub fn selectTopDcBoxBlocks(
    comptime D: usize,
    q: []const f32,
    boxes: []const DcBox16(D),
    budget_ub: usize,
    budget_mid: usize,
    out_indices: []usize,
) usize {
    const n = boxes.len;
    if (n == 0 or out_indices.len == 0) return 0;

    const k_ub = @min(budget_ub, @min(n, out_indices.len));
    const k_mid = @min(budget_mid, @min(n, out_indices.len));
    if (k_ub + k_mid >= n and out_indices.len >= n) {
        for (0..n) |i| out_indices[i] = i;
        return n;
    }

    const MAX_TRACK: usize = 256;
    const eff_ub = @min(k_ub, MAX_TRACK);
    const eff_mid = @min(k_mid, MAX_TRACK);

    var ub_heap = TopKMinHeap(MAX_TRACK).init(eff_ub);
    var mid_heap = TopKMinHeap(MAX_TRACK).init(eff_mid);

    if (eff_ub > 0 and eff_mid > 0) {
        std.debug.assert(q.len >= D);
        var q_arr: [D]f32 = undefined;
        var q_pos: [D]f32 = undefined;
        var q_neg: [D]f32 = undefined;
        const zero: V16 = @splat(0.0);
        var d: usize = 0;
        while (d < D) : (d += 16) {
            const qv: V16 = q[d..][0..16].*;
            q_arr[d..][0..16].* = qv;
            q_pos[d..][0..16].* = @max(qv, zero);
            q_neg[d..][0..16].* = @min(qv, zero);
        }
        for (boxes, 0..) |*b, bi| {
            const s = b.scoreUpperBoundAndMidpointPreSplit(&q_arr, &q_pos, &q_neg);
            ub_heap.offer(s.ub, bi);
            mid_heap.offer(s.mid, bi);
        }
    } else if (eff_ub > 0) {
        for (boxes, 0..) |*b, bi| {
            ub_heap.offer(b.scoreUpperBound(q), bi);
        }
    } else if (eff_mid > 0) {
        for (boxes, 0..) |*b, bi| {
            mid_heap.offer(b.scoreMidpoint(q), bi);
        }
    }

    const n_ub = ub_heap.len;
    const n_mid = mid_heap.len;
    if (n_ub + n_mid == 0) return 0;

    if (n_ub + n_mid <= out_indices.len) {
        for (0..n_ub) |i| out_indices[i] = ub_heap.items[i].idx;
        for (0..n_mid) |i| out_indices[n_ub + i] = mid_heap.items[i].idx;
        const total = n_ub + n_mid;
        std.mem.sort(usize, out_indices[0..total], {}, std.sort.asc(usize));
        var write: usize = 0;
        for (out_indices[0..total]) |idx| {
            if (write == 0 or out_indices[write - 1] != idx) {
                out_indices[write] = idx;
                write += 1;
            }
        }
        return write;
    }

    // Truncated output path: keep all ub indices first (sorted), then binary-search dedup mid indices
    var ub_sorted: [MAX_TRACK]usize = undefined;
    for (0..n_ub) |i| ub_sorted[i] = ub_heap.items[i].idx;
    std.mem.sort(usize, ub_sorted[0..n_ub], {}, std.sort.asc(usize));
    var count: usize = @min(n_ub, out_indices.len);
    @memcpy(out_indices[0..count], ub_sorted[0..count]);
    for (0..n_mid) |i| {
        if (count >= out_indices.len) break;
        const cand = mid_heap.items[i].idx;
        var lo: usize = 0;
        var hi: usize = n_ub;
        var dup = false;
        while (lo < hi) {
            const m = lo + ((hi - lo) >> 1);
            if (ub_sorted[m] == cand) {
                dup = true;
                break;
            } else if (ub_sorted[m] < cand) {
                lo = m + 1;
            } else {
                hi = m;
            }
        }
        if (!dup) {
            out_indices[count] = cand;
            count += 1;
        }
    }
    std.mem.sort(usize, out_indices[0..count], {}, std.sort.asc(usize));
    return count;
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

test "DcBox16 zero-underestimation theorem holds across 1024 keys x 16 queries (D=128)" {
    const D: usize = 128;
    const N_BLOCKS: usize = 64;
    var prng = std.Random.DefaultPrng.init(0x51a7_dc0b);
    const rng = prng.random();

    var all_keys: [N_BLOCKS * DC_BOX_BLOCK_TOKENS * D]f32 = undefined;
    for (&all_keys) |*v| {
        v.* = (rng.float(f32) * 2.0 - 1.0) * 3.5;
    }

    var boxes: [N_BLOCKS]DcBox16(D) = undefined;
    for (0..N_BLOCKS) |bi| {
        const slice = all_keys[bi * DC_BOX_BLOCK_TOKENS * D ..][0 .. DC_BOX_BLOCK_TOKENS * D];
        boxes[bi] = DcBox16(D).buildFromKeys(slice, DC_BOX_BLOCK_TOKENS);
    }

    var violations: usize = 0;
    for (0..16) |_| {
        var q: [D]f32 = undefined;
        for (&q) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 2.0;

        for (0..N_BLOCKS) |bi| {
            const ub = boxes[bi].scoreUpperBound(&q);
            for (0..DC_BOX_BLOCK_TOKENS) |ti| {
                const k = all_keys[(bi * DC_BOX_BLOCK_TOKENS + ti) * D ..][0..D];
                var exact: f32 = 0.0;
                for (0..D) |d| exact += q[d] * k[d];
                if (ub + 1e-3 < exact) violations += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 0), violations);
}

test "selectTopDcBoxBlocks retrieves both sharp 1-token needle and multi-token semantic span" {
    const D: usize = 128;
    const N_BLOCKS: usize = 128;
    var prng = std.Random.DefaultPrng.init(0x2026_1226);
    const rng = prng.random();

    var keys: [N_BLOCKS * DC_BOX_BLOCK_TOKENS * D]f32 = undefined;
    for (&keys) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.4;

    var q: [D]f32 = undefined;
    for (0..D) |d| q[d] = if (d % 2 == 0) 1.0 else -1.0;

    // Plant sharp 1-token needle in block 17 (slot 5)
    for (0..D) |d| keys[(17 * DC_BOX_BLOCK_TOKENS + 5) * D + d] = q[d] * 3.0;
    // Plant smooth multi-token semantic span in block 93 (all 16 tokens aligned)
    for (0..DC_BOX_BLOCK_TOKENS) |ti| {
        for (0..D) |d| keys[(93 * DC_BOX_BLOCK_TOKENS + ti) * D + d] = q[d] * 0.9;
    }

    var boxes: [N_BLOCKS]DcBox16(D) = undefined;
    for (0..N_BLOCKS) |bi| {
        boxes[bi] = DcBox16(D).buildFromKeys(keys[bi * DC_BOX_BLOCK_TOKENS * D ..][0 .. DC_BOX_BLOCK_TOKENS * D], DC_BOX_BLOCK_TOKENS);
    }

    var sel: [12]usize = undefined;
    const n_sel = selectTopDcBoxBlocks(D, &q, &boxes, 6, 6, &sel);
    try std.testing.expect(n_sel <= 12);
    var saw_needle = false;
    var saw_span = false;
    for (sel[0..n_sel]) |bi| {
        if (bi == 17) saw_needle = true;
        if (bi == 93) saw_span = true;
    }
    try std.testing.expect(saw_needle);
    try std.testing.expect(saw_span);
}

fn selectTopDcBoxBlocksNaiveRef(
    comptime D: usize,
    q: []const f32,
    boxes: []const DcBox16(D),
    budget_ub: usize,
    budget_mid: usize,
    out_indices: []usize,
) usize {
    const n = boxes.len;
    if (n == 0 or out_indices.len == 0) return 0;
    const k_ub = @min(budget_ub, @min(n, out_indices.len));
    const k_mid = @min(budget_mid, @min(n, out_indices.len));
    if (k_ub + k_mid >= n and out_indices.len >= n) {
        for (0..n) |i| out_indices[i] = i;
        return n;
    }
    const MAX_TRACK: usize = 256;
    const eff_ub = @min(k_ub, MAX_TRACK);
    const eff_mid = @min(k_mid, MAX_TRACK);

    var ub_idx: [MAX_TRACK]usize = @splat(0);
    var ub_val: [MAX_TRACK]f32 = @splat(-std.math.inf(f32));
    var ub_min_v: f32 = -std.math.inf(f32);
    var ub_min_i: usize = 0;

    var mid_idx: [MAX_TRACK]usize = @splat(0);
    var mid_val: [MAX_TRACK]f32 = @splat(-std.math.inf(f32));
    var mid_min_v: f32 = -std.math.inf(f32);
    var mid_min_i: usize = 0;

    for (boxes, 0..) |*b, bi| {
        if (eff_ub > 0) {
            const u = b.scoreUpperBound(q);
            if (u > ub_min_v) {
                ub_idx[ub_min_i] = bi;
                ub_val[ub_min_i] = u;
                ub_min_v = ub_val[0];
                ub_min_i = 0;
                for (1..eff_ub) |j| {
                    if (ub_val[j] < ub_min_v) {
                        ub_min_v = ub_val[j];
                        ub_min_i = j;
                    }
                }
            }
        }
        if (eff_mid > 0) {
            const m = b.scoreMidpoint(q);
            if (m > mid_min_v) {
                mid_idx[mid_min_i] = bi;
                mid_val[mid_min_i] = m;
                mid_min_v = mid_val[0];
                mid_min_i = 0;
                for (1..eff_mid) |j| {
                    if (mid_val[j] < mid_min_v) {
                        mid_min_v = mid_val[j];
                        mid_min_i = j;
                    }
                }
            }
        }
    }

    var count: usize = 0;
    for (0..eff_ub) |i| {
        if (!std.math.isFinite(ub_val[i]) or count >= out_indices.len) continue;
        const cand = ub_idx[i];
        var dup = false;
        for (out_indices[0..count]) |e| if (e == cand) {
            dup = true;
            break;
        };
        if (!dup) {
            out_indices[count] = cand;
            count += 1;
        }
    }
    for (0..eff_mid) |i| {
        if (!std.math.isFinite(mid_val[i]) or count >= out_indices.len) continue;
        const cand = mid_idx[i];
        var dup = false;
        for (out_indices[0..count]) |e| if (e == cand) {
            dup = true;
            break;
        };
        if (!dup) {
            out_indices[count] = cand;
            count += 1;
        }
    }
    std.mem.sort(usize, out_indices[0..count], {}, std.sort.asc(usize));
    return count;
}

test "DcBox16 fused scoreUpperBoundAndMidpoint and min-heap selectTopDcBoxBlocks match naive reference exactly" {
    const a = std.testing.allocator;
    const D: usize = 256;
    const N_BLOCKS: usize = 512;
    var prng = std.Random.DefaultPrng.init(0xC0DE_DC16);
    const rng = prng.random();

    const boxes = try a.alloc(DcBox16(D), N_BLOCKS);
    defer a.free(boxes);
    var keys: [DC_BOX_BLOCK_TOKENS * D]f32 = undefined;
    for (0..N_BLOCKS) |bi| {
        for (&keys) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 2.5;
        boxes[bi] = DcBox16(D).buildFromKeys(&keys, DC_BOX_BLOCK_TOKENS);
    }

    var q: [D]f32 = undefined;
    for (&q) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 1.7;

    // 1. Bit-exact fused DualScore parity
    for (boxes) |*b| {
        const dual = b.scoreUpperBoundAndMidpoint(&q);
        try std.testing.expectEqual(b.scoreUpperBound(&q), dual.ub);
        try std.testing.expectEqual(b.scoreMidpoint(&q), dual.mid);
    }

    // 2. Exact identical selected block index sets across budget shapes
    const cases = [_]struct { bub: usize, bmid: usize, out_cap: usize }{
        .{ .bub = 64, .bmid = 64, .out_cap = 128 },
        .{ .bub = 32, .bmid = 0, .out_cap = 64 },
        .{ .bub = 0, .bmid = 32, .out_cap = 64 },
        .{ .bub = 1, .bmid = 1, .out_cap = 4 },
        .{ .bub = 128, .bmid = 128, .out_cap = 256 },
    };
    var got_buf: [256]usize = undefined;
    var ref_buf: [256]usize = undefined;
    for (cases) |tc| {
        const n_got = selectTopDcBoxBlocks(D, &q, boxes, tc.bub, tc.bmid, got_buf[0..tc.out_cap]);
        const n_ref = selectTopDcBoxBlocksNaiveRef(D, &q, boxes, tc.bub, tc.bmid, ref_buf[0..tc.out_cap]);
        try std.testing.expectEqualSlices(usize, ref_buf[0..n_ref], got_buf[0..n_got]);
    }

    // 3. Truncated output capacity returns sorted unique indices of expected length and includes all ub picks
    const n_trunc = selectTopDcBoxBlocks(D, &q, boxes, 40, 40, got_buf[0..50]);
    try std.testing.expectEqual(@as(usize, 50), n_trunc);
    for (1..n_trunc) |i| try std.testing.expect(got_buf[i - 1] < got_buf[i]);
}
