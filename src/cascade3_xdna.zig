//! AMD XDNA 2 (AIE2P) NPU leg for the Cascade-3 (`nemotron_h`) engine.
//!
//! Two single-PDI kernels (see `kernels/int4_gemv_cascade3.cc`, `kernels/int4_gemm_cascade3_b8.cc`):
//!   - B1: INT4 x BF16 GEMV, for single-token decode.
//!   - B8: INT4 x INT8 GEMM (`aie::mmul<4,16,8>`), for 8 tokens per weight load (prefill / verify).
//! The NPU computes the first `m` rows of a projection. The CPU / iGPU compute the remaining rows.
//!
//! Weight layout on the NPU ("IRON tile"):
//!   chunk `c` holds rows `c*mi .. c*mi+mi-1`, placed at byte `c * A_CHUNK_BYTES` (tail zero-padded).
//!   Inside a chunk: nibbles for all rows (row `i` at `i*K/2`), then BF16 scales (row `i`, group `g` at `i*K/32+g`).
//!   `mi = 8` for K = 2688, `mi = 4` for K = 4096 and K = 3712.

const std = @import("std");
const hrx = @import("hrx.zig");
const q4 = @import("qwen4_ops.zig");
const iron = @import("iron_int4.zig");

pub const A_CHUNK_BYTES: usize = 12096;
pub const B1_SLOT_I32: usize = 2064;
pub const B8_SLOT_I32: usize = 9232;
pub const B1_SLOT_BYTES: usize = B1_SLOT_I32 * 4;
pub const B8_SLOT_BYTES: usize = B8_SLOT_I32 * 4;
pub const B1_C_CHUNK_BYTES: usize = 32 * 2;
pub const B8_C_CHUNK_BYTES: usize = 64 * 2;
pub const MAX_PF_TOK: usize = 256;
pub const MAX_PF_SLOTS: usize = MAX_PF_TOK / 8;
pub const MAX_LAYERS: usize = 52;
pub const LM_CHUNK_ROWS: usize = 16384;
pub const MAX_LM_CHUNKS: usize = 8; // 8 * 16384 = 131072 (full Cascade-3 vocab)

pub const Op = enum(u2) { in_proj, out_proj, sh_up, sh_dn };
pub const N_OPS: usize = 4;
pub const op_names = [N_OPS][]const u8{ "in", "out", "shup", "shdn" };

pub fn opK(op: Op) usize {
    return switch (op) {
        .in_proj => 2688,
        .out_proj => 4096,
        .sh_up => 2688,
        .sh_dn => 3712,
    };
}

pub fn opM(op: Op) usize {
    return switch (op) {
        .in_proj => 10304,
        .out_proj => 2688,
        .sh_up => 3712,
        .sh_dn => 2688,
    };
}

pub fn miForK(K: usize) usize {
    return if (K == 2688) 8 else 4;
}

pub const Role = struct { K: usize, M: usize, name: [*:0]const u8, file: []const u8 };

pub const B1_ROLES = [_]Role{
    .{ .K = 2688, .M = 2048, .name = "k2688_m2048", .file = "txn_c3_b1_k2688_m2048.bin" },
    .{ .K = 2688, .M = 3584, .name = "k2688_m3584", .file = "txn_c3_b1_k2688_m3584.bin" },
    .{ .K = 2688, .M = 5120, .name = "k2688_m5120", .file = "txn_c3_b1_k2688_m5120.bin" },
    .{ .K = 2688, .M = 10240, .name = "k2688_m10240", .file = "txn_c3_b1_k2688_m10240.bin" },
    .{ .K = 2688, .M = 1280, .name = "k2688_m1280", .file = "txn_c3_b1_k2688_m1280.bin" },
    .{ .K = 2688, .M = 16384, .name = "k2688_m16384", .file = "txn_c3_b1_k2688_m16384.bin" },
    .{ .K = 4096, .M = 512, .name = "k4096_m512", .file = "txn_c3_b1_k4096_m512.bin" },
    .{ .K = 4096, .M = 1024, .name = "k4096_m1024", .file = "txn_c3_b1_k4096_m1024.bin" },
    .{ .K = 4096, .M = 1408, .name = "k4096_m1408", .file = "txn_c3_b1_k4096_m1408.bin" },
    .{ .K = 4096, .M = 2688, .name = "k4096_m2688", .file = "txn_c3_b1_k4096_m2688.bin" },
    .{ .K = 3712, .M = 512, .name = "k3712_m512", .file = "txn_c3_b1_k3712_m512.bin" },
    .{ .K = 3712, .M = 1024, .name = "k3712_m1024", .file = "txn_c3_b1_k3712_m1024.bin" },
    .{ .K = 3712, .M = 1408, .name = "k3712_m1408", .file = "txn_c3_b1_k3712_m1408.bin" },
    .{ .K = 3712, .M = 2688, .name = "k3712_m2688", .file = "txn_c3_b1_k3712_m2688.bin" },
};

pub const B8_ROLES = [_]Role{
    .{ .K = 2688, .M = 2048, .name = "k2688_m2048", .file = "txn_c3_b8_k2688_m2048.bin" },
    .{ .K = 2688, .M = 3584, .name = "k2688_m3584", .file = "txn_c3_b8_k2688_m3584.bin" },
    .{ .K = 2688, .M = 5120, .name = "k2688_m5120", .file = "txn_c3_b8_k2688_m5120.bin" },
    .{ .K = 2688, .M = 10240, .name = "k2688_m10240", .file = "txn_c3_b8_k2688_m10240.bin" },
    .{ .K = 2688, .M = 1280, .name = "k2688_m1280", .file = "txn_c3_b8_k2688_m1280.bin" },
    .{ .K = 4096, .M = 512, .name = "k4096_m512", .file = "txn_c3_b8_k4096_m512.bin" },
    .{ .K = 4096, .M = 1024, .name = "k4096_m1024", .file = "txn_c3_b8_k4096_m1024.bin" },
    .{ .K = 4096, .M = 1408, .name = "k4096_m1408", .file = "txn_c3_b8_k4096_m1408.bin" },
    .{ .K = 4096, .M = 2688, .name = "k4096_m2688", .file = "txn_c3_b8_k4096_m2688.bin" },
    .{ .K = 3712, .M = 512, .name = "k3712_m512", .file = "txn_c3_b8_k3712_m512.bin" },
    .{ .K = 3712, .M = 1024, .name = "k3712_m1024", .file = "txn_c3_b8_k3712_m1024.bin" },
    .{ .K = 3712, .M = 1408, .name = "k3712_m1408", .file = "txn_c3_b8_k3712_m1408.bin" },
    .{ .K = 3712, .M = 2688, .name = "k3712_m2688", .file = "txn_c3_b8_k3712_m2688.bin" },
};

/// Largest compiled role row count `<= cap` for this `K` (0 when none fits).
pub fn pickRows(comptime roles: []const Role, K: usize, cap: usize) usize {
    var best: usize = 0;
    for (roles) |r| {
        if (r.K == K and r.M <= cap and r.M > best) best = r.M;
    }
    return best;
}

fn roleIndex(comptime roles: []const Role, K: usize, M: usize) ?usize {
    for (roles, 0..) |r, i| {
        if (r.K == K and r.M == M) return i;
    }
    return null;
}

// ---------------------------------------------------------------------------------------------
// Weight repack: Cascade-3 Split-64 planar Q4_BF16  ->  IRON tiles
// ---------------------------------------------------------------------------------------------

/// Repack rows `[row_start .. row_start + m_rows)` of a Split-64 planar Q4_BF16 matrix (`M_full x K`)
/// into IRON chunks. `dst.len` must be at least `(m_rows / mi) * A_CHUNK_BYTES`.
pub fn repackPlanarQ4RangeToIron(
    pool: *q4.ThreadPool,
    dst: []u8,
    src: []const u8,
    M_full: usize,
    K: usize,
    row_start: usize,
    m_rows: usize,
    mi: usize,
) void {
    std.debug.assert(m_rows % mi == 0);
    std.debug.assert(row_start + m_rows <= M_full);
    std.debug.assert(dst.len >= (m_rows / mi) * A_CHUNK_BYTES);
    const Ctx = struct {
        dst: []u8,
        src: []const u8,
        M_full: usize,
        K: usize,
        row_start: usize,
        mi: usize,
        fn run(c0: usize, c1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            repackChunks(c.dst, c.src, c.M_full, c.K, c.row_start, c.mi, c0, c1);
        }
    };
    const ctx = Ctx{ .dst = dst, .src = src, .M_full = M_full, .K = K, .row_start = row_start, .mi = mi };
    pool.parallelFor(m_rows / mi, Ctx.run, @ptrCast(&ctx));
}

/// Repack rows `[0 .. m_rows)` of a Split-64 planar Q4_BF16 matrix (`M_full x K`) into IRON chunks.
/// `dst.len` must be at least `(m_rows / mi) * A_CHUNK_BYTES`.
pub fn repackPlanarQ4ToIron(
    pool: *q4.ThreadPool,
    dst: []u8,
    src: []const u8,
    M_full: usize,
    K: usize,
    m_rows: usize,
    mi: usize,
) void {
    repackPlanarQ4RangeToIron(pool, dst, src, M_full, K, 0, m_rows, mi);
}

fn repackChunks(dst: []u8, src: []const u8, M_full: usize, K: usize, row_start: usize, mi: usize, c0: usize, c1: usize) void {
    const half_k = K / 2;
    const nb = K / 32;
    const sc_src: [*]align(1) const u16 = @ptrCast(src.ptr + M_full * half_k);
    for (c0..c1) |ch| {
        const chunk = dst[ch * A_CHUNK_BYTES .. (ch + 1) * A_CHUNK_BYTES];
        @memset(chunk, 0);
        const sc_dst: [*]align(1) u16 = @ptrCast(chunk.ptr + mi * half_k);
        for (0..mi) |i| {
            const row = row_start + ch * mi + i;
            const srow = src[row * half_k .. (row + 1) * half_k];
            const drow = chunk[i * half_k .. (i + 1) * half_k];
            for (0..nb) |g| {
                const pair_off = (g >> 1) * 32;
                const hi = (g & 1) == 1;
                for (0..16) |m| {
                    const b0 = srow[pair_off + 2 * m];
                    const b1 = srow[pair_off + 2 * m + 1];
                    const n0: u8 = if (hi) b0 >> 4 else b0 & 0x0F;
                    const n1: u8 = if (hi) b1 >> 4 else b1 & 0x0F;
                    drow[g * 16 + m] = n0 | (n1 << 4);
                }
                sc_dst[i * nb + g] = sc_src[row * nb + g];
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Activation packets and result unpackers
// ---------------------------------------------------------------------------------------------

/// B1 packet: 16 i32 header, then K BF16 activations.
pub fn fillB1(dst: [*]u8, K: usize, mi: usize, M: usize, x: []const f32) void {
    const hdr: [*]i32 = @ptrCast(@alignCast(dst));
    hdr[0] = @intCast(K);
    hdr[1] = @intCast(mi);
    hdr[2] = @intCast((M / 32) / mi);
    for (3..16) |i| hdr[i] = 0;
    const xb: [*]u16 = @ptrCast(@alignCast(dst + 64));
    for (0..K) |k| xb[k] = iron.f32ToBf16(x[k]);
}

pub fn unpackB1(src: [*]const u8, n_chunks: usize, mi: usize, out: []f32, accumulate: bool) void {
    const y: [*]const u16 = @ptrCast(@alignCast(src));
    for (0..n_chunks) |ch| {
        for (0..mi) |i| {
            const v = iron.bf16ToF32(y[ch * 32 + i]);
            if (accumulate) out[ch * mi + i] += v else out[ch * mi + i] = v;
        }
    }
}

/// B8 packet for up to 8 tokens (`x` rows `t = 0..n_tok-1`, row stride `x_stride`).
pub fn fillB8Slot(dst: [*]u8, K: usize, mi: usize, M: usize, x: [*]const f32, x_stride: usize, n_tok: usize) void {
    var pkt: [B8_SLOT_I32]i32 align(64) = @splat(0);
    pkt[0] = @intCast(K);
    pkt[1] = @intCast(mi);
    pkt[2] = @intCast((M / 32) / mi);
    pkt[3] = 8;
    const b_i8: [*]i8 = @ptrCast(&pkt[16]);
    const b_sc: [*]u16 = @ptrCast(@alignCast(&pkt[16 + 8192]));
    const b_bb: [*]i16 = @ptrCast(@alignCast(&pkt[16 + 8192 + 512]));
    const V16 = @Vector(16, f32);
    const abs_lim: V16 = @splat(127.0);
    const neg_lim: V16 = @splat(-127.0);
    const n_groups = K / 32;
    for (0..n_groups) |g| {
        const base0 = (g * 2 + 0) * 128;
        const base1 = (g * 2 + 1) * 128;
        for (0..n_tok) |t| {
            const s = x[t * x_stride + g * 32 ..][0..32];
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
    @memcpy(dst[0..B8_SLOT_BYTES], src_bytes[0..B8_SLOT_BYTES]);
}

/// Unpack one B8 result slot (`n_chunks` chunks, 64 BF16 each = `[row_local][tok]`).
pub fn unpackB8Slot(src: [*]const u8, n_chunks: usize, mi: usize, n_tok: usize, out: [*]f32, out_stride: usize, accumulate: bool) void {
    const y: [*]const u16 = @ptrCast(@alignCast(src));
    for (0..n_chunks) |ch| {
        for (0..mi) |i| {
            const row = ch * mi + i;
            for (0..n_tok) |t| {
                const v = iron.bf16ToF32(y[ch * 64 + i * 8 + t]);
                const d = &out[t * out_stride + row];
                if (accumulate) d.* += v else d.* = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Device state
// ---------------------------------------------------------------------------------------------

pub const OpState = struct {
    K: usize = 0,
    M_full: usize = 0,
    mi: usize = 0,
    m_dec: usize = 0,
    m_pf: usize = 0,
    m_bo: usize = 0,
    b1_exe: ?hrx.Executable = null,
    b8_exe: ?hrx.Executable = null,
    b1_bo: ?hrx.Buffer = null,
    c1_bo: ?hrx.Buffer = null,
    b8_bo: ?hrx.Buffer = null,
    c8_bo: ?hrx.Buffer = null,
    w_bo: [MAX_LAYERS]?hrx.Buffer = @splat(null),
};

pub const Cascade3Npu = struct {
    a: std.mem.Allocator,
    ctx: *hrx.Context,
    pool: *q4.ThreadPool,
    mexe_b1: ?hrx.MultiExecutable = null,
    mexe_b8: ?hrx.MultiExecutable = null,
    ops: [N_OPS]OpState = @splat(.{}),
    enabled: [N_OPS]bool = @splat(true),
    dec_pct: usize = 0,
    pf_pct: usize = 0,
    bo_bytes: usize = 0,
    n_dispatch: u64 = 0,
    lm_chunks: usize = 0,
    lm_exe: ?hrx.Executable = null,
    lm_b1_bo: ?hrx.Buffer = null,
    lm_c1_bo: ?hrx.Buffer = null,
    lm_w_bos: [MAX_LM_CHUNKS]?hrx.Buffer = @splat(null),

    pub fn init(
        a: std.mem.Allocator,
        ctx: *hrx.Context,
        pool: *q4.ThreadPool,
        dir: []const u8,
        dec_pct: usize,
        pf_pct: usize,
        ops_csv: []const u8,
    ) !*Cascade3Npu {
        const self = try a.create(Cascade3Npu);
        errdefer a.destroy(self);
        self.* = .{ .a = a, .ctx = ctx, .pool = pool, .dec_pct = dec_pct, .pf_pct = pf_pct };
        for (&self.enabled, 0..) |*e, i| {
            e.* = false;
            var it = std.mem.splitScalar(u8, ops_csv, ',');
            while (it.next()) |tok| {
                if (std.mem.eql(u8, std.mem.trim(u8, tok, " "), op_names[i])) e.* = true;
            }
        }

        var io_t: std.Io.Threaded = .init(a, .{});
        defer io_t.deinit();
        const io = io_t.io();

        // B1 PDI (decode)
        {
            var p: [600]u8 = undefined;
            const xp = try std.fmt.bufPrint(&p, "{s}{c}universal_cascade3_b1.xclbin", .{ dir, hrx.path_sep });
            const xb = try std.Io.Dir.cwd().readFileAlloc(io, xp, a, .limited(64 * 1024 * 1024));
            defer a.free(xb);
            var txns: [B1_ROLES.len][]u8 = undefined;
            var specs: [B1_ROLES.len]hrx.MultiExecutable.EntrySpec = undefined;
            var n_loaded: usize = 0;
            defer for (txns[0..n_loaded]) |t| a.free(t);
            for (B1_ROLES, 0..) |r, i| {
                var q: [600]u8 = undefined;
                const tp = try std.fmt.bufPrint(&q, "{s}{c}{s}", .{ dir, hrx.path_sep, r.file });
                txns[i] = try std.Io.Dir.cwd().readFileAlloc(io, tp, a, .limited(8 * 1024 * 1024));
                n_loaded += 1;
                specs[i] = .{ .name = r.name, .txn = txns[i] };
            }
            self.mexe_b1 = try ctx.loadMultiExecutable(xb, &specs);
        }
        // B8 PDI (prefill / verify)
        {
            var p: [600]u8 = undefined;
            const xp = try std.fmt.bufPrint(&p, "{s}{c}universal_cascade3_b8.xclbin", .{ dir, hrx.path_sep });
            const xb = try std.Io.Dir.cwd().readFileAlloc(io, xp, a, .limited(64 * 1024 * 1024));
            defer a.free(xb);
            var txns: [B8_ROLES.len][]u8 = undefined;
            var specs: [B8_ROLES.len]hrx.MultiExecutable.EntrySpec = undefined;
            var n_loaded: usize = 0;
            defer for (txns[0..n_loaded]) |t| a.free(t);
            for (B8_ROLES, 0..) |r, i| {
                var q: [600]u8 = undefined;
                const tp = try std.fmt.bufPrint(&q, "{s}{c}{s}", .{ dir, hrx.path_sep, r.file });
                txns[i] = try std.Io.Dir.cwd().readFileAlloc(io, tp, a, .limited(8 * 1024 * 1024));
                n_loaded += 1;
                specs[i] = .{ .name = r.name, .txn = txns[i] };
            }
            self.mexe_b8 = try ctx.loadMultiExecutable(xb, &specs);
        }

        // Per-op row counts and reusable buffers
        for (0..N_OPS) |oi| {
            const op: Op = @enumFromInt(oi);
            const st = &self.ops[oi];
            st.K = opK(op);
            st.M_full = opM(op);
            st.mi = miForK(st.K);
            if (!self.enabled[oi]) continue;
            st.m_dec = pickRows(&B1_ROLES, st.K, st.M_full * dec_pct / 100);
            st.m_pf = pickRows(&B8_ROLES, st.K, st.M_full * pf_pct / 100);
            st.m_bo = @max(st.m_dec, st.m_pf);
            if (st.m_dec > 0) {
                st.b1_exe = self.mexe_b1.?.entry(roleIndex(&B1_ROLES, st.K, st.m_dec).?);
                st.b1_bo = try ctx.allocBuffer(B1_SLOT_BYTES);
                st.c1_bo = try ctx.allocBuffer((st.m_dec / st.mi) * B1_C_CHUNK_BYTES);
                self.bo_bytes += B1_SLOT_BYTES + (st.m_dec / st.mi) * B1_C_CHUNK_BYTES;
            }
            if (st.m_pf > 0) {
                st.b8_exe = self.mexe_b8.?.entry(roleIndex(&B8_ROLES, st.K, st.m_pf).?);
                st.b8_bo = try ctx.allocBuffer(MAX_PF_SLOTS * B8_SLOT_BYTES);
                const c_bytes = MAX_PF_SLOTS * (st.m_pf / st.mi) * B8_C_CHUNK_BYTES;
                st.c8_bo = try ctx.allocBuffer(c_bytes);
                self.bo_bytes += MAX_PF_SLOTS * B8_SLOT_BYTES + c_bytes;
            }
        }
        return self;
    }

    pub fn deinit(self: *Cascade3Npu) void {
        for (&self.ops) |*st| {
            if (st.b1_bo) |*b| b.deinit();
            if (st.c1_bo) |*b| b.deinit();
            if (st.b8_bo) |*b| b.deinit();
            if (st.c8_bo) |*b| b.deinit();
            for (&st.w_bo) |*w| {
                if (w.*) |*b| b.deinit();
            }
        }
        if (self.lm_b1_bo) |*b| b.deinit();
        if (self.lm_c1_bo) |*b| b.deinit();
        for (&self.lm_w_bos) |*w| {
            if (w.*) |*b| b.deinit();
        }
        if (self.mexe_b1) |*m| m.deinit();
        if (self.mexe_b8) |*m| m.deinit();
        self.a.destroy(self);
    }

    pub fn lmRows(self: *const Cascade3Npu) usize {
        return self.lm_chunks * LM_CHUNK_ROWS;
    }

    /// Repack and upload `n_chunks` (`1..8` × 16,384 rows) of Q4 LM Head weights into HRX BOs.
    pub fn uploadLmHead(self: *Cascade3Npu, lm_q4p: []const u8, vocab: usize, n_chunks: usize) !void {
        const clamped = @min(n_chunks, MAX_LM_CHUNKS);
        if (clamped == 0) return;
        const idx = roleIndex(&B1_ROLES, 2688, LM_CHUNK_ROWS) orelse return error.MissingNpuRole;
        self.lm_exe = self.mexe_b1.?.entry(idx);
        const c_slot_bytes = (LM_CHUNK_ROWS / 8) * B1_C_CHUNK_BYTES;
        self.lm_b1_bo = try self.ctx.allocBuffer(B1_SLOT_BYTES);
        self.lm_c1_bo = try self.ctx.allocBuffer(clamped * c_slot_bytes);
        self.bo_bytes += B1_SLOT_BYTES + clamped * c_slot_bytes;

        const w_bytes = (LM_CHUNK_ROWS / 8) * A_CHUNK_BYTES;
        for (0..clamped) |c| {
            var bo = try self.ctx.allocBuffer(w_bytes);
            errdefer bo.deinit();
            repackPlanarQ4RangeToIron(self.pool, bo.bytes(), lm_q4p, vocab, 2688, c * LM_CHUNK_ROWS, LM_CHUNK_ROWS, 8);
            try bo.flush();
            self.lm_w_bos[c] = bo;
            self.bo_bytes += w_bytes;
        }
        self.lm_chunks = clamped;
    }

    /// Pack normalized hidden state once and dispatch all `lm_chunks` in one `ERT_CMD_CHAIN`.
    pub fn lmBegin(self: *Cascade3Npu, x: []const f32) !void {
        if (self.lm_chunks == 0) return;
        var b = &self.lm_b1_bo.?;
        fillB1(b.ptr, 2688, 8, LM_CHUNK_ROWS, x);
        try b.flushRange(0, B1_SLOT_BYTES);
        const exe = self.lm_exe.?;
        const c_slot_bytes = (LM_CHUNK_ROWS / 8) * B1_C_CHUNK_BYTES;
        const c_bo = &self.lm_c1_bo.?;
        for (0..self.lm_chunks) |c| {
            const w = &self.lm_w_bos[c].?;
            const refs = [3]hrx.BufferRef{ w.ref(), b.ref(), c_bo.refSlice(c * c_slot_bytes, c_slot_bytes) };
            try self.ctx.recordDispatch(&exe, &refs);
        }
        try self.ctx.flush();
        self.n_dispatch += self.lm_chunks;
    }

    /// Synchronize and unpack all `lm_chunks * 16384` BF16 logits into `logits_out[0 .. lmRows()]`.
    pub fn lmFinish(self: *Cascade3Npu, logits_out: []f32) !void {
        if (self.lm_chunks == 0) return;
        const c_slot_bytes = (LM_CHUNK_ROWS / 8) * B1_C_CHUNK_BYTES;
        try self.ctx.synchronize();
        var c_bo = &self.lm_c1_bo.?;
        try c_bo.invalidateRange(0, self.lm_chunks * c_slot_bytes);
        unpackB1(c_bo.ptr, self.lm_chunks * (LM_CHUNK_ROWS / 8), 8, logits_out, false);
    }

    pub fn rowsDec(self: *const Cascade3Npu, op: Op) usize {
        return self.ops[@intFromEnum(op)].m_dec;
    }

    pub fn rowsPf(self: *const Cascade3Npu, op: Op) usize {
        return self.ops[@intFromEnum(op)].m_pf;
    }

    pub fn b8Executable(self: *const Cascade3Npu, K: usize, M: usize) ?hrx.Executable {
        const mexe = self.mexe_b8 orelse return null;
        const idx = roleIndex(&B8_ROLES, K, M) orelse return null;
        return mexe.entry(idx);
    }

    /// Repack and upload rows `[0 .. m_bo)` of one layer's weight matrix.
    pub fn uploadWeights(self: *Cascade3Npu, layer: usize, op: Op, w_planar: []const u8) !void {
        const st = &self.ops[@intFromEnum(op)];
        if (st.m_bo == 0) return;
        const bytes = (st.m_bo / st.mi) * A_CHUNK_BYTES;
        var bo = try self.ctx.allocBuffer(bytes);
        errdefer bo.deinit();
        repackPlanarQ4ToIron(self.pool, bo.bytes(), w_planar, st.M_full, st.K, st.m_bo, st.mi);
        try bo.flush();
        st.w_bo[layer] = bo;
        self.bo_bytes += bytes;
    }

    // ---- decode (B1) ----
    pub fn decBegin(self: *Cascade3Npu, op: Op, layer: usize, x: []const f32) !void {
        const st = &self.ops[@intFromEnum(op)];
        const m = st.m_dec;
        var b = &st.b1_bo.?;
        fillB1(b.ptr, st.K, st.mi, m, x);
        try b.flushRange(0, B1_SLOT_BYTES);
        const w = &st.w_bo[layer].?;
        const exe = st.b1_exe.?;
        const refs = [3]hrx.BufferRef{ w.refSlice(0, (m / st.mi) * A_CHUNK_BYTES), b.ref(), st.c1_bo.?.ref() };
        try self.ctx.recordDispatch(&exe, &refs);
        try self.ctx.flush();
        self.n_dispatch += 1;
    }

    pub fn decFinish(self: *Cascade3Npu, op: Op, out: []f32, accumulate: bool) !void {
        const st = &self.ops[@intFromEnum(op)];
        const n_chunks = st.m_dec / st.mi;
        try self.ctx.synchronize();
        const c = &st.c1_bo.?;
        try c.invalidateRange(0, n_chunks * B1_C_CHUNK_BYTES);
        unpackB1(c.ptr, n_chunks, st.mi, out, accumulate);
    }

    // ---- prefill / verify (B8) ----
    pub fn pfBegin(self: *Cascade3Npu, op: Op, layer: usize, x: []const f32, S: usize) !void {
        const st = &self.ops[@intFromEnum(op)];
        const m = st.m_pf;
        const n_slots = (S + 7) / 8;
        const Ctx = struct {
            dst: [*]u8,
            x: [*]const f32,
            K: usize,
            mi: usize,
            m: usize,
            S: usize,
            fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (s0..s1) |s| {
                    const t0 = s * 8;
                    const nt = @min(@as(usize, 8), c.S - t0);
                    fillB8Slot(c.dst + s * B8_SLOT_BYTES, c.K, c.mi, c.m, c.x + t0 * c.K, c.K, nt);
                }
            }
        };
        var b = &st.b8_bo.?;
        const ctx = Ctx{ .dst = b.ptr, .x = x.ptr, .K = st.K, .mi = st.mi, .m = m, .S = S };
        self.pool.parallelForStep(n_slots, 1, Ctx.run, @ptrCast(&ctx));
        try b.flushRange(0, n_slots * B8_SLOT_BYTES);
        const w = &st.w_bo[layer].?;
        const exe = st.b8_exe.?;
        const n_chunks = m / st.mi;
        const c_slot = n_chunks * B8_C_CHUNK_BYTES;
        const c = &st.c8_bo.?;
        for (0..n_slots) |s| {
            const refs = [3]hrx.BufferRef{ w.refSlice(0, n_chunks * A_CHUNK_BYTES), b.refSlice(s * B8_SLOT_BYTES, B8_SLOT_BYTES), c.refSlice(s * c_slot, c_slot) };
            try self.ctx.recordDispatch(&exe, &refs);
        }
        try self.ctx.flush();
        self.n_dispatch += n_slots;
    }

    /// `out` is `[S][out_stride]`; rows `[0 .. m_pf)` of each token row are written.
    pub fn pfFinish(self: *Cascade3Npu, op: Op, out: []f32, out_stride: usize, S: usize, accumulate: bool) !void {
        const st = &self.ops[@intFromEnum(op)];
        const n_slots = (S + 7) / 8;
        const n_chunks = st.m_pf / st.mi;
        const c_slot = n_chunks * B8_C_CHUNK_BYTES;
        try self.ctx.synchronize();
        const c = &st.c8_bo.?;
        try c.invalidateRange(0, n_slots * c_slot);
        const Ctx = struct {
            src: [*]const u8,
            c_slot: usize,
            n_chunks: usize,
            mi: usize,
            S: usize,
            out: [*]f32,
            stride: usize,
            acc: bool,
            fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
                const cx: *const @This() = @ptrCast(@alignCast(raw));
                for (s0..s1) |s| {
                    const t0 = s * 8;
                    const nt = @min(@as(usize, 8), cx.S - t0);
                    unpackB8Slot(cx.src + s * cx.c_slot, cx.n_chunks, cx.mi, nt, cx.out + t0 * cx.stride, cx.stride, cx.acc);
                }
            }
        };
        const cx = Ctx{ .src = c.ptr, .c_slot = c_slot, .n_chunks = n_chunks, .mi = st.mi, .S = S, .out = out.ptr, .stride = out_stride, .acc = accumulate };
        self.pool.parallelForStep(n_slots, 1, Ctx.run, @ptrCast(&cx));
    }
};

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

fn dequantPlanarRow(src: []const u8, M_full: usize, K: usize, row: usize, out: []f32) void {
    const half_k = K / 2;
    const nb = K / 32;
    const sc: [*]align(1) const u16 = @ptrCast(src.ptr + M_full * half_k);
    for (0..nb) |g| {
        const s = iron.bf16ToF32(sc[row * nb + g]);
        for (0..32) |j| {
            const b = src[row * half_k + (g >> 1) * 32 + j];
            const nib: u8 = if ((g & 1) == 1) b >> 4 else b & 0x0F;
            out[g * 32 + j] = (@as(f32, @floatFromInt(nib)) - 8.0) * s;
        }
    }
}

fn dequantIronRow(chunk: []const u8, mi: usize, K: usize, i: usize, out: []f32) void {
    const half_k = K / 2;
    const nb = K / 32;
    const sc: [*]align(1) const u16 = @ptrCast(chunk.ptr + mi * half_k);
    for (0..K) |e| {
        const b = chunk[i * half_k + (e >> 1)];
        const nib: u8 = if ((e & 1) == 1) b >> 4 else b & 0x0F;
        const s = iron.bf16ToF32(sc[i * nb + e / 32]);
        out[e] = (@as(f32, @floatFromInt(nib)) - 8.0) * s;
    }
}

test "cascade3_xdna repack Split-64 planar Q4 to IRON tiles round-trips exactly" {
    const a = std.testing.allocator;
    const M_full: usize = 8;
    const K: usize = 128;
    const mi: usize = 4;
    const half_k = K / 2;
    const nb = K / 32;
    const src = try a.alloc(u8, M_full * half_k + M_full * nb * 2);
    defer a.free(src);
    var prng = std.Random.DefaultPrng.init(0xC3C3);
    const rnd = prng.random();
    for (src[0 .. M_full * half_k]) |*b| b.* = rnd.int(u8);
    const sc: [*]align(1) u16 = @ptrCast(src.ptr + M_full * half_k);
    for (0..M_full * nb) |i| sc[i] = iron.f32ToBf16(0.01 + 0.003 * @as(f32, @floatFromInt(i % 7)));

    var pool: q4.ThreadPool = .{};
    pool.init(2);
    defer pool.deinit();

    const n_chunks = M_full / mi;
    const dst = try a.alloc(u8, n_chunks * A_CHUNK_BYTES);
    defer a.free(dst);
    repackPlanarQ4ToIron(&pool, dst, src, M_full, K, M_full, mi);

    var ref: [K]f32 = undefined;
    var got: [K]f32 = undefined;
    for (0..M_full) |row| {
        dequantPlanarRow(src, M_full, K, row, &ref);
        const ch = row / mi;
        dequantIronRow(dst[ch * A_CHUNK_BYTES .. (ch + 1) * A_CHUNK_BYTES], mi, K, row % mi, &got);
        for (0..K) |e| try std.testing.expectEqual(ref[e], got[e]);
    }

    // Also verify non-zero row_start slice repack
    const half_dst = dst[0 .. (M_full / 2 / mi) * A_CHUNK_BYTES];
    repackPlanarQ4RangeToIron(&pool, half_dst, src, M_full, K, M_full / 2, M_full / 2, mi);
    for (M_full / 2..M_full) |row| {
        dequantPlanarRow(src, M_full, K, row, &ref);
        const local = row - M_full / 2;
        const ch = local / mi;
        dequantIronRow(half_dst[ch * A_CHUNK_BYTES .. (ch + 1) * A_CHUNK_BYTES], mi, K, local % mi, &got);
        for (0..K) |e| try std.testing.expectEqual(ref[e], got[e]);
    }
}

test "cascade3_xdna pickRows chooses the largest compiled role" {
    try std.testing.expectEqual(@as(usize, 2048), pickRows(&B1_ROLES, 2688, 2060));
    try std.testing.expectEqual(@as(usize, 5120), pickRows(&B8_ROLES, 2688, 5152));
    try std.testing.expectEqual(@as(usize, 0), pickRows(&B8_ROLES, 2688, 742));
    try std.testing.expectEqual(@as(usize, 1024), pickRows(&B8_ROLES, 4096, 1344));
    try std.testing.expectEqual(@as(usize, 16384), pickRows(&B1_ROLES, 2688, 20000));
}

test "cascade3_xdna B8 slot packing places activations, scales and bias8" {
    const K: usize = 64;
    var x: [8 * K]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.1);
    var slot: [B8_SLOT_BYTES]u8 align(64) = undefined;
    fillB8Slot(&slot, K, 4, 512, &x, K, 8);
    const hdr: [*]const i32 = @ptrCast(@alignCast(&slot));
    try std.testing.expectEqual(@as(i32, 64), hdr[0]);
    try std.testing.expectEqual(@as(i32, 4), hdr[1]);
    try std.testing.expectEqual(@as(i32, 4), hdr[2]);
    const b_i8: [*]const i8 = @ptrCast(&slot[64]);
    const b_bb: [*]const i16 = @ptrCast(@alignCast(&slot[64 + 32768 + 2048]));
    // token 3, group 0: bias8 must equal 8 * sum of its 32 quantized values
    var sum: i32 = 0;
    for (0..16) |kl| sum += @as(i32, b_i8[0 * 128 + kl * 8 + 3]) + @as(i32, b_i8[1 * 128 + kl * 8 + 3]);
    try std.testing.expectEqual(@as(i16, @intCast(sum * 8)), b_bb[0 * 8 + 3]);
}

/// Convert rows `[row_start .. row_start + m_rows)` of a `Planar Q8_BF16` matrix (`M_full x K`)
/// into Two-Term Residual 8-Bit Dual8 format:
///   - `hi4_iron_dst`: `(m_rows / mi) * A_CHUNK_BYTES` in Cascade-3 IRON INT4 tile layout (`Hi4`).
///   - `lo4_q4p_dst`: `m_rows * (K / 2 + (K / 32) * 2)` in Cascade-3 Split-64 `Planar Q4_BF16` layout (`Lo4`).
pub fn quantizePlanarQ8ToDual8Iron(
    pool: *q4.ThreadPool,
    q8p: []const u8,
    M_full: usize,
    K: usize,
    row_start: usize,
    m_rows: usize,
    mi: usize,
    hi4_iron_dst: []u8,
    lo4_q4p_dst: []u8,
) void {
    std.debug.assert(K % 64 == 0);
    std.debug.assert(m_rows % mi == 0);
    std.debug.assert(row_start + m_rows <= M_full);
    const half_k = K / 2;
    const nb = K / 32;
    std.debug.assert(hi4_iron_dst.len >= (m_rows / mi) * A_CHUNK_BYTES);
    std.debug.assert(lo4_q4p_dst.len >= m_rows * (half_k + nb * 2));

    const Ctx = struct {
        q8p: []const u8,
        M_full: usize,
        K: usize,
        row_start: usize,
        m_rows: usize,
        mi: usize,
        hi: []u8,
        lo: []u8,
        fn run(c0: usize, c1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            const hk = c.K / 2;
            const nbl = c.K / 32;
            const q8_sc_base: [*]align(1) const u16 = @ptrCast(c.q8p.ptr + c.M_full * c.K);
            const lo_sc_base: [*]align(1) u16 = @ptrCast(c.lo.ptr + c.m_rows * hk);
            for (c0..c1) |ch| {
                const chunk = c.hi[ch * A_CHUNK_BYTES .. (ch + 1) * A_CHUNK_BYTES];
                @memset(chunk, 0);
                const hi_sc_dst: [*]align(1) u16 = @ptrCast(chunk.ptr + c.mi * hk);
                for (0..c.mi) |i| {
                    const r_local = ch * c.mi + i;
                    const row = c.row_start + r_local;
                    const q8_w = c.q8p.ptr + row * c.K;
                    const q8_sp = q8_sc_base + row * nbl;
                    const hi_row = chunk[i * hk .. (i + 1) * hk];
                    const lo_row = c.lo[r_local * hk .. (r_local + 1) * hk];
                    const lo_sp = lo_sc_base + r_local * nbl;

                    for (0..nbl) |g| {
                        const sc_q8 = iron.bf16ToF32(q8_sp[g]);
                        var w: [32]f32 = undefined;
                        var amax: f32 = 0.0;
                        for (0..32) |j| {
                            const v = @as(f32, @floatFromInt(@as(i32, q8_w[g * 32 + j]) - 128)) * sc_q8;
                            w[j] = v;
                            const av = @abs(v);
                            if (av > amax) amax = av;
                        }

                        const sc_hi_bf = iron.f32ToBf16(amax / 7.0);
                        const sc_hi = iron.bf16ToF32(sc_hi_bf);
                        const inv_hi: f32 = if (sc_hi > 1e-30) 1.0 / sc_hi else 0.0;
                        hi_sc_dst[i * nbl + g] = sc_hi_bf;

                        var res: [32]f32 = undefined;
                        var rmax: f32 = 0.0;
                        var q_hi: [32]i32 = undefined;
                        for (0..32) |j| {
                            const qh = std.math.clamp(@as(i32, @intFromFloat(@round(w[j] * inv_hi))), -7, 7);
                            q_hi[j] = qh;
                            const rv = w[j] - @as(f32, @floatFromInt(qh)) * sc_hi;
                            res[j] = rv;
                            const ar = @abs(rv);
                            if (ar > rmax) rmax = ar;
                        }
                        for (0..16) |m| {
                            const n0: u8 = @intCast(q_hi[2 * m] + 8);
                            const n1: u8 = @intCast(q_hi[2 * m + 1] + 8);
                            hi_row[g * 16 + m] = n0 | (n1 << 4);
                        }

                        const sc_lo_bf = iron.f32ToBf16(rmax / 7.0);
                        const sc_lo = iron.bf16ToF32(sc_lo_bf);
                        const inv_lo: f32 = if (sc_lo > 1e-30) 1.0 / sc_lo else 0.0;
                        lo_sp[g] = sc_lo_bf;

                        const pair_off = (g >> 1) * 32;
                        const is_hi = (g & 1) == 1;
                        for (0..32) |j| {
                            const ql = std.math.clamp(@as(i32, @intFromFloat(@round(res[j] * inv_lo))), -7, 7);
                            const nib: u8 = @intCast(ql + 8);
                            if (is_hi) {
                                lo_row[pair_off + j] |= (nib << 4);
                            } else {
                                lo_row[pair_off + j] = nib;
                            }
                        }
                    }
                }
            }
        }
    };
    const ctx = Ctx{
        .q8p = q8p,
        .M_full = M_full,
        .K = K,
        .row_start = row_start,
        .m_rows = m_rows,
        .mi = mi,
        .hi = hi4_iron_dst,
        .lo = lo4_q4p_dst,
    };
    pool.parallelFor(m_rows / mi, Ctx.run, @ptrCast(&ctx));
}

test "cascade3_xdna Dual8 Hi4 IRON + Lo4 PlanarQ4 reconstructs PlanarQ8 to cos > 0.9999" {
    const a = std.testing.allocator;
    const M_full: usize = 8;
    const K: usize = 128;
    const mi: usize = 4;
    const nb = K / 32;
    const half_k = K / 2;

    const q8p = try a.alloc(u8, M_full * K + M_full * nb * 2);
    defer a.free(q8p);
    var prng = std.Random.DefaultPrng.init(0xD8D8);
    const rnd = prng.random();
    const sc_q8: [*]align(1) u16 = @ptrCast(q8p.ptr + M_full * K);
    for (0..M_full * nb) |i| sc_q8[i] = iron.f32ToBf16(0.015 + 0.004 * @as(f32, @floatFromInt(i % 5)));
    for (0..M_full * K) |idx| {
        const qi: i8 = @intCast(@as(i32, rnd.intRangeAtMost(i32, -120, 120)));
        q8p[idx] = @as(u8, @bitCast(qi)) ^ 0x80;
    }

    var pool: q4.ThreadPool = .{};
    pool.init(2);
    defer pool.deinit();

    const hi4 = try a.alloc(u8, (M_full / mi) * A_CHUNK_BYTES);
    defer a.free(hi4);
    const lo4 = try a.alloc(u8, M_full * (half_k + nb * 2));
    defer a.free(lo4);
    quantizePlanarQ8ToDual8Iron(&pool, q8p, M_full, K, 0, M_full, mi, hi4, lo4);

    var dot_rg: f64 = 0.0;
    var n_ref: f64 = 0.0;
    var n_got: f64 = 0.0;
    var hi_row: [K]f32 = undefined;
    var lo_row: [K]f32 = undefined;
    for (0..M_full) |row| {
        const ch = row / mi;
        dequantIronRow(hi4[ch * A_CHUNK_BYTES .. (ch + 1) * A_CHUNK_BYTES], mi, K, row % mi, &hi_row);
        dequantPlanarRow(lo4, M_full, K, row, &lo_row);
        for (0..K) |k| {
            const sc = iron.bf16ToF32(sc_q8[row * nb + k / 32]);
            const r = @as(f64, @as(f32, @floatFromInt(@as(i32, q8p[row * K + k]) - 128)) * sc);
            const g = @as(f64, hi_row[k] + lo_row[k]);
            dot_rg += r * g;
            n_ref += r * r;
            n_got += g * g;
        }
    }
    const cos = dot_rg / @sqrt(n_ref * n_got);
    try std.testing.expect(cos > 0.9999);
}
