//! Pure-Zig AMD XDNA 2 (AIE2P) NPU Decision-Model Engine for `Kev-4B` (`qwen35`).
//!
//! 0% GPU, 0.00% idle CPU, zero external dependencies:
//!   - Zero-copy `mmap` loader for `Kev-4B-mse.xdna` (pre-split IRON INT4 + Q8_0 embeddings + exact F32 head)
//!   - Optional hot-reloadable `.khead` decision-head override
//!   - Reuses `universal_int4_b16.xclbin` (`b16_12k`, `b16_9k`, `b16_out`) via ONE shared PDI (`<1 ms` load)
//!     with chained `ERT_CMD_CHAIN` NPU prefill (`B=16` for `K=2048`, `B=8` for `K=4096`) + Zen 5
//!     AVX-512 VNNI tail accumulation (`K=512`, `K=1024`, `M_tail=512`), or pure CPU VNNI fallback!
//!   - Exact `llama.cpp` `server-decision.cpp` Kev-4B prompt rendering, special-token escaping,
//!     prefix-state caching across questions, Pointer-Dot scoring (`dot(q[0..256], opt[256..512]) / 16`),
//!     and `/v1/systemone` JSON formatting (`choice`, `score`, `noul`, `usage.output_tokens == 0`).

const std = @import("std");
const builtin = @import("builtin");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const tok_mod = @import("tokenizer.zig");
const q4 = @import("qwen4_ops.zig");
const xfmt = @import("xdna_format.zig");
const win = hrx.win;

pub const N_LAYERS: usize = 32;
pub const N_GDN: usize = 24;
pub const N_FULL: usize = 8;
pub const HIDDEN: usize = 2560;
pub const FFN_DIM: usize = 9216;
pub const N_HEADS: usize = 16;
pub const N_KV: usize = 4;
pub const HEAD_DIM: usize = 256;
pub const N_ROT: usize = 64;
pub const EMBD_OUT: usize = 512;
pub const POINTER_DIM: usize = 256;
pub const INV_SQRT_POINTER: f32 = 1.0 / 16.0;
pub const MAX_CTX: usize = 2048;
pub const PF_MAX: usize = 512;

const B16_SLOT_I32: usize = 9232;
const B16_SLOT_BYTES: usize = B16_SLOT_I32 * 4;
const C16_SLOT_BF16: usize = 128;
const C16_SLOT_BYTES_12K: usize = ((12288 / 8) * C16_SLOT_BF16) * 2;
const C16_SLOT_BYTES_9K: usize = ((9216 / 8) * C16_SLOT_BF16) * 2;
const C16_SLOT_BYTES_OUT: usize = ((2048 / 4) * C16_SLOT_BF16) * 2;
const PF_B16_SLOTS: usize = 32; // up to 512 tokens (B=16) or 256 tokens (B=8) per chained NPU sync!
const V8 = @Vector(8, f32);
const V16 = @Vector(16, f32);

pub const KFEAT_MAGIC = "KFEAT001".*;
pub const KHEAD_MAGIC = "KHEAD001".*;

pub const KfeatHeader = extern struct {
    magic: [8]u8 = KFEAT_MAGIC,
    version: u32 = 1,
    hidden: u32 = HIDDEN,
    n_examples: u32 = 0,
    n_rows: u32 = 0,
    checksum: u64 = 0,
};

pub const KfeatExample = extern struct {
    q_row: u32,
    opt_row_start: u32,
    n_options: u32,
    label_idx: u32,
    is_val: u32,
    reserved: u32 = 0,
    weight: f32 = 1.0,
    reserved2: f32 = 0.0,
};

pub const KheadHeader = extern struct {
    magic: [8]u8 = KHEAD_MAGIC,
    version: u32 = 1,
    hidden: u32 = HIDDEN,
    embd_out: u32 = EMBD_OUT,
    temperature: f32 = 2.40605,
    val_ce: f32 = 0.0,
    val_brier: f32 = 0.0,
    val_acc: f32 = 0.0,
    steps_trained: u32 = 0,
    checksum: u64 = 0,
};

fn printf(comptime fmt: []const u8, args: anytype) void {
    if (comptime builtin.is_test) return;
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
    if (comptime hrx.is_supported) {
        var t: i64 = 0;
        _ = win.QueryPerformanceCounter(&t);
        return @as(f64, @floatFromInt(t)) * 1_000_000.0 / @as(f64, @floatFromInt(freq));
    }
    return 0.0;
}

fn readWinFileAll(a: std.mem.Allocator, path: [*:0]const u8) ![]u8 {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
    const h = win.CreateFileA(path, win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
    if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
    defer _ = win.CloseHandle(h);
    var sz: i64 = 0;
    if (win.GetFileSizeEx(h, &sz) == 0 or sz <= 0) return error.EmptyFile;
    const len: usize = @intCast(sz);
    const buf = try a.alloc(u8, len);
    errdefer a.free(buf);
    var off: usize = 0;
    while (off < len) {
        const chunk: win.DWORD = @intCast(@min(len - off, 64 * 1024 * 1024));
        var got: win.DWORD = 0;
        if (win.ReadFile(h, buf.ptr + off, chunk, &got, null) == 0 or got == 0) return error.IoFailed;
        off += got;
    }
    return buf;
}

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

inline fn softplus(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

fn l2NormInPlace(v: []f32, eps: f32) void {
    var ss: f32 = 0.0;
    for (v) |x| ss += x * x;
    const inv = 1.0 / @sqrt(ss + eps);
    for (v) |*x| x.* *= inv;
}

fn applyPartialRope(x: []f32, n_heads: usize, head_dim: usize, n_rot: usize, pos: usize, theta: f32) void {
    const half = n_rot / 2;
    const fpos: f32 = @floatFromInt(pos);
    const frot: f32 = @floatFromInt(n_rot);
    for (0..half) |i| {
        const exp_v = -2.0 * @as(f32, @floatFromInt(i)) / frot;
        const angle = fpos * std.math.pow(f32, theta, exp_v);
        const ca = @cos(angle);
        const sa = @sin(angle);
        for (0..n_heads) |h| {
            const base = h * head_dim;
            const x0 = x[base + i];
            const x1 = x[base + i + half];
            x[base + i] = x0 * ca - x1 * sa;
            x[base + i + half] = x0 * sa + x1 * ca;
        }
    }
}

fn dequantQ8RowF32(src: []const u8, out: []f32) void {
    const nb = out.len / 32;
    for (0..nb) |b| {
        const bp = src.ptr + b * 34;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
        const qs: [*]const i8 = @ptrCast(bp + 2);
        const base = b * 32;
        for (0..32) |i| out[base + i] = d * @as(f32, @floatFromInt(qs[i]));
    }
}

// =============================================================================
// Universal B16 NPU Packet Builders (Reusing `universal_int4_b16.xclbin`!)
// =============================================================================

/// Pack up to 16 activation vectors (`K=2048` slice from stride `in_stride`) into `universal_int4_b16` slot.
fn fillUnivB16K2kSlot(dst_ptr: [*]u8, M: usize, xs_flat: []const f32, in_stride: usize, k_off: usize, n_valid_in: usize) void {
    var pkt: [B16_SLOT_I32]i32 align(64) = undefined;
    pkt[0] = 2048;
    pkt[1] = 8;
    pkt[2] = @intCast((M / 32) / 8);
    pkt[3] = 16;
    for (4..16) |i| pkt[i] = 0;

    const b_i8: [*]i8 = @ptrCast(&pkt[16]);
    const b_sc: [*]u16 = @ptrCast(@alignCast(&pkt[16 + 8192]));
    const b_bb: [*]i16 = @ptrCast(@alignCast(&pkt[16 + 8192 + 512]));
    const n_groups: usize = 2048 / 32;
    const n_valid: usize = @min(16, n_valid_in);
    const abs_lim: V16 = @splat(127.0);
    const neg_lim: V16 = @splat(-127.0);

    for (0..n_groups) |g| {
        const k0 = k_off + g * 32;
        for (0..n_valid) |t| {
            const s = xs_flat[t * in_stride + k0 ..][0..32];
            const v0: V16 = s[0..16].*;
            const v1: V16 = s[16..32].*;
            const amax = @reduce(.Max, @max(@abs(v0), @abs(v1)));
            const sc: f32 = amax / 127.0;
            const inv: f32 = if (amax > 1e-30) 127.0 / amax else 0.0;
            b_sc[g * 16 + t] = iron.f32ToBf16(sc);

            const vinv: V16 = @splat(inv);
            const q0_v: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v0 * vinv))));
            const q1_v: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v1 * vinv))));
            const q0: [16]i32 = q0_v;
            const q1: [16]i32 = q1_v;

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

/// Pack up to 8 activation vectors (`K=4096` slice from stride `in_stride`) into `txn_b16_attn_gdn_out` slot.
fn fillUnivB16K4kSlot(dst_ptr: [*]u8, xs_flat: []const f32, in_stride: usize, k_off: usize, n_valid_in: usize) void {
    var pkt: [B16_SLOT_I32]i32 align(64) = undefined;
    pkt[0] = 4096;
    pkt[1] = 4;
    pkt[2] = (2048 / 32) / 4;
    pkt[3] = 8;
    for (4..16) |i| pkt[i] = 0;

    const b_i8: [*]i8 = @ptrCast(&pkt[16]);
    const b_sc: [*]u16 = @ptrCast(@alignCast(&pkt[16 + 8192]));
    const b_bb: [*]i16 = @ptrCast(@alignCast(&pkt[16 + 8192 + 512]));
    const n_groups: usize = 4096 / 32;
    const n_valid: usize = @min(8, n_valid_in);
    const abs_lim: V16 = @splat(127.0);
    const neg_lim: V16 = @splat(-127.0);

    for (0..n_groups) |g| {
        const k0 = k_off + g * 32;
        const base0 = (g * 2 + 0) * 128;
        const base1 = (g * 2 + 1) * 128;
        for (0..n_valid) |t| {
            const s = xs_flat[t * in_stride + k0 ..][0..32];
            const v0: V16 = s[0..16].*;
            const v1: V16 = s[16..32].*;
            const amax = @reduce(.Max, @max(@abs(v0), @abs(v1)));
            const sc: f32 = amax / 127.0;
            const inv: f32 = if (amax > 1e-30) 127.0 / amax else 0.0;
            b_sc[g * 8 + t] = iron.f32ToBf16(sc);

            const vinv: V16 = @splat(inv);
            const q0_v: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v0 * vinv))));
            const q1_v: @Vector(16, i32) = @intFromFloat(@max(neg_lim, @min(abs_lim, @round(v1 * vinv))));
            const q0: [16]i32 = q0_v;
            const q1: [16]i32 = q1_v;

            var sum_q: i32 = 0;
            inline for (0..16) |kl| {
                b_i8[base0 + kl * 8 + t] = @intCast(q0[kl]);
                b_i8[base1 + kl * 8 + t] = @intCast(q1[kl]);
                sum_q += q0[kl] + q1[kl];
            }
            b_bb[g * 8 + t] = @intCast(sum_q * 8);
        }
        for (n_valid..8) |t| {
            b_sc[g * 8 + t] = 0;
            b_bb[g * 8 + t] = 0;
            inline for (0..16) |kl| {
                b_i8[base0 + kl * 8 + t] = 0;
                b_i8[base1 + kl * 8 + t] = 0;
            }
        }
    }
    const src_bytes: [*]const u8 = @ptrCast(&pkt);
    @memcpy(dst_ptr[0..B16_SLOT_BYTES], src_bytes[0..B16_SLOT_BYTES]);
}

fn unpackUnivC16Slot(src_ptr: [*]const u8, M: usize, out_stride: usize, n_valid: usize, out_flat: []f32) void {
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
            const v16_f32: V16 = @bitCast(@as(@Vector(16, u32), v16_u16) << sh16);
            blk[r] = v16_f32;
        }
        for (0..nv) |t| {
            const dst = out_flat[t * out_stride + row0 ..][0..8];
            inline for (0..8) |r| dst[r] = blk[r][t];
        }
    }
}

fn unpackUnivC16K4kSlot(src_ptr: [*]const u8, out_stride: usize, n_valid: usize, out_flat: []f32, accumulate: bool) void {
    const y_u16: [*]const u16 = @ptrCast(@alignCast(src_ptr));
    const n_chunks = 2048 / 4;
    const nv = @min(8, n_valid);
    const sh16: @Vector(8, u5) = @splat(16);
    for (0..n_chunks) |ch| {
        const base_c = ch * C16_SLOT_BF16;
        const row0 = ch * 4;
        var blk: [4][8]f32 = undefined;
        inline for (0..4) |r| {
            const v8_u16: @Vector(8, u16) = y_u16[base_c + r * 8 ..][0..8].*;
            const v8_f32: V8 = @bitCast(@as(@Vector(8, u32), v8_u16) << sh16);
            blk[r] = v8_f32;
        }
        if (accumulate) {
            for (0..nv) |t| {
                const dst = out_flat[t * out_stride + row0 ..][0..4];
                inline for (0..4) |r| dst[r] += blk[r][t];
            }
        } else {
            for (0..nv) |t| {
                const dst = out_flat[t * out_stride + row0 ..][0..4];
                inline for (0..4) |r| dst[r] = blk[r][t];
            }
        }
    }
}

/// Parallel Zen 5 AVX-512 VNNI IRON INT4 matmul (`out[t, row_off..row_off+M] (+)= W[M, K] @ x[t, k_off..k_off+K]`).
fn runIronVnniBatch(
    comptime mi: usize,
    comptime K: usize,
    pool: *q4.ThreadPool,
    w_iron: []const u8,
    M: usize,
    xs_flat: []const f32,
    in_stride: usize,
    k_off: usize,
    n_tok: usize,
    out_flat: []f32,
    out_stride: usize,
    row_off: usize,
    accumulate: bool,
    q_qe: []i8,
    q_qo: []i8,
    q_dx: []f32,
    q_bias: []f32,
) void {
    const ng = K / 32;
    const half_k = K / 2;
    // Quantize all `n_tok` input slices once
    var qrefs: [PF_MAX]q4.QuantXIronRef = undefined;
    for (0..n_tok) |t| {
        qrefs[t] = q4.quantizeXIron(
            xs_flat[t * in_stride + k_off ..][0..K],
            q_qe[t * half_k .. (t + 1) * half_k],
            q_qo[t * half_k .. (t + 1) * half_k],
            q_dx[t * ng .. (t + 1) * ng],
            q_bias[t * ng .. (t + 1) * ng],
        );
    }

    const n_tiles = M / mi;
    const tb = iron.tileBytes(mi, K);
    const Ctx = struct {
        w: []const u8,
        qrefs: *const [PF_MAX]q4.QuantXIronRef,
        n_tok: usize,
        out: []f32,
        out_stride: usize,
        row_off: usize,
        tb: usize,
        acc: bool,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (t0..t1) |ti| {
                const tile = c.w[ti * c.tb .. (ti + 1) * c.tb];
                const rbase = c.row_off + ti * mi;
                var tok_i: usize = 0;
                while (tok_i + 4 <= c.n_tok) : (tok_i += 4) {
                    var y4: [4][mi]f32 = undefined;
                    q4.ironTileMatvecVnni(4, tile, c.qrefs[tok_i..][0..4].*, mi, K, &y4);
                    inline for (0..4) |b| {
                        const dst = c.out[(tok_i + b) * c.out_stride + rbase ..][0..mi];
                        if (c.acc) {
                            for (0..mi) |r| dst[r] += y4[b][r];
                        } else {
                            @memcpy(dst, &y4[b]);
                        }
                    }
                }
                while (tok_i < c.n_tok) : (tok_i += 1) {
                    var y1: [1][mi]f32 = undefined;
                    q4.ironTileMatvecVnni(1, tile, .{c.qrefs[tok_i]}, mi, K, &y1);
                    const dst = c.out[tok_i * c.out_stride + rbase ..][0..mi];
                    if (c.acc) {
                        for (0..mi) |r| dst[r] += y1[0][r];
                    } else {
                        @memcpy(dst, &y1[0]);
                    }
                }
            }
        }
    };
    const ctx = Ctx{
        .w = w_iron,
        .qrefs = &qrefs,
        .n_tok = n_tok,
        .out = out_flat,
        .out_stride = out_stride,
        .row_off = row_off,
        .tb = tb,
        .acc = accumulate,
    };
    pool.parallelForStep(n_tiles, 2, Ctx.run, @ptrCast(&ctx));
}

// =============================================================================
// Kev-4B Prompt Rendering, /v1/systemone Parsing, & Confidence Formulas
// =============================================================================

/// Exact match to `llama.cpp` `decision_kev_render(val, indent)`.
pub fn renderKevJson(a: std.mem.Allocator, val: std.json.Value, indent: usize, out: *std.ArrayList(u8)) !void {
    switch (val) {
        .null => {},
        .string => |s| try out.appendSlice(a, s),
        .bool => |b| try out.appendSlice(a, if (b) "True" else "False"),
        .integer => |i| {
            var buf: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "{d}", .{i}) catch unreachable;
            try out.appendSlice(a, s);
        },
        .float => |f| {
            var buf: [64]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "{d}", .{f}) catch unreachable;
            try out.appendSlice(a, s);
        },
        .number_string => |s| try out.appendSlice(a, s),
        .array => |arr| {
            var tmp: std.ArrayList(u8) = .empty;
            defer tmp.deinit(a);
            for (arr.items, 0..) |item, idx| {
                if (idx > 0) try out.append(a, '\n');
                for (0..indent * 2) |_| try out.append(a, ' ');
                try out.appendSlice(a, "- ");
                tmp.clearRetainingCapacity();
                try renderKevJson(a, item, indent + 1, &tmp);
                const trimmed = std.mem.trimStart(u8, tmp.items, " \t\n\r");
                try out.appendSlice(a, trimmed);
            }
        },
        .object => |obj| {
            var it = obj.iterator();
            var idx: usize = 0;
            while (it.next()) |entry| : (idx += 1) {
                if (idx > 0) try out.append(a, '\n');
                for (0..indent * 2) |_| try out.append(a, ' ');
                try out.appendSlice(a, entry.key_ptr.*);
                const nested = (entry.value_ptr.* == .object or entry.value_ptr.* == .array);
                try out.appendSlice(a, if (nested) ":\n" else ": ");
                try renderKevJson(a, entry.value_ptr.*, if (nested) indent + 1 else 0, out);
            }
        },
    }
}

/// Exact match to `decision_kev_text`: renders JSON value and escapes `<|foo|>` -> `<¦foo¦>`.
pub fn renderKevText(a: std.mem.Allocator, val: std.json.Value) ![]u8 {
    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(a);
    try renderKevJson(a, val, 0, &raw);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    const s = raw.items;
    var i: usize = 0;
    while (i < s.len) {
        if (i + 4 < s.len and s[i] == '<' and s[i + 1] == '|') {
            var j = i + 2;
            while (j < s.len and (std.ascii.isAlphanumeric(s[j]) or s[j] == '_')) : (j += 1) {}
            if (j > i + 2 and j + 1 < s.len and s[j] == '|' and s[j + 1] == '>') {
                try out.appendSlice(a, "<\xC2\xA6");
                try out.appendSlice(a, s[i + 2 .. j]);
                try out.appendSlice(a, "\xC2\xA6>");
                i = j + 2;
                continue;
            }
        }
        try out.append(a, s[i]);
        i += 1;
    }
    return out.toOwnedSlice(a);
}

pub const QuestionType = enum { choice, score, noul };

pub const OptionSpec = struct {
    key: []u8,
    desc: ?[]u8,
};

pub const QuestionSpec = struct {
    id: []u8,
    qtype: QuestionType,
    instructions: []u8,
    options: []OptionSpec,

    pub fn deinit(self: *QuestionSpec, a: std.mem.Allocator) void {
        a.free(self.id);
        a.free(self.instructions);
        for (self.options) |o| {
            a.free(o.key);
            if (o.desc) |d| a.free(d);
        }
        a.free(self.options);
    }
};

pub const SystemOneRequest = struct {
    state_text: []u8,
    questions: []QuestionSpec,

    pub fn deinit(self: *SystemOneRequest, a: std.mem.Allocator) void {
        a.free(self.state_text);
        for (self.questions) |*q| q.deinit(a);
        a.free(self.questions);
    }
};

pub fn parseSystemOneRequest(a: std.mem.Allocator, body: []const u8) !SystemOneRequest {
    var parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJson,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidRequest;
    const root = parsed.value.object;
    const state_val = root.get("state") orelse return error.MissingState;
    const qs_val = root.get("questions") orelse return error.MissingQuestions;
    if (qs_val != .object or qs_val.object.count() == 0) return error.InvalidQuestions;

    const state_text = try renderKevText(a, state_val);
    errdefer a.free(state_text);

    var qlist: std.ArrayList(QuestionSpec) = .empty;
    errdefer {
        for (qlist.items) |*q| q.deinit(a);
        qlist.deinit(a);
    }

    var qit = qs_val.object.iterator();
    while (qit.next()) |entry| {
        const qid = entry.key_ptr.*;
        const qv = entry.value_ptr.*;
        if (qv != .object) return error.InvalidQuestion;
        const qobj = qv.object;
        const inst_val = qobj.get("instructions") orelse return error.MissingInstructions;
        if (inst_val == .null) return error.MissingInstructions;
        const type_val = qobj.get("type") orelse return error.MissingType;
        if (type_val != .string) return error.InvalidType;
        const tstr = type_val.string;

        const qtype: QuestionType = if (std.mem.eql(u8, tstr, "choice"))
            .choice
        else if (std.mem.eql(u8, tstr, "score"))
            .score
        else if (std.mem.eql(u8, tstr, "noul"))
            .noul
        else
            return error.InvalidType;

        const crit_val = qobj.get("criteria") orelse std.json.Value{ .null = {} };
        var opts: std.ArrayList(OptionSpec) = .empty;
        errdefer {
            for (opts.items) |o| {
                a.free(o.key);
                if (o.desc) |d| a.free(d);
            }
            opts.deinit(a);
        }

        switch (qtype) {
            .choice => {
                if (crit_val != .object or crit_val.object.count() == 0) return error.InvalidCriteria;
                var oit = crit_val.object.iterator();
                while (oit.next()) |oe| {
                    const ktxt = try renderKevText(a, .{ .string = oe.key_ptr.* });
                    const dtxt: ?[]u8 = if (oe.value_ptr.* == .null) null else try renderKevText(a, oe.value_ptr.*);
                    try opts.append(a, .{ .key = ktxt, .desc = dtxt });
                }
            },
            .score => {
                if (crit_val != .array or crit_val.array.items.len < 2 or crit_val.array.items.len > 10) return error.InvalidCriteria;
                for (crit_val.array.items, 0..) |item, i| {
                    var kbuf: [16]u8 = undefined;
                    const ks = std.fmt.bufPrint(&kbuf, "{d}", .{i}) catch unreachable;
                    const dtxt: ?[]u8 = if (item == .null) null else try renderKevText(a, item);
                    try opts.append(a, .{ .key = try a.dupe(u8, ks), .desc = dtxt });
                }
            },
            .noul => {
                const keys = [2][]const u8{ "false", "true" };
                for (keys) |k| {
                    var dtxt: ?[]u8 = null;
                    if (crit_val == .object) {
                        if (crit_val.object.get(k)) |dv| {
                            if (dv != .null) dtxt = try renderKevText(a, dv);
                        }
                    }
                    try opts.append(a, .{ .key = try a.dupe(u8, k), .desc = dtxt });
                }
            },
        }

        try qlist.append(a, .{
            .id = try a.dupe(u8, qid),
            .qtype = qtype,
            .instructions = try renderKevText(a, inst_val),
            .options = try opts.toOwnedSlice(a),
        });
    }

    return .{
        .state_text = state_text,
        .questions = try qlist.toOwnedSlice(a),
    };
}

pub fn confidenceChoice(probs: []const f64) f64 {
    if (probs.len < 2) return 1.0;
    const uniform = 1.0 / @as(f64, @floatFromInt(probs.len));
    var pmax: f64 = 0.0;
    for (probs) |p| {
        if (p > pmax) pmax = p;
    }
    return @max(0.0, (pmax - uniform) / (1.0 - uniform));
}

pub fn confidenceScore(probs: []const f64) f64 {
    if (probs.len < 2) return 1.0;
    const n = probs.len;
    var mode: usize = 0;
    var pmax: f64 = -1.0;
    for (probs, 0..) |p, i| {
        if (p > pmax) {
            pmax = p;
            mode = i;
        }
    }
    var dist: f64 = 0.0;
    var dist_u: f64 = 0.0;
    const center = @as(f64, @floatFromInt(n - 1)) / 2.0;
    const nf: f64 = @floatFromInt(n);
    const mf: f64 = @floatFromInt(mode);
    for (probs, 0..) |p, i| {
        const fi: f64 = @floatFromInt(i);
        dist += p * @abs(fi - mf);
        dist_u += @abs(fi - center) / nf;
    }
    if (dist_u <= 0.0) return 1.0;
    return @max(0.0, 1.0 - dist / dist_u);
}

// =============================================================================
// Kev-4B 32-Layer XDNA 2 NPU Prefill Engine
// =============================================================================

const KevLayer = struct {
    is_full: bool,
    attn_norm: []const f32 = &.{},
    post_norm: []const f32 = &.{},

    // GDN or Full-Attn NPU BOs + mmap slices
    bo_qkv_2048: ?hrx.Buffer = null, // [12288,2048] GDN OR [9216,2048] Full
    qkv_2048: []const u8 = &.{},
    qkv_512: []const u8 = &.{}, // [12288,512] GDN OR [9216,512] Full
    v_2560: []const u8 = &.{}, // Full-Attn only: [1024,2560]

    bo_out_2048: ?hrx.Buffer = null, // [2048,4096]
    out_2048: []const u8 = &.{},
    out_512: []const u8 = &.{}, // [512,4096]

    // GDN-specific F32 slices
    ssm_ba: []const f32 = &.{},
    ssm_conv_w: []const f32 = &.{},
    ssm_dt: []const f32 = &.{},
    ssm_a: []const f32 = &.{},
    ssm_norm: []const f32 = &.{},

    // Full-Attn specific F32 slices
    q_norm: []const f32 = &.{},
    k_norm: []const f32 = &.{},

    // Dense FFN NPU BOs + mmap tails
    bo_gate_2048: ?hrx.Buffer = null, // [9216,2048]
    gate_2048: []const u8 = &.{},
    gate_512: []const u8 = &.{}, // [9216,512]
    bo_up_2048: ?hrx.Buffer = null, // [9216,2048]
    up_2048: []const u8 = &.{},
    up_512: []const u8 = &.{}, // [9216,512]
    bo_down_k0: ?hrx.Buffer = null, // [2048,4096]
    bo_down_k1: ?hrx.Buffer = null, // [2048,4096]
    down_k0: []const u8 = &.{},
    down_k1: []const u8 = &.{},
    down_k2: []const u8 = &.{}, // [2048,1024]
    down_m512: []const u8 = &.{}, // [512,9216]

    fn deinit(self: *KevLayer) void {
        if (self.bo_down_k1) |*b| b.deinit();
        if (self.bo_down_k0) |*b| b.deinit();
        if (self.bo_up_2048) |*b| b.deinit();
        if (self.bo_gate_2048) |*b| b.deinit();
        if (self.bo_out_2048) |*b| b.deinit();
        if (self.bo_qkv_2048) |*b| b.deinit();
    }
};

fn asF32Slice(bytes: []const u8) []const f32 {
    return std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(bytes)));
}

fn uploadBo(ctx: *const hrx.Context, src: []const u8) !hrx.Buffer {
    var bo = try ctx.allocBuffer(src.len);
    errdefer bo.deinit();
    @memcpy(bo.bytes(), src);
    try bo.flush();
    return bo;
}

pub const KevPrefixSlot = struct {
    valid: bool = false,
    is_lcp: bool = false,
    hits: u64 = 0,
    last_tick: u64 = 0,
    tokens: std.ArrayList(u32) = .empty,
    cap_tok: usize = 0,
    gdn_states: []f32 = &.{},
    gdn_convs: []f32 = &.{},
    kv_k: []f32 = &.{},
    kv_v: []f32 = &.{},

    fn deinit(self: *KevPrefixSlot, a: std.mem.Allocator) void {
        self.tokens.deinit(a);
        if (self.gdn_states.len > 0) a.free(self.gdn_states);
        if (self.gdn_convs.len > 0) a.free(self.gdn_convs);
        if (self.kv_k.len > 0) a.free(self.kv_k);
        if (self.kv_v.len > 0) a.free(self.kv_v);
    }
};

pub const KevPrefixCache = struct {
    slots: [8]KevPrefixSlot = @splat(.{}),
    max_slots: usize = 8,
    clock: u64 = 0,

    pub fn init(max_slots_in: usize) KevPrefixCache {
        return .{ .max_slots = @max(@as(usize, 1), @min(@as(usize, 8), max_slots_in)) };
    }

    pub fn deinit(self: *KevPrefixCache, a: std.mem.Allocator) void {
        for (&self.slots) |*sl| sl.deinit(a);
    }

    pub fn findExact(self: *const KevPrefixCache, prefix_ids: []const u32) ?usize {
        if (self.max_slots == 0) return null;
        for (self.slots[0..self.max_slots], 0..) |*sl, i| {
            if (sl.valid and sl.tokens.items.len == prefix_ids.len and std.mem.eql(u32, sl.tokens.items, prefix_ids)) {
                return i;
            }
        }
        return null;
    }

    fn pickEvictSlot(self: *const KevPrefixCache) usize {
        if (self.max_slots == 0) return 0;
        for (self.slots[0..self.max_slots], 0..) |*sl, i| {
            if (!sl.valid) return i;
        }
        var pick: ?usize = null;
        var min_tick: u64 = std.math.maxInt(u64);
        for (self.slots[0..self.max_slots], 0..) |*sl, i| {
            if (sl.hits == 0 and sl.last_tick < min_tick) {
                min_tick = sl.last_tick;
                pick = i;
            }
        }
        if (pick) |p| return p;
        var best: usize = 0;
        min_tick = std.math.maxInt(u64);
        for (self.slots[0..self.max_slots], 0..) |*sl, i| {
            if (sl.last_tick < min_tick) {
                min_tick = sl.last_tick;
                best = i;
            }
        }
        return best;
    }

    pub fn saveSlot(
        self: *KevPrefixCache,
        a: std.mem.Allocator,
        tokens: []const u32,
        gdn_states: []const f32,
        gdn_convs: []const f32,
        kv_k: []const f32,
        kv_v: []const f32,
    ) !void {
        if (self.max_slots == 0 or tokens.len == 0) return;
        const len = tokens.len;
        if (len > MAX_CTX) return error.SequenceTooLong;
        const kv_stride = kv_k.len / N_FULL;
        if (kv_k.len != N_FULL * kv_stride or kv_v.len != N_FULL * kv_stride or len * 1024 > kv_stride) {
            return error.SequenceTooLong;
        }
        const idx = self.pickEvictSlot();
        var sl = &self.slots[idx];
        sl.valid = false;
        if (sl.gdn_states.len == 0) {
            sl.gdn_states = try a.alloc(f32, gdn_states.len);
            sl.gdn_convs = try a.alloc(f32, gdn_convs.len);
        }
        if (len > sl.cap_tok) {
            const nk = try a.alloc(f32, N_FULL * len * 1024);
            errdefer a.free(nk);
            const nv = try a.alloc(f32, N_FULL * len * 1024);
            if (sl.kv_k.len > 0) a.free(sl.kv_k);
            if (sl.kv_v.len > 0) a.free(sl.kv_v);
            sl.kv_k = nk;
            sl.kv_v = nv;
            sl.cap_tok = len;
        }
        @memcpy(sl.gdn_states, gdn_states);
        @memcpy(sl.gdn_convs, gdn_convs);
        for (0..N_FULL) |fi| {
            @memcpy(sl.kv_k[fi * len * 1024 .. (fi + 1) * len * 1024], kv_k[fi * kv_stride ..][0 .. len * 1024]);
            @memcpy(sl.kv_v[fi * len * 1024 .. (fi + 1) * len * 1024], kv_v[fi * kv_stride ..][0 .. len * 1024]);
        }
        sl.tokens.clearRetainingCapacity();
        try sl.tokens.appendSlice(a, tokens);
        self.clock += 1;
        sl.last_tick = self.clock;
        sl.hits = 0;
        sl.valid = true;
    }
};

pub const KevEngine = struct {
    a: std.mem.Allocator,
    ctx: ?*const hrx.Context,
    freq: i64,
    xf: xfmt.XdnaFile,
    tok: tok_mod.Tokenizer,
    pool: q4.ThreadPool,

    // Shared single-PDI `universal_int4_b16.xclbin` (null in CPU-only mode)
    mexe_b16: ?hrx.MultiExecutable = null,
    exe_b16_12k: ?hrx.Executable = null,
    exe_b16_9k: ?hrx.Executable = null,
    exe_b16_out: ?hrx.Executable = null,
    bo_b16: ?hrx.Buffer = null,
    bo_b16_b: ?hrx.Buffer = null,
    bo_c16_12k: ?hrx.Buffer = null,
    bo_c16_9k: ?hrx.Buffer = null,
    bo_c16_9k_b: ?hrx.Buffer = null,
    bo_c16_out: ?hrx.Buffer = null,
    bo_c16_out_b: ?hrx.Buffer = null,
    gdn_betas: []f32,
    gdn_decays: []f32,

    // Model weights & hyperparams
    layers: [N_LAYERS]KevLayer,
    token_embd_q8: []const u8,
    output_norm: []const f32,
    cls_weight: []f32, // [512 * 2560] mutable for live .khead hot-reload!
    cls_bias: []f32, // [512]
    temperature: f32,
    rope_theta: f32,
    rms_eps: f32,
    vocab_size: usize,
    tok_fim_prefix: u32,
    tok_fim_middle: u32,
    tok_fim_suffix: u32,
    tok_box_start: u32,
    tok_box_end: u32,
    head_tag: [128]u8,
    head_tag_len: usize,

    // Recurrent GDN + Full-Attn KV state + prefix cache snapshot
    gdn_states: []f32, // [24 * 32 * 128 * 128]
    gdn_convs: []f32, // [24 * 3 * 8192]
    kv_k: []f32, // [8 * MAX_CTX * 1024]
    kv_v: []f32, // [8 * MAX_CTX * 1024]
    cached_prefix_hash: u64 = 0,
    cached_prefix_len: usize = 0,
    prefix_cache: KevPrefixCache = .{},
    active_cache_slot: usize = 0,

    // Reusable prefill scratch buffers (PF_MAX tokens)
    x_buf: []f32, // [PF_MAX * 2560]
    xn_buf: []f32, // [PF_MAX * 2560]
    qkvz_buf: []f32, // [PF_MAX * 12288]
    v_full_buf: []f32, // [PF_MAX * 1024]
    mix4k_buf: []f32, // [PF_MAX * 4096]
    ffn_gate_buf: []f32, // [PF_MAX * 9216]
    ffn_up_buf: []f32, // [PF_MAX * 9216]
    proj_out_buf: []f32, // [PF_MAX * 2560]
    q_qe: []i8, // [PF_MAX * 4608]
    q_qo: []i8, // [PF_MAX * 4608]
    q_dx: []f32, // [PF_MAX * 288]
    q_bias: []f32, // [PF_MAX * 288]

    pub fn init(
        a: std.mem.Allocator,
        ctx: ?*const hrx.Context,
        freq: i64,
        b16_dir: []const u8,
        xdna_path: [*:0]const u8,
        head_override_path: ?[*:0]const u8,
    ) !*KevEngine {
        const t0 = nowUs(freq);
        const eng = try a.create(KevEngine);
        errdefer a.destroy(eng);

        eng.a = a;
        eng.ctx = ctx;
        eng.freq = freq;
        eng.cached_prefix_hash = 0;
        eng.cached_prefix_len = 0;
        eng.prefix_cache = KevPrefixCache.init(8);
        errdefer eng.prefix_cache.deinit(a);
        eng.active_cache_slot = 0;
        eng.head_tag = @splat(0);
        const def_tag = "base";
        @memcpy(eng.head_tag[0..def_tag.len], def_tag);
        eng.head_tag_len = def_tag.len;

        // 1. Mmap `.xdna` v1 checkpoint + verify checksum
        eng.xf = try xfmt.XdnaFile.openMmap(a, xdna_path);
        errdefer eng.xf.close();

        const arch = eng.xf.getStr("arch") orelse "";
        if (!std.mem.eql(u8, arch, "kev_qwen35")) return error.NotKevXdnaCheckpoint;

        eng.temperature = eng.xf.getF32("decision_temp") orelse 2.40605;
        eng.rope_theta = eng.xf.getF32("rope_theta") orelse 10_000_000.0;
        eng.rms_eps = eng.xf.getF32("rms_eps") orelse 1e-6;
        eng.vocab_size = eng.xf.getU32("vocab_size") orelse 248320;
        eng.tok_fim_prefix = eng.xf.getU32("tok_fim_prefix") orelse 248060;
        eng.tok_fim_middle = eng.xf.getU32("tok_fim_middle") orelse 248061;
        eng.tok_fim_suffix = eng.xf.getU32("tok_fim_suffix") orelse 248062;
        eng.tok_box_start = eng.xf.getU32("tok_box_start") orelse 248049;
        eng.tok_box_end = eng.xf.getU32("tok_box_end") orelse 248050;

        // 2. Load embedded BPE tokenizer
        const tv = eng.xf.findTensor("tok.vocab") orelse return error.MissingTokenizer;
        const tm = eng.xf.findTensor("tok.merges") orelse return error.MissingTokenizer;
        eng.tok = try tok_mod.Tokenizer.loadFromBlobs(
            a,
            eng.xf.getU32("bos_id") orelse 248044,
            eng.xf.getU32("eos_id") orelse 248044,
            tv.data,
            tm.data,
        );
        errdefer eng.tok.deinit();

        // 3. Load Universal Single-PDI `universal_int4_b16.xclbin` when NPU context is active
        eng.mexe_b16 = null;
        eng.exe_b16_12k = null;
        eng.exe_b16_9k = null;
        eng.exe_b16_out = null;
        eng.bo_b16 = null;
        eng.bo_b16_b = null;
        eng.bo_c16_12k = null;
        eng.bo_c16_9k = null;
        eng.bo_c16_9k_b = null;
        eng.bo_c16_out = null;
        eng.bo_c16_out_b = null;
        errdefer {
            if (eng.bo_c16_out_b) |*b| b.deinit();
            if (eng.bo_c16_out) |*b| b.deinit();
            if (eng.bo_c16_9k_b) |*b| b.deinit();
            if (eng.bo_c16_9k) |*b| b.deinit();
            if (eng.bo_c16_12k) |*b| b.deinit();
            if (eng.bo_b16_b) |*b| b.deinit();
            if (eng.bo_b16) |*b| b.deinit();
            if (eng.mexe_b16) |*m| m.deinit();
        }
        if (ctx) |c| {
            var xb: [512]u8 = @splat(0);
            const xs = try std.fmt.bufPrint(xb[0..511], "{s}{c}universal_int4_b16.xclbin", .{ b16_dir, hrx.path_sep });
            xb[xs.len] = 0;
            var b0: [512]u8 = @splat(0);
            const s0 = try std.fmt.bufPrint(b0[0..511], "{s}{c}txn_b16_gdn_qkvz.bin", .{ b16_dir, hrx.path_sep });
            b0[s0.len] = 0;
            var b1: [512]u8 = @splat(0);
            const s1 = try std.fmt.bufPrint(b1[0..511], "{s}{c}txn_b16_moe_gate_up_and_full_qgkv.bin", .{ b16_dir, hrx.path_sep });
            b1[s1.len] = 0;
            var b2: [512]u8 = @splat(0);
            const s2 = try std.fmt.bufPrint(b2[0..511], "{s}{c}txn_b16_attn_gdn_out.bin", .{ b16_dir, hrx.path_sep });
            b2[s2.len] = 0;

            const xcl_b = try readWinFileAll(a, @ptrCast(&xb));
            defer a.free(xcl_b);
            const t0_b = try readWinFileAll(a, @ptrCast(&b0));
            defer a.free(t0_b);
            const t1_b = try readWinFileAll(a, @ptrCast(&b1));
            defer a.free(t1_b);
            const t2_b = try readWinFileAll(a, @ptrCast(&b2));
            defer a.free(t2_b);

            const specs = [3]hrx.MultiExecutable.EntrySpec{
                .{ .name = "b16_12k", .txn = t0_b },
                .{ .name = "b16_9k", .txn = t1_b },
                .{ .name = "b16_out", .txn = t2_b },
            };
            eng.mexe_b16 = try c.loadMultiExecutable(xcl_b, &specs);
            eng.exe_b16_12k = eng.mexe_b16.?.entry(0);
            eng.exe_b16_9k = eng.mexe_b16.?.entry(1);
            eng.exe_b16_out = eng.mexe_b16.?.entry(2);

            eng.bo_b16 = try c.allocBuffer(PF_B16_SLOTS * B16_SLOT_BYTES);
            eng.bo_b16_b = try c.allocBuffer(PF_B16_SLOTS * B16_SLOT_BYTES);
            eng.bo_c16_12k = try c.allocBuffer(PF_B16_SLOTS * C16_SLOT_BYTES_12K);
            eng.bo_c16_9k = try c.allocBuffer(PF_B16_SLOTS * C16_SLOT_BYTES_9K);
            eng.bo_c16_9k_b = try c.allocBuffer(PF_B16_SLOTS * C16_SLOT_BYTES_9K);
            eng.bo_c16_out = try c.allocBuffer(PF_B16_SLOTS * C16_SLOT_BYTES_OUT);
            eng.bo_c16_out_b = try c.allocBuffer(PF_B16_SLOTS * C16_SLOT_BYTES_OUT);
        }
        eng.gdn_betas = try a.alloc(f32, PF_MAX * 32);
        errdefer a.free(eng.gdn_betas);
        eng.gdn_decays = try a.alloc(f32, PF_MAX * 32);
        errdefer a.free(eng.gdn_decays);

        // 4. Upload all 32 layers' NPU weight BOs (flushed ONCE at startup -> zero per-request copy!)
        var nb: [128]u8 = undefined;
        var loaded_layers: usize = 0;
        errdefer for (0..loaded_layers) |i| eng.layers[i].deinit();

        for (0..N_LAYERS) |l| {
            const is_full = ((l + 1) % 4 == 0);
            const an = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_norm", .{l})) orelse return error.MissingTensor;
            const pn = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.post_norm", .{l})) orelse return error.MissingTensor;
            const out_m2048 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.out.m2048", .{l})) orelse return error.MissingTensor;
            const out_m512 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.out.m512", .{l})) orelse return error.MissingTensor;
            const fg0 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate.k2048", .{l})) orelse return error.MissingTensor;
            const fg1 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate.k512", .{l})) orelse return error.MissingTensor;
            const fu0 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_up.k2048", .{l})) orelse return error.MissingTensor;
            const fu1 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_up.k512", .{l})) orelse return error.MissingTensor;
            const fd0 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down.m2048.k0", .{l})) orelse return error.MissingTensor;
            const fd1 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down.m2048.k1", .{l})) orelse return error.MissingTensor;
            const fd2 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down.m2048.k2", .{l})) orelse return error.MissingTensor;
            const fdm = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down.m512", .{l})) orelse return error.MissingTensor;

            var layer = KevLayer{
                .is_full = is_full,
                .attn_norm = asF32Slice(an.data),
                .post_norm = asF32Slice(pn.data),
                .out_2048 = out_m2048.data,
                .out_512 = out_m512.data,
                .gate_2048 = fg0.data,
                .gate_512 = fg1.data,
                .up_2048 = fu0.data,
                .up_512 = fu1.data,
                .down_k0 = fd0.data,
                .down_k1 = fd1.data,
                .down_k2 = fd2.data,
                .down_m512 = fdm.data,
            };
            errdefer layer.deinit();

            if (is_full) {
                const qk0 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.qk.k2048", .{l})) orelse return error.MissingTensor;
                const qk1 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.qk.k512", .{l})) orelse return error.MissingTensor;
                const vv = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.v.k2560", .{l})) orelse return error.MissingTensor;
                const qn = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.q_norm", .{l})) orelse return error.MissingTensor;
                const kn = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.k_norm", .{l})) orelse return error.MissingTensor;

                layer.qkv_2048 = qk0.data;
                layer.qkv_512 = qk1.data;
                layer.v_2560 = vv.data;
                layer.q_norm = asF32Slice(qn.data);
                layer.k_norm = asF32Slice(kn.data);
                if (ctx) |c| {
                    layer.bo_qkv_2048 = try uploadBo(c, qk0.data);
                }
            } else {
                const qkv0 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.qkvz.k2048", .{l})) orelse return error.MissingTensor;
                const qkv1 = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.qkvz.k512", .{l})) orelse return error.MissingTensor;
                const ba = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ssm_ba", .{l})) orelse return error.MissingTensor;
                const cw = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ssm_conv_w", .{l})) orelse return error.MissingTensor;
                const dt = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ssm_dt", .{l})) orelse return error.MissingTensor;
                const sa = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ssm_a", .{l})) orelse return error.MissingTensor;
                const sn = eng.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ssm_norm", .{l})) orelse return error.MissingTensor;

                layer.qkv_2048 = qkv0.data;
                layer.qkv_512 = qkv1.data;
                layer.ssm_ba = asF32Slice(ba.data);
                layer.ssm_conv_w = asF32Slice(cw.data);
                layer.ssm_dt = asF32Slice(dt.data);
                layer.ssm_a = asF32Slice(sa.data);
                layer.ssm_norm = asF32Slice(sn.data);
                if (ctx) |c| {
                    layer.bo_qkv_2048 = try uploadBo(c, qkv0.data);
                }
            }

            if (ctx) |c| {
                layer.bo_out_2048 = try uploadBo(c, out_m2048.data);
                layer.bo_gate_2048 = try uploadBo(c, fg0.data);
                layer.bo_up_2048 = try uploadBo(c, fu0.data);
                layer.bo_down_k0 = try uploadBo(c, fd0.data);
                layer.bo_down_k1 = try uploadBo(c, fd1.data);
            }

            eng.layers[l] = layer;
            loaded_layers += 1;
        }

        const te = eng.xf.findTensor("token_embd.q8") orelse return error.MissingTensor;
        const on = eng.xf.findTensor("output_norm") orelse return error.MissingTensor;
        const cw = eng.xf.findTensor("cls_output.weight") orelse return error.MissingTensor;
        const cb = eng.xf.findTensor("cls_output.bias") orelse return error.MissingTensor;

        eng.token_embd_q8 = te.data;
        eng.output_norm = asF32Slice(on.data);
        eng.cls_weight = try a.dupe(f32, asF32Slice(cw.data));
        errdefer a.free(eng.cls_weight);
        eng.cls_bias = try a.dupe(f32, asF32Slice(cb.data));
        errdefer a.free(eng.cls_bias);

        if (head_override_path) |hp| {
            try eng.reloadHead(hp);
        }

        // 5. Allocate state + reusable prefill scratch buffers + 16T Zen 5 pool
        eng.gdn_states = try a.alloc(f32, N_GDN * 32 * 128 * 128);
        errdefer a.free(eng.gdn_states);
        eng.gdn_convs = try a.alloc(f32, N_GDN * 3 * 8192);
        errdefer a.free(eng.gdn_convs);
        eng.kv_k = try a.alloc(f32, N_FULL * MAX_CTX * 1024);
        errdefer a.free(eng.kv_k);
        eng.kv_v = try a.alloc(f32, N_FULL * MAX_CTX * 1024);
        errdefer a.free(eng.kv_v);

        eng.x_buf = try a.alloc(f32, PF_MAX * HIDDEN);
        errdefer a.free(eng.x_buf);
        eng.xn_buf = try a.alloc(f32, PF_MAX * HIDDEN);
        errdefer a.free(eng.xn_buf);
        eng.qkvz_buf = try a.alloc(f32, PF_MAX * 12288);
        errdefer a.free(eng.qkvz_buf);
        eng.v_full_buf = try a.alloc(f32, PF_MAX * 1024);
        errdefer a.free(eng.v_full_buf);
        eng.mix4k_buf = try a.alloc(f32, PF_MAX * 4096);
        errdefer a.free(eng.mix4k_buf);
        eng.ffn_gate_buf = try a.alloc(f32, PF_MAX * FFN_DIM);
        errdefer a.free(eng.ffn_gate_buf);
        eng.ffn_up_buf = try a.alloc(f32, PF_MAX * FFN_DIM);
        errdefer a.free(eng.ffn_up_buf);
        eng.proj_out_buf = try a.alloc(f32, PF_MAX * HIDDEN);
        errdefer a.free(eng.proj_out_buf);
        eng.q_qe = try a.alloc(i8, PF_MAX * (FFN_DIM / 2));
        errdefer a.free(eng.q_qe);
        eng.q_qo = try a.alloc(i8, PF_MAX * (FFN_DIM / 2));
        errdefer a.free(eng.q_qo);
        eng.q_dx = try a.alloc(f32, PF_MAX * (FFN_DIM / 32));
        errdefer a.free(eng.q_dx);
        eng.q_bias = try a.alloc(f32, PF_MAX * (FFN_DIM / 32));
        errdefer a.free(eng.q_bias);

        var n_threads: usize = 16;
        var tbuf: [16]u8 = undefined;
        if (hrx.getEnvCompat("TRIHELIX_THREADS", &tbuf)) |ts| {
            if (std.fmt.parseInt(usize, ts, 10)) |parsed_t| {
                n_threads = std.math.clamp(parsed_t, 1, 64);
            } else |_| {}
        }
        eng.pool = .{};
        eng.pool.init(n_threads);

        const load_s = (nowUs(freq) - t0) / 1_000_000.0;
        const mode_str: []const u8 = if (ctx != null) "B16 NPU + Zen5 VNNI" else "CPU-only Zen5 VNNI";
        printf("[kev-npu] Loaded Kev-4B (32L: 24 GDN + 8 Full-Attn, {s}, {d}T, head={s}, T={d:.5}) in {d:.2} s\n", .{
            mode_str, n_threads, eng.head_tag[0..eng.head_tag_len], eng.temperature, load_s,
        });
        return eng;
    }

    pub fn deinit(self: *KevEngine) void {
        self.pool.deinit();
        self.prefix_cache.deinit(self.a);
        self.a.free(self.q_bias);
        self.a.free(self.q_dx);
        self.a.free(self.q_qo);
        self.a.free(self.q_qe);
        self.a.free(self.proj_out_buf);
        self.a.free(self.ffn_up_buf);
        self.a.free(self.ffn_gate_buf);
        self.a.free(self.mix4k_buf);
        self.a.free(self.v_full_buf);
        self.a.free(self.qkvz_buf);
        self.a.free(self.xn_buf);
        self.a.free(self.x_buf);
        self.a.free(self.kv_v);
        self.a.free(self.kv_k);
        self.a.free(self.gdn_convs);
        self.a.free(self.gdn_states);
        self.a.free(self.cls_bias);
        self.a.free(self.cls_weight);
        for (&self.layers) |*l| l.deinit();
        self.a.free(self.gdn_decays);
        self.a.free(self.gdn_betas);
        if (self.bo_c16_out_b) |*b| b.deinit();
        if (self.bo_c16_out) |*b| b.deinit();
        if (self.bo_c16_9k_b) |*b| b.deinit();
        if (self.bo_c16_9k) |*b| b.deinit();
        if (self.bo_c16_12k) |*b| b.deinit();
        if (self.bo_b16_b) |*b| b.deinit();
        if (self.bo_b16) |*b| b.deinit();
        if (self.mexe_b16) |*m| m.deinit();
        self.tok.deinit();
        self.xf.close();
        self.a.destroy(self);
    }

    /// Hot-reload an NPU-trained `.khead` decision-head checkpoint in `< 5 ms` with zero downtime!
    pub fn reloadHead(self: *KevEngine, path: [*:0]const u8) !void {
        const raw = try readWinFileAll(self.a, path);
        defer self.a.free(raw);
        if (raw.len < @sizeOf(KheadHeader)) return error.TruncatedKhead;
        var hdr: KheadHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr), raw[0..@sizeOf(KheadHeader)]);
        if (!std.mem.eql(u8, &hdr.magic, &KHEAD_MAGIC) or hdr.version != 1) return error.InvalidKheadMagic;
        if (hdr.hidden != HIDDEN or hdr.embd_out != EMBD_OUT) return error.InvalidKheadShape;
        const payload = raw[@sizeOf(KheadHeader)..];
        const w_elems = EMBD_OUT * HIDDEN;
        if (payload.len != (w_elems + EMBD_OUT) * 4) return error.TruncatedKhead;
        if (xfmt.fnv1a64(xfmt.FNV_OFFSET_BASIS, payload) != hdr.checksum) return error.KheadChecksumMismatch;

        @memcpy(std.mem.sliceAsBytes(self.cls_weight), payload[0 .. w_elems * 4]);
        @memcpy(std.mem.sliceAsBytes(self.cls_bias), payload[w_elems * 4 ..]);
        self.temperature = hdr.temperature;

        const pspan = std.mem.span(path);
        const tag_s = std.fmt.bufPrint(&self.head_tag, "khead:step{d}:T{d:.3}({s})", .{
            hdr.steps_trained, hdr.temperature, std.fs.path.basename(pspan),
        }) catch "khead";
        self.head_tag_len = tag_s.len;
        printf("[kev-npu] Hot-reloaded .khead: {s} | val_ce={d:.4} val_brier={d:.4} val_acc={d:.1}% T={d:.4}\n", .{
            pspan, hdr.val_ce, hdr.val_brier, hdr.val_acc * 100.0, hdr.temperature,
        });
    }

    /// Chained NPU `B=16` (`K=2048`) projection for `M = 12288` or `9216`, with CPU VNNI fallback.
    fn runNpuK2k(
        self: *KevEngine,
        bo_w: *const ?hrx.Buffer,
        w_cpu: []const u8,
        exe: *const ?hrx.Executable,
        bo_c: *?hrx.Buffer,
        c_slot_bytes: usize,
        M: usize,
        xs_flat: []const f32,
        in_stride: usize,
        n_tok: usize,
        out_flat: []f32,
        out_stride: usize,
    ) !void {
        const ctx = self.ctx orelse {
            runIronVnniBatch(8, 2048, &self.pool, w_cpu, M, xs_flat, in_stride, 0, n_tok, out_flat, out_stride, 0, false, self.q_qe, self.q_qo, self.q_dx, self.q_bias);
            return;
        };
        const bo_w_val = bo_w.* orelse unreachable;
        const exe_val = exe.* orelse unreachable;
        var bo_c_ptr = &(bo_c.*.?);
        var bo_b16_ptr = &(self.bo_b16.?);
        const n_slots = (n_tok + 15) / 16;
        for (0..n_slots) |s| {
            const t0 = s * 16;
            const nv = @min(16, n_tok - t0);
            fillUnivB16K2kSlot(bo_b16_ptr.ptr + s * B16_SLOT_BYTES, M, xs_flat[t0 * in_stride ..], in_stride, 0, nv);
        }
        try bo_b16_ptr.flushRange(0, n_slots * B16_SLOT_BYTES);
        for (0..n_slots) |s| {
            const refs = [3]hrx.BufferRef{
                bo_w_val.ref(),
                bo_b16_ptr.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES),
                bo_c_ptr.refSlice(s * c_slot_bytes, c_slot_bytes),
            };
            try ctx.recordDispatch(&exe_val, &refs);
            if (s + 1 < n_slots) try ctx.recordBarrier();
        }
        try ctx.synchronize();
        try bo_c_ptr.invalidateRange(0, n_slots * c_slot_bytes);
        for (0..n_slots) |s| {
            const t0 = s * 16;
            const nv = @min(16, n_tok - t0);
            unpackUnivC16Slot(bo_c_ptr.ptr + s * c_slot_bytes, M, out_stride, nv, out_flat[t0 * out_stride ..]);
        }
    }

    /// Chained NPU `B=8` (`M=2048, K=4096`) projection into `out_flat[t, 0..2048]`, with CPU VNNI fallback.
    fn runNpuK4k(
        self: *KevEngine,
        bo_w: *const ?hrx.Buffer,
        w_cpu: []const u8,
        xs_flat: []const f32,
        in_stride: usize,
        k_off: usize,
        n_tok: usize,
        out_flat: []f32,
        out_stride: usize,
        accumulate: bool,
    ) !void {
        const ctx = self.ctx orelse {
            runIronVnniBatch(4, 4096, &self.pool, w_cpu, 2048, xs_flat, in_stride, k_off, n_tok, out_flat, out_stride, 0, accumulate, self.q_qe, self.q_qo, self.q_dx, self.q_bias);
            return;
        };
        const bo_w_val = bo_w.* orelse unreachable;
        const exe_out = self.exe_b16_out orelse unreachable;
        var bo_b16_ptr = &(self.bo_b16.?);
        var bo_c16_out_ptr = &(self.bo_c16_out.?);
        // Process up to PF_B16_SLOTS * 8 = 256 tokens per chained sync
        var base_t: usize = 0;
        while (base_t < n_tok) {
            const chunk_tok = @min(PF_B16_SLOTS * 8, n_tok - base_t);
            const n_slots = (chunk_tok + 7) / 8;
            for (0..n_slots) |s| {
                const t0 = base_t + s * 8;
                const nv = @min(8, base_t + chunk_tok - t0);
                fillUnivB16K4kSlot(bo_b16_ptr.ptr + s * B16_SLOT_BYTES, xs_flat[t0 * in_stride ..], in_stride, k_off, nv);
            }
            try bo_b16_ptr.flushRange(0, n_slots * B16_SLOT_BYTES);
            for (0..n_slots) |s| {
                const refs = [3]hrx.BufferRef{
                    bo_w_val.ref(),
                    bo_b16_ptr.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES),
                    bo_c16_out_ptr.refSlice(s * C16_SLOT_BYTES_OUT, C16_SLOT_BYTES_OUT),
                };
                try ctx.recordDispatch(&exe_out, &refs);
                if (s + 1 < n_slots) try ctx.recordBarrier();
            }
            try ctx.synchronize();
            try bo_c16_out_ptr.invalidateRange(0, n_slots * C16_SLOT_BYTES_OUT);
            for (0..n_slots) |s| {
                const t0 = base_t + s * 8;
                const nv = @min(8, base_t + chunk_tok - t0);
                unpackUnivC16K4kSlot(bo_c16_out_ptr.ptr + s * C16_SLOT_BYTES_OUT, out_stride, nv, out_flat[t0 * out_stride ..], accumulate);
            }
            base_t += chunk_tok;
        }
    }

    fn resetState(self: *KevEngine) void {
        @memset(self.gdn_states, 0.0);
        @memset(self.gdn_convs, 0.0);
    }

    /// Run 32-layer Kev-4B prefill over `tokens[0..n_tok]` starting at `start_pos`.
    /// Returns final `x_buf[0..n_tok * 2560]` (valid until next `prefillChunk` call!).
    fn prefillChunk(self: *KevEngine, tokens: []const u32, start_pos: usize) !void {
        const n_tok = tokens.len;
        if (n_tok == 0 or n_tok > PF_MAX or start_pos + n_tok > MAX_CTX) return error.SequenceTooLong;

        // 1. Gather Q8_0 token embeddings -> x_buf[n_tok, 2560]
        const emb_row_bytes = (HIDDEN / 32) * 34;
        for (tokens, 0..) |tid, t| {
            const cid: usize = if (tid < self.vocab_size) tid else 0;
            dequantQ8RowF32(
                self.token_embd_q8[cid * emb_row_bytes .. (cid + 1) * emb_row_bytes],
                self.x_buf[t * HIDDEN .. (t + 1) * HIDDEN],
            );
        }

        var gdn_idx: usize = 0;
        var full_idx: usize = 0;

        for (&self.layers) |*lw| {
            // --- Pre-Attention RMSNorm (parallel) ---
            const PreNormCtx = struct {
                x: []const f32,
                xn: []f32,
                w: []const f32,
                eps: f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (t0..t1) |t| q4.rmsNorm(c.xn[t * HIDDEN .. (t + 1) * HIDDEN], c.x[t * HIDDEN .. (t + 1) * HIDDEN], c.w, c.eps);
                }
            };
            const pnc = PreNormCtx{ .x = self.x_buf, .xn = self.xn_buf, .w = lw.attn_norm, .eps = self.rms_eps };
            self.pool.parallelForStep(n_tok, 8, PreNormCtx.run, @ptrCast(&pnc));

            if (lw.is_full) {
                // Full-Attn: overlap NPU qkv_2048 with CPU v_2560 (disjoint output buffer v_full_buf!)
                if (self.ctx) |c| {
                    const bo_w_val = lw.bo_qkv_2048.?;
                    const exe_val = self.exe_b16_9k.?;
                    var bo_c_ptr = &(self.bo_c16_9k.?);
                    var bo_b16_ptr = &(self.bo_b16.?);
                    const n_slots = (n_tok + 15) / 16;
                    for (0..n_slots) |s| {
                        const t0 = s * 16;
                        const nv = @min(16, n_tok - t0);
                        fillUnivB16K2kSlot(bo_b16_ptr.ptr + s * B16_SLOT_BYTES, 9216, self.xn_buf[t0 * HIDDEN ..], HIDDEN, 0, nv);
                    }
                    try bo_b16_ptr.flushRange(0, n_slots * B16_SLOT_BYTES);
                    for (0..n_slots) |s| {
                        const refs = [3]hrx.BufferRef{ bo_w_val.ref(), bo_b16_ptr.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES), bo_c_ptr.refSlice(s * C16_SLOT_BYTES_9K, C16_SLOT_BYTES_9K) };
                        try c.recordDispatch(&exe_val, &refs);
                        if (s + 1 < n_slots) try c.recordBarrier();
                    }
                    try c.flush();
                    runIronVnniBatch(8, HIDDEN, &self.pool, lw.v_2560, 1024, self.xn_buf, HIDDEN, 0, n_tok, self.v_full_buf, 1024, 0, false, self.q_qe, self.q_qo, self.q_dx, self.q_bias);
                    try c.synchronize();
                    try bo_c_ptr.invalidateRange(0, n_slots * C16_SLOT_BYTES_9K);
                    for (0..n_slots) |s| {
                        const t0 = s * 16;
                        const nv = @min(16, n_tok - t0);
                        unpackUnivC16Slot(bo_c_ptr.ptr + s * C16_SLOT_BYTES_9K, 9216, 9216, nv, self.qkvz_buf[t0 * 9216 ..]);
                    }
                } else {
                    try self.runNpuK2k(&lw.bo_qkv_2048, lw.qkv_2048, &self.exe_b16_9k, &self.bo_c16_9k, C16_SLOT_BYTES_9K, 9216, self.xn_buf, HIDDEN, n_tok, self.qkvz_buf, 9216);
                    runIronVnniBatch(8, HIDDEN, &self.pool, lw.v_2560, 1024, self.xn_buf, HIDDEN, 0, n_tok, self.v_full_buf, 1024, 0, false, self.q_qe, self.q_qo, self.q_dx, self.q_bias);
                }
                runIronVnniBatch(8, 512, &self.pool, lw.qkv_512, 9216, self.xn_buf, HIDDEN, 2048, n_tok, self.qkvz_buf, 9216, 0, true, self.q_qe, self.q_qo, self.q_dx, self.q_bias);

                const kv_stride = MAX_CTX * 1024;
                const lkk = self.kv_k[full_idx * kv_stride .. (full_idx + 1) * kv_stride];
                const lkv = self.kv_v[full_idx * kv_stride .. (full_idx + 1) * kv_stride];
                const inv_s: f32 = 1.0 / @sqrt(@as(f32, HEAD_DIM));

                // Prepare Q (16x256), Gate (16x256), K (4x256), V (4x256) per token
                for (0..n_tok) |t| {
                    const pos = start_pos + t;
                    const row9k = self.qkvz_buf[t * 9216 .. (t + 1) * 9216];
                    var q_buf: [4096]f32 = undefined;
                    var g_buf: [4096]f32 = undefined;
                    for (0..N_HEADS) |h| {
                        @memcpy(q_buf[h * 256 .. (h + 1) * 256], row9k[h * 512 .. h * 512 + 256]);
                        @memcpy(g_buf[h * 256 .. (h + 1) * 256], row9k[h * 512 + 256 .. (h + 1) * 512]);
                        q4.rmsNorm(q_buf[h * 256 .. (h + 1) * 256], q_buf[h * 256 .. (h + 1) * 256], lw.q_norm, self.rms_eps);
                    }
                    const k_vec = row9k[8192..9216];
                    for (0..N_KV) |h| {
                        q4.rmsNorm(k_vec[h * 256 .. (h + 1) * 256], k_vec[h * 256 .. (h + 1) * 256], lw.k_norm, self.rms_eps);
                    }
                    applyPartialRope(&q_buf, N_HEADS, HEAD_DIM, N_ROT, pos, self.rope_theta);
                    applyPartialRope(k_vec, N_KV, HEAD_DIM, N_ROT, pos, self.rope_theta);
                    @memcpy(lkk[pos * 1024 .. (pos + 1) * 1024], k_vec);
                    @memcpy(lkv[pos * 1024 .. (pos + 1) * 1024], self.v_full_buf[t * 1024 .. (t + 1) * 1024]);

                    // Parallel 16-head causal GQA (`kvh = h >> 2`) + sigmoid gate!
                    const mo_t = self.mix4k_buf[t * 4096 .. (t + 1) * 4096];
                    const seq_len = pos + 1;
                    const AttnCtx = struct {
                        q_p: *const [4096]f32,
                        g_p: *const [4096]f32,
                        lkk_p: []const f32,
                        lkv_p: []const f32,
                        mo_p: []f32,
                        seq_len: usize,
                        inv_s: f32,
                        fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            var sc: [MAX_CTX]f32 = undefined;
                            for (h0..h1) |h| {
                                const kvh = h >> 2;
                                const qh = c.q_p[h * 256 .. (h + 1) * 256];
                                const oh = c.mo_p[h * 256 .. (h + 1) * 256];
                                var max_s: f32 = -std.math.inf(f32);
                                for (0..c.seq_len) |pt| {
                                    const kt = c.lkk_p[pt * 1024 + kvh * 256 .. pt * 1024 + (kvh + 1) * 256];
                                    const s = q4.dotF32(qh, kt) * c.inv_s;
                                    sc[pt] = s;
                                    if (s > max_s) max_s = s;
                                }
                                var sum_e: f32 = 0.0;
                                for (0..c.seq_len) |pt| {
                                    const e = @exp(sc[pt] - max_s);
                                    sc[pt] = e;
                                    sum_e += e;
                                }
                                const inv_se = 1.0 / sum_e;
                                @memset(oh, 0.0);
                                for (0..c.seq_len) |pt| {
                                    const p: V16 = @splat(sc[pt] * inv_se);
                                    const vt = c.lkv_p[pt * 1024 + kvh * 256 .. pt * 1024 + (kvh + 1) * 256];
                                    var i: usize = 0;
                                    while (i < 256) : (i += 16) {
                                        const cv: V16 = oh[i..][0..16].*;
                                        const vv: V16 = vt[i..][0..16].*;
                                        oh[i..][0..16].* = @mulAdd(V16, p, vv, cv);
                                    }
                                }
                                const gh = c.g_p[h * 256 .. (h + 1) * 256];
                                var gi: usize = 0;
                                while (gi < 256) : (gi += 16) {
                                    const ov: V16 = oh[gi..][0..16].*;
                                    const gv: V16 = gh[gi..][0..16].*;
                                    oh[gi..][0..16].* = ov * q4.fastSigmoidV16(gv);
                                }
                            }
                        }
                    };
                    const actx = AttnCtx{
                        .q_p = &q_buf,
                        .g_p = &g_buf,
                        .lkk_p = lkk,
                        .lkv_p = lkv,
                        .mo_p = mo_t,
                        .seq_len = seq_len,
                        .inv_s = inv_s,
                    };
                    self.pool.parallelForStep(N_HEADS, 1, AttnCtx.run, @ptrCast(&actx));
                }
                full_idx += 1;
            } else {
                // GDN Linear Attention: overlap NPU qkv_2048 with parallel BaCtx (betas/decays)!
                const BaCtx = struct {
                    xn: []const f32,
                    ssm_ba: []const f32,
                    ssm_a: []const f32,
                    ssm_dt: []const f32,
                    betas: []f32,
                    decays: []f32,
                    n_tok: usize,
                    fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (h0..h1) |h| {
                            const ba_b = c.ssm_ba[h * HIDDEN .. (h + 1) * HIDDEN];
                            const ba_a = c.ssm_ba[(32 + h) * HIDDEN .. (33 + h) * HIDDEN];
                            const s_a = c.ssm_a[h];
                            const s_dt = c.ssm_dt[h];
                            for (0..c.n_tok) |t| {
                                const xnt = c.xn[t * HIDDEN .. (t + 1) * HIDDEN];
                                c.betas[t * 32 + h] = sigmoid(q4.dotF32(ba_b, xnt));
                                c.decays[t * 32 + h] = @exp(s_a * softplus(q4.dotF32(ba_a, xnt) + s_dt));
                            }
                        }
                    }
                };
                const bctx = BaCtx{
                    .xn = self.xn_buf,
                    .ssm_ba = lw.ssm_ba,
                    .ssm_a = lw.ssm_a,
                    .ssm_dt = lw.ssm_dt,
                    .betas = self.gdn_betas,
                    .decays = self.gdn_decays,
                    .n_tok = n_tok,
                };
                if (self.ctx) |c| {
                    const bo_w_val = lw.bo_qkv_2048.?;
                    const exe_val = self.exe_b16_12k.?;
                    var bo_c_ptr = &(self.bo_c16_12k.?);
                    var bo_b16_ptr = &(self.bo_b16.?);
                    const n_slots = (n_tok + 15) / 16;
                    for (0..n_slots) |s| {
                        const t0 = s * 16;
                        const nv = @min(16, n_tok - t0);
                        fillUnivB16K2kSlot(bo_b16_ptr.ptr + s * B16_SLOT_BYTES, 12288, self.xn_buf[t0 * HIDDEN ..], HIDDEN, 0, nv);
                    }
                    try bo_b16_ptr.flushRange(0, n_slots * B16_SLOT_BYTES);
                    for (0..n_slots) |s| {
                        const refs = [3]hrx.BufferRef{ bo_w_val.ref(), bo_b16_ptr.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES), bo_c_ptr.refSlice(s * C16_SLOT_BYTES_12K, C16_SLOT_BYTES_12K) };
                        try c.recordDispatch(&exe_val, &refs);
                        if (s + 1 < n_slots) try c.recordBarrier();
                    }
                    try c.flush();
                    self.pool.parallelForStep(32, 1, BaCtx.run, @ptrCast(&bctx));
                    try c.synchronize();
                    try bo_c_ptr.invalidateRange(0, n_slots * C16_SLOT_BYTES_12K);
                    for (0..n_slots) |s| {
                        const t0 = s * 16;
                        const nv = @min(16, n_tok - t0);
                        unpackUnivC16Slot(bo_c_ptr.ptr + s * C16_SLOT_BYTES_12K, 12288, 12288, nv, self.qkvz_buf[t0 * 12288 ..]);
                    }
                } else {
                    try self.runNpuK2k(&lw.bo_qkv_2048, lw.qkv_2048, &self.exe_b16_12k, &self.bo_c16_12k, C16_SLOT_BYTES_12K, 12288, self.xn_buf, HIDDEN, n_tok, self.qkvz_buf, 12288);
                    self.pool.parallelForStep(32, 1, BaCtx.run, @ptrCast(&bctx));
                }
                runIronVnniBatch(8, 512, &self.pool, lw.qkv_512, 12288, self.xn_buf, HIDDEN, 2048, n_tok, self.qkvz_buf, 12288, 0, true, self.q_qe, self.q_qo, self.q_dx, self.q_bias);

                const chist = self.gdn_convs[gdn_idx * 3 * 8192 .. (gdn_idx + 1) * 3 * 8192];
                const st = self.gdn_states[gdn_idx * 32 * 128 * 128 .. (gdn_idx + 1) * 32 * 128 * 128];
                const inv_sq128: f32 = 1.0 / @sqrt(@as(f32, 128.0));

                const ConvCtx = struct {
                    qkvz: []f32,
                    chist: []f32,
                    cw: []const f32,
                    n_tok: usize,
                    fn run(blk0: usize, blk1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (blk0..blk1) |blk| {
                            const c_start = blk * 512;
                            const c_end = c_start + 512;
                            for (0..c.n_tok) |t| {
                                const qkvz_t = c.qkvz[t * 12288 .. (t + 1) * 12288];
                                var c_i = c_start;
                                while (c_i < c_end) : (c_i += 16) {
                                    var acc_arr: [16]f32 = undefined;
                                    inline for (0..16) |k| {
                                        const ch = c_i + k;
                                        const h0 = c.chist[ch];
                                        const h1 = c.chist[8192 + ch];
                                        const h2 = c.chist[2 * 8192 + ch];
                                        const x0 = qkvz_t[ch];
                                        const w = c.cw[ch * 4 .. ch * 4 + 4];
                                        acc_arr[k] = h0 * w[0] + h1 * w[1] + h2 * w[2] + x0 * w[3];
                                        c.chist[ch] = h1;
                                        c.chist[8192 + ch] = h2;
                                        c.chist[2 * 8192 + ch] = x0;
                                    }
                                    const av16: V16 = acc_arr;
                                    qkvz_t[c_i..][0..16].* = av16 * q4.fastSigmoidV16(av16);
                                }
                            }
                        }
                    }
                };
                const cctx = ConvCtx{ .qkvz = self.qkvz_buf, .chist = chist, .cw = lw.ssm_conv_w, .n_tok = n_tok };
                self.pool.parallelForStep(16, 1, ConvCtx.run, @ptrCast(&cctx));

                const QkNormCtx = struct {
                    qkvz: []f32,
                    eps: f32,
                    inv_sq128: f32,
                    fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (t0..t1) |t| {
                            const qkvz_t = c.qkvz[t * 12288 .. (t + 1) * 12288];
                            for (0..16) |h| {
                                const qh = qkvz_t[h * 128 .. (h + 1) * 128];
                                const kh = qkvz_t[2048 + h * 128 .. 2048 + (h + 1) * 128];
                                l2NormInPlace(qh, c.eps);
                                l2NormInPlace(kh, c.eps);
                                for (qh) |*v| v.* *= c.inv_sq128;
                            }
                        }
                    }
                };
                const qkctx = QkNormCtx{ .qkvz = self.qkvz_buf, .eps = self.rms_eps, .inv_sq128 = inv_sq128 };
                self.pool.parallelForStep(n_tok, 8, QkNormCtx.run, @ptrCast(&qkctx));

                const GdnAllCtx = struct {
                    qkvz: []const f32,
                    st_p: []f32,
                    mo_all: []f32,
                    betas: []const f32,
                    decays: []const f32,
                    snorm_p: []const f32,
                    eps_p: f32,
                    n_tok: usize,
                    fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        var q_blk: [32][128]f32 = undefined;
                        var k_blk: [32][128]f32 = undefined;
                        var v_blk: [32][128]f32 = undefined;
                        var o_blk: [32][128]f32 = undefined;
                        var d_blk: [32]f32 = undefined;
                        var b_blk: [32]f32 = undefined;
                        for (h0..h1) |h| {
                            const qkh = h & 15;
                            const Sh = c.st_p[h * 128 * 128 .. (h + 1) * 128 * 128];
                            var t0: usize = 0;
                            while (t0 < c.n_tok) {
                                const clen = @min(32, c.n_tok - t0);
                                for (0..clen) |j| {
                                    const t = t0 + j;
                                    const qkvz_t = c.qkvz[t * 12288 .. (t + 1) * 12288];
                                    @memcpy(&q_blk[j], qkvz_t[qkh * 128 .. (qkh + 1) * 128]);
                                    @memcpy(&k_blk[j], qkvz_t[2048 + qkh * 128 .. 2048 + (qkh + 1) * 128]);
                                    @memcpy(&v_blk[j], qkvz_t[4096 + h * 128 .. 4096 + (h + 1) * 128]);
                                    d_blk[j] = c.decays[t * 32 + h];
                                    b_blk[j] = c.betas[t * 32 + h];
                                }
                                q4.gdnChunkwise32(Sh, q_blk[0..clen], k_blk[0..clen], v_blk[0..clen], d_blk[0..clen], b_blk[0..clen], o_blk[0..clen]);
                                for (0..clen) |j| {
                                    const t = t0 + j;
                                    const qkvz_t = c.qkvz[t * 12288 .. (t + 1) * 12288];
                                    const zh = qkvz_t[8192 + h * 128 .. 8192 + (h + 1) * 128];
                                    const oh = c.mo_all[t * 4096 + h * 128 .. t * 4096 + (h + 1) * 128];
                                    q4.rmsNorm(oh, &o_blk[j], c.snorm_p, c.eps_p);
                                    var zi: usize = 0;
                                    while (zi < 128) : (zi += 16) {
                                        const ov: V16 = oh[zi..][0..16].*;
                                        const zv: V16 = zh[zi..][0..16].*;
                                        oh[zi..][0..16].* = ov * (zv * q4.fastSigmoidV16(zv));
                                    }
                                }
                                t0 += clen;
                            }
                        }
                    }
                };
                const gctx = GdnAllCtx{
                    .qkvz = self.qkvz_buf,
                    .st_p = st,
                    .mo_all = self.mix4k_buf,
                    .betas = self.gdn_betas,
                    .decays = self.gdn_decays,
                    .snorm_p = lw.ssm_norm,
                    .eps_p = self.rms_eps,
                    .n_tok = n_tok,
                };
                self.pool.parallelForStep(32, 1, GdnAllCtx.run, @ptrCast(&gctx));
                gdn_idx += 1;
            }

            // --- Attention Output Projection (`4096 -> 2560`): overlap NPU M[0..2048] with CPU M[2048..2560] ---
            if (self.ctx != null and n_tok <= PF_B16_SLOTS * 8) {
                const c = self.ctx.?;
                const bo_w_val = lw.bo_out_2048.?;
                const exe_out = self.exe_b16_out.?;
                var bo_b16_ptr = &(self.bo_b16.?);
                var bo_c16_out_ptr = &(self.bo_c16_out.?);
                const n_slots = (n_tok + 7) / 8;
                for (0..n_slots) |s| {
                    const t0 = s * 8;
                    const nv = @min(8, n_tok - t0);
                    fillUnivB16K4kSlot(bo_b16_ptr.ptr + s * B16_SLOT_BYTES, self.mix4k_buf[t0 * 4096 ..], 4096, 0, nv);
                }
                try bo_b16_ptr.flushRange(0, n_slots * B16_SLOT_BYTES);
                for (0..n_slots) |s| {
                    const refs = [3]hrx.BufferRef{ bo_w_val.ref(), bo_b16_ptr.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES), bo_c16_out_ptr.refSlice(s * C16_SLOT_BYTES_OUT, C16_SLOT_BYTES_OUT) };
                    try c.recordDispatch(&exe_out, &refs);
                    if (s + 1 < n_slots) try c.recordBarrier();
                }
                try c.flush();
                runIronVnniBatch(4, 4096, &self.pool, lw.out_512, 512, self.mix4k_buf, 4096, 0, n_tok, self.proj_out_buf, HIDDEN, 2048, false, self.q_qe, self.q_qo, self.q_dx, self.q_bias);
                try c.synchronize();
                try bo_c16_out_ptr.invalidateRange(0, n_slots * C16_SLOT_BYTES_OUT);
                for (0..n_slots) |s| {
                    const t0 = s * 8;
                    const nv = @min(8, n_tok - t0);
                    unpackUnivC16Slot(bo_c16_out_ptr.ptr + s * C16_SLOT_BYTES_OUT, 2048, HIDDEN, nv, self.proj_out_buf[t0 * HIDDEN ..]);
                }
            } else {
                try self.runNpuK4k(&lw.bo_out_2048, lw.out_2048, self.mix4k_buf, 4096, 0, n_tok, self.proj_out_buf, HIDDEN, false);
                runIronVnniBatch(4, 4096, &self.pool, lw.out_512, 512, self.mix4k_buf, 4096, 0, n_tok, self.proj_out_buf, HIDDEN, 2048, false, self.q_qe, self.q_qo, self.q_dx, self.q_bias);
            }

            // Residual add + Post-Attention RMSNorm (parallel)
            const PostNormCtx = struct {
                x: []f32,
                pt: []const f32,
                xn: []f32,
                w: []const f32,
                eps: f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (t0..t1) |t| {
                        const xt = c.x[t * HIDDEN .. (t + 1) * HIDDEN];
                        const p = c.pt[t * HIDDEN .. (t + 1) * HIDDEN];
                        var i: usize = 0;
                        while (i < HIDDEN) : (i += 16) {
                            const xv: V16 = xt[i..][0..16].*;
                            const pv: V16 = p[i..][0..16].*;
                            xt[i..][0..16].* = xv + pv;
                        }
                        q4.rmsNorm(c.xn[t * HIDDEN .. (t + 1) * HIDDEN], xt, c.w, c.eps);
                    }
                }
            };
            const pnc2 = PostNormCtx{ .x = self.x_buf, .pt = self.proj_out_buf, .xn = self.xn_buf, .w = lw.post_norm, .eps = self.rms_eps };
            self.pool.parallelForStep(n_tok, 8, PostNormCtx.run, @ptrCast(&pnc2));

            // --- Dense FFN: Gate(9216x2560) & Up(9216x2560) packed ONCE, dispatched together on NPU ---
            if (self.ctx) |c| {
                const exe_val = self.exe_b16_9k.?;
                var bo_b16_ptr = &(self.bo_b16.?);
                var bo_cg = &(self.bo_c16_9k.?);
                var bo_cu = &(self.bo_c16_9k_b.?);
                const n_slots = (n_tok + 15) / 16;
                for (0..n_slots) |s| {
                    const t0 = s * 16;
                    const nv = @min(16, n_tok - t0);
                    fillUnivB16K2kSlot(bo_b16_ptr.ptr + s * B16_SLOT_BYTES, FFN_DIM, self.xn_buf[t0 * HIDDEN ..], HIDDEN, 0, nv);
                }
                try bo_b16_ptr.flushRange(0, n_slots * B16_SLOT_BYTES);
                for (0..n_slots) |s| {
                    const rg = [3]hrx.BufferRef{ lw.bo_gate_2048.?.ref(), bo_b16_ptr.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES), bo_cg.refSlice(s * C16_SLOT_BYTES_9K, C16_SLOT_BYTES_9K) };
                    try c.recordDispatch(&exe_val, &rg);
                    try c.recordBarrier();
                    const ru = [3]hrx.BufferRef{ lw.bo_up_2048.?.ref(), bo_b16_ptr.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES), bo_cu.refSlice(s * C16_SLOT_BYTES_9K, C16_SLOT_BYTES_9K) };
                    try c.recordDispatch(&exe_val, &ru);
                    if (s + 1 < n_slots) try c.recordBarrier();
                }
                try c.flush();
                try c.synchronize();
                try bo_cg.invalidateRange(0, n_slots * C16_SLOT_BYTES_9K);
                try bo_cu.invalidateRange(0, n_slots * C16_SLOT_BYTES_9K);
                for (0..n_slots) |s| {
                    const t0 = s * 16;
                    const nv = @min(16, n_tok - t0);
                    unpackUnivC16Slot(bo_cg.ptr + s * C16_SLOT_BYTES_9K, FFN_DIM, FFN_DIM, nv, self.ffn_gate_buf[t0 * FFN_DIM ..]);
                    unpackUnivC16Slot(bo_cu.ptr + s * C16_SLOT_BYTES_9K, FFN_DIM, FFN_DIM, nv, self.ffn_up_buf[t0 * FFN_DIM ..]);
                }
            } else {
                try self.runNpuK2k(&lw.bo_gate_2048, lw.gate_2048, &self.exe_b16_9k, &self.bo_c16_9k, C16_SLOT_BYTES_9K, FFN_DIM, self.xn_buf, HIDDEN, n_tok, self.ffn_gate_buf, FFN_DIM);
                try self.runNpuK2k(&lw.bo_up_2048, lw.up_2048, &self.exe_b16_9k, &self.bo_c16_9k, C16_SLOT_BYTES_9K, FFN_DIM, self.xn_buf, HIDDEN, n_tok, self.ffn_up_buf, FFN_DIM);
            }
            runIronVnniBatch(8, 512, &self.pool, lw.gate_512, FFN_DIM, self.xn_buf, HIDDEN, 2048, n_tok, self.ffn_gate_buf, FFN_DIM, 0, true, self.q_qe, self.q_qo, self.q_dx, self.q_bias);
            runIronVnniBatch(8, 512, &self.pool, lw.up_512, FFN_DIM, self.xn_buf, HIDDEN, 2048, n_tok, self.ffn_up_buf, FFN_DIM, 0, true, self.q_qe, self.q_qo, self.q_dx, self.q_bias);

            // SwiGLU in-place into ffn_gate_buf (parallel)
            const SwigluCtx = struct {
                g: []f32,
                u: []const f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (t0..t1) |t| q4.swiglu(c.g[t * FFN_DIM .. (t + 1) * FFN_DIM], c.g[t * FFN_DIM .. (t + 1) * FFN_DIM], c.u[t * FFN_DIM .. (t + 1) * FFN_DIM]);
                }
            };
            const sg_ctx = SwigluCtx{ .g = self.ffn_gate_buf, .u = self.ffn_up_buf };
            self.pool.parallelForStep(n_tok, 4, SwigluCtx.run, @ptrCast(&sg_ctx));

            // --- FFN Down (`9216 -> 2560`): K[0..4096]+K[4096..8192] on NPU, K[8192..9216] + M[2048..2560] on Zen5 VNNI ---
            if (self.ctx != null and n_tok <= PF_B16_SLOTS * 8) {
                const c = self.ctx.?;
                const exe_out = self.exe_b16_out.?;
                var bo_b0 = &(self.bo_b16.?);
                var bo_b1 = &(self.bo_b16_b.?);
                var bo_c0 = &(self.bo_c16_out.?);
                var bo_c1 = &(self.bo_c16_out_b.?);
                const n_slots = (n_tok + 7) / 8;
                for (0..n_slots) |s| {
                    const t0 = s * 8;
                    const nv = @min(8, n_tok - t0);
                    fillUnivB16K4kSlot(bo_b0.ptr + s * B16_SLOT_BYTES, self.ffn_gate_buf[t0 * FFN_DIM ..], FFN_DIM, 0, nv);
                    fillUnivB16K4kSlot(bo_b1.ptr + s * B16_SLOT_BYTES, self.ffn_gate_buf[t0 * FFN_DIM ..], FFN_DIM, 4096, nv);
                }
                try bo_b0.flushRange(0, n_slots * B16_SLOT_BYTES);
                try bo_b1.flushRange(0, n_slots * B16_SLOT_BYTES);
                for (0..n_slots) |s| {
                    const r0 = [3]hrx.BufferRef{ lw.bo_down_k0.?.ref(), bo_b0.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES), bo_c0.refSlice(s * C16_SLOT_BYTES_OUT, C16_SLOT_BYTES_OUT) };
                    try c.recordDispatch(&exe_out, &r0);
                    try c.recordBarrier();
                    const r1 = [3]hrx.BufferRef{ lw.bo_down_k1.?.ref(), bo_b1.refSlice(s * B16_SLOT_BYTES, B16_SLOT_BYTES), bo_c1.refSlice(s * C16_SLOT_BYTES_OUT, C16_SLOT_BYTES_OUT) };
                    try c.recordDispatch(&exe_out, &r1);
                    if (s + 1 < n_slots) try c.recordBarrier();
                }
                try c.flush();
                // Overlap CPU M[2048..2560] while NPU runs K[0..8192]!
                runIronVnniBatch(4, FFN_DIM, &self.pool, lw.down_m512, 512, self.ffn_gate_buf, FFN_DIM, 0, n_tok, self.proj_out_buf, HIDDEN, 2048, false, self.q_qe, self.q_qo, self.q_dx, self.q_bias);
                try c.synchronize();
                try bo_c0.invalidateRange(0, n_slots * C16_SLOT_BYTES_OUT);
                try bo_c1.invalidateRange(0, n_slots * C16_SLOT_BYTES_OUT);
                for (0..n_slots) |s| {
                    const t0 = s * 8;
                    const nv = @min(8, n_tok - t0);
                    unpackUnivC16Slot(bo_c0.ptr + s * C16_SLOT_BYTES_OUT, 2048, HIDDEN, nv, self.proj_out_buf[t0 * HIDDEN ..]);
                    // Accumulate K[4096..8192] into proj_out_buf[0..2048]
                    const src1 = bo_c1.ptr + s * C16_SLOT_BYTES_OUT;
                    const dst1 = self.proj_out_buf[t0 * HIDDEN ..];
                    const n_col_blk = 2048 / 8;
                    for (0..nv) |r| {
                        const dst_r = dst1[r * HIDDEN ..];
                        for (0..n_col_blk) |cb| {
                            const off = (cb * 8 + r) * 8;
                            const s_p: [*]const u16 = @ptrCast(@alignCast(src1 + off * 2));
                            for (0..8) |cc| dst_r[cb * 8 + cc] += @bitCast(@as(u32, s_p[cc]) << 16);
                        }
                    }
                }
                runIronVnniBatch(4, 1024, &self.pool, lw.down_k2, 2048, self.ffn_gate_buf, FFN_DIM, 8192, n_tok, self.proj_out_buf, HIDDEN, 0, true, self.q_qe, self.q_qo, self.q_dx, self.q_bias);
            } else {
                try self.runNpuK4k(&lw.bo_down_k0, lw.down_k0, self.ffn_gate_buf, FFN_DIM, 0, n_tok, self.proj_out_buf, HIDDEN, false);
                try self.runNpuK4k(&lw.bo_down_k1, lw.down_k1, self.ffn_gate_buf, FFN_DIM, 4096, n_tok, self.proj_out_buf, HIDDEN, true);
                runIronVnniBatch(4, 1024, &self.pool, lw.down_k2, 2048, self.ffn_gate_buf, FFN_DIM, 8192, n_tok, self.proj_out_buf, HIDDEN, 0, true, self.q_qe, self.q_qo, self.q_dx, self.q_bias);
                runIronVnniBatch(4, FFN_DIM, &self.pool, lw.down_m512, 512, self.ffn_gate_buf, FFN_DIM, 0, n_tok, self.proj_out_buf, HIDDEN, 2048, false, self.q_qe, self.q_qo, self.q_dx, self.q_bias);
            }

            // Final FFN residual add (parallel)
            const ResCtx = struct {
                x: []f32,
                pt: []const f32,
                fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (t0..t1) |t| {
                        const xt = c.x[t * HIDDEN .. (t + 1) * HIDDEN];
                        const p = c.pt[t * HIDDEN .. (t + 1) * HIDDEN];
                        var i: usize = 0;
                        while (i < HIDDEN) : (i += 16) {
                            const xv: V16 = xt[i..][0..16].*;
                            const pv: V16 = p[i..][0..16].*;
                            xt[i..][0..16].* = xv + pv;
                        }
                    }
                }
            };
            const rctx = ResCtx{ .x = self.x_buf, .pt = self.proj_out_buf };
            self.pool.parallelForStep(n_tok, 8, ResCtx.run, @ptrCast(&rctx));
        }
    }

    fn prefillLong(self: *KevEngine, tokens: []const u32, start_pos: usize, want_positions: []const usize, out_normed_h: [][HIDDEN]f32) !void {
        if (start_pos + tokens.len > MAX_CTX) return error.SequenceTooLong;
        var done: usize = 0;
        while (done < tokens.len) {
            const n = @min(PF_MAX, tokens.len - done);
            try self.prefillChunk(tokens[done .. done + n], start_pos + done);
            for (want_positions, 0..) |wp, idx| {
                if (wp >= done and wp < done + n) {
                    const local = wp - done;
                    q4.rmsNorm(&out_normed_h[idx], self.x_buf[local * HIDDEN .. (local + 1) * HIDDEN], self.output_norm, self.rms_eps);
                }
            }
            done += n;
        }
    }

    fn restoreActivePrefixState(self: *KevEngine) void {
        if (self.prefix_cache.max_slots == 0) return;
        const sl = &self.prefix_cache.slots[self.active_cache_slot];
        if (!sl.valid) return;
        const plen = sl.tokens.items.len;
        @memcpy(self.gdn_states, sl.gdn_states);
        @memcpy(self.gdn_convs, sl.gdn_convs);
        for (0..N_FULL) |fi| {
            @memcpy(self.kv_k[fi * MAX_CTX * 1024 ..][0 .. plen * 1024], sl.kv_k[fi * plen * 1024 .. (fi + 1) * plen * 1024]);
            @memcpy(self.kv_v[fi * MAX_CTX * 1024 ..][0 .. plen * 1024], sl.kv_v[fi * plen * 1024 .. (fi + 1) * plen * 1024]);
        }
    }

    /// Ensure prefix tokens (`<|fim_prefix|> + state + <|fim_middle|>`) are cached in `KevPrefixCache` (GDN + KV).
    fn ensureStatePrefix(self: *KevEngine, prefix_ids: []const u32) !bool {
        if (prefix_ids.len > MAX_CTX) return error.SequenceTooLong;
        if (self.prefix_cache.findExact(prefix_ids)) |idx| {
            var sl = &self.prefix_cache.slots[idx];
            self.prefix_cache.clock += 1;
            sl.last_tick = self.prefix_cache.clock;
            sl.hits += 1;
            self.active_cache_slot = idx;
            return true;
        }
        self.resetState();
        var dummy: [0][HIDDEN]f32 = .{};
        try self.prefillLong(prefix_ids, 0, &.{}, &dummy);
        try self.prefix_cache.saveSlot(self.a, prefix_ids, self.gdn_states, self.gdn_convs, self.kv_k, self.kv_v);
        self.active_cache_slot = self.prefix_cache.findExact(prefix_ids) orelse 0;
        return false;
    }

    /// Project a post-`output_norm` `2560`-d hidden vector through `cls.output` -> `512`-d embedding.
    fn projectCls(self: *const KevEngine, h_norm: *const [HIDDEN]f32, out512: *[EMBD_OUT]f32) void {
        for (0..EMBD_OUT) |o| {
            out512[o] = q4.dotF32(self.cls_weight[o * HIDDEN .. (o + 1) * HIDDEN], h_norm) + self.cls_bias[o];
        }
    }

    /// Encode question suffix tokens and return exact relative marker indices + pointer index.
    fn encodeQuestionSuffix(
        self: *const KevEngine,
        a: std.mem.Allocator,
        q: *const QuestionSpec,
        suffix_out: *std.ArrayList(u32),
        markers_out: *std.ArrayList(usize),
    ) !void {
        suffix_out.clearRetainingCapacity();
        markers_out.clearRetainingCapacity();
        try self.tok.encodeText(q.instructions, suffix_out);
        for (q.options) |opt| {
            try suffix_out.append(a, self.tok_box_start);
            switch (q.qtype) {
                .score => {
                    if (opt.desc) |d| {
                        if (d.len > 0) try self.tok.encodeText(d, suffix_out);
                    }
                },
                .choice => {
                    try self.tok.encodeText(opt.key, suffix_out);
                    if (opt.desc) |d| {
                        if (d.len > 0) {
                            try self.tok.encodeText(": ", suffix_out);
                            try self.tok.encodeText(d, suffix_out);
                        }
                    }
                },
                .noul => {
                    const lbl = if (std.mem.eql(u8, opt.key, "true")) "yes" else "no";
                    try self.tok.encodeText(lbl, suffix_out);
                    if (opt.desc) |d| {
                        if (d.len > 0) {
                            try self.tok.encodeText(": ", suffix_out);
                            try self.tok.encodeText(d, suffix_out);
                        }
                    }
                },
            }
            const mpos = suffix_out.items.len;
            try suffix_out.append(a, self.tok_box_end);
            try markers_out.append(a, mpos);
        }
        try suffix_out.append(a, self.tok_fim_suffix);
    }

    pub const QuestionEvalResult = struct {
        probs: []f64,
        raw_scores: []f32,
        input_tokens: usize,
        cached_hit: bool,
        elapsed_ms: f64,
    };

    /// Evaluate a full `/v1/systemone` request on XDNA 2 NPU and return exact JSON response string!
    pub fn evaluateSystemOneJson(self: *KevEngine, a: std.mem.Allocator, body: []const u8, model_name: []const u8) !struct { json: []u8, total_tokens: usize, cached_tokens: usize, elapsed_ms: f64, cache_hit: bool } {
        const t0 = nowUs(self.freq);
        var req = try parseSystemOneRequest(a, body);
        defer req.deinit(a);

        // 1. Build & prefill shared state prefix ONCE across all questions!
        var prefix_ids: std.ArrayList(u32) = .empty;
        defer prefix_ids.deinit(a);
        try prefix_ids.append(a, self.tok_fim_prefix);
        try self.tok.encodeText(req.state_text, &prefix_ids);
        try prefix_ids.append(a, self.tok_fim_middle);
        if (prefix_ids.items.len >= MAX_CTX) return error.SequenceTooLong;

        const cache_hit = try self.ensureStatePrefix(prefix_ids.items);
        var total_input_tokens: usize = 0;

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.appendSlice(a, "{\"model\":\"");
        try out.appendSlice(a, model_name);
        try out.appendSlice(a, "\",\"answers\":{");

        var suffix_ids: std.ArrayList(u32) = .empty;
        defer suffix_ids.deinit(a);
        var markers: std.ArrayList(usize) = .empty;
        defer markers.deinit(a);

        for (req.questions, 0..) |*q, qi| {
            if (qi > 0) try out.append(a, ',');

            // Restore state snapshot (GDN + KV) before each question's suffix
            self.restoreActivePrefixState();

            try self.encodeQuestionSuffix(a, q, &suffix_ids, &markers);
            const n_opt = q.options.len;
            const total_q_toks = prefix_ids.items.len + suffix_ids.items.len;
            if (total_q_toks > MAX_CTX) return error.SequenceTooLong;
            total_input_tokens += total_q_toks;

            // Collect relative positions [marker_0 .. marker_{n_opt-1}, pointer]
            var want_pos = try a.alloc(usize, n_opt + 1);
            defer a.free(want_pos);
            for (0..n_opt) |i| want_pos[i] = markers.items[i];
            want_pos[n_opt] = suffix_ids.items.len - 1;

            const h_vecs = try a.alloc([HIDDEN]f32, n_opt + 1);
            defer a.free(h_vecs);
            try self.prefillLong(suffix_ids.items, prefix_ids.items.len, want_pos, h_vecs);

            // Project through cls.output (512-d) and compute exact Kev-4B Pointer-Dot scores!
            var eq: [EMBD_OUT]f32 = undefined;
            self.projectCls(&h_vecs[n_opt], &eq);

            const scores = try a.alloc(f32, n_opt);
            defer a.free(scores);
            const probs = try a.alloc(f64, n_opt);
            defer a.free(probs);
            var max_s: f32 = -std.math.inf(f32);
            for (0..n_opt) |k| {
                var eo: [EMBD_OUT]f32 = undefined;
                self.projectCls(&h_vecs[k], &eo);
                const s = q4.dotF32(eq[0..POINTER_DIM], eo[POINTER_DIM..EMBD_OUT]) * INV_SQRT_POINTER;
                scores[k] = s;
                if (s > max_s) max_s = s;
            }
            const inv_t: f64 = 1.0 / @as(f64, self.temperature);
            var sum_e: f64 = 0.0;
            for (0..n_opt) |k| {
                const e = @exp(@as(f64, scores[k] - max_s) * inv_t);
                probs[k] = e;
                sum_e += e;
            }
            for (0..n_opt) |k| probs[k] /= sum_e;

            // Format exact `/v1/systemone` answer object
            try appendJsonStr(a, &out, q.id);
            try out.append(a, ':');
            switch (q.qtype) {
                .noul => {
                    var p_true: f64 = 0.5;
                    for (q.options, 0..) |o, k| {
                        if (std.mem.eql(u8, o.key, "true")) p_true = probs[k];
                    }
                    var buf: [128]u8 = undefined;
                    const s = std.fmt.bufPrint(&buf, "{{\"type\":\"noul\",\"noul\":{d:.12}}}", .{p_true}) catch unreachable;
                    try out.appendSlice(a, s);
                },
                .choice => {
                    var best: usize = 0;
                    for (1..n_opt) |k| {
                        if (probs[k] > probs[best]) best = k;
                    }
                    try out.appendSlice(a, "{\"type\":\"choice\",\"choice\":");
                    try appendJsonStr(a, &out, q.options[best].key);
                    try out.appendSlice(a, ",\"probabilities\":{");
                    for (q.options, 0..) |o, k| {
                        if (k > 0) try out.append(a, ',');
                        try appendJsonStr(a, &out, o.key);
                        var pb: [48]u8 = undefined;
                        const ps = std.fmt.bufPrint(&pb, ":{d:.12}", .{probs[k]}) catch unreachable;
                        try out.appendSlice(a, ps);
                    }
                    var cb: [64]u8 = undefined;
                    const cs = std.fmt.bufPrint(&cb, "}},\"confidence\":{d:.12}}}", .{confidenceChoice(probs)}) catch unreachable;
                    try out.appendSlice(a, cs);
                },
                .score => {
                    var expected: f64 = 0.0;
                    for (0..n_opt) |k| expected += @as(f64, @floatFromInt(k)) * probs[k];
                    var sb: [96]u8 = undefined;
                    const ss = std.fmt.bufPrint(&sb, "{{\"type\":\"score\",\"score\":{d:.12},\"legend\":{{", .{expected}) catch unreachable;
                    try out.appendSlice(a, ss);
                    for (q.options, 0..) |o, k| {
                        if (k > 0) try out.append(a, ',');
                        try appendJsonStr(a, &out, o.key);
                        try out.append(a, ':');
                        try appendJsonStr(a, &out, o.desc orelse "");
                    }
                    try out.appendSlice(a, "},\"probabilities\":{");
                    for (q.options, 0..) |o, k| {
                        if (k > 0) try out.append(a, ',');
                        try appendJsonStr(a, &out, o.key);
                        var pb: [48]u8 = undefined;
                        const ps = std.fmt.bufPrint(&pb, ":{d:.12}", .{probs[k]}) catch unreachable;
                        try out.appendSlice(a, ps);
                    }
                    var cb: [64]u8 = undefined;
                    const cs = std.fmt.bufPrint(&cb, "}},\"confidence\":{d:.12}}}", .{confidenceScore(probs)}) catch unreachable;
                    try out.appendSlice(a, cs);
                },
            }
        }

        const dt_ms = (nowUs(self.freq) - t0) / 1000.0;
        var ub: [128]u8 = undefined;
        const us = std.fmt.bufPrint(&ub, "}},\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}}}}", .{total_input_tokens}) catch unreachable;
        try out.appendSlice(a, us);
        return .{
            .json = try out.toOwnedSlice(a),
            .total_tokens = total_input_tokens,
            .cached_tokens = if (cache_hit) prefix_ids.items.len else 0,
            .elapsed_ms = dt_ms,
            .cache_hit = cache_hit,
        };
    }
};

fn appendJsonStr(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(a, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            else => {
                if (ch < 0x20) {
                    var ub: [6]u8 = undefined;
                    const us = std.fmt.bufPrint(&ub, "\\u{x:0>4}", .{ch}) catch unreachable;
                    try out.appendSlice(a, us);
                } else {
                    try out.append(a, ch);
                }
            },
        }
    }
    try out.append(a, '"');
}

/// CLI helper: Extract frozen `Kev-4B` post-`output_norm` `2560`-d hidden states from a JSONL
/// dataset into a compact `.kfeat` binary.
///
/// Each JSONL line schema:
///   {"state": {...}, "instructions": "...", "type": "choice"|"noul"|"score",
///    "criteria": {...}|[...], "label_idx": 0, "is_val": false, "weight": 1.0}
pub fn runExtractKevFeatures(
    a: std.mem.Allocator,
    ctx: ?*const hrx.Context,
    freq: i64,
    b16_dir: []const u8,
    xdna_path: [*:0]const u8,
    jsonl_path: [*:0]const u8,
    out_kfeat_path: [*:0]const u8,
) !void {
    const t0 = nowUs(freq);
    const eng = try KevEngine.init(a, ctx, freq, b16_dir, xdna_path, null);
    defer eng.deinit();

    var io_threaded: std.Io.Threaded = .init(a, .{});
    defer io_threaded.deinit();
    const io = io_threaded.io();
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, std.mem.span(jsonl_path), a, .limited(512 * 1024 * 1024));
    defer a.free(raw);

    var examples: std.ArrayList(KfeatExample) = .empty;
    defer examples.deinit(a);
    var rows_f32: std.ArrayList(f32) = .empty;
    defer rows_f32.deinit(a);

    var prefix_ids: std.ArrayList(u32) = .empty;
    defer prefix_ids.deinit(a);
    var suffix_ids: std.ArrayList(u32) = .empty;
    defer suffix_ids.deinit(a);
    var markers: std.ArrayList(usize) = .empty;
    defer markers.deinit(a);

    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r\n");
        if (line.len == 0) continue;

        var parsed = try std.json.parseFromSlice(std.json.Value, a, line, .{});
        defer parsed.deinit();
        if (parsed.value != .object) continue;
        const obj = parsed.value.object;
        const state_val = obj.get("state") orelse continue;
        const inst_val = obj.get("instructions") orelse continue;
        const label_val = obj.get("label_idx") orelse continue;
        const label_idx: u32 = switch (label_val) {
            .integer => |i| @intCast(i),
            else => continue,
        };
        const is_val: u32 = if (obj.get("is_val")) |v| (if (v == .bool and v.bool) 1 else 0) else 0;
        const weight: f32 = if (obj.get("weight")) |v| switch (v) {
            .float => |f| @floatCast(f),
            .integer => |i| @floatFromInt(i),
            else => 1.0,
        } else 1.0;

        // Build synthetic single-question SystemOneRequest JSON to reuse exact parser!
        const tstr = if (obj.get("type")) |v| (if (v == .string) v.string else "choice") else "choice";
        const qtype: QuestionType = if (std.mem.eql(u8, tstr, "score")) .score else if (std.mem.eql(u8, tstr, "noul")) .noul else .choice;
        const crit_val = obj.get("criteria") orelse std.json.Value{ .null = {} };

        var opts: std.ArrayList(OptionSpec) = .empty;
        defer {
            for (opts.items) |o| {
                a.free(o.key);
                if (o.desc) |d| a.free(d);
            }
            opts.deinit(a);
        }
        switch (qtype) {
            .choice => {
                if (crit_val != .object) continue;
                var oit = crit_val.object.iterator();
                while (oit.next()) |oe| {
                    try opts.append(a, .{
                        .key = try renderKevText(a, .{ .string = oe.key_ptr.* }),
                        .desc = if (oe.value_ptr.* == .null) null else try renderKevText(a, oe.value_ptr.*),
                    });
                }
            },
            .score => {
                if (crit_val != .array) continue;
                for (crit_val.array.items, 0..) |item, i| {
                    var kbuf: [16]u8 = undefined;
                    const ks = std.fmt.bufPrint(&kbuf, "{d}", .{i}) catch unreachable;
                    try opts.append(a, .{
                        .key = try a.dupe(u8, ks),
                        .desc = if (item == .null) null else try renderKevText(a, item),
                    });
                }
            },
            .noul => {
                for ([2][]const u8{ "false", "true" }) |k| {
                    var dtxt: ?[]u8 = null;
                    if (crit_val == .object) {
                        if (crit_val.object.get(k)) |dv| {
                            if (dv != .null) dtxt = try renderKevText(a, dv);
                        }
                    }
                    try opts.append(a, .{ .key = try a.dupe(u8, k), .desc = dtxt });
                }
            },
        }
        if (opts.items.len < 2 or label_idx >= opts.items.len) continue;

        const state_text = try renderKevText(a, state_val);
        defer a.free(state_text);
        const inst_text = try renderKevText(a, inst_val);
        defer a.free(inst_text);

        var qspec = QuestionSpec{
            .id = @constCast("q"),
            .qtype = qtype,
            .instructions = inst_text,
            .options = opts.items,
        };

        prefix_ids.clearRetainingCapacity();
        try prefix_ids.append(a, eng.tok_fim_prefix);
        try eng.tok.encodeText(state_text, &prefix_ids);
        try prefix_ids.append(a, eng.tok_fim_middle);
        if (prefix_ids.items.len >= MAX_CTX) return error.SequenceTooLong;

        try eng.encodeQuestionSuffix(a, &qspec, &suffix_ids, &markers);
        if (prefix_ids.items.len + suffix_ids.items.len > MAX_CTX) return error.SequenceTooLong;

        _ = try eng.ensureStatePrefix(prefix_ids.items);
        eng.restoreActivePrefixState();

        const n_opt = opts.items.len;
        const want_pos = try a.alloc(usize, n_opt + 1);
        defer a.free(want_pos);
        for (0..n_opt) |i| want_pos[i] = markers.items[i];
        want_pos[n_opt] = suffix_ids.items.len - 1;

        const h_vecs = try a.alloc([HIDDEN]f32, n_opt + 1);
        defer a.free(h_vecs);
        try eng.prefillLong(suffix_ids.items, prefix_ids.items.len, want_pos, h_vecs);

        const q_row: u32 = @intCast(rows_f32.items.len / HIDDEN);
        try rows_f32.appendSlice(a, &h_vecs[n_opt]); // question pointer row first
        const opt_start: u32 = @intCast(rows_f32.items.len / HIDDEN);
        for (0..n_opt) |k| try rows_f32.appendSlice(a, &h_vecs[k]);

        try examples.append(a, .{
            .q_row = q_row,
            .opt_row_start = opt_start,
            .n_options = @intCast(n_opt),
            .label_idx = label_idx,
            .is_val = is_val,
            .weight = weight,
        });
    }

    // Serialize checksummed `.kfeat` binary
    const ex_bytes = std.mem.sliceAsBytes(examples.items);
    const h_bytes = std.mem.sliceAsBytes(rows_f32.items);
    const total = @sizeOf(KfeatHeader) + ex_bytes.len + h_bytes.len;
    const out = try a.alloc(u8, total);
    defer a.free(out);
    const payload = out[@sizeOf(KfeatHeader)..];
    @memcpy(payload[0..ex_bytes.len], ex_bytes);
    @memcpy(payload[ex_bytes.len..], h_bytes);
    var hdr = KfeatHeader{
        .n_examples = @intCast(examples.items.len),
        .n_rows = @intCast(rows_f32.items.len / HIDDEN),
        .checksum = xfmt.fnv1a64(xfmt.FNV_OFFSET_BASIS, payload),
    };
    @memcpy(out[0..@sizeOf(KfeatHeader)], std.mem.asBytes(&hdr));
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = std.mem.span(out_kfeat_path), .data = out });

    const dt_s = (nowUs(freq) - t0) / 1_000_000.0;
    printf("[kev-npu] Extracted {d} examples ({d} feature rows, {d:.2} MB) -> {s} in {d:.2} s (XDNA 2 NPU, 0% GPU)\n", .{
        examples.items.len, hdr.n_rows, @as(f64, @floatFromInt(total)) / (1024.0 * 1024.0), std.fs.path.basename(std.mem.span(out_kfeat_path)), dt_s,
    });
}

test "renderKevText flattens nested JSON and escapes special tokens identically to llama.cpp" {
    const a = std.testing.allocator;
    const raw = "{\"symbol\":\"BTC\",\"ok\":true,\"note\":\"hi <|box_end|> there\",\"tags\":[\"a\",\"b\"]}";
    var parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    const txt = try renderKevText(a, parsed.value);
    defer a.free(txt);
    try std.testing.expect(std.mem.indexOf(u8, txt, "symbol: BTC") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "ok: True") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "<\xC2\xA6box_end\xC2\xA6>") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "<|box_end|>") == null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "  - a") != null);
}

test "confidenceChoice and confidenceScore match TypeSafe formulas" {
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), confidenceChoice(&.{ 0.5, 0.5 }), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), confidenceChoice(&.{ 0.75, 0.25 }), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), confidenceScore(&.{ 0.0, 1.0, 0.0 }), 1e-9);
}

test "KevPrefixCache exact match, hits-based LRU eviction, SequenceTooLong, and max_slots==0 guard" {
    const a = std.testing.allocator;

    // 1. max_slots == 0 is clamped to >= 1 on init, and direct 0-slot struct is guarded
    const clamped = KevPrefixCache.init(0);
    try std.testing.expectEqual(@as(usize, 1), clamped.max_slots);

    var zero_cache = KevPrefixCache{ .max_slots = 0 };
    defer zero_cache.deinit(a);
    const gdn_s = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const gdn_c = [_]f32{ 5.0, 6.0 };
    const kv_k = try a.alloc(f32, N_FULL * 8 * 1024);
    defer a.free(kv_k);
    const kv_v = try a.alloc(f32, N_FULL * 8 * 1024);
    defer a.free(kv_v);
    @memset(kv_k, 0.25);
    @memset(kv_v, 0.75);

    const p1 = [_]u32{ 10, 20, 30, 40 };
    try zero_cache.saveSlot(a, &p1, &gdn_s, &gdn_c, kv_k, kv_v);
    try std.testing.expect(zero_cache.findExact(&p1) == null);
    try std.testing.expect(!zero_cache.slots[0].valid);

    // 2. Exact match and hits-based LRU eviction (unhit slots evict before hit slots)
    var cache = KevPrefixCache.init(2);
    defer cache.deinit(a);
    try std.testing.expectEqual(@as(usize, 2), cache.max_slots);

    const p2 = [_]u32{ 10, 20, 99, 100 };
    const p3 = [_]u32{ 50, 60 };
    const p4 = [_]u32{ 70, 80, 90, 95, 96 };

    try cache.saveSlot(a, &p1, &gdn_s, &gdn_c, kv_k, kv_v);
    try std.testing.expectEqual(@as(?usize, 0), cache.findExact(&p1));

    // Mark slot 0 as hit, then save p2 in slot 1 (hits == 0)
    cache.clock += 1;
    cache.slots[0].hits = 1;
    cache.slots[0].last_tick = cache.clock;

    var gdn_s2 = [_]f32{ 9.0, 10.0, 11.0, 12.0 };
    try cache.saveSlot(a, &p2, &gdn_s2, &gdn_c, kv_k, kv_v);
    try std.testing.expectEqual(@as(?usize, 1), cache.findExact(&p2));

    // Even if slot 0 has an older last_tick than slot 1, slot 1 has hits == 0 so slot 1 is evicted first!
    try cache.saveSlot(a, &p3, &gdn_s2, &gdn_c, kv_k, kv_v);
    try std.testing.expectEqual(@as(?usize, 0), cache.findExact(&p1));
    try std.testing.expect(cache.findExact(&p2) == null);
    try std.testing.expectEqual(@as(?usize, 1), cache.findExact(&p3));

    // When all slots have hits > 0, oldest last_tick (slot 0) is evicted and KV buffers resize cleanly
    cache.clock += 1;
    cache.slots[1].hits = 1;
    cache.slots[1].last_tick = cache.clock;
    try cache.saveSlot(a, &p4, &gdn_s2, &gdn_c, kv_k, kv_v);
    try std.testing.expect(cache.findExact(&p1) == null);
    try std.testing.expectEqual(@as(?usize, 0), cache.findExact(&p4));
    try std.testing.expectEqual(@as(?usize, 1), cache.findExact(&p3));
    try std.testing.expectEqualSlices(f32, &gdn_s2, cache.slots[0].gdn_states);
    try std.testing.expectEqualSlices(f32, &gdn_c, cache.slots[0].gdn_convs);

    // 3. >MAX_CTX token slices are rejected cleanly without OOB
    const huge_toks = try a.alloc(u32, MAX_CTX + 1);
    defer a.free(huge_toks);
    @memset(huge_toks, 1);
    try std.testing.expectError(error.SequenceTooLong, cache.saveSlot(a, huge_toks, &gdn_s, &gdn_c, kv_k, kv_v));
}

test "parseSystemOneRequest returns InvalidJson on malformed JSON" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidJson, parseSystemOneRequest(a, "{bad"));
    try std.testing.expectError(error.InvalidJson, parseSystemOneRequest(a, ""));
}
