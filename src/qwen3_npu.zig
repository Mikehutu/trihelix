//! Full end-to-end autoregressive Qwen3-1.7B inference engine on AMD XDNA 2 (AIE2P) NPU.
//!
//! Runs 100% of linear projections (QKV, O, Gate+Up, Down1+Down2) AND the 151,936-vocab
//! LM head on ONE Universal Single-PDI (`universal_int4.xclbin`, zero PDI reloads!)
//! with native Zig SIMD host ops (QK-Norm, NeoX RoPE, GQA KV-cache, SwiGLU) and
//! direct GGUF streaming + BPE tokenization.

const std = @import("std");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const gguf = @import("gguf.zig");
const xfmt = @import("xdna_format.zig");
const tok_mod = @import("tokenizer.zig");
const q4 = @import("qwen4_ops.zig");
const win = hrx.win;

const B_SLOT_I32: usize = 2064;
const C_SLOT_BF16: usize = 32;
const V8 = @Vector(8, f32);

fn readFileAll(a: std.mem.Allocator, path: [*:0]const u8) ![]u8 {
    const h = win.CreateFileA(path, win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
    if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
    defer _ = win.CloseHandle(h);
    var sz: i64 = 0;
    if (win.GetFileSizeEx(h, &sz) == 0 or sz <= 0) return error.EmptyFile;
    const len: usize = @intCast(sz);
    const buf = try a.alloc(u8, len);
    var off: usize = 0;
    while (off < len) {
        const chunk: win.DWORD = @intCast(@min(len - off, 64 * 1024 * 1024));
        var got: win.DWORD = 0;
        if (win.ReadFile(h, buf.ptr + off, chunk, &got, null) == 0 or got == 0) return error.IoFailed;
        off += got;
    }
    return buf;
}

fn nowUs(freq: i64) f64 {
    var t: i64 = 0;
    _ = win.QueryPerformanceCounter(&t);
    return @as(f64, @floatFromInt(t)) * 1_000_000.0 / @as(f64, @floatFromInt(freq));
}

fn writeStdout(s: []const u8) void {
    if (comptime hrx.is_supported) {
        if (win.GetStdHandle(win.STD_OUTPUT_HANDLE)) |h| {
            var w: win.DWORD = 0;
            _ = win.WriteFile(h, s.ptr, @intCast(s.len), &w, null);
        }
    }
}

fn printf(comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    writeStdout(s);
}

inline fn fillUnivB(buf_b: *hrx.Buffer, K: usize, mi: usize, M: usize, x: []const f32) void {
    const b_i32: [*]i32 = @ptrCast(@alignCast(buf_b.ptr));
    b_i32[0] = @intCast(K);
    b_i32[1] = @intCast(mi);
    b_i32[2] = @intCast((M / 32) / mi);
    const x_u16: [*]u16 = @ptrCast(@alignCast(b_i32 + 16));
    for (0..K) |k| x_u16[k] = iron.f32ToBf16(x[k]);
}

/// Unpack universal C buffer (32-bf16 slots per chunk) into contiguous `out[0..M]`.
inline fn unpackUnivC(buf_c: *const hrx.Buffer, M: usize, mi: usize, out: []f32) void {
    const y_u16: [*]const u16 = @ptrCast(@alignCast(buf_c.ptr));
    const n_chunks = M / mi;
    for (0..n_chunks) |ch| {
        const src_base = ch * C_SLOT_BF16;
        const dst_base = ch * mi;
        for (0..mi) |i| {
            out[dst_base + i] = iron.bf16ToF32(y_u16[src_base + i]);
        }
    }
}

/// Unpack universal C buffer and ADD into `out[0..M]`.
inline fn unpackUnivCAdd(buf_c: *const hrx.Buffer, M: usize, mi: usize, out: []f32) void {
    const y_u16: [*]const u16 = @ptrCast(@alignCast(buf_c.ptr));
    const n_chunks = M / mi;
    for (0..n_chunks) |ch| {
        const src_base = ch * C_SLOT_BF16;
        const dst_base = ch * mi;
        for (0..mi) |i| {
            out[dst_base + i] += iron.bf16ToF32(y_u16[src_base + i]);
        }
    }
}

/// NeoX half-split RoPE in-place for `n_heads` heads of dimension `head_dim`.
fn applyRopeNeox(vec: []f32, n_heads: usize, head_dim: usize, pos: usize, theta: f32) void {
    const half = head_dim / 2;
    const fpos: f32 = @floatFromInt(pos);
    for (0..half) |i| {
        const exp_arg = -2.0 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(head_dim));
        const freq = std.math.pow(f32, theta, exp_arg);
        const angle = fpos * freq;
        const ca = @cos(angle);
        const sa = @sin(angle);
        for (0..n_heads) |h| {
            const base = h * head_dim;
            const x0 = vec[base + i];
            const x1 = vec[base + i + half];
            vec[base + i] = x0 * ca - x1 * sa;
            vec[base + i + half] = x0 * sa + x1 * ca;
        }
    }
}

/// Stream a GGUF tensor (or sub-range of rows) and quantize into IRON INT4 tile layout at `dst`.
fn packGgufRowsToIron(
    gf: *gguf.GgufFile,
    ti: gguf.TensorInfo,
    row_start: usize,
    n_rows: usize,
    K: usize,
    mi: usize,
    raw_scratch: []u8,
    f32_scratch: []f32,
    dst: []u8,
) !void {
    const t_bytes = iron.tileBytes(mi, K);
    var done: usize = 0;
    var tile_idx: usize = 0;
    while (done < n_rows) {
        const batch = @min(mi, n_rows - done);
        if (batch == mi) {
            try gf.readRowsF32(ti, row_start + done, mi, raw_scratch, f32_scratch[0 .. mi * K]);
        } else {
            // Tail chunk: pad remaining rows with 0.0
            @memset(f32_scratch[0 .. mi * K], 0.0);
            try gf.readRowsF32(ti, row_start + done, batch, raw_scratch, f32_scratch[0 .. batch * K]);
        }
        iron.quantizeTileF32(f32_scratch[0 .. mi * K], dst[tile_idx * t_bytes .. (tile_idx + 1) * t_bytes], mi, K);
        done += batch;
        tile_idx += 1;
    }
}

/// Pack `ffn_down` (`2048 x 6144`) split into two IRON INT4 matrices:
///   - `dst_lo`: `2048 x 4096` (`mi = 4`)
///   - `dst_hi`: `2048 x 2048` (`mi = 8`)
fn packDownSplit6144(
    gf: *gguf.GgufFile,
    ti: gguf.TensorInfo,
    raw_scratch: []u8,
    f32_row8: []f32, // 8 * 6144
    f32_lo: []f32, // 4 * 4096
    f32_hi: []f32, // 8 * 2048
    dst_lo: []u8,
    dst_hi: []u8,
) !void {
    const M: usize = 2048;
    const tb_lo = iron.tileBytes(4, 4096);
    const tb_hi = iron.tileBytes(8, 2048);
    var row: usize = 0;
    var t_lo: usize = 0;
    var t_hi: usize = 0;
    while (row < M) : (row += 8) {
        try gf.readRowsF32(ti, row, 8, raw_scratch, f32_row8[0 .. 8 * 6144]);
        // Two 4-row tiles for K=4096
        for (0..2) |half| {
            for (0..4) |r| {
                const src = f32_row8[(half * 4 + r) * 6144 .. (half * 4 + r) * 6144 + 4096];
                @memcpy(f32_lo[r * 4096 .. (r + 1) * 4096], src);
            }
            iron.quantizeTileF32(f32_lo[0 .. 4 * 4096], dst_lo[t_lo * tb_lo .. (t_lo + 1) * tb_lo], 4, 4096);
            t_lo += 1;
        }
        // One 8-row tile for K=2048
        for (0..8) |r| {
            const src = f32_row8[r * 6144 + 4096 .. r * 6144 + 6144];
            @memcpy(f32_hi[r * 2048 .. (r + 1) * 2048], src);
        }
        iron.quantizeTileF32(f32_hi[0 .. 8 * 2048], dst_hi[t_hi * tb_hi .. (t_hi + 1) * tb_hi], 8, 2048);
        t_hi += 1;
    }
}

const LayerWeights = struct {
    attn_norm: [2048]f32,
    ffn_norm: [2048]f32,
    q_norm: [128]f32,
    k_norm: [128]f32,
    // Persistent HRX BOs for this layer's 5 NPU projections
    bo_qkv: hrx.Buffer, // 4096 x 2048 (4.72 MB)
    bo_o: hrx.Buffer, // 2048 x 2048 (2.36 MB)
    bo_gu: hrx.Buffer, // 12288 x 2048 (14.16 MB)
    bo_down_lo: hrx.Buffer, // 2048 x 4096 (4.72 MB)
    bo_down_hi: hrx.Buffer, // 2048 x 2048 (2.36 MB)

    fn deinit(self: *LayerWeights) void {
        self.bo_qkv.deinit();
        self.bo_o.deinit();
        self.bo_gu.deinit();
        self.bo_down_lo.deinit();
        self.bo_down_hi.deinit();
    }
};

pub fn runQwen3(
    a: std.mem.Allocator,
    ctx: *const hrx.Context,
    freq: i64,
    univ_dir: []const u8,
    gguf_path: [*:0]const u8,
    prompt: []const u8,
    max_new_tokens: usize,
    no_think: bool,
) !void {
    const t_all0 = nowUs(freq);

    // 1. Auto-detect native `.xdna` v1 (zero-repack instant mmap!) vs legacy `.gguf`
    const is_xdna = xfmt.isXdnaFile(gguf_path);
    var xf_opt: ?xfmt.XdnaFile = if (is_xdna) try xfmt.XdnaFile.openMmap(a, gguf_path) else null;
    defer if (xf_opt) |*xf| xf.close();

    var gf_opt: ?gguf.GgufFile = if (!is_xdna) try gguf.GgufFile.openWithMeta(a, gguf_path) else null;
    defer if (gf_opt) |*gf| gf.close();

    const n_layers: usize = if (xf_opt) |*xf| (xf.getU32("n_layers") orelse 28) else (gf_opt.?.getU32("qwen3.block_count") orelse 28);
    const hidden: usize = if (xf_opt) |*xf| (xf.getU32("hidden") orelse 2048) else (gf_opt.?.getU32("qwen3.embedding_length") orelse 2048);
    const ffn_dim: usize = if (xf_opt) |*xf| (xf.getU32("ffn_dim") orelse 6144) else (gf_opt.?.getU32("qwen3.feed_forward_length") orelse 6144);
    const n_heads: usize = if (xf_opt) |*xf| (xf.getU32("n_heads") orelse 16) else (gf_opt.?.getU32("qwen3.attention.head_count") orelse 16);
    const n_kv: usize = if (xf_opt) |*xf| (xf.getU32("n_kv") orelse 8) else (gf_opt.?.getU32("qwen3.attention.head_count_kv") orelse 8);
    const head_dim: usize = if (xf_opt) |*xf| (xf.getU32("head_dim") orelse 128) else (gf_opt.?.getU32("qwen3.attention.key_length") orelse 128);
    const rope_theta: f32 = if (xf_opt) |*xf| (xf.getF32("rope_theta") orelse 1_000_000.0) else (gf_opt.?.getF32("qwen3.rope.freq_base") orelse 1_000_000.0);
    const rms_eps: f32 = if (xf_opt) |*xf| (xf.getF32("rms_eps") orelse 1e-6) else (gf_opt.?.getF32("qwen3.attention.layer_norm_rms_epsilon") orelse 1e-6);

    if (hidden != 2048 or ffn_dim != 6144 or n_heads != 16 or n_kv != 8 or head_dim != 128) {
        printf("Unsupported Qwen3 dims: hidden={d} ffn={d} h={d} kv={d} hd={d}\n", .{ hidden, ffn_dim, n_heads, n_kv, head_dim });
        return error.UnsupportedModelShape;
    }

    var tok = if (xf_opt) |*xf| blk: {
        const vb = xf.findTensor("tok.vocab") orelse return error.MissingTokenizer;
        const mb = xf.findTensor("tok.merges") orelse return error.MissingTokenizer;
        break :blk try tok_mod.Tokenizer.loadFromBlobs(a, xf.getU32("bos_id") orelse 151643, xf.getU32("eos_id") orelse 151645, vb.data, mb.data);
    } else try tok_mod.Tokenizer.loadFromGguf(a, &gf_opt.?);
    defer tok.deinit();
    const vocab_size = tok.vocab_size;

    // 2. Load ONE Universal Single-PDI executable with 4 Qwen3 entry points (pdi_ordinal=0!)
    var xb: [512]u8 = @splat(0);
    const xs = try std.fmt.bufPrint(xb[0..511], "{s}\\universal_int4.xclbin", .{univ_dir});
    xb[xs.len] = 0;
    const xcl = try readFileAll(a, @ptrCast(&xb));
    defer a.free(xcl);

    const txn_files = [4][]const u8{
        "txn_proj_4096x2048.bin", // 0: QKV (4096x2048, mi=8)
        "txn_proj_2048x2048.bin", // 1: O & Down_hi (2048x2048, mi=8)
        "txn_gdn_qkvz.bin", // 2: Gate+Up & LM-head chunks (12288x2048, mi=8)
        "txn_attn_gdn_out.bin", // 3: Down_lo (2048x4096, mi=4)
    };
    const ep_names = [4][*:0]const u8{ "qkv", "o_dhi", "gu_lm", "dlo" };
    var txns: [4][]u8 = undefined;
    var specs: [4]hrx.MultiExecutable.EntrySpec = undefined;
    for (0..4) |i| {
        var bb: [512]u8 = @splat(0);
        const bs = try std.fmt.bufPrint(bb[0..511], "{s}\\{s}", .{ univ_dir, txn_files[i] });
        bb[bs.len] = 0;
        txns[i] = try readFileAll(a, @ptrCast(&bb));
        specs[i] = .{ .name = ep_names[i], .txn = txns[i] };
    }
    defer for (txns) |t| a.free(t);

    var mexe = try ctx.loadMultiExecutable(xcl, &specs);
    defer mexe.deinit();
    const exe_qkv = mexe.entry(0);
    const exe_o = mexe.entry(1);
    const exe_gu = mexe.entry(2);
    const exe_dlo = mexe.entry(3);

    // 3. Stream & repack all 28 layers + output.weight into persistent HRX IRON INT4 BOs
    const layers = try a.alloc(LayerWeights, n_layers);
    var loaded_layers: usize = 0;
    defer {
        for (layers[0..loaded_layers]) |*lw| lw.deinit();
        a.free(layers);
    }

    const raw_scratch = try a.alloc(u8, 8 * 6144 * 4);
    defer a.free(raw_scratch);
    const f32_row8 = try a.alloc(f32, 8 * 6144);
    defer a.free(f32_row8);
    const f32_lo = try a.alloc(f32, 4 * 4096);
    defer a.free(f32_lo);
    const f32_hi = try a.alloc(f32, 8 * 2048);
    defer a.free(f32_hi);

    var tname_buf: [128]u8 = undefined;
    var output_norm: [2048]f32 = undefined;
    const LM_CHUNK: usize = 12288;
    const n_lm_chunks = (vocab_size + LM_CHUNK - 1) / LM_CHUNK;
    const lm_bos = try a.alloc(hrx.Buffer, n_lm_chunks);
    var lm_loaded: usize = 0;
    defer {
        for (lm_bos[0..lm_loaded]) |*b| b.deinit();
        a.free(lm_bos);
    }
    const lm_chunk_bytes = iron.matrixBytes(LM_CHUNK, 2048);

    var embd_ti_opt: ?gguf.TensorInfo = null;
    var embd_f16_opt: ?[*]const f16 = null;

    if (xf_opt) |*xf| {
        // ZERO-REPACK NATIVE `.xdna` v1 FAST LOAD!
        for (0..n_layers) |l| {
            var lw: LayerWeights = undefined;
            @memcpy(std.mem.sliceAsBytes(&lw.attn_norm), xf.findTensor(std.fmt.bufPrint(&tname_buf, "blk.{d}.attn_norm", .{l}) catch unreachable).?.data);
            @memcpy(std.mem.sliceAsBytes(&lw.ffn_norm), xf.findTensor(std.fmt.bufPrint(&tname_buf, "blk.{d}.ffn_norm", .{l}) catch unreachable).?.data);
            @memcpy(std.mem.sliceAsBytes(&lw.q_norm), xf.findTensor(std.fmt.bufPrint(&tname_buf, "blk.{d}.q_norm", .{l}) catch unreachable).?.data);
            @memcpy(std.mem.sliceAsBytes(&lw.k_norm), xf.findTensor(std.fmt.bufPrint(&tname_buf, "blk.{d}.k_norm", .{l}) catch unreachable).?.data);

            const t_qkv = xf.findTensor(std.fmt.bufPrint(&tname_buf, "blk.{d}.qkv.iron", .{l}) catch unreachable).?.data;
            lw.bo_qkv = try ctx.allocBuffer(t_qkv.len);
            @memcpy(lw.bo_qkv.bytes(), t_qkv);
            try lw.bo_qkv.flush();

            const t_o = xf.findTensor(std.fmt.bufPrint(&tname_buf, "blk.{d}.o.iron", .{l}) catch unreachable).?.data;
            lw.bo_o = try ctx.allocBuffer(t_o.len);
            @memcpy(lw.bo_o.bytes(), t_o);
            try lw.bo_o.flush();

            const t_gu = xf.findTensor(std.fmt.bufPrint(&tname_buf, "blk.{d}.gu.iron", .{l}) catch unreachable).?.data;
            lw.bo_gu = try ctx.allocBuffer(t_gu.len);
            @memcpy(lw.bo_gu.bytes(), t_gu);
            try lw.bo_gu.flush();

            const t_dlo = xf.findTensor(std.fmt.bufPrint(&tname_buf, "blk.{d}.down_lo.iron", .{l}) catch unreachable).?.data;
            lw.bo_down_lo = try ctx.allocBuffer(t_dlo.len);
            @memcpy(lw.bo_down_lo.bytes(), t_dlo);
            try lw.bo_down_lo.flush();

            const t_dhi = xf.findTensor(std.fmt.bufPrint(&tname_buf, "blk.{d}.down_hi.iron", .{l}) catch unreachable).?.data;
            lw.bo_down_hi = try ctx.allocBuffer(t_dhi.len);
            @memcpy(lw.bo_down_hi.bytes(), t_dhi);
            try lw.bo_down_hi.flush();

            layers[l] = lw;
            loaded_layers += 1;
        }
        @memcpy(std.mem.sliceAsBytes(&output_norm), xf.findTensor("output_norm").?.data);
        const emb_tv = xf.findTensor("token_embd.f16").?;
        embd_f16_opt = @ptrCast(@alignCast(emb_tv.data.ptr));
        for (0..n_lm_chunks) |c| {
            const t_lm = xf.findTensor(std.fmt.bufPrint(&tname_buf, "lm_head.chunk.{d}", .{c}) catch unreachable).?.data;
            lm_bos[c] = try ctx.allocBuffer(t_lm.len);
            @memcpy(lm_bos[c].bytes(), t_lm);
            try lm_bos[c].flush();
            lm_loaded += 1;
        }
    } else {
        var gf = &gf_opt.?;
        for (0..n_layers) |l| {
            var lw: LayerWeights = undefined;

            const tn_an = std.fmt.bufPrint(&tname_buf, "blk.{d}.attn_norm.weight", .{l}) catch unreachable;
            try gf.readRowsF32(gf.findTensor(tn_an).?, 0, 1, raw_scratch, &lw.attn_norm);
            const tn_fn = std.fmt.bufPrint(&tname_buf, "blk.{d}.ffn_norm.weight", .{l}) catch unreachable;
            try gf.readRowsF32(gf.findTensor(tn_fn).?, 0, 1, raw_scratch, &lw.ffn_norm);
            const tn_qn = std.fmt.bufPrint(&tname_buf, "blk.{d}.attn_q_norm.weight", .{l}) catch unreachable;
            try gf.readRowsF32(gf.findTensor(tn_qn).?, 0, 1, raw_scratch, &lw.q_norm);
            const tn_kn = std.fmt.bufPrint(&tname_buf, "blk.{d}.attn_k_norm.weight", .{l}) catch unreachable;
            try gf.readRowsF32(gf.findTensor(tn_kn).?, 0, 1, raw_scratch, &lw.k_norm);

            // QKV (4096 x 2048): stack Q(2048) + K(1024) + V(1024)
            lw.bo_qkv = try ctx.allocBuffer(iron.matrixBytes(4096, 2048));
            const q_bytes = iron.matrixBytes(2048, 2048);
            const kv_bytes = iron.matrixBytes(1024, 2048);
            const tn_q = std.fmt.bufPrint(&tname_buf, "blk.{d}.attn_q.weight", .{l}) catch unreachable;
            try packGgufRowsToIron(gf, gf.findTensor(tn_q).?, 0, 2048, 2048, 8, raw_scratch, f32_hi, lw.bo_qkv.bytes()[0..q_bytes]);
            const tn_k = std.fmt.bufPrint(&tname_buf, "blk.{d}.attn_k.weight", .{l}) catch unreachable;
            try packGgufRowsToIron(gf, gf.findTensor(tn_k).?, 0, 1024, 2048, 8, raw_scratch, f32_hi, lw.bo_qkv.bytes()[q_bytes .. q_bytes + kv_bytes]);
            const tn_v = std.fmt.bufPrint(&tname_buf, "blk.{d}.attn_v.weight", .{l}) catch unreachable;
            try packGgufRowsToIron(gf, gf.findTensor(tn_v).?, 0, 1024, 2048, 8, raw_scratch, f32_hi, lw.bo_qkv.bytes()[q_bytes + kv_bytes ..]);
            try lw.bo_qkv.flush();

            // O (2048 x 2048)
            lw.bo_o = try ctx.allocBuffer(iron.matrixBytes(2048, 2048));
            const tn_o = std.fmt.bufPrint(&tname_buf, "blk.{d}.attn_output.weight", .{l}) catch unreachable;
            try packGgufRowsToIron(gf, gf.findTensor(tn_o).?, 0, 2048, 2048, 8, raw_scratch, f32_hi, lw.bo_o.bytes());
            try lw.bo_o.flush();

            // Gate+Up (12288 x 2048)
            lw.bo_gu = try ctx.allocBuffer(iron.matrixBytes(12288, 2048));
            const half_gu = iron.matrixBytes(6144, 2048);
            const tn_g = std.fmt.bufPrint(&tname_buf, "blk.{d}.ffn_gate.weight", .{l}) catch unreachable;
            try packGgufRowsToIron(gf, gf.findTensor(tn_g).?, 0, 6144, 2048, 8, raw_scratch, f32_hi, lw.bo_gu.bytes()[0..half_gu]);
            const tn_u = std.fmt.bufPrint(&tname_buf, "blk.{d}.ffn_up.weight", .{l}) catch unreachable;
            try packGgufRowsToIron(gf, gf.findTensor(tn_u).?, 0, 6144, 2048, 8, raw_scratch, f32_hi, lw.bo_gu.bytes()[half_gu..]);
            try lw.bo_gu.flush();

            // Down split: 2048x4096 + 2048x2048
            lw.bo_down_lo = try ctx.allocBuffer(iron.matrixBytes(2048, 4096));
            lw.bo_down_hi = try ctx.allocBuffer(iron.matrixBytes(2048, 2048));
            const tn_d = std.fmt.bufPrint(&tname_buf, "blk.{d}.ffn_down.weight", .{l}) catch unreachable;
            try packDownSplit6144(gf, gf.findTensor(tn_d).?, raw_scratch, f32_row8, f32_lo, f32_hi, lw.bo_down_lo.bytes(), lw.bo_down_hi.bytes());
            try lw.bo_down_lo.flush();
            try lw.bo_down_hi.flush();

            layers[l] = lw;
            loaded_layers += 1;
        }

        try gf.readRowsF32(gf.findTensor("output_norm.weight").?, 0, 1, raw_scratch, &output_norm);
        const embd_ti = gf.findTensor("token_embd.weight").?;
        embd_ti_opt = embd_ti;
        const lm_ti = gf.findTensor("output.weight") orelse embd_ti;
        for (0..n_lm_chunks) |c| {
            lm_bos[c] = try ctx.allocBuffer(lm_chunk_bytes);
            const r0 = c * LM_CHUNK;
            const n_real = @min(LM_CHUNK, vocab_size - r0);
            if (n_real < LM_CHUNK) iron.fillConstantTiles(lm_bos[c].bytes(), LM_CHUNK, 2048, 8, 0, 0.0);
            try packGgufRowsToIron(gf, lm_ti, r0, n_real, 2048, 8, raw_scratch, f32_hi, lm_bos[c].bytes());
            try lm_bos[c].flush();
            lm_loaded += 1;
        }
    }

    const load_s = (nowUs(freq) - t_all0) / 1_000_000.0;
    printf("Loaded Qwen3-1.7B ({s}, {d}L, vocab={d}, Universal Single-PDI + {d} LM chunks) onto XDNA 2 NPU in {d:.2} s\n", .{
        if (is_xdna) ".xdna v1 ZERO-REPACK" else "GGUF", n_layers, vocab_size, n_lm_chunks, load_s,
    });

    // 4. Allocate reusable NPU activation/output BOs + KV cache
    var buf_b0 = try ctx.allocBuffer(B_SLOT_I32 * 4);
    defer buf_b0.deinit();
    var buf_b1 = try ctx.allocBuffer(B_SLOT_I32 * 4); // second B buffer so down_lo + down_hi chain in 1 sync!
    defer buf_b1.deinit();

    const c_qkv_bytes = ((4096 / 8) * C_SLOT_BF16) * 2;
    const c_o_bytes = ((2048 / 8) * C_SLOT_BF16) * 2;
    const c_gu_bytes = ((12288 / 8) * C_SLOT_BF16) * 2;
    const c_dlo_bytes = ((2048 / 4) * C_SLOT_BF16) * 2;

    var buf_c_qkv = try ctx.allocBuffer(c_qkv_bytes);
    defer buf_c_qkv.deinit();
    var buf_c_o = try ctx.allocBuffer(c_o_bytes);
    defer buf_c_o.deinit();
    var buf_c_gu = try ctx.allocBuffer(c_gu_bytes);
    defer buf_c_gu.deinit();
    var buf_c_dlo = try ctx.allocBuffer(c_dlo_bytes);
    defer buf_c_dlo.deinit();

    // 13 distinct C buffers for LM head so ALL 13 chunks run in ONE ERT_CMD_CHAIN!
    const lm_c_bos = try a.alloc(hrx.Buffer, n_lm_chunks);
    for (0..n_lm_chunks) |c| lm_c_bos[c] = try ctx.allocBuffer(c_gu_bytes);
    defer {
        for (lm_c_bos) |*b| b.deinit();
        a.free(lm_c_bos);
    }

    const max_ctx: usize = 1024;
    const k_cache = try a.alloc(f32, n_layers * max_ctx * n_kv * head_dim);
    defer a.free(k_cache);
    const v_cache = try a.alloc(f32, n_layers * max_ctx * n_kv * head_dim);
    defer a.free(v_cache);
    const scores = try a.alloc(f32, max_ctx);
    defer a.free(scores);

    var x: [2048]f32 = undefined;
    var xn: [2048]f32 = undefined;
    var qkv: [4096]f32 = undefined;
    var attn_out: [2048]f32 = undefined;
    var o_out: [2048]f32 = undefined;
    var gu: [12288]f32 = undefined;
    var ffn_mid: [6144]f32 = undefined;
    var d_out: [2048]f32 = undefined;
    const logits = try a.alloc(f32, LM_CHUNK);
    defer a.free(logits);

    // 5. Tokenize prompt
    const prompt_ids = try tok.encodeQwenChat(prompt, no_think);
    defer a.free(prompt_ids);
    printf("Prompt ({d} tokens, no_think={s}): \"{s}\"\n---\n", .{
        prompt_ids.len, if (no_think) "true" else "false", prompt,
    });

    const stepForward = struct {
        fn run(
            gf_p: ?*gguf.GgufFile,
            embd_t: ?gguf.TensorInfo,
            embd_f16: ?[*]const f16,
            raw_s: []u8,
            ctx_p: *const hrx.Context,
            layers_p: []LayerWeights,
            out_norm_p: *const [2048]f32,
            lm_bos_p: []hrx.Buffer,
            lm_c_p: []hrx.Buffer,
            e_qkv: *const hrx.Executable,
            e_o: *const hrx.Executable,
            e_gu: *const hrx.Executable,
            e_dlo: *const hrx.Executable,
            b0: *hrx.Buffer,
            b1: *hrx.Buffer,
            cqkv: *hrx.Buffer,
            co: *hrx.Buffer,
            cgu: *hrx.Buffer,
            cdlo: *hrx.Buffer,
            kc: []f32,
            vc: []f32,
            sc: []f32,
            xv: *[2048]f32,
            xnv: *[2048]f32,
            qkvv: *[4096]f32,
            aov: *[2048]f32,
            ov: *[2048]f32,
            guv: *[12288]f32,
            fmv: *[6144]f32,
            dv: *[2048]f32,
            lbuf: []f32,
            tok_id: u32,
            pos: usize,
            vocab_n: usize,
            r_theta: f32,
            eps: f32,
            compute_logits: bool,
        ) !u32 {
            // Embed lookup directly from zero-copy `.xdna` F16 mmap OR GGUF
            if (embd_f16) |ef| {
                const row_off = @as(usize, tok_id) * 2048;
                for (0..2048) |i| xv[i] = @floatCast(ef[row_off + i]);
            } else {
                try gf_p.?.readRowsF32(embd_t.?, tok_id, 1, raw_s, xv);
            }

            const kv_stride = max_ctx * 8 * 128;
            const inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, 128.0));

            for (layers_p, 0..) |*lw, l| {
                // --- Attention ---
                q4.rmsNorm(xnv, xv, &lw.attn_norm, eps);
                fillUnivB(b0, 2048, 8, 4096, xnv);
                try b0.flush();
                const rqkv = [3]hrx.BufferRef{ lw.bo_qkv.ref(), b0.ref(), cqkv.ref() };
                try ctx_p.recordDispatch(e_qkv, &rqkv);
                try ctx_p.synchronize();
                try cqkv.invalidate();
                unpackUnivC(cqkv, 4096, 8, qkvv);

                const q = qkvv[0..2048];
                const k = qkvv[2048..3072];
                const v = qkvv[3072..4096];

                // QK-Norm per 128-dim head
                for (0..16) |h| q4.rmsNorm(q[h * 128 .. (h + 1) * 128], q[h * 128 .. (h + 1) * 128], &lw.q_norm, eps);
                for (0..8) |h| q4.rmsNorm(k[h * 128 .. (h + 1) * 128], k[h * 128 .. (h + 1) * 128], &lw.k_norm, eps);

                // NeoX RoPE
                applyRopeNeox(q, 16, 128, pos, r_theta);
                applyRopeNeox(k, 8, 128, pos, r_theta);

                // Append K, V to KV cache
                const layer_kc = kc[l * kv_stride .. (l + 1) * kv_stride];
                const layer_vc = vc[l * kv_stride .. (l + 1) * kv_stride];
                @memcpy(layer_kc[pos * 1024 .. (pos + 1) * 1024], k);
                @memcpy(layer_vc[pos * 1024 .. (pos + 1) * 1024], v);

                // GQA 16 Q heads / 8 KV heads
                const seq_len = pos + 1;
                for (0..16) |h| {
                    const kvh = h >> 1;
                    const qh = q[h * 128 .. (h + 1) * 128];
                    const oh = aov[h * 128 .. (h + 1) * 128];
                    var max_s: f32 = -std.math.inf(f32);
                    for (0..seq_len) |t| {
                        const kt = layer_kc[t * 1024 + kvh * 128 .. t * 1024 + (kvh + 1) * 128];
                        const s = q4.dotF32(qh, kt) * inv_sqrt;
                        sc[t] = s;
                        if (s > max_s) max_s = s;
                    }
                    var sum_e: f32 = 0.0;
                    for (0..seq_len) |t| {
                        const e = @exp(sc[t] - max_s);
                        sc[t] = e;
                        sum_e += e;
                    }
                    const inv_se = 1.0 / sum_e;
                    @memset(oh, 0.0);
                    for (0..seq_len) |t| {
                        const p: V8 = @splat(sc[t] * inv_se);
                        const vt = layer_vc[t * 1024 + kvh * 128 .. t * 1024 + (kvh + 1) * 128];
                        var i: usize = 0;
                        while (i < 128) : (i += 8) {
                            const cur: V8 = oh[i..][0..8].*;
                            const vv: V8 = vt[i..][0..8].*;
                            oh[i..][0..8].* = @mulAdd(V8, p, vv, cur);
                        }
                    }
                }

                // O projection on NPU
                fillUnivB(b0, 2048, 8, 2048, aov);
                try b0.flush();
                const ro = [3]hrx.BufferRef{ lw.bo_o.ref(), b0.ref(), co.ref() };
                try ctx_p.recordDispatch(e_o, &ro);
                try ctx_p.synchronize();
                try co.invalidate();
                unpackUnivC(co, 2048, 8, ov);
                for (0..2048) |i| xv[i] += ov[i];

                // --- FFN ---
                q4.rmsNorm(xnv, xv, &lw.ffn_norm, eps);
                fillUnivB(b0, 2048, 8, 12288, xnv);
                try b0.flush();
                const rgu = [3]hrx.BufferRef{ lw.bo_gu.ref(), b0.ref(), cgu.ref() };
                try ctx_p.recordDispatch(e_gu, &rgu);
                try ctx_p.synchronize();
                try cgu.invalidate();
                unpackUnivC(cgu, 12288, 8, guv);

                q4.swiglu(fmv, guv[0..6144], guv[6144..12288]);

                // CHAIN down_lo (2048x4096) + down_hi (2048x2048) in ONE single synchronize()!
                fillUnivB(b0, 4096, 4, 2048, fmv[0..4096]);
                fillUnivB(b1, 2048, 8, 2048, fmv[4096..6144]);
                try b0.flush();
                try b1.flush();
                const rd0 = [3]hrx.BufferRef{ lw.bo_down_lo.ref(), b0.ref(), cdlo.ref() };
                const rd1 = [3]hrx.BufferRef{ lw.bo_down_hi.ref(), b1.ref(), co.ref() };
                try ctx_p.recordDispatch(e_dlo, &rd0);
                try ctx_p.recordBarrier();
                try ctx_p.recordDispatch(e_o, &rd1);
                try ctx_p.synchronize();
                try cdlo.invalidate();
                try co.invalidate();
                unpackUnivC(cdlo, 2048, 4, dv);
                unpackUnivCAdd(co, 2048, 8, dv);
                for (0..2048) |i| xv[i] += dv[i];
            }

            if (!compute_logits) return 0;

            // Final RMSNorm + ALL 13 LM-head chunks in ONE ERT_CMD_CHAIN!
            q4.rmsNorm(xnv, xv, out_norm_p, eps);
            fillUnivB(b0, 2048, 8, LM_CHUNK, xnv);
            try b0.flush();
            for (0..lm_bos_p.len) |c| {
                const rlm = [3]hrx.BufferRef{ lm_bos_p[c].ref(), b0.ref(), lm_c_p[c].ref() };
                try ctx_p.recordDispatch(e_gu, &rlm);
                if (c + 1 < lm_bos_p.len) try ctx_p.recordBarrier();
            }
            try ctx_p.synchronize();

            var best_id: u32 = 0;
            var best_val: f32 = -std.math.inf(f32);
            for (0..lm_bos_p.len) |c| {
                try lm_c_p[c].invalidate();
                unpackUnivC(&lm_c_p[c], LM_CHUNK, 8, lbuf);
                const r0 = c * LM_CHUNK;
                const n_real = @min(LM_CHUNK, vocab_n - r0);
                for (0..n_real) |i| {
                    if (lbuf[i] > best_val) {
                        best_val = lbuf[i];
                        best_id = @intCast(r0 + i);
                    }
                }
            }
            return best_id;
        }
    }.run;

    // 6. Prefill prompt tokens
    const t_pf0 = nowUs(freq);
    var next_tok: u32 = 0;
    const gf_ptr: ?*gguf.GgufFile = if (gf_opt != null) &gf_opt.? else null;
    for (prompt_ids, 0..) |pid, pos| {
        const is_last = (pos + 1 == prompt_ids.len);
        next_tok = try stepForward(
            gf_ptr, embd_ti_opt, embd_f16_opt, raw_scratch, ctx, layers, &output_norm, lm_bos, lm_c_bos,
            &exe_qkv, &exe_o, &exe_gu, &exe_dlo,
            &buf_b0, &buf_b1, &buf_c_qkv, &buf_c_o, &buf_c_gu, &buf_c_dlo,
            k_cache, v_cache, scores, &x, &xn, &qkv, &attn_out, &o_out, &gu, &ffn_mid, &d_out, logits,
            pid, pos, vocab_size, rope_theta, rms_eps, is_last,
        );
    }
    const ttft_ms = (nowUs(freq) - t_pf0) / 1000.0;

    // 7. Autoregressive decode loop (greedy argmax, streaming live tokens!)
    var generated: usize = 0;
    const t_dec0 = nowUs(freq);
    var pos = prompt_ids.len;
    while (generated < max_new_tokens and pos < max_ctx) : (generated += 1) {
        if (next_tok == tok.eos_id or (tok.im_end_id != null and next_tok == tok.im_end_id.?)) break;
        writeStdout(tok.decodeToken(next_tok));
        next_tok = try stepForward(
            gf_ptr, embd_ti_opt, embd_f16_opt, raw_scratch, ctx, layers, &output_norm, lm_bos, lm_c_bos,
            &exe_qkv, &exe_o, &exe_gu, &exe_dlo,
            &buf_b0, &buf_b1, &buf_c_qkv, &buf_c_o, &buf_c_gu, &buf_c_dlo,
            k_cache, v_cache, scores, &x, &xn, &qkv, &attn_out, &o_out, &gu, &ffn_mid, &d_out, logits,
            next_tok, pos, vocab_size, rope_theta, rms_eps, true,
        );
        pos += 1;
    }
    const dec_ms = (nowUs(freq) - t_dec0) / 1000.0;
    const dec_tps = if (dec_ms > 0.0) @as(f64, @floatFromInt(generated)) * 1000.0 / dec_ms else 0.0;
    const pf_tps = if (ttft_ms > 0.0) @as(f64, @floatFromInt(prompt_ids.len)) * 1000.0 / ttft_ms else 0.0;

    printf("\n---\n[Qwen3-1.7B LIVE XDNA 2 NPU] load={d:.2}s | prompt={d} tok (TTFT={d:.1} ms, {d:.1} tok/s) | decode={d} tok ({d:.1} ms, {d:.2} tok/s)\n", .{
        load_s, prompt_ids.len, ttft_ms, pf_tps, generated, dec_ms, dec_tps,
    });
}
