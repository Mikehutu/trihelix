//! `trihelix-forge` Native `.xdna` v1 Quantizer & Inspector.
//!
//! Converts Qwen3 GGUF checkpoints into standalone, 4096B-aligned `.xdna` v1 files with:
//!   - Direct Universal Single-PDI IRON INT4 packing (`mi=8` & `mi=4`, zero load-time repacking!)
//!   - Optional per-group MSE-optimal BF16 scale search (default ON; `--fast` for naive `amax/7.5`)
//!   - `F16` token embeddings + `F32` RMSNorm weights + embedded BPE tokenizer blobs
//!   - Exact per-tensor & aggregate RMSE + cosine similarity telemetry

const std = @import("std");
const builtin = @import("builtin");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const gguf = @import("gguf.zig");
const q4 = @import("qwen4_ops.zig");
const xfmt = @import("xdna_format.zig");
const win = hrx.win;

fn writeStdout(s: []const u8) void {
    if (comptime builtin.is_test) return;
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

fn nowUs(freq: i64) f64 {
    var t: i64 = 0;
    if (comptime hrx.is_supported) _ = win.QueryPerformanceCounter(&t);
    return @as(f64, @floatFromInt(t)) * 1_000_000.0 / @as(f64, @floatFromInt(freq));
}

fn quantizeRowsCalibrated(
    pool: *q4.ThreadPool,
    gf: *gguf.GgufFile,
    ti: gguf.TensorInfo,
    row_start: usize,
    n_rows: usize,
    K: usize,
    mi: usize,
    raw_scratch: []u8,
    dst: []u8,
    mse_search: bool,
) !xfmt.QuantMetrics {
    const padded_rows = ((n_rows + mi - 1) / mi) * mi;
    const f32_all = try std.heap.c_allocator.alloc(f32, padded_rows * K);
    defer std.heap.c_allocator.free(f32_all);
    @memset(f32_all, 0.0);
    try gf.readRowsF32(ti, row_start, n_rows, raw_scratch, f32_all[0 .. n_rows * K]);

    const n_tiles = padded_rows / mi;
    const tb = iron.tileBytes(mi, K);
    const tile_mets = try std.heap.c_allocator.alloc(xfmt.QuantMetrics, n_tiles);
    defer std.heap.c_allocator.free(tile_mets);

    const Ctx = struct {
        src: []const f32,
        dst: []u8,
        mets: []xfmt.QuantMetrics,
        mi: usize,
        K: usize,
        tb: usize,
        mse: bool,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (t0..t1) |ti_i| {
                const s0 = ti_i * c.mi * c.K;
                c.mets[ti_i] = xfmt.quantizeTileF32Calibrated(
                    c.src[s0 .. s0 + c.mi * c.K],
                    c.dst[ti_i * c.tb .. (ti_i + 1) * c.tb],
                    c.mi,
                    c.K,
                    c.mse,
                );
            }
        }
    };
    const ctx = Ctx{ .src = f32_all, .dst = dst, .mets = tile_mets, .mi = mi, .K = K, .tb = tb, .mse = mse_search };
    pool.parallelForStep(n_tiles, 1, Ctx.run, @ptrCast(&ctx));

    var tot = xfmt.QuantMetrics{};
    for (tile_mets) |m| tot.merge(m);
    return tot;
}

fn quantizeRowsDualInt8(
    pool: *q4.ThreadPool,
    gf: *gguf.GgufFile,
    ti: gguf.TensorInfo,
    row_start: usize,
    n_rows: usize,
    K: usize,
    mi: usize,
    raw_scratch: []u8,
    dst_hi: []u8,
    dst_lo: []u8,
    mse_search: bool,
) !xfmt.QuantMetrics {
    const padded_rows = ((n_rows + mi - 1) / mi) * mi;
    const f32_all = try std.heap.c_allocator.alloc(f32, padded_rows * K);
    defer std.heap.c_allocator.free(f32_all);
    @memset(f32_all, 0.0);
    try gf.readRowsF32(ti, row_start, n_rows, raw_scratch, f32_all[0 .. n_rows * K]);

    const n_tiles = padded_rows / mi;
    const tb = iron.tileBytes(mi, K);
    const tile_mets = try std.heap.c_allocator.alloc(xfmt.QuantMetrics, n_tiles);
    defer std.heap.c_allocator.free(tile_mets);

    const Ctx = struct {
        src: []const f32,
        d_hi: []u8,
        d_lo: []u8,
        mets: []xfmt.QuantMetrics,
        mi: usize,
        K: usize,
        tb: usize,
        mse: bool,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            var res_scr: [32768]f32 = undefined;
            for (t0..t1) |ti_i| {
                const s0 = ti_i * c.mi * c.K;
                c.mets[ti_i] = xfmt.quantizeTileF32DualInt8(
                    c.src[s0 .. s0 + c.mi * c.K],
                    c.d_hi[ti_i * c.tb .. (ti_i + 1) * c.tb],
                    c.d_lo[ti_i * c.tb .. (ti_i + 1) * c.tb],
                    res_scr[0 .. c.mi * c.K],
                    c.mi,
                    c.K,
                    c.mse,
                );
            }
        }
    };
    const ctx = Ctx{ .src = f32_all, .d_hi = dst_hi, .d_lo = dst_lo, .mets = tile_mets, .mi = mi, .K = K, .tb = tb, .mse = mse_search };
    pool.parallelForStep(n_tiles, 1, Ctx.run, @ptrCast(&ctx));

    var tot = xfmt.QuantMetrics{};
    for (tile_mets) |m| tot.merge(m);
    return tot;
}

fn serializeTokenizerBlobs(a: std.mem.Allocator, gf: *const gguf.GgufFile) !struct { vocab: []u8, merges: []u8 } {
    const toks_kv = gf.getKv("tokenizer.ggml.tokens") orelse return error.MissingTokenizer;
    const toks = switch (toks_kv) {
        .str_arr => |arr| arr,
        else => return error.InvalidTokenizer,
    };
    const merges_arr: [][]u8 = if (gf.getKv("tokenizer.ggml.merges")) |mkv| switch (mkv) {
        .str_arr => |arr| arr,
        else => &.{},
    } else &.{};
    const ttypes: []i32 = if (gf.getKv("tokenizer.ggml.token_type")) |tkv| switch (tkv) {
        .i32_arr => |arr| arr,
        else => &.{},
    } else &.{};

    var vbuf: std.ArrayList(u8) = .empty;
    errdefer vbuf.deinit(a);
    var cnt_b: [4]u8 = undefined;
    std.mem.writeInt(u32, &cnt_b, @intCast(toks.len), .little);
    try vbuf.appendSlice(a, &cnt_b);
    for (toks, 0..) |piece, idx| {
        const tt: i32 = if (idx < ttypes.len) ttypes[idx] else 1;
        const is_sp: u8 = if (tt == 3 or tt == 4) 1 else 0;
        var hdr: [3]u8 = undefined;
        hdr[0] = is_sp;
        std.mem.writeInt(u16, hdr[1..3], @intCast(piece.len), .little);
        try vbuf.appendSlice(a, &hdr);
        try vbuf.appendSlice(a, piece);
    }

    var mbuf: std.ArrayList(u8) = .empty;
    errdefer mbuf.deinit(a);
    std.mem.writeInt(u32, &cnt_b, @intCast(merges_arr.len), .little);
    try mbuf.appendSlice(a, &cnt_b);
    for (merges_arr) |ms| {
        var lh: [2]u8 = undefined;
        std.mem.writeInt(u16, &lh, @intCast(ms.len), .little);
        try mbuf.appendSlice(a, &lh);
        try mbuf.appendSlice(a, ms);
    }

    return .{
        .vocab = try vbuf.toOwnedSlice(a),
        .merges = try mbuf.toOwnedSlice(a),
    };
}

/// Quantize a Qwen3-1.7B GGUF checkpoint into a standalone 4096B-aligned `.xdna` v1 checkpoint!
pub fn runQuantizeQwen3(
    a: std.mem.Allocator,
    freq: i64,
    gguf_path: [*:0]const u8,
    out_path: [*:0]const u8,
    mse_search: bool,
) !void {
    const t0 = nowUs(freq);
    var gf = try gguf.GgufFile.openWithMeta(a, gguf_path);
    defer gf.close();

    const n_layers: usize = gf.getU32("qwen3.block_count") orelse 28;
    const hidden: usize = gf.getU32("qwen3.embedding_length") orelse 2048;
    const ffn_dim: usize = gf.getU32("qwen3.feed_forward_length") orelse 6144;
    const n_heads: usize = gf.getU32("qwen3.attention.head_count") orelse 16;
    const n_kv: usize = gf.getU32("qwen3.attention.head_count_kv") orelse 8;
    const head_dim: usize = gf.getU32("qwen3.attention.key_length") orelse 128;
    const rope_theta: f32 = gf.getF32("qwen3.rope.freq_base") orelse 1_000_000.0;
    const rms_eps: f32 = gf.getF32("qwen3.attention.layer_norm_rms_epsilon") orelse 1e-6;
    const bos_id: u32 = gf.getU32("tokenizer.ggml.bos_token_id") orelse 151643;
    const eos_id: u32 = gf.getU32("tokenizer.ggml.eos_token_id") orelse 151645;

    const embd_ti = gf.findTensor("token_embd.weight") orelse return error.MissingEmbeddings;
    const vocab_size: usize = @intCast(embd_ti.dims[1]);

    printf("[trihelix-forge] Quantizing Qwen3 ({d}L, H={d}, FF={d}, V={d}) -> .xdna v1 (mode={s})...\n", .{
        n_layers, hidden, ffn_dim, vocab_size, if (mse_search) "MSE-Calibrated IRON INT4" else "Fast amax/7.5 IRON INT4",
    });

    var pool = q4.ThreadPool{};
    pool.init(16);
    defer pool.deinit();

    var wr = xfmt.XdnaWriter.init(a, (if (mse_search) xfmt.FLAG_MSE_CALIBRATED else 0) | xfmt.FLAG_HAS_TOKENIZER);
    defer wr.deinit();

    try wr.addKvStr("arch", "qwen3");
    try wr.addKvStr("quant_recipe", if (mse_search) "iron_int4_mse_v1" else "iron_int4_fast_v1");
    try wr.addKvU32("n_layers", @intCast(n_layers));
    try wr.addKvU32("hidden", @intCast(hidden));
    try wr.addKvU32("ffn_dim", @intCast(ffn_dim));
    try wr.addKvU32("n_heads", @intCast(n_heads));
    try wr.addKvU32("n_kv", @intCast(n_kv));
    try wr.addKvU32("head_dim", @intCast(head_dim));
    try wr.addKvU32("vocab_size", @intCast(vocab_size));
    try wr.addKvU32("bos_id", bos_id);
    try wr.addKvU32("eos_id", eos_id);
    try wr.addKvF32("rope_theta", rope_theta);
    try wr.addKvF32("rms_eps", rms_eps);

    var owned_blobs: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_blobs.items) |b| a.free(b);
        owned_blobs.deinit(a);
    }
    var owned_names: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_names.items) |nm| a.free(nm);
        owned_names.deinit(a);
    }

    // 1. Embed BPE tokenizer blobs (standalone checkpoint!)
    const tok_blobs = try serializeTokenizerBlobs(a, &gf);
    try owned_blobs.append(a, tok_blobs.vocab);
    try owned_blobs.append(a, tok_blobs.merges);
    try wr.addTensor("tok.vocab", .raw_bytes, &.{@intCast(tok_blobs.vocab.len)}, tok_blobs.vocab, 0.0, 1.0);
    try wr.addTensor("tok.merges", .raw_bytes, &.{@intCast(tok_blobs.merges.len)}, tok_blobs.merges, 0.0, 1.0);

    // 2. Pack token_embd as F16 (for instant mmap lookup!)
    const raw_scratch = try a.alloc(u8, 128 * 1024 * 1024);
    defer a.free(raw_scratch);
    {
        const emb_f16_bytes = try a.alloc(u8, vocab_size * hidden * 2);
        try owned_blobs.append(a, emb_f16_bytes);
        const emb_f16: [*]f16 = @ptrCast(@alignCast(emb_f16_bytes.ptr));
        const row_chunk: usize = 4096;
        const f32_tmp = try a.alloc(f32, row_chunk * hidden);
        defer a.free(f32_tmp);
        var r0: usize = 0;
        while (r0 < vocab_size) {
            const nr = @min(row_chunk, vocab_size - r0);
            try gf.readRowsF32(embd_ti, r0, nr, raw_scratch, f32_tmp[0 .. nr * hidden]);
            q4.storeF32ToF16(emb_f16[r0 * hidden .. (r0 + nr) * hidden], f32_tmp[0 .. nr * hidden]);
            r0 += nr;
        }
        try wr.addTensor("token_embd.f16", .f16, &.{ @intCast(vocab_size), @intCast(hidden) }, emb_f16_bytes, 0.0, 1.0);
    }

    // 3. Quantize all 28 layers into native Universal Single-PDI IRON INT4 blobs + F32 norms!
    var agg_met = xfmt.QuantMetrics{};
    const qkv_bytes = iron.matrixBytes(4096, hidden);
    const o_bytes = iron.matrixBytes(hidden, hidden);
    const gu_bytes = iron.matrixBytes(2 * ffn_dim, hidden);
    const dlo_bytes = iron.matrixBytes(hidden, 4096);
    const dhi_bytes = iron.matrixBytes(hidden, 2048);

    for (0..n_layers) |l| {
        var nb: [96]u8 = undefined;

        // Norms (F32)
        const norm_specs = [_][2][]const u8{
            .{ "blk.{d}.attn_norm.weight", "blk.{d}.attn_norm" },
            .{ "blk.{d}.ffn_norm.weight", "blk.{d}.ffn_norm" },
            .{ "blk.{d}.attn_q_norm.weight", "blk.{d}.q_norm" },
            .{ "blk.{d}.attn_k_norm.weight", "blk.{d}.k_norm" },
        };
        const norm_lens = [4]usize{ hidden, hidden, head_dim, head_dim };
        for (norm_specs, norm_lens) |ns, nlen| {
            const gname = if (ns[0][8] == 'a' and ns[0][13] == 'n')
                try std.fmt.bufPrint(&nb, "blk.{d}.attn_norm.weight", .{l})
            else if (ns[0][8] == 'f')
                try std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.weight", .{l})
            else if (ns[0][13] == 'q')
                try std.fmt.bufPrint(&nb, "blk.{d}.attn_q_norm.weight", .{l})
            else
                try std.fmt.bufPrint(&nb, "blk.{d}.attn_k_norm.weight", .{l});
            const blob = try a.alloc(u8, nlen * 4);
            try owned_blobs.append(a, blob);
            const fptr: [*]f32 = @ptrCast(@alignCast(blob.ptr));
            try gf.readRowsF32(gf.findTensor(gname).?, 0, 1, raw_scratch, fptr[0..nlen]);
            const xname = if (ns[1][8] == 'a')
                try std.fmt.allocPrint(a, "blk.{d}.attn_norm", .{l})
            else if (ns[1][8] == 'f')
                try std.fmt.allocPrint(a, "blk.{d}.ffn_norm", .{l})
            else if (ns[1][8] == 'q')
                try std.fmt.allocPrint(a, "blk.{d}.q_norm", .{l})
            else
                try std.fmt.allocPrint(a, "blk.{d}.k_norm", .{l});
            try owned_names.append(a, xname);
            try wr.addTensor(xname, .f32, &.{@intCast(nlen)}, blob, 0.0, 1.0);
        }

        // Fused QKV (4096 x 2048, mi=8)
        {
            const buf = try a.alloc(u8, qkv_bytes);
            try owned_blobs.append(a, buf);
            const qb = iron.matrixBytes(2048, hidden);
            const kb = iron.matrixBytes(1024, hidden);
            var m = try quantizeRowsCalibrated(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_q.weight", .{l})).?, 0, 2048, hidden, 8, raw_scratch, buf[0..qb], mse_search);
            m.merge(try quantizeRowsCalibrated(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_k.weight", .{l})).?, 0, 1024, hidden, 8, raw_scratch, buf[qb .. qb + kb], mse_search));
            m.merge(try quantizeRowsCalibrated(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_v.weight", .{l})).?, 0, 1024, hidden, 8, raw_scratch, buf[qb + kb ..], mse_search));
            agg_met.merge(m);
            const xname = try std.fmt.allocPrint(a, "blk.{d}.qkv.iron", .{l});
            try owned_names.append(a, xname);
            try wr.addTensor(xname, .iron_int4_mi8, &.{ 4096, @intCast(hidden) }, buf, m.rmse(), m.cosine());
        }

        // O (2048 x 2048, mi=8)
        {
            const buf = try a.alloc(u8, o_bytes);
            try owned_blobs.append(a, buf);
            const m = try quantizeRowsCalibrated(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_output.weight", .{l})).?, 0, hidden, hidden, 8, raw_scratch, buf, mse_search);
            agg_met.merge(m);
            const xname = try std.fmt.allocPrint(a, "blk.{d}.o.iron", .{l});
            try owned_names.append(a, xname);
            try wr.addTensor(xname, .iron_int4_mi8, &.{ @intCast(hidden), @intCast(hidden) }, buf, m.rmse(), m.cosine());
        }

        // Fused Gate+Up (12288 x 2048, mi=8)
        {
            const buf = try a.alloc(u8, gu_bytes);
            try owned_blobs.append(a, buf);
            const half_b = iron.matrixBytes(ffn_dim, hidden);
            var m = try quantizeRowsCalibrated(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate.weight", .{l})).?, 0, ffn_dim, hidden, 8, raw_scratch, buf[0..half_b], mse_search);
            m.merge(try quantizeRowsCalibrated(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_up.weight", .{l})).?, 0, ffn_dim, hidden, 8, raw_scratch, buf[half_b..], mse_search));
            agg_met.merge(m);
            const xname = try std.fmt.allocPrint(a, "blk.{d}.gu.iron", .{l});
            try owned_names.append(a, xname);
            try wr.addTensor(xname, .iron_int4_mi8, &.{ @intCast(2 * ffn_dim), @intCast(hidden) }, buf, m.rmse(), m.cosine());
        }

        // Split Down: down_lo (2048 x 4096, mi=4) + down_hi (2048 x 2048, mi=8)
        {
            const buf_lo = try a.alloc(u8, dlo_bytes);
            const buf_hi = try a.alloc(u8, dhi_bytes);
            try owned_blobs.append(a, buf_lo);
            try owned_blobs.append(a, buf_hi);

            const f32_dn = try a.alloc(f32, hidden * ffn_dim);
            defer a.free(f32_dn);
            try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down.weight", .{l})).?, 0, hidden, raw_scratch, f32_dn);

            const n_lo_tiles = hidden / 4;
            const n_hi_tiles = hidden / 8;
            const lo_mets = try a.alloc(xfmt.QuantMetrics, n_lo_tiles);
            defer a.free(lo_mets);
            const hi_mets = try a.alloc(xfmt.QuantMetrics, n_hi_tiles);
            defer a.free(hi_mets);

            const SplitCtx = struct {
                src: []const f32,
                dst_lo: []u8,
                dst_hi: []u8,
                lo_m: []xfmt.QuantMetrics,
                hi_m: []xfmt.QuantMetrics,
                mse: bool,
                fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const tb_lo = iron.tileBytes(4, 4096);
                    const tb_hi = iron.tileBytes(8, 2048);
                    var lo_tmp: [4 * 4096]f32 = undefined;
                    var hi_tmp: [8 * 2048]f32 = undefined;
                    for (g0..g1) |gi| {
                        const row0 = gi * 8;
                        for (0..2) |h| {
                            for (0..4) |r| {
                                @memcpy(lo_tmp[r * 4096 .. (r + 1) * 4096], c.src[(row0 + h * 4 + r) * 6144 ..][0..4096]);
                            }
                            const t_lo = gi * 2 + h;
                            c.lo_m[t_lo] = xfmt.quantizeTileF32Calibrated(&lo_tmp, c.dst_lo[t_lo * tb_lo .. (t_lo + 1) * tb_lo], 4, 4096, c.mse);
                        }
                        for (0..8) |r| {
                            @memcpy(hi_tmp[r * 2048 .. (r + 1) * 2048], c.src[(row0 + r) * 6144 + 4096 ..][0..2048]);
                        }
                        c.hi_m[gi] = xfmt.quantizeTileF32Calibrated(&hi_tmp, c.dst_hi[gi * tb_hi .. (gi + 1) * tb_hi], 8, 2048, c.mse);
                    }
                }
            };
            const sctx = SplitCtx{ .src = f32_dn, .dst_lo = buf_lo, .dst_hi = buf_hi, .lo_m = lo_mets, .hi_m = hi_mets, .mse = mse_search };
            pool.parallelForStep(n_hi_tiles, 1, SplitCtx.run, @ptrCast(&sctx));

            var m_lo = xfmt.QuantMetrics{};
            for (lo_mets) |m| m_lo.merge(m);
            var m_hi = xfmt.QuantMetrics{};
            for (hi_mets) |m| m_hi.merge(m);
            agg_met.merge(m_lo);
            agg_met.merge(m_hi);

            const n_lo = try std.fmt.allocPrint(a, "blk.{d}.down_lo.iron", .{l});
            const n_hi = try std.fmt.allocPrint(a, "blk.{d}.down_hi.iron", .{l});
            try owned_names.append(a, n_lo);
            try owned_names.append(a, n_hi);
            try wr.addTensor(n_lo, .iron_int4_mi4, &.{ @intCast(hidden), 4096 }, buf_lo, m_lo.rmse(), m_lo.cosine());
            try wr.addTensor(n_hi, .iron_int4_mi8, &.{ @intCast(hidden), 2048 }, buf_hi, m_hi.rmse(), m_hi.cosine());
        }
    }

    // 4. Final output_norm (F32) + 13-chunk LM head (12288 x 2048, mi=8)
    {
        const blob = try a.alloc(u8, hidden * 4);
        try owned_blobs.append(a, blob);
        const fptr: [*]f32 = @ptrCast(@alignCast(blob.ptr));
        try gf.readRowsF32(gf.findTensor("output_norm.weight").?, 0, 1, raw_scratch, fptr[0..hidden]);
        try wr.addTensor("output_norm", .f32, &.{@intCast(hidden)}, blob, 0.0, 1.0);
    }

    const lm_ti = gf.findTensor("output.weight") orelse embd_ti;
    const lm_chunk_rows: usize = 12288;
    const n_lm_chunks = (vocab_size + lm_chunk_rows - 1) / lm_chunk_rows;
    const lm_chunk_bytes = iron.matrixBytes(lm_chunk_rows, hidden);
    for (0..n_lm_chunks) |c| {
        const buf = try a.alloc(u8, lm_chunk_bytes);
        try owned_blobs.append(a, buf);
        iron.fillConstantTiles(buf, lm_chunk_rows, hidden, 8, 0, 0.0);
        const r0 = c * lm_chunk_rows;
        const nr = @min(lm_chunk_rows, vocab_size - r0);
        const m = try quantizeRowsCalibrated(&pool, &gf, lm_ti, r0, nr, hidden, 8, raw_scratch, buf, mse_search);
        agg_met.merge(m);
        const xname = try std.fmt.allocPrint(a, "lm_head.chunk.{d}", .{c});
        try owned_names.append(a, xname);
        try wr.addTensor(xname, .iron_int4_mi8, &.{ lm_chunk_rows, @intCast(hidden) }, buf, m.rmse(), m.cosine());
    }

    const total_bytes = try wr.writeToWinFile(out_path);
    const dt_s = (nowUs(freq) - t0) / 1_000_000.0;
    printf(
        "[trihelix-forge] DONE in {d:.2} s | file={d:.2} MB ({d} tensors, 4096B-aligned) | agg RMSE={d:.6} | agg cos={d:.6}\n",
        .{ dt_s, @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0), wr.tensors.items.len, agg_met.rmse(), agg_met.cosine() },
    );
}

// =============================================================================
// Qwen4-35B-A3B (`qwen4exp`) Streaming `.xdna` v1 Quantizer (~1.5 GB Peak RAM!)
// =============================================================================

fn quantizeF32ToQ8(src: []const f32, dst: []u8, n_rows: usize, K: usize) void {
    const nb = K / 32;
    const rb = nb * 34;
    for (0..n_rows) |r| {
        for (0..nb) |b| {
            const s = src[r * K + b * 32 .. r * K + (b + 1) * 32];
            var amax: f32 = 0.0;
            for (s) |v| amax = @max(amax, @abs(v));
            const d: f32 = amax / 127.0;
            const d_f16: f16 = @floatCast(d);
            const bp = dst.ptr + r * rb + b * 34;
            std.mem.writeInt(u16, bp[0..2], @bitCast(d_f16), .little);
            const inv: f32 = if (amax > 1e-30) 127.0 / amax else 0.0;
            const qs: [*]i8 = @ptrCast(bp + 2);
            for (0..32) |i| {
                const q = std.math.clamp(@as(i32, @intFromFloat(@round(s[i] * inv))), -127, 127);
                qs[i] = @intCast(q);
            }
        }
    }
}

fn loadTensorAsQ8(a: std.mem.Allocator, gf: *gguf.GgufFile, name: []const u8, _: usize, _: usize) ![]u8 {
    const ti = gf.findTensor(name) orelse return error.TensorNotFound;
    const K = ti.ne0();
    const n_rows = ti.ne1();
    const rb = (K / 32) * 34;
    const dst = try a.alloc(u8, n_rows * rb);
    errdefer a.free(dst);
    if (ti.ggml_type == .Q8_0) {
        try gf.reader.seekTo(ti.data_offset);
        try gf.reader.readExact(dst);
        return dst;
    }
    const raw_row = try a.alloc(u8, try ti.ggml_type.rowBytes(K));
    defer a.free(raw_row);
    const f32_row = try a.alloc(f32, K);
    defer a.free(f32_row);
    for (0..n_rows) |r| {
        try gf.readRowsF32(ti, r, 1, raw_row, f32_row);
        quantizeF32ToQ8(f32_row, dst[r * rb .. (r + 1) * rb], 1, K);
    }
    return dst;
}

fn loadTensorAsQ8Planar(a: std.mem.Allocator, gf: *gguf.GgufFile, name: []const u8, _: usize, _: usize) ![]u8 {
    const ti = gf.findTensor(name) orelse return error.TensorNotFound;
    const K = ti.ne0();
    const n_rows = ti.ne1();
    const tmp = try loadTensorAsQ8(a, gf, name, n_rows, K);
    defer a.free(tmp);
    const dst = try a.alloc(u8, tmp.len);
    q4.packQ8ToPlanar(tmp, dst, n_rows, K);
    return dst;
}

fn quantizeExpertsStridedCalibrated(
    pool: *q4.ThreadPool,
    ggml_type: gguf.GgmlType,
    raw_all: []const u8,
    n_exp: usize,
    M_exp: usize,
    K: usize,
    mi: usize,
    slab_bytes: usize,
    dst_all: []u8,
    dst_stride: usize,
    dst_offset: usize,
    mse_search: bool,
) !xfmt.QuantMetrics {
    const rb = try ggml_type.rowBytes(K);
    const exp_raw_bytes = M_exp * rb;
    const exp_mets = try std.heap.c_allocator.alloc(xfmt.QuantMetrics, n_exp);
    defer std.heap.c_allocator.free(exp_mets);

    const Ctx = struct {
        gt: gguf.GgmlType,
        raw: []const u8,
        dst: []u8,
        mets: []xfmt.QuantMetrics,
        exp_raw: usize,
        rb: usize,
        M_exp: usize,
        K: usize,
        mi: usize,
        slab_b: usize,
        stride: usize,
        off: usize,
        mse: bool,
        fn run(e0: usize, e1: usize, p: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(p));
            var f32_tile: [32768]f32 = undefined;
            const tb = iron.tileBytes(c.mi, c.K);
            const n_tiles = c.M_exp / c.mi;
            for (e0..e1) |e| {
                const src_e = c.raw[e * c.exp_raw .. (e + 1) * c.exp_raw];
                const dst_e = c.dst[e * c.stride + c.off .. e * c.stride + c.off + c.slab_b];
                var em = xfmt.QuantMetrics{};
                for (0..n_tiles) |t| {
                    for (0..c.mi) |r| {
                        const gr = t * c.mi + r;
                        gguf.dequantizeRow(c.gt, src_e[gr * c.rb .. (gr + 1) * c.rb], f32_tile[r * c.K .. (r + 1) * c.K]) catch unreachable;
                    }
                    em.merge(xfmt.quantizeTileF32Calibrated(f32_tile[0 .. c.mi * c.K], dst_e[t * tb .. (t + 1) * tb], c.mi, c.K, c.mse));
                }
                c.mets[e] = em;
            }
        }
    };
    const qctx = Ctx{
        .gt = ggml_type,
        .raw = raw_all,
        .dst = dst_all,
        .mets = exp_mets,
        .exp_raw = exp_raw_bytes,
        .rb = rb,
        .M_exp = M_exp,
        .K = K,
        .mi = mi,
        .slab_b = slab_bytes,
        .stride = dst_stride,
        .off = dst_offset,
        .mse = mse_search,
    };
    pool.parallelForStep(n_exp, 1, Ctx.run, @ptrCast(&qctx));

    var tot = xfmt.QuantMetrics{};
    for (exp_mets) |m| tot.merge(m);
    return tot;
}

/// Orthonormal 128-point Walsh-Hadamard + Rademacher sign (`su`, `sv`) expert quantizer (`W = diag(sv) H M H diag(su)`):
/// Computes `M = H_128 * diag(sv) * W * diag(su) * H_128` across all `n_exp` experts in parallel, flattening both
/// weight outliers and runtime INT8 activation spikes before Group-32 MSE IRON INT4 quantization!
fn quantizeExpertsStridedRotatedCalibrated(
    pool: *q4.ThreadPool,
    ggml_type: gguf.GgmlType,
    raw_all: []const u8,
    n_exp: usize,
    M_exp: usize,
    K: usize,
    mi: usize,
    slab_bytes: usize,
    su: []const f32,
    sv: []const f32,
    dst_all: []u8,
    dst_stride: usize,
    dst_offset: usize,
    mse_search: bool,
) !xfmt.QuantMetrics {
    const rb = try ggml_type.rowBytes(K);
    const exp_raw_bytes = M_exp * rb;
    const exp_mets = try std.heap.c_allocator.alloc(xfmt.QuantMetrics, n_exp);
    defer std.heap.c_allocator.free(exp_mets);

    const Ctx = struct {
        gt: gguf.GgmlType,
        raw: []const u8,
        dst: []u8,
        su_p: []const f32,
        sv_p: []const f32,
        mets: []xfmt.QuantMetrics,
        exp_raw: usize,
        rb: usize,
        M_exp: usize,
        K: usize,
        mi: usize,
        slab_b: usize,
        stride: usize,
        off: usize,
        mse: bool,
        fn run(e0: usize, e1: usize, p: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(p));
            const mat = std.heap.c_allocator.alloc(f32, c.M_exp * c.K) catch unreachable;
            defer std.heap.c_allocator.free(mat);
            var col_buf: [128]f32 = undefined;
            const tb = iron.tileBytes(c.mi, c.K);
            const n_tiles = c.M_exp / c.mi;

            for (e0..e1) |e| {
                const src_e = c.raw[e * c.exp_raw .. (e + 1) * c.exp_raw];
                const dst_e = c.dst[e * c.stride + c.off .. e * c.stride + c.off + c.slab_b];
                for (0..c.M_exp) |r| {
                    const row = mat[r * c.K .. (r + 1) * c.K];
                    gguf.dequantizeRow(c.gt, src_e[r * c.rb .. (r + 1) * c.rb], row) catch unreachable;
                    const svr = c.sv_p[r];
                    for (0..c.K) |col| row[col] *= svr * c.su_p[col];
                    var cb: usize = 0;
                    while (cb < c.K) : (cb += 128) q4.fwht128(row[cb..][0..128]);
                }
                var rb_i: usize = 0;
                while (rb_i < c.M_exp) : (rb_i += 128) {
                    for (0..c.K) |col| {
                        for (0..128) |k| col_buf[k] = mat[(rb_i + k) * c.K + col];
                        q4.fwht128(&col_buf);
                        for (0..128) |k| mat[(rb_i + k) * c.K + col] = col_buf[k];
                    }
                }
                var em = xfmt.QuantMetrics{};
                for (0..n_tiles) |t| {
                    const s0 = t * c.mi * c.K;
                    em.merge(xfmt.quantizeTileF32Calibrated(mat[s0 .. s0 + c.mi * c.K], dst_e[t * tb .. (t + 1) * tb], c.mi, c.K, c.mse));
                }
                c.mets[e] = em;
            }
        }
    };
    const qctx = Ctx{
        .gt = ggml_type,
        .raw = raw_all,
        .dst = dst_all,
        .su_p = su,
        .sv_p = sv,
        .mets = exp_mets,
        .exp_raw = exp_raw_bytes,
        .rb = rb,
        .M_exp = M_exp,
        .K = K,
        .mi = mi,
        .slab_b = slab_bytes,
        .stride = dst_stride,
        .off = dst_offset,
        .mse = mse_search,
    };
    pool.parallelForStep(n_exp, 1, Ctx.run, @ptrCast(&qctx));

    var tot = xfmt.QuantMetrics{};
    for (exp_mets) |m| tot.merge(m);
    return tot;
}

fn writeGgufF32Tensor(
    a: std.mem.Allocator,
    sw: *xfmt.StreamingXdnaWriter,
    gf: *gguf.GgufFile,
    gguf_name: []const u8,
    xdna_name: []const u8,
    _: usize,
    _: usize,
    raw_scratch: []u8,
) !void {
    const ti = gf.findTensor(gguf_name) orelse return error.TensorNotFound;
    const ne0 = ti.ne0();
    var n_rows: usize = 1;
    var dims_u32: [4]u32 = .{ 0, 0, 0, 0 };
    const nd: usize = @intCast(@min(ti.n_dims, 4));
    for (0..nd) |d| {
        if (d > 0) n_rows *= @intCast(ti.dims[d]);
        dims_u32[nd - 1 - d] = @intCast(ti.dims[d]);
    }
    const elems = n_rows * ne0;
    const buf = try a.alloc(u8, elems * 4);
    defer a.free(buf);
    const fptr: [*]f32 = @ptrCast(@alignCast(buf.ptr));
    try gf.readRowsF32(ti, 0, n_rows, raw_scratch, fptr[0..elems]);
    try sw.writeTensor(xdna_name, .f32, dims_u32[0..nd], buf, 0.0, 1.0);
}

/// Stream-quantize `Qwen4-35B-A3B` (`qwen4exp`, 40L + 256 experts/L + built-in `blk.40` MTP +
/// 248K LM head + PLE + embedded BPE tokenizer) into a single standalone ~21.3 GB `.xdna` v1 file!
/// Uses < 1.5 GB peak RAM by streaming each layer directly to disk.
pub fn runQuantizeQwen4(
    a: std.mem.Allocator,
    freq: i64,
    gguf_path: [*:0]const u8,
    out_path: [*:0]const u8,
    mse_search: bool,
) !void {
    const t0 = nowUs(freq);
    var gf = try gguf.GgufFile.openWithMeta(a, gguf_path);
    defer gf.close();

    const N_LAYERS: usize = 40;
    const HIDDEN: usize = 2048;
    const HC: usize = 4;
    const HC_DIM: usize = HC * HIDDEN; // 8192
    const HC_LR: usize = 256;
    const N_EXP: usize = 256;
    const EXP_FF: usize = 512;
    const EXP_SLAB_BYTES: usize = iron.matrixBytes(EXP_FF, HIDDEN); // 589,824 B
    const GU_BYTES: usize = (N_EXP + 1) * 2 * EXP_SLAB_BYTES; // 303,169,536 B
    const DN_BYTES: usize = N_EXP * EXP_SLAB_BYTES; // 150,994,944 B
    const LM_CHUNK: usize = 12288;

    const embd_ti = gf.findTensor("token_embd.weight") orelse return error.MissingEmbeddings;
    const vocab_size: usize = @intCast(embd_ti.dims[1]);
    const rms_eps: f32 = gf.getF32("qwen4exp.attention.layer_norm_rms_epsilon") orelse 1e-6;
    const rope_theta: f32 = gf.getF32("qwen4exp.rope.freq_base") orelse 10_000_000.0;
    const n_rot: u32 = gf.getU32("qwen4exp.rope.dimension_count") orelse 64;
    const bos_id: u32 = gf.getU32("tokenizer.ggml.bos_token_id") orelse 248044;
    const eos_id: u32 = gf.getU32("tokenizer.ggml.eos_token_id") orelse 248046;
    const has_ple: bool = gf.getKv("qwen4exp.ple.layer_multipliers") != null;
    const ple_eos_id: u32 = gf.getU32("qwen4exp.ple.eos_token_id") orelse 248044;
    const has_mtp: bool = gf.findTensor("blk.40.nextn.eh_proj.weight") != null;
    const n_lm_chunks: usize = (vocab_size + LM_CHUNK - 1) / LM_CHUNK;

    printf("[trihelix-forge] Stream-quantizing Qwen4-35B-A3B (40L, 256 exp/L, MTP={}, PLE={}, V={d}) -> .xdna v2 (Q8-Dense + Exact-F32-Router + WHT128-Experts, mse={})...\n", .{
        has_mtp, has_ple, vocab_size, mse_search,
    });

    var pool = q4.ThreadPool{};
    pool.init(16);
    defer pool.deinit();

    var sw = try xfmt.StreamingXdnaWriter.initWinFile(
        a,
        out_path,
        (if (mse_search) xfmt.FLAG_MSE_CALIBRATED else 0) | xfmt.FLAG_HAS_TOKENIZER | xfmt.FLAG_Q8_DENSE | xfmt.FLAG_WHT128_EXPERTS,
        2 * 1024 * 1024, // 2 MB reserved header+KV+table -> >16,000 tensors headroom
    );
    defer sw.deinit();

    try sw.addKvStr("arch", "qwen4exp");
    try sw.addKvStr("quant_recipe", "q8_dense_wht128_v2");
    try sw.addKvU32("n_layers", N_LAYERS);
    try sw.addKvU32("hidden", HIDDEN);
    try sw.addKvU32("ffn_dim", EXP_FF);
    try sw.addKvU32("n_exp", N_EXP);
    try sw.addKvU32("vocab_size", @intCast(vocab_size));
    try sw.addKvU32("bos_id", bos_id);
    try sw.addKvU32("eos_id", eos_id);
    try sw.addKvF32("rope_theta", rope_theta);
    try sw.addKvF32("rms_eps", rms_eps);
    try sw.addKvU32("n_rot", n_rot);
    try sw.addKvU32("has_ple", if (has_ple) 1 else 0);
    try sw.addKvU32("ple_eos_id", ple_eos_id);
    try sw.addKvU32("has_mtp", if (has_mtp) 1 else 0);
    try sw.addKvU32("n_lm_chunks", @intCast(n_lm_chunks));

    // 1. Embedded BPE tokenizer
    {
        const tok_blobs = try serializeTokenizerBlobs(a, &gf);
        defer a.free(tok_blobs.vocab);
        defer a.free(tok_blobs.merges);
        try sw.writeTensor("tok.vocab", .raw_bytes, &.{@intCast(tok_blobs.vocab.len)}, tok_blobs.vocab, 0.0, 1.0);
        try sw.writeTensor("tok.merges", .raw_bytes, &.{@intCast(tok_blobs.merges.len)}, tok_blobs.merges, 0.0, 1.0);
    }

    const raw_scratch = try a.alloc(u8, 64 * 1024 * 1024);
    defer a.free(raw_scratch);

    // 2. Token embeddings as F16 (248,320 x 2048 = 970 MB, instant mmap lookup!)
    {
        const emb_f16_bytes = try a.alloc(u8, vocab_size * HIDDEN * 2);
        defer a.free(emb_f16_bytes);
        const emb_f16: [*]f16 = @ptrCast(@alignCast(emb_f16_bytes.ptr));
        const row_chunk: usize = 4096;
        const f32_tmp = try a.alloc(f32, row_chunk * HIDDEN);
        defer a.free(f32_tmp);
        var r0: usize = 0;
        while (r0 < vocab_size) {
            const nr = @min(row_chunk, vocab_size - r0);
            try gf.readRowsF32(embd_ti, r0, nr, raw_scratch, f32_tmp[0 .. nr * HIDDEN]);
            q4.storeF32ToF16(emb_f16[r0 * HIDDEN .. (r0 + nr) * HIDDEN], f32_tmp[0 .. nr * HIDDEN]);
            r0 += nr;
        }
        try sw.writeTensor("token_embd.f16", .f16, &.{ @intCast(vocab_size), HIDDEN }, emb_f16_bytes, 0.0, 1.0);
    }

    // 3. PLE (`blk.1`) weights + metadata arrays
    if (has_ple) {
        var ple_meta: [35]u64 = @splat(0);
        if (gf.getKv("qwen4exp.ple.layer_multipliers")) |mkv| switch (mkv) {
            .u64_arr => |arr| for (0..@min(3, arr.len)) |i| {
                ple_meta[i] = arr[i];
            },
            else => {},
        };
        if (gf.getKv("qwen4exp.ple.head_offsets")) |okv| switch (okv) {
            .u64_arr => |arr| for (0..@min(16, arr.len)) |i| {
                ple_meta[3 + i] = arr[i];
            },
            else => {},
        };
        if (gf.getKv("qwen4exp.ple.head_vocab_sizes")) |vkv| switch (vkv) {
            .u64_arr => |arr| for (0..@min(16, arr.len)) |i| {
                ple_meta[19 + i] = arr[i];
            },
            else => {},
        };
        try sw.writeTensor("ple.meta", .raw_bytes, &.{35 * 8}, std.mem.sliceAsBytes(&ple_meta), 0.0, 1.0);

        const pk = try loadTensorAsQ8(a, &gf, "blk.1.ple_key.weight", HC_DIM, HIDDEN);
        defer a.free(pk);
        try sw.writeTensor("ple.key.q8", .q8_0, &.{ HC_DIM, HIDDEN }, pk, 0.0, 1.0);

        const pv = try loadTensorAsQ8(a, &gf, "blk.1.ple_value.weight", HIDDEN, HIDDEN);
        defer a.free(pv);
        try sw.writeTensor("ple.value.q8", .q8_0, &.{ HIDDEN, HIDDEN }, pv, 0.0, 1.0);

        try writeGgufF32Tensor(a, &sw, &gf, "blk.1.ple_norm_key.weight", "ple.norm_key", 1, HIDDEN, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, "blk.1.ple_norm_query.weight", "ple.norm_query", 1, HIDDEN, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, "blk.1.ple_norm_conv.weight", "ple.norm_conv", 1, HIDDEN, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, "blk.1.ple_conv1d.weight", "ple.conv_w", HC_DIM, 4, raw_scratch);
    }

    // Reusable per-layer scratch buffers (~1.0 GiB total, freed at end!)
    const exp_raw_buf = try a.alloc(u8, 540 * 1024 * 1024);
    defer a.free(exp_raw_buf);
    const exp_gu_buf = try a.alloc(u8, GU_BYTES);
    defer a.free(exp_gu_buf);
    const exp_dn_buf = try a.alloc(u8, DN_BYTES);
    defer a.free(exp_dn_buf);
    const qkv_gdn_buf = try a.alloc(u8, iron.matrixBytes(12288, HIDDEN));
    defer a.free(qkv_gdn_buf);
    const qkv_gdn_lo_buf = try a.alloc(u8, iron.matrixBytes(12288, HIDDEN));
    defer a.free(qkv_gdn_lo_buf);
    const out_buf = try a.alloc(u8, iron.matrixBytes(HIDDEN, 4096));
    defer a.free(out_buf);
    const out_lo_buf = try a.alloc(u8, iron.matrixBytes(HIDDEN, 4096));
    defer a.free(out_lo_buf);

    var agg_met = xfmt.QuantMetrics{};
    var dense_met = xfmt.QuantMetrics{};
    var nb: [128]u8 = undefined;
    var xb: [128]u8 = undefined;

    // 4. Stream all 40 layers (8-Bit Dual-IRON Dense QKV/Out + Exact F32 Router + Planar Q8 Shared Expert + WHT-128 Routed Experts!)
    for (0..N_LAYERS) |l| {
        const is_full = ((l + 1) % 4 == 0);

        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_norm.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.hc_attn_norm", .{l}), 1, HC_DIM, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_norm.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.hc_ffn_norm", .{l}), 1, HC_DIM, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp_shexp.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.shexp_gate_inp", .{l}), 1, HIDDEN, raw_scratch);
        // Exact F32 MoE Router (`256 x 2048` -> zero expert-routing flips vs reference!)
        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.router.f32", .{l}), N_EXP, HIDDEN, raw_scratch);

        // Full Q8_0 Planar Hyper-Connections + Router fallback + Full Q8 Shared Expert (`gate + up + down`)
        {
            const b0 = try loadTensorAsQ8Planar(a, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_down_inject.weight", .{l}), HC_LR + HC, HC_DIM);
            defer a.free(b0);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.hc_attn_dn.q8p", .{l}), .planar_q8_bf16, &.{ HC_LR + HC, HC_DIM }, b0, 0.0, 1.0);

            const b1 = try loadTensorAsQ8Planar(a, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.hc_attn_up.weight", .{l}), HC_DIM, HC_LR);
            defer a.free(b1);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.hc_attn_up.q8p", .{l}), .planar_q8_bf16, &.{ HC_DIM, HC_LR }, b1, 0.0, 1.0);

            const b2 = try loadTensorAsQ8Planar(a, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_down_inject.weight", .{l}), HC_LR + HC, HC_DIM);
            defer a.free(b2);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.hc_ffn_dn.q8p", .{l}), .planar_q8_bf16, &.{ HC_LR + HC, HC_DIM }, b2, 0.0, 1.0);

            const b3 = try loadTensorAsQ8Planar(a, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.hc_ffn_up.weight", .{l}), HC_DIM, HC_LR);
            defer a.free(b3);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.hc_ffn_up.q8p", .{l}), .planar_q8_bf16, &.{ HC_DIM, HC_LR }, b3, 0.0, 1.0);

            const rt = try loadTensorAsQ8Planar(a, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp.weight", .{l}), N_EXP, HIDDEN);
            defer a.free(rt);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.router.q8p", .{l}), .planar_q8_bf16, &.{ N_EXP, HIDDEN }, rt, 0.0, 1.0);

            const sg_q8 = try loadTensorAsQ8(a, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_shexp.weight", .{l}), EXP_FF, HIDDEN);
            defer a.free(sg_q8);
            const su_q8 = try loadTensorAsQ8(a, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_up_shexp.weight", .{l}), EXP_FF, HIDDEN);
            defer a.free(su_q8);
            const sgu_q8 = try a.alloc(u8, sg_q8.len + su_q8.len);
            defer a.free(sgu_q8);
            @memcpy(sgu_q8[0..sg_q8.len], sg_q8);
            @memcpy(sgu_q8[sg_q8.len..], su_q8);
            const sgu_pl = try a.alloc(u8, sgu_q8.len);
            defer a.free(sgu_pl);
            q4.packQ8ToPlanar(sgu_q8, sgu_pl, 2 * EXP_FF, HIDDEN);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.shexp_gu.q8p", .{l}), .planar_q8_bf16, &.{ 2 * EXP_FF, HIDDEN }, sgu_pl, 0.0, 1.0);

            const sd = try loadTensorAsQ8Planar(a, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down_shexp.weight", .{l}), HIDDEN, EXP_FF);
            defer a.free(sd);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.shexp_dn.q8p", .{l}), .planar_q8_bf16, &.{ HIDDEN, EXP_FF }, sd, 0.0, 1.0);
        }

        // Dense QKV + Out: Two-Term Residual 8-Bit (`Hi4 + Lo4`, cos >= 0.999990, >FP8 & Q8_0-grade!)
        if (is_full) {
            const qkv_full_b = iron.matrixBytes(9216, HIDDEN);
            const qb = iron.matrixBytes(8192, HIDDEN);
            const kb = iron.matrixBytes(512, HIDDEN);
            var mq = try quantizeRowsDualInt8(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_q.weight", .{l})).?, 0, 8192, HIDDEN, 8, raw_scratch, qkv_gdn_buf[0..qb], qkv_gdn_lo_buf[0..qb], mse_search);
            mq.merge(try quantizeRowsDualInt8(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_k.weight", .{l})).?, 0, 512, HIDDEN, 8, raw_scratch, qkv_gdn_buf[qb .. qb + kb], qkv_gdn_lo_buf[qb .. qb + kb], mse_search));
            mq.merge(try quantizeRowsDualInt8(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_v.weight", .{l})).?, 0, 512, HIDDEN, 8, raw_scratch, qkv_gdn_buf[qb + kb .. qkv_full_b], qkv_gdn_lo_buf[qb + kb .. qkv_full_b], mse_search));
            dense_met.merge(mq);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.qkv.iron", .{l}), .iron_int4_mi8, &.{ 9216, HIDDEN }, qkv_gdn_buf[0..qkv_full_b], mq.rmse(), mq.cosine());
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.qkv.lo.iron", .{l}), .iron_int4_mi8, &.{ 9216, HIDDEN }, qkv_gdn_lo_buf[0..qkv_full_b], mq.rmse(), mq.cosine());

            const mo = try quantizeRowsDualInt8(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_output.weight", .{l})).?, 0, HIDDEN, 4096, 4, raw_scratch, out_buf, out_lo_buf, mse_search);
            dense_met.merge(mo);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.out.iron", .{l}), .iron_int4_mi4, &.{ HIDDEN, 4096 }, out_buf, mo.rmse(), mo.cosine());
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.out.lo.iron", .{l}), .iron_int4_mi4, &.{ HIDDEN, 4096 }, out_lo_buf, mo.rmse(), mo.cosine());

            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_q_norm.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.q_norm", .{l}), 1, 256, raw_scratch);
            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_k_norm.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.k_norm", .{l}), 1, 256, raw_scratch);
        } else {
            const mq = try quantizeRowsDualInt8(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_qkv_gate.weight", .{l})).?, 0, 12288, HIDDEN, 8, raw_scratch, qkv_gdn_buf, qkv_gdn_lo_buf, mse_search);
            dense_met.merge(mq);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.qkv.iron", .{l}), .iron_int4_mi8, &.{ 12288, HIDDEN }, qkv_gdn_buf, mq.rmse(), mq.cosine());
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.qkv.lo.iron", .{l}), .iron_int4_mi8, &.{ 12288, HIDDEN }, qkv_gdn_lo_buf, mq.rmse(), mq.cosine());

            const mo = try quantizeRowsDualInt8(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ssm_out.weight", .{l})).?, 0, HIDDEN, 4096, 4, raw_scratch, out_buf, out_lo_buf, mse_search);
            dense_met.merge(mo);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.out.iron", .{l}), .iron_int4_mi4, &.{ HIDDEN, 4096 }, out_buf, mo.rmse(), mo.cosine());
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.out.lo.iron", .{l}), .iron_int4_mi4, &.{ HIDDEN, 4096 }, out_lo_buf, mo.rmse(), mo.cosine());

            const sba = try loadTensorAsQ8(a, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ssm_beta_alpha.weight", .{l}), 64, HIDDEN);
            defer a.free(sba);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.ssm_ba.q8", .{l}), .q8_0, &.{ 64, HIDDEN }, sba, 0.0, 1.0);

            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ssm_conv1d.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.ssm_conv_w", .{l}), 8192, 4, raw_scratch);
            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ssm_dt.bias", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.ssm_dt", .{l}), 1, 32, raw_scratch);
            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ssm_a", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.ssm_a", .{l}), 1, 32, raw_scratch);
            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ssm_norm.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.ssm_norm", .{l}), 1, 128, raw_scratch);
        }

        // MoE Experts (256 routed WHT-128 rotated + 1 shared fallback): exp_gu IMMEDIATELY followed by exp_dn -> contiguous in mmap!
        {
            const ROT_FLOATS: usize = HIDDEN + EXP_FF + EXP_FF + EXP_FF + HIDDEN; // 5,632 f32s
            var rot_signs: [ROT_FLOATS]f32 = undefined;
            const seed_base: u64 = 0x517cc1b727220a95 *% (@as(u64, l) + 1);
            const su_exp = rot_signs[0..HIDDEN];
            const sv_gate = rot_signs[HIDDEN .. HIDDEN + EXP_FF];
            const sv_up = rot_signs[HIDDEN + EXP_FF .. HIDDEN + 2 * EXP_FF];
            const su_down = rot_signs[HIDDEN + 2 * EXP_FF .. HIDDEN + 3 * EXP_FF];
            const sv_down = rot_signs[HIDDEN + 3 * EXP_FF .. ROT_FLOATS];
            q4.fillRademacherSigns(su_exp, seed_base + 1);
            q4.fillRademacherSigns(sv_gate, seed_base + 2);
            q4.fillRademacherSigns(sv_up, seed_base + 3);
            q4.fillRademacherSigns(su_down, seed_base + 4);
            q4.fillRademacherSigns(sv_down, seed_base + 5);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.exp_rot.f32", .{l}), .f32, &.{ROT_FLOATS}, std.mem.sliceAsBytes(&rot_signs), 0.0, 1.0);

            const sh_base = N_EXP * 2 * EXP_SLAB_BYTES;
            var m_gu = try quantizeRowsCalibrated(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_shexp.weight", .{l})).?, 0, EXP_FF, HIDDEN, 8, raw_scratch, exp_gu_buf[sh_base .. sh_base + EXP_SLAB_BYTES], mse_search);
            m_gu.merge(try quantizeRowsCalibrated(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_up_shexp.weight", .{l})).?, 0, EXP_FF, HIDDEN, 8, raw_scratch, exp_gu_buf[sh_base + EXP_SLAB_BYTES .. sh_base + 2 * EXP_SLAB_BYTES], mse_search));

            {
                const tg = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_exps.weight", .{l})).?;
                const sz = (try tg.ggml_type.rowBytes(HIDDEN)) * EXP_FF * N_EXP;
                if (sz > exp_raw_buf.len) return error.ScratchTooSmall;
                try gf.reader.seekTo(tg.data_offset);
                try gf.reader.readExact(exp_raw_buf[0..sz]);
                m_gu.merge(try quantizeExpertsStridedRotatedCalibrated(&pool, tg.ggml_type, exp_raw_buf[0..sz], N_EXP, EXP_FF, HIDDEN, 8, EXP_SLAB_BYTES, su_exp, sv_gate, exp_gu_buf, 2 * EXP_SLAB_BYTES, 0, mse_search));
            }
            {
                const tu = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_up_exps.weight", .{l})).?;
                const sz = (try tu.ggml_type.rowBytes(HIDDEN)) * EXP_FF * N_EXP;
                if (sz > exp_raw_buf.len) return error.ScratchTooSmall;
                try gf.reader.seekTo(tu.data_offset);
                try gf.reader.readExact(exp_raw_buf[0..sz]);
                m_gu.merge(try quantizeExpertsStridedRotatedCalibrated(&pool, tu.ggml_type, exp_raw_buf[0..sz], N_EXP, EXP_FF, HIDDEN, 8, EXP_SLAB_BYTES, su_exp, sv_up, exp_gu_buf, 2 * EXP_SLAB_BYTES, EXP_SLAB_BYTES, mse_search));
            }
            agg_met.merge(m_gu);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.exp_gu.iron", .{l}), .iron_int4_mi8, &.{ (N_EXP + 1) * 2, EXP_FF, HIDDEN }, exp_gu_buf, m_gu.rmse(), m_gu.cosine());

            const td = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down_exps.weight", .{l})).?;
            const sz_dn = (try td.ggml_type.rowBytes(EXP_FF)) * HIDDEN * N_EXP;
            if (sz_dn > exp_raw_buf.len) return error.ScratchTooSmall;
            try gf.reader.seekTo(td.data_offset);
            try gf.reader.readExact(exp_raw_buf[0..sz_dn]);
            const m_dn = try quantizeExpertsStridedRotatedCalibrated(&pool, td.ggml_type, exp_raw_buf[0..sz_dn], N_EXP, HIDDEN, EXP_FF, 32, EXP_SLAB_BYTES, su_down, sv_down, exp_dn_buf, EXP_SLAB_BYTES, 0, mse_search);
            agg_met.merge(m_dn);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.exp_dn.iron", .{l}), .iron_int4_mi32, &.{ N_EXP, HIDDEN, EXP_FF }, exp_dn_buf, m_dn.rmse(), m_dn.cosine());
        }

        if ((l + 1) % 5 == 0) {
            printf("  quantized & streamed {d}/40 layers ({d:.1} s | dense8_cos={d:.6} | rot_moe_cos={d:.6} rmse={d:.6})...\n", .{
                l + 1, (nowUs(freq) - t0) / 1_000_000.0, dense_met.cosine(), agg_met.cosine(), agg_met.rmse(),
            });
        }
    }

    // 5. Built-in `blk.40` (`nextn`) MTP drafter
    if (has_mtp) {
        try writeGgufF32Tensor(a, &sw, &gf, "blk.40.nextn.enorm.weight", "mtp.enorm", 1, HIDDEN, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, "blk.40.nextn.hnorm.weight", "mtp.hnorm", 1, HC_DIM, raw_scratch);
        const meh = try quantizeRowsDualInt8(&pool, &gf, gf.findTensor("blk.40.nextn.eh_proj.weight").?, 0, HIDDEN, 4096, 4, raw_scratch, out_buf, out_lo_buf, mse_search);
        agg_met.merge(meh);
        try sw.writeTensor("mtp.eh.iron", .iron_int4_mi4, &.{ HIDDEN, 4096 }, out_buf, meh.rmse(), meh.cosine());
        try sw.writeTensor("mtp.eh_lo.iron", .iron_int4_mi4, &.{ HIDDEN, 4096 }, out_lo_buf, meh.rmse(), meh.cosine());

        try writeGgufF32Tensor(a, &sw, &gf, "blk.40.hc_attn_norm.weight", "mtp.hc_attn_norm", 1, HC_DIM, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, "blk.40.hc_ffn_norm.weight", "mtp.hc_ffn_norm", 1, HC_DIM, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, "blk.40.nextn.hc_head_norm.weight", "mtp.hc_head_norm", 1, HC_DIM, raw_scratch);

        const m_hc_specs = [_]struct { g: []const u8, x: []const u8, r: usize, c: usize }{
            .{ .g = "blk.40.hc_attn_down_inject.weight", .x = "mtp.hc_attn_dn.q8p", .r = HC_LR + HC, .c = HC_DIM },
            .{ .g = "blk.40.hc_attn_up.weight", .x = "mtp.hc_attn_up.q8p", .r = HC_DIM, .c = HC_LR },
            .{ .g = "blk.40.hc_ffn_down_inject.weight", .x = "mtp.hc_ffn_dn.q8p", .r = HC_LR + HC, .c = HC_DIM },
            .{ .g = "blk.40.hc_ffn_up.weight", .x = "mtp.hc_ffn_up.q8p", .r = HC_DIM, .c = HC_LR },
            .{ .g = "blk.40.nextn.hc_head_down.weight", .x = "mtp.hc_head_dn.q8p", .r = HC_LR, .c = HC_DIM },
            .{ .g = "blk.40.nextn.hc_head_up.weight", .x = "mtp.hc_head_up.q8p", .r = HC_DIM, .c = HC_LR },
        };
        for (m_hc_specs) |sp| {
            const b = try loadTensorAsQ8Planar(a, &gf, sp.g, sp.r, sp.c);
            defer a.free(b);
            try sw.writeTensor(sp.x, .planar_q8_bf16, &.{ @intCast(sp.r), @intCast(sp.c) }, b, 0.0, 1.0);
        }

        const qkv_full_b = iron.matrixBytes(9216, HIDDEN);
        const qkv_lo_buf = try a.alloc(u8, qkv_full_b);
        defer a.free(qkv_lo_buf);
        const qb = iron.matrixBytes(8192, HIDDEN);
        const kb = iron.matrixBytes(512, HIDDEN);
        var mq = try quantizeRowsDualInt8(&pool, &gf, gf.findTensor("blk.40.attn_q.weight").?, 0, 8192, HIDDEN, 8, raw_scratch, qkv_gdn_buf[0..qb], qkv_lo_buf[0..qb], mse_search);
        mq.merge(try quantizeRowsDualInt8(&pool, &gf, gf.findTensor("blk.40.attn_k.weight").?, 0, 512, HIDDEN, 8, raw_scratch, qkv_gdn_buf[qb .. qb + kb], qkv_lo_buf[qb .. qb + kb], mse_search));
        mq.merge(try quantizeRowsDualInt8(&pool, &gf, gf.findTensor("blk.40.attn_v.weight").?, 0, 512, HIDDEN, 8, raw_scratch, qkv_gdn_buf[qb + kb .. qkv_full_b], qkv_lo_buf[qb + kb .. qkv_full_b], mse_search));
        agg_met.merge(mq);
        try sw.writeTensor("mtp.qkv.iron", .iron_int4_mi8, &.{ 9216, HIDDEN }, qkv_gdn_buf[0..qkv_full_b], mq.rmse(), mq.cosine());
        try sw.writeTensor("mtp.qkv_lo.iron", .iron_int4_mi8, &.{ 9216, HIDDEN }, qkv_lo_buf[0..qkv_full_b], mq.rmse(), mq.cosine());

        const mo = try quantizeRowsDualInt8(&pool, &gf, gf.findTensor("blk.40.attn_output.weight").?, 0, HIDDEN, 4096, 4, raw_scratch, out_buf, out_lo_buf, mse_search);
        agg_met.merge(mo);
        try sw.writeTensor("mtp.out.iron", .iron_int4_mi4, &.{ HIDDEN, 4096 }, out_buf, mo.rmse(), mo.cosine());
        try sw.writeTensor("mtp.out_lo.iron", .iron_int4_mi4, &.{ HIDDEN, 4096 }, out_lo_buf, mo.rmse(), mo.cosine());

        try writeGgufF32Tensor(a, &sw, &gf, "blk.40.attn_q_norm.weight", "mtp.q_norm", 1, 256, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, "blk.40.attn_k_norm.weight", "mtp.k_norm", 1, 256, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, "blk.40.ffn_gate_inp.weight", "mtp.router_w", N_EXP, HIDDEN, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, "blk.40.ffn_gate_inp_shexp.weight", "mtp.shexp_gate_inp", 1, HIDDEN, raw_scratch);

        const msd = try loadTensorAsQ8(a, &gf, "blk.40.ffn_down_shexp.weight", HIDDEN, EXP_FF);
        defer a.free(msd);
        try sw.writeTensor("mtp.shexp_dn.q8", .q8_0, &.{ HIDDEN, EXP_FF }, msd, 0.0, 1.0);

        {
            const msg_q8 = try loadTensorAsQ8(a, &gf, "blk.40.ffn_gate_shexp.weight", EXP_FF, HIDDEN);
            defer a.free(msg_q8);
            const msu_q8 = try loadTensorAsQ8(a, &gf, "blk.40.ffn_up_shexp.weight", EXP_FF, HIDDEN);
            defer a.free(msu_q8);
            const msgu_q8 = try a.alloc(u8, msg_q8.len + msu_q8.len);
            defer a.free(msgu_q8);
            @memcpy(msgu_q8[0..msg_q8.len], msg_q8);
            @memcpy(msgu_q8[msg_q8.len..], msu_q8);
            const msgu_pl = try a.alloc(u8, msgu_q8.len);
            defer a.free(msgu_pl);
            q4.packQ8ToPlanar(msgu_q8, msgu_pl, 2 * EXP_FF, HIDDEN);
            try sw.writeTensor("mtp.shexp_gu.q8p", .planar_q8_bf16, &.{ 2 * EXP_FF, HIDDEN }, msgu_pl, 0.0, 1.0);
        }

        const sh_base = N_EXP * 2 * EXP_SLAB_BYTES;
        var m_gu = try quantizeRowsCalibrated(&pool, &gf, gf.findTensor("blk.40.ffn_gate_shexp.weight").?, 0, EXP_FF, HIDDEN, 8, raw_scratch, exp_gu_buf[sh_base .. sh_base + EXP_SLAB_BYTES], mse_search);
        m_gu.merge(try quantizeRowsCalibrated(&pool, &gf, gf.findTensor("blk.40.ffn_up_shexp.weight").?, 0, EXP_FF, HIDDEN, 8, raw_scratch, exp_gu_buf[sh_base + EXP_SLAB_BYTES .. sh_base + 2 * EXP_SLAB_BYTES], mse_search));
        {
            const tg = gf.findTensor("blk.40.ffn_gate_exps.weight").?;
            const sz = (try tg.ggml_type.rowBytes(HIDDEN)) * EXP_FF * N_EXP;
            if (sz > exp_raw_buf.len) return error.ScratchTooSmall;
            try gf.reader.seekTo(tg.data_offset);
            try gf.reader.readExact(exp_raw_buf[0..sz]);
            m_gu.merge(try quantizeExpertsStridedCalibrated(&pool, tg.ggml_type, exp_raw_buf[0..sz], N_EXP, EXP_FF, HIDDEN, 8, EXP_SLAB_BYTES, exp_gu_buf, 2 * EXP_SLAB_BYTES, 0, mse_search));
        }
        {
            const tu = gf.findTensor("blk.40.ffn_up_exps.weight").?;
            const sz = (try tu.ggml_type.rowBytes(HIDDEN)) * EXP_FF * N_EXP;
            if (sz > exp_raw_buf.len) return error.ScratchTooSmall;
            try gf.reader.seekTo(tu.data_offset);
            try gf.reader.readExact(exp_raw_buf[0..sz]);
            m_gu.merge(try quantizeExpertsStridedCalibrated(&pool, tu.ggml_type, exp_raw_buf[0..sz], N_EXP, EXP_FF, HIDDEN, 8, EXP_SLAB_BYTES, exp_gu_buf, 2 * EXP_SLAB_BYTES, EXP_SLAB_BYTES, mse_search));
        }
        agg_met.merge(m_gu);
        try sw.writeTensor("mtp.exp_gu.iron", .iron_int4_mi8, &.{ (N_EXP + 1) * 2, EXP_FF, HIDDEN }, exp_gu_buf, m_gu.rmse(), m_gu.cosine());

        const td = gf.findTensor("blk.40.ffn_down_exps.weight").?;
        const sz_dn = (try td.ggml_type.rowBytes(EXP_FF)) * HIDDEN * N_EXP;
        if (sz_dn > exp_raw_buf.len) return error.ScratchTooSmall;
        try gf.reader.seekTo(td.data_offset);
        try gf.reader.readExact(exp_raw_buf[0..sz_dn]);
        const m_dn = try quantizeExpertsStridedCalibrated(&pool, td.ggml_type, exp_raw_buf[0..sz_dn], N_EXP, HIDDEN, EXP_FF, 32, EXP_SLAB_BYTES, exp_dn_buf, EXP_SLAB_BYTES, 0, mse_search);
        agg_met.merge(m_dn);
        try sw.writeTensor("mtp.exp_dn.iron", .iron_int4_mi32, &.{ N_EXP, HIDDEN, EXP_FF }, exp_dn_buf, m_dn.rmse(), m_dn.cosine());
        printf("  quantized & streamed blk.40 MTP drafter ({d:.1} s)...\n", .{(nowUs(freq) - t0) / 1_000_000.0});
    }

    // 6. Output HC + 21-Chunk 248K LM Head
    try writeGgufF32Tensor(a, &sw, &gf, "output_hc_norm.weight", "out_hc_norm", 1, HC_DIM, raw_scratch);
    {
        const ohd = try loadTensorAsQ8Planar(a, &gf, "output_hc_down.weight", HC_LR, HC_DIM);
        defer a.free(ohd);
        try sw.writeTensor("out_hc_dn.q8p", .planar_q8_bf16, &.{ HC_LR, HC_DIM }, ohd, 0.0, 1.0);
        const ohu = try loadTensorAsQ8Planar(a, &gf, "output_hc_up.weight", HC_DIM, HC_LR);
        defer a.free(ohu);
        try sw.writeTensor("out_hc_up.q8p", .planar_q8_bf16, &.{ HC_DIM, HC_LR }, ohu, 0.0, 1.0);
    }

    const lm_ti = gf.findTensor("output.weight") orelse embd_ti;
    for (0..n_lm_chunks) |c| {
        iron.fillConstantTiles(qkv_gdn_buf, LM_CHUNK, HIDDEN, 8, 0, 0.0);
        const r0 = c * LM_CHUNK;
        const nr = @min(LM_CHUNK, vocab_size - r0);
        const m = try quantizeRowsCalibrated(&pool, &gf, lm_ti, r0, nr, HIDDEN, 8, raw_scratch, qkv_gdn_buf, mse_search);
        agg_met.merge(m);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "lm_head.chunk.{d}", .{c}), .iron_int4_mi8, &.{ LM_CHUNK, HIDDEN }, qkv_gdn_buf, m.rmse(), m.cosine());
    }
    // Full Lossless Planar `Q8_BF16` 248K LM Head (`538 MB`, 100.00% bit-exact `Q8_0` Top-K rescoring!)
    {
        const lm_q8p = try loadTensorAsQ8Planar(a, &gf, lm_ti.name, vocab_size, HIDDEN);
        defer a.free(lm_q8p);
        try sw.writeTensor("lm_head.q8p", .planar_q8_bf16, &.{ @intCast(vocab_size), HIDDEN }, lm_q8p, 0.0, 1.0);
    }

    const total_bytes = try sw.finish();
    const dt_s = (nowUs(freq) - t0) / 1_000_000.0;
    printf(
        "[trihelix-forge] DONE Qwen4 v2 in {d:.2} s | file={d:.2} GB ({d} tensors, 4096B-aligned) | dense8 cos={d:.6} | rot_moe RMSE={d:.6} cos={d:.6}\n",
        .{ dt_s, @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0 * 1024.0), sw.entries.items.len, dense_met.cosine(), agg_met.rmse(), agg_met.cosine() },
    );
}

/// Auto-detect GGUF architecture (`inkling2_loop`, `qwen4exp`, or `qwen3`) and quantize into `.xdna` v1/v2!
pub fn runQuantizeAuto(
    a: std.mem.Allocator,
    freq: i64,
    gguf_path: [*:0]const u8,
    out_path: [*:0]const u8,
    mse_search: bool,
) !void {
    var kind: enum { qwen3, qwen4, inkling2, hunyuan_dense, kev4b } = .qwen3;
    {
        var gf = try gguf.GgufFile.openWithMeta(a, gguf_path);
        defer gf.close();
        const arch = gf.getStr("general.architecture") orelse "";
        if (std.mem.eql(u8, arch, "qwen35") and gf.findTensor("cls.output.weight") != null) {
            kind = .kev4b;
        } else if (std.mem.eql(u8, arch, "hunyuan-dense")) {
            kind = .hunyuan_dense;
        } else if (std.mem.eql(u8, arch, "inkling2_loop") or gf.findTensor("blk.0.attn_rel_bias.weight") != null) {
            kind = .inkling2;
        } else if (gf.findTensor("blk.0.hc_attn_norm.weight") != null or gf.getF32("qwen4exp.attention.layer_norm_rms_epsilon") != null) {
            kind = .qwen4;
        }
    }
    switch (kind) {
        .kev4b => try runQuantizeKev4b(a, freq, gguf_path, out_path, mse_search),
        .hunyuan_dense => try runQuantizeHunyuanDense(a, freq, gguf_path, out_path, mse_search),
        .inkling2 => try runQuantizeInkling2(a, freq, gguf_path, out_path, mse_search),
        .qwen4 => try runQuantizeQwen4(a, freq, gguf_path, out_path, mse_search),
        .qwen3 => try runQuantizeQwen3(a, freq, gguf_path, out_path, mse_search),
    }
}

fn quantizeSubColsCalibrated(
    pool: *q4.ThreadPool,
    gf: *gguf.GgufFile,
    ti: gguf.TensorInfo,
    row_start: usize,
    n_rows: usize,
    full_K: usize,
    k_start: usize,
    k_len: usize,
    mi: usize,
    raw_scratch: []u8,
    dst: []u8,
    mse_search: bool,
) !xfmt.QuantMetrics {
    const padded_rows = ((n_rows + mi - 1) / mi) * mi;
    const f32_full = try std.heap.c_allocator.alloc(f32, n_rows * full_K);
    defer std.heap.c_allocator.free(f32_full);
    try gf.readRowsF32(ti, row_start, n_rows, raw_scratch, f32_full);

    const f32_sub = try std.heap.c_allocator.alloc(f32, padded_rows * k_len);
    defer std.heap.c_allocator.free(f32_sub);
    @memset(f32_sub, 0.0);
    for (0..n_rows) |r| {
        @memcpy(
            f32_sub[r * k_len .. (r + 1) * k_len],
            f32_full[r * full_K + k_start .. r * full_K + k_start + k_len],
        );
    }

    const n_tiles = padded_rows / mi;
    const tb = iron.tileBytes(mi, k_len);
    const tile_mets = try std.heap.c_allocator.alloc(xfmt.QuantMetrics, n_tiles);
    defer std.heap.c_allocator.free(tile_mets);

    const Ctx = struct {
        src: []const f32,
        dst: []u8,
        mets: []xfmt.QuantMetrics,
        mi: usize,
        K: usize,
        tb: usize,
        mse: bool,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (t0..t1) |ti_i| {
                const s0 = ti_i * c.mi * c.K;
                c.mets[ti_i] = xfmt.quantizeTileF32Calibrated(
                    c.src[s0 .. s0 + c.mi * c.K],
                    c.dst[ti_i * c.tb .. (ti_i + 1) * c.tb],
                    c.mi,
                    c.K,
                    c.mse,
                );
            }
        }
    };
    const ctx = Ctx{ .src = f32_sub, .dst = dst, .mets = tile_mets, .mi = mi, .K = k_len, .tb = tb, .mse = mse_search };
    pool.parallelForStep(n_tiles, 1, Ctx.run, @ptrCast(&ctx));

    var tot = xfmt.QuantMetrics{};
    for (tile_mets) |m| tot.merge(m);
    return tot;
}

/// Stream-quantize `Kev-4B` (`qwen35`, 32L dense 24-GDN + 8-Full-GQA + `cls.output` 2560x512 decision head)
/// into a standalone 4096B-aligned `.xdna` v1 checkpoint pre-split for zero-repack `universal_int4_b16.xclbin`
/// XDNA 2 NPU prefill + Zen 5 AVX-512 VNNI tail overlap.
pub fn runQuantizeKev4b(
    a: std.mem.Allocator,
    freq: i64,
    gguf_path: [*:0]const u8,
    out_path: [*:0]const u8,
    mse_search: bool,
) !void {
    const t0 = nowUs(freq);
    var gf = try gguf.GgufFile.openWithMeta(a, gguf_path);
    defer gf.close();

    const N_LAYERS: usize = gf.getU32("qwen35.block_count") orelse 32;
    const HIDDEN: usize = gf.getU32("qwen35.embedding_length") orelse 2560;
    const FFN: usize = gf.getU32("qwen35.feed_forward_length") orelse 9216;
    const N_HEADS: usize = gf.getU32("qwen35.attention.head_count") orelse 16;
    const N_KV: usize = gf.getU32("qwen35.attention.head_count_kv") orelse 4;
    const HEAD_DIM: usize = gf.getU32("qwen35.attention.key_length") orelse 256;
    const N_ROT: u32 = gf.getU32("qwen35.rope.dimension_count") orelse 64;
    const ROPE_THETA: f32 = gf.getF32("qwen35.rope.freq_base") orelse 10_000_000.0;
    const RMS_EPS: f32 = gf.getF32("qwen35.attention.layer_norm_rms_epsilon") orelse 1e-6;
    const EMBD_OUT: usize = gf.getU32("qwen35.embedding_length_out") orelse 512;
    const DEC_TEMP: f32 = gf.getF32("qwen35.decision.temperature.choice") orelse 2.40605;
    const bos_id: u32 = gf.getU32("tokenizer.ggml.bos_token_id") orelse 248044;
    const eos_id: u32 = gf.getU32("tokenizer.ggml.eos_token_id") orelse 248044;

    if (HIDDEN != 2560 or FFN != 9216 or N_LAYERS != 32) return error.UnsupportedKevShape;

    const embd_ti = gf.findTensor("token_embd.weight") orelse return error.MissingEmbeddings;
    const vocab_size: usize = @intCast(embd_ti.dims[1]);

    var tok_fim_prefix: u32 = 248060;
    var tok_fim_middle: u32 = 248061;
    var tok_fim_suffix: u32 = 248062;
    var tok_box_start: u32 = 248049;
    var tok_box_end: u32 = 248050;
    if (gf.getKv("tokenizer.ggml.tokens")) |tkv| switch (tkv) {
        .str_arr => |arr| {
            for (arr, 0..) |piece, idx| {
                if (std.mem.eql(u8, piece, "<|fim_prefix|>")) tok_fim_prefix = @intCast(idx)
                else if (std.mem.eql(u8, piece, "<|fim_middle|>")) tok_fim_middle = @intCast(idx)
                else if (std.mem.eql(u8, piece, "<|fim_suffix|>")) tok_fim_suffix = @intCast(idx)
                else if (std.mem.eql(u8, piece, "<|box_start|>")) tok_box_start = @intCast(idx)
                else if (std.mem.eql(u8, piece, "<|box_end|>")) tok_box_end = @intCast(idx);
            }
        },
        else => {},
    };

    printf("[trihelix-forge] Stream-quantizing Kev-4B Decision Model ({d}L, H={d}, FF={d}, out={d}, T={d:.5}, V={d}) -> .xdna v1 (mode={s})...\n", .{
        N_LAYERS, HIDDEN, FFN, EMBD_OUT, DEC_TEMP, vocab_size,
        if (mse_search) "MSE-Calibrated IRON INT4" else "Fast amax/7.5 IRON INT4",
    });

    var pool = q4.ThreadPool{};
    pool.init(16);
    defer pool.deinit();

    var sw = try xfmt.StreamingXdnaWriter.initWinFile(
        a,
        out_path,
        (if (mse_search) xfmt.FLAG_MSE_CALIBRATED else 0) | xfmt.FLAG_HAS_TOKENIZER,
        512 * 1024,
    );
    defer sw.deinit();

    try sw.addKvStr("arch", "kev_qwen35");
    try sw.addKvStr("quant_recipe", if (mse_search) "iron_int4_mse_v1" else "iron_int4_fast_v1");
    try sw.addKvU32("n_layers", @intCast(N_LAYERS));
    try sw.addKvU32("hidden", @intCast(HIDDEN));
    try sw.addKvU32("ffn_dim", @intCast(FFN));
    try sw.addKvU32("n_heads", @intCast(N_HEADS));
    try sw.addKvU32("n_kv", @intCast(N_KV));
    try sw.addKvU32("head_dim", @intCast(HEAD_DIM));
    try sw.addKvU32("n_rot", N_ROT);
    try sw.addKvU32("vocab_size", @intCast(vocab_size));
    try sw.addKvU32("decision_embd_out", @intCast(EMBD_OUT));
    try sw.addKvF32("decision_temp", DEC_TEMP);
    try sw.addKvF32("rope_theta", ROPE_THETA);
    try sw.addKvF32("rms_eps", RMS_EPS);
    try sw.addKvU32("bos_id", bos_id);
    try sw.addKvU32("eos_id", eos_id);
    try sw.addKvU32("tok_fim_prefix", tok_fim_prefix);
    try sw.addKvU32("tok_fim_middle", tok_fim_middle);
    try sw.addKvU32("tok_fim_suffix", tok_fim_suffix);
    try sw.addKvU32("tok_box_start", tok_box_start);
    try sw.addKvU32("tok_box_end", tok_box_end);

    {
        const tok_blobs = try serializeTokenizerBlobs(a, &gf);
        defer a.free(tok_blobs.vocab);
        defer a.free(tok_blobs.merges);
        try sw.writeTensor("tok.vocab", .raw_bytes, &.{@intCast(tok_blobs.vocab.len)}, tok_blobs.vocab, 0.0, 1.0);
        try sw.writeTensor("tok.merges", .raw_bytes, &.{@intCast(tok_blobs.merges.len)}, tok_blobs.merges, 0.0, 1.0);
    }

    const raw_scratch = try a.alloc(u8, 64 * 1024 * 1024);
    defer a.free(raw_scratch);

    {
        const emb_q8 = try loadTensorAsQ8(a, &gf, "token_embd.weight", vocab_size, HIDDEN);
        defer a.free(emb_q8);
        try sw.writeTensor("token_embd.q8", .q8_0, &.{ @intCast(vocab_size), @intCast(HIDDEN) }, emb_q8, 0.0, 1.0);
    }

    const buf_12k_2048 = try a.alloc(u8, iron.matrixBytes(12288, 2048));
    defer a.free(buf_12k_2048);
    const buf_12k_512 = try a.alloc(u8, iron.matrixBytes(12288, 512));
    defer a.free(buf_12k_512);
    const buf_9k_2048 = try a.alloc(u8, iron.matrixBytes(9216, 2048));
    defer a.free(buf_9k_2048);
    const buf_9k_512 = try a.alloc(u8, iron.matrixBytes(9216, 512));
    defer a.free(buf_9k_512);
    const buf_1k_2560 = try a.alloc(u8, iron.matrixBytes(1024, 2560));
    defer a.free(buf_1k_2560);
    const buf_2k_4096 = try a.alloc(u8, iron.matrixBytes(2048, 4096));
    defer a.free(buf_2k_4096);
    const buf_512_4096 = try a.alloc(u8, iron.matrixBytes(512, 4096));
    defer a.free(buf_512_4096);
    const buf_2k_1024 = try a.alloc(u8, iron.matrixBytes(2048, 1024));
    defer a.free(buf_2k_1024);
    const buf_512_9216 = try a.alloc(u8, iron.matrixBytes(512, 9216));
    defer a.free(buf_512_9216);

    var agg_met = xfmt.QuantMetrics{};
    var nb: [128]u8 = undefined;
    var xb: [128]u8 = undefined;

    for (0..N_LAYERS) |l| {
        const is_full = ((l + 1) % 4 == 0);
        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_norm.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.attn_norm", .{l}), 1, HIDDEN, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.post_attention_norm.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.post_norm", .{l}), 1, HIDDEN, raw_scratch);

        if (is_full) {
            const tq = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_q.weight", .{l})) orelse return error.MissingTensor;
            const tk = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_k.weight", .{l})) orelse return error.MissingTensor;
            const tv = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_v.weight", .{l})) orelse return error.MissingTensor;
            const q2048_b = iron.matrixBytes(8192, 2048);
            const q512_b = iron.matrixBytes(8192, 512);

            var m_qk0 = try quantizeSubColsCalibrated(&pool, &gf, tq, 0, 8192, HIDDEN, 0, 2048, 8, raw_scratch, buf_9k_2048[0..q2048_b], mse_search);
            m_qk0.merge(try quantizeSubColsCalibrated(&pool, &gf, tk, 0, 1024, HIDDEN, 0, 2048, 8, raw_scratch, buf_9k_2048[q2048_b..], mse_search));
            agg_met.merge(m_qk0);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.qk.k2048", .{l}), .iron_int4_mi8, &.{ 9216, 2048 }, buf_9k_2048, m_qk0.rmse(), m_qk0.cosine());

            var m_qk1 = try quantizeSubColsCalibrated(&pool, &gf, tq, 0, 8192, HIDDEN, 2048, 512, 8, raw_scratch, buf_9k_512[0..q512_b], mse_search);
            m_qk1.merge(try quantizeSubColsCalibrated(&pool, &gf, tk, 0, 1024, HIDDEN, 2048, 512, 8, raw_scratch, buf_9k_512[q512_b..], mse_search));
            agg_met.merge(m_qk1);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.qk.k512", .{l}), .iron_int4_mi8, &.{ 9216, 512 }, buf_9k_512, m_qk1.rmse(), m_qk1.cosine());

            const mv = try quantizeRowsCalibrated(&pool, &gf, tv, 0, 1024, HIDDEN, 8, raw_scratch, buf_1k_2560, mse_search);
            agg_met.merge(mv);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.v.k2560", .{l}), .iron_int4_mi8, &.{ 1024, @intCast(HIDDEN) }, buf_1k_2560, mv.rmse(), mv.cosine());

            const to = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_output.weight", .{l})) orelse return error.MissingTensor;
            const mo0 = try quantizeRowsCalibrated(&pool, &gf, to, 0, 2048, 4096, 4, raw_scratch, buf_2k_4096, mse_search);
            const mo1 = try quantizeRowsCalibrated(&pool, &gf, to, 2048, 512, 4096, 4, raw_scratch, buf_512_4096, mse_search);
            agg_met.merge(mo0);
            agg_met.merge(mo1);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.out.m2048", .{l}), .iron_int4_mi4, &.{ 2048, 4096 }, buf_2k_4096, mo0.rmse(), mo0.cosine());
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.out.m512", .{l}), .iron_int4_mi4, &.{ 512, 4096 }, buf_512_4096, mo1.rmse(), mo1.cosine());

            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_q_norm.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.q_norm", .{l}), 1, 256, raw_scratch);
            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_k_norm.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.k_norm", .{l}), 1, 256, raw_scratch);
        } else {
            const tqkv = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_qkv.weight", .{l})) orelse return error.MissingTensor;
            const tgate = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.attn_gate.weight", .{l})) orelse return error.MissingTensor;
            const qkv2048_b = iron.matrixBytes(8192, 2048);
            const qkv512_b = iron.matrixBytes(8192, 512);

            var mq0 = try quantizeSubColsCalibrated(&pool, &gf, tqkv, 0, 8192, HIDDEN, 0, 2048, 8, raw_scratch, buf_12k_2048[0..qkv2048_b], mse_search);
            mq0.merge(try quantizeSubColsCalibrated(&pool, &gf, tgate, 0, 4096, HIDDEN, 0, 2048, 8, raw_scratch, buf_12k_2048[qkv2048_b..], mse_search));
            agg_met.merge(mq0);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.qkvz.k2048", .{l}), .iron_int4_mi8, &.{ 12288, 2048 }, buf_12k_2048, mq0.rmse(), mq0.cosine());

            var mq1 = try quantizeSubColsCalibrated(&pool, &gf, tqkv, 0, 8192, HIDDEN, 2048, 512, 8, raw_scratch, buf_12k_512[0..qkv512_b], mse_search);
            mq1.merge(try quantizeSubColsCalibrated(&pool, &gf, tgate, 0, 4096, HIDDEN, 2048, 512, 8, raw_scratch, buf_12k_512[qkv512_b..], mse_search));
            agg_met.merge(mq1);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.qkvz.k512", .{l}), .iron_int4_mi8, &.{ 12288, 512 }, buf_12k_512, mq1.rmse(), mq1.cosine());

            const to = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ssm_out.weight", .{l})) orelse return error.MissingTensor;
            const mo0 = try quantizeRowsCalibrated(&pool, &gf, to, 0, 2048, 4096, 4, raw_scratch, buf_2k_4096, mse_search);
            const mo1 = try quantizeRowsCalibrated(&pool, &gf, to, 2048, 512, 4096, 4, raw_scratch, buf_512_4096, mse_search);
            agg_met.merge(mo0);
            agg_met.merge(mo1);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.out.m2048", .{l}), .iron_int4_mi4, &.{ 2048, 4096 }, buf_2k_4096, mo0.rmse(), mo0.cosine());
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.out.m512", .{l}), .iron_int4_mi4, &.{ 512, 4096 }, buf_512_4096, mo1.rmse(), mo1.cosine());

            const tbeta = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ssm_beta.weight", .{l})) orelse return error.MissingTensor;
            const talpha = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ssm_alpha.weight", .{l})) orelse return error.MissingTensor;
            const ba_f32 = try a.alloc(f32, 64 * HIDDEN);
            defer a.free(ba_f32);
            try gf.readRowsF32(tbeta, 0, 32, raw_scratch, ba_f32[0 .. 32 * HIDDEN]);
            try gf.readRowsF32(talpha, 0, 32, raw_scratch, ba_f32[32 * HIDDEN ..]);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.ssm_ba", .{l}), .f32, &.{ 64, @intCast(HIDDEN) }, std.mem.sliceAsBytes(ba_f32), 0.0, 1.0);

            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ssm_conv1d.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.ssm_conv_w", .{l}), 8192, 4, raw_scratch);
            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ssm_dt.bias", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.ssm_dt", .{l}), 1, 32, raw_scratch);
            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ssm_a", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.ssm_a", .{l}), 1, 32, raw_scratch);
            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ssm_norm.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.ssm_norm", .{l}), 1, 128, raw_scratch);
        }

        const tg = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate.weight", .{l})) orelse return error.MissingTensor;
        const mg0 = try quantizeSubColsCalibrated(&pool, &gf, tg, 0, FFN, HIDDEN, 0, 2048, 8, raw_scratch, buf_9k_2048, mse_search);
        const mg1 = try quantizeSubColsCalibrated(&pool, &gf, tg, 0, FFN, HIDDEN, 2048, 512, 8, raw_scratch, buf_9k_512, mse_search);
        agg_met.merge(mg0);
        agg_met.merge(mg1);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.ffn_gate.k2048", .{l}), .iron_int4_mi8, &.{ @intCast(FFN), 2048 }, buf_9k_2048, mg0.rmse(), mg0.cosine());
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.ffn_gate.k512", .{l}), .iron_int4_mi8, &.{ @intCast(FFN), 512 }, buf_9k_512, mg1.rmse(), mg1.cosine());

        const tu = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_up.weight", .{l})) orelse return error.MissingTensor;
        const mu0 = try quantizeSubColsCalibrated(&pool, &gf, tu, 0, FFN, HIDDEN, 0, 2048, 8, raw_scratch, buf_9k_2048, mse_search);
        const mu1 = try quantizeSubColsCalibrated(&pool, &gf, tu, 0, FFN, HIDDEN, 2048, 512, 8, raw_scratch, buf_9k_512, mse_search);
        agg_met.merge(mu0);
        agg_met.merge(mu1);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.ffn_up.k2048", .{l}), .iron_int4_mi8, &.{ @intCast(FFN), 2048 }, buf_9k_2048, mu0.rmse(), mu0.cosine());
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.ffn_up.k512", .{l}), .iron_int4_mi8, &.{ @intCast(FFN), 512 }, buf_9k_512, mu1.rmse(), mu1.cosine());

        const td = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down.weight", .{l})) orelse return error.MissingTensor;
        {
            const m0 = try quantizeSubColsCalibrated(&pool, &gf, td, 0, 2048, FFN, 0, 4096, 4, raw_scratch, buf_2k_4096, mse_search);
            agg_met.merge(m0);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.ffn_down.m2048.k0", .{l}), .iron_int4_mi4, &.{ 2048, 4096 }, buf_2k_4096, m0.rmse(), m0.cosine());
            const m1 = try quantizeSubColsCalibrated(&pool, &gf, td, 0, 2048, FFN, 4096, 4096, 4, raw_scratch, buf_2k_4096, mse_search);
            agg_met.merge(m1);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.ffn_down.m2048.k1", .{l}), .iron_int4_mi4, &.{ 2048, 4096 }, buf_2k_4096, m1.rmse(), m1.cosine());
            const m2 = try quantizeSubColsCalibrated(&pool, &gf, td, 0, 2048, FFN, 8192, 1024, 4, raw_scratch, buf_2k_1024, mse_search);
            agg_met.merge(m2);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.ffn_down.m2048.k2", .{l}), .iron_int4_mi4, &.{ 2048, 1024 }, buf_2k_1024, m2.rmse(), m2.cosine());
            const m3 = try quantizeRowsCalibrated(&pool, &gf, td, 2048, 512, FFN, 4, raw_scratch, buf_512_9216, mse_search);
            agg_met.merge(m3);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.ffn_down.m512", .{l}), .iron_int4_mi4, &.{ 512, @intCast(FFN) }, buf_512_9216, m3.rmse(), m3.cosine());
        }

        if ((l + 1) % 4 == 0) {
            printf("  quantized & streamed {d}/{d} layers ({d:.1} s | running cos={d:.6} rmse={d:.6})...\n", .{
                l + 1, N_LAYERS, (nowUs(freq) - t0) / 1_000_000.0, agg_met.cosine(), agg_met.rmse(),
            });
        }
    }

    try writeGgufF32Tensor(a, &sw, &gf, "output_norm.weight", "output_norm", 1, HIDDEN, raw_scratch);
    try writeGgufF32Tensor(a, &sw, &gf, "cls.output.weight", "cls_output.weight", EMBD_OUT, HIDDEN, raw_scratch);
    try writeGgufF32Tensor(a, &sw, &gf, "cls.output.bias", "cls_output.bias", 1, EMBD_OUT, raw_scratch);

    const total_bytes = try sw.finish();
    const dt_s = (nowUs(freq) - t0) / 1_000_000.0;
    printf(
        "[trihelix-forge] DONE Kev-4B in {d:.2} s | file={d:.2} GB ({d} tensors, 4096B-aligned) | agg RMSE={d:.6} | agg cos={d:.6}\n",
        .{ dt_s, @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0 * 1024.0), sw.entries.items.len, agg_met.rmse(), agg_met.cosine() },
    );
}

/// Quantize a Tencent `hunyuan-dense` checkpoint (Hy-MT3-1.8B / Hy-MT2-1.8B / HY-MT1.5-1.8B:
/// 32L, H=2048, FF=6144, 16Q/4KV, head_dim=128) into a standalone 4096B-aligned `.xdna` v2 file:
///   - `token_embd.q8p`: Planar Q8_BF16 (tied embedding lookup + lossless 8-bit LM head on Zen 5)
///   - `blk.{l}.qkv_dual8.iron`: 8-bit Dual8 (6144x2048, mi=8) -> exact `txn_b4/b16_proj_6144x2048`
///   - `blk.{l}.o_dual8.iron`:   8-bit Dual8 (4096x2048, mi=8) -> exact `txn_b4/b16_proj_4096x2048`
///   - `blk.{l}.gu.iron`:        MSE IRON INT4 (12288x2048, mi=8) -> exact `txn_b4/b16_gdn_qkvz`
///   - `blk.{l}.down_lo.iron`:   MSE IRON INT4 (2048x4096, mi=4) -> exact `txn_b4/b16_attn_gdn_out`
///   - `blk.{l}.down_hi_dual8.iron`: 8-bit Dual8 (4096x2048, mi=8) -> exact `txn_b4/b16_proj_4096x2048`
pub fn runQuantizeHunyuanDense(
    a: std.mem.Allocator,
    freq: i64,
    gguf_path: [*:0]const u8,
    out_path: [*:0]const u8,
    mse_search: bool,
) !void {
    const t0 = nowUs(freq);
    var gf = try gguf.GgufFile.openWithMeta(a, gguf_path);
    defer gf.close();

    const n_layers: usize = gf.getU32("hunyuan-dense.block_count") orelse 32;
    const hidden: usize = gf.getU32("hunyuan-dense.embedding_length") orelse 2048;
    const ffn_dim: usize = gf.getU32("hunyuan-dense.feed_forward_length") orelse 6144;
    const n_heads: usize = gf.getU32("hunyuan-dense.attention.head_count") orelse 16;
    const n_kv: usize = gf.getU32("hunyuan-dense.attention.head_count_kv") orelse 4;
    const head_dim: usize = gf.getU32("hunyuan-dense.attention.key_length") orelse 128;
    const rope_theta: f32 = gf.getF32("hunyuan-dense.rope.freq_base") orelse 11158840.0;
    const rms_eps: f32 = gf.getF32("hunyuan-dense.attention.layer_norm_rms_epsilon") orelse 1e-5;
    const bos_id: u32 = gf.getU32("tokenizer.ggml.bos_token_id") orelse 120000;
    const eos_id: u32 = gf.getU32("tokenizer.ggml.eos_token_id") orelse 120020;

    if (hidden != 2048 or ffn_dim != 6144 or n_heads != 16 or n_kv != 4 or head_dim != 128) {
        printf("[trihelix-forge] Unsupported hunyuan-dense shape: H={d} FF={d} Q={d} KV={d} hd={d}\n", .{
            hidden, ffn_dim, n_heads, n_kv, head_dim,
        });
        return error.UnsupportedModelShape;
    }

    const embd_ti = gf.findTensor("token_embd.weight") orelse return error.MissingEmbeddings;
    const vocab_size: usize = @intCast(embd_ti.dims[1]);
    const vocab_pad4: usize = (vocab_size + 3) & ~@as(usize, 3);

    printf("[trihelix-forge] Quantizing hunyuan-dense ({d}L, H={d}, FF={d}, 16Q/4KV, V={d}) -> .xdna v2 (mode={s})...\n", .{
        n_layers, hidden, ffn_dim, vocab_size, if (mse_search) "Dual8-Attn + MSE-IRON4-FFN + Q8-LM" else "Dual8-Attn + Fast-IRON4-FFN + Q8-LM",
    });

    var pool = q4.ThreadPool{};
    pool.init(16);
    defer pool.deinit();

    var sw = try xfmt.StreamingXdnaWriter.initWinFile(
        a,
        out_path,
        (if (mse_search) xfmt.FLAG_MSE_CALIBRATED else 0) | xfmt.FLAG_HAS_TOKENIZER | xfmt.FLAG_Q8_DENSE | xfmt.FLAG_WHT128_EXPERTS,
        2 * 1024 * 1024,
    );
    defer sw.deinit();

    try sw.addKvStr("arch", "hunyuan-dense");
    try sw.addKvStr("quant_recipe", if (mse_search) "hymt_dual8_attn_down_wht128_gu_q8lm_v2" else "hymt_dual8_attn_down_wht128_gu_fast_v2");
    try sw.addKvU32("n_layers", @intCast(n_layers));
    try sw.addKvU32("hidden", @intCast(hidden));
    try sw.addKvU32("ffn_dim", @intCast(ffn_dim));
    try sw.addKvU32("n_heads", @intCast(n_heads));
    try sw.addKvU32("n_kv", @intCast(n_kv));
    try sw.addKvU32("head_dim", @intCast(head_dim));
    try sw.addKvU32("vocab_size", @intCast(vocab_size));
    try sw.addKvU32("vocab_pad4", @intCast(vocab_pad4));
    try sw.addKvU32("bos_id", bos_id);
    try sw.addKvU32("eos_id", eos_id);
    try sw.addKvF32("rope_theta", rope_theta);
    try sw.addKvF32("rms_eps", rms_eps);

    // 1. Embedded BPE tokenizer blobs
    const tok_blobs = try serializeTokenizerBlobs(a, &gf);
    defer a.free(tok_blobs.vocab);
    defer a.free(tok_blobs.merges);
    try sw.writeTensor("tok.vocab", .raw_bytes, &.{@intCast(tok_blobs.vocab.len)}, tok_blobs.vocab, 0.0, 1.0);
    try sw.writeTensor("tok.merges", .raw_bytes, &.{@intCast(tok_blobs.merges.len)}, tok_blobs.merges, 0.0, 1.0);

    // 2. Tied token_embd + LM head in Planar Q8_BF16 (vocab_pad4 x 2048, ~263 MB)
    const raw_scratch = try a.alloc(u8, 64 * 1024 * 1024);
    defer a.free(raw_scratch);
    {
        const nb = hidden / 32;
        const rb = nb * 34;
        const q8_all = try a.alloc(u8, vocab_pad4 * rb);
        defer a.free(q8_all);
        @memset(q8_all, 0);

        const row_chunk: usize = 2048;
        const f32_tmp = try a.alloc(f32, row_chunk * hidden);
        defer a.free(f32_tmp);
        var r0: usize = 0;
        while (r0 < vocab_size) {
            const nr = @min(row_chunk, vocab_size - r0);
            try gf.readRowsF32(embd_ti, r0, nr, raw_scratch, f32_tmp[0 .. nr * hidden]);
            quantizeF32ToQ8(f32_tmp[0 .. nr * hidden], q8_all[r0 * rb .. (r0 + nr) * rb], nr, hidden);
            r0 += nr;
        }
        const q8p_all = try a.alloc(u8, vocab_pad4 * rb);
        defer a.free(q8p_all);
        q4.packQ8ToPlanar(q8_all, q8p_all, vocab_pad4, hidden);
        try sw.writeTensor("token_embd.q8p", .planar_q8_bf16, &.{ @intCast(vocab_pad4), @intCast(hidden) }, q8p_all, 0.0, 1.0);
    }

    // 3. Output RMSNorm
    {
        var out_norm: [2048]f32 = undefined;
        try gf.readRowsF32(gf.findTensor("output_norm.weight").?, 0, 1, raw_scratch, &out_norm);
        try sw.writeTensor("output_norm", .f32, &.{@intCast(hidden)}, std.mem.sliceAsBytes(&out_norm), 0.0, 1.0);
    }

    // 4. Stream all 32 layers into native Universal Single-PDI IRON blobs!
    const qkv_half_b = iron.matrixBytes(3072, hidden);
    const qkv_dual_buf = try a.alloc(u8, 2 * qkv_half_b);
    defer a.free(qkv_dual_buf);
    const o_half_b = iron.matrixBytes(hidden, hidden);
    const o_dual_buf = try a.alloc(u8, 2 * o_half_b);
    defer a.free(o_dual_buf);
    const gu_half_b = iron.matrixBytes(ffn_dim, hidden);
    const gu_buf = try a.alloc(u8, 2 * gu_half_b);
    defer a.free(gu_buf);
    const gu_f32 = try a.alloc(f32, ffn_dim * hidden);
    defer a.free(gu_f32);
    const dlo_half_b = iron.matrixBytes(hidden, 4096);
    const dlo_dual_buf = try a.alloc(u8, 2 * dlo_half_b);
    defer a.free(dlo_dual_buf);
    const dhi_dual_buf = try a.alloc(u8, 2 * o_half_b);
    defer a.free(dhi_dual_buf);
    const down_f32 = try a.alloc(f32, hidden * ffn_dim);
    defer a.free(down_f32);
    const dlo_f32 = try a.alloc(f32, hidden * 4096);
    defer a.free(dlo_f32);
    const dhi_f32 = try a.alloc(f32, hidden * 2048);
    defer a.free(dhi_f32);

    var agg_attn = xfmt.QuantMetrics{};
    var agg_ffn = xfmt.QuantMetrics{};
    var gbuf: [96]u8 = undefined;
    var xbuf: [96]u8 = undefined;

    for (0..n_layers) |l| {
        // Norms (F32)
        var n_h: [2048]f32 = undefined;
        var n_d: [128]f32 = undefined;
        try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&gbuf, "blk.{d}.attn_norm.weight", .{l})).?, 0, 1, raw_scratch, &n_h);
        try sw.writeTensor(try std.fmt.bufPrint(&xbuf, "blk.{d}.attn_norm", .{l}), .f32, &.{2048}, std.mem.sliceAsBytes(&n_h), 0.0, 1.0);
        try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&gbuf, "blk.{d}.ffn_norm.weight", .{l})).?, 0, 1, raw_scratch, &n_h);
        try sw.writeTensor(try std.fmt.bufPrint(&xbuf, "blk.{d}.ffn_norm", .{l}), .f32, &.{2048}, std.mem.sliceAsBytes(&n_h), 0.0, 1.0);
        try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&gbuf, "blk.{d}.attn_q_norm.weight", .{l})).?, 0, 1, raw_scratch, &n_d);
        try sw.writeTensor(try std.fmt.bufPrint(&xbuf, "blk.{d}.q_norm", .{l}), .f32, &.{128}, std.mem.sliceAsBytes(&n_d), 0.0, 1.0);
        try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&gbuf, "blk.{d}.attn_k_norm.weight", .{l})).?, 0, 1, raw_scratch, &n_d);
        try sw.writeTensor(try std.fmt.bufPrint(&xbuf, "blk.{d}.k_norm", .{l}), .f32, &.{128}, std.mem.sliceAsBytes(&n_d), 0.0, 1.0);

        // QKV Dual8 (6144 x 2048, mi=8): [Q_hi(2048), K_hi(512), V_hi(512), Q_lo(2048), K_lo(512), V_lo(512)]
        {
            const qb = iron.matrixBytes(2048, hidden);
            const kb = iron.matrixBytes(512, hidden);
            const hi = qkv_dual_buf[0..qkv_half_b];
            const lo = qkv_dual_buf[qkv_half_b..];
            var m = try quantizeRowsDualInt8(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&gbuf, "blk.{d}.attn_q.weight", .{l})).?, 0, 2048, hidden, 8, raw_scratch, hi[0..qb], lo[0..qb], mse_search);
            m.merge(try quantizeRowsDualInt8(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&gbuf, "blk.{d}.attn_k.weight", .{l})).?, 0, 512, hidden, 8, raw_scratch, hi[qb .. qb + kb], lo[qb .. qb + kb], mse_search));
            m.merge(try quantizeRowsDualInt8(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&gbuf, "blk.{d}.attn_v.weight", .{l})).?, 0, 512, hidden, 8, raw_scratch, hi[qb + kb ..], lo[qb + kb ..], mse_search));
            agg_attn.merge(m);
            try sw.writeTensor(try std.fmt.bufPrint(&xbuf, "blk.{d}.qkv_dual8.iron", .{l}), .iron_int4_mi8, &.{ 6144, 2048 }, qkv_dual_buf, m.rmse(), m.cosine());
        }

        // O Dual8 (4096 x 2048, mi=8): [O_hi(2048), O_lo(2048)]
        {
            const m = try quantizeRowsDualInt8(&pool, &gf, gf.findTensor(try std.fmt.bufPrint(&gbuf, "blk.{d}.attn_output.weight", .{l})).?, 0, hidden, hidden, 8, raw_scratch, o_dual_buf[0..o_half_b], o_dual_buf[o_half_b..], mse_search);
            agg_attn.merge(m);
            try sw.writeTensor(try std.fmt.bufPrint(&xbuf, "blk.{d}.o_dual8.iron", .{l}), .iron_int4_mi8, &.{ 4096, 2048 }, o_dual_buf, m.rmse(), m.cosine());
        }

        // Fused Gate+Up (12288 x 2048, mi=8) with orthonormal WHT-128 input rotation!
        {
            const n_tiles_gu = ffn_dim / 8;
            const tb_gu = iron.tileBytes(8, hidden);
            const mets_gu = try a.alloc(xfmt.QuantMetrics, n_tiles_gu);
            defer a.free(mets_gu);
            const CtxGu = struct {
                src: []f32,
                dst: []u8,
                mets: []xfmt.QuantMetrics,
                tb: usize,
                mse: bool,
                fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (t0_i..t1_i) |ti_i| {
                        const tile_f32 = c.src[ti_i * 8 * 2048 .. (ti_i + 1) * 8 * 2048];
                        for (0..8) |r| {
                            const row = tile_f32[r * 2048 .. (r + 1) * 2048];
                            var cb: usize = 0;
                            while (cb < 2048) : (cb += 128) q4.fwht128(row[cb..][0..128]);
                        }
                        c.mets[ti_i] = xfmt.quantizeTileF32Calibrated(
                            tile_f32,
                            c.dst[ti_i * c.tb .. (ti_i + 1) * c.tb],
                            8,
                            2048,
                            c.mse,
                        );
                    }
                }
            };
            var m = xfmt.QuantMetrics{};
            try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&gbuf, "blk.{d}.ffn_gate.weight", .{l})).?, 0, ffn_dim, raw_scratch, gu_f32);
            const ctx_g = CtxGu{ .src = gu_f32, .dst = gu_buf[0..gu_half_b], .mets = mets_gu, .tb = tb_gu, .mse = mse_search };
            pool.parallelForStep(n_tiles_gu, 1, CtxGu.run, @ptrCast(&ctx_g));
            for (mets_gu) |mm| m.merge(mm);

            try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&gbuf, "blk.{d}.ffn_up.weight", .{l})).?, 0, ffn_dim, raw_scratch, gu_f32);
            const ctx_u = CtxGu{ .src = gu_f32, .dst = gu_buf[gu_half_b..], .mets = mets_gu, .tb = tb_gu, .mse = mse_search };
            pool.parallelForStep(n_tiles_gu, 1, CtxGu.run, @ptrCast(&ctx_u));
            for (mets_gu) |mm| m.merge(mm);

            agg_ffn.merge(m);
            try sw.writeTensor(try std.fmt.bufPrint(&xbuf, "blk.{d}.gu.iron", .{l}), .iron_int4_mi8, &.{ 12288, 2048 }, gu_buf, m.rmse(), m.cosine());
        }

        // Down split: BOTH halves in 8-bit Dual8!
        //   cols 0..4096   -> down_lo_dual8 (2 x 2048x4096, mi=4 Dual8)
        //   cols 4096..6144 -> down_hi_dual8 (4096x2048, mi=8 Dual8)
        {
            try gf.readRowsF32(gf.findTensor(try std.fmt.bufPrint(&gbuf, "blk.{d}.ffn_down.weight", .{l})).?, 0, hidden, raw_scratch, down_f32);
            for (0..hidden) |r| {
                @memcpy(dlo_f32[r * 4096 .. (r + 1) * 4096], down_f32[r * ffn_dim .. r * ffn_dim + 4096]);
                @memcpy(dhi_f32[r * 2048 .. (r + 1) * 2048], down_f32[r * ffn_dim + 4096 .. (r + 1) * ffn_dim]);
            }

            // Quantize down_lo_dual8 (512 tiles of 4x4096 Dual8) in parallel
            const n_tiles_lo = hidden / 4;
            const tb_lo = iron.tileBytes(4, 4096);
            const mets_lo = try a.alloc(xfmt.QuantMetrics, n_tiles_lo);
            defer a.free(mets_lo);
            const CtxLo = struct {
                src: []const f32,
                d_hi: []u8,
                d_lo: []u8,
                mets: []xfmt.QuantMetrics,
                tb: usize,
                mse: bool,
                fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    var res_scr: [16384]f32 = undefined;
                    for (t0_i..t1_i) |ti_i| {
                        c.mets[ti_i] = xfmt.quantizeTileF32DualInt8(
                            c.src[ti_i * 4 * 4096 .. (ti_i + 1) * 4 * 4096],
                            c.d_hi[ti_i * c.tb .. (ti_i + 1) * c.tb],
                            c.d_lo[ti_i * c.tb .. (ti_i + 1) * c.tb],
                            &res_scr,
                            4,
                            4096,
                            c.mse,
                        );
                    }
                }
            };
            const ctx_lo = CtxLo{
                .src = dlo_f32,
                .d_hi = dlo_dual_buf[0..dlo_half_b],
                .d_lo = dlo_dual_buf[dlo_half_b..],
                .mets = mets_lo,
                .tb = tb_lo,
                .mse = mse_search,
            };
            pool.parallelForStep(n_tiles_lo, 1, CtxLo.run, @ptrCast(&ctx_lo));
            var m_lo = xfmt.QuantMetrics{};
            for (mets_lo) |mm| m_lo.merge(mm);
            agg_attn.merge(m_lo);
            try sw.writeTensor(try std.fmt.bufPrint(&xbuf, "blk.{d}.down_lo_dual8.iron", .{l}), .iron_int4_mi4, &.{ 4096, 4096 }, dlo_dual_buf, m_lo.rmse(), m_lo.cosine());

            // Quantize down_hi_dual8 (256 tiles of 8x2048) in parallel
            const n_tiles_hi = hidden / 8;
            const tb_hi = iron.tileBytes(8, 2048);
            const mets_hi = try a.alloc(xfmt.QuantMetrics, n_tiles_hi);
            defer a.free(mets_hi);
            const CtxHi = struct {
                src: []const f32,
                d_hi: []u8,
                d_lo: []u8,
                mets: []xfmt.QuantMetrics,
                tb: usize,
                mse: bool,
                fn run(t0_i: usize, t1_i: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    var res_scr: [16384]f32 = undefined;
                    for (t0_i..t1_i) |ti_i| {
                        c.mets[ti_i] = xfmt.quantizeTileF32DualInt8(
                            c.src[ti_i * 8 * 2048 .. (ti_i + 1) * 8 * 2048],
                            c.d_hi[ti_i * c.tb .. (ti_i + 1) * c.tb],
                            c.d_lo[ti_i * c.tb .. (ti_i + 1) * c.tb],
                            &res_scr,
                            8,
                            2048,
                            c.mse,
                        );
                    }
                }
            };
            const ctx_hi = CtxHi{
                .src = dhi_f32,
                .d_hi = dhi_dual_buf[0..o_half_b],
                .d_lo = dhi_dual_buf[o_half_b..],
                .mets = mets_hi,
                .tb = tb_hi,
                .mse = mse_search,
            };
            pool.parallelForStep(n_tiles_hi, 1, CtxHi.run, @ptrCast(&ctx_hi));
            var m_hi = xfmt.QuantMetrics{};
            for (mets_hi) |mm| m_hi.merge(mm);
            agg_attn.merge(m_hi);
            try sw.writeTensor(try std.fmt.bufPrint(&xbuf, "blk.{d}.down_hi_dual8.iron", .{l}), .iron_int4_mi8, &.{ 4096, 2048 }, dhi_dual_buf, m_hi.rmse(), m_hi.cosine());
        }

        if ((l + 1) % 8 == 0 or l + 1 == n_layers) {
            printf("  [trihelix-forge] layer {d}/{d} | Dual8 cos={d:.6} | FFN-INT4 cos={d:.6}\n", .{
                l + 1, n_layers, agg_attn.cosine(), agg_ffn.cosine(),
            });
        }
    }

    const total_bytes = try sw.finish();
    printf("[trihelix-forge] DONE hunyuan-dense in {d:.2} s | file={d:.2} MB ({d} tensors, 4096B-aligned) | Dual8 cos={d:.6} | FFN cos={d:.6}\n", .{
        (nowUs(freq) - t0) / 1_000_000.0,
        @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0),
        sw.entries.items.len,
        agg_attn.cosine(),
        agg_ffn.cosine(),
    });
}

fn packExpertsSubColsQ8Planar(
    pool: *q4.ThreadPool,
    a: std.mem.Allocator,
    ggml_type: gguf.GgmlType,
    raw_all: []const u8,
    n_exp: usize,
    M_exp: usize,
    full_K: usize,
    k_start: usize,
    k_len: usize,
    su: ?[]const f32,
    sv: ?[]const f32,
) ![]u8 {
    const rb_src = try ggml_type.rowBytes(full_K);
    const rb_q8 = (k_len / 32) * 34;
    const exp_q8_bytes = M_exp * rb_q8;
    const dst = try a.alloc(u8, n_exp * exp_q8_bytes);
    errdefer a.free(dst);

    if (su == null and sv == null and k_start == 0 and k_len == full_K and ggml_type == .Q8_0) {
        const FastCtx = struct {
            raw: []const u8,
            dst: []u8,
            exp_b: usize,
            M_exp: usize,
            k_len: usize,
            fn run(e0: usize, e1: usize, p: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(p));
                for (e0..e1) |e| {
                    q4.packQ8ToPlanar(
                        c.raw[e * c.exp_b .. (e + 1) * c.exp_b],
                        c.dst[e * c.exp_b .. (e + 1) * c.exp_b],
                        c.M_exp,
                        c.k_len,
                    );
                }
            }
        };
        const fctx = FastCtx{ .raw = raw_all, .dst = dst, .exp_b = exp_q8_bytes, .M_exp = M_exp, .k_len = k_len };
        pool.parallelForStep(n_exp, 1, FastCtx.run, @ptrCast(&fctx));
        return dst;
    }

    const Ctx = struct {
        gt: gguf.GgmlType,
        raw: []const u8,
        dst: []u8,
        rb_src: usize,
        exp_q8_bytes: usize,
        M_exp: usize,
        full_K: usize,
        k_start: usize,
        k_len: usize,
        su_p: ?[]const f32,
        sv_p: ?[]const f32,
        fn run(e0: usize, e1: usize, p: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(p));
            const q8_tmp = std.heap.c_allocator.alloc(u8, c.exp_q8_bytes) catch unreachable;
            defer std.heap.c_allocator.free(q8_tmp);
            const row_f32 = std.heap.c_allocator.alloc(f32, c.full_K) catch unreachable;
            defer std.heap.c_allocator.free(row_f32);
            const sub_f32 = std.heap.c_allocator.alloc(f32, c.M_exp * c.k_len) catch unreachable;
            defer std.heap.c_allocator.free(sub_f32);
            var col_buf: [128]f32 = undefined;

            for (e0..e1) |e| {
                const src_e = c.raw[e * c.M_exp * c.rb_src .. (e + 1) * c.M_exp * c.rb_src];
                for (0..c.M_exp) |r| {
                    gguf.dequantizeRow(c.gt, src_e[r * c.rb_src .. (r + 1) * c.rb_src], row_f32) catch unreachable;
                    if (c.su_p != null and c.sv_p != null) {
                        const svr = c.sv_p.?[r];
                        for (0..c.full_K) |col| row_f32[col] *= svr * c.su_p.?[col];
                        var cb: usize = 0;
                        while (cb < c.full_K) : (cb += 128) q4.fwht128(row_f32[cb..][0..128]);
                    }
                    @memcpy(sub_f32[r * c.k_len .. (r + 1) * c.k_len], row_f32[c.k_start .. c.k_start + c.k_len]);
                }
                if (c.su_p != null and c.sv_p != null) {
                    var rb_i: usize = 0;
                    while (rb_i < c.M_exp) : (rb_i += 128) {
                        for (0..c.k_len) |col| {
                            for (0..128) |k| col_buf[k] = sub_f32[(rb_i + k) * c.k_len + col];
                            q4.fwht128(&col_buf);
                            for (0..128) |k| sub_f32[(rb_i + k) * c.k_len + col] = col_buf[k];
                        }
                    }
                }
                quantizeF32ToQ8(sub_f32, q8_tmp, c.M_exp, c.k_len);
                q4.packQ8ToPlanar(q8_tmp, c.dst[e * c.exp_q8_bytes .. (e + 1) * c.exp_q8_bytes], c.M_exp, c.k_len);
            }
        }
    };
    const ctx = Ctx{
        .gt = ggml_type,
        .raw = raw_all,
        .dst = dst,
        .rb_src = rb_src,
        .exp_q8_bytes = exp_q8_bytes,
        .M_exp = M_exp,
        .full_K = full_K,
        .k_start = k_start,
        .k_len = k_len,
        .su_p = su,
        .sv_p = sv,
    };
    pool.parallelForStep(n_exp, 1, Ctx.run, @ptrCast(&ctx));
    return dst;
}

fn quantizeExpertsSubColsRotatedCalibrated(
    pool: *q4.ThreadPool,
    ggml_type: gguf.GgmlType,
    raw_all: []const u8,
    n_exp: usize,
    M_exp: usize,
    full_K: usize,
    k_start: usize,
    k_len: usize,
    mi: usize,
    su: []const f32,
    sv: []const f32,
    dst_all: []u8,
    mse_search: bool,
) !xfmt.QuantMetrics {
    const rb = try ggml_type.rowBytes(full_K);
    const exp_raw_bytes = M_exp * rb;
    const slab_bytes = iron.matrixBytes(M_exp, k_len);
    const exp_mets = try std.heap.c_allocator.alloc(xfmt.QuantMetrics, n_exp);
    defer std.heap.c_allocator.free(exp_mets);

    const Ctx = struct {
        gt: gguf.GgmlType,
        raw: []const u8,
        dst: []u8,
        su_p: []const f32,
        sv_p: []const f32,
        mets: []xfmt.QuantMetrics,
        exp_raw: usize,
        rb: usize,
        M_exp: usize,
        full_K: usize,
        k_start: usize,
        k_len: usize,
        mi: usize,
        slab_b: usize,
        mse: bool,
        fn run(e0: usize, e1: usize, p: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(p));
            const mat = std.heap.c_allocator.alloc(f32, c.M_exp * c.full_K) catch unreachable;
            defer std.heap.c_allocator.free(mat);
            const sub = std.heap.c_allocator.alloc(f32, c.M_exp * c.k_len) catch unreachable;
            defer std.heap.c_allocator.free(sub);
            var col_buf: [128]f32 = undefined;
            const tb = iron.tileBytes(c.mi, c.k_len);
            const n_tiles = c.M_exp / c.mi;

            for (e0..e1) |e| {
                const src_e = c.raw[e * c.exp_raw .. (e + 1) * c.exp_raw];
                const dst_e = c.dst[e * c.slab_b .. (e + 1) * c.slab_b];
                for (0..c.M_exp) |r| {
                    const row = mat[r * c.full_K .. (r + 1) * c.full_K];
                    gguf.dequantizeRow(c.gt, src_e[r * c.rb .. (r + 1) * c.rb], row) catch unreachable;
                    const svr = c.sv_p[r];
                    for (0..c.full_K) |col| row[col] *= svr * c.su_p[col];
                    var cb: usize = 0;
                    while (cb < c.full_K) : (cb += 128) q4.fwht128(row[cb..][0..128]);
                    @memcpy(sub[r * c.k_len .. (r + 1) * c.k_len], row[c.k_start .. c.k_start + c.k_len]);
                }
                var rb_i: usize = 0;
                while (rb_i < c.M_exp) : (rb_i += 128) {
                    for (0..c.k_len) |col| {
                        for (0..128) |k| col_buf[k] = sub[(rb_i + k) * c.k_len + col];
                        q4.fwht128(&col_buf);
                        for (0..128) |k| sub[(rb_i + k) * c.k_len + col] = col_buf[k];
                    }
                }
                var em = xfmt.QuantMetrics{};
                for (0..n_tiles) |t| {
                    const s0 = t * c.mi * c.k_len;
                    em.merge(xfmt.quantizeTileF32Calibrated(sub[s0 .. s0 + c.mi * c.k_len], dst_e[t * tb .. (t + 1) * tb], c.mi, c.k_len, c.mse));
                }
                c.mets[e] = em;
            }
        }
    };
    const qctx = Ctx{
        .gt = ggml_type,
        .raw = raw_all,
        .dst = dst_all,
        .su_p = su,
        .sv_p = sv,
        .mets = exp_mets,
        .exp_raw = exp_raw_bytes,
        .rb = rb,
        .M_exp = M_exp,
        .full_K = full_K,
        .k_start = k_start,
        .k_len = k_len,
        .mi = mi,
        .slab_b = slab_bytes,
        .mse = mse_search,
    };
    pool.parallelForStep(n_exp, 1, Ctx.run, @ptrCast(&qctx));

    var tot = xfmt.QuantMetrics{};
    for (exp_mets) |m| tot.merge(m);
    return tot;
}

/// Stream-quantize `Inkling-2-Mini` (`inkling2_loop`, 24 physical layers / 48 looped visits, 128 experts/L)
/// into a standalone `.xdna` v2 checkpoint (`Planar Q8` dense + layers `20..23` experts, `WHT-128` IRON INT4 + Q8 tail layers `0..19`).
pub fn runQuantizeInkling2(
    a: std.mem.Allocator,
    freq: i64,
    gguf_path: [*:0]const u8,
    out_path: [*:0]const u8,
    mse_search: bool,
) !void {
    const t0 = nowUs(freq);
    var gf = try gguf.GgufFile.openWithMeta(a, gguf_path);
    defer gf.close();

    const N_PHYS: usize = 24;
    const HIDDEN: usize = 2304;
    const N_EXP: usize = 128;
    const EXP_FF: usize = 1152;
    const CORE_START: usize = 6;
    const CORE_END: usize = 18;
    const N_PASSES: usize = 3;
    const GATE_RANK: usize = 64;

    const embd_ti = gf.findTensor("token_embd.weight") orelse return error.MissingEmbeddings;
    const vocab_size: usize = @intCast(embd_ti.dims[1]);
    const vocab_unpadded: usize = gf.getU32("inkling2_loop.vocab_size_unpadded") orelse 200058;
    const rms_eps: f32 = gf.getF32("inkling2_loop.attention.layer_norm_rms_epsilon") orelse 1e-6;
    const eos_id: u32 = gf.getU32("tokenizer.ggml.eos_token_id") orelse 200006;

    printf("[trihelix-forge] Stream-quantizing Inkling-2-Mini (24L->48L loop, 128 exp/L, H=2304, V={d}/{d}) -> .xdna v2 (mse={})...\n", .{
        vocab_unpadded, vocab_size, mse_search,
    });

    var pool = q4.ThreadPool{};
    pool.init(16);
    defer pool.deinit();

    var sw = try xfmt.StreamingXdnaWriter.initWinFile(
        a,
        out_path,
        (if (mse_search) xfmt.FLAG_MSE_CALIBRATED else 0) | xfmt.FLAG_HAS_TOKENIZER | xfmt.FLAG_Q8_DENSE | xfmt.FLAG_WHT128_EXPERTS,
        2 * 1024 * 1024,
    );
    defer sw.deinit();

    try sw.addKvStr("arch", "inkling2_loop");
    try sw.addKvStr("quant_recipe", "inkling2_q8dense_mxfp8tail_wht128_v2");
    try sw.addKvU32("n_layers", N_PHYS);
    try sw.addKvU32("hidden", HIDDEN);
    try sw.addKvU32("ffn_dim", EXP_FF);
    try sw.addKvU32("n_exp", N_EXP);
    const lm_rows: usize = ((vocab_unpadded + 3) / 4) * 4;
    try sw.addKvU32("vocab_size", @intCast(vocab_size));
    try sw.addKvU32("vocab_unpadded", @intCast(vocab_unpadded));
    try sw.addKvU32("lm_head_rows", @intCast(lm_rows));
    try sw.addKvU32("eos_id", eos_id);
    try sw.addKvF32("rms_eps", rms_eps);
    try sw.addKvU32("core_start", CORE_START);
    try sw.addKvU32("core_end", CORE_END);
    try sw.addKvU32("n_passes", N_PASSES);
    try sw.addKvU32("gate_rank", GATE_RANK);

    // 1. Embedded BPE tokenizer
    {
        const tok_blobs = try serializeTokenizerBlobs(a, &gf);
        defer a.free(tok_blobs.vocab);
        defer a.free(tok_blobs.merges);
        try sw.writeTensor("tok.vocab", .raw_bytes, &.{@intCast(tok_blobs.vocab.len)}, tok_blobs.vocab, 0.0, 1.0);
        try sw.writeTensor("tok.merges", .raw_bytes, &.{@intCast(tok_blobs.merges.len)}, tok_blobs.merges, 0.0, 1.0);
    }

    const raw_scratch = try a.alloc(u8, 64 * 1024 * 1024);
    defer a.free(raw_scratch);

    // 2. Token embeddings as F16
    {
        const emb_f16_bytes = try a.alloc(u8, vocab_size * HIDDEN * 2);
        defer a.free(emb_f16_bytes);
        const emb_f16: [*]f16 = @ptrCast(@alignCast(emb_f16_bytes.ptr));
        const row_chunk: usize = 4096;
        const f32_tmp = try a.alloc(f32, row_chunk * HIDDEN);
        defer a.free(f32_tmp);
        var r0: usize = 0;
        while (r0 < vocab_size) {
            const nr = @min(row_chunk, vocab_size - r0);
            try gf.readRowsF32(embd_ti, r0, nr, raw_scratch, f32_tmp[0 .. nr * HIDDEN]);
            q4.storeF32ToF16(emb_f16[r0 * HIDDEN .. (r0 + nr) * HIDDEN], f32_tmp[0 .. nr * HIDDEN]);
            r0 += nr;
        }
        try sw.writeTensor("token_embd.f16", .f16, &.{ @intCast(vocab_size), HIDDEN }, emb_f16_bytes, 0.0, 1.0);
    }

    try writeGgufF32Tensor(a, &sw, &gf, "token_embd_norm.weight", "token_embd_norm", 1, HIDDEN, raw_scratch);
    try writeGgufF32Tensor(a, &sw, &gf, "output_norm.weight", "output_norm", 1, HIDDEN, raw_scratch);
    try writeGgufF32Tensor(a, &sw, &gf, "output_res_query.weight", "output_res_query", 1, HIDDEN, raw_scratch);

    // Lossless Planar Q8_BF16 LM head padded to multiple of 4 rows (200060 x 2304)
    {
        const lm_ti = gf.findTensor("output.weight") orelse embd_ti;
        const rb = (HIDDEN / 32) * 34;
        const lm_q8 = try a.alloc(u8, lm_rows * rb);
        defer a.free(lm_q8);
        if (lm_ti.ggml_type == .Q8_0) {
            try gf.reader.seekTo(lm_ti.data_offset);
            try gf.reader.readExact(lm_q8);
        } else {
            const f32_row = try a.alloc(f32, HIDDEN);
            defer a.free(f32_row);
            for (0..lm_rows) |r| {
                try gf.readRowsF32(lm_ti, r, 1, raw_scratch, f32_row);
                quantizeF32ToQ8(f32_row, lm_q8[r * rb .. (r + 1) * rb], 1, HIDDEN);
            }
        }
        const lm_q8p = try a.alloc(u8, lm_q8.len);
        defer a.free(lm_q8p);
        q4.packQ8ToPlanar(lm_q8, lm_q8p, lm_rows, HIDDEN);
        try sw.writeTensor("lm_head.q8p", .planar_q8_bf16, &.{ @intCast(lm_rows), HIDDEN }, lm_q8p, 0.0, 1.0);
    }

    // 800 MiB raw scratch for Q8_0 128 x 2304 x 2304 (688.5 MiB)
    const exp_raw_buf = try a.alloc(u8, 800 * 1024 * 1024);
    defer a.free(exp_raw_buf);
    const gu_iron_buf = try a.alloc(u8, N_EXP * iron.matrixBytes(2 * EXP_FF, 2048));
    defer a.free(gu_iron_buf);
    const dn_iron_buf = try a.alloc(u8, N_EXP * iron.matrixBytes(HIDDEN, 512));
    defer a.free(dn_iron_buf);

    var agg_met = xfmt.QuantMetrics{};
    var nb: [128]u8 = undefined;
    var xb: [128]u8 = undefined;

    for (0..N_PHYS) |l| {
        const is_swa = ((l + 1) % 6 != 0);

        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_q_clip.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.attn_q_clip", .{l}), 24, 128, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_rel_clip.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.attn_rel_clip", .{l}), 24, 16, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_rel_bias.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.attn_rel_bias", .{l}), 1024, 16, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_k_conv.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.attn_k_conv", .{l}), 1024, 4, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_v_conv.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.attn_v_conv", .{l}), 1024, 4, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_post_conv.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.attn_post_conv", .{l}), HIDDEN, 4, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_post_conv.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.ffn_post_conv", .{l}), HIDDEN, 4, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.ffn_norm", .{l}), 1, HIDDEN, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.router.f32", .{l}), N_EXP, HIDDEN, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.exp_probs_b.bias", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.exp_probs_b", .{l}), 1, N_EXP, raw_scratch);
        try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.ffn_res_query.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.ffn_res_query", .{l}), 1, HIDDEN, raw_scratch);

        if (l > 0) {
            const rq_rows: usize = if (is_swa) 1 else 3;
            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_res_query.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.attn_res_query", .{l}), rq_rows, HIDDEN, raw_scratch);
        }
        if (is_swa) {
            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_norm.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.attn_norm", .{l}), 1, HIDDEN, raw_scratch);
        } else {
            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_q_inp_norm.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.attn_q_inp_norm", .{l}), 1, HIDDEN, raw_scratch);
            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_k_inp_norm.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.attn_k_inp_norm", .{l}), 1, HIDDEN, raw_scratch);
            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_v_inp_norm.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.attn_v_inp_norm", .{l}), 1, HIDDEN, raw_scratch);
            const kcp = try loadTensorAsQ8Planar(a, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_k_conv_proj.weight", .{l}), 32, HIDDEN);
            defer a.free(kcp);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.attn_k_conv_proj.q8p", .{l}), .planar_q8_bf16, &.{ 32, HIDDEN }, kcp, 0.0, 1.0);
            const vcp = try loadTensorAsQ8Planar(a, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.attn_v_conv_proj.weight", .{l}), 32, HIDDEN);
            defer a.free(vcp);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.attn_v_conv_proj.q8p", .{l}), .planar_q8_bf16, &.{ 32, HIDDEN }, vcp, 0.0, 1.0);
        }

        // Dense attention weights in lossless Planar Q8_BF16
        const dense_specs = [_]struct { g: []const u8, x: []const u8, r: usize, c: usize }{
            .{ .g = "attn_q.weight", .x = "attn_q.q8p", .r = 3072, .c = HIDDEN },
            .{ .g = "attn_gate.weight", .x = "attn_gate.q8p", .r = 3072, .c = HIDDEN },
            .{ .g = "attn_k.weight", .x = "attn_k.q8p", .r = 1024, .c = HIDDEN },
            .{ .g = "attn_v.weight", .x = "attn_v.q8p", .r = 1024, .c = HIDDEN },
            .{ .g = "attn_output.weight", .x = "attn_output.q8p", .r = HIDDEN, .c = 3072 },
            .{ .g = "attn_rel.weight", .x = "attn_rel.q8p", .r = 384, .c = HIDDEN },
            .{ .g = "attn_sink_proj.weight", .x = "attn_sink.q8p", .r = 24, .c = HIDDEN },
        };
        for (dense_specs) |sp| {
            const b = try loadTensorAsQ8Planar(a, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.{s}", .{ l, sp.g }), sp.r, sp.c);
            defer a.free(b);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.{s}", .{ l, sp.x }), .planar_q8_bf16, &.{ @intCast(sp.r), @intCast(sp.c) }, b, 0.0, 1.0);
        }

        if (l >= CORE_START and l < CORE_END) {
            try writeGgufF32Tensor(a, &sw, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.loop_msg_query.weight", .{l}), try std.fmt.bufPrint(&xb, "blk.{d}.loop_msg_query", .{l}), 4, HIDDEN, raw_scratch);
            const ctrls = [_][]const u8{ "q", "k", "v", "ffn" };
            for (ctrls) |cn| {
                const dn = try loadTensorAsQ8Planar(a, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.loop_{s}_ctrl_down.weight", .{ l, cn }), GATE_RANK, 2 * HIDDEN);
                defer a.free(dn);
                try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.loop_{s}_ctrl_down.q8p", .{ l, cn }), .planar_q8_bf16, &.{ GATE_RANK, 2 * HIDDEN }, dn, 0.0, 1.0);

                const gn = try loadTensorAsQ8Planar(a, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.loop_{s}_ctrl_gain.weight", .{ l, cn }), HIDDEN, GATE_RANK);
                defer a.free(gn);
                try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.loop_{s}_ctrl_gain.q8p", .{ l, cn }), .planar_q8_bf16, &.{ HIDDEN, GATE_RANK }, gn, 0.0, 1.0);

                const fg = try loadTensorAsQ8Planar(a, &gf, try std.fmt.bufPrint(&nb, "blk.{d}.loop_{s}_ctrl_forget.weight", .{ l, cn }), HIDDEN, GATE_RANK);
                defer a.free(fg);
                try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.loop_{s}_ctrl_forget.q8p", .{ l, cn }), .planar_q8_bf16, &.{ HIDDEN, GATE_RANK }, fg, 0.0, 1.0);
            }
        }

        // MoE Routed Experts
        const tgu = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_up_exps.weight", .{l})).?;
        const sz_gu = (try tgu.ggml_type.rowBytes(HIDDEN)) * (2 * EXP_FF) * N_EXP;
        if (sz_gu > exp_raw_buf.len) return error.ScratchTooSmall;
        try gf.reader.seekTo(tgu.data_offset);
        try gf.reader.readExact(exp_raw_buf[0..sz_gu]);

        const tdn = gf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.ffn_down_exps.weight", .{l})).?;
        const sz_dn = (try tdn.ggml_type.rowBytes(EXP_FF)) * HIDDEN * N_EXP;
        if (sz_dn > exp_raw_buf.len) return error.ScratchTooSmall;

        if (l >= 20) {
            // Tail layers 20..23: lossless Planar Q8_BF16
            const gu_q8p = try packExpertsSubColsQ8Planar(&pool, a, tgu.ggml_type, exp_raw_buf[0..sz_gu], N_EXP, 2 * EXP_FF, HIDDEN, 0, HIDDEN, null, null);
            defer a.free(gu_q8p);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.exp_gu.q8p", .{l}), .planar_q8_bf16, &.{ N_EXP, 2 * EXP_FF, HIDDEN }, gu_q8p, 0.0, 1.0);

            try gf.reader.seekTo(tdn.data_offset);
            try gf.reader.readExact(exp_raw_buf[0..sz_dn]);
            const dn_q8p = try packExpertsSubColsQ8Planar(&pool, a, tdn.ggml_type, exp_raw_buf[0..sz_dn], N_EXP, HIDDEN, EXP_FF, 0, EXP_FF, null, null);
            defer a.free(dn_q8p);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.exp_dn.q8p", .{l}), .planar_q8_bf16, &.{ N_EXP, HIDDEN, EXP_FF }, dn_q8p, 0.0, 1.0);
        } else {
            // Layers 0..19: WHT-128 rotated IRON INT4 NPU slabs + lossless Planar Q8_BF16 tails
            const ROT_FLOATS: usize = HIDDEN + (2 * EXP_FF) + EXP_FF + HIDDEN;
            var rot_signs: [ROT_FLOATS]f32 = undefined;
            const seed_base: u64 = 0x517cc1b727220a95 *% (@as(u64, l) + 1);
            const su_gu = rot_signs[0..HIDDEN];
            const sv_gu = rot_signs[HIDDEN .. HIDDEN + 2 * EXP_FF];
            const su_dn = rot_signs[HIDDEN + 2 * EXP_FF .. HIDDEN + 2 * EXP_FF + EXP_FF];
            const sv_dn = rot_signs[HIDDEN + 2 * EXP_FF + EXP_FF .. ROT_FLOATS];
            q4.fillRademacherSigns(su_gu, seed_base + 1);
            q4.fillRademacherSigns(sv_gu, seed_base + 2);
            q4.fillRademacherSigns(su_dn, seed_base + 3);
            q4.fillRademacherSigns(sv_dn, seed_base + 4);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.exp_rot.f32", .{l}), .f32, &.{ROT_FLOATS}, std.mem.sliceAsBytes(&rot_signs), 0.0, 1.0);

            const m_gu0 = try quantizeExpertsSubColsRotatedCalibrated(&pool, tgu.ggml_type, exp_raw_buf[0..sz_gu], N_EXP, 2 * EXP_FF, HIDDEN, 0, 2048, 8, su_gu, sv_gu, gu_iron_buf, mse_search);
            agg_met.merge(m_gu0);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.exp_gu_k0.iron", .{l}), .iron_int4_mi8, &.{ N_EXP, 2 * EXP_FF, 2048 }, gu_iron_buf, m_gu0.rmse(), m_gu0.cosine());
            const gu_k1 = try packExpertsSubColsQ8Planar(&pool, a, tgu.ggml_type, exp_raw_buf[0..sz_gu], N_EXP, 2 * EXP_FF, HIDDEN, 2048, 256, su_gu, sv_gu);
            defer a.free(gu_k1);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.exp_gu_k1.q8p", .{l}), .planar_q8_bf16, &.{ N_EXP, 2 * EXP_FF, 256 }, gu_k1, 0.0, 1.0);

            try gf.reader.seekTo(tdn.data_offset);
            try gf.reader.readExact(exp_raw_buf[0..sz_dn]);
            const m_dn0 = try quantizeExpertsSubColsRotatedCalibrated(&pool, tdn.ggml_type, exp_raw_buf[0..sz_dn], N_EXP, HIDDEN, EXP_FF, 0, 512, 32, su_dn, sv_dn, dn_iron_buf, mse_search);
            agg_met.merge(m_dn0);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.exp_dn_k0.iron", .{l}), .iron_int4_mi32, &.{ N_EXP, HIDDEN, 512 }, dn_iron_buf, m_dn0.rmse(), m_dn0.cosine());
            const m_dn1 = try quantizeExpertsSubColsRotatedCalibrated(&pool, tdn.ggml_type, exp_raw_buf[0..sz_dn], N_EXP, HIDDEN, EXP_FF, 512, 512, 32, su_dn, sv_dn, dn_iron_buf, mse_search);
            agg_met.merge(m_dn1);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.exp_dn_k1.iron", .{l}), .iron_int4_mi32, &.{ N_EXP, HIDDEN, 512 }, dn_iron_buf, m_dn1.rmse(), m_dn1.cosine());
            const dn_k2 = try packExpertsSubColsQ8Planar(&pool, a, tdn.ggml_type, exp_raw_buf[0..sz_dn], N_EXP, HIDDEN, EXP_FF, 1024, 128, su_dn, sv_dn);
            defer a.free(dn_k2);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.exp_dn_k2.q8p", .{l}), .planar_q8_bf16, &.{ N_EXP, HIDDEN, 128 }, dn_k2, 0.0, 1.0);
        }

        if ((l + 1) % 6 == 0) {
            printf("  quantized & streamed {d}/24 physical layers ({d:.1} s | rot_moe_cos={d:.6} rmse={d:.6})...\n", .{
                l + 1, (nowUs(freq) - t0) / 1_000_000.0, agg_met.cosine(), agg_met.rmse(),
            });
        }
    }

    const total_bytes = try sw.finish();
    const dt_s = (nowUs(freq) - t0) / 1_000_000.0;
    printf(
        "[trihelix-forge] DONE Inkling-2-Mini v2 in {d:.2} s | file={d:.2} GB ({d} tensors, 4096B-aligned) | rot_moe RMSE={d:.6} cos={d:.6}\n",
        .{ dt_s, @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0 * 1024.0), sw.entries.items.len, agg_met.rmse(), agg_met.cosine() },
    );
}

/// Convert `RadixArk/Qwen4-35B-A3B-Dflash2` (`config.json` + `model.safetensors` BF16) directly into a
/// standalone 4096B-aligned `.xdna` drafter (`arch="qwen4_dflash2"`, zero double-quantization!):
///   - Full 8-bit `Planar Q8_BF16` for `fc`, `aconv_proj`, `fconv_proj`, `qkv`, `wo`, `mlp_dn1`, `sel_hidden`, & codebooks
///   - Dual 8-bit `Hi4 + Lo4` IRON (`mlp_gu` `12288x2048` + `mlp_dn0` `2048x4096`) for 32-core XDNA 2 NPU `universal_int4_b16`!
pub fn runQuantizeDflash2(
    a: std.mem.Allocator,
    freq: i64,
    dflash_dir_z: [*:0]const u8,
    out_path: [*:0]const u8,
    mse_search: bool,
) !void {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
    const t0 = nowUs(freq);
    const dir = std.mem.span(dflash_dir_z);

    var cfg_pbuf: [512]u8 = @splat(0);
    const cfg_ps = try std.fmt.bufPrint(cfg_pbuf[0..510], "{s}\\config.json", .{dir});
    cfg_pbuf[cfg_ps.len] = 0;
    const cfg_fh = win.CreateFileA(@ptrCast(&cfg_pbuf), win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
    if (@intFromPtr(cfg_fh) == win.INVALID_HANDLE_VALUE) return error.ConfigNotFound;
    defer _ = win.CloseHandle(cfg_fh);
    var cfg_sz: i64 = 0;
    if (win.GetFileSizeEx(cfg_fh, &cfg_sz) == 0 or cfg_sz <= 0) return error.InvalidConfig;
    const cfg_bytes = try a.alloc(u8, @intCast(cfg_sz));
    defer a.free(cfg_bytes);
    {
        var got: win.DWORD = 0;
        if (win.ReadFile(cfg_fh, cfg_bytes.ptr, @intCast(cfg_sz), &got, null) == 0 or got != cfg_sz) return error.IoFailed;
    }

    const parsed_cfg = try std.json.parseFromSlice(std.json.Value, a, cfg_bytes, .{});
    defer parsed_cfg.deinit();
    const croot = parsed_cfg.value.object;
    const getU = struct {
        fn f(o: std.json.ObjectMap, k: []const u8, fb: u32) u32 {
            const v = o.get(k) orelse return fb;
            return switch (v) {
                .integer => |i| @intCast(i),
                .float => |fl| @intFromFloat(fl),
                else => fb,
            };
        }
    }.f;
    const getF = struct {
        fn f(o: std.json.ObjectMap, k: []const u8, fb: f32) f32 {
            const v = o.get(k) orelse return fb;
            return switch (v) {
                .float => |fl| @floatCast(fl),
                .integer => |i| @floatFromInt(i),
                else => fb,
            };
        }
    }.f;

    const hidden: usize = getU(croot, "hidden_size", 2048);
    const ff_dim: usize = getU(croot, "intermediate_size", 6144);
    const n_layers: usize = getU(croot, "num_hidden_layers", 5);
    const n_heads: usize = getU(croot, "num_attention_heads", 16);
    const n_kv: usize = getU(croot, "num_key_value_heads", 2);
    const head_dim: usize = getU(croot, "head_dim", 128);
    const vocab_size: usize = getU(croot, "vocab_size", 248320);
    const win_sz: u32 = getU(croot, "sliding_window", 2048);
    const is_causal: u32 = if (croot.get("is_causal")) |ic| (if (ic == .bool and ic.bool) @as(u32, 1) else 0) else 1;
    const rope_theta: f32 = blk_rt: {
        if (croot.get("rope_parameters")) |rp| {
            if (rp == .object) break :blk_rt getF(rp.object, "rope_theta", 10_000_000.0);
        }
        break :blk_rt getF(croot, "rope_theta", 10_000_000.0);
    };
    const rms_eps: f32 = getF(croot, "rms_norm_eps", 1e-6);

    const dc_obj = croot.get("dflash_config").?.object;
    const block_size: u32 = getU(dc_obj, "block_size", 8);
    const mask_id: u32 = getU(dc_obj, "mask_token_id", 248077);
    const conv_kernel: u32 = getU(dc_obj, "conv_kernel_size", 2);
    const conv_group: u32 = getU(dc_obj, "conv_group_size", 16);
    const sel_rank: usize = getU(dc_obj, "selector_rank", 256);
    const sel_topk: u32 = getU(dc_obj, "selector_top_k", 16);
    var target_layers: [5]u32 = .{ 20, 24, 28, 32, 36 };
    if (dc_obj.get("target_layer_ids")) |tl_v| {
        if (tl_v == .array and tl_v.array.items.len == 5) {
            for (0..5) |i| target_layers[i] = @as(u32, @intCast(tl_v.array.items[i].integer)) + 1;
        }
    }

    // Memory-map `model.safetensors` (`790 MB` BF16)
    var st_pbuf: [512]u8 = @splat(0);
    const st_ps = try std.fmt.bufPrint(st_pbuf[0..510], "{s}\\model.safetensors", .{dir});
    st_pbuf[st_ps.len] = 0;
    const st_fh = win.CreateFileA(@ptrCast(&st_pbuf), win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
    if (@intFromPtr(st_fh) == win.INVALID_HANDLE_VALUE) return error.SafetensorsNotFound;
    defer _ = win.CloseHandle(st_fh);
    var st_sz_i64: i64 = 0;
    if (win.GetFileSizeEx(st_fh, &st_sz_i64) == 0 or st_sz_i64 <= 8) return error.InvalidSafetensors;
    const st_sz: usize = @intCast(st_sz_i64);
    const st_mh = win.CreateFileMappingA(st_fh, null, win.PAGE_READONLY, 0, 0, null) orelse return error.MmapFailed;
    defer _ = win.CloseHandle(st_mh);
    const st_vp = win.MapViewOfFile(st_mh, win.FILE_MAP_READ, 0, 0, 0) orelse return error.MmapFailed;
    defer _ = win.UnmapViewOfFile(st_vp);
    const st_raw: []const u8 = @as([*]const u8, @ptrCast(st_vp))[0..st_sz];

    const hdr_len: usize = @intCast(std.mem.readInt(u64, st_raw[0..8], .little));
    const parsed_st = try std.json.parseFromSlice(std.json.Value, a, st_raw[8 .. 8 + hdr_len], .{});
    defer parsed_st.deinit();
    const sroot = parsed_st.value.object;
    const payload = st_raw[8 + hdr_len ..];

    const getBf16 = struct {
        fn f(sr: std.json.ObjectMap, pay: []const u8, name: []const u8) ![]align(1) const u16 {
            const tv = sr.get(name) orelse return error.TensorNotFound;
            const offs = tv.object.get("data_offsets").?.array.items;
            const b0: usize = @intCast(offs[0].integer);
            const b1: usize = @intCast(offs[1].integer);
            const ptr: [*]align(1) const u16 = @ptrCast(pay.ptr + b0);
            return ptr[0 .. (b1 - b0) / 2];
        }
    }.f;

    const bf16ToF32Alloc = struct {
        fn f(alloc: std.mem.Allocator, src: []align(1) const u16) ![]u8 {
            const out = try alloc.alloc(u8, src.len * 4);
            const fp: [*]f32 = @ptrCast(@alignCast(out.ptr));
            for (src, 0..) |u, i| fp[i] = iron.bf16ToF32(u);
            return out;
        }
    }.f;

    const bf16ToPlanarQ8 = struct {
        fn f(alloc: std.mem.Allocator, pool_p: *q4.ThreadPool, src: []align(1) const u16, n_rows: usize, K: usize) ![]u8 {
            const nb = K / 32;
            const out = try alloc.alloc(u8, n_rows * K + n_rows * nb * 2);
            const Ctx = struct {
                s: []align(1) const u16,
                d: []u8,
                nr: usize,
                K: usize,
                fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const nb_l = c.K / 32;
                    const sc_base: [*]align(1) u16 = @ptrCast(c.d.ptr + c.nr * c.K);
                    for (r0..r1) |r| {
                        const sr = c.s[r * c.K .. (r + 1) * c.K];
                        const wp = c.d.ptr + r * c.K;
                        const sp = sc_base + r * nb_l;
                        for (0..nb_l) |b| {
                            var vals: [32]f32 = undefined;
                            var amax: f32 = 0.0;
                            for (0..32) |i| {
                                const v = iron.bf16ToF32(sr[b * 32 + i]);
                                vals[i] = v;
                                const av = @abs(v);
                                if (av > amax) amax = av;
                            }
                            const sc_bf = iron.f32ToBf16(amax / 127.0);
                            sp[b] = sc_bf;
                            const sc_eff = iron.bf16ToF32(sc_bf);
                            const inv: f32 = if (sc_eff > 1e-30) 1.0 / sc_eff else 0.0;
                            for (0..32) |i| {
                                const qi: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(vals[i] * inv))), -127, 127);
                                const u_val: u8 = @bitCast(@as(i8, @intCast(qi)));
                                wp[b * 32 + i] = u_val ^ 0x80;
                            }
                        }
                    }
                }
            };
            const ctx = Ctx{ .s = src, .d = out, .nr = n_rows, .K = K };
            pool_p.parallelForStep(n_rows, 16, Ctx.run, @ptrCast(&ctx));
            return out;
        }
    }.f;

    printf("[trihelix-forge] Converting BF16 RadixArk DFlash2 ({d}L, H={d}, FF={d}, B={d}, V={d}) -> .xdna (Q8-Attn/Codebook + Dual8-NPU-MLP)...\n", .{
        n_layers, hidden, ff_dim, block_size, vocab_size,
    });

    var pool = q4.ThreadPool{};
    pool.init(16);
    defer pool.deinit();

    var sw = try xfmt.StreamingXdnaWriter.initWinFile(
        a,
        out_path,
        (if (mse_search) xfmt.FLAG_MSE_CALIBRATED else 0) | xfmt.FLAG_Q8_DENSE,
        256 * 1024,
    );
    defer sw.deinit();

    try sw.addKvStr("arch", "qwen4_dflash2");
    try sw.addKvStr("quant_recipe", "dflash2_q8_npu_v1");
    try sw.addKvStr("target_feature", "hc_mixed");
    try sw.addKvU32("n_layers", @intCast(n_layers));
    try sw.addKvU32("hidden", @intCast(hidden));
    try sw.addKvU32("ffn_dim", @intCast(ff_dim));
    try sw.addKvU32("n_heads", @intCast(n_heads));
    try sw.addKvU32("n_kv", @intCast(n_kv));
    try sw.addKvU32("head_dim", @intCast(head_dim));
    try sw.addKvU32("vocab_size", @intCast(vocab_size));
    try sw.addKvU32("block_size", block_size);
    try sw.addKvU32("window_size", win_sz);
    try sw.addKvU32("is_causal", is_causal);
    try sw.addKvU32("mask_id", mask_id);
    try sw.addKvU32("conv_kernel", conv_kernel);
    try sw.addKvU32("conv_group", conv_group);
    try sw.addKvU32("selector_rank", @intCast(sel_rank));
    try sw.addKvU32("selector_top_k", sel_topk);
    try sw.addKvF32("rope_theta", rope_theta);
    try sw.addKvF32("rms_eps", rms_eps);
    try sw.writeTensor("dflash.target_layers", .raw_bytes, &.{5 * 4}, std.mem.sliceAsBytes(&target_layers), 0.0, 1.0);

    // Top-level feature projector, norms, and candidate selector
    {
        const fc_bf = try getBf16(sroot, payload, "fc.weight");
        const fc_q8 = try bf16ToPlanarQ8(a, &pool, fc_bf, hidden, 5 * hidden);
        defer a.free(fc_q8);
        try sw.writeTensor("fc.q8p", .planar_q8_bf16, &.{ @intCast(hidden), @intCast(5 * hidden) }, fc_q8, 0.0, 1.0);

        const en_b = try bf16ToF32Alloc(a, try getBf16(sroot, payload, "hidden_norm.weight"));
        defer a.free(en_b);
        try sw.writeTensor("enc_norm.f32", .f32, &.{@intCast(hidden)}, en_b, 0.0, 1.0);

        const on_b = try bf16ToF32Alloc(a, try getBf16(sroot, payload, "norm.weight"));
        defer a.free(on_b);
        try sw.writeTensor("out_norm.f32", .f32, &.{@intCast(hidden)}, on_b, 0.0, 1.0);

        const sh_bf = try getBf16(sroot, payload, "candidate_selector.hidden_projection.weight");
        const sh_q8 = try bf16ToPlanarQ8(a, &pool, sh_bf, sel_rank, hidden);
        defer a.free(sh_q8);
        try sw.writeTensor("sel_hidden.q8p", .planar_q8_bf16, &.{ @intCast(sel_rank), @intCast(hidden) }, sh_q8, 0.0, 1.0);

        const sp_bf = try getBf16(sroot, payload, "candidate_selector.predecessor_codebook");
        const sp_q8 = try bf16ToPlanarQ8(a, &pool, sp_bf, vocab_size, sel_rank);
        defer a.free(sp_q8);
        try sw.writeTensor("sel_pred.q8p", .planar_q8_bf16, &.{ @intCast(vocab_size), @intCast(sel_rank) }, sp_q8, 0.0, 1.0);

        const ss_bf = try getBf16(sroot, payload, "candidate_selector.successor_codebook");
        const ss_q8 = try bf16ToPlanarQ8(a, &pool, ss_bf, vocab_size, sel_rank);
        defer a.free(ss_q8);
        try sw.writeTensor("sel_succ.q8p", .planar_q8_bf16, &.{ @intCast(vocab_size), @intCast(sel_rank) }, ss_q8, 0.0, 1.0);
    }

    const q_dim = n_heads * head_dim; // 2048
    const kv_dim = n_kv * head_dim; // 256
    const qkv_rows = q_dim + 2 * kv_dim; // 2560
    const conv_coef: usize = 4 * (hidden / @as(usize, conv_group)); // 512

    const gu_hi = try a.alloc(u8, iron.matrixBytes(2 * ff_dim, hidden));
    defer a.free(gu_hi);
    const gu_lo = try a.alloc(u8, iron.matrixBytes(2 * ff_dim, hidden));
    defer a.free(gu_lo);
    const dn0_hi = try a.alloc(u8, iron.matrixBytes(hidden, 4096));
    defer a.free(dn0_hi);
    const dn0_lo = try a.alloc(u8, iron.matrixBytes(hidden, 4096));
    defer a.free(dn0_lo);

    var met_all = xfmt.QuantMetrics{};
    var nb: [128]u8 = undefined;
    var xb: [128]u8 = undefined;

    for (0..n_layers) |l| {
        const in_n = try bf16ToF32Alloc(a, try getBf16(sroot, payload, try std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{l})));
        defer a.free(in_n);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.in_norm.f32", .{l}), .f32, &.{@intCast(hidden)}, in_n, 0.0, 1.0);

        const pn_n = try bf16ToF32Alloc(a, try getBf16(sroot, payload, try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{l})));
        defer a.free(pn_n);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.post_norm.f32", .{l}), .f32, &.{@intCast(hidden)}, pn_n, 0.0, 1.0);

        const qn = try bf16ToF32Alloc(a, try getBf16(sroot, payload, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{l})));
        defer a.free(qn);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.q_norm.f32", .{l}), .f32, &.{@intCast(head_dim)}, qn, 0.0, 1.0);

        const kn = try bf16ToF32Alloc(a, try getBf16(sroot, payload, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{l})));
        defer a.free(kn);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.k_norm.f32", .{l}), .f32, &.{@intCast(head_dim)}, kn, 0.0, 1.0);

        const acb = try bf16ToF32Alloc(a, try getBf16(sroot, payload, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{l})));
        defer a.free(acb);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.aconv_base.f32", .{l}), .f32, &.{ 2, 2, @intCast(hidden) }, acb, 0.0, 1.0);

        const fcb = try bf16ToF32Alloc(a, try getBf16(sroot, payload, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{l})));
        defer a.free(fcb);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.fconv_base.f32", .{l}), .f32, &.{ 2, 2, @intCast(hidden) }, fcb, 0.0, 1.0);

        const acp = try bf16ToPlanarQ8(a, &pool, try getBf16(sroot, payload, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection.weight", .{l})), conv_coef, hidden);
        defer a.free(acp);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.aconv_proj.q8p", .{l}), .planar_q8_bf16, &.{ @intCast(conv_coef), @intCast(hidden) }, acp, 0.0, 1.0);

        const fcp = try bf16ToPlanarQ8(a, &pool, try getBf16(sroot, payload, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection.weight", .{l})), conv_coef, hidden);
        defer a.free(fcp);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.fconv_proj.q8p", .{l}), .planar_q8_bf16, &.{ @intCast(conv_coef), @intCast(hidden) }, fcp, 0.0, 1.0);

        // Concatenated Q+K+V (`2560 x 2048` Planar Q8_BF16)
        {
            const q_bf = try getBf16(sroot, payload, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{l}));
            const k_bf = try getBf16(sroot, payload, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{l}));
            const v_bf = try getBf16(sroot, payload, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{l}));
            const cat_bf = try a.alloc(u16, qkv_rows * hidden);
            defer a.free(cat_bf);
            @memcpy(cat_bf[0 .. q_dim * hidden], q_bf);
            @memcpy(cat_bf[q_dim * hidden .. (q_dim + kv_dim) * hidden], k_bf);
            @memcpy(cat_bf[(q_dim + kv_dim) * hidden .. qkv_rows * hidden], v_bf);
            const qkv_q8 = try bf16ToPlanarQ8(a, &pool, cat_bf, qkv_rows, hidden);
            defer a.free(qkv_q8);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.qkv.q8p", .{l}), .planar_q8_bf16, &.{ @intCast(qkv_rows), @intCast(hidden) }, qkv_q8, 0.0, 1.0);
        }

        const wo_q8 = try bf16ToPlanarQ8(a, &pool, try getBf16(sroot, payload, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{l})), hidden, q_dim);
        defer a.free(wo_q8);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.wo.q8p", .{l}), .planar_q8_bf16, &.{ @intCast(hidden), @intCast(q_dim) }, wo_q8, 0.0, 1.0);

        // MLP Gate+Up (`12288 x 2048` Dual 8-Bit IRON `mi=8` -> exact `exe_b16_12k` shape on XDNA 2 NPU!)
        {
            const g_bf = try getBf16(sroot, payload, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{l}));
            const u_bf = try getBf16(sroot, payload, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{l}));
            const f32_gu = try a.alloc(f32, 2 * ff_dim * hidden);
            defer a.free(f32_gu);
            for (0 .. ff_dim * hidden) |i| f32_gu[i] = iron.bf16ToF32(g_bf[i]);
            for (0 .. ff_dim * hidden) |i| f32_gu[ff_dim * hidden + i] = iron.bf16ToF32(u_bf[i]);
            const tb = iron.tileBytes(8, hidden);
            var res_scr: [8 * 2048]f32 = undefined;
            var m_gu = xfmt.QuantMetrics{};
            for (0 .. (2 * ff_dim) / 8) |t| {
                const s0 = t * 8 * hidden;
                m_gu.merge(xfmt.quantizeTileF32DualInt8(f32_gu[s0 .. s0 + 8 * hidden], gu_hi[t * tb .. (t + 1) * tb], gu_lo[t * tb .. (t + 1) * tb], &res_scr, 8, hidden, mse_search));
            }
            met_all.merge(m_gu);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.mlp_gu.iron", .{l}), .iron_int4_mi8, &.{ @intCast(2 * ff_dim), @intCast(hidden) }, gu_hi, m_gu.rmse(), m_gu.cosine());
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.mlp_gu.lo.iron", .{l}), .iron_int4_mi8, &.{ @intCast(2 * ff_dim), @intCast(hidden) }, gu_lo, m_gu.rmse(), m_gu.cosine());
        }

        // MLP Down (`2048 x 6144` split into `2048 x 4096` Dual 8-Bit IRON `exe_b16_out` + `2048 x 2048` Planar Q8 Zen 5!)
        {
            const dn_bf = try getBf16(sroot, payload, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{l}));
            const f32_dn0 = try a.alloc(f32, hidden * 4096);
            defer a.free(f32_dn0);
            const bf_dn1 = try a.alloc(u16, hidden * 2048);
            defer a.free(bf_dn1);
            for (0..hidden) |r| {
                for (0..4096) |c| f32_dn0[r * 4096 + c] = iron.bf16ToF32(dn_bf[r * ff_dim + c]);
                @memcpy(bf_dn1[r * 2048 .. (r + 1) * 2048], dn_bf[r * ff_dim + 4096 .. r * ff_dim + 6144]);
            }
            const tb4 = iron.tileBytes(4, 4096);
            var res_scr4: [4 * 4096]f32 = undefined;
            var m_dn = xfmt.QuantMetrics{};
            for (0 .. hidden / 4) |t| {
                const s0 = t * 4 * 4096;
                m_dn.merge(xfmt.quantizeTileF32DualInt8(f32_dn0[s0 .. s0 + 4 * 4096], dn0_hi[t * tb4 .. (t + 1) * tb4], dn0_lo[t * tb4 .. (t + 1) * tb4], &res_scr4, 4, 4096, mse_search));
            }
            met_all.merge(m_dn);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.mlp_dn0.iron", .{l}), .iron_int4_mi4, &.{ @intCast(hidden), 4096 }, dn0_hi, m_dn.rmse(), m_dn.cosine());
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.mlp_dn0.lo.iron", .{l}), .iron_int4_mi4, &.{ @intCast(hidden), 4096 }, dn0_lo, m_dn.rmse(), m_dn.cosine());

            const dn1_q8 = try bf16ToPlanarQ8(a, &pool, bf_dn1, hidden, 2048);
            defer a.free(dn1_q8);
            try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.mlp_dn1.q8p", .{l}), .planar_q8_bf16, &.{ @intCast(hidden), 2048 }, dn1_q8, 0.0, 1.0);
        }
    }

    const total_bytes = try sw.finish();
    const dt_s = (nowUs(freq) - t0) / 1_000_000.0;
    printf(
        "[trihelix-forge] DONE DFlash2 in {d:.2} s | file={d:.2} MB ({d} tensors, 4096B-aligned) | dual8 cos={d:.6} rmse={d:.6}\n",
        .{ dt_s, @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0), sw.entries.items.len, met_all.cosine(), met_all.rmse() },
    );
}

/// Convert Apache-2.0 `qwen4-35b-a3b-drafter-v1.hgn` (`HGN1` v2) into a standalone
/// 4096B-aligned `.xdna` 8-bit MTP overlay (`Qwen4-MTP-v1.xdna`) with:
///   - Two-Term Residual 8-bit IRON (`Hi4 + Lo4`) for `mtp.eh`, `mtp.qkv`, and `mtp.out`
///   - Lossless `Planar Q8_BF16` for HC mixers (`dn256`/`up`) and `mtp.shexp_gu.q8p`
///   - `Q8_0` for `mtp.shexp_dn.q8`, exact `+1.0`-shifted `F32` RMSNorms, `F32` router,
///     and calibrated isotonic/Dinkelbach `mtp.spec_cost.*` vectors!
pub fn runQuantizeHgnDrafter(
    a: std.mem.Allocator,
    freq: i64,
    hgn_path: [*:0]const u8,
    out_path: [*:0]const u8,
    mse_search: bool,
) !void {
    const t0 = nowUs(freq);
    const fh = win.CreateFileA(hgn_path, win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
    if (@intFromPtr(fh) == win.INVALID_HANDLE_VALUE) return error.HgnFileNotFound;
    defer _ = win.CloseHandle(fh);
    var sz_i64: i64 = 0;
    if (win.GetFileSizeEx(fh, &sz_i64) == 0 or sz_i64 <= 264) return error.InvalidHgnFile;
    const fsz: usize = @intCast(sz_i64);
    const mh = win.CreateFileMappingA(fh, null, win.PAGE_READONLY, 0, 0, null) orelse return error.MmapFailed;
    defer _ = win.CloseHandle(mh);
    const vp = win.MapViewOfFile(mh, win.FILE_MAP_READ, 0, 0, 0) orelse return error.MmapFailed;
    defer _ = win.UnmapViewOfFile(vp);
    const raw: []const u8 = @as([*]const u8, @ptrCast(vp))[0..fsz];

    if (!std.mem.eql(u8, raw[0..4], "HGN1")) return error.InvalidHgnMagic;
    const ver = std.mem.readInt(u32, raw[4..8], .little);
    const n_tensors: usize = std.mem.readInt(u32, raw[8..12], .little);
    const tbl_off: usize = @intCast(std.mem.readInt(u64, raw[16..24], .little));
    if (ver != 2 or n_tensors < 23 or tbl_off + n_tensors * 160 > raw.len) return error.UnsupportedHgnVersion;

    const HgnEntry = struct {
        name: []const u8,
        fmt: u32,
        ndim: u32,
        dims: [4]usize,
        data: []const u8,
    };
    const entries = try a.alloc(HgnEntry, n_tensors);
    defer a.free(entries);
    for (0..n_tensors) |i| {
        const off = tbl_off + i * 160;
        const nm_raw = raw[off .. off + 96];
        const nm_end = std.mem.indexOfScalar(u8, nm_raw, 0) orelse 96;
        const fmt = std.mem.readInt(u32, raw[off + 96 ..][0..4], .little);
        const ndim = std.mem.readInt(u32, raw[off + 100 ..][0..4], .little);
        var dms: [4]usize = .{ 1, 1, 1, 1 };
        for (0..4) |d| dms[d] = @intCast(std.mem.readInt(u64, raw[off + 104 + d * 8 ..][0..8], .little));
        const doff: usize = @intCast(std.mem.readInt(u64, raw[off + 136 ..][0..8], .little));
        const dlen: usize = @intCast(std.mem.readInt(u64, raw[off + 144 ..][0..8], .little));
        if (doff + dlen > raw.len) return error.CorruptHgnFile;
        entries[i] = .{ .name = nm_raw[0..nm_end], .fmt = fmt, .ndim = ndim, .dims = dms, .data = raw[doff .. doff + dlen] };
    }

    const findE = struct {
        fn f(es: []const HgnEntry, name: []const u8) !HgnEntry {
            for (es) |e| {
                if (std.mem.eql(u8, e.name, name)) return e;
            }
            return error.TensorNotFound;
        }
    }.f;

    const deqBf16Bytes = struct {
        fn f(alloc: std.mem.Allocator, e: HgnEntry, n_elems: usize, add_one: bool) ![]u8 {
            if (e.fmt != 0 or e.data.len != n_elems * 2) return error.InvalidHgnShape;
            const out = try alloc.alloc(u8, n_elems * 4);
            const fp: [*]f32 = @ptrCast(@alignCast(out.ptr));
            const src: [*]align(1) const u16 = @ptrCast(e.data.ptr);
            const bias: f32 = if (add_one) 1.0 else 0.0;
            for (0..n_elems) |i| fp[i] = iron.bf16ToF32(src[i]) + bias;
            return out;
        }
    }.f;

    const deqFmt7F32 = struct {
        fn f(e: HgnEntry, n_rows: usize, K: usize, dst: []f32) !void {
            const rb = K + (K / 64) * 4;
            if (e.fmt != 7 or K % 64 != 0 or e.data.len != n_rows * rb or dst.len < n_rows * K) return error.InvalidHgnShape;
            const ng = K / 64;
            for (0..n_rows) |r| {
                const row = e.data[r * rb .. (r + 1) * rb];
                const q = row[0..K];
                const sm: [*]align(1) const f16 = @ptrCast(row.ptr + K);
                const dr = dst[r * K .. (r + 1) * K];
                for (0..ng) |g| {
                    const sc: f32 = @floatCast(sm[2 * g]);
                    const mn: f32 = @floatCast(sm[2 * g + 1]);
                    for (0..64) |j| {
                        dr[g * 64 + j] = @as(f32, @floatFromInt(q[g * 64 + j])) * sc + mn;
                    }
                }
            }
        }
    }.f;

    const f32ToPlanarQ8 = struct {
        fn f(alloc: std.mem.Allocator, pool_p: *q4.ThreadPool, src: []const f32, n_rows: usize, K: usize) ![]u8 {
            const nb = K / 32;
            const out = try alloc.alloc(u8, n_rows * K + n_rows * nb * 2);
            const Ctx = struct {
                s: []const f32,
                d: []u8,
                nr: usize,
                K: usize,
                fn run(r0: usize, r1: usize, ctx_raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(ctx_raw));
                    const nb_l = c.K / 32;
                    const sc_base: [*]align(1) u16 = @ptrCast(c.d.ptr + c.nr * c.K);
                    for (r0..r1) |r| {
                        const sr = c.s[r * c.K .. (r + 1) * c.K];
                        const wp = c.d.ptr + r * c.K;
                        const sp = sc_base + r * nb_l;
                        for (0..nb_l) |b| {
                            var amax: f32 = 0.0;
                            for (0..32) |i| {
                                const av = @abs(sr[b * 32 + i]);
                                if (av > amax) amax = av;
                            }
                            const sc_bf = iron.f32ToBf16(amax / 127.0);
                            sp[b] = sc_bf;
                            const sc_eff = iron.bf16ToF32(sc_bf);
                            const inv: f32 = if (sc_eff > 1e-30) 1.0 / sc_eff else 0.0;
                            for (0..32) |i| {
                                const qi: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(sr[b * 32 + i] * inv))), -127, 127);
                                const u_val: u8 = @bitCast(@as(i8, @intCast(qi)));
                                wp[b * 32 + i] = u_val ^ 0x80;
                            }
                        }
                    }
                }
            };
            const ctx = Ctx{ .s = src, .d = out, .nr = n_rows, .K = K };
            pool_p.parallelForStep(n_rows, 16, Ctx.run, @ptrCast(&ctx));
            return out;
        }
    }.f;

    const f32ToQ8_0 = struct {
        fn f(alloc: std.mem.Allocator, src: []const f32, n_rows: usize, K: usize) ![]u8 {
            const nb = K / 32;
            const out = try alloc.alloc(u8, n_rows * nb * 34);
            for (0..n_rows) |r| {
                const sr = src[r * K .. (r + 1) * K];
                for (0..nb) |b| {
                    var amax: f32 = 0.0;
                    for (0..32) |i| {
                        const av = @abs(sr[b * 32 + i]);
                        if (av > amax) amax = av;
                    }
                    const d_f16: f16 = @floatCast(amax / 127.0);
                    const d_eff: f32 = @floatCast(d_f16);
                    const inv: f32 = if (d_eff > 1e-30) 1.0 / d_eff else 0.0;
                    const boff = (r * nb + b) * 34;
                    const d_u16: u16 = @bitCast(d_f16);
                    std.mem.writeInt(u16, out[boff..][0..2], d_u16, .little);
                    for (0..32) |i| {
                        const qi: i8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sr[b * 32 + i] * inv))), -127, 127));
                        out[boff + 2 + i] = @bitCast(qi);
                    }
                }
            }
            return out;
        }
    }.f;

    const quantDual8F32 = struct {
        fn f(pool_p: *q4.ThreadPool, src: []const f32, n_rows: usize, K: usize, mi: usize, dst_hi: []u8, dst_lo: []u8, mse: bool) !xfmt.QuantMetrics {
            const n_tiles = n_rows / mi;
            const tb = iron.tileBytes(mi, K);
            const mets = try std.heap.c_allocator.alloc(xfmt.QuantMetrics, n_tiles);
            defer std.heap.c_allocator.free(mets);
            const Ctx = struct {
                s: []const f32,
                hi: []u8,
                lo: []u8,
                m: []xfmt.QuantMetrics,
                mi: usize,
                K: usize,
                tb: usize,
                mse: bool,
                fn run(t0_i: usize, t1_i: usize, ctx_raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(ctx_raw));
                    var res_scr: [32768]f32 = undefined;
                    for (t0_i..t1_i) |ti_i| {
                        const s0 = ti_i * c.mi * c.K;
                        c.m[ti_i] = xfmt.quantizeTileF32DualInt8(
                            c.s[s0 .. s0 + c.mi * c.K],
                            c.hi[ti_i * c.tb .. (ti_i + 1) * c.tb],
                            c.lo[ti_i * c.tb .. (ti_i + 1) * c.tb],
                            res_scr[0 .. c.mi * c.K],
                            c.mi,
                            c.K,
                            c.mse,
                        );
                    }
                }
            };
            const ctx = Ctx{ .s = src, .hi = dst_hi, .lo = dst_lo, .m = mets, .mi = mi, .K = K, .tb = tb, .mse = mse };
            pool_p.parallelForStep(n_tiles, 1, Ctx.run, @ptrCast(&ctx));
            var tot = xfmt.QuantMetrics{};
            for (mets) |m| tot.merge(m);
            return tot;
        }
    }.f;

    const HIDDEN: usize = 2048;
    const HC_DIM: usize = 8192;
    const HC_LR: usize = 256;
    const N_EXP: usize = 256;
    const EXP_FF: usize = 512;

    const mid_raw = raw[40..104];
    const mid_end = std.mem.indexOfScalar(u8, mid_raw, 0) orelse 64;
    const model_id = mid_raw[0..mid_end];

    printf("[trihelix-forge] Converting HGN1 v2 MTP Drafter ('{s}', {d} tensors) -> 8-bit Dual-IRON + PlanarQ8 .xdna overlay...\n", .{
        model_id, n_tensors,
    });

    var pool = q4.ThreadPool{};
    pool.init(16);
    defer pool.deinit();

    var sw = try xfmt.StreamingXdnaWriter.initWinFile(
        a,
        out_path,
        (if (mse_search) xfmt.FLAG_MSE_CALIBRATED else 0) | xfmt.FLAG_Q8_DENSE,
        256 * 1024,
    );
    defer sw.deinit();

    try sw.addKvStr("arch", "qwen4_mtp_overlay");
    try sw.addKvStr("quant_recipe", "mtp_dual8_q8p_v1");
    try sw.addKvStr("source_model_id", model_id);
    try sw.addKvU32("n_layers", 1);
    try sw.addKvU32("hidden", HIDDEN);
    try sw.addKvU32("ffn_dim", EXP_FF);
    try sw.addKvU32("vocab_size", 248320);

    // 1. Exact +1.0-shifted HF RMSNorm weights + BF16->F32 router
    const norm_specs = [_]struct { h: []const u8, x: []const u8, n: usize, add1: bool }{
        .{ .h = "mtp.pre_fc_norm_embedding.weight", .x = "mtp.enorm", .n = HIDDEN, .add1 = true },
        .{ .h = "mtp.pre_fc_norm_hidden.weight", .x = "mtp.hnorm", .n = HC_DIM, .add1 = true },
        .{ .h = "mtp.layers.0.attn_hyper_connection.hc_norm.weight", .x = "mtp.hc_attn_norm", .n = HC_DIM, .add1 = true },
        .{ .h = "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", .x = "mtp.hc_ffn_norm", .n = HC_DIM, .add1 = true },
        .{ .h = "mtp.hyper_connection_mixer.hc_norm.weight", .x = "mtp.hc_head_norm", .n = HC_DIM, .add1 = true },
        .{ .h = "mtp.layers.0.self_attn.q_norm.weight", .x = "mtp.q_norm", .n = 256, .add1 = true },
        .{ .h = "mtp.layers.0.self_attn.k_norm.weight", .x = "mtp.k_norm", .n = 256, .add1 = true },
    };
    for (norm_specs) |ns| {
        const b = try deqBf16Bytes(a, try findE(entries, ns.h), ns.n, ns.add1);
        defer a.free(b);
        try sw.writeTensor(ns.x, .f32, &.{@intCast(ns.n)}, b, 0.0, 1.0);
    }
    {
        const rw = try deqBf16Bytes(a, try findE(entries, "mtp.layers.0.mlp.gate.weight"), N_EXP * HIDDEN, false);
        defer a.free(rw);
        try sw.writeTensor("mtp.router_w", .f32, &.{ N_EXP, HIDDEN }, rw, 0.0, 1.0);
    }

    var met_all = xfmt.QuantMetrics{};

    // 2. [fc_embedding(2048x2048) | fc_hidden(2048x2048)] -> 2048x4096 Dual 8-Bit IRON (mi=4)
    {
        const f_emb = try a.alloc(f32, HIDDEN * HIDDEN);
        defer a.free(f_emb);
        const f_hid = try a.alloc(f32, HIDDEN * HIDDEN);
        defer a.free(f_hid);
        try deqFmt7F32(try findE(entries, "mtp.fc_embedding.weight"), HIDDEN, HIDDEN, f_emb);
        try deqFmt7F32(try findE(entries, "mtp.fc_hidden.weight"), HIDDEN, HIDDEN, f_hid);
        const f_eh = try a.alloc(f32, HIDDEN * 4096);
        defer a.free(f_eh);
        for (0..HIDDEN) |r| {
            @memcpy(f_eh[r * 4096 .. r * 4096 + HIDDEN], f_emb[r * HIDDEN .. (r + 1) * HIDDEN]);
            @memcpy(f_eh[r * 4096 + HIDDEN .. (r + 1) * 4096], f_hid[r * HIDDEN .. (r + 1) * HIDDEN]);
        }
        const eh_hi = try a.alloc(u8, iron.matrixBytes(HIDDEN, 4096));
        defer a.free(eh_hi);
        const eh_lo = try a.alloc(u8, iron.matrixBytes(HIDDEN, 4096));
        defer a.free(eh_lo);
        const m = try quantDual8F32(&pool, f_eh, HIDDEN, 4096, 4, eh_hi, eh_lo, mse_search);
        met_all.merge(m);
        try sw.writeTensor("mtp.eh.iron", .iron_int4_mi4, &.{ HIDDEN, 4096 }, eh_hi, m.rmse(), m.cosine());
        try sw.writeTensor("mtp.eh_lo.iron", .iron_int4_mi4, &.{ HIDDEN, 4096 }, eh_lo, m.rmse(), m.cosine());
    }

    // 3. HC Mixers (Planar Q8_BF16; dn256 preserves base block_inject[256..260] during overlay!)
    const hc_specs = [_]struct { h: []const u8, x: []const u8, r: usize, c: usize }{
        .{ .h = "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", .x = "mtp.hc_attn_dn256.q8p", .r = HC_LR, .c = HC_DIM },
        .{ .h = "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", .x = "mtp.hc_attn_up.q8p", .r = HC_DIM, .c = HC_LR },
        .{ .h = "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", .x = "mtp.hc_ffn_dn256.q8p", .r = HC_LR, .c = HC_DIM },
        .{ .h = "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", .x = "mtp.hc_ffn_up.q8p", .r = HC_DIM, .c = HC_LR },
        .{ .h = "mtp.hyper_connection_mixer.input_mix_weight_down.weight", .x = "mtp.hc_head_dn.q8p", .r = HC_LR, .c = HC_DIM },
        .{ .h = "mtp.hyper_connection_mixer.input_mix_weight_up.weight", .x = "mtp.hc_head_up.q8p", .r = HC_DIM, .c = HC_LR },
    };
    for (hc_specs) |hs| {
        const f_hc = try a.alloc(f32, hs.r * hs.c);
        defer a.free(f_hc);
        try deqFmt7F32(try findE(entries, hs.h), hs.r, hs.c, f_hc);
        const q8p = try f32ToPlanarQ8(a, &pool, f_hc, hs.r, hs.c);
        defer a.free(q8p);
        try sw.writeTensor(hs.x, .planar_q8_bf16, &.{ @intCast(hs.r), @intCast(hs.c) }, q8p, 0.0, 1.0);
    }

    // 4. [q_proj(8192); k_proj(512); v_proj(512)] -> 9216x2048 Dual 8-Bit IRON (mi=8)
    {
        const f_qkv = try a.alloc(f32, 9216 * HIDDEN);
        defer a.free(f_qkv);
        try deqFmt7F32(try findE(entries, "mtp.layers.0.self_attn.q_proj.weight"), 8192, HIDDEN, f_qkv[0 .. 8192 * HIDDEN]);
        try deqFmt7F32(try findE(entries, "mtp.layers.0.self_attn.k_proj.weight"), 512, HIDDEN, f_qkv[8192 * HIDDEN .. 8704 * HIDDEN]);
        try deqFmt7F32(try findE(entries, "mtp.layers.0.self_attn.v_proj.weight"), 512, HIDDEN, f_qkv[8704 * HIDDEN .. 9216 * HIDDEN]);
        const qkv_hi = try a.alloc(u8, iron.matrixBytes(9216, HIDDEN));
        defer a.free(qkv_hi);
        const qkv_lo = try a.alloc(u8, iron.matrixBytes(9216, HIDDEN));
        defer a.free(qkv_lo);
        const m = try quantDual8F32(&pool, f_qkv, 9216, HIDDEN, 8, qkv_hi, qkv_lo, mse_search);
        met_all.merge(m);
        try sw.writeTensor("mtp.qkv.iron", .iron_int4_mi8, &.{ 9216, HIDDEN }, qkv_hi, m.rmse(), m.cosine());
        try sw.writeTensor("mtp.qkv_lo.iron", .iron_int4_mi8, &.{ 9216, HIDDEN }, qkv_lo, m.rmse(), m.cosine());
    }

    // 5. o_proj -> 2048x4096 Dual 8-Bit IRON (mi=4)
    {
        const f_out = try a.alloc(f32, HIDDEN * 4096);
        defer a.free(f_out);
        try deqFmt7F32(try findE(entries, "mtp.layers.0.self_attn.o_proj.weight"), HIDDEN, 4096, f_out);
        const o_hi = try a.alloc(u8, iron.matrixBytes(HIDDEN, 4096));
        defer a.free(o_hi);
        const o_lo = try a.alloc(u8, iron.matrixBytes(HIDDEN, 4096));
        defer a.free(o_lo);
        const m = try quantDual8F32(&pool, f_out, HIDDEN, 4096, 4, o_hi, o_lo, mse_search);
        met_all.merge(m);
        try sw.writeTensor("mtp.out.iron", .iron_int4_mi4, &.{ HIDDEN, 4096 }, o_hi, m.rmse(), m.cosine());
        try sw.writeTensor("mtp.out_lo.iron", .iron_int4_mi4, &.{ HIDDEN, 4096 }, o_lo, m.rmse(), m.cosine());
    }

    // 6. Shared Expert: [gate_proj(512); up_proj(512)] -> Planar Q8_BF16 (1024x2048) + down_proj -> Q8_0 (2048x512)
    {
        const f_gu = try a.alloc(f32, 2 * EXP_FF * HIDDEN);
        defer a.free(f_gu);
        try deqFmt7F32(try findE(entries, "mtp.layers.0.mlp.shared_expert.gate_proj.weight"), EXP_FF, HIDDEN, f_gu[0 .. EXP_FF * HIDDEN]);
        try deqFmt7F32(try findE(entries, "mtp.layers.0.mlp.shared_expert.up_proj.weight"), EXP_FF, HIDDEN, f_gu[EXP_FF * HIDDEN .. 2 * EXP_FF * HIDDEN]);
        const gu_q8p = try f32ToPlanarQ8(a, &pool, f_gu, 2 * EXP_FF, HIDDEN);
        defer a.free(gu_q8p);
        try sw.writeTensor("mtp.shexp_gu.q8p", .planar_q8_bf16, &.{ 2 * EXP_FF, HIDDEN }, gu_q8p, 0.0, 1.0);

        const f_dn = try a.alloc(f32, HIDDEN * EXP_FF);
        defer a.free(f_dn);
        try deqFmt7F32(try findE(entries, "mtp.layers.0.mlp.shared_expert.down_proj.weight"), HIDDEN, EXP_FF, f_dn);
        const dn_q8 = try f32ToQ8_0(a, f_dn, HIDDEN, EXP_FF);
        defer a.free(dn_q8);
        try sw.writeTensor("mtp.shexp_dn.q8", .q8_0, &.{ HIDDEN, EXP_FF }, dn_q8, 0.0, 1.0);
    }

    // 7. Calibrated isotonic/Dinkelbach speculative cost tables (`mtp.spec_cost.*`)
    const cost_specs = [_]struct { h: []const u8, x: []const u8, n: u32 }{
        .{ .h = "mtp.spec_cost.cal_g", .x = "mtp.spec_cost.cal_g", .n = 50 },
        .{ .h = "mtp.spec_cost.abar_g", .x = "mtp.spec_cost.abar_g", .n = 8 },
        .{ .h = "mtp.spec_cost.cal_s", .x = "mtp.spec_cost.cal_s", .n = 50 },
        .{ .h = "mtp.spec_cost.abar_s", .x = "mtp.spec_cost.abar_s", .n = 8 },
        .{ .h = "mtp.spec_cost.t", .x = "mtp.spec_cost.t", .n = 2 },
    };
    for (cost_specs) |cs| {
        if (findE(entries, cs.h)) |ce| {
            if (ce.fmt == 1 and ce.data.len == cs.n * 4) {
                try sw.writeTensor(cs.x, .f32, &.{cs.n}, ce.data, 0.0, 1.0);
            }
        } else |_| {}
    }

    const total_bytes = try sw.finish();
    const dt_s = (nowUs(freq) - t0) / 1_000_000.0;
    printf(
        "[trihelix-forge] DONE MTP-Overlay in {d:.2} s | file={d:.2} MB ({d} tensors, 4096B-aligned) | dual8 cos={d:.6} rmse={d:.6}\n",
        .{ dt_s, @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0), sw.entries.items.len, met_all.cosine(), met_all.rmse() },
    );
}

/// Inspect and verify a `.xdna` v1 checkpoint via zero-copy `MapViewOfFile`.
pub fn runInspectXdna(a: std.mem.Allocator, path: [*:0]const u8) !void {
    var xf = try xfmt.XdnaFile.openMmap(a, path);
    defer xf.close();

    var n_iron: usize = 0;
    var n_q8p: usize = 0;
    var n_q8: usize = 0;
    var aligned_ok: usize = 0;
    var sum_cos: f64 = 0.0;
    var min_cos: f32 = 1.0;
    var sum_rmse: f64 = 0.0;
    for (xf.entries) |e| {
        if (e.data_offset % xfmt.DATA_ALIGN == 0) aligned_ok += 1;
        const dt = e.dtypeEnum() catch continue;
        if (dt == .iron_int4_mi4 or dt == .iron_int4_mi8 or dt == .iron_int4_mi32) {
            n_iron += 1;
            sum_cos += e.cos_f32;
            sum_rmse += e.rmse_f32;
            if (e.cos_f32 < min_cos) min_cos = e.cos_f32;
        } else if (dt == .planar_q8_bf16) {
            n_q8p += 1;
        } else if (dt == .q8_0) {
            n_q8 += 1;
        }
    }

    const all_aligned = (aligned_ok == xf.entries.len);
    if (all_aligned) {
        printf("[trihelix-forge inspect] PASS (FNV-1a checksum=0x{x} VERIFIED)\n", .{xf.hdr.checksum});
    } else {
        printf("[trihelix-forge inspect] FAIL (FNV-1a checksum=0x{x} VERIFIED, {d} unaligned tensor(s): {d}/{d} 4096B-aligned)\n", .{
            xf.hdr.checksum, xf.entries.len - aligned_ok, aligned_ok, xf.entries.len,
        });
    }
    const sz_mb = @as(f64, @floatFromInt(xf.raw.len)) / (1024.0 * 1024.0);
    if (sz_mb >= 1024.0) {
        printf("  format   : .xdna v{d} | flags=0x{x} (mse={}, tok={}, q8_dense={}, wht128={}) | size={d:.2} GB\n", .{
            xf.hdr.version, xf.hdr.flags,
            (xf.hdr.flags & xfmt.FLAG_MSE_CALIBRATED) != 0,
            (xf.hdr.flags & xfmt.FLAG_HAS_TOKENIZER) != 0,
            (xf.hdr.flags & xfmt.FLAG_Q8_DENSE) != 0,
            (xf.hdr.flags & xfmt.FLAG_WHT128_EXPERTS) != 0,
            sz_mb / 1024.0,
        });
    } else {
        printf("  format   : .xdna v{d} | flags=0x{x} (mse={}, tok={}, q8_dense={}, wht128={}) | size={d:.2} MB\n", .{
            xf.hdr.version, xf.hdr.flags,
            (xf.hdr.flags & xfmt.FLAG_MSE_CALIBRATED) != 0,
            (xf.hdr.flags & xfmt.FLAG_HAS_TOKENIZER) != 0,
            (xf.hdr.flags & xfmt.FLAG_Q8_DENSE) != 0,
            (xf.hdr.flags & xfmt.FLAG_WHT128_EXPERTS) != 0,
            sz_mb,
        });
    }
    printf("  model    : arch={s} | recipe={s} | {d}L H={d} FF={d} V={d}\n", .{
        xf.getStr("arch") orelse "?", xf.getStr("quant_recipe") orelse "?",
        xf.getU32("n_layers") orelse 0, xf.getU32("hidden") orelse 0,
        xf.getU32("ffn_dim") orelse 0, xf.getU32("vocab_size") orelse 0,
    });
    printf("  tensors  : {d} total ({d}/{d} 4096B-aligned) | {d} IRON INT4, {d} PlanarQ8, {d} Q8_0 | avg_cos={d:.6} min_cos={d:.6} avg_rmse={d:.6}\n", .{
        xf.entries.len, aligned_ok, xf.entries.len, n_iron, n_q8p, n_q8,
        if (n_iron > 0) sum_cos / @as(f64, @floatFromInt(n_iron)) else 1.0,
        min_cos,
        if (n_iron > 0) sum_rmse / @as(f64, @floatFromInt(n_iron)) else 0.0,
    });
    if (!all_aligned) return error.UnalignedXdnaTensor;
}

/// Convert `incoai/Inkling-2-Mini-DFlash2` (`config.json` + `model.safetensors` BF16) directly into a
/// standalone 4096B-aligned `.xdna` drafter (`arch="inkling2_dflash2"`, `Planar Q8_BF16`).
pub fn runQuantizeInklingDflash2(
    a: std.mem.Allocator,
    freq: i64,
    dflash_dir_z: [*:0]const u8,
    out_path: [*:0]const u8,
) !void {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
    const t0 = nowUs(freq);
    const dir = std.mem.span(dflash_dir_z);

    var st_pbuf: [512]u8 = @splat(0);
    const st_ps = try std.fmt.bufPrint(st_pbuf[0..510], "{s}\\model.safetensors", .{dir});
    st_pbuf[st_ps.len] = 0;
    const st_fh = win.CreateFileA(@ptrCast(&st_pbuf), win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
    if (@intFromPtr(st_fh) == win.INVALID_HANDLE_VALUE) return error.SafetensorsNotFound;
    defer _ = win.CloseHandle(st_fh);

    var hdr_len: u64 = 0;
    var rd: win.DWORD = 0;
    if (win.ReadFile(st_fh, @ptrCast(&hdr_len), 8, &rd, null) == 0 or rd != 8) return error.IoFailed;
    const hdr_bytes = try a.alloc(u8, @intCast(hdr_len));
    defer a.free(hdr_bytes);
    if (win.ReadFile(st_fh, hdr_bytes.ptr, @intCast(hdr_len), &rd, null) == 0 or rd != hdr_len) return error.IoFailed;

    const parsed_st = try std.json.parseFromSlice(std.json.Value, a, hdr_bytes, .{});
    defer parsed_st.deinit();
    const st_root = parsed_st.value.object;
    const data_base: u64 = 8 + hdr_len;

    const HIDDEN: usize = 2304;
    const FF_DIM: usize = 6912;
    const N_LAYERS: usize = 5;
    const N_HEADS: usize = 32;
    const N_KV: usize = 8;
    const HEAD_DIM: usize = 128;
    const Q_DIM: usize = N_HEADS * HEAD_DIM; // 4096
    const KV_DIM: usize = N_KV * HEAD_DIM; // 1024
    const CONV_PROJ_ROWS: usize = 576;
    const SEL_RANK: usize = 256;
    const VOCAB_PAD4: usize = 200060;

    var sw = try xfmt.StreamingXdnaWriter.initWinFile(
        a,
        out_path,
        xfmt.FLAG_Q8_DENSE,
        2 * 1024 * 1024,
    );
    defer sw.deinit();

    try sw.addKvStr("arch", "inkling2_dflash2");
    try sw.addKvU32("hidden", HIDDEN);
    try sw.addKvU32("ff_dim", FF_DIM);
    try sw.addKvU32("n_layers", N_LAYERS);
    try sw.addKvU32("n_heads", N_HEADS);
    try sw.addKvU32("n_kv", N_KV);
    try sw.addKvU32("head_dim", HEAD_DIM);
    try sw.addKvU32("vocab_size", 201024);
    try sw.addKvU32("vocab_unpadded", 200058);
    try sw.addKvU32("block_size", 8);
    try sw.addKvU32("mask_token_id", 200056);
    try sw.addKvU32("sliding_window", 2048);
    try sw.addKvU32("is_causal", 0);
    try sw.addKvF32("rope_theta", 10000.0);
    try sw.addKvF32("rms_eps", 1e-6);
    try sw.addKvU32("conv_kernel_size", 2);
    try sw.addKvU32("conv_group_size", 16);
    try sw.addKvU32("sel_rank", SEL_RANK);
    try sw.addKvU32("sel_topk", 16);
    try sw.addKvF32("final_logit_softcapping", 30.0);
    try sw.addKvU32("target_layer_0", 5);
    try sw.addKvU32("target_layer_1", 23);
    try sw.addKvU32("target_layer_2", 41);
    try sw.addKvU32("target_layer_3", 48);

    const readBf16ToF32 = struct {
        fn f(alloc: std.mem.Allocator, fh: win.HANDLE, base: u64, root: std.json.ObjectMap, name: []const u8, n_elems: usize) ![]f32 {
            const obj = (root.get(name) orelse return error.MissingSafetensorsKey).object;
            const offs = obj.get("data_offsets").?.array.items;
            const b0: u64 = @intCast(offs[0].integer);
            const b1: u64 = @intCast(offs[1].integer);
            const nbytes: usize = @intCast(b1 - b0);
            if (nbytes < n_elems * 2) return error.ShapeMismatch;
            const raw = try alloc.alloc(u8, n_elems * 2);
            defer alloc.free(raw);
            var li: i64 = @intCast(base + b0);
            _ = win.SetFilePointerEx(fh, li, &li, win.FILE_BEGIN);
            var off: usize = 0;
            while (off < n_elems * 2) {
                const chunk: win.DWORD = @intCast(@min(n_elems * 2 - off, 64 * 1024 * 1024));
                var got: win.DWORD = 0;
                if (win.ReadFile(fh, raw.ptr + off, chunk, &got, null) == 0 or got == 0) return error.IoFailed;
                off += got;
            }
            const out = try alloc.alloc(f32, n_elems);
            const u16p: [*]const u16 = @ptrCast(@alignCast(raw.ptr));
            for (0..n_elems) |i| out[i] = iron.bf16ToF32(u16p[i]);
            return out;
        }
    }.f;

    const writeQ8p = struct {
        fn f(alloc: std.mem.Allocator, w: *xfmt.StreamingXdnaWriter, name: []const u8, f32_w: []const f32, M: usize, K: usize) !void {
            const rb = (K / 32) * 34;
            const q8 = try alloc.alloc(u8, M * rb);
            defer alloc.free(q8);
            const q8p = try alloc.alloc(u8, M * rb);
            defer alloc.free(q8p);
            quantizeF32ToQ8(f32_w, q8, M, K);
            q4.packQ8ToPlanar(q8, q8p, M, K);
            try w.writeTensor(name, .planar_q8_bf16, &.{ @intCast(M), @intCast(K) }, q8p, 0.0, 1.0);
        }
    }.f;

    printf("[trihelix-forge] Quantizing Inkling-2-Mini-DFlash2 (5L, H=2304, FF=6912, B=8) -> .xdna...\n", .{});

    {
        const fc_w = try readBf16ToF32(a, st_fh, data_base, st_root, "fc.weight", HIDDEN * 4 * HIDDEN);
        defer a.free(fc_w);
        try writeQ8p(a, &sw, "fc.q8p", fc_w, HIDDEN, 4 * HIDDEN);
    }
    {
        const en = try readBf16ToF32(a, st_fh, data_base, st_root, "hidden_norm.weight", HIDDEN);
        defer a.free(en);
        try sw.writeTensor("enc_norm", .f32, &.{HIDDEN}, std.mem.sliceAsBytes(en), 0.0, 1.0);
    }
    {
        const on = try readBf16ToF32(a, st_fh, data_base, st_root, "norm.weight", HIDDEN);
        defer a.free(on);
        try sw.writeTensor("out_norm", .f32, &.{HIDDEN}, std.mem.sliceAsBytes(on), 0.0, 1.0);
    }
    {
        const sh = try readBf16ToF32(a, st_fh, data_base, st_root, "candidate_selector.hidden_projection.weight", SEL_RANK * HIDDEN);
        defer a.free(sh);
        try writeQ8p(a, &sw, "sel_hidden.q8p", sh, SEL_RANK, HIDDEN);
    }
    {
        const pcb = try readBf16ToF32(a, st_fh, data_base, st_root, "candidate_selector.predecessor_codebook", VOCAB_PAD4 * SEL_RANK);
        defer a.free(pcb);
        try writeQ8p(a, &sw, "pred_cb.q8p", pcb, VOCAB_PAD4, SEL_RANK);
    }
    {
        const scb = try readBf16ToF32(a, st_fh, data_base, st_root, "candidate_selector.successor_codebook", VOCAB_PAD4 * SEL_RANK);
        defer a.free(scb);
        try writeQ8p(a, &sw, "succ_cb.q8p", scb, VOCAB_PAD4, SEL_RANK);
    }

    var nb: [96]u8 = undefined;
    var xb: [96]u8 = undefined;
    for (0..N_LAYERS) |l| {
        const in_n = try readBf16ToF32(a, st_fh, data_base, st_root, try std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{l}), HIDDEN);
        defer a.free(in_n);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.in_norm", .{l}), .f32, &.{HIDDEN}, std.mem.sliceAsBytes(in_n), 0.0, 1.0);

        const po_n = try readBf16ToF32(a, st_fh, data_base, st_root, try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{l}), HIDDEN);
        defer a.free(po_n);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.post_norm", .{l}), .f32, &.{HIDDEN}, std.mem.sliceAsBytes(po_n), 0.0, 1.0);

        const qn = try readBf16ToF32(a, st_fh, data_base, st_root, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{l}), HEAD_DIM);
        defer a.free(qn);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.q_norm", .{l}), .f32, &.{HEAD_DIM}, std.mem.sliceAsBytes(qn), 0.0, 1.0);

        const kn = try readBf16ToF32(a, st_fh, data_base, st_root, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{l}), HEAD_DIM);
        defer a.free(kn);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.k_norm", .{l}), .f32, &.{HEAD_DIM}, std.mem.sliceAsBytes(kn), 0.0, 1.0);

        const acb = try readBf16ToF32(a, st_fh, data_base, st_root, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{l}), 4 * HIDDEN);
        defer a.free(acb);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.aconv_base", .{l}), .f32, &.{4 * HIDDEN}, std.mem.sliceAsBytes(acb), 0.0, 1.0);

        const acp = try readBf16ToF32(a, st_fh, data_base, st_root, try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection.weight", .{l}), CONV_PROJ_ROWS * HIDDEN);
        defer a.free(acp);
        try writeQ8p(a, &sw, try std.fmt.bufPrint(&xb, "blk.{d}.aconv_proj.q8p", .{l}), acp, CONV_PROJ_ROWS, HIDDEN);

        const qkv_w = try a.alloc(f32, (Q_DIM + 2 * KV_DIM) * HIDDEN);
        defer a.free(qkv_w);
        {
            const qw = try readBf16ToF32(a, st_fh, data_base, st_root, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{l}), Q_DIM * HIDDEN);
            defer a.free(qw);
            const kw = try readBf16ToF32(a, st_fh, data_base, st_root, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{l}), KV_DIM * HIDDEN);
            defer a.free(kw);
            const vw = try readBf16ToF32(a, st_fh, data_base, st_root, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{l}), KV_DIM * HIDDEN);
            defer a.free(vw);
            @memcpy(qkv_w[0 .. Q_DIM * HIDDEN], qw);
            @memcpy(qkv_w[Q_DIM * HIDDEN .. (Q_DIM + KV_DIM) * HIDDEN], kw);
            @memcpy(qkv_w[(Q_DIM + KV_DIM) * HIDDEN ..], vw);
        }
        try writeQ8p(a, &sw, try std.fmt.bufPrint(&xb, "blk.{d}.qkv.q8p", .{l}), qkv_w, Q_DIM + 2 * KV_DIM, HIDDEN);

        const wo = try readBf16ToF32(a, st_fh, data_base, st_root, try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{l}), HIDDEN * Q_DIM);
        defer a.free(wo);
        try writeQ8p(a, &sw, try std.fmt.bufPrint(&xb, "blk.{d}.wo.q8p", .{l}), wo, HIDDEN, Q_DIM);

        const fcb = try readBf16ToF32(a, st_fh, data_base, st_root, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{l}), 4 * HIDDEN);
        defer a.free(fcb);
        try sw.writeTensor(try std.fmt.bufPrint(&xb, "blk.{d}.fconv_base", .{l}), .f32, &.{4 * HIDDEN}, std.mem.sliceAsBytes(fcb), 0.0, 1.0);

        const fcp = try readBf16ToF32(a, st_fh, data_base, st_root, try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}), CONV_PROJ_ROWS * HIDDEN);
        defer a.free(fcp);
        try writeQ8p(a, &sw, try std.fmt.bufPrint(&xb, "blk.{d}.fconv_proj.q8p", .{l}), fcp, CONV_PROJ_ROWS, HIDDEN);

        const gu_w = try a.alloc(f32, 2 * FF_DIM * HIDDEN);
        defer a.free(gu_w);
        {
            const gw = try readBf16ToF32(a, st_fh, data_base, st_root, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{l}), FF_DIM * HIDDEN);
            defer a.free(gw);
            const uw = try readBf16ToF32(a, st_fh, data_base, st_root, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{l}), FF_DIM * HIDDEN);
            defer a.free(uw);
            @memcpy(gu_w[0 .. FF_DIM * HIDDEN], gw);
            @memcpy(gu_w[FF_DIM * HIDDEN ..], uw);
        }
        try writeQ8p(a, &sw, try std.fmt.bufPrint(&xb, "blk.{d}.mlp_gu.q8p", .{l}), gu_w, 2 * FF_DIM, HIDDEN);

        const dn = try readBf16ToF32(a, st_fh, data_base, st_root, try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{l}), HIDDEN * FF_DIM);
        defer a.free(dn);
        try writeQ8p(a, &sw, try std.fmt.bufPrint(&xb, "blk.{d}.mlp_dn.q8p", .{l}), dn, HIDDEN, FF_DIM);
    }

    const total_bytes = try sw.finish();
    printf("[trihelix-forge] DONE Inkling-2-Mini-DFlash2 in {d:.2} s | file={d:.2} MB ({d} tensors, 4096B-aligned)\n", .{
        (nowUs(freq) - t0) / 1_000_000.0,
        @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0),
        sw.entries.items.len,
    });
}

test "runQuantizeKev4b rejects malformed GGUF and missing tensors without panicking" {
    if (comptime !hrx.is_supported) return;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var bad_path_buf: [256]u8 = @splat(0);
    const bad_s = try std.fmt.bufPrint(bad_path_buf[0 .. bad_path_buf.len - 1], ".zig-cache{c}tmp{c}{s}{c}bad.gguf", .{ hrx.path_sep, hrx.path_sep, &tmp.sub_path, hrx.path_sep });
    bad_path_buf[bad_s.len] = 0;
    const bad_path: [*:0]const u8 = @ptrCast(&bad_path_buf);

    var missing_path_buf: [256]u8 = @splat(0);
    const missing_s = try std.fmt.bufPrint(missing_path_buf[0 .. missing_path_buf.len - 1], ".zig-cache{c}tmp{c}{s}{c}missing.gguf", .{ hrx.path_sep, hrx.path_sep, &tmp.sub_path, hrx.path_sep });
    missing_path_buf[missing_s.len] = 0;
    const missing_path: [*:0]const u8 = @ptrCast(&missing_path_buf);

    var out_path_buf: [256]u8 = @splat(0);
    const out_s = try std.fmt.bufPrint(out_path_buf[0 .. out_path_buf.len - 1], ".zig-cache{c}tmp{c}{s}{c}out.xdna", .{ hrx.path_sep, hrx.path_sep, &tmp.sub_path, hrx.path_sep });
    out_path_buf[out_s.len] = 0;
    const out_path: [*:0]const u8 = @ptrCast(&out_path_buf);

    // 1. Malformed GGUF magic
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "bad.gguf", .data = "BAD!1234567890" });
    try std.testing.expectError(error.InvalidGgufMagic, runQuantizeKev4b(a, 1, bad_path, out_path, false));

    // 2. Valid GGUF header + tokenizer + norms, but missing blk.0.attn_qkv.weight
    var gg: std.ArrayList(u8) = .empty;
    defer gg.deinit(a);
    const Helpers = struct {
        fn pushU32(al: std.mem.Allocator, buf: *std.ArrayList(u8), v: u32) !void {
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, v, .little);
            try buf.appendSlice(al, &b);
        }
        fn pushU64(al: std.mem.Allocator, buf: *std.ArrayList(u8), v: u64) !void {
            var b: [8]u8 = undefined;
            std.mem.writeInt(u64, &b, v, .little);
            try buf.appendSlice(al, &b);
        }
        fn pushStr(al: std.mem.Allocator, buf: *std.ArrayList(u8), s: []const u8) !void {
            try pushU64(al, buf, s.len);
            try buf.appendSlice(al, s);
        }
        fn pushTensor(al: std.mem.Allocator, buf: *std.ArrayList(u8), name: []const u8, d0: u64, d1: u64, rel_off: u64) !void {
            try pushStr(al, buf, name);
            try pushU32(al, buf, if (d1 > 1) 2 else 1);
            try pushU64(al, buf, d0);
            if (d1 > 1) try pushU64(al, buf, d1);
            try pushU32(al, buf, 0); // F32
            try pushU64(al, buf, rel_off);
        }
    };

    try gg.appendSlice(a, "GGUF");
    try Helpers.pushU32(a, &gg, 3); // version
    try Helpers.pushU64(a, &gg, 3); // n_tensors: token_embd + blk.0.attn_norm + blk.0.post_attention_norm
    try Helpers.pushU64(a, &gg, 1); // n_kv: tokenizer.ggml.tokens

    try Helpers.pushStr(a, &gg, "tokenizer.ggml.tokens");
    try Helpers.pushU32(a, &gg, 9); // array
    try Helpers.pushU32(a, &gg, 8); // string
    try Helpers.pushU64(a, &gg, 1); // 1 token
    try Helpers.pushStr(a, &gg, "a");

    // 3 F32 tensors of 2560 floats (10240 bytes each, aligned to 32)
    try Helpers.pushTensor(a, &gg, "token_embd.weight", 2560, 1, 0);
    try Helpers.pushTensor(a, &gg, "blk.0.attn_norm.weight", 2560, 1, 10240);
    try Helpers.pushTensor(a, &gg, "blk.0.post_attention_norm.weight", 2560, 1, 20480);

    while (gg.items.len % 32 != 0) try gg.append(a, 0);
    try gg.appendNTimes(a, 0, 3 * 10240);

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "missing.gguf", .data = gg.items });
    try std.testing.expectError(error.MissingTensor, runQuantizeKev4b(a, 1, missing_path, out_path, false));
}

test "runInspectXdna rejects unaligned tensor with UnalignedXdnaTensor and accepts 4096B-aligned xdna" {
    if (comptime !hrx.is_supported) return;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const makeSynthXdna = struct {
        fn write(alloc: std.mem.Allocator, dir: std.Io.Dir, sub_path: []const u8, tensor_off: u64) !void {
            const payload_len: usize = 16;
            const total_len: usize = @intCast(tensor_off + payload_len);
            const buf = try alloc.alloc(u8, total_len);
            defer alloc.free(buf);
            @memset(buf, 0);

            var entry = xfmt.XdnaTensorEntry{
                .dtype = @intFromEnum(xfmt.DType.f32),
                .ndims = 1,
                .dims = .{ 4, 0, 0, 0 },
                .data_offset = tensor_off,
                .byte_len = payload_len,
                .rmse_f32 = 0.0,
                .cos_f32 = 1.0,
            };
            const tname = "test.w";
            @memcpy(entry.name[0..tname.len], tname);

            const tbl_off: usize = @sizeOf(xfmt.XdnaHeader);
            const tbl_bytes = std.mem.asBytes(&entry);
            @memcpy(buf[tbl_off .. tbl_off + tbl_bytes.len], tbl_bytes);

            const csum = xfmt.fnv1a64(xfmt.FNV_OFFSET_BASIS, buf[tbl_off .. tbl_off + tbl_bytes.len]);
            var hdr = xfmt.XdnaHeader{
                .n_tensors = 1,
                .n_kv = 0,
                .kv_offset = tbl_off,
                .kv_bytes = 0,
                .table_offset = tbl_off,
                .data_offset = xfmt.DATA_ALIGN,
                .checksum = csum,
            };
            @memcpy(buf[0..@sizeOf(xfmt.XdnaHeader)], std.mem.asBytes(&hdr));
            try dir.writeFile(std.testing.io, .{ .sub_path = sub_path, .data = buf });
        }
    }.write;

    var unaligned_buf: [256]u8 = @splat(0);
    const u_s = try std.fmt.bufPrint(unaligned_buf[0 .. unaligned_buf.len - 1], ".zig-cache{c}tmp{c}{s}{c}unaligned.xdna", .{ hrx.path_sep, hrx.path_sep, &tmp.sub_path, hrx.path_sep });
    unaligned_buf[u_s.len] = 0;
    const unaligned_path: [*:0]const u8 = @ptrCast(&unaligned_buf);

    var aligned_buf: [256]u8 = @splat(0);
    const a_s = try std.fmt.bufPrint(aligned_buf[0 .. aligned_buf.len - 1], ".zig-cache{c}tmp{c}{s}{c}aligned.xdna", .{ hrx.path_sep, hrx.path_sep, &tmp.sub_path, hrx.path_sep });
    aligned_buf[a_s.len] = 0;
    const aligned_path: [*:0]const u8 = @ptrCast(&aligned_buf);

    try makeSynthXdna(a, tmp.dir, "unaligned.xdna", 4097);
    try std.testing.expectError(error.UnalignedXdnaTensor, runInspectXdna(a, unaligned_path));

    try makeSynthXdna(a, tmp.dir, "aligned.xdna", 4096);
    try runInspectXdna(a, aligned_path);
}
