//! `cascade3_dflash2` — Custom `DFlash2` (`K=8`, 5L `H=2688, FF=4096, 32Q/2KV, V=131072`)
//! Block-Diffusion Speculative Drafter for `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`.
//!
//! Supports:
//!   - Pure Zen 5 `Planar Q8` (`npu_mode=0`), XDNA 2 `Dual8` (`Hi4` NPU + `Lo4` Zen 5, `npu_mode=1`),
//!     and XDNA 2 `Hi4` INT4 (`npu_mode=2`) over `universal_cascade3_b8.xclbin` (`K in {2688, 4096}`)
//!   - 256-rank trilinear predecessor/successor codebook backward DP + Dinkelbach adaptive verify width
//!   - Isolated & end-to-end parity evaluation against PyTorch BF16 reference dumps (`runEvalCascade3DflashParity`)

const std = @import("std");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const q4 = @import("qwen4_ops.zig");
const xfmt = @import("xdna_format.zig");
const st_mod = @import("safetensors.zig");
const samp = @import("sampling.zig");
const df2 = @import("dflash2_npu.zig");
const xd = @import("cascade3_xdna.zig");
const c3 = @import("cascade3_npu.zig");
const win = hrx.win;

const V8 = @Vector(8, f32);
const V16 = @Vector(16, f32);

pub const N_LAYERS: usize = 5;
pub const HIDDEN: usize = 2688;
pub const FF_DIM: usize = 4096;
pub const VOCAB: usize = 131072;
pub const N_HEADS: usize = 32;
pub const N_KV: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = N_HEADS * HEAD_DIM; // 4096
pub const KV_DIM: usize = N_KV * HEAD_DIM; // 256
pub const QKV_ROWS: usize = Q_DIM + 2 * KV_DIM; // 4608
pub const BLOCK_SIZE: usize = 8;
pub const MASK_ROWS: usize = 7;
pub const DEFAULT_MASK_TOK: u32 = 999;
pub const CONV_GROUP: usize = 16;
pub const GROUPS: usize = HIDDEN / CONV_GROUP; // 168
pub const CONV_COEF: usize = 4 * GROUPS; // 672
pub const FEAT_DIM: usize = 5 * HIDDEN; // 13440
pub const DEFAULT_TARGET_LAYERS = [5]usize{ 12, 20, 28, 38, 50 };
pub const SEL_RANK: usize = 256;
pub const SEL_TOPK: usize = 16;
pub const SHORTLIST: usize = 64;
pub const WINDOW: usize = 2048;
pub const RING_CAP: usize = WINDOW + 64; // 2112
pub const DEFAULT_ROPE_THETA: f32 = 10_000.0;
pub const DEFAULT_RMS_EPS: f32 = 1e-5;

const NPU_QKV_ROWS: usize = 3584; // k2688_m3584 (mi=8), tail 1024 on CPU
const NPU_WO_ROWS: usize = 2688; // k4096_m2688 (mi=4)
const NPU_GU0_ROWS: usize = 5120; // k2688_m5120 (mi=8)
const NPU_GU1_ROWS: usize = 2048; // k2688_m2048 (mi=8), tail 1024 on CPU
const NPU_GU_ROWS: usize = NPU_GU0_ROWS + NPU_GU1_ROWS; // 7168
const NPU_DN_ROWS: usize = 2688; // k4096_m2688 (mi=4)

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
    if (comptime hrx.is_supported) {
        var t: i64 = 0;
        _ = win.QueryPerformanceCounter(&t);
        if (freq > 0) return @as(f64, @floatFromInt(t)) * 1_000_000.0 / @as(f64, @floatFromInt(freq));
    }
    return 0.0;
}

fn readFileAlloc(a: std.mem.Allocator, path: []const u8) ![]u8 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const stat = try f.stat(io);
    const buf = try a.alloc(u8, @intCast(stat.size));
    errdefer a.free(buf);
    var off: usize = 0;
    while (off < buf.len) {
        const n = try f.readPositionalAll(io, buf[off..], off);
        if (n == 0) break;
        off += n;
    }
    return buf[0..off];
}

fn defaultThreads() usize {
    var buf: [32]u8 = undefined;
    if (hrx.getEnvCompat("TRIHELIX_THREADS", &buf)) |s| {
        const parsed = std.fmt.parseInt(usize, std.mem.trim(u8, s, " \t\r\n"), 10) catch 0;
        if (parsed >= 1) return @min(parsed, 32);
    }
    return 16;
}

fn readEnvI32(name: [*:0]const u8, fb: i32) i32 {
    var buf: [64]u8 = undefined;
    const s = hrx.getEnvCompat(name, &buf) orelse return fb;
    return std.fmt.parseInt(i32, std.mem.trim(u8, s, " \t\r\n"), 10) catch fb;
}

fn readEnvF64(name: [*:0]const u8, fb: f64) f64 {
    var buf: [64]u8 = undefined;
    const s = hrx.getEnvCompat(name, &buf) orelse return fb;
    return std.fmt.parseFloat(f64, std.mem.trim(u8, s, " \t\r\n")) catch fb;
}

fn sliceAs(comptime T: type, tv: xfmt.TensorView) []const T {
    return std.mem.bytesAsSlice(T, @as([]align(@alignOf(T)) const u8, @alignCast(tv.data)));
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

// =============================================================================
// 1. Runtime Drafter (`Cascade3DFlash2State` & `Cascade3DFlash2`)
// =============================================================================

pub const Cascade3DFlash2State = struct {
    k_ring: [N_LAYERS][]f16 = @splat(&.{}),
    v_ring: [N_LAYERS][]f16 = @splat(&.{}),
    first_pos: usize = 0,
    valid_end: usize = 0,
    costs: df2.Dflash2Costs = .{},
    cal_greedy: df2.Dflash2Calibration = df2.Dflash2Calibration.init(false),
    rate_greedy: df2.Dflash2Rate = undefined,

    pub fn init(a: std.mem.Allocator) !Cascade3DFlash2State {
        var costs = df2.Dflash2Costs.initFromEnv();
        // Cascade-3 DDR5-5600 defaults (`draft ~24 ms`, verify scales sub-linearly over B=2..8)
        costs.draft_ms = readEnvF64("TRIHELIX_CASCADE3_DFLASH_DRAFT_MS", 24.0);
        costs.one = .{ 0.0, 32.0, 40.0, 47.0, 54.0, 61.0, 68.0, 75.0, 82.0 };
        var st = Cascade3DFlash2State{
            .costs = costs,
            .rate_greedy = df2.Dflash2Rate.init(costs),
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

    pub fn deinit(self: *Cascade3DFlash2State, a: std.mem.Allocator) void {
        for (0..N_LAYERS) |l| {
            if (self.k_ring[l].len > 0) a.free(self.k_ring[l]);
            if (self.v_ring[l].len > 0) a.free(self.v_ring[l]);
            self.k_ring[l] = &.{};
            self.v_ring[l] = &.{};
        }
    }

    pub fn resetContext(self: *Cascade3DFlash2State) void {
        self.first_pos = 0;
        self.valid_end = 0;
    }

    pub fn noteVerifyOutcome(
        self: *Cascade3DFlash2State,
        top_probs: *const [MASK_ROWS]f32,
        verified_w: usize,
        accepted_n: usize,
        stopped_on_eos: bool,
        context_pos: usize,
    ) void {
        const keep = accepted_n + 1;
        const seen = @min(verified_w, accepted_n + (if (stopped_on_eos) @as(usize, 0) else @as(usize, 1)));
        for (0..seen) |j| {
            self.cal_greedy.observe(top_probs[j], j < accepted_n);
        }
        self.rate_greedy.observe(keep, verified_w, context_pos);
    }
};

pub const Cascade3DFlash2Layer = struct {
    in_norm: []const f32,
    post_norm: []const f32,
    q_norm: []const f32,
    k_norm: []const f32,
    aconv_base: []const f32,
    fconv_base: []const f32,
    aconv_proj_q8p: []const u8,
    fconv_proj_q8p: []const u8,
    qkv_q8p: []const u8,
    wo_q8p: []const u8,
    mlp_gu_q8p: []const u8,
    mlp_dn_q8p: []const u8,

    // Optional Dual8 / INT4 XDNA 2 NPU projections (Mode 1 = Hi4+Lo4, Mode 2 = Hi4)
    bo_qkv_hi: ?hrx.Buffer = null,
    qkv_lo_q4p: []u8 = &.{},
    bo_wo_hi: ?hrx.Buffer = null,
    wo_lo_q4p: []u8 = &.{},
    bo_gu_hi0: ?hrx.Buffer = null,
    bo_gu_hi1: ?hrx.Buffer = null,
    gu_lo_q4p: []u8 = &.{},
    bo_dn_hi: ?hrx.Buffer = null,
    dn_lo_q4p: []u8 = &.{},

    fn deinit(self: *Cascade3DFlash2Layer, a: std.mem.Allocator) void {
        if (self.bo_qkv_hi) |*b| b.deinit();
        if (self.bo_wo_hi) |*b| b.deinit();
        if (self.bo_gu_hi0) |*b| b.deinit();
        if (self.bo_gu_hi1) |*b| b.deinit();
        if (self.bo_dn_hi) |*b| b.deinit();
        if (self.qkv_lo_q4p.len > 0) a.free(self.qkv_lo_q4p);
        if (self.wo_lo_q4p.len > 0) a.free(self.wo_lo_q4p);
        if (self.gu_lo_q4p.len > 0) a.free(self.gu_lo_q4p);
        if (self.dn_lo_q4p.len > 0) a.free(self.dn_lo_q4p);
    }
};

pub const Cascade3ProposeDiag = struct {
    draft_hidden: [MASK_ROWS][HIDDEN]f32 = undefined,
    unary_ids: [MASK_ROWS]u32 = @splat(0),
    top16_ids: [MASK_ROWS][SEL_TOPK]u32 = @splat(@splat(0)),
    top16_scores: [MASK_ROWS][SEL_TOPK]f32 = @splat(@splat(-std.math.inf(f32))),
    selector_ids: [MASK_ROWS]u32 = @splat(0),
};

pub const Cascade3DFlash2 = struct {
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
    npu_mode: u8, // 0=Zen5 Q8, 1=Dual8 NPU+Zen5, 2=Hi4 INT4 NPU
    target_layers: [5]usize,
    inv_freq: [HEAD_DIM / 2]f32,

    fc_q8p: []const u8,
    enc_norm: []const f32,
    out_norm: []const f32,
    sel_hidden_q8p: []const u8,
    pred_cb_q8p: []const u8,
    succ_cb_q8p: []const u8,
    layers: [N_LAYERS]Cascade3DFlash2Layer,

    // Shared NPU scratch buffers & executables (owned exes are aliases from npu.mexe_b8)
    npu_ptr: ?*xd.Cascade3Npu = null,
    exe_k2688_m3584: ?hrx.Executable = null,
    exe_k2688_m5120: ?hrx.Executable = null,
    exe_k2688_m2048: ?hrx.Executable = null,
    exe_k4096_m2688: ?hrx.Executable = null,
    b8_bo: ?hrx.Buffer = null, // 2 * B8_SLOT_BYTES
    c8_bo: ?hrx.Buffer = null, // ((5120 + 2048) / 8) * B8_C_CHUNK_BYTES

    pub fn init(
        a: std.mem.Allocator,
        pool: *q4.ThreadPool,
        xdna_path: [*:0]const u8,
        npu_opt: ?*xd.Cascade3Npu,
        npu_mode_override: i32,
    ) !*Cascade3DFlash2 {
        const self = try a.create(Cascade3DFlash2);
        errdefer a.destroy(self);

        var xf = try xfmt.XdnaFile.openMmap(a, xdna_path);
        errdefer xf.close();

        const arch = xf.getStr("arch") orelse "";
        if (!std.mem.eql(u8, arch, "cascade3_dflash2")) return error.InvalidDFlash2Arch;

        self.* = .{
            .a = a,
            .xf = xf,
            .vocab_size = xf.getU32("vocab_size") orelse VOCAB,
            .mask_token_id = xf.getU32("mask_token_id") orelse DEFAULT_MASK_TOK,
            .is_causal = (xf.getU32("is_causal") orelse 1) != 0,
            .rope_theta = xf.getF32("rope_theta") orelse DEFAULT_ROPE_THETA,
            .rms_eps = xf.getF32("rms_eps") orelse DEFAULT_RMS_EPS,
            .tau = std.math.clamp(readEnvF64("TRIHELIX_DFLASH_TAU", 1.0), 0.1, 5.0),
            .edge_w = std.math.clamp(readEnvF64("TRIHELIX_DFLASH_EDGE_W", 1.0), 0.0, 5.0),
            .fixed_width = readEnvI32("TRIHELIX_DFLASH_FIXED_W", -1),
            .npu_mode = 0,
            .target_layers = DEFAULT_TARGET_LAYERS,
            .inv_freq = undefined,
            .fc_q8p = (xf.findTensor("fc.q8p") orelse return error.TensorNotFound).data,
            .enc_norm = sliceAs(f32, xf.findTensor("enc_norm") orelse return error.TensorNotFound),
            .out_norm = sliceAs(f32, xf.findTensor("out_norm") orelse return error.TensorNotFound),
            .sel_hidden_q8p = (xf.findTensor("sel_hidden.q8p") orelse return error.TensorNotFound).data,
            .pred_cb_q8p = (xf.findTensor("pred_cb.q8p") orelse return error.TensorNotFound).data,
            .succ_cb_q8p = (xf.findTensor("succ_cb.q8p") orelse return error.TensorNotFound).data,
            .layers = undefined,
            .npu_ptr = npu_opt,
        };

        var tkb: [24]u8 = undefined;
        for (0..5) |i| {
            self.target_layers[i] = xf.getU32(std.fmt.bufPrint(&tkb, "target_layer_{d}", .{i}) catch unreachable) orelse DEFAULT_TARGET_LAYERS[i];
        }
        for (0..HEAD_DIM / 2) |i| {
            self.inv_freq[i] = 1.0 / std.math.pow(f32, self.rope_theta, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(HEAD_DIM)));
        }

        const req_mode: i32 = if (npu_mode_override >= 0)
            npu_mode_override
        else
            readEnvI32("TRIHELIX_CASCADE3_DFLASH_NPU", if (npu_opt != null) 1 else 0);

        if (req_mode > 0 and npu_opt != null) {
            const npu = npu_opt.?;
            const e1 = npu.b8Executable(2688, NPU_QKV_ROWS);
            const e2 = npu.b8Executable(2688, NPU_GU0_ROWS);
            const e3 = npu.b8Executable(2688, NPU_GU1_ROWS);
            const e4 = npu.b8Executable(4096, NPU_WO_ROWS);
            if (e1 != null and e2 != null and e3 != null and e4 != null) {
                self.exe_k2688_m3584 = e1;
                self.exe_k2688_m5120 = e2;
                self.exe_k2688_m2048 = e3;
                self.exe_k4096_m2688 = e4;
                if (npu.ctx.allocBuffer(2 * xd.B8_SLOT_BYTES)) |b8| {
                    var b8_m = b8;
                    const c_bytes = ((NPU_GU0_ROWS + NPU_GU1_ROWS) / 8) * xd.B8_C_CHUNK_BYTES;
                    if (npu.ctx.allocBuffer(c_bytes)) |c8| {
                        self.b8_bo = b8_m;
                        self.c8_bo = c8;
                        self.npu_mode = @intCast(std.math.clamp(req_mode, 1, 2));
                    } else |_| {
                        b8_m.deinit();
                    }
                } else |_| {}
            }
        }
        errdefer {
            if (self.b8_bo) |*b| b.deinit();
            if (self.c8_bo) |*b| b.deinit();
        }

        var nb: [64]u8 = undefined;
        var init_layers: usize = 0;
        errdefer {
            for (0..init_layers) |li| self.layers[li].deinit(a);
        }
        for (0..N_LAYERS) |l| {
            var lw = Cascade3DFlash2Layer{
                .in_norm = sliceAs(f32, self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.in_norm", .{l})) orelse return error.TensorNotFound),
                .post_norm = sliceAs(f32, self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.post_norm", .{l})) orelse return error.TensorNotFound),
                .q_norm = sliceAs(f32, self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.q_norm", .{l})) orelse return error.TensorNotFound),
                .k_norm = sliceAs(f32, self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.k_norm", .{l})) orelse return error.TensorNotFound),
                .aconv_base = sliceAs(f32, self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.aconv_base", .{l})) orelse return error.TensorNotFound),
                .fconv_base = sliceAs(f32, self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.fconv_base", .{l})) orelse return error.TensorNotFound),
                .aconv_proj_q8p = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.aconv_proj.q8p", .{l})) orelse return error.TensorNotFound).data,
                .fconv_proj_q8p = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.fconv_proj.q8p", .{l})) orelse return error.TensorNotFound).data,
                .qkv_q8p = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.qkv.q8p", .{l})) orelse return error.TensorNotFound).data,
                .wo_q8p = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.wo.q8p", .{l})) orelse return error.TensorNotFound).data,
                .mlp_gu_q8p = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.mlp_gu.q8p", .{l})) orelse return error.TensorNotFound).data,
                .mlp_dn_q8p = (self.xf.findTensor(try std.fmt.bufPrint(&nb, "blk.{d}.mlp_dn.q8p", .{l})) orelse return error.TensorNotFound).data,
            };
            errdefer lw.deinit(a);

            if (self.npu_mode > 0 and self.npu_ptr != null) {
                const npu = self.npu_ptr.?;
                try self.uploadLayerNpu(a, pool, npu, &lw);
            }
            self.layers[l] = lw;
            init_layers += 1;
        }

        return self;
    }

    fn allocDual8Pair(
        a: std.mem.Allocator,
        pool: *q4.ThreadPool,
        npu: *xd.Cascade3Npu,
        q8p: []const u8,
        M_full: usize,
        K: usize,
        row_start: usize,
        m_rows: usize,
        keep_lo: bool,
    ) !struct { bo: hrx.Buffer, lo: []u8 } {
        const mi = xd.miForK(K);
        const hi_bytes = (m_rows / mi) * xd.A_CHUNK_BYTES;
        const lo_bytes = c3.planarQ4Bytes(m_rows, K);
        var bo = try npu.ctx.allocBuffer(hi_bytes);
        errdefer bo.deinit();
        const lo = try a.alloc(u8, lo_bytes);
        errdefer a.free(lo);
        xd.quantizePlanarQ8ToDual8Iron(pool, q8p, M_full, K, row_start, m_rows, mi, bo.bytes(), lo);
        try bo.flush();
        if (!keep_lo) {
            a.free(lo);
            return .{ .bo = bo, .lo = &.{} };
        }
        return .{ .bo = bo, .lo = lo };
    }

    fn uploadLayerNpu(
        self: *const Cascade3DFlash2,
        a: std.mem.Allocator,
        pool: *q4.ThreadPool,
        npu: *xd.Cascade3Npu,
        lw: *Cascade3DFlash2Layer,
    ) !void {
        const keep_lo = (self.npu_mode == 1);
        {
            const r = try allocDual8Pair(a, pool, npu, lw.qkv_q8p, QKV_ROWS, HIDDEN, 0, NPU_QKV_ROWS, keep_lo);
            lw.bo_qkv_hi = r.bo;
            lw.qkv_lo_q4p = r.lo;
        }
        {
            const r = try allocDual8Pair(a, pool, npu, lw.wo_q8p, HIDDEN, Q_DIM, 0, NPU_WO_ROWS, keep_lo);
            lw.bo_wo_hi = r.bo;
            lw.wo_lo_q4p = r.lo;
        }
        {
            const r = try allocDual8Pair(a, pool, npu, lw.mlp_gu_q8p, 2 * FF_DIM, HIDDEN, 0, NPU_GU_ROWS, keep_lo);
            var bo0 = r.bo;
            // Split Hi4 BOs into [0..5120) and [5120..7168) to match k2688_m5120 & k2688_m2048 roles cleanly
            const b0_bytes = (NPU_GU0_ROWS / 8) * xd.A_CHUNK_BYTES;
            const b1_bytes = (NPU_GU1_ROWS / 8) * xd.A_CHUNK_BYTES;
            var bo1 = try npu.ctx.allocBuffer(b1_bytes);
            errdefer bo1.deinit();
            @memcpy(bo1.bytes(), bo0.bytes()[b0_bytes .. b0_bytes + b1_bytes]);
            try bo1.flush();
            lw.bo_gu_hi0 = bo0;
            lw.bo_gu_hi1 = bo1;
            lw.gu_lo_q4p = r.lo;
        }
        {
            const r = try allocDual8Pair(a, pool, npu, lw.mlp_dn_q8p, HIDDEN, FF_DIM, 0, NPU_DN_ROWS, keep_lo);
            lw.bo_dn_hi = r.bo;
            lw.dn_lo_q4p = r.lo;
        }
    }

    pub fn deinit(self: *Cascade3DFlash2) void {
        for (&self.layers) |*lw| lw.deinit(self.a);
        if (self.b8_bo) |*b| b.deinit();
        if (self.c8_bo) |*b| b.deinit();
        self.xf.close();
        self.a.destroy(self);
    }

    pub inline fn tapSlotForLayer(self: *const Cascade3DFlash2, layer_idx: usize) ?usize {
        inline for (0..5) |s| {
            if (self.target_layers[s] == layer_idx) return s;
        }
        return null;
    }

    pub inline fn applyNeoxRope128(self: *const Cascade3DFlash2, vec: *[HEAD_DIM]f32, pos: usize) void {
        const fpos: f32 = @floatFromInt(pos);
        const half = HEAD_DIM / 2;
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

    /// Encode & inject `n_tok` committed target post-layer tap vectors (`feats_flat[0 .. n_tok * FEAT_DIM]`)
    /// at positions `[pos0 .. pos0 + n_tok)` into all 5 layers' F16 sliding-window KV rings.
    pub fn injectCommitted(
        self: *const Cascade3DFlash2,
        pool: *q4.ThreadPool,
        st: *Cascade3DFlash2State,
        feats_flat: []const f32,
        n_tok: usize,
        pos0: usize,
    ) void {
        if (n_tok == 0) return;

        if (pos0 != st.valid_end) {
            if (pos0 < st.first_pos or pos0 < st.valid_end) {
                st.first_pos = pos0;
            }
        }

        const skip: usize = if (n_tok > WINDOW) n_tok - WINDOW else 0;
        var done: usize = skip;
        if (skip > 0 and pos0 + skip > st.first_pos) st.first_pos = pos0 + skip;

        var fq_q: [8][FEAT_DIM]i8 = undefined;
        var fq_dx: [8][FEAT_DIM / 32]f32 = undefined;
        var fq_b: [8][FEAT_DIM / 32]f32 = undefined;
        var c_enc: [8][HIDDEN]f32 = undefined;
        var cq_q: [8][HIDDEN]i8 = undefined;
        var cq_dx: [8][HIDDEN / 32]f32 = undefined;
        var cq_b: [8][HIDDEN / 32]f32 = undefined;

        while (done < n_tok) {
            const m = @min(8, n_tok - done);
            const p_base = pos0 + done;

            var f_refs: [8]q4.QuantXQ8Ref = undefined;
            for (0..m) |r| {
                const feat = feats_flat[(done + r) * FEAT_DIM ..][0..FEAT_DIM];
                f_refs[r] = q4.quantizeXQ8(feat, &fq_q[r], &fq_dx[r], &fq_b[r]);
            }
            for (m..8) |r| f_refs[r] = f_refs[0];

            // 1. `c_enc = rms_norm(fc . f, enc_norm)`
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
                q4.rmsNorm(&c_enc[r], &c_enc[r], self.enc_norm, self.rms_eps);
                c_refs[r] = q4.quantizeXQ8(&c_enc[r], &cq_q[r], &cq_dx[r], &cq_b[r]);
            }
            for (m..8) |r| c_refs[r] = c_refs[0];

            // 2. Inject K (norm + NeoX RoPE) & V into all 5 layers concurrently across layers
            const Kv5Ctx = struct {
                dr: *const Cascade3DFlash2,
                st: *Cascade3DFlash2State,
                qxs: [8]q4.QuantXQ8Ref,
                m: usize,
                p0: usize,
                fn run(l0: usize, l1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (l0..l1) |l| {
                        const lw = &c.dr.layers[l];
                        var kv_raw: [8][2 * KV_DIM]f32 = undefined;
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
                                q4.rmsNorm(kh_s, kh_s, lw.k_norm, c.dr.rms_eps);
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
        st.valid_end = pos0 + n_tok;
    }

    pub inline fn dynConvSide0(
        x_in: *const [BLOCK_SIZE][HIDDEN]f32,
        coef: *const [BLOCK_SIZE][CONV_COEF]f32,
        base_k: []const f32,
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

    pub inline fn convAddNormSide1(
        y_in: *const [BLOCK_SIZE][HIDDEN]f32,
        coef: *const [BLOCK_SIZE][CONV_COEF]f32,
        base_k: []const f32,
        x_res: *[BLOCK_SIZE][HIDDEN]f32,
        norm_w: []const f32,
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

    fn runMatmulQ8B8(
        comptime K: usize,
        comptime M: usize,
        pool: *q4.ThreadPool,
        w_pl: []const u8,
        qxs: [BLOCK_SIZE]q4.QuantXQ8Ref,
        out: *[BLOCK_SIZE][M]f32,
    ) void {
        const Ctx = struct {
            w: []const u8,
            qxs: [BLOCK_SIZE]q4.QuantXQ8Ref,
            out: *[BLOCK_SIZE][M]f32,
            fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (g0..g1) |gi| {
                    const r0 = gi * 4;
                    const v8 = q4.dotQ8Planar4xB(BLOCK_SIZE, K, c.w, M, r0, c.qxs);
                    inline for (0..4) |j| inline for (0..BLOCK_SIZE) |t| {
                        c.out[t][r0 + j] = v8[j][t];
                    };
                }
            }
        };
        const ctx = Ctx{ .w = w_pl, .qxs = qxs, .out = out };
        pool.parallelForStep(M / 4, 8, Ctx.run, @ptrCast(&ctx));
    }

    fn runDual8OrInt4B8(
        self: *Cascade3DFlash2,
        pool: *q4.ThreadPool,
        comptime K: usize,
        comptime M_full: usize,
        x_in: *const [BLOCK_SIZE][K]f32,
        qxs: [BLOCK_SIZE]q4.QuantXQ8Ref,
        w_q8p: []const u8,
        lo4_q4p: []const u8,
        bo_hi0: ?*const hrx.Buffer,
        exe0: ?hrx.Executable,
        m_hi0: usize,
        bo_hi1: ?*const hrx.Buffer,
        exe1: ?hrx.Executable,
        m_hi1: usize,
        out: *[BLOCK_SIZE][M_full]f32,
    ) !void {
        const m_npu = m_hi0 + m_hi1;
        if (self.npu_mode == 0 or self.npu_ptr == null or bo_hi0 == null or exe0 == null) {
            runMatmulQ8B8(K, M_full, pool, w_q8p, qxs, out);
            return;
        }
        const npu = self.npu_ptr.?;
        const mi = xd.miForK(K);
        var b8 = &(self.b8_bo.?);
        var c8 = &(self.c8_bo.?);
        const dual = (self.npu_mode == 1 and lo4_q4p.len > 0);
        const two_parts = (bo_hi1 != null and exe1 != null and m_hi1 > 0);

        const x_flat: [*]const f32 = @ptrCast(x_in);
        xd.fillB8Slot(b8.ptr, K, mi, m_hi0, x_flat, K, BLOCK_SIZE);
        if (two_parts) {
            xd.fillB8Slot(b8.ptr + xd.B8_SLOT_BYTES, K, mi, m_hi1, x_flat, K, BLOCK_SIZE);
            try b8.flushRange(0, 2 * xd.B8_SLOT_BYTES);
        } else {
            try b8.flushRange(0, xd.B8_SLOT_BYTES);
        }

        const c_bytes0 = (m_hi0 / mi) * xd.B8_C_CHUNK_BYTES;
        const c_bytes1 = if (two_parts) (m_hi1 / mi) * xd.B8_C_CHUNK_BYTES else 0;
        {
            const refs0 = [3]hrx.BufferRef{
                bo_hi0.?.ref(),
                b8.refSlice(0, xd.B8_SLOT_BYTES),
                c8.refSlice(0, c_bytes0),
            };
            try npu.ctx.recordDispatch(&exe0.?, &refs0);
            if (two_parts) {
                const refs1 = [3]hrx.BufferRef{
                    bo_hi1.?.ref(),
                    b8.refSlice(xd.B8_SLOT_BYTES, xd.B8_SLOT_BYTES),
                    c8.refSlice(c_bytes0, c_bytes1),
                };
                try npu.ctx.recordDispatch(&exe1.?, &refs1);
            }
            try npu.ctx.flush();
        }

        // Overlap Zen 5 work (Lo4 residual + Q8 tail rows) with async XDNA 2 Hi4 execution!
        const n_cpu_groups = if (dual) M_full / 4 else (M_full - m_npu) / 4;
        if (n_cpu_groups > 0) {
            const CpuCtx = struct {
                q8_w: []const u8,
                lo_w: []const u8,
                m_npu: usize,
                dual: bool,
                qxs: [BLOCK_SIZE]q4.QuantXQ8Ref,
                out: *[BLOCK_SIZE][M_full]f32,
                fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (g0..g1) |gi| {
                        const r0 = if (c.dual) gi * 4 else c.m_npu + gi * 4;
                        if (r0 < c.m_npu) {
                            const v8 = c3.dotQ4Planar4xB(BLOCK_SIZE, K, c.lo_w, c.m_npu, r0, c.qxs, false);
                            inline for (0..4) |j| inline for (0..BLOCK_SIZE) |t| {
                                c.out[t][r0 + j] = v8[j][t];
                            };
                        } else {
                            const v8 = q4.dotQ8Planar4xB(BLOCK_SIZE, K, c.q8_w, M_full, r0, c.qxs);
                            inline for (0..4) |j| inline for (0..BLOCK_SIZE) |t| {
                                c.out[t][r0 + j] = v8[j][t];
                            };
                        }
                    }
                }
            };
            const cctx = CpuCtx{
                .q8_w = w_q8p,
                .lo_w = lo4_q4p,
                .m_npu = m_npu,
                .dual = dual,
                .qxs = qxs,
                .out = out,
            };
            pool.parallelForStep(n_cpu_groups, 8, CpuCtx.run, @ptrCast(&cctx));
        }

        try npu.ctx.synchronize();
        try c8.invalidateRange(0, c_bytes0 + c_bytes1);
        const out_flat: [*]f32 = @ptrCast(out);
        xd.unpackB8Slot(c8.ptr, m_hi0 / mi, mi, BLOCK_SIZE, out_flat, M_full, dual);
        if (two_parts) {
            xd.unpackB8Slot(c8.ptr + c_bytes0, m_hi1 / mi, mi, BLOCK_SIZE, out_flat + m_hi0, M_full, dual);
        }
    }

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

    pub fn selectBestChain(
        self: *const Cascade3DFlash2,
        anchor_tok: u32,
        want_max: usize,
        cand_ids: *const [MASK_ROWS][SEL_TOPK]u32,
        cand_vals: *const [MASK_ROWS][SEL_TOPK]f32,
        sel_hid: *const [MASK_ROWS][SEL_RANK]f32,
        out_tokens: *[MASK_ROWS]u32,
        out_probs: *[MASK_ROWS]f32,
    ) void {
        var pred_root: [SEL_RANK]f32 = @splat(0.0);
        if (anchor_tok < self.vocab_size) {
            dequantPlanarQ8Row256(self.pred_cb_q8p, self.vocab_size, anchor_tok, &pred_root);
        }
        var pred_cands: [MASK_ROWS][SEL_TOPK][SEL_RANK]f32 = undefined;
        var succ_cands: [MASK_ROWS][SEL_TOPK][SEL_RANK]f32 = undefined;
        for (0..want_max) |r| {
            for (0..SEL_TOPK) |k| {
                const tid = cand_ids[r][k];
                if (tid < self.vocab_size) {
                    dequantPlanarQ8Row256(self.pred_cb_q8p, self.vocab_size, tid, &pred_cands[r][k]);
                    dequantPlanarQ8Row256(self.succ_cb_q8p, self.vocab_size, tid, &succ_cands[r][k]);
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

        var cur: usize = 0;
        for (0..want_max) |step| {
            const pick: usize = choice[step][cur];
            out_tokens[step] = cand_ids[step][pick];
            out_probs[step] = chosen_prob[step][cur];
            cur = pick;
        }
    }

    /// Propose up to `max_drafts` (`1..7`) speculative tokens in ONE `B=8` pass.
    pub fn propose(
        self: *Cascade3DFlash2,
        eng: *c3.Cascade3Engine,
        st: *Cascade3DFlash2State,
        pending_tok: u32,
        pos: usize,
        max_drafts: usize,
        fixed_w_override: i32,
        exact_lm: bool,
        diag_opt: ?*Cascade3ProposeDiag,
    ) !df2.DFlash2Proposal {
        const want_max = @min(MASK_ROWS, max_drafts);
        if (want_max == 0) return .{};

        var x: [BLOCK_SIZE][HIDDEN]f32 = undefined;
        var h: [BLOCK_SIZE][HIDDEN]f32 = undefined;
        var hc: [BLOCK_SIZE][HIDDEN]f32 = undefined;
        var coef: [BLOCK_SIZE][CONV_COEF]f32 = undefined;
        var qkv_out: [BLOCK_SIZE][QKV_ROWS]f32 = undefined;
        var attn_out: [BLOCK_SIZE][Q_DIM]f32 = undefined;
        var y: [BLOCK_SIZE][HIDDEN]f32 = undefined;
        var gu_flat: [BLOCK_SIZE][2 * FF_DIM]f32 = undefined;
        var act: [BLOCK_SIZE][FF_DIM]f32 = undefined;

        eng.embedTokenInto(pending_tok, &x[0]);
        eng.embedTokenInto(self.mask_token_id, &x[1]);
        for (2..BLOCK_SIZE) |r| x[r] = x[1];
        for (0..BLOCK_SIZE) |r| q4.rmsNorm(&h[r], &x[r], self.layers[0].in_norm, self.rms_eps);

        var q8_q: [BLOCK_SIZE][FF_DIM]i8 = undefined;
        var q8_dx: [BLOCK_SIZE][FF_DIM / 32]f32 = undefined;
        var q8_b: [BLOCK_SIZE][FF_DIM / 32]f32 = undefined;
        var q8_refs: [BLOCK_SIZE]q4.QuantXQ8Ref = undefined;

        const win_m1: usize = WINDOW - 1;
        const lo_ctx: usize = @max(st.first_pos, if (pos > win_m1) pos - win_m1 else 0);
        const nctx: usize = if (pos > lo_ctx) pos - lo_ctx else 0;
        const inv_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));

        for (0..N_LAYERS) |l| {
            const lw = &self.layers[l];

            // 1a. Attention dynamic conv (side=0)
            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&h[r], q8_q[r][0..HIDDEN], q8_dx[r][0 .. HIDDEN / 32], q8_b[r][0 .. HIDDEN / 32]);
            runMatmulQ8B8(HIDDEN, CONV_COEF, &eng.pool, lw.aconv_proj_q8p, q8_refs, &coef);
            dynConvSide0(&h, &coef, lw.aconv_base, &hc);

            // 1b. QKV (`4608 x 2688`: NPU 3584 + tail 1024)
            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&hc[r], q8_q[r][0..HIDDEN], q8_dx[r][0 .. HIDDEN / 32], q8_b[r][0 .. HIDDEN / 32]);
            try self.runDual8OrInt4B8(
                &eng.pool,
                HIDDEN,
                QKV_ROWS,
                &hc,
                q8_refs,
                lw.qkv_q8p,
                lw.qkv_lo_q4p,
                if (lw.bo_qkv_hi) |*b| b else null,
                self.exe_k2688_m3584,
                NPU_QKV_ROWS,
                null,
                null,
                0,
                &qkv_out,
            );

            // 1c. Q/K RMSNorm before NeoX RoPE + Block F16 KV
            var k_blk_f16: [BLOCK_SIZE][KV_DIM]f16 = undefined;
            var v_blk_f16: [BLOCK_SIZE][KV_DIM]f16 = undefined;
            for (0..BLOCK_SIZE) |r| {
                const p_cur = pos + r;
                for (0..N_HEADS) |qh| {
                    const qs = qkv_out[r][qh * HEAD_DIM .. (qh + 1) * HEAD_DIM];
                    q4.rmsNorm(qs, qs, lw.q_norm, self.rms_eps);
                    self.applyNeoxRope128(qs[0..HEAD_DIM], p_cur);
                }
                for (0..N_KV) |kh| {
                    const ks = qkv_out[r][Q_DIM + kh * HEAD_DIM .. Q_DIM + (kh + 1) * HEAD_DIM];
                    q4.rmsNorm(ks, ks, lw.k_norm, self.rms_eps);
                    self.applyNeoxRope128(ks[0..HEAD_DIM], p_cur);
                }
                q4.storeF32ToF16(&k_blk_f16[r], qkv_out[r][Q_DIM .. Q_DIM + KV_DIM]);
                q4.storeF32ToF16(&v_blk_f16[r], qkv_out[r][Q_DIM + KV_DIM .. QKV_ROWS]);
            }

            // 1d. 32-head GQA Flash-Attention (`reads K/V ring once per KV group`)
            {
                const AttnCtx = struct {
                    qkv: *const [BLOCK_SIZE][QKV_ROWS]f32,
                    kc: []const f16,
                    vc: []const f16,
                    kb: *const [BLOCK_SIZE][KV_DIM]f16,
                    vb: *const [BLOCK_SIZE][KV_DIM]f16,
                    out: *[BLOCK_SIZE][Q_DIM]f32,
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
                    .qkv = &qkv_out,
                    .kc = st.k_ring[l],
                    .vc = st.v_ring[l],
                    .kb = &k_blk_f16,
                    .vb = &v_blk_f16,
                    .out = &attn_out,
                    .lo = lo_ctx,
                    .nctx = nctx,
                    .causal = self.is_causal,
                    .invs = inv_scale,
                };
                eng.pool.parallelForStep(N_HEADS, 1, AttnCtx.run, @ptrCast(&actx));
            }

            // 1e. Attention `o_proj` (`2688 x 4096`: full NPU k4096_m2688) + ConvAddNorm(side=1)
            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&attn_out[r], q8_q[r][0..Q_DIM], q8_dx[r][0 .. Q_DIM / 32], q8_b[r][0 .. Q_DIM / 32]);
            try self.runDual8OrInt4B8(
                &eng.pool,
                Q_DIM,
                HIDDEN,
                &attn_out,
                q8_refs,
                lw.wo_q8p,
                lw.wo_lo_q4p,
                if (lw.bo_wo_hi) |*b| b else null,
                self.exe_k4096_m2688,
                NPU_WO_ROWS,
                null,
                null,
                0,
                &y,
            );
            convAddNormSide1(&y, &coef, lw.aconv_base, &x, lw.post_norm, self.rms_eps, &h);

            // 1f. MLP dynamic conv (side=0)
            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&h[r], q8_q[r][0..HIDDEN], q8_dx[r][0 .. HIDDEN / 32], q8_b[r][0 .. HIDDEN / 32]);
            runMatmulQ8B8(HIDDEN, CONV_COEF, &eng.pool, lw.fconv_proj_q8p, q8_refs, &coef);
            dynConvSide0(&h, &coef, lw.fconv_base, &hc);

            // 1g. MLP Gate+Up (`8192 x 2688`: NPU 5120+2048 + tail 1024) + SwiGLU
            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&hc[r], q8_q[r][0..HIDDEN], q8_dx[r][0 .. HIDDEN / 32], q8_b[r][0 .. HIDDEN / 32]);
            try self.runDual8OrInt4B8(
                &eng.pool,
                HIDDEN,
                2 * FF_DIM,
                &hc,
                q8_refs,
                lw.mlp_gu_q8p,
                lw.gu_lo_q4p,
                if (lw.bo_gu_hi0) |*b| b else null,
                self.exe_k2688_m5120,
                NPU_GU0_ROWS,
                if (lw.bo_gu_hi1) |*b| b else null,
                self.exe_k2688_m2048,
                NPU_GU1_ROWS,
                &gu_flat,
            );
            for (0..BLOCK_SIZE) |r| {
                q4.swiglu(&act[r], gu_flat[r][0..FF_DIM], gu_flat[r][FF_DIM .. 2 * FF_DIM]);
            }

            // 1h. MLP Down (`2688 x 4096`: full NPU k4096_m2688) + ConvAddNorm(side=1)
            for (0..BLOCK_SIZE) |r| q8_refs[r] = q4.quantizeXQ8(&act[r], q8_q[r][0..FF_DIM], q8_dx[r][0 .. FF_DIM / 32], q8_b[r][0 .. FF_DIM / 32]);
            try self.runDual8OrInt4B8(
                &eng.pool,
                FF_DIM,
                HIDDEN,
                &act,
                q8_refs,
                lw.mlp_dn_q8p,
                lw.dn_lo_q4p,
                if (lw.bo_dn_hi) |*b| b else null,
                self.exe_k4096_m2688,
                NPU_DN_ROWS,
                null,
                null,
                0,
                &y,
            );
            const next_norm: []const f32 = if (l + 1 < N_LAYERS) self.layers[l + 1].in_norm else self.out_norm;
            convAddNormSide1(&y, &coef, lw.fconv_base, &x, next_norm, self.rms_eps, &h);
        }

        if (diag_opt) |dg| {
            for (0..MASK_ROWS) |r| dg.draft_hidden[r] = h[1 + r];
        }

        // 2. Score 7 mask rows (`h[1..8]`) against target LM head (`131072 x 2688`) + project `sel_hidden`
        var q8_mask: [MASK_ROWS]q4.QuantXQ8Ref = undefined;
        for (0..MASK_ROWS) |r| {
            q8_mask[r] = q4.quantizeXQ8(&h[1 + r], q8_q[r][0..HIDDEN], q8_dx[r][0 .. HIDDEN / 32], q8_b[r][0 .. HIDDEN / 32]);
        }

        var sel_hid: [MASK_ROWS][SEL_RANK]f32 = undefined;
        {
            const SelCtx = struct {
                w_pl: []const u8,
                qxs: [MASK_ROWS]q4.QuantXQ8Ref,
                out: *[MASK_ROWS][SEL_RANK]f32,
                fn run(g0: usize, g1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    for (g0..g1) |gi| {
                        const r0 = gi * 4;
                        const v7 = q4.dotQ8Planar4xB(MASK_ROWS, HIDDEN, c.w_pl, SEL_RANK, r0, c.qxs);
                        inline for (0..4) |j| inline for (0..MASK_ROWS) |r| {
                            c.out[r][r0 + j] = v7[j][r];
                        };
                    }
                }
            };
            const sctx = SelCtx{ .w_pl = self.sel_hidden_q8p, .qxs = q8_mask, .out = &sel_hid };
            eng.pool.parallelFor(SEL_RANK / 4, SelCtx.run, @ptrCast(&sctx));
        }

        var top64: [MASK_ROWS]Shortlist64 = @splat(.{});
        const use_q4_coarse = (!exact_lm and eng.lm_head_q4p.len > 0 and eng.lm_q4_topk > 0);
        {
            const n_blks: usize = 32;
            var blk_top: [n_blks][MASK_ROWS]Shortlist64 = @splat(@splat(.{}));
            const LmScanCtx = struct {
                w_q4: []const u8,
                w_q8: []const u8,
                use_q4: bool,
                qxs: [MASK_ROWS]q4.QuantXQ8Ref,
                btop: *[n_blks][MASK_ROWS]Shortlist64,
                fn run(b0: usize, b1: usize, raw: *const anyopaque) void {
                    const c: *const @This() = @ptrCast(@alignCast(raw));
                    const total_groups = VOCAB / 4;
                    const per = (total_groups + n_blks - 1) / n_blks;
                    for (b0..b1) |bi| {
                        const g0 = bi * per;
                        if (g0 >= total_groups) continue;
                        const g1 = @min(g0 + per, total_groups);
                        for (g0..g1) |gi| {
                            const r0 = gi * 4;
                            const v7 = if (c.use_q4)
                                c3.dotQ4Planar4xB(MASK_ROWS, HIDDEN, c.w_q4, VOCAB, r0, c.qxs, false)
                            else
                                q4.dotQ8Planar4xB(MASK_ROWS, HIDDEN, c.w_q8, VOCAB, r0, c.qxs);
                            inline for (0..4) |j| inline for (0..MASK_ROWS) |r| {
                                c.btop[bi][r].push(v7[j][r], @intCast(r0 + j));
                            };
                        }
                    }
                }
            };
            const lctx = LmScanCtx{
                .w_q4 = eng.lm_head_q4p,
                .w_q8 = eng.lm_head_q8p,
                .use_q4 = use_q4_coarse,
                .qxs = q8_mask,
                .btop = &blk_top,
            };
            eng.pool.parallelFor(n_blks, LmScanCtx.run, @ptrCast(&lctx));
            for (0..n_blks) |bi| {
                for (0..MASK_ROWS) |r| top64[r].mergeFrom(&blk_top[bi][r]);
            }
        }

        // Exact Q8 rescoring of Top-64 shortlist -> sorted Top-16
        var cand_ids: [MASK_ROWS][SEL_TOPK]u32 = @splat(@splat(0));
        var cand_vals: [MASK_ROWS][SEL_TOPK]f32 = @splat(@splat(-std.math.inf(f32)));
        for (0..MASK_ROWS) |r| {
            var rescored: [SHORTLIST]ShortCand = top64[r].items;
            if (use_q4_coarse) {
                for (&rescored) |*it| {
                    if (std.math.isFinite(it.val) and it.id < VOCAB) {
                        it.val = c3.dotQ8PlanarRow(HIDDEN, eng.lm_head_q8p, VOCAB, it.id, q8_mask[r]);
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

        if (diag_opt) |dg| {
            for (0..MASK_ROWS) |r| {
                dg.unary_ids[r] = cand_ids[r][0];
                dg.top16_ids[r] = cand_ids[r];
                dg.top16_scores[r] = cand_vals[r];
            }
        }

        var prop = df2.DFlash2Proposal{ .raw_len = want_max };
        self.selectBestChain(pending_tok, want_max, &cand_ids, &cand_vals, &sel_hid, &prop.tokens, &prop.top_probs);
        for (0..want_max) |step| {
            prop.dists[step] = samp.Dist32.fromDeterministic(prop.tokens[step]);
        }

        if (diag_opt) |dg| {
            dg.selector_ids = prop.tokens;
        }

        const fw = if (fixed_w_override >= 0) fixed_w_override else self.fixed_width;
        if (fw >= 0) {
            prop.verify_width = @min(want_max, @as(usize, @intCast(fw)));
        } else {
            const w = df2.chooseWidthAtRate(prop.top_probs[0..want_max], want_max, &st.cal_greedy, &st.costs, pos, st.rate_greedy.rate, true);
            prop.verify_width = if (w == 0) 1 else w;
        }
        return prop;
    }
};

// =============================================================================
// 3. PyTorch BF16 Parity Evaluator (`eval-cascade3-dflash`)
// =============================================================================

fn cosineSlice(a_v: []const f32, b_v: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a_v, b_v) |av, bv| {
        const fa = @as(f64, av);
        const fb = @as(f64, bv);
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    const den = @sqrt(na * nb);
    return if (den > 1e-24) dot / den else 0.0;
}

/// Verify Cascade-3 DFlash2 against PyTorch BF16 reference dump (`ref_parity_meta.json` + `ref_parity.safetensors`).
pub fn runEvalCascade3DflashParity(
    a: std.mem.Allocator,
    freq: i64,
    model_xdna: [*:0]const u8,
    dflash_xdna: [*:0]const u8,
    deliverables_dir: []const u8,
) !void {
    const meta_path = try std.fmt.allocPrint(a, "{s}{c}ref_parity_meta.json", .{ deliverables_dir, hrx.path_sep });
    defer a.free(meta_path);
    const ref_path = try std.fmt.allocPrint(a, "{s}{c}ref_parity.safetensors", .{ deliverables_dir, hrx.path_sep });
    defer a.free(ref_path);

    const meta_bytes = readFileAlloc(a, meta_path) catch |err| {
        printf("[eval-cascade3-dflash] Missing {s} ({s}) — ref_parity files have not landed yet.\n", .{ meta_path, @errorName(err) });
        return err;
    };
    defer a.free(meta_bytes);

    var ref_set = try st_mod.SafetensorsSet.open(a, ref_path);
    defer ref_set.close();

    const eng = try c3.Cascade3Engine.init(a, freq, model_xdna);
    defer eng.deinit();
    const df = try Cascade3DFlash2.init(a, &eng.pool, dflash_xdna, null, 0);
    defer df.deinit();
    try eng.enableDflashTaps(df.target_layers);
    var d_st = try Cascade3DFlash2State.init(a);
    defer d_st.deinit(a);
    var snap = try c3.MambaSnapshot.init(a);
    defer snap.deinit(a);

    const parsed = try std.json.parseFromSlice(std.json.Value, a, meta_bytes, .{});
    defer parsed.deinit();

    const items: []const std.json.Value = switch (parsed.value) {
        .array => |arr| arr.items,
        .object => |obj| blk: {
            if (obj.get("prompts")) |pv| {
                if (pv == .array) break :blk pv.array.items;
            }
            if (obj.get("cases")) |cv| {
                if (cv == .array) break :blk cv.array.items;
            }
            printf("[eval-cascade3-dflash] Unexpected JSON layout in {s}; keys:\n", .{meta_path});
            var it = obj.iterator();
            while (it.next()) |e| printf("  key={s}\n", .{e.key_ptr.*});
            return error.InvalidConfig;
        },
        else => return error.InvalidConfig,
    };

    const readIntVec = struct {
        fn f(alloc: std.mem.Allocator, set: *st_mod.SafetensorsSet, pfx: []const u8, suffix: []const u8) ![]u32 {
            var kbuf: [128]u8 = undefined;
            const k = try std.fmt.bufPrint(&kbuf, "{s}{s}", .{ pfx, suffix });
            const m = try set.getTensorMeta(k);
            const raw = try set.getTensorBytesPinned(m);
            const n = if (m.dtype == .I64) raw.len / 8 else if (m.dtype == .I32) raw.len / 4 else return error.InvalidDtype;
            const out = try alloc.alloc(u32, n);
            if (m.dtype == .I64) {
                const p: [*]align(1) const i64 = @ptrCast(raw.ptr);
                for (0..n) |i| out[i] = @intCast(p[i]);
            } else {
                const p: [*]align(1) const i32 = @ptrCast(raw.ptr);
                for (0..n) |i| out[i] = @intCast(p[i]);
            }
            return out;
        }
    }.f;

    printf("[eval-cascade3-dflash] Evaluating {d} PyTorch BF16 reference prompt(s)...\n", .{items.len});
    var min_iso_cos: f64 = 1.0;
    var tot_unary_eq: usize = 0;
    var tot_sel_eq: usize = 0;
    var tot_draft_slots: usize = 0;

    for (items, 0..) |it, idx| {
        var pfx_buf: [96]u8 = undefined;
        var prefix_str: []const u8 = std.fmt.bufPrint(&pfx_buf, "p{d}.", .{idx}) catch "p0.";
        if (it == .object) {
            if (it.object.get("prefix")) |pv| {
                if (pv == .string) prefix_str = pv.string;
            } else if (it.object.get("tensor_prefix")) |pv| {
                if (pv == .string) prefix_str = pv.string;
            } else if (it.object.get("id")) |iv| {
                if (iv == .string) {
                    var tb_chk: [128]u8 = undefined;
                    const cand = std.fmt.bufPrint(&pfx_buf, "{s}.", .{iv.string}) catch prefix_str;
                    if ((ref_set.getTensorMeta(std.fmt.bufPrint(&tb_chk, "{s}input_ids", .{cand}) catch "") catch null) != null) {
                        prefix_str = cand;
                    }
                }
            }
        }

        const input_ids = try readIntVec(a, &ref_set, prefix_str, "input_ids");
        defer a.free(input_ids);
        var tb: [128]u8 = undefined;
        const tapped_ref = try ref_set.readTensorAsF32Slice(a, try std.fmt.bufPrint(&tb, "{s}tapped_hidden_states", .{prefix_str}), null);
        defer a.free(tapped_ref);
        const hidden_ref = try ref_set.readTensorAsF32Slice(a, try std.fmt.bufPrint(&tb, "{s}draft_hidden_states", .{prefix_str}), null);
        defer a.free(hidden_ref);
        const draft_in = try readIntVec(a, &ref_set, prefix_str, "draft_input_ids");
        defer a.free(draft_in);
        const ref_unary = try readIntVec(a, &ref_set, prefix_str, "proposal_unary_ids");
        defer a.free(ref_unary);
        const ref_sel = try readIntVec(a, &ref_set, prefix_str, "proposal_selector_ids");
        defer a.free(ref_sel);

        const ctx_len = tapped_ref.len / FEAT_DIM;
        const pending_tok = draft_in[0];

        // 1. Isolated drafter parity using exact PyTorch `tapped_hidden_states`
        d_st.resetContext();
        df.injectCommitted(&eng.pool, &d_st, tapped_ref, ctx_len, 0);
        var diag = Cascade3ProposeDiag{};
        _ = try df.propose(eng, &d_st, pending_tok, ctx_len, MASK_ROWS, 7, true, &diag);

        const h_off: usize = if (hidden_ref.len >= BLOCK_SIZE * HIDDEN) 1 else 0;
        const u_off: usize = if (ref_unary.len >= BLOCK_SIZE) 1 else 0;
        const s_off: usize = if (ref_sel.len >= BLOCK_SIZE) 1 else 0;
        var p_min_cos: f64 = 1.0;
        var u_eq: usize = 0;
        var s_eq: usize = 0;
        for (0..MASK_ROWS) |r| {
            const ref_row = hidden_ref[(h_off + r) * HIDDEN ..][0..HIDDEN];
            const c = cosineSlice(&diag.draft_hidden[r], ref_row);
            if (c < p_min_cos) p_min_cos = c;
            if (diag.unary_ids[r] == ref_unary[u_off + r]) u_eq += 1;
            if (diag.selector_ids[r] == ref_sel[s_off + r]) s_eq += 1;
        }
        if (p_min_cos < min_iso_cos) min_iso_cos = p_min_cos;
        tot_unary_eq += u_eq;
        tot_sel_eq += s_eq;
        tot_draft_slots += MASK_ROWS;

        // 2. End-to-end target prefill + tap parity
        eng.resetState();
        d_st.resetContext();
        const e2e_pending = try eng.prefillTokensWithDflash(input_ids[0..ctx_len], df, &d_st);
        const tap_cos = if (ctx_len > 0) blk: {
            const last_t = (ctx_len - 1) % c3.PF_GPU_CHUNK;
            break :blk cosineSlice(eng.dflash_taps[last_t * FEAT_DIM ..][0..FEAT_DIM], tapped_ref[(ctx_len - 1) * FEAT_DIM ..][0..FEAT_DIM]);
        } else 1.0;

        printf("  Prompt[{d}] ({s}) ctx={d} pending={d} (e2e={d}) | tap_cos={d:.6} | draft_hid_min_cos={d:.6} | unary_eq={d}/7 | sel_eq={d}/7\n", .{
            idx, prefix_str, ctx_len, pending_tok, e2e_pending, tap_cos, p_min_cos, u_eq, s_eq,
        });
        if (u_eq < MASK_ROWS or s_eq < MASK_ROWS) {
            printf("    diag: got_u={d},{d},{d},{d},{d},{d},{d} ref_u={d},{d},{d},{d},{d},{d},{d} | got_s={d},{d},{d},{d},{d},{d},{d} ref_s={d},{d},{d},{d},{d},{d},{d}\n", .{
                diag.unary_ids[0], diag.unary_ids[1], diag.unary_ids[2], diag.unary_ids[3], diag.unary_ids[4], diag.unary_ids[5], diag.unary_ids[6],
                ref_unary[u_off + 0], ref_unary[u_off + 1], ref_unary[u_off + 2], ref_unary[u_off + 3], ref_unary[u_off + 4], ref_unary[u_off + 5], ref_unary[u_off + 6],
                diag.selector_ids[0], diag.selector_ids[1], diag.selector_ids[2], diag.selector_ids[3], diag.selector_ids[4], diag.selector_ids[5], diag.selector_ids[6],
                ref_sel[s_off + 0], ref_sel[s_off + 1], ref_sel[s_off + 2], ref_sel[s_off + 3], ref_sel[s_off + 4], ref_sel[s_off + 5], ref_sel[s_off + 6],
            });
        }
    }

    printf("[eval-cascade3-dflash] SUMMARY: draft_hid_min_cos={d:.6} | unary_exact={d}/{d} | selector_exact={d}/{d}\n", .{
        min_iso_cos, tot_unary_eq, tot_draft_slots, tot_sel_eq, tot_draft_slots,
    });
}

// =============================================================================
// 4. Unit Tests
// =============================================================================

test "cascade3_dflash2 dynConvSide0 and convAddNormSide1 finite and residual-preserving" {
    var x: [BLOCK_SIZE][HIDDEN]f32 = undefined;
    var coef: [BLOCK_SIZE][CONV_COEF]f32 = @splat(@splat(0.0));
    var base_k: [4 * HIDDEN]f32 = @splat(0.0);
    for (0..HIDDEN) |i| base_k[i] = 1.0; // side0 current = 1.0
    for (0..HIDDEN) |i| base_k[2 * HIDDEN + i] = 0.5; // side1 current = 0.5
    for (0..BLOCK_SIZE) |r| {
        for (0..HIDDEN) |c| x[r][c] = @floatFromInt(r + 1);
    }

    var hc: [BLOCK_SIZE][HIDDEN]f32 = undefined;
    Cascade3DFlash2.dynConvSide0(&x, &coef, &base_k, &hc);
    for (0..BLOCK_SIZE) |r| {
        try std.testing.expectApproxEqAbs(x[r][0], hc[r][0], 1e-5);
    }

    var x_res = x;
    var norm_w: [HIDDEN]f32 = @splat(1.0);
    var h_out: [BLOCK_SIZE][HIDDEN]f32 = undefined;
    Cascade3DFlash2.convAddNormSide1(&x, &coef, &base_k, &x_res, &norm_w, DEFAULT_RMS_EPS, &h_out);
    for (0..BLOCK_SIZE) |r| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(r + 1)) * 1.5, x_res[r][0], 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), h_out[r][0], 1e-4);
    }
}

test "cascade3_dflash2 Dinkelbach chooseWidthAtRate with Cascade-3 costs" {
    var costs = df2.Dflash2Costs{};
    costs.draft_ms = 24.0;
    costs.one = .{ 0.0, 32.0, 40.0, 47.0, 54.0, 61.0, 68.0, 75.0, 82.0 };
    const cal = df2.Dflash2Calibration.init(false);
    const rt = df2.Dflash2Rate.init(costs);

    const hi_p = [MASK_ROWS]f32{ 0.99, 0.97, 0.95, 0.92, 0.90, 0.88, 0.85 };
    try std.testing.expectEqual(@as(usize, 7), df2.chooseWidthAtRate(&hi_p, MASK_ROWS, &cal, &costs, 128, rt.rate, true));

    const drop_p = [MASK_ROWS]f32{ 0.98, 0.95, 0.05, 0.04, 0.03, 0.02, 0.01 };
    const w_drop = df2.chooseWidthAtRate(&drop_p, MASK_ROWS, &cal, &costs, 128, rt.rate, true);
    try std.testing.expect(w_drop >= 1 and w_drop <= 3);
}
