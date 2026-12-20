//! `ace_lm_npu` — Pure-Zig XDNA 2 NPU + Zen 5 AVX-512 VNNI runtime for
//! `ACE-Music/ACE-Music-V1-Flash` Looped LM (`24` physical -> `32` logical visits, `orthoinj`).

const std = @import("std");
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const q4 = @import("qwen4_ops.zig");
const samp = @import("sampling.zig");
const tok_mod = @import("tokenizer.zig");
const xfmt = @import("xdna_format.zig");
const win = hrx.win;

const V8 = @Vector(8, f32);
const V16 = @Vector(16, f32);

pub const N_PHYS: usize = 24;
pub const N_LOGICAL: usize = 32;
pub const N_GDN: usize = 24;
pub const N_FULL: usize = 8;
pub const HIDDEN: usize = 2048;
pub const FF_DIM: usize = 6144;
pub const GDN_HEADS: usize = 16;
pub const GDN_HD: usize = 128;
pub const GDN_QKV_DIM: usize = 6144;
pub const GDN_Z_DIM: usize = 2048;
pub const GDN_CONV_K: usize = 4;
pub const ATTN_Q_HEADS: usize = 8;
pub const ATTN_KV_HEADS: usize = 2;
pub const ATTN_HD: usize = 256;
pub const ATTN_ROT_DIM: usize = 64; // 0.25 * 256
pub const ATTN_Q_DIM: usize = ATTN_Q_HEADS * ATTN_HD; // 2048
pub const ATTN_KV_DIM: usize = ATTN_KV_HEADS * ATTN_HD; // 512

pub const LOGICAL_LAYOUT = [N_LOGICAL]usize{
    0,  1,  2,  3,  4,  5,  6,  7,
    8,  9,  10, 11, 12, 13, 14, 15,
    8,  9,  10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23,
};

pub const TAP_VISITS = [5]usize{ 1, 6, 23, 26, 29 };

pub const Dual8OrIron = struct {
    is_int4: bool = false,
    hi: []const u8 = &.{},
    lo: []const u8 = &.{},
};

pub const PhysLayer = struct {
    in_norm: []const f32,
    post_norm: []const f32,
    is_full: bool,

    // GDN weights
    gdn_qkvz0: Dual8OrIron = .{},
    gdn_qkvz1: Dual8OrIron = .{},
    gdn_a: []const f32 = &.{},
    gdn_b: []const f32 = &.{},
    gdn_conv: []const f32 = &.{},
    gdn_alog: []const f32 = &.{},
    gdn_dt: []const f32 = &.{},
    gdn_norm: []const f32 = &.{},
    gdn_out_q8p: []const u8 = &.{},

    // Full-Attn weights
    attn_q: Dual8OrIron = .{},
    attn_kv_q8p: []const u8 = &.{},
    attn_o_q8p: []const u8 = &.{},
    q_norm: []const f32 = &.{},
    k_norm: []const f32 = &.{},

    // MLP weights
    mlp_gu: Dual8OrIron = .{},
    mlp_dn0: Dual8OrIron = .{},
    mlp_dn1_q8p: []const u8 = &.{},
};

pub const GdnState = struct {
    h: []f32, // [GDN_HEADS * GDN_HD * GDN_HD] = 262,144 floats (1 MB)
    conv_ring: []f32, // [GDN_QKV_DIM * 3] = 18,432 floats
    conv_pos: usize = 0,

    pub fn init(a: std.mem.Allocator) !GdnState {
        const h = try a.alloc(f32, GDN_HEADS * GDN_HD * GDN_HD);
        errdefer a.free(h);
        @memset(h, 0.0);
        const cr = try a.alloc(f32, GDN_QKV_DIM * 3);
        @memset(cr, 0.0);
        return .{ .h = h, .conv_ring = cr, .conv_pos = 0 };
    }

    pub fn deinit(self: *GdnState, a: std.mem.Allocator) void {
        a.free(self.h);
        a.free(self.conv_ring);
    }

    pub fn reset(self: *GdnState) void {
        @memset(self.h, 0.0);
        @memset(self.conv_ring, 0.0);
        self.conv_pos = 0;
    }

    pub fn copyFrom(self: *GdnState, src: *const GdnState) void {
        @memcpy(self.h, src.h);
        @memcpy(self.conv_ring, src.conv_ring);
        self.conv_pos = src.conv_pos;
    }
};

pub const KvCache = struct {
    k: []u16, // [max_ctx * ATTN_KV_DIM] F16
    v: []u16, // [max_ctx * ATTN_KV_DIM] F16
    max_ctx: usize,
    len: usize = 0,

    pub fn init(a: std.mem.Allocator, max_ctx: usize) !KvCache {
        const k = try a.alloc(u16, max_ctx * ATTN_KV_DIM);
        errdefer a.free(k);
        const v = try a.alloc(u16, max_ctx * ATTN_KV_DIM);
        return .{ .k = k, .v = v, .max_ctx = max_ctx, .len = 0 };
    }

    pub fn deinit(self: *KvCache, a: std.mem.Allocator) void {
        a.free(self.k);
        a.free(self.v);
    }

    pub fn reset(self: *KvCache) void {
        self.len = 0;
    }
};

pub const AceMusicLmEngine = struct {
    a: std.mem.Allocator,
    xf: xfmt.XdnaFile,
    tok: tok_mod.Tokenizer,
    pool: q4.ThreadPool,
    vocab_size: usize,
    music_first: u32,
    music_last: u32,
    eos_id: u32,
    im_end_id: u32,
    use_int4: bool,
    ortho_eps: f32,
    rms_eps: f32,
    rope_theta: f32,
    max_ctx: usize,

    embed_q8p: []const u8,
    norm_f32: []const f32,
    loop_proj_q8p: []const u8,
    loop_scale: []const f32,
    loop_decay: []const f32,
    loop_init_bf16: []align(1) const u16,
    layers: [N_PHYS]PhysLayer,

    gdn_states: [N_GDN]GdnState,
    gdn_snap: [N_GDN]GdnState,
    kv_caches: [N_FULL]KvCache,

    // Scratch buffers for B=1..8 forward
    cur: []f32,
    xnorm: []f32,
    qkvz: []f32,
    gdn_out: []f32,
    attn_q: []f32,
    attn_kv: []f32,
    attn_out: []f32,
    mlp_gu: []f32,
    mlp_dn: []f32,
    loop_write: []f32,
    logits: []f32,
    taps_buf: []f32, // [8 * 5 * HIDDEN]

    // NPU state (optional; null in `cpu` mode)
    npu_ok: bool = false,
    npu_ctx: ?hrx.Context = null,
    mexe_b4: ?hrx.MultiExecutable = null,
    bo_b4: ?hrx.Buffer = null,
    bo_c4_4k: ?hrx.Buffer = null,
    bo_c4_12k: ?hrx.Buffer = null,
    bo_c4_dn0: ?hrx.Buffer = null,
    bo_gdn_qkvz0: [N_PHYS]?hrx.Buffer = @splat(null),
    bo_gdn_qkvz1: [N_PHYS]?hrx.Buffer = @splat(null),
    bo_attn_q: [N_PHYS]?hrx.Buffer = @splat(null),
    bo_mlp_gu: [N_PHYS]?hrx.Buffer = @splat(null),
    bo_mlp_dn0: [N_PHYS]?hrx.Buffer = @splat(null),

    pub fn init(a: std.mem.Allocator, univ_dir_z: [*:0]const u8, xdna_path_z: [*:0]const u8, max_ctx: usize) !*AceMusicLmEngine {
        var xf = try xfmt.XdnaFile.openMmap(a, xdna_path_z);
        errdefer xf.close();

        const vocab_size: usize = @intCast(xf.getU32("vocab_size") orelse 280845);
        const music_first: u32 = xf.getU32("music_token_first") orelse 248078;
        const music_last: u32 = xf.getU32("music_token_last") orelse (music_first + 32767);
        const eos_id: u32 = xf.getU32("eos_token_id") orelse 248044;
        const im_end_id: u32 = xf.getU32("im_end_id") orelse 248046;
        const use_int4: bool = (xf.getU32("quant_int4") orelse 0) != 0;
        const ortho_eps: f32 = xf.getF32("ortho_eps") orelse 1e-6;
        const rms_eps: f32 = xf.getF32("rms_eps") orelse 1e-6;
        const rope_theta: f32 = xf.getF32("rope_theta") orelse 10_000_000.0;

        const vblob = getBytes(&xf, "tok.vocab") orelse return error.MissingTokenizer;
        const mblob = getBytes(&xf, "tok.merges") orelse return error.MissingTokenizer;
        var tok = try tok_mod.Tokenizer.loadFromBlobs(a, 0, eos_id, vblob, mblob);
        errdefer tok.deinit();

        const self = try a.create(AceMusicLmEngine);
        errdefer a.destroy(self);

        self.* = .{
            .a = a,
            .xf = xf,
            .tok = tok,
            .pool = .{},
            .vocab_size = vocab_size,
            .music_first = music_first,
            .music_last = music_last,
            .eos_id = eos_id,
            .im_end_id = im_end_id,
            .use_int4 = use_int4,
            .ortho_eps = ortho_eps,
            .rms_eps = rms_eps,
            .rope_theta = rope_theta,
            .max_ctx = max_ctx,
            .embed_q8p = getBytes(&xf, "embed_tokens.q8p") orelse return error.MissingTensor,
            .norm_f32 = getF32(&xf, "norm.f32") orelse return error.MissingTensor,
            .loop_proj_q8p = getBytes(&xf, "loop.proj.q8p") orelse return error.MissingTensor,
            .loop_scale = getF32(&xf, "loop.scale.f32") orelse return error.MissingTensor,
            .loop_decay = getF32(&xf, "loop.decay.f32") orelse return error.MissingTensor,
            .loop_init_bf16 = @ptrCast(@alignCast(getBytes(&xf, "loop.init_state.bf16") orelse return error.MissingTensor)),
            .layers = undefined,
            .gdn_states = undefined,
            .gdn_snap = undefined,
            .kv_caches = undefined,
            .cur = try a.alloc(f32, 8 * HIDDEN),
            .xnorm = try a.alloc(f32, 8 * HIDDEN),
            .qkvz = try a.alloc(f32, 8 * 8192),
            .gdn_out = try a.alloc(f32, 8 * HIDDEN),
            .attn_q = try a.alloc(f32, 8 * 4096),
            .attn_kv = try a.alloc(f32, 8 * 1024),
            .attn_out = try a.alloc(f32, 8 * HIDDEN),
            .mlp_gu = try a.alloc(f32, 8 * 2 * FF_DIM),
            .mlp_dn = try a.alloc(f32, 8 * HIDDEN),
            .loop_write = try a.alloc(f32, 8 * HIDDEN),
            .logits = try a.alloc(f32, vocab_size),
            .taps_buf = try a.alloc(f32, 8 * 5 * HIDDEN),
            .npu_ok = !std.mem.eql(u8, std.mem.span(univ_dir_z), "cpu"),
        };

        self.pool.init(16);

        var nbuf: [64]u8 = undefined;
        for (0..N_PHYS) |li| {
            const is_full = (li % 4 == 3);
            var pl = PhysLayer{
                .in_norm = getF32(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.in_norm", .{li})) orelse return error.MissingTensor,
                .post_norm = getF32(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.post_norm", .{li})) orelse return error.MissingTensor,
                .is_full = is_full,
            };
            if (!is_full) {
                pl.gdn_qkvz0 = try getDualOrIron(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.gdn_qkvz0", .{li}), use_int4);
                pl.gdn_qkvz1 = try getDualOrIron(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.gdn_qkvz1", .{li}), use_int4);
                pl.gdn_a = getF32(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.gdn_a", .{li})) orelse return error.MissingTensor;
                pl.gdn_b = getF32(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.gdn_b", .{li})) orelse return error.MissingTensor;
                pl.gdn_conv = getF32(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.gdn_conv", .{li})) orelse return error.MissingTensor;
                pl.gdn_alog = getF32(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.gdn_alog", .{li})) orelse return error.MissingTensor;
                pl.gdn_dt = getF32(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.gdn_dt", .{li})) orelse return error.MissingTensor;
                pl.gdn_norm = getF32(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.gdn_norm", .{li})) orelse return error.MissingTensor;
                pl.gdn_out_q8p = getBytes(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.gdn_out.q8p", .{li})) orelse return error.MissingTensor;
            } else {
                pl.attn_q = try getDualOrIron(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.attn_q", .{li}), use_int4);
                pl.attn_kv_q8p = getBytes(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.attn_kv.q8p", .{li})) orelse return error.MissingTensor;
                pl.attn_o_q8p = getBytes(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.attn_o.q8p", .{li})) orelse return error.MissingTensor;
                pl.q_norm = getF32(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.q_norm", .{li})) orelse return error.MissingTensor;
                pl.k_norm = getF32(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.k_norm", .{li})) orelse return error.MissingTensor;
            }
            pl.mlp_gu = try getDualOrIron(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.mlp_gu", .{li}), use_int4);
            pl.mlp_dn0 = try getDualOrIron(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.mlp_dn0", .{li}), use_int4);
            pl.mlp_dn1_q8p = getBytes(&self.xf, try std.fmt.bufPrint(&nbuf, "l{d}.mlp_dn1.q8p", .{li})) orelse return error.MissingTensor;
            self.layers[li] = pl;
        }

        for (0..N_GDN) |i| {
            self.gdn_states[i] = try GdnState.init(a);
            self.gdn_snap[i] = try GdnState.init(a);
        }
        for (0..N_FULL) |i| {
            self.kv_caches[i] = try KvCache.init(a, max_ctx);
        }

        if (self.npu_ok) {
            self.initNpu(univ_dir_z) catch |err| {
                std.debug.print("[ace-lm] NPU init failed ({any}), falling back to Zen 5 CPU\n", .{err});
                self.npu_ok = false;
            };
        }
        return self;
    }

    pub fn deinit(self: *AceMusicLmEngine) void {
        for (0..N_PHYS) |i| {
            if (self.bo_gdn_qkvz0[i]) |*b| b.deinit();
            if (self.bo_gdn_qkvz1[i]) |*b| b.deinit();
            if (self.bo_attn_q[i]) |*b| b.deinit();
            if (self.bo_mlp_gu[i]) |*b| b.deinit();
            if (self.bo_mlp_dn0[i]) |*b| b.deinit();
        }
        if (self.bo_b4) |*b| b.deinit();
        if (self.bo_c4_4k) |*b| b.deinit();
        if (self.bo_c4_12k) |*b| b.deinit();
        if (self.bo_c4_dn0) |*b| b.deinit();
        if (self.mexe_b4) |*m| m.deinit();
        if (self.npu_ctx) |*c| c.deinit();
        self.pool.deinit();
        for (&self.gdn_states) |*s| s.deinit(self.a);
        for (&self.gdn_snap) |*s| s.deinit(self.a);
        for (&self.kv_caches) |*kv| kv.deinit(self.a);
        self.a.free(self.cur);
        self.a.free(self.xnorm);
        self.a.free(self.qkvz);
        self.a.free(self.gdn_out);
        self.a.free(self.attn_q);
        self.a.free(self.attn_kv);
        self.a.free(self.attn_out);
        self.a.free(self.mlp_gu);
        self.a.free(self.mlp_dn);
        self.a.free(self.loop_write);
        self.a.free(self.logits);
        self.a.free(self.taps_buf);
        self.tok.deinit();
        self.xf.close();
        self.a.destroy(self);
    }

    pub fn reset(self: *AceMusicLmEngine) void {
        for (&self.gdn_states) |*s| s.reset();
        for (&self.kv_caches) |*kv| kv.reset();
    }

    pub fn snapshotState(self: *AceMusicLmEngine) void {
        for (0..N_GDN) |i| self.gdn_snap[i].copyFrom(&self.gdn_states[i]);
    }

    pub fn restoreState(self: *AceMusicLmEngine, kv_len: usize) void {
        for (0..N_GDN) |i| self.gdn_states[i].copyFrom(&self.gdn_snap[i]);
        for (&self.kv_caches) |*kv| kv.len = kv_len;
    }

    const B4_SLOT_I32: usize = 4112;
    const C4_SLOT_BF16: usize = 128;

    fn readWinFile(a: std.mem.Allocator, path: [*:0]const u8) ![]u8 {
        const fh = win.CreateFileA(path, win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
        if (@intFromPtr(fh) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
        defer _ = win.CloseHandle(fh);
        var sz: i64 = 0;
        if (win.GetFileSizeEx(fh, &sz) == 0 or sz <= 0) return error.EmptyFile;
        const len: usize = @intCast(sz);
        const buf = try a.alloc(u8, len);
        var off: usize = 0;
        while (off < len) {
            const chunk: win.DWORD = @intCast(@min(len - off, 64 * 1024 * 1024));
            var got: win.DWORD = 0;
            if (win.ReadFile(fh, buf.ptr + off, chunk, &got, null) == 0 or got == 0) return error.IoFailed;
            off += got;
        }
        return buf;
    }

    fn initNpu(self: *AceMusicLmEngine, univ_dir_z: [*:0]const u8) !void {
        if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
        const udir = std.mem.span(univ_dir_z);
        var dll_buf: [512]u8 = @splat(0);
        const dll_path: [*:0]const u8 = if (hrx.getEnvCompat("HRX_DLL", &dll_buf)) |s| blk: {
            dll_buf[s.len] = 0;
            break :blk @ptrCast(&dll_buf);
        } else "hrx.dll";

        self.npu_ctx = try hrx.Context.init(dll_path, 0);
        errdefer {
            self.npu_ctx.?.deinit();
            self.npu_ctx = null;
        }

        var pbuf: [512]u8 = @splat(0);
        const xs = try std.fmt.bufPrint(pbuf[0..511], "{s}{c}universal_int4_b4.xclbin", .{ udir, hrx.path_sep });
        pbuf[xs.len] = 0;
        const xcl = try readWinFile(self.a, @ptrCast(&pbuf));
        defer self.a.free(xcl);

        const txn_names = [3][]const u8{
            "txn_b4_proj_4096x2048.bin",
            "txn_b4_gdn_qkvz.bin",
            "txn_b4_attn_gdn_out.bin",
        };
        const ep_names = [3][*:0]const u8{ "proj_4k", "mlp_gu", "mlp_dn0" };
        var tbufs: [3][]u8 = undefined;
        var specs: [3]hrx.MultiExecutable.EntrySpec = undefined;
        var loaded: usize = 0;
        defer for (0..loaded) |i| self.a.free(tbufs[i]);
        for (0..3) |i| {
            var tp: [512]u8 = @splat(0);
            const ts = try std.fmt.bufPrint(tp[0..511], "{s}{c}{s}", .{ udir, hrx.path_sep, txn_names[i] });
            tp[ts.len] = 0;
            tbufs[i] = try readWinFile(self.a, @ptrCast(&tp));
            specs[i] = .{ .name = ep_names[i], .txn = tbufs[i] };
            loaded += 1;
        }

        self.mexe_b4 = try self.npu_ctx.?.loadMultiExecutable(xcl, &specs);
        self.bo_b4 = try self.npu_ctx.?.allocBuffer(B4_SLOT_I32 * 4);
        self.bo_c4_4k = try self.npu_ctx.?.allocBuffer(((4096 / 8) * C4_SLOT_BF16) * 2);
        self.bo_c4_12k = try self.npu_ctx.?.allocBuffer(((12288 / 8) * C4_SLOT_BF16) * 2);
        self.bo_c4_dn0 = try self.npu_ctx.?.allocBuffer(((2048 / 4) * C4_SLOT_BF16) * 2);

        for (0..N_PHYS) |li| {
            const pl = &self.layers[li];
            if (!pl.is_full) {
                self.bo_gdn_qkvz0[li] = try self.npu_ctx.?.allocBuffer(pl.gdn_qkvz0.hi.len);
                @memcpy(self.bo_gdn_qkvz0[li].?.ptr[0..pl.gdn_qkvz0.hi.len], pl.gdn_qkvz0.hi);
                try self.bo_gdn_qkvz0[li].?.flush();
                self.bo_gdn_qkvz1[li] = try self.npu_ctx.?.allocBuffer(pl.gdn_qkvz1.hi.len);
                @memcpy(self.bo_gdn_qkvz1[li].?.ptr[0..pl.gdn_qkvz1.hi.len], pl.gdn_qkvz1.hi);
                try self.bo_gdn_qkvz1[li].?.flush();
            } else {
                self.bo_attn_q[li] = try self.npu_ctx.?.allocBuffer(pl.attn_q.hi.len);
                @memcpy(self.bo_attn_q[li].?.ptr[0..pl.attn_q.hi.len], pl.attn_q.hi);
                try self.bo_attn_q[li].?.flush();
            }
            self.bo_mlp_gu[li] = try self.npu_ctx.?.allocBuffer(pl.mlp_gu.hi.len);
            @memcpy(self.bo_mlp_gu[li].?.ptr[0..pl.mlp_gu.hi.len], pl.mlp_gu.hi);
            try self.bo_mlp_gu[li].?.flush();
            self.bo_mlp_dn0[li] = try self.npu_ctx.?.allocBuffer(pl.mlp_dn0.hi.len);
            @memcpy(self.bo_mlp_dn0[li].?.ptr[0..pl.mlp_dn0.hi.len], pl.mlp_dn0.hi);
            try self.bo_mlp_dn0[li].?.flush();
        }
        if (comptime hrx.is_supported) {
            if (win.GetStdHandle(win.STD_OUTPUT_HANDLE)) |h| {
                const msg = "[ace-lm] NPU ACTIVE: XDNA 2 universal_int4_b4 (1 shared PDI, 0% GPU)\n";
                var w: win.DWORD = 0;
                _ = win.WriteFile(h, msg.ptr, @intCast(msg.len), &w, null);
            }
        }
    }

    fn npuMatvecB(
        self: *AceMusicLmEngine,
        role: usize,
        bo_a: *hrx.Buffer,
        bo_c: *hrx.Buffer,
        w: Dual8OrIron,
        xs_flat: []const f32,
        x_stride: usize,
        out_flat: []f32,
        out_stride: usize,
        batch: usize,
        M: usize,
        K: usize,
        mi: usize,
    ) void {
        const max_b: usize = if (K == 4096) 2 else 4;
        var t0: usize = 0;
        while (t0 < batch) {
            const sub_b = @min(max_b, batch - t0);
            const b_i32: [*]i32 = @ptrCast(@alignCast(self.bo_b4.?.ptr));
            b_i32[0] = @intCast(K);
            b_i32[1] = @intCast(mi);
            b_i32[2] = @intCast((M / 32) / mi);
            b_i32[3] = @intCast(sub_b);
            for (4..16) |zi| b_i32[zi] = 0;
            const x_u16: [*]u16 = @ptrCast(@alignCast(b_i32 + 16));
            for (0..sub_b) |t| {
                const src = xs_flat[(t0 + t) * x_stride .. (t0 + t) * x_stride + K];
                for (0..K) |k| x_u16[t * K + k] = iron.f32ToBf16(src[k]);
            }
            self.bo_b4.?.flush() catch unreachable;

            const exe = self.mexe_b4.?.entry(role);
            self.npu_ctx.?.recordDispatch(&exe, &.{ bo_a.ref(), self.bo_b4.?.ref(), bo_c.ref() }) catch unreachable;
            if (!w.is_int4) {
                self.npu_ctx.?.flush() catch unreachable;
                for (0..sub_b) |t| {
                    matvecDual8OrIron(&self.pool, .{ .is_int4 = true, .hi = w.lo }, xs_flat[(t0 + t) * x_stride .. (t0 + t) * x_stride + K], out_flat[(t0 + t) * out_stride .. (t0 + t) * out_stride + M], M, K, mi);
                }
            }
            self.npu_ctx.?.synchronize() catch unreachable;
            bo_c.invalidate() catch unreachable;

            const y_u16: [*]const u16 = @ptrCast(@alignCast(bo_c.ptr));
            const n_chunks = M / mi;
            for (0..sub_b) |t| {
                const dst = out_flat[(t0 + t) * out_stride .. (t0 + t) * out_stride + M];
                const t_off = t * 32;
                for (0..n_chunks) |ch| {
                    const base_c = ch * C4_SLOT_BF16 + t_off;
                    for (0..mi) |r| {
                        const v = iron.bf16ToF32(y_u16[base_c + r]);
                        if (w.is_int4) dst[ch * mi + r] = v else dst[ch * mi + r] += v;
                    }
                }
            }
            t0 += sub_b;
        }
    }

    pub fn stepVerifyB(
        self: *AceMusicLmEngine,
        tokens: []const u32,
        pos: usize,
        taps_out: ?[]f32,
        hidden_out: []f32,
    ) void {
        const B = tokens.len;
        for (0..B) |b| self.embedRow(tokens[b], self.cur[b * HIDDEN .. (b + 1) * HIDDEN]);
        var gdn_slot: usize = 0;
        var kv_slot: usize = 0;
        var write_ready = false;

        for (LOGICAL_LAYOUT, 0..) |phys_idx, visit| {
            if (visit == 8 or visit == 16) {
                for (0..B) |b| {
                    const cb = self.cur[b * HIDDEN .. (b + 1) * HIDDEN];
                    const wb = self.loop_write[b * HIDDEN .. (b + 1) * HIDDEN];
                    if (!write_ready) {
                        matvecPlanarQ8Slice(&self.pool, self.loop_proj_q8p, HIDDEN, 0, HIDDEN, cb, wb);
                        for (0..HIDDEN) |i| wb[i] *= self.loop_scale[i];
                    }
                    const p_idx = @min(pos + b, (self.loop_init_bf16.len / HIDDEN) - 1);
                    var dot_rw: f32 = 0.0;
                    var dot_ww: f32 = 0.0;
                    for (0..HIDDEN) |i| {
                        const s = if (visit == 8) iron.bf16ToF32(self.loop_init_bf16[p_idx * HIDDEN + i]) else cb[i];
                        const ret = s * self.loop_decay[i];
                        self.xnorm[i] = ret;
                        dot_rw += ret * wb[i];
                        dot_ww += wb[i] * wb[i];
                    }
                    const coeff = dot_rw / (dot_ww + self.ortho_eps);
                    for (0..HIDDEN) |i| cb[i] = (self.xnorm[i] - coeff * wb[i]) + wb[i];
                }
                write_ready = true;
            }

            const pl = &self.layers[phys_idx];
            for (0..B) |b| q4.rmsNorm(self.xnorm[b * HIDDEN .. (b + 1) * HIDDEN], self.cur[b * HIDDEN .. (b + 1) * HIDDEN], pl.in_norm, self.rms_eps);

            if (!pl.is_full) {
                if (self.npu_ok and self.mexe_b4 != null) {
                    self.npuMatvecB(0, &self.bo_gdn_qkvz0[phys_idx].?, &self.bo_c4_4k.?, pl.gdn_qkvz0, self.xnorm, HIDDEN, self.qkvz, 8192, B, 4096, HIDDEN, 8);
                    self.npuMatvecB(0, &self.bo_gdn_qkvz1[phys_idx].?, &self.bo_c4_4k.?, pl.gdn_qkvz1, self.xnorm, HIDDEN, self.qkvz[4096..], 8192, B, 4096, HIDDEN, 8);
                } else if (B == 4) {
                    matvecDual8OrIronB4(&self.pool, pl.gdn_qkvz0, self.xnorm, HIDDEN, self.qkvz, 8192, 4096, HIDDEN, 8);
                    matvecDual8OrIronB4(&self.pool, pl.gdn_qkvz1, self.xnorm, HIDDEN, self.qkvz[4096..], 8192, 4096, HIDDEN, 8);
                } else {
                    for (0..B) |b| {
                        matvecDual8OrIron(&self.pool, pl.gdn_qkvz0, self.xnorm[b * HIDDEN .. (b + 1) * HIDDEN], self.qkvz[b * 8192 .. b * 8192 + 4096], 4096, HIDDEN, 8);
                        matvecDual8OrIron(&self.pool, pl.gdn_qkvz1, self.xnorm[b * HIDDEN .. (b + 1) * HIDDEN], self.qkvz[b * 8192 + 4096 .. (b + 1) * 8192], 4096, HIDDEN, 8);
                    }
                }
                for (0..B) |b| {
                    runGdnStep(&self.pool, pl, &self.gdn_states[gdn_slot], self.xnorm[b * HIDDEN .. (b + 1) * HIDDEN], self.qkvz[b * 8192 .. (b + 1) * 8192], self.gdn_out[0..HIDDEN]);
                    matvecPlanarQ8Slice(&self.pool, pl.gdn_out_q8p, HIDDEN, 0, HIDDEN, self.gdn_out[0..HIDDEN], self.attn_out[0..HIDDEN]);
                    for (0..HIDDEN) |i| self.cur[b * HIDDEN + i] += self.attn_out[i];
                }
                gdn_slot += 1;
            } else {
                if (self.npu_ok and self.mexe_b4 != null) {
                    self.npuMatvecB(0, &self.bo_attn_q[phys_idx].?, &self.bo_c4_4k.?, pl.attn_q, self.xnorm, HIDDEN, self.attn_q, 4096, B, 4096, HIDDEN, 8);
                } else if (B == 4) {
                    matvecDual8OrIronB4(&self.pool, pl.attn_q, self.xnorm, HIDDEN, self.attn_q, 4096, 4096, HIDDEN, 8);
                } else {
                    for (0..B) |b| matvecDual8OrIron(&self.pool, pl.attn_q, self.xnorm[b * HIDDEN .. (b + 1) * HIDDEN], self.attn_q[b * 4096 .. (b + 1) * 4096], 4096, HIDDEN, 8);
                }
                for (0..B) |b| {
                    matvecPlanarQ8Slice(&self.pool, pl.attn_kv_q8p, 1024, 0, 1024, self.xnorm[b * HIDDEN .. (b + 1) * HIDDEN], self.attn_kv[0..1024]);
                    runFullAttnStep(pl, &self.kv_caches[kv_slot], pos + b, self.attn_q[b * 4096 .. (b + 1) * 4096], self.attn_kv[0..1024], self.gdn_out[0..HIDDEN], self.rms_eps, self.rope_theta);
                    matvecPlanarQ8Slice(&self.pool, pl.attn_o_q8p, HIDDEN, 0, HIDDEN, self.gdn_out[0..HIDDEN], self.attn_out[0..HIDDEN]);
                    for (0..HIDDEN) |i| self.cur[b * HIDDEN + i] += self.attn_out[i];
                }
                kv_slot += 1;
            }

            for (0..B) |b| q4.rmsNorm(self.xnorm[b * HIDDEN .. (b + 1) * HIDDEN], self.cur[b * HIDDEN .. (b + 1) * HIDDEN], pl.post_norm, self.rms_eps);
            if (self.npu_ok and self.mexe_b4 != null) {
                self.npuMatvecB(1, &self.bo_mlp_gu[phys_idx].?, &self.bo_c4_12k.?, pl.mlp_gu, self.xnorm, HIDDEN, self.mlp_gu, 2 * FF_DIM, B, 2 * FF_DIM, HIDDEN, 8);
            } else if (B == 4) {
                matvecDual8OrIronB4(&self.pool, pl.mlp_gu, self.xnorm, HIDDEN, self.mlp_gu, 2 * FF_DIM, 2 * FF_DIM, HIDDEN, 8);
            } else {
                for (0..B) |b| matvecDual8OrIron(&self.pool, pl.mlp_gu, self.xnorm[b * HIDDEN .. (b + 1) * HIDDEN], self.mlp_gu[b * 2 * FF_DIM .. (b + 1) * 2 * FF_DIM], 2 * FF_DIM, HIDDEN, 8);
            }
            for (0..B) |b| {
                const gu_b = self.mlp_gu[b * 2 * FF_DIM .. (b + 1) * 2 * FF_DIM];
                for (0..FF_DIM) |i| {
                    const g = gu_b[i];
                    gu_b[i] = (g / (1.0 + @exp(-g))) * gu_b[FF_DIM + i];
                }
            }
            if (self.npu_ok and self.mexe_b4 != null) {
                self.npuMatvecB(2, &self.bo_mlp_dn0[phys_idx].?, &self.bo_c4_dn0.?, pl.mlp_dn0, self.mlp_gu, 2 * FF_DIM, self.mlp_dn, HIDDEN, B, HIDDEN, 4096, 4);
            } else if (B == 4) {
                matvecDual8OrIronB4(&self.pool, pl.mlp_dn0, self.mlp_gu, 2 * FF_DIM, self.mlp_dn, HIDDEN, HIDDEN, 4096, 4);
            } else {
                for (0..B) |b| matvecDual8OrIron(&self.pool, pl.mlp_dn0, self.mlp_gu[b * 2 * FF_DIM .. b * 2 * FF_DIM + 4096], self.mlp_dn[b * HIDDEN .. (b + 1) * HIDDEN], HIDDEN, 4096, 4);
            }
            for (0..B) |b| {
                matvecPlanarQ8Slice(&self.pool, pl.mlp_dn1_q8p, HIDDEN, 0, HIDDEN, self.mlp_gu[b * 2 * FF_DIM + 4096 .. b * 2 * FF_DIM + 6144], self.attn_out[0..HIDDEN]);
                for (0..HIDDEN) |i| self.cur[b * HIDDEN + i] += self.mlp_dn[b * HIDDEN + i] + self.attn_out[i];
            }

            if (taps_out) |tout| {
                for (TAP_VISITS, 0..) |tv, ti| {
                    if (visit == tv) {
                        for (0..B) |b| @memcpy(tout[(b * 5 + ti) * HIDDEN .. (b * 5 + ti + 1) * HIDDEN], self.cur[b * HIDDEN .. (b + 1) * HIDDEN]);
                    }
                }
            }
        }
        @memcpy(hidden_out[0 .. B * HIDDEN], self.cur[0 .. B * HIDDEN]);
    }

    /// Prefill prompt tokens in B=4 batches (tail < 4 via stepToken) for 4x weight reuse.
    pub fn prefillBatch(self: *AceMusicLmEngine, tokens: []const u32, start_pos: usize, taps_out: ?[]f32) void {
        var i: usize = 0;
        var h_out: [4 * HIDDEN]f32 = undefined;
        var batch_taps: [4 * 5 * HIDDEN]f32 = undefined;
        while (i + 4 <= tokens.len) : (i += 4) {
            const want_taps = (taps_out != null) and (i + 4 == tokens.len);
            self.stepVerifyB(tokens[i .. i + 4], start_pos + i, if (want_taps) &batch_taps else null, &h_out);
            if (want_taps) {
                @memcpy(taps_out.?[0 .. 5 * HIDDEN], batch_taps[3 * 5 * HIDDEN .. 4 * 5 * HIDDEN]);
            }
        }
        while (i < tokens.len) : (i += 1) {
            const want_taps = (taps_out != null) and (i + 1 == tokens.len);
            self.stepToken(tokens[i], start_pos + i, if (want_taps) taps_out else null);
        }
    }

    /// Dequantize one row from `Planar Q8_BF16` (`embed_tokens.q8p`) into `out[0..HIDDEN]`.
    pub fn embedRow(self: *const AceMusicLmEngine, tok_id: u32, out: []f32) void {
        const nb = HIDDEN / 32;
        const row_i8 = self.embed_q8p[@as(usize, tok_id) * HIDDEN .. (@as(usize, tok_id) + 1) * HIDDEN];
        const sc_base: [*]align(1) const u16 = @ptrCast(self.embed_q8p.ptr + self.vocab_size * HIDDEN);
        const row_sc = sc_base[@as(usize, tok_id) * nb .. (@as(usize, tok_id) + 1) * nb];
        for (0..nb) |b| {
            const sc = iron.bf16ToF32(row_sc[b]);
            for (0..32) |j| {
                const qi: i8 = @bitCast(row_i8[b * 32 + j] ^ 0x80);
                out[b * 32 + j] = @as(f32, @floatFromInt(qi)) * sc;
            }
        }
    }

    /// Compute logits for `cur[0..HIDDEN]` using `embed_q8p` (Plan: full vocab; Music: 32,769 rows).
    pub fn computeLogits(self: *AceMusicLmEngine, hidden: []const f32, music_only: bool) void {
        q4.rmsNorm(self.xnorm[0..HIDDEN], hidden, self.norm_f32, self.rms_eps);
        if (!music_only) {
            matvecPlanarQ8Slice(&self.pool, self.embed_q8p, self.vocab_size, 0, self.vocab_size, self.xnorm[0..HIDDEN], self.logits);
            for (self.music_first..self.music_last + 1) |id| self.logits[id] = -std.math.inf(f32);
        } else {
            @memset(self.logits, -std.math.inf(f32));
            const n_music: usize = self.music_last - self.music_first + 1;
            matvecPlanarQ8Slice(&self.pool, self.embed_q8p, self.vocab_size, self.music_first, n_music, self.xnorm[0..HIDDEN], self.logits[self.music_first .. self.music_first + n_music]);
            matvecPlanarQ8Slice(&self.pool, self.embed_q8p, self.vocab_size, self.eos_id, 1, self.xnorm[0..HIDDEN], self.logits[self.eos_id .. self.eos_id + 1]);
        }
    }

    pub fn stepToken(self: *AceMusicLmEngine, tok_id: u32, pos: usize, taps_out: ?[]f32) void {
        if (self.npu_ok and self.mexe_b4 != null) {
            var h_out: [HIDDEN]f32 = undefined;
            self.stepVerifyB(&.{tok_id}, pos, taps_out, &h_out);
            return;
        }
        self.embedRow(tok_id, self.cur[0..HIDDEN]);
        var gdn_slot: usize = 0;
        var kv_slot: usize = 0;
        var write_ready = false;

        for (LOGICAL_LAYOUT, 0..) |phys_idx, visit| {
            if (visit == 8 or visit == 16) {
                if (!write_ready) {
                    matvecPlanarQ8Slice(&self.pool, self.loop_proj_q8p, HIDDEN, 0, HIDDEN, self.cur[0..HIDDEN], self.loop_write[0..HIDDEN]);
                    for (0..HIDDEN) |i| self.loop_write[i] *= self.loop_scale[i];
                    write_ready = true;
                }
                const p_idx = @min(pos, (self.loop_init_bf16.len / HIDDEN) - 1);
                var dot_rw: f32 = 0.0;
                var dot_ww: f32 = 0.0;
                for (0..HIDDEN) |i| {
                    const s = if (visit == 8) iron.bf16ToF32(self.loop_init_bf16[p_idx * HIDDEN + i]) else self.cur[i];
                    const ret = s * self.loop_decay[i];
                    const w = self.loop_write[i];
                    self.xnorm[i] = ret;
                    dot_rw += ret * w;
                    dot_ww += w * w;
                }
                const coeff = dot_rw / (dot_ww + self.ortho_eps);
                for (0..HIDDEN) |i| {
                    self.cur[i] = (self.xnorm[i] - coeff * self.loop_write[i]) + self.loop_write[i];
                }
            }

            const pl = &self.layers[phys_idx];
            q4.rmsNorm(self.xnorm[0..HIDDEN], self.cur[0..HIDDEN], pl.in_norm, self.rms_eps);

            if (!pl.is_full) {
                matvecDual8OrIron(&self.pool, pl.gdn_qkvz0, self.xnorm[0..HIDDEN], self.qkvz[0..4096], 4096, HIDDEN, 8);
                matvecDual8OrIron(&self.pool, pl.gdn_qkvz1, self.xnorm[0..HIDDEN], self.qkvz[4096..8192], 4096, HIDDEN, 8);
                runGdnStep(&self.pool, pl, &self.gdn_states[gdn_slot], self.xnorm[0..HIDDEN], self.qkvz[0..8192], self.gdn_out[0..HIDDEN]);
                matvecPlanarQ8Slice(&self.pool, pl.gdn_out_q8p, HIDDEN, 0, HIDDEN, self.gdn_out[0..HIDDEN], self.attn_out[0..HIDDEN]);
                for (0..HIDDEN) |i| self.cur[i] += self.attn_out[i];
                gdn_slot += 1;
            } else {
                matvecDual8OrIron(&self.pool, pl.attn_q, self.xnorm[0..HIDDEN], self.attn_q[0..4096], 4096, HIDDEN, 8);
                matvecPlanarQ8Slice(&self.pool, pl.attn_kv_q8p, 1024, 0, 1024, self.xnorm[0..HIDDEN], self.attn_kv[0..1024]);
                runFullAttnStep(pl, &self.kv_caches[kv_slot], pos, self.attn_q[0..4096], self.attn_kv[0..1024], self.gdn_out[0..HIDDEN], self.rms_eps, self.rope_theta);
                matvecPlanarQ8Slice(&self.pool, pl.attn_o_q8p, HIDDEN, 0, HIDDEN, self.gdn_out[0..HIDDEN], self.attn_out[0..HIDDEN]);
                for (0..HIDDEN) |i| self.cur[i] += self.attn_out[i];
                kv_slot += 1;
            }

            q4.rmsNorm(self.xnorm[0..HIDDEN], self.cur[0..HIDDEN], pl.post_norm, self.rms_eps);
            matvecDual8OrIron(&self.pool, pl.mlp_gu, self.xnorm[0..HIDDEN], self.mlp_gu[0 .. 2 * FF_DIM], 2 * FF_DIM, HIDDEN, 8);
            for (0..FF_DIM) |i| {
                const g = self.mlp_gu[i];
                const u = self.mlp_gu[FF_DIM + i];
                const sg = g / (1.0 + @exp(-g));
                self.mlp_gu[i] = sg * u;
            }
            matvecDual8OrIron(&self.pool, pl.mlp_dn0, self.mlp_gu[0..4096], self.mlp_dn[0..HIDDEN], HIDDEN, 4096, 4);
            matvecPlanarQ8Slice(&self.pool, pl.mlp_dn1_q8p, HIDDEN, 0, HIDDEN, self.mlp_gu[4096..6144], self.attn_out[0..HIDDEN]);
            for (0..HIDDEN) |i| self.cur[i] += self.mlp_dn[i] + self.attn_out[i];

            if (taps_out) |tout| {
                for (TAP_VISITS, 0..) |tv, ti| {
                    if (visit == tv) @memcpy(tout[ti * HIDDEN .. (ti + 1) * HIDDEN], self.cur[0..HIDDEN]);
                }
            }
        }
    }
};

pub fn matvecPlanarQ8Slice(
    pool: *q4.ThreadPool,
    w_q8p: []const u8,
    total_rows: usize,
    row_start: usize,
    n_rows: usize,
    x: []const f32,
    out: []f32,
) void {
    const K = x.len;
    const nb = K / 32;
    const sc_base: [*]align(1) const u16 = @ptrCast(w_q8p.ptr + total_rows * K);
    if (K == 2048 and n_rows >= 4) {
        var qx_q: [2048]i8 = undefined;
        var qx_dx: [64]f32 = undefined;
        var qx_b8: [64]f32 = undefined;
        const qx = q4.quantizeXQ8(x, &qx_q, &qx_dx, &qx_b8);
        const n4 = n_rows / 4;
        const Ctx4 = struct {
            w: []const u8,
            tot: usize,
            r0_off: usize,
            qx: q4.QuantXQ8Ref,
            out: []f32,
            fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                for (t0..t1) |bi| {
                    const r = bi * 4;
                    const res = q4.dotQ8Planar4xB(1, 2048, c.w, c.tot, c.r0_off + r, .{c.qx});
                    c.out[r + 0] = res[0][0];
                    c.out[r + 1] = res[1][0];
                    c.out[r + 2] = res[2][0];
                    c.out[r + 3] = res[3][0];
                }
            }
        };
        const ctx4 = Ctx4{ .w = w_q8p, .tot = total_rows, .r0_off = row_start, .qx = qx, .out = out };
        if (n4 >= 8) {
            pool.parallelForStep(n4, 4, Ctx4.run, @ptrCast(&ctx4));
        } else {
            Ctx4.run(0, n4, @ptrCast(&ctx4));
        }
        const rem_start = n4 * 4;
        if (rem_start < n_rows) {
            for (rem_start..n_rows) |r| {
                const rr = row_start + r;
                const wr = w_q8p[rr * K .. (rr + 1) * K];
                const sr = sc_base[rr * nb .. (rr + 1) * nb];
                var acc: f32 = 0.0;
                for (0..nb) |b| {
                    const sc = iron.bf16ToF32(sr[b]);
                    var bsum: f32 = 0.0;
                    const base = b * 32;
                    for (0..32) |j| {
                        const qi: i8 = @bitCast(wr[base + j] ^ 0x80);
                        bsum += @as(f32, @floatFromInt(qi)) * x[base + j];
                    }
                    acc += bsum * sc;
                }
                out[r] = acc;
            }
        }
        return;
    }
    const Ctx = struct {
        w: []const u8,
        sc: [*]align(1) const u16,
        x: []const f32,
        out: []f32,
        r0_off: usize,
        K: usize,
        nb: usize,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (t0..t1) |r| {
                const rr = c.r0_off + r;
                const wr = c.w[rr * c.K .. (rr + 1) * c.K];
                const sr = c.sc[rr * c.nb .. (rr + 1) * c.nb];
                var acc: f32 = 0.0;
                for (0..c.nb) |b| {
                    const sc = iron.bf16ToF32(sr[b]);
                    var bsum: f32 = 0.0;
                    const base = b * 32;
                    for (0..32) |j| {
                        const qi: i8 = @bitCast(wr[base + j] ^ 0x80);
                        bsum += @as(f32, @floatFromInt(qi)) * c.x[base + j];
                    }
                    acc += bsum * sc;
                }
                c.out[r] = acc;
            }
        }
    };
    const ctx = Ctx{ .w = w_q8p, .sc = sc_base, .x = x, .out = out, .r0_off = row_start, .K = K, .nb = nb };
    if (n_rows >= 32) {
        pool.parallelForStep(n_rows, 16, Ctx.run, @ptrCast(&ctx));
    } else {
        Ctx.run(0, n_rows, @ptrCast(&ctx));
    }
}

pub fn matvecDual8OrIron(
    pool: *q4.ThreadPool,
    w: Dual8OrIron,
    x: []const f32,
    out: []f32,
    M: usize,
    K: usize,
    mi: usize,
) void {
    var x_qe_buf: [2048]i8 = undefined;
    var x_qo_buf: [2048]i8 = undefined;
    var x_sc_buf: [128]f32 = undefined;
    var x_b8_buf: [128]f32 = undefined;
    const qx = q4.quantizeXIron(x, x_qe_buf[0 .. K / 2], x_qo_buf[0 .. K / 2], x_sc_buf[0 .. K / 32], x_b8_buf[0 .. K / 32]);

    const n_tiles = M / mi;
    const tb = iron.tileBytes(mi, K);
    const Ctx = struct {
        w_hi: []const u8,
        w_lo: []const u8,
        is_int4: bool,
        qxr: q4.QuantXIronRef,
        dst: []f32,
        tb: usize,
        mi_v: usize,
        k_tot: usize,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (t0..t1) |ti| {
                const tile_hi = c.w_hi[ti * c.tb .. (ti + 1) * c.tb];
                if (c.mi_v == 8 and c.k_tot == 2048) {
                    var tout: [1][8]f32 = undefined;
                    q4.ironTileMatvecVnni(1, tile_hi, .{c.qxr}, 8, 2048, &tout);
                    if (!c.is_int4) {
                        const tile_lo = c.w_lo[ti * c.tb .. (ti + 1) * c.tb];
                        var tout_lo: [1][8]f32 = undefined;
                        q4.ironTileMatvecVnni(1, tile_lo, .{c.qxr}, 8, 2048, &tout_lo);
                        for (0..8) |r| tout[0][r] += tout_lo[0][r];
                    }
                    for (0..8) |r| c.dst[ti * 8 + r] = tout[0][r];
                } else if (c.mi_v == 4 and c.k_tot == 4096) {
                    var tout: [1][4]f32 = undefined;
                    q4.ironTileMatvecVnni(1, tile_hi, .{c.qxr}, 4, 4096, &tout);
                    if (!c.is_int4) {
                        const tile_lo = c.w_lo[ti * c.tb .. (ti + 1) * c.tb];
                        var tout_lo: [1][4]f32 = undefined;
                        q4.ironTileMatvecVnni(1, tile_lo, .{c.qxr}, 4, 4096, &tout_lo);
                        for (0..4) |r| tout[0][r] += tout_lo[0][r];
                    }
                    for (0..4) |r| c.dst[ti * 4 + r] = tout[0][r];
                }
            }
        }
    };
    const ctx = Ctx{
        .w_hi = w.hi,
        .w_lo = w.lo,
        .is_int4 = w.is_int4,
        .qxr = qx,
        .dst = out[0..M],
        .tb = tb,
        .mi_v = mi,
        .k_tot = K,
    };
    pool.parallelForStep(n_tiles, 4, Ctx.run, @ptrCast(&ctx));
}

pub fn matvecDual8OrIronB4(
    pool: *q4.ThreadPool,
    w: Dual8OrIron,
    x: []const f32,
    x_stride: usize,
    out: []f32,
    out_stride: usize,
    M: usize,
    K: usize,
    mi: usize,
) void {
    var x_qe_buf: [4][2048]i8 = undefined;
    var x_qo_buf: [4][2048]i8 = undefined;
    var x_sc_buf: [4][128]f32 = undefined;
    var x_b8_buf: [4][128]f32 = undefined;
    var qxs: [4]q4.QuantXIronRef = undefined;
    for (0..4) |b| {
        qxs[b] = q4.quantizeXIron(
            x[b * x_stride .. b * x_stride + K],
            x_qe_buf[b][0 .. K / 2],
            x_qo_buf[b][0 .. K / 2],
            x_sc_buf[b][0 .. K / 32],
            x_b8_buf[b][0 .. K / 32],
        );
    }

    const n_tiles = M / mi;
    const tb = iron.tileBytes(mi, K);
    const Ctx = struct {
        w_hi: []const u8,
        w_lo: []const u8,
        is_int4: bool,
        qxs: [4]q4.QuantXIronRef,
        dst: []f32,
        out_stride: usize,
        tb: usize,
        mi_v: usize,
        k_tot: usize,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (t0..t1) |ti| {
                const tile_hi = c.w_hi[ti * c.tb .. (ti + 1) * c.tb];
                if (c.mi_v == 8 and c.k_tot == 2048) {
                    var tout: [4][8]f32 = undefined;
                    q4.ironTileMatvecVnni(4, tile_hi, c.qxs, 8, 2048, &tout);
                    if (!c.is_int4) {
                        const tile_lo = c.w_lo[ti * c.tb .. (ti + 1) * c.tb];
                        var tout_lo: [4][8]f32 = undefined;
                        q4.ironTileMatvecVnni(4, tile_lo, c.qxs, 8, 2048, &tout_lo);
                        for (0..4) |b| for (0..8) |r| {
                            tout[b][r] += tout_lo[b][r];
                        };
                    }
                    for (0..4) |b| for (0..8) |r| {
                        c.dst[b * c.out_stride + ti * 8 + r] = tout[b][r];
                    };
                } else if (c.mi_v == 4 and c.k_tot == 4096) {
                    var tout: [4][4]f32 = undefined;
                    q4.ironTileMatvecVnni(4, tile_hi, c.qxs, 4, 4096, &tout);
                    if (!c.is_int4) {
                        const tile_lo = c.w_lo[ti * c.tb .. (ti + 1) * c.tb];
                        var tout_lo: [4][4]f32 = undefined;
                        q4.ironTileMatvecVnni(4, tile_lo, c.qxs, 4, 4096, &tout_lo);
                        for (0..4) |b| for (0..4) |r| {
                            tout[b][r] += tout_lo[b][r];
                        };
                    }
                    for (0..4) |b| for (0..4) |r| {
                        c.dst[b * c.out_stride + ti * 4 + r] = tout[b][r];
                    };
                }
            }
        }
    };
    const ctx = Ctx{
        .w_hi = w.hi,
        .w_lo = w.lo,
        .is_int4 = w.is_int4,
        .qxs = qxs,
        .dst = out,
        .out_stride = out_stride,
        .tb = tb,
        .mi_v = mi,
        .k_tot = K,
    };
    pool.parallelForStep(n_tiles, 4, Ctx.run, @ptrCast(&ctx));
}

fn runGdnStep(pool: *q4.ThreadPool, pl: *const PhysLayer, st: *GdnState, xnorm: []const f32, qkvz: []const f32, out: []f32) void {
    // 1. Update conv1d ring & compute SiLU(conv1d(qkv))
    var qkv_conv: [GDN_QKV_DIM]f32 align(64) = undefined;
    const ring_idx = st.conv_pos;
    for (0..GDN_QKV_DIM) |c| {
        const w = pl.gdn_conv[c * 4 .. (c + 1) * 4];
        const r0 = st.conv_ring[c * 3 + ((ring_idx + 0) % 3)];
        const r1 = st.conv_ring[c * 3 + ((ring_idx + 1) % 3)];
        const r2 = st.conv_ring[c * 3 + ((ring_idx + 2) % 3)];
        const cur_v = qkvz[c];
        const sum = r0 * w[0] + r1 * w[1] + r2 * w[2] + cur_v * w[3];
        st.conv_ring[c * 3 + ring_idx] = cur_v;
        qkv_conv[c] = sum / (1.0 + @exp(-sum));
    }
    st.conv_pos = (ring_idx + 1) % 3;

    // 2. a, b gates
    var a_val: [GDN_HEADS]f32 = undefined;
    var b_val: [GDN_HEADS]f32 = undefined;
    for (0..GDN_HEADS) |h| {
        var sa_v: V16 = @splat(0.0);
        var sb_v: V16 = @splat(0.0);
        const ar = pl.gdn_a[h * HIDDEN .. (h + 1) * HIDDEN];
        const br = pl.gdn_b[h * HIDDEN .. (h + 1) * HIDDEN];
        var i: usize = 0;
        while (i < HIDDEN) : (i += 16) {
            const xv: V16 = xnorm[i..][0..16].*;
            sa_v = @mulAdd(V16, @as(V16, ar[i..][0..16].*), xv, sa_v);
            sb_v = @mulAdd(V16, @as(V16, br[i..][0..16].*), xv, sb_v);
        }
        const x_dt = @reduce(.Add, sa_v) + pl.gdn_dt[h];
        const sp = if (x_dt > 20.0) x_dt else @log(1.0 + @exp(x_dt));
        a_val[h] = @exp(-@exp(pl.gdn_alog[h]) * sp);
        b_val[h] = 1.0 / (1.0 + @exp(-@reduce(.Add, sb_v)));
    }

    // 3. Parallel V16 per-head delta rule recurrence + RMSNormGated
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(GDN_HD)));
    const Ctx = struct {
        pl: *const PhysLayer,
        st: *GdnState,
        qkv_conv: *const [GDN_QKV_DIM]f32,
        qkvz: []const f32,
        a_val: *const [GDN_HEADS]f32,
        b_val: *const [GDN_HEADS]f32,
        out: []f32,
        scale: f32,
        fn run(h0: usize, h1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (h0..h1) |h| {
                const q = c.qkv_conv[h * GDN_HD .. (h + 1) * GDN_HD];
                const k = c.qkv_conv[2048 + h * GDN_HD .. 2048 + (h + 1) * GDN_HD];
                const v = c.qkv_conv[4096 + h * GDN_HD .. 4096 + (h + 1) * GDN_HD];
                const z = c.qkvz[6144 + h * GDN_HD .. 6144 + (h + 1) * GDN_HD];

                var qn_v: V16 = @splat(0.0);
                var kn_v: V16 = @splat(0.0);
                var d: usize = 0;
                while (d < GDN_HD) : (d += 16) {
                    const qv: V16 = q[d..][0..16].*;
                    const kv: V16 = k[d..][0..16].*;
                    qn_v = @mulAdd(V16, qv, qv, qn_v);
                    kn_v = @mulAdd(V16, kv, kv, kn_v);
                }
                const iq_v: V16 = @splat(c.scale / @sqrt(@reduce(.Add, qn_v) + 1e-6));
                const ik_v: V16 = @splat(1.0 / @sqrt(@reduce(.Add, kn_v) + 1e-6));

                var qn_buf: [GDN_HD]f32 align(64) = undefined;
                var kn_buf: [GDN_HD]f32 align(64) = undefined;
                d = 0;
                while (d < GDN_HD) : (d += 16) {
                    qn_buf[d..][0..16].* = @as(V16, q[d..][0..16].*) * iq_v;
                    kn_buf[d..][0..16].* = @as(V16, k[d..][0..16].*) * ik_v;
                }

                const H = c.st.h[h * GDN_HD * GDN_HD .. (h + 1) * GDN_HD * GDN_HD];
                const g_v: V16 = @splat(c.a_val[h]);
                const beta = c.b_val[h];

                var o_h: [GDN_HD]f32 align(64) = undefined;
                for (0..GDN_HD) |vi| {
                    const row = H[vi * GDN_HD .. (vi + 1) * GDN_HD];
                    var pred_v: V16 = @splat(0.0);
                    d = 0;
                    while (d < GDN_HD) : (d += 16) {
                        const scaled = @as(V16, row[d..][0..16].*) * g_v;
                        row[d..][0..16].* = scaled;
                        pred_v = @mulAdd(V16, scaled, @as(V16, kn_buf[d..][0..16].*), pred_v);
                    }
                    const delta_v: V16 = @splat((v[vi] - @reduce(.Add, pred_v)) * beta);
                    var o_v: V16 = @splat(0.0);
                    d = 0;
                    while (d < GDN_HD) : (d += 16) {
                        const updated = @mulAdd(V16, delta_v, @as(V16, kn_buf[d..][0..16].*), @as(V16, row[d..][0..16].*));
                        row[d..][0..16].* = updated;
                        o_v = @mulAdd(V16, updated, @as(V16, qn_buf[d..][0..16].*), o_v);
                    }
                    o_h[vi] = @reduce(.Add, o_v);
                }

                var ss_v: V16 = @splat(0.0);
                d = 0;
                while (d < GDN_HD) : (d += 16) {
                    const ov: V16 = o_h[d..][0..16].*;
                    ss_v = @mulAdd(V16, ov, ov, ss_v);
                }
                const inv = 1.0 / @sqrt(@reduce(.Add, ss_v) / @as(f32, @floatFromInt(GDN_HD)) + 1e-6);
                for (0..GDN_HD) |i| {
                    const zv = z[i];
                    const sz = zv / (1.0 + @exp(-zv));
                    c.out[h * GDN_HD + i] = (o_h[i] * inv * c.pl.gdn_norm[i]) * sz;
                }
            }
        }
    };
    const ctx = Ctx{ .pl = pl, .st = st, .qkv_conv = &qkv_conv, .qkvz = qkvz, .a_val = &a_val, .b_val = &b_val, .out = out, .scale = scale };
    pool.parallelForStep(GDN_HEADS, 1, Ctx.run, @ptrCast(&ctx));
}

fn runFullAttnStep(
    pl: *const PhysLayer,
    kv: *KvCache,
    pos: usize,
    q_gate: []const f32,
    kv_in: []const f32,
    out: []f32,
    rms_eps: f32,
    rope_theta: f32,
) void {
    // q_gate is [8, 2, 256] interleaved [Q_h, Gate_h]
    var q_heads: [ATTN_Q_HEADS][ATTN_HD]f32 = undefined;
    for (0..ATTN_Q_HEADS) |h| {
        const q_src = q_gate[h * 2 * ATTN_HD .. h * 2 * ATTN_HD + ATTN_HD];
        q4.rmsNorm(&q_heads[h], q_src, pl.q_norm, rms_eps);
        applyHalfRope(&q_heads[h], pos, ATTN_ROT_DIM, rope_theta);
    }

    var k_heads: [ATTN_KV_HEADS][ATTN_HD]f32 = undefined;
    for (0..ATTN_KV_HEADS) |kh| {
        q4.rmsNorm(&k_heads[kh], kv_in[kh * ATTN_HD .. (kh + 1) * ATTN_HD], pl.k_norm, rms_eps);
        applyHalfRope(&k_heads[kh], pos, ATTN_ROT_DIM, rope_theta);
        for (0..ATTN_HD) |d| {
            kv.k[pos * ATTN_KV_DIM + kh * ATTN_HD + d] = f32ToF16(k_heads[kh][d]);
            kv.v[pos * ATTN_KV_DIM + kh * ATTN_HD + d] = f32ToF16(kv_in[ATTN_KV_DIM + kh * ATTN_HD + d]);
        }
    }
    kv.len = pos + 1;

    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(ATTN_HD)));
    const gqa = ATTN_Q_HEADS / ATTN_KV_HEADS;
    for (0..ATTN_Q_HEADS) |h| {
        const kh = h / gqa;
        var m_i: f32 = -std.math.inf(f32);
        var l_i: f32 = 0.0;
        var acc: [ATTN_HD]f32 = @splat(0.0);
        for (0..kv.len) |t| {
            const k_row = kv.k[t * ATTN_KV_DIM + kh * ATTN_HD .. t * ATTN_KV_DIM + (kh + 1) * ATTN_HD];
            const v_row = kv.v[t * ATTN_KV_DIM + kh * ATTN_HD .. t * ATTN_KV_DIM + (kh + 1) * ATTN_HD];
            var dot: f32 = 0.0;
            for (0..ATTN_HD) |d| dot += q_heads[h][d] * f16ToF32(k_row[d]);
            const s = dot * scale;
            const m_new = @max(m_i, s);
            const alpha = @exp(m_i - m_new);
            const p = @exp(s - m_new);
            l_i = l_i * alpha + p;
            for (0..ATTN_HD) |d| acc[d] = acc[d] * alpha + p * f16ToF32(v_row[d]);
            m_i = m_new;
        }
        const gate_src = q_gate[h * 2 * ATTN_HD + ATTN_HD .. (h + 1) * 2 * ATTN_HD];
        const inv_l = 1.0 / l_i;
        for (0..ATTN_HD) |d| {
            const g = gate_src[d];
            const sig = 1.0 / (1.0 + @exp(-g));
            out[h * ATTN_HD + d] = (acc[d] * inv_l) * sig;
        }
    }
}

pub fn applyHalfRope(vec: []f32, pos: usize, rot_dim: usize, theta: f32) void {
    const half = rot_dim / 2;
    const p_f: f32 = @floatFromInt(pos);
    for (0..half) |i| {
        const freq = p_f / std.math.pow(f32, theta, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(rot_dim)));
        const c = @cos(freq);
        const s = @sin(freq);
        const x0 = vec[i];
        const x1 = vec[half + i];
        vec[i] = x0 * c - x1 * s;
        vec[half + i] = x0 * s + x1 * c;
    }
}

fn getDualOrIron(xf: *const xfmt.XdnaFile, base: []const u8, use_int4: bool) !Dual8OrIron {
    var nbuf: [64]u8 = undefined;
    if (use_int4) {
        const b = getBytes(xf, try std.fmt.bufPrint(&nbuf, "{s}.iron", .{base})) orelse return error.MissingTensor;
        return .{ .is_int4 = true, .hi = b, .lo = &.{} };
    } else {
        const hi = getBytes(xf, try std.fmt.bufPrint(&nbuf, "{s}.hi", .{base})) orelse return error.MissingTensor;
        const lo = getBytes(xf, try std.fmt.bufPrint(&nbuf, "{s}.lo", .{base})) orelse return error.MissingTensor;
        return .{ .is_int4 = false, .hi = hi, .lo = lo };
    }
}

fn getBytes(xf: *const xfmt.XdnaFile, name: []const u8) ?[]const u8 {
    const tv = xf.findTensor(name) orelse return null;
    return tv.data;
}
fn getF32(xf: *const xfmt.XdnaFile, name: []const u8) ?[]const f32 {
    const tv = xf.findTensor(name) orelse return null;
    const fp: [*]const f32 = @ptrCast(@alignCast(tv.data.ptr));
    return fp[0 .. tv.data.len / 4];
}

inline fn f32ToF16(x: f32) u16 { return @bitCast(@as(f16, @floatCast(x))); }

inline fn f16ToF32(u: u16) f32 { return @floatCast(@as(f16, @bitCast(u))); }
