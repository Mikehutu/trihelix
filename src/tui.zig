//! `tui` — TensorFold-Inspired Pure-Zig CLI TUI (`trihelix tui`).
//!
//! Integrates `tui_term.zig` (synchronized diff renderer + Win32/POSIX VT raw mode),
//! `model_hub.zig` (official 8-family catalog, local scanner, `.xdna` inspector, HF/HTTP pull),
//! and `process_mgr.zig` (`ServerManager`, `LogRing`, `probeSummary`).
//!
//! Usage:
//!   trihelix tui [--demo] [--snapshot <path>] [--color auto|truecolor|256|mono]
//!                [--no-alt-screen] [--url <http://...>]

const std = @import("std");
const hrx = @import("hrx.zig");
const model_hub = @import("model_hub.zig");
const process_mgr = @import("process_mgr.zig");
const term = @import("tui_term.zig");

const Palette = term.Palette;

// =============================================================================
// CLI Options & Views
// =============================================================================

pub const TuiOptions = struct {
    demo: bool = false,
    snapshot_path: ?[]const u8 = null,
    color_mode_arg: term.ColorModeArg = .auto,
    alt_screen: bool = true,
    remote_url: ?[]const u8 = null,
};

pub fn parseTuiArgs(args: []const []const u8) !TuiOptions {
    var opts: TuiOptions = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--demo")) {
            opts.demo = true;
        } else if (std.mem.eql(u8, arg, "--no-alt-screen")) {
            opts.alt_screen = false;
        } else if (std.mem.eql(u8, arg, "--snapshot")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            opts.snapshot_path = args[i];
        } else if (std.mem.startsWith(u8, arg, "--snapshot=")) {
            opts.snapshot_path = arg["--snapshot=".len..];
        } else if (std.mem.eql(u8, arg, "--color")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            opts.color_mode_arg = term.parseColorModeArg(args[i]) orelse return error.InvalidColorMode;
        } else if (std.mem.startsWith(u8, arg, "--color=")) {
            opts.color_mode_arg = term.parseColorModeArg(arg["--color=".len..]) orelse return error.InvalidColorMode;
        } else if (std.mem.eql(u8, arg, "--url")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            try model_hub.validateHttpUrl(args[i]);
            opts.remote_url = args[i];
        } else if (std.mem.startsWith(u8, arg, "--url=")) {
            const u = arg["--url=".len..];
            try model_hub.validateHttpUrl(u);
            opts.remote_url = u;
        } else {
            return error.UnknownTuiFlag;
        }
    }
    return opts;
}

pub const View = enum(usize) {
    overview = 0,
    catalog = 1,
    local = 2,
    server = 3,
    logs = 4,

    pub const COUNT: usize = 5;

    pub fn title(self: View) []const u8 {
        return switch (self) {
            .overview => "Overview",
            .catalog => "Catalog & Pull",
            .local => "Local Models",
            .server => "Server & Chat",
            .logs => "Logs & Probe",
        };
    }

    pub fn shortLabel(self: View) []const u8 {
        return switch (self) {
            .overview => "1 Overview",
            .catalog => "2 Catalog",
            .local => "3 Local",
            .server => "4 Server",
            .logs => "5 Logs",
        };
    }

    pub fn fromIndex(idx: usize) View {
        return switch (idx % COUNT) {
            0 => .overview,
            1 => .catalog,
            2 => .local,
            3 => .server,
            4 => .logs,
            else => .overview,
        };
    }
};

// =============================================================================
// Formatting Helpers (Telemetry Honesty & Comma-Grouped Thousands)
// =============================================================================

pub fn formatGroupedU64(buf: []u8, val: u64) []const u8 {
    var digits: [24]u8 = undefined;
    const raw = std.fmt.bufPrint(&digits, "{d}", .{val}) catch return "0";
    var w: std.Io.Writer = .fixed(buf);
    for (raw, 0..) |ch, i| {
        if (i > 0 and (raw.len - i) % 3 == 0) w.writeByte(',') catch {};
        w.writeByte(ch) catch {};
    }
    return w.buffered();
}

pub fn formatMetricInt(buf: []u8, val: ?u64) []const u8 {
    const v = val orelse return "\u{2014}"; // Em-dash for unavailable metric
    return formatGroupedU64(buf, v);
}

pub fn formatMetricTokS(buf: []u8, val: ?f64) []const u8 {
    const v = val orelse return "\u{2014}";
    if (!std.math.isFinite(v) or v < 0.0) return "\u{2014}";
    const rounded: u64 = @intFromFloat(@round(v));
    var gbuf: [32]u8 = undefined;
    const g = formatGroupedU64(&gbuf, rounded);
    return std.fmt.bufPrint(buf, "{s} tok/s", .{g}) catch "\u{2014}";
}

pub fn formatBytesHuman(buf: []u8, bytes: u64) []const u8 {
    if (bytes >= (1 << 30)) {
        const gib = @as(f64, @floatFromInt(bytes)) / @as(f64, 1 << 30);
        return std.fmt.bufPrint(buf, "{d:.2} GiB", .{gib}) catch "?";
    }
    if (bytes >= (1 << 20)) {
        const mib = @as(f64, @floatFromInt(bytes)) / @as(f64, 1 << 20);
        return std.fmt.bufPrint(buf, "{d:.1} MiB", .{mib}) catch "?";
    }
    if (bytes >= 1024) {
        const kib = @as(f64, @floatFromInt(bytes)) / 1024.0;
        return std.fmt.bufPrint(buf, "{d:.1} KiB", .{kib}) catch "?";
    }
    var gbuf: [32]u8 = undefined;
    const g = formatGroupedU64(&gbuf, bytes);
    return std.fmt.bufPrint(buf, "{s} B", .{g}) catch "?";
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

// =============================================================================
// Telemetry, Jobs, & Target-Pinned Confirmation State
// =============================================================================

pub const TelemetrySnapshot = struct {
    source_label: []const u8 = "local",
    decode_tok_s: ?f64 = null,
    prefill_tok_s: ?f64 = null,
    connections: ?u64 = null,
    waiting: ?u64 = null,
    health_ok: ?bool = null,
    health_status: []const u8 = "\u{2014}",
    dflash2: bool = false,
};

pub const ConfirmAction = enum {
    stop_server,
    restart_server,

    pub fn label(self: ConfirmAction) []const u8 {
        return switch (self) {
            .stop_server => "STOP",
            .restart_server => "RESTART",
        };
    }
};

pub const PinnedConfirm = struct {
    action: ConfirmAction,
    target_cmd: [48]u8 = @splat(0),
    target_cmd_len: usize = 0,
    target_model: [128]u8 = @splat(0),
    target_model_len: usize = 0,
    port: u16 = 0,

    pub fn initPinned(action: ConfirmAction, cmd: []const u8, model: []const u8, port: u16) PinnedConfirm {
        var c: PinnedConfirm = .{ .action = action, .port = port };
        const clen = @min(cmd.len, c.target_cmd.len);
        @memcpy(c.target_cmd[0..clen], cmd[0..clen]);
        c.target_cmd_len = clen;
        const mlen = @min(model.len, c.target_model.len);
        @memcpy(c.target_model[0..mlen], model[0..mlen]);
        c.target_model_len = mlen;
        return c;
    }

    pub fn cmdSlice(self: *const PinnedConfirm) []const u8 {
        return self.target_cmd[0..self.target_cmd_len];
    }

    pub fn modelSlice(self: *const PinnedConfirm) []const u8 {
        return self.target_model[0..self.target_model_len];
    }
};

pub const InputMode = enum {
    none,
    search, // '/'
    log_filter, // 'f'
    chat, // 'c' quick chat prompt in Server & Chat view
};

pub const PresetBundle = struct {
    title: []const u8,
    summary: []const u8,
    serve_cmd: []const u8,
    port: u16,
    model_path: []u8,
    aux_path: ?[]u8 = null,
    dflash_path: ?[]u8 = null,
    head_path: ?[]u8 = null,
    dit_path: ?[]u8 = null,
    vae_path: ?[]u8 = null,
    hymt_fast_decode: ?bool = null,
    size_bytes: u64 = 0,

    pub fn deinit(self: *PresetBundle, allocator: std.mem.Allocator) void {
        allocator.free(self.model_path);
        if (self.aux_path) |p| allocator.free(p);
        if (self.dflash_path) |p| allocator.free(p);
        if (self.head_path) |p| allocator.free(p);
        if (self.dit_path) |p| allocator.free(p);
        if (self.vae_path) |p| allocator.free(p);
    }
};

const SERVE_COMMANDS = [_][]const u8{
    "serve",
    "serve-cascade3",
    "serve-lfm3",
    "serve-inkling2",
    "serve-hymt",
    "serve-decision",
    "serve-embed",
    "serve-music",
};

const DownloadSnapshot = struct {
    active: bool = false,
    label: [128]u8 = @splat(0),
    label_len: usize = 0,
    current_file: [128]u8 = @splat(0),
    current_file_len: usize = 0,
    bytes_done: u64 = 0,
    bytes_total: ?u64 = null,
    finished: bool = false,
    ok: bool = false,
    err_buf: [160]u8 = @splat(0),
    err_len: usize = 0,
};

const DownloadState = struct {
    mu: std.Io.Mutex = .init,
    active: bool = false,
    label: [128]u8 = @splat(0),
    label_len: usize = 0,
    current_file: [128]u8 = @splat(0),
    current_file_len: usize = 0,
    bytes_done: u64 = 0,
    bytes_total: ?u64 = null,
    finished: bool = false,
    ok: bool = false,
    err_buf: [160]u8 = @splat(0),
    err_len: usize = 0,
    thread: ?std.Thread = null,
};

const DemoRow = struct {
    name: []const u8,
    kind: model_hub.LocalModelKind,
    size_bytes: u64,
    arch: ?[]const u8,
    n_tensors: ?u32,
    st_model_type: ?[]const u8,
    st_shards: u32,
};

const DEMO_MODELS = [_]DemoRow{
    .{
        .name = "Cascade3-30B-A3B-Q4.xdna",
        .kind = .xdna,
        .size_bytes = 17_179_869_184,
        .arch = "cascade3",
        .n_tensors = 384,
        .st_model_type = null,
        .st_shards = 0,
    },
    .{
        .name = "EmbeddingGemma-2-XDNA2.xdna",
        .kind = .xdna,
        .size_bytes = 644_245_094,
        .arch = "embeddinggemma2",
        .n_tensors = 196,
        .st_model_type = null,
        .st_shards = 0,
    },
    .{
        .name = "nvidia_Nemotron-Labs-Cascade-3-30B-A3B",
        .kind = .safetensors_dir,
        .size_bytes = 60_129_542_144,
        .arch = null,
        .n_tensors = null,
        .st_model_type = "nemotron_h",
        .st_shards = 12,
    },
    .{
        .name = "Qwen4-35B-Engram.gguf",
        .kind = .gguf,
        .size_bytes = 4_294_967_296,
        .arch = null,
        .n_tensors = null,
        .st_model_type = null,
        .st_shards = 0,
    },
};

const DEMO_LOGS = [_][]const u8{
    "[trihelix] Cascade3 NPU hybrid runtime ready (30B-A3B, 384 tensors)",
    "[trihelix] XDNA2 HRX context initialized: 1 device (AIE2P Strix Halo)",
    "[http] listening on http://127.0.0.1:8085 (OpenAI /v1/chat/completions + /health)",
    "[health] 200 OK · decode=142.0 tok/s · prefill=1210.0 tok/s · conn=2 · waiting=0",
    "[runtime] verified Cascade3-30B-A3B-Q4.xdna (384/384 tensors, 4K aligned)",
};

// =============================================================================
// TuiApp State Machine
// =============================================================================

pub const ChatTurn = struct {
    is_user: bool,
    content: []u8,
    metrics: []u8,

    pub fn deinit(self: *ChatTurn, allocator: std.mem.Allocator) void {
        allocator.free(self.content);
        allocator.free(self.metrics);
    }
};

pub const TuiApp = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    opts: TuiOptions,
    color_mode: term.ColorMode,

    models_dir: []u8,
    kernels_dir: ?[]u8,
    kernels_b16_dir: ?[]u8,
    cascade3_npu_dir: ?[]u8,
    probe: process_mgr.ProbeSummary,

    server_mgr: process_mgr.ServerManager,
    dl_state: DownloadState = .{},

    local_models: []model_hub.LocalModelEntry = &.{},
    presets: std.ArrayList(PresetBundle) = .empty,
    preset_idx: usize = 0,
    server_status: ?process_mgr.ServerStatusSnapshot = null,
    server_logs: [][]u8 = &.{},
    telemetry: TelemetrySnapshot = .{},

    // Multi-turn inline chat state (Tab 4 'c' to send, 'C' to clear)
    chat_history: std.ArrayList(ChatTurn) = .empty,
    last_chat_prompt: [128]u8 = @splat(0),
    last_chat_prompt_len: usize = 0,
    last_chat_reply: [768]u8 = @splat(0),
    last_chat_reply_len: usize = 0,
    last_chat_metrics: [160]u8 = @splat(0),
    last_chat_metrics_len: usize = 0,

    // Navigation & selection state
    active_view: View = .overview,
    catalog_idx: usize = 0,
    local_idx: usize = 0,
    server_cmd_idx: usize = 1, // Default serve-cascade3
    log_scroll_from_bottom: usize = 0,
    auto_tail: bool = true,
    polling_paused: bool = false,
    show_help: bool = false,
    should_quit: bool = false,

    // Search & filter state
    input_mode: InputMode = .none,
    input_buf: [512]u8 = @splat(0),
    input_len: usize = 0,
    catalog_filter: [128]u8 = @splat(0),
    catalog_filter_len: usize = 0,
    local_filter: [128]u8 = @splat(0),
    local_filter_len: usize = 0,
    log_filter: [128]u8 = @splat(0),
    log_filter_len: usize = 0,

    // Target-pinned confirmation strip
    confirm: ?PinnedConfirm = null,
    last_server_opts: ?process_mgr.ServerStartOptions = null,
    last_server_model_owned: ?[]u8 = null,
    last_server_aux_owned: ?[]u8 = null,
    last_server_dflash_owned: ?[]u8 = null,
    last_server_head_owned: ?[]u8 = null,
    last_server_dit_owned: ?[]u8 = null,
    last_server_vae_owned: ?[]u8 = null,

    // Status message banner & latest catalog pull status
    status_msg: [192]u8 = @splat(0),
    status_len: usize = 0,
    status_is_err: bool = false,
    last_pull_msg: [192]u8 = @splat(0),
    last_pull_len: usize = 0,
    last_pull_is_err: bool = false,

    // Synthetic demo state (when --demo)
    demo_server_running: bool = true,
    demo_server_cmd: []const u8 = "serve-cascade3",
    demo_server_model: []const u8 = "Cascade3-30B-A3B-Q4.xdna",
    demo_server_port: u16 = 8085,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, opts: TuiOptions, color_mode: term.ColorMode) !TuiApp {
        const mdir = try model_hub.resolveModelsDir(allocator, io);
        errdefer allocator.free(mdir);
        const kdir = try model_hub.discoverKernelsDir(allocator, io, mdir);
        errdefer if (kdir) |k| allocator.free(k);
        const kb16 = try model_hub.discoverKernelsB16Dir(allocator, io, mdir, kdir);
        errdefer if (kb16) |k| allocator.free(k);
        const kc3 = try model_hub.discoverCascade3NpuDir(allocator, io, mdir, kdir);
        errdefer if (kc3) |k| allocator.free(k);

        var app = TuiApp{
            .allocator = allocator,
            .io = io,
            .opts = opts,
            .color_mode = color_mode,
            .models_dir = mdir,
            .kernels_dir = kdir,
            .kernels_b16_dir = kb16,
            .cascade3_npu_dir = kc3,
            .probe = if (opts.demo) demoProbe() else process_mgr.probeSummary(io),
            .server_mgr = process_mgr.ServerManager.init(allocator, io),
        };

        if (opts.demo) {
            app.applyDemoState();
        } else {
            app.refreshAll();
        }
        return app;
    }

    pub fn deinit(self: *TuiApp) void {
        if (self.dl_state.thread) |t| {
            t.join();
            self.dl_state.thread = null;
        }
        // Cleanly stop any server spawned during this TUI session
        self.server_mgr.deinit();

        model_hub.freeLocalModels(self.allocator, self.local_models);
        self.local_models = &.{};
        for (self.presets.items) |*p| p.deinit(self.allocator);
        self.presets.deinit(self.allocator);
        for (self.chat_history.items) |*t| t.deinit(self.allocator);
        self.chat_history.deinit(self.allocator);

        if (self.server_status) |*st| st.deinit(self.allocator);
        self.server_status = null;

        if (self.server_logs.len > 0) process_mgr.LogRing.freeSnapshot(self.allocator, self.server_logs);
        self.server_logs = &.{};

        if (self.last_server_model_owned) |m| self.allocator.free(m);
        if (self.last_server_aux_owned) |m| self.allocator.free(m);
        if (self.last_server_dflash_owned) |m| self.allocator.free(m);
        if (self.last_server_head_owned) |m| self.allocator.free(m);
        if (self.last_server_dit_owned) |m| self.allocator.free(m);
        if (self.last_server_vae_owned) |m| self.allocator.free(m);
        self.allocator.free(self.models_dir);
        if (self.kernels_dir) |k| self.allocator.free(k);
        if (self.kernels_b16_dir) |k| self.allocator.free(k);
        if (self.cascade3_npu_dir) |k| self.allocator.free(k);
    }

    fn demoProbe() process_mgr.ProbeSummary {
        var p = process_mgr.ProbeSummary{
            .npu_ok = true,
            .npu_devices = 1,
            .cpu_threads = 24,
            .os_name = if (comptime hrx.is_windows) "windows" else "linux",
        };
        const abi = "1.4.0";
        @memcpy(p.hrx_abi[0..abi.len], abi);
        p.hrx_abi_len = abi.len;
        return p;
    }

    fn applyDemoState(self: *TuiApp) void {
        self.telemetry = .{
            .source_label = "demo",
            .decode_tok_s = 142.0,
            .prefill_tok_s = 1210.0,
            .connections = 2,
            .waiting = 0, // Real zero renders as '0'
            .health_ok = true,
            .health_status = "ready",
        };
        self.setStatus("Demo mode active (read-only synthetic telemetry)", false);
    }

    pub fn setStatus(self: *TuiApp, msg: []const u8, is_err: bool) void {
        const n = @min(msg.len, self.status_msg.len);
        @memcpy(self.status_msg[0..n], msg[0..n]);
        self.status_len = n;
        self.status_is_err = is_err;
    }

    fn statusSlice(self: *const TuiApp) []const u8 {
        return self.status_msg[0..self.status_len];
    }

    fn setLastPullStatus(self: *TuiApp, msg: []const u8, is_err: bool) void {
        const n = @min(msg.len, self.last_pull_msg.len);
        @memcpy(self.last_pull_msg[0..n], msg[0..n]);
        self.last_pull_len = n;
        self.last_pull_is_err = is_err;
    }

    fn snapshotDownload(self: *const TuiApp) DownloadSnapshot {
        const dl = @constCast(&self.dl_state);
        dl.mu.lockUncancelable(self.io);
        defer dl.mu.unlock(self.io);
        return .{
            .active = dl.active,
            .label = dl.label,
            .label_len = dl.label_len,
            .current_file = dl.current_file,
            .current_file_len = dl.current_file_len,
            .bytes_done = dl.bytes_done,
            .bytes_total = dl.bytes_total,
            .finished = dl.finished,
            .ok = dl.ok,
            .err_buf = dl.err_buf,
            .err_len = dl.err_len,
        };
    }

    fn formatPullProgressLine(buf: []u8, dl: DownloadSnapshot) []const u8 {
        const lbl = if (dl.label_len > 0) dl.label[0..dl.label_len] else "model";
        const file_s = if (dl.current_file_len > 0) dl.current_file[0..dl.current_file_len] else lbl;
        var done_b: [32]u8 = undefined;
        const done_s = formatBytesHuman(&done_b, dl.bytes_done);
        if (dl.bytes_total) |tot| {
            if (tot > 0) {
                var tot_b: [32]u8 = undefined;
                const tot_s = formatBytesHuman(&tot_b, tot);
                const pct: usize = @intCast(@min(@as(u128, 100), (@as(u128, dl.bytes_done) * 100) / @as(u128, tot)));
                const filled: usize = (pct * 10) / 100;
                var bar: [10]u8 = undefined;
                for (0..10) |i| {
                    bar[i] = if (i < filled) '#' else '.';
                }
                return std.fmt.bufPrint(buf, "  [pull] {s} [{s}] {d}% ({s} / {s}) \u{00b7} {s}", .{
                    lbl,
                    bar[0..],
                    pct,
                    done_s,
                    tot_s,
                    file_s,
                }) catch "  [pull] downloading...";
            }
        }
        return std.fmt.bufPrint(buf, "  [pull] {s} [working] {s} \u{00b7} {s}", .{
            lbl,
            done_s,
            file_s,
        }) catch "  [pull] downloading...";
    }

    pub fn refreshAll(self: *TuiApp) void {
        if (self.opts.demo) return;

        // 0. Inspect background catalog pull completion under mutex
        var pull_just_finished = false;
        var pull_ok = false;
        var pull_label_buf: [128]u8 = undefined;
        var pull_label_len: usize = 0;
        var pull_err_buf: [160]u8 = undefined;
        var pull_err_len: usize = 0;
        var join_thread: ?std.Thread = null;
        {
            self.dl_state.mu.lockUncancelable(self.io);
            defer self.dl_state.mu.unlock(self.io);
            if (self.dl_state.finished) {
                pull_just_finished = true;
                pull_ok = self.dl_state.ok;
                pull_label_len = self.dl_state.label_len;
                @memcpy(pull_label_buf[0..pull_label_len], self.dl_state.label[0..pull_label_len]);
                pull_err_len = self.dl_state.err_len;
                @memcpy(pull_err_buf[0..pull_err_len], self.dl_state.err_buf[0..pull_err_len]);
                self.dl_state.finished = false;
                self.dl_state.active = false;
                join_thread = self.dl_state.thread;
                self.dl_state.thread = null;
            }
        }
        if (join_thread) |t| t.join();
        if (pull_just_finished) {
            const lbl = if (pull_label_len > 0) pull_label_buf[0..pull_label_len] else "model";
            var sb: [192]u8 = undefined;
            if (pull_ok) {
                const msg = std.fmt.bufPrint(&sb, "Pull complete: {s}", .{lbl}) catch "Pull complete";
                self.setStatus(msg, false);
                self.setLastPullStatus(msg, false);
            } else {
                const err_txt = if (pull_err_len > 0) pull_err_buf[0..pull_err_len] else "unknown error";
                const msg = std.fmt.bufPrint(&sb, "Pull failed ({s}): {s}", .{ lbl, err_txt }) catch "Pull failed";
                self.setStatus(msg, true);
                self.setLastPullStatus(msg, true);
            }
        }

        // 1. Scan local models & rebuild smart Preset Bundles
        if (model_hub.scanLocalModels(self.allocator, self.io, self.models_dir)) |scanned| {
            model_hub.freeLocalModels(self.allocator, self.local_models);
            self.local_models = scanned;
            if (self.local_models.len > 0 and self.local_idx >= self.local_models.len) {
                self.local_idx = self.local_models.len - 1;
            }
            self.rebuildPresets();
        } else |_| {}

        // 2. Refresh server status & logs
        if (self.server_mgr.getStatus(self.allocator)) |st| {
            if (self.server_status) |*old| old.deinit(self.allocator);
            self.server_status = st;
        } else |_| {}

        if (self.server_mgr.getLogs(self.allocator, 400)) |logs| {
            if (self.server_logs.len > 0) process_mgr.LogRing.freeSnapshot(self.allocator, self.server_logs);
            self.server_logs = logs;
        } else |_| {}

        // 4. Refresh telemetry (either remote --url or local managed server /health)
        if (self.opts.remote_url) |rurl| {
            self.pollRemoteHealth(rurl);
        } else if (self.server_status) |st| {
            if (st.state == .ready or st.state == .degraded) {
                if (st.health_body) |body| {
                    self.parseHealthTelemetry("local /health", st.health_ok, body);
                } else {
                    self.telemetry = .{
                        .source_label = "local /health",
                        .health_ok = st.health_ok,
                        .health_status = st.state.label(),
                    };
                }
            } else {
                self.telemetry = .{
                    .source_label = "local",
                    .health_ok = null,
                    .health_status = st.state.label(),
                };
            }
        }
    }

    fn pollRemoteHealth(self: *TuiApp, base_url: []const u8) void {
        var trimmed = std.mem.trimEnd(u8, base_url, "/");
        if (std.mem.endsWith(u8, trimmed, "/v1")) {
            trimmed = trimmed[0 .. trimmed.len - 3];
        }
        const health_url = if (std.mem.endsWith(u8, trimmed, "/health"))
            self.allocator.dupe(u8, trimmed) catch return
        else
            std.fmt.allocPrint(self.allocator, "{s}/health", .{trimmed}) catch return;
        defer self.allocator.free(health_url);

        var client: std.http.Client = .{ .allocator = self.allocator, .io = self.io };
        defer client.deinit();
        var aw: std.Io.Writer.Allocating = .init(self.allocator);
        defer aw.deinit();

        const res = client.fetch(.{
            .location = .{ .url = health_url },
            .method = .GET,
            .keep_alive = false,
            .redirect_behavior = .not_allowed,
            .response_writer = &aw.writer,
        }) catch {
            self.telemetry = .{
                .source_label = "remote /health",
                .health_ok = false,
                .health_status = "unreachable",
            };
            return;
        };
        if (res.status != .ok) {
            self.telemetry = .{
                .source_label = "remote /health",
                .health_ok = false,
                .health_status = "error",
            };
            return;
        }
        const body = aw.written();
        self.parseHealthTelemetry("remote /health", true, body[0..@min(body.len, 65536)]);
    }

    pub fn parseHealthTelemetry(self: *TuiApp, source: []const u8, ok: bool, json_body: []const u8) void {
        var snap = TelemetrySnapshot{
            .source_label = source,
            .health_ok = ok,
            .health_status = if (ok) "ok" else "degraded",
        };
        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, json_body, .{ .ignore_unknown_fields = true }) catch {
            self.telemetry = snap;
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            self.telemetry = snap;
            return;
        }
        const root = parsed.value.object;
        if (root.get("status")) |sv| {
            if (sv == .string and std.mem.eql(u8, sv.string, "ok")) {
                snap.health_status = "ok";
            }
        }
        const live_obj: ?std.json.ObjectMap = if (root.get("live")) |lv| (if (lv == .object) lv.object else null) else null;
        const src = live_obj orelse root;
        snap.decode_tok_s = jsonNonNegFloat(src.get("decode_tokens_per_second")) orelse jsonNonNegFloat(src.get("decode_tok_s"));
        snap.prefill_tok_s = jsonNonNegFloat(src.get("prefill_tokens_per_second")) orelse jsonNonNegFloat(src.get("prefill_tok_s"));
        snap.connections = jsonNonNegInt(src.get("connections"));
        snap.waiting = jsonNonNegInt(src.get("waiting"));
        if (root.get("dflash2")) |dv| {
            if (dv == .bool) snap.dflash2 = dv.bool;
        }
        self.telemetry = snap;
    }

    fn isSidecarEntry(lm: model_hub.LocalModelEntry) bool {
        const arch = lm.xdna_arch orelse "";
        if (containsIgnoreCase(arch, "engram") or containsIgnoreCase(arch, "dflash") or containsIgnoreCase(arch, "mtp_overlay")) return true;
        if (containsIgnoreCase(arch, "ace_dit") or containsIgnoreCase(arch, "ace_ear_vae") or containsIgnoreCase(arch, "dspark")) return true;
        if (containsIgnoreCase(lm.name, "engram") or containsIgnoreCase(lm.name, "dflash") or containsIgnoreCase(lm.name, "mtp-v1")) return true;
        if (containsIgnoreCase(lm.name, "ace-dit") or containsIgnoreCase(lm.name, "ace-vae") or containsIgnoreCase(lm.name, "ace-dspark")) return true;
        return false;
    }

    fn findModelContaining(self: *const TuiApp, needle: []const u8) ?model_hub.LocalModelEntry {
        for (self.local_models) |lm| {
            if (lm.kind != .xdna) continue;
            const arch = lm.xdna_arch orelse "";
            if (containsIgnoreCase(lm.name, needle) or containsIgnoreCase(arch, needle)) return lm;
        }
        return null;
    }

    fn rebuildPresets(self: *TuiApp) void {
        for (self.presets.items) |*p| p.deinit(self.allocator);
        self.presets.clearRetainingCapacity();
        const a = self.allocator;

        // 1. ACE Music Studio (auto-bundled; Dual8 uses fast Zen 5 AVX-512 LM + Vulkan DiT/VAE)
        const ace_lm = self.findModelContaining("ace-lm-dual8") orelse self.findModelContaining("ace_music_lm") orelse self.findModelContaining("ace-lm");
        if (ace_lm) |lm| {
            const is_dual8 = containsIgnoreCase(lm.name, "dual8");
            const dspark = if (!is_dual8) self.findModelContaining("dspark") else null;
            const dit = self.findModelContaining("ace-dit") orelse self.findModelContaining("ace_dit");
            const vae = self.findModelContaining("ace-vae") orelse self.findModelContaining("ace_ear_vae");
            if (dit != null and vae != null) {
                var sz = lm.size_bytes + dit.?.size_bytes + vae.?.size_bytes;
                if (dspark) |d| sz += d.size_bytes;
                const p = PresetBundle{
                    .title = "ACE Music Studio",
                    .summary = if (is_dual8) "Zen 5 LM + Vulkan DiT/VAE (fast, 0% NPU contention) \u{00b7} :9999" else if (dspark != null) "4/4 stages bundled (LM + DSpark + DiT + VAE) \u{00b7} :9999" else "3 stages bundled (LM + DiT + VAE) \u{00b7} :9999",
                    .serve_cmd = "serve-music",
                    .port = 9999,
                    .model_path = a.dupe(u8, lm.path) catch return,
                    .aux_path = if (dspark) |d| (a.dupe(u8, d.path) catch null) else (a.dupe(u8, "none") catch null),
                    .dit_path = a.dupe(u8, dit.?.path) catch null,
                    .vae_path = a.dupe(u8, vae.?.path) catch null,
                    .size_bytes = sz,
                };
                self.presets.append(a, p) catch {};
            }
        }

        // 2. Nemotron Cascade-3 (30B)
        if (self.findModelContaining("nemotron_h_cascade3") orelse self.findModelContaining("cascade-3")) |c3| {
            const p = PresetBundle{
                .title = "Nemotron Cascade-3 (30B)",
                .summary = "Reasoning & Long-Context Chat (12T Zen 5 + Vulkan prefill) \u{00b7} :9999",
                .serve_cmd = "serve-cascade3",
                .port = 9999,
                .model_path = a.dupe(u8, c3.path) catch return,
                .size_bytes = c3.size_bytes,
            };
            self.presets.append(a, p) catch {};
        }

        // 3. Qwen4 35B + DFlash2 (Hutubro-K8 preferred) + Engram Q4/Q8
        if (self.findModelContaining("qwen4exp") orelse self.findModelContaining("qwen4-35b-a3b-v")) |q4| {
            const df = self.findModelContaining("qwen4-dflash2-hutubro-k8") orelse self.findModelContaining("qwen4-dflash2.xdna") orelse self.findModelContaining("qwen4_dflash2");
            const eng = self.findModelContaining("engram-q4.xdna") orelse self.findModelContaining("engram-q8.xdna");
            const p = PresetBundle{
                .title = "Qwen4 35B",
                .summary = if (df != null and eng != null) "Flagship Chat \u{00b7} DFlash2 + Engram linked \u{00b7} :9999" else if (df != null) "Flagship Chat \u{00b7} DFlash2 linked \u{00b7} :9999" else if (eng != null) "Flagship Chat \u{00b7} Engram linked \u{00b7} :9999" else "Flagship Coding & Chat \u{00b7} :9999",
                .serve_cmd = "serve",
                .port = 9999,
                .model_path = a.dupe(u8, q4.path) catch return,
                .aux_path = if (eng) |e| (a.dupe(u8, e.path) catch null) else (a.dupe(u8, "none") catch null),
                .dflash_path = if (df) |d| (a.dupe(u8, d.path) catch null) else null,
                .size_bytes = q4.size_bytes + (if (df) |d| d.size_bytes else 0) + (if (eng) |e| e.size_bytes else 0),
            };
            self.presets.append(a, p) catch {};
        }

        // 4. Inkling-2-Mini, Hy-MT3, EmbeddingGemma-2, Classifiers
        for (self.local_models) |lm| {
            if (lm.kind != .xdna or isSidecarEntry(lm)) continue;
            const arch = lm.xdna_arch orelse "";
            if (std.mem.eql(u8, arch, "lfm3") or (containsIgnoreCase(lm.name, "lfm3") and !containsIgnoreCase(lm.name, "dflash"))) {
                const df = self.findModelContaining("lfm3-1.7b-dflash2") orelse self.findModelContaining("lfm3_dflash2");
                const p = PresetBundle{
                    .title = "LFM3-1.7B",
                    .summary = if (df != null) "Hybrid ShortConv \u{00b7} DFlash2 N=15 \u{00b7} :9999" else "Hybrid ShortConv Chat \u{00b7} :9999",
                    .serve_cmd = "serve-lfm3",
                    .port = 9999,
                    .model_path = a.dupe(u8, lm.path) catch continue,
                    .aux_path = if (df) |d| (a.dupe(u8, d.path) catch null) else (a.dupe(u8, "none") catch null),
                    .dflash_path = if (df) |d| (a.dupe(u8, d.path) catch null) else null,
                    .size_bytes = lm.size_bytes + (if (df) |d| d.size_bytes else 0),
                };
                self.presets.append(a, p) catch {};
            } else if (containsIgnoreCase(arch, "inkling") or containsIgnoreCase(lm.name, "inkling")) {
                const df = self.findModelContaining("inkling2-dflash") orelse self.findModelContaining("inkling_dflash");
                const p = PresetBundle{
                    .title = "Inkling-2 Mini",
                    .summary = if (df != null) "Looped Transformer \u{00b7} DFlash2 linked \u{00b7} :9999" else "Looped Transformer Chat \u{00b7} :9999",
                    .serve_cmd = "serve-inkling2",
                    .port = 9999,
                    .model_path = a.dupe(u8, lm.path) catch continue,
                    .aux_path = if (df) |d| (a.dupe(u8, d.path) catch null) else (a.dupe(u8, "none") catch null),
                    .size_bytes = lm.size_bytes + (if (df) |d| d.size_bytes else 0),
                };
                self.presets.append(a, p) catch {};
            } else if (containsIgnoreCase(arch, "hunyuan") or containsIgnoreCase(lm.name, "hy-mt")) {
                const p = PresetBundle{
                    .title = "Hy-MT3 Translator (1.8B)",
                    .summary = "Offline Translator (B=16 NPU + Zen 5 Fast) \u{00b7} :9999",
                    .serve_cmd = "serve-hymt",
                    .port = 9999,
                    .model_path = a.dupe(u8, lm.path) catch continue,
                    .hymt_fast_decode = true,
                    .size_bytes = lm.size_bytes,
                };
                self.presets.append(a, p) catch {};
            } else if (containsIgnoreCase(arch, "embed") or containsIgnoreCase(lm.name, "embed")) {
                const p = PresetBundle{
                    .title = "EmbeddingGemma-2",
                    .summary = "Local 768-d Search Embeddings \u{00b7} :9999",
                    .serve_cmd = "serve-embed",
                    .port = 9999,
                    .model_path = a.dupe(u8, lm.path) catch continue,
                    .size_bytes = lm.size_bytes,
                };
                self.presets.append(a, p) catch {};
            } else if (containsIgnoreCase(arch, "clef") or containsIgnoreCase(arch, "kev") or containsIgnoreCase(arch, "decision")) {
                const is_clef = containsIgnoreCase(lm.name, "clef") or containsIgnoreCase(arch, "clef");
                const is_kev = containsIgnoreCase(lm.name, "kev") or containsIgnoreCase(arch, "kev");
                const dir = std.fs.path.dirname(lm.path) orelse ".";
                const cand_head: ?[]u8 = if (is_clef)
                    (std.fs.path.join(a, &.{ dir, "hl_clef_latest.chead" }) catch null)
                else if (is_kev)
                    (std.fs.path.join(a, &.{ dir, "hl_kev_v1.khead" }) catch null)
                else
                    null;
                const head_opt: ?[]u8 = if (cand_head) |ch| blk: {
                    if (std.Io.Dir.cwd().statFile(self.io, ch, .{})) |_| {
                        break :blk ch;
                    } else |_| {
                        a.free(ch);
                        break :blk null;
                    }
                } else null;
                const p = PresetBundle{
                    .title = if (is_clef) "Clef-Flash Classifier" else if (is_kev) "Kev-4B Classifier" else "Nemotron Decision (8B)",
                    .summary = "Single-Pass Decision Classifier (B=16 NPU) \u{00b7} :9999",
                    .serve_cmd = "serve-decision",
                    .port = 9999,
                    .model_path = a.dupe(u8, lm.path) catch continue,
                    .head_path = head_opt,
                    .size_bytes = lm.size_bytes,
                };
                self.presets.append(a, p) catch {};
            }
        }

        if (self.presets.items.len > 0 and self.preset_idx >= self.presets.items.len) {
            self.preset_idx = self.presets.items.len - 1;
        }
    }

    fn jsonNonNegFloat(val_opt: ?std.json.Value) ?f64 {
        const v = val_opt orelse return null;
        const f: f64 = switch (v) {
            .float => |x| x,
            .integer => |i| @floatFromInt(i),
            else => return null,
        };
        if (!std.math.isFinite(f) or f < 0.0) return null;
        return f;
    }

    fn jsonNonNegInt(val_opt: ?std.json.Value) ?u64 {
        const v = val_opt orelse return null;
        return switch (v) {
            .integer => |i| if (i >= 0) @intCast(i) else null,
            .float => |f| if (std.math.isFinite(f) and f >= 0.0) @intFromFloat(f) else null,
            else => null,
        };
    }

    // =========================================================================
    // Filtered Row Helpers
    // =========================================================================

    fn catalogMatchIndices(self: *const TuiApp, out: *[model_hub.OFFICIAL_CATALOG.len]usize) usize {
        const filt = self.catalog_filter[0..self.catalog_filter_len];
        var n: usize = 0;
        for (model_hub.OFFICIAL_CATALOG, 0..) |entry, i| {
            if (containsIgnoreCase(entry.name, filt) or
                containsIgnoreCase(entry.id, filt) or
                containsIgnoreCase(entry.family, filt) or
                containsIgnoreCase(entry.serve_cmd, filt))
            {
                out[n] = i;
                n += 1;
            }
        }
        return n;
    }

    fn localRowCount(self: *const TuiApp) usize {
        const filt = self.local_filter[0..self.local_filter_len];
        var n: usize = 0;
        if (self.opts.demo) {
            for (DEMO_MODELS) |dm| {
                if (containsIgnoreCase(dm.name, filt) or containsIgnoreCase(dm.kind.label(), filt)) n += 1;
            }
            return n;
        }
        for (self.local_models) |lm| {
            if (containsIgnoreCase(lm.name, filt) or containsIgnoreCase(lm.kind.label(), filt)) n += 1;
        }
        return n;
    }

    fn filteredLocalIndex(self: *const TuiApp, vis_idx: usize) ?usize {
        const filt = self.local_filter[0..self.local_filter_len];
        var seen: usize = 0;
        if (self.opts.demo) {
            for (DEMO_MODELS, 0..) |dm, i| {
                if (containsIgnoreCase(dm.name, filt) or containsIgnoreCase(dm.kind.label(), filt)) {
                    if (seen == vis_idx) return i;
                    seen += 1;
                }
            }
            return null;
        }
        for (self.local_models, 0..) |lm, i| {
            if (containsIgnoreCase(lm.name, filt) or containsIgnoreCase(lm.kind.label(), filt)) {
                if (seen == vis_idx) return i;
                seen += 1;
            }
        }
        return null;
    }

    fn activeServerInfo(self: *const TuiApp) struct {
        running: bool,
        cmd: []const u8,
        model: []const u8,
        port: u16,
        state_label: []const u8,
        pid: ?u64,
    } {
        if (self.opts.demo) {
            return .{
                .running = self.demo_server_running,
                .cmd = self.demo_server_cmd,
                .model = self.demo_server_model,
                .port = self.demo_server_port,
                .state_label = if (self.demo_server_running) "ready" else "stopped",
                .pid = if (self.demo_server_running) 4210 else null,
            };
        }
        if (self.opts.remote_url) |u| {
            return .{
                .running = (self.telemetry.health_ok == true),
                .cmd = "remote",
                .model = u,
                .port = 0,
                .state_label = self.telemetry.health_status,
                .pid = null,
            };
        }
        if (self.server_status) |st| {
            const active = (st.state == .starting or st.state == .ready or st.state == .degraded);
            return .{
                .running = active,
                .cmd = st.serve_cmd orelse "\u{2014}",
                .model = if (st.model_path) |p| std.fs.path.basename(p) else "\u{2014}",
                .port = st.port,
                .state_label = st.state.label(),
                .pid = st.pid,
            };
        }
        return .{
            .running = false,
            .cmd = "\u{2014}",
            .model = "\u{2014}",
            .port = 0,
            .state_label = "stopped",
            .pid = null,
        };
    }

    // =========================================================================
    // Key Event Handling (TensorFold Keybindings & Layered Esc)
    // =========================================================================

    pub fn handleKey(self: *TuiApp, key: term.Key) void {
        if (key == .ctrl_c or key == .eof) {
            self.should_quit = true;
            return;
        }

        // 1. Help overlay intercepts keys
        if (self.show_help) {
            switch (key) {
                .esc, .enter => self.show_help = false,
                .char => |cp| {
                    if (cp == '?' or cp == 'q') self.show_help = false;
                },
                else => {},
            }
            return;
        }

        // 2. Target-pinned confirmation strip intercepts keys (selection moves do NOT retarget!)
        if (self.confirm) |pin| {
            switch (key) {
                .esc => {
                    self.confirm = null;
                    self.setStatus("Cancelled.", false);
                },
                .enter => self.executePinnedConfirm(pin),
                .char => |cp| {
                    if (cp == 'y' or cp == 'Y') {
                        self.executePinnedConfirm(pin);
                    } else if (cp == 'n' or cp == 'N') {
                        self.confirm = null;
                        self.setStatus("Cancelled.", false);
                    } else if (cp == 'q') {
                        self.should_quit = true;
                    }
                },
                else => {},
            }
            return;
        }

        // 3. Inline text input ('/' search or 'f' log filter)
        if (self.input_mode != .none) {
            self.handleInlineInputKey(key);
            return;
        }

        // 4. Normal global & view keys
        switch (key) {
            .resize => {},
            .tab => {
                self.active_view = View.fromIndex(@intFromEnum(self.active_view) + 1);
            },
            .backtab => {
                self.active_view = View.fromIndex(@intFromEnum(self.active_view) + View.COUNT - 1);
            },
            .up => self.moveSelection(-1),
            .down => self.moveSelection(1),
            .page_up => {
                self.auto_tail = false;
                self.log_scroll_from_bottom +|= 10;
            },
            .page_down => {
                if (self.log_scroll_from_bottom <= 10) {
                    self.log_scroll_from_bottom = 0;
                    self.auto_tail = true;
                } else {
                    self.log_scroll_from_bottom -= 10;
                }
            },
            .end => {
                self.log_scroll_from_bottom = 0;
                self.auto_tail = true;
            },
            .enter => self.triggerPrimaryAction(),
            .esc => self.handleLayeredEsc(),
            .char => |cp| switch (cp) {
                'q' => self.should_quit = true,
                '?' => self.show_help = true,
                '1' => self.active_view = .overview,
                '2' => self.active_view = .catalog,
                '3' => self.active_view = .local,
                '4' => self.active_view = .server,
                '5' => self.active_view = .logs,
                'j' => self.moveSelection(1),
                'k' => self.moveSelection(-1),
                's' => self.triggerPrimaryAction(),
                'c' => self.beginInput(.chat),
                'C' => self.clearChatHistory(),
                'x' => self.requestServerConfirm(.stop_server),
                'r' => self.requestServerConfirm(.restart_server),
                '/' => self.beginInput(.search),
                'f' => self.beginInput(.log_filter),
                ' ' => {
                    self.polling_paused = !self.polling_paused;
                    self.setStatus(
                        if (self.polling_paused) "Telemetry polling paused (Space to resume)" else "Telemetry polling resumed",
                        false,
                    );
                },
                else => {},
            },
            else => {},
        }
    }

    fn handleLayeredEsc(self: *TuiApp) void {
        if (self.active_view == .catalog and self.catalog_filter_len > 0) {
            self.catalog_filter_len = 0;
            self.catalog_idx = 0;
            self.setStatus("Cleared catalog filter", false);
            return;
        }
        if (self.active_view == .local and self.local_filter_len > 0) {
            self.local_filter_len = 0;
            self.local_idx = 0;
            self.setStatus("Cleared local model filter", false);
            return;
        }
        if (self.active_view == .logs and self.log_filter_len > 0) {
            self.log_filter_len = 0;
            self.log_scroll_from_bottom = 0;
            self.auto_tail = true;
            self.setStatus("Cleared log filter", false);
            return;
        }
        if (self.active_view != .overview) {
            self.active_view = .overview;
        }
    }

    fn beginInput(self: *TuiApp, mode: InputMode) void {
        self.input_mode = mode;
        switch (mode) {
            .search => {
                if (self.active_view == .overview or self.active_view == .server or self.active_view == .logs) {
                    self.active_view = .catalog;
                }
                const cur = if (self.active_view == .local)
                    self.local_filter[0..self.local_filter_len]
                else
                    self.catalog_filter[0..self.catalog_filter_len];
                @memcpy(self.input_buf[0..cur.len], cur);
                self.input_len = cur.len;
            },
            .log_filter => {
                self.active_view = .logs;
                const cur = self.log_filter[0..self.log_filter_len];
                @memcpy(self.input_buf[0..cur.len], cur);
                self.input_len = cur.len;
            },
            .chat => {
                self.active_view = .server;
                self.input_len = 0;
            },
            .none => {},
        }
    }

    fn syncInputToActiveFilter(self: *TuiApp) void {
        const s = self.input_buf[0..self.input_len];
        switch (self.input_mode) {
            .search => {
                if (self.active_view == .local) {
                    @memcpy(self.local_filter[0..s.len], s);
                    self.local_filter_len = s.len;
                    self.local_idx = 0;
                } else {
                    @memcpy(self.catalog_filter[0..s.len], s);
                    self.catalog_filter_len = s.len;
                    self.catalog_idx = 0;
                }
            },
            .log_filter => {
                @memcpy(self.log_filter[0..s.len], s);
                self.log_filter_len = s.len;
                self.log_scroll_from_bottom = 0;
                self.auto_tail = true;
            },
            .chat, .none => {},
        }
    }

    fn handleInlineInputKey(self: *TuiApp, key: term.Key) void {
        switch (key) {
            .esc => {
                self.syncInputToActiveFilter();
                self.input_mode = .none;
            },
            .enter => {
                if (self.input_mode == .chat) {
                    const prompt = self.input_buf[0..self.input_len];
                    self.input_mode = .none;
                    if (prompt.len > 0) self.sendQuickChat(prompt);
                } else {
                    self.syncInputToActiveFilter();
                    self.input_mode = .none;
                }
            },
            .ctrl_u => {
                self.input_len = 0;
                self.syncInputToActiveFilter();
            },
            .backspace => {
                if (self.input_len > 0) {
                    self.input_len -= 1;
                    self.syncInputToActiveFilter();
                }
            },
            .char => |cp| {
                if (cp >= 0x20 and cp < 0x7F and self.input_len < self.input_buf.len) {
                    self.input_buf[self.input_len] = @intCast(cp);
                    self.input_len += 1;
                    self.syncInputToActiveFilter();
                }
            },
            else => {},
        }
    }

    fn moveSelection(self: *TuiApp, delta: isize) void {
        switch (self.active_view) {
            .overview => {
                if (!self.opts.demo and self.presets.items.len > 0) {
                    self.preset_idx = stepIndex(self.preset_idx, self.presets.items.len, delta);
                } else {
                    var idxs: [model_hub.OFFICIAL_CATALOG.len]usize = undefined;
                    const count = self.catalogMatchIndices(&idxs);
                    if (count == 0) return;
                    self.catalog_idx = stepIndex(self.catalog_idx, count, delta);
                }
            },
            .catalog => {
                var idxs: [model_hub.OFFICIAL_CATALOG.len]usize = undefined;
                const count = self.catalogMatchIndices(&idxs);
                if (count == 0) return;
                self.catalog_idx = stepIndex(self.catalog_idx, count, delta);
            },
            .local => {
                const count = self.localRowCount();
                if (count == 0) return;
                self.local_idx = stepIndex(self.local_idx, count, delta);
            },
            .server => {
                if (!self.opts.demo and self.presets.items.len > 0) {
                    self.preset_idx = stepIndex(self.preset_idx, self.presets.items.len, delta);
                } else {
                    self.server_cmd_idx = stepIndex(self.server_cmd_idx, SERVE_COMMANDS.len, delta);
                }
            },
            .logs => {
                if (delta < 0) {
                    self.auto_tail = false;
                    self.log_scroll_from_bottom +|= 1;
                } else {
                    if (self.log_scroll_from_bottom <= 1) {
                        self.log_scroll_from_bottom = 0;
                        self.auto_tail = true;
                    } else {
                        self.log_scroll_from_bottom -= 1;
                    }
                }
            },
        }
    }

    fn stepIndex(cur: usize, count: usize, delta: isize) usize {
        if (count == 0) return 0;
        if (delta < 0) {
            const d: usize = @intCast(-delta);
            return if (cur >= d) cur - d else 0;
        } else {
            const d: usize = @intCast(delta);
            return @min(cur + d, count - 1);
        }
    }

    fn triggerPrimaryAction(self: *TuiApp) void {
        if (self.opts.demo) {
            self.setStatus("Demo mode is read-only; run without --demo to pull or serve", false);
            return;
        }
        if (self.opts.remote_url != null) {
            self.setStatus("Remote --url mode is monitor-only", false);
            return;
        }

        switch (self.active_view) {
            .overview => {
                if (self.presets.items.len > 0 and self.preset_idx < self.presets.items.len) {
                    self.launchPresetAt(self.preset_idx);
                } else {
                    self.active_view = .catalog;
                }
            },
            .catalog => {
                var idxs: [model_hub.OFFICIAL_CATALOG.len]usize = undefined;
                const count = self.catalogMatchIndices(&idxs);
                if (count == 0 or self.catalog_idx >= count) return;
                const entry = model_hub.OFFICIAL_CATALOG[idxs[self.catalog_idx]];
                self.startCatalogPull(entry);
            },
            .local => {
                const raw_idx = self.filteredLocalIndex(self.local_idx) orelse return;
                const lm = self.local_models[raw_idx];
                self.triggerLocalAction(lm);
            },
            .server => {
                if (self.presets.items.len > 0 and self.preset_idx < self.presets.items.len) {
                    self.launchPresetAt(self.preset_idx);
                } else {
                    self.startSelectedServer();
                }
            },
            .logs => {
                self.refreshAll();
                self.setStatus("Refreshed logs and hardware probe", false);
            },
        }
    }

    fn startCatalogPull(self: *TuiApp, entry: model_hub.CatalogEntry) void {
        if (entry.prebuilt_repo == null and entry.prebuilt_url == null and entry.bf16_repo == null) {
            self.setStatus("No HF repo configured for this family; place files in models dir", true);
            return;
        }

        self.dl_state.mu.lockUncancelable(self.io);
        if (self.dl_state.active) {
            self.dl_state.mu.unlock(self.io);
            self.setStatus("A download is already running", true);
            return;
        }
        if (self.dl_state.thread) |old| {
            self.dl_state.mu.unlock(self.io);
            old.join();
            self.dl_state.mu.lockUncancelable(self.io);
            self.dl_state.thread = null;
        }
        self.dl_state.active = true;
        self.dl_state.finished = false;
        self.dl_state.ok = false;
        self.dl_state.bytes_done = 0;
        self.dl_state.bytes_total = null;
        self.dl_state.current_file_len = 0;
        self.dl_state.err_len = 0;
        const llen = @min(entry.id.len, self.dl_state.label.len);
        @memcpy(self.dl_state.label[0..llen], entry.id[0..llen]);
        self.dl_state.label_len = llen;
        self.dl_state.mu.unlock(self.io);
        self.last_pull_len = 0;

        const PullTask = struct {
            app: *TuiApp,
            cat_id: []const u8,
            prefer_prebuilt: bool,

            fn onProgress(raw_ctx: ?*anyopaque, info: model_hub.ProgressInfo) void {
                const app: *TuiApp = @ptrCast(@alignCast(raw_ctx.?));
                app.dl_state.mu.lockUncancelable(app.io);
                defer app.dl_state.mu.unlock(app.io);
                app.dl_state.bytes_done = info.bytes_done;
                app.dl_state.bytes_total = info.bytes_total;
                const fl = @min(info.current_file.len, app.dl_state.current_file.len);
                @memcpy(app.dl_state.current_file[0..fl], info.current_file[0..fl]);
                app.dl_state.current_file_len = fl;
            }

            fn run(ctx: @This()) void {
                const res = model_hub.downloadCatalogModel(
                    ctx.app.allocator,
                    ctx.app.io,
                    ctx.cat_id,
                    ctx.app.models_dir,
                    ctx.prefer_prebuilt,
                    onProgress,
                    ctx.app,
                );
                ctx.app.dl_state.mu.lockUncancelable(ctx.app.io);
                defer ctx.app.dl_state.mu.unlock(ctx.app.io);
                ctx.app.dl_state.active = false;
                ctx.app.dl_state.finished = true;
                if (res) |r_const| {
                    var r = r_const;
                    r.deinit(ctx.app.allocator);
                    ctx.app.dl_state.ok = true;
                } else |err| {
                    ctx.app.dl_state.ok = false;
                    const msg = @errorName(err);
                    const n = @min(msg.len, ctx.app.dl_state.err_buf.len);
                    @memcpy(ctx.app.dl_state.err_buf[0..n], msg[0..n]);
                    ctx.app.dl_state.err_len = n;
                }
            }
        };

        const thr = std.Thread.spawn(.{}, PullTask.run, .{PullTask{
            .app = self,
            .cat_id = entry.id,
            .prefer_prebuilt = (entry.prebuilt_repo != null or entry.prebuilt_url != null),
        }}) catch |err| {
            self.dl_state.mu.lockUncancelable(self.io);
            self.dl_state.active = false;
            self.dl_state.mu.unlock(self.io);
            var b: [96]u8 = undefined;
            self.setStatus(std.fmt.bufPrint(&b, "Failed to start pull: {s}", .{@errorName(err)}) catch "Pull error", true);
            return;
        };
        self.dl_state.thread = thr;
        var sb: [128]u8 = undefined;
        self.setStatus(std.fmt.bufPrint(&sb, "Pulling {s} in background...", .{entry.name}) catch "Pull started", false);
    }

    pub fn selectServeCommand(cmd_name: []const u8) usize {
        for (SERVE_COMMANDS, 0..) |cmd, idx| {
            if (std.mem.eql(u8, cmd, cmd_name)) return idx;
        }
        return 0;
    }

    pub fn selectServeCommandForArch(arch: []const u8) usize {
        if (containsIgnoreCase(arch, "cascade3")) return selectServeCommand("serve-cascade3");
        if (containsIgnoreCase(arch, "lfm3")) return selectServeCommand("serve-lfm3");
        if (containsIgnoreCase(arch, "inkling")) return selectServeCommand("serve-inkling2");
        if (containsIgnoreCase(arch, "hymt") or containsIgnoreCase(arch, "hunyuan")) return selectServeCommand("serve-hymt");
        if (containsIgnoreCase(arch, "clef") or containsIgnoreCase(arch, "kev") or containsIgnoreCase(arch, "decision")) return selectServeCommand("serve-decision");
        if (containsIgnoreCase(arch, "embed")) return selectServeCommand("serve-embed");
        if (containsIgnoreCase(arch, "ace")) return selectServeCommand("serve-music");
        return selectServeCommand("serve");
    }

    fn triggerLocalAction(self: *TuiApp, lm: model_hub.LocalModelEntry) void {
        if (lm.kind == .xdna) {
            for (self.presets.items, 0..) |p, pi| {
                if (std.mem.eql(u8, p.model_path, lm.path)) {
                    self.preset_idx = pi;
                    self.launchPresetAt(pi);
                    return;
                }
            }
            const arch = lm.xdna_arch orelse "";
            self.server_cmd_idx = selectServeCommandForArch(arch);
            self.active_view = .server;
            var sb: [160]u8 = undefined;
            self.setStatus(std.fmt.bufPrint(&sb, "Selected {s} for {s} (press Enter/s to start)", .{ lm.name, SERVE_COMMANDS[self.server_cmd_idx] }) catch "Selected model", false);
            return;
        }

        var sb: [160]u8 = undefined;
        self.setStatus(std.fmt.bufPrint(&sb, "{s} is read-only in runtime CLI; pull a prebuilt .xdna from Catalog & Pull", .{lm.name}) catch "Pull prebuilt .xdna from Catalog", false);
    }

    fn launchPresetAt(self: *TuiApp, idx: usize) void {
        if (idx >= self.presets.items.len) return;
        const p = self.presets.items[idx];

        self.server_mgr.stopServer();

        const mpath_owned = self.allocator.dupe(u8, p.model_path) catch return;
        const aux_owned: ?[]u8 = if (p.aux_path) |x| (self.allocator.dupe(u8, x) catch null) else null;
        const df_owned: ?[]u8 = if (p.dflash_path) |x| (self.allocator.dupe(u8, x) catch null) else null;
        const head_owned: ?[]u8 = if (p.head_path) |x| (self.allocator.dupe(u8, x) catch null) else null;
        const dit_owned: ?[]u8 = if (p.dit_path) |x| (self.allocator.dupe(u8, x) catch null) else null;
        const vae_owned: ?[]u8 = if (p.vae_path) |x| (self.allocator.dupe(u8, x) catch null) else null;
        const prefer_cpu = std.mem.eql(u8, p.serve_cmd, "serve-music") and containsIgnoreCase(p.model_path, "dual8");
        const kdir_arg: []const u8 = if (prefer_cpu or !self.probe.npu_ok)
            "cpu"
        else if (std.mem.eql(u8, p.serve_cmd, "serve-decision"))
            (self.kernels_b16_dir orelse "cpu")
        else
            (self.kernels_dir orelse "cpu");

        const opts = process_mgr.ServerStartOptions{
            .serve_cmd = p.serve_cmd,
            .model_path = mpath_owned,
            .aux_path = aux_owned,
            .head_path = head_owned,
            .dit_path = dit_owned,
            .vae_path = vae_owned,
            .dflash_path = df_owned,
            .kernels_dir = kdir_arg,
            .kernels_b16_dir = if (!prefer_cpu and self.probe.npu_ok) self.kernels_b16_dir else null,
            .cascade3_npu_dir = null,
            .hymt_fast_decode = p.hymt_fast_decode,
            .threads = if (std.mem.eql(u8, p.serve_cmd, "serve-cascade3")) 12 else null,
            .host = "127.0.0.1",
            .port = p.port,
            .no_npu = prefer_cpu or !self.probe.npu_ok,
        };

        self.server_mgr.startServer(opts) catch |err| {
            self.allocator.free(mpath_owned);
            if (aux_owned) |x| self.allocator.free(x);
            if (df_owned) |x| self.allocator.free(x);
            if (head_owned) |x| self.allocator.free(x);
            if (dit_owned) |x| self.allocator.free(x);
            if (vae_owned) |x| self.allocator.free(x);
            var b: [128]u8 = undefined;
            self.setStatus(std.fmt.bufPrint(&b, "Start failed ({s}): {s}", .{ p.title, @errorName(err) }) catch "Start failed", true);
            return;
        };

        if (self.last_server_model_owned) |old| self.allocator.free(old);
        if (self.last_server_aux_owned) |old| self.allocator.free(old);
        if (self.last_server_dflash_owned) |old| self.allocator.free(old);
        if (self.last_server_head_owned) |old| self.allocator.free(old);
        if (self.last_server_dit_owned) |old| self.allocator.free(old);
        if (self.last_server_vae_owned) |old| self.allocator.free(old);
        self.last_server_model_owned = mpath_owned;
        self.last_server_aux_owned = aux_owned;
        self.last_server_dflash_owned = df_owned;
        self.last_server_head_owned = head_owned;
        self.last_server_dit_owned = dit_owned;
        self.last_server_vae_owned = vae_owned;
        self.last_server_opts = opts;
        self.active_view = .server;
        self.refreshAll();
        var sb: [160]u8 = undefined;
        self.setStatus(std.fmt.bufPrint(&sb, "Launched {s} on :{d} (press 'c' to chat once ready)", .{ p.title, p.port }) catch "Launched preset", false);
    }

    fn clearChatHistory(self: *TuiApp) void {
        for (self.chat_history.items) |*t| t.deinit(self.allocator);
        self.chat_history.clearRetainingCapacity();
        self.last_chat_prompt_len = 0;
        self.last_chat_reply_len = 0;
        self.last_chat_metrics_len = 0;
        self.setStatus("Cleared chat history", false);
    }

    fn sendQuickChat(self: *TuiApp, prompt: []const u8) void {
        const info = self.activeServerInfo();
        if (!info.running or info.port == 0) {
            self.setStatus("Start a model preset first (press Enter on any preset)", true);
            return;
        }
        if (std.mem.eql(u8, info.cmd, "serve-music")) {
            var mb: [160]u8 = undefined;
            self.setStatus(std.fmt.bufPrint(&mb, "Music Studio is active — open http://127.0.0.1:{d}/ in browser (chat disabled)", .{info.port}) catch "Music Studio is active (chat disabled)", true);
            return;
        }
        if (std.mem.eql(u8, info.cmd, "serve-embed")) {
            self.setStatus("Embeddings server is active (POST /v1/embeddings — chat is disabled)", true);
            return;
        }
        if (std.mem.eql(u8, info.cmd, "serve-decision")) {
            self.setStatus("Decision Classifier is active (POST /v1/systemone — chat is disabled)", true);
            return;
        }
        const plen = @min(prompt.len, self.last_chat_prompt.len);
        @memcpy(self.last_chat_prompt[0..plen], prompt[0..plen]);
        self.last_chat_prompt_len = plen;

        const url = std.fmt.allocPrint(self.allocator, "http://127.0.0.1:{d}/v1/chat/completions", .{info.port}) catch return;
        defer self.allocator.free(url);

        const MsgItem = struct { role: []const u8, content: []const u8 };
        var msgs: std.ArrayList(MsgItem) = .empty;
        defer msgs.deinit(self.allocator);
        const start_hist = if (self.chat_history.items.len > 10) self.chat_history.items.len - 10 else 0;
        for (self.chat_history.items[start_hist..]) |t| {
            msgs.append(self.allocator, .{
                .role = if (t.is_user) "user" else "assistant",
                .content = t.content,
            }) catch return;
        }
        msgs.append(self.allocator, .{ .role = "user", .content = prompt }) catch return;

        const body = std.json.Stringify.valueAlloc(self.allocator, .{
            .messages = msgs.items,
            .stream = false,
            .max_tokens = 384,
            .temperature = 0.2,
        }, .{}) catch return;
        defer self.allocator.free(body);

        var client: std.http.Client = .{ .allocator = self.allocator, .io = self.io };
        defer client.deinit();
        var aw: std.Io.Writer.Allocating = .init(self.allocator);
        defer aw.deinit();

        const res = client.fetch(.{
            .location = .{ .url = url },
            .method = .POST,
            .payload = body,
            .headers = .{ .content_type = .{ .override = "application/json" } },
            .keep_alive = false,
            .redirect_behavior = .not_allowed,
            .response_writer = &aw.writer,
        }) catch |err| {
            var eb: [128]u8 = undefined;
            self.setStatus(std.fmt.bufPrint(&eb, "Chat error: {s}", .{@errorName(err)}) catch "Chat failed", true);
            return;
        };
        if (res.status != .ok) {
            self.setStatus("Chat request returned non-200 (is model finished loading?)", true);
            return;
        }

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, aw.written(), .{ .ignore_unknown_fields = true }) catch {
            self.setStatus("Malformed JSON reply from model server", true);
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) return;
        const root = parsed.value.object;

        var reply_slice: []const u8 = "";
        if (root.get("choices")) |cv| {
            if (cv == .array and cv.array.items.len > 0 and cv.array.items[0] == .object) {
                if (cv.array.items[0].object.get("message")) |mv| {
                    if (mv == .object) {
                        if (mv.object.get("content")) |txt| {
                            if (txt == .string) reply_slice = txt.string;
                        }
                    }
                }
            }
        }
        if (std.mem.indexOf(u8, reply_slice, "</think>")) |ei| {
            reply_slice = std.mem.trim(u8, reply_slice[ei + "</think>".len ..], " \t\r\n");
        }
        const rlen = @min(reply_slice.len, self.last_chat_reply.len);
        @memcpy(self.last_chat_reply[0..rlen], reply_slice[0..rlen]);
        self.last_chat_reply_len = rlen;

        self.last_chat_metrics_len = 0;
        if (root.get("timings")) |tv| {
            if (tv == .object) {
                const dec_tps = jsonNonNegFloat(tv.object.get("predicted_per_second"));
                const pf_tps = jsonNonNegFloat(tv.object.get("prompt_per_second"));
                const pf_ms = jsonNonNegFloat(tv.object.get("prompt_ms")) orelse 0.0;
                const is_df = if (tv.object.get("dflash2")) |dv| (dv == .bool and dv.bool) else false;
                if (dec_tps) |v| self.telemetry.decode_tok_s = v;
                if (pf_tps) |v| self.telemetry.prefill_tok_s = v;
                self.telemetry.dflash2 = is_df;

                var tok_n: u64 = 0;
                if (root.get("usage")) |uv| {
                    if (uv == .object) tok_n = jsonNonNegInt(uv.object.get("completion_tokens")) orelse 0;
                }
                const ms = std.fmt.bufPrint(&self.last_chat_metrics, "{d:.1} tok/s \u{00b7} prefill {d:.0}ms ({d:.0} tok/s) \u{00b7} {d} tok{s}", .{
                    dec_tps orelse 0.0,
                    pf_ms,
                    pf_tps orelse 0.0,
                    tok_n,
                    if (is_df) " \u{00b7} DFlash2" else "",
                }) catch "";
                self.last_chat_metrics_len = ms.len;
            }
        }

        // Persist turn in multi-turn history
        const u_txt = self.allocator.dupe(u8, prompt) catch null;
        const u_met = self.allocator.dupe(u8, "") catch null;
        if (u_txt != null and u_met != null) {
            self.chat_history.append(self.allocator, .{ .is_user = true, .content = u_txt.?, .metrics = u_met.? }) catch {
                self.allocator.free(u_txt.?);
                self.allocator.free(u_met.?);
            };
        } else {
            if (u_txt) |p| self.allocator.free(p);
            if (u_met) |p| self.allocator.free(p);
        }

        const a_txt = self.allocator.dupe(u8, reply_slice) catch null;
        const a_met = self.allocator.dupe(u8, self.last_chat_metrics[0..self.last_chat_metrics_len]) catch null;
        if (a_txt != null and a_met != null) {
            self.chat_history.append(self.allocator, .{ .is_user = false, .content = a_txt.?, .metrics = a_met.? }) catch {
                self.allocator.free(a_txt.?);
                self.allocator.free(a_met.?);
            };
        } else {
            if (a_txt) |p| self.allocator.free(p);
            if (a_met) |p| self.allocator.free(p);
        }

        self.setStatus("Reply received ('c' next prompt \u{00b7} 'C' clear chat)", false);
    }

    pub fn resolveSelectedXdnaModel(self: *const TuiApp) ?[]const u8 {
        if (self.filteredLocalIndex(self.local_idx)) |raw_idx| {
            if (raw_idx < self.local_models.len and self.local_models[raw_idx].kind == .xdna) {
                return self.local_models[raw_idx].path;
            }
        }
        const count = self.localRowCount();
        var vis_i: usize = 0;
        while (vis_i < count) : (vis_i += 1) {
            if (self.filteredLocalIndex(vis_i)) |raw_idx| {
                if (raw_idx < self.local_models.len and self.local_models[raw_idx].kind == .xdna) {
                    return self.local_models[raw_idx].path;
                }
            }
        }
        for (self.local_models) |lm| {
            if (lm.kind == .xdna) return lm.path;
        }
        return null;
    }

    fn startSelectedServer(self: *TuiApp) void {
        const serve_cmd = SERVE_COMMANDS[self.server_cmd_idx];
        const chosen_model = self.resolveSelectedXdnaModel();
        const mpath = chosen_model orelse {
            self.setStatus("No local .xdna model found; pull a prebuilt .xdna model first", true);
            return;
        };

        const mpath_owned = self.allocator.dupe(u8, mpath) catch return;
        const kdir_arg: []const u8 = if (!self.probe.npu_ok)
            "cpu"
        else if (std.mem.eql(u8, serve_cmd, "serve-decision"))
            (self.kernels_b16_dir orelse "cpu")
        else
            (self.kernels_dir orelse "cpu");

        const opts = process_mgr.ServerStartOptions{
            .serve_cmd = serve_cmd,
            .model_path = mpath_owned,
            .kernels_dir = kdir_arg,
            .kernels_b16_dir = if (self.probe.npu_ok) self.kernels_b16_dir else null,
            .cascade3_npu_dir = null,
            .hymt_fast_decode = if (std.mem.eql(u8, serve_cmd, "serve-hymt")) true else null,
            .threads = if (std.mem.eql(u8, serve_cmd, "serve-cascade3")) 12 else null,
            .host = "127.0.0.1",
            .port = process_mgr.defaultPortForServeCmd(serve_cmd) catch 8085,
            .no_npu = !self.probe.npu_ok,
        };

        self.server_mgr.startServer(opts) catch |err| {
            self.allocator.free(mpath_owned);
            var b: [128]u8 = undefined;
            self.setStatus(std.fmt.bufPrint(&b, "Start failed: {s}", .{@errorName(err)}) catch "Start error", true);
            return;
        };

        if (self.last_server_model_owned) |old| self.allocator.free(old);
        self.last_server_model_owned = mpath_owned;
        self.last_server_opts = opts;
        self.refreshAll();
        var sb: [128]u8 = undefined;
        self.setStatus(std.fmt.bufPrint(&sb, "Started {s} on :{d}", .{ serve_cmd, opts.port }) catch "Server started", false);
    }

    pub fn requestServerConfirm(self: *TuiApp, action: ConfirmAction) void {
        if (self.opts.remote_url != null) {
            self.setStatus("Remote --url mode is monitor-only", false);
            return;
        }
        const info = self.activeServerInfo();
        if (!info.running) {
            self.setStatus("No running server to stop or restart", true);
            return;
        }
        self.confirm = PinnedConfirm.initPinned(action, info.cmd, info.model, info.port);
    }

    fn executePinnedConfirm(self: *TuiApp, pin: PinnedConfirm) void {
        self.confirm = null;
        if (self.opts.demo) {
            switch (pin.action) {
                .stop_server => {
                    self.demo_server_running = false;
                    self.telemetry = .{ .source_label = "demo", .health_ok = null, .health_status = "stopped" };
                    self.setStatus("Demo: stopped pinned server", false);
                },
                .restart_server => {
                    self.demo_server_running = true;
                    self.applyDemoState();
                    self.setStatus("Demo: restarted pinned server", false);
                },
            }
            return;
        }

        switch (pin.action) {
            .stop_server => {
                self.server_mgr.stopServer();
                self.refreshAll();
                var sb: [128]u8 = undefined;
                self.setStatus(std.fmt.bufPrint(&sb, "Stopped {s} ({s})", .{ pin.cmdSlice(), pin.modelSlice() }) catch "Stopped", false);
            },
            .restart_server => {
                self.server_mgr.stopServer();
                if (self.last_server_opts) |opts| {
                    self.server_mgr.startServer(opts) catch |err| {
                        var b: [128]u8 = undefined;
                        self.setStatus(std.fmt.bufPrint(&b, "Restart failed: {s}", .{@errorName(err)}) catch "Restart failed", true);
                        self.refreshAll();
                        return;
                    };
                    self.refreshAll();
                    var sb: [128]u8 = undefined;
                    self.setStatus(std.fmt.bufPrint(&sb, "Restarted {s} on :{d}", .{ pin.cmdSlice(), pin.port }) catch "Restarted", false);
                } else {
                    self.refreshAll();
                    self.setStatus("Stopped server (no prior start options to restart)", true);
                }
            },
        }
    }

    // =========================================================================
    // Rendering into `CellBuffer`
    // =========================================================================

    pub fn render(self: *const TuiApp, buf: *term.CellBuffer) void {
        buf.clear(Palette.text, Palette.bg_void);

        // 1. Small-terminal guard (<72x23)
        if (buf.width < 72 or buf.height < 23) {
            self.renderSmallTerminalGuard(buf);
            return;
        }

        const is_full = (buf.width >= 126 and buf.height >= 32);
        if (is_full) {
            self.renderFullLayout(buf);
        } else {
            self.renderCompactLayout(buf);
        }

        if (self.show_help) {
            self.renderHelpOverlay(buf);
        }
    }

    fn renderSmallTerminalGuard(self: *const TuiApp, buf: *term.CellBuffer) void {
        _ = self;
        const msg1 = "Terminal too small \u{2014} resize to >= 72x23";
        var msg2_buf: [64]u8 = undefined;
        const msg2 = std.fmt.bufPrint(&msg2_buf, "Current: {d}x{d}", .{ buf.width, buf.height }) catch "";
        const cy = buf.height / 2;
        const x1: usize = if (buf.width > msg1.len) (buf.width - msg1.len) / 2 else 0;
        const x2: usize = if (buf.width > msg2.len) (buf.width - msg2.len) / 2 else 0;
        buf.drawTextTruncated(x1, cy, buf.width, msg1, Palette.igpu_amber_hi, Palette.bg_void, true, false);
        if (cy + 1 < buf.height) {
            buf.drawTextTruncated(x2, cy + 1, buf.width, msg2, Palette.muted, Palette.bg_void, false, false);
        }
    }

    fn renderFullLayout(self: *const TuiApp, buf: *term.CellBuffer) void {
        const sidebar_w: usize = 28;
        const main_x: usize = sidebar_w;
        const main_w: usize = buf.width - sidebar_w;
        const footer_h: usize = 2;
        const body_h: usize = buf.height - footer_h;

        // Left Sidebar
        buf.drawBox(0, 0, sidebar_w, body_h, null, Palette.border, Palette.text, Palette.bg_void);
        const emb_rows = term.drawTriHelixEmblem(buf, 2, 1, sidebar_w - 4, self.color_mode);
        var sy: usize = 1 + emb_rows;

        if (sy < body_h - 1) {
            buf.drawTextTruncated(2, sy, sidebar_w - 4, "TriHelix v1.0.0", Palette.text, Palette.bg_void, true, false);
            sy += 1;
        }
        if (sy < body_h - 1) {
            const sub = if (self.opts.demo) "DEMO MODE" else if (self.opts.remote_url != null) "REMOTE MONITOR" else "XDNA2 \u{00b7} iGPU \u{00b7} CPU";
            buf.drawTextTruncated(2, sy, sidebar_w - 4, sub, Palette.muted, Palette.bg_void, false, true);
            sy += 1;
        }
        if (sy < body_h - 1) {
            buf.drawHLine(1, sy, sidebar_w - 2, Palette.border, Palette.bg_void);
            sy += 1;
        }

        // View Navigation List
        for (0..View.COUNT) |vi| {
            if (sy >= body_h - 6) break;
            const v = View.fromIndex(vi);
            const active = (v == self.active_view);
            const row_bg = if (active) Palette.bg_select else Palette.bg_void;
            const row_fg = if (active) Palette.npu_cyan_hi else Palette.muted;
            buf.fillRect(1, @intCast(sy), sidebar_w - 2, 1, ' ', row_fg, row_bg);
            const prefix: []const u8 = if (active) "> " else "  ";
            var line_buf: [32]u8 = undefined;
            const lbl = std.fmt.bufPrint(&line_buf, "{s}{s}", .{ prefix, v.shortLabel() }) catch v.shortLabel();
            buf.drawTextTruncated(2, sy, sidebar_w - 4, lbl, row_fg, row_bg, active, false);
            sy += 1;
        }

        // Active Server Pill at bottom of sidebar
        if (body_h >= 10) {
            const pill_y = body_h - 6;
            buf.drawHLine(1, pill_y, sidebar_w - 2, Palette.border, Palette.bg_void);
            const info = self.activeServerInfo();
            const dot_fg = if (info.running) Palette.ok else Palette.dim;
            var pbuf: [64]u8 = undefined;
            const ptxt = std.fmt.bufPrint(&pbuf, "Server: {s}", .{info.state_label}) catch "Server";
            buf.drawTextTruncated(2, pill_y + 1, sidebar_w - 4, ptxt, dot_fg, Palette.bg_void, true, false);
            buf.drawTextTruncated(2, pill_y + 2, sidebar_w - 4, info.cmd, Palette.text, Palette.bg_void, false, false);
            if (info.port > 0) {
                var port_buf: [128]u8 = undefined;
                buf.drawTextTruncated(2, pill_y + 3, sidebar_w - 4, std.fmt.bufPrint(&port_buf, ":{d} \u{00b7} {s}", .{ info.port, info.model }) catch "", Palette.muted, Palette.bg_void, false, false);
            } else {
                buf.drawTextTruncated(2, pill_y + 3, sidebar_w - 4, info.model, Palette.muted, Palette.bg_void, false, false);
            }
            var mcnt_buf: [64]u8 = undefined;
            const cnt = self.localRowCount();
            buf.drawTextTruncated(2, pill_y + 4, sidebar_w - 4, std.fmt.bufPrint(&mcnt_buf, "Models: {d} \u{00b7} {s}", .{ cnt, self.color_mode.label() }) catch "", Palette.dim, Palette.bg_void, false, false);
        }

        // Top 4-Tile Telemetry Strip (height = 4)
        const strip_h: usize = 4;
        self.renderTelemetryStrip(buf, main_x, 0, main_w, strip_h);

        // Main Pane
        const pane_y = strip_h;
        const pane_h = body_h - strip_h;
        self.renderMainPane(buf, main_x, pane_y, main_w, pane_h);

        // Footer Dock
        self.renderFooterDock(buf, 0, body_h, buf.width);
    }

    fn renderCompactLayout(self: *const TuiApp, buf: *term.CellBuffer) void {
        const footer_h: usize = 2;
        const top_h: usize = 3;
        const body_h: usize = buf.height - footer_h;

        // Top Compact Tab Bar + Active Status Pill
        buf.drawBox(0, 0, buf.width, top_h, "TriHelix", Palette.border, Palette.npu_cyan_hi, Palette.bg_card);
        var tx: usize = 2;
        for (0..View.COUNT) |vi| {
            const v = View.fromIndex(vi);
            const active = (v == self.active_view);
            const lbl = v.shortLabel();
            if (tx + lbl.len + 3 >= buf.width - 18) break;
            const fg = if (active) Palette.npu_cyan_hi else Palette.muted;
            const bg = if (active) Palette.bg_select else Palette.bg_card;
            buf.drawTextTruncated(tx, 1, lbl.len, lbl, fg, bg, active, false);
            tx += lbl.len + 2;
        }
        const info = self.activeServerInfo();
        var sbuf: [32]u8 = undefined;
        const s_txt = std.fmt.bufPrint(&sbuf, "[{s}]", .{info.state_label}) catch "[?]";
        if (buf.width > s_txt.len + 3) {
            buf.drawTextTruncated(buf.width - s_txt.len - 2, 1, s_txt.len, s_txt, if (info.running) Palette.ok else Palette.muted, Palette.bg_card, true, false);
        }

        // Main Pane
        self.renderMainPane(buf, 0, top_h, buf.width, body_h - top_h);

        // Footer Dock
        self.renderFooterDock(buf, 0, body_h, buf.width);
    }

    fn renderTelemetryStrip(self: *const TuiApp, buf: *term.CellBuffer, x: usize, y: usize, w: usize, h: usize) void {
        const tile_w = w / 4;
        const rem = w - tile_w * 4;

        // Tile 1: NPU
        const w1 = tile_w;
        buf.drawBox(x, y, w1, h, "NPU", Palette.border, Palette.npu_cyan_hi, Palette.bg_card);
        var b1: [48]u8 = undefined;
        const npu_v = if (self.probe.npu_ok)
            std.fmt.bufPrint(&b1, "XDNA2 ({d} dev)", .{self.probe.npu_devices}) catch "XDNA2"
        else
            "0 dev (CPU fallback)";
        buf.drawTextTruncated(x + 2, y + 1, w1 - 4, npu_v, if (self.probe.npu_ok) Palette.ok else Palette.igpu_amber_hi, Palette.bg_card, true, false);
        const abi_txt = if (self.probe.hrx_abi_len > 0) self.probe.abiSlice() else "\u{2014}";
        var b1b: [48]u8 = undefined;
        buf.drawTextTruncated(x + 2, y + 2, w1 - 4, std.fmt.bufPrint(&b1b, "HRX ABI: {s}", .{abi_txt}) catch "", Palette.muted, Palette.bg_card, false, false);

        // Tile 2: iGPU / Kernels
        const x2 = x + w1;
        const w2 = tile_w;
        buf.drawBox(x2, y, w2, h, "iGPU / Kernels", Palette.border, Palette.igpu_amber_hi, Palette.bg_card);
        const ktxt = if (self.kernels_dir) |k| std.fs.path.basename(k) else "\u{2014}";
        var b2: [48]u8 = undefined;
        buf.drawTextTruncated(x2 + 2, y + 1, w2 - 4, std.fmt.bufPrint(&b2, "Kernels: {s}", .{ktxt}) catch "", Palette.text, Palette.bg_card, true, false);
        buf.drawTextTruncated(x2 + 2, y + 2, w2 - 4, "VRAM: \u{2014}", Palette.muted, Palette.bg_card, false, false);

        // Tile 3: CPU / Host
        const x3 = x2 + w2;
        const w3 = tile_w;
        buf.drawBox(x3, y, w3, h, "CPU / Host", Palette.border, Palette.cpu_violet_hi, Palette.bg_card);
        var cbuf: [24]u8 = undefined;
        var b3: [48]u8 = undefined;
        buf.drawTextTruncated(x3 + 2, y + 1, w3 - 4, std.fmt.bufPrint(&b3, "{s} \u{00b7} {s} thr", .{ self.probe.os_name, formatGroupedU64(&cbuf, self.probe.cpu_threads) }) catch "", Palette.text, Palette.bg_card, true, false);
        var mcnt_buf: [24]u8 = undefined;
        var b3b: [48]u8 = undefined;
        buf.drawTextTruncated(x3 + 2, y + 2, w3 - 4, std.fmt.bufPrint(&b3b, "Models: {s}", .{formatGroupedU64(&mcnt_buf, self.localRowCount())}) catch "", Palette.muted, Palette.bg_card, false, false);

        // Tile 4: Throughput / Status (Honest '—' vs '0')
        const x4 = x3 + w3;
        const w4 = tile_w + rem;
        const pause_tag = if (self.polling_paused) "Telemetry [PAUSED]" else "Throughput (tok/s)";
        buf.drawBox(x4, y, w4, h, pause_tag, Palette.border, Palette.ok, Palette.bg_card);
        var dec_b: [32]u8 = undefined;
        var pre_b: [32]u8 = undefined;
        var b4: [80]u8 = undefined;
        const dec_val: ?u64 = if (self.telemetry.decode_tok_s) |v| (if (std.math.isFinite(v) and v >= 0.0) @as(u64, @intFromFloat(@round(v))) else null) else null;
        const pre_val: ?u64 = if (self.telemetry.prefill_tok_s) |v| (if (std.math.isFinite(v) and v >= 0.0) @as(u64, @intFromFloat(@round(v))) else null) else null;
        const line1 = std.fmt.bufPrint(&b4, "Dec {s} \u{00b7} Pre {s}", .{
            formatMetricInt(&dec_b, dec_val),
            formatMetricInt(&pre_b, pre_val),
        }) catch "";
        buf.drawTextTruncated(x4 + 2, y + 1, w4 - 4, line1, Palette.text, Palette.bg_card, true, false);
        var conn_b: [24]u8 = undefined;
        var wait_b: [24]u8 = undefined;
        var b4b: [80]u8 = undefined;
        const line2 = std.fmt.bufPrint(&b4b, "Conn {s} \u{00b7} Wait {s} \u{00b7} {s}", .{
            formatMetricInt(&conn_b, self.telemetry.connections),
            formatMetricInt(&wait_b, self.telemetry.waiting),
            self.telemetry.health_status,
        }) catch "";
        buf.drawTextTruncated(x4 + 2, y + 2, w4 - 4, line2, Palette.muted, Palette.bg_card, false, false);
    }

    fn renderMainPane(self: *const TuiApp, buf: *term.CellBuffer, x: usize, y: usize, w: usize, h: usize) void {
        if (h < 4 or w < 20) return;
        const bcol = if (self.input_mode != .none) Palette.border_active else Palette.border;
        buf.drawBox(x, y, w, h, self.active_view.title(), bcol, Palette.text, Palette.bg_inset);

        const ix = x + 2;
        const iy = y + 1;
        const iw = if (w > 4) w - 4 else 1;
        const ih = if (h > 2) h - 2 else 1;

        switch (self.active_view) {
            .overview => self.renderOverviewPane(buf, ix, iy, iw, ih),
            .catalog => self.renderCatalogPane(buf, ix, iy, iw, ih),
            .local => self.renderLocalPane(buf, ix, iy, iw, ih),
            .server => self.renderServerPane(buf, ix, iy, iw, ih),
            .logs => self.renderLogsPane(buf, ix, iy, iw, ih),
        }
    }

    fn renderOverviewPane(self: *const TuiApp, buf: *term.CellBuffer, x: usize, y: usize, w: usize, h: usize) void {
        var row = y;
        const end = y + h;
        const info = self.activeServerInfo();

        if (row < end) {
            var b: [160]u8 = undefined;
            const s = std.fmt.bufPrint(&b, "Workspace: {s}", .{self.models_dir}) catch self.models_dir;
            buf.drawTextTruncated(x, row, w, s, Palette.muted, Palette.bg_inset, false, false);
            row += 1;
        }
        if (row < end) {
            var dec_b: [32]u8 = undefined;
            var pre_b: [32]u8 = undefined;
            var conn_b: [24]u8 = undefined;
            var wait_b: [24]u8 = undefined;
            var b: [160]u8 = undefined;
            const s = std.fmt.bufPrint(&b, "Telemetry ({s}): Decode {s} \u{00b7} Prefill {s} \u{00b7} Conn {s} \u{00b7} Wait {s}", .{
                self.telemetry.source_label,
                formatMetricTokS(&dec_b, self.telemetry.decode_tok_s),
                formatMetricTokS(&pre_b, self.telemetry.prefill_tok_s),
                formatMetricInt(&conn_b, self.telemetry.connections),
                formatMetricInt(&wait_b, self.telemetry.waiting),
            }) catch "";
            buf.drawTextTruncated(x, row, w, s, Palette.npu_cyan_hi, Palette.bg_inset, true, false);
            row += 1;
        }
        if (row < end) {
            var b: [160]u8 = undefined;
            const s = std.fmt.bufPrint(&b, "Active Server: {s} \u{00b7} {s} \u{00b7} {s} \u{00b7} port {d}", .{
                info.state_label,
                info.cmd,
                info.model,
                info.port,
            }) catch "";
            buf.drawTextTruncated(x, row, w, s, if (info.running) Palette.ok else Palette.muted, Palette.bg_inset, false, false);
            row += 2;
        }

        // Active Download Job Section
        if (row < end) {
            buf.drawTextTruncated(x, row, w, "Active Tasks & Pipeline", Palette.text, Palette.bg_inset, true, false);
            row += 1;
        }
        {
            const dl = self.snapshotDownload();
            if (self.opts.demo and !dl.active) {
                if (row < end) {
                    buf.drawTextTruncated(x, row, w, "  [pull] Cascade3-30B-A3B-Q4.xdna (ready · 17.0 GiB)", Palette.igpu_amber_hi, Palette.bg_inset, false, false);
                    row += 1;
                }
            } else {
                var shown_job = false;
                if (dl.active and row < end) {
                    var pb: [224]u8 = undefined;
                    buf.drawTextTruncated(x, row, w, formatPullProgressLine(&pb, dl), Palette.npu_cyan_hi, Palette.bg_inset, true, false);
                    row += 1;
                    shown_job = true;
                } else if (self.last_pull_len > 0 and row < end) {
                    var pb: [224]u8 = undefined;
                    const line = std.fmt.bufPrint(&pb, "  [pull] {s}", .{self.last_pull_msg[0..self.last_pull_len]}) catch self.last_pull_msg[0..self.last_pull_len];
                    buf.drawTextTruncated(x, row, w, line, if (self.last_pull_is_err) Palette.err else Palette.ok, Palette.bg_inset, false, false);
                    row += 1;
                    shown_job = true;
                }
                if (!shown_job and row < end) {
                    buf.drawTextTruncated(x, row, w, "  No active pull jobs. Press 2 for Catalog & Pull or 3 for Local Models.", Palette.dim, Palette.bg_inset, false, false);
                    row += 1;
                }
            }
        }

        if (row + 1 < end) row += 1;
        if (!self.opts.demo and self.presets.items.len > 0) {
            if (row < end) {
                buf.drawTextTruncated(x, row, w, "Ready Model Presets on This PC (j/k select \u{00b7} Enter launch in 1 key)", Palette.text, Palette.bg_inset, true, false);
                row += 1;
            }
            for (self.presets.items, 0..) |p, pi| {
                if (row >= end) break;
                const selected = (pi == self.preset_idx);
                const rbg = if (selected) Palette.bg_select else Palette.bg_inset;
                const rfg = if (selected) Palette.npu_cyan_hi else Palette.text;
                buf.fillRect(@intCast(x), @intCast(row), @intCast(w), 1, ' ', rfg, rbg);
                var sz_b: [32]u8 = undefined;
                var cb: [192]u8 = undefined;
                const s = std.fmt.bufPrint(&cb, "{s} {s}  \u{00b7}  {s}  \u{00b7}  {s}", .{
                    if (selected) ">" else " ",
                    p.title,
                    formatBytesHuman(&sz_b, p.size_bytes),
                    p.summary,
                }) catch p.title;
                buf.drawTextTruncated(x, row, w, s, rfg, rbg, selected, false);
                row += 1;
            }
        } else {
            if (row < end) {
                buf.drawTextTruncated(x, row, w, "Official TriHelix Model Families (Press 2 to Pull)", Palette.text, Palette.bg_inset, true, false);
                row += 1;
            }
            for (model_hub.OFFICIAL_CATALOG) |entry| {
                if (row >= end) break;
                var cb: [160]u8 = undefined;
                const s = std.fmt.bufPrint(&cb, "  {s}  \u{00b7}  {s}  \u{00b7}  {s} (:{d})", .{
                    entry.name,
                    entry.family,
                    entry.serve_cmd,
                    entry.default_port,
                }) catch entry.name;
                buf.drawTextTruncated(x, row, w, s, Palette.muted, Palette.bg_inset, false, false);
                row += 1;
            }
        }
    }

    fn renderCatalogPane(self: *const TuiApp, buf: *term.CellBuffer, x: usize, y: usize, w: usize, h: usize) void {
        var row = y;
        const end = y + h;

        if (row < end) {
            const filt = self.catalog_filter[0..self.catalog_filter_len];
            var hdr_b: [160]u8 = undefined;
            const hdr = if (filt.len > 0)
                std.fmt.bufPrint(&hdr_b, "Filter: \"{s}\" (Esc clears) \u{00b7} Enter/s to Pull", .{filt}) catch "Catalog"
            else
                "Official 8-Family Catalog \u{00b7} j/k select \u{00b7} / filter \u{00b7} Enter/s pull";
            buf.drawTextTruncated(x, row, w, hdr, Palette.muted, Palette.bg_inset, false, false);
            row += 1;
        }

        const dl = self.snapshotDownload();
        var idxs: [model_hub.OFFICIAL_CATALOG.len]usize = undefined;
        const count = self.catalogMatchIndices(&idxs);
        if (count == 0) {
            if (row < end) {
                buf.drawTextTruncated(x, row, w, "No catalog models match filter.", Palette.dim, Palette.bg_inset, false, false);
                row += 2;
            }
        } else {
            const reserve_bottom: usize = if (dl.active or self.last_pull_len > 0) 3 else 2;
            for (idxs[0..count], 0..) |cat_i, vis_i| {
                if (row + reserve_bottom >= end) break;
                const entry = model_hub.OFFICIAL_CATALOG[cat_i];
                const selected = (vis_i == self.catalog_idx);
                const rbg = if (selected) Palette.bg_select else Palette.bg_inset;
                const rfg = if (selected) Palette.npu_cyan_hi else Palette.text;
                buf.fillRect(@intCast(x), @intCast(row), @intCast(w), 1, ' ', rfg, rbg);

                const src_tag: []const u8 = if (entry.prebuilt_repo != null) "prebuilt .xdna" else if (entry.bf16_repo != null) "BF16 safetensors" else "local recipe";
                var lb: [192]u8 = undefined;
                const line = std.fmt.bufPrint(&lb, "{s} {s}  \u{00b7}  {s}  \u{00b7}  {s}  \u{00b7}  {s}", .{
                    if (selected) ">" else " ",
                    entry.name,
                    src_tag,
                    entry.serve_cmd,
                    entry.needs_kernels.label(),
                }) catch entry.name;
                buf.drawTextTruncated(x, row, w, line, rfg, rbg, selected, false);
                row += 1;
            }

            if (row + 1 < end and self.catalog_idx < count) {
                const sel = model_hub.OFFICIAL_CATALOG[idxs[self.catalog_idx]];
                buf.drawHLine(x, row, w, Palette.border, Palette.bg_inset);
                buf.drawTextTruncated(x, row + 1, w, sel.notes, Palette.muted, Palette.bg_inset, false, false);
                row += 2;
            }
        }

        if (row < end) {
            if (dl.active) {
                var pb: [224]u8 = undefined;
                buf.drawTextTruncated(x, row, w, formatPullProgressLine(&pb, dl), Palette.npu_cyan_hi, Palette.bg_inset, true, false);
            } else if (self.last_pull_len > 0) {
                var pb: [224]u8 = undefined;
                const line = std.fmt.bufPrint(&pb, "  [pull] {s}", .{self.last_pull_msg[0..self.last_pull_len]}) catch self.last_pull_msg[0..self.last_pull_len];
                buf.drawTextTruncated(x, row, w, line, if (self.last_pull_is_err) Palette.err else Palette.ok, Palette.bg_inset, false, false);
            }
        }
    }

    fn renderLocalPane(self: *const TuiApp, buf: *term.CellBuffer, x: usize, y: usize, w: usize, h: usize) void {
        var row = y;
        const end = y + h;

        if (row < end) {
            const filt = self.local_filter[0..self.local_filter_len];
            var hb: [160]u8 = undefined;
            const hdr = if (filt.len > 0)
                std.fmt.bufPrint(&hb, "Local Models ({s}) \u{00b7} Filter: \"{s}\"", .{ self.models_dir, filt }) catch "Local"
            else
                "Local Models (.xdna / .gguf / Safetensors) \u{00b7} Enter/s launch .xdna server";
            buf.drawTextTruncated(x, row, w, hdr, Palette.muted, Palette.bg_inset, false, false);
            row += 1;
        }

        const count = self.localRowCount();
        if (count == 0) {
            if (row + 1 < end) {
                buf.drawTextTruncated(x, row + 1, w, "No local models found. Press 2 to pull from Catalog & Pull.", Palette.dim, Palette.bg_inset, false, false);
            }
            return;
        }

        var vis_i: usize = 0;
        while (vis_i < count and row < end - 2) : (vis_i += 1) {
            const raw_i = self.filteredLocalIndex(vis_i) orelse break;
            const selected = (vis_i == self.local_idx);
            const rbg = if (selected) Palette.bg_select else Palette.bg_inset;
            const rfg = if (selected) Palette.npu_cyan_hi else Palette.text;
            buf.fillRect(@intCast(x), @intCast(row), @intCast(w), 1, ' ', rfg, rbg);

            var sz_b: [32]u8 = undefined;
            var lb: [192]u8 = undefined;
            if (self.opts.demo) {
                const dm = DEMO_MODELS[raw_i];
                const extra = dm.arch orelse (dm.st_model_type orelse "\u{2014}");
                const line = std.fmt.bufPrint(&lb, "{s} [{s}] {s} \u{00b7} {s} \u{00b7} {s}", .{
                    if (selected) ">" else " ",
                    dm.kind.label(),
                    dm.name,
                    formatBytesHuman(&sz_b, dm.size_bytes),
                    extra,
                }) catch dm.name;
                buf.drawTextTruncated(x, row, w, line, rfg, rbg, selected, false);
            } else {
                const lm = self.local_models[raw_i];
                const extra = lm.xdna_arch orelse (lm.safetensors_model_type orelse "\u{2014}");
                const line = std.fmt.bufPrint(&lb, "{s} [{s}] {s} \u{00b7} {s} \u{00b7} {s}", .{
                    if (selected) ">" else " ",
                    lm.kind.label(),
                    lm.name,
                    formatBytesHuman(&sz_b, lm.size_bytes),
                    extra,
                }) catch lm.name;
                buf.drawTextTruncated(x, row, w, line, rfg, rbg, selected, false);
            }
            row += 1;
        }
    }

    fn renderServerPane(self: *const TuiApp, buf: *term.CellBuffer, x: usize, y: usize, w: usize, h: usize) void {
        var row = y;
        const end = y + h;
        const info = self.activeServerInfo();

        if (row < end) {
            var b: [160]u8 = undefined;
            const pid_s = if (info.pid) |p| blk: {
                var pb: [24]u8 = undefined;
                break :blk std.fmt.bufPrint(&pb, "{d}", .{p}) catch "\u{2014}";
            } else "\u{2014}";
            buf.drawTextTruncated(x, row, w, std.fmt.bufPrint(&b, "Status: {s} \u{00b7} cmd: {s} \u{00b7} port: {d} \u{00b7} pid: {s}", .{
                info.state_label,
                info.cmd,
                info.port,
                pid_s,
            }) catch "", if (info.running) Palette.ok else Palette.muted, Palette.bg_inset, true, false);
            row += 1;
        }
        if (row < end) {
            var b: [160]u8 = undefined;
            const url_line = if (std.mem.eql(u8, info.cmd, "serve-music"))
                std.fmt.bufPrint(&b, "Music Studio Web UI: http://127.0.0.1:{d}/ (open in browser!)", .{if (info.port > 0) info.port else 9999}) catch ""
            else
                std.fmt.bufPrint(&b, "OpenAI Base URL: http://127.0.0.1:{d}/v1 (model: {s})", .{
                    if (info.port > 0) info.port else 9999,
                    info.model,
                }) catch "";
            buf.drawTextTruncated(x, row, w, url_line, Palette.npu_cyan_hi, Palette.bg_inset, false, false);
            row += 2;
        }

        if (!self.opts.demo and self.presets.items.len > 0) {
            if (row < end) {
                buf.drawTextTruncated(x, row, w, "Ready Presets (j/k select \u{00b7} Enter launch \u{00b7} c chat \u{00b7} C clear \u{00b7} x stop):", Palette.text, Palette.bg_inset, true, false);
                row += 1;
            }
            const has_chat = self.chat_history.items.len > 0 or self.last_chat_reply_len > 0;
            const max_preset_rows = if (has_chat and end > row + 9) @min(self.presets.items.len, (end - row) / 2) else (end - row);
            var shown_p: usize = 0;
            for (self.presets.items, 0..) |p, i| {
                if (row >= end or shown_p >= max_preset_rows) break;
                const selected = (i == self.preset_idx);
                const rbg = if (selected) Palette.bg_select else Palette.bg_inset;
                const rfg = if (selected) Palette.npu_cyan_hi else Palette.text;
                buf.fillRect(@intCast(x), @intCast(row), @intCast(w), 1, ' ', rfg, rbg);
                var sz_b: [32]u8 = undefined;
                var lb: [192]u8 = undefined;
                buf.drawTextTruncated(x, row, w, std.fmt.bufPrint(&lb, "{s} {s} ({s}) \u{00b7} {s}", .{
                    if (selected) ">" else " ",
                    p.title,
                    formatBytesHuman(&sz_b, p.size_bytes),
                    p.summary,
                }) catch p.title, rfg, rbg, selected, false);
                row += 1;
                shown_p += 1;
            }
            if (self.chat_history.items.len > 0 and row + 2 < end) {
                buf.drawHLine(x, row, w, Palette.border, Palette.bg_inset);
                row += 1;
                const avail_chat = end - row;
                const show_from = if (self.chat_history.items.len > 6) self.chat_history.items.len - 6 else 0;
                const wrap_w = if (w > 4) w - 2 else w;
                _ = avail_chat;
                for (self.chat_history.items[show_from..]) |turn| {
                    if (row >= end) break;
                    if (turn.is_user) {
                        var pb: [256]u8 = undefined;
                        buf.drawTextTruncated(x, row, w, std.fmt.bufPrint(&pb, "You > {s}", .{turn.content}) catch "You >", Palette.npu_cyan_hi, Palette.bg_inset, true, false);
                        row += 1;
                    } else {
                        if (turn.metrics.len > 0 and row < end) {
                            var mb: [200]u8 = undefined;
                            buf.drawTextTruncated(x, row, w, std.fmt.bufPrint(&mb, "TriHelix \u{00b7} {s}", .{turn.metrics}) catch turn.metrics, Palette.ok, Palette.bg_inset, true, false);
                            row += 1;
                        }
                        var it = std.mem.splitScalar(u8, turn.content, '\n');
                        while (it.next()) |ln| {
                            if (row >= end) break;
                            var off: usize = 0;
                            while (off < ln.len and row < end) {
                                const take = @min(ln.len - off, wrap_w);
                                buf.drawTextTruncated(x + 2, row, wrap_w, ln[off .. off + take], Palette.text, Palette.bg_inset, false, false);
                                off += take;
                                row += 1;
                            }
                            if (ln.len == 0 and row < end) row += 1;
                        }
                    }
                }
            } else if (self.last_chat_reply_len > 0 and row + 2 < end) {
                buf.drawHLine(x, row, w, Palette.border, Palette.bg_inset);
                row += 1;
                if (row < end) {
                    var pb: [192]u8 = undefined;
                    buf.drawTextTruncated(x, row, w, std.fmt.bufPrint(&pb, "You > {s}", .{self.last_chat_prompt[0..self.last_chat_prompt_len]}) catch "", Palette.npu_cyan_hi, Palette.bg_inset, false, false);
                    row += 1;
                }
                if (row < end and self.last_chat_metrics_len > 0) {
                    buf.drawTextTruncated(x, row, w, self.last_chat_metrics[0..self.last_chat_metrics_len], Palette.ok, Palette.bg_inset, true, false);
                    row += 1;
                }
                var it = std.mem.splitScalar(u8, self.last_chat_reply[0..self.last_chat_reply_len], '\n');
                while (it.next()) |ln| {
                    if (row >= end) break;
                    buf.drawTextTruncated(x + 2, row, if (w > 2) w - 2 else w, ln, Palette.text, Palette.bg_inset, false, false);
                    row += 1;
                }
            }
        } else {
            if (row < end) {
                buf.drawTextTruncated(x, row, w, "Select Serve Engine (j/k, Enter/s start, c chat, x stop, r restart):", Palette.text, Palette.bg_inset, true, false);
                row += 1;
            }

            for (SERVE_COMMANDS, 0..) |cmd, i| {
                if (row >= end) break;
                const selected = (i == self.server_cmd_idx);
                const rbg = if (selected) Palette.bg_select else Palette.bg_inset;
                const rfg = if (selected) Palette.npu_cyan_hi else Palette.muted;
                buf.fillRect(@intCast(x), @intCast(row), @intCast(w), 1, ' ', rfg, rbg);
                const def_port = process_mgr.defaultPortForServeCmd(cmd) catch 8080;
                var lb: [96]u8 = undefined;
                buf.drawTextTruncated(x, row, w, std.fmt.bufPrint(&lb, "{s} {s} (default :{d})", .{
                    if (selected) ">" else " ",
                    cmd,
                    def_port,
                }) catch cmd, rfg, rbg, selected, false);
                row += 1;
            }
        }
    }

    fn renderLogsPane(self: *const TuiApp, buf: *term.CellBuffer, x: usize, y: usize, w: usize, h: usize) void {
        var row = y;
        const end = y + h;
        const filt = self.log_filter[0..self.log_filter_len];

        // Compact HRX Hardware Probe summary header (visible in both 128x36 and 72x23 compact mode)
        if (row < end) {
            var npu_b: [32]u8 = undefined;
            const npu_txt = if (self.probe.npu_ok)
                std.fmt.bufPrint(&npu_b, "XDNA2 ({d} dev)", .{self.probe.npu_devices}) catch "XDNA2"
            else
                "0 dev (CPU fallback)";
            const abi_txt = if (self.probe.hrx_abi_len > 0) self.probe.abiSlice() else "\u{2014}";
            var pb1: [160]u8 = undefined;
            const probe_line1 = std.fmt.bufPrint(&pb1, "Probe: NPU {s} \u{00b7} HRX ABI {s}", .{ npu_txt, abi_txt }) catch "Probe";
            buf.drawTextTruncated(x, row, w, probe_line1, if (self.probe.npu_ok) Palette.npu_cyan_hi else Palette.igpu_amber_hi, Palette.bg_inset, true, false);
            row += 1;
        }
        if (row < end) {
            var thr_b: [24]u8 = undefined;
            const thr_txt = formatGroupedU64(&thr_b, self.probe.cpu_threads);
            const ktxt = if (self.kernels_dir) |k| std.fs.path.basename(k) else "\u{2014}";
            var pb2: [160]u8 = undefined;
            const probe_line2 = std.fmt.bufPrint(&pb2, "Host: {s} \u{00b7} {s} thr \u{00b7} Kernels: {s}", .{ self.probe.os_name, thr_txt, ktxt }) catch "Host";
            buf.drawTextTruncated(x, row, w, probe_line2, Palette.muted, Palette.bg_inset, false, false);
            row += 1;
        }

        if (row < end) {
            var hb: [160]u8 = undefined;
            const mode_s = if (self.auto_tail) "tailing" else "scrolled";
            const hdr = std.fmt.bufPrint(&hb, "Logs ({s}) \u{00b7} Filter: {s} \u{00b7} f filter \u{00b7} PgUp/PgDn/End scroll", .{
                mode_s,
                if (filt.len > 0) filt else "\u{2014}",
            }) catch "Logs";
            buf.drawTextTruncated(x, row, w, hdr, Palette.muted, Palette.bg_inset, false, false);
            row += 1;
        }

        const total_src: []const []const u8 = if (self.opts.demo) &DEMO_LOGS else self.server_logs;
        const avail_rows = if (end > row) end - row else 0;
        if (avail_rows == 0) return;

        // Collect matching line indices
        var match_count: usize = 0;
        for (total_src) |line| {
            if (containsIgnoreCase(line, filt)) match_count += 1;
        }
        if (match_count == 0) {
            buf.drawTextTruncated(x, row + 1, w, "No log lines captured yet.", Palette.dim, Palette.bg_inset, false, false);
            return;
        }

        const clamped_scroll = @min(self.log_scroll_from_bottom, match_count -| avail_rows);
        const start_match = (match_count -| avail_rows) -| clamped_scroll;
        var seen: usize = 0;
        for (total_src) |line| {
            if (!containsIgnoreCase(line, filt)) continue;
            if (seen >= start_match and row < end) {
                buf.drawTextTruncated(x, row, w, line, Palette.text, Palette.bg_inset, false, false);
                row += 1;
            }
            seen += 1;
        }
    }

    fn renderFooterDock(self: *const TuiApp, buf: *term.CellBuffer, x: usize, y: usize, w: usize) void {
        if (y >= buf.height) return;
        buf.fillRect(@intCast(x), @intCast(y), @intCast(w), @intCast(buf.height - y), ' ', Palette.text, Palette.bg_card);
        buf.drawHLine(x, y, w, Palette.border, Palette.bg_card);

        if (y + 1 >= buf.height) return;

        // Priority 1: Target-pinned confirmation strip
        if (self.confirm) |pin| {
            var cb: [192]u8 = undefined;
            const cstr = std.fmt.bufPrint(&cb, "CONFIRM {s} {s} ({s} \u{00b7} :{d})? [y/N]", .{
                pin.action.label(),
                pin.cmdSlice(),
                pin.modelSlice(),
                pin.port,
            }) catch "CONFIRM? [y/N]";
            buf.fillRect(@intCast(x), @intCast(y + 1), @intCast(w), 1, ' ', Palette.bg_void, Palette.igpu_amber);
            buf.drawTextTruncated(x + 1, y + 1, w - 2, cstr, Palette.bg_void, Palette.igpu_amber, true, false);
            return;
        }

        // Priority 2: Inline search / filter / quick chat input
        if (self.input_mode != .none) {
            const pfx: []const u8 = switch (self.input_mode) {
                .search => "Search (/): ",
                .log_filter => "Log Filter (f): ",
                .chat => "Quick Chat (c): ",
                .none => "",
            };
            var ib: [192]u8 = undefined;
            const istr = std.fmt.bufPrint(&ib, "{s}{s}_   (Enter send \u{00b7} Ctrl+U clear \u{00b7} Esc back)", .{
                pfx,
                self.input_buf[0..self.input_len],
            }) catch pfx;
            buf.drawTextTruncated(x + 1, y + 1, w - 2, istr, Palette.npu_cyan_hi, Palette.bg_card, true, false);
            return;
        }

        // Priority 3: Status message OR key legend
        const status = self.statusSlice();
        if (status.len > 0) {
            const fg = if (self.status_is_err) Palette.err else Palette.ok;
            buf.drawTextTruncated(x + 1, y + 1, w - 2, status, fg, Palette.bg_card, false, false);
        } else {
            const legend = "1-5/Tab views \u{00b7} j/k move \u{00b7} Enter launch preset \u{00b7} c chat \u{00b7} x/r stop/restart \u{00b7} / search \u{00b7} ? help \u{00b7} q quit";
            buf.drawTextTruncated(x + 1, y + 1, w - 2, legend, Palette.muted, Palette.bg_card, false, false);
        }
    }

    fn renderHelpOverlay(self: *const TuiApp, buf: *term.CellBuffer) void {
        _ = self;
        const mw: usize = @min(buf.width - 4, 66);
        const mh: usize = @min(buf.height - 4, 15);
        if (mw < 30 or mh < 10) return;
        const mx = (buf.width - mw) / 2;
        const my = (buf.height - mh) / 2;
        buf.drawBox(mx, my, mw, mh, "TriHelix TUI Help (Esc or ? to close)", Palette.border_active, Palette.npu_cyan_hi, Palette.bg_card);

        const lines = [_][]const u8{
            "1..5, Tab / Shift+Tab   Switch view",
            "j / k, Up / Down        Move selection or scroll logs",
            "Enter / s               Pull / Launch selected server",
            "x / r                   Stop / Restart (target-pinned confirm)",
            "/                       Filter Catalog or Local models",
            "f                       Filter Logs (literal, case-insensitive)",
            "PgUp / PgDn / End       Scroll logs / resume live tailing",
            "Space                   Pause or resume telemetry polling",
            "Esc                     Close modal -> clear filter -> Overview",
            "q / Ctrl+C              Stop spawned server & exit cleanly",
        };
        for (lines, 0..) |l, i| {
            if (my + 2 + i >= my + mh - 1) break;
            buf.drawTextTruncated(mx + 2, my + 2 + i, mw - 4, l, Palette.text, Palette.bg_card, false, false);
        }
    }

    pub fn renderPlain(self: *const TuiApp, width: u16, height: u16) ![]u8 {
        var cb = try term.CellBuffer.init(self.allocator, width, height);
        defer cb.deinit();
        self.render(&cb);
        return cb.renderToPlainBuffer(self.allocator);
    }

    pub fn renderAnsi(self: *const TuiApp, width: u16, height: u16) ![]u8 {
        var cb = try term.CellBuffer.init(self.allocator, width, height);
        defer cb.deinit();
        self.render(&cb);
        return cb.renderToAnsiBuffer(self.allocator, self.color_mode);
    }
};

// =============================================================================
// Public CLI Entrypoint (`trihelix tui ...`)
// =============================================================================

pub fn run(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    const opts = try parseTuiArgs(args);

    const caps = term.detectCapabilities(.{
        .color_mode_arg = opts.color_mode_arg,
        .alt_screen = opts.alt_screen,
    }, .{ .cols = 128, .rows = 36 });

    if (opts.snapshot_path == null and !caps.is_tty) {
        term.writeStderrAll("trihelix tui: interactive mode requires a TTY; pass --snapshot <path> for non-interactive output\n");
        return error.NotATerminal;
    }

    var app = try TuiApp.init(allocator, io, opts, caps.color_mode);
    defer app.deinit();

    // Snapshot mode: render 1 deterministic frame (128x36 or COLUMNSxLINES) without 4 KB cap and exit 0.
    if (opts.snapshot_path) |snap_path| {
        const snap_sz = term.queryEnvSizeOrDefault(.{ .cols = 128, .rows = 36 });
        const frame = try app.renderAnsi(snap_sz.cols, snap_sz.rows);
        defer allocator.free(frame);

        if (std.mem.eql(u8, snap_path, "-")) {
            term.writeStdoutAll(frame);
            term.writeStdoutAll("\n");
        } else {
            if (std.fs.path.dirname(snap_path)) |parent| {
                if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
            }
            var file = try std.Io.Dir.cwd().createFile(io, snap_path, .{ .truncate = true });
            defer file.close(io);
            try file.writeStreamingAll(io, frame);
        }
        return;
    }

    var tty = try term.Terminal.open(io, .{
        .color_mode_arg = opts.color_mode_arg,
        .alt_screen = opts.alt_screen,
    });
    defer tty.close();

    var sz = tty.currentSize();
    var cb = try term.CellBuffer.init(allocator, sz.cols, sz.rows);
    defer cb.deinit();

    var force_full = true;
    var last_poll_ns = std.Io.Clock.awake.now(io).toNanoseconds();

    while (!app.should_quit and !term.signalStopRequested()) {
        const new_sz = tty.currentSize();
        if (new_sz.cols != sz.cols or new_sz.rows != sz.rows) {
            sz = new_sz;
            try cb.resize(sz.cols, sz.rows);
            force_full = true;
        }

        app.render(&cb);
        try tty.flushDiff(allocator, &cb, force_full);
        force_full = false;

        if (tty.readKey(150)) |key| {
            if (key == .resize) {
                const rsz = tty.currentSize();
                if (rsz.cols != sz.cols or rsz.rows != sz.rows) {
                    sz = rsz;
                    try cb.resize(sz.cols, sz.rows);
                    force_full = true;
                }
            } else {
                app.handleKey(key);
            }
        }
        if (tty.eof_reached) app.should_quit = true;

        const now_ns = std.Io.Clock.awake.now(io).toNanoseconds();
        if (!app.polling_paused and now_ns - last_poll_ns >= 1_000_000_000) {
            last_poll_ns = now_ns;
            app.refreshAll();
        }
    }
}

// =============================================================================
// Unit & Integration Tests
// =============================================================================

test "telemetry formatting enforces em-dash for unavailable metrics and keeps real 0" {
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("\u{2014}", formatMetricInt(&buf, null));
    try std.testing.expectEqualStrings("0", formatMetricInt(&buf, 0));
    try std.testing.expectEqualStrings("1,210", formatMetricInt(&buf, 1210));
    try std.testing.expectEqualStrings("\u{2014}", formatMetricTokS(&buf, null));
    try std.testing.expectEqualStrings("\u{2014}", formatMetricTokS(&buf, -1.0));
    try std.testing.expectEqualStrings("\u{2014}", formatMetricTokS(&buf, std.math.nan(f64)));
    try std.testing.expectEqualStrings("0 tok/s", formatMetricTokS(&buf, 0.0));
    try std.testing.expectEqualStrings("1,210 tok/s", formatMetricTokS(&buf, 1210.4));
}

test "small-terminal guard (<72x23), compact (72x23), and full (128x36) demo snapshots" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var app = try TuiApp.init(a, io, .{ .demo = true }, .truecolor);
    defer app.deinit();

    // 1. Small terminal guard
    const small = try app.renderPlain(60, 20);
    defer a.free(small);
    try std.testing.expect(std.mem.indexOf(u8, small, "Terminal too small") != null);
    try std.testing.expect(std.mem.indexOf(u8, small, "72x23") != null);

    // 2. Compact 72x23 layout
    const compact = try app.renderPlain(72, 23);
    defer a.free(compact);
    try std.testing.expect(std.mem.indexOf(u8, compact, "1 Overview") != null);
    try std.testing.expect(std.mem.indexOf(u8, compact, "[ready]") != null);

    // 3. Full 128x36 layout (ANSI > 4096 bytes + TrueColor '▀' emblem + honest '—' and '0')
    const full_plain = try app.renderPlain(128, 36);
    defer a.free(full_plain);
    try std.testing.expect(std.mem.indexOf(u8, full_plain, "TriHelix v1.0.0") != null);
    try std.testing.expect(std.mem.indexOf(u8, full_plain, "Dec 142 \u{00b7} Pre 1,210") != null);
    try std.testing.expect(std.mem.indexOf(u8, full_plain, "Decode 142 tok/s \u{00b7} Prefill 1,210 tok/s") != null);
    try std.testing.expect(std.mem.indexOf(u8, full_plain, "Conn 2 \u{00b7} Wait 0") != null);
    try std.testing.expect(std.mem.indexOf(u8, full_plain, "VRAM: \u{2014}") != null);
    try std.testing.expect(std.mem.indexOf(u8, full_plain, "Qwen4-35B-A3B") != null);

    const full_ansi = try app.renderAnsi(128, 36);
    defer a.free(full_ansi);
    try std.testing.expect(full_ansi.len > 4096);
    try std.testing.expect(std.mem.indexOf(u8, full_ansi, "\u{2580}") != null);

    // 4. Long active-server pill (>32 chars) renders in sidebar row 32 (line index 31)
    var line_it = std.mem.splitScalar(u8, full_plain, '\n');
    var line_idx: usize = 0;
    var row32: []const u8 = "";
    while (line_it.next()) |ln| : (line_idx += 1) {
        if (line_idx == 31) {
            row32 = ln;
            break;
        }
    }
    try std.testing.expect(std.mem.indexOf(u8, row32, ":8085 \u{00b7} Cascade3") != null);

    // 5. Compact 72x23 View 5 (Logs & Probe) renders HRX probe summary header
    app.handleKey(.{ .char = '5' });
    const compact_logs = try app.renderPlain(72, 23);
    defer a.free(compact_logs);
    try std.testing.expect(std.mem.indexOf(u8, compact_logs, "Probe: NPU XDNA2 (1 dev)") != null);
    try std.testing.expect(std.mem.indexOf(u8, compact_logs, "HRX ABI 1.4.0") != null);
    try std.testing.expect(std.mem.indexOf(u8, compact_logs, "24 thr") != null);
    try std.testing.expect(std.mem.indexOf(u8, compact_logs, "Kernels:") != null);
}

fn testSetEnv(name: [*:0]const u8, val: ?[*:0]const u8) void {
    if (comptime hrx.is_windows) {
        const k32 = struct {
            extern "kernel32" fn SetEnvironmentVariableA(lpName: [*:0]const u8, lpValue: ?[*:0]const u8) callconv(.winapi) hrx.win.BOOL;
        };
        _ = k32.SetEnvironmentVariableA(name, val);
    } else if (comptime hrx.is_linux) {
        const cenv = struct {
            extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
            extern "c" fn unsetenv(name: [*:0]const u8) c_int;
        };
        if (val) |v| {
            _ = cenv.setenv(name, v, 1);
        } else {
            _ = cenv.unsetenv(name);
        }
    }
}

test "dl_state live progress & completion rendering in Overview and Catalog snapshots" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    const tmp_z = try std.fs.path.joinZ(a, &.{tmp_abs});
    defer a.free(tmp_z);
    testSetEnv("TRIHELIX_MODELS_DIR", tmp_z.ptr);
    defer testSetEnv("TRIHELIX_MODELS_DIR", null);

    var app = try TuiApp.init(a, io, .{ .demo = false }, .mono);
    defer app.deinit();

    // Simulate active background pull
    {
        app.dl_state.mu.lockUncancelable(io);
        defer app.dl_state.mu.unlock(io);
        app.dl_state.active = true;
        app.dl_state.finished = false;
        const lbl = "qwen4-35b-a3b";
        @memcpy(app.dl_state.label[0..lbl.len], lbl);
        app.dl_state.label_len = lbl.len;
        const fnm = "Qwen4-35B-A3B.xdna";
        @memcpy(app.dl_state.current_file[0..fnm.len], fnm);
        app.dl_state.current_file_len = fnm.len;
        app.dl_state.bytes_done = 512 * 1024 * 1024;
        app.dl_state.bytes_total = 1024 * 1024 * 1024;
    }

    const ov_live = try app.renderPlain(128, 36);
    defer a.free(ov_live);
    try std.testing.expect(std.mem.indexOf(u8, ov_live, "[pull] qwen4-35b-a3b") != null);
    try std.testing.expect(std.mem.indexOf(u8, ov_live, "50%") != null);
    try std.testing.expect(std.mem.indexOf(u8, ov_live, "512.0 MiB / 1.00 GiB") != null);
    try std.testing.expect(std.mem.indexOf(u8, ov_live, "Qwen4-35B-A3B.xdna") != null);

    app.active_view = .catalog;
    const cat_live = try app.renderPlain(128, 36);
    defer a.free(cat_live);
    try std.testing.expect(std.mem.indexOf(u8, cat_live, "[pull] qwen4-35b-a3b") != null);
    try std.testing.expect(std.mem.indexOf(u8, cat_live, "50%") != null);
    try std.testing.expect(std.mem.indexOf(u8, cat_live, "Qwen4-35B-A3B.xdna") != null);

    // Simulate successful completion and verify refreshAll consumes dl_state
    {
        app.dl_state.mu.lockUncancelable(io);
        defer app.dl_state.mu.unlock(io);
        app.dl_state.active = false;
        app.dl_state.finished = true;
        app.dl_state.ok = true;
    }
    app.refreshAll();
    try std.testing.expect(!app.dl_state.active);
    try std.testing.expect(!app.dl_state.finished);
    try std.testing.expect(!app.status_is_err);
    try std.testing.expect(std.mem.indexOf(u8, app.status_msg[0..app.status_len], "Pull complete: qwen4-35b-a3b") != null);

    app.active_view = .overview;
    const ov_done = try app.renderPlain(128, 36);
    defer a.free(ov_done);
    try std.testing.expect(std.mem.indexOf(u8, ov_done, "Pull complete: qwen4-35b-a3b") != null);

    app.active_view = .catalog;
    const cat_done = try app.renderPlain(128, 36);
    defer a.free(cat_done);
    try std.testing.expect(std.mem.indexOf(u8, cat_done, "Pull complete: qwen4-35b-a3b") != null);

    // Simulate failed completion and verify error status propagation
    {
        app.dl_state.mu.lockUncancelable(io);
        defer app.dl_state.mu.unlock(io);
        app.dl_state.active = false;
        app.dl_state.finished = true;
        app.dl_state.ok = false;
        const em = "NetworkTimeout";
        @memcpy(app.dl_state.err_buf[0..em.len], em);
        app.dl_state.err_len = em.len;
    }
    app.refreshAll();
    try std.testing.expect(!app.dl_state.finished);
    try std.testing.expect(app.status_is_err);
    try std.testing.expect(std.mem.indexOf(u8, app.status_msg[0..app.status_len], "Pull failed (qwen4-35b-a3b): NetworkTimeout") != null);
}

test "resolveSelectedXdnaModel respects local_filter for startSelectedServer" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    const tmp_z = try std.fs.path.joinZ(a, &.{tmp_abs});
    defer a.free(tmp_z);
    testSetEnv("TRIHELIX_MODELS_DIR", tmp_z.ptr);
    defer testSetEnv("TRIHELIX_MODELS_DIR", null);

    var app = try TuiApp.init(a, io, .{ .demo = false }, .mono);
    defer app.deinit();

    model_hub.freeLocalModels(a, app.local_models);
    const items = try a.alloc(model_hub.LocalModelEntry, 2);
    items[0] = .{
        .name = try a.dupe(u8, "Alpha-Q4.xdna"),
        .path = try a.dupe(u8, "/tmp/Alpha-Q4.xdna"),
        .kind = .xdna,
        .size_bytes = 1024,
        .xdna_arch = try a.dupe(u8, "qwen4"),
    };
    items[1] = .{
        .name = try a.dupe(u8, "Beta-Cascade3.xdna"),
        .path = try a.dupe(u8, "/tmp/Beta-Cascade3.xdna"),
        .kind = .xdna,
        .size_bytes = 2048,
        .xdna_arch = try a.dupe(u8, "cascade3"),
    };
    app.local_models = items;
    app.local_idx = 0;

    // Without filter: index 0 selects Alpha
    try std.testing.expectEqualStrings("/tmp/Alpha-Q4.xdna", app.resolveSelectedXdnaModel().?);

    // With local_filter = "beta": index 0 in filtered list must resolve to Beta
    const f = "beta";
    @memcpy(app.local_filter[0..f.len], f);
    app.local_filter_len = f.len;
    try std.testing.expectEqual(@as(usize, 1), app.localRowCount());
    try std.testing.expectEqual(@as(usize, 1), app.filteredLocalIndex(0).?);
    try std.testing.expectEqualStrings("/tmp/Beta-Cascade3.xdna", app.resolveSelectedXdnaModel().?);
}

test "Vim/CUA navigation, filters, target-pinned confirm strip, and layered Esc" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var app = try TuiApp.init(a, io, .{ .demo = true }, .mono);
    defer app.deinit();

    // 1-5 and Tab/Shift+Tab switch views
    app.handleKey(.{ .char = '2' });
    try std.testing.expectEqual(View.catalog, app.active_view);
    app.handleKey(.tab);
    try std.testing.expectEqual(View.local, app.active_view);
    app.handleKey(.backtab);
    try std.testing.expectEqual(View.catalog, app.active_view);

    // j/k move selection
    try std.testing.expectEqual(@as(usize, 0), app.catalog_idx);
    app.handleKey(.{ .char = 'j' });
    try std.testing.expectEqual(@as(usize, 1), app.catalog_idx);
    app.handleKey(.up);
    try std.testing.expectEqual(@as(usize, 0), app.catalog_idx);

    // '/' search filter narrows catalog
    app.handleKey(.{ .char = '/' });
    try std.testing.expectEqual(InputMode.search, app.input_mode);
    for ("gemma") |ch| app.handleKey(.{ .char = ch });
    app.handleKey(.enter);
    try std.testing.expectEqual(InputMode.none, app.input_mode);
    const cat_plain = try app.renderPlain(128, 36);
    defer a.free(cat_plain);
    try std.testing.expect(std.mem.indexOf(u8, cat_plain, "EmbeddingGemma-2") != null);
    try std.testing.expect(std.mem.indexOf(u8, cat_plain, "Qwen4-35B-A3B") == null);

    // Layered Esc: clears filter first, then returns to Overview on second Esc
    app.handleKey(.esc);
    try std.testing.expectEqual(@as(usize, 0), app.catalog_filter_len);
    try std.testing.expectEqual(View.catalog, app.active_view);
    app.handleKey(.esc);
    try std.testing.expectEqual(View.overview, app.active_view);

    // 'f' literal case-insensitive log filter + PgUp/PgDn/End
    app.handleKey(.{ .char = 'f' });
    for ("NPU") |ch| app.handleKey(.{ .char = ch });
    app.handleKey(.enter);
    try std.testing.expectEqual(View.logs, app.active_view);
    const logs_plain = try app.renderPlain(128, 36);
    defer a.free(logs_plain);
    try std.testing.expect(std.mem.indexOf(u8, logs_plain, "Cascade3 NPU hybrid runtime ready") != null);
    try std.testing.expect(std.mem.indexOf(u8, logs_plain, "verified Cascade3-30B-A3B-Q4.xdna") == null);

    app.handleKey(.page_up);
    try std.testing.expect(!app.auto_tail);
    app.handleKey(.end);
    try std.testing.expect(app.auto_tail);

    // Space toggles polling pause
    app.handleKey(.{ .char = ' ' });
    try std.testing.expect(app.polling_paused);
    app.handleKey(.{ .char = ' ' });
    try std.testing.expect(!app.polling_paused);

    // '?' help overlay + Esc closes it
    app.handleKey(.{ .char = '?' });
    try std.testing.expect(app.show_help);
    const help_plain = try app.renderPlain(128, 36);
    defer a.free(help_plain);
    try std.testing.expect(std.mem.indexOf(u8, help_plain, "TriHelix TUI Help") != null);
    app.handleKey(.esc);
    try std.testing.expect(!app.show_help);

    // Target-pinned confirmation strip: moving selection cannot retarget
    app.handleKey(.{ .char = '4' });
    app.handleKey(.{ .char = 'x' });
    try std.testing.expect(app.confirm != null);
    try std.testing.expectEqualStrings("serve-cascade3", app.confirm.?.cmdSlice());
    app.handleKey(.down); // ignored while confirm strip is pinned!
    try std.testing.expectEqualStrings("serve-cascade3", app.confirm.?.cmdSlice());
    app.handleKey(.{ .char = 'y' });
    try std.testing.expect(app.confirm == null);
    try std.testing.expect(!app.demo_server_running);

    // 'q' quits cleanly
    app.handleKey(.{ .char = 'q' });
    try std.testing.expect(app.should_quit);
}

test "tui.run --demo --snapshot writes full untruncated frame (>4 KB) to file" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    const out_path = try std.fs.path.join(a, &.{ tmp_abs, "snap.ansi" });
    defer a.free(out_path);

    try run(a, io, &.{ "--demo", "--color", "truecolor", "--snapshot", out_path });

    const data = try std.Io.Dir.cwd().readFileAlloc(io, out_path, a, .limited(1024 * 1024));
    defer a.free(data);
    try std.testing.expect(data.len > 4096);
    try std.testing.expect(std.mem.indexOf(u8, data, "TriHelix") != null);
    try std.testing.expect(std.mem.indexOf(u8, data, "\u{2580}") != null);
}

test "selectServeCommand and selectServeCommandForArch map all 8 families accurately" {
    try std.testing.expectEqualStrings("serve", SERVE_COMMANDS[TuiApp.selectServeCommandForArch("qwen4exp")]);
    try std.testing.expectEqualStrings("serve-cascade3", SERVE_COMMANDS[TuiApp.selectServeCommandForArch("nemotron_h_cascade3")]);
    try std.testing.expectEqualStrings("serve-lfm3", SERVE_COMMANDS[TuiApp.selectServeCommandForArch("lfm3")]);
    try std.testing.expectEqualStrings("serve-inkling2", SERVE_COMMANDS[TuiApp.selectServeCommandForArch("inkling2")]);
    try std.testing.expectEqualStrings("serve-hymt", SERVE_COMMANDS[TuiApp.selectServeCommandForArch("hunyuan_mt")]);
    try std.testing.expectEqualStrings("serve-decision", SERVE_COMMANDS[TuiApp.selectServeCommandForArch("clef_flash")]);
    try std.testing.expectEqualStrings("serve-decision", SERVE_COMMANDS[TuiApp.selectServeCommandForArch("kev")]);
    try std.testing.expectEqualStrings("serve-embed", SERVE_COMMANDS[TuiApp.selectServeCommandForArch("embeddinggemma2")]);
    try std.testing.expectEqualStrings("serve-music", SERVE_COMMANDS[TuiApp.selectServeCommandForArch("ace_music_lm")]);
}

test "sendQuickChat rejects non-chat engines with clear guidance" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var app = try TuiApp.init(a, io, .{ .demo = true }, .mono);
    defer app.deinit();

    app.demo_server_running = true;
    app.demo_server_port = 9999;

    app.demo_server_cmd = "serve-music";
    app.sendQuickChat("hello");
    try std.testing.expect(app.status_is_err);
    try std.testing.expect(std.mem.indexOf(u8, app.statusSlice(), "Music Studio") != null);

    app.demo_server_cmd = "serve-embed";
    app.sendQuickChat("hello");
    try std.testing.expect(app.status_is_err);
    try std.testing.expect(std.mem.indexOf(u8, app.statusSlice(), "/v1/embeddings") != null);

    app.demo_server_cmd = "serve-decision";
    app.sendQuickChat("hello");
    try std.testing.expect(app.status_is_err);
    try std.testing.expect(std.mem.indexOf(u8, app.statusSlice(), "/v1/systemone") != null);
}
