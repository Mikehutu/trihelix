//! `process_mgr` — Cross-Platform Subprocess Manager for `trihelix serve*`.
//!
//! Features:
//!   - Bounded, thread-safe `LogRing` with unsafe control-character stripping.
//!   - Cross-platform binary resolution (`TRIHELIX_BIN` -> exe sibling -> `PATH`).
//!   - Concurrent `stdout` + `stderr` pipe reader threads (prevents pipe buffer deadlock).
//!   - `ServerManager` with exact per-command signatures, port-conflict detection, `/health` polling,
//!     and clean cross-platform termination (`TerminateProcess` on Windows; `SIGTERM` + `waitpid(WNOHANG)`
//!     3s poll + `SIGKILL` fallback on Linux — never `Child.kill(io)`).
//!   - Crash-safe hardware `probeSummary`.

const std = @import("std");
const builtin = @import("builtin");
const hrx = @import("hrx.zig");
const model_hub = @import("model_hub.zig");

const win_proc = if (hrx.is_windows) struct {
    pub extern "kernel32" fn GetModuleFileNameA(hModule: ?hrx.win.HANDLE, lpFilename: [*]u8, nSize: u32) callconv(.winapi) u32;
    pub extern "kernel32" fn TerminateProcess(hProcess: hrx.win.HANDLE, uExitCode: u32) callconv(.winapi) hrx.win.BOOL;
    pub extern "kernel32" fn GetExitCodeProcess(hProcess: hrx.win.HANDLE, lpExitCode: *u32) callconv(.winapi) hrx.win.BOOL;
    pub const STILL_ACTIVE: u32 = 259;
    pub const WAIT_OBJECT_0: u32 = 0;
} else struct {};

// =============================================================================
// Bounded Thread-Safe LogRing
// =============================================================================

pub const LogRing = struct {
    pub const MAX_LINES: usize = 512;
    pub const MAX_LINE_BYTES: usize = 1024;

    allocator: std.mem.Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    lines: [MAX_LINES]?[]u8 = @splat(null),
    head: usize = 0,
    len: usize = 0,
    seq: u64 = 0,
    partial: [MAX_LINE_BYTES]u8 = undefined,
    partial_len: usize = 0,
    esc_state: enum { normal, esc, csi } = .normal,

    pub fn init(allocator: std.mem.Allocator, io: std.Io) LogRing {
        return .{
            .allocator = allocator,
            .io = io,
        };
    }

    pub fn deinit(self: *LogRing) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (&self.lines) |*slot| {
            if (slot.*) |s| {
                self.allocator.free(s);
                slot.* = null;
            }
        }
        self.len = 0;
        self.head = 0;
        self.partial_len = 0;
    }

    fn commitLineLocked(self: *LogRing) void {
        const line = self.partial[0..self.partial_len];
        const copy = self.allocator.dupe(u8, line) catch {
            self.partial_len = 0;
            return;
        };
        if (self.len < MAX_LINES) {
            const idx = (self.head + self.len) % MAX_LINES;
            self.lines[idx] = copy;
            self.len += 1;
        } else {
            if (self.lines[self.head]) |old| self.allocator.free(old);
            self.lines[self.head] = copy;
            self.head = (self.head + 1) % MAX_LINES;
        }
        self.seq += 1;
        self.partial_len = 0;
    }

    pub fn pushBytes(self: *LogRing, raw: []const u8) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        for (raw) |c| {
            switch (self.esc_state) {
                .esc => {
                    if (c == '[') {
                        self.esc_state = .csi;
                        continue;
                    }
                    self.esc_state = .normal;
                    if (c != '\n') continue;
                },
                .csi => {
                    if ((c >= '@' and c <= '~') or c == '\n') {
                        self.esc_state = .normal;
                    }
                    if (c != '\n') continue;
                },
                .normal => {},
            }
            if (c == 0x1B) {
                self.esc_state = .esc;
                continue;
            }
            if (c == '\n') {
                self.commitLineLocked();
                continue;
            }
            if (c == '\r') continue;
            // Strip unsafe control characters (keep printable ASCII/UTF-8 and \t)
            if (c < 0x20 and c != '\t') continue;
            if (c == 0x7F) continue;

            if (self.partial_len >= MAX_LINE_BYTES) {
                self.commitLineLocked();
            }
            self.partial[self.partial_len] = c;
            self.partial_len += 1;
        }
    }

    pub fn pushLine(self: *LogRing, line: []const u8) void {
        self.pushBytes(line);
        self.pushBytes("\n");
    }

    pub fn flushPartial(self: *LogRing) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.partial_len > 0) self.commitLineLocked();
    }

    pub fn snapshot(self: *LogRing, allocator: std.mem.Allocator, max_lines: usize) ![][]u8 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        const count = if (max_lines == 0 or max_lines >= self.len) self.len else max_lines;
        const start_off = self.len - count;
        const out = try allocator.alloc([]u8, count);
        var filled: usize = 0;
        errdefer {
            for (out[0..filled]) |s| allocator.free(s);
            allocator.free(out);
        }
        for (0..count) |i| {
            const idx = (self.head + start_off + i) % MAX_LINES;
            const src = self.lines[idx] orelse "";
            out[i] = try allocator.dupe(u8, src);
            filled += 1;
        }
        return out;
    }

    pub fn freeSnapshot(allocator: std.mem.Allocator, lines: [][]u8) void {
        for (lines) |l| allocator.free(l);
        allocator.free(lines);
    }

    pub fn lineCount(self: *LogRing) usize {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.len;
    }

    pub fn totalSeq(self: *LogRing) u64 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.seq;
    }
};

// =============================================================================
// Executable Resolution & Environment Helpers
// =============================================================================

pub const BinKind = enum {
    trihelix,
};

fn fileExists(io: std.Io, path: []const u8) bool {
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    return st.kind == .file;
}

pub fn resolveBinary(allocator: std.mem.Allocator, io: std.Io, kind: BinKind) ![]u8 {
    var env_buf: [2048]u8 = undefined;
    const env_name: [*:0]const u8 = switch (kind) {
        .trihelix => "TRIHELIX_BIN",
    };
    if (hrx.getEnvCompat(env_name, &env_buf)) |v| {
        if (v.len > 0) return allocator.dupe(u8, v);
    }

    const base_name = switch (kind) {
        .trihelix => if (comptime hrx.is_windows) "trihelix.exe" else "trihelix",
    };

    // Sibling of current executable
    if (comptime hrx.is_windows) {
        var mod_buf: [2048]u8 = undefined;
        const mlen = win_proc.GetModuleFileNameA(null, &mod_buf, mod_buf.len);
        if (mlen > 0 and mlen < mod_buf.len) {
            if (std.fs.path.dirname(mod_buf[0..mlen])) |dir| {
                const cand = try std.fs.path.join(allocator, &.{ dir, base_name });
                if (fileExists(io, cand)) return cand;
                allocator.free(cand);
            }
        }
    } else {
        var exe_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        if (std.process.executableDirPath(io, &exe_buf)) |dir_len| {
            const exe_dir = exe_buf[0..dir_len];
            const cand = try std.fs.path.join(allocator, &.{ exe_dir, base_name });
            if (fileExists(io, cand)) return cand;
            allocator.free(cand);
        } else |_| {}
    }

    return allocator.dupe(u8, base_name);
}

fn cloneProcessEnvMap(allocator: std.mem.Allocator) !std.process.Environ.Map {
    if (comptime hrx.is_windows) {
        const env: std.process.Environ = .{ .block = .{ .use_global = true } };
        return env.createMap(allocator);
    } else if (comptime hrx.is_linux) {
        var map = std.process.Environ.Map.init(allocator);
        errdefer map.deinit();
        var i: usize = 0;
        while (std.c.environ[i]) |entry| : (i += 1) {
            const s = std.mem.span(entry);
            if (std.mem.indexOfScalar(u8, s, '=')) |eq| {
                try map.put(s[0..eq], s[eq + 1 ..]);
            }
        }
        return map;
    } else {
        return std.process.Environ.Map.init(allocator);
    }
}

// =============================================================================
// Concurrent Pipe Draining & Safe Child Termination
// =============================================================================

const PipeDrainCtx = struct {
    file: std.Io.File,
    io: std.Io,
    ring: *LogRing,
};

fn drainPipeThreadFn(ctx: *PipeDrainCtx) void {
    var buf: [4096]u8 = undefined;
    while (true) {
        var iov = [1][]u8{&buf};
        const n = ctx.file.readStreaming(ctx.io, &iov) catch break;
        if (n == 0) break;
        ctx.ring.pushBytes(buf[0..n]);
    }
    ctx.ring.flushPartial();
}

/// Polls child exit status without blocking. Returns null if still running.
fn pollChildExitNonBlocking(child: *std.process.Child) ?std.process.Child.Term {
    const id = child.id orelse return .{ .exited = 0 };
    if (comptime hrx.is_windows) {
        const wres = hrx.win.WaitForSingleObject(id, 0);
        if (wres == win_proc.WAIT_OBJECT_0) {
            var code: u32 = 0;
            _ = win_proc.GetExitCodeProcess(id, &code);
            return .{ .exited = @truncate(code) };
        }
        return null;
    } else if (comptime hrx.is_linux) {
        var status: c_int = 0;
        while (true) {
            const rc = std.posix.system.waitpid(id, &status, std.posix.W.NOHANG);
            if (rc == 0) return null;
            if (rc == id) {
                child.id = null;
                return posixStatusToTerm(@bitCast(status));
            }
            const err = std.posix.errno(rc);
            if (err == .INTR) continue;
            child.id = null;
            return .{ .unknown = 0 };
        }
    } else {
        return null;
    }
}

fn posixStatusToTerm(status: u32) std.process.Child.Term {
    if (comptime !hrx.is_linux) return .{ .unknown = status };
    if (std.posix.W.IFEXITED(status)) {
        return .{ .exited = std.posix.W.EXITSTATUS(status) };
    } else if (std.posix.W.IFSIGNALED(status)) {
        return .{ .signal = std.posix.W.TERMSIG(status) };
    } else if (std.posix.W.IFSTOPPED(status)) {
        return .{ .stopped = std.posix.W.STOPSIG(status) };
    }
    return .{ .unknown = status };
}

fn closeChildPipes(child: *std.process.Child, io: std.Io) void {
    if (child.stdin) |f| {
        f.close(io);
        child.stdin = null;
    }
    if (child.stdout) |f| {
        f.close(io);
        child.stdout = null;
    }
    if (child.stderr) |f| {
        f.close(io);
        child.stderr = null;
    }
}

fn cleanupChildHandlesAfterWait(child: *std.process.Child, io: std.Io) void {
    if (comptime hrx.is_windows) {
        if (child.id) |h| {
            _ = hrx.win.CloseHandle(h);
            child.id = null;
        }
        _ = hrx.win.CloseHandle(child.thread_handle);
        child.thread_handle = undefined;
    } else {
        child.id = null;
    }
    closeChildPipes(child, io);
}

/// Cleanly terminates a child process without blocking indefinitely.
/// - Windows: `TerminateProcess` + `WaitForSingleObject`, then joins reader threads & closes handles.
/// - Linux: sends `SIGTERM`, polls `waitpid(WNOHANG)` up to `grace_ms`, falls back to `SIGKILL` + `waitpid`,
///   then joins reader threads & closes pipes. Never calls `std.process.Child.kill(io)`.
pub fn terminateChildCleanly(
    child: *std.process.Child,
    io: std.Io,
    stdout_thr: ?std.Thread,
    stderr_thr: ?std.Thread,
    grace_ms: u32,
) std.process.Child.Term {
    var term: std.process.Child.Term = .{ .exited = 0 };

    if (child.id) |id| {
        if (comptime hrx.is_windows) {
            _ = win_proc.TerminateProcess(id, 1);
            _ = hrx.win.WaitForSingleObject(id, @max(grace_ms, 1000));
            var code: u32 = 1;
            _ = win_proc.GetExitCodeProcess(id, &code);
            term = .{ .exited = @truncate(code) };
        } else if (comptime hrx.is_linux) {
            std.posix.kill(id, .TERM) catch {};

            var elapsed_ms: u32 = 0;
            const step_ms: u32 = 25;
            var reaped = false;
            while (elapsed_ms < grace_ms) {
                var status: c_int = 0;
                const rc = std.posix.system.waitpid(id, &status, std.posix.W.NOHANG);
                if (rc == id) {
                    term = posixStatusToTerm(@bitCast(status));
                    reaped = true;
                    break;
                }
                if (rc < 0) {
                    const err = std.posix.errno(rc);
                    if (err == .INTR) continue;
                    reaped = true;
                    break;
                }
                io.sleep(.fromMilliseconds(step_ms), .awake) catch {};
                elapsed_ms += step_ms;
            }

            if (!reaped) {
                std.posix.kill(id, .KILL) catch {};
                var status: c_int = 0;
                while (true) {
                    const rc = std.posix.system.waitpid(id, &status, 0);
                    if (rc == id) {
                        term = posixStatusToTerm(@bitCast(status));
                        break;
                    }
                    if (rc < 0 and std.posix.errno(rc) == .INTR) continue;
                    break;
                }
            }
            child.id = null;
        }
    }

    if (stdout_thr) |t| t.join();
    if (stderr_thr) |t| t.join();
    cleanupChildHandlesAfterWait(child, io);
    return term;
}

// =============================================================================
// Background Job Status & Managed Server Controller (`trihelix serve*`)
// =============================================================================

pub const JobState = enum {
    queued,
    running,
    succeeded,
    failed,

    pub fn label(self: JobState) []const u8 {
        return switch (self) {
            .queued => "queued",
            .running => "running",
            .succeeded => "succeeded",
            .failed => "failed",
        };
    }
};
// =============================================================================

pub const ServerState = enum {
    stopped,
    starting,
    ready,
    degraded,
    crashed,

    pub fn label(self: ServerState) []const u8 {
        return switch (self) {
            .stopped => "stopped",
            .starting => "starting",
            .ready => "ready",
            .degraded => "degraded",
            .crashed => "crashed",
        };
    }
};

pub const ServerStartOptions = struct {
    serve_cmd: []const u8,
    model_path: []const u8,
    aux_path: ?[]const u8 = null,
    head_path: ?[]const u8 = null,
    dit_path: ?[]const u8 = null,
    vae_path: ?[]const u8 = null,
    dflash_path: ?[]const u8 = null,
    kernels_dir: ?[]const u8 = null,
    kernels_b16_dir: ?[]const u8 = null,
    host: []const u8 = "127.0.0.1",
    port: u16 = 0,
    cascade3_npu_dir: ?[]const u8 = null,
    hymt_fast_decode: ?bool = null,
    threads: ?u32 = null,
    no_npu: bool = false,
};

pub const BuiltServeCommand = struct {
    argv: [][]u8,
    port: u16,
    host: []u8,
    cascade3_npu_dir: ?[]u8,
    kernels_b16_dir: ?[]u8,
    dflash_path: ?[]u8,
    hymt_fast_decode: ?bool,
    threads: ?u32,
    no_npu: bool,

    pub fn deinit(self: *BuiltServeCommand, allocator: std.mem.Allocator) void {
        for (self.argv) |a| allocator.free(a);
        allocator.free(self.argv);
        allocator.free(self.host);
        if (self.cascade3_npu_dir) |d| allocator.free(d);
        if (self.kernels_b16_dir) |d| allocator.free(d);
        if (self.dflash_path) |d| allocator.free(d);
    }
};

pub fn defaultPortForServeCmd(serve_cmd: []const u8) !u16 {
    if (std.mem.eql(u8, serve_cmd, "serve")) return 8080;
    if (std.mem.eql(u8, serve_cmd, "serve-inkling2")) return 8080;
    if (std.mem.eql(u8, serve_cmd, "serve-hymt")) return 8082;
    if (std.mem.eql(u8, serve_cmd, "serve-decision")) return 8082;
    if (std.mem.eql(u8, serve_cmd, "serve-cascade3")) return 8085;
    if (std.mem.eql(u8, serve_cmd, "serve-embed")) return 8086;
    if (std.mem.eql(u8, serve_cmd, "serve-lfm3")) return 8087;
    if (std.mem.eql(u8, serve_cmd, "serve-music")) return 8099;
    return error.UnknownServeCommand;
}

pub fn probeHostForConnect(host: []const u8) []const u8 {
    if (host.len == 0 or
        std.mem.eql(u8, host, "0.0.0.0") or
        std.mem.eql(u8, host, "::") or
        std.mem.eql(u8, host, "[::]") or
        std.mem.eql(u8, host, "*"))
    {
        return "127.0.0.1";
    }
    return host;
}

fn validateArgSafe(s: []const u8) !void {
    for (s) |c| {
        if (c == 0 or c < 0x20 or c == 0x7F) return error.InvalidArgumentCharacter;
    }
}

pub fn buildServeArgs(allocator: std.mem.Allocator, bin_path: []const u8, opts: ServerStartOptions) !BuiltServeCommand {
    const def_port = try defaultPortForServeCmd(opts.serve_cmd);
    const port: u16 = if (opts.port == 0) def_port else opts.port;
    const host_in = if (opts.host.len == 0) "127.0.0.1" else opts.host;
    try validateArgSafe(opts.model_path);
    try validateArgSafe(host_in);
    if (opts.model_path.len == 0) return error.MissingModelPath;

    const port_str = try std.fmt.allocPrint(allocator, "{d}", .{port});
    defer allocator.free(port_str);

    var args: std.ArrayList([]u8) = .empty;
    errdefer {
        for (args.items) |a| allocator.free(a);
        args.deinit(allocator);
    }

    try args.append(allocator, try allocator.dupe(u8, bin_path));
    try args.append(allocator, try allocator.dupe(u8, opts.serve_cmd));

    var c3_npu: ?[]u8 = null;
    errdefer if (c3_npu) |d| allocator.free(d);
    var b16_dir: ?[]u8 = null;
    errdefer if (b16_dir) |d| allocator.free(d);
    var df_path: ?[]u8 = null;
    errdefer if (df_path) |d| allocator.free(d);
    var set_no_npu = opts.no_npu;

    if (!opts.no_npu) {
        if (opts.kernels_b16_dir) |d| {
            if (d.len > 0 and !std.ascii.eqlIgnoreCase(d, "cpu")) {
                try validateArgSafe(d);
                b16_dir = try allocator.dupe(u8, d);
            }
        }
    }
    if (opts.dflash_path) |d| {
        if (d.len > 0 and !std.ascii.eqlIgnoreCase(d, "none")) {
            try validateArgSafe(d);
            df_path = try allocator.dupe(u8, d);
        }
    }
    const hymt_fast: ?bool = if (std.mem.eql(u8, opts.serve_cmd, "serve-hymt"))
        (opts.hymt_fast_decode orelse true)
    else
        opts.hymt_fast_decode;

    if (std.mem.eql(u8, opts.serve_cmd, "serve")) {
        const kdir = opts.kernels_dir orelse return error.NpuRequired;
        if (kdir.len == 0 or std.ascii.eqlIgnoreCase(kdir, "cpu")) return error.NpuRequired;
        try validateArgSafe(kdir);
        const aux = if (opts.aux_path) |a| (if (a.len > 0) a else "none") else "none";
        try validateArgSafe(aux);
        try args.append(allocator, try allocator.dupe(u8, kdir));
        try args.append(allocator, try allocator.dupe(u8, opts.model_path));
        try args.append(allocator, try allocator.dupe(u8, aux));
        try args.append(allocator, try allocator.dupe(u8, port_str));
        try args.append(allocator, try allocator.dupe(u8, host_in));
    } else if (std.mem.eql(u8, opts.serve_cmd, "serve-lfm3")) {
        const kdir = if (opts.kernels_dir) |k|
            (if (k.len > 0) k else "cpu")
        else if (!opts.no_npu and b16_dir != null)
            b16_dir.?
        else
            "cpu";
        try validateArgSafe(kdir);
        const df = if (opts.dflash_path) |d|
            (if (d.len > 0) d else "none")
        else if (opts.aux_path) |a|
            (if (a.len > 0) a else "none")
        else
            "none";
        try validateArgSafe(df);
        try args.append(allocator, try allocator.dupe(u8, kdir));
        try args.append(allocator, try allocator.dupe(u8, opts.model_path));
        try args.append(allocator, try allocator.dupe(u8, df));
        try args.append(allocator, try allocator.dupe(u8, port_str));
        try args.append(allocator, try allocator.dupe(u8, host_in));
    } else if (std.mem.eql(u8, opts.serve_cmd, "serve-inkling2")) {
        const kdir = if (opts.kernels_dir) |k| (if (k.len > 0) k else "cpu") else "cpu";
        try validateArgSafe(kdir);
        const aux = if (opts.aux_path) |a| (if (a.len > 0) a else "none") else "none";
        try validateArgSafe(aux);
        try args.append(allocator, try allocator.dupe(u8, kdir));
        try args.append(allocator, try allocator.dupe(u8, opts.model_path));
        try args.append(allocator, try allocator.dupe(u8, aux));
        try args.append(allocator, try allocator.dupe(u8, port_str));
        try args.append(allocator, try allocator.dupe(u8, host_in));
    } else if (std.mem.eql(u8, opts.serve_cmd, "serve-hymt")) {
        const kdir = if (opts.kernels_dir) |k| (if (k.len > 0) k else "cpu") else "cpu";
        try validateArgSafe(kdir);
        try args.append(allocator, try allocator.dupe(u8, kdir));
        try args.append(allocator, try allocator.dupe(u8, opts.model_path));
        try args.append(allocator, try allocator.dupe(u8, port_str));
        try args.append(allocator, try allocator.dupe(u8, host_in));
    } else if (std.mem.eql(u8, opts.serve_cmd, "serve-decision")) {
        const kdir = if (!opts.no_npu and b16_dir != null)
            b16_dir.?
        else if (opts.kernels_dir) |k|
            (if (k.len > 0) k else "cpu")
        else
            "cpu";
        try validateArgSafe(kdir);
        try args.append(allocator, try allocator.dupe(u8, kdir));
        try args.append(allocator, try allocator.dupe(u8, opts.model_path));
        try args.append(allocator, try allocator.dupe(u8, port_str));
        try args.append(allocator, try allocator.dupe(u8, host_in));
        if (opts.head_path) |hp| {
            if (hp.len > 0) {
                try validateArgSafe(hp);
                try args.append(allocator, try allocator.dupe(u8, "--head"));
                try args.append(allocator, try allocator.dupe(u8, hp));
            }
        }
    } else if (std.mem.eql(u8, opts.serve_cmd, "serve-cascade3")) {
        // No positional kernels_dir! Configured via TRIHELIX_CASCADE3_NPU_DIR / TRIHELIX_NO_NPU.
        try args.append(allocator, try allocator.dupe(u8, opts.model_path));
        try args.append(allocator, try allocator.dupe(u8, port_str));
        try args.append(allocator, try allocator.dupe(u8, host_in));
        if (opts.no_npu) {
            set_no_npu = true;
        } else if (opts.cascade3_npu_dir) |d| {
            if (d.len > 0 and !std.ascii.eqlIgnoreCase(d, "cpu")) {
                try validateArgSafe(d);
                c3_npu = try allocator.dupe(u8, d);
            } else {
                set_no_npu = true;
            }
        }
    } else if (std.mem.eql(u8, opts.serve_cmd, "serve-embed")) {
        // No positional kernels_dir!
        try args.append(allocator, try allocator.dupe(u8, opts.model_path));
        try args.append(allocator, try allocator.dupe(u8, port_str));
        try args.append(allocator, try allocator.dupe(u8, host_in));
    } else if (std.mem.eql(u8, opts.serve_cmd, "serve-music")) {
        const aux = opts.aux_path orelse return error.MissingAuxPath;
        const dit = opts.dit_path orelse return error.MissingDitPath;
        const vae = opts.vae_path orelse return error.MissingVaePath;
        if (aux.len == 0) return error.MissingAuxPath;
        if (dit.len == 0) return error.MissingDitPath;
        if (vae.len == 0) return error.MissingVaePath;
        try validateArgSafe(aux);
        try validateArgSafe(dit);
        try validateArgSafe(vae);
        const kdir = if (opts.kernels_dir) |k| (if (k.len > 0) k else "cpu") else "cpu";
        try validateArgSafe(kdir);
        try args.append(allocator, try allocator.dupe(u8, kdir));
        try args.append(allocator, try allocator.dupe(u8, opts.model_path));
        try args.append(allocator, try allocator.dupe(u8, aux));
        try args.append(allocator, try allocator.dupe(u8, dit));
        try args.append(allocator, try allocator.dupe(u8, vae));
        try args.append(allocator, try allocator.dupe(u8, port_str));
        try args.append(allocator, try allocator.dupe(u8, host_in));
    } else {
        return error.UnknownServeCommand;
    }

    const host_dup = try allocator.dupe(u8, host_in);
    errdefer allocator.free(host_dup);

    return .{
        .argv = try args.toOwnedSlice(allocator),
        .port = port,
        .host = host_dup,
        .cascade3_npu_dir = c3_npu,
        .kernels_b16_dir = b16_dir,
        .dflash_path = df_path,
        .hymt_fast_decode = hymt_fast,
        .threads = opts.threads,
        .no_npu = set_no_npu,
    };
}

pub fn isPortAvailable(io: std.Io, host: []const u8, port: u16) bool {
    const probe_host = probeHostForConnect(host);
    const addr = std.Io.net.IpAddress.parse(probe_host, port) catch
        std.Io.net.IpAddress{ .ip4 = .loopback(port) };

    // 1. If a server is already accepting on loopback, port is occupied.
    if (addr.connect(io, .{ .mode = .stream, .timeout = .none })) |s| {
        s.close(io);
        return false;
    } else |_| {}

    // 2. Check if binding fails with AddressInUse.
    var srv = addr.listen(io, .{ .reuse_address = false }) catch |err| switch (err) {
        error.AddressInUse => return false,
        else => return true,
    };
    srv.deinit(io);
    return true;
}

pub const ServerStatusSnapshot = struct {
    state: ServerState,
    serve_cmd: ?[]const u8,
    model_path: ?[]const u8,
    host: ?[]const u8,
    port: u16,
    pid: ?u64,
    health_ok: bool,
    health_body: ?[]const u8,
    last_error: ?[]const u8,

    pub fn deinit(self: *ServerStatusSnapshot, allocator: std.mem.Allocator) void {
        if (self.serve_cmd) |s| allocator.free(s);
        if (self.model_path) |s| allocator.free(s);
        if (self.host) |s| allocator.free(s);
        if (self.health_body) |s| allocator.free(s);
        if (self.last_error) |s| allocator.free(s);
    }
};

pub const ServerManager = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    state: ServerState = .stopped,
    serve_cmd: ?[]u8 = null,
    model_path: ?[]u8 = null,
    host: ?[]u8 = null,
    port: u16 = 0,
    pid_val: ?u64 = null,
    health_ok: bool = false,
    health_body: ?[]u8 = null,
    last_error: ?[]u8 = null,
    child: ?std.process.Child = null,
    stdout_ctx: PipeDrainCtx = undefined,
    stderr_ctx: PipeDrainCtx = undefined,
    stdout_thr: ?std.Thread = null,
    stderr_thr: ?std.Thread = null,
    poller_thr: ?std.Thread = null,
    stop_flag: std.atomic.Value(bool) = .init(false),
    ring: LogRing,

    pub fn init(allocator: std.mem.Allocator, io: std.Io) ServerManager {
        return .{
            .allocator = allocator,
            .io = io,
            .ring = LogRing.init(allocator, io),
        };
    }

    pub fn deinit(self: *ServerManager) void {
        self.stopServer();
        self.mu.lockUncancelable(self.io);
        if (self.serve_cmd) |s| self.allocator.free(s);
        if (self.model_path) |s| self.allocator.free(s);
        if (self.host) |s| self.allocator.free(s);
        if (self.health_body) |s| self.allocator.free(s);
        if (self.last_error) |s| self.allocator.free(s);
        self.serve_cmd = null;
        self.model_path = null;
        self.host = null;
        self.health_body = null;
        self.last_error = null;
        self.mu.unlock(self.io);
        self.ring.deinit();
    }

    fn setErrorLocked(self: *ServerManager, msg: []const u8) void {
        if (self.last_error) |old| self.allocator.free(old);
        self.last_error = self.allocator.dupe(u8, msg) catch null;
    }

    pub fn startServer(self: *ServerManager, opts: ServerStartOptions) !void {
        const bin_path = try resolveBinary(self.allocator, self.io, .trihelix);
        defer self.allocator.free(bin_path);

        var norm_opts = opts;
        var disc_b16: ?[]u8 = null;
        defer if (disc_b16) |d| self.allocator.free(d);

        // Normalize runtime-discovered hardware paths and avoid broken --head flags for nonexistent files
        if (!norm_opts.no_npu and (norm_opts.kernels_b16_dir == null or norm_opts.kernels_b16_dir.?.len == 0)) {
            disc_b16 = model_hub.discoverKernelsB16Dir(self.allocator, self.io, null, norm_opts.kernels_dir) catch null;
            if (disc_b16) |b16| norm_opts.kernels_b16_dir = b16;
        }
        if (std.mem.eql(u8, norm_opts.serve_cmd, "serve-decision")) {
            if (norm_opts.no_npu) {
                norm_opts.kernels_dir = "cpu";
            } else if (norm_opts.kernels_dir) |kd| {
                if (!model_hub.dirHasFile(self.io, kd, "universal_int4_b16.xclbin")) {
                    norm_opts.kernels_dir = if (norm_opts.kernels_b16_dir) |b16| b16 else "cpu";
                }
            } else {
                norm_opts.kernels_dir = if (norm_opts.kernels_b16_dir) |b16| b16 else "cpu";
            }
            if (norm_opts.head_path) |hp| {
                if (hp.len > 0 and !fileExists(self.io, hp)) {
                    norm_opts.head_path = null;
                }
            }
        }

        var built = try buildServeArgs(self.allocator, bin_path, norm_opts);
        defer built.deinit(self.allocator);

        self.mu.lockUncancelable(self.io);
        if (self.state == .starting or self.state == .ready or self.state == .degraded) {
            self.mu.unlock(self.io);
            return error.ServerAlreadyRunning;
        }
        // Join any leftover dead poller thread from a previous crash before starting anew.
        const old_poller = self.poller_thr;
        self.poller_thr = null;
        self.mu.unlock(self.io);
        if (old_poller) |pt| pt.join();

        if (!isPortAvailable(self.io, built.host, built.port)) {
            return error.PortInUse;
        }

        var env_map = try cloneProcessEnvMap(self.allocator);
        defer env_map.deinit();
        if (built.cascade3_npu_dir) |d| {
            try env_map.put("TRIHELIX_CASCADE3_NPU_DIR", d);
            _ = env_map.swapRemove("TRIHELIX_NO_NPU");
        } else if (built.no_npu) {
            try env_map.put("TRIHELIX_NO_NPU", "1");
        }
        if (built.kernels_b16_dir) |b16| {
            try env_map.put("TRIHELIX_UNIV_B16_DIR", b16);
            try env_map.put("ZIG_XDNA_UNIV_B16_DIR", b16);
        }
        if (built.dflash_path) |dfp| {
            if (std.mem.eql(u8, norm_opts.serve_cmd, "serve-cascade3")) {
                try env_map.put("TRIHELIX_CASCADE3_DFLASH", dfp);
            } else {
                try env_map.put("TRIHELIX_DFLASH", dfp);
            }
        }
        if (built.hymt_fast_decode) |hf| {
            const val = if (hf) "1" else "0";
            try env_map.put("TRIHELIX_HYMT_FAST_DECODE", val);
            try env_map.put("ZIG_XDNA_HYMT_FAST_DECODE", val);
        }
        if (built.threads) |th| {
            var tb: [16]u8 = undefined;
            const ts = std.fmt.bufPrint(&tb, "{d}", .{th}) catch "12";
            try env_map.put("TRIHELIX_THREADS", ts);
        } else if (std.mem.eql(u8, norm_opts.serve_cmd, "serve-cascade3") and env_map.get("TRIHELIX_THREADS") == null) {
            try env_map.put("TRIHELIX_THREADS", "12");
        }
        // Auto-inject sibling HRX library if not explicitly set (ensures desktop shortcuts always find NPU)
        if (env_map.get("HRX_DLL") == null and env_map.get("HRX_LIB") == null) {
            if (std.fs.path.dirname(bin_path)) |bdir| {
                const hrx_name = if (comptime hrx.is_windows) "hrx.dll" else "libhrx.so";
                if (std.fs.path.join(self.allocator, &.{ bdir, hrx_name })) |cand| {
                    defer self.allocator.free(cand);
                    if (fileExists(self.io, cand)) {
                        try env_map.put(if (comptime hrx.is_windows) "HRX_DLL" else "HRX_LIB", cand);
                    }
                } else |_| {}
            }
        }

        var child = try std.process.spawn(self.io, .{
            .exe = .detect,
            .argv = built.argv,
            .environ_map = &env_map,
            .stdin = .ignore,
            .stdout = .pipe,
            .stderr = .pipe,
            .create_no_window = true,
        });
        errdefer _ = terminateChildCleanly(&child, self.io, null, null, 500);

        const pid_u64: ?u64 = if (child.id) |id| blk: {
            if (comptime hrx.is_windows) break :blk @intFromPtr(id) else break :blk @intCast(id);
        } else null;

        self.mu.lockUncancelable(self.io);
        if (self.serve_cmd) |s| self.allocator.free(s);
        if (self.model_path) |s| self.allocator.free(s);
        if (self.host) |s| self.allocator.free(s);
        if (self.health_body) |s| self.allocator.free(s);
        if (self.last_error) |s| self.allocator.free(s);

        self.serve_cmd = self.allocator.dupe(u8, opts.serve_cmd) catch null;
        self.model_path = self.allocator.dupe(u8, opts.model_path) catch null;
        self.host = self.allocator.dupe(u8, built.host) catch null;
        self.port = built.port;
        self.pid_val = pid_u64;
        self.health_ok = false;
        self.health_body = null;
        self.last_error = null;
        self.state = .starting;
        self.stop_flag.store(false, .release);
        self.child = child;

        self.stdout_thr = null;
        self.stderr_thr = null;
        if (self.child.?.stdout) |f| {
            self.stdout_ctx = .{ .file = f, .io = self.io, .ring = &self.ring };
            self.stdout_thr = std.Thread.spawn(.{}, drainPipeThreadFn, .{&self.stdout_ctx}) catch null;
        }
        if (self.child.?.stderr) |f| {
            self.stderr_ctx = .{ .file = f, .io = self.io, .ring = &self.ring };
            self.stderr_thr = std.Thread.spawn(.{}, drainPipeThreadFn, .{&self.stderr_ctx}) catch null;
        }
        self.mu.unlock(self.io);

        self.poller_thr = try std.Thread.spawn(.{}, pollerThreadFn, .{self});
    }

    fn probeHealthOnce(self: *ServerManager, host: []const u8, port: u16) ![]u8 {
        const probe_host = probeHostForConnect(host);
        const url = try std.fmt.allocPrint(self.allocator, "http://{s}:{d}/health", .{ probe_host, port });
        defer self.allocator.free(url);

        var client: std.http.Client = .{ .allocator = self.allocator, .io = self.io };
        defer client.deinit();

        var aw: std.Io.Writer.Allocating = .init(self.allocator);
        errdefer aw.deinit();

        const res = try client.fetch(.{
            .location = .{ .url = url },
            .method = .GET,
            .keep_alive = false,
            .redirect_behavior = .not_allowed,
            .response_writer = &aw.writer,
        });
        if (res.status != .ok) {
            return error.HealthNotOk;
        }
        return aw.toOwnedSlice();
    }

    fn pollerThreadFn(self: *ServerManager) void {
        while (!self.stop_flag.load(.acquire)) {
            self.mu.lockUncancelable(self.io);
            const cur_state = self.state;
            const host_copy: ?[]u8 = if (self.host) |h| self.allocator.dupe(u8, h) catch null else null;
            const port = self.port;

            // Check if child exited unexpectedly
            if (self.child) |*ch| {
                if (pollChildExitNonBlocking(ch)) |term| {
                    const st_thr = self.stdout_thr;
                    const se_thr = self.stderr_thr;
                    self.stdout_thr = null;
                    self.stderr_thr = null;
                    cleanupChildHandlesAfterWait(ch, self.io);
                    self.child = null;
                    self.pid_val = null;
                    self.health_ok = false;
                    self.state = if (self.stop_flag.load(.acquire)) .stopped else .crashed;
                    if (!self.stop_flag.load(.acquire)) {
                        var mbuf: [64]u8 = undefined;
                        const msg = switch (term) {
                            .exited => |c| std.fmt.bufPrint(&mbuf, "server exited unexpectedly with code {d}", .{c}) catch "server crashed",
                            .signal => |s| std.fmt.bufPrint(&mbuf, "server terminated by signal {s}", .{@tagName(s)}) catch "server crashed",
                            else => "server terminated unexpectedly",
                        };
                        self.setErrorLocked(msg);
                    }
                    self.mu.unlock(self.io);
                    if (st_thr) |t| t.join();
                    if (se_thr) |t| t.join();
                    if (host_copy) |hc| self.allocator.free(hc);
                    return;
                }
            } else {
                self.mu.unlock(self.io);
                if (host_copy) |hc| self.allocator.free(hc);
                return;
            }
            self.mu.unlock(self.io);

            if (host_copy) |hc| {
                defer self.allocator.free(hc);
                if (self.probeHealthOnce(hc, port)) |body| {
                    self.mu.lockUncancelable(self.io);
                    if (self.state != .stopped and self.state != .crashed) {
                        self.state = .ready;
                        self.health_ok = true;
                        if (self.health_body) |old| self.allocator.free(old);
                        self.health_body = body;
                    } else {
                        self.allocator.free(body);
                    }
                    self.mu.unlock(self.io);
                } else |_| {
                    self.mu.lockUncancelable(self.io);
                    if (cur_state == .ready) {
                        self.state = .degraded;
                        self.health_ok = false;
                    }
                    self.mu.unlock(self.io);
                }
            }

            const sleep_ms: i64 = if (cur_state == .starting) 200 else 1000;
            var slept: i64 = 0;
            while (slept < sleep_ms and !self.stop_flag.load(.acquire)) {
                self.io.sleep(.fromMilliseconds(50), .awake) catch {};
                slept += 50;
            }
        }
    }

    pub fn stopServer(self: *ServerManager) void {
        self.stop_flag.store(true, .release);

        // Terminate the child process BEFORE joining the health poller so any
        // in-flight HTTP health check unblocks immediately instead of waiting for TCP timeout.
        self.mu.lockUncancelable(self.io);
        var child_opt = self.child;
        const st_thr = self.stdout_thr;
        const se_thr = self.stderr_thr;
        const poller = self.poller_thr;
        self.child = null;
        self.stdout_thr = null;
        self.stderr_thr = null;
        self.poller_thr = null;
        self.state = .stopped;
        self.pid_val = null;
        self.health_ok = false;
        if (self.health_body) |s| self.allocator.free(s);
        self.health_body = null;
        if (self.serve_cmd) |s| self.allocator.free(s);
        self.serve_cmd = null;
        if (self.model_path) |s| self.allocator.free(s);
        self.model_path = null;
        self.mu.unlock(self.io);

        if (child_opt) |*ch| {
            _ = terminateChildCleanly(ch, self.io, st_thr, se_thr, 3000);
        } else {
            if (st_thr) |t| t.join();
            if (se_thr) |t| t.join();
        }

        if (poller) |pt| pt.join();
    }

    pub fn getStatus(self: *ServerManager, allocator: std.mem.Allocator) !ServerStatusSnapshot {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        return .{
            .state = self.state,
            .serve_cmd = if (self.serve_cmd) |s| try allocator.dupe(u8, s) else null,
            .model_path = if (self.model_path) |s| try allocator.dupe(u8, s) else null,
            .host = if (self.host) |s| try allocator.dupe(u8, s) else null,
            .port = self.port,
            .pid = self.pid_val,
            .health_ok = self.health_ok,
            .health_body = if (self.health_body) |s| try allocator.dupe(u8, s) else null,
            .last_error = if (self.last_error) |s| try allocator.dupe(u8, s) else null,
        };
    }

    pub fn getLogs(self: *ServerManager, allocator: std.mem.Allocator, max_lines: usize) ![][]u8 {
        return self.ring.snapshot(allocator, max_lines);
    }
};

// =============================================================================
// Safe Hardware / ABI Probe Helper
// =============================================================================

pub const ProbeSummary = struct {
    npu_ok: bool,
    npu_devices: i32,
    hrx_abi: [32]u8 = @splat(0),
    hrx_abi_len: usize = 0,
    cpu_threads: usize,
    os_name: []const u8,
    error_hint: [256]u8 = @splat(0),
    error_hint_len: usize = 0,

    pub fn abiSlice(self: *const ProbeSummary) []const u8 {
        return self.hrx_abi[0..self.hrx_abi_len];
    }

    pub fn hintSlice(self: *const ProbeSummary) []const u8 {
        return self.error_hint[0..self.error_hint_len];
    }
};

fn resolveHrxProbeLib(io: std.Io, buf: *[512]u8) [*:0]const u8 {
    if (comptime hrx.is_windows) {
        if (hrx.getEnv("HRX_DLL", buf[0..511])) |s| {
            buf[s.len] = 0;
            return @ptrCast(buf);
        }
        if (hrx.getEnv("HRX_LIB", buf[0..511])) |s| {
            buf[s.len] = 0;
            return @ptrCast(buf);
        }
        return "hrx.dll";
    } else if (comptime hrx.is_linux) {
        if (hrx.getEnv("HRX_LIB", buf[0..511])) |s| {
            buf[s.len] = 0;
            return @ptrCast(buf);
        }
        if (hrx.getEnv("HRX_DLL", buf[0..511])) |s| {
            buf[s.len] = 0;
            return @ptrCast(buf);
        }
        var exe_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        if (std.process.executableDirPath(io, &exe_buf)) |dlen| {
            const exe_dir = exe_buf[0..dlen];
            const suffixes = [_][]const u8{ "/libhrx.so", "/../lib/libhrx.so", "/../lib/libhrx.so.0" };
            for (suffixes) |sfx| {
                if (std.fmt.bufPrint(buf[0..511], "{s}{s}", .{ exe_dir, sfx })) |cand| {
                    buf[cand.len] = 0;
                    if (fileExists(io, cand)) return @ptrCast(buf);
                } else |_| {}
            }
        } else |_| {}
        const cands = [_][*:0]const u8{ "./lib/libhrx.so", "./libhrx.so", "/usr/local/lib/libhrx.so" };
        for (cands) |c| {
            if (fileExists(io, std.mem.span(c))) return c;
        }
        return "libhrx.so";
    }
    return "hrx.dll";
}

pub fn probeSummary(io: std.Io) ProbeSummary {
    const cpu_n = std.Thread.getCpuCount() catch 1;
    const os_name: []const u8 = if (comptime hrx.is_windows) "windows" else if (comptime hrx.is_linux) "linux" else @tagName(builtin.os.tag);

    var out = ProbeSummary{
        .npu_ok = false,
        .npu_devices = 0,
        .cpu_threads = cpu_n,
        .os_name = os_name,
    };

    if (comptime !hrx.is_supported) {
        const msg = "Unsupported OS for XDNA 2 HRX";
        @memcpy(out.error_hint[0..msg.len], msg);
        out.error_hint_len = msg.len;
        return out;
    }

    var lib_buf: [512]u8 = @splat(0);
    const lib_path = resolveHrxProbeLib(io, &lib_buf);

    var ctx = hrx.Context.init(lib_path, 0) catch |err| {
        const hint = if (err == error.HrxDllNotFound)
            "HRX library not found; CPU/Vulkan commands still work"
        else
            "NPU device unavailable; CPU/Vulkan commands still work";
        @memcpy(out.error_hint[0..hint.len], hint);
        out.error_hint_len = hint.len;
        return out;
    };
    defer ctx.deinit();

    const v = ctx.version();
    if (std.fmt.bufPrint(&out.hrx_abi, "{d}.{d}.{d}", .{ v.major, v.minor, v.patch })) |abi| {
        out.hrx_abi_len = abi.len;
    } else |_| {}

    const ndev = ctx.deviceCount() catch 0;
    out.npu_devices = ndev;
    out.npu_ok = (ndev > 0);
    if (ndev == 0) {
        const hint = "HRX loaded, but 0 NPU devices detected";
        @memcpy(out.error_hint[0..hint.len], hint);
        out.error_hint_len = hint.len;
    }
    return out;
}

// =============================================================================
// Tests
// =============================================================================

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

test "LogRing strips unsafe control chars and bounds memory" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var ring = LogRing.init(a, io);
    defer ring.deinit();

    ring.pushBytes("hello\x00\x07\x1b[31m world\r\nsecond\tline\n");
    try std.testing.expectEqual(@as(usize, 2), ring.lineCount());

    const snap = try ring.snapshot(a, 0);
    defer LogRing.freeSnapshot(a, snap);
    try std.testing.expectEqualStrings("hello world", snap[0]);
    try std.testing.expectEqualStrings("second\tline", snap[1]);

    // Overflow ring past MAX_LINES and verify bounded length
    var i: usize = 0;
    while (i < LogRing.MAX_LINES + 50) : (i += 1) {
        var b: [32]u8 = undefined;
        const s = try std.fmt.bufPrint(&b, "line-{d}", .{i});
        ring.pushLine(s);
    }
    try std.testing.expectEqual(LogRing.MAX_LINES, ring.lineCount());
    const tail = try ring.snapshot(a, 1);
    defer LogRing.freeSnapshot(a, tail);
    try std.testing.expectEqualStrings("line-561", tail[0]);
}

test "buildServeArgs enforces exact per-command signatures and NPU rules" {
    const a = std.testing.allocator;

    // 1. serve rejects "cpu"
    try std.testing.expectError(error.NpuRequired, buildServeArgs(a, "trihelix", .{
        .serve_cmd = "serve",
        .model_path = "/m/q4.xdna",
        .kernels_dir = "cpu",
    }));

    // 2. serve-cascade3 omits positional kernels_dir and carries env hints
    var c3 = try buildServeArgs(a, "trihelix", .{
        .serve_cmd = "serve-cascade3",
        .model_path = "/m/c3.xdna",
        .kernels_dir = "cpu",
        .no_npu = true,
        .port = 8091,
    });
    defer c3.deinit(a);
    try std.testing.expectEqual(@as(usize, 5), c3.argv.len);
    try std.testing.expectEqualStrings("serve-cascade3", c3.argv[1]);
    try std.testing.expectEqualStrings("/m/c3.xdna", c3.argv[2]);
    try std.testing.expectEqualStrings("8091", c3.argv[3]);
    try std.testing.expect(c3.no_npu);

    // 3. serve-decision includes --head when specified
    var dec = try buildServeArgs(a, "trihelix", .{
        .serve_cmd = "serve-decision",
        .model_path = "/m/clef.xdna",
        .head_path = "/m/clef.chead",
        .kernels_dir = "cpu",
    });
    defer dec.deinit(a);
    try std.testing.expectEqual(@as(usize, 8), dec.argv.len);
    try std.testing.expectEqualStrings("--head", dec.argv[6]);
    try std.testing.expectEqualStrings("/m/clef.chead", dec.argv[7]);

    // 4. serve-music requires all 4 paths
    try std.testing.expectError(error.MissingDitPath, buildServeArgs(a, "trihelix", .{
        .serve_cmd = "serve-music",
        .model_path = "/m/lm.xdna",
        .aux_path = "none",
    }));

    // 5. probeHostForConnect maps wildcard bind addresses to 127.0.0.1
    try std.testing.expectEqualStrings("127.0.0.1", probeHostForConnect("0.0.0.0"));
    try std.testing.expectEqualStrings("127.0.0.1", probeHostForConnect("::"));
    try std.testing.expectEqualStrings("127.0.0.1", probeHostForConnect("*"));
    try std.testing.expectEqualStrings("127.0.0.1", probeHostForConnect("127.0.0.1"));

    // 6. Qwen4 serve separates Engram aux_path from dflash_path + carries kernels_b16_dir
    var q4 = try buildServeArgs(a, "trihelix", .{
        .serve_cmd = "serve",
        .model_path = "/m/q4.xdna",
        .aux_path = "/m/q4-engram-q4.xdna",
        .dflash_path = "/m/Qwen4-DFlash2-Hutubro-K8.xdna",
        .kernels_dir = "/k/univ-b4",
        .kernels_b16_dir = "/k/univ-b16",
    });
    defer q4.deinit(a);
    try std.testing.expectEqualStrings("/k/univ-b4", q4.argv[2]);
    try std.testing.expectEqualStrings("/m/q4.xdna", q4.argv[3]);
    try std.testing.expectEqualStrings("/m/q4-engram-q4.xdna", q4.argv[4]);
    try std.testing.expectEqualStrings("/m/Qwen4-DFlash2-Hutubro-K8.xdna", q4.dflash_path.?);
    try std.testing.expectEqualStrings("/k/univ-b16", q4.kernels_b16_dir.?);

    // 7. Hy-MT3 defaults hymt_fast_decode to true and carries kernels_b16_dir
    var hm = try buildServeArgs(a, "trihelix", .{
        .serve_cmd = "serve-hymt",
        .model_path = "/m/hymt.xdna",
        .kernels_dir = "/k/univ-b4",
        .kernels_b16_dir = "/k/univ-b16",
    });
    defer hm.deinit(a);
    try std.testing.expectEqual(@as(?bool, true), hm.hymt_fast_decode);
    try std.testing.expectEqualStrings("/k/univ-b16", hm.kernels_b16_dir.?);

    // 8. serve-decision prefers kernels_b16_dir over univ-b4 kernels_dir
    var dec_b16 = try buildServeArgs(a, "trihelix", .{
        .serve_cmd = "serve-decision",
        .model_path = "/m/clef.xdna",
        .kernels_dir = "/k/univ-b4",
        .kernels_b16_dir = "/k/univ-b16",
    });
    defer dec_b16.deinit(a);
    try std.testing.expectEqualStrings("/k/univ-b16", dec_b16.argv[2]);

    // 9. serve-lfm3 passes dflash_path (or aux_path/"none") and propagates kernels_b16_dir
    var lfm = try buildServeArgs(a, "trihelix", .{
        .serve_cmd = "serve-lfm3",
        .model_path = "/m/LFM3-1.7B-v2.xdna",
        .dflash_path = "/m/LFM3-1.7B-DFlash2.xdna",
        .kernels_dir = "/k/univ-b4",
        .kernels_b16_dir = "/k/univ-b16",
    });
    defer lfm.deinit(a);
    try std.testing.expectEqualStrings("serve-lfm3", lfm.argv[1]);
    try std.testing.expectEqualStrings("/k/univ-b4", lfm.argv[2]);
    try std.testing.expectEqualStrings("/m/LFM3-1.7B-v2.xdna", lfm.argv[3]);
    try std.testing.expectEqualStrings("/m/LFM3-1.7B-DFlash2.xdna", lfm.argv[4]);
    try std.testing.expectEqualStrings("8087", lfm.argv[5]);
    try std.testing.expectEqualStrings("/k/univ-b16", lfm.kernels_b16_dir.?);
}

test "probeSummary runs safely without NPU and resolveBinary honors env overrides" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const p = probeSummary(io);
    try std.testing.expect(p.cpu_threads >= 1);
    try std.testing.expect(p.os_name.len > 0);

    testSetEnv("ZIG_XDNA_BIN", "/tmp/legacy_trihelix");
    defer testSetEnv("ZIG_XDNA_BIN", null);
    defer testSetEnv("TRIHELIX_BIN", null);
    const b1 = try resolveBinary(a, io, .trihelix);
    defer a.free(b1);
    try std.testing.expectEqualStrings("/tmp/legacy_trihelix", b1);

    testSetEnv("TRIHELIX_BIN", "/tmp/primary_trihelix");
    const b2 = try resolveBinary(a, io, .trihelix);
    defer a.free(b2);
    try std.testing.expectEqualStrings("/tmp/primary_trihelix", b2);
}

test "ServerManager lifecycle with mock binary (Linux)" {
    if (comptime !hrx.is_linux) return;

    const a = std.testing.allocator;
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    try tmp.dir.writeFile(io, .{ .sub_path = "demo.xdna", .data = "XDNAFMT1demo" });
    const tpl_path = try std.fs.path.join(a, &.{ tmp_abs, "demo.xdna" });
    defer a.free(tpl_path);

    // 1. Mock trihelix server (HTTP /health) + port conflict + clean SIGTERM shutdown
    const mock_srv_src =
        "#!/bin/sh\n" ++
        "exec python3 -u -c '\n" ++
        "import http.server, signal, sys\n" ++
        "port = int(sys.argv[3])\n" ++
        "host = sys.argv[4]\n" ++
        "class H(http.server.BaseHTTPRequestHandler):\n" ++
        "    def do_GET(self):\n" ++
        "        self.send_response(200)\n" ++
        "        self.send_header(\"Content-Type\", \"application/json\")\n" ++
        "        self.end_headers()\n" ++
        "        self.wfile.write(b\"{\\\"status\\\":\\\"ok\\\"}\")\n" ++
        "    def log_message(self, *a): pass\n" ++
        "srv = http.server.HTTPServer((host, port), H)\n" ++
        "print(\"mock-server listening\", flush=True)\n" ++
        "print(\"mock-server stderr ready\", file=sys.stderr, flush=True)\n" ++
        "signal.signal(signal.SIGTERM, lambda s,f: sys.exit(0))\n" ++
        "srv.serve_forever()\n" ++
        "' \"$@\"\n";
    {
        var ms = try tmp.dir.createFile(io, "mock-trihelix.sh", .{ .permissions = .fromMode(0o755) });
        defer ms.close(io);
        try ms.writeStreamingAll(io, mock_srv_src);
    }

    const mock_bin_path = try std.fs.path.joinZ(a, &.{ tmp_abs, "mock-trihelix.sh" });
    defer a.free(mock_bin_path);
    testSetEnv("TRIHELIX_BIN", mock_bin_path);
    defer testSetEnv("TRIHELIX_BIN", null);

    // Find an unused ephemeral port
    var probe_srv = try (std.Io.net.IpAddress{ .ip4 = .loopback(0) }).listen(io, .{ .reuse_address = true });
    const test_port = probe_srv.socket.address.getPort();
    probe_srv.deinit(io);

    var sm = ServerManager.init(a, io);
    defer sm.deinit();

    try sm.startServer(.{
        .serve_cmd = "serve-cascade3",
        .model_path = tpl_path,
        .host = "127.0.0.1",
        .port = test_port,
        .no_npu = true,
    });

    // Double-start must be rejected
    try std.testing.expectError(error.ServerAlreadyRunning, sm.startServer(.{
        .serve_cmd = "serve-cascade3",
        .model_path = tpl_path,
        .port = test_port + 1,
    }));

    // Wait for /health ready
    var ready = false;
    var wt: usize = 0;
    while (wt < 100) : (wt += 1) {
        var st = try sm.getStatus(a);
        const s = st.state;
        const h = st.health_ok;
        st.deinit(a);
        if (s == .ready and h) {
            ready = true;
            break;
        }
        io.sleep(.fromMilliseconds(30), .awake) catch {};
    }
    try std.testing.expect(ready);

    // Port conflict check via second ServerManager
    var sm2 = ServerManager.init(a, io);
    defer sm2.deinit();
    try std.testing.expectError(error.PortInUse, sm2.startServer(.{
        .serve_cmd = "serve-cascade3",
        .model_path = tpl_path,
        .host = "127.0.0.1",
        .port = test_port,
    }));

    const logs = try sm.getLogs(a, 50);
    defer LogRing.freeSnapshot(a, logs);
    try std.testing.expect(logs.len >= 2);

    sm.stopServer();
    var stopped_st = try sm.getStatus(a);
    defer stopped_st.deinit(a);
    try std.testing.expectEqual(ServerState.stopped, stopped_st.state);

    // 2. Test SIGKILL fallback when child ignores SIGTERM
    const stub_sh = "#!/bin/sh\ntrap '' TERM\nwhile true; do sleep 1; done\n";
    {
        var ss = try tmp.dir.createFile(io, "ignore-term.sh", .{ .permissions = .fromMode(0o755) });
        defer ss.close(io);
        try ss.writeStreamingAll(io, stub_sh);
    }
    const stub_path = try std.fs.path.join(a, &.{ tmp_abs, "ignore-term.sh" });
    defer a.free(stub_path);
    var stub_child = try std.process.spawn(io, .{
        .exe = .detect,
        .argv = &.{stub_path},
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    const kill_term = terminateChildCleanly(&stub_child, io, null, null, 100);
    try std.testing.expect(kill_term == .signal);
}
